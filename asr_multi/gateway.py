"""ASR 网关：管理 ASR worker 池，提供转写 API。

运行：
  /opt/conda3/envs/imagegen/bin/python -m asr_multi.gateway --port 5577

模型来自 settings.json 的 asr_models：
  {"qwen3-asr-1.7b": {"gpus": [0, 1], "cards": 1, "workers": 1}}
"""
import argparse
import contextlib
import hmac
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import uvicorn

import queue_sched
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

BASE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BASE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)
import placement  # noqa: E402

PY_ASR = "/opt/vLLM/asr/.venv/bin/python"
logger = logging.getLogger("asr_gateway")
SETTINGS_FILE = os.environ.get("IMAGEHUB_SETTINGS", "/opt/vLLM/imagehub/settings.json")
TTS_GATEWAY_URL = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
TTS_GATEWAY_KEY = os.environ.get("TTS_GATEWAY_KEY", "")
ASR_GATEWAY_KEY = os.environ.get("ASR_GATEWAY_KEY", "")
BFF_BASE = os.environ.get("IMAGEHUB_BFF", "https://127.0.0.1:5569")
BFF_STATUS = BFF_BASE + "/api/status"
BFF_CA = os.environ.get("IMAGEHUB_CA", "/etc/imagehub/tls/imagehub.crt")
BFF_ADMIN_KEY = os.environ.get("IMAGEHUB_ADMIN_KEY", "")   # ASR 专用，勿回退其它服务凭据
NODE_TOKEN = os.environ.get("IMAGEHUB_NODE_TOKEN", "").strip()


def _bff_headers(extra=None):
    """节点 BFF 要求 X-Node-Token；与 BFF 同机，从 systemd 环境读取。"""
    h = dict(extra or {})
    if NODE_TOKEN:
        h["X-Node-Token"] = NODE_TOKEN
    return h

# 已实现 available=True；其余模型先占位，下载/适配后打开。
WORKERS = {
    "qwen3-asr-1.7b": {
        "port": 5750, "py": PY_ASR,
        "mod": "asr_multi.workers.qwen3_asr_worker",
        "model_dir": "/opt/models/Qwen/Qwen3-ASR-1.7B",
        "desc": "Qwen3-ASR 1.7B：30 语言 + 22 中文方言，Apache-2.0",
        "mem": 8600, "per_card_max": 4, "available": True,
        "capabilities": {"streaming": False, "timestamps": False, "language_id": True},
    },
    "paraformer-zh": {
        "port": 5760, "py": PY_ASR,
        "mod": "asr_multi.workers.funasr_worker",
        "model_dir": "/opt/models/iic/paraformer-zh",
        "desc": "Paraformer-zh 220M：中文流式/长音频，FunASR",
        "mem": 1400, "per_card_max": 16, "available": True,
        "capabilities": {"streaming": True, "timestamps": True, "language_id": False},
    },
    "sensevoice-small": {
        "port": 5810, "py": PY_ASR,
        "mod": "asr_multi.workers.funasr_worker",
        "model_dir": "/opt/models/iic/SenseVoiceSmall",
        "desc": "SenseVoice-Small 234M：短音频、情绪/事件检测",
        "mem": 1400, "per_card_max": 16, "available": True,
        "capabilities": {"streaming": False, "timestamps": True, "language_id": True},
    },
    "whisper-large-v3-turbo": {
        "port": 5850, "py": PY_ASR,
        "mod": "asr_multi.workers.whisper_worker",
        "model_dir": "/opt/models/openai/whisper-large-v3-turbo",
        "desc": "Whisper large-v3-turbo：99 语言，MIT",
        "mem": 2200, "per_card_max": 10, "available": True,
        "capabilities": {"streaming": False, "timestamps": True, "language_id": True},
    },
    "granite-speech-4.1-2b": {
        "port": 5880, "py": PY_ASR,
        "mod": "asr_multi.workers.granite_worker",
        "model_dir": "/opt/models/ibm-granite/granite-speech-4.1-2b",
        "desc": "Granite Speech 4.1 2B：英语高精度/翻译，Apache-2.0",
        "mem": 5000, "per_card_max": 4, "available": True,
        "capabilities": {"streaming": False, "timestamps": False, "language_id": True},
    },
}

app = FastAPI(title="ASR Multi Gateway")
_pool_lock = threading.Lock()
_procs = {}
_proc_gpus = {}      # (model, port) -> tuple(gpus)，用于发现同端口换卡
_draining = {}       # (model, port) -> {"since", "pid", "warned"}，缩池待回收
# 端口复用等待旧进程退出的上限（秒），避免把旧配置进程直接当新池实例复用。
REUSE_WAIT_S = 120.0
LOAD_PARALLEL = max(1, int(os.environ.get("ASR_LOAD_PARALLEL", "2")))
_ensure_locks = {}
_ensure_locks_guard = threading.Lock()
_gpu_load_locks = {}
_gpu_load_guard = threading.Lock()
_rr = {}
_rr_lock = threading.Lock()
_last_used = {}
_last_lock = threading.Lock()
ASR_SWITCH_WAIT = 600
# 组作用域（Task9b）：仅接受本机 BFF 传入的 X-Asr-* 受信组头/载荷；
# legacy 请求没有组上下文字段，照旧走整模型池。
_GROUP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_ASR_GROUP_HEADER_NAMES = (
    "X-Asr-Group-Id", "X-Asr-Model", "X-Asr-Gpus",
    "X-Asr-Workers", "X-Asr-Mem-Budget-Mb",
)
_MANAGED_GROUPS = {}          # (model, group_id) -> {gpus, workers, ports, port_gpus}
_KNOWN_GROUPS = {}            # (model, group_id) -> 租约/配置组历史（配置变更后仍可核验/卸载）
_GROUP_METRICS = {}           # (model, group_id) -> {active, waiting, waiting_since}
_GROUP_METRICS_LOCK = threading.Lock()
_gpu_ensure_locks = {}
_gpu_ensure_guard = threading.Lock()
# 组作用域准入：按 GPU 冲突 + 组容量并发（不同模型不同卡可并行；同卡冲突互斥）
_ADMIT_CV = threading.Condition(threading.Lock())
_ADMIT_QUEUE = []             # 等待中的票据（组票据与 legacy raw 票据）
_ADMIT_SEQ = 0
_ADMIT_WAITING = 0            # 组作用域等待票据数（用于全局 queue_limit 原子计数）
_GPU_OWNERS = {}              # gpu -> {owner_key: count}
_SWITCH_OWNERS = {}           # gpu -> {model, token}：_ensure 切换/加载临时互斥占位
_WAIT_SEQ = 0


def _settings():
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _settings_readable():
    """settings.json 是否可完整解析；读失败时不要做缩池对账。"""
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            json.load(f)
        return True
    except Exception:
        return False


def _header_str(headers, name):
    if headers is None:
        return ""
    try:
        val = headers.get(name)
    except Exception:
        val = None
    if val is None:
        low = str(name).lower()
        try:
            items = headers.items()
        except Exception:
            items = []
        for k, v in items:
            if str(k).lower() == low:
                val = v
                break
    if not isinstance(val, str):
        return ""
    return val.strip()


def _parse_group_gpus(raw):
    if isinstance(raw, (list, tuple)):
        vals = list(raw)
    else:
        text = str(raw or "").strip()
        if not text:
            return None
        if text.startswith("["):
            try:
                vals = json.loads(text)
            except Exception:
                return None
        else:
            try:
                vals = [int(x.strip()) for x in text.split(",") if x.strip()]
            except ValueError:
                return None
    if not isinstance(vals, list) or not vals or len(vals) > 64:
        return None
    out = []
    for x in vals:
        if isinstance(x, bool) or not isinstance(x, int) or x < 0:
            return None
        if x not in out:
            out.append(x)
    out.sort()
    return out


def _normalize_group_scope(model=None, group_id=None, gpus=None, workers=None,
                           mem_budget_mb=None):
    if group_id is None or str(group_id).strip() == "":
        return None
    gid = str(group_id).strip()
    if not _GROUP_ID_RE.fullmatch(gid):
        raise HTTPException(400, "group_id 非法")
    mdl = str(model or "").strip()
    if not mdl:
        raise HTTPException(400, "group scope 缺少 model")
    gpu_list = _parse_group_gpus(gpus)
    if gpu_list is None:
        raise HTTPException(400, "group scope gpus 非法")
    try:
        expected_gid = placement.make_group_id("ASR", gpu_list)
    except Exception:
        expected_gid = None
    if expected_gid and gid != expected_gid:
        raise HTTPException(400, "group_id 与 gpus 不匹配（须为域级组）")
    try:
        if isinstance(workers, bool):
            raise ValueError
        wk = int(str(workers).strip())
    except (TypeError, ValueError):
        raise HTTPException(400, "group scope workers 非法")
    if wk <= 0:
        raise HTTPException(400, "group scope workers 非法")
    mem = 0
    if mem_budget_mb is not None and str(mem_budget_mb).strip() != "":
        try:
            if isinstance(mem_budget_mb, bool):
                raise ValueError
            mem = int(str(mem_budget_mb).strip())
        except (TypeError, ValueError):
            raise HTTPException(400, "group scope mem_budget_mb 非法")
        if mem < 0:
            raise HTTPException(400, "group scope mem_budget_mb 非法")
    return {"group_id": gid, "model": mdl, "gpus": gpu_list,
            "workers": wk, "mem_budget_mb": mem}


def _group_scope_from_headers(headers):
    if headers is None:
        return None
    vals = {name: _header_str(headers, name)
            for name in _ASR_GROUP_HEADER_NAMES}
    if not any(vals.values()):
        return None
    if not vals["X-Asr-Group-Id"]:
        raise HTTPException(400, "group scope 缺少 group_id")
    return _normalize_group_scope(
        model=vals["X-Asr-Model"], group_id=vals["X-Asr-Group-Id"],
        gpus=vals["X-Asr-Gpus"], workers=vals["X-Asr-Workers"],
        mem_budget_mb=vals["X-Asr-Mem-Budget-Mb"])


def _group_scope_from_payload(req):
    if not isinstance(req, dict):
        return None
    gid = req.get("group_id")
    if gid is None or str(gid).strip() == "":
        return None
    return _normalize_group_scope(
        model=req.get("model"), group_id=gid, gpus=req.get("gpus"),
        workers=req.get("workers"),
        mem_budget_mb=req.get("mem_budget_mb"))


def _client_loopback(request):
    host = getattr(getattr(request, "client", None), "host", "") or ""
    return host in ("127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1")


def _scopes_equal(a, b):
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    return (a.get("model") == b.get("model")
            and a.get("group_id") == b.get("group_id")
            and list(a.get("gpus") or []) == list(b.get("gpus") or [])
            and int(a.get("workers") or 0) == int(b.get("workers") or 0)
            and int(a.get("mem_budget_mb") or 0)
            == int(b.get("mem_budget_mb") or 0))


def _request_group_scope(request, req=None):
    """解析并校验组上下文：仅本机回环 BFF 可携带受信 X-Asr-* 头/载荷。

    客户端同名头不得被信任：非回环来源携带任何组字段一律 403；头与载荷
    同时出现且形状不一致一律 400。无组上下文返回 None（legacy 整池路径）。
    """
    headers = getattr(request, "headers", None) if request is not None else None
    raw_header_present = False
    if headers is not None:
        for name in _ASR_GROUP_HEADER_NAMES:
            if _header_str(headers, name):
                raw_header_present = True
                break
    payload_present = isinstance(req, dict) and any(
        req.get(k) not in (None, "") for k in
        ("group_id", "gpus", "workers", "mem_budget_mb"))
    if not raw_header_present and not payload_present:
        return None
    if request is None or not _client_loopback(request):
        raise HTTPException(403, "组上下文必须来自受信本机 BFF")
    if ASR_GATEWAY_KEY:
        got_key = _header_str(headers, "X-Api-Key")
        if not got_key or not hmac.compare_digest(got_key, ASR_GATEWAY_KEY):
            raise HTTPException(403, "组上下文缺少有效 ASR 网关凭据")
    hscope = _group_scope_from_headers(headers) if raw_header_present else None
    pscope = _group_scope_from_payload(req) if payload_present else None
    if payload_present and pscope is None:
        raise HTTPException(400, "group scope 缺少 group_id")
    if hscope is not None and pscope is not None and not _scopes_equal(hscope, pscope):
        raise HTTPException(400, "组头与组载荷不一致")
    return hscope or pscope


def _pool_for_scope(model, scope):
    """按组形状从固定端口池筛出该组 workers；形状不符返回 []。"""
    base = _pool(model)
    if not isinstance(scope, dict):
        return base
    if scope.get("model") != model:
        return []
    gpus = set(int(g) for g in (scope.get("gpus") or []))
    need = int(scope.get("workers") or 0)
    if not gpus or need <= 0:
        return []
    filtered = [w for w in base
                if w.get("gpus")
                and set(int(g) for g in w["gpus"]) <= gpus]
    if len(filtered) != need:
        return []
    covered = set()
    for w in filtered:
        covered.update(int(g) for g in w["gpus"])
    if covered != gpus:
        return []
    return filtered


def _mark_managed(model, scope, workers):
    if not isinstance(scope, dict) or not workers:
        return
    gid = scope["group_id"]
    gpus = tuple(sorted(int(g) for g in scope["gpus"]))
    workers_n = int(scope["workers"])
    ports = sorted(int(w["port"]) for w in workers)
    port_gpus = {}
    for w in workers:
        try:
            port_gpus[int(w["port"])] = tuple(
                int(g) for g in (w.get("gpus") or []))
        except (TypeError, ValueError):
            continue
    ent = {"model": model, "group_id": gid, "gpus": gpus,
           "workers": workers_n, "ports": ports,
           "port_gpus": dict(port_gpus)}
    with _pool_lock:
        _MANAGED_GROUPS[(model, gid)] = ent
        _KNOWN_GROUPS[(model, gid)] = dict(ent)
        # 有界保留历史组元数据，避免长期配置变更新增无限积累
        while len(_KNOWN_GROUPS) > 256:
            victim = next(
                (k for k in _KNOWN_GROUPS
                 if k not in _MANAGED_GROUPS), None)
            if victim is None:
                break
            _KNOWN_GROUPS.pop(victim, None)


def _managed_ports(model):
    with _pool_lock:
        out = set()
        for (m, _gid), ent in _MANAGED_GROUPS.items():
            if m == model:
                out.update(ent.get("ports") or [])
        return out


def _scope_gpu_set(scope):
    try:
        return {int(g) for g in (scope.get("gpus") or [])
                if not isinstance(g, bool)}
    except (TypeError, ValueError, AttributeError):
        return set()


def _scope_gpus_for(model, gid, scope=None):
    """域级租约组 scope 的 GPU 集合（scope/托管-历史组/当前配置）。"""
    if isinstance(scope, dict):
        gpus = _scope_gpu_set(scope)
        if gpus:
            return gpus
    try:
        with _pool_lock:
            ent = (_MANAGED_GROUPS.get((model, gid))
                   or _KNOWN_GROUPS.get((model, gid)))
            if isinstance(ent, dict):
                return {int(g) for g in (ent.get("gpus") or [])
                        if not isinstance(g, bool)}
    except Exception:
        pass
    try:
        for g in _configured_groups():
            if g.get("model") == model and g.get("group_id") == gid:
                return {int(x) for x in (g.get("gpus") or [])}
    except Exception:
        pass
    return set()


def _group_metrics_inc(scope, key, delta=1):
    if not isinstance(scope, dict):
        return
    gid = scope.get("group_id")
    with _GROUP_METRICS_LOCK:
        ent = _GROUP_METRICS.setdefault((scope.get("model"), gid), {
            "active": 0, "waiting": 0, "waiting_since": {}})
        ent["gpus"] = sorted(_scope_gpu_set(scope))
        ent[key] = max(0, int(ent.get(key) or 0) + int(delta))


def _group_wait_enter(scope):
    """进入组等待并返回精确 token（oldest 按最小时间戳，不依赖 pop(0)）。"""
    global _WAIT_SEQ
    if not isinstance(scope, dict):
        return None
    with _GROUP_METRICS_LOCK:
        _WAIT_SEQ += 1
        token = _WAIT_SEQ
        ent = _GROUP_METRICS.setdefault(
            (scope.get("model"), scope.get("group_id")),
            {"active": 0, "waiting": 0, "waiting_since": {}})
        ent["gpus"] = sorted(_scope_gpu_set(scope))
        ent["waiting"] = int(ent.get("waiting") or 0) + 1
        ws = ent.get("waiting_since")
        if not isinstance(ws, dict):
            ws = {}
            ent["waiting_since"] = ws
        ws[token] = time.monotonic()
        return token


def _group_wait_leave(scope, token):
    if not isinstance(scope, dict) or token is None:
        return
    with _GROUP_METRICS_LOCK:
        ent = _GROUP_METRICS.get((scope.get("model"), scope.get("group_id")))
        if not ent:
            return
        ws = ent.get("waiting_since")
        if isinstance(ws, dict):
            ws.pop(token, None)
        else:
            ent["waiting_since"] = {}
        ent["waiting"] = max(0, int(ent.get("waiting") or 0) - 1)


def _group_metrics_snapshot(model, gid):
    with _GROUP_METRICS_LOCK:
        ent = _GROUP_METRICS.get((model, gid))
        if not ent:
            return {"active": 0, "waiting": 0, "oldest_wait_s": 0.0}
        waiting = int(ent.get("waiting") or 0)
        oldest = 0.0
        ws = ent.get("waiting_since")
        if isinstance(ws, dict) and ws:
            oldest = max(0.0, time.monotonic() - min(float(v) for v in ws.values()))
        elif isinstance(ws, list) and ws:
            oldest = max(0.0, time.monotonic() - min(float(v) for v in ws))
        return {"active": int(ent.get("active") or 0),
                "waiting": waiting,
                "oldest_wait_s": round(oldest, 3)}


def _admit_can_run_locked(scope):
    owner = (scope.get("model"), scope.get("group_id"))
    gpus = sorted({int(g) for g in (scope.get("gpus") or [])})
    my_gpus = set(gpus)
    my_gid = scope.get("group_id")
    with _GROUP_METRICS_LOCK:
        ent = _GROUP_METRICS.get(owner)
        active = int((ent or {}).get("active") or 0)
        # 同 gid/重叠 GPU 的其它 ASR 模型 active（含加载中窗口）互斥
        others = []
        for k, other in _GROUP_METRICS.items():
            if k == owner:
                continue
            oa = int(other.get("active") or 0)
            if oa <= 0:
                continue
            og = other.get("gpus")
            ogpus = ({int(x) for x in og if not isinstance(x, bool)}
                     if isinstance(og, list) else None)
            others.append((k, ogpus))
    if active >= max(1, int(scope.get("workers") or 1)):
        return False
    sw_star = _SWITCH_OWNERS.get("*")
    if isinstance(sw_star, dict) and sw_star.get("model") != scope.get("model"):
        return False
    for g in gpus:
        owners = _GPU_OWNERS.get(g) or {}
        if any(k != owner for k in owners):
            return False
        sw = _SWITCH_OWNERS.get(g)
        if isinstance(sw, dict) and sw.get("model") != scope.get("model"):
            return False
    for k, ogpus in others:
        if ogpus is None:
            ogpus = _scope_gpus_for(k[0], k[1])
        if k[1] == my_gid or (ogpus & my_gpus):
            return False
    return True


def _ticket_resource_keys(t):
    """票据互斥资源键：域级 gid + 每个 GPU（用于同资源 FIFO 准入）。"""
    scope = t.get("scope")
    if scope is None:
        gpus = t.get("gpus") or []
        return {("gpu", int(g)) for g in gpus if not isinstance(g, bool)}
    gid = str(scope.get("group_id") or "")
    keys = set()
    if gid:
        keys.add(("gid", gid))
    for g in scope.get("gpus") or []:
        if not isinstance(g, bool):
            try:
                keys.add(("gpu", int(g)))
            except (TypeError, ValueError):
                pass
    return keys


def _admit_dispatch_locked():
    # 按队列顺序授予所有当前可并行的票据（不同 GPU 可同时放行）
    for t in list(_ADMIT_QUEUE):
        if t not in _ADMIT_QUEUE:
            continue
        scope = t.get("scope")
        if scope is None:
            # legacy raw GPU 归属票据
            owner = t["owner"]
            gpus = t["gpus"]
            if any(any(k != owner for k in (_GPU_OWNERS.get(g) or {}))
                   for g in gpus):
                continue
            sw_star = _SWITCH_OWNERS.get("*")
            if isinstance(sw_star, dict) and sw_star.get("model") != owner[0]:
                continue
            if any(isinstance(_SWITCH_OWNERS.get(g), dict)
                   and _SWITCH_OWNERS[g].get("model") != owner[0]
                   for g in gpus):
                continue
            for g in gpus:
                d = _GPU_OWNERS.setdefault(g, {})
                d[owner] = int(d.get(owner) or 0) + 1
            _ADMIT_QUEUE.remove(t)
            t["granted"] = True
            _ADMIT_CV.notify_all()
            continue
        # 同 gid/重叠 GPU 的其它组票据必须 FIFO：更早的等待票据未放行前
        # 不允许后到的不同模型/组插队（旧模型 active/waiting 排空后再切换）。
        my_keys = _ticket_resource_keys(t)
        earlier_conflict = False
        for other_t in _ADMIT_QUEUE:
            if other_t is t:
                break
            if other_t.get("scope") is None:
                continue
            if _ticket_resource_keys(other_t) & my_keys:
                earlier_conflict = True
                break
        if earlier_conflict:
            continue
        if not _admit_can_run_locked(scope):
            continue
        owner = (scope.get("model"), scope.get("group_id"))
        for g in sorted({int(x) for x in (scope.get("gpus") or [])}):
            d = _GPU_OWNERS.setdefault(g, {})
            d[owner] = int(d.get(owner) or 0) + 1
        with _GROUP_METRICS_LOCK:
            ent = _GROUP_METRICS.setdefault(owner, {
                "active": 0, "waiting": 0, "waiting_since": {}})
            ent["gpus"] = sorted(_scope_gpu_set(scope))
            ws = ent.get("waiting_since")
            if isinstance(ws, dict):
                ws.pop(t.get("token"), None)
            elif isinstance(ws, list):
                if ws:
                    ws.pop(0)
                else:
                    ent["waiting_since"] = {}
                ws = ent["waiting_since"]
            ent["waiting"] = max(0, int(ent.get("waiting") or 0) - 1)
            ent["active"] = int(ent.get("active") or 0) + 1
        _ADMIT_QUEUE.remove(t)
        global _ADMIT_WAITING
        _ADMIT_WAITING = max(0, _ADMIT_WAITING - 1)
        t["granted"] = True
        _ADMIT_CV.notify_all()


def _admit_release(scope):
    owner = (scope.get("model"), scope.get("group_id"))
    with _ADMIT_CV:
        for g in sorted({int(x) for x in (scope.get("gpus") or [])}):
            d = _GPU_OWNERS.get(g)
            if not d:
                continue
            n = int(d.get(owner, 0) or 0) - 1
            if n > 0:
                d[owner] = n
            else:
                d.pop(owner, None)
            if not d:
                _GPU_OWNERS.pop(g, None)
        with _GROUP_METRICS_LOCK:
            ent = _GROUP_METRICS.get(owner)
            if ent:
                ent["active"] = max(0, int(ent.get("active") or 0) - 1)
        _admit_dispatch_locked()


def _admit_waiting_total():
    with _ADMIT_CV:
        return int(_ADMIT_WAITING)


@contextlib.contextmanager
def _admit_scope(scope, timeout_s=None):
    """组作用域准入：组容量 workers + 目标 GPU 冲突互斥 + 全局等待上限。

    waiting/active 指标覆盖完整等待/执行窗口（不再漏计调度等待）。
    """
    global _ADMIT_SEQ, _ADMIT_WAITING
    if timeout_s is None:
        try:
            timeout_s = float(_sched_params()[1])
        except (TypeError, ValueError):
            timeout_s = 600.0
    deadline = time.time() + timeout_s if timeout_s > 0 else None
    # 先读取 legacy scheduler 等待数（避免在持 _ADMIT_CV 时取 scheduler 锁）
    try:
        legacy_sw = int(_sched.snapshot().get("waiting") or 0)
        limit = int(_sched_params()[0])
    except Exception:
        legacy_sw, limit = 0, 0
    token = _group_wait_enter(scope)
    ticket = None
    with _ADMIT_CV:
        if limit > 0 and legacy_sw + _ADMIT_WAITING >= limit:
            _group_wait_leave(scope, token)
            raise queue_sched.QueueFull(limit, legacy_sw + _ADMIT_WAITING)
        _ADMIT_SEQ += 1
        ticket = {"seq": _ADMIT_SEQ, "scope": scope, "token": token,
                  "submitted": time.time(), "granted": False}
        _ADMIT_QUEUE.append(ticket)
        _ADMIT_WAITING += 1
        _admit_dispatch_locked()
        while not ticket["granted"]:
            if deadline is not None:
                left = deadline - time.time()
                if left <= 0:
                    if ticket in _ADMIT_QUEUE:
                        _ADMIT_QUEUE.remove(ticket)
                        _ADMIT_WAITING = max(0, _ADMIT_WAITING - 1)
                    _group_wait_leave(scope, token)
                    _admit_dispatch_locked()
                    _ADMIT_CV.notify_all()
                    raise queue_sched.QueueTimeout(
                        f"asr:{scope.get('model')}:{scope.get('group_id')}",
                        time.time() - ticket["submitted"], 0)
                _ADMIT_CV.wait(min(left, 0.1))
            else:
                _ADMIT_CV.wait(0.1)
    try:
        yield
    finally:
        _admit_release(scope)


@contextlib.contextmanager
def _admit_raw_gpu_owner(model, gpus, timeout_s=None):
    """legacy 请求的 GPU 归属登记（不经组容量，仅防与组作用域同卡并发）。"""
    global _ADMIT_SEQ
    if timeout_s is None:
        try:
            timeout_s = float(_sched_params()[1])
        except (TypeError, ValueError):
            timeout_s = 600.0
    deadline = time.time() + timeout_s if timeout_s > 0 else None
    owner = (model, "__legacy__")
    gset = sorted({int(g) for g in (gpus or [])})
    if not gset:
        yield
        return
    ticket = None
    with _ADMIT_CV:
        sw_star = _SWITCH_OWNERS.get("*")
        sw_busy = (isinstance(sw_star, dict)
                   and sw_star.get("model") != model)
        if not sw_busy and not any(
                any(k != owner for k in (_GPU_OWNERS.get(g) or {}))
                for g in gset) and not any(
                isinstance(_SWITCH_OWNERS.get(g), dict)
                and _SWITCH_OWNERS[g].get("model") != model
                for g in gset):
            for g in gset:
                d = _GPU_OWNERS.setdefault(g, {})
                d[owner] = int(d.get(owner) or 0) + 1
        else:
            _ADMIT_SEQ += 1
            ticket = {"seq": _ADMIT_SEQ, "scope": None, "owner": owner,
                      "gpus": gset, "granted": False}
            _ADMIT_QUEUE.append(ticket)
            _admit_dispatch_locked()
            while not ticket["granted"]:
                if deadline is not None:
                    left = deadline - time.time()
                    if left <= 0:
                        if ticket in _ADMIT_QUEUE:
                            _ADMIT_QUEUE.remove(ticket)
                        _admit_dispatch_locked()
                        _ADMIT_CV.notify_all()
                        raise queue_sched.QueueTimeout(
                            f"asr:{model}", 0, 0)
                    _ADMIT_CV.wait(min(left, 0.1))
                else:
                    _ADMIT_CV.wait(0.1)
    try:
        yield
    finally:
        with _ADMIT_CV:
            for g in gset:
                d = _GPU_OWNERS.get(g)
                if not d:
                    continue
                n = int(d.get(owner, 0) or 0) - 1
                if n > 0:
                    d[owner] = n
                else:
                    d.pop(owner, None)
                if not d:
                    _GPU_OWNERS.pop(g, None)
            _admit_dispatch_locked()


def _next_base(model):
    base = WORKERS[model]["port"]
    higher = [w["port"] for m, w in WORKERS.items()
              if m != model and w["port"] > base]
    return min(higher) if higher else 65535


def _gpu_port_base(model, gpu):
    """按 (model, gpu) 固定端口块起点（与配置顺序/其它 GPU 存在无关）。

    每卡固定块宽 = per_card_max（配置 worker 数缩减/删除其它卡不改变
    本卡端口）；溢出模型端口区间返回 None（fail-closed）。
    """
    try:
        info = WORKERS[model]
        g = int(gpu)
        if g < 0:
            return None
        stride = max(1, int(info.get("per_card_max") or 64))
        port = int(info["port"]) + g * stride
    except (KeyError, TypeError, ValueError):
        return None
    next_base = _next_base(model)
    if (port <= 0 or port + stride > next_base
            or port + stride > 65536):
        return None
    return port


def _pool(model):
    cfg = (_settings().get("asr_models") or {}).get(model) or {}
    info = WORKERS[model]
    permax = max(1, int(info.get("per_card_max") or 64))
    next_base = _next_base(model)
    wm = cfg.get("workers_map")
    per_gpu = {}
    if isinstance(wm, dict) and wm:
        allowed = None
        if isinstance(cfg.get("gpus"), list):
            allowed = set()
            for raw_g in cfg.get("gpus") or []:
                if isinstance(raw_g, bool):
                    continue
                try:
                    gi = int(raw_g)
                except (TypeError, ValueError):
                    continue
                if gi >= 0:
                    allowed.add(gi)
        normalized = {}
        for k, raw_n in wm.items():
            if isinstance(k, bool) or isinstance(raw_n, bool):
                return []
            if isinstance(k, float) and not k.is_integer():
                return []
            if isinstance(raw_n, float) and not raw_n.is_integer():
                return []
            try:
                g = int(str(k).strip())
                n = int(str(raw_n).strip())
            except (TypeError, ValueError):
                return []
            if g < 0 or n < 0:
                return []
            # 规范键（"0" 与 0）重复视为歧义配置，fail-closed 拒绝
            if g in normalized:
                return []
            normalized[g] = n
        for g, n in sorted(normalized.items()):
            if allowed is not None and g not in allowed:
                continue
            n = min(n, permax)
            if n > 0:
                per_gpu[g] = n
    else:
        gpus = []
        for raw_g in (cfg.get("gpus") or []):
            if isinstance(raw_g, bool):
                continue
            try:
                g = int(raw_g)
            except (TypeError, ValueError):
                continue
            if g >= 0 and g not in gpus:
                gpus.append(g)
        try:
            per = int(cfg.get("workers") or 0)
        except (TypeError, ValueError):
            per = 0
        if not gpus or per <= 0:
            return []
        per = min(per, permax)
        for g in sorted(gpus):
            per_gpu[g] = per
    if not per_gpu:
        return []
    out = []
    seen_ports = set()
    for g in sorted(per_gpu):
        n = min(int(per_gpu[g]), permax)
        start = _gpu_port_base(model, g)
        if start is None or n <= 0:
            return []
        for i in range(n):
            port = start + i
            # 每个 port 必须在 [start, start+permax) 块内、不越 next_base 且不重叠
            if (port >= start + permax or port >= next_base
                    or port > 65535 or port in seen_ports):
                return []
            seen_ports.add(port)
            out.append({"port": port, "gpus": [g]})
    if len(out) > 64:
        return []
    return out


def _configured_groups():
    """从本机 settings 的 asr_models 推导不可变组（与 _pool 同口径，含 per_card_max 裁剪）。"""
    try:
        raw = (_settings().get("asr_models") or {})
    except Exception:
        raw = {}
    if not isinstance(raw, dict):
        return []
    out = []
    for model in WORKERS:
        row = raw.get(model)
        if not isinstance(row, dict):
            continue
        if row.get("enabled") is False:
            continue
        base = _pool(model)
        per_gpu = {}
        for w in base:
            if not w.get("gpus"):
                continue
            g = int(w["gpus"][0])
            per_gpu[g] = per_gpu.get(g, 0) + 1
        for g in sorted(per_gpu):
            n = per_gpu[g]
            if n <= 0:
                continue
            out.append({"model": model,
                        "group_id": placement.make_group_id("ASR", [g]),
                        "gpus": [g], "workers": n})
    out.sort(key=lambda e: (e["model"], e["group_id"]))
    return out


def _known_groups_for_model(model):
    """配置组 + 托管/历史组（配置变更后旧组仍可观测/卸载/核验）。"""
    by_gid = {}
    for g in _configured_groups():
        if g["model"] == model:
            by_gid[g["group_id"]] = {
                "model": model, "group_id": g["group_id"],
                "gpus": list(g["gpus"]), "workers": int(g["workers"]),
                "port_gpus": {}}
    with _pool_lock:
        managed = {k: dict(v) for k, v in _MANAGED_GROUPS.items()
                   if k[0] == model}
        known = {k: dict(v) for k, v in _KNOWN_GROUPS.items()
                 if k[0] == model}
    for source in (known, managed):
        for (_m, gid), ent in source.items():
            if gid in by_gid:
                # 当前配置组只使用当前 _pool 形状/端口，不继承历史 port_gpus
                continue
            by_gid[gid] = {
                "model": model, "group_id": gid,
                "gpus": sorted(int(x) for x in (ent.get("gpus") or [])),
                "workers": int(ent.get("workers") or 0),
                "port_gpus": dict(ent.get("port_gpus") or {}),
            }
    out = []
    for ent in by_gid.values():
        if not ent.get("gpus") or int(ent.get("workers") or 0) <= 0:
            continue
        out.append(ent)
    out.sort(key=lambda e: e["group_id"])
    return out


def _group_ports_for_scope(model, scope):
    """定位组 workers 端口（当前配置 + 托管/历史元数据 + 真实跟踪进程）。

    端口按 per-GPU 固定块分配，不同 GPU/组端口永不相交；旧配置 GPU 的
    托管端口在旧组释放前一直保留且不会被新 GPU 复用。定位时同时按 gpus
    过滤当前池与跟踪进程，避免误把其它 GPU 新 worker 当作旧组端口。
    """
    gpus = set(int(g) for g in (scope.get("gpus") or []))
    gid = scope.get("group_id")
    ports = set()
    with _pool_lock:
        ent = _MANAGED_GROUPS.get((model, gid)) or _KNOWN_GROUPS.get(
            (model, gid))
        if ent and set(int(g) for g in (ent.get("gpus") or [])) == gpus:
            ports.update(int(p) for p in (ent.get("ports") or []))
            pg = ent.get("port_gpus") or {}
            for p, gs in pg.items():
                if gs and set(int(g) for g in gs) <= gpus:
                    ports.add(int(p))
        for w in _pool(model):
            wg = set(int(g) for g in (w.get("gpus") or []))
            if wg and wg <= gpus:
                ports.add(int(w["port"]))
        for (m, port), pg in _proc_gpus.items():
            if m == model and pg and set(int(g) for g in pg) <= gpus:
                p = _procs.get((m, port))
                if p is None or p.poll() is None:
                    ports.add(int(port))
        for (m, port), p in _procs.items():
            if (m == model and p is not None and p.poll() is None
                    and int(port) not in ports):
                pg = _proc_gpus.get((m, port))
                if pg and set(int(g) for g in pg) <= gpus:
                    ports.add(int(port))
    return sorted(ports)


def _model_worker_specs(model):
    """模型当前配置池 + 真实跟踪进程端口的 worker 视图（按实际进程用卡归属）。

    - 当前配置端口来自 _pool（稳定 per-GPU 映射）；
    - 存活跟踪进程优先使用 _proc_gpus 启动时实际 GPU 记录（不按当前配置反推）；
    - 已停止/释放的旧端口不保留（避免污染心跳 shape/loaded）。
    """
    specs = {}
    for w in _pool(model):
        specs[int(w["port"])] = {
            "port": int(w["port"]),
            "gpus": [int(g) for g in (w.get("gpus") or [])]}
    with _pool_lock:
        for (m, port), p in _procs.items():
            if m != model or p is None or p.poll() is not None:
                continue
            pg = _proc_gpus.get((m, int(port)))
            if not pg:
                continue
            specs[int(port)] = {
                "port": int(port),
                "gpus": [int(g) for g in pg]}
        for (m, port), pg in _proc_gpus.items():
            if m != model or not pg:
                continue
            key = (m, int(port))
            p = _procs.get(key)
            if p is not None and p.poll() is not None:
                continue
            if p is None:
                continue
            specs[int(port)] = {
                "port": int(port),
                "gpus": [int(g) for g in pg]}
    return [specs[k] for k in sorted(specs)]


def _ports_active_checked(model, ports):
    """指定端口 active 合计；健康存在但 active 缺失/非法返回 None（不确定忙）。"""
    total = 0
    for port in ports:
        h = _health(int(port), model)
        if not isinstance(h, dict):
            continue
        act = _worker_active(h)
        if act is None:
            return None
        total += act
    return total


def _queue_groups_snapshot():
    out = []
    seen = set()
    for g in _configured_groups():
        key = (g["model"], g["group_id"])
        seen.add(key)
        m = _group_metrics_snapshot(*key)
        out.append({"model": g["model"], "group_id": g["group_id"],
                    "gpus": list(g["gpus"]), "workers": int(g["workers"]),
                    "active": int(m["active"]), "waiting": int(m["waiting"]),
                    "oldest_wait_s": float(m["oldest_wait_s"])})
    models = sorted(set(WORKERS) | {k[0] for k in _KNOWN_GROUPS}
                    | {k[0] for k in _MANAGED_GROUPS}
                    | {k[0] for k in _GROUP_METRICS})
    for model in models:
        for g in _known_groups_for_model(model):
            key = (model, g["group_id"])
            if key in seen:
                continue
            seen.add(key)
            m = _group_metrics_snapshot(*key)
            out.append({"model": model, "group_id": g["group_id"],
                        "gpus": list(g["gpus"]),
                        "workers": int(g["workers"]),
                        "active": int(m["active"]),
                        "waiting": int(m["waiting"]),
                        "oldest_wait_s": float(m["oldest_wait_s"])})
    out.sort(key=lambda e: (e["model"], e["group_id"]))
    return out


def _url(port, path):
    return f"http://127.0.0.1:{port}{path}"


def _health(port, model=None):
    try:
        r = requests.get(_url(port, "/health"), timeout=5)
        if r.status_code != 200:
            return None
        d = r.json()
        if not d.get("ok"):
            return None
        if model and d.get("model") != model:
            return None
        return d
    except Exception:
        return None


def _is_draining(model, port):
    with _pool_lock:
        return (model, port) in _draining


def _alive_workers(model, workers=None):
    pool = _pool(model) if workers is None else workers
    return [w for w in pool
            if not _is_draining(model, w["port"])
            and _health(w["port"], model)]


def _loaded_workers(model, workers=None):
    pool = _pool(model) if workers is None else workers
    return [w for w in pool
            if not _is_draining(model, w["port"])
            and (_health(w["port"], model) or {}).get("loaded")]


def _free_mem(gpu):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"], text=True)
        return int(out.strip())
    except Exception:
        return None


def _bff_image_busy():
    """BFF 图像侧状态：True=忙，False=空闲，None=不可达/鉴权失败。"""
    try:
        r = requests.get(BFF_STATUS, headers=_bff_headers(), verify=BFF_CA,
                         timeout=5)
        if r.status_code != 200:
            return None
        d = r.json()
        if not isinstance(d, dict):
            return None
        return bool(d.get("busy") or d.get("switching")
                    or int(d.get("active") or 0) > 0)
    except Exception:
        return None


def _bff_image_busy_on_gpus(gpus):
    """图像后端是否在目标 GPU 上忙；None=不可达/不完整（调用方保守处理）。"""
    try:
        r = requests.get(BFF_STATUS, headers=_bff_headers(), verify=BFF_CA,
                         timeout=5)
        if r.status_code != 200:
            return None
        d = r.json()
        if not isinstance(d, dict):
            return None
        busy = bool(d.get("busy") or d.get("switching")
                    or int(d.get("active") or 0) > 0)
        if not busy:
            return False
        info = d.get("image_gpus")
        if isinstance(info, dict):
            bg = info.get("busy_gpus")
            if bg is None:
                return True
            try:
                if isinstance(bg, bool) or not isinstance(bg, list):
                    return True
                bgset = {int(x) for x in bg
                         if not isinstance(x, bool) and int(x) >= 0}
            except (TypeError, ValueError):
                return True
            return bool(bgset & set(int(g) for g in gpus))
        return True
    except Exception:
        return None


def _bff_release_image_backends(gpus=None):
    """请 BFF 停掉图像后端（ComfyUI/直连），释放常驻显存。

    带 gpus 时仅让目标卡上的图像服务让路（BFF 按 GPU 冲突收敛）。
    """
    if not BFF_ADMIN_KEY and not NODE_TOKEN:
        return False
    hdrs = _bff_headers({"Authorization": f"Bearer {BFF_ADMIN_KEY}"}
                        if BFF_ADMIN_KEY else {})
    body = {"domain": "ASR"}
    if gpus is not None:
        body["gpus"] = sorted(int(g) for g in gpus)
    try:
        r = requests.post(BFF_BASE + "/api/internal/image/release", json=body,
                          timeout=120, verify=BFF_CA, headers=hdrs)
        return r.status_code == 200
    except Exception:
        return False


def _gpu_total(idx):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(idx), "--query-gpu=memory.total",
             "--format=csv,noheader,nounits"], text=True).strip()
        return int(out)
    except Exception:
        return None


def _ensure_image_free(model, pool, wait_s=300):
    """加载 ASR worker 前确保图像后端让路。

    图像（ComfyUI/直连）常驻时会把卡占满，`_start` 的显存检查会拒绝启动
    （实测 qwen3-asr 5752 CUDA OOM，GPU0 只剩 4MB，只有 GPU1 的 2 个 worker
    起来）。跨域互斥：无论显存是否充足，都先等图像空闲并请 BFF 释放，
    不再以“显存不足”作为释放条件。
    """
    info = WORKERS[model]
    need = {}
    for w in pool:
        g = w["gpus"][0]
        need[g] = need.get(g, 0) + int(info.get("mem") or 0) + 1024

    def ok():
        for g, n in need.items():
            free = _free_mem(g)
            if free is None or free < n:
                return False
        return True

    # 容量守卫：需求本身放不下时直接失败，不做无意义的驱逐
    for g, n in need.items():
        total = _gpu_total(g)
        if total is not None and n > total:
            print(f"[sched] {model} GPU{g} 需求 {n}MB 超过总显存 {total}MB", flush=True)
            return
    # 等图像空闲后再释放，避免打断在途图像；一直忙则放弃（加载交给 503）
    target_gpus = sorted(need)
    image_idle = False
    deadline = time.time() + wait_s
    while time.time() < deadline:
        busy = _bff_image_busy_on_gpus(target_gpus)
        if busy is None:                 # BFF 不可达：按原逻辑直接尝试
            return
        if not busy:
            image_idle = True
            break
        time.sleep(2)
    if not image_idle:
        return
    _bff_release_image_backends(target_gpus)
    t2 = time.time() + 90
    while time.time() < t2:
        if ok():
            return
        time.sleep(2)


def _evict_idle_asr(exclude):
    """ASR 模型之间按需让位：只卸载 active=0 的其它 ASR 实例，不动 TTS/IMG。
    租约托管组不被自动驱逐（仅 legacy 端口可被让位）。"""
    for other in WORKERS:
        if other == exclude or not WORKERS[other].get("available"):
            continue
        managed = _managed_ports(other)
        for w in _pool(other):
            if w["port"] in managed:
                continue
            h = _health(w["port"], other) or {}
            if not h.get("loaded"):
                continue
            try:
                if int(h.get("active") or 0) > 0:
                    continue
            except (TypeError, ValueError):
                continue
            try:
                requests.post(_url(w["port"], "/unload"), timeout=30)
            except Exception:
                pass


def _ensure_lock(model):
    with _ensure_locks_guard:
        return _ensure_locks.setdefault(model, threading.Lock())


def _gpu_load_lock(gpu):
    with _gpu_load_guard:
        return _gpu_load_locks.setdefault(int(gpu), threading.Lock())


def _gpu_ensure_lock(gpu):
    with _gpu_ensure_guard:
        return _gpu_ensure_locks.setdefault(int(gpu), threading.RLock())


@contextlib.contextmanager
def _ensure_locks_for(workers):
    """按目标 GPU 排序获取 ensure 锁（不是整模型锁）：不同卡组可并发加载。"""
    gpus = sorted({int(g) for w in workers for g in (w.get("gpus") or [])})
    locks = [_gpu_ensure_lock(g) for g in gpus]
    acquired = []
    try:
        for lk in locks:
            if not lk.acquire(timeout=ASR_SWITCH_WAIT):
                raise TimeoutError("ensure lock busy")
            acquired.append(lk)
        yield
    finally:
        for lk in reversed(acquired):
            lk.release()


def _model_active(model, workers=None):
    total = 0
    for w in _loaded_workers(model, workers):
        h = _health(w["port"], model) or {}
        try:
            total += max(0, int(h.get("active") or 0))
        except (TypeError, ValueError):
            pass
    return total


def _proc_alive(model, port):
    """跟踪表中该 (model, port) 是否有存活进程。"""
    try:
        with _pool_lock:
            p = _procs.get((model, int(port)))
        return p is not None and p.poll() is None
    except Exception:
        return False


def _workers_active_checked(model, workers):
    """目标 workers 的 active 合计；探针失败/字段非法返回 None（视为不确定忙）。

    跟踪存活但 /health 不可用/非 dict 的 worker 一律按不确定忙处理（None），
    绝不当作空闲跳过卸载/停止核验。
    """
    total = 0
    for w in workers:
        port = int(w["port"])
        if _is_draining(model, port):
            if _proc_alive(model, port):
                return None
            continue
        h = _health(port, model)
        if not isinstance(h, dict):
            # None=不可达（若有跟踪进程则忙） / 非 None 非 dict=探针畸形一律忙
            if h is not None or _proc_alive(model, port):
                return None
            continue
        act = _worker_active(h)
        if act is None:
            return None
        if not h.get("loaded"):
            total += act
            continue
        total += act
    return total


def _unload_model(model, ports=None, clear_last=True):
    """卸载 ASR 模型或指定端口 workers；调用方必须确认 active=0。"""
    if ports is None:
        target_ports = [w["port"] for w in _pool(model)]
    else:
        target_ports = sorted({int(p) for p in ports})
    for port in target_ports:
        try:
            requests.post(_url(port, "/unload"), timeout=30)
        except Exception:
            pass
    if clear_last:
        with _last_lock:
            _last_used.pop(model, None)


def _proc_owned(p):
    """确认 pid 仍是本网关拉起的 ASR worker，避免 PID 复用误杀。"""
    try:
        with open(f"/proc/{p.pid}/cmdline", "rb") as f:
            cmd = f.read().decode("utf-8", "ignore")
        if "asr_multi.workers" not in cmd:
            return False
        return os.stat(f"/proc/{p.pid}").st_uid == os.getuid()
    except OSError:
        return False


def _worker_active(h):
    """健康探针的 active；探针失败/字段异常返回 None（视为“不确定=忙”）。"""
    if not isinstance(h, dict) or "active" not in h:
        return None
    try:
        return max(0, int(h.get("active") or 0))
    except (TypeError, ValueError):
        return None


def _tracked_ports(model):
    """当前池 + 跟踪表里该模型的全部端口（设置改动后仍能清理旧 worker）。"""
    with _pool_lock:
        ports = {k[1] for k in _procs if k[0] == model}
    ports.update(w["port"] for w in _pool(model))
    return sorted(ports)


def _stop_workers(model, force=False, ports=None):
    """显式卸载时连 worker 进程一起停：模型卸载后每个 worker 仍占约 4.7GB
    CUDA 上下文，只有退出进程才能把显存还给图像/TTS。

    默认只停“健康探针明确 active=0”且 cmdline/uid 校验通过的进程；
    探针失败按忙处理。force=True 仅用于网关退出（在途请求已无法完成）。
    ports 指定时只处理这些端口（draining 对账单端口回收复用）。
    """
    import signal
    to_kill = []
    targets = (_tracked_ports(model) if ports is None
               else sorted({int(p) for p in ports}))
    for port in targets:
        key = (model, port)
        with _pool_lock:
            p = _procs.get(key)
        if p is None or p.poll() is not None:
            if p is not None:
                with _pool_lock:
                    if _procs.get(key) is p:
                        _procs.pop(key, None)
                        _proc_gpus.pop(key, None)
            continue
        if not force:
            act = _worker_active(_health(port, model))
            if act is None or act > 0:
                continue          # 不确定或在途，保留
        if not _proc_owned(p):
            logger.warning("worker pid=%s 校验失败，保留跟踪不杀", p.pid)
            continue
        to_kill.append((key, p))
    for _key, p in to_kill:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except Exception:
            try:
                p.terminate()
            except Exception:
                pass
    deadline = time.time() + 10
    for _key, p in to_kill:
        while p.poll() is None and time.time() < deadline:
            time.sleep(0.2)
        if p.poll() is None and _proc_owned(p):
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
    # 只在确认退出后移除跟踪；按对象身份删，避免误删同 key 的新进程
    with _pool_lock:
        for key, p in to_kill:
            if p.poll() is not None and _procs.get(key) is p:
                _procs.pop(key, None)
                _proc_gpus.pop(key, None)
                _draining.pop(key, None)
            elif p.poll() is None:
                logger.warning("worker %s 未能停止，保留跟踪", key)


def _drain_timeout_s():
    """draining 超时（仅告警，不强制 kill），可用 ASR_DRAIN_TIMEOUT_S 覆盖。"""
    try:
        return max(1.0, float(os.environ.get("ASR_DRAIN_TIMEOUT_S", "3600")))
    except (TypeError, ValueError):
        return 3600.0


def _reconcile_draining(model):
    """按模型对账：跟踪表里不属于当前 pool 的端口标记 draining，空闲即回收。

    - 配置不变时 stale 为空，不探测、不停止（行为与旧版一致）；
    - settings.json 读失败时跳过本轮，避免瞬时读错把整池误判为缩池；
    - 探针失败或 active>0 视为忙，保留到下次；
    - 端口重新进入新 pool 时仍保留 draining，旧进程退出前不复用；
    - 超时只告警一次，不强制 kill。
    """
    if not _settings_readable():
        return
    try:
        pool = _pool(model)
    except Exception:
        return
    cur = {w["port"]: tuple(w["gpus"]) for w in pool}
    now = time.time()
    timeout = _drain_timeout_s()
    with _pool_lock:
        for key in list(_draining):
            if key[0] != model:
                continue
            ent = _draining[key]
            p = _procs.get(key)
            if p is None or p.poll() is not None:
                _draining.pop(key, None)
                if p is not None and _procs.get(key) is p:
                    _procs.pop(key, None)
                    _proc_gpus.pop(key, None)
                continue
            if ent.get("pid") is not None and p.pid != ent["pid"]:
                _draining.pop(key, None)
        tracked = {k[1] for k in _procs if k[0] == model}
        for port in tracked - set(cur):
            key = (model, port)
            if key not in _draining:
                p = _procs.get(key)
                _draining[key] = {"since": now,
                                  "pid": p.pid if p is not None else None,
                                  "warned": False}
                logger.warning("[drain] %s:%s 已移出池 -> draining", model, port)
        # 同端口换卡：旧进程也不能复用
        for port, gpus in cur.items():
            key = (model, port)
            old = _proc_gpus.get(key)
            p = _procs.get(key)
            if (p is not None and p.poll() is None and old is not None
                    and tuple(old) != gpus and key not in _draining):
                _draining[key] = {"since": now, "pid": p.pid, "warned": False}
                logger.warning("[drain] %s:%s 卡配置变化 -> draining",
                               model, port)
        pending = [(k, dict(_draining[k])) for k in _draining if k[0] == model]

    for key, ent in pending:
        model_, port = key
        with _pool_lock:
            ent = _draining.get(key)
            p = _procs.get(key)
        if ent is None:
            continue
        if p is None or p.poll() is not None:
            with _pool_lock:
                if _procs.get(key) is p:
                    _procs.pop(key, None)
                    _proc_gpus.pop(key, None)
                _draining.pop(key, None)
            logger.info("[drain] %s:%s 旧进程已退出，回收跟踪", model_, port)
            continue
        act = _worker_active(_health(port, model_))
        if act is None or act > 0:
            if (not ent.get("warned")
                    and time.time() - float(ent.get("since") or now) >= timeout):
                with _pool_lock:
                    cur_ent = _draining.get(key)
                    if cur_ent is not None:
                        cur_ent["warned"] = True
                logger.warning("[drain] %s:%s 超过 %.0fs 仍未空闲(active=%s)，"
                               "仅告警保留", model_, port, timeout, act)
            continue
        # 复用 _stop_workers 的安全校验（active=0、cmdline/uid、身份比对）
        _stop_workers(model_, force=False, ports=[port])
        with _pool_lock:
            p2 = _procs.get(key)
            done = p2 is None or p2.poll() is not None
            if done and (p2 is p or p2 is None):
                _draining.pop(key, None)
        logger.info("[drain] %s:%s 已空闲 -> 停止并回收", model_, port)


def _workers_alive(model):
    """模型是否仍有存活 worker（跟踪表 ∪ 当前池端口）。"""
    with _pool_lock:
        for (m, _port), p in _procs.items():
            if m == model and p is not None and p.poll() is None:
                return True
    for port in _tracked_ports(model):
        h = _health(port, model)
        if h and h.get("ok"):
            return True
    return False


def _model_metrics_active(model):
    with _GROUP_METRICS_LOCK:
        return any(k[0] == model and int(ent.get("active") or 0) > 0
                   for k, ent in _GROUP_METRICS.items())


def _model_has_active_owner_locked(model, gpus=None, legacy=False):
    """调用方持 _ADMIT_CV：当前模型是否已持有 active 准入/GPU owner。"""
    if _model_metrics_active(model):
        return True
    if legacy or gpus is None:
        owner_sets = list(_GPU_OWNERS.values())
    else:
        owner_sets = [_GPU_OWNERS.get(g) or {} for g in gpus]
    for owners in owner_sets:
        if any(k[0] == model for k in owners):
            return True
    return False


def _model_has_active_owner(model, gpus=None, legacy=False):
    with _ADMIT_CV:
        return _model_has_active_owner_locked(
            model, gpus=gpus, legacy=legacy)


def _other_group_metrics_busy(model, target_gpus, gid=None,
                              include_waiting=True):
    """其它 ASR 模型在目标卡/同域级 gid 上是否仍有 active（/waiting）。

    target_gpus=None 表示 legacy 整模型语义（任意 GPU 的其它模型均算冲突）。
    """
    target = (None if target_gpus is None
              else {int(g) for g in (target_gpus or [])
                    if not isinstance(g, bool)})
    with _GROUP_METRICS_LOCK:
        items = []
        for k, ent in _GROUP_METRICS.items():
            if k[0] == model:
                continue
            a = int(ent.get("active") or 0)
            w = int(ent.get("waiting") or 0)
            if a <= 0 and (not include_waiting or w <= 0):
                continue
            og = ent.get("gpus")
            ogpus = ({int(x) for x in og if not isinstance(x, bool)}
                     if isinstance(og, list) else None)
            items.append((k, ogpus))
    for k, ogpus in items:
        if ogpus is None:
            ogpus = _scope_gpus_for(k[0], k[1])
        if (gid and k[1] == gid) or target is None or (ogpus & target):
            return True
    return False


def _conflicting_workers_for_model(other, target_set, gid=None):
    """定位其它模型在目标卡/同域级 gid 上的全部 worker 端口（当前池+托管/历史组+跟踪进程）。"""
    ports = {}

    def _add(port, gpus, force=False):
        try:
            p = int(port)
        except (TypeError, ValueError):
            return
        try:
            gs = {int(g) for g in (gpus or [])
                  if not isinstance(g, bool)}
        except (TypeError, ValueError):
            return
        if not gs:
            return
        if force or target_set is None or (gs & target_set):
            ports.setdefault(p, gs)

    for w in _pool(other):
        _add(w.get("port"), w.get("gpus"))
    for w in _model_worker_specs(other):
        _add(w.get("port"), w.get("gpus"))
    with _pool_lock:
        for (m, gid_key), ent in list(_MANAGED_GROUPS.items()) + \
                list(_KNOWN_GROUPS.items()):
            if m != other or not isinstance(ent, dict):
                continue
            eg = {int(g) for g in (ent.get("gpus") or [])
                  if not isinstance(g, bool)}
            same_gid = bool(gid and str(gid_key) == str(gid))
            if (target_set is not None and not (eg & target_set)
                    and not same_gid):
                continue
            pg = ent.get("port_gpus") or {}
            if isinstance(pg, dict) and pg:
                for p, gs in pg.items():
                    _add(p, gs or eg, force=same_gid)
            else:
                for p in (ent.get("ports") or []):
                    _add(p, eg, force=same_gid)
        for (m, port), pg in _proc_gpus.items():
            if m != other or not pg:
                continue
            p = _procs.get((m, int(port)))
            if p is not None and p.poll() is not None:
                continue
            _add(port, pg)
    return [{"port": p, "gpus": sorted(gs)}
            for p, gs in sorted(ports.items())]


def _worker_visible(model, w):
    """worker 端口健康可见或存在跟踪存活进程（含加载中）。"""
    if _health(w["port"], model):
        return True
    with _pool_lock:
        p = _procs.get((model, int(w["port"])))
    return p is not None and p.poll() is None


def _switch_busy_state(model, target_gpus, gid=None, legacy=False):
    """其它模型是否有 active/waiting 准入或可见但未确认空闲的 worker。"""
    if legacy:
        target_set = None
    else:
        try:
            target_set = {int(g) for g in (target_gpus or [])
                          if not isinstance(g, bool)}
        except (TypeError, ValueError):
            return True
    include_waiting = not _model_has_active_owner(
        model, gpus=target_set, legacy=legacy)
    metric_target = None if legacy else target_gpus
    if _other_group_metrics_busy(model, metric_target, gid=gid,
                                 include_waiting=include_waiting):
        return True
    for other in WORKERS:
        if other == model or not WORKERS[other].get("available"):
            continue
        conf = _conflicting_workers_for_model(other, target_set, gid=gid)
        if not conf:
            continue
        visible = [w for w in conf if _worker_visible(other, w)]
        if not visible:
            continue
        act = _workers_active_checked(other, visible)
        if act is None or act > 0:
            return True
    return False


def _wait_switch_idle(model, target_gpus, gid, deadline, legacy=False):
    """在锁外等待同卡/同 gid 其它模型 active/waiting/加载排空。"""
    while True:
        if not _switch_busy_state(model, target_gpus, gid=gid, legacy=legacy):
            return True
        if time.time() >= deadline:
            return False
        time.sleep(0.25)


def _claim_switch_locked(model, gset, gid=None, legacy=False,
                         ignore_waiting=None):
    """在 _ADMIT_CV 内原子检查其它模型并在 GPU 上登记切换占位。

    当前模型已持有 active/`_GPU_OWNERS`（已准入请求内重载 worker）时必须
    忽略其它模型的 waiting 票据：其等待票据正被本模型 active 阻塞，不能互卡。
    仅无 active 的裸 /api/load 场景保留同资源 waiting 排空检查。
    """
    if ignore_waiting is None:
        ignore_waiting = _model_has_active_owner_locked(
            model, gpus=gset, legacy=legacy)
    if legacy:
        for _g, owners in _GPU_OWNERS.items():
            if any(k[0] != model for k in owners):
                return None
    else:
        for g in gset:
            owners = _GPU_OWNERS.get(g) or {}
            if any(k[0] != model for k in owners):
                return None
    for key, own in _SWITCH_OWNERS.items():
        if not isinstance(own, dict) or own.get("model") == model:
            continue
        if legacy or key == "*":
            return None
        if own.get("gid") and gid and own.get("gid") == gid:
            return None
    for g in gset:
        own = _SWITCH_OWNERS.get(g)
        if isinstance(own, dict) and own.get("model") != model:
            return None
    # 同资源等待票据（同 gid/重叠 GPU）必须排空后才允许裸切换/加载
    if not ignore_waiting:
        for t in _ADMIT_QUEUE:
            sc = t.get("scope")
            if sc is None:
                tmodel = str((t.get("owner") or ("",))[0])
                tg = {int(g) for g in (t.get("gpus") or [])
                      if not isinstance(g, bool)}
                if tmodel == model:
                    continue
                if legacy or (tg & gset) or (gid and t.get("gid") == gid):
                    return None
                continue
            tmodel = str(sc.get("model") or "")
            if tmodel == model:
                continue
            tg = _scope_gpu_set(sc)
            if (legacy or (tg & gset)
                    or (gid and sc.get("group_id") == gid)):
                return None
    with _GROUP_METRICS_LOCK:
        metrics = [(k, int(e.get("active") or 0),
                    int(e.get("waiting") or 0), e.get("gpus"))
                   for k, e in _GROUP_METRICS.items()
                   if k[0] != model]
    for k, active, waiting, og in metrics:
        if active <= 0 and (ignore_waiting or waiting <= 0):
            continue
        if legacy:
            return None
        ogpus = ({int(x) for x in og if not isinstance(x, bool)}
                 if isinstance(og, list) else None)
        if ogpus is None:
            ogpus = _scope_gpus_for(k[0], k[1])
        if (gid and k[1] == gid) or (ogpus & gset):
            return None
    token = uuid.uuid4().hex
    if legacy:
        _SWITCH_OWNERS["*"] = {"model": model, "token": token,
                               "gid": gid or ""}
    for g in gset:
        _SWITCH_OWNERS[g] = {"model": model, "token": token,
                             "gid": gid or ""}
    return token


def _claim_switch(model, gpus, gid=None, legacy=False, ignore_waiting=None):
    gset = {int(g) for g in (gpus or []) if not isinstance(g, bool)}
    with _ADMIT_CV:
        return _claim_switch_locked(model, gset, gid=gid, legacy=legacy,
                                    ignore_waiting=ignore_waiting)


def _release_switch(token, gpus, legacy=False):
    if not token:
        return
    gset = {int(g) for g in (gpus or []) if not isinstance(g, bool)}
    with _ADMIT_CV:
        for g in gset:
            own = _SWITCH_OWNERS.get(g)
            if isinstance(own, dict) and own.get("token") == token:
                _SWITCH_OWNERS.pop(g, None)
        if legacy:
            own = _SWITCH_OWNERS.get("*")
            if isinstance(own, dict) and own.get("token") == token:
                _SWITCH_OWNERS.pop("*", None)
        _admit_dispatch_locked()
        _ADMIT_CV.notify_all()


def _switch_prepare_unload_others(model, target_gpus, gid=None, legacy=False):
    """持切换占位时卸载/停止其它模型空闲 worker；不等待（忙则返回 False）。"""
    target_set = (None if legacy else
                  {int(g) for g in (target_gpus or [])
                   if not isinstance(g, bool)})
    for other in WORKERS:
        if other == model or not WORKERS[other].get("available"):
            continue
        conf = _conflicting_workers_for_model(other, target_set, gid=gid)
        if not conf:
            continue
        visible = [w for w in conf if _worker_visible(other, w)]
        if not visible:
            continue
        act = _workers_active_checked(other, visible)
        if act is None or act > 0:
            return False
        ports = sorted({int(w["port"]) for w in visible})
        if legacy:
            _unload_model(other, ports=ports)
        else:
            _unload_model(other, ports=ports, clear_last=False)
            _stop_workers(other, force=False, ports=ports)
            # 停止后必须确认端口/进程已退出；残留/健康未知 fail-closed
            for p in ports:
                if _proc_alive(other, p) or _worker_visible(
                        other, {"port": p, "gpus": list(target_set or [])}):
                    return False
    return True


def _switch_to(model, target_gpus=None, gid=None):
    """加载前处理其它 ASR 模型冲突（独立调用；_ensure 内走锁外等待+占位）。

    - 无组上下文（target_gpus=None）：旧语义整模型独占；
    - 组上下文：按 GPU 冲突/同域级 gid 收敛，等待其它模型 active/waiting
      排空后卸载/停止同卡外模型，绝不打断在途。
    """
    deadline = time.time() + ASR_SWITCH_WAIT
    legacy = target_gpus is None
    if legacy:
        try:
            reserve_gpus = sorted({int(g) for w in _pool(model)
                                   for g in (w.get("gpus") or [])})
        except Exception:
            reserve_gpus = []
        target_arg = None
    else:
        reserve_gpus = sorted({int(g) for g in target_gpus
                               if not isinstance(g, bool)})
        target_arg = reserve_gpus
    while True:
        if not _wait_switch_idle(model, target_arg, gid, deadline,
                                 legacy=legacy):
            return False
        token = _claim_switch(model, reserve_gpus, gid, legacy=legacy)
        if token is None:
            if time.time() >= deadline:
                return False
            time.sleep(0.25)
            continue
        try:
            if _switch_prepare_unload_others(
                    model, target_arg, gid, legacy=legacy):
                return True
        finally:
            _release_switch(token, reserve_gpus, legacy=legacy)
        if time.time() >= deadline:
            return False
        time.sleep(0.25)


def _ttl_once(now=None):
    """单轮空闲 TTL 回收；租约托管组（X-Asr 组作用域加载的 workers）不回收。"""
    try:
        ttl = int(_settings().get("asr_idle_ttl_s", 300))
    except (TypeError, ValueError):
        ttl = 300
    if ttl <= 0:
        return 0
    now = time.time() if now is None else float(now)
    unloaded = 0
    for model in list(WORKERS):
        loaded = _loaded_workers(model)
        if not loaded:
            continue
        managed = _managed_ports(model)
        legacy_loaded = [w for w in loaded if int(w["port"]) not in managed]
        if not legacy_loaded:
            continue      # 全是租约托管组：不归网关 TTL 管
        with _last_lock:
            last = _last_used.get(model, 0)
        # last 为 0 = 本次启动后还没服务过请求，刚加载完的 worker 不能
        # 按「空闲 300s」回收（实测网关重启后首批请求加载到一半就被 TTL
        # 全卸，其中一条请求卡 242s）。
        if not last:
            continue
        if now - last < ttl:
            continue
        act = _workers_active_checked(model, legacy_loaded)
        if act == 0:
            _unload_model(model, ports=[w["port"] for w in legacy_loaded])
            unloaded += 1
    return unloaded


def _ttl_loop():
    while True:
        time.sleep(15)
        try:
            _ttl_once()
        except Exception:
            pass


def _proc_reusable_locked(key, w):
    """锁内判断跟踪的进程能否直接作为当前池实例复用。"""
    p = _procs.get(key)
    if p is None or p.poll() is not None:
        return False
    if key in _draining:
        return False
    old = _proc_gpus.get(key)
    if old is not None and tuple(old) != tuple(w["gpus"]):
        _draining.setdefault(key, {"since": time.time(), "pid": p.pid,
                                   "warned": False})
        logger.warning("[drain] %s:%s 卡配置变化 -> 等旧进程退出后重启",
                       key[0], key[1])
        return False
    _proc_gpus.setdefault(key, tuple(w["gpus"]))
    return True


def _start(model, w):
    key = (model, w["port"])
    info = WORKERS[model]
    if not info.get("available"):
        return False
    # draining/换卡旧进程仍在：立即失败，由后台对账在任务结束后停；
    # 不在请求线程里同步等待，避免长任务阻塞加载。
    with _pool_lock:
        p = _procs.get(key)
        if p is not None and p.poll() is not None:
            _procs.pop(key, None)
            _proc_gpus.pop(key, None)
            _draining.pop(key, None)
            p = None
        if p is not None:
            return _proc_reusable_locked(key, w)
    with _pool_lock:
        free = _free_mem(w["gpus"][0])
        if free is None or free < info["mem"] + 1024:
            return False
        env = os.environ.copy()
        # 身份签名密钥只留在 BFF，不能传给 ASR worker
        env.pop("IMAGEHUB_IDENTITY_KEY", None)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in w["gpus"])
        env["ASR_MODEL_NAME"] = model
        env["ASR_MODEL_DIR"] = info["model_dir"]
        log = open(f"/tmp/asr_{model}_{w['port']}.log", "ab")
        p = subprocess.Popen(
            [info["py"], "-m", info["mod"], "--port", str(w["port"])],
            cwd=REPO, env=env, stdout=log, stderr=log, start_new_session=True)
        _procs[key] = p
        _proc_gpus[key] = tuple(w["gpus"])
        _draining.pop(key, None)
    t0 = time.time()
    while time.time() - t0 < 120:
        if _health(w["port"], model):
            return True
        if p.poll() is not None:
            return False
        time.sleep(1)
    return False


def _tts_get_json(path, timeout=3):
    r = requests.get(TTS_GATEWAY_URL + path,
                     headers={"X-Api-Key": TTS_GATEWAY_KEY}, timeout=timeout)
    if getattr(r, "status_code", None) != 200:
        raise ValueError(f"TTS {path} HTTP {getattr(r, 'status_code', None)}")
    d = r.json()
    if not isinstance(d, dict):
        raise ValueError(f"TTS {path} 非对象")
    return d


def _tts_parse_group_entry(g):
    if not isinstance(g, dict):
        raise ValueError("TTS group 非对象")
    raw_gpus = g.get("gpus")
    if (not isinstance(raw_gpus, list) or not raw_gpus
            or any(isinstance(x, bool) or not isinstance(x, int) or x < 0
                   for x in raw_gpus)):
        raise ValueError("TTS group gpus 非法")
    actual = g.get("actual_gpus")
    if actual is not None:
        if (not isinstance(actual, list)
                or any(isinstance(x, bool) or not isinstance(x, int) or x < 0
                       for x in actual)):
            raise ValueError("TTS group actual_gpus 非法")
    model = str(g.get("model") or "").strip()
    gid = str(g.get("group_id") or "").strip()
    workers = g.get("workers")
    if (not model or not gid or isinstance(workers, bool)
            or not isinstance(workers, int) or workers <= 0):
        raise ValueError("TTS group 身份非法")
    loaded = g.get("loaded")
    active = g.get("active")
    queue = g.get("queue")
    if (not isinstance(loaded, bool)
            or isinstance(active, bool) or not isinstance(active, int)
            or active < 0
            or isinstance(queue, bool) or not isinstance(queue, int)
            or queue < 0):
        raise ValueError("TTS group 状态字段非法")
    return {"model": model, "group_id": gid, "gpus": list(raw_gpus),
            "actual_gpus": list(actual or []), "workers": workers,
            "loaded": loaded, "active": active, "queue": queue,
            "mem_budget_mb": int(g.get("mem_budget_mb") or 0),
            "covered": set(raw_gpus) | set(actual or [])}


def _tts_target_alive_workers(models_doc, conflicts, target_gpus):
    mm = models_doc.get("models")
    if not isinstance(mm, dict):
        raise ValueError("TTS models 非法")
    tset = set(target_gpus)
    for m, row in mm.items():
        if not isinstance(row, dict):
            raise ValueError("TTS model row 非法")
        workers = row.get("workers")
        if not isinstance(workers, list):
            raise ValueError("TTS workers 非法")
        for w in workers:
            if not isinstance(w, dict):
                raise ValueError("TTS worker 非法")
            wg = w.get("gpus")
            if (not isinstance(wg, list) or not wg
                    or any(isinstance(x, bool) or not isinstance(x, int)
                           or x < 0 for x in wg)):
                raise ValueError("TTS worker gpus 非法")
            alive = w.get("alive")
            if not isinstance(alive, bool):
                raise ValueError("TTS worker alive 非法")
            if not (set(wg) & tset) or not alive:
                continue
            covered = any(c["model"] == m
                          and set(wg) <= c["covered"]
                          for c in conflicts)
            if not covered:
                raise ValueError("TTS 目标卡存在未归属组的存活 worker")
    return True


def _unload_tts(target_gpus=None):
    """ASR 加载前释放 TTS；返回 True=目标卡 TTS 已确认释放/无冲突。

    - legacy/无目标卡：保持旧语义（旧行为忽略失败，返回 True）；
    - 组上下文（target_gpus）：只按组卸载与目标卡冲突的 TTS 组；队列/
      models 缺测、非法、省略形状组、卸载 409/失败、复核仍 loaded/active/
      queue 非零均 fail-closed 返回 False（调用方不得启动同卡 ASR worker）。
    """
    if target_gpus is None:
        try:
            h = requests.get(TTS_GATEWAY_URL + "/health", timeout=3).json()
            if not isinstance(h, dict) or h.get("ok") is not True:
                raise ValueError("health 不完整")
            for k in ("resident", "workers", "loading_total"):
                if k not in h:
                    raise ValueError(f"health 缺字段 {k}")
            workers = h.get("workers")
            if not isinstance(workers, dict) or not workers:
                raise ValueError("workers 不完整")
            counts = [int(v) for v in workers.values()]
            if (not h.get("resident")
                    and int(h.get("loading_total") or 0) == 0
                    and all(c == 0 for c in counts)):
                return True
        except Exception:
            pass
        try:
            requests.post(TTS_GATEWAY_URL + "/api/unload", json={},
                          headers={"X-Api-Key": TTS_GATEWAY_KEY}, timeout=60)
        except Exception:
            pass
        return True
    tset = set(int(g) for g in target_gpus if not isinstance(g, bool))
    if not tset:
        return True
    try:
        q = _tts_get_json("/api/queue")
        groups_raw = q.get("groups")
        if not isinstance(groups_raw, list):
            raise ValueError("TTS queue 缺少 groups")
        groups = [_tts_parse_group_entry(g) for g in groups_raw]
        models_doc = _tts_get_json("/api/models")
        _tts_target_alive_workers(models_doc, groups, tset)
    except Exception as e:
        logger.warning("TTS 组状态缺测/非法，按目标 GPU 让路失败: %s",
                       str(e)[:120])
        return False
    conflicts = [g for g in groups if g["covered"] & tset]
    # 再次确认目标卡存活 worker 都可归属到冲突组
    try:
        _tts_target_alive_workers(models_doc, conflicts, tset)
    except Exception as e:
        logger.warning("TTS 目标卡存在不可归属存活 worker: %s",
                       str(e)[:120])
        return False
    for g in conflicts:
        payload = {
            "model": g["model"], "group_id": g["group_id"],
            "gpus": list(g["gpus"]), "workers": int(g["workers"]),
            "mem_budget_mb": int(g["mem_budget_mb"]),
        }
        try:
            r = requests.post(
                TTS_GATEWAY_URL + "/api/unload", json=payload,
                headers={
                    "X-Api-Key": TTS_GATEWAY_KEY,
                    "X-Aster-Group-Id": g["group_id"],
                    "X-Aster-Model": g["model"],
                    "X-Aster-Gpus": ",".join(str(x) for x in g["gpus"]),
                    "X-Aster-Workers": str(g["workers"]),
                    "X-Aster-Mem-Budget-Mb": str(g["mem_budget_mb"]),
                }, timeout=60)
        except Exception:
            return False
        if getattr(r, "status_code", None) != 200:
            logger.warning("TTS 组卸载失败（%s %s）: HTTP %s",
                           g["model"], g["group_id"],
                           getattr(r, "status_code", None))
            return False
    # 卸载后复核：冲突组 loaded=false/active=0/queue=0，且目标卡无未归属存活 worker
    try:
        q2 = _tts_get_json("/api/queue")
        gs2 = q2.get("groups")
        if not isinstance(gs2, list):
            raise ValueError("TTS queue2 缺少 groups")
        groups2 = [_tts_parse_group_entry(g) for g in gs2]
        models2 = _tts_get_json("/api/models")
        _tts_target_alive_workers(models2, conflicts, tset)
    except Exception as e:
        logger.warning("TTS 卸载后复核缺测/非法: %s", str(e)[:120])
        return False
    for c in conflicts:
        match = next(
            (g for g in groups2
             if g["model"] == c["model"] and g["group_id"] == c["group_id"]),
            None)
        if match is None:
            return False
        if match["loaded"] or match["active"] != 0 or match["queue"] != 0:
            return False
    for g in groups2:
        if g["covered"] & tset and (g["loaded"] or g["active"] != 0
                                    or g["queue"] != 0):
            return False
    return True


def _sched_params():
    s = _settings()
    try:
        limit = int(s.get("queue_limit") or 500)
    except (TypeError, ValueError):
        limit = 500
    try:
        dt = (s.get("domain_timeouts") or {}).get("ASR")
        if dt is not None:
            timeout = float(int(dt) if int(dt) > 0 else 14400)
        else:
            timeout = float(s.get("queue_timeout") or 600)
    except (TypeError, ValueError):
        timeout = 600.0
    try:
        debounce = float(s.get("switch_debounce_ms") or 300)
    except (TypeError, ValueError):
        debounce = 300.0
    return limit, timeout, debounce


_hot_cache: dict = {"model": None}


@app.on_event("startup")
def _start_hot_loop():
    threading.Thread(target=_hot_loop, daemon=True,
                     name="asr-hot-loop").start()


def _hot_target():
    """已加载的 ASR 模型优先；与 IMG/VID/TTS 的 queue_sched 语义一致。

    只读后台校正的缓存：本函数在调度器持锁路径里调用，探测 /health 会把
    阻塞 I/O 带进调度锁（worker 卡住时最长 N模型 × Nworker × 5s）。
    真实状态由 `_hot_loop` 在锁外每 2s 刷新。
    """
    return _hot_cache["model"]


def _hot_refresh_once():
    """单轮热点快照刷新（只读探测，不加载/不卸载租约托管组）。"""
    found = None
    for name in WORKERS:
        if WORKERS[name].get("available") and _loaded_workers(name):
            found = "asr:" + name
            break
    _hot_cache["model"] = found
    # 缩池对账：配置不变时 stale 为空，不产生探测/停止
    for name in WORKERS:
        try:
            _reconcile_draining(name)
        except Exception:
            pass
    return found


def _hot_loop():
    """锁外刷新已加载模型快照。"""
    while True:
        try:
            _hot_refresh_once()
        except Exception:
            pass
        time.sleep(2)


def _target_concurrency(target):
    model = target.split(":", 1)[1] if ":" in target else target
    try:
        return max(1, len(_pool(model)))
    except Exception:
        return 1


_sched = queue_sched.Scheduler(
    limit_fn=lambda: _sched_params()[0],
    timeout_fn=lambda: _sched_params()[1],
    debounce_fn=lambda: _sched_params()[2] / 1000.0,
    hot_fn=_hot_target,
    concurrency_fn=_target_concurrency,
)


@app.exception_handler(queue_sched.QueueFull)
async def _qfull(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=429)


@app.exception_handler(queue_sched.QueueTimeout)
async def _qtimeout(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=504)


def _ensure(model, scope=None):
    """确保 worker 加载；整池/组已就绪时直接返回（热路径不拿锁、不重载）。

    scope=None 为 legacy 整模型池；scope 为受信组上下文时只加载/检查该组
    gpus 上的 workers，并使用按 GPU 的 ensure 锁（不同卡组可并发加载）。
    """
    if not WORKERS[model].get("available"):
        return False
    _reconcile_draining(model)      # 缩池/换卡：先把旧配置端口对账出去
    base = _pool(model)
    if not base:
        return False
    workers = _pool_for_scope(model, scope) if scope is not None else base
    if not workers:
        return False
    if scope is not None:
        _mark_managed(model, scope, workers)
    if len(_loaded_workers(model, workers)) >= len(workers):
        return True                      # 热路径：目标 workers 已加载
    deadline = time.time() + ASR_SWITCH_WAIT
    gid = scope.get("group_id") if isinstance(scope, dict) else None
    legacy = scope is None
    while True:
        workers = (_pool_for_scope(model, scope) if scope is not None
                   else _pool(model))
        if not workers:
            return False
        target_gpus = sorted({int(g) for w in workers
                              for g in (w.get("gpus") or [])})
        if not target_gpus:
            return False
        # 关键：等待其它模型 active/waiting/健康未知窗口在 GPU ensure 锁外
        # 进行，避免与准入票据互相等待死锁（C 释放后 B 票据 active，而持锁者
        # 正等 B 归零）。
        if not _wait_switch_idle(model,
                                 None if legacy else target_gpus,
                                 gid, deadline, legacy=legacy):
            return False
        if len(_loaded_workers(model, workers)) >= len(workers):
            return True
        need_retry = False
        try:
            with _ensure_locks_for(workers):
                if len(_loaded_workers(model, workers)) >= len(workers):
                    return True          # 等锁期间别人已加载好
                workers = (_pool_for_scope(model, scope) if scope is not None
                           else _pool(model))
                if not workers:
                    return False
                target_gpus = sorted({int(g) for w in workers
                                      for g in (w.get("gpus") or [])})
                if not WORKERS[model].get("available"):
                    return False
                if scope is not None:
                    _mark_managed(model, scope, workers)
                if legacy:
                    _unload_tts()
                else:
                    if not _unload_tts(target_gpus):
                        logger.warning("%s 组目标 GPU %s 的 TTS 让路失败",
                                       model, target_gpus)
                        return False
                token = _claim_switch(model, target_gpus, gid,
                                      legacy=legacy)
                if token is None:
                    need_retry = True
                else:
                    try:
                        if not _switch_prepare_unload_others(
                                model, None if legacy else target_gpus,
                                gid, legacy=legacy):
                            need_retry = True
                        else:
                            # 跨域互斥：加载前只让目标 GPU 上的图像后端让路
                            _ensure_image_free(model, workers)

                            def load_one(w):
                                with _gpu_load_lock(w["gpus"][0]):
                                    h = _health(w["port"], model)
                                    if _is_draining(model, w["port"]):
                                        if not _start(model, w):
                                            return False
                                    elif (h or {}).get("loaded"):
                                        return True
                                    elif not h:
                                        if not _start(model, w):
                                            return False
                                    try:
                                        r = requests.post(
                                            _url(w["port"], "/load"),
                                            timeout=900)
                                        return r.status_code == 200
                                    except Exception:
                                        return False

                            results = []
                            with ThreadPoolExecutor(
                                    max_workers=min(LOAD_PARALLEL,
                                                    len(workers))) as ex:
                                futs = [ex.submit(load_one, w)
                                        for w in workers]
                                for f in as_completed(futs):
                                    try:
                                        results.append(bool(f.result()))
                                    except Exception:
                                        results.append(False)
                            if scope is not None:
                                ok = bool(results) and all(results)
                            else:
                                ok = any(results)
                            if ok:
                                with _last_lock:
                                    _last_used[model] = time.time()
                            return ok
                    finally:
                        _release_switch(token, target_gpus, legacy=legacy)
        except TimeoutError:
            return False
        if not need_retry or time.time() >= deadline:
            return False
        time.sleep(0.25)


_pending = {}          # model -> {port: 已派活但 /health 还没反映的预留数}
_pending_lock = threading.Lock()


def _release_worker(model, port):
    with _pending_lock:
        d = _pending.get(model)
        if not d:
            return
        n = d.get(port, 0) - 1
        if n > 0:
            d[port] = n
        else:
            d.pop(port, None)
        if not d:
            _pending.pop(model, None)


def _pick(model, workers=None):
    """谁空谁接 + 轮询；选择与预留在同一把锁里，避免并发请求同一瞬间
    都看到 active=0 而把多条派给同一个 worker（快照有滞后）。

    workers 指定时只在该组 workers 内选（legacy 为 None 使用整池）。
    """
    pool = _loaded_workers(model) if workers is None else _loaded_workers(model, workers)
    if not pool:
        return None
    states = []
    for w in pool:
        h = _health(w["port"], model) or {}
        try:
            active = max(0, int(h.get("active") or 0))
        except (TypeError, ValueError):
            active = 0
        states.append((w, active))
    with _pending_lock:
        pend = _pending.get(model) or {}
        adj = [(w, a + pend.get(w["port"], 0)) for w, a in states]
        low = min(a for _w, a in adj)
        cand = [w for w, a in adj if a == low]
        with _rr_lock:
            key = model if workers is None else (
                model + ":" + str(workers[0].get("port")) if workers else model)
            i = _rr.get(key, 0)
            _rr[key] = i + 1
        w = cand[i % len(cand)]
        d = _pending.setdefault(model, {})
        d[w["port"]] = d.get(w["port"], 0) + 1
    return w


@app.get("/health")
def health():
    return {"ok": True, "models": {m: bool(_loaded_workers(m)) for m in WORKERS}}


@app.get("/api/queue")
def queue(request: Request = None):
    """只读队列观测：当前目标、各目标 active/waiting、防抖剩余 + 组级指标。

    与 tts_multi /api/queue 同构；ASR 网关无独立 loading 计数，附加空
    loading / loading_total=0；groups 列出各配置组的组级 active/waiting/
    oldest（租约组心跳与释放核验使用）。调度器不可用或快照异常返回 503，
    便于观测方按缺测跳过而不是误报 0。本端点不修改调度器或任何模型状态。
    """
    _check_key(request)
    if _sched is None:
        raise HTTPException(503, "ASR 调度器不可用")
    try:
        snap = _sched.snapshot()
    except Exception as e:
        raise HTTPException(503, f"ASR 队列快照不可用: {str(e)[:120]}")
    if not isinstance(snap, dict):
        raise HTTPException(503, "ASR 队列快照格式异常")
    out = dict(snap)
    out["loading"] = {}
    out["loading_total"] = 0
    out["groups"] = _queue_groups_snapshot()
    # 组级调度目标（asr:<model>:<group>）也纳入 targets 观测（legacy 目标保持不变）
    try:
        base_targets = out.get("targets")
        targets = dict(base_targets) if isinstance(base_targets, dict) else {}
        for g in out["groups"]:
            targets.setdefault("asr:%s:%s" % (g["model"], g["group_id"]), {
                "active": int(g["active"]), "waiting": int(g["waiting"]),
                "concurrency": max(1, int(g["workers"])),
                "oldest_wait_s": float(g["oldest_wait_s"])})
        out["targets"] = targets
    except Exception:
        pass
    return out


def _gateway_group_status(model, workers_out):
    """按 worker 状态汇总各组 alive/loaded/active/ports（只读，含历史旧组）。"""
    out = []
    for g in _known_groups_for_model(model):
        gpus = list(g["gpus"])
        gset = set(int(x) for x in gpus)
        need = int(g["workers"])
        pg = {int(p) for p in (g.get("port_gpus") or {})}
        if pg:
            matched = [w for w in workers_out
                       if int(w["port"]) in pg]
        else:
            matched = [w for w in workers_out
                       if w.get("gpus")
                       and set(int(x) for x in w["gpus"]) <= gset]
        covered = set()
        for w in matched:
            covered.update(int(x) for x in w.get("gpus") or [])
        shape_ok = (len(matched) == need and covered == gset)
        loaded = bool(shape_ok and matched
                      and all(bool(w.get("loaded")) for w in matched))
        active = 0
        active_ok = True
        for w in matched:
            if w.get("active") is None:
                active_ok = False
                break
            active += int(w["active"])
        m = _group_metrics_snapshot(model, g["group_id"])
        out.append({
            "model": model, "group_id": g["group_id"], "gpus": gpus,
            "workers": need, "ports": sorted(int(w["port"]) for w in matched),
            "alive": any(bool(w.get("alive")) for w in matched),
            "loaded": loaded,
            "active": int(active) if active_ok else None,
            "waiting": int(m["waiting"]),
            "oldest_wait_s": float(m["oldest_wait_s"]),
        })
    return out


@app.get("/api/models")
def models():
    out = {}
    for m, info in WORKERS.items():
        try:
            _reconcile_draining(m)
        except Exception:
            pass
        pool = _pool(m)
        specs = _model_worker_specs(m)
        workers_out = []
        for w in specs:
            h = _health(w["port"], m)
            alive = bool(h)
            loaded = bool(isinstance(h, dict) and h.get("loaded"))
            active = None
            if isinstance(h, dict):
                raw = h.get("active")
                if (isinstance(raw, int) and not isinstance(raw, bool)
                        and raw >= 0):
                    active = raw
            workers_out.append({
                "port": w["port"], "gpus": list(w["gpus"]),
                "alive": alive, "loaded": loaded, "active": active,
            })
        out[m] = {
            "desc": info["desc"],
            "available": bool(info.get("available")),
            "capabilities": info.get("capabilities", {}),
            "configured": len(pool),
            "running": sum(1 for w in workers_out if w["alive"]),
            "loaded": sum(1 for w in workers_out if w["loaded"]),
            "workers": workers_out,
            "groups": _gateway_group_status(m, workers_out),
        }
    return {"ok": True, "models": out}


def _check_key(request):
    if ASR_GATEWAY_KEY and (request is None or
                            request.headers.get("x-api-key") != ASR_GATEWAY_KEY):
        raise HTTPException(403, "需要 ASR 管理 Key")


@app.post("/api/load")
def load(req: dict, request: Request = None):
    _check_key(request)
    req = req or {}
    scope = _request_group_scope(request, req)
    model = (req.get("model") or "").strip()
    if model not in WORKERS:
        raise HTTPException(400, f"model 必须是 {list(WORKERS)}")
    if not WORKERS[model].get("available"):
        raise HTTPException(501, f"{model} 尚未接入")
    if scope is not None:
        if scope.get("model") != model:
            raise HTTPException(400, "placement 组 model 与请求不一致")
        workers = _pool_for_scope(model, scope)
        if not workers:
            raise HTTPException(400, "placement 组 gpus/workers 与网关配置不一致")
        _mark_managed(model, scope, workers)
        with _last_lock:
            _last_used[model] = time.time()
        if not _ensure(model, scope):
            raise HTTPException(503, f"{model} 组加载失败（显存不足或服务异常）")
        with _last_lock:
            _last_used[model] = time.time()
        return {"ok": True, "running": len(_alive_workers(model, workers)),
                "group_id": scope["group_id"],
                "gpus": list(scope["gpus"]),
                "workers": int(scope["workers"])}
    if not _pool(model):
        raise HTTPException(409, f"{model} 未在 settings.json 的 asr_models 中配置")
    with _last_lock:
        _last_used[model] = time.time()
    if not _ensure(model):
        raise HTTPException(503, f"{model} 加载失败（显存不足或服务异常）")
    with _last_lock:
        _last_used[model] = time.time()
    return {"ok": True, "running": len(_alive_workers(model))}


@app.post("/api/unload")
def unload(req: dict | None = None, request: Request = None):
    _check_key(request)
    req = req or {}
    scope = _request_group_scope(request, req)
    model = req.get("model") or ""
    if scope is not None:
        if model and model != scope.get("model"):
            raise HTTPException(400, "placement 组 model 与卸载目标不一致")
        model = scope.get("model") or model
        if model not in WORKERS:
            raise HTTPException(400, "未知模型")
        # 配置变更（禁用/删行/移除 GPU）后仍按历史托管端口/跟踪进程定位旧组
        ports = _group_ports_for_scope(model, scope)
        gm = _group_metrics_snapshot(model, scope["group_id"])
        if int(gm.get("active") or 0) > 0 or int(gm.get("waiting") or 0) > 0:
            raise HTTPException(409, "ASR 组仍有在途/排队转写，完成后再卸载")
        act = _ports_active_checked(model, ports)
        if act is None or act > 0:
            raise HTTPException(409, "ASR 组仍有在途转写，完成后再卸载")
        with _pending_lock:
            pend = _pending.get(model) or {}
            if any(int(pend.get(p, 0)) > 0 for p in ports):
                raise HTTPException(409, "ASR 组仍有预留请求，完成后再卸载")
        for port in ports:
            try:
                requests.post(_url(port, "/unload"), timeout=30)
            except Exception:
                pass
        # 卸载模型可能耗时数秒，期间可能有新请求进入；逐个复核后再停进程
        act2 = _ports_active_checked(model, ports)
        if act2 is None or act2 > 0:
            raise HTTPException(409, "ASR 组仍有在途转写，完成后再卸载")
        if ports:
            _stop_workers(model, force=False, ports=ports)
        still = []
        alive_ports = []
        for port in ports:
            if _health(port, model):
                still.append(port)
        with _pool_lock:
            for port in ports:
                p = _procs.get((model, port))
                if p is not None and p.poll() is None:
                    alive_ports.append(port)
        if still or alive_ports:
            raise HTTPException(409, "ASR 组 worker 未退出或仍有在途请求")
        with _pool_lock:
            _MANAGED_GROUPS.pop((model, scope["group_id"]), None)
        return {"ok": True, "group_id": scope["group_id"],
                "gpus": list(scope["gpus"]),
                "workers": int(scope["workers"]), "ports": ports}
    # legacy 整模型卸载：保持旧语义
    if model and model not in WORKERS:
        raise HTTPException(400, "未知模型")
    targets = [model] if model else list(WORKERS)
    busy = [m for m in targets if _model_active(m) > 0]
    if busy:
        raise HTTPException(409, f"{busy} 仍有在途转写，完成后再卸载")
    for m in targets:
        _unload_model(m)
    # 卸载模型可能耗时数秒，期间可能有新请求进入；逐个复核后再停进程
    still = [m for m in targets if _model_active(m) > 0]
    for m in targets:
        if m not in still:
            _stop_workers(m)
    alive = [m for m in targets if m not in still and _workers_alive(m)]
    if still or alive:
        raise HTTPException(409, f"{still + alive} 仍有在途请求或 worker 未退出")
    return {"ok": True}


@app.get("/api/status/detail")
def status_detail():
    out = {}
    for m in WORKERS:
        out[m] = []
        for w in _model_worker_specs(m):
            h = _health(w["port"], m)
            if not isinstance(h, dict) or not h.get("loaded"):
                continue
            wg = set(int(g) for g in (w.get("gpus") or []))
            gids = []
            for g in _known_groups_for_model(m):
                pg = {int(p) for p in (g.get("port_gpus") or {})}
                if wg and wg <= set(g["gpus"]) and (
                        not pg or int(w["port"]) in pg):
                    gids.append(g["group_id"])
            out[m].append({"port": w["port"], "gpus": list(w["gpus"]),
                           "active": h.get("active"),
                           "mem": h.get("mem"),
                           "alive": True, "loaded": True,
                           "group_ids": sorted(gids)})
    return {"ok": True, "models": out}


def _do_transcribe(file: UploadFile, model: str, language: str,
                   prompt: str, response_format: str, scope=None):
    """同步执行：端点用 def 让 FastAPI 放到线程池。

    调度等待（`_sched.admit` 最长 queue_timeout）、加载 worker、转发
    `requests.post`（最长 1800s）都是阻塞调用；放在 async 端点里会把事件
    循环占死，转写期间 /health、/api/status 全部无法响应，BFF 会误判网关死亡。
    scope 为受信组上下文时：只加载/选择该组 workers、不用兜底模型、组级
    排队与 active 指标单独计数（未给 scope 为 legacy 整池不变）。
    """
    if model not in WORKERS:
        raise HTTPException(400, f"model 必须是 {list(WORKERS)}")
    if scope is not None:
        if scope.get("model") != model:
            raise HTTPException(400, "placement 组 model 与请求不一致")
        workers_scope = _pool_for_scope(model, scope)
        if not workers_scope:
            raise HTTPException(400, "placement 组 gpus/workers 与网关配置不一致")
        _mark_managed(model, scope, workers_scope)
    requested = model
    data = file.file.read()
    files = {"file": (file.filename or "audio.wav", data,
                      file.content_type or "audio/wav")}
    form = {"language": language or "auto",
            "prompt": prompt or "",
            "response_format": response_format or "json"}
    candidates = [model]
    if scope is None:
        _st = _settings()
        _raw_fb = _st.get("asr_fallback")
        fb = "paraformer-zh" if _raw_fb is None else str(_raw_fb).strip()
        if fb and fb in WORKERS and fb != model:
            candidates.append(fb)
    def _run_worker(cand, workers):
        if not _ensure(cand, scope):
            return None
        with _last_lock:
            _last_used[cand] = time.time()
        if scope is not None:
            workers_now = _pool_for_scope(cand, scope)
            if not workers_now:
                return None
            w = _pick(cand, workers_now)
        else:
            w = _pick(cand)
        if not w:
            return None
        try:
            r = requests.post(_url(w["port"], "/transcribe"),
                              data=form, files=files, timeout=1800)
        except Exception:
            raise HTTPException(503, "ASR worker 不可达")
        finally:
            _release_worker(cand, w["port"])
        if r.status_code != 200:
            raise HTTPException(r.status_code, r.text[:300])
        if response_format == "text":
            return PlainTextResponse(r.text)
        out = r.json()
        if requested != cand:
            out["fallback_from"] = requested
        return out

    for cand in candidates:
        if not WORKERS[cand].get("available"):
            continue
        if scope is not None and cand != model:
            continue
        if scope is not None:
            # 组作用域：按 GPU 冲突 + 组容量独立并发（不同模型不同卡可并行；
            # 同卡冲突互斥），waiting/active 覆盖完整等待/执行窗口
            with _admit_scope(scope):
                out = _run_worker(cand, None)
            if out is not None:
                return out
            continue
        target = "asr:" + cand
        with _sched.admit(target):
            base_gpus = sorted({int(g) for w in _pool(cand)
                                for g in (w.get("gpus") or [])})
            with _admit_raw_gpu_owner(cand, base_gpus):
                out = _run_worker(cand, None)
            if out is not None:
                return out
            continue
    raise HTTPException(501 if not WORKERS[requested].get("available") else 503,
                        f"{requested} 不可用，且没有可用兜底模型")


@app.post("/api/transcribe")
def api_transcribe(file: UploadFile = File(...),
                   model: str = Form("qwen3-asr-1.7b"),
                   language: str = Form("auto"),
                   prompt: str = Form(""),
                   response_format: str = Form("json"),
                   request: Request = None):
    _check_key(request)
    scope = _request_group_scope(request)
    return _do_transcribe(file, model, language, prompt, response_format,
                          scope=scope)


@app.post("/v1/audio/transcriptions")
def openai_transcribe(file: UploadFile = File(...),
                      model: str = Form("qwen3-asr-1.7b"),
                      language: str = Form("auto"),
                      prompt: str = Form(""),
                      response_format: str = Form("json"),
                      temperature: float = Form(0.0),
                      request: Request = None):
    _check_key(request)
    scope = _request_group_scope(request)
    return _do_transcribe(file, model, language, prompt, response_format,
                          scope=scope)


@app.on_event("shutdown")
def _shutdown_stop_workers():
    """网关退出时一并停掉 worker，避免孤儿进程一直占着显存。"""
    for m in WORKERS:
        try:
            _stop_workers(m, force=True)
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5577)
    args = ap.parse_args()
    threading.Thread(target=_ttl_loop, daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
