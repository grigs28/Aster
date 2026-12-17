"""ASR 网关：管理 ASR worker 池，提供转写 API。

运行：
  /opt/conda3/envs/imagegen/bin/python -m asr_multi.gateway --port 5577

模型来自 settings.json 的 asr_models：
  {"qwen3-asr-1.7b": {"gpus": [0, 1], "cards": 1, "workers": 1}}
"""
import argparse
import contextlib
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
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
_MANAGED_GROUPS = {}          # (model, group_id) -> {gpus, workers, ports}
_GROUP_METRICS = {}           # (model, group_id) -> {active, waiting, waiting_since}
_GROUP_METRICS_LOCK = threading.Lock()
_gpu_ensure_locks = {}
_gpu_ensure_guard = threading.Lock()
_GROUP_SLOTS = {}             # (model, group_id) -> 已占用组并发槽位数
_GROUP_SLOT_CV = threading.Condition(threading.Lock())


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
    with _pool_lock:
        _MANAGED_GROUPS[(model, scope["group_id"])] = {
            "gpus": tuple(sorted(int(g) for g in scope["gpus"])),
            "workers": int(scope["workers"]),
            "ports": sorted(int(w["port"]) for w in workers),
        }


def _managed_ports(model):
    with _pool_lock:
        out = set()
        for (m, _gid), ent in _MANAGED_GROUPS.items():
            if m == model:
                out.update(ent.get("ports") or [])
        return out


def _group_metrics_inc(scope, key, delta=1):
    if not isinstance(scope, dict):
        return
    gid = scope.get("group_id")
    with _GROUP_METRICS_LOCK:
        ent = _GROUP_METRICS.setdefault((scope.get("model"), gid), {
            "active": 0, "waiting": 0, "waiting_since": []})
        ent[key] = max(0, int(ent.get(key) or 0) + int(delta))
        if key == "waiting":
            if delta > 0:
                ent.setdefault("waiting_since", []).append(time.monotonic())
            elif delta < 0 and ent.get("waiting_since"):
                ent["waiting_since"].pop(0)


def _group_metrics_snapshot(model, gid):
    with _GROUP_METRICS_LOCK:
        ent = _GROUP_METRICS.get((model, gid))
        if not ent:
            return {"active": 0, "waiting": 0, "oldest_wait_s": 0.0}
        waiting = int(ent.get("waiting") or 0)
        oldest = 0.0
        if ent.get("waiting_since"):
            oldest = max(0.0, time.monotonic()
                         - float(ent["waiting_since"][0]))
        return {"active": int(ent.get("active") or 0),
                "waiting": waiting,
                "oldest_wait_s": round(oldest, 3)}


def _group_slot_acquire(scope, deadline=None):
    """按组容量（workers）获取并发槽位；超时返回 False。"""
    key = (scope.get("model"), scope.get("group_id"))
    need = max(1, int(scope.get("workers") or 1))
    with _GROUP_SLOT_CV:
        while int(_GROUP_SLOTS.get(key, 0) or 0) >= need:
            if deadline is None:
                _GROUP_SLOT_CV.wait(0.2)
                continue
            left = deadline - time.time()
            if left <= 0:
                return False
            _GROUP_SLOT_CV.wait(min(left, 0.2))
        _GROUP_SLOTS[key] = int(_GROUP_SLOTS.get(key, 0) or 0) + 1
        return True


def _group_slot_release(scope):
    key = (scope.get("model"), scope.get("group_id"))
    with _GROUP_SLOT_CV:
        n = int(_GROUP_SLOTS.get(key, 0) or 0) - 1
        if n > 0:
            _GROUP_SLOTS[key] = n
        else:
            _GROUP_SLOTS.pop(key, None)
        _GROUP_SLOT_CV.notify_all()


def _configured_groups():
    """从本机 settings 的 asr_models 推导不可变组列表（与中心同口径）。"""
    try:
        models = (_settings().get("asr_models") or {})
    except Exception:
        models = {}
    if not isinstance(models, dict) or not models:
        return []
    server = {"id": "local", "enabled": True,
              "domains": {"ASR": {"enabled": True, "models": models}}}
    out = []
    for model in WORKERS:
        if model not in models:
            continue
        try:
            groups = placement.group_candidates(server, "ASR", model, None)
        except Exception:
            groups = []
        for g in groups or []:
            if not isinstance(g, dict):
                continue
            gid = g.get("group_id")
            gpus = g.get("gpus")
            workers = g.get("workers")
            if (not isinstance(gid, str) or not gid
                    or not isinstance(gpus, list) or not gpus
                    or not isinstance(workers, int) or isinstance(workers, bool)
                    or workers <= 0):
                continue
            out.append({"model": model, "group_id": gid,
                        "gpus": [int(x) for x in gpus],
                        "workers": int(workers)})
    out.sort(key=lambda e: (e["model"], e["group_id"]))
    return out


def _queue_groups_snapshot():
    out = []
    for g in _configured_groups():
        m = _group_metrics_snapshot(g["model"], g["group_id"])
        out.append({
            "model": g["model"], "group_id": g["group_id"],
            "gpus": list(g["gpus"]), "workers": int(g["workers"]),
            "active": int(m["active"]), "waiting": int(m["waiting"]),
            "oldest_wait_s": float(m["oldest_wait_s"]),
        })
    return out


def _next_base(model):
    base = WORKERS[model]["port"]
    higher = [w["port"] for m, w in WORKERS.items()
              if m != model and w["port"] > base]
    return min(higher) if higher else 65535


def _pool(model):
    cfg = (_settings().get("asr_models") or {}).get(model) or {}
    info = WORKERS[model]
    wm = cfg.get("workers_map")
    if isinstance(wm, dict) and wm:
        out = []
        permax = info.get("per_card_max", 64)
        base = info["port"]
        for k in sorted(wm, key=lambda x: int(x)):
            try:
                g = int(k)
                n = int(wm[k])
            except (TypeError, ValueError):
                continue
            n = min(max(0, n), permax)
            for _ in range(n):
                out.append({"port": base + len(out), "gpus": [g]})
        total = len(out)
        if not out or total > 64 or base + total > _next_base(model):
            return []
        return out
    gpus = sorted({int(g) for g in (cfg.get("gpus") or [])})
    try:
        per = int(cfg.get("workers") or 0)
    except (TypeError, ValueError):
        per = 0
    if not gpus or per <= 0:
        return []
    per = min(per, info.get("per_card_max", per))
    total = per * len(gpus)
    base = info["port"]
    if total > 64 or base + total > _next_base(model):
        return []
    out = []
    for i in range(total):
        out.append({"port": base + i, "gpus": [gpus[i // per]]})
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
    body = {}
    if gpus is not None:
        body = {"gpus": sorted(int(g) for g in gpus)}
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


def _workers_active_checked(model, workers):
    """目标 workers 的 active 合计；探针失败/字段非法返回 None（视为不确定忙）。"""
    total = 0
    for w in workers:
        if _is_draining(model, w["port"]):
            continue
        h = _health(w["port"], model)
        if not isinstance(h, dict):
            continue
        if not h.get("loaded"):
            continue
        act = _worker_active(h)
        if act is None:
            return None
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


def _switch_to(model, target_gpus=None):
    """加载前处理其它 ASR 模型冲突。

    - 无组上下文（target_gpus=None）：保持旧语义，整模型独占，等其它模型
      全部 active 归零后卸载整池；
    - 组上下文：按 GPU 冲突收敛，只等并卸载与 target_gpus 有交集的其它模型
      workers，不碰其它卡上的模型/组。
    """
    deadline = time.time() + ASR_SWITCH_WAIT
    target_set = (None if target_gpus is None
                  else set(int(g) for g in target_gpus))
    for other in WORKERS:
        if other == model or not WORKERS[other].get("available"):
            continue
        base = _pool(other)
        if target_set is None:
            conf = base
        else:
            conf = [w for w in base
                    if w.get("gpus")
                    and set(int(g) for g in w["gpus"]) & target_set]
        if not conf:
            continue
        if target_set is None:
            if not _loaded_workers(other, conf):
                continue
            while _model_active(other, conf) > 0:
                if time.time() >= deadline:
                    return False
                time.sleep(1)
            _unload_model(other)
        else:
            loaded_conf = _loaded_workers(other, conf)
            if not loaded_conf:
                continue
            while True:
                act = _workers_active_checked(other, loaded_conf)
                if act == 0:
                    break
                if time.time() >= deadline:
                    return False
                time.sleep(1)
                loaded_conf = _loaded_workers(other, conf) or loaded_conf
            _unload_model(other, ports=[w["port"] for w in conf],
                          clear_last=False)
            _stop_workers(other, force=False,
                          ports=[w["port"] for w in conf])
    return True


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


def _unload_tts(target_gpus=None):
    """ASR 加载前释放 TTS；TTS 有在途任务时网关会跳过，不强杀。

    - legacy/无目标卡：保持旧语义，健康明确空闲跳过，否则整网关卸载；
    - 组上下文（target_gpus）：只按组卸载与目标卡冲突的 TTS 组，不误停
      其它卡上的无关组；状态缺测时不动（fail-closed 不误停无关组）。
    """
    if target_gpus is not None:
        tset = set(int(g) for g in target_gpus)
        if not tset:
            return
        try:
            r = requests.get(TTS_GATEWAY_URL + "/api/queue",
                             headers={"X-Api-Key": TTS_GATEWAY_KEY},
                             timeout=3)
            if r.status_code != 200:
                raise ValueError(f"TTS queue HTTP {r.status_code}")
            q = r.json()
            if not isinstance(q, dict) or not isinstance(q.get("groups"), list):
                raise ValueError("TTS queue 缺少 groups")
            groups = q["groups"]
        except Exception:
            logger.warning("TTS 组状态缺测，按目标 GPU 让路跳过")
            return
        for g in groups:
            if not isinstance(g, dict):
                continue
            raw_gpus = g.get("gpus")
            if (not isinstance(raw_gpus, list) or not raw_gpus
                    or any(isinstance(x, bool) or not isinstance(x, int)
                           or x < 0 for x in raw_gpus)):
                continue
            if not (set(raw_gpus) & tset):
                continue
            model = str(g.get("model") or "").strip()
            gid = str(g.get("group_id") or "").strip()
            try:
                workers = int(g.get("workers") or 0)
            except (TypeError, ValueError):
                continue
            if not model or not gid or workers <= 0:
                continue
            payload = {
                "model": model, "group_id": gid,
                "gpus": list(raw_gpus), "workers": workers,
                "mem_budget_mb": int(g.get("mem_budget_mb") or 0),
            }
            try:
                requests.post(
                    TTS_GATEWAY_URL + "/api/unload", json=payload,
                    headers={
                        "X-Api-Key": TTS_GATEWAY_KEY,
                        "X-Aster-Group-Id": gid,
                        "X-Aster-Model": model,
                        "X-Aster-Gpus": ",".join(str(x) for x in raw_gpus),
                        "X-Aster-Workers": str(workers),
                        "X-Aster-Mem-Budget-Mb":
                            str(payload["mem_budget_mb"]),
                    }, timeout=60)
            except Exception:
                pass
        return
    try:
        h = requests.get(TTS_GATEWAY_URL + "/health", timeout=3).json()
        # fail-closed：payload 完整且明确空闲才跳过，其余一律走卸载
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
            return
    except Exception:
        pass
    try:
        requests.post(TTS_GATEWAY_URL + "/api/unload", json={},
                      headers={"X-Api-Key": TTS_GATEWAY_KEY}, timeout=60)
    except Exception:
        pass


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
    try:
        with _ensure_locks_for(workers):
            if len(_loaded_workers(model, workers)) >= len(workers):
                return True              # 等锁期间别人已加载好
            target_gpus = sorted({int(g) for w in workers
                                  for g in (w.get("gpus") or [])})
            if scope is None:
                _unload_tts()
            else:
                _unload_tts(target_gpus)
            workers = (_pool_for_scope(model, scope) if scope is not None
                       else _pool(model))
            if not workers:
                return False
            if not WORKERS[model].get("available"):
                return False
            if scope is not None:
                _mark_managed(model, scope, workers)
                if not _switch_to(model, target_gpus):
                    return False
            else:
                if not _switch_to(model):
                    return False
            # 跨域互斥：加载前只让目标 GPU 上的图像后端让路（等空闲→释放）。
            # 目标已就绪的请求在上面的快速路径已返回，这里只在需要加载时执行。
            _ensure_image_free(model, workers)

            def load_one(w):
                with _gpu_load_lock(w["gpus"][0]):
                    h = _health(w["port"], model)
                    # draining 端口即使还活着也不能复用（旧配置进程），由 _start
                    # 等旧进程退出后按新配置重启。
                    if _is_draining(model, w["port"]):
                        if not _start(model, w):
                            return False
                    elif (h or {}).get("loaded"):
                        return True          # 已加载：不要重复 POST /load（会串行拖慢）
                    elif not h:
                        if not _start(model, w):
                            return False
                    try:
                        r = requests.post(_url(w["port"], "/load"), timeout=900)
                        return r.status_code == 200
                    except Exception:
                        return False

            ok = False
            with ThreadPoolExecutor(max_workers=min(LOAD_PARALLEL, len(workers))) as ex:
                futs = [ex.submit(load_one, w) for w in workers]
                for f in as_completed(futs):
                    try:
                        ok = f.result() or ok
                    except Exception:
                        pass
            if ok:
                # 从加载完成开始计空闲时间，TTL 才能正常回收预加载但没请求的池
                # （托管组端口由 _ttl_once 排除，不受此影响）
                with _last_lock:
                    _last_used[model] = time.time()
            return ok
    except TimeoutError:
        return False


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
    return out


def _gateway_group_status(model, workers_out):
    """按 worker 状态汇总各组 alive/loaded/active/ports（只读）。"""
    groups = [g for g in _configured_groups() if g["model"] == model]
    with _pool_lock:
        managed = {
            gid: dict(ent) for (m, gid), ent in _MANAGED_GROUPS.items()
            if m == model}
    by_gid = {g["group_id"]: g for g in groups}
    for gid, ent in managed.items():
        if gid not in by_gid:
            by_gid[gid] = {
                "model": model, "group_id": gid,
                "gpus": list(ent.get("gpus") or []),
                "workers": int(ent.get("workers") or 0),
            }
    out = []
    for g in sorted(by_gid.values(), key=lambda e: e["group_id"]):
        gpus = list(g["gpus"])
        gset = set(int(x) for x in gpus)
        need = int(g["workers"])
        matched = [w for w in workers_out
                   if w.get("gpus")
                   and set(int(x) for x in w["gpus"]) <= gset]
        covered = set()
        for w in matched:
            covered.update(int(x) for x in w["gpus"])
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
        pool = _pool(m)
        workers_out = []
        for w in pool:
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
        workers = _pool_for_scope(model, scope)
        if not workers:
            raise HTTPException(400, "placement 组 gpus/workers 与网关配置不一致")
        ports = [int(w["port"]) for w in workers]
        gm = _group_metrics_snapshot(model, scope["group_id"])
        if int(gm.get("active") or 0) > 0 or int(gm.get("waiting") or 0) > 0:
            raise HTTPException(409, "ASR 组仍有在途/排队转写，完成后再卸载")
        act = _workers_active_checked(model, workers)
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
        act2 = _workers_active_checked(model, workers)
        if act2 is None or act2 > 0:
            raise HTTPException(409, "ASR 组仍有在途转写，完成后再卸载")
        _stop_workers(model, force=False, ports=ports)
        still = []
        alive_ports = []
        for w in workers:
            if _health(w["port"], model):
                still.append(w["port"])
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
    cfg_groups = _configured_groups()
    for m in WORKERS:
        out[m] = []
        mgroups = [g for g in cfg_groups if g["model"] == m]
        for w in _loaded_workers(m):
            h = _health(w["port"], m) or {}
            wg = set(int(g) for g in (w.get("gpus") or []))
            gids = sorted(g["group_id"] for g in mgroups
                          if wg and wg <= set(g["gpus"]))
            out[m].append({"port": w["port"], "gpus": list(w["gpus"]),
                           "active": h.get("active"),
                           "mem": h.get("mem"),
                           "alive": True, "loaded": True,
                           "group_ids": gids})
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
    for cand in candidates:
        if not WORKERS[cand].get("available"):
            continue
        if scope is not None and cand != model:
            continue
        target = "asr:" + cand
        waited = False
        active_counted = False
        slot_acquired = False
        try:
            if scope is not None:
                try:
                    limit_s = int(_sched_params()[0])
                except (TypeError, ValueError):
                    limit_s = 0
                if limit_s > 0:
                    try:
                        sw = int(_sched.snapshot().get("waiting") or 0)
                    except Exception:
                        sw = 0
                    with _GROUP_METRICS_LOCK:
                        gw = sum(int(e.get("waiting") or 0)
                                 for e in _GROUP_METRICS.values())
                    if sw + gw >= limit_s:
                        raise queue_sched.QueueFull(limit_s, sw + gw)
                _group_metrics_inc(scope, "waiting", 1)
                waited = True
                try:
                    timeout_s = float(_sched_params()[1])
                except (TypeError, ValueError):
                    timeout_s = 600.0
                deadline = (time.time() + timeout_s
                            if timeout_s > 0 else None)
                t0 = time.time()
                if not _group_slot_acquire(scope, deadline):
                    raise queue_sched.QueueTimeout(
                        f"asr:{cand}:{scope.get('group_id')}",
                        time.time() - t0, 0)
                slot_acquired = True
            # 与 IMG/VID/TTS 共用 queue_sched：已加载模型优先，租约持有到转写返回
            with _sched.admit(target):
                if scope is not None:
                    _group_metrics_inc(scope, "waiting", -1)
                    waited = False
                    _group_metrics_inc(scope, "active", 1)
                    active_counted = True
                try:
                    if not _ensure(cand, scope):
                        continue
                    with _last_lock:
                        _last_used[cand] = time.time()
                    if scope is not None:
                        workers = _pool_for_scope(cand, scope)
                        if not workers:
                            continue
                        w = _pick(cand, workers)
                    else:
                        w = _pick(cand)
                    if not w:
                        continue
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
                finally:
                    if active_counted:
                        _group_metrics_inc(scope, "active", -1)
        finally:
            if slot_acquired:
                _group_slot_release(scope)
            if waited:
                _group_metrics_inc(scope, "waiting", -1)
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
