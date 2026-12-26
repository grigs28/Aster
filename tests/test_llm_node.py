"""LLM 域节点接线（Task 5）测试。

覆盖：
- 空调度表（llm_models 为空）时现有观测/退租扫描/让路/prepare/GPU 查询结果不变，
  不调用任何单位原语 / systemctl；
- 心跳采集追加 LLM 域，observe 异常只跳过 LLM；
- 空闲退租扫描注册 llm_domain.idle_release_sweep，异常隔离；
- 让路条目只把 LLM 域交给 llm_domain.apply_yield_leases；
- GPU prepare 的受管卡列表、LLM 驱逐钩子（传 model、失败 503 含“LLM”）、
  活跃同域组/活跃租约域；
- 托管进程识别包含已登记 LLM unit 的 GPU 进程；
- 节点内部路由 /api/internal/llm/units、/api/internal/llm/status 鉴权与形状；
- 节点侧原样转发（方法/路径/查询串/请求头/请求体/响应状态与响应体/流式透传），
  未知模型保持 404 且不访问端口；
- _LlmAdapter 对 app.py 现有回调的委托；
- end_request 传 model=，_find_for_end_locked 优先跳过启动中的条目。
"""

import asyncio
import copy
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from starlette.requests import Request

import placement
import llm_domain
import llm_adapter
import app as imagehub


def _row(unit="llm-a.service", gpus=(2, 3), concurrency=4, port=8000,
         kind="vllm", enabled=True, health_path="/health"):
    gpus = list(gpus)
    return {
        "enabled": bool(enabled),
        "unit": unit,
        "kind": kind,
        "gpus": gpus,
        "port": int(port),
        "concurrency": int(concurrency),
        "health_path": health_path,
        "cards": len(gpus),
        "workers": 1,
        "workers_map": {str(g): (1 if i == 0 else 0)
                        for i, g in enumerate(gpus)},
    }


class _FakeHost:
    """假 unit 宿主：只提供 llm_domain 需要的 host 方法。"""

    def __init__(self, log):
        self.log = log
        self.apps = []
        self.proc_units = {}
        self.proc_containers = {}

    def gpu_apps(self):
        self.log.append(("host.gpu_apps",))
        return list(self.apps)

    def proc_unit(self, pid):
        self.log.append(("host.proc_unit", pid))
        return self.proc_units.get(pid, "")

    def proc_container(self, pid):
        self.log.append(("host.proc_container", pid))
        return self.proc_containers.get(pid, "")

    def docker_gpus(self, container):
        return None


class _FakeUnits:
    """假 llm_unit 模块：记录原语调用并返回预设结果。"""

    def __init__(self, log):
        self.log = log
        self.files = []
        self.states = {}
        self.declared = {}
        self.actual = {}
        self.idle = {}
        self.ready = {}
        self.containers = {}
        self.start_ok = True
        self.stop_ok = True
        self.verify = (True, "")
        self.stop_started = threading.Event()
        self.stop_gate = None

    def _rec(self, name, *args):
        self.log.append((name,) + args)

    def unit_state(self, host, unit):
        self._rec("unit_state", host, unit)
        return self.states.get(unit, "inactive")

    def unit_declared_gpus(self, host, unit):
        self._rec("unit_declared_gpus", host, unit)
        return self.declared.get(unit)

    def idle_counts(self, host, kind, unit, port, apikey=""):
        self._rec("idle_counts", host, kind, unit, port)
        return self.idle.get(unit)

    def is_ready(self, host, port, health_path, timeout=2.0, apikey=""):
        self._rec("is_ready", host, port, health_path, timeout)
        return bool(self.ready.get(port, False))

    def start(self, host, unit, timeout_s, port=None, health_path="/health",
              apikey=""):
        self._rec("start", host, unit, timeout_s, port, health_path)
        return bool(self.start_ok)

    def stop_and_confirm(self, host, unit, timeout_s):
        self._rec("stop_and_confirm", host, unit, timeout_s)
        if self.stop_gate is not None:
            self.stop_started.set()
            self.stop_gate.wait(5.0)
        return bool(self.stop_ok)

    def release_verified(self, host, unit, gpus, vram_mb):
        self._rec("release_verified", host, unit, tuple(gpus), vram_mb)
        return self.verify

    def list_unit_files(self, host):
        self._rec("list_unit_files", host)
        return [dict(x) for x in self.files]

    def unit_actual_gpus(self, host, unit):
        self._rec("unit_actual_gpus", host, unit)
        return self.actual.get(unit)

    def unit_containers(self, host, unit):
        self._rec("unit_containers", host, unit)
        spec = self.containers.get(unit) or {}
        if isinstance(spec, dict):
            out = {
                "containers": list(spec.get("containers") or []),
                "compose_projects": list(
                    spec.get("compose_projects") or []),
            }
            if spec.get("compose_files"):
                out["compose_files"] = list(
                    spec.get("compose_files") or [])
            return out
        return {"containers": list(spec), "compose_projects": []}


class _FakeAdapter:
    """假 adapter：记录中心 adopt 调用并返回合法 adopt 响应。"""

    def __init__(self, host):
        self.settings_data = {"llm_models": {}}
        self.warm = True
        self.now_value = 1000.0
        self.grace = 15.0
        self.vram = 200
        self.release_ok = True
        self.release_calls = []
        self.lease_post_calls = []
        self._seq = 0
        self.unit_host = host

    def settings(self):
        return self.settings_data

    def warm_enabled(self):
        return bool(self.warm)

    def release_lease(self, lease_id, epoch):
        self.release_calls.append((lease_id, epoch))
        return self.release_ok

    def lease_post(self, path, body, timeout):
        self.lease_post_calls.append((path, copy.deepcopy(body), timeout))
        if path == "/api/cluster/lease/adopt":
            self._seq += 1
            return {
                "ok": True,
                "lease_id": "L%d" % self._seq,
                "epoch": self._seq,
                "domain": "LLM",
                "model": body["model"],
                "group_id": body["group_id"],
                "gpus": list(body["gpus"]),
                "workers": body["workers"],
                "mem_budget_mb": body["mem_budget_mb"],
                "expires_at": self.now_value + 1800.0,
            }
        return {"ok": True}

    def now(self):
        return self.now_value

    def group_idle_grace_s(self):
        return self.grace

    def vram_release_mb(self):
        return self.vram


class _Env:
    def __init__(self, log, host, units, adapter):
        self.log = log
        self.host = host
        self.units = units
        self.adapter = adapter

    def set_models(self, mapping):
        self.adapter.settings_data = {"llm_models": copy.deepcopy(mapping)}
        return self

    def group(self, model=None, lease_id=None):
        for g in llm_domain.status().get("groups") or []:
            if model is not None and g.get("model") != model:
                continue
            if lease_id is not None and g.get("id") != lease_id:
                continue
            return g
        return None


@pytest.fixture
def llm_env():
    log = []
    host = _FakeHost(log)
    units = _FakeUnits(log)
    adapter = _FakeAdapter(host)
    llm_domain.bind(adapter)
    llm_domain.use_units(units)
    with llm_domain._LOCK:
        llm_domain._GROUPS.clear()
        llm_domain._ORPHANS.clear()
    env = _Env(log, host, units, adapter)
    try:
        yield env
    finally:
        llm_domain._stop_keepalive()
        llm_domain.bind(None)
        with llm_domain._LOCK:
            llm_domain._GROUPS.clear()
            llm_domain._ORPHANS.clear()
        llm_domain.use_units(llm_domain._UNITS_DEFAULT)


@pytest.fixture
def clean_gpu_tables(monkeypatch):
    for name in ("_IMG_GROUPS", "_TTS_GROUPS", "_ASR_GROUPS",
                 "_GPU_LAST_DOMAIN", "_NODE_PENDING_YIELDS"):
        if hasattr(imagehub, name):
            monkeypatch.setattr(imagehub, name, {})
    if hasattr(imagehub, "_TTS_LEASE"):
        monkeypatch.setattr(imagehub, "_TTS_LEASE", {
            "id": "", "epoch": 0, "expires": 0.0, "users": 0,
            "acquiring": False, "releasing": False, "release_token": ""})
    if hasattr(imagehub, "_tts"):
        monkeypatch.setattr(imagehub, "_tts", {
            "state": "stopped", "active": 0, "pending": 0, "error": None,
            "proc": None, "workers": {}, "adopted_ports": []})
    if hasattr(imagehub, "_tts_synth_jobs"):
        monkeypatch.setattr(imagehub, "_tts_synth_jobs", {})
    if hasattr(imagehub, "_state"):
        monkeypatch.setattr(imagehub, "_state", {"loaded": None,
                                                 "comfy_loaded": None})
    if hasattr(imagehub, "_comfy_state"):
        monkeypatch.setattr(imagehub, "_comfy_state", {"model": None,
                                                       "confirmed_model": None})


# ── 观测夹具（与 tests/test_tts_observation.py 的启用形态一致） ──────────

EMPTY_GW = {"targets": {}, "hot": None, "loading": {}, "loading_total": 0}
OCR_HEALTH = {"ok": True, "domain": "OCR", "serving": 4, "waiting": 1}
PADDLE_HEALTH = {
    "ok": True, "domain": "PADDLEOCR", "serving": 2, "waiting": 3,
    "controller": {"ok": True, "state": "idle"},
    "engines_state": "known",
    "engines": {"vl": {"ready": True, "state": "ready"},
                "v6": {"ready": False, "state": "stopped"}},
}


class _FakeSched:
    def __init__(self, snap):
        self.snap = snap
        self.snapshot_calls = 0

    def snapshot(self):
        self.snapshot_calls += 1
        return copy.deepcopy(self.snap)


@pytest.fixture
def obs_env(monkeypatch):
    warns = []

    def _warn(msg):
        if "ASR" not in str(msg):
            warns.append(msg)

    monkeypatch.setattr(imagehub, "APP_ROLE", "center")
    monkeypatch.setattr(imagehub, "_sched", _FakeSched({
        "targets": {
            "direct:qwen": {"active": 1, "waiting": 2},
            "direct:h3v": {"active": 2, "waiting": 3},
            "tts": {"active": 1, "waiting": 2},
        }}))
    gw = {"targets": {"moss": {"active": 2, "waiting": 1}},
          "hot": "moss", "loading": {}, "loading_total": 0}
    monkeypatch.setattr(imagehub, "_node_obs_enabled_img_vid_domains",
                        lambda: {"IMG", "VID"})
    monkeypatch.setattr(imagehub, "_cluster_hb_warn", _warn)
    monkeypatch.setattr(imagehub, "_svc_alive_cached", lambda *a, **k: False)
    monkeypatch.setattr(imagehub, "_comfy_running", lambda *a, **k: False)
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                        lambda timeout=2.0: None)
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: copy.deepcopy(gw))
    monkeypatch.setattr(
        imagehub, "_gateway_health_snapshot",
        lambda base_url, timeout: copy.deepcopy(
            OCR_HEALTH if base_url == imagehub.OCR_GATEWAY_URL
            else PADDLE_HEALTH
            if base_url == imagehub.PADDLEOCR_GATEWAY_URL else None))
    tts_state = copy.deepcopy(imagehub._tts)
    tts_state.update({"state": "ready", "active": 0, "pending": 0,
                      "error": None})
    monkeypatch.setattr(imagehub, "_tts", tts_state)
    lease = copy.deepcopy(imagehub._TTS_LEASE)
    lease.update({"id": "", "epoch": 0, "expires": 0.0, "users": 0,
                  "acquiring": False, "releasing": False,
                  "release_token": ""})
    monkeypatch.setattr(imagehub, "_TTS_LEASE", lease)
    monkeypatch.setattr(imagehub, "_tts_synth_jobs", {})
    state = copy.deepcopy(getattr(imagehub, "_state", {}))
    state.update({"loaded": None, "comfy_loaded": None})
    monkeypatch.setattr(imagehub, "_state", state)
    monkeypatch.setattr(imagehub, "_comfy_state",
                        {"model": None, "confirmed_model": None})
    if hasattr(imagehub, "_TTS_OBS"):
        monkeypatch.setattr(imagehub, "_TTS_OBS",
                            {"lease_waiters": 0, "extra_load_active": 0})
    if hasattr(imagehub, "_TTS_OBS_WAIT_TIMES"):
        monkeypatch.setattr(imagehub, "_TTS_OBS_WAIT_TIMES", {})
    return warns


# ── 空操作 ──────────────────────────────────────────────────────────────

def test_observation_empty_schedule_unchanged(obs_env, llm_env):
    llm_env.set_models({})
    obs = imagehub._node_domain_observation()
    assert [x["domain"] for x in obs] == [
        "IMG", "VID", "TTS", "OCR", "PADDLEOCR"]
    by = {x["domain"]: x for x in obs}
    assert by["IMG"]["active_jobs"] == 1
    assert by["VID"]["active_jobs"] == 2
    assert by["TTS"]["active_jobs"] == 3
    assert by["OCR"]["active_jobs"] == 4
    assert by["PADDLEOCR"]["active_jobs"] == 2
    assert obs_env == []
    assert llm_env.units.log == []
    assert llm_env.host.log == []


def test_empty_schedule_operations_unchanged_no_systemctl(
        monkeypatch, llm_env, clean_gpu_tables):
    llm_env.set_models({})
    calls = []
    for name in ("_img_idle_release_sweep", "_asr_idle_release_sweep",
                 "_tts_idle_release_sweep"):
        monkeypatch.setattr(
            imagehub, name,
            lambda now=None, _n=name: calls.append((_n, now)) or 0)
    assert imagehub._group_idle_release_sweep_once(now=12.5) == 0
    assert calls == [("_img_idle_release_sweep", 12.5),
                     ("_asr_idle_release_sweep", 12.5),
                     ("_tts_idle_release_sweep", 12.5)]
    assert imagehub._node_apply_yield_leases([]) is None
    assert imagehub._NODE_PENDING_YIELDS == {}

    monkeypatch.setenv("IMAGEHUB_GPU_WARM_RELEASE", "1")
    monkeypatch.setattr(imagehub, "APP_ROLE", "center")
    monkeypatch.setattr(imagehub, "_gpu_warm_pending_on_gpus",
                        lambda g: False)
    monkeypatch.setattr(imagehub, "_gpu_untracked_aster_gpu_pids",
                        lambda g: [])
    monkeypatch.setattr(imagehub, "_gpu_clear_unleased_external",
                        lambda gpus, **kw: {"ok": True, "actions": []})
    res = imagehub._gpu_prepare_for_lease_locked([0], "IMG")
    assert res == {"ok": True, "gpus": [0], "domain": "IMG",
                   "cleared_tts": [], "cleared_img": [], "cleared_asr": [],
                   "actions": []}
    assert imagehub._gpu_active_lease_domains([0]) == set()
    assert imagehub._gpu_any_warm_on_gpus([0]) is False

    monkeypatch.setattr(imagehub, "_gpu_indices", lambda: [0, 1, 2, 3])
    for key in ("img_models", "tts_models", "asr_models", "ocr_models",
                "paddleocr_models", "tts_gpu_workers", "reserved_gpus"):
        monkeypatch.setitem(imagehub._settings, key, {})
    monkeypatch.setitem(imagehub._settings, "llm_models", {})
    assert imagehub._gpu_prepare_allowed_gpus() == []

    assert llm_env.units.log == []
    assert llm_env.host.log == []


# ── 心跳采集 ────────────────────────────────────────────────────────────

def test_observation_adds_llm_domain_when_model_configured(
        obs_env, llm_env):
    llm_env.set_models({"m1": _row(port=8000)})
    llm_env.units.files = [{"name": "llm-a.service", "state": "active"}]
    llm_env.units.states = {"llm-a.service": "active"}
    llm_env.units.declared = {"llm-a.service": {2, 3}}
    llm_env.units.idle = {"llm-a.service": (1, 2)}
    llm_env.units.actual = {"llm-a.service": {2, 3}}
    obs = imagehub._node_domain_observation()
    assert [x["domain"] for x in obs] == [
        "IMG", "VID", "TTS", "OCR", "PADDLEOCR", "LLM"]
    llm = obs[-1]
    assert llm["domain"] == "LLM"
    assert llm["models"] == [{
        "model": "m1",
        "group_id": placement.make_group_id("LLM", [2, 3]),
        "active": 1,
        "queue": 2,
        "oldest_wait_s": 0.0,
        "workers": 4,
        "available": True,
        "loaded": True,
        "actual_gpus": [2, 3],
        "placement_adopt": 1,
        "center_placement": 1,
    }]
    assert obs_env == []


def test_observation_skips_llm_when_domain_disabled(
        obs_env, llm_env, monkeypatch):
    """服务器 LLM 域 enabled=false：节点不再探测/上报 LLM 心跳。"""
    llm_env.adapter.settings_data = {
        "llm_models": {"m1": _row(port=8000)},
        "local_domains": {"LLM": False},
    }
    monkeypatch.setitem(imagehub._settings, "local_domains", {"LLM": False})
    obs = imagehub._node_domain_observation()
    assert [x["domain"] for x in obs] == [
        "IMG", "VID", "TTS", "OCR", "PADDLEOCR"]
    assert llm_env.units.log == []
    assert llm_env.host.log == []


def test_observation_skips_llm_on_observe_exception(
        obs_env, llm_env, monkeypatch):
    llm_env.set_models({"m1": _row(port=8000)})

    def boom():
        raise RuntimeError("observe failed")

    monkeypatch.setattr(llm_domain, "observe", boom)
    obs = imagehub._node_domain_observation()
    assert [x["domain"] for x in obs] == [
        "IMG", "VID", "TTS", "OCR", "PADDLEOCR"]
    assert any("LLM" in w for w in obs_env)


# ── 空闲退租注册与异常隔离 ──────────────────────────────────────────────

def test_idle_release_sweep_registers_llm(
        monkeypatch, clean_gpu_tables):
    calls = []
    for name in ("_img_idle_release_sweep", "_asr_idle_release_sweep",
                 "_tts_idle_release_sweep"):
        monkeypatch.setattr(imagehub, name, lambda now=None: 0)

    def fake_llm_sweep(now=None):
        calls.append(now)
        return 0

    monkeypatch.setattr(llm_domain, "idle_release_sweep",
                        fake_llm_sweep)
    assert imagehub._group_idle_release_sweep_once(now=7.0) == 0
    assert calls == [7.0]


def test_idle_release_sweep_llm_exception_does_not_block_others(
        monkeypatch, clean_gpu_tables):
    calls = []
    monkeypatch.setattr(imagehub, "_img_idle_release_sweep",
                        lambda now=None: calls.append("img") or 2)
    monkeypatch.setattr(imagehub, "_asr_idle_release_sweep",
                        lambda now=None: calls.append("asr") or 2)
    monkeypatch.setattr(imagehub, "_tts_idle_release_sweep",
                        lambda now=None: calls.append("tts") or 2)

    def boom(now=None):
        calls.append("llm")
        raise RuntimeError("sweep failed")

    monkeypatch.setattr(llm_domain, "idle_release_sweep", boom)
    assert imagehub._group_idle_release_sweep_once(now=1.0) == 6
    assert calls == ["img", "asr", "tts", "llm"]


# ── 让路 ────────────────────────────────────────────────────────────────

_LY = {"domain": "LLM", "lease_id": "L9", "epoch": 2,
       "yield_to": "OCR/mineru"}
_TY = {"domain": "TTS", "lease_id": "L7", "epoch": 1,
       "yield_to": "OCR/mineru"}


def test_apply_yield_leases_forwards_only_llm_entries(
        monkeypatch, clean_gpu_tables):
    got = []
    monkeypatch.setattr(llm_domain, "apply_yield_leases",
                        lambda entries: got.append(entries))
    monkeypatch.setattr(imagehub, "_tts_apply_yield_leases", lambda v: None)
    monkeypatch.setattr(imagehub, "_img_apply_yield_leases",
                        lambda dom, v: None)
    monkeypatch.setattr(imagehub, "_asr_apply_yield_leases", lambda v: None)
    imagehub._node_apply_yield_leases([_LY])
    assert got == [[_LY]]
    imagehub._node_apply_yield_leases([_TY])
    assert got == [[_LY], []]
    imagehub._node_apply_yield_leases([])
    assert got == [[_LY], [], []]


def test_apply_yield_leases_real_llm_group_yields_and_restores(
        monkeypatch, llm_env, clean_gpu_tables):
    monkeypatch.setattr(imagehub, "_tts_apply_yield_leases", lambda v: None)
    monkeypatch.setattr(imagehub, "_img_apply_yield_leases",
                        lambda dom, v: None)
    monkeypatch.setattr(imagehub, "_asr_apply_yield_leases", lambda v: None)
    llm_env.set_models({"m1": _row(port=8000)})
    llm_env.units.states = {"llm-a.service": "active"}
    info = llm_domain.adopt_placement("m1", "plc_1", "req-1", "att-1")
    llm_domain.end_request(info["lease_id"], info["epoch"], model="m1")
    item = {"domain": "LLM", "lease_id": info["lease_id"],
            "epoch": info["epoch"], "yield_to": "OCR/mineru"}
    imagehub._node_apply_yield_leases([item])
    entry = llm_env.group(model="m1")
    assert entry["id"] == info["lease_id"]
    assert entry["yielding"] is True and entry["accepting"] is False
    imagehub._node_apply_yield_leases([])
    entry = llm_env.group(model="m1")
    assert entry["yielding"] is False and entry["accepting"] is True


# ── GPU prepare / 查询 ─────────────────────────────────────────────────

def test_prepare_allowed_gpus_includes_llm_only_gpu3(
        monkeypatch, llm_env):
    monkeypatch.setattr(imagehub, "_gpu_indices", lambda: [0, 1, 2, 3])
    for key in ("img_models", "tts_models", "asr_models", "ocr_models",
                "paddleocr_models", "tts_gpu_workers", "reserved_gpus"):
        monkeypatch.setitem(imagehub._settings, key, {})
    monkeypatch.setitem(imagehub._settings, "llm_models",
                        {"m1": _row(gpus=(3,), port=8000)})
    assert imagehub._gpu_prepare_allowed_gpus() == [3]
    assert llm_env.units.log == []


class _FakeReq:
    def __init__(self, body, headers=None, host="127.0.0.1"):
        self._body = json.dumps(body).encode("utf-8")
        self.headers = headers or {}
        self.client = SimpleNamespace(host=host)

    async def stream(self):
        yield self._body


def _prepare_mocks(monkeypatch, llm_env, clean_gpu_tables):
    monkeypatch.setenv("IMAGEHUB_GPU_WARM_RELEASE", "1")
    monkeypatch.setattr(imagehub, "APP_ROLE", "center")
    monkeypatch.setattr(imagehub, "_internal_node_auth", lambda r: None)
    monkeypatch.setattr(imagehub, "_require_local", lambda r: None)
    monkeypatch.setattr(imagehub, "_gpu_indices", lambda: [0, 1, 2, 3])
    for key in ("img_models", "tts_models", "asr_models", "ocr_models",
                "paddleocr_models", "tts_gpu_workers", "reserved_gpus"):
        monkeypatch.setitem(imagehub._settings, key, {})
    monkeypatch.setitem(imagehub._settings, "llm_models",
                        {"m1": _row(gpus=(3,), port=8000)})
    monkeypatch.setattr(imagehub, "_gpu_warm_pending_on_gpus",
                        lambda g: False)
    monkeypatch.setattr(imagehub, "_gpu_untracked_aster_gpu_pids",
                        lambda g: [])
    order = []

    def fake_clear(gpus, **kw):
        order.append(("clear", list(gpus)))
        return {"ok": True, "actions": []}

    monkeypatch.setattr(imagehub, "_gpu_clear_unleased_external",
                        fake_clear)

    def make_evict(result):
        def fake_evict(target, dom, model=None):
            order.append(("evict", list(target), dom, model))
            return result
        return fake_evict

    return order, make_evict


def test_prepare_other_domain_evicts_llm_and_503_on_failure(
        monkeypatch, llm_env, clean_gpu_tables):
    order, make_evict = _prepare_mocks(monkeypatch, llm_env,
                                       clean_gpu_tables)
    monkeypatch.setattr(llm_domain, "evict_for_prepare",
                        make_evict((False, "停止失败: llm-a.service")))
    req = _FakeReq({"gpus": [3], "domain": "IMG", "model": "zimage"})
    with pytest.raises(imagehub.HTTPException) as ei:
        asyncio.run(imagehub.api_internal_gpu_prepare(req))
    assert ei.value.status_code == 503
    assert "LLM" in str(ei.value.detail)
    assert order == [("evict", [3], "IMG", "zimage")]
    assert llm_env.units.log == []

    order.clear()
    monkeypatch.setattr(llm_domain, "evict_for_prepare",
                        make_evict((True, "")))
    req2 = _FakeReq({"gpus": [3], "domain": "IMG", "model": "zimage"})
    res = asyncio.run(imagehub.api_internal_gpu_prepare(req2))
    assert res["ok"] is True
    assert order == [("evict", [3], "IMG", "zimage"),
                     ("clear", [3])]


def test_prepare_llm_domain_passes_dom_and_model(
        monkeypatch, llm_env, clean_gpu_tables):
    order, make_evict = _prepare_mocks(monkeypatch, llm_env,
                                       clean_gpu_tables)
    monkeypatch.setattr(llm_domain, "evict_for_prepare",
                        make_evict((True, "")))
    req = _FakeReq({"gpus": [3], "domain": "LLM", "model": "m1"})
    res = asyncio.run(imagehub.api_internal_gpu_prepare(req))
    assert res["ok"] is True
    assert order[0] == ("evict", [3], "LLM", "m1")
    assert order[1] == ("clear", [3])


def test_prepare_endpoint_llm_missing_model_fails_closed(
        monkeypatch, llm_env, clean_gpu_tables):
    order, make_evict = _prepare_mocks(monkeypatch, llm_env,
                                       clean_gpu_tables)
    llm_env.set_models({"m1": _row(gpus=(3,), port=8000)})
    req = _FakeReq({"gpus": [3], "domain": "LLM"})
    with pytest.raises(imagehub.HTTPException) as ei:
        asyncio.run(imagehub.api_internal_gpu_prepare(req))
    assert ei.value.status_code == 503
    assert "LLM" in str(ei.value.detail)
    assert order == []


def test_has_active_same_domain_group_and_active_domains_include_llm(
        llm_env, clean_gpu_tables):
    llm_env.set_models({"m1": _row(port=8000)})
    llm_env.units.states = {"llm-a.service": "active"}
    info = llm_domain.adopt_placement("m1", "plc_1", "req-1", "att-1")
    try:
        assert imagehub._gpu_has_active_same_domain_group(
            [2, 3], "LLM") is True
        assert imagehub._gpu_has_active_same_domain_group(
            [2, 3], "IMG") is False
        assert "LLM" in imagehub._gpu_active_lease_domains([3])
        assert "LLM" not in imagehub._gpu_active_lease_domains([0])
        assert imagehub._gpu_any_warm_on_gpus([2, 3]) is False
    finally:
        llm_domain.end_request(info["lease_id"], info["epoch"], model="m1")


# ── 托管识别 ────────────────────────────────────────────────────────────

def test_gpu_proc_is_aster_managed_recognizes_llm_unit_pid(
        llm_env, clean_gpu_tables):
    llm_env.set_models({"m1": _row(port=8000)})
    llm_env.host.apps = [(4321, 2, 1000)]
    llm_env.host.proc_units = {4321: "llm-a.service"}
    argv = ["/usr/bin/python3", "-m", "vllm", "serve"]
    assert imagehub._gpu_proc_is_aster_managed(argv, pid=4321) is True
    assert imagehub._gpu_proc_is_aster_managed(argv, pid=9999) is False


# ── 节点内部路由 ────────────────────────────────────────────────────────

class _AuthReq:
    def __init__(self, headers=None, host="127.0.0.1"):
        self.headers = headers or {}
        self.client = SimpleNamespace(host=host)


def test_internal_llm_routes_auth_and_shapes(monkeypatch, llm_env):
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    monkeypatch.setattr(imagehub, "NODE_TOKEN", "tok-node-1")
    llm_env.set_models({"m1": _row(port=8000)})
    llm_env.units.files = [{"name": "llm-a.service", "state": "active"}]
    for fn in (llm_adapter.api_internal_llm_units,
               llm_adapter.api_internal_llm_status):
        with pytest.raises(imagehub.HTTPException) as ei:
            fn(_AuthReq())
        assert ei.value.status_code == 401
        with pytest.raises(imagehub.HTTPException) as ei:
            fn(_AuthReq({"x-node-token": "tok-node-1"}, host="10.1.2.3"))
        assert ei.value.status_code == 403
    ok_headers = {"x-node-token": "tok-node-1"}
    units = llm_adapter.api_internal_llm_units(_AuthReq(ok_headers))
    assert units == {"ok": True,
                     "units": [{"name": "llm-a.service",
                                "state": "active"}]}
    st = llm_adapter.api_internal_llm_status(_AuthReq(ok_headers))
    assert st["ok"] is True
    assert st["domain"] == "LLM"
    assert st["models"] == ["m1"]
    assert isinstance(st["groups"], list)
    assert isinstance(st["pending_releases"], list)
    assert st["keepalive_running"] is False


def test_internal_llm_routes_registered_without_catch_all_route():
    assert imagehub._node_allowed("/api/internal/llm/units") is True
    assert imagehub._node_allowed("/api/internal/llm/status") is True
    paths = [getattr(r, "path", "") for r in imagehub.app.routes]
    assert "/api/internal/llm/units" in paths
    assert "/api/internal/llm/status" in paths
    # 不再注册 7 方法通配路由：不吞既有路径的 405，不改非 LLM 404 语义
    assert "/{path:path}" not in paths


def test_existing_route_wrong_method_keeps_405_and_404_unchanged():
    from fastapi.testclient import TestClient
    client = TestClient(imagehub.app)
    assert client.post("/api/status").status_code == 405
    resp = client.post("/definitely-missing-path")
    assert resp.status_code == 404
    assert resp.headers.get("x-aster-pre-admit-rejected") is None


def _make_request(method="POST", path="/anything", query="x=1",
                  headers=None, body=b"{}"):
    raw_headers = []
    for k, v in (headers or []):
        raw_headers.append((str(k).lower().encode("latin-1"),
                            str(v).encode("latin-1")))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("latin-1"),
        "query_string": query.encode("latin-1"),
        "root_path": "",
        "headers": raw_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    sent = {"done": False}

    async def receive():
        if sent["done"]:
            return {"type": "http.disconnect"}
        sent["done"] = True
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(scope, receive)


def test_node_gate_routes_llm_model_requests_to_proxy_any_path(
        monkeypatch, llm_env):
    llm_env.set_models({"m1": _row(port=8000)})
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    monkeypatch.setattr(imagehub, "NODE_TOKEN", "")

    async def call_next(req):
        return "next"

    # 带调度表模型头：无论路径是否已注册本地路由都交给 LLM 原样转发
    # （缺放置头 -> proxy 的 400，而不是本地路由响应/404）
    for path in ("/anything", "/api/status"):
        req = _make_request("POST", path, "x=1",
                            headers=[("X-Aster-Model", "m1")])
        resp = asyncio.run(imagehub._node_gate(req, call_next))
        assert resp.status_code == 400
    req2 = _make_request("POST", "/anything", "x=1",
                         headers=[("X-Aster-Model", "other")])
    resp = asyncio.run(imagehub._node_gate(req2, call_next))
    assert resp.status_code == 404
    req3 = _make_request("POST", "/anything", "x=1", headers=[])
    resp3 = asyncio.run(imagehub._node_gate(req3, call_next))
    assert resp3.status_code == 404
    # 白名单路径且非 LLM 请求保持原行为（交给后续路由）
    req4 = _make_request("POST", "/api/status", "x=1", headers=[])
    assert asyncio.run(imagehub._node_gate(req4, call_next)) == "next"


def test_is_llm_request_requires_model_in_schedule(llm_env):
    llm_env.set_models({"m1": _row(port=8000)})
    req = _make_request("POST", "/anything", "x=1",
                        headers=[("X-Aster-Model", "m1")])
    assert llm_domain.is_llm_request(req) is True
    req_gid = _make_request(
        "POST", "/anything", "x=1",
        headers=[("X-Aster-Model", "m1"),
                 ("X-Aster-Group-Id",
                  placement.make_group_id("LLM", [2, 3]))])
    assert llm_domain.is_llm_request(req_gid) is True
    req_other_gid = _make_request(
        "POST", "/anything", "x=1",
        headers=[("X-Aster-Model", "m1"),
                 ("X-Aster-Group-Id",
                  placement.make_group_id("IMG", [0, 1]))])
    assert llm_domain.is_llm_request(req_other_gid) is False
    req_empty_gid = _make_request(
        "POST", "/anything", "x=1",
        headers=[("X-Aster-Model", "m1"), ("X-Aster-Group-Id", "")])
    assert llm_domain.is_llm_request(req_empty_gid) is False
    req2 = _make_request("POST", "/anything", "x=1",
                         headers=[("X-Aster-Model", "other")])
    assert llm_domain.is_llm_request(req2) is False
    req3 = _make_request("POST", "/anything", "x=1", headers=[])
    assert llm_domain.is_llm_request(req3) is False


def test_cross_domain_same_model_name_not_swallowed(llm_env, upstream):
    llm_env.set_models({"qwen": _row(unit="llm-q.service", gpus=(2, 3),
                                     port=upstream["port"])})
    llm_env.units.states = {"llm-q.service": "active"}
    img_gid = placement.make_group_id("IMG", [0, 1])
    headers = [("X-Aster-Model", "qwen"), ("X-Aster-Group-Id", img_gid),
               ("X-Aster-Placement-Id", "plc_img"),
               ("X-Aster-Request-Id", "req-1"),
               ("X-Aster-Attempt-Id", "att-1")]
    req = _make_request("POST", "/anything", "x=1", headers=headers,
                        body=b"{}")
    assert llm_domain.is_llm_request(req) is False
    resp = asyncio.run(llm_adapter.api_llm_passthrough("anything", req))
    assert resp.status_code == 404
    assert upstream["state"]["requests"] == []
    assert llm_env.adapter.lease_post_calls == []


# ── 原样转发 ────────────────────────────────────────────────────────────

class _UpstreamServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _UpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state = None

    def log_message(self, *args):
        return

    def _record(self, body):
        with self.state["lock"]:
            self.state["requests"].append({
                "method": self.command,
                "path": self.path,
                "headers": [(k, v) for k, v in self.headers.items()],
                "body": body,
            })

    def do_GET(self):
        return self.do_POST()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length > 0 else b""
        self._record(body)
        if self.path.startswith("/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("X-Upstream", "sse")
            self.end_headers()
            for chunk in (b"data: one\n\n", b"data: two\n\n",
                          b"data: three\n\n"):
                try:
                    self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
                    self.wfile.flush()
                except Exception:
                    return
                time.sleep(0.03)
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except Exception:
                return
            return
        payload = b'{"ok": true, "echo": "yes"}'
        self.send_response(201)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Upstream", "yes")
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()


@pytest.fixture
def upstream():
    state = {"lock": threading.Lock(), "requests": []}
    handler = type("_H", (_UpstreamHandler,), {"state": state})
    server = _UpstreamServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield {"port": server.server_address[1], "state": state}
    finally:
        server.shutdown()
        server.server_close()


_HEADERS = [
    ("X-Aster-Model", "m1"),
    ("X-Aster-Group-Id", placement.make_group_id("LLM", [2, 3])),
    ("X-Aster-Placement-Id", "plc_1"),
    ("X-Aster-Request-Id", "req-1"),
    ("X-Aster-Attempt-Id", "att-1"),
    ("X-Node-Token", "secret-node-token"),
    ("Authorization", "Bearer client-key"),
    ("x-api-key", "client-x"),
    ("X-Custom", "keep-me"),
    ("Content-Type", "application/json"),
]


def test_forward_injects_configured_unit_apikey(
        monkeypatch, llm_env, upstream):
    row = dict(_row(port=upstream["port"]), apikey="sk-unit-secret")
    llm_env.set_models({"m1": row})
    llm_env.units.states = {"llm-a.service": "active"}
    req = _make_request("POST", "/anything", "", headers=_HEADERS,
                        body=b'{"model":"m1"}')
    resp = asyncio.run(llm_adapter.api_llm_passthrough("anything", req))
    assert resp.status_code == 201
    with upstream["state"]["lock"]:
        reqs = list(upstream["state"]["requests"])
    assert len(reqs) == 1
    hdr = {k.lower(): v for k, v in reqs[0]["headers"]}
    assert hdr.get("authorization") == "Bearer sk-unit-secret"
    assert hdr.get("x-api-key") == "sk-unit-secret"
    assert not any(k.lower().startswith("x-aster-")
                   for k, _ in reqs[0]["headers"])


def test_forward_passthrough_preserves_request_and_response(
        monkeypatch, llm_env, upstream):
    llm_env.set_models({"m1": _row(port=upstream["port"])})
    llm_env.units.states = {"llm-a.service": "active"}
    calls = []
    orig_end = llm_domain.end_request

    def rec_end(lease_id, epoch=None, model=None):
        calls.append((lease_id, epoch, model))
        return orig_end(lease_id, epoch, model=model)

    monkeypatch.setattr(llm_domain, "end_request", rec_end)
    sent = b'{"model":"m1","messages":[]}'
    req = _make_request("POST", "/anything", "x=1", headers=_HEADERS,
                        body=sent)
    resp = asyncio.run(llm_adapter.api_llm_passthrough("anything", req))
    assert resp.status_code == 201
    assert resp.body == b'{"ok": true, "echo": "yes"}'
    assert resp.headers.get("x-upstream") == "yes"
    assert resp.headers.get("content-type") == "application/json"
    assert resp.headers.get("x-aster-pre-admit-rejected") is None

    with upstream["state"]["lock"]:
        reqs = list(upstream["state"]["requests"])
    assert len(reqs) == 1
    got = reqs[0]
    assert got["method"] == "POST"
    assert got["path"] == "/anything?x=1"
    assert got["body"] == sent
    hdr = {k.lower(): v for k, v in got["headers"]}
    assert hdr.get("authorization") == "Bearer client-key"
    assert hdr.get("x-api-key") == "client-x"
    assert hdr.get("x-custom") == "keep-me"
    assert hdr.get("content-type") == "application/json"
    assert hdr.get("host") == "127.0.0.1:%d" % upstream["port"]
    assert not any(k.lower().startswith("x-aster-")
                   for k, _ in got["headers"])
    assert "x-node-token" not in hdr

    adopt = [c for c in llm_env.adapter.lease_post_calls
             if c[0] == "/api/cluster/lease/adopt"]
    assert len(adopt) == 1
    assert adopt[0][1]["model"] == "m1"
    assert adopt[0][1]["domain"] == "LLM"
    assert adopt[0][1]["placement_id"] == "plc_1"
    assert adopt[0][1]["request_id"] == "req-1"
    assert adopt[0][1]["attempt_id"] == "att-1"
    assert adopt[0][1]["group_id"] == placement.make_group_id("LLM", [2, 3])
    assert calls == [("L1", 1, "m1")]
    entry = llm_env.group(model="m1", lease_id="L1")
    assert entry is not None
    assert entry["users"] == 0 and entry["active"] == 0


async def _collect_stream(resp):
    chunks = []
    async for chunk in resp.body_iterator:
        chunks.append(chunk)
    return chunks


def test_forward_streams_sse_chunks(llm_env, upstream):
    llm_env.set_models({"m1": _row(port=upstream["port"])})
    llm_env.units.states = {"llm-a.service": "active"}
    req = _make_request("POST", "/stream", "a=1", headers=_HEADERS,
                        body=b"{}")
    resp = asyncio.run(llm_domain.proxy(req))
    assert resp.status_code == 200
    assert resp.headers.get("content-type") == "text/event-stream"
    assert resp.headers.get("x-upstream") == "sse"
    chunks = asyncio.run(_collect_stream(resp))
    assert len(chunks) >= 2
    assert b"".join(chunks) == (
        b"data: one\n\ndata: two\n\ndata: three\n\n")
    assert chunks[0] == b"data: one\n\n"
    entry = llm_env.group(model="m1")
    assert entry is not None
    assert entry["users"] == 0 and entry["active"] == 0


def test_forward_unknown_model_404_no_upstream(llm_env, upstream):
    llm_env.set_models({"m1": _row(port=upstream["port"])})
    llm_env.units.states = {"llm-a.service": "active"}
    headers = [("X-Aster-Model", "other"),
               ("X-Aster-Placement-Id", "plc_1"),
               ("X-Aster-Request-Id", "req-1"),
               ("X-Aster-Attempt-Id", "att-1")]
    req = _make_request("POST", "/anything", "x=1", headers=headers,
                        body=b"{}")
    resp = asyncio.run(llm_adapter.api_llm_passthrough("anything", req))
    assert resp.status_code == 404
    assert resp.headers.get("x-aster-pre-admit-rejected") is None
    assert upstream["state"]["requests"] == []
    assert llm_env.adapter.lease_post_calls == []


def test_forward_adopt_failure_maps_status(llm_env, upstream):
    llm_env.set_models({"m1": _row(port=upstream["port"])})
    llm_env.units.states = {"llm-a.service": "active"}
    req = _make_request("POST", "/anything", "x=1",
                        headers=[("X-Aster-Model", "m1")], body=b"{}")
    resp = asyncio.run(llm_domain.proxy(req))
    assert resp.status_code == 400
    assert "放置标识" in resp.body.decode("utf-8")
    assert resp.headers.get("x-aster-pre-admit-rejected") == "1"
    assert upstream["state"]["requests"] == []


def test_forward_denies_blocked_paths_and_disallowed_methods(llm_env, upstream):
    llm_env.set_models({"m1": _row(port=upstream["port"])})
    llm_env.units.states = {"llm-a.service": "active"}
    for path in ("/load", "/sleep", "/reset_prefix_cache",
                 "/collective_rpc"):
        req = _make_request("POST", path, "", headers=_HEADERS, body=b"{}")
        resp = asyncio.run(llm_adapter.api_llm_passthrough(path, req))
        assert resp.status_code == 404
        assert "path_denied" in resp.body.decode("utf-8")
        assert resp.headers.get("x-aster-pre-admit-rejected") is None
    for method in ("PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"):
        req = _make_request(method, "/anything", "x=1", headers=_HEADERS,
                            body=b"")
        resp = asyncio.run(llm_adapter.api_llm_passthrough("anything", req))
        assert resp.status_code == 405
        assert resp.headers.get("x-aster-pre-admit-rejected") is None
    assert upstream["state"]["requests"] == []
    assert llm_env.adapter.lease_post_calls == []


def test_forward_get_allowed(llm_env, upstream):
    llm_env.set_models({"m1": _row(port=upstream["port"])})
    llm_env.units.states = {"llm-a.service": "active"}
    req = _make_request("GET", "/anything", "x=1", headers=_HEADERS,
                        body=b"")
    resp = asyncio.run(llm_adapter.api_llm_passthrough("anything", req))
    assert resp.status_code == 201
    assert resp.body == b'{"ok": true, "echo": "yes"}'
    with upstream["state"]["lock"]:
        reqs = list(upstream["state"]["requests"])
    assert len(reqs) == 1
    assert reqs[0]["method"] == "GET"
    assert reqs[0]["path"] == "/anything?x=1"


def test_forward_request_body_limit_413(monkeypatch, llm_env, upstream):
    monkeypatch.setattr(llm_domain, "_PROXY_REQUEST_BODY_LIMIT", 16)
    llm_env.set_models({"m1": _row(port=upstream["port"])})
    llm_env.units.states = {"llm-a.service": "active"}
    req = _make_request("POST", "/anything", "x=1", headers=_HEADERS,
                        body=b"x" * 32)
    resp = asyncio.run(llm_adapter.api_llm_passthrough("anything", req))
    assert resp.status_code == 413
    assert resp.headers.get("x-aster-pre-admit-rejected") == "1"
    # Content-Length 超限：直接拒绝，不读请求体
    req2 = _make_request("POST", "/anything", "x=1",
                         headers=_HEADERS + [("Content-Length", "999")],
                         body=b"")
    resp2 = asyncio.run(llm_adapter.api_llm_passthrough("anything", req2))
    assert resp2.status_code == 413
    assert resp2.headers.get("x-aster-pre-admit-rejected") == "1"
    assert upstream["state"]["requests"] == []
    assert llm_env.adapter.lease_post_calls == []


def test_forward_large_response_uses_streaming(monkeypatch, llm_env,
                                               upstream):
    monkeypatch.setattr(llm_domain, "_PROXY_RESPONSE_BUFFER_LIMIT", 16)
    llm_env.set_models({"m1": _row(port=upstream["port"])})
    llm_env.units.states = {"llm-a.service": "active"}
    req = _make_request("POST", "/anything", "x=1", headers=_HEADERS,
                        body=b"{}")
    resp = asyncio.run(llm_adapter.api_llm_passthrough("anything", req))
    assert resp.status_code == 201
    assert hasattr(resp, "body_iterator")
    chunks = asyncio.run(_collect_stream(resp))
    assert b"".join(chunks) == b'{"ok": true, "echo": "yes"}'
    entry = llm_env.group(model="m1")
    assert entry is not None
    assert entry["users"] == 0 and entry["active"] == 0


def test_forward_stream_background_cleanup_without_iteration(llm_env,
                                                             upstream):
    llm_env.set_models({"m1": _row(port=upstream["port"])})
    llm_env.units.states = {"llm-a.service": "active"}
    req = _make_request("POST", "/stream", "a=1", headers=_HEADERS,
                        body=b"{}")
    resp = asyncio.run(llm_domain.proxy(req))
    assert resp.status_code == 200
    entry = llm_env.group(model="m1")
    assert entry is not None and entry["users"] == 1
    assert resp.background is not None
    asyncio.run(resp.background())
    entry = llm_env.group(model="m1")
    assert entry["users"] == 0 and entry["active"] == 0


def test_forward_cancel_after_adopt_cleans_up(monkeypatch, llm_env,
                                              upstream):
    llm_env.set_models({"m1": _row(port=upstream["port"])})
    llm_env.units.states = {"llm-a.service": "active"}
    calls = []
    orig_end = llm_domain.end_request

    def rec_end(lease_id, epoch=None, model=None):
        calls.append((lease_id, epoch, model))
        return orig_end(lease_id, epoch, model=model)

    monkeypatch.setattr(llm_domain, "end_request", rec_end)
    real_rtp = llm_domain.run_in_threadpool

    async def fake_rtp(func, *args):
        if func is llm_domain._open_upstream:
            raise asyncio.CancelledError()
        return await real_rtp(func, *args)

    monkeypatch.setattr(llm_domain, "run_in_threadpool", fake_rtp)
    req = _make_request("POST", "/anything", "x=1", headers=_HEADERS,
                        body=b"{}")
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(llm_adapter.api_llm_passthrough("anything", req))
    assert calls == [("L1", 1, "m1")]
    entry = llm_env.group(model="m1")
    assert entry is not None
    assert entry["users"] == 0 and entry["active"] == 0
    assert upstream["state"]["requests"] == []


def test_gpu_evict_warm_for_target_invokes_llm_evict_without_warm(
        monkeypatch, llm_env, clean_gpu_tables):
    llm_env.set_models({"m1": _row(gpus=(2,), port=8000)})
    assert llm_domain.warm_on_gpus([2]) is False
    calls = []

    def fake_evict(target, dom, model=None):
        calls.append((list(target), dom, model))
        return (True, "")

    monkeypatch.setattr(llm_domain, "evict_for_prepare", fake_evict)
    imagehub._gpu_evict_warm_for_target([2], "IMG")
    assert calls == [([2], "IMG", "")]


def test_gpu_evict_warm_for_target_and_clear_for_lease_fail_closed(
        monkeypatch, llm_env, clean_gpu_tables):
    llm_env.set_models({"m1": _row(gpus=(2,), port=8000)})
    monkeypatch.setattr(llm_domain, "evict_for_prepare",
                        lambda target, dom, model=None:
                        (False, "停止失败: llm-a.service"))
    cleared = []
    monkeypatch.setattr(
        imagehub, "_gpu_clear_unleased_external",
        lambda gpus, **kw: cleared.append(list(gpus)) or {"ok": True})
    imagehub._GPU_LAST_DOMAIN.clear()
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._gpu_evict_warm_for_target([2], "IMG")
    assert ei.value.status_code == 503
    assert "LLM" in str(ei.value.detail)
    with pytest.raises(imagehub.HTTPException) as ei2:
        imagehub._gpu_clear_for_lease([2], domain="IMG")
    assert ei2.value.status_code == 503
    assert "LLM" in str(ei2.value.detail)
    assert cleared == []


# ── _LlmAdapter 委托与 startup 钩子 ────────────────────────────────────

class _HttpErr(Exception):
    def __init__(self, code):
        super().__init__("HTTP %d" % code)
        self.code = code


def test_llm_adapter_delegates_to_app(monkeypatch):
    adapter = llm_adapter._LlmAdapter()
    assert adapter.settings() is imagehub._settings
    monkeypatch.setattr(imagehub, "_gpu_warm_release_effective",
                        lambda: True)
    assert adapter.warm_enabled() is True
    monkeypatch.setattr(imagehub, "_gpu_warm_release_effective",
                        lambda: False)
    assert adapter.warm_enabled() is False

    calls = []

    def fake_release(lid, ep, dom, attempts=2):
        calls.append((lid, ep, dom))
        if lid == "L404":
            raise _HttpErr(404)
        if lid == "L500":
            raise _HttpErr(500)
        return None

    monkeypatch.setattr(imagehub, "_center_release_lease_with_retry",
                        fake_release)
    assert adapter.release_lease("L1", 3) is True
    assert calls == [("L1", 3, "LLM")]
    assert adapter.release_lease("L404", 1) is True
    assert adapter.release_lease("L500", 1) is False

    posted = []

    def fake_post(path, body, timeout=30):
        posted.append((path, body, timeout))
        return {"ok": True}

    monkeypatch.setattr(imagehub, "_center_lease_post", fake_post)
    assert adapter.lease_post("/api/cluster/lease/adopt",
                              {"a": 1}, 5.0) == {"ok": True}
    assert posted == [("/api/cluster/lease/adopt", {"a": 1}, 5.0)]
    # 无 renew_lease 时 llm_domain 经 lease_post 续租
    posted.clear()
    assert llm_domain._renew_one(adapter, "L9", 4) == "ok"
    assert posted == [
        ("/api/cluster/lease/renew",
         {"lease_id": "L9", "epoch": 4, "domain": "LLM",
          "ttl_s": llm_domain.RENEW_TTL_S}, 15.0)]

    assert isinstance(adapter.now(), float)
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    assert adapter.group_idle_grace_s() == 15.0
    monkeypatch.delenv("IMAGEHUB_LLM_RELEASE_VRAM_MB", raising=False)
    assert adapter.vram_release_mb() == 200
    monkeypatch.setenv("IMAGEHUB_LLM_RELEASE_VRAM_MB", "350")
    assert adapter.vram_release_mb() == 350
    monkeypatch.setenv("IMAGEHUB_LLM_RELEASE_VRAM_MB", "bad")
    assert adapter.vram_release_mb() == 200
    monkeypatch.setenv("IMAGEHUB_LLM_RELEASE_VRAM_MB", "-1")
    assert adapter.vram_release_mb() == 200
    import llm_unit
    assert isinstance(adapter.unit_host, llm_unit.UnitHost)


def test_llm_domain_startup_hook_only_node_role(monkeypatch):
    bound = []
    started = []
    monkeypatch.setattr(llm_domain, "bind",
                        lambda adapter: bound.append(adapter))
    monkeypatch.setattr(llm_domain, "startup",
                        lambda: started.append(True))
    monkeypatch.setattr(imagehub, "APP_ROLE", "center")
    imagehub._llm_domain_startup()
    assert bound == [] and started == []
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    imagehub._llm_domain_startup()
    assert len(bound) == 1
    assert isinstance(bound[0], llm_adapter._LlmAdapter)
    assert started == [True]


# ── 配置变更收敛钩子 ────────────────────────────────────────────────────

def _cfg_snap(rev, domains=None):
    return {"ok": True, "schema_version": 1, "server_id": "srv-a",
            "epoch": "e-llm", "revision": rev, "domains": domains or {}}


def test_cluster_cfg_apply_calls_llm_config_changed(monkeypatch, tmp_path):
    cfg = {"epoch": "", "revision": 0, "applied_at": 0.0, "server_id": "",
           "last_try": 0.0, "last_error": "", "pending_restart": [],
           "pending_revisions": {}, "pending_applied_at": {},
           "pending_ready_instances": {}, "retry_pending": False,
           "snapshot": None, "loaded": True}
    monkeypatch.setattr(imagehub, "_CLUSTER_CFG", cfg)
    monkeypatch.setattr(imagehub, "SETTINGS_FILE",
                        str(tmp_path / "settings.json"))
    monkeypatch.setattr(imagehub, "_save_settings", lambda: True)
    monkeypatch.setattr(imagehub, "_cluster_cfg_cache_save",
                        lambda data: None)
    calls = []
    monkeypatch.setattr(llm_domain, "config_changed",
                        lambda: calls.append("cfg"))
    assert imagehub._cluster_cfg_apply(_cfg_snap(1)) == "unchanged"
    assert calls == ["cfg"]

    def boom():
        calls.append("boom")
        raise RuntimeError("config changed failed")

    monkeypatch.setattr(llm_domain, "config_changed", boom)
    monkeypatch.setattr(imagehub, "SETTINGS_FILE",
                        str(tmp_path / "settings2.json"))
    cfg["epoch"] = ""
    cfg["revision"] = 0
    assert imagehub._cluster_cfg_apply(_cfg_snap(2)) == "unchanged"
    assert calls[-1] == "boom"


# ── end_request 跳过启动中条目 ─────────────────────────────────────────

def test_find_for_end_locked_skips_starting_entry(llm_env):
    starting = {"id": "L1", "epoch": 1, "users": 1, "active": 1,
                "model": "m1", "_starting": True}
    running = {"id": "L1", "epoch": 1, "users": 1, "active": 1,
               "model": "m2"}
    with llm_domain._LOCK:
        llm_domain._GROUPS.clear()
        llm_domain._GROUPS[("m1", (2, 3))] = starting
        llm_domain._GROUPS[("m2", (2, 3))] = running
    try:
        assert llm_domain._find_for_end_locked("L1", 1) is running
        assert llm_domain._find_for_end_locked(
            "L1", 1, model="m1") is starting
    finally:
        with llm_domain._LOCK:
            llm_domain._GROUPS.clear()


def test_has_activity_on_gpus_covers_rows_and_groups(llm_env,
                                                     clean_gpu_tables):
    assert llm_domain.has_activity_on_gpus([2, 3]) is False
    llm_env.set_models({"m1": _row(gpus=(2,), port=8000)})
    assert llm_domain.has_activity_on_gpus([2]) is True
    assert llm_domain.has_activity_on_gpus([0]) is False
    llm_env.units.states = {"llm-a.service": "active"}
    llm_domain.adopt_placement("m1", "plc_1", "req-1", "att-1")
    # 模型移出调度表后账本条目仍在：仍算 LLM 活动
    llm_env.set_models({})
    assert llm_domain.has_activity_on_gpus([2]) is True
    assert llm_domain.has_activity_on_gpus([0]) is False


# ── Task 7 追加要求 E：LLM 域驱逐守卫与 allowed_gpus ──────────────────

def test_gpu_evict_warm_for_target_skips_llm_without_model_for_llm_domain(
        monkeypatch, llm_env, clean_gpu_tables):
    llm_env.set_models({"m1": _row(gpus=(2,), port=8000)})
    calls = []

    def fake_evict(target, dom, model=None):
        calls.append((list(target), dom, model))
        return (True, "")

    monkeypatch.setattr(llm_domain, "evict_for_prepare", fake_evict)
    # LLM 域未传 model：跳过 LLM 驱逐，不得因恒失败抛 503
    imagehub._gpu_evict_warm_for_target([2], "LLM")
    assert calls == []
    # 传入 model 时照常调用
    imagehub._gpu_evict_warm_for_target([2], "LLM", model="m1")
    assert calls == [([2], "LLM", "m1")]
    # 其它域不受守卫影响
    imagehub._gpu_evict_warm_for_target([2], "IMG")
    assert calls[-1] == ([2], "IMG", "")


def test_rows_exclude_gpu_outside_managed_gpus_with_real_adapter(
        monkeypatch, llm_env, clean_gpu_tables):
    """E2：_rows 的 allowed_gpus 用本机实际可租卡，非法 GPU 行不进入调度表。"""
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    monkeypatch.setattr(imagehub, "_gpu_indices", lambda: [0, 1, 2, 3])
    for key in ("img_models", "tts_models", "asr_models", "ocr_models",
                "paddleocr_models", "tts_gpu_workers", "reserved_gpus"):
        monkeypatch.setitem(imagehub._settings, key, {})
    monkeypatch.setitem(imagehub._settings, "llm_models", {
        "ok": _row(unit="llm-ok.service", gpus=(2,), port=8000),
        "bad": _row(unit="llm-bad.service", gpus=(9,), port=8001),
    })
    llm_domain.bind(imagehub._LlmNodeAdapter())
    rows = llm_domain._rows()
    assert list(rows) == ["ok"]
    assert rows["ok"]["gpus"] == [2]
    llm_env.units.files = [
        {"name": "llm-ok.service", "state": "inactive"},
        {"name": "llm-bad.service", "state": "inactive"},
    ]
    monkeypatch.setattr(llm_domain, "_host", lambda: llm_env.host)
    obs = llm_domain.observe()
    assert [m["model"] for m in obs["models"]] == ["ok"]


def test_gpu_warm_pending_includes_llm_warm_pending(llm_env, clean_gpu_tables):
    """E/prepare 等待：LLM 组中心热退租释放进行中时 _gpu_warm_pending_on_gpus 为真。"""
    with llm_domain._LOCK:
        llm_domain._GROUPS[("m1", (2,))] = {
            "gpus": [2], "warm_pending": True}
    try:
        assert imagehub._gpu_warm_pending_on_gpus([2]) is True
        assert imagehub._gpu_warm_pending_on_gpus([0]) is False
    finally:
        with llm_domain._LOCK:
            llm_domain._GROUPS.clear()


def test_llm_domain_startup_event_registered_not_adapter_class():
    """Critical：startup 事件必须注册 _llm_domain_startup，不得误装饰到适配器类。"""
    on_startup = imagehub.app.router.on_startup
    assert imagehub._llm_domain_startup in on_startup
    assert imagehub._LlmNodeAdapter not in on_startup

def test_deploy_gate_ignores_old_llm_heartbeat_when_domain_disabled():
    """LLM 域禁用后，旧的不新鲜/忙碌 LLM 心跳不得卡住部署闸门；启用时仍要求心跳。"""
    import time as _time
    now = _time.time()
    st = {
        "busy": False, "switching": False,
        "queue": {"waiting": 0, "targets": {}},
        "tts_queue": {"waiting": 0, "loading_total": 0, "targets": {}},
        "tts": {"active": 0, "pending": 0},
        "pools": {"tela": {}},
        "domains": {"IMG": "stopped", "VID": "stopped",
                    "TTS": "stopped", "ASR": "stopped"},
    }
    base_hbs = [{
        "server_id": "srv-a", "domain": dom, "updated": now - 1,
        "active_jobs": 0, "queue_depth": 0,
    } for dom in ("IMG", "VID", "TTS", "ASR")]
    stale_llm_hb = {
        "server_id": "srv-a", "domain": "LLM", "updated": now - 60,
        "active_jobs": 1, "queue_depth": 1,
    }
    cfg_disabled = [{
        "id": "srv-a", "enabled": True, "drain": True,
        "domains": {"LLM": {"enabled": False, "models": {}}},
    }]
    res = imagehub._deploy_gate_evaluate(
        server_time=now, active_forwards=0, leases=[], waiting=[],
        heartbeat_domains=base_hbs + [stale_llm_hb],
        servers_cfg=cfg_disabled,
        node_statuses={"srv-a": st})
    assert res["idle"] is True, res["reasons"]
    assert not any("LLM" in r for r in res["reasons"])

    cfg_enabled = [{
        "id": "srv-a", "enabled": True, "drain": True,
        "domains": {"LLM": {"enabled": True, "models": {}}},
    }]
    res2 = imagehub._deploy_gate_evaluate(
        server_time=now, active_forwards=0, leases=[], waiting=[],
        heartbeat_domains=list(base_hbs), servers_cfg=cfg_enabled,
        node_statuses={"srv-a": st})
    assert res2["idle"] is False
    assert "missing_heartbeat:srv-a:LLM" in res2["reasons"]

def test_group_idle_release_sweep_not_blocked_by_llm_stop(
        monkeypatch, llm_env, clean_gpu_tables):
    """共享 sweeper 调用 LLM 冷退租时：stop 阻塞不拖住本轮扫描，其它域照常执行，
    再次扫描/保活不重复 stop 同一 key。"""
    llm_env.set_models({"m1": _row(gpus=(2, 3), port=8000)})
    llm_env.adapter.warm = False
    llm_env.adapter.now_value = 1000.0
    info = llm_domain.adopt_placement("m1", "plc_1", "req-1", "att-1")
    llm_domain.end_request(info["lease_id"], info["epoch"])
    gate = threading.Event()
    llm_env.units.stop_gate = gate
    llm_env.units.stop_started.clear()
    other = []
    monkeypatch.setattr(imagehub, "_img_idle_release_sweep",
                        lambda now=None: other.append("IMG") or 0)
    monkeypatch.setattr(imagehub, "_asr_idle_release_sweep",
                        lambda now=None: other.append("ASR") or 0)
    monkeypatch.setattr(imagehub, "_tts_idle_release_sweep",
                        lambda now=None: other.append("TTS") or 0)
    try:
        t0 = time.monotonic()
        assert imagehub._group_idle_release_sweep_once(now=1015.0) == 0
        assert time.monotonic() - t0 < 0.5
        assert other == ["IMG", "ASR", "TTS"]
        assert llm_env.units.stop_started.wait(3.0)
        t0 = time.monotonic()
        assert imagehub._group_idle_release_sweep_once(now=1020.0) == 0
        assert time.monotonic() - t0 < 0.5
        time.sleep(0.05)
        stops = [c for c in llm_env.units.log
                 if c[0] == "stop_and_confirm"]
        assert len(stops) == 1
    finally:
        gate.set()
    deadline = time.monotonic() + 3.0
    while (llm_domain._cold_release_thread_alive(("m1", (2, 3)))
           and time.monotonic() < deadline):
        time.sleep(0.005)
    assert not llm_domain._cold_release_thread_alive(("m1", (2, 3)))
    g = llm_env.group(model="m1")
    assert g["center_released"] is True
    assert g["releasing"] is False
