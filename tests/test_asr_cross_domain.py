"""Task9b：ASR 跨域让路按 GPU 冲突收敛（图像/TTS 目标卡），legacy 保持整模型。"""

import copy
import json
import os
import tempfile
import threading
import time
import urllib.error

import pytest
from starlette.requests import Request

TMP = tempfile.mkdtemp(prefix="imagehub-asr-cross-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import app as imagehub  # noqa: E402
import placement  # noqa: E402

MODEL = "qwen3-asr-1.7b"


def _gid(gpus):
    return placement.make_group_id("ASR", list(gpus))


def _configure(monkeypatch, gpus=(0, 1), workers_map=None, workers=1):
    if workers_map is None:
        workers_map = {str(g): workers for g in gpus}
    asr_models = dict(imagehub._settings.get("asr_models") or {})
    asr_models[MODEL] = {
        "enabled": True, "gpus": list(gpus), "workers": workers,
        "cards": 1,
        "workers_map": {str(k): int(v) for k, v in workers_map.items()},
    }
    monkeypatch.setitem(imagehub._settings, "asr_models", asr_models)
    local_domains = dict(imagehub._settings.get("local_domains") or {})
    local_domains["ASR"] = True
    monkeypatch.setitem(imagehub._settings, "local_domains", local_domains)


def _entry(monkeypatch, gpus=(0,), workers=1, users=0, lid=None,
           epoch=1, accepting=True, stopping=False, releasing=False):
    lid = lid or ("lease-" + "-".join(map(str, gpus)))
    meta = {"placement_id": "plc-" + lid, "model": MODEL,
            "group_id": _gid(gpus), "gpus": list(gpus),
            "workers": workers, "mem_budget_mb": 0}
    with imagehub._ASR_GROUPS_LOCK:
        ent = imagehub._asr_group_new_entry_locked(
            meta, lid, epoch, time.time() + 1800, users=users,
            accepting=accepting, stopping=stopping, releasing=releasing)
    return ent


class _Resp:
    def __init__(self, body):
        self.status = 200
        self.code = 200
        self._body = body if isinstance(body, bytes) else json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n=-1):
        out, self._body = self._body, b""
        return out


class _FakeGw:
    """按 GPU 记录 ASR worker 加载状态与卸载调用。"""

    def __init__(self):
        self.loaded = {0: True, 1: True}
        self.unloads = []
        self.models_calls = 0

    def open(self, rq, timeout=None):
        url = rq if isinstance(rq, str) else rq.full_url
        if url.endswith("/api/models"):
            self.models_calls += 1
            workers = []
            for g, loaded in sorted(self.loaded.items()):
                workers.append({"port": 5750 + g, "gpus": [g],
                                "alive": bool(loaded),
                                "loaded": bool(loaded), "active": 0})
            return _Resp({"ok": True, "models": {MODEL: {
                "available": True, "configured": len(workers),
                "running": sum(1 for w in workers if w["alive"]),
                "loaded": sum(1 for w in workers if w["loaded"]),
                "workers": workers}}})
        if url.endswith("/api/unload"):
            body = json.loads((rq.data or b"{}").decode())
            headers = {k.lower(): v for k, v in rq.header_items()}
            self.unloads.append((headers, body))
            if body.get("group_id") or headers.get("x-asr-group-id"):
                for g in body.get("gpus") or []:
                    self.loaded[int(g)] = False
            else:
                for g in list(self.loaded):
                    self.loaded[g] = False
            return _Resp({"ok": True})
        raise AssertionError("unexpected " + url)


@pytest.fixture(autouse=True)
def env(monkeypatch):
    old_groups = copy.deepcopy(imagehub._ASR_GROUPS)
    old_active = imagehub._asr_active
    old_gpu_active = dict(imagehub._asr_gpu_active)
    old_unknown = imagehub._asr_active_unknown
    old_settings = copy.deepcopy(imagehub._settings)
    old_service_gpus = dict(imagehub._SERVICE_GPUS)
    old_state = copy.deepcopy(imagehub._state)
    old_comfy = copy.deepcopy(imagehub._comfy_state)
    old_tts_groups = copy.deepcopy(imagehub._TTS_GROUPS)
    old_tts = copy.deepcopy(imagehub._tts)
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS.clear()
    imagehub._asr_active = 0
    imagehub._asr_gpu_active = {}
    imagehub._asr_active_unknown = 0
    if hasattr(imagehub, "_IMG_PLACEMENT_TLS"):
        imagehub._img_placement_tls_clear()
    monkeypatch.setattr(imagehub, "_asr_group_start_release_retry",
                        lambda entry=None: None)
    monkeypatch.setattr(imagehub, "_asr_group_start_renewer",
                        lambda entry=None: None)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    monkeypatch.setattr(imagehub, "_save_state", lambda *a, **k: None)
    yield
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS.clear()
        imagehub._ASR_GROUPS.update(old_groups)
    imagehub._asr_active = old_active
    imagehub._asr_gpu_active = old_gpu_active
    imagehub._asr_active_unknown = old_unknown
    imagehub._settings.clear()
    imagehub._settings.update(old_settings)
    imagehub._SERVICE_GPUS.clear()
    imagehub._SERVICE_GPUS.update(old_service_gpus)
    imagehub._state.clear()
    imagehub._state.update(old_state)
    imagehub._comfy_state.clear()
    imagehub._comfy_state.update(old_comfy)
    imagehub._TTS_GROUPS.clear()
    imagehub._TTS_GROUPS.update(old_tts_groups)
    imagehub._tts.clear()
    imagehub._tts.update(old_tts)
    if hasattr(imagehub, "_IMG_PLACEMENT_TLS"):
        imagehub._img_placement_tls_clear()


def _set_image_ctx(gpus):
    imagehub._IMG_PLACEMENT_TLS.ctx = {
        "gpus": list(gpus), "domain": "IMG", "model": "qwen",
        "placement_id": "plc-img", "lease_id": "lease-img",
        "epoch": 1, "plan": {"svc": "qwen", "gpus": list(gpus)},
        "handed_off": False}


# ---------------------------------------------------------------------------
# 图像让路：只停冲突 GPU 的 ASR 组
# ---------------------------------------------------------------------------

def test_asr_release_for_image_only_conflicts_target_gpu_groups(monkeypatch):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 1, "1": 1},
               workers=1)
    gw = _FakeGw()
    monkeypatch.setattr(imagehub.urllib.request, "urlopen", gw.open)
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", gw)
    # 组0（GPU0）空闲引用；组1（GPU1）仍有 users=1 且在途（不得阻塞）
    _entry(monkeypatch, gpus=(0,), workers=1, users=0, lid="lease-g0")
    _entry(monkeypatch, gpus=(1,), workers=1, users=1, lid="lease-ghot")
    _set_image_ctx([0])
    marks = []
    orig_mark = imagehub._asr_groups_mark_unloaded

    def wrapped_mark(gpus=None):
        marks.append(gpus)
        return orig_mark(gpus=gpus)

    monkeypatch.setattr(imagehub, "_asr_groups_mark_unloaded",
                        wrapped_mark)
    monkeypatch.setattr(imagehub, "_asr_rearm_releasing_groups", lambda: 0)
    assert imagehub._asr_release_target_gpus() == [0]
    assert imagehub._asr_gateway_loaded_on_gpus([0]) == [
        (MODEL, 5750, [0])]
    t0 = time.time()
    imagehub._asr_release_for_image(timeout=3)
    assert time.time() - t0 < 2.5
    # 只卸载 GPU0 组（带组头与组卡），GPU1 的组未被停
    assert len(gw.unloads) == 1
    headers, body = gw.unloads[0]
    assert headers["x-asr-gpus"] == "0"
    assert body["gpus"] == [0] and body["group_id"] == _gid([0])
    assert gw.loaded[0] is False
    assert gw.loaded[1] is True
    assert marks and all(m == [0] for m in marks)
    g0 = imagehub._asr_group_snapshot("lease-g0")
    g1 = imagehub._asr_group_snapshot("lease-ghot")
    assert g0["releasing"] is True and g0["accepting"] is False
    assert g1["releasing"] is False and g1["accepting"] is True
    assert g1["users"] == 1


def test_asr_gateway_unload_gpus_skips_active_conflict_group(monkeypatch):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 1, "1": 1},
               workers=1)
    gw = _FakeGw()
    monkeypatch.setattr(imagehub.urllib.request, "urlopen", gw.open)
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", gw)
    _entry(monkeypatch, gpus=(0,), workers=1, users=1, lid="lease-busy")
    assert imagehub._asr_gateway_unload(gpus=[0]) is False
    assert gw.unloads == []


def test_asr_release_for_image_legacy_without_ctx_keeps_whole_model_semantics(
        monkeypatch):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 1, "1": 1},
               workers=1)
    calls = []
    state = {"loaded": 1}

    def fake_unload(*a, **k):
        calls.append((a, k))
        state["loaded"] = 0
        return True

    monkeypatch.setattr(imagehub, "_asr_gateway_unload", fake_unload)
    monkeypatch.setattr(imagehub, "_wait_asr_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    monkeypatch.setattr(imagehub, "_asr_groups_mark_unloaded",
                        lambda *a, **k: 0)
    monkeypatch.setattr(imagehub, "_asr_rearm_releasing_groups", lambda: 0)

    class _R:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            return json.dumps({"ok": True, "models": {MODEL: {
                "running": state["loaded"], "loaded": state["loaded"],
                "workers": [{"port": 5750, "gpus": [0],
                             "alive": bool(state["loaded"])}]}}}).encode()

    class _Op:
        def open(self, rq, timeout=None):
            return _R()

    monkeypatch.setattr(imagehub.urllib.request, "urlopen",
                        lambda *a, **k: _R())
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", _Op())
    monkeypatch.setattr(imagehub.time, "sleep", lambda _s: None)
    imagehub._asr_release_for_image(timeout=3)
    assert len(calls) == 1
    assert calls[0][0] == ()          # 无位置 gpus 参数：legacy 整模型语义
    assert calls[0][1].get("mark_groups") is False  # 组标记由 arbiter 内统一执行


# ---------------------------------------------------------------------------
# ASR 资源窗口：按目标 GPU 释放图像后端/计数
# ---------------------------------------------------------------------------

def test_image_release_for_asr_only_stops_services_on_target_gpus(monkeypatch):
    _configure(monkeypatch)
    imagehub._SERVICE_GPUS.clear()
    imagehub._SERVICE_GPUS.update({"qwen": [0, 1], "zimage": [0],
                                   "moss": [1]})
    stopped = []
    monkeypatch.setattr(imagehub, "stop_service",
                        lambda k: stopped.append(("svc", k)))
    monkeypatch.setattr(imagehub, "_stop_comfy",
                        lambda: stopped.append(("comfy", "comfy")))
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0, 1])
    imagehub._image_release_for_asr(gpus=[0])
    assert ("svc", "qwen") in stopped
    assert ("svc", "zimage") in stopped
    assert ("svc", "moss") not in stopped
    assert ("comfy", "comfy") in stopped
    # 目标 GPU1 时不冲突的 GPU0-only 服务保留
    stopped.clear()
    imagehub._SERVICE_GPUS.update({"qwen": [0], "zimage": [0],
                                   "moss": [1]})
    imagehub._image_release_for_asr(gpus=[1])
    assert ("svc", "qwen") not in stopped
    assert ("svc", "zimage") not in stopped
    assert ("svc", "moss") in stopped


def test_asr_resource_session_tracks_per_gpu_active_and_scopes_image(
        monkeypatch):
    _configure(monkeypatch)
    seen = {"wait": [], "release": [], "busy": []}
    monkeypatch.setattr(imagehub, "_wait_image_idle",
                        lambda timeout, gpus=None:
                        seen["wait"].append(list(gpus or [])) or True)
    monkeypatch.setattr(imagehub, "_image_busy",
                        lambda gpus=None:
                        seen["busy"].append(None if gpus is None
                                            else list(gpus)) or False)
    monkeypatch.setattr(imagehub, "_image_release_for_asr",
                        lambda gpus=None: seen["release"].append(
                            None if gpus is None else list(gpus)))
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    # GPU1 上已有 ASR 请求：GPU0 组请求不复用其窗口，仍需等待/让路
    imagehub._asr_active_inc([1])
    with imagehub._asr_resource_session(gpus=[0]):
        assert imagehub._asr_active == 2
        assert imagehub._asr_active_on_gpus([0]) == 1
        assert imagehub._asr_active_on_gpus([1]) == 1
    assert imagehub._asr_active == 1
    assert imagehub._asr_active_on_gpus([0]) == 0
    assert seen["wait"] == [[0]]
    assert seen["release"] == [[0]]
    imagehub._asr_active_dec([1])
    assert imagehub._asr_active == 0
    # 同 GPU 已有 active：直接复用，不重复等待/释放图像
    seen["wait"].clear(); seen["release"].clear(); imagehub._asr_active_inc([0])
    with imagehub._asr_resource_session(gpus=[0]):
        assert imagehub._asr_active == 2
    imagehub._asr_active_dec([0])
    assert seen["wait"] == [] and seen["release"] == []
    # legacy（gpus=None）保持全局口径（无 active 时等待/释放整机图像）
    seen["wait"].clear(); seen["release"].clear()
    with imagehub._asr_resource_session():
        assert imagehub._asr_active == 1
    assert seen["wait"] == [[]]
    assert seen["release"] == [None]


def test_image_busy_on_gpus_only_conflicts_target_gpus(monkeypatch):
    # 持有 comfy 锁模拟图像忙
    assert imagehub._comfy_lock.acquire(blocking=False)
    try:
        monkeypatch.setattr(imagehub, "_image_busy_target_gpus",
                            lambda: [1])
        assert imagehub._image_busy(gpus=[0]) is False
        assert imagehub._image_busy(gpus=[0, 1]) is True
        monkeypatch.setattr(imagehub, "_image_busy_target_gpus",
                            lambda: None)
        assert imagehub._image_busy(gpus=[0]) is True
    finally:
        imagehub._comfy_lock.release()


# ---------------------------------------------------------------------------
# TTS 组让路按目标 GPU 等待/卸载 ASR 冲突组
# ---------------------------------------------------------------------------

def test_tts_group_begin_waits_asr_only_on_target_gpus(monkeypatch):
    _configure(monkeypatch)
    entry = {"id": "lid-tts", "epoch": 1, "accepting": True,
             "stopping": False, "worker_specs": [{"port": 5570, "gpu": 0}]}
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lid-tts"] = entry
    waits = []
    monkeypatch.setattr(imagehub, "_wait_asr_idle",
                        lambda timeout, gpus=None:
                        waits.append((timeout, gpus)) or False)
    ok = imagehub._tts_group_begin_request(1, entry)
    assert ok is False
    assert waits and waits[0][1] == [0]
    assert "等待 ASR" in (imagehub._tts.get("error") or "")


def test_tts_start_specs_unloads_asr_conflict_gpus_only(monkeypatch):
    _configure(monkeypatch)
    a = {"port": 5571, "gpu": 1}
    calls = []
    monkeypatch.setattr(imagehub, "_asr_gateway_unload",
                        lambda *args, **kw: calls.append((args, kw)))
    monkeypatch.setattr(imagehub, "_tts_json", lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "_tts_worker",
                        lambda port: imagehub._tts["workers"].setdefault(
                            port, {"port": port, "state": "stopped",
                                   "error": None, "proc": None}))
    monkeypatch.setattr(imagehub.os.path, "exists", lambda p: False)
    workers = {5571: {"port": 5571, "state": "stopped", "error": None,
                      "proc": None}}
    old_workers = copy.deepcopy(imagehub._tts.get("workers"))
    imagehub._tts["workers"] = workers
    try:
        ok = imagehub._tts_start(timeout=2, specs=[a])
    finally:
        imagehub._tts["workers"] = old_workers
    assert ok is False
    assert calls and calls[0][1].get("gpus") == [1]


# ---------------------------------------------------------------------------
# 审查 fix round 1：I2/I3/I4/I8/image busy/legacy group users
# ---------------------------------------------------------------------------

def test_image_release_fail_closed_when_gateway_unknown_or_still_loaded(
        monkeypatch):
    _configure(monkeypatch)
    _entry(monkeypatch, gpus=(0,), workers=1, users=0, lid="lease-ev")
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    # 状态不可达：不得把 None 当成功，超时后 504
    monkeypatch.setattr(imagehub, "_asr_gateway_loaded_on_gpus",
                        lambda gpus: None)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._asr_release_for_image_gpus(0.05, [0])
    assert ei.value.status_code == 504
    # 卸载返回成功但目标卡仍 loaded：等待超时后 504，不返回成功
    monkeypatch.setattr(imagehub, "_asr_gateway_loaded_on_gpus",
                        lambda gpus: [("qwen3-asr-1.7b", 5750, [0])])
    monkeypatch.setattr(imagehub, "_asr_gateway_unload",
                        lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_asr_groups_mark_unloaded",
                        lambda *a, **k: 0)
    monkeypatch.setattr(imagehub, "_asr_rearm_releasing_groups", lambda: 0)
    with pytest.raises(imagehub.HTTPException) as ei2:
        imagehub._asr_release_for_image_gpus(0.05, [0])
    assert ei2.value.status_code == 504


def test_gateway_worker_entries_selective_malformed_and_api_key(monkeypatch):
    import json as _json
    seen = []

    class _Op:
        def __init__(self, payload):
            self.payload = payload

        def open(self, rq, timeout=None):
            seen.append((rq, {k.lower(): v for k, v in rq.header_items()}))
            return _Resp(self.payload)

    monkeypatch.setattr(imagehub, "ASR_GATEWAY_KEY", "asr-key")
    # 不相关 GPU 畸形行不毒化目标 GPU；API Key 已带
    payload = {"ok": True, "models": {"qwen3-asr-1.7b": {"workers": [
        {"port": 5750, "gpus": [0], "alive": False, "loaded": False},
        {"port": 5751, "gpus": [1], "alive": "bad", "loaded": "bad"},
    ]}}}
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", _Op(payload))
    assert imagehub._asr_gateway_loaded_on_gpus([0]) == []
    assert imagehub._asr_gateway_off_target_busy([0]) is None
    assert seen and seen[0][1].get("x-api-key") == "asr-key"
    # 目标 GPU 行字段非法 -> 无法确认空闲（None fail-closed）
    payload2 = {"ok": True, "models": {"qwen3-asr-1.7b": {"workers": [
        {"port": 5750, "gpus": [0], "alive": "bad", "loaded": False},
    ]}}}
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", _Op(payload2))
    assert imagehub._asr_gateway_loaded_on_gpus([0]) is None
    # gpus 无法归因 / ok!=true -> None
    payload3 = {"ok": True, "models": {"qwen3-asr-1.7b": {"workers": [
        {"port": 5750, "gpus": "bad", "alive": False},
    ]}}}
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", _Op(payload3))
    assert imagehub._asr_gateway_loaded_on_gpus([0]) is None
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", _Op({"ok": False}))
    assert imagehub._asr_gateway_loaded_on_gpus([0]) is None


def test_unload_gpus_legacy_cross_gpu_fail_closed_and_clean_fallback(
        monkeypatch):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 1, "1": 1},
               workers=1)
    gw = _FakeGw()
    monkeypatch.setattr(imagehub.urllib.request, "urlopen", gw.open)
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", gw)
    # legacy 整池占 GPU0/GPU1，目标 GPU0：非目标卡仍 loaded -> fail-closed，
    # 不得全局 /api/unload 误停 GPU1
    assert imagehub._asr_gateway_unload(gpus=[0]) is False
    assert gw.unloads == []
    assert gw.loaded[1] is True
    # 冲突组卸载失败时不得回落全局卸载
    _entry(monkeypatch, gpus=(0,), workers=1, users=0, lid="lease-fail")
    monkeypatch.setattr(imagehub, "_asr_gateway_unload_group",
                        lambda entry, timeout=120: False)
    gw.unloads.clear()
    assert imagehub._asr_gateway_unload(gpus=[0]) is False
    assert gw.unloads == []
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS.clear()
    monkeypatch.undo()
    # 重新挂 opener（undo 恢复了原值，重新补）
    gw2 = _FakeGw()
    gw2.loaded = {0: True, 1: False}
    monkeypatch.setattr(imagehub.urllib.request, "urlopen", gw2.open)
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", gw2)
    # 确认非目标 GPU 无 loaded/alive worker 才允许旧全局 fallback
    assert imagehub._asr_gateway_unload(gpus=[0]) is True
    assert len(gw2.unloads) == 1
    headers, body = gw2.unloads[0]
    assert not body.get("group_id") and body == {}


def test_tts_start_refuses_when_asr_unload_fails_and_arbiter_recheck(
        monkeypatch):
    _configure(monkeypatch)
    _entry(monkeypatch, gpus=(1,), workers=1, users=0, lid="lease-tts-ev")
    # _tts_start: 存在 ASR 占用证据且卸载返回 False 不启动 worker
    calls = []
    monkeypatch.setattr(imagehub, "_asr_gateway_unload",
                        lambda *a, **kw: False)
    monkeypatch.setattr(imagehub, "_tts_json", lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "_tts_worker",
                        lambda port: imagehub._tts["workers"].setdefault(
                            port, {"port": port, "state": "stopped",
                                   "error": None, "proc": None}))
    old_workers = copy.deepcopy(imagehub._tts.get("workers"))
    imagehub._tts["workers"] = {5571: {"port": 5571, "state": "stopped",
                                       "error": None, "proc": None}}
    try:
        ok = imagehub._tts_start(timeout=2, specs=[{"port": 5571, "gpu": 1}])
    finally:
        imagehub._tts["workers"] = old_workers
    assert ok is False
    assert "ASR" in (imagehub._tts.get("error") or "")
    # _tts_group_begin_request: wait 后 arbiter 阶段 ASR 新进入 -> 重试，不启动
    entry = {"id": "lid-recheck", "epoch": 1, "accepting": True,
             "stopping": False, "pending": 1, "waiting_since": {},
             "worker_specs": [{"port": 5570, "gpu": 0}]}
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lid-recheck"] = entry
    monkeypatch.setattr(imagehub, "_wait_asr_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_wait_image_idle",
                        lambda timeout, gpus=None: True)
    attempts = {"n": 0}

    def fake_arb(timeout):
        attempts["n"] += 1
        if attempts["n"] == 1:
            imagehub._asr_active_inc([0])   # wait 后新 ASR 请求进入
            return True
        return False

    monkeypatch.setattr(imagehub, "_arbiter_acquire", fake_arb)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    called = []
    monkeypatch.setattr(imagehub, "_tts_all_ready",
                        lambda specs=None: called.append("ready") or True)
    try:
        ok = imagehub._tts_group_begin_request(1, entry)
    finally:
        imagehub._asr_active_dec([0])
    assert ok is False
    assert called == []
    assert attempts["n"] == 2
    assert "TTS 切换" in (imagehub._tts.get("error") or "")


def test_tts_release_for_image_checks_asr_unload_result(monkeypatch):
    _configure(monkeypatch)
    _entry(monkeypatch, gpus=(0,), workers=1, users=0, lid="lease-img-ev")
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    monkeypatch.setattr(imagehub, "_asr_release_target_gpus", lambda: [0])
    monkeypatch.setattr(imagehub, "_wait_asr_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_asr_gateway_unload",
                        lambda *a, **kw: False)
    drained = []
    monkeypatch.setattr(imagehub, "_gateway_drain",
                        lambda *a, **k: drained.append("drain"))
    with pytest.raises(RuntimeError) as ei:
        imagehub._tts_release_for_image(timeout=0.05)
    assert "ASR 卸载失败" in str(ei.value)
    assert drained == []


def test_tts_group_begin_scopes_image_wait_stop_by_group_gpu(monkeypatch):
    _configure(monkeypatch)
    entry = {"id": "lid-img", "epoch": 1, "accepting": True,
             "stopping": False, "pending": 1, "waiting_since": {},
             "worker_specs": [{"port": 5570, "gpu": 0}]}
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lid-img"] = entry
    rec = {"wait_img": [], "busy": [], "release": []}
    monkeypatch.setattr(imagehub, "_wait_asr_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_wait_image_idle",
                        lambda timeout, gpus=None:
                        rec["wait_img"].append(gpus) or True)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    monkeypatch.setattr(imagehub, "_asr_active_on_gpus", lambda gpus: 0)
    monkeypatch.setattr(imagehub, "_asr_groups_users_on_gpus",
                        lambda gpus: 0)
    monkeypatch.setattr(imagehub, "_tts_all_ready", lambda specs=None: False)
    monkeypatch.setattr(imagehub, "_image_busy",
                        lambda gpus=None: rec["busy"].append(gpus) or False)
    monkeypatch.setattr(imagehub, "_image_release_for_asr",
                        lambda gpus=None: rec["release"].append(gpus))
    monkeypatch.setattr(imagehub, "_tts_start",
                        lambda timeout=300, specs=None: True)
    with imagehub._TTS_LEASE_CV:
        entry["pending"] = 1
    ok = imagehub._tts_group_begin_request(1, entry)
    assert ok is True
    assert rec["wait_img"] == [[0]]
    assert rec["busy"] == [[0]]
    assert rec["release"] == [[0]]
    # cleanup active
    imagehub._tts["active"] = 0


def test_release_gpu_body_limit_and_threadpool_dispatch(monkeypatch):
    import asyncio
    from starlette.requests import Request as SRequest

    def _req(body: bytes, content_length=None):
        headers = [("content-type", b"application/json")]
        if content_length is not None:
            headers.append((b"content-length", str(content_length).encode()))
        sent = {"done": False}

        async def recv():
            if not sent["done"]:
                sent["done"] = True
                return {"type": "http.request", "body": body,
                        "more_body": False}
            return {"type": "http.disconnect"}

        return SRequest({
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": "/api/image/release", "raw_path": b"/api/image/release",
            "query_string": b"", "headers": headers,
            "client": ("127.0.0.1", 123), "server": ("127.0.0.1", 5569),
        }, recv)

    # >4KiB content-length / 实际 body 超限均 413
    with pytest.raises(imagehub.HTTPException) as ei:
        asyncio.run(imagehub._release_gpus_from_request(
            _req(b'{"gpus":[0]}', content_length=5000)))
    assert ei.value.status_code == 413
    big = b'{"gpus":[0]}' + b' ' * 5000
    with pytest.raises(imagehub.HTTPException) as ei2:
        asyncio.run(imagehub._release_gpus_from_request(_req(big)))
    assert ei2.value.status_code == 413
    # 小 body 正常解析
    assert asyncio.run(imagehub._release_gpus_from_request(
        _req(b'{"gpus":[0]}'))) == [0]
    # 路由经 run_in_threadpool 调用 _image_release_core（不阻塞事件循环）
    monkeypatch.setattr(imagehub, "_require_admin", lambda r: None)
    monkeypatch.setattr(imagehub, "_require_local", lambda r: None)
    dispatched = {}

    async def fake_threadpool(func, *args, **kwargs):
        dispatched["func"] = func
        dispatched["kwargs"] = kwargs
        return {"ok": True}

    monkeypatch.setattr(imagehub, "run_in_threadpool", fake_threadpool)
    out = asyncio.run(imagehub.api_image_release(
        _req(b'{"gpus":[0]}')))
    assert out == {"ok": True}
    assert dispatched["func"] is imagehub._image_release_core
    assert dispatched["kwargs"] == {"gpus": [0]}


def test_image_busy_unmapped_sources_fail_closed(monkeypatch):
    _configure(monkeypatch)
    # image_pending 无 GPU 归属 -> 保守全部冲突
    with imagehub._cond:
        old_pending = imagehub._state.get("image_pending", 0)
        imagehub._state["image_pending"] = 1
    try:
        assert imagehub._image_busy_target_gpus() is None
        assert imagehub._image_busy(gpus=[0]) is True
    finally:
        with imagehub._cond:
            imagehub._state["image_pending"] = old_pending
    # _jobs running 映射模型 GPU；未知模型 -> None
    imagehub._SERVICE_GPUS["qwen"] = [0, 1]
    with imagehub._lock:
        imagehub._jobs["j-busy"] = {"status": "running",
                                    "models": ["qwen"]}
    try:
        assert imagehub._image_busy_target_gpus() == [0, 1]
        with imagehub._lock:
            imagehub._jobs["j-busy"]["models"] = ["unknown-model"]
        assert imagehub._image_busy_target_gpus() is None
    finally:
        with imagehub._lock:
            imagehub._jobs.pop("j-busy", None)
    # _dq 忙映射 ComfyUI 可见卡；无可见卡 -> None
    with imagehub._dq["lock"]:
        old_dq_running = imagehub._dq.get("running")
        imagehub._dq["running"] = True
    try:
        monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0])
        assert imagehub._image_busy_target_gpus() == [0]
        monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [])
        assert imagehub._image_busy_target_gpus() is None
    finally:
        with imagehub._dq["lock"]:
            imagehub._dq["running"] = old_dq_running


def test_wait_asr_idle_legacy_waits_group_users(monkeypatch):
    _configure(monkeypatch)
    _entry(monkeypatch, gpus=(0,), workers=1, users=1, lid="lease-adopt-win")
    assert imagehub._wait_asr_idle(0.05) is False
    assert imagehub._wait_asr_idle(0.05, gpus=[1]) is True
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS["lease-adopt-win"]["users"] = 0
    assert imagehub._wait_asr_idle(0.05) is True


# ---------------------------------------------------------------------------
# 审查 fix round 2：I11 网关不可达时需正向进程探针，显式负面/未知 fail-closed
# ---------------------------------------------------------------------------

def test_gateway_unreachable_requires_positive_process_probe(monkeypatch):
    _configure(monkeypatch)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    # 网关不可达（loaded_on_gpus None），无账本/在途
    monkeypatch.setattr(imagehub, "_asr_gateway_loaded_on_gpus",
                        lambda gpus: None)
    # 1) 探针发现目标 GPU 有 ASR worker 进程 -> fail-closed
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(4242, 0)])
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: (["python", "-m",
                      "asr_multi.workers.qwen3_asr_worker"]
                     if int(pid) == 4242 else ["python", "other.py"]))
    assert imagehub._asr_gateway_unload(gpus=[0]) is False
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._asr_release_for_image_gpus(0.05, [0])
    assert ei.value.status_code == 504
    # 2) 探针失败/None -> gpus 作用域 fail-closed
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: None)
    assert imagehub._asr_gateway_unload(gpus=[0]) is False
    with pytest.raises(imagehub.HTTPException):
        imagehub._asr_release_for_image_gpus(0.05, [0])
    # 3) 正向确认目标 GPU 无 ASR 进程 -> 继续（不要求 nvidia-smi）
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    monkeypatch.setattr(imagehub, "_scan_asr_worker_processes",
                        lambda target_gpus=None: True)
    assert imagehub._asr_gateway_unload(gpus=[0]) is True
    imagehub._asr_release_for_image_gpus(0.05, [0])


def test_gateway_reachable_explicit_negative_never_fail_open(monkeypatch):
    _configure(monkeypatch)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    # 网关可达且报告目标卡 loaded：卸载返回 False（409/失败）不得被无账本放行
    monkeypatch.setattr(
        imagehub, "_asr_gateway_loaded_on_gpus",
        lambda gpus: [("qwen3-asr-1.7b", 5750, [0])])
    monkeypatch.setattr(imagehub, "_asr_gateway_unload",
                        lambda *a, **k: False)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._asr_release_for_image_gpus(0.05, [0])
    assert ei.value.status_code == 504
    # 可达但 /api/models 成功显示 loaded，/api/unload 返回 HTTP 409 -> False
    import urllib.error as _ue

    class _R:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            return json.dumps({"ok": True, "models": {
                MODEL: {"running": 1, "loaded": 1, "workers": []}}}).encode()

    def fake_open(rq, timeout=None):
        url = getattr(rq, "full_url", rq)
        if str(url).endswith("/api/models"):
            return _R()
        raise _ue.HTTPError(str(url), 409, "busy", {}, None)

    monkeypatch.setattr(imagehub.urllib.request, "urlopen", fake_open)
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", type(
        "_FakeOpener", (), {"open": staticmethod(fake_open)})())
    imagehub._ASR_GROUPS.clear()
    imagehub._asr_active = 0
    imagehub._asr_gpu_active = {}
    imagehub._asr_active_unknown = 0
    # 即使 _tts_gpu_compute_apps 返回空也不得放行可达 409
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    assert imagehub._asr_gateway_unload() is False


def test_asr_occupancy_evidence_deny_by_default_includes_malformed(monkeypatch):
    _configure(monkeypatch)
    imagehub._asr_active = 0
    imagehub._asr_active_unknown = 0
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS.clear()
    assert imagehub._asr_has_occupancy_evidence() is False
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS["bad"] = "malformed"
    assert imagehub._asr_has_occupancy_evidence() is True
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS.clear()
    # 状态读取异常 -> deny-by-default True
    class _BadCond:
        def __enter__(self):
            raise RuntimeError("boom")

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(imagehub, "_cond", _BadCond())
    assert imagehub._asr_has_occupancy_evidence() is True


def test_tts_group_begin_fails_when_image_release_raises(monkeypatch):
    _configure(monkeypatch)
    entry = {"id": "lid-imgfail", "epoch": 1, "accepting": True,
             "stopping": False, "pending": 1, "waiting_since": {},
             "worker_specs": [{"port": 5570, "gpu": 0}]}
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lid-imgfail"] = entry
    monkeypatch.setattr(imagehub, "_wait_asr_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_wait_image_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    monkeypatch.setattr(imagehub, "_asr_active_on_gpus", lambda gpus: 0)
    monkeypatch.setattr(imagehub, "_asr_groups_users_on_gpus",
                        lambda gpus: 0)
    monkeypatch.setattr(imagehub, "_tts_all_ready", lambda specs=None: False)
    monkeypatch.setattr(imagehub, "_image_busy", lambda gpus=None: False)
    monkeypatch.setattr(
        imagehub, "_image_release_for_asr",
        lambda gpus=None: (_ for _ in ()).throw(RuntimeError("img busy")))
    started = []
    monkeypatch.setattr(imagehub, "_tts_start",
                        lambda *a, **k: started.append(1) or True)
    assert imagehub._tts_group_begin_request(1, entry) is False
    assert started == []
    assert "释放图像" in (imagehub._tts.get("error") or "")


# ---------------------------------------------------------------------------
# 安全收尾：legacy fail-closed 门控、进程探针严格性、models 严格解析
# ---------------------------------------------------------------------------

def test_legacy_release_fail_closed_on_gateway_error_or_malformed(monkeypatch):
    _configure(monkeypatch)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    monkeypatch.setattr(imagehub, "_wait_asr_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_asr_positive_no_process_probe",
                        lambda target, allow_proc_fallback=False: False)
    from starlette.requests import Request as _Req

    class _Op:
        def __init__(self, payload=None, exc=None):
            self.payload = payload
            self.exc = exc

        def open(self, rq, timeout=None):
            if self.exc is not None:
                raise self.exc
            return _Resp(self.payload)

    # 网关异常失败关闭（无证据但探针 False -> 504）
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", _Op(exc=OSError("down")))
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._asr_release_for_image(timeout=0.05)
    assert ei.value.status_code == 504
    # 畸形行（非 dict / running 非法）同样进入门控 -> 504
    for bad in ({"ok": True, "models": {MODEL: "bad"}},
                {"ok": True, "models": {MODEL: {"running": True,
                                                "loaded": 0}}},
                {"ok": True, "models": {MODEL: {"running": 0}}},
                {"ok": True, "models": []},
                {"ok": True, "models": {}},
                {"ok": False, "models": {}}):
        monkeypatch.setattr(imagehub, "_AGENT_OPENER", _Op(payload=bad))
        with pytest.raises(imagehub.HTTPException) as ei2:
            imagehub._asr_release_for_image(timeout=0.05)
        assert ei2.value.status_code == 504
    # 网关异常但无证据+探针正向确认无 ASR 进程 -> 继续
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", _Op(exc=OSError("down")))
    monkeypatch.setattr(imagehub, "_asr_positive_no_process_probe",
                        lambda target, allow_proc_fallback=False: True)
    monkeypatch.setattr(imagehub, "_asr_groups_mark_unloaded", lambda *a, **k: 0)
    monkeypatch.setattr(imagehub, "_asr_rearm_releasing_groups", lambda: 0)
    imagehub._asr_release_for_image(timeout=0.05)


def test_legacy_release_unload_poll_malformed_not_cleared_and_mark_errors(
        monkeypatch):
    _configure(monkeypatch)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    monkeypatch.setattr(imagehub, "_wait_asr_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub.time, "sleep", lambda _s: None)
    state = {"phase": 0}

    class _Op:
        def open(self, rq, timeout=None):
            url = rq.full_url if hasattr(rq, "full_url") else str(rq)
            if url.endswith("/api/models"):
                state["phase"] += 1
                if state["phase"] == 1:
                    return _Resp({"ok": True, "models": {
                        MODEL: {"running": 1, "loaded": 1}}})
                return _Resp({"ok": True, "models": {MODEL: "bad"}})
            raise AssertionError(url)

    monkeypatch.setattr(imagehub, "_AGENT_OPENER", _Op())
    monkeypatch.setattr(imagehub, "_asr_gateway_unload", lambda *a, **k: True)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._asr_release_for_image(timeout=0.05)
    assert ei.value.status_code == 504
    # 组标记异常不得静默吞掉返回成功
    state["phase"] = 10
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", type(
        "_Op2", (), {"open": staticmethod(
            lambda rq, timeout=None: _Resp({"ok": True, "models": {
                MODEL: {"running": 0, "loaded": 0}}}))})())
    monkeypatch.setattr(
        imagehub, "_asr_groups_mark_unloaded",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("mark boom")))
    with pytest.raises(imagehub.HTTPException) as ei2:
        imagehub._asr_release_for_image(timeout=1)
    assert ei2.value.status_code == 503


def test_gateway_unload_legacy_malformed_models_fail_closed(monkeypatch):
    _configure(monkeypatch)
    monkeypatch.setattr(imagehub, "_asr_positive_no_process_probe",
                        lambda target, allow_proc_fallback=False: False)

    class _Op:
        def __init__(self, payload):
            self.payload = payload

        def open(self, rq, timeout=None):
            return _Resp(self.payload)

    for bad in ({"ok": True, "models": {"qwen3-asr-1.7b": "notdict"}},
                {"ok": True, "models": {"qwen3-asr-1.7b": {
                    "running": "1", "loaded": 0}}},
                {"ok": True, "models": {"qwen3-asr-1.7b": {
                    "running": 0, "loaded": None}}}):
        monkeypatch.setattr(imagehub, "_AGENT_OPENER", _Op(bad))
        assert imagehub._asr_gateway_unload() is False


def test_probe_strict_permission_empty_argv_and_scan(monkeypatch):
    _configure(monkeypatch)
    # _asr_proc_is_worker: 已退出 False；权限/OSError/空 argv -> None
    monkeypatch.setattr(imagehub, "_read_proc_argv",
                        lambda pid: (_ for _ in ()).throw(
                            FileNotFoundError("gone")))
    assert imagehub._asr_proc_is_worker(123) is False
    monkeypatch.setattr(imagehub, "_read_proc_argv",
                        lambda pid: (_ for _ in ()).throw(
                            PermissionError("denied")))
    assert imagehub._asr_proc_is_worker(123) is None
    monkeypatch.setattr(imagehub, "_read_proc_argv", lambda pid: [])
    assert imagehub._asr_proc_is_worker(123) is None
    # _scan 最终口径：仅内核线程/僵尸或明确不同 uid 可跳过；同 uid live
    # 进程不可读/空 argv 仍 fail-closed None；ASR 身份但 GPU 未知 False
    monkeypatch.setattr(imagehub.os, "listdir", lambda p: ["123"])
    monkeypatch.setattr(imagehub, "_read_proc_argv",
                        lambda pid: (_ for _ in ()).throw(
                            PermissionError("denied")))
    monkeypatch.setattr(imagehub, "_proc_owner_status", lambda pid: True)
    assert imagehub._scan_asr_worker_processes(None) is None
    monkeypatch.setattr(imagehub, "_proc_owner_status", lambda pid: False)
    assert imagehub._scan_asr_worker_processes(None) is True
    monkeypatch.setattr(imagehub, "_proc_owner_status", lambda pid: "gone")
    assert imagehub._scan_asr_worker_processes(None) is True
    monkeypatch.setattr(imagehub, "_proc_owner_status", lambda pid: True)
    monkeypatch.setattr(imagehub, "_read_proc_argv", lambda pid: [])
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie",
                        lambda pid: False)
    assert imagehub._scan_asr_worker_processes(None) is None
    monkeypatch.setattr(imagehub, "_proc_owner_status", lambda pid: False)
    assert imagehub._scan_asr_worker_processes(None) is True
    monkeypatch.setattr(imagehub, "_proc_owner_status", lambda pid: True)
    monkeypatch.setattr(imagehub, "_read_proc_argv",
                        lambda pid: ["python", "-m", "asr_multi.workers.x"])
    monkeypatch.setattr(imagehub, "_asr_proc_gpu_indices", lambda pid: None)
    assert imagehub._scan_asr_worker_processes(None) is False
    monkeypatch.setattr(imagehub, "_asr_proc_gpu_indices",
                        lambda pid: {1})
    assert imagehub._scan_asr_worker_processes([0]) is True
    assert imagehub._scan_asr_worker_processes([1]) is False
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie",
                        lambda pid: True)
    monkeypatch.setattr(imagehub, "_read_proc_argv", lambda pid: [])
    assert imagehub._scan_asr_worker_processes(None) is True
    # _asr_positive_no_process_probe 严格要求 scan 结果 is True
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    monkeypatch.setattr(imagehub, "_scan_asr_worker_processes",
                        lambda target_gpus=None: None)
    assert imagehub._asr_positive_no_process_probe(
        [0], allow_proc_fallback=False) is False
    monkeypatch.setattr(imagehub, "_scan_asr_worker_processes",
                        lambda target_gpus=None: True)
    assert imagehub._asr_positive_no_process_probe(
        [0], allow_proc_fallback=False) is True


# ---------------------------------------------------------------------------
# Task11 FI7：ASR 让路停止/核验 legacy 本地 BFF qwen worker（无 _TTS_GROUPS）
# ---------------------------------------------------------------------------

def test_fi7_tts_stop_local_workers_for_gpus_only_target_and_fail_closed(
        monkeypatch):
    old_workers = list(imagehub.TTS_WORKERS)
    old_tts = copy.deepcopy(imagehub._tts)
    try:
        imagehub.TTS_WORKERS[:] = [{"port": 5570, "gpu": 0},
                                   {"port": 5571, "gpu": 1}]
        imagehub._tts["workers"] = {
            5570: {"state": "ready", "proc": None, "pid": None,
                   "adopted": []},
            5571: {"state": "ready", "proc": None, "pid": None,
                   "adopted": []},
        }
        stopped = []
        monkeypatch.setattr(imagehub, "_tts_json",
                            lambda path, timeout=5, port=None:
                            {"active": 0, "pending": 0})
        monkeypatch.setattr(imagehub, "_tts_stop",
                            lambda *a, **k: stopped.append(k.get("specs")))
        monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                            lambda specs=None: True)
        monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
        assert imagehub._tts_stop_local_workers_for_gpus([0]) is True
        assert stopped and all(
            [int(w["gpu"]) for w in specs] == [0] for specs in stopped)
        # GPU 探针不可用 / 发现 TTS 进程 / argv 不可读 -> fail-closed
        monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: None)
        assert imagehub._tts_stop_local_workers_for_gpus([0]) is False
        monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                            lambda: [(700, 0)])
        monkeypatch.setattr(imagehub, "_read_proc_argv",
                            lambda pid: ["python", "-m", "tts_service.app"])
        assert imagehub._tts_stop_local_workers_for_gpus([0]) is False
        monkeypatch.setattr(imagehub, "_read_proc_argv", lambda pid: [])
        assert imagehub._tts_stop_local_workers_for_gpus([0]) is False
        # 仅其他 GPU 有 TTS 进程：不影响目标 GPU0
        monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                            lambda: [(700, 1)])
        monkeypatch.setattr(imagehub, "_read_proc_argv",
                            lambda pid: ["python", "-m", "tts_service.app"])
        assert imagehub._tts_stop_local_workers_for_gpus([0]) is True
        # 本地 worker 停止未确认 -> False
        monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
        monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                            lambda specs=None: False)
        assert imagehub._tts_stop_local_workers_for_gpus([0]) is False
    finally:
        imagehub.TTS_WORKERS[:] = old_workers
        imagehub._tts.clear()
        imagehub._tts.update(old_tts)


def test_fi7_asr_session_stops_legacy_tts_before_asr_and_fails_closed(
        monkeypatch):
    _configure(monkeypatch)
    calls = []
    monkeypatch.setattr(imagehub, "_wait_image_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_image_busy", lambda gpus=None: False)
    monkeypatch.setattr(imagehub, "_image_release_for_asr",
                        lambda gpus=None: calls.append(("img", gpus)))
    monkeypatch.setattr(imagehub, "_tts_stop_local_workers_for_gpus",
                        lambda gpus: calls.append(("tts", gpus)) or True)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    with imagehub._asr_resource_session(gpus=[0]):
        pass
    assert calls == [("img", [0]), ("tts", [0])]
    # TTS 未确认释放 -> ASR 不得启动（503）
    monkeypatch.setattr(imagehub, "_tts_stop_local_workers_for_gpus",
                        lambda gpus: False)
    with pytest.raises(imagehub.HTTPException) as ei:
        with imagehub._asr_resource_session(gpus=[1]):
            pass
    assert ei.value.status_code == 503


# ---------------------------------------------------------------------------
# 自动安全审查：legacy 释放组标记在 arbiter 内且复核 _asr_active==0
# ---------------------------------------------------------------------------

def test_sec_legacy_release_marks_under_arbiter_and_rechecks_active(
        monkeypatch):
    _configure(monkeypatch)
    events = []
    monkeypatch.setattr(imagehub, "_wait_asr_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_arbiter_acquire",
                        lambda t: events.append("acquire") or True)
    monkeypatch.setattr(imagehub, "_arbiter_release",
                        lambda: events.append("release"))

    class _R:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            return json.dumps({"ok": True, "models": {MODEL: {
                "running": 0, "loaded": 0, "workers": []}}}).encode()

    monkeypatch.setattr(imagehub, "_AGENT_OPENER", type(
        "_Op", (), {"open": staticmethod(lambda rq, timeout=None: _R())})())
    monkeypatch.setattr(
        imagehub, "_asr_groups_mark_unloaded",
        lambda *a, **k: events.append(
            ("mark", "acquire" in events and events[-1] == "acquire",
             imagehub._asr_active)))
    monkeypatch.setattr(imagehub, "_asr_rearm_releasing_groups", lambda: 0)
    imagehub._asr_release_for_image(timeout=1)
    assert ("mark", True, 0) in events
    # arbiter 内复核 active>0：不得标记组释放（超时 504，mark 未调用）
    events.clear()
    imagehub._asr_active = 1
    monkeypatch.setattr(imagehub, "_wait_asr_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_arbiter_acquire",
                        lambda t: events.append("acquire") or True)
    monkeypatch.setattr(imagehub, "_arbiter_release",
                        lambda: events.append("release"))
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._asr_release_for_image(timeout=0.05)
    assert ei.value.status_code == 504
    assert not any(isinstance(e, tuple) and e[0] == "mark" for e in events)


def test_asr_release_for_image_gpus_mark_failure_fail_closed(monkeypatch):
    """网关报告目标卡无 loaded 时，组标记异常也必须 503 fail-closed。"""
    monkeypatch.setattr(imagehub, "_asr_ledger_groups_for_gpus",
                        lambda gpus: [])
    monkeypatch.setattr(imagehub, "_asr_active_on_gpus", lambda gpus: 0)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    monkeypatch.setattr(imagehub, "_asr_gateway_loaded_on_gpus",
                        lambda gpus: [])
    monkeypatch.setattr(
        imagehub, "_asr_groups_mark_unloaded",
        lambda **kw: (_ for _ in ()).throw(RuntimeError("bad ledger")))
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._asr_release_for_image_gpus(1.0, [0])
    assert ei.value.status_code == 503
    assert "释放标记失败" in str(ei.value.detail)


def test_asr_release_for_image_gpus_post_unload_mark_failure_fail_closed(
        monkeypatch):
    """卸载完成并确认 loaded 清零后，组标记异常同样必须 503 fail-closed。"""
    monkeypatch.setattr(imagehub, "_asr_ledger_groups_for_gpus",
                        lambda gpus: [])
    monkeypatch.setattr(imagehub, "_asr_active_on_gpus", lambda gpus: 0)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    loaded_seq = [[{"gpu": 0}], []]
    monkeypatch.setattr(imagehub, "_asr_gateway_loaded_on_gpus",
                        lambda gpus: loaded_seq.pop(0) if loaded_seq else [])
    monkeypatch.setattr(imagehub, "_asr_gateway_unload",
                        lambda gpus=None: True)
    monkeypatch.setattr(
        imagehub, "_asr_groups_mark_unloaded",
        lambda **kw: (_ for _ in ()).throw(RuntimeError("bad ledger")))
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._asr_release_for_image_gpus(1.0, [0])
    assert ei.value.status_code == 503
    assert "释放标记失败" in str(ei.value.detail)


def test_asr_gateway_unload_mark_failure_returns_false(monkeypatch):
    """gpus 路径 mark/rearm 失败必须返回 False，不得放行调用方。"""
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS["lease-dummy"] = {
            "id": "lease-dummy", "epoch": 1, "users": 0,
            "group_id": "g", "gpus": [0], "domain": "ASR",
            "models": {}, "used_profiles": {}, "orphan_only": False}
    try:
        monkeypatch.setattr(imagehub, "_asr_ledger_groups_for_gpus",
                            lambda gpus: [])
        monkeypatch.setattr(imagehub, "_asr_gateway_loaded_on_gpus",
                            lambda gpus: [])
        monkeypatch.setattr(
            imagehub, "_asr_groups_mark_unloaded",
            lambda **kw: (_ for _ in ()).throw(RuntimeError("bad ledger")))
        assert imagehub._asr_gateway_unload(gpus=[0]) is False
        monkeypatch.setattr(imagehub, "_asr_groups_mark_unloaded",
                            lambda **kw: None)
        monkeypatch.setattr(
            imagehub, "_asr_rearm_releasing_groups",
            lambda: (_ for _ in ()).throw(RuntimeError("bad rearm")))
        assert imagehub._asr_gateway_unload(gpus=[0]) is False
    finally:
        with imagehub._ASR_GROUPS_LOCK:
            imagehub._ASR_GROUPS.pop("lease-dummy", None)
