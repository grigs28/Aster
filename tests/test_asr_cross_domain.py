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
    return placement.make_group_id("ASR", MODEL, list(gpus))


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

    monkeypatch.setattr(imagehub.urllib.request, "urlopen",
                        lambda *a, **k: _R())
    monkeypatch.setattr(imagehub.time, "sleep", lambda _s: None)
    imagehub._asr_release_for_image(timeout=3)
    assert len(calls) == 1
    assert calls[0] == ((), {})      # 无 gpus 参数：legacy 整模型语义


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
