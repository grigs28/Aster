"""0.40.21：IMG/VID/ASR/TTS 按 GPU 组统一空闲 15 秒退租。

覆盖：
- 整组引用归零后不立即释放，记录 idle_since；满 15 秒才整组 stopping/releasing；
- 15 秒内新请求/adopt 取消计时继续复用；
- 同租约多模型仅当所有模型计数归零才计时；
- 多个 GPU 组租约互不影响；多卡租约整组原子释放；
- TTS active/pending/model_active 未归零不计时；
- 释放启动复用既有各域安全释放重试入口（不绕过 fail-closed 核验）。
"""

import contextlib
import copy
import json
import os
import tempfile
import time

import pytest
from starlette.requests import Request

TMP = tempfile.mkdtemp(prefix="imagehub-idle-release-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import app as imagehub  # noqa: E402
import placement  # noqa: E402


def _gid(domain, gpus=(0,)):
    return placement.make_group_id(domain, list(gpus))


def _request(headers):
    items = [(k.lower().encode(), str(v).encode())
             for k, v in (headers or {}).items()]
    return Request({
        "type": "http", "asgi": {"version": "3.0"},
        "http_version": "1.1", "method": "POST", "scheme": "https",
        "path": "/v1/images/generations", "raw_path": b"/v1/images/generations",
        "query_string": b"", "headers": items,
        "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 5569),
        "session": {},
    }, lambda: None)


def _configure_img(monkeypatch, model="zimage", gpus=(0,)):
    row = {"enabled": True, "gpus": list(gpus), "workers": len(gpus),
           "cards": 1, "workers_map": {str(g): 1 for g in gpus}}
    img_models = dict(imagehub._settings.get("img_models") or {})
    img_models[model] = row
    monkeypatch.setitem(imagehub._settings, "img_models", img_models)
    local_domains = dict(imagehub._settings.get("local_domains") or {})
    local_domains["IMG"] = True
    local_domains["VID"] = True
    monkeypatch.setitem(imagehub._settings, "local_domains", local_domains)
    monkeypatch.setitem(imagehub._settings, "reserved_gpus", [])
    monkeypatch.setitem(imagehub._settings, "model_enabled", {})


def _configure_tts(monkeypatch, model="cosyvoice3", gpus=(0,)):
    row = {"enabled": True, "gpus": list(gpus), "workers": len(gpus),
           "cards": 1, "concurrency": 1,
           "workers_map": {str(g): 1 for g in gpus}}
    tts_models = dict(imagehub._settings.get("tts_models") or {})
    tts_models[model] = row
    monkeypatch.setitem(imagehub._settings, "tts_models", tts_models)
    local_domains = dict(imagehub._settings.get("local_domains") or {})
    local_domains["TTS"] = True
    monkeypatch.setitem(imagehub._settings, "local_domains", local_domains)
    monkeypatch.setitem(imagehub._settings, "reserved_gpus", [])


def _placement_headers(domain, model, gpus=(0,), placement_id="plc_hdr"):
    return {
        "X-Aster-Placement-Id": placement_id,
        "X-Aster-Request-Id": "req_" + placement_id,
        "X-Aster-Attempt-Id": "att_" + placement_id,
        "X-Aster-Model": model,
        "X-Aster-Group-Id": _gid(domain, gpus),
        "X-Aster-Gpus": json.dumps(list(gpus)),
        "X-Aster-Workers": str(len(gpus)),
        "X-Aster-Mem-Budget-Mb": "0",
    }


def _img_entry(lid, gpus=(0,), users=1, model="zimage", resident=True):
    gpus = list(gpus)
    gid = _gid("IMG", gpus)
    meta = {"placement_id": "plc_" + lid, "model": model,
            "group_id": gid, "gpus": gpus, "workers": len(gpus),
            "mem_budget_mb": 0}
    plan = {"svc": model, "pool": False, "gpus": gpus, "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        entry = imagehub._img_group_new_entry_locked(
            meta, "IMG", plan, lid, 1, time.time() + 1800, users=users,
            resident=resident)
        entry["model_users"] = {model: int(users)}
        if resident:
            entry.update(svc=model, bound_model=model, svc_gpus=list(gpus),
                         bound_plan=copy.deepcopy(plan))
        return entry


def _img_entry_multi(lid, models=("zimage", "h3"), gpus=(0,)):
    gpus = list(gpus)
    gid = _gid("IMG", gpus)
    meta = {"placement_id": "plc_" + lid, "model": models[0],
            "group_id": gid, "gpus": gpus, "workers": len(gpus),
            "mem_budget_mb": 0}
    plan = {"svc": models[0], "pool": False, "gpus": gpus, "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        entry = imagehub._img_group_new_entry_locked(
            meta, "IMG", plan, lid, 1, time.time() + 1800, users=len(models),
            resident=True)
        entry["models"] = {}
        entry["used_profiles"] = {}
        entry["model_users"] = {}
        for m in models:
            mm = dict(meta)
            mm["model"] = m
            p = imagehub._img_meta_profile(
                mm, {**plan, "svc": m}, "IMG")
            entry["models"][m] = p
            entry["used_profiles"][m] = copy.deepcopy(p)
            entry["model_users"][m] = 1
        return entry


def _asr_entry(lid, gpus=(0,), users=1):
    gpus = list(gpus)
    gid = _gid("ASR", gpus)
    meta = {"placement_id": "plc_" + lid, "model": "qwen3-asr-1.7b",
            "group_id": gid, "gpus": gpus, "workers": 1,
            "mem_budget_mb": 0}
    with imagehub._ASR_GROUPS_LOCK:
        return imagehub._asr_group_new_entry_locked(
            meta, lid, 1, time.time() + 1800, users=users)


def _tts_entry(lid, gpus=(0,), users=1, model="cosyvoice3"):
    gpus = list(gpus)
    gid = _gid("TTS", gpus)
    meta = {"placement_id": "plc_" + lid, "request_id": "req_" + lid,
            "attempt_id": "att_" + lid, "model": model,
            "group_id": gid, "gpus": gpus, "workers": 1,
            "mem_budget_mb": 0}
    with imagehub._TTS_LEASE_CV:
        entry = imagehub._tts_group_new_entry_locked(
            lid, 1, time.time() + 1800, meta, [], users=users)
        entry["models"][model] = {"workers": 1, "mem_budget_mb": 0,
                                  "worker_specs": []}
        entry["used_profiles"][model] = copy.deepcopy(entry["models"][model])
        return entry


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    old_role = imagehub.APP_ROLE
    old_settings = copy.deepcopy(imagehub._settings)
    old_img = copy.deepcopy(imagehub._IMG_GROUPS)
    old_asr = copy.deepcopy(imagehub._ASR_GROUPS)
    old_tts = copy.deepcopy(imagehub._TTS_GROUPS)
    old_state = copy.deepcopy(imagehub._state)
    old_tts_legacy = copy.deepcopy(imagehub._TTS_LEASE)
    img_ready, asr_ready, tts_ready = [], [], []
    monkeypatch.setattr(
        imagehub, "_img_group_start_release_retry",
        lambda entry=None: img_ready.append(copy.deepcopy(entry)))
    monkeypatch.setattr(
        imagehub, "_img_group_start_renewer",
        lambda entry=None: None)
    monkeypatch.setattr(
        imagehub, "_asr_group_start_release_retry",
        lambda entry=None: asr_ready.append(copy.deepcopy(entry)))
    monkeypatch.setattr(
        imagehub, "_asr_group_start_renewer",
        lambda entry=None: None)
    monkeypatch.setattr(
        imagehub, "_tts_group_start_release_retry",
        lambda entry=None: tts_ready.append(copy.deepcopy(entry)))
    monkeypatch.setattr(
        imagehub, "_tts_group_start_renewer_locked",
        lambda entry=None: None)
    imagehub.APP_ROLE = "node"
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS.clear()
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS.clear()
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS.clear()
    imagehub._settings["img_models"] = {}
    imagehub._settings["model_enabled"] = {}
    try:
        yield {"img": img_ready, "asr": asr_ready, "tts": tts_ready}
    finally:
        imagehub.APP_ROLE = old_role
        imagehub._settings.clear()
        imagehub._settings.update(old_settings)
        imagehub._IMG_GROUPS.clear()
        imagehub._IMG_GROUPS.update(old_img)
        imagehub._ASR_GROUPS.clear()
        imagehub._ASR_GROUPS.update(old_asr)
        imagehub._TTS_GROUPS.clear()
        imagehub._TTS_GROUPS.update(old_tts)
        imagehub._state.clear()
        imagehub._state.update(old_state)
        imagehub._TTS_LEASE.clear()
        imagehub._TTS_LEASE.update(old_tts_legacy)
        imagehub._img_placement_tls_clear()


# --------------------------- IMG / VID ------------------------------------

def test_img_group_idle_15s_then_release_whole_group(monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    entry = _img_entry("lease-a", (0,))
    imagehub._img_group_release_ref("lease-a", model="zimage")
    entry = imagehub._img_group_snapshot("lease-a")
    assert entry is not None
    assert entry["users"] == 0
    assert entry["accepting"] is True
    assert entry["releasing"] is False and entry["stopping"] is False
    assert isinstance(entry["idle_since"], float)
    assert _env["img"] == []
    t0 = entry["idle_since"]
    assert imagehub._img_idle_release_sweep(now=t0 + 14.9) == 0
    assert imagehub._img_group_snapshot("lease-a")["releasing"] is False
    assert imagehub._img_idle_release_sweep(now=t0 + 15.0) == 1
    entry = imagehub._img_group_snapshot("lease-a")
    assert entry["accepting"] is False
    assert entry["stopping"] is True and entry["releasing"] is True
    assert entry["release_reason"] == "idle"
    assert entry["idle_since"] is None
    assert [e["id"] for e in _env["img"]] == ["lease-a"]


def test_img_multi_model_idle_only_after_last_model_done(monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    entry = _img_entry_multi("lease-m", ("zimage", "h3"))
    assert entry["users"] == 2
    imagehub._img_group_release_ref("lease-m", model="zimage")
    entry = imagehub._img_group_snapshot("lease-m")
    assert entry["users"] == 1
    assert entry["idle_since"] is None
    assert imagehub._img_idle_release_sweep(now=time.monotonic() + 100) == 0
    imagehub._img_group_release_ref("lease-m", model="h3")
    entry = imagehub._img_group_snapshot("lease-m")
    assert entry["users"] == 0 and isinstance(entry["idle_since"], float)
    t0 = entry["idle_since"]
    assert imagehub._img_idle_release_sweep(now=t0 + 14.0) == 0
    assert imagehub._img_idle_release_sweep(now=t0 + 15.5) == 1
    assert [e["id"] for e in _env["img"]] == ["lease-m"]


def test_img_reuse_within_15s_cancels_timer_via_adopt(monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    _configure_img(monkeypatch, "zimage", (0,))

    def center(path, payload, timeout=15):
        return {"ok": True, "lease_id": "lease-reuse", "epoch": 1,
                "server_id": "srv", "domain": "IMG",
                "model": payload["model"], "group_id": payload["group_id"],
                "gpus": payload["gpus"], "workers": payload["workers"],
                "mem_budget_mb": payload["mem_budget_mb"],
                "expires_at": time.time() + 1800}

    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "tok"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    monkeypatch.setattr(imagehub, "_img_group_switch_detach_old_binding",
                        lambda ctx: None)
    entry = _img_entry("lease-reuse", (0,), users=1)
    with imagehub._IMG_GROUPS_LOCK:
        entry.update(svc="zimage", bound_model="zimage", svc_gpus=[0],
                     resident=True)
    imagehub._img_group_release_ref("lease-reuse", model="zimage")
    assert imagehub._img_group_snapshot("lease-reuse")["idle_since"] is not None
    hdr = {
        "X-Aster-Placement-Id": "plc_reuse", "X-Aster-Request-Id": "r1",
        "X-Aster-Attempt-Id": "a1", "X-Aster-Model": "zimage",
        "X-Aster-Group-Id": _gid("IMG", (0,)),
        "X-Aster-Gpus": json.dumps([0]), "X-Aster-Workers": "1",
        "X-Aster-Mem-Budget-Mb": "0",
    }
    ctx = imagehub._img_adopt_placement(_request(hdr), "IMG", "zimage")
    assert ctx["lease_id"] == "lease-reuse"
    entry = imagehub._img_group_snapshot("lease-reuse")
    assert entry["users"] == 1
    assert entry["idle_since"] is None
    assert imagehub._img_idle_release_sweep(now=time.monotonic() + 100) == 0
    assert _env["img"] == []


def test_img_grace_zero_keeps_legacy_immediate_release(monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 0.0)
    _img_entry("lease-z", (0,))
    imagehub._img_group_release_ref("lease-z", model="zimage")
    entry = imagehub._img_group_snapshot("lease-z")
    assert entry["releasing"] is True and entry["stopping"] is True
    assert entry["release_reason"] == "idle"
    assert [e["id"] for e in _env["img"]] == ["lease-z"]


def test_img_release_one_gpu_group_does_not_touch_other(monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    _img_entry("lease-g0", (0,))
    _img_entry("lease-g1", (1,))
    imagehub._img_group_release_ref("lease-g0", model="zimage")
    t0 = imagehub._img_group_snapshot("lease-g0")["idle_since"]
    assert imagehub._img_idle_release_sweep(now=t0 + 16.0) == 1
    g0 = imagehub._img_group_snapshot("lease-g0")
    g1 = imagehub._img_group_snapshot("lease-g1")
    assert g0["releasing"] is True and g0["gpus"] == [0]
    assert g1["releasing"] is False and g1["users"] == 1
    assert g1["gpus"] == [1]


def test_img_multi_gpu_group_releases_atomically(monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    entry = _img_entry("lease-2g", (0, 1))
    imagehub._img_group_release_ref("lease-2g", model="zimage")
    t0 = imagehub._img_group_snapshot("lease-2g")["idle_since"]
    assert imagehub._img_idle_release_sweep(now=t0 + 15.1) == 1
    ent = imagehub._img_group_snapshot("lease-2g")
    assert ent["releasing"] is True and ent["gpus"] == [0, 1]


def test_vid_group_idle_15s_uses_same_per_group_rule(monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    gpus = [0]
    gid = _gid("VID", gpus)
    meta = {"placement_id": "plc_vid", "model": "h3v",
            "group_id": gid, "gpus": gpus, "workers": 1,
            "mem_budget_mb": 0}
    plan = {"svc": "h3v", "pool": False, "gpus": gpus, "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._img_group_new_entry_locked(
            meta, "VID", plan, "lease-vid", 1, time.time() + 1800,
            users=1, resident=True)
    imagehub._img_group_release_ref("lease-vid", model="h3v")
    entry = imagehub._img_group_snapshot("lease-vid")
    assert entry["domain"] == "VID" and entry["releasing"] is False
    t0 = entry["idle_since"]
    assert imagehub._img_idle_release_sweep(now=t0 + 15.0) == 1
    entry = imagehub._img_group_snapshot("lease-vid")
    assert entry["releasing"] is True and entry["release_reason"] == "idle"
    assert entry["gpus"] == [0]


def test_unified_sweep_once_covers_all_domains(monkeypatch):
    calls = []
    monkeypatch.setattr(imagehub, "_img_idle_release_sweep",
                        lambda now=None: calls.append(("IMG/VID", now)) or 1)
    monkeypatch.setattr(imagehub, "_asr_idle_release_sweep",
                        lambda now=None: calls.append(("ASR", now)) or 2)
    monkeypatch.setattr(imagehub, "_tts_idle_release_sweep",
                        lambda now=None: calls.append(("TTS", now)) or 3)
    assert imagehub._group_idle_release_sweep_once(now=123.0) == 6
    assert calls == [("IMG/VID", 123.0), ("ASR", 123.0), ("TTS", 123.0)]


# ------------------------------- ASR --------------------------------------

def test_asr_group_idle_15s_then_release_and_reuse_cancels(monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    _asr_entry("lease-asr", (0,))
    imagehub._asr_group_release_ref("lease-asr")
    entry = imagehub._asr_group_snapshot("lease-asr")
    assert entry["users"] == 0 and entry["releasing"] is False
    assert isinstance(entry["idle_since"], float)
    t0 = entry["idle_since"]
    assert imagehub._asr_idle_release_sweep(now=t0 + 14.9) == 0
    assert imagehub._asr_group_snapshot("lease-asr")["releasing"] is False
    # adopt 复用取消计时
    draft = {"lease_id": "lease-asr", "epoch": 1, "expires_at": time.time() + 1800}
    meta = {"placement_id": "plc_asr", "model": "qwen3-asr-1.7b",
            "group_id": _gid("ASR", (0,)), "gpus": [0], "workers": 1,
            "mem_budget_mb": 0}
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._asr_group_install_adopt_locked(draft, meta)
    entry = imagehub._asr_group_snapshot("lease-asr")
    assert entry["users"] == 1 and entry["idle_since"] is None
    assert imagehub._asr_idle_release_sweep(now=t0 + 20.0) == 0
    imagehub._asr_group_release_ref("lease-asr")
    entry = imagehub._asr_group_snapshot("lease-asr")
    t1 = entry["idle_since"]
    assert imagehub._asr_idle_release_sweep(now=t1 + 15.0) == 1
    entry = imagehub._asr_group_snapshot("lease-asr")
    assert entry["accepting"] is False and entry["releasing"] is True
    assert entry["stopping"] is True and entry["release_reason"] == "idle"
    assert [e["id"] for e in _env["asr"]] == ["lease-asr"]


def test_asr_release_one_group_leaves_other_group_untouched(monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    _asr_entry("lease-a0", (0,))
    _asr_entry("lease-a1", (1,))
    imagehub._asr_group_release_ref("lease-a0")
    t0 = imagehub._asr_group_snapshot("lease-a0")["idle_since"]
    assert imagehub._asr_idle_release_sweep(now=t0 + 15.0) == 1
    a0 = imagehub._asr_group_snapshot("lease-a0")
    a1 = imagehub._asr_group_snapshot("lease-a1")
    assert a0["releasing"] is True and a0["gpus"] == [0]
    assert a1["releasing"] is False and a1["users"] == 1


# ------------------------------- TTS --------------------------------------

def test_tts_group_idle_15s_then_release_and_activity_cancels(monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    _tts_entry("lease-tts", (0,))
    imagehub._tts_lease_put("lease-tts:1")
    entry = imagehub._tts_group_snapshot(lease_id="lease-tts")
    assert entry["users"] == 0 and entry["releasing"] is False
    assert entry["accepting"] is True
    assert isinstance(entry["idle_since"], float)
    t0 = entry["idle_since"]
    assert imagehub._tts_idle_release_sweep(now=t0 + 14.9) == 0
    # 新请求复用（adopt 安装路径）取消计时
    meta = {"placement_id": "plc_tts2", "request_id": "req2",
            "attempt_id": "att2", "model": "cosyvoice3",
            "group_id": _gid("TTS", (0,)), "gpus": [0], "workers": 1,
            "mem_budget_mb": 0}
    draft = {"lease_id": "lease-tts", "epoch": 1,
             "expires_at": time.time() + 1800, "domain": "TTS"}
    with imagehub._TTS_LEASE_CV:
        imagehub._tts_group_install_adopt_locked(draft, meta, [], "plc_tts2")
    entry = imagehub._tts_group_snapshot(lease_id="lease-tts")
    assert entry["users"] == 1 and entry["idle_since"] is None
    imagehub._tts_lease_put("lease-tts:1")
    entry = imagehub._tts_group_snapshot(lease_id="lease-tts")
    t1 = entry["idle_since"]
    assert imagehub._tts_idle_release_sweep(now=t1 + 15.0) == 1
    entry = imagehub._tts_group_snapshot(lease_id="lease-tts")
    assert entry["accepting"] is False
    assert entry["stopping"] is True and entry["releasing"] is True
    assert entry["release_token"] == "lease-tts:1"
    assert [e["id"] for e in _env["tts"]] == ["lease-tts"]


def test_tts_idle_requires_active_pending_and_model_counters_zero(monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    _tts_entry("lease-busy", (0,))
    imagehub._tts_lease_put("lease-busy:1")
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-busy"]
        cur["active"] = 1
        cur["model_active"] = {"cosyvoice3": 1}
        cur["idle_since"] = None
    assert imagehub._tts_idle_release_sweep(now=time.monotonic() + 100) == 0
    entry = imagehub._tts_group_snapshot(lease_id="lease-busy")
    assert entry["releasing"] is False and entry["idle_since"] is None
    # active 归零后开始计时；model_active 残留仍不计时
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-busy"]
        cur["active"] = 0
        cur["model_active"] = {"cosyvoice3": 1}
    assert imagehub._tts_idle_release_sweep(now=time.monotonic()) == 0
    entry = imagehub._tts_group_snapshot(lease_id="lease-busy")
    assert entry["idle_since"] is None
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lease-busy"]["model_active"] = {"cosyvoice3": 0}
    now = time.monotonic()
    assert imagehub._tts_idle_release_sweep(now=now) == 0
    entry = imagehub._tts_group_snapshot(lease_id="lease-busy")
    assert isinstance(entry["idle_since"], float)
    # pending / model_pending 任一非零同样不得计时
    for field, val in (("pending", 1), ("model_pending", {"cosyvoice3": 1})):
        with imagehub._TTS_LEASE_CV:
            cur = imagehub._TTS_GROUPS["lease-busy"]
            cur["idle_since"] = None
            cur[field] = val
        assert imagehub._tts_idle_release_sweep(now=now + 100) == 0
        entry = imagehub._tts_group_snapshot(lease_id="lease-busy")
        assert entry["idle_since"] is None and entry["releasing"] is False
        with imagehub._TTS_LEASE_CV:
            cur = imagehub._TTS_GROUPS["lease-busy"]
            cur[field] = 0 if field == "pending" else {"cosyvoice3": 0}


def test_tts_release_one_group_leaves_other_group_untouched(monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    _tts_entry("lease-t0", (0,))
    _tts_entry("lease-t1", (1,))
    imagehub._tts_lease_put("lease-t0:1")
    t0 = imagehub._tts_group_snapshot(lease_id="lease-t0")["idle_since"]
    assert imagehub._tts_idle_release_sweep(now=t0 + 15.0) == 1
    t0e = imagehub._tts_group_snapshot(lease_id="lease-t0")
    t1e = imagehub._tts_group_snapshot(lease_id="lease-t1")
    assert t0e["releasing"] is True and t0e["gpus"] == [0]
    assert t1e["releasing"] is False and t1e["users"] == 1


def test_default_idle_release_constant_is_15():
    assert imagehub._GROUP_IDLE_RELEASE_DEFAULT_S == 15.0


def test_img_release_without_model_zeroes_model_users_and_releases(monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    entry = _img_entry_multi("lease-nomodel", ("zimage", "h3"))
    # 模拟兼容无 model 扣减落到已为 0 的 bound 模型：users 归零但 h3 残留 1
    with imagehub._IMG_GROUPS_LOCK:
        cur = imagehub._IMG_GROUPS["lease-nomodel"]
        cur["users"] = 1
        cur["model_users"] = {"zimage": 0, "h3": 1}
    imagehub._img_group_release_ref("lease-nomodel")
    entry = imagehub._img_group_snapshot("lease-nomodel")
    assert entry["users"] == 0
    assert all(v == 0 for v in entry["model_users"].values())
    t0 = entry["idle_since"]
    assert imagehub._img_idle_release_sweep(now=t0 + 15.1) == 1


def test_idle_counter_fail_closed_on_malformed_extra_fields(monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    _img_entry("lease-bad", (0,))
    imagehub._img_group_release_ref("lease-bad", model="zimage")
    with imagehub._IMG_GROUPS_LOCK:
        cur = imagehub._IMG_GROUPS["lease-bad"]
        cur["idle_since"] = time.monotonic() - 100
        cur["model_users"] = None
    assert imagehub._img_idle_release_sweep(now=time.monotonic()) == 0
    cur = imagehub._img_group_snapshot("lease-bad")
    assert cur["releasing"] is False and cur["idle_since"] is None


def test_tts_tombstone_blocks_late_adopt_recreating_released_entry(monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    _tts_entry("lease-tomb", (0,))
    imagehub._tts_lease_put("lease-tomb:1")
    t0 = imagehub._tts_group_snapshot(lease_id="lease-tomb")["idle_since"]
    assert imagehub._tts_idle_release_sweep(now=t0 + 15.0) == 1
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-tomb"]
        key = imagehub._tts_group_key(cur)
    imagehub._tts_group_finish_release("lease-tomb", 1, key=key)
    assert imagehub._tts_group_snapshot(lease_id="lease-tomb") is None
    meta = {"placement_id": "plc_tomb2", "request_id": "req2",
            "attempt_id": "att2", "model": "cosyvoice3",
            "group_id": _gid("TTS", (0,)), "gpus": [0], "workers": 1,
            "mem_budget_mb": 0}
    draft = {"lease_id": "lease-tomb", "epoch": 1,
             "expires_at": time.time() + 1800, "domain": "TTS"}
    with imagehub._TTS_LEASE_CV:
        with pytest.raises(imagehub.HTTPException) as ei:
            imagehub._tts_group_install_adopt_locked(
                draft, meta, [], "plc_tomb2")
    assert ei.value.status_code == 503
    assert imagehub._tts_group_snapshot(lease_id="lease-tomb") is None


def test_tts_sweep_waits_for_inflight_adopt_and_reuse_cancels(monkeypatch, _env):
    import threading
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    _configure_tts(monkeypatch, "cosyvoice3", (0,))
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "tok"))
    entered = threading.Event()
    release = threading.Event()

    def center(path, payload, timeout=15):
        if path.endswith("/adopt"):
            entered.set()
            assert release.wait(3.0)
            return {"ok": True, "lease_id": "lease-race", "epoch": 1,
                    "server_id": "srv", "domain": "TTS",
                    "model": payload["model"],
                    "group_id": payload["group_id"],
                    "gpus": payload["gpus"],
                    "workers": payload["workers"],
                    "mem_budget_mb": payload["mem_budget_mb"],
                    "expires_at": time.time() + 1800}
        return {"ok": True}

    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    _tts_entry("lease-race", (0,))
    imagehub._tts_lease_put("lease-race:1")
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lease-race"]["idle_since"] = (
            time.monotonic() - 20.0)
    out = {}

    def adopt_call():
        try:
            out["ctx"] = imagehub._tts_adopt_placement(
                _request(_placement_headers(
                    "TTS", "cosyvoice3", (0,), placement_id="plc_race")),
                "cosyvoice3")
        except Exception as exc:  # pragma: no cover
            out["err"] = exc

    def sweep_call():
        out["sweep"] = imagehub._tts_idle_release_sweep()

    ta = threading.Thread(target=adopt_call)
    ta.start()
    assert entered.wait(3.0)
    ts = threading.Thread(target=sweep_call)
    ts.start()
    time.sleep(0.05)
    assert ts.is_alive()  # 等待 adopt 同组短锁，不在中心调用窗口反杀
    assert imagehub._tts_group_snapshot(
        lease_id="lease-race")["releasing"] is False
    release.set()
    ta.join(3.0)
    ts.join(3.0)
    assert "err" not in out, out.get("err")
    assert out["sweep"] == 0
    entry = imagehub._tts_group_snapshot(lease_id="lease-race")
    assert entry["users"] == 1
    assert entry["releasing"] is False and entry["idle_since"] is None


def test_img_sweep_waits_for_inflight_adopt_and_reuse_cancels(monkeypatch, _env):
    import threading
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    _configure_img(monkeypatch, "zimage", (0,))
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "tok"))
    monkeypatch.setattr(imagehub, "_img_group_switch_detach_old_binding",
                        lambda ctx: None)
    entered = threading.Event()
    release = threading.Event()

    def center(path, payload, timeout=15):
        if path.endswith("/adopt"):
            entered.set()
            assert release.wait(3.0)
            return {"ok": True, "lease_id": "lease-irace", "epoch": 1,
                    "server_id": "srv", "domain": "IMG",
                    "model": payload["model"],
                    "group_id": payload["group_id"],
                    "gpus": payload["gpus"],
                    "workers": payload["workers"],
                    "mem_budget_mb": payload["mem_budget_mb"],
                    "expires_at": time.time() + 1800}
        return {"ok": True}

    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    _img_entry("lease-irace", (0,))
    imagehub._img_group_release_ref("lease-irace", model="zimage")
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS["lease-irace"]["idle_since"] = (
            time.monotonic() - 20.0)
    out = {}

    def adopt_call():
        try:
            out["ctx"] = imagehub._img_adopt_placement(
                _request(_placement_headers(
                    "IMG", "zimage", (0,), placement_id="plc_irace")),
                "IMG", "zimage")
        except Exception as exc:  # pragma: no cover
            out["err"] = exc

    def sweep_call():
        out["sweep"] = imagehub._img_idle_release_sweep()

    ta = threading.Thread(target=adopt_call)
    ta.start()
    assert entered.wait(3.0)
    ts = threading.Thread(target=sweep_call)
    ts.start()
    time.sleep(0.05)
    assert ts.is_alive()
    assert imagehub._img_group_snapshot("lease-irace")["releasing"] is False
    release.set()
    ta.join(3.0)
    ts.join(3.0)
    assert "err" not in out, out.get("err")
    assert out["sweep"] == 0
    entry = imagehub._img_group_snapshot("lease-irace")
    assert entry["users"] == 1
    assert entry["releasing"] is False and entry["idle_since"] is None


def test_grace_15_safety_and_cross_domain_triggers_still_release_immediately(
        monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    # IMG：服务停止立即释放
    _img_entry("lease-stop", (0,))
    imagehub._img_group_release_svc("zimage")
    e = imagehub._img_group_snapshot("lease-stop")
    assert e["releasing"] is True and e["stopping"] is True
    # ASR：引用归零在宽限期，但网关已卸载（跨域让卡）立即释放
    _asr_entry("lease-unload", (0,))
    imagehub._asr_group_release_ref("lease-unload")
    assert imagehub._asr_group_snapshot(
        "lease-unload")["releasing"] is False
    imagehub._asr_groups_mark_unloaded()
    e = imagehub._asr_group_snapshot("lease-unload")
    assert e["releasing"] is True and e["release_reason"] == "gateway_idle"
    # TTS：显式域切换/释放信号立即释放，不等 15 秒
    _tts_entry("lease-sw", (0,))
    imagehub._tts_lease_put("lease-sw:1")
    gid = imagehub._tts_group_snapshot(lease_id="lease-sw")["group_id"]
    assert imagehub._tts_group_request_release(gid) is True
    e = imagehub._tts_group_snapshot(lease_id="lease-sw")
    assert e["releasing"] is True and e["stopping"] is True


def test_legacy_blocked_during_idle_grace_but_r2_idle_without_timer_compat(
        monkeypatch, _env):
    import copy
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    _img_entry("lease-leg", (0,))
    imagehub._img_group_release_ref("lease-leg", model="zimage")
    assert imagehub._node_legacy_placement_blocked("IMG") is True
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS["lease-leg"]["idle_since"] = None
        imagehub._IMG_GROUPS["lease-leg"]["accepting"] = True
        imagehub._IMG_GROUPS["lease-leg"]["stopping"] = False
        imagehub._IMG_GROUPS["lease-leg"]["releasing"] = False
    assert imagehub._node_legacy_placement_blocked("IMG") is False


def test_img_idle_sweep_enters_existing_release_current_failure_then_success(
        monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    _img_entry("lease-flow", (0,))
    imagehub._img_group_release_ref("lease-flow", model="zimage")
    t0 = imagehub._img_group_snapshot("lease-flow")["idle_since"]
    assert imagehub._img_idle_release_sweep(now=t0 + 15.0) == 1
    released = []
    monkeypatch.setattr(imagehub, "_img_center_release_group_lease",
                        lambda entry: released.append(entry["id"]))
    ok = {"v": False}
    monkeypatch.setattr(imagehub, "_img_group_release_verified",
                        lambda entry: ok["v"])
    assert imagehub._img_group_release_current("lease-flow", 1) is False
    assert imagehub._img_group_snapshot("lease-flow") is not None
    assert released == []
    ok["v"] = True
    assert imagehub._img_group_release_current("lease-flow", 1) is True
    assert released == ["lease-flow"]
    assert imagehub._img_group_snapshot("lease-flow") is None


def test_asr_idle_sweep_enters_existing_release_current_failure_then_success(
        monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    _asr_entry("lease-flow", (0,))
    imagehub._asr_group_release_ref("lease-flow")
    t0 = imagehub._asr_group_snapshot("lease-flow")["idle_since"]
    assert imagehub._asr_idle_release_sweep(now=t0 + 15.0) == 1
    released = []
    monkeypatch.setattr(imagehub, "_center_lease_post",
                        lambda path, payload, timeout=15: (
                            released.append(path) if path.endswith("/release")
                            else None) or {"ok": True})
    ok = {"v": False}
    monkeypatch.setattr(imagehub, "_asr_group_release_verified",
                        lambda entry: ok["v"])
    monkeypatch.setattr(imagehub, "_asr_group_try_unload_group",
                        lambda entry: False)
    assert imagehub._asr_group_release_current("lease-flow", 1) is False
    assert imagehub._asr_group_snapshot("lease-flow") is not None
    assert released == []
    ok["v"] = True
    assert imagehub._asr_group_release_current("lease-flow", 1) is True
    assert released == ["/api/cluster/lease/release"]
    assert imagehub._asr_group_snapshot("lease-flow") is None


def test_tts_idle_sweep_enters_existing_release_current_failure_then_success(
        monkeypatch, _env):
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    _tts_entry("lease-flow", (0,))
    imagehub._tts_lease_put("lease-flow:1")
    t0 = imagehub._tts_group_snapshot(lease_id="lease-flow")["idle_since"]
    assert imagehub._tts_idle_release_sweep(now=t0 + 15.0) == 1
    calls = []

    def fake_release_once(entry):
        calls.append(entry["id"])
        if len(calls) == 1:
            raise RuntimeError("probe failed")

    monkeypatch.setattr(imagehub, "_tts_group_release_once", fake_release_once)
    assert imagehub._tts_group_release_current("lease-flow", 1) is False
    assert imagehub._tts_group_snapshot(lease_id="lease-flow") is not None
    assert imagehub._tts_group_release_current("lease-flow", 1) is True
    assert calls == ["lease-flow", "lease-flow"]
    assert imagehub._tts_group_snapshot(lease_id="lease-flow") is None
    with imagehub._TTS_LEASE_CV:
        assert imagehub._tts_group_released_hit_locked("lease-flow", 1)
