"""0.40.22：71 GPU0 MinerU（OCR/mineru）优先级让路。

规则：
- 仅当 MinerU 请求未获租约、当前不存在可用 active OCR 租约、且 71 GPU0
  被其他域 active 租约占用时触发；
- MinerU 已有 active 租约（例如 70 GPU0）时新请求不影响 71 其他域；
- 触发后中心标记 71 GPU0 非 OCR 租约 yielding/reservation：禁止新建/复用
  active 租约、候选过滤、低优先级 waiter 不抢占；等待回填优先 MinerU；
- 节点收到精确 yield_leases 后仅停止新准入，不打断在途；引用归零后沿用
  现有 15 秒空闲退租（不跳过 15 秒），释放后优先给 MinerU。
"""

import copy
import json
import os
import tempfile
import threading
import time

import pytest
from starlette.requests import Request

TMP = tempfile.mkdtemp(prefix="imagehub-priority-yield-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import app as imagehub  # noqa: E402
import placement  # noqa: E402


def _gid(domain, gpus=(0,)):
    return placement.make_group_id(domain, list(gpus))


def _wait_until(fn, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if fn():
                return True
        except Exception:
            pass
        time.sleep(0.01)
    try:
        return bool(fn())
    except Exception:
        return False


# ============================ 中心测试环境 ==============================

@pytest.fixture
def center_env(monkeypatch):
    old_settings = copy.deepcopy(imagehub._settings)
    old_leases = copy.deepcopy(imagehub._cluster_leases)
    old_shapes = copy.deepcopy(imagehub._cluster_lease_shapes)
    old_waiters = copy.deepcopy(imagehub._cluster_waiters)
    old_epoch = copy.deepcopy(imagehub._cluster_epoch)
    old_status = copy.deepcopy(imagehub._cluster_status)
    old_rules = copy.deepcopy(imagehub._GPU_PRIORITY_RULES)
    old_yields = copy.deepcopy(imagehub._cluster_priority_yields)
    old_res = set(imagehub._cluster_priority_reservations)
    old_pw = copy.deepcopy(imagehub._cluster_priority_pw)
    old_pw_ver = imagehub._cluster_priority_pw_version
    old_ready = imagehub._cluster_ready
    servers = [
        {"id": "srv-71", "label": "71", "address": "10.0.0.71",
         "enabled": True, "drain": False, "reserved_gpus": [],
         "domains": {"OCR": {"enabled": True}, "TTS": {"enabled": True},
                     "IMG": {"enabled": True}, "VID": {"enabled": True},
                     "ASR": {"enabled": True}, "PADDLEOCR": {"enabled": True}}},
        {"id": "srv-70", "label": "70", "address": "10.0.0.70",
         "enabled": True, "drain": False, "reserved_gpus": [],
         "domains": {"OCR": {"enabled": True}, "TTS": {"enabled": True}}},
    ]
    monkeypatch.setitem(imagehub._settings, "servers", servers)
    monkeypatch.setitem(imagehub._settings, "local_domains", {})
    monkeypatch.setattr(imagehub, "_cluster_ready", True)
    monkeypatch.setattr(imagehub, "_cluster_managed",
                        lambda sid: [0, 1] if sid in ("srv-71", "srv-70") else [])
    monkeypatch.setattr(imagehub, "_cluster_write_lease", lambda lease: None)
    monkeypatch.setattr(imagehub, "_cluster_object_grant_delete_by_lease",
                        lambda *a, **k: None)
    pw_state = {"waiters": [], "version": 0}
    monkeypatch.setattr(
        imagehub, "_priority_placement_waiters_snapshot",
        lambda: {"version": pw_state["version"],
                 "waiters": copy.deepcopy(pw_state["waiters"])})
    monkeypatch.setattr(imagehub, "_GPU_PRIORITY_RULES", {
        ("srv-71", 0): {"domain": "OCR", "models": ("mineru",),
                        "to": "OCR/mineru"},
    })
    with imagehub._cluster_cv:
        imagehub._cluster_leases.clear()
        imagehub._cluster_lease_shapes.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_status.clear()
        imagehub._cluster_priority_pw.clear()
        imagehub._cluster_priority_pw_version = -1
        imagehub._cluster_priority_yields.clear()
        imagehub._cluster_priority_reservations.clear()
    yield {"servers": servers, "pw": pw_state}
    with imagehub._cluster_cv:
        imagehub._cluster_leases.clear()
        imagehub._cluster_leases.update(old_leases)
        imagehub._cluster_lease_shapes.clear()
        imagehub._cluster_lease_shapes.update(old_shapes)
        imagehub._cluster_waiters[:] = old_waiters
        imagehub._cluster_epoch.clear()
        imagehub._cluster_epoch.update(old_epoch)
        imagehub._cluster_status.clear()
        imagehub._cluster_status.update(old_status)
        imagehub._cluster_priority_pw[:] = old_pw
        imagehub._cluster_priority_pw_version = old_pw_ver
        imagehub._cluster_priority_yields.clear()
        imagehub._cluster_priority_yields.update(old_yields)
        imagehub._cluster_priority_reservations.clear()
        imagehub._cluster_priority_reservations.update(old_res)
    imagehub._GPU_PRIORITY_RULES.clear()
    imagehub._GPU_PRIORITY_RULES.update(old_rules)
    imagehub._cluster_ready = old_ready
    imagehub._settings.clear()
    imagehub._settings.update(old_settings)


def _acquire(sid, domain, gpus=(0,), wait_s=0, group_id=None, workers=1):
    return imagehub._cluster_acquire(
        sid, domain, list(gpus), workers, 0, 1800, wait_s,
        group_id=group_id or ("grp-" + domain.lower()))


def _release(lid, epoch):
    with imagehub._cluster_cv:
        ok = imagehub._cluster_release_locked(lid, epoch)
        imagehub._cluster_dispatch_waiters_locked()
        return ok


def _yields_snapshot():
    with imagehub._cluster_cv:
        return copy.deepcopy(imagehub._cluster_priority_yields)


def _reservations_snapshot():
    with imagehub._cluster_cv:
        return set(imagehub._cluster_priority_reservations)


def _set_pw(center_env, waiters):
    center_env["pw"]["waiters"] = copy.deepcopy(waiters)
    center_env["pw"]["version"] += 1
    imagehub._priority_on_placement_unserved(
        {"version": center_env["pw"]["version"], "waiters": waiters})


def test_mineru_wait_yields_71_gpu0_and_priority_grant(center_env):
    tts = _acquire("srv-71", "TTS", (0,), wait_s=0, group_id="grp-tts")
    assert tts["state"] == "active" and tts["gpus"] == {0}

    out = {}

    def wait_ocr():
        try:
            out["lease"] = _acquire("srv-71", "OCR", (0,), wait_s=3,
                                    group_id="mineru-gpu-0")
        except Exception as exc:  # pragma: no cover
            out["err"] = exc

    t = threading.Thread(target=wait_ocr)
    t.start()
    assert _wait_until(lambda: ("srv-71", 0) in _yields_snapshot())
    y = _yields_snapshot()[("srv-71", 0)]
    assert y["lease_id"] == tts["lease_id"]
    assert y["domain"] == "TTS"
    assert y["gpus"] == [0]
    assert y["yield_to"] == "OCR/mineru"
    assert ("srv-71", 0) in _reservations_snapshot()

    # 让路期间低优先级请求不能复用 71 GPU0 active TTS 租约
    with pytest.raises(TimeoutError):
        _acquire("srv-71", "TTS", (0,), wait_s=0, group_id="grp-tts")
    # 不得新建 71 GPU0 低优先级租约
    with pytest.raises(TimeoutError):
        _acquire("srv-71", "IMG", (0,), wait_s=0, group_id="grp-img")

    # TTS 释放后：71 GPU0 优先回填给 MinerU waiter
    assert _release(tts["lease_id"], tts["epoch"]) is True
    t.join(4.0)
    assert "err" not in out, out.get("err")
    lease = out["lease"]
    assert lease["domain"] == "OCR" and lease["gpus"] == {0}
    # MinerU active 后 yield/reservation 清除
    assert _yields_snapshot() == {}
    assert _reservations_snapshot() == set()


def test_mineru_existing_lease_on_70_does_not_yield_71(center_env):
    ocr70 = _acquire("srv-70", "OCR", (0,), wait_s=0,
                     group_id="mineru-gpu-0")
    tts71 = _acquire("srv-71", "TTS", (0,), wait_s=0, group_id="grp-tts")
    assert ocr70["state"] == "active" and tts71["state"] == "active"

    # MinerU 请求在 71 上等待（无可用 GPU），但 MinerU 已有 70 active 租约：
    # 按规则不让 71 TTS 让路，TTS 仍可复用 71 active 租约
    with pytest.raises(TimeoutError):
        _acquire("srv-71", "OCR", (0,), wait_s=0.05,
                 group_id="mineru-gpu-0")
    assert _yields_snapshot() == {}
    assert _reservations_snapshot() == set()
    again = _acquire("srv-71", "TTS", (0,), wait_s=0, group_id="grp-tts")
    assert again["lease_id"] == tts71["lease_id"]


def test_placement_unserved_high_request_triggers_and_clears_yield(center_env):
    tts = _acquire("srv-71", "TTS", (0,), wait_s=0, group_id="grp-tts")
    # 模拟 placement pump 回调：MinerU placement 未服务等待者
    _set_pw(center_env, [
        {"placement_id": "plc_a", "domain": "OCR", "model": "mineru",
         "input_servers": None},
    ])
    y = _yields_snapshot()
    assert ("srv-71", 0) in y
    assert y[("srv-71", 0)]["lease_id"] == tts["lease_id"]
    assert ("srv-71", 0) in _reservations_snapshot()
    # 低优先级 71 GPU0 复用被阻止
    with pytest.raises(TimeoutError):
        _acquire("srv-71", "TTS", (0,), wait_s=0, group_id="grp-tts")
    # 等待者消失（取消/超时）→ 清除让路，71 TTS 恢复可复用
    _set_pw(center_env, [])
    assert _yields_snapshot() == {}
    assert _reservations_snapshot() == set()
    again = _acquire("srv-71", "TTS", (0,), wait_s=0, group_id="grp-tts")
    assert again["lease_id"] == tts["lease_id"]


def test_priority_dispatch_prefers_mineru_over_earlier_low_waiter(center_env):
    # 两个 waiter 同时等待空闲 71 GPU0：低优先级更早入队，但高优先级先授予
    with imagehub._cluster_cv:
        imagehub._cluster_waiters.append({
            "id": "req-low", "server_id": "srv-71", "domain": "TTS",
            "group_id": "grp-tts", "gpus": {0}, "workers": 1, "mem": 0,
            "enqueued_at": time.time() - 10, "lease": None,
            "ttl_s": 1800, "refs": 1})
        imagehub._cluster_waiters.append({
            "id": "req-high", "server_id": "srv-71", "domain": "OCR",
            "group_id": "mineru-gpu-0", "gpus": {0}, "workers": 1, "mem": 0,
            "enqueued_at": time.time(), "lease": None,
            "ttl_s": 1800, "refs": 1})
        imagehub._cluster_dispatch_waiters_locked()
        ocr = next((w["lease"] for w in imagehub._cluster_waiters
                    if w["id"] == "req-high"), None)
        low = next((w["lease"] for w in imagehub._cluster_waiters
                    if w["id"] == "req-low"), None)
    assert ocr is not None and ocr["domain"] == "OCR"
    assert low is None


def test_heartbeat_response_includes_targeted_yield_leases(center_env, monkeypatch):
    tts = _acquire("srv-71", "TTS", (0,), wait_s=0, group_id="grp-tts")
    _set_pw(center_env, [
        {"placement_id": "plc_b", "domain": "OCR", "model": "mineru",
         "input_servers": ["srv-71"]},
    ])
    # 隔离 DB 写入（心跳 DB 失败只记录告警，不影响内存/响应）
    monkeypatch.setattr(imagehub, "db",
                        lambda: (_ for _ in ()).throw(
                            RuntimeError("db isolated")))
    r_tts = imagehub._cluster_heartbeat_put(
        "srv-71", {"domain": "TTS", "active_jobs": 0,
                   "queue_depth": 0, "models": []})
    r_img = imagehub._cluster_heartbeat_put(
        "srv-71", {"domain": "IMG", "active_jobs": 0,
                   "queue_depth": 0, "models": []})
    assert r_tts.get("ok") is True
    entries = r_tts.get("yield_leases") or []
    assert len(entries) == 1
    assert entries[0]["lease_id"] == tts["lease_id"]
    assert entries[0]["domain"] == "TTS"
    assert entries[0]["group_id"] == "grp-tts"
    assert entries[0]["gpus"] == [0]
    assert entries[0]["yield_to"] == "OCR/mineru"
    # 服务器级让路随该服务器任意域心跳下发（避免某域观测失败丢失信号）
    assert r_img.get("yield_leases") == entries
    r_other = imagehub._cluster_heartbeat_put(
        "srv-70", {"domain": "TTS", "active_jobs": 0,
                   "queue_depth": 0, "models": []})
    assert r_other.get("yield_leases") == []


# ============================ 节点让路状态 ==============================

def _tts_entry(lid, users=1, model="cosyvoice3"):
    meta = {"placement_id": "plc_" + lid, "request_id": "r",
            "attempt_id": "a", "model": model, "group_id": _gid("TTS", (0,)),
            "gpus": [0], "workers": 1, "mem_budget_mb": 0}
    with imagehub._TTS_LEASE_CV:
        entry = imagehub._tts_group_new_entry_locked(
            lid, 1, time.time() + 1800, meta, [], users=users)
        entry["models"][model] = {"workers": 1, "mem_budget_mb": 0,
                                  "worker_specs": []}
        entry["used_profiles"][model] = copy.deepcopy(entry["models"][model])
        return entry


def _img_entry(lid, domain="IMG", users=1, model="zimage"):
    meta = {"placement_id": "plc_" + lid, "model": model,
            "group_id": _gid(domain, (0,)), "gpus": [0], "workers": 1,
            "mem_budget_mb": 0}
    plan = {"svc": model, "pool": False, "gpus": [0], "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        e = imagehub._img_group_new_entry_locked(
            meta, domain, plan, lid, 1, time.time() + 1800, users=users,
            resident=True)
        e["model_users"] = {model: users}
        return e


def _asr_entry(lid, users=1):
    meta = {"placement_id": "plc_" + lid, "model": "qwen3-asr-1.7b",
            "group_id": _gid("ASR", (0,)), "gpus": [0], "workers": 1,
            "mem_budget_mb": 0}
    with imagehub._ASR_GROUPS_LOCK:
        return imagehub._asr_group_new_entry_locked(
            meta, lid, 1, time.time() + 1800, users=users)


@pytest.fixture
def node_env(monkeypatch):
    old_role = imagehub.APP_ROLE
    old_settings = copy.deepcopy(imagehub._settings)
    old_img = copy.deepcopy(imagehub._IMG_GROUPS)
    old_asr = copy.deepcopy(imagehub._ASR_GROUPS)
    old_tts = copy.deepcopy(imagehub._TTS_GROUPS)
    old_legacy = copy.deepcopy(imagehub._TTS_LEASE)
    old_state = copy.deepcopy(imagehub._state)
    old_pending = copy.deepcopy(imagehub._NODE_PENDING_YIELDS)
    with imagehub._NODE_PENDING_YIELDS_LOCK:
        imagehub._NODE_PENDING_YIELDS.clear()
    recording = {"img": [], "asr": [], "tts": []}
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    monkeypatch.setattr(imagehub, "_img_group_start_release_retry",
                        lambda entry=None: recording["img"].append(
                            copy.deepcopy(entry)))
    monkeypatch.setattr(imagehub, "_asr_group_start_release_retry",
                        lambda entry=None: recording["asr"].append(
                            copy.deepcopy(entry)))
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda entry=None: recording["tts"].append(
                            copy.deepcopy(entry)))
    monkeypatch.setattr(imagehub, "_img_group_start_renewer",
                        lambda entry=None: None)
    monkeypatch.setattr(imagehub, "_asr_group_start_renewer",
                        lambda entry=None: None)
    monkeypatch.setattr(imagehub, "_tts_group_start_renewer_locked",
                        lambda entry=None: None)
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS.clear()
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS.clear()
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS.clear()
    yield recording
    imagehub.APP_ROLE = old_role
    imagehub._settings.clear()
    imagehub._settings.update(old_settings)
    imagehub._IMG_GROUPS.clear()
    imagehub._IMG_GROUPS.update(old_img)
    imagehub._ASR_GROUPS.clear()
    imagehub._ASR_GROUPS.update(old_asr)
    imagehub._TTS_GROUPS.clear()
    imagehub._TTS_GROUPS.update(old_tts)
    imagehub._TTS_LEASE.clear()
    imagehub._TTS_LEASE.update(old_legacy)
    imagehub._state.clear()
    imagehub._state.update(old_state)
    with imagehub._NODE_PENDING_YIELDS_LOCK:
        imagehub._NODE_PENDING_YIELDS.clear()
        imagehub._NODE_PENDING_YIELDS.update(old_pending)
    imagehub._img_placement_tls_clear()


def test_tts_yield_stops_new_keeps_inflight_and_releases_after_15s(node_env):
    _tts_entry("lease-t", users=1)
    yield_item = {"lease_id": "lease-t", "epoch": 1, "domain": "TTS",
                  "server_id": "srv-71", "group_id": _gid("TTS", (0,)),
                  "gpus": [0], "yield_to": "OCR/mineru"}
    imagehub._node_apply_yield_leases([yield_item])
    e = imagehub._tts_group_snapshot(lease_id="lease-t")
    assert e["yielding"] is True and e["accepting"] is False
    assert e["stopping"] is False and e["releasing"] is False
    assert e["users"] == 1
    assert imagehub._node_legacy_placement_blocked("TTS") is True
    # 旧 release_idle 路径不得把 yielding 空闲组绕过 15 秒立即释放
    imagehub._tts_lease_put("lease-t:1")
    e = imagehub._tts_group_snapshot(lease_id="lease-t")
    assert isinstance(e["idle_since"], float)
    assert imagehub._tts_release_idle_cached_groups() == 0
    t0 = e["idle_since"]
    assert imagehub._tts_idle_release_sweep(now=t0 + 14.9) == 0
    assert node_env["tts"] == []
    assert imagehub._tts_idle_release_sweep(now=t0 + 15.1) == 1
    e = imagehub._tts_group_snapshot(lease_id="lease-t")
    assert e["releasing"] is True and e["release_reason"] == "idle"
    assert [x["id"] for x in node_env["tts"]] == ["lease-t"]


def test_tts_yield_clear_restores_accepting(node_env):
    _tts_entry("lease-c", users=1)
    imagehub._node_apply_yield_leases([
        {"lease_id": "lease-c", "epoch": 1, "domain": "TTS",
         "yield_to": "OCR/mineru"}])
    assert imagehub._tts_group_snapshot("lease-c")["accepting"] is False
    imagehub._node_apply_yield_leases([])
    e = imagehub._tts_group_snapshot(lease_id="lease-c")
    assert e["yielding"] is False and e["accepting"] is True


def test_img_and_vid_yield_stops_new_then_15s_release_and_domain_isolation(node_env):
    _img_entry("lease-i", domain="IMG", users=1)
    _img_entry("lease-v", domain="VID", users=0)
    imagehub._node_apply_yield_leases([
        {"lease_id": "lease-i", "epoch": 1, "domain": "IMG",
         "server_id": "srv-71", "group_id": _gid("IMG", (0,)),
         "gpus": [0], "yield_to": "OCR/mineru"}])
    ei = imagehub._img_group_snapshot("lease-i")
    ev = imagehub._img_group_snapshot("lease-v")
    assert ei["yielding"] is True and ei["accepting"] is False
    assert ei["stopping"] is False and ei["releasing"] is False
    assert ev["yielding"] is False and ev["accepting"] is True
    assert imagehub._node_legacy_placement_blocked("IMG") is True
    # 跨域 legacy 同样被拦截（避免停服/抢占 yielding 组），VID 组自身仍正常
    assert imagehub._node_legacy_placement_blocked("VID") is True
    imagehub._img_group_release_ref("lease-i", model="zimage")
    ei = imagehub._img_group_snapshot("lease-i")
    t0 = ei["idle_since"]
    assert imagehub._img_idle_release_sweep(now=t0 + 14.9) == 0
    assert node_env["img"] == []
    assert imagehub._img_idle_release_sweep(now=t0 + 15.1) == 1
    assert imagehub._img_group_snapshot("lease-i")["releasing"] is True
    assert node_env["img"][0]["id"] == "lease-i"


def test_asr_yield_stops_new_then_15s_release_and_rejects_adopt(node_env):
    _asr_entry("lease-a", users=1)
    imagehub._node_apply_yield_leases([
        {"lease_id": "lease-a", "epoch": 1, "domain": "ASR",
         "server_id": "srv-71", "group_id": _gid("ASR", (0,)),
         "gpus": [0], "yield_to": "OCR/mineru"}])
    ea = imagehub._asr_group_snapshot("lease-a")
    assert ea["yielding"] is True and ea["accepting"] is False
    assert ea["stopping"] is False and ea["releasing"] is False
    assert imagehub._node_legacy_placement_blocked("ASR") is True
    # yielding 组拒绝新 adopt 恢复
    draft = {"lease_id": "lease-a", "epoch": 1,
             "expires_at": time.time() + 1800}
    meta = {"placement_id": "plc_new", "model": "qwen3-asr-1.7b",
            "group_id": _gid("ASR", (0,)), "gpus": [0], "workers": 1,
            "mem_budget_mb": 0}
    with imagehub._ASR_GROUPS_LOCK:
        with pytest.raises(imagehub.HTTPException) as exc:
            imagehub._asr_group_install_adopt_locked(
                draft, meta, server_id="srv-71")
    assert exc.value.status_code == 503
    imagehub._asr_group_release_ref("lease-a")
    ea = imagehub._asr_group_snapshot("lease-a")
    t0 = ea["idle_since"]
    assert imagehub._asr_idle_release_sweep(now=t0 + 14.9) == 0
    assert node_env["asr"] == []
    assert imagehub._asr_idle_release_sweep(now=t0 + 15.1) == 1
    assert imagehub._asr_group_snapshot("lease-a")["releasing"] is True
    assert node_env["asr"][0]["id"] == "lease-a"


def test_heartbeat_once_applies_yield_leases_before_release_idle(monkeypatch, node_env):
    _tts_entry("lease-h", users=1)
    monkeypatch.setattr(imagehub, "_asr_rearm_releasing_groups", lambda: 0)
    monkeypatch.setattr(imagehub, "_img_groups_converge_config", lambda: 0)
    monkeypatch.setattr(imagehub, "_tts_groups_converge_config", lambda: 0)
    monkeypatch.setattr(imagehub, "_node_domain_observation",
                        lambda deadline=None, clock=None: [{"domain": "TTS"}])
    responses = {"TTS": {"ok": True, "release_idle": True,
                         "yield_leases": [
                             {"lease_id": "lease-h", "epoch": 1,
                              "domain": "TTS", "server_id": "srv-71",
                              "group_id": _gid("TTS", (0,)), "gpus": [0],
                              "yield_to": "OCR/mineru"}]}}

    def fake_post(path, payload, timeout=15):
        return copy.deepcopy(responses.get(payload.get("domain"), {"ok": True}))

    monkeypatch.setattr(imagehub, "_center_lease_post", fake_post)
    calls = []
    monkeypatch.setattr(imagehub, "_tts_release_idle_cached_groups",
                        lambda: calls.append("release_idle") or 0)
    imagehub._cluster_heartbeat_once()
    e = imagehub._tts_group_snapshot(lease_id="lease-h")
    assert e["yielding"] is True and e["accepting"] is False
    # release_idle 旧回调仍被调用，但实际函数会跳过 yielding 组（上面断言状态）
    assert calls == ["release_idle"]


def test_center_adopt_guard_blocks_low_priority_but_allows_mineru(center_env):
    tts = _acquire("srv-71", "TTS", (0,), wait_s=0, group_id="grp-tts")
    _set_pw(center_env, [
        {"placement_id": "plc_g", "domain": "OCR", "model": "mineru",
         "input_servers": None}])
    low = {"server_id": "srv-71", "domain": "TTS", "model": "cosyvoice3",
           "gpus": [0], "group_id": "grp-tts"}
    high = {"server_id": "srv-71", "domain": "OCR", "model": "mineru",
            "gpus": [0], "group_id": "mineru-gpu-0"}
    assert imagehub._priority_adopt_guard(low, tts) != ""
    assert imagehub._priority_adopt_guard(high, tts) == ""
    # 排除 71 服务器的高优先级 waiter 不应触发 71 让路/保留
    _set_pw(center_env, [
        {"placement_id": "plc_ex", "domain": "OCR", "model": "mineru",
         "input_servers": None, "exclude": [["srv-71", None]]}])
    assert imagehub._priority_adopt_guard(low, tts) == ""
    assert _yields_snapshot() == {}


def test_stale_waiter_snapshot_version_cannot_clear_reservation(center_env):
    tts = _acquire("srv-71", "TTS", (0,), wait_s=0, group_id="grp-tts")
    _set_pw(center_env, [
        {"placement_id": "plc_v", "domain": "OCR", "model": "mineru",
         "input_servers": None}])
    assert ("srv-71", 0) in _reservations_snapshot()
    # 旧版本快照（低版本号）不得覆盖新 reservation/yield
    with imagehub._cluster_cv:
        imagehub._priority_recompute_yields_locked(
            placement_waiters={"version": 0, "waiters": []})
    assert ("srv-71", 0) in _reservations_snapshot()
    assert ("srv-71", 0) in _yields_snapshot()
    assert _reservations_snapshot()


def test_missing_yield_leases_field_keeps_node_yield_state(monkeypatch, node_env):
    _tts_entry("lease-keep", users=1)
    imagehub._node_apply_yield_leases([
        {"lease_id": "lease-keep", "epoch": 1, "domain": "TTS",
         "server_id": "srv-71", "yield_to": "OCR/mineru"}])
    assert imagehub._tts_group_snapshot("lease-keep")["yielding"] is True
    monkeypatch.setattr(imagehub, "_asr_rearm_releasing_groups", lambda: 0)
    monkeypatch.setattr(imagehub, "_img_groups_converge_config", lambda: 0)
    monkeypatch.setattr(imagehub, "_tts_groups_converge_config", lambda: 0)
    monkeypatch.setattr(imagehub, "_node_domain_observation",
                        lambda deadline=None, clock=None: [{"domain": "TTS"}])
    monkeypatch.setattr(imagehub, "_center_lease_post",
                        lambda path, payload, timeout=15: {"ok": True})
    imagehub._cluster_heartbeat_once()
    e = imagehub._tts_group_snapshot("lease-keep")
    assert e["yielding"] is True and e["accepting"] is False


def test_pending_yield_applies_to_newly_constructed_group(node_env):
    imagehub._node_apply_yield_leases([
        {"lease_id": "lease-new", "epoch": 1, "domain": "TTS",
         "server_id": "srv-71", "yield_to": "OCR/mineru"}])
    _tts_entry("lease-new", users=1)
    e = imagehub._tts_group_snapshot("lease-new")
    assert e["yielding"] is True and e["accepting"] is False


def test_node_cross_domain_legacy_blocked_when_any_group_yielding(node_env):
    _img_entry("lease-i", domain="IMG", users=1)
    _tts_entry("lease-t", users=0)
    imagehub._node_apply_yield_leases([
        {"lease_id": "lease-i", "epoch": 1, "domain": "IMG",
         "server_id": "srv-71", "yield_to": "OCR/mineru"}])
    assert imagehub._node_legacy_placement_blocked("TTS") is True


def test_default_priority_rule_is_71_gpu0_mineru():
    rule = imagehub._GPU_PRIORITY_RULES[("srv-d314847b", 0)]
    assert rule["domain"] == "OCR"
    assert "mineru" in rule["models"]
    assert rule["to"] == "OCR/mineru"


def test_priority_reset_state_resets_published_version(monkeypatch):
    old_mgr = imagehub._placement_manager_instance
    old_ver = imagehub._cluster_priority_pw_version
    old_pw = copy.deepcopy(imagehub._cluster_priority_pw)
    old_y = copy.deepcopy(imagehub._cluster_priority_yields)
    old_r = set(imagehub._cluster_priority_reservations)
    try:
        monkeypatch.setattr(imagehub, "_placement_manager_instance", None)
        imagehub._cluster_priority_pw_version = 42
        imagehub._cluster_placement_reset_state()
        assert imagehub._cluster_priority_pw_version == -1
        assert imagehub._cluster_priority_pw == []
        assert imagehub._cluster_priority_yields == {}
        assert imagehub._cluster_priority_reservations == set()
    finally:
        imagehub._placement_manager_instance = old_mgr
        imagehub._cluster_priority_pw_version = old_ver
        imagehub._cluster_priority_pw[:] = old_pw
        imagehub._cluster_priority_yields.clear()
        imagehub._cluster_priority_yields.update(old_y)
        imagehub._cluster_priority_reservations.clear()
        imagehub._cluster_priority_reservations.update(old_r)


def test_adopt_guard_allows_already_adopted_idempotent_retry(center_env):
    tts = _acquire("srv-71", "TTS", (0,), wait_s=0, group_id="grp-tts")
    _set_pw(center_env, [
        {"placement_id": "plc_idem", "domain": "OCR", "model": "mineru",
         "input_servers": None}])
    low = {"server_id": "srv-71", "domain": "TTS", "model": "cosyvoice3",
           "gpus": [0], "group_id": "grp-tts", "adopted": True}
    fresh = dict(low, adopted=False)
    assert imagehub._priority_adopt_guard(fresh, tts) != ""
    assert imagehub._priority_adopt_guard(low, tts) == ""


def test_published_waiter_snapshot_used_without_manager_lock(monkeypatch):
    calls = []

    class _FakeMgr:
        def published_waiter_snapshot(self):
            calls.append("published")
            return {"version": 7, "waiters": [
                {"placement_id": "plc_p", "domain": "OCR",
                 "model": "mineru", "input_servers": None,
                 "exclude": []}]}

        def waiter_snapshot(self):  # 不应被调用
            raise AssertionError("waiter_snapshot under cluster lock")

    monkeypatch.setattr(imagehub, "_placement_manager_instance", _FakeMgr())
    snap = imagehub._priority_placement_waiters_snapshot()
    assert calls == ["published"]
    assert snap["version"] == 7 and snap["waiters"][0]["model"] == "mineru"


def test_legacy_tts_yield_blocks_reuse_and_releases_after_15s(monkeypatch, node_env):
    old_legacy = copy.deepcopy(imagehub._TTS_LEASE)
    try:
        with imagehub._TTS_LEASE_CV:
            imagehub._TTS_LEASE.update(
                id="lease-leg", epoch=3, expires=time.time() + 1800,
                users=1, releasing=False, release_token="",
                yielding=False, yielding_to=None, idle_since=None)
        imagehub._node_apply_yield_leases([
            {"lease_id": "lease-leg", "epoch": 3, "domain": "TTS",
             "server_id": "srv-71", "yield_to": "OCR/mineru"}])
        assert imagehub._TTS_LEASE["yielding"] is True
        assert imagehub._node_legacy_placement_blocked("TTS") is True
        imagehub._tts_lease_put("lease-leg:3")
        assert imagehub._TTS_LEASE["releasing"] is False
        assert isinstance(imagehub._TTS_LEASE["idle_since"], float)
        t0 = imagehub._TTS_LEASE["idle_since"]
        assert imagehub._tts_idle_release_sweep(now=t0 + 14.9) == 0
        assert imagehub._TTS_LEASE["releasing"] is False
        assert imagehub._tts_idle_release_sweep(now=t0 + 15.1) == 1
        assert imagehub._TTS_LEASE["releasing"] is True
        assert imagehub._TTS_LEASE["release_token"] == "lease-leg:3"
    finally:
        imagehub._TTS_LEASE.clear()
        imagehub._TTS_LEASE.update(old_legacy)


def test_legacy_tts_local_reuse_rejected_while_yielding(monkeypatch, node_env):
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_LEASE.update(
            id="lease-leg2", epoch=4, expires=time.time() + 1800,
            users=0, releasing=False, release_token="",
            yielding=True, yielding_to="OCR/mineru", idle_since=None)
    # 本地缓存命中分支必须因 yielding 拒绝复用，不进入中心 acquire
    got = imagehub._tts_lease_acquire(wait_s=0)
    # wait_s=0 会被夹紧到 30s；这里仅验证不会返回本地缓存 token（会尝试中心并失败）
    assert got == ""


def test_legacy_tts_yield_cleared_before_15s_still_releases_via_sweep(
        monkeypatch, node_env):
    old_legacy = copy.deepcopy(imagehub._TTS_LEASE)
    try:
        with imagehub._TTS_LEASE_CV:
            imagehub._TTS_LEASE.update(
                id="lease-leg3", epoch=5, expires=time.time() + 1800,
                users=1, releasing=False, release_token="",
                yielding=False, yielding_to=None, idle_since=None)
        imagehub._node_apply_yield_leases([
            {"lease_id": "lease-leg3", "epoch": 5, "domain": "TTS",
             "server_id": "srv-71", "yield_to": "OCR/mineru"}])
        imagehub._tts_lease_put("lease-leg3:5")
        t0 = imagehub._TTS_LEASE["idle_since"]
        assert isinstance(t0, float)
        # 15 秒内让路解除：不得永久钉住，已有 idle_since 继续由 sweep 释放
        imagehub._node_apply_yield_leases([])
        assert imagehub._TTS_LEASE["yielding"] is False
        assert imagehub._tts_idle_release_sweep(now=t0 + 14.9) == 0
        assert imagehub._TTS_LEASE["releasing"] is False
        assert imagehub._tts_idle_release_sweep(now=t0 + 15.1) == 1
        assert imagehub._TTS_LEASE["releasing"] is True
        assert imagehub._TTS_LEASE["release_token"] == "lease-leg3:5"
    finally:
        imagehub._TTS_LEASE.clear()
        imagehub._TTS_LEASE.update(old_legacy)
