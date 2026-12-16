"""0.39.83 Task7：TTS 节点 adopt、多租约组生命周期与模型心跳。"""

import copy
import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import pytest

TMP = tempfile.mkdtemp(prefix="imagehub-tts-placement-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import app as imagehub  # noqa: E402
import placement  # noqa: E402
from starlette.requests import Request  # noqa: E402


def _request(headers):
    items = []
    for k, v in headers.items():
        items.append((k.lower().encode(), str(v).encode()))
    scope = {
        "type": "http", "asgi": {"version": "3.0"},
        "http_version": "1.1", "method": "POST", "scheme": "https",
        "path": "/api/tts/speak", "raw_path": b"/api/tts/speak",
        "query_string": b"", "headers": items,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 5569), "session": {},
    }
    return Request(scope, lambda: None)


def _group_id(model, gpus):
    return placement.make_group_id("TTS", model, gpus)


def _placement_headers(model="qwen3-tts", gpus=(0,), workers=1, mem=0,
                       placement_id="plc_task7", request_id="req-1",
                       attempt_id="att-1", group_id=None):
    return {
        "X-Aster-Placement-Id": placement_id,
        "X-Aster-Request-Id": request_id,
        "X-Aster-Attempt-Id": attempt_id,
        "X-Aster-Model": model,
        "X-Aster-Group-Id": group_id or _group_id(model, list(gpus)),
        "X-Aster-Gpus": json.dumps(list(gpus)),
        "X-Aster-Workers": str(workers),
        "X-Aster-Mem-Budget-Mb": str(mem),
    }


def _adopt_response(model="qwen3-tts", gpus=(0,), workers=1, mem=0,
                    lease_id="lease-a", epoch=1, group_id=None):
    return {
        "ok": True, "lease_id": lease_id, "epoch": epoch,
        "server_id": "srv-tts", "domain": "TTS", "model": model,
        "group_id": group_id or _group_id(model, list(gpus)),
        "gpus": sorted(gpus), "workers": workers,
        "mem_budget_mb": mem, "expires_at": time.time() + 1800,
    }


def _fake_proc(pid=5001):
    p = mock.Mock()
    p.pid = pid
    p.poll.return_value = None
    return p


@pytest.fixture(autouse=True)
def tts_env(monkeypatch):
    old_role = imagehub.APP_ROLE
    old_groups = copy.deepcopy(imagehub._TTS_GROUPS)
    old_lease = copy.deepcopy(imagehub._TTS_LEASE)
    old_threads = dict(imagehub._TTS_LEASE_THREAD)
    old_settings = copy.deepcopy(imagehub._settings)
    try:
        old_tts = copy.deepcopy(imagehub._tts)
    except Exception:
        old_tts = dict(imagehub._tts)
    old_workers = list(imagehub.TTS_WORKERS)
    old_sched = imagehub._sched
    imagehub.APP_ROLE = "node"
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS.clear()
        imagehub._TTS_LEASE.update({
            "id": "", "epoch": 0, "expires": 0.0, "users": 0,
            "acquiring": False, "releasing": False, "release_token": "",
        })
        imagehub._TTS_LEASE_THREAD.update({"t": None, "release": None})
    monkeypatch.setattr(imagehub, "_tts_group_start_renewer_locked",
                        lambda _entry=None: None)
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda _entry=None: None)
    yield
    imagehub.APP_ROLE = old_role
    imagehub._sched = old_sched
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS.clear()
        imagehub._TTS_GROUPS.update(old_groups)
        imagehub._TTS_LEASE.clear()
        imagehub._TTS_LEASE.update(old_lease)
        imagehub._TTS_LEASE_THREAD.clear()
        imagehub._TTS_LEASE_THREAD.update(old_threads)
    imagehub._settings.clear()
    imagehub._settings.update(old_settings)
    imagehub._tts.clear()
    imagehub._tts.update(old_tts)
    imagehub.TTS_WORKERS[:] = old_workers


def _configure_model(monkeypatch, model, gpus, workers_map=None, workers=1,
                     cards=1, concurrency=1, enabled=True):
    row = {"enabled": enabled, "gpus": list(gpus), "workers": workers,
           "cards": cards, "concurrency": concurrency}
    if workers_map is not None:
        row["workers_map"] = dict(workers_map)
    tts_models = dict(imagehub._settings.get("tts_models") or {})
    tts_models[model] = row
    monkeypatch.setitem(imagehub._settings, "tts_models", tts_models)
    local_domains = dict(imagehub._settings.get("local_domains") or {})
    local_domains["TTS"] = True
    monkeypatch.setitem(imagehub._settings, "local_domains", local_domains)


def _patch_center_adopt(monkeypatch, response, calls=None, acquire_fail=True):
    def center(path, payload, timeout=15):
        if calls is not None:
            calls.append((path, copy.deepcopy(payload)))
        if path.endswith("/acquire"):
            if acquire_fail:
                raise AssertionError("placement request must not acquire(default)")
            return {"ok": True}
        if path.endswith("/adopt"):
            if isinstance(response, Exception):
                raise response
            return copy.deepcopy(response)
        if path.endswith("/release") or path.endswith("/renew"):
            return {"ok": True}
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)


# ---------------------------------------------------------------------------
# 1. placement 请求只 adopt，不 acquire(default)；旧节点无能力不被选中
# ---------------------------------------------------------------------------

def test_placement_header_adopts_only_and_never_acquires_default(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    calls = []
    _patch_center_adopt(monkeypatch, _adopt_response(), calls)
    ctx = imagehub._tts_adopt_placement(
        _request(_placement_headers()), "qwen3-tts")
    assert ctx is not None
    assert ctx["token"] == "lease-a:1"
    assert [p for p, _ in calls] == ["/api/cluster/lease/adopt"]
    payload = calls[0][1]
    assert payload == {
        "placement_id": "plc_task7", "request_id": "req-1",
        "attempt_id": "att-1", "domain": "TTS", "model": "qwen3-tts",
        "group_id": _group_id("qwen3-tts", [0]), "gpus": [0],
        "workers": 1, "mem_budget_mb": 0,
    }
    entry = imagehub._tts_group_snapshot(lease_id="lease-a")
    assert entry["group_id"] == _group_id("qwen3-tts", [0])
    assert entry["users"] == 1
    assert entry["model"] == "qwen3-tts"
    assert entry["gpus"] == [0]


def test_malformed_placement_header_is_not_admitted_without_acquire(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    calls = []
    _patch_center_adopt(monkeypatch, _adopt_response(), calls)
    hdr = _placement_headers()
    hdr.pop("X-Aster-Group-Id")
    with pytest.raises(imagehub._TTSNotAdmitted) as ei:
        imagehub._tts_adopt_placement(_request(hdr), "qwen3-tts")
    exc = ei.value
    assert exc.status_code == 400
    assert exc.placement_id == "plc_task7"
    assert calls == []  # 未 adopt，更不会 acquire
    body = imagehub._tts_not_admitted_body(exc)
    assert body == {"error": "not_admitted", "executed": False,
                    "placement_id": "plc_task7"}


def test_adopt_shape_mismatch_rejected_before_execution_no_acquire(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=2)
    calls = []
    # 配置 cards=2 只有一个双卡组；请求假 shape/group 必须被拒
    bad_gid = _group_id("qwen3-tts", [0])
    hdr = _placement_headers(gpus=(0,), workers=1, group_id=bad_gid)
    _patch_center_adopt(monkeypatch, _adopt_response(
        gpus=(0,), workers=1, group_id=bad_gid), calls)
    with pytest.raises(imagehub._TTSNotAdmitted) as ei:
        imagehub._tts_adopt_placement(_request(hdr), "qwen3-tts")
    assert ei.value.status_code == 400
    assert calls == []


def test_adopt_400_maps_to_not_admitted_and_never_executes(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    import urllib.error
    err = urllib.error.HTTPError(
        "https://center/api/cluster/lease/adopt", 400, "bad shape", {}, None)
    calls = []
    _patch_center_adopt(monkeypatch, err, calls)
    with pytest.raises(imagehub._TTSNotAdmitted) as ei:
        imagehub._tts_adopt_placement(
            _request(_placement_headers()), "qwen3-tts")
    assert ei.value.status_code == 400
    assert [p for p, _ in calls] == ["/api/cluster/lease/adopt"]
    assert imagehub._tts_group_snapshot(lease_id="lease-a") is None


def test_legacy_request_without_placement_still_uses_acquisition(monkeypatch):
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_tts_lease_start_renewer_locked",
                        lambda: None)
    calls = []

    def center(path, payload, timeout=15):
        calls.append(path)
        return {"lease_id": "legacy-1", "epoch": 1,
                "expires_at": time.time() + 300}

    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    ctx = imagehub._tts_adopt_placement(_request({}), "qwen3-tts")
    assert ctx is None
    assert imagehub._tts_lease_acquire(30) == "legacy-1:1"
    assert "/api/cluster/lease/acquire" in calls


# ---------------------------------------------------------------------------
# 2. 按 lease_id/group_id 管理并发引用；禁止单全局串组；同组重授予保留 users
# ---------------------------------------------------------------------------

def _install_via_adopt(monkeypatch, model, gpus, workers, lease_id, epoch,
                       placement_id, request_id="req-1", attempt_id="att-1",
                       mem=0, group_id=None):
    calls = []
    resp = _adopt_response(model=model, gpus=gpus, workers=workers, mem=mem,
                           lease_id=lease_id, epoch=epoch, group_id=group_id)
    _patch_center_adopt(monkeypatch, resp, calls)
    ctx = imagehub._tts_adopt_placement(
        _request(_placement_headers(model=model, gpus=gpus, workers=workers,
                                    mem=mem, placement_id=placement_id,
                                    request_id=request_id,
                                    attempt_id=attempt_id,
                                    group_id=group_id)),
        model)
    return ctx, calls


def test_groups_are_isolated_by_lease_and_group_not_single_global_lease(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0, 1],
                     {"0": 1, "1": 1}, 2, cards=1)
    _configure_model(monkeypatch, "cosyvoice3", [0, 1],
                     {"0": 1, "1": 1}, 2, cards=1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0},
                         {"port": 5571, "gpu": 1}])
    ctx_a, _ = _install_via_adopt(
        monkeypatch, "qwen3-tts", [0], 1, "lease-a", 1, "plc_a",
        request_id="req-a", attempt_id="att-a")
    ctx_b, _ = _install_via_adopt(
        monkeypatch, "qwen3-tts", [1], 1, "lease-b", 2, "plc_b",
        request_id="req-b", attempt_id="att-b")
    assert ctx_a["token"] == "lease-a:1"
    assert ctx_b["token"] == "lease-b:2"
    a = imagehub._tts_group_snapshot(lease_id="lease-a")
    b = imagehub._tts_group_snapshot(lease_id="lease-b")
    assert a["group_id"] == _group_id("qwen3-tts", [0])
    assert b["group_id"] == _group_id("qwen3-tts", [1])
    assert a["users"] == 1 and b["users"] == 1
    # 全局 legacy lease 未被串写
    assert imagehub._TTS_LEASE["id"] == ""
    # put A 不影响 B；且组不按请求释放
    with mock.patch.object(imagehub, "_tts_group_start_release_retry") as rel:
        imagehub._tts_lease_put(ctx_a["token"])
    a = imagehub._tts_group_snapshot(lease_id="lease-a")
    b = imagehub._tts_group_snapshot(lease_id="lease-b")
    assert a["users"] == 0
    assert a["releasing"] is False
    assert a["stopping"] is False
    assert b["users"] == 1
    assert b["releasing"] is False
    rel.assert_not_called()


def test_same_group_regrant_preserves_users_and_is_idempotent(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    calls = []
    resp = _adopt_response(lease_id="lease-a", epoch=1)
    _patch_center_adopt(monkeypatch, resp, calls)
    ctx1 = imagehub._tts_adopt_placement(
        _request(_placement_headers(placement_id="plc_1", request_id="req-1",
                                    attempt_id="att-1")), "qwen3-tts")
    ctx2 = imagehub._tts_adopt_placement(
        _request(_placement_headers(placement_id="plc_2", request_id="req-2",
                                    attempt_id="att-2")), "qwen3-tts")
    assert ctx1["token"] == ctx2["token"] == "lease-a:1"
    entry = imagehub._tts_group_snapshot(lease_id="lease-a")
    assert entry["users"] == 2
    # 同一组只保留一个 entry，不新建第二个 lease/group 账本
    assert len(imagehub._TTS_GROUPS) == 1
    with mock.patch.object(imagehub, "_tts_group_start_release_retry") as rel:
        imagehub._tts_lease_put("lease-a:1")
    assert imagehub._tts_group_snapshot(lease_id="lease-a")["users"] == 1
    assert imagehub._tts_group_snapshot(lease_id="lease-a")["releasing"] is False
    rel.assert_not_called()
    imagehub._tts_lease_put("lease-a:1")
    entry = imagehub._tts_group_snapshot(lease_id="lease-a")
    assert entry["users"] == 0
    assert entry["releasing"] is False
    # 组不因最后一个请求结束而释放
    rel.assert_not_called()


# ---------------------------------------------------------------------------
# 3. 迟到 grant / 短超时 / 同 token unblock / release 重试不回归；不按请求释放
# ---------------------------------------------------------------------------

def test_short_timeout_acquire_returns_empty_without_touching_groups(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    ctx, _ = _install_via_adopt(monkeypatch, "qwen3-tts", [0], 1,
                                "lease-g", 3, "plc_g")
    imagehub._tts_lease_put(ctx["token"])
    entry_before = copy.deepcopy(imagehub._tts_group_snapshot(lease_id="lease-g"))

    monkeypatch.setattr(imagehub, "_tts_lease_start_renewer_locked",
                        lambda: None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post",
                        lambda path, payload, timeout=15: (_ for _ in ()).throw(
                            TimeoutError("short timeout")))
    clock = {"t": 1000.0}
    monkeypatch.setattr(imagehub.time, "time", lambda: clock["t"])

    def advance(sec):
        clock["t"] += max(1.0, float(sec))
    monkeypatch.setattr(imagehub.time, "sleep", advance)
    tok = imagehub._tts_lease_acquire(30)
    assert tok == ""
    assert imagehub._tts_group_snapshot(lease_id="lease-g") == entry_before


def test_late_grant_for_legacy_does_not_overwrite_or_string_cross_groups(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    ctx, _ = _install_via_adopt(monkeypatch, "qwen3-tts", [0], 1,
                                "lease-g", 3, "plc_g")
    # 模拟 legacy 迟到 grant 被拒绝安装并释放；组账本不受影响
    import urllib.error
    monkeypatch.setattr(imagehub, "_tts_lease_start_renewer_locked",
                        lambda: None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    released = []

    real_time = time.time
    revoked = {"v": False}

    def center(path, payload, timeout=15):
        if path.endswith("/acquire"):
            revoked["v"] = True
            with imagehub._TTS_LEASE_CV:
                imagehub._TTS_LEASE.update(
                    releasing=True, release_token="legacy-old:1")
            return {"lease_id": "lease-late", "epoch": 9,
                    "expires_at": real_time() + 300}
        if path.endswith("/release"):
            released.append((payload["lease_id"], payload["epoch"]))
            raise ConnectionError("lost")
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    monkeypatch.setattr(imagehub, "_TTS_LEASE_THREAD",
                        {"t": None, "release": None})
    late_thread = mock.Mock()
    late_thread.is_alive.return_value = False
    monkeypatch.setattr(imagehub.threading, "Thread",
                        lambda *a, **k: late_thread)
    monkeypatch.setattr(
        imagehub.time, "time",
        lambda: real_time() + (100000.0 if revoked["v"] else 0.0))
    monkeypatch.setattr(imagehub.time, "sleep", lambda _s: None)
    imagehub._TTS_LEASE.update(id="", epoch=0, expires=0.0, users=0,
                               releasing=False, release_token="")
    assert imagehub._tts_lease_acquire(30) == ""
    assert ("lease-late", 9) in released
    assert imagehub._TTS_LEASE.get("late_releases") == {
        "lease-late:9": ("lease-late", 9)}
    entry = imagehub._tts_group_snapshot(lease_id="lease-g")
    assert entry["id"] == "lease-g" and entry["users"] == 1
    assert entry["releasing"] is False


def _install_gateway_group(monkeypatch, model="cosyvoice3", gpus=(0, 1)):
    _configure_model(monkeypatch, model, list(gpus),
                     {str(g): 1 for g in gpus}, len(gpus), cards=len(gpus),
                     concurrency=1)
    ctx, _ = _install_via_adopt(
        monkeypatch, model, list(gpus), len(gpus),
        "lease-gw", 5, "plc_gw")
    # 简化：释放测试以整个双卡组为单位（workers=2）
    return ctx


def test_group_release_waits_idle_then_unload_verify_and_release_whole_group(
        monkeypatch):
    ctx = _install_gateway_group(monkeypatch, "cosyvoice3", (0, 1))
    token = ctx["token"]
    imagehub._tts_lease_put(token)
    entry = imagehub._tts_group_snapshot(lease_id="lease-gw")
    gid = entry["group_id"]
    # 标记组繁忙（active>0）：只停止新放置，不卸载/不 release
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lease-gw"]["active"] = 1
    with mock.patch.object(imagehub, "_tts_stop") as stop, \
            mock.patch.object(imagehub, "_tts_gateway_json") as gw, \
            mock.patch.object(imagehub, "_center_lease_post") as center:
        started = imagehub._tts_group_request_release(gid)
        assert started is False
        stop.assert_not_called()
        gw.assert_not_called()
        center.assert_not_called()
    entry = imagehub._tts_group_snapshot(lease_id="lease-gw")
    assert entry["stopping"] is True
    assert entry["accepting"] is False
    assert entry["releasing"] is True
    # 停止新放置：同组再次 adopt 被拒
    with pytest.raises(imagehub._TTSNotAdmitted) as ei:
        imagehub._tts_adopt_placement(
            _request(_placement_headers(
                model="cosyvoice3", gpus=(0, 1), workers=2,
                placement_id="plc_new")), "cosyvoice3")
    assert ei.value.status_code in (400, 409, 503)

    # 空闲后：先核验卸载，再中心整组 release，再同 token unblock
    seen = []

    def gw_json(path, method="GET", timeout=10, payload=None):
        seen.append((path, copy.deepcopy(payload) if payload else None))
        if path.startswith("/api/queue"):
            return {"targets": {"cosyvoice3": {"active": 0,
                                               "waiting": 0}},
                    "loading_total": 0}
        if path == "/health" or path.startswith("/health?"):
            return {"ok": True, "resident": None,
                    "workers": {"cosyvoice3": 0}, "loading_total": 0,
                    "hard_release_budget_s": 120,
                    "hold_state": "held", "hold_generation": 1,
                    "blocked": {"cosyvoice3": True}}
        if path == "/api/unload":
            return {"ok": True, "hold": True, "blocked": True,
                    "hold_token": payload["hold_token"],
                    "generation": 1, "skipped": []}
        if path == "/api/unblock":
            return {"ok": True}
        raise AssertionError(path)

    center_calls = []
    monkeypatch.setattr(imagehub, "_center_lease_post",
                        lambda path, payload, timeout=15: (
                            center_calls.append((path, copy.deepcopy(payload)))
                            or {"ok": True}))
    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json)
    monkeypatch.setattr(imagehub, "_tts_gpu_release_verified", lambda _e: True)
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lease-gw"]["active"] = 0
    assert imagehub._tts_group_release_current("lease-gw", 5) is True
    release_calls = [c for c in center_calls if c[0].endswith("/release")]
    assert release_calls == [("/api/cluster/lease/release",
                              {"lease_id": "lease-gw", "epoch": 5,
                               "domain": "TTS"})]
    reloads = [p for p, _ in seen if p == "/api/unload"]
    assert len(reloads) == 1
    unload_payload = dict(seen)["/api/unload"]
    assert unload_payload["hard"] is True and unload_payload["hold"] is True
    assert unload_payload["model"] == "cosyvoice3"
    assert unload_payload["group_id"] == gid
    assert unload_payload["gpus"] == [0, 1]
    assert unload_payload["workers"] == 2
    # 同 token unblock，且没有以 gpus 做部分 release
    assert [p for p, _ in seen if p == "/api/unblock"] == ["/api/unblock"]
    assert imagehub._tts_group_snapshot(lease_id="lease-gw") is None


def test_group_release_retry_keeps_same_hold_token_and_unblock_only_retry(
        monkeypatch):
    ctx = _install_gateway_group(monkeypatch, "cosyvoice3", (0, 1))
    imagehub._tts_lease_put(ctx["token"])
    entry = imagehub._tts_group_snapshot(lease_id="lease-gw")
    gid = entry["group_id"]
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lease-gw"].update(
            stopping=True, accepting=False, releasing=True,
            release_token="lease-gw:5")
    tokens = []
    unloads = []
    unblocks = []
    releases = []
    state = {"unblock_fail": True}

    def gw_json(path, method="GET", timeout=10, payload=None):
        if path.startswith("/api/queue"):
            return {"targets": {"cosyvoice3": {"active": 0,
                                               "waiting": 0}},
                    "loading_total": 0}
        if path == "/health" or path.startswith("/health?"):
            return {"ok": True, "resident": None,
                    "workers": {"cosyvoice3": 0}, "loading_total": 0,
                    "hard_release_budget_s": 120,
                    "hold_state": "held", "hold_generation": 1,
                    "blocked": {"cosyvoice3": True}}
        if path == "/api/unload":
            unloads.append(copy.deepcopy(payload))
            tokens.append(payload["hold_token"])
            return {"ok": True, "hold": True, "blocked": True,
                    "hold_token": payload["hold_token"],
                    "generation": 1, "skipped": []}
        if path == "/api/unblock":
            unblocks.append(copy.deepcopy(payload))
            if state["unblock_fail"]:
                state["unblock_fail"] = False
                raise RuntimeError("lost unblock response")
            return {"ok": True, "hold_token": payload["hold_token"]}
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json)
    monkeypatch.setattr(imagehub, "_tts_gpu_release_verified",
                        lambda _e: True)
    monkeypatch.setattr(imagehub, "_center_lease_post",
                        lambda path, payload, timeout=15: (
                            releases.append((path, copy.deepcopy(payload)))
                            or {"ok": True}))
    # 第一次释放：unload + 中心 release 成功，但 unblock 响应丢失 -> 未完成
    assert imagehub._tts_group_release_current("lease-gw", 5) is False
    # 重试：只重试同 token unblock，不再次 hard unload / 中心 release
    assert imagehub._tts_group_release_current("lease-gw", 5) is True
    assert len(unloads) == 1
    assert len(releases) == 1
    assert releases[0][0].endswith("/release")
    assert "gpus" not in releases[0][1]
    # 第二次 unblock 使用相同 token 并完成清理
    assert len(unblocks) == 2
    assert unblocks[0]["hold_token"] == unblocks[1]["hold_token"] == tokens[0]
    assert imagehub._tts_group_snapshot(lease_id="lease-gw") is None


def test_group_release_verification_failure_retries_without_center_release(
        monkeypatch):
    ctx = _install_gateway_group(monkeypatch, "cosyvoice3", (0, 1))
    imagehub._tts_lease_put(ctx["token"])
    gid = imagehub._tts_group_snapshot(lease_id="lease-gw")["group_id"]
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lease-gw"].update(
            stopping=True, accepting=False, releasing=True,
            release_token="lease-gw:5")
    verify = {"ok": False}
    center_calls = []
    unloads = []

    def gw_json(path, method="GET", timeout=10, payload=None):
        if path.startswith("/api/queue"):
            return {"targets": {"cosyvoice3": {"active": 0,
                                               "waiting": 0}},
                    "loading_total": 0}
        if path == "/health" or path.startswith("/health?"):
            return {"ok": True, "resident": None,
                    "workers": {"cosyvoice3": 0}, "loading_total": 0,
                    "hard_release_budget_s": 120,
                    "hold_state": "held", "hold_generation": 1,
                    "blocked": {"cosyvoice3": True}}
        if path == "/api/unload":
            unloads.append(copy.deepcopy(payload))
            return {"ok": True, "hold": True, "blocked": True,
                    "hold_token": payload["hold_token"],
                    "generation": 1, "skipped": []}
        if path == "/api/unblock":
            return {"ok": True}
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json)
    monkeypatch.setattr(imagehub, "_center_lease_post",
                        lambda path, payload, timeout=15: (
                            center_calls.append((path, payload)) or {"ok": True}))
    monkeypatch.setattr(imagehub, "_tts_gpu_release_verified",
                        lambda _e: verify["ok"])
    assert imagehub._tts_group_release_current("lease-gw", 5) is False
    assert not [c for c in center_calls if c[0].endswith("/release")]
    first_token = unloads[0]["hold_token"]
    assert imagehub._tts_group_snapshot(lease_id="lease-gw")["hold_token"] == first_token
    verify["ok"] = True
    assert imagehub._tts_group_release_current("lease-gw", 5) is True
    # 重试沿用同 token
    assert all(u["hold_token"] == first_token for u in unloads)
    assert len([c for c in center_calls if c[0].endswith("/release")]) == 1


def test_request_put_never_releases_persistent_group(monkeypatch):
    ctx = _install_gateway_group(monkeypatch, "cosyvoice3", (0, 1))
    with mock.patch.object(imagehub, "_tts_group_start_release_retry") as rel, \
            mock.patch.object(imagehub, "_center_lease_post") as center:
        imagehub._tts_lease_put(ctx["token"])
    rel.assert_not_called()
    center.assert_not_called()
    entry = imagehub._tts_group_snapshot(lease_id="lease-gw")
    assert entry is not None and entry["releasing"] is False


# ---------------------------------------------------------------------------
# 4. voice_id 位置、worker/actual_gpus/模型心跳；真实 worker 绑定到组卡
# ---------------------------------------------------------------------------

def _fake_event_snapshot():
    return {"targets": {}, "hot": None, "loading": {}, "loading_total": 0,
            "groups": []}


def test_tts_models_heartbeat_reports_real_workers_actual_gpus_and_caps(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "cosyvoice3", [0, 1],
                     {"0": 1, "1": 1}, 2, cards=1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    proc = _fake_proc(7001)
    monkeypatch.setitem(
        imagehub._tts.setdefault("workers", {}), 5570,
        {"proc": proc, "pid": proc.pid, "state": "ready", "error": None,
         "gpu": 0, "adopted": [], "adopt_scan_unknown": False})
    monkeypatch.setitem(imagehub._tts, "state", "ready")
    # 安装 qwen 组并给它真实 active/queue 活动登记
    ctx, _ = _install_via_adopt(
        monkeypatch, "qwen3-tts", [0], 1, "lease-q", 1, "plc_q")
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lease-q"].update(
            active=1, pending=2,
            waiting_since={"w1": time.monotonic() - 3.0,
                           "w2": time.monotonic() - 1.0})
    gid_c0 = _group_id("cosyvoice3", [0])
    gid_c1 = _group_id("cosyvoice3", [1])
    gateway_snap = {
        "targets": {"cosyvoice3": {"active": 2, "waiting": 0,
                                    "oldest_wait_s": 0.0}},
        "hot": "cosyvoice3", "loading": {}, "loading_total": 0,
        "groups": [
            {"model": "cosyvoice3", "group_id": gid_c0, "gpus": [0],
             "workers": 1, "actual_gpus": [0], "loaded": True,
             "active": 1, "queue": 0, "oldest_wait_s": 1.5,
             "available": True, "placement_adopt": 1,
             "center_placement": 1},
            {"model": "cosyvoice3", "group_id": gid_c1, "gpus": [1],
             "workers": 1, "actual_gpus": [1], "loaded": True,
             "active": 1, "queue": 1, "oldest_wait_s": 2.5,
             "available": True, "placement_adopt": 1,
             "center_placement": 1},
        ],
    }
    entries = imagehub._node_obs_tts_models(gateway_snap)
    by = {(e["model"], e["group_id"]): e for e in entries}
    q = by[("qwen3-tts", _group_id("qwen3-tts", [0]))]
    assert q["workers"] == 1
    assert q["actual_gpus"] == [0]
    assert q["loaded"] is True
    assert q["active"] == 1 and q["queue"] == 2
    assert 2.0 <= q["oldest_wait_s"] <= 5.0
    assert q["available"] is True
    assert (q["placement_adopt"], q["center_placement"]) == (1, 1)
    c0 = by[("cosyvoice3", gid_c0)]
    c1 = by[("cosyvoice3", gid_c1)]
    assert c0["actual_gpus"] == [0] and c1["actual_gpus"] == [1]
    assert c0["workers"] == 1 and c1["workers"] == 1
    assert c0["loaded"] is True and c1["loaded"] is True
    assert c0["active"] == 1 and c0["queue"] == 0
    assert c1["active"] == 1 and c1["queue"] == 1
    assert c0["placement_adopt"] == 1 and c0["center_placement"] == 1
    # 每个元素都能通过中心 §12.4 严格解析（不伪造字段）
    for e in entries:
        parsed = placement.parse_model_heartbeat(e)
        assert parsed is not None, e


def test_heartbeat_domain_observation_attaches_models_array(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    monkeypatch.setitem(imagehub._tts, "state", "stopped")
    with imagehub._cond:
        imagehub._tts.update({"state": "stopped", "active": 0,
                              "pending": 0, "error": None})
    monkeypatch.setattr(imagehub, "_sched", None)
    monkeypatch.setattr(imagehub, "_node_sched_targets", lambda: {})
    monkeypatch.setattr(imagehub, "_node_obs_enabled_img_vid_domains",
                        lambda: set())
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                        lambda timeout=2.0: None)
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: _fake_event_snapshot())
    monkeypatch.setattr(imagehub, "_gateway_health_snapshot",
                        lambda base_url, timeout: None)
    monkeypatch.setattr(imagehub, "_cluster_hb_warn", lambda msg: None)
    obs = {x["domain"]: x for x in imagehub._node_domain_observation()}
    assert "TTS" in obs
    models = obs["TTS"]["models"]
    assert len(models) == 1
    m = models[0]
    assert m["model"] == "qwen3-tts"
    assert m["actual_gpus"] == []
    assert m["loaded"] is False
    assert m["active"] == 0 and m["queue"] == 0
    assert m["available"] is True
    assert (m["placement_adopt"], m["center_placement"]) == (1, 1)
    assert placement.parse_model_heartbeat(m) is not None


def test_legacy_node_without_models_capability_not_selected_for_tts(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    obs = {"domain": "TTS", "lease_id": "", "epoch": 0, "active_jobs": 0,
           "queue_depth": 0, "loaded_models": [], "gpu_usage": {},
           "oldest_wait_s": 0.0}
    hb = imagehub._cluster_hb_payload(obs)
    assert hb["models"] == []
    cand = {
        "server_id": "srv-tts", "domain": "TTS", "model": "qwen3-tts",
        "group_id": _group_id("qwen3-tts", [0]), "gpus": [0],
        "capacity": 1, "effective_workers": 1, "remaining_capacity": 1,
        "hot": False, "active": 0, "queue": 0, "oldest_wait_s": 0.0,
        "workers": 1, "available": True, "loaded": False,
        "actual_gpus": [], "placement_adopt": 1, "center_placement": 1,
        "updated": 1000.0, "server_enabled": True, "domain_enabled": True,
        "model_enabled": True, "drain": False, "agent_online": True,
        "token_ok": True, "reserved_gpus": [], "data_allowed": True,
    }
    old_style = dict(cand)
    old_style.pop("placement_adopt")
    old_style.pop("center_placement")
    assert placement.filter_candidates([old_style], 1000.0) == []
    no_model = dict(cand)
    # 新节点心跳必须完整并通过候选过滤
    assert len(placement.filter_candidates([cand], 1000.0)) == 1


def test_voice_id_location_is_hard_constraint_for_tts_candidates():
    gid0 = _group_id("cosyvoice3", [0])
    base = {
        "domain": "TTS", "model": "cosyvoice3", "group_id": gid0,
        "gpus": [0], "capacity": 1, "effective_workers": 1,
        "remaining_capacity": 1, "hot": False, "active": 0, "queue": 0,
        "oldest_wait_s": 0.0, "workers": 1, "available": True,
        "loaded": False, "actual_gpus": [], "placement_adopt": 1,
        "center_placement": 1, "updated": 1000.0, "server_enabled": True,
        "domain_enabled": True, "model_enabled": True, "drain": False,
        "agent_online": True, "token_ok": True, "reserved_gpus": [],
        "data_allowed": True,
    }
    cands = [dict(base, server_id="srv-a"), dict(base, server_id="srv-b")]
    got = placement.filter_candidates(cands, 1000.0, input_servers=["srv-b"])
    assert [c["server_id"] for c in got] == ["srv-b"]
    assert placement.filter_candidates(cands, 1000.0,
                                       input_servers=set()) == []


def test_group_worker_binding_starts_only_group_gpu_with_real_env(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0, 1],
                     {"0": 1, "1": 1}, 2, cards=1)
    workers = [{"port": 5570, "gpu": 0}, {"port": 5571, "gpu": 1}]
    monkeypatch.setattr(imagehub, "TTS_WORKERS", workers)
    ctx, _ = _install_via_adopt(
        monkeypatch, "qwen3-tts", [1], 1, "lease-g1", 1, "plc_g1")
    entry = imagehub._tts_group_snapshot(lease_id="lease-g1")
    assert [w["port"] for w in entry["worker_specs"]] == [5571]
    assert entry["worker_specs"][0]["gpu"] == 1
    # 真实启动该组 worker：只拉起端口 5571，环境 CUDA_VISIBLE_DEVICES=1
    launched = {}
    proc = _fake_proc(8801)

    def fake_popen(cmd, **kwargs):
        launched["cmd"] = cmd
        launched["env"] = dict(kwargs.get("env") or {})
        idx = cmd.index("--port") + 1
        launched["port"] = int(cmd[idx])
        return proc

    real_exists = os.path.exists
    monkeypatch.setattr(imagehub.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(imagehub.os.path, "exists",
                        lambda p: True if "qwen-tts" in str(p) else real_exists(p))
    monkeypatch.setattr(imagehub.os.path, "isdir", lambda p: True)
    monkeypatch.setattr(imagehub, "_pid_on_port_strict",
                        lambda port: proc.pid if (launched and port == 5571) else None)
    monkeypatch.setattr(
        imagehub, "_tts_json",
        lambda path, timeout=2, port=None: (
            {"ok": True, "state": "ready"} if launched and port == 5571 else None))
    with mock.patch.dict(imagehub._tts, {"workers": {
            5570: {"proc": None, "pid": None, "state": "stopped",
                   "error": None},
            5571: {"proc": None, "pid": None, "state": "stopped",
                   "error": None}},
            "state": "stopped", "error": None}, clear=False):
        ok = imagehub._tts_start(timeout=5, specs=entry["worker_specs"])
        assert ok is True
        assert launched["port"] == 5571
        assert launched["env"]["CUDA_VISIBLE_DEVICES"] == "1"
        # 其他组（GPU0）的 worker 没有被这个组启动
        assert imagehub._tts["workers"][5570]["state"] == "stopped"
        assert imagehub._tts["workers"][5571]["state"] == "ready"
        assert imagehub._tts["workers"][5571].get("gpu") == 1


def test_tts_gpu_release_verification_checks_worker_processes(monkeypatch):
    entry = {"model": "qwen3-tts", "gpus": [0], "group_id": "g",
             "worker_specs": [{"port": 5570, "gpu": 0}],
             "workers": 1}
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    # 无 nvidia-smi/无残留 TTS 计算进程 -> 通过
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [])
    assert imagehub._tts_gpu_release_verified(entry) is True
    # 组 GPU 上仍有 TTS worker 进程 -> 拒绝释放
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(9001, 0)])
    monkeypatch.setattr(imagehub, "_read_proc_argv",
                        lambda pid: ["python", "-m", "tts_service.app"])
    assert imagehub._tts_gpu_release_verified(entry) is False
    # 其他 GPU 上的 TTS 进程不影响本组（但仍按组卡核验）
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(9002, 1)])
    assert imagehub._tts_gpu_release_verified(entry) is True


# ---------------------------------------------------------------------------
# 5. HTTP 入口接线：携带 placement 的请求走 adopt/组租约，不触发 acquire(default)
# ---------------------------------------------------------------------------

def test_tts_speak_endpoint_uses_adopted_group(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    calls = []
    _patch_center_adopt(monkeypatch, _adopt_response(
        gpus=(1,), workers=1, lease_id="lease-s", epoch=2), calls)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    seen = {}

    def fake_generation(call, weight=1, gateway_dispatched=False, group=None,
                        group_token=""):
        seen.update(group=group, token=group_token,
                    ports=[w["port"] for w in group["worker_specs"]])
        return 200, b"RIFF....WAVE", "audio/wav"

    monkeypatch.setattr(imagehub, "_tts_generation", fake_generation)
    req = imagehub.TTSSpeakReq(
        variant="custom", text="你好", language="Chinese", speaker="Vivian")
    hdr = _placement_headers(model="qwen3-tts", gpus=(1,), workers=1,
                             placement_id="plc_speak")
    resp = imagehub.api_tts_speak(req, _request(hdr))
    assert resp.status_code == 200
    assert seen["token"] == "lease-s:2"
    assert seen["group"]["group_id"] == _group_id("qwen3-tts", [1])
    assert seen["ports"] == [5571]
    assert [p for p, _ in calls] == ["/api/cluster/lease/adopt"]


def test_tts_gw_endpoint_forwards_group_binding_and_keeps_group_alive(
        monkeypatch):
    import asyncio
    _configure_model(monkeypatch, "cosyvoice3", [1],
                     {"1": 1}, 1)
    calls = []
    _patch_center_adopt(monkeypatch, _adopt_response(
        model="cosyvoice3", gpus=(1,), workers=1, lease_id="lease-gw1",
        epoch=3), calls)
    monkeypatch.setattr(imagehub, "_gw_caller",
                        lambda request: {"name": "admin", "role": "admin"})
    monkeypatch.setattr(
        imagehub, "_tts_lease_acquire",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("placement must not acquire(default)")))
    sent = {}

    class Resp:
        status = 200
        headers = type("H", (), {"items": lambda self: [
            ("Content-Type", "audio/wav")]})()

        def read(self, n=None):
            return b"RIFFwav"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_open(req, timeout=None):
        sent["headers"] = {k.lower(): v for k, v in req.header_items()}
        sent["body"] = req.data
        return Resp()

    monkeypatch.setattr(imagehub._AGENT_OPENER, "open", fake_open)
    body = json.dumps({"model": "cosyvoice3", "text": "hi"}).encode()
    hdr = _placement_headers(model="cosyvoice3", gpus=(1,), workers=1,
                             placement_id="plc_gw1")
    hdr["X-Api-Key"] = "key"

    async def _recv():
        return {"type": "http.request", "body": body, "more_body": False}

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "https",
        "path": "/api/tts/gw/api/speak", "raw_path": b"/api/tts/gw/api/speak",
        "query_string": b"", "headers": [
            (k.lower().encode(), str(v).encode()) for k, v in hdr.items()
        ], "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 5569),
        "session": {},
    }
    req = Request(scope, _recv)
    resp = asyncio.run(imagehub.api_tts_gw("api/speak", req))
    assert resp.status_code == 200
    assert sent["headers"]["x-aster-group-id"] == _group_id("cosyvoice3", [1])
    assert sent["headers"]["x-aster-model"] == "cosyvoice3"
    assert sent["headers"]["x-aster-gpus"] == "1"
    assert sent["headers"]["x-aster-workers"] == "1"
    assert sent["body"] == body
    entry = imagehub._tts_group_snapshot(lease_id="lease-gw1")
    assert entry is not None
    assert entry["users"] == 0 and entry["active"] == 0
    assert entry["releasing"] is False
    # 只有 adopt 请求；请求结束不释放组
    assert [p for p, _ in calls] == ["/api/cluster/lease/adopt"]


def test_qwen_local_group_release_stops_only_group_worker_and_verifies(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0, 1],
                     {"0": 1, "1": 1}, 2, cards=1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0},
                         {"port": 5571, "gpu": 1}])
    ctx, _ = _install_via_adopt(
        monkeypatch, "qwen3-tts", [1], 1, "lease-q1", 4, "plc_q1")
    imagehub._tts_lease_put(ctx["token"])
    gid = imagehub._tts_group_snapshot(lease_id="lease-q1")["group_id"]
    assert imagehub._tts_group_request_release(gid) is True
    center_calls = []
    stopped = []
    verified = []

    monkeypatch.setattr(imagehub, "_center_lease_post",
                        lambda path, payload, timeout=15: (
                            center_calls.append((path, copy.deepcopy(payload)))
                            or {"ok": True}))
    monkeypatch.setattr(
        imagehub, "_tts_stop",
        lambda *a, **k: stopped.append((a, k)))
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    monkeypatch.setattr(
        imagehub, "_tts_gpu_release_verified",
        lambda entry: verified.append(entry["group_id"]) or True)
    monkeypatch.setattr(
        imagehub, "_tts_gateway_json",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("qwen local group release must not call gateway")))
    assert imagehub._tts_group_release_current("lease-q1", 4) is True
    assert len(stopped) == 1
    specs = stopped[0][1].get("specs")
    assert [w["port"] for w in specs] == [5571]
    assert [w["gpu"] for w in specs] == [1]
    assert verified == [gid]
    assert center_calls == [("/api/cluster/lease/release",
                             {"lease_id": "lease-q1", "epoch": 4,
                              "domain": "TTS"})]
    assert imagehub._tts_group_snapshot(lease_id="lease-q1") is None


def test_center_tts_candidates_consume_model_heartbeat_and_voice_location(
        monkeypatch):
    model_cfg = {"qwen3-tts": {
        "enabled": True, "gpus": [0, 1],
        "workers": 1, "workers_map": {"0": 1, "1": 1},
        "cards": 1, "concurrency": 1}}
    server = {
        "id": "srv-tts", "enabled": True, "drain": False,
        "reserved_gpus": [],
        "domains": {"TTS": {"enabled": True, "models": model_cfg}},
    }
    _configure_model(monkeypatch, "qwen3-tts", [0, 1],
                     {"0": 1, "1": 1}, 2, cards=1, concurrency=1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0},
                         {"port": 5571, "gpu": 1}])
    heartbeat_models = imagehub._node_obs_tts_models(
        {"targets": {}, "hot": None, "loading": {}, "loading_total": 0,
         "groups": []})
    assert len(heartbeat_models) == 2
    now = 1000.0
    monkeypatch.setattr(imagehub, "_cluster_server_entries",
                        lambda: [("srv-tts", copy.deepcopy(server))])
    monkeypatch.setattr(imagehub, "_cluster_candidate_agent_ready",
                        lambda sid, cfg: (True, True))
    monkeypatch.setattr(imagehub, "_cluster_free_gpus",
                        lambda sid, need=None: [0, 1])
    monkeypatch.setattr(imagehub, "_cluster_leases", {})
    monkeypatch.setattr(imagehub, "_cluster_status", {
        ("srv-tts", "TTS"): {
            "server_id": "srv-tts", "domain": "TTS",
            "updated": now, "models": heartbeat_models,
        }
    })
    cands = imagehub._cluster_placement_candidates(
        "TTS", "qwen3-tts", now=now + 1.0)
    assert {c["server_id"] for c in cands} == {"srv-tts"}
    assert {tuple(c["gpus"]) for c in cands} == {(0,), (1,)}
    assert all(c["placement_adopt"] == 1 and c["center_placement"] == 1
               for c in cands)
    # voice_id 位置硬约束：只允许持有音色的节点；未知位置返回空等待
    assert imagehub._cluster_placement_candidates(
        "TTS", "qwen3-tts", now=now + 1.0,
        input_servers=["srv-tts"])
    assert imagehub._cluster_placement_candidates(
        "TTS", "qwen3-tts", now=now + 1.0,
        input_servers=["srv-other"]) == []
    assert imagehub._cluster_placement_candidates(
        "TTS", "qwen3-tts", now=now + 1.0,
        input_servers=set()) == []
    # 旧节点心跳不带 models（或能力缺失）不被选中
    monkeypatch.setitem(
        imagehub._cluster_status[("srv-tts", "TTS")], "models", [])
    assert imagehub._cluster_placement_candidates(
        "TTS", "qwen3-tts", now=now + 1.0) == []
