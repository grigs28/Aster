"""0.39.83 Task7：TTS 节点 adopt、多租约组生命周期与模型心跳。"""

import contextlib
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

# autouse fixture 会把释放重试入口替换成 no-op；Task7b 的用例需要真实
# 启动重试线程，故在模块导入时（fixture 生效前）保存原始函数。
_REAL_START_RELEASE_RETRY = imagehub._tts_group_start_release_retry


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
    return placement.make_group_id("TTS", gpus)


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
    # Task7b：组后台线程/stop event 按 store key 登记，必须与组账本同隔离，
    # 否则用例间残留会让“精确键集合”断言失真。
    old_group_threads = dict(imagehub._TTS_GROUP_THREADS)
    old_group_stop = dict(imagehub._TTS_GROUP_STOP)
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
        imagehub._TTS_GROUP_THREADS.clear()
        imagehub._TTS_GROUP_STOP.clear()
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
        imagehub._TTS_GROUP_THREADS.clear()
        imagehub._TTS_GROUP_THREADS.update(old_group_threads)
        imagehub._TTS_GROUP_STOP.clear()
        imagehub._TTS_GROUP_STOP.update(old_group_stop)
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


def _simulate_group_release_completion(monkeypatch):
    """测试用：请求结束触发释放重试时立即移除账本（模拟释放完成）。"""
    def fake(entry=None):
        if not isinstance(entry, dict):
            return
        with imagehub._TTS_LEASE_CV:
            key = imagehub._tts_group_key(entry)
            cur = imagehub._TTS_GROUPS.get(key)
            if (cur is not None
                    and cur.get("release_token")
                    == f"{entry.get('id')}:{int(entry.get('epoch') or 0)}"):
                imagehub._TTS_GROUPS.pop(key, None)
                imagehub._TTS_GROUP_THREADS.pop(key, None)
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry", fake)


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
    # 0.39.96：同模型/组保留缓存，users==0 不自动卸载释放
    assert a["releasing"] is False
    assert a["stopping"] is False
    assert a["accepting"] is True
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
    with mock.patch.object(imagehub, "_tts_group_start_release_retry") as rel2:
        imagehub._tts_lease_put("lease-a:1")
    entry = imagehub._tts_group_snapshot(lease_id="lease-a")
    assert entry["users"] == 0
    assert entry["releasing"] is False and entry["stopping"] is False
    rel2.assert_not_called()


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
    # Task10：同域已存在 placement 组租约/持卡时，无组头 legacy 请求必须被拒绝，
    # 不得绕过组 hold 走旧 acquire(default)；组账本保持不变。
    assert imagehub._tts_lease_acquire(30) == ""
    assert revoked["v"] is False
    assert ("lease-late", 9) not in released
    entry = imagehub._tts_group_snapshot(lease_id="lease-g")
    assert entry["id"] == "lease-g" and entry["users"] == 1
    assert entry["releasing"] is False
    # 组释放移除账本后，legacy 迟到 grant 仍不得覆盖/串组且会被安全释放
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS.clear()
    assert imagehub._tts_lease_acquire(30) == ""
    assert ("lease-late", 9) in released
    assert imagehub._TTS_LEASE.get("late_releases") == {
        "lease-late:9": ("lease-late", 9)}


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
    # 停止新放置：同组再次 adopt 被拒（adopt 已成功后为普通错误）
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._tts_adopt_placement(
            _request(_placement_headers(
                model="cosyvoice3", gpus=(0, 1), workers=2,
                placement_id="plc_new")), "cosyvoice3")
    assert not isinstance(ei.value, imagehub._TTSNotAdmitted)
    assert ei.value.status_code in (409, 503)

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


def test_request_put_triggers_main_group_release(monkeypatch):
    ctx = _install_gateway_group(monkeypatch, "cosyvoice3", (0, 1))
    with mock.patch.object(imagehub, "_tts_group_start_release_retry") as rel, \
            mock.patch.object(imagehub, "_center_lease_post") as center:
        imagehub._tts_lease_put(ctx["token"])
    rel.assert_not_called()
    center.assert_not_called()
    entry = imagehub._tts_group_snapshot(lease_id="lease-gw")
    assert entry is not None
    assert entry["users"] == 0
    assert entry["accepting"] is True
    assert entry["stopping"] is False and entry["releasing"] is False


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
    monkeypatch.setattr(imagehub, "_asr_gateway_unload",
                        lambda *a, **k: True)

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
    assert [p for p, _ in calls if p.endswith("/adopt")] == [
        "/api/cluster/lease/adopt"]
    # N2：音频结果同时按 placement 注册中心对象（kind=audio）
    assert any(p.endswith("/objects/register") for p, _ in calls)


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
    # 0.39.96：请求结束保留组/缓存，等待域切换再释放
    assert entry["releasing"] is False and entry["stopping"] is False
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
    gid_paths = []

    def gw_json(path, method="GET", timeout=10, payload=None):
        gid_paths.append(path if method == "GET" else (path, payload))
        if path.startswith("/api/queue"):
            return {"targets": {"qwen3-tts": {"active": 0, "waiting": 0}},
                    "loading_total": 0}
        if path == "/health" or path.startswith("/health?"):
            return {"ok": True, "resident": None,
                    "workers": {"qwen3-tts": 0}, "loading_total": 0,
                    "hard_release_budget_s": 120,
                    "hold_state": "held", "hold_generation": 1,
                    "blocked": {"qwen3-tts": True}}
        if path == "/api/unload":
            return {"ok": True, "hold": True, "blocked": True,
                    "hold_token": payload["hold_token"],
                    "generation": 1, "skipped": []}
        if path == "/api/unblock":
            return {"ok": True}
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json)
    assert imagehub._tts_group_release_current("lease-q1", 4) is True
    unload_payloads = [p for p in gid_paths
                       if isinstance(p, tuple) and p[0] == "/api/unload"]
    assert len(unload_payloads) == 1
    assert unload_payloads[0][1]["model"] == "qwen3-tts"
    assert unload_payloads[0][1]["gpus"] == [1]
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


# ---------------------------------------------------------------------------
# Task7 fix round1 RED：review C1/I1-I6/Minor
# ---------------------------------------------------------------------------

def test_qwen_binding_plan_explicit_config_disabled_worker0_reserved_rejected(
        monkeypatch):
    # 显式 disabled 行不得走 legacy fallback
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1,
                     enabled=False)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    calls = []
    _patch_center_adopt(monkeypatch, _adopt_response(), calls)
    with pytest.raises(imagehub._TTSNotAdmitted) as ei:
        imagehub._tts_adopt_placement(
            _request(_placement_headers()), "qwen3-tts")
    assert ei.value.status_code == 400 and calls == []

    # 显式 worker=0 行不得 fallback
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 0}, 0,
                     concurrency=1, enabled=True)
    with pytest.raises(imagehub._TTSNotAdmitted) as ei:
        imagehub._tts_adopt_placement(
            _request(_placement_headers()), "qwen3-tts")
    assert ei.value.status_code == 400 and calls == []

    # 显式配置命中 reserved_gpus 不得 fallback
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    monkeypatch.setitem(imagehub._settings, "reserved_gpus", [1])
    hdr = _placement_headers(gpus=(1,), workers=1)
    _patch_center_adopt(monkeypatch, _adopt_response(
        gpus=(1,), workers=1), calls)
    with pytest.raises(imagehub._TTSNotAdmitted) as ei:
        imagehub._tts_adopt_placement(_request(hdr), "qwen3-tts")
    assert ei.value.status_code == 400 and calls == []

    # 旧部署模型行确实缺失：允许 legacy TTS_WORKERS 绑定（但仍排除 reserved）
    tts_models = dict(imagehub._settings.get("tts_models") or {})
    tts_models.pop("qwen3-tts", None)
    monkeypatch.setitem(imagehub._settings, "tts_models", tts_models)
    with pytest.raises(imagehub._TTSNotAdmitted):
        imagehub._tts_adopt_placement(_request(hdr), "qwen3-tts")
    monkeypatch.setitem(imagehub._settings, "reserved_gpus", [])
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    ctx = imagehub._tts_adopt_placement(_request(hdr), "qwen3-tts")
    assert ctx["entry"]["worker_specs"][0]["port"] == 5571


def test_tts_start_popen_failure_stops_only_target_specs(monkeypatch):
    a = {"port": 5571, "gpu": 1}
    b = {"port": 5570, "gpu": 0}
    real_exists = os.path.exists
    monkeypatch.setattr(imagehub, "TTS_WORKERS", [b, a])
    monkeypatch.setattr(
        imagehub.os.path, "exists",
        lambda p: True if "qwen-tts" in str(p) else real_exists(p))
    monkeypatch.setattr(imagehub.os.path, "isdir", lambda p: True)
    monkeypatch.setattr(imagehub, "_asr_gateway_unload",
                        lambda *a, **k: True)
    monkeypatch.setattr(
        imagehub.subprocess, "Popen",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("spawn boom")))
    stops = []
    monkeypatch.setattr(
        imagehub, "_tts_stop",
        lambda *args, **kwargs: stops.append((args, kwargs)))
    workers = {
        5570: {"proc": _fake_proc(100), "pid": 100, "state": "ready",
               "error": None, "gpu": 0},
        5571: {"proc": None, "pid": None, "state": "stopped",
               "error": None},
    }
    with mock.patch.dict(imagehub._tts, {
            "workers": workers, "state": "ready", "error": None}, clear=False):
        ok = imagehub._tts_start(timeout=5, specs=[a])
    assert ok is False
    assert len(stops) == 1
    kwargs = stops[0][1]
    assert kwargs.get("specs") == [a]
    assert kwargs.get("reset_error") is False
    assert workers[5570]["state"] == "ready"


def test_gpu_release_verify_unreadable_argv_fails_closed(monkeypatch):
    entry = {"model": "qwen3-tts", "gpus": [0], "group_id": "g",
             "worker_specs": [], "workers": 1}
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(9001, 0)])
    monkeypatch.setattr(imagehub, "_read_proc_argv", lambda pid: [])
    assert imagehub._tts_gpu_release_verified(entry) is False
    # 同卡常驻的其它域/外部服务进程（如 OCR/PA）不阻塞本域 TTS 组释放
    monkeypatch.setattr(imagehub, "_read_proc_argv",
                        lambda pid: ["python", "other_service.py"])
    assert imagehub._tts_gpu_release_verified(entry) is True
    # 仅其它 GPU 有进程不影响本组核验
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(9002, 1)])
    assert imagehub._tts_gpu_release_verified(entry) is True
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(9001, 0)])
    monkeypatch.setattr(imagehub, "_read_proc_argv",
                        lambda pid: ["python", "-m", "tts_multi.workers.moss"])
    assert imagehub._tts_gpu_release_verified(entry) is False


def test_group_release_finish_clears_threads_and_signals_stop(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    ctx, _ = _install_via_adopt(monkeypatch, "qwen3-tts", [0], 1,
                                "lease-th", 1, "plc_th")
    lid = "lease-th"
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS[lid].update(
            stopping=True, accepting=False, releasing=True,
            release_token="lease-th:1")
        ev = threading.Event()
        imagehub._TTS_GROUP_STOP[lid] = ev
        imagehub._TTS_GROUP_THREADS[lid] = {
            "renew": mock.Mock(), "release": mock.Mock()}
    imagehub._tts_group_finish_release(lid, 1)
    assert ev.is_set()
    assert lid not in imagehub._TTS_GROUP_STOP
    assert lid not in imagehub._TTS_GROUP_THREADS


def test_adopt_network_failure_is_not_not_admitted(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))

    def boom(path, payload, timeout=15):
        raise ConnectionError("response lost")

    monkeypatch.setattr(imagehub, "_center_lease_post", boom)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._tts_adopt_placement(
            _request(_placement_headers()), "qwen3-tts")
    assert not isinstance(ei.value, imagehub._TTSNotAdmitted)
    assert ei.value.status_code == 503


def test_adopt_post_center_conflict_not_not_admitted_and_entry_preserved(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    ctx, _ = _install_via_adopt(monkeypatch, "qwen3-tts", [0], 1,
                                "lease-a", 1, "plc_a")
    calls = []
    resp = _adopt_response(model="qwen3-tts", gpus=(0,), workers=1,
                           lease_id="lease-b", epoch=2)
    _patch_center_adopt(monkeypatch, resp, calls)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._tts_adopt_placement(
            _request(_placement_headers(placement_id="plc_b",
                                        request_id="req-b",
                                        attempt_id="att-b")),
            "qwen3-tts")
    assert not isinstance(ei.value, imagehub._TTSNotAdmitted)
    entry = imagehub._tts_group_snapshot(lease_id="lease-a")
    assert entry is not None and entry["users"] == 1
    orphan = imagehub._tts_group_snapshot(lease_id="lease-b")
    assert orphan is not None
    assert orphan["users"] == 0 and orphan["stopping"] is True
    assert orphan["releasing"] is True and orphan["accepting"] is False


def test_adopt_post_center_bad_shape_preserves_stopping_entry(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    calls = []
    resp = _adopt_response(lease_id="lease-bad", epoch=3)
    resp["workers"] = 9  # center 已返回成功但形状不匹配
    _patch_center_adopt(monkeypatch, resp, calls)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._tts_adopt_placement(
            _request(_placement_headers(placement_id="plc_bad")),
            "qwen3-tts")
    assert not isinstance(ei.value, imagehub._TTSNotAdmitted)
    entry = imagehub._tts_group_snapshot(lease_id="lease-bad")
    assert entry is not None
    assert entry["accepting"] is False and entry["stopping"] is True
    assert entry["releasing"] is True
    assert entry["users"] == 0


def _trusted_internal_headers(model="qwen3-tts", gpus=(0,), workers=1,
                              mem=0):
    h = {
        "X-Aster-Model": model,
        "X-Aster-Group-Id": _group_id(model, list(gpus)),
        "X-Aster-Gpus": json.dumps(list(gpus)),
        "X-Aster-Workers": str(workers),
        "X-Aster-Mem-Budget-Mb": str(mem),
        "X-Node-Token": "node-tok",
        "X-TTS-Gateway-Dispatched": "1",
        "X-TTS-Gateway-Key": "gw-key",
    }
    return h


def test_internal_qwen_callback_resolves_group_without_acquire(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0, 1],
                     {"0": 1, "1": 1}, 2, cards=1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0},
                         {"port": 5571, "gpu": 1}])
    ctx, _ = _install_via_adopt(monkeypatch, "qwen3-tts", [1], 1,
                                "lease-cb", 2, "plc_cb")
    monkeypatch.setattr(imagehub, "NODE_TOKEN", "node-tok")
    monkeypatch.setattr(imagehub, "TTS_DISPATCH_KEY", "gw-key")
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setattr(
        imagehub, "_center_lease_post",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("callback must not adopt/acquire")))
    seen = {}

    def fake_gen(call, weight=1, gateway_dispatched=False, group=None,
                 group_token=""):
        seen.update(group=group, token=group_token,
                    ports=[w["port"] for w in group["worker_specs"]])
        imagehub._tts_lease_put(group_token)
        return 200, b"RIFFwav", "audio/wav"

    monkeypatch.setattr(imagehub, "_tts_generation", fake_gen)
    monkeypatch.setattr(
        imagehub, "_tts_lease_acquire",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("callback must not acquire(default)")))
    req = imagehub.TTSSpeakReq(
        variant="custom", text="你好", language="Chinese", speaker="Vivian")
    hdr = _trusted_internal_headers(gpus=(1,))
    resp = imagehub.api_tts_speak(req, _request(hdr))
    assert resp.status_code == 200
    assert seen["token"] == "lease-cb:2"
    assert seen["group"]["group_id"] == _group_id("qwen3-tts", [1])
    assert seen["ports"] == [5571]
    assert imagehub._tts_group_snapshot(lease_id="lease-cb")["users"] == 1


def test_untrusted_group_headers_rejected_before_legacy_acquire(monkeypatch):
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setattr(
        imagehub, "_tts_lease_acquire",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("untrusted group headers must not acquire")))
    req = imagehub.TTSSpeakReq(
        variant="custom", text="你好", language="Chinese", speaker="Vivian")
    hdr = _trusted_internal_headers()
    hdr.pop("X-Node-Token")
    hdr.pop("X-TTS-Gateway-Key")
    hdr.pop("X-TTS-Gateway-Dispatched")
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub.api_tts_speak(req, _request(hdr))
    assert ei.value.status_code in (400, 403)


def test_internal_preload_group_starts_only_group_without_acquire(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0, 1],
                     {"0": 1, "1": 1}, 2, cards=1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0},
                         {"port": 5571, "gpu": 1}])
    ctx, _ = _install_via_adopt(monkeypatch, "qwen3-tts", [1], 1,
                                "lease-pre", 2, "plc_pre")
    monkeypatch.setattr(imagehub, "NODE_TOKEN", "node-tok")
    monkeypatch.setattr(imagehub, "TTS_DISPATCH_KEY", "gw-key")
    monkeypatch.setattr(imagehub, "_require_admin", lambda r: None)
    monkeypatch.setattr(
        imagehub, "_tts_lease_acquire",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("internal preload must not acquire(default)")))
    begun = []
    ended = []
    monkeypatch.setattr(
        imagehub, "_tts_begin_request",
        lambda timeout=600, group=None: begun.append(group) or True)
    monkeypatch.setattr(
        imagehub, "_tts_end_request",
        lambda group=None: ended.append(group))
    hdr = _trusted_internal_headers(gpus=(1,))
    req = _request(hdr)
    req.scope["path"] = "/api/tts/preload"
    resp = imagehub.api_tts_preload({"model": "qwen3-tts"}, req)
    assert resp["ok"] is True
    assert len(begun) == 1 and begun[0]["group_id"] == _group_id(
        "qwen3-tts", [1])
    assert len(ended) == 1
    assert imagehub._tts_group_snapshot(lease_id="lease-pre")["users"] == 1


def test_internal_unload_group_stops_only_group_specs(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0, 1],
                     {"0": 1, "1": 1}, 2, cards=1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0},
                         {"port": 5571, "gpu": 1}])
    ctx, _ = _install_via_adopt(monkeypatch, "qwen3-tts", [1], 1,
                                "lease-un", 2, "plc_un")
    monkeypatch.setattr(imagehub, "NODE_TOKEN", "node-tok")
    monkeypatch.setattr(imagehub, "TTS_DISPATCH_KEY", "gw-key")
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    stops = []
    monkeypatch.setattr(
        imagehub, "_tts_stop",
        lambda *a, **k: stops.append((a, k)))
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    resp = imagehub.api_tts_unload(_request(
        _trusted_internal_headers(gpus=(1,))))
    assert resp["ok"] is True
    assert len(stops) == 1
    specs = stops[0][1].get("specs")
    assert [w["port"] for w in specs] == [5571]


def test_v1_audio_speech_placement_uses_local_group_generation(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    calls = []
    _patch_center_adopt(monkeypatch, _adopt_response(
        gpus=(1,), workers=1, lease_id="lease-v1", epoch=1), calls)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    seen = {}

    def fake_gen(call, weight=1, gateway_dispatched=False, group=None,
                 group_token=""):
        seen.update(group=group, token=group_token,
                    ports=[w["port"] for w in group["worker_specs"]])
        return 200, b"RIFFwav", "audio/wav"

    monkeypatch.setattr(imagehub, "_tts_generation", fake_gen)
    monkeypatch.setattr(
        imagehub.urllib.request, "urlopen",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("v1 placement must not go through gateway")))
    hdr = _placement_headers(model="qwen3-tts", gpus=(1,), workers=1,
                             placement_id="plc_v1")
    req = imagehub.TTSSpeechReq(
        model="qwen3-tts", input="你好", voice="Vivian", language="Chinese")
    resp = imagehub.v1_audio_speech(req, _request(hdr))
    assert resp.status_code == 200
    assert seen["token"] == "lease-v1:1"
    assert seen["group"]["group_id"] == _group_id("qwen3-tts", [1])
    assert seen["ports"] == [5571]


def test_adapter_speak_placement_adopts_group_and_unload_rejects(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    calls = []
    _patch_center_adopt(monkeypatch, _adopt_response(
        gpus=(1,), workers=1, lease_id="lease-ad", epoch=5), calls)
    monkeypatch.setattr(imagehub, "_require_admin", lambda r: None)
    monkeypatch.setattr(
        imagehub, "_tts_lora_meta",
        lambda aid: {"adapter_id": "a1", "dir": "/tmp", "speaker": "s",
                     "speaker_id": 1, "scale": 0.3, "wrap": "talker"})
    seen = {}

    def fake_gen(call, weight=1, gateway_dispatched=False, group=None,
                 group_token=""):
        seen.update(group=group, token=group_token,
                    ports=[w["port"] for w in group["worker_specs"]])
        return b"RIFFwav"

    monkeypatch.setattr(imagehub, "_tts_generation", fake_gen)
    hdr = _placement_headers(model="qwen3-tts", gpus=(1,), workers=1,
                             placement_id="plc_ad")
    req = imagehub.TTSAdapterSpeakReq(
        adapter_id="a1", text="你好", language="Chinese", max_new_tokens=64)
    resp = imagehub.api_tts_adapter_speak(req, _request(hdr))
    assert resp.status_code == 200
    assert seen["token"] == "lease-ad:5"
    assert seen["ports"] == [5571]
    # R1：adapter/unload 现在支持 placement 组语义（adopt 后仅卸载本组 worker）
    hdr2 = _placement_headers(model="qwen3-tts", gpus=(1,), workers=1,
                              placement_id="plc_ad2")
    calls2 = []
    _patch_center_adopt(monkeypatch, _adopt_response(
        gpus=(1,), workers=1, lease_id="lease-ad", epoch=5), calls2)
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda *a, **k: None)
    out = imagehub.api_tts_adapter_unload(_request(hdr2))
    assert out.get("ok") is True
    assert [p for p, _ in calls2] == ["/api/cluster/lease/adopt"]


def test_tts_gw_placement_supports_whitelisted_paths(monkeypatch):
    import asyncio
    _configure_model(monkeypatch, "cosyvoice3", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "_gw_caller",
                        lambda request: {"name": "admin", "role": "admin"})
    calls = []
    _simulate_group_release_completion(monkeypatch)
    monkeypatch.setattr(imagehub, "_tts_group_prepare_ready", lambda e: True)
    monkeypatch.setattr(imagehub, "_tts_register_voice_object",
                        lambda *a, **k: None)

    class _GWResp:
        status = 200
        headers = {"Content-Type": "application/json"}
        def read(self, n=-1):
            return b'{"ok":true,"id":"v_gw12345678"}'
        def close(self):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    monkeypatch.setattr(imagehub._AGENT_OPENER, "open",
                        lambda *a, **k: _GWResp())
    for idx, (p, body) in enumerate((
            ("api/voices/design",
             b'{"model":"cosyvoice3","description":"d","text":"t"}'),
            ("api/lora/preload",
             b'{"model":"cosyvoice3","adapter_id":"a1"}'),
            ("api/voices/clone", b"")), 1):
        # 0.39.96：同模型/同组请求复用缓存租约组，不再每请求释放重租
        _patch_center_adopt(monkeypatch, _adopt_response(
            model="cosyvoice3", gpus=(0,), workers=1,
            lease_id="lease-gw", epoch=1), calls)
        hdr = _placement_headers(model="cosyvoice3", gpus=(0,), workers=1,
                                 placement_id="plc_" + p.replace("/", "_"))
        headers = [(k.lower().encode(), str(v).encode())
                   for k, v in hdr.items()]
        if body:
            headers.append((b"content-type", b"application/json"))

        async def _recv(b=body):
            return {"type": "http.request", "body": b, "more_body": False}

        scope = {
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": "POST", "scheme": "https",
            "path": "/api/tts/gw/" + p, "raw_path": ("/api/tts/gw/" + p).encode(),
            "query_string": b"", "headers": headers,
            "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 5569),
            "session": {},
        }
        req = Request(scope, _recv)
        resp = asyncio.run(imagehub.api_tts_gw(p, req))
        assert resp.status_code == 200


def test_heartbeat_gateway_missing_groups_not_fabricated(monkeypatch):
    _configure_model(monkeypatch, "cosyvoice3", [0], {"0": 1}, 1)
    entries = imagehub._node_obs_tts_models({
        "targets": {}, "hot": None, "loading": {}, "loading_total": 0,
        "groups": []})
    assert entries == []
    gid = _group_id("cosyvoice3", [0])
    # loaded=true 但 actual_gpus 与组卡不一致：不得上报该组
    bad = {"targets": {}, "hot": "cosyvoice3", "loading": {},
           "loading_total": 0, "groups": [{
               "model": "cosyvoice3", "group_id": gid, "gpus": [0],
               "workers": 1, "actual_gpus": [], "loaded": True,
               "active": 0, "queue": 0, "oldest_wait_s": 0.0,
               "available": True, "placement_adopt": 1,
               "center_placement": 1}]}
    assert imagehub._node_obs_tts_models(bad) == []
    cold = {"targets": {}, "hot": None, "loading": {},
            "loading_total": 0, "groups": [{
                "model": "cosyvoice3", "group_id": gid, "gpus": [0],
                "workers": 1, "actual_gpus": [], "loaded": False,
                "active": 0, "queue": 0, "oldest_wait_s": 0.0,
                "available": True, "placement_adopt": 1,
                "center_placement": 1}]}
    got = imagehub._node_obs_tts_models(cold)
    assert len(got) == 1 and got[0]["loaded"] is False


def test_domain_observation_includes_group_active_pending(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    ctx, _ = _install_via_adopt(monkeypatch, "qwen3-tts", [0], 1,
                                "lease-obs", 1, "plc_obs")
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lease-obs"].update(
            active=2, pending=1,
            waiting_since={"w": time.monotonic() - 3.0})
    monkeypatch.setattr(imagehub, "_node_sched_targets", lambda: {})
    monkeypatch.setattr(imagehub, "_tts_synth_jobs", {})
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: {
                            "targets": {}, "hot": None, "loading": {},
                            "loading_total": 0, "groups": []})
    with imagehub._TTS_OBS_LOCK:
        imagehub._TTS_OBS_WAIT_TIMES.clear()
        imagehub._TTS_OBS.update({"lease_waiters": 0,
                                  "extra_load_active": 0})
    with imagehub._cond:
        imagehub._tts.update({"state": "stopped", "active": 0,
                              "pending": 0})
    out = imagehub._node_obs_tts_payload()
    assert out["active_jobs"] >= 2
    assert out["queue_depth"] >= 1
    assert 2.0 <= out["oldest_wait_s"] <= 5.0


def test_tts_gw_qwen_placement_prepares_group_and_forwards_headers(
        monkeypatch):
    import asyncio
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    calls = []
    _patch_center_adopt(monkeypatch, _adopt_response(
        model="qwen3-tts", gpus=(1,), workers=1, lease_id="lease-gwq",
        epoch=2), calls)
    monkeypatch.setattr(imagehub, "_gw_caller",
                        lambda request: {"name": "admin", "role": "admin"})
    monkeypatch.setattr(
        imagehub, "_tts_lease_acquire",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("must not acquire(default)")))
    prepared = []

    def fake_prepare(entry):
        prepared.append((entry["group_id"], [w["port"]
                                             for w in entry["worker_specs"]]))
        return True

    monkeypatch.setattr(imagehub, "_tts_group_prepare_ready", fake_prepare)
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
    body = json.dumps({"model": "qwen3-tts", "text": "hi"}).encode()
    hdr = _placement_headers(model="qwen3-tts", gpus=(1,), workers=1,
                             placement_id="plc_gwq")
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
    assert prepared == [(_group_id("qwen3-tts", [1]), [5571])]
    h = sent["headers"]
    assert h["x-aster-group-id"] == _group_id("qwen3-tts", [1])
    assert h["x-aster-gpus"] == "1"
    assert h["x-aster-workers"] == "1"
    assert h["x-aster-mem-budget-mb"] == "0"
    entry = imagehub._tts_group_snapshot(lease_id="lease-gwq")
    assert entry["users"] == 0 and entry["active"] == 0
    assert entry["releasing"] is False and entry["stopping"] is False
    assert [p for p, _ in calls] == ["/api/cluster/lease/adopt"]


def test_internal_status_group_reports_only_group_workers(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0, 1],
                     {"0": 1, "1": 1}, 2, cards=1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0},
                         {"port": 5571, "gpu": 1}])
    ctx, _ = _install_via_adopt(monkeypatch, "qwen3-tts", [1], 1,
                                "lease-st", 2, "plc_st")
    monkeypatch.setattr(imagehub, "NODE_TOKEN", "node-tok")
    monkeypatch.setattr(imagehub, "TTS_DISPATCH_KEY", "gw-key")
    ports_seen = []

    def fake_tts_json(path, timeout=5, port=None):
        ports_seen.append(port)
        return {"state": "ready", "active": 1, "pending": 0,
                "models": {"custom": "ready"}}

    monkeypatch.setattr(imagehub, "_tts_json", fake_tts_json)
    def fake_worker(w):
        return {"state": "ready", "proc": None, "pid": None, "error": None}
    monkeypatch.setattr(imagehub, "_tts_worker", fake_worker)
    monkeypatch.setattr(imagehub, "_image_busy", lambda: False)
    req = _request(_trusted_internal_headers(gpus=(1,)))
    req.scope["path"] = "/api/tts/status"
    st = imagehub.api_tts_status(req)
    assert st["loaded"] is True and st["state"] == "ready"
    assert [w["port"] for w in st["workers"]] == [5571]
    assert ports_seen == [5571]
    assert st["group"]["group_id"] == _group_id("qwen3-tts", [1])


def test_internal_adapter_speak_group_callback_no_acquire(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    ctx, _ = _install_via_adopt(monkeypatch, "qwen3-tts", [1], 1,
                                "lease-ias", 2, "plc_ias")
    monkeypatch.setattr(imagehub, "NODE_TOKEN", "node-tok")
    monkeypatch.setattr(imagehub, "TTS_DISPATCH_KEY", "gw-key")
    monkeypatch.setattr(imagehub, "_require_admin", lambda r: None)
    monkeypatch.setattr(
        imagehub, "_tts_lora_meta",
        lambda aid: {"adapter_id": "a1", "dir": "/tmp", "speaker": "s",
                     "speaker_id": 1, "scale": 0.3, "wrap": "talker"})
    monkeypatch.setattr(
        imagehub, "_tts_lease_acquire",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("must not acquire(default)")))
    seen = {}

    def fake_gen(call, weight=1, gateway_dispatched=False, group=None,
                 group_token=""):
        seen.update(group=group, token=group_token,
                    ports=[w["port"] for w in group["worker_specs"]])
        imagehub._tts_lease_put(group_token)
        return b"RIFFwav"

    monkeypatch.setattr(imagehub, "_tts_generation", fake_gen)
    req = imagehub.TTSAdapterSpeakReq(
        adapter_id="a1", text="你好", language="Chinese", max_new_tokens=64)
    resp = imagehub.api_tts_adapter_speak(
        req, _request(_trusted_internal_headers(gpus=(1,))))
    assert resp.status_code == 200
    assert seen["token"] == "lease-ias:2"
    assert seen["ports"] == [5571]
    assert imagehub._tts_group_snapshot(lease_id="lease-ias")["users"] == 1


def test_qwen_gateway_proxy_callback_to_bff_group_e2e(monkeypatch):
    from types import SimpleNamespace
    from tts_multi.workers import qwen3_tts_proxy_worker as pw
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    ctx, _ = _install_via_adopt(monkeypatch, "qwen3-tts", [1], 1,
                                "lease-e2e", 3, "plc_e2e")
    monkeypatch.setattr(imagehub, "NODE_TOKEN", "node-tok")
    monkeypatch.setattr(imagehub, "TTS_DISPATCH_KEY", "gw-key")
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setattr(
        imagehub, "_tts_lease_acquire",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("qwen callback must not acquire(default)")))
    seen = {}

    def fake_gen(call, weight=1, gateway_dispatched=False, group=None,
                 group_token=""):
        seen.update(group=group, token=group_token,
                    ports=[w["port"] for w in group["worker_specs"]],
                    gd=gateway_dispatched)
        imagehub._tts_lease_put(group_token)
        return 200, b"RIFFwav", "audio/wav"

    monkeypatch.setattr(imagehub, "_tts_generation", fake_gen)
    monkeypatch.setattr(pw, "NODE_TOKEN", "node-tok")
    monkeypatch.setattr(pw, "TTS_GATEWAY_KEY", "gw-key")
    monkeypatch.setattr(pw, "USER_KEY", "user-key")
    monkeypatch.setattr(pw, "ADMIN_KEY", "admin-key")
    monkeypatch.setattr(pw, "BFF", "https://127.0.0.1:5569")
    monkeypatch.setattr(pw, "CA", "/tmp/ca.crt")
    captured = {}

    class PwResp:
        status_code = 200
        content = b"RIFFwav"
        text = ""
        headers = {}

    def bridge_post(url, **kw):
        headers = dict(kw.get("headers") or {})
        captured.update(url=url, headers=headers)
        body = json.dumps(kw.get("json") or {}).encode()
        breq = imagehub.TTSSpeakReq(
            variant="custom", text=(kw.get("json") or {}).get("text", ""),
            language=(kw.get("json") or {}).get("language", "Auto"),
            speaker=(kw.get("json") or {}).get("speaker", "Vivian"),
            apikey=(kw.get("json") or {}).get("apikey"))
        async def _recv():
            return {"type": "http.request", "body": body,
                    "more_body": False}
        bff_req = Request({
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": "POST", "scheme": "https",
            "path": "/api/tts/speak", "raw_path": b"/api/tts/speak",
            "query_string": b"",
            "headers": [(k.lower().encode(), str(v).encode())
                        for k, v in headers.items()],
            "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 5569),
            "session": {},
        }, lambda: _async_return({"type": "http.request", "body": body,
                                  "more_body": False}))
        imagehub.api_tts_speak(breq, bff_req)
        return PwResp()

    async def _async_return(val):
        return val

    monkeypatch.setattr(pw.requests, "post", bridge_post)
    hdr = {
        "x-aster-group-id": _group_id("qwen3-tts", [1]),
        "x-aster-model": "qwen3-tts",
        "x-aster-gpus": "1",
        "x-aster-workers": "1",
        "x-aster-mem-budget-mb": "0",
    }
    preq = pw.SpeakReq(text="你好", language="Chinese", speaker="Vivian")
    presp = pw.speak(preq, SimpleNamespace(headers=hdr, method="POST"))
    assert presp.status_code == 200
    assert captured["url"] == pw.BFF + "/api/tts/speak"
    h = {k.lower(): v for k, v in captured["headers"].items()}
    assert h["x-tts-gateway-dispatched"] == "1"
    assert h["x-aster-group-id"] == _group_id("qwen3-tts", [1])
    assert seen["token"] == "lease-e2e:3"
    assert seen["ports"] == [5571]
    assert seen["gd"] is True
    assert imagehub._tts_group_snapshot(lease_id="lease-e2e")["users"] == 1


# ---------------------------------------------------------------------------
# Task7 fix round2 RED：I6 / N1 / N2 / Minor
# ---------------------------------------------------------------------------

def _assert_not_admitted(fn, pid):
    with pytest.raises(imagehub._TTSNotAdmitted) as ei:
        fn()
    exc = ei.value
    assert exc.status_code == 400
    assert exc.placement_id == pid
    assert imagehub._tts_not_admitted_body(exc) == {
        "error": "not_admitted", "executed": False, "placement_id": pid}
    return exc


def test_i6_pre_adopt_invalid_inputs_return_not_admitted(monkeypatch):
    import asyncio
    pid = "plc_i6"
    hdr = _placement_headers(model="qwen3-tts", gpus=(0,), workers=1,
                             placement_id=pid)
    monkeypatch.setattr(imagehub, "_center_lease_post",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("invalid input must reject before adopt")))
    monkeypatch.setattr(imagehub, "_tts_lease_acquire",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("invalid input must not acquire")))
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_require_admin", lambda r: None)
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)

    def _assert_pre_admit(fn, status, needle):
        with pytest.raises(imagehub.HTTPException) as ei:
            fn()
        assert ei.value.status_code == status
        assert needle in str(ei.value.detail)
        assert ei.value.headers.get("X-Aster-Pre-Admit-Rejected") == "1"
    _assert_pre_admit(
        lambda: imagehub.api_tts_speak(
            imagehub.TTSSpeakReq(variant="bad", text="", language="",
                                 speaker=None),
            _request(hdr)), 400, "variant")
    _assert_pre_admit(
        lambda: imagehub.v1_audio_speech(
            imagehub.TTSSpeechReq(input="", voice="Vivian"),
            _request(hdr)), 400, "input 不能为空")
    _assert_pre_admit(
        lambda: imagehub.api_tts_adapter_speak(
            imagehub.TTSAdapterSpeakReq(adapter_id="../bad", text="你好"),
            _request(hdr)), 400, "adapter_id")
    _assert_pre_admit(
        lambda: imagehub.api_tts_clone(
            request=_request(hdr), text="", language="Chinese",
            ref_text="x", ref_audio=None, apikey="k"), 400, "text 不能为空")
    _assert_pre_admit(
        lambda: imagehub.api_tts_design_voice(
            imagehub.TTSDesignReq(model="qwen3-tts", description="",
                                  sample_text="x"),
            _request(hdr)), 400, "description 不能为空")
    _assert_pre_admit(
        lambda: imagehub.api_tts_adapter_load(
            imagehub.TTSAdapterReq(adapter_id="bad"), _request(hdr)),
        404, "adapter")
    _assert_pre_admit(
        lambda: imagehub.api_tts_preload({"model": "bad"}, _request(hdr)),
        400, "模型不存在")

    # /api/tts/gw 非法 JSON / 不支持模型
    monkeypatch.setattr(imagehub, "_gw_caller",
                        lambda request: {"name": "admin", "role": "admin"})

    def gw_call(body, path="api/speak"):
        hd = _placement_headers(model="cosyvoice3", gpus=(0,), workers=1,
                                placement_id=pid)
        raw_hdrs = [(k.lower().encode(), str(v).encode())
                    for k, v in hd.items()]
        raw_hdrs.append((b"content-type", b"application/json"))

        async def _recv():
            return {"type": "http.request", "body": body, "more_body": False}

        scope = {
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": "POST", "scheme": "https",
            "path": "/api/tts/gw/" + path,
            "raw_path": ("/api/tts/gw/" + path).encode(),
            "query_string": b"", "headers": raw_hdrs,
            "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 5569),
            "session": {},
        }
        return asyncio.run(imagehub.api_tts_gw(path, Request(scope, _recv)))

    for body, st, needle in ((b"{bad json", 400, "JSON"),
                             (b'{"model":"nope","text":"hi"}', 400, "model"),
                             (b'{"model":"cosyvoice3","text":""}', 400, "text")):
        with pytest.raises(imagehub.HTTPException) as ei:
            gw_call(body)
        assert ei.value.status_code == st
        assert needle in str(ei.value.detail)


def test_i6_adopt_center_404_409_410_mapped_to_contract_status(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    import urllib.error
    for code in (404, 409, 410):
        def fail(*a, _code=code, **k):
            raise urllib.error.HTTPError("https://center", _code, "x", {}, None)
        monkeypatch.setattr(imagehub, "_center_lease_post", fail)
        with pytest.raises(imagehub._TTSNotAdmitted) as ei:
            imagehub._tts_adopt_placement(
                _request(_placement_headers(placement_id=f"plc_{code}")),
                "qwen3-tts")
        assert ei.value.status_code in (400, 503)
        assert ei.value.status_code not in (404, 409, 410)
        assert ei.value.placement_id == f"plc_{code}"


def test_i6_fastapi_validation_error_with_placement_is_not_admitted(monkeypatch):
    from fastapi.testclient import TestClient
    c = TestClient(imagehub.app)
    hdr = _placement_headers(placement_id="plc_422")
    r = c.post("/v1/audio/speech", headers=hdr,
               json={"input": {"bad": "type"}, "voice": "Vivian"})
    assert r.status_code == 422
    assert "detail" in r.json()
    assert r.headers.get("X-Aster-Pre-Admit-Rejected") == "1"


def test_n1_internal_adapter_load_invalid_adapter_does_not_leak_ref(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    ctx, _ = _install_via_adopt(monkeypatch, "qwen3-tts", [1], 1,
                                "lease-n1", 2, "plc_n1")
    monkeypatch.setattr(imagehub, "NODE_TOKEN", "node-tok")
    monkeypatch.setattr(imagehub, "TTS_DISPATCH_KEY", "gw-key")
    monkeypatch.setattr(imagehub, "_require_admin", lambda r: None)
    monkeypatch.setattr(
        imagehub, "_tts_lease_acquire",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("must not acquire")))
    with pytest.raises(imagehub.HTTPException):
        imagehub.api_tts_adapter_load(
            imagehub.TTSAdapterReq(adapter_id="../bad"),
            _request(_trusted_internal_headers(gpus=(1,))))
    entry = imagehub._tts_group_snapshot(lease_id="lease-n1")
    assert entry["users"] == 1
    assert entry["stopping"] is False and entry["releasing"] is False


def test_n2_install_group_conflict_creates_releasable_orphan(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    ctx, _ = _install_via_adopt(monkeypatch, "qwen3-tts", [0], 1,
                                "lease-old", 1, "plc_old")
    retries = []
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda entry=None: retries.append(entry))
    calls = []
    resp = _adopt_response(model="qwen3-tts", gpus=(0,), workers=1,
                           lease_id="lease-new", epoch=3)
    _patch_center_adopt(monkeypatch, resp, calls)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._tts_adopt_placement(
            _request(_placement_headers(placement_id="plc_new",
                                        request_id="req-new",
                                        attempt_id="att-new")),
            "qwen3-tts")
    assert not isinstance(ei.value, imagehub._TTSNotAdmitted)
    # 原 active 组保留
    old = imagehub._tts_group_snapshot(lease_id="lease-old")
    assert old is not None and old["users"] == 1
    assert old["accepting"] is True and old["stopping"] is False
    # 新 lease 有独立可释放 stopping entry
    orphan = None
    with imagehub._TTS_LEASE_CV:
        for item in imagehub._TTS_GROUPS.values():
            if item.get("id") == "lease-new" and item.get("epoch") == 3:
                orphan = copy.deepcopy(item)
    assert orphan is not None
    assert orphan["users"] == 0
    assert orphan["accepting"] is False
    assert orphan["stopping"] is True and orphan["releasing"] is True
    assert any(e.get("id") == "lease-new" for e in retries)


def test_n2_same_lease_old_epoch_preserved_and_new_epoch_released(
        monkeypatch):
    _configure_model(monkeypatch, "cosyvoice3", [0], {"0": 1}, 1)
    ctx, _ = _install_via_adopt(monkeypatch, "cosyvoice3", [0], 1,
                                "lease-a", 1, "plc_a")
    retries = []
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda entry=None: retries.append(entry))
    calls = []
    resp = _adopt_response(model="cosyvoice3", gpus=(0,), workers=1,
                           lease_id="lease-a", epoch=2)
    _patch_center_adopt(monkeypatch, resp, calls)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._tts_adopt_placement(
            _request(_placement_headers(model="cosyvoice3", gpus=(0,),
                                        workers=1, placement_id="plc_a2",
                                        request_id="req-a2",
                                        attempt_id="att-a2")),
            "cosyvoice3")
    assert not isinstance(ei.value, imagehub._TTSNotAdmitted)
    old = imagehub._tts_group_snapshot(lease_id="lease-a")
    assert old["epoch"] == 1 and old["users"] == 1
    assert old["stopping"] is False
    orphan = None
    with imagehub._TTS_LEASE_CV:
        for item in imagehub._TTS_GROUPS.values():
            if item.get("id") == "lease-a" and item.get("epoch") == 2:
                orphan = copy.deepcopy(item)
    assert orphan is not None and orphan["stopping"] is True
    assert orphan["users"] == 0
    assert any(e.get("epoch") == 2 for e in retries)

    # 释放新 epoch 必须只回收新 lease 记录，保留旧 active 组
    released = []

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
            return {"ok": True, "hold": True, "blocked": True,
                    "hold_token": payload["hold_token"],
                    "generation": 1, "skipped": []}
        if path == "/api/unblock":
            return {"ok": True}
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json)
    monkeypatch.setattr(imagehub, "_tts_gpu_release_verified",
                        lambda _e: True)
    monkeypatch.setattr(
        imagehub, "_center_lease_post",
        lambda path, payload, timeout=15: (
            released.append((path, copy.deepcopy(payload))) or {"ok": True}))
    assert imagehub._tts_group_release_current("lease-a", 2) is True
    assert any(p.endswith("/release") and b["epoch"] == 2
               for p, b in released)
    old2 = imagehub._tts_group_snapshot(lease_id="lease-a")
    assert old2 is not None and old2["epoch"] == 1 and old2["users"] == 1
    with imagehub._TTS_LEASE_CV:
        assert not any(item.get("id") == "lease-a"
                       and item.get("epoch") == 2
                       for item in imagehub._TTS_GROUPS.values())


def test_minor_qwen_heartbeat_loaded_requires_actual_gpus_equal(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0, 1],
                     {"0": 1, "1": 1}, 2, cards=2, concurrency=1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0},
                         {"port": 5571, "gpu": 0}])
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS.clear()
    workers = {}
    for port in (5570, 5571):
        workers[port] = {"proc": _fake_proc(9000 + port), "pid": 9000 + port,
                         "state": "ready", "error": None, "gpu": 0,
                         "adopted": [], "adopt_scan_unknown": False}
    monkeypatch.setitem(imagehub._tts, "workers", workers)
    monkeypatch.setitem(imagehub._tts, "state", "ready")
    entries = imagehub._node_obs_tts_models({
        "targets": {}, "hot": None, "loading": {}, "loading_total": 0,
        "groups": []})
    q = [e for e in entries if e["model"] == "qwen3-tts"]
    assert q
    assert q[0]["actual_gpus"] == [0]
    assert q[0]["gpus"] if "gpus" in q[0] else True
    assert q[0]["loaded"] is False


def test_minor_release_retry_does_not_recreate_stop_event_after_finish(
        monkeypatch):
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS.clear()
        imagehub._TTS_GROUP_STOP.clear()
    # 组已 finish/不存在时，重试线程入口不得重建 stop event
    imagehub._tts_group_release_retry("lease-gone", 9)
    assert "lease-gone" not in imagehub._TTS_GROUP_STOP
    # 已 finish 的组：finish 清理 stop event 后再次 retry 也不重建
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    ctx, _ = _install_via_adopt(monkeypatch, "qwen3-tts", [0], 1,
                                "lease-fin", 1, "plc_fin")
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lease-fin"].update(
            stopping=True, accepting=False, releasing=True,
            release_token="lease-fin:1", users=0)
        imagehub._TTS_GROUP_STOP["lease-fin"] = threading.Event()
    imagehub._tts_group_finish_release("lease-fin", 1)
    assert "lease-fin" not in imagehub._TTS_GROUP_STOP
    imagehub._tts_group_release_retry("lease-fin", 1)
    assert "lease-fin" not in imagehub._TTS_GROUP_STOP


# ---------------------------------------------------------------------------
# Task7b（自动安全审查回补）：孤儿记录幂等 + 清理键贯穿
# ---------------------------------------------------------------------------

def _gated_center(monkeypatch, adopt_resp, gate, releases, gated_epoch=None):
    """中心 mock：adopt 恒返回 adopt_resp；release 记账后返回。

    gated_epoch 给定时，该 epoch 的 release 阻塞在 gate 上，把“孤儿释放
    完成前”的窗口固定住，让重复触发确定性落在窗口内。
    """
    def center(path, payload, timeout=15):
        if path.endswith("/adopt"):
            return copy.deepcopy(adopt_resp)
        if path.endswith("/release"):
            if (gated_epoch is not None
                    and int(payload.get("epoch") or 0) == gated_epoch):
                assert gate.wait(timeout=10), "release gate 未放行"
            releases.append(copy.deepcopy(payload))
            return {"ok": True}
        if path.endswith("/renew"):
            return {"ok": True}
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)


def _gateway_ok_json(path, method="GET", timeout=10, payload=None):
    """整组释放所需的网关应答（cosyvoice3，无本地 worker）。"""
    if path.startswith("/api/queue"):
        return {"targets": {"cosyvoice3": {"active": 0, "waiting": 0}},
                "loading_total": 0}
    if path == "/health" or path.startswith("/health?"):
        return {"ok": True, "resident": None, "workers": {"cosyvoice3": 0},
                "loading_total": 0, "hard_release_budget_s": 120,
                "hold_state": "held", "hold_generation": 1,
                "blocked": {"cosyvoice3": True}}
    if path == "/api/unload":
        return {"ok": True, "hold": True, "blocked": True,
                "hold_token": payload["hold_token"], "generation": 1,
                "skipped": []}
    if path == "/api/unblock":
        return {"ok": True}
    raise AssertionError(path)


def _adopt_new_epoch(monkeypatch, model, lease_id, epoch, pid):
    """再次 adopt（中心返回 lease_id:epoch），返回抛出的 HTTPException。"""
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._tts_adopt_placement(
            _request(_placement_headers(
                model=model, gpus=(0,), workers=1, placement_id=pid,
                request_id=f"req-{pid}", attempt_id=f"att-{pid}")),
            model)
    assert not isinstance(ei.value, imagehub._TTSNotAdmitted)
    return ei.value


def _group_state_keys():
    with imagehub._TTS_LEASE_CV:
        return (set(imagehub._TTS_GROUPS), set(imagehub._TTS_GROUP_THREADS),
                set(imagehub._TTS_GROUP_STOP))


@contextlib.contextmanager
def _joined(gate):
    """无论断言是否通过都放行闸门，并 join 本用例启动的全部组后台线程，
    避免失败用例的 daemon 线程泄漏到后续用例。"""
    try:
        yield
    finally:
        gate.set()
        with imagehub._TTS_LEASE_CV:
            pending = [t for d in imagehub._TTS_GROUP_THREADS.values()
                       for t in d.values()
                       if isinstance(t, threading.Thread)]
        for t in pending:
            t.join(timeout=10)


def test_7b_t1_duplicate_orphan_trigger_keeps_single_record_and_cleans_all(
        monkeypatch):
    _configure_model(monkeypatch, "cosyvoice3", [0], {"0": 1}, 1)
    _install_via_adopt(monkeypatch, "cosyvoice3", [0], 1, "lease-t1", 1,
                       "plc_t1a")
    gate = threading.Event()
    releases = []
    retries = []

    def start_retry(entry=None):
        retries.append(entry)
        _REAL_START_RELEASE_RETRY(entry)

    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry", start_retry)
    _gated_center(monkeypatch, _adopt_response(
        model="cosyvoice3", gpus=(0,), workers=1, lease_id="lease-t1", epoch=2),
        gate, releases, gated_epoch=2)
    with _joined(gate):
        # 第一次触发：新 epoch 孤儿 + 真实释放重试线程（阻塞在中心 release 闸门）
        first = _adopt_new_epoch(monkeypatch, "cosyvoice3", "lease-t1", 2,
                                 "plc_t1b")
        assert first.status_code == 409
        with imagehub._TTS_LEASE_CV:
            release_thread = imagehub._TTS_GROUP_THREADS["lease-t1:2"]["release"]
        assert release_thread.is_alive()

        # 第二次触发（释放完成前）：必须复用同一孤儿，不得再分配 :N 副本
        second = _adopt_new_epoch(monkeypatch, "cosyvoice3", "lease-t1", 2,
                                  "plc_t1c")
        assert second.status_code == 409
        assert second.detail == first.detail
        with imagehub._TTS_LEASE_CV:
            orphans = [k for k, v in imagehub._TTS_GROUPS.items()
                       if v.get("id") == "lease-t1" and v.get("epoch") == 2]
            assert orphans == ["lease-t1:2"]
            assert (imagehub._TTS_GROUP_THREADS["lease-t1:2"]["release"]
                    is release_thread)
        assert len(retries) == 2
        assert retries[0] is retries[1]
        assert retries[0].get("_store_key") == "lease-t1:2"

        # 放行释放：两条路径都返回后，该 key 必须从三个映射全部消失
        gate.set()
        release_thread.join(timeout=10)
        assert not release_thread.is_alive()
        assert releases == [{"lease_id": "lease-t1", "epoch": 2, "domain": "TTS"}]
        assert _group_state_keys() == ({"lease-t1"}, set(), set())


def test_7b_t1_bad_shape_duplicate_trigger_reuses_orphan_and_retries(
        monkeypatch):
    """形状不匹配分支同样幂等：重复触发不新增记录，且每次都重入释放
    重试（已有孤儿时补启，不丢失回收机会）。"""
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS", [{"port": 5570, "gpu": 0}])
    bad = _adopt_response(lease_id="lease-bs", epoch=3)
    bad["workers"] = 9  # 中心已返回成功但形状不匹配
    _patch_center_adopt(monkeypatch, bad, [])
    retries = []
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda entry=None: retries.append(entry))

    def trigger(pid):
        with pytest.raises(imagehub.HTTPException) as ei:
            imagehub._tts_adopt_placement(
                _request(_placement_headers(
                    placement_id=pid, request_id=f"req-{pid}",
                    attempt_id=f"att-{pid}")),
                "qwen3-tts")
        assert not isinstance(ei.value, imagehub._TTSNotAdmitted)
        assert ei.value.status_code == 502

    trigger("plc_bs1")
    trigger("plc_bs2")
    with imagehub._TTS_LEASE_CV:
        assert set(imagehub._TTS_GROUPS) == {"lease-bs"}
        orphan = imagehub._TTS_GROUPS["lease-bs"]
        assert orphan["orphan_only"] is True and orphan["epoch"] == 3
    assert len(retries) == 2
    assert retries[0] is retries[1] is orphan


def test_7b_r1_orphan_never_created_when_lease_held_by_non_orphan(monkeypatch):
    """(lid, ep) 已被非孤儿 entry 占用：不得新增任何存储（失败关闭的前提）。"""
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS", [{"port": 5570, "gpu": 0}])
    _install_via_adopt(monkeypatch, "qwen3-tts", [0], 1, "lease-occ", 1,
                       "plc_occ")
    with imagehub._TTS_LEASE_CV:
        before = copy.deepcopy(imagehub._TTS_GROUPS["lease-occ"])
        e = imagehub._TTS_GROUPS["lease-occ"]
        meta = {"group_id": e["group_id"], "model": e["model"],
                "gpus": list(e["gpus"]), "workers": int(e["workers"]),
                "mem_budget_mb": int(e["mem_budget_mb"])}
        got = imagehub._tts_group_new_orphan_locked(
            meta, list(e["worker_specs"]), "lease-occ", 1, time.time() + 60)
    assert got is None
    assert _group_state_keys() == ({"lease-occ"}, set(), set())
    with imagehub._TTS_LEASE_CV:
        assert imagehub._TTS_GROUPS["lease-occ"] == before


def test_7b_t2_release_new_epoch_orphan_leaves_old_epoch_entry_intact(
        monkeypatch):
    _configure_model(monkeypatch, "cosyvoice3", [0], {"0": 1}, 1)
    _install_via_adopt(monkeypatch, "cosyvoice3", [0], 1, "lease-t2a", 1,
                       "plc_t2aa")
    gate = threading.Event()
    releases = []
    _gated_center(monkeypatch, _adopt_response(
        model="cosyvoice3", gpus=(0,), workers=1, lease_id="lease-t2a", epoch=2),
        gate, releases, gated_epoch=2)
    with _joined(gate):
        exc = _adopt_new_epoch(monkeypatch, "cosyvoice3", "lease-t2a", 2,
                               "plc_t2ab")
        assert exc.status_code == 409
        with imagehub._TTS_LEASE_CV:
            old_before = copy.deepcopy(imagehub._TTS_GROUPS["lease-t2a"])
            orphan = imagehub._TTS_GROUPS["lease-t2a:2"]
        _REAL_START_RELEASE_RETRY(orphan)
        with imagehub._TTS_LEASE_CV:
            release_thread = imagehub._TTS_GROUP_THREADS["lease-t2a:2"]["release"]

        # 清理键贯穿：显式 key 与 (lid, ep) 不匹配时不得弹任何 entry；
        # 旧 epoch 的无 key 回退因 token/releasing 保护也不得被弹
        imagehub._tts_group_finish_release("lease-t2a", 2, key="lease-t2a")
        imagehub._tts_group_finish_release("lease-t2a", 1)
        with imagehub._TTS_LEASE_CV:
            assert set(imagehub._TTS_GROUPS) == {"lease-t2a", "lease-t2a:2"}
            assert imagehub._TTS_GROUPS["lease-t2a"] == old_before

        gate.set()
        release_thread.join(timeout=10)
        assert not release_thread.is_alive()
        assert releases == [{"lease_id": "lease-t2a", "epoch": 2,
                             "domain": "TTS"}]
        with imagehub._TTS_LEASE_CV:
            assert set(imagehub._TTS_GROUPS) == {"lease-t2a"}
            assert imagehub._TTS_GROUPS["lease-t2a"] == old_before
            old = imagehub._TTS_GROUPS["lease-t2a"]
            assert old["users"] == 1 and old["active"] == 0
            assert old["stopping"] is False and old["accepting"] is True
        assert _group_state_keys() == ({"lease-t2a"}, set(), set())


def test_7b_t2_release_same_group_orphan_leaves_active_group_intact(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS", [{"port": 5570, "gpu": 0}])
    _install_via_adopt(monkeypatch, "qwen3-tts", [0], 1, "lease-old-t2b", 1,
                       "plc_t2ba")
    gate = threading.Event()
    releases = []
    _gated_center(monkeypatch, _adopt_response(
        model="qwen3-tts", gpus=(0,), workers=1, lease_id="lease-new-t2b",
        epoch=3), gate, releases, gated_epoch=3)
    with _joined(gate):
        exc = _adopt_new_epoch(monkeypatch, "qwen3-tts", "lease-new-t2b", 3,
                               "plc_t2bb")
        assert exc.status_code == 409
        with imagehub._TTS_LEASE_CV:
            old_before = copy.deepcopy(imagehub._TTS_GROUPS["lease-old-t2b"])
            orphan = imagehub._TTS_GROUPS["lease-new-t2b"]
            assert orphan["orphan_only"] is True
        _REAL_START_RELEASE_RETRY(orphan)
        with imagehub._TTS_LEASE_CV:
            release_thread = imagehub._TTS_GROUP_THREADS[
                "lease-new-t2b"]["release"]
        # 显式传成同组原 active 组的 key：不得弹掉它
        imagehub._tts_group_finish_release("lease-new-t2b", 3,
                                           key="lease-old-t2b")
        with imagehub._TTS_LEASE_CV:
            assert imagehub._TTS_GROUPS["lease-old-t2b"] == old_before

        gate.set()
        release_thread.join(timeout=10)
        assert not release_thread.is_alive()
        assert releases == [{"lease_id": "lease-new-t2b", "epoch": 3,
                             "domain": "TTS"}]
        with imagehub._TTS_LEASE_CV:
            assert set(imagehub._TTS_GROUPS) == {"lease-old-t2b"}
            assert imagehub._TTS_GROUPS["lease-old-t2b"] == old_before
            old = imagehub._TTS_GROUPS["lease-old-t2b"]
            assert old["users"] == 1 and old["active"] == 0
            assert old["stopping"] is False and old["accepting"] is True
        assert _group_state_keys() == ({"lease-old-t2b"}, set(), set())


def test_7b_t3_legacy_keyless_retry_leaves_no_residual_keys(monkeypatch):
    """旧式无 key 的重试入口：孤儿 store key 与 lease_id 不同、且 lease_id
    主键已被旧 epoch 完成清理弹掉时，stop event/线程必须挂在孤儿自己的
    store key 上；释放后三个映射不得残留任何键。"""
    _configure_model(monkeypatch, "cosyvoice3", [0], {"0": 1}, 1)
    _install_via_adopt(monkeypatch, "cosyvoice3", [0], 1, "lease-t3", 1,
                       "plc_t3a")
    gate = threading.Event()
    releases = []
    _gated_center(monkeypatch, _adopt_response(
        model="cosyvoice3", gpus=(0,), workers=1, lease_id="lease-t3", epoch=2),
        gate, releases, gated_epoch=2)
    t = threading.Thread(target=imagehub._tts_group_release_retry,
                         args=("lease-t3", 2), daemon=True)
    try:
        assert _adopt_new_epoch(monkeypatch, "cosyvoice3", "lease-t3", 2,
                                "plc_t3b").status_code == 409
        assert _group_state_keys() == ({"lease-t3", "lease-t3:2"}, set(), set())

        # 旧 epoch 组真实整组释放完成：主键 lease-t3 被弹掉，只剩孤儿
        # lease-t3:2（fixture 的重试入口是 no-op，孤儿尚无后台线程）
        monkeypatch.setattr(imagehub, "_tts_gateway_json", _gateway_ok_json)
        monkeypatch.setattr(imagehub, "_tts_gpu_release_verified",
                            lambda _e: True)
        with imagehub._TTS_LEASE_CV:
            imagehub._TTS_GROUPS["lease-t3"].update(
                users=0, stopping=True, accepting=False, releasing=True,
                release_token="lease-t3:1")
        assert imagehub._tts_group_release_current("lease-t3", 1) is True
        assert _group_state_keys() == ({"lease-t3:2"}, set(), set())

        # 无 key 回退：不得把 stop event 建在 lease_id 上
        t.start()
        gate.set()
        t.join(timeout=10)
        assert not t.is_alive()
        assert releases == [
            {"lease_id": "lease-t3", "epoch": 1, "domain": "TTS"},
            {"lease_id": "lease-t3", "epoch": 2, "domain": "TTS"}]
        assert _group_state_keys() == (set(), set(), set())
    finally:
        gate.set()
        if t.ident is not None:
            t.join(timeout=10)


# ---------------------------------------------------------------------------
# Task10 fix round 2 (R1/R4)：节点 TTS 全部入口 adopt/组生命周期
# ---------------------------------------------------------------------------
def test_r1_load_unload_preload_adopt_and_group_semantics(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    calls = []
    seq = {"n": 0}

    def center(path, payload, timeout=15):
        calls.append((path, copy.deepcopy(payload)))
        if path.endswith("/acquire"):
            raise AssertionError("placement request must not acquire(default)")
        if path.endswith("/adopt"):
            seq["n"] += 1
            return _adopt_response(gpus=(1,), workers=1,
                                   lease_id="lease-g0", epoch=3)
        if path.endswith("/release") or path.endswith("/renew"):
            return {"ok": True}
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    _simulate_group_release_completion(monkeypatch)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_require_admin", lambda r: None)
    seen = {"begins": [], "stops": []}
    monkeypatch.setattr(imagehub, "_tts_begin_request",
                        lambda timeout=600, group=None: (
                            seen["begins"].append(group) or True))
    monkeypatch.setattr(imagehub, "_tts_end_request", lambda group=None: None)
    monkeypatch.setattr(imagehub, "_tts_stop",
                        lambda *a, **k: seen["stops"].append(k.get("specs")))
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    hdr = _placement_headers(model="qwen3-tts", gpus=(1,), workers=1,
                             placement_id="plc_g1")
    out = imagehub.api_tts_load(_request(hdr))
    assert out["ok"] is True and out.get("group_id")
    out = imagehub.api_tts_preload({"model": "qwen3-tts"}, _request(hdr))
    assert out["ok"] is True and out.get("group_id")
    out = imagehub.api_tts_unload(_request(hdr))
    assert out["ok"] is True and out.get("group_id")
    assert seen["begins"] and all(g is not None for g in seen["begins"])
    assert seen["stops"] == [[{"port": 5571, "gpu": 1}]]
    assert [p for p, _ in calls] == ["/api/cluster/lease/adopt"] * 3


def test_r1_batch_adopts_group_and_uses_group_ports(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    calls = []
    _patch_center_adopt(monkeypatch, _adopt_response(
        gpus=(1,), workers=1, lease_id="lease-b", epoch=2), calls)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_tts_begin_request",
                        lambda timeout=600, group=None: group is not None)
    monkeypatch.setattr(imagehub, "_tts_end_request", lambda group=None: None)
    saw = []
    monkeypatch.setattr(
        imagehub, "_tts_call",
        lambda method, path, body=None, data=None, content_type=None,
        timeout=10, port=None: (saw.append(port) or (200, b'{"items":[]}', b"")))
    req = imagehub.TTSBatchReq(items=[imagehub.TTSBatchItem(
        id="i1", variant="custom", text="hi", speaker="Vivian")])
    resp = imagehub.api_tts_batch(req, _request(_placement_headers(
        model="qwen3-tts", gpus=(1,), workers=1, placement_id="plc_b")))
    assert resp.status_code == 200
    assert saw == [5571]
    assert [p for p, _ in calls] == ["/api/cluster/lease/adopt"]


def test_r1_async_job_holds_group_ref_until_worker_finishes(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    calls = []
    _patch_center_adopt(monkeypatch, _adopt_response(
        gpus=(1,), workers=1, lease_id="lease-j", epoch=1), calls)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_tts_caller", lambda *a, **k: "u:alice")
    monkeypatch.setattr(imagehub, "_node_objects_register",
                        lambda ctx, objs: {})

    class _FakeThread:
        def __init__(self, *a, **k):
            pass
        def start(self):
            pass
    monkeypatch.setattr(imagehub.threading, "Thread", _FakeThread)
    req = imagehub.TTSSynthReq(text="hi", items=[imagehub.TTSSynthItem(
        model="qwen3-tts", kind="preset", speaker="Vivian")])
    out = imagehub.api_tts_synth_job(req, _request(_placement_headers(
        model="qwen3-tts", gpus=(1,), workers=1, placement_id="plc_j")))
    job = imagehub._tts_synth_jobs[out["job_id"]]
    assert job.get("group_token") == "lease-j:1"
    with imagehub._TTS_LEASE_CV:
        ent = imagehub._tts_group_lookup_locked("lease-j", 1)
        assert ent is not None and ent["users"] == 1
    # worker 运行到结束才释放组引用
    monkeypatch.setattr(imagehub, "_tts_job_item",
                        lambda kind, job, it: (b"RIFF", "custom", "V", "lbl"))
    monkeypatch.setattr(imagehub, "_tts_save_result",
                        lambda *a, **k: ("jid1", "f.wav"))
    imagehub._tts_synth_worker(out["job_id"])
    with imagehub._TTS_LEASE_CV:
        ent = imagehub._tts_group_lookup_locked("lease-j", 1)
        assert ent is None or ent["users"] == 0
    imagehub._tts_synth_jobs.pop(out["job_id"], None)


def test_r1_gw_non_speak_load_adopts_forwards_group_headers(monkeypatch):
    import asyncio
    _configure_model(monkeypatch, "cosyvoice3", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "_gw_caller",
                        lambda request: {"name": "admin", "role": "admin"})
    calls = []
    _patch_center_adopt(monkeypatch, _adopt_response(
        model="cosyvoice3", gpus=(0,), workers=1,
        lease_id="lease-gw2", epoch=1), calls)
    monkeypatch.setattr(imagehub, "_tts_group_prepare_ready", lambda e: True)
    monkeypatch.setattr(imagehub, "_tts_register_voice_object",
                        lambda *a, **k: None)
    seen = {}

    class _Resp:
        status = 200
        headers = {"Content-Type": "application/json"}
        def read(self, n=-1):
            return b'{"ok":true}'
        def close(self):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def fake_open(rq, timeout=None):
        seen["headers"] = {k.lower(): v for k, v in rq.header_items()}
        seen["url"] = rq.full_url
        return _Resp()
    monkeypatch.setattr(imagehub._AGENT_OPENER, "open", fake_open)
    body = b'{"model":"cosyvoice3","name":"n","description":"d","text":"t"}'
    hdr = _placement_headers(model="cosyvoice3", gpus=(0,), workers=1,
                             placement_id="plc_gw2")
    raw_hdrs = [(k.lower().encode(), str(v).encode())
                for k, v in hdr.items()]
    raw_hdrs.append((b"content-type", b"application/json"))

    async def _recv():
        return {"type": "http.request", "body": body, "more_body": False}
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "https", "path": "/api/tts/gw/api/voices/design",
        "raw_path": b"/api/tts/gw/api/voices/design",
        "query_string": b"", "headers": raw_hdrs,
        "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 5569),
        "session": {},
    }
    resp = asyncio.run(imagehub.api_tts_gw("api/voices/design",
                                           Request(scope, _recv)))
    assert resp.status_code == 200
    assert "x-aster-group-id" in seen["headers"]
    assert seen["headers"]["x-aster-model"] == "cosyvoice3"
    assert [p for p, _ in calls] == ["/api/cluster/lease/adopt"]


def test_r1_post_adopt_failure_never_not_admitted_and_clone_registers_voice(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    calls = []
    _patch_center_adopt(monkeypatch, _adopt_response(
        gpus=(1,), workers=1, lease_id="lease-p", epoch=1), calls)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_tts_begin_request",
                        lambda timeout=600, group=None: False)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub.api_tts_load(_request(_placement_headers(
            model="qwen3-tts", gpus=(1,), workers=1, placement_id="plc_p")))
    assert not isinstance(ei.value, imagehub._TTSNotAdmitted)
    assert ei.value.status_code == 503
    # clone 注册 kind=voice 中心对象（placement ctx）
    monkeypatch.setattr(imagehub, "_tts_request_group_context",
                        lambda request, model=None: {
                            "entry": {"id": "lease-p", "epoch": 1},
                            "token": "", "model": "qwen3-tts",
                            "placement_id": "plc_p"})
    monkeypatch.setattr(imagehub, "_convert_ref_to_wav",
                        lambda src, dst: open(dst, "wb").write(b"RIFF"))
    monkeypatch.setattr(imagehub, "_save_voice",
                        lambda *a, **k: {"id": "v_new12345678",
                                         "name": "n"})
    regs = []
    monkeypatch.setattr(imagehub, "_node_objects_register",
                        lambda ctx, objs: regs.append((ctx, objs)) or {})

    class _Up:
        filename = "ref.wav"
        class file:
            @staticmethod
            def read(n=-1):
                return b"RAW"
    req = _request(_placement_headers(
        model="qwen3-tts", gpus=(1,), workers=1, placement_id="plc_p"))
    out = imagehub.api_tts_clone_voice(
        req, ref_text="x", name="n", x_vector_only_mode="false",
        apikey="", ref_audio=_Up())
    assert out.status_code == 200
    assert regs and regs[0][1][0]["kind"] == "voice"
    assert regs[0][1][0]["local_id"] == "v_new12345678"


# ---------------------------------------------------------------------------
# Task10 fix round 3（N1/N2/N3/I-R2-5）
# ---------------------------------------------------------------------------
def test_n1_gateway_item_uses_target_model_group_not_qwen(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    _configure_model(monkeypatch, "cosyvoice3", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "moss-vg", [2], {"2": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    # 中心注入额外 placement 头（真实 adopt 契约），节点逐模型 adopt
    hdr = _placement_headers(model="cosyvoice3", gpus=(0,), workers=1,
                             placement_id="plc_primary")
    hdr["X-Aster-Extra-Placements"] = json.dumps([
        {"placement_id": "plc_extra_q", "request_id": "rq", "attempt_id": "aq",
         "model": "qwen3-tts", "group_id": _group_id("qwen3-tts", [1]),
         "gpus": [1], "workers": 1, "mem_budget_mb": 0},
        {"placement_id": "plc_extra_m", "request_id": "rm", "attempt_id": "am",
         "model": "moss-vg", "group_id": _group_id("moss-vg", [2]),
         "gpus": [2], "workers": 1, "mem_budget_mb": 0},
    ])
    acquired = []
    def fake_center(path, payload, timeout=15):
        acquired.append((path, payload))
        if path.endswith("/adopt"):
            model = payload["model"]
            gpus = payload["gpus"]
            return {"ok": True, "lease_id": "lease-" + model,
                    "epoch": 3, "server_id": "srv-tts",
                    "domain": "TTS", "model": model,
                    "group_id": payload["group_id"], "gpus": gpus,
                    "workers": payload["workers"],
                    "mem_budget_mb": payload["mem_budget_mb"],
                    "expires_at": time.time() + 1800}
        if path.endswith("/release") or path.endswith("/renew"):
            return {"ok": True}
        raise AssertionError(path)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", fake_center)
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda *a, **k: None)
    ctx = imagehub._tts_request_group_context(_request(hdr), None)
    gmap = ctx["group_map"]
    assert set(gmap) == {"cosyvoice3", "qwen3-tts", "moss-vg"}
    assert ctx["entry"]["model"] == "cosyvoice3"
    qeg = gmap["qwen3-tts"]
    assert qeg["worker_specs"] == [{"port": 5571, "gpu": 1}]
    assert imagehub._tts_group_ports(qeg) == [5571]
    assert len(ctx["extra_tokens"]) == 2
    assert [p["placement_id"] for _, p in acquired
            if _.endswith("/adopt")] == [
        "plc_primary", "plc_extra_q", "plc_extra_m"]
    # qwen 作为额外组使用本组端口；gateway 项使用对应模型真实组
    seen = {}
    monkeypatch.setattr(
        imagehub, "_tts_generation",
        lambda call, weight=1, gateway_dispatched=False, group=None,
        group_token="": (seen.update(group=group) or (200, b"RIFF", "")))
    imagehub._tts_synth_item(
        imagehub.TTSSynthItem(model="qwen3-tts", kind="preset",
                              speaker="Vivian"),
        "hi", "Chinese", group=ctx["entry"], group_map=gmap)
    assert seen["group"] is qeg
    seen["gw"] = []
    monkeypatch.setattr(imagehub, "_gw_post",
                        lambda path, data, ct, timeout=1800, group=None:
                        (seen["gw"].append(group), (200, b"RIFF"))[1])
    imagehub._tts_item_group("moss-vg", ctx["entry"], gmap)
    with imagehub._TTS_LEASE_CV:
        assert imagehub._tts_group_lookup_locked(
            "lease-qwen3-tts", 3)["users"] == 1
    # 释放上下文引用后 users 归零
    imagehub._tts_release_ctx_tokens(ctx)
    with imagehub._TTS_LEASE_CV:
        for m, lid in (("cosyvoice3", "lease-cosyvoice3"),
                       ("qwen3-tts", "lease-qwen3-tts"),
                       ("moss-vg", "lease-moss-vg")):
            e = imagehub._tts_group_lookup_locked(lid, 3)
            assert e is not None and e["users"] == 0


def test_n2_voice_visibility_ownerless_admin_only(monkeypatch):
    import tempfile
    tmp = tempfile.mkdtemp(prefix="tts-vis-")
    monkeypatch.setattr(imagehub, "TTS_VOICES_DIR", tmp)
    for vid, owner, public in (("v_user100001", "user:1", False),
                               ("v_old0000001", "", False),
                               ("v_pub0000001", "user:1", True)):
        with open(os.path.join(tmp, vid + ".wav"), "wb") as f:
            f.write(b"RIFF")
        with open(os.path.join(tmp, vid + ".json"), "w",
                  encoding="utf-8") as f:
            json.dump({"id": vid, "name": vid, "owner": owner,
                       "public": public, "duration": 1.0,
                       "created": 1.0, "x_vector_only_mode": False}, f)
    def req_for(user):
        r = _request({})
        r.scope["forwarded_user"] = user
        return r
    u1 = {"id": "1", "username": "alice", "is_admin": False}
    u2 = {"id": "2", "username": "bob", "is_admin": False}
    adm = {"id": "9", "username": "root", "is_admin": True}
    ids1 = {v["id"] for v in imagehub.api_tts_clone_voices(
        req_for(u1))["voices"]}
    ids2 = {v["id"] for v in imagehub.api_tts_clone_voices(
        req_for(u2))["voices"]}
    idsa = {v["id"] for v in imagehub.api_tts_clone_voices(
        req_for(adm))["voices"]}
    assert ids1 == {"v_user100001", "v_pub0000001"}
    assert ids2 == {"v_pub0000001"}
    assert idsa == {"v_user100001", "v_old0000001", "v_pub0000001"}
    monkeypatch.setattr(imagehub, "_tts_presets", lambda: [])
    monkeypatch.setattr(imagehub, "_tts_model_enabled", lambda m: m == "qwen3-tts")
    vlib2 = imagehub.api_tts_voice_library(req_for(u2))
    assert {v.get("voice_id") for v in vlib2["voices"]
            if v.get("voice_id")} == {"v_pub0000001"}
    vliba = imagehub.api_tts_voice_library(req_for(adm))
    assert {v.get("voice_id") for v in vliba["voices"]
            if v.get("voice_id")} == {
        "v_user100001", "v_old0000001", "v_pub0000001"}
    # 旧无 owner 音色音频/删除对普通用户不可见、管理员可见
    assert imagehub._tts_voice_visible(
        {"id": "v_old0000001", "owner": ""}, req_for(u1), None) is False
    assert imagehub._tts_voice_visible(
        {"id": "v_old0000001", "owner": ""}, req_for(adm), None) is True


def test_n2_save_result_registers_audio_object_and_server_id(monkeypatch):
    import tempfile
    tmp = tempfile.mkdtemp(prefix="tts-save-")
    monkeypatch.setattr(imagehub, "TTS_OUT_DIR", tmp)
    monkeypatch.setattr(imagehub, "_node_local_server_id", lambda: "srv-70")
    regs = []
    monkeypatch.setattr(imagehub, "_node_objects_register",
                        lambda ctx, objs: regs.append((ctx, objs)) or {})
    jid, name = imagehub._tts_save_result(
        "custom", "hi", "Chinese", "Vivian", "", b"RIFF", 0.1,
        owner="user:1", placement_ctx={"placement_id": "plc_a"})
    assert regs and regs[0][1][0]["kind"] == "audio"
    assert regs[0][1][0]["local_id"] == name
    assert any(o["kind"] == "history" and o["local_id"] == jid
               for o in regs[0][1])
    conn = imagehub.db(readonly=True)
    try:
        row = conn.execute(
            "SELECT owner,server_id FROM tts_audio WHERE id=?", (jid,)).fetchone()
    finally:
        conn.close()
    assert tuple(row) == ("user:1", "srv-70")


def test_ir2_5_async_job_failures_release_token_and_no_object(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    calls = []
    _patch_center_adopt(monkeypatch, _adopt_response(
        gpus=(1,), workers=1, lease_id="lease-q", epoch=1), calls)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_tts_caller", lambda *a, **k: "u:alice")
    regs = []
    monkeypatch.setattr(imagehub, "_node_objects_register",
                        lambda ctx, objs: regs.append(objs) or {})
    monkeypatch.setattr(
        imagehub, "_tts_job_submit",
        lambda job, owner: (_ for _ in ()).throw(
            imagehub.HTTPException(429, "task full")))
    req = imagehub.TTSSynthReq(text="hi", items=[imagehub.TTSSynthItem(
        model="qwen3-tts", kind="preset", speaker="Vivian")])
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub.api_tts_synth_job(req, _request(_placement_headers(
            model="qwen3-tts", gpus=(1,), workers=1, placement_id="plc_f")))
    assert ei.value.status_code == 429
    assert regs == []
    with imagehub._TTS_LEASE_CV:
        ent = imagehub._tts_group_lookup_locked("lease-q", 1)
        assert ent is not None and ent["users"] == 0
    # worker prune / job 缺失路径仍释放独立登记的组 token
    imagehub._tts_job_group_tokens["ghost-job"] = "lease-g:9"
    put = []
    monkeypatch.setattr(imagehub, "_tts_lease_put", lambda t: put.append(t))
    imagehub._tts_synth_worker("ghost-job")
    assert put == ["lease-g:9"]
    imagehub._tts_job_group_tokens.pop("ghost-job", None)


def test_ir2_5_heartbeat_reports_async_job_group_active(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    imagehub._tts["workers"] = {5570: {"state": "ready", "gpu": 0}}
    gid = _group_id("qwen3-tts", [0])
    job = {"id": "job-hb", "status": "queued", "owner": "u:a",
           "group_entry": {"model": "qwen3-tts", "group_id": gid,
                           "gpus": [0], "workers": 1,
                           "mem_budget_mb": 0},
           "items": []}
    with imagehub._tts_synth_jobs_lock:
        imagehub._tts_synth_jobs["job-hb"] = job
    try:
        rows = imagehub._node_obs_tts_models(gateway_snap={})
        row = next(r for r in rows
                   if r["model"] == "qwen3-tts" and r["group_id"] == gid)
        assert row["active"] >= 1
    finally:
        with imagehub._tts_synth_jobs_lock:
            imagehub._tts_synth_jobs.pop("job-hb", None)


def test_n3_forwarded_session_submit_job_and_poll(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    calls = []
    _patch_center_adopt(monkeypatch, _adopt_response(
        gpus=(1,), workers=1, lease_id="lease-sess", epoch=1), calls)
    monkeypatch.setattr(imagehub, "_node_objects_register",
                        lambda ctx, objs: {})
    submitted = {}
    def fake_submit(job, owner):
        submitted["job"] = job
        submitted["owner"] = owner
        imagehub._tts_synth_jobs[job["id"]] = job
        return {"job_id": job["id"], "grp": job["grp"]}
    monkeypatch.setattr(imagehub, "_tts_job_submit", fake_submit)
    req = _request(_placement_headers(
        model="qwen3-tts", gpus=(1,), workers=1, placement_id="plc_sess"))
    req.scope["forwarded_user"] = {
        "id": "1", "username": "alice", "is_admin": False}
    body = imagehub.TTSSynthReq(text="hi", items=[imagehub.TTSSynthItem(
        model="qwen3-tts", kind="preset", speaker="Vivian")])
    out = imagehub.api_tts_synth_job(body, req)
    assert out["job_id"]
    assert submitted["owner"] == "u:alice"
    assert submitted["job"]["owner"] == "u:alice"
    # 轮询同一 forwarded session 可读取；另一用户不可见
    poll = _request({})
    poll.scope["forwarded_user"] = {
        "id": "1", "username": "alice", "is_admin": False}
    got = imagehub.api_tts_synth_job_get(out["job_id"], poll)
    assert got["id"] == out["job_id"]
    imagehub._tts_synth_jobs.pop(out["job_id"], None)


def test_c1_synth_group_mixed_models_uses_extra_adopted_groups(monkeypatch):
    import tempfile
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    _configure_model(monkeypatch, "cosyvoice3", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "moss-vg", [2], {"2": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    q_entry = {"id": "lease-q", "epoch": 1, "model": "qwen3-tts",
               "group_id": _group_id("qwen3-tts", [1]), "gpus": [1],
               "workers": 1, "mem_budget_mb": 0, "accepting": True,
               "stopping": False, "releasing": False}
    c_entry = {"id": "lease-c", "epoch": 1, "model": "cosyvoice3",
               "group_id": _group_id("cosyvoice3", [0]), "gpus": [0],
               "workers": 1, "mem_budget_mb": 0, "accepting": True,
               "stopping": False, "releasing": False}
    m_entry = {"id": "lease-m", "epoch": 1, "model": "moss-vg",
               "group_id": _group_id("moss-vg", [2]), "gpus": [2],
               "workers": 1, "mem_budget_mb": 0, "accepting": True,
               "stopping": False, "releasing": False}
    with imagehub._TTS_LEASE_CV:
        imagehub._tts_group_install_adopt_locked = getattr(
            imagehub, "_tts_group_install_adopt_locked")
        imagehub._TTS_GROUPS["lease-q"] = dict(q_entry)
        imagehub._TTS_GROUPS["lease-c"] = dict(c_entry)
        imagehub._TTS_GROUPS["lease-m"] = dict(m_entry)
    ctx = {"entry": q_entry, "token": "lease-q:1", "model": "qwen3-tts",
           "placement_id": "plc_primary",
           "extra_tokens": ["lease-c:1", "lease-m:1"],
           "group_map": {"qwen3-tts": q_entry, "cosyvoice3": c_entry,
                         "moss-vg": m_entry}}
    monkeypatch.setattr(imagehub, "_tts_request_group_context",
                        lambda request, model=None: ctx)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_req_api_identity",
                        lambda *a, **k: ("user:1", False))
    monkeypatch.setattr(imagehub, "_node_objects_register",
                        lambda ctx, objs: {})
    tmp = tempfile.mkdtemp(prefix="c1-voice-")
    ref = os.path.join(tmp, "ref.wav")
    open(ref, "wb").write(b"RIFF")
    monkeypatch.setattr(imagehub, "_load_voice",
                        lambda vid: {"id": vid, "ref_audio": ref,
                                     "owner": "user:1", "ref_text": "x"}
                        if vid in ("v_cosy", "v_moss") else None)
    monkeypatch.setattr(imagehub, "_tts_voice_meta_visible",
                        lambda meta, owner, adm: True)
    monkeypatch.setattr(imagehub, "_tts_save_result",
                        lambda *a, **k: ("jid", "f.wav"))
    monkeypatch.setattr(imagehub, "_wav_duration_bytes", lambda b: 0.1)
    gw_groups = []
    def fake_gw(path, data, content_type, timeout=1800, group=None):
        if path == "/api/voices/clone":
            return 200, b'{"id":"gwvoice"}'
        gw_groups.append(group)
        return 200, b"RIFF"
    monkeypatch.setattr(imagehub, "_gw_post", fake_gw)
    monkeypatch.setattr(
        imagehub, "_tts_generation",
        lambda call, weight=1, gateway_dispatched=False, group=None,
        group_token="": (200, b"RIFF", ""))
    req = imagehub.TTSSynthReq(text="hi", items=[
        imagehub.TTSSynthItem(model="qwen3-tts", kind="preset",
                              speaker="Vivian"),
        imagehub.TTSSynthItem(model="cosyvoice3", kind="clone",
                              voice_id="v_cosy"),
        imagehub.TTSSynthItem(model="moss-vg", kind="clone",
                              voice_id="v_moss")])
    out = imagehub.api_tts_synth_group(req, _request(_placement_headers(
        model="qwen3-tts", gpus=(1,), workers=1, placement_id="plc_primary")))
    assert len(out["items"]) == 3
    assert {g["model"] for g in gw_groups} == {"cosyvoice3", "moss-vg"}
    # 后端不再调用 legacy /api/cluster/lease/acquire
    assert not hasattr(imagehub, "_tts_acquire_leased_group")
    assert not hasattr(imagehub, "_tts_acquire_extra_groups")


def test_i3_node_synthesis_voice_visibility(monkeypatch):
    import tempfile
    tmp = tempfile.mkdtemp(prefix="i3-voice-")
    monkeypatch.setattr(imagehub, "TTS_VOICES_DIR", tmp)
    for vid, owner in (("v_owned0001", "user:1"), ("v_legacy0001", "")):
        open(os.path.join(tmp, vid + ".wav"), "wb").write(b"RIFF")
        with open(os.path.join(tmp, vid + ".json"), "w") as f:
            json.dump({"id": vid, "name": vid, "owner": owner}, f)
    item = imagehub.TTSBatchItem(
        id="x", variant="clone", text="hi", language="Chinese",
        voice_id="v_legacy0001")
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._resolve_batch_items(
            [item], viewer_owner="user:1", is_admin=False)
    assert ei.value.status_code == 404
    assert imagehub._resolve_batch_items(
        [item], viewer_owner="user:1", is_admin=True)
    item2 = imagehub.TTSBatchItem(
        id="y", variant="clone", text="hi", language="Chinese",
        voice_id="v_owned0001")
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._resolve_batch_items(
            [item2], viewer_owner="user:2", is_admin=False)
    assert ei.value.status_code == 404
    assert imagehub._resolve_batch_items(
        [item2], viewer_owner="user:1", is_admin=False)


def test_i4_node_http_exception_carries_pre_admit_marker(monkeypatch):
    from fastapi.testclient import TestClient
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    c = TestClient(imagehub.app)
    hdr = _placement_headers(model="qwen3-tts", gpus=(1,), workers=1,
                             placement_id="plc_i4_node")
    # 非管理员调用管理员接口：原 403 detail 保留 + 内部 pre-admit 标记头
    r = c.post("/api/tts/adapter/load", json={"adapter_id": "a1"},
               headers=hdr)
    assert r.status_code == 403, r.text
    assert "管理员" in str(r.json().get("detail"))
    assert r.headers.get("X-Aster-Pre-Admit-Rejected") == "1"


def test_c1_r5_speak_releases_extra_ctx_tokens(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    entry = {"id": "lease-p", "epoch": 1, "model": "qwen3-tts",
             "group_id": _group_id("qwen3-tts", [1]), "gpus": [1],
             "workers": 1, "mem_budget_mb": 0, "accepting": True,
             "worker_specs": [{"port": 5571, "gpu": 1}]}
    ctx = {"entry": entry, "token": "lease-p:1", "model": "qwen3-tts",
           "placement_id": "plc_speak",
           "extra_tokens": ["lease-e:1", "lease-e2:1"]}
    released = []
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_tts_request_group_context",
                        lambda request, model=None: ctx)
    monkeypatch.setattr(imagehub, "_tts_pick_worker",
                        lambda lane=0, ports=None: 5571)
    monkeypatch.setattr(
        imagehub, "_tts_generation",
        lambda call, weight=1, gateway_dispatched=False, group=None,
        group_token="": (200, b"RIFF", ""))
    monkeypatch.setattr(imagehub, "_tts_lease_put",
                        lambda tok, *a, **k: released.append(tok))
    req = imagehub.TTSSpeakReq(text="hi", speaker="Vivian")
    resp = imagehub.api_tts_speak(req, _request(_placement_headers(
        model="qwen3-tts", gpus=(1,), workers=1, placement_id="plc_speak")))
    assert resp.status_code == 200
    assert released == ["lease-e:1", "lease-e2:1"]


# ---------------------------------------------------------------------------
# Task11 FN1：TTS 主组 end→release、并发/顺序请求与再 adopt 竞态
# ---------------------------------------------------------------------------

def test_fn1_main_group_end_triggers_stop_and_release(monkeypatch):
    ctx = _install_gateway_group(monkeypatch, "cosyvoice3", (0, 1))
    retries = []
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda entry=None: retries.append(copy.deepcopy(entry)))
    monkeypatch.setattr(imagehub, "_center_lease_post",
                        lambda *a, **k: {"ok": True})
    imagehub._tts_lease_put(ctx["token"])
    entry = imagehub._tts_group_snapshot(lease_id="lease-gw")
    assert entry is not None
    assert entry["users"] == 0
    assert entry["accepting"] is True
    assert entry["stopping"] is False and entry["releasing"] is False
    assert retries == []


def test_fn1_concurrent_requests_only_release_at_last_ref(monkeypatch):
    _configure_model(monkeypatch, "cosyvoice3", [0, 1],
                     {"0": 1, "1": 1}, 2, cards=2, concurrency=1)
    calls = []
    _patch_center_adopt(monkeypatch, _adopt_response(
        model="cosyvoice3", gpus=(0, 1), workers=2, lease_id="lease-cc",
        epoch=2), calls)
    hdr = lambda pid: _placement_headers(
        model="cosyvoice3", gpus=(0, 1), workers=2, placement_id=pid)
    ctx1 = imagehub._tts_adopt_placement(_request(hdr("plc_cc1")), "cosyvoice3")
    ctx2 = imagehub._tts_adopt_placement(_request(hdr("plc_cc2")), "cosyvoice3")
    assert ctx1["token"] == ctx2["token"] == "lease-cc:2"
    retries = []
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda entry=None: retries.append(entry))
    imagehub._tts_lease_put(ctx1["token"])
    entry = imagehub._tts_group_snapshot(lease_id="lease-cc")
    assert entry["users"] == 1
    assert entry["releasing"] is False and entry["accepting"] is True
    assert retries == []
    imagehub._tts_lease_put(ctx2["token"])
    entry = imagehub._tts_group_snapshot(lease_id="lease-cc")
    assert entry["users"] == 0
    assert entry["releasing"] is False and entry["stopping"] is False
    assert retries == []


def test_fn1_sequential_request_after_release_gets_new_lease(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    ctx1, _ = _install_via_adopt(
        monkeypatch, "qwen3-tts", [0], 1, "lease-seq1", 1, "plc_seq1")
    retries = []
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda entry=None: retries.append(entry))
    imagehub._tts_lease_put(ctx1["token"])
    assert retries == []
    # 同一租约组在 users==0 后保留缓存；显式域切换释放后下一请求才拿新 lease
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS.pop("lease-seq1", None)
    ctx2, _ = _install_via_adopt(
        monkeypatch, "qwen3-tts", [0], 1, "lease-seq2", 1, "plc_seq2")
    assert ctx2["entry"]["accepting"] is True
    assert ctx2["entry"]["users"] == 1


def test_fn1_readopt_during_release_window_does_not_resurrect(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    calls = []
    _patch_center_adopt(monkeypatch, _adopt_response(
        gpus=(0,), workers=1, lease_id="lease-race", epoch=1), calls)
    hdr = _placement_headers(model="qwen3-tts", gpus=(0,), workers=1,
                             placement_id="plc_race1")
    ctx = imagehub._tts_adopt_placement(_request(hdr), "qwen3-tts")
    retries = []
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda entry=None: retries.append(entry))
    imagehub._tts_lease_put(ctx["token"])
    imagehub._tts_group_request_release(
        imagehub._tts_group_snapshot(lease_id="lease-race")["group_id"])
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._tts_adopt_placement(
            _request(_placement_headers(
                model="qwen3-tts", gpus=(0,), workers=1,
                placement_id="plc_race2")), "qwen3-tts")
    # adopt 已成功后为普通错误（非 not_admitted），且不得复活/重置释放标记
    assert not isinstance(ei.value, imagehub._TTSNotAdmitted)
    assert ei.value.status_code in (409, 503)
    entry = imagehub._tts_group_snapshot(lease_id="lease-race")
    assert entry is not None
    assert entry["users"] == 0
    assert entry["accepting"] is False
    assert entry["stopping"] is True and entry["releasing"] is True


def test_fn1_keepalive_stops_renewing_when_stopping(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    ctx, _ = _install_via_adopt(
        monkeypatch, "qwen3-tts", [0], 1, "lease-ka", 1, "plc_ka")
    with imagehub._TTS_LEASE_CV:
        entry = imagehub._TTS_GROUPS["lease-ka"]
        entry.update(stopping=True, releasing=True, accepting=False)
        key = imagehub._tts_group_key(entry)

    class _Ev:
        def __init__(self):
            self.calls = 0

        def wait(self, _t):
            self.calls += 1
            return self.calls > 1

        def is_set(self):
            return False

    ev = _Ev()
    imagehub._TTS_GROUP_STOP[key] = ev
    renews = []
    monkeypatch.setattr(imagehub, "_center_lease_post",
                        lambda *a, **k: renews.append(a))
    imagehub._tts_group_keepalive("lease-ka", 1, key)
    assert renews == []
    assert ev.calls == 1


# ---------------------------------------------------------------------------
# Task11 FN2：配置变更后旧组收敛（停止放置→在途归零→卸载核验→整组释放）
# ---------------------------------------------------------------------------

def test_fn2_tts_config_change_converges_active_old_group(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    ctx, _ = _install_via_adopt(
        monkeypatch, "qwen3-tts", [0], 1, "lease-cfg", 2, "plc_cfg")
    retries = []
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda entry=None: retries.append(copy.deepcopy(entry)))
    # 配置变更：不再包含旧组（改为其它 GPU）
    _configure_model(monkeypatch, "qwen3-tts", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5571, "gpu": 1}])
    imagehub._tts_groups_converge_config()
    entry = imagehub._tts_group_snapshot(lease_id="lease-cfg")
    assert entry is not None
    assert entry["accepting"] is False
    assert entry["stopping"] is True and entry["releasing"] is True
    assert entry["release_reason"] == "config_changed"
    # 仍在途（users=1）：不得立即启动释放
    assert retries == []
    # 请求结束 users→0：触发整组释放重试
    imagehub._tts_lease_put(ctx["token"])
    assert len(retries) == 1
    assert retries[0]["id"] == "lease-cfg"


def test_fn2_tts_config_apply_triggers_convergence(monkeypatch):
    called = []
    monkeypatch.setattr(imagehub, "_tts_groups_converge_config",
                        lambda: called.append("TTS"))
    monkeypatch.setattr(imagehub, "_img_groups_converge_config",
                        lambda: called.append("IMG"))
    monkeypatch.setattr(imagehub, "_apply_tts_worker_specs",
                        lambda *a, **k: False)
    monkeypatch.setattr(imagehub, "_save_settings", lambda: True)
    monkeypatch.setattr(imagehub, "_cluster_cfg_cache_save", lambda _d: None)
    monkeypatch.setattr(imagehub, "_cluster_cfg_validate", lambda d: {
        "IMG": {"enabled": True, "models": {}, "fallback": ""},
        "TTS": {"enabled": True, "models": {}, "tts_gpu_workers": {},
                "fallback": ""},
    })
    old_cfg = copy.deepcopy(imagehub._CLUSTER_CFG)
    try:
        imagehub._CLUSTER_CFG.update({"epoch": "", "revision": 0,
                                      "pending_restart": [],
                                      "pending_revisions": {},
                                      "pending_applied_at": {},
                                      "pending_ready_instances": {},
                                      "last_error": "", "retry_pending": False,
                                      "loaded": False})
        out = imagehub._cluster_cfg_apply({
            "epoch": "e1", "revision": 1, "server_id": "srv-x",
            "domains": {"IMG": {}, "TTS": {}}})
        assert out == "applied"
        assert "IMG" in called and "TTS" in called
    finally:
        imagehub._CLUSTER_CFG.clear()
        imagehub._CLUSTER_CFG.update(old_cfg)


# ---------------------------------------------------------------------------
# Task11 FI7：BFF /api/tts/unload 受信组头无本地组条目时停止/核验 legacy worker
# ---------------------------------------------------------------------------

def test_fi7_internal_group_unload_missing_entry_stops_legacy_or_fails(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0, 1],
                     {"0": 1, "1": 1}, 2, cards=1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0},
                         {"port": 5571, "gpu": 1}])
    monkeypatch.setattr(imagehub, "NODE_TOKEN", "node-tok")
    monkeypatch.setattr(imagehub, "TTS_DISPATCH_KEY", "gw-key")
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_tts_stop",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("must use gpu helper")))
    calls = []
    monkeypatch.setattr(imagehub, "_tts_stop_local_workers_for_gpus",
                        lambda gpus: calls.append(list(gpus)) or True)
    out = imagehub.api_tts_unload(_request(_trusted_internal_headers(gpus=(1,))))
    assert out["ok"] is True and out.get("already") is True
    assert out.get("stopped_local_gpus") == [1]
    assert calls == [[1]]
    # 核验失败不得返回 already，必须 503 fail-closed
    monkeypatch.setattr(imagehub, "_tts_stop_local_workers_for_gpus",
                        lambda gpus: False)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub.api_tts_unload(_request(_trusted_internal_headers(gpus=(1,))))
    assert ei.value.status_code == 503


# ---------------------------------------------------------------------------
# Task11 FI11：qwen 心跳 available 严格校验 specs/workers/gpus 一致
# ---------------------------------------------------------------------------

def test_fi11_qwen_heartbeat_available_requires_shape_match(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0, 1],
                     {"0": 1, "1": 1}, 2, cards=1)
    # 每卡配置 1 worker，但本地 TTS_WORKERS 只在 GPU0 有 1 个 worker：
    # GPU0 组匹配（available=true），GPU1 组缺 specs（available=false）
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    entries = imagehub._node_obs_tts_models(
        {"targets": {}, "hot": None, "loading": {}, "loading_total": 0,
         "groups": []})
    by = {e["group_id"]: e for e in entries}
    g0 = placement.make_group_id("TTS", [0])
    g1 = placement.make_group_id("TTS", [1])
    assert by[g0]["available"] is True
    assert by[g1]["available"] is False
    # 配置每卡 2 worker 但本地只有 1 个 worker：数量不匹配也不可用
    _configure_model(monkeypatch, "qwen3-tts", [0],
                     {"0": 2}, 2, cards=1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    entries = imagehub._node_obs_tts_models(
        {"targets": {}, "hot": None, "loading": {}, "loading_total": 0,
         "groups": []})
    assert len(entries) == 1 and entries[0]["available"] is False


# ---------------------------------------------------------------------------
# Node Minor：prepare_ready/preload/load 不误减并发请求的 pending/waiting
# ---------------------------------------------------------------------------

def test_minor_group_begin_without_pending_key_keeps_pending_counts(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    monkeypatch.setattr(imagehub, "_wait_asr_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_wait_image_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    monkeypatch.setattr(imagehub, "_asr_active_on_gpus", lambda gpus: 0)
    monkeypatch.setattr(imagehub, "_asr_groups_users_on_gpus",
                        lambda gpus: 0)
    monkeypatch.setattr(imagehub, "_tts_all_ready", lambda specs=None: True)
    with imagehub._TTS_LEASE_CV:
        entry = imagehub._tts_group_new_entry_locked(
            "lease-pk", 1, time.time() + 1800,
            {"placement_id": "plc-pk", "model": "qwen3-tts",
             "group_id": _group_id("qwen3-tts", [0]), "gpus": [0],
             "workers": 1, "mem_budget_mb": 0},
            [{"port": 5570, "gpu": 0}], users=2)
        entry["pending"] = 2
        entry["waiting_since"] = {"w1": time.monotonic(),
                                  "w2": time.monotonic()}
    # prepare_ready/preload/load 不带 pending_key：不得误减并发等待请求计数
    assert imagehub._tts_group_begin_request(1, entry) is True
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-pk"]
        assert cur["pending"] == 2
        assert set(cur["waiting_since"]) == {"w1", "w2"}
        cur["active"] = 0
    # 带 pending_key 的生成请求只清自己那个等待 key
    assert imagehub._tts_group_begin_request(
        1, entry, pending_key="w1") is True
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-pk"]
        assert cur["pending"] == 1
        assert set(cur["waiting_since"]) == {"w2"}
        cur["active"] = 0


# ---------------------------------------------------------------------------
# Task 2（0.40.17）：TTS 节点域级租约多模型支持
# ---------------------------------------------------------------------------

def _multi_model_center(models_resp):
    """按请求模型/workers/mem 返回中心 adopt 响应（同一域级 lease）。"""
    calls = []

    def center(path, payload, timeout=15):
        calls.append((path, copy.deepcopy(payload)))
        if path.endswith("/adopt"):
            m = payload["model"]
            return {
                "ok": True, "lease_id": "lease-dom", "epoch": 7,
                "server_id": "srv-tts", "domain": "TTS", "model": m,
                "group_id": payload["group_id"], "gpus": list(payload["gpus"]),
                "workers": payload["workers"],
                "mem_budget_mb": payload["mem_budget_mb"],
                "expires_at": time.time() + 1800,
            }
        if path.endswith("/release") or path.endswith("/renew"):
            return {"ok": True}
        raise AssertionError(path)

    return center, calls


def _configure_two_gateway_models(monkeypatch):
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "breeze-tts", [0], {"0": 2}, 2)
    imagehub._settings["tts_models"]["breeze-tts"]["mem"] = 256


def test_domain_lease_same_lease_multi_model_adopt_and_request_profile(monkeypatch):
    _configure_two_gateway_models(monkeypatch)
    center, calls = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    gid = placement.make_group_id("TTS", [0])
    ctx_i = imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_i", request_id="ri", attempt_id="ai")),
        "indextts2")
    ctx_b = imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="breeze-tts", gpus=(0,), workers=2, mem=256,
            placement_id="plc_b", request_id="rb", attempt_id="ab")),
        "breeze-tts")
    assert ctx_i["token"] == ctx_b["token"] == "lease-dom:7"
    assert ctx_b["model"] == "breeze-tts"
    assert ctx_b["workers"] == 2 and ctx_b["mem_budget_mb"] == 256
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["group_id"] == gid and entry["gpus"] == [0]
    assert entry["users"] == 2
    assert set(entry["models"]) == {"indextts2", "breeze-tts"}
    assert entry["models"]["indextts2"]["workers"] == 1
    assert entry["models"]["indextts2"]["mem_budget_mb"] == 0
    assert entry["models"]["breeze-tts"]["workers"] == 2
    assert entry["models"]["breeze-tts"]["mem_budget_mb"] == 256
    # 转发头按当前请求模型 profile，group_id/gpus 为域级租约身份
    hi = imagehub._tts_group_forward_headers(
        imagehub._tts_entry_view(entry, "indextts2"))
    hb = imagehub._tts_group_forward_headers(
        imagehub._tts_entry_view(entry, "breeze-tts"))
    assert hi["X-Aster-Group-Id"] == hb["X-Aster-Group-Id"] == gid
    assert hi["X-Aster-Gpus"] == hb["X-Aster-Gpus"] == "0"
    assert (hi["X-Aster-Model"], hi["X-Aster-Workers"],
            hi["X-Aster-Mem-Budget-Mb"]) == ("indextts2", "1", "0")
    assert (hb["X-Aster-Model"], hb["X-Aster-Workers"],
            hb["X-Aster-Mem-Budget-Mb"]) == ("breeze-tts", "2", "256")
    # api_tts_gw 转发第二模型：发请求模型 profile，不变量首模型
    import asyncio
    monkeypatch.setattr(imagehub, "_gw_caller",
                        lambda request: {"name": "admin", "role": "admin"})
    sent = {}

    class _Resp:
        status = 200
        headers = type("H", (), {"items": lambda self: [
            ("Content-Type", "audio/wav")]})()
        def read(self, n=None):
            return b"RIFFwav"
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    monkeypatch.setattr(
        imagehub._AGENT_OPENER, "open",
        lambda rq, timeout=None: (sent.update(
            headers={k.lower(): v for k, v in rq.header_items()},
            url=rq.full_url) or _Resp()))
    body = json.dumps({"model": "breeze-tts", "text": "hi"}).encode()
    hdr = _placement_headers(model="breeze-tts", gpus=(0,), workers=2,
                             mem=256, placement_id="plc_gw_b")
    hdr["X-Api-Key"] = "key"

    async def _recv():
        return {"type": "http.request", "body": body, "more_body": False}
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "https", "path": "/api/tts/gw/api/speak",
        "raw_path": b"/api/tts/gw/api/speak", "query_string": b"",
        "headers": [(k.lower().encode(), str(v).encode())
                    for k, v in hdr.items()],
        "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 5569),
        "session": {},
    }
    resp = asyncio.run(imagehub.api_tts_gw("api/speak", Request(scope, _recv)))
    assert resp.status_code == 200
    assert sent["headers"]["x-aster-group-id"] == gid
    assert sent["headers"]["x-aster-gpus"] == "0"
    assert sent["headers"]["x-aster-model"] == "breeze-tts"
    assert sent["headers"]["x-aster-workers"] == "2"
    assert sent["headers"]["x-aster-mem-budget-mb"] == "256"
    # 释放引用后 entry 保留（缓存）
    imagehub._tts_lease_put("lease-dom:7")
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["users"] == 1
    assert [p for p, _ in calls if p.endswith("/adopt")] == [
        "/api/cluster/lease/adopt"] * 3


def test_domain_lease_internal_resolve_and_extra_placements_share_entry(
        monkeypatch):
    _configure_two_gateway_models(monkeypatch)
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    gid = placement.make_group_id("TTS", [0])
    ctx_i = imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_i2", request_id="r2", attempt_id="a2")),
        "indextts2")
    assert ctx_i["token"] == "lease-dom:7"
    monkeypatch.setattr(imagehub, "NODE_TOKEN", "node-tok")
    monkeypatch.setattr(imagehub, "TTS_DISPATCH_KEY", "gw-key")
    # 受信内部回调未在本租约注册的其它模型：必须拒绝且不得 merge 写入
    req = _request(_trusted_internal_headers(
        model="breeze-tts", gpus=(0,), workers=2, mem=256))
    with pytest.raises(imagehub.HTTPException) as ei_unreg:
        imagehub._tts_request_group_context(req, "breeze-tts")
    assert ei_unreg.value.status_code == 409
    # 只读 add_ref=False 同样拒绝未注册模型且不写账本
    with pytest.raises(imagehub.HTTPException) as ei_ro_unreg:
        imagehub._tts_internal_group_resolve(
            req, "breeze-tts", require_accepting=False, add_ref=False)
    assert ei_ro_unreg.value.status_code == 409
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["users"] == 1
    assert set(entry["models"]) == {"indextts2"}
    assert "breeze-tts" not in entry.get("used_profiles", {})
    # 中心 placement 授权该模型后，同域 gid/gpus 内部回调命中同一 lease
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="breeze-tts", gpus=(0,), workers=2, mem=256,
            placement_id="plc_b2", request_id="rb2", attempt_id="ab2")),
        "breeze-tts")
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["users"] == 2
    assert set(entry["models"]) == {"indextts2", "breeze-tts"}
    ctx = imagehub._tts_request_group_context(req, "breeze-tts")
    assert ctx["token"] == "lease-dom:7"
    assert ctx["model"] == "breeze-tts"
    assert ctx["entry"]["group_id"] == gid
    assert ctx["group_map"]["breeze-tts"]["model"] == "breeze-tts"
    assert ctx["group_map"]["breeze-tts"]["workers"] == 2
    assert ctx["group_map"]["breeze-tts"]["mem_budget_mb"] == 256
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["users"] == 3
    # 本地 worker/mem 与配置不一致必须拒绝
    bad = _trusted_internal_headers(
        model="breeze-tts", gpus=(0,), workers=1, mem=256)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._tts_request_group_context(
            _request(bad), "breeze-tts")
    assert ei.value.status_code == 409
    # 额外 placement 同 lease 多模型：两个 placement 都 adopt 同一 entry
    hdr = _placement_headers(model="indextts2", gpus=(0,), workers=1, mem=0,
                             placement_id="plc_primary",
                             request_id="rp", attempt_id="ap")
    hdr["X-Aster-Extra-Placements"] = json.dumps([{
        "placement_id": "plc_extra_b", "request_id": "rx",
        "attempt_id": "ax", "model": "breeze-tts",
        "group_id": gid, "gpus": [0], "workers": 2, "mem_budget_mb": 256,
    }])
    ctx2 = imagehub._tts_request_group_context(_request(hdr), None)
    assert ctx2["model"] == "indextts2"
    assert set(ctx2["group_map"]) == {"indextts2", "breeze-tts"}
    same = ctx2["group_map"]["indextts2"]["id"]
    assert ctx2["group_map"]["breeze-tts"]["id"] == same
    assert ctx2["group_map"]["breeze-tts"]["workers"] == 2
    assert ctx2["extra_tokens"] == ["lease-dom:7"]
    assert ctx2["token"] == "lease-dom:7"
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["users"] == 5
    imagehub._tts_release_ctx_tokens(ctx2)
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["users"] == 3


def test_domain_lease_qwen_prepare_uses_current_specs_and_unloads_gateway(
        monkeypatch):
    _configure_two_gateway_models(monkeypatch)
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    # 先 adopt 网关模型（首模型 compat），再 adopt qwen 到同一 lease
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_g1", request_id="rg1", attempt_id="ag1")),
        "indextts2")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="qwen3-tts", gpus=(0,), workers=1, mem=0,
            placement_id="plc_q1", request_id="rq1", attempt_id="aq1")),
        "qwen3-tts")
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["model"] == "indextts2"  # 兼容字段仍是首模型
    assert entry["models"]["qwen3-tts"]["worker_specs"] == [
        {"port": 5570, "gpu": 0}]
    monkeypatch.setattr(imagehub, "_wait_asr_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_wait_image_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    monkeypatch.setattr(imagehub, "_asr_active_on_gpus", lambda gpus: 0)
    monkeypatch.setattr(imagehub, "_asr_groups_users_on_gpus", lambda gpus: 0)
    monkeypatch.setattr(imagehub, "_tts_all_ready", lambda specs=None: False)
    monkeypatch.setattr(imagehub, "_image_busy", lambda gpus=None: False)
    monkeypatch.setattr(imagehub, "_image_release_for_asr",
                        lambda gpus=None: None)
    started = []
    monkeypatch.setattr(
        imagehub, "_tts_start",
        lambda timeout=300, specs=None: started.append(
            [dict(w) for w in (specs or [])]) or True)
    unloads = []
    unblocks = []

    def gw_json(path, method="GET", timeout=10, payload=None):
        if path == "/api/unload":
            unloads.append(copy.deepcopy(payload))
            tok = payload["hold_token"]
            return {"ok": True, "hard": True, "hold": True, "blocked": True,
                    "skipped": [], "hold_token": tok, "operation_id": tok,
                    "generation": 1, "models": [payload["model"]]}
        if path == "/api/unblock":
            unblocks.append(payload["hold_token"])
            return {"ok": True, "hold_token": payload["hold_token"]}
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    view = imagehub._tts_entry_view(entry, "qwen3-tts")
    assert imagehub._tts_group_begin_request(1, view) is True
    assert started == [[{"port": 5570, "gpu": 0}]]
    assert len(unloads) == 1
    up = unloads[0]
    assert up["model"] == "indextts2"
    assert up["group_id"] == placement.make_group_id("TTS", [0])
    assert up["gpus"] == [0]
    assert up["workers"] == 1 and up["mem_budget_mb"] == 0
    assert unblocks == [up["hold_token"]]
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-dom"]
        assert cur["active"] == 1
        assert cur["model_active"]["qwen3-tts"] == 1
        assert cur["model_active"]["indextts2"] == 0
    imagehub._tts_end_request(group=view)
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-dom"]
        assert cur["active"] == 0
        assert cur["model_active"]["qwen3-tts"] == 0


def test_domain_lease_switch_qwen_to_gateway_stops_local_workers(monkeypatch):
    _configure_two_gateway_models(monkeypatch)
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 2}, 2)
    workers = [{"port": 5570, "gpu": 0}, {"port": 5571, "gpu": 0}]
    monkeypatch.setattr(imagehub, "TTS_WORKERS", workers)
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="qwen3-tts", gpus=(0,), workers=2, mem=0,
            placement_id="plc_qs", request_id="rqs", attempt_id="aqs")),
        "qwen3-tts")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_is", request_id="ris", attempt_id="ais")),
        "indextts2")
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    imagehub._tts["workers"] = {
        5570: {"proc": None, "pid": None, "state": "ready", "error": None,
               "gpu": 0},
        5571: {"proc": None, "pid": None, "state": "ready", "error": None,
               "gpu": 0},
    }
    imagehub._tts["state"] = "ready"
    monkeypatch.setattr(imagehub, "_tts_json",
                        lambda path, timeout=2, port=None: {"active": 0,
                                                            "pending": 0})
    stopped = []
    monkeypatch.setattr(imagehub, "_tts_stop",
                        lambda *a, **k: stopped.append(
                            [dict(w) for w in (k.get("specs") or [])]))
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    view = imagehub._tts_entry_view(entry, "indextts2")
    assert imagehub._tts_needs_local_qwen_switch(view, [0]) is True
    assert imagehub._tts_stop_local_workers_for_switch([0], timeout=1) is True
    assert [w["port"] for w in stopped[0]] == [5570, 5571]
    assert len(stopped) == 1


def test_heartbeat_same_gid_multi_models_independent(monkeypatch):
    _configure_two_gateway_models(monkeypatch)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 2}])
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_hi", request_id="rhi", attempt_id="ahi")),
        "indextts2")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="breeze-tts", gpus=(0,), workers=2, mem=256,
            placement_id="plc_hb", request_id="rhb", attempt_id="ahb")),
        "breeze-tts")
    gid = placement.make_group_id("TTS", [0])
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-dom"]
        cur["active"] = 1
        cur["pending"] = 1
        cur["model_active"]["breeze-tts"] = 1
        cur["model_pending"]["breeze-tts"] = 1
    snap = {"targets": {}, "hot": "breeze-tts", "loading": {},
            "loading_total": 0, "groups": [
                {"model": "indextts2", "group_id": gid, "gpus": [0],
                 "workers": 1, "actual_gpus": [], "loaded": False,
                 "active": 0, "queue": 0, "oldest_wait_s": 0.0,
                 "available": True, "placement_adopt": 1,
                 "center_placement": 1},
                {"model": "breeze-tts", "group_id": gid, "gpus": [0],
                 "workers": 2, "actual_gpus": [0], "loaded": True,
                 "active": 1, "queue": 1, "oldest_wait_s": 3.0,
                 "available": True, "placement_adopt": 1,
                 "center_placement": 1},
            ]}
    rows = imagehub._node_obs_tts_models(snap)
    by = {r["model"]: r for r in rows}
    assert set(by) == {"indextts2", "breeze-tts"}
    assert by["indextts2"]["group_id"] == by["breeze-tts"]["group_id"] == gid
    i = by["indextts2"]
    b = by["breeze-tts"]
    assert i["loaded"] is False and i["actual_gpus"] == []
    assert i["available"] is True and i["workers"] == 1
    assert i["active"] == 0 and i["queue"] == 0
    assert b["loaded"] is True and b["actual_gpus"] == [0]
    assert b["available"] is True and b["workers"] == 2
    assert b["active"] == 1 and b["queue"] == 1
    for r in rows:
        assert placement.parse_model_heartbeat(r) is not None


def test_heartbeat_qwen_and_gateway_model_shared_lease_not_duplicated(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="qwen3-tts", gpus=(0,), workers=1, mem=0,
            placement_id="plc_hq", request_id="rhq", attempt_id="ahq")),
        "qwen3-tts")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_hi2", request_id="rhi2", attempt_id="ahi2")),
        "indextts2")
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-dom"]
        cur["active"] = 1
        cur["model_active"]["qwen3-tts"] = 1
    imagehub._tts["workers"] = {5570: {
        "proc": _fake_proc(9100), "pid": 9100, "state": "ready",
        "error": None, "gpu": 0, "adopted": [], "adopt_scan_unknown": False}}
    imagehub._tts["state"] = "ready"
    gid = placement.make_group_id("TTS", [0])
    snap = {"targets": {}, "hot": None, "loading": {}, "loading_total": 0,
            "groups": [{"model": "indextts2", "group_id": gid, "gpus": [0],
                        "workers": 1, "actual_gpus": [], "loaded": False,
                        "active": 0, "queue": 0, "oldest_wait_s": 0.0,
                        "available": True, "placement_adopt": 1,
                        "center_placement": 1}]}
    rows = imagehub._node_obs_tts_models(snap)
    by = {r["model"]: r for r in rows}
    assert set(by) == {"qwen3-tts", "indextts2"}
    q = by["qwen3-tts"]
    i = by["indextts2"]
    assert q["group_id"] == i["group_id"] == gid
    assert q["loaded"] is True and q["actual_gpus"] == [0]
    assert q["active"] == 1
    assert i["loaded"] is False and i["actual_gpus"] == []
    assert i["active"] == 0 and i["queue"] == 0


def test_domain_lease_release_covers_all_models_and_qwen_specs(monkeypatch):
    _configure_two_gateway_models(monkeypatch)
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 2}, 2)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0},
                         {"port": 5571, "gpu": 0}])
    center, center_calls = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    # qwen 先 adopt，验证释放顺序仍先非 qwen 网关模型再 qwen
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="qwen3-tts", gpus=(0,), workers=2, mem=0,
            placement_id="plc_rq", request_id="rrq", attempt_id="arq")),
        "qwen3-tts")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_ri", request_id="rri", attempt_id="ari")),
        "indextts2")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="breeze-tts", gpus=(0,), workers=2, mem=256,
            placement_id="plc_rb", request_id="rrb", attempt_id="arb")),
        "breeze-tts")
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    gid = entry["group_id"]
    # 放掉全部引用并触发整组释放
    imagehub._tts_lease_put("lease-dom:7")
    imagehub._tts_lease_put("lease-dom:7")
    imagehub._tts_lease_put("lease-dom:7")
    retries = []
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda entry=None: retries.append(copy.deepcopy(entry)))
    assert imagehub._tts_group_request_release(gid) is True
    assert len(retries) == 1
    stopped = []
    stopped_verify = []
    monkeypatch.setattr(imagehub, "_tts_stop",
                        lambda *a, **k: stopped.append(
                            [dict(w) for w in (k.get("specs") or [])]))
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: stopped_verify.append(
                            [dict(w) for w in (specs or [])]) or True)
    monkeypatch.setattr(imagehub, "_tts_gpu_release_verified", lambda _e: True)
    queue_models, health_models, unloads, unblocks = [], [], [], []

    def gw_json(path, method="GET", timeout=10, payload=None):
        import urllib.parse as _up
        if path.startswith("/api/queue"):
            q = _up.parse_qs(_up.urlsplit(path).query)
            queue_models.append((q.get("model", [""])[0],
                                 q.get("workers", [""])[0],
                                 q.get("mem_budget_mb", [""])[0],
                                 q.get("group_id", [""])[0]))
            m = q.get("model", [""])[0]
            return {"targets": {m: {"active": 0, "waiting": 0}},
                    "loading_total": 0}
        if path.startswith("/health"):
            q = _up.parse_qs(_up.urlsplit(path).query)
            m = q.get("model", [""])[0]
            health_models.append((m, q.get("workers", [""])[0],
                                  q.get("mem_budget_mb", [""])[0]))
            return {"ok": True, "resident": None, "workers": {m: 0},
                    "loading_total": 0, "hard_release_budget_s": 120,
                    "hold_state": "held", "hold_generation": 1,
                    "blocked": {m: True}}
        if path == "/api/unload":
            unloads.append(copy.deepcopy(payload))
            tok = payload["hold_token"]
            return {"ok": True, "hold": True, "blocked": True,
                    "hold_token": tok, "generation": 1, "skipped": []}
        if path == "/api/unblock":
            unblocks.append(payload["hold_token"])
            return {"ok": True, "hold_token": payload["hold_token"]}
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json)
    assert imagehub._tts_group_release_current("lease-dom", 7) is True
    assert imagehub._tts_group_snapshot(lease_id="lease-dom") is None
    # qwen 本地 worker specs 覆盖该卡全部 worker 并核验全停
    assert len(stopped) == 1
    assert [w["port"] for w in stopped[0]] == [5570, 5571]
    assert stopped_verify and [w["port"] for w in stopped_verify[0]] == [
        5570, 5571]
    # 网关各模型按自身 profile 构造 scope 调用
    unload_by = {u["model"]: u for u in unloads}
    assert set(unload_by) == {"indextts2", "breeze-tts", "qwen3-tts"}
    assert [u["model"] for u in unloads][-1] == "qwen3-tts"
    assert [u["model"] for u in unloads][:2] == ["indextts2", "breeze-tts"]
    assert unload_by["indextts2"]["workers"] == 1
    assert unload_by["indextts2"]["mem_budget_mb"] == 0
    assert unload_by["breeze-tts"]["workers"] == 2
    assert unload_by["breeze-tts"]["mem_budget_mb"] == 256
    assert unload_by["qwen3-tts"]["workers"] == 2
    assert all(u["group_id"] == gid and u["gpus"] == [0]
               for u in unload_by.values())
    qset = {x[0] for x in queue_models}
    assert qset == {"indextts2", "breeze-tts", "qwen3-tts"}
    assert ("breeze-tts", "2", "256") in [
        (m, w, mem) for m, w, mem, _ in queue_models
        if m == "breeze-tts"]
    hmap = {m: (w, mem) for m, w, mem in health_models}
    assert hmap["breeze-tts"] == ("2", "256")
    assert hmap["indextts2"] == ("1", "0")
    assert hmap["qwen3-tts"] == ("2", "0")
    assert len(set(unblocks)) == 3
    assert [c for c in center_calls if c[0].endswith("/release")] == [
        ("/api/cluster/lease/release",
         {"lease_id": "lease-dom", "epoch": 7, "domain": "TTS"})]


def test_config_convergence_shared_lease_keeps_until_no_model_supports(
        monkeypatch):
    _configure_two_gateway_models(monkeypatch)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 2}])
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_ci", request_id="rci", attempt_id="aci")),
        "indextts2")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="breeze-tts", gpus=(0,), workers=2, mem=256,
            placement_id="plc_cb", request_id="rcb", attempt_id="acb")),
        "breeze-tts")
    # 仍有引用（在途）时禁用 indextts2：不得移除在途模型；租约继续保留
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1,
                     enabled=False)
    imagehub._tts_groups_converge_config()
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["accepting"] is True
    assert entry["stopping"] is False and entry["releasing"] is False
    assert set(entry["models"]) == {"indextts2", "breeze-tts"}
    # 引用归零后再次收敛：移除禁用的首模型 indextts2，兼容字段同步到 breeze
    imagehub._tts_lease_put("lease-dom:7")
    imagehub._tts_lease_put("lease-dom:7")
    imagehub._tts_groups_converge_config()
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["accepting"] is True
    assert entry["stopping"] is False and entry["releasing"] is False
    assert set(entry["models"]) == {"breeze-tts"}
    assert entry["model"] == "breeze-tts"
    assert entry["workers"] == 2 and entry["mem_budget_mb"] == 256
    assert "indextts2" in entry["used_profiles"]
    # 再禁用 breeze：无任何启用模型支持该卡集 -> 整组停止新放置进入释放
    _configure_model(monkeypatch, "breeze-tts", [0], {"0": 2}, 2,
                     enabled=False)
    retries = []
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda entry=None: retries.append(copy.deepcopy(entry)))
    imagehub._tts_groups_converge_config()
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["accepting"] is False
    assert entry["stopping"] is True and entry["releasing"] is True
    assert entry["models"] == {}
    # used_profiles 保留曾使用模型用于后续释放/卸载
    assert set(entry["used_profiles"]) == {"indextts2", "breeze-tts"}


# ---------------------------------------------------------------------------
# Task 2 审查修复补充：C1/C2/I1-I6 与 Minor
# ---------------------------------------------------------------------------

def _mock_release_gateway(events, model_gens, fail_unload=None,
                          fail_unblock=None, health_extra=None):
    import urllib.parse as _up
    state = {"unload_ok": [], "unblock_fail": set(fail_unblock or ())}

    def gw_json(path, method="GET", timeout=10, payload=None):
        if path.startswith("/api/queue"):
            q = _up.parse_qs(_up.urlsplit(path).query)
            m = q.get("model", [""])[0]
            events.append(("queue", m, q.get("workers", [""])[0],
                           q.get("mem_budget_mb", [""])[0]))
            return {"targets": {m: {"active": 0, "waiting": 0}},
                    "loading_total": 0}
        if path.startswith("/health"):
            q = _up.parse_qs(_up.urlsplit(path).query)
            m = q.get("model", [""])[0]
            gen = model_gens.get(m, 1)
            events.append(("health", m))
            out = {"ok": True, "resident": None, "workers": {m: 0},
                   "loading_total": 0, "hard_release_budget_s": 120,
                   "hold_state": "held", "hold_generation": gen,
                   "blocked": {m: True}}
            if health_extra:
                out.update(health_extra(m))
            return out
        if path == "/api/unload":
            m = payload["model"]
            events.append(("unload", m, payload["workers"],
                           payload["mem_budget_mb"], payload["hold_token"]))
            if fail_unload is not None:
                r = fail_unload(payload)
                if r is not None:
                    raise RuntimeError(r)
            tok = payload["hold_token"]
            state["unload_ok"].append(tok)
            gen = len(state["unload_ok"])
            model_gens[m] = gen
            return {"ok": True, "hold": True, "blocked": True,
                    "hold_token": tok, "generation": gen, "skipped": []}
        if path == "/api/unblock":
            tok = payload["hold_token"]
            if tok in state["unblock_fail"]:
                state["unblock_fail"].discard(tok)
                events.append(("unblock_fail", tok))
                raise RuntimeError("unblock lost")
            events.append(("unblock", tok))
            return {"ok": True, "hold_token": tok}
        raise AssertionError(path)

    return gw_json, state


def test_release_order_gateway_before_qwen_and_failure_retry(monkeypatch):
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 2}, 2)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0},
                         {"port": 5571, "gpu": 0}])
    center, center_calls = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    # qwen 先 adopt、网关模型后 adopt：释放仍必须先网关后 qwen
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="qwen3-tts", gpus=(0,), workers=2, mem=0,
            placement_id="plc_oq", request_id="roq", attempt_id="aoq")),
        "qwen3-tts")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_oi", request_id="roi", attempt_id="aoi")),
        "indextts2")
    imagehub._tts_lease_put("lease-dom:7")
    imagehub._tts_lease_put("lease-dom:7")
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    gid = entry["group_id"]
    events = []
    model_gens = {}
    fail = {"v": True}

    def fail_unload(payload):
        if fail["v"] and payload["model"] == "indextts2":
            return "gateway unload boom"
        return None

    gw_json, _ = _mock_release_gateway(
        events, model_gens, fail_unload=fail_unload)
    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json)
    monkeypatch.setattr(imagehub, "_tts_gpu_release_verified",
                        lambda _e: True)
    stopped = []
    monkeypatch.setattr(
        imagehub, "_tts_stop",
        lambda *a, **k: (events.append(("stop",))
                         or stopped.append(k.get("specs"))))
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda *a, **k: None)
    assert imagehub._tts_group_request_release(gid) is True
    # 第一次：非 qwen 网关模型卸载失败 -> 不得停本地 qwen/卸载 qwen/释放中心
    assert imagehub._tts_group_release_current("lease-dom", 7) is False
    assert not [e for e in events if e[0] == "stop"]
    assert not [e for e in events if e[0] == "unload"
                and e[1] == "qwen3-tts"]
    assert not [c for c in center_calls if c[0].endswith("/release")]
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry is not None
    first_tok = entry["hold_tokens"]["indextts2"]["token"]
    # 第二次：恢复成功后按 indextts2 -> qwen 顺序；本地 stop 位于两者之间
    fail["v"] = False
    events.clear()
    assert imagehub._tts_group_release_current("lease-dom", 7) is True
    unload_models = [e[1] for e in events if e[0] == "unload"]
    assert unload_models == ["indextts2", "qwen3-tts"]
    idx_unload_i = next(i for i, e in enumerate(events)
                        if e[0] == "unload" and e[1] == "indextts2")
    idx_stop = next(i for i, e in enumerate(events) if e[0] == "stop")
    idx_unload_q = next(i for i, e in enumerate(events)
                        if e[0] == "unload" and e[1] == "qwen3-tts")
    assert idx_unload_i < idx_stop < idx_unload_q
    unload_i = next(e for e in events
                    if e[0] == "unload" and e[1] == "indextts2")
    assert unload_i[4] == first_tok  # 重试复用同 scope hold token
    assert [w["port"] for w in stopped[0]] == [5570, 5571]
    assert [c for c in center_calls if c[0].endswith("/release")] == [
        ("/api/cluster/lease/release",
         {"lease_id": "lease-dom", "epoch": 7, "domain": "TTS"})]
    assert imagehub._tts_group_snapshot(lease_id="lease-dom") is None


def test_release_scope_only_used_models_not_unused_local_config(monkeypatch):
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "breeze-tts", [0], {"0": 2}, 2,
                     enabled=True)
    center, center_calls = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    # 只 adopt indextts2；breeze 虽配置在同卡但从未使用，不得纳入释放范围
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_u1", request_id="ru1", attempt_id="au1")),
        "indextts2")
    imagehub._tts_lease_put("lease-dom:7")
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    with imagehub._TTS_LEASE_CV:
        entry = imagehub._TTS_GROUPS["lease-dom"]
        entry.update(stopping=True, accepting=False, releasing=True,
                     release_token="lease-dom:7")
    events = []
    model_gens = {}
    gw_json, _ = _mock_release_gateway(events, model_gens)
    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json)
    monkeypatch.setattr(imagehub, "_tts_gpu_release_verified", lambda _e: True)
    monkeypatch.setattr(imagehub, "_tts_stop", lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    assert imagehub._tts_group_release_current("lease-dom", 7) is True
    unloaded = [e[1] for e in events if e[0] == "unload"]
    assert unloaded == ["indextts2"]
    assert all("breeze-tts" not in str(e) for e in events)


def test_release_retry_scope_change_unblocks_old_token_and_ghost(monkeypatch):
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    center, center_calls = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_s1", request_id="rs1", attempt_id="as1")),
        "indextts2")
    imagehub._tts_lease_put("lease-dom:7")
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-dom"]
        cur.update(stopping=True, accepting=False, releasing=True,
                   release_token="lease-dom:7")
    events = []
    model_gens = {}
    verify = {"ok": False}
    gw_json, state = _mock_release_gateway(events, model_gens)
    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json)
    monkeypatch.setattr(imagehub, "_tts_gpu_release_verified",
                        lambda _e: verify["ok"])
    monkeypatch.setattr(imagehub, "_tts_stop", lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    # 第一次：卸载成功但显存核验失败 -> 中断，token t1 按旧 scope 保存
    assert imagehub._tts_group_release_current("lease-dom", 7) is False
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    rec1 = entry["hold_tokens"]["indextts2"]
    t1 = rec1["token"]
    assert rec1["scope"]["workers"] == 1
    # 新增已消失模型遗留 token，必须最终清理
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lease-dom"]["hold_tokens"]["ghost"] = {
            "token": "t_ghost",
            "scope": {"model": "ghost", "group_id": entry["group_id"],
                      "gpus": [0], "workers": 1, "mem_budget_mb": 0}}
    # 配置变更 shape（workers 1 -> 2），重试时先用旧 token unblock 再换新
    _configure_model(monkeypatch, "indextts2", [0], {"0": 2}, 2)
    verify["ok"] = True
    events.clear()
    # 先让旧 token unblock 失败一次：保留旧 token，不提前换新/不卸载新 scope
    state["unblock_fail"].add(t1)
    assert imagehub._tts_group_release_current("lease-dom", 7) is False
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["hold_tokens"]["indextts2"]["token"] == t1
    assert not [e for e in events if e[0] == "unload"]
    events.clear()
    assert imagehub._tts_group_release_current("lease-dom", 7) is True
    unm_block = [e for e in events if e[0] == "unblock"]
    assert any(e[1] == t1 for e in unm_block)
    assert any(e[1] == "t_ghost" for e in unm_block)
    unloads = [e for e in events if e[0] == "unload"]
    assert len(unloads) == 1
    assert unloads[0][1] == "indextts2"
    assert unloads[0][2] == 2  # 新 scope workers=2
    assert unloads[0][4] != t1
    # 旧 token/ghost 必须在换新卸载前 unblock
    idx_old_unblock = next(i for i, e in enumerate(events)
                           if e[0] == "unblock" and e[1] == t1)
    idx_new_unload = next(i for i, e in enumerate(events)
                          if e[0] == "unload")
    assert idx_old_unblock < idx_new_unload
    assert imagehub._tts_group_snapshot(lease_id="lease-dom") is None


def test_switch_hold_token_retry_same_and_scope_change(monkeypatch):
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_sh", request_id="rsh", attempt_id="ash")),
        "indextts2")
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    gid = entry["group_id"]
    unloads = []
    unblocks = []
    state = {"fail_unblock": True}

    def gw_json(path, method="GET", timeout=10, payload=None):
        if path == "/api/unload":
            unloads.append(copy.deepcopy(payload))
            tok = payload["hold_token"]
            return {"ok": True, "hold": True, "blocked": True,
                    "hold_token": tok, "generation": 1, "skipped": []}
        if path == "/api/unblock":
            tok = payload["hold_token"]
            if state["fail_unblock"]:
                raise RuntimeError("unblock lost")
            unblocks.append(tok)
            return {"ok": True, "hold_token": tok}
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json)
    deadline = time.time() + 10
    assert imagehub._tts_unload_gateway_models_for_qwen(
        entry, [0], deadline) is False
    assert len(unloads) == 1
    t1 = unloads[0]["hold_token"]
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    rec = entry["switch_hold_tokens"]["indextts2"]
    assert rec["token"] == t1
    assert rec["scope"] == {"model": "indextts2", "group_id": gid,
                            "gpus": [0], "workers": 1,
                            "mem_budget_mb": 0}
    # 同 scope 重试：复用同 token unblock，不重复 unload
    state["fail_unblock"] = False
    assert imagehub._tts_unload_gateway_models_for_qwen(
        entry, [0], deadline) is True
    assert len(unloads) == 1
    assert unblocks == [t1]
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["switch_hold_tokens"] == {}
    # scope 变化（workers 1 -> 2）：先 unblock 旧 token 再按新 scope unload
    state["fail_unblock"] = True
    assert imagehub._tts_unload_gateway_models_for_qwen(
        entry, [0], deadline) is False
    t_old = unloads[-1]["hold_token"]
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-dom"]
        cur["models"]["indextts2"]["workers"] = 2
    state["fail_unblock"] = False
    unblocks.clear()
    assert imagehub._tts_unload_gateway_models_for_qwen(
        entry, [0], deadline) is True
    assert unblocks[0] == t_old
    assert len(unloads) == 3
    assert unloads[-1]["workers"] == 2
    assert unloads[-1]["hold_token"] != t_old
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["switch_hold_tokens"] == {}


def test_switch_waits_other_models_pending_and_status_probe_fail_closed(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="qwen3-tts", gpus=(0,), workers=1, mem=0,
            placement_id="plc_pq", request_id="rpq", attempt_id="apq")),
        "qwen3-tts")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_pi", request_id="rpi", attempt_id="api")),
        "indextts2")
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    imagehub._tts["workers"] = {
        5570: {"proc": None, "pid": None, "state": "ready",
               "error": None, "gpu": 0}}
    imagehub._tts["state"] = "ready"
    stopped = []
    monkeypatch.setattr(imagehub, "_tts_stop",
                        lambda *a, **k: stopped.append(k.get("specs")))
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    # 其它模型 pending 未归零：切换必须等待超时失败，不能停 worker
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-dom"]
        cur["model_pending"]["qwen3-tts"] = 1
        cur["pending"] = 1
    assert imagehub._tts_stop_local_workers_for_switch(
        [0], timeout=0.12, entry=entry, model="indextts2") is False
    assert stopped == []
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-dom"]
        cur["model_pending"]["qwen3-tts"] = 0
        cur["pending"] = 0
    # /api/status 探针失败/非 dict：fail-closed busy，不得停 worker
    monkeypatch.setattr(imagehub, "_tts_json",
                        lambda path, timeout=2, port=None: None)
    assert imagehub._tts_stop_local_workers_for_switch(
        [0], timeout=0.5, entry=entry, model="indextts2") is False
    monkeypatch.setattr(imagehub, "_tts_json",
                        lambda path, timeout=2, port=None: "bad-probe")
    assert imagehub._tts_stop_local_workers_for_switch(
        [0], timeout=0.5, entry=entry, model="indextts2") is False
    assert stopped == []
    # 正常空闲后停止；GPU 残留核验失败必须 fail-closed
    monkeypatch.setattr(imagehub, "_tts_json",
                        lambda path, timeout=2, port=None: {"active": 0,
                                                            "pending": 0})
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(9001, 0)])
    monkeypatch.setattr(imagehub, "_read_proc_argv",
                        lambda pid: ["python", "-m", "tts_service.app"])
    assert imagehub._tts_stop_local_workers_for_switch(
        [0], timeout=0.5, entry=entry, model="indextts2") is False
    assert len(stopped) == 1
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    assert imagehub._tts_stop_local_workers_for_switch(
        [0], timeout=0.5, entry=entry, model="indextts2") is True
    # _tts_group_begin_request 侧：其它模型 pending 时同样超时不启动
    monkeypatch.setattr(imagehub, "_wait_asr_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_wait_image_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    monkeypatch.setattr(imagehub, "_asr_active_on_gpus", lambda gpus: 0)
    monkeypatch.setattr(imagehub, "_asr_groups_users_on_gpus", lambda gpus: 0)
    monkeypatch.setattr(imagehub, "_tts_all_ready", lambda specs=None: False)
    monkeypatch.setattr(imagehub, "_image_busy", lambda gpus=None: False)
    monkeypatch.setattr(imagehub, "_image_release_for_asr",
                        lambda gpus=None: None)
    starts = []
    monkeypatch.setattr(
        imagehub, "_tts_start",
        lambda timeout=300, specs=None: starts.append(specs) or True)
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lease-dom"]["model_pending"]["indextts2"] = 1
    view = imagehub._tts_entry_view(entry, "qwen3-tts")
    assert imagehub._tts_group_begin_request(0.12, view) is False
    assert starts == []
    assert "让路超时" in (imagehub._tts.get("error") or "")


def test_converge_in_flight_keeps_model_and_disabled_release_scope(
        monkeypatch):
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "breeze-tts", [0], {"0": 2}, 2)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 2}])
    center, center_calls = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_ci2", request_id="rci2", attempt_id="aci2")),
        "indextts2")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="breeze-tts", gpus=(0,), workers=2, mem=0,
            placement_id="plc_cb2", request_id="rcb2", attempt_id="acb2")),
        "breeze-tts")
    imagehub._tts_lease_put("lease-dom:7")
    imagehub._tts_lease_put("lease-dom:7")
    # breeze 有在途 active：禁用 breeze 时不得移除，且保留租约（indextts2 仍支持）
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-dom"]
        cur["model_active"]["breeze-tts"] = 1
        cur["active"] = 1
    _configure_model(monkeypatch, "breeze-tts", [0], {"0": 2}, 2,
                     enabled=False)
    imagehub._tts_groups_converge_config()
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["stopping"] is False and entry["releasing"] is False
    assert "breeze-tts" in entry["models"]
    # active 归零后再收敛：breeze 移除但仍保留在 used_profiles
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-dom"]
        cur["model_active"]["breeze-tts"] = 0
        cur["active"] = 0
    imagehub._tts_groups_converge_config()
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert set(entry["models"]) == {"indextts2"}
    assert "breeze-tts" in entry["used_profiles"]
    # 全部禁用后收敛 -> 整组 releasing，release scope 仍包含曾使用的 breeze
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1,
                     enabled=False)
    imagehub._tts_groups_converge_config()
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["stopping"] is True and entry["releasing"] is True
    assert entry["models"] == {}
    events = []
    gw_json, _ = _mock_release_gateway(events, {})
    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json)
    monkeypatch.setattr(imagehub, "_tts_gpu_release_verified", lambda _e: True)
    monkeypatch.setattr(imagehub, "_tts_stop", lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    assert imagehub._tts_group_release_current("lease-dom", 7) is True
    unloaded = {e[1] for e in events if e[0] == "unload"}
    assert unloaded == {"indextts2", "breeze-tts"}
    assert [c for c in center_calls if c[0].endswith("/release")]


def test_item_group_without_extra_placement_rejects_cross_model(monkeypatch):
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "breeze-tts", [0], {"0": 2}, 2)
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_ig", request_id="rig", attempt_id="aig")),
        "indextts2")
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    view_i = imagehub._tts_entry_view(entry, "indextts2")
    assert imagehub._tts_item_group(
        "indextts2", entry, {"indextts2": view_i}) is view_i
    # 未在本请求 group_map/extra placement 授权的其它模型必须拒绝
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._tts_item_group("breeze-tts", entry, {"indextts2": view_i})
    assert ei.value.status_code == 503
    # 即使 entry.models 有该模型，也不得 fallback 放行
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lease-dom"]["models"]["breeze-tts"] = {
            "workers": 2, "mem_budget_mb": 0, "worker_specs": []}
    with pytest.raises(imagehub.HTTPException) as ei2:
        imagehub._tts_item_group("breeze-tts", entry, None)
    assert ei2.value.status_code == 503
    # 无 group_map 时模型与 entry 当前 model 一致仍允许兼容
    assert imagehub._tts_item_group("indextts2", entry, None).get(
        "model") == "indextts2"


def test_internal_callback_missing_mem_and_readonly_no_merge(monkeypatch):
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    imagehub._settings["tts_models"]["indextts2"]["mem"] = 512
    _configure_model(monkeypatch, "breeze-tts", [0], {"0": 2}, 2)
    imagehub._settings["tts_models"]["breeze-tts"]["mem"] = 256
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=512,
            placement_id="plc_mm", request_id="rmm", attempt_id="amm")),
        "indextts2")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="breeze-tts", gpus=(0,), workers=2, mem=256,
            placement_id="plc_mmb", request_id="rmmb", attempt_id="ammb")),
        "breeze-tts")
    monkeypatch.setattr(imagehub, "NODE_TOKEN", "node-tok")
    monkeypatch.setattr(imagehub, "TTS_DISPATCH_KEY", "gw-key")
    gid = placement.make_group_id("TTS", [0])
    # 缺省 mem 头（不回退强制 0==512）：内部回调应通过且 profile 记录真实 mem
    hdr = _trusted_internal_headers(model="indextts2", gpus=(0,), workers=1)
    hdr.pop("X-Aster-Mem-Budget-Mb", None)
    ctx = imagehub._tts_request_group_context(_request(hdr), "indextts2")
    assert ctx["token"] == "lease-dom:7"
    assert ctx["profile"]["mem_budget_mb"] == 512
    assert ctx["group_map"]["indextts2"]["mem_budget_mb"] == 512
    # 显式携带错误 mem 仍必须拒绝
    bad = _trusted_internal_headers(model="indextts2", gpus=(0,), workers=1)
    bad["X-Aster-Mem-Budget-Mb"] = "999"
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._tts_request_group_context(_request(bad), "indextts2")
    assert ei.value.status_code == 409
    # 只读 add_ref=False：校验通过但不写 entry.models/counters/users
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-dom"]
        before_models = copy.deepcopy(cur["models"])
        before_active = copy.deepcopy(cur["model_active"])
        before_pending = copy.deepcopy(cur["model_pending"])
        before_users = int(cur["users"])
    roi = _trusted_internal_headers(model="breeze-tts", gpus=(0,), workers=2,
                                    mem=256)
    res = imagehub._tts_internal_group_resolve(
        _request(roi), "breeze-tts", require_accepting=False,
        add_ref=False)
    assert res["entry"]["id"] == "lease-dom"
    assert res["profile"]["workers"] == 2
    assert res["profile"]["mem_budget_mb"] == 256
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-dom"]
        assert cur["models"] == before_models
        assert cur["model_active"] == before_active
        assert cur["model_pending"] == before_pending
        assert int(cur["users"]) == before_users


def test_adopt_shape_conflict_same_epoch_creates_releasable_orphan(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "cosyvoice3", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))

    def center(path, payload, timeout=15):
        if path.endswith("/adopt"):
            m = payload["model"]
            return {"ok": True, "lease_id": "lease-dom", "epoch": 7,
                    "server_id": "srv-tts", "domain": "TTS", "model": m,
                    "group_id": payload["group_id"],
                    "gpus": list(payload["gpus"]),
                    "workers": payload["workers"],
                    "mem_budget_mb": payload["mem_budget_mb"],
                    "expires_at": time.time() + 1800}
        if path.endswith("/release") or path.endswith("/renew"):
            return {"ok": True}
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    retries = []
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda entry=None: retries.append(entry))
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="qwen3-tts", gpus=(0,), workers=1, mem=0,
            placement_id="plc_sc1", request_id="rsc1", attempt_id="asc1")),
        "qwen3-tts")
    # 中心成功返回同 lease/epoch 但形状不同（gpu1/cosyvoice3）
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._tts_adopt_placement(
            _request(_placement_headers(
                model="cosyvoice3", gpus=(1,), workers=1, mem=0,
                placement_id="plc_sc2", request_id="rsc2", attempt_id="asc2")),
            "cosyvoice3")
    assert not isinstance(ei.value, imagehub._TTSNotAdmitted)
    assert ei.value.status_code in (409, 503)
    # 既有非孤儿账本不被破坏
    old = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert old["model"] == "qwen3-tts" and old["users"] == 1
    # 存在隔离可释放孤儿，并已触发 release retry
    orphans = [e for e in imagehub._TTS_GROUPS.values()
               if e.get("orphan_only") and e.get("id") == "lease-dom"
               and int(e.get("epoch") or 0) == 7]
    assert len(orphans) == 1
    assert orphans[0]["releasing"] is True
    assert orphans[0]["accepting"] is False and orphans[0]["users"] == 0
    assert retries and retries[-1]["orphan_only"] is True


def test_entry_view_forward_headers_missing_profile_fail_closed(monkeypatch):
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_vf", request_id="rvf", attempt_id="avf")),
        "indextts2")
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._tts_entry_view(entry, "breeze-tts")
    assert ei.value.status_code == 503
    with pytest.raises(imagehub.HTTPException) as ei2:
        imagehub._tts_group_forward_headers(entry, "breeze-tts")
    assert ei2.value.status_code == 503
    # 合法模型仍可正常构造视图与头
    view = imagehub._tts_entry_view(entry, "indextts2")
    assert imagehub._tts_group_forward_headers(view)["X-Aster-Model"] == \
        "indextts2"


def test_heartbeat_skips_malformed_ledger_entry(monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="qwen3-tts", gpus=(0,), workers=1, mem=0,
            placement_id="plc_hb2", request_id="rhb2", attempt_id="ahb2")),
        "qwen3-tts")
    gid = placement.make_group_id("TTS", [0])
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["bad-ledger"] = {
            "id": "bad-ledger", "epoch": 1, "group_id": gid,
            "gpus": [0], "model": "qwen3-tts",
            "active": "not-an-int", "pending": {}, "users": None,
            "models": {"qwen3-tts": {"workers": 1}},
        }
    rows = imagehub._tts_groups_obs_snapshot()
    assert len(rows) == 1 and rows[0]["group_id"] == gid
    entries = imagehub._node_obs_tts_models(
        {"targets": {}, "hot": None, "loading": {}, "loading_total": 0,
         "groups": []})
    assert len(entries) == 1
    assert placement.parse_model_heartbeat(entries[0]) is not None


def test_second_model_profile_in_design_clone_and_batch(monkeypatch):
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "breeze-tts", [0], {"0": 2}, 2)
    imagehub._settings["tts_models"]["breeze-tts"]["mem"] = 256
    imagehub._settings["tts_models"]["qwen3-tts"] = {
        "enabled": True, "gpus": [0], "workers": 2,
        "workers_map": {"0": 2}, "cards": 1, "concurrency": 1}
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0},
                         {"port": 5571, "gpu": 0}])
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    gid = placement.make_group_id("TTS", [0])
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_p1", request_id="rp1", attempt_id="ap1")),
        "indextts2")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="breeze-tts", gpus=(0,), workers=2, mem=256,
            placement_id="plc_p2", request_id="rp2", attempt_id="ap2")),
        "breeze-tts")
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    gmap = {m: imagehub._tts_entry_view(entry, m)
            for m in ("indextts2", "breeze-tts")}
    seen_groups = []

    def fake_gw(path, data, content_type, timeout=1800, group=None):
        seen_groups.append((path, group, imagehub._tts_group_forward_headers(
            group) if group is not None else None))
        if path == "/api/voices/clone":
            return 200, b'{"id":"gwvoice"}'
        return 200, b"RIFF"

    monkeypatch.setattr(imagehub, "_gw_post", fake_gw)
    # design/clone/job 的网关第二模型均应按其 profile 转发
    imagehub._tts_design_item("breeze-tts", "hi", "Chinese", "温柔",
                              group=entry, group_map=gmap)
    imagehub._tts_clone_item("breeze-tts", "hi", "Chinese", b"RIFF", "r",
                             False, group=entry, group_map=gmap)
    job = {"group_entry": imagehub._tts_entry_view(entry, "indextts2"),
           "extra_groups": gmap, "text": "hi", "language": "Chinese",
           "description": "温柔"}
    imagehub._tts_job_item("design", job, {"model": "breeze-tts"})
    speak_calls = [h for p, _g, h in seen_groups if p == "/api/speak"]
    for h in speak_calls:
        assert h["X-Aster-Model"] == "breeze-tts"
        assert h["X-Aster-Workers"] == "2"
        assert h["X-Aster-Mem-Budget-Mb"] == "256"
        assert h["X-Aster-Group-Id"] == gid
        assert h["X-Aster-Gpus"] == "0"
    # qwen 作为第二模型：batch 使用 qwen profile 的全部 worker ports
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="qwen3-tts", gpus=(0,), workers=2, mem=0,
            placement_id="plc_pq2", request_id="rpq2", attempt_id="apq2")),
        "qwen3-tts")
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    seen_begin = []

    def fake_begin(timeout=600, group=None):
        seen_begin.append([dict(w) for w in (group.get("worker_specs")
                                             or [])])
        return True
    monkeypatch.setattr(imagehub, "_tts_begin_request", fake_begin)
    monkeypatch.setattr(imagehub, "_tts_end_request", lambda group=None: None)
    ports_seen = []
    monkeypatch.setattr(
        imagehub, "_tts_call",
        lambda method, path, body=None, data=None, content_type=None,
        timeout=10, port=None: (ports_seen.append(port)
                                or (200, b'{"items":[]}', b"")))
    req = imagehub.TTSBatchReq(max_batch_items=1, items=[
        imagehub.TTSBatchItem(id="i1", variant="custom", text="hi",
                              speaker="Vivian"),
        imagehub.TTSBatchItem(id="i2", variant="custom", text="hello",
                              speaker="Vivian")])
    resp = imagehub.api_tts_batch(
        req, _request(_placement_headers(
            model="qwen3-tts", gpus=(0,), workers=2, mem=0,
            placement_id="plc_bq")))
    assert resp.status_code == 200
    assert seen_begin and [w["port"] for w in seen_begin[0]] == [5570, 5571]
    assert ports_seen and set(ports_seen) <= {5570, 5571}


# ---------------------------------------------------------------------------
# Task 2 复核第二轮：Critical 1 / Important 2-4
# ---------------------------------------------------------------------------

def _gw_api_speak_request(model, gpus, workers, mem, placement_id):
    import asyncio

    async def _recv():
        body = json.dumps({"model": model, "text": "hi"}).encode()
        return {"type": "http.request", "body": body, "more_body": False}

    hdr = _placement_headers(model=model, gpus=tuple(gpus), workers=workers,
                             mem=mem, placement_id=placement_id,
                             request_id="r-" + placement_id,
                             attempt_id="a-" + placement_id)
    hdr["X-Api-Key"] = "key"
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "https", "path": "/api/tts/gw/api/speak",
        "raw_path": b"/api/tts/gw/api/speak", "query_string": b"",
        "headers": [(k.lower().encode(), str(v).encode())
                    for k, v in hdr.items()],
        "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 5569),
        "session": {},
    }
    return Request(scope, _recv)


def test_regression_qwen_used_then_resident_gateway_model_succeeds(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="qwen3-tts", gpus=(0,), workers=1, mem=0,
            placement_id="plc_rq1", request_id="rrq1", attempt_id="arq1")),
        "qwen3-tts")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_ri1", request_id="rri1", attempt_id="ari1")),
        "indextts2")
    imagehub._tts_lease_put("lease-dom:7")
    imagehub._tts_lease_put("lease-dom:7")
    # 模拟 qwen 已使用：本地 worker ready；网关模型合法驻留在同一张卡
    imagehub._tts["workers"] = {
        5570: {"proc": None, "pid": None, "state": "ready",
               "error": None, "gpu": 0}}
    imagehub._tts["state"] = "ready"
    monkeypatch.setattr(imagehub, "_tts_json",
                        lambda path, timeout=2, port=None: {"active": 0,
                                                            "pending": 0})
    stopped = []
    monkeypatch.setattr(imagehub, "_tts_stop",
                        lambda *a, **k: stopped.append(k.get("specs")))
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    # 目标卡上存在网关自己的合法 tts_multi worker：本地 qwen 核验不得误判
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(9100, 0)])
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["python", "-m", "tts_multi.workers.indextts2_worker"])
    monkeypatch.setattr(imagehub, "_gw_caller",
                        lambda request: {"name": "admin", "role": "admin"})
    sent = {}

    class _Resp:
        status = 200
        headers = type("H", (), {"items": lambda self: [
            ("Content-Type", "audio/wav")]})()

        def read(self, n=None):
            return b"RIFFwav"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_open(rq, timeout=None):
        sent["headers"] = {k.lower(): v for k, v in rq.header_items()}
        return _Resp()

    monkeypatch.setattr(imagehub._AGENT_OPENER, "open", fake_open)
    import asyncio
    req = _gw_api_speak_request("indextts2", [0], 1, 0, "plc_gw_res")
    resp = asyncio.run(imagehub.api_tts_gw("api/speak", req))
    assert resp.status_code == 200
    assert sent["headers"]["x-aster-model"] == "indextts2"
    assert stopped and [w["port"] for w in stopped[0]] == [5570]
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["active"] == 0 and entry["model_active"]["indextts2"] == 0
    assert entry["users"] == 0


def test_important2_disabled_removed_gateway_model_still_unloaded_before_qwen(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_i21", request_id="ri21", attempt_id="ai21")),
        "indextts2")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="qwen3-tts", gpus=(0,), workers=1, mem=0,
            placement_id="plc_q21", request_id="rq21", attempt_id="aq21")),
        "qwen3-tts")
    imagehub._tts_lease_put("lease-dom:7")
    imagehub._tts_lease_put("lease-dom:7")
    # 禁用 indextts2 并收敛：entry.models 移除它，但 used_profiles 仍保留
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1,
                     enabled=False)
    imagehub._tts_groups_converge_config()
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert set(entry["models"]) == {"qwen3-tts"}
    assert "indextts2" in entry["used_profiles"]
    view = imagehub._tts_entry_view(entry, "qwen3-tts")
    assert imagehub._tts_group_has_gateway_models(view) is True
    monkeypatch.setattr(imagehub, "_wait_asr_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_wait_image_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    monkeypatch.setattr(imagehub, "_asr_active_on_gpus", lambda gpus: 0)
    monkeypatch.setattr(imagehub, "_asr_groups_users_on_gpus", lambda gpus: 0)
    monkeypatch.setattr(imagehub, "_tts_all_ready", lambda specs=None: False)
    monkeypatch.setattr(imagehub, "_image_busy", lambda gpus=None: False)
    monkeypatch.setattr(imagehub, "_image_release_for_asr",
                        lambda gpus=None: None)
    starts = []
    monkeypatch.setattr(
        imagehub, "_tts_start",
        lambda timeout=300, specs=None: starts.append(specs) or True)
    unloads = []

    def gw_json(path, method="GET", timeout=10, payload=None):
        if path == "/api/unload":
            unloads.append(copy.deepcopy(payload))
            tok = payload["hold_token"]
            return {"ok": True, "hold": True, "blocked": True,
                    "hold_token": tok, "generation": 1, "skipped": []}
        if path == "/api/unblock":
            return {"ok": True, "hold_token": payload["hold_token"]}
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    assert imagehub._tts_group_begin_request(1, view) is True
    assert [u["model"] for u in unloads] == ["indextts2"]
    assert unloads[0]["group_id"] == placement.make_group_id("TTS", [0])
    assert starts == [[{"port": 5570, "gpu": 0}]]


def test_important3_item_uses_removed_first_model_without_placement_rejected(
        monkeypatch):
    import tempfile as _tempfile
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "breeze-tts", [0], {"0": 2}, 2)
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    # A=indextts2 先建 lease，B=breeze-tts 后加入同一 lease
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_a3", request_id="ra3", attempt_id="aa3")),
        "indextts2")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="breeze-tts", gpus=(0,), workers=2, mem=0,
            placement_id="plc_b3", request_id="rb3", attempt_id="ab3")),
        "breeze-tts")
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_req_api_identity",
                        lambda *a, **k: ("user:1", False))
    monkeypatch.setattr(imagehub, "_tts_save_result",
                        lambda *a, **k: ("jid", "f.wav"))
    monkeypatch.setattr(imagehub, "_wav_duration_bytes", lambda b: 0.1)
    tmp = _tempfile.mkdtemp(prefix="ref-")
    refp = tmp + "/ref.wav"
    open(refp, "wb").write(b"RIFF")
    monkeypatch.setattr(
        imagehub, "_load_voice",
        lambda vid: {"id": vid, "ref_audio": refp, "ref_text": "x",
                     "name": vid, "owner": "user:1"})
    monkeypatch.setattr(imagehub, "_tts_voice_meta_visible",
                        lambda meta, owner, adm: True)
    gw_groups = []

    def fake_gw(path, data, content_type, timeout=1800, group=None):
        if path == "/api/voices/clone":
            return 200, b'{"id":"gwvoice"}'
        gw_groups.append(group)
        return 200, b"RIFF"

    monkeypatch.setattr(imagehub, "_gw_post", fake_gw)
    req = imagehub.TTSSynthReq(text="hi", items=[
        imagehub.TTSSynthItem(model="indextts2", kind="clone",
                              voice_id="v_a"),
        imagehub.TTSSynthItem(model="breeze-tts", kind="clone",
                              voice_id="v_b")])
    # 仅 B（breeze）placement，无 A 的 extra placement：A item 必须拒绝
    out = imagehub.api_tts_synth_group(
        req, _request(_placement_headers(
            model="breeze-tts", gpus=(0,), workers=2, mem=0,
            placement_id="plc_only_b", request_id="rob", attempt_id="aob")))
    by_model = {it["model"]: it for it in out["items"]}
    assert "error" in by_model["indextts2"]
    assert ("缺少" in by_model["indextts2"]["error"]
            or "placement" in by_model["indextts2"]["error"])
    assert "error" not in by_model["breeze-tts"]
    assert gw_groups and all(g.get("model") == "breeze-tts"
                             for g in gw_groups)


def test_important4_load_preload_guard_qwen_pending_and_mark_active(
        monkeypatch):
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    monkeypatch.setitem(imagehub._settings, "queue_timeout", 0.15)
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="qwen3-tts", gpus=(0,), workers=1, mem=0,
            placement_id="plc_q4", request_id="rq4", attempt_id="aq4")),
        "qwen3-tts")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_i4", request_id="ri4", attempt_id="ai4")),
        "indextts2")
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_require_admin", lambda r: None)
    # qwen pending 未归零：load/preload 都必须被 switch guard 阻塞并超时 503
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-dom"]
        cur["model_pending"]["qwen3-tts"] = 1
        cur["pending"] = 1
    posted = []
    monkeypatch.setattr(
        imagehub, "_gw_post_group",
        lambda *a, **k: posted.append(1) or (200, b'{"ok":true}'))
    hdr_l = _placement_headers(model="indextts2", gpus=(0,), workers=1,
                               mem=0, placement_id="plc_load4")
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub.api_tts_load(_request(hdr_l))
    assert ei.value.status_code == 503
    hdr_p = _placement_headers(model="indextts2", gpus=(0,), workers=1,
                               mem=0, placement_id="plc_pre4")
    with pytest.raises(imagehub.HTTPException) as ei2:
        imagehub.api_tts_preload({"model": "indextts2"}, _request(hdr_p))
    assert ei2.value.status_code == 503
    assert posted == []
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._TTS_GROUPS["lease-dom"]
        cur["model_pending"]["qwen3-tts"] = 0
        cur["pending"] = 0
    # 清空 pending 后：停本地 qwen + GPU 核验 + 请求期间登记 active 再转发
    imagehub._tts["workers"] = {
        5570: {"proc": None, "pid": None, "state": "ready",
               "error": None, "gpu": 0}}
    imagehub._tts["state"] = "ready"
    monkeypatch.setattr(imagehub, "_tts_json",
                        lambda path, timeout=2, port=None: {"active": 0,
                                                            "pending": 0})
    stopped = []
    monkeypatch.setattr(imagehub, "_tts_stop",
                        lambda *a, **k: stopped.append(k.get("specs")))
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    gpu_checks = []
    monkeypatch.setattr(
        imagehub, "_tts_gpu_compute_apps",
        lambda: gpu_checks.append(1) or [])

    def fake_post_group(path, data, content_type, timeout=1800, group=None):
        with imagehub._TTS_LEASE_CV:
            cur = imagehub._TTS_GROUPS["lease-dom"]
            seen_active = cur.get("active")
            seen_model_active = cur.get("model_active", {}).get("indextts2")
        posted.append((group.get("model"), seen_active, seen_model_active))
        return 200, b'{"ok":true}'

    monkeypatch.setattr(imagehub, "_gw_post_group", fake_post_group)
    hdr_l2 = _placement_headers(model="indextts2", gpus=(0,), workers=1,
                                mem=0, placement_id="plc_load4b")
    out = imagehub.api_tts_load(_request(hdr_l2))
    assert out["ok"] is True
    assert posted[0] == ("indextts2", 1, 1)
    assert stopped and gpu_checks
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["active"] == 0 and entry["model_active"]["indextts2"] == 0
    # preload 同样登记 active 并走切换/核验
    posted.clear()
    imagehub._tts["workers"][5570]["state"] = "ready"
    hdr_p2 = _placement_headers(model="indextts2", gpus=(0,), workers=1,
                                mem=0, placement_id="plc_pre4b")
    out = imagehub.api_tts_preload({"model": "indextts2"}, _request(hdr_p2))
    assert out["ok"] is True
    assert posted[0] == ("indextts2", 1, 1)
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["active"] == 0 and entry["model_active"]["indextts2"] == 0


# ---------------------------------------------------------------------------
# Task 2 复核第三轮：sent hold token / unblock 409 / release scope-skip
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("code", [503, 409])
def test_switch_unload_http_error_retry_reuses_sent_token(monkeypatch, code):
    import urllib.error
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_http3", request_id="rh3", attempt_id="ah3")),
        "indextts2")
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    gid = entry["group_id"]
    state = {"fail": True}
    unloads = []
    unblocks = []

    def gw_json(path, method="GET", timeout=10, payload=None):
        if path == "/api/unload":
            unloads.append(copy.deepcopy(payload))
            tok = payload["hold_token"]
            if state["fail"]:
                state["fail"] = False
                raise urllib.error.HTTPError(
                    "http://gw/api/unload", code, "fail", {}, None)
            return {"ok": True, "hold": True, "blocked": True,
                    "hold_token": tok, "generation": 1, "skipped": []}
        if path == "/api/unblock":
            unblocks.append(payload["hold_token"])
            return {"ok": True, "hold_token": payload["hold_token"]}
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json)
    deadline = time.time() + 10
    assert imagehub._tts_unload_gateway_models_for_qwen(
        entry, [0], deadline) is False
    assert len(unloads) == 1
    t1 = unloads[0]["hold_token"]
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    rec = entry["switch_hold_tokens"]["indextts2"]
    assert rec["token"] == t1 and rec["state"] == "sent"
    assert rec["scope"] == {"model": "indextts2", "group_id": gid,
                            "gpus": [0], "workers": 1,
                            "mem_budget_mb": 0}
    # 重试必须复用同 token 重新调 unload，而不是换新 token
    assert imagehub._tts_unload_gateway_models_for_qwen(
        entry, [0], deadline) is True
    assert [u["hold_token"] for u in unloads] == [t1, t1]
    assert unblocks == [t1]
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["switch_hold_tokens"] == {}


def test_unblock_409_keeps_release_token_and_does_not_finish(monkeypatch):
    import urllib.error
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    center, center_calls = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_ub3", request_id="ru3", attempt_id="au3")),
        "indextts2")
    imagehub._tts_lease_put("lease-dom:7")
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lease-dom"].update(
            stopping=True, accepting=False, releasing=True,
            release_token="lease-dom:7")
    events = []
    gw_json, state = _mock_release_gateway(events, {})
    base_gw = gw_json
    ub_calls = []

    def gw_json2(path, method="GET", timeout=10, payload=None):
        if path == "/api/unblock":
            ub_calls.append(payload["hold_token"])
            if len(ub_calls) == 1:
                raise urllib.error.HTTPError(
                    "http://gw/api/unblock", 409,
                    "组 hard 终态尚未确认，不能 unblock", {}, None)
            return {"ok": True, "hold_token": payload["hold_token"]}
        return base_gw(path, method=method, timeout=timeout, payload=payload)

    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json2)
    monkeypatch.setattr(imagehub, "_tts_gpu_release_verified", lambda _e: True)
    monkeypatch.setattr(imagehub, "_tts_stop", lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    # 第一次：中心已释放但 unblock 409(draining/failed 未确认) -> 不清 token
    assert imagehub._tts_group_release_current("lease-dom", 7) is False
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry is not None
    assert entry.get("center_released") is True
    rec = entry["hold_tokens"]["indextts2"]
    tok = rec["token"]
    assert tok
    assert len(ub_calls) == 1
    # 第二次：同 token unblock 成功后才结束释放
    assert imagehub._tts_group_release_current("lease-dom", 7) is True
    assert ub_calls == [tok, tok]
    assert imagehub._tts_group_snapshot(lease_id="lease-dom") is None
    assert [c for c in center_calls if c[0].endswith("/release")] == [
        ("/api/cluster/lease/release",
         {"lease_id": "lease-dom", "epoch": 7, "domain": "TTS"})]


@pytest.mark.parametrize("mode", ["queue", "health_pre", "unload",
                                  "health_post"])
def test_release_scope_missing_used_model_skipped_other_releases(
        monkeypatch, mode):
    import urllib.error
    import urllib.parse as _up
    _configure_two_gateway_models(monkeypatch)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 2}])
    center, center_calls = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_sk1", request_id="rsk1", attempt_id="ask1")),
        "indextts2")
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="breeze-tts", gpus=(0,), workers=2, mem=256,
            placement_id="plc_sk2", request_id="rsk2", attempt_id="ask2")),
        "breeze-tts")
    imagehub._tts_lease_put("lease-dom:7")
    imagehub._tts_lease_put("lease-dom:7")
    # 配置删除 indextts2（禁用收敛移除 models，但 used_profiles 保留）
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1,
                     enabled=False)
    imagehub._tts_groups_converge_config()
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert "indextts2" in entry["used_profiles"]
    assert "breeze-tts" in entry["models"]
    gid = entry["group_id"]
    monkeypatch.setattr(imagehub, "_tts_group_start_release_retry",
                        lambda *a, **k: None)
    assert imagehub._tts_group_request_release(gid) is True
    events = []
    health_calls = {"indextts2": 0}
    model_gens = {}

    def gw_json(path, method="GET", timeout=10, payload=None):
        if path.startswith("/api/queue"):
            q = _up.parse_qs(_up.urlsplit(path).query)
            m = q.get("model", [""])[0]
            events.append(("queue", m))
            if m == "indextts2" and mode == "queue":
                raise urllib.error.HTTPError(
                    "http://gw/api/queue", 400,
                    "group scope 与模型配置不匹配", {}, None)
            return {"targets": {m: {"active": 0, "waiting": 0}},
                    "loading_total": 0}
        if path.startswith("/health"):
            q = _up.parse_qs(_up.urlsplit(path).query)
            m = q.get("model", [""])[0]
            events.append(("health", m))
            if m == "indextts2":
                health_calls[m] += 1
                if mode == "health_pre" and health_calls[m] == 1:
                    raise urllib.error.HTTPError(
                        "http://gw/health", 400,
                        "group scope 与模型配置不匹配", {}, None)
                if mode == "health_post" and health_calls[m] >= 2:
                    raise urllib.error.HTTPError(
                        "http://gw/health", 400,
                        "group scope 与模型配置不匹配", {}, None)
            gen = model_gens.get(m, 1)
            return {"ok": True, "resident": None, "workers": {m: 0},
                    "loading_total": 0, "hard_release_budget_s": 120,
                    "hold_state": "held", "hold_generation": gen,
                    "blocked": {m: True}}
        if path == "/api/unload":
            m = payload["model"]
            if m == "indextts2" and mode == "unload":
                raise urllib.error.HTTPError(
                    "http://gw/api/unload", 400,
                    "group scope 与模型配置不匹配", {}, None)
            tok = payload["hold_token"]
            events.append(("unload", m, tok))
            gen = len([e for e in events if e[0] == "unload"]) + 1
            model_gens[m] = gen
            return {"ok": True, "hold": True, "blocked": True,
                    "hold_token": tok, "generation": gen, "skipped": []}
        if path == "/api/unblock":
            tok = payload["hold_token"]
            events.append(("unblock", tok))
            return {"ok": True, "hold_token": tok}
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json)
    monkeypatch.setattr(imagehub, "_tts_gpu_release_verified", lambda _e: True)
    monkeypatch.setattr(imagehub, "_tts_stop", lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    assert imagehub._tts_group_release_current("lease-dom", 7) is True
    assert imagehub._tts_group_snapshot(lease_id="lease-dom") is None
    unloaded = [e[1] for e in events if e[0] == "unload"]
    expected_unloaded = (["indextts2", "breeze-tts"]
                         if mode == "health_post" else ["breeze-tts"])
    assert unloaded == expected_unloaded
    assert any(e == ("queue", "indextts2") for e in events)
    assert [c for c in center_calls if c[0].endswith("/release")] == [
        ("/api/cluster/lease/release",
         {"lease_id": "lease-dom", "epoch": 7, "domain": "TTS"})]


# ---------------------------------------------------------------------------
# 安全审查 3 项：内部回调模型授权 / 明确 scope-missing 400 / unblock 403 区分
# ---------------------------------------------------------------------------

def _http_error_with_body(url, code, payload, msg="err"):
    import io
    import urllib.error
    body = (json.dumps(payload).encode("utf-8")
            if not isinstance(payload, (bytes, bytearray)) else bytes(payload))
    return urllib.error.HTTPError(url, code, msg, {}, io.BytesIO(body))


def test_scope_missing_error_classification_and_non_scope_400_fail_closed(
        monkeypatch):
    # 明确 scope-missing（新 marker / 旧 detail）才识别
    e_new = _http_error_with_body(
        "http://gw", 400,
        {"detail": "tts_scope_missing: group scope 与模型配置不匹配"})
    e_code = _http_error_with_body(
        "http://gw", 400,
        {"code": "tts_scope_missing", "detail": "no scope"})
    e_legacy = _http_error_with_body(
        "http://gw", 400, {"detail": "group scope 与模型配置不匹配"})
    e_bad = _http_error_with_body(
        "http://gw", 400, {"detail": "scope header 非法"})
    e_bad2 = _http_error_with_body(
        "http://gw", 400, {"detail": "参数验证失败"})
    assert imagehub._tts_gateway_scope_missing_error(e_new) is True
    assert imagehub._tts_gateway_scope_missing_error(e_code) is True
    assert imagehub._tts_gateway_scope_missing_error(e_legacy) is True
    assert imagehub._tts_gateway_scope_missing_error(e_bad) is False
    assert imagehub._tts_gateway_scope_missing_error(e_bad2) is False
    # 切换路径：非 scope-missing 400 必须失败而非 skip
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    center, _ = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_e4a", request_id="re4a", attempt_id="ae4a")),
        "indextts2")
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    state = {"mode": "bad"}

    def gw_json(path, method="GET", timeout=10, payload=None):
        if path == "/api/unload":
            if state["mode"] == "bad":
                raise _http_error_with_body(
                    "http://gw/api/unload", 400,
                    {"detail": "scope header 非法"})
            if state["mode"] == "missing":
                raise _http_error_with_body(
                    "http://gw/api/unload", 400,
                    {"code": "tts_scope_missing",
                     "detail": "no current/known scope"})
            raise AssertionError("unexpected")
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json)
    deadline = time.time() + 10
    assert imagehub._tts_unload_gateway_models_for_qwen(
        entry, [0], deadline) is False
    # 明确 scope-missing 且配置已删除 -> 视为未加载 skipped 并清理 sent 记录
    state["mode"] = "missing"
    assert imagehub._tts_unload_gateway_models_for_qwen(
        entry, [0], deadline) is True
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry["switch_hold_tokens"] == {}
    # 释放路径：非 scope-missing 400 必须失败；scope-missing 跳过但 GPU 核验兜底
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1,
                     enabled=False)
    imagehub._tts_lease_put("lease-dom:7")
    imagehub._tts_groups_converge_config()
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lease-dom"].update(
            stopping=True, accepting=False, releasing=True,
            release_token="lease-dom:7")
    rel_state = {"mode": "bad", "gpu_ok": False}
    center_calls = []
    monkeypatch.setattr(
        imagehub, "_center_lease_post",
        lambda path, payload, timeout=15: (
            center_calls.append((path, copy.deepcopy(payload))) or {"ok": True}))
    import urllib.parse as _up

    def gw_rel(path, method="GET", timeout=10, payload=None):
        if path.startswith("/api/queue"):
            q = _up.parse_qs(_up.urlsplit(path).query)
            m = q.get("model", [""])[0]
            if rel_state["mode"] == "bad":
                raise _http_error_with_body(
                    "http://gw/api/queue", 400, {"detail": "scope 畸形"})
            if rel_state["mode"] == "missing":
                raise _http_error_with_body(
                    "http://gw/api/queue", 400,
                    {"detail": "tts_scope_missing: group scope 与模型配置不匹配"})
            return {"targets": {m: {"active": 0, "waiting": 0}},
                    "loading_total": 0}
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_rel)
    verify = {"ok": False}
    monkeypatch.setattr(imagehub, "_tts_gpu_release_verified",
                        lambda _e: verify["ok"])
    monkeypatch.setattr(imagehub, "_tts_stop", lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    assert imagehub._tts_group_release_current("lease-dom", 7) is False
    assert not center_calls
    # scope-missing 跳过该模型但 GPU 核验失败 -> 仍 fail-closed 不释放
    rel_state["mode"] = "missing"
    assert imagehub._tts_group_release_current("lease-dom", 7) is False
    assert not center_calls
    verify["ok"] = True
    assert imagehub._tts_group_release_current("lease-dom", 7) is True
    assert any(p.endswith("/release") for p, _ in center_calls)


def test_unblock_auth_403_fail_closed_vs_unknown_token_clears(monkeypatch):
    # 直接校验 tolerant 分类：auth 403 必须抛出，unknown marker 才清理
    auth_err = _http_error_with_body(
        "http://gw/api/unblock", 403, {"detail": "需要 admin 权限"})
    unknown_err = _http_error_with_body(
        "http://gw/api/unblock", 403,
        {"detail": "tts_hold_token_unknown: hold_token 不是当前代次所有者"})
    legacy_unknown = _http_error_with_body(
        "http://gw/api/unblock", 403,
        {"detail": "hold_token 不是当前代次所有者"})
    seq = [auth_err, unknown_err, legacy_unknown]

    def fake_json(path, method="GET", timeout=10, payload=None):
        if path == "/api/unblock":
            raise seq.pop(0)
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_tts_gateway_json", fake_json)
    with pytest.raises(Exception):
        imagehub._tts_gateway_unblock_tolerant("tok-auth")
    assert imagehub._tts_gateway_unblock_tolerant("tok-unknown") is True
    assert imagehub._tts_gateway_unblock_tolerant("tok-legacy") is True
    # 释放流程：auth 403 不清 token/不结束释放；明确 unknown 403 才清理并完成
    _configure_model(monkeypatch, "indextts2", [0], {"0": 1}, 1)
    center, center_calls = _multi_model_center(None)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._tts_adopt_placement(
        _request(_placement_headers(
            model="indextts2", gpus=(0,), workers=1, mem=0,
            placement_id="plc_au", request_id="rau", attempt_id="aau")),
        "indextts2")
    imagehub._tts_lease_put("lease-dom:7")
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS["lease-dom"].update(
            stopping=True, accepting=False, releasing=True,
            release_token="lease-dom:7")
    events = []
    gw_json, _ = _mock_release_gateway(events, {})
    ub_mode = {"mode": "auth"}

    def gw_json2(path, method="GET", timeout=10, payload=None):
        if path == "/api/unblock":
            if ub_mode["mode"] == "auth":
                raise _http_error_with_body(
                    "http://gw/api/unblock", 403,
                    {"detail": "需要 admin 权限"})
            if ub_mode["mode"] == "unknown":
                raise _http_error_with_body(
                    "http://gw/api/unblock", 403,
                    {"code": "tts_hold_token_unknown",
                     "detail": "hold_token 不是当前代次所有者"})
            return {"ok": True, "hold_token": payload["hold_token"]}
        return gw_json(path, method=method, timeout=timeout, payload=payload)

    monkeypatch.setattr(imagehub, "_tts_gateway_json", gw_json2)
    monkeypatch.setattr(imagehub, "_tts_gpu_release_verified", lambda _e: True)
    monkeypatch.setattr(imagehub, "_tts_stop", lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped",
                        lambda specs=None: True)
    assert imagehub._tts_group_release_current("lease-dom", 7) is False
    entry = imagehub._tts_group_snapshot(lease_id="lease-dom")
    assert entry is not None and entry.get("center_released") is True
    tok = entry["hold_tokens"]["indextts2"]["token"]
    # 明确 unknown token 后才清理并完成释放，同 token 幂等
    ub_mode["mode"] = "unknown"
    assert imagehub._tts_group_release_current("lease-dom", 7) is True
    assert imagehub._tts_group_snapshot(lease_id="lease-dom") is None
    assert [c for c in center_calls if c[0].endswith("/release")] == [
        ("/api/cluster/lease/release",
         {"lease_id": "lease-dom", "epoch": 7, "domain": "TTS"})]


def test_async_job_releases_duplicate_same_lease_tokens(monkeypatch):
    """同租约主/额外 placement 引用同一 token 时，异步任务必须按次数 put。"""
    _configure_two_gateway_models(monkeypatch)
    gid = _group_id("indextts2", [0])
    meta = {"placement_id": "plc_dup", "request_id": "rdup",
            "attempt_id": "adup", "model": "indextts2",
            "group_id": gid, "gpus": [0], "workers": 1,
            "mem_budget_mb": 0}
    with imagehub._TTS_LEASE_CV:
        ent = imagehub._tts_group_new_entry_locked(
            "lease-dup", 1, time.time() + 1800, meta,
            [{"port": 5570, "gpu": 0}], users=2)
    class _FakeThread:
        def __init__(self, *a, **k):
            pass
        def start(self):
            pass
    monkeypatch.setattr(imagehub.threading, "Thread", _FakeThread)
    job = {
        "id": "job-dup", "status": "queued", "owner": "u:a",
        "kind": "compare", "grp": "g", "text": "hi", "language": "Auto",
        "items": [{"model": "indextts2", "kind": "preset",
                   "voice_id": None, "speaker": "V", "name": "v",
                   "status": "queued"}],
        "group_token": "lease-dup:1", "extra_tokens": ["lease-dup:1"],
        "record_owner": "u:a", "record_is_admin": False,
    }
    out = imagehub._tts_job_submit(job, "u:a")
    assert imagehub._tts_job_group_tokens[out["job_id"]] == [
        "lease-dup:1", "lease-dup:1"]
    monkeypatch.setattr(imagehub, "_tts_job_item",
                        lambda kind, job, it: (b"RIFF", "custom", "V", "lbl"))
    monkeypatch.setattr(imagehub, "_tts_save_result",
                        lambda *a, **k: ("jid-dup", "f.wav"))
    imagehub._tts_synth_worker(out["job_id"])
    with imagehub._TTS_LEASE_CV:
        cur = imagehub._tts_group_lookup_locked("lease-dup", 1)
        assert cur is not None and cur["users"] == 0
    imagehub._tts_synth_jobs.pop(out["job_id"], None)


def test_gateway_item_paths_use_switch_session(monkeypatch, tmp_path):
    """设计/克隆/合成网关模型 item 必须走切换会话并登记 active。"""
    switched, ended = [], []
    mark = {"id": "lease-gw-item", "epoch": 1, "model": "cosyvoice3"}
    monkeypatch.setattr(
        imagehub, "_tts_group_switch_to_gateway_model",
        lambda entry, model, timeout=None: (
            switched.append((entry, model)) or mark))
    monkeypatch.setattr(imagehub, "_tts_group_end_model_active",
                        lambda m: ended.append(m))
    g = {"id": "lease-gw-item", "epoch": 1,
         "group_id": _group_id("cosyvoice3", [0]),
         "model": "cosyvoice3", "gpus": [0]}
    monkeypatch.setattr(imagehub, "_tts_item_group",
                        lambda model, group, group_map=None: g)
    monkeypatch.setattr(imagehub, "_gw_post",
                        lambda *a, **k: (200, b"WAV"))
    monkeypatch.setattr(imagehub, "_gw_register_wav_group",
                        lambda *a, **k: "vgid")
    monkeypatch.setattr(imagehub, "_gw_register_voice_group",
                        lambda *a, **k: "vgid")
    out = imagehub._tts_design_item("cosyvoice3", "hi", "Auto", "desc", group=g)
    assert out[0] == b"WAV"
    out2 = imagehub._tts_clone_item(
        "cosyvoice3", "hi", "Auto", b"RIFF", "", False, group=g)
    assert out2[0] == b"WAV"
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"RIFF")
    monkeypatch.setattr(imagehub, "_load_voice",
                        lambda vid: {"id": vid, "ref_audio": str(ref),
                                     "name": "v", "ref_text": ""})
    monkeypatch.setattr(imagehub, "_tts_voice_meta_visible",
                        lambda *a, **k: True)
    item = imagehub.TTSSynthItem(model="cosyvoice3", kind="preset",
                                 voice_id="v1")
    out3 = imagehub._tts_synth_item(item, "hi", "Auto", group=g)
    assert out3[0] == b"WAV"
    assert len(switched) == 3
    assert all(entry is g for entry, _ in switched)
    assert [m["id"] for m in ended] == ["lease-gw-item"] * 3


def test_release_profiles_preserve_unconfirmed_hold_scope(monkeypatch):
    """held=False 的旧 hold token scope 不随配置形状变化，避免 409 死锁。"""
    entry = {
        "id": "lease-scope", "epoch": 1, "group_id": "grp", "gpus": [0],
        "used_profiles": {"indextts2": {
            "workers": 4, "mem_budget_mb": 512, "worker_specs": []}},
        "hold_tokens": {"indextts2": {
            "token": "tok-old", "held": False,
            "scope": {"model": "indextts2", "group_id": "grp",
                      "gpus": [0], "workers": 2, "mem_budget_mb": 100}}},
    }
    monkeypatch.setattr(imagehub, "_cluster_local_server_cfg",
                        lambda: {"servers": []})
    monkeypatch.setattr(imagehub, "_tts_current_group_shapes",
                        lambda cfg: {("grp", (0,)): {
                            "indextts2": {"workers": 8,
                                          "mem_budget_mb": 999,
                                          "worker_specs": []}}})
    monkeypatch.setattr(imagehub, "_tts_local_worker_specs_for_gpus",
                        lambda gpus: [])
    prof = imagehub._tts_release_model_profiles(entry)["indextts2"]
    assert prof["workers"] == 2 and prof["mem_budget_mb"] == 100


def test_qwen_fast_path_waits_switch_lock(monkeypatch):
    """qwen 快路径必须与网关模型切换共用组切换锁，不能并发准入。"""
    _configure_model(monkeypatch, "qwen3-tts", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "TTS_WORKERS",
                        [{"port": 5570, "gpu": 0}])
    meta = {"placement_id": "plc_qlock", "request_id": "rql",
            "attempt_id": "aql", "model": "qwen3-tts",
            "group_id": _group_id("qwen3-tts", [0]), "gpus": [0],
            "workers": 1, "mem_budget_mb": 0}
    with imagehub._TTS_LEASE_CV:
        ent = imagehub._tts_group_new_entry_locked(
            "lease-qlock", 1, time.time() + 1800, meta,
            [{"port": 5570, "gpu": 0}], users=1)
    monkeypatch.setattr(imagehub, "_wait_asr_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_wait_image_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    monkeypatch.setattr(imagehub, "_asr_active_on_gpus", lambda gpus: 0)
    monkeypatch.setattr(imagehub, "_asr_groups_users_on_gpus", lambda gpus: 0)
    monkeypatch.setattr(imagehub, "_tts_all_ready", lambda specs=None: True)
    monkeypatch.setattr(imagehub, "_tts_group_other_models_idle",
                        lambda entry, model: True)
    lock = imagehub._tts_group_switch_lock(ent)
    acquired, release_ev = threading.Event(), threading.Event()

    def _holder():
        with lock:
            acquired.set()
            release_ev.wait(2.0)
    holder = threading.Thread(target=_holder, daemon=True)
    holder.start()
    assert acquired.wait(1.0)
    try:
        view = imagehub._tts_entry_view(ent, "qwen3-tts")
        assert imagehub._tts_group_begin_request(0.12, view) is False
        assert "切换锁超时" in (imagehub._tts.get("error") or "")
        with imagehub._TTS_LEASE_CV:
            cur = imagehub._tts_group_lookup_locked("lease-qlock", 1)
            assert cur["active"] == 0
    finally:
        release_ev.set()
        holder.join(1.0)


def test_legacy_yielding_keepalive_releasing_last_put_starts_release(monkeypatch):
    """legacy yielding 租约在 keepalive 4xx 标记 releasing 后，最后 put 推进释放。"""
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_LEASE.update({
            "id": "lease-legacy-y", "epoch": 1, "users": 1,
            "yielding": True, "releasing": True,
            "release_token": "lease-legacy-y:1",
            "idle_since": None, "holding": False, "acquiring": False,
        })
    started = []
    monkeypatch.setattr(
        imagehub, "_tts_lease_start_release_retry",
        lambda lid, ep: started.append((lid, ep)))
    imagehub._tts_lease_put("lease-legacy-y:1")
    assert started == [("lease-legacy-y", 1)]
    with imagehub._TTS_LEASE_CV:
        assert imagehub._TTS_LEASE["users"] == 0
        assert imagehub._TTS_LEASE["releasing"] is True
