"""Task 11 FI2：非 TTS 已 adopt 长请求 grant 回落与有界 TTL。"""
import contextlib
import copy
import threading
import time

import pytest

import app as imagehub
import placement_runtime


@pytest.fixture
def center_env(monkeypatch, tmp_path):
    old = {
        "DB_PATH": imagehub.DB_PATH,
        "APP_ROLE": imagehub.APP_ROLE,
        "schema": imagehub._schema_ready,
        "settings": copy.deepcopy(imagehub._settings),
        "leases": copy.deepcopy(imagehub._cluster_leases),
        "mgr": imagehub._placement_manager_instance,
        "objkey": imagehub._CLUSTER_OBJECTS_SCHEMA_KEY,
    }
    imagehub.DB_PATH = str(tmp_path / "imagehub.db")
    imagehub.APP_ROLE = "center"
    imagehub._schema_ready = False
    imagehub._CLUSTER_OBJECTS_SCHEMA_KEY = None
    imagehub._settings.clear()
    imagehub._settings.update({
        "servers": [{
            "id": "srv-a", "address": "192.168.0.70", "agent_port": 5578,
            "enabled": True, "drain": False,
            "domains": {
                "IMG": {"enabled": True, "models": {}},
                "ASR": {"enabled": True, "models": {}},
            },
        }],
        "reserved_gpus": [], "local_domains": {}, "img_models": {},
        "tts_models": {}, "asr_models": {}, "local_agent_token_hash": "",
    })
    imagehub._ensure_schema()
    imagehub._cluster_leases.clear()
    yield monkeypatch
    imagehub.DB_PATH = old["DB_PATH"]
    imagehub.APP_ROLE = old["APP_ROLE"]
    imagehub._schema_ready = old["schema"]
    imagehub._settings.clear()
    imagehub._settings.update(old["settings"])
    imagehub._cluster_leases.clear()
    imagehub._cluster_leases.update(old["leases"])
    imagehub._placement_manager_instance = old["mgr"]
    imagehub._CLUSTER_OBJECTS_SCHEMA_KEY = old["objkey"]


class _FakeMgr:
    def __init__(self, state, adopted, domain="IMG"):
        self._lock = threading.RLock()
        now = time.time()
        self._placements = {
            "plc_long": {"placement_id": "plc_long", "server_id": "srv-a",
                         "domain": domain, "owner": "user:1",
                         "group_id": "grp-a", "gpus": [0], "workers": 1,
                         "mem_budget_mb": 0,
                         "lease_id": "lease-long", "epoch": 1,
                         "state": state, "adopted": adopted,
                         "finished_at": now, "closed_at": now,
                         "expires_at": now + 600}}

    def placement_lock(self):
        return contextlib.nullcontext()

    def resolve_placement(self, *_a, **_k):
        return None

    def _public_placement(self, p):
        return dict(p)


def _install_lease(domain="IMG", lease_id="lease-long", epoch=1,
                   state="active", owner="user:1"):
    now = time.time()
    imagehub._cluster_leases[lease_id] = {
        "lease_id": lease_id, "server_id": "srv-a", "domain": domain,
        "gpus": {0}, "workers": 1, "mem_budget_mb": 0, "group_id": "grp-a",
        "epoch": epoch, "state": state, "expires_at": now + 1800,
        "created": now,
    }
    imagehub._cluster_object_grant_put("plc_long", {
        "placement_id": "plc_long", "server_id": "srv-a", "domain": domain,
        "owner": owner, "lease_id": lease_id, "epoch": epoch,
        "group_id": "grp-a", "gpus": [0], "workers": 1,
        "mem_budget_mb": 0})
    imagehub._placement_manager_instance = _FakeMgr(
        placement_runtime.STATE_CENTER_EXPIRED, True, domain=domain)


def test_non_tts_expired_adopted_grant_fallback_and_register(center_env):
    _install_lease(domain="IMG")
    res = imagehub._cluster_object_resolve_placement("plc_long", "srv-a")
    assert res["domain"] == "IMG" and res["owner"] == "user:1"
    # 注册非 TTS 对象成功（不再 410→503）
    center_env.setattr(
        imagehub, "_cluster_object_resolve_placement",
        lambda pid, sid: {"placement_id": pid, "server_id": sid,
                          "domain": "IMG", "owner": "user:1"})
    out = imagehub._cluster_objects_register_sync("srv-a", {
        "placement_id": "plc_long",
        "objects": [{"kind": "image", "local_id": "long.png",
                     "local_path": "/image/long.png", "status": "done"}]})
    assert out[0]["kind"] == "image"
    conn = imagehub.db()
    try:
        row = conn.execute(
            "SELECT server_id,domain,owner FROM cluster_objects "
            "WHERE local_id='long.png'").fetchone()
    finally:
        conn.close()
    assert row == ("srv-a", "IMG", "user:1")


def test_non_tts_grant_rejects_expired_lease_epoch_and_disabled_domain(
        center_env):
    _install_lease(domain="ASR", lease_id="lease-asr")
    assert imagehub._cluster_object_resolve_placement(
        "plc_long", "srv-a")["domain"] == "ASR"
    # epoch 不匹配
    imagehub._cluster_leases["lease-asr"]["epoch"] = 2
    with pytest.raises(imagehub.HTTPException):
        imagehub._cluster_object_resolve_placement("plc_long", "srv-a")
    imagehub._cluster_leases["lease-asr"]["epoch"] = 1
    # 租约过期/未知
    imagehub._cluster_leases["lease-asr"]["state"] = "unknown"
    with pytest.raises(imagehub.HTTPException):
        imagehub._cluster_object_resolve_placement("plc_long", "srv-a")
    imagehub._cluster_leases["lease-asr"]["state"] = "active"
    # 节点停用/域禁用
    imagehub._settings["servers"][0]["domains"]["ASR"]["enabled"] = False
    with pytest.raises(imagehub.HTTPException):
        imagehub._cluster_object_resolve_placement("plc_long", "srv-a")


def test_grant_extend_bounded_on_lease_renew(center_env):
    _install_lease(domain="IMG")
    imagehub._placement_manager_instance = _FakeMgr(
        placement_runtime.STATE_DOMAIN_OWNED, True, domain="IMG")
    conn = imagehub.db()
    try:
        imagehub._cluster_object_grant_ensure(conn)
        conn.execute("UPDATE cluster_object_grants SET expires_at=1 WHERE "
                     "placement_id='plc_long'")
        conn.commit()
    finally:
        conn.close()
    imagehub._cluster_object_grant_extend(
        "lease-long", 1, manager=imagehub._placement_manager_instance)
    assert imagehub._cluster_object_grant_get("plc_long", "srv-a")
    # 非 active/adopted placement 不延长
    conn = imagehub.db()
    try:
        imagehub._cluster_object_grant_ensure(conn)
        conn.execute("UPDATE cluster_object_grants SET expires_at=1 WHERE "
                     "placement_id='plc_long'")
        conn.commit()
    finally:
        conn.close()
    imagehub._placement_manager_instance = _FakeMgr(
        placement_runtime.STATE_CENTER_FINISHED, True, domain="IMG")
    imagehub._cluster_object_grant_extend(
        "lease-long", 1, manager=imagehub._placement_manager_instance)
    assert imagehub._cluster_object_grant_get("plc_long", "srv-a") is None


def test_grant_respects_placement_terminal_grace_and_finish_deletes(
        center_env):
    _install_lease(domain="IMG")
    # ABORTED/FAILED 即使有 grant 也拒绝
    imagehub._placement_manager_instance = _FakeMgr(
        placement_runtime.STATE_CENTER_ABORTED, False, domain="IMG")
    with pytest.raises(imagehub.HTTPException):
        imagehub._cluster_object_resolve_placement("plc_long", "srv-a")
    imagehub._placement_manager_instance = _FakeMgr(
        placement_runtime.STATE_CENTER_FAILED, False, domain="IMG")
    with pytest.raises(imagehub.HTTPException):
        imagehub._cluster_object_resolve_placement("plc_long", "srv-a")
    # FINISHED 超过 grace 宽限拒绝；宽限内允许
    mgr = _FakeMgr(placement_runtime.STATE_CENTER_FINISHED, True, domain="IMG")
    mgr._placements["plc_long"]["finished_at"] = time.time() - 10000
    mgr._placements["plc_long"]["closed_at"] = time.time() - 10000
    imagehub._placement_manager_instance = mgr
    imagehub._placement_manager_instance._public_placement = \
        lambda p: dict(p)
    # manager.resolve_placement 返回 None 走 fallback 检查
    with pytest.raises(imagehub.HTTPException):
        imagehub._cluster_object_resolve_placement("plc_long", "srv-a")
    mgr._placements["plc_long"]["finished_at"] = time.time()
    mgr._placements["plc_long"]["closed_at"] = time.time()
    # manager.resolve_placement 返回 None -> FINISHED grace 内走 grant
    assert imagehub._cluster_object_resolve_placement(
        "plc_long", "srv-a")["domain"] == "IMG"
    # finish guard 终止时删除 grant（不再允许后续注册）
    mgr.finish_placement = lambda pid: None
    guard = imagehub._ForwardPlacementGuard(mgr, "plc_long")
    assert guard.finish() is True
    assert imagehub._cluster_object_grant_get("plc_long", "srv-a") is None


def test_grant_extend_only_matching_placement_and_reconcile_terminals(
        center_env):
    _install_lease(domain="IMG")
    mgr = _FakeMgr(placement_runtime.STATE_DOMAIN_OWNED, True, domain="IMG")
    # 同 lease/epoch 下额外 placement：已 FINISHED 终态，不得被延长
    other = dict(mgr._placements["plc_long"])
    other.update(placement_id="plc_term", state="CENTER_PLACEMENT_FINISHED",
                 finished_at=time.time() - 10000, closed_at=time.time() - 10000)
    mgr._placements["plc_term"] = other
    imagehub._placement_manager_instance = mgr
    imagehub._cluster_object_grant_put(
        "plc_term", dict(other, lease_id="lease-long", epoch=1))
    conn = imagehub.db()
    try:
        imagehub._cluster_object_grant_ensure(conn)
        conn.execute("UPDATE cluster_object_grants SET expires_at=1 "
                     "WHERE placement_id IN ('plc_long','plc_term')")
        conn.commit()
    finally:
        conn.close()
    imagehub._cluster_object_grant_extend(
        "lease-long", 1, manager=imagehub._placement_manager_instance)
    conn = imagehub.db()
    try:
        rows = dict(conn.execute(
            "SELECT placement_id,expires_at FROM cluster_object_grants")
            .fetchall())
    finally:
        conn.close()
    assert rows["plc_long"] > time.time()
    assert rows["plc_term"] == 1
    # sweep/终态 reconcile 清理终态 grant（保留 DOMAIN_OWNED）
    imagehub._cluster_object_grants_reconcile()
    conn = imagehub.db()
    try:
        rows = [r[0] for r in conn.execute(
            "SELECT placement_id FROM cluster_object_grants").fetchall()]
    finally:
        conn.close()
    assert rows == ["plc_long"]
