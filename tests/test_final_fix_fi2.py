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
        self._placements = {
            "plc_long": {"placement_id": "plc_long", "server_id": "srv-a",
                         "domain": domain, "owner": "user:1",
                         "state": state, "adopted": adopted}}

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
        "owner": owner, "lease_id": lease_id, "epoch": epoch})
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
    conn = imagehub.db()
    try:
        imagehub._cluster_object_grant_ensure(conn)
        conn.execute("UPDATE cluster_object_grants SET expires_at=1 WHERE "
                     "placement_id='plc_long'")
        conn.commit()
    finally:
        conn.close()
    imagehub._cluster_object_grant_extend("lease-long", 1)
    assert imagehub._cluster_object_grant_get("plc_long", "srv-a")
