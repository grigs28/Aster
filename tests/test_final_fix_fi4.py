"""Task 11 FI4：中心排除 local 作为候选/转发目标（不回环本机 Agent）。"""
import copy
import time
from unittest import mock

import pytest

import app as imagehub
import placement


@pytest.fixture
def center_env(monkeypatch):
    old = {
        "settings": copy.deepcopy(imagehub._settings),
        "status": copy.deepcopy(imagehub._cluster_status),
        "agent": copy.deepcopy(imagehub._agent_status),
        "role": imagehub.APP_ROLE,
    }
    imagehub.APP_ROLE = "center"
    imagehub._cluster_status.clear()
    with imagehub._agent_status_lock:
        imagehub._agent_status.clear()
    imagehub._settings.clear()
    imagehub._settings.update({
        "servers": [], "reserved_gpus": [], "local_domains": {"IMG": True},
        "img_models": {"qwen": {"enabled": True, "gpus": [0, 1],
                                "workers": 1, "cards": 2, "concurrency": 1}},
        "model_enabled": {"qwen": True},
        "local_agent_token_hash": imagehub._agent_hash("tok-local"),
    })
    yield monkeypatch
    imagehub._settings.clear()
    imagehub._settings.update(old["settings"])
    imagehub._cluster_status.clear()
    imagehub._cluster_status.update(old["status"])
    with imagehub._agent_status_lock:
        imagehub._agent_status.clear()
        imagehub._agent_status.update(old["agent"])
    imagehub.APP_ROLE = old["role"]


def _heartbeat(sid, model="qwen", gpus=(0, 1)):
    imagehub._cluster_status[(sid, "IMG")] = {
        "server_id": sid, "domain": "IMG", "lease_id": "", "epoch": 0,
        "active_jobs": 0, "queue_depth": 0, "oldest_wait_s": 0.0,
        "loaded": "[]", "gpu_usage": "{}", "updated": time.time(),
        "models": [{
            "model": model,
            "group_id": placement.make_group_id("IMG", model, list(gpus)),
            "active": 0, "queue": 0, "oldest_wait_s": 0.0,
            "workers": len(gpus), "available": True, "loaded": False,
            "actual_gpus": [], "placement_adopt": 1,
            "center_placement": 1,
        }],
    }


def test_center_excludes_local_candidates_and_forward_targets(center_env):
    # local 配置完整且心跳/Agent 在线，也不能成为候选/直连/状态/fanout 目标
    with imagehub._agent_status_lock:
        imagehub._agent_status["local"] = {
            "online": True, "gpus": [{"index": 0}, {"index": 1}],
            "managed_gpus": [0, 1], "checked": time.time(),
            "address": "192.168.0.50", "agent_port": 5578}
    _heartbeat("local")
    assert all(sid != "local" for sid, _ in imagehub._cluster_server_entries())
    with mock.patch.object(imagehub, "_cluster_free_gpus",
                           return_value=[0, 1]):
        assert imagehub._cluster_placement_candidates("IMG", "qwen") == []
    assert imagehub._forward_live_domain_servers("IMG") == []
    assert imagehub._forward_live_domain_servers(
        "IMG", require_capability=True) == []
    with pytest.raises(imagehub._ForwardRouteError):
        imagehub._forward_state_server("IMG")
    with pytest.raises(imagehub._ForwardRouteError) as ei:
        imagehub._forward_target_base("local", 5569)
    assert ei.value.reason == "local_excluded"


def test_remote_available_alongside_local_never_selects_local(center_env):
    srv = {
        "id": "srv-a", "label": "a", "address": "192.168.0.70",
        "agent_port": 5578, "enabled": True, "drain": False,
        "agent_token_hash": imagehub._agent_hash("tok-a"),
        "reserved_gpus": [], "gpus_cached": [0, 1],
        "managed_gpus_cached": [0, 1], "gpus_cached_at": time.time(),
        "domains": {"IMG": {"enabled": True, "managed": True, "models": {
            "qwen": {"enabled": True, "gpus": [0, 1], "workers": 1,
                     "cards": 2, "concurrency": 1}}}},
    }
    imagehub._settings["servers"] = [srv]
    with imagehub._agent_status_lock:
        imagehub._agent_status["srv-a"] = {
            "online": True, "gpus": [{"index": 0}, {"index": 1}],
            "managed_gpus": [0, 1], "checked": time.time(),
            "address": "192.168.0.70", "agent_port": 5578,
            "config_epoch": imagehub._server_config_epoch(srv)}
        imagehub._agent_status["local"] = {
            "online": True, "gpus": [{"index": 0}, {"index": 1}],
            "managed_gpus": [0, 1], "checked": time.time(),
            "address": "192.168.0.50", "agent_port": 5578}
    _heartbeat("srv-a")
    _heartbeat("local")
    with mock.patch.object(imagehub, "_cluster_free_gpus",
                           return_value=[0, 1]):
        cands = imagehub._cluster_placement_candidates("IMG", "qwen")
    assert [c["server_id"] for c in cands] == ["srv-a"]
    assert imagehub._forward_state_server("IMG") == "srv-a"
    assert imagehub._forward_single_domain_server("IMG") == "srv-a"
