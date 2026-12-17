"""Task 11 FI1：ComfyUI-only flux2klein/nemotron 纳入 IMG 域受管模型/候选/心跳。"""
import copy
import time
from unittest import mock

import pytest

import app as imagehub
import placement


@pytest.fixture
def clean(monkeypatch):
    monkeypatch.setattr(imagehub, "_settings", copy.deepcopy(imagehub._settings))
    monkeypatch.setattr(imagehub, "_cluster_status", {})
    with imagehub._agent_status_lock:
        monkeypatch.setattr(imagehub, "_agent_status", {})
    # 注册恢复点：测试内直接赋 APP_ROLE 也会在 teardown 还原
    monkeypatch.setattr(imagehub, "APP_ROLE", imagehub.APP_ROLE)
    yield monkeypatch


def test_comfy_only_models_allowed_in_img_domain_and_validation(clean):
    for m in ("flux2klein", "nemotron"):
        assert m in imagehub._CLUSTER_MODEL_DOMAINS["IMG"]
        assert m in imagehub._forward_domain_allowed_models("IMG")
        assert imagehub._forward_validate_domain_model("IMG", m) == m
    cleaned = imagehub._clean_img_models(
        {"flux2klein": {"enabled": True, "gpus": [0, 1], "workers": 1,
                        "cards": 2, "concurrency": 1}},
        allowed_gpus=[0, 1])
    assert cleaned["flux2klein"]["gpus"] == [0, 1]
    assert cleaned["flux2klein"]["cards"] == 2
    assert cleaned["flux2klein"]["enabled"] is True
    meta, _ = imagehub._forward_domain_request_meta(
        "IMG", "/v1/images/generations", "POST",
        type("R", (), {"query_params": {}})(),
        {"ok": True, "occ": {"model": ["flux-2-klein"]}})
    assert meta == "flux2klein"


def _server(flux_implicit=True):
    models = {
        "qwen": {"enabled": True, "gpus": [0, 1], "workers": 1,
                 "cards": 2, "concurrency": 1},
    }
    img = {"enabled": True, "managed": True, "models": models,
           "model_enabled": {"qwen": True}}
    if flux_implicit:
        img["model_enabled"]["flux2klein"] = True
        img["model_enabled"]["nemotron"] = True
    else:
        models["flux2klein"] = {"enabled": True, "gpus": [0, 1],
                                "workers": 1, "cards": 2, "concurrency": 1}
    return {
        "id": "srv-a", "label": "a", "address": "192.168.0.70",
        "agent_port": 5578, "enabled": True, "drain": False,
        "agent_token_hash": imagehub._agent_hash("tok-a"),
        "reserved_gpus": [], "gpus_cached": [0, 1],
        "managed_gpus_cached": [0, 1], "gpus_cached_at": time.time(),
        "domains": {"IMG": img},
    }


def _heartbeat(model, gpus, workers):
    imagehub._cluster_status[("srv-a", "IMG")] = {
        "server_id": "srv-a", "domain": "IMG", "lease_id": "", "epoch": 0,
        "active_jobs": 0, "queue_depth": 0, "oldest_wait_s": 0.0,
        "loaded": "[]", "gpu_usage": "{}", "updated": time.time(),
        "models": [{
            "model": model,
            "group_id": placement.make_group_id("IMG", model, list(gpus)),
            "active": 0, "queue": 0, "oldest_wait_s": 0.0,
            "workers": workers, "available": True, "loaded": False,
            "actual_gpus": [], "placement_adopt": 1,
            "center_placement": 1,
        }],
    }


def test_center_candidate_for_comfy_only_explicit_and_implicit(clean):
    imagehub.APP_ROLE = "center"
    for implicit in (False, True):
        srv = _server(flux_implicit=implicit)
        imagehub._settings["servers"] = [srv]
        with imagehub._agent_status_lock:
            imagehub._agent_status.clear()
            imagehub._agent_status["srv-a"] = {
                "online": True, "gpus": [{"index": 0}, {"index": 1}],
                "managed_gpus": [0, 1], "checked": time.time(),
                "address": "192.168.0.70", "agent_port": 5578,
                "config_epoch": imagehub._server_config_epoch(srv)}
        _heartbeat("flux2klein", [0, 1], 2)
        with mock.patch.object(imagehub, "_cluster_free_gpus",
                               return_value=[0, 1]):
            cands = imagehub._cluster_placement_candidates(
                "IMG", "flux2klein")
        assert len(cands) == 1, (implicit, cands)
        assert cands[0]["server_id"] == "srv-a"
        assert tuple(cands[0]["gpus"]) == (0, 1)
        assert cands[0]["model"] == "flux2klein"


def test_node_comfy_only_implicit_heartbeat_and_binding_plan(clean):
    imagehub.APP_ROLE = "node"
    imagehub._settings.clear()
    imagehub._settings.update({
        "img_models": {
            "qwen": {"enabled": True, "gpus": [0, 1], "workers": 1,
                     "cards": 2, "concurrency": 1},
        },
        "model_enabled": {"qwen": True, "flux2klein": True},
        "local_domains": {"IMG": True},
        "reserved_gpus": [],
    })
    # 无 ComfyUI 能力时不合成隐式组、心跳不得声明 available=true
    clean.setattr(imagehub, "_comfy_capable", lambda: False)
    cfg = imagehub._cluster_local_server_cfg()
    models = cfg["domains"]["IMG"]["models"]
    assert "flux2klein" not in models
    clean.setattr(imagehub, "_comfy_capable", lambda: True)
    clean.setattr(imagehub, "_model_ready", lambda _k: True)
    cfg = imagehub._cluster_local_server_cfg()
    models = cfg["domains"]["IMG"]["models"]
    assert "flux2klein" in models
    assert models["flux2klein"]["gpus"] == [0, 1]
    assert models["flux2klein"]["cards"] == 2
    entries = imagehub._node_obs_img_models("IMG", sched_targets={})
    by = {(e["model"], e["group_id"]): e for e in entries}
    gid = placement.make_group_id("IMG", "flux2klein", [0, 1])
    assert ("flux2klein", gid) in by
    e = by[("flux2klein", gid)]
    # 心跳 workers 与本地真实并发一致（ComfyUI 单进程串行=1）
    assert e["workers"] == 1 and e["available"] is True
    assert e["loaded"] is False and e["actual_gpus"] == []
    # 无 ComfyUI 能力时即使显式配置也保持心跳 available=false
    clean.setattr(imagehub, "_comfy_capable", lambda: False)
    clean.setattr(imagehub, "_model_ready", lambda _k: False)
    explicit = {"flux2klein": {"enabled": True, "gpus": [0, 1],
                               "workers": 1, "cards": 2,
                               "concurrency": 1}}
    clean.setitem(imagehub._settings, "img_models", explicit)
    entries_off = imagehub._node_obs_img_models("IMG", sched_targets={})
    match_off = [x for x in entries_off
                 if x["group_id"] == gid and x["model"] == "flux2klein"]
    assert match_off and all(x["available"] is False for x in match_off)
    clean.setattr(imagehub, "_comfy_capable", lambda: True)
    clean.setattr(imagehub, "_model_ready", lambda _k: True)
    clean.setitem(imagehub._settings, "img_models", {
        "qwen": {"enabled": True, "gpus": [0, 1], "workers": 1,
                 "cards": 2, "concurrency": 1},
    })
    clean.setattr(imagehub, "_comfy_visible_gpus", lambda: [0, 1])
    plan = imagehub._img_group_binding_plan(
        {"placement_id": "plc_f1", "model": "flux2klein",
         "group_id": gid, "gpus": [0, 1], "workers": 2,
         "mem_budget_mb": 0}, "IMG", backend=None)
    assert plan["svc"] == "comfy" and plan["gpus"] == [0, 1]
