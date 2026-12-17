"""Task 11 FI6：BFF 图像请求只让路冲突 GPU 的 TTS 组/worker/网关组。"""
import copy
import threading
import time

import pytest

import app as imagehub


@pytest.fixture
def bff_env(monkeypatch):
    old_groups = copy.deepcopy(imagehub._TTS_GROUPS)
    old_workers = list(imagehub.TTS_WORKERS)
    old_tts = copy.deepcopy(imagehub._tts)
    old_state = copy.deepcopy(imagehub._state)
    old_pending = imagehub._state.get("image_pending", 0)
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS.clear()
        imagehub._TTS_GROUPS["lease-conf"] = {
            "id": "lease-conf", "epoch": 1, "gpus": [1], "users": 0,
            "active": 0, "pending": 0, "group_id": "g-conf",
            "model": "qwen3-tts", "workers": 1, "mem_budget_mb": 0,
            "accepting": True, "stopping": False, "releasing": False,
            "release_token": "", "worker_specs": [{"port": 5601, "gpu": 1}],
            "waiting_since": {}, "placement_id": "plc-c",
        }
        imagehub._TTS_GROUPS["lease-other"] = {
            "id": "lease-other", "epoch": 1, "gpus": [0], "users": 0,
            "active": 0, "pending": 0, "group_id": "g-other",
            "model": "qwen3-tts", "workers": 1, "mem_budget_mb": 0,
            "accepting": True, "stopping": False, "releasing": False,
            "release_token": "", "worker_specs": [{"port": 5600, "gpu": 0}],
            "waiting_since": {}, "placement_id": "plc-o",
        }
    imagehub.TTS_WORKERS[:] = [{"port": 5600, "gpu": 0},
                               {"port": 5601, "gpu": 1}]
    imagehub._tts.update({"active": 0, "pending": 0, "state": "ready"})
    yield monkeypatch
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_GROUPS.clear()
        imagehub._TTS_GROUPS.update(old_groups)
    imagehub.TTS_WORKERS[:] = old_workers
    imagehub._tts.clear()
    imagehub._tts.update(old_tts)
    imagehub._state.clear()
    imagehub._state.update(old_state)
    imagehub._state["image_pending"] = old_pending


def test_bff_release_for_image_gpus_only_conflict_group_and_worker(bff_env):
    m = bff_env
    retries = []
    stopped = []
    gw_targets = []

    def fake_retry(entry=None):
        retries.append(copy.deepcopy(entry))
        if isinstance(entry, dict):
            with imagehub._TTS_LEASE_CV:
                imagehub._TTS_GROUPS.pop(entry.get("id"), None)

    m.setattr(imagehub, "_tts_group_start_release_retry", fake_retry)
    m.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    m.setattr(imagehub, "_arbiter_release", lambda: None)
    m.setattr(imagehub, "_wait_asr_idle", lambda t, gpus=None: True)
    m.setattr(imagehub, "_asr_gateway_unload",
              lambda *a, **k: True)
    m.setattr(imagehub, "_tts_json",
              lambda path, timeout=5, port=None: {"active": 0, "pending": 0})
    m.setattr(imagehub, "_tts_stop",
              lambda *a, **k: stopped.append(k.get("specs")))
    m.setattr(imagehub, "_tts_local_workers_stopped", lambda specs=None: True)
    m.setattr(imagehub, "_gateway_release_target_gpus",
              lambda target, deadline: gw_targets.append(list(target)))
    before = imagehub._state.get("image_pending", 0)
    imagehub._tts_release_for_image_gpus(5, [1])
    assert imagehub._state.get("image_pending") == before + 1
    with imagehub._TTS_LEASE_CV:
        # 冲突组已释放移除；无关 GPU0 组完整保留
        assert "lease-conf" not in imagehub._TTS_GROUPS
        other = imagehub._TTS_GROUPS.get("lease-other")
        assert other is not None
        assert other["stopping"] is False and other["releasing"] is False
        assert other["accepting"] is True
    assert len(retries) == 1 and retries[0]["id"] == "lease-conf"
    assert stopped and all(
        all(int(w["gpu"]) == 1 for w in specs or []) for specs in stopped)
    assert all(w["port"] == 5601 for specs in stopped for w in (specs or []))
    assert gw_targets == [[1]]
    imagehub._state["image_pending"] = before


def test_gateway_release_target_gpus_only_unloads_conflicting_group(bff_env):
    m = bff_env
    unloaded = []
    queue = {"groups": [
        {"model": "cosyvoice3", "group_id": "g0", "gpus": [0],
         "workers": 1, "active": 0, "queue": 0, "mem_budget_mb": 0},
        {"model": "cosyvoice3", "group_id": "g1", "gpus": [1],
         "workers": 1, "active": 0, "queue": 0, "mem_budget_mb": 0},
    ]}

    def fake_req(path, method="GET", payload=None, timeout=10):
        if path == "/api/queue":
            return copy.deepcopy(queue)
        if path == "/api/unload":
            unloaded.append(copy.deepcopy(payload))
            return {"ok": True}
        if path == "/api/models":
            return {"models": {
                "cosyvoice3": {"workers": [
                    {"port": 5580, "gpus": [0], "alive": True,
                     "loaded": True},
                    {"port": 5581, "gpus": [1], "alive": True,
                     "loaded": False}]},
            }}
        raise AssertionError(path)

    m.setattr(imagehub, "_gateway_request_json", fake_req)
    imagehub._gateway_release_target_gpus([1], time.time() + 5)
    assert len(unloaded) == 1
    assert unloaded[0]["group_id"] == "g1"
    assert unloaded[0]["gpus"] == [1]
