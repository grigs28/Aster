"""GPU 卡池 P0b Task 1：TTS 完整统一观测适配器测试（0.39.66）。

覆盖：
- 本地调度器 tts target active/waiting；
- 租约真实等待计数（_gw_post/api_tts_gw/本地 load/preload，快速路径不计）；
- 本地 qwen load/preload 加载 active，非 qwen 网关 load 不重复；
- async synth_jobs queued 与 running-between-items，不双计下层 active；
- 网关 non-qwen active/waiting、qwen 与本地 Qwen active 去重；
- 网关 loading_total 覆盖（loading_extra 入 queue_depth，不空闲假 0、不双计）；
- loaded_models 合并本地 qwen3-tts ready 与 gateway hot；
- 租约字段、gpu_usage；
- 网关不可达/结构/字段非法、sched/lease 异常跳过 TTS，不伪造 0；
- deadline 剩余预算约束，剩余 <=0 不请求网关；
- 只读被动：绝不调用 load/unload/acquire/release/stop/ensure 等控制函数；
- 观测期间不持有短锁做网络。

全部使用 fake 快照/时钟/网络，不启动真实后台线程或访问生产网络。
"""

import asyncio
import copy
import json
import threading
import time
from unittest import mock

import pytest
from fastapi import HTTPException
from starlette.requests import Request

import app as imagehub


EMPTY_GW = {"targets": {}, "hot": None, "loading": {}, "loading_total": 0}
OCR_HEALTH = {"ok": True, "domain": "OCR", "serving": 4, "waiting": 1}
PADDLE_HEALTH = {
    "ok": True, "domain": "PADDLEOCR", "serving": 2, "waiting": 3,
    "controller": {"ok": True, "state": "idle"},
    "engines_state": "known",
    "engines": {"vl": {"ready": True, "state": "ready"},
                "v6": {"ready": False, "state": "stopped"}},
}


class _Boom(BaseException):
    """用 BaseException 验证 finally 清理不会被 except Exception 吞掉。"""


class _FakeSched:
    def __init__(self, snap=None, exc=None):
        self.snap = snap
        self.exc = exc
        self.snapshot_calls = 0

    def snapshot(self):
        self.snapshot_calls += 1
        if self.exc is not None:
            raise self.exc
        return copy.deepcopy(self.snap)

    def submit(self, *args, **kwargs):
        raise AssertionError("queue_sched.submit called")

    def block(self, *args, **kwargs):
        raise AssertionError("queue_sched.block called")

    def unblock(self, *args, **kwargs):
        raise AssertionError("queue_sched.unblock called")


class _FakeResp:
    status = 200

    def __init__(self, body=b"RIFFwav", headers=None):
        self._body = body
        self.headers = headers or []

    def read(self, n=None):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _sched_active_waiting(active=0, waiting=0):
    return {"targets": {"tts": {"active": active, "waiting": waiting}}}


def _obs_counters():
    return imagehub._tts_obs_snapshot()


def _set_obs_counters(lease_waiters=0, extra_load_active=0):
    with imagehub._TTS_OBS_LOCK:
        imagehub._TTS_OBS.update({
            "lease_waiters": lease_waiters,
            "extra_load_active": extra_load_active,
        })


def _set_lease(lease_id="", epoch=0, expires=0.0, users=0, **extra):
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_LEASE.update({
            "id": lease_id, "epoch": epoch, "expires": expires,
            "users": users, "acquiring": False, "releasing": False,
            "release_token": "",
        })
        imagehub._TTS_LEASE.update(extra)


@pytest.fixture
def env(monkeypatch):
    old_role = imagehub.APP_ROLE
    old_sched = imagehub._sched
    old_tts = copy.deepcopy(imagehub._tts)
    with imagehub._cond:
        old_state = copy.deepcopy(imagehub._state)
    old_comfy = copy.deepcopy(imagehub._comfy_state)
    with imagehub._TTS_LEASE_CV:
        old_lease = copy.deepcopy(imagehub._TTS_LEASE)
        imagehub._TTS_LEASE.update({
            "id": "", "epoch": 0, "expires": 0.0, "users": 0,
            "acquiring": False, "releasing": False, "release_token": ""})
    with imagehub._tts_synth_jobs_lock:
        old_jobs = copy.deepcopy(imagehub._tts_synth_jobs)
        imagehub._tts_synth_jobs.clear()
    obs_existed = hasattr(imagehub, "_TTS_OBS_LOCK")
    old_obs = None
    if obs_existed:
        with imagehub._TTS_OBS_LOCK:
            old_obs = copy.deepcopy(imagehub._TTS_OBS)
            old_waits = copy.deepcopy(imagehub._TTS_OBS_WAIT_TIMES)
            imagehub._TTS_OBS.update({
                "lease_waiters": 0, "extra_load_active": 0})
            imagehub._TTS_OBS_WAIT_TIMES.clear()
    with imagehub._cond:
        imagehub._tts.update({
            "state": "stopped", "active": 0, "pending": 0, "error": None})
    with imagehub._cond:
        imagehub._state["loaded"] = None
        imagehub._state["comfy_loaded"] = None
    imagehub._comfy_state.clear()
    imagehub._comfy_state.update({"model": None, "confirmed_model": None})
    imagehub.APP_ROLE = "center"
    imagehub._sched = _FakeSched(_sched_active_waiting())
    warns = []

    def _warn(msg):
        # 本文件聚焦 TTS；ASR 无 fake 快照产生的噪声告警不纳入断言
        if "ASR" not in str(msg):
            warns.append(msg)

    monkeypatch.setattr(imagehub, "_node_obs_enabled_img_vid_domains",
                        lambda: {"IMG", "VID"})
    monkeypatch.setattr(imagehub, "_cluster_hb_warn", _warn)
    monkeypatch.setattr(imagehub, "_svc_alive_cached", lambda *a, **k: False)
    monkeypatch.setattr(imagehub, "_comfy_running", lambda *a, **k: False)
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                        lambda timeout=2.0: None)
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: copy.deepcopy(EMPTY_GW))
    # 本文件聚焦 TTS；OCR/PADDLEOCR 用固定合法 health 避免网络与额外告警
    monkeypatch.setattr(
        imagehub, "_gateway_health_snapshot",
        lambda base_url, timeout: copy.deepcopy(
            OCR_HEALTH if base_url == imagehub.OCR_GATEWAY_URL
            else PADDLE_HEALTH
            if base_url == imagehub.PADDLEOCR_GATEWAY_URL else None))
    try:
        yield {"warns": warns}
    finally:
        imagehub.APP_ROLE = old_role
        imagehub._sched = old_sched
        imagehub._tts.clear()
        imagehub._tts.update(old_tts)
        with imagehub._cond:
            imagehub._state.clear()
            imagehub._state.update(old_state)
        imagehub._comfy_state.clear()
        imagehub._comfy_state.update(old_comfy)
        with imagehub._TTS_LEASE_CV:
            imagehub._TTS_LEASE.clear()
            imagehub._TTS_LEASE.update(old_lease)
        with imagehub._tts_synth_jobs_lock:
            imagehub._tts_synth_jobs.clear()
            imagehub._tts_synth_jobs.update(old_jobs)
        if obs_existed:
            with imagehub._TTS_OBS_LOCK:
                imagehub._TTS_OBS.clear()
                imagehub._TTS_OBS.update(old_obs)
                imagehub._TTS_OBS_WAIT_TIMES.clear()
                imagehub._TTS_OBS_WAIT_TIMES.update(old_waits)


# ── 适配器：基础 idle / 本地 / 计数 ─────────────────────────────

def test_adapter_idle_true_zero_and_loaded_models(env, monkeypatch):
    imagehub._sched = _FakeSched(_sched_active_waiting(0, 0))
    out = imagehub._node_obs_tts_payload()
    assert out == {
        "domain": "TTS",
        "lease_id": "",
        "epoch": 0,
        "active_jobs": 0,
        "queue_depth": 0,
        "loaded_models": [],
        "gpu_usage": {},
        "oldest_wait_s": 0.0,
    }

    # 本地 state=ready 映射 qwen3-tts
    with imagehub._cond:
        imagehub._tts["state"] = "ready"
    out = imagehub._node_obs_tts_payload()
    assert out["loaded_models"] == ["qwen3-tts"]
    assert out["active_jobs"] == 0
    assert out["queue_depth"] == 0

    # gateway hot 合并、排序、去重
    hot_gw = {"targets": {}, "hot": "moss-vg", "loading": {},
              "loading_total": 0}
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: copy.deepcopy(hot_gw))
    out = imagehub._node_obs_tts_payload()
    assert out["loaded_models"] == ["moss-vg", "qwen3-tts"]

    hot_gw["hot"] = "qwen3-tts"
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: copy.deepcopy(hot_gw))
    out = imagehub._node_obs_tts_payload()
    assert out["loaded_models"] == ["qwen3-tts"]

    # 仅 hot（本地未 ready）
    with imagehub._cond:
        imagehub._tts["state"] = "stopped"
    hot_gw["hot"] = "cosyvoice3"
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: copy.deepcopy(hot_gw))
    out = imagehub._node_obs_tts_payload()
    assert out["loaded_models"] == ["cosyvoice3"]


def test_adapter_oldest_wait_combines_scheduler_gateway_and_async(env, monkeypatch):
    imagehub._sched = _FakeSched({
        "targets": {"tts": {"active": 0, "waiting": 1,
                            "oldest_wait_s": 2.5}}})
    gateway = {"targets": {
        "cosyvoice3": {"active": 0, "waiting": 1, "oldest_wait_s": 4.0},
        "idle-old": {"active": 0, "waiting": 0, "oldest_wait_s": 99.0}},
        "hot": None, "loading": {}, "loading_total": 0}
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: copy.deepcopy(gateway))
    with imagehub._tts_synth_jobs_lock:
        imagehub._tts_synth_jobs.update({
            "old": {"status": "queued", "created": time.time() - 1000.0,
                    "created_mono": time.monotonic() - 8.0,
                    "items": [{"status": "queued"}]},
        })
    out = imagehub._node_obs_tts_payload()
    assert 7.0 <= out["oldest_wait_s"] <= 10.0


def test_adapter_oldest_wait_includes_lease_waiter(env):
    with imagehub._TTS_OBS_LOCK:
        imagehub._TTS_OBS_WAIT_TIMES["wait-1"] = time.monotonic() - 6.0
        imagehub._TTS_OBS["lease_waiters"] = 1
    out = imagehub._node_obs_tts_payload()
    assert 5.0 <= out["oldest_wait_s"] <= 8.0


def test_lease_wait_count_and_oldest_share_atomic_snapshot(env, monkeypatch):
    with imagehub._TTS_OBS_LOCK:
        imagehub._TTS_OBS_WAIT_TIMES["old"] = time.monotonic() - 5.0
        imagehub._TTS_OBS["lease_waiters"] = 1

    def change_during_gateway(timeout=2):
        with imagehub._TTS_OBS_LOCK:
            imagehub._TTS_OBS_WAIT_TIMES.pop("old", None)
            imagehub._TTS_OBS_WAIT_TIMES["new"] = time.monotonic()
            imagehub._TTS_OBS["lease_waiters"] = 1
        return copy.deepcopy(EMPTY_GW)

    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot", change_during_gateway)
    out = imagehub._node_obs_tts_payload()
    assert 4.0 <= out["oldest_wait_s"] <= 7.0


def test_adapter_local_qwen_active_waiting_and_counters(env, monkeypatch):
    imagehub._sched = _FakeSched({
        "targets": {
            "direct:qwen": {"active": 5, "waiting": 6},
            "direct:h3v": {"active": 7, "waiting": 8},
            "tts": {"active": 2, "waiting": 3},
        }})
    _set_obs_counters(lease_waiters=4, extra_load_active=1)
    out = imagehub._node_obs_tts_payload()
    # local_qwen_active = 2 + 1 = 3
    assert out["active_jobs"] == 3
    # queue = local waiting 3 + lease waiters 4
    assert out["queue_depth"] == 7


def test_adapter_async_queued_and_between_items_no_double_count(env):
    with imagehub._tts_synth_jobs_lock:
        imagehub._tts_synth_jobs.update({
            "q1": {"status": "queued", "created": time.time(),
                   "items": [{"status": "queued"}]},
            "r_between": {"status": "running",
                          "items": [{"status": "ok"}, {"status": "queued"}]},
            "r_lower": {"status": "running",
                        "items": [{"status": "running"}]},
            "r_mixed": {"status": "running",
                        "items": [{"status": "ok"}, {"status": "running"}]},
            "done": {"status": "done",
                     "items": [{"status": "ok"}]},
            "err": {"status": "error", "items": []},
        })
    out = imagehub._node_obs_tts_payload()
    assert out["active_jobs"] == 1       # only r_between
    assert out["queue_depth"] == 1       # only q1

    # 下层 active（本地 sched）已计 running item，不得再加 between
    imagehub._sched = _FakeSched(_sched_active_waiting(1, 0))
    out = imagehub._node_obs_tts_payload()
    assert out["active_jobs"] == 2       # 1 lower + 1 between-items
    # running item 本身不加，若重复会变成 3


def test_adapter_gateway_nonqwen_and_qwen_overlap_dedup(env, monkeypatch):
    imagehub._sched = _FakeSched(_sched_active_waiting(2, 1))
    _set_obs_counters(lease_waiters=1, extra_load_active=1)
    with imagehub._tts_synth_jobs_lock:
        imagehub._tts_synth_jobs["q1"] = {
            "status": "queued", "items": [{"status": "queued"}]}
    gw = {
        "targets": {
            "qwen3-tts": {"active": 2, "waiting": 3},
            "moss": {"active": 2, "waiting": 4},
            "cosyvoice3": {"active": 1, "waiting": 0},
        },
        "hot": "moss", "loading": {"moss": 0}, "loading_total": 0,
    }
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: copy.deepcopy(gw))
    out = imagehub._node_obs_tts_payload()
    # qwen active = max(local 2+1, gw 2)=3; non-qwen 2+1=3 -> 6
    assert out["active_jobs"] == 6
    # queue = local 1 + lease 1 + async queued 1 + gw waiting 7 = 10
    assert out["queue_depth"] == 10
    assert out["loaded_models"] == ["moss"]

    # gateway qwen 更大：取 gateway
    gw["targets"]["qwen3-tts"]["active"] = 5
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: copy.deepcopy(gw))
    out = imagehub._node_obs_tts_payload()
    assert out["active_jobs"] == 8       # 5 + non-qwen 3


def test_adapter_gateway_group_targets_restore_model_name(env, monkeypatch):
    """网关组 target `model@group:<gid>` 必须按基础模型名分类：
    qwen3-tts 组请求参与 qwen 去重 max，不能误计入 non-qwen 导致双计。"""
    imagehub._sched = _FakeSched(_sched_active_waiting(0, 0))
    gw = {
        "targets": {
            "qwen3-tts@group:grp-q1": {
                "active": 2, "waiting": 3, "oldest_wait_s": 1.5},
            "moss@group:grp-m1": {
                "active": 1, "waiting": 2, "oldest_wait_s": 2.5},
        },
        "hot": None, "loading": {}, "loading_total": 0,
    }
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: copy.deepcopy(gw))
    out = imagehub._node_obs_tts_payload()
    # active = qwen 组 2 + non-qwen 组 1 = 3（若 qwen 误入 non-qwen 会是 4/双计）
    assert out["active_jobs"] == 3
    assert out["queue_depth"] == 5
    assert out["oldest_wait_s"] == 2.5

    # 本地 qwen active=4 与网关 qwen 组 active=2 取 max 去重：4 + moss 1 = 5
    imagehub._sched = _FakeSched(_sched_active_waiting(4, 0))
    out = imagehub._node_obs_tts_payload()
    assert out["active_jobs"] == 5

    # 非法组 target（空模型名）不猜测，跳过 TTS
    gw["targets"] = {"@group:grp-q1": {
        "active": 1, "waiting": 0, "oldest_wait_s": 0.0}}
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: copy.deepcopy(gw))
    with pytest.raises(ValueError):
        imagehub._node_obs_tts_payload()


def test_adapter_loading_total_extra_no_double_and_not_idle(env, monkeypatch):
    # loading_total > gateway active total -> extra 入 queue_depth
    gw = {
        "targets": {"qwen3-tts": {"active": 2, "waiting": 1,
                                    "oldest_wait_s": 2.0}},
        "hot": None, "loading": {"qwen3-tts": 3}, "loading_total": 3,
    }
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: copy.deepcopy(gw))
    out = imagehub._node_obs_tts_payload()
    assert out["active_jobs"] == 2
    assert out["queue_depth"] == 2       # waiting 1 + loading_extra 1
    assert out["oldest_wait_s"] is None  # 加载没有可靠等待时间戳
    assert out["active_jobs"] + out["queue_depth"] > 0

    # 无 active 但有 loading：不能报 idle 全 0
    gw = {
        "targets": {}, "hot": None,
        "loading": {"moss": 2}, "loading_total": 2,
    }
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: copy.deepcopy(gw))
    out = imagehub._node_obs_tts_payload()
    assert out["active_jobs"] == 0
    assert out["queue_depth"] == 2

    # loading_total <= active total：extra=0 不双计
    gw = {
        "targets": {"moss": {"active": 3, "waiting": 4}},
        "hot": None, "loading": {"moss": 1}, "loading_total": 1,
    }
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: copy.deepcopy(gw))
    out = imagehub._node_obs_tts_payload()
    assert out["active_jobs"] == 3
    assert out["queue_depth"] == 4


def test_adapter_lease_fields_and_gpu_usage(env):
    _set_lease("lease-7", 4, time.time() + 100, 2)
    out = imagehub._node_obs_tts_payload()
    assert out["lease_id"] == "lease-7"
    assert out["epoch"] == 4
    assert out["gpu_usage"] == {}

    # 无 lease id 时空/0
    _set_lease("", 3, 0.0, 0)
    out = imagehub._node_obs_tts_payload()
    assert out["lease_id"] == ""
    assert out["epoch"] == 0


def test_adapter_minimal_gateway_snapshot_valid(env, monkeypatch):
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: {"targets": {},
                                           "loading_total": 0})
    out = imagehub._node_obs_tts_payload()
    assert out["active_jobs"] == 0
    assert out["queue_depth"] == 0


# ── 非法/缺测跳过，不伪造 0 ─────────────────────────────────────

@pytest.mark.parametrize("snap", [
    None,
    [],
    "text",
    {},
    {"targets": [], "loading_total": 0},
    {"targets": {}},
    {"targets": {}, "loading_total": True},
    {"targets": {}, "loading_total": -1},
    {"targets": {}, "loading_total": "0"},
    {"targets": {}, "loading_total": 0.0},
    {"targets": {}, "loading_total": None},
    {"targets": {"moss": {"active": True, "waiting": 0}},
     "loading_total": 0},
    {"targets": {"moss": {"active": -1, "waiting": 0}},
     "loading_total": 0},
    {"targets": {"moss": {"active": "1", "waiting": 0}},
     "loading_total": 0},
    {"targets": {"moss": {"active": 1.0, "waiting": 0}},
     "loading_total": 0},
    {"targets": {"moss": {"active": 0}},
     "loading_total": 0},
    {"targets": {"moss": {"active": 0, "waiting": True}},
     "loading_total": 0},
    {"targets": {"moss": {"active": 0, "waiting": -1}},
     "loading_total": 0},
    {"targets": {"moss": {"active": 0, "waiting": "1"}},
     "loading_total": 0},
    {"targets": {"moss": "bad"}, "loading_total": 0},
    {"targets": {1: {"active": 0, "waiting": 0}}, "loading_total": 0},
    {"targets": {}, "loading": [], "loading_total": 0},
    {"targets": {}, "loading": {"moss": True}, "loading_total": 0},
    {"targets": {}, "loading": {"moss": -1}, "loading_total": 0},
    {"targets": {}, "loading": {"moss": "1"}, "loading_total": 0},
    {"targets": {}, "loading": {1: 1}, "loading_total": 0},
    {"targets": {}, "hot": 123, "loading_total": 0},
    {"targets": {}, "hot": "", "loading_total": 0},
    {"targets": {}, "hot": [], "loading_total": 0},
])
def test_adapter_invalid_gateway_skips_entire_domain(env, monkeypatch, snap):
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: snap)
    with pytest.raises(Exception):
        imagehub._node_obs_tts_payload()


def test_adapter_gateway_unreachable_and_exception_skip(env, monkeypatch):
    for fn in (lambda timeout=2: None,
               lambda timeout=2: (_ for _ in ()).throw(
                   RuntimeError("gateway boom"))):
        monkeypatch.setattr(imagehub, "_gateway_queue_snapshot", fn)
        with pytest.raises(Exception):
            imagehub._node_obs_tts_payload()


@pytest.mark.parametrize("sched", [
    None,
    _FakeSched(exc=RuntimeError("sched boom")),
    _FakeSched({}),
    _FakeSched({"targets": []}),
    _FakeSched({"targets": {"tts": "bad"}}),
    _FakeSched({"targets": {"tts": {"active": True, "waiting": 0}}}),
    _FakeSched({"targets": {"tts": {"active": -1, "waiting": 0}}}),
    _FakeSched({"targets": {"tts": {"active": "1", "waiting": 0}}}),
    _FakeSched({"targets": {"tts": {"active": 0, "waiting": True}}}),
    _FakeSched({"targets": {"tts": {"active": 0, "waiting": -1}}}),
    _FakeSched({"targets": {"tts": {"active": 0}}}),
    _FakeSched({"targets": {1: {"active": 0, "waiting": 0}}}),
])
def test_adapter_invalid_local_sched_skips(env, sched):
    imagehub._sched = sched
    with pytest.raises(Exception):
        imagehub._node_obs_tts_payload()


def test_adapter_non_tts_invalid_target_does_not_affect_tts(env):
    imagehub._sched = _FakeSched({
        "targets": {
            "direct:qwen": {"active": True, "waiting": -1},
            "tts": {"active": 0, "waiting": 0},
        }})
    out = imagehub._node_obs_tts_payload()
    assert out["active_jobs"] == 0
    assert out["queue_depth"] == 0


@pytest.mark.parametrize("bad_lease", [
    {"id": 123, "epoch": 0},
    {"id": "x", "epoch": True},
    {"id": "x", "epoch": -1},
    {"id": "x", "epoch": "1"},
    {"id": "x", "epoch": None},
])
def test_adapter_invalid_lease_skips(env, bad_lease):
    with imagehub._TTS_LEASE_CV:
        imagehub._TTS_LEASE.update(bad_lease)
    with pytest.raises(Exception):
        imagehub._node_obs_tts_payload()


def test_adapter_invalid_tts_state_skips(env):
    with imagehub._cond:
        imagehub._tts["state"] = True
    with pytest.raises(Exception):
        imagehub._node_obs_tts_payload()


# ── deadline ───────────────────────────────────────────────────

def test_adapter_deadline_bounds_and_past_skips_gateway(env, monkeypatch):
    calls = []

    def fake_snapshot(timeout=2):
        calls.append(timeout)
        return copy.deepcopy(EMPTY_GW)

    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot", fake_snapshot)

    out = imagehub._node_obs_tts_payload(deadline=5.5,
                                         clock=lambda: 0.0)
    assert calls == [2.0]
    assert out["active_jobs"] == 0

    calls.clear()
    imagehub._node_obs_tts_payload(deadline=1.5, clock=lambda: 0.0)
    assert calls == [1.5]

    calls.clear()
    with pytest.raises(Exception):
        imagehub._node_obs_tts_payload(deadline=1.0, clock=lambda: 1.0)
    assert calls == []
    with pytest.raises(Exception):
        imagehub._node_obs_tts_payload(deadline=1.0, clock=lambda: 2.0)
    assert calls == []


# ── _node_domain_observation 集成与隔离 ────────────────────────

def _enable_obs(env, monkeypatch):
    imagehub._sched = _FakeSched({
        "targets": {
            "direct:qwen": {"active": 1, "waiting": 2},
            "direct:h3v": {"active": 2, "waiting": 3},
            "tts": {"active": 1, "waiting": 2},
        }})
    gw = {"targets": {"moss": {"active": 2, "waiting": 1}},
          "hot": "moss", "loading": {}, "loading_total": 0}
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: copy.deepcopy(gw))
    with imagehub._cond:
        imagehub._tts["state"] = "ready"


def test_observation_includes_tts_and_isolates_domains(env, monkeypatch):
    _enable_obs(env, monkeypatch)
    obs = imagehub._node_domain_observation()
    assert [x["domain"] for x in obs] == [
        "IMG", "VID", "TTS", "OCR", "PADDLEOCR"]
    by = {x["domain"]: x for x in obs}
    assert by["IMG"]["active_jobs"] == 1
    assert by["VID"]["active_jobs"] == 2
    # TTS: local qwen active 1, gateway non-qwen active 2 -> 3
    assert by["TTS"]["active_jobs"] == 3
    # queue: local tts waiting 2 + gateway waiting 1 = 3
    assert by["TTS"]["queue_depth"] == 3
    assert by["TTS"]["loaded_models"] == ["moss", "qwen3-tts"]
    assert by["TTS"]["lease_id"] == ""
    assert by["TTS"]["epoch"] == 0
    assert by["TTS"]["gpu_usage"] == {}
    # OCR/PADDLEOCR 与 TTS 同轮真实生产者输出
    assert by["OCR"]["active_jobs"] == 4
    assert by["OCR"]["queue_depth"] == 1
    assert by["OCR"]["loaded_models"] == []
    assert by["PADDLEOCR"]["active_jobs"] == 2
    assert by["PADDLEOCR"]["queue_depth"] == 3
    assert by["PADDLEOCR"]["loaded_models"] == ["vl"]
    assert env["warns"] == []

    # TTS 网关非法只跳过 TTS，IMG/VID/OCR/PADDLEOCR 仍上报
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: {"targets": [], "loading_total": 0})
    obs = {x["domain"]: x for x in imagehub._node_domain_observation()}
    assert sorted(obs) == ["IMG", "OCR", "PADDLEOCR", "VID"]
    assert len(env["warns"]) == 1 and "TTS" in env["warns"][0]

    # IMG 目标非法只跳过 IMG，VID 与 TTS/OCR/PADDLEOCR 仍上报
    env["warns"].clear()
    imagehub._sched = _FakeSched({
        "targets": {
            "direct:qwen": {"active": True, "waiting": 1},
            "direct:h3v": {"active": 1, "waiting": 1},
            "tts": {"active": 0, "waiting": 0},
        }})
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: copy.deepcopy(EMPTY_GW))
    obs = {x["domain"]: x for x in imagehub._node_domain_observation()}
    assert sorted(obs) == ["OCR", "PADDLEOCR", "TTS", "VID"]
    assert obs["TTS"]["active_jobs"] == 0

    # TTS 与 ASR/IMG/VID/OCR/PADDLEOCR 同时存在互不影响
    env["warns"].clear()
    imagehub._sched = _FakeSched(
        {"targets": {"direct:qwen": {"active": 0, "waiting": 0},
                     "direct:h3v": {"active": 0, "waiting": 0}}})
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                        lambda timeout=2.0: {
                            "targets": {"asr:m": {"active": 1,
                                                  "waiting": 2}},
                            "hot": None, "loading_total": 0})
    obs = imagehub._node_domain_observation()
    assert sorted(x["domain"] for x in obs) == [
        "ASR", "IMG", "OCR", "PADDLEOCR", "TTS", "VID"]
    assert {x["domain"]: x for x in obs}["TTS"]["active_jobs"] == 0


def test_observation_deadline_past_skips_tts_gateway_only(env, monkeypatch):
    _enable_obs(env, monkeypatch)
    calls = []

    def fake_snapshot(timeout=2):
        calls.append(timeout)
        return copy.deepcopy(EMPTY_GW)

    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot", fake_snapshot)
    obs = {x["domain"]: x for x in imagehub._node_domain_observation(
        deadline=1.0, clock=lambda: 2.0)}
    assert calls == []
    assert sorted(obs) == ["IMG", "VID"]
    assert any("TTS" in w for w in env["warns"])
    # OCR/PADDLEOCR 也受同一 deadline 约束，剩余 <=0 不请求
    assert not any(x in obs for x in ("OCR", "PADDLEOCR"))


# ── 被动性：绝不调用控制函数，不持锁做网络 ─────────────────────

def test_observation_passive_no_control_calls_and_no_locks_held(env, monkeypatch):
    _enable_obs(env, monkeypatch)
    forbidden = (
        "_tts_start", "_tts_stop", "_tts_begin_request", "_tts_end_request",
        "_tts_lease_acquire", "_tts_lease_put", "acquire_model",
        "release_model", "stop_service", "_stop_comfy", "ensure_comfy",
        "_forward_target", "_cluster_acquire", "_cluster_release_locked",
        "_cluster_write_lease", "_save_settings",
    )
    for name in forbidden:
        monkeypatch.setattr(
            imagehub, name,
            lambda *a, _n=name, **k: (_ for _ in ()).throw(
                AssertionError(_n + " must not be called")))

    # 观测调用网关时不得持有短锁
    lock_states = {}

    def fake_snapshot(timeout=2):
        for lname, lock in (("lease", imagehub._TTS_LEASE_LOCK),
                            ("jobs", imagehub._tts_synth_jobs_lock),
                            ("obs", imagehub._TTS_OBS_LOCK)):
            got = lock.acquire(blocking=False)
            lock_states[lname] = got
            if got:
                lock.release()
        lock_states["cond_owned"] = bool(
            getattr(imagehub._cond, "_is_owned", lambda: False)())
        return copy.deepcopy(EMPTY_GW)

    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot", fake_snapshot)
    _set_lease("lease-9", 2, time.time() + 100, 1)
    tts_before = copy.deepcopy(imagehub._tts)
    lease_before = copy.deepcopy(imagehub._TTS_LEASE)
    sched_before = copy.deepcopy(imagehub._sched.snap)
    obs = imagehub._node_domain_observation()
    assert [x["domain"] for x in obs] == [
        "IMG", "VID", "TTS", "OCR", "PADDLEOCR"]
    assert lock_states == {"lease": True, "jobs": True, "obs": True,
                           "cond_owned": False}
    assert imagehub._sched.snapshot_calls == 1
    assert imagehub._tts == tts_before
    assert imagehub._TTS_LEASE == lease_before
    assert imagehub._sched.snap == sched_before
    assert env["warns"] == []


# ── TTS 租约等待计数 ────────────────────────────────────────────

def test_lease_acquire_fast_path_and_non_node_do_not_count(env, monkeypatch):
    imagehub.APP_ROLE = "node"
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "tok"))
    monkeypatch.setattr(imagehub, "_tts_lease_start_renewer_locked",
                        lambda: None)
    monkeypatch.setattr(
        imagehub, "_center_lease_post",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("center must not be called on fast path")))
    _set_lease("lease-f", 2, time.time() + 100, 0)
    tok = imagehub._tts_lease_acquire(30, observe_wait=True)
    assert tok == "lease-f:2"
    assert _obs_counters()["lease_waiters"] == 0
    with imagehub._TTS_LEASE_CV:
        assert imagehub._TTS_LEASE["users"] == 1

    imagehub.APP_ROLE = "center"
    assert imagehub._tts_lease_acquire(30, observe_wait=True) == "local"
    assert _obs_counters()["lease_waiters"] == 0

    imagehub.APP_ROLE = "node"
    monkeypatch.setattr(imagehub, "_node_center_creds", lambda: ("", ""))
    assert imagehub._tts_lease_acquire(30, observe_wait=True) == ""
    assert _obs_counters()["lease_waiters"] == 0


def test_lease_acquire_cv_wait_counts_and_cleans_up(env, monkeypatch):
    imagehub.APP_ROLE = "node"
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "tok"))
    monkeypatch.setattr(imagehub, "_tts_lease_start_renewer_locked",
                        lambda: None)
    _set_lease("", 0, 0.0, 0, acquiring=True)

    seen = {}

    def fake_wait(timeout=None):
        seen["wait_count"] = _obs_counters()["lease_waiters"]
        raise _Boom("stop in cv wait")

    monkeypatch.setattr(imagehub._TTS_LEASE_CV, "wait", fake_wait)
    with pytest.raises(_Boom):
        imagehub._tts_lease_acquire(30, observe_wait=True)
    assert seen["wait_count"] == 1
    assert _obs_counters()["lease_waiters"] == 0

    # observe_wait=False（_tts_generation/batch）不重复计数
    seen.clear()
    with pytest.raises(_Boom):
        imagehub._tts_lease_acquire(30)
    assert seen["wait_count"] == 0
    assert _obs_counters()["lease_waiters"] == 0


def test_lease_acquire_center_request_and_retry_sleep_counting(
        env, monkeypatch):
    imagehub.APP_ROLE = "node"
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "tok"))
    monkeypatch.setattr(imagehub, "_tts_lease_start_renewer_locked",
                        lambda: None)
    _set_lease()

    seen = []

    def fake_post(path, body, timeout=30):
        seen.append(_obs_counters()["lease_waiters"])
        return {"lease_id": "L1", "epoch": 1,
                "expires_at": time.time() + 300}

    monkeypatch.setattr(imagehub, "_center_lease_post", fake_post)
    tok = imagehub._tts_lease_acquire(30, observe_wait=True)
    assert tok == "L1:1"
    assert seen == [1]
    assert _obs_counters()["lease_waiters"] == 0
    # 快速路径后续调用不计
    seen.clear()
    tok = imagehub._tts_lease_acquire(30, observe_wait=True)
    assert tok == "L1:1"
    assert seen == []
    assert _obs_counters()["lease_waiters"] == 0

    # 异常清理
    _set_lease()

    def boom_post(path, body, timeout=30):
        assert _obs_counters()["lease_waiters"] == 1
        raise _Boom("center interrupted")

    monkeypatch.setattr(imagehub, "_center_lease_post", boom_post)
    with pytest.raises(_Boom):
        imagehub._tts_lease_acquire(30, observe_wait=True)
    assert _obs_counters()["lease_waiters"] == 0

    # retry sleep 期间保持计数，finally 清理
    _set_lease()
    seen.clear()

    def no_lease_post(path, body, timeout=30):
        seen.append(_obs_counters()["lease_waiters"])
        return {}

    def fake_sleep(sec):
        seen.append(_obs_counters()["lease_waiters"])
        raise _Boom("stop in sleep")

    monkeypatch.setattr(imagehub, "_center_lease_post", no_lease_post)
    monkeypatch.setattr(imagehub.time, "sleep", fake_sleep)
    with pytest.raises(_Boom):
        imagehub._tts_lease_acquire(30, observe_wait=True)
    assert seen == [1, 1]
    assert _obs_counters()["lease_waiters"] == 0


def test_lease_acquire_default_observe_wait_false_never_counts(
        env, monkeypatch):
    imagehub.APP_ROLE = "node"
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "tok"))
    monkeypatch.setattr(imagehub, "_tts_lease_start_renewer_locked",
                        lambda: None)
    _set_lease()
    seen = []

    def fake_post(path, body, timeout=30):
        seen.append(_obs_counters()["lease_waiters"])
        return {"lease_id": "L2", "epoch": 3,
                "expires_at": time.time() + 300}

    monkeypatch.setattr(imagehub, "_center_lease_post", fake_post)
    assert imagehub._tts_lease_acquire(30) == "L2:3"
    assert seen == [0]
    assert _obs_counters()["lease_waiters"] == 0


# ── extra_load_active 与调用点 ─────────────────────────────────

def test_extra_load_context_counts_and_cleans_up(env):
    with imagehub._tts_obs_extra_load():
        assert _obs_counters()["extra_load_active"] == 1
        assert imagehub._node_obs_tts_payload()["active_jobs"] == 1
    assert _obs_counters()["extra_load_active"] == 0
    with pytest.raises(_Boom):
        with imagehub._tts_obs_extra_load():
            assert _obs_counters()["extra_load_active"] == 1
            raise _Boom("boom")
    assert _obs_counters()["extra_load_active"] == 0


def test_gw_post_passes_observe_wait(env, monkeypatch):
    calls = []

    def fake_acquire(wait_s=600, observe_wait=False):
        calls.append((wait_s, observe_wait))
        return ""

    monkeypatch.setattr(imagehub, "_tts_lease_acquire", fake_acquire)
    with pytest.raises(HTTPException) as ei:
        imagehub._gw_post("/api/speak", b"{}", "application/json")
    assert ei.value.status_code == 503
    assert calls == [(int(imagehub._settings.get("queue_timeout") or 600),
                      True)]


def test_gw_post_real_lease_wait_counted(env, monkeypatch):
    imagehub.APP_ROLE = "node"
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "tok"))
    monkeypatch.setattr(imagehub, "_tts_lease_start_renewer_locked",
                        lambda: None)
    monkeypatch.setattr(imagehub, "_tts_stop", lambda *a, **k: None)
    _set_lease()
    started = threading.Event()
    release = threading.Event()

    def fake_post(path, body, timeout=30):
        if path.endswith("/acquire"):
            started.set()
            assert release.wait(3)
            return {"lease_id": "L9", "epoch": 1,
                    "expires_at": time.time() + 300}
        return {"ok": True}

    monkeypatch.setattr(imagehub, "_center_lease_post", fake_post)
    monkeypatch.setattr(imagehub._AGENT_OPENER, "open",
                        lambda req, timeout=None: _FakeResp(b"ok"))
    result = {}

    def run():
        result["res"] = imagehub._gw_post(
            "/api/speak", b"{}", "application/json", timeout=1)

    t = threading.Thread(target=run)
    t.start()
    assert started.wait(2), "center acquire not started"
    assert _obs_counters()["lease_waiters"] == 1
    release.set()
    t.join(3)
    assert not t.is_alive()
    assert result["res"] == (200, b"ok")
    assert _obs_counters()["lease_waiters"] == 0


def test_api_tts_gw_passes_observe_wait(env, monkeypatch):
    calls = []

    def fake_acquire(wait_s=600, observe_wait=False):
        calls.append(observe_wait)
        return ""

    monkeypatch.setattr(imagehub, "_tts_lease_acquire", fake_acquire)
    monkeypatch.setattr(imagehub, "_gw_caller",
                        lambda request: {"name": "admin", "role": "admin"})
    body = json.dumps({"model": "moss", "text": "hi"}).encode()

    async def _recv():
        return {"type": "http.request", "body": body, "more_body": False}

    req = Request({
        "type": "http", "method": "POST",
        "path": "/api/tts/gw/api/speak",
        "headers": [(b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode())],
        "query_string": b"",
    }, _recv)
    with pytest.raises(HTTPException) as ei:
        asyncio.run(imagehub.api_tts_gw("api/speak", req))
    assert ei.value.status_code == 503
    assert calls == [True]


def test_api_tts_load_counts_lease_wait_and_load_active(env, monkeypatch):
    imagehub.APP_ROLE = "node"
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "tok"))
    monkeypatch.setattr(imagehub, "_tts_lease_start_renewer_locked",
                        lambda: None)
    monkeypatch.setattr(imagehub, "_tts_stop", lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    _set_lease()
    started = threading.Event()
    release = threading.Event()
    begin_seen = {}

    def fake_post(path, body, timeout=30):
        if path.endswith("/acquire"):
            started.set()
            assert release.wait(3)
            return {"lease_id": "L10", "epoch": 2,
                    "expires_at": time.time() + 300}
        return {"ok": True}

    def fake_begin(timeout=600):
        begin_seen["lease_waiters"] = _obs_counters()["lease_waiters"]
        begin_seen["extra"] = _obs_counters()["extra_load_active"]
        begin_seen["payload_active"] = \
            imagehub._node_obs_tts_payload()["active_jobs"]
        release.wait(3)
        return True

    ended = []
    monkeypatch.setattr(imagehub, "_center_lease_post", fake_post)
    monkeypatch.setattr(imagehub, "_tts_begin_request", fake_begin)
    monkeypatch.setattr(imagehub, "_tts_end_request",
                        lambda: ended.append(1))
    result = {}

    def run():
        result["res"] = imagehub.api_tts_load(None, None)

    t = threading.Thread(target=run)
    t.start()
    assert started.wait(2)
    assert _obs_counters()["lease_waiters"] == 1
    assert _obs_counters()["extra_load_active"] == 0
    release.set()
    t.join(3)
    assert not t.is_alive()
    assert result["res"] == {"ok": True, "state": "stopped"}
    assert begin_seen == {"lease_waiters": 0, "extra": 1,
                          "payload_active": 1}
    assert ended == [1]
    assert _obs_counters() == {"lease_waiters": 0, "extra_load_active": 0}


def test_preload_tts_qwen_and_gateway_extra_load(env, monkeypatch):
    imagehub.APP_ROLE = "node"
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "tok"))
    monkeypatch.setattr(imagehub, "_tts_lease_start_renewer_locked",
                        lambda: None)
    monkeypatch.setattr(imagehub, "_tts_stop", lambda *a, **k: None)
    _set_lease()

    def fake_post(path, body, timeout=30):
        return {"lease_id": "L11", "epoch": 1,
                "expires_at": time.time() + 300}

    monkeypatch.setattr(imagehub, "_center_lease_post", fake_post)
    seen = {}

    def fake_begin(timeout=600):
        seen["extra"] = _obs_counters()["extra_load_active"]
        seen["active"] = imagehub._node_obs_tts_payload()["active_jobs"]
        return True

    monkeypatch.setattr(imagehub, "_tts_begin_request", fake_begin)
    monkeypatch.setattr(imagehub, "_tts_end_request", lambda: None)
    acq_args = []
    real_acquire = imagehub._tts_lease_acquire

    def spy_acquire(wait_s=600, observe_wait=False):
        acq_args.append(observe_wait)
        return real_acquire(wait_s, observe_wait=observe_wait)

    monkeypatch.setattr(imagehub, "_tts_lease_acquire", spy_acquire)
    assert imagehub._do_preload_tts("qwen3-tts") == {
        "ok": True, "model": "qwen3-tts"}
    assert seen == {"extra": 1, "active": 1}
    assert acq_args == [True]
    assert _obs_counters() == {"lease_waiters": 0, "extra_load_active": 0}

    # 深拷贝/重建 lease 以便非 qwen 路径取租约
    _set_lease()
    begin_seen = {}

    def fake_urlopen(req, timeout=None):
        begin_seen["extra"] = _obs_counters()["extra_load_active"]
        return _FakeResp(b"")

    monkeypatch.setattr(imagehub.urllib.request, "urlopen", fake_urlopen)
    assert imagehub._do_preload_tts("moss") == {
        "ok": True, "model": "moss"}
    assert begin_seen["extra"] == 0
    assert acq_args == [True, True]
    assert _obs_counters() == {"lease_waiters": 0, "extra_load_active": 0}


def test_api_tts_load_exception_cleans_extra_active(env, monkeypatch):
    imagehub.APP_ROLE = "center"
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_tts_lease_acquire",
                        lambda *a, **k: "local")
    monkeypatch.setattr(imagehub, "_tts_lease_put", lambda *a, **k: None)

    def boom_begin(timeout=600):
        assert _obs_counters()["extra_load_active"] == 1
        raise _Boom("load boom")

    monkeypatch.setattr(imagehub, "_tts_begin_request", boom_begin)
    with pytest.raises(_Boom):
        imagehub.api_tts_load(None, None)
    assert _obs_counters() == {"lease_waiters": 0, "extra_load_active": 0}


def test_tts_generation_not_double_counted_in_lease_waiters(env, monkeypatch):
    imagehub.APP_ROLE = "center"
    imagehub._sched = None
    calls = []

    def fake_acquire(wait_s=600, observe_wait=False):
        calls.append(observe_wait)
        return ""

    monkeypatch.setattr(imagehub, "_tts_lease_acquire", fake_acquire)
    with pytest.raises(HTTPException) as ei:
        imagehub._tts_generation(lambda: "never")
    assert ei.value.status_code == 503
    assert calls == [False]
    with imagehub._cond:
        assert imagehub._tts["pending"] == 0


def test_preload_non_qwen_does_not_extra_active(env, monkeypatch):
    imagehub.APP_ROLE = "center"
    monkeypatch.setattr(imagehub, "_tts_lease_acquire",
                        lambda *a, **k: "local")
    monkeypatch.setattr(imagehub, "_tts_lease_put", lambda *a, **k: None)
    called = {}

    def fake_urlopen(req, timeout=None):
        called["extra"] = _obs_counters()["extra_load_active"]
        return _FakeResp(b"")

    monkeypatch.setattr(imagehub.urllib.request, "urlopen", fake_urlopen)
    assert imagehub._do_preload_tts("moss")["ok"] is True
    assert called["extra"] == 0
    assert _obs_counters() == {"lease_waiters": 0, "extra_load_active": 0}
