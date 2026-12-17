"""GPU 卡池 P0b Task 1：ASR 网关只读队列快照与节点心跳观测测试（0.39.64）。

验证：
- ASR 网关 GET /api/queue 使用现有 _check_key（X-Api-Key: ASR_GATEWAY_KEY），
  只读返回 _sched.snapshot() + loading/loading_total，不触发任何调度/模型控制；
- _sched 缺失或 snapshot 异常返回可控 503，不崩溃、不修改调度器；
- BFF _asr_queue_snapshot 使用 ASR_GATEWAY_URL/ASR_GATEWAY_KEY 与禁重定向 opener，
  timeout 最多 2s、剩余 <=0 不请求，不可达/非 200/坏 JSON/非对象返回 None；
- 心跳观测把合法 ASR 快照映射为 domain="ASR" payload（active/waiting+loading、
  hot→loaded_models、lease_id=""、epoch=0、gpu_usage={}）；
- 不可达/结构异常/字段非法（bool/负/字符串/浮点/缺字段）跳过 ASR、不伪造 0；
- deadline 剩余预算限制 ASR 请求 timeout，超截止不请求；
- 观测只读被动，不调用 ASR load/unload/调度/路由/租约控制。

全部使用 fake HTTP/opener/clock/调度器，不启动真实线程或访问生产网络。
"""
import json
import urllib.error

import pytest
from fastapi import HTTPException
from starlette.requests import Request

import app as imagehub
import asr_multi.gateway as ag


# ── 通用 fake ────────────────────────────────────────────────────

class _FakeResp:
    def __init__(self, body=None, status=200):
        if isinstance(body, bytes):
            self._body = body
        else:
            self._body = json.dumps(
                {} if body is None else body).encode("utf-8")
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, n=-1):
        return self._body


class _FakeOpener:
    def __init__(self, response=None, exc=None):
        self.response = response
        self.exc = exc
        self.requests = []
        self.timeouts = []

    def open(self, req, timeout=None):
        self.requests.append(req)
        self.timeouts.append(timeout)
        if self.exc is not None:
            raise self.exc
        return self.response


def _req(headers=None):
    h = [(k.lower().encode(), str(v).encode())
         for k, v in (headers or {}).items()]
    return Request({"type": "http", "method": "GET",
                    "path": "/api/queue", "headers": h})


class _FakeSched:
    def __init__(self, snap=None, exc=None):
        self.snap = snap
        self.exc = exc
        self.calls = []

    def snapshot(self):
        self.calls.append("snapshot")
        if self.exc is not None:
            raise self.exc
        return self.snap

    def admit(self, *args, **kwargs):
        raise AssertionError("admit must not be called by queue observation")


# ── ASR 网关 GET /api/queue ─────────────────────────────────────

def test_gateway_queue_route_registered_and_requires_key(monkeypatch):
    routes = {getattr(r, "path", None): getattr(r, "methods", set())
              for r in ag.app.routes}
    assert "/api/queue" in routes
    assert "GET" in routes["/api/queue"]

    monkeypatch.setattr(ag, "ASR_GATEWAY_KEY", "secret-key")
    monkeypatch.setattr(ag, "_sched", _FakeSched({
        "current": "asr:qwen3-asr-1.7b",
        "hot": "asr:qwen3-asr-1.7b",
        "waiting": 0,
        "limit": 500,
        "debounce_ms": 0,
        "targets": {"asr:qwen3-asr-1.7b": {
            "active": 1, "waiting": 2, "concurrency": 2,
            "oldest_wait_s": 0.0}},
    }))

    with pytest.raises(HTTPException) as ei:
        ag.queue(_req())
    assert ei.value.status_code == 403
    with pytest.raises(HTTPException) as ei:
        ag.queue(_req({"X-Api-Key": "wrong"}))
    assert ei.value.status_code == 403

    out = ag.queue(_req({"X-Api-Key": "secret-key"}))
    assert out["hot"] == "asr:qwen3-asr-1.7b"
    assert out["targets"]["asr:qwen3-asr-1.7b"]["active"] == 1
    assert out["loading"] == {}
    assert out["loading_total"] == 0


def test_gateway_queue_is_read_only_and_parity_with_tts(monkeypatch):
    monkeypatch.setattr(ag, "ASR_GATEWAY_KEY", "secret-key")
    sched = _FakeSched({
        "current": None, "hot": None, "waiting": 3, "limit": 500,
        "debounce_ms": 0,
        "targets": {"asr:paraformer-zh": {
            "active": 0, "waiting": 3, "concurrency": 4,
            "oldest_wait_s": 1.2}},
    })
    monkeypatch.setattr(ag, "_sched", sched)
    for name in ("_ensure", "_unload_model", "_stop_workers",
                 "_reconcile_draining"):
        monkeypatch.setattr(
            ag, name,
            lambda *a, _n=name, **k: (_ for _ in ()).throw(
                AssertionError(_n + " must not be called")))

    out = ag.queue(_req({"X-Api-Key": "secret-key"}))
    assert sched.calls == ["snapshot"]
    for key in ("current", "hot", "waiting", "limit", "debounce_ms",
                "targets", "loading", "loading_total"):
        assert key in out


def test_gateway_queue_controlled_error_when_sched_missing_or_broken(
        monkeypatch):
    monkeypatch.setattr(ag, "ASR_GATEWAY_KEY", "")
    monkeypatch.setattr(ag, "_sched", None)
    with pytest.raises(HTTPException) as ei:
        ag.queue(_req())
    assert ei.value.status_code == 503

    bad = _FakeSched(exc=RuntimeError("boom"))
    monkeypatch.setattr(ag, "_sched", bad)
    with pytest.raises(HTTPException) as ei:
        ag.queue(_req())
    assert ei.value.status_code == 503
    assert bad.calls == ["snapshot"]

    wrong = _FakeSched(snap=["not", "dict"])
    monkeypatch.setattr(ag, "_sched", wrong)
    with pytest.raises(HTTPException) as ei:
        ag.queue(_req())
    assert ei.value.status_code == 503


# ── BFF _asr_queue_snapshot ────────────────────────────────────

def test_bff_snapshot_uses_url_key_opener_and_timeout_cap(monkeypatch):
    opener = _FakeOpener(_FakeResp({"targets": {}, "hot": None}))
    monkeypatch.setattr(imagehub, "ASR_GATEWAY_URL", "http://127.0.0.1:5999")
    monkeypatch.setattr(imagehub, "ASR_GATEWAY_KEY", "asr-key")
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", opener)

    out = imagehub._asr_queue_snapshot(1.5)
    assert out == {"targets": {}, "hot": None}
    assert len(opener.requests) == 1
    req = opener.requests[0]
    assert req.full_url == "http://127.0.0.1:5999/api/queue"
    assert req.get_header("X-api-key") == "asr-key"
    assert opener.timeouts == [1.5]

    opener.requests.clear()
    opener.timeouts.clear()
    imagehub._asr_queue_snapshot(10)
    assert opener.timeouts == [2.0]


def test_bff_snapshot_nonpositive_timeout_does_not_request(monkeypatch):
    opener = _FakeOpener(_FakeResp({"targets": {}}))
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", opener)
    monkeypatch.setattr(imagehub, "ASR_GATEWAY_URL", "http://127.0.0.1:5999")
    assert imagehub._asr_queue_snapshot(0) is None
    assert imagehub._asr_queue_snapshot(-1) is None
    assert opener.requests == []


@pytest.mark.parametrize("response,exc", [
    (None, urllib.error.URLError("refused")),
    (None, urllib.error.HTTPError(
        "http://127.0.0.1:5999/api/queue", 403, "forbidden", {}, None)),
    (None, urllib.error.HTTPError(
        "http://127.0.0.1:5999/api/queue", 500, "boom", {}, None)),
    (_FakeResp(b"not-json"), None),
    (_FakeResp(["list"]), None),
    (_FakeResp("text"), None),
])
def test_bff_snapshot_failures_return_none(monkeypatch, response, exc):
    opener = _FakeOpener(response=response, exc=exc)
    monkeypatch.setattr(imagehub, "ASR_GATEWAY_URL", "http://127.0.0.1:5999")
    monkeypatch.setattr(imagehub, "ASR_GATEWAY_KEY", "asr-key")
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", opener)
    assert imagehub._asr_queue_snapshot(1.0) is None


# ── 心跳观测转换 ────────────────────────────────────────────────

_IMG_VID_TARGETS = {
    "direct:qwen": {"active": 1, "waiting": 2},
    "direct:h3v": {"active": 0, "waiting": 1},
}
_OCR_HEALTH = {"ok": True, "domain": "OCR", "serving": 0, "waiting": 0}
_PADDLE_HEALTH = {
    "ok": True, "domain": "PADDLEOCR", "serving": 0, "waiting": 0,
    "controller": {"ok": True, "state": "idle"},
    "engines_state": "known", "engines": {},
}


def _fake_health(base_url, timeout):
    if base_url == imagehub.OCR_GATEWAY_URL:
        return dict(_OCR_HEALTH)
    if base_url == imagehub.PADDLEOCR_GATEWAY_URL:
        return dict(_PADDLE_HEALTH)
    return None


def _observe(monkeypatch, snap=None, snap_exc=None, deadline=None,
             clock=None, targets=_IMG_VID_TARGETS, warn=None):
    """运行一次观测；snap 为函数时作为 _asr_queue_snapshot 实现。"""
    calls = []

    if callable(snap):
        def fake_snapshot(timeout=2.0):
            calls.append(timeout)
            return snap(timeout)
    else:
        def fake_snapshot(timeout=2.0):
            calls.append(timeout)
            if snap_exc is not None:
                raise snap_exc
            return snap

    warn_mock = warn
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(imagehub, "_node_sched_targets", lambda: targets)
        mp.setattr(imagehub, "_asr_queue_snapshot", fake_snapshot)
        # 本文件聚焦 ASR；TTS 适配器由 test_tts_observation.py 覆盖
        mp.setattr(imagehub, "_node_obs_tts_payload", lambda **kw: None)
        # OCR/PADDLEOCR 由 test_ocr_paddle_observation.py 覆盖，此处用
        # 固定合法 health 保证同轮真实生产者不产生额外网络/告警
        mp.setattr(imagehub, "_gateway_health_snapshot", _fake_health)
        if warn_mock is not None:
            mp.setattr(imagehub, "_cluster_hb_warn", warn_mock)
        if deadline is None:
            return imagehub._node_domain_observation(), calls
        return imagehub._node_domain_observation(
            deadline=deadline, clock=clock or (lambda: 0.0)), calls


def _by_domain(obs):
    return {x["domain"]: x for x in obs}


def test_asr_valid_empty_queue_reports_real_zero(monkeypatch):
    warn = []
    obs, calls = _observe(monkeypatch, snap={
        "current": None, "hot": None, "waiting": 0, "limit": 500,
        "debounce_ms": 0, "targets": {},
        "loading": {}, "loading_total": 0,
    }, warn=warn.append)
    assert len(calls) == 1
    by = _by_domain(obs)
    assert [x["domain"] for x in obs] == [
        "IMG", "VID", "ASR", "OCR", "PADDLEOCR"]
    assert by["ASR"] == {
        "domain": "ASR",
        "lease_id": "",
        "epoch": 0,
        "active_jobs": 0,
        "queue_depth": 0,
        "loaded_models": [],
        "gpu_usage": {},
        "oldest_wait_s": 0.0,
        "models": [],
    }
    assert warn == []


def test_asr_counts_active_waiting_loading_and_hot(monkeypatch):
    obs, _ = _observe(monkeypatch, snap={
        "current": "asr:qwen3-asr-1.7b",
        "hot": "asr:qwen3-asr-1.7b",
        "waiting": 7, "limit": 500, "debounce_ms": 0,
        "targets": {
            "asr:qwen3-asr-1.7b": {
                "active": 2, "waiting": 3, "concurrency": 2,
                "oldest_wait_s": 0.5},
            "asr:paraformer-zh": {
                "active": 1, "waiting": 4, "concurrency": 4,
                "oldest_wait_s": 1.0},
            "asr:idle-old": {
                "active": 0, "waiting": 0, "concurrency": 1,
                "oldest_wait_s": 99.0},
        },
        "loading": {"qwen3-asr-1.7b": 2},
        "loading_total": 2,
    }, warn=lambda _m: None)
    asr = _by_domain(obs)["ASR"]
    assert asr["active_jobs"] == 3
    assert asr["queue_depth"] == 3 + 4 + 2
    assert asr["oldest_wait_s"] is None
    assert asr["loaded_models"] == ["qwen3-asr-1.7b"]
    assert asr["lease_id"] == ""
    assert asr["epoch"] == 0
    assert asr["gpu_usage"] == {}


def test_asr_oldest_wait_ignores_idle_stale_value():
    out = imagehub._node_obs_asr_payload({
        "targets": {
            "asr:a": {"active": 0, "waiting": 1, "oldest_wait_s": 0.5},
            "asr:b": {"active": 0, "waiting": 2, "oldest_wait_s": 1.0},
            "asr:idle": {"active": 0, "waiting": 0, "oldest_wait_s": 99.0},
        },
        "hot": None, "loading_total": 0,
    })
    assert out["oldest_wait_s"] == 1.0


def test_asr_hot_none_or_missing_gives_empty_loaded(monkeypatch):
    for snap in (
        {"targets": {}, "hot": None, "loading_total": 0},
        {"targets": {}, "loading_total": 0},
    ):
        with pytest.MonkeyPatch.context() as mp:
            obs, _ = _observe(mp, snap=snap, warn=lambda _m: None)
            asr = _by_domain(obs)["ASR"]
            assert asr["loaded_models"] == []
            assert asr["active_jobs"] == 0
            assert asr["queue_depth"] == 0


@pytest.mark.parametrize("snap", [
    ["not", "dict"],
    {"hot": None},
    {"targets": ["list"], "hot": None, "loading_total": 0},
    {"targets": {"asr:m": ["not", "dict"]}, "hot": None,
     "loading_total": 0},
    {"targets": {"asr:m": {"active": True, "waiting": 0}},
     "hot": None, "loading_total": 0},
    {"targets": {"asr:m": {"active": -1, "waiting": 0}},
     "hot": None, "loading_total": 0},
    {"targets": {"asr:m": {"active": "1", "waiting": 0}},
     "hot": None, "loading_total": 0},
    {"targets": {"asr:m": {"active": 1.0, "waiting": 0}},
     "hot": None, "loading_total": 0},
    {"targets": {"asr:m": {"waiting": 0}}, "hot": None,
     "loading_total": 0},
    {"targets": {"asr:m": {"active": 0, "waiting": True}},
     "hot": None, "loading_total": 0},
    {"targets": {"asr:m": {"active": 0, "waiting": -2}},
     "hot": None, "loading_total": 0},
    {"targets": {"asr:m": {"active": 0, "waiting": "2"}},
     "hot": None, "loading_total": 0},
    {"targets": {"asr:m": {"active": 0, "waiting": 2.0}},
     "hot": None, "loading_total": 0},
    {"targets": {"asr:m": {"active": 0}}, "hot": None,
     "loading_total": 0},
    {"targets": {}, "hot": 123, "loading_total": 0},
    {"targets": {}, "hot": "qwen3-asr-1.7b", "loading_total": 0},
    {"targets": {}, "hot": "asr:", "loading_total": 0},
    {"targets": {}, "hot": None, "loading_total": True},
    {"targets": {}, "hot": None, "loading_total": -1},
    {"targets": {}, "hot": None, "loading_total": "1"},
    {"targets": {}, "hot": None, "loading_total": 1.0},
    {"targets": {}, "hot": None, "loading_total": None},
    {"targets": {}, "hot": None},
    {"targets": {}, "hot": None, "loading": None, "loading_total": 0},
    {"targets": {}, "hot": None, "loading": ["bad"],
     "loading_total": 0},
])
def test_asr_invalid_snapshot_skips_without_fake_zero(monkeypatch, snap):
    warns = []
    obs, _ = _observe(monkeypatch, snap=snap, warn=warns.append)
    domains = [x["domain"] for x in obs]
    assert "ASR" not in domains
    assert domains == ["IMG", "VID", "OCR", "PADDLEOCR"]
    assert len(warns) == 1


def test_asr_unreachable_or_exception_skips_without_fake_zero(monkeypatch):
    for kwargs in ({"snap": None},
                   {"snap_exc": RuntimeError("boom")},
                   {"snap": {}}):
        warns = []
        obs, _ = _observe(monkeypatch, warn=warns.append, **kwargs)
        assert [x["domain"] for x in obs] == [
            "IMG", "VID", "OCR", "PADDLEOCR"]
        assert len(warns) == 1


def test_asr_skip_does_not_affect_img_vid_and_vice_versa(monkeypatch):
    # IMG 目标非法只跳过 IMG；VID 与 ASR 仍上报
    warns = []
    targets = {
        "direct:qwen": {"active": True, "waiting": 1},
        "direct:h3v": {"active": 1, "waiting": 2},
    }
    obs, _ = _observe(monkeypatch, snap={
        "targets": {}, "hot": None, "loading_total": 0,
    }, targets=targets, warn=warns.append)
    assert [x["domain"] for x in obs] == [
        "VID", "ASR", "OCR", "PADDLEOCR"]
    assert _by_domain(obs)["ASR"]["active_jobs"] == 0

    # 调度快照异常只跳过 IMG/VID，ASR 仍上报
    warn2 = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(imagehub, "_node_sched_targets",
                   lambda: (_ for _ in ()).throw(RuntimeError("sched")))
        mp.setattr(imagehub, "_asr_queue_snapshot",
                   lambda timeout=2.0: {
                       "targets": {"asr:m": {"active": 1, "waiting": 2}},
                       "hot": "asr:m", "loading_total": 0})
        mp.setattr(imagehub, "_node_obs_tts_payload", lambda **kw: None)
        mp.setattr(imagehub, "_gateway_health_snapshot", _fake_health)
        mp.setattr(imagehub, "_cluster_hb_warn", warn2.append)
        obs2 = imagehub._node_domain_observation()
    assert [x["domain"] for x in obs2] == ["ASR", "OCR", "PADDLEOCR"]
    assert _by_domain(obs2)["ASR"]["active_jobs"] == 1
    assert _by_domain(obs2)["ASR"]["queue_depth"] == 2
    assert len(warn2) == 1


def test_asr_deadline_bounds_snapshot_timeout(monkeypatch):
    snap = {"targets": {}, "hot": None, "loading_total": 0}

    obs, calls = _observe(monkeypatch, snap=snap, deadline=5.5,
                          clock=lambda: 0.0, warn=lambda _m: None)
    assert calls == [2.0]
    assert "ASR" in _by_domain(obs)

    obs, calls = _observe(monkeypatch, snap=snap, deadline=1.5,
                          clock=lambda: 0.0, warn=lambda _m: None)
    assert calls == [1.5]
    assert "ASR" in _by_domain(obs)

    obs, calls = _observe(monkeypatch, snap=snap, deadline=1.0,
                          clock=lambda: 1.0, warn=lambda _m: None)
    assert calls == []
    assert [x["domain"] for x in obs] == ["IMG", "VID"]

    obs, calls = _observe(monkeypatch, snap=snap, deadline=1.0,
                          clock=lambda: 2.0, warn=lambda _m: None)
    assert calls == []
    assert "ASR" not in _by_domain(obs)
    assert "OCR" not in _by_domain(obs)
    assert "PADDLEOCR" not in _by_domain(obs)


def test_asr_observation_warning_is_rate_limited(monkeypatch):
    old_ts = imagehub._CLUSTER_HB_LOG.get("ts", 0.0)
    imagehub._CLUSTER_HB_LOG["ts"] = 0.0
    logged = []
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(imagehub, "_node_sched_targets",
                       lambda: _IMG_VID_TARGETS)
            mp.setattr(imagehub, "_asr_queue_snapshot",
                       lambda timeout=2.0: None)
            mp.setattr(imagehub, "_node_obs_tts_payload", lambda **kw: None)
            mp.setattr(imagehub, "_gateway_health_snapshot", _fake_health)
            mp.setattr(imagehub.logger, "warning",
                       lambda msg, *a, **k: logged.append(str(msg)))
            imagehub._node_domain_observation()
            imagehub._node_domain_observation()
        assert len(logged) == 1
        assert "ASR" in logged[0]
    finally:
        imagehub._CLUSTER_HB_LOG["ts"] = old_ts


def test_asr_observation_is_passive_no_control_calls(monkeypatch):
    snap = {"targets": {"asr:m": {"active": 2, "waiting": 1}},
            "hot": "asr:m", "loading_total": 0}
    control_names = (
        "_asr_gateway_unload", "_asr_release_for_image",
        "_asr_resource_session", "_asr_active_inc", "_asr_active_dec",
        "_tts_lease_acquire", "_tts_lease_put", "_forward_target",
    )
    for name in control_names:
        monkeypatch.setattr(
            imagehub, name,
            lambda *a, _n=name, **k: (_ for _ in ()).throw(
                AssertionError(_n + " must not be called")))
    obs, calls = _observe(monkeypatch, snap=snap, warn=lambda _m: None)
    assert calls == [2.0]
    assert _by_domain(obs)["ASR"]["active_jobs"] == 2
    assert _by_domain(obs)["ASR"]["queue_depth"] == 1
