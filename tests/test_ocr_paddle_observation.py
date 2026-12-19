"""GPU 卡池 P0b 第二阶段 Task 2：OCR/PADDLEOCR 只读观测测试（0.39.67）。

覆盖：
- BFF `_gateway_health_snapshot` 使用禁重定向 opener GET <base>/health，
  timeout<=0 不请求、上限 2s，不可达/非 200/坏 JSON/非对象返回 None；
- OCR payload：ok True、serving/waiting 严格非负 int（拒绝 bool/负/字符串/
  浮点/缺字段），空闲真实 0、serving/waiting 映射 active/queue、
  loaded_models=[]（网关 health 无可靠模型名）；
- PADDLEOCR payload：ok、controller.ok、engines_state=="known"、engines
  dict、serving/waiting 严格校验，engines ready 名排序为 loaded_models；
  controller 不可达/unknown/字段缺失/非法跳过，不伪造 0；
- `_node_domain_observation` 新增 OCR/PADDLEOCR 两域，单域隔离，deadline
  剩余预算限制 timeout、已过不请求，全程只读被动不调用控制函数；
- 真实默认生产者集成断言（fake HTTP/状态）含 TTS+ASR+OCR+PADDLEOCR；
- ocr_gateway cluster 模式 `_serve_cluster` 的 waiting/serving 计数配对，
  不改变租约/ensure/forward 顺序与异常路径。
"""
import copy
import json
import threading
import time
import urllib.error

import pytest

import app as imagehub
import ocr_gateway as gw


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


class _RoutedOpener:
    """按请求 URL 返回 fake 响应；未配置的 URL 视为不可达。"""

    def __init__(self, bodies):
        self.bodies = dict(bodies)
        self.requests = []
        self.timeouts = []

    def open(self, req, timeout=None):
        self.requests.append(req)
        self.timeouts.append(timeout)
        v = self.bodies.get(req.full_url)
        if v is None:
            raise urllib.error.URLError("no fake route")
        if isinstance(v, Exception):
            raise v
        if isinstance(v, _FakeResp):
            return v
        body, status = v if isinstance(v, tuple) else (v, 200)
        return _FakeResp(body, status=status)


OCR_HEALTH = {"ok": True, "domain": "OCR", "serving": 3, "waiting": 2}
PADDLE_HEALTH = {
    "ok": True, "domain": "PADDLEOCR", "serving": 1, "waiting": 4,
    "controller": {"ok": True, "state": "idle"},
    "engines_state": "known",
    "engines": {"vl": {"ready": True, "state": "ready"},
                "v6": {"ready": False, "state": "stopped"}},
}


# ── _gateway_health_snapshot ────────────────────────────────────

def test_health_snapshot_get_health_timeout_cap_and_url(monkeypatch):
    opener = _FakeOpener(_FakeResp({"ok": True, "serving": 0}))
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", opener)
    out = imagehub._gateway_health_snapshot(
        "http://127.0.0.1:5555/", 1.25)
    assert out == {"ok": True, "serving": 0}
    assert len(opener.requests) == 1
    req = opener.requests[0]
    assert req.full_url == "http://127.0.0.1:5555/health"
    assert req.get_method() == "GET"
    assert opener.timeouts == [1.25]

    opener.timeouts.clear()
    opener.requests.clear()
    assert imagehub._gateway_health_snapshot(
        "http://127.0.0.1:5562", 10) == {"ok": True, "serving": 0}
    assert opener.requests[0].full_url == "http://127.0.0.1:5562/health"
    assert opener.timeouts == [2.0]


def test_health_snapshot_nonpositive_or_bad_timeout_no_request(monkeypatch):
    opener = _FakeOpener(_FakeResp({"ok": True}))
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", opener)
    assert imagehub._gateway_health_snapshot(
        "http://127.0.0.1:5555", 0) is None
    assert imagehub._gateway_health_snapshot(
        "http://127.0.0.1:5555", -1) is None
    assert imagehub._gateway_health_snapshot(
        "http://127.0.0.1:5555", "bad") is None
    assert opener.requests == []


@pytest.mark.parametrize("response,exc", [
    (None, urllib.error.URLError("refused")),
    (None, TimeoutError("timeout")),
    (None, urllib.error.HTTPError(
        "http://127.0.0.1:5555/health", 500, "boom", {}, None)),
    (_FakeResp({"ok": True}, status=500), None),
    (_FakeResp({"ok": True}, status=302), None),
    (_FakeResp(b"not-json"), None),
    (_FakeResp(["list"]), None),
    (_FakeResp("text"), None),
])
def test_health_snapshot_failures_return_none(monkeypatch, response, exc):
    opener = _FakeOpener(response=response, exc=exc)
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", opener)
    assert imagehub._gateway_health_snapshot(
        "http://127.0.0.1:5555", 1.0) is None


# ── OCR payload ─────────────────────────────────────────────────

def test_ocr_payload_idle_real_zero_and_active():
    idle = imagehub._node_obs_ocr_payload(
        {"ok": True, "domain": "OCR", "serving": 0, "waiting": 0,
         "lease": False, "stats": {"loads": 3},
         "request_id": "secret"})
    assert idle == {
        "domain": "OCR", "lease_id": "", "epoch": 0,
        "active_jobs": 0, "queue_depth": 0,
        "loaded_models": [], "gpu_usage": {}, "oldest_wait_s": 0.0,
    }
    assert "secret" not in json.dumps(idle)

    active = imagehub._node_obs_ocr_payload(
        {"ok": True, "domain": "OCR", "serving": 2, "waiting": 5,
         "oldest_wait_s": 2.5})
    assert active["active_jobs"] == 2
    assert active["queue_depth"] == 5
    assert active["oldest_wait_s"] == 2.5
    # domain 缺省可接受（兼容精简 fake），存在时必须匹配
    assert imagehub._node_obs_ocr_payload(
        {"ok": True, "serving": 1, "waiting": 1})["active_jobs"] == 1
    assert imagehub._node_obs_ocr_payload(
        {"ok": True, "serving": 0, "waiting": 1})["oldest_wait_s"] is None


@pytest.mark.parametrize("health", [
    None, [], "x", 1,
    {"serving": 0, "waiting": 0},
    {"ok": False, "serving": 0, "waiting": 0},
    {"ok": 1, "serving": 0, "waiting": 0},
    {"ok": "true", "serving": 0, "waiting": 0},
    {"ok": True, "domain": "PADDLEOCR", "serving": 0, "waiting": 0},
    {"ok": True, "domain": 123, "serving": 0, "waiting": 0},
    {"ok": True, "domain": "OCR", "waiting": 0},
    {"ok": True, "domain": "OCR", "serving": 0},
    {"ok": True, "domain": "OCR", "serving": True, "waiting": 0},
    {"ok": True, "domain": "OCR", "serving": 0, "waiting": True},
    {"ok": True, "domain": "OCR", "serving": -1, "waiting": 0},
    {"ok": True, "domain": "OCR", "serving": 0, "waiting": -2},
    {"ok": True, "domain": "OCR", "serving": "0", "waiting": 0},
    {"ok": True, "domain": "OCR", "serving": 0, "waiting": "1"},
    {"ok": True, "domain": "OCR", "serving": 0.0, "waiting": 0},
    {"ok": True, "domain": "OCR", "serving": 0, "waiting": 1.0},
    {"ok": True, "domain": "OCR", "serving": 0, "waiting": 0,
     "oldest_wait_s": 10**400},
])
def test_ocr_payload_invalid_raises(health):
    with pytest.raises(ValueError):
        imagehub._node_obs_ocr_payload(health)


# ── PADDLEOCR payload ───────────────────────────────────────────

def test_paddle_payload_idle_empty_engines_and_ready_models():
    idle = imagehub._node_obs_paddle_payload({
        "ok": True, "domain": "PADDLEOCR", "serving": 0, "waiting": 0,
        "controller": {"ok": True, "state": "idle"},
        "engines_state": "known", "engines": {},
    })
    assert idle == {
        "domain": "PADDLEOCR", "lease_id": "", "epoch": 0,
        "active_jobs": 0, "queue_depth": 0,
        "loaded_models": [], "gpu_usage": {}, "oldest_wait_s": 0.0,
    }

    out = imagehub._node_obs_paddle_payload({
        "ok": True, "domain": "PADDLEOCR", "serving": 2, "waiting": 3,
        "oldest_wait_s": 1.75,
        "controller": {"ok": True, "state": "idle", "request_id": "secret"},
        "engines_state": "known",
        "engines": {
            "vl": {"ready": True, "state": "ready"},
            "v6": {"ready": False, "state": "stopped"},
            "tbl": {"ready": True},
        },
    })
    assert out["active_jobs"] == 2
    assert out["queue_depth"] == 3
    assert out["oldest_wait_s"] == 1.75
    assert out["loaded_models"] == ["tbl", "vl"]
    assert out["lease_id"] == "" and out["epoch"] == 0
    assert out["gpu_usage"] == {}
    assert "secret" not in json.dumps(out)


@pytest.mark.parametrize("health", [
    None, [], "x", 1,
    {"ok": False, "serving": 0, "waiting": 0,
     "controller": {"ok": True}, "engines_state": "known", "engines": {}},
    {"ok": 1, "serving": 0, "waiting": 0,
     "controller": {"ok": True}, "engines_state": "known", "engines": {}},
    {"ok": True, "serving": 0, "waiting": 0, "engines_state": "known",
     "engines": {}},
    {"ok": True, "serving": 0, "waiting": 0, "controller": None,
     "engines_state": "known", "engines": {}},
    {"ok": True, "serving": 0, "waiting": 0, "controller": {"ok": False},
     "engines_state": "known", "engines": {}},
    {"ok": True, "serving": 0, "waiting": 0, "controller": {"ok": 1},
     "engines_state": "known", "engines": {}},
    {"ok": True, "serving": 0, "waiting": 0, "controller": {"ok": True},
     "engines_state": "unknown", "engines": {}},
    {"ok": True, "serving": 0, "waiting": 0, "controller": {"ok": True},
     "engines": {}},
    {"ok": True, "serving": 0, "waiting": 0, "controller": {"ok": True},
     "engines_state": "unknown"},
    {"ok": True, "serving": 0, "waiting": 0, "controller": {"ok": True},
     "engines_state": "known", "engines": []},
    {"ok": True, "serving": 0, "waiting": 0, "controller": {"ok": True},
     "engines_state": "known", "engines": None},
    {"ok": True, "serving": 0, "waiting": 0, "controller": {"ok": True},
     "engines_state": "known", "engines": {"vl": None}},
    {"ok": True, "serving": 0, "waiting": 0, "controller": {"ok": True},
     "engines_state": "known", "engines": {"vl": []}},
    {"ok": True, "serving": 0, "waiting": 0, "controller": {"ok": True},
     "engines_state": "known", "engines": {"vl": {}}},
    {"ok": True, "serving": 0, "waiting": 0, "controller": {"ok": True},
     "engines_state": "known", "engines": {"vl": {"ready": 1}}},
    {"ok": True, "serving": 0, "waiting": 0, "controller": {"ok": True},
     "engines_state": "known", "engines": {"vl": {"ready": "true"}}},
    {"ok": True, "domain": "OCR", "serving": 0, "waiting": 0,
     "controller": {"ok": True}, "engines_state": "known", "engines": {}},
    {"ok": True, "serving": True, "waiting": 0,
     "controller": {"ok": True}, "engines_state": "known", "engines": {}},
    {"ok": True, "serving": 0, "waiting": -1,
     "controller": {"ok": True}, "engines_state": "known", "engines": {}},
    {"ok": True, "serving": 0, "waiting": "1",
     "controller": {"ok": True}, "engines_state": "known", "engines": {}},
    {"ok": True, "serving": 0.0, "waiting": 0,
     "controller": {"ok": True}, "engines_state": "known", "engines": {}},
    {"ok": True, "controller": {"ok": True}, "engines_state": "known",
     "engines": {}},
    {"ok": True, "serving": 0, "controller": {"ok": True},
     "engines_state": "known", "engines": {}},
])
def test_paddle_payload_invalid_raises(health):
    with pytest.raises(ValueError):
        imagehub._node_obs_paddle_payload(health)


# ── _node_domain_observation 集成/隔离/deadline/被动 ─────────────

class _FakeSched:
    def __init__(self, snap=None):
        self.snap = snap

    def snapshot(self):
        return copy.deepcopy(self.snap)


_TTS_PAYLOAD = {
    "domain": "TTS", "lease_id": "", "epoch": 0,
    "active_jobs": 1, "queue_depth": 2,
    "loaded_models": ["qwen3-tts"], "gpu_usage": {},
}


def _patch_other_domains(mp, warns=None):
    mp.setattr(imagehub, "_node_obs_enabled_img_vid_domains",
               lambda: {"IMG", "VID"})
    mp.setattr(imagehub, "_node_sched_targets",
               lambda: {
                   "direct:qwen": {"active": 1, "waiting": 2},
                   "direct:h3v": {"active": 0, "waiting": 1}})
    mp.setattr(imagehub, "_node_obs_loaded_models", lambda *a, **k: [])
    mp.setattr(imagehub, "_asr_queue_snapshot",
               lambda timeout=2.0: {"targets": {}, "hot": None,
                                    "loading_total": 0})
    mp.setattr(imagehub, "_node_obs_tts_payload",
               lambda **kw: copy.deepcopy(_TTS_PAYLOAD))
    if warns is not None:
        mp.setattr(imagehub, "_cluster_hb_warn", warns.append)


def _patch_health(mp, mapping):
    calls = []

    def fake_health(base_url, timeout):
        calls.append((base_url, timeout))
        v = mapping.get(base_url)
        if isinstance(v, Exception):
            raise v
        return None if v is None else copy.deepcopy(v)

    mp.setattr(imagehub, "_gateway_health_snapshot", fake_health)
    return calls


def test_domain_observation_includes_ocr_paddle_and_preserves_others():
    warns = []
    with pytest.MonkeyPatch.context() as mp:
        _patch_other_domains(mp, warns)
        calls = _patch_health(mp, {
            imagehub.OCR_GATEWAY_URL: OCR_HEALTH,
            imagehub.PADDLEOCR_GATEWAY_URL: PADDLE_HEALTH})
        obs = imagehub._node_domain_observation()
    assert [x["domain"] for x in obs] == [
        "IMG", "VID", "ASR", "TTS", "OCR", "PADDLEOCR"]
    by = {x["domain"]: x for x in obs}
    assert by["OCR"] == {
        "domain": "OCR", "lease_id": "", "epoch": 0,
        "active_jobs": 3, "queue_depth": 2,
        "loaded_models": [], "gpu_usage": {}, "oldest_wait_s": None,
    }
    assert by["PADDLEOCR"] == {
        "domain": "PADDLEOCR", "lease_id": "", "epoch": 0,
        "active_jobs": 1, "queue_depth": 4,
        "loaded_models": ["vl"], "gpu_usage": {}, "oldest_wait_s": None,
    }
    assert by["IMG"]["active_jobs"] == 1
    assert by["ASR"]["active_jobs"] == 0
    assert by["TTS"]["active_jobs"] == 1
    assert calls == [
        (imagehub.OCR_GATEWAY_URL, 2.0),
        (imagehub.PADDLEOCR_GATEWAY_URL, 2.0),
    ]
    assert warns == []


def test_domain_observation_single_domain_skip_isolated():
    # OCR 字段非法只跳过 OCR，PADDLEOCR/其余域仍上报
    warns = []
    with pytest.MonkeyPatch.context() as mp:
        _patch_other_domains(mp, warns)
        _patch_health(mp, {
            imagehub.OCR_GATEWAY_URL: {
                "ok": True, "domain": "OCR", "serving": True, "waiting": 0},
            imagehub.PADDLEOCR_GATEWAY_URL: PADDLE_HEALTH})
        obs = imagehub._node_domain_observation()
    assert [x["domain"] for x in obs] == [
        "IMG", "VID", "ASR", "TTS", "PADDLEOCR"]
    assert len(warns) == 1 and "OCR" in warns[0]

    # PADDLEOCR controller 不可达/unknown 只跳过 PADDLEOCR，OCR 仍上报
    warns = []
    with pytest.MonkeyPatch.context() as mp:
        _patch_other_domains(mp, warns)
        _patch_health(mp, {
            imagehub.OCR_GATEWAY_URL: OCR_HEALTH,
            imagehub.PADDLEOCR_GATEWAY_URL: {
                "ok": True, "domain": "PADDLEOCR", "serving": 0, "waiting": 0,
                "controller": {"ok": False, "error": "controller_unreachable"},
                "engines_state": "unknown", "engines": {}}})
        obs = imagehub._node_domain_observation()
    assert [x["domain"] for x in obs] == [
        "IMG", "VID", "ASR", "TTS", "OCR"]
    assert len(warns) == 1 and "PADDLEOCR" in warns[0]

    # 健康读取抛异常只跳过对应域
    warns = []
    with pytest.MonkeyPatch.context() as mp:
        _patch_other_domains(mp, warns)
        _patch_health(mp, {
            imagehub.OCR_GATEWAY_URL: RuntimeError("boom"),
            imagehub.PADDLEOCR_GATEWAY_URL: PADDLE_HEALTH})
        obs = imagehub._node_domain_observation()
    assert [x["domain"] for x in obs] == [
        "IMG", "VID", "ASR", "TTS", "PADDLEOCR"]
    assert len(warns) == 1 and "OCR" in warns[0]


def test_domain_observation_ocr_paddle_unavailable_not_fake_zero():
    warns = []
    with pytest.MonkeyPatch.context() as mp:
        _patch_other_domains(mp, warns)
        _patch_health(mp, {})
        obs = imagehub._node_domain_observation()
    assert [x["domain"] for x in obs] == ["IMG", "VID", "ASR", "TTS"]
    assert {x["domain"] for x in obs}.isdisjoint({"OCR", "PADDLEOCR"})
    assert len(warns) == 2
    assert any("OCR" in w for w in warns)
    assert any("PADDLEOCR" in w for w in warns)


def test_domain_observation_deadline_bounds_health_requests():
    warns = []
    with pytest.MonkeyPatch.context() as mp:
        _patch_other_domains(mp, warns)
        calls = _patch_health(mp, {
            imagehub.OCR_GATEWAY_URL: OCR_HEALTH,
            imagehub.PADDLEOCR_GATEWAY_URL: PADDLE_HEALTH})
        obs = imagehub._node_domain_observation(
            deadline=1.5, clock=lambda: 0.0)
        assert calls == [
            (imagehub.OCR_GATEWAY_URL, 1.5),
            (imagehub.PADDLEOCR_GATEWAY_URL, 1.5),
        ]
        assert {"OCR", "PADDLEOCR"} <= {x["domain"] for x in obs}
        calls.clear()
        warns_before = len(warns)
        obs = imagehub._node_domain_observation(
            deadline=1.0, clock=lambda: 2.0)
        assert calls == []
        assert {x["domain"] for x in obs}.isdisjoint({"OCR", "PADDLEOCR"})
        assert any("OCR" in w for w in warns[warns_before:])
        assert any("PADDLEOCR" in w for w in warns[warns_before:])


def test_domain_observation_real_default_producer_tts_ocr_paddle(monkeypatch):
    """不 mock snapshot/payload 转换：真实默认生产者 + fake opener/状态。"""
    old_sched = imagehub._sched
    old_tts = copy.deepcopy(imagehub._tts)
    with imagehub._cond:
        old_state = copy.deepcopy(imagehub._state)
    old_comfy = copy.deepcopy(imagehub._comfy_state)
    with imagehub._TTS_LEASE_CV:
        old_lease = copy.deepcopy(imagehub._TTS_LEASE)
    with imagehub._tts_synth_jobs_lock:
        old_jobs = copy.deepcopy(imagehub._tts_synth_jobs)
    try:
        imagehub._sched = _FakeSched({"targets": {
            "direct:qwen": {"active": 1, "waiting": 2},
            "direct:h3v": {"active": 0, "waiting": 1}}})
        with imagehub._cond:
            imagehub._tts.update({
                "state": "ready", "active": 0, "pending": 0, "error": None})
            imagehub._state["loaded"] = None
            imagehub._state["comfy_loaded"] = None
        imagehub._comfy_state.clear()
        imagehub._comfy_state.update({"model": None, "confirmed_model": None})
        with imagehub._TTS_LEASE_CV:
            imagehub._TTS_LEASE.update({
                "id": "", "epoch": 0, "expires": 0.0, "users": 0,
                "acquiring": False, "releasing": False, "release_token": ""})
        with imagehub._tts_synth_jobs_lock:
            imagehub._tts_synth_jobs.clear()
        monkeypatch.setattr(imagehub, "_node_obs_enabled_img_vid_domains",
                            lambda: {"IMG", "VID"})
        monkeypatch.setattr(imagehub, "_svc_alive_cached",
                            lambda *a, **k: False)
        monkeypatch.setattr(imagehub, "_comfy_running",
                            lambda *a, **k: False)
        monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                            lambda timeout=2.0: {
                                "targets": {"asr:m": {
                                    "active": 1, "waiting": 2}},
                                "hot": "asr:m", "loading_total": 0})
        monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                            lambda timeout=2: {
                                "targets": {"moss": {
                                    "active": 1, "waiting": 1}},
                                "hot": "moss", "loading_total": 0})
        opener = _RoutedOpener({
            imagehub.OCR_GATEWAY_URL + "/health": {
                "ok": True, "domain": "OCR", "serving": 4, "waiting": 1},
            imagehub.PADDLEOCR_GATEWAY_URL + "/health": {
                "ok": True, "domain": "PADDLEOCR", "serving": 2,
                "waiting": 3,
                "controller": {"ok": True, "state": "idle"},
                "engines_state": "known",
                "engines": {"v6": {"ready": True},
                            "vl": {"ready": False}}},
        })
        monkeypatch.setattr(imagehub, "_AGENT_OPENER", opener)
        warns = []
        monkeypatch.setattr(imagehub, "_cluster_hb_warn", warns.append)
        obs = imagehub._node_domain_observation()
        assert [x["domain"] for x in obs] == [
            "IMG", "VID", "ASR", "TTS", "OCR", "PADDLEOCR"]
        by = {x["domain"]: x for x in obs}
        assert by["ASR"]["active_jobs"] == 1
        assert by["ASR"]["loaded_models"] == ["m"]
        assert by["TTS"]["active_jobs"] == 1
        assert by["TTS"]["loaded_models"] == ["moss", "qwen3-tts"]
        assert by["OCR"]["active_jobs"] == 4
        assert by["OCR"]["queue_depth"] == 1
        assert by["OCR"]["loaded_models"] == []
        assert by["PADDLEOCR"]["active_jobs"] == 2
        assert by["PADDLEOCR"]["queue_depth"] == 3
        assert by["PADDLEOCR"]["loaded_models"] == ["v6"]
        assert len(opener.requests) == 2
        assert all(r.get_method() == "GET" for r in opener.requests)
        assert {r.full_url for r in opener.requests} == {
            imagehub.OCR_GATEWAY_URL + "/health",
            imagehub.PADDLEOCR_GATEWAY_URL + "/health",
        }
        assert warns == []
    finally:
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


def test_domain_observation_passive_only_health_get(monkeypatch):
    forbidden = (
        "_forward_target", "acquire_model", "release_model", "stop_service",
        "ensure_comfy", "_comfy_prepare", "comfy_free", "comfy_post",
        "_cluster_acquire", "_cluster_release_locked", "_cluster_write_lease",
        "_tts_start", "_tts_stop", "_tts_begin_request", "_tts_end_request",
        "_tts_lease_acquire", "_tts_lease_put", "_asr_gateway_unload",
        "_asr_release_for_image", "_asr_resource_session", "_asr_active_inc",
        "_asr_active_dec", "_save_settings",
    )
    for name in forbidden:
        monkeypatch.setattr(
            imagehub, name,
            lambda *a, _n=name, **k: (_ for _ in ()).throw(
                AssertionError(_n + " must not be called")))
    warns = []
    _patch_other_domains(monkeypatch, warns)
    opener = _RoutedOpener({
        imagehub.OCR_GATEWAY_URL + "/health": OCR_HEALTH,
        imagehub.PADDLEOCR_GATEWAY_URL + "/health": PADDLE_HEALTH,
    })
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", opener)
    obs = imagehub._node_domain_observation()
    assert [x["domain"] for x in obs] == [
        "IMG", "VID", "ASR", "TTS", "OCR", "PADDLEOCR"]
    assert len(opener.requests) == 2
    assert all(r.get_method() == "GET" for r in opener.requests)
    assert all(r.full_url.endswith("/health") for r in opener.requests)
    assert warns == []


# ── ocr_gateway cluster 模式 waiting/serving 计数 ────────────────

def _cluster_handler(calls):
    h = object.__new__(gw.Handler)

    def fake_fail(code, err):
        calls.append(("fail", code, err, gw._waiting, gw._serving))

    def fake_forward(upstream=None):
        calls.append(("forward", gateway_snapshot(), gw._waiting))

    def gateway_snapshot():
        with gw._lease_lock:
            return (gw._serving, gw._waiting)

    h._fail = fake_fail
    h._forward = fake_forward
    return h


def _reset_gw(monkeypatch):
    monkeypatch.setattr(gw, "MODE", "cluster")
    monkeypatch.setattr(gw, "_serving", 0)
    monkeypatch.setattr(gw, "_serving_since", 0.0)
    monkeypatch.setattr(gw, "_waiting", 0)
    monkeypatch.setattr(gw, "_lease", {"id": "lease-1", "epoch": 1,
                                       "expires": time.time() + 100})
    monkeypatch.setattr(gw, "_lease_state", {"unloading": False})


def test_cluster_serve_counts_waiting_then_serving_and_pairs(monkeypatch):
    _reset_gw(monkeypatch)
    calls = []

    def fake_acquire():
        calls.append(("acquire", gw._waiting, gw._serving))
        return True

    def fake_wait():
        calls.append(("wait_unload", gw._waiting, gw._serving))
        return True

    def fake_ensure():
        calls.append(("ensure", gw._waiting, gw._serving))
        return True, {}

    monkeypatch.setattr(gw, "_lease_acquire", fake_acquire)
    monkeypatch.setattr(gw, "_wait_not_unloading", fake_wait)
    monkeypatch.setattr(gw, "_ensure_loaded", fake_ensure)
    h = _cluster_handler(calls)
    h._serve_cluster(None)
    assert calls == [
        ("acquire", 1, 0),
        ("wait_unload", 1, 0),
        ("acquire", 1, 0),
        ("ensure", 0, 1),
        ("forward", (1, 0), 0),
    ]
    assert gw._waiting == 0 and gw._serving == 0
    assert gw._serving_since == 0.0


@pytest.mark.parametrize("scenario,fail", [
    ("lease_denied", (504, "queue_timeout")),
    ("unload_busy", (503, "busy")),
])
def test_cluster_serve_failure_paths_release_waiting(monkeypatch, scenario,
                                                     fail):
    _reset_gw(monkeypatch)
    calls = []
    monkeypatch.setattr(gw, "_lease_acquire",
                        lambda: scenario != "lease_denied")
    monkeypatch.setattr(gw, "_wait_not_unloading",
                        lambda: scenario != "unload_busy")
    monkeypatch.setattr(gw, "_ensure_loaded", lambda: (True, {}))
    h = _cluster_handler(calls)
    h._serve_cluster(None)
    assert calls == [("fail", fail[0], fail[1], 1, 0)]
    assert gw._waiting == 0 and gw._serving == 0


def test_cluster_serve_lease_lost_and_exception_pair_counters(monkeypatch):
    _reset_gw(monkeypatch)
    calls = []
    monkeypatch.setattr(gw, "_lease_acquire", lambda: True)
    monkeypatch.setattr(gw, "_wait_not_unloading", lambda: True)
    monkeypatch.setattr(gw, "_lease", {"id": "", "epoch": 0, "expires": 0.0})
    h = _cluster_handler(calls)
    h._serve_cluster(None)
    assert calls == [("fail", 503, "lease_lost", 1, 0)]
    assert gw._waiting == 0 and gw._serving == 0

    _reset_gw(monkeypatch)
    calls = []
    monkeypatch.setattr(gw, "_lease_acquire", lambda: True)
    monkeypatch.setattr(gw, "_wait_not_unloading", lambda: True)

    def boom():
        assert (gw._waiting, gw._serving) == (0, 1)
        raise RuntimeError("load boom")

    monkeypatch.setattr(gw, "_ensure_loaded", boom)
    h = _cluster_handler(calls)
    with pytest.raises(RuntimeError):
        h._serve_cluster(None)
    assert gw._waiting == 0 and gw._serving == 0
    assert gw._serving_since == 0.0


def test_node_observation_skip_domains_env(monkeypatch):
    """0.40.23：外部控制器接管 OCR/PA 模型级心跳时，BFF 可配置跳过对应域观测。"""
    monkeypatch.setenv("IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS", "OCR,PADDLEOCR,bogus")
    assert imagehub._node_obs_skip_domains() == {"OCR", "PADDLEOCR"}
    calls = []

    def _health(base, timeout):
        calls.append(base)
        return PADDLE_HEALTH

    monkeypatch.setattr(imagehub, "_node_obs_enabled_img_vid_domains",
                        lambda: set())
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot", lambda timeout: None)
    monkeypatch.setattr(imagehub, "_node_obs_tts_payload",
                        lambda **kw: None)
    monkeypatch.setattr(imagehub, "_gateway_health_snapshot", _health)
    out = imagehub._node_domain_observation(
        deadline=100.0, clock=lambda: 0.0)
    assert out == []
    assert calls == []

    # 只跳过 OCR 时 PADDLEOCR 仍正常上报，OCR /health 不被请求
    monkeypatch.setenv("IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS", "OCR")
    calls.clear()
    out = imagehub._node_domain_observation(
        deadline=100.0, clock=lambda: 0.0)
    assert [p["domain"] for p in out] == ["PADDLEOCR"]
    assert calls == [imagehub.PADDLEOCR_GATEWAY_URL]

    # 只跳过 PADDLEOCR 时 OCR 仍上报
    monkeypatch.setenv("IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS", "PADDLEOCR")
    calls.clear()
    monkeypatch.setattr(imagehub, "_gateway_health_snapshot",
                        lambda base, timeout: calls.append(base) or OCR_HEALTH)
    out = imagehub._node_domain_observation(
        deadline=100.0, clock=lambda: 0.0)
    assert [p["domain"] for p in out] == ["OCR"]
    assert calls == [imagehub.OCR_GATEWAY_URL]
