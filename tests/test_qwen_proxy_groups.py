"""0.39.83 Task7 fix round1：qwen3-tts 代理 worker 组上下文传播测试。"""

from types import SimpleNamespace

import pytest

from tts_multi.workers import qwen3_tts_proxy_worker as pw


class FakeResp:
    def __init__(self, status_code=200, content=b"RIFFwav", data=None,
                 headers=None, text="ok"):
        self.status_code = status_code
        self.content = content
        self._data = data if data is not None else {}
        self.headers = headers or {}
        self.text = text

    def json(self):
        return self._data


def _headers(model="qwen3-tts", gpus="1", workers="1", group_id=None):
    return {
        "X-Aster-Model": model,
        "X-Aster-Group-Id": group_id or "grp-test-1",
        "X-Aster-Gpus": gpus,
        "X-Aster-Workers": workers,
        "X-Aster-Mem-Budget-Mb": "0",
    }


def _req(headers=None, method="POST", path="/"):
    h = {k.lower(): str(v) for k, v in (headers or {}).items()}
    return SimpleNamespace(headers=h, method=method, url=path)


@pytest.fixture(autouse=True)
def clean_pw(monkeypatch):
    monkeypatch.setattr(pw, "NODE_TOKEN", "node-tok")
    monkeypatch.setattr(pw, "TTS_GATEWAY_KEY", "gw-key")
    monkeypatch.setattr(pw, "USER_KEY", "user-key")
    monkeypatch.setattr(pw, "ADMIN_KEY", "admin-key")
    monkeypatch.setattr(pw, "CA", "/tmp/ca.crt")
    pw._active_count["n"] = 0
    pw._GROUP_ACTIVE.clear()
    yield
    pw._active_count["n"] = 0
    pw._GROUP_ACTIVE.clear()


def test_proxy_health_reports_group_bff_status_without_hardcoded_port(
        monkeypatch):
    seen = {}

    def fake_get(url, **kw):
        seen["url"] = url
        seen["headers"] = {k.lower(): v for k, v in (kw.get("headers") or {}).items()}
        return FakeResp(data={"loaded": True, "state": "ready",
                              "active": 1, "pending": 0,
                              "models": {}, "workers": [],
                              "adapter": None, "error": None})

    monkeypatch.setattr(pw.requests, "get", fake_get)
    out = pw.health(_req(_headers()))
    assert out["loaded"] is True
    assert seen["url"] == pw.BFF + "/api/tts/status"
    assert "5570" not in seen["url"]
    h = seen["headers"]
    assert h.get("x-node-token") == "node-tok"
    assert h.get("x-tts-gateway-key") == "gw-key"
    assert h.get("x-tts-gateway-dispatched") == "1"
    assert h.get("x-aster-model") == "qwen3-tts"
    assert h.get("x-aster-gpus") == "1"
    assert out["active"] == 1


def test_proxy_load_forwards_group_headers_to_bff_preload(monkeypatch):
    calls = []

    def fake_get(url, **kw):
        calls.append(("GET", url, {k.lower(): v for k, v in (kw.get("headers") or {}).items()}))
        return FakeResp(data={"loaded": False, "state": "stopped"})

    def fake_post(url, **kw):
        calls.append(("POST", url, {k.lower(): v for k, v in (kw.get("headers") or {}).items()}))
        return FakeResp(data={"ok": True})

    monkeypatch.setattr(pw.requests, "get", fake_get)
    monkeypatch.setattr(pw.requests, "post", fake_post)
    out = pw.load(_req(_headers()))
    assert out["ok"] is True
    posts = [c for c in calls if c[0] == "POST"]
    assert len(posts) == 1
    assert posts[0][1] == pw.BFF + "/api/tts/preload"
    h = posts[0][2]
    assert h.get("x-node-token") == "node-tok"
    assert h.get("x-tts-gateway-key") == "gw-key"
    assert h.get("x-tts-gateway-dispatched") == "1"
    assert h.get("x-aster-model") == "qwen3-tts"
    assert h.get("x-aster-group-id") == "grp-test-1"
    assert h.get("x-aster-gpus") == "1"
    assert h.get("x-aster-workers") == "1"


def test_proxy_speak_forwards_group_headers_to_bff_speak_and_clone(
        monkeypatch):
    posted = []
    monkeypatch.setattr(pw, "_audio_response",
                        lambda data, dt, adapter="": FakeResp(
                            content=data, headers={"X-Test": "1"}))

    def fake_post(url, **kw):
        posted.append((url, {k.lower(): v for k, v in (kw.get("headers") or {}).items()},
                       kw.get("json") or kw.get("data"), kw.get("files")))
        return FakeResp(content=b"RIFFwav", data={"ok": True})

    def fake_get(url, **kw):
        return FakeResp(content=b"RIFFref")

    monkeypatch.setattr(pw.requests, "post", fake_post)
    monkeypatch.setattr(pw.requests, "get", fake_get)
    req = pw.SpeakReq(text="你好", language="Chinese", speaker="Vivian")
    pw.speak(req, _req(_headers()))
    assert posted[-1][0] == pw.BFF + "/api/tts/speak"
    h = posted[-1][1]
    assert h.get("x-tts-gateway-dispatched") == "1"
    assert h.get("x-aster-group-id") == "grp-test-1"
    assert h.get("x-aster-gpus") == "1"
    # clone 回调也要带组上下文
    posted.clear()
    creq = pw.SpeakReq(text="你好", language="Chinese", voice_id="v_test")
    pw.speak(creq, _req(_headers()))
    assert posted[-1][0] == pw.BFF + "/api/tts/clone"
    h2 = posted[-1][1]
    assert h2.get("x-tts-gateway-dispatched") == "1"
    assert h2.get("x-aster-group-id") == "grp-test-1"
    # adapter speak 回调带组上下文
    posted.clear()
    areq = pw.SpeakReq(text="你好", language="Chinese", adapter_id="a1")
    pw.speak(areq, _req(_headers()))
    assert posted[-1][0] == pw.BFF + "/api/tts/adapter_speak"
    assert posted[-1][1].get("x-aster-group-id") == "grp-test-1"


def test_proxy_unload_group_calls_bff_scoped_unload_not_global(monkeypatch):
    posted = []

    def fake_post(url, **kw):
        posted.append((url, {k.lower(): v for k, v in (kw.get("headers") or {}).items()}))
        return FakeResp(data={"ok": True, "group_id": "grp-test-1"})

    monkeypatch.setattr(pw.requests, "post", fake_post)
    out = pw.unload(_req(_headers()))
    assert out["ok"] is True
    assert posted == [(pw.BFF + "/api/tts/unload", {
        "authorization": "Bearer admin-key",
        "x-node-token": "node-tok",
        "x-tts-gateway-dispatched": "1",
        "x-tts-gateway-key": "gw-key",
        "x-aster-model": "qwen3-tts",
        "x-aster-group-id": "grp-test-1",
        "x-aster-gpus": "1",
        "x-aster-workers": "1",
        "x-aster-mem-budget-mb": "0",
    })]


def test_proxy_rejects_malformed_or_partial_group_headers(monkeypatch):
    called = []
    monkeypatch.setattr(pw.requests, "post",
                        lambda *a, **k: called.append(1) or FakeResp())
    monkeypatch.setattr(pw.requests, "get",
                        lambda *a, **k: called.append(1) or FakeResp())
    h = _headers()
    h.pop("X-Aster-Gpus")
    with pytest.raises(pw.HTTPException) as ei:
        pw.health(_req(h))
    assert ei.value.status_code == 400
    assert called == []
    h2 = _headers(gpus="bad")
    with pytest.raises(pw.HTTPException) as ei2:
        pw.load(_req(h2))
    assert ei2.value.status_code == 400
    assert called == []


def test_proxy_forwards_second_model_profile_headers(monkeypatch):
    posted = []
    monkeypatch.setattr(pw, "_audio_response",
                        lambda data, dt, adapter="": FakeResp(
                            content=data, headers={"X-Test": "1"}))

    def fake_post(url, **kw):
        posted.append((url, {k.lower(): v
                             for k, v in (kw.get("headers") or {}).items()}))
        return FakeResp(content=b"RIFFwav", data={"ok": True})

    monkeypatch.setattr(pw.requests, "post", fake_post)
    hdr = _headers(model="qwen3-tts", gpus="0", workers="2",
                   group_id="grp-shared")
    hdr["X-Aster-Mem-Budget-Mb"] = "256"
    req = pw.SpeakReq(text="你好", language="Chinese", speaker="Vivian")
    pw.speak(req, _req(hdr))
    h = posted[-1][1]
    assert posted[-1][0] == pw.BFF + "/api/tts/speak"
    assert h["x-aster-group-id"] == "grp-shared"
    assert h["x-aster-model"] == "qwen3-tts"
    assert h["x-aster-gpus"] == "0"
    assert h["x-aster-workers"] == "2"
    assert h["x-aster-mem-budget-mb"] == "256"
    # unload 组回调同样按第二模型 profile 转发
    posted.clear()
    out = pw.unload(_req(hdr))
    assert out["ok"] is True
    uh = posted[-1][1]
    assert posted[-1][0] == pw.BFF + "/api/tts/unload"
    assert uh["x-aster-model"] == "qwen3-tts"
    assert uh["x-aster-gpus"] == "0"
    assert uh["x-aster-workers"] == "2"
    assert uh["x-aster-mem-budget-mb"] == "256"
