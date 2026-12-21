"""Task9 组1：ASR 节点 adopt、形状校验与组租约生命周期。

只跑聚焦：真实 endpoint/adopt/组账本/后台线程，仅 mock 外部副作用
（中心 HTTP、ASR 网关、nvidia-smi/进程探测），不启动真实模型或网关。
"""

import contextlib
import copy
import json
import os
import tempfile
import threading
import time
import urllib.error
from unittest import mock

import pytest

TMP = tempfile.mkdtemp(prefix="imagehub-asr-placement-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import app as imagehub  # noqa: E402
import placement  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from starlette.requests import Request  # noqa: E402


def _request(headers, path="/v1/audio/transcriptions", method="POST"):
    items = []
    for k, v in headers.items():
        items.append((k.lower().encode(), str(v).encode()))
    scope = {
        "type": "http", "asgi": {"version": "3.0"},
        "http_version": "1.1", "method": method, "scheme": "https",
        "path": path, "raw_path": path.encode(),
        "query_string": b"", "headers": items,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 5569), "session": {},
    }
    return Request(scope, lambda: None)


def _group_id(model, gpus):
    return placement.make_group_id("ASR", list(gpus))


def _headers(model="qwen3-asr-1.7b", gpus=(0,), workers=1, mem=0,
             placement_id="plc_task9", request_id="req-1", attempt_id="att-1",
             group_id=None):
    return {
        "X-Aster-Placement-Id": placement_id,
        "X-Aster-Request-Id": request_id,
        "X-Aster-Attempt-Id": attempt_id,
        "X-Aster-Model": model,
        "X-Aster-Group-Id": group_id or _group_id(model, gpus),
        "X-Aster-Gpus": json.dumps(list(gpus)),
        "X-Aster-Workers": str(workers),
        "X-Aster-Mem-Budget-Mb": str(mem),
    }


def _adopt_response(model="qwen3-asr-1.7b", gpus=(0,), workers=1, mem=0,
                    lease_id="lease-asr-a", epoch=1, group_id=None,
                    server_id="srv-asr"):
    return {
        "ok": True, "lease_id": lease_id, "epoch": epoch,
        "server_id": server_id, "domain": "ASR", "model": model,
        "group_id": group_id or _group_id(model, gpus),
        "gpus": sorted(gpus), "workers": workers,
        "mem_budget_mb": mem, "expires_at": time.time() + 1800,
    }


_REAL_START_RENEWER = imagehub._asr_group_start_renewer \
    if hasattr(imagehub, "_asr_group_start_renewer") else None
_REAL_START_RELEASE_RETRY = imagehub._asr_group_start_release_retry \
    if hasattr(imagehub, "_asr_group_start_release_retry") else None


def _use_real_group_threads(monkeypatch):
    monkeypatch.setattr(imagehub, "_asr_group_start_renewer",
                        _REAL_START_RENEWER)
    monkeypatch.setattr(imagehub, "_asr_group_start_release_retry",
                        _REAL_START_RELEASE_RETRY)


def _wait_until(pred, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if pred():
                return True
        except Exception:
            pass
        time.sleep(0.02)
    try:
        return bool(pred())
    except Exception:
        return False


def _shutdown_asr_group_threads():
    events = []
    threads = []
    if not hasattr(imagehub, "_ASR_GROUP_THREADS"):
        return
    with imagehub._ASR_GROUPS_LOCK:
        events.extend(list(imagehub._ASR_GROUP_STOP.values()))
        for item in imagehub._ASR_GROUP_THREADS.values():
            if not isinstance(item, dict):
                continue
            rs = item.get("release_stop")
            if rs is not None:
                events.append(rs)
            for key in ("renew", "release"):
                t = item.get(key)
                if t is not None:
                    threads.append(t)
    for ev in events:
        try:
            ev.set()
        except Exception:
            pass
    for t in threads:
        try:
            t.join(0.5)
        except Exception:
            pass
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUP_STOP.clear()
        imagehub._ASR_GROUP_THREADS.clear()


def _configure_asr_model(monkeypatch, model="qwen3-asr-1.7b", gpus=(0,),
                         workers_map=None, workers=1, cards=1,
                         concurrency=None, enabled=True):
    row = {"enabled": enabled, "gpus": list(gpus), "workers": workers,
           "cards": cards}
    if concurrency is not None:
        row["concurrency"] = concurrency
    if workers_map is not None:
        row["workers_map"] = {str(k): int(v)
                              for k, v in workers_map.items()}
    asr_models = dict(imagehub._settings.get("asr_models") or {})
    asr_models[model] = row
    monkeypatch.setitem(imagehub._settings, "asr_models", asr_models)
    local_domains = dict(imagehub._settings.get("local_domains") or {})
    local_domains["ASR"] = True
    monkeypatch.setitem(imagehub._settings, "local_domains", local_domains)


class _Center:
    """假中心租约接口：记录路径；acquire 一律视为违规。"""

    def __init__(self, adopt=None, *, release_error=None, lease_for=None):
        self.adopt = adopt
        self.release_error = release_error
        self.lease_for = lease_for or (lambda _p: "lease-asr-a")
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, path, payload, timeout=30):
        with self.lock:
            self.calls.append((path, copy.deepcopy(payload)))
        if path.endswith("/acquire"):
            raise AssertionError("placement 请求不得二次 acquire(default)")
        if path.endswith("/adopt"):
            if isinstance(self.adopt, Exception):
                raise self.adopt
            if self.adopt is None:
                return {
                    "ok": True,
                    "lease_id": self.lease_for(payload), "epoch": 1,
                    "server_id": "srv-asr", "domain": payload["domain"],
                    "model": payload["model"],
                    "group_id": payload["group_id"],
                    "gpus": list(payload["gpus"]),
                    "workers": payload["workers"],
                    "mem_budget_mb": payload["mem_budget_mb"],
                    "expires_at": time.time() + 1800,
                }
            return copy.deepcopy(self.adopt)
        if path.endswith("/release") or path.endswith("/renew"):
            if self.release_error is not None:
                raise self.release_error
            return {"ok": True}
        raise AssertionError(path)

    def paths(self):
        with self.lock:
            return [p for p, _ in self.calls]


def _patch_center(monkeypatch, center):
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)


@pytest.fixture(autouse=True)
def asr_env(monkeypatch):
    old_role = imagehub.APP_ROLE
    old_settings = copy.deepcopy(imagehub._settings)
    old_cfg = copy.deepcopy(getattr(imagehub, "_CLUSTER_CFG", {}))
    old_groups = copy.deepcopy(getattr(imagehub, "_ASR_GROUPS", {}))
    old_threads = dict(getattr(imagehub, "_ASR_GROUP_THREADS", {}) or {})
    old_stop = dict(getattr(imagehub, "_ASR_GROUP_STOP", {}) or {})
    old_active = getattr(imagehub, "_asr_active", 0)
    _shutdown_asr_group_threads()
    imagehub.APP_ROLE = "node"
    if hasattr(imagehub, "_ASR_GROUPS"):
        with imagehub._ASR_GROUPS_LOCK:
            imagehub._ASR_GROUPS.clear()
            imagehub._ASR_GROUP_THREADS.clear()
            imagehub._ASR_GROUP_STOP.clear()
    imagehub._asr_active = 0
    monkeypatch.setattr(imagehub, "_asr_group_start_renewer",
                        lambda entry=None: None, raising=False)
    monkeypatch.setattr(imagehub, "_asr_group_start_release_retry",
                        lambda entry=None: None, raising=False)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    monkeypatch.setattr(imagehub, "_read_proc_argv", lambda _pid: [])
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                        lambda timeout=2.0: None)
    yield
    imagehub.APP_ROLE = old_role
    imagehub._settings.clear()
    imagehub._settings.update(old_settings)
    if hasattr(imagehub, "_CLUSTER_CFG"):
        imagehub._CLUSTER_CFG.clear()
        imagehub._CLUSTER_CFG.update(old_cfg)
    _shutdown_asr_group_threads()
    if hasattr(imagehub, "_ASR_GROUPS"):
        with imagehub._ASR_GROUPS_LOCK:
            imagehub._ASR_GROUPS.clear()
            imagehub._ASR_GROUPS.update(old_groups)
            imagehub._ASR_GROUP_THREADS.clear()
            imagehub._ASR_GROUP_THREADS.update(old_threads)
            imagehub._ASR_GROUP_STOP.clear()
            imagehub._ASR_GROUP_STOP.update(old_stop)
    imagehub._asr_active = old_active


class _FakeHeaders:
    def __init__(self, ctype="application/json"):
        self.ctype = ctype

    def get_content_type(self):
        return self.ctype


class _FakeResp:
    def __init__(self, body, ctype="application/json"):
        self._body = body if isinstance(body, bytes) else body.encode()
        self.headers = _FakeHeaders(ctype)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, n=-1):
        if n is None or n < 0:
            out, self._body = self._body, b""
            return out
        out, self._body = self._body[:n], self._body[n:]
        return out


# ---------------------------------------------------------------------------
# 1. adopt 后才加载/排队，禁止二次 acquire；cards=1/workers_map 不误算多卡
# ---------------------------------------------------------------------------

def test_asr_adopt_only_never_acquires_default(monkeypatch):
    _configure_asr_model(monkeypatch, "qwen3-asr-1.7b", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._asr_adopt_placement(
        _request(_headers()), "qwen3-asr-1.7b")
    assert ctx is not None
    assert ctx["lease_id"] == "lease-asr-a"
    assert ctx["epoch"] == 1
    assert ctx["domain"] == "ASR"
    assert ctx["server_id"] == "srv-asr"
    assert center.paths() == ["/api/cluster/lease/adopt"]
    payload = center.calls[0][1]
    assert payload == {
        "placement_id": "plc_task9", "request_id": "req-1",
        "attempt_id": "att-1", "domain": "ASR",
        "model": "qwen3-asr-1.7b", "group_id": _group_id(
            "qwen3-asr-1.7b", [0]), "gpus": [0], "workers": 1,
        "mem_budget_mb": 0,
    }
    entry = imagehub._asr_group_snapshot("lease-asr-a")
    assert entry["group_id"] == _group_id("qwen3-asr-1.7b", [0])
    assert entry["model"] == "qwen3-asr-1.7b"
    assert entry["gpus"] == [0]
    assert entry["users"] == 1
    imagehub._asr_group_release_ref("lease-asr-a")


def test_asr_endpoint_adopts_before_session_and_gateway(monkeypatch):
    model = "qwen3-asr-1.7b"
    _configure_asr_model(monkeypatch, model, [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    events = []

    orig_center = center

    def rec_center(path, payload, timeout=30):
        events.append("adopt")
        return orig_center(path, payload, timeout)

    monkeypatch.setattr(imagehub, "_center_lease_post", rec_center)

    @contextlib.contextmanager
    def fake_session(timeout=900, gpus=None):
        events.append("session")
        yield

    monkeypatch.setattr(imagehub, "_asr_resource_session", fake_session)

    class _Opener:
        def __call__(self, req, timeout=None):
            if req.full_url.endswith("/api/load"):
                events.append("load")
                return _FakeResp(b'{"ok":true}')
            events.append("gateway")
            assert req.full_url.endswith("/v1/audio/transcriptions")
            return _FakeResp(b'{"text":"hi","duration":1.0}')

    monkeypatch.setattr(imagehub.urllib.request, "urlopen", _Opener())
    monkeypatch.setitem(imagehub._settings, "api_store",
                        {"image": True, "video": True, "voice": True,
                         "asr": False})
    c = TestClient(imagehub.app)
    hdr = _headers(model=model, placement_id="plc_ep1")
    r = c.post("/v1/audio/transcriptions", headers=hdr,
               data={"model": model, "language": "auto",
                     "response_format": "json"},
               files={"file": ("a.wav", b"RIFF", "audio/wav")})
    assert r.status_code == 200, r.text
    assert r.json() == {"text": "hi", "duration": 1.0}
    assert events == ["adopt", "session", "load", "gateway"]
    assert "/api/cluster/lease/acquire" not in center.paths()
    assert imagehub._asr_group_snapshot("lease-asr-a") is not None
    assert imagehub._asr_group_snapshot("lease-asr-a")["users"] == 0


def test_asr_endpoint_not_admitted_never_loads_or_queues(monkeypatch):
    model = "qwen3-asr-1.7b"
    _configure_asr_model(monkeypatch, model, [0], {"0": 1}, 1)
    err = urllib.error.HTTPError(
        "https://center/api/cluster/lease/adopt", 410, "expired", {}, None)
    center = _Center(adopt=err)
    _patch_center(monkeypatch, center)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    called = []

    @contextlib.contextmanager
    def fake_session(timeout=900):
        called.append("session")
        yield

    monkeypatch.setattr(imagehub, "_asr_resource_session", fake_session)
    monkeypatch.setattr(
        imagehub.urllib.request, "urlopen",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("not_admitted must not call gateway")))
    c = TestClient(imagehub.app)
    r = c.post("/v1/audio/transcriptions",
               headers=_headers(model=model, placement_id="plc_ep2"),
               data={"model": model, "language": "auto",
                     "response_format": "json"},
               files={"file": ("a.wav", b"RIFF", "audio/wav")})
    assert r.status_code == 400
    assert r.json() == {"error": "not_admitted", "executed": False,
                        "placement_id": "plc_ep2"}
    assert called == []
    assert center.paths() == ["/api/cluster/lease/adopt"]
    assert imagehub._asr_group_snapshot("lease-asr-a") is None


def test_asr_endpoint_post_adopt_failure_is_plain_error_not_not_admitted(
        monkeypatch):
    model = "qwen3-asr-1.7b"
    _configure_asr_model(monkeypatch, model, [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)

    @contextlib.contextmanager
    def failing_session(timeout=900, gpus=None):
        raise imagehub.HTTPException(503, "ASR 网关不可达")
        yield

    monkeypatch.setattr(imagehub, "_asr_resource_session", failing_session)
    c = TestClient(imagehub.app)
    r = c.post("/v1/audio/transcriptions",
               headers=_headers(model=model, placement_id="plc_ep3"),
               data={"model": model, "language": "auto",
                     "response_format": "json"},
               files={"file": ("a.wav", b"RIFF", "audio/wav")})
    assert r.status_code == 503
    body = r.json()
    assert body.get("error") != "not_admitted"
    assert "not_admitted" not in json.dumps(body)
    entry = imagehub._asr_group_snapshot("lease-asr-a")
    assert entry is not None and entry["users"] == 0


def test_asr_shape_mismatch_rejected_before_adopt_no_execution(monkeypatch):
    _configure_asr_model(monkeypatch, "qwen3-asr-1.7b", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    pid = "plc_badshape"
    hdr = _headers(gpus=(0,), workers=2, placement_id=pid)
    with pytest.raises(imagehub._TTSNotAdmitted) as ei:
        imagehub._asr_adopt_placement(_request(hdr), "qwen3-asr-1.7b")
    assert ei.value.status_code == 400
    assert imagehub._tts_not_admitted_body(ei.value) == {
        "error": "not_admitted", "executed": False, "placement_id": pid}
    assert center.paths() == []
    # 未配置/禁用模型或域同样未接单拒绝
    with pytest.raises(imagehub._TTSNotAdmitted):
        imagehub._asr_adopt_placement(
            _request(_headers(model="paraformer-zh",
                              placement_id="plc_badmodel")),
            "paraformer-zh")
    assert center.paths() == []


def test_asr_cards1_and_workers_map_not_miscounted_as_multicard(monkeypatch):
    model = "qwen3-asr-1.7b"
    # 多卡配置 cards=1：placement 逐卡生成单卡组（Task9b 接受单卡子集组，
    # 网关按组只加载/只卸载该卡 workers）；多卡组/错误 worker 数仍拒绝。
    _configure_asr_model(monkeypatch, model, [0, 1],
                         {"0": 1, "1": 2}, workers=2, cards=1)
    groups = placement.group_candidates(
        imagehub._cluster_local_server_cfg(), "ASR", model, None)
    by_gid = {g["group_id"]: g for g in groups}
    assert len(groups) == 2
    g0 = by_gid[_group_id(model, [0])]
    g1 = by_gid[_group_id(model, [1])]
    assert g0["gpus"] == [0] and g0["workers"] == 1 and g0["cards"] == 1
    assert g1["gpus"] == [1] and g1["workers"] == 2 and g1["cards"] == 1

    center = _Center(lease_for=lambda p: "lease-m" + str(p["gpus"][0]))
    _patch_center(monkeypatch, center)
    ctx0 = imagehub._asr_adopt_placement(
        _request(_headers(gpus=(0,), workers=1, placement_id="plc_multi_0")),
        model)
    ctx1 = imagehub._asr_adopt_placement(
        _request(_headers(gpus=(1,), workers=2, placement_id="plc_multi_1")),
        model)
    assert ctx0["gpus"] == [0] and ctx0["workers"] == 1
    assert ctx1["gpus"] == [1] and ctx1["workers"] == 2
    assert [p for p, _ in center.calls] == ["/api/cluster/lease/adopt"] * 2
    # 多卡组合/错误 worker 数仍拒绝且不调用中心
    for gpus, workers in (((0, 1), 3), ((1,), 1), ((0,), 2)):
        with pytest.raises(imagehub._TTSNotAdmitted) as ei:
            imagehub._asr_adopt_placement(
                _request(_headers(gpus=gpus, workers=workers,
                                  placement_id="plc_multi_"
                                  + "_".join(map(str, gpus)))),
                model)
        assert ei.value.status_code == 400
    assert [p for p, _ in center.calls] == ["/api/cluster/lease/adopt"] * 2
    imagehub._asr_group_release_ref(ctx0["lease_id"])
    imagehub._asr_group_release_ref(ctx1["lease_id"])

    # 单卡配置 + workers_map 每卡权威 worker 数正常接受（2 worker 不误算多卡）
    _configure_asr_model(monkeypatch, model, [0], {"0": 2}, workers=2,
                         cards=1)
    single_groups = placement.group_candidates(
        imagehub._cluster_local_server_cfg(), "ASR", model, None)
    assert len(single_groups) == 1
    assert single_groups[0]["gpus"] == [0]
    assert single_groups[0]["workers"] == 2
    calls_before = len(center.calls)
    ctx = imagehub._asr_adopt_placement(
        _request(_headers(gpus=(0,), workers=2, placement_id="plc_g0")),
        model)
    assert ctx["gpus"] == [0] and ctx["workers"] == 2
    with pytest.raises(imagehub._TTSNotAdmitted):
        imagehub._asr_adopt_placement(
            _request(_headers(gpus=(0,), workers=1, placement_id="plc_bad1")),
            model)
    assert len(center.calls) == calls_before + 1
    assert center.calls[-1][0] == "/api/cluster/lease/adopt"
    imagehub._asr_group_release_ref(ctx["lease_id"])


def test_asr_legacy_request_without_headers_untouched(monkeypatch):
    model = "qwen3-asr-1.7b"
    _configure_asr_model(monkeypatch, model, [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    events = []

    @contextlib.contextmanager
    def fake_session(timeout=900):
        events.append("session")
        yield

    monkeypatch.setattr(imagehub, "_asr_resource_session", fake_session)

    class _Opener:
        def __call__(self, req, timeout=None):
            events.append("gateway")
            return _FakeResp(b'{"text":"legacy"}')

    monkeypatch.setattr(imagehub.urllib.request, "urlopen", _Opener())
    monkeypatch.setitem(imagehub._settings, "api_store",
                        {"image": True, "video": True, "voice": True,
                         "asr": False})
    c = TestClient(imagehub.app)
    r = c.post("/v1/audio/transcriptions",
               data={"model": model, "language": "auto",
                     "response_format": "json"},
               files={"file": ("a.wav", b"RIFF", "audio/wav")})
    assert r.status_code == 200, r.text
    assert r.json() == {"text": "legacy"}
    assert events == ["session", "gateway"]
    assert center.calls == []
    assert imagehub._asr_group_snapshot("lease-asr-a") is None


def test_asr_adopt_contract_error_mapping(monkeypatch):
    model = "qwen3-asr-1.7b"
    _configure_asr_model(monkeypatch, model, [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    for code, want in ((404, 400), (409, 400), (410, 400),
                       (429, 429), (503, 503)):
        def fail(*a, _code=code, **k):
            raise urllib.error.HTTPError(
                "https://center", _code, "x", {}, None)
        monkeypatch.setattr(imagehub, "_center_lease_post", fail)
        with pytest.raises(imagehub._TTSNotAdmitted) as ei:
            imagehub._asr_adopt_placement(
                _request(_headers(placement_id=f"plc_{code}")), model)
        assert ei.value.status_code == want
        assert ei.value.placement_id == f"plc_{code}"

    def netfail(*a, **k):
        raise TimeoutError("lost")

    monkeypatch.setattr(imagehub, "_center_lease_post", netfail)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._asr_adopt_placement(
            _request(_headers(placement_id="plc_net")), model)
    assert not isinstance(ei.value, imagehub._TTSNotAdmitted)
    assert ei.value.status_code == 503


def test_asr_adopt_bad_shape_response_keeps_releasable_orphan(monkeypatch):
    model = "qwen3-asr-1.7b"
    _configure_asr_model(monkeypatch, model, [0], {"0": 1}, 1)
    center = _Center(adopt=_adopt_response(
        lease_id="lease-orph", gpus=(1,)))
    _patch_center(monkeypatch, center)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._asr_adopt_placement(
            _request(_headers(placement_id="plc_orph")), model)
    assert not isinstance(ei.value, imagehub._TTSNotAdmitted)
    entry = imagehub._asr_group_snapshot("lease-orph")
    assert entry is not None
    assert entry["orphan_only"] is True
    assert entry["releasing"] is True and entry["stopping"] is True
    assert entry["users"] == 0
    # 孤儿不得再次被 adopt
    with pytest.raises(imagehub.HTTPException) as ei2:
        imagehub._asr_adopt_placement(
            _request(_headers(placement_id="plc_orph2")), model)
    assert not isinstance(ei2.value, imagehub._TTSNotAdmitted)


def test_asr_group_renew_4xx_revokes_and_releases_on_ref_zero(monkeypatch):
    model = "qwen3-asr-1.7b"
    _configure_asr_model(monkeypatch, model, [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._asr_adopt_placement(
        _request(_headers(placement_id="plc_rev")), model)
    assert ctx["lease_id"] == "lease-asr-a"

    class _FakeEvent:
        def __init__(self, returns):
            self.returns = list(returns)

        def wait(self, _t):
            return self.returns.pop(0) if self.returns else True

        def is_set(self):
            return False

        def set(self):
            self.returns = [True]

    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUP_STOP["lease-asr-a"] = _FakeEvent([False])

    err = urllib.error.HTTPError(
        "https://center/api/cluster/lease/renew", 409, "stale", {}, None)
    monkeypatch.setattr(
        imagehub, "_center_lease_post",
        lambda *a, **k: (_ for _ in ()).throw(err))
    imagehub._asr_group_keepalive("lease-asr-a", 1)
    entry = imagehub._asr_group_snapshot("lease-asr-a")
    assert entry["accepting"] is False
    assert entry["stopping"] is True and entry["releasing"] is True
    assert "/api/cluster/lease/release" not in center.paths()
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    # 引用归零后触发释放重试（本用例同步执行重试逻辑以便断言）
    monkeypatch.setattr(
        imagehub, "_asr_group_release_verified",
        lambda _entry: True)

    def sync_retry(entry=None):
        if isinstance(entry, dict):
            imagehub._asr_group_release_current(
                entry["id"], int(entry.get("epoch") or 0))

    monkeypatch.setattr(imagehub, "_asr_group_start_release_retry",
                        sync_retry)
    imagehub._asr_group_release_ref("lease-asr-a")
    assert "/api/cluster/lease/release" in center.paths()
    assert imagehub._asr_group_snapshot("lease-asr-a") is None


def test_asr_group_release_real_background_thread_and_fail_closed(monkeypatch):
    _use_real_group_threads(monkeypatch)
    model = "qwen3-asr-1.7b"
    _configure_asr_model(monkeypatch, model, [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._asr_adopt_placement(
        _request(_headers(placement_id="plc_rel")), model)
    assert ctx["lease_id"] == "lease-asr-a"
    with imagehub._ASR_GROUPS_LOCK:
        t_renew = imagehub._ASR_GROUP_THREADS["lease-asr-a"]["renew"]
    assert _wait_until(lambda: t_renew.is_alive())
    # 真实释放核验所需的组级网关快照（本组空闲、无已加载 worker）
    gid = _group_id(model, [0])

    def qsnap(timeout=2.0):
        return {"current": None, "hot": None, "waiting": 0, "limit": 500,
                "debounce_ms": 0,
                "targets": {f"asr:{model}": {
                    "active": 0, "waiting": 0, "oldest_wait_s": 0.0}},
                "loading": {}, "loading_total": 0,
                "groups": [{"model": model, "group_id": gid,
                            "gpus": [0], "workers": 1,
                            "active": 0, "waiting": 0,
                            "oldest_wait_s": 0.0}]}

    monkeypatch.setattr(imagehub, "_asr_queue_snapshot", qsnap)
    monkeypatch.setattr(
        imagehub, "_asr_gateway_models_snapshot",
        lambda timeout=2.0: {"ok": True, "models": {model: {
            "available": True, "configured": 1, "running": 0, "loaded": 0,
            "workers": [{"port": 5750, "gpus": [0], "alive": False}]}}})
    monkeypatch.setattr(
        imagehub, "_asr_gateway_detail_snapshot",
        lambda timeout=2.0: {"ok": True, "models": {model: []}})
    monkeypatch.setattr(imagehub, "_asr_gateway_unload_group",
                        lambda entry, timeout=120: True)
    monkeypatch.setattr(imagehub, "_asr_group_release_retry_delay_s",
                        lambda _n: 0.05)
    # fail-closed：nvidia-smi 不可用不得向中心 release
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: None)
    gate = threading.Event()
    entered = threading.Event()

    def blocked_center(path, payload, timeout=30):
        if path.endswith("/release"):
            entered.set()
            gate.wait(3)
        return center(path, payload, timeout)

    monkeypatch.setattr(imagehub, "_center_lease_post", blocked_center)
    # 引用归零即进入组释放（真实后台线程）：先失败关闭保留账本重试
    imagehub._asr_group_release_ref("lease-asr-a")
    assert _wait_until(lambda: not t_renew.is_alive(), 2.0)
    time.sleep(0.2)
    assert "/api/cluster/lease/release" not in center.paths()
    assert imagehub._asr_group_snapshot("lease-asr-a") is not None
    # 核验通过后真实后台线程完成 release 并清理账本
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    assert entered.wait(3)
    gate.set()
    assert _wait_until(
        lambda: "/api/cluster/lease/release" in center.paths(), 3.0)
    assert _wait_until(
        lambda: imagehub._asr_group_snapshot("lease-asr-a") is None, 3.0)
    releases = [b for p, b in center.calls if p.endswith("/release")]
    assert releases == [{"lease_id": "lease-asr-a", "epoch": 1,
                         "domain": "ASR"}]


def test_asr_adopt_and_release_serialized(monkeypatch):
    model = "qwen3-asr-1.7b"
    _configure_asr_model(monkeypatch, model, [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._asr_adopt_placement(
        _request(_headers(placement_id="plc_ser")), model)
    imagehub._asr_group_release_ref("lease-asr-a")
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS["lease-asr-a"].update(
            releasing=True, stopping=True, accepting=False)
    monkeypatch.setattr(imagehub, "_asr_group_release_verified",
                        lambda _entry: True)
    gate = threading.Event()
    entered = threading.Event()

    def blocked_center(path, payload, timeout=30):
        if path.endswith("/release"):
            entered.set()
            gate.wait(3)
        return center(path, payload, timeout)

    monkeypatch.setattr(imagehub, "_center_lease_post", blocked_center)
    rel_thread = threading.Thread(
        target=lambda: imagehub._asr_group_release_current(
            "lease-asr-a", 1))
    rel_thread.start()
    assert entered.wait(3)
    adopt_done = threading.Event()

    def do_adopt():
        imagehub._asr_adopt_placement(
            _request(_headers(placement_id="plc_ser2",
                              group_id=_group_id(model, [0]))), model)
        adopt_done.set()

    t = threading.Thread(target=do_adopt)
    t.start()
    time.sleep(0.1)
    # 释放核验/中心 release 期间不得并发重新安装同一 lease 状态
    assert not adopt_done.is_set()
    gate.set()
    rel_thread.join(3)
    t.join(3)
    assert adopt_done.is_set()
    assert imagehub._asr_group_snapshot("lease-asr-a") is not None


def test_asr_group_release_verified_real_sources_fail_closed(monkeypatch):
    model = "qwen3-asr-1.7b"
    gid = _group_id(model, [0])
    entry = {"id": "l", "epoch": 1, "model": model, "gpus": [0],
             "group_id": gid, "orphan_only": False}
    state = {"queue": True, "models": True, "detail": True,
             "apps": [], "worker_alive": False,
             "detail_loaded": False}

    def qsnap(timeout=2.0):
        if state["queue"] is True:
            return {"targets": {}, "hot": None, "loading": {},
                    "loading_total": 0,
                    "groups": [{"model": model, "group_id": gid,
                                "gpus": [0], "workers": 1,
                                "active": 0, "waiting": 0,
                                "oldest_wait_s": 0.0}]}
        return state["queue"]

    def msnap(timeout=2.0):
        if state["models"] is True:
            return {"ok": True, "models": {model: {
                "available": True, "configured": 1, "running": 0,
                "loaded": 0, "workers": [{
                    "port": 5750, "gpus": [0],
                    "alive": state["worker_alive"]}]}}}
        return state["models"]

    def dsnap(timeout=2.0):
        if state["detail"] is True:
            loaded = ([{"port": 5750, "gpus": [0], "active": 0, "mem": 1}]
                      if state["detail_loaded"] else [])
            return {"ok": True, "models": {model: loaded}}
        return state["detail"]

    monkeypatch.setattr(imagehub, "_asr_queue_snapshot", qsnap)
    monkeypatch.setattr(imagehub, "_asr_gateway_models_snapshot", msnap)
    monkeypatch.setattr(imagehub, "_asr_gateway_detail_snapshot", dsnap)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: state["apps"])
    assert imagehub._asr_group_release_verified(entry) is True
    # 本组队列仍有 active/waiting：拒绝
    state["queue"] = {"targets": {f"asr:{model}": {
        "active": 1, "waiting": 0, "oldest_wait_s": 0.0}},
        "loading_total": 0,
        "groups": [{"model": model, "group_id": gid, "gpus": [0],
                    "workers": 1, "active": 1, "waiting": 0,
                    "oldest_wait_s": 0.0}]}
    assert imagehub._asr_group_release_verified(entry) is False
    state["queue"] = True
    # 网关状态缺测：拒绝
    state["models"] = None
    assert imagehub._asr_group_release_verified(entry) is False
    state["models"] = True
    state["detail"] = None
    assert imagehub._asr_group_release_verified(entry) is False
    state["detail"] = True
    # 组卡仍有存活/加载 worker：拒绝
    state["worker_alive"] = True
    assert imagehub._asr_group_release_verified(entry) is False
    state["worker_alive"] = False
    state["detail_loaded"] = True
    assert imagehub._asr_group_release_verified(entry) is False
    state["detail_loaded"] = False
    # 组卡仍有 ASR worker 计算进程 / argv 不可读 / nvidia-smi 不可用：拒绝
    state["apps"] = [(4242, 0)]
    monkeypatch.setattr(imagehub, "_read_proc_argv",
                        lambda pid: ["python", "-m",
                                     "asr_multi.workers.qwen3_asr_worker"])
    assert imagehub._asr_group_release_verified(entry) is False
    monkeypatch.setattr(imagehub, "_read_proc_argv", lambda pid: [])
    assert imagehub._asr_group_release_verified(entry) is False
    # 同卡常驻其它域/外部服务进程（如 MinerU/PaddleOCR/ComfyUI）不阻塞本组释放
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["python3", "gradio_app.py", "--port", "7860"])
    assert imagehub._asr_group_release_verified(entry) is True
    state["apps"] = None
    assert imagehub._asr_group_release_verified(entry) is False
    state["apps"] = []
    assert imagehub._asr_group_release_verified(entry) is True


def test_asr_orphan_new_epoch_releases_without_touching_primary(monkeypatch):
    model = "qwen3-asr-1.7b"
    _configure_asr_model(monkeypatch, model, [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._asr_adopt_placement(
        _request(_headers(placement_id="plc_ep1")), model)
    assert ctx["epoch"] == 1
    # 同 lease_id 新 epoch：旧条目保留，新 epoch 建隔离孤儿并普通 409
    center.adopt = _adopt_response(lease_id="lease-asr-a", epoch=2)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._asr_adopt_placement(
            _request(_headers(placement_id="plc_ep2")), model)
    assert ei.value.status_code == 409
    assert not isinstance(ei.value, imagehub._TTSNotAdmitted)
    primary = imagehub._asr_group_snapshot("lease-asr-a")
    orphan = imagehub._asr_group_snapshot("lease-asr-a", 2)
    assert primary is not None and primary["epoch"] == 1
    assert primary["users"] == 1 and not primary.get("orphan_only")
    assert orphan is not None and orphan["orphan_only"] is True
    assert orphan["releasing"] is True and orphan["users"] == 0
    assert center.paths().count("/api/cluster/lease/adopt") == 2
    # 孤儿释放同样走普通 fail-closed 核验（网关空闲、无残留 worker/进程）
    idle_queue = {"targets": {}, "hot": None, "loading": {},
                  "loading_total": 0,
                  "groups": [{"model": model,
                              "group_id": _group_id(model, [0]),
                              "gpus": [0], "workers": 1,
                              "active": 0, "waiting": 0,
                              "oldest_wait_s": 0.0}]}
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                        lambda timeout=2.0: copy.deepcopy(idle_queue))
    monkeypatch.setattr(
        imagehub, "_asr_gateway_models_snapshot",
        lambda timeout=2.0: {"ok": True, "models": {model: {
            "available": True, "configured": 1, "running": 0, "loaded": 0,
            "workers": [{"port": 5750, "gpus": [0], "alive": False}]}}})
    monkeypatch.setattr(
        imagehub, "_asr_gateway_detail_snapshot",
        lambda timeout=2.0: {"ok": True, "models": {model: []}})
    # 孤儿释放只回收 epoch=2，不触碰 primary
    assert imagehub._asr_group_release_current("lease-asr-a", 2) is True
    releases = [b for p, b in center.calls if p.endswith("/release")]
    assert releases == [{"lease_id": "lease-asr-a", "epoch": 2,
                         "domain": "ASR"}]
    assert imagehub._asr_group_snapshot("lease-asr-a", 2) is None
    primary = imagehub._asr_group_snapshot("lease-asr-a")
    assert primary is not None and primary["epoch"] == 1
    assert primary["users"] == 1
    imagehub._asr_group_release_ref("lease-asr-a")


def test_asr_unsupported_endpoints_reject_placement(monkeypatch):
    model = "qwen3-asr-1.7b"
    _configure_asr_model(monkeypatch, model, [0], {"0": 1}, 1)
    pid = "plc_unsupported"
    hdr = _headers(placement_id=pid)
    req = _request(hdr, path="/api/asr/models", method="GET")
    with pytest.raises(imagehub._TTSNotAdmitted) as ei:
        imagehub.api_asr_models(req)
    assert ei.value.status_code == 400
    assert ei.value.placement_id == pid


def test_asr_start_renewer_idempotent_for_same_lease(monkeypatch):
    """持续 adopt 同一租约不得每次重置续期线程（否则 600s 等待永不执行）。"""
    monkeypatch.setattr(imagehub, "_asr_group_start_renewer",
                        _REAL_START_RENEWER)
    created = []

    class _FakeThread:
        def __init__(self, *a, **k):
            self.alive = False
        def start(self):
            self.alive = True
            created.append(self)
        def is_alive(self):
            return self.alive

    monkeypatch.setattr(imagehub.threading, "Thread", _FakeThread)
    entry = {"id": "lease-ren-idem", "epoch": 1,
             "expires": time.time() + 1800, "group_id": "grp",
             "gpus": [0], "state_gen": 0}
    old_stop = dict(imagehub._ASR_GROUP_STOP)
    old_threads = dict(imagehub._ASR_GROUP_THREADS)
    try:
        with imagehub._ASR_GROUPS_LOCK:
            imagehub._ASR_GROUP_STOP.clear()
            imagehub._ASR_GROUP_THREADS.clear()
        imagehub._asr_group_start_renewer(entry)
        first_ev = imagehub._ASR_GROUP_STOP.get("lease-ren-idem")
        imagehub._asr_group_start_renewer(entry)
        assert len(created) == 1
        assert imagehub._ASR_GROUP_STOP.get("lease-ren-idem") is first_ev
        assert first_ev is not None and not first_ev.is_set()
    finally:
        with imagehub._ASR_GROUPS_LOCK:
            for ev in list(imagehub._ASR_GROUP_STOP.values()):
                try:
                    ev.set()
                except Exception:
                    pass
            imagehub._ASR_GROUP_STOP.clear()
            imagehub._ASR_GROUP_STOP.update(old_stop)
            imagehub._ASR_GROUP_THREADS.clear()
            imagehub._ASR_GROUP_THREADS.update(old_threads)


def test_asr_keepalive_waits_remaining_ttl_fraction():
    """续期等待应按剩余 TTL/3 提前续租，临近过期时不等 600s。"""
    entry = {"id": "lease-ttl", "epoch": 1,
             "expires": time.time() + 30.0, "group_id": "grp",
             "gpus": [0], "state_gen": 0}
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS["lease-ttl"] = entry

    class _Ev:
        def __init__(self):
            self.t = None
        def wait(self, t):
            self.t = t
            return True
        def is_set(self):
            return False
    ev = _Ev()
    imagehub._asr_group_keepalive("lease-ttl", 1, ev)
    assert ev.t is not None
    assert 5.0 <= ev.t <= 15.0
