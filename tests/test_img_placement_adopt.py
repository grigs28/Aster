"""0.39.83 Task8：IMG/VID 节点 adopt、真实用卡、queue_sched 语义与单驻留心跳。

只跑聚焦：真实 queue_sched 调度器 + mock 外部副作用（中心 adopt/服务进程），
不触达生产、不启动真实模型服务。
"""

import copy
import json
import os
import tempfile
import threading
import time
import urllib.error
from unittest import mock

import pytest

TMP = tempfile.mkdtemp(prefix="imagehub-img-placement-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import app as imagehub  # noqa: E402
import placement  # noqa: E402
import queue_sched  # noqa: E402
from starlette.requests import Request  # noqa: E402


def _request(headers, path="/v1/images/generations", method="POST"):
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


def _group_id(domain, model, gpus):
    return placement.make_group_id(domain, model, list(gpus))


def _headers(domain="IMG", model="zimage", gpus=(0,), workers=1, mem=0,
             placement_id="plc_task8", request_id="req-1", attempt_id="att-1",
             group_id=None):
    return {
        "X-Aster-Placement-Id": placement_id,
        "X-Aster-Request-Id": request_id,
        "X-Aster-Attempt-Id": attempt_id,
        "X-Aster-Model": model,
        "X-Aster-Group-Id": group_id or _group_id(domain, model, gpus),
        "X-Aster-Gpus": json.dumps(list(gpus)),
        "X-Aster-Workers": str(workers),
        "X-Aster-Mem-Budget-Mb": str(mem),
    }


def _adopt_response(domain="IMG", model="zimage", gpus=(0,), workers=1, mem=0,
                    lease_id="lease-img-a", epoch=1, group_id=None):
    return {
        "ok": True, "lease_id": lease_id, "epoch": epoch,
        "server_id": "srv-img", "domain": domain, "model": model,
        "group_id": group_id or _group_id(domain, model, list(gpus)),
        "gpus": sorted(gpus), "workers": workers,
        "mem_budget_mb": mem, "expires_at": time.time() + 1800,
    }


def _not_admitted(exc):
    return imagehub._tts_not_admitted_body(exc)


def _configure_model(monkeypatch, model, gpus, workers_map=None, workers=1,
                     cards=1, concurrency=None, enabled=True):
    row = {"enabled": enabled, "gpus": list(gpus), "workers": workers,
           "cards": cards}
    if concurrency is not None:
        row["concurrency"] = concurrency
    if workers_map is not None:
        row["workers_map"] = {str(k): int(v) for k, v in workers_map.items()}
    img_models = dict(imagehub._settings.get("img_models") or {})
    img_models[model] = row
    monkeypatch.setitem(imagehub._settings, "img_models", img_models)
    local_domains = dict(imagehub._settings.get("local_domains") or {})
    local_domains["IMG"] = True
    local_domains["VID"] = True
    monkeypatch.setitem(imagehub._settings, "local_domains", local_domains)


class _Center:
    """假的中心租约/对象接口：记录路径；acquire 一律视为违规。"""

    def __init__(self, adopt=None, *, release_error=None):
        self.adopt = adopt if adopt is not None else _adopt_response()
        self.release_error = release_error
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
            return copy.deepcopy(self.adopt)
        if path.endswith("/release") or path.endswith("/renew"):
            if self.release_error is not None:
                raise self.release_error
            return {"ok": True}
        if path.endswith("/objects/register") or path.endswith(
                "/objects/report"):
            out = []
            for idx, obj in enumerate(payload.get("objects") or []):
                out.append({"kind": obj["kind"], "local_id": obj["local_id"],
                            "object_id": "obj_%032x" % (idx + 1),
                            "url": "/api/objects/obj_%032x/content" % (idx + 1)})
            return {"ok": True, "objects": out}
        raise AssertionError(path)

    def paths(self):
        with self.lock:
            return [p for p, _ in self.calls]


def _patch_center(monkeypatch, center):
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)


@pytest.fixture(autouse=True)
def img_env(monkeypatch):
    old_role = imagehub.APP_ROLE
    old_settings = copy.deepcopy(imagehub._settings)
    old_state = copy.deepcopy(imagehub._state)
    old_sched = imagehub._sched
    old_comfy = copy.deepcopy(imagehub._comfy_state)
    old_groups = copy.deepcopy(imagehub._IMG_GROUPS)
    old_svc_gpus = copy.deepcopy(imagehub._SERVICE_GPUS)
    imagehub.APP_ROLE = "node"
    imagehub._sched = None
    with imagehub._cond:
        imagehub._state.update({"loaded": None, "comfy_loaded": None,
                                "active": 0, "switching": False,
                                "target": None, "image_pending": 0})
    imagehub._comfy_state.clear()
    imagehub._comfy_state.update({"model": None, "confirmed_model": None})
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS.clear()
    imagehub._SERVICE_GPUS.clear()
    monkeypatch.setattr(imagehub, "_img_group_start_renewer",
                        lambda entry: None)

    def _sync_release_retry(entry):
        # 测试里把后台释放线程改成同步执行，断言可确定性观察到中心 release
        if isinstance(entry, dict):
            imagehub._img_group_release_current(
                entry["id"], int(entry.get("epoch") or 0))

    monkeypatch.setattr(imagehub, "_img_group_start_release_retry",
                        _sync_release_retry)
    yield
    imagehub.APP_ROLE = old_role
    imagehub._sched = old_sched
    imagehub._settings.clear()
    imagehub._settings.update(old_settings)
    with imagehub._cond:
        imagehub._state.clear()
        imagehub._state.update(old_state)
    imagehub._comfy_state.clear()
    imagehub._comfy_state.update(old_comfy)
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS.clear()
        imagehub._IMG_GROUPS.update(old_groups)
    imagehub._SERVICE_GPUS.clear()
    imagehub._SERVICE_GPUS.update(old_svc_gpus)
    imagehub._img_placement_tls_clear()


# ---------------------------------------------------------------------------
# RED 组 1：中心选择模型和组后节点 adopt，不二次 acquire；shape mismatch 未执行拒绝
# ---------------------------------------------------------------------------

def test_adopt_only_never_acquires_default(monkeypatch):
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(_request(_headers()), "IMG", "zimage")
    assert ctx is not None
    assert ctx["lease_id"] == "lease-img-a"
    assert ctx["epoch"] == 1
    assert ctx["domain"] == "IMG"
    assert center.paths() == ["/api/cluster/lease/adopt"]
    payload = center.calls[0][1]
    assert payload == {
        "placement_id": "plc_task8", "request_id": "req-1",
        "attempt_id": "att-1", "domain": "IMG", "model": "zimage",
        "group_id": _group_id("IMG", "zimage", [0]), "gpus": [0],
        "workers": 1, "mem_budget_mb": 0,
    }
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None
    assert entry["users"] == 1
    assert entry["resident"] is False


def test_shape_mismatch_rejected_before_adopt_and_execution(monkeypatch):
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    # 配置只有 GPU0 单卡组；placement 声称 GPU1 → 形状不符
    with pytest.raises(imagehub.PlacementNotAdmitted) as ei:
        imagehub._img_adopt_placement(
            _request(_headers(gpus=(1,))), "IMG", "zimage")
    exc = ei.value
    assert exc.status_code == 400
    assert _not_admitted(exc) == {"error": "not_admitted", "executed": False,
                                  "placement_id": "plc_task8"}
    assert center.calls == []
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_multi_card_group_requires_matching_cards_config(monkeypatch):
    _configure_model(monkeypatch, "qwen", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=2)
    center = _Center(adopt=_adopt_response(model="qwen", gpus=(0, 1),
                                           workers=2))
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(model="qwen", gpus=(0, 1), workers=2)), "IMG",
        "qwen")
    assert ctx is not None
    assert ctx["gpus"] == [0, 1]
    # cards=2 配置下不存在单卡组：单卡 placement 必须被拒
    center2 = _Center()
    _patch_center(monkeypatch, center2)
    with pytest.raises(imagehub.PlacementNotAdmitted) as ei:
        imagehub._img_adopt_placement(
            _request(_headers(model="qwen", gpus=(0,), workers=1)), "IMG",
            "qwen")
    assert ei.value.status_code == 400
    assert center2.calls == []


def test_model_header_mismatch_request_model_rejected(monkeypatch):
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    with pytest.raises(imagehub.PlacementNotAdmitted) as ei:
        imagehub._img_adopt_placement(_request(_headers()), "IMG", "qwen")
    assert ei.value.status_code == 400
    assert center.calls == []


def test_disabled_model_or_domain_not_admitted(monkeypatch):
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1, enabled=False)
    center = _Center()
    _patch_center(monkeypatch, center)
    with pytest.raises(imagehub.PlacementNotAdmitted):
        imagehub._img_adopt_placement(_request(_headers()), "IMG", "zimage")
    assert center.calls == []


def test_adopt_http_4xx_maps_to_not_admitted_without_execution(monkeypatch):
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    err = urllib.error.HTTPError(
        "https://center/api/cluster/lease/adopt", 410, "gone", {}, None)
    center = _Center(adopt=err)
    _patch_center(monkeypatch, center)
    with pytest.raises(imagehub.PlacementNotAdmitted) as ei:
        imagehub._img_adopt_placement(_request(_headers()), "IMG", "zimage")
    assert ei.value.status_code == 400   # 404/409/410 → 400，不透传
    assert center.paths() == ["/api/cluster/lease/adopt"]
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_adopt_network_error_is_plain_503_not_not_admitted(monkeypatch):
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center(adopt=TimeoutError("center timeout"))
    _patch_center(monkeypatch, center)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._img_adopt_placement(_request(_headers()), "IMG", "zimage")
    assert ei.value.status_code == 503
    assert not isinstance(ei.value, imagehub.PlacementNotAdmitted)


def test_legacy_request_without_header_untouched(monkeypatch):
    center = _Center()
    _patch_center(monkeypatch, center)
    assert imagehub._img_adopt_placement(_request({}), "IMG", "zimage") is None
    assert imagehub._img_placement_current() is None
    assert center.calls == []
    assert imagehub._IMG_GROUPS == {}


def test_v1_generate_with_placement_adopts_and_never_acquires(monkeypatch):
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)
    seen = {}

    def run_model(model_key, prompt, width, height, seed, backend=None):
        seen["ctx"] = imagehub._img_placement_current()
        with open(os.path.join(imagehub.OUTPUT_DIR, "hub_zimage_x.png"), "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\nfake")
        return {"model": model_key, "status": "ok", "image": "hub_zimage_x.png",
                "duration": 1.0, "size": f"{width}x{height}", "seed": seed}

    monkeypatch.setattr(imagehub, "run_model", run_model)
    monkeypatch.setattr(imagehub, "_api_temp_add", lambda _p: None)
    monkeypatch.setattr(imagehub, "_api_authed", lambda *_a, **_k: True)
    from fastapi.testclient import TestClient
    client = TestClient(imagehub.app)
    r = client.post("/v1/images/generations",
                    json={"prompt": "t", "model": "auto"},
                    headers=_headers())
    assert r.status_code == 200, r.text
    assert center.paths()[0] == "/api/cluster/lease/adopt"
    assert not any(p.endswith("/acquire") for p in center.paths())
    assert seen["ctx"]["lease_id"] == "lease-img-a"
    # 请求结束：非驻留引用释放整组（不按请求释放驻留组，但此处未绑定服务）
    assert imagehub._img_placement_current() is None


def test_v1_generate_validation_error_before_adopt_is_not_admitted(monkeypatch):
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    from fastapi.testclient import TestClient
    client = TestClient(imagehub.app)
    r = client.post("/v1/images/generations",
                    json={"prompt": "t", "model": "no-such-model"},
                    headers=_headers())
    assert r.status_code == 400
    assert r.json() == {"error": "not_admitted", "executed": False,
                        "placement_id": "plc_task8"}
    assert center.calls == []


def test_v1_generate_failure_after_adopt_is_not_wrapped_as_not_admitted(
        monkeypatch):
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)
    monkeypatch.setattr(imagehub, "_api_authed", lambda *_a, **_k: True)

    def run_model(*_a, **_k):
        raise imagehub.HTTPException(500, "生成失败")

    monkeypatch.setattr(imagehub, "run_model", run_model)
    from fastapi.testclient import TestClient
    client = TestClient(imagehub.app)
    r = client.post("/v1/images/generations",
                    json={"prompt": "t", "model": "zimage"},
                    headers=_headers())
    assert r.status_code == 500
    assert r.json() != {"error": "not_admitted", "executed": False,
                        "placement_id": "plc_task8"}
    assert center.paths()[0] == "/api/cluster/lease/adopt"
    # adopt 成功后请求结束：未驻留 → 释放整组租约
    assert "/api/cluster/lease/release" in center.paths()


def test_compare_and_design_async_reject_placement(monkeypatch):
    monkeypatch.setattr(imagehub, "_api_authed", lambda *_a, **_k: True)
    from fastapi.testclient import TestClient
    client = TestClient(imagehub.app)
    r = client.post("/api/compare", json={"prompt": "t", "models": ["zimage"]},
                    headers=_headers())
    assert r.status_code == 400
    assert r.json()["error"] == "not_admitted"
    assert r.json()["executed"] is False
    r2 = client.post("/v1/design/async",
                     json={"prompt": "t", "control_image": "x"},
                     headers=_headers(model="qwen"))
    assert r2.status_code == 400
    assert r2.json()["error"] == "not_admitted"


def test_video_generation_adopts_with_handoff_to_worker(monkeypatch):
    _configure_model(monkeypatch, "h3v", [0], {"0": 1}, 1)
    center = _Center(adopt=_adopt_response(domain="VID", model="h3v"))
    _patch_center(monkeypatch, center)
    monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)
    monkeypatch.setattr(imagehub, "_video_worker", lambda *_a, **_k: None)
    monkeypatch.setattr(imagehub, "_api_authed", lambda *_a, **_k: True)
    from fastapi.testclient import TestClient
    client = TestClient(imagehub.app)
    r = client.post("/api/video/generations",
                    json={"prompt": "t", "model": "tela"},
                    headers=_headers(domain="VID", model="h3v"))
    assert r.status_code == 200, r.text
    assert center.paths() == ["/api/cluster/lease/adopt"]
    jid = r.json()["id"]
    with imagehub._VIDEO_JOBS_LOCK:
        job = dict(imagehub._VIDEO_JOBS[jid])
    assert job["placement"]["lease_id"] == "lease-img-a"
    # 请求线程不释放：租约引用移交给 worker 线程
    assert "/api/cluster/lease/release" not in center.paths()
    assert imagehub._img_placement_current() is None
    with imagehub._VIDEO_JOBS_LOCK:
        imagehub._VIDEO_JOBS.pop(jid, None)
    imagehub._img_group_release_ref("lease-img-a")
    assert "/api/cluster/lease/release" in center.paths()

