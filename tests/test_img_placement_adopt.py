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
from fastapi.testclient import TestClient  # noqa: E402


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
    return placement.make_group_id(domain, list(gpus))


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


_REAL_CONTAINERS_STOPPED = imagehub._img_containers_stopped
_REAL_IMG_GROUP_START_RENEWER = imagehub._img_group_start_renewer
_REAL_IMG_GROUP_START_RELEASE_RETRY = imagehub._img_group_start_release_retry


def _use_real_group_threads(monkeypatch):
    """恢复真实 keepalive / 释放重试后台线程路径（不依赖同步/置空 mock）。"""
    monkeypatch.setattr(imagehub, "_img_group_start_renewer",
                        _REAL_IMG_GROUP_START_RENEWER)
    monkeypatch.setattr(imagehub, "_img_group_start_release_retry",
                        _REAL_IMG_GROUP_START_RELEASE_RETRY)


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


def _shutdown_img_group_threads():
    """停止并回收测试遗留的 keepalive/释放重试线程，避免跨用例污染。"""
    events = []
    threads = []
    with imagehub._IMG_GROUPS_LOCK:
        events.extend(list(imagehub._IMG_GROUP_STOP.values()))
        for item in imagehub._IMG_GROUP_THREADS.values():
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
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUP_STOP.clear()
        imagehub._IMG_GROUP_THREADS.clear()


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

    def __init__(self, adopt=None, *, release_error=None, lease_for=None):
        # adopt=None：按 adopt 请求体回显形状（模拟中心幂等授予；默认 lease-img-a:1，
        # 可用 lease_for(payload) 按组给出不同 lease_id）
        self.adopt = adopt
        self.release_error = release_error
        self.lease_for = lease_for or (lambda _p: "lease-img-a")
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
                return {"ok": True,
                        "lease_id": self.lease_for(payload), "epoch": 1,
                        "server_id": "srv-img", "domain": payload["domain"],
                        "model": payload["model"],
                        "group_id": payload["group_id"],
                        "gpus": list(payload["gpus"]),
                        "workers": payload["workers"],
                        "mem_budget_mb": payload["mem_budget_mb"],
                        "expires_at": time.time() + 1800}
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
    old_svc_instances = copy.deepcopy(
        getattr(imagehub, "_SVC_INSTANCES", {}) or {})
    old_svc_stop_gen = dict(getattr(imagehub, "_IMG_SVC_STOP_GEN", {}) or {})
    old_svc_store = getattr(imagehub, "_SVC_INSTANCE_STORE", None)
    test_svc_store = os.path.join(
        TMP, f"svc_instances_{os.getpid()}_{time.time_ns()}.json")
    try:
        os.remove(test_svc_store)
    except OSError:
        pass
    if hasattr(imagehub, "_SVC_INSTANCE_STORE"):
        monkeypatch.setattr(imagehub, "_SVC_INSTANCE_STORE", test_svc_store)
    with imagehub._VIDEO_JOBS_LOCK:
        old_video_jobs = dict(imagehub._VIDEO_JOBS)
    _shutdown_img_group_threads()
    # 测试隔离：清掉前序用例可能遗留的 img_models/model_enabled 配置，
    # 避免域级配置收敛看到未参与本用例的启用模型。
    imagehub._settings["img_models"] = {}
    imagehub._settings["model_enabled"] = {}
    imagehub.APP_ROLE = "node"
    imagehub._sched = None
    with imagehub._cond:
        imagehub._state.update({"loaded": None, "comfy_loaded": None,
                                "active": 0, "switching": False,
                                "target": None, "image_pending": 0,
                                "inst_active": {}, "inst_loading": {},
                                "inst_loaded": {}})
    imagehub._comfy_state.clear()
    imagehub._comfy_state.update({"model": None, "confirmed_model": None})
    imagehub._IMG_COMFY_STOPPED_CACHE["ts"] = 0.0
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS.clear()
    imagehub._IMG_STOPPING_SVCS.clear()
    with imagehub._IMG_SVC_STARTING_LOCK:
        imagehub._IMG_SVC_STARTING.clear()
    imagehub._SERVICE_GPUS.clear()
    if hasattr(imagehub, "_SVC_INSTANCES"):
        with imagehub._SVC_INSTANCES_LOCK:
            imagehub._SVC_INSTANCES.clear()
    if hasattr(imagehub, "_IMG_SVC_STOP_GEN"):
        imagehub._IMG_SVC_STOP_GEN.clear()
    monkeypatch.setattr(imagehub, "_img_group_start_renewer",
                        lambda entry: None)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    monkeypatch.setattr(imagehub, "_img_containers_stopped", lambda _c: True)

    def _sync_release_retry(entry):
        # 测试里把后台释放线程改成同步执行，断言可确定性观察到中心 release；
        # 与真实重试循环一致：先执行释放停止步骤（仅 idle/配置变更原因生效），
        # 再做卸载核验与中心整组释放。
        if isinstance(entry, dict):
            lid = entry["id"]
            ep = int(entry.get("epoch") or 0)
            status = imagehub._img_group_release_stop_step(
                lid, ep, imagehub._img_group_key(entry))
            if status in (imagehub._IMG_STOP_OK,
                          imagehub._IMG_STOP_ALREADY,
                          imagehub._IMG_STOP_NOT_APPLICABLE):
                imagehub._img_group_release_current(lid, ep)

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
    imagehub._IMG_COMFY_STOPPED_CACHE["ts"] = 0.0
    _shutdown_img_group_threads()
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS.clear()
        imagehub._IMG_GROUPS.update(old_groups)
    imagehub._IMG_STOPPING_SVCS.clear()
    with imagehub._IMG_SVC_STARTING_LOCK:
        imagehub._IMG_SVC_STARTING.clear()
    imagehub._SERVICE_GPUS.clear()
    imagehub._SERVICE_GPUS.update(old_svc_gpus)
    if hasattr(imagehub, "_SVC_INSTANCES"):
        with imagehub._SVC_INSTANCES_LOCK:
            imagehub._SVC_INSTANCES.clear()
            imagehub._SVC_INSTANCES.update(old_svc_instances)
    if old_svc_store is not None:
        try:
            os.remove(test_svc_store)
        except OSError:
            pass
    if hasattr(imagehub, "_IMG_SVC_STOP_GEN"):
        imagehub._IMG_SVC_STOP_GEN.clear()
        imagehub._IMG_SVC_STOP_GEN.update(old_svc_stop_gen)
    with imagehub._VIDEO_JOBS_LOCK:
        imagehub._VIDEO_JOBS.clear()
        imagehub._VIDEO_JOBS.update(old_video_jobs)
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
    """I4 新契约：adopt 前确定性认证/校验错误保留原状态码与 detail，
    不转 not_admitted、不换组、不触达中心。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    from fastapi.testclient import TestClient
    client = TestClient(imagehub.app)
    # (a) 无认证：原 401 认证错误
    r = client.post("/v1/images/generations",
                    json={"prompt": "t", "model": "no-such-model"},
                    headers=_headers())
    assert r.status_code == 401, r.text
    assert "detail" in r.json()
    assert "placement_id" not in r.json()
    assert r.json().get("error") != "not_admitted"
    assert center.calls == []
    # (b) 已认证 + 非法模型：原 400 校验 detail（非 not_admitted 契约体）
    monkeypatch.setattr(imagehub, "_api_authed", lambda *_a, **_k: True)
    r = client.post("/v1/images/generations",
                    json={"prompt": "t", "model": "no-such-model"},
                    headers=_headers())
    assert r.status_code == 400, r.text
    assert "detail" in r.json()
    assert "no-such-model" in str(r.json()["detail"])
    assert "placement_id" not in r.json()
    assert r.json().get("error") != "not_admitted"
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
    assert center.paths() == ["/api/cluster/lease/adopt",
                              "/api/cluster/objects/register"]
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


# ---------------------------------------------------------------------------
# RED 组 2：现有 queue_sched 同模型插队/不抢占保持；单卡/多卡组与真实服务用卡一致
# ---------------------------------------------------------------------------

import contextlib  # noqa: E402


def _adopt_ctx(monkeypatch, model, gpus, workers=1, domain="IMG",
               backend="direct", placement_id="plc_a", cards=1, center=None):
    """配置模型 + 假中心 adopt，返回 (ctx, center)。"""
    _configure_model(monkeypatch, model, gpus,
                     {str(g): 1 for g in gpus}, workers, cards=cards)
    if center is None:
        center = _Center()          # 回显模式：按 adopt 请求体返回匹配形状
    _patch_center(monkeypatch, center)
    hdr = _headers(domain=domain, model=model, gpus=gpus, workers=workers,
                   placement_id=placement_id,
                   request_id="req-" + placement_id,
                   attempt_id="att-" + placement_id)
    ctx = imagehub._img_adopt_placement(_request(hdr), domain, model,
                                         backend=backend)
    imagehub._img_placement_tls_clear()   # 与 guard/finally 一致：不残留线程上下文
    return ctx, center


def test_queue_sched_group_targets_parallel_and_same_group_serialized(
        monkeypatch):
    """placement 组目标（direct:model:gid）不同组并行；同组按容量排队不抢占。"""
    _configure_model(monkeypatch, "zimage", [0, 1], {"0": 1, "1": 1}, 2)
    _configure_model(monkeypatch, "qwen", [1], {"1": 1}, 1)
    center = _Center(lease_for=lambda p: "lease-" + p["model"] + "-"
                     + "-".join(str(g) for g in p["gpus"]))
    tz0 = "direct:zimage:" + _group_id("IMG", "zimage", [0])
    tz1 = "direct:zimage:" + _group_id("IMG", "zimage", [1])
    tq = "direct:qwen:" + _group_id("IMG", "qwen", [1])
    ctx_a, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_a",
                               center=center)
    ctx_b, center = _adopt_ctx(monkeypatch, "qwen", [1], placement_id="plc_b",
                               center=center)
    ctx_c, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_c",
                               center=center)
    sched = queue_sched.Scheduler(
        limit_fn=lambda: 50, timeout_fn=lambda _t: 30.0,
        debounce_fn=lambda: 0.0, hot_fn=imagehub._hot_target,
        concurrency_fn=imagehub._target_concurrency,
        gpu_set_fn=imagehub._target_gpu_set)
    monkeypatch.setattr(imagehub, "_sched", sched)
    monkeypatch.setattr(imagehub, "_svc_alive_cached", lambda _k: True)
    monkeypatch.setattr(imagehub, "_image_session",
                        lambda: contextlib.nullcontext())
    order = []
    gate = threading.Event()
    a_done = threading.Event()

    def run_impl(model_key, prompt, width, height, seed, backend=None):
        order.append(model_key)
        if prompt == "block":
            gate.wait(10)
            a_done.set()
        return {"model": model_key, "status": "ok",
                "image": f"hub_{model_key}.png", "duration": 0.1,
                "size": "64x64", "seed": seed}

    monkeypatch.setattr(imagehub, "_run_model_impl", run_impl)

    def call(ctx, prompt):
        with imagehub._img_placement_scope(ctx):
            return imagehub.run_model(
                ctx["model"], prompt, 64, 64, 1, backend="direct")

    ta = threading.Thread(target=call, args=(ctx_a, "block"))
    tb = threading.Thread(target=call, args=(ctx_b, "b"))
    tc = threading.Thread(target=call, args=(ctx_c, "c"))
    try:
        with imagehub._img_placement_scope(ctx_a):
            assert imagehub._target_for("zimage", "direct") == tz0
        ta.start()
        deadline = time.time() + 5
        while not order and time.time() < deadline:
            time.sleep(0.01)
        assert order == ["zimage"]           # A 在途
        tb.start()
        tc.start()
        deadline = time.time() + 5
        while "qwen" not in order and time.time() < deadline:
            time.sleep(0.01)
        # 不同组目标（qwen GPU1）与 A 并行执行；同组 C（zimage GPU0）排队
        assert order[0] == "zimage" and "qwen" in order[1:]
        assert order.count("zimage") == 1
        with sched._lock:
            waiting = {t.target for q in sched._queues.values() for t in q}
        assert waiting == {tz0}
        assert imagehub._target_concurrency(tz1) == 1
        assert imagehub._target_concurrency(tq) == 1
    finally:
        gate.set()
        ta.join(10); tc.join(10); tb.join(10)
        sched.stop()
    assert order.count("zimage") == 2
    assert order.count("qwen") == 1
    assert a_done.is_set()
    assert not any(p.endswith("/acquire") for p in center.paths())


def _start_service_capturing(monkeypatch, svc_key):
    """与 test_cluster_config_node 相同的 mock 方式启动服务，捕获 Popen 的 env。"""
    calls = [0]

    def alive(_key):
        calls[0] += 1
        if calls[0] == 1:
            return False
        return True

    capture = {}
    proc = mock.Mock(pid=4321)
    proc.poll.return_value = None

    def popen(cmd, cwd=None, env=None, **_kw):
        capture["env"] = dict(env or {})
        capture["cmd"] = list(cmd)
        return proc

    with mock.patch.object(imagehub, "svc_alive", side_effect=alive), \
            mock.patch.object(imagehub.subprocess, "Popen", side_effect=popen), \
            mock.patch.object(imagehub, "_pid_on_port_strict", return_value=4321), \
            mock.patch.object(imagehub, "_proc_state_starttime",
                              return_value=("S", "100")), \
            mock.patch.object(imagehub, "_proc_start_epoch",
                              side_effect=lambda *_a: imagehub.time.time()), \
            mock.patch.object(imagehub, "_k6_verify_or_stop"), \
            mock.patch.object(imagehub, "_svc_health_set"), \
            mock.patch.object(imagehub.time, "sleep"), \
            mock.patch.object(imagehub.subprocess, "run",
                              return_value=mock.Mock(returncode=0,
                                                     stdout="20000\n")), \
            mock.patch("builtins.open", side_effect=_open_with_proc_stat):
        assert imagehub.start_service(svc_key, timeout=1)
    return capture


def _open_with_proc_stat(path, *args, **kwargs):
    """h3 的 _proc_relation 直读 /proc/<pid>/stat；其余文件交给 mock_open。"""
    if isinstance(path, str) and path.startswith("/proc/4321/stat"):
        return mock.mock_open(
            read_data=b"4321 (sd-server) S 1 4321 4321 0")()
    if path == "/proc/stat":
        return mock.mock_open(read_data="cpu  1 0 1 1 0 0 1 0 0 0\nbtime 1000\n")()
    return mock.mock_open()()


def _env_gpus(env):
    if "TELA_GPU" in env:
        return [int(env["TELA_GPU"])]
    if "RAYLIGHT_GPUS" in env:
        return [int(x) for x in env["RAYLIGHT_GPUS"].split(",")]
    return [int(x) for x in env["CUDA_VISIBLE_DEVICES"].split(",")]


def test_start_service_uses_placement_group_gpus_single_and_multi(monkeypatch):
    center = _Center(lease_for=lambda p: "lease-" + p["group_id"][-6:])
    # cards=1：单卡组 [0]，服务只在该卡启动并关闭分卡模式
    ctx1, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_1",
                              center=center)
    assert ctx1["plan"] == {"svc": "zimage", "pool": False, "gpus": [0],
                            "slots": []}
    with imagehub._img_placement_scope(ctx1):
        cap = _start_service_capturing(monkeypatch, "zimage")
    assert cap["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert cap["env"]["ZIMAGE_BALANCED"] == "0"
    assert imagehub._SERVICE_GPUS["zimage"] == [0]
    # cards=2：双卡整组 [0,1]
    _configure_model(monkeypatch, "zimage", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=2)
    ctx2, center = _adopt_ctx(monkeypatch, "zimage", [0, 1], workers=2,
                              placement_id="plc_2", cards=2, center=center)
    with imagehub._img_placement_scope(ctx2):
        cap = _start_service_capturing(monkeypatch, "zimage")
    assert cap["env"]["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert cap["env"]["ZIMAGE_BALANCED"] == "1"
    assert imagehub._SERVICE_GPUS["zimage"] == [0, 1]
    # legacy（无 placement 上下文）：沿用配置卡，行为不变
    cap = _start_service_capturing(monkeypatch, "zimage")
    assert cap["env"]["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert cap["env"]["ZIMAGE_BALANCED"] == "1"
    assert not any(p.endswith("/acquire") for p in center.paths())


def test_real_service_gpus_match_start_service_env_for_every_backend(monkeypatch):
    """`_img_svc_real_gpus` 必须与 start_service 实际传给进程的卡一致（所有后端）。"""
    cases = [
        ("qwen", "qwen", [0, 1]),
        ("zimage", "zimage", [0]),
        ("moss", "moss", [1]),
        ("edit", "edit", [0, 1]),
        ("h3", "h3", [0, 1]),
        ("h3t", "h3t", [1]),
        ("h3v", "h3v", [0, 1]),
        ("h3v2", "h3v", [0, 1]),
        ("h3ray", "h3ray", [0, 1]),
        ("k6", "k6", [0, 1, 2]),
        ("k6b", "k6", [0, 1, 2]),
        ("k6c", "k6", [0, 1, 2]),
    ]
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    for svc_key, cfg_model, gpus in cases:
        with mock.patch.object(imagehub, "_SERVICE_GPUS", {}):
            img_models = dict(imagehub._settings.get("img_models") or {})
            img_models[cfg_model] = {"gpus": list(gpus),
                                     "workers_map": {str(g): 1 for g in gpus},
                                     "workers": len(gpus), "cards": 1}
            monkeypatch.setitem(imagehub._settings, "img_models", img_models)
            cap = _start_service_capturing(monkeypatch, svc_key)
            expected = _env_gpus(cap["env"])
            assert imagehub._img_svc_real_gpus(svc_key) == expected, svc_key
            assert imagehub._SERVICE_GPUS.get(svc_key) == expected, svc_key
    # 无配置时回退服务默认 env
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    assert imagehub._img_svc_real_gpus("qwen") == [0, 1]
    assert imagehub._img_svc_real_gpus("k6") == [1]
    assert imagehub._img_svc_real_gpus("h3v") == [1]


def test_pool_slot_is_selected_by_placement_gpu(monkeypatch):
    """实例池模型：placement 组卡决定使用哪个实例槽，账本组卡=真实服务卡。"""
    for model, gpus, want_svc in (("h3v", (1,), "h3v2"), ("h3v", (0,), "h3v"),
                                  ("k6", (1,), "k6b"), ("k6", (0,), "k6")):
        with mock.patch.object(imagehub, "_SERVICE_GPUS", {}):
            monkeypatch.setitem(imagehub._settings, "img_models", {})
            # 模型配置两张卡 → 每卡一个实例槽；placement 只选其中一张卡的组
            _configure_model(monkeypatch, model, [0, 1], {"0": 1, "1": 1}, 2)
            center = _Center(lease_for=lambda p: "lease-" + p["model"]
                             + "-" + str(p["gpus"][0]))
            _patch_center(monkeypatch, center)
            hdr = _headers(domain="VID", model=model, gpus=gpus,
                           placement_id="plc_" + want_svc,
                           request_id="req-" + want_svc,
                           attempt_id="att-" + want_svc)
            ctx = imagehub._img_adopt_placement(
                _request(hdr, path="/api/video/generations"), "VID", model,
                backend="direct")
            assert ctx["plan"]["pool"] is True
            assert ctx["plan"]["slots"] == [want_svc], (model, gpus, ctx["plan"])
            started = []

            def _start(k, timeout=600):
                started.append(k)
                imagehub._SERVICE_GPUS[k] = list(gpus)
                return True

            monkeypatch.setattr(imagehub, "start_service", _start)
            monkeypatch.setattr(imagehub, "svc_alive",
                                lambda _k, timeout=2: True)
            monkeypatch.setattr(imagehub, "stop_service", lambda _k: None)
            monkeypatch.setattr(imagehub, "_stop_comfy", lambda: None)
            monkeypatch.setattr(imagehub, "_admit",
                                lambda *_a, **_k: contextlib.nullcontext())
            monkeypatch.setattr(imagehub, "_image_session",
                                lambda: contextlib.nullcontext())

            def http_post(*_a, **_k):
                raise RuntimeError("stop after slot selection")

            monkeypatch.setattr(imagehub, "http_post", http_post)
            monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)
            monkeypatch.setattr(imagehub, "_k6_loopback_ok", lambda _p: True)
            monkeypatch.setattr(imagehub, "_k6_proc_ok", lambda *_a: True)
            monkeypatch.setattr(imagehub, "_k6_health_ok", lambda _p: True)
            with imagehub._img_placement_scope(ctx):
                imagehub._video_worker_http("job1", mock.Mock(), model)
            assert started == [want_svc], (model, gpus, started)
            entry = imagehub._img_group_snapshot("lease-" + model + "-"
                                                 + str(gpus[0]))
            assert entry is not None and entry["svc"] == want_svc
            assert entry["resident"] is True
            imagehub._img_group_release_ref(entry["id"])
            # 隔离本循环用例的租约账本（假 stop 不会真正停服，旧组仍标记
            # releasing；域级同卡停止窗口按新契约应拒绝后续跨模型 adopt）
            with imagehub._IMG_GROUPS_LOCK:
                imagehub._IMG_GROUPS.clear()
    # 非单卡组对实例池模型必须被拒
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    center = _Center()
    with pytest.raises(imagehub.PlacementNotAdmitted):
        _adopt_ctx(monkeypatch, "h3v", [0, 1], workers=2, cards=2,
                   domain="VID", center=center)
    assert center.calls == []


def _acquire_mocks(monkeypatch, started, stopped):
    monkeypatch.setattr(imagehub, "_cluster_config_refresh", lambda: None)
    monkeypatch.setattr(imagehub, "_asr_release_for_image", lambda: None)
    monkeypatch.setattr(imagehub, "_save_state", lambda *_a: None)

    def _start(k, timeout=600):
        started.append(k)
        # 与真实 start_service 一致：记录实例实际用卡（placement 组卡 / legacy 配置卡）
        c = imagehub._img_placement_current()
        imagehub._SERVICE_GPUS[k] = list(c["gpus"]) if c else [0]
        return True

    monkeypatch.setattr(imagehub, "start_service", _start)
    monkeypatch.setattr(imagehub, "stop_service", lambda k: stopped.append(k))
    monkeypatch.setattr(imagehub, "_svc_alive_cached", lambda _k: True)
    monkeypatch.setattr(imagehub, "svc_alive",
                        lambda _k, timeout=2: True)
    monkeypatch.setitem(imagehub._settings, "gate", False)


def test_acquire_model_restarts_on_group_gpus_when_resident_gpus_differ(
        monkeypatch):
    """驻留服务卡与 placement 组卡不一致时不得复用：在组卡上重启（等在途归零）。"""
    center = _Center()
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [1], placement_id="plc_r")
    with imagehub._cond:
        imagehub._state["loaded"] = "zimage"
        imagehub._state["active"] = 0
    imagehub._SERVICE_GPUS["zimage"] = [0]
    started, stopped = [], []
    _acquire_mocks(monkeypatch, started, stopped)
    with imagehub._img_placement_scope(ctx):
        imagehub.acquire_model("zimage")
    assert started == ["zimage"]
    assert stopped and stopped[-1] == "zimage"   # 先停旧卡实例，再按组卡重启
    with imagehub._cond:
        assert imagehub._state["loaded"] == "zimage"
        assert imagehub._state["active"] == 1
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["resident"] is True and entry["svc"] == "zimage"
    imagehub.release_model()
    # legacy（无上下文）：同模型驻留直接复用，不重启
    started.clear()
    imagehub.acquire_model("zimage")
    assert started == []
    imagehub.release_model()


def test_acquire_model_reuses_when_resident_gpus_match_group(monkeypatch):
    center = _Center()
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_m")
    with imagehub._cond:
        imagehub._state["loaded"] = "zimage"
        imagehub._state["active"] = 0
    imagehub._SERVICE_GPUS["zimage"] = [0]
    started, stopped = [], []
    _acquire_mocks(monkeypatch, started, stopped)
    with imagehub._img_placement_scope(ctx):
        imagehub.acquire_model("zimage")
    assert started == []
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["resident"] is True and entry["svc"] == "zimage"


def test_stop_service_releases_bound_lease_after_unload(monkeypatch):
    real_stop_service = imagehub.stop_service
    center = _Center()
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_s")
    started, stopped = [], []
    _acquire_mocks(monkeypatch, started, stopped)
    with imagehub._img_placement_scope(ctx):
        imagehub.acquire_model("zimage")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["resident"] is True and entry["users"] == 1
    # 服务停止把驻留组标为待释放；请求仍在途（users=1）时不提前释放
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: False)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    real_stop_service("zimage")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["releasing"] is True
    assert entry["release_pending"] is True
    assert "/api/cluster/lease/release" not in center.paths()
    # 请求结束（users 1->0）后核验卸载结果并整组 release
    imagehub.release_model()
    imagehub._img_group_release_ref("lease-img-a")
    releases = [p for p, b in center.calls if p.endswith("/release")]
    assert len(releases) == 1
    payload = [b for p, b in center.calls if p.endswith("/release")][0]
    assert payload == {"lease_id": "lease-img-a", "epoch": 1, "domain": "IMG"}
    assert imagehub._img_group_snapshot("lease-img-a") is None
    assert "zimage" not in imagehub._SERVICE_GPUS


def test_release_waits_until_service_confirmed_stopped(monkeypatch):
    """干完退租立即进入停止/核验；服务未确认停止或组卡仍有本域进程时不得 release。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_w")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    alive = {"zimage": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda _k, timeout=2: bool(alive.get(_k, False)))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("zimage") is True
    stopped = []
    # 停止调用未真正生效（服务仍存活）：核验必须拒绝释放并保留账本
    monkeypatch.setattr(imagehub, "stop_service",
                        lambda k: stopped.append(k))
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    imagehub._img_group_release_ref("lease-img-a")
    assert stopped == ["zimage"]
    assert "/api/cluster/lease/release" not in center.paths()
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["releasing"] is True
    assert entry["release_reason"] == "idle"
    assert imagehub._img_group_release_current("lease-img-a", 1) is False
    # 组卡上仍有本服务进程：不得释放
    alive["zimage"] = False
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS.pop("zimage", None)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(4321, 0)])
    monkeypatch.setattr(imagehub, "_read_proc_argv",
                        lambda _pid: ["python", "-m", "uvicorn",
                                      "zimage_server:app"])
    assert imagehub._img_group_release_current("lease-img-a", 1) is False
    assert "/api/cluster/lease/release" not in center.paths()
    # 显存核验通过后才整组释放
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    assert imagehub._img_group_release_current("lease-img-a", 1) is True
    assert "/api/cluster/lease/release" in center.paths()
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_stop_comfy_releases_comfy_bound_lease(monkeypatch):
    """ComfyUI 绑定组干完退租：停 ComfyUI -> 核验 -> 中心整组 release。"""
    center = _Center()
    monkeypatch.setitem(imagehub._settings, "img_models", {
        "qwen": {"enabled": True, "gpus": [0, 1], "workers_map": {"0": 1, "1": 1},
                 "workers": 2, "cards": 2}})
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0, 1])
    running = {"v": True}
    monkeypatch.setattr(imagehub, "_comfy_running",
                        lambda timeout=2: running["v"])
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(model="qwen", gpus=(0, 1), workers=2)), "IMG", "qwen",
        backend="comfy")
    assert ctx["plan"]["svc"] == "comfy"
    with imagehub._img_placement_scope(ctx):
        imagehub._img_group_bind_ctx("comfy")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["resident"] is True and entry["svc"] == "comfy"
    stop_calls = []

    def fake_stop_comfy():
        stop_calls.append("comfy")
        running["v"] = False

    monkeypatch.setattr(imagehub, "_stop_comfy", fake_stop_comfy)
    imagehub._img_group_release_ref("lease-img-a")
    assert stop_calls == ["comfy"]
    assert running["v"] is False
    assert "/api/cluster/lease/release" in center.paths()
    assert imagehub._img_group_snapshot("lease-img-a") is None


class _FakeEvent:
    def __init__(self, returns):
        self.returns = list(returns)
        self.n = 0

    def wait(self, _t):
        self.n += 1
        return self.returns.pop(0) if self.returns else True

    def is_set(self):
        return False

    def set(self):
        self.returns = [True]


def test_group_lease_is_renewed_while_held(monkeypatch):
    center = _Center()
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_n")
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUP_STOP["lease-img-a"] = _FakeEvent([False, True])
    imagehub._img_group_keepalive("lease-img-a", 1)
    renews = [(p, b) for p, b in center.calls if p.endswith("/renew")]
    assert renews == [("/api/cluster/lease/renew",
                       {"lease_id": "lease-img-a", "epoch": 1, "domain": "IMG",
                        "ttl_s": 1800})]


def test_renew_4xx_stops_group_and_releases_when_not_resident(monkeypatch):
    err = urllib.error.HTTPError(
        "https://center/api/cluster/lease/renew", 409, "stale", {}, None)
    center = _Center(release_error=None)
    _patch_center(monkeypatch, center)
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_x")
    imagehub._img_group_release_ref("lease-img-a")     # 引用归零（非驻留→同步释放）
    assert imagehub._img_group_snapshot("lease-img-a") is None
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_y", center=center)
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUP_STOP["lease-img-a"] = _FakeEvent([False])
    monkeypatch.setattr(imagehub, "_center_lease_post",
                        lambda path, body, timeout=30: (_ for _ in ()).throw(err))
    imagehub._img_group_keepalive("lease-img-a", 1)
    entry = imagehub._img_group_snapshot("lease-img-a")
    # 中心撤销：组停止接单；请求仍持引用时不释放
    assert entry is not None
    assert entry["accepting"] is False and entry["stopping"] is True
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._img_group_release_ref("lease-img-a")   # 引用归零 → 整组释放
    assert imagehub._img_group_snapshot("lease-img-a") is None
    assert "/api/cluster/lease/release" in center.paths()


# ---------------------------------------------------------------------------
# 安全审查回补：卸载核验 fail-closed、释放 TOCTOU、handoff 回滚、启动失败清理
# ---------------------------------------------------------------------------

def _bind_resident(monkeypatch, model="zimage", gpus=(0,), svc=None):
    """构造 users==0 的 resident 账本快照（不触发干完退租），供核验类用例使用。"""
    ctx, center = _adopt_ctx(monkeypatch, model, list(gpus),
                             placement_id="plc_sec")
    started, stopped = [], []
    _acquire_mocks(monkeypatch, started, stopped)
    with imagehub._img_placement_scope(ctx):
        imagehub.acquire_model(model)
    imagehub.release_model()
    with imagehub._IMG_GROUPS_LOCK:
        ent = imagehub._IMG_GROUPS.get("lease-img-a")
        assert ent is not None
        ent["users"] = 0
        imagehub._img_group_bump_locked(ent)
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["resident"] is True and entry["users"] == 0
    assert entry["releasing"] is False
    return ctx, center, entry


def test_release_refused_when_compute_process_remains_on_group_gpu(monkeypatch):
    _ctx, center, entry = _bind_resident(monkeypatch)
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: False)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(9999, 0)])          # 组卡上仍有任意计算进程
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS["lease-img-a"]["releasing"] = True
    assert imagehub._img_group_release_current("lease-img-a", 1) is False
    assert "/api/cluster/lease/release" not in center.paths()
    assert imagehub._img_group_snapshot("lease-img-a") is not None


def test_release_refused_when_nvidia_smi_unavailable(monkeypatch):
    _ctx, center, entry = _bind_resident(monkeypatch)
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: False)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: None)
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS["lease-img-a"]["releasing"] = True
    assert imagehub._img_group_release_current("lease-img-a", 1) is False
    assert "/api/cluster/lease/release" not in center.paths()


def test_release_refused_when_resident_gpus_unknown(monkeypatch):
    """驻留实例的实际用卡未知（未记录）时不得按“已让出”放行。"""
    _ctx, center, entry = _bind_resident(monkeypatch)
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: True)
    imagehub._SERVICE_GPUS.pop("zimage", None)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS["lease-img-a"]["releasing"] = True
    assert imagehub._img_group_release_current("lease-img-a", 1) is False
    # 服务仍在但已换到不重叠的卡：本组卡核验通过后才释放
    imagehub._SERVICE_GPUS["zimage"] = [1]
    assert imagehub._img_group_release_current("lease-img-a", 1) is True
    assert "/api/cluster/lease/release" in center.paths()


def test_container_release_requires_docker_stopped_and_gpus_clear(monkeypatch):
    """容器服务：docker 状态未知/仍在运行、或组卡仍有进程，都不得 release。"""
    _ctx, center, entry = _bind_resident(monkeypatch)
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS["lease-img-a"]["svc"] = "h3v"
        imagehub._IMG_GROUPS["lease-img-a"]["releasing"] = True
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: False)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    for docker_state in (False, None):
        monkeypatch.setattr(imagehub, "_img_containers_stopped",
                            lambda _c, r=docker_state: r)
        assert imagehub._img_group_release_current("lease-img-a", 1) is False
    assert "/api/cluster/lease/release" not in center.paths()
    monkeypatch.setattr(imagehub, "_img_containers_stopped", lambda _c: True)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [(7, 0)])
    assert imagehub._img_group_release_current("lease-img-a", 1) is False
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    assert imagehub._img_group_release_current("lease-img-a", 1) is True
    assert "/api/cluster/lease/release" in center.paths()


def test_docker_inspect_states():
    def run(cmd, **_k):
        out = mock.Mock()
        if "running" in cmd[-1]:
            out.returncode = 0
            out.stdout = "true"
        elif "stopped" in cmd[-1]:
            out.returncode = 0
            out.stdout = "false"
        elif "missing" in cmd[-1]:
            out.returncode = 1
            out.stderr = "Error: No such object: missing"
        else:
            out.returncode = 1
            out.stderr = "Cannot connect to the Docker daemon"
        return out
    fn = _REAL_CONTAINERS_STOPPED
    with mock.patch.object(imagehub.subprocess, "run", side_effect=run):
        assert fn(["stopped"]) is True
        assert fn(["missing"]) is True
        assert fn(["running"]) is False
        assert fn(["daemon-down"]) is None
    with mock.patch.object(imagehub.subprocess, "run",
                           side_effect=FileNotFoundError("docker")):
        assert fn(["x"]) is None


def test_nonresident_entry_refuses_release_if_plan_service_runs_on_group_gpus(
        monkeypatch):
    """从未绑定的条目：其方案服务若仍在组卡上运行（或用卡未知），不得按“未驻留”放行。"""
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_nr")
    imagehub._SERVICE_GPUS["zimage"] = [0]
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: True)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    imagehub._img_group_release_ref("lease-img-a")     # 请求结束：尝试释放
    assert "/api/cluster/lease/release" not in center.paths()
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["releasing"] is True
    imagehub._SERVICE_GPUS.pop("zimage", None)         # 用卡未知同样拒绝
    assert imagehub._img_group_release_current("lease-img-a", 1) is False
    # 服务已停：可释放
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: False)
    assert imagehub._img_group_release_current("lease-img-a", 1) is True
    assert "/api/cluster/lease/release" in center.paths()


def test_release_aborts_if_entry_is_readopted_during_verification(monkeypatch):
    """TOCTOU：核验期间条目被重新 adopt（引用+1、撤销释放）→ 不得向中心 release。"""
    _ctx, center, entry = _bind_resident(monkeypatch)
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: False)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS["lease-img-a"]["releasing"] = True

    def readopt_during_verify(_snap):
        with imagehub._IMG_GROUPS_LOCK:
            cur = imagehub._IMG_GROUPS.get("lease-img-a")
            cur["users"] = 1
            cur["releasing"] = False
        return True

    monkeypatch.setattr(imagehub, "_img_group_release_verified",
                        readopt_during_verify)
    imagehub._img_group_release_once(entry)
    assert "/api/cluster/lease/release" not in center.paths()
    assert imagehub._img_group_snapshot("lease-img-a") is not None


def test_adopt_and_release_are_serialized(monkeypatch):
    """释放进行中（持释放锁，含中心 release 调用）时 adopt 必须等待。"""
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_ser")
    imagehub._img_group_release_ref("lease-img-a")     # 非驻留 → 已释放
    assert imagehub._img_group_snapshot("lease-img-a") is None
    order = []
    entered = threading.Event()
    proceed = threading.Event()

    def slow_center(path, payload, timeout=30):
        if path.endswith("/release"):
            order.append("release-begin")
            entered.set()
            proceed.wait(5)
            order.append("release-end")
            return {"ok": True}
        if path.endswith("/adopt"):
            order.append("adopt")
        return center(path, payload, timeout)

    monkeypatch.setattr(imagehub, "_center_lease_post", slow_center)
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: False)
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._img_group_new_entry_locked(
            {"placement_id": "plc_ser", "model": "zimage",
             "group_id": ctx["group_id"], "gpus": [0], "workers": 1,
             "mem_budget_mb": 0}, "IMG", ctx["plan"], "lease-img-a", 1,
            time.time() + 1800, users=0, resident=False)
        imagehub._IMG_GROUPS["lease-img-a"]["releasing"] = True
    t = threading.Thread(target=imagehub._img_group_release_current,
                         args=("lease-img-a", 1))
    t.start()
    assert entered.wait(5)
    adopt_thread = threading.Thread(
        target=imagehub._img_adopt_placement,
        args=(_request(_headers(placement_id="plc_ser2")), "IMG", "zimage"),
        kwargs={"backend": "direct"})
    adopt_thread.start()
    time.sleep(0.2)
    assert "adopt" not in order           # adopt 被释放锁阻塞，未到中心
    proceed.set()
    t.join(5)
    adopt_thread.join(5)
    assert order == ["release-begin", "release-end", "adopt"]
    imagehub._img_placement_tls_clear()
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["users"] == 1
    imagehub._img_group_release_ref("lease-img-a")


def test_start_failure_under_placement_stops_service_and_releases(monkeypatch):
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_f")
    started, stopped = [], []
    _acquire_mocks(monkeypatch, started, stopped)

    def fail_start(k, timeout=600):
        started.append(k)
        raise RuntimeError("启动超时")

    monkeypatch.setattr(imagehub, "start_service", fail_start)
    with imagehub._img_placement_scope(ctx):
        with pytest.raises(RuntimeError):
            imagehub.acquire_model("zimage")
    assert stopped and stopped[-1] == "zimage"   # 切换停其它服务后，最后清理自身
    assert imagehub._img_group_snapshot("lease-img-a")["resident"] is False


def test_video_handoff_rolls_back_when_worker_thread_fails(monkeypatch):
    _configure_model(monkeypatch, "h3v", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)
    monkeypatch.setattr(imagehub, "_api_authed", lambda *_a, **_k: True)

    def boom(*_a, **_k):
        raise RuntimeError("thread start failed")

    noop_worker = lambda *_a, **_k: None  # noqa: E731
    monkeypatch.setattr(imagehub, "_video_worker", noop_worker)
    real_thread = threading.Thread

    def fake_thread(*args, **kwargs):
        target = kwargs.get("target", args[0] if args else None)
        if target is noop_worker:
            return mock.Mock(start=boom)
        return real_thread(*args, **kwargs)

    monkeypatch.setattr(imagehub.threading, "Thread", fake_thread)
    from fastapi.testclient import TestClient
    client = TestClient(imagehub.app, raise_server_exceptions=False)
    r = client.post("/api/video/generations",
                    json={"prompt": "t", "model": "tela"},
                    headers=_headers(domain="VID", model="h3v"))
    assert r.status_code == 500
    assert "/api/cluster/lease/release" in center.paths()
    assert imagehub._img_group_snapshot("lease-img-a") is None
    with imagehub._VIDEO_JOBS_LOCK:
        assert not any(j.get("placement") for j in imagehub._VIDEO_JOBS.values())
    assert imagehub._img_placement_current() is None


# ---------------------------------------------------------------------------
# 安全审查回补（第二轮）：按组卡重启先停旧实例、不复用异卡实例、bind 核对实际卡、
# orphan 不复用、never_bound 不可变、待释放推进、同服务旧 resident 清理
# ---------------------------------------------------------------------------

def test_start_service_does_not_reuse_instance_running_on_other_gpus(monkeypatch):
    """存活早退分支：运行实例实际卡 ≠ 组卡 → 停止并按组卡重启，不复用。"""
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [1], placement_id="plc_e")
    calls = []

    def alive(_key):
        calls.append(1)
        # 第 1 次：存活复用检查；stop 后端口释放；随后新实例健康
        return len(calls) != 2

    stopped = []
    capture = {}
    proc = mock.Mock(pid=4321)
    proc.poll.return_value = None
    with mock.patch.object(imagehub, "svc_alive", side_effect=alive), \
            mock.patch.object(imagehub, "stop_service",
                              lambda k: stopped.append(k)), \
            mock.patch.object(imagehub, "_read_pid", return_value=None), \
            mock.patch.object(imagehub.subprocess, "Popen",
                              side_effect=lambda cmd, cwd=None, env=None, **_k:
                              capture.update(env=dict(env)) or proc), \
            mock.patch.object(imagehub, "_pid_on_port_strict", return_value=4321), \
            mock.patch.object(imagehub, "_proc_state_starttime",
                              return_value=("S", "100")), \
            mock.patch.object(imagehub, "_proc_start_epoch",
                              side_effect=lambda *_a: time.time()), \
            mock.patch.object(imagehub, "_svc_health_set"), \
            mock.patch.object(imagehub.time, "sleep"), \
            mock.patch("builtins.open", mock.mock_open()):
        imagehub._SERVICE_GPUS["zimage"] = [0]
        with imagehub._img_placement_scope(ctx):
            assert imagehub.start_service("zimage", timeout=1)
    assert stopped == ["zimage"]
    assert capture["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert imagehub._SERVICE_GPUS["zimage"] == [1]


def test_bind_refuses_when_recorded_gpus_differ_from_group(monkeypatch):
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [1], placement_id="plc_b")
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx):
        imagehub._img_group_bind_ctx("zimage")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["resident"] is False and entry["never_bound"] is True
    # 实际卡与组卡一致才绑定
    imagehub._SERVICE_GPUS["zimage"] = [1]
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    with imagehub._img_placement_scope(ctx):
        imagehub._img_group_bind_ctx("zimage")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["resident"] is True and entry["never_bound"] is False


def test_orphan_entry_is_never_adopted(monkeypatch):
    """同租约孤儿（待回收）存在时 adopt 不得复用其标志；拒绝且不回 not_admitted。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    meta = {"placement_id": "plc_orphan", "model": "zimage",
            "group_id": _group_id("IMG", "zimage", [0]), "gpus": [0],
            "workers": 1, "mem_budget_mb": 0}
    plan = {"svc": "zimage", "pool": False, "gpus": [0], "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._img_group_new_entry_locked(
            meta, "IMG", plan, "lease-img-a", 1, time.time() + 1800, users=0,
            resident=False, orphan_only=True)
        imagehub._IMG_GROUPS["lease-img-a"].update({"releasing": True,
                                                    "stopping": True})
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._img_adopt_placement(
            _request(_headers(placement_id="plc_z")), "IMG", "zimage",
            backend="direct")
    assert not isinstance(ei.value, imagehub.PlacementNotAdmitted)
    assert ei.value.status_code == 503
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["orphan_only"] is True and entry["users"] == 0
    assert imagehub._img_placement_current() is None


def test_never_bound_flag_is_immutable_and_governs_verification(monkeypatch):
    """绑定过服务的条目即使后来服务停止，也走严格核验（显存无法核验则不释放）。"""
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_nb")
    started, stopped = [], []
    _acquire_mocks(monkeypatch, started, stopped)
    with imagehub._img_placement_scope(ctx):
        imagehub.acquire_model("zimage")
    imagehub.release_model()
    imagehub._img_group_release_ref("lease-img-a")
    entry_nb = imagehub._img_group_snapshot("lease-img-a")
    assert entry_nb["never_bound"] is False
    assert entry_nb["releasing"] is True and entry_nb["release_reason"] == "idle"
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: False)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: None)
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS["lease-img-a"]["releasing"] = True
    assert imagehub._img_group_release_current("lease-img-a", 1) is False
    # 从未绑定的条目：同样必须 nvidia-smi 确认组卡无计算进程后才放行
    center2 = _Center(lease_for=lambda p: "lease-" + p["model"])
    # 使用 GPU1 与仍在停止释放窗口的 lease-img-a(GPU0) 隔离
    ctx2, center2 = _adopt_ctx(monkeypatch, "qwen", [1], placement_id="plc_nb2",
                               center=center2)
    imagehub._img_group_release_ref("lease-qwen")
    assert "/api/cluster/lease/release" not in center2.paths()
    entry_q = imagehub._img_group_snapshot("lease-qwen")
    assert entry_q is not None and entry_q["releasing"] is True
    # 组卡仍有计算进程：不得放行
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(77, 1)])
    assert imagehub._img_group_release_current("lease-qwen", 1) is False
    assert "/api/cluster/lease/release" not in center2.paths()
    # 显存确认清空后才整组释放
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    assert imagehub._img_group_release_current("lease-qwen", 1) is True
    assert "/api/cluster/lease/release" in center2.paths()
    # 同 lease_id 本地对应另一个组：拒绝复用（普通错误；GPU1 目标与旧
    # lease-img-a 的 GPU0 停止窗口不相交，因此会到达中心并命中本地组冲突）
    center3 = _Center()
    _patch_center(monkeypatch, center3)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._img_adopt_placement(
            _request(_headers(model="qwen", gpus=(1,))),
            "IMG", "qwen", backend="direct")
    assert not isinstance(ei.value, imagehub.PlacementNotAdmitted)
    assert imagehub._img_group_snapshot("lease-img-a")["model"] == "zimage"


def test_release_ref_continues_release_marked_by_service_stop(monkeypatch):
    """服务停止把驻留组标为待释放时引用尚未归零：引用归零后必须继续释放。"""
    real_stop_service = imagehub.stop_service
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_pc")
    started, stopped = [], []
    _acquire_mocks(monkeypatch, started, stopped)
    with imagehub._img_placement_scope(ctx):
        imagehub.acquire_model("zimage")
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: False)
    real_stop_service("zimage")           # 请求仍在途（users=1）
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["release_pending"] is True
    assert "/api/cluster/lease/release" not in center.paths()
    imagehub._img_group_release_ref("lease-img-a")
    assert "/api/cluster/lease/release" in center.paths()
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_bind_marks_previous_same_service_entry_for_release(monkeypatch):
    """同一服务上先前的 resident 条目（换组重启遗留）在绑定新组时被标记释放。"""
    ctx_a, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_p1")
    center.lease_for = lambda p: "lease-" + p["model"]
    ctx_b, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_p2",
                               center=center)
    assert ctx_a["lease_id"] == "lease-img-a"
    assert ctx_b["lease_id"] == "lease-zimage"
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: True)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx_a):
        imagehub._img_group_bind_ctx("zimage")
    imagehub._img_group_release_ref("lease-img-a")
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: False)
    with imagehub._img_placement_scope(ctx_b):
        imagehub._img_group_bind_ctx("zimage")
    # ctx_b 绑定要求服务存活；此处只验证释放语义：直接恢复存活后重绑
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: True)
    with imagehub._img_placement_scope(ctx_b):
        imagehub._img_group_bind_ctx("zimage")
    assert imagehub._img_group_snapshot("lease-img-a") is None   # 旧组已释放
    entry_b = imagehub._img_group_snapshot("lease-zimage")
    assert entry_b["resident"] is True
    alive = {"zimage": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    stopped_b = []
    _fake_stop_recorder(monkeypatch, alive, stopped_b)
    imagehub._img_group_release_ref("lease-zimage")
    assert stopped_b == ["zimage"]
    assert imagehub._img_group_snapshot("lease-zimage") is None


def test_bind_refuses_when_actual_gpus_unknown_or_pool_wrong(monkeypatch):
    # 非池：实际用卡未知不得标记驻留
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_uk")
    imagehub._SERVICE_GPUS.pop("zimage", None)
    with imagehub._img_placement_scope(ctx):
        imagehub._img_group_bind_ctx("zimage")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["resident"] is False and entry["never_bound"] is True
    # 实例池槽：按组卡启动记录真实用卡；换组卡时 start_service 早退核对不一致
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    center2 = _Center(lease_for=lambda p: "lease-h3v-1")
    ctx2, center2 = _adopt_ctx(monkeypatch, "h3v", [1], domain="VID",
                               placement_id="plc_pool",
                               center=center2)
    slot = ctx2["plan"]["slots"][0]
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    with imagehub._img_placement_scope(ctx2):
        assert imagehub._img_ctx_expected_gpus(slot) == [1]
        imagehub._SERVICE_GPUS[slot] = [1]
        assert imagehub._img_ctx_needs_restart(slot) is False
        imagehub._SERVICE_GPUS[slot] = [0]
        assert imagehub._img_ctx_needs_restart(slot) is True
        imagehub._SERVICE_GPUS[slot] = [1]
        imagehub._img_group_bind_ctx(slot)
    entry2 = imagehub._img_group_snapshot("lease-h3v-1")
    assert entry2["resident"] is True and entry2["svc"] == slot
    # 干完退租：只停本组槽位，用例用假 stop_service 避免触碰宿主
    stopped_slots = []
    monkeypatch.setattr(imagehub, "stop_service",
                        lambda k: stopped_slots.append(k))
    imagehub._img_group_release_ref("lease-h3v-1")
    assert stopped_slots == [slot]


def test_superseded_same_gpu_entry_releases_while_new_binding_runs(monkeypatch):
    """同一服务/同一张卡换组：旧 resident 条目归新组接管，不得被新服务误阻塞。"""
    center = _Center(lease_for=lambda p: ("lease-a" if p["placement_id"] == "plc_s1"
                                         else "lease-b"))
    ctx_a, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_s1",
                               center=center)
    ctx_b, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_s2",
                               center=center)
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: True)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx_a):
        imagehub._img_group_bind_ctx("zimage")
    imagehub._img_group_release_ref("lease-a")
    with imagehub._img_placement_scope(ctx_b):
        imagehub._img_group_bind_ctx("zimage")
    # 旧组被新绑定接管并释放；新组保持驻留
    assert imagehub._img_group_snapshot("lease-a") is None
    entry_b = imagehub._img_group_snapshot("lease-b")
    assert entry_b["resident"] is True
    assert "/api/cluster/lease/release" in center.paths()
    # 新组请求结束（干完退租）：只停本组服务 -> 核验 -> 整组 release
    alive = {"zimage": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    stopped_b = []
    _fake_stop_recorder(monkeypatch, alive, stopped_b)
    imagehub._img_group_release_ref("lease-b")
    assert stopped_b == ["zimage"]
    assert imagehub._img_group_snapshot("lease-b") is None


# ---------------------------------------------------------------------------
# RED 组 4：共享 BFF 单驻留如实保留，不把账本并行冒充运行并行（IMG/VID 模型心跳）
# ---------------------------------------------------------------------------

def test_img_vid_model_heartbeat_cold_groups_available_and_parseable(monkeypatch):
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "qwen", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=2)
    monkeypatch.setattr(imagehub, "_svc_alive_cached", lambda _k: False)
    with imagehub._cond:
        imagehub._state["loaded"] = None
    entries = imagehub._node_obs_img_models("IMG", sched_targets={})
    by = {(e["model"], e["group_id"]): e for e in entries}
    assert len(by) == 2
    z = by[("zimage", _group_id("IMG", "zimage", [0]))]
    q = by[("qwen", _group_id("IMG", "qwen", [0, 1]))]
    for e in (z, q):
        assert e["loaded"] is False and e["actual_gpus"] == []
        assert e["available"] is True
        assert e["active"] == 0 and e["queue"] == 0
        assert e["oldest_wait_s"] == 0.0
        assert (e["placement_adopt"], e["center_placement"]) == (1, 1)
        assert placement.parse_model_heartbeat(e) is not None
    # 心跳 workers 与本地真实并发一致（直连单实例固定 1）
    assert z["workers"] == 1 and q["workers"] == 1


def test_img_model_heartbeat_does_not_treat_ledger_parallel_as_running_parallel(
        monkeypatch):
    """两组租约同时存在于账本，但共享 BFF 只驻留一个真实服务。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "qwen", [1], {"1": 1}, 1)
    center = _Center(lease_for=lambda p: "lease-" + p["model"])
    ctx_z, center = _adopt_ctx(monkeypatch, "zimage", [0],
                               placement_id="plc_hb_z", center=center)
    ctx_q, center = _adopt_ctx(monkeypatch, "qwen", [1],
                               placement_id="plc_hb_q", center=center)
    assert ctx_z["lease_id"] == "lease-zimage"
    assert ctx_q["lease_id"] == "lease-qwen"
    # 账本里两组都标成 resident（并行记账），但真实 BFF 只运行 zimage
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS["lease-zimage"].update(
            resident=True, svc="zimage", svc_gpus=[0])
        imagehub._IMG_GROUPS["lease-qwen"].update(
            resident=True, svc="qwen", svc_gpus=[1])
    with imagehub._cond:
        imagehub._state["loaded"] = "zimage"
    imagehub._SERVICE_GPUS["zimage"] = [0]
    imagehub._SERVICE_GPUS["qwen"] = [1]
    monkeypatch.setattr(imagehub, "_svc_alive_cached",
                        lambda k: k == "zimage")
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: False)
    targets = {
        "direct:zimage": {"active": 1, "waiting": 0, "oldest_wait_s": 0.0},
        "direct:qwen": {"active": 0, "waiting": 2, "oldest_wait_s": 4.5},
    }
    entries = imagehub._node_obs_img_models("IMG", sched_targets=targets)
    by = {(e["model"], e["group_id"]): e for e in entries}
    z = by[("zimage", _group_id("IMG", "zimage", [0]))]
    q = by[("qwen", _group_id("IMG", "qwen", [1]))]
    assert z["loaded"] is True and z["actual_gpus"] == [0]
    assert z["active"] == 1 and z["queue"] == 0
    # 账本有 qwen resident，但 qwen 服务并未运行：不得冒充并行加载/占卡；
    # 无 loaded 组时已知模型级 queue/oldest 归到首个候选组一次（不丢失、不重复）
    assert q["loaded"] is False and q["actual_gpus"] == []
    assert q["active"] == 0 and q["queue"] == 2
    assert q["oldest_wait_s"] == 4.5
    assert z["group_id"] != q["group_id"]


def test_img_model_heartbeat_comfy_and_wrong_gpu_not_loaded(monkeypatch):
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "qwen", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=2)
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    with imagehub._cond:
        imagehub._state["loaded"] = "zimage"
    # zimage 实际跑在 GPU1（与记录组 GPU0 不一致）：不得声称该组已加载
    imagehub._SERVICE_GPUS["zimage"] = [1]
    monkeypatch.setattr(imagehub, "_svc_alive_cached", lambda _k: True)
    monkeypatch.setattr(imagehub, "_comfy_state",
                        {"model": "qwen", "confirmed_model": "qwen"})
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0, 1])
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: True)
    entries = imagehub._node_obs_img_models(
        "IMG", sched_targets={"comfy:qwen": {
            "active": 1, "waiting": 0, "oldest_wait_s": 0.0}})
    by = {(e["model"], e["group_id"]): e for e in entries}
    q = by[("qwen", _group_id("IMG", "qwen", [0, 1]))]
    z = by[("zimage", _group_id("IMG", "zimage", [0]))]
    assert q["loaded"] is True and q["actual_gpus"] == [0, 1]
    assert q["active"] == 1
    assert z["loaded"] is False and z["actual_gpus"] == []


def test_domain_observation_attaches_img_vid_models(monkeypatch):
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "_node_sched_targets", lambda: {})
    monkeypatch.setattr(imagehub, "_node_obs_enabled_img_vid_domains",
                        lambda: {"IMG"})
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                        lambda timeout=2.0: None)
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: None)
    monkeypatch.setattr(imagehub, "_gateway_health_snapshot",
                        lambda base_url, timeout: None)
    monkeypatch.setattr(imagehub, "_cluster_hb_warn", lambda msg: None)
    monkeypatch.setattr(imagehub, "_svc_alive_cached", lambda _k: False)
    with imagehub._cond:
        imagehub._state["loaded"] = None
    obs = {x["domain"]: x for x in imagehub._node_domain_observation()}
    assert "IMG" in obs
    models = obs["IMG"].get("models")
    assert isinstance(models, list) and len(models) == 1
    assert models[0]["model"] == "zimage"
    assert models[0]["loaded"] is False
    assert models[0]["actual_gpus"] == []
    assert models[0]["available"] is True
    assert placement.parse_model_heartbeat(models[0]) is not None


def test_vid_pool_model_heartbeat_attributes_real_alive_slots(monkeypatch):
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)
    _configure_model(monkeypatch, "h3v", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=1)
    monkeypatch.setattr(imagehub, "_svc_alive_cached",
                        lambda k: k in ("h3v", "h3v2"))
    imagehub._SERVICE_GPUS["h3v"] = [0]
    # h3v2 在账本/配置上存在但实际无记录用卡（未知）：不得声称已加载
    imagehub._SERVICE_GPUS.pop("h3v2", None)
    with imagehub._cond:
        imagehub._state["loaded"] = "h3v"
    entries = imagehub._node_obs_img_models(
        "VID", sched_targets={"direct:h3v": {
            "active": 1, "waiting": 1, "oldest_wait_s": 2.0}})
    by = {tuple(e["actual_gpus"]): e for e in entries}
    g0 = [e for e in entries if e["actual_gpus"] == [0]]
    assert len(g0) == 1
    assert g0[0]["group_id"] == _group_id("VID", "h3v", [0])
    assert g0[0]["loaded"] is True and g0[0]["active"] == 1
    assert g0[0]["queue"] == 1
    g1 = [e for e in entries if e["group_id"] == _group_id("VID", "h3v", [1])]
    assert len(g1) == 1
    assert g1[0]["loaded"] is False and g1[0]["actual_gpus"] == []
    # 模型级 active/queue/oldest 只归属实际加载组，未加载组为 0
    assert g1[0]["active"] == 0 and g1[0]["queue"] == 0
    assert g1[0]["oldest_wait_s"] == 0.0
    assert g1[0]["available"] is True
    for e in entries:
        assert placement.parse_model_heartbeat(e) is not None
    # 另一槽位真实记录 gpu1 后才算真实并行
    imagehub._SERVICE_GPUS["h3v2"] = [1]
    entries2 = imagehub._node_obs_img_models("VID")
    g1b = [e for e in entries2
           if e["group_id"] == _group_id("VID", "h3v", [1])][0]
    assert g1b["loaded"] is True and g1b["actual_gpus"] == [1]


def test_release_refuses_entry_with_unknown_plan(monkeypatch):
    """方案/服务未知的非孤儿条目不得 fail-open 释放中心租约。"""
    center = _Center()
    _patch_center(monkeypatch, center)
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._img_group_new_entry_locked(
            {"placement_id": "plc_u", "model": "zimage",
             "group_id": _group_id("IMG", "zimage", [0]), "gpus": [0],
             "workers": 1, "mem_budget_mb": 0},
            "IMG", {}, "lease-u", 1, time.time() + 1800, users=0,
            resident=True)
        imagehub._IMG_GROUPS["lease-u"]["releasing"] = True
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: False)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    assert imagehub._img_group_release_current("lease-u", 1) is False
    assert "/api/cluster/lease/release" not in center.paths()


def test_isolated_orphan_entry_for_same_lease_is_never_adopted(monkeypatch):
    """隔离 key 的 orphan_only 记录（同 lease_id 另一 epoch）不得被新 epoch adopt 复用。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    resp = _adopt_response(lease_id="lease-x", epoch=2)
    center = _Center(adopt=resp)
    _patch_center(monkeypatch, center)
    meta = {"placement_id": "plc_iso", "model": "zimage",
            "group_id": _group_id("IMG", "zimage", [0]), "gpus": [0],
            "workers": 1, "mem_budget_mb": 0}
    plan = {"svc": "zimage", "pool": False, "gpus": [0], "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._img_group_new_entry_locked(
            meta, "IMG", plan, "lease-x", 1, time.time() + 1800, users=0,
            resident=False, orphan_only=True, store_key="lease-x:1")
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._img_adopt_placement(
            _request(_headers(placement_id="plc_iso")), "IMG", "zimage")
    assert not isinstance(ei.value, imagehub.PlacementNotAdmitted)
    assert ei.value.status_code == 503
    orphan = imagehub._IMG_GROUPS["lease-x:1"]
    assert orphan["orphan_only"] is True and orphan["users"] == 0
    assert "lease-x" not in imagehub._IMG_GROUPS


def test_never_bound_container_service_requires_container_stopped(monkeypatch):
    """从未绑定条目的方案服务是容器时：docker inspect 未确认停止不得放行。"""
    _configure_model(monkeypatch, "h3v", [0], {"0": 1}, 1)
    center = _Center(lease_for=lambda p: "lease-h3v")
    _patch_center(monkeypatch, center)
    hdr = _headers(domain="VID", model="h3v", gpus=(0,),
                   placement_id="plc_nbc", request_id="req-nbc",
                   attempt_id="att-nbc")
    imagehub._img_adopt_placement(_request(hdr, path="/api/video/generations"),
                                  "VID", "h3v", backend="direct")
    imagehub._img_placement_tls_clear()
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: False)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    monkeypatch.setattr(imagehub, "_img_containers_stopped",
                        lambda _c: False)
    imagehub._img_group_release_ref("lease-h3v")
    assert "/api/cluster/lease/release" not in center.paths()
    entry = imagehub._img_group_snapshot("lease-h3v")
    assert entry is not None and entry["releasing"] is True
    monkeypatch.setattr(imagehub, "_img_containers_stopped", lambda _c: None)
    assert imagehub._img_group_release_current("lease-h3v", 1) is False
    monkeypatch.setattr(imagehub, "_img_containers_stopped", lambda _c: True)
    assert imagehub._img_group_release_current("lease-h3v", 1) is True
    assert "/api/cluster/lease/release" in center.paths()


def test_superseded_shortcut_requires_clear_gpus_and_same_cards(monkeypatch):
    """superseded_by 捷径不得 fail-open：需旧组卡清空且新旧组卡集合一致。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "zimage", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=1)
    center = _Center(lease_for=lambda p: "lease-" + p["placement_id"])
    _patch_center(monkeypatch, center)
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: True)
    # 同卡换组：组卡清空才可走捷径
    hdr_a = _headers(placement_id="plc_ss_a", request_id="req-a",
                     attempt_id="att-a", gpus=(0,))
    hdr_b = _headers(placement_id="plc_ss_b", request_id="req-b",
                     attempt_id="att-b", gpus=(0,))
    ctx_a = imagehub._img_adopt_placement(_request(hdr_a), "IMG", "zimage",
                                          backend="direct")
    imagehub._img_placement_tls_clear()
    ctx_b = imagehub._img_adopt_placement(_request(hdr_b), "IMG", "zimage",
                                          backend="direct")
    imagehub._img_placement_tls_clear()
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx_a):
        imagehub._img_group_bind_ctx("zimage")
    imagehub._img_group_release_ref("lease-plc_ss_a")
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(88, 0)])
    with imagehub._img_placement_scope(ctx_b):
        imagehub._img_group_bind_ctx("zimage")
    entry_a = imagehub._img_group_snapshot("lease-plc_ss_a")
    assert entry_a is not None and entry_a["superseded_by"] == "lease-plc_ss_b"
    assert imagehub._img_group_release_current("lease-plc_ss_a", 1) is False
    releases = [b.get("lease_id") for p, b in center.calls
                if p.endswith("/release")]
    assert releases == []
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    assert imagehub._img_group_release_current("lease-plc_ss_a", 1) is True
    releases = [b.get("lease_id") for p, b in center.calls
                if p.endswith("/release")]
    assert releases == ["lease-plc_ss_a"]
    # 不同组卡：并行组不互相 supersede；旧组卡仍有进程时仍拒绝释放
    hdr_c = _headers(placement_id="plc_ss_c", request_id="req-c",
                     attempt_id="att-c", gpus=(1,))
    ctx_c = imagehub._img_adopt_placement(_request(hdr_c), "IMG", "zimage",
                                          backend="direct")
    imagehub._img_placement_tls_clear()
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS.clear()
        imagehub._SERVICE_GPUS["zimage@1"] = [1]
    with imagehub._img_placement_scope(ctx_c):
        assert imagehub._img_group_bind_ctx("zimage@1") is True
    entry_b = imagehub._img_group_snapshot("lease-plc_ss_b")
    assert entry_b["superseded_by"] is None
    assert entry_b["resident"] is True and entry_b["gpus"] == [0]
    entry_c = imagehub._img_group_snapshot("lease-plc_ss_c")
    assert entry_c["resident"] is True and entry_c["svc"] == "zimage@1"
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS["lease-plc_ss_b"].update(
            accepting=False, releasing=True, stopping=True,
            release_reason="idle")
        imagehub._img_group_bump_locked(imagehub._IMG_GROUPS["lease-plc_ss_b"])
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(99, 0)])
    assert imagehub._img_group_release_current("lease-plc_ss_b", 1) is False
    releases = [b.get("lease_id") for p, b in center.calls
                if p.endswith("/release")]
    assert releases == ["lease-plc_ss_a"]


def test_readopt_and_bind_clear_release_pending(monkeypatch):
    """停止中 adopt 必须拒绝；非停止态重新 adopt 与 bind 标 resident 时清 release_pending。"""
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0], placement_id="plc_rp")
    started, stopped = [], []
    _acquire_mocks(monkeypatch, started, stopped)
    with imagehub._img_placement_scope(ctx):
        imagehub.acquire_model("zimage")
    imagehub.release_model()
    # 请求结束触发干完退租；假 stop_service 未真正停服 → 核验失败保留账本
    imagehub._img_group_release_ref("lease-img-a")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None
    assert entry["releasing"] is True and entry["stopping"] is True
    assert entry["release_pending"] is True
    assert entry["release_reason"] == "idle"
    assert "/api/cluster/lease/release" not in center.paths()
    # 同租约重新 adopt：条目正在停止释放中 -> 拒绝（不向中心再度 adopt）
    with pytest.raises(imagehub.PlacementNotAdmitted) as ei:
        imagehub._img_adopt_placement(
            _request(_headers(placement_id="plc_rp")), "IMG", "zimage",
            backend="direct")
    assert ei.value.status_code == 503
    assert [p for p, _b in center.calls if p.endswith("/adopt")] == [
        "/api/cluster/lease/adopt"]
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["release_pending"] is True and entry["releasing"] is True
    # 模拟陈旧 release_pending 但已不在停止/释放态（外部恢复后）：
    # 重新 adopt 确认服务存活应清 release_pending 并恢复接单
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS["lease-img-a"].update(
            releasing=False, stopping=False, release_reason=None,
            accepting=False)
        imagehub._img_group_bump_locked(imagehub._IMG_GROUPS["lease-img-a"])
    ctx2 = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_rp2")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["release_pending"] is False
    assert entry["releasing"] is False and entry["stopping"] is False
    assert entry["release_reason"] is None
    assert entry["users"] == 1
    assert "/api/cluster/lease/release" not in center.paths()
    # bind 重新标 resident 同样清 release_pending
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS["lease-img-a"]["release_pending"] = True
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx2):
        imagehub._img_group_bind_ctx("zimage")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["resident"] is True and entry["release_pending"] is False


# ---------------------------------------------------------------------------
# 审查 fix round 1：C1/C2/I3/I4/I5 真实后台线程与真实 keepalive 路径
# ---------------------------------------------------------------------------

import contextlib  # noqa: E402


def test_stop_service_real_background_release_with_real_keepalive(monkeypatch):
    """C1：真实 keepalive 停止事件不得被真实释放重试线程复用（干完退租）。"""
    _use_real_group_threads(monkeypatch)
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_c1a")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    with imagehub._IMG_GROUPS_LOCK:
        t_renew = imagehub._IMG_GROUP_THREADS["lease-img-a"]["renew"]
    assert _wait_until(lambda: t_renew.is_alive())
    alive = {"zimage": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("zimage") is True
    assert imagehub._img_group_snapshot("lease-img-a")["resident"] is True
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    imagehub._img_group_release_ref("lease-img-a")
    assert _wait_until(
        lambda: "/api/cluster/lease/release" in center.paths(), 3.0)
    assert _wait_until(
        lambda: imagehub._img_group_snapshot("lease-img-a") is None, 3.0)
    assert _wait_until(lambda: not t_renew.is_alive(), 3.0)
    assert stopped == ["zimage"]
    releases = [b for p, b in center.calls if p.endswith("/release")]
    assert releases == [{"lease_id": "lease-img-a", "epoch": 1,
                         "domain": "IMG"}]


def test_release_ref_real_background_after_stop_pending(monkeypatch):
    """C1：停服标记 release_pending 后，引用归零必须由独立事件线程真实 release。"""
    _use_real_group_threads(monkeypatch)
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_c1b")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    with imagehub._IMG_GROUPS_LOCK:
        t_renew = imagehub._IMG_GROUP_THREADS["lease-img-a"]["renew"]
    assert _wait_until(lambda: t_renew.is_alive())
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx):
        imagehub._img_group_bind_ctx("zimage")
    # 请求仍在途（users=1）时服务停止：只标记待释放
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: False)
    imagehub.stop_service("zimage")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None
    assert entry["users"] == 1
    assert entry["releasing"] is True and entry["release_pending"] is True
    time.sleep(0.1)
    assert "/api/cluster/lease/release" not in center.paths()
    imagehub._img_group_release_ref("lease-img-a")
    assert _wait_until(
        lambda: "/api/cluster/lease/release" in center.paths(), 3.0)
    assert _wait_until(
        lambda: imagehub._img_group_snapshot("lease-img-a") is None, 3.0)


def test_orphan_shape_mismatch_releases_in_real_background(monkeypatch):
    """C2：adopt 2xx 形状不符孤儿创建即 releasing/stopping 并真实向中心释放。"""
    _use_real_group_threads(monkeypatch)
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center(adopt=_adopt_response(lease_id="lease-orph",
                                          gpus=(1,)))
    _patch_center(monkeypatch, center)
    entered = threading.Event()
    gate = threading.Event()

    def blocked_center(path, payload, timeout=30):
        if path.endswith("/release"):
            entered.set()
            gate.wait(3)
        return center(path, payload, timeout)

    monkeypatch.setattr(imagehub, "_center_lease_post", blocked_center)
    with pytest.raises(imagehub._ImgAdoptUncertain) as ei:
        imagehub._img_adopt_placement(
            _request(_headers(placement_id="plc_c2a")), "IMG", "zimage",
            backend="direct")
    assert ei.value.status_code == 502
    assert entered.wait(3)
    entry = imagehub._img_group_snapshot("lease-orph")
    assert entry is not None
    assert entry["orphan_only"] is True
    assert entry["releasing"] is True and entry["stopping"] is True
    assert entry["users"] == 0
    gate.set()
    assert _wait_until(
        lambda: imagehub._img_group_snapshot("lease-orph") is None, 3.0)
    releases = [b for p, b in center.calls if p.endswith("/release")]
    assert releases and releases[0]["lease_id"] == "lease-orph"


def test_orphan_new_epoch_releases_in_real_background(monkeypatch):
    """C2：同 lease 新 epoch 隔离孤儿同样立即待释放并真实 release。"""
    _use_real_group_threads(monkeypatch)
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center(adopt=_adopt_response(lease_id="lease-epoch", epoch=2))
    _patch_center(monkeypatch, center)
    entered = threading.Event()
    gate = threading.Event()

    def blocked_center(path, payload, timeout=30):
        if path.endswith("/release"):
            entered.set()
            gate.wait(3)
        return center(path, payload, timeout)

    monkeypatch.setattr(imagehub, "_center_lease_post", blocked_center)
    meta = {"placement_id": "plc_c2b", "model": "zimage",
            "group_id": _group_id("IMG", "zimage", [0]), "gpus": [0],
            "workers": 1, "mem_budget_mb": 0}
    plan = {"svc": "zimage", "pool": False, "gpus": [0], "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._img_group_new_entry_locked(
            meta, "IMG", plan, "lease-epoch", 1, time.time() + 1800,
            users=1)
    with pytest.raises(imagehub._ImgAdoptUncertain) as ei:
        imagehub._img_adopt_placement(
            _request(_headers(placement_id="plc_c2b")), "IMG", "zimage",
            backend="direct")
    assert ei.value.status_code == 409
    assert entered.wait(3)
    primary = imagehub._img_group_snapshot("lease-epoch")
    assert primary is not None and primary["epoch"] == 1
    with imagehub._IMG_GROUPS_LOCK:
        iso = imagehub._IMG_GROUPS.get("lease-epoch:2")
        assert iso is not None and iso["orphan_only"] is True
        assert iso["releasing"] is True and iso["stopping"] is True
    gate.set()
    assert _wait_until(
        lambda: imagehub._IMG_GROUPS.get("lease-epoch:2") is None, 3.0)
    releases = [b for p, b in center.calls if p.endswith("/release")]
    assert releases == [{"lease_id": "lease-epoch", "epoch": 2,
                         "domain": "IMG"}]
    assert imagehub._img_group_snapshot("lease-epoch") is not None


def test_orphan_heartbeat_not_available(monkeypatch):
    """C2：待释放孤儿存在期间该组心跳不得报 available=true。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    monkeypatch.setattr(imagehub, "_svc_alive_cached", lambda _k: False)
    meta = {"placement_id": "plc_orph_hb", "model": "zimage",
            "group_id": _group_id("IMG", "zimage", [0]), "gpus": [0],
            "workers": 1, "mem_budget_mb": 0}
    plan = {"svc": "zimage", "pool": False, "gpus": [0], "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._img_group_new_entry_locked(
            meta, "IMG", plan, "lease-orph-hb", 1, time.time() + 1800,
            users=0, resident=False, orphan_only=True)
    entries = imagehub._node_obs_img_models("IMG", sched_targets={})
    match = [e for e in entries
             if e["group_id"] == _group_id("IMG", "zimage", [0])]
    assert len(match) == 1
    assert match[0]["available"] is False
    assert match[0]["loaded"] is False


def test_tela_bound_slot_release_ignores_sibling_container(monkeypatch):
    """I3：绑定具体槽的条目只核验绑定槽容器；never_bound 才核验 plan 全槽。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "h3v", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=1)
    center = _Center(lease_for=lambda p: "lease-" + str(p["gpus"][0]))
    _patch_center(monkeypatch, center)
    hdr0 = _headers(domain="VID", model="h3v", gpus=(0,),
                    placement_id="plc_i3a", request_id="req-i3a",
                    attempt_id="att-i3a")
    ctx0 = imagehub._img_adopt_placement(
        _request(hdr0, path="/api/video/generations"), "VID", "h3v",
        backend="direct")
    imagehub._img_placement_tls_clear()
    hdr1 = _headers(domain="VID", model="h3v", gpus=(1,),
                    placement_id="plc_i3b", request_id="req-i3b",
                    attempt_id="att-i3b")
    ctx1 = imagehub._img_adopt_placement(
        _request(hdr1, path="/api/video/generations"), "VID", "h3v",
        backend="direct")
    imagehub._img_placement_tls_clear()
    # 绑定槽 0（h3v）
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    imagehub._SERVICE_GPUS["h3v"] = [0]
    with imagehub._img_placement_scope(ctx0):
        imagehub._img_group_bind_ctx("h3v")
    assert imagehub._img_group_snapshot("lease-0")["svc"] == "h3v"
    stopped_slot = []
    monkeypatch.setattr(imagehub, "stop_service", lambda k: (
        stopped_slot.append(k), imagehub._SERVICE_GPUS.pop(k, None)))
    imagehub._img_group_release_ref("lease-0")
    assert stopped_slot == ["h3v"]          # 只停绑定槽，不误停兄弟槽
    # 槽 0 已停，兄弟槽 h3v2 仍在运行且容器 Running
    monkeypatch.setattr(imagehub, "svc_alive",
                        lambda _k, timeout=3: _k == "h3v2")
    monkeypatch.setattr(imagehub, "_img_containers_stopped",
                        lambda names: not any("h3v2" in str(n) for n in names))
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    imagehub._img_group_release_svc("h3v")
    assert _wait_until(
        lambda: imagehub._img_group_snapshot("lease-0") is None)
    assert [b for p, b in center.calls if p.endswith("/release")] == [
        {"lease_id": "lease-0", "epoch": 1, "domain": "VID"}]
    # never_bound 条目仍按 plan 全槽核验：h3v2 容器 Running 时拒绝
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: False)
    imagehub._img_group_release_ref("lease-1")
    entry1 = imagehub._img_group_snapshot("lease-1")
    assert entry1 is not None and entry1["releasing"] is True
    assert imagehub._img_group_release_current("lease-1", 1) is False
    monkeypatch.setattr(imagehub, "_img_containers_stopped", lambda names: True)
    assert imagehub._img_group_release_current("lease-1", 1) is True


def test_readopt_replaces_real_keepalive_thread(monkeypatch):
    """I4：重 adopt 必须确定性替换旧 keepalive 线程，避免续期丢失。"""
    _use_real_group_threads(monkeypatch)
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_rn")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    with imagehub._IMG_GROUPS_LOCK:
        t1 = imagehub._IMG_GROUP_THREADS["lease-img-a"]["renew"]
    assert _wait_until(lambda: t1.is_alive())
    imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_rn")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    with imagehub._IMG_GROUPS_LOCK:
        t2 = imagehub._IMG_GROUP_THREADS["lease-img-a"]["renew"]
    assert t2 is not t1
    assert _wait_until(lambda: not t1.is_alive(), 3.0)
    assert _wait_until(lambda: t2.is_alive(), 3.0)
    imagehub._img_group_release_ref("lease-img-a")
    imagehub._img_group_release_ref("lease-img-a")
    assert _wait_until(
        lambda: imagehub._img_group_snapshot("lease-img-a") is None, 3.0)


def test_readopt_during_stop_window_resets_state_and_releases(monkeypatch):
    """I4：停服释放窗口重 adopt 重置 stale resident，失败后引用归零能释放。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0],
                             placement_id="plc_rw", center=center)
    started, stopped = [], []
    _acquire_mocks(monkeypatch, started, stopped)
    with imagehub._img_placement_scope(ctx):
        imagehub.acquire_model("zimage")
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: False)
    imagehub._SERVICE_GPUS.pop("zimage", None)
    # 模拟在途请求（users=1）期间服务停止：标记 releasing/release_pending
    imagehub._img_group_release_svc("zimage")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["users"] == 1
    assert entry["resident"] is True and entry["releasing"] is True
    # 重 adopt 同一租约，但请求在 bind 前失败
    imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_rw")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["users"] == 2
    assert entry["resident"] is False and entry["svc"] is None
    assert entry["svc_gpus"] == []
    assert entry["releasing"] is False and entry["stopping"] is False
    assert entry["release_pending"] is True     # 旧绑定服务已死：保留待释放
    imagehub._img_group_release_ref("lease-img-a")
    assert "/api/cluster/lease/release" not in center.paths()
    imagehub._img_group_release_ref("lease-img-a")
    assert "/api/cluster/lease/release" in center.paths()
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_readopt_when_resident_service_dead_resets_and_releases(monkeypatch):
    """I7：重 adopt 时原绑定服务已不存活但无停服标记，也重置 stale resident 并可释放。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0],
                             placement_id="plc_rd", center=center)
    started, stopped = [], []
    _acquire_mocks(monkeypatch, started, stopped)
    with imagehub._img_placement_scope(ctx):
        imagehub.acquire_model("zimage")
    assert imagehub._img_group_snapshot("lease-img-a")["resident"] is True
    # 服务外部死亡：svc_alive False 且 _SERVICE_GPUS 已无记录
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: False)
    imagehub._SERVICE_GPUS.pop("zimage", None)
    imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_rd")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["resident"] is False and entry["svc"] is None
    assert entry["svc_gpus"] == []
    assert entry["release_pending"] is True and entry["releasing"] is False
    imagehub._img_group_release_ref("lease-img-a")
    assert "/api/cluster/lease/release" not in center.paths()
    imagehub._img_group_release_ref("lease-img-a")
    assert "/api/cluster/lease/release" in center.paths()
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_bind_comfy_dead_service_does_not_clear_release_pending(monkeypatch):
    """I7：ComfyUI 未存活或可见卡不符时 bind 拒绝且不清 release_pending。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "qwen", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=2)
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0, 1])
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: False)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(model="qwen", gpus=(0, 1), workers=2),
                 path="/api/edit"),
        "IMG", "qwen", backend="comfy")
    imagehub._img_placement_tls_clear()
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS["lease-img-a"]["release_pending"] = True
    with imagehub._img_placement_scope(ctx):
        imagehub._img_group_bind_ctx("comfy")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["resident"] is False
    assert entry["never_bound"] is True
    assert entry["release_pending"] is True
    # ComfyUI 存活但可见卡与组卡不一致同样拒绝
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: True)
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0])
    with imagehub._img_placement_scope(ctx):
        imagehub._img_group_bind_ctx("comfy")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["resident"] is False and entry["release_pending"] is True


def test_release_ref_releases_stale_resident_when_service_dead(monkeypatch):
    """I7：resident 条目绑定服务已死/无记录时，release_ref 触发释放兜底。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0],
                             placement_id="plc_sr", center=center)
    started, stopped = [], []
    _acquire_mocks(monkeypatch, started, stopped)
    with imagehub._img_placement_scope(ctx):
        imagehub.acquire_model("zimage")
    imagehub.release_model()
    assert imagehub._img_group_snapshot("lease-img-a")["resident"] is True
    # 服务外部死亡（未经 stop_service）：_SERVICE_GPUS 消失、svc_alive False
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=3: False)
    imagehub._SERVICE_GPUS.pop("zimage", None)
    imagehub._img_group_release_ref("lease-img-a")
    assert "/api/cluster/lease/release" in center.paths()
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_bind_refuses_dead_service_and_keeps_release_pending(monkeypatch):
    """I7：服务未存活时 bind 不得标 resident 或清 release_pending。"""
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0],
                             placement_id="plc_bd")
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS["lease-img-a"]["release_pending"] = True
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: False)
    with imagehub._img_placement_scope(ctx):
        imagehub._img_group_bind_ctx("zimage")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["resident"] is False
    assert entry["never_bound"] is True
    assert entry["release_pending"] is True


def test_superseded_release_attributes_new_service_gpu_process(monkeypatch):
    """I5：同卡换组时新服务真实占用组卡（nvidia-smi 有进程）仍可释放旧组。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center(lease_for=lambda p: "lease-" + p["placement_id"])
    _patch_center(monkeypatch, center)
    hdr_a = _headers(placement_id="plc_i5a", request_id="req-i5a",
                     attempt_id="att-i5a", gpus=(0,))
    ctx_a = imagehub._img_adopt_placement(_request(hdr_a), "IMG", "zimage",
                                          backend="direct")
    imagehub._img_placement_tls_clear()
    hdr_b = _headers(placement_id="plc_i5b", request_id="req-i5b",
                     attempt_id="att-i5b", gpus=(0,))
    ctx_b = imagehub._img_adopt_placement(_request(hdr_b), "IMG", "zimage",
                                          backend="direct")
    imagehub._img_placement_tls_clear()
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx_a):
        imagehub._img_group_bind_ctx("zimage")
    imagehub._img_group_release_ref("lease-plc_i5a")
    # 新服务真实在组卡上运行：nvidia-smi 有进程，pid/cmdline 归属 zimage
    monkeypatch.setattr(imagehub, "_read_pid",
                        lambda k: 4321 if k == "zimage" else None)
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: (["python", "-m", "uvicorn", "zimage_server:app"]
                     if int(pid) == 4321 else []))
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(4321, 0)])
    with imagehub._img_placement_scope(ctx_b):
        imagehub._img_group_bind_ctx("zimage")
    assert imagehub._img_group_release_current("lease-plc_i5a", 1) is True
    releases = [b for p, b in center.calls if p.endswith("/release")]
    assert releases == [{"lease_id": "lease-plc_i5a", "epoch": 1,
                         "domain": "IMG"}]


def test_superseded_release_refuses_foreign_gpu_process(monkeypatch):
    """I5：组卡上计算进程无法归属新服务时 fail-closed，不释放旧租约。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center(lease_for=lambda p: "lease-" + p["placement_id"])
    _patch_center(monkeypatch, center)
    hdr_a = _headers(placement_id="plc_i5c", request_id="req-i5c",
                     attempt_id="att-i5c", gpus=(0,))
    ctx_a = imagehub._img_adopt_placement(_request(hdr_a), "IMG", "zimage",
                                          backend="direct")
    imagehub._img_placement_tls_clear()
    hdr_b = _headers(placement_id="plc_i5d", request_id="req-i5d",
                     attempt_id="att-i5d", gpus=(0,))
    ctx_b = imagehub._img_adopt_placement(_request(hdr_b), "IMG", "zimage",
                                          backend="direct")
    imagehub._img_placement_tls_clear()
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx_a):
        imagehub._img_group_bind_ctx("zimage")
    imagehub._img_group_release_ref("lease-plc_i5c")
    monkeypatch.setattr(imagehub, "_read_pid",
                        lambda k: 4321 if k == "zimage" else None)
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: (["python", "other_job.py"] if int(pid) == 9999 else []))
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(9999, 0)])
    with imagehub._img_placement_scope(ctx_b):
        imagehub._img_group_bind_ctx("zimage")
    assert imagehub._img_group_release_current("lease-plc_i5c", 1) is False
    assert [p for p, _b in center.calls if p.endswith("/release")] == []
    assert imagehub._img_group_snapshot("lease-plc_i5c") is not None


# ---------------------------------------------------------------------------
# 审查 fix round 2：N1-N4（精确命令归属、store key 事件、探针重试与锁外探测）
# ---------------------------------------------------------------------------

def test_gpus_clear_owned_rejects_short_key_substring_processes(monkeypatch):
    """N1：短键子串不得把其它服务进程误归属为新服务。"""
    monkeypatch.setattr(imagehub, "_img_group_service_owner_pids",
                        lambda _s: set())
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(7001, 0)])
    # 新服务 qwen：qwen_edit_server 进程 argv 含 "qwen" 子串但非同一服务
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["python", "-m", "uvicorn", "qwen_edit_server:app"])
    assert imagehub._img_group_gpus_clear_owned({0}, "qwen") is False
    # 新服务 h3：残留 Tela minimax_h3... 进程 argv 含 "h3" 子串
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["/opt/tela-models/MiniMax/minimax_h3_video_vae",
                     "--serve"])
    assert imagehub._img_group_gpus_clear_owned({0}, "h3") is False
    # 新服务 comfy：任意含 comfy 子串的 argv 不得归属
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: True)
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["python", "/tmp/some_comfy_helper.py"])
    assert imagehub._img_group_gpus_clear_owned({0}, "comfy") is False
    # 短服务键不再出现在 marker 集合
    assert "qwen" not in imagehub._img_group_service_markers("qwen")
    assert "h3" not in imagehub._img_group_service_markers("h3")


def test_gpus_clear_owned_accepts_exact_service_cmdline_tokens(monkeypatch):
    """N1：cmdline 回退正例只接受精确模块名/完整命令路径。"""
    monkeypatch.setattr(imagehub, "_img_group_service_owner_pids",
                        lambda _s: set())
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(7002, 0)])
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["python", "-m", "uvicorn", "qwenimage_server:app"])
    assert imagehub._img_group_gpus_clear_owned({0}, "qwen") is True
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["python", "-m", "uvicorn", "zimage_server:app"])
    assert imagehub._img_group_gpus_clear_owned({0}, "zimage") is True
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["/opt/sd.cpp/build/bin/sd-server", "--listen-ip",
                     "127.0.0.1"])
    assert imagehub._img_group_gpus_clear_owned({0}, "h3") is True
    # 共享模块 kandinsky6_service:app（k6/k6b 共用）不得作为唯一定位符
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["python", "-m", "uvicorn", "kandinsky6_service:app"])
    assert imagehub._img_group_gpus_clear_owned({0}, "k6") is False


def test_isolated_orphan_release_keeps_primary_keepalive_real(monkeypatch):
    """N2：隔离孤儿释放只清自己的 store key，不杀死同 lease_id 主条目 keepalive。"""
    _use_real_group_threads(monkeypatch)
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center(lease_for=lambda _p: "lease-x")
    _patch_center(monkeypatch, center)
    imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_n2a")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    with imagehub._IMG_GROUPS_LOCK:
        main_ev = imagehub._IMG_GROUP_STOP["lease-x"]
        main_thread = imagehub._IMG_GROUP_THREADS["lease-x"]["renew"]
    assert _wait_until(lambda: main_thread.is_alive(), 3.0)
    center.adopt = _adopt_response(lease_id="lease-x", epoch=2)
    with pytest.raises(imagehub._ImgAdoptUncertain) as ei:
        imagehub._img_adopt_placement(
            _request(_headers(placement_id="plc_n2b")), "IMG", "zimage",
            backend="direct")
    assert ei.value.status_code == 409
    assert _wait_until(
        lambda: "lease-x:2" not in imagehub._IMG_GROUPS, 3.0)
    with imagehub._IMG_GROUPS_LOCK:
        assert "lease-x" in imagehub._IMG_GROUPS
        assert imagehub._IMG_GROUP_STOP.get("lease-x") is main_ev
        assert not main_ev.is_set()
        still_thread = imagehub._IMG_GROUP_THREADS.get(
            "lease-x", {}).get("renew")
    assert still_thread is main_thread and still_thread.is_alive()
    releases = [b for p, b in center.calls if p.endswith("/release")]
    assert releases == [{"lease_id": "lease-x", "epoch": 2,
                         "domain": "IMG"}]
    # 清理主条目
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: False)
    imagehub._img_group_release_ref("lease-x")
    assert _wait_until(
        lambda: imagehub._img_group_snapshot("lease-x") is None, 3.0)


def test_release_ref_transient_probe_failure_enters_idle_release_retry(
        monkeypatch):
    """健康探针瞬时失败：干完退租仍进入 idle releasing 保留账本，不停续租并能重试。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_n3a")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    with imagehub._IMG_GROUPS_LOCK:
        ev = threading.Event()
        imagehub._IMG_GROUP_STOP["lease-img-a"] = ev
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx):
        imagehub._img_group_bind_ctx("zimage")
    # 探针失败但端口仍在监听（真实服务仍存活）：必须尝试停止且失败即保留账本
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: False)
    pstate = {"listening": True}
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
    monkeypatch.setattr(
        imagehub, "_pid_on_port_strict",
        lambda _p: 4321 if pstate["listening"] else None)
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["python", "-m", "uvicorn", "zimage_server:app"])
    stop_calls = []
    monkeypatch.setattr(
        imagehub, "stop_service", lambda k: stop_calls.append(k))
    imagehub._img_group_release_ref("lease-img-a")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["users"] == 0
    assert entry["resident"] is True
    assert entry["releasing"] is True and entry["stopping"] is True
    assert entry["release_reason"] == "idle"
    assert ev.is_set()                       # 干完退租即停续租，不等 TTL
    assert stop_calls == ["zimage"]          # 端口仍监听 -> 即使健康探针失败也尝试停止
    assert "/api/cluster/lease/release" not in center.paths()
    assert imagehub._SERVICE_GPUS.get("zimage") == [0]   # 停止未确认不清理用卡
    # 探针恢复稳定且停止成功：重试停本组服务 -> 核验 -> release
    alive = {"zimage": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    monkeypatch.setattr(
        imagehub, "_pid_on_port_strict",
        lambda _p: 4321 if pstate["listening"] else None)
    stopped = []

    def stop_and_clear_port(svc_key):
        stopped.append(svc_key)
        alive[svc_key] = False
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.pop(svc_key, None)

    monkeypatch.setattr(imagehub, "stop_service", stop_and_clear_port)
    pstate["listening"] = False
    assert imagehub._img_group_config_release_stop(
        "lease-img-a", 1, "lease-img-a") is True
    assert stopped == ["zimage"]
    assert imagehub._img_group_release_current("lease-img-a", 1) is True
    assert imagehub._img_group_snapshot("lease-img-a") is None
    assert "/api/cluster/lease/release" in center.paths()


def test_bind_transient_probe_failure_retries_and_binds(monkeypatch):
    """N3：bind 探针首次失败二次成功则绑定成功（不因瞬时失败丢绑定）。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_n3b")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS["lease-img-a"]["release_pending"] = True
    calls = {"n": 0}

    def flaky(_k, timeout=2):
        calls["n"] += 1
        return calls["n"] == 2

    monkeypatch.setattr(imagehub, "svc_alive", flaky)
    with imagehub._img_placement_scope(ctx):
        imagehub._img_group_bind_ctx("zimage")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["resident"] is True and entry["svc"] == "zimage"
    assert entry["release_pending"] is False
    assert calls["n"] == 2
    assert "/api/cluster/lease/release" not in center.paths()


def test_readopt_transient_probe_failure_keeps_resident(monkeypatch):
    """N3：重 adopt 探针首次失败二次成功 → 保持 resident/svc 与释放标记清空。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0],
                             placement_id="plc_n3c", center=center)
    started, stopped = [], []
    _acquire_mocks(monkeypatch, started, stopped)
    with imagehub._img_placement_scope(ctx):
        imagehub.acquire_model("zimage")
    calls = {"n": 0}

    def flaky(_k, timeout=2):
        calls["n"] += 1
        return calls["n"] == 2

    monkeypatch.setattr(imagehub, "svc_alive", flaky)
    imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_n3c")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["users"] == 2
    assert entry["resident"] is True and entry["svc"] == "zimage"
    assert entry["svc_gpus"] == [0]
    assert entry["release_pending"] is False and entry["releasing"] is False
    assert calls["n"] == 2
    assert "/api/cluster/lease/release" not in center.paths()


def test_releasing_entry_recovers_when_service_reprobe_alive(monkeypatch):
    """N3：probe 原因 releasing 中服务重探恢复存活 → 恢复 resident/重启续期。"""
    # 释放重试保持夹具同步以确定性控制先后；keepalive 用真实线程验证重启续期
    monkeypatch.setattr(imagehub, "_img_group_start_renewer",
                        _REAL_IMG_GROUP_START_RENEWER)
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_n3d")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx):
        imagehub._img_group_bind_ctx("zimage")
    # 制造 probe 原因的待释放条目（停止续租，卡上仍有残留进程无法核验）
    with imagehub._IMG_GROUPS_LOCK:
        old_ev = imagehub._IMG_GROUP_STOP.pop("lease-img-a", None)
        if old_ev is not None:
            old_ev.set()
        cur = imagehub._IMG_GROUPS["lease-img-a"]
        cur.update(users=0, releasing=True, stopping=True,
                   release_pending=True, release_reason="probe",
                   accepting=True)
        imagehub._img_group_bump_locked(cur)
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: False)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(9999, 0)])
    # 服务恢复：绑定存活且卡清空；释放重试/再次调用应恢复 resident 并重启 keepalive
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    assert imagehub._img_group_release_current("lease-img-a", 1) is False
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None
    assert entry["resident"] is True
    assert entry["releasing"] is False and entry["stopping"] is False
    assert entry["release_pending"] is False
    with imagehub._IMG_GROUPS_LOCK:
        t_new = imagehub._IMG_GROUP_THREADS.get(
            "lease-img-a", {}).get("renew")
        ev_new = imagehub._IMG_GROUP_STOP.get("lease-img-a")
    assert t_new is not None and t_new.is_alive()
    assert ev_new is not None and not ev_new.is_set()
    assert "/api/cluster/lease/release" not in center.paths()


def test_readopt_probe_runs_outside_groups_lock(monkeypatch):
    """N4：重 adopt 的存活探测必须在 _IMG_GROUPS_LOCK 之外执行。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0],
                             placement_id="plc_n4", center=center)
    started, stopped = [], []
    _acquire_mocks(monkeypatch, started, stopped)
    with imagehub._img_placement_scope(ctx):
        imagehub.acquire_model("zimage")
    entered = threading.Event()
    proceed = threading.Event()

    def slow_alive(_k, timeout=2):
        entered.set()
        proceed.wait(3)
        return True

    monkeypatch.setattr(imagehub, "svc_alive", slow_alive)
    result = {}

    def worker():
        try:
            result["ctx"] = imagehub._img_adopt_placement(
                _request(_headers(placement_id="plc_n4")), "IMG", "zimage",
                backend="direct")
        except Exception as exc:  # noqa: BLE001
            result["err"] = exc

    t = threading.Thread(target=worker)
    t.start()
    assert entered.wait(2)
    acquired = imagehub._IMG_GROUPS_LOCK.acquire(timeout=0.5)
    if acquired:
        imagehub._IMG_GROUPS_LOCK.release()
    proceed.set()
    t.join(3)
    assert acquired is True
    assert "err" not in result, result.get("err")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["users"] == 2 and entry["resident"] is True


def test_tela_stale_readopt_preserves_plan_slot_for_release(monkeypatch):
    """Minor：停服窗口重 adopt 清 svc 后仍按原 plan slot 核验，不被兄弟槽阻塞。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "h3v", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=1)
    center = _Center(lease_for=lambda _p: "lease-0")
    _patch_center(monkeypatch, center)
    hdr0 = _headers(domain="VID", model="h3v", gpus=(0,),
                    placement_id="plc_tp", request_id="req-tp",
                    attempt_id="att-tp")
    ctx0 = imagehub._img_adopt_placement(
        _request(hdr0, path="/api/video/generations"), "VID", "h3v",
        backend="direct")
    imagehub._img_placement_tls_clear()
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    imagehub._SERVICE_GPUS["h3v"] = [0]
    with imagehub._img_placement_scope(ctx0):
        imagehub._img_group_bind_ctx("h3v")
    # 模拟停服（请求仍在途）：标记待释放
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: False)
    imagehub._SERVICE_GPUS.pop("h3v", None)
    imagehub._img_group_release_svc("h3v")
    entry = imagehub._img_group_snapshot("lease-0")
    assert entry["releasing"] is True and entry["release_pending"] is True
    # 重 adopt 清 stale resident/svc，但保留 plan_slots=["h3v"]
    imagehub._img_adopt_placement(
        _request(hdr0, path="/api/video/generations"), "VID", "h3v",
        backend="direct")
    imagehub._img_placement_tls_clear()
    entry = imagehub._img_group_snapshot("lease-0")
    assert entry["resident"] is False and entry["svc"] is None
    assert entry["plan_slots"] == ["h3v"]
    # 兄弟槽 h3v2 容器 Running；槽 0 释放只应检查 imagehub-h3v
    monkeypatch.setattr(
        imagehub, "_img_containers_stopped",
        lambda names: not any("h3v2" in str(n) for n in names))
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    imagehub._img_group_release_ref("lease-0")
    assert "/api/cluster/lease/release" not in center.paths()
    imagehub._img_group_release_ref("lease-0")
    assert "/api/cluster/lease/release" in center.paths()
    assert imagehub._img_group_snapshot("lease-0") is None


# ---------------------------------------------------------------------------
# 审查 fix round 3：锁外探针 TOCTOU（release_once 恢复 / adopt 探测状态 token）
# ---------------------------------------------------------------------------

def _blocking_svc_alive(entered, proceed):
    def probe(_k, timeout=2):
        entered.set()
        proceed.wait(3)
        return True
    return probe


def test_release_recovery_aborts_when_state_changes_during_probe(monkeypatch):
    """round3-1：恢复探针期间并发改 superseded/releasing/accepting → 不恢复不覆盖。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_r3a")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx):
        imagehub._img_group_bind_ctx("zimage")
    with imagehub._IMG_GROUPS_LOCK:
        entry = imagehub._IMG_GROUPS["lease-img-a"]
        entry.update(users=0, releasing=True, stopping=True,
                     release_pending=True, release_reason="probe")
        imagehub._img_group_bump_locked(entry)
    renew_calls = []
    monkeypatch.setattr(imagehub, "_img_group_start_renewer",
                        lambda e: renew_calls.append(e))
    entered = threading.Event()
    proceed = threading.Event()
    monkeypatch.setattr(imagehub, "svc_alive",
                        _blocking_svc_alive(entered, proceed))
    result = {}

    def worker():
        try:
            result["done"] = imagehub._img_group_release_current(
                "lease-img-a", 1)
        except Exception as exc:  # noqa: BLE001
            result["err"] = exc

    t = threading.Thread(target=worker)
    t.start()
    assert entered.wait(2)
    with imagehub._IMG_GROUPS_LOCK:
        cur = imagehub._IMG_GROUPS["lease-img-a"]
        cur["superseded_by"] = "lease-other"
        cur["releasing"] = True
        cur["stopping"] = True
        cur["accepting"] = False
        cur["release_reason"] = "svc_stop"
        imagehub._img_group_bump_locked(cur)
    proceed.set()
    t.join(3)
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None
    assert entry["releasing"] is True and entry["stopping"] is True
    assert entry["superseded_by"] == "lease-other"
    assert entry["accepting"] is False
    assert entry["release_reason"] == "svc_stop"
    assert entry["resident"] is True
    assert renew_calls == []
    assert "/api/cluster/lease/release" not in center.paths()


def test_release_recovery_only_for_probe_reason(monkeypatch):
    """round3-1：stop_service/superseded 等主动释放即使服务可探活也不得恢复。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_r3b")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx):
        imagehub._img_group_bind_ctx("zimage")
    for reason in ("svc_stop", "superseded", "revoked", "pending"):
        with imagehub._IMG_GROUPS_LOCK:
            entry = imagehub._IMG_GROUPS["lease-img-a"]
            entry.update(users=0, releasing=True, stopping=True,
                         release_pending=True, release_reason=reason,
                         resident=True, svc="zimage", svc_gpus=[0],
                         superseded_by=None, accepting=True)
            imagehub._img_group_bump_locked(entry)
        renew_calls = []
        monkeypatch.setattr(imagehub, "_img_group_start_renewer",
                            lambda e: renew_calls.append(e))
        assert imagehub._img_group_release_current("lease-img-a", 1) is False
        entry = imagehub._img_group_snapshot("lease-img-a")
        assert entry is not None
        assert entry["releasing"] is True
        assert entry["release_reason"] == reason
        assert renew_calls == []
        assert "/api/cluster/lease/release" not in center.paths()


def test_bind_and_release_svc_mark_release_reason(monkeypatch):
    """round3-1：bind 抢占记 superseded 并清自身 reason；release_svc 记 svc_stop。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center(lease_for=lambda p: "lease-" + p["placement_id"])
    _patch_center(monkeypatch, center)
    monkeypatch.setattr(imagehub, "_img_group_start_release_retry",
                        lambda entry: None)
    hdr_a = _headers(placement_id="plc_rr_a", request_id="req-rra",
                     attempt_id="att-rra", gpus=(0,))
    ctx_a = imagehub._img_adopt_placement(_request(hdr_a), "IMG", "zimage",
                                          backend="direct")
    imagehub._img_placement_tls_clear()
    hdr_b = _headers(placement_id="plc_rr_b", request_id="req-rrb",
                     attempt_id="att-rrb", gpus=(0,))
    ctx_b = imagehub._img_adopt_placement(_request(hdr_b), "IMG", "zimage",
                                          backend="direct")
    imagehub._img_placement_tls_clear()
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx_a):
        imagehub._img_group_bind_ctx("zimage")
    imagehub._img_group_release_ref("lease-plc_rr_a")
    with imagehub._img_placement_scope(ctx_b):
        imagehub._img_group_bind_ctx("zimage")
    old = imagehub._img_group_snapshot("lease-plc_rr_a")
    new = imagehub._img_group_snapshot("lease-plc_rr_b")
    assert old is not None and old["release_reason"] == "superseded"
    assert old["superseded_by"] == "lease-plc_rr_b"
    assert new["release_reason"] is None and new["resident"] is True
    imagehub._img_group_release_svc("zimage")
    new = imagehub._img_group_snapshot("lease-plc_rr_b")
    assert new is not None and new["release_reason"] == "svc_stop"


def test_adopt_aborts_when_state_changes_during_probe(monkeypatch):
    """round3-2：adopt 锁外探针期间状态变化 → 409 冲突且不覆盖新状态。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0],
                             placement_id="plc_r3c", center=center)
    started, stopped = [], []
    _acquire_mocks(monkeypatch, started, stopped)
    with imagehub._img_placement_scope(ctx):
        imagehub.acquire_model("zimage")
    entered = threading.Event()
    proceed = threading.Event()
    monkeypatch.setattr(imagehub, "svc_alive",
                        _blocking_svc_alive(entered, proceed))
    result = {}

    def worker():
        try:
            result["ctx"] = imagehub._img_adopt_placement(
                _request(_headers(placement_id="plc_r3c")), "IMG", "zimage",
                backend="direct")
        except Exception as exc:  # noqa: BLE001
            result["err"] = exc

    t = threading.Thread(target=worker)
    t.start()
    assert entered.wait(2)
    with imagehub._IMG_GROUPS_LOCK:
        cur = imagehub._IMG_GROUPS["lease-img-a"]
        cur["superseded_by"] = "lease-new"
        cur["releasing"] = True
        cur["stopping"] = True
        cur["release_pending"] = True
        cur["accepting"] = False
        cur["release_reason"] = "superseded"
        imagehub._img_group_bump_locked(cur)
        before = imagehub._img_group_state(cur)
    proceed.set()
    t.join(3)
    err = result.get("err")
    assert isinstance(err, imagehub.HTTPException)
    assert err.status_code == 409
    assert not isinstance(err, imagehub.PlacementNotAdmitted)
    after = imagehub._img_group_state(
        imagehub._img_group_snapshot("lease-img-a"))
    assert after == before
    assert after["superseded_by"] == "lease-new"
    assert after["releasing"] is True and after["accepting"] is False
    assert after["users"] == before["users"]


def test_bind_and_release_svc_serialize_with_release_lock(monkeypatch):
    """round3-2：bind_ctx/release_svc 状态变更与 adopt 探针窗口共用释放锁串行。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_r3d")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    lock = imagehub._IMG_GROUP_RELEASE_LOCK
    lock.acquire()
    started = threading.Event()

    def do_bind():
        started.set()
        with imagehub._img_placement_scope(ctx):
            imagehub._img_group_bind_ctx("zimage")

    t = threading.Thread(target=do_bind)
    t.start()
    assert started.wait(2)
    time.sleep(0.15)
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["resident"] is False          # 等待释放锁，尚未变更
    lock.release()
    t.join(3)
    assert imagehub._img_group_snapshot("lease-img-a")["resident"] is True
    # release_svc 同样必须等释放锁
    lock.acquire()
    started2 = threading.Event()

    def do_release_svc():
        started2.set()
        imagehub._img_group_release_svc("zimage")

    t2 = threading.Thread(target=do_release_svc)
    t2.start()
    assert started2.wait(2)
    time.sleep(0.15)
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["releasing"] is False
    lock.release()
    t2.join(3)
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["releasing"] is True
    assert entry["release_reason"] == "svc_stop"


# ---------------------------------------------------------------------------
# 审查 fix round 4：N5 bind 锁外探针状态/停服代次复核
# ---------------------------------------------------------------------------

def test_bind_aborts_when_service_stopped_during_probe_new_entry(monkeypatch):
    """N5：新 adopt 条目 svc=None 时探测期间 stop_service → bind 不得置 resident。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0],
                             placement_id="plc_n5a", center=center)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    entered = threading.Event()
    proceed = threading.Event()
    calls = {"n": 0}

    def probe(_k, timeout=2):
        calls["n"] += 1
        if calls["n"] == 1:
            entered.set()
            proceed.wait(3)
            return True
        return False

    monkeypatch.setattr(imagehub, "svc_alive", probe)
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
    monkeypatch.setattr(imagehub, "_svc_health_set", lambda *_a: None)
    result = {}

    def worker():
        with imagehub._img_placement_scope(ctx):
            result["bound"] = imagehub._img_group_bind_ctx("zimage")

    t = threading.Thread(target=worker)
    t.start()
    assert entered.wait(2)
    imagehub.stop_service("zimage")
    proceed.set()
    t.join(3)
    assert not result.get("bound")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["resident"] is False
    assert entry["svc"] is None and entry["svc_gpus"] == []
    assert entry["never_bound"] is True
    assert entry["releasing"] is False


def test_rebind_aborts_when_release_svc_runs_during_probe(monkeypatch):
    """N5：已绑定条目重绑探测期间 stop/release_svc → bind 不覆盖新释放状态。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0],
                             placement_id="plc_n5b", center=center)
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx):
        imagehub._img_group_bind_ctx("zimage")
    assert imagehub._img_group_snapshot("lease-img-a")["resident"] is True
    monkeypatch.setattr(imagehub, "_img_group_start_release_retry",
                        lambda e: None)
    entered = threading.Event()
    proceed = threading.Event()
    monkeypatch.setattr(imagehub, "svc_alive",
                        _blocking_svc_alive(entered, proceed))
    result = {}

    def worker():
        with imagehub._img_placement_scope(ctx):
            result["bound"] = imagehub._img_group_bind_ctx("zimage")

    t = threading.Thread(target=worker)
    t.start()
    assert entered.wait(2)
    imagehub._img_group_release_svc("zimage")
    proceed.set()
    t.join(3)
    assert not result.get("bound")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["releasing"] is True and entry["stopping"] is True
    assert entry["release_pending"] is True
    assert entry["release_reason"] == "svc_stop"
    assert entry["svc"] == "zimage"


def test_rebind_aborts_when_superseded_during_probe(monkeypatch):
    """N5：重绑探测期间条目被改 superseded → bind 不覆盖新状态。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx, center = _adopt_ctx(monkeypatch, "zimage", [0],
                             placement_id="plc_n5c", center=center)
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx):
        imagehub._img_group_bind_ctx("zimage")
    assert imagehub._img_group_snapshot("lease-img-a")["resident"] is True
    entered = threading.Event()
    proceed = threading.Event()
    monkeypatch.setattr(imagehub, "svc_alive",
                        _blocking_svc_alive(entered, proceed))
    result = {}

    def worker():
        with imagehub._img_placement_scope(ctx):
            result["bound"] = imagehub._img_group_bind_ctx("zimage")

    t = threading.Thread(target=worker)
    t.start()
    assert entered.wait(2)
    with imagehub._IMG_GROUPS_LOCK:
        cur = imagehub._IMG_GROUPS["lease-img-a"]
        cur["releasing"] = True
        cur["stopping"] = True
        cur["release_pending"] = True
        cur["superseded_by"] = "lease-new"
        cur["release_reason"] = "superseded"
        cur["resident"] = True
        imagehub._img_group_bump_locked(cur)
        before = imagehub._img_group_state(cur)
    proceed.set()
    t.join(3)
    assert not result.get("bound")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert imagehub._img_group_state(entry) == before
    assert entry["superseded_by"] == "lease-new"
    assert entry["releasing"] is True
    assert entry["release_pending"] is True
    assert entry["release_reason"] == "superseded"


# ---------------------------------------------------------------------------
# Task11 FN2：IMG/VID 配置变更旧组收敛
# ---------------------------------------------------------------------------

def test_fn2_img_config_change_converges_old_group(monkeypatch):
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    monkeypatch.setattr(imagehub, "_svc_alive_cached", lambda _k: False)
    ctx = imagehub._img_placement_ensure(
        _request(_headers(model="zimage", gpus=(0,))), "IMG", "zimage")
    assert ctx is not None and ctx["lease_id"] == "lease-img-a"
    retries = []
    monkeypatch.setattr(imagehub, "_img_group_start_release_retry",
                        lambda entry=None: retries.append(copy.deepcopy(entry)))
    # 配置变更：模型移出 GPU0 / 禁用
    _configure_model(monkeypatch, "zimage", [1], {"1": 1}, 1)
    imagehub._img_groups_converge_config()
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None
    assert entry["accepting"] is False
    assert entry["stopping"] is True and entry["releasing"] is True
    assert entry["release_reason"] == "config_changed"
    assert retries == []          # users=1 在途未归零
    imagehub._img_group_release_ref("lease-img-a")
    assert len(retries) == 1 and retries[0]["id"] == "lease-img-a"
    # 心跳不再把旧组报告为可用（旧组 shape 已不在配置）
    models = imagehub._node_obs_img_models("IMG", sched_targets={})
    old_gid = ctx["group_id"]
    assert all(e.get("group_id") != old_gid for e in models)


def test_fn2_img_config_release_stops_bound_service(monkeypatch):
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    monkeypatch.setattr(imagehub, "_svc_alive_cached", lambda _k: False)
    ctx = imagehub._img_placement_ensure(
        _request(_headers(model="zimage", gpus=(0,))), "IMG", "zimage")
    with imagehub._IMG_GROUPS_LOCK:
        ent = imagehub._IMG_GROUPS["lease-img-a"]
        ent.update(users=0, resident=True, svc="zimage", svc_gpus=[0],
                   accepting=False, stopping=True, releasing=True,
                   release_reason="config_changed",
                   release_pending=True)
    order = []
    alive = {"zimage": True}
    monkeypatch.setattr(imagehub, "svc_alive",
                        lambda key, timeout=2: bool(alive.get(key, False)))
    monkeypatch.setattr(imagehub, "_pid_on_port_strict", lambda _p: None)
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["zimage"] = [0]

    def fake_stop(key):
        order.append(("stop", key))
        alive[key] = False
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.pop(key, None)

    monkeypatch.setattr(imagehub, "stop_service", fake_stop)
    monkeypatch.setattr(imagehub, "_img_group_release_current",
                        lambda lid, ep: (order.append(("release", lid)),
                                         True)[1])
    ev = threading.Event()
    imagehub._img_group_release_retry("lease-img-a", 1, "lease-img-a", ev)
    assert order == [("stop", "zimage"), ("release", "lease-img-a")]


def test_fn2_img_release_verified_allows_container_takeover_by_new_group(
        monkeypatch):
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    monkeypatch.setattr(imagehub, "_svc_alive_cached", lambda _k: False)
    # 旧组（绑定容器服务）与新组（同服务新卡）并存
    old = imagehub._img_group_new_entry_locked(
        {"placement_id": "plc_old", "model": "zimage", "group_id": "g-old",
         "gpus": [0], "workers": 1, "mem_budget_mb": 0},
        "IMG", {"svc": "zimage", "pool": False, "gpus": [0], "slots": []},
        "lease-old", 1, time.time() + 1800, users=0)
    old.update(resident=True, svc="zimage", svc_gpus=[0], never_bound=False,
               accepting=False, stopping=True, releasing=True,
               release_reason="config_changed")
    new = imagehub._img_group_new_entry_locked(
        {"placement_id": "plc_new", "model": "zimage", "group_id": "g-new",
         "gpus": [1], "workers": 1, "mem_budget_mb": 0},
        "IMG", {"svc": "zimage", "pool": False, "gpus": [1], "slots": []},
        "lease-new", 1, time.time() + 1800, users=1)
    new.update(resident=True, svc="zimage", svc_gpus=[1], never_bound=False)
    # 服务在本组旧卡上已不在驻留；容器仍被新组运行
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["zimage"] = [1]
    monkeypatch.setattr(imagehub, "svc_alive",
                        lambda key, timeout=2: key == "zimage")
    monkeypatch.setattr(imagehub, "_img_containers_stopped", lambda _c: False)
    monkeypatch.setattr(imagehub, "_img_group_gpus_clear", lambda _g: True)
    ok = imagehub._img_group_release_verified(old)
    # 等容器仍运行但旧组卡无计算进程且新 resident 组接管同服务 → 放行
    assert ok is True


def test_img_gpu_release_clear_ignores_other_domain_processes(monkeypatch):
    """IMG 组释放核验只拒绝本域/VID 残留进程；外部 OCR/PA 同卡常驻进程不阻塞。"""
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(8001, 0)])
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["python3", "gradio_app.py", "--port", "7860"])
    assert imagehub._img_group_gpus_clear({0}) is True
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["/opt/conda3/envs/imagegen/bin/python",
                     "/opt/ComfyUI/main.py", "--port", "5568"])
    assert imagehub._img_group_gpus_clear({0}) is False
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["python", "-m", "uvicorn", "qwenimage_server:app"])
    assert imagehub._img_group_gpus_clear({0}) is False
    # 共享模块（k6/k6b 共用 kandinsky6_service:app）也必须被拒绝释放
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["python", "-m", "uvicorn", "kandinsky6_service:app"])
    assert imagehub._img_group_gpus_clear({0}) is False
    monkeypatch.setattr(imagehub, "_read_proc_argv", lambda pid: [])
    assert imagehub._img_group_gpus_clear({0}) is False
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(8001, 1)])
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["/opt/conda3/envs/imagegen/bin/python",
                     "/opt/ComfyUI/main.py"])
    assert imagehub._img_group_gpus_clear({0}) is True
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: None)
    assert imagehub._img_group_gpus_clear({0}) is False


# ---------------------------------------------------------------------------
# 0.39.89：IMG/VID 组干完退租（users==0 立即停止本组资源→核验→中心 release→清账本）
# ---------------------------------------------------------------------------

def _idle_release_setup(monkeypatch, model="zimage", gpus=(0,), domain="IMG",
                        placement_id="plc_idle", lease_id="lease-img-a",
                        svc=None):
    """配置 + adopt + 绑定 resident，返回 (ctx, center, alive)。"""
    _configure_model(monkeypatch, model, list(gpus),
                     {str(g): 1 for g in gpus}, len(gpus), cards=1)
    center = _Center(lease_for=lambda _p: lease_id)
    _patch_center(monkeypatch, center)
    hdr = _headers(domain=domain, model=model, gpus=tuple(gpus),
                   workers=len(gpus), placement_id=placement_id,
                   request_id="req-" + placement_id,
                   attempt_id="att-" + placement_id)
    ctx = imagehub._img_adopt_placement(
        _request(hdr, path="/api/video/generations" if domain == "VID"
                 else "/v1/images/generations"),
        domain, model, backend="direct")
    imagehub._img_placement_tls_clear()
    svc_key = svc or ctx["plan"]["svc"]
    alive = {svc_key: True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS[svc_key] = list(gpus)
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx(svc_key) is True
    entry = imagehub._img_group_snapshot(ctx["lease_id"])
    assert entry is not None and entry["resident"] is True
    assert entry["svc"] == svc_key
    assert entry["users"] == 1
    return ctx, center, alive


def _fake_stop_recorder(monkeypatch, alive, stopped, seen=None):
    """假 stop_service：记录调用时账本状态并模拟服务真正停止。"""
    def fake_stop(svc_key):
        if seen is not None:
            with imagehub._IMG_GROUPS_LOCK:
                seen.append({k: copy.deepcopy(v)
                             for k, v in imagehub._IMG_GROUPS.items()})
        stopped.append(svc_key)
        alive[svc_key] = False
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.pop(svc_key, None)
        try:
            imagehub._svc_health_set(svc_key, False)
        except Exception:
            pass
    monkeypatch.setattr(imagehub, "stop_service", fake_stop)
    return fake_stop


def test_img_idle_release_stops_verifies_releases_and_cleans_threads(monkeypatch):
    """单组 users 1→0：立即 idle releasing/stopping、停本组服务、核验、release、清账本。"""
    _use_real_group_threads(monkeypatch)
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_idle_real")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    with imagehub._IMG_GROUPS_LOCK:
        renew_thread = imagehub._IMG_GROUP_THREADS["lease-img-a"]["renew"]
    assert _wait_until(lambda: renew_thread.is_alive(), 3.0)
    alive = {"zimage": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("zimage") is True
    with imagehub._cond:
        imagehub._state["loaded"] = "zimage"
        imagehub._state["active"] = 0
    stopped = []
    seen = []
    _fake_stop_recorder(monkeypatch, alive, stopped, seen)
    imagehub._img_group_release_ref("lease-img-a")
    assert _wait_until(
        lambda: imagehub._img_group_snapshot("lease-img-a") is None, 3.0)
    assert stopped == ["zimage"]
    assert seen, "释放流程必须实际停止绑定服务"
    during = seen[0].get("lease-img-a")
    assert during is not None
    assert during["users"] == 0
    assert during["releasing"] is True and during["stopping"] is True
    assert during["release_reason"] == "idle"
    releases = [b for p, b in center.calls if p.endswith("/release")]
    assert releases == [{"lease_id": "lease-img-a", "epoch": 1, "domain": "IMG"}]
    assert _wait_until(lambda: not renew_thread.is_alive(), 3.0)
    with imagehub._IMG_GROUPS_LOCK:
        assert "lease-img-a" not in imagehub._IMG_GROUP_STOP
        assert "lease-img-a" not in imagehub._IMG_GROUP_THREADS
    with imagehub._cond:
        assert imagehub._state["loaded"] is None


def test_img_idle_release_waits_for_all_concurrent_refs(monkeypatch):
    """users>1 时任一请求结束不得释放；最后一个引用归零才退租。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    hdr = _headers(placement_id="plc_idle_concurrent")
    ctx1 = imagehub._img_adopt_placement(
        _request(hdr), "IMG", "zimage", backend="direct")
    imagehub._img_placement_tls_clear()
    ctx2 = imagehub._img_adopt_placement(
        _request(hdr), "IMG", "zimage", backend="direct")
    imagehub._img_placement_tls_clear()
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry["users"] == 2
    alive = {"zimage": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx1):
        assert imagehub._img_group_bind_ctx("zimage") is True
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    imagehub._img_group_release_ref("lease-img-a")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["users"] == 1
    assert entry["releasing"] is False and entry["stopping"] is False
    assert entry["resident"] is True
    assert stopped == []
    assert "/api/cluster/lease/release" not in center.paths()
    imagehub._img_group_release_ref("lease-img-a")
    assert stopped == ["zimage"]
    assert imagehub._img_group_snapshot("lease-img-a") is None
    assert [p for p, _b in center.calls if p.endswith("/release")] == [
        "/api/cluster/lease/release"]


def test_img_idle_release_verification_failure_keeps_ledger_for_retry(
        monkeypatch):
    """卸载核验失败：保留账本（releasing/idle），不向中心 release；恢复后可重试成功。"""
    ctx, center, alive = _idle_release_setup(
        monkeypatch, placement_id="plc_idle_fail")
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(9999, 0)])
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["python", "-m", "uvicorn", "zimage_server:app"])
    imagehub._img_group_release_ref("lease-img-a")
    assert stopped == ["zimage"]
    assert "/api/cluster/lease/release" not in center.paths()
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None
    assert entry["users"] == 0
    assert entry["releasing"] is True and entry["stopping"] is True
    assert entry["release_reason"] == "idle"
    # 核验恢复（组卡无本域残留进程）后重试释放通过
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    assert imagehub._img_group_release_current("lease-img-a", 1) is True
    assert [b for p, b in center.calls if p.endswith("/release")] == [
        {"lease_id": "lease-img-a", "epoch": 1, "domain": "IMG"}]
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_img_idle_release_ignores_external_domain_processes(monkeypatch):
    """同卡外部常驻 MinerU/PaddleOCR/TTS 进程不阻塞 IMG 组干完退租。"""
    ctx, center, alive = _idle_release_setup(
        monkeypatch, placement_id="plc_idle_ext")
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    monkeypatch.setattr(
        imagehub, "_tts_gpu_compute_apps",
        lambda: [(8001, 0), (8002, 0), (8003, 0)])

    def argv(pid):
        return {
            8001: ["python3", "gradio_app.py", "--port", "7860"],
            8002: ["python", "-m", "uvicorn", "paddleocr_gateway:app"],
            8003: ["python", "-m", "uvicorn", "tts_service:app"],
        }[int(pid)]

    monkeypatch.setattr(imagehub, "_read_proc_argv", argv)
    imagehub._img_group_release_ref("lease-img-a")
    assert stopped == ["zimage"]
    assert [b for p, b in center.calls if p.endswith("/release")] == [
        {"lease_id": "lease-img-a", "epoch": 1, "domain": "IMG"}]
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_img_idle_release_pool_slot_stops_only_bound_slot(monkeypatch):
    """实例池模型：只停本组绑定的槽位服务，不误停兄弟槽；核验/释放/清账本。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "h3v", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=1)
    center = _Center(lease_for=lambda p: "lease-pool-" + str(p["gpus"][0]))
    _patch_center(monkeypatch, center)
    hdr = _headers(domain="VID", model="h3v", gpus=(1,),
                   placement_id="plc_idle_pool", request_id="req-pool",
                   attempt_id="att-pool")
    ctx = imagehub._img_adopt_placement(
        _request(hdr, path="/api/video/generations"), "VID", "h3v",
        backend="direct")
    imagehub._img_placement_tls_clear()
    assert ctx["plan"]["slots"] == ["h3v2"]
    alive = {"h3v": True, "h3v2": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["h3v"] = [0]
        imagehub._SERVICE_GPUS["h3v2"] = [1]
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("h3v2") is True
    stopped = []
    seen = []
    _fake_stop_recorder(monkeypatch, alive, stopped, seen)
    imagehub._img_group_release_ref("lease-pool-1")
    assert stopped == ["h3v2"]
    assert alive["h3v"] is True
    assert imagehub._SERVICE_GPUS.get("h3v") == [0]
    during = seen[0].get("lease-pool-1")
    assert during["releasing"] is True and during["stopping"] is True
    assert during["release_reason"] == "idle"
    assert [b for p, b in center.calls if p.endswith("/release")] == [
        {"lease_id": "lease-pool-1", "epoch": 1, "domain": "VID"}]
    assert imagehub._img_group_snapshot("lease-pool-1") is None


def test_img_idle_release_pool_slot_busy_not_stopped(monkeypatch):
    """绑定的池槽仍被其它活跃组引用时不得误停，也不得向中心 release。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "h3v", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=1)
    center = _Center(lease_for=lambda _p: "lease-pool-busy")
    _patch_center(monkeypatch, center)
    hdr = _headers(domain="VID", model="h3v", gpus=(1,),
                   placement_id="plc_idle_pool_busy", request_id="req-pb",
                   attempt_id="att-pb")
    ctx = imagehub._img_adopt_placement(
        _request(hdr, path="/api/video/generations"), "VID", "h3v",
        backend="direct")
    imagehub._img_placement_tls_clear()
    alive = {"h3v": True, "h3v2": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["h3v2"] = [1]
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("h3v2") is True
    # 同槽位上有另一个活跃组（users=1）
    meta2 = {"placement_id": "plc_other", "model": "h3v",
             "group_id": _group_id("VID", "h3v", [1]), "gpus": [1],
             "workers": 1, "mem_budget_mb": 0}
    plan2 = {"svc": "h3v", "pool": True, "gpus": [1], "slots": ["h3v2"]}
    with imagehub._IMG_GROUPS_LOCK:
        other = imagehub._img_group_new_entry_locked(
            meta2, "VID", plan2, "lease-other", 1, time.time() + 1800,
            users=1, resident=True)
        other.update(svc="h3v2", svc_gpus=[1], never_bound=False)
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    imagehub._img_group_release_ref("lease-pool-busy")
    assert stopped == []
    assert alive["h3v2"] is True
    assert "/api/cluster/lease/release" not in center.paths()
    entry = imagehub._img_group_snapshot("lease-pool-busy")
    assert entry is not None and entry["releasing"] is True
    assert entry["release_reason"] == "idle"
    other_now = imagehub._img_group_snapshot("lease-other")
    assert other_now is not None and other_now["users"] == 1
    assert other_now["resident"] is True


def test_img_idle_release_comfy_stops_and_releases(monkeypatch):
    """ComfyUI 绑定组：干完退租停 ComfyUI -> 核验 -> 中心整组 release -> 清账本。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "qwen", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=2)
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0, 1])
    running = {"v": True}
    monkeypatch.setattr(imagehub, "_comfy_running",
                        lambda timeout=2: running["v"])
    center = _Center()
    _patch_center(monkeypatch, center)
    hdr = _headers(model="qwen", gpus=(0, 1), workers=2,
                   placement_id="plc_idle_comfy")
    ctx = imagehub._img_adopt_placement(
        _request(hdr), "IMG", "qwen", backend="comfy")
    imagehub._img_placement_tls_clear()
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("comfy") is True
    stopped = []
    seen = []

    def fake_stop_comfy():
        with imagehub._IMG_GROUPS_LOCK:
            seen.append({k: copy.deepcopy(v)
                         for k, v in imagehub._IMG_GROUPS.items()})
        stopped.append("comfy")
        running["v"] = False

    monkeypatch.setattr(imagehub, "_stop_comfy", fake_stop_comfy)
    imagehub._img_group_release_ref("lease-img-a")
    assert stopped == ["comfy"]
    during = seen[0].get("lease-img-a")
    assert during["releasing"] is True and during["stopping"] is True
    assert during["release_reason"] == "idle"
    assert running["v"] is False
    assert [b for p, b in center.calls if p.endswith("/release")] == [
        {"lease_id": "lease-img-a", "epoch": 1, "domain": "IMG"}]
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_img_idle_release_comfy_busy_lock_not_stopped(monkeypatch):
    """ComfyUI 正在被其它请求使用（持有 _comfy_lock）时不得误停，保留账本待重试。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "qwen", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=2)
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0, 1])
    running = {"v": True}
    monkeypatch.setattr(imagehub, "_comfy_running",
                        lambda timeout=2: running["v"])
    center = _Center()
    _patch_center(monkeypatch, center)
    hdr = _headers(model="qwen", gpus=(0, 1), workers=2,
                   placement_id="plc_idle_comfy_busy")
    ctx = imagehub._img_adopt_placement(
        _request(hdr), "IMG", "qwen", backend="comfy")
    imagehub._img_placement_tls_clear()
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("comfy") is True
    stopped = []

    def fake_stop_comfy():
        stopped.append("comfy")
        running["v"] = False

    monkeypatch.setattr(imagehub, "_stop_comfy", fake_stop_comfy)
    assert imagehub._comfy_lock.acquire(blocking=False)
    try:
        imagehub._img_group_release_ref("lease-img-a")
        assert stopped == []
        assert "/api/cluster/lease/release" not in center.paths()
        entry = imagehub._img_group_snapshot("lease-img-a")
        assert entry is not None and entry["release_reason"] == "idle"
    finally:
        imagehub._comfy_lock.release()
    # 锁释放后重试（停止步骤 + 释放）可完成整组释放
    imagehub._img_group_config_release_stop("lease-img-a", 1, "lease-img-a")
    assert stopped == ["comfy"]
    assert imagehub._img_group_release_current("lease-img-a", 1) is True
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_img_idle_release_container_requires_docker_stopped(monkeypatch):
    """容器服务：干完退租停本组容器；docker 未确认停止时 fail-closed 保留账本。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "h3t", [0], {"0": 1}, 1, cards=1)
    center = _Center()
    _patch_center(monkeypatch, center)
    hdr = _headers(model="h3t", gpus=(0,), placement_id="plc_idle_ctr")
    ctx = imagehub._img_adopt_placement(
        _request(hdr), "IMG", "h3t", backend="direct")
    imagehub._img_placement_tls_clear()
    assert ctx["plan"] == {"svc": "h3t", "pool": False, "gpus": [0],
                           "slots": []}
    alive = {"h3t": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["h3t"] = [0]
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("h3t") is True
    stopped = []
    seen = []
    _fake_stop_recorder(monkeypatch, alive, stopped, seen)
    containers_seen = []

    def containers_running(names):
        containers_seen.extend(names)
        return False

    monkeypatch.setattr(imagehub, "_img_containers_stopped",
                        containers_running)
    imagehub._img_group_release_ref("lease-img-a")
    assert stopped == ["h3t"]
    assert "imagehub-h3t" in containers_seen
    assert "/api/cluster/lease/release" not in center.paths()
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["releasing"] is True
    assert entry["release_reason"] == "idle"
    monkeypatch.setattr(imagehub, "_img_containers_stopped",
                        lambda names: True)
    assert imagehub._img_group_release_current("lease-img-a", 1) is True
    assert [b for p, b in center.calls if p.endswith("/release")] == [
        {"lease_id": "lease-img-a", "epoch": 1, "domain": "IMG"}]
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_img_idle_release_does_not_stop_service_used_by_other_active_user(
        monkeypatch):
    """同一服务仍有其它活跃请求/组引用时不得误停，保留本组账本不伪造 release。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center(lease_for=lambda p: "lease-" + p["placement_id"])
    _patch_center(monkeypatch, center)
    ctx_a = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_idle_ot_a")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_idle_ot_b")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    alive = {"zimage": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx_a):
        assert imagehub._img_group_bind_ctx("zimage") is True
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    imagehub._img_group_release_ref("lease-plc_idle_ot_a")
    assert stopped == []
    assert alive["zimage"] is True
    assert "/api/cluster/lease/release" not in center.paths()
    entry = imagehub._img_group_snapshot("lease-plc_idle_ot_a")
    assert entry is not None and entry["releasing"] is True
    assert entry["release_reason"] == "idle"
    # 即使其它组引用消失，只要 _state 显示该服务仍在途（active>0），仍不得误停
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS.pop("lease-plc_idle_ot_b", None)
    with imagehub._cond:
        imagehub._state["loaded"] = "zimage"
        imagehub._state["active"] = 1
    assert imagehub._img_group_config_release_stop(
        "lease-plc_idle_ot_a", 1, "lease-plc_idle_ot_a") is False
    assert stopped == []
    # 在途归零后可停止
    with imagehub._cond:
        imagehub._state["active"] = 0
    assert imagehub._img_group_config_release_stop(
        "lease-plc_idle_ot_a", 1, "lease-plc_idle_ot_a") is True
    assert stopped == ["zimage"]


def test_idle_release_comfy_stop_failure_preserves_comfy_loaded(monkeypatch):
    """ComfyUI 停止未确认时不提前清 comfy_loaded；确认停止后才清理并释放。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "qwen", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=2)
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0, 1])
    running = {"v": True}
    monkeypatch.setattr(imagehub, "_comfy_running",
                        lambda timeout=2: running["v"])
    center = _Center()
    _patch_center(monkeypatch, center)
    hdr = _headers(model="qwen", gpus=(0, 1), workers=2,
                   placement_id="plc_comfy_fail")
    ctx = imagehub._img_adopt_placement(
        _request(hdr), "IMG", "qwen", backend="comfy")
    imagehub._img_placement_tls_clear()
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("comfy") is True
    with imagehub._cond:
        imagehub._state["comfy_loaded"] = "qwen"
    stopped = []
    # 停止调用失败：ComfyUI 仍存活
    monkeypatch.setattr(imagehub, "_stop_comfy",
                        lambda: stopped.append("comfy"))
    imagehub._img_group_release_ref("lease-img-a")
    assert stopped == ["comfy"]
    assert "/api/cluster/lease/release" not in center.paths()
    with imagehub._cond:
        assert imagehub._state["comfy_loaded"] == "qwen"
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["releasing"] is True
    # 停止成功：清 comfy_loaded 并释放
    def good_stop_comfy():
        stopped.append("comfy")
        running["v"] = False

    monkeypatch.setattr(imagehub, "_stop_comfy", good_stop_comfy)
    assert imagehub._img_group_config_release_stop(
        "lease-img-a", 1, "lease-img-a") is True
    with imagehub._cond:
        assert imagehub._state["comfy_loaded"] is None
    assert imagehub._img_group_release_current("lease-img-a", 1) is True
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_legacy_no_placement_keeps_hot_resident_behavior(monkeypatch):
    """无 placement 的 legacy 路径保持原有热驻留：请求结束不停止/不释放服务。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    started, stopped = [], []
    _acquire_mocks(monkeypatch, started, stopped)
    with imagehub._cond:
        imagehub._state["loaded"] = None
        imagehub._state["active"] = 0
    imagehub.acquire_model("zimage")
    imagehub.release_model()
    assert started == ["zimage"]
    assert "zimage" not in stopped
    assert imagehub._IMG_GROUPS == {}
    imagehub.acquire_model("zimage")
    imagehub.release_model()
    assert started == ["zimage"]
    assert "zimage" not in stopped
    with imagehub._cond:
        assert imagehub._state["loaded"] == "zimage"


# ---------------------------------------------------------------------------
# 审查修复（88d0a73 复审）：停止 TOCTOU、探针失败仍停、revoked、状态保留等
# ---------------------------------------------------------------------------

def test_idle_release_stop_window_adopt_rejected_without_extra_center_adopt(
        monkeypatch):
    """停止进行中（stop_in_progress）adopt 同组必须拒绝，不得恢复后发请求。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx0 = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_sw_init")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    alive = {"zimage": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx0):
        assert imagehub._img_group_bind_ctx("zimage") is True
    entered = threading.Event()
    proceed = threading.Event()
    stopped = []

    def blocking_stop(svc_key):
        entered.set()
        proceed.wait(5)
        stopped.append(svc_key)
        alive[svc_key] = False
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.pop(svc_key, None)

    monkeypatch.setattr(imagehub, "stop_service", blocking_stop)
    t = threading.Thread(target=imagehub._img_group_release_ref,
                         args=("lease-img-a",))
    t.start()
    assert entered.wait(3)
    before_calls = len(center.calls)
    with pytest.raises(imagehub.PlacementNotAdmitted) as ei:
        imagehub._img_adopt_placement(
            _request(_headers(placement_id="plc_sw_new")), "IMG", "zimage",
            backend="direct")
    assert ei.value.status_code in (400, 503)
    assert len(center.calls) == before_calls      # 未向中心发起 adopt
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["users"] == 0
    assert entry["releasing"] is True and entry["stopping"] is True
    proceed.set()
    t.join(3)
    assert stopped == ["zimage"]
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_idle_release_adopt_racing_after_center_response_rejected(
        monkeypatch):
    """adopt 中心已成功后本地发现条目正在停止：拒绝恢复且不改写账本。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    base = _Center(lease_for=lambda _p: "lease-img-a")
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_img_group_start_release_retry",
                        lambda entry: None)       # 暂停自动释放，聚焦 adopt 判定
    monkeypatch.setattr(imagehub, "_center_lease_post", base)
    ctx0 = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_race_a")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    monkeypatch.setattr(imagehub, "svc_alive", lambda k, timeout=2: True)
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx0):
        assert imagehub._img_group_bind_ctx("zimage") is True

    def center_wrapper(path, payload, timeout=30):
        if path.endswith("/adopt") and payload.get("placement_id") == "plc_race_b":
            # 模拟 adopt 中心调用期间旧请求结束进入 idle 干完退租
            imagehub._img_group_release_ref("lease-img-a")
        return base(path, payload, timeout)

    monkeypatch.setattr(imagehub, "_center_lease_post", center_wrapper)
    with pytest.raises(imagehub._ImgAdoptUncertain):
        imagehub._img_adopt_placement(
            _request(_headers(placement_id="plc_race_b")), "IMG", "zimage",
            backend="direct")
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None
    assert entry["users"] == 0
    assert entry["releasing"] is True and entry["stopping"] is True
    assert entry["release_reason"] == "idle"
    assert entry["accepting"] is False
    assert imagehub._img_placement_current() is None


def test_idle_release_new_bind_during_stop_window_aborts_and_no_misstop(
        monkeypatch):
    """停止进行中新组 bind 不得接管该服务；停止完成后不得误停新服务。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center(lease_for=lambda p: "lease-" + p["placement_id"])
    _patch_center(monkeypatch, center)
    ctx_a = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_bind_a")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    alive = {"zimage": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx_a):
        assert imagehub._img_group_bind_ctx("zimage") is True
    entered = threading.Event()
    proceed = threading.Event()
    stopped = []

    def blocking_stop(svc_key):
        entered.set()
        proceed.wait(5)
        stopped.append(svc_key)
        alive[svc_key] = False
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.pop(svc_key, None)

    monkeypatch.setattr(imagehub, "stop_service", blocking_stop)
    t = threading.Thread(target=imagehub._img_group_release_ref,
                         args=("lease-plc_bind_a",))
    t.start()
    assert entered.wait(3)
    # 新组（模拟已 adopt 的请求）尝试绑定同一服务：必须被拒绝
    meta_b = {"placement_id": "plc_bind_b", "model": "zimage",
              "group_id": _group_id("IMG", "zimage", [0]), "gpus": [0],
              "workers": 1, "mem_budget_mb": 0}
    plan_b = {"svc": "zimage", "pool": False, "gpus": [0], "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._img_group_new_entry_locked(
            meta_b, "IMG", plan_b, "lease-plc_bind_b", 1,
            time.time() + 1800, users=1)
    ctx_b = {"lease_id": "lease-plc_bind_b", "epoch": 1, "gpus": [0],
             "plan": plan_b}
    with imagehub._img_placement_scope(ctx_b):
        assert imagehub._img_group_bind_ctx("zimage") is False
    entry_b = imagehub._img_group_snapshot("lease-plc_bind_b")
    assert entry_b["resident"] is False and entry_b["never_bound"] is True
    proceed.set()
    t.join(3)
    assert stopped == ["zimage"]
    # 停止线程不得把新组服务误停/新组也未被标成已绑定
    assert imagehub._img_group_snapshot("lease-plc_bind_b")["resident"] is False
    assert imagehub._img_group_snapshot("lease-plc_bind_a") is None


def test_idle_release_stop_final_recheck_aborts_when_new_group_binds(
        monkeypatch):
    """停止探针窗口内新组完成 bind：最终复核不得再停该服务（不误停）。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center(lease_for=lambda p: "lease-" + p["placement_id"])
    _patch_center(monkeypatch, center)
    ctx_a = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_re_a")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    monkeypatch.setattr(imagehub, "svc_alive", lambda k, timeout=2: True)
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx_a):
        assert imagehub._img_group_bind_ctx("zimage") is True
    entered = threading.Event()
    proceed = threading.Event()
    calls = {"n": 0}

    def flaky_alive(k, timeout=2):
        calls["n"] += 1
        if calls["n"] == 1:
            entered.set()
            proceed.wait(5)
        return True

    monkeypatch.setattr(imagehub, "svc_alive", flaky_alive)
    stopped = []
    monkeypatch.setattr(imagehub, "stop_service", lambda k: stopped.append(k))
    t = threading.Thread(target=imagehub._img_group_release_ref,
                         args=("lease-plc_re_a",))
    t.start()
    assert entered.wait(3)
    # 窗口内新组（已 adopt 的在途请求）直接完成 bind：不得被随后停止误杀
    meta_b = {"placement_id": "plc_re_b", "model": "zimage",
              "group_id": _group_id("IMG", "zimage", [0]), "gpus": [0],
              "workers": 1, "mem_budget_mb": 0}
    plan_b = {"svc": "zimage", "pool": False, "gpus": [0], "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._img_group_new_entry_locked(
            meta_b, "IMG", plan_b, "lease-plc_re_b", 1,
            time.time() + 1800, users=1)
    ctx_b = {"lease_id": "lease-plc_re_b", "epoch": 1, "gpus": [0],
             "plan": plan_b}
    with imagehub._img_placement_scope(ctx_b):
        assert imagehub._img_group_bind_ctx("zimage") is True
    proceed.set()
    t.join(3)
    assert stopped == []                    # 探针窗口内条目已被接管/释放，不得停服务
    entry_b = imagehub._img_group_snapshot("lease-plc_re_b")
    assert entry_b is not None and entry_b["resident"] is True
    assert entry_b["svc"] == "zimage"


def test_idle_release_container_running_health_false_still_stops(monkeypatch):
    """容器 Running 但健康探针 False：仍必须调用 stop_service 并按确认结果释放。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "h3t", [0], {"0": 1}, 1, cards=1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(model="h3t", gpus=(0,), placement_id="plc_h_false")),
        "IMG", "h3t", backend="direct")
    imagehub._img_placement_tls_clear()
    alive = {"h3t": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["h3t"] = [0]
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("h3t") is True
    # 绑定后健康探针失效，但容器仍在 Running
    alive["h3t"] = False
    cstate = {"running": True}
    monkeypatch.setattr(
        imagehub, "_img_containers_stopped",
        lambda names: (not cstate["running"]) if names else True)
    monkeypatch.setattr(imagehub, "_pid_on_port_strict", lambda port: None)
    monkeypatch.setattr(imagehub, "_read_pid", lambda k: None)
    stopped = []

    def fake_stop(svc_key):
        stopped.append(svc_key)
        cstate["running"] = False
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.pop(svc_key, None)

    monkeypatch.setattr(imagehub, "stop_service", fake_stop)
    imagehub._img_group_release_ref("lease-img-a")
    assert stopped == ["h3t"]
    assert cstate["running"] is False
    assert [b for p, b in center.calls if p.endswith("/release")] == [
        {"lease_id": "lease-img-a", "epoch": 1, "domain": "IMG"}]
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_idle_release_health_false_but_pid_alive_still_stops(monkeypatch):
    """健康探针 False 但 pidfile 进程仍存活：仍必须调用 stop_service。"""
    ctx, center, alive = _idle_release_setup(
        monkeypatch, placement_id="plc_pid_h")
    alive["zimage"] = False
    pstate = {"alive": True}
    monkeypatch.setattr(imagehub, "_read_pid",
                        lambda k: 4321 if pstate["alive"] else None)
    monkeypatch.setattr(imagehub, "_pid_matches", lambda pid, key: True)
    monkeypatch.setattr(imagehub, "_pid_exited",
                        lambda pid, starttime=None: not pstate["alive"])
    monkeypatch.setattr(imagehub, "_pid_on_port_strict", lambda port: None)
    stopped = []

    def fake_stop(svc_key):
        stopped.append(svc_key)
        pstate["alive"] = False
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.pop(svc_key, None)

    monkeypatch.setattr(imagehub, "stop_service", fake_stop)
    imagehub._img_group_release_ref("lease-img-a")
    assert stopped == ["zimage"]
    assert "/api/cluster/lease/release" in center.paths()
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_idle_release_comfy_health_false_but_process_present_still_stops(
        monkeypatch):
    """ComfyUI /system_stats 不通但进程仍在：仍调用停止并确认后释放。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "qwen", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=2)
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0, 1])
    running = {"v": True}
    monkeypatch.setattr(imagehub, "_comfy_running",
                        lambda timeout=2: running["v"])
    center = _Center()
    _patch_center(monkeypatch, center)
    hdr = _headers(model="qwen", gpus=(0, 1), workers=2,
                   placement_id="plc_comfy_h")
    ctx = imagehub._img_adopt_placement(
        _request(hdr), "IMG", "qwen", backend="comfy")
    imagehub._img_placement_tls_clear()
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("comfy") is True
    # 探针失效但进程仍存在
    running["v"] = False
    pstate = {"present": True}
    monkeypatch.setattr(imagehub, "_img_comfy_process_present",
                        lambda: pstate["present"])
    stopped = []

    def fake_stop_comfy():
        stopped.append("comfy")
        pstate["present"] = False

    monkeypatch.setattr(imagehub, "_stop_comfy", fake_stop_comfy)
    imagehub._img_group_release_ref("lease-img-a")
    assert stopped == ["comfy"]
    assert "/api/cluster/lease/release" in center.paths()
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_stop_comfy_impl_forces_systemctl_stop_when_health_probe_false(
        monkeypatch):
    """_stop_comfy_impl 在 /system_stats 不通但进程存在时也必须 systemctl stop。"""
    pstate = {"present": True}
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: False)
    monkeypatch.setattr(imagehub, "_img_comfy_process_present",
                        lambda: pstate["present"])
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if "stop" in cmd:
            pstate["present"] = False
        r = mock.Mock()
        r.returncode = 0
        r.stdout = ""
        r.stderr = ""
        return r

    monkeypatch.setattr(imagehub.subprocess, "run", fake_run)
    monkeypatch.setattr(imagehub.time, "sleep", lambda _t: None)
    imagehub._stop_comfy_impl()
    assert any("stop" in c and any("comfyui-h3" in str(x) for x in c)
               for c in calls)
    assert pstate["present"] is False


def test_revoked_resident_group_stops_and_releases_after_last_ref(
        monkeypatch):
    """keepalive 4xx 标记 revoked 的驻留组：最后引用归零也必须停服并释放。"""
    ctx, center, alive = _idle_release_setup(
        monkeypatch, placement_id="plc_revoked")
    err = urllib.error.HTTPError(
        "https://center/api/cluster/lease/renew", 409, "revoked", {}, None)

    def center_call(path, payload, timeout=30):
        if path.endswith("/renew"):
            raise err
        return center(path, payload, timeout)

    monkeypatch.setattr(imagehub, "_center_lease_post", center_call)
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUP_STOP["lease-img-a"] = _FakeEvent([False])
    imagehub._img_group_keepalive("lease-img-a", 1)
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["release_reason"] == "revoked"
    assert entry["users"] == 1
    assert "/api/cluster/lease/release" not in center.paths()
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    imagehub._img_group_release_ref("lease-img-a")
    assert stopped == ["zimage"]
    assert [b for p, b in center.calls if p.endswith("/release")] == [
        {"lease_id": "lease-img-a", "epoch": 1, "domain": "IMG"}]
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_revoked_resident_group_users_zero_starts_release_immediately(
        monkeypatch):
    """keepalive 4xx 时驻留组 users==0：立即启动释放重试（停服->核验->release）。"""
    ctx, center, alive = _idle_release_setup(
        monkeypatch, placement_id="plc_revoked0")
    # 模拟已无在途引用但尚未释放的驻留组
    with imagehub._IMG_GROUPS_LOCK:
        ent = imagehub._IMG_GROUPS["lease-img-a"]
        ent["users"] = 0
        imagehub._img_group_bump_locked(ent)
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    err = urllib.error.HTTPError(
        "https://center/api/cluster/lease/renew", 409, "revoked", {}, None)

    def center_call(path, payload, timeout=30):
        if path.endswith("/renew"):
            raise err
        return center(path, payload, timeout)

    monkeypatch.setattr(imagehub, "_center_lease_post", center_call)
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUP_STOP["lease-img-a"] = _FakeEvent([False])
    imagehub._img_group_keepalive("lease-img-a", 1)
    assert stopped == ["zimage"]
    assert [b for p, b in center.calls if p.endswith("/release")] == [
        {"lease_id": "lease-img-a", "epoch": 1, "domain": "IMG"}]
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_idle_release_stop_failure_preserves_loaded_and_gpu_record_until_retry(
        monkeypatch):
    """停止未确认时不清理 loaded/SERVICE_GPUS；确认停止后才清理并释放。"""
    ctx, center, alive = _idle_release_setup(
        monkeypatch, placement_id="plc_stop_fail")
    with imagehub._cond:
        imagehub._state["loaded"] = "zimage"
        imagehub._state["active"] = 0
    stopped = []

    def failing_stop(svc_key):
        stopped.append(svc_key)
        # 模拟 stop_service 失败：服务仍健康存活，不清理任何状态

    monkeypatch.setattr(imagehub, "stop_service", failing_stop)
    imagehub._img_group_release_ref("lease-img-a")
    assert stopped == ["zimage"]
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["releasing"] is True
    assert entry["release_reason"] == "idle"
    with imagehub._cond:
        assert imagehub._state["loaded"] == "zimage"
    assert imagehub._SERVICE_GPUS.get("zimage") == [0]
    assert "/api/cluster/lease/release" not in center.paths()
    # 重试：这次真的停掉
    good = []

    def good_stop(svc_key):
        good.append(svc_key)
        alive[svc_key] = False
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.pop(svc_key, None)

    monkeypatch.setattr(imagehub, "stop_service", good_stop)
    assert imagehub._img_group_config_release_stop(
        "lease-img-a", 1, "lease-img-a") is True
    with imagehub._cond:
        assert imagehub._state["loaded"] is None
    assert imagehub._img_group_release_current("lease-img-a", 1) is True
    assert imagehub._img_group_snapshot("lease-img-a") is None
    assert good == ["zimage"]


def test_stop_service_failure_keeps_gpu_record_and_skips_release_notify(
        monkeypatch):
    """真实 stop_service 未确认容器停止：返回 False、保留 _SERVICE_GPUS、不释放组。"""
    real_stop = imagehub.stop_service
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["h3t"] = [0]
    monkeypatch.setattr(imagehub, "_img_containers_stopped",
                        lambda _c: False)        # 容器仍 Running
    monkeypatch.setattr(imagehub, "svc_alive",
                        lambda _k, timeout=2: False)
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
    monkeypatch.setattr(imagehub, "_pid_on_port_strict", lambda _p: None)
    notified = []
    monkeypatch.setattr(imagehub, "_img_group_release_svc",
                        lambda k: notified.append(k))

    def fake_run(cmd, **kwargs):
        r = mock.Mock()
        r.returncode = 1
        r.stdout = ""
        r.stderr = "docker stop failed"
        return r

    monkeypatch.setattr(imagehub.subprocess, "run", fake_run)
    assert real_stop("h3t") is False
    assert imagehub._SERVICE_GPUS.get("h3t") == [0]
    assert notified == []


def test_idle_release_unknown_gpu_record_fail_closed_stop_protection(
        monkeypatch):
    """实际用卡未知且进程仍存活：不得停服（fail-closed 保护）；确认无进程后才可释放。"""
    ctx, center, alive = _idle_release_setup(
        monkeypatch, placement_id="plc_unknown_gpu")
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS.pop("zimage", None)
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    imagehub._img_group_release_ref("lease-img-a")
    assert stopped == []
    assert "/api/cluster/lease/release" not in center.paths()
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["releasing"] is True
    # 确认进程不存在后（实际用卡仍未知）允许释放
    alive["zimage"] = False
    assert imagehub._img_group_config_release_stop(
        "lease-img-a", 1, "lease-img-a") is True
    assert stopped == []
    assert imagehub._img_group_release_current("lease-img-a", 1) is True


def test_idle_release_plan_slots_only_busy_not_stopped(monkeypatch):
    """其它在途组仅通过 plan_slots 占用槽位（尚未绑定 svc）时不得误停。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "h3v", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=1)
    center = _Center(lease_for=lambda _p: "lease-plan-busy")
    _patch_center(monkeypatch, center)
    hdr = _headers(domain="VID", model="h3v", gpus=(1,),
                   placement_id="plc_plan_busy", request_id="req-pb2",
                   attempt_id="att-pb2")
    ctx = imagehub._img_adopt_placement(
        _request(hdr, path="/api/video/generations"), "VID", "h3v",
        backend="direct")
    imagehub._img_placement_tls_clear()
    alive = {"h3v": True, "h3v2": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["h3v2"] = [1]
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("h3v2") is True
    meta2 = {"placement_id": "plc_plan_other", "model": "h3v",
             "group_id": _group_id("VID", "h3v", [1]), "gpus": [1],
             "workers": 1, "mem_budget_mb": 0}
    plan2 = {"svc": "h3v", "pool": True, "gpus": [1], "slots": ["h3v2"]}
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._img_group_new_entry_locked(
            meta2, "VID", plan2, "lease-plan-other", 1,
            time.time() + 1800, users=1)
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    imagehub._img_group_release_ref("lease-plan-busy")
    assert stopped == []
    assert alive["h3v2"] is True
    assert "/api/cluster/lease/release" not in center.paths()
    assert imagehub._img_group_snapshot("lease-plan-busy")["releasing"] is True


def test_idle_release_does_not_stop_while_switching_or_service_lock_held(
        monkeypatch):
    """_state switching/target 与启动中服务锁保护：停止步骤不得并发停新启动服务。"""
    ctx, center, alive = _idle_release_setup(
        monkeypatch, placement_id="plc_switching")
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    with imagehub._cond:
        imagehub._state["switching"] = True
        imagehub._state["target"] = "zimage"
    imagehub._img_group_release_ref("lease-img-a")
    assert stopped == []
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["releasing"] is True
    with imagehub._cond:
        imagehub._state["switching"] = False
        imagehub._state["target"] = None
    # 启动中（持有服务启动/停止互斥锁）：busy 跳过
    lock = imagehub._img_svc_lock("zimage")
    acquired = threading.Event()
    release = threading.Event()

    def holder():
        with lock:
            acquired.set()
            release.wait(3)

    t = threading.Thread(target=holder)
    t.start()
    assert acquired.wait(2)
    assert imagehub._img_group_config_release_stop(
        "lease-img-a", 1, "lease-img-a") is False
    assert stopped == []
    release.set()
    t.join(3)
    # 锁释放后可停止
    assert imagehub._img_group_config_release_stop(
        "lease-img-a", 1, "lease-img-a") is True
    assert stopped == ["zimage"]


def test_release_retry_skips_verification_when_stop_busy(monkeypatch):
    """停止步骤 busy/failed 时本轮不得运行完整卸载核验（避免每 5s nvidia-smi/docker）。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center(lease_for=lambda p: "lease-" + p["placement_id"])
    _patch_center(monkeypatch, center)
    ctx_a = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_busy_a")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    ctx_b = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_busy_b")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    alive = {"zimage": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx_a):
        assert imagehub._img_group_bind_ctx("zimage") is True
    with imagehub._IMG_GROUPS_LOCK:
        ent = imagehub._IMG_GROUPS["lease-plc_busy_a"]
        ent.update(users=0, releasing=True, stopping=True,
                   release_pending=True, release_reason="idle",
                   accepting=False)
        imagehub._img_group_bump_locked(ent)
    verified = []
    monkeypatch.setattr(
        imagehub, "_img_group_release_verified",
        lambda e: verified.append(e.get("id")) or False)
    ev = _FakeEvent([True])
    imagehub._img_group_release_retry("lease-plc_busy_a", 1,
                                      "lease-plc_busy_a", ev)
    assert verified == []


def test_idle_release_real_threads_concurrent_refs(monkeypatch):
    """真实线程下 users>1：任一引用结束不释放，最后一个归零才后台释放。"""
    _use_real_group_threads(monkeypatch)
    ctx, center, alive = _idle_release_setup(
        monkeypatch, placement_id="plc_real_refs")
    # 再 adopt 同租约 -> users=2
    imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_real_refs")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    assert imagehub._img_group_snapshot("lease-img-a")["users"] == 2
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    imagehub._img_group_release_ref("lease-img-a")
    time.sleep(0.15)
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["users"] == 1
    assert entry["releasing"] is False and entry["stopping"] is False
    assert stopped == []
    assert "/api/cluster/lease/release" not in center.paths()
    imagehub._img_group_release_ref("lease-img-a")
    assert _wait_until(
        lambda: imagehub._img_group_snapshot("lease-img-a") is None, 3.0)
    assert stopped == ["zimage"]
    assert "/api/cluster/lease/release" in center.paths()


# ---------------------------------------------------------------------------
# 复审 fix 2：池槽占用恢复/快路径 busy/GPU 残留/Comfy 探测/h3 共享端口
# ---------------------------------------------------------------------------

def _pool_setup_slot1(monkeypatch, placement_id, lease_id):
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "h3v", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=1)
    center = _Center(lease_for=lambda _p: lease_id)
    _patch_center(monkeypatch, center)
    hdr = _headers(domain="VID", model="h3v", gpus=(1,),
                   placement_id=placement_id, request_id="req-" + placement_id,
                   attempt_id="att-" + placement_id)
    ctx = imagehub._img_adopt_placement(
        _request(hdr, path="/api/video/generations"), "VID", "h3v",
        backend="direct")
    imagehub._img_placement_tls_clear()
    assert ctx["plan"]["slots"] == ["h3v2"]
    alive = {"h3v": True, "h3v2": True}
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=2: bool(alive.get(k, False)))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["h3v"] = [0]
        imagehub._SERVICE_GPUS["h3v2"] = [1]
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("h3v2") is True
    return ctx, center, alive


def test_idle_release_pool_slot_active_and_legacy_acquire_not_stopped(
        monkeypatch):
    """SlotPool 槽位活跃/legacy 排队获槽窗口：不得误停活跃池槽服务。"""
    ctx, center, alive = _pool_setup_slot1(
        monkeypatch, "plc_pool_act", "lease-pool-act")
    # 兄弟槽/全局 active 不再阻塞本槽状态判定；仅本槽 SlotPool 占用才 BUSY
    with imagehub._cond:
        imagehub._state["loaded"] = "h3v"
        imagehub._state["active"] = 1
    assert imagehub._img_state_svc_busy("h3v2") is False
    with imagehub._cond:
        imagehub._state["loaded"] = None
        imagehub._state["active"] = 0
    # legacy 任务先占住 h3v2 槽位（模拟排队获槽窗口内开始运行）
    holder = imagehub._TELA_POOL.acquire(
        timeout=1, match=lambda s: s == "h3v2")
    assert imagehub._img_state_svc_busy("h3v2") is True
    acquired = {}
    waiter_ready = threading.Event()

    def legacy_waiter():
        waiter_ready.set()
        try:
            acquired["slot"] = imagehub._TELA_POOL.acquire(
                timeout=2, match=lambda s: s == "h3v2")
        except Exception as exc:  # noqa: BLE001
            acquired["err"] = exc

    t = threading.Thread(target=legacy_waiter, daemon=True)
    t.start()
    assert waiter_ready.wait(1)
    time.sleep(0.05)
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    try:
        with imagehub._cond:
            imagehub._state["loaded"] = "h3v"
            imagehub._state["active"] = 1
        imagehub._img_group_release_ref("lease-pool-act")
        assert stopped == []
        assert "/api/cluster/lease/release" not in center.paths()
        entry = imagehub._img_group_snapshot("lease-pool-act")
        assert entry is not None and entry["releasing"] is True
        # 释放占槽后等待中的 legacy 立即获槽：窗口内仍不得误停该槽
        imagehub._TELA_POOL.release(holder)
        t.join(3)
        assert acquired.get("slot") == "h3v2"
        assert imagehub._img_pool_slot_active("h3v2") is True
        with imagehub._cond:
            imagehub._state["loaded"] = "h3v"
            imagehub._state["active"] = 1
        assert imagehub._img_group_config_release_stop(
            "lease-pool-act", 1, "lease-pool-act") is False
        assert stopped == []
    finally:
        imagehub._TELA_POOL.release(holder)
        if acquired.get("slot"):
            imagehub._TELA_POOL.release(acquired["slot"])
        with imagehub._cond:
            imagehub._state["loaded"] = None
            imagehub._state["active"] = 0
    # 池空闲后允许停止并释放（只停本组槽位）
    assert imagehub._img_group_config_release_stop(
        "lease-pool-act", 1, "lease-pool-act") is True
    assert stopped == ["h3v2"]
    assert imagehub._img_group_release_current("lease-pool-act", 1) is True
    assert imagehub._img_group_snapshot("lease-pool-act") is None


def test_idle_release_already_stopped_fast_path_respects_busy_and_lock(
        monkeypatch):
    """ALREADY 快速路径同样检查 switching/starting/服务锁，不得清理新启动服务状态。"""
    ctx, center, alive = _idle_release_setup(
        monkeypatch, placement_id="plc_already_busy")
    # 所有资源信号均显示已停止
    alive["zimage"] = False
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
    monkeypatch.setattr(imagehub, "_pid_on_port_strict", lambda _p: None)
    with imagehub._cond:
        imagehub._state["loaded"] = "zimage"
        imagehub._state["active"] = 0
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    with imagehub._cond:
        imagehub._state["switching"] = True
        imagehub._state["target"] = "zimage"
    imagehub._img_group_release_ref("lease-img-a")
    assert stopped == []
    assert imagehub._SERVICE_GPUS.get("zimage") == [0]
    with imagehub._cond:
        assert imagehub._state["loaded"] == "zimage"
        imagehub._state["switching"] = False
        imagehub._state["target"] = None
    # 服务锁被占（启动中）同样 BUSY，不清理状态
    lock = imagehub._img_svc_lock("zimage")
    held = threading.Event()
    release = threading.Event()

    def lock_holder():
        with lock:
            held.set()
            release.wait(3)

    t = threading.Thread(target=lock_holder, daemon=True)
    t.start()
    assert held.wait(2)
    assert imagehub._img_group_config_release_stop(
        "lease-img-a", 1, "lease-img-a") is False
    assert imagehub._SERVICE_GPUS.get("zimage") == [0]
    with imagehub._cond:
        assert imagehub._state["loaded"] == "zimage"
    release.set()
    t.join(3)
    # 启动计数保护
    with imagehub._IMG_SVC_STARTING_LOCK:
        imagehub._IMG_SVC_STARTING["zimage"] = 1
    assert imagehub._img_group_config_release_stop(
        "lease-img-a", 1, "lease-img-a") is False
    assert imagehub._SERVICE_GPUS.get("zimage") == [0]
    with imagehub._IMG_SVC_STARTING_LOCK:
        imagehub._IMG_SVC_STARTING.pop("zimage", None)
    # 空闲且确认停止：ALREADY 清理状态并允许释放
    assert imagehub._img_group_config_release_stop(
        "lease-img-a", 1, "lease-img-a") is True
    assert imagehub._img_group_snapshot("lease-img-a") is not None
    assert "zimage" not in imagehub._SERVICE_GPUS
    with imagehub._cond:
        assert imagehub._state["loaded"] is None
    assert imagehub._img_group_release_current("lease-img-a", 1) is True
    assert imagehub._img_group_snapshot("lease-img-a") is None
    assert stopped == []


def test_idle_release_gpu_residual_process_triggers_stop(monkeypatch):
    """四类信号全停但组卡仍有本服务 GPU 进程：必须触发 stop，残留未清不 release。"""
    ctx, center, alive = _idle_release_setup(
        monkeypatch, placement_id="plc_gpu_residual")
    alive["zimage"] = False
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
    monkeypatch.setattr(imagehub, "_pid_on_port_strict", lambda _p: None)
    monkeypatch.setattr(imagehub, "_img_group_service_owner_pids",
                        lambda _s: set())
    apps = {"v": [(4321, 0)]}
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: list(apps["v"]))
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["python", "-m", "uvicorn", "zimage_server:app"]
        if int(pid) == 4321 else [])
    stopped = []

    def stop_without_clearing(svc_key):
        stopped.append(svc_key)
        # 停止未确认：保留 _SERVICE_GPUS 记录（与真实 stop_service 失败一致）

    monkeypatch.setattr(imagehub, "stop_service", stop_without_clearing)
    imagehub._img_group_release_ref("lease-img-a")
    assert stopped == ["zimage"]
    assert "/api/cluster/lease/release" not in center.paths()
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None and entry["releasing"] is True

    def stop_clearing_gpu(svc_key):
        stopped.append(svc_key)
        apps["v"] = []
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.pop(svc_key, None)

    monkeypatch.setattr(imagehub, "stop_service", stop_clearing_gpu)
    assert imagehub._img_group_config_release_stop(
        "lease-img-a", 1, "lease-img-a") is True
    assert stopped == ["zimage", "zimage"]
    assert imagehub._img_group_release_current("lease-img-a", 1) is True
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_idle_release_pool_already_fast_path_respects_pool_active(monkeypatch):
    """池槽 ALREADY 快速路径在槽位被 legacy 占用时不得清理状态。"""
    ctx, center, alive = _pool_setup_slot1(
        monkeypatch, "plc_pool_already", "lease-pool-already")
    alive["h3v2"] = False
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
    monkeypatch.setattr(imagehub, "_pid_on_port_strict", lambda _p: None)
    slot = imagehub._TELA_POOL.acquire(timeout=1, match=lambda s: s == "h3v2")
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    try:
        imagehub._img_group_release_ref("lease-pool-already")
        assert stopped == []
        assert imagehub._SERVICE_GPUS.get("h3v2") == [1]
        assert imagehub._img_group_snapshot("lease-pool-already") is not None
    finally:
        imagehub._TELA_POOL.release(slot)
    assert imagehub._img_group_config_release_stop(
        "lease-pool-already", 1, "lease-pool-already") is True
    assert stopped == []
    assert "h3v2" not in imagehub._SERVICE_GPUS
    assert imagehub._img_group_release_current("lease-pool-already", 1) is True


def test_comfy_process_present_fast_stopped_without_gpu_scan(monkeypatch):
    """unit 明确 inactive 且 /proc 无 ComfyUI 进程：快速判停，不调 nvidia-smi/不 wait。"""
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: False)
    monkeypatch.setattr(imagehub, "_img_comfy_unit_state", lambda: False)
    monkeypatch.setattr(imagehub, "_img_comfy_proc_scan", lambda: False)
    monkeypatch.setattr(
        imagehub, "_tts_gpu_compute_apps",
        lambda: (_ for _ in ()).throw(AssertionError("不应调用 nvidia-smi")))
    assert imagehub._img_comfy_process_state() == "stopped"
    assert imagehub._img_comfy_process_present() is False
    # unit 明确 inactive 但 /proc 发现 ComfyUI 进程（手工启动）仍判存在
    monkeypatch.setattr(imagehub, "_img_comfy_proc_scan", lambda: True)
    assert imagehub._img_comfy_process_state() == "running"
    assert imagehub._img_comfy_process_present() is True
    monkeypatch.setattr(imagehub, "_img_comfy_proc_scan", lambda: False)
    calls = []
    monkeypatch.setattr(
        imagehub.subprocess, "run",
        lambda *a, **k: calls.append(a) or mock.Mock(
            returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(imagehub.time, "sleep",
                        lambda t: calls.append(("sleep", t)))
    imagehub._stop_comfy_impl()
    assert calls == []


def test_comfy_process_unknown_short_wait_not_60s(monkeypatch):
    """ComfyUI 进程探测未知：systemctl stop 后短超时退出并节流告警，不等 60s。"""
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: False)
    monkeypatch.setattr(imagehub, "_img_comfy_unit_state", lambda: None)
    monkeypatch.setattr(imagehub, "_img_comfy_proc_scan", lambda: None)
    assert imagehub._img_comfy_process_state() == "unknown"
    assert imagehub._img_comfy_process_present() is True
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return mock.Mock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(imagehub.subprocess, "run", fake_run)
    clock = {"t": 1000.0}
    monkeypatch.setattr(imagehub.time, "time", lambda: clock["t"])
    monkeypatch.setattr(
        imagehub.time, "sleep", lambda dt: clock.__setitem__(
            "t", clock["t"] + float(dt)))
    warns = []
    monkeypatch.setattr(imagehub.logger, "warning",
                        lambda msg, *a, **k: warns.append(str(msg)))
    imagehub._IMG_COMFY_WARN_LAST.clear()
    imagehub._stop_comfy_impl()
    assert any("stop" in c for c in calls)
    assert clock["t"] - 1000.0 < 10.0      # 短超时，不阻塞 60s
    assert len(warns) == 1                 # 未知状态短确认后只告警一次
    # 重复调用告警节流（同一 key）
    imagehub._img_comfy_warn_throttled("stop", "second")
    assert len(warns) == 1


def test_h3_port_shared_with_comfyui_attributed_by_argv(monkeypatch):
    """h3 与 ComfyUI 共用 5568：ComfyUI 监听不算 h3 存活，h3 自身监听才算。"""
    monkeypatch.setattr(imagehub, "svc_alive", lambda k, timeout=2: False)
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
    monkeypatch.setattr(imagehub, "_pid_on_port_strict", lambda _p: 7777)
    monkeypatch.setattr(imagehub, "_pid_matches", lambda pid, key: False)
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["/opt/conda3/envs/imagegen/bin/python",
                     "/opt/ComfyUI/main.py", "--port", "5568"])
    assert imagehub._img_service_port_listening("h3") is False
    st = imagehub._img_service_runtime_state("h3")
    assert st["stopped"] is True and st["present"] is False
    called = []
    monkeypatch.setattr(
        imagehub.subprocess, "run",
        lambda *a, **k: called.append(a) or mock.Mock(
            returncode=0, stdout="", stderr=""))
    notified = []
    monkeypatch.setattr(imagehub, "_img_group_release_svc",
                        lambda k: notified.append(k))
    monkeypatch.setattr(imagehub, "_img_service_starting", lambda k: False)
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["h3"] = [0, 1]
    assert imagehub.stop_service("h3") is True
    assert called == []                    # 已确认停止，不再 docker/systemctl/port fallback
    assert notified == ["h3"]
    assert "h3" not in imagehub._SERVICE_GPUS
    # 本服务进程监听 5568（如 sd-server）才计为 h3 存活
    monkeypatch.setattr(imagehub, "_pid_matches",
                        lambda pid, key: key == "h3")
    assert imagehub._img_service_port_listening("h3") is True
    st2 = imagehub._img_service_runtime_state("h3")
    assert st2["stopped"] is False and st2["present"] is True


# ---------------------------------------------------------------------------
# 自动安全审查补丁：Comfy fail-closed、ALREADY pidfile 身份、pidfile 读取异常
# ---------------------------------------------------------------------------

def test_comfy_unit_unknown_states_fail_closed_present(monkeypatch):
    """unit unknown/maintenance/空/systemctl异常 均按 unknown/present；仅明确停且无进程才 stopped。"""
    real_unit_state = imagehub._img_comfy_unit_state
    real_proc_scan = imagehub._img_comfy_proc_scan
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: False)
    monkeypatch.setattr(imagehub, "_img_comfy_proc_scan", lambda: False)
    for out in ("unknown", "maintenance", "", "weird-state"):
        def fake_run(cmd, _out=out, **kwargs):
            if "is-active" in cmd:
                return mock.Mock(returncode=0, stdout=_out, stderr="")
            return mock.Mock(returncode=1, stdout="", stderr="")
        monkeypatch.setattr(imagehub.subprocess, "run", fake_run)
        assert imagehub._img_comfy_unit_state() is None
        assert imagehub._img_comfy_unit_active() is True
        assert imagehub._img_comfy_process_state() == "unknown"
        assert imagehub._img_comfy_process_present() is True

    def broken_run(*a, **k):
        raise RuntimeError("systemctl broken")

    monkeypatch.setattr(imagehub.subprocess, "run", broken_run)
    assert imagehub._img_comfy_unit_state() is None
    assert imagehub._img_comfy_unit_active() is True
    assert imagehub._img_comfy_process_state() == "unknown"
    assert imagehub._img_comfy_process_present() is True

    for out in ("inactive", "failed", "dead"):
        monkeypatch.setattr(
            imagehub.subprocess, "run",
            lambda *a, _out=out, **k: mock.Mock(
                returncode=0, stdout=_out, stderr=""))
        assert imagehub._img_comfy_unit_state() is False
        assert imagehub._img_comfy_unit_active() is False
        assert imagehub._img_comfy_process_state() == "stopped"
        assert imagehub._img_comfy_process_present() is False

    # /proc 扫描不可读：未知 -> present
    monkeypatch.setattr(imagehub, "_img_comfy_unit_state", lambda: False)
    monkeypatch.setattr(imagehub, "_img_comfy_proc_scan", real_proc_scan)
    real_listdir = imagehub.os.listdir
    monkeypatch.setattr(
        imagehub.os, "listdir",
        lambda _p: (_ for _ in ()).throw(PermissionError("denied")))
    assert imagehub._img_comfy_proc_scan() is None
    assert imagehub._img_comfy_process_state() == "unknown"
    assert imagehub._img_comfy_process_present() is True

    # MainPID 身份读取异常（如 /proc 不可读）：保守 True
    monkeypatch.setattr(imagehub.os, "listdir", real_listdir)
    monkeypatch.setattr(imagehub, "_img_comfy_unit_state", real_unit_state)
    monkeypatch.setattr(imagehub, "_img_comfy_proc_scan", lambda: False)

    def show_pid_run(cmd, **kwargs):
        if "is-active" in cmd:
            return mock.Mock(returncode=4, stdout="unknown", stderr="")
        return mock.Mock(returncode=0, stdout="1234", stderr="")

    monkeypatch.setattr(imagehub.subprocess, "run", show_pid_run)
    monkeypatch.setattr(
        imagehub, "_proc_state_starttime",
        lambda _pid: (_ for _ in ()).throw(PermissionError("denied")))
    # 身份探测 None/异常：保守视为未知/存在（不判 stopped）
    assert imagehub._img_comfy_unit_state() is None
    assert imagehub._img_comfy_unit_active() is True
    assert imagehub._img_comfy_process_state() == "unknown"
    assert imagehub._img_comfy_process_present() is True


def test_comfy_proc_scan_unreadable_process_cmdline_unknown(monkeypatch):
    """/proc 中某进程 cmdline 权限/IO 异常：无法确认无 ComfyUI，返回 None/unknown。"""
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: False)
    monkeypatch.setattr(imagehub, "_img_comfy_unit_state", lambda: False)
    monkeypatch.setattr(imagehub.os, "listdir", lambda _p: ["1"])
    real_open = open

    def fake_open(path, *a, **k):
        if str(path) == "/proc/1/cmdline":
            raise PermissionError("denied")
        return real_open(path, *a, **k)

    monkeypatch.setattr("builtins.open", fake_open)
    assert imagehub._img_comfy_proc_scan() is None
    assert imagehub._img_comfy_process_state() == "unknown"
    assert imagehub._img_comfy_process_present() is True


def test_idle_release_already_fast_path_rejects_pidfile_rewrite(monkeypatch):
    """ALREADY 快速路径探测后 pidfile 被新启动改写：不得 finalize/清理状态。"""
    ctx, center, alive = _idle_release_setup(
        monkeypatch, placement_id="plc_pid_token")
    alive["zimage"] = False
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
    monkeypatch.setattr(imagehub, "_pid_on_port_strict", lambda _p: None)
    with imagehub._cond:
        imagehub._state["loaded"] = "zimage"
        imagehub._state["active"] = 0
    pidfile = imagehub._pidfile("zimage")
    os.makedirs(os.path.dirname(pidfile), exist_ok=True)
    try:
        os.remove(pidfile)
    except OSError:
        pass
    real_runtime = imagehub._img_group_resource_runtime
    wrote = {"v": False}

    def runtime_and_rewrite(snap):
        res = real_runtime(snap)
        if not wrote["v"]:
            wrote["v"] = True
            with open(pidfile, "w") as f:
                f.write("999999")
        return res

    monkeypatch.setattr(imagehub, "_img_group_resource_runtime",
                        runtime_and_rewrite)
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    try:
        imagehub._img_group_release_ref("lease-img-a")
        assert wrote["v"] is True
        # pidfile identity 变化 -> BUSY，不清理状态、不释放
        assert imagehub._SERVICE_GPUS.get("zimage") == [0]
        with imagehub._cond:
            assert imagehub._state["loaded"] == "zimage"
        assert stopped == []
        assert "/api/cluster/lease/release" not in center.paths()
        entry = imagehub._img_group_snapshot("lease-img-a")
        assert entry is not None and entry["releasing"] is True
    finally:
        try:
            os.remove(pidfile)
        except OSError:
            pass
    monkeypatch.setattr(imagehub, "_img_group_resource_runtime", real_runtime)
    assert imagehub._img_group_config_release_stop(
        "lease-img-a", 1, "lease-img-a") is True
    assert "zimage" not in imagehub._SERVICE_GPUS
    assert imagehub._img_group_release_current("lease-img-a", 1) is True
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_idle_release_comfy_stop_confirmation_under_lock(monkeypatch):
    """ComfyUI 停止与确认复核必须在同一 _comfy_lock 串行域内。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "qwen", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=2)
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0, 1])
    running = {"v": True}
    monkeypatch.setattr(imagehub, "_comfy_running",
                        lambda timeout=2: running["v"])
    center = _Center()
    _patch_center(monkeypatch, center)
    hdr = _headers(model="qwen", gpus=(0, 1), workers=2,
                   placement_id="plc_comfy_lock_confirm")
    ctx = imagehub._img_adopt_placement(
        _request(hdr), "IMG", "qwen", backend="comfy")
    imagehub._img_placement_tls_clear()
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("comfy") is True
    seen = {}
    pstate = {"v": True}

    def fake_stop_comfy():
        seen["stop_locked"] = imagehub._comfy_lock.locked()
        running["v"] = False
        pstate["v"] = False

    monkeypatch.setattr(imagehub, "_stop_comfy", fake_stop_comfy)

    def present_probe():
        seen.setdefault("confirm_locked", []).append(
            imagehub._comfy_lock.locked())
        return pstate["v"]

    monkeypatch.setattr(imagehub, "_img_comfy_process_present", present_probe)
    imagehub._img_group_release_ref("lease-img-a")
    assert seen["stop_locked"] is True
    assert seen.get("confirm_locked")
    assert all(seen["confirm_locked"])
    assert "/api/cluster/lease/release" in center.paths()
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_img_group_pid_alive_read_errors_fail_closed(monkeypatch):
    """pidfile 缺失才 False；读取权限/IO/内容异常按存活 True；有效 pid 确认不匹配才 False。"""
    import builtins
    pidfile = imagehub._pidfile("zimage")
    os.makedirs(os.path.dirname(pidfile), exist_ok=True)
    try:
        os.remove(pidfile)
    except OSError:
        pass
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
    assert imagehub._img_group_pid_alive("zimage") is False   # 确认缺失
    monkeypatch.setattr(
        imagehub, "_read_pid",
        lambda _k: (_ for _ in ()).throw(PermissionError("denied")))
    assert imagehub._img_group_pid_alive("zimage") is True    # 读取异常
    with open(pidfile, "w") as f:
        f.write("4321")
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
    real_open = builtins.open

    def open_raise(path, *a, **k):
        if str(path) == str(pidfile):
            raise PermissionError("denied")
        return real_open(path, *a, **k)

    monkeypatch.setattr("builtins.open", open_raise)
    assert imagehub._img_group_pid_alive("zimage") is True    # 存在但不可读
    monkeypatch.setattr("builtins.open", real_open)
    with open(pidfile, "w") as f:
        f.write("not-a-pid")
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
    assert imagehub._img_group_pid_alive("zimage") is True    # 内容异常
    with open(pidfile, "w") as f:
        f.write("1")
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: 1)
    monkeypatch.setattr(imagehub, "_pid_matches", lambda pid, key: False)
    monkeypatch.setattr(imagehub, "_img_group_pid_matches_strict",
                        lambda pid, key: False)
    assert imagehub._img_group_pid_alive("zimage") is False   # 有效 pid 确认不匹配
    monkeypatch.setattr(imagehub, "_img_group_pid_matches_strict",
                        lambda pid, key: None)
    assert imagehub._img_group_pid_alive("zimage") is True    # 身份不可读未知
    monkeypatch.setattr(imagehub, "_pid_matches", lambda pid, key: True)
    monkeypatch.setattr(imagehub, "_pid_exited",
                        lambda pid, starttime=None: False)
    assert imagehub._img_group_pid_alive("zimage") is True    # 匹配且存活
    monkeypatch.setattr(imagehub, "_pid_exited",
                        lambda pid, starttime=None: True)
    assert imagehub._img_group_pid_alive("zimage") is False   # 确认退出
    try:
        os.remove(pidfile)
    except OSError:
        pass


def test_gpu_residual_probe_unknown_or_empty_argv_fail_closed(monkeypatch):
    """GPU 残留探测不可用/空 argv：fail-closed 返回未知（触发 present 路径）。"""
    snap = {"svc": "zimage", "gpus": [0]}
    monkeypatch.setattr(imagehub, "_img_group_service_owner_pids",
                        lambda _s: set())
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: None)
    assert imagehub._img_group_gpu_residual(snap) is None
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(4321, 0)])
    monkeypatch.setattr(imagehub, "_read_proc_argv", lambda _pid: [])
    assert imagehub._img_group_gpu_residual(snap) is None
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda _pid: (_ for _ in ()).throw(PermissionError("denied")))
    assert imagehub._img_group_gpu_residual(snap) is None
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda _pid: ["python", "-m", "uvicorn", "zimage_server:app"])
    assert imagehub._img_group_gpu_residual(snap) is True
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda _pid: ["python3", "gradio_app.py", "--port", "7860"])
    assert imagehub._img_group_gpu_residual(snap) is False


def test_pool_sibling_slot_active_does_not_block_idle_release(monkeypatch):
    """兄弟槽 h3v 活跃/全局 active>0 时，本槽 h3v2 idle 释放不得被阻塞。"""
    ctx, center, alive = _pool_setup_slot1(
        monkeypatch, "plc_pool_sib", "lease-pool-sib")
    sibling = imagehub._TELA_POOL.acquire(
        timeout=1, match=lambda s: s == "h3v")
    try:
        with imagehub._cond:
            imagehub._state["loaded"] = "h3v"
            imagehub._state["active"] = 1
        assert imagehub._img_state_svc_busy("h3v2") is False
        assert imagehub._img_pool_slot_active("h3v") is True
        stopped = []
        _fake_stop_recorder(monkeypatch, alive, stopped)
        imagehub._img_group_release_ref("lease-pool-sib")
        assert stopped == ["h3v2"]
        assert alive["h3v"] is True
        assert imagehub._img_pool_slot_active("h3v") is True
        assert [b for p, b in center.calls if p.endswith("/release")] == [
            {"lease_id": "lease-pool-sib", "epoch": 1, "domain": "VID"}]
        assert imagehub._img_group_snapshot("lease-pool-sib") is None
    finally:
        imagehub._TELA_POOL.release(sibling)
        with imagehub._cond:
            imagehub._state["loaded"] = None
            imagehub._state["active"] = 0


def test_gpu_residual_shared_pool_token_fallback(monkeypatch):
    """共享池模型（k6/k6b 共用 app token）残留不能因单槽 markers 空而忽略。"""
    snap = {"svc": "k6b", "model": "k6", "gpus": [1]}
    monkeypatch.setattr(imagehub, "_img_group_service_owner_pids",
                        lambda _s: set())
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(4321, 1)])
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda _pid: ["python", "-m", "uvicorn",
                      "kandinsky6_service:app"])
    assert imagehub._img_group_gpu_residual(snap) is True
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda _pid: ["python", "-m", "uvicorn", "zimage_server:app"])
    assert imagehub._img_group_gpu_residual(snap) is None
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda _pid: ["python3", "gradio_app.py", "--port", "7860"])
    assert imagehub._img_group_gpu_residual(snap) is False


def test_port_listening_attribution_errors_return_none(monkeypatch):
    """端口监听归属检查异常返回 None（fail-closed），不得当作他进程返回 False。"""
    monkeypatch.setattr(imagehub, "_pid_on_port_strict", lambda _p: 7777)
    monkeypatch.setattr(
        imagehub, "_pid_matches",
        lambda pid, key: (_ for _ in ()).throw(RuntimeError("proc error")))
    monkeypatch.setattr(imagehub, "_read_proc_argv",
                        lambda _pid: ["python", "other_app.py"])
    assert imagehub._img_service_port_listening("h3") is None
    monkeypatch.setattr(imagehub, "_pid_matches", lambda pid, key: False)
    monkeypatch.setattr(
        imagehub, "_img_group_argv_matches_service",
        lambda argv, key: (_ for _ in ()).throw(RuntimeError("match error")))
    assert imagehub._img_service_port_listening("h3") is None


def test_h3_shared_port_health_200_not_trusted_for_comfy_listener(monkeypatch):
    """ComfyUI 监听 5568 且 /v1/models 返回 200：不得采信为 h3 存活。"""
    monkeypatch.setattr(imagehub, "svc_alive", lambda k, timeout=2: True)
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
    monkeypatch.setattr(imagehub, "_pid_on_port_strict", lambda _p: 7777)
    monkeypatch.setattr(imagehub, "_pid_matches", lambda pid, key: False)
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda _pid: ["/opt/conda3/envs/imagegen/bin/python",
                      "/opt/ComfyUI/main.py", "--port", "5568"])
    st = imagehub._img_service_runtime_state("h3")
    assert st["health"] is False
    assert st["stopped"] is True and st["present"] is False
    # 监听进程确属 h3（sd-server）时才采信 health 200
    monkeypatch.setattr(imagehub, "_pid_matches",
                        lambda pid, key: key == "h3")
    st2 = imagehub._img_service_runtime_state("h3")
    assert st2["health"] is True and st2["stopped"] is False
    assert st2["present"] is True


def test_comfy_stopped_probe_short_ttl_cache(monkeypatch):
    """unit/proc 明确 stopped 时短 TTL 缓存，避免每次 direct 请求重复探测。"""
    imagehub._img_comfy_stopped_cache_clear()
    clock = {"t": 1000.0}
    monkeypatch.setattr(imagehub.time, "time", lambda: clock["t"])
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: False)
    monkeypatch.setattr(imagehub, "_img_comfy_unit_state", lambda: False)
    monkeypatch.setattr(imagehub, "_img_comfy_proc_scan", lambda: False)
    calls = {"n": 0}
    real_state = imagehub._img_comfy_process_state

    def counting_state():
        calls["n"] += 1
        return real_state()

    monkeypatch.setattr(imagehub, "_img_comfy_process_state", counting_state)
    monkeypatch.setattr(
        imagehub, "_img_comfy_process_present",
        lambda: counting_state() != "stopped")
    imagehub._stop_comfy_impl()
    n1 = calls["n"]
    assert n1 >= 1
    imagehub._stop_comfy_impl()
    assert calls["n"] == n1          # TTL 内命中缓存，不重复探测
    clock["t"] += imagehub._IMG_COMFY_STOPPED_TTL_S + 0.5
    imagehub._stop_comfy_impl()
    assert calls["n"] > n1           # TTL 过期后重新探测
    imagehub._img_comfy_stopped_cache_clear()
    n2 = calls["n"]
    imagehub._stop_comfy_impl()
    assert calls["n"] > n2           # 显式清除缓存后重新探测


# ---------------------------------------------------------------------------
# IMG/VID 同模型多组并行：按实例键/端口/状态隔离，干完只退本组
# ---------------------------------------------------------------------------

def _multi_instance_mocks(monkeypatch, alive, started, stopped, events=None):
    """mock 服务启动/停止/健康：记录实例键并维护 _SERVICE_GPUS/健康缓存。"""
    monkeypatch.setattr(imagehub, "_cluster_config_refresh", lambda: None)
    monkeypatch.setattr(imagehub, "_asr_release_for_image", lambda: None)
    monkeypatch.setattr(imagehub, "_save_state", lambda *_a: None)
    monkeypatch.setitem(imagehub._settings, "gate", False)

    def fake_start(k, timeout=600):
        c = imagehub._img_placement_current()
        gpus = (list(c["gpus"]) if c else
                imagehub._svc_gpus_from_key(k) or list(k and [0] or []))
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS[k] = list(gpus)
        alive[k] = True
        imagehub._svc_health_set(k, True)
        started.append(k)
        if events is not None:
            events.append(("start", k))
        return True

    def fake_stop(k):
        stopped.append(k)
        if events is not None:
            events.append(("stop", k))
        alive[k] = False
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.pop(k, None)
        try:
            imagehub._svc_health_set(k, False)
        except Exception:
            pass

    monkeypatch.setattr(imagehub, "start_service", fake_start)
    monkeypatch.setattr(imagehub, "stop_service", fake_stop)
    monkeypatch.setattr(imagehub, "svc_alive",
                        lambda k, timeout=2: bool(alive.get(k, False)))
    monkeypatch.setattr(imagehub, "_svc_alive_cached",
                        lambda k: bool(alive.get(k, False)))


def test_same_model_two_groups_parallel_instances_and_isolated_release(
        monkeypatch):
    """zimage 配置 GPU0/1：两组同时加载运行，互不停服；各自干完只退本组。"""
    _configure_model(monkeypatch, "zimage", [0, 1], {"0": 1, "1": 1}, 2)
    center = _Center(lease_for=lambda p: "lease-z" + str(p["gpus"][0]))
    _patch_center(monkeypatch, center)
    hdr0 = _headers(model="zimage", gpus=(0,), placement_id="plc_mg0",
                    request_id="req-mg0", attempt_id="att-mg0")
    hdr1 = _headers(model="zimage", gpus=(1,), placement_id="plc_mg1",
                    request_id="req-mg1", attempt_id="att-mg1")
    ctx0 = imagehub._img_adopt_placement(_request(hdr0), "IMG", "zimage",
                                         backend="direct")
    ctx1 = imagehub._img_adopt_placement(_request(hdr1), "IMG", "zimage",
                                         backend="direct")
    imagehub._img_placement_tls_clear()
    assert ctx0["lease_id"] == "lease-z0"
    assert ctx1["lease_id"] == "lease-z1"
    alive, started, stopped = {}, [], []
    _multi_instance_mocks(monkeypatch, alive, started, stopped)
    with imagehub._img_placement_scope(ctx0):
        imagehub.acquire_model("zimage")
    with imagehub._img_placement_scope(ctx1):
        imagehub.acquire_model("zimage")
    assert started == ["zimage@0", "zimage@1"]
    assert stopped == []
    with imagehub._cond:
        assert imagehub._state["active"] == 2
        assert imagehub._state["inst_active"] == {"zimage@0": 1, "zimage@1": 1}
    with imagehub._SERVICE_GPUS_LOCK:
        assert imagehub._SERVICE_GPUS == {"zimage@0": [0], "zimage@1": [1]}
    e0 = imagehub._img_group_snapshot("lease-z0")
    e1 = imagehub._img_group_snapshot("lease-z1")
    assert e0["resident"] is True and e0["svc"] == "zimage@0"
    assert e1["resident"] is True and e1["svc"] == "zimage@1"
    imagehub.release_model()
    imagehub.release_model()
    # 组 0 干完：只停/释放 zimage@0，组 1 保持运行
    imagehub._img_group_release_ref("lease-z0")
    assert stopped == ["zimage@0"]
    assert imagehub._img_group_snapshot("lease-z0") is None
    e1 = imagehub._img_group_snapshot("lease-z1")
    assert e1 is not None and e1["resident"] is True
    with imagehub._SERVICE_GPUS_LOCK:
        assert imagehub._SERVICE_GPUS == {"zimage@1": [1]}
    imagehub._img_group_release_ref("lease-z1")
    assert stopped == ["zimage@0", "zimage@1"]
    assert imagehub._img_group_snapshot("lease-z1") is None


def test_different_models_disjoint_gpus_do_not_stop_each_other(monkeypatch):
    """zimage@GPU0 与 qwen@GPU1 并行加载/运行，互不停服。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "qwen", [1], {"1": 1}, 1)
    center = _Center(lease_for=lambda p: "lease-" + p["model"])
    _patch_center(monkeypatch, center)
    ctx_z = imagehub._img_adopt_placement(
        _request(_headers(model="zimage", gpus=(0,), placement_id="plc_dz",
                          request_id="req-dz", attempt_id="att-dz")),
        "IMG", "zimage", backend="direct")
    ctx_q = imagehub._img_adopt_placement(
        _request(_headers(model="qwen", gpus=(1,), placement_id="plc_dq",
                          request_id="req-dq", attempt_id="att-dq")),
        "IMG", "qwen", backend="direct")
    imagehub._img_placement_tls_clear()
    alive, started, stopped = {}, [], []
    _multi_instance_mocks(monkeypatch, alive, started, stopped)
    with imagehub._img_placement_scope(ctx_z):
        imagehub.acquire_model("zimage")
    with imagehub._img_placement_scope(ctx_q):
        imagehub.acquire_model("qwen")
    assert started == ["zimage", "qwen"]
    assert stopped == []
    with imagehub._cond:
        assert imagehub._state["active"] == 2
    with imagehub._SERVICE_GPUS_LOCK:
        assert imagehub._SERVICE_GPUS == {"zimage": [0], "qwen": [1]}
    imagehub.release_model()
    imagehub.release_model()
    imagehub._img_group_release_ref("lease-zimage")
    assert stopped == ["zimage"]
    assert imagehub._img_group_snapshot("lease-qwen")["resident"] is True
    with imagehub._SERVICE_GPUS_LOCK:
        assert imagehub._SERVICE_GPUS == {"qwen": [1]}
    imagehub._img_group_release_ref("lease-qwen")
    assert stopped == ["zimage", "qwen"]
    assert imagehub._img_group_snapshot("lease-qwen") is None


def test_same_gpu_cross_model_acquire_waits_and_evicts_conflicting_instance(
        monkeypatch):
    """同卡跨模型仍互斥：qwen 等 zimage 在途归零后停 zimage 再启动。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    _configure_model(monkeypatch, "qwen", [0], {"0": 1}, 1)
    center = _Center(lease_for=lambda p: "lease-" + p["model"])
    _patch_center(monkeypatch, center)
    ctx_z = imagehub._img_adopt_placement(
        _request(_headers(model="zimage", gpus=(0,), placement_id="plc_cz",
                          request_id="req-cz", attempt_id="att-cz")),
        "IMG", "zimage", backend="direct")
    ctx_q = imagehub._img_adopt_placement(
        _request(_headers(model="qwen", gpus=(0,), placement_id="plc_cq",
                          request_id="req-cq", attempt_id="att-cq")),
        "IMG", "qwen", backend="direct")
    imagehub._img_placement_tls_clear()
    alive, started, stopped, events = {}, [], [], []
    _multi_instance_mocks(monkeypatch, alive, started, stopped, events)
    with imagehub._img_placement_scope(ctx_z):
        imagehub.acquire_model("zimage")
    acquired = threading.Event()
    release_ev = threading.Event()

    def run_q():
        with imagehub._img_placement_scope(ctx_q):
            imagehub.acquire_model("qwen")
            acquired.set()
            release_ev.wait(5)
            imagehub.release_model()

    t = threading.Thread(target=run_q)
    t.start()
    try:
        time.sleep(0.3)
        assert not acquired.is_set()
        assert "qwen" not in started
        imagehub.release_model()
        assert acquired.wait(3)
    finally:
        release_ev.set()
        t.join(5)
    assert started == ["zimage", "qwen"]
    assert ("stop", "zimage") in events
    assert events.index(("stop", "zimage")) < events.index(("start", "qwen"))
    imagehub._img_group_release_ref("lease-zimage")
    imagehub._img_group_release_ref("lease-qwen")


def test_queue_sched_group_targets_capacity_and_parallel():
    """组目标并发=组容量；不同组目标可并行准入。"""
    gpumap = {"direct:zimage:gidA": {0}, "direct:zimage:gidB": {1}}
    sched = queue_sched.Scheduler(
        limit_fn=lambda: 50, timeout_fn=lambda _t: 10.0,
        debounce_fn=lambda: 0.0, hot_fn=lambda: "direct:zimage:gidA",
        concurrency_fn=lambda t: 2 if t.endswith(":gidA") else 1,
        gpu_set_fn=lambda t: gpumap.get(t))
    try:
        a1 = sched.submit("direct:zimage:gidA")
        assert a1._event.wait(2)
        a2 = sched.submit("direct:zimage:gidA")
        assert a2._event.wait(2)
        b1 = sched.submit("direct:zimage:gidB")
        assert b1._event.wait(2)
        assert a1.state == "admitted" and a2.state == "admitted"
        assert b1.state == "admitted"
        snap = sched.snapshot()
        assert snap["targets"]["direct:zimage:gidA"]["active"] == 2
        assert snap["targets"]["direct:zimage:gidB"]["active"] == 1
        a1.release(); a2.release(); b1.release()
    finally:
        sched.stop()


def test_img_heartbeat_loaded_groups_and_queue_metrics_per_group(monkeypatch):
    """多组并行时心跳按组上报 loaded/actual_gpus 与组级 active/queue。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    monkeypatch.setitem(imagehub._settings, "local_domains",
                        {"IMG": True, "VID": True})
    monkeypatch.setitem(imagehub._settings, "reserved_gpus", [])
    monkeypatch.setitem(imagehub._settings, "model_enabled", {})
    _configure_model(monkeypatch, "zimage", [0, 1], {"0": 1, "1": 1}, 2)
    monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)
    monkeypatch.setattr(
        imagehub, "_svc_alive_cached",
        lambda k: k in ("zimage@0", "zimage@1"))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS.clear()
        imagehub._SERVICE_GPUS.update({"zimage@0": [0], "zimage@1": [1]})
    gid0 = _group_id("IMG", "zimage", [0])
    gid1 = _group_id("IMG", "zimage", [1])
    targets = {
        f"direct:zimage:{gid0}": {
            "active": 1, "waiting": 0, "oldest_wait_s": 0.0},
        f"direct:zimage:{gid1}": {
            "active": 0, "waiting": 2, "oldest_wait_s": 3.5},
    }
    entries = imagehub._node_obs_img_models("IMG", sched_targets=targets)
    by = {e["group_id"]: e for e in entries}
    assert len(by) == 2
    assert by[gid0]["loaded"] is True and by[gid0]["actual_gpus"] == [0]
    assert by[gid1]["loaded"] is True and by[gid1]["actual_gpus"] == [1]
    assert by[gid0]["active"] == 1 and by[gid0]["queue"] == 0
    assert by[gid1]["active"] == 0 and by[gid1]["queue"] == 2
    assert by[gid1]["oldest_wait_s"] == 3.5


def test_dynamic_container_instance_has_unique_name_port_and_label(monkeypatch):
    """同模型多组容器实例：动态唯一容器名/端口，不覆盖 SERVICES 模板。"""
    _configure_model(monkeypatch, "h3t", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=1)
    k0 = imagehub._svc_instance_key("h3t", [0])
    k1 = imagehub._svc_instance_key("h3t", [1])
    assert k0 == "h3t@0" and k1 == "h3t@1"
    with mock.patch.object(imagehub, "_SVC_INSTANCES", {}):
        d0 = imagehub._ensure_svc_instance(k0)
        d1 = imagehub._ensure_svc_instance(k1)
        assert d0["port"] != d1["port"]
        assert 16000 <= d0["port"] < 16200 and 16000 <= d1["port"] < 16200
        assert not (5500 <= d0["port"] <= 6200)
        assert d0["container"] != d1["container"]
        assert d0["container"] != "imagehub-h3t"
        assert "--name" in d0["cmd"]
        assert d0["container"] in d0["cmd"]
        assert "imagehub.instance=h3t@0" in d0["cmd"]
        assert d0["_match"] == "imagehub.instance=h3t@0"
    assert imagehub.SERVICES["h3t"]["container"] == "imagehub-h3t"
    assert imagehub.SERVICES["h3t"]["port"] == 5572


def test_pool_two_groups_bind_and_release_without_supersede(monkeypatch):
    """Tela 池同模型两卡组并行绑定；释放一组只停本组槽位。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "h3v", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=1)
    center = _Center(lease_for=lambda p: "lease-h" + str(p["gpus"][0]))
    _patch_center(monkeypatch, center)
    ctx0 = imagehub._img_adopt_placement(
        _request(_headers(domain="VID", model="h3v", gpus=(0,),
                          placement_id="plc_h0", request_id="req-h0",
                          attempt_id="att-h0"), path="/api/video/generations"),
        "VID", "h3v", backend="direct")
    ctx1 = imagehub._img_adopt_placement(
        _request(_headers(domain="VID", model="h3v", gpus=(1,),
                          placement_id="plc_h1", request_id="req-h1",
                          attempt_id="att-h1"), path="/api/video/generations"),
        "VID", "h3v", backend="direct")
    imagehub._img_placement_tls_clear()
    assert ctx0["plan"]["slots"] == ["h3v"]
    assert ctx1["plan"]["slots"] == ["h3v2"]
    alive = {"h3v": True, "h3v2": True}
    monkeypatch.setattr(imagehub, "svc_alive",
                        lambda k, timeout=2: bool(alive.get(k, False)))
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["h3v"] = [0]
        imagehub._SERVICE_GPUS["h3v2"] = [1]
    with imagehub._img_placement_scope(ctx0):
        assert imagehub._img_group_bind_ctx("h3v") is True
    with imagehub._img_placement_scope(ctx1):
        assert imagehub._img_group_bind_ctx("h3v2") is True
    e0 = imagehub._img_group_snapshot("lease-h0")
    e1 = imagehub._img_group_snapshot("lease-h1")
    assert e0["resident"] is True and e0["svc"] == "h3v"
    assert e1["resident"] is True and e1["svc"] == "h3v2"
    stopped = []
    _fake_stop_recorder(monkeypatch, alive, stopped)
    imagehub._img_group_release_ref("lease-h0")
    assert stopped == ["h3v"]
    assert imagehub._img_group_snapshot("lease-h0") is None
    assert imagehub._img_group_snapshot("lease-h1")["resident"] is True
    with imagehub._SERVICE_GPUS_LOCK:
        assert imagehub._SERVICE_GPUS.get("h3v2") == [1]
    imagehub._img_group_release_ref("lease-h1")
    assert stopped == ["h3v", "h3v2"]
    assert imagehub._img_group_snapshot("lease-h1") is None


# ---------------------------------------------------------------------------
# 安全审查补充：GPU 冲突准入 / 冲突驱逐 / 释放 fail-closed / 动态端口只读
# ---------------------------------------------------------------------------

def test_queue_sched_gpu_overlap_serialized_and_unknown_fail_closed(monkeypatch):
    """不同组目标 GPU 集合相交不得并行准入；未知 GPU 目标 fail-closed。"""
    gmap = {
        "direct:zimage:g0": {0},
        "direct:qwen:g1": {0, 1},
        "direct:moss:g2": {2},
    }
    sched = queue_sched.Scheduler(
        limit_fn=lambda: 50, timeout_fn=lambda _t: 5.0,
        debounce_fn=lambda: 0.0, hot_fn=lambda: None,
        concurrency_fn=lambda _t: 1,
        gpu_set_fn=lambda t: gmap.get(t))
    try:
        a = sched.submit("direct:zimage:g0")
        assert a._event.wait(2)
        b = sched.submit("direct:qwen:g1")       # GPU0 相交 -> 必等
        c = sched.submit("direct:moss:g2")       # GPU2 不相交 -> 可并行
        assert c._event.wait(2)
        time.sleep(0.15)
        assert b.state == "waiting"
        assert a.state == "admitted" and c.state == "admitted"
        a.release()
        assert b._event.wait(2)
        b.release(); c.release()
        # 未知 GPU 目标与任何活动目标都按冲突处理
        u1 = sched.submit("direct:unknown:gx")
        assert u1._event.wait(2)
        u2 = sched.submit("direct:moss:g2")
        time.sleep(0.15)
        assert u2.state == "waiting"
        u1.release()
        assert u2._event.wait(2)
        u2.release()
    finally:
        sched.stop()


def test_evict_conflicting_instances_waits_active_and_fails_closed(monkeypatch):
    """冲突驱逐等待在途归零后停服；停服未确认抛错；异卡不触碰。"""
    with imagehub._cond:
        imagehub._state["inst_active"] = {"zimage@0": 1}
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["zimage@0"] = [0]
        imagehub._SERVICE_GPUS["qwen"] = [1]
    monkeypatch.setattr(imagehub, "_svc_instance_present", lambda _k: True)
    stopped = []
    monkeypatch.setattr(imagehub, "stop_service",
                        lambda k: stopped.append(k) or True)
    out = {}
    def run():
        out["keys"] = imagehub._evict_conflicting_image_instances(
            [0], timeout=3.0)
    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.2)
    assert stopped == []                 # 在途未归零不得抢先停服
    with imagehub._cond:
        imagehub._state["inst_active"] = {}
        imagehub._cond.notify_all()
    t.join(3)
    assert out["keys"] == ["zimage@0"]
    assert stopped == ["zimage@0"]       # 异卡 qwen 不停
    # 停服失败 fail-closed
    with imagehub._cond:
        imagehub._state["inst_active"] = {}
    monkeypatch.setattr(imagehub, "stop_service", lambda k: False)
    with pytest.raises(RuntimeError):
        imagehub._evict_conflicting_image_instances([0], timeout=1.0)


def test_image_release_unknown_gpus_fail_closed_and_stop_failure(monkeypatch):
    """释放时实例用卡未知必须视为冲突停止，停止失败 503 fail-closed。"""
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS.clear()
        imagehub._SERVICE_GPUS["mystery_img"] = []
    monkeypatch.setattr(imagehub, "_discover_running_image_instance_keys",
                        lambda: ["mystery_img"])
    monkeypatch.setattr(imagehub, "_svc_instance_present", lambda k: True)
    monkeypatch.setattr(imagehub, "_image_service_current_gpus",
                        lambda k: [])
    stopped = []
    monkeypatch.setattr(imagehub, "stop_service",
                        lambda k: stopped.append(k) or True)
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [])
    monkeypatch.setattr(imagehub, "_stop_comfy", lambda: None)
    monkeypatch.setattr(imagehub, "_save_state", lambda *_a: None)
    imagehub._image_release_for_asr(gpus=[1])
    assert stopped == ["mystery_img"]
    stopped.clear()
    monkeypatch.setattr(imagehub, "stop_service", lambda k: False)
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._image_release_for_asr(gpus=[1])
    assert ei.value.status_code == 503
    with pytest.raises(imagehub.HTTPException) as ei2:
        imagehub._image_release_core(gpus=[1])
    assert ei2.value.status_code == 503


def test_readonly_unknown_instance_key_has_no_side_effects(monkeypatch):
    """_svc_def/_svc_port/svc_alive 对未知动态 key 只读，不分配端口/写持久化。"""
    with mock.patch.object(imagehub, "_SVC_INSTANCES", {}):
        assert imagehub._svc_def("zimage@99") is None
        assert imagehub._svc_port("zimage@99") == 0
        called = []
        monkeypatch.setattr(
            imagehub.urllib.request, "urlopen",
            lambda *a, **k: called.append(1))
        assert imagehub.svc_alive("zimage@99") is False
        assert called == []
        assert imagehub._SVC_INSTANCES == {}
        assert not os.path.exists(imagehub._SVC_INSTANCE_STORE)


def test_dynamic_port_dedicated_range_occupied_skip_persist_and_exhaust(
        monkeypatch):
    """动态端口避开 TTS 段、跳过占用端口、持久化稳定、耗尽 fail-closed。"""
    import hashlib
    monkeypatch.setattr(imagehub, "_DYN_PORT_MIN", 16000)
    monkeypatch.setattr(imagehub, "_DYN_PORT_COUNT", 2)
    monkeypatch.setattr(imagehub, "_dyn_port_reserved", lambda p: False)
    key = "zimage@0"
    seed = int.from_bytes(
        hashlib.sha256(key.encode("utf-8")).digest()[:2], "big")
    first = 16000 + (seed % 2)
    second = 16000 + ((seed + 1) % 2)
    with mock.patch.object(imagehub, "_SVC_INSTANCES", {}):
        monkeypatch.setattr(imagehub, "_dyn_port_occupied",
                            lambda p: int(p) == first)
        d = imagehub._ensure_svc_instance(key)
        assert d["port"] == second
        store = imagehub._svc_instance_store_load()
        assert store[key]["port"] == second
        # 清内存后只读恢复使用同一持久化端口
        imagehub._SVC_INSTANCES.clear()
        d2 = imagehub._svc_def(key)
        assert d2 is not None and d2["port"] == second
        assert "IMAGEHUB_SVC_INSTANCE=zimage@0" in {
            f"{k}={v}" for k, v in d2["env"].items()}
        # 端口耗尽 fail-closed
        imagehub._SVC_INSTANCES.clear()
        monkeypatch.setattr(imagehub, "_dyn_port_occupied", lambda p: True)
        with pytest.raises(RuntimeError):
            imagehub._ensure_svc_instance("zimage@1")


def test_dynamic_svc_alive_requires_listener_ownership(monkeypatch):
    """动态实例健康 200 必须由本实例监听进程背书。"""
    with mock.patch.object(imagehub, "_SVC_INSTANCES", {}):
        monkeypatch.setattr(imagehub, "_DYN_PORT_MIN", 16000)
        monkeypatch.setattr(imagehub, "_DYN_PORT_COUNT", 2)
        monkeypatch.setattr(imagehub, "_dyn_port_reserved", lambda p: False)
        monkeypatch.setattr(imagehub, "_dyn_port_occupied", lambda p: False)
        d = imagehub._ensure_svc_instance("zimage@0")
        assert d is not None
        class _Resp:
            status = 200
            def read(self, n=-1): return b"{}"
            def __enter__(self): return self
            def __exit__(self, *a): return False
        monkeypatch.setattr(imagehub.urllib.request, "urlopen",
                            lambda *a, **k: _Resp())
        monkeypatch.setattr(imagehub, "_pid_on_port_strict",
                            lambda p: 4321)
        monkeypatch.setattr(imagehub, "_pid_matches",
                            lambda pid, key: False)
        assert imagehub.svc_alive("zimage@0") is False
        monkeypatch.setattr(imagehub, "_pid_matches",
                            lambda pid, key: key == "zimage@0")
        assert imagehub.svc_alive("zimage@0") is True


def test_acquire_same_instance_health_false_active_waits_and_concurrent_cold(
        monkeypatch):
    """同实例 health 瞬时 false 且有在途时等待；同实例冷启动只启动一次。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(model="zimage", gpus=(0,), placement_id="plc_c2",
                          request_id="req-c2", attempt_id="att-c2")),
        "IMG", "zimage", backend="direct")
    imagehub._img_placement_tls_clear()
    alive, started, stopped = {}, [], []
    _multi_instance_mocks(monkeypatch, alive, started, stopped)
    with imagehub._img_placement_scope(ctx):
        imagehub.acquire_model("zimage")
    assert len(started) == 1
    # 模拟健康快照瞬时 false，但实例仍有在途引用
    alive["zimage"] = False
    done = threading.Event()
    def second():
        with imagehub._img_placement_scope(ctx):
            imagehub.acquire_model("zimage")
        done.set()
    th = threading.Thread(target=second)
    th.start()
    time.sleep(0.25)
    assert not done.is_set()
    assert len(started) == 1                 # 不得在途重复启动/误停
    assert stopped == []
    imagehub.release_model()                 # 第一条在途归零
    assert done.wait(3)
    th.join(3)
    assert len(started) == 2                 # 归零后才重新启动
    imagehub.release_model()
    imagehub._img_group_release_ref("lease-img-a")


def test_acquire_concurrent_cold_start_single_instance_waits(monkeypatch):
    """同实例并发冷启动：第二个请求等待第一个 loading 完成，不重复启动。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(model="zimage", gpus=(0,), placement_id="plc_cold",
                          request_id="req-cold", attempt_id="att-cold")),
        "IMG", "zimage", backend="direct")
    imagehub._img_placement_tls_clear()
    alive, started, stopped = {}, [], []
    _multi_instance_mocks(monkeypatch, alive, started, stopped)
    entered = threading.Event()
    proceed = threading.Event()
    orig = imagehub.start_service
    def slow_start(k, timeout=600):
        entered.set()
        proceed.wait(5)
        return orig(k, timeout=timeout)
    monkeypatch.setattr(imagehub, "start_service", slow_start)
    ok1 = {}
    def first():
        with imagehub._img_placement_scope(ctx):
            imagehub.acquire_model("zimage")
            ok1["first"] = True
    t1 = threading.Thread(target=first)
    t1.start()
    assert entered.wait(3)
    second_done = threading.Event()
    def second():
        with imagehub._img_placement_scope(ctx):
            imagehub.acquire_model("zimage")
        second_done.set()
    t2 = threading.Thread(target=second)
    t2.start()
    time.sleep(0.25)
    assert not second_done.is_set()
    assert len(started) == 0                  # 仍在 loading，未进入第二次启动
    proceed.set()
    assert t1.join(5) is None or True
    assert second_done.wait(3)
    t2.join(3)
    assert started == ["zimage"]              # 仅一次启动，第二个复用
    imagehub.release_model(); imagehub.release_model()
    imagehub._img_group_release_ref("lease-img-a")


def test_acquire_bind_failure_rolls_back_started_instance(monkeypatch):
    """本次启动后 bind 失败：回滚 active 并停止本次实例。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(model="zimage", gpus=(0,), placement_id="plc_bf",
                          request_id="req-bf", attempt_id="att-bf")),
        "IMG", "zimage", backend="direct")
    imagehub._img_placement_tls_clear()
    alive, started, stopped = {}, [], []
    _multi_instance_mocks(monkeypatch, alive, started, stopped)
    def bad_start(k, timeout=600):
        started.append(k)
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS[k] = [1]   # 实际用卡与组卡不一致 -> bind 失败
        alive[k] = True
        return True
    monkeypatch.setattr(imagehub, "start_service", bad_start)
    with pytest.raises(RuntimeError):
        with imagehub._img_placement_scope(ctx):
            imagehub.acquire_model("zimage")
    assert started == ["zimage"]
    assert "zimage" in stopped
    with imagehub._cond:
        assert imagehub._state["active"] == 0
        assert not (imagehub._state.get("inst_active") or {}).get("zimage")
        assert not (imagehub._state.get("inst_loaded") or {}).get("zimage")


def test_never_bound_dynamic_group_release_stops_plan_instance_and_clears(
        monkeypatch):
    """未绑定动态组释放按 plan_svc+组卡解析实例键，能停服并完成整组释放。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "h3t", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(model="h3t", gpus=(0,), placement_id="plc_nb_dyn",
                          request_id="req-nb", attempt_id="att-nb")),
        "IMG", "h3t", backend="direct")
    imagehub._img_placement_tls_clear()
    # 模拟本组曾启动过 h3t@0（never_bound：启动后 bind 失败/未绑定）
    imagehub._img_group_mark_started(ctx["lease_id"], ctx["epoch"])
    imagehub._ensure_svc_instance("h3t@0")
    dropped = []
    alive = {"h3t@0": True}
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["h3t@0"] = [0]
    monkeypatch.setattr(imagehub, "svc_alive",
                        lambda k, timeout=2: bool(alive.get(k, False)))
    def fake_stop(k):
        dropped.append(k)
        alive[k] = False
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.pop(k, None)
        return True
    monkeypatch.setattr(imagehub, "stop_service", fake_stop)
    imagehub._img_group_release_ref(ctx["lease_id"])
    assert "h3t@0" in dropped
    assert imagehub._img_group_snapshot(ctx["lease_id"]) is None
    assert "/api/cluster/lease/release" in center.paths()
    # 释放完成后 GC 持久化动态实例映射
    assert "h3t@0" not in imagehub._svc_instance_store_load(strict=False)


def test_pool_slot_placement_active_maps_busy_gpus_and_siblings(monkeypatch):
    """池槽 placement 在途写入 inst_active；busy GPU 映射兄弟槽且跨域按 GPU。"""
    with imagehub._cond:
        imagehub._state["inst_active"] = {"h3v2": 1}
        imagehub._state["loaded"] = "h3v"
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS.clear()
        imagehub._SERVICE_GPUS["h3v2"] = [1]
    monkeypatch.setattr(imagehub, "_sched", None)
    assert imagehub._busy_model_gpus("h3v") == [1]
    assert imagehub._image_busy_target_gpus() == [1]
    assert imagehub._image_busy(gpus=[0]) is False
    assert imagehub._image_busy(gpus=[1]) is True


def test_group_target_concurrency_clamped_by_real_service_concurrency(
        monkeypatch):
    """组目标并发=min(配置 capacity, 真实并发)，直连/单槽=1。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "zimage", [0], {"0": 4}, 4)
    gid = _group_id("IMG", "zimage", [0])
    assert imagehub._local_group_capacity("zimage", gid) == 4
    assert imagehub._target_concurrency("direct:zimage:" + gid) == 1
    _configure_model(monkeypatch, "h3v", [0, 1], {"0": 2, "1": 1}, 2,
                     cards=1)
    gidv0 = _group_id("VID", "h3v", [0])
    assert imagehub._local_group_capacity("h3v", gidv0) == 2
    assert imagehub._target_concurrency("direct:h3v:" + gidv0) == 1
    monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)
    monkeypatch.setattr(imagehub, "_svc_alive_cached", lambda _k: False)
    entries = imagehub._node_obs_img_models("VID", sched_targets={})
    e0 = [x for x in entries if x["group_id"] == gidv0][0]
    assert e0["workers"] == 1


def test_comfy_only_cards_normalized_and_heartbeat_matches_visible(monkeypatch):
    """ComfyUI-only 显式 cards=1 多卡规范化为整组；心跳只暴露可见卡匹配组。"""
    cleaned = imagehub._clean_img_models(
        {"flux2klein": {"enabled": True, "gpus": [0, 1], "workers": 2,
                        "cards": 1, "concurrency": 2}},
        allowed_gpus=[0, 1])
    assert cleaned["flux2klein"]["cards"] == 2
    norm = imagehub._normalize_img_model_cards(
        {"flux2klein": {"enabled": True, "gpus": [0, 1], "cards": 1}})
    assert norm["flux2klein"]["cards"] == 2
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    monkeypatch.setitem(imagehub._settings, "local_domains", {"IMG": True})
    monkeypatch.setitem(imagehub._settings, "reserved_gpus", [])
    monkeypatch.setitem(imagehub._settings, "model_enabled", {})
    monkeypatch.setitem(imagehub._settings, "img_models", {
        "flux2klein": {"enabled": True, "gpus": [0, 1], "workers": 2,
                       "cards": 1, "concurrency": 2}})
    monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0, 1])
    entries = imagehub._node_obs_img_models("IMG", sched_targets={})
    fl = [e for e in entries if e["model"] == "flux2klein"]
    assert len(fl) == 1
    assert fl[0]["group_id"] == _group_id("IMG", "flux2klein", [0, 1])
    assert fl[0]["workers"] == 1
    # 可见卡不匹配时不暴露不可执行组
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0])
    entries2 = imagehub._node_obs_img_models("IMG", sched_targets={})
    assert [e for e in entries2 if e["model"] == "flux2klein"] == []


def test_adopt_running_dynamic_instance_from_persisted_mapping(monkeypatch):
    """重启接管：持久化映射恢复动态实例并用卡/状态入账；动态 identity 唯一。"""
    with mock.patch.object(imagehub, "_SVC_INSTANCES", {}):
        monkeypatch.setattr(imagehub, "_DYN_PORT_MIN", 16000)
        monkeypatch.setattr(imagehub, "_DYN_PORT_COUNT", 4)
        monkeypatch.setattr(imagehub, "_dyn_port_reserved", lambda p: False)
        monkeypatch.setattr(imagehub, "_dyn_port_occupied", lambda p: False)
        d = imagehub._ensure_svc_instance("zimage@1")
        assert d is not None
        imagehub._SVC_INSTANCES.clear()
        monkeypatch.setattr(
            imagehub, "_discover_running_image_instance_keys",
            lambda: ["zimage@1"])
        monkeypatch.setattr(
            imagehub, "svc_alive",
            lambda k, timeout=3: k == "zimage@1")
        monkeypatch.setattr(imagehub, "_img_record_service_gpus",
                            lambda *a, **k: None)
        monkeypatch.setattr(imagehub, "_save_state", lambda *_a: None)
        imagehub._adopt_running_services()
        with imagehub._cond:
            assert (imagehub._state.get("inst_loaded") or {}).get("zimage@1")
        with imagehub._SERVICE_GPUS_LOCK:
            assert imagehub._SERVICE_GPUS.get("zimage@1") == [1]
        assert imagehub._svc_health_marked("zimage@1") is True


def test_dynamic_pid_identity_requires_unique_marker(monkeypatch):
    """动态实例 pid 匹配不得回落到共享 app 名；必须命中唯一环境/标签标识。"""
    class _F:
        def __init__(self, b):
            self._b = b
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def read(self):
            return self._b

    cmd = b"python\x00-m\x00uvicorn\x00zimage_server:app\x00--port\x0016000\x00"
    env = b"PATH=/x\x00IMAGEHUB_SVC_INSTANCE=zimage@0\x00"
    real_open = open

    def fake_open(path, *a, **k):
        if str(path) == "/proc/123/cmdline":
            return _F(cmd)
        if str(path) == "/proc/123/environ":
            return _F(env)
        return real_open(path, *a, **k)

    monkeypatch.setattr("builtins.open", fake_open)
    assert imagehub._pid_matches(123, "zimage@0") is True
    assert imagehub._pid_matches(123, "zimage@1") is False
    assert imagehub._img_group_pid_matches_strict(123, "zimage@0") is True
    assert imagehub._img_group_pid_matches_strict(123, "zimage@1") is False


def test_discover_running_image_instances_uses_container_label_evidence(
        monkeypatch):
    """释放/接管枚举除内存表外还识别运行容器 label + host 端口证据。"""
    class _R:
        returncode = 0
        stdout = "zimage@9\timagehub-zimage-g9\t127.0.0.1:16099->5565/tcp\n"
    monkeypatch.setattr(imagehub.subprocess, "run",
                        lambda *a, **k: _R())
    with mock.patch.object(imagehub, "_SVC_INSTANCES", {}):
        keys = imagehub._discover_running_image_instance_keys()
        assert "zimage@9" in keys
        d = imagehub._svc_def("zimage@9")
        assert d is not None and d["port"] == 16099


# ---------------------------------------------------------------------------
# 复审 Important-1~4 / Minor 回归
# ---------------------------------------------------------------------------

def test_acquire_bind_failure_does_not_stop_reused_or_other_active(monkeypatch):
    """bind 失败回滚：并发复用/其它 active 存在时不得 stop/清 inst_loaded；探针抖动保留实例。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(model="zimage", gpus=(0,), placement_id="plc_i1a",
                          request_id="req-i1a", attempt_id="att-i1a")),
        "IMG", "zimage", backend="direct")
    imagehub._img_placement_tls_clear()
    alive, started, stopped = {}, [], []
    _multi_instance_mocks(monkeypatch, alive, started, stopped)
    # 模拟 bind 期间另一请求已复用该实例（inst_active 变为 2）
    def race_bind(k, with_reason=False):
        with imagehub._cond:
            ia = imagehub._state.setdefault("inst_active", {})
            ia[k] = int(ia.get(k) or 0) + 1
        return (False, "state_changed")
    monkeypatch.setattr(imagehub, "_img_group_bind_ctx", race_bind)
    with pytest.raises(RuntimeError):
        with imagehub._img_placement_scope(ctx):
            imagehub.acquire_model("zimage")
    assert stopped == []                     # 其它在途引用仍在，不得停服
    with imagehub._cond:
        assert imagehub._state["inst_active"].get("zimage") == 1
        assert (imagehub._state.get("inst_loaded") or {}).get("zimage")
        assert imagehub._state["loaded"] == "zimage"
    imagehub._img_group_release_ref("lease-img-a")
    # 探针抖动：保留已启动实例，仅回滚本请求引用
    with imagehub._cond:
        imagehub._state["inst_active"] = {}
        imagehub._state["inst_loaded"] = {}
        imagehub._state["loaded"] = None
    ctx2 = imagehub._img_adopt_placement(
        _request(_headers(model="zimage", gpus=(0,), placement_id="plc_i1b",
                          request_id="req-i1b", attempt_id="att-i1b")),
        "IMG", "zimage", backend="direct")
    imagehub._img_placement_tls_clear()
    started.clear(); stopped.clear(); alive.clear()
    monkeypatch.setattr(
        imagehub, "_img_group_bind_ctx",
        lambda k, with_reason=False: (False, "svc_probe_failed"))
    with pytest.raises(RuntimeError):
        with imagehub._img_placement_scope(ctx2):
            imagehub.acquire_model("zimage")
    assert stopped == []
    with imagehub._cond:
        assert imagehub._state["active"] == 0
        assert (imagehub._state.get("inst_loaded") or {}).get("zimage")
        assert imagehub._state["loaded"] == "zimage"
    imagehub._img_group_release_ref("lease-img-b")


def test_reuse_bind_failure_accounts_ref_without_stopping(monkeypatch):
    """reuse 路径 bind 失败：只回滚本请求引用，不误停共享实例。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(model="zimage", gpus=(0,), placement_id="plc_i1c",
                          request_id="req-i1c", attempt_id="att-i1c")),
        "IMG", "zimage", backend="direct")
    imagehub._img_placement_tls_clear()
    alive, started, stopped = {}, [], []
    _multi_instance_mocks(monkeypatch, alive, started, stopped)
    with imagehub._img_placement_scope(ctx):
        imagehub.acquire_model("zimage")
    assert len(started) == 1
    monkeypatch.setattr(
        imagehub, "_img_group_bind_ctx",
        lambda k, with_reason=False: (False, "state_changed"))
    with pytest.raises(RuntimeError):
        with imagehub._img_placement_scope(ctx):
            imagehub.acquire_model("zimage")
    assert stopped == []
    with imagehub._cond:
        assert imagehub._state["inst_active"].get("zimage") == 1
        assert (imagehub._state.get("inst_loaded") or {}).get("zimage")
    imagehub.release_model()
    imagehub._img_group_release_ref("lease-img-a")


def test_container_state_unknown_fail_closed_present_and_adopt(monkeypatch):
    """docker inspect None：_svc_instance_present 视为存在，接管清理走 stop 而非 finalize。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "h3t", [0], {"0": 1}, 1, cards=1)
    monkeypatch.setattr(imagehub, "_dyn_port_reserved", lambda p: False)
    monkeypatch.setattr(imagehub, "_dyn_port_occupied", lambda p: False)
    with mock.patch.object(imagehub, "_SVC_INSTANCES", {}):
        d = imagehub._ensure_svc_instance("h3t@0")
        assert d and d.get("container")
        monkeypatch.setattr(imagehub, "_img_containers_stopped", lambda _c: None)
        monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
        monkeypatch.setattr(imagehub, "_svc_health_marked", lambda _k: False)
        monkeypatch.setattr(imagehub, "_img_service_starting", lambda _k: False)
        with imagehub._cond:
            imagehub._state["inst_active"] = {}
            imagehub._state["inst_loading"] = {}
            imagehub._state["inst_stopping"] = {}
            imagehub._state["loaded"] = None
        assert imagehub._svc_instance_present("h3t@0") is True
        # 接管清理：状态未知 -> 必须 stop_service，不得 finalize 后遗留容器
        stopped = []
        monkeypatch.setattr(imagehub, "svc_alive",
                            lambda k, timeout=3: False)
        monkeypatch.setattr(imagehub, "stop_service",
                            lambda k: stopped.append(k) or True)
        monkeypatch.setattr(
            imagehub, "_discover_running_image_instance_keys",
            lambda: ["h3t@0"])
        imagehub._adopt_dynamic_running_instances()
        assert stopped == ["h3t@0"]


def test_adopt_running_services_adopts_all_live_base_services(monkeypatch):
    """重启接管遍历全部存活 base-key 服务，不只首个。"""
    monkeypatch.setattr(
        imagehub, "svc_alive",
        lambda k, timeout=3: k in ("qwen", "zimage"))
    recorded = {}
    def rec(k, env=None):
        recorded[k] = True
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS[k] = [0 if k == "qwen" else 1]
    monkeypatch.setattr(imagehub, "_img_record_service_gpus", rec)
    monkeypatch.setattr(imagehub, "_save_state", lambda *_a: None)
    monkeypatch.setattr(imagehub, "_discover_running_image_instance_keys",
                        lambda: [])
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS.clear()
    with imagehub._cond:
        imagehub._state["inst_loaded"] = {}
        imagehub._state["inst_active"] = {}
        imagehub._state["inst_loading"] = {}
        imagehub._state["loaded"] = None
    imagehub._adopt_running_services()
    with imagehub._cond:
        loaded = dict(imagehub._state.get("inst_loaded") or {})
        assert loaded.get("qwen") is True and loaded.get("zimage") is True
        assert imagehub._state["loaded"] in ("qwen", "zimage")
    with imagehub._SERVICE_GPUS_LOCK:
        assert imagehub._SERVICE_GPUS.get("qwen") == [0]
        assert imagehub._SERVICE_GPUS.get("zimage") == [1]
    assert imagehub._svc_health_marked("qwen") is True
    assert imagehub._svc_health_marked("zimage") is True


def test_evict_probe_outside_cond_and_stop_protection(monkeypatch):
    """驱逐等待期间不持 _cond 做容器探测；停止前服务锁内复核 active/loading。"""
    with imagehub._cond:
        imagehub._state["inst_active"] = {"zimage@0": 1}
        imagehub._state["inst_loading"] = {}
        imagehub._state["inst_stopping"] = {}
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS.clear()
        imagehub._SERVICE_GPUS["zimage@0"] = [0]
    entered = threading.Event()
    release = threading.Event()
    def slow_present(k):
        entered.set()
        release.wait(3)
        return True
    monkeypatch.setattr(imagehub, "_svc_instance_present", slow_present)
    stopped = []
    monkeypatch.setattr(imagehub, "stop_service",
                        lambda k: stopped.append(k) or True)
    out = {}
    def run():
        out["keys"] = imagehub._evict_conflicting_image_instances(
            [0], timeout=4.0)
    t = threading.Thread(target=run)
    t.start()
    assert entered.wait(2)
    cond_ok = threading.Event()
    def touch_cond():
        with imagehub._cond:
            cond_ok.set()
    t2 = threading.Thread(target=touch_cond)
    t2.start()
    assert cond_ok.wait(1.0)     # 探测阻塞时 _cond 仍可获取（未在锁内 docker inspect）
    release.set()
    t2.join(2)
    time.sleep(0.1)
    with imagehub._cond:
        imagehub._state["inst_active"] = {}
        imagehub._cond.notify_all()
    t.join(4)
    assert out.get("keys") == ["zimage@0"]
    assert stopped == ["zimage@0"]
    # 服务锁内 active 复核：仍有在途返回 busy，不得停服
    with imagehub._cond:
        imagehub._state["inst_active"] = {"zimage@0": 1}
    stopped.clear()
    assert imagehub._stop_instance_if_idle("zimage@0") == "busy"
    assert stopped == []
    with imagehub._cond:
        imagehub._state["inst_active"] = {}
    assert imagehub._stop_instance_if_idle("zimage@0") is True
    assert stopped == ["zimage@0"]


def test_never_bound_unstarted_comfy_not_stopped(monkeypatch):
    """未绑定且未由本组启动的 ComfyUI 组释放不得误停共享 ComfyUI。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "qwen", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=2)
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0, 1])
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(model="qwen", gpus=(0, 1), workers=2,
                          placement_id="plc_nbc", request_id="req-nbc",
                          attempt_id="att-nbc")),
        "IMG", "qwen", backend="comfy")
    imagehub._img_placement_tls_clear()
    stopped = []
    monkeypatch.setattr(imagehub, "stop_service",
                        lambda k: stopped.append(k) or True)
    imagehub._img_group_release_ref(ctx["lease_id"])
    assert "comfy" not in stopped
    assert imagehub._img_group_snapshot(ctx["lease_id"]) is None
    assert "/api/cluster/lease/release" in center.paths()


def test_store_corrupt_and_blocked_port_fail_closed(monkeypatch):
    """持久化映射损坏/端口不在专用段时动态启动 fail-closed；只读查询不抛出。"""
    with open(imagehub._SVC_INSTANCE_STORE, "w", encoding="utf-8") as f:
        f.write("{bad json")
    with mock.patch.object(imagehub, "_SVC_INSTANCES", {}):
        assert imagehub._svc_def("h3t@0") is None
        with pytest.raises(RuntimeError):
            imagehub._ensure_svc_instance("h3t@0")
    import json as _json
    with open(imagehub._SVC_INSTANCE_STORE, "w", encoding="utf-8") as f:
        _json.dump({"h3t@0": {"base": "h3t", "port": 5651,
                              "gpus": [0], "container": "x"}}, f)
    with mock.patch.object(imagehub, "_SVC_INSTANCES", {}):
        with pytest.raises(RuntimeError):
            imagehub._ensure_svc_instance("h3t@0")


def test_heartbeat_backend_comfy_hides_unexecutable_groups(monkeypatch):
    """节点 backend=comfy 时非 comfy-only 单卡组不暴露；仅整组匹配可见卡才暴露。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    monkeypatch.setitem(imagehub._settings, "local_domains", {"IMG": True})
    monkeypatch.setitem(imagehub._settings, "reserved_gpus", [])
    monkeypatch.setitem(imagehub._settings, "model_enabled", {})
    monkeypatch.setitem(imagehub._settings, "backend", "comfy")
    _configure_model(monkeypatch, "zimage", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=1)
    monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0, 1])
    entries = imagehub._node_obs_img_models("IMG", sched_targets={})
    assert [e for e in entries if e["model"] == "zimage"] == []
    _configure_model(monkeypatch, "zimage", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=2)
    entries2 = imagehub._node_obs_img_models("IMG", sched_targets={})
    zs = [e for e in entries2 if e["model"] == "zimage"]
    assert len(zs) == 1
    assert zs[0]["group_id"] == _group_id("IMG", "zimage", [0, 1])
    # direct_only 模型（Tela h3t）不受节点默认 backend=comfy 过滤：
    # 它由 Tela 直连执行，单卡组应正常暴露
    _configure_model(monkeypatch, "h3t", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=1)
    entries3 = imagehub._node_obs_img_models("IMG", sched_targets={})
    h3ts = [e for e in entries3 if e["model"] == "h3t"]
    assert len(h3ts) == 2
    assert {tuple(e["actual_gpus"] or ()) for e in h3ts} == {()}
    assert len({e["group_id"] for e in h3ts}) == 2


def test_image_busy_includes_inst_stopping_cross_domain(monkeypatch):
    """inst_stopping 窗口内跨域 _image_busy(gpus) 为 True；释放后归零。"""
    monkeypatch.setattr(imagehub, "_sched", None)
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS.clear()
        imagehub._SERVICE_GPUS["zimage@0"] = [0]
    with imagehub._cond:
        imagehub._state["active"] = 0
        imagehub._state["switching"] = False
        imagehub._state["image_pending"] = 0
        imagehub._state["inst_active"] = {}
        imagehub._state["inst_loading"] = {}
        imagehub._state["inst_stopping"] = {"zimage@0": 1}
    assert imagehub._image_busy(gpus=[0]) is True
    assert imagehub._image_busy_target_gpus() == [0]
    assert imagehub._image_busy(gpus=[1]) is False
    # 释放 stopping 后归零
    with imagehub._cond:
        imagehub._state["inst_stopping"] = {}
        imagehub._cond.notify_all()
    assert imagehub._image_busy(gpus=[0]) is False
    # 停止中实例用卡未知 fail-closed -> 全部冲突
    with imagehub._cond:
        imagehub._state["inst_stopping"] = {"mystery": 1}
    assert imagehub._image_busy_target_gpus() is None
    assert imagehub._image_busy(gpus=[0]) is True
    with imagehub._cond:
        imagehub._state["inst_stopping"] = {}


def test_run_comfy_ensure_failure_marks_started_before_attempt(monkeypatch):
    """ensure_comfy 尝试前（未存活时）即置 started，失败后可清理已拉起进程。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "qwen", [0, 1], {"0": 1, "1": 1}, 2,
                     cards=2)
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0, 1])
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(model="qwen", gpus=(0, 1), workers=2,
                          placement_id="plc_cf", request_id="req-cf",
                          attempt_id="att-cf")),
        "IMG", "qwen", backend="comfy")
    imagehub._img_placement_tls_clear()
    monkeypatch.setattr(imagehub, "_comfy_running",
                        lambda timeout=2: False)
    monkeypatch.setattr(imagehub, "ensure_comfy", lambda *a, **k: False)
    with imagehub._img_placement_scope(ctx):
        res = imagehub._run_comfy("qwen", "p", 64, 64, 1)
    assert res.get("status") == "error"
    entry = imagehub._img_group_snapshot(ctx["lease_id"])
    assert entry is not None and entry.get("started") is True


def test_gc_and_hydrate_do_not_resurrect_released_instance(monkeypatch):
    """hydrate/gc 同一锁内删 store：已回收动态 key 不会被只读查询写回。"""
    monkeypatch.setattr(imagehub, "_dyn_port_reserved", lambda p: False)
    monkeypatch.setattr(imagehub, "_dyn_port_occupied", lambda p: False)
    with mock.patch.object(imagehub, "_SVC_INSTANCES", {}):
        d = imagehub._ensure_svc_instance("h3t@0")
        assert d is not None
        # 无 ledger/active 引用时 GC 同时清注册表与 store
        imagehub._gc_svc_instance_key("h3t@0")
        assert "h3t@0" not in imagehub._SVC_INSTANCES
        assert "h3t@0" not in imagehub._svc_instance_store_load(strict=False)
        # 之后只读查询不得复活旧定义
        assert imagehub._svc_def("h3t@0") is None
        assert "h3t@0" not in imagehub._SVC_INSTANCES


def test_stop_instance_if_idle_gc_after_clearing_stopping(monkeypatch):
    """_stop_instance_if_idle 清 inst_stopping 后补做动态实例 GC。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "h3t", [0], {"0": 1}, 1, cards=1)
    monkeypatch.setattr(imagehub, "_dyn_port_reserved", lambda p: False)
    monkeypatch.setattr(imagehub, "_dyn_port_occupied", lambda p: False)
    with mock.patch.object(imagehub, "_SVC_INSTANCES", {}):
        d = imagehub._ensure_svc_instance("h3t@0")
        assert d is not None
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.clear()
            imagehub._SERVICE_GPUS["h3t@0"] = [0]
        with imagehub._cond:
            imagehub._state["inst_active"] = {}
            imagehub._state["inst_loading"] = {}
            imagehub._state["inst_stopping"] = {}
        def fake_stop(k):
            with imagehub._SERVICE_GPUS_LOCK:
                imagehub._SERVICE_GPUS.pop(k, None)
            return True
        monkeypatch.setattr(imagehub, "stop_service", fake_stop)
        assert imagehub._stop_instance_if_idle("h3t@0") is True
        assert "h3t@0" not in imagehub._SVC_INSTANCES
        assert "h3t@0" not in imagehub._svc_instance_store_load(strict=False)
        with imagehub._cond:
            assert not (imagehub._state.get("inst_stopping") or {}).get("h3t@0")


def test_adopt_base_service_fallback_gpu_record_when_pid_env_missing(
        monkeypatch):
    """base 服务接管时 pid env 读取失败需按配置补 fallback GPU 记录。"""
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    _configure_model(monkeypatch, "qwen", [1], {"1": 1}, 1)
    monkeypatch.setattr(imagehub, "svc_alive",
                        lambda k, timeout=3: k == "qwen")
    monkeypatch.setattr(imagehub, "_img_record_service_gpus",
                        lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "_save_state", lambda *_a: None)
    monkeypatch.setattr(imagehub, "_discover_running_image_instance_keys",
                        lambda: [])
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS.clear()
    with imagehub._cond:
        imagehub._state["inst_loaded"] = {}
        imagehub._state["inst_active"] = {}
        imagehub._state["inst_loading"] = {}
        imagehub._state["loaded"] = None
    imagehub._adopt_running_services()
    with imagehub._SERVICE_GPUS_LOCK:
        assert imagehub._SERVICE_GPUS.get("qwen") == [1]
    with imagehub._cond:
        assert (imagehub._state.get("inst_loaded") or {}).get("qwen") is True


def test_discover_proc_instance_marker_keys_fallback(monkeypatch):
    """store 损坏兜底：从 /proc 环境唯一标识发现动态实例键。"""
    class _F:
        def __init__(self, b):
            self._b = b
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def read(self):
            return self._b
    real_listdir = os.listdir
    monkeypatch.setattr(
        imagehub.os, "listdir",
        lambda p: ["123", "self"] if p == "/proc" else real_listdir(p))
    def fake_open(path, *a, **k):
        if str(path) == "/proc/123/environ":
            return _F(b"PATH=/x\x00IMAGEHUB_SVC_INSTANCE=h3t@0\x00")
        return _F(b"")
    monkeypatch.setattr("builtins.open", fake_open)
    assert imagehub._discover_proc_instance_marker_keys() == {"h3t@0"}


def test_docker_container_identity_supports_docker28_networks(monkeypatch):
    """Docker 28 无顶层 NetworkSettings.IPAddress：从 Networks 枚举获取容器 IP。"""
    calls = []

    class R:
        def __init__(self, rc, out):
            self.returncode = rc
            self.stdout = out
            self.stderr = ""

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if cmd[:2] == ["/usr/bin/docker", "inspect"]:
            assert "NetworkSettings.Networks" in cmd[3]
            return R(0, "cid123 2026-12-18T00:00:00Z true 456 "
                       "172.18.0.5 \n")
        if cmd[:2] == ["/usr/bin/docker", "port"]:
            return R(0, "127.0.0.1:5572\n")
        return R(1, "")

    monkeypatch.setattr(imagehub.subprocess, "run", fake_run)
    ident = imagehub._docker_container_identity("h3t")
    assert ident is not None
    assert ident["pid"] == 456
    assert ident["ip"] == "172.18.0.5"
    assert ident["ips"] == ["172.18.0.5"]
    assert ident["container_port"] == 8765


def test_svc_alive_rejects_foreign_port_listener(monkeypatch):
    """基础键直连服务 HTTP 200 但端口由其它进程监听（如 laya-serve 占 5560）不算存活。"""
    class R:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b"{}"
    monkeypatch.setattr(imagehub.urllib.request, "urlopen",
                        lambda *a, **k: R())
    monkeypatch.setattr(imagehub, "_img_service_port_listening",
                        lambda k: False if k == "edit" else True)
    assert imagehub.svc_alive("edit") is False
    assert imagehub.svc_alive("zimage") is True
    # 端口探针未知(None)保持兼容（不因基础设施缺失误杀）
    monkeypatch.setattr(imagehub, "_img_service_port_listening",
                        lambda k: None)
    assert imagehub.svc_alive("edit") is True


def test_svc_alive_container_requires_container_identity(monkeypatch):
    """容器服务 svc_alive 需 _docker_container_identity 背书，身份未知 fail-closed。"""
    class R:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"ok": true, "ready": true}'
    monkeypatch.setattr(imagehub.urllib.request, "urlopen", lambda *a, **k: R())
    monkeypatch.setattr(imagehub, "_docker_container_identity", lambda k: None)
    assert imagehub.svc_alive("h3t") is False
    monkeypatch.setattr(imagehub, "_docker_container_identity",
                        lambda k: {"id": "cid", "pid": 1, "ip": "1.2.3.4"})
    assert imagehub.svc_alive("h3t") is True


def test_bind_ctx_restarts_renewer_after_service_stop(monkeypatch):
    """停旧模型服务会停 keepalive；成功改绑新服务后必须重启续期线程。"""
    _configure_model(monkeypatch, "zimage", [0], {"0": 1}, 1)
    center = _Center()
    _patch_center(monkeypatch, center)
    renew_calls = []
    monkeypatch.setattr(imagehub, "_img_group_start_renewer",
                        lambda entry=None: renew_calls.append(
                            copy.deepcopy(entry)))
    monkeypatch.setattr(imagehub, "_img_group_start_release_retry",
                        lambda entry=None: None)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(placement_id="plc_renew")), "IMG", "zimage",
        backend="direct")
    imagehub._img_placement_tls_clear()
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("zimage") is True
    n0 = len(renew_calls)
    # 模拟旧服务停止：release_svc 标记组释放并 stop_keepalive
    imagehub._img_group_release_svc("zimage")
    with imagehub._IMG_GROUPS_LOCK:
        cur = imagehub._IMG_GROUPS["lease-img-a"]
        assert cur["releasing"] is True
    # 服务恢复后重新绑定同一租约/服务
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("zimage") is True
    assert len(renew_calls) == n0 + 1
    with imagehub._IMG_GROUPS_LOCK:
        cur = imagehub._IMG_GROUPS["lease-img-a"]
        assert cur["releasing"] is False and cur["stopping"] is False


def test_img_start_renewer_idempotent_for_same_lease(monkeypatch):
    """重复 bind 同租约不得反复重建续期线程与重置计时。"""
    monkeypatch.setattr(imagehub, "_img_group_start_renewer",
                        _REAL_IMG_GROUP_START_RENEWER)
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
    entry = {"id": "lease-img-ren-idem", "epoch": 1,
             "expires": time.time() + 1800, "gpus": [0]}
    old_stop = dict(imagehub._IMG_GROUP_STOP)
    old_threads = dict(imagehub._IMG_GROUP_THREADS)
    try:
        with imagehub._IMG_GROUPS_LOCK:
            imagehub._IMG_GROUP_STOP.clear()
            imagehub._IMG_GROUP_THREADS.clear()
        imagehub._img_group_ensure_renewer(entry)
        first_ev = imagehub._IMG_GROUP_STOP.get("lease-img-ren-idem")
        imagehub._img_group_ensure_renewer(entry)
        assert len(created) == 1
        assert imagehub._IMG_GROUP_STOP.get("lease-img-ren-idem") is first_ev
        assert first_ev is not None and not first_ev.is_set()
    finally:
        with imagehub._IMG_GROUPS_LOCK:
            for ev in list(imagehub._IMG_GROUP_STOP.values()):
                try:
                    ev.set()
                except Exception:
                    pass
            imagehub._IMG_GROUP_STOP.clear()
            imagehub._IMG_GROUP_STOP.update(old_stop)
            imagehub._IMG_GROUP_THREADS.clear()
            imagehub._IMG_GROUP_THREADS.update(old_threads)
