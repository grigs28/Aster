"""Task3B：IMG/VID 节点域级租约同 lease/group_id 多模型适配聚焦测试。

覆盖：
- 同 lease_id/epoch 复用同卡形状多模型（models/used_profiles/users 引用）；
- 不同 cards/不支持该卡模型未接单拒绝，多卡整组回归；
- 安全模型切换（旧模型在途等待/不打断、空闲后停旧 bind 新、fail-closed 绑定）；
- 共享租约释放覆盖全部 used/current 服务且不误停无关卡，失败重试幂等；
- 同 gid 多模型心跳 per-model loaded/actual/available/active/queue/stopping 独立；
- 配置收敛保留共享租约、移除禁用模型保留 used_profiles、最后无模型才释放。
"""

import contextlib
import copy
import json
import os
import tempfile
import threading
import time

import pytest
from starlette.requests import Request

TMP = tempfile.mkdtemp(prefix="imagehub-img-mm-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import app as imagehub  # noqa: E402
import placement  # noqa: E402


def _gid(domain, gpus=(0,)):
    return placement.make_group_id(domain, list(gpus))


def _request(headers=None, path="/v1/images/generations", method="POST"):
    items = [(k.lower().encode(), str(v).encode())
             for k, v in (headers or {}).items()]
    return Request({
        "type": "http", "asgi": {"version": "3.0"},
        "http_version": "1.1", "method": method, "scheme": "https",
        "path": path, "raw_path": path.encode(),
        "query_string": b"", "headers": items,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 5569), "session": {},
    }, lambda: None)


def _headers(domain="IMG", model="zimage", gpus=(0,), workers=1, mem=0,
             placement_id="plc_mm", request_id="req-mm", attempt_id="att-mm",
             group_id=None):
    return {
        "X-Aster-Placement-Id": placement_id,
        "X-Aster-Request-Id": request_id,
        "X-Aster-Attempt-Id": attempt_id,
        "X-Aster-Model": model,
        "X-Aster-Group-Id": group_id or _gid(domain, gpus),
        "X-Aster-Gpus": json.dumps(list(gpus)),
        "X-Aster-Workers": str(workers),
        "X-Aster-Mem-Budget-Mb": str(mem),
    }


class _Center:
    def __init__(self, lease_id="lease-shared", epoch=1):
        self.lease_id = lease_id
        self.epoch = epoch
        self.calls = []
        self.lock = threading.Lock()
        self.release_error = None

    def __call__(self, path, payload, timeout=30):
        with self.lock:
            self.calls.append((path, copy.deepcopy(payload)))
        if path.endswith("/acquire"):
            raise AssertionError("placement 请求不得二次 acquire(default)")
        if path.endswith("/adopt"):
            return {
                "ok": True, "lease_id": self.lease_id,
                "epoch": self.epoch, "server_id": "srv-mm",
                "domain": payload["domain"], "model": payload["model"],
                "group_id": payload["group_id"],
                "gpus": list(payload["gpus"]),
                "workers": int(payload["workers"]),
                "mem_budget_mb": int(payload["mem_budget_mb"]),
                "expires_at": time.time() + 1800,
            }
        if path.endswith("/release"):
            if self.release_error is not None:
                raise self.release_error
            return {"ok": True}
        if path.endswith("/renew"):
            return {"ok": True}
        raise AssertionError(path)

    def paths(self):
        with self.lock:
            return [p for p, _ in self.calls]

    def releases(self):
        with self.lock:
            return [b for p, b in self.calls if p.endswith("/release")]


def _configure_model(monkeypatch, model, gpus=(0,), workers=None, cards=1,
                     enabled=True):
    gpus = list(gpus)
    if workers is None:
        workers = len(gpus)
    row = {"enabled": enabled, "gpus": gpus, "workers": workers,
           "cards": cards,
           "workers_map": {str(g): 1 for g in gpus}}
    img_models = dict(imagehub._settings.get("img_models") or {})
    img_models[model] = row
    monkeypatch.setitem(imagehub._settings, "img_models", img_models)
    local_domains = dict(imagehub._settings.get("local_domains") or {})
    local_domains["IMG"] = True
    local_domains["VID"] = True
    monkeypatch.setitem(imagehub._settings, "local_domains", local_domains)
    monkeypatch.setitem(imagehub._settings, "reserved_gpus", [])
    monkeypatch.setitem(imagehub._settings, "model_enabled", {})


def _patch_center(monkeypatch, center):
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)


@pytest.fixture(autouse=True)
def img_env(monkeypatch):
    old_role = imagehub.APP_ROLE
    old_settings = copy.deepcopy(imagehub._settings)
    old_state = copy.deepcopy(imagehub._state)
    old_groups = copy.deepcopy(imagehub._IMG_GROUPS)
    old_svc_gpus = copy.deepcopy(imagehub._SERVICE_GPUS)
    old_comfy = copy.deepcopy(imagehub._comfy_state)
    with imagehub._VIDEO_JOBS_LOCK:
        old_video_jobs = dict(imagehub._VIDEO_JOBS)
    # 测试隔离：避免前序用例遗留的启用模型影响域级配置收敛断言。
    imagehub._settings["img_models"] = {}
    imagehub._settings["model_enabled"] = {}
    imagehub.APP_ROLE = "node"
    with imagehub._cond:
        imagehub._state.update({"loaded": None, "comfy_loaded": None,
                                "active": 0, "switching": False,
                                "target": None, "image_pending": 0,
                                "inst_active": {}, "inst_loading": {},
                                "inst_loaded": {}})
    imagehub._comfy_state.clear()
    imagehub._comfy_state.update({"model": None, "confirmed_model": None})
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS.clear()
    imagehub._IMG_STOPPING_SVCS.clear()
    with imagehub._IMG_SVC_STARTING_LOCK:
        imagehub._IMG_SVC_STARTING.clear()
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS.clear()
    if hasattr(imagehub, "_IMG_SVC_STOP_GEN"):
        imagehub._IMG_SVC_STOP_GEN.clear()
    monkeypatch.setattr(imagehub, "_img_group_start_renewer",
                        lambda entry=None: None)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    monkeypatch.setattr(imagehub, "_img_containers_stopped", lambda _c: True)
    monkeypatch.setattr(imagehub, "_read_proc_argv", lambda _pid: [])
    monkeypatch.setattr(imagehub, "_read_pid", lambda _k: None)
    monkeypatch.setattr(imagehub, "_cluster_config_refresh", lambda: None)
    monkeypatch.setattr(imagehub, "_asr_release_for_image",
                        lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "_save_state", lambda *_a: None)
    monkeypatch.setitem(imagehub._settings, "gate", False)

    def _sync_release_retry(entry):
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
    imagehub._settings.clear()
    imagehub._settings.update(old_settings)
    with imagehub._cond:
        imagehub._state.clear()
        imagehub._state.update(old_state)
    imagehub._IMG_GROUPS.clear()
    imagehub._IMG_GROUPS.update(old_groups)
    imagehub._SERVICE_GPUS.clear()
    imagehub._SERVICE_GPUS.update(old_svc_gpus)
    imagehub._comfy_state.clear()
    imagehub._comfy_state.update(old_comfy)
    imagehub._IMG_STOPPING_SVCS.clear()
    with imagehub._IMG_SVC_STARTING_LOCK:
        imagehub._IMG_SVC_STARTING.clear()
    if hasattr(imagehub, "_IMG_SVC_STOP_GEN"):
        imagehub._IMG_SVC_STOP_GEN.clear()
    with imagehub._VIDEO_JOBS_LOCK:
        imagehub._VIDEO_JOBS.clear()
        imagehub._VIDEO_JOBS.update(old_video_jobs)
    imagehub._img_placement_tls_clear()


def _adopt(monkeypatch, model, gpus=(0,), domain="IMG", workers=None,
           cards=1, placement_id=None, center=None, backend="direct",
           backend_models=None):
    gpus = list(gpus)
    if workers is None:
        workers = len(gpus)
    _configure_model(monkeypatch, model, gpus, workers=workers, cards=cards)
    if center is None:
        center = _Center()
    _patch_center(monkeypatch, center)
    hdr = _headers(domain=domain, model=model, gpus=gpus, workers=workers,
                   placement_id=placement_id or f"plc_{model}_{len(gpus)}",
                   request_id=f"req_{model}",
                   attempt_id=f"att_{model}")
    ctx = imagehub._img_adopt_placement(_request(hdr), domain, model,
                                        backend=backend)
    imagehub._img_placement_tls_clear()
    return ctx, center


def _fake_svc_mocks(monkeypatch, alive, started, stopped, clear_on_stop=True):
    def fake_start(k, timeout=600):
        c = imagehub._img_placement_current()
        gpus = (list(c["gpus"]) if c else
                imagehub._svc_gpus_from_key(k) or [0])
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS[k] = list(gpus)
        alive[k] = True
        try:
            imagehub._svc_health_set(k, True)
        except Exception:
            pass
        started.append(k)
        return True

    def fake_stop(k):
        stopped.append(k)
        alive[k] = False
        if clear_on_stop:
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


# ---------------------------------------------------------------------------
# 1) 同 lease 多模型 adopt / profile / 引用计数 / 卡约束
# ---------------------------------------------------------------------------

def test_same_lease_adopt_two_models_merges_profiles_and_refcount(monkeypatch):
    center = _Center()
    ctx_z, center = _adopt(monkeypatch, "zimage", (0,), placement_id="plc_z",
                           center=center)
    ctx_h, center = _adopt(monkeypatch, "h3", (0,), placement_id="plc_h",
                           center=center)
    assert ctx_z["lease_id"] == ctx_h["lease_id"] == "lease-shared"
    assert ctx_z["model"] == "zimage" and ctx_h["model"] == "h3"
    assert ctx_z["plan"]["svc"] == "zimage" and ctx_h["plan"]["svc"] == "h3"
    assert center.paths() == ["/api/cluster/lease/adopt"] * 2
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["users"] == 2
    assert set(entry["models"]) == {"zimage", "h3"}
    assert set(entry["used_profiles"]) == {"zimage", "h3"}
    assert entry["models"]["zimage"]["svc"] == "zimage"
    assert entry["models"]["h3"]["svc"] == "h3"
    assert entry["models"]["h3"]["workers"] == 1
    # 兼容字段保留首个模型，业务决策不依赖它
    assert entry["model"] == "zimage" and entry["workers"] == 1
    # 首个模型请求结束不提前释放共享租约
    imagehub._img_group_release_ref("lease-shared", model="zimage")
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["users"] == 1 and entry["releasing"] is False
    # 另一个模型仍在（未释放），租约继续保留
    imagehub._img_group_release_ref("lease-shared", model="h3")
    releases = center.releases()
    assert [r["lease_id"] for r in releases] == ["lease-shared"]


def test_model_not_supporting_lease_card_rejected_before_adopt(monkeypatch):
    center = _Center()
    ctx_z, center = _adopt(monkeypatch, "zimage", (0,), placement_id="plc_z",
                           center=center)
    # moss 只配置在 GPU1：请求 GPU0 域级租约必须未接单拒绝
    _configure_model(monkeypatch, "moss", (1,), workers=1)
    before = list(center.calls)
    with pytest.raises(imagehub.PlacementNotAdmitted) as ei:
        imagehub._img_adopt_placement(
            _request(_headers(model="moss", gpus=(0,),
                              placement_id="plc_bad")),
            "IMG", "moss", backend="direct")
    assert ei.value.status_code == 400
    assert center.calls == before
    imagehub._img_group_release_ref(ctx_z["lease_id"], model="zimage")


def test_multi_card_models_reuse_group_and_reject_single_card(monkeypatch):
    center = _Center(lease_id="lease-2c")
    ctx_q, center = _adopt(monkeypatch, "qwen", (0, 1), workers=2, cards=2,
                           placement_id="plc_q", center=center)
    ctx_m, center = _adopt(monkeypatch, "moss", (0, 1), workers=2, cards=2,
                           placement_id="plc_m", center=center)
    assert ctx_q["lease_id"] == ctx_m["lease_id"] == "lease-2c"
    entry = imagehub._img_group_snapshot("lease-2c")
    assert set(entry["models"]) == {"qwen", "moss"}
    assert entry["gpus"] == [0, 1]
    # cards=2 模型单卡 placement 必须被拒
    before = list(center.calls)
    with pytest.raises(imagehub.PlacementNotAdmitted):
        imagehub._img_adopt_placement(
            _request(_headers(model="qwen", gpus=(0,), workers=1,
                              placement_id="plc_1c")),
            "IMG", "qwen", backend="direct")
    assert center.calls == before
    imagehub._img_group_release_ref("lease-2c", model="qwen")
    imagehub._img_group_release_ref("lease-2c", model="moss")


# ---------------------------------------------------------------------------
# 2) 模型切换：不误认 resident、不打断在途、空闲后停旧 bind 新、fail-closed
# ---------------------------------------------------------------------------

def test_switch_does_not_mistake_old_service_for_new_model_and_waits_busy(
        monkeypatch):
    center = _Center()
    ctx_z, center = _adopt(monkeypatch, "zimage", (0,), placement_id="plc_z",
                           center=center)
    alive, started, stopped = {}, [], []
    _fake_svc_mocks(monkeypatch, alive, started, stopped)
    with imagehub._img_placement_scope(ctx_z):
        imagehub.acquire_model("zimage")
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["resident"] is True and entry["svc"] == "zimage"
    assert entry["bound_model"] == "zimage"
    # 旧模型在途
    ctx_h, center = _adopt(monkeypatch, "h3", (0,), placement_id="plc_h",
                           center=center)
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["users"] == 2
    assert entry["svc"] == "zimage" and entry["bound_model"] == "zimage"
    assert entry["resident"] is True
    # 新模型上下文不得把旧 zimage 服务当作 h3 resident 绑定
    with imagehub._img_placement_scope(ctx_h):
        ok, reason = imagehub._img_group_bind_ctx_status("zimage")
        assert ok is False and reason == "plan_mismatch"
        assert imagehub._img_group_bind_ctx("h3") is False
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["bound_model"] == "zimage" and entry["svc"] == "zimage"
    # 新模型 acquire 必须等旧模型在途结束，不得硬停
    acquired = threading.Event()
    release_ev = threading.Event()

    def run_h():
        with imagehub._img_placement_scope(ctx_h):
            imagehub.acquire_model("h3")
            acquired.set()
            release_ev.wait(5)
            imagehub.release_model()

    t = threading.Thread(target=run_h)
    t.start()
    try:
        time.sleep(0.3)
        assert not acquired.is_set()
        assert "h3" not in started
        assert "zimage" not in stopped
        # 旧模型请求结束：新模型安全停旧并启动/绑定 h3
        imagehub.release_model()
        assert acquired.wait(3)
    finally:
        release_ev.set()
        t.join(5)
    assert started == ["zimage", "h3"]
    assert stopped == ["zimage"]
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["resident"] is True and entry["svc"] == "h3"
    assert entry["bound_model"] == "h3"
    assert "zimage" in entry["used_services"]
    imagehub._img_group_release_ref("lease-shared", model="zimage")
    imagehub._img_group_release_ref("lease-shared", model="h3")


def test_bind_fail_closed_when_old_model_binding_still_live(monkeypatch):
    center = _Center()
    ctx_z, center = _adopt(monkeypatch, "zimage", (0,), placement_id="plc_z",
                           center=center)
    alive, started, stopped = {}, [], []
    _fake_svc_mocks(monkeypatch, alive, started, stopped)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    alive["zimage"] = True
    with imagehub._img_placement_scope(ctx_z):
        assert imagehub._img_group_bind_ctx("zimage") is True
    # 旧模型仍在途：adopt 新模型不得停止/解绑旧服务
    with imagehub._cond:
        imagehub._state["inst_active"]["zimage"] = 1
    ctx_h, center = _adopt(monkeypatch, "h3", (0,), placement_id="plc_h",
                           center=center)
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["svc"] == "zimage" and entry["bound_model"] == "zimage"
    assert "zimage" not in stopped
    # 模拟同卡新服务 h3 已起但旧 zimage 仍存活：bind 必须 fail-closed 且不改写
    imagehub._SERVICE_GPUS["h3"] = [0]
    alive["h3"] = True
    with imagehub._img_placement_scope(ctx_h):
        ok, reason = imagehub._img_group_bind_ctx_status("h3")
    assert ok is False and reason in ("old_binding_busy", "old_binding_live")
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["svc"] == "zimage" and entry["bound_model"] == "zimage"
    # 在途归零但旧服务仍存活：仍拒绝并发同卡驻留
    with imagehub._cond:
        imagehub._state["inst_active"]["zimage"] = 0
    with imagehub._img_placement_scope(ctx_h):
        ok, reason = imagehub._img_group_bind_ctx_status("h3")
    assert ok is False and reason == "old_binding_live"
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["svc"] == "zimage"
    imagehub._img_group_release_ref("lease-shared", model="zimage")
    imagehub._img_group_release_ref("lease-shared", model="h3")


# ---------------------------------------------------------------------------
# 3) 共享租约释放：停止/核验所有曾用/当前服务，失败重试幂等
# ---------------------------------------------------------------------------

def test_release_stops_all_used_services_and_ignores_unrelated_gpu(monkeypatch):
    center = _Center()
    _configure_model(monkeypatch, "zimage", (0,), workers=1)
    _configure_model(monkeypatch, "moss", (0,), workers=1)
    _patch_center(monkeypatch, center)
    meta_z = {"placement_id": "plc_z", "model": "zimage",
              "group_id": _gid("IMG", [0]), "gpus": [0], "workers": 1,
              "mem_budget_mb": 0}
    plan_z = {"svc": "zimage", "pool": False, "gpus": [0], "slots": []}
    meta_h = {"placement_id": "plc_h", "model": "moss",
              "group_id": _gid("IMG", [0]), "gpus": [0], "workers": 1,
              "mem_budget_mb": 0}
    plan_h = {"svc": "moss", "pool": False, "gpus": [0], "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        entry = imagehub._img_group_new_entry_locked(
            meta_z, "IMG", plan_z, "lease-shared", 1, time.time() + 1800,
            users=1)
        entry["models"]["moss"] = imagehub._img_meta_profile(meta_h, plan_h)
        entry["used_profiles"]["moss"] = copy.deepcopy(entry["models"]["moss"])
        entry.update(svc="moss", bound_model="moss", resident=True,
                     never_bound=False, svc_gpus=[0])
        entry["used_services"] = {
            "zimage": {"model": "zimage", "svc": "zimage", "gpus": [0]},
            "moss": {"model": "moss", "svc": "moss", "gpus": [0]},
        }
    alive = {"zimage": True, "moss": True, "other": True}
    imagehub._SERVICE_GPUS["zimage"] = [0]
    imagehub._SERVICE_GPUS["moss"] = [0]
    imagehub._SERVICE_GPUS["other"] = [1]
    stopped = []

    def fake_stop(k):
        stopped.append(k)
        alive[k] = False
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.pop(k, None)

    monkeypatch.setattr(imagehub, "stop_service", fake_stop)
    monkeypatch.setattr(imagehub, "svc_alive",
                        lambda k, timeout=2: bool(alive.get(k, False)))
    monkeypatch.setattr(imagehub, "_svc_alive_cached",
                        lambda k: bool(alive.get(k, False)))
    imagehub._img_group_release_ref("lease-shared", model="zimage")
    assert set(stopped) == {"zimage", "moss"}
    assert "other" not in stopped and alive["other"] is True
    assert imagehub._SERVICE_GPUS.get("other") == [1]
    assert [b["lease_id"] for b in center.releases()] == ["lease-shared"]
    assert imagehub._img_group_snapshot("lease-shared") is None


def test_shared_release_failure_retry_is_idempotent(monkeypatch):
    center = _Center()
    _configure_model(monkeypatch, "zimage", (0,), workers=1)
    _configure_model(monkeypatch, "moss", (0,), workers=1)
    _patch_center(monkeypatch, center)
    meta_z = {"placement_id": "plc_z", "model": "zimage",
              "group_id": _gid("IMG", [0]), "gpus": [0], "workers": 1,
              "mem_budget_mb": 0}
    plan_z = {"svc": "zimage", "pool": False, "gpus": [0], "slots": []}
    meta_h = {"placement_id": "plc_h", "model": "moss",
              "group_id": _gid("IMG", [0]), "gpus": [0], "workers": 1,
              "mem_budget_mb": 0}
    plan_h = {"svc": "moss", "pool": False, "gpus": [0], "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        entry = imagehub._img_group_new_entry_locked(
            meta_z, "IMG", plan_z, "lease-shared", 1, time.time() + 1800,
            users=1)
        entry["models"]["moss"] = imagehub._img_meta_profile(meta_h, plan_h)
        entry["used_profiles"]["moss"] = copy.deepcopy(entry["models"]["moss"])
        entry.update(svc="moss", bound_model="moss", resident=True,
                     never_bound=False, svc_gpus=[0])
    alive = {"zimage": True, "moss": True}
    imagehub._SERVICE_GPUS["zimage"] = [0]
    imagehub._SERVICE_GPUS["moss"] = [0]
    stopped = []
    fail_h = {"v": True}

    def fake_stop(k):
        stopped.append(k)
        if k == "moss" and fail_h["v"]:
            return False       # 本次停止未确认
        alive[k] = False
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.pop(k, None)

    monkeypatch.setattr(imagehub, "stop_service", fake_stop)
    monkeypatch.setattr(imagehub, "svc_alive",
                        lambda k, timeout=2: bool(alive.get(k, False)))
    monkeypatch.setattr(imagehub, "_svc_alive_cached",
                        lambda k: bool(alive.get(k, False)))
    # 模拟释放重试线程：停止未确认时不 release
    imagehub._img_group_release_ref("lease-shared", model="zimage")
    assert center.releases() == []
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry is not None and entry["releasing"] is True
    # 恢复后重试：已停的 zimage 不重复误停且最终整组 release 一次
    fail_h["v"] = False
    assert imagehub._img_group_release_stop_step(
        "lease-shared", 1, "lease-shared") in (
            imagehub._IMG_STOP_OK, imagehub._IMG_STOP_ALREADY)
    assert imagehub._img_group_release_current("lease-shared", 1) is True
    assert [b["lease_id"] for b in center.releases()] == ["lease-shared"]
    assert imagehub._img_group_snapshot("lease-shared") is None


# ---------------------------------------------------------------------------
# 4) 同 gid 多模型心跳独立
# ---------------------------------------------------------------------------

def test_heartbeat_per_model_loaded_actual_available_active_queue(monkeypatch):
    _configure_model(monkeypatch, "zimage", (0,), workers=1)
    _configure_model(monkeypatch, "h3", (0,), workers=1)
    monkeypatch.setattr(imagehub, "_model_ready", lambda _m: True)
    monkeypatch.setattr(imagehub, "_svc_alive_cached",
                        lambda k: k == "zimage")
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: False)
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS.clear()
        imagehub._SERVICE_GPUS["zimage"] = [0]
    with imagehub._cond:
        imagehub._state["loaded"] = "zimage"
    gid = _gid("IMG", [0])
    meta_z = {"placement_id": "plc_z", "model": "zimage",
              "group_id": gid, "gpus": [0], "workers": 1,
              "mem_budget_mb": 0}
    plan_z = {"svc": "zimage", "pool": False, "gpus": [0], "slots": []}
    meta_h = {"placement_id": "plc_h", "model": "h3",
              "group_id": gid, "gpus": [0], "workers": 1,
              "mem_budget_mb": 0}
    plan_h = {"svc": "h3", "pool": False, "gpus": [0], "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        entry = imagehub._img_group_new_entry_locked(
            meta_z, "IMG", plan_z, "lease-shared", 1, time.time() + 1800,
            users=1)
        entry["models"]["h3"] = imagehub._img_meta_profile(meta_h, plan_h)
        entry["used_profiles"]["h3"] = copy.deepcopy(entry["models"]["h3"])
        entry["model_users"] = {"zimage": 1, "h3": 0}
        entry.update(svc="zimage", bound_model="zimage", resident=True,
                     never_bound=False, svc_gpus=[0])
    targets = {
        f"direct:zimage:{gid}": {"active": 1, "waiting": 0,
                                 "oldest_wait_s": 0.0},
        f"direct:h3:{gid}": {"active": 0, "waiting": 2,
                             "oldest_wait_s": 4.0},
    }
    entries = imagehub._node_obs_img_models("IMG", sched_targets=targets)
    by = {e["model"]: e for e in entries}
    z, h = by["zimage"], by["h3"]
    assert z["group_id"] == h["group_id"] == gid
    assert z["loaded"] is True and z["actual_gpus"] == [0]
    assert h["loaded"] is False and h["actual_gpus"] == []
    assert z["active"] == 1 and z["queue"] == 0
    assert h["active"] == 0 and h["queue"] == 2 and h["oldest_wait_s"] == 4.0
    assert z["available"] is True and h["available"] is True


def test_heartbeat_unused_model_does_not_inherit_stopping_and_malformed_safe(
        monkeypatch):
    _configure_model(monkeypatch, "zimage", (0,), workers=1)
    _configure_model(monkeypatch, "h3", (0,), workers=1)
    monkeypatch.setattr(imagehub, "_model_ready", lambda _m: True)
    monkeypatch.setattr(imagehub, "_svc_alive_cached", lambda _k: False)
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: False)
    gid = _gid("IMG", [0])
    meta = {"placement_id": "plc_z", "model": "zimage",
            "group_id": gid, "gpus": [0], "workers": 1,
            "mem_budget_mb": 0}
    plan = {"svc": "zimage", "pool": False, "gpus": [0], "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        entry = imagehub._img_group_new_entry_locked(
            meta, "IMG", plan, "lease-z", 1, time.time() + 1800, users=1)
        entry.update(stopping=True, releasing=True, accepting=False)
        # 畸形账本条目：不得导致整体心跳崩溃
        imagehub._IMG_GROUPS["bad"] = {
            "id": "bad", "epoch": 1, "domain": "IMG",
            "group_id": gid, "gpus": "not-a-list", "models": "bad",
            "stopping": True, "users": "x",
        }
    entries = imagehub._node_obs_img_models("IMG", sched_targets={})
    by = {e["model"]: e for e in entries}
    # stopping/releasing 是域级组状态：同 gid 的所有模型候选均不可用
    assert by["zimage"]["available"] is False
    assert by["h3"]["available"] is False
    assert by["h3"]["loaded"] is False and by["h3"]["actual_gpus"] == []


# ---------------------------------------------------------------------------
# 5) 配置收敛：保留共享租约 / 移除禁用模型保留 used_profiles / 最后释放
# ---------------------------------------------------------------------------

def test_config_convergence_shared_lease_removes_disabled_and_releases_last(
        monkeypatch):
    center = _Center()
    ctx_z, center = _adopt(monkeypatch, "zimage", (0,), placement_id="plc_z",
                           center=center)
    ctx_m, center = _adopt(monkeypatch, "moss", (0,), placement_id="plc_m",
                           center=center)
    retries = []
    monkeypatch.setattr(imagehub, "_img_group_start_release_retry",
                        lambda entry=None: retries.append(copy.deepcopy(entry)))
    # 引用未归零（在途）：禁用 zimage 不得移除在途模型，租约继续保留
    _configure_model(monkeypatch, "zimage", (0,), enabled=False)
    imagehub._img_groups_converge_config()
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["accepting"] is True
    assert entry["stopping"] is False and entry["releasing"] is False
    assert set(entry["models"]) == {"zimage", "moss"}
    # 在途归零（手工模拟其它请求已结束）后再次收敛：移除禁用 zimage，
    # 保留 moss 与 used_profiles
    with imagehub._IMG_GROUPS_LOCK:
        cur = imagehub._IMG_GROUPS["lease-shared"]
        cur["users"] = 0
        cur["model_users"] = {"zimage": 0, "moss": 0}
        imagehub._img_group_bump_locked(cur)
    imagehub._img_groups_converge_config()
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry is not None
    assert entry["accepting"] is True
    assert entry["stopping"] is False and entry["releasing"] is False
    assert set(entry["models"]) == {"moss"}
    assert entry["model"] == "moss"
    assert "zimage" in entry["used_profiles"]
    # 全部禁用：无模型支持该域组 -> 停止新放置并释放，used_profiles 保留
    _configure_model(monkeypatch, "moss", (0,), enabled=False)
    imagehub._img_groups_converge_config()
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry is not None
    assert entry["accepting"] is False
    assert entry["stopping"] is True and entry["releasing"] is True
    assert set(entry["models"]) == set()
    assert set(entry["used_profiles"]) == {"zimage", "moss"}
    assert retries and retries[-1]["id"] == "lease-shared"


def test_config_convergence_keeps_bound_disabled_model_until_safe(monkeypatch):
    center = _Center()
    ctx_z, center = _adopt(monkeypatch, "zimage", (0,), placement_id="plc_z",
                           center=center)
    ctx_h, center = _adopt(monkeypatch, "h3", (0,), placement_id="plc_h",
                           center=center)
    alive, started, stopped = {}, [], []
    _fake_svc_mocks(monkeypatch, alive, started, stopped)
    with imagehub._img_placement_scope(ctx_z):
        imagehub.acquire_model("zimage")
    imagehub.release_model()
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["svc"] == "zimage" and entry["bound_model"] == "zimage"
    _configure_model(monkeypatch, "zimage", (0,), enabled=False)
    imagehub._img_groups_converge_config()
    entry = imagehub._img_group_snapshot("lease-shared")
    # 当前绑定的禁用模型安全停止前不得移除；h3 仍启用 -> 租约保留
    assert "zimage" in entry["models"]
    assert entry["stopping"] is False and entry["releasing"] is False
    assert "zimage" in entry["used_profiles"]
    imagehub._img_group_release_ref("lease-shared", model="zimage")
    imagehub._img_group_release_ref("lease-shared", model="h3")


def test_adopt_different_model_idle_stops_and_detaches_old_binding(monkeypatch):
    center = _Center()
    ctx_z, center = _adopt(monkeypatch, "zimage", (0,), placement_id="plc_z",
                           center=center)
    alive, started, stopped = {}, [], []
    _fake_svc_mocks(monkeypatch, alive, started, stopped)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    alive["zimage"] = True
    with imagehub._img_placement_scope(ctx_z):
        assert imagehub._img_group_bind_ctx("zimage") is True
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["svc"] == "zimage" and entry["resident"] is True
    # 旧模型空闲：adopt 新模型时安全停止旧服务并解绑，不残留旧 resident
    ctx_m, center = _adopt(monkeypatch, "moss", (0,), placement_id="plc_m",
                           center=center)
    assert stopped == ["zimage"]
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["users"] == 2
    assert entry["resident"] is False and entry["svc"] is None
    assert entry["bound_model"] is None
    assert "zimage" in entry["used_services"]
    assert "zimage" in entry["used_profiles"] and "moss" in entry["models"]
    # 新模型可正常启动并绑定
    with imagehub._img_placement_scope(ctx_m):
        imagehub.acquire_model("moss")
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["resident"] is True and entry["svc"] == "moss"
    assert entry["bound_model"] == "moss"
    assert started == ["moss"]
    imagehub.release_model()
    imagehub._img_group_release_ref("lease-shared", model="zimage")
    imagehub._img_group_release_ref("lease-shared", model="moss")
    assert imagehub._img_group_snapshot("lease-shared") is None


# ---------------------------------------------------------------------------
# 审查回归：I3 跨模型释放窗口 adopt 中心调用前拒绝 / orphan 心跳组级不可用
# ---------------------------------------------------------------------------

def test_cross_model_stopping_window_adopt_rejected_before_center(monkeypatch):
    center = _Center(lease_id="lease-old")
    ctx_z, center = _adopt(monkeypatch, "zimage", (0,), placement_id="plc_z",
                           center=center)
    with imagehub._IMG_GROUPS_LOCK:
        cur = imagehub._IMG_GROUPS["lease-old"]
        cur.update(users=0, releasing=True, stopping=True,
                   release_reason="idle", accepting=False)
        imagehub._img_group_bump_locked(cur)
    _configure_model(monkeypatch, "moss", (0,), workers=1)
    before = len(center.calls)
    with pytest.raises(imagehub.PlacementNotAdmitted) as ei:
        imagehub._img_adopt_placement(
            _request(_headers(model="moss", gpus=(0,), placement_id="plc_m")),
            "IMG", "moss", backend="direct")
    assert ei.value.status_code == 503
    assert len(center.calls) == before     # 中心 adopt 调用前已拒绝


def test_orphan_and_stopping_other_model_heartbeat_unavailable(monkeypatch):
    _configure_model(monkeypatch, "zimage", (0,), workers=1)
    _configure_model(monkeypatch, "h3", (0,), workers=1)
    monkeypatch.setattr(imagehub, "_model_ready", lambda _m: True)
    monkeypatch.setattr(imagehub, "_svc_alive_cached", lambda _k: False)
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: False)
    gid = _gid("IMG", [0])
    meta = {"placement_id": "plc_o", "model": "zimage",
            "group_id": gid, "gpus": [0], "workers": 1,
            "mem_budget_mb": 0}
    plan = {"svc": "zimage", "pool": False, "gpus": [0], "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._img_group_new_entry_locked(
            meta, "IMG", plan, "lease-orph", 1, time.time() + 1800,
            users=0, resident=False, orphan_only=True)
    entries = imagehub._node_obs_img_models("IMG", sched_targets={})
    by = {e["model"]: e for e in entries}
    assert by["zimage"]["available"] is False
    assert by["h3"]["available"] is False


# ---------------------------------------------------------------------------
# 审查回归：I4 superseded 多容器负例（非 new_entry.svc 容器 running 必须拒绝）
# ---------------------------------------------------------------------------

def test_superseded_multicontainer_requires_non_new_service_containers_stopped(
        monkeypatch):
    _configure_model(monkeypatch, "h3t", (0,), workers=1)
    _configure_model(monkeypatch, "h3v", (0,), workers=1)
    gid = _gid("IMG", [0])
    with imagehub._IMG_GROUPS_LOCK:
        old = imagehub._img_group_new_entry_locked(
            {"placement_id": "plc_old", "model": "h3t",
             "group_id": gid, "gpus": [0], "workers": 1,
             "mem_budget_mb": 0},
            "IMG", {"svc": "h3t", "pool": False, "gpus": [0], "slots": []},
            "lease-old", 1, time.time() + 1800, users=0)
        old["models"]["h3v"] = imagehub._img_meta_profile(
            {"placement_id": "plc_old2", "model": "h3v",
             "group_id": gid, "gpus": [0], "workers": 1,
             "mem_budget_mb": 0},
            {"svc": "h3v", "pool": False, "gpus": [0], "slots": []})
        old["used_profiles"]["h3v"] = copy.deepcopy(old["models"]["h3v"])
        old.update(resident=True, svc="h3t", bound_model="h3t",
                   svc_gpus=[0], never_bound=False, accepting=False,
                   stopping=True, releasing=True,
                   release_reason="config_changed",
                   superseded_by="lease-new")
        new = imagehub._img_group_new_entry_locked(
            {"placement_id": "plc_new", "model": "h3t",
             "group_id": gid, "gpus": [0], "workers": 1,
             "mem_budget_mb": 0},
            "IMG", {"svc": "h3t", "pool": False, "gpus": [0], "slots": []},
            "lease-new", 1, time.time() + 1800, users=1)
        new.update(resident=True, svc="h3t", bound_model="h3t",
                   svc_gpus=[0], never_bound=False)
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: True)
    monkeypatch.setattr(imagehub, "_img_group_bound_service_live",
                        lambda _e, confirm=False: True)
    monkeypatch.setattr(imagehub, "_img_group_gpus_clear_owned",
                        lambda _g, _s: True)

    def containers_state(names):
        # h3t（new_entry.svc）容器仍由新组持有；h3v 曾用模型容器仍在运行
        return not any("h3v" in str(n) for n in names)

    monkeypatch.setattr(imagehub, "_img_containers_stopped", containers_state)
    snap = imagehub._img_group_snapshot("lease-old")
    assert imagehub._img_group_release_verified(snap) is False
    # h3v 容器停止后，仅 new_entry.svc 容器运行才允许捷径
    def containers_state_ok(names):
        return True
    monkeypatch.setattr(imagehub, "_img_containers_stopped", containers_state_ok)
    assert imagehub._img_group_release_verified(snap) is True


# ---------------------------------------------------------------------------
# 审查回归：I2 detach 后新模型失败 + 残留服务重试可停止并释放
# ---------------------------------------------------------------------------

def test_detach_new_model_failure_residual_service_stops_on_retry(monkeypatch):
    center = _Center()
    ctx_z, center = _adopt(monkeypatch, "zimage", (0,), placement_id="plc_z",
                           center=center)
    alive, started, stopped = {}, [], []
    _fake_svc_mocks(monkeypatch, alive, started, stopped)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    alive["zimage"] = True
    with imagehub._img_placement_scope(ctx_z):
        assert imagehub._img_group_bind_ctx("zimage") is True
    # adopt 新模型时安全停止并 detach 旧绑定
    ctx_m, center = _adopt(monkeypatch, "moss", (0,), placement_id="plc_m",
                           center=center)
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["svc"] is None and entry["never_bound"] is False
    assert entry["started"] is True
    # 新模型启动/绑定失败：留下残留服务且进入 pending 释放
    alive["moss"] = True
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["moss"] = [0]
    fail_stop = {"v": True}
    real_stop = imagehub.stop_service

    def flaky_stop(k):
        if k == "moss" and fail_stop["v"]:
            return False
        alive[k] = False
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.pop(k, None)
        stopped.append(k)

    monkeypatch.setattr(imagehub, "stop_service", flaky_stop)
    monkeypatch.setattr(imagehub, "svc_alive",
                        lambda k, timeout=2: bool(alive.get(k, False)))
    monkeypatch.setattr(imagehub, "_svc_alive_cached",
                        lambda k: bool(alive.get(k, False)))
    imagehub._img_group_release_ref("lease-shared", model="zimage")
    imagehub._img_group_release_ref("lease-shared", model="moss")
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry is not None and entry["releasing"] is True
    assert "/api/cluster/lease/release" not in center.paths()
    # 停止失败保留账本；重试时允许停止曾用目标（pending 且非 orphan/started）
    fail_stop["v"] = False
    st, snap = imagehub._img_group_stop_precheck(
        "lease-shared", 1, "lease-shared", only_svc="moss")
    assert st == "ok" and snap is not None
    assert imagehub._img_group_config_release_stop(
        "lease-shared", 1, "lease-shared") is True
    assert "moss" in stopped
    assert imagehub._img_group_release_current("lease-shared", 1) is True
    assert [b["lease_id"] for b in center.releases()] == ["lease-shared"]


# ---------------------------------------------------------------------------
# 审查回归：I5 ComfyUI 可见卡不相交不得 stop/阻塞；I6 配置迁移后不永久 BUSY
# ---------------------------------------------------------------------------

def test_comfy_visible_disjoint_not_stopped_or_blocking(monkeypatch):
    center = _Center()
    _configure_model(monkeypatch, "qwen", (0,), workers=1)
    _configure_model(monkeypatch, "flux2klein", (0,), workers=1)
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0])
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: True)
    _patch_center(monkeypatch, center)
    ctx = imagehub._img_adopt_placement(
        _request(_headers(model="flux2klein", gpus=(0,),
                          placement_id="plc_fk")),
        "IMG", "flux2klein", backend="comfy")
    imagehub._img_placement_tls_clear()
    with imagehub._img_placement_scope(ctx):
        assert imagehub._img_group_bind_ctx("comfy") is True
    stopped = []
    monkeypatch.setattr(imagehub, "_stop_comfy",
                        lambda: stopped.append("comfy"))
    # 配置变化后 ComfyUI 可见卡迁移到不相交 GPU1
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [1])
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    imagehub._img_group_release_ref("lease-shared", model="flux2klein")
    assert "comfy" not in stopped
    # 不因其它卡 ComfyUI 阻塞本租约释放（lease gpus=[0] 清空）
    assert [b["lease_id"] for b in center.releases()] == ["lease-shared"]
    assert imagehub._img_group_snapshot("lease-shared") is None


def test_migrated_target_on_other_gpu_does_not_block_release(monkeypatch):
    center = _Center()
    _configure_model(monkeypatch, "zimage", (0,), workers=1)
    _patch_center(monkeypatch, center)
    meta = {"placement_id": "plc_z", "model": "zimage",
            "group_id": _gid("IMG", [0]), "gpus": [0], "workers": 1,
            "mem_budget_mb": 0}
    plan = {"svc": "zimage", "pool": False, "gpus": [0], "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        entry = imagehub._img_group_new_entry_locked(
            meta, "IMG", plan, "lease-mig", 1, time.time() + 1800, users=1)
        entry.update(svc="zimage", bound_model="zimage", resident=True,
                     svc_gpus=[0], never_bound=False, started=True)
    # 服务已迁移到 GPU1 且由另一活跃租约持有
    mono = {"zimage": [1]}
    monkeypatch.setattr(imagehub, "_SERVICE_GPUS_LOCK", imagehub._SERVICE_GPUS_LOCK)
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS.clear()
        imagehub._SERVICE_GPUS["zimage"] = [1]
    monkeypatch.setattr(imagehub, "svc_alive",
                        lambda k, timeout=2: k == "zimage")
    monkeypatch.setattr(imagehub, "_svc_alive_cached",
                        lambda k: k == "zimage")
    stopped = []
    monkeypatch.setattr(imagehub, "stop_service",
                        lambda k: stopped.append(k))
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    monkeypatch.setattr(imagehub, "_img_containers_stopped", lambda _c: True)
    other_meta = dict(meta, placement_id="plc_other", model="zimage")
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._img_group_new_entry_locked(
            other_meta, "IMG", plan, "lease-other", 1, time.time() + 1800,
            users=1)
        imagehub._IMG_GROUPS["lease-other"].update(
            svc="zimage", bound_model="zimage", resident=True,
            svc_gpus=[1], never_bound=False)
    imagehub._img_group_release_ref("lease-mig", model="zimage")
    assert "zimage" not in stopped
    assert [b["lease_id"] for b in center.releases()] == ["lease-mig"]
    assert imagehub._img_group_snapshot("lease-mig") is None


# ---------------------------------------------------------------------------
# 审查回归：C1 锁序（探测/cond 不得在持有 _IMG_GROUPS_LOCK 时执行）
# ---------------------------------------------------------------------------

def test_detach_probes_outside_groups_lock(monkeypatch):
    center = _Center()
    ctx_z, center = _adopt(monkeypatch, "zimage", (0,), placement_id="plc_z",
                           center=center)
    alive, started, stopped = {}, [], []
    _fake_svc_mocks(monkeypatch, alive, started, stopped)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    alive["zimage"] = True
    with imagehub._img_placement_scope(ctx_z):
        assert imagehub._img_group_bind_ctx("zimage") is True
    seen = []

    def probe_guard(svc):
        seen.append((svc, imagehub._IMG_GROUPS_LOCK._is_owned()))
        return False

    monkeypatch.setattr(imagehub, "_img_state_svc_busy", probe_guard)
    _configure_model(monkeypatch, "moss", (0,), workers=1)
    _patch_center(monkeypatch, center)
    ctx_m = imagehub._img_adopt_placement(
        _request(_headers(model="moss", gpus=(0,), placement_id="plc_m")),
        "IMG", "moss", backend="direct")
    imagehub._img_placement_tls_clear()
    assert seen and all(not held for _s, held in seen), seen
    imagehub._img_group_release_ref("lease-shared", model="zimage")
    imagehub._img_group_release_ref("lease-shared", model="moss")


def test_lock_order_detach_busy_vs_cond_groups_no_deadlock(monkeypatch):
    """C1：detach 中的 _cond 探测不得与 _cond→_IMG_GROUPS_LOCK 形成 ABBA 死锁。"""
    center = _Center()
    ctx_z, center = _adopt(monkeypatch, "zimage", (0,), placement_id="plc_z",
                           center=center)
    alive, started, stopped = {}, [], []
    _fake_svc_mocks(monkeypatch, alive, started, stopped)
    imagehub._SERVICE_GPUS["zimage"] = [0]
    alive["zimage"] = True
    with imagehub._img_placement_scope(ctx_z):
        assert imagehub._img_group_bind_ctx("zimage") is True
    _configure_model(monkeypatch, "moss", (0,), workers=1)
    _patch_center(monkeypatch, center)
    orig_busy = imagehub._img_state_svc_busy
    in_busy = threading.Event()
    cond_held = threading.Event()

    def slow_busy(svc):
        if svc == "zimage":
            in_busy.set()
            cond_held.wait(2)
        return orig_busy(svc)

    monkeypatch.setattr(imagehub, "_img_state_svc_busy", slow_busy)
    result = {}

    def adopter():
        try:
            result["ctx"] = imagehub._img_adopt_placement(
                _request(_headers(model="moss", gpus=(0,),
                                  placement_id="plc_m")),
                "IMG", "moss", backend="direct")
            imagehub._img_placement_tls_clear()
        except Exception as exc:  # noqa: BLE001
            result["err"] = exc

    def cond_groups_order():
        # 模拟既有 _cond 内取 _IMG_GROUPS_LOCK 的锁序（如 _active_instance_keys_locked）
        with imagehub._cond:
            cond_held.set()
            if not in_busy.wait(2):
                return
            with imagehub._IMG_GROUPS_LOCK:
                pass
            imagehub._cond.notify_all()

    ta = threading.Thread(target=adopter, daemon=True)
    tb = threading.Thread(target=cond_groups_order, daemon=True)
    # B 先持 _cond 并请求 groups lock，同时 A 进入 detach busy 探测
    tb.start()
    ta.start()
    ta.join(3)
    tb.join(3)
    assert not ta.is_alive() and not tb.is_alive(), "ABBA deadlock detected"
    assert "err" not in result, result.get("err")
    imagehub._img_group_release_ref("lease-shared", model="zimage")
    imagehub._img_group_release_ref("lease-shared", model="moss")


def test_unknown_actual_gpus_on_used_service_still_fail_closed(monkeypatch):
    center = _Center()
    _configure_model(monkeypatch, "zimage", (0,), workers=1)
    _patch_center(monkeypatch, center)
    meta = {"placement_id": "plc_z", "model": "zimage",
            "group_id": _gid("IMG", [0]), "gpus": [0], "workers": 1,
            "mem_budget_mb": 0}
    plan = {"svc": "zimage", "pool": False, "gpus": [0], "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        entry = imagehub._img_group_new_entry_locked(
            meta, "IMG", plan, "lease-u", 1, time.time() + 1800, users=1)
        entry.update(svc="zimage", bound_model="zimage", resident=True,
                     svc_gpus=[0], never_bound=False, started=True)
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["zimage"] = []   # 用卡未知/畸形
    monkeypatch.setattr(imagehub, "svc_alive", lambda k, timeout=2: True)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    imagehub._img_group_release_ref("lease-u", model="zimage")
    assert "/api/cluster/lease/release" not in center.paths()
    entry = imagehub._img_group_snapshot("lease-u")
    assert entry is not None and entry["releasing"] is True
    assert imagehub._img_group_release_current("lease-u", 1) is False


# ---------------------------------------------------------------------------
# 复核修复：superseded 旧条目后台释放不误报新 active owner 组不可用
# ---------------------------------------------------------------------------

def test_heartbeat_superseded_old_release_does_not_hide_new_active_owner(
        monkeypatch):
    _configure_model(monkeypatch, "zimage", (0,), workers=1)
    _configure_model(monkeypatch, "h3", (0,), workers=1)
    monkeypatch.setattr(imagehub, "_model_ready", lambda _m: True)
    monkeypatch.setattr(imagehub, "_svc_alive_cached", lambda _k: False)
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: False)
    gid = _gid("IMG", [0])
    meta_z = {"placement_id": "plc_old", "model": "zimage",
              "group_id": gid, "gpus": [0], "workers": 1,
              "mem_budget_mb": 0}
    plan_z = {"svc": "zimage", "pool": False, "gpus": [0], "slots": []}
    meta_h = {"placement_id": "plc_new", "model": "h3",
              "group_id": gid, "gpus": [0], "workers": 1,
              "mem_budget_mb": 0}
    plan_h = {"svc": "h3", "pool": False, "gpus": [0], "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        old = imagehub._img_group_new_entry_locked(
            meta_z, "IMG", plan_z, "lease-old", 1, time.time() + 1800,
            users=0)
        old.update(stopping=True, releasing=True, accepting=False,
                   release_reason="superseded", superseded_by="lease-new")
        new = imagehub._img_group_new_entry_locked(
            meta_h, "IMG", plan_h, "lease-new", 1, time.time() + 1800,
            users=1)
        new.update(accepting=True)
    entries = imagehub._node_obs_img_models("IMG", sched_targets={})
    by = {e["model"]: e for e in entries}
    # 新 active entry 接管同组：旧 superseded 释放不使组不可用
    assert by["zimage"]["available"] is True
    assert by["h3"]["available"] is True
    # 移除新 active entry 后仅剩旧 releasing 条目 -> 组级不可用恢复
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._IMG_GROUPS.pop("lease-new", None)
    entries2 = imagehub._node_obs_img_models("IMG", sched_targets={})
    by2 = {e["model"]: e for e in entries2}
    assert by2["zimage"]["available"] is False
    assert by2["h3"]["available"] is False


# ---------------------------------------------------------------------------
# 复核修复：复用绑定/Comfy 已运行 -> bind 置 started -> stale+ pending 可停止
# ---------------------------------------------------------------------------

def test_reuse_binding_sets_started_and_stale_pending_can_stop_service(
        monkeypatch):
    center = _Center()
    ctx_z, center = _adopt(monkeypatch, "zimage", (0,), placement_id="plc_z",
                           center=center)
    alive, started, stopped = {"zimage": True}, [], []
    imagehub._SERVICE_GPUS["zimage"] = [0]
    monkeypatch.setattr(imagehub, "svc_alive",
                        lambda k, timeout=2: bool(alive.get(k, False)))
    monkeypatch.setattr(imagehub, "_svc_alive_cached",
                        lambda k: bool(alive.get(k, False)))

    def no_start(k, timeout=600):
        raise AssertionError("应复用存活实例，不得重新启动")

    monkeypatch.setattr(imagehub, "start_service", no_start)
    with imagehub._cond:
        imagehub._state["loaded"] = "zimage"
    with imagehub._img_placement_scope(ctx_z):
        imagehub.acquire_model("zimage")       # 复用分支
    imagehub.release_model()
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["resident"] is True and entry["svc"] == "zimage"
    assert entry["started"] is True and entry["never_bound"] is False
    # 服务外部死亡后 stale re-adopt：清绑定但 started/never_bound 保留
    alive["zimage"] = False
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS.pop("zimage", None)
    _adopt(monkeypatch, "zimage", (0,), placement_id="plc_z2",
           center=center)
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["users"] == 2
    assert entry["resident"] is False and entry["svc"] is None
    assert entry["started"] is True and entry["never_bound"] is False
    # 残留服务回归：首次停止未确认保留账本，重试可停止并 release
    alive["zimage"] = True
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["zimage"] = [0]
    fail = {"v": True}

    def fake_stop(k):
        if k == "zimage" and fail["v"]:
            return False
        stopped.append(k)
        alive[k] = False
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.pop(k, None)

    monkeypatch.setattr(imagehub, "stop_service", fake_stop)
    imagehub._img_group_release_ref("lease-shared", model="zimage")
    assert "/api/cluster/lease/release" not in center.paths()
    imagehub._img_group_release_ref("lease-shared", model="zimage")
    assert "/api/cluster/lease/release" not in center.paths()
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry is not None and entry["releasing"] is True
    fail["v"] = False
    assert imagehub._img_group_config_release_stop(
        "lease-shared", 1, "lease-shared") is True
    assert stopped == ["zimage"]
    assert imagehub._img_group_release_current("lease-shared", 1) is True
    assert [b["lease_id"] for b in center.releases()] == ["lease-shared"]


def test_stale_pending_stops_container_after_reuse_binding(monkeypatch):
    center = _Center()
    ctx_t, center = _adopt(monkeypatch, "h3t", (0,), placement_id="plc_t",
                           center=center)
    alive, stopped = {"h3t": True}, []
    imagehub._SERVICE_GPUS["h3t"] = [0]
    monkeypatch.setattr(imagehub, "svc_alive",
                        lambda k, timeout=2: bool(alive.get(k, False)))
    monkeypatch.setattr(imagehub, "_svc_alive_cached",
                        lambda k: bool(alive.get(k, False)))
    monkeypatch.setattr(imagehub, "_img_containers_stopped", lambda _c: True)
    monkeypatch.setattr(imagehub, "start_service",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("应复用")))
    with imagehub._cond:
        imagehub._state["loaded"] = "h3t"
    with imagehub._img_placement_scope(ctx_t):
        imagehub.acquire_model("h3t")
    imagehub.release_model()
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["started"] is True and entry["resident"] is True
    # stale re-adopt（服务死）-> pending；残留容器仍 Running
    alive["h3t"] = False
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS.pop("h3t", None)
    _adopt(monkeypatch, "h3t", (0,), placement_id="plc_t2", center=center)
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["started"] is True and entry["never_bound"] is False
    alive["h3t"] = True
    with imagehub._SERVICE_GPUS_LOCK:
        imagehub._SERVICE_GPUS["h3t"] = [0]
    container_running = {"v": True}
    monkeypatch.setattr(imagehub, "_img_containers_stopped",
                        lambda _c: not container_running["v"])

    def fake_stop(k):
        stopped.append(k)
        alive[k] = False
        container_running["v"] = False
        with imagehub._SERVICE_GPUS_LOCK:
            imagehub._SERVICE_GPUS.pop(k, None)

    monkeypatch.setattr(imagehub, "stop_service", fake_stop)
    imagehub._img_group_release_ref("lease-shared", model="h3t")
    imagehub._img_group_release_ref("lease-shared", model="h3t")
    assert stopped == ["h3t"]
    assert [b["lease_id"] for b in center.releases()] == ["lease-shared"]
    assert imagehub._img_group_snapshot("lease-shared") is None


def test_comfy_already_running_bind_sets_started_and_stale_pending_stops(
        monkeypatch):
    center = _Center()
    _configure_model(monkeypatch, "qwen", (0, 1), workers=2, cards=2)
    _patch_center(monkeypatch, center)
    vis = {"v": [0, 1]}
    running = {"v": True}
    present = {"v": True}
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus",
                        lambda: list(vis["v"]))
    monkeypatch.setattr(imagehub, "_comfy_running",
                        lambda timeout=2: running["v"])
    monkeypatch.setattr(imagehub, "_img_comfy_process_present",
                        lambda: present["v"])
    monkeypatch.setattr(imagehub, "_evict_conflicting_image_instances",
                        lambda *a, **k: [])
    monkeypatch.setattr(imagehub, "ensure_comfy", lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_comfy_prepare", lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "_apply_comfy_devices", lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "_submit_wait",
                        lambda wf, timeout=1800: (True, ["ok.png"], "", 1.0))
    imagehub._comfy_state["model"] = "qwen"
    imagehub._comfy_state["confirmed_model"] = "qwen"
    ctx = imagehub._img_adopt_placement(
        _request(_headers(model="qwen", gpus=(0, 1), workers=2,
                          placement_id="plc_c")),
        "IMG", "qwen", backend="comfy")
    imagehub._img_placement_tls_clear()
    with imagehub._img_placement_scope(ctx):
        res = imagehub._run_comfy("qwen", "t", 64, 64, 1)
    assert res.get("status") == "ok"
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["resident"] is True and entry["svc"] == "comfy"
    assert entry["started"] is True and entry["never_bound"] is False
    # ComfyUI 外部死亡后 stale re-adopt -> pending（started 保留）
    running["v"] = False
    present["v"] = False
    ctx2 = imagehub._img_adopt_placement(
        _request(_headers(model="qwen", gpus=(0, 1), workers=2,
                          placement_id="plc_c2")),
        "IMG", "qwen", backend="comfy")
    imagehub._img_placement_tls_clear()
    entry = imagehub._img_group_snapshot("lease-shared")
    assert entry["users"] == 2
    assert entry["resident"] is False and entry["svc"] is None
    assert entry["started"] is True and entry["never_bound"] is False
    # 残留 ComfyUI 运行：pending 重试应能停止并释放
    running["v"] = True
    present["v"] = True
    stopped = []

    def fake_stop_comfy():
        stopped.append("comfy")
        running["v"] = False
        present["v"] = False

    monkeypatch.setattr(imagehub, "_stop_comfy", fake_stop_comfy)
    imagehub._img_group_release_ref("lease-shared", model="qwen")
    imagehub._img_group_release_ref("lease-shared", model="qwen")
    assert stopped == ["comfy"]
    assert [b["lease_id"] for b in center.releases()] == ["lease-shared"]
    assert imagehub._img_group_snapshot("lease-shared") is None
