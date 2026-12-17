"""Task9 审查 fix round 1：I1 server_id 持久化、I2 释放重试重入、I3 组卡限制与 Minor。"""

import asyncio
import copy
import io
import json
import os
import tempfile
import threading
import time
import urllib.error
from unittest import mock

import pytest
from starlette.datastructures import Headers, UploadFile
from starlette.requests import Request

TMP = tempfile.mkdtemp(prefix="imagehub-asr-review-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import app as imagehub  # noqa: E402
import placement  # noqa: E402

MODEL = "qwen3-asr-1.7b"


def _request(headers=None, path="/v1/audio/transcriptions", method="POST"):
    items = [(k.lower().encode(), str(v).encode())
             for k, v in (headers or {}).items()]
    scope = {
        "type": "http", "asgi": {"version": "3.0"},
        "http_version": "1.1", "method": method, "scheme": "https",
        "path": path, "raw_path": path.encode(),
        "query_string": b"", "headers": items,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 5569), "session": {},
    }
    return Request(scope, lambda: None)


def _gid(model, gpus):
    return placement.make_group_id("ASR", model, list(gpus))


def _headers(model=MODEL, gpus=(0,), workers=1, mem=0,
             placement_id="plc_rv"):
    return {
        "X-Aster-Placement-Id": placement_id,
        "X-Aster-Request-Id": "req-rv",
        "X-Aster-Attempt-Id": "att-rv",
        "X-Aster-Model": model,
        "X-Aster-Group-Id": _gid(model, gpus),
        "X-Aster-Gpus": json.dumps(list(gpus)),
        "X-Aster-Workers": str(workers),
        "X-Aster-Mem-Budget-Mb": str(mem),
    }


def _adopt_resp(model=MODEL, gpus=(0,), workers=1, lease_id="lease-rv",
                epoch=1, server_id="srv-a", group_id=None):
    return {
        "ok": True, "lease_id": lease_id, "epoch": epoch,
        "server_id": server_id, "domain": "ASR", "model": model,
        "group_id": group_id or _gid(model, gpus),
        "gpus": sorted(gpus), "workers": workers,
        "mem_budget_mb": 0, "expires_at": time.time() + 1800,
    }


def _configure(monkeypatch, gpus=(0,), workers_map=None, workers=1,
               cards=1, enabled=True):
    if workers_map is None:
        workers_map = {str(g): workers for g in gpus}
    asr_models = dict(imagehub._settings.get("asr_models") or {})
    asr_models[MODEL] = {
        "enabled": enabled, "gpus": list(gpus), "workers": workers,
        "cards": cards, "workers_map": {str(k): int(v)
                                        for k, v in workers_map.items()},
    }
    monkeypatch.setitem(imagehub._settings, "asr_models", asr_models)
    local_domains = dict(imagehub._settings.get("local_domains") or {})
    local_domains["ASR"] = True
    monkeypatch.setitem(imagehub._settings, "local_domains", local_domains)


def _shutdown_threads():
    if not hasattr(imagehub, "_ASR_GROUP_THREADS"):
        return
    events = []
    threads = []
    with imagehub._ASR_GROUPS_LOCK:
        events.extend(list(imagehub._ASR_GROUP_STOP.values()))
        for item in imagehub._ASR_GROUP_THREADS.values():
            if isinstance(item, dict):
                if item.get("release_stop") is not None:
                    events.append(item["release_stop"])
                for k in ("renew", "release"):
                    if item.get(k) is not None:
                        threads.append(item[k])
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


@pytest.fixture(autouse=True)
def review_env(monkeypatch):
    old_role = imagehub.APP_ROLE
    old_node_token = imagehub.NODE_TOKEN
    old_settings = copy.deepcopy(imagehub._settings)
    old_cfg = copy.deepcopy(imagehub._CLUSTER_CFG)
    old_settings_file = imagehub.SETTINGS_FILE
    old_cache = imagehub.CLUSTER_CONFIG_CACHE
    old_groups = copy.deepcopy(imagehub._ASR_GROUPS)
    old_active = imagehub._asr_active
    old_shapes = copy.deepcopy(getattr(imagehub, "_cluster_lease_shapes", {}))
    _shutdown_threads()
    td = tempfile.mkdtemp(prefix="imagehub-asr-review-case-")
    imagehub.APP_ROLE = "node"
    imagehub.NODE_TOKEN = ""
    imagehub.SETTINGS_FILE = os.path.join(td, "settings.json")
    imagehub.CLUSTER_CONFIG_CACHE = os.path.join(td, "cluster-config.json")
    imagehub._CLUSTER_CFG.clear()
    imagehub._CLUSTER_CFG.update({
        "epoch": "", "revision": 0, "applied_at": 0.0, "server_id": "",
        "last_try": 0.0, "last_error": "", "pending_restart": [],
        "pending_revisions": {}, "pending_applied_at": {},
        "pending_ready_instances": {}, "retry_pending": False,
        "snapshot": None, "loaded": True})
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS.clear()
        imagehub._ASR_GROUP_THREADS.clear()
        imagehub._ASR_GROUP_STOP.clear()
    imagehub._asr_active = 0
    monkeypatch.setattr(imagehub, "_asr_group_start_renewer",
                        lambda entry=None: None)
    monkeypatch.setattr(imagehub, "_asr_group_start_release_retry",
                        lambda entry=None: None)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    yield td
    _shutdown_threads()
    imagehub.APP_ROLE = old_role
    imagehub.NODE_TOKEN = old_node_token
    imagehub.SETTINGS_FILE = old_settings_file
    imagehub.CLUSTER_CONFIG_CACHE = old_cache
    imagehub._settings.clear()
    imagehub._settings.update(old_settings)
    imagehub._CLUSTER_CFG.clear()
    imagehub._CLUSTER_CFG.update(old_cfg)
    imagehub._asr_active = old_active
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS.clear()
        imagehub._ASR_GROUPS.update(old_groups)
    if hasattr(imagehub, "_cluster_lease_shapes"):
        imagehub._cluster_lease_shapes.clear()
        imagehub._cluster_lease_shapes.update(old_shapes)


def _patch_center(monkeypatch, adopt=None, calls=None):
    def center(path, payload, timeout=30):
        if calls is not None:
            calls.append((path, copy.deepcopy(payload)))
        if path.endswith("/acquire"):
            raise AssertionError("must not acquire(default)")
        if path.endswith("/adopt"):
            if isinstance(adopt, Exception):
                raise adopt
            if adopt is not None:
                return copy.deepcopy(adopt)
            return {
                "ok": True, "lease_id": "lease-rv", "epoch": 1,
                "server_id": "srv-a", "domain": payload["domain"],
                "model": payload["model"], "group_id": payload["group_id"],
                "gpus": list(payload["gpus"]), "workers": payload["workers"],
                "mem_budget_mb": payload["mem_budget_mb"],
                "expires_at": time.time() + 1800,
            }
        if path.endswith("/release") or path.endswith("/renew"):
            return {"ok": True}
        if path.endswith("/objects/register"):
            raise AssertionError("sync ASR must not register objects")
        raise AssertionError(path)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    return center


def _fake_event(returns):
    class _Ev:
        def __init__(self):
            self.returns = list(returns)

        def wait(self, _t):
            return self.returns.pop(0) if self.returns else True

        def is_set(self):
            return False

        def set(self):
            self.returns = [True]
    return _Ev()


def _idle_queue(groups=None):
    return {"current": None, "hot": None, "waiting": 0, "limit": 500,
            "debounce_ms": 0,
            "targets": {f"asr:{MODEL}": {
                "active": 0, "waiting": 0, "oldest_wait_s": 0.0}},
            "loading": {}, "loading_total": 0,
            "groups": list(groups or [])}


def _group_queue_entry(model=MODEL, gpus=(0,), workers=1):
    return {"model": model,
            "group_id": placement.make_group_id("ASR", model, list(gpus)),
            "gpus": list(gpus), "workers": workers,
            "active": 0, "waiting": 0, "oldest_wait_s": 0.0}


def _idle_models(model=MODEL):
    return {"ok": True, "models": {model: {
        "available": True, "configured": 1, "running": 0, "loaded": 0,
        "workers": [{"port": 5750, "gpus": [0], "alive": False}]}}}


def _idle_detail(model=MODEL):
    return {"ok": True, "models": {model: []}}


# ---------------------------------------------------------------------------
# I1: _cluster_cfg_apply unchanged 学习/落盘 server_id；adopt 学习持久化；
#     节点 history scope 不省略 server 谓词
# ---------------------------------------------------------------------------

def test_cluster_cfg_apply_unchanged_learns_and_persists_server_id(review_env):
    imagehub._CLUSTER_CFG["epoch"] = "e1"
    imagehub._CLUSTER_CFG["revision"] = 5
    imagehub._CLUSTER_CFG["server_id"] = ""
    data = {"ok": True, "schema_version": 1, "server_id": "srv-a",
            "epoch": "e1", "revision": 5, "domains": {}}
    assert imagehub._cluster_cfg_apply(data) == "unchanged"
    assert imagehub._CLUSTER_CFG["server_id"] == "srv-a"
    with open(imagehub.CLUSTER_CONFIG_CACHE, encoding="utf-8") as f:
        cached = json.load(f)
    assert cached["server_id"] == "srv-a"
    # 模拟重启：从缓存重新加载仍保留身份
    imagehub._CLUSTER_CFG["server_id"] = ""
    imagehub._CLUSTER_CFG["epoch"] = ""
    imagehub._CLUSTER_CFG["revision"] = 0
    imagehub._cluster_cfg_cache_load()
    assert imagehub._CLUSTER_CFG["server_id"] == "srv-a"


def test_cluster_cfg_apply_invalid_or_missing_server_id_keeps_old_identity(
        review_env):
    imagehub._CLUSTER_CFG["epoch"] = "e1"
    imagehub._CLUSTER_CFG["revision"] = 5
    imagehub._CLUSTER_CFG["server_id"] = "srv-old"
    for bad in ({}, {"server_id": "bad/id"}, {"server_id": ""},
                {"server_id": 123}):
        data = {"ok": True, "epoch": "e1", "revision": 5, "domains": [],
                **bad}
        data["domains"] = {}
        assert imagehub._cluster_cfg_apply(data) == "unchanged"
        assert imagehub._CLUSTER_CFG["server_id"] == "srv-old"


def test_adopt_learned_server_id_persists_across_cache_reload(monkeypatch,
                                                              review_env):
    _configure(monkeypatch, gpus=(0,), workers_map={"0": 1}, workers=1)
    _patch_center(monkeypatch, _adopt_resp(server_id="srv-learn"))
    ctx = imagehub._asr_adopt_placement(
        _request(_headers(placement_id="plc_learn")), MODEL)
    assert ctx["server_id"] == "srv-learn"
    assert imagehub._CLUSTER_CFG["server_id"] == "srv-learn"
    with open(imagehub.CLUSTER_CONFIG_CACHE, encoding="utf-8") as f:
        cached = json.load(f)
    assert cached["server_id"] == "srv-learn"
    imagehub._CLUSTER_CFG["server_id"] = ""
    imagehub._CLUSTER_CFG["epoch"] = ""
    imagehub._CLUSTER_CFG["revision"] = 0
    imagehub._cluster_cfg_cache_load()
    assert imagehub._CLUSTER_CFG["server_id"] == "srv-learn"
    imagehub._asr_group_release_ref("lease-rv")


def test_history_scope_node_role_never_omits_server_predicate(review_env):
    imagehub.APP_ROLE = "node"
    imagehub._CLUSTER_CFG["server_id"] = "srv-a"
    sql, params = imagehub._asr_history_scope_where(
        "key:x", False, None, ["id IN (?)"], ["rid"])
    assert "server_id=?" in sql and "server_id IS NULL" in sql
    assert "srv-a" in params
    imagehub._CLUSTER_CFG["server_id"] = ""
    sql2, params2 = imagehub._asr_history_scope_where(
        "key:x", False, None, ["id IN (?)"], ["rid"])
    assert "server_id IS NULL" in sql2 and "server_id=?" not in sql2
    assert "srv-a" not in params2
    # 管理员同样不得省略（节点角色）
    sql3, params3 = imagehub._asr_history_scope_where(
        "key:x", True, None, ["id IN (?)"], ["rid"])
    assert "server_id IS NULL" in sql3 and "srv-a" not in params3
    # 非节点（中心聚合）列表可无 server 谓词
    imagehub.APP_ROLE = "center"
    sql4, _ = imagehub._asr_history_scope_where(
        "key:x", False, None, [], [])
    assert "server_id" not in sql4


# ---------------------------------------------------------------------------
# I2: 释放重试不永久停止/重入；让路 loaded=0 触发；空闲主动卸载；日志限频
# ---------------------------------------------------------------------------

def _install_releasing(monkeypatch, model=MODEL, gpus=(0,), workers=1,
                       lid="lease-rel", ep=1):
    meta = {"placement_id": "plc_rel", "model": model,
            "group_id": _gid(model, gpus), "gpus": list(gpus),
            "workers": workers, "mem_budget_mb": 0}
    with imagehub._ASR_GROUPS_LOCK:
        entry = imagehub._asr_group_new_entry_locked(
            meta, lid, ep, time.time() + 1800, users=0,
            accepting=False, stopping=True, releasing=True)
    return entry


def test_asr_release_retry_not_permanently_capped(monkeypatch):
    _install_releasing(monkeypatch)
    calls = []

    def fake_release(lid, ep):
        calls.append((lid, ep))
        return len(calls) >= 730

    monkeypatch.setattr(imagehub, "_asr_group_release_current",
                        fake_release)
    monkeypatch.setattr(imagehub, "_asr_group_release_retry_delay_s",
                        lambda _n: 0.0005, raising=False)

    class _FastStop:
        def __init__(self):
            self.waits = []

        def is_set(self):
            return False

        def wait(self, t):
            self.waits.append(t)
            return False

    stop = _FastStop()
    imagehub._ASR_GROUPS["lease-rel"]["releasing"] = True
    imagehub._asr_group_release_retry("lease-rel", 1, "lease-rel", stop)
    # 旧实现固定 720 次后停止；新实现持续重试直到成功
    assert len(calls) >= 730


def test_asr_release_failure_warning_throttled(monkeypatch):
    _install_releasing(monkeypatch)
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                        lambda timeout=2.0: None)
    monkeypatch.setattr(imagehub, "_asr_gateway_unload_group",
                        lambda entry, timeout=120: False)
    monkeypatch.setattr(imagehub, "_asr_group_try_unload_idle",
                        lambda _entry: False)
    monkeypatch.setattr(imagehub, "_asr_group_release_verified",
                        lambda _entry: False)
    warns = []
    monkeypatch.setattr(
        imagehub.logger, "warning",
        lambda msg, *a, **k: warns.append(str(msg)))
    for _ in range(5):
        assert imagehub._asr_group_release_current("lease-rel", 1) is False
    assert len(warns) == 1


def test_asr_heartbeat_rearms_releasing_groups(monkeypatch):
    _install_releasing(monkeypatch)
    calls = []
    monkeypatch.setattr(imagehub, "_asr_group_start_release_retry",
                        lambda entry=None: calls.append(
                            entry.get("id") if isinstance(entry, dict)
                            else None))
    monkeypatch.setattr(imagehub, "_node_domain_observation",
                        lambda deadline=None, clock=None: [])
    imagehub._cluster_heartbeat_once()
    assert "lease-rel" in calls


def test_asr_image_release_loaded_zero_still_marks_unloaded(monkeypatch):
    _install_releasing(monkeypatch)
    marks = []
    monkeypatch.setattr(imagehub, "_asr_groups_mark_unloaded",
                        lambda: marks.append("mark") or 1)
    monkeypatch.setattr(imagehub, "_wait_asr_idle", lambda _t: True)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda _t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            return json.dumps({"ok": True, "models": {
                MODEL: {"running": 0, "loaded": 0}}}).encode()
    class _Op:
        def open(self, rq, timeout=None):
            return _Resp()

    monkeypatch.setattr(imagehub.urllib.request, "urlopen",
                        lambda *a, **k: _Resp())
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", _Op())
    imagehub._asr_release_for_image(timeout=5)
    assert marks == ["mark"]


def test_asr_release_once_actively_unloads_idle_gateway(monkeypatch):
    _install_releasing(monkeypatch)
    state = {"verified": False}
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                        lambda timeout=2.0: _idle_queue())
    monkeypatch.setattr(imagehub, "_asr_group_release_verified",
                        lambda _entry: state["verified"])
    unloads = []

    def fake_unload_group(entry, timeout=120):
        unloads.append((entry.get("id"), int(entry.get("epoch") or 0),
                        list(entry.get("gpus") or [])))
        state["verified"] = True
        return True

    monkeypatch.setattr(imagehub, "_asr_gateway_unload_group",
                        fake_unload_group)
    calls = []
    _patch_center(monkeypatch, calls=calls)
    assert imagehub._asr_group_release_current("lease-rel", 1) is True
    assert unloads == [("lease-rel", 1, [0])]
    assert any(p.endswith("/release") for p, _ in calls)
    assert imagehub._asr_group_snapshot("lease-rel") is None


# ---------------------------------------------------------------------------
# I3: 网关按模型整池加载，组卡必须等于模型实际配置全部用卡
# ---------------------------------------------------------------------------

def test_asr_multi_gpu_config_accepts_single_card_groups_and_rejects_mismatch(
        monkeypatch):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 1, "1": 1},
               workers=1, cards=1)
    calls = []
    _patch_center(monkeypatch, calls=calls,
                  adopt=_adopt_resp(lease_id="lease-m0", gpus=(0,)))
    # 单卡组（与 placement.group_candidates 一致）接受
    ctx0 = imagehub._asr_adopt_placement(
        _request(_headers(gpus=(0,), workers=1, placement_id="plc_i3_g0")),
        MODEL)
    assert ctx0["gpus"] == [0] and ctx0["workers"] == 1
    imagehub._asr_group_release_ref(ctx0["lease_id"])
    # 多卡组（与配置组候选不一致）仍 not_admitted 400 且不调用中心
    before = len(calls)
    with pytest.raises(imagehub._TTSNotAdmitted) as ei:
        imagehub._asr_adopt_placement(
            _request(_headers(gpus=(0, 1), workers=2,
                              placement_id="plc_i3_bad")),
            MODEL)
    assert ei.value.status_code == 400
    assert len(calls) == before
    # 单卡配置（含 workers_map 多 worker）正常接受
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS.clear()
    _configure(monkeypatch, gpus=(0,), workers_map={"0": 2}, workers=2,
               cards=1)
    _patch_center(monkeypatch, calls=calls)
    ctx = imagehub._asr_adopt_placement(
        _request(_headers(gpus=(0,), workers=2, placement_id="plc_i3_ok")),
        MODEL)
    assert ctx["gpus"] == [0] and ctx["workers"] == 2
    imagehub._asr_group_release_ref(ctx["lease_id"])


def test_asr_multi_gpu_config_with_only_one_positive_workers_gpu_allowed(
        monkeypatch):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 1}, workers=1,
               cards=1)
    _patch_center(monkeypatch)
    ctx = imagehub._asr_adopt_placement(
        _request(_headers(gpus=(0,), workers=1, placement_id="plc_pool1")),
        MODEL)
    assert ctx["gpus"] == [0] and ctx["workers"] == 1
    imagehub._asr_group_release_ref(ctx["lease_id"])


def test_asr_heartbeat_multi_gpu_groups_per_card_loaded_and_active(
        monkeypatch):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 1, "1": 1},
               workers=1, cards=1)
    workers = [
        {"port": 5750, "gpus": [0], "alive": True},
        {"port": 5751, "gpus": [1], "alive": True},
    ]
    models = {"ok": True, "models": {MODEL: {
        "available": True, "configured": 2, "running": 2, "loaded": 2,
        "workers": workers}}}
    detail = {"ok": True, "models": {MODEL: [
        {"port": 5750, "gpus": [0], "active": 1, "mem": 1},
        {"port": 5751, "gpus": [1], "active": 0, "mem": 1}]}}
    queue = _idle_queue([
        _group_queue_entry(MODEL, (0,), 1),
        _group_queue_entry(MODEL, (1,), 1),
    ])
    entries = imagehub._node_obs_asr_models(
        queue_snap=queue, gateway_models=models, gateway_detail=detail)
    assert len(entries) == 2
    by_gid = {e["group_id"]: e for e in entries}
    g0 = by_gid[placement.make_group_id("ASR", MODEL, [0])]
    g1 = by_gid[placement.make_group_id("ASR", MODEL, [1])]
    assert g0["available"] and g0["loaded"] and g0["actual_gpus"] == [0]
    assert g1["available"] and g1["loaded"] and g1["actual_gpus"] == [1]
    assert g0["active"] == 1 and g1["active"] == 0
    # 单卡配置两 worker 全加载：与真实加载用卡完全匹配才 loaded=true
    _configure(monkeypatch, gpus=(0,), workers_map={"0": 2}, workers=2,
               cards=1)
    workers1 = [
        {"port": 5750, "gpus": [0], "alive": True},
        {"port": 5751, "gpus": [0], "alive": True},
    ]
    models1 = {"ok": True, "models": {MODEL: {
        "available": True, "configured": 2, "running": 2, "loaded": 2,
        "workers": workers1}}}
    detail1 = {"ok": True, "models": {MODEL: [
        {"port": 5750, "gpus": [0], "active": 0, "mem": 1},
        {"port": 5751, "gpus": [0], "active": 0, "mem": 1}]}}
    entries1 = imagehub._node_obs_asr_models(
        queue_snap=_idle_queue([_group_queue_entry(MODEL, (0,), 2)]),
        gateway_models=models1, gateway_detail=detail1)
    assert len(entries1) == 1
    assert entries1[0]["available"] is True
    assert entries1[0]["loaded"] is True
    assert entries1[0]["actual_gpus"] == [0]
    # loaded 计数与 detail 实际加载 worker 数不一致：缺测不多机
    models_bad = copy.deepcopy(models1)
    models_bad["models"][MODEL]["loaded"] = 1
    assert imagehub._node_obs_asr_models(
        queue_snap=_idle_queue([_group_queue_entry(MODEL, (0,), 2)]),
        gateway_models=models_bad, gateway_detail=detail1) == []


# ---------------------------------------------------------------------------
# Minor 修复
# ---------------------------------------------------------------------------

def test_asr_orphan_release_requires_normal_verification(monkeypatch):
    meta = {"placement_id": "plc_orph", "model": MODEL,
            "group_id": _gid(MODEL, [0]), "gpus": [0], "workers": 1,
            "mem_budget_mb": 0}
    with imagehub._ASR_GROUPS_LOCK:
        entry = imagehub._asr_group_new_entry_locked(
            meta, "lease-orph", 1, time.time() + 1800, users=0,
            accepting=False, stopping=True, releasing=True,
            orphan_only=True)
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                        lambda timeout=2.0: None)
    assert imagehub._asr_group_release_verified(entry) is False
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                        lambda timeout=2.0: _idle_queue())
    monkeypatch.setattr(imagehub, "_asr_gateway_models_snapshot",
                        lambda timeout=2.0: _idle_models())
    monkeypatch.setattr(imagehub, "_asr_gateway_detail_snapshot",
                        lambda timeout=2.0: _idle_detail())
    assert imagehub._asr_group_release_verified(entry) is True


def test_asr_readopt_updates_entry_server_id(monkeypatch):
    _configure(monkeypatch, gpus=(0,), workers_map={"0": 1}, workers=1)
    center = _patch_center(monkeypatch, _adopt_resp(server_id="srv-one"))
    ctx1 = imagehub._asr_adopt_placement(
        _request(_headers(placement_id="plc_sid1")), MODEL)
    imagehub._asr_group_release_ref(ctx1["lease_id"])
    _patch_center(monkeypatch, _adopt_resp(server_id="srv-two"))
    ctx2 = imagehub._asr_adopt_placement(
        _request(_headers(placement_id="plc_sid2")), MODEL)
    entry = imagehub._asr_group_snapshot("lease-rv")
    assert entry["server_id"] == "srv-two"
    assert ctx2["server_id"] == "srv-two"
    imagehub._asr_group_release_ref("lease-rv")


def test_asr_renewer_start_failure_releases_users_ref(monkeypatch):
    _configure(monkeypatch, gpus=(0,), workers_map={"0": 1}, workers=1)
    _patch_center(monkeypatch, _adopt_resp())
    monkeypatch.setattr(
        imagehub, "_asr_group_start_renewer",
        lambda entry=None: (_ for _ in ()).throw(
            RuntimeError("thread start failed")))
    retries = []
    monkeypatch.setattr(imagehub, "_asr_group_start_release_retry",
                        lambda entry=None: retries.append(
                            entry.get("id") if isinstance(entry, dict)
                            else None))
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._asr_adopt_placement(
            _request(_headers(placement_id="plc_renew_fail")), MODEL)
    assert not isinstance(ei.value, imagehub._TTSNotAdmitted)
    entry = imagehub._asr_group_snapshot("lease-rv")
    assert entry is not None
    assert entry["users"] == 0
    assert entry["releasing"] is True and entry["stopping"] is True
    assert "lease-rv" in retries


def test_asr_endpoint_adopt_cancellation_releases_ref(monkeypatch):
    _configure(monkeypatch, gpus=(0,), workers_map={"0": 1}, workers=1)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    released = []
    monkeypatch.setattr(imagehub, "_asr_group_release_ref",
                        lambda lid: released.append(lid))
    started = threading.Event()
    gate = threading.Event()
    ctx = {"lease_id": "lease-cancel"}

    async def fake_threadpool(fn, *args, **kwargs):
        if fn is imagehub._asr_adopt_placement:
            started.set()
            while not gate.is_set():
                await asyncio.sleep(0.01)
            return ctx
        return (b'{"text":"x"}', "application/json")

    monkeypatch.setattr(imagehub, "run_in_threadpool", fake_threadpool)
    upload = UploadFile(file=io.BytesIO(b"RIFF"), filename="a.wav",
                        headers=Headers({"content-type": "audio/wav"}))

    async def run():
        task = asyncio.ensure_future(imagehub.v1_audio_transcriptions(
            _request(_headers(placement_id="plc_cancel")), upload,
            MODEL, "auto", "", "json", ""))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        gate.set()
        await asyncio.sleep(0.05)

    asyncio.run(run())
    assert released == ["lease-cancel"]


def test_placement_lease_cleanup_keeps_memory_shape_until_db_success(
        monkeypatch):
    imagehub._cluster_leases.pop("lid-order", None)
    imagehub._cluster_lease_shapes["lid-order"] = {"gpus": [0]}
    attempts = []

    class _Conn:
        def execute(self, sql, params=None):
            attempts.append(sql)

        def commit(self):
            pass

        def close(self):
            pass

        def rollback(self):
            pass

    def fail_db(readonly=False):
        raise RuntimeError("db down")
    monkeypatch.setattr(imagehub, "db", fail_db)
    imagehub._placement_lease_cleanup("lid-order", now=100.0)
    assert "lid-order" in imagehub._cluster_lease_shapes
    monkeypatch.setattr(imagehub, "db", lambda readonly=False: _Conn())
    imagehub._placement_lease_cleanup("lid-order", now=200.0)
    assert "lid-order" not in imagehub._cluster_lease_shapes
