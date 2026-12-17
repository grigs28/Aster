"""Task9 组3：ASR 模型级心跳（可用性、实际 GPU、队列、最老等待、缺测不多机）。"""

import copy
import os
import tempfile

import pytest

TMP = tempfile.mkdtemp(prefix="imagehub-asr-heartbeat-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import app as imagehub  # noqa: E402
import placement  # noqa: E402

MODEL = "qwen3-asr-1.7b"


def _gid(gpus):
    return placement.make_group_id("ASR", MODEL, list(gpus))


def _configure(monkeypatch, gpus=(0, 1), workers_map=None, workers=2,
               cards=1, enabled=True):
    if workers_map is None:
        workers_map = {str(g): 1 for g in gpus}
    row = {"enabled": enabled, "gpus": list(gpus), "workers": workers,
           "cards": cards, "workers_map": {str(k): int(v)
                                           for k, v in workers_map.items()}}
    asr_models = dict(imagehub._settings.get("asr_models") or {})
    asr_models[MODEL] = row
    monkeypatch.setitem(imagehub._settings, "asr_models", asr_models)
    local_domains = dict(imagehub._settings.get("local_domains") or {})
    local_domains["ASR"] = True
    monkeypatch.setitem(imagehub._settings, "local_domains", local_domains)


def _groups_snapshot():
    out = []
    try:
        cfg = imagehub._cluster_local_server_cfg()
    except Exception:
        return out
    for model in imagehub.ASR_CFG_MODELS:
        try:
            groups = placement.group_candidates(cfg, "ASR", model, None)
        except Exception:
            groups = []
        for g in groups:
            if not isinstance(g, dict):
                continue
            out.append({
                "model": model, "group_id": g.get("group_id"),
                "gpus": list(g.get("gpus") or []),
                "workers": int(g.get("workers") or 0),
                "active": 0, "waiting": 0, "oldest_wait_s": 0.0,
            })
    return out


def _empty_queue():
    return {"current": None, "hot": None, "waiting": 0, "limit": 500,
            "debounce_ms": 0, "targets": {}, "loading": {},
            "loading_total": 0, "groups": _groups_snapshot()}


def _gateway_models(available=True, loaded=0, workers=None):
    if workers is None:
        workers = [
            {"port": 5750, "gpus": [0], "alive": bool(loaded)},
            {"port": 5751, "gpus": [1], "alive": bool(loaded)},
        ]
    return {"ok": True, "models": {MODEL: {
        "available": available, "configured": len(workers),
        "running": len(workers) if loaded else 0, "loaded": loaded,
        "workers": workers,
    }}}


def _gateway_detail(loaded_workers=None):
    loaded_workers = loaded_workers or []
    return {"ok": True, "models": {
        MODEL: [{"port": w["port"], "gpus": list(w["gpus"]),
                 "active": 0, "mem": 100}
                for w in loaded_workers]
    }}


def _obs(queue_snap, models_snap, detail_snap, **kwargs):
    return imagehub._node_obs_asr_models(
        queue_snap=queue_snap, gateway_models=models_snap,
        gateway_detail=detail_snap, **kwargs)


def test_asr_cold_model_heartbeat_available_groups_and_cards_workers_map(
        monkeypatch):
    # 单卡配置 + workers_map 每卡权威 worker 数：一个可服务组，2 worker
    _configure(monkeypatch, gpus=(0,), workers_map={"0": 2},
               workers=2, cards=1)
    workers = [{"port": 5750, "gpus": [0], "alive": False},
               {"port": 5751, "gpus": [0], "alive": False}]
    entries = _obs(_empty_queue(), _gateway_models(loaded=0, workers=workers),
                   _gateway_detail())
    assert len(entries) == 1
    e = entries[0]
    assert e["group_id"] == _gid([0])
    assert e["workers"] == 2
    assert e["model"] == MODEL
    assert e["available"] is True
    assert e["loaded"] is False
    assert e["actual_gpus"] == []
    assert e["active"] == 0 and e["queue"] == 0
    assert e["oldest_wait_s"] == 0.0
    assert (e["placement_adopt"], e["center_placement"]) == (1, 1)
    assert placement.parse_model_heartbeat(e) is not None
    # 多卡配置 cards=1：每卡独立组均为冷组可用（按组加载/卸载）
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 1, "1": 1},
               workers=1, cards=1)
    entries_multi = _obs(_empty_queue(), _gateway_models(loaded=0),
                         _gateway_detail())
    assert len(entries_multi) == 2
    for item in entries_multi:
        assert item["available"] is True
        assert item["loaded"] is False and item["actual_gpus"] == []
        assert item["active"] == 0 and item["queue"] == 0


def test_asr_model_heartbeat_loaded_actual_gpus_queue_and_oldest(monkeypatch):
    _configure(monkeypatch, gpus=(0,), workers_map={"0": 2},
               workers=2, cards=1)
    queue = _empty_queue()
    queue["targets"] = {f"asr:{MODEL}": {
        "active": 2, "waiting": 3, "concurrency": 3,
        "oldest_wait_s": 0.5}}
    queue["current"] = f"asr:{MODEL}"
    queue["hot"] = f"asr:{MODEL}"
    queue["groups"][0].update(waiting=3, oldest_wait_s=0.5, active=2)
    workers = [
        {"port": 5750, "gpus": [0], "alive": True},
        {"port": 5751, "gpus": [0], "alive": True},
    ]
    detail = _gateway_detail(workers)
    detail["models"][MODEL][0]["active"] = 1
    detail["models"][MODEL][1]["active"] = 1
    entries = _obs(queue, _gateway_models(loaded=2, workers=workers), detail)
    assert len(entries) == 1
    e = entries[0]
    assert e["group_id"] == _gid([0])
    assert e["loaded"] is True and e["actual_gpus"] == [0]
    assert e["active"] == 2 and e["queue"] == 3
    assert e["oldest_wait_s"] == 0.5
    assert e["available"] is True
    assert placement.parse_model_heartbeat(e) is not None

    # 部分加载（2 worker 中 1 个已加载）：loaded=false/actual=[]，active 如实
    workers_p = [
        {"port": 5750, "gpus": [0], "alive": True},
        {"port": 5751, "gpus": [0], "alive": False},
    ]
    queue["groups"][0].update(active=1)
    detail_p = _gateway_detail([workers_p[0]])
    detail_p["models"][MODEL][0]["active"] = 1
    entries = _obs(queue, _gateway_models(loaded=1, workers=workers_p),
                   detail_p)
    e = entries[0]
    assert e["loaded"] is False and e["actual_gpus"] == []
    assert e["active"] == 1 and e["queue"] == 3

    # 实际加载在配置外 GPU（2）：不得归到组 [0]
    out_workers = [
        {"port": 5750, "gpus": [0], "alive": False},
        {"port": 5751, "gpus": [0], "alive": False},
    ]
    entries = _obs(queue, _gateway_models(loaded=1, workers=out_workers),
                   _gateway_detail([{"port": 5799, "gpus": [2],
                                     "active": 0, "mem": 1}]))
    assert entries[0]["loaded"] is False
    assert entries[0]["actual_gpus"] == []
    assert entries[0]["active"] == 0


def test_asr_model_heartbeat_availability_false_and_stopping(monkeypatch):
    _configure(monkeypatch, gpus=(0,), workers_map={"0": 1}, workers=1)
    entries = _obs(_empty_queue(),
                   _gateway_models(available=False, loaded=0),
                   _gateway_detail())
    assert len(entries) == 1
    assert entries[0]["available"] is False
    assert placement.parse_model_heartbeat(entries[0]) is not None
    # 组账本中同组已停止/孤儿时 available=false（不伪造可选）
    group_id = _gid([0])
    if hasattr(imagehub, "_ASR_GROUPS"):
        meta = {"placement_id": "plc_hb", "model": MODEL,
                "group_id": group_id, "gpus": [0], "workers": 1,
                "mem_budget_mb": 0}
        with imagehub._ASR_GROUPS_LOCK:
            imagehub._ASR_GROUPS["lease-hb"] = {
                "id": "lease-hb", "epoch": 1, "model": MODEL,
                "group_id": group_id, "gpus": [0], "users": 0,
                "accepting": False, "stopping": True, "releasing": True,
                "orphan_only": False,
            }
        try:
            entries2 = _obs(_empty_queue(), _gateway_models(loaded=0),
                            _gateway_detail())
            assert entries2[0]["available"] is False
        finally:
            with imagehub._ASR_GROUPS_LOCK:
                imagehub._ASR_GROUPS.pop("lease-hb", None)


@pytest.mark.parametrize("models_snap,detail_snap", [
    (None, {"ok": True, "models": {MODEL: []}}),
    ({"ok": True, "models": {}}, {"ok": True, "models": {MODEL: []}}),
    ({"ok": False, "models": {}}, {"ok": True, "models": {MODEL: []}}),
    (["not", "dict"], {"ok": True, "models": {MODEL: []}}),
    ({"ok": True, "models": {MODEL: {"available": "yes", "loaded": 0,
                                     "workers": []}}},
     {"ok": True, "models": {MODEL: []}}),
    ({"ok": True, "models": {MODEL: {"available": True, "loaded": 0,
                                     "workers": []}}},
     {"ok": True, "models": {MODEL: []}}),
    ({"ok": True, "models": {MODEL: {"available": True, "loaded": 0,
                                     "workers": [{"port": 1,
                                                  "gpus": [0],
                                                  "alive": "x"}]}}},
     {"ok": True, "models": {MODEL: []}}),
    ({"ok": True, "models": {MODEL: {"available": True, "loaded": 0,
                                     "workers": [{"port": 1, "gpus": [0],
                                                  "alive": False}]}}},
     None),
    ({"ok": True, "models": {MODEL: {"available": True, "loaded": 0,
                                     "workers": [{"port": 1, "gpus": [0],
                                                  "alive": False}]}}},
     {"ok": False, "models": {}}),
    ({"ok": True, "models": {MODEL: {"available": True, "loaded": 0,
                                     "workers": [{"port": 1, "gpus": [0],
                                                  "alive": False}]}}},
     {"ok": True, "models": {MODEL: "bad"}}),
    ({"ok": True, "models": {MODEL: {"available": True, "loaded": 0,
                                     "workers": [{"port": 1, "gpus": [0],
                                                  "alive": False}]}}},
     {"ok": True, "models": {MODEL: [{"port": 1, "gpus": [True]}]}}),
])
def test_asr_model_heartbeat_missing_or_bad_measurement_skips(
        monkeypatch, models_snap, detail_snap):
    _configure(monkeypatch, gpus=(0,), workers_map={"0": 1}, workers=1)
    assert _obs(_empty_queue(), models_snap, detail_snap) == []


@pytest.mark.parametrize("queue_snap", [
    None,
    ["bad"],
    {"targets": "bad", "loading_total": 0},
    {"targets": {}, "loading_total": "0"},
    {"targets": {}, "loading_total": True},
    {"targets": {f"asr:{MODEL}": {
        "active": True, "waiting": 0, "oldest_wait_s": 0.0}},
     "loading_total": 0},
    {"targets": {f"asr:{MODEL}": {
        "active": 0, "waiting": 1, "oldest_wait_s": -1}},
     "loading_total": 0},
    {"targets": {f"asr:{MODEL}": {
        "active": 0, "waiting": 1}}, "loading_total": 0},
    {"targets": {f"asr:{MODEL}": {
        "active": 0, "waiting": 1, "oldest_wait_s": None}},
     "loading_total": 0},
])
def test_asr_model_heartbeat_missing_queue_or_oldest_skips(
        monkeypatch, queue_snap):
    _configure(monkeypatch, gpus=(0,), workers_map={"0": 1}, workers=1)
    assert _obs(queue_snap, _gateway_models(),
                _gateway_detail()) == []


def test_asr_model_heartbeat_empty_config_or_deadline_no_network(monkeypatch):
    monkeypatch.setitem(imagehub._settings, "asr_models", {})
    monkeypatch.setattr(
        imagehub, "_asr_gateway_models_snapshot",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("no config must not probe gateway")))
    monkeypatch.setattr(
        imagehub, "_asr_gateway_detail_snapshot",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("no config must not probe gateway")))
    assert imagehub._node_obs_asr_models(queue_snap=_empty_queue()) == []

    _configure(monkeypatch, gpus=(0,), workers_map={"0": 1}, workers=1)
    calls = []

    def fake_models(timeout=2.0):
        calls.append(("models", timeout))
        return _gateway_models()

    def fake_detail(timeout=2.0):
        calls.append(("detail", timeout))
        return _gateway_detail()

    monkeypatch.setattr(imagehub, "_asr_gateway_models_snapshot", fake_models)
    monkeypatch.setattr(imagehub, "_asr_gateway_detail_snapshot", fake_detail)
    # deadline 已过：不请求网关，不伪造心跳
    entries = imagehub._node_obs_asr_models(
        queue_snap=_empty_queue(), deadline=10.0, clock=lambda: 10.0)
    assert entries == [] and calls == []
    entries = imagehub._node_obs_asr_models(
        queue_snap=_empty_queue(), deadline=11.0, clock=lambda: 10.5)
    assert len(entries) == 1
    assert calls and calls[0][1] <= 2.0


def test_domain_observation_attaches_asr_models_and_unmeasured_empty(
        monkeypatch):
    _configure(monkeypatch, gpus=(0,), workers_map={"0": 1},
               workers=1, cards=1)
    monkeypatch.setattr(imagehub, "_node_sched_targets", lambda: {})
    monkeypatch.setattr(imagehub, "_node_obs_enabled_img_vid_domains",
                        lambda: set())
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                        lambda timeout=2.0: _empty_queue())
    monkeypatch.setattr(imagehub, "_gateway_queue_snapshot",
                        lambda timeout=2: None)
    monkeypatch.setattr(imagehub, "_gateway_health_snapshot",
                        lambda base_url, timeout: None)
    monkeypatch.setattr(imagehub, "_cluster_hb_warn", lambda msg: None)
    monkeypatch.setattr(imagehub, "_asr_gateway_models_snapshot",
                        lambda timeout=2.0: _gateway_models(loaded=0))
    monkeypatch.setattr(imagehub, "_asr_gateway_detail_snapshot",
                        lambda timeout=2.0: _gateway_detail())
    obs = {x["domain"]: x for x in imagehub._node_domain_observation()}
    assert "ASR" in obs
    models = obs["ASR"]["models"]
    assert isinstance(models, list) and len(models) == 1
    assert {m["model"] for m in models} == {MODEL}
    assert all(placement.parse_model_heartbeat(m) is not None for m in models)
    assert all(m["available"] is True and m["loaded"] is False
               for m in models)
    # 中心心跳负载原样接收 models
    hb = imagehub._cluster_hb_payload(obs["ASR"])
    assert len(hb["models"]) == 1

    # 网关模型/GPU 状态缺测：域心跳仍按队列真实上报，但 models 为空（不多机）
    monkeypatch.setattr(imagehub, "_asr_gateway_models_snapshot",
                        lambda timeout=2.0: None)
    obs2 = {x["domain"]: x for x in imagehub._node_domain_observation()}
    assert "ASR" in obs2
    assert obs2["ASR"]["models"] == []
    assert obs2["ASR"]["queue_depth"] == 0


def test_asr_heartbeat_entry_selectable_only_when_complete_fresh_and_capable(
        monkeypatch):
    _configure(monkeypatch, gpus=(0,), workers_map={"0": 1}, workers=1)
    entry = _obs(_empty_queue(), _gateway_models(), _gateway_detail())[0]
    base = {
        "server_id": "srv-asr", "domain": "ASR", "model": MODEL,
        "group_id": entry["group_id"], "gpus": [0], "capacity": 1,
        "effective_workers": 1, "remaining_capacity": 1, "hot": False,
        "active": entry["active"], "queue": entry["queue"],
        "oldest_wait_s": entry["oldest_wait_s"],
        "workers": entry["workers"], "available": entry["available"],
        "loaded": entry["loaded"], "actual_gpus": entry["actual_gpus"],
        "placement_adopt": entry["placement_adopt"],
        "center_placement": entry["center_placement"],
        "updated": 1000.0, "server_enabled": True,
        "domain_enabled": True, "model_enabled": True,
        "drain": False, "agent_online": True, "token_ok": True,
        "reserved_gpus": [], "data_allowed": True,
    }
    assert len(placement.filter_candidates([dict(base)], 1000.0)) == 1
    stale = dict(base, updated=900.0)
    assert placement.filter_candidates([stale], 1000.0) == []
    no_cap = dict(base)
    no_cap.pop("center_placement")
    assert placement.filter_candidates([no_cap], 1000.0) == []
    unavailable = dict(base, available=False)
    assert placement.filter_candidates([unavailable], 1000.0) == []
    # 心跳元素本身不完整：parse fail-closed
    bad = dict(entry)
    bad.pop("oldest_wait_s")
    assert placement.parse_model_heartbeat(bad) is None


def test_asr_group_heartbeat_per_group_active_not_model_duplicated(
        monkeypatch):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 2, "1": 2},
               workers=2, cards=1)
    workers = [
        {"port": 5750, "gpus": [0], "alive": True},
        {"port": 5751, "gpus": [0], "alive": True},
        {"port": 5752, "gpus": [1], "alive": True},
        {"port": 5753, "gpus": [1], "alive": True},
    ]
    detail = {"ok": True, "models": {MODEL: [
        {"port": 5750, "gpus": [0], "active": 1, "mem": 1},
        {"port": 5751, "gpus": [0], "active": 0, "mem": 1},
        {"port": 5752, "gpus": [1], "active": 2, "mem": 1},
        {"port": 5753, "gpus": [1], "active": 3, "mem": 1},
    ]}}
    queue = _empty_queue()
    by_gid_q = {g["group_id"]: g for g in queue["groups"]}
    by_gid_q[_gid([0])].update(waiting=2, oldest_wait_s=1.5, active=1)
    by_gid_q[_gid([1])].update(waiting=0, oldest_wait_s=0.0, active=5)
    entries = _obs(queue, _gateway_models(loaded=4, workers=workers), detail)
    by_gid = {e["group_id"]: e for e in entries}
    g0 = by_gid[_gid([0])]
    g1 = by_gid[_gid([1])]
    assert g0["active"] == 1 and g1["active"] == 5
    assert g0["queue"] == 2 and g0["oldest_wait_s"] == 1.5
    assert g1["queue"] == 0 and g1["oldest_wait_s"] == 0.0
    assert g0["loaded"] and g0["actual_gpus"] == [0]
    assert g1["loaded"] and g1["actual_gpus"] == [1]
    assert g0["available"] and g1["available"]


def test_asr_group_heartbeat_group_measurement_missing_or_invalid_skips_group(
        monkeypatch):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 1, "1": 1},
               workers=1, cards=1)
    queue = _empty_queue()
    # 缺 groups 键：整体不伪造心跳
    q_no_groups = {k: v for k, v in queue.items() if k != "groups"}
    assert _obs(q_no_groups, _gateway_models(loaded=0),
                _gateway_detail()) == []
    # 单组缺测：只跳过缺测组
    queue["groups"] = [g for g in queue["groups"]
                       if g["group_id"] != _gid([1])]
    entries = _obs(queue, _gateway_models(loaded=0), _gateway_detail())
    assert [e["group_id"] for e in entries] == [_gid([0])]
    # 组级字段非法（active bool / waiting 负 / oldest 缺失）：缺测失败关闭
    for bad in ("active_bool", "waiting_neg", "oldest_missing"):
        q = _empty_queue()
        if bad == "active_bool":
            q["groups"][0]["active"] = True
        elif bad == "waiting_neg":
            q["groups"][0]["waiting"] = -1
        else:
            q["groups"][0].pop("oldest_wait_s")
        assert _obs(q, _gateway_models(loaded=0), _gateway_detail()) == []
    # detail active 缺失/非法：缺测不伪造 0
    detail_bad = {"ok": True, "models": {MODEL: [
        {"port": 5750, "gpus": [0], "mem": 1}]}}
    models = _gateway_models(loaded=1, workers=[
        {"port": 5750, "gpus": [0], "alive": True}])
    # 另一组 worker 仍存在配置里；用单卡配置简化
    _configure(monkeypatch, gpus=(0,), workers_map={"0": 1}, workers=1,
               cards=1)
    assert _obs(_empty_queue(), models, detail_bad) == []
