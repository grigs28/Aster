"""0.39.83 Task7：TTS 网关组绑定、真实 worker 显卡/模型与心跳数据源。"""

import contextlib
import json
import os
import threading
from types import SimpleNamespace
from unittest import mock

import pytest

import placement
import tts_multi.gateway as tg


class FakeProc:
    def __init__(self, pid=4000):
        self.pid = pid
        self.returncode = None
        self.env = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        self.returncode = 0 if self.returncode is None else self.returncode
        return self.returncode


@pytest.fixture(autouse=True)
def clean_gateway(monkeypatch, tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({
        "tts_models": {
            "cosyvoice3": {"enabled": True, "gpus": [0, 1],
                           "workers": 1, "workers_map": {"0": 1, "1": 1},
                           "cards": 1, "concurrency": 1},
            "moss": {"enabled": True, "gpus": [0],
                     "workers": 1, "workers_map": {"0": 1},
                     "cards": 1, "concurrency": 1},
        }
    }), encoding="utf-8")
    monkeypatch.setattr(tg, "SETTINGS_FILE", str(settings))
    monkeypatch.setattr(tg, "_settings_readable", lambda: True)
    monkeypatch.setattr(tg, "_proc_owned_tts", lambda _p: True)
    monkeypatch.setattr(tg.time, "sleep", lambda _s: None)
    tg._GROUP_SCOPE.set(None)
    tg._procs.clear()
    tg._proc_gpus.clear()
    tg._draining.clear()
    tg._GROUP_METRICS.clear()
    tg._sched.unblock("cosyvoice3")
    tg._sched.unblock("moss")
    registry = tg._release_op
    registry.clear()
    registry.update(generation=0, token="", operation_id="", state="idle",
                    models=[], result=None)
    yield
    tg._GROUP_SCOPE.set(None)
    tg._procs.clear()
    tg._proc_gpus.clear()
    tg._draining.clear()
    tg._GROUP_METRICS.clear()
    tg._sched.unblock("cosyvoice3")
    tg._sched.unblock("moss")
    registry.clear()
    registry.update(generation=0, token="", operation_id="", state="idle",
                    models=[], result=None)


def _headers(**kw):
    out = {}
    for k, v in kw.items():
        out["X-Aster-" + k.replace("_", "-")] = v
    return out


def test_group_scope_filters_pool_by_group_gpus_and_worker_count():
    gid1 = placement.make_group_id("TTS", "cosyvoice3", [1])
    base = tg._pool("cosyvoice3")
    assert [(w["port"], w["gpus"]) for w in base] == [
        (5580, [0]), (5581, [1])]
    scope = tg._group_scope_from_headers(_headers(
        Group_Id=gid1, Model="cosyvoice3", Gpus="1", Workers="1"))
    assert scope is not None
    assert scope["group_id"] == gid1
    assert scope["model"] == "cosyvoice3"
    assert scope["gpus"] == [1] and scope["workers"] == 1
    tok = tg._GROUP_SCOPE.set(scope)
    try:
        scoped = tg._pool("cosyvoice3")
        assert [(w["port"], w["gpus"]) for w in scoped] == [(5581, [1])]
        # 其他模型保持原全池（用于切换卸载/状态核验）；作用域请求入口
        # 另行校验 model 一致，不会误路由
        assert [(w["port"], w["gpus"]) for w in tg._pool("moss")] == [
            (5720, [0])]
    finally:
        tg._GROUP_SCOPE.reset(tok)
    # worker 数不匹配配置形状 -> 空池（不得放宽成全池）
    bad = dict(scope, workers=2)
    tok = tg._GROUP_SCOPE.set(bad)
    try:
        assert tg._pool("cosyvoice3") == []
    finally:
        tg._GROUP_SCOPE.reset(tok)
    # 未携带组头时保持原有全池行为
    assert len(tg._pool("cosyvoice3")) == 2


def test_group_worker_start_binds_real_cuda_visible_devices_and_model(
        monkeypatch):
    gid1 = placement.make_group_id("TTS", "cosyvoice3", [1])
    scope = tg._group_scope_from_headers(_headers(
        Group_Id=gid1, Model="cosyvoice3", Gpus="1", Workers="1"))
    proc = FakeProc(9101)
    launched = {}

    def fake_popen(cmd, **kwargs):
        launched["cmd"] = cmd
        launched["env"] = dict(kwargs.get("env") or {})
        proc.env = launched["env"]
        return proc

    monkeypatch.setattr(tg.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(tg, "_alive_port", lambda port, model=None: True)
    tok = tg._GROUP_SCOPE.set(scope)
    try:
        pool = tg._pool("cosyvoice3")
        assert len(pool) == 1
        w = pool[0]
        assert w["port"] == 5581 and w["gpus"] == [1]
        assert tg._start("cosyvoice3", w) is True
    finally:
        tg._GROUP_SCOPE.reset(tok)
    assert proc.env["CUDA_VISIBLE_DEVICES"] == "1"
    assert proc.env.get("IMAGEHUB_IDENTITY_KEY") is None
    assert launched["cmd"][-2:] == ["--port", "5581"]
    assert tg._proc_gpus[("cosyvoice3", 5581)] == (1,)
    assert ("cosyvoice3", 5580) not in tg._procs


def test_gateway_group_status_entries_report_actual_gpus_and_metrics(
        monkeypatch):
    gid0 = placement.make_group_id("TTS", "cosyvoice3", [0])
    gid1 = placement.make_group_id("TTS", "cosyvoice3", [1])
    p0, p1 = FakeProc(1), FakeProc(2)
    tg._procs[("cosyvoice3", 5580)] = p0
    tg._procs[("cosyvoice3", 5581)] = p1
    tg._proc_gpus[("cosyvoice3", 5580)] = (0,)
    tg._proc_gpus[("cosyvoice3", 5581)] = (1,)
    monkeypatch.setattr(tg, "_alive_workers",
                        lambda m: (tg._pool(m) if m == "cosyvoice3" else []))
    monkeypatch.setattr(tg, "_loaded_workers",
                        lambda m: (tg._pool(m)
                                   if m == "cosyvoice3" else []))
    tg._GROUP_METRICS[(("cosyvoice3", gid0))] = {
        "active": 1, "waiting": 2, "oldest_wait_s": 3.5}
    tg._GROUP_METRICS[(("cosyvoice3", gid1))] = {
        "active": 0, "waiting": 0, "oldest_wait_s": 0.0}
    entries = tg._group_status_entries()
    by = {(e["model"], e["group_id"]): e for e in entries}
    c0 = by[("cosyvoice3", gid0)]
    c1 = by[("cosyvoice3", gid1)]
    assert c0["gpus"] == [0] and c1["gpus"] == [1]
    assert c0["workers"] == 1 and c1["workers"] == 1
    assert c0["actual_gpus"] == [0] and c1["actual_gpus"] == [1]
    assert c0["loaded"] is True and c1["loaded"] is True
    assert c0["active"] == 1 and c0["queue"] == 2
    assert c0["oldest_wait_s"] == 3.5
    assert c1["active"] == 0 and c1["queue"] == 0
    assert (c0["placement_adopt"], c0["center_placement"]) == (1, 1)
    for e in entries:
        assert placement.parse_model_heartbeat(e) is not None


def _req(query=None, headers=None):
    q = query or {}
    h = headers or {}
    return SimpleNamespace(
        query_params=q,
        headers={k.lower(): str(v) for k, v in h.items()},
    )


def test_scoped_unload_and_health_only_touch_that_group_pool(monkeypatch):
    gid0 = placement.make_group_id("TTS", "cosyvoice3", [0])
    seen = {}

    def fake_unload_model(model, hard=False):
        seen["model"] = model
        seen["hard"] = hard
        seen["pool"] = [(w["port"], w["gpus"]) for w in tg._pool(model)]

    monkeypatch.setattr(tg, "_wait_idle", lambda models: [])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    monkeypatch.setattr(tg, "_unload_model", fake_unload_model)
    req = {
        "model": "cosyvoice3", "hard": True, "hold": True,
        "hold_token": "lease-gw:5", "operation_id": "lease-gw:5",
        "group_id": gid0, "gpus": [0], "workers": 1,
    }
    result = tg.unload(req)
    assert result["ok"] is True and result["hold"] is True
    assert result["group_id"] == gid0
    assert seen == {"model": "cosyvoice3", "hard": True,
                    "pool": [(5580, [0])]}

    # scoped health 只统计本组模型/组池
    monkeypatch.setattr(tg, "_alive_workers",
                        lambda m: [{"port": 5580, "gpus": [0]}]
                        if m == "cosyvoice3" else [])
    monkeypatch.setattr(tg, "_loaded_workers", lambda m: [])
    h = tg.health(_req(query={
        "model": "cosyvoice3", "group_id": gid0, "gpus": "0",
        "workers": "1"}))
    assert h["workers"] == {"cosyvoice3": 1}
    assert h["blocked"] == {"cosyvoice3": True}
    assert h["resident"] is None
    # 非 scoped 仍为原有全量结构
    h_all = tg.health()
    assert "workers" in h_all and "cosyvoice3" in h_all["workers"]


def test_scoped_queue_reports_group_metrics_and_groups(monkeypatch):
    gid0 = placement.make_group_id("TTS", "cosyvoice3", [0])
    monkeypatch.setattr(tg, "_sched", tg._sched)
    snapshot = tg._sched.snapshot()
    snapshot["targets"] = {"cosyvoice3": {"active": 5, "waiting": 7}}
    monkeypatch.setattr(tg._sched, "snapshot", lambda: dict(snapshot))
    monkeypatch.setattr(tg, "_alive_workers", lambda m: [])
    monkeypatch.setattr(tg, "_loaded_workers", lambda m: [])
    tg._GROUP_METRICS[(("cosyvoice3", gid0))] = {
        "active": 1, "waiting": 2, "oldest_wait_s": 4.0}
    out = tg.queue(_req(query={
        "model": "cosyvoice3", "group_id": gid0, "gpus": "0",
        "workers": "1"}))
    assert out["targets"]["cosyvoice3"]["active"] == 1
    assert out["targets"]["cosyvoice3"]["waiting"] == 2
    assert out["loading_total"] == 0
    # 心跳模型数据源：队列响应中的 groups 含实际组信息
    out_all = tg.queue()
    groups = {(g["model"], g["group_id"]): g for g in out_all["groups"]}
    assert ("cosyvoice3", gid0) in groups
    assert groups[("cosyvoice3", gid0)]["active"] == 1
    assert groups[("cosyvoice3", gid0)]["queue"] == 2


def test_speak_group_headers_scope_real_pool_and_reject_mismatch(monkeypatch):
    gid1 = placement.make_group_id("TTS", "cosyvoice3", [1])
    seen = {}

    def fake_inner(req, request=None):
        seen["scope"] = tg._GROUP_SCOPE.get()
        seen["pool"] = [(w["port"], w["gpus"]) for w in tg._pool("cosyvoice3")]
        return "ok"

    monkeypatch.setattr(tg, "_speak_inner", fake_inner)
    req = SimpleNamespace(headers=_headers(
        Group_Id=gid1, Model="cosyvoice3", Gpus="1", Workers="1"))
    out = tg.speak({"model": "cosyvoice3", "text": "hi"}, req)
    assert out == "ok"
    assert seen["scope"]["group_id"] == gid1
    assert seen["pool"] == [(5581, [1])]
    assert tg._GROUP_SCOPE.get() is None

    # model 与组不匹配必须拒绝
    with pytest.raises(tg.HTTPException) as ei:
        tg.speak({"model": "moss", "text": "hi"}, req)
    assert ei.value.status_code == 400
    # 组形状与网关配置不匹配（workers=2）必须拒绝
    bad = SimpleNamespace(headers=_headers(
        Group_Id=gid1, Model="cosyvoice3", Gpus="1", Workers="2"))
    with pytest.raises(tg.HTTPException) as ei2:
        tg.speak({"model": "cosyvoice3", "text": "hi"}, bad)
    assert ei2.value.status_code == 400
    assert tg._GROUP_SCOPE.get() is None
