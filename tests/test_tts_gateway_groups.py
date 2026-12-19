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
    getattr(tg, "_KNOWN_GROUPS", {}).clear()
    tg._GROUP_METRICS.clear()
    tg._GROUP_HOLDS.clear()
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
    getattr(tg, "_KNOWN_GROUPS", {}).clear()
    tg._GROUP_METRICS.clear()
    tg._GROUP_HOLDS.clear()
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
    gid1 = placement.make_group_id("TTS", [1])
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
    gid1 = placement.make_group_id("TTS", [1])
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
    gid0 = placement.make_group_id("TTS", [0])
    gid1 = placement.make_group_id("TTS", [1])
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
    gid0 = placement.make_group_id("TTS", [0])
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
    gid0 = placement.make_group_id("TTS", [0])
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
    gid1 = placement.make_group_id("TTS", [1])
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


# ---------------------------------------------------------------------------
# Task7 fix round1 RED：I2/I5/C1 网关组作用域
# ---------------------------------------------------------------------------

def test_scoped_unload_group_holds_are_isolated_same_model_dual_groups(
        monkeypatch):
    gid0 = placement.make_group_id("TTS", [0])
    gid1 = placement.make_group_id("TTS", [1])
    seen = []
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())

    def fake_unload_model(model, hard=False):
        seen.append((model, hard,
                     [(w["port"], w["gpus"]) for w in tg._pool(model)]))

    monkeypatch.setattr(tg, "_unload_model", fake_unload_model)
    r0 = tg.unload({
        "model": "cosyvoice3", "hard": True, "hold": True,
        "hold_token": "lease-0:1", "operation_id": "lease-0:1",
        "group_id": gid0, "gpus": [0], "workers": 1})
    assert r0["ok"] is True and r0["group_id"] == gid0
    # 全局 legacy 释放/调度 block 不得被组作用域使用
    assert tg._sched.is_blocked("cosyvoice3") is False
    assert tg._release_op["state"] == "idle"
    # group A held 不得阻断同模型 group B 的池/请求/卸载
    r1 = tg.unload({
        "model": "cosyvoice3", "hard": True, "hold": True,
        "hold_token": "lease-1:2", "operation_id": "lease-1:2",
        "group_id": gid1, "gpus": [1], "workers": 1})
    assert r1["ok"] is True and r1["group_id"] == gid1
    assert seen == [("cosyvoice3", True, [(5580, [0])]),
                    ("cosyvoice3", True, [(5581, [1])])]
    # 组 A held 期间 group B 作用域不被 block，group A 被 block
    h0 = tg.health(_req(query={
        "model": "cosyvoice3", "group_id": gid0, "gpus": "0",
        "workers": "1"}))
    h1 = tg.health(_req(query={
        "model": "cosyvoice3", "group_id": gid1, "gpus": "1",
        "workers": "1"}))
    assert h0["blocked"] == {"cosyvoice3": True}
    assert h1["blocked"] == {"cosyvoice3": True}  # gid1 也已 held
    # 先 unblock A 后 A 解除、B 仍 held
    u0 = tg.unblock({"hold_token": "lease-0:1"})
    assert u0["ok"] is True and u0["blocked"] is False
    h0b = tg.health(_req(query={
        "model": "cosyvoice3", "group_id": gid0, "gpus": "0",
        "workers": "1"}))
    h1b = tg.health(_req(query={
        "model": "cosyvoice3", "group_id": gid1, "gpus": "1",
        "workers": "1"}))
    assert h0b["blocked"] == {"cosyvoice3": False}
    assert h1b["blocked"] == {"cosyvoice3": True}
    u1 = tg.unblock({"hold_token": "lease-1:2"})
    assert u1["ok"] is True and u1["blocked"] is False
    # 重复 unblock 同 token 幂等
    assert tg.unblock({"hold_token": "lease-1:2"}) == u1


def test_scoped_qwen_unload_skips_global_bff_unload_and_scopes_headers(
        monkeypatch):
    gid1 = placement.make_group_id("TTS", [1])
    scope = {
        "group_id": gid1, "model": "qwen3-tts", "gpus": [1],
        "workers": 1, "mem_budget_mb": 0,
    }
    monkeypatch.setattr(
        tg, "_pool_base",
        lambda m: ([{"port": 5941, "gpus": [1]}]
                   if m == "qwen3-tts" else []))
    monkeypatch.setattr(tg, "_bff_tts_unload",
                        lambda strict=False: (_ for _ in ()).throw(
                            AssertionError("scoped unload must not call global BFF unload")))
    monkeypatch.setattr(tg, "NODE_TOKEN", "node-tok")
    monkeypatch.setattr(tg, "_alive_port", lambda *a, **k: True)
    posted = []

    def fake_post(url, **kw):
        posted.append((url, dict(kw.get("headers") or {}), kw.get("json")))

        class R:
            status_code = 200
            def raise_for_status(self):
                return None
            def json(self):
                return {"ok": True}
        return R()

    monkeypatch.setattr(tg.requests, "post", fake_post)
    tok = tg._GROUP_SCOPE.set(scope)
    try:
        tg._unload_model("qwen3-tts", hard=False)
    finally:
        tg._GROUP_SCOPE.reset(tok)
    # FI7：组作用域只按组卡停止 BFF 本地 worker（internal 接口），不调用全局
    # BFF unload；随后按组头回调代理 worker /unload
    bff_posts = [x for x in posted if "/api/internal/tts/unload-gpus" in x[0]]
    worker_posts = [x for x in posted if x[0].endswith(":5941/unload")]
    assert len(bff_posts) == 1 and bff_posts[0][2] == {"gpus": [1]}
    assert len(worker_posts) == 1
    h = {k.lower(): v for k, v in worker_posts[0][1].items()}
    assert h["x-aster-group-id"] == gid1
    assert h["x-aster-model"] == "qwen3-tts"
    assert h["x-aster-gpus"] == "1"
    assert h["x-aster-workers"] == "1"


def test_group_status_entries_requires_full_gpu_coverage(monkeypatch):
    gid = placement.make_group_id("TTS", [0, 1])
    cfg = {"cosyvoice3": {"enabled": True, "gpus": [0, 1],
                          "workers": 1,
                          "workers_map": {"0": 1, "1": 1},
                          "cards": 2, "concurrency": 1}}
    monkeypatch.setattr(tg, "_tts_models_cfg", lambda: cfg)
    # 两个 worker 都落在 GPU0，未覆盖组卡 GPU1：不得上报该组
    monkeypatch.setattr(tg, "_pool_base", lambda m: [
        {"port": 5580, "gpus": [0]}, {"port": 5581, "gpus": [0]}])
    monkeypatch.setattr(tg, "_alive_workers", lambda m: [])
    monkeypatch.setattr(tg, "_loaded_workers", lambda m: [])
    assert tg._group_status_entries() == []
    # 覆盖完整组卡才上报
    monkeypatch.setattr(tg, "_pool_base", lambda m: [
        {"port": 5580, "gpus": [0]}, {"port": 5581, "gpus": [1]}])
    entries = tg._group_status_entries()
    assert [e["group_id"] for e in entries] == [gid]


def test_gateway_scope_model_mismatch_rejected_for_load_design_clone(
        monkeypatch):
    gid1 = placement.make_group_id("TTS", [1])
    hdr = _headers(Group_Id=gid1, Model="cosyvoice3", Gpus="1", Workers="1")
    req = _req(headers=hdr)
    with pytest.raises(tg.HTTPException) as ei:
        tg.load({"model": "moss"}, req)
    assert ei.value.status_code == 400
    with pytest.raises(tg.HTTPException) as ei2:
        tg.design({"model": "moss", "description": "d", "text": "t"}, req)
    assert ei2.value.status_code == 400
    with pytest.raises(tg.HTTPException) as ei3:
        tg.clone(file=SimpleNamespace(), model="moss", request=req)
    assert ei3.value.status_code == 400


def test_gateway_lora_scope_model_mismatch_rejected(monkeypatch):
    gid1 = placement.make_group_id("TTS", [1])
    hdr = _headers(Group_Id=gid1, Model="cosyvoice3", Gpus="1", Workers="1")
    req = _req(headers=hdr)
    with pytest.raises(tg.HTTPException) as ei:
        tg.lora_preload({"model": "voxcpm2", "adapter_id": "a1"}, req)
    assert ei.value.status_code == 400
    with pytest.raises(tg.HTTPException) as ei2:
        tg.lora_unload({"model": "voxcpm2", "adapter_id": "a1"}, req)
    assert ei2.value.status_code == 400


def test_gateway_ensure_model_group_load_headers(monkeypatch):
    gid1 = placement.make_group_id("TTS", [1])
    scope = tg._group_scope_from_headers(_headers(
        Group_Id=gid1, Model="qwen3-tts", Gpus="1", Workers="1"))
    monkeypatch.setattr(tg, "_pool_base",
                        lambda m: ([{"port": 5941, "gpus": [1]}]
                                   if m == "qwen3-tts" else []))
    monkeypatch.setattr(tg, "_loaded_workers", lambda m: [])
    monkeypatch.setattr(tg, "_unload_asr", lambda *a, **k: True)
    monkeypatch.setattr(tg, "_start_blocked", lambda m: False)
    monkeypatch.setattr(tg, "_reconcile_draining", lambda m: None)
    monkeypatch.setattr(tg, "_alive_port", lambda *a, **k: True)
    monkeypatch.setattr(tg, "_start", lambda m, w: True)
    monkeypatch.setattr(tg, "_is_draining", lambda m, p: False)
    posted = []

    class R:
        status_code = 200
    monkeypatch.setattr(tg.requests, "post",
                        lambda url, **kw: posted.append(
                            (url, {k.lower(): v
                                   for k, v in (kw.get("headers") or {}).items()})) or R())
    tok = tg._GROUP_SCOPE.set(scope)
    try:
        assert tg._ensure_model("qwen3-tts") is True
    finally:
        tg._GROUP_SCOPE.reset(tok)
    assert posted
    url, h = posted[0]
    assert url.endswith(":5941/load")
    assert h["x-aster-group-id"] == gid1
    assert h["x-aster-model"] == "qwen3-tts"
    assert h["x-aster-gpus"] == "1"


def test_scoped_health_reports_group_hold_generation():
    gid0 = placement.make_group_id("TTS", [0])
    req = {
        "model": "cosyvoice3", "hard": True, "hold": True,
        "hold_token": "lease-h:1", "operation_id": "lease-h:1",
        "group_id": gid0, "gpus": [0], "workers": 1,
    }
    # 用真实 _unload_model? 这里只验证 health 读组 hold 状态；先构造 hold 记录
    with tg._GROUP_HOLDS_LOCK:
        tg._GROUP_HOLDS[("cosyvoice3", gid0)] = {
            "state": "held", "token": "lease-h:1",
            "operation_id": "lease-h:1",
            "scope": tg._scope_from_payload(req),
            "attempt": "x", "generation": 7,
            "result": {"ok": True, "hard": True, "hold": True,
                       "blocked": True, "skipped": [],
                       "hold_token": "lease-h:1",
                       "operation_id": "lease-h:1", "generation": 7,
                       "models": ["cosyvoice3"], "group_id": gid0,
                       "gpus": [0], "workers": 1},
        }
    h = tg.health(_req(query={
        "model": "cosyvoice3", "group_id": gid0, "gpus": "0",
        "workers": "1"}))
    assert h["hold_state"] == "held"
    assert h["hold_generation"] == 7
    assert h["blocked"] == {"cosyvoice3": True}
    # 全局 legacy 状态仍为 idle（组释放不影响）
    assert tg._release_op["state"] == "idle"


def test_fn2_gateway_old_scope_unload_and_observe_after_config_change(
        monkeypatch, tmp_path):
    gid1 = placement.make_group_id("TTS", [1])
    scope = tg._group_scope_from_headers(_headers(
        Group_Id=gid1, Model="cosyvoice3", Gpus="1", Workers="1"))
    tok = tg._GROUP_SCOPE.set(scope)
    try:
        assert [(w["port"], w["gpus"]) for w in tg._pool("cosyvoice3")] == [
            (5581, [1])]
    finally:
        tg._GROUP_SCOPE.reset(tok)
    # 模拟中心配置变更：移除 GPU1 worker 配置（旧组不再出现在当前配置）
    p = tmp_path / "settings-old.json"
    p.write_text(json.dumps({"tts_models": {
        "cosyvoice3": {"enabled": True, "gpus": [0], "workers": 1,
                       "workers_map": {"0": 1}, "cards": 1,
                       "concurrency": 1},
        "moss": {"enabled": True, "gpus": [0], "workers": 1,
                 "workers_map": {"0": 1}, "cards": 1, "concurrency": 1},
    }}), encoding="utf-8")
    monkeypatch.setattr(tg, "SETTINGS_FILE", str(p))
    tok = tg._GROUP_SCOPE.set(scope)
    try:
        assert tg._pool("cosyvoice3") == []
        known = tg._known_group_pool("cosyvoice3", scope)
        assert [(w["port"], w["gpus"]) for w in known] == [(5581, [1])]
    finally:
        tg._GROUP_SCOPE.reset(tok)
    # 旧 scope 查询/健康不再 400
    monkeypatch.setattr(tg, "_alive_port", lambda port, model=None: False)
    monkeypatch.setattr(tg, "_is_loaded", lambda port, model: False)
    q = tg.queue(_req(query={"model": "cosyvoice3", "group_id": gid1,
                             "gpus": "1", "workers": "1"}))
    assert q["targets"]["cosyvoice3"]["active"] == 0
    h = tg.health(_req(query={"model": "cosyvoice3", "group_id": gid1,
                              "gpus": "1", "workers": "1"}))
    assert h["ok"] is True
    assert h["workers"] == {"cosyvoice3": 0}
    # 旧 scope 卸载不 400：按已记录端口 5581 卸载与核验
    killed = []
    monkeypatch.setattr(tg, "_wait_idle_group", lambda model, scope, timeout=0:
                        False)
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    monkeypatch.setattr(tg, "_terminate_tracked_strict",
                        lambda model, ports=None: None)
    monkeypatch.setattr(tg, "_kill_port_strict",
                        lambda port: killed.append(port))
    monkeypatch.setattr(tg, "_loaded_workers",
                        lambda m: [])
    res = tg.unload({"model": "cosyvoice3", "hard": True, "hold": True,
                     "hold_token": "lease-old:1",
                     "operation_id": "lease-old:1",
                     "group_id": gid1, "gpus": [1], "workers": 1,
                     "mem_budget_mb": 0})
    assert res["ok"] is True and res["group_id"] == gid1
    assert 5581 in killed


def test_fi6_gateway_service_ready_only_image_busy_and_release_target_gpus(
        monkeypatch):
    gid1 = placement.make_group_id("TTS", [1])
    scope = tg._group_scope_from_headers(_headers(
        Group_Id=gid1, Model="cosyvoice3", Gpus="1", Workers="1"))
    monkeypatch.setattr(tg, "_pool_base",
                        lambda m: ([{"port": 5581, "gpus": [1]}]
                                   if m == "cosyvoice3" else []))
    monkeypatch.setattr(tg, "_loaded_workers", lambda m: [])
    monkeypatch.setattr(tg, "_start_blocked", lambda m: False)
    monkeypatch.setattr(tg, "_reconcile_draining", lambda m: None)
    monkeypatch.setattr(tg, "_free_mem_for", lambda gpus: 64000)
    monkeypatch.setattr(tg, "_gpu_total", lambda gpu: 64000)
    monkeypatch.setattr(tg, "_wait_free_for", lambda *a: True)
    monkeypatch.setattr(tg, "_ensure_model", lambda m: True)
    busy_gpus = []
    release_gpus = []
    unloaded = []
    monkeypatch.setattr(tg, "_bff_image_busy_on_gpus",
                        lambda gpus: busy_gpus.append(list(gpus)) or False)
    monkeypatch.setattr(tg, "_bff_image_busy",
                        lambda: (_ for _ in ()).throw(
                            AssertionError("scoped service_ready must not use global busy")))
    monkeypatch.setattr(tg, "_bff_release_image_backends",
                        lambda gpus=None: (release_gpus.append(
                            list(gpus) if gpus is not None else None) or True))
    monkeypatch.setattr(tg, "_unload_model",
                        lambda *a, **k: unloaded.append(a))
    monkeypatch.setattr(tg, "_model_gateway_gpus",
                        lambda m: {0} if m != "cosyvoice3" else {1})
    tok = tg._GROUP_SCOPE.set(scope)
    try:
        assert tg._service_ready("cosyvoice3") is True
    finally:
        tg._GROUP_SCOPE.reset(tok)
    assert busy_gpus and busy_gpus[0] == [1]
    assert release_gpus == [[1]]
    # 仅本模型自身残留硬卸载；其它无关 GPU0 的模型不得被卸载/等待
    assert unloaded == [("cosyvoice3",)]


def test_fi6_gateway_unload_other_only_conflict_group(monkeypatch):
    scopes = [
        {"model": "moss", "group_id": "g0", "gpus": [0], "workers": 1,
         "mem_budget_mb": 0},
        {"model": "moss", "group_id": "g1", "gpus": [1], "workers": 1,
         "mem_budget_mb": 0},
    ]
    monkeypatch.setattr(tg, "_model_group_scopes", lambda m: list(scopes))
    monkeypatch.setattr(tg, "_scope_known_or_pool",
                        lambda m, s: [{"port": 5720 + s["gpus"][0],
                                       "gpus": list(s["gpus"])}])
    unloaded = []
    def fake_unload(model, hard=False):
        unloaded.append((model, hard, list(tg._GROUP_SCOPE.get()["gpus"])))
    monkeypatch.setattr(tg, "_unload_model", fake_unload)
    monkeypatch.setattr(tg, "_pool", lambda m: [])
    tok = tg._GROUP_SCOPE.set({"model": "cosyvoice3", "group_id": "cur",
                               "gpus": [1], "workers": 1,
                               "mem_budget_mb": 0})
    try:
        assert tg._unload_model_on_gpus("moss", [1], hard=True) is True
    finally:
        tg._GROUP_SCOPE.reset(tok)
    assert unloaded == [("moss", True, [1])]


def test_fi6_gateway_unload_asr_only_target_gpu_fail_closed(monkeypatch):
    groups = [
        {"model": "m-a", "group_id": "ga", "gpus": [0], "workers": 1},
        {"model": "m-b", "group_id": "gb", "gpus": [1], "workers": 2},
    ]
    monkeypatch.setattr(tg, "_asr_gateway_get",
                        lambda path, timeout=5: {"groups": groups})
    unloads = []
    class R:
        status_code = 200
    monkeypatch.setattr(tg.requests, "post",
                        lambda url, **kw: (unloads.append(
                            (url, kw.get("json"), kw.get("headers")))
                            or R()))
    monkeypatch.setattr(tg, "_asr_gateway_get",
                        lambda path, timeout=5: (
                            {"groups": groups} if path == "/api/queue" else
                            {"models": {
                                "m-a": {"workers": [
                                    {"port": 5750, "gpus": [0], "alive": True,
                                     "loaded": True}]},
                                "m-b": {"workers": [
                                    {"port": 5754, "gpus": [1], "alive": False,
                                     "loaded": False},
                                    {"port": 5755, "gpus": [1], "alive": False,
                                     "loaded": False}]}}}))
    assert tg._unload_asr([1]) is True
    assert len(unloads) == 1
    assert unloads[0][1]["model"] == "m-b"
    assert unloads[0][1]["group_id"] == "gb"
    assert unloads[0][2]["X-Asr-Gpus"] == "1"
    # 409/失败或卸载后目标卡仍有 loaded worker -> fail-closed False
    unloads.clear()
    class R409:
        status_code = 409
    monkeypatch.setattr(tg.requests, "post", lambda *a, **k: R409())
    assert tg._unload_asr([1]) is False
    monkeypatch.setattr(tg.requests, "post", lambda *a, **k: R())
    monkeypatch.setattr(tg, "_asr_gateway_get",
                        lambda path, timeout=5: (
                            {"groups": groups} if path == "/api/queue" else
                            {"models": {"m-b": {"workers": [
                                {"port": 5754, "gpus": [1], "alive": True,
                                 "loaded": True}]}}}))
    assert tg._unload_asr([1]) is False


def test_fi6_bff_release_image_backends_sends_gpus_and_returns_bool(
        monkeypatch):
    seen = {}
    class R:
        status_code = 200
    monkeypatch.setattr(tg, "NODE_TOKEN", "node-tok")
    monkeypatch.setattr(tg.requests, "post",
                        lambda url, **kw: (seen.update(kw) or R()))
    assert tg._bff_release_image_backends([1]) is True
    assert seen.get("json") == {"gpus": [1], "domain": "TTS"}
    class R500:
        status_code = 500
    monkeypatch.setattr(tg.requests, "post", lambda *a, **k: R500())
    assert tg._bff_release_image_backends([1]) is False


# ---------------------------------------------------------------------------
# Task 2（0.40.17）：同域 gid 多模型（scope 切换/卸载/queue 状态独立）
# ---------------------------------------------------------------------------

def test_group_status_entries_same_gid_multi_model_independent(monkeypatch):
    gid0 = placement.make_group_id("TTS", [0])
    monkeypatch.setattr(
        tg, "_alive_workers",
        lambda m: [{"port": 5580, "gpus": [0]}] if m == "cosyvoice3" else [])
    monkeypatch.setattr(
        tg, "_loaded_workers",
        lambda m: [{"port": 5580, "gpus": [0]}] if m == "cosyvoice3" else [])
    entries = tg._group_status_entries()
    by = {(e["model"], e["group_id"]): e for e in entries}
    c0 = by[("cosyvoice3", gid0)]
    m0 = by[("moss", gid0)]
    assert c0["group_id"] == m0["group_id"] == gid0
    assert c0["gpus"] == [0] and m0["gpus"] == [0]
    assert c0["workers"] == 1 and m0["workers"] == 1
    assert c0["loaded"] is True and c0["actual_gpus"] == [0]
    assert c0["available"] is True
    assert m0["loaded"] is False and m0["actual_gpus"] == []
    assert m0["available"] is True
    for e in (c0, m0):
        assert placement.parse_model_heartbeat(e) is not None


def test_scoped_service_ready_same_gid_switches_old_models_and_qwen(
        monkeypatch):
    gid0 = placement.make_group_id("TTS", [0])
    scope = tg._group_scope_from_headers(_headers(
        Group_Id=gid0, Model="moss", Gpus="0", Workers="1"))
    unload_calls = []

    def fake_unload_on_gpus(model, target_gpus, hard=True):
        unload_calls.append((model, sorted(target_gpus), hard))
        return True

    monkeypatch.setattr(tg, "_unload_model_on_gpus", fake_unload_on_gpus)
    monkeypatch.setattr(tg, "_loaded_workers", lambda m: [])
    monkeypatch.setattr(tg, "_alive_workers", lambda m: tg._pool(m))
    monkeypatch.setattr(tg, "_start_blocked", lambda m: False)
    monkeypatch.setattr(tg, "_reconcile_draining", lambda m: None)
    monkeypatch.setattr(tg, "_free_mem_for", lambda gpus: 64000)
    monkeypatch.setattr(tg, "_gpu_total", lambda gpu: 64000)
    monkeypatch.setattr(tg, "_wait_free_for", lambda *a: True)
    monkeypatch.setattr(tg, "_ensure_model", lambda m: True)
    monkeypatch.setattr(tg, "_bff_image_busy_on_gpus", lambda gpus: False)
    monkeypatch.setattr(
        tg, "_bff_image_busy",
        lambda: (_ for _ in ()).throw(
            AssertionError("scoped service_ready must not use global busy")))
    monkeypatch.setattr(tg, "_bff_release_image_backends",
                        lambda gpus=None: True)
    tok = tg._GROUP_SCOPE.set(scope)
    try:
        assert tg._service_ready("moss") is True
        assert tg._resident["model"] == "moss"
    finally:
        tg._GROUP_SCOPE.reset(tok)
        tg._resident["model"] = None
    calls = {(m, tuple(g), h) for m, g, h in unload_calls}
    assert ("cosyvoice3", (0,), True) in calls
    assert ("qwen3-tts", (0,), True) in calls


def test_same_gid_multi_model_group_holds_and_queue_isolated(monkeypatch):
    gid0 = placement.make_group_id("TTS", [0])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    monkeypatch.setattr(tg, "_loaded_workers", lambda m: [])
    monkeypatch.setattr(tg, "_alive_workers", lambda m: [])
    monkeypatch.setattr(tg, "_wait_idle_group",
                        lambda model, scope, timeout=0: False)
    seen = []

    def fake_unload_model(model, hard=False):
        seen.append((model, hard,
                     [(w["port"], w["gpus"]) for w in tg._pool(model)]))

    monkeypatch.setattr(tg, "_unload_model", fake_unload_model)
    r_m = tg.unload({
        "model": "moss", "hard": True, "hold": True,
        "hold_token": "lease-m:1", "operation_id": "lease-m:1",
        "group_id": gid0, "gpus": [0], "workers": 1})
    r_c = tg.unload({
        "model": "cosyvoice3", "hard": True, "hold": True,
        "hold_token": "lease-c:1", "operation_id": "lease-c:1",
        "group_id": gid0, "gpus": [0], "workers": 1})
    assert r_m["ok"] is True and r_m["group_id"] == gid0
    assert r_c["ok"] is True and r_c["group_id"] == gid0
    assert seen == [("moss", True, [(5720, [0])]),
                    ("cosyvoice3", True, [(5580, [0])])]
    h_m = tg.health(_req(query={
        "model": "moss", "group_id": gid0, "gpus": "0", "workers": "1"}))
    h_c = tg.health(_req(query={
        "model": "cosyvoice3", "group_id": gid0, "gpus": "0",
        "workers": "1"}))
    assert h_m["blocked"] == {"moss": True}
    assert h_c["blocked"] == {"cosyvoice3": True}
    # 解除 moss 的 hold 不影响同 gid 的 cosyvoice3
    assert tg.unblock({"hold_token": "lease-m:1"})["ok"] is True
    h_m2 = tg.health(_req(query={
        "model": "moss", "group_id": gid0, "gpus": "0", "workers": "1"}))
    h_c2 = tg.health(_req(query={
        "model": "cosyvoice3", "group_id": gid0, "gpus": "0",
        "workers": "1"}))
    assert h_m2["blocked"] == {"moss": False}
    assert h_c2["blocked"] == {"cosyvoice3": True}
    assert tg.unblock({"hold_token": "lease-c:1"})["ok"] is True


def test_unload_model_on_gpus_bff_managed_qwen_falls_back_to_bff_gpus(
        monkeypatch):
    calls = []
    monkeypatch.setattr(tg, "_model_group_scopes", lambda m: [])
    monkeypatch.setattr(tg, "_pool", lambda m: [])
    monkeypatch.setattr(
        tg, "_bff_tts_unload_gpus",
        lambda gpus, strict=False: calls.append(
            (list(gpus), strict)) or True)
    assert tg._unload_model_on_gpus("qwen3-tts", [1], hard=True) is True
    assert calls == [([1], True)]
    monkeypatch.setattr(tg, "_bff_tts_unload_gpus",
                        lambda gpus, strict=False: False)
    assert tg._unload_model_on_gpus("qwen3-tts", [1], hard=True) is False


def test_queue_groups_same_gid_multi_models_and_unload_scope_conflict(
        monkeypatch):
    gid0 = placement.make_group_id("TTS", [0])
    monkeypatch.setattr(
        tg, "_alive_workers",
        lambda m: [{"port": 5580, "gpus": [0]}] if m == "cosyvoice3" else [])
    monkeypatch.setattr(
        tg, "_loaded_workers",
        lambda m: [{"port": 5580, "gpus": [0]}] if m == "cosyvoice3" else [])
    out = tg.queue()
    groups = {(g["model"], g["group_id"]): g for g in out["groups"]}
    c0 = groups[("cosyvoice3", gid0)]
    m0 = groups[("moss", gid0)]
    assert c0["group_id"] == m0["group_id"] == gid0
    assert c0["loaded"] is True and c0["actual_gpus"] == [0]
    assert m0["loaded"] is False and m0["actual_gpus"] == []
    assert m0["available"] is True
    # 同 gid 不同模型 hold token 不通用（409 隔离）
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    monkeypatch.setattr(tg, "_wait_idle_group",
                        lambda model, scope, timeout=0: False)
    monkeypatch.setattr(tg, "_unload_model", lambda *a, **k: None)
    r_m = tg.unload({
        "model": "moss", "hard": True, "hold": True,
        "hold_token": "lease-m:1", "operation_id": "lease-m:1",
        "group_id": gid0, "gpus": [0], "workers": 1})
    assert r_m["ok"] is True
    with pytest.raises(tg.HTTPException) as ei:
        tg.unload({
            "model": "cosyvoice3", "hard": True, "hold": True,
            "hold_token": "lease-m:1", "operation_id": "lease-m:1",
            "group_id": gid0, "gpus": [0], "workers": 1})
    assert ei.value.status_code == 409
    assert tg.unblock({"hold_token": "lease-m:1"})["ok"] is True


def test_hard_release_model_qwen_no_scope_ports_raises_errors(monkeypatch):
    gid0 = placement.make_group_id("TTS", [0])
    scope = {"group_id": gid0, "model": "qwen3-tts", "gpus": [0],
             "workers": 1, "mem_budget_mb": 0}
    monkeypatch.setattr(tg, "_scope_known_or_pool", lambda m, s: [])
    monkeypatch.setattr(
        tg, "_bff_tts_unload_gpus",
        lambda gpus, strict=False: (_ for _ in ()).throw(
            RuntimeError("bff unload fail")))
    tok = tg._GROUP_SCOPE.set(scope)
    try:
        with pytest.raises(RuntimeError) as ei:
            tg._unload_model("qwen3-tts", hard=True)
    finally:
        tg._GROUP_SCOPE.reset(tok)
    assert "qwen3-tts hard 卸载未完成" in str(ei.value)
    assert "bff unload fail" in str(ei.value)


def test_unload_model_on_gpus_qwen_fallback_even_with_old_scope_pool(
        monkeypatch):
    gid0 = placement.make_group_id("TTS", [0])
    bff_calls = []
    unload_calls = []
    scopes = [{"model": "qwen3-tts", "group_id": gid0, "gpus": [1],
               "workers": 1, "mem_budget_mb": 0}]
    monkeypatch.setattr(tg, "_model_group_scopes", lambda m: list(scopes))
    monkeypatch.setattr(
        tg, "_scope_known_or_pool",
        lambda m, s: [{"port": 5941, "gpus": [1]}])
    monkeypatch.setattr(
        tg, "_bff_tts_unload_gpus",
        lambda gpus, strict=False: bff_calls.append(
            (list(gpus), strict)) or True)
    monkeypatch.setattr(
        tg, "_unload_model",
        lambda m, hard=False: unload_calls.append((m, hard,
                                                   list(tg._GROUP_SCOPE.get()["gpus"]))))
    monkeypatch.setattr(tg, "_hard_release_model", lambda *a, **k: None)
    tok = tg._GROUP_SCOPE.set({"model": "cosyvoice3", "group_id": gid0,
                               "gpus": [0], "workers": 1,
                               "mem_budget_mb": 0})
    try:
        assert tg._unload_model_on_gpus("qwen3-tts", [1], hard=True) is True
    finally:
        tg._GROUP_SCOPE.reset(tok)
    assert bff_calls and bff_calls[0] == ([1], True)
    assert unload_calls == [("qwen3-tts", True, [1])]
