"""0.40.30：GPU 热退租中心端准备调用与节点内部 prepare 接口。"""
import asyncio
import json
from types import SimpleNamespace

import pytest

import app as imagehub
import placement


class _Resp:
    def __init__(self, body=None, status=200):
        self.status = status
        self._body = json.dumps(body if body is not None else {"ok": True}).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n=-1):
        return self._body if n is None or n < 0 else self._body[:n]


def test_center_prepare_calls_node_only_when_domain_may_change(monkeypatch):
    monkeypatch.setenv("IMAGEHUB_GPU_WARM_RELEASE", "1")
    imagehub._CLUSTER_GPU_LAST_OWNER.clear()
    calls = []
    monkeypatch.setattr(
        imagehub, "_forward_target_base",
        lambda sid, port: (f"http://192.168.0.70:5578/agent/proxy/{port}",
                           "agent-token"))

    def fake_open(req, timeout=None):
        calls.append({
            "url": req.full_url, "method": req.get_method(),
            "body": json.loads(req.data.decode("utf-8")),
            "headers": {k.lower(): v for k, v in req.header_items()},
            "timeout": timeout,
        })
        return _Resp({"ok": True})

    monkeypatch.setattr(imagehub, "_AGENT_OPENER",
                        SimpleNamespace(open=fake_open))
    pl = {"server_id": "srv-70", "gpus": [0], "model": "breeze-tts",
          "placement_id": "plc_1"}
    imagehub._center_prepare_placement_gpu_sync(pl, "TTS")
    assert len(calls) == 1
    c = calls[0]
    assert c["url"] == "http://192.168.0.70:5578/agent/proxy/5569/api/internal/gpu/prepare"
    assert c["method"] == "POST"
    assert c["body"] == {"gpus": [0], "domain": "TTS", "model": "breeze-tts"}
    assert c["headers"].get("x-agent-token") == "agent-token"
    # 同域也调用节点确认（中心缓存不作为跳过依据）
    imagehub._center_prepare_placement_gpu_sync(pl, "TTS")
    assert len(calls) == 2
    assert calls[1]["body"]["domain"] == "TTS"
    # 新域不同 -> 再调用
    imagehub._center_prepare_placement_gpu_sync(pl, "IMG")
    assert len(calls) == 3
    assert calls[2]["body"]["domain"] == "IMG"
    imagehub._CLUSTER_GPU_LAST_OWNER.clear()


def test_center_prepare_failure_keeps_previous_owner(monkeypatch):
    monkeypatch.setenv("IMAGEHUB_GPU_WARM_RELEASE", "1")
    imagehub._CLUSTER_GPU_LAST_OWNER.clear()
    imagehub._CLUSTER_GPU_LAST_OWNER[("srv-70", 0)] = "TTS"
    monkeypatch.setattr(
        imagehub, "_forward_target_base",
        lambda sid, port: ("http://192.168.0.70:5578/agent/proxy/5569", "tok"))
    monkeypatch.setattr(
        imagehub, "_AGENT_OPENER",
        SimpleNamespace(open=lambda req, timeout=None: _Resp({"ok": False})))
    with pytest.raises(RuntimeError):
        imagehub._center_prepare_placement_gpu_sync(
            {"server_id": "srv-70", "gpus": [0], "model": "zimage"}, "IMG")
    assert imagehub._CLUSTER_GPU_LAST_OWNER[("srv-70", 0)] == "TTS"
    imagehub._CLUSTER_GPU_LAST_OWNER.clear()


def test_forward_place_invokes_prepare_and_aborts_on_failure(monkeypatch):
    monkeypatch.setenv("IMAGEHUB_GPU_WARM_RELEASE", "1")
    monkeypatch.setattr(
        imagehub, "_forward_capable_models", lambda dom, inp=None: {"moss15"})
    monkeypatch.setattr(
        imagehub, "_forward_capable_groups",
        lambda dom, model, input_servers=None: {("srv-70", "grp-" + "a" * 40)})
    monkeypatch.setattr(imagehub, "_forward_validate_domain_model",
                        lambda dom, model: None)
    gid = placement.make_group_id("ASR", [0])
    pl = {"placement_id": "plc_ok", "server_id": "srv-70", "domain": "ASR",
          "model": "moss15", "group_id": gid, "gpus": [0]}
    order = []

    async def fake_place(*a, **k):
        order.append("place")
        return dict(pl)

    monkeypatch.setattr(imagehub, "_cluster_place", fake_place)
    monkeypatch.setattr(
        imagehub, "_center_prepare_placement_gpu_sync",
        lambda p, dom: order.append(("prepare", dom)))
    res = asyncio.run(imagehub._forward_place_for_route(
        "ASR", "moss15", "user:1", None, "r1", "a1"))
    assert res["placement_id"] == "plc_ok"
    assert order == ["place", ("prepare", "ASR")]

    aborted = []

    class _Mgr:
        def abort_placement(self, pid, sent=False):
            aborted.append((pid, sent))

    monkeypatch.setattr(imagehub, "_get_placement_manager", lambda: _Mgr())
    monkeypatch.setattr(
        imagehub, "_center_prepare_placement_gpu_sync",
        lambda p, dom: (_ for _ in ()).throw(RuntimeError("cleanup failed")))
    with pytest.raises(imagehub._ForwardRouteError) as ei:
        asyncio.run(imagehub._forward_place_for_route(
            "ASR", "moss15", "user:1", None, "r2", "a2"))
    assert ei.value.status_code == 503
    assert ei.value.reason == "gpu_warm_prepare"
    assert aborted == [("plc_ok", False)]


def test_prepare_waits_for_warm_pending_settle(monkeypatch):
    """中心 release 派发 waiter 与新 placement 的 prepare 可并发到达节点：
    prepare 需等待在途 warm_pending 收敛后再判定活跃租约/清理。"""
    monkeypatch.setenv("IMAGEHUB_GPU_WARM_RELEASE", "1")
    calls = {"pending": 0, "sleep": 0}
    seq = iter([True, True, False])

    def fake_pending(gpus):
        calls["pending"] += 1
        return next(seq, False)

    def fake_sleep(_s):
        calls["sleep"] += 1

    monkeypatch.setattr(imagehub, "_gpu_warm_pending_on_gpus", fake_pending)
    monkeypatch.setattr(imagehub.time, "sleep", fake_sleep)
    monkeypatch.setattr(imagehub, "_gpu_active_lease_domains",
                        lambda gpus: set())
    monkeypatch.setattr(imagehub, "_tts_warm_entries_on_gpus", lambda g: [])
    monkeypatch.setattr(imagehub, "_img_warm_entries_on_gpus", lambda g: [])
    monkeypatch.setattr(imagehub, "_asr_warm_entries_on_gpus", lambda g: [])
    monkeypatch.setattr(imagehub, "_gpu_clear_unleased_external",
                        lambda gpus, **kw: {"ok": True, "actions": []})
    imagehub._GPU_LAST_DOMAIN.clear()
    res = imagehub._gpu_prepare_for_lease([0], "IMG")
    assert res["ok"] is True
    assert calls["pending"] == 3
    assert calls["sleep"] == 2


def test_node_allowlist_contains_gpu_prepare():
    assert "/api/internal/gpu/prepare" in imagehub._NODE_ALLOW_EXACT


class _FakeReq:
    def __init__(self, body, headers=None):
        self._body = json.dumps(body).encode("utf-8")
        self.headers = headers or {}
        self.client = SimpleNamespace(host="127.0.0.1")

    async def stream(self):
        yield self._body


def test_prepare_skipped_when_flag_off(monkeypatch):
    monkeypatch.delenv("IMAGEHUB_GPU_WARM_RELEASE", raising=False)
    monkeypatch.setattr(imagehub, "_forward_capable_models",
                        lambda dom, inp=None: {"moss15"})
    monkeypatch.setattr(imagehub, "_forward_capable_groups",
                        lambda dom, model, input_servers=None: {("srv-70", "g" * 40)})
    monkeypatch.setattr(imagehub, "_forward_validate_domain_model",
                        lambda dom, model: None)
    called = []

    async def fake_place(*a, **k):
        return {"placement_id": "plc_off", "server_id": "srv-70",
                "domain": "ASR", "model": "moss15",
                "group_id": placement.make_group_id("ASR", [0]), "gpus": [0]}

    monkeypatch.setattr(imagehub, "_cluster_place", fake_place)
    monkeypatch.setattr(imagehub, "_center_prepare_placement_gpu_sync",
                        lambda p, d: called.append(d))
    res = asyncio.run(imagehub._forward_place_for_route(
        "ASR", "moss15", "user:1", None, "r1", "a1"))
    assert res["placement_id"] == "plc_off"
    assert called == []


def test_prepare_ocr_only_cleans_other_external_engine(monkeypatch):
    monkeypatch.setenv("IMAGEHUB_GPU_WARM_RELEASE", "1")
    monkeypatch.setattr(imagehub, "_gpu_warm_pending_on_gpus", lambda g: False)
    monkeypatch.setattr(imagehub, "_gpu_active_lease_domains", lambda g: set())
    monkeypatch.setattr(imagehub, "_tts_warm_entries_on_gpus", lambda g: [])
    monkeypatch.setattr(imagehub, "_img_warm_entries_on_gpus", lambda g: [])
    monkeypatch.setattr(imagehub, "_asr_warm_entries_on_gpus", lambda g: [])
    monkeypatch.setattr(imagehub, "_gpu_untracked_aster_gpu_pids", lambda g: [])
    calls = []

    def fake_clear(gpus, **kw):
        calls.append((list(gpus), kw))
        return {"ok": True, "actions": []}

    monkeypatch.setattr(imagehub, "_gpu_clear_unleased_external", fake_clear)
    imagehub._GPU_LAST_DOMAIN.clear()
    for dom, skip in (("OCR", {"mineru"}), ("PADDLEOCR", {"paddle"})):
        res = imagehub._gpu_prepare_for_lease([0], dom)
        assert res["ok"] is True and res["actions"] == []
        assert imagehub._GPU_LAST_DOMAIN.get(0) == dom
    assert calls[0][1].get("skip_engines") == {"mineru"}
    assert calls[1][1].get("skip_engines") == {"paddle"}


def test_prepare_rejects_untracked_aster_process(monkeypatch):
    monkeypatch.setenv("IMAGEHUB_GPU_WARM_RELEASE", "1")
    monkeypatch.setattr(imagehub, "_gpu_warm_pending_on_gpus", lambda g: False)
    monkeypatch.setattr(imagehub, "_gpu_active_lease_domains", lambda g: set())
    monkeypatch.setattr(imagehub, "_tts_warm_entries_on_gpus", lambda g: [])
    monkeypatch.setattr(imagehub, "_img_warm_entries_on_gpus", lambda g: [])
    monkeypatch.setattr(imagehub, "_asr_warm_entries_on_gpus", lambda g: [])
    monkeypatch.setattr(imagehub, "_gpu_untracked_aster_gpu_pids",
                        lambda g: [4321])
    imagehub._GPU_LAST_DOMAIN.clear()
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._gpu_prepare_for_lease([0], "IMG")
    assert ei.value.status_code == 503


def test_prepare_allowed_gpus_respects_config_and_reserved(monkeypatch):
    monkeypatch.setattr(imagehub, "_gpu_indices", lambda: [0, 1, 2, 3])
    monkeypatch.setitem(imagehub._settings, "img_models",
                        {"zimage": {"gpus": [0, 1]}})
    monkeypatch.setitem(imagehub._settings, "tts_models", {})
    monkeypatch.setitem(imagehub._settings, "asr_models", {})
    monkeypatch.setitem(imagehub._settings, "ocr_models", {})
    monkeypatch.setitem(imagehub._settings, "paddleocr_models", {})
    monkeypatch.setitem(imagehub._settings, "tts_gpu_workers", {})
    monkeypatch.setitem(imagehub._settings, "reserved_gpus", [1])
    assert imagehub._gpu_prepare_allowed_gpus() == [0]


def test_prepare_endpoint_gate_and_allowlist(monkeypatch):
    monkeypatch.setenv("IMAGEHUB_GPU_WARM_RELEASE", "1")
    monkeypatch.setattr(imagehub, "_internal_node_auth", lambda r: None)
    monkeypatch.setattr(imagehub, "_require_local", lambda r: None)
    monkeypatch.setattr(imagehub, "_gpu_prepare_allowed_gpus", lambda: [0])
    executed = []
    monkeypatch.setattr(imagehub, "_gpu_prepare_for_lease",
                        lambda gpus, domain, model="":
                        executed.append((gpus, domain)) or {"ok": True})
    # flag 开且中心标记已见 -> 通过 allowlist 后执行
    req = _FakeReq({"gpus": [0], "domain": "IMG", "model": "zimage"},
                   headers={"x-aster-gpu-warm": "1"})
    assert asyncio.run(imagehub.api_internal_gpu_prepare(req)) == {"ok": True}
    assert executed == [([0], "IMG")]
    # flag 开且中心标记已见，越界/未受管 GPU 拒绝
    req2 = _FakeReq({"gpus": [2], "domain": "IMG"},
                    headers={"x-aster-gpu-warm": "1"})
    with pytest.raises(imagehub.HTTPException) as ei:
        asyncio.run(imagehub.api_internal_gpu_prepare(req2))
    assert ei.value.status_code == 403
    # flag 关闭 -> 跳过且不执行清理（保持旧行为，不因配置缺失拒绝）
    monkeypatch.delenv("IMAGEHUB_GPU_WARM_RELEASE", raising=False)
    executed.clear()
    req3 = _FakeReq({"gpus": [2], "domain": "IMG"}, headers={})
    res = asyncio.run(imagehub.api_internal_gpu_prepare(req3))
    assert res["skipped"] == "warm_disabled" and executed == []


def test_node_endpoint_requires_center_warm_marker_when_flag_on(monkeypatch):
    monkeypatch.setenv("IMAGEHUB_GPU_WARM_RELEASE", "1")
    monkeypatch.setattr(imagehub, "_internal_node_auth", lambda r: None)
    monkeypatch.setattr(imagehub, "_require_local", lambda r: None)
    monkeypatch.setattr(imagehub, "_gpu_prepare_allowed_gpus", lambda: [0])
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    monkeypatch.setitem(imagehub._GPU_WARM_CENTER_SEEN, "at", 0.0)
    executed = []
    monkeypatch.setattr(imagehub, "_gpu_prepare_for_lease",
                        lambda gpus, domain, model="":
                        executed.append((gpus, domain)) or {"ok": True})
    req = _FakeReq({"gpus": [0], "domain": "IMG"}, headers={})
    res = asyncio.run(imagehub.api_internal_gpu_prepare(req))
    assert res["skipped"] == "warm_disabled" and executed == []


def test_placement_headers_include_warm_marker_only_when_enabled(monkeypatch):
    pl = {"placement_id": "plc_h", "request_id": "r", "attempt_id": "a",
          "model": "zimage", "group_id": "g", "gpus": [0], "workers": 1,
          "mem_budget_mb": 0}
    monkeypatch.delenv("IMAGEHUB_GPU_WARM_RELEASE", raising=False)
    assert "X-Aster-Gpu-Warm" not in imagehub._forward_select_placement_model_headers(pl)
    monkeypatch.setenv("IMAGEHUB_GPU_WARM_RELEASE", "1")
    h = imagehub._forward_select_placement_model_headers(pl)
    assert h["X-Aster-Gpu-Warm"] == "1"


def test_warm_startup_cleanup_runs_with_marker_after_flag_removed(monkeypatch, tmp_path):
    marker = tmp_path / "gpu_warm_active"
    marker.write_text("1")
    monkeypatch.setattr(imagehub, "_GPU_WARM_MARKER", str(marker))
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    monkeypatch.delenv("IMAGEHUB_GPU_WARM_RELEASE", raising=False)
    events = []
    monkeypatch.setattr(imagehub, "_image_release_core",
                        lambda: events.append("image"))
    monkeypatch.setattr(
        imagehub, "_stop_conflicting_image_instances_strict",
        lambda gpus, stopped: events.append("dynamic"))
    monkeypatch.setattr(imagehub, "_gpu_indices", lambda: [0, 1])
    monkeypatch.setattr(imagehub, "_tts_adopt", lambda: True)
    monkeypatch.setattr(imagehub, "_tts_stop",
                        lambda **k: events.append("tts"))
    monkeypatch.setattr(imagehub, "_gateway_unload_all",
                        lambda: events.append("gateway"))
    monkeypatch.setattr(imagehub, "_asr_gateway_unload",
                        lambda **k: events.append("asr") or True)
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped", lambda: True)
    monkeypatch.setattr(imagehub, "_gpu_untracked_aster_gpu_pids",
                        lambda g: [])
    imagehub._gpu_warm_startup_cleanup()
    assert events == ["image", "dynamic", "tts", "gateway", "asr"]
    assert not marker.exists()


def test_warm_startup_cleanup_failure_keeps_marker(monkeypatch, tmp_path):
    marker = tmp_path / "gpu_warm_active"
    marker.write_text("1")
    monkeypatch.setattr(imagehub, "_GPU_WARM_MARKER", str(marker))
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    monkeypatch.setenv("IMAGEHUB_GPU_WARM_RELEASE", "1")
    monkeypatch.setattr(imagehub, "_image_release_core", lambda: None)
    monkeypatch.setattr(imagehub, "_stop_conflicting_image_instances_strict",
                        lambda gpus, stopped: None)
    monkeypatch.setattr(imagehub, "_gpu_indices", lambda: [0])
    monkeypatch.setattr(imagehub, "_tts_adopt", lambda: True)
    monkeypatch.setattr(imagehub, "_tts_stop", lambda **k: None)
    monkeypatch.setattr(imagehub, "_gateway_unload_all", lambda: None)
    monkeypatch.setattr(imagehub, "_asr_gateway_unload", lambda **k: False)
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped", lambda: True)
    monkeypatch.setattr(imagehub, "_gpu_untracked_aster_gpu_pids",
                        lambda g: [])
    imagehub._gpu_warm_startup_cleanup()
    assert marker.exists()


def test_warm_startup_cleanup_keeps_marker_on_untracked_gpu(monkeypatch, tmp_path):
    marker = tmp_path / "gpu_warm_active"
    marker.write_text("1")
    monkeypatch.setattr(imagehub, "_GPU_WARM_MARKER", str(marker))
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    monkeypatch.setenv("IMAGEHUB_GPU_WARM_RELEASE", "1")
    monkeypatch.setattr(imagehub, "_image_release_core", lambda: None)
    monkeypatch.setattr(imagehub, "_stop_conflicting_image_instances_strict",
                        lambda gpus, stopped: None)
    monkeypatch.setattr(imagehub, "_gpu_indices", lambda: [0])
    monkeypatch.setattr(imagehub, "_tts_adopt", lambda: True)
    monkeypatch.setattr(imagehub, "_tts_stop", lambda **k: None)
    monkeypatch.setattr(imagehub, "_gateway_unload_all", lambda: None)
    monkeypatch.setattr(imagehub, "_asr_gateway_unload", lambda **k: True)
    monkeypatch.setattr(imagehub, "_tts_local_workers_stopped", lambda: True)
    monkeypatch.setattr(imagehub, "_gpu_untracked_aster_gpu_pids",
                        lambda g: [777])
    imagehub._gpu_warm_startup_cleanup()
    assert marker.exists()


def test_warm_startup_cleanup_keeps_marker_on_tts_or_comfy_residue(
        monkeypatch, tmp_path):
    for residue in ("tts", "comfy"):
        marker = tmp_path / f"gpu_warm_active_{residue}"
        marker.write_text("1")
        monkeypatch.setattr(imagehub, "_GPU_WARM_MARKER", str(marker))
        monkeypatch.setattr(imagehub, "APP_ROLE", "node")
        monkeypatch.setenv("IMAGEHUB_GPU_WARM_RELEASE", "1")
        monkeypatch.setattr(imagehub, "_image_release_core", lambda: None)
        monkeypatch.setattr(imagehub, "_stop_conflicting_image_instances_strict",
                            lambda gpus, stopped: None)
        monkeypatch.setattr(imagehub, "_gpu_indices", lambda: [0])
        monkeypatch.setattr(imagehub, "_tts_adopt", lambda: True)
        monkeypatch.setattr(imagehub, "_tts_stop", lambda **k: None)
        monkeypatch.setattr(imagehub, "_gateway_unload_all", lambda: None)
        monkeypatch.setattr(imagehub, "_asr_gateway_unload", lambda **k: True)
        monkeypatch.setattr(
            imagehub, "_tts_local_workers_stopped",
            lambda: residue != "tts")
        monkeypatch.setattr(
            imagehub, "_gpu_untracked_aster_gpu_pids",
            lambda g: [777] if residue == "comfy" else [])
        imagehub._gpu_warm_startup_cleanup()
        assert marker.exists()


def test_warm_reusable_requires_exact_domain_and_gpu_set(monkeypatch):
    e = ("k", {"domain": "IMG", "gpus": [0, 1]})
    assert imagehub._gpu_warm_exact_reusable([e], "IMG", [0, 1], "IMG")
    assert not imagehub._gpu_warm_exact_reusable([e], "VID", [0, 1], "IMG")
    assert not imagehub._gpu_warm_exact_reusable([e], "IMG", [0], "IMG")
    assert not imagehub._gpu_warm_exact_reusable([e], "IMG", [0, 1, 2], "IMG")


def test_warm_evicted_when_flag_off_for_stale_entries(monkeypatch):
    monkeypatch.delenv("IMAGEHUB_GPU_WARM_RELEASE", raising=False)
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    monkeypatch.setitem(imagehub._GPU_WARM_CENTER_SEEN, "at", 0.0)
    monkeypatch.setattr(imagehub, "_gpu_warm_pending_on_gpus", lambda g: False)
    monkeypatch.setattr(imagehub, "_gpu_active_lease_domains", lambda g: set())
    monkeypatch.setattr(
        imagehub, "_tts_warm_entries_on_gpus",
        lambda g: [("k", {"gpus": [0], "domain": "TTS"})])
    monkeypatch.setattr(imagehub, "_img_warm_entries_on_gpus", lambda g: [])
    monkeypatch.setattr(imagehub, "_asr_warm_entries_on_gpus", lambda g: [])
    monkeypatch.setattr(imagehub, "_gpu_any_warm_on_gpus", lambda g: True)
    evicted = []
    monkeypatch.setattr(
        imagehub, "_tts_evict_warm_gpus",
        lambda gpus, timeout=300.0: evicted.append(list(gpus)) or ["k"])
    monkeypatch.setattr(imagehub, "_gpu_untracked_aster_gpu_pids", lambda g: [])
    monkeypatch.setattr(imagehub, "_gpu_clear_unleased_external",
                        lambda gpus, **kw: {"ok": True, "actions": []})
    imagehub._GPU_LAST_DOMAIN.clear()
    res = imagehub._gpu_prepare_for_lease([0], "TTS")
    assert res["ok"] is True and res["cleared_tts"] == ["k"]
    assert evicted == [[0]]
