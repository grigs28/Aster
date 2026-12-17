"""Task9b：asr_multi 网关按卡分组运行（组加载/路由/卸载/并发/legacy/TTL）。

真实走网关的 _pool_for_scope/_ensure/_switch_to/_pick/_do_transcribe/
api_unload/api_models/api_queue 等逻辑，仅 mock 外部进程/健康/BFF/worker HTTP。
"""
import contextlib
import copy
import io
import json
import threading
import time

import pytest
from starlette.requests import Request

import asr_multi.gateway as ag
import placement


_REAL_BFF_IMAGE_BUSY_ON_GPUS = getattr(
    ag, "_bff_image_busy_on_gpus", None)
_REAL_STOP_WORKERS = ag._stop_workers

MODEL = "qwen3-asr-1.7b"
OTHER = "paraformer-zh"
CFG = {
    "asr_idle_ttl_s": 1,
    "asr_models": {
        MODEL: {"gpus": [0, 1], "workers": 2, "cards": 1,
                "workers_map": {"0": 2, "1": 2}},
        OTHER: {"gpus": [0, 1], "workers": 1, "cards": 1,
                "workers_map": {"0": 1, "1": 1}},
    },
}


def _request(headers=None, path="/api/load", method="POST",
             client="127.0.0.1"):
    items = [(k.lower().encode(), str(v).encode())
             for k, v in (headers or {}).items()]
    return Request({
        "type": "http", "asgi": {"version": "3.0"},
        "http_version": "1.1", "method": method, "scheme": "http",
        "path": path, "raw_path": path.encode(),
        "query_string": b"", "headers": items,
        "client": (client, 12345),
        "server": ("127.0.0.1", 5577),
    }, lambda: None)


def _gid(gpus, model=MODEL):
    return placement.make_group_id("ASR", model, list(gpus))


def _headers(model=MODEL, gpus=(0,), workers=2, mem=0, gid=None):
    return {
        "X-Asr-Group-Id": gid or _gid(gpus, model),
        "X-Asr-Model": model,
        "X-Asr-Gpus": ",".join(str(g) for g in gpus),
        "X-Asr-Workers": str(workers),
        "X-Asr-Mem-Budget-Mb": str(mem),
    }


class _Resp:
    def __init__(self, status=200, data=None, text=""):
        self.status_code = status
        self._data = data
        self.text = text

    def json(self):
        if self._data is None:
            return {}
        return self._data


class _Upload:
    filename = "a.wav"
    content_type = "audio/wav"

    def __init__(self, data=b"RIFF"):
        self.file = io.BytesIO(data)


@pytest.fixture(autouse=True)
def gw_env(monkeypatch):
    old = {
        "_known": dict(ag._KNOWN_GROUPS),
        "_owners": {k: dict(v) for k, v in ag._GPU_OWNERS.items()},
        "_procs": dict(ag._procs),
        "_proc_gpus": dict(ag._proc_gpus),
        "_draining": dict(ag._draining),
        "_managed": dict(ag._MANAGED_GROUPS),
        "_metrics": copy.deepcopy(ag._GROUP_METRICS),
        "_pending": copy.deepcopy(ag._pending),
        "_rr": dict(ag._rr),
        "_last_used": dict(ag._last_used),
        "_hot": dict(ag._hot_cache),
        "_key": ag.ASR_GATEWAY_KEY,
    }
    with ag._pool_lock:
        ag._procs.clear()
        ag._proc_gpus.clear()
        ag._draining.clear()
        ag._MANAGED_GROUPS.clear()
        ag._KNOWN_GROUPS.clear()
    with ag._ADMIT_CV:
        ag._ADMIT_QUEUE.clear()
        ag._GPU_OWNERS.clear()
        ag._ADMIT_WAITING = 0
    with ag._GROUP_METRICS_LOCK:
        ag._GROUP_METRICS.clear()
    with ag._pending_lock:
        ag._pending.clear()
    with ag._rr_lock:
        ag._rr.clear()
    with ag._last_lock:
        ag._last_used.clear()
    ag._hot_cache["model"] = None
    ag.ASR_GATEWAY_KEY = ""
    monkeypatch.setattr(ag, "_settings",
                        lambda: copy.deepcopy(CFG))
    monkeypatch.setattr(ag, "_settings_readable", lambda: False)
    monkeypatch.setattr(ag, "_bff_image_busy_on_gpus", lambda gpus: False)
    monkeypatch.setattr(ag, "_bff_release_image_backends",
                        lambda gpus=None: True)
    monkeypatch.setattr(ag, "_free_mem", lambda g: 1 << 20)
    monkeypatch.setattr(ag, "_gpu_total", lambda g: 1 << 20)
    yield
    with ag._pool_lock:
        ag._procs.clear()
        ag._procs.update(old["_procs"])
        ag._proc_gpus.clear()
        ag._proc_gpus.update(old["_proc_gpus"])
        ag._draining.clear()
        ag._draining.update(old["_draining"])
        ag._MANAGED_GROUPS.clear()
        ag._MANAGED_GROUPS.update(old["_managed"])
        ag._KNOWN_GROUPS.clear()
        ag._KNOWN_GROUPS.update(old["_known"])
    with ag._ADMIT_CV:
        ag._ADMIT_QUEUE.clear()
        ag._GPU_OWNERS.clear()
        ag._GPU_OWNERS.update(old["_owners"])
        ag._ADMIT_WAITING = 0
    with ag._GROUP_METRICS_LOCK:
        ag._GROUP_METRICS.clear()
        ag._GROUP_METRICS.update(old["_metrics"])
    with ag._pending_lock:
        ag._pending.clear()
        ag._pending.update(old["_pending"])
    with ag._rr_lock:
        ag._rr.clear()
        ag._rr.update(old["_rr"])
    with ag._last_lock:
        ag._last_used.clear()
        ag._last_used.update(old["_last_used"])
    ag._hot_cache.update(old["_hot"])
    ag.ASR_GATEWAY_KEY = old["_key"]


class _GatewayHarness:
    def __init__(self):
        self.state = {}          # port -> health dict
        self.started = []
        self.load_posts = []
        self.unload_posts = []
        self.transcribe_posts = []
        self.stopped_ports = []
        self.tts_unloads = []
        self.barrier = None
        self.block_event = None
        self.entered_event = None
        self.entered_count = 0
        self.entered_threshold = 2
        self.active_override = {}
        self.lock = threading.Lock()

    def health(self, port, model=None):
        with self.lock:
            st = self.state.get(port)
            if not st:
                return None
            if model and st.get("model") != model:
                return None
            return dict(st)

    def start(self, model, w):
        with self.lock:
            self.started.append((model, int(w["port"]),
                                 list(w["gpus"])))
            self.state[int(w["port"])] = {
                "ok": True, "model": model, "loaded": False,
                "active": 0,
            }
        return True

    def post(self, url, **kw):
        port = int(url.split("//", 1)[1].split(":", 1)[1].split("/", 1)[0])
        path = "/" + url.split("127.0.0.1:%d/" % port, 1)[1]
        if path == "/load":
            with self.lock:
                if port in self.state:
                    self.state[port]["loaded"] = True
                self.load_posts.append(port)
            return _Resp(200, {"ok": True})
        if path == "/unload":
            with self.lock:
                if port in self.state:
                    self.state[port]["loaded"] = False
                self.unload_posts.append(port)
            return _Resp(200, {"ok": True})
        if path == "/transcribe":
            with self.lock:
                self.transcribe_posts.append(port)
                self.entered_count += 1
                if (self.entered_event is not None
                        and self.entered_count >= self.entered_threshold):
                    self.entered_event.set()
            if self.barrier is not None:
                self.barrier.wait(timeout=5)
            if self.block_event is not None:
                self.block_event.wait(timeout=5)
            return _Resp(200, {"text": "ok", "port": port})
        if "TTS_GATEWAY" in url or url.endswith("/api/unload"):
            self.tts_unloads.append((url, kw))
            return _Resp(200, {"ok": True})
        return _Resp(200, {})

    def stop_workers(self, model, force=False, ports=None):
        if ports is None:
            ports = [w["port"] for w in ag._pool(model)]
        ports = list(ports or [])
        self.stopped_ports.extend(ports)
        with self.lock:
            for p in ports:
                self.state.pop(int(p), None)


def _install(monkeypatch, h):
    monkeypatch.setattr(ag, "_health", h.health)
    monkeypatch.setattr(ag, "_start", h.start)
    monkeypatch.setattr(ag, "_stop_workers", h.stop_workers)
    monkeypatch.setattr(ag, "_proc_owned", lambda p: True)
    monkeypatch.setattr(ag.requests, "post", h.post)

    def fake_get(url, **kw):
        if url.endswith("/api/queue") and ag.TTS_GATEWAY_URL in url:
            return _Resp(200, {"ok": True, "groups": []})
        if url.endswith("/api/models") and ag.TTS_GATEWAY_URL in url:
            return _Resp(200, {"ok": True, "models": {}})
        if url.endswith("/health") and ag.TTS_GATEWAY_URL in url:
            return _Resp(200, {"ok": True, "resident": None,
                               "workers": {}, "loading_total": 0})
        raise AssertionError("unexpected GET " + url)
    monkeypatch.setattr(ag.requests, "get", fake_get)
    return h


# ---------------------------------------------------------------------------
# 组加载/转写/卸载
# ---------------------------------------------------------------------------

def test_group_load_starts_only_group_gpu_workers(monkeypatch):
    h = _install(monkeypatch, _GatewayHarness())
    r = ag.load({"model": MODEL},
                request=_request(_headers(gpus=(0,), workers=2)))
    assert r["ok"] is True and r["running"] == 2
    assert r["gpus"] == [0] and r["workers"] == 2
    assert sorted(p for _m, p, _g in h.started) == [5750, 5751]
    assert sorted(h.load_posts) == [5750, 5751]
    assert h.state[5750]["loaded"] and h.state[5751]["loaded"]
    assert 5754 not in h.state and 5755 not in h.state
    assert ag._managed_ports(MODEL) == {5750, 5751}
    # 同模型另一张卡的组再加载：不碰已加载组，只起 GPU1 端口
    r2 = ag.load({"model": MODEL},
                 request=_request(_headers(gpus=(1,), workers=2)))
    assert r2["ok"] is True and r2["running"] == 2
    assert sorted(p for _m, p, _g in h.started) == [5750, 5751, 5754, 5755]
    assert h.state[5754]["loaded"] and h.state[5755]["loaded"]
    assert h.state[5750]["loaded"] and h.state[5751]["loaded"]
    assert ag._managed_ports(MODEL) == {5750, 5751, 5754, 5755}
    # 组形状不符（workers 不匹配）拒绝
    with pytest.raises(ag.HTTPException) as ei:
        ag.load({"model": MODEL},
                request=_request(_headers(gpus=(0,), workers=1)))
    assert ei.value.status_code == 400


def test_group_transcribe_only_picks_group_workers_and_two_groups_concurrent(
        monkeypatch):
    h = _install(monkeypatch, _GatewayHarness())
    assert ag.load({"model": MODEL},
                   request=_request(_headers(gpus=(0,), workers=2)))["ok"]
    assert ag.load({"model": MODEL},
                   request=_request(_headers(gpus=(1,), workers=2)))["ok"]
    # 单组转写只选组内端口
    for _ in range(4):
        out = ag._do_transcribe(
            _Upload(), MODEL, "auto", "", "json",
            scope=ag._normalize_group_scope(
                MODEL, _gid((0,)), [0], 2, 0))
        assert out["port"] in (5750, 5751)
    # 两组并发：用 barrier 证明真正同时进入 worker 调用
    h.barrier = threading.Barrier(2, timeout=5)
    h.transcribe_posts.clear()
    results = {}

    def worker(gpus, key):
        sc = ag._normalize_group_scope(
            MODEL, _gid(gpus), list(gpus), 2, 0)
        results[key] = ag._do_transcribe(
            _Upload(), MODEL, "auto", "", "json", scope=sc)

    t1 = threading.Thread(target=worker, args=((0,), "g0"))
    t2 = threading.Thread(target=worker, args=((1,), "g1"))
    t1.start(); t2.start()
    t1.join(6); t2.join(6)
    assert not t1.is_alive() and not t2.is_alive()
    assert results["g0"]["port"] in (5750, 5751)
    assert results["g1"]["port"] in (5754, 5755)
    assert set(h.transcribe_posts) <= {5750, 5751, 5754, 5755}
    # /api/models 与 /api/queue 按组/卡可区分
    models = ag.models()["models"][MODEL]
    by_gid = {g["group_id"]: g for g in models["groups"]}
    g0 = by_gid[_gid((0,))]
    g1 = by_gid[_gid((1,))]
    assert g0["gpus"] == [0] and g0["loaded"] and g0["ports"] == [5750, 5751]
    assert g1["gpus"] == [1] and g1["loaded"] and g1["ports"] == [5754, 5755]
    assert g0["active"] == 0 and g1["active"] == 0
    snap = ag.queue(_request(method="GET", path="/api/queue"))
    qgs = {g["group_id"]: g for g in snap["groups"] if g["model"] == MODEL}
    assert qgs[_gid((0,))]["active"] == 0
    assert qgs[_gid((1,))]["active"] == 0


def test_group_unload_stops_only_group_ports_and_respects_busy(monkeypatch):
    h = _install(monkeypatch, _GatewayHarness())
    assert ag.load({"model": MODEL},
                   request=_request(_headers(gpus=(0,), workers=2)))["ok"]
    assert ag.load({"model": MODEL},
                   request=_request(_headers(gpus=(1,), workers=2)))["ok"]
    # 组0忙：卸载拒绝且不停任何端口
    h.state[5750]["active"] = 1
    with pytest.raises(ag.HTTPException) as ei:
        ag.unload({"model": MODEL},
                  request=_request(_headers(gpus=(0,), workers=2),
                                   path="/api/unload"))
    assert ei.value.status_code == 409
    assert h.stopped_ports == [] and h.unload_posts == []
    h.state[5750]["active"] = 0
    # 正常卸载组0：只停 5750/5751，组1 保持 loaded
    r = ag.unload({"model": MODEL},
                  request=_request(_headers(gpus=(0,), workers=2),
                                   path="/api/unload"))
    assert r["ok"] is True and r["ports"] == [5750, 5751]
    assert sorted(h.unload_posts) == [5750, 5751]
    assert sorted(h.stopped_ports) == [5750, 5751]
    assert h.state[5754]["loaded"] and h.state[5755]["loaded"]
    assert 5750 not in h.state and 5751 not in h.state
    # 组1 仍可正常转写
    out = ag._do_transcribe(
        _Upload(), MODEL, "auto", "", "json",
        scope=ag._normalize_group_scope(MODEL, _gid((1,)), [1], 2, 0))
    assert out["port"] in (5754, 5755)


def test_different_models_coexist_on_different_gpus_and_conflict_by_gpu(
        monkeypatch):
    h = _install(monkeypatch, _GatewayHarness())
    # qwen 两组均加载
    assert ag.load({"model": MODEL},
                   request=_request(_headers(gpus=(0,), workers=2)))["ok"]
    assert ag.load({"model": MODEL},
                   request=_request(_headers(gpus=(1,), workers=2)))["ok"]
    # paraformer 组在 GPU1：不冲突 qwen GPU0/GPU1? 与 qwen GPU1 冲突！
    # 先验证不同卡共存：paraformer 只有 GPU0 与 qwen GPU0 冲突，改测 paraformer
    # GPU0 加载只驱逐 qwen GPU0 workers，保留 qwen GPU1 workers。
    h.unload_posts.clear()
    assert ag.load(
        {"model": OTHER},
        request=_request(_headers(model=OTHER, gpus=(0,), workers=1)))["ok"]
    assert sorted(h.unload_posts) == [5750, 5751]
    assert h.state[5754]["loaded"] and h.state[5755]["loaded"]
    assert h.state[5760]["loaded"]
    # 另一个模型在空闲卡 GPU1 上可加载并存（不冲突）
    h.unload_posts.clear()
    # paraformer gpu1 端口 5776 当前无进程；加载它不需要动 qwen gpu1? 但同卡
    # 有 qwen gpu1 workers 已在运行 → 冲突应卸载 5754/5755 后加载 5776
    assert ag.load(
        {"model": OTHER},
        request=_request(_headers(model=OTHER, gpus=(1,), workers=1)))["ok"]
    assert sorted(h.unload_posts) == [5754, 5755]
    assert h.state[5760]["loaded"] and h.state[5776]["loaded"]
    # models 状态可区分模型/卡/组
    ms = ag.models()["models"]
    qg = {g["group_id"]: g for g in ms[MODEL]["groups"]}
    assert qg[_gid((0,))]["loaded"] is False
    assert qg[_gid((1,))]["loaded"] is False
    pg = {g["group_id"]: g for g in ms[OTHER]["groups"]}
    assert len(pg) == 2
    assert all(g["loaded"] for g in pg.values())


def test_legacy_pool_load_transcribe_and_unload_unchanged(monkeypatch):
    h = _install(monkeypatch, _GatewayHarness())
    assert ag._pool(MODEL) == [
        {"port": 5750, "gpus": [0]}, {"port": 5751, "gpus": [0]},
        {"port": 5754, "gpus": [1]}, {"port": 5755, "gpus": [1]},
    ]
    r = ag.load({"model": MODEL})
    assert r["ok"] is True and r["running"] == 4
    assert sorted(p for _m, p, _g in h.started) == [5750, 5751, 5754, 5755]
    out = ag._do_transcribe(_Upload(), MODEL, "auto", "", "json")
    assert out["port"] in (5750, 5751, 5754, 5755)
    # legacy 卸载整模型
    assert ag.unload({"model": MODEL})["ok"] is True
    assert sorted(h.unload_posts) == [5750, 5751, 5754, 5755]
    assert h.state == {}
    # legacy 切换仍整模型独占：另一模型已加载会被卸载
    h.unload_posts.clear()
    assert ag.load(
        {"model": OTHER},
        request=_request(_headers(model=OTHER, gpus=(1,), workers=1)))["ok"]
    # 上面是组加载，legacy load qwen 应卸载 another 整池（含已加载 5776）
    assert ag.load({"model": MODEL})["ok"] is True
    assert 5776 in h.unload_posts


def test_ttl_and_hot_loop_do_not_unload_or_reload_managed_groups(monkeypatch):
    h = _install(monkeypatch, _GatewayHarness())
    assert ag.load({"model": MODEL},
                   request=_request(_headers(gpus=(0,), workers=2)))["ok"]
    with ag._last_lock:
        ag._last_used[MODEL] = 1.0
    h.unload_posts.clear()
    assert ag._ttl_once(now=1000.0) == 0
    assert h.unload_posts == []
    assert h.state[5750]["loaded"] and h.state[5751]["loaded"]
    # 热点刷新只读不加载不卸载
    h.load_posts.clear()
    assert ag._hot_refresh_once() == "asr:" + MODEL
    assert h.load_posts == [] and h.unload_posts == []
    # 同模型 legacy 端口（GPU1）可被 TTL 回收；托管组 GPU0 仍保留
    assert ag._ensure(MODEL) is True
    assert h.state[5754]["loaded"] and h.state[5755]["loaded"]
    with ag._last_lock:
        ag._last_used[MODEL] = 1.0
    h.unload_posts.clear()
    assert ag._ttl_once(now=1000.0) == 1
    assert sorted(h.unload_posts) == [5754, 5755]
    assert h.state[5750]["loaded"] and h.state[5751]["loaded"]
    # 托管组被显式卸载后 hot 循环/ttl 不自动再加载
    assert ag.unload({"model": MODEL},
                     request=_request(_headers(gpus=(0,), workers=2),
                                      path="/api/unload"))["ok"] is True
    h.started.clear(); h.load_posts.clear()
    ag._hot_refresh_once()
    ag._ttl_once(now=2000.0)
    assert h.started == [] and h.load_posts == []


# ---------------------------------------------------------------------------
# 组头信任边界
# ---------------------------------------------------------------------------

def test_group_context_rejects_untrusted_and_malformed_headers(monkeypatch):
    h = _install(monkeypatch, _GatewayHarness())
    # 非回环来源携带组头：拒绝，不启动任何 worker
    with pytest.raises(ag.HTTPException) as ei:
        ag.load({"model": MODEL},
                request=_request(_headers(gpus=(0,), workers=2),
                                 client="10.0.0.9"))
    assert ei.value.status_code == 403
    assert h.started == []
    # 非回环 payload 组作用域（/api/unload）同样拒绝
    with pytest.raises(ag.HTTPException) as ei:
        ag.unload({"model": MODEL, "group_id": _gid((0,)), "gpus": [0],
                   "workers": 2}, request=_request(client="10.0.0.9",
                                                    path="/api/unload"))
    assert ei.value.status_code == 403
    # 缺字段/非法形状组头：400
    bad = {"X-Asr-Gpus": "0"}
    with pytest.raises(ag.HTTPException) as ei:
        ag.load({"model": MODEL}, request=_request(bad))
    assert ei.value.status_code == 400
    # 头与载荷不一致：400
    payload = {"model": MODEL, "group_id": _gid((1,)), "gpus": [1],
               "workers": 2, "mem_budget_mb": 0}
    with pytest.raises(ag.HTTPException) as ei:
        ag.unload(payload, request=_request(_headers(gpus=(0,), workers=2),
                                            path="/api/unload"))
    assert ei.value.status_code == 400
    assert h.started == []


# ---------------------------------------------------------------------------
# 图像/TTS 让路按目标 GPU 收敛
# ---------------------------------------------------------------------------

def test_ensure_image_free_targets_only_group_gpus(monkeypatch):
    seen = {"busy": [], "release": []}
    monkeypatch.setattr(
        ag, "_bff_image_busy_on_gpus",
        lambda gpus: seen["busy"].append(list(gpus)) or False)
    monkeypatch.setattr(
        ag, "_bff_release_image_backends",
        lambda gpus=None: seen["release"].append(gpus) or True)
    ag._ensure_image_free(MODEL, [{"port": 5750, "gpus": [0]},
                                  {"port": 5751, "gpus": [0]}], wait_s=1)
    assert seen["busy"] == [[0]]
    assert seen["release"] == [[0]]
    # 状态报告: busy_gpus 不含目标卡则不冲突；无 GPU 归属按冲突
    monkeypatch.setattr(ag, "_bff_image_busy_on_gpus",
                        _REAL_BFF_IMAGE_BUSY_ON_GPUS)

    class _R:
        status_code = 200

        def __init__(self, data):
            self._d = data

        def json(self):
            return self._d
    monkeypatch.setattr(ag.requests, "get",
                        lambda *a, **k: _R({"busy": True,
                                            "image_gpus": {"busy_gpus": [1]}}))
    assert ag._bff_image_busy_on_gpus([0]) is False
    assert ag._bff_image_busy_on_gpus([0, 1]) is True
    monkeypatch.setattr(ag.requests, "get",
                        lambda *a, **k: _R({"busy": True, "image_gpus":
                                            {"busy_gpus": None}}))
    assert ag._bff_image_busy_on_gpus([0]) is True
    monkeypatch.setattr(ag.requests, "get",
                        lambda *a, **k: _R({"busy": True}))
    assert ag._bff_image_busy_on_gpus([0]) is True


def _tts_group_entry(model, gid, gpus, workers=1, loaded=False,
                     active=0, queue=0, actual=None):
    return {"model": model, "group_id": gid, "gpus": list(gpus),
            "workers": workers, "loaded": loaded, "active": active,
            "queue": queue, "actual_gpus": list(gpus if actual is None else actual),
            "mem_budget_mb": 0}


def test_unload_tts_only_conflicting_group_and_fail_closed(monkeypatch):
    calls = []
    state = {"loaded": False, "queue_groups": None, "models": None,
             "unload_status": 200, "queue_status": 200}

    class _R:
        def __init__(self, data=None, status=200):
            self._d = data or {}
            self.status_code = status

        def json(self):
            return self._d

    def fake_get(url, **kw):
        if url.endswith("/api/queue"):
            if state["queue_groups"] is None:
                return _R({"ok": True, "groups": []}, state["queue_status"])
            return _R({"ok": True, "groups": state["queue_groups"]},
                      state["queue_status"])
        if url.endswith("/api/models"):
            return _R({"ok": True, "models": state["models"] or {}})
        if url.endswith("/health"):
            return _R({"ok": True})
        raise AssertionError(url)

    def fake_post(url, **kw):
        calls.append((url, kw.get("json"), kw.get("headers")))
        if url.endswith("/api/unload"):
            if state["unload_status"] == 200:
                state["loaded"] = False
                for g in (state["queue_groups"] or []):
                    g["loaded"] = False
                    g["active"] = 0
                    g["queue"] = 0
            return _Resp(state["unload_status"], {"ok": True})
        return _Resp(200, {})

    monkeypatch.setattr(ag.requests, "get", fake_get)
    monkeypatch.setattr(ag.requests, "post", fake_post)
    state["queue_groups"] = [
        _tts_group_entry("m1", "grp-a", [0]),
        _tts_group_entry("m2", "grp-b", [1]),
    ]
    state["models"] = {
        "m1": {"workers": [{"port": 1, "gpus": [0], "alive": True}]},
        "m2": {"workers": [{"port": 2, "gpus": [1], "alive": True}]},
    }
    assert ag._unload_tts([0]) is True
    assert len(calls) == 1
    url, payload, headers = calls[0]
    assert url.endswith("/api/unload")
    assert payload["group_id"] == "grp-a" and payload["gpus"] == [0]
    assert headers["X-Aster-Group-Id"] == "grp-a"
    # 队列缺 groups / 缺字段：fail-closed False，不误停
    calls.clear()
    state["queue_groups"] = []
    assert ag._unload_tts([0]) is False
    assert calls == []
    state["queue_groups"] = [{"model": "m1", "group_id": "grp-a"}]
    assert ag._unload_tts([0]) is False
    assert calls == []
    # TTS 忙碌 409：卸载失败 fail-closed
    state["queue_groups"] = [_tts_group_entry("m1", "grp-a", [0],
                                              loaded=True, active=1)]
    state["unload_status"] = 409
    assert ag._unload_tts([0]) is False
    assert len(calls) == 1
    # 形状裁剪省略冲突组但目标卡有存活 worker：无法归属 -> fail-closed
    calls.clear()
    state["queue_groups"] = []
    state["models"] = {"m1": {"workers": [{"port": 1, "gpus": [0],
                                           "alive": True}]}}
    assert ag._unload_tts([0]) is False
    assert calls == []
    # 目标卡无可归属/无冲突：通过
    state["models"] = {"m1": {"workers": []}}
    assert ag._unload_tts([0]) is True
    # 不可达：fail-closed
    monkeypatch.setattr(ag.requests, "get",
                        lambda *a, **k: (_ for _ in ()).throw(
                            RuntimeError("down")))
    assert ag._unload_tts([0]) is False


def test_group_load_fails_closed_when_tts_unload_unavailable(monkeypatch):
    h = _install(monkeypatch, _GatewayHarness())
    # TTS 状态缺测 -> _ensure 拒绝启动组 workers
    monkeypatch.setattr(ag, "_unload_tts", lambda target_gpus=None: False)
    h.started.clear()
    with pytest.raises(ag.HTTPException) as ei:
        ag.load({"model": MODEL},
                request=_request(_headers(gpus=(0,), workers=2)))
    assert ei.value.status_code == 503
    assert h.started == []


def test_group_load_partial_failure_is_503(monkeypatch):
    h = _install(monkeypatch, _GatewayHarness())
    orig_post = h.post
    fail_port = {"p": 5751}

    def flaky_post(url, **kw):
        if url.endswith("/load") and f":{fail_port['p']}/" in url:
            return _Resp(500, {"detail": "boom"})
        return orig_post(url, **kw)

    monkeypatch.setattr(ag.requests, "post", flaky_post)
    with pytest.raises(ag.HTTPException) as ei:
        ag.load({"model": MODEL},
                request=_request(_headers(gpus=(0,), workers=2)))
    assert ei.value.status_code == 503


def test_group_unload_after_config_disabled_or_gpu_removed(monkeypatch):
    holder = {"cfg": copy.deepcopy(CFG)}
    monkeypatch.setattr(ag, "_settings", lambda: copy.deepcopy(holder["cfg"]))
    for mode in ("disabled", "deleted", "gpu_removed"):
        with ag._pool_lock:
            ag._procs.clear(); ag._proc_gpus.clear(); ag._draining.clear()
            ag._MANAGED_GROUPS.clear(); ag._KNOWN_GROUPS.clear()
        with ag._GROUP_METRICS_LOCK:
            ag._GROUP_METRICS.clear()
        with ag._ADMIT_CV:
            ag._ADMIT_QUEUE.clear(); ag._GPU_OWNERS.clear()
            ag._ADMIT_WAITING = 0
        holder["cfg"] = copy.deepcopy(CFG)
        h = _install(monkeypatch, _GatewayHarness())
        assert ag.load({"model": MODEL},
                       request=_request(_headers(gpus=(0,), workers=2)))["ok"]
        if mode == "disabled":
            holder["cfg"]["asr_models"][MODEL]["enabled"] = False
        elif mode == "deleted":
            holder["cfg"]["asr_models"].pop(MODEL)
        else:
            holder["cfg"]["asr_models"][MODEL]["gpus"] = [1]
            holder["cfg"]["asr_models"][MODEL]["workers_map"] = {"1": 2}
        # 配置变更后旧组仍可被组作用域卸载（按托管端口定位）
        h.unload_posts.clear()
        h.stopped_ports.clear()
        r = ag.unload(
            {"model": MODEL, "group_id": _gid((0,)), "gpus": [0],
             "workers": 2},
            request=_request(_headers(gpus=(0,), workers=2),
                             path="/api/unload"))
        assert r["ok"] is True and r["ports"] == [5750, 5751]
        assert sorted(h.unload_posts) == [5750, 5751]
        assert sorted(h.stopped_ports) == [5750, 5751]
        assert 5750 not in h.state and 5751 not in h.state
        # 历史组仍在 /api/queue groups[]（active/waiting=0）可被 BFF 核验
        q = ag.queue(_request(method="GET", path="/api/queue"))
        old = [g for g in q["groups"]
               if g["model"] == MODEL and g["group_id"] == _gid((0,))]
        assert len(old) == 1 and old[0]["active"] == 0
        assert old[0]["waiting"] == 0


def test_different_models_different_gpus_transcribe_concurrently_and_same_gpu_mutex(
        monkeypatch):
    # 两模型都配置为 GPU0/1；A 用 GPU0，B 用 GPU1：真实并发
    h = _install(monkeypatch, _GatewayHarness())
    assert ag.load({"model": MODEL},
                   request=_request(_headers(gpus=(0,), workers=2)))["ok"]
    assert ag.load(
        {"model": OTHER},
        request=_request(_headers(model=OTHER, gpus=(1,), workers=1)))["ok"]
    h.barrier = threading.Barrier(2, timeout=5)
    sc_a = ag._normalize_group_scope(MODEL, _gid((0,)), [0], 2, 0)
    sc_b = ag._normalize_group_scope(
        OTHER, _gid((1,), OTHER), [1], 1, 0)
    res = {}

    def run(key, model, sc):
        res[key] = ag._do_transcribe(_Upload(), model, "auto", "", "json",
                                     scope=sc)

    t1 = threading.Thread(target=run, args=("a", MODEL, sc_a))
    t2 = threading.Thread(target=run, args=("b", OTHER, sc_b))
    t1.start(); t2.start()
    t1.join(6); t2.join(6)
    assert not t1.is_alive() and not t2.is_alive()
    assert res["a"]["port"] in (5750, 5751)
    assert res["b"]["port"] == 5776   # OTHER gpu1 端口（5760 gpu0, 5776 gpu1）
    # 同 GPU 冲突：A 占 GPU0 时 B 的 GPU0 组请求必须在准入排队等待
    sc_b0 = ag._normalize_group_scope(
        OTHER, _gid((0,), OTHER), [0], 1, 0)
    h.barrier = None
    h.block_event = threading.Event()
    h.entered_event = threading.Event()
    h.entered_count = 0
    h.entered_threshold = 1
    out_a = {}
    t_a = threading.Thread(
        target=lambda: out_a.update(
            ag._do_transcribe(_Upload(), MODEL, "auto", "", "json",
                              scope=sc_a)))
    t_a.start()
    assert h.entered_event.wait(3)
    out_b = {}
    err_b = {}

    def run_b():
        try:
            out_b["r"] = ag._do_transcribe(_Upload(), OTHER, "auto", "",
                                           "json", scope=sc_b0)
        except Exception as e:
            err_b["e"] = e

    t_b = threading.Thread(target=run_b)
    t_b.start()
    deadline = time.time() + 3
    while time.time() < deadline:
        m = ag._group_metrics_snapshot(OTHER, _gid((0,), OTHER))
        if m["waiting"] == 1:
            break
        time.sleep(0.02)
    m = ag._group_metrics_snapshot(OTHER, _gid((0,), OTHER))
    assert m["waiting"] == 1 and m["active"] == 0
    assert 5760 not in h.transcribe_posts
    h.block_event.set()
    t_a.join(5); t_b.join(5)
    assert not t_a.is_alive() and not t_b.is_alive()
    assert out_b.get("r", {}).get("port") == 5760
    assert "e" not in err_b
    assert ag._group_metrics_snapshot(OTHER, _gid((0,), OTHER))["waiting"] == 0


def test_group_queue_limit_atomic_and_no_double_count(monkeypatch):
    holder = {"cfg": copy.deepcopy(CFG)}
    holder["cfg"]["queue_limit"] = 1
    holder["cfg"]["asr_models"][MODEL]["workers_map"] = {"0": 1, "1": 1}
    holder["cfg"]["asr_models"][MODEL]["workers"] = 1
    monkeypatch.setattr(ag, "_settings", lambda: copy.deepcopy(holder["cfg"]))
    h = _install(monkeypatch, _GatewayHarness())
    assert ag.load({"model": MODEL},
                   request=_request(_headers(gpus=(0,), workers=1)))["ok"]
    sc = ag._normalize_group_scope(MODEL, _gid((0,)), [0], 1, 0)
    h.block_event = threading.Event()
    h.entered_event = threading.Event()
    h.entered_count = 0
    h.entered_threshold = 1
    first = {}
    t1 = threading.Thread(
        target=lambda: first.update(
            ag._do_transcribe(_Upload(), MODEL, "auto", "", "json",
                              scope=sc)))
    t1.start()
    assert h.entered_event.wait(3)
    second = {}
    t2 = threading.Thread(
        target=lambda: second.update(
            ag._do_transcribe(_Upload(), MODEL, "auto", "", "json",
                              scope=sc)))
    t2.start()
    deadline = time.time() + 3
    while time.time() < deadline:
        if ag._group_metrics_snapshot(MODEL, _gid((0,)))["waiting"] == 1:
            break
        time.sleep(0.02)
    assert ag._group_metrics_snapshot(MODEL, _gid((0,)))["waiting"] == 1
    # 第三个等待者超过 queue_limit=1 应 429（QueueFull），不双计
    with pytest.raises(ag.queue_sched.QueueFull):
        ag._do_transcribe(_Upload(), MODEL, "auto", "", "json", scope=sc)
    h.block_event.set()
    t1.join(5); t2.join(5)
    assert first.get("port") in (5750, 5751)
    assert second.get("port") in (5750, 5751)
    assert ag._group_metrics_snapshot(MODEL, _gid((0,)))["waiting"] == 0


def test_group_key_defense_headers_with_api_key(monkeypatch):
    h = _install(monkeypatch, _GatewayHarness())
    ag.ASR_GATEWAY_KEY = "asr-secret"
    hdr = _headers(gpus=(0,), workers=2)
    with pytest.raises(ag.HTTPException) as ei:
        ag.load({"model": MODEL}, request=_request(hdr))
    assert ei.value.status_code == 403
    assert h.started == []
    hdr2 = dict(hdr, **{"X-Api-Key": "asr-secret"})
    assert ag.load({"model": MODEL}, request=_request(hdr2))["ok"] is True


class _FakeProc:
    def __init__(self, pid):
        self.pid = pid
        self.returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


def test_stable_per_gpu_ports_no_overlap_across_config_changes(monkeypatch):
    holder = {"cfg": copy.deepcopy(CFG)}
    monkeypatch.setattr(ag, "_settings", lambda: copy.deepcopy(holder["cfg"]))
    h = _install(monkeypatch, _GatewayHarness())
    # 原始配置 GPU0 5750/5751，GPU1 固定块 5754/5755（与顺序无关）
    assert ag._pool(MODEL) == [
        {"port": 5750, "gpus": [0]}, {"port": 5751, "gpus": [0]},
        {"port": 5754, "gpus": [1]}, {"port": 5755, "gpus": [1]}]
    holder["cfg"]["asr_models"][MODEL]["workers_map"] = {"1": 2, "0": 2}
    assert ag._pool(MODEL) == [
        {"port": 5750, "gpus": [0]}, {"port": 5751, "gpus": [0]},
        {"port": 5754, "gpus": [1]}, {"port": 5755, "gpus": [1]}]
    # 加载旧 GPU0 组（5750/5751）
    assert ag.load({"model": MODEL},
                   request=_request(_headers(gpus=(0,), workers=2)))["ok"]
    assert sorted(p for _m, p, _g in h.started) == [5750, 5751]
    # 配置移除 GPU0，仅保留 GPU1：新 GPU1 组使用 5754/5755，不复用旧 GPU0 端口
    holder["cfg"]["asr_models"][MODEL]["gpus"] = [1]
    holder["cfg"]["asr_models"][MODEL]["workers_map"] = {"1": 2}
    assert ag._pool(MODEL) == [
        {"port": 5754, "gpus": [1]}, {"port": 5755, "gpus": [1]}]
    assert ag.load({"model": MODEL},
                   request=_request(_headers(gpus=(1,), workers=2)))["ok"]
    assert sorted(p for _m, p, _g in h.started) == [5750, 5751, 5754, 5755]
    assert h.state[5750]["loaded"] and h.state[5754]["loaded"]
    # 旧 GPU0 组释放只停旧端口 5750/5751，不误停新 GPU1 组 5754/5755
    h.unload_posts.clear(); h.stopped_ports.clear()
    r = ag.unload({"model": MODEL, "group_id": _gid((0,)), "gpus": [0],
                   "workers": 2},
                  request=_request(_headers(gpus=(0,), workers=2),
                                   path="/api/unload"))
    assert r["ok"] is True and r["ports"] == [5750, 5751]
    assert sorted(h.unload_posts) == [5750, 5751]
    assert sorted(h.stopped_ports) == [5750, 5751]
    assert 5750 not in h.state and 5751 not in h.state
    assert h.state[5754]["loaded"] and 5755 in h.state
    ms = ag.models()["models"][MODEL]
    new_g = {g["group_id"]: g for g in ms["groups"]}[_gid((1,))]
    assert new_g["loaded"] is True and new_g["gpus"] == [1]
    assert new_g["ports"] == [5754, 5755]


def test_same_card_worker_shrink_cleans_old_port_and_group_status_recovers(
        monkeypatch):
    holder = {"cfg": copy.deepcopy(CFG)}
    monkeypatch.setattr(ag, "_settings", lambda: copy.deepcopy(holder["cfg"]))
    monkeypatch.setattr(ag, "_settings_readable", lambda: True)
    h = _install(monkeypatch, _GatewayHarness())
    # 同卡 GPU0 2 workers -> 5750/5751，并登记真实跟踪进程
    assert ag.load({"model": MODEL},
                   request=_request(_headers(gpus=(0,), workers=2)))["ok"]
    p0, p1 = _FakeProc(7101), _FakeProc(7102)
    with ag._pool_lock:
        ag._procs[(MODEL, 5750)] = p0
        ag._procs[(MODEL, 5751)] = p1
        ag._proc_gpus[(MODEL, 5750)] = (0,)
        ag._proc_gpus[(MODEL, 5751)] = (0,)
    holder["cfg"]["asr_models"][MODEL]["workers_map"] = {"0": 1}
    holder["cfg"]["asr_models"][MODEL]["workers"] = 1
    # 配置缩减后直接读取 /api/models 会触发缩容对账：旧端口 5751 空闲被停
    monkeypatch.setattr(ag, "_stop_workers", _REAL_STOP_WORKERS)
    ms = ag.models()["models"][MODEL]
    assert p1.returncode is not None
    assert (MODEL, 5751) not in ag._procs
    assert (MODEL, 5751) not in ag._proc_gpus
    specs = ag._model_worker_specs(MODEL)
    assert [w["port"] for w in specs] == [5750]
    assert [w["port"] for w in ms["workers"]] == [5750]
    assert len(ms["workers"]) == 1
    g = {x["group_id"]: x for x in ms["groups"]}[_gid((0,))]
    assert g["workers"] == 1 and g["ports"] == [5750]
    assert g["loaded"] is True
    # 模拟 BFF 心跳形状校验：workers==1 且 worker gpus==[0] -> shape_ok
    assert len(ms["workers"]) == 1 and set(ms["workers"][0]["gpus"]) == {0}


def test_models_actual_gpu_from_proc_gpus_not_current_config(monkeypatch):
    holder = {"cfg": copy.deepcopy(CFG)}
    monkeypatch.setattr(ag, "_settings", lambda: copy.deepcopy(holder["cfg"]))
    h = _install(monkeypatch, _GatewayHarness())
    # 当前配置仅 GPU1（固定端口 5754/5755）；存在旧 GPU0 跟踪进程端口 5750
    holder["cfg"]["asr_models"][MODEL]["gpus"] = [1]
    holder["cfg"]["asr_models"][MODEL]["workers_map"] = {"1": 1}
    h.state[5750] = {"ok": True, "model": MODEL, "loaded": True, "active": 0}
    h.state[5754] = {"ok": True, "model": MODEL, "loaded": True, "active": 0}
    p0, p1 = _FakeProc(7201), _FakeProc(7202)
    with ag._pool_lock:
        ag._procs[(MODEL, 5750)] = p0
        ag._proc_gpus[(MODEL, 5750)] = (0,)
        ag._procs[(MODEL, 5754)] = p1
        ag._proc_gpus[(MODEL, 5754)] = (1,)
    ms = ag.models()["models"][MODEL]
    by_port = {w["port"]: w for w in ms["workers"]}
    # 旧 GPU0 进程按 _proc_gpus 归属 gpu0，不被当前配置反推成 gpu1
    assert by_port[5750]["gpus"] == [0] and by_port[5750]["loaded"] is True
    assert by_port[5754]["gpus"] == [1] and by_port[5754]["loaded"] is True
    # 当前 GPU1 组只认 5754 为 loaded，不被旧 GPU0 5750 污染
    g1 = {x["group_id"]: x for x in ms["groups"]}[_gid((1,))]
    assert g1["loaded"] is True and g1["ports"] == [5754]


def test_workers_map_normalization_and_no_overlap_fail_closed(monkeypatch):
    holder = {"cfg": copy.deepcopy(CFG)}
    monkeypatch.setattr(ag, "_settings", lambda: copy.deepcopy(holder["cfg"]))
    # 非规范 key / 非数值 -> 不抛异常，fail-closed 返回 []
    holder["cfg"]["asr_models"][MODEL]["workers_map"] = {"abc": 1}
    assert ag._pool(MODEL) == []
    holder["cfg"]["asr_models"][MODEL]["workers_map"] = {"0": "bad"}
    assert ag._pool(MODEL) == []
    # 规范键重复（"0" 与 0 / "00"）-> 拒绝
    holder["cfg"]["asr_models"][MODEL]["workers_map"] = {"0": 1, 0: 1}
    assert ag._pool(MODEL) == []
    holder["cfg"]["asr_models"][MODEL]["workers_map"] = {"0": 1, "00": 1}
    assert ag._pool(MODEL) == []
    # 超 permax 截断，端口固定在 [start, start+permax) 内且不重叠
    holder["cfg"]["asr_models"][MODEL]["workers_map"] = {"0": 99, "1": 99}
    pool = ag._pool(MODEL)
    assert len(pool) == 8
    for g, start in ((0, 5750), (1, 5754)):
        gports = [w["port"] for w in pool if w["gpus"] == [g]]
        assert gports == list(range(start, start + 4))
        assert all(p < start + ag.WORKERS[MODEL]["per_card_max"]
                   for p in gports)
    assert len({w["port"] for w in pool}) == len(pool)
    # GPU 块越出模型端口区间（qwen GPU2 5758+4>5760）-> fail-closed 不重叠
    holder["cfg"]["asr_models"][MODEL]["gpus"] = [0, 2]
    holder["cfg"]["asr_models"][MODEL]["workers_map"] = {"0": 1, "2": 1}
    assert ag._pool(MODEL) == []
    # workers_map 键不在 row.gpus 内被过滤
    holder["cfg"]["asr_models"][MODEL]["gpus"] = [0]
    holder["cfg"]["asr_models"][MODEL]["workers_map"] = {"0": 1, "1": 1}
    assert ag._pool(MODEL) == [{"port": 5750, "gpus": [0]}]
