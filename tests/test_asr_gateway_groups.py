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
        "_slots": dict(ag._GROUP_SLOTS),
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
    with ag._GROUP_METRICS_LOCK:
        ag._GROUP_METRICS.clear()
    with ag._GROUP_SLOT_CV:
        ag._GROUP_SLOTS.clear()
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
    with ag._GROUP_METRICS_LOCK:
        ag._GROUP_METRICS.clear()
        ag._GROUP_METRICS.update(old["_metrics"])
    with ag._GROUP_SLOT_CV:
        ag._GROUP_SLOTS.clear()
        ag._GROUP_SLOTS.update(old["_slots"])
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
                        and self.entered_count >= 2):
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
    assert 5752 not in h.state and 5753 not in h.state
    assert ag._managed_ports(MODEL) == {5750, 5751}
    # 同模型另一张卡的组再加载：不碰已加载组，只起 GPU1 端口
    r2 = ag.load({"model": MODEL},
                 request=_request(_headers(gpus=(1,), workers=2)))
    assert r2["ok"] is True and r2["running"] == 2
    assert sorted(p for _m, p, _g in h.started) == [5750, 5751, 5752, 5753]
    assert h.state[5752]["loaded"] and h.state[5753]["loaded"]
    assert h.state[5750]["loaded"] and h.state[5751]["loaded"]
    assert ag._managed_ports(MODEL) == {5750, 5751, 5752, 5753}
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
    assert results["g1"]["port"] in (5752, 5753)
    assert set(h.transcribe_posts) <= {5750, 5751, 5752, 5753}
    # /api/models 与 /api/queue 按组/卡可区分
    models = ag.models()["models"][MODEL]
    by_gid = {g["group_id"]: g for g in models["groups"]}
    g0 = by_gid[_gid((0,))]
    g1 = by_gid[_gid((1,))]
    assert g0["gpus"] == [0] and g0["loaded"] and g0["ports"] == [5750, 5751]
    assert g1["gpus"] == [1] and g1["loaded"] and g1["ports"] == [5752, 5753]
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
    assert h.state[5752]["loaded"] and h.state[5753]["loaded"]
    assert 5750 not in h.state and 5751 not in h.state
    # 组1 仍可正常转写
    out = ag._do_transcribe(
        _Upload(), MODEL, "auto", "", "json",
        scope=ag._normalize_group_scope(MODEL, _gid((1,)), [1], 2, 0))
    assert out["port"] in (5752, 5753)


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
    assert h.state[5752]["loaded"] and h.state[5753]["loaded"]
    assert h.state[5760]["loaded"]
    # 另一个模型在空闲卡 GPU1 上可加载并存（不冲突）
    h.unload_posts.clear()
    # paraformer gpu1 端口 5761 当前无进程；加载它不需要动 qwen gpu1? 但同卡
    # 有 qwen gpu1 workers 已在运行 → 冲突应卸载 5752/5753 后加载 5761
    assert ag.load(
        {"model": OTHER},
        request=_request(_headers(model=OTHER, gpus=(1,), workers=1)))["ok"]
    assert sorted(h.unload_posts) == [5752, 5753]
    assert h.state[5760]["loaded"] and h.state[5761]["loaded"]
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
        {"port": 5752, "gpus": [1]}, {"port": 5753, "gpus": [1]},
    ]
    r = ag.load({"model": MODEL})
    assert r["ok"] is True and r["running"] == 4
    assert sorted(p for _m, p, _g in h.started) == [5750, 5751, 5752, 5753]
    out = ag._do_transcribe(_Upload(), MODEL, "auto", "", "json")
    assert out["port"] in (5750, 5751, 5752, 5753)
    # legacy 卸载整模型
    assert ag.unload({"model": MODEL})["ok"] is True
    assert sorted(h.unload_posts) == [5750, 5751, 5752, 5753]
    assert h.state == {}
    # legacy 切换仍整模型独占：另一模型已加载会被卸载
    h.unload_posts.clear()
    assert ag.load(
        {"model": OTHER},
        request=_request(_headers(model=OTHER, gpus=(1,), workers=1)))["ok"]
    # 上面是组加载，legacy load qwen 应卸载 another 整池（含已加载 5761）
    assert ag.load({"model": MODEL})["ok"] is True
    assert 5761 in h.unload_posts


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
    assert h.state[5752]["loaded"] and h.state[5753]["loaded"]
    with ag._last_lock:
        ag._last_used[MODEL] = 1.0
    h.unload_posts.clear()
    assert ag._ttl_once(now=1000.0) == 1
    assert sorted(h.unload_posts) == [5752, 5753]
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


def test_unload_tts_only_conflicting_group_and_no_misstop_on_missing(
        monkeypatch):
    calls = []

    class _R:
        def __init__(self, data=None, status=200):
            self._d = data or {}
            self.status_code = status

        def json(self):
            return self._d
    queue = {"ok": True, "groups": [
        {"model": "qwen3-tts", "group_id": "grp-a", "gpus": [0],
         "workers": 1, "mem_budget_mb": 0},
        {"model": "qwen3-tts", "group_id": "grp-b", "gpus": [1],
         "workers": 1, "mem_budget_mb": 0},
    ]}
    monkeypatch.setattr(ag.requests, "get", lambda url, **k: _R(queue))
    monkeypatch.setattr(
        ag.requests, "post",
        lambda url, **k: calls.append((url, k.get("json"), k.get("headers")))
        or _Resp(200, {}))
    ag._unload_tts([0])
    assert len(calls) == 1
    url, payload, headers = calls[0]
    assert url.endswith("/api/unload")
    assert payload["group_id"] == "grp-a" and payload["gpus"] == [0]
    assert headers["X-Aster-Group-Id"] == "grp-a"
    # 队列缺测：按目标 GPU 让路不误停任何无关组（不调用全局卸载）
    calls.clear()
    monkeypatch.setattr(ag.requests, "get",
                        lambda url, **k: _R({"ok": True}, status=200))
    ag._unload_tts([0])
    assert calls == []


def test_group_capacity_queues_extra_request_and_reports_waiting(
        monkeypatch):
    h = _install(monkeypatch, _GatewayHarness())
    assert ag.load({"model": MODEL},
                   request=_request(_headers(gpus=(0,), workers=2)))["ok"]
    gid = _gid((0,))
    sc = ag._normalize_group_scope(MODEL, gid, [0], 2, 0)
    h.block_event = threading.Event()
    h.entered_event = threading.Event()
    results = []
    lock = threading.Lock()

    def worker():
        out = ag._do_transcribe(_Upload(), MODEL, "auto", "", "json",
                                scope=sc)
        with lock:
            results.append(out)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start(); t2.start()
    assert h.entered_event.wait(3)
    t3 = threading.Thread(target=worker)
    t3.start()
    deadline = time.time() + 3
    while time.time() < deadline:
        m = ag._group_metrics_snapshot(MODEL, gid)
        if m["active"] == 2 and m["waiting"] == 1:
            break
        time.sleep(0.02)
    m = ag._group_metrics_snapshot(MODEL, gid)
    assert m["active"] == 2 and m["waiting"] == 1
    snap = ag.queue(_request(method="GET", path="/api/queue"))
    qg = {g["group_id"]: g for g in snap["groups"]}[gid]
    assert qg["active"] == 2 and qg["waiting"] == 1
    assert qg["oldest_wait_s"] >= 0.0
    h.block_event.set()
    for t in (t1, t2, t3):
        t.join(5)
        assert not t.is_alive()
    assert len(results) == 3
    m2 = ag._group_metrics_snapshot(MODEL, gid)
    assert m2["active"] == 0 and m2["waiting"] == 0
