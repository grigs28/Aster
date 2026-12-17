"""Task9b：节点 BFF ASR 单卡组绑定、adopt 组加载/组头转写、按组释放与并发隔离。"""

import contextlib
import copy
import json
import os
import tempfile
import threading
import time
import urllib.error
from unittest import mock

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

TMP = tempfile.mkdtemp(prefix="imagehub-asr-group-binding-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import app as imagehub  # noqa: E402
import placement  # noqa: E402

MODEL = "qwen3-asr-1.7b"
BASE_PORT = 5750


def _gid(model=MODEL, gpus=(0,)):
    return placement.make_group_id("ASR", model, list(gpus))


def _request(headers, path="/v1/audio/transcriptions", method="POST"):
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


def _headers(model=MODEL, gpus=(0,), workers=1, mem=0,
             placement_id="plc_grp", request_id="req-grp",
             attempt_id="att-grp"):
    return {
        "X-Aster-Placement-Id": placement_id,
        "X-Aster-Request-Id": request_id,
        "X-Aster-Attempt-Id": attempt_id,
        "X-Aster-Model": model,
        "X-Aster-Group-Id": _gid(model, gpus),
        "X-Aster-Gpus": json.dumps(list(gpus)),
        "X-Aster-Workers": str(workers),
        "X-Aster-Mem-Budget-Mb": str(mem),
    }


def _configure(monkeypatch, gpus=(0, 1), workers_map=None, workers=1,
               cards=1, enabled=True, model=MODEL):
    if workers_map is None:
        workers_map = {str(g): workers for g in gpus}
    asr_models = dict(imagehub._settings.get("asr_models") or {})
    asr_models[model] = {
        "enabled": enabled, "gpus": list(gpus), "workers": workers,
        "cards": cards,
        "workers_map": {str(k): int(v) for k, v in workers_map.items()},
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
            if not isinstance(item, dict):
                continue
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


def _wait_until(pred, timeout=4.0):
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


_REAL_START_RENEWER = imagehub._asr_group_start_renewer
_REAL_START_RELEASE_RETRY = imagehub._asr_group_start_release_retry


def _use_real_threads(monkeypatch):
    monkeypatch.setattr(imagehub, "_asr_group_start_renewer",
                        _REAL_START_RENEWER)
    monkeypatch.setattr(imagehub, "_asr_group_start_release_retry",
                        _REAL_START_RELEASE_RETRY)


class _Center:
    def __init__(self, lease_for=None):
        self.lease_for = lease_for or (
            lambda p: "lease-" + "-".join(map(str, p["gpus"])))
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, path, payload, timeout=30):
        with self.lock:
            self.calls.append((path, copy.deepcopy(payload)))
        if path.endswith("/acquire"):
            raise AssertionError("must not acquire(default)")
        if path.endswith("/adopt"):
            return {
                "ok": True, "lease_id": self.lease_for(payload), "epoch": 1,
                "server_id": "srv-asr", "domain": "ASR",
                "model": payload["model"],
                "group_id": payload["group_id"],
                "gpus": list(payload["gpus"]),
                "workers": payload["workers"],
                "mem_budget_mb": payload["mem_budget_mb"],
                "expires_at": time.time() + 1800,
            }
        if path.endswith("/release") or path.endswith("/renew"):
            return {"ok": True}
        raise AssertionError(path)

    def paths(self):
        with self.lock:
            return [p for p, _ in self.calls]

    def releases(self):
        with self.lock:
            return [copy.deepcopy(b) for p, b in self.calls
                    if p.endswith("/release")]


def _patch_center(monkeypatch, center):
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)


class _FakeHeaders:
    def __init__(self, ctype="application/json"):
        self.ctype = ctype

    def get_content_type(self):
        return self.ctype


class _HttpResp:
    def __init__(self, status=200, body=b"{}", ctype="application/json"):
        self.status = status
        self.code = status
        self._body = body if isinstance(body, bytes) else body.encode()
        self.headers = _FakeHeaders(ctype)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def getcode(self):
        return self.code

    def read(self, n=-1):
        if n is None or n < 0:
            out, self._body = self._body, b""
            return out
        out, self._body = self._body[:n], self._body[n:]
        return out


class _FakeGateway:
    """模拟 ASR 网关（/api/load、/api/unload、转写、/api/models、detail、queue）。"""

    def __init__(self):
        self.calls = []
        self.workers = {}   # port -> {model,gpus,alive,loaded,active}
        self.known_groups = {}   # (model,gid)->{gpus,workers,ports}
        self.known_ports = {}    # (model,port)->gpus
        self.group_waiting = {}  # (model,gid)->(waiting,oldest)
        self.lease_hook = None
        self.barrier = None
        self.fail_unload_times = 0
        self.lock = threading.Lock()

    def _layout(self, model):
        row = ((imagehub._settings.get("asr_models") or {}).get(model) or {})
        wm = row.get("workers_map") or {}
        gpus = [int(g) for g in (row.get("gpus") or [])]
        workers = int(row.get("workers") or 1)
        if not wm:
            wm = {str(g): workers for g in gpus}
        out = []
        for k in sorted(wm, key=lambda x: int(x)):
            g = int(k)
            n = int(wm[k])
            for _ in range(n):
                out.append({"port": BASE_PORT + len(out), "gpus": [g],
                            "model": model})
        return out

    def _ensure_worker(self, model, port, gpus):
        self.workers.setdefault(port, {
            "port": port, "model": model, "gpus": list(gpus),
            "alive": False, "loaded": False, "active": 0})

    def _ports_for_group(self, model, gpus, workers):
        lay = self._layout(model)
        gset = set(gpus)
        sel = [w for w in lay if set(w["gpus"]) <= gset]
        if len(sel) != workers:
            return []
        return [w["port"] for w in sel]

    def _worker_specs_for(self, model):
        specs = {}
        for w in self._layout(model):
            specs[int(w["port"])] = list(w["gpus"])
        for (m, port), gs in self.known_ports.items():
            if m == model:
                specs.setdefault(int(port), list(gs))
        for (m, gid), ent in self.known_groups.items():
            if m != model:
                continue
            for port in ent.get("ports") or []:
                specs.setdefault(int(port), [])
        return specs

    def _remember_group(self, model, gid, gpus, workers, ports):
        self.known_groups[(model, gid)] = {
            "model": model, "group_id": gid, "gpus": list(gpus),
            "workers": int(workers), "ports": list(ports)}
        for lay in self._layout(model):
            if int(lay["port"]) in ports:
                self.known_ports[(model, int(lay["port"]))] = list(lay["gpus"])
        for (m, port), gs in list(self.known_ports.items()):
            if m == model and port in ports:
                pass

    def _groups_for(self, model):
        cfg = {
            "enabled": True,
            "domains": {"ASR": {"enabled": True,
                                "models": imagehub._settings.get("asr_models") or {}}},
        }
        return placement.group_candidates(cfg, "ASR", model, None)

    def _all_layout(self):
        out = []
        for m in (imagehub._settings.get("asr_models") or {}):
            for w in self._layout(m):
                self._ensure_worker(m, w["port"], w["gpus"])
                out.append(self.workers[w["port"]])
        return out

    def _headers_dict(self, rq):
        out = {}
        try:
            items = rq.header_items()
        except Exception:
            items = []
        for k, v in items:
            out[str(k).lower()] = str(v)
        return out

    def handle(self, method, url, headers, body):
        hdr = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
        path = url.split("127.0.0.1:5577", 1)[-1]
        with self.lock:
            self.calls.append({"method": method, "path": path,
                               "headers": dict(hdr),
                               "body": body})
        if method == "GET" and path == "/api/models":
            models = {}
            self._all_layout()
            all_models = set(imagehub._settings.get("asr_models") or {})
            all_models.update(m for (m, _k) in self.known_groups)
            for m in all_models:
                specs = self._worker_specs_for(m)
                mw = []
                for port in sorted(specs):
                    self._ensure_worker(m, port, specs[port])
                    mw.append(self.workers[port])
                models[m] = {
                    "available": True, "configured": len(mw),
                    "running": sum(1 for w in mw if w["alive"]),
                    "loaded": sum(1 for w in mw if w["loaded"]),
                    "workers": [{"port": w["port"], "gpus": w["gpus"],
                                 "alive": w["alive"], "loaded": w["loaded"],
                                 "active": w["active"]} for w in mw],
                }
            return _HttpResp(200, json.dumps(
                {"ok": True, "models": models}).encode())
        if method == "GET" and path == "/api/status/detail":
            models = {}
            self._all_layout()
            all_models = set(imagehub._settings.get("asr_models") or {})
            all_models.update(m for (m, _k) in self.known_groups)
            for m in all_models:
                specs = self._worker_specs_for(m)
                loaded_items = []
                for port in sorted(specs):
                    self._ensure_worker(m, port, specs[port])
                    w = self.workers[port]
                    if w["loaded"]:
                        loaded_items.append({
                            "port": w["port"], "gpus": w["gpus"],
                            "active": w["active"], "mem": 1})
                models[m] = loaded_items
            return _HttpResp(200, json.dumps(
                {"ok": True, "models": models}).encode())
        if method == "GET" and path == "/api/queue":
            targets = {}
            groups = []
            seen = set()
            models_known = set(imagehub._settings.get("asr_models") or {})
            models_known.update(m for (m, _k) in self.known_groups)
            for m in models_known:
                targets[f"asr:{m}"] = {
                    "active": 0, "waiting": 0, "concurrency": 4,
                    "oldest_wait_s": 0.0}
                gs = list(self._groups_for(m))
                gids = {g["group_id"] for g in gs}
                for (mm, gid), ent in self.known_groups.items():
                    if mm == m and gid not in gids:
                        gs.append({"model": m, "group_id": gid,
                                   "gpus": ent["gpus"],
                                   "workers": ent["workers"]})
                for g in gs:
                    gid = g["group_id"]
                    if (m, gid) in seen:
                        continue
                    seen.add((m, gid))
                    waiting, oldest = self.group_waiting.get((m, gid),
                                                             (0, 0.0))
                    groups.append({
                        "model": m, "group_id": gid,
                        "gpus": list(g["gpus"]), "workers": g["workers"],
                        "active": 0, "waiting": waiting,
                        "oldest_wait_s": oldest,
                    })
            return _HttpResp(200, json.dumps({
                "current": None, "hot": None, "waiting": 0, "limit": 500,
                "debounce_ms": 0, "targets": targets, "loading": {},
                "loading_total": 0, "groups": groups}).encode())
        if method == "POST" and path == "/api/load":
            obj = json.loads((body or b"{}").decode())
            model = obj.get("model") or ""
            gpus = [int(x) for x in (hdr.get("x-asr-gpus") or "").split(",") if x]
            workers = int(hdr.get("x-asr-workers") or 0)
            ports = self._ports_for_group(model, gpus, workers)
            if not ports:
                return _HttpResp(400, b'{"detail":"bad group"}')
            with self.lock:
                for lay in self._layout(model):
                    self._ensure_worker(model, lay["port"], lay["gpus"])
                for p in ports:
                    self.workers[p]["alive"] = True
                    self.workers[p]["loaded"] = True
                self._remember_group(model, hdr.get("x-asr-group-id") or "",
                                     gpus, workers, ports)
            return _HttpResp(200, b'{"ok":true}')
        if method == "POST" and path == "/api/unload":
            if self.fail_unload_times > 0:
                self.fail_unload_times -= 1
                return _HttpResp(409, b'{"detail":"busy"}')
            obj = json.loads((body or b"{}").decode())
            if obj.get("group_id") or hdr.get("x-asr-group-id"):
                model = obj.get("model") or hdr.get("x-asr-model") or ""
                gid = obj.get("group_id") or hdr.get("x-asr-group-id") or ""
                gpus = obj.get("gpus") or [
                    int(x) for x in (hdr.get("x-asr-gpus") or "").split(",")
                    if x]
                workers = int(obj.get("workers")
                              or hdr.get("x-asr-workers") or 0)
                ports = self._ports_for_group(model, gpus, workers)
                if not ports and (model, gid) in self.known_groups:
                    ports = list(self.known_groups[(model, gid)]["ports"])
                with self.lock:
                    for p in ports:
                        if p in self.workers:
                            self.workers[p]["alive"] = False
                            self.workers[p]["loaded"] = False
                            self.workers[p]["active"] = 0
                return _HttpResp(200, b'{"ok":true}')
            # legacy global unload
            with self.lock:
                for w in self.workers.values():
                    w["alive"] = False
                    w["loaded"] = False
                    w["active"] = 0
            return _HttpResp(200, b'{"ok":true}')
        if method == "POST" and path == "/v1/audio/transcriptions":
            model = "qwen3-asr-1.7b"
            # parse simple multipart model field
            raw = body or b""
            m = mock.MagicMock()
            # 记录进入转写时该组 users 引用
            if self.lease_hook is not None:
                try:
                    self.lease_hook(hdr)
                except Exception:
                    pass
            if self.barrier is not None:
                self.barrier.wait(timeout=5)
            return _HttpResp(200, b'{"text":"hi","duration":1.0}',
                             "application/json")
        if path == "/health":
            return _HttpResp(200, b'{"ok":true}')
        return _HttpResp(404, b'{"detail":"not found"}')

    def dispatch_urllib(self, rq, timeout=None):
        method = rq.get_method()
        url = rq.full_url
        hdr = self._headers_dict(rq)
        body = rq.data
        resp = self.handle(method, url, hdr, body)
        if resp.status >= 400:
            raise urllib.error.HTTPError(url, resp.status, "err", {},
                                         None)
        return resp

    def open(self, rq, timeout=None):
        return self.dispatch_urllib(rq, timeout=timeout)


@pytest.fixture(autouse=True)
def env(monkeypatch):
    old_role = imagehub.APP_ROLE
    old_settings = copy.deepcopy(imagehub._settings)
    old_cfg = copy.deepcopy(getattr(imagehub, "_CLUSTER_CFG", {}))
    old_groups = copy.deepcopy(getattr(imagehub, "_ASR_GROUPS", {}))
    old_threads = dict(getattr(imagehub, "_ASR_GROUP_THREADS", {}) or {})
    old_stop = dict(getattr(imagehub, "_ASR_GROUP_STOP", {}) or {})
    old_active = imagehub._asr_active
    old_gpu_active = dict(getattr(imagehub, "_asr_gpu_active", {}) or {})
    old_active_unknown = getattr(imagehub, "_asr_active_unknown", 0)
    old_key = imagehub.ASR_GATEWAY_KEY
    _shutdown_threads()
    imagehub.APP_ROLE = "node"
    imagehub.ASR_GATEWAY_KEY = ""
    imagehub.NODE_TOKEN = ""
    if hasattr(imagehub, "_CLUSTER_CFG"):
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
    imagehub._asr_gpu_active = {}
    imagehub._asr_active_unknown = 0
    monkeypatch.setattr(imagehub, "_asr_group_start_renewer",
                        lambda entry=None: None)
    monkeypatch.setattr(imagehub, "_asr_group_start_release_retry",
                        lambda entry=None: None)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    monkeypatch.setattr(imagehub, "_cluster_cfg_cache_save",
                        lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "_node_legacy_placement_blocked",
                        lambda domain: False)
    # 默认不进入真实图像互斥
    monkeypatch.setattr(imagehub, "_image_busy", lambda gpus=None: False)
    monkeypatch.setattr(imagehub, "_image_release_for_asr",
                        lambda gpus=None: None)
    monkeypatch.setattr(imagehub, "_wait_image_idle",
                        lambda timeout, gpus=None: True)
    monkeypatch.setattr(imagehub, "_arbiter_acquire", lambda t: True)
    monkeypatch.setattr(imagehub, "_arbiter_release", lambda: None)
    yield
    _shutdown_threads()
    imagehub.APP_ROLE = old_role
    imagehub.ASR_GATEWAY_KEY = old_key
    imagehub._settings.clear()
    imagehub._settings.update(old_settings)
    if hasattr(imagehub, "_CLUSTER_CFG"):
        imagehub._CLUSTER_CFG.clear()
        imagehub._CLUSTER_CFG.update(old_cfg)
    imagehub._asr_active = old_active
    imagehub._asr_gpu_active = old_gpu_active
    imagehub._asr_active_unknown = old_active_unknown
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS.clear()
        imagehub._ASR_GROUPS.update(old_groups)
        imagehub._ASR_GROUP_THREADS.clear()
        imagehub._ASR_GROUP_THREADS.update(old_threads)
        imagehub._ASR_GROUP_STOP.clear()
        imagehub._ASR_GROUP_STOP.update(old_stop)


def _wire_gateway(monkeypatch, gw):
    monkeypatch.setattr(imagehub.urllib.request, "urlopen",
                        lambda rq, timeout=None: gw.dispatch_urllib(rq, timeout))
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", gw)


# ---------------------------------------------------------------------------
# 绑定形状：接受单卡组、拒绝非匹配
# ---------------------------------------------------------------------------

def test_binding_accepts_single_card_groups_and_rejects_mismatch(monkeypatch):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 1, "1": 2},
               workers=2, cards=1)
    center = _Center()
    _patch_center(monkeypatch, center)
    ctx0 = imagehub._asr_adopt_placement(
        _request(_headers(gpus=(0,), workers=1, placement_id="plc_g0")),
        MODEL)
    assert ctx0["gpus"] == [0] and ctx0["workers"] == 1
    ctx1 = imagehub._asr_adopt_placement(
        _request(_headers(gpus=(1,), workers=2, placement_id="plc_g1")),
        MODEL)
    assert ctx1["gpus"] == [1] and ctx1["workers"] == 2
    assert len(center.paths()) == 2
    imagehub._asr_group_release_ref(ctx0["lease_id"])
    imagehub._asr_group_release_ref(ctx1["lease_id"])
    # 非匹配形状（多卡组/错误 worker 数）adopt 前 not_admitted 400 且不调用中心
    before = len(center.calls)
    for hdr in (
            _headers(gpus=(0, 1), workers=3, placement_id="plc_bad_multi"),
            _headers(gpus=(1,), workers=1, placement_id="plc_bad_w1"),
            _headers(model="paraformer-zh", gpus=(0,), workers=1,
                     placement_id="plc_bad_model")):
        with pytest.raises(imagehub._TTSNotAdmitted) as ei:
            imagehub._asr_adopt_placement(
                _request(hdr), hdr["X-Aster-Model"])
        assert ei.value.status_code == 400
    assert len(center.calls) == before


# ---------------------------------------------------------------------------
# adopt -> 组加载 -> 组头转写 -> 完成只停本组卡并释放
# ---------------------------------------------------------------------------

def test_endpoint_adopt_group_load_transcribe_headers_and_release(monkeypatch):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 2, "1": 2},
               workers=2, cards=1)
    gw = _FakeGateway()
    _wire_gateway(monkeypatch, gw)
    center = _Center(lambda p: "lease-g0")
    _patch_center(monkeypatch, center)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setitem(imagehub._settings, "api_store",
                        {"image": True, "video": True, "voice": True,
                         "asr": False})
    _use_real_threads(monkeypatch)
    seen_users = []
    gw.lease_hook = lambda hdr: seen_users.append(
        (imagehub._asr_group_snapshot("lease-g0") or {}).get("users"))
    c = TestClient(imagehub.app)
    hdr = _headers(gpus=(0,), workers=2, placement_id="plc_ep_grp")
    # 客户端伪造同名组头，BFF 必须忽略，只按 adopt 的组形状下发
    hdr.update({"X-Asr-Gpus": "1", "X-Asr-Workers": "9",
                "X-Asr-Group-Id": _gid(MODEL, (1,))})
    r = c.post("/v1/audio/transcriptions", headers=hdr,
               data={"model": MODEL, "language": "auto",
                     "response_format": "json"},
               files={"file": ("a.wav", b"RIFF", "audio/wav")})
    assert r.status_code == 200, r.text
    assert r.json() == {"text": "hi", "duration": 1.0}
    # 转写期间组 users 引用保持 >0
    assert seen_users == [1]
    paths = [x["path"] for x in gw.calls]
    assert "/api/load" in paths and "/v1/audio/transcriptions" in paths
    assert paths.index("/api/load") < paths.index("/v1/audio/transcriptions")
    for call in gw.calls:
        if call["path"] in ("/api/load", "/v1/audio/transcriptions"):
            h = call["headers"]
            assert h.get("x-asr-group-id") == _gid(MODEL, (0,))
            assert h.get("x-asr-model") == MODEL
            assert h.get("x-asr-gpus") == "0"
            assert h.get("x-asr-workers") == "2"
    # 完成释放：只卸载/停本组卡（GPU0 端口），不碰 GPU1 端口
    assert _wait_until(
        lambda: "/api/cluster/lease/release" in center.paths(), 4.0)
    unload_calls = [x for x in gw.calls if x["path"] == "/api/unload"]
    assert len(unload_calls) == 1
    uh = unload_calls[0]["headers"]
    assert uh.get("x-asr-gpus") == "0"
    assert uh.get("x-asr-workers") == "2"
    assert uh.get("x-asr-group-id") == _gid(MODEL, (0,))
    body = json.loads(unload_calls[0]["body"].decode())
    assert body["gpus"] == [0] and body["workers"] == 2
    assert gw.workers[5750]["loaded"] is False
    assert gw.workers[5751]["loaded"] is False
    assert gw.workers[5752]["alive"] is False
    assert gw.workers[5753]["alive"] is False
    assert center.releases() == [{"lease_id": "lease-g0", "epoch": 1,
                                 "domain": "ASR"}]
    assert _wait_until(
        lambda: imagehub._asr_group_snapshot("lease-g0") is None, 3.0)


# ---------------------------------------------------------------------------
# 两组并发：各自 users/组头/释放互不影响
# ---------------------------------------------------------------------------

def test_two_groups_concurrent_release_isolated_and_heartbeat_active(
        monkeypatch):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 1, "1": 1},
               workers=1, cards=1)
    gw = _FakeGateway()
    _wire_gateway(monkeypatch, gw)
    center = _Center()
    _patch_center(monkeypatch, center)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
    monkeypatch.setitem(imagehub._settings, "api_store",
                        {"image": True, "video": True, "voice": True,
                         "asr": False})
    _use_real_threads(monkeypatch)
    ctx0 = imagehub._asr_adopt_placement(
        _request(_headers(gpus=(0,), workers=1, placement_id="plc_c0")),
        MODEL)
    ctx1 = imagehub._asr_adopt_placement(
        _request(_headers(gpus=(1,), workers=1, placement_id="plc_c1")),
        MODEL)
    assert ctx0["lease_id"] == "lease-0" and ctx1["lease_id"] == "lease-1"
    # 网关先加载两组（经 BFF 组加载路径），模拟两组同时在线
    for ctx in (ctx0, ctx1):
        with imagehub._asr_resource_session(gpus=ctx["gpus"]):
            imagehub._asr_gateway_load_group(ctx)
    # 两组各自 workers 已加载；构造组级 active（detail）与队列等待
    gw.workers[5750]["active"] = 1   # GPU0 组
    gw.workers[5751]["active"] = 2   # GPU1 组
    gw.group_waiting[(_gid(MODEL, (0,)))] = (1, 0.5)
    gw.group_waiting[(_gid(MODEL, (1,)))] = (0, 0.0)
    snap = {
        "current": None, "hot": None, "waiting": 1, "limit": 500,
        "debounce_ms": 0,
        "targets": {f"asr:{MODEL}": {
            "active": 2, "waiting": 1, "concurrency": 2,
            "oldest_wait_s": 0.5}},
        "loading": {}, "loading_total": 0,
        "groups": [
            {"model": MODEL, "group_id": _gid(MODEL, (0,)),
             "gpus": [0], "workers": 1, "active": 1, "waiting": 1,
             "oldest_wait_s": 0.5},
            {"model": MODEL, "group_id": _gid(MODEL, (1,)),
             "gpus": [1], "workers": 1, "active": 1, "waiting": 0,
             "oldest_wait_s": 0.0},
        ],
    }
    models_snap = json.loads(gw.handle(
        "GET", imagehub.ASR_GATEWAY_URL + "/api/models", {}, b"{}").read())
    detail_snap = json.loads(gw.handle(
        "GET", imagehub.ASR_GATEWAY_URL + "/api/status/detail", {},
        b"{}").read())
    entries = imagehub._node_obs_asr_models(
        queue_snap=snap, gateway_models=models_snap,
        gateway_detail=detail_snap)
    by_gid = {e["group_id"]: e for e in entries}
    e0 = by_gid[_gid(MODEL, (0,))]
    e1 = by_gid[_gid(MODEL, (1,))]
    assert e0["active"] == 1 and e1["active"] == 2
    assert e0["queue"] == 1 and e0["oldest_wait_s"] == 0.5
    assert e1["queue"] == 0 and e1["oldest_wait_s"] == 0.0
    assert e0["loaded"] and e1["loaded"]
    assert e0["actual_gpus"] == [0] and e1["actual_gpus"] == [1]
    assert e0["available"] and e1["available"]
    # 组0 release_ref -> users 0 走释放；组1 仍 users=1 保持运行
    imagehub._asr_group_release_ref("lease-0")
    assert _wait_until(
        lambda: any(r.get("lease_id") == "lease-0"
                    for r in center.releases()), 4.0)
    rel0 = [r for r in center.releases()
            if r.get("lease_id") == "lease-0"]
    assert len(rel0) == 1
    assert imagehub._asr_group_snapshot("lease-1") is not None
    assert imagehub._asr_group_snapshot("lease-1")["users"] == 1
    assert gw.workers[5751]["loaded"] is True
    # 组0 只卸载 GPU0 端口；组1 的 GPU1 端口从未被组卸载
    unloads = [x for x in gw.calls if x["path"] == "/api/unload"]
    assert len(unloads) == 1 and unloads[0]["headers"]["x-asr-gpus"] == "0"
    assert gw.workers[5750]["loaded"] is False
    # 释放组0 的核验不应阻挡组1 仍 loaded/alive（上面已成功 release）
    # 组1 随后自行释放
    imagehub._asr_group_release_ref("lease-1")
    assert _wait_until(
        lambda: any(r.get("lease_id") == "lease-1"
                    for r in center.releases()), 4.0)


# ---------------------------------------------------------------------------
# 释放核验 fail-closed（组卡口径）与重试
# ---------------------------------------------------------------------------

def test_group_release_verified_fail_closed_group_scoped(monkeypatch):
    entry = {"id": "lease-v", "epoch": 1, "model": MODEL,
             "group_id": _gid(MODEL, (0,)), "gpus": [0],
             "workers": 1, "orphan_only": False}
    state = {"queue": True, "models": True, "detail": True,
             "apps": [], "worker_alive": False, "detail_loaded": False,
             "other_active": False}

    def qsnap(timeout=2.0):
        if state["queue"] is True:
            return {
                "targets": {f"asr:{MODEL}": {
                    "active": 0, "waiting": 0, "oldest_wait_s": 0.0}},
                "loading": {}, "loading_total": 0,
                "groups": [
                    {"model": MODEL, "group_id": _gid(MODEL, (0,)),
                     "gpus": [0], "workers": 1,
                     "active": 0, "waiting": 0, "oldest_wait_s": 0.0},
                    {"model": MODEL, "group_id": _gid(MODEL, (1,)),
                     "gpus": [1], "workers": 1,
                     "active": 1 if state["other_active"] else 0,
                     "waiting": 0, "oldest_wait_s": 0.0},
                ]}
        return state["queue"]

    def msnap(timeout=2.0):
        if state["models"] is True:
            return {"ok": True, "models": {MODEL: {
                "available": True, "configured": 2, "running": 0,
                "loaded": 0, "workers": [
                    {"port": 5750, "gpus": [0],
                     "alive": state["worker_alive"]},
                    {"port": 5751, "gpus": [1], "alive": True}]}}}
        return state["models"]

    def dsnap(timeout=2.0):
        if state["detail"] is True:
            loaded = []
            if state["detail_loaded"]:
                loaded.append({"port": 5750, "gpus": [0], "active": 0,
                               "mem": 1})
            loaded.append({"port": 5751, "gpus": [1], "active": 0,
                           "mem": 1})
            return {"ok": True, "models": {MODEL: loaded}}
        return state["detail"]

    monkeypatch.setattr(imagehub, "_asr_queue_snapshot", qsnap)
    monkeypatch.setattr(imagehub, "_asr_gateway_models_snapshot", msnap)
    monkeypatch.setattr(imagehub, "_asr_gateway_detail_snapshot", dsnap)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: state["apps"])
    assert imagehub._asr_group_release_verified(entry) is True
    # 其它组 active/worker alive/loaded 不影响本组释放
    state["other_active"] = True
    assert imagehub._asr_group_release_verified(entry) is True
    state["other_active"] = False
    # 本组队列 active/waiting 非 0 -> 拒绝
    state["queue"] = {
        "targets": {f"asr:{MODEL}": {
            "active": 0, "waiting": 0, "oldest_wait_s": 0.0}},
        "loading": {}, "loading_total": 0,
        "groups": [{"model": MODEL, "group_id": _gid(MODEL, (0,)),
                    "gpus": [0], "workers": 1,
                    "active": 1, "waiting": 0, "oldest_wait_s": 0.0}]}
    assert imagehub._asr_group_release_verified(entry) is False
    state["queue"] = True
    # 队列缺 groups / 本组缺测 -> 拒绝
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                        lambda timeout=2.0: {"targets": {},
                                             "loading_total": 0})
    assert imagehub._asr_group_release_verified(entry) is False
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot", qsnap)
    # 网关 models/detail 缺测 -> 拒绝
    state["models"] = None
    assert imagehub._asr_group_release_verified(entry) is False
    state["models"] = True
    state["detail"] = None
    assert imagehub._asr_group_release_verified(entry) is False
    state["detail"] = True
    # 本组卡仍有存活/加载 worker -> 拒绝
    state["worker_alive"] = True
    assert imagehub._asr_group_release_verified(entry) is False
    state["worker_alive"] = False
    state["detail_loaded"] = True
    assert imagehub._asr_group_release_verified(entry) is False
    state["detail_loaded"] = False
    # 本组卡有计算进程/nvidia-smi 不可用 -> 拒绝；其它卡进程不阻塞
    state["apps"] = [(1, 1)]
    assert imagehub._asr_group_release_verified(entry) is True
    state["apps"] = [(2, 0)]
    assert imagehub._asr_group_release_verified(entry) is False
    state["apps"] = None
    assert imagehub._asr_group_release_verified(entry) is False
    state["apps"] = []


def test_group_release_retries_real_background_after_unload_failure(
        monkeypatch):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 1, "1": 1},
               workers=1, cards=1)
    gw = _FakeGateway()
    gw.fail_unload_times = 1
    _wire_gateway(monkeypatch, gw)
    center = _Center()
    _patch_center(monkeypatch, center)
    _use_real_threads(monkeypatch)
    monkeypatch.setattr(imagehub, "_asr_group_release_retry_delay_s",
                        lambda _n: 0.02)
    ctx = imagehub._asr_adopt_placement(
        _request(_headers(gpus=(0,), workers=1, placement_id="plc_retry")),
        MODEL)
    assert ctx["lease_id"] == "lease-0"
    with imagehub._asr_resource_session(gpus=[0]):
        imagehub._asr_gateway_load_group(ctx)
    assert gw.workers[5750]["loaded"] is True
    imagehub._asr_group_release_ref("lease-0")
    # 第一次组卸载返回 409 -> 释放失败并重试；随后成功卸载核验 release
    assert _wait_until(
        lambda: any(r.get("lease_id") == "lease-0"
                    for r in center.releases()), 4.0)
    assert _wait_until(
        lambda: imagehub._asr_group_snapshot("lease-0") is None, 3.0)
    assert gw.workers[5750]["loaded"] is False
    assert gw.workers[5751]["loaded"] is False
    unloads = [c for c in gw.calls if c["path"] == "/api/unload"]
    assert len(unloads) >= 2      # 首次 409 失败后真实重试组卸载成功
    assert all(c["headers"].get("x-asr-gpus") == "0" for c in unloads)


# ---------------------------------------------------------------------------
# 审查 fix round 1：C1 配置变化旧组释放、I6/I10 卸载预检、I9 loading 守卫、I7 重放
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["disabled", "deleted", "gpu_removed"])
def test_group_release_succeeds_after_config_change(monkeypatch, mode):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 1, "1": 1},
               workers=1, cards=1)
    gw = _FakeGateway()
    _wire_gateway(monkeypatch, gw)
    center = _Center(lambda p: "lease-old")
    _patch_center(monkeypatch, center)
    _use_real_threads(monkeypatch)
    monkeypatch.setattr(imagehub, "_asr_group_release_retry_delay_s",
                        lambda _n: 0.02)
    ctx = imagehub._asr_adopt_placement(
        _request(_headers(gpus=(0,), workers=1, placement_id="plc_cfg")),
        MODEL)
    with imagehub._asr_resource_session(gpus=[0]):
        imagehub._asr_gateway_load_group(ctx)
    assert gw.workers[5750]["loaded"] is True
    # 形状变化：禁用模型 / 删除模型行 / 移除该 GPU
    asr_models = dict(imagehub._settings.get("asr_models") or {})
    row = dict(asr_models[MODEL])
    if mode == "disabled":
        row["enabled"] = False
        asr_models[MODEL] = row
    elif mode == "deleted":
        asr_models.pop(MODEL, None)
    else:
        row["gpus"] = [1]
        row["workers_map"] = {"1": 1}
        asr_models[MODEL] = row
    monkeypatch.setitem(imagehub._settings, "asr_models", asr_models)
    imagehub._asr_group_release_ref("lease-old")
    assert _wait_until(
        lambda: any(r.get("lease_id") == "lease-old"
                    for r in center.releases()), 4.0)
    assert _wait_until(
        lambda: imagehub._asr_group_snapshot("lease-old") is None, 3.0)
    assert gw.workers[5750]["loaded"] is False
    assert gw.workers[5750]["alive"] is False
    unloads = [c for c in gw.calls if c["path"] == "/api/unload"]
    assert unloads and unloads[0]["headers"].get("x-asr-gpus") == "0"


def test_group_queue_idle_loading_guard_and_missing_group_targets(monkeypatch):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 1, "1": 1},
               workers=1)
    entry = {"id": "l", "epoch": 1, "model": MODEL,
             "group_id": _gid(MODEL, (0,)), "gpus": [0], "workers": 1,
             "orphan_only": False}

    def snap(groups=None, lt=0, loading=None, targets=None):
        return {
            "targets": targets if targets is not None else {
                f"asr:{MODEL}": {"active": 0, "waiting": 0,
                                 "oldest_wait_s": 0.0}},
            "loading": {} if loading is None else loading,
            "loading_total": lt,
            "groups": groups if groups is not None else [
                {"model": MODEL, "group_id": _gid(MODEL, (0,)),
                 "gpus": [0], "workers": 1, "active": 0, "waiting": 0,
                 "oldest_wait_s": 0.0}],
        }

    assert imagehub._asr_group_queue_idle(entry, snap()) is True
    # I9 loading_total 非零 / 非整 / 缺失 / loading 本模型 pending -> False
    assert imagehub._asr_group_queue_idle(entry, snap(lt=1)) is False
    assert imagehub._asr_group_queue_idle(entry, snap(lt=True)) is False
    assert imagehub._asr_group_queue_idle(entry, snap(lt="0")) is False
    s_missing_lt = snap()
    s_missing_lt.pop("loading_total")
    assert imagehub._asr_group_queue_idle(entry, s_missing_lt) is False
    assert imagehub._asr_group_queue_idle(
        entry, snap(loading={MODEL: 1})) is False
    # 组不在 groups[]（禁用/移除 GPU/旧组）：顶层 targets 必须全 0
    assert imagehub._asr_group_queue_idle(entry, snap(groups=[])) is True
    assert imagehub._asr_group_queue_idle(
        entry, snap(groups=[], targets={
            f"asr:{MODEL}": {"active": 1, "waiting": 0,
                             "oldest_wait_s": 0.0}})) is False
    assert imagehub._asr_group_queue_idle(
        entry, snap(groups=[], targets={
            f"asr:{MODEL}": {"active": 0, "waiting": 2,
                             "oldest_wait_s": 1.0}})) is False
    # 组存在且 idle，其它组 active 不影响本组
    other = {"model": MODEL, "group_id": _gid(MODEL, (1,)),
             "gpus": [1], "workers": 1, "active": 1, "waiting": 1,
             "oldest_wait_s": 0.5}
    assert imagehub._asr_group_queue_idle(
        entry, snap(groups=snap()["groups"] + [other])) is True


def test_orphan_unload_never_stops_main_group_and_prechecks(monkeypatch):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 1, "1": 1},
               workers=1)
    meta = {"placement_id": "plc-main", "model": MODEL,
            "group_id": _gid(MODEL, (0,)), "gpus": [0],
            "workers": 1, "mem_budget_mb": 0}
    with imagehub._ASR_GROUPS_LOCK:
        main = imagehub._asr_group_new_entry_locked(
            meta, "lease-main", 1, time.time() + 1800, users=1)
        orphan = imagehub._asr_group_new_orphan_locked(
            dict(meta, placement_id="plc-orph"), "lease-orph", 1,
            time.time() + 1800)
    calls = []
    monkeypatch.setattr(imagehub, "_asr_gateway_unload_group",
                        lambda entry, timeout=120: calls.append(
                            entry.get("id")) or True)
    monkeypatch.setattr(imagehub, "_asr_gateway_unload",
                        lambda *a, **k: calls.append("global") or True)
    # orphan 与主条目同 model/group/gpus：不得调用组作用域卸载
    assert imagehub._asr_group_try_unload_group(orphan) is False
    assert calls == []
    assert imagehub._asr_group_snapshot("lease-main")["users"] == 1
    # I10：目标 GPU 有 BFF 在途（含 legacy unknown）或其它组 users>0 -> 不卸载
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS.pop("lease-main", None)
        imagehub._ASR_GROUPS.pop("lease-orph", None)
    entry = {"id": "lease-x", "epoch": 1, "model": MODEL,
             "group_id": _gid(MODEL, (0,)), "gpus": [0], "workers": 1,
             "orphan_only": False, "users": 0}
    calls.clear()
    imagehub._asr_active_inc([0])
    try:
        assert imagehub._asr_group_try_unload_group(entry) is False
        assert calls == []
    finally:
        imagehub._asr_active_dec([0])
    calls.clear()
    imagehub._asr_active_inc(None)   # legacy unknown 占卡
    try:
        assert imagehub._asr_group_try_unload_group(entry) is False
        assert calls == []
    finally:
        imagehub._asr_active_dec(None)
    # 其它账本组在同 GPU users>0 -> 不卸载
    meta2 = dict(meta, placement_id="plc-other")
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._asr_group_new_entry_locked(
            meta2, "lease-other", 1, time.time() + 1800, users=1)
    calls.clear()
    assert imagehub._asr_group_try_unload_group(entry) is False
    assert calls == []
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS.pop("lease-other", None)
    # 全部预检通过才调用组作用域卸载
    assert imagehub._asr_group_try_unload_group(entry) is True
    assert calls == ["lease-x"]


def test_release_window_readopt_rescue_heartbeat_and_sequential(monkeypatch):
    _configure(monkeypatch, gpus=(0, 1), workers_map={"0": 1, "1": 1},
               workers=1)
    gw = _FakeGateway()
    _wire_gateway(monkeypatch, gw)
    center = _Center(lambda p: "lease-seq")
    _patch_center(monkeypatch, center)
    # a) 释放窗口内（release retry no-op）心跳 available=false；再 adopt 同
    # lease/epoch 取消释放并恢复接单，不出现永久不可用
    ctx1 = imagehub._asr_adopt_placement(
        _request(_headers(gpus=(0,), workers=1, placement_id="plc_seq1")),
        MODEL)
    with imagehub._asr_resource_session(gpus=[0]):
        imagehub._asr_gateway_load_group(ctx1)
    imagehub._asr_group_release_ref("lease-seq")
    entry = imagehub._asr_group_snapshot("lease-seq")
    assert entry["releasing"] is True and entry["accepting"] is False
    qsnap = json.loads(gw.handle("GET", imagehub.ASR_GATEWAY_URL +
                                 "/api/queue", {}, b"{}").read())
    msnap = json.loads(gw.handle("GET", imagehub.ASR_GATEWAY_URL +
                                 "/api/models", {}, b"{}").read())
    dsnap = json.loads(gw.handle("GET", imagehub.ASR_GATEWAY_URL +
                                 "/api/status/detail", {}, b"{}").read())
    hb = imagehub._node_obs_asr_models(
        queue_snap=qsnap, gateway_models=msnap, gateway_detail=dsnap)
    g0 = [e for e in hb if e["group_id"] == _gid(MODEL, (0,))]
    assert g0 and g0[0]["available"] is False
    # 同 lease/epoch 再 adopt（中心仍 active）恢复
    ctx2 = imagehub._asr_adopt_placement(
        _request(_headers(gpus=(0,), workers=1, placement_id="plc_seq2")),
        MODEL)
    entry = imagehub._asr_group_snapshot("lease-seq")
    assert entry["accepting"] is True and entry["releasing"] is False
    assert entry["users"] == 1
    # b) 顺序释放后再次 adopt 新租约：真实后台释放完成后新租约成功并释放
    _use_real_threads(monkeypatch)
    monkeypatch.setattr(imagehub, "_asr_group_release_retry_delay_s",
                        lambda _n: 0.02)
    imagehub._asr_group_release_ref("lease-seq")
    assert _wait_until(
        lambda: any(r.get("lease_id") == "lease-seq"
                    for r in center.releases()), 4.0)
    assert _wait_until(
        lambda: imagehub._asr_group_snapshot("lease-seq") is None, 3.0)
    center.lease_for = lambda p: "lease-seq-2"
    ctx3 = imagehub._asr_adopt_placement(
        _request(_headers(gpus=(0,), workers=1, placement_id="plc_seq3")),
        MODEL)
    assert ctx3["lease_id"] == "lease-seq-2"
    with imagehub._asr_resource_session(gpus=[0]):
        imagehub._asr_gateway_load_group(ctx3)
    imagehub._asr_group_release_ref("lease-seq-2")
    assert _wait_until(
        lambda: any(r.get("lease_id") == "lease-seq-2"
                    for r in center.releases()), 4.0)
    assert _wait_until(
        lambda: imagehub._asr_group_snapshot("lease-seq-2") is None, 3.0)
