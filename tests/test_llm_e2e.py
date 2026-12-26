"""LLM 域端到端集成测试（Task 7）。

在一个进程里同时构造中心（TestClient + 放置管理器 + 租约账本）与节点
（llm_domain 生命周期 + 假 unit 原语 + 假本地 HTTP 服务当 unit）状态，
中间用一个假的 Agent 代理把中心转发的 ``/agent/proxy/5569/...`` 请求交给
节点兜底路由（``llm_adapter.api_llm_passthrough``）或节点内部 prepare 路由。

覆盖：
- 完整链路：服务器配置 LLM 模型 → 中心入口（X-Aster-Entry: llm）→ 放置 →
  转发头带 X-Aster-Model → 节点兜底路由 → 假 unit → 响应原样回客户端；
- 两台服务器配置同一模型：按状态优先级先落同一台，达到 work 数后轮到另一台；
- 同卡组互斥：LLM 活跃租约占卡 [0] 时 IMG 放置等待；LLM 空闲只退租后
  IMG 放置成功，节点 prepare 停掉 LLM unit；
- 没有任何 LLM 配置时入口请求 400/503，中心下发配置没有 LLM 键；
- 版本号 0.41.5 / 2026-12-26（0.41.0 LLM 域首发；0.41.1 卡数列；0.41.2 worker/并发/卡数语义；0.41.3 入口 apikey 可空 + unit apikey；0.41.4 LLM 模型别名/自动获取；0.41.5 修复自动获取路由导入）。
"""

import asyncio
import base64
import copy
import io
import json
import os
import tempfile
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from itsdangerous import TimestampSigner

TMP = tempfile.mkdtemp(prefix="imagehub-llm-e2e-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_FORWARD_SPOOL_MIN_FREE", "1073741824")

import app as imagehub  # noqa: E402
import llm_adapter  # noqa: E402
import llm_domain  # noqa: E402
import llm_schema  # noqa: E402
import placement  # noqa: E402
import placement_runtime  # noqa: E402

SESSION_COOKIE = "imagehub_session"
IDENTITY_KEY = "identity-test-key-0123456789abcdef-2026"
ADMIN_TOKEN = "llm-e2e-admin-token"
ENTRY = {"X-Aster-Entry": "llm"}
PG_ENV = ("IMAGEHUB_PG_HOST", "IMAGEHUB_PG_PORT", "IMAGEHUB_PG_USER",
          "IMAGEHUB_PG_PASSWORD", "IMAGEHUB_PG_DB", "IMAGEHUB_PG_SCHEMA",
          "IMAGEHUB_PG_DSN")


def _session_cookie(user):
    data = base64.b64encode(json.dumps({"user": user}).encode("utf-8"))
    return TimestampSigner(str(imagehub.SESSION_SECRET)).sign(data).decode()


def _clean_row(model, unit, gpus, port, concurrency=1, kind="vllm"):
    return llm_schema.clean_row(model, {
        "enabled": True, "unit": unit, "kind": kind,
        "gpus": list(gpus), "port": int(port),
        "concurrency": int(concurrency),
    }, list(gpus))


def _http_error(code, detail=""):
    return urllib.error.HTTPError(
        "https://center.test", int(code), str(detail), {},
        io.BytesIO(str(detail).encode("utf-8")))


# ==================== 假 unit（真实本地 HTTP 服务） ====================


class _UnitServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _UnitHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state = None

    def log_message(self, *args):
        return

    def do_GET(self):
        return self.do_POST()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length > 0 else b""
        st = self.state
        with st["lock"]:
            st["requests"].append({
                "method": self.command,
                "path": self.path,
                "headers": [(k, v) for k, v in self.headers.items()],
                "body": body,
            })
            st["order"].append(st["label"])
        payload = json.dumps({"ok": True, "unit": st["label"]}).encode()
        self.send_response(201)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Upstream", "yes")
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()


class _NodeHttpResponse:
    """把节点侧 Starlette 响应适配成 urllib 响应形状。"""

    def __init__(self, status, headers, body):
        self.status = int(status)
        self.headers = dict(headers)
        self._body = bytes(body)
        self._pos = 0

    def read(self, n=-1):
        if n is None or n < 0:
            data = self._body[self._pos:]
            self._pos = len(self._body)
            return data
        data = self._body[self._pos:self._pos + int(n)]
        self._pos += len(data)
        return data

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


async def _collect_stream(resp):
    chunks = []
    async for chunk in resp.body_iterator:
        chunks.append(chunk)
    return b"".join(chunks)


def _starlette_response_to_http(resp):
    status = int(getattr(resp, "status_code", 200) or 200)
    headers = [(k.decode("latin-1"), v.decode("latin-1"))
               for k, v in resp.raw_headers]
    body = getattr(resp, "body", None)
    if body is None:
        body = asyncio.run(_collect_stream(resp))
    return _NodeHttpResponse(status, headers, body)


# ==================== 假 llm_unit 原语与 host ====================


class _FakeUnits:
    """假 llm_unit 模块：带真实状态迁移（start→active、stop→inactive）。"""

    def __init__(self):
        self.log = []
        self.timeline = []
        self.files = []
        self.states = {}
        self.declared = {}
        self.actual = {}
        self.idle = {}
        self.containers = {}
        self.start_ok = True
        self.stop_ok = True
        self.verify = None

    def _rec(self, name, *args):
        self.log.append((name,) + args)

    def unit_state(self, host, unit):
        self._rec("unit_state", host, unit)
        return self.states.get(unit, "inactive")

    def unit_declared_gpus(self, host, unit):
        self._rec("unit_declared_gpus", host, unit)
        return self.declared.get(unit)

    def idle_counts(self, host, kind, unit, port, apikey=""):
        self._rec("idle_counts", host, kind, unit, port)
        return self.idle.get(unit)

    def is_ready(self, host, port, health_path, timeout=2.0, apikey=""):
        self._rec("is_ready", host, port, health_path, timeout)
        return True

    def start(self, host, unit, timeout_s, port=None, health_path="/health",
              apikey=""):
        self._rec("start", host, unit, timeout_s, port, health_path)
        if not self.start_ok:
            return False
        self.states[unit] = "active"
        self.actual[unit] = set(self.declared.get(unit) or ())
        self.idle[unit] = (0, 0)
        return True

    def stop_and_confirm(self, host, unit, timeout_s):
        self._rec("stop_and_confirm", host, unit, timeout_s)
        self.timeline.append(("stop", unit))
        if not self.stop_ok:
            return False
        self.states[unit] = "inactive"
        self.actual[unit] = set()
        self.idle[unit] = (0, 0)
        return True

    def release_verified(self, host, unit, gpus, vram_mb):
        self._rec("release_verified", host, unit, tuple(gpus), vram_mb)
        if self.verify is not None:
            return self.verify
        if self.states.get(unit) == "active":
            return (False, "unit 仍是 active")
        return (True, "")

    def list_unit_files(self, host):
        self._rec("list_unit_files", host)
        return [dict(x) for x in self.files]

    def unit_actual_gpus(self, host, unit):
        self._rec("unit_actual_gpus", host, unit)
        return self.actual.get(unit)

    def unit_containers(self, host, unit):
        self._rec("unit_containers", host, unit)
        spec = self.containers.get(unit) or {}
        if isinstance(spec, dict):
            out = {
                "containers": list(spec.get("containers") or []),
                "compose_projects": list(
                    spec.get("compose_projects") or []),
            }
            if spec.get("compose_files"):
                out["compose_files"] = list(
                    spec.get("compose_files") or [])
            return out
        return {"containers": list(spec), "compose_projects": []}


class _FakeHost:
    def gpu_apps(self):
        return []

    def proc_unit(self, pid):
        return ""

    def proc_container(self, pid):
        return ""

    def docker_gpus(self, container):
        return None


class _E2EAdapter(imagehub._LlmNodeAdapter):
    """沿用真实节点适配器的 app 回调委托，只替换 unit 宿主为假 host。"""

    def __init__(self, host):
        self._fake_host = host

    @property
    def unit_host(self):
        return self._fake_host


# ==================== 端到端测试夹具 ====================


class _Harness:
    def __init__(self, monkeypatch):
        self.mp = monkeypatch
        self.lock = threading.RLock()
        self.sid_by_host = {}
        self.tokens = {}
        self.node_rows = {}
        self.node_img_rows = {}
        self.current_sid = ""
        self.units = _FakeUnits()
        self.host = _FakeHost()
        self.agent_requests = []
        self.units_by_label = {}
        self.unit_order = []
        self.non_llm_ok = True
        self.managed_gpus = [0, 1, 2, 3]
        self._unit_servers = []
        self.timeline = self.units.timeline

    # ---- 假 unit HTTP 服务 ----
    def new_unit(self, label):
        state = {"lock": threading.Lock(), "requests": [],
                 "order": self.unit_order, "label": label}
        handler = type("_H", (_UnitHandler,), {"state": state})
        server = _UnitServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self._unit_servers.append(server)
        self.units_by_label[label] = state
        return server.server_address[1]

    def unit_requests(self, label):
        with self.units_by_label[label]["lock"]:
            return list(self.units_by_label[label]["requests"])

    def shutdown(self):
        for s in self._unit_servers:
            try:
                s.shutdown()
                s.server_close()
            except Exception:
                pass

    # ---- 中心服务器 / 节点状态 ----
    def add_server(self, sid, address, token, gpus, llm_models=None,
                   img_models=None):
        domains = {}
        if llm_models:
            domains["LLM"] = {"enabled": True, "managed": True,
                              "models": copy.deepcopy(llm_models)}
        if img_models:
            domains["IMG"] = {"enabled": True, "managed": True,
                              "models": copy.deepcopy(img_models)}
        srv = {
            "id": sid, "label": sid, "address": address, "agent_port": 5578,
            "enabled": True, "drain": False,
            "agent_token_hash": imagehub._agent_hash(token),
            "reserved_gpus": [], "gpus_cached": list(gpus),
            "managed_gpus_cached": list(gpus),
            "gpus_cached_at": time.time(),
            "domains": domains,
        }
        imagehub._settings["servers"].append(srv)
        self.tokens[sid] = token
        self.sid_by_host[address] = sid
        st = {
            "online": True,
            "gpus": [{"index": int(g)} for g in gpus],
            "managed_gpus": list(gpus),
            "checked": time.time(), "address": address,
            "agent_port": imagehub._agent_port(srv),
            "config_epoch": imagehub._server_config_epoch(srv),
        }
        with imagehub._agent_status_lock:
            imagehub._agent_status[sid] = st
        self.node_rows[sid] = copy.deepcopy(llm_models or {})
        self.node_img_rows[sid] = copy.deepcopy(img_models or {})
        return srv

    def set_node(self, sid, llm_models=None, img_models=None, active=True):
        if llm_models is not None:
            self.node_rows[sid] = copy.deepcopy(llm_models)
        if img_models is not None:
            self.node_img_rows[sid] = copy.deepcopy(img_models)
        files = {f["name"] for f in self.units.files}
        for _model, row in (llm_models or {}).items():
            unit = row["unit"]
            gpus = set(int(g) for g in row["gpus"])
            if unit not in files:
                self.units.files.append({
                    "name": unit,
                    "state": "active" if active else "inactive"})
                files.add(unit)
            self.units.declared[unit] = set(gpus)
            if active:
                self.units.states[unit] = "active"
                self.units.actual[unit] = set(gpus)
            else:
                self.units.states[unit] = "inactive"
                self.units.actual[unit] = set()
            self.units.idle[unit] = (0, 0)

    def _activate_node(self, sid):
        self.current_sid = sid
        rows = self.node_rows.get(sid) or {}
        img = self.node_img_rows.get(sid) or {}
        imagehub._settings["llm_models"] = copy.deepcopy(rows)
        imagehub._settings["img_models"] = copy.deepcopy(img)
        for key in ("tts_models", "asr_models", "ocr_models",
                    "paddleocr_models"):
            imagehub._settings[key] = {}
        imagehub._settings["reserved_gpus"] = []

    def feed_heartbeats(self, sid):
        with self.lock:
            self._activate_node(sid)
            rows = self.node_rows.get(sid) or {}
            if rows:
                obs = llm_domain.observe()
                assert obs is not None
                imagehub._cluster_heartbeat_put(sid, obs)
            img = self.node_img_rows.get(sid) or {}
            if img:
                models = []
                for name, cfg in img.items():
                    gpus = [int(g) for g in (cfg.get("gpus") or [])]
                    if not gpus:
                        continue
                    models.append({
                        "model": name,
                        "group_id": placement.make_group_id("IMG", gpus),
                        "active": 0, "queue": 0, "oldest_wait_s": 0.0,
                        "workers": int(cfg.get("workers")
                                       or max(1, len(gpus))),
                        "available": True, "loaded": False,
                        "actual_gpus": [], "placement_adopt": 1,
                        "center_placement": 1,
                    })
                imagehub._cluster_heartbeat_put(sid, {
                    "domain": "IMG", "lease_id": "", "epoch": 0,
                    "active_jobs": 0, "queue_depth": 0,
                    "oldest_wait_s": 0.0, "loaded_models": [],
                    "gpu_usage": {}, "models": models,
                })

    def session_headers(self):
        user = {"id": "1", "username": "alice",
                "display_name": "Alice", "is_admin": False}
        return {"Cookie": f"{SESSION_COOKIE}={_session_cookie(user)}"}

    def llm_group(self, model):
        for g in llm_domain.status().get("groups") or []:
            if g.get("model") == model:
                return g
        return None

    # ---- 节点→中心租约回调（进程内模拟节点 HTTP 调中心 API） ----
    def center_lease_post(self, path, body, timeout=30.0):
        sid = self.current_sid
        if path == "/api/cluster/lease/adopt":
            try:
                return imagehub._cluster_adopt_sync(sid, copy.deepcopy(body))
            except imagehub.HTTPException as exc:
                raise _http_error(exc.status_code, exc.detail) from exc
            except placement_runtime.PlacementError as exc:
                raise _http_error(getattr(exc, "status_code", 503),
                                  str(exc)) from exc
        if path == "/api/cluster/lease/release":
            return self._center_release(sid, body)
        if path == "/api/cluster/lease/renew":
            return self._center_renew(sid, body)
        raise _http_error(404, "not found")

    def _center_release(self, sid, body):
        lid = str(body.get("lease_id") or "")
        dom = str(body.get("domain") or "").upper()
        epoch = body.get("epoch")
        try:
            imagehub._node_lease_owned(
                lid, int(epoch), dom, sid, allow_unknown=True)
        except imagehub.HTTPException as exc:
            raise _http_error(exc.status_code, exc.detail) from exc
        with imagehub._cluster_cv:
            ok = imagehub._cluster_release_locked(lid, int(epoch))
            if ok:
                imagehub._cluster_dispatch_waiters_locked()
        if ok:
            imagehub._cluster_placement_on_lease_released(lid)
            imagehub._cluster_object_grant_delete_by_lease(lid, int(epoch))
            self.timeline.append(("release", lid, dom))
        return {"ok": bool(ok)}

    def _center_renew(self, sid, body):
        lid = str(body.get("lease_id") or "")
        dom = str(body.get("domain") or "").upper()
        epoch = body.get("epoch")
        try:
            imagehub._node_lease_owned(lid, int(epoch), dom, sid)
        except imagehub.HTTPException as exc:
            raise _http_error(exc.status_code, exc.detail) from exc
        ttl = int(body.get("ttl_s") or 900)
        with imagehub._cluster_cv:
            lease = imagehub._cluster_leases.get(lid)
            if not lease or lease["state"] != "active":
                raise _http_error(404, "lease gone")
            lease["expires_at"] = (time.time() + ttl) if ttl else 0.0
        return {"ok": True, "expires_at": lease["expires_at"]}

    # ---- 假 Agent 代理：/agent/proxy/5569/... → 节点路由 ----
    def _to_starlette(self, req, path, query):
        header_list = []
        for k, v in req.header_items():
            lk = k.lower()
            if lk in ("x-agent-token", "content-length", "host"):
                continue
            header_list.append((lk.encode("latin-1"),
                                str(v).encode("latin-1")))
        header_list.append((b"x-node-token", b"test-node-token"))
        body = bytes(req.data or b"")
        if body:
            header_list.append(
                (b"content-length", str(len(body)).encode("latin-1")))
        scope = {
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": req.get_method(), "scheme": "http",
            "path": path, "raw_path": path.encode("latin-1"),
            "query_string": query.encode("latin-1") if query else b"",
            "root_path": "", "headers": header_list,
            "client": ("127.0.0.1", 40000),
            "server": ("127.0.0.1", 5569),
        }
        sent = {"done": False}

        async def receive():
            if sent["done"]:
                return {"type": "http.disconnect"}
            sent["done"] = True
            return {"type": "http.request", "body": body,
                    "more_body": False}

        return Request(scope, receive)

    def _handle_prepare(self, req, body):
        class _PrepReq:
            def __init__(self, payload, headers):
                self._body = json.dumps(payload).encode("utf-8")
                self.headers = headers
                self.client = SimpleNamespace(host="127.0.0.1")

            async def stream(self):
                yield self._body

        headers = {k.lower(): v for k, v in req.header_items()}
        headers.setdefault(
            "x-admin-token", os.environ.get("IMAGEHUB_ADMIN_TOKEN", ""))
        try:
            res = asyncio.run(imagehub.api_internal_gpu_prepare(
                _PrepReq(body, headers)))
            payload = json.dumps(res).encode("utf-8")
            return _NodeHttpResponse(
                200, [("Content-Type", "application/json"),
                      ("Content-Length", str(len(payload)))], payload)
        except imagehub.HTTPException as exc:
            payload = json.dumps({"detail": exc.detail}).encode("utf-8")
            return _NodeHttpResponse(
                exc.status_code,
                [("Content-Type", "application/json"),
                 ("Content-Length", str(len(payload)))], payload)

    def open(self, req, timeout=None):
        u = urlsplit(req.full_url)
        sid = self.sid_by_host.get(u.hostname)
        assert sid is not None, req.full_url
        prefix = "/agent/proxy/5569"
        assert u.path.startswith(prefix + "/"), req.full_url
        rel_path = u.path[len(prefix):]
        header_dict = {k.lower(): v for k, v in req.header_items()}
        with self.lock:
            self._activate_node(sid)
            self.agent_requests.append({
                "sid": sid, "method": req.get_method(),
                "path": rel_path, "query": u.query,
                "headers": header_dict,
                "body": bytes(req.data or b""),
            })
            if rel_path == "/api/internal/gpu/prepare":
                body = json.loads((req.data or b"{}").decode("utf-8"))
                return self._handle_prepare(req, body)
            st = self._to_starlette(req, rel_path, u.query)
            if llm_domain.is_llm_request(st):
                resp = asyncio.run(
                    llm_adapter.api_llm_passthrough(rel_path, st))
                return _starlette_response_to_http(resp)
            if self.non_llm_ok:
                payload = json.dumps({
                    "ok": True, "node": sid, "path": rel_path}).encode()
                return _NodeHttpResponse(
                    200, [("Content-Type", "application/json"),
                          ("Content-Length", str(len(payload)))], payload)
            payload = b'{"detail":"Not Found"}'
            return _NodeHttpResponse(
                404, [("Content-Type", "application/json"),
                      ("Content-Length", str(len(payload)))], payload)


@pytest.fixture
def e2e(monkeypatch, tmp_path):
    saved = {
        "DB_PATH": imagehub.DB_PATH,
        "schema_ready": imagehub._schema_ready,
        "cluster_ready": imagehub._cluster_ready,
        "sweeper": imagehub._cluster_sweeper,
        "leases": copy.deepcopy(imagehub._cluster_leases),
        "waiters": copy.deepcopy(imagehub._cluster_waiters),
        "epoch": copy.deepcopy(imagehub._cluster_epoch),
        "status": copy.deepcopy(imagehub._cluster_status),
        "settings": copy.deepcopy(imagehub._settings),
        "obj_schema_key": imagehub._CLUSTER_OBJECTS_SCHEMA_KEY,
        "role": imagehub.APP_ROLE,
        "identity_key": imagehub.IDENTITY_KEY,
        "domain_url": imagehub.DOMAIN_URL,
        "domain_token": imagehub.DOMAIN_TOKEN,
        "forward_active": imagehub._forward_active_count(),
        "admin_env": os.environ.get("IMAGEHUB_ADMIN_TOKEN"),
        "warm_env": os.environ.get("IMAGEHUB_GPU_WARM_RELEASE"),
    }
    with imagehub._agent_status_lock:
        saved["agent_status"] = copy.deepcopy(imagehub._agent_status)
    for k in PG_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("IMAGEHUB_ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.setenv("IMAGEHUB_GPU_WARM_RELEASE", "1")
    imagehub.DB_PATH = str(tmp_path / "imagehub.db")
    imagehub._schema_ready = False
    imagehub._cluster_ready = False
    imagehub._cluster_sweeper = None
    imagehub._CLUSTER_OBJECTS_SCHEMA_KEY = None
    imagehub._cluster_leases.clear()
    imagehub._cluster_waiters.clear()
    imagehub._cluster_epoch.clear()
    imagehub._cluster_status.clear()
    with imagehub._agent_status_lock:
        imagehub._agent_status.clear()
    imagehub._cluster_placement_reset_state()
    with imagehub._cluster_cv:
        imagehub._cluster_ensure()
    imagehub._settings.clear()
    imagehub._settings.update({
        "servers": [], "reserved_gpus": [], "local_domains": {},
        "img_models": {}, "tts_models": {}, "asr_models": {},
        "ocr_models": {}, "paddleocr_models": {}, "llm_models": {},
        "local_agent_token_hash": "",
        "model_enabled": {"qwen": True},
        "queue_limit": 500, "queue_timeout": 3,
    })
    imagehub.APP_ROLE = "center"
    imagehub.DOMAIN_URL = ""
    imagehub.DOMAIN_TOKEN = ""
    imagehub._FORWARD_ACTIVE = 0
    imagehub.IDENTITY_KEY = IDENTITY_KEY
    imagehub._CLUSTER_GPU_LAST_OWNER.clear()
    imagehub._GPU_LAST_DOMAIN.clear()
    imagehub._NODE_PENDING_YIELDS.clear()
    for name in ("_IMG_GROUPS", "_TTS_GROUPS", "_ASR_GROUPS"):
        if hasattr(imagehub, name):
            monkeypatch.setattr(imagehub, name, {})
    monkeypatch.setattr(imagehub, "_gpu_indices",
                        lambda: list(harness.managed_gpus))
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 15.0)
    monkeypatch.setattr(imagehub, "_tts_warm_entries_on_gpus",
                        lambda gpus: [])
    monkeypatch.setattr(imagehub, "_img_warm_entries_on_gpus",
                        lambda gpus: [])
    monkeypatch.setattr(imagehub, "_asr_warm_entries_on_gpus",
                        lambda gpus: [])
    monkeypatch.setattr(imagehub, "_gpu_untracked_aster_gpu_pids",
                        lambda gpus: [])
    monkeypatch.setattr(
        imagehub, "_gpu_clear_unleased_external",
        lambda gpus, **kw: {"ok": True, "actions": []})

    harness = _Harness(monkeypatch)
    harness.client = TestClient(imagehub.app)
    imagehub._AGENT_OPENER = SimpleNamespace(open=harness.open)
    monkeypatch.setattr(imagehub, "_fwd_tokens", lambda: harness.tokens)
    monkeypatch.setattr(imagehub, "_center_lease_post",
                        harness.center_lease_post)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center.test", "tok-node"))
    llm_domain._stop_keepalive()
    with llm_domain._LOCK:
        llm_domain._GROUPS.clear()
        llm_domain._ORPHANS.clear()
    llm_domain.use_units(harness.units)
    llm_domain.bind(_E2EAdapter(harness.host))
    try:
        yield harness
    finally:
        harness.shutdown()
        if hasattr(imagehub, "_AGENT_OPENER"):
            imagehub._AGENT_OPENER = imagehub._DEFAULT_AGENT_OPENER
        llm_domain._stop_keepalive()
        llm_domain.bind(None)
        with llm_domain._LOCK:
            llm_domain._GROUPS.clear()
            llm_domain._ORPHANS.clear()
        llm_domain.use_units(llm_domain._UNITS_DEFAULT)
        imagehub._cluster_placement_reset_state()
        imagehub.APP_ROLE = saved["role"]
        imagehub.IDENTITY_KEY = saved["identity_key"]
        imagehub.DOMAIN_URL = saved["domain_url"]
        imagehub.DOMAIN_TOKEN = saved["domain_token"]
        imagehub._FORWARD_ACTIVE = saved["forward_active"]
        imagehub._cluster_leases.clear()
        imagehub._cluster_leases.update(saved["leases"])
        imagehub._cluster_waiters[:] = saved["waiters"]
        imagehub._cluster_epoch.clear()
        imagehub._cluster_epoch.update(saved["epoch"])
        imagehub._cluster_status.clear()
        imagehub._cluster_status.update(saved["status"])
        with imagehub._agent_status_lock:
            imagehub._agent_status.clear()
            imagehub._agent_status.update(saved["agent_status"])
        imagehub._settings.clear()
        imagehub._settings.update(saved["settings"])
        imagehub._schema_ready = saved["schema_ready"]
        imagehub._cluster_ready = saved["cluster_ready"]
        imagehub._cluster_sweeper = saved["sweeper"]
        imagehub.DB_PATH = saved["DB_PATH"]
        imagehub._CLUSTER_OBJECTS_SCHEMA_KEY = saved["obj_schema_key"]
        imagehub._CLUSTER_GPU_LAST_OWNER.clear()
        imagehub._GPU_LAST_DOMAIN.clear()
        imagehub._NODE_PENDING_YIELDS.clear()
        if saved["admin_env"] is None:
            os.environ.pop("IMAGEHUB_ADMIN_TOKEN", None)
        else:
            os.environ["IMAGEHUB_ADMIN_TOKEN"] = saved["admin_env"]
        if saved["warm_env"] is None:
            os.environ.pop("IMAGEHUB_GPU_WARM_RELEASE", None)
        else:
            os.environ["IMAGEHUB_GPU_WARM_RELEASE"] = saved["warm_env"]


# ==================== 测试用例 ====================


def test_release_version_0_41_5():
    """版本号 0.41.5 / 2026-12-26（0.41.0 LLM 域首发）。"""
    assert imagehub.APP_VERSION == "0.41.5"
    assert imagehub.APP_BUILD == "2026-12-26"


def test_e2e_llm_entry_to_unit_and_response_passthrough(e2e):
    """完整链路：中心入口 → 放置 → 节点兜底 → 假 unit → 响应原样返回。"""
    port = e2e.new_unit("m1-unit")
    row = _clean_row("m1", "llm-m1.service", [0], port, concurrency=2)
    server = e2e.add_server("srv-a", "192.168.0.70", "tok-a", [0, 1],
                            llm_models={"m1": row})
    e2e.set_node("srv-a", llm_models={"m1": row}, active=False)
    e2e.feed_heartbeats("srv-a")

    # 中心下发的节点配置包含 LLM 域及归一化行
    payload = imagehub._cluster_config_payload(server)
    assert payload["domains"]["LLM"]["models"]["m1"]["unit"] == \
        "llm-m1.service"
    assert payload["domains"]["LLM"]["models"]["m1"]["gpus"] == [0]

    body = b'{"model":"m1","messages":[{"role":"user","content":"hi"}]}'
    headers = {**ENTRY, **e2e.session_headers(),
               "Content-Type": "application/json",
               "X-Custom": "keep-me"}
    r = e2e.client.post("/v1/chat/completions?beta=true", content=body,
                        headers=headers)
    assert r.status_code == 201, r.text
    assert r.content == b'{"ok": true, "unit": "m1-unit"}'
    assert r.headers.get("content-type") == "application/json"
    assert r.headers.get("x-upstream") == "yes"

    # 中心转发给 Agent 的请求头带 X-Aster-Model 与放置头
    fwd = [x for x in e2e.agent_requests
           if x["path"] == "/v1/chat/completions"]
    assert len(fwd) == 1
    sent = fwd[0]
    assert sent["sid"] == "srv-a"
    assert sent["query"] == "beta=true"
    assert sent["headers"].get("x-aster-model") == "m1"
    assert sent["headers"].get("x-aster-group-id") == \
        placement.make_group_id("LLM", [0])
    assert sent["headers"].get("x-aster-placement-id", "").startswith("plc_")
    assert sent["body"] == body
    # 中心先调节点 prepare（LLM 模型 / 卡 [0]）
    prepares = [x for x in e2e.agent_requests
                if x["path"] == "/api/internal/gpu/prepare"]
    assert len(prepares) == 1
    prep_body = json.loads(prepares[0]["body"].decode("utf-8"))
    assert prep_body == {"gpus": [0], "domain": "LLM", "model": "m1"}

    # 节点兜底路由把请求原样送到假 unit：方法/路径/查询串/请求体/普通头保留，
    # X-Aster-* 与节点令牌被剥离
    reqs = e2e.unit_requests("m1-unit")
    assert len(reqs) == 1
    got = reqs[0]
    assert got["method"] == "POST"
    assert got["path"] == "/v1/chat/completions?beta=true"
    assert got["body"] == body
    hdr = {k.lower(): v for k, v in got["headers"]}
    assert hdr.get("content-type") == "application/json"
    assert hdr.get("x-custom") == "keep-me"
    assert not any(k.lower().startswith("x-aster-")
                   for k, _ in got["headers"])
    assert "x-node-token" not in hdr
    assert "x-agent-token" not in hdr

    # 节点侧已 adopt 并启动 unit；请求结束后引用归零；中心租约保持活跃
    assert any(c[0] == "start" and c[2] == "llm-m1.service"
               for c in e2e.units.log)
    assert e2e.units.states["llm-m1.service"] == "active"
    group = e2e.llm_group("m1")
    assert group is not None
    assert group["users"] == 0 and group["active"] == 0
    leases = [l for l in imagehub._cluster_leases.values()
              if l["domain"] == "LLM" and l["state"] == "active"]
    assert len(leases) == 1
    assert leases[0]["lease_id"] == group["id"]
    assert set(leases[0]["gpus"]) == {0}
    assert imagehub._forward_active_count() == 0


def test_e2e_two_servers_same_model_priority_then_next_after_work(e2e):
    """同一模型两台服务器：先按状态优先级复用同一台，达到 work 数后轮到另一台。"""
    port1 = e2e.new_unit("u1")
    port2 = e2e.new_unit("u2")
    row1 = _clean_row("m1", "llm-s1.service", [0], port1, concurrency=2)
    row2 = _clean_row("m1", "llm-s2.service", [1], port2, concurrency=2)
    e2e.add_server("srv-a", "192.168.0.70", "tok-a", [0],
                   llm_models={"m1": row1})
    e2e.add_server("srv-b", "192.168.0.71", "tok-b", [1],
                   llm_models={"m1": row2})
    e2e.set_node("srv-a", llm_models={"m1": row1}, active=True)
    e2e.set_node("srv-b", llm_models={"m1": row2}, active=True)
    e2e.feed_heartbeats("srv-a")
    e2e.feed_heartbeats("srv-b")

    headers = {**ENTRY, **e2e.session_headers(),
               "Content-Type": "application/json"}
    body = b'{"model":"m1","messages":[]}'
    responses = []
    for _ in range(3):
        r = e2e.client.post("/v1/chat/completions", content=body,
                            headers=headers)
        assert r.status_code == 201, r.text
        responses.append(r)

    # work 数 = concurrency = 2：前两次落到 srv-a，第三次轮到 srv-b
    assert e2e.unit_order == ["u1", "u1", "u2"]
    assert len(e2e.unit_requests("u1")) == 2
    assert len(e2e.unit_requests("u2")) == 1
    assert [json.loads(r.content)["unit"] for r in responses] == [
        "u1", "u1", "u2"]
    # 两台节点各自持有自己的 LLM 租约
    active = sorted(
        (l["server_id"], tuple(sorted(l["gpus"])))
        for l in imagehub._cluster_leases.values()
        if l["domain"] == "LLM" and l["state"] == "active")
    assert active == [("srv-a", (0,)), ("srv-b", (1,))]


def test_e2e_llm_domain_excludes_img_same_gpus_then_prepare_evicts(
        monkeypatch, e2e):
    """同卡组互斥：LLM 占用卡 [0] 时 IMG 等待；LLM 空闲只退租后 IMG 成功并停 unit。"""
    monkeypatch.setitem(imagehub._settings, "queue_timeout", 10)
    llm_port = e2e.new_unit("llm-m1")
    row = _clean_row("m1", "llm-m1.service", [0], llm_port, concurrency=1)
    img_row = {"enabled": True, "gpus": [0], "workers": 1}
    e2e.add_server("srv-a", "192.168.0.70", "tok-a", [0],
                   llm_models={"m1": row},
                   img_models={"zimage": img_row})
    e2e.set_node("srv-a", llm_models={"m1": row},
                 img_models={"zimage": img_row}, active=True)
    e2e.feed_heartbeats("srv-a")

    # 1) LLM 请求成功：节点 group 引用归零但中心租约仍活跃占卡 [0]
    r = e2e.client.post(
        "/v1/chat/completions", content=b'{"model":"m1"}',
        headers={**ENTRY, **e2e.session_headers(),
                 "Content-Type": "application/json"})
    assert r.status_code == 201, r.text
    llm_leases = [l for l in imagehub._cluster_leases.values()
                  if l["domain"] == "LLM" and l["state"] == "active"]
    assert len(llm_leases) == 1
    assert set(llm_leases[0]["gpus"]) == {0}
    llm_lease_id = llm_leases[0]["lease_id"]
    assert e2e.units.states["llm-m1.service"] == "active"

    # 2) IMG 对卡 [0] 的放置进入等待
    img_body = b'{"model":"zimage","prompt":"x","size":"1024x1024"}'
    img_headers = {**e2e.session_headers(),
                   "Content-Type": "application/json"}
    result = {}

    def run_img():
        try:
            client = TestClient(imagehub.app)
            result["resp"] = client.post(
                "/v1/images/generations", content=img_body,
                headers=img_headers)
        except Exception as exc:  # pragma: no cover - 断言失败时输出
            result["err"] = exc

    t = threading.Thread(target=run_img, daemon=True)
    t.start()
    try:
        mgr = imagehub._get_placement_manager()
        deadline = time.time() + 5.0
        waiting = False
        while time.time() < deadline:
            with mgr._lock:
                waiting = any(w["domain"] == "IMG"
                              for w in mgr._waiters.values())
            if waiting:
                break
            time.sleep(0.02)
        assert waiting, "IMG 放置未进入等待"
        assert t.is_alive()
        assert e2e.units.states["llm-m1.service"] == "active"
        # 3) LLM 空闲只退租：满宽限后热退租，只释放中心租约，不停 unit
        llm_domain.idle_release_sweep(now=time.monotonic() + 16.0)
        idx_rel = next(i for i, x in enumerate(e2e.timeline)
                       if x[0] == "release" and x[1] == llm_lease_id)
        assert idx_rel is not None
    finally:
        t.join(15.0)
    assert not t.is_alive()
    resp = result.get("resp")
    assert resp is not None, result.get("err")
    assert resp.status_code == 200, resp.text

    # 4) LLM 租约已释放；IMG 放置成功；节点 prepare 停掉 LLM unit（warm 被驱逐）
    moved = imagehub._cluster_leases.get(llm_lease_id)
    assert moved is None or moved["state"] == "released"
    img_leases = [l for l in imagehub._cluster_leases.values()
                  if l["domain"] == "IMG" and l["state"] == "active"]
    assert len(img_leases) == 1 and set(img_leases[0]["gpus"]) == {0}
    stops = [c for c in e2e.units.log if c[0] == "stop_and_confirm"]
    assert [c[2] for c in stops] == ["llm-m1.service"]
    assert e2e.units.states["llm-m1.service"] == "inactive"
    assert any(c[0] == "release_verified" for c in e2e.units.log)
    group = e2e.llm_group("m1")
    assert group is not None
    assert group["warm"] is False
    assert group["center_released"] is True
    # 顺序：先中心释放（热退租不停 unit），后 prepare 停 unit
    idx_stop = next(i for i, x in enumerate(e2e.timeline)
                    if x[0] == "stop" and x[1] == "llm-m1.service")
    assert idx_rel < idx_stop
    # 节点 prepare 收到的请求带 domain=IMG
    prepares = [json.loads(x["body"].decode("utf-8"))
                for x in e2e.agent_requests
                if x["path"] == "/api/internal/gpu/prepare"]
    assert any(p.get("domain") == "IMG" for p in prepares)


def test_e2e_no_llm_config_entry_rejected_and_config_omits_llm(e2e):
    """没有任何 LLM 配置：入口返回 400/503，中心下发配置没有 LLM 键。"""
    img_row = {"enabled": True, "gpus": [0], "workers": 1}
    server = e2e.add_server("srv-a", "192.168.0.70", "tok-a", [0],
                            llm_models=None,
                            img_models={"zimage": img_row})
    payload = imagehub._cluster_config_payload(server)
    assert "LLM" not in payload["domains"]
    e2e.set_node("srv-a", llm_models={}, img_models={"zimage": img_row})
    e2e.feed_heartbeats("srv-a")
    assert "LLM" not in imagehub._cluster_local_server_cfg()["domains"]

    headers = {**ENTRY, **e2e.session_headers(),
               "Content-Type": "application/json"}
    r = e2e.client.post("/v1/chat/completions",
                        content=b'{"model":"m1"}', headers=headers)
    assert r.status_code in (400, 503), r.text
    assert e2e.agent_requests == []
    assert imagehub._cluster_leases == {}

    r2 = e2e.client.get(
        "/v1/models", headers={**ENTRY, **e2e.session_headers()})
    assert r2.status_code == 200, r2.text
    assert r2.json() == {"object": "list", "data": []}
    assert e2e.agent_requests == []
    assert imagehub._forward_active_count() == 0
