"""LLM 域中心入口测试（C5/C7）。

覆盖：入口识别与角色限制、旧路由不变、拒绝名单、无需放置的本地响应、
请求体取 model、原样转发（路径/方法/查询串/请求体/受信头/响应/SSE）、
鉴权与部署闸门在途计数、方法限制、节点 LLM 单元清单路由。
"""
import asyncio
import base64
import copy
import io
import json
import os
import tempfile
import time
import unittest
import urllib.error
from types import SimpleNamespace
from unittest import mock

from itsdangerous import TimestampSigner

TMP = tempfile.mkdtemp(prefix="imagehub-llm-entry-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import app as imagehub  # noqa: E402
import llm_entry  # noqa: E402
import llm_schema  # noqa: E402
import placement  # noqa: E402
from fastapi import Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

SESSION_COOKIE = "imagehub_session"
IDENTITY_KEY = "identity-test-key-0123456789abcdef-2026"
ADMIN_TOKEN = "llm-entry-admin-token"
ENTRY = {"X-Aster-Entry": "llm"}
PG_ENV = ("IMAGEHUB_PG_HOST", "IMAGEHUB_PG_PORT", "IMAGEHUB_PG_USER",
          "IMAGEHUB_PG_PASSWORD", "IMAGEHUB_PG_DB", "IMAGEHUB_PG_SCHEMA",
          "IMAGEHUB_PG_DSN")


def _session_cookie(user):
    data = base64.b64encode(json.dumps({"user": user}).encode("utf-8"))
    return TimestampSigner(str(imagehub.SESSION_SECRET)).sign(data).decode()


def _make_request(path, method="GET", body=b"", headers=None, session=None):
    """构造真实 Starlette Request（直接调用 llm_entry 函数时使用）。"""
    base, sep, query = path.partition("?")
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": method, "scheme": "http", "path": base,
        "raw_path": base.encode("utf-8"),
        "query_string": query.encode("latin-1") if sep else b"",
        "headers": [(k.lower().encode("latin-1"),
                     str(v).encode("latin-1"))
                    for k, v in (headers or {}).items()],
        "client": ("127.0.0.1", 40000),
        "server": ("127.0.0.1", 5569),
        "session": session if session is not None else {},
    }
    sent = {"done": False}

    async def receive():
        if sent["done"]:
            return {"type": "http.disconnect"}
        sent["done"] = True
        return {"type": "http.request", "body": body, "more_body": False}
    return Request(scope, receive)


class _Resp:
    """假上游响应：支持分块读取、状态码、响应头（参照 OCR 中心测试）。"""

    def __init__(self, body=b'{"ok":true}', status=200, headers=None,
                 chunks=None):
        self.status = status
        self.headers = headers or {"Content-Type": "application/json"}
        self._chunks = list(chunks) if chunks is not None else [body]
        self.reads = 0

    def read(self, n=-1):
        self.reads += 1
        if not self._chunks:
            return b""
        chunk = self._chunks[0]
        if n is None or n < 0 or n >= len(chunk):
            self._chunks.pop(0)
            return chunk
        self._chunks[0] = chunk[n:]
        return chunk[:n]

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Opener:
    def __init__(self, response=None):
        self.requests = []
        self.response = response
        self.error = None
        self.on_open = None

    def open(self, req, timeout=None):
        self.requests.append(req)
        if self.on_open is not None:
            self.on_open(req, timeout)
        if self.error is not None:
            raise self.error
        resp = self.response
        if callable(resp):
            resp = resp(req)
        if resp is None:
            return _Resp()
        if isinstance(resp, Exception):
            raise resp
        return resp


class _EntryBase(unittest.TestCase):
    def setUp(self):
        self._old = {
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
            "pg": {k: os.environ.get(k) for k in PG_ENV},
            "domain_url": imagehub.DOMAIN_URL,
            "domain_token": imagehub.DOMAIN_TOKEN,
            "forward_active": imagehub._forward_active_count(),
            "admin_env": os.environ.get("IMAGEHUB_ADMIN_TOKEN"),
        }
        with imagehub._agent_status_lock:
            self._old_agent = copy.deepcopy(imagehub._agent_status)
        for k in PG_ENV:
            os.environ.pop(k, None)
        os.environ["IMAGEHUB_ADMIN_TOKEN"] = ADMIN_TOKEN
        self._tmpdir = tempfile.TemporaryDirectory(prefix="llm-entry-case-")
        imagehub.DB_PATH = os.path.join(self._tmpdir.name, "imagehub.db")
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
        imagehub._settings.clear()
        imagehub._settings.update({
            "servers": [], "reserved_gpus": [], "local_domains": {},
            "img_models": {}, "tts_models": {}, "asr_models": {},
            "ocr_models": {}, "paddleocr_models": {}, "llm_models": {},
            "local_agent_token_hash": "",
            "model_enabled": {"qwen": True},
            "queue_limit": 500, "queue_timeout": 2,
        })
        imagehub.APP_ROLE = "center"
        imagehub.DOMAIN_URL = ""
        imagehub.DOMAIN_TOKEN = ""
        imagehub._FORWARD_ACTIVE = 0
        imagehub.IDENTITY_KEY = IDENTITY_KEY
        self._tokens = {}
        self.opener = _Opener()
        self.patches = [
            mock.patch.object(imagehub, "_AGENT_OPENER", self.opener),
            mock.patch.object(imagehub, "_fwd_tokens",
                              side_effect=lambda: self._tokens),
            mock.patch.object(imagehub, "_queue_timeout", return_value=0.2),
        ]
        for p in self.patches:
            p.start()
        self.client = TestClient(imagehub.app)

    def tearDown(self):
        time.sleep(0.05)
        for p in reversed(self.patches):
            p.stop()
        imagehub._cluster_placement_reset_state()
        imagehub.APP_ROLE = self._old["role"]
        imagehub.IDENTITY_KEY = self._old["identity_key"]
        imagehub.DOMAIN_URL = self._old["domain_url"]
        imagehub.DOMAIN_TOKEN = self._old["domain_token"]
        imagehub._FORWARD_ACTIVE = self._old["forward_active"]
        imagehub._cluster_leases.clear()
        imagehub._cluster_leases.update(self._old["leases"])
        imagehub._cluster_waiters[:] = self._old["waiters"]
        imagehub._cluster_epoch.clear()
        imagehub._cluster_epoch.update(self._old["epoch"])
        imagehub._cluster_status.clear()
        imagehub._cluster_status.update(self._old["status"])
        with imagehub._agent_status_lock:
            imagehub._agent_status.clear()
            imagehub._agent_status.update(self._old_agent)
        imagehub._settings.clear()
        imagehub._settings.update(self._old["settings"])
        imagehub._schema_ready = self._old["schema_ready"]
        imagehub._cluster_ready = self._old["cluster_ready"]
        imagehub._cluster_sweeper = self._old["sweeper"]
        imagehub.DB_PATH = self._old["DB_PATH"]
        imagehub._CLUSTER_OBJECTS_SCHEMA_KEY = self._old["obj_schema_key"]
        for k, v in self._old["pg"].items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if self._old["admin_env"] is None:
            os.environ.pop("IMAGEHUB_ADMIN_TOKEN", None)
        else:
            os.environ["IMAGEHUB_ADMIN_TOKEN"] = self._old["admin_env"]
        self._tmpdir.cleanup()

    # ---- 夹具 ----
    def _server(self, sid, address, token, gpus=(0, 1), domains=None,
                enabled=True):
        srv = {
            "id": sid, "label": sid, "address": address, "agent_port": 5578,
            "enabled": enabled, "drain": False,
            "agent_token_hash": imagehub._agent_hash(token),
            "reserved_gpus": [], "gpus_cached": list(gpus),
            "managed_gpus_cached": list(gpus),
            "gpus_cached_at": time.time(),
            "domains": domains or {},
        }
        self._tokens[sid] = token
        return srv

    def _agent(self, sid):
        srv = imagehub._server_cfg_by_id(sid)
        st = {
            "online": True,
            "gpus": [{"index": int(g)} for g in (srv.get("gpus_cached") or [])],
            "managed_gpus": list(srv.get("gpus_cached") or []),
            "checked": time.time(),
            "address": str(srv.get("address") or ""),
            "agent_port": imagehub._agent_port(srv),
            "config_epoch": imagehub._server_config_epoch(srv),
        }
        with imagehub._agent_status_lock:
            imagehub._agent_status[sid] = st

    def _heartbeat(self, sid, domain, model, gpus=(0,), workers=1, **hw):
        entry = {
            "model": model,
            "group_id": placement.make_group_id(domain, list(gpus)),
            "active": 0, "queue": 0, "oldest_wait_s": 0.0,
            "workers": workers, "available": True, "loaded": False,
            "actual_gpus": list(gpus),
            "placement_adopt": 1, "center_placement": 1,
        }
        entry.update(hw)
        st = imagehub._cluster_status.get((sid, domain))
        models = list(st.get("models") or []) if isinstance(st, dict) else []
        models = [m for m in models if m.get("group_id") != entry["group_id"]]
        models.append(entry)
        imagehub._cluster_status[(sid, domain)] = {
            "server_id": sid, "domain": domain,
            "lease_id": "", "epoch": 0, "active_jobs": 0, "queue_depth": 0,
            "oldest_wait_s": 0.0, "loaded": "[]", "gpu_usage": "{}",
            "models": models, "updated": time.time(),
        }

    def _llm_row(self, model="m1", gpus=(0, 1), concurrency=4, port=8001,
                 enabled=True):
        return llm_schema.clean_row(model, {
            "enabled": enabled, "unit": model + ".service", "kind": "vllm",
            "gpus": list(gpus), "port": port, "concurrency": concurrency,
        }, list(gpus))

    def _llm_server(self, sid="srv-70", address="192.168.0.70",
                    token="tok-70", gpus=(0, 1), models=None,
                    heartbeat=True):
        if models is None:
            models = {"m1": self._llm_row("m1", gpus=gpus)}
        srv = self._server(sid, address, token, gpus=gpus, domains={
            "LLM": {"enabled": True, "models": models}})
        imagehub._settings["servers"].append(srv)
        self._agent(sid)
        if heartbeat:
            for name, row in models.items():
                if row.get("enabled"):
                    self._heartbeat(
                        sid, "LLM", name, gpus=tuple(row["gpus"]),
                        workers=row["concurrency"])
        return srv

    def _session_headers(self, user=None):
        user = user or {"id": "1", "username": "alice",
                        "display_name": "Alice", "is_admin": False}
        return {"Cookie": f"{SESSION_COOKIE}={_session_cookie(user)}"}

    def _seed_key(self, name, key, role="user"):
        conn = imagehub.db()
        try:
            conn.execute(
                "INSERT INTO api_keys(name,key_hash,role,enabled,created) "
                "VALUES(?,?,?,?,?)",
                (name, imagehub._hash_key(key), role, 1, time.time()))
            conn.commit()
        finally:
            conn.close()

    def _assert_nothing_placed(self):
        mgr = imagehub._get_placement_manager()
        self.assertEqual(mgr.waiting_count(), 0)
        self.assertEqual(list(mgr._placements.values()), [])
        self.assertEqual(imagehub._cluster_leases, {})
        self.assertEqual(imagehub._forward_active_count(), 0)


class LlmEntryFunctionTests(unittest.TestCase):
    """llm_entry 模块函数直接单元测试。"""

    def setUp(self):
        self._old_role = imagehub.APP_ROLE
        imagehub.APP_ROLE = "center"

    def tearDown(self):
        imagehub.APP_ROLE = self._old_role

    def test_entry_header_value_must_match(self):
        self.assertEqual(llm_entry.ENTRY_HEADER, "x-aster-entry")
        self.assertEqual(llm_entry.ENTRY_VALUE, "llm")
        for value, want in (("llm", True), ("LLM", False), ("llm ", False),
                            (" llm", False), ("vllm", False), ("", False)):
            req = _make_request("/v1/models",
                                headers={"X-Aster-Entry": value})
            self.assertIs(llm_entry.is_entry(req), want, repr(value))
        self.assertIs(
            llm_entry.is_entry(_make_request("/v1/models")), False)
        self.assertIs(llm_entry.is_entry(None), False)
        # 重复头（一个 llm 一个其它）不算入口
        req_dup = _make_request("/v1/models")
        req_dup.scope["headers"] = [
            (b"x-aster-entry", b"llm"), (b"x-aster-entry", b"other")]
        self.assertIs(llm_entry.is_entry(req_dup), False)

    def test_path_denied_and_model_from_scan(self):
        self.assertTrue(llm_entry.path_denied("/load"))
        self.assertTrue(llm_entry.path_denied("/load?x=1"))
        self.assertTrue(llm_entry.path_denied("/sleep"))
        self.assertFalse(llm_entry.path_denied("/v1/chat/completions"))
        self.assertFalse(llm_entry.path_denied("/health"))
        scan = {"ok": True, "format": "json",
                "occ": {"model": ["first", "m1"]},
                "invalid": {}, "root_object": True}
        self.assertEqual(llm_entry.model_from_scan(scan), "m1")
        self.assertEqual(llm_entry.model_from_scan(
            {"ok": True, "occ": {"model": []}}), "")
        self.assertEqual(llm_entry.model_from_scan(
            {"ok": True, "occ": {}}), "")
        self.assertEqual(llm_entry.model_from_scan({"ok": False}), "")
        self.assertEqual(llm_entry.model_from_scan(None), "")

    def test_handle_local_models_health_others(self):
        servers = [{"id": "s1", "enabled": True, "domains": {"LLM": {
            "enabled": True, "models": {
                "m2": {"enabled": True}, "m1": {"enabled": True},
                "off": {"enabled": False}}}}},
            {"id": "s2", "enabled": True, "domains": {"IMG": {
                "enabled": True, "models": {"qwen": {"enabled": True}}}}},
        ]
        with mock.patch.object(imagehub, "_servers_cfg",
                               return_value=servers):
            r = llm_entry.handle_local(_make_request(
                "/v1/models", headers={"X-Aster-Entry": "llm"}))
            self.assertIsNotNone(r)
            self.assertEqual(r.status_code, 200)
            data = json.loads(r.body.decode("utf-8"))
            self.assertEqual(data, {
                "object": "list",
                "data": [{"id": "m1"}, {"id": "m2"}]})
            r = llm_entry.handle_local(_make_request(
                "/health", headers={"X-Aster-Entry": "llm"}))
            self.assertIsNotNone(r)
            self.assertEqual(r.status_code, 200)
        # 非入口 / 非 GET / 其它路径返回 None
        self.assertIsNone(llm_entry.handle_local(_make_request("/v1/models")))
        self.assertIsNone(llm_entry.handle_local(_make_request(
            "/v1/models", method="POST",
            headers={"X-Aster-Entry": "llm"})))
        self.assertIsNone(llm_entry.handle_local(_make_request(
            "/v1/whatever", headers={"X-Aster-Entry": "llm"})))
        # 非 center 角色入口不生效
        imagehub.APP_ROLE = "node"
        self.assertIsNone(llm_entry.handle_local(_make_request(
            "/v1/models", headers={"X-Aster-Entry": "llm"})))
        self.assertFalse(llm_entry.is_entry(_make_request(
            "/v1/models", headers={"X-Aster-Entry": "llm"})))


class LlmEntryCenterTests(_EntryBase):
    def test_entry_only_center_role(self):
        # 直接调用：非 center 角色 is_entry 为假
        req = _make_request("/v1/models", headers={"X-Aster-Entry": "llm"})
        self.assertTrue(llm_entry.is_entry(req))
        for role in ("node", "standalone", "local"):
            imagehub.APP_ROLE = role
            self.assertFalse(llm_entry.is_entry(req), role)
        imagehub.APP_ROLE = "center"
        self.assertTrue(llm_entry.is_entry(req))

        # 中间件链路：center 生效并转发；非 center 不生效、不访问节点
        self._llm_server()
        headers = {**ENTRY, **self._session_headers(),
                   "Content-Type": "application/json"}
        body = b'{"model":"m1","messages":[]}'
        r = self.client.post("/v1/messages", content=body, headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(self.opener.requests), 1)
        self.opener.requests.clear()
        imagehub.APP_ROLE = "node"
        r2 = self.client.post("/v1/messages", content=body, headers=headers)
        self.assertIn(r2.status_code, (401, 404), r2.text)
        self.assertEqual(self.opener.requests, [])
        self.assertEqual(imagehub._forward_active_count(), 0)

    def test_legacy_routes_unchanged_without_entry_header(self):
        # 无入口头时旧路由行为不变：/v1/models 走本地图像模型清单
        headers = self._session_headers()
        r = self.client.get("/v1/models", headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        data = r.json()
        self.assertEqual(data["object"], "list")
        ids = [x["id"] for x in data["data"]]
        self.assertIn("qwen", ids)
        self.assertNotIn("m1", ids)
        # /api/status 本地只读路由（无入口头，匿名可读）
        r = self.client.get("/api/status")
        self.assertEqual(r.status_code, 200, r.text)
        status = r.json()
        for key in ("version", "loaded", "tls", "busy"):
            self.assertIn(key, status)
        # /v1/images/generations 仍按 IMG 域放置（无服务器 -> 503 no_candidate）
        r = self.client.post(
            "/v1/images/generations",
            content=b'{"prompt":"x","model":"qwen","size":"1024x1024"}',
            headers={**headers, "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(r.json().get("reason"), "no_candidate")
        # /api/status 本地路由会探本机 TTS 网关；这里只断言无 Agent 代理转发
        self.assertEqual(
            [x.full_url for x in self.opener.requests
             if "/agent/proxy/" in x.full_url], [])
        self.assertEqual(imagehub._path_domain("/v1/images/generations"),
                         "IMG")
        self.assertEqual(imagehub._forward_target("/v1/images/generations"),
                         ("PLACE", None, ""))
        self.assertTrue(imagehub._forward_is_read_only("/api/status", "GET"))
        self.assertFalse(imagehub._forward_is_read_only(
            "/v1/models", "GET", is_entry=True))

    def test_entry_denied_paths_404_no_placement_no_node(self):
        self._llm_server()
        headers = {**ENTRY, **self._session_headers(),
                   "Content-Type": "application/json"}
        for target in ("/load", "/load?x=1", "/sleep", "/wake_up",
                       "/reset_prefix_cache", "/scale_elastic_ep",
                       "/collective_rpc"):
            with self.subTest(target=target):
                r = self.client.post(
                    target, content=b'{"model":"m1"}', headers=headers)
                self.assertEqual(r.status_code, 404, (target, r.text))
                self.assertEqual(self.opener.requests, [])
                self._assert_nothing_placed()

    def test_entry_models_list_only_enabled_llm_models(self):
        srv_a = self._server(
            "srv-a", "192.168.0.70", "tok-a", gpus=(0, 1),
            domains={"LLM": {"enabled": True, "models": {
                "m1": self._llm_row("m1", gpus=(0, 1)),
                "m2": self._llm_row("m2", gpus=(0, 1), enabled=False,
                                    port=8002)}}})
        srv_b = self._server(
            "srv-b", "192.168.0.71", "tok-b", gpus=(2, 3),
            domains={"LLM": {"enabled": True, "models": {
                "m3": self._llm_row("m3", gpus=(2, 3), port=8003)}}})
        srv_disabled_domain = self._server(
            "srv-c", "192.168.0.72", "tok-c", gpus=(0, 1),
            domains={"LLM": {"enabled": False, "models": {
                "m4": self._llm_row("m4", gpus=(0, 1), port=8004)}}})
        srv_disabled = self._server(
            "srv-d", "192.168.0.73", "tok-d", gpus=(0, 1),
            domains={"LLM": {"enabled": True, "models": {
                "m5": self._llm_row("m5", gpus=(0, 1), port=8005)}}},
            enabled=False)
        srv_img = self._server(
            "srv-e", "192.168.0.74", "tok-e", gpus=(0, 1),
            domains={"IMG": {"enabled": True, "models": {
                "qwen": {"enabled": True, "gpus": [0, 1], "workers": 1,
                         "cards": 1, "concurrency": 1}}}})
        imagehub._settings["servers"] = [
            srv_a, srv_b, srv_disabled_domain, srv_disabled, srv_img]
        headers = {**ENTRY, **self._session_headers()}
        r = self.client.get("/v1/models", headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json(), {
            "object": "list",
            "data": [{"id": "m1"}, {"id": "m3"}]})
        r = self.client.get("/models", headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["data"], [{"id": "m1"}, {"id": "m3"}])
        r = self.client.get("/health", headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.opener.requests, [])
        self._assert_nothing_placed()

    def test_entry_empty_no_models_list_and_health(self):
        # 空操作：没有任何服务器配置 LLM 域时模型清单为空，不访问节点
        headers = {**ENTRY, **self._session_headers()}
        r = self.client.get("/v1/models", headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json(), {"object": "list", "data": []})
        r = self.client.get("/health", headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.opener.requests, [])
        self._assert_nothing_placed()

    def test_entry_get_without_models_400(self):
        self._llm_server()
        headers = {**ENTRY, **self._session_headers()}
        for target in ("/v1/whatever", "/v1/chat/completions", "/api/status"):
            with self.subTest(target=target):
                r = self.client.get(target, headers=headers)
                self.assertEqual(r.status_code, 400, (target, r.text))
                self.assertEqual(self.opener.requests, [])
                self._assert_nothing_placed()

    def test_entry_places_llm_domain_and_model_from_body(self):
        self._llm_server()
        seen = {}
        real_place = imagehub._cluster_place

        async def spy_place(domain, model, owner=None, **kwargs):
            seen["domain"] = domain
            seen["model"] = model
            return await real_place(domain, model, owner, **kwargs)

        body = b'{"model":"m1","messages":[{"role":"user","content":"hi"}]}'
        headers = {**ENTRY, **self._session_headers(),
                   "Content-Type": "application/json"}
        with mock.patch.object(imagehub, "_cluster_place", new=spy_place):
            r = self.client.post("/v1/chat/completions", content=body,
                                 headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(seen, {"domain": "LLM", "model": "m1"})
        self.assertEqual(len(self.opener.requests), 1)
        req = self.opener.requests[0]
        self.assertEqual(
            req.full_url,
            "http://192.168.0.70:5578/agent/proxy/5569/v1/chat/completions")
        self.assertEqual(req.get_method(), "POST")
        hdrs = {k.lower(): v for k, v in req.header_items()}
        self.assertEqual(hdrs["x-aster-model"], "m1")
        self.assertEqual(hdrs["x-aster-group-id"],
                         placement.make_group_id("LLM", [0, 1]))
        self.assertEqual(hdrs["x-aster-gpus"], "[0,1]")

    def test_entry_missing_model_400(self):
        self._llm_server()
        headers = {**ENTRY, **self._session_headers(),
                   "Content-Type": "application/json"}
        for body in (b"", b"{}", b'{"messages":[]}', b'{"model":123}',
                     b'{"model":null}'):
            with self.subTest(body=body):
                r = self.client.post("/v1/chat/completions", content=body,
                                     headers=headers)
                self.assertEqual(r.status_code, 400, r.text)
                self.assertEqual(self.opener.requests, [])
                self._assert_nothing_placed()
        # 只认请求体里的 model，query 的 model 不算
        r = self.client.post("/v1/messages?model=m1",
                             content=b'{"messages":[]}', headers=headers)
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(self.opener.requests, [])
        self._assert_nothing_placed()

    def test_entry_non_json_400(self):
        self._llm_server()
        headers = {**ENTRY, **self._session_headers(),
                   "Content-Type": "application/json"}
        for body in (b"{not json", b"plain text", b"[1,2,3]"):
            with self.subTest(body=body):
                r = self.client.post("/v1/messages", content=body,
                                     headers=headers)
                self.assertEqual(r.status_code, 400, r.text)
                self.assertEqual(self.opener.requests, [])
                self._assert_nothing_placed()
        # 非 JSON Content-Type（即使内容像 JSON）
        r = self.client.post(
            "/v1/messages", content=b'{"model":"m1"}',
            headers={**ENTRY, **self._session_headers(),
                     "Content-Type": "text/plain"})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(self.opener.requests, [])
        self._assert_nothing_placed()
        # multipart 表单带 model 也不是 JSON 请求体
        boundary = b"BB"
        multipart = (b"--" + boundary +
                     b"\r\nContent-Disposition: form-data; name=\"model\""
                     b"\r\n\r\nm1\r\n--" + boundary + b"--\r\n")
        r = self.client.post(
            "/v1/messages", content=multipart,
            headers={**ENTRY, **self._session_headers(),
                     "Content-Type": "multipart/form-data; boundary=BB"})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(self.opener.requests, [])
        self._assert_nothing_placed()
        # 读取失败（扫描器返回错误）也不挂起、不占槽
        async def failed_scan(request, spool, state):
            return {"ok": False, "error": "body_scan_failed"}
        with mock.patch.object(imagehub, "_forward_body_fields_async",
                               new=failed_scan):
            r = self.client.post(
                "/v1/messages", content=b'{"model":"m1"}',
                headers=headers)
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(self.opener.requests, [])
        self._assert_nothing_placed()

    def test_entry_unknown_model_400_and_empty_operation(self):
        headers = {**ENTRY, **self._session_headers(),
                   "Content-Type": "application/json"}
        # 空操作：没有任何 LLM 配置，带 model 的请求返回 400 unknown_model
        r = self.client.post("/v1/messages", content=b'{"model":"m1"}',
                             headers=headers)
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(r.json().get("reason"), "unknown_model")
        self.assertEqual(self.opener.requests, [])
        self._assert_nothing_placed()
        # 已配置 m1，未知 m2 与 IMG 模型名均 400 unknown_model，不放置不访问节点
        self._llm_server()
        for model in ("m2", "qwen"):
            with self.subTest(model=model):
                r = self.client.post(
                    "/v1/messages",
                    content=json.dumps({"model": model}).encode("utf-8"),
                    headers=headers)
                self.assertEqual(r.status_code, 400, r.text)
                self.assertEqual(r.json().get("reason"), "unknown_model")
                self.assertEqual(self.opener.requests, [])
                self._assert_nothing_placed()

    def test_entry_forward_passthrough(self):
        self._llm_server()
        self._seed_key("client-key", "client-token")
        resp_body = b'{"id":"msg_1","content":"ok"}'
        self.opener.response = _Resp(
            body=resp_body, status=201,
            headers={"Content-Type": "application/json",
                     "X-Upstream": "keep",
                     "X-Aster-Foo": "strip"})
        body = b'{"model":"m1","messages":[],"max_tokens":16}'
        forged = {
            "X-Aster-Placement-Id": "plc_forged",
            "X-Aster-Request-Id": "req_forged",
            "X-Aster-Attempt-Id": "att_forged",
            "X-Aster-Model": "forged-model",
            "X-Aster-Group-Id": "forged-group",
            "X-Aster-Gpus": "[9]",
            "X-Aster-Workers": "99",
            "X-Aster-Mem-Budget-Mb": "999",
            "X-Aster-Extra": "forged",
        }
        headers = {**ENTRY, **self._session_headers(), **forged,
                   "Content-Type": "application/json",
                   "Authorization": "Bearer client-token",
                   "X-Custom": "abc"}
        r = self.client.post("/v1/messages?beta=true&x=1", content=body,
                             headers=headers)
        self.assertEqual(r.status_code, 201, r.text)
        self.assertEqual(r.content, resp_body)
        self.assertEqual(r.headers.get("content-type"), "application/json")
        self.assertEqual(r.headers.get("x-upstream"), "keep")
        self.assertNotIn("x-aster-foo", r.headers)
        self.assertEqual(len(self.opener.requests), 1)
        req = self.opener.requests[0]
        self.assertEqual(
            req.full_url,
            "http://192.168.0.70:5578/agent/proxy/5569/v1/messages"
            "?beta=true&x=1")
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.data, body)
        items = list(req.header_items())
        by_low = {}
        for k, v in items:
            lk = k.lower()
            if lk.startswith("x-aster-"):
                self.assertNotIn(lk, by_low, f"重复受信头 {lk}")
            by_low[lk] = v
        self.assertEqual(by_low.get("authorization"), "Bearer client-token")
        self.assertEqual(by_low.get("x-custom"), "abc")
        self.assertEqual(by_low.get("content-length"), str(len(body)))
        self.assertEqual(by_low.get("x-aster-model"), "m1")
        self.assertRegex(by_low.get("x-aster-placement-id", ""),
                         r"^plc_[A-Za-z0-9._:-]+$")
        self.assertNotEqual(by_low.get("x-aster-placement-id"), "plc_forged")
        self.assertNotEqual(by_low.get("x-aster-request-id"), "req_forged")
        self.assertNotEqual(by_low.get("x-aster-attempt-id"), "att_forged")
        self.assertEqual(by_low.get("x-aster-group-id"),
                         placement.make_group_id("LLM", [0, 1]))
        self.assertEqual(by_low.get("x-aster-gpus"), "[0,1]")
        for absent in ("x-aster-extra", "x-aster-entry"):
            self.assertNotIn(absent, by_low)
        self.assertEqual(imagehub._forward_active_count(), 0)

    def test_entry_streaming_sse_passthrough(self):
        self._llm_server()
        events = [b'data: {"delta":"a"}\n\n', b'data: {"delta":"b"}\n\n',
                  b"data: [DONE]\n\n"]
        resp = _Resp(chunks=events, headers={
            "Content-Type": "text/event-stream"})
        self.opener.response = resp
        body = b'{"model":"m1","stream":true}'
        headers = {**ENTRY, **self._session_headers(),
                   "Content-Type": "application/json"}
        with self.client.stream("POST", "/v1/chat/completions",
                                content=body, headers=headers) as r:
            self.assertEqual(r.status_code, 200)
            self.assertTrue(
                r.headers.get("content-type", "").startswith(
                    "text/event-stream"))
            chunks = list(r.iter_bytes())
        self.assertEqual(b"".join(chunks), b"".join(events))
        self.assertGreaterEqual(resp.reads, len(events) + 1)
        self.assertEqual(
            self.opener.requests[0].full_url,
            "http://192.168.0.70:5578/agent/proxy/5569/v1/chat/completions")
        self.assertEqual(imagehub._forward_active_count(), 0)

    def test_entry_alias_listed_and_routed_to_canonical(self):
        row = dict(self._llm_row("m1", gpus=(0, 1)),
                   aliases=["glimmer-alias"])
        self._llm_server(models={"m1": row})
        r = self.client.get("/v1/models", headers=ENTRY)
        self.assertEqual(r.status_code, 200, r.text)
        ids = [x["id"] for x in r.json()["data"]]
        self.assertEqual(ids, ["glimmer-alias", "m1"])
        body = b'{"model":"glimmer-alias","messages":[]}'
        r = self.client.post("/v1/chat/completions", content=body,
                             headers={**ENTRY, "Content-Type":
                                      "application/json"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(self.opener.requests), 1)
        # 转发请求带正式模型名，请求体保持原样（别名）
        got = self.opener.requests[0]
        self.assertEqual(got.get_header("X-aster-model"), "m1")
        self.assertEqual(got.data, body)

    def test_entry_apikey_optional_empty_allowed(self):
        self._llm_server()
        body = b'{"model":"m1","messages":[]}'
        headers = {**ENTRY, "Content-Type": "application/json"}
        # apikey 可空：不带任何凭据也允许调用
        r = self.client.post("/v1/messages", content=body, headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(self.opener.requests), 1)
        self.assertEqual(imagehub._forward_active_count(), 0)
        # 模型清单与 /health 同样允许匿名
        r = self.client.get("/v1/models", headers=ENTRY)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn('"object":"list"', r.text)
        r = self.client.get("/health", headers=ENTRY)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn('"ok":true', r.text)
        self.assertEqual(len(self.opener.requests), 1)
        # 入口不校验调用方 API Key：任意 Authorization 也放行
        r = self.client.post(
            "/v1/messages", content=body,
            headers={**ENTRY, "Content-Type": "application/json",
                     "Authorization": "Bearer not-a-valid-key"})
        self.assertEqual(r.status_code, 200, r.text)
        # 有效 API Key 也正常
        key = "llm-entry-test-key-2026"
        self._seed_key("llm-user", key)
        r = self.client.post(
            "/v1/messages", content=body,
            headers={**ENTRY, "Content-Type": "application/json",
                     "Authorization": "Bearer " + key})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(self.opener.requests), 3)
        self.assertEqual(imagehub._forward_active_count(), 0)

    def test_entry_inflight_deploy_gate_not_idle(self):
        async def go():
            release = asyncio.Event()

            class _QP:
                def getlist(self, _k):
                    return []

            class SlowBodyRequest:
                def __init__(self):
                    self.url = SimpleNamespace(path="/v1/chat/completions")
                    self.method = "POST"
                    self.headers = {
                        "content-type": "application/json",
                        "x-aster-entry": "llm",
                    }
                    self.session = {}
                    self.query_params = _QP()

                async def stream(self):
                    await release.wait()
                    yield b'{"model":"m1"}'

            def call_next(req):
                raise AssertionError("call_next should not run")

            with mock.patch.object(imagehub, "_forward_auth_ok",
                                   return_value=False):
                task = asyncio.create_task(imagehub._center_forward(
                    SlowBodyRequest(), call_next))
                await asyncio.sleep(0.05)
                self.assertFalse(task.done())
                self.assertEqual(imagehub._forward_active_count(), 1)
                r_gate = await asyncio.to_thread(
                    lambda: self.client.get(
                        "/api/cluster/deploy-gate/status",
                        headers={"X-Admin-Token": ADMIN_TOKEN}))
                self.assertEqual(r_gate.status_code, 200, r_gate.text)
                self.assertIs(r_gate.json()["idle"], False)
                release.set()
                r = await task
            self.assertIn(r.status_code, (400, 503))
            self.assertEqual(imagehub._forward_active_count(), 0)

        asyncio.run(go())
        self.assertEqual(self.opener.requests, [])

    def test_entry_method_not_allowed_405(self):
        self._llm_server()
        headers = {**ENTRY, **self._session_headers(),
                   "Content-Type": "application/json"}
        for method in ("PUT", "DELETE", "PATCH"):
            with self.subTest(method=method):
                r = self.client.request(
                    method, "/v1/messages?x=1", content=b'{"model":"m1"}',
                    headers=headers)
                self.assertEqual(r.status_code, 405, r.text)
                self.assertEqual(r.json().get("detail"),
                                 "LLM 入口只支持 GET 和 POST")
                self.assertEqual(self.opener.requests, [])
                self._assert_nothing_placed()

    # ---- 节点 LLM 单元清单路由 ----
    def test_server_llm_units_requires_admin(self):
        srv = self._server("srv-70", "192.168.0.70", "tok-70")
        imagehub._settings["servers"] = [srv]
        r = self.client.get("/api/servers/srv-70/llm/units")
        self.assertEqual(r.status_code, 403, r.text)
        r = self.client.get("/api/servers/srv-70/llm/units",
                            headers=self._session_headers())
        self.assertEqual(r.status_code, 403, r.text)
        self.assertEqual(self.opener.requests, [])

    def test_server_llm_units_proxy_and_failures(self):
        srv = self._server("srv-70", "192.168.0.70", "tok-70")
        imagehub._settings["servers"] = [srv]
        admin = {"X-Admin-Token": ADMIN_TOKEN}
        units = [{"name": "a.service", "state": "active"},
                 {"name": "b.service", "state": "inactive"}]
        self.opener.response = _Resp(
            body=json.dumps({"ok": True, "units": units}).encode("utf-8"))
        r = self.client.get("/api/servers/srv-70/llm/units", headers=admin)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json(), {"ok": True, "units": units})
        self.assertEqual(len(self.opener.requests), 1)
        req = self.opener.requests[0]
        self.assertEqual(
            req.full_url,
            "http://192.168.0.70:5578/agent/proxy/5569"
            "/api/internal/llm/units")
        self.assertEqual(req.get_method(), "GET")
        hdrs = {k.lower(): v for k, v in req.header_items()}
        self.assertEqual(hdrs.get("x-agent-token"), "tok-70")

        failures = []
        failures.append(urllib.error.HTTPError(
            req.full_url, 404, "Not Found", {}, io.BytesIO(b"")))
        failures.append(urllib.error.URLError("connection refused"))
        failures.append(_Resp(body=b"<html>not json</html>", status=200))
        failures.append(_Resp(body=b'{"ok":true,"units":"bad"}', status=200))
        failures.append(_Resp(
            body=b'{"ok":true,"units":[{"name":1,"state":"active"}]}',
            status=200))
        failures.append(_Resp(body=b'{"ok":true}', status=200))
        failures.append(_Resp(body=b'{"ok":false,"error":"x"}', status=200))
        failures.append(_Resp(body=b'{"ok":true,"units":[]}', status=500))
        for bad in failures:
            with self.subTest(bad=type(bad).__name__):
                self.opener.error = bad if isinstance(bad, Exception) else None
                self.opener.response = None if isinstance(bad, Exception) else bad
                r = self.client.get("/api/servers/srv-70/llm/units",
                                    headers=admin)
                self.assertEqual(r.status_code, 200, r.text)
                data = r.json()
                self.assertIs(data.get("ok"), False)
                self.assertEqual(data.get("units"), [])
                self.assertIsInstance(data.get("error"), str)
                self.assertTrue(data.get("error"))

    def test_server_llm_units_empty_ok_list_passthrough(self):
        srv = self._server("srv-70", "192.168.0.70", "tok-70")
        imagehub._settings["servers"] = [srv]
        self.opener.response = _Resp(body=b'{"ok":true,"units":[]}')
        r = self.client.get("/api/servers/srv-70/llm/units",
                            headers={"X-Admin-Token": ADMIN_TOKEN})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json(), {"ok": True, "units": []})


if __name__ == "__main__":
    unittest.main()
