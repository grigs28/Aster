"""Task10：OCR/PADDLEOCR 中心命名空间路由、前缀剥离与中心放置转发测试。"""
import base64
import copy
import io
import json
import os
import tempfile
import time
import unittest
import urllib.parse
import zipfile
from pathlib import Path
from unittest import mock
from urllib.parse import unquote

from itsdangerous import TimestampSigner

TMP = tempfile.mkdtemp(prefix="imagehub-ocr-center-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import app as imagehub  # noqa: E402
import placement  # noqa: E402
from fastapi import Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "docs" / "contracts" / "ocr-paddleocr-routes.json"
SESSION_COOKIE = "imagehub_session"
PG_ENV = ("IMAGEHUB_PG_HOST", "IMAGEHUB_PG_PORT", "IMAGEHUB_PG_USER",
          "IMAGEHUB_PG_PASSWORD", "IMAGEHUB_PG_DB", "IMAGEHUB_PG_SCHEMA",
          "IMAGEHUB_PG_DSN")


def _session_cookie(user):
    data = base64.b64encode(json.dumps({"user": user}).encode("utf-8"))
    return TimestampSigner(str(imagehub.SESSION_SECRET)).sign(data).decode()


def _make_request(target, method="GET", body=b"", headers=None):
    base, sep, query = target.partition("?")
    raw_path = base.encode("utf-8")
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": method, "scheme": "http", "path": unquote(base),
        "raw_path": raw_path,
        "query_string": query.encode("latin-1") if sep else b"",
        "headers": [(k.lower().encode("latin-1"),
                     str(v).encode("latin-1"))
                    for k, v in (headers or {}).items()],
        "client": ("127.0.0.1", 40000),
        "server": ("127.0.0.1", 5569),
        "session": {},
    }
    sent = {"done": False}

    async def receive():
        if sent["done"]:
            return {"type": "http.disconnect"}
        sent["done"] = True
        return {"type": "http.request", "body": body, "more_body": False}
    return Request(scope, receive)


class _Resp:
    status = 200
    headers = {"Content-Type": "application/json"}

    def __init__(self, body=b'{"ok":true}', status=200, headers=None):
        self.status = status
        self._buf = body
        self.headers = headers or {"Content-Type": "application/json"}

    def read(self, n=-1):
        if not self._buf:
            return b""
        if n is None or n < 0 or n >= len(self._buf):
            out, self._buf = self._buf, b""
            return out
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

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

    def open(self, req, timeout=None):
        self.requests.append(req)
        if self.response is not None:
            resp = self.response
            if callable(resp):
                return resp(req)
            # 每次返回独立响应对象
            clone = _Resp(resp._buf, resp.status, dict(resp.headers))
            return clone
        return _Resp()


class _CenterBase(unittest.TestCase):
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
        }
        with imagehub._agent_status_lock:
            self._old_agent = copy.deepcopy(imagehub._agent_status)
        for k in PG_ENV:
            os.environ.pop(k, None)
        self._tmpdir = tempfile.TemporaryDirectory(prefix="ocr-center-case-")
        imagehub.DB_PATH = os.path.join(self._tmpdir.name, "imagehub.db")
        imagehub._schema_ready = False
        imagehub._cluster_ready = False
        imagehub._cluster_sweeper = None
        imagehub._CLUSTER_OBJECTS_SCHEMA_KEY = None
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_status.clear()
        imagehub._CLUSTER_LEASE_SHAPES_CACHE = None
        with imagehub._agent_status_lock:
            imagehub._agent_status.clear()
        imagehub._cluster_placement_reset_state()
        imagehub._settings.clear()
        imagehub._settings.update({
            "servers": [], "reserved_gpus": [], "local_domains": {},
            "img_models": {}, "tts_models": {}, "asr_models": {},
            "ocr_models": {}, "paddleocr_models": {},
            "local_agent_token_hash": "",
            "queue_limit": 500, "queue_timeout": 2,
        })
        imagehub.APP_ROLE = "center"
        imagehub.IDENTITY_KEY = "identity-test-key-0123456789abcdef-2026"
        self.opener = _Opener()
        self.patches = [
            mock.patch.object(imagehub, "_AGENT_OPENER", self.opener),
            mock.patch.object(imagehub, "_fwd_tokens",
                              side_effect=lambda: self._tokens),
            mock.patch.object(imagehub, "_queue_timeout", return_value=0.2),
        ]
        for p in self.patches:
            p.start()
        self._tokens = {}
        self.client = TestClient(imagehub.app)

    def tearDown(self):
        time.sleep(0.05)
        for p in reversed(self.patches):
            p.stop()
        imagehub._cluster_placement_reset_state()
        imagehub.APP_ROLE = self._old["role"]
        imagehub.IDENTITY_KEY = self._old["identity_key"]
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
        self._tmpdir.cleanup()

    def _server(self, sid, address, token, gpus=(0, 1), domains=None):
        srv = {
            "id": sid, "label": sid, "address": address, "agent_port": 5578,
            "enabled": True, "drain": False,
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

    def _heartbeat(self, sid, domain, model, gpus=(0,), **hw):
        entry = {
            "model": model,
            "group_id": placement.make_group_id(domain, model, list(gpus)),
            "active": 0, "queue": 0, "oldest_wait_s": 0.0,
            "workers": 1, "available": True, "loaded": False,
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

    def _ocr_server(self, sid="srv-70", address="192.168.0.70",
                    token="tok-70", gpus=(0, 1, 2)):
        domains = {
            "OCR": {"enabled": True, "models": {
                "mineru": {"enabled": True, "gpus": list(gpus),
                           "workers": 1, "cards": 1, "concurrency": 1}}},
            "PADDLEOCR": {"enabled": True, "models": {
                "vl": {"enabled": True, "gpus": [gpus[1]], "workers": 1,
                       "cards": 1, "concurrency": 1},
                "v6": {"enabled": True, "gpus": [gpus[2]], "workers": 1,
                       "cards": 1, "concurrency": 1}}},
        }
        srv = self._server(sid, address, token, gpus=gpus, domains=domains)
        imagehub._settings["servers"] = [srv]
        self._agent(sid)
        self._heartbeat(sid, "OCR", "mineru", gpus=(gpus[0],))
        self._heartbeat(sid, "PADDLEOCR", "vl", gpus=(gpus[1],))
        self._heartbeat(sid, "PADDLEOCR", "v6", gpus=(gpus[2],))
        return srv

    def _img_server(self, sid="srv-a", address="192.168.0.70",
                    token="tok-a", gpus=(0, 1)):
        domains = {
            "IMG": {"enabled": True, "models": {
                "qwen": {"enabled": True, "gpus": list(gpus),
                         "workers": 1, "cards": 1, "concurrency": 1}}},
        }
        srv = self._server(sid, address, token, gpus=gpus, domains=domains)
        if imagehub._server_cfg_by_id(sid) is None:
            imagehub._settings["servers"].append(srv)
        self._agent(sid)
        self._heartbeat(sid, "IMG", "qwen", gpus=(gpus[0],))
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

    def _insert_object(self, object_id=None, *, server_id="srv-70",
                       domain="OCR", kind="task", local_id="legacy-task-1",
                       local_path=None, owner="user:1", status="done",
                       created_at=None):
        import uuid
        if object_id is None:
            object_id = "obj_" + uuid.uuid4().hex
        if local_path is None:
            if domain == "OCR":
                local_path = f"/api/task/{local_id}"
            else:
                local_path = f"/{kind}/{local_id}"
        conn = imagehub.db()
        try:
            imagehub._cluster_objects_ensure_schema(conn)
            now = float(created_at if created_at is not None else time.time())
            conn.execute(
                "INSERT INTO cluster_objects(object_id,server_id,domain,kind,"
                "local_id,local_path,owner,status,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (object_id, server_id, domain, kind, local_id, local_path,
                 owner, status, now, now))
            conn.commit()
        finally:
            conn.close()
        return object_id


class OcrRouteMappingTests(unittest.TestCase):
    def test_app_route_table_matches_machine_contract_exactly(self):
        contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
        routes = contract["routes"]
        self.assertEqual(len(imagehub._OCR_PADDLE_ROUTE_TABLE), len(routes))
        by_key = {(r["method"], r["path"]): r
                  for r in imagehub._OCR_PADDLE_ROUTE_TABLE}
        for route in routes:
            key = (route["method"], route["path"])
            self.assertIn(key, by_key)
            app_route = by_key[key]
            for field in ("version", "method", "path", "upstream_path",
                          "domain", "model", "kind", "target_port",
                          "auth", "object_kind"):
                self.assertEqual(app_route.get(field), route.get(field),
                                 (key, field))
            sample = (route["path"]
                      .replace("{id}", "sample-id")
                      .replace("{path:path}", "dir/a%20b.txt"))
            matched = imagehub._ocr_route_match(route["method"], unquote(sample))
            self.assertIsNotNone(matched, sample)
            self.assertEqual(matched["path"], route["path"])
            self.assertEqual(matched["kind"], route["kind"])
            self.assertEqual(matched["model"], route["model"])
            self.assertEqual(matched["target_port"], route["target_port"])

    def test_ocr_paddle_route_classification_and_unknown_fail_closed(self):
        self.assertEqual(
            {r["kind"] for r in imagehub._OCR_PADDLE_ROUTE_TABLE},
            {"work", "read", "aggregate", "static", "health"})
        work = {(r["domain"], r["path"]): r["model"]
                for r in imagehub._OCR_PADDLE_ROUTE_TABLE
                if r["kind"] == "work"}
        self.assertEqual(work, {
            ("OCR", "/ocr/mineru/file_parse"): "mineru",
            ("OCR", "/ocr/mineru/api/upload_with_progress"): "mineru",
            ("OCR", "/ocr/mineru/api/queue/start"): "mineru",
            ("PADDLEOCR", "/paddleocr/layout-parsing"): "vl",
            ("PADDLEOCR", "/paddleocr/ocr"): "v6",
        })
        pa_health = imagehub._ocr_route_match("GET", "/paddleocr/health")
        self.assertIsNone(pa_health["model"])
        self.assertEqual(pa_health["target_port"], 5562)
        for method, path in (
                ("DELETE", "/ocr/mineru/api/task/t1"),
                ("POST", "/ocr/mineru/api/tasks"),
                ("GET", "/ocr/mineru/file_parse"),
                ("GET", "/ocr/mineru/unknown"),
                ("GET", "/paddleocr/unknown"),
                ("POST", "/paddleocr/health"),
                ("GET", "/ocr/mineru/../api/version")):
            self.assertIsNone(imagehub._ocr_route_match(method, path),
                              (method, path))
        self.assertEqual(imagehub._path_domain("/"), "")
        self.assertIsNone(imagehub._ocr_route_match("GET", "/"))
        self.assertIsNone(imagehub._ocr_route_match("GET", "/api/version"))


class OcrNamespacePathTests(unittest.TestCase):
    def test_prefix_strip_preserves_percent_encoding_and_query(self):
        req = _make_request(
            "/ocr/mineru/output/raw/a%20b%E4%B8%AD%2Fc.png?x=1%2B2&y=%E4%B8%AD")
        raw = imagehub._forward_namespace_raw_path(
            req, "/ocr/mineru", "/output/raw/a b中/c.png")
        self.assertEqual(raw, "/output/raw/a%20b%E4%B8%AD%2Fc.png")
        self.assertEqual(imagehub._forward_raw_query(req), "x=1%2B2&y=%E4%B8%AD")
        req2 = _make_request("/paddleocr/layout-parsing?x=a%20b")
        self.assertEqual(
            imagehub._forward_namespace_raw_path(
                req2, "/paddleocr", "/layout-parsing"),
            "/layout-parsing")
        self.assertEqual(imagehub._forward_raw_query(req2), "x=a%20b")
        req3 = _make_request("/ocr/mineru/")
        self.assertEqual(
            imagehub._forward_namespace_raw_path(req3, "/ocr/mineru", "/"), "/")

    def test_encoded_prefix_mismatch_fails_closed_400(self):
        req = _make_request("/%6Fcr/mineru/health")
        with self.assertRaises(imagehub._ForwardRouteError) as ctx:
            imagehub._forward_namespace_raw_path(
                req, "/ocr/mineru", "/health")
        self.assertEqual(ctx.exception.status_code, 400)


class OcrCenterForwardTests(_CenterBase):
    def test_ocr_work_and_paddle_work_forward_to_contract_ports(self):
        self._ocr_server()
        headers = self._session_headers()
        body = b'{"file":"x.pdf","prompt":"hello"}'
        r = self.client.post("/ocr/mineru/file_parse?x=1%2B2",
                             content=body,
                             headers={**headers,
                                      "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(self.opener.requests), 1)
        req = self.opener.requests[0]
        self.assertEqual(
            req.full_url,
            "http://192.168.0.70:5578/agent/proxy/5555/file_parse?x=1%2B2")
        self.assertEqual(req.get_method(), "POST")
        hdrs = {k.lower(): v for k, v in req.header_items()}
        self.assertEqual(int(hdrs["content-length"]), len(body))
        self.assertEqual(hdrs["x-aster-model"], "mineru")
        self.assertEqual(hdrs["x-aster-group-id"],
                         placement.make_group_id("OCR", "mineru", [0]))
        r2 = self.client.post("/paddleocr/layout-parsing",
                              content=b'{"file":"a.png"}',
                              headers={**headers,
                                       "Content-Type": "application/json"})
        self.assertEqual(r2.status_code, 200, r2.text)
        req2 = self.opener.requests[-1]
        self.assertEqual(
            req2.full_url,
            "http://192.168.0.70:5578/agent/proxy/5562/layout-parsing")
        hdrs2 = {k.lower(): v for k, v in req2.header_items()}
        self.assertEqual(hdrs2["x-aster-model"], "vl")
        r3 = self.client.post("/paddleocr/ocr",
                              content=b'{"file":"a.png"}',
                              headers={**headers,
                                       "Content-Type": "application/json"})
        self.assertEqual(r3.status_code, 200, r3.text)
        req3 = self.opener.requests[-1]
        self.assertEqual(
            req3.full_url,
            "http://192.168.0.70:5578/agent/proxy/5562/ocr")
        hdrs3 = {k.lower(): v for k, v in req3.header_items()}
        self.assertEqual(hdrs3["x-aster-model"], "v6")

    def test_ocr_health_version_static_rewrite_namespace_prefix(self):
        self._ocr_server()
        headers = self._session_headers()
        for target, expected in (
                ("/ocr/mineru/health?probe=1",
                 "http://192.168.0.70:5578/agent/proxy/5555/health?probe=1"),
                ("/ocr/mineru/api/version",
                 "http://192.168.0.70:5578/agent/proxy/5555/api/version"),
                ("/ocr/mineru/",
                 "http://192.168.0.70:5578/agent/proxy/5555/")):
            r = self.client.get(target, headers=headers)
            self.assertEqual(r.status_code, 200, (target, r.text))
            self.assertEqual(self.opener.requests[-1].full_url, expected)
        r = self.client.get("/paddleocr/health", headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        req = self.opener.requests[-1]
        self.assertEqual(
            req.full_url,
            "http://192.168.0.70:5578/agent/proxy/5562/health")
        # I4：read/health/static 不预分配租约、不注入要求 adopt 的 placement 头
        hdrs = {k.lower(): v for k, v in req.header_items()}
        self.assertFalse(any(k.startswith("x-aster-") for k in hdrs), hdrs)
        mgr = imagehub._get_placement_manager()
        self.assertEqual(mgr.waiting_count(), 0)
        self.assertEqual(list(mgr._placements.values()), [])
        self.assertEqual(imagehub._cluster_leases, {})

    def test_unknown_and_pending_delete_ocr_paths_fail_closed_404(self):
        self._ocr_server()
        headers = self._session_headers()
        for method, target in (
                ("GET", "/ocr/mineru/unknown"),
                ("DELETE", "/ocr/mineru/api/task/t1"),
                ("GET", "/ocr/mineru/../api/version"),
                ("GET", "/paddleocr/unknown"),
                ("POST", "/ocr/mineru/api/tasks")):
            r = self.client.request(method, target, headers=headers)
            self.assertEqual(r.status_code, 404, (method, target, r.text))
        self.assertEqual(self.opener.requests, [])


class OcrAuthAndObjectTests(_CenterBase):
    def test_anonymous_401_on_all_ocr_paddle_routes_no_upstream(self):
        self._ocr_server()
        contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
        for route in contract["routes"]:
            path = (route["path"].replace("{id}", "some-id")
                    .replace("{path:path}", "dir/file.txt"))
            kwargs = {}
            if route["method"] == "POST":
                kwargs = {"content": b'{"x":1}',
                          "headers": {"Content-Type": "application/json"}}
            r = self.client.request(route["method"], path, **kwargs)
            self.assertEqual(r.status_code, 401,
                             (route["method"], path, r.text))
        self.assertEqual(self.opener.requests, [])

    def test_sso_session_and_api_key_accepted_for_ocr_namespace(self):
        self._ocr_server()
        key = "ocr-test-key-2026"
        self._seed_key("ocr-user", key)
        headers = self._session_headers()
        r = self.client.get("/ocr/mineru/health", headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(self.opener.requests), 1)
        r = self.client.get("/ocr/mineru/health",
                            headers={"Authorization": "Bearer " + key})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(self.opener.requests), 2)
        for path in ("/ocr/mineru/api/version", "/paddleocr/health"):
            r = self.client.get(path,
                                headers={"X-Api-Key": key})
            self.assertEqual(r.status_code, 200, (path, r.text))
        self.assertEqual(len(self.opener.requests), 4)

    def test_client_forged_trusted_headers_stripped_and_placement_injected(self):
        self._ocr_server()
        headers = self._session_headers()
        forged = {
            "X-Aster-Placement-Id": "plc_forged",
            "X-Aster-Request-Id": "req_forged",
            "X-Aster-Attempt-Id": "att_forged",
            "X-Aster-Model": "forged-model",
            "X-Aster-Group-Id": "forged-group",
            "X-Aster-Gpus": "[9]",
            "X-Aster-Workers": "99",
            "X-Aster-Mem-Budget-Mb": "999",
            "x-aster-extra": "forged",
        }
        r = self.client.post(
            "/ocr/mineru/file_parse",
            content=b'{"x":1}',
            headers={**headers, **forged,
                     "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 200, r.text)
        req = self.opener.requests[0]
        items = list(req.header_items())
        aster = [(k.lower(), v) for k, v in items
                 if k.lower().startswith("x-aster-")]
        by_name = {}
        for k, v in aster:
            self.assertNotIn(k, by_name, f"duplicate trusted header {k}")
            by_name[k] = v
        self.assertRegex(by_name["x-aster-placement-id"],
                         r"^plc_[A-Za-z0-9._:-]+$")
        self.assertNotEqual(by_name["x-aster-placement-id"], "plc_forged")
        self.assertNotEqual(by_name["x-aster-request-id"], "req_forged")
        self.assertNotEqual(by_name["x-aster-attempt-id"], "att_forged")
        self.assertEqual(by_name["x-aster-model"], "mineru")
        self.assertEqual(by_name["x-aster-group-id"],
                         placement.make_group_id("OCR", "mineru", [0]))
        self.assertEqual(json.loads(by_name["x-aster-gpus"]), [0])
        self.assertEqual(by_name["x-aster-workers"], "1")
        self.assertEqual(by_name["x-aster-mem-budget-mb"], "0")
        self.assertNotIn("x-aster-extra", by_name)

    def _two_ocr_servers(self):
        self._ocr_server("srv-70", "192.168.0.70", "tok-70",
                         gpus=(0, 1, 2))
        srv71 = self._server(
            "srv-71", "192.168.0.71", "tok-71", gpus=(0, 1, 2),
            domains={
                "OCR": {"enabled": True, "models": {
                    "mineru": {"enabled": True, "gpus": [0, 1, 2],
                               "workers": 1, "cards": 1, "concurrency": 1}}},
                "PADDLEOCR": {"enabled": True, "models": {
                    "vl": {"enabled": True, "gpus": [0], "workers": 1,
                           "cards": 1, "concurrency": 1},
                    "v6": {"enabled": True, "gpus": [1], "workers": 1,
                           "cards": 1, "concurrency": 1}}},
            })
        imagehub._settings["servers"].append(srv71)
        self._agent("srv-71")
        self._heartbeat("srv-71", "OCR", "mineru", gpus=(0,))
        self._heartbeat("srv-71", "PADDLEOCR", "vl", gpus=(0,))
        # 71 压力更高，贪心打分更偏向 70；对象硬约束仍必须去对象所在节点
        self._heartbeat("srv-70", "OCR", "mineru", gpus=(0,), active=0)

    def test_ocr_task_read_resolves_global_object_and_origin_server(self):
        self._two_ocr_servers()
        # 把对象放在 71（非最优候选），输入位置是硬约束
        oid = self._insert_object(
            server_id="srv-71", kind="task", local_id="legacy-task-1",
            local_path="/api/task/legacy-task-1", owner="user:1")
        headers = self._session_headers()
        r = self.client.get(f"/ocr/mineru/api/task/{oid}", headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        req = self.opener.requests[-1]
        self.assertEqual(
            req.full_url,
            "http://192.168.0.71:5578/agent/proxy/5555/api/task/legacy-task-1")
        hdrs = {k.lower(): v for k, v in req.header_items()}
        self.assertFalse(any(k.startswith("x-aster-") for k in hdrs), hdrs)
        # 另一个普通用户越权不可读且不触达上游
        before = len(self.opener.requests)
        other = self._session_headers({"id": "2", "username": "bob",
                                       "is_admin": False})
        r2 = self.client.get(f"/ocr/mineru/api/task/{oid}", headers=other)
        self.assertIn(r2.status_code, (403, 404), r2.text)
        self.assertEqual(len(self.opener.requests), before)
        # 未知对象/错误域对象 fail-closed 404
        r3 = self.client.get("/ocr/mineru/api/task/obj_" + "0" * 32,
                             headers=headers)
        self.assertEqual(r3.status_code, 404)
        img_oid = self._insert_object(
            domain="IMG", kind="task", local_id="x", local_path="/x",
            owner="user:1", server_id="srv-70")
        r4 = self.client.get(f"/ocr/mineru/api/task/{img_oid}",
                             headers=headers)
        self.assertEqual(r4.status_code, 404)
        self.assertEqual(len(self.opener.requests), before)

    def test_ocr_legacy_local_id_unique_and_ambiguous_fail_closed(self):
        self._two_ocr_servers()
        self._insert_object(server_id="srv-71", kind="task",
                            local_id="legacy-task-1", owner="user:1")
        headers = self._session_headers()
        r = self.client.get("/ocr/mineru/api/task/legacy-task-1",
                            headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(self.opener.requests[-1].full_url.startswith(
            "http://192.168.0.71:5578/agent/proxy/5555/api/task/legacy-task-1"))
        other = self._session_headers({"id": "2", "username": "bob",
                                       "is_admin": False})
        r2 = self.client.get("/ocr/mineru/api/task/legacy-task-1",
                             headers=other)
        self.assertIn(r2.status_code, (403, 404))
        # 管理员可见重复本地标识 => fail-closed 409，不猜节点
        self._insert_object(server_id="srv-70", kind="task",
                            local_id="legacy-task-1", owner="user:1")
        admin = self._session_headers({"id": "9", "username": "root",
                                       "is_admin": True})
        before = len(self.opener.requests)
        r3 = self.client.get("/ocr/mineru/api/task/legacy-task-1",
                             headers=admin)
        self.assertEqual(r3.status_code, 409, r3.text)
        self.assertEqual(len(self.opener.requests), before)

    def test_ocr_download_assets_output_query_and_path_rewrite(self):
        self._two_ocr_servers()
        owner = "user:1"
        zip_oid = self._insert_object(
            server_id="srv-71", kind="zip", local_id="zip-7",
            local_path="/api/download_zip?task_id=zip-7", owner=owner)
        asset_oid = self._insert_object(
            server_id="srv-71", kind="asset", local_id="file-3",
            local_path="/asset?object_id=file-3", owner=owner)
        files_oid = self._insert_object(
            server_id="srv-71", kind="asset", local_id="file-9",
            local_path="/api/v1/files/file-9/assets", owner=owner)
        out_oid = self._insert_object(
            server_id="srv-71", kind="output", local_id="res-5",
            local_path="/output/raw/res-5/img a.png", owner=owner)
        headers = self._session_headers()
        r = self.client.get(
            f"/ocr/mineru/api/download_zip?task_id={zip_oid}&x=1%2B2",
            headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(
            self.opener.requests[-1].full_url,
            "http://192.168.0.71:5578/agent/proxy/5555/api/download_zip?"
            "task_id=zip-7&x=1%2B2")
        r = self.client.get(
            f"/ocr/mineru/asset?object_id={asset_oid}&path=a%20b.png",
            headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(
            self.opener.requests[-1].full_url,
            "http://192.168.0.71:5578/agent/proxy/5555/asset?"
            "object_id=file-3&path=a%20b.png")
        r = self.client.get(
            f"/ocr/mineru/api/v1/files/{files_oid}/assets",
            headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(
            self.opener.requests[-1].full_url,
            "http://192.168.0.71:5578/agent/proxy/5555/api/v1/files/"
            "file-9/assets")
        r = self.client.get(
            f"/ocr/mineru/output/raw/{out_oid}/img%20a.png",
            headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(
            self.opener.requests[-1].full_url,
            "http://192.168.0.71:5578/agent/proxy/5555/output/raw/"
            "res-5/img%20a.png")
        # 无定位字段/对象不存在 fail-closed 404，不触达上游
        before = len(self.opener.requests)
        for target in ("/ocr/mineru/api/download_zip?x=1",
                       "/ocr/mineru/asset?object_id=obj_" + "0" * 32,
                       "/ocr/mineru/api/task/obj_" + "0" * 32):
            r = self.client.get(target, headers=headers)
            self.assertEqual(r.status_code, 404, (target, r.text))
        self.assertEqual(len(self.opener.requests), before)

    def test_ocr_work_route_input_locator_is_hard_constraint(self):
        self._two_ocr_servers()
        upload_oid = self._insert_object(
            server_id="srv-71", kind="upload", local_id="up-1",
            local_path="/api/upload_with_progress/up-1", owner="user:1")
        headers = self._session_headers()
        r = self.client.post(
            "/ocr/mineru/api/queue/start",
            json={"object_id": upload_oid},
            headers={**headers, "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(self.opener.requests[-1].full_url.startswith(
            "http://192.168.0.71:5578/agent/proxy/5555/api/queue/start"))
        before = len(self.opener.requests)
        r = self.client.post(
            "/ocr/mineru/api/queue/start",
            json={"object_id": "obj_" + "0" * 32},
            headers={**headers, "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 404, r.text)
        self.assertEqual(len(self.opener.requests), before)

    def test_ocr_tasks_aggregate_owner_filtered_json_contract(self):
        self._ensure = None
        id_a1 = self._insert_object(
            owner="user:1", kind="task", local_id="a1",
            local_path="/api/task/a1", status="done", created_at=100.0)
        id_a2 = self._insert_object(
            owner="user:1", kind="task", local_id="a2",
            local_path="/api/task/a2", status="queued", created_at=200.0)
        id_b1 = self._insert_object(
            owner="user:2", kind="task", local_id="b1",
            local_path="/api/task/b1", status="done", created_at=150.0)
        id_old = self._insert_object(
            owner=None, kind="task", local_id="old1",
            local_path="/api/task/old1", status="done", created_at=50.0)
        h_a = self._session_headers()
        h_b = self._session_headers({"id": "2", "username": "bob",
                                     "is_admin": False})
        h_admin = self._session_headers({"id": "9", "username": "root",
                                         "is_admin": True})
        r = self.client.get("/ocr/mineru/api/tasks", headers=h_a)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn("private", r.headers.get("cache-control", ""))
        d = r.json()
        self.assertTrue(d["ok"])
        self.assertEqual(d["total"], 2)
        self.assertEqual([t["object_id"] for t in d["tasks"]],
                         [id_a2, id_a1])
        for t in d["tasks"]:
            self.assertEqual(t["id"], t["object_id"])
            self.assertEqual(t["task_id"], t["object_id"])
            self.assertEqual(t["server_id"], "srv-70")
            self.assertEqual(t["url"],
                             f"/ocr/mineru/api/task/{t['object_id']}")
        d_b = self.client.get("/ocr/mineru/api/tasks", headers=h_b).json()
        self.assertEqual(d_b["total"], 1)
        self.assertEqual([t["object_id"] for t in d_b["tasks"]], [id_b1])
        d_admin = self.client.get("/ocr/mineru/api/tasks",
                                  headers=h_admin).json()
        self.assertEqual(d_admin["total"], 4)
        self.assertEqual([t["object_id"] for t in d_admin["tasks"]],
                         [id_a2, id_b1, id_a1, id_old])
        # 分页
        d_page = self.client.get("/ocr/mineru/api/tasks?limit=1&offset=1",
                                 headers=h_admin).json()
        self.assertEqual(d_page["total"], 4)
        self.assertEqual([t["object_id"] for t in d_page["tasks"]],
                         [id_b1])
        self.assertEqual(self.opener.requests, [])


def _trusted_from_request(req):
    out = {}
    for k, v in req.header_items():
        lk = k.lower()
        if lk.startswith("x-aster-"):
            out[lk] = v
    return out


def _adopt_payload(req, **overrides):
    t = _trusted_from_request(req)
    payload = {
        "placement_id": t["x-aster-placement-id"],
        "request_id": t["x-aster-request-id"],
        "attempt_id": t["x-aster-attempt-id"],
        "domain": "IMG",
        "model": t["x-aster-model"],
        "group_id": t["x-aster-group-id"],
        "gpus": json.loads(t["x-aster-gpus"]),
        "workers": int(t["x-aster-workers"]),
        "mem_budget_mb": int(t["x-aster-mem-budget-mb"]),
    }
    payload.update(overrides)
    return payload


class CenterPlacementBehaviorTests(_CenterBase):
    def test_aster_root_and_version_unchanged(self):
        self._ocr_server()
        self._img_server()
        r = self.client.get("/api/version")
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["name"], "Aster")
        self.assertEqual(d["version"], imagehub.APP_VERSION)
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(imagehub.APP_VERSION, r.text)
        self.assertEqual(self.opener.requests, [])

    def test_sent_failure_never_retries_to_second_candidate_or_releases_group(self):
        self._img_server("srv-a", "192.168.0.70", "tok-a", gpus=(0, 1))
        srv_b = self._img_server("srv-b", "192.168.0.71", "tok-b",
                                 gpus=(2, 3))
        imagehub._settings["servers"] = [
            imagehub._server_cfg_by_id("srv-a"), srv_b]
        seen = []

        def fail(req, timeout=None):
            seen.append(req)
            raise TimeoutError("upstream timed out after send")
        self.opener.response = fail
        r = self.client.post(
            "/v1/images/generations",
            json={"prompt": "x", "model": "qwen"},
            headers={**self._session_headers(),
                     "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(len(seen), 1)
        self.assertTrue(seen[0].full_url.startswith(
            "http://192.168.0.70:5578/agent/proxy/5569/"))
        mgr = imagehub._get_placement_manager()
        placements = list(mgr._placements.values())
        self.assertEqual(len(placements), 1)
        self.assertEqual(placements[0]["state"], "CENTER_PLACEMENT_FAILED")
        self.assertTrue(placements[0]["sent"])
        leases = list(imagehub._cluster_leases.values())
        self.assertEqual(len(leases), 1)
        self.assertEqual(leases[0]["state"], "active")

    def test_not_admitted_rejection_switches_candidate_new_attempt_and_cleans_group(self):
        self._img_server("srv-a", "192.168.0.70", "tok-a", gpus=(0, 1))
        srv_b = self._img_server("srv-b", "192.168.0.71", "tok-b",
                                 gpus=(2, 3))
        imagehub._settings["servers"] = [
            imagehub._server_cfg_by_id("srv-a"), srv_b]
        calls = []

        def fake(req, timeout=None):
            calls.append(req)
            if len(calls) == 1:
                t = _trusted_from_request(req)
                body = json.dumps({
                    "error": "not_admitted", "executed": False,
                    "placement_id": t["x-aster-placement-id"],
                }).encode()
                return _Resp(body, status=400)
            return _Resp(b'{"ok":true}', status=200)
        self.opener.response = fake
        r = self.client.post(
            "/v1/images/generations",
            json={"prompt": "x", "model": "qwen"},
            headers={**self._session_headers(),
                     "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0].full_url.startswith(
            "http://192.168.0.70:5578/agent/proxy/5569/"))
        self.assertTrue(calls[1].full_url.startswith(
            "http://192.168.0.71:5578/agent/proxy/5569/"))
        t1 = _trusted_from_request(calls[0])
        t2 = _trusted_from_request(calls[1])
        self.assertEqual(t1["x-aster-request-id"], t2["x-aster-request-id"])
        self.assertNotEqual(t1["x-aster-attempt-id"],
                            t2["x-aster-attempt-id"])
        self.assertNotEqual(t1["x-aster-placement-id"],
                            t2["x-aster-placement-id"])
        mgr = imagehub._get_placement_manager()
        p1 = mgr._placements[t1["x-aster-placement-id"]]
        p2 = mgr._placements[t2["x-aster-placement-id"]]
        self.assertEqual(p1["state"], "CENTER_PLACEMENT_ABORTED")
        self.assertTrue(p1.get("reservation_released"))
        self.assertIn(p2["state"], ("CENTER_DISPATCHING",
                                    "DOMAIN_OWNED", "CENTER_PLACEMENT_FINISHED"))
        states = {l["server_id"]: l["state"]
                  for l in imagehub._cluster_leases.values()}
        self.assertEqual(states.get("srv-a"), "released")
        self.assertEqual(states.get("srv-b"), "active")

    def test_invalid_not_admitted_body_not_retried_and_marks_uncertain(self):
        self._img_server("srv-a", "192.168.0.70", "tok-a", gpus=(0, 1))
        srv_b = self._img_server("srv-b", "192.168.0.71", "tok-b",
                                 gpus=(2, 3))
        imagehub._settings["servers"] = [
            imagehub._server_cfg_by_id("srv-a"), srv_b]
        calls = []

        def fake(req, timeout=None):
            calls.append(req)
            t = _trusted_from_request(req)
            body = json.dumps({
                "error": "not_admitted", "executed": True,
                "placement_id": t["x-aster-placement-id"],
            }).encode()
            return _Resp(body, status=400)
        self.opener.response = fake
        r = self.client.post(
            "/v1/images/generations",
            json={"prompt": "x", "model": "qwen"},
            headers={**self._session_headers(),
                     "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["executed"], True)
        self.assertEqual(len(calls), 1)
        t1 = _trusted_from_request(calls[0])
        mgr = imagehub._get_placement_manager()
        p1 = mgr._placements[t1["x-aster-placement-id"]]
        self.assertEqual(p1["state"], "CENTER_PLACEMENT_FAILED")
        self.assertFalse(p1.get("reservation_released"))
        self.assertEqual(
            [l["state"] for l in imagehub._cluster_leases.values()], ["active"])

    def test_adopt_contract_real_center_placement_shape_mismatch_and_410(self):
        self._img_server("srv-a", "192.168.0.70", "tok-a", gpus=(0, 1))
        self._img_server("srv-b", "192.168.0.71", "tok-b", gpus=(2, 3))
        imagehub._settings["servers"] = [
            imagehub._server_cfg_by_id("srv-a"),
            imagehub._server_cfg_by_id("srv-b")]
        body = b'{"prompt":"x","model":"qwen"}'
        headers = [
            (b"host", b"192.168.0.50:8443"),
            (b"content-type", b"application/json"),
        ]
        scope = {
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": "POST", "scheme": "https",
            "path": "/v1/images/generations",
            "raw_path": b"/v1/images/generations",
            "query_string": b"", "headers": headers,
            "client": ("127.0.0.1", 40000),
            "server": ("127.0.0.1", 5569),
            "session": {"user": {"id": "1", "username": "alice",
                                 "is_admin": False}},
        }
        sent = {"done": False}

        async def receive():
            if sent["done"]:
                return {"type": "http.disconnect"}
            sent["done"] = True
            return {"type": "http.request", "body": body, "more_body": False}
        req = Request(scope, receive)
        import asyncio as _aio

        async def go():
            return await imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(AssertionError("local")))
        resp = _aio.run(go())
        self.assertEqual(resp.status_code, 200)
        fwd = self.opener.requests[0]
        payload = _adopt_payload(fwd)
        cluster = TestClient(imagehub.app)
        # 错误形状 400 且未进入 DOMAIN_OWNED
        r_bad = cluster.post("/api/cluster/lease/adopt",
                             json={**payload, "gpus": [9]},
                             headers={"X-Agent-Token": "tok-a"})
        self.assertEqual(r_bad.status_code, 400)
        # 错节点令牌 404
        r_wrong = cluster.post("/api/cluster/lease/adopt",
                               json=payload,
                               headers={"X-Agent-Token": "tok-b"})
        self.assertEqual(r_wrong.status_code, 404)
        # 正确 adopt 幂等
        r1 = cluster.post("/api/cluster/lease/adopt", json=payload,
                          headers={"X-Agent-Token": "tok-a"})
        self.assertEqual(r1.status_code, 200, r1.text)
        d1 = r1.json()
        self.assertTrue(d1["ok"])
        self.assertEqual(d1["server_id"], "srv-a")
        self.assertEqual(d1["model"], "qwen")
        self.assertEqual(d1["gpus"], payload["gpus"])
        r2 = cluster.post("/api/cluster/lease/adopt", json=payload,
                          headers={"X-Agent-Token": "tok-a"})
        self.assertEqual(r2.status_code, 200, r2.text)
        self.assertEqual(r2.json()["lease_id"], d1["lease_id"])
        self.assertEqual(r2.json()["epoch"], d1["epoch"])
        mgr = imagehub._get_placement_manager()
        pid = payload["placement_id"]
        self.assertEqual(mgr.get_placement(pid)["state"], "DOMAIN_OWNED")

        async def collect():
            chunks = []
            async for c in resp.body_iterator:
                chunks.append(c)
            return b"".join(chunks)
        _aio.run(collect())
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            p = mgr.get_placement(pid)
            if p and p["state"] == "CENTER_PLACEMENT_FINISHED":
                break
            time.sleep(0.01)
        self.assertEqual(mgr.get_placement(pid)["state"],
                         "CENTER_PLACEMENT_FINISHED")
        r3 = cluster.post("/api/cluster/lease/adopt", json=payload,
                          headers={"X-Agent-Token": "tok-a"})
        self.assertEqual(r3.status_code, 410)


    def test_no_candidate_fast_503_cleans_waiter(self):
        # 服务器配置存在但无模型心跳/能力（C3）：快速 503，不等待 600s 队列/不占租约
        srv = self._img_server("srv-a", "192.168.0.70", "tok-a", gpus=(0, 1))
        imagehub._cluster_status.clear()
        with mock.patch.object(imagehub, "_queue_timeout", return_value=600.0):
            imagehub._cluster_placement_reset_state()
            t0 = time.monotonic()
            r = self.client.post(
                "/v1/images/generations",
                json={"prompt": "x", "model": "qwen"},
                headers={**self._session_headers(),
                         "Content-Type": "application/json"})
            elapsed = time.monotonic() - t0
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(r.json().get("reason"), "no_candidate")
        self.assertLess(elapsed, 1.0)
        self.assertEqual(self.opener.requests, [])
        mgr = imagehub._get_placement_manager()
        self.assertEqual(mgr.waiting_count(), 0)
        self.assertEqual(imagehub._cluster_leases, {})
        self.assertEqual(imagehub._cluster_waiters, [])

    def test_wait_cancellation_cleans_waiter_and_temp_placement(self):
        import asyncio as _aio
        self._img_server("srv-a", "192.168.0.70", "tok-a", gpus=(0, 1))
        # 0.40.12 同域容量满不再在中心排队；用其它域活跃租约占住 GPU0，
        # 构造“IMG 有健康心跳/能力但暂无空闲 GPU 租约 -> 等待后取消”场景。
        with imagehub._cluster_cv:
            imagehub._cluster_leases["lease-tts-busy"] = {
                "lease_id": "lease-tts-busy", "server_id": "srv-a",
                "domain": "TTS",
                "group_id": placement.make_group_id(
                    "TTS", "indextts2", [0]),
                "gpus": {0}, "workers": 1, "mem_budget_mb": 0,
                "epoch": 1, "state": "active",
                "expires_at": time.time() + 600,
                "created": time.time(),
            }
        body = b'{"prompt":"x","model":"qwen"}'
        headers = [
            (b"host", b"192.168.0.50:8443"),
            (b"content-type", b"application/json"),
        ]
        scope = {
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": "POST", "scheme": "https",
            "path": "/v1/images/generations",
            "raw_path": b"/v1/images/generations",
            "query_string": b"", "headers": headers,
            "client": ("127.0.0.1", 40000),
            "server": ("127.0.0.1", 5569),
            "session": {"user": {"id": "1", "username": "alice",
                                 "is_admin": False}},
        }
        sent = {"done": False}

        async def receive():
            if sent["done"]:
                return {"type": "http.disconnect"}
            sent["done"] = True
            return {"type": "http.request", "body": body, "more_body": False}
        req = Request(scope, receive)

        async def go():
            with mock.patch.object(imagehub, "_queue_timeout",
                                   return_value=5.0):
                imagehub._cluster_placement_reset_state()
                task = _aio.create_task(imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(AssertionError())))
                mgr = imagehub._get_placement_manager()
                for _ in range(100):
                    if mgr.waiting_count() > 0:
                        break
                    await _aio.sleep(0.01)
                self.assertEqual(mgr.waiting_count(), 1)
                task.cancel()
                try:
                    await task
                except _aio.CancelledError:
                    pass
        _aio.run(go())
        mgr = imagehub._get_placement_manager()
        self.assertEqual(mgr.waiting_count(), 0)
        for p in mgr._placements.values():
            self.assertEqual(p["state"], "CENTER_PLACEMENT_ABORTED")
        # 仅保留跨域占用租约，IMG 未新建租约
        self.assertEqual(list(imagehub._cluster_leases),
                         ["lease-tts-busy"])
        self.assertEqual(self.opener.requests, [])
        self.assertEqual(imagehub._forward_active_count(), 0)

    def test_aborted_attempt_id_reuse_allowed_no_persistent_tombstone(self):
        import asyncio as _aio
        self._img_server("srv-a", "192.168.0.70", "tok-a", gpus=(0, 1))
        calls = []

        def fake(req, timeout=None):
            calls.append(req)
            if len(calls) == 1:
                t = _trusted_from_request(req)
                return _Resp(json.dumps({
                    "error": "not_admitted", "executed": False,
                    "placement_id": t["x-aster-placement-id"],
                }).encode(), status=400)
            return _Resp(b'{"ok":true}', status=200)
        self.opener.response = fake
        # 仅一个候选：第二次等待会超时；先看拒绝后旧 attempt 被墓碑记录
        r = self.client.post(
            "/v1/images/generations",
            json={"prompt": "x", "model": "qwen"},
            headers={**self._session_headers(),
                     "Content-Type": "application/json"})
        # 单候选被排除后快速失败并保留节点原 not_admitted 响应（I-R1/I-R2-1）；
        # 0.40.13 起 ABORTED 不再持久化阻断，同 request/attempt 再次放置允许。
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(r.json().get("error"), "not_admitted")
        t1 = _trusted_from_request(calls[0])
        mgr = imagehub._get_placement_manager()
        p1 = mgr._placements[t1["x-aster-placement-id"]]
        self.assertEqual(p1["state"], "CENTER_PLACEMENT_ABORTED")
        self.assertTrue(p1.get("reservation_released"))

        async def reuse():
            return await imagehub._cluster_place(
                "IMG", "qwen", "user:1",
                request_id=t1["x-aster-request-id"],
                attempt_id=t1["x-aster-attempt-id"], ttl_s=900,
                wait_s=0)
        p2 = _aio.run(reuse())
        self.assertEqual(p2["request_id"], t1["x-aster-request-id"])
        self.assertEqual(p2["attempt_id"], t1["x-aster-attempt-id"])
        self.assertNotEqual(p2["placement_id"], p1["placement_id"])
        mgr.finish_placement(p2["placement_id"])

    def test_center_generated_ids_bounded_by_bytes(self):
        owner = "key:" + "a" * 60
        rid, aid = imagehub._forward_make_request_ids(owner)
        self.assertLessEqual(
            len(owner.encode()) + len(rid.encode()) + len(aid.encode()), 200)
        rid2, aid2 = imagehub._forward_make_request_ids(owner)
        self.assertNotEqual(rid, rid2)
        self.assertNotEqual(aid, aid2)
        long_owner = "user:" + "x" * 190
        with self.assertRaises(imagehub._ForwardRouteError) as ctx:
            imagehub._forward_make_request_ids(long_owner)
        self.assertEqual(ctx.exception.status_code, 401)


    def test_cancel_before_send_aborts_unsent_and_releases_new_group(self):
        import asyncio as _aio
        self._ocr_server()
        body = b'{"x":1}'
        headers = [(b"host", b"192.168.0.50:8443"),
                   (b"content-type", b"application/json")]
        scope = {
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": "POST", "scheme": "https",
            "path": "/ocr/mineru/file_parse",
            "raw_path": b"/ocr/mineru/file_parse",
            "query_string": b"", "headers": headers,
            "client": ("127.0.0.1", 40000),
            "server": ("127.0.0.1", 5569),
            "session": {"user": {"id": "1", "username": "alice",
                                 "is_admin": False}},
        }
        sent = {"done": False}

        async def receive():
            if sent["done"]:
                return {"type": "http.disconnect"}
            sent["done"] = True
            return {"type": "http.request", "body": body, "more_body": False}
        req = Request(scope, receive)

        async def cancelled_threadpool(func):
            raise _aio.CancelledError()
        with mock.patch.object(imagehub, "run_in_threadpool",
                               cancelled_threadpool):
            async def go():
                with self.assertRaises(_aio.CancelledError):
                    await imagehub._center_forward(
                        req, lambda r: (_ for _ in ()).throw(AssertionError()))
            _aio.run(go())
        self.assertEqual(self.opener.requests, [])
        mgr = imagehub._get_placement_manager()
        placements = list(mgr._placements.values())
        self.assertEqual(len(placements), 1)
        self.assertEqual(placements[0]["state"], "CENTER_PLACEMENT_ABORTED")
        self.assertTrue(placements[0]["reservation_released"])
        self.assertTrue(all(l["state"] == "released"
                            for l in imagehub._cluster_leases.values()))
        self.assertEqual(imagehub._forward_active_count(), 0)

    def test_legacy_headerless_node_requests_blocked_when_placement_group_active(self):
        import copy as _copy
        old_role = imagehub.APP_ROLE
        old_tts_groups = _copy.deepcopy(imagehub._TTS_GROUPS)
        old_img_groups = _copy.deepcopy(imagehub._IMG_GROUPS)
        old_asr_groups = _copy.deepcopy(imagehub._ASR_GROUPS)
        try:
            imagehub.APP_ROLE = "node"
            req = _make_request("/api/tts/speak", method="POST")
            # 无组时 legacy 路径保持原行为（返回 None，交由旧逻辑）
            with imagehub._TTS_LEASE_CV:
                imagehub._TTS_GROUPS.clear()
            self.assertIsNone(imagehub._tts_request_group_context(req))
            self.assertEqual(imagehub._node_legacy_placement_blocked("TTS"), False)
            with imagehub._TTS_LEASE_CV:
                imagehub._TTS_GROUPS["lease-x"] = {
                    "id": "lease-x", "epoch": 1, "gpus": [0],
                    "model": "qwen3-tts", "group_id": "grp-x",
                    "users": 1, "active": 0, "pending": 0,
                }
            self.assertTrue(imagehub._node_legacy_placement_blocked("TTS"))
            with self.assertRaises(imagehub.HTTPException) as ei:
                imagehub._tts_request_group_context(req)
            self.assertEqual(ei.exception.status_code, 503)
            with imagehub._IMG_GROUPS_LOCK:
                imagehub._IMG_GROUPS.clear()
                imagehub._IMG_GROUPS["lease-i"] = {
                    "id": "lease-i", "epoch": 1, "domain": "IMG",
                    "gpus": [0], "model": "qwen", "group_id": "grp-i",
                    "users": 1, "active": 0, "pending": 0,
                }
            self.assertTrue(imagehub._node_legacy_placement_blocked("IMG"))
            with self.assertRaises(imagehub.HTTPException) as ei:
                imagehub._img_placement_ensure(
                    _make_request("/v1/images/generations", method="POST"),
                    "IMG", "qwen")
            self.assertEqual(ei.exception.status_code, 503)
            with imagehub._ASR_GROUPS_LOCK:
                imagehub._ASR_GROUPS.clear()
                imagehub._ASR_GROUPS["lease-a"] = {
                    "id": "lease-a", "epoch": 1, "gpus": [0],
                    "model": "qwen3-asr-1.7b", "group_id": "grp-a",
                    "users": 1, "active": 0, "pending": 0,
                }
            self.assertTrue(imagehub._node_legacy_placement_blocked("ASR"))
        finally:
            imagehub.APP_ROLE = old_role
            with imagehub._TTS_LEASE_CV:
                imagehub._TTS_GROUPS.clear()
                imagehub._TTS_GROUPS.update(old_tts_groups)
            with imagehub._IMG_GROUPS_LOCK:
                imagehub._IMG_GROUPS.clear()
                imagehub._IMG_GROUPS.update(old_img_groups)
            with imagehub._ASR_GROUPS_LOCK:
                imagehub._ASR_GROUPS.clear()
                imagehub._ASR_GROUPS.update(old_asr_groups)


class OcrLocatorSecurityTests(_CenterBase):
    def _setup_work(self):
        self._ocr_server("srv-70", "192.168.0.70", "tok-70",
                         gpus=(0, 1, 2))
        srv71 = self._server(
            "srv-71", "192.168.0.71", "tok-71", gpus=(0, 1, 2),
            domains={
                "OCR": {"enabled": True, "models": {
                    "mineru": {"enabled": True, "gpus": [0, 1, 2],
                               "workers": 1, "cards": 1, "concurrency": 1}}},
                "PADDLEOCR": {"enabled": True, "models": {
                    "vl": {"enabled": True, "gpus": [0], "workers": 1,
                           "cards": 1, "concurrency": 1},
                    "v6": {"enabled": True, "gpus": [1], "workers": 1,
                           "cards": 1, "concurrency": 1}}},
            })
        imagehub._settings["servers"].append(srv71)
        self._agent("srv-71")
        self._heartbeat("srv-71", "OCR", "mineru", gpus=(0,))
        self._heartbeat("srv-71", "PADDLEOCR", "vl", gpus=(0,))
        self._heartbeat("srv-71", "PADDLEOCR", "v6", gpus=(1,))
        self.h = self._session_headers()
        return self._insert_object(
            server_id="srv-71", kind="upload", local_id="up-hard",
            local_path="/api/upload_with_progress/up-hard", owner="user:1")

    def _post_work(self, body, content_type="application/json",
                   target="/ocr/mineru/api/queue/start",
                   extra_headers=None):
        headers = {**self.h, "Content-Type": content_type}
        if extra_headers:
            headers.update(extra_headers)
        return self.client.post(target, content=body, headers=headers)

    def test_large_json_locator_full_scan_hard_constraint(self):
        oid = self._setup_work()
        pad = "A" * (2 * 1024 * 1024)
        body = json.dumps({
            "file": pad, "object_id": oid,
        }).encode()
        self.assertGreater(len(body), 2 * 1024 * 1024)
        r = self._post_work(body)
        self.assertEqual(r.status_code, 200, r.text)
        req = self.opener.requests[-1]
        self.assertTrue(req.full_url.startswith(
            "http://192.168.0.71:5578/agent/proxy/5555/api/queue/start"))
        hdrs = {k.lower(): v for k, v in req.header_items()}
        self.assertEqual(int(hdrs["content-length"]), len(body))
        self.assertEqual(hdrs["x-aster-model"], "mineru")

    def test_nested_json_locator_and_duplicate_or_conflict_fail_closed(self):
        oid = self._setup_work()
        # JSON 内嵌 locator 仍做归属硬约束（即使不在顶层）
        r = self._post_work(json.dumps(
            {"input": {"meta": {"object_id": oid}}}).encode())
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(self.opener.requests[-1].full_url.startswith(
            "http://192.168.0.71:5578/agent/proxy/5555/"))
        before = len(self.opener.requests)
        # JSON 重复 key
        raw = ('{"object_id":%s,"object_id":%s}'
               % (json.dumps(oid), json.dumps(oid))).encode()
        r = self._post_work(raw)
        self.assertEqual(r.status_code, 400, r.text)
        # 查询与 body 重复同一 locator
        r = self.client.post(
            f"/ocr/mineru/api/queue/start?object_id={oid}",
            content=json.dumps({"object_id": oid}).encode(),
            headers={**self.h, "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 400, r.text)
        # 同一 query key 重复
        r = self.client.post(
            f"/ocr/mineru/api/queue/start?object_id={oid}&object_id={oid}",
            content=b"{}",
            headers={**self.h, "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 400, r.text)
        # 不同 locator key 指向不同对象（跨节点）：冲突 400
        oid2 = self._insert_object(
            server_id="srv-70", kind="file", local_id="file-70",
            local_path="/api/v1/files/file-70/assets", owner="user:1")
        r = self._post_work(json.dumps(
            {"object_id": oid, "file_id": oid2}).encode())
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(len(self.opener.requests), before)

    def test_malformed_unsupported_duplicate_multipart_fail_closed(self):
        oid = self._setup_work()
        for body, ct in (
                (b'{"object_id":', "application/json"),
                (b'{"object_id":123}', "application/json"),
                (b"\x00\x01binary", "application/octet-stream"),
                (b"object_id=x", "text/plain")):
            r = self._post_work(body, content_type=ct)
            self.assertEqual(r.status_code, 400, (body, ct, r.text))
        self.assertEqual(self.opener.requests, [])
        # multipart：目标字段出现在文件之后也必须完整扫描并生效
        b = "BOUNDARY-XYZ"
        body = (
            f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; "
            "filename=\"a.bin\"\r\nContent-Type: application/octet-stream"
            "\r\n\r\n" + ("Z" * 1000) + "\r\n"
            f"--{b}\r\nContent-Disposition: form-data; name=\"object_id\""
            f"\r\n\r\n{oid}\r\n--{b}--\r\n"
        ).encode()
        r = self._post_work(body, content_type=f"multipart/form-data; boundary={b}")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(self.opener.requests[-1].full_url.startswith(
            "http://192.168.0.71:5578/agent/proxy/5555/"))
        # multipart 重复 locator 字段 fail-closed 400
        body_dup = (
            f"--{b}\r\nContent-Disposition: form-data; name=\"object_id\""
            f"\r\n\r\n{oid}\r\n"
            f"--{b}\r\nContent-Disposition: form-data; name=\"object_id\""
            f"\r\n\r\n{oid}\r\n--{b}--\r\n"
        ).encode()
        before = len(self.opener.requests)
        r = self._post_work(
            body_dup, content_type=f"multipart/form-data; boundary={b}")
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(len(self.opener.requests), before)

    def test_read_route_duplicate_or_conflicting_locators_fail_closed(self):
        oid = self._setup_work()
        asset_id = self._insert_object(
            server_id="srv-71", kind="asset", local_id="file-3",
            local_path="/asset?object_id=file-3", owner="user:1")
        oid2 = self._insert_object(
            server_id="srv-70", kind="asset", local_id="file-4",
            local_path="/asset?object_id=file-4", owner="user:1")
        before = len(self.opener.requests)
        for target in (
                f"/ocr/mineru/asset?object_id={asset_id}&object_id={asset_id}",
                f"/ocr/mineru/asset?object_id={asset_id}&task_id={oid2}"):
            r = self.client.get(target, headers=self.h)
            self.assertEqual(r.status_code, 400, (target, r.text))
        self.assertEqual(len(self.opener.requests), before)

    def test_body_scan_async_not_blocking_cached_per_request_and_stoppable(self):
        import asyncio as _aio
        import threading as _th
        req = _make_request("/ocr/mineru/api/queue/start", method="POST",
                            headers={"content-type": "application/json",
                                     "content-length": "10"})
        calls = []

        def slow_scan(spool, ct, stop=None):
            calls.append(stop)
            time.sleep(0.2)
            return {"ok": True, "format": "json", "occ": {}, "invalid": {},
                    "root_object": True}

        class _Spool:
            size = 10
            max_bytes = 1024

        async def run():
            state = {}
            ticks = []

            async def ticker():
                await _aio.sleep(0.05)
                ticks.append("tick")

            with mock.patch.object(imagehub, "_forward_scan_body_fields_sync",
                                   side_effect=slow_scan):
                t = _aio.create_task(ticker())
                res = await imagehub._forward_body_fields_async(
                    req, _Spool(), state)
                await t
                self.assertEqual(res.get("ok"), True)
                self.assertEqual(ticks, ["tick"],
                                 "磁盘扫描不得阻塞事件循环")
                res2 = await imagehub._forward_body_fields_async(
                    req, _Spool(), state)
                self.assertEqual(res2, res)
                self.assertEqual(len(calls), 1, "同一请求只应扫描一次并缓存")
                # 新请求 state 不复用缓存
                await imagehub._forward_body_fields_async(req, _Spool(), {})
                self.assertEqual(len(calls), 2)
        _aio.run(run())

        # 扫描超时：stop 事件置位、返回 fail-closed 结果且事件循环不阻塞
        stopped = _th.Event()

        def very_slow(spool, ct, stop=None):
            if stop is not None:
                stop.wait(1.0)
            return {"ok": True, "format": "json", "occ": {}, "invalid": {},
                    "root_object": True}

        async def timeout_run():
            with mock.patch.object(imagehub, "_forward_scan_body_fields_sync",
                                   side_effect=very_slow), \
                    mock.patch.object(imagehub, "_FORWARD_APIKEY_EXTRACT_TIMEOUT_S",
                                      0.05):
                res = await imagehub._forward_body_fields_async(
                    req, _Spool(), {})
            return res
        res = _aio.run(timeout_run())
        self.assertFalse(res.get("ok"))
        self.assertEqual(res.get("error"), "body_scan_timeout")


    def test_locator_query_whitelist_and_kind_tightening(self):
        self._setup_work()
        owner = "user:1"
        task_oid = self._insert_object(
            server_id="srv-71", kind="task", local_id="t1",
            local_path="/api/task/t1", owner=owner)
        asset_oid = self._insert_object(
            server_id="srv-71", kind="asset", local_id="file-3",
            local_path="/asset?object_id=file-3", owner=owner)
        zip_oid = self._insert_object(
            server_id="srv-71", kind="zip", local_id="zip-1",
            local_path="/api/download_zip?task_id=zip-1", owner=owner)
        out_oid = self._insert_object(
            server_id="srv-71", kind="output", local_id="res-5",
            local_path="/output/raw/res-5/img a.png", owner=owner)
        h = self._session_headers()
        before = len(self.opener.requests)
        bad = (
            f"/ocr/mineru/api/task/{task_oid}?object_id={task_oid}",
            f"/ocr/mineru/api/download_zip?id={zip_oid}",
            f"/ocr/mineru/api/download_zip?object_id={zip_oid}&task_id={zip_oid}",
            f"/ocr/mineru/asset?object_id={asset_oid}&task_id={task_oid}",
        )
        for target in bad:
            r = self.client.get(target, headers=h)
            self.assertEqual(r.status_code, 400, (target, r.text))
        # kinds 严格按契约：错 kind fail-closed 404
        for target in (
                f"/ocr/mineru/asset?object_id={task_oid}",
                f"/ocr/mineru/output/raw/{asset_oid}/x.png",
                f"/ocr/mineru/api/download_zip?object_id={task_oid}"):
            r = self.client.get(target, headers=h)
            self.assertEqual(r.status_code, 404, (target, r.text))
        self.assertEqual(len(self.opener.requests), before)

    def test_output_path_anchoring_subpath_and_no_basename_fallback(self):
        self._setup_work()
        owner = "user:1"
        out_oid = self._insert_object(
            server_id="srv-71", kind="output", local_id="res-5",
            local_path="/output/raw/res-5/img a.png", owner=owner)
        asset_oid = self._insert_object(
            server_id="srv-71", kind="asset", local_id="file-3",
            local_path="/asset?object_id=file-3", owner=owner)
        h = self._session_headers()
        before = len(self.opener.requests)
        bad_paths = (
            f"/ocr/mineru/output/raw/res-5/{out_oid}",
            "/ocr/mineru/output/raw/x/" + "obj_" + "a" * 32,
            "/ocr/mineru/output/raw/res-5/other.png",
            f"/ocr/mineru/output/raw/{out_oid}/..%2Fsecret",
            "/ocr/mineru/asset?path=dir/file-3",
            f"/ocr/mineru/asset?object_id={asset_oid}&path=..%2Fsecret",
        )
        for target in bad_paths:
            r = self.client.get(target, headers=h)
            self.assertIn(r.status_code, (400, 404), (target, r.text))
        self.assertEqual(len(self.opener.requests), before)
        # 锚定首段全局 ID + 精确匹配 local_path 仍成功
        r = self.client.get(
            f"/ocr/mineru/output/raw/{out_oid}/img%20a.png", headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(
            self.opener.requests[-1].full_url,
            "http://192.168.0.71:5578/agent/proxy/5555/output/raw/"
            "res-5/img%20a.png")

    def test_scan_cached_across_not_admitted_retry_in_same_request(self):
        self._img_server("srv-a", "192.168.0.70", "tok-a", gpus=(0, 1))
        srv_b = self._img_server("srv-b", "192.168.0.71", "tok-b",
                                 gpus=(2, 3))
        imagehub._settings["servers"] = [
            imagehub._server_cfg_by_id("srv-a"), srv_b]
        calls = []

        def fake(req, timeout=None):
            calls.append(req)
            if len(calls) == 1:
                t = _trusted_from_request(req)
                return _Resp(json.dumps({
                    "error": "not_admitted", "executed": False,
                    "placement_id": t["x-aster-placement-id"],
                }).encode(), status=400)
            return _Resp(b'{"ok":true}', status=200)
        self.opener.response = fake
        orig = imagehub._forward_scan_body_fields_sync

        def counting(spool, ct, stop=None):
            calls.append("scan")
            return orig(spool, ct, stop)
        with mock.patch.object(imagehub, "_forward_scan_body_fields_sync",
                               side_effect=counting):
            r = self.client.post(
                "/v1/images/generations",
                json={"prompt": "x", "model": "qwen"},
                headers={**self._session_headers(),
                         "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(sum(1 for x in calls if x == "scan"), 1)


class OcrCenterHeaderAndAdoptTests(_CenterBase):
    def test_every_ocr_route_classification_headers_and_no_lease_for_reads(self):
        self._ocr_server()
        owner = "user:1"
        task_oid = self._insert_object(
            server_id="srv-70", kind="task", local_id="task1",
            local_path="/api/task/task1", owner=owner)
        zip_oid = self._insert_object(
            server_id="srv-70", kind="zip", local_id="zip1",
            local_path="/api/download_zip?task_id=zip1", owner=owner)
        asset_oid = self._insert_object(
            server_id="srv-70", kind="asset", local_id="file1",
            local_path="/asset?object_id=file1", owner=owner)
        file_oid = self._insert_object(
            server_id="srv-70", kind="asset", local_id="file9",
            local_path="/api/v1/files/file9/assets", owner=owner)
        out_oid = self._insert_object(
            server_id="srv-70", kind="output", local_id="res1",
            local_path="/output/raw/res1/img a.png", owner=owner)
        headers = self._session_headers()
        contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
        work_n = read_n = 0
        for route in contract["routes"]:
            if route["kind"] == "aggregate":
                before = len(self.opener.requests)
                r = self.client.get(route["path"], headers=headers)
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(len(self.opener.requests), before)
                continue
            path = route["path"]
            if path == "/ocr/mineru/api/task/{id}":
                path = path.replace("{id}", task_oid)
            elif path == "/ocr/mineru/api/v1/files/{id}/assets":
                path = path.replace("{id}", file_oid)
            elif path == "/ocr/mineru/output/raw/{path:path}":
                path = f"/ocr/mineru/output/raw/{out_oid}/img%20a.png"
            elif path == "/ocr/mineru/api/download_zip":
                path = f"{path}?object_id={zip_oid}"
            elif path == "/ocr/mineru/asset":
                path = f"{path}?object_id={asset_oid}"
            mgr = imagehub._get_placement_manager()
            leases_before = {k for k, v in imagehub._cluster_leases.items()
                             if v.get("state") == "active"}
            placements_before = {k for k, v in mgr._placements.items()
                                 if v.get("state") not in (
                                     "CENTER_PLACEMENT_FINISHED",
                                     "CENTER_PLACEMENT_ABORTED",
                                     "CENTER_PLACEMENT_FAILED",
                                     "CENTER_PLACEMENT_EXPIRED")}
            before = len(self.opener.requests)
            if route["method"] == "POST":
                r = self.client.post(
                    path, content=b"{}",
                    headers={**headers, "Content-Type": "application/json"})
            else:
                r = self.client.get(path, headers=headers)
            self.assertEqual(r.status_code, 200, (path, r.text))
            self.assertEqual(len(self.opener.requests), before + 1, path)
            req = self.opener.requests[-1]
            rh = {k.lower(): v for k, v in req.header_items()}
            if route["kind"] == "work":
                work_n += 1
                for name in ("x-aster-placement-id", "x-aster-request-id",
                             "x-aster-attempt-id", "x-aster-model",
                             "x-aster-group-id", "x-aster-gpus",
                             "x-aster-workers", "x-aster-mem-budget-mb"):
                    self.assertIn(name, rh, (path, rh))
                    self.assertNotEqual(rh[name], "", (path, name))
                pl = mgr.get_placement(rh["x-aster-placement-id"])
                self.assertIsNotNone(pl, path)
                self.assertEqual(rh["x-aster-request-id"],
                                 pl["request_id"], path)
                self.assertEqual(rh["x-aster-attempt-id"],
                                 pl["attempt_id"], path)
                self.assertEqual(rh["x-aster-model"], pl["model"], path)
                self.assertEqual(rh["x-aster-group-id"],
                                 pl["group_id"], path)
                self.assertEqual(json.loads(rh["x-aster-gpus"]),
                                 pl["gpus"], path)
                self.assertEqual(int(rh["x-aster-workers"]),
                                 pl["workers"], path)
                self.assertEqual(int(rh["x-aster-mem-budget-mb"]),
                                 pl["mem_budget_mb"], path)
                if route["model"] is not None:
                    self.assertEqual(pl["model"], route["model"], path)
            else:
                read_n += 1
                self.assertFalse(
                    any(k.startswith("x-aster-") for k in rh), (path, rh))
                leases_after = {k for k, v in imagehub._cluster_leases.items()
                                if v.get("state") == "active"}
                placements_after = {k for k, v in mgr._placements.items()
                                    if v.get("state") not in (
                                        "CENTER_PLACEMENT_FINISHED",
                                        "CENTER_PLACEMENT_ABORTED",
                                        "CENTER_PLACEMENT_FAILED",
                                        "CENTER_PLACEMENT_EXPIRED")}
                self.assertEqual(leases_after, leases_before, path)
                self.assertEqual(placements_after, placements_before, path)
        self.assertGreaterEqual(work_n, 5)
        self.assertGreaterEqual(read_n, 9)

    def test_ocr_placement_adopt_object_register_and_namespace_url(self):
        import asyncio as _aio
        self._ocr_server()
        body = b'{"file":"x.pdf"}'
        headers = [(b"host", b"192.168.0.50:8443"),
                   (b"content-type", b"application/json")]
        scope = {
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": "POST", "scheme": "https",
            "path": "/ocr/mineru/file_parse",
            "raw_path": b"/ocr/mineru/file_parse",
            "query_string": b"", "headers": headers,
            "client": ("127.0.0.1", 40000),
            "server": ("127.0.0.1", 5569),
            "session": {"user": {"id": "1", "username": "alice",
                                 "is_admin": False}},
        }
        sent = {"done": False}

        async def receive():
            if sent["done"]:
                return {"type": "http.disconnect"}
            sent["done"] = True
            return {"type": "http.request", "body": body, "more_body": False}
        req = Request(scope, receive)

        async def go():
            return await imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(AssertionError()))
        resp = _aio.run(go())
        self.assertEqual(resp.status_code, 200)
        fwd = self.opener.requests[0]
        payload = _adopt_payload(fwd, domain="OCR")
        cluster = TestClient(imagehub.app)
        r = cluster.post("/api/cluster/lease/adopt", json=payload,
                         headers={"X-Agent-Token": "tok-70"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["domain"], "OCR")
        self.assertEqual(r.json()["model"], "mineru")
        r_reg = cluster.post(
            "/api/cluster/objects/register",
            json={"placement_id": payload["placement_id"], "objects": [{
                "kind": "task", "local_id": "task-1",
                "local_path": "/api/task/task-1", "status": "queued"}]},
            headers={"X-Agent-Token": "tok-70"})
        self.assertEqual(r_reg.status_code, 200, r_reg.text)
        obj = r_reg.json()["objects"][0]
        self.assertTrue(obj["object_id"].startswith("obj_"))
        self.assertEqual(obj["url"],
                         f"/ocr/mineru/api/task/{obj['object_id']}")

        async def collect():
            chunks = []
            async for c in resp.body_iterator:
                chunks.append(c)
            return b"".join(chunks)
        _aio.run(collect())
        deadline = time.monotonic() + 2
        mgr = imagehub._get_placement_manager()
        while time.monotonic() < deadline:
            p = mgr.get_placement(payload["placement_id"])
            if p and p["state"] == "CENTER_PLACEMENT_FINISHED":
                break
            time.sleep(0.01)
        r410 = cluster.post("/api/cluster/lease/adopt", json=payload,
                            headers={"X-Agent-Token": "tok-70"})
        self.assertEqual(r410.status_code, 410)


class MultiDomainHeaderInjectionTests(_CenterBase):
    def test_representative_managed_routes_inject_all_trusted_shape_headers(self):
        token = "tok-multi"
        domains = {
            "IMG": {"enabled": True, "models": {
                "qwen": {"enabled": True, "gpus": [0], "workers": 1,
                         "cards": 1, "concurrency": 1},
                "edit": {"enabled": True, "gpus": [4], "workers": 1,
                         "cards": 1, "concurrency": 1}}},
            "VID": {"enabled": True, "models": {
                "h3v": {"enabled": True, "gpus": [1], "workers": 1,
                        "cards": 1, "concurrency": 1}}},
            "TTS": {"enabled": True, "models": {
                "qwen3-tts": {"enabled": True, "gpus": [2], "workers": 1,
                              "cards": 1, "concurrency": 1}}},
            "ASR": {"enabled": True, "models": {
                "qwen3-asr-1.7b": {"enabled": True, "gpus": [3],
                                   "workers": 1, "cards": 1,
                                   "concurrency": 1}}},
        }
        srv = self._server("srv-m", "192.168.0.80", token,
                           gpus=(0, 1, 2, 3, 4), domains=domains)
        imagehub._settings["servers"] = [srv]
        self._agent("srv-m")
        self._heartbeat("srv-m", "IMG", "qwen", gpus=(0,))
        self._heartbeat("srv-m", "IMG", "edit", gpus=(4,))
        self._heartbeat("srv-m", "VID", "h3v", gpus=(1,))
        self._heartbeat("srv-m", "TTS", "qwen3-tts", gpus=(2,))
        self._heartbeat("srv-m", "ASR", "qwen3-asr-1.7b", gpus=(3,))
        headers = self._session_headers()

        def wait_idle():
            mgr = imagehub._get_placement_manager()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if not mgr.group_occupancy():
                    return
                time.sleep(0.01)

        cases = [
            ("POST", "/v1/images/generations",
             {"body": b'{"prompt":"x","model":"qwen"}',
              "ctype": "application/json"}, "qwen"),
            ("POST", "/api/edit",
             {"body": b'{"prompt":"x","image_b64":"AAAA"}',
              "ctype": "application/json"}, "edit"),
            ("POST", "/api/video/generations",
             {"body": b'{"model":"tela","prompt":"x"}',
              "ctype": "application/json"}, "h3v"),
            ("POST", "/v1/audio/speech",
             {"body": b'{"input":"hi"}',
              "ctype": "application/json"}, "qwen3-tts"),
        ]
        boundary = "MBOUND"
        mp_body = (
            f"--{boundary}\r\nContent-Disposition: form-data; "
            'name="model"\r\n\r\nqwen3-asr-1.7b\r\n'
            f"--{boundary}\r\nContent-Disposition: form-data; "
            'name="file"; filename="a.wav"\r\nContent-Type: audio/wav'
            "\r\n\r\nRIFF\r\n"
            f"--{boundary}--\r\n"
        ).encode()
        cases.append(("POST", "/v1/audio/transcriptions",
                      {"body": mp_body,
                       "ctype": f"multipart/form-data; boundary={boundary}"},
                      "qwen3-asr-1.7b"))
        for method, path, opts, exp_model in cases:
            before = len(self.opener.requests)
            hdrs = dict(headers)
            kwargs = {}
            if opts:
                hdrs["Content-Type"] = opts["ctype"]
                kwargs["content"] = opts["body"]
            r = self.client.request(method, path, headers=hdrs, **kwargs)
            self.assertEqual(r.status_code, 200, (path, r.text))
            self.assertEqual(len(self.opener.requests), before + 1, path)
            req = self.opener.requests[-1]
            rh = {k.lower(): v for k, v in req.header_items()}
            for name in ("x-aster-placement-id", "x-aster-request-id",
                         "x-aster-attempt-id", "x-aster-model",
                         "x-aster-group-id", "x-aster-gpus",
                         "x-aster-workers", "x-aster-mem-budget-mb"):
                self.assertTrue(rh.get(name), (path, name, rh))
            mgr = imagehub._get_placement_manager()
            pl = mgr.get_placement(rh["x-aster-placement-id"])
            self.assertIsNotNone(pl, path)
            self.assertEqual(pl["model"], exp_model, path)
            self.assertEqual(rh["x-aster-model"], pl["model"], path)
            self.assertEqual(rh["x-aster-group-id"], pl["group_id"], path)
            self.assertEqual(json.loads(rh["x-aster-gpus"]), pl["gpus"], path)
            self.assertEqual(int(rh["x-aster-workers"]), pl["workers"], path)
            self.assertEqual(int(rh["x-aster-mem-budget-mb"]),
                             pl["mem_budget_mb"], path)
            wait_idle()


def _mp_form(boundary, fields, files=None):
    out = []
    for k, v in (fields or []):
        out.append(f"--{boundary}\r\nContent-Disposition: form-data; "
                   f"name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    for name, filename, data, ctype in (files or []):
        out.append(f"--{boundary}\r\nContent-Disposition: form-data; "
                   f"name=\"{name}\"; filename=\"{filename}\"\r\n"
                   f"Content-Type: {ctype}\r\n\r\n".encode() + data +
                   b"\r\n")
    out.append(f"--{boundary}--\r\n".encode())
    return b"".join(out)


class RouteClassificationTests(_CenterBase):
    def _multi_server(self, sid="srv-m", domain_extra=None, tts_workers=4):
        token = "tok-" + sid
        domains = {
            "IMG": {"enabled": True, "models": {
                "qwen": {"enabled": True, "gpus": [0], "workers": 1,
                         "cards": 1, "concurrency": 1},
                "edit": {"enabled": True, "gpus": [4], "workers": 1,
                         "cards": 1, "concurrency": 1}}},
            "VID": {"enabled": True, "models": {
                "h3v": {"enabled": True, "gpus": [1], "workers": 1,
                        "cards": 1, "concurrency": 1}}},
            "TTS": {"enabled": True, "models": {
                "qwen3-tts": {"enabled": True, "gpus": [2],
                              "workers": tts_workers, "cards": 1,
                              "concurrency": tts_workers,
                              "workers_map": {"2": tts_workers}}}},
            "ASR": {"enabled": True, "models": {
                "qwen3-asr-1.7b": {"enabled": True, "gpus": [3],
                                   "workers": 1, "cards": 1,
                                   "concurrency": 1}}},
        }
        if domain_extra:
            for k, v in domain_extra.items():
                domains[k] = v
        srv = self._server(sid, f"192.168.0.{70 + len(imagehub._settings['servers'])}",
                           token, gpus=(0, 1, 2, 3, 4), domains=domains)
        if imagehub._server_cfg_by_id(sid) is None:
            imagehub._settings["servers"].append(srv)
        self._agent(sid)
        self._heartbeat(sid, "IMG", "qwen", gpus=(0,))
        self._heartbeat(sid, "IMG", "edit", gpus=(4,))
        self._heartbeat(sid, "VID", "h3v", gpus=(1,))
        self._heartbeat(sid, "TTS", "qwen3-tts", gpus=(2,),
                        workers=tts_workers)
        self._heartbeat(sid, "ASR", "qwen3-asr-1.7b", gpus=(3,))
        return srv

    def test_state_routes_no_headers_or_lease_and_fast_fail_no_node(self):
        self._multi_server()
        headers = self._session_headers()
        paths = ("/api/edit/model", "/api/edit/ready",
                 "/v1/design/presets", "/api/tts/status",
                 "/api/tts/adapter/status", "/api/tts/voices",
                 "/api/tts/groups", "/api/asr/models",
                 "/api/tts/gw/api/models")
        mgr = imagehub._get_placement_manager()
        for path in paths:
            before = len(self.opener.requests)
            r = self.client.get(path, headers=headers)
            self.assertEqual(r.status_code, 200, (path, r.text))
            self.assertEqual(len(self.opener.requests), before + 1, path)
            rh = {k.lower(): v
                  for k, v in self.opener.requests[-1].header_items()}
            if path in ("/api/compare", "/v1/design/async"):
                # FC1：direct_single legacy 结果注册需中心签发短时 grant
                self.assertTrue(rh.get("x-aster-legacy-grant"), (path, rh))
                self.assertFalse(any(
                    k.startswith("x-aster-") and
                    k != "x-aster-legacy-grant" for k in rh), (path, rh))
            else:
                self.assertFalse(any(k.startswith("x-aster-") for k in rh),
                                 (path, rh))
        self.assertEqual(list(mgr._placements.values()), [])
        self.assertEqual(imagehub._cluster_leases, {})
        # 无任何该域节点：快速 503，不等待 600s
        imagehub._settings["servers"] = []
        with mock.patch.object(imagehub, "_queue_timeout", return_value=600.0):
            t0 = time.monotonic()
            r = self.client.get("/api/tts/status", headers=headers)
            self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(r.json().get("reason"), "no_candidate")

    def test_direct_single_routes_no_lease_and_multi_node_failclosed(self):
        self._multi_server()
        headers = self._session_headers()
        # 仍为 direct_single 的旧入口：单活无租约直连；compare/design async
        # 需中心签发 legacy 结果注册 grant（FC1），其余不注入受信头
        for method, path, body in (
                ("POST", "/api/compare", b'{"prompt":"x","models":["qwen"]}'),
                ("POST", "/v1/design/async", b'{"prompt":"x"}'),
                ("POST", "/v1/design/preprocess", b'{}'),
                ("POST", "/api/asr/preload", b'{"model":"qwen3-asr-1.7b"}')):
            before = len(self.opener.requests)
            r = self.client.request(
                method, path, content=body,
                headers={**headers, "Content-Type": "application/json"})
            self.assertEqual(r.status_code, 200, (path, r.text))
            self.assertEqual(len(self.opener.requests), before + 1, path)
            rh = {k.lower(): v
                  for k, v in self.opener.requests[-1].header_items()}
            if path in ("/api/compare", "/v1/design/async"):
                self.assertTrue(rh.get("x-aster-legacy-grant"), (path, rh))
                self.assertFalse(any(
                    k.startswith("x-aster-") and
                    k != "x-aster-legacy-grant" for k in rh), (path, rh))
            else:
                self.assertFalse(any(k.startswith("x-aster-") for k in rh),
                                 (path, rh))
        imagehub._cluster_leases.clear()
        # R1：TTS 全部既有入口改走中心 placement + 受信头（单活/多活一致）
        tts_cases = [
            ("POST", "/api/tts/batch", b'{"items":[]}',
             "application/json"),
            ("POST", "/api/tts/voices/clone",
             _mp_form("a", [("model", "qwen3-tts")]),
             "multipart/form-data; boundary=a"),
            ("POST", "/api/tts/voices/design",
             b'{"model":"qwen3-tts","description":"d","sample_text":"x"}',
             "application/json"),
            ("POST", "/api/tts/load", b"{}", "application/json"),
            ("POST", "/api/tts/unload", b"{}", "application/json"),
            ("POST", "/api/tts/preload", b'{"model":"qwen3-tts"}',
             "application/json"),
            ("POST", "/api/tts/adapter/load", b'{"adapter_id":"a"}',
             "application/json"),
            ("POST", "/api/tts/adapter/unload", b"{}", "application/json"),
            ("POST", "/api/tts/synth_group", b'{"text":"x","items":[]}',
             "application/json"),
            ("POST", "/api/tts/synth_job", b'{"text":"x","items":[]}',
             "application/json"),
            ("POST", "/api/tts/design_job",
             b'{"text":"x","description":"d","models":["qwen3-tts"]}',
             "application/json"),
            ("POST", "/api/tts/clone_job",
             _mp_form("a", [("model", "qwen3-tts")]),
             "multipart/form-data; boundary=a"),
            ("POST", "/api/tts/gw/api/unload", b'{"model":"qwen3-tts"}',
             "application/json"),
        ]
        for method, path, body, ctype in tts_cases:
            before = len(self.opener.requests)
            r = self.client.request(
                method, path, content=body,
                headers={**headers, "Content-Type": ctype})
            self.assertEqual(r.status_code, 200, (path, r.text))
            self.assertEqual(len(self.opener.requests), before + 1, path)
            rh = {k.lower(): v
                  for k, v in self.opener.requests[-1].header_items()}
            self.assertIn("x-aster-placement-id", rh, path)
            self.assertIn("x-aster-group-id", rh, path)
        # 双活 TTS：不再 503 multi_node_endpoint_unsupported / direct_single
        self._multi_server("srv-n")
        before = len(self.opener.requests)
        r = self.client.post(
            "/api/tts/batch", content=b'{"items":[]}',
            headers={**headers, "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(self.opener.requests), before + 1)
        rh = {k.lower(): v for k, v in self.opener.requests[-1].header_items()}
        self.assertIn("x-aster-placement-id", rh)
        # 多节点 IMG direct_single 归属不确定仍显式 503（不触达上游）
        before = len(self.opener.requests)
        r = self.client.post(
            "/api/compare", content=b'{"prompt":"x","models":["qwen"]}',
            headers={**headers, "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(r.json().get("reason"),
                         "multi_node_endpoint_unsupported")
        self.assertEqual(len(self.opener.requests), before)
        # 未知受管路径 fail-closed 503，不轮询
        r = self.client.get("/api/tts/does_not_exist", headers=headers)
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(r.json().get("reason"), "unsupported_route")

    def test_data_origin_owner_isolation_and_origin_rewrite(self):
        self._multi_server("srv-a")
        self._multi_server("srv-b")
        owner = "user:1"
        voice_oid = self._insert_object(
            server_id="srv-b", domain="TTS", kind="voice", local_id="v1",
            local_path="/api/tts/clone_voices/v1/audio", owner=owner)
        audio_oid = self._insert_object(
            server_id="srv-b", domain="TTS", kind="audio", local_id="a.wav",
            local_path="/api/tts/audio/a.wav", owner=owner)
        task_oid = self._insert_object(
            server_id="srv-b", domain="VID", kind="task", local_id="jid1",
            local_path="/api/video/jobs/jid1", owner=owner)
        video_oid = self._insert_object(
            server_id="srv-b", domain="VID", kind="video",
            local_id="vid_jid1.mp4", local_path="/video/vid_jid1.mp4",
            owner=owner)
        h1 = self._session_headers()
        h2 = self._session_headers({"id": "2", "username": "bob",
                                    "is_admin": False})
        h_admin = self._session_headers({"id": "9", "username": "root",
                                         "is_admin": True})
        cases = [
            ("GET", f"/api/tts/audio/{audio_oid}",
             "http://192.168.0.71:5578/agent/proxy/5569/api/tts/audio/a.wav"),
            ("GET", f"/api/tts/clone_voices/{voice_oid}/audio",
             "http://192.168.0.71:5578/agent/proxy/5569/api/tts/clone_voices/v1/audio"),
            ("DELETE", f"/api/tts/clone_voices/{voice_oid}",
             "http://192.168.0.71:5578/agent/proxy/5569/api/tts/clone_voices/v1"),
            ("GET", f"/api/video/jobs/{task_oid}",
             "http://192.168.0.71:5578/agent/proxy/5569/api/video/jobs/jid1"),
            ("GET", f"/api/video/jobs/{video_oid}",
             "http://192.168.0.71:5578/agent/proxy/5569/api/video/jobs/jid1"),
            ("GET", f"/video/{video_oid}",
             "http://192.168.0.71:5578/agent/proxy/5569/video/vid_jid1.mp4"),
        ]
        for method, target, expected_url in cases:
            r = self.client.request(method, target, headers=h1)
            self.assertEqual(r.status_code, 200, (method, target, r.text))
            req = self.opener.requests[-1]
            self.assertEqual(req.full_url, expected_url)
            rh = {k.lower(): v for k, v in req.header_items()}
            self.assertFalse(any(k.startswith("x-aster-") for k in rh))
        self.assertEqual(imagehub._cluster_leases, {})
        # 越权不可读/不可删且不触达上游
        before = len(self.opener.requests)
        for method, target in (("GET", f"/api/tts/audio/{audio_oid}"),
                               ("DELETE", f"/api/tts/clone_voices/{voice_oid}"),
                               ("GET", f"/api/video/jobs/{task_oid}")):
            r = self.client.request(method, target, headers=h2)
            self.assertIn(r.status_code, (403, 404), (method, target, r.text))
        r_admin = self.client.get(f"/api/tts/audio/{audio_oid}",
                                  headers=h_admin)
        self.assertEqual(r_admin.status_code, 200, r_admin.text)
        self.assertEqual(len(self.opener.requests), before + 1)
        # 多节点下旧本地标识未注册 -> 503 data_origin_unknown，不猜测节点
        r = self.client.get("/video/legacy.mp4", headers=h1)
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(r.json().get("reason"), "data_origin_unknown")
        self.assertFalse(any("legacy.mp4" in q.full_url
                             for q in self.opener.requests[before + 1:]))

    def test_tts_history_owner_filter_and_video_library_fanout(self):
        self._multi_server("srv-a")
        self._multi_server("srv-b")
        owner1 = "user:1"
        owner2 = "user:2"
        self._insert_object(server_id="srv-a", domain="TTS", kind="audio",
                            local_id="a1", local_path="/api/tts/audio/a1",
                            owner=owner1, created_at=200.0)
        self._insert_object(server_id="srv-b", domain="TTS", kind="audio",
                            local_id="b1", local_path="/api/tts/audio/b1",
                            owner=owner2, created_at=100.0)
        h1 = self._session_headers()
        h2 = self._session_headers({"id": "2", "username": "bob",
                                    "is_admin": False})
        h_admin = self._session_headers({"id": "9", "username": "root",
                                         "is_admin": True})
        d1 = self.client.get("/api/tts/history", headers=h1).json()
        self.assertEqual(d1["total"], 1)
        self.assertEqual(d1["rows"][0]["local_id"], "a1")
        self.assertEqual(d1["rows"][0]["server_id"], "srv-a")
        self.assertEqual(self.client.get("/api/tts/history",
                                         headers=h2).json()["total"], 1)
        self.assertEqual(self.client.get("/api/tts/history",
                                         headers=h_admin).json()["total"], 2)
        # 视频库多节点并发聚合，不注入 placement 头、不建租约
        def fake(req, timeout=None):
            host = req.full_url
            sid = "srv-a" if "192.168.0.70" in host else "srv-b"
            return _Resp(json.dumps({"ok": True, "videos": [{
                "id": sid + "-v", "file": f"vid_{sid}.mp4",
                "created": 10 if sid == "srv-a" else 20}]}).encode())
        self.opener.response = fake
        before = len(self.opener.requests)
        r = self.client.get("/api/video/library", headers=h1)
        self.assertEqual(r.status_code, 200, r.text)
        vids = r.json()["videos"]
        self.assertEqual({v["server_id"] for v in vids}, {"srv-a", "srv-b"})
        self.assertEqual([v["id"] for v in vids], ["srv-b-v", "srv-a-v"])
        new_reqs = self.opener.requests[before:]
        self.assertEqual(len(new_reqs), 2)
        for req in new_reqs:
            rh = {k.lower(): v for k, v in req.header_items()}
            self.assertFalse(any(k.startswith("x-aster-") for k in rh))
        self.assertEqual(imagehub._cluster_leases, {})

    def test_tts_voice_id_input_affinity_routes_to_voice_home(self):
        self._multi_server("srv-a", tts_workers=4)
        self._multi_server("srv-b", tts_workers=4)
        oid = self._insert_object(
            server_id="srv-b", domain="TTS", kind="voice", local_id="v1",
            local_path="/api/tts/clone_voices/v1/audio", owner="user:1")
        h = self._session_headers()
        cases = [
            ("/api/tts/speak", {"text": "hi", "voice_id": oid}),
            ("/v1/audio/speech", {"input": "hi", "voice_id": oid}),
            ("/api/tts/gw/api/speak",
             {"model": "qwen3-tts", "text": "hi", "voice_id": oid}),
        ]
        for path, body in cases:
            before = len(self.opener.requests)
            r = self.client.post(path, json=body, headers=h)
            self.assertEqual(r.status_code, 200, (path, r.text))
            req = self.opener.requests[-1]
            self.assertIn("192.168.0.71", req.full_url, (path, req.full_url))
            rh = {k.lower(): v for k, v in req.header_items()}
            self.assertEqual(rh["x-aster-model"], "qwen3-tts", path)
        # 未知/越权 voice_id fail-closed 无上游请求
        before = len(self.opener.requests)
        r = self.client.post("/api/tts/speak",
                             json={"text": "hi", "voice_id": "obj_" + "0" * 32},
                             headers=h)
        self.assertEqual(r.status_code, 404, r.text)
        h2 = self._session_headers({"id": "2", "username": "bob",
                                    "is_admin": False})
        r = self.client.post("/api/tts/speak",
                             json={"text": "hi", "voice_id": oid}, headers=h2)
        self.assertIn(r.status_code, (403, 404), r.text)
        self.assertEqual(len(self.opener.requests), before)


    def test_data_origin_synth_job_video_content_cancel_and_tts_batch_delete(self):
        self._multi_server("srv-a")
        self._multi_server("srv-b")
        h1 = self._session_headers()
        h2 = self._session_headers({"id": "2", "username": "bob",
                                    "is_admin": False})
        synth_oid = self._insert_object(
            server_id="srv-b", domain="TTS", kind="job", local_id="sj1",
            local_path="/api/tts/synth_job/sj1", owner="user:1")
        task_oid = self._insert_object(
            server_id="srv-b", domain="VID", kind="task", local_id="vidjob",
            local_path="/api/video/jobs/vidjob", owner="user:1")
        audio_oid = self._insert_object(
            server_id="srv-a", domain="TTS", kind="audio", local_id="aud1",
            local_path="/api/tts/audio/aud1", owner="user:1")
        for method, target, expected in (
                ("GET", f"/api/tts/synth_job/{synth_oid}",
                 "http://192.168.0.71:5578/agent/proxy/5569/api/tts/synth_job/sj1"),
                ("GET", f"/api/video/jobs/{task_oid}/content",
                 "http://192.168.0.71:5578/agent/proxy/5569/api/video/jobs/vidjob/content"),
                ("POST", f"/api/video/jobs/{task_oid}/cancel",
                 "http://192.168.0.71:5578/agent/proxy/5569/api/video/jobs/vidjob/cancel")):
            r = self.client.request(method, target, headers=h1)
            self.assertEqual(r.status_code, 200, (target, r.text))
            self.assertEqual(self.opener.requests[-1].full_url, expected)
        # 越权合成任务读取不触达上游
        before = len(self.opener.requests)
        r = self.client.get(f"/api/tts/synth_job/{synth_oid}", headers=h2)
        self.assertIn(r.status_code, (403, 404))
        self.assertEqual(len(self.opener.requests), before)
        # TTS 历史批量删除按对象原节点分组并重写为本地 ID
        seen = []

        def fake(req, timeout=None):
            seen.append(req)
            return _Resp(b'{"ok":true,"deleted":1}')
        self.opener.response = fake
        r = self.client.post("/api/tts/history/batch-delete",
                             json={"ids": [audio_oid]}, headers=h1)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["deleted"], 1)
        self.assertEqual(len(seen), 1)
        self.assertIn("192.168.0.70", seen[0].full_url)
        self.assertEqual(json.loads(seen[0].data.decode())["ids"], ["aud1"])
        rh = {k.lower(): v for k, v in seen[0].header_items()}
        self.assertFalse(any(k.startswith("x-aster-") for k in rh))

    def test_principal_explicit_invalid_or_conflict_credentials(self):
        self._ocr_server()
        self._seed_key("k1", "key-one-2026")
        self._seed_key("k2", "key-two-2026")
        h = self._session_headers()
        before = len(self.opener.requests)
        # 显式无效 query key 不得回退网页会话 -> 401
        r = self.client.get("/ocr/mineru/health?apikey=bad-key", headers=h)
        self.assertEqual(r.status_code, 401, r.text)
        # query 与 Bearer 冲突 -> 400
        r = self.client.get(
            "/ocr/mineru/health?apikey=key-one-2026",
            headers={"Authorization": "Bearer key-two-2026"})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(len(self.opener.requests), before)

    def test_c2_domain_owned_not_admitted_not_retried(self):
        self._img_server("srv-a", "192.168.0.70", "tok-a", gpus=(0, 1))
        srv_b = self._img_server("srv-b", "192.168.0.71", "tok-b",
                                 gpus=(2, 3))
        imagehub._settings["servers"] = [
            imagehub._server_cfg_by_id("srv-a"), srv_b]
        calls = []

        def fake(req, timeout=None):
            calls.append(req)
            t = _trusted_from_request(req)
            payload = {
                "placement_id": t["x-aster-placement-id"],
                "request_id": t["x-aster-request-id"],
                "attempt_id": t["x-aster-attempt-id"],
                "domain": "IMG", "model": t["x-aster-model"],
                "group_id": t["x-aster-group-id"],
                "gpus": json.loads(t["x-aster-gpus"]),
                "workers": int(t["x-aster-workers"]),
                "mem_budget_mb": int(t["x-aster-mem-budget-mb"]),
            }
            # 模拟节点在 adopt 成功后仍返回契约形状的 not_admitted（缺陷/代理）
            imagehub._get_placement_manager().adopt(payload, server_id="srv-a")
            return _Resp(json.dumps({
                "error": "not_admitted", "executed": False,
                "placement_id": payload["placement_id"],
            }).encode(), status=400)
        self.opener.response = fake
        r = self.client.post(
            "/v1/images/generations",
            json={"prompt": "x", "model": "qwen"},
            headers={**self._session_headers(),
                     "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json().get("error"), "not_admitted")
        self.assertEqual(len(calls), 1)
        self.assertNotIn("192.168.0.71", calls[0].full_url)
        t1 = _trusted_from_request(calls[0])
        mgr = imagehub._get_placement_manager()
        p1 = mgr._placements[t1["x-aster-placement-id"]]
        # I-R2：DOMAIN_OWNED 收到失败响应后 finish 释放组占用（已 adopt 租约保留）
        self.assertEqual(p1["state"], "CENTER_PLACEMENT_FINISHED")
        self.assertEqual(mgr.group_occupancy(), {})
        self.assertEqual(
            [l["state"] for l in imagehub._cluster_leases.values()],
            ["active"])

    def test_i2_base_failure_aborts_placement_and_releases_new_group(self):
        self._img_server("srv-a", "192.168.0.70", "tok-a", gpus=(0, 1))
        self._tokens = {}
        with mock.patch.object(imagehub, "_fwd_tokens", return_value={}):
            r = self.client.post(
                "/v1/images/generations",
                json={"prompt": "x", "model": "qwen"},
                headers={**self._session_headers(),
                         "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(self.opener.requests, [])
        mgr = imagehub._get_placement_manager()
        placements = list(mgr._placements.values())
        self.assertEqual(len(placements), 1)
        self.assertEqual(placements[0]["state"], "CENTER_PLACEMENT_ABORTED")
        self.assertTrue(placements[0]["reservation_released"])
        self.assertEqual(
            [l["state"] for l in imagehub._cluster_leases.values()],
            ["released"])

    def test_i3_error_body_read_exception_releases_admission_and_marks_failed(self):
        self._img_server("srv-a", "192.168.0.70", "tok-a", gpus=(0, 1))
        self.opener.response = _Resp(b'{"detail":"bad"}', status=400)
        with mock.patch.object(imagehub, "_forward_read_body_bounded_sync",
                               side_effect=RuntimeError("read exploded")):
            r = self.client.post(
                "/v1/images/generations",
                json={"prompt": "x", "model": "qwen"},
                headers={**self._session_headers(),
                         "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 502, r.text)
        deadline = time.monotonic() + 2.0
        while (imagehub._forward_active_count() != 0
               and time.monotonic() < deadline):
            time.sleep(0.01)
        self.assertEqual(imagehub._forward_active_count(), 0)
        mgr = imagehub._get_placement_manager()
        p = list(mgr._placements.values())[0]
        self.assertEqual(p["state"], "CENTER_PLACEMENT_FAILED")

    def test_i7_unknown_model_fast_400_and_openai_tts_alias(self):
        self._multi_server("srv-a", tts_workers=4)
        h = self._session_headers()
        with mock.patch.object(imagehub, "_queue_timeout", return_value=600.0):
            for path, body in (
                    ("/v1/images/generations",
                     {"prompt": "x", "model": "no-such-model"}),
                    ("/v1/audio/speech",
                     {"input": "hi", "model": "no-such-tts"}),
                    ("/api/video/generations",
                     {"prompt": "x", "model": "bogus"})):
                t0 = time.monotonic()
                r = self.client.post(path, json=body, headers=h)
                self.assertEqual(r.status_code, 400, (path, r.text))
                self.assertLess(time.monotonic() - t0, 1.0, path)
        # 表单 multipart ASR 未知模型
        boundary = "MB"
        body = _mp_form(boundary, [("model", "bogus-asr")],
                        [("file", "a.wav", b"RIFF", "audio/wav")])
        r = self.client.post(
            "/v1/audio/transcriptions", content=body,
            headers={**h, "Content-Type":
                     f"multipart/form-data; boundary={boundary}"})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(self.opener.requests, [])
        self.assertEqual(imagehub._cluster_leases, {})
        # OpenAI 常见模型名归一为 qwen3-tts 并走中心放置
        r = self.client.post(
            "/v1/audio/speech",
            json={"input": "hi", "model": "tts-1"}, headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        rh = {k.lower(): v
              for k, v in self.opener.requests[-1].header_items()}
        self.assertEqual(rh["x-aster-model"], "qwen3-tts")

    def test_c3_asr_ocr_no_capability_fast_503(self):
        self._multi_server("srv-a")
        h = self._session_headers()
        # ASR 心跳 available=false（现网 70 整池限制形态）
        self._heartbeat("srv-a", "ASR", "qwen3-asr-1.7b", gpus=(3,),
                        available=False)
        boundary = "AB"
        body = _mp_form(boundary, [("model", "qwen3-asr-1.7b")],
                        [("file", "a.wav", b"RIFF", "audio/wav")])
        with mock.patch.object(imagehub, "_queue_timeout", return_value=600.0):
            t0 = time.monotonic()
            r = self.client.post(
                "/v1/audio/transcriptions", content=body,
                headers={**h, "Content-Type":
                         f"multipart/form-data; boundary={boundary}"})
            self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(r.json().get("reason"), "no_candidate")
        self.assertEqual(self.opener.requests, [])
        self.assertEqual(imagehub._cluster_leases, {})
        # OCR/PADDLEOCR 外部未接入（无心跳）快速 503
        imagehub._cluster_status.clear()
        with mock.patch.object(imagehub, "_queue_timeout", return_value=600.0):
            for path, body in (("/ocr/mineru/file_parse",
                                b'{"x":1}'),
                               ("/paddleocr/ocr", b'{"x":1}')):
                t0 = time.monotonic()
                r = self.client.post(
                    path, content=body,
                    headers={**h, "Content-Type": "application/json"})
                self.assertLess(time.monotonic() - t0, 1.0)
                self.assertEqual(r.status_code, 503, (path, r.text))
                self.assertEqual(r.json().get("reason"), "no_candidate")
            r = self.client.get("/ocr/mineru/health", headers=h)
            self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(self.opener.requests, [])
        self.assertEqual(imagehub._cluster_leases, {})

    def test_i5_center_asr_history_batch_delete_and_clear(self):
        imagehub._ensure_schema()
        conn = imagehub.db()
        try:
            for rid, owner, sid, created in (
                    ("a1", "user:1", "srv-70", 100.0),
                    ("a2", "user:2", "srv-71", 110.0),
                    ("a3", None, "srv-70", 120.0)):
                conn.execute(
                    "INSERT INTO asr_results(id,created,model,language,text,"
                    "chars,duration,elapsed,rtf,owner,server_id) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (rid, created, "qwen3-asr-1.7b", "auto", "t", 1, 1.0,
                     0.5, 0.5, owner, sid))
            conn.commit()
        finally:
            conn.close()
        h1 = self._session_headers()
        h_admin = self._session_headers({"id": "9", "username": "root",
                                         "is_admin": True})
        r = self.client.post("/api/asr/history/batch-delete",
                             json={"ids": ["a1", "a2", "a3"]}, headers=h1)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["deleted"], 1)
        r = self.client.post("/api/asr/history/batch-delete",
                             json={"ids": ["a2", "a3"]}, headers=h_admin)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["deleted"], 2)
        conn = imagehub.db()
        try:
            n = conn.execute("SELECT COUNT(*) FROM asr_results").fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(n, 0)
        # 管理员 clear 删除各节点 server_id 行
        conn = imagehub.db()
        try:
            conn.execute(
                "INSERT INTO asr_results(id,created,model,language,text,"
                "chars,duration,elapsed,rtf,owner,server_id) "
                "VALUES('b1',1,'m','auto','t',1,1,0.5,0.5,'user:1','srv-70'),"
                "('b2',2,'m','auto','t',1,1,0.5,0.5,'user:2','srv-71')")
            conn.commit()
        finally:
            conn.close()
        r = self.client.post("/api/asr/history/clear", headers=h_admin)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["deleted"], 2)


class MultipartAndSubpathSecurityTests(_CenterBase):
    def test_multipart_parser_differential_fail_closed(self):
        self._ocr_server()
        h = self._session_headers()
        before = len(self.opener.requests)
        bad_bodies = [
            # 重复 boundary 参数
            ("multipart/form-data; boundary=a; boundary=b",
             _mp_form("a", [("model", "x")])),
            # 非规范 boundary 参数名（旧正则误命中）
            ("multipart/form-data; foo-boundary=a",
             _mp_form("a", [("model", "x")])),
            # quoted boundary 内含空格（非规范）
            ('multipart/form-data; boundary="a b"',
             _mp_form("a b", [("model", "x")])),
            # RFC5987 name* 形式
            ("multipart/form-data; boundary=a",
             b"--a\r\nContent-Disposition: form-data; "
             b"name*=UTF-8''object_id\r\n\r\nobj_" + b"0" * 32 +
             b"\r\n--a--\r\n"),
            # 非 form-data disposition
            ("multipart/form-data; boundary=a",
             b"--a\r\nContent-Disposition: attachment; name=\"model\""
             b"\r\n\r\nqwen3-tts\r\n--a--\r\n"),
            # 重复 Content-Disposition 头
            ("multipart/form-data; boundary=a",
             b"--a\r\nContent-Disposition: form-data; name=\"model\""
             b"\r\nContent-Disposition: form-data; name=\"model\""
             b"\r\n\r\nx\r\n--a--\r\n"),
            # 重复 name 参数
            ("multipart/form-data; boundary=a",
             b"--a\r\nContent-Disposition: form-data; name=\"model\"; "
             b"name=\"object_id\"\r\n\r\nx\r\n--a--\r\n"),
            # 非空 preamble
            ("multipart/form-data; boundary=a",
             b"junk\r\n" + _mp_form("a", [("model", "x")])),
            # 非空 epilogue
            ("multipart/form-data; boundary=a",
             _mp_form("a", [("model", "x")]) + b"junk"),
        ]
        for ct, body in bad_bodies:
            r = self.client.post(
                "/ocr/mineru/file_parse", content=body,
                headers={**h, "Content-Type": ct})
            self.assertEqual(r.status_code, 400, (ct, r.text))
        self.assertEqual(len(self.opener.requests), before)
        # 规范 multipart 仍可用
        body = _mp_form("a", [("model", "x")],
                        [("file", "a.bin", b"ZZZ", "application/octet-stream")])
        r = self.client.post(
            "/ocr/mineru/file_parse", content=body,
            headers={**h, "Content-Type": "multipart/form-data; boundary=a"})
        self.assertEqual(r.status_code, 200, r.text)

    def test_asset_subpath_encoding_reject_and_query_rewrite(self):
        self._ocr_server()
        asset_oid = self._insert_object(
            server_id="srv-70", kind="asset", local_id="file-3",
            local_path="/asset?object_id=file-3", owner="user:1")
        h = self._session_headers()
        before = len(self.opener.requests)
        for bad_path in ("%252e%252e%252fsecret", "%2e%2e%2fsecret",
                         "a%5cb.png", "..%2Fsecret", "%252f"):
            r = self.client.get(
                f"/ocr/mineru/asset?object_id={asset_oid}&path={bad_path}",
                headers=h)
            self.assertEqual(r.status_code, 400, (bad_path, r.text))
        self.assertEqual(len(self.opener.requests), before)
        # 合法相对子路径：校验后重写规范 query（小写 %2f / 字面 / 统一编码）
        r = self.client.get(
            f"/ocr/mineru/asset?object_id={asset_oid}&path=a%2fb.png",
            headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        url = self.opener.requests[-1].full_url
        self.assertIn("path=a%2Fb.png", url)

    def test_streaming_json_duplicate_key_detected(self):
        self._ocr_server()
        h = self._session_headers()
        big = 'B' * (1100 * 1024)
        body = ('{"x":1,"x":2,"pad":"' + big + '","object_id":"x"}').encode()
        before = len(self.opener.requests)
        r = self.client.post(
            "/ocr/mineru/file_parse", content=body,
            headers={**h, "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(len(self.opener.requests), before)


if __name__ == "__main__":
    unittest.main()


class FixRound2Tests(_CenterBase):
    _multi_server = RouteClassificationTests._multi_server

    def _fake_tts_multi(self, r):
        host = r.full_url
        if "/api/tts/clone_voices" in host:
            if "192.168.0.71" in host:
                return _Resp(b'{"voices":[{"id":"v_legacy5678","owner":"user:1"}]}')
            return _Resp(b'{"voices":[]}')
        return _Resp(b'{"ok":true}')

    def test_r1_dual_active_tts_all_entries_placement_no_503(self):
        self._multi_server("srv-a")
        self._multi_server("srv-b")
        self.opener.response = self._fake_tts_multi
        headers = self._session_headers()
        cases = [
            ("POST", "/api/tts/batch", b'{"items":[]}',
             "application/json"),
            ("POST", "/api/tts/voices/clone",
             _mp_form("a", [("model", "qwen3-tts")]),
             "multipart/form-data; boundary=a"),
            ("POST", "/api/tts/voices/design",
             b'{"model":"qwen3-tts","description":"d","sample_text":"x"}',
             "application/json"),
            ("POST", "/api/tts/load", b'{"model":"qwen3-tts"}',
             "application/json"),
            ("POST", "/api/tts/unload", b'{"model":"qwen3-tts"}',
             "application/json"),
            ("POST", "/api/tts/preload", b'{"model":"qwen3-tts"}',
             "application/json"),
            ("POST", "/api/tts/adapter/load", b'{"adapter_id":"a"}',
             "application/json"),
            ("POST", "/api/tts/adapter/unload", b"{}", "application/json"),
            ("POST", "/api/tts/synth_group", b'{"text":"x","items":[]}',
             "application/json"),
            ("POST", "/api/tts/synth_job", b'{"text":"x","items":[]}',
             "application/json"),
            ("POST", "/api/tts/design_job",
             b'{"text":"x","description":"d","models":["qwen3-tts"]}',
             "application/json"),
            ("POST", "/api/tts/clone_job",
             _mp_form("a", [("model", "qwen3-tts")]),
             "multipart/form-data; boundary=a"),
            ("POST", "/api/tts/gw/api/unload", b'{"model":"qwen3-tts"}',
             "application/json"),
        ]
        for method, path, body, ctype in cases:
            before = len(self.opener.requests)
            r = self.client.request(
                method, path, content=body,
                headers={**headers, "Content-Type": ctype})
            self.assertEqual(r.status_code, 200, (path, r.text))
            self.assertNotIn("multi_node_endpoint_unsupported", r.text)
            self.assertNotIn("data_origin_unknown", r.text)
            new = self.opener.requests[before:]
            self.assertEqual(len(new), 1, path)
            rh = {k.lower(): v for k, v in new[0].header_items()}
            self.assertIn("x-aster-placement-id", rh, path)
            self.assertIn("x-aster-group-id", rh, path)

    def test_r1_tts_status_history_audio_synth_job_fanout_merge(self):
        self._multi_server("srv-a")
        self._multi_server("srv-b")
        headers = self._session_headers()
        calls = []

        def fake(req, timeout=None):
            calls.append(req.full_url)
            host = req.full_url
            if "/api/tts/status" in host:
                active = 2 if "192.168.0.70" in host else 3
                return _Resp(json.dumps({
                    "loaded": True, "state": "ready", "active": active,
                    "pending": 0, "models": {"qwen3-tts": {}},
                    "workers": [{"port": 5570, "gpu": 2, "state": "ready"}],
                }).encode())
            if "/api/tts/history" in host:
                sid = "a" if "192.168.0.70" in host else "b"
                return _Resp(json.dumps({
                    "rows": [{
                        "id": sid + "1", "created": 100 if sid == "a" else 200,
                        "text": "t-" + sid, "file": "f-" + sid + ".wav",
                        "model": "qwen3-tts" if sid == "a" else "cosyvoice3",
                        "grp": "g1", "variant": "custom",
                    }], "total": 1, "limit": 50, "offset": 0,
                }).encode())
            if "/api/tts/audio/old.wav" in host:
                if "192.168.0.70" in host:
                    return _Resp(b"no", status=404)
                return _Resp(b"RIFFOLD", headers={"Content-Type": "audio/wav"})
            if "/api/tts/synth_job/oldjob" in host:
                if "192.168.0.70" in host:
                    return _Resp(b'{"detail":"nope"}', status=404)
                return _Resp(b'{"id":"oldjob","status":"done"}')
            return _Resp(b'{"ok":true}')

        self.opener.response = fake
        r = self.client.get("/api/tts/status", headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["active"], 5)
        self.assertEqual(len(d["nodes"]), 2)
        self.assertEqual({w["server_id"] for w in d["workers"]},
                         {"srv-a", "srv-b"})
        r = self.client.get("/api/tts/history", headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["total"], 2)
        self.assertEqual([x["server_id"] for x in d["rows"]],
                         ["srv-b", "srv-a"])
        self.assertEqual(d["rows"][0]["text"], "t-b")
        r = self.client.get("/api/tts/history?model=cosyvoice3", headers=headers)
        self.assertEqual(r.json()["total"], 1)
        self.assertEqual(r.json()["rows"][0]["server_id"], "srv-b")
        r = self.client.get("/api/tts/audio/old.wav", headers=headers)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.content, b"RIFFOLD")
        r = self.client.get("/api/tts/synth_job/oldjob", headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json().get("status"), "done")
        # 单节点失败必须标注 unavailable，不静默丢弃
        def partial(req, timeout=None):
            if "192.168.0.71" in req.full_url:
                return _Resp(b'{"error":"down"}', status=503)
            return fake(req, timeout=timeout)
        self.opener.response = partial
        r = self.client.get("/api/tts/voices?apikey=", headers=headers)
        # /api/tts/voices 是 worker 代理响应；直接测 status 的 unavailable 标记
        r = self.client.get("/api/tts/status", headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual([u["server_id"] for u in r.json()["unavailable"]],
                         ["srv-b"])

    def test_r2_node_legacy_gate_active_only_and_direct_single_compat(self):
        import copy as _copy
        old_role = imagehub.APP_ROLE
        old_img = _copy.deepcopy(imagehub._IMG_GROUPS)
        old_tts = _copy.deepcopy(imagehub._TTS_GROUPS)
        old_asr = _copy.deepcopy(imagehub._ASR_GROUPS)
        try:
            imagehub.APP_ROLE = "node"
            with imagehub._IMG_GROUPS_LOCK:
                imagehub._IMG_GROUPS.clear()
                imagehub._IMG_GROUPS["lease-r"] = {
                    "id": "lease-r", "epoch": 1, "domain": "IMG",
                    "gpus": [0], "model": "qwen", "group_id": "g-r",
                    "users": 0, "active": 0, "pending": 0,
                    "resident": True, "releasing": False, "stopping": False,
                }
            self.assertFalse(imagehub._node_legacy_placement_blocked("IMG"))
            req = _make_request("/api/compare", method="POST")
            imagehub._img_reject_unhandled_placement(req)
            self.assertIsNone(imagehub._img_placement_ensure(
                req, "IMG", "qwen"))
            with imagehub._IMG_GROUPS_LOCK:
                imagehub._IMG_GROUPS["lease-r"]["users"] = 1
            self.assertTrue(imagehub._node_legacy_placement_blocked("IMG"))
            with self.assertRaises(imagehub.HTTPException) as ei:
                imagehub._img_reject_unhandled_placement(req)
            self.assertEqual(ei.exception.status_code, 503)
            # TTS：驻留/空闲组不阻塞 legacy 控制/批处理，仅活跃引用阻塞
            with imagehub._TTS_LEASE_CV:
                imagehub._TTS_GROUPS.clear()
                imagehub._TTS_GROUPS["lease-t"] = {
                    "id": "lease-t", "epoch": 1, "gpus": [2],
                    "model": "qwen3-tts", "group_id": "g-t",
                    "users": 0, "active": 0, "pending": 0,
                    "resident": True, "releasing": False, "stopping": False,
                }
            self.assertIsNone(imagehub._tts_request_group_context(
                _make_request("/api/tts/speak", method="POST")))
            with imagehub._TTS_LEASE_CV:
                imagehub._TTS_GROUPS["lease-t"]["active"] = 1
            self.assertTrue(imagehub._node_legacy_placement_blocked("TTS"))
            # ASR：空闲组不阻塞 preload/历史，活跃阻塞
            with imagehub._ASR_GROUPS_LOCK:
                imagehub._ASR_GROUPS.clear()
                imagehub._ASR_GROUPS["lease-a"] = {
                    "id": "lease-a", "epoch": 1, "gpus": [3],
                    "model": "qwen3-asr-1.7b", "group_id": "g-a",
                    "users": 0, "active": 0, "pending": 0,
                    "releasing": False, "stopping": False,
                }
            self.assertFalse(imagehub._node_legacy_placement_blocked("ASR"))
            with imagehub._ASR_GROUPS_LOCK:
                imagehub._ASR_GROUPS["lease-a"]["users"] = 1
            self.assertTrue(imagehub._node_legacy_placement_blocked("ASR"))
        finally:
            imagehub.APP_ROLE = old_role
            with imagehub._IMG_GROUPS_LOCK:
                imagehub._IMG_GROUPS.clear()
                imagehub._IMG_GROUPS.update(old_img)
            with imagehub._TTS_LEASE_CV:
                imagehub._TTS_GROUPS.clear()
                imagehub._TTS_GROUPS.update(old_tts)
            with imagehub._ASR_GROUPS_LOCK:
                imagehub._ASR_GROUPS.clear()
                imagehub._ASR_GROUPS.update(old_asr)

    def test_r3_single_live_owner_forbidden_no_fallback_and_null_admin_only(self):
        self._multi_server("srv-a")
        self.opener.response = _Resp(b"RIFF", headers={"Content-Type": "audio/wav"})
        self._insert_object(server_id="srv-a", domain="TTS", kind="audio",
                            local_id="legacy-audio.wav",
                            local_path="/api/tts/audio/legacy-audio.wav",
                            owner="user:1")
        self._insert_object(server_id="srv-a", domain="TTS", kind="audio",
                            local_id="legacy-null.wav",
                            local_path="/api/tts/audio/legacy-null.wav",
                            owner=None)
        h1 = self._session_headers()
        h2 = self._session_headers({"id": "2", "username": "bob",
                                    "is_admin": False})
        h_admin = self._session_headers({"id": "9", "username": "root",
                                         "is_admin": True})
        before = len(self.opener.requests)
        for target, hdr in (
                ("/api/tts/audio/legacy-audio.wav", h2),
                ("/api/tts/audio/legacy-null.wav", h1),
                ("/api/tts/audio/legacy-null.wav", h2)):
            r = self.client.get(target, headers=hdr)
            self.assertIn(r.status_code, (403, 404), (target, r.text))
        self.assertEqual(len(self.opener.requests), before,
                         "对象存在但无权不得走单活兼容透传")
        r = self.client.get("/api/tts/audio/legacy-audio.wav", headers=h1)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.content, b"RIFF")
        r = self.client.get("/api/tts/audio/legacy-null.wav", headers=h_admin)
        self.assertEqual(r.status_code, 200, r.text)
        # 完全无对象行的旧本地文件仍可单活兼容
        before = len(self.opener.requests)
        r = self.client.get("/api/tts/audio/legacy-unregistered.wav",
                            headers=h1)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(self.opener.requests), before + 1)

    def test_r3_node_direct_endpoints_min_auth_and_owner(self):
        old_role = imagehub.APP_ROLE
        old_voices_dir = imagehub.TTS_VOICES_DIR
        tmpv = tempfile.mkdtemp(prefix="fixr2-voices-")
        try:
            imagehub.APP_ROLE = "node"
            imagehub.TTS_VOICES_DIR = tmpv
            conn = imagehub.db()
            try:
                now = time.time()
                conn.execute(
                    "INSERT INTO tts_audio(id,created,variant,text,language,"
                    "speaker,instruct,file,duration,elapsed,size,status,model,"
                    "grp,voice,owner) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("own-row", now, "custom", "hi", "Chinese", "V", "",
                     "own.wav", 0.1, 0.1, 4, "ok", "qwen3-tts", None, "", "user:1"))
                conn.execute(
                    "INSERT INTO tts_audio(id,created,variant,text,language,"
                    "speaker,instruct,file,duration,elapsed,size,status,model,"
                    "grp,voice,owner) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("old-row", now, "custom", "hi", "Chinese", "V", "",
                     "old.wav", 0.1, 0.1, 4, "ok", "qwen3-tts", None, "", None))
                conn.execute(
                    "INSERT INTO jobs(id,prompt,models,created,results,status,"
                    "owner) VALUES(?,?,?,?,?,?,?)",
                    ("job-own", "p", '["qwen"]', now, "[]", "done", "user:1"))
                conn.execute(
                    "INSERT INTO jobs(id,prompt,models,created,results,status,"
                    "owner) VALUES(?,?,?,?,?,?,?)",
                    ("job-old", "p", '["qwen"]', now, "[]", "done", None))
                conn.commit()
            finally:
                conn.close()
            open(os.path.join(imagehub.TTS_OUT_DIR, "own.wav"), "wb").write(b"RIFF")
            open(os.path.join(imagehub.TTS_OUT_DIR, "old.wav"), "wb").write(b"RIFF")
            open(os.path.join(tmpv, "v_12345678.wav"), "wb").write(b"RIFF")
            with open(os.path.join(tmpv, "v_12345678.json"), "w",
                      encoding="utf-8") as f:
                json.dump({"id": "v_12345678", "owner": "user:1"}, f)
            open(os.path.join(tmpv, "v_87654321.wav"), "wb").write(b"RIFF")
            with open(os.path.join(tmpv, "v_87654321.json"), "w",
                      encoding="utf-8") as f:
                json.dump({"id": "v_87654321"}, f)

            def nreq(path, method="GET", user=None):
                r = _make_request(path, method=method)
                if user:
                    r.scope["forwarded_user"] = user
                return r
            u1 = {"id": "1", "username": "alice", "is_admin": False}
            u2 = {"id": "2", "username": "bob", "is_admin": False}
            adm = {"id": "9", "username": "root", "is_admin": True}
            self.assertEqual(imagehub.v1_job("job-own", nreq("/v1/jobs/x", user=u1))["id"], "job-own")
            with self.assertRaises(imagehub.HTTPException) as ei:
                imagehub.v1_job("job-own", nreq("/v1/jobs/x", user=u2))
            self.assertIn(ei.exception.status_code, (403, 404))
            with self.assertRaises(imagehub.HTTPException):
                imagehub.v1_job("job-old", nreq("/v1/jobs/x", user=u1))
            self.assertEqual(imagehub.v1_job("job-old", nreq("/v1/jobs/x", user=adm))["id"], "job-old")
            d1 = imagehub.api_tts_history(nreq("/api/tts/history", user=u1))
            self.assertEqual([r["id"] for r in d1["rows"]], ["own-row"])
            d2 = imagehub.api_tts_history(nreq("/api/tts/history", user=u2))
            self.assertEqual(d2["rows"], [])
            da = imagehub.api_tts_history(nreq("/api/tts/history", user=adm))
            self.assertEqual({r["id"] for r in da["rows"]}, {"own-row", "old-row"})
            with self.assertRaises(imagehub.HTTPException) as ei:
                imagehub.api_tts_audio("own.wav", nreq("/x", user=u2))
            self.assertEqual(ei.exception.status_code, 404)
            self.assertEqual(imagehub.api_tts_audio("own.wav", nreq("/x", user=u1)).status_code, 200)
            with self.assertRaises(imagehub.HTTPException) as ei:
                imagehub.api_tts_history_delete("own-row", nreq("/x", user=u2))
            self.assertEqual(ei.exception.status_code, 404)
            with self.assertRaises(imagehub.HTTPException):
                imagehub.api_tts_clone_voice_delete("v_12345678", nreq("/x", user=u2))
            with self.assertRaises(imagehub.HTTPException):
                imagehub.api_tts_clone_voice_delete("v_87654321", nreq("/x", user=u1))
            self.assertEqual(imagehub.api_tts_clone_voice_delete(
                "v_12345678", nreq("/x", user=u1)).get("ok"), True)
            self.assertEqual(imagehub.api_tts_clone_voice_delete(
                "v_87654321", nreq("/x", user=adm)).get("ok"), True)
        finally:
            imagehub.APP_ROLE = old_role
            imagehub.TTS_VOICES_DIR = old_voices_dir

    def test_r4_old_voice_id_single_multi_backfill_ambiguous(self):
        # 单活旧未注册 voice_id：中心放置成功
        self._multi_server("srv-a")
        h = self._session_headers()
        r = self.client.post("/api/tts/gw/api/speak",
                             json={"model": "qwen3-tts", "text": "hi",
                                   "voice_id": "v_legacy1234"}, headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        rh = {k.lower(): v for k, v in self.opener.requests[-1].header_items()}
        self.assertIn("x-aster-placement-id", rh)
        # 多活：探测到唯一归属 srv-b 并回填
        self._multi_server("srv-b")
        self.opener.response = self._fake_tts_multi
        before = len(self.opener.requests)
        r = self.client.post("/api/tts/gw/api/speak",
                             json={"model": "qwen3-tts", "text": "hi",
                                   "voice_id": "v_legacy5678"}, headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        new = self.opener.requests[before:]
        final = [q for q in new
                 if "/api/tts/gw/api/speak" in q.full_url]
        self.assertEqual(len(final), 1)
        self.assertIn("192.168.0.71", final[0].full_url)
        rh = {k.lower(): v for k, v in final[0].header_items()}
        self.assertIn("x-aster-placement-id", rh)
        obj = self._insert_object  # noqa
        conn = imagehub.db(readonly=True)
        try:
            row = conn.execute(
                "SELECT server_id FROM cluster_objects WHERE domain='TTS' "
                "AND kind='voice' AND local_id='v_legacy5678'").fetchone()
        finally:
            conn.close()
        self.assertEqual(row[0], "srv-b")
        # 多节点无法判定（两边都无）明确错误且不触达最终 speak
        imagehub._ensure_schema()
        conn = imagehub.db(); conn.execute(
            "DELETE FROM cluster_objects WHERE local_id='v_legacy5678'")
        conn.commit(); conn.close()
        imagehub._FORWARD_VOICE_PROBE_CACHE.clear()
        self.opener.response = lambda req, timeout=None: _Resp(
            b'{"voices":[]}') if "/api/tts/clone_voices" in req.full_url else _Resp()
        before = len(self.opener.requests)
        r = self.client.post("/api/tts/gw/api/speak",
                             json={"model": "qwen3-tts", "text": "hi",
                                   "voice_id": "v_legacy5678"}, headers=h)
        self.assertIn(r.status_code, (404, 409), r.text)
        self.assertFalse(any("/api/tts/gw/api/speak" in q.full_url
                             for q in self.opener.requests[before:]))
        # /api/tts/speak 同样支持旧 voice_id
        imagehub._FORWARD_VOICE_PROBE_CACHE.clear()
        self.opener.response = self._fake_tts_multi
        r = self.client.post("/api/tts/speak",
                             json={"text": "hi", "speaker": "Vivian",
                                   "voice_id": "v_legacy5678"}, headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        # 新克隆/设计/LoRA 对象注册 helper（kind=voice）
        captured = []
        import app as _app
        old_role = _app.APP_ROLE
        try:
            _app.APP_ROLE = "node"
            with mock.patch.object(_app, "_node_objects_register",
                                   side_effect=lambda ctx, objs: captured.append(
                                       (ctx.get("placement_id"), objs)) or {}):
                _app._tts_register_voice_object(
                    {"placement_id": "plc_v"}, "v_new123456",
                    "/api/tts/clone_voices/v_new123456/audio")
            self.assertEqual(captured[0][0], "plc_v")
            self.assertEqual(captured[0][1][0]["kind"], "voice")
            self.assertEqual(captured[0][1][0]["local_id"], "v_new123456")
        finally:
            _app.APP_ROLE = old_role

    def test_ir1_exclude_all_candidates_fast_503(self):
        self._multi_server("srv-a")
        self._multi_server("srv-b")
        h = self._session_headers()
        calls = []

        def fake(req, timeout=None):
            calls.append(req)
            t = _trusted_from_request(req)
            return _Resp(json.dumps({
                "error": "not_admitted", "executed": False,
                "placement_id": t["x-aster-placement-id"]}).encode(),
                status=400)
        self.opener.response = fake
        with mock.patch.object(imagehub, "_queue_timeout", return_value=600.0):
            t0 = time.monotonic()
            r = self.client.post(
                "/v1/images/generations",
                json={"prompt": "x", "model": "qwen"},
                headers={**h, "Content-Type": "application/json"})
            elapsed = time.monotonic() - t0
        # I-R2-1：全部候选被排除后保留并返回节点原始 400（不改成 503 no_candidate）
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(r.json().get("error"), "not_admitted")
        self.assertLess(elapsed, 1.0)
        self.assertEqual(len(calls), 2)
        mgr = imagehub._get_placement_manager()
        placements = list(mgr._placements.values())
        self.assertEqual(len(placements), 2)
        self.assertTrue(all(p["state"] == "CENTER_PLACEMENT_ABORTED"
                            for p in placements))

    def test_ir2_domain_owned_failure_releases_occupancy_immediately(self):
        self._multi_server("srv-a")
        h = self._session_headers()
        calls = []

        def fake(req, timeout=None):
            calls.append(req)
            t = _trusted_from_request(req)
            payload = {
                "placement_id": t["x-aster-placement-id"],
                "request_id": t["x-aster-request-id"],
                "attempt_id": t["x-aster-attempt-id"],
                "domain": "IMG", "model": t["x-aster-model"],
                "group_id": t["x-aster-group-id"],
                "gpus": json.loads(t["x-aster-gpus"]),
                "workers": int(t["x-aster-workers"]),
                "mem_budget_mb": int(t["x-aster-mem-budget-mb"]),
            }
            imagehub._get_placement_manager().adopt(payload, server_id="srv-a")
            if len(calls) == 1:
                return _Resp(b'{"error":"bad input"}', status=400)
            return _Resp(b'{"ok":true}')
        self.opener.response = fake
        r = self.client.post(
            "/v1/images/generations", json={"prompt": "x", "model": "qwen"},
            headers={**h, "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 400, r.text)
        mgr = imagehub._get_placement_manager()
        self.assertEqual(mgr.group_occupancy(), {})
        self.assertEqual(list(mgr._placements.values())[0]["state"],
                         "CENTER_PLACEMENT_FINISHED")
        with mock.patch.object(imagehub, "_queue_timeout", return_value=600.0):
            t0 = time.monotonic()
            r = self.client.post(
                "/v1/images/generations",
                json={"prompt": "x", "model": "qwen"},
                headers={**h, "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertLess(time.monotonic() - t0, 1.0)

    def test_ir3_live_excludes_drain_empty_models_no_capability(self):
        self._multi_server("srv-a")
        srv_b = self._multi_server("srv-b")
        srv_b["drain"] = True
        empty = self._server(
            "srv-empty", "192.168.0.73", "tok-empty", gpus=(0, 1),
            domains={"TTS": {"enabled": True, "models": {}},
                     "ASR": {"enabled": True, "models": {}}})
        imagehub._settings["servers"].append(empty)
        self._agent("srv-empty")
        live_tts = imagehub._forward_live_domain_servers("TTS")
        self.assertEqual([s for s, _ in live_tts], ["srv-a"])
        live_asr = imagehub._forward_live_domain_servers("ASR")
        self.assertEqual([s for s, _ in live_asr], ["srv-a"])
        h = self._session_headers()
        before = len(self.opener.requests)
        r = self.client.get("/api/tts/status", headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(self.opener.requests), before + 1)
        before = len(self.opener.requests)
        r = self.client.post("/api/asr/preload",
                             json={"model": "qwen3-asr-1.7b"}, headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(self.opener.requests), before + 1)

    def test_ir4_non_ascii_multipart_filename_accepted(self):
        self._ocr_server()
        h = self._session_headers()
        # 原始 UTF-8 中文 filename
        body = _mp_form("a", [("model", "mineru")],
                        [("file", "中文录音.wav", b"ZZZ", "audio/wav")])
        r = self.client.post(
            "/ocr/mineru/file_parse", content=body,
            headers={**h, "Content-Type": "multipart/form-data; boundary=a"})
        self.assertEqual(r.status_code, 200, r.text)
        # RFC5987 filename*
        body2 = (b"--a\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
                 b"mineru\r\n--a\r\nContent-Disposition: form-data; "
                 b"name=\"file\"; filename*=UTF-8''%E4%B8%AD%E6%96%87.wav\r\n"
                 b"Content-Type: audio/wav\r\n\r\nZZZ\r\n--a--\r\n")
        r = self.client.post(
            "/ocr/mineru/file_parse", content=body2,
            headers={**h, "Content-Type": "multipart/form-data; boundary=a"})
        self.assertEqual(r.status_code, 200, r.text)
        # 重复 filename 仍 fail-closed
        body3 = (b"--a\r\nContent-Disposition: form-data; name=\"model\"; "
                 b"filename=\"a.wav\"; filename=\"b.wav\"\r\n\r\nmineru\r\n"
                 b"--a--\r\n")
        r = self.client.post(
            "/ocr/mineru/file_parse", content=body3,
            headers={**h, "Content-Type": "multipart/form-data; boundary=a"})
        self.assertEqual(r.status_code, 400, r.text)

    def test_minor_percent_semicolon_admin_token_and_clear_size(self):
        self._multi_server("srv-a")
        self.assertEqual(
            imagehub._forward_validate_query_subpath(
                {"local_path": "/asset"}, "100%.png"), "100%.png")
        with self.assertRaises(imagehub._ForwardRouteError):
            imagehub._forward_validate_query_subpath(
                {"local_path": "/asset"}, "%2e%2e/x")
        q = imagehub._forward_rewrite_query_param(
            "object_id=x;path=a%2fb.png&z=1", "path", "a/b.png")
        self.assertIn(";", q)
        self.assertIn("path=a%2Fb.png", q)
        # 管理令牌透传到 fanout/直接回源
        req = _make_request("/api/tts/history", headers={"x-admin-token": "adm"})
        self.opener.response = _Resp(b'{"ok":true}')
        imagehub._forward_direct_http_sync(
            req, "srv-a", "GET", "/api/tts/history", "", None, 1.0)
        rh = {k.lower(): v for k, v in self.opener.requests[-1].header_items()}
        self.assertEqual(rh.get("x-admin-token"), "adm")
        # data_clear 先检查 size，不读大 body
        class _Spool:
            size = 2 * 1024 * 1024
            def read_all(self):
                raise AssertionError("must not read oversized body")
        import asyncio as _aio
        with self.assertRaises(imagehub._ForwardRouteError) as ei:
            _aio.run(imagehub._forward_build_data_clear_response(
                _make_request("/api/tts/history/clear", method="POST"),
                "/api/tts/history/clear", {"domain": "TTS"},
                _Spool(), "user:1", False))
        self.assertEqual(ei.exception.status_code, 400)


class FixRound3CenterTests(_CenterBase):
    _multi_server = RouteClassificationTests._multi_server

    def _tts_multi_model_server(self, sid="srv-a", address="192.168.0.70",
                                token="tok-a", models=("qwen3-tts",)):
        gpu_map = {m: 2 + i for i, m in enumerate(models)}
        domains = {"TTS": {"enabled": True, "models": {
            m: {"enabled": True, "gpus": [gpu_map[m]], "workers": 1,
                "cards": 1, "concurrency": 1} for m in models}}}
        srv = self._server(sid, address, token, gpus=(0, 1, 2, 3, 4, 5, 6),
                           domains=domains)
        if imagehub._server_cfg_by_id(sid) is None:
            imagehub._settings["servers"].append(srv)
        self._agent(sid)
        for m in models:
            self._heartbeat(sid, "TTS", m, gpus=(gpu_map[m],))
        return srv

    def test_n1_locator_arrays_null_multi_voice_and_conflict(self):
        self._tts_multi_model_server()
        h = self._session_headers()
        # 多 item 同 voice_id / 含 null voice_id：数组集合语义不 400
        body = {"text": "hi", "items": [
            {"model": "qwen3-tts", "kind": "clone",
             "voice_id": "v_shared1234"},
            {"model": "qwen3-tts", "kind": "clone",
             "voice_id": "v_shared1234"},
            {"model": "qwen3-tts", "kind": "preset",
             "speaker": "Vivian", "voice_id": None},
        ]}
        r = self.client.post("/api/tts/synth_job", json=body, headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertNotEqual(r.json().get("reason"), "locator_duplicate")
        rh = {k.lower(): v for k, v in self.opener.requests[-1].header_items()}
        self.assertIn("x-aster-placement-id", rh)
        # batch 多段 clone 重复 voice_id / null 也允许
        batch = {"items": [
            {"id": "a", "variant": "clone", "text": "x",
             "voice_id": "v_shared1234"},
            {"id": "b", "variant": "custom", "text": "y",
             "speaker": "Vivian", "voice_id": None},
        ]}
        r = self.client.post("/api/tts/batch", json=batch, headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        # 不同服务器上的 voice 对象无法同节点 -> 明确冲突错误而非 locator_duplicate
        self._tts_multi_model_server("srv-b", "192.168.0.71", "tok-b")
        oid_a = self._insert_object(
            server_id="srv-a", domain="TTS", kind="voice", local_id="va",
            local_path="/api/tts/clone_voices/va/audio", owner="user:1")
        oid_b = self._insert_object(
            server_id="srv-b", domain="TTS", kind="voice", local_id="vb",
            local_path="/api/tts/clone_voices/vb/audio", owner="user:1")
        before = len(self.opener.requests)
        r = self.client.post("/api/tts/synth_job", json={
            "text": "hi", "items": [
                {"model": "qwen3-tts", "kind": "clone", "voice_id": oid_a},
                {"model": "qwen3-tts", "kind": "clone", "voice_id": oid_b},
            ]}, headers=h)
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(r.json().get("reason"), "locator_conflict")
        self.assertEqual(len(self.opener.requests), before)

    def test_n1_gateway_models_model_parsing_and_group_model(self):
        models = ("qwen3-tts", "cosyvoice3", "moss-vg", "voxcpm2")
        self._tts_multi_model_server(models=models)
        h = self._session_headers()
        cases = [
            ("/api/tts/synth_job",
             {"text": "hi", "items": [
                 {"model": "cosyvoice3", "kind": "preset",
                  "speaker": "Vivian"}]}, "application/json"),
            ("/api/tts/synth_group",
             {"text": "hi", "items": [
                 {"model": "moss-vg", "kind": "preset",
                  "speaker": "Vivian"}]}, "application/json"),
            ("/api/tts/design_job",
             {"text": "hi", "description": "d",
              "models": ["moss-vg"]}, "application/json"),
            ("/api/tts/clone_job",
             _mp_form("a", [("text", "hi"), ("language", "Chinese"),
                            ("ref_text", "x"),
                            ("models", json.dumps(["voxcpm2"]))]),
             "multipart/form-data; boundary=a"),
        ]
        for path, payload, ctype in cases:
            before = len(self.opener.requests)
            if ctype == "application/json":
                r = self.client.post(path, json=payload, headers=h)
            else:
                r = self.client.post(path, content=payload,
                                     headers={**h, "Content-Type": ctype})
            self.assertEqual(r.status_code, 200, (path, r.text))
            req = self.opener.requests[before]
            rh = {k.lower(): v for k, v in req.header_items()}
            self.assertIn(rh.get("x-aster-model"),
                          {"cosyvoice3", "moss-vg", "voxcpm2"}, (path, rh))
            if path == "/api/tts/synth_job":
                self.assertEqual(rh["x-aster-model"], "cosyvoice3")
        # 混合模型：全部 distinct 模型按字典序，主模型取 cosyvoice3（< qwen3-tts）
        before = len(self.opener.requests)
        r = self.client.post("/api/tts/synth_job", json={
            "text": "hi", "items": [
                {"model": "qwen3-tts", "kind": "preset",
                 "speaker": "Vivian"},
                {"model": "cosyvoice3", "kind": "preset",
                 "speaker": "Vivian"}]}, headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        rh = {k.lower(): v for k, v in self.opener.requests[before].header_items()}
        self.assertEqual(rh.get("x-aster-model"), "cosyvoice3")

    def test_n2_legacy_tts_batch_delete_and_download_dual_active(self):
        self._multi_server("srv-a")
        self._multi_server("srv-b")
        h = self._session_headers()
        seen = []

        def fake(req, timeout=None):
            seen.append((req.full_url, req.data))
            host = req.full_url
            if "batch-download" in host:
                if "192.168.0.70" in host:
                    return _Resp(b'{"detail":"no"}', status=404)
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as z:
                    z.writestr("audio/old.wav", b"RIFFOLD")
                return _Resp(buf.getvalue(), headers={
                    "Content-Type": "application/zip"})
            if "batch-delete" in host:
                deleted = 1 if "192.168.0.71" in host else 0
                return _Resp(json.dumps({"ok": True, "deleted": deleted}).encode())
            return _Resp(b'{"ok":true}')
        self.opener.response = fake
        r = self.client.post("/api/tts/history/batch-delete",
                             json={"ids": ["old-audio-id"]}, headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json().get("deleted"), 1)
        self.assertEqual(len([s for s in seen if "batch-delete" in s[0]]), 2)
        r = self.client.post("/api/tts/history/batch-download",
                             json={"ids": ["old-audio-id"]}, headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        z = zipfile.ZipFile(io.BytesIO(r.content))
        self.assertIn("audio/old.wav", z.namelist())
        self.assertEqual(z.read("audio/old.wav"), b"RIFFOLD")

    def test_n2_shared_db_history_dedupe_pagination_and_groups(self):
        self._multi_server("srv-a")
        self._multi_server("srv-b")
        h = self._session_headers()
        rows = [{"id": f"row-{i:03d}", "created": 1000 - i,
                 "text": "t", "file": f"f{i}.wav", "model": "qwen3-tts",
                 "grp": "g1", "variant": "custom"} for i in range(60)]

        def fake(req, timeout=None):
            if "/api/tts/history" in req.full_url:
                q = urllib.parse.parse_qs(
                    urllib.parse.urlparse(req.full_url).query)
                off = int((q.get("offset") or ["0"])[0])
                limit = int((q.get("limit") or ["50"])[0])
                page = rows[off:off + limit]
                return _Resp(json.dumps({
                    "rows": page, "total": len(rows),
                    "limit": limit, "offset": off}).encode())
            if "/api/tts/groups" in req.full_url:
                return _Resp(json.dumps({"groups": [{
                    "grp": "g1", "count": 3, "created": 100,
                    "models": "qwen3-tts", "voices": "V"}]}).encode())
            return _Resp(b'{"ok":true}')
        self.opener.response = fake
        r = self.client.get("/api/tts/history?limit=50&offset=0", headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["total"], 60)
        self.assertEqual(len(d["rows"]), 50)
        self.assertEqual(len({x["id"] for x in d["rows"]}), 50)
        r = self.client.get("/api/tts/history?limit=50&offset=55", headers=h)
        d = r.json()
        self.assertEqual(d["total"], 60)
        self.assertEqual(len(d["rows"]), 5)
        r = self.client.get("/api/tts/groups", headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        g = r.json()["groups"]
        self.assertEqual(len(g), 1)
        self.assertEqual(g[0]["count"], 3)

    def test_n3_forwarded_session_caller_and_job_api(self):
        old_role = imagehub.APP_ROLE
        try:
            imagehub.APP_ROLE = "node"
            req = _make_request("/api/tts/synth_job", method="POST")
            req.scope["forwarded_user"] = {
                "id": "1", "username": "alice", "is_admin": False}
            self.assertEqual(imagehub._tts_caller(req), "u:alice")
            imagehub._tts_synth_jobs["job-sess"] = {
                "id": "job-sess", "status": "done", "owner": "u:alice",
                "grp": "g", "items": []}
            with mock.patch.object(imagehub, "_tts_authed",
                                   lambda *a, **k: True):
                got = imagehub.api_tts_synth_job_get("job-sess", req)
            self.assertEqual(got["owner"], "u:alice")
            req2 = _make_request("/api/tts/synth_job/job-sess")
            req2.scope["forwarded_user"] = {
                "id": "2", "username": "bob", "is_admin": False}
            with mock.patch.object(imagehub, "_tts_authed",
                                   lambda *a, **k: True):
                with self.assertRaises(imagehub.HTTPException) as ei:
                    imagehub.api_tts_synth_job_get("job-sess", req2)
            self.assertEqual(ei.exception.status_code, 404)
            imagehub._tts_synth_jobs.pop("job-sess", None)
        finally:
            imagehub.APP_ROLE = old_role

    def test_n4_asr_models_state_survives_available_false(self):
        self._multi_server("srv-a")
        self._heartbeat("srv-a", "ASR", "qwen3-asr-1.7b", gpus=(3,),
                        available=False)
        h = self._session_headers()
        before = len(self.opener.requests)
        r = self.client.get("/api/asr/models", headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(self.opener.requests), before + 1)
        # TTS state 心跳缺失时也应尝试节点并标注 unavailable 而非直接 no_candidate
        imagehub._cluster_status.pop(("srv-a", "TTS"), None)
        before = len(self.opener.requests)
        r = self.client.get("/api/tts/status", headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(self.opener.requests), before + 1)

    def test_ir2_1_deterministic_not_admitted_not_retried(self):
        self._multi_server("srv-a")
        self._multi_server("srv-b")
        h = self._session_headers()
        calls = []

        def fake(req, timeout=None):
            calls.append(req)
            t = _trusted_from_request(req)
            return _Resp(json.dumps({
                "error": "not_admitted", "executed": False,
                "placement_id": t["x-aster-placement-id"]}).encode(),
                status=400,
                headers={"Content-Type": "application/json",
                         "X-Aster-Not-Admitted-Retryable": "0"})
        self.opener.response = fake
        r = self.client.post(
            "/v1/images/generations", json={"prompt": "x", "model": "qwen"},
            headers={**h, "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(r.json().get("error"), "not_admitted")
        self.assertEqual(len(calls), 1)
        mgr = imagehub._get_placement_manager()
        self.assertEqual(len(mgr._placements), 1)

    def test_ir2_2_probe_uses_apikey_cache_and_nonblocking(self):
        self._multi_server("srv-a")
        self._multi_server("srv-b")
        self._seed_key("probe-key", "probe-key-2026")
        h = {"Authorization": "Bearer probe-key-2026"}
        probe_calls = []

        def fake(req, timeout=None):
            url = req.full_url
            if "/api/internal/tts/voice-probe" in url:
                return _Resp(b'{"detail":"not found"}', status=404)
            if "/api/tts/clone_voices" in url:
                probe_calls.append(url)
                if "apikey=probe-key-2026" not in url and \
                        "Bearer probe-key-2026" not in str(
                            dict(req.header_items())):
                    return _Resp(b'{"detail":"unauth"}', status=401)
                if "192.168.0.71" in url:
                    _keyowner = "key:" + imagehub._hash_key("probe-key-2026")
                    return _Resp(json.dumps({"voices": [{
                        "id": "v_oldprobe1", "owner": _keyowner}]}).encode())
                return _Resp(b'{"voices":[]}')
            return _Resp(b'{"ok":true}')
        self.opener.response = fake
        body = {"model": "qwen3-tts", "text": "hi",
                "voice_id": "v_oldprobe1"}
        r = self.client.post("/api/tts/gw/api/speak?apikey=probe-key-2026",
                             json=body, headers={"Authorization":
                                                 "Bearer probe-key-2026"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(any("apikey=probe-key-2026" in u
                            for u in probe_calls))
        self.assertTrue(self.opener.requests[-1].full_url.startswith(
            "http://192.168.0.71:5578/agent/proxy/5569/"))
        first_probe_count = len(probe_calls)
        r = self.client.post("/api/tts/gw/api/speak?apikey=probe-key-2026",
                             json=body, headers={"Authorization":
                                                 "Bearer probe-key-2026"})
        self.assertEqual(r.status_code, 200, r.text)
        # 缓存：同一 voice/节点不再重复探测
        self.assertEqual(len(probe_calls), first_probe_count)
        # 并发探测有界（两节点并行且不阻塞事件循环）
        import asyncio as _aio
        imagehub._FORWARD_VOICE_PROBE_CACHE.clear()

        def slow(req, timeout=None):
            time.sleep(0.2)
            return 200, [], b'{"exists":false}'
        req = _make_request("/api/tts/gw/api/speak", method="POST")
        nodes = imagehub._forward_live_domain_servers("TTS",
                                                      require_capability=True)
        with mock.patch.object(imagehub, "_forward_direct_http_sync",
                               side_effect=slow):
            t0 = time.monotonic()
            out = _aio.run(imagehub._forward_probe_nodes_has_voice(
                req, nodes, "v_slowprobe"))
            elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.35)
        self.assertEqual(set(out), {"srv-a", "srv-b"})

    def test_ir2_3_single_nonexistent_voice_no_backfill(self):
        self._multi_server("srv-a")
        h = self._session_headers()
        # 节点确认不存在：允许合成但绝不创建全局对象
        self.opener.response = lambda req, timeout=None: _Resp(
            b'{"exists":false}')
        r = self.client.post("/api/tts/speak", json={
            "text": "hi", "speaker": "Vivian",
            "voice_id": "v_doesnotexist1"}, headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        conn = imagehub.db(readonly=True)
        try:
            row = conn.execute(
                "SELECT COUNT(*) FROM cluster_objects WHERE domain='TTS' "
                "AND kind='voice' AND local_id='v_doesnotexist1'").fetchone()
        finally:
            conn.close()
        self.assertEqual(row[0], 0)
        # 节点确认存在且格式合法才回填 owner=user:1
        imagehub._FORWARD_VOICE_PROBE_CACHE.clear()
        self.opener.response = lambda req, timeout=None: _Resp(
            b'{"exists":true,"owner":"user:1","public":false,"known":true}')
        r = self.client.post("/api/tts/speak", json={
            "text": "hi", "speaker": "Vivian",
            "voice_id": "v_confirmed1"}, headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        conn = imagehub.db(readonly=True)
        try:
            row = conn.execute(
                "SELECT server_id,owner FROM cluster_objects WHERE domain='TTS' "
                "AND kind='voice' AND local_id='v_confirmed1'").fetchone()
        finally:
            conn.close()
        self.assertEqual(tuple(row), ("srv-a", "user:1"))


class FixRound4CenterTests(_CenterBase):
    _multi_server = RouteClassificationTests._multi_server

    def test_c1_mixed_model_center_headers_and_group_lease_helper(self):
        # 中心对混合模型请求按实际模型选主 placement（含 qwen 优先 qwen）
        self._tts_multi_model_server = FixRound3CenterTests._tts_multi_model_server.__get__(self)
        h = self._session_headers()
        self._tts_multi_model_server(models=("qwen3-tts", "cosyvoice3",
                                             "moss-vg"))
        r = self.client.post("/api/tts/synth_job", json={
            "text": "hi", "items": [
                {"model": "qwen3-tts", "kind": "preset",
                 "speaker": "Vivian"},
                {"model": "cosyvoice3", "kind": "preset",
                 "speaker": "Vivian"},
                {"model": "moss-vg", "kind": "preset",
                 "speaker": "Vivian"}]}, headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        rh = {k.lower(): v for k, v in self.opener.requests[-1].header_items()}
        # 多模型 distinct 按字典序选择主模型：cosyvoice3 < moss-vg < qwen3-tts
        self.assertEqual(rh.get("x-aster-model"), "cosyvoice3")

    def test_i1_object_register_allowed_after_placement_finished_grace(self):
        self._tts_multi_model_server = FixRound3CenterTests._tts_multi_model_server.__get__(self)
        self._tts_multi_model_server(sid="srv-a", address="192.168.0.70",
                                     token="tok-a",
                                     models=("qwen3-tts",))
        h = self._session_headers()
        pids = []

        def fake(req, timeout=None):
            t = _trusted_from_request(req)
            pid = t["x-aster-placement-id"]
            pids.append(pid)
            payload = {
                "placement_id": pid,
                "request_id": t["x-aster-request-id"],
                "attempt_id": t["x-aster-attempt-id"],
                "domain": "TTS", "model": t["x-aster-model"],
                "group_id": t["x-aster-group-id"],
                "gpus": json.loads(t["x-aster-gpus"]),
                "workers": int(t["x-aster-workers"]),
                "mem_budget_mb": int(t["x-aster-mem-budget-mb"]),
            }
            imagehub._cluster_adopt_sync("srv-a", payload)
            return _Resp(b'{"ok":true}')
        self.opener.response = fake
        r = self.client.post(
            "/api/tts/speak", json={"text": "hi", "speaker": "Vivian"},
            headers={**h, "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 200, r.text)
        mgr = imagehub._get_placement_manager()
        p = mgr._placements[pids[0]]
        self.assertEqual(p["state"], "CENTER_PLACEMENT_FINISHED")
        # 响应结束/placement 终态后宽限期内仍可注册异步结果对象
        res = imagehub._cluster_objects_register_sync(
            "srv-a", {"placement_id": pids[0], "objects": [{
                "kind": "audio", "local_id": "async.wav",
                "local_path": "/api/tts/audio/async.wav",
                "status": "done"}]})
        self.assertEqual(res[0]["local_id"], "async.wav")
        # TTS 异步任务（响应结束即 FINISHED 但组租约仍 active）：与 6h 任务保留
        # 期一致的 FINISHED 宽限内，超过 600s 仍可注册异步 audio/history 对象
        p["finished_at"] = time.time() - 3700
        p["closed_at"] = p["finished_at"]
        res_async = imagehub._cluster_objects_register_sync(
            "srv-a", {"placement_id": pids[0], "objects": [{
                "kind": "audio", "local_id": "async-600s.wav",
                "local_path": "/api/tts/audio/async-600s.wav",
                "status": "done"}]})
        self.assertEqual(res_async[0]["local_id"], "async-600s.wav")
        # 超过 TTS FINISHED 宽限（6h）拒绝注册（finish guard 已清理终态 grant）
        p["finished_at"] = time.time() - 100000
        p["closed_at"] = p["finished_at"]
        with self.assertRaises(imagehub.HTTPException) as ei_late:
            imagehub._cluster_objects_register_sync(
                "srv-a", {"placement_id": pids[0], "objects": [{
                    "kind": "audio", "local_id": "late.wav",
                    "local_path": "/api/tts/audio/late.wav",
                    "status": "done"}]})
        self.assertEqual(ei_late.exception.status_code, 410)
        # 已 adopt 的 placement：被 sweep 置 EXPIRED 但仍在有界宽限窗口内
        # 且 lease active/shape 匹配/grant 有效 -> grant 回落成功
        p["state"] = "CENTER_PLACEMENT_EXPIRED"
        p["adopted"] = True
        p["closed_at"] = time.time()
        p["expires_at"] = time.time()
        with mgr._lock:
            mgr._placements[pids[0]] = p
        imagehub._cluster_object_grant_put(pids[0], p)
        res3 = imagehub._cluster_objects_register_sync(
            "srv-a", {"placement_id": pids[0], "objects": [{
                "kind": "audio", "local_id": "expired-adopted.wav",
                "local_path": "/api/tts/audio/expired-adopted.wav",
                "status": "done"}]})
        self.assertEqual(res3[0]["local_id"], "expired-adopted.wav")
        # lease 释放/撤销后 grant 回落 410（即使 placement 仍 EXPIRED+adopt）
        with imagehub._cluster_cv:
            imagehub._cluster_release_locked(
                p["lease_id"], int(p["epoch"]))
        with self.assertRaises(imagehub.HTTPException) as ei_rel:
            imagehub._cluster_objects_register_sync(
                "srv-a", {"placement_id": pids[0], "objects": [{
                    "kind": "audio", "local_id": "revoked.wav",
                    "local_path": "/api/tts/audio/revoked.wav",
                    "status": "done"}]})
        self.assertEqual(ei_rel.exception.status_code, 410)
        # 非法节点（server_id 不匹配）拒绝
        with self.assertRaises(imagehub.HTTPException) as ei:
            imagehub._cluster_objects_register_sync(
                "srv-b", {"placement_id": pids[0], "objects": [{
                    "kind": "audio", "local_id": "evil.wav",
                    "local_path": "/api/tts/audio/evil.wav",
                    "status": "done"}]})
        self.assertIn(ei.exception.status_code, (404, 410))

    def test_i2_global_obj_voice_id_rewritten_to_local_json_multipart_query(self):
        self._multi_server("srv-a")
        oid = self._insert_object(
            server_id="srv-a", domain="TTS", kind="voice",
            local_id="v_local1234",
            local_path="/api/tts/clone_voices/v_local1234/audio",
            owner="user:1")
        h = self._session_headers()
        seen = []

        def fake(req, timeout=None):
            seen.append((req.full_url, req.data or b""))
            return _Resp(b'{"ok":true}')
        self.opener.response = fake
        # JSON 多 item 全重写
        r = self.client.post("/api/tts/synth_job", json={
            "text": "hi", "items": [
                {"model": "qwen3-tts", "kind": "clone", "voice_id": oid},
                {"model": "qwen3-tts", "kind": "clone", "voice_id": oid}]},
            headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        body = seen[-1][1]
        self.assertIn(b"v_local1234", body)
        self.assertNotIn(oid.encode(), body)
        # query 重写
        seen.clear()
        r = self.client.post(
            f"/api/tts/gw/api/speak?voice_id={oid}",
            json={"model": "qwen3-tts", "text": "hi"}, headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn("voice_id=v_local1234", seen[-1][0])
        self.assertNotIn(oid, seen[-1][0])
        # multipart 重写保留其它部分
        seen.clear()
        raw = _mp_form("a", [("voice_id", oid), ("text", "hi"),
                             ("models", '["qwen3-tts"]')])
        r = self.client.post(
            "/api/tts/clone_job", content=raw,
            headers={**h, "Content-Type": "multipart/form-data; boundary=a"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn(b"v_local1234", seen[-1][1])
        self.assertNotIn(oid.encode(), seen[-1][1])
        self.assertIn(b"text", seen[-1][1])

    def test_i3_ownerless_and_other_user_voice_denied_for_normal_user(self):
        self._multi_server("srv-a")
        h1 = self._session_headers()
        h2 = self._session_headers({"id": "2", "username": "bob",
                                    "is_admin": False})
        h_admin = self._session_headers({"id": "9", "username": "root",
                                         "is_admin": True})
        # 节点内部探测返回结构化 owner/public 信息
        current = {"voice": "v_oldowner1", "owner": "", "public": False}
        def fake(req, timeout=None):
            if "/api/internal/tts/voice-probe" in req.full_url:
                return _Resp(json.dumps({
                    "exists": True, "voice_id": current["voice"],
                    "owner": current["owner"], "public": current["public"],
                    "known": True}).encode())
            if "/api/tts/clone_voices" in req.full_url:
                return _Resp(b'{"voices":[]}')
            return _Resp(b'{"ok":true}')
        self.opener.response = fake
        before = len(self.opener.requests)
        r = self.client.post("/api/tts/gw/api/speak", json={
            "model": "qwen3-tts", "text": "hi",
            "voice_id": "v_oldowner1"}, headers=h1)
        self.assertIn(r.status_code, (403, 404), r.text)
        self.assertFalse(any("/api/tts/gw/api/speak" in u.full_url
                             for u in self.opener.requests[before:]))
        # 管理员可用旧无主音色并回填 owner=管理员身份
        imagehub._FORWARD_VOICE_PROBE_CACHE.clear()
        r = self.client.post("/api/tts/gw/api/speak", json={
            "model": "qwen3-tts", "text": "hi",
            "voice_id": "v_oldowner1"}, headers=h_admin)
        self.assertEqual(r.status_code, 200, r.text)
        conn = imagehub.db(readonly=True)
        try:
            row = conn.execute(
                "SELECT owner FROM cluster_objects WHERE domain='TTS' "
                "AND kind='voice' AND local_id='v_oldowner1'").fetchone()
        finally:
            conn.close()
        self.assertEqual(row[0], "user:9")
        # 他人音色（owner=user:1）普通用户 2 不可用，user:1 可用
        imagehub._FORWARD_VOICE_PROBE_CACHE.clear()
        current.update(voice="v_otheruser1", owner="user:1")
        self.opener.response = lambda req, timeout=None: (
            _Resp(json.dumps({
                "exists": True, "voice_id": "v_otheruser1",
                "owner": "user:1", "public": False,
                "known": True}).encode())
            if "/api/internal/tts/voice-probe" in req.full_url
            else _Resp(b'{"ok":true}'))
        before = len(self.opener.requests)
        r = self.client.post("/api/tts/gw/api/speak", json={
            "model": "qwen3-tts", "text": "hi",
            "voice_id": "v_otheruser1"}, headers=h2)
        self.assertIn(r.status_code, (403, 404), r.text)
        self.assertFalse(any("/api/tts/gw/api/speak" in u.full_url
                             for u in self.opener.requests[before:]))
        r = self.client.post("/api/tts/gw/api/speak", json={
            "model": "qwen3-tts", "text": "hi",
            "voice_id": "v_otheruser1"}, headers=h1)
        self.assertEqual(r.status_code, 200, r.text)

    def test_i4_pre_admit_original_detail_status_and_header_stripped(self):
        self._multi_server("srv-a")
        self._multi_server("srv-b")
        h = self._session_headers()
        calls = []

        def fake(req, timeout=None):
            calls.append(req)
            return _Resp(
                json.dumps({"detail": "size 格式应为 1024x1024"}).encode(),
                status=400,
                headers={"Content-Type": "application/json",
                         "X-Aster-Pre-Admit-Rejected": "1",
                         "X-Aster-Leak": "secret"})
        self.opener.response = fake
        r = self.client.post(
            "/v1/images/generations",
            json={"prompt": "x", "model": "qwen"},
            headers={**h, "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(r.json().get("detail"), "size 格式应为 1024x1024")
        self.assertEqual(len(calls), 1, "确定性错误不换组重试")
        hdrs = {k.lower(): v for k, v in r.headers.items()}
        self.assertFalse(any(k.startswith("x-aster-") for k in hdrs), hdrs)
        # 403 权限错误原状态透传
        calls.clear()
        def fake403(req, timeout=None):
            calls.append(req)
            return _Resp(
                json.dumps({"detail": "该网关操作需要管理员 Key"}).encode(),
                status=403, headers={"Content-Type": "application/json",
                                     "X-Aster-Pre-Admit-Rejected": "1"})
        self.opener.response = fake403
        r = self.client.post("/api/tts/gw/api/unload", json={}, headers=h)
        self.assertEqual(r.status_code, 403, r.text)
        self.assertEqual(r.json().get("detail"), "该网关操作需要管理员 Key")
        self.assertEqual(len(calls), 1)
        # C2：pre-admit 403 安全撤销并释放新建组租约（不转 unknown）
        self.assertTrue(all(l.get("state") == "released"
                            for l in imagehub._cluster_leases.values()),
                        imagehub._cluster_leases)
        self.assertEqual(imagehub._get_placement_manager().group_occupancy(), {})


class Fi5BatchDownloadTests(_CenterBase):
    def _tts_server(self, sid, address, token):
        domains = {"TTS": {"enabled": True, "models": {
            "qwen3-tts": {"enabled": True, "gpus": [2], "workers": 1,
                          "cards": 1, "concurrency": 1,
                          "workers_map": {"2": 1}}}}}
        srv = self._server(sid, address, token, gpus=(0, 1, 2, 3, 4),
                           domains=domains)
        imagehub._settings["servers"].append(srv)
        self._agent(sid)
        self._heartbeat(sid, "TTS", "qwen3-tts", gpus=(2,), workers=1)

    def _two_nodes(self):
        self._tts_server("srv-a", "192.168.0.70", "tok-a")
        self._tts_server("srv-b", "192.168.0.71", "tok-b")
        return self._session_headers()

    @staticmethod
    def _zip_bytes(name="audio/old.wav", data=b"RIFFOLD"):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr(name, data)
        return buf.getvalue()

    def test_fi5_node_502_fails_explicitly_not_partial_200(self):
        h = self._two_nodes()
        good = self._zip_bytes()
        def fake(req, timeout=None):
            if "192.168.0.70" in req.full_url:
                return _Resp(b'{"detail":"gateway error"}', status=502)
            return _Resp(good, headers={"Content-Type": "application/zip"})
        self.opener.response = fake
        r = self.client.post("/api/tts/history/batch-download",
                             json={"ids": ["old-audio-id"]}, headers=h)
        self.assertEqual(r.status_code, 502, r.text)
        d = r.json()
        self.assertIn("unavailable", d)
        self.assertEqual(d["unavailable"][0]["server_id"], "srv-a")
        self.assertNotEqual(r.headers.get("content-type", "").split(";")[0],
                            "application/zip")

    def test_fi5_node_oversize_fails_explicitly(self):
        h = self._two_nodes()
        big = self._zip_bytes(name="audio/big.wav", data=b"x" * 4096)
        small = self._zip_bytes()
        def fake(req, timeout=None):
            if "192.168.0.70" in req.full_url:
                return _Resp(big, headers={"Content-Type": "application/zip"})
            return _Resp(small, headers={"Content-Type": "application/zip"})
        self.opener.response = fake
        with mock.patch.object(imagehub, "_TTS_BATCH_NODE_MAX_BYTES", 512):
            r = self.client.post("/api/tts/history/batch-download",
                                 json={"ids": ["old-audio-id"]}, headers=h)
        self.assertEqual(r.status_code, 502, r.text)
        d = r.json()
        self.assertEqual(d["unavailable"][0]["server_id"], "srv-a")
        self.assertIn("too_large", str(d))

    def test_fi5_streaming_merge_and_unavailable_manifest(self):
        h = self._two_nodes()
        payload = b"R" * (128 * 1024)
        good = self._zip_bytes(name="audio/old.wav", data=payload)
        def fake(req, timeout=None):
            if "192.168.0.70" in req.full_url:
                return _Resp(b'{"detail":"no"}', status=404)
            return _Resp(good, headers={"Content-Type": "application/zip"})
        self.opener.response = fake
        r = self.client.post("/api/tts/history/batch-download",
                             json={"ids": ["old-audio-id"]}, headers=h)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers.get("cache-control"), "private, no-store")
        self.assertEqual(r.headers.get("x-aster-unavailable-nodes"), "srv-a")
        z = zipfile.ZipFile(io.BytesIO(r.content))
        names = set(z.namelist())
        self.assertIn("audio/old.wav", names)
        self.assertIn("_unavailable.json", names)
        self.assertEqual(z.read("audio/old.wav"), payload)
        man = json.loads(z.read("_unavailable.json").decode("utf-8"))
        self.assertEqual(man["unavailable"][0]["server_id"], "srv-a")


class Fi5SecurityTests(_CenterBase):
    def _tts_server(self, sid, address, token):
        domains = {"TTS": {"enabled": True, "models": {
            "qwen3-tts": {"enabled": True, "gpus": [2], "workers": 1,
                          "cards": 1, "concurrency": 1,
                          "workers_map": {"2": 1}}}}}
        srv = self._server(sid, address, token, gpus=(0, 1, 2, 3, 4),
                           domains=domains)
        imagehub._settings["servers"].append(srv)
        self._agent(sid)
        self._heartbeat(sid, "TTS", "qwen3-tts", gpus=(2,), workers=1)

    def _two(self):
        self._tts_server("srv-a", "192.168.0.70", "tok-a")
        self._tts_server("srv-b", "192.168.0.71", "tok-b")
        return self._session_headers()

    @staticmethod
    def _zip(name, data):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr(name, data)
        return buf.getvalue()

    def test_fi5_security_uncompressed_entry_and_budget_limits(self):
        import glob
        h = self._two()
        big = self._zip("audio/one.wav", b"Z" * 5000)
        small = self._zip("audio/two.wav", b"S" * 100)

        def fake(req, timeout=None):
            if "192.168.0.70" in req.full_url:
                return _Resp(big, headers={"Content-Type": "application/zip"})
            return _Resp(small, headers={"Content-Type": "application/zip"})
        self.opener.response = fake
        before = set(glob.glob("/tmp/imagehub-tts-batch-*"))
        # 解压后字节上限：即使压缩字节很小也必须明确 502
        with mock.patch.object(imagehub,
                               "_TTS_BATCH_MAX_UNCOMPRESSED_BYTES", 1024):
            r = self.client.post("/api/tts/history/batch-download",
                                 json={"ids": ["id"]}, headers=h)
        self.assertEqual(r.status_code, 502, r.text)
        self.assertIn("uncompressed_limit_exceeded", str(r.json()))
        # 条目数上限
        with mock.patch.object(imagehub,
                               "_TTS_BATCH_MAX_UNCOMPRESSED_BYTES",
                               1024 * 1024), \
                mock.patch.object(imagehub, "_TTS_BATCH_MAX_ENTRIES", 1):
            r = self.client.post("/api/tts/history/batch-download",
                                 json={"ids": ["id"]}, headers=h)
        self.assertEqual(r.status_code, 502, r.text)
        self.assertIn("too_many_entries", str(r.json()))
        # 共享总预算：两节点各 100B（<节点上限）但总量超过预算 -> 502
        tiny = self._zip("audio/t.wav", b"T" * 100)
        self.opener.response = lambda req: _Resp(
            tiny, headers={"Content-Type": "application/zip"})
        with mock.patch.object(imagehub, "_TTS_BATCH_TOTAL_MAX_BYTES", 120), \
                mock.patch.object(imagehub, "_TTS_BATCH_NODE_MAX_BYTES", 10000):
            r = self.client.post("/api/tts/history/batch-download",
                                 json={"ids": ["id"]}, headers=h)
        self.assertEqual(r.status_code, 502, r.text)
        self.assertIn("total_budget_exceeded", str(r.json()))
        # 中央目录字节上限预检：超小中央目录上限明确 502，不进入 ZipFile 解析
        tiny_ok = self._zip("a.wav", b"ok")
        self.opener.response = lambda req: _Resp(
            tiny_ok, headers={"Content-Type": "application/zip"})
        with mock.patch.object(imagehub, "_TTS_BATCH_CD_MAX_BYTES", 16):
            r = self.client.post("/api/tts/history/batch-download",
                                 json={"ids": ["id"]}, headers=h)
        self.assertEqual(r.status_code, 502, r.text)
        self.assertIn("central_directory_too_large", str(r.json()))
        # 非法 ZIP 明确 502 不返回部分 200
        self.opener.response = lambda req: _Resp(
            b"not-a-zip", headers={"Content-Type": "application/zip"})
        r = self.client.post("/api/tts/history/batch-download",
                             json={"ids": ["id"]}, headers=h)
        self.assertEqual(r.status_code, 502, r.text)
        import time as _t
        _t.sleep(0.05)
        after = set(glob.glob("/tmp/imagehub-tts-batch-*"))
        self.assertEqual(after - before, set())
