"""Task10：OCR/PADDLEOCR 中心命名空间路由、前缀剥离与中心放置转发测试。"""
import base64
import copy
import json
import os
import tempfile
import time
import unittest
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

    def _session_headers(self, user=None):
        user = user or {"id": "1", "username": "alice",
                        "display_name": "Alice", "is_admin": False}
        return {"Cookie": f"{SESSION_COOKIE}={_session_cookie(user)}"}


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
        self.assertEqual(req.data, body)
        hdrs = {k.lower(): v for k, v in req.header_items()}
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
        hdrs = {k.lower(): v for k, v in req.header_items()}
        self.assertIn(hdrs.get("x-aster-model"), ("vl", "v6"))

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


if __name__ == "__main__":
    unittest.main()
