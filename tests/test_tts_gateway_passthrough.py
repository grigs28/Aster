"""网关透传 /api/tts/gw/* 测试（VoiceHub 接入 71）。"""
import json
import asyncio
import os
import tempfile
import time
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="imagehub-tts-gw-")
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ["IMAGEHUB_ADMIN_TOKEN"] = "test-admin-token"

import app as imagehub  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from starlette.requests import Request  # noqa: E402

KEY = "ih-test-voicehub-key"
ADMIN_KEY = "ih-test-gateway-admin"


class _Headers:
    def __init__(self, items):
        self._items = list(items or [])

    def items(self):
        return self._items


class _Resp:
    status = 200

    def __init__(self, body=b"RIFFwav", headers=None):
        self._body = body
        self.headers = _Headers(headers)

    def read(self, n=None):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class TTSGatewayPassthroughTests(unittest.TestCase):
    def setUp(self):
        self.dir = os.environ["IMAGEHUB_DB"]
        conn = imagehub.db()
        conn.execute("DELETE FROM api_keys WHERE key_hash IN (?,?)",
                     (imagehub._hash_key(KEY),
                      imagehub._hash_key(ADMIN_KEY)))
        conn.execute(
            "INSERT INTO api_keys(name,key_hash,role,enabled,created) "
            "VALUES(?,?,?,?,?)",
            ("voicehub", imagehub._hash_key(KEY), "user", 1, time.time()))
        conn.execute(
            "INSERT INTO api_keys(name,key_hash,role,enabled,created) "
            "VALUES(?,?,?,?,?)",
            ("gw-admin", imagehub._hash_key(ADMIN_KEY), "admin", 1,
             time.time()))
        conn.commit()
        conn.close()
        self.c = TestClient(imagehub.app)
        os.environ["TTS_GATEWAY_KEY"] = "gw-service-key"

    def test_path_allowlist(self):
        self.assertTrue(imagehub._gw_path_allowed("api/models"))
        self.assertTrue(imagehub._gw_path_allowed("api/speak"))
        self.assertTrue(imagehub._gw_path_allowed("api/voices/clone"))
        self.assertTrue(imagehub._gw_path_allowed("api/lora"))
        self.assertFalse(imagehub._gw_path_allowed("../admin"))
        self.assertFalse(imagehub._gw_path_allowed("api/../admin"))
        self.assertFalse(imagehub._gw_path_allowed("api/admin/users"))
        self.assertFalse(imagehub._gw_path_allowed(""))

    def test_requires_api_key(self):
        r = self.c.get("/api/tts/gw/api/models")
        self.assertEqual(r.status_code, 401)
        r = self.c.get("/api/tts/gw/api/models",
                       headers={"X-Api-Key": "ih-wrong"})
        self.assertEqual(r.status_code, 401)

    def test_forward_preserves_binary_and_headers(self):
        seen = {}

        def fake_open(req, timeout=None):
            seen["url"] = req.full_url
            seen["method"] = req.get_method()
            seen["headers"] = dict(req.header_items())
            seen["body"] = req.data
            return _Resp(b"RIFF\x00wav-bytes",
                         [("Content-Type", "audio/wav"),
                          ("X-Audio-Seconds", "1.25"),
                          ("X-RTF", "0.3")])

        with mock.patch.object(imagehub._AGENT_OPENER, "open",
                               side_effect=fake_open), \
                mock.patch.object(imagehub, "_tts_lease_acquire",
                                  return_value="1:1") as lacq, \
                mock.patch.object(imagehub, "_tts_lease_put") as lput:
            r = self.c.post("/api/tts/gw/api/speak?lane=0",
                            headers={"X-Api-Key": KEY,
                                     "Content-Type": "application/json"},
                            content=b'{"model":"cosyvoice3","text":"hi"}')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.content, b"RIFF\x00wav-bytes")
        self.assertEqual(r.headers.get("x-audio-seconds"), "1.25")
        self.assertEqual(r.headers.get("x-rtf"), "0.3")
        self.assertTrue(seen["url"].endswith("/api/speak?lane=0"))
        self.assertEqual(seen["method"], "POST")
        self.assertEqual(seen["body"], b'{"model":"cosyvoice3","text":"hi"}')
        self.assertEqual(seen["headers"].get("X-api-key", ""),
                         "gw-service-key")
        lacq.assert_called_once()
        lput.assert_called_once_with("1:1")

    def test_get_metadata_skips_lease(self):
        with mock.patch.object(imagehub._AGENT_OPENER, "open",
                               return_value=_Resp(b'{"models":{}}',
                                                  [("Content-Type",
                                                    "application/json")])), \
                mock.patch.object(imagehub, "_tts_lease_acquire") as lacq:
            r = self.c.get("/api/tts/gw/api/models",
                           headers={"X-Api-Key": KEY})
        self.assertEqual(r.status_code, 200)
        lacq.assert_not_called()

    def test_gateway_error_passthrough(self):
        err = imagehub.urllib.error.HTTPError(
            "http://gw/api/speak", 503, "busy", {"Content-Type": "text/plain"},
            None)

        def fake_open(req, timeout=None):
            raise err

        with mock.patch.object(imagehub._AGENT_OPENER, "open",
                               side_effect=fake_open), \
                mock.patch.object(imagehub, "_tts_lease_acquire",
                                  return_value="1:1"), \
                mock.patch.object(imagehub, "_tts_lease_put"):
            r = self.c.post("/api/tts/gw/api/speak",
                            headers={"X-Api-Key": KEY},
                            content=b'{"model":"cosyvoice3","text":"hi"}')
        self.assertEqual(r.status_code, 503)

    def test_forward_auth_accepts_x_api_key(self):
        class Req:
            headers = {"x-api-key": KEY}
            session = {}

        self.assertTrue(imagehub._forward_auth_ok(Req(), b""))

    def test_user_key_cannot_admin_load(self):
        with mock.patch.object(imagehub._AGENT_OPENER, "open") as op:
            r = self.c.post("/api/tts/gw/api/load",
                            headers={"X-Api-Key": KEY},
                            content=b'{"model":"qwen3-tts"}')
        self.assertEqual(r.status_code, 403)
        op.assert_not_called()

    def test_admin_key_can_load(self):
        with mock.patch.object(imagehub._AGENT_OPENER, "open",
                               return_value=_Resp(b'{"ok":true}',
                                                  [("Content-Type",
                                                    "application/json")])), \
                mock.patch.object(imagehub, "_tts_lease_acquire",
                                  return_value="1:1"), \
                mock.patch.object(imagehub, "_tts_lease_put"):
            r = self.c.post("/api/tts/gw/api/load",
                            headers={"X-Api-Key": ADMIN_KEY},
                            content=b'{"model":"qwen3-tts"}')
        self.assertEqual(r.status_code, 200)

    def test_speak_body_validation(self):
        for body in (b"{}", b'{"model":"nope","text":"hi"}',
                     b'{"model":"qwen3-tts","text":""}'):
            r = self.c.post("/api/tts/gw/api/speak",
                            headers={"X-Api-Key": KEY}, content=body)
            self.assertEqual(r.status_code, 400, body)
        long_body = json.dumps(
            {"model": "qwen3-tts", "text": "x" * 20001}).encode()
        r = self.c.post("/api/tts/gw/api/speak",
                        headers={"X-Api-Key": KEY}, content=long_body)
        self.assertEqual(r.status_code, 400)
        # 按模型上限在拿租约/加载前拒绝
        for model, n in (("qwen3-tts", 2001), ("voxcpm2", 5001)):
            body = json.dumps({"model": model, "text": "x" * n}).encode()
            with mock.patch.object(imagehub, "_tts_lease_acquire") as lacq:
                r = self.c.post("/api/tts/gw/api/speak",
                                headers={"X-Api-Key": KEY}, content=body)
            self.assertEqual(r.status_code, 400, (model, n))
            lacq.assert_not_called()

    def test_design_requires_description(self):
        with mock.patch.object(imagehub._AGENT_OPENER, "open") as op:
            r = self.c.post("/api/tts/gw/api/voices/design",
                            headers={"X-Api-Key": KEY},
                            content=b'{"model":"cosyvoice3","text":"hi"}')
        self.assertEqual(r.status_code, 400)
        op.assert_not_called()

    def test_speak_tts_text_and_pronunciations_limits(self):
        cases = [
            {"model": "qwen3-tts", "text": "hi", "tts_text": "x"},
            {"model": "qwen3-tts", "text": "hi",
             "tts_text": {"qwen3-tts": "x" * 2001}},
            {"model": "indextts2", "text": "hi",
             "pronunciations": [{"text": "行", "pinyin": "HANG2"}] * 513},
            {"model": "indextts2", "text": "hi",
             "pronunciations": [{"text": "x" * 33, "pinyin": "HANG2"}]},
        ]
        for payload in cases:
            with mock.patch.object(imagehub, "_tts_lease_acquire") as lacq:
                r = self.c.post("/api/tts/gw/api/speak",
                                headers={"X-Api-Key": KEY},
                                content=json.dumps(payload).encode())
            self.assertEqual(r.status_code, 400, payload)
            lacq.assert_not_called()

    def test_design_length_limits(self):
        cases = [
            {"model": "qwen3-tts", "description": "x" * 2001},
            {"model": "qwen3-tts", "description": 123},
            {"model": "qwen3-tts", "description": "温柔",
             "text": "x" * 2001},
        ]
        for payload in cases:
            with mock.patch.object(imagehub, "_tts_lease_acquire") as lacq:
                r = self.c.post("/api/tts/gw/api/voices/design",
                                headers={"X-Api-Key": KEY},
                                content=json.dumps(payload).encode())
            self.assertEqual(r.status_code, 400, payload)
            lacq.assert_not_called()

    def test_lora_headers_stripped(self):
        seen = {}

        def fake_open(req, timeout=None):
            seen["headers"] = dict(req.header_items())
            return _Resp(b"{}", [("Content-Type", "application/json")])

        with mock.patch.object(imagehub._AGENT_OPENER, "open",
                               side_effect=fake_open), \
                mock.patch.object(imagehub, "_tts_lease_acquire",
                                  return_value="1:1"), \
                mock.patch.object(imagehub, "_tts_lease_put"):
            self.c.post("/api/tts/gw/api/speak",
                        headers={"X-Api-Key": KEY,
                                 "X-Lora-Key": "lora-secret",
                                 "X-Principal": "service:voicehub"},
                        content=b'{"model":"qwen3-tts","text":"hi"}')
        low = {k.lower(): v for k, v in seen["headers"].items()}
        self.assertNotIn("x-lora-key", low)
        self.assertNotIn("x-principal", low)

    def test_lease_wait_does_not_block_event_loop(self):
        body = b'{"model":"qwen3-tts","text":"hi"}'
        received = False

        async def receive():
            nonlocal received
            if received:
                return {"type": "http.disconnect"}
            received = True
            return {"type": "http.request", "body": body}

        request = Request({
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": "POST",
            "path": "/api/tts/gw/api/speak", "raw_path": b"/api/tts/gw/api/speak",
            "query_string": b"", "root_path": "", "scheme": "https",
            "headers": [(b"x-api-key", KEY.encode()),
                        (b"content-type", b"application/json")],
            "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 5569),
            "session": {},
        }, receive)

        def acquire(*args, **kwargs):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return "1:1"  # 线程池：没有运行中的事件循环
            raise AssertionError("租约等待直接在事件循环执行")

        with mock.patch.object(imagehub, "_tts_lease_acquire",
                               side_effect=acquire), \
                mock.patch.object(imagehub, "_tts_lease_put"), \
                mock.patch.object(imagehub._AGENT_OPENER, "open",
                                  return_value=_Resp(
                                      b"{}", [("Content-Type",
                                               "application/json")])):
            response = asyncio.run(imagehub.api_tts_gw("api/speak", request))
        self.assertEqual(response.status_code, 200)