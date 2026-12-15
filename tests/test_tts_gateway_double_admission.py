"""P1：Qwen 代理回调不得二次入队/申请租约。"""
import contextlib
import unittest
from unittest import mock

import app as imagehub
import tts_multi.workers.qwen3_tts_proxy_worker as proxy
from starlette.requests import Request


def _request(node_token="node-token", dispatched=True):
    headers = []
    if node_token is not None:
        headers.append((b"x-node-token", node_token.encode()))
    if dispatched:
        headers.append((b"x-tts-gateway-dispatched", b"1"))
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "https", "path": "/api/tts/speak",
        "raw_path": b"/api/tts/speak", "query_string": b"",
        "headers": headers, "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 5569), "session": {},
    }
    return Request(scope, lambda: None)


class GatewayDoubleAdmissionTests(unittest.TestCase):
    def test_trusted_proxy_header_requires_node_token(self):
        with mock.patch.object(imagehub, "APP_ROLE", "node"), \
                mock.patch.object(imagehub, "NODE_TOKEN", "node-token"):
            self.assertTrue(imagehub._tts_gateway_dispatched(_request()))
            self.assertFalse(imagehub._tts_gateway_dispatched(
                _request(node_token="wrong")))
            self.assertFalse(imagehub._tts_gateway_dispatched(
                _request(dispatched=False)))
        with mock.patch.object(imagehub, "APP_ROLE", "standalone"), \
                mock.patch.object(imagehub, "NODE_TOKEN", "node-token"):
            self.assertFalse(imagehub._tts_gateway_dispatched(_request()))

    def test_proxy_headers_include_dispatch_marker(self):
        with mock.patch.object(proxy, "NODE_TOKEN", "node-token"):
            h = proxy._bff_headers()
        self.assertEqual(h.get("X-TTS-Gateway-Dispatched"), "1")
        self.assertEqual(h.get("X-Node-Token"), "node-token")

    def test_trusted_callback_skips_admit_and_lease_but_keeps_lifecycle(self):
        with mock.patch.object(imagehub, "_admit") as admit, \
                mock.patch.object(imagehub, "_tts_lease_acquire") as acquire, \
                mock.patch.object(imagehub, "_tts_begin_request",
                                  return_value=True) as begin, \
                mock.patch.object(imagehub, "_tts_end_request") as end:
            result = imagehub._tts_generation(
                lambda: "ok", gateway_dispatched=True)
        self.assertEqual(result, "ok")
        admit.assert_not_called()
        acquire.assert_not_called()
        begin.assert_called_once()
        end.assert_called_once()

    def test_normal_generation_still_admits_and_acquires(self):
        @contextlib.contextmanager
        def admit(target, weight=1):
            yield

        with mock.patch.object(imagehub, "_admit", admit), \
                mock.patch.object(imagehub, "_tts_lease_acquire",
                                  return_value="local") as acquire, \
                mock.patch.object(imagehub, "_tts_lease_put") as put, \
                mock.patch.object(imagehub, "_tts_begin_request",
                                  return_value=True) as begin, \
                mock.patch.object(imagehub, "_tts_end_request") as end:
            result = imagehub._tts_generation(lambda: "ok")
        self.assertEqual(result, "ok")
        acquire.assert_called_once()
        put.assert_called_once_with("local")
        begin.assert_called_once()
        end.assert_called_once()

    def test_speak_passes_trusted_marker_to_generation(self):
        req = imagehub.TTSSpeakReq(
            variant="custom", text="你好", language="Auto",
            speaker="Vivian", store=False)
        seen = {}
        with mock.patch.object(imagehub, "APP_ROLE", "node"), \
                mock.patch.object(imagehub, "NODE_TOKEN", "node-token"), \
                mock.patch.object(imagehub, "_tts_authed", return_value=True), \
                mock.patch.object(imagehub, "_tts_generation",
                                  return_value=(200, b"wav", {})) as gen:
            r = imagehub.api_tts_speak(req, _request())
        self.assertEqual(r.status_code, 200)
        self.assertTrue(gen.call_args.kwargs.get("gateway_dispatched"))
