"""Task 5b R5：中心/节点转发的路径判定必须与转发同源。

问题（0.39.83 回归）：Starlette 的 ``request.url`` 用 ``Host`` 头 +
``scope["path"]`` 重拼后再切分；中心按 ``request.url.path`` 做前缀/只读/域
判定，却按 ``scope["raw_path"]`` 转发。``Host: x/api/status`` 会让匿名
``GET /api/history`` 被判成只读并转发，节点返回数据；``Host: h?x`` 会让
``request.url.path`` 为空而落到中心本地路由。

约定：判定一律用 ``scope["path"]``；Host 含路径分隔符或 ``?`` ``#``、
路径解码后含 ``?`` ``#``、或重拼的 ``request.url.path`` 与 ``scope["path"]``
不一致，一律 400 失败关闭（不转发、不走本地路由）。
"""
import asyncio
import json
import os
import tempfile
import unittest
from urllib.parse import unquote
from unittest import mock

TMP = tempfile.mkdtemp(prefix="imagehub-fwd-path-")
# 与 test_forward_spool.py 同样的做法：只在首次导入 app 前重定向运行目录/库，
# 不改 imagehub.DB_PATH（组合运行时由先导入的模块决定临时库，均为临时目录）
os.environ["IMAGEHUB_DB"] = os.path.join(TMP, "imagehub.db")
os.environ["IMAGEHUB_THUMBS"] = os.path.join(TMP, "thumbs")
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import app as imagehub  # noqa: E402
from fastapi import Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

SESSION = {"user": {"id": "1", "username": "alice", "is_admin": False}}
NODE_TOKEN = "node-token-path-test"
IDENTITY_KEY = "identity-test-key-0123456789abcdef-2026"
BS = chr(92)


def _make_req(target, method="GET", host="192.168.0.50:8443", session=None,
              chunks=(), headers=()):
    """按真实服务器的口径构造 Request：``target`` 是请求行的原始目标（可带
    ?query），``scope["path"]`` 为其解码形式、``scope["raw_path"]`` 为原始字节。"""
    base, sep, query = target.partition("?")
    state = {"calls": 0}
    chunk_list = list(chunks)

    async def receive():
        idx = state["calls"]
        state["calls"] += 1
        if idx < len(chunk_list):
            return {"type": "http.request", "body": chunk_list[idx],
                    "more_body": idx < len(chunk_list) - 1}
        return {"type": "http.request", "body": b"", "more_body": False}

    raw_headers = [(b"host", str(host).encode("latin-1"))]
    for k, v in headers:
        raw_headers.append((k.lower().encode("latin-1"),
                            str(v).encode("latin-1")))
    if not any(k == b"content-type" for k, _ in raw_headers) and chunk_list:
        raw_headers.append((b"content-type", b"application/json"))
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": method, "scheme": "http", "path": unquote(base),
        "raw_path": base.encode("utf-8"),
        "query_string": query.encode("latin-1") if sep else b"",
        "headers": raw_headers, "client": ("127.0.0.1", 40000),
        "server": ("127.0.0.1", 5569),
        "session": session if session is not None else {},
    }
    return Request(scope, receive), state


class _Resp:
    status = 200
    headers = {"Content-Type": "application/json"}

    def read(self, n=-1):
        assert isinstance(n, int) and n > 0
        if self._chunks:
            return self._chunks.pop(0)
        return b""

    def __init__(self):
        self._chunks = [b'{"ok":true}']

    def close(self):
        pass


class _Opener:
    def __init__(self):
        self.requests = []

    def open(self, req, timeout=None):
        self.requests.append(req)
        return _Resp()


def _no_call_next(request):
    return (_ for _ in ()).throw(
        AssertionError("请求不得落到本地路由"))


async def _collect(resp):
    if hasattr(resp, "body_iterator"):
        out = []
        async for c in resp.body_iterator:
            out.append(c)
        return b"".join(out)
    return bytes(getattr(resp, "body", b"") or b"")


def _wait_until(predicate, timeout=1.0, interval=0.005):
    async def go():
        deadline = __import__("time").monotonic() + timeout
        while __import__("time").monotonic() < deadline:
            if predicate():
                return True
            await asyncio.sleep(interval)
        return bool(predicate())
    return asyncio.run(go())


HOST_VARIANTS = ("x/api/status", "h/api/status?x", "h?x", "h#x",
                 "x/api/status/", "h/api/models", "h" + BS + "api" + BS + "status")
# 匿名可读且无自身鉴权/需鉴权的敏感读接口；/api/config/status 不在中心
# 转发前缀内（正常 Host 由中心本地路由处理），只用于 Host 混淆用例
SENSITIVE_READS = ("/api/tts/voices", "/api/tts/groups",
                   "/api/tts/history", "/video/demo.mp4",
                   "/api/asr/models")
HOST_CONFUSION_TARGETS = ("/api/history", "/api/jobs/job-1",
                          "/image/a.png", "/thumb/a.png",
                          "/api/tts/voices", "/api/config/status")


class CenterPathConfusionTests(unittest.TestCase):
    """中心真实中间件：Host/编码载荷造成的判定分歧失败关闭。"""

    def setUp(self):
        self.opener = _Opener()
        self.patches = [
            mock.patch.object(imagehub, "APP_ROLE", "center"),
            mock.patch.object(imagehub, "_forward_target",
                              lambda path: ("http://node-fake/agent/proxy/5569",
                                            "tok-a", "srv-a")),
            mock.patch.object(imagehub, "IDENTITY_KEY", IDENTITY_KEY),
            mock.patch.object(imagehub, "DOMAIN_URL", ""),
            mock.patch.object(imagehub, "_AGENT_OPENER", self.opener),
        ]
        for p in self.patches:
            p.start()
        self.before = imagehub._forward_active_count()

    def tearDown(self):
        _wait_until(lambda: imagehub._forward_active_count() == self.before)
        for p in reversed(self.patches):
            p.stop()

    def _forward(self, req):
        async def go():
            r = await imagehub._center_forward(req, _no_call_next)
            return r, await _collect(r)
        return asyncio.run(go())

    def test_host_confusion_anonymous_sensitive_reads_fail_closed(self):
        for host in HOST_VARIANTS:
            for target in HOST_CONFUSION_TARGETS:
                req, state = _make_req(target, host=host)
                r, body = self._forward(req)
                self.assertEqual(r.status_code, 400, (host, target, body))
                self.assertEqual(json.loads(body)["error"], "非法请求目标",
                                 (host, target))
                self.assertEqual(state["calls"], 0, (host, target))
        self.assertEqual(self.opener.requests, [])
        self.assertEqual(imagehub._forward_active_count(), self.before)

    def test_host_confusion_rejected_even_for_session_user(self):
        for host in HOST_VARIANTS:
            req, _ = _make_req("/api/history", host=host, session=SESSION)
            r, _ = self._forward(req)
            self.assertEqual(r.status_code, 400, host)
        # 本来就不在转发范围的管理路径同样失败关闭，不走本地路由
        req, _ = _make_req("/api/admin/settings", host="h?x", session=SESSION)
        r, _ = self._forward(req)
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.opener.requests, [])

    def test_encoded_question_or_hash_payloads_fail_closed(self):
        for target in ("/api/status%3Fapikey=x", "/api/status%23/../../history",
                       "/api/models%3Fx", "/api/queue%23x",
                       "/api/gpu%3F/../../history",
                       "/image/a.png%3Fapikey=x", "/api/history%23"):
            req, state = _make_req(target)
            r, body = self._forward(req)
            self.assertEqual(r.status_code, 400, (target, body))
            self.assertEqual(state["calls"], 0, target)
        self.assertEqual(self.opener.requests, [])

    def test_normal_host_read_only_still_forwarded_for_anonymous(self):
        for target in ("/api/status", "/api/models", "/api/queue",
                       "/api/gpu", "/api/gpu/detail"):
            req, _ = _make_req(target, host="192.168.0.50:8443")
            r, body = self._forward(req)
            self.assertEqual(r.status_code, 200, target)
            self.assertEqual(body, b'{"ok":true}')
        self.assertEqual(
            [x.full_url for x in self.opener.requests],
            ["http://node-fake/agent/proxy/5569" + t for t in (
                "/api/status", "/api/models", "/api/queue", "/api/gpu",
                "/api/gpu/detail")])

    def test_judgement_uses_scope_path(self):
        # 正常 Host：匿名敏感读 401 且不转发；会话用户转发到原路径
        for target in SENSITIVE_READS:
            req, _ = _make_req(target)
            r, _ = self._forward(req)
            self.assertEqual(r.status_code, 401, target)
        self.assertEqual(self.opener.requests, [])
        req, _ = _make_req("/api/tts/voices", session=SESSION)
        r, _ = self._forward(req)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.opener.requests[-1].full_url,
                         "http://node-fake/agent/proxy/5569/api/tts/voices")
        # 非只读前缀下的匿名 JSON body 无 key：仍 401（判定不受 Host 影响）
        req, _ = _make_req("/v1/images/generations", method="POST",
                          chunks=[b'{"prompt":"x"}'])
        r, _ = self._forward(req)
        self.assertEqual(r.status_code, 401)

    def test_encoded_unicode_and_space_paths_forwarded_byte_identical(self):
        for target in ("/api/tts/%E4%B8%AD%E6%96%87%E5%90%8D.png",
                       "/api/tts/a%20b+c.png",
                       "/video/%E6%B5%8B%20%E8%AF%95+1.mp4",
                       "/api/tts/history?x=a%20b&y=%E4%B8%AD&z=1+2",
                       "/api/tts/jobs/job%2F1"):
            req, _ = _make_req(target, session=SESSION)
            r, _ = self._forward(req)
            self.assertEqual(r.status_code, 200, target)
            url = self.opener.requests[-1].full_url
            self.assertTrue(
                url.endswith(target), (target, url))
        self.assertEqual(len(self.opener.requests), 5)

    def test_control_characters_in_decoded_path_fail_closed(self):
        """正常 Host：解码后路径含 C0 控制字符（%00–%1f）、DEL（%7f）或 C1
        （UTF-8 编码的 U+0080–U+009F）一律 400：不转发、不触达 opener、
        不走本地路由；只读前缀下也不得按只读放行。"""
        payloads = ("%00", "%01", "%08", "%09", "%0a", "%0b", "%0c", "%0d",
                    "%1f", "%7f", "%C2%80", "%C2%9F")
        targets = []
        for p in payloads:
            targets += ["/api/status/" + p, "/api/status" + p + "x",
                        "/v1/images/generations" + p, "/api/models/" + p]
        for target in targets:
            req, state = _make_req(target)
            r, body = self._forward(req)
            self.assertEqual(r.status_code, 400, (target, body))
            self.assertEqual(json.loads(body)["error"], "非法请求目标", target)
            self.assertEqual(state["calls"], 0, target)
        self.assertEqual(self.opener.requests, [])
        self.assertEqual(imagehub._forward_active_count(), self.before)
        # 会话用户同样失败关闭（不在转发范围的管理路径也不走本地路由）
        for target in ("/api/history%01", "/api/status/%0b", "/api/admin/x%1f"):
            req, _ = _make_req(target, session=SESSION)
            r, _ = self._forward(req)
            self.assertEqual(r.status_code, 400, target)
        self.assertEqual(self.opener.requests, [])

    def test_testclient_host_confusion_does_not_reach_local_route(self):
        client = TestClient(imagehub.app)
        r = client.get("/api/history", headers={"Host": "h?x"})
        self.assertEqual(r.status_code, 400, r.text)
        r = client.get("/api/history", headers={"Host": "x/api/status"})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(self.opener.requests, [])


class NodeGatePathTests(unittest.TestCase):
    """节点 _node_gate：路径判定用 scope["path"]，Host 混淆失败关闭。"""

    def setUp(self):
        self.patches = [
            mock.patch.object(imagehub, "APP_ROLE", "node"),
            mock.patch.object(imagehub, "NODE_TOKEN", NODE_TOKEN),
            mock.patch.object(imagehub, "IDENTITY_KEY", IDENTITY_KEY),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def _gate(self, req):
        sentinel = object()

        async def call_next(request):
            return sentinel
        return asyncio.run(imagehub._node_gate(req, call_next)), sentinel

    def test_node_gate_uses_scope_path_not_host_polluted_url(self):
        # Host 使 request.url.path 落入 /api/tts/ 白名单前缀，而 scope path 不在白名单
        req, _ = _make_req("/api/admin/x", host="x/api/tts/",
                           headers=[("X-Node-Token", NODE_TOKEN)])
        r, sentinel = self._gate(req)
        self.assertIn(r.status_code, (400, 404))
        self.assertIsNot(r, sentinel)

    def test_node_gate_host_confusion_fail_closed(self):
        for host in HOST_VARIANTS:
            req, _ = _make_req("/api/history", host=host,
                               headers=[("X-Node-Token", NODE_TOKEN)])
            r, sentinel = self._gate(req)
            self.assertEqual(r.status_code, 400, host)
            self.assertIsNot(r, sentinel)

    def test_node_gate_normal_request_passthrough_unchanged(self):
        req, _ = _make_req("/api/history", host="127.0.0.1:5569",
                           headers=[("X-Node-Token", NODE_TOKEN)])
        r, sentinel = self._gate(req)
        self.assertIs(r, sentinel)
        # 无 token 仍 401；白名单外仍 404（既有行为）
        req, _ = _make_req("/api/history", host="127.0.0.1:5569")
        r, _ = self._gate(req)
        self.assertEqual(r.status_code, 401)
        req, _ = _make_req("/api/admin/x", host="127.0.0.1:5569",
                           headers=[("X-Node-Token", NODE_TOKEN)])
        r, _ = self._gate(req)
        self.assertEqual(r.status_code, 404)
        # 中文/空格编码路径照常放行
        req, _ = _make_req("/image/%E4%B8%AD%E6%96%87.png", host="127.0.0.1:5569",
                           headers=[("X-Node-Token", NODE_TOKEN)])
        r, sentinel2 = self._gate(req)
        self.assertIs(r, sentinel2)


if __name__ == "__main__":
    unittest.main()
