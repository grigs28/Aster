"""0.39.83 Task 5：有界请求暂存、可重放请求体与流式转发测试。

覆盖：
- 1 MiB 内存阈值、64 MiB 请求硬上限（实际字节计数，Content-Length 仅预检）；
- 全局/域磁盘配额 429、磁盘故障 503 且不回退无界内存；
- 暂存目录 0700 / 文件 0600、清理、multipart/中文路径逐字节一致；
- 超时、取消、异常 finally 清理；可重放 ASGI receive 与文件型请求体；
- 本地 call_next 可重放；响应流式（不新增完整 r.read()）；
- 等待/接收期间不生成 nonce，实际发送前才签名，多次发送重新签名；
- 预鉴权在占用暂存资源之前完成。
"""
import asyncio
import base64
import hashlib
import hmac
import json
import os
import stat
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from itsdangerous import TimestampSigner

TMP = tempfile.mkdtemp(prefix="imagehub-forward-spool-")
DB_FILE = os.path.join(TMP, "imagehub.db")
os.environ["IMAGEHUB_DB"] = DB_FILE
os.environ["IMAGEHUB_THUMBS"] = os.path.join(TMP, "thumbs")
os.environ["IMAGEHUB_RUN"] = os.path.join(TMP, "run")
os.environ["IMAGEHUB_OUTPUT"] = os.path.join(TMP, "output")
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_ADMIN_TOKEN", "spool-admin-token")

import app as imagehub  # noqa: E402
from fastapi import Request  # noqa: E402
from fastapi.responses import Response, StreamingResponse  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

SESSION_COOKIE = "imagehub_session"
IDENTITY_KEY = "identity-test-key-0123456789abcdef-2026"


def _fs():
    import forward_spool
    return forward_spool


def _session_cookie(user):
    data = base64.b64encode(json.dumps({"user": user}).encode("utf-8"))
    return TimestampSigner(str(imagehub.SESSION_SECRET)).sign(data).decode()


def _make_request(path, method="POST", chunks=(), headers=None, session=None,
                  query_string=b""):
    """构造真实 Starlette Request；receive 每次返回一个分块并记录调用次数。"""
    state = {"calls": 0}
    chunk_list = list(chunks)

    async def receive():
        if state["calls"] > len(chunk_list):
            return {"type": "http.disconnect"}
        idx = state["calls"]
        state["calls"] += 1
        if idx >= len(chunk_list):
            return {"type": "http.request", "body": b"", "more_body": False}
        return {
            "type": "http.request",
            "body": chunk_list[idx],
            "more_body": idx < len(chunk_list) - 1,
        }

    raw_path = path.encode("utf-8")
    scope = {
        "type": "http", "asgi": {"version": "3.0"},
        "http_version": "1.1", "method": method,
        "scheme": "http", "path": path, "raw_path": raw_path,
        "query_string": query_string,
        "headers": [(k.lower().encode("latin-1"), str(v).encode("latin-1"))
                    for k, v in (headers or {}).items()],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 5569),
        "session": session if session is not None else {},
    }
    return Request(scope, receive), state


class _StreamResp:
    """兼容 urllib 响应的流式 fake：拒绝无参 read()（即完整缓冲）。"""

    def __init__(self, chunks=(), status=200, headers=None):
        self._chunks = [c for c in chunks]
        self.status = status
        self.headers = headers or {"Content-Type": "application/json"}
        self.read_calls = []
        self.closed = False

    def read(self, n=-1):
        assert isinstance(n, int) and n > 0, (
            "响应必须使用有界 read(size)，不能 r.read() 整体缓冲")
        self.read_calls.append(n)
        if not self._chunks:
            return b""
        raw = self._chunks.pop(0)
        if len(raw) <= n:
            return raw
        self._chunks.insert(0, raw[n:])
        return raw[:n]

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _Opener:
    def __init__(self, response=None, exc=None, on_open=None):
        self.response = response
        self.exc = exc
        self.on_open = on_open
        self.requests = []

    def open(self, req, timeout=None):
        self.requests.append(req)
        if self.on_open:
            self.on_open(req, timeout)
        if self.exc is not None:
            raise self.exc
        return self.response


def _read_req_data(req):
    data = req.data
    if data is None:
        return b""
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    if hasattr(data, "read"):
        out = bytearray()
        while True:
            b = data.read(65536)
            if not b:
                break
            out.extend(b)
        return bytes(out)
    return bytes(data)


async def _collect_response(resp):
    chunks = []
    if isinstance(resp, StreamingResponse):
        async for c in resp.body_iterator:
            chunks.append(c)
    else:
        chunks.append(getattr(resp, "body", b""))
    return b"".join(chunks)


class _SeedKeyMixin:
    KEY = "spool-test-api-key-20261217"

    def _seed_key(self):
        conn = imagehub.db()
        conn.execute("DELETE FROM api_keys WHERE key_hash=?",
                     (imagehub._hash_key(self.KEY),))
        conn.execute(
            "INSERT INTO api_keys(name,key_hash,role,enabled,created) "
            "VALUES(?,?,?,?,?)",
            ("spool-key", imagehub._hash_key(self.KEY), "user", 1,
             time.time()))
        conn.commit()
        conn.close()

    def _drop_key(self):
        conn = imagehub.db()
        conn.execute("DELETE FROM api_keys WHERE key_hash=?",
                     (imagehub._hash_key(self.KEY),))
        conn.commit()
        conn.close()


class SpoolUnitTests(unittest.TestCase):
    """forward_spool 纯单元行为。"""

    def setUp(self):
        self.fs = _fs()
        self.dir = tempfile.mkdtemp(prefix="imagehub-spool-unit-")

    def _budget(self, **kw):
        fs = self.fs
        defaults = dict(
            memory_budget=4 * fs.MIB,
            disk_budget=8 * fs.MIB,
            domain_disk_budget=4 * fs.MIB,
            min_free_bytes=0,
            spool_dir=self.dir,
        )
        defaults.update(kw)
        return fs.SpoolBudget(**defaults)

    @staticmethod
    async def _chunks_to_spool(fs, chunks, budget, domain="IMG", **kw):
        async def gen():
            for c in chunks:
                yield c
        return await fs.spool_stream(gen(), budget=budget, domain=domain, **kw)

    def test_constants_defaults(self):
        fs = self.fs
        self.assertEqual(fs.DEFAULT_MEMORY_THRESHOLD, 1 * fs.MIB)
        self.assertEqual(fs.DEFAULT_MAX_BYTES, 64 * fs.MIB)
        self.assertEqual(fs.DEFAULT_MEMORY_BUDGET, 256 * fs.MIB)
        self.assertEqual(fs.DEFAULT_DISK_BUDGET, 8 * 1024 * fs.MIB)
        self.assertEqual(fs.DEFAULT_DOMAIN_DISK_BUDGET, 2 * 1024 * fs.MIB)

    def test_memory_threshold_1mib_and_disk_rollover(self):
        fs = self.fs
        budget = self._budget()

        async def run():
            exact = await self._chunks_to_spool(
                fs, [b"a" * (512 * 1024), b"b" * (512 * 1024)], budget)
            try:
                self.assertTrue(exact.in_memory)
                self.assertFalse(exact.on_disk)
                self.assertEqual(exact.size, fs.MIB)
                self.assertEqual(budget.memory_used, fs.MIB)
                self.assertEqual(budget.disk_used, 0)
            finally:
                exact.close()
            self.assertEqual(budget.memory_used, 0)

            over = await self._chunks_to_spool(
                fs, [b"a" * (512 * 1024), b"b" * (512 * 1024), b"c"], budget)
            try:
                self.assertTrue(over.on_disk)
                self.assertFalse(over.in_memory)
                self.assertEqual(over.size, fs.MIB + 1)
                self.assertEqual(budget.memory_used, 0)
                self.assertEqual(budget.disk_used, fs.MIB + 1)
                # 安全权限：目录 0700，文件 0600
                self.assertEqual(stat.S_IMODE(os.stat(self.dir).st_mode),
                                 0o700)
                names = os.listdir(self.dir)
                self.assertEqual(len(names), 1)
                fpath = os.path.join(self.dir, names[0])
                self.assertEqual(stat.S_IMODE(os.stat(fpath).st_mode),
                                 0o600)
                self.assertEqual(over.read_all(),
                                 b"a" * (512 * 1024)
                                 + b"b" * (512 * 1024) + b"c")
            finally:
                over.close()
            self.assertEqual(budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

        asyncio.run(run())

    def test_max_request_64mib_plus_one_is_413_actual_bytes(self):
        fs = self.fs
        budget = self._budget(memory_threshold=fs.DEFAULT_MEMORY_THRESHOLD,
                              max_request_bytes=fs.DEFAULT_MAX_BYTES,
                              disk_budget=128 * fs.MIB,
                              domain_disk_budget=128 * fs.MIB)
        chunk = b"x" * fs.MIB

        async def gen():
            for _ in range(64):
                yield chunk
            yield b"y"

        async def run():
            with self.assertRaises(fs.SpoolTooLarge) as ei:
                sp = await fs.spool_stream(gen(), budget=budget, domain="IMG")
                sp.close()
            self.assertEqual(ei.exception.status_code, 413)
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

        asyncio.run(run())

    def test_content_length_precheck_and_actual_byte_count(self):
        fs = self.fs
        budget = self._budget(max_request_bytes=1024, memory_threshold=512)

        async def run():
            async def gen():
                yield b"abc"
            # 声明超过硬上限：读取前 413
            with self.assertRaises(fs.SpoolTooLarge) as ei:
                await fs.spool_stream(gen(), budget=budget, domain="IMG",
                                      content_length=1025)
            self.assertEqual(ei.exception.status_code, 413)
            self.assertEqual(budget.memory_used, 0)

            # 声明很小但实际超限：按实际字节 413
            async def gen2():
                yield b"a" * 600
                yield b"b" * 600
            with self.assertRaises(fs.SpoolTooLarge) as ei2:
                await fs.spool_stream(gen2(), budget=budget, domain="IMG",
                                      content_length=10)
            self.assertEqual(ei2.exception.status_code, 413)
            self.assertEqual(ei2.exception.received, 1200)
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)

            # 声明 1000 但实际 3：成功且 size 按实际
            sp = await fs.spool_stream(gen(), budget=budget, domain="IMG",
                                       content_length=1000)
            try:
                self.assertEqual(sp.size, 3)
                self.assertEqual(sp.read_all(), b"abc")
            finally:
                sp.close()

        asyncio.run(run())

    def test_global_and_domain_disk_quota_429(self):
        fs = self.fs
        budget = self._budget(memory_budget=0, memory_threshold=0,
                              disk_budget=100, domain_disk_budget=60)

        async def run():
            a = await self._chunks_to_spool(fs, [b"a" * 50], budget,
                                            domain="IMG")
            self.assertEqual(budget.disk_used, 50)
            with self.assertRaises(fs.SpoolQuotaExceeded) as ei:
                await self._chunks_to_spool(fs, [b"b" * 20], budget,
                                            domain="IMG")
            self.assertEqual(ei.exception.status_code, 429)
            self.assertEqual(budget.disk_used, 50)
            self.assertEqual(budget.domain_used("IMG"), 50)
            a.close()
            self.assertEqual(budget.disk_used, 0)

            b = await self._chunks_to_spool(fs, [b"b" * 40], budget,
                                            domain="VID")
            self.assertEqual(budget.disk_used, 40)
            with self.assertRaises(fs.SpoolQuotaExceeded) as ei2:
                await self._chunks_to_spool(fs, [b"c" * 70], budget,
                                            domain="TTS")
            self.assertEqual(ei2.exception.status_code, 429)
            b.close()
            self.assertEqual(budget.disk_used, 0)
            self.assertTrue(os.listdir(self.dir) == [])

        asyncio.run(run())

    def test_memory_budget_full_spills_to_disk_not_fail(self):
        fs = self.fs
        budget = self._budget(memory_budget=10, memory_threshold=1024,
                              disk_budget=fs.MIB)

        async def run():
            first = await self._chunks_to_spool(fs, [b"12345"], budget)
            self.assertTrue(first.in_memory)
            self.assertEqual(budget.memory_used, 5)
            second = await self._chunks_to_spool(fs, [b"abcdef"], budget)
            try:
                self.assertTrue(second.on_disk)
                self.assertEqual(budget.memory_used, 5)
                self.assertEqual(budget.disk_used, 6)
                self.assertEqual(second.read_all(), b"abcdef")
            finally:
                second.close()
                first.close()
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)

        asyncio.run(run())

    def test_disk_failure_503_no_memory_fallback(self):
        fs = self.fs
        # 目录路径其实是普通文件：无法创建目录/文件
        bad = os.path.join(self.dir, "not-a-dir")
        with open(bad, "w", encoding="utf-8") as f:
            f.write("x")
        budget = self._budget(spool_dir=bad, memory_threshold=4)

        async def run():
            with self.assertRaises(fs.SpoolStorageError) as ei:
                await self._chunks_to_spool(fs, [b"a" * 32], budget)
            self.assertEqual(ei.exception.status_code, 503)
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)

        asyncio.run(run())

        # 写文件 I/O 故障：503，且预留配额释放
        budget2 = self._budget(memory_threshold=4)
        with mock.patch.object(fs.tempfile, "mkstemp",
                               side_effect=OSError("disk io down")):
            async def run2():
                with self.assertRaises(fs.SpoolStorageError) as ei:
                    await self._chunks_to_spool(fs, [b"a" * 32], budget2)
                self.assertEqual(ei.exception.status_code, 503)
            asyncio.run(run2())
        self.assertEqual(budget2.memory_used, 0)
        self.assertEqual(budget2.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), ["not-a-dir"])

    def test_timeout_cancel_and_exception_finally_cleanup(self):
        fs = self.fs
        budget = self._budget(memory_threshold=4)

        async def slow_gen():
            yield b"12345678"
            await asyncio.Event().wait()

        async def run():
            with self.assertRaises(fs.SpoolTimeout) as ei:
                await fs.spool_stream(slow_gen(), budget=budget, domain="IMG",
                                      timeout=0.02)
            self.assertEqual(ei.exception.status_code, 408)
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

            # 取消
            async def cancel_gen():
                yield b"12345678"
                await asyncio.Event().wait()
            task = asyncio.create_task(
                fs.spool_stream(cancel_gen(), budget=budget, domain="IMG"))
            await asyncio.sleep(0.02)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

            # 流异常
            async def boom_gen():
                yield b"12345678"
                raise RuntimeError("upstream read failed")
            with self.assertRaises(RuntimeError):
                await fs.spool_stream(boom_gen(), budget=budget, domain="IMG")
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

        asyncio.run(run())

    def test_replay_asgi_receive_and_filelike_body_multipart_bytes(self):
        fs = self.fs
        budget = self._budget(memory_threshold=32)
        body = (b"--boundary\r\n"
                b'Content-Disposition: form-data; name="file"; '
                + 'filename="\xe4\xb8\xad\xe6\x96\x87.png"'.encode("latin-1")
                + b'\r\nContent-Type: image/png\r\n\r\n'
                + bytes(range(256)) * 4
                + b"\r\n--boundary--\r\n")

        async def run():
            sp = await self._chunks_to_spool(
                fs, [body[:17], body[17:901], body[901:]], budget)
            try:
                self.assertTrue(sp.on_disk)
                for _ in range(2):
                    receive = sp.make_receive(chunk_size=64)
                    got = bytearray()
                    while True:
                        msg = await receive()
                        if msg["type"] != "http.request":
                            break
                        got.extend(msg.get("body") or b"")
                        if not msg.get("more_body", False):
                            break
                    self.assertEqual(bytes(got), body)
                    self.assertEqual((await receive())["type"],
                                     "http.disconnect")

                data, closer = sp.make_request_data()
                try:
                    self.assertTrue(hasattr(data, "read"))
                    out = bytearray()
                    while True:
                        b = data.read(77)
                        if not b:
                            break
                        out.extend(b)
                    self.assertEqual(bytes(out), body)
                finally:
                    if closer:
                        closer()
                self.assertEqual(sp.read_all(), body)
            finally:
                sp.close()
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

        asyncio.run(run())

    def test_spool_request_uses_stream_and_content_length(self):
        fs = self.fs
        budget = self._budget(max_request_bytes=64, memory_threshold=256)
        req, state = _make_request(
            "/v1/images/generations", chunks=[b"a" * 30, b"b" * 30],
            headers={"Content-Length": "20"})

        async def run():
            sp = await fs.spool_request(req, budget=budget, domain="IMG")
            try:
                self.assertEqual(sp.size, 60)
                self.assertEqual(sp.read_all(), b"a" * 30 + b"b" * 30)
            finally:
                sp.close()
            self.assertEqual(state["calls"], 2)

            req2, state2 = _make_request(
                "/v1/images/generations", chunks=[b"x" * 10],
                headers={"Content-Length": "999"})
            with self.assertRaises(fs.SpoolTooLarge) as ei:
                await fs.spool_request(req2, budget=budget, domain="IMG")
            self.assertEqual(ei.exception.status_code, 413)
            self.assertEqual(state2["calls"], 0)
            self.assertEqual(budget.memory_used, 0)

        asyncio.run(run())

    def test_known_content_length_over_threshold_spills_from_first_chunk(self):
        fs = self.fs
        budget = self._budget(memory_threshold=64, disk_budget=fs.MIB)

        async def run():
            async def gen():
                yield b"abc"
            sp = await fs.spool_stream(gen(), budget=budget, domain="IMG",
                                       content_length=1024)
            try:
                self.assertTrue(sp.on_disk)
                self.assertEqual(budget.memory_used, 0)
                self.assertEqual(budget.disk_used, 3)
                self.assertEqual(sp.read_all(), b"abc")
            finally:
                sp.close()
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)

        asyncio.run(run())

    def test_existing_permissive_spool_dir_is_tightened_to_0700(self):
        fs = self.fs
        os.chmod(self.dir, 0o755)
        budget = self._budget(memory_threshold=4)
        self.assertEqual(stat.S_IMODE(os.stat(self.dir).st_mode), 0o755)

        async def run():
            sp = await self._chunks_to_spool(fs, [b"abcdefgh"], budget)
            try:
                self.assertEqual(stat.S_IMODE(os.stat(self.dir).st_mode),
                                 0o700)
            finally:
                sp.close()

        asyncio.run(run())

    def test_unwritable_existing_dir_fails_503(self):
        fs = self.fs
        os.chmod(self.dir, 0o500)
        budget = self._budget(memory_threshold=4)
        try:
            async def run():
                with self.assertRaises(fs.SpoolStorageError) as ei:
                    await self._chunks_to_spool(fs, [b"abcdefgh"], budget)
                self.assertEqual(ei.exception.status_code, 503)
                self.assertEqual(budget.memory_used, 0)
                self.assertEqual(budget.disk_used, 0)
            asyncio.run(run())
        finally:
            os.chmod(self.dir, 0o700)

    def test_install_replay_receive_for_local_request(self):
        fs = self.fs
        budget = self._budget(memory_threshold=4)
        req, _ = _make_request("/api/compare", chunks=[b"abcd", b"efgh"])

        async def run():
            sp = await fs.spool_request(req, budget=budget, domain="IMG")
            try:
                fs.install_replay_receive(req, sp)
                self.assertEqual(await req.body(), b"abcdefgh")
            finally:
                sp.close()

        asyncio.run(run())


class CenterForwardSpoolTests(_SeedKeyMixin, unittest.TestCase):
    """中心真实中间件：预鉴权、有界 spool、延迟签名与流式响应。"""

    def setUp(self):
        self.client = TestClient(imagehub.app)
        self._seed_key()
        self.dir = tempfile.mkdtemp(prefix="imagehub-spool-app-")
        fs = _fs()
        self.budget = fs.SpoolBudget(
            memory_budget=4 * fs.MIB, disk_budget=8 * fs.MIB,
            domain_disk_budget=4 * fs.MIB, min_free_bytes=0,
            spool_dir=self.dir)
        self.budget_patch = mock.patch.object(
            imagehub, "_FORWARD_SPOOL_BUDGET", self.budget)
        self.role_patch = mock.patch.object(imagehub, "APP_ROLE", "center")
        self.target_patch = mock.patch.object(
            imagehub, "_forward_target",
            lambda path: ("http://node-fake/agent/proxy/5569", "tok-a",
                          "srv-a"))
        self.identity_patch = mock.patch.object(
            imagehub, "IDENTITY_KEY", IDENTITY_KEY)
        self.domain_patch = mock.patch.object(imagehub, "DOMAIN_URL", "")
        for p in (self.budget_patch, self.role_patch, self.target_patch,
                  self.identity_patch, self.domain_patch):
            p.start()

    def tearDown(self):
        for p in reversed((self.budget_patch, self.role_patch,
                           self.target_patch, self.identity_patch,
                           self.domain_patch)):
            p.stop()
        self._drop_key()

    def test_pre_auth_before_any_spool_or_body_consumption(self):
        # 无可预验身份 + multipart 大请求：必须在读取/暂存前 401
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        req, state = _make_request(
            "/v1/images/generations", method="POST",
            chunks=[b"x" * 4096, b"y" * 4096],
            headers={"Content-Type": "multipart/form-data; boundary=b",
                     "Content-Length": "8192"})
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go():
                return await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            r = asyncio.run(go())
        self.assertEqual(r.status_code, 401)
        self.assertEqual(state["calls"], 0)
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_body_apikey_small_json_still_works(self):
        resp = _StreamResp([b'{"ok":true}'])
        opener = _Opener(resp)

        async def go():
            req, _ = _make_request(
                "/v1/images/generations", method="POST",
                chunks=[json.dumps({"apikey": self.KEY, "prompt": "x"}).encode()],
                headers={"Content-Type": "application/json"})
            r = await imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(
                    AssertionError("call_next should not run")))
            return r, await _collect_response(r)

        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r, body = asyncio.run(go())
        self.assertEqual(r.status_code, 200)
        self.assertEqual(body, b'{"ok":true}')
        self.assertEqual(len(opener.requests), 1)
        sent = json.loads(_read_req_data(opener.requests[0]).decode())
        self.assertEqual(sent["apikey"], self.KEY)

    def test_body_apikey_large_json_extracted_without_full_memory(self):
        fs = _fs()
        self.budget.memory_threshold = fs.MIB
        self.budget.disk_budget = 16 * fs.MIB
        self.budget.domain_disk_budget = 16 * fs.MIB
        obj = {"prompt": "x" * (fs.MIB + 100), "apikey": self.KEY}
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        seen = {}

        def on_open(req, timeout):
            seen["has_read"] = hasattr(req.data, "read")
            seen["len"] = len(_read_req_data(req))
            seen["disk_used"] = self.budget.disk_used

        opener = _Opener(_StreamResp([b'{"ok":true}']), on_open=on_open)

        async def go():
            req, _ = _make_request(
                "/v1/images/generations", method="POST",
                chunks=[body[:400000], body[400000:900000],
                        body[900000:]],
                headers={"Content-Type": "application/json"})
            r = await imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(
                    AssertionError("call_next should not run")))
            return r, await _collect_response(r)

        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r, out = asyncio.run(go())
        self.assertEqual(r.status_code, 200)
        self.assertEqual(out, b'{"ok":true}')
        self.assertTrue(seen["has_read"])
        self.assertEqual(seen["len"], len(body))
        self.assertGreater(seen["disk_used"], fs.MIB)
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_local_call_next_replays_disk_spooled_large_body(self):
        fs = _fs()
        self.budget.memory_threshold = fs.MIB
        cookie = _session_cookie({"id": "1", "username": "alice"})
        with mock.patch.object(imagehub, "_forward_target",
                               lambda path: (None, None, "")), \
                mock.patch.object(imagehub, "DOMAIN_URL", ""):
            r = self.client.post(
                "/api/compare",
                json={"prompt": "y" * (fs.MIB + 50), "models": []},
                cookies={SESSION_COOKIE: cookie})
        self.assertEqual(r.status_code, 403, r.text)
        self.assertIn("未选择启用中的模型", r.text)
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_oversize_body_returns_413_and_cleans_quota(self):
        fs = _fs()
        self.budget.max_request_bytes = fs.DEFAULT_MAX_BYTES
        self.budget.disk_budget = 128 * fs.MIB
        self.budget.domain_disk_budget = 128 * fs.MIB
        chunk = b"x" * fs.MIB
        req, state = _make_request(
            "/v1/images/generations", method="POST",
            chunks=[chunk] * 64 + [b"y"],
            headers={"Content-Type": "application/json"},
            session={"user": {"id": "1", "username": "alice"}})
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go():
                return await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            r = asyncio.run(go())
        self.assertEqual(r.status_code, 413)
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])
        self.assertLessEqual(state["calls"], 66)

    def test_disk_quota_429_global_and_domain(self):
        fs = _fs()
        self.budget.memory_budget = 0
        self.budget.disk_budget = 1024
        self.budget.domain_disk_budget = 512
        body = b"a" * (fs.MIB + 1)
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go():
                req, _ = _make_request(
                    "/v1/images/generations", method="POST",
                    chunks=[body[:fs.MIB], body[fs.MIB:]],
                    headers={"Content-Type": "application/json"},
                    session={"user": {"id": "1", "username": "alice"}})
                return await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            r = asyncio.run(go())
        self.assertEqual(r.status_code, 429)
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_disk_failure_503_no_unbounded_memory_fallback(self):
        fs = _fs()
        bad = os.path.join(self.dir, "blocked-file")
        with open(bad, "w", encoding="utf-8") as f:
            f.write("x")
        self.budget.spool_dir = bad
        body = b"a" * (fs.MIB + 1)
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go():
                req, _ = _make_request(
                    "/v1/images/generations", method="POST",
                    chunks=[body[:fs.MIB], body[fs.MIB:]],
                    headers={"Content-Type": "application/json"},
                    session={"user": {"id": "1", "username": "alice"}})
                return await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            r = asyncio.run(go())
        self.assertEqual(r.status_code, 503)
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        # 不会回退成把 >1MiB 留在内存
        self.assertEqual(self.budget.memory_used, 0)

    def test_timeout_408_cleanup(self):
        fs = _fs()
        self.budget.memory_threshold = 4

        async def slow_receive():
            yield b"12345678"
            await asyncio.Event().wait()

        # 直接构造带 headers/session 的请求，stream 使用慢 receive
        async def receive():
            return {"type": "http.request", "body": b"12345678",
                    "more_body": True}
        scope = {
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": "POST",
            "scheme": "http", "path": "/v1/images/generations",
            "raw_path": b"/v1/images/generations", "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 5569),
            "session": {"user": {"id": "1", "username": "alice"}},
        }

        class SlowRequest(Request):
            async def stream(self):
                async for c in slow_receive():
                    yield c

        req = SlowRequest(scope, receive)
        with mock.patch.object(imagehub, "_FORWARD_BODY_TIMEOUT_S", 0.02):
            async def go():
                return await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            r = asyncio.run(go())
        self.assertEqual(r.status_code, 408)
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_cancel_during_slow_body_cleans_quota_and_count(self):
        fs = _fs()
        self.budget.memory_threshold = 4
        before = imagehub._forward_active_count()
        started = asyncio.Event()

        class SlowRequest(Request):
            async def stream(self):
                yield b"12345678"
                started.set()
                await asyncio.Event().wait()

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}
        scope = {
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": "POST",
            "scheme": "http", "path": "/v1/images/generations",
            "raw_path": b"/v1/images/generations", "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 5569),
            "session": {"user": {"id": "1", "username": "alice"}},
        }
        req = SlowRequest(scope, receive)

        async def run():
            task = asyncio.create_task(imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(
                    AssertionError("call_next should not run"))))
            await started.wait()
            await asyncio.sleep(0.02)
            self.assertEqual(imagehub._forward_active_count(), before + 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(imagehub._forward_active_count(), before)
            self.assertEqual(self.budget.memory_used, 0)
            self.assertEqual(self.budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

        asyncio.run(run())

    def test_response_early_close_releases_lease_and_closes_upstream(self):
        chunks = [b"a" * 1000, b"b" * 1000, b"c" * 1000]
        resp = _StreamResp(chunks, headers={"Content-Type": "application/zip"})
        opener = _Opener(resp)

        async def run():
            req, _ = _make_request(
                "/v1/images/generations", method="POST",
                chunks=[b'{"prompt":"x"}'],
                headers={"Content-Type": "application/json"},
                session={"user": {"id": "1", "username": "alice"}})
            r = await imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(
                    AssertionError("call_next should not run")))
            self.assertIsInstance(r, StreamingResponse)
            it = r.body_iterator
            first = await it.__anext__()
            self.assertTrue(first)
            await it.aclose()
            return r

        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r = asyncio.run(run())
        self.assertTrue(resp.closed)
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_response_streamed_in_bounded_chunks(self):
        big = b"PK\x03\x04" + os.urandom(200000)
        chunks = [big[i:i + 4096] for i in range(0, len(big), 4096)] + [b"end"]
        resp = _StreamResp(chunks, headers={"Content-Type": "application/zip"})
        opener = _Opener(resp)

        async def go():
            req, _ = _make_request(
                "/v1/images/generations", method="POST",
                chunks=[b'{"prompt":"x"}'],
                headers={"Content-Type": "application/json"},
                session={"user": {"id": "1", "username": "alice"}})
            r = await imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(
                    AssertionError("call_next should not run")))
            body = await _collect_response(r)
            return r, body

        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r, body = asyncio.run(go())
        self.assertEqual(r.status_code, 200)
        self.assertEqual(body, big + b"end")
        self.assertTrue(resp.read_calls)
        self.assertTrue(all(isinstance(n, int) and n > 0
                            for n in resp.read_calls))
        self.assertTrue(resp.closed)

    def test_deferred_signing_and_resign_per_attempt(self):
        fs = _fs()
        calls = []

        def fake_encode(user, key):
            calls.append(time.time())
            out = {"id": user.get("id"), "username": user.get("username"),
                   "is_admin": False, "exp": int(time.time()) + 60,
                   "nonce": "nonce-%d" % len(calls)}
            raw = json.dumps(out, separators=(",", ":")).encode()
            payload = base64.urlsafe_b64encode(raw).decode().rstrip("=")
            sig = hmac.new(key.encode(), payload.encode(),
                           hashlib.sha256).hexdigest()
            return payload, sig

        opener = _Opener(_StreamResp([b"ok"]))
        runner_entries = []

        async def fake_run_in_threadpool(func, *args, **kwargs):
            runner_entries.append(len(calls))
            return func(*args, **kwargs)

        self.budget.memory_threshold = 4
        with mock.patch.object(imagehub, "_encode_forward_user",
                               side_effect=fake_encode), \
                mock.patch.object(imagehub, "run_in_threadpool",
                                  side_effect=fake_run_in_threadpool), \
                mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go():
                req, _ = _make_request(
                    "/v1/images/generations", method="POST",
                    chunks=[b"12345678"],
                    headers={"Content-Type": "application/json"},
                    session={"user": {"id": "42", "username": "alice"}})
                r = await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
                body = await _collect_response(r)
                return r, body

            r1, b1 = asyncio.run(go())
            r2, b2 = asyncio.run(go())
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(b1, b"ok")
        self.assertEqual(r2.status_code, 200)
        # 进入 run_in_threadpool 前尚未签名（不是请求一到就签）
        self.assertTrue(runner_entries)
        self.assertEqual(runner_entries[0], 0)
        # 两次实际发送均签名，且 nonce 不同（每次重签）
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(opener.requests), 2)
        h1 = {k.lower(): v for k, v in opener.requests[0].header_items()}
        h2 = {k.lower(): v for k, v in opener.requests[1].header_items()}
        self.assertIn("x-imagehub-user", h1)
        self.assertIn("x-imagehub-user", h2)
        self.assertNotEqual(h1["x-imagehub-user"], h2["x-imagehub-user"])

    def test_disk_spool_uses_filelike_body_with_actual_content_length(self):
        fs = _fs()
        self.budget.memory_threshold = 8
        body = b"x" * 4096 + b"end"
        seen = {}

        def on_open(req, timeout):
            seen["has_read"] = hasattr(req.data, "read")
            seen["data"] = _read_req_data(req)
            seen["headers"] = {k.lower(): v for k, v in req.header_items()}
            seen["files"] = os.listdir(self.dir)

        opener = _Opener(_StreamResp([b'{"ok":true}']), on_open=on_open)

        async def go():
            req, _ = _make_request(
                "/v1/images/generations", method="POST",
                chunks=[body[:1000], body[1000:]],
                headers={"Content-Type": "application/octet-stream",
                         "Content-Length": "999999"},
                session={"user": {"id": "1", "username": "alice"}})
            r = await imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(
                    AssertionError("call_next should not run")))
            return r, await _collect_response(r)

        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r, out = asyncio.run(go())
        self.assertEqual(r.status_code, 200)
        self.assertEqual(out, b'{"ok":true}')
        self.assertTrue(seen["has_read"])
        self.assertEqual(seen["data"], body)
        self.assertEqual(seen["headers"]["content-length"], str(len(body)))
        self.assertEqual(len(seen["files"]), 1)
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_multipart_and_chinese_encoded_path_preserved(self):
        boundary = "----AsterBoundary7"
        body = (f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file"; '
                'filename="中文图.png"\r\n'
                "Content-Type: image/png\r\n\r\n").encode("utf-8") \
            + bytes(range(256)) * 8 + \
            f"\r\n--{boundary}--\r\n".encode("utf-8")
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        # 真实 TestClient 请求：中文百分号编码路径 + 查询串 + multipart
        path = "/v1/images/%E4%B8%AD%E6%96%87?q=%E6%B5%8B%E8%AF%95&x=1"
        cookie = _session_cookie({"id": "1", "username": "alice"})
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r = self.client.post(
                path, content=body,
                headers={"Content-Type":
                         f"multipart/form-data; boundary={boundary}"},
                cookies={SESSION_COOKIE: cookie})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(opener.requests), 1)
        req = opener.requests[0]
        self.assertTrue(
            req.full_url.endswith(
                "/v1/images/%E4%B8%AD%E6%96%87?q=%E6%B5%8B%E8%AF%95&x=1"),
            req.full_url)
        self.assertEqual(_read_req_data(req), body)
        headers = {k.lower(): v for k, v in req.header_items()}
        self.assertEqual(headers["content-type"],
                         f"multipart/form-data; boundary={boundary}")
        self.assertEqual(headers["content-length"], str(len(body)))

    def test_local_call_next_can_read_replayed_body(self):
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        cookie = _session_cookie({"id": "1", "username": "alice"})
        with mock.patch.object(imagehub, "_forward_target",
                               lambda path: (None, None, "")), \
                mock.patch.object(imagehub, "DOMAIN_URL", ""), \
                mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r = self.client.post(
                "/api/compare",
                json={"prompt": "replay body", "models": []},
                cookies={SESSION_COOKIE: cookie})
        self.assertEqual(r.status_code, 403, r.text)
        self.assertIn("未选择启用中的模型", r.text)
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])


if __name__ == "__main__":
    unittest.main()
