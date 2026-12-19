"""0.40.23 GB 级大文件改造：中心默认无固定单请求上限、VID 下载不设 512MiB 上限。

覆盖：
- 中心默认 spool 配置：单请求/磁盘配额均不设固定上限，上游超时可配置为长时；
- `_video_download` 上游 Content-Length 超过旧 512MiB 上限仍可流式写入磁盘；
- 视频对象内容回源 Content-Length 超过旧 512MiB 上限不再 413、正常流式返回。
"""
import os

import app as imagehub


def test_center_default_spool_no_fixed_size_limit():
    budget = imagehub.FORWARD_SPOOL_BUDGET if hasattr(
        imagehub, "FORWARD_SPOOL_BUDGET") else imagehub._FORWARD_SPOOL_BUDGET
    assert budget.max_request_bytes == 0
    assert budget.disk_budget == 0
    assert budget.domain_disk_budget == 0
    assert budget.anon_disk_budget == 4 * 1024 * 1024 * 1024
    assert budget.anon_domain_disk_budget == 1024 * 1024 * 1024
    assert imagehub._FORWARD_UPSTREAM_TIMEOUT_S >= 3600


def test_video_download_no_512mib_cap_streams_to_disk(monkeypatch):
    """VID 生成结果下载不再因 512MiB 上限拒绝，真正流式写 513MiB 不整包内存。"""
    total_bytes = 513 * 1024 * 1024
    chunk = b"M" * (1024 * 1024)

    class _Resp:
        status = 200
        headers = {"Content-Length": str(total_bytes),
                   "Content-Type": "video/mp4"}

        def __init__(self):
            self.left = total_bytes
            self.read_sizes = []

        def read(self, n=-1):
            self.read_sizes.append(n)
            if self.left <= 0:
                return b""
            take = min(int(n), self.left, len(chunk))
            self.left -= take
            return chunk[:take]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    resp = _Resp()
    monkeypatch.setattr(imagehub.urllib.request, "urlopen",
                        lambda req, timeout=None: resp)
    # /dev/null 接收流式写，不实际占用 513MiB 测试磁盘
    total = imagehub._video_download("http://127.0.0.1/view?x=1", "/dev/null")
    assert total == total_bytes
    assert max(resp.read_sizes) <= 1024 * 1024


def test_video_download_detects_short_read_and_cleans(monkeypatch, tmp_path):
    data = b"12345"

    class _Resp:
        headers = {"Content-Length": "100000"}

        def __init__(self):
            self.buf = bytearray(data)

        def read(self, n=-1):
            if not self.buf:
                return b""
            out = bytes(self.buf[:n])
            del self.buf[:n]
            return out

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(imagehub.urllib.request, "urlopen",
                        lambda req, timeout=None: _Resp())
    out = os.path.join(str(tmp_path), "short.mp4")
    try:
        imagehub._video_download("http://127.0.0.1/view", out)
    except RuntimeError as exc:
        assert "提前结束" in str(exc)
    else:
        raise AssertionError("短读未报错")
    assert not os.path.exists(out)


def test_video_download_explicit_limit_still_optional(monkeypatch, tmp_path):
    data = b"12345"

    class _Resp:
        headers = {"Content-Length": "10"}

        def __init__(self):
            self.buf = bytearray(data)

        def read(self, n=-1):
            if not self.buf:
                return b""
            out = bytes(self.buf[:n])
            del self.buf[:n]
            return out

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(imagehub.urllib.request, "urlopen",
                        lambda req, timeout=None: _Resp())
    out = os.path.join(str(tmp_path), "limit.mp4")
    try:
        imagehub._video_download("http://127.0.0.1/view", out, max_bytes=3)
    except RuntimeError as exc:
        assert "显式字节上限" in str(exc)
    else:
        raise AssertionError("显式 max_bytes 未生效")
    assert not os.path.exists(out)


def test_center_remote_server_video_streams_without_512mib_buffer(monkeypatch):
    """VID 管理读取远端节点视频：流式转发，不按 512MiB+1 整包读取/限额。"""
    from fastapi.testclient import TestClient

    monkeypatch.setenv("IMAGEHUB_ADMIN_TOKEN", "adm-video-token")
    monkeypatch.setattr(imagehub, "_agent_plain_tokens",
                        lambda: {"srv-b": "tok-b"})
    monkeypatch.setitem(imagehub._settings, "servers", [{
        "id": "srv-b", "address": "10.0.0.2", "agent_port": 5578,
        "enabled": True, "domains": {"VID": {"enabled": True}}}])
    payload = b"MP4STREAM" * 5000

    class _Resp:
        status = 200
        headers = {"Content-Type": "video/mp4",
                   "Content-Length": str(len(payload))}

        def __init__(self):
            self.buf = bytearray(payload)
            self.read_sizes = []
            self.closed = False

        def read(self, n=-1):
            self.read_sizes.append(n)
            assert isinstance(n, int) and 0 < n <= 1024 * 1024
            if not self.buf:
                return b""
            out = bytes(self.buf[:n])
            del self.buf[:n]
            return out

        def close(self):
            self.closed = True

    resp = _Resp()

    class _Opener:
        def open(self, req, timeout=None):
            return resp

    monkeypatch.setattr(imagehub, "_AGENT_OPENER", _Opener())
    c = TestClient(imagehub.app)
    r = c.get("/api/servers/srv-b/video/vid_bigvid01.mp4",
              headers={"X-Admin-Token": "adm-video-token"})
    assert r.status_code == 200, r.text
    assert r.content == payload
    assert r.headers.get("content-type", "").startswith("video/mp4")
    assert r.headers.get("cache-control") == "private, no-store"
    assert resp.closed is True


def test_tts_batch_download_no_fixed_byte_limit_defaults():
    assert imagehub._TTS_BATCH_NODE_MAX_BYTES == 0
    assert imagehub._TTS_BATCH_TOTAL_MAX_BYTES == 0
    assert imagehub._TTS_BATCH_MAX_UNCOMPRESSED_BYTES == 0
    b = imagehub._SharedByteBudget(0)
    assert b.charge(10 * 1024 * 1024 * 1024) is True
    b2 = imagehub._SharedByteBudget(5)
    assert b2.charge(4) is True
    assert b2.charge(2) is False


def test_center_streaming_opener_early_upstream_reject():
    """中心真实流式 opener：大文件未发完上游提前 429，不丢响应、不 BrokenPipe。"""
    import http.server
    import threading
    import urllib.error
    import urllib.request

    class _EarlyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            return

        def do_POST(self):
            body = b'{"error":"not_admitted","executed":false}'
            self.close_connection = True
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _EarlyHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    port = srv.server_address[1]
    try:
        class _Body:
            def __init__(self):
                self.left = 64 * 1024 * 1024
                self.read_calls = 0

            def read(self, n=-1):
                self.read_calls += 1
                if self.left <= 0:
                    return b""
                take = min(int(n), self.left, 65536)
                self.left -= take
                return b"x" * take

        body = _Body()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/upload", data=body,
            headers={"Content-Length": str(64 * 1024 * 1024)},
            method="POST")
        try:
            imagehub._forward_streaming_agent_open(req, 5)
        except urllib.error.HTTPError as exc:
            assert exc.code == 429
            assert exc.read() == b'{"error":"not_admitted","executed":false}'
            exc.close()
        else:
            raise AssertionError("early 429 not raised")
        # 早响应后停止继续读取大请求体（不整包发送/不挂死）
        assert body.left > 0
        assert body.read_calls < 64
    finally:
        srv.shutdown()
        srv.server_close()


def _center_unit_request(method, path, query=""):
    from starlette.requests import Request

    scope = {
        "type": "http", "asgi": {"version": "3.0"},
        "http_version": "1.1", "method": method,
        "scheme": "https", "path": path, "raw_path": path.encode(),
        "query_string": (query or "").encode(),
        "headers": [(b"host", b"192.168.0.50:8443")],
        "client": ("127.0.0.1", 12345),
        "server": ("192.168.0.50", 8443),
        "session": {"user": {"id": "1", "username": "alice"}},
    }

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    return Request(scope, receive)


def test_scanner_occurrence_and_invalid_lists_are_bounded():
    import json as _json
    import forward_spool
    from pathlib import Path as _Path
    import tempfile

    tmp = tempfile.mkdtemp(prefix="scan-cap-")
    budget = forward_spool.SpoolBudget(
        memory_budget=4 * forward_spool.MIB,
        disk_budget=0, domain_disk_budget=0, min_free_bytes=0,
        spool_dir=tmp)
    import asyncio

    async def scan(body, ct="application/json"):
        async def gen():
            yield body
        sp = await forward_spool.spool_stream(
            gen(), budget=budget, domain="OCR")
        try:
            return imagehub._forward_scan_body_fields_sync(sp, ct)
        finally:
            sp.close()

    # 重复 locator/model 出现次数超过上限：失败关闭且不无限累积
    huge_models = _json.dumps({"models": ["m"] * 2000}).encode()
    res = asyncio.run(scan(huge_models))
    assert res.get("ok") is False
    assert res.get("error") in ("too_many_fields", "field_too_long")

    # 大量非法类型只保留有限原因，不按出现次数膨胀
    many_invalid = _json.dumps(
        {"x": [{"model": 1} for _ in range(200)]}).encode()
    res2 = asyncio.run(scan(many_invalid))
    assert res2.get("ok") is True
    assert len(res2.get("invalid", {}).get("model", [])) <= 8

    # 正常少量字段仍可扫描
    ok_body = _json.dumps({"model": "mineru", "object_id": "up-1"}).encode()
    res3 = asyncio.run(scan(ok_body))
    assert res3.get("ok") is True
    assert res3["occ"]["model"] == ["mineru"]
    assert res3["occ"]["object_id"] == ["up-1"]


def test_legacy_tts_get_streams_over_8mib(monkeypatch):
    import asyncio

    monkeypatch.setattr(imagehub, "APP_ROLE", "center")
    monkeypatch.setattr(imagehub, "_FORWARD_REQUEST_DROP", frozenset())
    monkeypatch.setattr(
        imagehub, "_forward_live_domain_servers",
        lambda domain, require_capability=False: [
            ("srv-a", {"id": "srv-a", "address": "10.0.0.1"})])
    monkeypatch.setattr(
        imagehub, "_forward_target_base",
        lambda sid, port: ("http://10.0.0.1:5578/agent/proxy/5569", "tok"))
    monkeypatch.setattr(imagehub, "_forward_signed_headers",
                        lambda headers, user, token: dict(headers))
    payload = b"WAVDATA!" * (1024 * 1024 * 12 // 8)  # 12MiB

    class _Resp:
        status = 200
        headers = {"Content-Type": "audio/wav"}

        def __init__(self):
            self.buf = bytearray(payload)
            self.closed = False

        def read(self, n=-1):
            assert isinstance(n, int) and 0 < n <= 1024 * 1024
            if not self.buf:
                return b""
            out = bytes(self.buf[:n])
            del self.buf[:n]
            return out

        def close(self):
            self.closed = True

    resp = _Resp()

    class _Opener:
        def open(self, req, timeout=None):
            return resp

    monkeypatch.setattr(imagehub, "_AGENT_OPENER", _Opener())
    req = _center_unit_request("GET", "/api/tts/audio/legacy.wav")
    plan = asyncio.run(imagehub._forward_tts_legacy_fanout(
        req, "/api/tts/audio/legacy.wav", "GET"))
    out = plan["response"]
    chunks = []

    async def collect():
        async for c in out.body_iterator:
            chunks.append(c)

    asyncio.run(collect())
    assert b"".join(chunks) == payload
    assert out.media_type == "audio/wav"
    assert resp.closed is True


def test_center_streaming_opener_normal_file_upload_and_response():
    import http.server
    import json as _json
    import threading
    import urllib.request

    got = {"len": 0}

    class _H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            left = n
            while left > 0:
                c = self.rfile.read(min(65536, left))
                if not c:
                    break
                left -= len(c)
                got["len"] += len(c)
            body = _json.dumps({"ok": True, "len": got["len"]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        import io
        payload = b"Z" * (2 * 1024 * 1024)
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/upload",
            data=io.BytesIO(payload),
            headers={"Content-Length": str(len(payload)),
                     "Content-Type": "application/octet-stream"},
            method="POST")
        with imagehub._forward_streaming_agent_open(req, 5) as resp:
            assert resp.status == 200
            data = _json.loads(resp.read())
        assert data == {"ok": True, "len": len(payload)}
        assert got["len"] == len(payload)
    finally:
        srv.shutdown()
        srv.server_close()


def test_forward_body_iterator_detects_short_content_length():
    import asyncio

    class _R:
        status = 200
        headers = {"Content-Type": "application/octet-stream",
                   "Content-Length": "100"}

        def __init__(self):
            self.buf = bytearray(b"x" * 10)

        def read(self, n=-1):
            if not self.buf:
                return b""
            out = bytes(self.buf[:n])
            del self.buf[:n]
            return out

        def close(self):
            pass

    closed = []
    it = imagehub._ForwardBodyIterator(
        _R(), lambda: closed.append(True), 65536, expected_length=100)

    async def run():
        got = 0
        try:
            async for chunk in it:
                got += len(chunk)
        except IOError as exc:
            assert "Content-Length" in str(exc)
            return got
        raise AssertionError("短读未报错")

    assert asyncio.run(run()) == 10
    assert closed
