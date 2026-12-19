"""0.40.23 大文件改造：Agent 代理无固定大小上限、请求/响应分块流式。

覆盖：
- >64MiB 上传不再 413，且上游逐字节收到完整内容；
- 请求分块流式转发（客户端未发完时上游已收到首块，不整包缓冲）；
- 响应流式转发 >512MiB 不截断（以轻量流式 fake 验证无固定上限）；
- 响应无 Content-Length 时按 HTTP/1.1 chunked 正确转发；
- 重定向 3xx 拒绝、剥离客户端敏感头、保留中心受信 X-Aster 头；
- 代理超时独立可配置（默认 86400s）。
"""
import hashlib
import http.client
import json
import os
import socket
import ssl
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import agent


def _free_server(handler_cls):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, srv.server_address[1], t


def _stop_server(srv):
    try:
        srv.shutdown()
    finally:
        srv.server_close()


def _read_request_body(handler):
    te = str(handler.headers.get("Transfer-Encoding") or "")
    if "chunked" in te.lower():
        out = bytearray()
        while True:
            line = handler.rfile.readline(65537)
            if not line:
                break
            size = int(line.strip().split(b";", 1)[0], 16)
            if size == 0:
                while True:
                    tr = handler.rfile.readline(65537)
                    if not tr or tr in (b"\r\n", b"\n"):
                        break
                break
            remain = size
            while remain > 0:
                chunk = handler.rfile.read(min(65536, remain))
                if not chunk:
                    break
                out.extend(chunk)
                remain -= len(chunk)
            handler.rfile.read(2)
        return bytes(out)
    try:
        n = int(handler.headers.get("Content-Length") or 0)
    except ValueError:
        n = 0
    hs = hashlib.sha256()
    total = 0
    while total < n:
        chunk = handler.rfile.read(min(65536, n - total))
        if not chunk:
            break
        hs.update(chunk)
        total += len(chunk)
    return total, hs.hexdigest()


class _UpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _run(self):
        state = self.server.state
        state["headers_seen"] = dict(self.headers.items())
        mode = state.get("mode", "echo")
        if mode == "stream_req":
            # 读到第一块数据即通知测试端（验证 Agent 在请求体未结束时已转发）
            if "first_event" in state:
                # peek 读取首块前先记下，交给 _read_body 边读边通知
                pass
            out = self._read_streaming_body(state)
            state["body"] = out
            state["headers_seen"] = dict(self.headers.items())
            self._send_json({"ok": True, "len": len(out), "body": out.decode()})
            return
        if mode == "short_cl":
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", "100000")
            self.end_headers()
            try:
                self.wfile.write(b"S" * 1000)
                self.wfile.flush()
            except Exception:
                pass
            return
        if mode == "early_reject":
            close = state.get("early_close", True)
            self.close_connection = bool(close)
            body = state.get("early_body", b'{"error":"not_admitted"}')
            self.send_response(int(state.get("early_status", 429)))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if close:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            return
        if mode == "redirect":
            self.send_response(302)
            self.send_header("Location", "http://evil.invalid/x")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if mode == "chunked_resp":
            payload = state.get("payload", b"")
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            step = state.get("step", 1024)
            for i in range(0, len(payload), step):
                part = payload[i:i + step]
                self.wfile.write(
                    (format(len(part), "X") + "\r\n").encode() + part + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
            return
        res = _read_request_body(self)
        if isinstance(res, tuple):
            total, digest = res
            state["body_len"] = total
            state["body_sha256"] = digest
            state["headers_seen"] = dict(self.headers.items())
            self._send_json({"ok": True, "len": total, "sha256": digest})
            return
        state["body"] = res
        state["headers_seen"] = dict(self.headers.items())
        self._send_json({"ok": True, "len": len(res),
                         "body": res.decode("utf-8", "replace")})

    def _read_streaming_body(self, state):
        te = str(self.headers.get("Transfer-Encoding") or "")
        out = bytearray()
        if "chunked" in te.lower():
            while True:
                line = self.rfile.readline(65537)
                if not line:
                    break
                size = int(line.strip().split(b";", 1)[0], 16)
                if size == 0:
                    self.rfile.readline(65537)
                    break
                remain = size
                while remain > 0:
                    chunk = self.rfile.read(min(65536, remain))
                    if not chunk:
                        break
                    out.extend(chunk)
                    remain -= len(chunk)
                    if "first_event" in state:
                        state["first_event"].set()
                self.rfile.read(2)
            return bytes(out)
        n = int(self.headers.get("Content-Length") or 0)
        while len(out) < n:
            chunk = self.rfile.read(min(65536, n - len(out)))
            if not chunk:
                break
            out.extend(chunk)
            if "first_event" in state:
                state["first_event"].set()
        return bytes(out)

    def _send_json(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        self._run()

    def do_GET(self):
        self._run()


def _make_self_signed_cert(tmpdir):
    import datetime
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name).issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("127.0.0.1")]),
            critical=False)
        .sign(key, hashes.SHA256()))
    cert_path = os.path.join(tmpdir, "cert.pem")
    key_path = os.path.join(tmpdir, "key.pem")
    with open(cert_path, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))
    with open(key_path, "wb") as f:
        f.write(key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption()))
    return cert_path, key_path


class _TlsAgentFixture:
    """Agent -> 回环 HTTPS 上游（生产 5569 形态），验证 TLS 早响应探测。"""

    def __init__(self, monkeypatch, upstream_state):
        self.tmpdir = tempfile.TemporaryDirectory(prefix="agent-tls-")
        cert_path, key_path = _make_self_signed_cert(self.tmpdir.name)
        server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server_ctx.load_cert_chain(cert_path, key_path)
        upstream_srv = ThreadingHTTPServer(
            ("127.0.0.1", 0), _UpstreamHandler)
        upstream_srv.state = upstream_state
        upstream_srv.socket = server_ctx.wrap_socket(
            upstream_srv.socket, server_side=True)
        self.upstream = upstream_srv
        self.up_port = upstream_srv.server_address[1]
        self._up_thread = threading.Thread(
            target=upstream_srv.serve_forever, daemon=True)
        self._up_thread.start()
        client_ctx = ssl.create_default_context(cafile=cert_path)
        client_ctx.check_hostname = False
        monkeypatch.setattr(agent, "TOKEN", "agent-test-token")
        monkeypatch.setattr(agent, "NODE_TOKEN", "")
        monkeypatch.setattr(agent, "_proxy_ports", lambda: {self.up_port})
        monkeypatch.setattr(agent, "_proxy_tls_ports", lambda: {self.up_port})
        monkeypatch.setattr(agent, "_proxy_node_ports", lambda: set())
        monkeypatch.setattr(agent, "_tls_context", lambda: client_ctx)
        monkeypatch.setattr(agent, "PROXY_STREAM_TIMEOUT", 20)
        agent_srv, self.agent_port, _ = _free_server(agent.Handler)
        self.agent = agent_srv

    def close(self):
        _stop_server(self.agent)
        _stop_server(self.upstream)
        self.tmpdir.cleanup()


class _AgentFixture:
    def __init__(self, monkeypatch, upstream_state):
        self.monkeypatch = monkeypatch
        self.up_state = upstream_state
        upstream_srv, up_port, _ = _free_server(_UpstreamHandler)
        upstream_srv.state = upstream_state
        self.upstream = upstream_srv
        self.up_port = up_port
        monkeypatch.setattr(agent, "TOKEN", "agent-test-token")
        monkeypatch.setattr(agent, "NODE_TOKEN", "")
        monkeypatch.setattr(agent, "_proxy_ports", lambda: {up_port})
        monkeypatch.setattr(agent, "_proxy_tls_ports", lambda: set())
        monkeypatch.setattr(agent, "_proxy_node_ports", lambda: set())
        monkeypatch.setattr(agent, "PROXY_STREAM_TIMEOUT", 20)
        agent_srv, self.agent_port, _ = _free_server(agent.Handler)
        self.agent = agent_srv

    def close(self):
        _stop_server(self.agent)
        _stop_server(self.upstream)


def _agent_request(agent_port, method, path, *, body_chunks=(), headers=None,
                   timeout=20):
    conn = http.client.HTTPConnection("127.0.0.1", agent_port, timeout=timeout)
    try:
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        conn.putheader("Host", f"127.0.0.1:{agent_port}")
        conn.putheader("X-Agent-Token", "agent-test-token")
        hdrs = dict(headers or {})
        total = sum(len(c) for c in body_chunks)
        if "Content-Length" not in hdrs and "Transfer-Encoding" not in hdrs \
                and (method == "POST" and total > 0):
            hdrs["Content-Length"] = str(total)
        for k, v in hdrs.items():
            conn.putheader(k, v)
        conn.endheaders()
        for chunk in body_chunks:
            conn.send(chunk)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, dict(resp.getheaders()), data
    finally:
        conn.close()


def test_agent_proxy_large_upload_over_64mib(monkeypatch):
    up = {"mode": "echo"}
    fx = _AgentFixture(monkeypatch, up)
    try:
        # 66MiB > 旧 64MiB 上限；分块发送避免测试端一次性持有整包
        chunk = b"x" * (1024 * 1024)
        expected_hash = hashlib.sha256()
        for _ in range(66):
            expected_hash.update(chunk)
        status, _h, data = _agent_request(
            fx.agent_port, "POST",
            f"/agent/proxy/{fx.up_port}/upload",
            body_chunks=[chunk] * 66,
            headers={"Content-Type": "application/octet-stream"},
            timeout=60)
        assert status == 200, (status, data[:200])
        body = json.loads(data)
        assert body["len"] == 66 * 1024 * 1024
        assert body["sha256"] == expected_hash.hexdigest()
        assert up["body_len"] == 66 * 1024 * 1024
    finally:
        fx.close()


def test_agent_proxy_streams_request_before_client_finishes(monkeypatch):
    first = threading.Event()
    up = {"mode": "stream_req", "first_event": first}
    fx = _AgentFixture(monkeypatch, up)
    try:
        sock = socket.create_connection(("127.0.0.1", fx.agent_port), timeout=10)
        sock.settimeout(10)
        try:
            head = (
                "POST /agent/proxy/%d/upload HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                "X-Agent-Token: agent-test-token\r\n"
                "Transfer-Encoding: chunked\r\n"
                "Content-Type: application/octet-stream\r\n\r\n"
                % fx.up_port).encode("ascii")
            sock.sendall(head)
            # 只发送第一块，不结束请求；若 Agent 整包缓冲将永远到不了上游
            sock.sendall(b"5\r\nhello\r\n")
            assert first.wait(3.0), "上游在客户端完成请求前未收到首块（非流式）"
            sock.sendall(b"5\r\nworld\r\n0\r\n\r\n")
            buf = bytearray()
            sock.settimeout(5)
            while b"\r\n\r\n" not in buf:
                part = sock.recv(65536)
                if not part:
                    break
                buf.extend(part)
            assert b"200" in bytes(buf.split(b"\r\n", 1)[0])
            # 读取响应体（Content-Length JSON）
            header, _, rest = bytes(buf).partition(b"\r\n\r\n")
            cl = 0
            for line in header.split(b"\r\n")[1:]:
                if line.lower().startswith(b"content-length:"):
                    cl = int(line.split(b":", 1)[1].strip())
            while len(rest) < cl:
                rest += sock.recv(65536)
            payload = json.loads(rest[:cl])
            assert payload["body"] == "helloworld"
            assert up["body"] == b"helloworld"
        finally:
            sock.close()
    finally:
        fx.close()


def test_agent_proxy_chunked_response_streaming_and_headers(monkeypatch):
    payload = b"ZIPSTREAM" * 10000
    up = {"mode": "chunked_resp", "payload": payload, "step": 4096}
    fx = _AgentFixture(monkeypatch, up)
    try:
        status, hdrs, data = _agent_request(
            fx.agent_port, "GET", f"/agent/proxy/{fx.up_port}/download",
            headers={"X-Aster-Placement-Id": "plc_test",
                     "X-Node-Token": "client-forged",
                     "X-Agent-Token": "client-agent-token"})
        assert status == 200
        assert data == payload
        lower = {k.lower(): v for k, v in hdrs.items()}
        assert lower.get("transfer-encoding", "").lower() == "chunked"
        seen = {k.lower(): v for k, v in up["headers_seen"].items()}
        assert seen.get("x-aster-placement-id") == "plc_test"
        assert "x-node-token" not in seen
        # Agent 自身令牌应被剥离，不传给上游
        assert "x-agent-token" not in seen
    finally:
        fx.close()


def test_agent_proxy_strips_headers_forwards_trusted_x_aster(monkeypatch):
    up = {"mode": "echo"}
    fx = _AgentFixture(monkeypatch, up)
    monkeypatch.setattr(agent, "NODE_TOKEN", "node-secret")
    monkeypatch.setattr(agent, "_proxy_node_ports", lambda: {fx.up_port})
    try:
        status, _h, data = _agent_request(
            fx.agent_port, "POST",
            f"/agent/proxy/{fx.up_port}/api/upload_with_progress",
            body_chunks=[b"abc"],
            headers={"X-Aster-Placement-Id": "plc_test",
                     "X-Aster-Gpus": "[0]",
                     "X-Node-Token": "client-forged",
                     "X-TTS-Gateway-Dispatched": "1"})
        assert status == 200, data
        seen = {k.lower(): v for k, v in up["headers_seen"].items()}
        assert seen.get("x-aster-placement-id") == "plc_test"
        assert seen.get("x-aster-gpus") == "[0]"
        assert seen.get("x-node-token") == "node-secret"
        assert "x-agent-token" not in seen
        assert "x-tts-gateway-dispatched" not in seen
    finally:
        fx.close()


def test_agent_proxy_rejects_upstream_redirect(monkeypatch):
    up = {"mode": "redirect"}
    fx = _AgentFixture(monkeypatch, up)
    try:
        status, _h, data = _agent_request(
            fx.agent_port, "GET", f"/agent/proxy/{fx.up_port}/redirect")
        assert status == 502
        assert json.loads(data)["ok"] is False
        assert "重定向" in json.loads(data)["error"]
    finally:
        fx.close()


def test_agent_proxy_response_stream_no_512mib_cap():
    """上游响应体 520MiB 经流式转发完整写出，不因旧 512MiB 上限截断。"""

    class _BigResp:
        def __init__(self, total):
            self.remaining = total
            self.chunk = b"y" * 65536

        def read(self, n):
            if self.remaining <= 0:
                return b""
            take = min(int(n), self.remaining, len(self.chunk))
            self.remaining -= take
            return self.chunk[:take]

    class _Sink:
        def __init__(self):
            self.total = 0

        def __call__(self, chunk):
            self.total += len(chunk)

    total = 520 * 1024 * 1024
    sink = _Sink()
    got = agent._proxy_stream_response_body(_BigResp(total), sink)
    assert got == total
    assert sink.total == total


def test_agent_proxy_timeout_env_default_is_large(monkeypatch):
    # 独立流式超时常量与旧 900s 内部超时分离，默认支持 GB 级长传输
    assert agent.PROXY_TIMEOUT == 900
    assert agent.PROXY_STREAM_TIMEOUT >= 3600


def test_agent_proxy_early_upstream_reject_not_swallowed(monkeypatch):
    """上游不读请求体提前返回 401/413/429/503：Agent 必须原样转发而非 502。"""
    up = {"mode": "early_reject"}
    fx = _AgentFixture(monkeypatch, up)
    body = b"x" * (1024 * 1024)
    try:
        for code, err in ((401, b'{"detail":"auth"}'),
                          (413, b'{"detail":"too_large"}'),
                          (429, b'{"error":"not_admitted","executed":false}'),
                          (503, b'{"error":"not_admitted","executed":false}')):
            up["early_status"] = code
            up["early_body"] = err
            status, _h, data = _agent_request(
                fx.agent_port, "POST",
                f"/agent/proxy/{fx.up_port}/api/upload_with_progress",
                body_chunks=[body],
                headers={"Content-Type": "application/octet-stream"},
                timeout=15)
            assert status == code, (code, status, data[:200])
            assert json.loads(data) == json.loads(err)
    finally:
        fx.close()


def test_agent_proxy_tls_post_body_not_false_early_response(monkeypatch):
    """TLS 上游握手后票证使 select 可读，不得误判早响应而停止发送请求体。"""
    up = {"mode": "echo"}
    fx = _TlsAgentFixture(monkeypatch, up)
    try:
        body = b"v" * (2 * 1024 * 1024)
        t0 = time.monotonic()
        status, _h, data = _agent_request(
            fx.agent_port, "POST",
            f"/agent/proxy/{fx.up_port}/api/internal/tts/voices/import",
            body_chunks=[body],
            headers={"Content-Type": "application/json"},
            timeout=8)
        assert status == 200, (status, data[:200])
        payload = json.loads(data)
        assert payload["len"] == len(body)
        assert time.monotonic() - t0 < 5
    finally:
        fx.close()


def test_agent_proxy_tls_early_reject_preserved(monkeypatch):
    """TLS 上游真正提前返回 429 时，探测到的首字节须回放给解析器并原样转发。"""
    err = b'{"error":"not_admitted","executed":false}'
    up = {"mode": "early_reject", "early_status": 429, "early_body": err}
    fx = _TlsAgentFixture(monkeypatch, up)
    try:
        status, _h, data = _agent_request(
            fx.agent_port, "POST",
            f"/agent/proxy/{fx.up_port}/api/upload_with_progress",
            body_chunks=[b"x" * (512 * 1024)],
            headers={"Content-Type": "application/octet-stream"},
            timeout=8)
        assert status == 429, (status, data[:200])
        assert json.loads(data) == json.loads(err)
    finally:
        fx.close()


def test_agent_proxy_tls_early_reject_keepalive_content_length(monkeypatch):
    """TLS 早响应保持 keep-alive（无 Connection: close）时不得阻塞等待满缓冲。"""
    err = b'{"error":"early_keepalive"}'
    up = {"mode": "early_reject", "early_status": 429, "early_body": err,
          "early_close": False}
    fx = _TlsAgentFixture(monkeypatch, up)
    try:
        t0 = time.monotonic()
        status, _h, data = _agent_request(
            fx.agent_port, "POST",
            f"/agent/proxy/{fx.up_port}/api/upload_with_progress",
            body_chunks=[b"x" * (512 * 1024)],
            headers={"Content-Type": "application/octet-stream"},
            timeout=5)
        assert status == 429, (status, data[:200])
        assert json.loads(data) == json.loads(err)
        assert time.monotonic() - t0 < 3.0
    finally:
        fx.close()


def test_agent_proxy_chunked_response_http11_status_line(monkeypatch):
    payload = b"STREAMDATA" * 1000
    up = {"mode": "chunked_resp", "payload": payload, "step": 1024}
    fx = _AgentFixture(monkeypatch, up)
    try:
        sock = socket.create_connection(("127.0.0.1", fx.agent_port), timeout=10)
        sock.settimeout(10)
        try:
            sock.sendall((
                "GET /agent/proxy/%d/download HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                "X-Agent-Token: agent-test-token\r\n"
                "Connection: close\r\n\r\n" % fx.up_port).encode("ascii"))
            buf = bytearray()
            while b"\r\n\r\n" not in buf:
                part = sock.recv(65536)
                if not part:
                    break
                buf.extend(part)
            head, _, rest = bytes(buf).partition(b"\r\n\r\n")
            first_line = head.split(b"\r\n", 1)[0]
            assert first_line.startswith(b"HTTP/1.1 200"), first_line
            low = head.lower()
            assert b"transfer-encoding: chunked" in low
            while True:
                part = sock.recv(65536)
                if not part:
                    break
                rest += part
        finally:
            sock.close()
    finally:
        fx.close()


def test_agent_proxy_detects_content_length_short_read(monkeypatch):
    up = {"mode": "short_cl"}
    fx = _AgentFixture(monkeypatch, up)
    try:
        t0 = time.monotonic()
        try:
            _agent_request(fx.agent_port, "GET",
                           f"/agent/proxy/{fx.up_port}/short",
                           timeout=5)
        except Exception:
            pass
        else:
            raise AssertionError("Content-Length 短读未报错/未断开")
        assert time.monotonic() - t0 < 4.0
    finally:
        fx.close()


def test_agent_json_error_closes_keepalive_before_unconsumed_body(monkeypatch):
    up = {"mode": "echo"}
    fx = _AgentFixture(monkeypatch, up)
    try:
        sock = socket.create_connection(("127.0.0.1", fx.agent_port), timeout=5)
        sock.settimeout(5)
        try:
            body = b"hello"
            sock.sendall((
                "POST /agent/exec HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                "X-Agent-Token: wrong-token\r\n"
                "Content-Length: %d\r\n\r\n" % len(body)).encode()
                + body)
            buf = bytearray()
            while b"\r\n\r\n" not in buf:
                part = sock.recv(65536)
                if not part:
                    break
                buf.extend(part)
            head, _, rest = bytes(buf).partition(b"\r\n\r\n")
            assert b"401" in head.split(b"\r\n", 1)[0]
            assert b"connection: close" in head.lower()
            # 服务端应关闭连接，不得把残留 hello 拼到下个请求
            while True:
                try:
                    part = sock.recv(65536)
                except (ConnectionResetError, BrokenPipeError):
                    break
                if not part:
                    break
            try:
                sock.sendall(b"GET /agent/health HTTP/1.1\r\n"
                             b"Host: 127.0.0.1\r\n\r\n")
            except (ConnectionResetError, BrokenPipeError, OSError):
                pass
        finally:
            sock.close()
    finally:
        fx.close()
