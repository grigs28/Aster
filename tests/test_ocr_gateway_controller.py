"""ocr_gateway 控制器模式（§18）mock 测试。

用假控制器 + 假上游起一个真实网关子进程，验证：
ensure/touch(start/heartbeat/end) 顺序、ensure 503/504 映射、start 失败不转发、
health 白名单聚合（不泄漏内部 request_id）、控制器模式未知路径 404。
"""
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from unittest import mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import ocr_gateway as gateway

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GATEWAY = os.path.join(ROOT, "ocr_gateway.py")
TOKEN = "c" * 32

STATE = {"ensure": [], "touch": [], "times": [], "fail": False,
         "start_fail": False, "hits": 0, "bare": False, "nosignal": False,
         "ensure_delay": 0.0, "up_delay": 0.0}


class Ctrl(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _j(self, code, obj, raw=None):
        b = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            if STATE["nosignal"]:
                # 真实控制器的 /health 形态：无 ok 字段，引擎用 loaded
                self._j(200, {"state": "idle", "enabled": True,
                              "dry_run": True, "takeover": False,
                              "write_operations_available": False,
                              "engines": {
                                  "vl": {"loaded": True, "inflight": 0},
                                  "v6": {"loaded": False, "inflight": 0}}})
                return
            self._j(200, {"ok": True, "state": "idle",
                          "request_id": "secret-internal-id",
                          "engines": {
                              "vl": {"ready": False, "state": "stopped",
                                     "request_id": "secret"},
                              "v6": {"ready": True, "state": "ready"}}})
        else:
            self._j(404, {})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        if self.headers.get("X-Controller-Token") != TOKEN:
            self._j(401, {"error": "unauthorized"})
            return
        if self.path == "/ensure":
            STATE["ensure"].append(req)
            if STATE["ensure_delay"]:
                time.sleep(STATE["ensure_delay"])
            if STATE["fail"] == "503":
                self._j(503, {"ok": False, "error": "lease_unavailable"})
                return
            if STATE["fail"] == "504":
                self._j(504, {"ok": False, "error": "lease_wait_timeout"})
                return
            if STATE["fail"] == "504raw":
                self._j(504, None, raw=b"busy")
                return
            if STATE["bare"]:
                # 真实控制器 200 响应体不带 ok：2xx 本身即成功
                self._j(200, {"engine": req.get("engine")})
                return
            self._j(200, {"ok": True})
        elif self.path == "/touch":
            STATE["touch"].append(req)
            STATE["times"].append((time.time(), req.get("phase"),
                                   req.get("request_id")))
            if STATE["start_fail"] and req.get("phase") == "start":
                self._j(503, {"ok": False, "error": "activity_register_failed"})
                return
            self._j(200, {"ok": True})
        else:
            self._j(404, {})


class Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(n)
        if "slow" in self.path:
            time.sleep(12)
        elif "hold" in self.path and STATE["up_delay"]:
            time.sleep(STATE["up_delay"])
        STATE["hits"] += 1
        b = json.dumps({"up": self.path}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


def _serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _run_gateway(env_extra, port):
    env = dict(os.environ)
    env.update({
        "OCR_GATEWAY_MODE": "cluster",
        "OCR_GATEWAY_PATHS": "/layout-parsing,/ocr",
        # 测试用假控制器就是当前用户起的，属主校验按当前 uid
        "OCR_GATEWAY_CONTROLLER_UID": str(os.getuid()),
        "OCR_GATEWAY_CONTROLLER_TOKEN_FILE": os.path.join(
            os.path.dirname(__file__), "_ctl.token"),
    })
    env.update(env_extra)
    return subprocess.Popen(
        [sys.executable, "-I", GATEWAY, "--listen", f"127.0.0.1:{port}",
         "--mode", "cluster"],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _call(port, path, data=b"x"):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=data, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=40) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def _wait_end(rid, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        if any(t.get("request_id") == rid and t.get("phase") == "end"
               for t in STATE["touch"]):
            return True
        time.sleep(0.2)
    return False


@pytest.fixture(scope="module")
def setup():
    token_file = os.path.join(os.path.dirname(__file__), "_ctl.token")
    with open(token_file, "w", encoding="utf-8") as f:
        f.write(TOKEN)
    ctrl, up = _serve(Ctrl), _serve(Upstream)
    port = _free_port()
    routes = {"/layout-parsing": {"upstream": f"http://127.0.0.1:{up.server_port}"},
              "/ocr": {"upstream": f"http://127.0.0.1:{up.server_port}"}}
    proc = _run_gateway({
        "OCR_GATEWAY_ROUTES": json.dumps(routes),
        "OCR_GATEWAY_CONTROLLER_URL": f"http://127.0.0.1:{ctrl.server_port}",
        "OCR_GATEWAY_CONTROLLER_WAIT_S": "5",
    }, port)
    time.sleep(1)
    try:
        yield port, ctrl, up
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        ctrl.shutdown()
        up.shutdown()
        for p in (token_file,):
            try:
                os.remove(p)
            except OSError:
                pass


def test_health_whitelist(setup):
    port, _ctrl, _up = setup
    h = json.loads(urllib.request.urlopen(
        f"http://127.0.0.1:{port}/health", timeout=10).read())
    assert h["lifecycle_owner"] == "paddleocr-controller"
    assert h["lease_management"] is False
    assert h["container_management"] is False
    assert h["controller"] == {"ok": True, "state": "idle"}
    assert h["engines"]["v6"]["ready"] is True
    assert h["engines_state"] == "known"
    assert type(h["serving"]) is int and h["serving"] >= 0
    assert type(h["waiting"]) is int and h["waiting"] >= 0
    assert "serving" not in h["controller"]
    assert "waiting" not in h["controller"]
    assert "request_id" not in json.dumps(h)
    assert "secret-internal-id" not in json.dumps(h)


def test_controller_flow_and_end_order(setup):
    port, _ctrl, _up = setup
    STATE["touch"].clear()
    STATE["times"].clear()
    st, body = _call(port, "/layout-parsing")
    assert st == 200 and "layout-parsing" in body
    rid = STATE["ensure"][-1]["request_id"]
    assert STATE["ensure"][-1]["engine"] == "vl"
    assert _wait_end(rid)

    STATE["touch"].clear()
    STATE["times"].clear()
    st, _ = _call(port, "/ocr/slow")
    assert st == 200
    rid = STATE["ensure"][-1]["request_id"]
    assert _wait_end(rid)
    mine = [(t, ph) for t, ph, r in STATE["times"] if r == rid]
    phases = [ph for _, ph in mine]
    assert phases[0] == "start" and phases[-1] == "end"
    assert phases.count("heartbeat") >= 1
    hb_t = [t for t, ph in mine if ph == "heartbeat"]
    end_t = [t for t, ph in mine if ph == "end"]
    assert max(hb_t) <= end_t[0]


def test_bare_2xx_success_and_loaded_engine_fields(setup):
    """真实控制器形态：200 无 ok 字段视为成功；引擎用 loaded 映射 ready。"""
    port, _ctrl, _up = setup
    STATE["bare"] = True
    STATE["nosignal"] = True
    try:
        st, _body = _call(port, "/layout-parsing")
        assert st == 200
        h = json.loads(urllib.request.urlopen(
            f"http://127.0.0.1:{port}/health", timeout=10).read())
    finally:
        STATE["bare"] = False
        STATE["nosignal"] = False
    assert h["controller"]["ok"] is True
    assert h["controller"]["state"] == "idle"
    # /health 免鉴权：控制面状态不得透出（只允许带 token 的 /status）
    assert "dry_run" not in h["controller"]
    assert "takeover" not in h["controller"]
    assert "enabled" not in h["controller"]
    assert "write_operations_available" not in h["controller"]
    assert h["engines"]["vl"] == {"ready": True, "state": "ready"}
    assert h["engines"]["v6"] == {"ready": False, "state": "stopped"}
    assert h["engines_state"] == "known"
    assert type(h["serving"]) is int and h["serving"] >= 0
    assert type(h["waiting"]) is int and h["waiting"] >= 0


def _get_health(port):
    return json.loads(urllib.request.urlopen(
        f"http://127.0.0.1:{port}/health", timeout=10).read())


def _wait_health(port, pred, timeout=10):
    end = time.time() + timeout
    last = None
    while time.time() < end:
        last = _get_health(port)
        if pred(last):
            return last
        time.sleep(0.05)
    raise AssertionError(f"health condition not met, last={last}")


def test_waiting_oldest_tracks_remaining_waiter_after_first_leaves():
    with gateway._lease_lock:
        old_state = (gateway._waiting, gateway._waiting_since,
                     dict(gateway._waiting_times))
        gateway._waiting = 0
        gateway._waiting_since = 0.0
        gateway._waiting_times = {}
    try:
        with mock.patch.object(gateway.time, "monotonic",
                               side_effect=[0.0, 10.0, 30.0]):
            first = gateway._waiting_enter()
            second = gateway._waiting_enter()
            gateway._waiting_exit(first)
            snapshot = gateway._serving_waiting_snapshot()
        assert snapshot == (0, 1, 20.0)
    finally:
        with gateway._lease_lock:
            gateway._waiting, gateway._waiting_since = old_state[:2]
            gateway._waiting_times = old_state[2]


def test_health_counts_waiting_then_serving_and_releases(setup):
    port, _ctrl, _up = setup
    assert _get_health(port)["serving"] == 0
    assert _get_health(port)["waiting"] == 0
    assert _get_health(port)["oldest_wait_s"] == 0.0
    STATE["ensure_delay"] = 1.5
    STATE["up_delay"] = 1.5
    result = []

    def _call_thread():
        result.append(_call(port, "/ocr/hold"))

    try:
        th = threading.Thread(target=_call_thread)
        th.start()
        h = _wait_health(port, lambda x: x["waiting"] >= 1)
        assert h["serving"] == 0
        assert h["oldest_wait_s"] > 0
        assert h["controller"]["ok"] is True
        # ensure 等待期间只计 waiting；接单后 waiting 退出、serving 计入
        h = _wait_health(port, lambda x: x["serving"] >= 1)
        assert h["waiting"] == 0
        assert h["oldest_wait_s"] == 0.0
        th.join(timeout=30)
        assert result == [(200, '{"up": "/ocr/hold"}')]
    finally:
        STATE["ensure_delay"] = 0.0
        STATE["up_delay"] = 0.0
    _wait_health(port, lambda x: x["serving"] == 0 and x["waiting"] == 0)
    # 失败路径（ensure 503）同样不泄漏计数
    STATE["fail"] = "503"
    try:
        st, _ = _call(port, "/layout-parsing")
    finally:
        STATE["fail"] = False
    assert st == 503
    _wait_health(port, lambda x: x["serving"] == 0 and x["waiting"] == 0)


def test_health_with_unreachable_controller_still_reports_counts():
    ctrl, up = _serve(Ctrl), _serve(Upstream)
    dead_port = _free_port()
    port = _free_port()
    token_file = os.path.join(os.path.dirname(__file__), "_ctl_dead.token")
    with open(token_file, "w", encoding="utf-8") as f:
        f.write(TOKEN)
    routes = {"/layout-parsing": {
        "upstream": f"http://127.0.0.1:{up.server_port}"}}
    proc = _run_gateway({
        "OCR_GATEWAY_ROUTES": json.dumps(routes),
        "OCR_GATEWAY_CONTROLLER_URL": f"http://127.0.0.1:{dead_port}",
        "OCR_GATEWAY_CONTROLLER_TOKEN_FILE": token_file,
        "OCR_GATEWAY_CONTROLLER_WAIT_S": "5",
    }, port)
    try:
        time.sleep(1)
        h = _get_health(port)
        assert h["controller"]["ok"] is False
        assert h["engines_state"] == "unknown"
        assert type(h["serving"]) is int and h["serving"] >= 0
        assert type(h["waiting"]) is int and h["waiting"] >= 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        ctrl.shutdown()
        up.shutdown()
        try:
            os.remove(token_file)
        except OSError:
            pass


def test_unknown_path_404_no_upstream(setup):
    port, _ctrl, _up = setup
    hits = STATE["hits"]
    st, _ = _call(port, "/slow/x")
    assert st == 404
    assert STATE["hits"] == hits


@pytest.mark.parametrize("mode,expect", [("503", 503), ("504", 504),
                                          ("504raw", 504)])
def test_ensure_error_mapping(setup, mode, expect):
    port, _ctrl, _up = setup
    STATE["fail"] = mode
    try:
        st, body = _call(port, "/layout-parsing")
    finally:
        STATE["fail"] = False
    assert st == expect
    if mode == "503":
        assert "lease_unavailable" in body


def test_start_failure_fail_closed(setup):
    port, _ctrl, _up = setup
    STATE["start_fail"] = True
    hits = STATE["hits"]
    try:
        st, _ = _call(port, "/layout-parsing")
    finally:
        STATE["start_fail"] = False
    assert st == 503
    assert STATE["hits"] == hits


def test_untrusted_controller_peer_fail_closed():
    """控制器 socket 属主不是预期 uid 时：不发送令牌，503 且不转发。"""
    ctrl, up = _serve(Ctrl), _serve(Upstream)
    port = _free_port()
    routes = {"/layout-parsing": {"upstream": f"http://127.0.0.1:{up.server_port}"}}
    token_file = os.path.join(os.path.dirname(__file__), "_ctl.token")
    with open(token_file, "w", encoding="utf-8") as f:
        f.write(TOKEN)
    proc = _run_gateway({
        "OCR_GATEWAY_ROUTES": json.dumps(routes),
        "OCR_GATEWAY_CONTROLLER_URL": f"http://127.0.0.1:{ctrl.server_port}",
        "OCR_GATEWAY_CONTROLLER_WAIT_S": "5",
        "OCR_GATEWAY_CONTROLLER_UID": str(os.getuid() + 1),
    }, port)
    try:
        time.sleep(1)
        hits = STATE["hits"]
        st, body = _call(port, "/layout-parsing")
        assert st == 503 and "controller_untrusted" in body
        assert STATE["hits"] == hits
        h = json.loads(urllib.request.urlopen(
            f"http://127.0.0.1:{port}/health", timeout=10).read())
        assert h["controller"]["ok"] is False
        assert h["controller"]["error"] == "controller_untrusted"
        assert h["engines_state"] == "unknown"
        assert type(h["serving"]) is int and h["serving"] >= 0
        assert type(h["waiting"]) is int and h["waiting"] >= 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        ctrl.shutdown()
        up.shutdown()
        try:
            os.remove(token_file)
        except OSError:
            pass


def test_reject_bad_controller_url_and_routes():
    ctrl = _serve(Ctrl)
    ctrl_port = ctrl.server_port
    try:
        base = dict(os.environ)
        bad = subprocess.run(
            [sys.executable, "-I", GATEWAY, "--listen", "127.0.0.1:19001",
             "--mode", "cluster"],
            env={**base,
                 "OCR_GATEWAY_CONTROLLER_URL": f"http://u:p@127.0.0.1:{ctrl_port}"},
            capture_output=True, text=True, timeout=15)
        assert bad.returncode == 2
        bad2 = subprocess.run(
            [sys.executable, "-I", GATEWAY, "--listen", "127.0.0.1:19002",
             "--mode", "cluster"],
            env={**base,
                 "OCR_GATEWAY_CONTROLLER_URL": f"http://127.0.0.1:{ctrl_port}",
                 "OCR_GATEWAY_ROUTES": json.dumps(
                     {"/other": {"upstream": "http://127.0.0.1:9"}})},
            capture_output=True, text=True, timeout=15)
        assert bad2.returncode == 2
    finally:
        ctrl.shutdown()
