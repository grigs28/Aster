#!/usr/bin/env python3
"""OCR 域网关（Aster）：对外 5555，内部按中心租约放行并转发 MinerU。

职责：
  1. 接收 PaddleOCR UI 的业务请求（upload_with_progress / task / download_zip）；
  2. cluster 模式下先向中心申请 (server_id, OCR) 租约；没租约就等待（不失败、不加载）；
  3. 拿到租约后通过本机 Agent 调 /control/load，等模型就绪再转发；
  4. 任务空闲（active=0 且 waiting=0 持续 IDLE_GRACE）后释放租约，可选 unload；
  5. local 模式不做租约，仅转发（阶段一灰度/联调用）。

安全：只监听指定地址（默认回环）；不缓存业务内容；不向 MinerU 发送任何中心令牌。
"""
import argparse
import http.client
import json
import os
import signal
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

GATEWAY_VERSION = "0.3.2"


def _env(k, d=""):
    return os.environ.get(k, d).strip()


LISTEN = _env("OCR_GATEWAY_LISTEN", "127.0.0.1:5560")
UPSTREAM = _env("OCR_GATEWAY_UPSTREAM", "http://127.0.0.1:5555").rstrip("/")
MODE = _env("OCR_GATEWAY_MODE", "local").lower()
CENTER = _env("IMAGEHUB_CENTER", "").rstrip("/")
SERVER_ID = _env("IMAGEHUB_NODE_ID", socket.gethostname())
GPU = int(_env("OCR_GATEWAY_GPU", "0"))
DOMAIN = _env("OCR_GATEWAY_DOMAIN", "OCR").upper()
WAIT_S = int(_env("OCR_GATEWAY_WAIT_S", "600"))
LEASE_WAIT_TOTAL = int(_env("OCR_GATEWAY_LEASE_WAIT_S", "600"))
TTL_S = int(_env("OCR_GATEWAY_TTL_S", "900"))
IDLE_GRACE = float(_env("OCR_GATEWAY_IDLE_GRACE", "15"))
MAX_TENURE = float(_env("OCR_GATEWAY_MAX_TENURE_S", "600"))
CLIENT_TIMEOUT = float(_env("OCR_GATEWAY_CLIENT_TIMEOUT", "300"))
UNLOAD_ON_IDLE = _env("OCR_GATEWAY_UNLOAD_ON_IDLE", "1") == "1"
STOP_ON_IDLE = _env("OCR_GATEWAY_STOP_ON_IDLE", "0") == "1"
UNREACHABLE_LIMIT = int(_env("OCR_GATEWAY_UNREACHABLE_LIMIT", "3"))
FORWARD_TIMEOUT = float(_env("OCR_GATEWAY_FORWARD_TIMEOUT", "3600"))
# 多引擎路由：{"路径前缀": {"upstream": "...", "health": "...",
#                          "containers": ["..."], "start_timeout": 600}}
try:
    ROUTES = json.loads(_env("OCR_GATEWAY_ROUTES", "{}") or "{}")
except Exception:
    ROUTES = {}
if not isinstance(ROUTES, dict):
    ROUTES = {}
AGENT_URL = _env("IMAGEHUB_AGENT_URL", "http://127.0.0.1:5578").rstrip("/")
AGENT_TOKEN = _env("IMAGEHUB_AGENT_TOKEN", "")
AGENT_ENV_FILE = _env("OCR_GATEWAY_AGENT_ENV", "/etc/imagehub/agent.env")
CENTER_CA = _env("OCR_GATEWAY_CA", "/etc/imagehub/agent-ca.crt")
PATHS = tuple(p for p in _env(
    "OCR_GATEWAY_PATHS",
    "/api/upload_with_progress,/api/queue/start").split(",") if p)
# PATHS 是“会触发工作”的路径：只有它们才申请租约、按需加载；
# 其它路径（/api/version、/api/tasks、任务轮询、下载、MinerU Web UI）直接转发，
# 不占卡——否则打开页面就会被 2 秒一次的轮询把模型拉起来。
# 注意：MinerU UI 是纯 HTTP 轮询，没有 WebSocket；网关不做 WS 透传。

_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
        "te", "trailers", "transfer-encoding", "upgrade", "host",
        "content-length"}


def _load_agent_token():
    global AGENT_TOKEN
    if AGENT_TOKEN:
        return
    try:
        with open(AGENT_ENV_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("IMAGEHUB_AGENT_TOKEN="):
                    AGENT_TOKEN = line.split("=", 1)[1].strip()
                    return
    except OSError:
        pass


def _split_hostport(s):
    u = urlsplit("//" + s)
    if not u.hostname or not u.port:
        raise ValueError(f"地址必须带端口: {s}")
    return u.hostname, int(u.port)


def _loopback_http_url(url):
    try:
        u = urlsplit(url)
    except Exception:
        return False
    return (u.scheme == "http"
            and (u.hostname or "") in ("127.0.0.1", "::1")
            and bool(u.port))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _center_opener():
    if CENTER.startswith("https://"):
        ctx = ssl.create_default_context(cafile=CENTER_CA)
        return urllib.request.build_opener(
            _NoRedirect, urllib.request.HTTPSHandler(context=ctx))
    if not (CENTER.startswith("http://127.0.0.1")
            or CENTER.startswith("http://localhost")):
        raise ValueError("中心必须使用 HTTPS（仅本机测试允许 http://127.0.0.1）")
    return urllib.request.build_opener(_NoRedirect)


def _center_post(path, payload, timeout=WAIT_S + 30):
    req = urllib.request.Request(
        CENTER + path, data=json.dumps(payload).encode(),
        method="POST",
        headers={"X-Agent-Token": AGENT_TOKEN,
                 "Content-Type": "application/json",
                 "Accept": "application/json"})
    with _center_opener().open(req, timeout=timeout) as r:
        return json.loads(r.read(1024 * 1024).decode())


def _agent_exec(op, timeout=30, **extra):
    payload = {"op": op}
    payload.update(extra)
    req = urllib.request.Request(
        AGENT_URL + "/agent/exec",
        data=json.dumps(payload).encode(), method="POST",
        headers={"X-Agent-Token": AGENT_TOKEN,
                 "Content-Type": "application/json"})
    try:
        with urllib.request.build_opener(_NoRedirect).open(
                req, timeout=timeout) as r:
            d = json.loads(r.read(1024 * 1024).decode())
    except Exception:
        return {"ok": False, "error": "agent_unreachable"}
    return d if isinstance(d, dict) else {"ok": False, "error": "bad_agent"}


def _route_cfg(path):
    """最长前缀匹配；没有匹配返回 None（走默认 upstream）。"""
    best_key, best = None, None
    for k, v in ROUTES.items():
        if path.startswith(k) and isinstance(v, dict) \
                and (best_key is None or len(k) > len(best_key)):
            best_key, best = k, v
    return best


def _http_ok(url, timeout=5.0):
    if not url:
        return False
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return 200 <= int(r.status) < 400
    except Exception:
        return False


def _docker_op(action, name):
    return _agent_exec("docker." + action, name=name, timeout=180)


def _engine_ready(cfg):
    urls = []
    if cfg.get("health"):
        urls.append(cfg["health"])
    urls.extend(cfg.get("health_extra") or [])
    return all(_http_ok(u) for u in urls) if urls else True


def _ensure_engine(cfg):
    """引擎就绪：health 全通就直接用；否则按顺序起容器并等 health。"""
    if _engine_ready(cfg):
        return True, {"ok": True, "engine": "ready"}
    for name in cfg.get("containers") or []:
        _docker_op("start", name)
    deadline = time.time() + float(cfg.get("start_timeout") or 600)
    while time.time() < deadline:
        if _engine_ready(cfg):
            _stats["loads"] += 1
            return True, {"ok": True, "engine": "started"}
        time.sleep(2)
    return False, {"ok": False, "error": "engine_unavailable"}


def _stop_engines():
    """空闲让卡：反向顺序停所有路由容器；任一失败返回 False。"""
    ok = True
    for cfg in ROUTES.values():
        if not isinstance(cfg, dict):
            continue
        for name in reversed(cfg.get("containers") or []):
            r = _docker_op("stop", name)
            print(f"stop {name}: {r}", flush=True)
            if not r.get("ok"):
                ok = False
    return ok


_lease_lock = threading.Lock()
_lease = {"id": "", "epoch": 0, "expires": 0.0}
_lease_state = {"unloading": False}
_serving = 0                 # 已拿到租约、正在加载/转发/读上传体的请求数
_serving_since = 0.0         # 最早的 serving 请求开始时间（用于卡死判定）
_unreachable = 0             # 引擎控制面连续不可达次数（用于释放僵尸租约）
_stats = {"acquired": 0, "released": 0, "timeouts": 0, "loads": 0,
          "stalled": 0}


def _serving_enter():
    global _serving, _serving_since
    with _lease_lock:
        if _serving == 0:
            _serving_since = time.time()
        _serving += 1


def _serving_exit():
    global _serving, _serving_since
    with _lease_lock:
        _serving = max(0, _serving - 1)
        if _serving == 0:
            _serving_since = 0.0


def _lease_valid():
    return bool(_lease["id"]) and time.time() < _lease["expires"]


def _lease_acquire():
    """cluster 模式下申请租约；总等待 LEASE_WAIT_TOTAL，内部按 600s 续等。"""
    if MODE != "cluster":
        return True
    with _lease_lock:
        if _lease_valid():
            return True
    deadline = time.time() + max(0, LEASE_WAIT_TOTAL)
    while True:
        chunk = max(1, min(600, int(deadline - time.time()) or 1))
        try:
            d = _center_post("/api/cluster/lease/acquire", {
                "domain": DOMAIN,
                "gpus": [GPU],
                "workers": 1,
                "ttl_s": TTL_S,
                "wait_s": chunk,
            }, timeout=chunk + 30)
        except urllib.error.HTTPError as e:
            if int(e.code) == 504:
                if time.time() >= deadline:
                    _stats["timeouts"] += 1
                    return False
                continue
            raise
        _lease.update(id=str(d.get("lease_id") or ""),
                      epoch=int(d.get("epoch") or 0),
                      expires=float(d.get("expires_at") or
                                    (time.time() + TTL_S)))
        _stats["acquired"] += 1
        return bool(_lease["id"])


def _lease_release():
    with _lease_lock:
        lid, epoch = _lease["id"], _lease["epoch"]
        _lease.update(id="", epoch=0, expires=0.0)
    if MODE != "cluster" or not lid:
        return
    try:
        _center_post("/api/cluster/lease/release",
                     {"lease_id": lid, "epoch": epoch, "domain": DOMAIN},
                     timeout=15)
        _stats["released"] += 1
    except Exception:
        pass


def _lease_renew():
    """向中心续期；只有中心确认成功才延长本地有效期（fail-closed）。"""
    with _lease_lock:
        lid, epoch = _lease["id"], _lease["epoch"]
    if not lid:
        return False
    try:
        d = _center_post("/api/cluster/lease/renew",
                         {"lease_id": lid, "epoch": epoch, "domain": DOMAIN,
                          "ttl_s": TTL_S}, timeout=15)
    except Exception:
        return False
    exp = float(d.get("expires_at") or (time.time() + TTL_S))
    with _lease_lock:
        if _lease["id"] == lid and int(_lease["epoch"]) == int(epoch):
            _lease["expires"] = exp
    return True


def _ensure_loaded():
    st = _agent_exec("ocr.status", timeout=10)
    if st.get("ok") and st.get("model_loaded"):
        return True, st
    r = _agent_exec("ocr.load", timeout=200)
    if r.get("ok"):
        _stats["loads"] += 1
        return True, r
    return False, r


def _wait_not_unloading(timeout=60.0):
    end = time.time() + timeout
    while time.time() < end:
        with _lease_lock:
            if not _lease_state["unloading"]:
                return True
        time.sleep(0.2)
    return False


def _idle_monitor():
    """租约持有期间：续约；真正空闲后释放；控制面连续不可达时释放僵尸租约。"""
    global _unreachable
    idle_since = None
    renewed_at = time.time()
    while True:
        time.sleep(5)
        with _lease_lock:
            held = bool(_lease["id"])
            serving = _serving
            since = _serving_since
        if not held:
            idle_since = None
            continue
        # 续期与在途无关：长请求/长下载也要保持租约；失败不延长本地有效期
        if time.time() - renewed_at > max(30, TTL_S // 3):
            if _lease_renew():
                renewed_at = time.time()
        # serving 超过 MAX_TENURE 视为卡死（例如客户端只发一半请求体）：
        # 继续往下走空闲判断，MinerU 真忙（active>0）时不会卸，真闲才卸。
        stalled = bool(serving) and since > 0 and \
            time.time() - since > MAX_TENURE
        if serving and not stalled:
            idle_since = None
            continue
        if stalled:
            _stats["stalled"] += 1
        if ROUTES:
            # PaddleOCR 模式：PaddleX 没有 active 计数，服务请求是同步的，
            # 以上面的 serving 计数为准；停止/启动由容器控制。
            busy = False
        else:
            st = _agent_exec("ocr.status", timeout=10)
            err = str(st.get("error") or "")
            if not st.get("ok") and err in ("control_unreachable",
                                            "agent_unreachable"):
                _unreachable += 1
                if _unreachable >= UNREACHABLE_LIMIT:
                    print(f"engine unreachable x{_unreachable}, release lease "
                          f"{_lease['id']}", flush=True)
                    _lease_release()
                    _unreachable = 0
                    idle_since = None
                    continue
                busy = True
            else:
                _unreachable = 0
                busy = (not st.get("ok")
                        or int(st.get("active_requests") or 0) > 0
                        or int(st.get("waiting_requests") or 0) > 0)
        if busy:
            idle_since = None
        else:
            idle_since = idle_since or time.time()
        if idle_since and time.time() - idle_since >= IDLE_GRACE:
            print(f"idle -> stop/release lease={_lease['id']} serving={_serving}",
                  flush=True)
            with _lease_lock:
                if (_serving and not stalled) or not _lease["id"]:
                    idle_since = None
                    continue
                _lease_state["unloading"] = True
            try:
                if STOP_ON_IDLE:
                    if not _stop_engines():
                        continue          # 没停掉就不放卡，下一轮再试
                elif UNLOAD_ON_IDLE:
                    r = _agent_exec("ocr.unload", timeout=90)
                    if not r.get("ok"):
                        continue          # 没卸掉就不放卡，下一轮再试
                _lease_release()
                idle_since = None
            finally:
                with _lease_lock:
                    _lease_state["unloading"] = False


def _gated(path):
    """只有白名单路径需要租约/加载；其余路径（Web UI/静态资源）直接转发。"""
    return any(path.startswith(p) for p in PATHS)


def _norm_path(raw):
    """规范化请求路径；无法安全规范化时返回 None（fail-closed）。

    与上游保持同一语义：百分号解码、折叠 . 与 ..、合并重复斜杠。
    网关用规范化后的路径做门控并转发，避免 `%2e%2e`、`//`、`..` 绕过门控。
    """
    from urllib.parse import unquote
    try:
        p = unquote(raw)
    except Exception:
        return None
    if not p.startswith("/") or "\x00" in p or "\\" in p:
        return None
    parts = []
    for seg in p.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            if not parts:
                return None
            parts.pop()
            continue
        parts.append(seg)
    return "/" + "/".join(parts)


def _json_error(handler, code, err):
    body = json.dumps({"ok": False, "error": err}).encode()
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "AsterOcrGateway/" + GATEWAY_VERSION
    timeout = CLIENT_TIMEOUT       # 客户端空闲读写超时，防止半截请求长期占租约

    def log_message(self, format, *args):
        pass

    def _drain_body(self, limit=512 * 1024 * 1024):
        """出错返回前把请求体读掉，避免客户端半截上传卡住。"""
        cl = self.headers.get("Content-Length")
        if cl is None:
            self.close_connection = True
            return
        try:
            remaining = int(cl)
        except ValueError:
            self.close_connection = True
            return
        if remaining <= 0:
            return
        if remaining > limit:
            self.close_connection = True
            return
        try:
            while remaining > 0:
                chunk = self.rfile.read(min(262144, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
        except Exception:
            self.close_connection = True

    def _fail(self, code, err):
        self._drain_body()
        _json_error(self, code, err)

    def do_GET(self):
        self._handle()

    def do_POST(self):
        self._handle()

    def do_PUT(self):
        self._handle()

    def do_DELETE(self):
        self._handle()

    def do_HEAD(self):
        self._handle()

    def _handle(self):
        raw = self.path.split("?", 1)[0]
        norm = _norm_path(raw)
        if not norm:
            self._fail(400, "bad_path")
            return
        if norm != raw:
            # 用规范化路径转发，保证“门控看到的路径”与上游执行的是同一个
            self.path = norm + self.path[len(raw):]
        if norm == "/health":
            body = json.dumps({"ok": True, "gateway": GATEWAY_VERSION,
                               "domain": DOMAIN,
                               "lease": bool(_lease["id"]),
                               "serving": _serving,
                               "stats": dict(_stats)}).encode()
            self.send_response(200)
            self.send_header("Content-Type",
                             "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        cfg = _route_cfg(norm)
        if cfg is not None:
            # 命中路由 = 一定会触发引擎工作：必须走租约（与 PATHS 无关）
            if MODE == "cluster":
                self._serve_cluster(cfg)
            else:
                self._forward(cfg.get("upstream"))
            return
        if ROUTES and MODE == "cluster":
            # 路由模式（PaddleOCR 网关）：未知路径 fail-closed，不兜底到 GPU 上游
            self._fail(404, "not_found")
            return
        if _gated(norm) and MODE == "cluster":
            self._serve_cluster(None)
            return
        self._forward(None)

    def _serve_cluster(self, cfg=None):
        try:
            if not _lease_acquire():
                self._fail(504, "queue_timeout")
                return
        except Exception:
            self._fail(503, "lease_unavailable")
            return
        if not _wait_not_unloading():
            self._fail(503, "busy")
            return
        # 等待 unload 期间 monitor 可能已释放租约：再确认/重新申请一次
        try:
            if not _lease_acquire():
                self._fail(504, "queue_timeout")
                return
        except Exception:
            self._fail(503, "lease_unavailable")
            return
        with _lease_lock:
            valid = _lease_valid()
        if not valid:
            self._fail(503, "lease_lost")
            return
        _serving_enter()
        try:
            if cfg is None:
                ok, r = _ensure_loaded()
            else:
                ok, r = _ensure_engine(cfg)
            if not ok:
                self._fail(503, str(r.get("error") or "load_failed"))
                return
            # 加载期间租约可能过期/被回收：转发前再确认一次
            with _lease_lock:
                valid = _lease_valid()
            if not valid:
                self._fail(503, "lease_lost")
                return
            self._forward(cfg.get("upstream") if cfg else None)
        finally:
            _serving_exit()

    def _forward(self, upstream=None):
        u = urlsplit(upstream or UPSTREAM)
        host = u.hostname or ""
        if not host:
            self._fail(502, "upstream_unreachable")
            return
        conn = http.client.HTTPConnection(host, u.port or 80,
                                          timeout=FORWARD_TIMEOUT)
        cl = self.headers.get("Content-Length")
        if cl is None and self.command in ("POST", "PUT", "PATCH"):
            self._fail(411, "length_required")
            return
        try:
            conn.putrequest(self.command, self.path, skip_host=True,
                            skip_accept_encoding=True)
            conn.putheader("Host", host)
            for k, v in self.headers.items():
                if k.lower() not in _HOP:
                    conn.putheader(k, v)
            if cl is not None:
                conn.putheader("Content-Length", cl)
            conn.endheaders()
            if cl is not None:
                remaining = int(cl)
                while remaining > 0:
                    chunk = self.rfile.read(min(262144, remaining))
                    if not chunk:
                        break
                    conn.send(chunk)
                    remaining -= len(chunk)
            resp = conn.getresponse()
        except Exception:
            conn.close()
            self._fail(502, "upstream_unreachable")
            return
        try:
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in _HOP:
                    self.send_header(k, v)
            length = resp.getheader("Content-Length")
            if length is not None:
                # _HOP 过滤掉了上游 Content-Length，这里必须补回，否则响应无分帧
                self.send_header("Content-Length", length)
            elif self.command != "HEAD":
                self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            if self.command == "HEAD":
                return
            if length is None:
                while True:
                    chunk = resp.read(262144)
                    if not chunk:
                        break
                    self.wfile.write(b"%X\r\n" % len(chunk))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
            else:
                while True:
                    chunk = resp.read(262144)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            conn.close()


def main():
    global LISTEN, UPSTREAM, MODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", default=LISTEN)
    ap.add_argument("--upstream", default=UPSTREAM)
    ap.add_argument("--mode", default=MODE, choices=("local", "cluster"))
    a = ap.parse_args()
    LISTEN, UPSTREAM, MODE = a.listen, a.upstream.rstrip("/"), a.mode
    host, port = _split_hostport(LISTEN)
    u = urlsplit(UPSTREAM)
    if u.scheme != "http" or not u.hostname:
        print(f"拒绝启动：上游必须是 http 地址，当前 {UPSTREAM!r}", flush=True)
        sys.exit(2)
    _load_agent_token()
    if MODE == "cluster":
        if not CENTER or not AGENT_TOKEN:
            print("拒绝启动：cluster 模式需要 IMAGEHUB_CENTER 和 Agent 令牌",
                  flush=True)
            sys.exit(2)
    if MODE not in ("local", "cluster"):
        print(f"拒绝启动：未知模式 {MODE!r}", flush=True)
        sys.exit(2)
    for key, cfg in ROUTES.items():
        if not isinstance(cfg, dict) or not _loopback_http_url(
                str(cfg.get("upstream") or "")):
            print(f"拒绝启动：路由 {key} 的 upstream 必须是回环 http 地址",
                  flush=True)
            sys.exit(2)
        for hu in [cfg.get("health") or ""] + list(cfg.get("health_extra") or []):
            if hu and not _loopback_http_url(hu):
                print(f"拒绝启动：路由 {key} 的 health 必须是回环 http 地址",
                      flush=True)
                sys.exit(2)

    def _stop(signum, frame):
        _lease_release()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    threading.Thread(target=_idle_monitor, daemon=True,
                     name="ocr-idle").start()
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    print(f"ocr-gateway listening on {host}:{port} -> {UPSTREAM} "
          f"mode={MODE} server={SERVER_ID} gpu={GPU}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
