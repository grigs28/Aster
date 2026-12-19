#!/usr/bin/env python3
"""ImageHub 每机 Agent：只读状态 + 白名单执行。

能力（v0.2.0）：
  GET  /agent/health | /agent/capabilities | /agent/status | /agent/services
  POST /agent/exec   {op, name?, overrides?, paths?, action?}
    op: gpu.list | svc.status | svc.start | svc.stop |
        comfy.status | comfy.start | comfy.stop | comfy.restart |
        docker.ps | path.exists | agent.manifest

安全模型：
  - 所有请求校验 X-Agent-Token / Bearer（常量时间比较）；
  - 只执行 /etc/imagehub/agent_services.json 白名单里的服务名；
  - 不接受任意命令行；环境变量覆盖只允许固定键并做格式校验；
  - 需要 root（systemctl/docker/子进程管理），依赖防火墙只放行中心 IP。
"""
import argparse
import base64
import hashlib
import hmac
import http.client
import io
import json
import os
import re
import select
import socket
import ssl
import stat
import struct
import sys
import tempfile
import threading
import subprocess
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlsplit

AGENT_VERSION = "0.7.5"
SCHEMA_VERSION = 2
TOKEN = os.environ.get("IMAGEHUB_AGENT_TOKEN", "").strip()
NODE_TOKEN = os.environ.get("IMAGEHUB_NODE_TOKEN", "").strip()
AGENT_CENTER = os.environ.get("IMAGEHUB_AGENT_CENTER", "").strip().rstrip("/")
AGENT_CA = os.environ.get("IMAGEHUB_AGENT_CA", "/etc/imagehub/agent-ca.crt")
AUTO_UPDATE = os.environ.get("IMAGEHUB_AGENT_AUTO_UPDATE", "0") == "1"
UPDATE_INTERVAL = int(os.environ.get("IMAGEHUB_AGENT_UPDATE_INTERVAL", "21600"))
MODEL_ROOT = os.environ.get("IMAGEHUB_MODEL_ROOT", "/opt/models")
META_NAME = "aster.model.json"
INCOMING = os.path.join(MODEL_ROOT, ".incoming")
_MODEL_URL_HOSTS = set(h.strip().lower() for h in os.environ.get(
    "IMAGEHUB_MODEL_URL_HOSTS",
    "modelscope.cn,www.modelscope.cn,huggingface.co,cdn-lfs.huggingface.co,"
    "cdn-lfs.hf.co,hf-mirror.com").split(",") if h.strip())
_tickets = {}
_tickets_lock = threading.Lock()
MANAGED_GPUS = os.environ.get("IMAGEHUB_AGENT_GPUS", "0,1")
MANIFEST_PATH = os.environ.get("IMAGEHUB_AGENT_MANIFEST",
                               "/etc/imagehub/agent_services.json")
MANIFEST_TS_PATH = MANIFEST_PATH + ".ts"
# 服务清单决定 Agent（root）执行哪些 cmd，必须与代码更新同等级：离线签名
_MANIFEST_SIG_FIELDS = ("alg", "ts", "sha256", "sig_rsa")
# OCR（MinerU）本地控制口：只允许回环地址（71 的 5556 被 ragflow 占用，用 5557）
OCR_CONTROL_URL = os.environ.get(
    "IMAGEHUB_OCR_CONTROL_URL", "http://127.0.0.1:5557").strip().rstrip("/")
OCR_CONTROL_TOKEN = os.environ.get("MINERU_CONTROL_TOKEN", "").strip()
OCR_CONTROL_MAX_BODY = 1024 * 1024
PID_DIR = os.environ.get("IMAGEHUB_AGENT_PID_DIR", "/run/imagehub-agent")
LOG_DIR = os.environ.get("IMAGEHUB_AGENT_LOG_DIR", "/var/log")
MAX_BODY = 64 * 1024

_DOCKER = "/usr/bin/docker" if os.path.exists("/usr/bin/docker") else "docker"
_SYSTEMCTL = "/usr/bin/systemctl" if os.path.exists("/usr/bin/systemctl") else "systemctl"
_SS = "/usr/bin/ss" if os.path.exists("/usr/bin/ss") else "ss"
_NVIDIA = "/usr/bin/nvidia-smi" if os.path.exists("/usr/bin/nvidia-smi") else "nvidia-smi"

# 只允许探测这些前缀下的路径（存在性 oracle 收敛）
_PATH_PREFIXES = tuple(p for p in os.environ.get(
    "IMAGEHUB_AGENT_PATH_PREFIXES",
    "/opt/models,/opt/ComfyUI,/opt/tela-models,/opt/raylight-models,"
    "/opt/kandinsky6-lite,/opt/sd.cpp,/opt/vLLM/imagehub/output,/var/log"
).split(",") if p)
_EXEC_SEM = threading.Semaphore(3)
# 代理大文件（VID/OCR/PA 等 GB 级上传/下载）：不设固定大小上限，分块流式转发。
# PROXY_TIMEOUT 仍用于模型下载等内部短连接；代理流式转发使用独立可配置超时。
PROXY_TIMEOUT = 900
try:
    PROXY_STREAM_TIMEOUT = max(1, min(7 * 86400, int(os.environ.get(
        "IMAGEHUB_AGENT_PROXY_TIMEOUT", "86400"))))
except (TypeError, ValueError):
    PROXY_STREAM_TIMEOUT = 86400
PROXY_READ_CHUNK = 64 * 1024
ENV_ALLOW = ("CUDA_VISIBLE_DEVICES", "TELA_GPU", "RAYLIGHT_GPUS",
             "ZIMAGE_BALANCED", "QIMAGE_SPLIT", "MOSS_SPLIT", "EDIT_MODE")

_manifest_cache = {"mtime": None, "data": {}}
_svc_locks = {}
_svc_locks_guard = threading.Lock()


def _svc_lock(name):
    with _svc_locks_guard:
        return _svc_locks.setdefault(str(name), threading.Lock())


def _write_pid(name, pid):
    tmp = _pidfile(name) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(str(pid))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, _pidfile(name))


def _gpus():
    try:
        out = subprocess.run(
            [_NVIDIA,
             "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,"
             "temperature.gpu,power.draw,power.limit",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return []
    rows = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            def _num(x, cast=float):
                try:
                    return cast(float(str(x).replace("W", "").strip()))
                except Exception:
                    return None
            rows.append({"index": int(parts[0]), "name": parts[1],
                         "total_mb": int(parts[2]), "used_mb": int(parts[3]),
                         "util": int(parts[4]),
                         "temp": _num(parts[5], int) if len(parts) > 5 else None,
                         "power_draw": _num(parts[6]) if len(parts) > 6 else None,
                         "power_limit": _num(parts[7]) if len(parts) > 7 else None})
        except ValueError:
            continue
    return rows


def _managed():
    out = []
    for x in MANAGED_GPUS.split(","):
        x = x.strip()
        if x:
            try:
                out.append(int(x))
            except ValueError:
                pass
    return out


def _manifest():
    # 清单由 root 安装（0600），读取时再校验属主/普通文件/不可被组写，
    # 防非 root 用户替换后让 Agent 以 root 执行恶意 cmd。
    try:
        st = os.stat(MANIFEST_PATH, follow_symlinks=False)
        if (not stat.S_ISREG(st.st_mode) or st.st_uid != 0
                or (st.st_mode & 0o022)):
            return {}
        mtime = (st.st_mtime, st.st_size, st.st_ino)
    except OSError:
        return {}
    if _manifest_cache["mtime"] != mtime:
        try:
            fd = os.open(MANIFEST_PATH, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, encoding="utf-8") as f:
                data = json.load(f)
            _manifest_cache["data"] = data if isinstance(data, dict) else {}
            _manifest_cache["mtime"] = mtime
        except Exception:
            return {}
    return _manifest_cache["data"]


def _svc(name):
    m = _manifest()
    svc = (m.get("services") or {}).get(str(name))
    if not isinstance(svc, dict):
        raise ValueError(f"未知服务: {name}")
    return m, svc


def _port_open(port):
    try:
        port = int(port)
    except (TypeError, ValueError):
        return False
    if not 0 < port < 65536:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _path_allowed(path):
    try:
        rp = os.path.realpath(path)
    except Exception:
        return False
    for pre in _PATH_PREFIXES:
        pre = pre.rstrip("/")
        if rp == pre or rp.startswith(pre + "/"):
            return True
    return False


def _auth_token(headers):
    tok = (headers.get("X-Agent-Token") or "").strip()
    if tok:
        return tok
    auth = headers.get("Authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirect)


def _tls_context():
    """回环 HTTPS 上游：校验节点证书链（CA 固定），但不要求 127.0.0.1 在 SAN。"""
    ca = os.environ.get("IMAGEHUB_TLS_CERT", "/etc/imagehub/tls/imagehub.crt")
    try:
        ctx = ssl.create_default_context(cafile=ca)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_REQUIRED
        return ctx
    except Exception:
        return None


def _tls_opener():
    ctx = _tls_context()
    if ctx is None:
        return None
    return urllib.request.build_opener(
        _NoRedirect, urllib.request.HTTPSHandler(context=ctx))


def _pids_on_port(port):
    try:
        out = subprocess.run([_SS, "-lptnH", f"sport = :{int(port)}"],
                             capture_output=True, text=True, timeout=5).stdout
        return [int(x) for x in re.findall(r"pid=(\d+)", out)]
    except Exception:
        return []


def _pid_on_port(port):
    pids = _pids_on_port(port)
    return pids[0] if pids else None


def _needle(svc):
    return svc.get("app") or os.path.basename(
        (svc.get("cmd") or [""])[0] or "")


def _port_owned(port, svc):
    needle = _needle(svc)
    return any(_pid_matches(pid, needle) for pid in _pids_on_port(port))


def _pidfile(name):
    return os.path.join(PID_DIR, f"{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}.pid")


def _read_pid(name):
    try:
        with open(_pidfile(name), encoding="utf-8") as f:
            return int(f.read().strip())
    except Exception:
        return None


def _pid_matches(pid, needle):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().decode(errors="ignore").replace("\x00", " ")
    except OSError:
        return False
    return bool(needle and needle in cmd)


def _docker_state(name):
    try:
        out = subprocess.run(
            [_DOCKER, "inspect", "-f", "{{.State.Status}}", name],
            capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "missing"
    except Exception:
        return "unknown"


def _env_ok(key, value):
    v = str(value)
    if key in ("CUDA_VISIBLE_DEVICES", "RAYLIGHT_GPUS"):
        return bool(re.fullmatch(r"[0-9](,[0-9])*", v))
    if key == "TELA_GPU":
        return bool(re.fullmatch(r"[0-9]", v))
    if key in ("ZIMAGE_BALANCED", "QIMAGE_SPLIT", "MOSS_SPLIT"):
        return v in ("0", "1")
    if key == "EDIT_MODE":
        return v in ("split", "offload")
    return False


def _svc_status(name):
    _, svc = _svc(name)
    port = int(svc.get("port") or 0)
    container = svc.get("container") or ""
    status = {
        "name": name, "port": port,
        "listening": _port_open(port) if port else False,
        "pid": _read_pid(name),
        "container": container,
        "container_state": _docker_state(container) if container else "",
    }
    return status


def _svc_start(name, overrides):
    m, svc = _svc(name)
    port = int(svc.get("port") or 0)
    container = svc.get("container") or ""
    app = svc.get("app") or ""
    cmd0 = [str(x) for x in (svc.get("cmd") or [])]
    container_only = bool(container and not cmd0 and not app)
    with _svc_lock(name):
        if port and _port_open(port):
            if container_only and _docker_state(container) == "running":
                return {"started": False, "already_running": True,
                        "container": container, "port": port}
            if not container_only and _port_owned(port, svc):
                return {"started": False, "already_running": True, "port": port}
            if not container_only:
                raise ValueError(f"端口 {port} 被其它服务占用，拒绝启动 {name}")
        env = os.environ.copy()
        for k, v in (svc.get("env") or {}).items():
            env[str(k)] = str(v)
        for k, v in (overrides or {}).items():
            k = str(k)
            if k not in ENV_ALLOW:
                raise ValueError(f"不允许覆盖环境变量: {k}")
            if not _env_ok(k, v):
                raise ValueError(f"环境变量值不合法: {k}={v}")
            env[k] = str(v)
        managed = set(_managed())
        if managed:
            for key in ("CUDA_VISIBLE_DEVICES", "RAYLIGHT_GPUS"):
                val = str(env.get(key) or "")
                nums = {int(x) for x in val.split(",") if x.strip().isdigit()}
                if nums and not nums <= managed:
                    raise ValueError(f"{key} 必须在受管卡 {sorted(managed)} 内")
            tela = str(env.get("TELA_GPU") or "")
            if tela.isdigit() and int(tela) not in managed:
                raise ValueError(f"TELA_GPU 必须在受管卡 {sorted(managed)} 内")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        cmd = cmd0
        if container_only:
            subprocess.run([_DOCKER, "start", container], capture_output=True,
                           text=True, timeout=120)
            t0 = time.time()
            timeout = int(svc.get("timeout") or 300)
            while time.time() - t0 < timeout:
                time.sleep(2)
                if port and _port_open(port):
                    return {"started": True, "container": container,
                            "port": port,
                            "waited_s": round(time.time() - t0, 1)}
                if _docker_state(container) not in ("running", "restarting"):
                    raise RuntimeError(
                        f"容器 {container} 状态 {_docker_state(container)}")
            raise TimeoutError(f"容器 {container} 启动超时")
        if not cmd:
            app = svc.get("app") or ""
            if not app:
                raise ValueError(f"服务 {name} 未配置启动命令")
            py = m.get("python") or "/usr/bin/python3"
            host = "127.0.0.1" if name == "k6" else "0.0.0.0"
            cmd = [py, "-m", "uvicorn", app, "--host", host,
                   "--port", str(port)]
        if name == "h3" and "--backend" in cmd:
            devs = [x for x in env.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
                    if x.strip()]
            spec = ("diffusion=CUDA0,llm=CUDA0,vae=CUDA0" if len(devs) < 2
                    else "diffusion=CUDA0,llm=CUDA1,vae=CUDA1")
            cmd[cmd.index("--backend") + 1] = spec

        os.makedirs(PID_DIR, exist_ok=True)
        os.makedirs(LOG_DIR, exist_ok=True)
        log_path = os.path.join(LOG_DIR, f"imagehub_{name}.log")
        try:
            fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND
                         | os.O_NOFOLLOW, 0o600)
        except OSError as e:
            raise RuntimeError(f"日志不可写（疑似符号链接）: {e}")
        with os.fdopen(fd, "ab", buffering=0) as log:
            p = subprocess.Popen(cmd, cwd=svc.get("cwd") or "/", env=env,
                                 stdout=log, stderr=log,
                                 start_new_session=True)
        _write_pid(name, p.pid)

        def _abort(msg):
            # 子进程是会话首进程（start_new_session=True），组号 == p.pid。
            # 只在进程仍存活时按组号发信号，避免 pid 复用后误杀无关进程组。
            if p.poll() is None:
                try:
                    os.killpg(p.pid, 15)
                except Exception:
                    pass
                try:
                    p.wait(timeout=5)
                except Exception:
                    if p.poll() is None:
                        try:
                            os.killpg(p.pid, 9)
                        except Exception:
                            pass
                        try:
                            p.wait(timeout=3)
                        except Exception:
                            pass
            try:
                os.remove(_pidfile(name))
            except OSError:
                pass
            raise RuntimeError(msg)

        timeout = int(svc.get("timeout") or 600)
        t0 = time.time()
        while time.time() - t0 < timeout:
            time.sleep(2)
            if port and _port_open(port):
                if not _port_owned(port, svc):
                    _abort(f"端口 {port} 被其它服务占用")
                return {"started": True, "pid": p.pid, "port": port,
                        "waited_s": round(time.time() - t0, 1)}
            rc = p.poll()
            if rc is not None and rc != 0:
                _abort(f"服务 {name} 启动失败，退出码 {rc}，详见 {log_path}")
        _abort(f"服务 {name} 启动超时（{timeout}s），详见 {log_path}")


def _svc_stop(name):
    _, svc = _svc(name)
    port = int(svc.get("port") or 0)
    container = svc.get("container") or ""
    needle = _needle(svc)
    with _svc_lock(name):
        if container:
            subprocess.run([_DOCKER, "stop", "-t", "10", container],
                           capture_output=True, text=True, timeout=40)
        pid = _read_pid(name)
        if pid and _pid_matches(pid, needle):
            try:
                os.killpg(os.getpgid(pid), 15)
            except Exception:
                try:
                    os.kill(pid, 15)
                except Exception:
                    pass
            t0 = time.time()
            while time.time() - t0 < 20:
                if not port or not _port_open(port):
                    break
                time.sleep(1)
            if port and _port_open(port):
                try:
                    os.killpg(os.getpgid(pid), 9)
                except Exception:
                    pass
                time.sleep(2)
        if port and _port_open(port):
            for pid2 in _pids_on_port(port):
                if not _pid_matches(pid2, needle):
                    continue          # 端口归属校验：不杀 ComfyUI/docker-proxy
                try:
                    os.kill(pid2, 15)
                    time.sleep(4)
                    if _port_open(port):
                        os.kill(pid2, 9)
                except Exception:
                    pass
        try:
            os.remove(_pidfile(name))
        except OSError:
            pass
        return {"stopped": True,
                "listening": _port_open(port) if port else False}


def _comfy(action):
    m = _manifest()
    unit = ((m.get("comfy") or {}).get("unit") or "comfyui-h3.service")
    if action == "status":
        out = subprocess.run([_SYSTEMCTL, "is-active", unit],
                             capture_output=True, text=True, timeout=10)
        return {"unit": unit, "state": out.stdout.strip() or "unknown"}
    if action not in ("start", "stop", "restart"):
        raise ValueError(f"不支持的操作: {action}")
    out = subprocess.run([_SYSTEMCTL, action, unit],
                         capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError((out.stderr or out.stdout or "").strip()[:300])
    return {"unit": unit, "action": action, "ok": True}


def _docker_ps():
    m = _manifest()
    names = sorted({str(svc.get("container")) for svc in
                    (m.get("services") or {}).values()
                    if isinstance(svc, dict) and svc.get("container")})
    return {"containers": [{"name": n, "state": _docker_state(n)}
                           for n in names]}


def _path_exists(paths):
    out = []
    for p in (paths or [])[:100]:
        p = str(p)
        if not p.startswith("/"):
            raise ValueError("只接受绝对路径")
        if not _path_allowed(p):
            raise ValueError(f"路径不在白名单: {p}")
        out.append({"path": p, "exists": os.path.exists(p)})
    return {"paths": out}


_PROXY_STRIP_HEADERS = {
    "host", "x-agent-token", "x-node-token", "x-tts-gateway-dispatched",
    "content-length", "connection", "accept-encoding", "transfer-encoding",
    "expect", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "proxy-connection", "te", "trailer", "upgrade",
}
_PROXY_RESPONSE_STRIP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "proxy-connection", "te", "trailer", "transfer-encoding", "upgrade",
    "content-length", "server", "date",
}


def _proxy_body_framing(headers):
    """解析客户端请求体分帧：返回 ('chunked'|'length'|'none', length)。"""
    try:
        te_vals = list(headers.get_all("Transfer-Encoding") or [])
    except Exception:
        te_vals = [headers.get("Transfer-Encoding")] if headers.get("Transfer-Encoding") else []
    try:
        cl_vals = list(headers.get_all("Content-Length") or [])
    except Exception:
        cl_vals = [headers.get("Content-Length")] if headers.get("Content-Length") is not None else []
    te = ",".join(str(v) for v in te_vals if v is not None).strip()
    if te and cl_vals:
        raise ValueError("同时包含 Content-Length 与 Transfer-Encoding")
    if te:
        tokens = [t.strip().lower() for t in te.split(",") if t.strip()]
        if tokens and tokens[-1] == "chunked":
            return "chunked", None
        raise ValueError("不支持的 Transfer-Encoding")
    if len(cl_vals) > 1:
        raise ValueError("重复 Content-Length")
    raw_cl = cl_vals[0] if cl_vals else None
    if raw_cl is None or str(raw_cl).strip() == "":
        return "none", 0
    cl = int(str(raw_cl).strip())
    if cl < 0:
        raise ValueError("Content-Length 非法")
    return ("length", cl) if cl > 0 else ("none", 0)


class _ProxyPrefixedSocket:
    """将 TLS 早响应探测预读的首字节回放给 http.client 响应解析器。"""

    def __init__(self, sock, prefix):
        self._sock = sock
        self._prefix = bytes(prefix or b"")

    def makefile(self, mode="r", buffering=None, *args, **kwargs):
        # 无缓冲 SocketIO：read(n) 单次返回可用字节（允许短读），避免内层
        # BufferedReader 为凑满 n 字节在 keep-alive 响应上阻塞。
        raw = self._sock.makefile("rb", buffering=0)
        prefix, self._prefix = self._prefix, b""

        class _PrefixedRaw(io.RawIOBase):
            def __init__(self, prefix_bytes, raw_fp):
                self._prefix = bytearray(prefix_bytes)
                self._raw = raw_fp

            def readable(self):
                return True

            def readinto(self, b):
                if self._prefix:
                    n = min(len(b), len(self._prefix))
                    b[:n] = self._prefix[:n]
                    del self._prefix[:n]
                    return n
                data = self._raw.read(len(b))
                if not data:
                    return 0
                n = len(data)
                b[:n] = data
                return n

            def close(self):
                try:
                    self._raw.close()
                finally:
                    super().close()

        return io.BufferedReader(_PrefixedRaw(prefix, raw))

    def close(self):
        return self._sock.close()

    def __getattr__(self, name):
        return getattr(self._sock, name)


def _proxy_early_response_ready(conn):
    """探测上游是否提前响应，返回 (early, prefix_bytes)。

    非 TLS socket 可读即视为早响应且不消费数据。TLS 上游在握手后可能收到
    NewSessionTicket 等控制记录，使 select 可读但并无 HTTP 响应；此时用
    零超时读 1 字节区分：SSLWantReadError 表示控制记录已消费，继续发送
    请求体；读到字节则是真实响应首字节，需由调用方回放给响应解析器。
    """
    sock = getattr(conn, "sock", None)
    if sock is None:
        return False, b""
    if not isinstance(sock, ssl.SSLSocket):
        return _sock_readable(sock), b""
    if not _sock_readable(sock):
        return False, b""
    old_timeout = sock.gettimeout()
    try:
        sock.settimeout(0.0)
        try:
            first = sock.recv(1)
        except (ssl.SSLWantReadError, BlockingIOError, socket.timeout):
            return False, b""
        except (ssl.SSLError, OSError):
            return True, b""
    finally:
        try:
            sock.settimeout(old_timeout)
        except Exception:
            pass
    return True, bytes(first or b"")


class _ProxyRequestBody:
    """客户端请求体流式读取器；记录剩余状态，支持早响应后安全 drain。"""

    def __init__(self, rfile, framing, length=0, chunk_size=PROXY_READ_CHUNK):
        self.rfile = rfile
        self.framing = framing
        self.chunk_size = max(1, int(chunk_size))
        self.remaining = int(length or 0)
        self.chunk_remaining = 0
        self.done = framing == "none"

    def read_chunk(self):
        if self.done:
            return None
        if self.framing == "length":
            if self.remaining <= 0:
                self.done = True
                return None
            chunk = self.rfile.read(min(self.chunk_size, self.remaining))
            if not chunk:
                raise ValueError("请求体不完整")
            self.remaining -= len(chunk)
            if self.remaining == 0:
                self.done = True
            return chunk
        if self.framing != "chunked":
            self.done = True
            return None
        while True:
            if self.chunk_remaining <= 0:
                line = self.rfile.readline(65537)
                if not line:
                    raise ValueError("chunked 请求体不完整")
                line = line.strip()
                if not line:
                    raise ValueError("chunked 长度行非法")
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except (TypeError, ValueError):
                    raise ValueError("chunked 长度非法")
                if size < 0:
                    raise ValueError("chunked 长度非法")
                if size == 0:
                    while True:
                        trailer = self.rfile.readline(65537)
                        if not trailer or trailer in (b"\r\n", b"\n"):
                            break
                    self.done = True
                    return None
                self.chunk_remaining = size
            chunk = self.rfile.read(
                min(self.chunk_size, self.chunk_remaining))
            if not chunk:
                raise ValueError("chunked 请求体不完整")
            self.chunk_remaining -= len(chunk)
            if self.chunk_remaining == 0:
                crlf = self.rfile.read(2)
                if crlf != b"\r\n":
                    raise ValueError("chunked 分隔符非法")
            return chunk

    def drain(self, timeout_s=None):
        """丢弃尚未读取的客户端请求体，避免早响应时简单客户端 BrokenPipe。"""
        deadline = (time.monotonic() + float(timeout_s)
                    if timeout_s is not None else None)
        try:
            while not self.done:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                if self.read_chunk() is None:
                    break
        except Exception:
            pass


def _iter_length_request_body(rfile, length, chunk_size=PROXY_READ_CHUNK):
    """按声明 Content-Length 从客户端流式分块读取，绝不整体读入内存。"""
    reader = _ProxyRequestBody(rfile, "length", int(length), chunk_size)
    while True:
        chunk = reader.read_chunk()
        if chunk is None:
            return
        yield chunk


def _iter_chunked_request_body(rfile, chunk_size=PROXY_READ_CHUNK):
    """解析并流式读取客户端 chunked 请求体（逐块读取、有界内存）。"""
    reader = _ProxyRequestBody(rfile, "chunked", 0, chunk_size)
    while True:
        chunk = reader.read_chunk()
        if chunk is None:
            return
        yield chunk


def _sock_readable(sock, timeout=0.0):
    if sock is None:
        return False
    try:
        r, _, _ = select.select([sock], [], [], timeout)
        return bool(r)
    except Exception:
        return False


def _proxy_stream_response_body(resp, write_chunk,
                                chunk_size=PROXY_READ_CHUNK):
    """流式转发上游响应体到回调；无固定大小上限、超限不截断。"""
    total = 0
    reader = getattr(resp, "read1", None)
    while True:
        chunk = (reader(int(chunk_size)) if callable(reader)
                 else resp.read(int(chunk_size)))
        if not chunk:
            break
        write_chunk(chunk)
        total += len(chunk)
    return total


def _proxy_ports():
    """允许代理的本机端口：清单内服务端口 + 网关端口。"""
    m = _manifest()
    ports = {int(s.get("port") or 0)
             for s in (m.get("services") or {}).values()
             if isinstance(s, dict)}
    ports |= {int(x) for x in (m.get("proxy_ports") or [])}
    ports.discard(0)
    return ports


def _proxy_tls_ports():
    m = _manifest()
    return {int(x) for x in (m.get("proxy_tls_ports") or [])}


def _proxy_node_ports():
    m = _manifest()
    return {int(x) for x in (m.get("proxy_node_ports") or [])}


def _services_summary():
    m = _manifest()
    out = {}
    for name, svc in (m.get("services") or {}).items():
        if not isinstance(svc, dict):
            continue
        port = int(svc.get("port") or 0)
        out[name] = {"port": port,
                     "listening": _port_open(port) if port else False,
                     "container": svc.get("container") or "",
                     "container_state": (_docker_state(svc["container"])
                                         if svc.get("container") else "")}
    return out


def _sys_info():
    import shutil
    info = {"hostname": socket.gethostname(), "cpu_count": os.cpu_count(),
            "load_avg": list(os.getloadavg())}
    try:
        up = float(open("/proc/uptime").read().split()[0])
        info["uptime_s"] = int(up)
    except Exception:
        pass
    try:
        mem = {}
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                mem[k] = int(v.strip().split()[0]) // 1024
        info["mem_mb"] = mem
    except Exception:
        pass
    disks = {}
    for path in ("/", "/opt", "/mnt/HDD", "/var/log"):
        try:
            u = shutil.disk_usage(path)
            disks[path] = {"total_gb": round(u.total / 2**30, 1),
                           "free_gb": round(u.free / 2**30, 1),
                           "used_pct": round(100 * u.used / u.total, 1)}
        except Exception:
            continue
    info["disks"] = disks
    return info


def _gpu_processes():
    try:
        uuid_out = subprocess.run(
            [_NVIDIA, "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        uuid_out = ""
    idx = {}
    for line in uuid_out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2:
            idx[parts[1]] = int(parts[0])
    try:
        out = subprocess.run(
            [_NVIDIA, "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return []
    rows = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            used = int(parts[3].split()[0])
        except Exception:
            used = 0
        rows.append({"gpu": idx.get(parts[0]), "pid": int(parts[1]),
                     "name": parts[2], "used_mb": used})
    return rows


def _svc_health(name):
    _, svc = _svc(name)
    port = int(svc.get("port") or 0)
    path = svc.get("health_path") or "/health"
    url = f"http://127.0.0.1:{port}{path}"
    t0 = time.time()
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            body = r.read(400).decode("utf-8", "ignore")
            return {"name": name, "status": r.status,
                    "ms": round((time.time() - t0) * 1000, 1),
                    "body": body}
    except urllib.error.HTTPError as e:
        return {"name": name, "status": e.code,
                "ms": round((time.time() - t0) * 1000, 1),
                "body": e.read(400).decode("utf-8", "ignore")}
    except Exception as e:
        return {"name": name, "status": 0,
                "ms": round((time.time() - t0) * 1000, 1),
                "error": str(e)[:200]}


def _svc_logs(name, lines):
    _svc(name)
    try:
        n = max(1, min(500, int(lines or 100)))
    except (TypeError, ValueError):
        n = 100
    path = os.path.join(LOG_DIR, f"imagehub_{name}.log")
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 128 * 1024))
            data = f.read().decode("utf-8", "ignore")
        return {"name": name, "path": path, "lines": data.splitlines()[-n:]}
    except OSError as e:
        return {"name": name, "path": path, "lines": [],
                "error": f"日志不可读: {e}"}


def _proc_list(name):
    _, svc = _svc(name)
    port = int(svc.get("port") or 0)
    pid = _read_pid(name) or _pid_on_port(port)
    if not pid:
        return {"name": name, "pid": None, "running": False}
    out = {"name": name, "pid": pid, "running": True}
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            out["cmdline"] = f.read().decode("utf-8", "ignore") \
                .replace("\x00", " ").strip()
    except OSError:
        out["running"] = False
    try:
        st = {}
        for line in open(f"/proc/{pid}/status"):
            if line.startswith(("VmRSS:", "Threads:", "State:")):
                st[line.split(":", 1)[0]] = line.split(":", 1)[1].strip()
        out["status"] = st
    except OSError:
        pass
    return out


def _path_stat(paths):
    out = []
    for p in (paths or [])[:100]:
        p = str(p)
        if not p.startswith("/"):
            raise ValueError("只接受绝对路径")
        if not _path_allowed(p):
            raise ValueError(f"路径不在白名单: {p}")
        item = {"path": p, "exists": os.path.exists(p)}
        try:
            st = os.lstat(p)
            item.update({"size": st.st_size, "mtime": st.st_mtime,
                         "is_dir": os.path.isdir(p)})
        except OSError:
            pass
        out.append(item)
    return {"paths": out}


def _docker_action(name, action):
    m = _manifest()
    allowed = {svc.get("container") for svc in
               (m.get("services") or {}).values()
               if isinstance(svc, dict) and svc.get("container")}
    if name not in allowed:
        raise ValueError(f"不在容器白名单: {name}")
    if action not in ("start", "stop", "restart"):
        raise ValueError(f"不支持的操作: {action}")
    out = subprocess.run([_DOCKER, action, name],
                         capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError((out.stderr or out.stdout or "").strip()[:300])
    return {"container": name, "action": action, "ok": True,
            "state": _docker_state(name)}


def _center_tls_context():
    try:
        return ssl.create_default_context(cafile=AGENT_CA)
    except Exception:
        return None


def _agent_http(path, data=None, limit=64 * 1024):
    """向中心发请求（HTTPS+Agent token，禁跳转、限长度）。"""
    if not AGENT_CENTER or not TOKEN:
        raise RuntimeError("未配置 IMAGEHUB_AGENT_CENTER/AGENT_TOKEN")
    ctx = _center_tls_context()
    if ctx is None:
        raise RuntimeError(f"无法加载中心 CA: {AGENT_CA}")
    url = AGENT_CENTER + path
    req = urllib.request.Request(url, data=data, headers={
        "X-Agent-Token": TOKEN, "Accept": "application/json"})
    opener = urllib.request.build_opener(
        _NoRedirect, urllib.request.HTTPSHandler(context=ctx))
    with opener.open(req, timeout=60) as r:
        cl = r.headers.get("Content-Length")
        if cl is not None and int(cl) > limit:
            raise RuntimeError("响应过大")
        data_out = r.read(limit + 1)
        if len(data_out) > limit:
            raise RuntimeError("响应过大")
        return data_out


def _local_sha():
    with open(__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _ver_tuple(v):
    parts = [int(x) for x in str(v).split(".") if x.isdigit()]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:3])


def _verify_rsa(canonical, sig_b64, pub="/etc/imagehub/agent-sign.pub"):
    if not os.path.isfile(pub):
        return False
    try:
        sig = base64.b64decode(sig_b64)
    except Exception:
        return False
    cpath = spath = None
    try:
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(canonical.encode())
            cpath = f.name
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(sig)
            spath = f.name
        r = subprocess.run(
            ["/usr/bin/openssl", "dgst", "-sha256", "-verify", pub,
             "-signature", spath, cpath],
            capture_output=True, text=True, timeout=10)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        for x in (cpath, spath):
            if x:
                try:
                    os.unlink(x)
                except OSError:
                    pass


def _canon_json(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _valid_manifest(m):
    """清单结构校验（在签名校验之后再做一次，防止签出畸形内容）。"""
    svcs = m.get("services")
    if not isinstance(svcs, dict) or not 0 < len(svcs) <= 128:
        return False
    for name, s in svcs.items():
        if not isinstance(name, str) or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", name):
            return False
        if not isinstance(s, dict) or set(s) - {
                "port", "cwd", "app", "cmd", "env", "container",
                "health_path", "api", "timeout"}:
            return False
        port = s.get("port", 0)
        if not isinstance(port, int) or isinstance(port, bool) \
                or not 0 <= port <= 65535:
            return False
        cmd = s.get("cmd") or []
        if not isinstance(cmd, list) or len(cmd) > 32:
            return False
        for x in cmd:
            if not isinstance(x, str) or not x or len(x) > 4096 \
                    or "\x00" in x:
                return False
        env = s.get("env") or {}
        if not isinstance(env, dict) or len(env) > 64:
            return False
        for k, v in env.items():
            if not isinstance(k, str) or not re.fullmatch(
                    r"[A-Z_][A-Z0-9_]{0,63}", k):
                return False
            if not isinstance(v, str) or len(v) > 4096 or "\x00" in v:
                return False
        for f in ("cwd", "app", "container", "health_path", "api"):
            v = s.get(f) or ""
            if not isinstance(v, str) or len(v) > 4096 or "\x00" in v:
                return False
        to = s.get("timeout", 0)
        if not isinstance(to, int) or isinstance(to, bool) \
                or not 0 <= to <= 86400:
            return False
    for f in ("proxy_ports", "proxy_tls_ports", "proxy_node_ports"):
        v = m.get(f, [])
        if not isinstance(v, list) or len(v) > 256:
            return False
        for p in v:
            if not isinstance(p, int) or isinstance(p, bool) \
                    or not 0 < p < 65536:
                return False
    return True


def _verify_manifest(data):
    """校验服务清单的离线签名；返回 (body, ts) 或 None。"""
    try:
        d = json.loads(data.decode("utf-8"))
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    sha = str(d.get("sha256") or "")
    ts = str(d.get("ts") or "")
    sig = str(d.get("sig_rsa") or "")
    if str(d.get("alg") or "") != "rsa-sha256":
        return None
    if not re.fullmatch(r"[0-9a-f]{64}", sha) or not ts.isdigit() or not sig:
        return None
    body = {k: v for k, v in d.items() if k not in _MANIFEST_SIG_FIELDS}
    if not hmac.compare_digest(
            hashlib.sha256(_canon_json(body)).hexdigest(), sha):
        return None
    if not _verify_rsa(f"services-manifest|{ts}|{sha}", sig):
        return None
    if not _valid_manifest(body):
        return None
    return body, int(ts), sha


def _manifest_state_get():
    """防回滚状态 {ts, sha256}；文件不存在=空态，内容损坏返回 None（fail-closed）。"""
    try:
        with open(MANIFEST_TS_PATH, "r", encoding="utf-8") as f:
            raw = f.read().strip()
    except FileNotFoundError:
        return {"ts": 0, "sha256": ""}
    except Exception:
        return None
    if not raw:
        return {"ts": 0, "sha256": ""}
    try:
        if raw.isdigit():          # 0.6.5 及更早只写纯 ts，按无 sha 兼容
            return {"ts": int(raw), "sha256": ""}
        d = json.loads(raw)
        ts = int(d.get("ts"))
        sha = str(d.get("sha256") or "")
        if ts < 0 or len(sha) not in (0, 64):
            return None
        return {"ts": ts, "sha256": sha}
    except Exception:
        return None


def _manifest_state_set(ts, sha):
    tmp = MANIFEST_TS_PATH + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ts": int(ts), "sha256": str(sha)}))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, MANIFEST_TS_PATH)


def _refresh_manifest():
    """从中心拉服务清单：离线签名 + 防回滚校验通过才落盘。

    该清单决定 Agent（root）能执行哪些 cmd，因此与 agent.py 更新同等级：
    没有签名、签名不匹配或时间戳回退的清单一律丢弃（fail-closed）。
    """
    if not (AUTO_UPDATE and AGENT_CENTER and TOKEN):
        return False
    try:
        data = _agent_http("/api/cluster/agent/services.json", limit=1024 * 1024)
        got = _verify_manifest(data)
        if not got:
            return False
        body, ts, sha = got
        if ts > int(time.time()) + 86400:
            return False
        state = _manifest_state_get()
        if state is None:
            return False
        if ts < state["ts"] or (ts == state["ts"]
                                and state["sha256"]
                                and sha != state["sha256"]):
            return False
        tmp = MANIFEST_PATH + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(_canon_json(body))
            f.flush()
            os.fsync(f.fileno())
        # 先落防回滚状态，再替换清单；状态写失败则放弃本次更新（fail-closed）
        try:
            _manifest_state_set(ts, sha)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return False
        os.replace(tmp, MANIFEST_PATH)
        return True
    except Exception:
        return False


def _manifest_loop():
    if not (AUTO_UPDATE and AGENT_CENTER and TOKEN):
        return
    time.sleep(30)
    while True:
        try:
            _refresh_manifest()
        except Exception:
            pass
        time.sleep(300)


def _check_update(force=False):
    if not AGENT_CENTER or not TOKEN:
        return {"updated": False, "reason": "未配置中心地址或 token"}
    try:
        man = json.loads(_agent_http("/api/cluster/agent/manifest.json").decode())
    except Exception as e:
        return {"updated": False, "error": f"获取清单失败: {str(e)[:200]}"}
    want = str(man.get("agent_sha256") or "")
    mver = str(man.get("agent_version") or "")
    ts = str(man.get("ts") or "")
    sig = str(man.get("sig") or "")
    if len(want) != 64:
        return {"updated": False, "error": "清单缺少合法 agent_sha256"}
    rsig = str(man.get("sig_rsa") or "")
    if not rsig:
        return {"updated": False, "error": "清单缺少离线签名，拒绝更新"}
    if not _verify_rsa(f"{mver}|{want}|{ts}", rsig):
        return {"updated": False, "error": "离线签名校验失败，拒绝更新"}
    try:
        if mver and _ver_tuple(mver) < _ver_tuple(AGENT_VERSION):
            return {"updated": False, "error": "拒绝降级"}
    except Exception:
        pass
    if want == _local_sha():
        return {"updated": False, "up_to_date": True,
                "version": AGENT_VERSION}
    try:
        data = _agent_http("/api/cluster/agent/agent.py", limit=1024 * 1024)
    except Exception as e:
        return {"updated": False, "error": f"下载失败: {str(e)[:200]}"}
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        return {"updated": False, "error": "SHA-256 校验失败，拒绝更新"}
    path = os.path.abspath(__file__)
    bak = path + ".bak"
    new = path + ".new"
    try:
        with open(bak, "wb") as f:
            with open(path, "rb") as src:
                f.write(src.read())
        fd = os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o755)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(new, path)
        with open(path, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != want:
                return {"updated": False, "error": "写盘后校验失败"}
    except Exception as e:
        return {"updated": False, "error": f"落盘失败: {str(e)[:200]}"}
    # 交给 systemd 重启；非 systemd 场景直接 re-exec
    try:
        subprocess.Popen(["/usr/bin/systemctl", "restart", "imagehub-agent"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        os.execv(sys.executable, [sys.executable, "-I", path]
                 + sys.argv[1:])
    return {"updated": True, "version": man.get("version") or "",
            "restart": "imagehub-agent"}


def _update_loop():
    if not (AUTO_UPDATE and AGENT_CENTER):
        return
    time.sleep(300)
    while True:
        try:
            _check_update()
        except Exception:
            pass
        time.sleep(max(600, UPDATE_INTERVAL))


def _safe_name(x):
    return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", str(x or "")))


def _model_dir(vendor, model):
    if not _safe_name(vendor) or not _safe_name(model):
        raise ValueError("vendor/model 名称不合法")
    root = os.path.realpath(MODEL_ROOT)
    p = os.path.realpath(os.path.join(root, vendor, model))
    if not p.startswith(root + os.sep):
        raise ValueError("目标路径越界")
    return p


def _list_files(base):
    out = []
    for dirpath, _dirs, files in os.walk(base):
        for fn in files:
            if fn == META_NAME:
                continue
            full = os.path.join(dirpath, fn)
            try:
                out.append({"rel": os.path.relpath(full, base),
                            "size": os.path.getsize(full)})
            except OSError:
                pass
    return out


def _ticket_allow(ticket, prefix, target_ip, ttl):
    root = os.path.realpath(MODEL_ROOT)
    rp = os.path.realpath(prefix)
    if not (rp == root or rp.startswith(root + os.sep)):
        raise ValueError("票据路径越界")
    with _tickets_lock:
        _tickets[str(ticket)] = {"prefix": rp, "target": str(target_ip or ""),
                                 "exp": time.time() + max(30, min(int(ttl or 600), 3600))}


def _ticket_ok(ticket, path, ip):
    with _tickets_lock:
        t = _tickets.get(str(ticket))
        if not t or t["exp"] < time.time():
            return False
        if t["target"] and str(ip) != t["target"]:
            return False
        rp = os.path.realpath(path)
        return rp == t["prefix"] or rp.startswith(t["prefix"] + os.sep)


def _model_has(vendor, model):
    base = _model_dir(vendor, model)
    if not os.path.isdir(base):
        return {"exists": False, "path": base}
    files = _list_files(base)
    return {"exists": True, "path": base, "files": len(files),
            "size": sum(f["size"] for f in files)}


def _model_inventory():
    root = os.path.realpath(MODEL_ROOT)
    out = []
    try:
        vendors = sorted(os.listdir(root))
    except OSError:
        return {"root": root, "models": []}
    for v in vendors:
        if v.startswith("."):
            continue
        vp = os.path.join(root, v)
        if not os.path.isdir(vp):
            continue
        try:
            names = sorted(os.listdir(vp))
        except OSError:
            continue
        for m in names:
            if m.startswith("."):
                continue
            mp = os.path.join(vp, m)
            if not os.path.isdir(mp):
                continue
            files = _list_files(mp)
            meta = {}
            try:
                with open(os.path.join(mp, META_NAME), encoding="utf-8") as mf:
                    meta = json.load(mf)
            except Exception:
                pass
            out.append({"vendor": v, "model": m, "path": mp,
                        "files": len(files),
                        "size": sum(f["size"] for f in files),
                        "source": meta.get("source") or "legacy",
                        "repo": meta.get("repo") or "",
                        "revision": meta.get("revision") or ""})
    return {"root": root, "models": out}


def _safe_rel(rel):
    rel = str(rel or "").replace("\\", "/")
    if not rel or rel.startswith("/"):
        raise ValueError("文件相对路径为空或为绝对路径")
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"文件相对路径不合法: {rel}")
    return rel


def _incoming_dir(vendor, model):
    # 临时目录名用随机值，不使用请求里的 vendor/model，避免路径穿越
    os.makedirs(INCOMING, exist_ok=True)
    return tempfile.mkdtemp(prefix="pull-", dir=INCOMING)


def _write_meta(tmp_dir, vendor, model, meta):
    d = {"schema": 1, "vendor": vendor, "model": model}
    d.update(meta or {})
    d["pulled_at"] = int(time.time())
    d["pulled_by"] = "agent " + AGENT_VERSION
    with open(os.path.join(tmp_dir, META_NAME), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def _promote(tmp_dir, vendor, model, force=False):
    final = _model_dir(vendor, model)
    if os.path.exists(final):
        if not force:
            raise ValueError(f"目标已存在: {final}")
        bak = final + f".bak.{int(time.time())}"
        os.replace(final, bak)
    os.makedirs(os.path.dirname(final), exist_ok=True)
    os.replace(tmp_dir, final)
    return final


def _download_to(url, dest, limit=0):
    req = urllib.request.Request(url, headers={"User-Agent": "AsterAgent"})
    opener = urllib.request.build_opener(_NoRedirect)
    with opener.open(req, timeout=PROXY_TIMEOUT) as r:
        cl = r.headers.get("Content-Length")
        if limit and cl and int(cl) > limit:
            raise ValueError("文件超过大小上限")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        h = hashlib.sha256()
        with open(dest, "wb") as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
                f.write(chunk)
    return h.hexdigest()


def _url_allowed(url):
    from urllib.parse import urlsplit
    try:
        u = urlsplit(url)
    except Exception:
        return False
    if u.scheme not in ("http", "https"):
        return False
    return (u.hostname or "").lower() in _MODEL_URL_HOSTS


def _model_pull(vendor, model, files, force=False, meta=None):
    _model_dir(vendor, model)          # 先校验 vendor/model
    if not isinstance(files, list) or not files:
        raise ValueError("files 不能为空")
    tmp = _incoming_dir(vendor, model)
    rec = []
    try:
        for f in files:
            url = str(f.get("url") or "")
            rel = _safe_rel(f.get("rel"))
            if not url:
                raise ValueError("文件项不合法")
            if not _url_allowed(url):
                raise ValueError(f"下载源不在白名单: {url}")
            want = str(f.get("sha256") or "")
            if not re.fullmatch(r"[0-9a-f]{64}", want):
                raise ValueError(f"每个文件必须提供合法 sha256: {rel}")
            dest = os.path.realpath(os.path.join(tmp, rel))
            if not dest.startswith(os.path.realpath(tmp) + os.sep):
                raise ValueError(f"目标路径越界: {rel}")
            sha = _download_to(url, dest)
            if sha != want:
                raise ValueError(f"SHA-256 不匹配: {rel}")
            size = os.path.getsize(dest)
            if f.get("size") is not None and size != int(f["size"]):
                raise ValueError(f"大小不一致: {rel}")
            rec.append({"rel": rel, "size": size, "sha256": sha})
        meta = dict(meta or {})
        meta.setdefault("source", "url")
        meta["files"] = rec
        _write_meta(tmp, vendor, model, meta)
        final = _promote(tmp, vendor, model, force)
        return {"pulled": True, "path": final, "files": len(files)}
    except Exception:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _model_fetch(vendor, model, base_url, ticket, force=False):
    from urllib.parse import quote
    _model_dir(vendor, model)
    base = str(base_url or "").rstrip("/")
    if not base.startswith("http://") and not base.startswith("https://"):
        raise ValueError("base_url 不合法")
    target = _model_dir(vendor, model)
    lst_url = base + "/agent/asset/list?path=" + quote(target)
    req = urllib.request.Request(lst_url, headers={"X-Transfer-Ticket": ticket})
    with urllib.request.build_opener(_NoRedirect).open(req, timeout=60) as r:
        data = json.loads(r.read(4 * 1024 * 1024).decode())
    files = data.get("files") or []
    if not files:
        raise ValueError("源端没有文件")
    tmp = _incoming_dir(vendor, model)
    rec = []
    try:
        for f in files:
            rel = _safe_rel(f.get("rel"))
            src = target + os.sep + rel
            url = base + "/agent/asset/file?path=" + quote(src)
            dest = os.path.realpath(os.path.join(tmp, rel))
            if not dest.startswith(os.path.realpath(tmp) + os.sep):
                raise ValueError(f"目标路径越界: {rel}")
            req = urllib.request.Request(url, headers={"X-Transfer-Ticket": ticket})
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            h = hashlib.sha256()
            with urllib.request.build_opener(_NoRedirect).open(req, timeout=PROXY_TIMEOUT) as r:
                with open(dest, "wb") as out:
                    while True:
                        chunk = r.read(1024 * 1024)
                        if not chunk:
                            break
                        h.update(chunk)
                        out.write(chunk)
            size = os.path.getsize(dest)
            if size != int(f.get("size") or 0):
                raise ValueError(f"大小不一致: {rel}")
            rec.append({"rel": rel, "size": size, "sha256": h.hexdigest()})
        _write_meta(tmp, vendor, model, {"source": "peer", "base_url": base,
                                          "files": rec})
        final = _promote(tmp, vendor, model, force)
        return {"fetched": True, "path": final, "files": len(files)}
    except Exception:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _ocr_control_url_ok(url=None):
    """控制口只允许数字回环地址（不解析域名/localhost，防止令牌被发到别处）。"""
    try:
        u = urlsplit(url or OCR_CONTROL_URL)
        port = u.port
    except Exception:
        return False
    return (u.scheme in ("http", "https")
            and (u.hostname or "") in ("127.0.0.1", "::1")
            and bool(port))


def _ocr_sock_peer_uid_ok(sock, port):
    """连接建立后校验服务端 socket 属主：True=root，False=非 root，None=无法确认。

    按 (服务端口, 本端临时端口) 匹配 /proc/net/tcp{,6} 的 ESTABLISHED 条目，
    看的是这次真正 accept 的 socket，而不是连接前的监听快照（避免 TOCTOU）。
    """
    try:
        local_port = int(sock.getsockname()[1])
    except OSError:
        return None
    try:
        for path in ("/proc/net/tcp", "/proc/net/tcp6"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    next(f, None)
                    for line in f:
                        p = line.split()
                        if len(p) < 10 or p[3] != "01":     # 01 = ESTABLISHED
                            continue
                        try:
                            lport = int(p[1].rsplit(":", 1)[1], 16)
                            rport = int(p[2].rsplit(":", 1)[1], 16)
                        except (ValueError, IndexError):
                            continue
                        if lport != int(port) or rport != local_port:
                            continue
                        return int(p[7]) == 0
            except FileNotFoundError:
                continue
            except OSError:
                return None
        return None                      # 找不到对应连接：fail-closed
    except Exception:
        return None


def _ocr_control(action, payload=None, timeout=5.0):
    """调用 MinerU 本地控制口（不跟随重定向，响应上限 1MB）。

    令牌只在**确认本次连接的服务端 socket 属主为 root** 之后才写入请求：
    本机普通用户抢占端口/冒名监听都拿不到令牌（无法确认时返回 control_verify_unavailable）。
    """
    if not OCR_CONTROL_TOKEN:
        return {"ok": False, "error": "control_not_configured"}
    if not _ocr_control_url_ok():
        return {"ok": False, "error": "control_not_loopback"}
    try:
        u = urlsplit(OCR_CONTROL_URL)
        host, port = u.hostname or "", int(u.port)
    except Exception:
        return {"ok": False, "error": "control_not_loopback"}
    method = "GET" if action == "health" else "POST"
    body = None if method == "GET" else json.dumps(payload or {}).encode()
    wait = max(1.0, float(timeout))
    try:
        sock = socket.create_connection((host, port), timeout=wait)
    except OSError:
        return {"ok": False, "error": "control_unreachable"}
    try:
        trusted = _ocr_sock_peer_uid_ok(sock, port)
        if trusted is None:
            return {"ok": False, "error": "control_verify_unavailable"}
        if not trusted:
            return {"ok": False, "error": "control_untrusted"}
        hdr = [f"{method} /control/{action} HTTP/1.1",
               f"Host: {host}",
               f"X-Control-Token: {OCR_CONTROL_TOKEN}",
               "Accept: application/json",
               "Content-Type: application/json"]
        if body is not None:
            hdr.append(f"Content-Length: {len(body)}")
        hdr.append("Connection: close")
        sock.sendall(("\r\n".join(hdr) + "\r\n\r\n").encode()
                     + (body or b""))
        resp = http.client.HTTPResponse(sock, method=method)
        resp.begin()
        code = int(resp.status)
        raw = resp.read(OCR_CONTROL_MAX_BODY + 1)
    except Exception:
        return {"ok": False, "error": "control_unreachable"}
    finally:
        try:
            sock.close()
        except OSError:
            pass
    if code == 401:
        return {"ok": False, "error": "unauthorized"}
    if code == 409:
        return {"ok": False, "error": "busy"}
    if code == 404:
        return {"ok": False, "error": "unsupported"}
    if len(raw) > OCR_CONTROL_MAX_BODY:
        return {"ok": False, "error": "invalid_response"}
    try:
        d = json.loads(raw.decode("utf-8"))
    except Exception:
        d = None
    if not isinstance(d, dict):
        return {"ok": False, "error": f"http_{code}" if code >= 400
                else "invalid_response"}
    if code >= 400 and d.get("ok") is not False:
        return {"ok": False, "error": str(d.get("error") or f"http_{code}")[:80]}
    return d


def _ocr_status():
    d = _ocr_control("health", timeout=3)
    if not d.get("ok"):
        return d
    out = {"ok": True}
    for k in ("model_loaded", "state", "gpu_mem_mb", "active_requests",
              "waiting_requests", "model"):
        if k in d:
            out[k] = d[k]
    return out


def _ocr_unload():
    """卸载 OCR 模型；兼容同步 200 与 202 unloading（轮询到完成，最长 60s）。"""
    deadline = time.time() + 60
    r = _ocr_control("unload", timeout=30)
    if "ok" in r:
        return r
    if r.get("state") != "unloading":
        return {"ok": False,
                "error": str(r.get("error") or "invalid_response")[:80]}
    while time.time() < deadline:
        time.sleep(2)
        h = _ocr_control("health", timeout=3)
        if h.get("error"):
            return h
        if h.get("ok") and not h.get("model_loaded") \
                and h.get("state") == "unloaded":
            return {"ok": True, "released": True,
                    "gpu_mem_mb": h.get("gpu_mem_mb")}
    return {"ok": False, "error": "timeout"}


def _ocr_load():
    return _ocr_control("load", timeout=185)


def _exec(op, req):
    op = str(op or "")
    if op == "ocr.status":
        return _ocr_status()
    if op == "ocr.unload":
        return _ocr_unload()
    if op == "ocr.load":
        return _ocr_load()
    if op == "gpu.list":
        return {"gpus": _gpus()}
    if op == "agent.manifest":
        m = _manifest()
        return {"version": m.get("version") or "",
                "services": sorted((m.get("services") or {}).keys())}
    if op == "agent.update":
        return _check_update(force=True)
    if op == "model.has":
        return _model_has(req.get("vendor"), req.get("model"))
    if op == "model.inventory":
        return _model_inventory()
    if op == "transfer.allow":
        _ticket_allow(req.get("ticket"), req.get("prefix"),
                      req.get("target_ip"), req.get("ttl"))
        return {"ok": True}
    if op == "model.pull":
        return _model_pull(req.get("vendor"), req.get("model"),
                           req.get("files") or [], bool(req.get("force")),
                           {"source": req.get("source") or "url",
                            "repo": req.get("repo") or "",
                            "revision": req.get("revision") or ""})
    if op == "model.fetch":
        return _model_fetch(req.get("vendor"), req.get("model"),
                            req.get("base_url"), req.get("ticket"),
                            bool(req.get("force")))
    if op == "svc.status":
        return _svc_status(req.get("name") or "")
    if op == "svc.start":
        return _svc_start(req.get("name") or "", req.get("overrides") or {})
    if op == "svc.stop":
        return _svc_stop(req.get("name") or "")
    if op == "svc.health":
        return _svc_health(req.get("name") or "")
    if op == "svc.logs":
        return _svc_logs(req.get("name") or "", req.get("lines") or 100)
    if op == "proc.list":
        return _proc_list(req.get("name") or "")
    if op == "gpu.processes":
        return {"processes": _gpu_processes()}
    if op == "sys.info":
        return {"info": _sys_info()}
    if op == "path.stat":
        return _path_stat(req.get("paths") or [])
    if op.startswith("docker.") and op.split(".", 1)[1] in ("start", "stop", "restart"):
        return _docker_action(req.get("name") or "", op.split(".", 1)[1])
    if op.startswith("comfy."):
        return _comfy(op.split(".", 1)[1])
    if op == "docker.ps":
        return _docker_ps()
    if op == "path.exists":
        return _path_exists(req.get("paths") or [])
    raise ValueError(f"未知操作: {op}")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ImageHubAgent/" + AGENT_VERSION
    timeout = 120

    def _json(self, code, body):
        data = json.dumps(body, ensure_ascii=False).encode()
        close = False
        if self.command not in ("GET", "HEAD"):
            close = True
        else:
            try:
                cl = self.headers.get("Content-Length")
                if (cl is not None and str(cl).strip() not in ("", "0")
                        and int(str(cl).strip()) > 0):
                    close = True
                if self.headers.get("Transfer-Encoding"):
                    close = True
            except Exception:
                close = True
        if close:
            self.close_connection = True
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        if close:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _ok(self):
        if not TOKEN:
            return False
        got = _auth_token(self.headers)
        return hmac.compare_digest(got, TOKEN)

    def _proxy(self, port, path):
        if port not in _proxy_ports():
            self._json(403, {"ok": False, "error": f"端口 {port} 不在代理白名单"})
            return
        try:
            self.connection.settimeout(PROXY_STREAM_TIMEOUT)
        except Exception:
            pass
        try:
            framing, length = _proxy_body_framing(self.headers)
        except Exception as e:
            self._json(400, {"ok": False,
                             "error": f"请求体分帧非法: {str(e)[:120]}"})
            return
        headers = {}
        for k, v in self.headers.items():
            if k.lower() in _PROXY_STRIP_HEADERS:
                continue
            headers[k] = v
        if NODE_TOKEN and port in _proxy_node_ports():
            headers["X-Node-Token"] = NODE_TOKEN
        scheme = "https" if port in _proxy_tls_ports() else "http"
        ctx = None
        if scheme == "https":
            ctx = _tls_context()
            if ctx is None:
                self._json(502, {"ok": False,
                                 "error": "无法验证上游 TLS 证书（缺少 CA）"})
                return
        reader = _ProxyRequestBody(self.rfile, framing, length)
        conn = None
        resp = None
        response_started = False
        early_response = False
        close_delimited = False
        try:
            if scheme == "https":
                conn = http.client.HTTPSConnection(
                    "127.0.0.1", int(port),
                    timeout=PROXY_STREAM_TIMEOUT, context=ctx)
            else:
                conn = http.client.HTTPConnection(
                    "127.0.0.1", int(port),
                    timeout=PROXY_STREAM_TIMEOUT)
            conn.putrequest(self.command, path, skip_host=True,
                            skip_accept_encoding=True)
            conn.putheader("Host", f"127.0.0.1:{int(port)}")
            for k, v in headers.items():
                conn.putheader(k, v)
            if framing == "chunked":
                conn.putheader("Transfer-Encoding", "chunked")
            elif framing == "length":
                conn.putheader("Content-Length", str(length))
            elif self.command in ("POST", "PUT", "PATCH"):
                conn.putheader("Content-Length", "0")
            conn.endheaders()
            # 请求体流式转发；同时监测上游是否提前返回错误/拒绝响应
            if framing in ("chunked", "length"):
                while True:
                    early, prefix = _proxy_early_response_ready(conn)
                    if early:
                        early_response = True
                        if prefix:
                            conn.sock = _ProxyPrefixedSocket(
                                conn.sock, prefix)
                        break
                    try:
                        chunk = reader.read_chunk()
                    except ValueError as e:
                        try:
                            conn.close()
                        except Exception:
                            pass
                        raise ValueError(str(e))
                    if chunk is None:
                        break
                    if framing == "chunked":
                        payload = (
                            (format(len(chunk), "X") + "\r\n").encode("ascii")
                            + chunk + b"\r\n")
                    else:
                        payload = chunk
                    try:
                        conn.send(payload)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        # 上游可能已给出 401/413/429/503 等早响应：继续读响应
                        early_response = True
                        break
                if not early_response and framing == "chunked":
                    try:
                        conn.send(b"0\r\n\r\n")
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        early_response = True
            resp = conn.getresponse()
            status = int(resp.status)
            if status in (301, 302, 303, 307, 308):
                self._json(502, {"ok": False, "error": "上游重定向被拒绝"})
                return
            up_headers = list(resp.getheaders() or ())
            up_cl = None
            up_te_chunked = False
            for k, v in up_headers:
                lk = str(k).lower()
                if lk == "transfer-encoding" and "chunked" in str(v).lower():
                    up_te_chunked = True
                if lk == "content-length":
                    try:
                        up_cl = int(str(v).strip())
                    except (TypeError, ValueError):
                        up_cl = None
            if up_te_chunked:
                up_cl = None
            no_body_status = (
                100 <= status < 200 or status in (204, 304))
            is_head = self.command == "HEAD"
            body_allowed = not is_head and not no_body_status
            http11 = str(self.request_version or "").upper() == "HTTP/1.1"
            send_length = (not no_body_status and up_cl is not None
                           and up_cl >= 0)
            send_chunked = (body_allowed and not send_length and http11)
            close_delimited = (body_allowed and not send_length
                               and not send_chunked)
            response_started = True
            if early_response:
                self.close_connection = True
            self.send_response(status, getattr(resp, "reason", None) or "")
            for k, v in up_headers:
                if str(k).lower() in _PROXY_RESPONSE_STRIP_HEADERS:
                    continue
                self.send_header(k, v)
            if send_length:
                self.send_header("Content-Length", str(up_cl))
            if send_chunked:
                self.send_header("Transfer-Encoding", "chunked")
            if close_delimited or early_response:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            if not body_allowed:
                return

            def _write_chunk(chunk):
                if send_chunked:
                    self.wfile.write(
                        (format(len(chunk), "X") + "\r\n").encode("ascii")
                        + chunk + b"\r\n")
                else:
                    self.wfile.write(chunk)

            sent_body = 0
            try:
                sent_body = _proxy_stream_response_body(
                    resp, _write_chunk)
            except Exception:
                sent_body = -1
            if (sent_body < 0
                    or (send_length and sent_body != up_cl)):
                # 响应头已发送后读上游/写客户端失败或 Content-Length 短读：
                # 直接断开，绝不补正常结束块；强制 RST 避免客户端当正常 EOF
                self.close_connection = True
                try:
                    self.connection.setsockopt(
                        socket.SOL_SOCKET, socket.SO_LINGER,
                        struct.pack("ii", 1, 0))
                except Exception:
                    pass
                return
            if send_chunked:
                self.wfile.write(b"0\r\n\r\n")
        except Exception as e:
            if not response_started:
                try:
                    self._json(502, {
                        "ok": False,
                        "error": f"代理 {port} 失败: {str(e)[:200]}"})
                except Exception:
                    pass
            self.close_connection = True
        finally:
            try:
                if resp is not None:
                    resp.close()
            except Exception:
                pass
            try:
                if conn is not None:
                    conn.close()
            except Exception:
                pass
            # 上游早响应（客户端可能仍在发送请求体）：短暂 drain，避免旧客户端
            # BrokenPipe；新中心流式 opener 会停止发送并关闭。设较短上限防止挂死
            if early_response and response_started and not reader.done:
                try:
                    self.connection.settimeout(min(30.0, float(
                        PROXY_STREAM_TIMEOUT)))
                except Exception:
                    pass
                reader.drain(timeout_s=30.0)
            if not self.close_connection:
                try:
                    self.connection.settimeout(self.timeout)
                except Exception:
                    pass

    def _proxy_route(self):
        base, sep, query = self.path.partition("?")
        m = re.match(r"^/agent/proxy/(\d{1,5})(/.*)?$", base)
        if not m:
            return False
        path = (m.group(2) or "/") + (("?" + query) if sep else "")
        self._proxy(int(m.group(1)), path)
        return True

    def _asset(self, p):
        u = urlsplit(self.path)
        qs = parse_qs(u.query)
        path = (qs.get("path") or [""])[0]
        ticket = (self.headers.get("X-Transfer-Ticket")
                  or (qs.get("ticket") or [""])[0] or "").strip()
        ip = self.client_address[0]
        if not path or not _ticket_ok(ticket, path, ip):
            self._json(403, {"ok": False, "error": "票据无效"})
            return
        real = os.path.realpath(path)
        if p == "/agent/asset/list":
            if not os.path.isdir(real):
                self._json(404, {"ok": False, "error": "目录不存在"})
                return
            self._json(200, {"ok": True, "files": _list_files(real)})
            return
        if p == "/agent/asset/file":
            if not os.path.isfile(real):
                self._json(404, {"ok": False, "error": "文件不存在"})
                return
            size = os.path.getsize(real)
            start, end = 0, size - 1
            rng = (self.headers.get("Range") or "").strip()
            if rng:
                m = re.match(r"bytes=(\d*)-(\d*)$", rng)
                if m:
                    if m.group(1):
                        start = int(m.group(1))
                        end = int(m.group(2) or (size - 1))
                    else:
                        start = max(0, size - int(m.group(2) or 0))
                        end = size - 1
                    if start > end or start >= size:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
            self.send_response(206 if rng else 200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with open(real, "rb") as f:
                f.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk = f.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            return
        self._json(404, {"ok": False, "error": "not found"})

    def do_GET(self):
        p0 = self.path.split("?", 1)[0]
        if p0.startswith("/agent/asset/"):
            self._asset(p0)
            return
        if not self._ok():
            self._json(401, {"ok": False, "error": "unauthorized"})
            return
        p = self.path.split("?", 1)[0]
        if p == "/agent/health":
            self._json(200, {"ok": True, "version": AGENT_VERSION,
                             "schema": SCHEMA_VERSION})
        elif p == "/agent/capabilities":
            self._json(200, {"ok": True, "schema": SCHEMA_VERSION,
                             "managed_gpus": _managed(), "gpus": _gpus(),
                             "proxy": True,
                             "update": bool(AGENT_CENTER),
                             "proxy_ports": sorted(_proxy_ports()),
                             "ops": ["gpu.list", "svc.status", "svc.start",
                                     "svc.stop", "comfy.status", "comfy.start",
                                     "comfy.stop", "comfy.restart",
                                     "docker.ps", "docker.start",
                                     "docker.stop", "docker.restart",
                                     "path.exists", "path.stat", "svc.health",
                                     "svc.logs", "proc.list", "gpu.processes",
                                     "sys.info", "agent.manifest",
                                     "ocr.status", "ocr.unload", "ocr.load"]})
        elif p == "/agent/status":
            self._json(200, {"ok": True, "schema": SCHEMA_VERSION,
                             "managed_gpus": _managed(), "gpus": _gpus(),
                             "resident": {}, "loading": [],
                             "services": _services_summary()})
        elif p == "/agent/services":
            self._json(200, {"ok": True, "services": _services_summary()})
        elif self._proxy_route():
            return
        else:
            self._json(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        if not self._ok():
            self._json(401, {"ok": False, "error": "unauthorized"})
            return
        if self._proxy_route():
            return
        if self.path.split("?", 1)[0] != "/agent/exec":
            self._json(404, {"ok": False, "error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if n <= 0 or n > MAX_BODY:
            self._json(400, {"ok": False, "error": "body 缺失或过大"})
            return
        try:
            req = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except Exception:
            self._json(400, {"ok": False, "error": "JSON 不合法"})
            return
        if not isinstance(req, dict):
            self._json(400, {"ok": False, "error": "JSON 必须是对象"})
            return
        if not _EXEC_SEM.acquire(timeout=30):
            self._json(503, {"ok": False, "error": "执行并发已满，稍后重试"})
            return
        try:
            out = _exec(req.get("op"), req)
        except ValueError as e:
            self._json(400, {"ok": False, "error": str(e)})
            return
        except Exception as e:
            self._json(500, {"ok": False, "error": str(e)[:300]})
            return
        finally:
            _EXEC_SEM.release()
        body: dict = {"ok": True}
        body.update(out)
        self._json(200, body)

    def log_message(self, format, *args):
        return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5578)
    args = ap.parse_args()
    if not _ocr_control_url_ok():
        print(f"拒绝启动：IMAGEHUB_OCR_CONTROL_URL 必须是带端口的回环地址，"
              f"当前为 {OCR_CONTROL_URL!r}", flush=True)
        sys.exit(2)
    if AUTO_UPDATE and AGENT_CENTER and TOKEN:
        _refresh_manifest()
        threading.Thread(target=_manifest_loop, daemon=True,
                         name="agent-manifest").start()
    if AUTO_UPDATE and AGENT_CENTER:
        threading.Thread(target=_update_loop, daemon=True,
                         name="agent-update").start()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"agent listening on {args.host}:{args.port} "
          f"schema={SCHEMA_VERSION}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
