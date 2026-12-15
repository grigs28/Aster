#!/usr/bin/env python3
"""部署空闲闸门 CLI（0.39.68，仅标准库）。

子命令：
- engage: 通过中心 API drain 启用非 local 节点，可选经 SSH 为 OCR 端口添加临时
  iptables REJECT 规则，并把实际动作写入 0600 状态文件。
- verify: 轮询中心 /api/cluster/deploy-gate/status，连续 samples 次
  ok=true 且 idle=true 才成功。
- release: 按状态文件恢复 drain=false 并删除 OCR 防火墙规则，全部成功才删除
  状态文件。

安全边界：
- 仅允许 https://，TLS 证书校验始终开启（--ca 可指定 CA），禁止重定向；
- 管理员令牌只放在 X-Admin-Token 请求头，不写入状态/日志/输出；
- 不提供 insecure/跳过校验选项，不执行用户提供的任意命令；
- SSH 仅运行由固定 iptables 参数经 shlex.join 构造的远程命令。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import re
import secrets
import shlex
import ssl
import stat as statmod
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_STATE_FILE = "/run/aster/deploy-gate.json"
DEFAULT_OCR_PORTS = "5555,5562"
DEFAULT_HTTP_TIMEOUT = 30.0
DEFAULT_VERIFY_SAMPLES = 3
DEFAULT_VERIFY_INTERVAL = 2.0
DEFAULT_VERIFY_TIMEOUT = 300.0
MAX_RESPONSE_BYTES = 4 * 1024 * 1024

_HOST_RE = re.compile(r"^[A-Za-z0-9_.@-]+$")
_COMMENT_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_SID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_PORT_TOKEN_RE = re.compile(r"^[0-9]+$")

# 可在测试中替换的模块级注入点。
sleep_fn = time.sleep
clock_fn = time.monotonic


class CliError(Exception):
    """可安全展示给用户的错误（不得包含令牌/请求头等秘密）。"""


class Reporter:
    """统一输出并兜底脱敏管理员令牌。"""

    def __init__(self, token: str = "", out=None, err=None):
        self._token = str(token or "")
        self.out = out if out is not None else sys.stdout
        self.err = err if err is not None else sys.stderr

    def clean(self, message) -> str:
        text = str(message)
        if self._token:
            text = text.replace(self._token, "***")
        return text

    def info(self, message):
        print(self.clean(message), file=self.out)

    def error(self, message):
        print(self.clean(message), file=self.err)


def validate_center_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise CliError("--center-url 不能为空")
    raw = url.strip()
    if any(ch.isspace() for ch in raw):
        raise CliError("--center-url 含非法空白字符")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme.lower() != "https":
        raise CliError("--center-url 必须使用 https://（拒绝明文 HTTP）")
    if not parsed.netloc or not parsed.hostname:
        raise CliError("--center-url 缺少主机名")
    if parsed.username is not None or parsed.password is not None:
        raise CliError("--center-url 不允许包含用户名或密码")
    if parsed.query or parsed.fragment:
        raise CliError("--center-url 不允许包含 query/fragment")
    try:
        port = parsed.port
    except ValueError:
        raise CliError("--center-url 端口非法")
    if port is not None and not (1 <= port <= 65535):
        raise CliError("--center-url 端口非法")
    path = parsed.path.rstrip("/")
    return urllib.parse.urlunsplit(("https", parsed.netloc, path, "", ""))


def build_ssl_context(ca: str | None = None) -> ssl.SSLContext:
    """仅创建校验型 SSLContext；绝不关闭证书校验或主机名校验。"""
    if ca:
        try:
            ctx = ssl.create_default_context(cafile=ca)
        except (OSError, ssl.SSLError, ValueError) as exc:
            raise CliError(f"无法加载 CA 文件: {type(exc).__name__}")
    else:
        ctx = ssl.create_default_context()
    if isinstance(ctx, ssl.SSLContext):
        if ctx.verify_mode != ssl.CERT_REQUIRED:
            raise CliError("TLS 证书校验未开启")
        if not ctx.check_hostname:
            raise CliError("TLS 主机名校验未开启")
    return ctx


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """禁止任何 HTTP 重定向（返回 None 会让 urllib 抛出 HTTPError）。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


def build_https_opener(context: ssl.SSLContext) -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPSHandler(context=context),
        _NoRedirect(),
    )


class HttpClient:
    """可替换的最小 HTTPS JSON 客户端（令牌只进入请求头）。"""

    def __init__(self, center_url: str, admin_token: str, ca: str | None = None,
                 timeout: float = DEFAULT_HTTP_TIMEOUT):
        self.base_url = validate_center_url(center_url)
        if not admin_token:
            raise CliError("缺少管理员令牌（--admin-token 或 IMAGEHUB_ADMIN_TOKEN）")
        self._token = str(admin_token)
        self.timeout = float(timeout)
        self.context = build_ssl_context(ca)
        self.opener = build_https_opener(self.context)

    def request(self, method: str, path: str, body=None, timeout: float | None = None):
        """返回 (status, data)。data 为解析后的 JSON 对象，解析失败时为文本。"""
        if not isinstance(path, str) or not path.startswith("/"):
            raise CliError("内部错误：非法 API 路径")
        url = self.base_url + path
        data = None
        headers = {"Accept": "application/json", "X-Admin-Token": self._token}
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        req_timeout = self.timeout if timeout is None else float(timeout)
        try:
            with self.opener.open(req, timeout=req_timeout) as resp:
                status = getattr(resp, "status", None) or resp.getcode()
                raw = resp.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            status = exc.code
            try:
                raw = exc.read(MAX_RESPONSE_BYTES + 1)
            except Exception:
                raw = b""
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
        except Exception as exc:
            # 只暴露异常类型，避免异常文本意外携带敏感值。
            raise CliError(f"请求失败（{type(exc).__name__}）") from None
        if len(raw) > MAX_RESPONSE_BYTES:
            raise CliError("响应体过大")
        text = raw.decode("utf-8", errors="replace")
        if not text:
            parsed = None
        else:
            try:
                parsed = json.loads(text)
            except (ValueError, TypeError):
                parsed = text
        return int(status), parsed


# ---------------------------- SSH / iptables ----------------------------

def default_ssh_runner(host: str, remote_cmd: str):
    try:
        return subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, remote_cmd],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        raise CliError("SSH 执行超时")
    except OSError as exc:
        raise CliError(f"SSH 启动失败（{type(exc).__name__}）")


# 可替换的 SSH runner：callable(host, remote_cmd) -> 具 returncode/stdout/stderr 的对象。
ssh_runner = default_ssh_runner


def validate_ssh_host(host: str) -> str:
    if not isinstance(host, str) or not host:
        raise CliError("--ocr-ssh 主机不能为空")
    if len(host) > 253 or not _HOST_RE.fullmatch(host) or host.startswith("-"):
        raise CliError("--ocr-ssh 仅允许 [A-Za-z0-9_.@-]+ 且不能以 - 开头")
    return host


def parse_ports(value) -> list[int]:
    if not isinstance(value, str) or not value.strip():
        raise CliError("--ocr-ports 不能为空")
    ports: list[int] = []
    for part in value.split(","):
        token = part.strip()
        if not _PORT_TOKEN_RE.fullmatch(token):
            raise CliError("--ocr-ports 必须是逗号分隔的整数端口")
        port = int(token)
        if not (1 <= port <= 65535):
            raise CliError("--ocr-ports 端口需在 1..65535")
        if port not in ports:
            ports.append(port)
    if not ports:
        raise CliError("--ocr-ports 至少需要一个端口")
    return ports


def _iptables_rule_args(port: int, comment: str) -> list[str]:
    return [
        "!", "-i", "lo", "-p", "tcp", "--dport", str(port),
        "-m", "conntrack", "--ctstate", "NEW",
        "-m", "comment", "--comment", comment,
        "-j", "REJECT", "--reject-with", "tcp-reset",
    ]


def build_ocr_install_command(port: int, comment: str) -> str:
    tokens = _iptables_rule_args(port, comment)
    check = shlex.join(["iptables", "-C", "INPUT", *tokens])
    insert = shlex.join(["iptables", "-I", "INPUT", "1", *tokens])
    # -C 存在则跳过，否则 -I INPUT 1；两个 iptables 命令均由 shlex.join 构造。
    return f"{check} >/dev/null 2>&1 || {insert}"


def build_ocr_remove_command(port: int, comment: str) -> str:
    tokens = _iptables_rule_args(port, comment)
    check = shlex.join(["iptables", "-C", "INPUT", *tokens])
    delete = shlex.join(["iptables", "-D", "INPUT", *tokens])
    # 只忽略明确、锚定的“规则不存在”；权限/锁/不存在二进制均 fail-closed。
    absent = (
        "printf '%s\\n' \"$out\" | "
        "grep -Eiq '^(iptables|ip6tables)( [^:]*)?: "
        "(Bad rule( |$)|No chain/target/match by that name\\.?$)'"
    )
    return (
        "command -v iptables >/dev/null 2>&1 || "
        "{ printf '%s\\n' 'iptables 不可用' >&2; exit 127; }; "
        f"if out=$({check} 2>&1); then {delete}; "
        f"else rc=$?; if {absent}; then exit 0; "
        f"else printf '%s\\n' \"$out\" >&2; exit \"$rc\"; fi; fi"
    )


def _runner_failure_summary(proc, clean=None) -> str:
    code = getattr(proc, "returncode", None)
    text = ""
    for attr in ("stderr", "stdout"):
        val = getattr(proc, attr, "") or ""
        if isinstance(val, bytes):
            val = val.decode("utf-8", errors="replace")
        val = str(val).strip()
        if val:
            # 先完整脱敏再截断，避免错误摘要残留令牌前缀。
            if clean is not None:
                val = clean(val)
            text = val.splitlines()[0][:160]
            break
    return f"rc={code}" + (f" {text}" if text else "")


def _run_remote(runner, host: str, remote_cmd: str, reporter=None):
    try:
        proc = runner(host, remote_cmd)
    except CliError:
        raise
    except Exception as exc:
        raise CliError(f"SSH 执行失败（{type(exc).__name__}）")
    rc = getattr(proc, "returncode", 1)
    if rc != 0:
        clean = reporter.clean if reporter is not None else None
        raise CliError(
            f"SSH 命令失败: {_runner_failure_summary(proc, clean)}")
    return proc


def _install_ocr_rules(runner, host: str, ports: list[int], comment: str,
                       reporter: Reporter, installed: list[int]):
    for port in ports:
        cmd = build_ocr_install_command(port, comment)
        _run_remote(runner, host, cmd, reporter)
        installed.append(port)
        reporter.info(f"[engage] 已确保 OCR 端口 {port} 临时阻断规则（comment={comment}）")


def _remove_ocr_rules(runner, host: str, ports: list[int], comment: str,
                      reporter: Reporter | None = None) -> list[tuple[int, str]]:
    failures: list[tuple[int, str]] = []
    for port in ports:
        cmd = build_ocr_remove_command(port, comment)
        try:
            _run_remote(runner, host, cmd, reporter)
            if reporter is not None:
                reporter.info(f"[release] 已移除 OCR 端口 {port} 临时阻断规则")
        except CliError as exc:
            failures.append((port, str(exc)))
    return failures


# ---------------------------- 状态文件 ----------------------------

def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z")


def write_state_atomic(path: str, state: dict):
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path) or "."
    if not os.path.isdir(parent):
        try:
            os.makedirs(parent, mode=0o700, exist_ok=True)
        except OSError as exc:
            raise CliError(f"状态文件目录不可用（{type(exc).__name__}）")
    try:
        pst = os.stat(parent)
        if pst.st_mode & 0o022 or pst.st_uid != os.geteuid():
            raise CliError("状态文件目录必须为当前用户所有且禁止组/其他用户写入")
    except OSError:
        raise CliError("状态文件目录不可读")
    fd = -1
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(prefix=".aster-deploy-gate-", dir=parent)
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            json.dump(state, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, abs_path)
        tmp = None
    except CliError:
        raise
    except OSError as exc:
        raise CliError(f"写入状态文件失败（{type(exc).__name__}）")
    finally:
        if fd != -1:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _validate_state(state) -> dict:
    if not isinstance(state, dict):
        raise CliError("状态文件格式错误：需要 JSON 对象")
    drained = state.get("drained_servers")
    if not isinstance(drained, list) or any(
            not isinstance(sid, str) or not sid or sid == "local"
            or not _SID_RE.fullmatch(sid) for sid in drained):
        raise CliError("状态文件格式错误：drained_servers 非法")
    host = state.get("ocr_ssh")
    ports = state.get("ocr_ports")
    comment = state.get("comment")
    if host is not None:
        validate_ssh_host(host)
        if not isinstance(ports, list) or not ports:
            raise CliError("状态文件格式错误：ocr_ports 非法")
        clean_ports: list[int] = []
        for port in ports:
            if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
                raise CliError("状态文件格式错误：ocr_ports 含非法端口")
            clean_ports.append(port)
        if not isinstance(comment, str) or not _COMMENT_RE.fullmatch(comment):
            raise CliError("状态文件格式错误：comment 非法")
        ports = clean_ports
    else:
        if ports not in (None, []):
            raise CliError("状态文件格式错误：缺少 ocr_ssh 但存在 ocr_ports")
        ports = []
        comment = None
    return {
        "drained_servers": list(drained),
        "ocr_ssh": host,
        "ocr_ports": list(ports),
        "comment": comment,
    }


def read_state(path: str) -> dict:
    fd = None
    try:
        # 禁止软链/非普通文件；只允许当前用户私有文件。
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        st = os.fstat(fd)
        if (not statmod.S_ISREG(st.st_mode)
                or st.st_uid != os.geteuid()
                or (st.st_mode & 0o077)):
            raise CliError("状态文件必须是当前用户所有、权限 0600 的普通文件")
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            fd = None
            raw = handle.read(MAX_RESPONSE_BYTES + 1)
    except CliError:
        raise
    except OSError as exc:
        raise CliError(f"读取状态文件失败（{type(exc).__name__}）")
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
    if len(raw) > MAX_RESPONSE_BYTES:
        raise CliError("状态文件过大")
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        raise CliError("状态文件不是合法 JSON")
    return _validate_state(data)


# ---------------------------- HTTP 辅助 ----------------------------

def _request_checked(client, method: str, path: str, body=None, timeout=None,
                     purpose: str = "") -> tuple[int, object]:
    try:
        status, data = client.request(method, path, body, timeout)
    except CliError:
        raise
    except Exception as exc:
        raise CliError(f"{purpose or '请求'}失败（{type(exc).__name__}）")
    if not isinstance(status, int):
        raise CliError(f"{purpose or '请求'}响应状态非法")
    if not (200 <= status < 300):
        raise CliError(f"{purpose or '请求'}失败：HTTP {status}")
    return status, data


def _ok_false(data) -> bool:
    return isinstance(data, dict) and data.get("ok") is False


def _quote_sid(sid: str) -> str:
    return urllib.parse.quote(sid, safe="")


# ---------------------------- 子命令实现 ----------------------------

def do_engage(client, state_file: str, servers_arg: str | None, ocr_ssh: str | None,
              ocr_ports_arg: str, no_ocr_block: bool, runner, reporter: Reporter,
              http_timeout: float | None = None) -> int:
    # 参数校验先于任何副作用。
    if ocr_ssh is not None and no_ocr_block:
        raise CliError("--ocr-ssh 与 --no-ocr-block 不能同时指定")
    if ocr_ssh is None and not no_ocr_block:
        raise CliError("必须指定 --ocr-ssh HOST 或 --no-ocr-block（避免静默遗漏 OCR 直连）")
    ocr_host = validate_ssh_host(ocr_ssh) if ocr_ssh is not None else None
    ocr_ports = parse_ports(ocr_ports_arg) if ocr_host is not None else []
    if os.path.lexists(state_file):
        raise CliError(f"状态文件已存在，请先执行 release: {state_file}")

    requested_ids: list[str] | None = None
    if servers_arg is not None:
        requested_ids = []
        for part in servers_arg.split(","):
            sid = part.strip()
            if not sid:
                raise CliError("--servers 格式错误：包含空项")
            if sid not in requested_ids:
                requested_ids.append(sid)

    _, data = _request_checked(client, "GET", "/api/servers", timeout=http_timeout,
                               purpose="获取服务器列表")
    if not isinstance(data, dict) or not isinstance(data.get("servers"), list):
        raise CliError("服务器列表响应格式错误")
    servers = [s for s in data["servers"] if isinstance(s, dict) and isinstance(s.get("id"), str)]

    def is_local(s: dict) -> bool:
        return s.get("id") == "local" or s.get("local") is True

    by_id = {s["id"]: s for s in servers}
    if requested_ids is not None:
        targets: list[dict] = []
        for sid in requested_ids:
            srv = by_id.get(sid)
            if srv is None:
                raise CliError(f"指定服务器不存在: {sid}")
            if is_local(srv):
                raise CliError("不能对 local 服务器执行 drain")
            targets.append(srv)
    else:
        targets = [s for s in servers
                   if not is_local(s) and bool(s.get("enabled", True))]

    need_drain = [s["id"] for s in targets if s.get("drain") is not True]
    run = runner if runner is not None else ssh_runner
    comment = f"aster-idle-gate-{secrets.token_hex(4)}" if ocr_host is not None else None

    # 写前状态（WAL）：在任何副作用前记录所有计划恢复对象。
    # 即使服务端已执行但响应丢失、SSH 超时或进程被中断，release 仍有恢复清单；
    # 回滚全部成功后才删除状态文件，任何清理失败都保留它。
    state = {
        "drained_servers": list(need_drain),
        "ocr_ssh": ocr_host,
        "ocr_ports": list(ocr_ports) if ocr_host is not None else [],
        "comment": comment,
        "created_at": _utc_now_iso(),
    }
    write_state_atomic(state_file, state)

    rollback_failed = False

    def rollback():
        nonlocal rollback_failed
        if ocr_host is not None and ocr_ports and comment:
            failures = _remove_ocr_rules(run, ocr_host, ocr_ports, comment)
            for port, detail in failures:
                rollback_failed = True
                reporter.error(f"[engage] 回滚 OCR 端口 {port} 规则失败: {detail}")
        for sid in need_drain:
            try:
                _, pdata = _request_checked(
                    client, "PATCH", f"/api/servers/{_quote_sid(sid)}",
                    {"drain": False}, timeout=http_timeout, purpose="回滚 drain")
                if _ok_false(pdata):
                    raise CliError("服务端返回 ok=false")
            except Exception as exc:
                rollback_failed = True
                detail = str(exc) if isinstance(exc, CliError) else type(exc).__name__
                reporter.error(f"[engage] 回滚服务器 {sid} drain=false 失败: {detail}")

    try:
        for sid in need_drain:
            _, pdata = _request_checked(
                client, "POST", f"/api/servers/{_quote_sid(sid)}/drain",
                None, timeout=http_timeout, purpose=f"drain 服务器 {sid}")
            if _ok_false(pdata):
                raise CliError(f"drain 服务器 {sid} 返回 ok=false")
            reporter.info(f"[engage] 已 drain 服务器 {sid}")
        if ocr_host is not None:
            assert comment is not None
            _install_ocr_rules(run, ocr_host, ocr_ports, comment, reporter, [])
        reporter.info(
            f"[engage] 完成：drained={len(need_drain)}，"
            f"ocr={'blocked' if ocr_host else 'not-blocked'}，状态文件={state_file}")
        return 0
    except Exception:
        rollback()
        if rollback_failed:
            reporter.error(f"[engage] 回滚未全部成功，保留恢复状态: {state_file}")
        else:
            try:
                os.unlink(state_file)
            except OSError as exc:
                reporter.error(
                    f"[engage] 回滚完成但删除状态文件失败（{type(exc).__name__}）: {state_file}")
        raise


def _safe_scalar(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return str(value)
    if isinstance(value, str):
        return value[:80]
    return type(value).__name__


def _format_reasons(data, clean=None) -> str:
    if not isinstance(data, dict):
        return "响应不是 JSON 对象"
    reasons = data.get("reasons")
    if isinstance(reasons, list):
        items = []
        for item in reasons[:10]:
            # 先完整脱敏，再截断，避免截断后只剩令牌前缀而无法识别。
            value = clean(item) if clean is not None else item
            if isinstance(value, (str, int, float, bool)) or value is None:
                items.append(_safe_scalar(value))
            else:
                items.append(type(value).__name__)
        text = "reasons=" + ",".join(items)
        if len(reasons) > 10:
            text += f"...(+{len(reasons) - 10})"
        return text
    return f"ok={_safe_scalar(data.get('ok'))} idle={_safe_scalar(data.get('idle'))}"


def _valid_verify_payload(status, data) -> bool:
    return (isinstance(status, int) and 200 <= status < 300
            and isinstance(data, dict)
            and data.get("ok") is True
            and data.get("idle") is True)


def do_verify(client, samples: int, interval: float, timeout: float,
              reporter: Reporter, sleep=None, clock=None,
              http_timeout: float | None = None) -> int:
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise CliError("--samples 需为 >=1 的整数")
    if not math.isfinite(interval) or interval < 0:
        raise CliError("--interval 需为 >=0 的有限数字")
    if not math.isfinite(timeout) or timeout < 0:
        raise CliError("--timeout 需为 >=0 的有限数字")
    sleep_impl = sleep if sleep is not None else sleep_fn
    clock_impl = clock if clock is not None else clock_fn
    start = clock_impl()
    deadline = start + timeout
    consecutive = 0
    attempts = 0
    while True:
        attempts += 1
        now = clock_impl()
        remaining = deadline - now
        if timeout > 0 and remaining <= 0:
            reporter.error(
                f"[verify] 超时：{timeout}s 内未连续 {samples} 次空闲"
                f"（当前连续 {consecutive} 次，尝试 {attempts - 1} 次）")
            return 1
        # timeout=0 定义为一次立即探测；仍会在响应返回后按 deadline 拒绝。
        req_timeout = http_timeout
        if timeout > 0:
            base_timeout = (DEFAULT_HTTP_TIMEOUT if http_timeout is None
                            else float(http_timeout))
            req_timeout = min(base_timeout, max(0.001, remaining))
        try:
            status, data = client.request(
                "GET", "/api/cluster/deploy-gate/status", None, req_timeout)
        except Exception as exc:
            consecutive = 0
            if isinstance(exc, CliError):
                detail = str(exc)
            else:
                detail = type(exc).__name__
            reporter.error(f"[verify] 第 {attempts} 次采样失败：{detail}")
        else:
            valid = _valid_verify_payload(status, data)
            if valid:
                # 响应到达后先检查总超时；晚于 deadline 的成功不得放行。
                now = clock_impl()
                if now >= deadline:
                    reporter.error(
                        f"[verify] 超时：{timeout}s 内未连续 {samples} 次空闲"
                        f"（当前连续 {consecutive} 次，尝试 {attempts} 次）")
                    return 1
                consecutive += 1
                reporter.info(
                    f"[verify] 第 {attempts} 次采样空闲（连续 {consecutive}/{samples}）："
                    f"active_forwards={_safe_scalar(data.get('active_forwards'))} "
                    f"active_leases={_safe_scalar(data.get('active_leases'))} "
                    f"waiting={_safe_scalar(data.get('waiting'))}")
                if consecutive >= samples:
                    reporter.info(f"[verify] 已连续 {samples} 次确认空闲")
                    return 0
            else:
                consecutive = 0
                if isinstance(status, int) and not (200 <= status < 300):
                    detail = f"HTTP {status} {_format_reasons(data, reporter.clean)}"
                else:
                    detail = _format_reasons(data, reporter.clean)
                reporter.error(
                    f"[verify] 第 {attempts} 次采样未空闲（连续计数清零）：{detail}")

        now = clock_impl()
        if now >= deadline:
            reporter.error(
                f"[verify] 超时：{timeout}s 内未连续 {samples} 次空闲"
                f"（当前连续 {consecutive} 次，尝试 {attempts} 次）")
            return 1
        delay = interval
        remaining = deadline - now
        if delay > remaining:
            delay = remaining
        if delay > 0:
            sleep_impl(delay)


def do_release(client, state_file: str, runner, reporter: Reporter,
               http_timeout: float | None = None) -> int:
    state = read_state(state_file)
    drained = state["drained_servers"]
    host = state["ocr_ssh"]
    ports = state["ocr_ports"]
    comment = state["comment"]
    run = runner if runner is not None else ssh_runner
    failed = False

    # 先验证服务器仍存在且属于当前中心，再执行任何恢复动作。
    # 状态文件中的 sid 不可直接变成管理 PATCH 目标。
    for sid in drained:
        _request_checked(
            client, "GET", f"/api/servers/{_quote_sid(sid)}/status",
            None, timeout=http_timeout, purpose=f"校验服务器 {sid}")

    for sid in drained:
        try:
            _, pdata = _request_checked(
                client, "PATCH", f"/api/servers/{_quote_sid(sid)}",
                {"drain": False}, timeout=http_timeout,
                purpose=f"恢复服务器 {sid} drain=false")
            if _ok_false(pdata):
                raise CliError(f"恢复服务器 {sid} 返回 ok=false")
            reporter.info(f"[release] 已恢复服务器 {sid} drain=false")
        except Exception as exc:
            failed = True
            detail = str(exc) if isinstance(exc, CliError) else type(exc).__name__
            reporter.error(f"[release] 恢复服务器 {sid} 失败: {detail}")

    if host is not None and comment is not None:
        failures = _remove_ocr_rules(run, host, ports, comment, reporter)
        if failures:
            failed = True
            for port, detail in failures:
                reporter.error(f"[release] 移除 OCR 端口 {port} 规则失败: {detail}")

    if failed:
        reporter.error(f"[release] 部分失败，保留状态文件以便重试: {state_file}")
        return 1
    try:
        os.unlink(state_file)
    except OSError as exc:
        reporter.error(f"[release] 删除状态文件失败（{type(exc).__name__}）: {state_file}")
        return 1
    reporter.info(f"[release] 全部恢复完成并删除状态文件: {state_file}")
    return 0


# ---------------------------- CLI 入口 ----------------------------

class _ArgParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        kwargs["allow_abbrev"] = False
        super().__init__(*args, **kwargs)

    def error(self, message):
        # 不回显未知参数，防止把误放在参数里的密钥写入日志。
        raise CliError("参数错误：请使用 --help 查看用法")


def build_parser() -> argparse.ArgumentParser:
    parser = _ArgParser(
        prog="deploy_idle_gate.py",
        description="部署空闲闸门 CLI（engage / verify / release，仅 HTTPS + CA 校验）",
    )
    parser.add_argument("--center-url", required=False,
                        help="中心地址，必须是 https:// URL")
    parser.add_argument("--admin-token", default=None,
                        help="管理员令牌（默认读取环境变量 IMAGEHUB_ADMIN_TOKEN；不会打印）")
    parser.add_argument("--ca", default=None,
                        help="自定义 CA 证书文件路径（始终开启证书与主机名校验）")
    parser.add_argument("--state-file", default=DEFAULT_STATE_FILE,
                        help=f"状态文件路径（默认 {DEFAULT_STATE_FILE}，权限 0600）")
    parser.add_argument("--timeout", dest="http_timeout", type=float,
                        default=DEFAULT_HTTP_TIMEOUT,
                        help=f"单次 HTTP 请求超时秒数（默认 {DEFAULT_HTTP_TIMEOUT:g}）")

    sub = parser.add_subparsers(dest="command", required=True)

    engage = sub.add_parser("engage", help="drain 服务器并可选阻断 OCR 端口")
    engage.add_argument("--servers", default=None,
                        help="逗号分隔的指定服务器 id（缺省选择启用且非 local 的服务器）")
    engage.add_argument("--ocr-ssh", default=None,
                        help="通过 SSH 在目标主机安装 OCR 端口临时 iptables REJECT 规则")
    engage.add_argument("--ocr-ports", default=DEFAULT_OCR_PORTS,
                        help=f"OCR 端口，逗号分隔（默认 {DEFAULT_OCR_PORTS}）")
    engage.add_argument("--no-ocr-block", action="store_true",
                        help="显式声明不阻断 OCR 直连端口（与 --ocr-ssh 二选一）")

    verify = sub.add_parser("verify", help="轮询 deploy-gate 状态确认空闲")
    verify.add_argument("--samples", type=int, default=DEFAULT_VERIFY_SAMPLES,
                        help=f"连续成功采样次数（默认 {DEFAULT_VERIFY_SAMPLES}）")
    verify.add_argument("--interval", type=float, default=DEFAULT_VERIFY_INTERVAL,
                        help=f"采样间隔秒数（默认 {DEFAULT_VERIFY_INTERVAL:g}）")
    verify.add_argument("--timeout", dest="verify_timeout", type=float,
                        default=DEFAULT_VERIFY_TIMEOUT,
                        help=f"采样总超时秒数（默认 {DEFAULT_VERIFY_TIMEOUT:g}）")

    sub.add_parser("release", help="按状态文件恢复 drain 与 OCR 防火墙规则")
    return parser


def _pre_scan_token(argv) -> str:
    token = os.environ.get("IMAGEHUB_ADMIN_TOKEN", "")
    if argv is None:
        argv = sys.argv[1:]
    items = list(argv)
    for idx, item in enumerate(items):
        if item == "--admin-token" and idx + 1 < len(items):
            token = items[idx + 1]
        elif isinstance(item, str) and item.startswith("--admin-token="):
            token = item.split("=", 1)[1]
    return token


def main(argv=None, *, client=None, runner=None, sleep=None, clock=None,
         out=None, err=None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 0
    except CliError as exc:
        parse_reporter = Reporter(_pre_scan_token(argv), out=out, err=err)
        parse_reporter.error(f"错误: {exc}")
        return 2

    token = args.admin_token if args.admin_token is not None else os.environ.get(
        "IMAGEHUB_ADMIN_TOKEN", "")
    reporter = Reporter(token, out=out, err=err)
    try:
        if not token:
            raise CliError("缺少管理员令牌（--admin-token 或 IMAGEHUB_ADMIN_TOKEN）")
        center_url = validate_center_url(args.center_url)
        http_timeout = float(args.http_timeout)
        if not math.isfinite(http_timeout) or http_timeout <= 0:
            raise CliError("--timeout 需为 >0 的有限数字")
        if client is None:
            client = HttpClient(center_url, token, ca=args.ca, timeout=http_timeout)

        if args.command == "engage":
            return do_engage(
                client, args.state_file, args.servers, args.ocr_ssh,
                args.ocr_ports, args.no_ocr_block, runner, reporter,
                http_timeout=http_timeout)
        if args.command == "verify":
            return do_verify(
                client, args.samples, args.interval, args.verify_timeout,
                reporter, sleep=sleep, clock=clock, http_timeout=http_timeout)
        if args.command == "release":
            return do_release(client, args.state_file, runner, reporter,
                              http_timeout=http_timeout)
        raise CliError("未知子命令")
    except CliError as exc:
        reporter.error(f"错误: {exc}")
        return 1
    except Exception as exc:
        # 不输出异常文本，防止意外泄漏令牌或其他敏感内容。
        reporter.error(f"错误: 未预期异常（{type(exc).__name__}）")
        return 1


if __name__ == "__main__":
    sys.exit(main())
