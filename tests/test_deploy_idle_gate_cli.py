"""部署空闲闸门 Task 2：CLI tools/deploy_idle_gate.py 单元测试。

全部使用可注入 fake HTTP client / SSH runner / sleep / clock，不联网、不真实
sleep、不调用真实 ssh/iptables。
"""

import importlib.util
import io
import json
import os
import pathlib
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from types import SimpleNamespace
from unittest import mock

MODULE_PATH = pathlib.Path(__file__).resolve().parents[1] / "tools" / "deploy_idle_gate.py"
_spec = importlib.util.spec_from_file_location("deploy_idle_gate_cli_mod", MODULE_PATH)
dg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dg)

TOKEN = "secret-admin-token-20261215"
COMMENT_RE = re.compile(r"^aster-idle-gate-[0-9a-f]{8}$")


class FakeClient:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def request(self, method, path, body=None, timeout=None):
        self.calls.append({"method": method, "path": path, "body": body, "timeout": timeout})
        result = self.handler(method, path, body)
        if isinstance(result, Exception):
            raise result
        return result


class QueueClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, path, body=None, timeout=None):
        self.calls.append({"method": method, "path": path, "body": body, "timeout": timeout})
        if not self.responses:
            raise AssertionError("unexpected extra HTTP request")
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class FakeRunner:
    def __init__(self, results=None):
        self.results = list(results or [])
        self.calls = []

    def __call__(self, host, remote_cmd):
        self.calls.append((host, remote_cmd))
        if self.results:
            result = self.results.pop(0)
            if isinstance(result, Exception):
                raise result
            return result
        return SimpleNamespace(returncode=0, stdout="", stderr="")


class FakeClock:
    def __init__(self, start=0.0):
        self.t = float(start)
        self.sleeps = []

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.t += seconds


def run_cli(argv, *, client=None, runner=None, clock=None, sleep=None):
    out, err = io.StringIO(), io.StringIO()
    if clock is None:
        clock = FakeClock()
    if sleep is None:
        sleep = clock.sleep
    code = dg.main(
        argv, client=client, runner=runner, sleep=sleep, clock=clock,
        out=out, err=err,
    )
    return code, out.getvalue(), err.getvalue()


def base_argv(center_url="https://center.example:5569"):
    return ["--center-url", center_url, "--admin-token", TOKEN]


def expected_rule_tokens(port, comment):
    return [
        "!", "-i", "lo", "-p", "tcp", "--dport", str(port),
        "-m", "conntrack", "--ctstate", "NEW",
        "-m", "comment", "--comment", comment,
        "-j", "REJECT", "--reject-with", "tcp-reset",
    ]


class UrlAndTlsTests(unittest.TestCase):
    def test_http_url_rejected_before_any_request(self):
        client = FakeClient(lambda *a: AssertionError("should not request"))
        code, out, err = run_cli(
            ["--center-url", "http://center.example:5569", "--admin-token", TOKEN, "verify"],
            client=client,
        )
        self.assertNotEqual(code, 0)
        self.assertIn("https", err)
        self.assertEqual(client.calls, [])
        self.assertNotIn(TOKEN, out + err)

    def test_center_url_validation_normalizes_and_rejects_credentials(self):
        self.assertEqual(
            dg.validate_center_url("https://center.example:5569/"),
            "https://center.example:5569",
        )
        with self.assertRaises(dg.CliError):
            dg.validate_center_url("ftp://center.example")
        with self.assertRaises(dg.CliError):
            dg.validate_center_url("https://user:pass@center.example")
        with self.assertRaises(dg.CliError):
            dg.validate_center_url("not-a-url")

    def test_ca_context_uses_cafile_and_never_disables_verification(self):
        sentinel = object()
        with mock.patch.object(dg.ssl, "create_default_context", return_value=sentinel) as mocked:
            ctx = dg.build_ssl_context("/tmp/custom-ca.pem")
        mocked.assert_called_once_with(cafile="/tmp/custom-ca.pem")
        self.assertIs(ctx, sentinel)

        with mock.patch.object(dg.ssl, "create_default_context", return_value=sentinel) as mocked:
            ctx = dg.build_ssl_context(None)
        mocked.assert_called_once_with()
        self.assertIs(ctx, sentinel)

        real_ctx = dg.build_ssl_context(None)
        self.assertEqual(real_ctx.verify_mode, dg.ssl.CERT_REQUIRED)
        self.assertTrue(real_ctx.check_hostname)

        with self.assertRaises(dg.CliError):
            dg.build_ssl_context("/nonexistent/aster-ca-does-not-exist.pem")

    def test_opener_disables_redirects_and_uses_ssl_context(self):
        ctx = dg.build_ssl_context(None)
        opener = dg.build_https_opener(ctx)
        self.assertTrue(any(isinstance(h, dg._NoRedirect) for h in opener.handlers))
        tls_handlers = [h for h in opener.handlers if isinstance(h, urllib.request.HTTPSHandler)]
        self.assertEqual(len(tls_handlers), 1)
        self.assertIs(tls_handlers[0]._context, ctx)
        self.assertIsNone(
            dg._NoRedirect().redirect_request(None, None, 302, "Found", {}, "https://evil.example")
        )

    def test_http_client_headers_body_and_no_redirect_status(self):
        captured = {}

        class FakeResp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, n):
                return b'{"ok": true}'

        class FakeOpener:
            def open(self, req, timeout=None):
                captured["req"] = req
                captured["timeout"] = timeout
                return FakeResp()

        client = dg.HttpClient("https://center.example:5569", TOKEN)
        client.opener = FakeOpener()
        status, data = client.request("POST", "/api/x", {"drain": True}, timeout=5)
        self.assertEqual(status, 200)
        self.assertEqual(data, {"ok": True})
        req = captured["req"]
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.full_url, "https://center.example:5569/api/x")
        headers = {k.lower(): v for k, v in req.header_items()}
        self.assertEqual(headers["x-admin-token"], TOKEN)
        self.assertEqual(json.loads(req.data.decode("utf-8")), {"drain": True})
        self.assertEqual(captured["timeout"], 5.0)

        # 重定向响应（3xx）不得被跟随，由 HTTPError 转为状态码返回。
        class RedirectOpener:
            def open(self, req, timeout=None):
                raise urllib.error.HTTPError(
                    req.full_url, 302, "Found", {}, io.BytesIO(b'{"ok": false}')
                )

        client.opener = RedirectOpener()
        status, data = client.request("GET", "/api/x")
        self.assertEqual(status, 302)
        self.assertEqual(data, {"ok": False})

    def test_missing_admin_token_errors_without_leaking_env(self):
        env = {k: v for k, v in os.environ.items() if k != "IMAGEHUB_ADMIN_TOKEN"}
        with mock.patch.dict(os.environ, env, clear=True):
            code, out, err = run_cli(
                ["--center-url", "https://center.example:5569", "verify"],
                client=QueueClient([]),
            )
        self.assertNotEqual(code, 0)
        self.assertIn("令牌", err)
        self.assertNotIn(TOKEN, out + err)

    def test_env_admin_token_is_used(self):
        client = QueueClient([(200, {"ok": True, "idle": True})])
        with mock.patch.dict(os.environ, {"IMAGEHUB_ADMIN_TOKEN": TOKEN}):
            code, out, err = run_cli(
                ["--center-url", "https://center.example:5569", "verify",
                 "--samples", "1", "--timeout", "1"], client=client,
            )
        self.assertEqual(code, 0)
        self.assertEqual(len(client.calls), 1)
        self.assertNotIn(TOKEN, out + err)


class DefaultRunnerTests(unittest.TestCase):
    def test_ssh_runner_builds_exact_argv(self):
        proc = SimpleNamespace(returncode=0, stdout="", stderr="")
        with mock.patch.object(dg.subprocess, "run", return_value=proc) as mocked:
            result = dg.default_ssh_runner("root@71", "iptables -C INPUT")
        self.assertIs(result, proc)
        args, kwargs = mocked.call_args
        self.assertEqual(
            args[0],
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
             "root@71", "iptables -C INPUT"],
        )
        self.assertTrue(kwargs.get("capture_output"))
        self.assertTrue(kwargs.get("text"))
        self.assertFalse(kwargs.get("check"))


class EngageTests(unittest.TestCase):
    def _servers_handler(self, servers, drain_fail=None, rollback_fail=False):
        def handler(method, path, body):
            if method == "GET" and path == "/api/servers":
                return 200, {"servers": servers}
            if method == "POST" and path.endswith("/drain"):
                if drain_fail and path == drain_fail:
                    return 500, {"ok": False}
                return 200, {"ok": True}
            if method == "PATCH" and path.startswith("/api/servers/"):
                if rollback_fail:
                    return 500, {"ok": False}
                return 200, {"ok": True}
            raise AssertionError(f"unexpected call {method} {path}")
        return handler

    def test_engage_selects_enabled_nonlocal_and_records_only_newly_drained(self):
        servers = [
            {"id": "local", "enabled": True, "local": True, "drain": False},
            {"id": "srv70", "enabled": True, "drain": False},
            {"id": "srv71", "enabled": True, "drain": True},
            {"id": "srv72", "enabled": False, "drain": False},
        ]
        client = FakeClient(self._servers_handler(servers))
        with tempfile_dir() as tmp:
            state = os.path.join(tmp, "gate.json")
            code, out, err = run_cli(
                base_argv() + ["--state-file", state, "engage", "--no-ocr-block"],
                client=client,
            )
            self.assertEqual(code, 0, out + err)
            self.assertEqual(
                [(c["method"], c["path"]) for c in client.calls],
                [("GET", "/api/servers"), ("POST", "/api/servers/srv70/drain")],
            )
            self.assertEqual(stat.S_IMODE(os.stat(state).st_mode), 0o600)
            data = json.loads(pathlib.Path(state).read_text(encoding="utf-8"))
            self.assertEqual(data["drained_servers"], ["srv70"])
            self.assertIsNone(data["ocr_ssh"])
            self.assertEqual(data["ocr_ports"], [])
            self.assertIsNone(data["comment"])
            self.assertIsInstance(data["created_at"], str)
            raw = pathlib.Path(state).read_text(encoding="utf-8")
            self.assertNotIn(TOKEN, raw)
            self.assertNotIn(TOKEN, out + err)
            self.assertNotIn("X-Admin-Token", raw + out + err)
            self.assertEqual(os.listdir(tmp), ["gate.json"])
            # 状态文件已存在时拒绝覆盖
            code2, _, err2 = run_cli(
                base_argv() + ["--state-file", state, "engage", "--no-ocr-block"],
                client=client,
            )
            self.assertNotEqual(code2, 0)
            self.assertIn("已存在", err2)

    def test_engage_servers_argument_validation_and_selection(self):
        servers = [
            {"id": "local", "enabled": True, "local": True, "drain": False},
            {"id": "srv70", "enabled": True, "drain": False},
            {"id": "srv71", "enabled": True, "drain": True},
        ]

        # 指定已 drain 的服务器：不重复 POST，不记录到 drained_servers
        client = FakeClient(self._servers_handler(servers))
        with tempfile_dir() as tmp:
            state = os.path.join(tmp, "gate.json")
            code, out, err = run_cli(
                base_argv() + ["--state-file", state, "engage",
                               "--servers", "srv71", "--no-ocr-block"],
                client=client,
            )
            self.assertEqual(code, 0, out + err)
            self.assertEqual([c["path"] for c in client.calls], ["/api/servers"])
            data = json.loads(pathlib.Path(state).read_text(encoding="utf-8"))
            self.assertEqual(data["drained_servers"], [])

        # 不存在的服务器 / local / 空项均在副作用前报错
        for bad in ("nope", "local", "srv70,", ""):
            client = FakeClient(self._servers_handler(servers))
            with tempfile_dir() as tmp:
                state = os.path.join(tmp, "gate.json")
                code, out, err = run_cli(
                    base_argv() + ["--state-file", state, "engage",
                                   "--servers", bad, "--no-ocr-block"],
                    client=client,
                )
                self.assertNotEqual(code, 0, bad)
                self.assertFalse(os.path.exists(state))
                self.assertFalse(any(c["method"] in ("POST", "PATCH") for c in client.calls))

    def test_engage_ocr_rule_commands_and_state(self):
        servers = [{"id": "srv70", "enabled": True, "drain": False}]
        client = FakeClient(self._servers_handler(servers))
        runner = FakeRunner()
        with tempfile_dir() as tmp:
            state = os.path.join(tmp, "gate.json")
            code, out, err = run_cli(
                base_argv() + ["--state-file", state, "engage",
                               "--ocr-ssh", "root@71", "--ocr-ports", "5555,5562,5555"],
                client=client, runner=runner,
            )
            self.assertEqual(code, 0, out + err)
            data = json.loads(pathlib.Path(state).read_text(encoding="utf-8"))
            comment = data["comment"]
            self.assertRegex(comment, COMMENT_RE)
            self.assertEqual(data["ocr_ssh"], "root@71")
            self.assertEqual(data["ocr_ports"], [5555, 5562])
            self.assertEqual(data["drained_servers"], ["srv70"])
            self.assertEqual(len(runner.calls), 2)
            for idx, port in enumerate((5555, 5562)):
                host, cmd = runner.calls[idx]
                self.assertEqual(host, "root@71")
                rule = expected_rule_tokens(port, comment)
                check_cmd = shlex.join(["iptables", "-C", "INPUT", *rule])
                insert_cmd = shlex.join(["iptables", "-I", "INPUT", "1", *rule])
                self.assertIn(check_cmd, cmd)
                self.assertIn(insert_cmd, cmd)
                self.assertIn(f"--dport {port}", cmd)
                self.assertIn(f"--comment {comment}", cmd)
            self.assertNotIn(TOKEN, out + err)
            self.assertNotIn(TOKEN, pathlib.Path(state).read_text(encoding="utf-8"))

    def test_engage_requires_ocr_choice_or_explicit_no_block(self):
        servers = [{"id": "srv70", "enabled": True, "drain": False}]
        for extra in ([], ["--ocr-ssh", "root@71", "--no-ocr-block"]):
            client = FakeClient(self._servers_handler(servers))
            with tempfile_dir() as tmp:
                state = os.path.join(tmp, "gate.json")
                code, out, err = run_cli(
                    base_argv() + ["--state-file", state, "engage", *extra],
                    client=client,
                )
                self.assertNotEqual(code, 0)
                self.assertEqual(client.calls, [])
                self.assertFalse(os.path.exists(state))

    def test_engage_rejects_bad_host_and_ports_before_side_effects(self):
        servers = [{"id": "srv70", "enabled": True, "drain": False}]
        cases = [
            ["--ocr-ssh", "host;rm -rf /"],
            ["--ocr-ssh", "-oProxyCommand=evil"],
            ["--ocr-ssh", "root@71", "--ocr-ports", "0"],
            ["--ocr-ssh", "root@71", "--ocr-ports", "70000"],
            ["--ocr-ssh", "root@71", "--ocr-ports", "abc"],
            ["--ocr-ssh", "root@71", "--ocr-ports", "5555,"],
        ]
        for extra in cases:
            client = FakeClient(self._servers_handler(servers))
            runner = FakeRunner()
            with tempfile_dir() as tmp:
                state = os.path.join(tmp, "gate.json")
                code, out, err = run_cli(
                    base_argv() + ["--state-file", state, "engage", *extra],
                    client=client, runner=runner,
                )
                self.assertNotEqual(code, 0, extra)
                self.assertEqual(client.calls, [])
                self.assertEqual(runner.calls, [])
                self.assertFalse(os.path.exists(state))

    def test_engage_drain_failure_rolls_back_previous_drain(self):
        servers = [
            {"id": "srv70", "enabled": True, "drain": False},
            {"id": "srv71", "enabled": True, "drain": False},
        ]
        client = FakeClient(self._servers_handler(servers, drain_fail="/api/servers/srv71/drain"))
        with tempfile_dir() as tmp:
            state = os.path.join(tmp, "gate.json")
            code, out, err = run_cli(
                base_argv() + ["--state-file", state, "engage", "--no-ocr-block"],
                client=client,
            )
            self.assertNotEqual(code, 0)
            self.assertFalse(os.path.exists(state))
            patches = [c for c in client.calls if c["method"] == "PATCH"]
            # WAL 同时保留 srv70 和失败目标 srv71 的恢复记录。
            self.assertEqual(len(patches), 2)
            self.assertEqual(patches[0]["path"], "/api/servers/srv70")
            self.assertEqual(patches[0]["body"], {"drain": False})
            self.assertNotIn(TOKEN, out + err)

    def test_engage_ocr_failure_rolls_back_rules_and_drain_without_state(self):
        servers = [{"id": "srv70", "enabled": True, "drain": False}]
        client = FakeClient(self._servers_handler(servers))
        runner = FakeRunner([
            SimpleNamespace(returncode=0, stdout="", stderr=""),
            SimpleNamespace(returncode=1, stdout="", stderr="iptables failed"),
            SimpleNamespace(returncode=0, stdout="", stderr=""),  # 回滚删除 5555
        ])
        with tempfile_dir() as tmp:
            state = os.path.join(tmp, "gate.json")
            code, out, err = run_cli(
                base_argv() + ["--state-file", state, "engage",
                               "--ocr-ssh", "root@71"],
                client=client, runner=runner,
            )
            self.assertNotEqual(code, 0)
            self.assertFalse(os.path.exists(state))
            # 回滚按写前状态覆盖两个计划端口，即使第二次安装失败。
            self.assertEqual(len(runner.calls), 4)
            # 第 3 次调用是删除已安装的 5555 规则
            remove_cmd = runner.calls[2][1]
            self.assertIn("iptables -C INPUT", remove_cmd)
            self.assertIn("iptables -D INPUT", remove_cmd)
            self.assertIn("--dport 5555", remove_cmd)
            self.assertIn("Bad rule", remove_cmd)
            patches = [c for c in client.calls if c["method"] == "PATCH"]
            self.assertEqual(len(patches), 1)
            self.assertEqual(patches[0]["path"], "/api/servers/srv70")
            self.assertEqual(patches[0]["body"], {"drain": False})
            self.assertNotIn(TOKEN, out + err)


class VerifyTests(unittest.TestCase):
    STATUS_PATH = "/api/cluster/deploy-gate/status"

    def test_continuous_samples_success_without_real_sleep(self):
        responses = [
            (200, {"ok": True, "idle": True, "active_forwards": 0,
                   "active_leases": 0, "waiting": []}),
            (200, {"ok": True, "idle": True, "active_forwards": 0,
                   "active_leases": 0, "waiting": []}),
            (200, {"ok": True, "idle": True, "active_forwards": 0,
                   "active_leases": 0, "waiting": []}),
        ]
        client = QueueClient(responses)
        clock = FakeClock()
        with mock.patch.object(dg, "sleep_fn", side_effect=AssertionError("real sleep")), \
                mock.patch("time.sleep", side_effect=AssertionError("real sleep")):
            code, out, err = run_cli(
                base_argv() + ["verify", "--samples", "3", "--interval", "2",
                               "--timeout", "30"],
                client=client, clock=clock, sleep=clock.sleep,
            )
        self.assertEqual(code, 0, out + err)
        self.assertEqual(len(client.calls), 3)
        self.assertTrue(all(c["method"] == "GET" and c["path"] == self.STATUS_PATH
                            for c in client.calls))
        self.assertEqual(clock.sleeps, [2.0, 2.0])
        self.assertNotIn(TOKEN, out + err)

    def test_reasons_reset_consecutive_counter(self):
        responses = [
            (200, {"ok": True, "idle": True}),
            (200, {"ok": True, "idle": False, "reasons": ["node_busy:srv70"]}),
            (200, {"ok": True, "idle": True}),
            (200, {"ok": True, "idle": True}),
        ]
        client = QueueClient(responses)
        clock = FakeClock()
        code, out, err = run_cli(
            base_argv() + ["verify", "--samples", "2", "--interval", "1.5",
                           "--timeout", "60"],
            client=client, clock=clock,
        )
        self.assertEqual(code, 0, out + err)
        self.assertEqual(len(client.calls), 4)
        self.assertEqual(clock.sleeps, [1.5, 1.5, 1.5])
        self.assertIn("node_busy:srv70", err)

    def test_timeout_returns_nonzero_and_prints_reasons(self):
        client = QueueClient([
            (200, {"ok": True, "idle": False, "reasons": ["active_forwards=1"]})
            for _ in range(10)
        ])
        clock = FakeClock()
        code, out, err = run_cli(
            base_argv() + ["verify", "--samples", "3", "--interval", "2",
                           "--timeout", "5"],
            client=client, clock=clock,
        )
        self.assertNotEqual(code, 0)
        self.assertIn("超时", err)
        self.assertIn("active_forwards=1", err)
        self.assertEqual(clock.sleeps, [2.0, 2.0, 1.0])
        # 到达 deadline 后不再发新请求。
        self.assertEqual(len(client.calls), 3)
        self.assertNotIn(TOKEN, out + err)

    def test_bad_status_json_ok_idle_and_network_error_nonzero(self):
        cases = [
            ((500, {"ok": True, "idle": True}), "HTTP 500"),
            ((200, "not-json"), "响应不是 JSON 对象"),
            ((200, {"ok": False, "idle": True}), "ok=false"),
            ((200, {"ok": True, "idle": "yes"}), "idle=yes"),
            ((200, {"ok": True, "idle": 1}), "idle=1"),
            (RuntimeError(TOKEN), "RuntimeError"),
        ]
        for response, expected_text in cases:
            client = QueueClient([response])
            clock = FakeClock()
            code, out, err = run_cli(
                base_argv() + ["verify", "--samples", "1", "--interval", "1",
                               "--timeout", "0"],
                client=client, clock=clock,
            )
            self.assertNotEqual(code, 0, expected_text)
            self.assertEqual(len(client.calls), 1, expected_text)
            self.assertEqual(clock.sleeps, [])
            self.assertIn(expected_text, err)
            self.assertNotIn(TOKEN, out + err)

    def test_redacts_token_in_response_reasons_and_errors(self):
        client = QueueClient([
            (200, {"ok": False, "idle": False,
                   "reasons": [f"leaked {TOKEN} in reason"]}),
            dg.CliError(f"request failed token={TOKEN}"),
        ])
        clock = FakeClock()
        code, out, err = run_cli(
            base_argv() + ["verify", "--samples", "1", "--interval", "0.1",
                           "--timeout", "0.25"],
            client=client, clock=clock,
        )
        self.assertNotEqual(code, 0)
        self.assertNotIn(TOKEN, out + err)
        self.assertIn("***", err)

    def test_invalid_samples_rejected_without_request(self):
        client = QueueClient([])
        code, out, err = run_cli(
            base_argv() + ["verify", "--samples", "0", "--timeout", "0"],
            client=client,
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(client.calls, [])


class EngageRecoveryTests(unittest.TestCase):
    def _engage(self, client, tmp, runner=None):
        path = os.path.join(tmp, "gate.json")
        dg.do_engage(client, path, None, None, "5555,5562", True,
                     runner or FakeRunner(), dg.Reporter(TOKEN), http_timeout=1)
        return path

    def test_rollback_failure_keeps_write_ahead_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gate.json")

            def handler(method, api_path, body):
                if api_path == "/api/servers":
                    return 200, {"servers": [
                        {"id": "srv70", "enabled": True, "drain": False},
                        {"id": "srv71", "enabled": True, "drain": False}]}
                if api_path.endswith("/srv70/drain"):
                    return 200, {"ok": True}
                if api_path.endswith("/srv71/drain"):
                    return 500, {"error": "failed"}
                if method == "PATCH":
                    return 500, {"error": "rollback failed"}
                raise AssertionError(api_path)

            with self.assertRaises(dg.CliError):
                self._engage(FakeClient(handler), tmp)
            self.assertTrue(os.path.exists(path))
            state = json.load(open(path, encoding="utf-8"))
            self.assertEqual(state["drained_servers"], ["srv70", "srv71"])
            self.assertNotIn(TOKEN, json.dumps(state))

    def test_unknown_drain_response_is_restored(self):
        with tempfile.TemporaryDirectory() as tmp:
            seen = []

            def handler(method, api_path, body):
                seen.append((method, api_path))
                if api_path == "/api/servers":
                    return 200, {"servers": [
                        {"id": "srv70", "enabled": True, "drain": False}]}
                if api_path.endswith("/drain"):
                    raise TimeoutError("response lost after server applied")
                return 200, {"ok": True}

            with self.assertRaises(dg.CliError):
                self._engage(FakeClient(handler), tmp)
            self.assertIn(("PATCH", "/api/servers/srv70"), seen)
            self.assertFalse(os.path.exists(os.path.join(tmp, "gate.json")))

    def test_unknown_ssh_result_is_included_in_rule_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gate.json")
            runner = FakeRunner([
                TimeoutError("SSH response lost"),
                SimpleNamespace(returncode=0, stdout="", stderr="")])
            client = FakeClient(lambda method, api_path, body:
                                (200, {"servers": []}))
            with self.assertRaises(dg.CliError):
                dg.do_engage(client, path, None, "root@71", "5555", False,
                             runner, dg.Reporter(TOKEN), http_timeout=1)
            self.assertEqual(len(runner.calls), 2)
            self.assertIn(" -D ", runner.calls[1][1])
            self.assertFalse(os.path.exists(path))

    def test_enabled_default_matches_gate_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient(lambda method, api_path, body:
                                (200, {"servers": [
                                    {"id": "srv70", "drain": False}]})
                                if api_path == "/api/servers"
                                else (200, {"ok": True}))
            path = self._engage(client, tmp)
            self.assertTrue(any(c["path"].endswith("/srv70/drain")
                                for c in client.calls))
            self.assertTrue(os.path.exists(path))


class VerifyDeadlineTests(unittest.TestCase):
    def test_request_timeout_and_late_success_are_rejected(self):
        clock = FakeClock()

        def handler(method, api_path, body):
            clock.t += 5.0
            return 200, {"ok": True, "idle": True}

        client = FakeClient(handler)
        code, out, err = run_cli(
            base_argv() + ["verify", "--samples", "1", "--timeout", "2"],
            client=client, clock=clock)
        self.assertNotEqual(code, 0)
        self.assertLessEqual(client.calls[0]["timeout"], 2)
        self.assertIn("超时", err)

    def test_reason_redaction_happens_before_truncation(self):
        reason = "a" * 80 + TOKEN
        client = QueueClient([
            (200, {"ok": False, "idle": False, "reasons": [reason]})])
        clock = FakeClock()
        code, out, err = run_cli(
            base_argv() + ["verify", "--samples", "1", "--timeout", "0"],
            client=client, clock=clock)
        self.assertNotEqual(code, 0)
        self.assertNotIn(TOKEN, out + err)
        self.assertNotIn(TOKEN[:10], out + err)


class ReleaseTests(unittest.TestCase):
    def _state(self, tmp, **overrides):
        state = {
            "drained_servers": ["srv70"],
            "ocr_ssh": None,
            "ocr_ports": [],
            "comment": None,
            "created_at": "2026-12-15T00:00:00Z",
        }
        state.update(overrides)
        path = os.path.join(tmp, "gate.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(state, handle)
        os.chmod(path, 0o600)
        return path

    def test_release_success_patches_removes_rules_and_deletes_state(self):
        comment = "aster-idle-gate-deadbeef"
        client = FakeClient(lambda method, path, body: (200, {"ok": True}))
        runner = FakeRunner()
        with tempfile_dir() as tmp:
            state = self._state(
                tmp, drained_servers=["srv70", "srv71"],
                ocr_ssh="root@71", ocr_ports=[5555, 5562], comment=comment,
            )
            code, out, err = run_cli(
                base_argv() + ["--state-file", state, "release"],
                client=client, runner=runner,
            )
            self.assertEqual(code, 0, out + err)
            self.assertFalse(os.path.exists(state))
            patches = [c for c in client.calls if c["method"] == "PATCH"]
            self.assertEqual([c["path"] for c in patches],
                             ["/api/servers/srv70", "/api/servers/srv71"])
            self.assertTrue(all(c["body"] == {"drain": False} for c in patches))
            self.assertEqual(len(runner.calls), 2)
            for idx, port in enumerate((5555, 5562)):
                host, cmd = runner.calls[idx]
                self.assertEqual(host, "root@71")
                rule = expected_rule_tokens(port, comment)
                check_cmd = shlex.join(["iptables", "-C", "INPUT", *rule])
                delete_cmd = shlex.join(["iptables", "-D", "INPUT", *rule])
                self.assertIn(check_cmd, cmd)
                self.assertIn(delete_cmd, cmd)
                self.assertIn(f"--dport {port}", cmd)
                self.assertIn("Bad rule", cmd)
            self.assertNotIn(TOKEN, out + err)

    def test_release_without_ocr_skips_runner(self):
        client = FakeClient(lambda method, path, body: (200, {"ok": True}))
        runner = FakeRunner()
        with tempfile_dir() as tmp:
            state = self._state(tmp, drained_servers=["srv70"])
            code, out, err = run_cli(
                base_argv() + ["--state-file", state, "release"],
                client=client, runner=runner,
            )
            self.assertEqual(code, 0, out + err)
            self.assertFalse(os.path.exists(state))
            self.assertEqual(runner.calls, [])
            patches = [c for c in client.calls if c["method"] == "PATCH"]
            self.assertEqual(len(patches), 1)
            self.assertEqual(patches[0]["body"], {"drain": False})

    def test_release_partial_failure_keeps_state_and_returns_nonzero(self):
        comment = "aster-idle-gate-feedface"
        def handler(method, path, body):
            if path == "/api/servers/srv71":
                return 500, {"ok": False}
            return 200, {"ok": True}
        client = FakeClient(handler)
        runner = FakeRunner([
            SimpleNamespace(returncode=0, stdout="", stderr=""),
            SimpleNamespace(returncode=1, stdout="", stderr=f"boom {TOKEN}"),
        ])
        with tempfile_dir() as tmp:
            state = self._state(
                tmp, drained_servers=["srv70", "srv71"],
                ocr_ssh="root@71", ocr_ports=[5555, 5562], comment=comment,
            )
            before = pathlib.Path(state).read_text(encoding="utf-8")
            code, out, err = run_cli(
                base_argv() + ["--state-file", state, "release"],
                client=client, runner=runner,
            )
            self.assertNotEqual(code, 0)
            self.assertTrue(os.path.exists(state))
            self.assertEqual(pathlib.Path(state).read_text(encoding="utf-8"), before)
            self.assertEqual(len(runner.calls), 2)  # 失败后仍尝试其余端口
            self.assertEqual(len([c for c in client.calls if c["method"] == "PATCH"]), 2)
            self.assertNotIn(TOKEN, out + err)
            self.assertIn("保留状态文件", err)

    def test_release_missing_and_corrupt_state_nonzero(self):
        client = FakeClient(lambda method, path, body: (200, {"ok": True}))
        with tempfile_dir() as tmp:
            missing = os.path.join(tmp, "missing.json")
            code, out, err = run_cli(
                base_argv() + ["--state-file", missing, "release"], client=client,
            )
            self.assertNotEqual(code, 0)
            self.assertEqual(client.calls, [])

            corrupt = os.path.join(tmp, "corrupt.json")
            pathlib.Path(corrupt).write_text("{not json", encoding="utf-8")
            code, out, err = run_cli(
                base_argv() + ["--state-file", corrupt, "release"], client=client,
            )
            self.assertNotEqual(code, 0)
            self.assertTrue(os.path.exists(corrupt))
            self.assertEqual(client.calls, [])

    def test_release_rejects_malicious_state_fields(self):
        bad_states = [
            {"drained_servers": ["local"]},
            {"drained_servers": ["srv70"], "ocr_ssh": "host;rm",
             "ocr_ports": [5555], "comment": "aster-idle-gate-deadbeef"},
            {"drained_servers": ["srv70"], "ocr_ssh": "root@71",
             "ocr_ports": ["5555"], "comment": "aster-idle-gate-deadbeef"},
            {"drained_servers": ["srv70"], "ocr_ssh": "root@71",
             "ocr_ports": [5555], "comment": "$(touch /tmp/pwn)"},
            {"drained_servers": ["srv70"], "ocr_ssh": "root@71",
             "ocr_ports": [0], "comment": "aster-idle-gate-deadbeef"},
        ]
        for bad in bad_states:
            client = FakeClient(lambda method, path, body: (200, {"ok": True}))
            runner = FakeRunner()
            with tempfile_dir() as tmp:
                path = os.path.join(tmp, "gate.json")
                pathlib.Path(path).write_text(json.dumps(bad), encoding="utf-8")
                code, out, err = run_cli(
                    base_argv() + ["--state-file", path, "release"],
                    client=client, runner=runner,
                )
                self.assertNotEqual(code, 0, bad)
                self.assertEqual(client.calls, [], bad)
                self.assertEqual(runner.calls, [], bad)
                self.assertTrue(os.path.exists(path))

    def test_release_client_exception_token_not_leaked(self):
        def handler(method, path, body):
            raise RuntimeError(f"boom {TOKEN}")
        client = FakeClient(handler)
        runner = FakeRunner()
        with tempfile_dir() as tmp:
            state = self._state(tmp, drained_servers=["srv70"])
            code, out, err = run_cli(
                base_argv() + ["--state-file", state, "release"],
                client=client, runner=runner,
            )
            self.assertNotEqual(code, 0)
            self.assertTrue(os.path.exists(state))
            self.assertNotIn(TOKEN, out + err)

    def test_parse_error_redacts_token_value(self):
        out, err = io.StringIO(), io.StringIO()
        code = dg.main(
            ["--center-url", "https://center.example", "--admin-token", TOKEN,
             "verify", "--unknown", TOKEN],
            out=out, err=err,
        )
        self.assertNotEqual(code, 0)
        self.assertNotIn(TOKEN, out.getvalue() + err.getvalue())

    def test_argv_none_uses_sys_argv_and_never_echoes_unknown_secret(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv",
                               ["deploy_idle_gate.py", "--unknown", TOKEN]):
            code = dg.main(None, out=out, err=err)
        self.assertNotEqual(code, 0)
        self.assertNotIn(TOKEN, out.getvalue() + err.getvalue())


class ReleaseCheckFailureTests(unittest.TestCase):
    def _release_with_stderr(self, stderr, with_binary=True):
        with tempfile_dir() as tmp:
            bindir = os.path.join(tmp, "bin")
            os.mkdir(bindir)
            if with_binary:
                fake = os.path.join(bindir, "iptables")
                pathlib.Path(fake).write_text(
                    "#!/bin/sh\n"
                    "if [ \"$1\" = \"-C\" ]; then\n"
                    f"  printf '%s\\n' {shlex.quote(stderr)} >&2\n"
                    "  exit 1\n"
                    "fi\n"
                    "exit 0\n", encoding="utf-8")
                os.chmod(fake, 0o755)
            path = os.path.join(tmp, "gate.json")
            dg.write_state_atomic(path, {
                "drained_servers": [], "ocr_ssh": "root@71",
                "ocr_ports": [5555], "comment": "aster-idle-gate-deadbeef",
                "created_at": "2026-12-15T00:00:00Z",
            })

            def runner(host, command):
                return subprocess.run(
                    ["/bin/sh", "-c", command], capture_output=True, text=True,
                    env={"PATH": bindir + ":/usr/bin:/bin"}, check=False)

            client = FakeClient(lambda method, path, body: (200, {"ok": True}))
            code, out, err = run_cli(
                base_argv() + ["--state-file", path, "release"],
                client=client, runner=runner)
            return code, os.path.exists(path), out + err

    def test_check_lock_error_is_not_absence_and_state_is_kept(self):
        code, exists, output = self._release_with_stderr(
            "iptables: xtables lock is not available")
        self.assertNotEqual(code, 0)
        self.assertTrue(exists)

    def test_explicit_missing_rule_is_idempotent_success(self):
        code, exists, output = self._release_with_stderr(
            "iptables: Bad rule (does a matching rule exist in that chain?).")
        self.assertEqual(code, 0, output)
        self.assertFalse(exists)

    def test_generic_not_found_is_not_treated_as_absence(self):
        code, exists, output = self._release_with_stderr(
            "iptables: rule not found")
        self.assertNotEqual(code, 0)
        self.assertTrue(exists)

    def test_missing_iptables_binary_keeps_state(self):
        code, exists, output = self._release_with_stderr(
            "", with_binary=False)
        self.assertNotEqual(code, 0)
        self.assertTrue(exists)


class StateSecurityTests(unittest.TestCase):
    def _state(self, tmp):
        path = os.path.join(tmp, "state.json")
        dg.write_state_atomic(path, {
            "drained_servers": ["srv70"], "ocr_ssh": None,
            "ocr_ports": [], "comment": None,
            "created_at": "2026-12-15T00:00:00Z",
        })
        return path

    def test_read_rejects_symlink(self):
        with tempfile_dir() as tmp:
            real = self._state(tmp)
            link = os.path.join(tmp, "link.json")
            os.symlink(real, link)
            with self.assertRaises(dg.CliError):
                dg.read_state(link)

    def test_read_rejects_group_or_world_permissions(self):
        with tempfile_dir() as tmp:
            path = self._state(tmp)
            os.chmod(path, 0o640)
            with self.assertRaises(dg.CliError):
                dg.read_state(path)

    def test_release_rejects_unknown_server_before_patch(self):
        with tempfile_dir() as tmp:
            path = self._state(tmp)

            def handler(method, api_path, body):
                if api_path.endswith("/status"):
                    return 404, {"detail": "not found"}
                return 200, {"ok": True}

            code, out, err = run_cli(
                base_argv() + ["--state-file", path, "release"],
                client=FakeClient(handler), runner=FakeRunner())
            self.assertNotEqual(code, 0)
            self.assertTrue(os.path.exists(path))

    def test_state_rejects_path_traversal_server_id(self):
        with tempfile_dir() as tmp:
            path = self._state(tmp)
            data = json.load(open(path, encoding="utf-8"))
            data["drained_servers"] = ["../evil"]
            pathlib.Path(path).write_text(json.dumps(data), encoding="utf-8")
            os.chmod(path, 0o600)
            with self.assertRaises(dg.CliError):
                dg.read_state(path)


class tempfile_dir:
    def __enter__(self):
        import tempfile
        self._ctx = tempfile.TemporaryDirectory()
        return self._ctx.__enter__()

    def __exit__(self, *args):
        return self._ctx.__exit__(*args)


if __name__ == "__main__":
    unittest.main()
