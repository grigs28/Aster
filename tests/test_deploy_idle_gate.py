"""部署空闲闸门 Task 1：中心在途转发计数与 deploy-gate 状态 API（0.39.68）。

只验证只读判定与计数：不修改配置/租约/队列/模型，不调用任何控制函数，
不泄漏 Agent token/hash。每个用例使用独立临时 SQLite、隔离 PG 环境与
集群内存态。
"""
import asyncio
import copy
import os
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import app as imagehub  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import Response  # noqa: E402

ADMIN_TOKEN = "deploy-gate-admin-token-20261215"
ADMIN = {"X-Admin-Token": ADMIN_TOKEN}


class _IdleGateTestCase(unittest.TestCase):
    PG_ENV = ("IMAGEHUB_PG_HOST", "IMAGEHUB_PG_PORT", "IMAGEHUB_PG_USER",
              "IMAGEHUB_PG_PASSWORD", "IMAGEHUB_PG_DB", "IMAGEHUB_PG_SCHEMA",
              "IMAGEHUB_PG_DSN")

    def setUp(self):
        self._old_db_path = imagehub.DB_PATH
        self._old_schema_ready = imagehub._schema_ready
        self._old_cluster_ready = imagehub._cluster_ready
        self._old_cluster_sweeper = imagehub._cluster_sweeper
        self._old_leases = copy.deepcopy(imagehub._cluster_leases)
        self._old_waiters = copy.deepcopy(imagehub._cluster_waiters)
        self._old_epoch = copy.deepcopy(imagehub._cluster_epoch)
        self._old_status = copy.deepcopy(imagehub._cluster_status)
        self._old_settings = copy.deepcopy(imagehub._settings)
        with imagehub._agent_status_lock:
            self._old_agent_status = copy.deepcopy(imagehub._agent_status)
        self._old_pg_env = {k: os.environ.get(k) for k in self.PG_ENV}
        self._old_admin_env = os.environ.get("IMAGEHUB_ADMIN_TOKEN")
        os.environ["IMAGEHUB_ADMIN_TOKEN"] = ADMIN_TOKEN
        for key in self.PG_ENV:
            os.environ.pop(key, None)
        self._old_forward_active = imagehub._forward_active_count()
        self._old_app_role = imagehub.APP_ROLE
        self._old_domain_url = imagehub.DOMAIN_URL
        self._old_domain_token = imagehub.DOMAIN_TOKEN
        self._old_forward_auth = imagehub._forward_auth_ok
        self._old_forward_target = imagehub._forward_target
        self._old_agent_get_json = imagehub._agent_get_json
        self._old_agent_plain_tokens = imagehub._agent_plain_tokens
        self._tmpdir = tempfile.TemporaryDirectory(
            prefix="imagehub-deploy-gate-case-")
        imagehub.DB_PATH = os.path.join(self._tmpdir.name, "imagehub.db")
        imagehub._schema_ready = False
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_status.clear()
        imagehub._cluster_ready = True
        imagehub._cluster_sweeper = None
        with imagehub._agent_status_lock:
            imagehub._agent_status.clear()
        imagehub._settings.clear()
        imagehub._settings.update({
            "servers": [],
            "domain_targets": {},
            "reserved_gpus": [],
            "local_domains": {},
            "img_models": {},
            "tts_models": {},
            "asr_models": {},
            "local_agent_token_hash": "",
        })
        imagehub._FORWARD_ACTIVE = 0
        self.assertFalse(imagehub._pg_enabled())
        self.client = TestClient(imagehub.app)

    def tearDown(self):
        imagehub._cluster_leases.clear()
        imagehub._cluster_leases.update(self._old_leases)
        imagehub._cluster_waiters[:] = self._old_waiters
        imagehub._cluster_epoch.clear()
        imagehub._cluster_epoch.update(self._old_epoch)
        imagehub._cluster_status.clear()
        imagehub._cluster_status.update(self._old_status)
        imagehub._cluster_ready = self._old_cluster_ready
        imagehub._cluster_sweeper = self._old_cluster_sweeper
        with imagehub._agent_status_lock:
            imagehub._agent_status.clear()
            imagehub._agent_status.update(self._old_agent_status)
        imagehub._settings.clear()
        imagehub._settings.update(self._old_settings)
        imagehub._schema_ready = self._old_schema_ready
        imagehub.DB_PATH = self._old_db_path
        imagehub._FORWARD_ACTIVE = self._old_forward_active
        imagehub.APP_ROLE = self._old_app_role
        imagehub.DOMAIN_URL = self._old_domain_url
        imagehub.DOMAIN_TOKEN = self._old_domain_token
        imagehub._forward_auth_ok = self._old_forward_auth
        imagehub._forward_target = self._old_forward_target
        imagehub._agent_get_json = self._old_agent_get_json
        imagehub._agent_plain_tokens = self._old_agent_plain_tokens
        for key, value in self._old_pg_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if self._old_admin_env is None:
            os.environ.pop("IMAGEHUB_ADMIN_TOKEN", None)
        else:
            os.environ["IMAGEHUB_ADMIN_TOKEN"] = self._old_admin_env
        self._tmpdir.cleanup()

    # ---- helpers: servers / tokens / BFF status / heartbeats ----
    def _server(self, sid="srv-a", **kw):
        s = {
            "id": sid, "label": sid, "address": "192.168.0.70",
            "agent_port": 5578, "enabled": True, "drain": True,
            "domains": {},
        }
        s.update(kw)
        return s

    def _set_servers(self, *servers):
        imagehub._settings["servers"] = list(servers)

    def _tokens(self, tokens):
        imagehub._agent_plain_tokens = lambda: dict(tokens)

    def _bff_status(self, **over):
        st = {
            "busy": False,
            "switching": False,
            "queue": {
                "current": None, "hot": None, "waiting": 0, "limit": 0,
                "debounce_ms": 0,
                "targets": {
                    "direct:qwen": {"active": 0, "waiting": 0,
                                    "concurrency": 1, "oldest_wait_s": 0.0},
                },
            },
            "tts_queue": {
                "waiting": 0, "loading_total": 0,
                "targets": {"lane0": {"active": 0, "waiting": 0}},
            },
            "tts": {"state": "idle", "active": 0, "pending": 0, "error": ""},
            "pools": {"tela": {"h3v": 0, "h3v2": 0}},
            "domains": {"IMG": "stopped", "VID": "stopped",
                        "TTS": "stopped", "ASR": "stopped"},
        }
        st.update(over)
        return st

    def _ready_status(self, **domains):
        bff_domains = {"IMG": "stopped", "VID": "stopped",
                       "TTS": "stopped", "ASR": "stopped"}
        bff_domains.update(domains)
        return self._bff_status(domains=bff_domains)

    def _heartbeat(self, sid, dom, active_jobs=0, queue_depth=0,
                   updated=None, age=0.0):
        imagehub._cluster_status[(sid, dom)] = {
            "server_id": sid, "domain": dom, "lease_id": "",
            "epoch": 0, "active_jobs": active_jobs,
            "queue_depth": queue_depth, "loaded": "[]",
            "gpu_usage": "{}",
            "updated": (time.time() - age if updated is None else updated),
        }

    def _mock_node_status(self, statuses):
        """statuses: sid -> dict | None | Exception。返回调用记录。"""
        calls = []

        def fake(url, tok, timeout=3):
            calls.append({"url": url, "tok": tok, "timeout": timeout})
            # 按 token/地址匹配由各用例显式包装；默认取唯一 sid
            if len(statuses) == 1:
                val = next(iter(statuses.values()))
            else:
                val = None
                for k, v in statuses.items():
                    if k in url:
                        val = v
                        break
            if isinstance(val, Exception):
                raise val
            return val

        imagehub._agent_get_json = fake
        return calls

    def _status(self, headers=None):
        return self.client.get("/api/cluster/deploy-gate/status",
                               headers=ADMIN if headers is None else headers)

    def _json(self, headers=None):
        r = self._status(headers)
        self.assertEqual(r.status_code, 200, r.text[:300])
        return r.json()

    @staticmethod
    def _assert_has_reason(testcase, data, prefix):
        testcase.assertFalse(data["idle"], data)
        testcase.assertTrue(
            any(str(x).startswith(prefix) for x in data["reasons"]),
            f"reasons={data['reasons']} expected prefix={prefix}")


class DeployGateAuthAndShapeTests(_IdleGateTestCase):
    def test_requires_admin(self):
        r = self._status(headers={})
        self.assertEqual(r.status_code, 403)
        r2 = self._status(headers={"X-Admin-Token": "wrong"})
        self.assertEqual(r2.status_code, 403)

    def test_idle_shape_with_stopped_domains_and_no_heartbeats(self):
        self._set_servers(self._server())
        self._tokens({"srv-a": "SECRET-AGENT-TOKEN-A"})
        calls = self._mock_node_status(
            {"srv-a": self._bff_status()})
        r = self._status()
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers.get("cache-control"), "no-store")
        d = r.json()
        self.assertIs(d["ok"], True)
        self.assertIs(d["idle"], True, d)
        self.assertEqual(d["reasons"], [])
        self.assertEqual(d["active_forwards"], 0)
        self.assertEqual(d["active_leases"], 0)
        self.assertEqual(d["waiting"], 0)
        self.assertIsInstance(d["server_time"], (int, float))
        self.assertIn("srv-a", d["servers"])
        self.assertEqual(d["servers"]["srv-a"]["drained"], True)
        self.assertEqual(d["servers"]["srv-a"]["node_status"], "ok")
        self.assertIsInstance(d["domains"], list)
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            calls[0]["url"],
            "http://192.168.0.70:5578/agent/proxy/5569/api/status")
        self.assertEqual(calls[0]["tok"], "SECRET-AGENT-TOKEN-A")
        self.assertLessEqual(calls[0]["timeout"], 5)
        # 不得泄漏 token / hash
        text = r.text
        self.assertNotIn("SECRET-AGENT-TOKEN-A", text)
        self.assertNotIn(imagehub._agent_hash("SECRET-AGENT-TOKEN-A"), text)
        self.assertNotIn("agent_token", text.lower())
        self.assertNotIn("sha256", text.lower())

    def test_non_dict_server_cfg_reported_not_filtered(self):
        self._set_servers("broken", self._server())
        self._tokens({"srv-a": "SECRET-AGENT-TOKEN-A"})
        calls = self._mock_node_status({"srv-a": self._bff_status()})
        d = self._json()
        self.assertFalse(d["idle"])
        self.assertIn("server_cfg_invalid", d["reasons"])
        self.assertEqual(d["servers"]["srv-a"]["node_status"], "ok")
        self.assertEqual(len(calls), 1)
        self.assertNotIn("SECRET-AGENT-TOKEN-A", self._status().text)

    def test_local_and_disabled_servers_skipped(self):
        self._set_servers(
            self._server("local", address="127.0.0.1", drain=False,
                         domains={"IMG": {"enabled": True}}),
            self._server("srv-off", drain=False, enabled=False),
        )
        self._tokens({})
        calls = self._mock_node_status({"srv-a": self._bff_status()})
        d = self._json()
        self.assertIs(d["idle"], True, d)
        self.assertEqual(d["reasons"], [])
        self.assertEqual(calls, [])
        self.assertNotIn("local", d["servers"])
        self.assertNotIn("srv-off", d["servers"])


class DeployGateCenterStateTests(_IdleGateTestCase):
    def setUp(self):
        super().setUp()
        self._set_servers(self._server())
        self._tokens({"srv-a": "SECRET-AGENT-TOKEN-A"})
        self._mock_node_status({"srv-a": self._bff_status()})

    def test_active_forwards_blocks(self):
        imagehub._forward_active_inc()
        imagehub._forward_active_inc()
        d = self._json()
        self._assert_has_reason(self, d, "active_forwards=")
        self.assertIn("active_forwards=2", d["reasons"])
        self.assertEqual(d["active_forwards"], 2)

    def test_waiting_blocks(self):
        imagehub._cluster_waiters.append({
            "id": "w1", "server_id": "srv-a", "domain": "IMG",
            "gpus": {0}, "workers": 1, "mem": 0, "enqueued_at": time.time(),
            "lease": None,
        })
        d = self._json()
        self._assert_has_reason(self, d, "waiting=")
        self.assertEqual(d["waiting"], 1)

    def test_granted_waiter_not_counted_as_waiting(self):
        imagehub._cluster_waiters.append({
            "id": "w1", "server_id": "srv-a", "domain": "IMG",
            "gpus": {0}, "workers": 1, "mem": 0, "enqueued_at": time.time(),
            "lease": {"lease_id": "x"},
        })
        d = self._json()
        self.assertIs(d["idle"], True, d)
        self.assertEqual(d["waiting"], 0)

    def test_active_lease_blocks_and_released_ignored(self):
        imagehub._cluster_leases["l-rel"] = {
            "lease_id": "l-rel", "server_id": "srv-a", "domain": "IMG",
            "gpus": {0}, "workers": 1, "mem_budget_mb": 0, "epoch": 1,
            "state": "released", "expires_at": 0.0,
            "created": time.time(),
        }
        d = self._json()
        self.assertIs(d["idle"], True, d)
        self.assertEqual(d["active_leases"], 0)

        imagehub._cluster_leases["l-act"] = {
            "lease_id": "l-act", "server_id": "srv-a", "domain": "VID",
            "gpus": {1}, "workers": 1, "mem_budget_mb": 0, "epoch": 2,
            "state": "active", "expires_at": 0.0,
            "created": time.time(),
        }
        d = self._json()
        self._assert_has_reason(self, d, "active_leases=")
        self.assertEqual(d["active_leases"], 1)

    def test_unknown_lease_blocks_without_counting_as_active(self):
        imagehub._cluster_leases["l-unknown"] = {
            "lease_id": "l-unknown", "server_id": "srv-a", "domain": "TTS",
            "gpus": {0}, "workers": 1, "mem_budget_mb": 0, "epoch": 3,
            "state": "unknown", "expires_at": time.time() - 1,
            "created": time.time(),
        }
        d = self._json()
        self.assertIs(d["idle"], False, d)
        self.assertEqual(d["active_leases"], 0)
        self.assertEqual(d["unresolved_leases"], 1)
        self.assertIn("unresolved_leases=1", d["reasons"])

    def test_server_not_drained_blocks(self):
        imagehub._settings["servers"][0]["drain"] = False
        d = self._json()
        self.assertFalse(d["idle"])
        self.assertIn("server_not_drained:srv-a", d["reasons"])
        self.assertEqual(d["servers"]["srv-a"]["drained"], False)


class DeployGateNodeTests(_IdleGateTestCase):
    def setUp(self):
        super().setUp()
        self._set_servers(self._server())
        self._tokens({"srv-a": "SECRET-AGENT-TOKEN-A"})

    def _with_status(self, st):
        self._mock_node_status({"srv-a": st})
        return self._json()

    def test_node_unreachable_cases(self):
        # 缺 token：不请求且 reason
        self._tokens({})
        calls = self._mock_node_status({"srv-a": self._bff_status()})
        d = self._json()
        self._assert_has_reason(self, d, "node_status_unreachable:srv-a")
        self.assertEqual(calls, [])
        self.assertEqual(d["servers"]["srv-a"]["node_status"], "unreachable")
        self.assertNotIn("SECRET-AGENT-TOKEN-A", self._status().text)

        # 异常（异常文本含 token）不得泄漏
        self._tokens({"srv-a": "SECRET-AGENT-TOKEN-A"})
        self._mock_node_status({
            "srv-a": RuntimeError("boom SECRET-AGENT-TOKEN-A")})
        r = self._status()
        d = r.json()
        self._assert_has_reason(self, d, "node_status_unreachable:srv-a")
        self.assertNotIn("SECRET-AGENT-TOKEN-A", r.text)
        self.assertNotIn("boom", r.text)

        # 非 dict 响应
        self._mock_node_status({"srv-a": ["not", "dict"]})
        d = self._json()
        self._assert_has_reason(self, d, "node_status_unreachable:srv-a")

    def test_node_failure_does_not_skip_other_nodes(self):
        self._set_servers(
            self._server("srv-a", address="192.168.0.70"),
            self._server("srv-b", address="192.168.0.71",
                         drain=False),
        )
        self._tokens({"srv-a": "SECRET-A", "srv-b": "SECRET-B"})
        urls = []

        def fake(url, tok, timeout=3):
            urls.append(url)
            if "192.168.0.70" in url:
                return self._bff_status()
            raise RuntimeError("boom SECRET-B")

        imagehub._agent_get_json = fake
        r = self._status()
        d = r.json()
        self.assertFalse(d["idle"])
        self.assertIn("node_status_unreachable:srv-b", d["reasons"])
        self.assertIn("server_not_drained:srv-b", d["reasons"])
        self.assertEqual(d["servers"]["srv-a"]["node_status"], "ok")
        self.assertEqual(d["servers"]["srv-b"]["node_status"],
                         "unreachable")
        self.assertEqual(len(urls), 2)
        self.assertNotIn("SECRET-A", r.text)
        self.assertNotIn("SECRET-B", r.text)

    def test_bff_busy_and_switching(self):
        for over in (
            {"busy": True},
            {"busy": None},
            {"switching": True},
            {"switching": None},
        ):
            st = self._bff_status()
            for k, v in over.items():
                if v is None:
                    st.pop(k, None)
                else:
                    st[k] = v
            d = self._with_status(st)
            prefix = ("node_busy:srv-a" if "busy" in over
                      else "node_switching:srv-a")
            self._assert_has_reason(self, d, prefix)

    def test_bff_queue_blocks_and_invalid(self):
        cases = []
        st = self._bff_status()
        st["queue"]["waiting"] = 1
        cases.append(st)
        st = self._bff_status()
        st["queue"]["targets"]["direct:qwen"]["active"] = 1
        cases.append(st)
        st = self._bff_status()
        st["queue"]["targets"]["direct:qwen"]["waiting"] = 2
        cases.append(st)
        st = self._bff_status()
        st["queue"]["targets"]["direct:qwen"]["active"] = "0"
        cases.append(st)
        st = self._bff_status()
        st["queue"]["targets"]["direct:qwen"] = {"active": 0}
        cases.append(st)
        st = self._bff_status()
        st["queue"]["waiting"] = "0"
        cases.append(st)
        st = self._bff_status()
        st["queue"]["targets"] = []
        cases.append(st)
        st = self._bff_status()
        st["queue"] = None
        cases.append(st)
        st = self._bff_status()
        st.pop("queue")
        cases.append(st)
        for st in cases:
            d = self._with_status(st)
            self._assert_has_reason(self, d, "node_queue_")

    def test_bff_tts_queue_blocks_and_invalid(self):
        cases = []
        st = self._bff_status()
        st["tts_queue"]["waiting"] = 1
        cases.append(st)
        st = self._bff_status()
        st["tts_queue"]["loading_total"] = 2
        cases.append(st)
        st = self._bff_status()
        st["tts_queue"]["targets"]["lane0"]["active"] = 1
        cases.append(st)
        st = self._bff_status()
        st["tts_queue"]["targets"]["lane0"]["waiting"] = 1
        cases.append(st)
        st = self._bff_status()
        st["tts_queue"]["targets"]["lane0"]["waiting"] = True
        cases.append(st)
        st = self._bff_status()
        st["tts_queue"]["waiting"] = None
        cases.append(st)
        st = self._bff_status()
        st["tts_queue"].pop("loading_total")
        cases.append(st)
        st = self._bff_status()
        st["tts_queue"] = None
        cases.append(st)
        st = self._bff_status()
        st.pop("tts_queue")
        cases.append(st)
        for st in cases:
            d = self._with_status(st)
            self._assert_has_reason(self, d, "node_tts_queue_")

    def test_bff_tts_blocks_and_invalid(self):
        for mutate, prefix in (
            (lambda s: s["tts"].__setitem__("active", 1), "node_tts_"),
            (lambda s: s["tts"].__setitem__("pending", 1), "node_tts_"),
            (lambda s: s["tts"].__setitem__("active", "0"), "node_tts_"),
            (lambda s: s["tts"].pop("pending"), "node_tts_"),
            (lambda s: s.__setitem__("tts", None), "node_tts_"),
            (lambda s: s.pop("tts"), "node_tts_"),
        ):
            st = self._bff_status()
            mutate(st)
            d = self._with_status(st)
            self._assert_has_reason(self, d, prefix)

    def test_bff_tela_pools(self):
        for st in (
            self._bff_status(pools={"tela": {"h3v": 1}}),
            self._bff_status(pools={"tela": {"h3v": "0"}}),
            self._bff_status(pools={"tela": None}),
            self._bff_status(pools="bad"),
            self._bff_status(pools={}),
            self._bff_status(pools={"tela": {"h3v": 10 ** 400}}),
        ):
            d = self._with_status(st)
            self._assert_has_reason(self, d, "node_tela_")
        # fail-closed：缺失 pools / pools.tela 均为 reason；tela 空 dict 允许
        st = self._bff_status()
        st.pop("pools", None)
        d = self._with_status(st)
        self._assert_has_reason(self, d, "node_tela_")
        st = self._bff_status()
        del st["pools"]["tela"]
        d = self._with_status(st)
        self._assert_has_reason(self, d, "node_tela_")
        st = self._bff_status(pools={"tela": {}})
        d = self._with_status(st)
        self.assertIs(d["idle"], True, d)

    def test_bff_domains_busy_or_invalid(self):
        for dom, val in (("IMG", "busy"), ("VID", "loading"),
                         ("TTS", "unknown"), ("ASR", None)):
            st = self._bff_status()
            st["domains"][dom] = val
            d = self._with_status(st)
            self._assert_has_reason(self, d, f"node_domain_")
        st = self._bff_status()
        st["domains"] = None
        d = self._with_status(st)
        self._assert_has_reason(self, d, "node_domain")
        st = self._bff_status()
        st.pop("domains")
        d = self._with_status(st)
        self._assert_has_reason(self, d, "node_domain")
        st = self._bff_status()
        st["domains"].pop("ASR")
        d = self._with_status(st)
        self._assert_has_reason(self, d, "node_domain_invalid:srv-a:ASR")


class DeployGateHeartbeatTests(_IdleGateTestCase):
    def setUp(self):
        super().setUp()
        self._set_servers(self._server())
        self._tokens({"srv-a": "SECRET-AGENT-TOKEN-A"})
        self._mock_node_status({"srv-a": self._bff_status()})

    def test_overflow_values_do_not_500(self):
        big = 10 ** 400
        res = imagehub._deploy_gate_evaluate(
            server_time=time.time(), active_forwards=0, leases=[],
            waiting=[],
            heartbeat_domains=[{
                "server_id": "srv-a", "domain": "IMG",
                "updated": big, "active_jobs": 0, "queue_depth": 0,
            }],
            servers_cfg=[], node_statuses={})
        self.assertFalse(res["idle"])
        self.assertIn("stale_heartbeat:srv-a:IMG", res["reasons"])
        self.assertIsNone(res["domains"][0]["updated"])
        res2 = imagehub._deploy_gate_evaluate(
            server_time=big, active_forwards=0, leases=[], waiting=[],
            heartbeat_domains=[{
                "server_id": "srv-a", "domain": "VID",
                "updated": time.time(), "active_jobs": 0,
                "queue_depth": 0,
            }],
            servers_cfg=[], node_statuses={})
        self.assertFalse(res2["idle"])
        self.assertIn("stale_heartbeat:srv-a:VID", res2["reasons"])

    def test_heartbeat_stale_or_future_blocks(self):
        self._heartbeat("srv-a", "IMG", updated=time.time() - 31)
        d = self._json()
        self.assertFalse(d["idle"])
        self.assertIn("stale_heartbeat:srv-a:IMG", d["reasons"])
        self.assertIsInstance(d["domains"], list)

    def test_heartbeat_stopped_domain_still_validated(self):
        # BFF 报 stopped 但已有心跳必须严格校验：过期仍阻塞
        self._heartbeat("srv-a", "IMG", updated=time.time() - 60)
        d = self._json()
        self.assertFalse(d["idle"])
        self.assertIn("stale_heartbeat:srv-a:IMG", d["reasons"])

        # 新鲜空闲心跳（即使 stopped）允许
        self._heartbeat("srv-a", "IMG", updated=time.time() - 1)
        d = self._json()
        self.assertIs(d["idle"], True, d)

    def test_heartbeat_future_or_nonfinite_blocks(self):
        for upd in (time.time() + 60, float("inf"), float("nan"), 0.0):
            imagehub._cluster_status.clear()
            self._heartbeat("srv-a", "IMG", updated=upd)
            d = self._json()
            self.assertFalse(d["idle"], f"updated={upd!r}")
            self.assertTrue(any(x.startswith("stale_heartbeat:srv-a:IMG")
                                for x in d["reasons"]), d["reasons"])

    def test_heartbeat_active_or_queue_blocks(self):
        self._heartbeat("srv-a", "IMG", active_jobs=1)
        d = self._json()
        self.assertFalse(d["idle"])
        self.assertTrue(any(x.startswith("heartbeat_busy:srv-a:IMG")
                            for x in d["reasons"]), d["reasons"])

        imagehub._cluster_status.clear()
        self._heartbeat("srv-a", "VID", queue_depth=1)
        d = self._json()
        self.assertFalse(d["idle"])
        self.assertTrue(any(x.startswith("heartbeat_busy:srv-a:VID")
                            for x in d["reasons"]), d["reasons"])

    def test_required_base_domain_missing_heartbeat(self):
        for dom in ("IMG", "VID", "TTS", "ASR"):
            imagehub._cluster_status.clear()
            self._mock_node_status({
                "srv-a": self._ready_status(**{dom: "ready"})})
            d = self._json()
            self.assertFalse(d["idle"], dom)
            self.assertIn(f"missing_heartbeat:srv-a:{dom}", d["reasons"])
            # 提供新鲜空闲心跳后允许
            self._heartbeat("srv-a", dom, updated=time.time() - 1)
            d = self._json()
            self.assertIs(d["idle"], True, (dom, d))
            # 心跳忙/过期仍阻塞
            self._heartbeat("srv-a", dom, active_jobs=1,
                            updated=time.time() - 1)
            d = self._json()
            self.assertFalse(d["idle"], dom)

    def test_stopped_domain_without_heartbeat_allowed(self):
        self._mock_node_status({"srv-a": self._bff_status()})
        d = self._json()
        self.assertIs(d["idle"], True, d)
        self.assertEqual(d["domains"], [])

    def test_ocr_paddleocr_required_by_config_or_existing_heartbeat(self):
        # 配置 OCR enabled 为真且无心跳 -> 缺失阻塞
        s = self._server(domains={"OCR": {"enabled": True}})
        self._set_servers(s)
        d = self._json()
        self.assertFalse(d["idle"])
        self.assertIn("missing_heartbeat:srv-a:OCR", d["reasons"])
        # 新鲜空闲心跳后允许
        self._heartbeat("srv-a", "OCR", updated=time.time() - 1)
        d = self._json()
        self.assertIs(d["idle"], True, d)

        # 配置 PADDLEOCR enabled 为真且无心跳 -> 缺失阻塞
        imagehub._cluster_status.clear()
        self._set_servers(self._server(
            domains={"PADDLEOCR": {"enabled": True}}))
        d = self._json()
        self.assertFalse(d["idle"])
        self.assertIn("missing_heartbeat:srv-a:PADDLEOCR", d["reasons"])

        # 配置未启用但已有 PADDLEOCR 心跳 -> 仍严格校验
        imagehub._cluster_status.clear()
        self._set_servers(self._server(
            domains={"PADDLEOCR": {"enabled": False}}))
        self._heartbeat("srv-a", "PADDLEOCR", updated=time.time() - 1)
        d = self._json()
        self.assertIs(d["idle"], True, d)
        self._heartbeat("srv-a", "PADDLEOCR", updated=time.time() - 60)
        d = self._json()
        self.assertFalse(d["idle"])
        self.assertIn("stale_heartbeat:srv-a:PADDLEOCR", d["reasons"])

    def test_existing_heartbeat_for_other_sid_still_validated(self):
        self._heartbeat("srv-other", "IMG", updated=time.time() - 60)
        d = self._json()
        self.assertFalse(d["idle"])
        self.assertIn("stale_heartbeat:srv-other:IMG", d["reasons"])


class DeployGateReadOnlyTests(_IdleGateTestCase):
    def test_no_control_calls_and_no_state_mutation(self):
        self._set_servers(self._server(
            domains={"OCR": {"enabled": True}}))
        self._tokens({"srv-a": "SECRET-AGENT-TOKEN-A"})
        self._mock_node_status({"srv-a": self._ready_status()})
        self._heartbeat("srv-a", "IMG", updated=time.time() - 1)
        self._heartbeat("srv-a", "OCR", updated=time.time() - 1)
        before_settings = copy.deepcopy(imagehub._settings)
        before_leases = copy.deepcopy(imagehub._cluster_leases)
        before_waiters = copy.deepcopy(imagehub._cluster_waiters)
        before_status = copy.deepcopy(imagehub._cluster_status)
        forbidden = (
            "_cluster_grant", "_cluster_release_locked", "_cluster_acquire",
            "_cluster_write_lease", "_cluster_dispatch_waiters_locked",
            "_cluster_heartbeat_put", "api_cluster_acquire",
            "api_cluster_release", "api_cluster_lease_acquire",
            "api_cluster_lease_release", "api_cluster_heartbeat",
            "api_cluster_lease_heartbeat", "_save_settings", "_save_servers",
        )
        patches = [mock.patch.object(
            imagehub, name,
            side_effect=AssertionError(f"control called: {name}"))
            for name in forbidden]
        for p in patches:
            p.start()
        try:
            r = self._status()
            self.assertEqual(r.status_code, 200)
            self.assertIs(r.json()["idle"], True, r.json())
        finally:
            for p in patches:
                p.stop()
        self.assertEqual(imagehub._settings, before_settings)
        self.assertEqual(imagehub._cluster_leases, before_leases)
        self.assertEqual(imagehub._cluster_waiters, before_waiters)
        self.assertEqual(imagehub._cluster_status, before_status)


# ==================== _center_forward 在途计数 ====================
class GateLocalParityTests(_IdleGateTestCase):
    def test_local_flag_is_ignored_even_with_nonlocal_id(self):
        cfg = [{"id": "srv-local", "local": True, "enabled": True,
                "drain": False}]
        result = imagehub._deploy_gate_evaluate(
            time.time(), 0, [], [], [], cfg, {"srv-local": None})
        self.assertTrue(result["idle"], result)
        self.assertNotIn("srv-local", result["servers"])


# ==================== _center_forward 在途计数 ====================
class _FakeOpener:
    def __init__(self, status=200, headers=None, body=b'{"ok":true}',
                 exc=None, on_open=None):
        self.status = status
        self.headers = (headers if headers is not None
                        else {"content-type": "application/json"})
        self.body = body
        self.exc = exc
        self.on_open = on_open
        self.calls = 0

    def open(self, req, timeout=None):
        self.calls += 1
        if self.on_open:
            self.on_open(req, timeout)
        if self.exc is not None:
            raise self.exc

        class _Resp:
            def __init__(self, status, headers, body):
                self.status = status
                self.headers = headers
                self._body = body

            def read(self, n=-1):
                if not self._body:
                    return b""
                if n is None or n < 0 or n >= len(self._body):
                    out, self._body = self._body, b""
                    return out
                out, self._body = self._body[:n], self._body[n:]
                return out

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        return _Resp(self.status, self.headers, self.body)


class CenterForwardCounterTests(_IdleGateTestCase):
    def setUp(self):
        super().setUp()
        imagehub.APP_ROLE = "center"
        imagehub.DOMAIN_URL = ""
        imagehub.DOMAIN_TOKEN = ""
        imagehub._settings["domain_targets"] = {}

    @staticmethod
    def _request(path, method="GET", body=b"", session=None,
                 headers=None):
        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}
        scope = {
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": method,
            "scheme": "http", "path": path, "raw_path": path.encode(),
            "query_string": b"",
            "headers": [(k.lower().encode("latin-1"),
                         v.encode("latin-1"))
                        for k, v in (headers or {}).items()],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 5569),
            "session": ({"user": {"id": "1", "username": "admin",
                                  "is_admin": True}}
                        if session is None else session),
        }
        return Request(scope, receive)

    def _run(self, request, call_next):
        async def go():
            return await imagehub._center_forward(request, call_next)
        return asyncio.run(go())

    def test_401_counts_during_auth_and_returns_to_zero(self):
        seen = {}

        def fake_auth(req, body):
            seen["count"] = imagehub._forward_active_count()
            return False

        imagehub._forward_auth_ok = fake_auth
        r = self._run(
            self._request("/v1/images/generations", method="POST", body=b"{}"),
            lambda req: (_ for _ in ()).throw(
                AssertionError("call_next should not run")))
        self.assertEqual(r.status_code, 401)
        # 进入转发范围即计入；鉴权尚未完成时不能假装空闲。
        self.assertEqual(seen["count"], 1)
        self.assertEqual(imagehub._forward_active_count(), 0)

    def test_slow_body_counts_and_gate_is_not_idle(self):
        seen = {}

        def fake_auth(req, body):
            seen["auth_count"] = imagehub._forward_active_count()
            return False

        imagehub._forward_auth_ok = fake_auth

        async def go():
            release = asyncio.Event()

            class SlowBodyRequest:
                def __init__(self):
                    self.url = SimpleNamespace(
                        path="/v1/images/generations")
                    self.method = "POST"
                    self.headers = {"content-type": "application/json"}

                async def stream(self):
                    await release.wait()
                    yield b"{}"

            task = asyncio.create_task(imagehub._center_forward(
                SlowBodyRequest(),
                lambda req: (_ for _ in ()).throw(
                    AssertionError("call_next should not run"))))
            await asyncio.sleep(0.05)
            self.assertFalse(task.done())
            self.assertEqual(imagehub._forward_active_count(), 1)
            r_gate = await asyncio.to_thread(
                lambda: self.client.get(
                    "/api/cluster/deploy-gate/status", headers=ADMIN))
            self.assertEqual(r_gate.status_code, 200)
            self.assertIs(r_gate.json()["idle"], False)
            release.set()
            r = await task
            self.assertEqual(r.status_code, 401)
            self.assertEqual(seen["auth_count"], 1)
            self.assertEqual(imagehub._forward_active_count(), 0)

        asyncio.run(go())

    def test_slow_body_times_out_and_releases_count(self):
        async def go():
            class SlowBodyRequest:
                def __init__(self):
                    self.url = SimpleNamespace(
                        path="/v1/images/generations")
                    self.method = "POST"
                    self.headers = {"content-type": "application/json"}

                async def stream(self):
                    await asyncio.Event().wait()
                    yield b"{}"

            with mock.patch.object(imagehub, "_FORWARD_BODY_TIMEOUT_S", 0.01):
                r = await imagehub._center_forward(
                    SlowBodyRequest(),
                    lambda req: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            self.assertEqual(r.status_code, 408)
            self.assertEqual(imagehub._forward_active_count(), 0)

        asyncio.run(asyncio.wait_for(go(), timeout=1))

    def test_503_target_error_returns_to_zero(self):
        seen = {}

        def fake_target(path):
            seen["count"] = imagehub._forward_active_count()
            return "ERR", "server_draining", "srv-a"

        imagehub._forward_auth_ok = lambda req, body: True
        imagehub._forward_target = fake_target
        r = self._run(
            self._request("/v1/images/generations", method="POST", body=b"{}"),
            lambda req: (_ for _ in ()).throw(
                AssertionError("call_next should not run")))
        self.assertEqual(r.status_code, 503)
        self.assertEqual(seen["count"], 1)
        self.assertEqual(imagehub._forward_active_count(), 0)

    def test_local_fallback_counted_and_zero_after(self):
        seen = {}

        def fake_target(path):
            seen["target_count"] = imagehub._forward_active_count()
            return None, None, ""

        async def call_next(req):
            seen["next_count"] = imagehub._forward_active_count()
            return Response(content=b"local", status_code=200)

        imagehub._forward_auth_ok = lambda req, body: True
        imagehub._forward_target = fake_target
        r = self._run(
            self._request("/api/status", method="GET"), call_next)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(seen["target_count"], 1)
        self.assertEqual(seen["next_count"], 1)
        self.assertEqual(imagehub._forward_active_count(), 0)

    def test_success_counted_and_zero_after(self):
        seen = {}
        opener = _FakeOpener(
            on_open=lambda req, timeout: seen.__setitem__(
                "count", imagehub._forward_active_count()))
        imagehub._forward_auth_ok = lambda req, body: True
        imagehub._forward_target = lambda path: (
            "http://127.0.0.1:5578/agent/proxy/5569", "tok-a", "srv-a")
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go():
                r = await imagehub._center_forward(
                    self._request("/v1/images/generations", method="POST",
                                  body=b'{"p":1}',
                                  headers={"content-type": "application/json"}),
                    lambda req: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
                chunks = []
                async for c in r.body_iterator:
                    chunks.append(c)
                return r, b"".join(chunks)
            r, body = asyncio.run(go())
        self.assertEqual(r.status_code, 200)
        self.assertEqual(body, b'{"ok":true}')
        self.assertEqual(opener.calls, 1)
        self.assertEqual(seen["count"], 1)
        # close 完成前计数保持，完成后归零（后台关闭）
        deadline = time.monotonic() + 1.0
        while (imagehub._forward_active_count() != 0
               and time.monotonic() < deadline):
            time.sleep(0.005)
        self.assertEqual(imagehub._forward_active_count(), 0)

    def test_upstream_exception_returns_to_zero(self):
        opener = _FakeOpener(exc=RuntimeError("upstream down"))
        imagehub._forward_auth_ok = lambda req, body: True
        imagehub._forward_target = lambda path: (
            "http://127.0.0.1:5578/agent/proxy/5569", "tok-a", "srv-a")
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r = self._run(
                self._request("/v1/images/generations", method="POST",
                              body=b'{"p":1}'),
                lambda req: (_ for _ in ()).throw(
                    AssertionError("call_next should not run")))
        self.assertEqual(r.status_code, 503)
        self.assertIn(b"domain_unreachable", r.body)
        self.assertEqual(imagehub._forward_active_count(), 0)

    def test_deploy_gate_path_not_counted(self):
        seen = {}

        async def call_next(req):
            seen["count"] = imagehub._forward_active_count()
            return Response(content=b"ok", status_code=200)

        imagehub._forward_auth_ok = lambda req, body: (_ for _ in ()).throw(
            AssertionError("auth should not run for non-forward path"))
        imagehub._forward_target = lambda path: (_ for _ in ()).throw(
            AssertionError("target should not run for non-forward path"))
        r = self._run(
            self._request("/api/cluster/deploy-gate/status", method="GET"),
            call_next)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(seen["count"], 0)
        self.assertEqual(imagehub._forward_active_count(), 0)

    def test_cancelled_outer_keeps_count_until_thread_finishes(self):
        opened = threading.Event()
        finish = threading.Event()
        threads = []

        class BlockingOpener:
            def open(self, req, timeout=None):
                opened.set()
                if not finish.wait(2):
                    raise RuntimeError("test opener timeout")

                class _R:
                    status = 200
                    headers = {"content-type": "application/json"}
                    _sent = False

                    def read(self, n=-1):
                        if self._sent:
                            return b""
                        self._sent = True
                        return b'{"ok":true}'

                    def __enter__(self):
                        return self

                    def __exit__(self, *a):
                        return False

                return _R()

        async def fake_run_in_threadpool(func):
            t = threading.Thread(target=func, daemon=True)
            t.start()
            threads.append(t)
            if not opened.wait(2):
                raise RuntimeError("worker did not start")
            raise asyncio.CancelledError()

        imagehub._forward_auth_ok = lambda req, body: True
        imagehub._forward_target = lambda path: (
            "http://127.0.0.1:5578/agent/proxy/5569", "tok-a", "srv-a")
        with mock.patch.object(imagehub, "run_in_threadpool",
                               fake_run_in_threadpool), \
                mock.patch.object(imagehub, "_AGENT_OPENER",
                                  BlockingOpener()):
            async def go():
                with self.assertRaises(asyncio.CancelledError):
                    await imagehub._center_forward(
                        self._request(
                            "/v1/images/generations", method="POST",
                            body=b'{"p":1}'),
                        lambda req: (_ for _ in ()).throw(
                            AssertionError("call_next should not run")))
            asyncio.run(go())
            # 外层已取消，但工作线程仍在上游请求：计数必须保持 1
            self.assertEqual(imagehub._forward_active_count(), 1)
            finish.set()
            threads[0].join(2)
            deadline = time.monotonic() + 1.0
            while (imagehub._forward_active_count() != 0
                   and time.monotonic() < deadline):
                time.sleep(0.005)
            self.assertEqual(imagehub._forward_active_count(), 0)
        self.assertEqual(imagehub._forward_active_count(), 0)

    @staticmethod
    def _blocking_opener(opened, finish):
        class _Resp:
            status = 200
            headers = {"content-type": "application/json"}
            _sent = False

            def read(self, n=-1):
                if self._sent:
                    return b""
                self._sent = True
                return b'{"ok":true}'

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class BlockingOpener:
            def open(self, req, timeout=None):
                opened.set()
                if not finish.wait(2):
                    raise RuntimeError("test opener timeout")
                return _Resp()

        return BlockingOpener()

    def test_cancelled_before_do_starts_releases_count(self):
        called = []

        async def fake_run_in_threadpool(func):
            called.append(func)
            raise asyncio.CancelledError()

        imagehub._forward_auth_ok = lambda req, body: True
        imagehub._forward_target = lambda path: (
            "http://127.0.0.1:5578/agent/proxy/5569", "tok-a", "srv-a")
        with mock.patch.object(imagehub, "run_in_threadpool",
                               fake_run_in_threadpool):
            async def go():
                with self.assertRaises(asyncio.CancelledError):
                    await imagehub._center_forward(
                        self._request(
                            "/v1/images/generations", method="POST",
                            body=b'{"p":1}'),
                        lambda req: (_ for _ in ()).throw(
                            AssertionError("call_next should not run")))
            asyncio.run(go())
        self.assertEqual(len(called), 1)
        # _do 从未启动：外层 outer_done 必须释放计数
        self.assertEqual(imagehub._forward_active_count(), 0)

    def test_cancelled_late_worker_never_dispatches(self):
        """外层已结束时，迟到的线程不得重新计数或向上游发请求。"""
        opened = threading.Event()
        finish = threading.Event()
        captured = []

        async def fake_run_in_threadpool(func):
            captured.append(func)
            raise asyncio.CancelledError()

        opener = self._blocking_opener(opened, finish)
        imagehub._forward_auth_ok = lambda req, body: True
        imagehub._forward_target = lambda path: (
            "http://127.0.0.1:5578/agent/proxy/5569", "tok-a", "srv-a")
        with mock.patch.object(imagehub, "run_in_threadpool",
                               fake_run_in_threadpool), \
                mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go():
                with self.assertRaises(asyncio.CancelledError):
                    await imagehub._center_forward(
                        self._request(
                            "/v1/images/generations", method="POST",
                            body=b'{"p":1}'),
                        lambda req: (_ for _ in ()).throw(
                            AssertionError("call_next should not run")))
            asyncio.run(go())
            self.assertEqual(imagehub._forward_active_count(), 0)
            self.assertEqual(len(captured), 1)
            t = threading.Thread(target=captured[0], daemon=True)
            t.start()
            t.join(2)
            self.assertFalse(t.is_alive())
            self.assertEqual(imagehub._forward_active_count(), 0)
            self.assertFalse(opened.is_set(),
                             "取消后的迟到 worker 不得调用上游 opener")

    def test_forward_lease_repeated_idempotent(self):
        imagehub._forward_active_inc()
        lease = imagehub._ForwardLease()
        self.assertEqual(imagehub._forward_active_count(), 1)
        lease.outer_done()
        lease.outer_done()
        self.assertEqual(imagehub._forward_active_count(), 0)
        # 外层已结束后，迟到 worker 不得重新计入或派发
        self.assertFalse(lease.worker_start())
        self.assertFalse(lease.worker_start())
        self.assertEqual(imagehub._forward_active_count(), 0)
        lease.worker_done()
        lease.worker_done()
        self.assertEqual(imagehub._forward_active_count(), 0)
        lease.outer_done()
        lease.worker_done()
        self.assertEqual(imagehub._forward_active_count(), 0)

    def test_forward_lease_concurrent_done_idempotent(self):
        imagehub._forward_active_inc()
        lease = imagehub._ForwardLease()
        lease.worker_start()
        self.assertEqual(imagehub._forward_active_count(), 1)
        barrier = threading.Barrier(10)
        errors = []

        def run(op):
            try:
                barrier.wait(2)
                op()
            except Exception as e:
                errors.append(e)

        ops = [lease.outer_done] * 5 + [lease.worker_done] * 5
        threads = [threading.Thread(target=run, args=(op,), daemon=True)
                   for op in ops]
        for t in threads:
            t.start()
        for t in threads:
            t.join(2)
        self.assertEqual(errors, [])
        self.assertFalse(any(t.is_alive() for t in threads))
        self.assertEqual(imagehub._forward_active_count(), 0)
        lease.outer_done()
        lease.worker_done()
        self.assertEqual(imagehub._forward_active_count(), 0)

    def test_inner_helper_exception_still_decrements(self):
        async def call_next(req):
            raise ValueError("local route exploded")

        imagehub._forward_auth_ok = lambda req, body: True
        imagehub._forward_target = lambda path: (None, None, "")
        with self.assertRaises(ValueError):
            self._run(self._request("/api/status", method="GET"), call_next)
        self.assertEqual(imagehub._forward_active_count(), 0)


if __name__ == "__main__":
    unittest.main()
