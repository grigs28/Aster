"""GPU 卡池 P0a Task 2：节点心跳专用鉴权入口测试（0.39.61）。

验证：
- 旧管理员 `/api/cluster/heartbeat` 有效请求兼容（管理员鉴权保留）；
- 新节点端点 `/api/cluster/lease/heartbeat` 复用 `_node_lease_auth`，
  server_id 只来自 token，忽略 body 伪造 sid；
- 错误/缺失/禁用 token 一律 401；
- 非法 domain、负数/布尔计数、错误负载为明确 4xx，且不写入内存/DB；
- DB 失败语义与旧端点一致（内存更新、返回 ok、不抛 500）；
- 中心重启后数据库旧心跳不恢复为实时内存状态；
- 心跳不调用租约/配置控制函数，不改变租约/waiter。

每个用例使用独立临时 SQLite、隔离 PG 环境与集群内存态，不触碰开发机/
生产账本，不启动真实 Agent 网络。
"""
import copy
import json
import os
import tempfile
import time
import unittest
from unittest import mock

from fastapi import HTTPException
from fastapi.testclient import TestClient

import app as imagehub  # noqa: E402

ADMIN_TOKEN = "test-admin-token"


def _server(sid, token, enabled=True):
    return {
        "id": sid, "label": sid, "address": "192.168.0.99",
        "enabled": enabled, "drain": False, "domains": {},
        "agent_token_hash": imagehub._agent_hash(token),
        "managed_gpus_cached": [0],
        "gpus_cached": [0],
        "gpus_cached_at": time.time(),
        "reserved_gpus": [],
    }


class _TempDBTestCase(unittest.TestCase):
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
        self._old_admin_token = os.environ.get("IMAGEHUB_ADMIN_TOKEN")
        with imagehub._agent_status_lock:
            self._old_agent_status = copy.deepcopy(imagehub._agent_status)
        self._old_pg_env = {k: os.environ.get(k) for k in self.PG_ENV}
        for key in self.PG_ENV:
            os.environ.pop(key, None)

        self._tmpdir = tempfile.TemporaryDirectory(
            prefix="imagehub-cluster-heartbeat-case-")
        imagehub.DB_PATH = os.path.join(self._tmpdir.name, "imagehub.db")
        imagehub._schema_ready = False
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_status.clear()
        imagehub._cluster_ready = False
        imagehub._cluster_sweeper = None
        with imagehub._agent_status_lock:
            imagehub._agent_status.clear()
        imagehub._settings.clear()
        imagehub._settings.update({
            "servers": [
                _server("srv-a", "tok-a"),
                _server("srv-b", "tok-b"),
                _server("srv-disabled", "tok-disabled", enabled=False),
            ],
            "reserved_gpus": [],
            "local_domains": {},
            "img_models": {},
            "tts_models": {},
            "asr_models": {},
            "local_agent_token_hash": imagehub._agent_hash("tok-local"),
        })
        os.environ["IMAGEHUB_ADMIN_TOKEN"] = ADMIN_TOKEN
        self.assertFalse(imagehub._pg_enabled())
        self.assertTrue(self._db_path_isolated(),
                        f"DB_PATH 未隔离到临时目录: {imagehub.DB_PATH}")

        self._p_sweep = mock.patch.object(
            imagehub, "_cluster_sweep_loop", return_value=None)
        self._p_sweep.start()
        imagehub._cluster_ensure()
        imagehub._cluster_leases.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_status.clear()
        self.client = TestClient(imagehub.app)
        self.admin_headers = {"X-Admin-Token": ADMIN_TOKEN}

    def tearDown(self):
        self._p_sweep.stop()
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
        if self._old_admin_token is None:
            os.environ.pop("IMAGEHUB_ADMIN_TOKEN", None)
        else:
            os.environ["IMAGEHUB_ADMIN_TOKEN"] = self._old_admin_token
        for key, value in self._old_pg_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._tmpdir.cleanup()

    def _db_path_isolated(self):
        root = os.path.realpath(self._tmpdir.name) + os.sep
        return os.path.realpath(imagehub.DB_PATH).startswith(root)

    def _db_rows(self):
        self.assertFalse(imagehub._pg_enabled())
        self.assertTrue(self._db_path_isolated())
        conn = imagehub.db()
        try:
            return conn.execute(
                "SELECT server_id,domain,lease_id,epoch,active_jobs,"
                "queue_depth,loaded,gpu_usage,updated "
                "FROM cluster_status ORDER BY server_id,domain").fetchall()
        finally:
            conn.close()

    def _admin_post(self, payload, headers=None):
        return self.client.post(
            "/api/cluster/heartbeat", json=payload,
            headers=self.admin_headers if headers is None else headers)

    def _node_post(self, payload, token="tok-a", headers=None):
        if headers is None:
            headers = {"X-Agent-Token": token} if token is not None else {}
        return self.client.post(
            "/api/cluster/lease/heartbeat", json=payload, headers=headers)

    def _node_raw(self, content=None, headers=None):
        kwargs = {"headers": headers or {}}
        if content is not None:
            kwargs["content"] = content
        return self.client.post("/api/cluster/lease/heartbeat", **kwargs)

    @staticmethod
    def _base_payload(**overrides):
        p = {
            "domain": "IMG",
            "lease_id": "lease-1",
            "epoch": 2,
            "active_jobs": 1,
            "queue_depth": 3,
            "loaded_models": ["qwen"],
            "gpu_usage": {"0": 1024},
        }
        p.update(overrides)
        return p


class ClusterHeartbeatAuthTests(_TempDBTestCase):
    def test_admin_heartbeat_valid_request_compatible(self):
        """旧管理员端点有效请求保持原有语义与落库行为。"""
        p = self._base_payload(server_id="srv-a", domain="img")
        r = self._admin_post(p)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json(), {"ok": True})
        st = imagehub._cluster_status[("srv-a", "IMG")]
        self.assertEqual(st["server_id"], "srv-a")
        self.assertEqual(st["domain"], "IMG")
        self.assertEqual(st["lease_id"], "lease-1")
        self.assertEqual(st["epoch"], 2)
        self.assertEqual(st["active_jobs"], 1)
        self.assertEqual(st["queue_depth"], 3)
        self.assertEqual(json.loads(st["loaded"]), ["qwen"])
        self.assertEqual(json.loads(st["gpu_usage"]), {"0": 1024})
        self.assertGreater(st["updated"], 0)
        rows = self._db_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], "srv-a")
        self.assertEqual(rows[0][1], "IMG")
        self.assertEqual(rows[0][2], "lease-1")
        self.assertEqual(rows[0][3], 2)
        self.assertEqual(rows[0][4], 1)
        self.assertEqual(rows[0][5], 3)
        self.assertEqual(json.loads(rows[0][6]), ["qwen"])
        self.assertEqual(json.loads(rows[0][7]), {"0": 1024})

    def test_admin_heartbeat_defaults_local_minimal_payload(self):
        """旧管理员端点缺省 server_id=local、缺省计数字段/负载为 0/空。"""
        r = self._admin_post({"domain": "IMG"})
        self.assertEqual(r.status_code, 200, r.text)
        st = imagehub._cluster_status[("local", "IMG")]
        self.assertEqual(st["server_id"], "local")
        self.assertEqual(st["lease_id"], "")
        self.assertEqual(st["epoch"], 0)
        self.assertEqual(st["active_jobs"], 0)
        self.assertEqual(st["queue_depth"], 0)
        self.assertEqual(json.loads(st["loaded"]), [])
        self.assertEqual(json.loads(st["gpu_usage"]), {})
        self.assertEqual(len(self._db_rows()), 1)

    def test_admin_endpoint_requires_admin_not_node_token(self):
        """管理端点保留管理员鉴权；节点 token 不能替代管理员。"""
        r = self._admin_post({"domain": "IMG"}, headers={})
        self.assertEqual(r.status_code, 403, r.text)
        r = self._admin_post({"domain": "IMG"},
                             headers={"X-Agent-Token": "tok-a"})
        self.assertEqual(r.status_code, 403, r.text)
        self.assertEqual(imagehub._cluster_status, {})
        self.assertEqual(self._db_rows(), [])

    def test_node_token_binds_sid_and_ignores_body_sid(self):
        """节点端点 sid 只来自 token，body 自报其它 sid 被忽略。"""
        p = self._base_payload(server_id="local", domain="VID",
                               lease_id="l-1", loaded_models=["h3v"],
                               gpu_usage={"1": 2048})
        r = self._node_post(p, token="tok-a")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json(), {"ok": True})
        self.assertIn(("srv-a", "VID"), imagehub._cluster_status)
        self.assertNotIn(("local", "VID"), imagehub._cluster_status)
        st = imagehub._cluster_status[("srv-a", "VID")]
        self.assertEqual(st["server_id"], "srv-a")
        self.assertEqual(st["lease_id"], "l-1")
        rows = self._db_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], "srv-a")
        self.assertEqual(rows[0][1], "VID")
        self.assertNotIn("local", json.dumps(rows))

    def test_node_local_token_binds_local_sid(self):
        """local token 映射 local；body 伪造已注册 sid 无效。"""
        p = self._base_payload(server_id="srv-b", domain="TTS")
        r = self._node_post(p, token="tok-local")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn(("local", "TTS"), imagehub._cluster_status)
        self.assertNotIn(("srv-b", "TTS"), imagehub._cluster_status)
        rows = self._db_rows()
        self.assertEqual([(x[0], x[1]) for x in rows], [("local", "TTS")])

    def test_node_heartbeat_401_missing_wrong_disabled_token(self):
        """错误/缺失/禁用 token 一律 401，且不写内存/DB、不泄漏 token。"""
        cases = [
            ("missing", {}),
            ("wrong", {"X-Agent-Token": "definitely-wrong"}),
            ("disabled", {"X-Agent-Token": "tok-disabled"}),
            ("empty", {"X-Agent-Token": ""}),
        ]
        for name, headers in cases:
            with self.subTest(case=name):
                r = self._node_post(self._base_payload(), headers=headers)
                self.assertEqual(r.status_code, 401, r.text)
                for secret in ("tok-a", "tok-disabled", "definitely-wrong",
                               imagehub._agent_hash("tok-a")):
                    self.assertNotIn(secret, r.text)
        # 伪造 body sid 不能绕过鉴权
        r = self._node_post(
            self._base_payload(server_id="srv-a"),
            headers={"X-Agent-Token": "definitely-wrong"})
        self.assertEqual(r.status_code, 401, r.text)
        self.assertEqual(imagehub._cluster_status, {})
        self.assertEqual(self._db_rows(), [])

    def test_node_heartbeat_accepts_bearer_token_compat(self):
        """复用 _node_lease_auth：Authorization Bearer 同样映射 sid。"""
        r = self._node_post(self._base_payload(server_id="local"),
                            headers={"Authorization": "Bearer tok-b"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn(("srv-b", "IMG"), imagehub._cluster_status)
        self.assertNotIn(("local", "IMG"), imagehub._cluster_status)

    def test_auth_precedes_payload_validation(self):
        """鉴权失败先返回 401，不因坏 domain/坏 body 泄漏字段校验信息。"""
        r = self._node_post(self._base_payload(domain="BAD"),
                            headers={"X-Agent-Token": "nope"})
        self.assertEqual(r.status_code, 401, r.text)
        r = self._node_raw(b'["BAD-TOKEN-BODY"]',
                           headers={"X-Agent-Token": "nope",
                                    "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 401, r.text)
        self.assertNotIn("BAD-TOKEN-BODY", r.text)

    def test_bad_token_401_for_all_body_shapes_before_parse(self):
        """缺失/错误/禁用 token × 非对象/坏 JSON/无 body/标量均 401。

        节点端点必须先鉴权再解析 JSON，避免 FastAPI 预解析返回 422；错误响应
        不回显请求体内容，不写内存/DB。
        """
        auth_cases = [
            ("missing", {}),
            ("wrong", {"X-Agent-Token": "wrong-SECRET-TOKEN"}),
            ("disabled", {"X-Agent-Token": "tok-disabled"}),
        ]
        body_cases = [
            ("non_object", b'["BODY-ECHO-NONOBJECT"]'),
            ("invalid_json", b'{"bad": "BODY-ECHO-BADJSON"'),
            ("no_body", None),
            ("scalar", b'"BODY-ECHO-SCALAR"'),
        ]
        for auth_name, auth_headers in auth_cases:
            for body_name, content in body_cases:
                with self.subTest(auth=auth_name, body=body_name):
                    headers = dict(auth_headers)
                    if content is not None:
                        headers["Content-Type"] = "application/json"
                    r = self._node_raw(content=content, headers=headers)
                    self.assertEqual(r.status_code, 401, r.text)
                    for marker in ("BODY-ECHO", "wrong-SECRET-TOKEN",
                                   "tok-disabled", "tok-a",
                                   imagehub._agent_hash("tok-a")):
                        self.assertNotIn(marker, r.text)
        self.assertEqual(imagehub._cluster_status, {})
        self.assertEqual(self._db_rows(), [])

    def test_valid_token_bad_body_400_no_echo_no_write(self):
        """合法 token 下坏 JSON/非对象/标量/无 body 为明确 400，且不写状态。"""
        body_cases = [
            ("invalid_json", b'{bad "BODY-ECHO-VALID-INVALID"'),
            ("non_object_list", b'["BODY-ECHO-VALID-LIST"]'),
            ("non_object_null", b'null'),
            ("scalar_string", b'"BODY-ECHO-VALID-SCALAR"'),
            ("scalar_number", b'123'),
            ("no_body", None),
        ]
        for body_name, content in body_cases:
            with self.subTest(body=body_name):
                headers = {"X-Agent-Token": "tok-a"}
                if content is not None:
                    headers["Content-Type"] = "application/json"
                r = self._node_raw(content=content, headers=headers)
                self.assertEqual(r.status_code, 400, r.text)
                self.assertNotIn("BODY-ECHO", r.text)
                self.assertNotIn("tok-a", r.text)
                self.assertEqual(imagehub._cluster_status, {})
                self.assertEqual(self._db_rows(), [])


class ClusterHeartbeatValidationTests(_TempDBTestCase):
    def test_invalid_domain_400_both_endpoints(self):
        for dom in ("BAD", "", None, "IMGX", 123):
            with self.subTest(domain=dom):
                p = self._base_payload(domain=dom)
                r = self._node_post(p)
                self.assertEqual(r.status_code, 400, r.text)
                r = self._admin_post(dict(p, server_id="local"))
                self.assertEqual(r.status_code, 400, r.text)
        # 缺省 domain 同样拒绝
        r = self._node_post({})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(imagehub._cluster_status, {})
        self.assertEqual(self._db_rows(), [])

    def test_invalid_domain_message_lists_all_cluster_domains(self):
        """domain 错误文案须包含实际 _CLUSTER_DOMAINS 全部域（动态生成）。"""
        r = self._node_post(self._base_payload(domain="BAD"))
        self.assertEqual(r.status_code, 400, r.text)
        detail = str(r.json().get("detail") or "")
        for dom in imagehub._CLUSTER_DOMAINS:
            self.assertIn(dom, detail)
        self.assertNotIn("BAD", detail.replace("domain", ""))

    def test_gpu_usage_non_finite_400(self):
        """gpu_usage 的 NaN/Inf/-Inf 必须 400，且不写内存/DB。"""
        for literal in (b"NaN", b"Infinity", b"-Infinity"):
            with self.subTest(literal=literal):
                body = (b'{"domain":"IMG","gpu_usage":{"0":'
                        + literal + b"}}")
                r = self._node_raw(
                    content=body,
                    headers={"X-Agent-Token": "tok-a",
                             "Content-Type": "application/json"})
                self.assertEqual(r.status_code, 400, r.text)
                self.assertNotIn(literal.decode(), r.text)
                self.assertEqual(imagehub._cluster_status, {})
                self.assertEqual(self._db_rows(), [])
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(HTTPException) as cm:
                    imagehub._cluster_heartbeat_put(
                        "local", self._base_payload(gpu_usage={"0": value}))
                self.assertEqual(cm.exception.status_code, 400)
        self.assertEqual(imagehub._cluster_status, {})
        self.assertEqual(self._db_rows(), [])

    def test_negative_and_bool_counts_400(self):
        bad_values = {
            "epoch": [-1, True, False],
            "active_jobs": [-1, True, False],
            "queue_depth": [-5, True, False],
        }
        for field, values in bad_values.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    p = self._base_payload(**{field: value})
                    r = self._node_post(p)
                    self.assertEqual(r.status_code, 400, r.text)
                    r = self._admin_post(dict(p, server_id="local"))
                    self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(imagehub._cluster_status, {})
        self.assertEqual(self._db_rows(), [])

    def test_wrong_payload_types_400(self):
        bad_payloads = [
            {"lease_id": 123},
            {"lease_id": True},
            {"lease_id": {"id": "x"}},
            {"epoch": "2"},
            {"epoch": 1.5},
            {"active_jobs": [1]},
            {"queue_depth": "3"},
            {"loaded_models": "qwen"},
            {"loaded_models": {"qwen": True}},
            {"loaded_models": [1]},
            {"loaded_models": [None]},
            {"gpu_usage": []},
            {"gpu_usage": "bad"},
            {"gpu_usage": {"0": -1}},
            {"gpu_usage": {"0": True}},
            {"gpu_usage": {"0": "1024"}},
            {"gpu_usage": {"0": [1]}},
        ]
        for extra in bad_payloads:
            with self.subTest(extra=extra):
                p = self._base_payload(**extra)
                r = self._node_post(p)
                self.assertEqual(r.status_code, 400, r.text)
                r = self._admin_post(dict(p, server_id="local"))
                self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(imagehub._cluster_status, {})
        self.assertEqual(self._db_rows(), [])

    def test_non_object_body_is_4xx(self):
        r = self.client.post(
            "/api/cluster/lease/heartbeat", json=[1, 2],
            headers={"X-Agent-Token": "tok-a"})
        self.assertGreaterEqual(r.status_code, 400)
        self.assertLess(r.status_code, 500)
        with self.assertRaises(HTTPException) as cm:
            imagehub._cluster_heartbeat_put("local", ["bad"])
        self.assertEqual(cm.exception.status_code, 400)
        self.assertEqual(imagehub._cluster_status, {})
        self.assertEqual(self._db_rows(), [])

    def test_invalid_payload_does_not_overwrite_existing(self):
        p = self._base_payload()
        self.assertEqual(self._node_post(p).status_code, 200)
        before = copy.deepcopy(imagehub._cluster_status[("srv-a", "IMG")])
        before_rows = self._db_rows()
        r = self._node_post(dict(p, active_jobs=-1, queue_depth=True))
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(imagehub._cluster_status[("srv-a", "IMG")], before)
        self.assertEqual(self._db_rows(), before_rows)

    def test_unregistered_admin_server_400(self):
        r = self._admin_post(dict(self._base_payload(),
                                  server_id="srv-missing"))
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(imagehub._cluster_status, {})
        self.assertEqual(self._db_rows(), [])


class ClusterHeartbeatPersistenceTests(_TempDBTestCase):
    def test_heartbeat_updates_existing_row(self):
        """重复心跳走 UPDATE 分支，保持 (server_id, domain) 单行。"""
        r = self._node_post(self._base_payload(active_jobs=1, queue_depth=3))
        self.assertEqual(r.status_code, 200, r.text)
        r = self._node_post(self._base_payload(
            active_jobs=0, queue_depth=0, lease_id="lease-2", epoch=5,
            loaded_models=[], gpu_usage={}))
        self.assertEqual(r.status_code, 200, r.text)
        rows = self._db_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], "srv-a")
        self.assertEqual(rows[0][1], "IMG")
        self.assertEqual(rows[0][2], "lease-2")
        self.assertEqual(rows[0][3], 5)
        self.assertEqual(rows[0][4], 0)
        self.assertEqual(rows[0][5], 0)
        self.assertEqual(json.loads(rows[0][6]), [])
        self.assertEqual(json.loads(rows[0][7]), {})

    def test_db_failure_semantics_same_for_both_endpoints(self):
        """DB 失败时两端点均保持旧语义：更新内存、返回 ok、不抛 500。"""
        for name, call, sid in (
            ("admin", lambda p: self._admin_post(p), "local"),
            ("node", lambda p: self._node_post(p), "srv-a"),
        ):
            with self.subTest(endpoint=name):
                imagehub._cluster_status.clear()
                p = self._base_payload(domain="IMG")
                if name == "admin":
                    p["server_id"] = "local"
                with mock.patch.object(
                        imagehub, "db", side_effect=RuntimeError("db down")):
                    r = call(p)
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json(), {"ok": True})
                st = imagehub._cluster_status[(sid, "IMG")]
                self.assertEqual(st["lease_id"], "lease-1")
                self.assertEqual(st["active_jobs"], 1)

    def test_restart_db_old_heartbeat_not_live_memory(self):
        """中心重启（清空内存并重新 _cluster_ensure）不回填 DB 旧心跳。"""
        r = self._node_post(self._base_payload(active_jobs=4, queue_depth=7))
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn(("srv-a", "IMG"), imagehub._cluster_status)
        self.assertEqual(len(self._db_rows()), 1)

        # 模拟重启：仅清内存，不清 DB；重新初始化集群账本。
        imagehub._cluster_status.clear()
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_ready = False
        imagehub._cluster_sweeper = None
        imagehub._cluster_ensure()
        imagehub._cluster_sweeper = None

        self.assertEqual(imagehub._cluster_status, {})
        snap = imagehub._cluster_observation_snapshot()
        self.assertEqual(snap["domains"], [])
        # 历史 DB 行仍在，但不冒充实时内存状态
        self.assertEqual(len(self._db_rows()), 1)

        with mock.patch.object(imagehub, "_cluster_managed",
                               return_value=[]):
            r = self.client.get("/api/cluster/status",
                                headers=self.admin_headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["domains"], [])

    def test_heartbeat_does_not_touch_control_state(self):
        """心跳不调用租约/配置控制函数，也不改变租约与 waiter。"""
        imagehub._cluster_leases["lease-x"] = {
            "lease_id": "lease-x", "server_id": "srv-a", "domain": "VID",
            "gpus": {0}, "workers": 1, "mem_budget_mb": 0, "epoch": 1,
            "state": "active", "expires_at": 0.0, "created": time.time()}
        imagehub._cluster_waiters.append({
            "id": "req-x", "server_id": "srv-b", "domain": "IMG",
            "gpus": {0}, "workers": 1, "mem": 0, "enqueued_at": time.time(),
            "lease": None, "ttl_s": 60})
        leases_before = copy.deepcopy(imagehub._cluster_leases)
        waiters_before = copy.deepcopy(imagehub._cluster_waiters)
        servers_before = copy.deepcopy(imagehub._settings["servers"])
        forbidden = [
            "_cluster_acquire", "_cluster_release_locked", "_cluster_grant",
            "_cluster_write_lease", "_cluster_dispatch_waiters_locked",
            "_save_settings", "_save_servers", "_cluster_sweep_loop",
        ]
        patches = [
            mock.patch.object(imagehub, name,
                              side_effect=AssertionError(name + " called"))
            for name in forbidden
        ]
        for patch in patches:
            patch.start()
        try:
            r = self._node_post(self._base_payload(
                lease_id="lease-x", domain="IMG"))
            self.assertEqual(r.status_code, 200, r.text)
        finally:
            for patch in reversed(patches):
                patch.stop()
        self.assertEqual(imagehub._cluster_leases, leases_before)
        self.assertEqual(imagehub._cluster_waiters, waiters_before)
        self.assertEqual(imagehub._settings["servers"], servers_before)
        self.assertEqual(imagehub._cluster_leases["lease-x"]["domain"], "VID")


if __name__ == "__main__":
    unittest.main()
