"""GPU 卡池 P0a Task 2/3 与 P0b Task 2：节点心跳鉴权/流式大小上限与被动生产者测试（0.39.61/0.39.62/0.39.65）。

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
import asyncio
import copy
import json
import math
import os
import tempfile
import time
import types
import unittest
import urllib.error
import urllib.request
from unittest import mock

from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

import app as imagehub  # noqa: E402
import placement  # noqa: E402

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
                "queue_depth,loaded,gpu_usage,updated,oldest_wait_s "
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


class _PGMigrationRecorder:
    def __init__(self):
        self.statements = []
        self.rowcount = 1

    def execute(self, sql, *args):
        self.statements.append(sql)
        return self

    def fetchall(self):
        return []

    def commit(self):
        pass

    def close(self):
        pass


class ClusterHeartbeatAuthTests(_TempDBTestCase):
    def test_admin_heartbeat_valid_request_compatible(self):
        """旧管理员端点有效请求保持原有语义与落库行为。"""
        p = self._base_payload(server_id="srv-a", domain="img")
        r = self._admin_post(p)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json(), {"ok": True, "yield_leases": []})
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

    def test_oldest_wait_nullable_and_strictly_validated(self):
        # 旧来源缺字段：保留 unknown，不伪造 0。
        r = self._admin_post(self._base_payload(server_id="srv-a"))
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIsNone(imagehub._cluster_status[("srv-a", "IMG")]["oldest_wait_s"])

        imagehub._cluster_status.clear()
        r = self._admin_post(self._base_payload(server_id="srv-a",
                                                oldest_wait_s=1.25))
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(imagehub._cluster_status[("srv-a", "IMG")]["oldest_wait_s"],
                         1.25)
        row = self._db_rows()[0]
        self.assertEqual(row[9], 1.25)

        for bad in (True, -0.1, "1.0", float("nan"), float("inf"), 10**400):
            with self.subTest(bad=bad):
                imagehub._cluster_status.clear()
                if isinstance(bad, float) and not math.isfinite(bad):
                    literal = "NaN" if math.isnan(bad) else "Infinity"
                    r = self._node_raw(
                        content='{"domain":"IMG","oldest_wait_s":' + literal + '}',
                        headers={"X-Agent-Token": "tok-a"})
                else:
                    r = self._admin_post(self._base_payload(server_id="srv-a",
                                                            oldest_wait_s=bad))
                self.assertEqual(r.status_code, 400, r.text)
                self.assertEqual(imagehub._cluster_status, {})

    def test_opengauss_oldest_wait_migration_is_idempotent(self):
        recorder = _PGMigrationRecorder()
        with mock.patch.object(imagehub, "_pg_enabled", return_value=True), \
                mock.patch.object(imagehub, "db", return_value=recorder), \
                mock.patch.object(imagehub, "_cluster_sweep_loop", return_value=None):
            imagehub._cluster_ready = False
            imagehub._cluster_ensure()
            imagehub._cluster_ready = False
            imagehub._cluster_ensure()
        migrations = [s for s in recorder.statements
                      if "ADD COLUMN" in s and "oldest_wait_s" in s]
        self.assertEqual(len(migrations), 2)
        self.assertTrue(all("ADD COLUMN IF NOT EXISTS" in s for s in migrations))
        updates = [s for s in recorder.statements
                   if "UPDATE cluster_leases" in s]
        self.assertEqual(len(updates), 2)

    def test_sqlite_existing_cluster_status_migrates_and_preserves_row(self):
        conn = imagehub.db()
        try:
            conn.execute("DROP TABLE IF EXISTS cluster_status")
            conn.execute("""CREATE TABLE cluster_status(
                server_id TEXT, domain TEXT, lease_id TEXT, epoch BIGINT,
                active_jobs INTEGER, queue_depth INTEGER,
                loaded TEXT, gpu_usage TEXT, updated DOUBLE PRECISION,
                PRIMARY KEY(server_id, domain))""")
            conn.execute(
                "INSERT INTO cluster_status VALUES(?,?,?,?,?,?,?,?,?)",
                ("srv-old", "IMG", "lease-old", 1, 0, 0, "[]", "{}", 1.0))
            conn.commit()
        finally:
            conn.close()
        imagehub._cluster_ready = False
        with mock.patch.object(imagehub, "_cluster_sweep_loop", return_value=None):
            imagehub._cluster_ensure()
        conn = imagehub.db()
        try:
            columns = [r[1] for r in conn.execute(
                "PRAGMA table_info(cluster_status)").fetchall()]
            row = conn.execute(
                "SELECT lease_id,oldest_wait_s FROM cluster_status "
                "WHERE server_id='srv-old'").fetchone()
        finally:
            conn.close()
        self.assertIn("oldest_wait_s", columns)
        self.assertEqual(row, ("lease-old", None))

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
        self.assertEqual(r.json(), {"ok": True, "yield_leases": []})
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

    def test_node_heartbeat_body_limit_413_and_65536_boundary(self):
        """节点心跳按实际流式字节限制 64 KiB：超限 413，边界 65536 可接受。"""
        headers = {"X-Agent-Token": "tok-a",
                   "Content-Type": "application/json"}
        head = b'{"domain":"IMG","pad":"'
        tail = b'"}'
        overhead = len(head) + len(tail)
        exact = head + b"a" * (65536 - overhead) + tail
        self.assertEqual(len(exact), 65536)
        over = head + b"a" * (65537 - overhead) + tail
        self.assertEqual(len(over), 65537)

        # 超限普通请求：413，不解析、不回显 body、不写状态
        for content in (over, b"x" * 70000):
            with self.subTest(size=len(content)):
                r = self._node_raw(content=content, headers=headers)
                self.assertEqual(r.status_code, 413, r.text)
                self.assertNotIn("aaaa", r.text)
                self.assertNotIn("tok-a", r.text)
                self.assertEqual(imagehub._cluster_status, {})
                self.assertEqual(self._db_rows(), [])

        # 恰好 65536 字节合法 JSON 可接受
        r = self._node_raw(content=exact, headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json(), {"ok": True, "yield_leases": []})
        self.assertIn(("srv-a", "IMG"), imagehub._cluster_status)

        # 65537 字节：413
        r = self._node_raw(content=over, headers=headers)
        self.assertEqual(r.status_code, 413, r.text)

    def test_node_heartbeat_chunked_no_length_large_body_413(self):
        """不依赖 Content-Length：chunked/无长度实际累计超 64 KiB 返回 413。"""
        async def recv_from(chunks):
            idx = [0]

            async def receive():
                if idx[0] >= len(chunks):
                    return {"type": "http.disconnect"}
                chunk = chunks[idx[0]]
                idx[0] += 1
                return {"type": "http.request", "body": chunk,
                        "more_body": idx[0] < len(chunks)}
            return receive

        def direct_call(chunks, extra_headers=None):
            headers = {"X-Agent-Token": "tok-a"}
            headers.update(extra_headers or {})
            hdrs = [(k.lower().encode(), str(v).encode())
                    for k, v in headers.items()]
            scope = {
                "type": "http", "method": "POST",
                "path": "/api/cluster/lease/heartbeat",
                "headers": hdrs, "query_string": b"",
                "http_version": "1.1", "scheme": "http",
                "server": ("test", 80), "client": ("test", 123),
                "root_path": "",
            }

            async def run():
                req = Request(scope, receive=await recv_from(chunks))

                async def fake_pool(fn, *args, **kwargs):
                    return fn(*args, **kwargs)

                with mock.patch.object(
                        imagehub, "run_in_threadpool", new=fake_pool):
                    return await imagehub.api_cluster_lease_heartbeat(req)
            return asyncio.run(run())

        chunks = [b'{"domain":"IMG","pad":"'] + [b"a" * 10000] * 7 + [b'"}']
        self.assertGreater(sum(len(c) for c in chunks), 65536)
        # 无 Content-Length（分块）与伪造小 Content-Length 都按实际字节 413
        for extra in ({}, {"Content-Length": "10"}):
            with self.subTest(headers=extra):
                with self.assertRaises(HTTPException) as cm:
                    direct_call(chunks, extra_headers=extra)
                self.assertEqual(cm.exception.status_code, 413)
                self.assertNotIn("aaaa", str(cm.exception.detail))
                self.assertEqual(imagehub._cluster_status, {})
                self.assertEqual(self._db_rows(), [])

        # 分块恰好 65536 字节合法 JSON：接受并写入
        head = b'{"domain":"IMG","pad":"'
        tail = b'"}'
        n = 65536 - len(head) - len(tail)
        exact_chunks = [head, b"a" * (n // 2),
                        b"a" * (n - n // 2), tail]
        self.assertEqual(sum(len(c) for c in exact_chunks), 65536)
        out = direct_call(exact_chunks)
        self.assertEqual(out, {"ok": True, "yield_leases": []})
        self.assertIn(("srv-a", "IMG"), imagehub._cluster_status)
        self.assertEqual(len(self._db_rows()), 1)

    def test_bad_token_large_body_401_no_echo(self):
        """坏/缺失/禁用 token 携带超 64 KiB body 仍先 401，不 413、不回显。"""
        marker = b"BIG-BODY-SECRET"
        body = b'{"domain":"IMG","pad":"' + marker * 6000 + b'"}'
        self.assertGreater(len(body), 65536)
        cases = [
            ("missing", {}),
            ("wrong", {"X-Agent-Token": "wrong-SECRET-TOKEN"}),
            ("disabled", {"X-Agent-Token": "tok-disabled"}),
        ]
        for name, headers in cases:
            with self.subTest(case=name):
                h = dict(headers)
                h["Content-Type"] = "application/json"
                r = self._node_raw(content=body, headers=h)
                self.assertEqual(r.status_code, 401, r.text)
                for m in ("BIG-BODY-SECRET", "wrong-SECRET-TOKEN",
                          "tok-disabled", "tok-a"):
                    self.assertNotIn(m, r.text)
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
                self.assertEqual(r.json(), {"ok": True, "yield_leases": []})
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



class _FakeSched:
    """只读调度器快照替身；任何控制方法调用都直接失败。"""

    def __init__(self, snapshot=None, exc=None):
        self._snapshot = snapshot
        self._exc = exc
        self.snapshot_calls = 0

    def snapshot(self):
        self.snapshot_calls += 1
        if self._exc is not None:
            raise self._exc
        return copy.deepcopy(self._snapshot)

    def submit(self, *args, **kwargs):
        raise AssertionError("queue_sched.submit called")

    def block(self, *args, **kwargs):
        raise AssertionError("queue_sched.block called")

    def unblock(self, *args, **kwargs):
        raise AssertionError("queue_sched.unblock called")


class _FakeThread:
    def __init__(self, target=None, daemon=None, name=None):
        self.target = target
        self.daemon = daemon
        self.name = name
        self.started = False
        self._alive = False

    def start(self):
        self.started = True
        self._alive = True

    def is_alive(self):
        return self._alive


class _FakeResponse:
    def __init__(self, body=b'{"ok": true}'):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, n=-1):
        return self._body


class _FakeOpener:
    def __init__(self, response=None, exc=None):
        self.response = response
        self.exc = exc
        self.requests = []
        self.timeouts = []

    def open(self, req, timeout=None):
        self.requests.append(req)
        self.timeouts.append(timeout)
        if self.exc is not None:
            raise self.exc
        return self.response


class _ProducerTestBase(unittest.TestCase):
    """节点心跳生产者测试隔离：仅 fake 网络/快照，不启动真实线程/生产网络。"""

    def setUp(self):
        self._old_role = imagehub.APP_ROLE
        self._old_sched = imagehub._sched
        self._old_state = copy.deepcopy(imagehub._state)
        self._old_comfy = copy.deepcopy(imagehub._comfy_state)
        self._old_tts = copy.deepcopy(imagehub._tts)
        self._old_tts_lease = copy.deepcopy(imagehub._TTS_LEASE)
        self._old_hb_log = copy.deepcopy(
            getattr(imagehub, "_CLUSTER_HB_LOG", None))
        self._old_hb_thread = copy.deepcopy(
            getattr(imagehub, "_CLUSTER_HB_THREAD", None))
        self._old_ca = os.environ.get("IMAGEHUB_AGENT_CA")
        imagehub._sched = None
        with imagehub._cond:
            imagehub._state["loaded"] = None
            imagehub._state["comfy_loaded"] = None
            imagehub._state["active"] = 0
        imagehub._comfy_state.clear()
        imagehub._comfy_state.update({"model": None, "confirmed_model": None})
        imagehub._tts["state"] = "stopped"
        imagehub._tts["active"] = 0
        imagehub._tts["pending"] = 0
        with imagehub._TTS_LEASE_CV:
            imagehub._TTS_LEASE.update({
                "id": "", "epoch": 0, "expires": 0.0, "users": 0,
                "acquiring": False, "releasing": False, "release_token": ""})
        if hasattr(imagehub, "_CLUSTER_HB_LOG"):
            imagehub._CLUSTER_HB_LOG["ts"] = 0.0
        if hasattr(imagehub, "_CLUSTER_HB_THREAD"):
            imagehub._CLUSTER_HB_THREAD["t"] = None
        self._p_alive = mock.patch.object(
            imagehub, "_svc_alive_cached", return_value=False)
        self._mock_alive = self._p_alive.start()
        self._p_gw = mock.patch.object(
            imagehub, "_gateway_queue_snapshot",
            side_effect=AssertionError("gateway snapshot must not be called"))
        self._mock_gw = self._p_gw.start()
        self._p_asr = mock.patch.object(
            imagehub, "_asr_queue_snapshot", return_value=None)
        self._mock_asr = self._p_asr.start()
        # 本文件聚焦 IMG/VID/ASR 与被动性；OCR/PADDLEOCR 由
        # tests/test_ocr_paddle_observation.py 覆盖，此处用固定合法
        # health 避免额外域名/告警串扰（不降低各域断言强度）
        self._p_ocr_h = mock.patch.object(
            imagehub, "_gateway_health_snapshot", side_effect=self._fake_health)
        self._mock_ocr_h = self._p_ocr_h.start()
        # 本文件聚焦 IMG/VID/ASR 与被动性；TTS 统一适配器由
        # tests/test_tts_observation.py 覆盖，此处隔离以免域名/告警串扰
        self._p_tts_obs = mock.patch.object(
            imagehub, "_node_obs_tts_payload", return_value=None)
        self._mock_tts_obs = self._p_tts_obs.start()
        self._p_comfy = mock.patch.object(
            imagehub, "_comfy_running", return_value=False)
        self._mock_comfy = self._p_comfy.start()

    @staticmethod
    def _fake_health(base_url, timeout):
        if base_url == imagehub.OCR_GATEWAY_URL:
            return {"ok": True, "domain": "OCR", "serving": 0, "waiting": 0}
        if base_url == imagehub.PADDLEOCR_GATEWAY_URL:
            return {"ok": True, "domain": "PADDLEOCR", "serving": 0,
                    "waiting": 0, "controller": {"ok": True},
                    "engines_state": "known", "engines": {}}
        return None

    def tearDown(self):
        self._p_ocr_h.stop()
        self._p_comfy.stop()
        self._p_tts_obs.stop()
        self._p_asr.stop()
        self._p_gw.stop()
        self._p_alive.stop()
        imagehub.APP_ROLE = self._old_role
        imagehub._sched = self._old_sched
        imagehub._state.clear()
        imagehub._state.update(self._old_state)
        imagehub._comfy_state.clear()
        imagehub._comfy_state.update(self._old_comfy)
        imagehub._tts.clear()
        imagehub._tts.update(self._old_tts)
        with imagehub._TTS_LEASE_CV:
            imagehub._TTS_LEASE.clear()
            imagehub._TTS_LEASE.update(self._old_tts_lease)
        if self._old_hb_log is not None and hasattr(imagehub, "_CLUSTER_HB_LOG"):
            imagehub._CLUSTER_HB_LOG.clear()
            imagehub._CLUSTER_HB_LOG.update(self._old_hb_log)
        if (self._old_hb_thread is not None
                and hasattr(imagehub, "_CLUSTER_HB_THREAD")):
            imagehub._CLUSTER_HB_THREAD.clear()
            imagehub._CLUSTER_HB_THREAD.update(self._old_hb_thread)
        if self._old_ca is None:
            os.environ.pop("IMAGEHUB_AGENT_CA", None)
        else:
            os.environ["IMAGEHUB_AGENT_CA"] = self._old_ca

    def _use_sched(self, snapshot=None, exc=None):
        sched = _FakeSched(snapshot=snapshot, exc=exc)
        imagehub._sched = sched
        return sched

    def _set_loaded(self, svc=None, comfy=None, alive=False,
                    comfy_confirmed=None, comfy_alive=False):
        with imagehub._cond:
            imagehub._state["loaded"] = svc
        imagehub._comfy_state["model"] = comfy
        imagehub._comfy_state["confirmed_model"] = comfy_confirmed
        self._mock_alive.return_value = alive
        self._mock_comfy.return_value = comfy_alive


class ClusterDomainObservationTests(_ProducerTestBase):
    def test_oldest_wait_is_max_of_matching_targets_only(self):
        targets = {
            "direct:qwen": {"active": 1, "waiting": 1,
                            "oldest_wait_s": 1.2},
            "direct:edit": {"active": 0, "waiting": 2,
                            "oldest_wait_s": 4.5},
            "direct:h3v": {"active": 0, "waiting": 1,
                           "oldest_wait_s": 3.25},
            "comfy:flux2klein": {"active": 0, "waiting": 0,
                                 "oldest_wait_s": 99.0},
            "tts": {"active": 0, "waiting": 5,
                    "oldest_wait_s": 99.0},
        }
        with mock.patch.object(imagehub, "_node_obs_loaded_models",
                               return_value=[]):
            img = imagehub._node_obs_from_targets("IMG", targets)
            vid = imagehub._node_obs_from_targets("VID", targets)
        self.assertEqual(img["oldest_wait_s"], 4.5)
        self.assertEqual(vid["oldest_wait_s"], 3.25)

    def test_observation_maps_img_vid_without_tts(self):
        """IMG/VID 取调度快照；TTS/ASR 被隔离；OCR/PADDLEOCR 来自 fake health。"""
        self._use_sched({"targets": {
            "direct:qwen": {"active": 2, "waiting": 3},
            "comfy:flux2klein": {"active": 1, "waiting": 2},
            "direct:edit": {"active": 0, "waiting": 4},
            "direct:h3v": {"active": 1, "waiting": 1},
            "direct:h3v2": {"active": 0, "waiting": 2},
            "direct:h3ray": {"active": 2, "waiting": 0},
            "direct:k6": {"active": 0, "waiting": 3},
            "direct:k6b": {"active": 1, "waiting": 1},
            "direct:k6c": {"active": 0, "waiting": 0},
            "direct:k6d": {"active": 0, "waiting": 0},
            "tts": {"active": 9, "waiting": 9},
            "asr": {"active": 5, "waiting": 5},
            "ocr": {"active": 5, "waiting": 5},
        }})
        imagehub._tts["state"] = "ready"
        imagehub._tts["active"] = 9
        imagehub._tts["pending"] = 8
        self._set_loaded("qwen", alive=True)

        obs = imagehub._node_domain_observation()
        self.assertEqual([x["domain"] for x in obs],
                         ["IMG", "VID", "OCR", "PADDLEOCR"])
        by = {x["domain"]: x for x in obs}
        self.assertEqual(by["IMG"]["active_jobs"], 3)
        self.assertEqual(by["IMG"]["queue_depth"], 9)
        self.assertEqual(by["IMG"]["loaded_models"], ["qwen"])
        self.assertEqual(by["IMG"]["lease_id"], "")
        self.assertEqual(by["IMG"]["epoch"], 0)
        self.assertEqual(by["IMG"]["gpu_usage"], {})
        self.assertEqual(by["VID"]["active_jobs"], 4)
        self.assertEqual(by["VID"]["queue_depth"], 7)
        self.assertEqual(by["VID"]["loaded_models"], [])
        self.assertEqual(by["OCR"]["active_jobs"], 0)
        self.assertEqual(by["OCR"]["queue_depth"], 0)
        self.assertEqual(by["OCR"]["loaded_models"], [])
        self.assertEqual(by["PADDLEOCR"]["active_jobs"], 0)
        self.assertEqual(by["PADDLEOCR"]["queue_depth"], 0)
        self.assertEqual(by["PADDLEOCR"]["loaded_models"], [])
        self.assertNotIn("TTS", by)
        self.assertNotIn("ASR", by)
        self._mock_gw.assert_not_called()
        self.assertEqual(imagehub._tts["state"], "ready")
        self.assertEqual(imagehub._tts["active"], 9)
        self.assertEqual(imagehub._tts["pending"], 8)

    def test_observation_loaded_model_mapping_direct_comfy_video(self):
        self._use_sched({"targets": {}})
        cases = [
            (("qwen", None, True, None, False), ["qwen"], []),
            (("h3v", None, True, None, False), [], ["h3v"]),
            (("h3v2", None, True, None, False), [], ["h3v"]),
            (("k6", None, True, None, False), [], ["k6"]),
            (("k6b", None, True, None, False), [], ["k6"]),
            (("k6c", None, True, None, False), [], ["k6"]),
            (("k6d", None, True, None, False), [], ["k6"]),
            (("qwen", None, False, None, False), [], []),
            ((None, "flux2klein", False, "flux2klein", True),
             ["flux2klein"], []),
        ]
        for (svc, comfy, alive, confirmed, comfy_alive), want_img, want_vid in cases:
            with self.subTest(svc=svc, comfy=comfy, alive=alive,
                              confirmed=confirmed, comfy_alive=comfy_alive):
                self._set_loaded(svc, comfy=comfy, alive=alive,
                                 comfy_confirmed=confirmed,
                                 comfy_alive=comfy_alive)
                obs = {x["domain"]: x
                       for x in imagehub._node_domain_observation()}
                self.assertEqual(obs["IMG"]["loaded_models"], want_img)
                self.assertEqual(obs["VID"]["loaded_models"], want_vid)
                self.assertNotIn("TTS", obs)
        self._mock_gw.assert_not_called()

    def test_observation_comfy_loaded_requires_liveness_and_confirmation(self):
        """ComfyUI 已加载模型需存活+加载确认；崩溃/未完成/free残留不报旧模型。"""
        self._use_sched({"targets": {}})

        # 崩溃：进程不可达，即使内存曾确认过也不上报
        self._set_loaded(None, comfy="flux2klein",
                         comfy_confirmed="flux2klein", comfy_alive=False)
        obs = {x["domain"]: x for x in imagehub._node_domain_observation()}
        self.assertEqual(obs["IMG"]["loaded_models"], [])
        self.assertTrue(self._mock_comfy.called)

        # 加载未完成：只有 model/早期 comfy_loaded 标记，未确认加载完成
        self._mock_comfy.reset_mock()
        self._set_loaded(None, comfy="flux2klein", comfy_alive=True)
        with imagehub._cond:
            imagehub._state["comfy_loaded"] = "flux2klein"
        obs = {x["domain"]: x for x in imagehub._node_domain_observation()}
        self.assertEqual(obs["IMG"]["loaded_models"], [])
        self.assertFalse(self._mock_comfy.called)

        # free 后残留：老 model/comfy_loaded 仍在但 confirm 已清
        self._set_loaded(None, comfy="flux2klein", comfy_alive=True)
        with imagehub._cond:
            imagehub._state["comfy_loaded"] = "flux2klein"
        obs = {x["domain"]: x for x in imagehub._node_domain_observation()}
        self.assertEqual(obs["IMG"]["loaded_models"], [])

        # 真实 comfy_free 必须清掉确认标记（不联网、不真实 sleep）
        self._set_loaded(None, comfy="flux2klein",
                         comfy_confirmed="flux2klein", comfy_alive=True)
        with mock.patch.object(imagehub, "comfy_post", return_value={}):
            with mock.patch.object(imagehub, "time") as _fake_time:
                imagehub.comfy_free()
        self.assertIsNone(imagehub._comfy_state.get("confirmed_model"))
        with imagehub._cond:
            imagehub._state["comfy_loaded"] = "flux2klein"
        obs = {x["domain"]: x for x in imagehub._node_domain_observation()}
        self.assertEqual(obs["IMG"]["loaded_models"], [])

        # 与直连同时残留时不重复/不报旧模型：直连存活优先
        self._set_loaded("qwen", comfy="flux2klein", alive=True,
                         comfy_confirmed="flux2klein", comfy_alive=True)
        obs = {x["domain"]: x for x in imagehub._node_domain_observation()}
        self.assertEqual(obs["IMG"]["loaded_models"], ["qwen"])
        self._mock_gw.assert_not_called()

    def test_observation_missing_sources_keep_unknown_not_fake_zero(self):
        """无可靠来源跳过该域；可达且为空的有效快照才上报真实 0；TTS永不伪造。"""
        imagehub._sched = None
        obs = imagehub._node_domain_observation()
        self.assertEqual([x["domain"] for x in obs], ["OCR", "PADDLEOCR"])
        self._mock_gw.assert_not_called()

        # 调度快照可达且为空：IMG/VID 为真实 0；本地 TTS 目标即使忙也不上报
        self._use_sched({"targets": {"tts": {"active": 4, "waiting": 5}}})
        obs = imagehub._node_domain_observation()
        self.assertEqual([x["domain"] for x in obs],
                         ["IMG", "VID", "OCR", "PADDLEOCR"])
        for item in obs:
            self.assertEqual(item["active_jobs"], 0)
            self.assertEqual(item["queue_depth"], 0)
            self.assertEqual(item["loaded_models"], [])
        self.assertNotIn("TTS", [x["domain"] for x in obs])
        self._mock_gw.assert_not_called()

        # 单域有活动只映射对应域
        self._use_sched({"targets": {
            "direct:qwen": {"active": 1, "waiting": 2}}})
        obs = {x["domain"]: x for x in imagehub._node_domain_observation()}
        self.assertEqual(obs["IMG"]["active_jobs"], 1)
        self.assertEqual(obs["IMG"]["queue_depth"], 2)
        self.assertEqual(obs["VID"]["active_jobs"], 0)
        self._mock_gw.assert_not_called()

    def test_observation_never_reports_tts_for_any_local_or_gateway_state(self):
        """本地 TTS idle/busy/各阶段与网关（若调用会失败）都不产生 TTS 观测。"""
        cases = [
            ({"active": 0, "waiting": 0}, "stopped"),
            ({"active": 2, "waiting": 3}, "ready"),
            ({"active": 0, "waiting": 5}, "loading"),
            ({"active": 4, "waiting": 0}, "error"),
        ]
        for tts_target, tts_state in cases:
            with self.subTest(tts_target=tts_target, tts_state=tts_state):
                self._use_sched({"targets": {
                    "direct:qwen": {"active": 1, "waiting": 2},
                    "direct:h3v": {"active": 1, "waiting": 0},
                    "tts": tts_target,
                }})
                imagehub._tts["state"] = tts_state
                imagehub._tts["active"] = 7
                imagehub._tts["pending"] = 8
                obs = imagehub._node_domain_observation()
                self.assertEqual([x["domain"] for x in obs],
                                 ["IMG", "VID", "OCR", "PADDLEOCR"])
                self.assertNotIn("TTS", [x["domain"] for x in obs])
                self._mock_gw.assert_not_called()
                self.assertEqual(imagehub._tts["state"], tts_state)
                self.assertEqual(imagehub._tts["active"], 7)
                self.assertEqual(imagehub._tts["pending"], 8)

    def test_observation_collection_error_skips_only_that_domain(self):
        """单域采集/解析异常跳过该域，其余域继续；异常不改变控制状态。"""
        # VID 目标 active 非法（bool）只跳过 VID，IMG 仍上报
        self._use_sched({"targets": {
            "direct:qwen": {"active": 1, "waiting": 2},
            "direct:h3v": {"active": True, "waiting": 1},
        }})
        obs = imagehub._node_domain_observation()
        self.assertEqual([x["domain"] for x in obs],
                         ["IMG", "OCR", "PADDLEOCR"])
        by = {x["domain"]: x for x in obs}
        self.assertEqual(by["IMG"]["active_jobs"], 1)
        self.assertEqual(by["IMG"]["queue_depth"], 2)

        # IMG 目标非法只跳过 IMG，VID 仍上报
        self._use_sched({"targets": {
            "direct:qwen": {"active": True, "waiting": 2},
            "direct:h3v": {"active": 1, "waiting": 1},
        }})
        obs = imagehub._node_domain_observation()
        self.assertEqual([x["domain"] for x in obs],
                         ["VID", "OCR", "PADDLEOCR"])
        by = {x["domain"]: x for x in obs}
        self.assertEqual(by["VID"]["active_jobs"], 1)
        self.assertEqual(by["VID"]["queue_depth"], 1)

        # 调度快照异常：IMG/VID 缺测
        self._use_sched(exc=RuntimeError("sched snapshot failed"))
        obs = imagehub._node_domain_observation()
        self.assertEqual([x["domain"] for x in obs], ["OCR", "PADDLEOCR"])

        # 本地 tts 目标字段非法被忽略（不再参与 P0a 观测），IMG/VID 仍上报
        self._use_sched({"targets": {
            "direct:qwen": {"active": 0, "waiting": 0},
            "direct:h3v": {"active": 0, "waiting": 0},
            "tts": {"active": True, "waiting": -1},
        }})
        obs = imagehub._node_domain_observation()
        self.assertEqual([x["domain"] for x in obs],
                         ["IMG", "VID", "OCR", "PADDLEOCR"])
        self.assertNotIn("TTS", [x["domain"] for x in obs])
        self._mock_gw.assert_not_called()


class ClusterDomainShapeFilterTests(_ProducerTestBase):
    def _targets(self):
        return {"targets": {
            "direct:qwen": {"active": 2, "waiting": 3},
            "direct:h3v": {"active": 1, "waiting": 1},
        }}

    def test_disabled_img_shape_is_skipped_not_reported_zero(self):
        self._use_sched(self._targets())
        settings_before = copy.deepcopy(imagehub._settings)
        with mock.patch.dict(imagehub._settings,
                             {"local_domains": {"IMG": False, "VID": True}},
                             clear=False):
            obs = imagehub._node_domain_observation()
        self.assertEqual([x["domain"] for x in obs],
                         ["VID", "OCR", "PADDLEOCR"])
        by = {x["domain"]: x for x in obs}
        self.assertEqual(by["VID"]["active_jobs"], 1)
        self.assertEqual(by["VID"]["queue_depth"], 1)
        self.assertEqual(imagehub._settings, settings_before)

    def test_missing_vid_shape_is_skipped_not_reported_zero(self):
        self._use_sched(self._targets())
        local_cfg = {
            "id": "local", "reserved_gpus": [],
            "domains": {"IMG": {"enabled": True, "managed": True,
                                "models": {}}},
        }
        with mock.patch.object(imagehub, "_cluster_local_server_cfg",
                               return_value=local_cfg):
            obs = imagehub._node_domain_observation()
        self.assertEqual([x["domain"] for x in obs],
                         ["IMG", "OCR", "PADDLEOCR"])
        by = {x["domain"]: x for x in obs}
        self.assertEqual(by["IMG"]["active_jobs"], 2)
        self.assertEqual(by["IMG"]["queue_depth"], 3)

        # shapes 为空（所有 IMG/VID 形状缺失）时不上报 IMG/VID
        with mock.patch.object(imagehub, "_cluster_domain_shapes",
                               return_value=[]):
            obs = imagehub._node_domain_observation()
            self.assertEqual([x["domain"] for x in obs],
                             ["OCR", "PADDLEOCR"])

    def test_enabled_shape_with_empty_snapshot_still_reports_real_zero(self):
        self._use_sched({"targets": {}})
        with mock.patch.dict(imagehub._settings,
                             {"local_domains": {"IMG": True, "VID": True}},
                             clear=False):
            obs = {x["domain"]: x
                   for x in imagehub._node_domain_observation()}
        self.assertEqual(sorted(obs),
                         ["IMG", "OCR", "PADDLEOCR", "VID"])
        for dom in ("IMG", "VID"):
            self.assertEqual(obs[dom]["active_jobs"], 0)
            self.assertEqual(obs[dom]["queue_depth"], 0)
            self.assertEqual(obs[dom]["loaded_models"], [])

    def test_shape_lookup_error_skips_img_vid_without_control(self):
        self._use_sched(self._targets())
        self._mock_asr.return_value = {
            "targets": {}, "hot": None, "loading_total": 0}
        settings_before = copy.deepcopy(imagehub._settings)
        warns = []
        with mock.patch.object(imagehub, "_cluster_local_server_cfg",
                               side_effect=RuntimeError("shape boom")), \
                mock.patch.object(imagehub, "_cluster_hb_warn",
                                  side_effect=warns.append):
            obs = imagehub._node_domain_observation()
        self.assertEqual([x["domain"] for x in obs],
                         ["ASR", "OCR", "PADDLEOCR"])
        self.assertEqual(imagehub._settings, settings_before)
        self.assertEqual(len(warns), 1)
        self.assertIn("IMG/VID", warns[0])


class ClusterHeartbeatProducerTests(_ProducerTestBase):
    def test_producer_start_only_in_node_role(self):
        created = []

        def fake_thread(*args, **kwargs):
            t = _FakeThread(*args, **kwargs)
            created.append(t)
            return t

        with mock.patch.object(imagehub.threading, "Thread",
                               side_effect=fake_thread):
            for role in ("standalone", "center"):
                with self.subTest(role=role):
                    imagehub.APP_ROLE = role
                    if hasattr(imagehub, "_CLUSTER_HB_THREAD"):
                        imagehub._CLUSTER_HB_THREAD["t"] = None
                    imagehub._cluster_heartbeat_start()
                    self.assertEqual(created, [])
            imagehub.APP_ROLE = "node"
            if hasattr(imagehub, "_CLUSTER_HB_THREAD"):
                imagehub._CLUSTER_HB_THREAD["t"] = None
            imagehub._cluster_heartbeat_start()
            self.assertEqual(len(created), 1)
            t = created[0]
            self.assertTrue(t.started)
            self.assertTrue(t.daemon)
            self.assertIs(t.target, imagehub._cluster_heartbeat_loop)
            self.assertEqual(t.name, "cluster-heartbeat")
            # 已存活不重复启动，线程退出后允许重启
            imagehub._cluster_heartbeat_start()
            self.assertEqual(len(created), 1)
            t._alive = False
            imagehub._cluster_heartbeat_start()
            self.assertEqual(len(created), 2)

    def test_producer_startup_handler_delegates_to_start(self):
        with mock.patch.object(imagehub, "_cluster_heartbeat_start") as start:
            imagehub._cluster_heartbeat_startup()
            start.assert_called_once_with()

    def test_producer_loop_sleeps_5s_and_retries_after_errors(self):
        class _StopLoop(Exception):
            pass

        imagehub.APP_ROLE = "node"
        payload = {
            "domain": "IMG", "lease_id": "", "epoch": 0,
            "active_jobs": 1, "queue_depth": 2,
            "loaded_models": ["qwen"], "gpu_usage": {},
        }
        calls = []
        sleeps = []
        now = [0.0]

        def fake_clock():
            return now[0]

        def fake_post(path, body, timeout=30):
            calls.append((path, copy.deepcopy(body), timeout))
            seq = [
                urllib.error.HTTPError(
                    "https://center.example/api/cluster/lease/heartbeat",
                    401, "Unauthorized", {}, None),
                TimeoutError("center timeout"),
                {"ok": True},
            ]
            item = seq[len(calls) - 1]
            if isinstance(item, Exception):
                raise item
            return item

        def fake_sleep(sec):
            sleeps.append(sec)
            now[0] += sec
            if len(sleeps) >= 3:
                raise _StopLoop()

        with mock.patch.object(imagehub, "_node_domain_observation",
                               return_value=[payload]):
            with mock.patch.object(imagehub, "_center_lease_post",
                                   side_effect=fake_post):
                with mock.patch.object(imagehub.logger, "warning"):
                    with self.assertRaises(_StopLoop):
                        imagehub._cluster_heartbeat_loop(
                            clock=fake_clock, sleep=fake_sleep)
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleeps, [5.0, 5.0, 5.0])
        for path, body, timeout in calls:
            self.assertEqual(path, "/api/cluster/lease/heartbeat")
            self.assertEqual(body, payload)
            self.assertLessEqual(timeout, 5.0)
        self.assertEqual(now[0], 15.0)

    def test_producer_cycle_deadline_bounds_slow_center_without_global_sleep_patch(self):
        """中心超时时单轮受 deadline 限制：逐域发送超时即跳过剩余，按节拍sleep。"""
        class _StopLoop(Exception):
            pass

        imagehub.APP_ROLE = "node"
        payloads = [
            {"domain": d, "lease_id": "", "epoch": 0,
             "active_jobs": 1, "queue_depth": 0,
             "loaded_models": [], "gpu_usage": {}}
            for d in ("IMG", "VID")
        ]
        now = [0.0]
        post_calls = []
        sleeps = []

        def fake_clock():
            return now[0]

        def fake_post(path, body, timeout=30):
            post_calls.append((path, body["domain"], timeout))
            now[0] += timeout          # 模拟 urllib 超时耗尽本轮预算
            raise TimeoutError("center timeout")

        def fake_sleep(sec):
            sleeps.append(sec)
            if len(sleeps) >= 3:
                raise _StopLoop()
            now[0] += sec

        with mock.patch.object(imagehub, "_node_domain_observation",
                               return_value=payloads):
            with mock.patch.object(imagehub, "_center_lease_post",
                                   side_effect=fake_post):
                with mock.patch.object(imagehub.logger, "warning"):
                    with self.assertRaises(_StopLoop):
                        imagehub._cluster_heartbeat_loop(
                            clock=fake_clock, sleep=fake_sleep)
        # 每轮仅尝试发送首个域，deadline 到达后跳过剩余域；无 3x5s 长轮
        self.assertEqual(len(post_calls), 3)
        self.assertEqual([x[1] for x in post_calls], ["IMG", "IMG", "IMG"])
        for _path, _dom, timeout in post_calls:
            self.assertGreater(timeout, 0)
            self.assertLessEqual(timeout, 5.0)
        self.assertEqual(sleeps, [0.0, 0.0, 0.0])
        self.assertEqual(now[0], 15.0)

    def test_producer_once_deadline_skips_remaining_sends_and_bounds_collection(self):
        """单轮 deadline 同时约束采集与逐域发送，超截止跳过剩余发送。"""
        payloads = [
            {"domain": d, "lease_id": "", "epoch": 0,
             "active_jobs": 1, "queue_depth": 0,
             "loaded_models": [], "gpu_usage": {}}
            for d in ("IMG", "VID")
        ]
        now = [0.0]
        calls = []

        def fake_clock():
            return now[0]

        def fake_post(path, body, timeout=30):
            calls.append((body["domain"], timeout))
            now[0] += timeout

        with mock.patch.object(imagehub, "_node_domain_observation",
                               return_value=payloads):
            with mock.patch.object(imagehub, "_center_lease_post",
                                   side_effect=fake_post):
                imagehub._cluster_heartbeat_once(deadline=3.0,
                                                 clock=fake_clock)
        self.assertEqual(calls, [("IMG", 3.0)])
        self.assertEqual(now[0], 3.0)

        # 采集也受剩余预算约束：ComfyUI 只读探测 timeout 不超过 deadline-now
        self._use_sched({"targets": {}})
        self._set_loaded(None, comfy="flux2klein",
                         comfy_confirmed="flux2klein", comfy_alive=True)
        obs = imagehub._node_domain_observation(
            deadline=1.5, clock=lambda: 0.0)
        self.assertEqual(self._mock_comfy.call_args.kwargs.get("timeout"), 1.5)
        self.assertEqual([x["domain"] for x in obs],
                         ["IMG", "VID", "OCR", "PADDLEOCR"])
        self.assertEqual(obs[0]["loaded_models"], ["flux2klein"])

        # deadline 已过：不再调用 ComfyUI 存活探测，loaded 缺测
        self._mock_comfy.reset_mock()
        obs = imagehub._node_domain_observation(
            deadline=1.0, clock=lambda: 2.0)
        self.assertFalse(self._mock_comfy.called)
        self.assertEqual([x["domain"] for x in obs], ["IMG", "VID"])
        self.assertEqual(obs[0]["loaded_models"], [])
        self._mock_gw.assert_not_called()

    def test_producer_never_sends_tts_even_when_local_or_gateway_busy(self):
        """P0a 生产者仅发送 IMG/VID；本地 TTS idle/busy 均不发 TTS、不读网关。"""
        sent = []

        def fake_post(path, body, timeout=30):
            sent.append((path, copy.deepcopy(body)))
            return {"ok": True}

        for tts_target, tts_state in (
                ({"active": 0, "waiting": 0}, "stopped"),
                ({"active": 3, "waiting": 4}, "ready")):
            with self.subTest(tts_target=tts_target, tts_state=tts_state):
                self._use_sched({"targets": {
                    "direct:qwen": {"active": 1, "waiting": 2},
                    "direct:h3v": {"active": 0, "waiting": 1},
                    "tts": tts_target,
                }})
                imagehub._tts["state"] = tts_state
                imagehub._tts["active"] = 5
                imagehub._tts["pending"] = 6
                sent.clear()
                tts_patches = [
                    mock.patch.object(imagehub, name,
                                      side_effect=AssertionError(name + " called"))
                    for name in ("_tts_start", "_tts_stop",
                                 "_tts_begin_request", "_tts_end_request",
                                 "_tts_lease_acquire", "_tts_lease_put")
                ]
                for pch in tts_patches:
                    pch.start()
                try:
                    with mock.patch.object(imagehub, "_center_lease_post",
                                           side_effect=fake_post):
                        imagehub._cluster_heartbeat_once()
                finally:
                    for pch in reversed(tts_patches):
                        pch.stop()
                self.assertEqual([b["domain"] for _, b in sent],
                                 ["IMG", "VID", "OCR", "PADDLEOCR"])
                self.assertTrue(all(
                    path == "/api/cluster/lease/heartbeat"
                    for path, _ in sent))
                self.assertNotIn("TTS", [b["domain"] for _, b in sent])
                self._mock_gw.assert_not_called()
                self.assertEqual(imagehub._tts["state"], tts_state)
                self.assertEqual(imagehub._tts["active"], 5)
                self.assertEqual(imagehub._tts["pending"], 6)

    def test_producer_uses_https_ca_noredirect_client_and_path(self):
        ca_path = "/tmp/test-agent-ca-not-read.crt"
        os.environ["IMAGEHUB_AGENT_CA"] = ca_path
        payload = {
            "domain": "IMG", "lease_id": "", "epoch": 0,
            "active_jobs": 0, "queue_depth": 0,
            "loaded_models": [], "gpu_usage": {},
        }
        openers = []

        def fake_build_opener(*handlers):
            hdrs = list(handlers)
            opener = _FakeOpener(response=_FakeResponse())
            opener.build_handlers = hdrs
            openers.append(opener)
            return opener

        fake_ctx = object()
        with mock.patch.object(imagehub, "_node_center_creds",
                               return_value=("https://center.example:8443",
                                             "node-tok-abc")):
            with mock.patch.object(imagehub.ssl, "create_default_context",
                                   return_value=fake_ctx) as make_ctx:
                with mock.patch.object(imagehub.urllib.request,
                                       "build_opener",
                                       side_effect=fake_build_opener):
                    with mock.patch.object(imagehub, "_node_domain_observation",
                                           return_value=[payload]):
                        imagehub._cluster_heartbeat_once()
        make_ctx.assert_called_once_with(cafile=ca_path)
        self.assertEqual(len(openers), 1)
        opener = openers[0]
        self.assertIn(imagehub._LeaseNoRedirect, opener.build_handlers)
        self.assertTrue(any(
            isinstance(h, urllib.request.HTTPSHandler)
            for h in opener.build_handlers))
        self.assertEqual(len(opener.requests), 1)
        req = opener.requests[0]
        self.assertEqual(
            req.full_url,
            "https://center.example:8443/api/cluster/lease/heartbeat")
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.get_header("X-agent-token"), "node-tok-abc")
        self.assertEqual(req.get_header("Content-type"), "application/json")
        self.assertEqual(json.loads(req.data.decode()), payload)
        self.assertEqual(opener.timeouts, [5])


class ClusterHeartbeatPassiveTests(_ProducerTestBase):
    def _forbidden_patches(self):
        names = (
            "_tts_start", "_tts_stop", "_tts_begin_request",
            "_tts_end_request", "_tts_lease_acquire", "_tts_lease_put",
            "acquire_model",
            "release_model", "_image_session", "stop_service", "_stop_comfy",
            "comfy_free", "comfy_post", "ensure_comfy", "start_service",
            "_forward_target", "_cluster_acquire",
            "_cluster_release_locked", "_cluster_write_lease",
            "_save_settings", "_save_state",
        )
        return [mock.patch.object(imagehub, name, side_effect=AssertionError(
                    name + " called")) for name in names]

    def test_passive_errors_do_not_touch_control_queue_or_models(self):
        """401/超时/中心重启仅限频日志并下轮重试，不触达任何控制路径。"""
        sched = self._use_sched({"targets": {
            "direct:qwen": {"active": 2, "waiting": 3},
            "direct:h3v": {"active": 1, "waiting": 1},
        }})
        snapshot_before = sched.snapshot()
        settings_before = copy.deepcopy(imagehub._settings)
        state_before = copy.deepcopy(imagehub._state)
        lease_before = copy.deepcopy(imagehub._TTS_LEASE)

        post_paths = []

        def fake_post(path, body, timeout=30):
            post_paths.append(path)
            seq = [
                urllib.error.HTTPError(
                    "https://center.example/api/cluster/lease/heartbeat",
                    401, "Unauthorized", {}, None),
                TimeoutError("timeout"),
                ConnectionResetError("center restart"),
            ]
            idx = len(post_paths) - 1
            if idx < len(seq):
                raise seq[idx]
            return {"ok": True}

        patches = self._forbidden_patches()
        for p in patches:
            p.start()
        try:
            with mock.patch.object(imagehub, "_center_lease_post",
                                   side_effect=fake_post):
                with mock.patch.object(imagehub.logger, "warning") as warn:
                    for _ in range(5):
                        imagehub._cluster_heartbeat_once()
                    # 同一限频窗口内只记录一条告警
                    self.assertEqual(warn.call_count, 1)
                    # 模拟限频窗口过去后仍会记录
                    if hasattr(imagehub, "_CLUSTER_HB_LOG"):
                        imagehub._CLUSTER_HB_LOG["ts"] = 0.0
                    with mock.patch.object(
                            imagehub, "_center_lease_post",
                            side_effect=urllib.error.HTTPError(
                                "https://center.example/api/cluster/lease/"
                                "heartbeat", 401, "Unauthorized", {}, None)):
                        imagehub._cluster_heartbeat_once()
                    self.assertEqual(warn.call_count, 2)
        finally:
            for p in reversed(patches):
                p.stop()

        self.assertEqual(len(post_paths), 20)
        self.assertTrue(all(
            p == "/api/cluster/lease/heartbeat" for p in post_paths))
        self.assertEqual(sched.snapshot(), snapshot_before)
        self.assertEqual(sched.snapshot_calls, 8)
        self.assertEqual(imagehub._settings, settings_before)
        self.assertEqual(imagehub._state, state_before)
        self.assertEqual(imagehub._TTS_LEASE, lease_before)
        self._mock_gw.assert_not_called()

    def test_passive_observation_failure_never_fans_into_control(self):
        """>1 个域观测失败与发送失败混合时仍只读被动。"""
        self._use_sched({"targets": {
            "direct:qwen": {"active": True, "waiting": 0},
            "direct:h3v": {"active": 0, "waiting": 0},
        }})
        post_paths = []

        def fake_post(path, body, timeout=30):
            post_paths.append((path, copy.deepcopy(body)))
            raise TimeoutError("center down")

        patches = self._forbidden_patches()
        for p in patches:
            p.start()
        try:
            with mock.patch.object(imagehub, "_center_lease_post",
                                   side_effect=fake_post):
                with mock.patch.object(imagehub.logger, "warning"):
                    imagehub._cluster_heartbeat_once()
        finally:
            for p in reversed(patches):
                p.stop()
        self.assertEqual(len(post_paths), 3)
        self.assertEqual([x[1]["domain"] for x in post_paths],
                         ["VID", "OCR", "PADDLEOCR"])
        self.assertTrue(all(
            x[0] == "/api/cluster/lease/heartbeat" for x in post_paths))
        self._mock_gw.assert_not_called()

    def test_passive_comfy_observation_is_readonly_liveness_only(self):
        """ComfyUI 已加载确认只调用只读 _comfy_running，绝不 ensure/free/unload。"""
        self._use_sched({"targets": {}})
        self._set_loaded(None, comfy="flux2klein",
                         comfy_confirmed="flux2klein", comfy_alive=True)
        patches = self._forbidden_patches()
        for p in patches:
            p.start()
        try:
            obs = {x["domain"]: x for x in imagehub._node_domain_observation()}
        finally:
            for p in reversed(patches):
                p.stop()
        self.assertEqual(obs["IMG"]["loaded_models"], ["flux2klein"])
        self.assertTrue(self._mock_comfy.called)
        self._mock_gw.assert_not_called()


class ComfyControlOrderTests(_ProducerTestBase):
    def test_ensure_comfy_not_running_preserves_model_and_control_sequence(self):
        """冷启动未运行分支只清 confirmed_model，不清 model，不增加 comfy_free/3s。"""
        imagehub._comfy_state.update({"model": "qwen",
                                      "confirmed_model": "qwen"})
        calls = []

        def fake_run(cmd, *args, **kwargs):
            calls.append(list(cmd))
            return types.SimpleNamespace(returncode=0)

        fake_time = types.SimpleNamespace(time=time.time,
                                          sleep=lambda *_a: None)
        with mock.patch.object(imagehub, "_comfy_sync_gpus",
                               return_value=False), \
                mock.patch.object(imagehub, "_comfy_alive",
                                  side_effect=[False, True]), \
                mock.patch.object(imagehub, "subprocess",
                                  types.SimpleNamespace(run=fake_run)), \
                mock.patch.object(imagehub, "time", fake_time), \
                mock.patch.object(imagehub, "comfy_free",
                                  side_effect=AssertionError("free called")), \
                mock.patch.object(imagehub, "comfy_post",
                                  side_effect=AssertionError("post called")):
            ok = imagehub.ensure_comfy()
        self.assertTrue(ok)
        self.assertEqual(imagehub._comfy_state["model"], "qwen")
        self.assertIsNone(imagehub._comfy_state["confirmed_model"])
        self.assertEqual(calls, [["systemctl", "start", "comfyui-h3.service"]])
        # 后续同模型准备不应触发额外的 comfy_free（否则会多 3s 卸载等待）
        with mock.patch.object(imagehub, "comfy_free",
                               side_effect=AssertionError("extra free")):
            imagehub._comfy_prepare("qwen")
        self.assertEqual(imagehub._comfy_state["model"], "qwen")
        self.assertIsNone(imagehub._comfy_state["confirmed_model"])

    def test_ensure_comfy_alive_no_start_or_free_calls(self):
        calls = []
        with mock.patch.object(imagehub, "_comfy_sync_gpus",
                               return_value=False), \
                mock.patch.object(imagehub, "_comfy_alive",
                                  return_value=True), \
                mock.patch.object(imagehub, "subprocess",
                                  types.SimpleNamespace(
                                      run=lambda *a, **k: calls.append(a))), \
                mock.patch.object(imagehub, "comfy_free",
                                  side_effect=AssertionError("free called")), \
                mock.patch.object(imagehub, "comfy_post",
                                  side_effect=AssertionError("post called")):
            self.assertTrue(imagehub.ensure_comfy())
        self.assertEqual(calls, [])

    def _run_design(self, submit_result, seen_locked, holder):
        class _TrackDict(dict):
            def __setitem__(self, key, value):
                if key == "confirmed_model":
                    seen_locked.append(imagehub._comfy_lock.locked())
                super().__setitem__(key, value)

        state = _TrackDict(model="qwen", confirmed_model=None)
        holder.append(state)
        with mock.patch.object(imagehub, "_comfy_state", state), \
                mock.patch.object(imagehub, "_model_enabled",
                                  return_value=True), \
                mock.patch.object(imagehub, "stop_service",
                                  return_value=None), \
                mock.patch.object(imagehub, "_save_b64",
                                  return_value="control.png"), \
                mock.patch.object(imagehub, "_save_state",
                                  return_value=None), \
                mock.patch.object(imagehub, "ensure_comfy",
                                  return_value=True), \
                mock.patch.object(imagehub, "comfy_free",
                                  side_effect=AssertionError("free called")), \
                mock.patch.object(imagehub, "comfy_post",
                                  side_effect=AssertionError("post called")), \
                mock.patch.object(imagehub, "_apply_comfy_devices",
                                  return_value=None), \
                mock.patch.object(imagehub, "wf_qwen_cn",
                                  return_value={"wf": True}), \
                mock.patch.object(imagehub, "_submit_wait",
                                  return_value=submit_result):
            return imagehub._design_generate_impl(
                "prompt", "b64", "canny", 0.5, 512, 512, 42)

    def test_design_confirms_comfy_model_inside_lock_only_on_nonempty_success(self):
        """设计路径确认必须在 _comfy_lock 内且仅成功且有图片时设置。"""
        holder = []
        seen_locked = []
        result = self._run_design((True, ["out.png"], "", 1.2),
                                  seen_locked, holder)
        self.assertEqual(result, ("out.png", 1.2))
        self.assertEqual(holder[-1]["confirmed_model"], "qwen")
        self.assertEqual(seen_locked, [True])
        self.assertFalse(imagehub._comfy_lock.locked())

        # 成功但无图片：不得确认
        holder = []
        seen_locked = []
        result = self._run_design((True, [], "", 1.2), seen_locked, holder)
        self.assertEqual(result, (None, 1.2))
        self.assertIsNone(holder[-1]["confirmed_model"])
        self.assertEqual(seen_locked, [])
        self.assertFalse(imagehub._comfy_lock.locked())

        # 失败：抛错且不得确认，锁已释放
        holder = []
        seen_locked = []
        with self.assertRaises(HTTPException):
            self._run_design((False, [], "boom", 0.5), seen_locked, holder)
        self.assertIsNone(holder[-1]["confirmed_model"])
        self.assertEqual(seen_locked, [])
        self.assertFalse(imagehub._comfy_lock.locked())


class ClusterModelHeartbeatTests(_TempDBTestCase):
    """0.39.83 Task 3：模型级心跳、候选过滤/打分与域级兼容。"""

    DOMAIN = "IMG"
    MODEL = "qwen"

    def _model_server(self, sid, token, gpus=(0,), workers=1, cards=1,
                      enabled=True, drain=False, token_ok=True,
                      domain_enabled=True, model_enabled=True,
                      reserved=None, workers_map=None, concurrency=None):
        s = _server(sid, token, enabled=enabled)
        s["drain"] = drain
        if not token_ok:
            s["agent_token_hash"] = ""
        s["reserved_gpus"] = list(reserved or [])
        model_cfg = {
            "enabled": model_enabled,
            "gpus": list(gpus),
            "workers": workers,
            "cards": cards,
            "concurrency": (max(1, workers) if concurrency is None
                            else concurrency),
        }
        if workers_map is not None:
            model_cfg["workers_map"] = dict(workers_map)
        s["domains"] = {
            self.DOMAIN: {
                "enabled": domain_enabled,
                "managed": True,
                "models": {self.MODEL: model_cfg},
            },
        }
        return s

    def _publish_agent(self, sid, gpus=(0,), online=True):
        s = imagehub._server_cfg_by_id(sid)
        st = {
            "online": bool(online),
            "gpus": [{"index": int(g)} for g in gpus],
            "managed_gpus": [int(g) for g in gpus],
            "checked": time.time(),
            "address": str((s or {}).get("address") or ""),
            "agent_port": imagehub._agent_port(s),
            "config_epoch": imagehub._server_config_epoch(s),
        }
        with imagehub._agent_status_lock:
            imagehub._agent_status[sid] = st

    def _set_two_servers(self, **overrides):
        a = self._model_server("srv-a", "tok-a", **overrides)
        b = self._model_server("srv-b", "tok-b", **overrides)
        imagehub._settings["servers"] = [a, b]
        self._publish_agent("srv-a")
        self._publish_agent("srv-b")
        return a, b

    def _mhb(self, **overrides):
        h = {
            "model": self.MODEL,
            "group_id": placement.make_group_id(self.DOMAIN, [0]),
            "active": 0,
            "queue": 0,
            "oldest_wait_s": 0.0,
            "workers": 1,
            "available": True,
            "loaded": False,
            "actual_gpus": [0],
            "placement_adopt": 1,
            "center_placement": 1,
        }
        h.update(overrides)
        return h

    def _post_models(self, sid="srv-a", token="tok-a", models=None,
                     **payload_overrides):
        p = self._base_payload(domain=self.DOMAIN,
                               **payload_overrides)
        if models is not None:
            p["models"] = models
        return self._node_post(p, token=token)

    def _status_now(self, sid="srv-a"):
        return imagehub._cluster_status[(sid, self.DOMAIN)]["updated"]

    def test_models_accepted_domain_fields_compatible_and_legacy_clears(self):
        a, _ = self._set_two_servers()
        hb = self._mhb(active=1, queue=2, oldest_wait_s=3.5)
        r = self._post_models(models=[hb], active_jobs=1, queue_depth=2,
                              oldest_wait_s=3.5)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json(), {"ok": True, "yield_leases": []})
        st = imagehub._cluster_status[("srv-a", "IMG")]
        # 域级字段保持原语义
        self.assertEqual(st["active_jobs"], 1)
        self.assertEqual(st["queue_depth"], 2)
        self.assertEqual(st["oldest_wait_s"], 3.5)
        self.assertEqual(st["lease_id"], "lease-1")
        self.assertEqual(st["epoch"], 2)
        # 模型心跳按 §12.4 原始字段保存
        self.assertEqual(len(st["models"]), 1)
        self.assertEqual(st["models"][0]["model"], self.MODEL)
        self.assertEqual(st["models"][0]["group_id"], hb["group_id"])
        self.assertEqual(st["models"][0]["active"], 1)
        self.assertEqual(st["models"][0]["queue"], 2)
        self.assertEqual(st["models"][0]["oldest_wait_s"], 3.5)
        self.assertEqual(st["models"][0]["workers"], 1)
        self.assertIs(st["models"][0]["available"], True)
        self.assertIs(st["models"][0]["loaded"], False)
        self.assertEqual(st["models"][0]["actual_gpus"], [0])
        self.assertEqual(st["models"][0]["placement_adopt"], 1)
        self.assertEqual(st["models"][0]["center_placement"], 1)
        rows = self._db_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][4], 1)
        self.assertEqual(rows[0][5], 2)

        # 旧节点/旧载荷不带 models：域级字段兼容且旧模型心跳必须清除，
        # 不能把上一次的模型心跳永久沿用。
        r = self._post_models(models=None, active_jobs=0, queue_depth=0)
        self.assertEqual(r.status_code, 200, r.text)
        st = imagehub._cluster_status[("srv-a", "IMG")]
        self.assertEqual(st["models"], [])
        self.assertEqual(st["active_jobs"], 0)

        # 旧管理员端点同样兼容 models 字段
        r = self._admin_post(dict(
            self._base_payload(server_id="srv-a"), models=[hb]))
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(
            len(imagehub._cluster_status[("srv-a", "IMG")]["models"]), 1)

    def test_models_malformed_structure_400_without_write(self):
        self._set_two_servers()
        bad_models = [
            "not-a-list",
            {"model": self.MODEL},
            123,
            [1],
            ["not-object"],
            [None],
            [{"model": "qwen"}] * 257,
        ]
        for bad in bad_models:
            with self.subTest(models=bad):
                r = self._post_models(models=bad)
                self.assertEqual(r.status_code, 400, r.text)
                self.assertEqual(imagehub._cluster_status, {})
                self.assertEqual(self._db_rows(), [])

    def test_models_nonfinite_or_oversized_json_400_no_state_or_db_change(self):
        self._set_two_servers()
        hb = self._mhb()
        self.assertEqual(self._post_models(
            "srv-a", "tok-a", models=[hb]).status_code, 200)
        # 先写入合法模型心跳，确认后续坏请求不改状态/DB 且 GET 不 500
        status_before = copy.deepcopy(imagehub._cluster_status)
        rows_before = self._db_rows()
        bad_bodies = [
            b'{"domain":"IMG","models":[{"model":"qwen","extra":NaN}]}',
            b'{"domain":"IMG","models":[{"model":"qwen","extra":Infinity}]}',
            b'{"domain":"IMG","models":[{"model":"qwen","extra":-Infinity}]}',
            b'{"domain":"IMG","models":[{"model":"qwen","extra":1e400}]}',
            b'{"domain":"IMG","models":[{"model":"qwen",'
            b'"active":1e400}]}',
            b'{"domain":"IMG","models":[{"model":"qwen",'
            b'"nested":{"x":[1.0,NaN]}}]}',
            b'{"domain":"IMG","models":[{"model":"qwen",'
            b'"active_jobs":NaN}]}',
        ]
        for body in bad_bodies:
            with self.subTest(body=body[:60]):
                r = self._node_raw(
                    content=body,
                    headers={"X-Agent-Token": "tok-a",
                             "Content-Type": "application/json"})
                self.assertEqual(r.status_code, 400, r.text)
                self.assertEqual(imagehub._cluster_status, status_before)
                self.assertEqual(self._db_rows(), rows_before)
                g = self.client.get("/api/cluster/status",
                                    headers=self.admin_headers)
                self.assertEqual(g.status_code, 200, g.text)
        # 旧管理员端点同样拒绝 NaN/Infinity，不落库且不会让 GET 500
        admin_bad = b'{"server_id":"srv-a","domain":"IMG","models":[' \
                    b'{"model":"qwen","extra":NaN}]}'
        r = self.client.post(
            "/api/cluster/heartbeat", content=admin_bad,
            headers={"X-Admin-Token": ADMIN_TOKEN,
                     "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(imagehub._cluster_status, status_before)
        self.assertEqual(self._db_rows(), rows_before)
        # 超大 models 载荷（超过现有 64 KiB body 上限）在入口 400
        huge = copy.deepcopy(hb)
        huge["pad"] = "a" * 70000
        r = self.client.post(
            "/api/cluster/heartbeat",
            content=json.dumps({"server_id": "srv-a", "domain": "IMG",
                                "models": [huge]}).encode(),
            headers={"X-Admin-Token": ADMIN_TOKEN,
                     "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(imagehub._cluster_status, status_before)
        self.assertEqual(self._db_rows(), rows_before)
        # 拒绝后状态仍可正常序列化与读取
        g = self.client.get("/api/cluster/status",
                            headers=self.admin_headers)
        self.assertEqual(g.status_code, 200, g.text)
        # 合法有限浮点额外字段仍接受
        ok = copy.deepcopy(hb)
        ok["extra_float"] = 1.25
        self.assertEqual(self._post_models(
            "srv-a", "tok-a", models=[ok]).status_code, 200)
        g = self.client.get("/api/cluster/status", headers=self.admin_headers)
        self.assertEqual(g.status_code, 200, g.text)

    def test_multi_server_ready_same_model_current_eligible_two_servers(self):
        self._set_two_servers()
        hb = self._mhb()

        def post_both(a_hb=None, b_hb=None):
            self.assertEqual(self._post_models(
                "srv-a", "tok-a", models=[a_hb or hb]).status_code, 200)
            self.assertEqual(self._post_models(
                "srv-b", "tok-b", models=[b_hb or hb]).status_code, 200)
            now = max(self._status_now("srv-a"), self._status_now("srv-b"))
            for sid in ("srv-a", "srv-b"):
                imagehub._cluster_status[(sid, "IMG")]["updated"] = now
            return now

        now = post_both()
        self.assertTrue(imagehub._cluster_multi_server_ready(
            self.DOMAIN, now=now))
        # actual_gpus 与配置组/租约形状不一致（未加载/已加载）均不可选
        for bad in (self._mhb(actual_gpus=[1]),
                    self._mhb(loaded=True, actual_gpus=[1])):
            with self.subTest(actual_gpus=bad):
                now = post_both(b_hb=bad)
                got = imagehub._cluster_placement_candidates(
                    self.DOMAIN, self.MODEL, now=now)
                self.assertEqual([c["server_id"] for c in got], ["srv-a"])
                self.assertFalse(imagehub._cluster_multi_server_ready(
                    self.DOMAIN, now=now))
        # 同域 unknown/draining/expired 均阻断对应服务器资格
        for state in ("unknown", "draining", "expired"):
            with self.subTest(lease_state=state):
                now = post_both()
                imagehub._cluster_leases["lease-bad"] = {
                    "lease_id": "lease-bad", "server_id": "srv-b",
                    "domain": "IMG", "group_id": hb["group_id"],
                    "gpus": {0}, "workers": 1, "mem_budget_mb": 0,
                    "epoch": 1, "state": state,
                    "expires_at": now + 600, "created": now,
                }
                try:
                    got = imagehub._cluster_placement_candidates(
                        self.DOMAIN, self.MODEL, now=now)
                    self.assertEqual(
                        [c["server_id"] for c in got], ["srv-a"])
                    self.assertFalse(imagehub._cluster_multi_server_ready(
                        self.DOMAIN, now=now))
                finally:
                    imagehub._cluster_leases.pop("lease-bad", None)
        # Agent 实际 GPU 为空：整组空闲卡不可满足 -> 不可选且不多机就绪
        now = post_both()
        self._publish_agent("srv-b", gpus=())
        got = imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now)
        self.assertEqual([c["server_id"] for c in got], ["srv-a"])
        self.assertFalse(imagehub._cluster_multi_server_ready(
            self.DOMAIN, now=now))
        self._publish_agent("srv-b", gpus=(0,))
        self.assertTrue(imagehub._cluster_multi_server_ready(
            self.DOMAIN, now=now))
        # reserved 命中同样缺资格
        imagehub._settings["servers"][1] = self._model_server(
            "srv-b", "tok-b", reserved=[0])
        self._publish_agent("srv-b", gpus=(0,))
        got = imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now)
        self.assertEqual([c["server_id"] for c in got], ["srv-a"])
        self.assertFalse(imagehub._cluster_multi_server_ready(
            self.DOMAIN, now=now))
        # 不同模型各一台不能凑成“多机就绪”
        srv_a = self._model_server("srv-a", "tok-a")
        srv_b = self._model_server("srv-b", "tok-b")
        srv_b["domains"]["IMG"]["models"] = {
            "zimage": {"enabled": True, "gpus": [0], "workers": 1,
                       "cards": 1, "concurrency": 1},
        }
        imagehub._settings["servers"] = [srv_a, srv_b]
        self._publish_agent("srv-a", gpus=(0,))
        self._publish_agent("srv-b", gpus=(0,))
        z_hb = self._mhb(
            model="zimage",
            group_id=placement.make_group_id("IMG", [0]))
        now = post_both(b_hb=z_hb)
        self.assertEqual(
            [c["server_id"] for c in imagehub._cluster_placement_candidates(
                "IMG", "qwen", now=now)], ["srv-a"])
        self.assertEqual(
            [c["server_id"] for c in imagehub._cluster_placement_candidates(
                "IMG", "zimage", now=now)], ["srv-b"])
        self.assertFalse(imagehub._cluster_multi_server_ready(
            "IMG", now=now))
        # 同模型 zimage 在第二台也配置且可选时才就绪
        srv_a["domains"]["IMG"]["models"]["zimage"] = {
            "enabled": True, "gpus": [0], "workers": 1,
            "cards": 1, "concurrency": 1,
        }
        self._publish_agent("srv-a", gpus=(0,))
        self.assertEqual(self._post_models(
            "srv-a", "tok-a", models=[z_hb]).status_code, 200)
        now = max(self._status_now("srv-a"), self._status_now("srv-b"))
        for sid in ("srv-a", "srv-b"):
            imagehub._cluster_status[(sid, "IMG")]["updated"] = now
        self.assertTrue(imagehub._cluster_multi_server_ready(
            "IMG", now=now))

    def test_missing_or_illegal_control_fields_not_faked_or_selectable(self):
        self._set_two_servers()
        # 缺字段：心跳可写入，但不得补默认 0，且该模型/组不可选
        incomplete = self._mhb()
        incomplete.pop("active")
        r = self._post_models(models=[incomplete])
        self.assertEqual(r.status_code, 200, r.text)
        st = imagehub._cluster_status[("srv-a", "IMG")]
        self.assertNotIn("active", st["models"][0])
        now = st["updated"]
        self.assertEqual(imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now), [])
        self.assertFalse(imagehub._cluster_multi_server_ready(
            self.DOMAIN, now=now))

        # 非法字段：原样保存但不伪造 0，仍不可选
        bad_values = [
            {"active": -1}, {"queue": True}, {"oldest_wait_s": None},
            {"workers": 0}, {"available": 1}, {"loaded": "no"},
            {"actual_gpus": ["0"]}, {"placement_adopt": True},
            {"center_placement": 0},
        ]
        for override in bad_values:
            with self.subTest(override=override):
                bad = self._mhb(**override)
                r = self._post_models(models=[bad])
                self.assertEqual(r.status_code, 200, r.text)
                st = imagehub._cluster_status[("srv-a", "IMG")]
                now = st["updated"]
                # 写入值保持原样（未伪造 0/布尔转换）
                key = next(iter(override))
                self.assertEqual(st["models"][0][key], override[key])
                self.assertEqual(imagehub._cluster_placement_candidates(
                    self.DOMAIN, self.MODEL, now=now), [])

        # 冷节点显式 available=true、active/queue=0 与两个能力标志才可候选
        r = self._post_models(models=[self._mhb()])
        self.assertEqual(r.status_code, 200, r.text)
        now = self._status_now()
        cands = imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now)
        self.assertEqual([c["server_id"] for c in cands], ["srv-a"])
        self.assertFalse(imagehub._cluster_multi_server_ready(
            self.DOMAIN, now=now))

    def test_cold_model_heartbeat_candidates_and_multi_server_readiness(self):
        self._set_two_servers()
        # 仅域级心跳（无 models）：域级兼容但候选为空、不得标记多机就绪
        for sid, tok in (("srv-a", "tok-a"), ("srv-b", "tok-b")):
            self.assertEqual(self._post_models(sid, tok).status_code, 200)
        now = time.time()
        self.assertEqual(imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now), [])
        self.assertFalse(imagehub._cluster_multi_server_ready(
            self.DOMAIN, now=now))

        # 两节点显式上报冷节点完整模型心跳 -> 两候选 + 多机就绪
        hb = self._mhb()
        self.assertEqual(self._post_models(
            "srv-a", "tok-a", models=[hb]).status_code, 200)
        self.assertEqual(self._post_models(
            "srv-b", "tok-b", models=[hb]).status_code, 200)
        now = max(self._status_now("srv-a"), self._status_now("srv-b"))
        # 对齐两节点接收时间，精确验证 15s/5s 边界
        for sid in ("srv-a", "srv-b"):
            imagehub._cluster_status[(sid, "IMG")]["updated"] = now
        cands = imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now)
        self.assertEqual({c["server_id"] for c in cands},
                         {"srv-a", "srv-b"})
        for c in cands:
            self.assertEqual(c["active"], 0)
            self.assertEqual(c["queue"], 0)
            self.assertEqual(c["remaining_capacity"], 1)
            self.assertEqual(c["gpus"], [0])
        self.assertTrue(imagehub._cluster_multi_server_ready(
            self.DOMAIN, now=now))

        # 15s 失效边界：恰好 15s 仍有效，>15s 失效
        self.assertEqual(len(imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now + 15.0)), 2)
        self.assertEqual(imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now + 15.01), [])
        self.assertFalse(imagehub._cluster_multi_server_ready(
            self.DOMAIN, now=now + 15.01))

        # 未来 5s 容差边界：恰好 5s 有效，>5s 失效（单节点失效即不多机就绪）
        old = imagehub._cluster_status[("srv-b", "IMG")]["updated"]
        imagehub._cluster_status[("srv-b", "IMG")]["updated"] = now + 5.0
        cands = imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now)
        self.assertEqual({c["server_id"] for c in cands},
                         {"srv-a", "srv-b"})
        imagehub._cluster_status[("srv-b", "IMG")]["updated"] = now + 5.01
        cands = imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now)
        self.assertEqual([c["server_id"] for c in cands], ["srv-a"])
        self.assertFalse(imagehub._cluster_multi_server_ready(
            self.DOMAIN, now=now))
        imagehub._cluster_status[("srv-b", "IMG")]["updated"] = old

    def test_candidate_filters_and_readiness_config_agent_token_reserved_caps_data(self):
        self._set_two_servers()
        hb = self._mhb()
        for sid, tok in (("srv-a", "tok-a"), ("srv-b", "tok-b")):
            self.assertEqual(self._post_models(
                sid, tok, models=[hb]).status_code, 200)
        now = max(self._status_now("srv-a"), self._status_now("srv-b"))

        def sids():
            return [c["server_id"] for c in
                    imagehub._cluster_placement_candidates(
                        self.DOMAIN, self.MODEL, now=now)]

        self.assertEqual(set(sids()), {"srv-a", "srv-b"})

        # 数据位置硬约束：已有输入对象只允许去持有节点；未知位置 fail-closed
        self.assertEqual(
            [c["server_id"] for c in imagehub._cluster_placement_candidates(
                self.DOMAIN, self.MODEL, now=now,
                input_servers={"srv-b"})],
            ["srv-b"])
        self.assertEqual(imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now, input_servers=set()), [])
        # 字符串 input_servers 必须按单个 server_id，不得按字符拆
        self.assertEqual(
            [c["server_id"] for c in imagehub._cluster_placement_candidates(
                self.DOMAIN, self.MODEL, now=now, input_servers="srv-b")],
            ["srv-b"])
        self.assertEqual(
            [c["server_id"] for c in imagehub._cluster_placement_candidates(
                self.DOMAIN, self.MODEL, now=now, input_servers="srv-a")],
            ["srv-a"])

        # 各过滤条件逐一使对应服务器退出候选
        cases = [
            ("server_disabled", {"enabled": False}, False),
            ("drain", {"drain": True}, False),
            ("domain_disabled", {"domain_enabled": False}, False),
            ("model_disabled", {"model_enabled": False}, False),
            ("token_missing", {"token_ok": False}, False),
            ("reserved", {"reserved": [0]}, False),
            ("drain_nonbool_int", {"drain": 1}, False),
            ("drain_nonbool_str", {"drain": "false"}, False),
            ("drain_none", {"drain": None}, False),
        ]
        base_a = copy.deepcopy(imagehub._settings["servers"][0])
        for name, override, _ in cases:
            with self.subTest(case=name):
                imagehub._settings["servers"][0] = self._model_server(
                    "srv-a", "tok-a", **override)
                self.assertEqual(sids(), ["srv-b"])
                imagehub._settings["servers"][0] = copy.deepcopy(base_a)

        # Agent 离线：无 Agent 状态，候选与多机就绪均不得放行
        self.assertTrue(imagehub._cluster_multi_server_ready(
            self.DOMAIN, now=now))
        with imagehub._agent_status_lock:
            saved_agent = dict(imagehub._agent_status["srv-a"])
            imagehub._agent_status["srv-a"] = dict(saved_agent, online=False)
        self.assertEqual(sids(), ["srv-b"])
        self.assertFalse(imagehub._cluster_multi_server_ready(
            self.DOMAIN, now=now))
        with imagehub._agent_status_lock:
            imagehub._agent_status.pop("srv-a")
        self.assertEqual(sids(), ["srv-b"])
        self.assertFalse(imagehub._cluster_multi_server_ready(
            self.DOMAIN, now=now))
        with imagehub._agent_status_lock:
            imagehub._agent_status["srv-a"] = saved_agent
        self.assertTrue(imagehub._cluster_multi_server_ready(
            self.DOMAIN, now=now))

        # 能力标志/available/实际 GPU 不一致：对应服务器不可选
        bad_hb_cases = [
            {"placement_adopt": 0},
            {"center_placement": 0},
            {"available": False},
            {"loaded": True, "actual_gpus": [1]},
        ]
        for override in bad_hb_cases:
            with self.subTest(model_hb=override):
                bad = self._mhb(**override)
                self.assertEqual(self._post_models(
                    "srv-a", "tok-a", models=[bad]).status_code, 200)
                now = self._status_now("srv-a")
                got = imagehub._cluster_placement_candidates(
                    self.DOMAIN, self.MODEL, now=now)
                self.assertEqual({c["server_id"] for c in got}, {"srv-b"})
                # 恢复完整心跳
                self.assertEqual(self._post_models(
                    "srv-a", "tok-a", models=[hb]).status_code, 200)
                now = max(self._status_now("srv-a"),
                          self._status_now("srv-b"))

    def test_same_domain_gid_multi_model_heartbeat_parse_and_candidates(self):
        srv_a = self._model_server(
            "srv-a", "tok-a", gpus=(0,), workers=2,
            workers_map={"0": 2}, concurrency=2)
        srv_a["domains"][self.DOMAIN]["models"]["zimage"] = {
            "enabled": True, "gpus": [0], "workers": 3, "cards": 1,
            "concurrency": 3, "workers_map": {"0": 3}, "mem": 500,
        }
        srv_b = self._model_server("srv-b", "tok-b", gpus=(0,), workers=1)
        imagehub._settings["servers"] = [srv_a, srv_b]
        self._publish_agent("srv-a")
        self._publish_agent("srv-b")
        gid = placement.make_group_id(self.DOMAIN, [0])
        hb_q = self._mhb(model="qwen", group_id=gid, workers=2)
        hb_z = self._mhb(model="zimage", group_id=gid, workers=3)
        r = self._post_models("srv-a", "tok-a", models=[hb_q, hb_z])
        self.assertEqual(r.status_code, 200, r.text)
        st = imagehub._cluster_status[("srv-a", self.DOMAIN)]
        self.assertEqual(len(st["models"]), 2)
        pk = placement.parse_model_heartbeat(st["models"][0])
        pz = placement.parse_model_heartbeat(st["models"][1])
        self.assertEqual({pk["model"], pz["model"]}, {"qwen", "zimage"})
        self.assertEqual({pk["group_id"], pz["group_id"]}, {gid})
        now = st["updated"]
        self.assertIsNotNone(placement.selectable_model_heartbeat(
            st["models"][0], now, now))
        self.assertIsNotNone(placement.selectable_model_heartbeat(
            st["models"][1], now, now))
        cq = imagehub._cluster_placement_candidates(
            self.DOMAIN, "qwen", now=now)
        cz = imagehub._cluster_placement_candidates(
            self.DOMAIN, "zimage", now=now)
        self.assertEqual([c["server_id"] for c in cq], ["srv-a"])
        self.assertEqual([c["server_id"] for c in cz], ["srv-a"])
        qa = cq[0]
        self.assertEqual((qa["group_id"], qa["workers"]), (gid, 2))
        self.assertEqual((cz[0]["group_id"], cz[0]["workers"], cz[0]["mem"]),
                         (gid, 3, 500))
        self.assertEqual(qa["lease_shape"],
                         placement.lease_shape_for_gpus([0]))
        self.assertEqual(cz[0]["lease_shape"],
                         placement.lease_shape_for_gpus([0]))

    def test_existing_group_capacity_hot_reuse_and_unknown_fail_closed(self):
        self._set_two_servers()
        hb = self._mhb()
        self.assertEqual(self._post_models(
            "srv-a", "tok-a", models=[hb]).status_code, 200)
        now = self._status_now("srv-a")
        gid = hb["group_id"]
        # 同域级 gid + canonical lease shape 的 active 组占卡但仍有容量：
        # 可复用为热候选（不比较模型 workers/mem）。
        imagehub._cluster_leases["lease-g"] = {
            "lease_id": "lease-g", "server_id": "srv-a", "domain": "IMG",
            "group_id": gid, "gpus": {0}, "workers": 1,
            "mem_budget_mb": 0, "epoch": 1, "state": "active",
            "expires_at": now + 600, "created": now,
        }
        imagehub._cluster_lease_shapes["lease-g"] = (
            placement.lease_shape_for_gpus([0]))
        cands = imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now)
        self.assertEqual([c["server_id"] for c in cands], ["srv-a"])
        self.assertTrue(cands[0]["hot"])

        # active 租约 shape 非 canonical（旧模型级 shape/缺失）：不可复用
        # fail-closed，且租约仍占卡。
        imagehub._cluster_lease_shapes["lease-g"] = {
            "gpus": [0], "workers": 2, "mem_budget_mb": 0, "cards": 1,
            "capacity": 2, "workers_map": {"0": 2},
        }
        self.assertEqual(imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now), [])
        imagehub._cluster_lease_shapes.pop("lease-g", None)
        self.assertEqual(imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now), [])
        imagehub._cluster_lease_shapes["lease-g"] = (
            placement.lease_shape_for_gpus([0]))
        self.assertEqual(
            [c["server_id"] for c in imagehub._cluster_placement_candidates(
                self.DOMAIN, self.MODEL, now=now)], ["srv-a"])
        # 租约记录自身 workers/mem 列与 canonical shape 矛盾：候选必须拒绝，
        # 避免候选可见但后续 acquire 失败
        imagehub._cluster_leases["lease-g"]["workers"] = 2
        self.assertEqual(imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now), [])
        imagehub._cluster_leases["lease-g"]["workers"] = 1
        imagehub._cluster_leases["lease-g"]["mem_budget_mb"] = 1
        self.assertEqual(imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now), [])
        imagehub._cluster_leases["lease-g"]["mem_budget_mb"] = 0
        self.assertEqual(
            [c["server_id"] for c in imagehub._cluster_placement_candidates(
                self.DOMAIN, self.MODEL, now=now)], ["srv-a"])

        # 0.40.12：组容量已满（active>=有效 worker）仍保留为候选（立即下发到
        # 节点队列），remaining_capacity 仅作为观测值归零，不再过滤。
        self.assertEqual(self._post_models(
            "srv-a", "tok-a",
            models=[self._mhb(active=1)]).status_code, 200)
        now = self._status_now("srv-a")
        full = imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now)
        self.assertEqual([c["server_id"] for c in full], ["srv-a"])
        self.assertEqual(full[0]["remaining_capacity"], 0)
        self.assertTrue(full[0]["hot"])

        # 同域存在 unknown 租约：新放置 fail-closed
        imagehub._cluster_leases["lease-g"]["state"] = "unknown"
        self.assertEqual(self._post_models(
            "srv-a", "tok-a", models=[self._mhb()]).status_code, 200)
        now = self._status_now("srv-a")
        self.assertEqual(imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now), [])

    def test_app_candidates_feed_cycle_order_observability_and_worker_cap(self):
        # 0.40.12：候选顺序为配置顺序（srv-a -> srv-b），不再按队列压力/
        # 剩余容量排序；remaining_capacity 仅保留观测语义。
        a = self._model_server("srv-a", "tok-a", gpus=(0,), workers=2,
                               workers_map={"0": 2}, concurrency=2)
        b = self._model_server("srv-b", "tok-b", gpus=(0,), workers=2,
                               workers_map={"0": 2}, concurrency=2)
        imagehub._settings["servers"] = [a, b]
        self._publish_agent("srv-a", gpus=(0,))
        self._publish_agent("srv-b", gpus=(0,))
        hb_a = self._mhb(active=1, queue=3, workers=2)
        hb_b = self._mhb(active=1, queue=1, workers=2)
        self.assertEqual(self._post_models(
            "srv-a", "tok-a", models=[hb_a]).status_code, 200)
        self.assertEqual(self._post_models(
            "srv-b", "tok-b", models=[hb_b]).status_code, 200)
        now = max(self._status_now("srv-a"), self._status_now("srv-b"))
        for sid in ("srv-a", "srv-b"):
            imagehub._cluster_status[(sid, "IMG")]["updated"] = now
        cands = imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now)
        self.assertEqual([c["server_id"] for c in cands],
                         ["srv-a", "srv-b"])
        for c in cands:
            self.assertEqual(c["capacity"], 2)
            self.assertEqual(c["effective_workers"], 2)
            self.assertEqual(c["remaining_capacity"], 1)

        # 两组 queue/占用不同仍按固定配置顺序轮转，不按剩余容量动态改序
        a = self._model_server("srv-a", "tok-a", gpus=(0,), workers=1,
                               workers_map={"0": 1}, concurrency=1)
        b = self._model_server("srv-b", "tok-b", gpus=(0,), workers=2,
                               workers_map={"0": 2}, concurrency=2)
        imagehub._settings["servers"] = [a, b]
        self._publish_agent("srv-a", gpus=(0,))
        self._publish_agent("srv-b", gpus=(0,))
        self.assertEqual(self._post_models(
            "srv-a", "tok-a",
            models=[self._mhb(active=0, queue=1, workers=1)]).status_code,
            200)
        self.assertEqual(self._post_models(
            "srv-b", "tok-b",
            models=[self._mhb(active=0, queue=2, workers=2)]).status_code,
            200)
        now = max(self._status_now("srv-a"), self._status_now("srv-b"))
        for sid in ("srv-a", "srv-b"):
            imagehub._cluster_status[(sid, "IMG")]["updated"] = now
        cands = imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now)
        self.assertEqual([c["server_id"] for c in cands],
                         ["srv-a", "srv-b"])
        by = {c["server_id"]: c for c in cands}
        self.assertEqual(by["srv-a"]["remaining_capacity"], 1)
        self.assertEqual(by["srv-b"]["remaining_capacity"], 2)

        # 心跳 workers 超过配置容量时：effective_workers 夹到 min(capacity, workers)
        self.assertEqual(self._post_models(
            "srv-b", "tok-b", models=[]).status_code, 200)
        self.assertEqual(self._post_models(
            "srv-a", "tok-a",
            models=[self._mhb(active=0, queue=0, workers=5)]).status_code,
            200)
        now = self._status_now("srv-a")
        cands = imagehub._cluster_placement_candidates(
            self.DOMAIN, self.MODEL, now=now)
        self.assertEqual([c["server_id"] for c in cands], ["srv-a"])
        self.assertEqual(cands[0]["capacity"], 1)
        self.assertEqual(cands[0]["workers"], 5)
        self.assertEqual(cands[0]["effective_workers"], 1)
        self.assertEqual(cands[0]["remaining_capacity"], 1)

    def test_snapshot_copies_model_heartbeats_and_constants_match_design(self):
        self.assertEqual(placement.HEARTBEAT_INTERVAL_S, 5.0)
        self.assertEqual(placement.HEARTBEAT_TTL_S, 15.0)
        self.assertEqual(placement.HEARTBEAT_FUTURE_TOLERANCE_S, 5.0)
        # 节点心跳节拍统一来源于 placement 常量，避免两处漂移
        self.assertIs(imagehub._CLUSTER_HB_INTERVAL_S,
                      placement.HEARTBEAT_INTERVAL_S)
        self.assertIs(imagehub._CLUSTER_HB_CYCLE_BUDGET_S,
                      placement.HEARTBEAT_INTERVAL_S)
        self._set_two_servers()
        hb = self._mhb()
        self.assertEqual(self._post_models(
            "srv-a", "tok-a", models=[hb]).status_code, 200)
        snap = imagehub._cluster_observation_snapshot()
        domain = [d for d in snap["domains"] if d["server_id"] == "srv-a"][0]
        self.assertEqual(len(domain["models"]), 1)
        self.assertEqual(domain["models"][0]["model"], self.MODEL)
        # 快照副本隔离：修改快照不污染内存心跳
        domain["models"][0]["active"] = 99
        self.assertEqual(
            imagehub._cluster_status[("srv-a", "IMG")]["models"][0]["active"],
            0)


class ClusterTtsQueueAggregateTests(unittest.TestCase):
    def test_center_aggregates_all_tts_nodes_with_unique_server_keys(self):
        srv70 = _server("srv-70", "tok-70")
        srv71 = _server("srv-71", "tok-71")
        g0 = "indextts2@group:grp-gpu0"
        g1 = "indextts2@group:grp-gpu1"
        payloads = {
            "srv-70": {"tts_queue": {
                "hot": "indextts2", "loading_total": 1,
                "loading": {"indextts2": 1},
                "targets": {
                    g0: {"active": 2, "waiting": 3, "concurrency": 2,
                         "oldest_wait_s": 1.5},
                    g1: {"active": 2, "waiting": 4, "concurrency": 2,
                         "oldest_wait_s": 2.0},
                }}},
            "srv-71": {"tts_queue": {
                "hot": "indextts2", "loading_total": 0, "loading": {},
                "targets": {
                    g0: {"active": 2, "waiting": 4, "concurrency": 2,
                         "oldest_wait_s": 3.0},
                }}},
        }
        with mock.patch.object(
                imagehub, "_cluster_server_entries",
                return_value=[("srv-70", srv70), ("srv-71", srv71)]), \
                mock.patch.object(
                    imagehub, "_forward_local_excluded", return_value=False), \
                mock.patch.object(
                    imagehub, "_cluster_domain_cfg_enabled",
                    return_value=True), \
                mock.patch.object(
                    imagehub, "_cluster_candidate_agent_ready",
                    return_value=(True, True)), \
                mock.patch.object(
                    imagehub, "_node_status_via_agent",
                    side_effect=lambda sid, *a, **k: payloads.get(sid)):
            agg = imagehub._cluster_tts_queue_snapshot()
        self.assertIsInstance(agg, dict)
        self.assertEqual(set(agg["targets"]), {
            g0 + "@srv-70", g1 + "@srv-70", g0 + "@srv-71"})
        self.assertEqual(
            sum(v["active"] for v in agg["targets"].values()), 6)
        self.assertEqual(
            sum(v["waiting"] for v in agg["targets"].values()), 11)
        self.assertEqual(agg["hot"], "indextts2")
        self.assertEqual(agg["current"], "indextts2")
        self.assertEqual(agg["loading_total"], 1)
        self.assertEqual(agg["loading"], {"indextts2": 1})

    def test_center_aggregate_skips_unreachable_but_keeps_available(self):
        srv70 = _server("srv-70", "tok-70")
        srv71 = _server("srv-71", "tok-71")
        good = {"tts_queue": {
            "hot": "indextts2", "loading_total": 0, "limit": 300,
            "targets": {"indextts2@group:g": {
                "active": 1, "waiting": 2, "concurrency": 2,
                "oldest_wait_s": 1.0}}}}
        with mock.patch.object(
                imagehub, "_cluster_server_entries",
                return_value=[("srv-70", srv70), ("srv-71", srv71)]), \
                mock.patch.object(
                    imagehub, "_forward_local_excluded", return_value=False), \
                mock.patch.object(
                    imagehub, "_cluster_domain_cfg_enabled",
                    return_value=True), \
                mock.patch.object(
                    imagehub, "_cluster_candidate_agent_ready",
                    return_value=(True, True)), \
                mock.patch.object(
                    imagehub, "_node_status_via_agent",
                    side_effect=lambda sid, *a, **k:
                    good if sid == "srv-70" else None):
            agg = imagehub._cluster_tts_queue_snapshot()
        self.assertIsNotNone(agg)
        self.assertEqual(list(agg["targets"]), ["indextts2@group:g@srv-70"])
        self.assertEqual(agg["limit"], 300)
        # 全部不可达 -> None
        with mock.patch.object(
                imagehub, "_cluster_server_entries",
                return_value=[("srv-70", srv70)]), \
                mock.patch.object(
                    imagehub, "_forward_local_excluded", return_value=False), \
                mock.patch.object(
                    imagehub, "_cluster_domain_cfg_enabled",
                    return_value=True), \
                mock.patch.object(
                    imagehub, "_cluster_candidate_agent_ready",
                    return_value=(True, True)), \
                mock.patch.object(
                    imagehub, "_node_status_via_agent", return_value=None):
            self.assertIsNone(imagehub._cluster_tts_queue_snapshot())

    def test_center_aggregate_filters_disabled_offline_and_bad_types(self):
        srv70 = _server("srv-70", "tok-70")
        srv71 = _server("srv-71", "tok-71")
        srv72 = _server("srv-72", "tok-72")
        bad_good_payload = {"tts_queue": {
            "hot": "indextts2", "loading_total": True,
            "loading": {"indextts2": -1, "other": True},
            "limit": True,
            "targets": {
                "indextts2@group:good": {
                    "active": 2, "waiting": 1, "concurrency": 2,
                    "oldest_wait_s": 1.5},
                "indextts2@group:bool": {
                    "active": True, "waiting": 0, "concurrency": 2,
                    "oldest_wait_s": 0.0},
                "indextts2@group:nan": {
                    "active": 1, "waiting": 0, "concurrency": 2,
                    "oldest_wait_s": "nan"},
                "indextts2@group:inf": {
                    "active": 1, "waiting": 0, "concurrency": 2,
                    "oldest_wait_s": float("inf")},
                "indextts2@group:huge": {
                    "active": 1, "waiting": 0, "concurrency": 2,
                    "oldest_wait_s": 10 ** 400},
            }}}
        with mock.patch.object(
                imagehub, "_cluster_server_entries",
                return_value=[("srv-70", srv70), ("srv-71", srv71),
                              ("srv-72", srv72)]), \
                mock.patch.object(
                    imagehub, "_forward_local_excluded", return_value=False), \
                mock.patch.object(
                    imagehub, "_cluster_domain_cfg_enabled",
                    side_effect=lambda s, d: s.get("id") == "srv-70"), \
                mock.patch.object(
                    imagehub, "_cluster_candidate_agent_ready",
                    side_effect=lambda sid, s: (sid == "srv-70", True)), \
                mock.patch.object(
                    imagehub, "_node_status_via_agent",
                    side_effect=lambda sid, *a, **k:
                    bad_good_payload if sid == "srv-70" else bad_good_payload):
            agg = imagehub._cluster_tts_queue_snapshot()
        self.assertEqual(list(agg["targets"]),
                         ["indextts2@group:good@srv-70"])
        self.assertEqual(agg["targets"]["indextts2@group:good@srv-70"],
                         {"active": 2, "waiting": 1, "concurrency": 2,
                          "oldest_wait_s": 1.5})
        self.assertEqual(agg["waiting"], 1)
        self.assertEqual(agg["loading_total"], 0)
        self.assertEqual(agg["loading"], {})
        self.assertIsNone(agg["limit"])

    def test_node_status_via_agent_url_and_token_header(self):
        captured = {}
        class _Resp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def read(self):
                return json.dumps({"tts_queue": {"targets": {}}}).encode()
        def fake_open(req, timeout=None):
            captured["url"] = req.full_url
            captured["headers"] = dict(req.header_items())
            captured["timeout"] = timeout
            return _Resp()
        srv = _server("srv-70", "tok-70")
        with mock.patch.object(imagehub, "_agent_host", return_value="192.168.0.70"), \
                mock.patch.object(imagehub, "_agent_port", return_value=5578), \
                mock.patch.object(imagehub, "_agent_plain_tokens",
                                  return_value={"srv-70": "secret-tok"}), \
                mock.patch.object(imagehub, "_AGENT_OPENER") as op:
            op.open.side_effect = fake_open
            data = imagehub._node_status_via_agent("srv-70", srv, timeout=1.5)
        self.assertEqual(data, {"tts_queue": {"targets": {}}})
        self.assertEqual(captured["url"],
                         "http://192.168.0.70:5578/agent/proxy/5569/api/status")
        self.assertEqual(captured["headers"].get("X-agent-token"),
                         "secret-tok")
        self.assertEqual(captured["timeout"], 1.5)

    def test_api_status_uses_cluster_aggregate_on_center(self):
        agg = {"current": "indextts2", "hot": "indextts2",
               "waiting": 4, "limit": 500,
               "targets": {"indextts2@group:g@src-70": {
                   "active": 2, "waiting": 4, "concurrency": 2,
                   "oldest_wait_s": 1.0}},
               "loading": {}, "loading_total": 0}
        with mock.patch.object(imagehub, "APP_ROLE", "center"), \
                mock.patch.object(
                    imagehub, "_cluster_tts_queue_snapshot",
                    return_value=agg), \
                mock.patch.object(
                    imagehub, "_gateway_queue_snapshot",
                    side_effect=AssertionError("center must aggregate")), \
                mock.patch.object(
                    imagehub, "_image_gpu_report", return_value=[]), \
                mock.patch.object(
                    imagehub, "_domain_state", return_value={}):
            res = asyncio.run(imagehub.api_status())
        self.assertEqual(res.get("tts_queue"), agg)

    def test_api_status_detail_uses_cluster_aggregate_on_center(self):
        agg = {"current": "indextts2", "hot": "indextts2",
               "waiting": 4, "limit": 500,
               "targets": {"indextts2@group:g@srv-70": {
                   "active": 2, "waiting": 4, "concurrency": 2,
                   "oldest_wait_s": 1.0}},
               "loading": {}, "loading_total": 0}
        with mock.patch.object(imagehub, "APP_ROLE", "center"), \
                mock.patch.object(
                    imagehub, "_cluster_tts_queue_snapshot",
                    return_value=agg), \
                mock.patch.object(
                    imagehub, "_gateway_queue_snapshot",
                    side_effect=AssertionError("center must aggregate")), \
                mock.patch.object(
                    imagehub, "_jobs_stats",
                    return_value={"done": 0, "interrupted": 0,
                                  "images": 0, "total": 0}), \
                mock.patch.object(imagehub, "api_gpu", return_value=[]):
            res = imagehub.api_status_detail()
        self.assertEqual(res.get("tts_queue"), agg)
        self.assertEqual(res["tts"]["running"], 2)
        self.assertEqual(res["tts"]["waiting"], 4)

    def test_merge_cluster_tts_status_preserves_node_fields_and_overrides_tts(self):
        agg = {"current": "indextts2", "hot": "indextts2",
               "waiting": 4, "limit": 1000,
               "targets": {"indextts2@group:g@srv-70": {
                   "active": 2, "waiting": 4, "concurrency": 2,
                   "oldest_wait_s": 1.0}},
               "loading": {}, "loading_total": 0}
        payload = {"loaded": "qwen", "queue": {"waiting": 1},
                   "domains": {"IMG": "ready", "TTS": "stopped"},
                   "tts_queue": {"hot": None, "targets": {}}}
        out = imagehub._merge_cluster_tts_status(payload, agg, detail=False)
        self.assertIs(out, payload)
        self.assertEqual(out["loaded"], "qwen")
        self.assertEqual(out["queue"], {"waiting": 1})
        self.assertEqual(out["tts_queue"], agg)
        self.assertEqual(out["domains"], {"IMG": "ready", "TTS": "busy"})
        detail = {"loaded": "qwen", "tts": {"hot": None, "loading": 0},
                  "tts_queue": None}
        out2 = imagehub._merge_cluster_tts_status(detail, agg, detail=True)
        self.assertEqual(out2["tts_queue"], agg)
        self.assertEqual(out2["tts"],
                         {"hot": "indextts2", "loading": 0,
                          "running": 2, "waiting": 4})
        # 聚合不可达(None)时不伪造域状态
        out3 = imagehub._merge_cluster_tts_status(
            {"domains": {"TTS": "busy"}, "tts_queue": {"x": 1}}, None)
        self.assertIsNone(out3["tts_queue"])
        self.assertEqual(out3["domains"]["TTS"], "busy")

    def test_api_status_node_role_uses_local_gateway_snapshot(self):
        local = {"current": "indextts2", "hot": "indextts2",
                 "waiting": 1, "limit": 500,
                 "targets": {"indextts2@group:g": {
                     "active": 2, "waiting": 1, "concurrency": 2,
                     "oldest_wait_s": 1.0}},
                 "loading": {}, "loading_total": 0}
        with mock.patch.object(imagehub, "APP_ROLE", "node"), \
                mock.patch.object(
                    imagehub, "_gateway_queue_snapshot",
                    return_value=local), \
                mock.patch.object(
                    imagehub, "_cluster_tts_queue_snapshot",
                    side_effect=AssertionError("node must use local")), \
                mock.patch.object(
                    imagehub, "_image_gpu_report", return_value=[]), \
                mock.patch.object(
                    imagehub, "_domain_state", return_value={}):
            res = asyncio.run(imagehub.api_status())
        self.assertEqual(res.get("tts_queue"), local)


class ClusterControlQueueAggregateTests(unittest.TestCase):
    """OCR/PADDLEOCR 队列摘要：仅用新鲜域心跳按域级计数聚合，避免模型行重复计数。"""

    def setUp(self):
        self._old_status = copy.deepcopy(imagehub._cluster_status)
        imagehub._cluster_status.clear()

    def tearDown(self):
        imagehub._cluster_status.clear()
        imagehub._cluster_status.update(self._old_status)

    @staticmethod
    def _mh(model="mineru", group_id=None, active=0, queue=0, workers=2):
        return {
            "model": model,
            "group_id": group_id or ("grp-" + "a" * 40),
            "active": active, "queue": queue, "oldest_wait_s": 0.0,
            "workers": workers, "available": True, "loaded": False,
            "actual_gpus": [], "placement_adopt": 1, "center_placement": 1,
        }

    def _put(self, sid, dom, *, updated, active_jobs=0, queue_depth=0,
             oldest_wait_s=0.0, models=None):
        imagehub._cluster_status[(sid, dom)] = {
            "server_id": sid, "domain": dom, "lease_id": "", "epoch": 0,
            "active_jobs": active_jobs, "queue_depth": queue_depth,
            "oldest_wait_s": oldest_wait_s,
            "loaded": "[]", "gpu_usage": "{}",
            "models": models if models is not None else [self._mh()],
            "updated": updated,
        }

    def test_aggregates_domain_totals_without_model_row_double_count(self):
        now = 1000.0
        g1 = "grp-" + "1" * 40
        g2 = "grp-" + "2" * 40
        self._put(
            "srv-70", "OCR", updated=now, active_jobs=2, queue_depth=3,
            oldest_wait_s=1.5,
            models=[self._mh("mineru", g1, active=2, queue=3, workers=2),
                    self._mh("mineru", g2, active=2, queue=3, workers=2)])
        self._put(
            "srv-d314847b", "OCR", updated=now, active_jobs=1,
            queue_depth=4, oldest_wait_s=2.0,
            models=[self._mh("mineru", g1, active=1, queue=4, workers=2)])
        self._put(
            "srv-70", "PADDLEOCR", updated=now, active_jobs=5,
            queue_depth=6, oldest_wait_s=0.5,
            models=[self._mh("vl", g1, workers=1),
                    self._mh("v6", g1, workers=1),
                    self._mh("vl", g2, workers=1),
                    self._mh("v6", g2, workers=1)])
        self._put(
            "srv-d314847b", "PADDLEOCR", updated=now, active_jobs=0,
            queue_depth=2, oldest_wait_s=None,
            models=[self._mh("vl", g1, workers=1),
                    self._mh("v6", g1, workers=1)])
        out = imagehub._cluster_ocr_paddle_queue_snapshot(now=now)
        self.assertEqual(out["ocr_queue"], {
            "active": 3, "waiting": 7, "oldest_wait_s": 2.0,
            "servers": {
                "srv-70": {"active": 2, "waiting": 3,
                           "oldest_wait_s": 1.5},
                "srv-d314847b": {"active": 1, "waiting": 4,
                                 "oldest_wait_s": 2.0},
            },
        })
        self.assertEqual(out["paddleocr_queue"], {
            "active": 5, "waiting": 8, "oldest_wait_s": None,
            "servers": {
                "srv-70": {"active": 5, "waiting": 6,
                           "oldest_wait_s": 0.5},
                "srv-d314847b": {"active": 0, "waiting": 2,
                                 "oldest_wait_s": None},
            },
        })

    def test_oldest_wait_ignores_idle_rows_and_reports_zero_when_no_waiting(self):
        now = 1000.0
        # 空闲节点的残留较大 oldest 不应污染排队节点最大值
        self._put("srv-idle", "OCR", updated=now, active_jobs=0,
                  queue_depth=0, oldest_wait_s=999.0)
        self._put("srv-busy", "OCR", updated=now, active_jobs=1,
                  queue_depth=2, oldest_wait_s=1.5)
        # 全部无等待 -> 0.0；单节点混入非法/合法模型时合法模型即可
        models = [{"model": "mineru"}, self._mh("mineru")]
        self._put("srv-zero", "PADDLEOCR", updated=now, active_jobs=0,
                  queue_depth=0, oldest_wait_s=None, models=models)
        out = imagehub._cluster_ocr_paddle_queue_snapshot(now=now)
        self.assertEqual(out["ocr_queue"]["oldest_wait_s"], 1.5)
        self.assertEqual(out["paddleocr_queue"], {
            "active": 0, "waiting": 0, "oldest_wait_s": 0.0,
            "servers": {"srv-zero": {"active": 0, "waiting": 0,
                                     "oldest_wait_s": None}},
        })

    def test_fresh_ttl_boundary_accepts_minus_15_plus_5_and_skips_outside(self):
        now = 1000.0
        self._put("srv-stale", "OCR", updated=now - 15.01,
                  active_jobs=9, queue_depth=9)
        self._put("srv-future", "OCR", updated=now + 5.01,
                  active_jobs=9, queue_depth=9)
        self._put("srv-edge-old", "PADDLEOCR", updated=now - 15.0,
                  active_jobs=1, queue_depth=1, oldest_wait_s=0.0)
        self._put("srv-edge-new", "PADDLEOCR", updated=now + 5.0,
                  active_jobs=2, queue_depth=0, oldest_wait_s=0.0)
        out = imagehub._cluster_ocr_paddle_queue_snapshot(now=now)
        self.assertIsNone(out["ocr_queue"])
        self.assertEqual(out["paddleocr_queue"], {
            "active": 3, "waiting": 1, "oldest_wait_s": 0.0,
            "servers": {
                "srv-edge-old": {"active": 1, "waiting": 1,
                                 "oldest_wait_s": 0.0},
                "srv-edge-new": {"active": 2, "waiting": 0,
                                 "oldest_wait_s": 0.0},
            },
        })

    def test_skips_empty_models_bad_models_and_invalid_counts(self):
        now = 1000.0
        # 旧 BFF 空 models 心跳：不可伪造 0/活跃队列
        self._put("srv-empty", "OCR", updated=now, active_jobs=7,
                  queue_depth=8, models=[])
        self._put("srv-bad-model", "OCR", updated=now, active_jobs=6,
                  queue_depth=6, models=[{"model": "mineru"}])
        self._put("srv-bool", "OCR", updated=now, active_jobs=True,
                  queue_depth=1)
        self._put("srv-neg", "PADDLEOCR", updated=now, active_jobs=1,
                  queue_depth=-1)
        self._put("srv-nan", "PADDLEOCR", updated=now, active_jobs=1,
                  queue_depth=1, oldest_wait_s=float("nan"))
        self._put("srv-huge", "PADDLEOCR", updated=now, active_jobs=1,
                  queue_depth=1, oldest_wait_s=10 ** 400)
        out = imagehub._cluster_ocr_paddle_queue_snapshot(now=now)
        self.assertIsNone(out["ocr_queue"])
        self.assertIsNone(out["paddleocr_queue"])

    def test_api_status_center_includes_ocr_and_paddle_queue_summaries(self):
        oq = {"ocr_queue": {
            "active": 3, "waiting": 7, "oldest_wait_s": 2.0,
            "servers": {"srv-70": {"active": 2, "waiting": 3,
                                   "oldest_wait_s": 1.5}}},
              "paddleocr_queue": {
            "active": 5, "waiting": 8, "oldest_wait_s": 0.5,
            "servers": {"srv-70": {"active": 5, "waiting": 6,
                                   "oldest_wait_s": 0.5}}}}
        leases = [{
            "lease_id": "lease-a", "server_id": "srv-70",
            "label": "AI.01", "host": "192.168.0.70", "domain": "TTS",
            "gpus": [0], "workers": 2, "group_id": "grp-" + "1" * 40,
            "epoch": 1, "expires_at": 0.0}]
        with mock.patch.object(imagehub, "APP_ROLE", "center"), \
                mock.patch.object(
                    imagehub, "_cluster_tts_queue_snapshot",
                    return_value=None), \
                mock.patch.object(
                    imagehub, "_cluster_ocr_paddle_queue_snapshot",
                    return_value=oq) as snap, \
                mock.patch.object(
                    imagehub, "_cluster_active_lease_snapshot",
                    return_value=leases) as lsnap, \
                mock.patch.object(
                    imagehub, "_gateway_queue_snapshot",
                    side_effect=AssertionError("center must aggregate")), \
                mock.patch.object(
                    imagehub, "_image_gpu_report", return_value=[]), \
                mock.patch.object(
                    imagehub, "_domain_state", return_value={}):
            class _Authed:
                session = {"user": {"id": "1", "username": "alice",
                                    "is_admin": False}}
            res = asyncio.run(imagehub.api_status(_Authed()))
            anon = asyncio.run(imagehub.api_status(None))
        self.assertEqual(snap.call_count, 2)
        lsnap.assert_called_once_with()
        self.assertEqual(res.get("ocr_queue"), oq["ocr_queue"])
        self.assertEqual(res.get("paddleocr_queue"), oq["paddleocr_queue"])
        self.assertEqual(res.get("leases"), leases)
        # 未认证调用不得泄露节点/租约拓扑
        self.assertNotIn("leases", anon)
        self.assertEqual(anon.get("ocr_queue"), oq["ocr_queue"])


class ClusterActiveLeaseSnapshotTests(unittest.TestCase):
    def setUp(self):
        self._old_leases = copy.deepcopy(imagehub._cluster_leases)
        imagehub._cluster_leases.clear()

    def tearDown(self):
        imagehub._cluster_leases.clear()
        imagehub._cluster_leases.update(self._old_leases)

    def test_active_lease_locations_sorted_with_server_metadata(self):
        gid = "grp-" + "a" * 40
        imagehub._cluster_leases["lease-b"] = {
            "lease_id": "lease-b", "server_id": "srv-d314847b",
            "domain": "TTS", "gpus": [0], "workers": 2,
            "group_id": gid, "epoch": 3, "state": "active",
            "expires_at": 0.0}
        imagehub._cluster_leases["lease-a"] = {
            "lease_id": "lease-a", "server_id": "srv-70",
            "domain": "TTS", "gpus": {1, 0}, "workers": 4,
            "group_id": gid, "epoch": 7, "state": "active",
            "expires_at": 123.5}
        imagehub._cluster_leases["lease-rel"] = {
            "lease_id": "lease-rel", "server_id": "srv-70",
            "domain": "IMG", "gpus": [0], "state": "released"}
        imagehub._cluster_leases["lease-unknown"] = {
            "lease_id": "lease-unknown", "server_id": "srv-70",
            "domain": "VID", "gpus": [1], "state": "unknown"}
        servers = [
            {"id": "srv-70", "label": "AI.01", "address": "192.168.0.70"},
            {"id": "srv-d314847b", "label": "AI.02",
             "address": "192.168.0.71:5569"},
        ]
        with mock.patch.object(imagehub, "_servers_cfg",
                               return_value=servers):
            out = imagehub._cluster_active_lease_snapshot()
        self.assertEqual([x["lease_id"] for x in out],
                         ["lease-a", "lease-b"])
        self.assertEqual(out[0], {
            "lease_id": "lease-a", "server_id": "srv-70",
            "label": "AI.01", "host": "192.168.0.70", "domain": "TTS",
            "gpus": [0, 1], "workers": 4, "group_id": gid,
            "epoch": 7, "expires_at": 123.5})
        self.assertEqual(out[1]["label"], "AI.02")
        self.assertEqual(out[1]["host"], "192.168.0.71")
        self.assertEqual(out[1]["gpus"], [0])


if __name__ == "__main__":
    unittest.main()
