"""0.39.83 Task 4：全局对象注册、定位与权限。

边界说明（必须如实保留）：
- placement 运行时由 Task 6 实现；本测试仅 mock `app._cluster_object_resolve_placement`
  这个明确 seam，鉴权、节点令牌映射、SQLite/DB、对象核心与权限全部真实执行。
- 不连接任何生产 openGauss/SQLite；每个用例使用临时目录 SQLite 并清空 PG 环境。
- openGauss 兼容性用 SQL 形态/迁移语句测试验证（临时假连接记录 SQL），不冒充真实
  openGauss 端到端运行；删除记录测试验证的是中心侧“节点已确认删除后再删索引”核心。
"""
import base64
import copy
import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest
import uuid
from unittest import mock

from fastapi import HTTPException
from fastapi.testclient import TestClient
from itsdangerous import TimestampSigner

import app as imagehub  # noqa: E402
import cluster_objects  # noqa: E402
import placement  # noqa: E402


ADMIN_TOKEN_ENV = "IMAGEHUB_ADMIN_TOKEN"


def _server(sid, token, enabled=True):
    return {
        "id": sid, "label": sid, "address": "192.168.0.99",
        "enabled": enabled, "drain": False, "domains": {},
        "agent_token_hash": imagehub._agent_hash(token),
        "reserved_gpus": [],
    }


def _obj_id(uid):
    return "obj_" + uid.hex


SESSION_COOKIE = "imagehub_session"


def _session_cookie(user):
    data = base64.b64encode(json.dumps({"user": user}).encode("utf-8"))
    return TimestampSigner(str(imagehub.SESSION_SECRET)).sign(data).decode()


class _TempDBTestCase(unittest.TestCase):
    PG_ENV = ("IMAGEHUB_PG_HOST", "IMAGEHUB_PG_PORT", "IMAGEHUB_PG_USER",
              "IMAGEHUB_PG_PASSWORD", "IMAGEHUB_PG_DB", "IMAGEHUB_PG_SCHEMA",
              "IMAGEHUB_PG_DSN")

    def setUp(self):
        self._old_db_path = imagehub.DB_PATH
        self._old_schema_ready = imagehub._schema_ready
        self._old_obj_schema_key = imagehub._CLUSTER_OBJECTS_SCHEMA_KEY
        self._old_settings = copy.deepcopy(imagehub._settings)
        self._old_admin_token = os.environ.get(ADMIN_TOKEN_ENV)
        self._old_pg_env = {k: os.environ.get(k) for k in self.PG_ENV}
        for key in self.PG_ENV:
            os.environ.pop(key, None)
        self._tmpdir = tempfile.TemporaryDirectory(
            prefix="imagehub-cluster-objects-case-")
        imagehub.DB_PATH = os.path.join(self._tmpdir.name, "imagehub.db")
        imagehub._schema_ready = False
        imagehub._CLUSTER_OBJECTS_SCHEMA_KEY = None
        imagehub._settings.clear()
        imagehub._settings.update({
            "servers": [
                _server("srv-a", "tok-a"),
                _server("srv-b", "tok-b"),
                _server("srv-off", "tok-off", enabled=False),
            ],
            "local_domains": {},
            "img_models": {},
            "tts_models": {},
            "asr_models": {},
            "local_agent_token_hash": imagehub._agent_hash("tok-local"),
        })
        os.environ[ADMIN_TOKEN_ENV] = "test-admin-token"
        self.assertFalse(imagehub._pg_enabled())
        self.assertTrue(self._db_path_isolated())
        self.client = TestClient(imagehub.app)
        self._resolve_p = None
        self._resolver_patcher = None

    def tearDown(self):
        if self._resolver_patcher is not None:
            self._resolver_patcher.stop()
        imagehub._CLUSTER_OBJECTS_SCHEMA_KEY = self._old_obj_schema_key
        imagehub._schema_ready = self._old_schema_ready
        imagehub.DB_PATH = self._old_db_path
        imagehub._settings.clear()
        imagehub._settings.update(self._old_settings)
        if self._old_admin_token is None:
            os.environ.pop(ADMIN_TOKEN_ENV, None)
        else:
            os.environ[ADMIN_TOKEN_ENV] = self._old_admin_token
        for key, value in self._old_pg_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._tmpdir.cleanup()

    def _db_path_isolated(self):
        root = os.path.realpath(self._tmpdir.name) + os.sep
        return os.path.realpath(imagehub.DB_PATH).startswith(root)

    def _install_placements(self, mapping):
        if self._resolver_patcher is not None:
            self._resolver_patcher.stop()

        def fake(placement_id, server_id):
            p = mapping.get(placement_id)
            if not isinstance(p, dict):
                raise HTTPException(410, "placement 不存在或已过期")
            return copy.deepcopy(p)

        self._resolver_patcher = mock.patch.object(
            imagehub, "_cluster_object_resolve_placement", side_effect=fake)
        self._resolver_patcher.start()

    def _register(self, token, placement_id, objects, extra=None):
        body = {"placement_id": placement_id, "objects": objects}
        if extra:
            body.update(extra)
        return self.client.post(
            "/api/cluster/objects/register", json=body,
            headers={"X-Agent-Token": token})

    def _report(self, token, objects, extra=None):
        body = {"objects": objects}
        if extra:
            body.update(extra)
        return self.client.post(
            "/api/cluster/objects/report", json=body,
            headers={"X-Agent-Token": token})

    def _ensure_object_schema(self):
        conn = imagehub.db()
        try:
            imagehub._cluster_objects_ensure_schema(conn)
            conn.commit()
        finally:
            conn.close()

    def _insert_legacy(self, object_id, server_id="srv-a", domain="OCR",
                       kind="task", local_id="legacy", local_path=None,
                       owner=None, status="done", created_at=100.0):
        self._ensure_object_schema()
        conn = imagehub.db()
        try:
            conn.execute(
                "INSERT INTO cluster_objects(object_id,server_id,domain,kind,"
                "local_id,local_path,owner,status,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (object_id, server_id, domain, kind, local_id, local_path,
                 owner, status, created_at, created_at))
            conn.commit()
        finally:
            conn.close()

    def _seed_api_keys(self, entries):
        """entries: [(name, plain_key, role)]; 只写临时库。"""
        conn = imagehub.db()
        try:
            for name, key, role in entries:
                conn.execute(
                    "INSERT INTO api_keys(name,key_hash,role,enabled,created) "
                    "VALUES(?,?,?,?,?)",
                    (name, imagehub._hash_key(key), role, 1, time.time()))
            conn.commit()
        finally:
            conn.close()

    def _owner_of(self, key):
        return "key:" + imagehub._hash_key(key)

    def _count_objects(self):
        self._ensure_object_schema()
        conn = imagehub.db()
        try:
            row = conn.execute(
                "SELECT COUNT(*) FROM cluster_objects").fetchone()
            return int(row[0])
        finally:
            conn.close()


class ObjectRegistrationTests(_TempDBTestCase):
    def setUp(self):
        super().setUp()
        self._install_placements({
            "plc_a": {"server_id": "srv-a", "domain": "OCR",
                      "owner": "user:alice"},
            "plc_b": {"server_id": "srv-b", "domain": "OCR",
                      "owner": "user:alice"},
            "plc_a_bob": {"server_id": "srv-a", "domain": "OCR",
                          "owner": "user:bob"},
            "plc_pa": {"server_id": "srv-a", "domain": "PADDLEOCR",
                       "owner": "user:alice"},
        })

    def test_different_nodes_same_local_id_no_conflict_and_idempotent(self):
        r1 = self._register("tok-a", "plc_a", [{
            "kind": "task", "local_id": "same-1",
            "local_path": "/api/task/same-1", "status": "queued",
            "created_at": 1000.0,
        }])
        self.assertEqual(r1.status_code, 200, r1.text)
        o1 = r1.json()["objects"][0]
        self.assertRegex(o1["object_id"], r"^obj_[0-9a-f]{32}$")
        self.assertEqual(o1["kind"], "task")
        self.assertEqual(o1["local_id"], "same-1")
        self.assertEqual(
            o1["url"], f"/ocr/mineru/api/task/{o1['object_id']}")

        r2 = self._register("tok-b", "plc_b", [{
            "kind": "task", "local_id": "same-1",
            "local_path": "/api/task/same-1", "status": "queued",
            "created_at": 1000.0,
        }])
        self.assertEqual(r2.status_code, 200, r2.text)
        o2 = r2.json()["objects"][0]
        self.assertNotEqual(o1["object_id"], o2["object_id"])
        self.assertEqual(
            o2["url"], f"/ocr/mineru/api/task/{o2['object_id']}")

        # 同节点重复注册幂等：同一全局 ID，不新增行
        r3 = self._register("tok-a", "plc_a", [{
            "kind": "task", "local_id": "same-1",
            "local_path": "/api/task/same-1", "status": "queued",
            "created_at": 1000.0,
        }])
        self.assertEqual(r3.status_code, 200, r3.text)
        self.assertEqual(r3.json()["objects"][0]["object_id"],
                         o1["object_id"])
        self.assertEqual(self._count_objects(), 2)

    def test_owner_mismatch_on_same_local_key_is_409(self):
        r1 = self._register("tok-a", "plc_a", [{
            "kind": "task", "local_id": "owned-1",
            "local_path": "/api/task/owned-1",
        }])
        self.assertEqual(r1.status_code, 200, r1.text)
        r2 = self._register("tok-a", "plc_a_bob", [{
            "kind": "task", "local_id": "owned-1",
            "local_path": "/api/task/owned-1",
        }])
        self.assertEqual(r2.status_code, 409, r2.text)
        self.assertEqual(self._count_objects(), 1)

    def test_global_id_collision_409_and_batch_rolls_back(self):
        r1 = self._register("tok-a", "plc_a", [{
            "kind": "task", "local_id": "first",
            "local_path": "/api/task/first",
        }])
        self.assertEqual(r1.status_code, 200, r1.text)
        first_id = r1.json()["objects"][0]["object_id"]

        # 使用既有 id_factory seam（不 patch 全局 uuid）验证全局 ID 冲突
        conn = imagehub.db()
        try:
            imagehub._cluster_objects_ensure_schema(conn)
            with self.assertRaises(cluster_objects.ObjectConflict):
                cluster_objects.register_objects(
                    conn, server_id="srv-a", domain="OCR",
                    owner="user:alice",
                    objects=[{"kind": "task", "local_id": "second",
                              "local_path": "/api/task/second"}],
                    now=time.time(), id_factory=lambda: first_id)
            conn.rollback()
            # 批次内先插入后冲突必须整体回滚
            fresh = _obj_id(uuid.UUID(int=123456789))
            with self.assertRaises(cluster_objects.ObjectConflict):
                cluster_objects.register_objects(
                    conn, server_id="srv-a", domain="OCR",
                    owner="user:alice",
                    objects=[
                        {"kind": "task", "local_id": "third",
                         "local_path": "/api/task/third"},
                        {"kind": "task", "local_id": "fourth",
                         "local_path": "/api/task/fourth"},
                    ],
                    now=time.time(),
                    id_factory=iter([fresh, first_id]).__next__)
            conn.rollback()
        finally:
            conn.close()
        self.assertEqual(self._count_objects(), 1)

    def test_owner_server_domain_only_derived_from_placement_and_token(self):
        cases = [
            ("额外 owner", {"extra": {"owner": "user:mallory"}}, None),
            ("额外 server_id", {"extra": {"server_id": "srv-b"}}, None),
            ("额外 domain", {"extra": {"domain": "IMG"}}, None),
            ("对象 owner", {}, {"owner": "user:mallory"}),
            ("对象 server_id", {}, {"server_id": "srv-b"}),
            ("对象 domain", {}, {"domain": "IMG"}),
        ]
        for name, kw, obj_extra in cases:
            with self.subTest(name=name):
                obj = {"kind": "task", "local_id": "bad-" + name,
                       "local_path": "/api/task/x"}
                if obj_extra:
                    obj.update(obj_extra)
                body_kw = kw.get("extra") or {}
                r = self._register("tok-a", "plc_a", [obj],
                                   extra=body_kw or None)
                self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(self._count_objects(), 0)

        # placement 推导出的 server 与节点令牌不一致：拒绝且不落库
        self._install_placements({
            "plc_wrong": {"server_id": "srv-b", "domain": "OCR",
                          "owner": "user:alice"},
        })
        r = self._register("tok-a", "plc_wrong", [{
            "kind": "task", "local_id": "wrong-1",
            "local_path": "/api/task/wrong-1",
        }])
        self.assertEqual(r.status_code, 404, r.text)
        self.assertEqual(self._count_objects(), 0)

    def test_placement_resolver_default_is_fail_closed(self):
        if self._resolver_patcher is not None:
            self._resolver_patcher.stop()
            self._resolver_patcher = None
        r = self._register("tok-a", "plc_missing", [{
            "kind": "task", "local_id": "x",
            "local_path": "/api/task/x",
        }])
        self.assertEqual(r.status_code, 410, r.text)
        self.assertEqual(self._count_objects(), 0)

    def test_register_auth_and_strict_inputs(self):
        ok_obj = {"kind": "task", "local_id": "valid-1",
                  "local_path": "/api/task/valid-1"}
        # 坏/缺失/禁用节点令牌 401
        for headers in ({}, {"X-Agent-Token": "nope"},
                        {"X-Agent-Token": "tok-off"}):
            r = self.client.post(
                "/api/cluster/objects/register",
                json={"placement_id": "plc_a", "objects": [ok_obj]},
                headers=headers)
            self.assertEqual(r.status_code, 401, (headers, r.text))

        # 顶层与字段校验
        bad_bodies = [
            {"objects": [ok_obj]},
            {"placement_id": "", "objects": [ok_obj]},
            {"placement_id": "bad-id", "objects": [ok_obj]},
            {"placement_id": "plc_a", "objects": []},
            {"placement_id": "plc_a", "objects": [ok_obj],
             "unknown": 1},
            {"placement_id": "plc_a", "objects": "x"},
        ]
        for body in bad_bodies:
            with self.subTest(body=body):
                r = self.client.post(
                    "/api/cluster/objects/register", json=body,
                    headers={"X-Agent-Token": "tok-a"})
                self.assertEqual(r.status_code, 400, r.text)

        bad_objects = [
            {"kind": "unknown_kind", "local_id": "x"},
            {"kind": "task"},
            {"kind": "task", "local_id": ""},
            {"kind": "task", "local_id": "a/b"},
            {"kind": "task", "local_id": ".."},
            {"kind": "task", "local_id": "x\n"},
            {"kind": "task", "local_id": "x" * 257},
            {"kind": "task", "local_id": "x", "local_path": "api/task/x"},
            {"kind": "task", "local_id": "x",
             "local_path": "//evil.example/a"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/../secret"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/%2e%2e/secret"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/%252e%252e/%252e%252e/admin"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/%250d%250aX-Injected:1"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/%252f%252fevil"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/%252525252e%252525252e/admin"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/%25252e%25252e/admin"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/a//b"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task?next=%252e%252e/admin"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task?x=%250d%250a"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task?next=.."},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task?next=..&x=1"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task?a=..;b=1"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task?x=%2e%2e"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task?next=%2e%2e&x=1"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task?a=%2e%2e;b=1"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task?next=%252e%252e&x=1"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task?a=%252e%252e;b=1"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task?x=..%2fadmin"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task?x=%252e%252e%252fadmin"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task%3f"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task%3fnext%3d.."},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task%3fnext%3d..&x%3d1"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task%253f"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task%253fnext%253d.."},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task%23frag"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task%2523frag"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task%3f%23x"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task%253f%2523x"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task%3f..%2fadmin"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task%253f%252e%252e%252fadmin"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task%25253fnext%25253d.."},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task?a=%3fnext=.."},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/task?a=%253fnext%253d.."},
            {"kind": "task", "local_id": "x",
             "local_path": "/api\\secret"},
            {"kind": "task", "local_id": "x",
             "local_path": "/api/a b"},
            {"kind": "task", "local_id": "x", "status": "bad status"},
            {"kind": "task", "local_id": "x", "created_at": -1},
            {"kind": "task", "local_id": "x",
             "created_at": time.time() + 3600},
            {"kind": "task", "local_id": "x", "created_at": True},
            {"kind": "task", "local_id": "x", "created_at": "1"},
        ]
        for obj in bad_objects:
            with self.subTest(obj=obj):
                r = self._register("tok-a", "plc_a", [obj])
                self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(self._count_objects(), 0)

        # 非合法 JSON / NaN / 超大请求体
        hdr = {"X-Agent-Token": "tok-a",
               "Content-Type": "application/json"}
        r = self.client.post("/api/cluster/objects/register",
                             content=b"{not json", headers=hdr)
        self.assertEqual(r.status_code, 400, r.text)
        r = self.client.post(
            "/api/cluster/objects/register",
            content=(b'{"placement_id":"plc_a","objects":[{"kind":"task",'
                     b'"local_id":"x","created_at":NaN}]}'), headers=hdr)
        self.assertEqual(r.status_code, 400, r.text)
        r = self.client.post(
            "/api/cluster/objects/register",
            content=b" " * (imagehub._CLUSTER_OBJECTS_MAX_BODY + 1),
            headers=hdr)
        self.assertEqual(r.status_code, 413, r.text)
        # 未知/重复 JSON 键
        r = self.client.post(
            "/api/cluster/objects/register",
            content=(b'{"placement_id":"plc_a","placement_id":"plc_a",'
                     b'"objects":[{"kind":"task","local_id":"x"}]}'),
            headers=hdr)
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(self._count_objects(), 0)

    def test_namespace_urls_for_paddleocr_and_generic_path(self):
        r = self._register("tok-a", "plc_pa", [{
            "kind": "task", "local_id": "pa-1",
            "local_path": "/layout-parsing/pa-1",
        }])
        self.assertEqual(r.status_code, 200, r.text)
        o = r.json()["objects"][0]
        self.assertEqual(o["url"],
                         f"/paddleocr/layout-parsing/{o['object_id']}")

        # 本地 ID 以原始形式在上游路径中带百分号编码
        r = self._register("tok-a", "plc_a", [{
            "kind": "upload", "local_id": "a b",
            "local_path": "/api/upload/a%20b",
        }])
        self.assertEqual(r.status_code, 200, r.text)
        o = r.json()["objects"][0]
        self.assertEqual(o["url"], f"/ocr/mineru/api/upload/{o['object_id']}")

        # 路径不含本地 ID 时回落通用全局对象 URL，不留本地 ID
        r = self._register("tok-a", "plc_a", [{
            "kind": "upload", "local_id": "up-2",
            "local_path": "/api/upload_with_progress",
        }])
        self.assertEqual(r.status_code, 200, r.text)
        o = r.json()["objects"][0]
        self.assertEqual(o["url"], f"/api/objects/{o['object_id']}/content")

    def test_report_updates_without_placement_and_wrong_node_404(self):
        r = self._register("tok-a", "plc_a", [{
            "kind": "task", "local_id": "rep-1",
            "local_path": "/api/task/rep-1", "status": "queued",
            "created_at": 1000.0,
        }])
        self.assertEqual(r.status_code, 200, r.text)
        oid = r.json()["objects"][0]["object_id"]

        # report 不调用 placement resolver（resolver 置为爆炸）
        if self._resolver_patcher is not None:
            self._resolver_patcher.stop()
        self._resolver_patcher = mock.patch.object(
            imagehub, "_cluster_object_resolve_placement",
            side_effect=AssertionError("report 不得依赖 placement"))
        self._resolver_patcher.start()

        r = self._report("tok-a", [{
            "object_id": oid, "status": "done",
            "local_path": "/api/task/rep-1/result",
        }])
        self.assertEqual(r.status_code, 200, r.text)
        updated = r.json()["objects"][0]
        self.assertEqual(updated["status"], "done")
        self.assertEqual(updated["local_path"],
                         "/api/task/rep-1/result")
        self.assertGreater(updated["updated_at"], 0)

        # 错节点 404，且不改变状态
        r = self._report("tok-b", [{
            "object_id": oid, "status": "failed",
            "local_path": "/api/task/evil",
        }])
        self.assertEqual(r.status_code, 404, r.text)

        conn = imagehub.db()
        try:
            row = conn.execute(
                "SELECT owner,status,local_path,created_at FROM cluster_objects "
                "WHERE object_id=?", (oid,)).fetchone()
        finally:
            conn.close()
        self.assertEqual(row[0], "user:alice")
        self.assertEqual(row[1], "done")
        self.assertEqual(row[2], "/api/task/rep-1/result")
        self.assertEqual(float(row[3]), 1000.0)

        # 未知/非法对象、非法字段与空更新
        bad_reports = [
            [{"object_id": "obj_" + "0" * 32, "status": "done"}],
            [{"object_id": "not-an-id", "status": "done"}],
            [{"object_id": oid}],
            [{"object_id": oid, "status": "bad status"}],
            [{"object_id": oid, "status": "done", "local_path": "../x"}],
            [{"object_id": oid, "status": "done", "owner": "user:mallory"}],
            [{"object_id": oid, "status": "done", "server_id": "srv-b"}],
            [{"object_id": oid, "status": "done"},
             {"object_id": oid, "status": "failed"}],
        ]
        for objs in bad_reports:
            with self.subTest(objs=objs):
                r = self._report("tok-a", objs)
                self.assertIn(r.status_code, (400, 404), r.text)
        r = self._report("tok-a", [
            {"object_id": oid, "status": "done"},
            {"object_id": oid, "status": "failed"},
        ])
        self.assertEqual(r.status_code, 400, r.text)

        # 不创建新对象；批次中途失败整体回滚
        r = self._report("tok-a", [{
            "object_id": "obj_" + "1" * 32, "status": "done"}])
        self.assertEqual(r.status_code, 404, r.text)
        r = self._report("tok-a", [
            {"object_id": oid, "status": "failed"},
            {"object_id": "obj_" + "2" * 32, "status": "failed"},
        ])
        self.assertEqual(r.status_code, 404, r.text)
        conn = imagehub.db()
        try:
            st = conn.execute(
                "SELECT status FROM cluster_objects WHERE object_id=?",
                (oid,)).fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(st, "done")
        r = self._report("tok-a", [{"object_id": oid, "status": "done"}],
                         extra={"owner": "user:mallory"})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(self._count_objects(), 1)

    def test_utf8_ids_paths_ok_and_surrogates_400_not_500(self):
        # 合法 UTF-8 ID/路径可存可查
        r = self._register("tok-a", "plc_a", [{
            "kind": "task", "local_id": "任务-一",
            "local_path": "/api/任务/一",
            "status": "done", "created_at": 1000.0,
        }])
        self.assertEqual(r.status_code, 200, r.text)
        oid = r.json()["objects"][0]["object_id"]
        r = self._report("tok-a", [{
            "object_id": oid, "status": "done",
            "local_path": "/api/结果/一",
        }])
        self.assertEqual(r.status_code, 200, r.text)
        r = imagehub._cluster_objects_resolve_viewer(
            oid, viewer_owner="user:alice", is_admin=False)
        self.assertEqual(r["local_id"], "任务-一")
        self.assertEqual(r["local_path"], "/api/结果/一")
        # 合法 UTF-8 owner
        self._install_placements({
            "plc_cn": {"server_id": "srv-a", "domain": "OCR",
                       "owner": "用户:爱丽丝"},
        })
        r = self._register("tok-a", "plc_cn", [{
            "kind": "task", "local_id": "中文对象",
            "local_path": "/api/中文/对象",
        }])
        self.assertEqual(r.status_code, 200, r.text)
        for lid, path in (
            ("query-1", "/api/task/query-1?name=a%20b"),
            ("query-2", "/api/task/query-2?a=1&b=2"),
            ("query-3", "/api/task/query-3?a=1;b=2"),
        ):
            r = self._register("tok-a", "plc_cn", [{
                "kind": "task", "local_id": lid, "local_path": path,
            }])
            self.assertEqual(r.status_code, 200, r.text)

        # 孤立 surrogate（JSON \\ud800 转义）不得 500
        hdr = {"X-Agent-Token": "tok-a",
               "Content-Type": "application/json"}
        payloads = [
            b'{"placement_id":"plc_cn","objects":[{"kind":"task",'
            b'"local_id":"\\ud800","local_path":"/api/task/a"}]}',
            b'{"placement_id":"plc_cn","objects":[{"kind":"task",'
            b'"local_id":"ok","local_path":"/api/\\ud800/a"}]}',
            b'{"placement_id":"plc_cn","objects":[{"kind":"task",'
            b'"local_id":"ok","status":"\\ud800"}]}',
            b'{"placement_id":"plc_cn","objects":[{"kind":"task",'
            b'"local_id":"ok","local_path":"/api/%ED%A0%80"}]}',
        ]
        for content in payloads:
            with self.subTest(content=content):
                r = self.client.post(
                    "/api/cluster/objects/register",
                    content=content, headers=hdr)
                self.assertEqual(r.status_code, 400, r.text)
        self._install_placements({
            "plc_bad_owner": {"server_id": "srv-a", "domain": "OCR",
                              "owner": "user:\ud800"},
        })
        r = self._register("tok-a", "plc_bad_owner", [{
            "kind": "task", "local_id": "ok2",
            "local_path": "/api/task/ok2",
        }])
        self.assertIn(r.status_code, (400, 410), r.text)

        # 未知 JSON 字段名含孤立 surrogate：400 且响应体可 UTF-8 解码/解析
        self._install_placements({
            "plc_a": {"server_id": "srv-a", "domain": "OCR",
                      "owner": "user:alice"},
        })
        hdr = {"X-Agent-Token": "tok-a",
               "Content-Type": "application/json"}
        for content in (
            b'{"placement_id":"plc_a","objects":[{"kind":"task",'
            b'"local_id":"x","\\ud800":1}]}',
            b'{"placement_id":"plc_a","objects":[{"kind":"task",'
            b'"local_id":"x"}],"\\ud800":1}',
        ):
            r = self.client.post(
                "/api/cluster/objects/register", content=content, headers=hdr)
            self.assertEqual(r.status_code, 400, r.text)
            self.assertIsInstance(json.loads(r.content.decode("utf-8")),
                                  dict)
        r = self._register("tok-a", "plc_a", [{
            "kind": "task", "local_id": "surr-report",
            "local_path": "/api/task/surr-report",
        }])
        self.assertEqual(r.status_code, 200, r.text)
        rep_id = r.json()["objects"][0]["object_id"]
        for content in (
            b'{"objects":[{"object_id":"' + rep_id.encode() +
            b'","status":"done","\\ud800":1}]}',
            b'{"objects":[{"object_id":"' + rep_id.encode() +
            b'","status":"done"}],"\\ud800":1}',
        ):
            r = self.client.post(
                "/api/cluster/objects/report", content=content, headers=hdr)
            self.assertEqual(r.status_code, 400, r.text)
            self.assertIsInstance(json.loads(r.content.decode("utf-8")),
                                  dict)

    def test_cross_process_unique_conflict_returns_existing_global_id(self):
        r = self._register("tok-a", "plc_a", [{
            "kind": "task", "local_id": "race-proc",
            "local_path": "/api/task/race-proc",
        }])
        self.assertEqual(r.status_code, 200, r.text)
        existing_id = r.json()["objects"][0]["object_id"]
        self._ensure_object_schema()
        raw = sqlite3.connect(imagehub.DB_PATH, timeout=5)
        hidden = {"done": False}

        class HideFirstLocalSelect:
            def __init__(self, conn):
                self._c = conn

            def execute(self, sql, params=()):
                if (not hidden["done"]
                        and "WHERE server_id=? AND domain=? AND kind=? "
                            "AND local_id=?" in sql):
                    hidden["done"] = True
                    return self._c.execute(
                        "SELECT " + cluster_objects._SELECT_COLS +
                        " FROM cluster_objects WHERE 0")
                return self._c.execute(sql, params)

            def __getattr__(self, name):
                return getattr(self._c, name)

        try:
            wrapper = HideFirstLocalSelect(raw)
            res = cluster_objects.register_objects(
                wrapper, server_id="srv-a", domain="OCR",
                owner="user:alice",
                objects=[{"kind": "task", "local_id": "race-proc",
                          "local_path": "/api/task/race-proc"}],
                now=time.time(),
                id_factory=lambda: _obj_id(uuid.UUID(int=999)))
            raw.commit()
        finally:
            raw.close()
        self.assertTrue(hidden["done"])
        self.assertEqual(res[0]["object_id"], existing_id)
        self.assertEqual(self._count_objects(), 1)

    def test_concurrent_same_local_register_is_idempotent(self):
        payload = {"placement_id": "plc_a", "objects": [{
            "kind": "task", "local_id": "race-1",
            "local_path": "/api/task/race-1",
        }]}
        barrier = threading.Barrier(2)
        results = []

        def run():
            barrier.wait(timeout=5)
            try:
                results.append(
                    imagehub._cluster_objects_register_sync("srv-a", payload))
            except Exception as exc:  # noqa: BLE001
                results.append(exc)

        threads = [threading.Thread(target=run) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        self.assertEqual(len(results), 2, results)
        self.assertTrue(all(isinstance(x, list) for x in results), results)
        ids = {x[0]["object_id"] for x in results}
        self.assertEqual(len(ids), 1)
        self.assertEqual(self._count_objects(), 1)


class ObjectPermissionTests(_TempDBTestCase):
    ALICE = "ak-alice"
    BOB = "ak-bob"
    ADMIN = "ak-admin"

    def setUp(self):
        super().setUp()
        self._seed_api_keys([
            ("alice", self.ALICE, "user"),
            ("bob", self.BOB, "user"),
            ("root", self.ADMIN, "admin"),
        ])
        self.alice_owner = self._owner_of(self.ALICE)
        self.bob_owner = self._owner_of(self.BOB)
        self._install_placements({
            "plc_alice": {"server_id": "srv-a", "domain": "OCR",
                          "owner": self.alice_owner},
            "plc_bob": {"server_id": "srv-b", "domain": "OCR",
                        "owner": self.bob_owner},
            "plc_alice_b": {"server_id": "srv-b", "domain": "OCR",
                            "owner": self.alice_owner},
        })
        r = self._register("tok-a", "plc_alice", [{
            "kind": "task", "local_id": "shared",
            "local_path": "/api/task/shared", "status": "queued",
            "created_at": 100.0,
        }])
        self.assertEqual(r.status_code, 200, r.text)
        self.alice_id = r.json()["objects"][0]["object_id"]
        r = self._register("tok-b", "plc_bob", [{
            "kind": "task", "local_id": "shared",
            "local_path": "/api/task/shared", "status": "queued",
            "created_at": 200.0,
        }])
        self.assertEqual(r.status_code, 200, r.text)
        self.bob_id = r.json()["objects"][0]["object_id"]
        self.legacy_id = _obj_id(uuid.uuid4())
        self._insert_legacy(self.legacy_id, server_id="srv-a",
                            domain="OCR", kind="task", local_id="legacy",
                            local_path="/api/task/legacy", owner=None,
                            created_at=50.0)
        self.alice_headers = {"Authorization": f"Bearer {self.ALICE}"}
        self.bob_headers = {"Authorization": f"Bearer {self.BOB}"}
        self.admin_headers = {"Authorization": f"Bearer {self.ADMIN}"}

    def _get(self, obj_id, headers=None, cookies=None):
        return self.client.get(f"/api/cluster/objects/{obj_id}",
                               headers=headers or {}, cookies=cookies)

    def _list(self, headers=None, query="", cookies=None):
        return self.client.get("/api/cluster/objects" + query,
                               headers=headers or {}, cookies=cookies)

    def test_anonymous_and_invalid_key_401(self):
        self.assertEqual(self._list().status_code, 401)
        self.assertEqual(self._list({"Authorization": "Bearer nope"})
                         .status_code, 401)
        self.assertEqual(self._get(self.alice_id).status_code, 401)
        self.assertEqual(
            self._get(self.alice_id,
                      {"Authorization": "Bearer nope"}).status_code, 401)

    def test_owner_isolation_read_and_list(self):
        # 读：owner 可读；其它普通用户 403；管理员可读；旧无 owner 仅管理员
        g = self._get(self.alice_id, self.alice_headers)
        self.assertEqual(g.status_code, 200)
        self.assertEqual(g.headers.get("cache-control"), "private, no-store")
        self.assertEqual(self._get(self.alice_id,
                                   self.bob_headers).status_code, 403)
        self.assertEqual(self._get(self.bob_id,
                                   self.alice_headers).status_code, 403)
        self.assertEqual(self._get(self.bob_id,
                                   self.bob_headers).status_code, 200)
        self.assertEqual(self._get(self.alice_id,
                                   self.admin_headers).status_code, 200)
        self.assertEqual(self._get(self.bob_id,
                                   self.admin_headers).status_code, 200)
        self.assertEqual(self._get(self.legacy_id,
                                   self.alice_headers).status_code, 403)
        self.assertEqual(self._get(self.legacy_id,
                                   self.bob_headers).status_code, 403)
        lg = self._get(self.legacy_id, self.admin_headers)
        self.assertEqual(lg.status_code, 200, lg.text)
        self.assertIsNone(lg.json()["object"]["owner"])

        # 列表：普通用户仅自己的对象，管理员可见全部含旧无 owner
        ra = self._list(self.alice_headers)
        self.assertEqual(ra.status_code, 200, ra.text)
        da = ra.json()
        self.assertEqual(da["total"], 1)
        self.assertEqual([o["object_id"] for o in da["objects"]],
                         [self.alice_id])
        self.assertEqual(ra.headers.get("x-total-count"), "1")

        rb = self._list(self.bob_headers)
        db = rb.json()
        self.assertEqual(db["total"], 1)
        self.assertEqual([o["object_id"] for o in db["objects"]],
                         [self.bob_id])

        rr = self._list(self.admin_headers)
        dr = rr.json()
        self.assertEqual(dr["total"], 3)
        self.assertEqual({o["object_id"] for o in dr["objects"]},
                         {self.alice_id, self.bob_id, self.legacy_id})
        self.assertTrue(any(o["owner"] is None for o in dr["objects"]))

    def test_real_session_regular_and_admin_isolation(self):
        # 真实 SessionMiddleware 签名 Cookie：普通用户/管理员
        sess_alice = {"id": "sess-a", "username": "alice_s",
                      "is_admin": False}
        sess_bob = {"id": "sess-b", "username": "bob_s",
                    "is_admin": False}
        sess_admin = {"id": "sess-root", "username": "root_s",
                      "is_admin": True}
        self._install_placements({
            "plc_sa": {"server_id": "srv-a", "domain": "OCR",
                       "owner": "user:sess-a"},
            "plc_sb": {"server_id": "srv-b", "domain": "OCR",
                       "owner": "user:sess-b"},
        })
        r = self._register("tok-a", "plc_sa", [{
            "kind": "task", "local_id": "session-a",
            "local_path": "/api/task/session-a",
        }])
        self.assertEqual(r.status_code, 200, r.text)
        sa_id = r.json()["objects"][0]["object_id"]
        r = self._register("tok-b", "plc_sb", [{
            "kind": "task", "local_id": "session-b",
            "local_path": "/api/task/session-b",
        }])
        self.assertEqual(r.status_code, 200, r.text)
        sb_id = r.json()["objects"][0]["object_id"]
        ca = {SESSION_COOKIE: _session_cookie(sess_alice)}
        cb = {SESSION_COOKIE: _session_cookie(sess_bob)}
        cr = {SESSION_COOKIE: _session_cookie(sess_admin)}
        self.assertEqual(self._get(sa_id, cookies=ca).status_code, 200)
        self.assertEqual(self._get(sb_id, cookies=ca).status_code, 403)
        self.assertEqual(self._get(self.legacy_id, cookies=ca).status_code, 403)
        self.assertEqual(self._get(self.legacy_id, cookies=cr).status_code, 200)
        ra = self._list(cookies=ca).json()
        self.assertEqual({o["object_id"] for o in ra["objects"]},
                         {sa_id})
        rb = self._list(cookies=cb).json()
        self.assertEqual({o["object_id"] for o in rb["objects"]},
                         {sb_id})
        rr = self._list(cookies=cr).json()
        self.assertTrue({sa_id, sb_id, self.legacy_id}
                        <= {o["object_id"] for o in rr["objects"]})
        # 会话写删除：越权 403、管理员可删旧无 owner 对象
        r = self.client.delete(f"/api/cluster/objects/{self.legacy_id}",
                               cookies=ca)
        self.assertEqual(r.status_code, 403, r.text)
        # 管理员会话通过删除鉴权（回源 seam 暂 503，索引保留）
        r = self.client.delete(f"/api/cluster/objects/{self.legacy_id}",
                               cookies=cr)
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(self._get(self.legacy_id, cookies=cr).status_code, 200)

    def test_query_apikey_admin_role_matches_bearer_and_explicit_invalid_unified(self):
        # query apikey 管理员角色与 Bearer 一致：可看全部含旧无 owner
        r = self.client.get(
            "/api/cluster/objects?apikey=" + self.ADMIN)
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["total"], 3)
        self.assertTrue(any(o["object_id"] == self.legacy_id
                            for o in d["objects"]))
        r = self.client.get(
            f"/api/cluster/objects/{self.legacy_id}?apikey=" + self.ADMIN)
        self.assertEqual(r.status_code, 200, r.text)
        # 普通用户 query apikey 与 Bearer 同一 owner 视图
        r = self.client.get(
            "/api/cluster/objects?apikey=" + self.ALICE)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["total"], 1)
        # 显式无效凭据（query 或 Bearer）不得回退到有效 session
        cookies = {SESSION_COOKIE: _session_cookie({
            "id": "sess-a", "username": "alice_s", "is_admin": False})}
        r = self.client.get("/api/cluster/objects?apikey=bad-key",
                            cookies=cookies)
        self.assertEqual(r.status_code, 401, r.text)
        r = self.client.get(
            "/api/cluster/objects",
            headers={"Authorization": "Bearer bad-key"}, cookies=cookies)
        self.assertEqual(r.status_code, 401, r.text)
        for args in (
            {"headers": {"Authorization": "Bearer anonymous"}},
            {"headers": {"Authorization": "Bearer "}},
            {"params": {"apikey": "anonymous"}},
        ):
            with self.subTest(args=args):
                r = self.client.get("/api/cluster/objects",
                                    cookies=cookies, **args)
                if args.get("headers", {}).get("Authorization") == "Bearer ":
                    self.assertEqual(r.status_code, 200, r.text)
                else:
                    self.assertEqual(r.status_code, 401, r.text)
        # query 与 Bearer 同时给出不同凭据按冲突拒绝
        r = self.client.get(
            "/api/cluster/objects?apikey=" + self.ALICE,
            headers={"Authorization": "Bearer " + self.BOB})
        self.assertEqual(r.status_code, 400, r.text)
        # 无显式凭据时 session 正常
        r = self.client.get("/api/cluster/objects", cookies=cookies)
        self.assertEqual(r.status_code, 200, r.text)

    def test_admin_token_combines_with_session_and_non_admin_key(self):
        admin_tok = {"X-Admin-Token": "test-admin-token"}
        # 非管理员 API Key + 正确管理员令牌：按管理员权限，但仍显式 key 校验
        r = self._list({**self.alice_headers, **admin_tok})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["total"], 3)
        self.assertEqual(self._get(self.legacy_id,
                                   {**self.alice_headers, **admin_tok})
                         .status_code, 200)
        # query 非管理员 key + 正确管理员令牌
        r = self.client.get(
            "/api/cluster/objects?apikey=" + self.ALICE,
            headers=admin_tok)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["total"], 3)
        # 非管理员 session + 正确管理员令牌
        cookies = {SESSION_COOKIE: _session_cookie({
            "id": "sess-a", "username": "alice_s", "is_admin": False})}
        r = self._list(cookies=cookies, headers=admin_tok)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["total"], 3)
        self.assertEqual(
            self._get(self.legacy_id, headers=admin_tok,
                      cookies=cookies).status_code, 200)
        # 错误管理员令牌仍按原普通身份隔离
        r = self._list({**self.alice_headers,
                        "X-Admin-Token": "wrong-token"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["total"], 1)
        r = self.client.get(
            "/api/cluster/objects", cookies=cookies,
            headers={"X-Admin-Token": "wrong-token"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["total"], 0)
        # 非 ASCII/孤立 surrogate 管理员令牌按不匹配处理，不得抛异常
        class _HdrReq:
            def __init__(self, value):
                self.headers = {"x-admin-token": value}

        self.assertFalse(imagehub._admin_token_ok(_HdrReq("错误令牌")))
        self.assertFalse(imagehub._admin_token_ok(_HdrReq("\ud800")))
        self.assertTrue(
            imagehub._admin_token_ok(_HdrReq("test-admin-token")))
        # 显式无效 key + 正确管理员令牌仍 401，不回退
        r = self._list({"Authorization": "Bearer bad-key", **admin_tok})
        self.assertEqual(r.status_code, 401, r.text)
        r = self.client.get(
            "/api/cluster/objects?apikey=bad-key", headers=admin_tok)
        self.assertEqual(r.status_code, 401, r.text)
        # 仅管理员令牌无 session/key：保持管理员可用
        r = self._list(headers=admin_tok)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["total"], 3)

    def test_wrong_node_is_404_but_correct_server_resolves(self):
        # 错节点 404，即使管理员也不能把对象当成另一节点对象读取
        with self.assertRaises(HTTPException) as cm:
            imagehub._cluster_objects_resolve_viewer(
                self.alice_id, viewer_owner=self.alice_owner,
                is_admin=False, expected_server_id="srv-b")
        self.assertEqual(cm.exception.status_code, 404)
        with self.assertRaises(HTTPException) as cm:
            imagehub._cluster_objects_resolve_viewer(
                self.alice_id, viewer_owner=None, is_admin=True,
                expected_server_id="srv-b")
        self.assertEqual(cm.exception.status_code, 404)
        ok = imagehub._cluster_objects_resolve_viewer(
            self.alice_id, viewer_owner=self.alice_owner,
            is_admin=False, expected_server_id="srv-a")
        self.assertEqual(ok["object_id"], self.alice_id)
        self.assertEqual(ok["server_id"], "srv-a")
        with self.assertRaises(cluster_objects.ObjectNotFound):
            conn = imagehub.db()
            try:
                imagehub._cluster_objects_ensure_schema(conn)
                cluster_objects.locate_for_server(conn, self.alice_id,
                                                  "srv-b")
            finally:
                conn.close()

    def test_delete_http_requires_auth_and_owner_fail_closed_remote(self):
        # HTTP 删除先鉴权：匿名 401，越权 403/旧无 owner 403，均不触发回源删除
        r = self.client.delete(f"/api/cluster/objects/{self.alice_id}")
        self.assertEqual(r.status_code, 401, r.text)
        self.assertEqual(r.headers.get("cache-control"), "private, no-store")
        r = self.client.delete(f"/api/cluster/objects/{self.alice_id}",
                               headers=self.bob_headers)
        self.assertEqual(r.status_code, 403, r.text)
        self.assertEqual(r.headers.get("cache-control"), "private, no-store")
        r = self.client.delete(f"/api/cluster/objects/{self.legacy_id}",
                               headers=self.alice_headers)
        self.assertEqual(r.status_code, 403, r.text)
        self.assertEqual(r.headers.get("cache-control"), "private, no-store")
        # 合法 owner 在回源删除未接入前 fail-closed 503，且索引不得先删
        r = self.client.delete(f"/api/cluster/objects/{self.alice_id}",
                               headers=self.alice_headers)
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(r.headers.get("cache-control"), "private, no-store")
        self.assertEqual(self._count_objects(), 3)
        self.assertEqual(self._get(self.alice_id,
                                   self.alice_headers).status_code, 200)

    def test_unauthorized_delete_record_denied_and_admin_owner_delete(self):
        # 越权不可删：普通用户删别人/旧无 owner 对象均 403 且索引保留
        with self.assertRaises(HTTPException) as cm:
            imagehub._cluster_objects_delete_record(
                self.alice_id, viewer_owner=self.bob_owner, is_admin=False)
        self.assertEqual(cm.exception.status_code, 403)
        with self.assertRaises(HTTPException) as cm:
            imagehub._cluster_objects_delete_record(
                self.legacy_id, viewer_owner=self.alice_owner,
                is_admin=False)
        self.assertEqual(cm.exception.status_code, 403)
        with self.assertRaises(HTTPException) as cm:
            imagehub._cluster_objects_delete_record(
                self.alice_id, viewer_owner=None, is_admin=True,
                expected_server_id="srv-b")
        self.assertEqual(cm.exception.status_code, 404)
        self.assertEqual(self._count_objects(), 3)
        self.assertEqual(self._get(self.alice_id,
                                   self.alice_headers).status_code, 200)

        # 管理员可删旧无 owner；owner 可删自己对象；记录真实从临时库删除
        deleted = imagehub._cluster_objects_delete_record(
            self.legacy_id, viewer_owner=None, is_admin=True,
            expected_server_id="srv-a")
        self.assertEqual(deleted["object_id"], self.legacy_id)
        deleted = imagehub._cluster_objects_delete_record(
            self.bob_id, viewer_owner=self.bob_owner, is_admin=False,
            expected_server_id="srv-b")
        self.assertEqual(deleted["object_id"], self.bob_id)
        self.assertEqual(self._count_objects(), 1)
        self.assertEqual(self._get(self.legacy_id,
                                   self.admin_headers).status_code, 404)
        self.assertEqual(self._get(self.alice_id,
                                   self.alice_headers).status_code, 200)

    def test_legacy_same_name_file_fail_closed(self):
        # alice 在两节点各有同名文件 -> 旧仅本地名查询重复即 fail-closed
        r1 = self._register("tok-a", "plc_alice", [{
            "kind": "file", "local_id": "same.png",
            "local_path": "/asset/same.png", "created_at": 10.0,
        }])
        r2 = self._register("tok-b", "plc_alice_b", [{
            "kind": "file", "local_id": "same.png",
            "local_path": "/asset/same.png", "created_at": 20.0,
        }])
        self.assertEqual(r1.status_code, 200, r1.text)
        self.assertEqual(r2.status_code, 200, r2.text)
        id_a = r1.json()["objects"][0]["object_id"]
        id_b = r2.json()["objects"][0]["object_id"]
        self.assertNotEqual(id_a, id_b)

        with self.assertRaises(HTTPException) as cm:
            imagehub._cluster_object_resolve_legacy(
                "same.png", viewer_owner=self.alice_owner,
                is_admin=False, kind="file")
        self.assertEqual(cm.exception.status_code, 409)
        self.assertEqual(
            imagehub._cluster_object_input_servers(
                {"file_id": "same.png"}, viewer_owner=self.alice_owner,
                is_admin=False),
            set())
        # 全局 ID 不歧义，各自定位原节点
        self.assertEqual(
            imagehub._cluster_object_input_servers(
                {"object_id": id_a}, viewer_owner=self.alice_owner),
            {"srv-a"})
        self.assertEqual(
            imagehub._cluster_object_input_servers(
                {"object_id": id_b}, viewer_owner=self.alice_owner),
            {"srv-b"})

        # bob 的同名文件在自己的可见范围内唯一，不串 alice
        self._install_placements({
            "plc_bob_a": {"server_id": "srv-a", "domain": "PADDLEOCR",
                          "owner": self.bob_owner},
        })
        r = self._register("tok-a", "plc_bob_a", [{
            "kind": "file", "local_id": "same.png",
            "local_path": "/asset/same.png",
        }])
        self.assertEqual(r.status_code, 200, r.text)
        got = imagehub._cluster_object_resolve_legacy(
            "same.png", viewer_owner=self.bob_owner, is_admin=False,
            kind="file")
        self.assertEqual(got["object_id"], r.json()["objects"][0]["object_id"])
        self.assertEqual(
            imagehub._cluster_object_input_servers(
                {"file_id": "same.png"}, viewer_owner=self.bob_owner),
            {"srv-a"})
        # 旧无 owner 不在普通用户旧查询可见范围
        self._insert_legacy(_obj_id(uuid.uuid4()), kind="file",
                            local_id="old-only.png", owner=None)
        with self.assertRaises(HTTPException) as cm:
            imagehub._cluster_object_resolve_legacy(
                "old-only.png", viewer_owner=self.alice_owner,
                is_admin=False, kind="file")
        self.assertEqual(cm.exception.status_code, 404)


class ObjectLocationConstraintTests(_TempDBTestCase):
    def setUp(self):
        super().setUp()
        self.alice_owner = "user:alice"
        self.bob_owner = "user:bob"
        self._install_placements({
            "plc_up_a": {"server_id": "srv-a", "domain": "OCR",
                         "owner": self.alice_owner},
            "plc_task_b": {"server_id": "srv-b", "domain": "OCR",
                           "owner": self.alice_owner},
            "plc_voice_b": {"server_id": "srv-b", "domain": "TTS",
                            "owner": self.alice_owner},
            "plc_voice_b_alice2": {"server_id": "srv-a", "domain": "TTS",
                                   "owner": self.alice_owner},
            "plc_bob": {"server_id": "srv-b", "domain": "TTS",
                        "owner": self.bob_owner},
        })
        r = self._register("tok-a", "plc_up_a", [{
            "kind": "upload", "local_id": "up-1",
            "local_path": "/api/upload/up-1",
        }])
        self.assertEqual(r.status_code, 200, r.text)
        self.upload_id = r.json()["objects"][0]["object_id"]
        r = self._register("tok-b", "plc_task_b", [{
            "kind": "task", "local_id": "task-1",
            "local_path": "/api/task/task-1",
        }])
        self.assertEqual(r.status_code, 200, r.text)
        self.task_id = r.json()["objects"][0]["object_id"]
        r = self._register("tok-b", "plc_voice_b", [{
            "kind": "voice", "local_id": "v_voice1",
            "local_path": "/api/tts/clone_voices/v_voice1/audio",
        }])
        self.assertEqual(r.status_code, 200, r.text)
        self.voice_id = r.json()["objects"][0]["object_id"]
        r = self._register("tok-b", "plc_bob", [{
            "kind": "voice", "local_id": "v_bob",
            "local_path": "/api/tts/clone_voices/v_bob/audio",
        }])
        self.assertEqual(r.status_code, 200, r.text)
        self.bob_voice_id = r.json()["objects"][0]["object_id"]

    def test_upload_task_voice_location_constraints(self):
        # 上传本地旧 upload_id 与全局 object_id 都定位 srv-a
        self.assertEqual(
            imagehub._cluster_object_input_servers(
                {"upload_id": "up-1"}, viewer_owner=self.alice_owner),
            {"srv-a"})
        self.assertEqual(
            imagehub._cluster_object_input_servers(
                {"object_id": self.upload_id},
                viewer_owner=self.alice_owner),
            {"srv-a"})
        # task 全局对象定位 srv-b
        self.assertEqual(
            imagehub._cluster_object_input_servers(
                {"object_id": self.task_id},
                viewer_owner=self.alice_owner),
            {"srv-b"})
        # 位置字段携带已注册全局对象 ID 同样按对象位置硬约束
        self.assertEqual(
            imagehub._cluster_object_input_servers(
                {"upload_id": self.upload_id},
                viewer_owner=self.alice_owner),
            {"srv-a"})
        # voice_id 旧本地标识定位 srv-b
        self.assertEqual(
            imagehub._cluster_object_input_servers(
                {"voice_id": "v_voice1"}, viewer_owner=self.alice_owner),
            {"srv-b"})
        # 多个位置字段一致 -> 同一 server；不一致 -> fail-closed 空集
        self.assertEqual(
            imagehub._cluster_object_input_servers(
                {"object_id": self.task_id, "voice_id": "v_voice1"},
                viewer_owner=self.alice_owner),
            {"srv-b"})
        self.assertEqual(
            imagehub._cluster_object_input_servers(
                {"upload_id": "up-1", "voice_id": "v_voice1"},
                viewer_owner=self.alice_owner),
            set())
        # 无定位字段 -> None（无约束）
        self.assertIsNone(imagehub._cluster_object_input_servers(
            {}, viewer_owner=self.alice_owner))
        self.assertIsNone(imagehub._cluster_object_input_servers(
            None, viewer_owner=self.alice_owner))

    def test_location_constraint_feeds_candidate_filter(self):
        now = 5000.0

        def cand(sid):
            return {
                "server_id": sid, "domain": "OCR", "model": "mineru",
                "group_id": "grp-" + sid + "-0001", "gpus": [0],
                "capacity": 1, "effective_workers": 1,
                "remaining_capacity": 1, "hot": False,
                "active": 0, "queue": 0, "oldest_wait_s": 0.0,
                "workers": 1, "available": True, "loaded": False,
                "actual_gpus": [0], "placement_adopt": 1,
                "center_placement": 1, "updated": now,
                "server_enabled": True, "domain_enabled": True,
                "model_enabled": True, "drain": False,
                "agent_online": True, "token_ok": True,
                "reserved_gpus": [], "data_allowed": True,
            }

        cands = [cand("srv-a"), cand("srv-b")]
        up_servers = imagehub._cluster_object_input_servers(
            {"upload_id": "up-1"}, viewer_owner=self.alice_owner)
        only_up = placement.filter_candidates(
            cands, now, input_servers=up_servers)
        self.assertEqual([c["server_id"] for c in only_up], ["srv-a"])
        task_servers = imagehub._cluster_object_input_servers(
            {"object_id": self.task_id}, viewer_owner=self.alice_owner)
        only_task = placement.filter_candidates(
            cands, now, input_servers=task_servers)
        self.assertEqual([c["server_id"] for c in only_task], ["srv-b"])
        # 上传与 voice 冲突/未知位置 => 空集硬约束 => 无候选（等待，不换机）
        conflict = imagehub._cluster_object_input_servers(
            {"upload_id": "up-1", "voice_id": "v_voice1"},
            viewer_owner=self.alice_owner)
        self.assertEqual(conflict, set())
        self.assertEqual(placement.filter_candidates(
            cands, now, input_servers=conflict), [])

    def test_unresolved_cross_owner_and_ambiguous_locators_fail_closed(self):
        # 未注册 / 非法 / 别的 owner 的对象 -> 空集（绑定但未知，等待而非换节点）
        for fields in (
            {"upload_id": "missing"},
            {"object_id": "obj_" + "0" * 32},
            {"object_id": "not-global"},
            {"object_id": self.bob_voice_id},
            {"voice_id": "v_bob"},
            {"object_id": "v_voice1"},  # 本地 ID 不能当全局 object_id
        ):
            with self.subTest(fields=fields):
                self.assertEqual(
                    imagehub._cluster_object_input_servers(
                        fields, viewer_owner=self.alice_owner),
                    set())
        # 同 owner 在两节点同名 voice_id -> 重复 fail-closed
        r = self._register("tok-a", "plc_voice_b_alice2", [{
            "kind": "voice", "local_id": "v_voice1",
            "local_path": "/api/tts/clone_voices/v_voice1/audio",
        }])
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(
            imagehub._cluster_object_input_servers(
                {"voice_id": "v_voice1"}, viewer_owner=self.alice_owner),
            set())
        # 歧义通过旧查询 helper 表现为 409
        with self.assertRaises(HTTPException) as cm2:
            imagehub._cluster_object_resolve_legacy(
                "v_voice1", viewer_owner=self.alice_owner, kind="voice")
        self.assertEqual(cm2.exception.status_code, 409)
        # 错误字段/非法值严格 400
        for bad in ({"unknown": "x"}, {"voice_id": ""},
                    {"upload_id": "a/b"}):
            with self.subTest(bad=bad):
                with self.assertRaises(HTTPException) as cm3:
                    imagehub._cluster_object_input_servers(
                        bad, viewer_owner=self.alice_owner)
                self.assertEqual(cm3.exception.status_code, 400)


class ObjectListPaginationTests(_TempDBTestCase):
    def setUp(self):
        super().setUp()
        self.alice_owner = "key:" + imagehub._hash_key("k-alice")
        self.bob_owner = "key:" + imagehub._hash_key("k-bob")
        self._seed_api_keys([
            ("alice", "k-alice", "user"),
            ("bob", "k-bob", "user"),
            ("root", "k-admin", "admin"),
        ])
        self._install_placements({
            "plc_a": {"server_id": "srv-a", "domain": "OCR",
                      "owner": self.alice_owner},
            "plc_b": {"server_id": "srv-b", "domain": "OCR",
                      "owner": self.bob_owner},
        })
        # 明确 created_at 便于排序断言；含同时间 tie
        specs = [
            ("tok-a", "plc_a", "t1", 1000.0, "closed"),
            ("tok-a", "plc_a", "t2", 2000.0, "done"),
            ("tok-b", "plc_b", "t3", 2000.0, "done"),
            ("tok-a", "plc_a", "t4", 3000.0, "queued"),
        ]
        self.ids = {}
        self.created = {}
        for tok, pid, lid, ts, st in specs:
            r = self._register(tok, pid, [{
                "kind": "task", "local_id": lid,
                "local_path": f"/api/task/{lid}",
                "status": st, "created_at": ts,
            }])
            self.assertEqual(r.status_code, 200, r.text)
            self.ids[lid] = r.json()["objects"][0]["object_id"]
            self.created[lid] = ts

    def test_aggregate_sort_pagination_and_filters(self):
        admin = {"Authorization": "Bearer k-admin"}
        r = self.client.get("/api/cluster/objects?limit=2&offset=0",
                            headers=admin)
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["total"], 4)
        self.assertEqual(d["limit"], 2)
        self.assertEqual(d["offset"], 0)
        first = [o["object_id"] for o in d["objects"]]
        # 默认 created_at DESC，同时间按 object_id DESC 稳定
        expected = [self.ids[lid] for lid in sorted(
            self.ids, key=lambda x: (self.created[x], self.ids[x]),
            reverse=True)]
        self.assertEqual(first, expected[:2])
        r2 = self.client.get("/api/cluster/objects?limit=2&offset=2",
                             headers=admin)
        d2 = r2.json()
        self.assertEqual(d2["total"], 4)
        second = [o["object_id"] for o in d2["objects"]]
        self.assertEqual(second, expected[2:])
        self.assertFalse(set(first) & set(second))
        self.assertTrue(all(o["url"].startswith("/ocr/mineru/api/task/")
                            for o in d["objects"] + d2["objects"]))

        # asc 排序
        r3 = self.client.get(
            "/api/cluster/objects?sort=created_at&order=asc&limit=10",
            headers=admin)
        asc = r3.json()["objects"]
        self.assertEqual([o["created_at"] for o in asc],
                         [1000.0, 2000.0, 2000.0, 3000.0])
        self.assertEqual({asc[0]["local_id"], asc[3]["local_id"]},
                         {"t1", "t4"})

        # 过滤 + owner 隔离
        alice = {"Authorization": "Bearer k-alice"}
        r4 = self.client.get("/api/cluster/objects?kind=task&status=done",
                             headers=alice)
        self.assertEqual(r4.json()["total"], 1)
        self.assertEqual(r4.json()["objects"][0]["local_id"], "t2")
        r5 = self.client.get("/api/cluster/objects?domain=OCR&kind=task",
                             headers=admin)
        self.assertEqual(r5.json()["total"], 4)
        r6 = self.client.get("/api/cluster/objects?kind=task&status=done",
                             headers=admin)
        self.assertEqual(r6.json()["total"], 2)

    def test_sort_nulls_last_and_updated_at_sort(self):
        admin = {"Authorization": "Bearer k-admin"}
        # 插入 updated_at/status 为 NULL 的旧行，验证 NULLS LAST 统一
        self._insert_legacy(_obj_id(uuid.uuid4()), server_id="srv-a",
                            domain="OCR", kind="task",
                            local_id="null-row", owner=None,
                            status=None, created_at=1500.0)
        conn = imagehub.db()
        try:
            conn.execute(
                "UPDATE cluster_objects SET updated_at=NULL "
                "WHERE local_id='null-row'")
            conn.commit()
        finally:
            conn.close()
        for order in ("asc", "desc"):
            r = self.client.get(
                f"/api/cluster/objects?sort=updated_at&order={order}&limit=10",
                headers=admin)
            self.assertEqual(r.status_code, 200, r.text)
            objs = r.json()["objects"]
            self.assertEqual(objs[-1]["local_id"], "null-row")
            self.assertIsNone(objs[-1]["updated_at"])
        r = self.client.get(
            "/api/cluster/objects?sort=status&order=asc&limit=10",
            headers=admin)
        self.assertEqual(r.json()["objects"][-1]["local_id"], "null-row")

    def test_invalid_list_parameters_rejected(self):
        admin = {"Authorization": "Bearer k-admin"}
        bad_queries = [
            "?limit=0", "?limit=201", "?limit=-1", "?limit=abc",
            "?limit=1.5", "?offset=-1", "?offset=abc", "?offset=1000001",
            "?sort=owner", "?sort=created_at;DROP TABLE cluster_objects",
            "?order=sideways", "?domain=NOPE", "?kind=nope",
            "?status=bad%20status", "?server_id=bad/server",
            "?unknown=1",
        ]
        for qs in bad_queries:
            with self.subTest(qs=qs):
                r = self.client.get("/api/cluster/objects" + qs,
                                    headers=admin)
                self.assertEqual(r.status_code, 400, r.text)

    def test_alias_route_and_handle_encoding(self):
        admin = {"Authorization": "Bearer k-admin"}
        r = self.client.get("/api/objects", headers=admin)
        self.assertEqual(r.status_code, 200, r.text)
        r = self.client.get(f"/api/objects/{self.ids['t1']}", headers=admin)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["object"]["object_id"], self.ids["t1"])
        # 非法全局 ID 路径不泄露也不查库
        r = self.client.get("/api/objects/not-an-id", headers=admin)
        self.assertEqual(r.status_code, 404, r.text)


class ObjectSchemaMigrationTests(_TempDBTestCase):
    def test_sqlite_legacy_table_migration_ownerless_admin_only(self):
        # 先用裸 sqlite 建旧表（缺少 owner/updated_at 与唯一索引）
        conn = sqlite3.connect(imagehub.DB_PATH)
        try:
            conn.execute(
                "CREATE TABLE cluster_objects("
                "object_id TEXT PRIMARY KEY, server_id TEXT, domain TEXT, "
                "kind TEXT, local_id TEXT, local_path TEXT, status TEXT, "
                "created_at DOUBLE PRECISION)")
            legacy_id = _obj_id(uuid.uuid4())
            conn.execute(
                "INSERT INTO cluster_objects VALUES(?,?,?,?,?,?,?,?)",
                (legacy_id, "srv-a", "OCR", "task", "old-task",
                 "/api/task/old-task", "done", 10.0))
            conn.commit()
        finally:
            conn.close()
        imagehub._schema_ready = False
        imagehub._CLUSTER_OBJECTS_SCHEMA_KEY = None
        # 迁移由真实临时库触发
        conn = imagehub.db()
        try:
            imagehub._cluster_objects_ensure_schema(conn)
            conn.commit()
            cols = {row[1] for row in conn.execute(
                "PRAGMA table_info(cluster_objects)").fetchall()}
            self.assertTrue({"owner", "updated_at"} <= cols)
            idx = {row[1] for row in conn.execute(
                "PRAGMA index_list(cluster_objects)").fetchall()}
            self.assertTrue(any(name and "uq_cluster_objects_local" in name
                                for name in idx))
        finally:
            conn.close()

        # 旧无 owner 行仅管理员可见
        with self.assertRaises(HTTPException) as cm:
            imagehub._cluster_objects_resolve_viewer(
                legacy_id, viewer_owner="user:alice", is_admin=False)
        self.assertEqual(cm.exception.status_code, 403)
        got = imagehub._cluster_objects_resolve_viewer(
            legacy_id, viewer_owner=None, is_admin=True)
        self.assertEqual(got["object_id"], legacy_id)
        self.assertIsNone(got["owner"])
        self.assertEqual(got["status"], "done")
        # 旧表 created_at 可为 NULL：排序显式 NULLS LAST（asc/desc 均置后）
        conn = sqlite3.connect(imagehub.DB_PATH)
        try:
            null_id = _obj_id(uuid.uuid4())
            conn.execute(
                "INSERT INTO cluster_objects(object_id,server_id,domain,"
                "kind,local_id,local_path,owner,status,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (null_id, "srv-a", "OCR", "task", "null-created",
                 "/api/task/null-created", None, "done", None, None))
            conn.commit()
        finally:
            conn.close()
        for order in ("asc", "desc"):
            listed = imagehub._cluster_objects_call(
                lambda c: cluster_objects.list_objects(
                    c, viewer_owner=None, is_admin=True,
                    sort="created_at", order=order, limit=10, offset=0),
                write=False)
            self.assertEqual(listed["objects"][-1]["object_id"], null_id)
            self.assertIsNone(listed["objects"][-1]["created_at"])

    def test_opengauss_sql_shape_and_migration_statements(self):
        class FakeCursor:
            def __init__(self, row=None):
                self._row = row
                self.rowcount = 1

            def fetchone(self):
                return self._row

            def fetchall(self):
                return [] if self._row is None else [self._row]

        class FakePGConn:
            def __init__(self):
                self.statements = []

            def execute(self, sql, params=None):
                self.statements.append((sql, params))
                if "SELECT COUNT(*)" in sql:
                    return FakeCursor((0,))
                if sql.strip().upper().startswith("SELECT"):
                    return FakeCursor(None)
                return FakeCursor(None)

        conn = FakePGConn()
        cluster_objects.ensure_schema(conn, pg=True)
        ddl = "\n".join(sql for sql, _ in conn.statements)
        self.assertIn("CREATE TABLE IF NOT EXISTS cluster_objects", ddl)
        for col in ("owner", "local_path", "status", "created_at",
                    "updated_at"):
            self.assertIn(
                f"ALTER TABLE cluster_objects ADD COLUMN IF NOT EXISTS {col} ",
                ddl)
        self.assertIn("CREATE UNIQUE INDEX IF NOT EXISTS "
                      "uq_cluster_objects_local", ddl)
        for bad in ("PRAGMA", "AUTOINCREMENT", "ON CONFLICT", "INSERT OR"):
            self.assertNotIn(bad, ddl.upper())

        # 运行时核心 SQL：全部 ? 占位（pgdb 会转换），无 SQLite 专有语法
        conn2 = FakePGConn()
        cluster_objects.ensure_schema(conn2, pg=True)
        conn2.statements.clear()
        rid = _obj_id(uuid.uuid4())
        res = cluster_objects.register_objects(
            conn2, server_id="srv-a", domain="OCR", owner="user:alice",
            objects=[{"kind": "task", "local_id": "pg-1",
                      "local_path": "/api/task/pg-1"}],
            now=1000.0, id_factory=lambda: rid, pg=True)
        self.assertEqual(res[0]["object_id"], rid)
        cluster_objects.list_objects(
            conn2, viewer_owner="user:alice", is_admin=False,
            limit=10, offset=0)
        runtime_sql = "\n".join(sql for sql, _ in conn2.statements)
        self.assertIn("INSERT INTO cluster_objects", runtime_sql)
        self.assertIn("SAVEPOINT cluster_obj_insert", runtime_sql)
        self.assertIn("RELEASE SAVEPOINT cluster_obj_insert", runtime_sql)
        for bad in ("INSERT OR", "ON CONFLICT", "AUTOINCREMENT", "PRAGMA",
                    "%s"):
            self.assertNotIn(bad, runtime_sql)
        for sql, params in conn2.statements:
            if params:
                self.assertNotIn("%s", sql)
                self.assertIn("?", sql)


if __name__ == "__main__":
    unittest.main()
