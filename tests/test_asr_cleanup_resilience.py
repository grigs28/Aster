"""Task9 并入：部署就绪阻断4的清理/容错防御性修复。

- _cluster_ensure 中 shape DDL/SELECT 失败不得拖垮既有租约链路；
- 租约历史清理拆事务：shape 清理失败不得回滚已提交的 lease 删除；
- attempts 清理失败后按退避重试，不得每 5s 刷屏重试；
- release 时 per-request shape 清理失败限流并在后续 sweep 重试。
"""

import copy
import os
import sqlite3
import tempfile
import time
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="imagehub-clean-resilience-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))

import app as imagehub  # noqa: E402


class _ConnWrapper:
    """模拟 openGauss 事务中止：shape SQL 抛错后 commit 回滚整个事务。"""

    def __init__(self, raw, fail_shape=True):
        self._raw = raw
        self._fail_shape = fail_shape
        self.aborted = False
        self.shape_attempts = 0

    def execute(self, sql, params=None):
        text = str(sql or "")
        if self._fail_shape and ("cluster_lease_shapes" in text
                                 or text.strip() == imagehub._CLUSTER_LEASE_SHAPES_DDL.strip()):
            self.shape_attempts += 1
            self.aborted = True
            raise sqlite3.OperationalError("simulated shape failure")
        if params is None:
            return self._raw.execute(sql)
        return self._raw.execute(sql, params)

    def commit(self):
        if self.aborted:
            self._raw.rollback()
            self.aborted = False
            raise sqlite3.OperationalError("transaction aborted")
        return self._raw.commit()

    def rollback(self):
        self.aborted = False
        return self._raw.rollback()

    def close(self):
        return self._raw.close()


class CleanupResilienceTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(
            prefix="imagehub-clean-res-case-")
        self._old_db = imagehub.DB_PATH
        self._old_schema_ready = imagehub._schema_ready
        self._old_ready = imagehub._cluster_ready
        self._old_leases = copy.deepcopy(imagehub._cluster_leases)
        self._old_shapes = copy.deepcopy(imagehub._cluster_lease_shapes)
        self._old_sweeper = imagehub._cluster_sweeper
        self._old_epoch = copy.deepcopy(imagehub._cluster_epoch)
        self._old_next = imagehub._cluster_placement_attempts_next_cleanup
        self._old_pending = copy.deepcopy(
            getattr(imagehub, "_PLACEMENT_LEASE_CLEANUP_STATE", None))
        imagehub.DB_PATH = os.path.join(self.dir.name, "imagehub.db")
        imagehub._schema_ready = False
        imagehub._cluster_ready = False
        imagehub._cluster_leases.clear()
        imagehub._cluster_lease_shapes.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_sweeper = None
        imagehub._cluster_placement_attempts_next_cleanup = 0.0
        if hasattr(imagehub, "_PLACEMENT_LEASE_CLEANUP_STATE"):
            with imagehub._PLACEMENT_LEASE_CLEANUP_LOCK:
                imagehub._PLACEMENT_LEASE_CLEANUP_STATE["fail_until"] = 0.0
                imagehub._PLACEMENT_LEASE_CLEANUP_STATE["pending"].clear()

    def tearDown(self):
        imagehub.DB_PATH = self._old_db
        imagehub._schema_ready = self._old_schema_ready
        imagehub._cluster_ready = self._old_ready
        imagehub._cluster_leases.clear()
        imagehub._cluster_leases.update(self._old_leases)
        imagehub._cluster_lease_shapes.clear()
        imagehub._cluster_lease_shapes.update(self._old_shapes)
        imagehub._cluster_epoch.clear()
        imagehub._cluster_epoch.update(self._old_epoch)
        imagehub._cluster_sweeper = self._old_sweeper
        imagehub._cluster_placement_attempts_next_cleanup = self._old_next
        if hasattr(imagehub, "_PLACEMENT_LEASE_CLEANUP_STATE"):
            with imagehub._PLACEMENT_LEASE_CLEANUP_LOCK:
                if isinstance(self._old_pending, dict):
                    imagehub._PLACEMENT_LEASE_CLEANUP_STATE["fail_until"] = (
                        self._old_pending.get("fail_until", 0.0))
                    imagehub._PLACEMENT_LEASE_CLEANUP_STATE["pending"] = set(
                        self._old_pending.get("pending") or ())
                else:
                    imagehub._PLACEMENT_LEASE_CLEANUP_STATE["fail_until"] = 0.0
                    imagehub._PLACEMENT_LEASE_CLEANUP_STATE["pending"].clear()
        self.dir.cleanup()

    def test_cluster_ensure_survives_shape_ddl_failure(self):
        # 预置 active 租约记录
        conn = sqlite3.connect(imagehub.DB_PATH)
        try:
            conn.execute("""CREATE TABLE IF NOT EXISTS cluster_leases(
                lease_id TEXT PRIMARY KEY, server_id TEXT, domain TEXT,
                gpus TEXT, workers INTEGER, mem_budget_mb INTEGER,
                group_id TEXT NOT NULL DEFAULT 'default',
                epoch BIGINT, state TEXT,
                expires_at DOUBLE PRECISION, created DOUBLE PRECISION,
                updated DOUBLE PRECISION)""")
            conn.execute(
                "INSERT INTO cluster_leases(lease_id,server_id,domain,gpus,"
                "workers,mem_budget_mb,epoch,state,expires_at,created,updated) "
                "VALUES('l1','srv-a','ASR','[0]',1,0,2,'active',0,0,0)")
            conn.commit()
        finally:
            conn.close()
        with mock.patch.object(imagehub, "_CLUSTER_LEASE_SHAPES_DDL",
                               "CREATE BROKEN"), \
                mock.patch.object(imagehub, "_cluster_sweep_loop",
                                  lambda: None), \
                mock.patch.object(imagehub.logger, "warning") as warn:
            imagehub._cluster_ensure()
        self.assertTrue(imagehub._cluster_ready)
        self.assertIn("l1", imagehub._cluster_leases)
        self.assertEqual(imagehub._cluster_leases["l1"]["state"], "active")
        self.assertEqual(imagehub._cluster_lease_shapes, {})
        self.assertTrue(warn.called)

    def test_history_cleanup_commit_survives_shape_failure(self):
        now = time.time()
        old = now - 8 * 86400
        raw = sqlite3.connect(imagehub.DB_PATH)
        try:
            raw.execute("""CREATE TABLE IF NOT EXISTS cluster_leases(
                lease_id TEXT PRIMARY KEY, server_id TEXT, domain TEXT,
                gpus TEXT, workers INTEGER, mem_budget_mb INTEGER,
                epoch BIGINT, state TEXT, expires_at DOUBLE PRECISION,
                created DOUBLE PRECISION, updated DOUBLE PRECISION)""")
            raw.execute(
                "INSERT INTO cluster_leases(lease_id,server_id,domain,gpus,"
                "workers,mem_budget_mb,epoch,state,expires_at,created,updated) "
                "VALUES('old-1','srv-a','ASR','[0]',1,0,1,'released',0,0,?)",
                (old,))
            raw.execute(
                "INSERT INTO cluster_leases(lease_id,server_id,domain,gpus,"
                "workers,mem_budget_mb,epoch,state,expires_at,created,updated) "
                "VALUES('old-2','srv-a','ASR','[0]',1,0,2,'released',0,0,?)",
                (old,))
            raw.commit()
        finally:
            raw.close()
        opened = []

        def fake_db(readonly=False):
            r = sqlite3.connect(imagehub.DB_PATH, timeout=5)
            w = _ConnWrapper(r, fail_shape=True)
            opened.append(w)
            return w

        with mock.patch.object(imagehub, "db", fake_db), \
                mock.patch.object(imagehub,
                                  "_cluster_placement_attempts_cleanup_once",
                                  lambda *_a, **_k: 0):
            deleted = imagehub._cluster_lease_history_cleanup_once(now)
        self.assertEqual(deleted, 1)
        self.assertGreaterEqual(len(opened), 2)
        check = sqlite3.connect(imagehub.DB_PATH)
        try:
            ids = [r[0] for r in check.execute(
                "SELECT lease_id FROM cluster_leases ORDER BY lease_id")]
        finally:
            check.close()
        # 最高 epoch 行保留，旧 epoch 的删除已提交（未被 shape 失败回滚）
        self.assertEqual(ids, ["old-2"])

    def test_attempts_cleanup_failure_backs_off(self):
        calls = []

        def fail(now=None):
            calls.append(now)
            raise RuntimeError("db down")

        def ok(now=None):
            calls.append(now)
            return 0

        with mock.patch.object(imagehub, "_cluster_placement_notify",
                               lambda: None), \
                mock.patch.object(
                    imagehub, "_cluster_placement_attempts_cleanup_once",
                    side_effect=fail):
            imagehub._cluster_sweep_once(now=1000.0)
            self.assertEqual(len(calls), 1)
            nxt = imagehub._cluster_placement_attempts_next_cleanup
            self.assertGreater(nxt, 1000.0)
            self.assertLessEqual(
                nxt - 1000.0,
                min(float(imagehub._CLUSTER_PLACEMENT_ATTEMPT_CLEANUP_INTERVAL_S),
                    60.0))
            # 退避期内不重复重试
            imagehub._cluster_sweep_once(now=1001.0)
            self.assertEqual(len(calls), 1)
        with mock.patch.object(imagehub, "_cluster_placement_notify",
                               lambda: None), \
                mock.patch.object(
                    imagehub, "_cluster_placement_attempts_cleanup_once",
                    side_effect=ok):
            imagehub._cluster_sweep_once(now=nxt)
            self.assertEqual(len(calls), 2)

    def test_release_cleanup_failure_rate_limited_and_retried_in_sweep(self):
        attempts = []
        fail = {"on": True}

        class _Conn:
            def execute(self, sql, params=None):
                attempts.append(str(sql))
                if fail["on"] and "cluster_lease_shapes" in str(sql):
                    raise sqlite3.OperationalError("shape unavailable")
                return mock.Mock(rowcount=1)

            def commit(self):
                pass

            def close(self):
                pass

            def rollback(self):
                pass

        with mock.patch.object(imagehub, "db", lambda readonly=False: _Conn()), \
                mock.patch.object(imagehub.logger, "warning") as warn:
            imagehub._placement_lease_cleanup("lid-r", now=100.0)
            self.assertEqual(len(attempts), 1)
            self.assertTrue(warn.called)
            imagehub._placement_lease_cleanup("lid-r", now=101.0)
            imagehub._placement_lease_cleanup("lid-r", now=102.0)
            # 失败冷却期内不再触发 DB 往返
            self.assertEqual(len(attempts), 1)
            state = imagehub._PLACEMENT_LEASE_CLEANUP_STATE
            self.assertIn("lid-r", state["pending"])
            # sweep 到冷却期后重试并清理 pending
            fail["on"] = False
            with mock.patch.object(imagehub, "_cluster_placement_notify",
                                   lambda: None), \
                    mock.patch.object(
                        imagehub, "_cluster_placement_attempts_cleanup_once",
                        lambda *_a, **_k: 0):
                imagehub._cluster_sweep_once(now=200.0)
            self.assertGreaterEqual(len(attempts), 2)
            self.assertNotIn("lid-r", state["pending"])
