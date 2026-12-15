"""P0b：released 租约历史清理与 epoch 下界保护。"""
import copy
import os
import tempfile
import time
import unittest

import app as imagehub


class LeaseHistoryCleanupTests(unittest.TestCase):
    def setUp(self):
        self._old_db = imagehub.DB_PATH
        self._old_schema = imagehub._schema_ready
        self._old_leases = copy.deepcopy(imagehub._cluster_leases)
        self.dir = tempfile.TemporaryDirectory(prefix="aster-history-clean-")
        imagehub.DB_PATH = os.path.join(self.dir.name, "imagehub.db")
        imagehub._schema_ready = False
        imagehub._cluster_leases.clear()
        conn = imagehub.db()
        try:
            conn.execute("""CREATE TABLE IF NOT EXISTS cluster_leases(
                lease_id TEXT PRIMARY KEY, server_id TEXT, domain TEXT,
                gpus TEXT, workers INTEGER, mem_budget_mb INTEGER,
                epoch BIGINT, state TEXT, expires_at DOUBLE PRECISION,
                created DOUBLE PRECISION, updated DOUBLE PRECISION)""")
            conn.commit()
        finally:
            conn.close()
        self.now = time.time()
        self.old = self.now - 8 * 86400
        self.recent = self.now - 3600

    def tearDown(self):
        imagehub._cluster_leases.clear()
        imagehub._cluster_leases.update(self._old_leases)
        imagehub.DB_PATH = self._old_db
        imagehub._schema_ready = self._old_schema
        self.dir.cleanup()

    def _insert(self, lid, sid, epoch, state="released", updated=None):
        if updated is None:
            updated = self.old
        conn = imagehub.db()
        try:
            conn.execute(
                "INSERT INTO cluster_leases(lease_id,server_id,domain,gpus,workers,"
                "mem_budget_mb,epoch,state,expires_at,created,updated) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (lid, sid, "TTS", "[0]", 1, 1000, epoch, state,
                 0.0, self.old, updated))
            conn.commit()
        finally:
            conn.close()

    def _ids(self):
        conn = imagehub.db(readonly=True)
        try:
            return [r[0] for r in conn.execute(
                "SELECT lease_id FROM cluster_leases ORDER BY lease_id")]
        finally:
            conn.close()

    def test_old_released_deleted_but_max_epoch_per_server_kept(self):
        for i in (1, 2, 3):
            self._insert(f"a-{i}", "srv-a", i)
        self._insert("b-7", "srv-b", 7)
        self._insert("a-active", "srv-a", 4, state="active")
        deleted = imagehub._cluster_lease_history_cleanup_once(self.now)
        # active epoch=4 已提供更高下界，三个旧 released 行都可删除。
        self.assertEqual(deleted, 3)
        ids = self._ids()
        self.assertEqual(ids, ["a-active", "b-7"])

    def test_max_released_is_kept_when_no_active_row(self):
        for i in (1, 2, 3):
            self._insert(f"a-{i}", "srv-a", i)
        deleted = imagehub._cluster_lease_history_cleanup_once(self.now)
        self.assertEqual(deleted, 2)
        self.assertEqual(self._ids(), ["a-3"])

    def test_recent_and_unknown_timestamp_are_retained(self):
        self._insert("recent", "srv-a", 1, updated=self.recent)
        self._insert("unknown-time", "srv-a", 2, updated=0.0)
        self.assertEqual(
            imagehub._cluster_lease_history_cleanup_once(self.now), 0)
        self.assertEqual(self._ids(), ["recent", "unknown-time"])

    def test_memory_and_control_state_are_unchanged(self):
        imagehub._cluster_leases["lease-live"] = {
            "lease_id": "lease-live", "server_id": "srv-a",
            "domain": "TTS", "gpus": {0}, "state": "active",
            "epoch": 1, "expires_at": 0.0, "workers": 1,
            "mem_budget_mb": 1000,
        }
        before = copy.deepcopy(imagehub._cluster_leases)
        self._insert("old", "srv-a", 1)
        imagehub._cluster_lease_history_cleanup_once(self.now)
        self.assertEqual(imagehub._cluster_leases, before)

    def test_empty_database_is_noop(self):
        self.assertEqual(
            imagehub._cluster_lease_history_cleanup_once(self.now), 0)
        self.assertEqual(self._ids(), [])
