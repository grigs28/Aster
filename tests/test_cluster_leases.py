"""中心租约账本测试（Task 1 / 0.39.54；Task 2 / 0.39.55）。

中心只做 GPU 账本：同域扩容时，租约 GPU 集必须是「旧租约卡 ∪ 新申请卡」，
旧卡不能被新申请替换掉；不同服务器相同 GPU 编号互不影响。
使用真实 ``_cluster_acquire``，仅 mock GPU 探测与落库。
"""
import json
import os
import tempfile
import time
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="imagehub-cluster-leases-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))

import app as imagehub  # noqa: E402


class ClusterLeaseExpandTests(unittest.TestCase):
    def setUp(self):
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        self._managed = {"local": [0, 1, 2, 3], "srv-a": [0, 1, 2, 3]}
        self._p_managed = mock.patch.object(
            imagehub, "_cluster_managed",
            side_effect=lambda sid: list(self._managed.get(str(sid), [])))
        self._p_write = mock.patch.object(
            imagehub, "_cluster_write_lease", return_value=None)
        self._p_managed.start()
        self._p_write.start()

    def tearDown(self):
        self._p_write.stop()
        self._p_managed.stop()
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()

    def _acquire(self, sid, domain, gpus, workers=1, mem=0,
                 ttl_s=0, wait_s=0):
        return imagehub._cluster_acquire(
            sid, domain, gpus, workers, mem, ttl_s, wait_s)

    def _active(self, domain, sid="local"):
        return [l for l in imagehub._cluster_leases.values()
                if l["server_id"] == sid and l["domain"] == domain
                and l["state"] == "active"]

    def test_expand_keeps_old_gpu(self):
        """旧 {0} 追加 {1} 必须得到 {0,1}，且 lease_id/epoch 不变。"""
        first = self._acquire("local", "IMG", [0])
        self.assertEqual(first["gpus"], {0})
        lid, epoch = first["lease_id"], first["epoch"]

        second = self._acquire("local", "IMG", [1])
        self.assertEqual(second["gpus"], {0, 1})
        self.assertEqual(second["lease_id"], lid)
        self.assertEqual(second["epoch"], epoch)

    def test_expand_partial_overlap(self):
        """旧 {0,1} 追加 {1,2} 必须得到 {0,1,2}。"""
        self._acquire("local", "IMG", [0, 1])
        l = self._acquire("local", "IMG", [1, 2])
        self.assertEqual(l["gpus"], {0, 1, 2})

    def test_subset_reuse_unchanged(self):
        """子集复用：旧 {0,1} 申请 {1} 原样返回同一租约。"""
        first = self._acquire("local", "IMG", [0, 1])
        again = self._acquire("local", "IMG", [1])
        self.assertIs(again, first)
        self.assertEqual(again["gpus"], {0, 1})

    def test_expand_conflict_with_other_domain_rejected(self):
        """新卡被其它域占用时拒绝扩容，旧租约保持原样。"""
        self._acquire("local", "IMG", [0])
        self._acquire("local", "VID", [1])
        with self.assertRaises(ValueError):
            self._acquire("local", "IMG", [1])
        img = self._active("IMG")[0]
        self.assertEqual(img["gpus"], {0})

    def test_expand_ignores_other_server_same_gpu(self):
        """另一服务器持有相同编号 GPU 不影响本服务器租约与扩容。"""
        a = self._acquire("srv-a", "IMG", [0])
        b = self._acquire("local", "IMG", [0])
        self.assertIsNot(a, b)
        self.assertEqual(a["gpus"], {0})
        self.assertEqual(b["gpus"], {0})

        # local 持有 0，srv-a 扩容到 {0,1} 仍然成功
        expanded = self._acquire("srv-a", "IMG", [1])
        self.assertEqual(expanded["gpus"], {0, 1})
        self.assertEqual(self._active("IMG", "local")[0]["gpus"], {0})


class ClusterEpochRestoreTests(unittest.TestCase):
    """0.39.55: epoch 必须从全部历史租约恢复最大值（Task 2）。

    使用临时 SQLite 和真实 ``_cluster_ensure``；仅 mock GPU 探测并禁止
    sweeper 线程真正运行。released / expired 记录只贡献 epoch，不能复活
    成活动租约；active 且未过期记录仍按原逻辑恢复；每个 server_id 独立。
    """

    def setUp(self):
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_ready = False
        imagehub._cluster_sweeper = None
        self._p_managed = mock.patch.object(
            imagehub, "_cluster_managed", return_value=[0, 1, 2, 3])
        self._p_managed.start()
        self._p_sweep = mock.patch.object(
            imagehub, "_cluster_sweep_loop", return_value=None)
        self._p_sweep.start()
        # 先让真实 _cluster_ensure 建表，再清空数据并复位，测试内重新恢复。
        imagehub._cluster_ensure()
        conn = imagehub.db()
        try:
            conn.execute("DELETE FROM cluster_leases")
            conn.commit()
        finally:
            conn.close()
        imagehub._cluster_leases.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_ready = False
        imagehub._cluster_sweeper = None

    def tearDown(self):
        self._p_sweep.stop()
        self._p_managed.stop()
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_ready = False
        imagehub._cluster_sweeper = None

    def _insert_lease(self, lease_id, server_id, epoch, state,
                      gpus=(), expires_at=0.0, domain="IMG"):
        now = time.time()
        conn = imagehub.db()
        try:
            conn.execute(
                "INSERT INTO cluster_leases(lease_id,server_id,domain,gpus,"
                "workers,mem_budget_mb,epoch,state,expires_at,created,updated) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (lease_id, server_id, domain, json.dumps(list(gpus)), 1, 0,
                 epoch, state, expires_at, now, now))
            conn.commit()
        finally:
            conn.close()

    def test_released_epoch_restored_without_revival(self):
        """released epoch=7 贡献历史最大值，但不进入活动租约表。"""
        self._insert_lease("lease-rel", "srv-hist", 7, "released")
        imagehub._cluster_ensure()
        self.assertEqual(imagehub._cluster_epoch.get("srv-hist"), 7)
        self.assertEqual(imagehub._cluster_leases, {})

    def test_expired_active_epoch_restored_without_revival(self):
        """active 但已过期 epoch=9 只贡献 epoch，不复活为活动租约。"""
        self._insert_lease("lease-exp", "srv-hist", 9, "active", gpus=(1,),
                           expires_at=time.time() - 30)
        imagehub._cluster_ensure()
        self.assertEqual(imagehub._cluster_epoch.get("srv-hist"), 9)
        self.assertEqual(imagehub._cluster_leases, {})

    def test_live_active_epoch_restored_with_lease(self):
        """active 且未过期记录同时恢复 epoch 与活动租约。"""
        self._insert_lease("lease-live", "srv-hist", 3, "active",
                           gpus=(0, 1), expires_at=time.time() + 600)
        imagehub._cluster_ensure()
        self.assertEqual(imagehub._cluster_epoch.get("srv-hist"), 3)
        lease = imagehub._cluster_leases.get("lease-live")
        self.assertIsNotNone(lease)
        self.assertEqual(lease["gpus"], {0, 1})
        self.assertEqual(lease["state"], "active")

    def test_new_grant_epoch_starts_after_history(self):
        """新授予从历史最大值 +1 开始，而不是从 1 重新计数。"""
        self._insert_lease("lease-rel", "srv-hist", 7, "released")
        self._insert_lease("lease-exp", "srv-hist", 9, "active", gpus=(1,),
                           expires_at=time.time() - 30)
        imagehub._cluster_ensure()
        lease = imagehub._cluster_acquire("srv-hist", "IMG", [2], 1, 0, 0, 0)
        self.assertEqual(lease["epoch"], 10)

    def test_epoch_max_is_per_server(self):
        """各 server_id 独立累计最大值。"""
        self._insert_lease("lease-a", "srv-a", 7, "released")
        self._insert_lease("lease-b", "srv-b", 2, "released")
        imagehub._cluster_ensure()
        self.assertEqual(imagehub._cluster_epoch.get("srv-a"), 7)
        self.assertEqual(imagehub._cluster_epoch.get("srv-b"), 2)


if __name__ == "__main__":
    unittest.main()
