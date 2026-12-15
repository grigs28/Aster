"""中心租约账本测试（Task 1 / 0.39.54；Task 2 / 0.39.55；Task 2B / 0.39.56）。

中心只做 GPU 账本：同域扩容时，租约 GPU 集必须是「旧租约卡 ∪ 新申请卡」，
旧卡不能被新申请替换掉；不同服务器相同 GPU 编号互不影响。

0.39.56 安全修正：
- 每个用例把 ``imagehub.DB_PATH`` 指到自己的临时目录，清空 PG 环境并断言
  ``_pg_enabled()`` 为 False；任何 DELETE 前先断言路径隔离，绝不触碰原账本。
- 用例结束恢复 DB_PATH、``_schema_ready``、PG 环境变量与全局租约状态。
- 扩容测试只验证内存账本：置 ``_cluster_ready`` 阻止 ``_cluster_ensure``
  读库或启动真实 sweeper。
"""
import json
import copy
import os
import re
import tempfile
import time
import unittest
from unittest import mock

from fastapi import HTTPException

TMP = tempfile.mkdtemp(prefix="imagehub-cluster-leases-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))

import app as imagehub  # noqa: E402


class _SQLRecorder:
    """真实 SQLite 连接代理：只记录执行过的 SQL，不改变结果。"""

    def __init__(self, conn):
        self._conn = conn
        self.statements = []

    def execute(self, sql, *args):
        self.statements.append(sql)
        return self._conn.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self._conn, name)


class _TempDBTestCase(unittest.TestCase):
    """每用例独立临时 SQLite；不允许落到进程原有 DB_PATH 或 PG 账本。"""

    PG_ENV = ("IMAGEHUB_PG_HOST", "IMAGEHUB_PG_PORT", "IMAGEHUB_PG_USER",
              "IMAGEHUB_PG_PASSWORD", "IMAGEHUB_PG_DB", "IMAGEHUB_PG_SCHEMA",
              "IMAGEHUB_PG_DSN")

    def setUp(self):
        self._old_db_path = imagehub.DB_PATH
        self._old_schema_ready = imagehub._schema_ready
        self._old_cluster_ready = imagehub._cluster_ready
        self._old_cluster_sweeper = imagehub._cluster_sweeper
        self._old_pg_env = {k: os.environ.get(k) for k in self.PG_ENV}
        for key in self.PG_ENV:
            os.environ.pop(key, None)
        self._tmpdir = tempfile.TemporaryDirectory(
            prefix="imagehub-cluster-leases-case-")
        imagehub.DB_PATH = os.path.join(self._tmpdir.name, "imagehub.db")
        imagehub._schema_ready = False
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_ready = False
        imagehub._cluster_sweeper = None
        self.assertFalse(imagehub._pg_enabled())
        self.assertTrue(self._db_path_isolated(),
                        f"DB_PATH 未隔离到临时目录: {imagehub.DB_PATH}")

    def tearDown(self):
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_ready = self._old_cluster_ready
        imagehub._cluster_sweeper = self._old_cluster_sweeper
        imagehub._schema_ready = self._old_schema_ready
        imagehub.DB_PATH = self._old_db_path
        for key, value in self._old_pg_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._tmpdir.cleanup()

    def _db_path_isolated(self):
        root = os.path.realpath(self._tmpdir.name) + os.sep
        return os.path.realpath(imagehub.DB_PATH).startswith(root)

    def _assert_isolated_before_delete(self):
        """DELETE 前再断言一次：非 PG，且 DB_PATH 位于本用例临时目录。"""
        self.assertFalse(imagehub._pg_enabled())
        self.assertTrue(self._db_path_isolated(),
                        f"拒绝 DELETE 非隔离 DB: {imagehub.DB_PATH}")
        conn = imagehub.db()
        try:
            conn.execute("DELETE FROM cluster_leases")
            conn.commit()
        finally:
            conn.close()


class ClusterLeaseExpandTests(_TempDBTestCase):
    def setUp(self):
        super().setUp()
        # 扩容只验证内存账本：阻止 _cluster_ensure 读库和启动 sweeper。
        imagehub._cluster_ready = True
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
        super().tearDown()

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
    def test_expand_write_failure_preserves_original_lease(self):
        """写库失败不得改变旧租约的卡、并发、内存或 TTL。"""
        lease = self._acquire("local", "IMG", [0])
        original = copy.deepcopy(lease)
        imagehub._cluster_write_lease.side_effect = RuntimeError("db down")
        with self.assertRaises(RuntimeError):
            self._acquire("local", "IMG", [1], workers=2, mem=123, ttl_s=60)
        self.assertEqual(lease, original)


class ClusterEpochRestoreTests(_TempDBTestCase):
    """epoch 从全部历史恢复最大值，active/unknown 继续装回账本。

    使用真实 ``db()`` / ``_cluster_ensure`` 和独立临时 SQLite；仅 mock GPU
    探测并禁止 sweeper 线程运行。released 记录只贡献 epoch；过期 active 在
    恢复前持久化转为 unknown，active 且未过期记录保持 active；每个 server_id 独立。
    """

    def setUp(self):
        super().setUp()
        self._p_managed = mock.patch.object(
            imagehub, "_cluster_managed", return_value=[0, 1, 2, 3])
        self._p_managed.start()
        self._p_sweep = mock.patch.object(
            imagehub, "_cluster_sweep_loop", return_value=None)
        self._p_sweep.start()
        # 显式隔离真实 settings.servers：_cluster_acquire 会先读 drain 配置，
        # 不能让开发机上的同名 server 影响 epoch 测试。
        self._p_servers = mock.patch.dict(
            imagehub._settings, {"servers": []}, clear=False)
        self._p_servers.start()
        # 先让真实 _cluster_ensure 建表，再隔离删除已有数据并复位。
        imagehub._cluster_ensure()
        self._assert_isolated_before_delete()
        imagehub._cluster_leases.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_ready = False
        imagehub._cluster_sweeper = None

    def tearDown(self):
        self._p_servers.stop()
        self._p_sweep.stop()
        self._p_managed.stop()
        super().tearDown()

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

    def test_expired_active_epoch_restored_as_unknown(self):
        """active 但已过期 epoch=9 必须恢复为 unknown，继续阻断原 GPU。"""
        self._insert_lease("lease-exp", "srv-hist", 9, "active", gpus=(1,),
                           expires_at=time.time() - 30)
        imagehub._cluster_ensure()
        self.assertEqual(imagehub._cluster_epoch.get("srv-hist"), 9)
        lease = imagehub._cluster_leases.get("lease-exp")
        self.assertIsNotNone(lease)
        self.assertEqual(lease["state"], "unknown")
        self.assertEqual(lease["gpus"], {1})
        self.assertNotIn(1, imagehub._cluster_free_gpus("srv-hist"))

    def test_unknown_lease_restored_without_revival(self):
        """已持久化 unknown 在重启后不得消失或复活为 active。"""
        self._insert_lease("lease-unknown", "srv-hist", 10, "unknown",
                           gpus=(2,), expires_at=time.time() - 30)
        imagehub._cluster_ensure()
        lease = imagehub._cluster_leases.get("lease-unknown")
        self.assertIsNotNone(lease)
        self.assertEqual(lease["state"], "unknown")
        self.assertNotIn(2, imagehub._cluster_free_gpus("srv-hist"))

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

    def test_active_without_ttl_restored(self):
        """expires_at=0/IS NULL（无 TTL）是合法活动租约，不能被过期过滤误删。"""
        self._insert_lease("lease-no-ttl", "srv-hist", 4, "active",
                           gpus=(2,), expires_at=0)
        self._insert_lease("lease-null-ttl", "srv-hist", 4, "active",
                           gpus=(3,), expires_at=None)
        imagehub._cluster_ensure()
        no_ttl = imagehub._cluster_leases.get("lease-no-ttl")
        null_ttl = imagehub._cluster_leases.get("lease-null-ttl")
        self.assertIsNotNone(no_ttl)
        self.assertIsNotNone(null_ttl)
        self.assertEqual(no_ttl["gpus"], {2})
        self.assertEqual(null_ttl["gpus"], {3})

    def test_new_grant_epoch_starts_after_history(self):
        """新授予从历史最大值 +1 开始，而不是从 1 重新计数。"""
        self._insert_lease("lease-rel", "srv-hist", 7, "released")
        self._insert_lease("lease-exp", "srv-hist", 9, "active", gpus=(1,),
                           expires_at=time.time() - 30)
        imagehub._cluster_ensure()
        old = imagehub._cluster_leases["lease-exp"]
        self.assertEqual(old["state"], "unknown")
        # 未确认的旧租约不能绕过；显式 release 后才允许同域新授予。
        self.assertTrue(imagehub._cluster_release_locked("lease-exp", 9))
        lease = imagehub._cluster_acquire("srv-hist", "IMG", [2], 1, 0, 0, 0)
        self.assertEqual(lease["epoch"], 10)

    def test_epoch_max_is_per_server(self):
        """各 server_id 独立累计最大值。"""
        self._insert_lease("lease-a", "srv-a", 7, "released")
        self._insert_lease("lease-b", "srv-b", 2, "released")
        imagehub._cluster_ensure()
        self.assertEqual(imagehub._cluster_epoch.get("srv-a"), 7)
        self.assertEqual(imagehub._cluster_epoch.get("srv-b"), 2)


class ClusterRestoreQueryContractTests(_TempDBTestCase):
    """P1：恢复包含有界聚合、过期状态 UPDATE 与 active/unknown 查询。

    契约测试通过真实 SQLite 连接代理记录 SQL，不替换查询结果；行为正确性
    仍由 ``ClusterEpochRestoreTests`` 的真实读写覆盖。
    """

    def setUp(self):
        super().setUp()
        self._p_sweep = mock.patch.object(
            imagehub, "_cluster_sweep_loop", return_value=None)
        self._p_sweep.start()

    def tearDown(self):
        self._p_sweep.stop()
        super().tearDown()

    def test_aggregate_epoch_query_contract(self):
        """只允许 MAX(epoch)/GROUP BY 聚合查询和 state='active' 活动查询。"""
        real_db = imagehub.db
        captured = {}

        def _recording_db(*args, **kwargs):
            recorder = _SQLRecorder(real_db(*args, **kwargs))
            captured["recorder"] = recorder
            return recorder

        with mock.patch.object(imagehub, "db", side_effect=_recording_db):
            imagehub._cluster_ensure()

        statements = captured["recorder"].statements
        lease_selects = [s for s in statements
                         if re.search(r"\bfrom\s+cluster_leases\b", s, re.I)]
        self.assertTrue(lease_selects,
                        "未观察到 cluster_leases 查询，无法验证契约")
        aggregate = [s for s in lease_selects
                     if re.search(r"max\s*\(\s*epoch\s*\)", s, re.I)
                     and re.search(r"group\s+by\s+server_id", s, re.I)]
        active = [s for s in lease_selects
                  if re.search(r"state\s*=\s*'active'", s, re.I)]
        self.assertTrue(
            aggregate,
            f"缺少 MAX(epoch) GROUP BY server_id 聚合查询: {lease_selects}")
        self.assertTrue(
            active,
            f"缺少 state='active' 的活动租约查询: {lease_selects}")
        # P1：过期 active 在恢复前原子转 unknown；active/unknown 都恢复并占卡，
        # released 历史仍只参与上面的 MAX(epoch) 聚合。
        self.assertTrue(
            any(re.search(r"state\s*=\s*'unknown'", sql, re.I)
                for sql in lease_selects),
            f"恢复查询缺少 state='unknown': {lease_selects}")
        for sql in lease_selects:
            if re.search(r"state\s*=\s*'active'", sql, re.I):
                continue
            self.assertTrue(
                re.search(r"max\s*\(\s*epoch\s*\)", sql, re.I),
                f"非聚合查询读取全历史: {sql}")
            self.assertTrue(
                re.search(r"group\s+by\s+server_id", sql, re.I),
                f"聚合查询缺少 GROUP BY server_id: {sql}")


class ClusterDBIsolationTests(_TempDBTestCase):
    """0.39.56：测试必须证明不会读写进程原有 DB_PATH。"""

    def setUp(self):
        super().setUp()
        self._p_sweep = mock.patch.object(
            imagehub, "_cluster_sweep_loop", return_value=None)
        self._p_sweep.start()

    def tearDown(self):
        self._p_sweep.stop()
        super().tearDown()

    @staticmethod
    def _stat(path):
        try:
            st = os.stat(path)
        except FileNotFoundError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def test_isolated_db_path_guard(self):
        """临时 DB 隔离：DELETE/建表前后，原 DB_PATH 文件状态不变。"""
        old_path = self._old_db_path
        old_state = self._stat(old_path)
        self.assertNotEqual(os.path.realpath(imagehub.DB_PATH),
                            os.path.realpath(old_path))
        self.assertTrue(self._db_path_isolated())
        self.assertFalse(imagehub._pg_enabled())

        imagehub._cluster_ensure()
        self._assert_isolated_before_delete()
        self.assertTrue(os.path.exists(imagehub.DB_PATH))

        self.assertEqual(self._stat(old_path), old_state,
                         "原 DB_PATH 被测试触碰")


class ClusterDrainTests(_TempDBTestCase):
    """0.39.57：drain 拒绝新租约，但已有租约的 renew/release 不受阻断。

    drain 只应加在 ``_cluster_acquire`` 与 ``_forward_target``；若混进
    ``_cluster_server_ok``，release/renew 会被误伤。本类同时走真实
    ``_cluster_acquire``、管理端 acquire 与节点 lease acquire 两条 API。
    """

    def setUp(self):
        super().setUp()
        imagehub._cluster_ready = True
        self._managed = {"srv-drain": [0, 1, 2, 3]}
        self._p_managed = mock.patch.object(
            imagehub, "_cluster_managed",
            side_effect=lambda sid: list(self._managed.get(str(sid), [])))
        self._p_write = mock.patch.object(
            imagehub, "_cluster_write_lease", return_value=None)
        self._p_managed.start()
        self._p_write.start()
        self._drain = {"id": "srv-drain", "address": "10.0.0.10",
                       "enabled": True, "drain": False,
                       "domains": {"IMG": {"enabled": True}}}
        self._p_settings = mock.patch.dict(
            imagehub._settings, {"servers": [self._drain]}, clear=False)
        self._p_settings.start()

    def tearDown(self):
        self._p_settings.stop()
        self._p_write.stop()
        self._p_managed.stop()
        super().tearDown()

    def _set_drain(self, value):
        self._drain["drain"] = bool(value)

    def test_drain_rejects_new_lease_internal(self):
        """真实 _cluster_acquire 对 drain 服务器拒绝新申请。"""
        self._set_drain(True)
        with self.assertRaises(ValueError):
            imagehub._cluster_acquire("srv-drain", "IMG", [0], 1, 0, 0, 0)
        self.assertEqual(imagehub._cluster_leases, {})

    def test_drain_rejects_new_lease_admin_api(self):
        """旧管理端 /api/cluster/acquire 同样拒绝。"""
        self._set_drain(True)
        req = {"server_id": "srv-drain", "domain": "IMG", "gpus": [0],
               "workers": 1, "ttl_s": 60, "wait_s": 0}
        with mock.patch.object(imagehub, "_require_admin", return_value=None):
            with self.assertRaises(HTTPException) as cm:
                imagehub.api_cluster_acquire(req, None)
        self.assertEqual(cm.exception.status_code, 400)
        self.assertEqual(imagehub._cluster_leases, {})

    def test_drain_rejects_new_lease_node_api(self):
        """节点侧 /api/cluster/lease/acquire 同样拒绝。"""
        self._set_drain(True)
        req = {"domain": "IMG", "gpus": [0], "workers": 1,
               "ttl_s": 60, "wait_s": 0}
        with mock.patch.object(imagehub, "_node_lease_auth",
                               return_value="srv-drain"):
            with self.assertRaises(HTTPException) as cm:
                imagehub.api_cluster_lease_acquire(req, None)
        self.assertEqual(cm.exception.status_code, 400)
        self.assertEqual(imagehub._cluster_leases, {})

    def test_drain_keeps_active_lease_renew_and_release(self):
        """已有活动租约在 drain 后仍可 renew 和 release（退房不阻断）。"""
        lease = imagehub._cluster_acquire("srv-drain", "IMG", [0], 1, 0, 60, 0)
        lid, epoch = lease["lease_id"], lease["epoch"]
        self._set_drain(True)
        # release/renew 的服务器校验不能被 drain 误伤。
        self.assertTrue(imagehub._cluster_server_ok("srv-drain"))
        with mock.patch.object(imagehub, "_node_lease_auth",
                               return_value="srv-drain"):
            renewed = imagehub.api_cluster_lease_renew(
                {"lease_id": lid, "domain": "IMG", "epoch": epoch,
                 "ttl_s": 900}, None)
            self.assertTrue(renewed["ok"])
            released = imagehub.api_cluster_lease_release(
                {"lease_id": lid, "domain": "IMG", "epoch": epoch}, None)
        self.assertTrue(released["ok"])
        self.assertEqual(imagehub._cluster_leases[lid]["state"], "released")

    def test_drain_keeps_active_lease_admin_renew_and_release(self):
        """管理端 /api/cluster/{renew,release} 在 drain 后同样可用（原 Minor）。"""
        lease = imagehub._cluster_acquire("srv-drain", "IMG", [0], 1, 0, 60, 0)
        lid, epoch = lease["lease_id"], lease["epoch"]
        self._set_drain(True)
        with mock.patch.object(imagehub, "_require_admin", return_value=None):
            renewed = imagehub.api_cluster_renew(
                {"lease_id": lid, "domain": "IMG", "epoch": epoch,
                 "ttl_s": 900}, None)
            self.assertTrue(renewed["ok"])
            released = imagehub.api_cluster_release(
                {"lease_id": lid, "domain": "IMG", "epoch": epoch}, None)
        self.assertTrue(released["ok"])
        self.assertEqual(imagehub._cluster_leases[lid]["state"], "released")

    def _enqueue_waiter(self, gpus=(0,)):
        """构造已入队、尚未获租的 waiter（真实 dispatch 的输入形态）。"""
        w = {"id": "req-waiter-test", "server_id": "srv-drain",
             "domain": "IMG", "gpus": set(gpus), "workers": 1, "mem": 0,
             "enqueued_at": time.time(), "lease": None, "ttl_s": 60}
        imagehub._cluster_waiters.append(w)
        return w

    def test_drained_waiter_not_granted_and_kept(self):
        """等待期间 drain：dispatch 不得调用 _cluster_grant，waiter 保留。"""
        w = self._enqueue_waiter()
        self._set_drain(True)
        with mock.patch.object(imagehub, "_cluster_grant",
                               wraps=imagehub._cluster_grant) as grant:
            with imagehub._cluster_cv:
                changed = imagehub._cluster_dispatch_waiters_locked()
        self.assertFalse(changed)
        grant.assert_not_called()
        self.assertEqual(imagehub._cluster_leases, {})
        self.assertIn(w, imagehub._cluster_waiters)
        self.assertIsNone(w["lease"])

    def test_drain_waiter_does_not_add_lease_beside_active(self):
        """drain 时已有活动租约保留，但等待中的 waiter 不得新增租约。"""
        imagehub._cluster_acquire("srv-drain", "IMG", [0], 1, 0, 60, 0)
        w = self._enqueue_waiter(gpus=(1,))
        self._set_drain(True)
        with imagehub._cluster_cv:
            changed = imagehub._cluster_dispatch_waiters_locked()
        self.assertFalse(changed)
        self.assertIsNone(w["lease"])
        self.assertIn(w, imagehub._cluster_waiters)
        active = [l for l in imagehub._cluster_leases.values()
                  if l["server_id"] == "srv-drain" and l["state"] == "active"]
        self.assertEqual([l["gpus"] for l in active], [{0}])

    def test_waiter_granted_after_drain_cleared(self):
        """解除 drain 后同一 waiter 可正常授予。"""
        w = self._enqueue_waiter()
        self._set_drain(True)
        with imagehub._cluster_cv:
            self.assertFalse(imagehub._cluster_dispatch_waiters_locked())
        self.assertIsNone(w["lease"])
        self._set_drain(False)
        with imagehub._cluster_cv:
            self.assertTrue(imagehub._cluster_dispatch_waiters_locked())
        self.assertIsNotNone(w["lease"])
        self.assertEqual(w["lease"]["gpus"], {0})
        active = [l for l in imagehub._cluster_leases.values()
                  if l["server_id"] == "srv-drain" and l["state"] == "active"]
        self.assertEqual(len(active), 1)


class ClusterLeaseExpiryTests(_TempDBTestCase):
    """P1：TTL 到期只转 unknown；卸载确认前的显式 release 之外不得回填。"""

    def setUp(self):
        super().setUp()
        imagehub._cluster_ready = True
        self._p_managed = mock.patch.object(
            imagehub, "_cluster_managed", return_value=[0, 1])
        self._p_write = mock.patch.object(
            imagehub, "_cluster_write_lease", return_value=None)
        self._p_servers = mock.patch.dict(
            imagehub._settings,
            {"servers": [{"id": "srv-exp", "enabled": True, "drain": False}]},
            clear=False)
        self._p_managed.start()
        self._p_write.start()
        self._p_servers.start()

    def tearDown(self):
        self._p_servers.stop()
        self._p_write.stop()
        self._p_managed.stop()
        super().tearDown()

    def _expired_lease(self, domain="TTS"):
        lease = imagehub._cluster_grant("srv-exp", domain, {0}, 1, 0, 60)
        lease["expires_at"] = time.time() - 1
        return lease

    def _waiter(self, domain="VID"):
        waiter = {"id": "req-expiry-test", "server_id": "srv-exp",
                  "domain": domain, "gpus": {0}, "workers": 1, "mem": 0,
                  "enqueued_at": time.time(), "lease": None, "ttl_s": 60}
        imagehub._cluster_waiters.append(waiter)
        return waiter

    def test_ttl_expiry_marks_unknown_and_does_not_backfill(self):
        lease = self._expired_lease()
        waiter = self._waiter()
        with mock.patch.object(imagehub, "_cluster_release_locked",
                               wraps=imagehub._cluster_release_locked) as release:
            imagehub._cluster_sweep_once()
        release.assert_not_called()
        self.assertEqual(lease["state"], "unknown")
        self.assertIsNone(waiter["lease"])
        self.assertIn(waiter, imagehub._cluster_waiters)
        self.assertEqual(imagehub._cluster_free_gpus("srv-exp"), [1])

    def test_unknown_slot_retains_holder_and_is_not_free(self):
        lease = self._expired_lease()
        lease["state"] = "unknown"
        slots = imagehub._cluster_slot_view(
            "srv-exp", {"online": True, "gpus": [0, 1]}, [lease])
        self.assertEqual(slots[0]["state"], "unknown")
        self.assertEqual(slots[0]["holder"], "TTS")
        self.assertEqual(slots[0]["lease_id"], lease["lease_id"])
        self.assertEqual(slots[1]["state"], "free")

    def test_unknown_same_domain_cannot_acquire_other_gpu(self):
        lease = self._expired_lease()
        lease["state"] = "unknown"
        with self.assertRaises(ValueError):
            imagehub._cluster_acquire("srv-exp", "TTS", [1], 1, 0, 60, 0)
        self.assertEqual(imagehub._cluster_leases, {lease["lease_id"]: lease})
        self.assertEqual(lease["state"], "unknown")

    def test_expired_active_cannot_be_reused_before_sweeper(self):
        lease = self._expired_lease()
        with self.assertRaises(ValueError):
            imagehub._cluster_acquire("srv-exp", "TTS", [0], 1, 0, 60, 0)
        self.assertEqual(lease["state"], "unknown")
        self.assertNotIn(0, imagehub._cluster_free_gpus("srv-exp"))

    def test_expired_same_domain_waiter_not_granted_on_other_gpu(self):
        lease = self._expired_lease()
        waiter = self._waiter(domain="TTS")
        waiter["gpus"] = {1}
        imagehub._cluster_sweep_once()
        self.assertEqual(lease["state"], "unknown")
        self.assertIsNone(waiter["lease"])
        self.assertIn(waiter, imagehub._cluster_waiters)
        self.assertEqual(list(imagehub._cluster_leases), [lease["lease_id"]])

    def test_disabled_server_waiter_not_granted_after_release(self):
        lease = self._expired_lease()
        lease["state"] = "unknown"
        waiter = self._waiter(domain="VID")
        imagehub._settings["servers"] = [
            {"id": "srv-exp", "enabled": False, "drain": False}]
        with mock.patch.object(imagehub, "_require_admin", return_value=None):
            imagehub.api_cluster_release(
                {"lease_id": lease["lease_id"], "domain": "TTS",
                 "epoch": lease["epoch"]}, None)
        self.assertEqual(lease["state"], "released")
        self.assertIsNone(waiter["lease"])
        self.assertIn(waiter, imagehub._cluster_waiters)
        self.assertEqual(list(imagehub._cluster_leases), [lease["lease_id"]])

    def test_expired_active_renew_is_rejected(self):
        lease = self._expired_lease()
        body = {"lease_id": lease["lease_id"], "domain": "TTS",
                "epoch": lease["epoch"], "ttl_s": 900}
        with mock.patch.object(imagehub, "_node_lease_auth",
                               return_value="srv-exp"):
            with self.assertRaises(HTTPException) as cm:
                imagehub.api_cluster_lease_renew(body, None)
        self.assertEqual(cm.exception.status_code, 404)
        self.assertEqual(lease["state"], "unknown")

    def test_renew_rechecks_state_after_owner_lookup(self):
        lease = imagehub._cluster_grant("srv-exp", "TTS", {0}, 1, 0, 60)
        original = imagehub._node_lease_owned

        def expire_after_lookup(*args, **kwargs):
            found = original(*args, **kwargs)
            found["state"] = "unknown"
            return found

        body = {"lease_id": lease["lease_id"], "domain": "TTS",
                "epoch": lease["epoch"], "ttl_s": 900}
        with mock.patch.object(imagehub, "_node_lease_auth",
                               return_value="srv-exp"), \
                mock.patch.object(imagehub, "_node_lease_owned",
                                  side_effect=expire_after_lookup):
            with self.assertRaises(HTTPException) as cm:
                imagehub.api_cluster_lease_renew(body, None)
        self.assertEqual(cm.exception.status_code, 404)
        self.assertEqual(lease["state"], "unknown")

    def test_admin_can_force_release_unknown_after_server_disabled(self):
        lease = self._expired_lease()
        lease["state"] = "unknown"
        imagehub._settings["servers"] = [
            {"id": "srv-exp", "enabled": False, "drain": False}]
        with mock.patch.object(imagehub, "_require_admin", return_value=None):
            result = imagehub.api_cluster_release(
                {"lease_id": lease["lease_id"], "domain": "TTS",
                 "epoch": lease["epoch"]}, None)
        self.assertTrue(result["ok"])
        self.assertEqual(lease["state"], "released")

    def test_grant_write_failure_does_not_publish_active_lease(self):
        imagehub._cluster_write_lease.side_effect = RuntimeError("db down")
        with self.assertRaises(RuntimeError):
            imagehub._cluster_grant("srv-exp", "TTS", {0}, 1, 0, 60)
        self.assertEqual(imagehub._cluster_leases, {})

    def test_expiry_write_failure_does_not_publish_unknown(self):
        lease = self._expired_lease()
        imagehub._cluster_write_lease.side_effect = RuntimeError("db down")
        with self.assertRaises(RuntimeError):
            imagehub._cluster_sweep_once()
        self.assertEqual(lease["state"], "active")

    def test_release_write_failure_does_not_publish_released(self):
        lease = self._expired_lease()
        imagehub._cluster_write_lease.side_effect = RuntimeError("db down")
        with self.assertRaises(RuntimeError):
            imagehub._cluster_release_locked(lease["lease_id"], lease["epoch"])
        self.assertEqual(lease["state"], "active")

    def test_renew_write_failure_preserves_old_expiry(self):
        lease = imagehub._cluster_grant("srv-exp", "TTS", {0}, 1, 0, 60)
        old_expiry = lease["expires_at"]
        imagehub._cluster_write_lease.side_effect = RuntimeError("db down")
        with mock.patch.object(imagehub, "_node_lease_auth",
                               return_value="srv-exp"):
            with self.assertRaises(RuntimeError):
                imagehub.api_cluster_lease_renew(
                    {"lease_id": lease["lease_id"], "domain": "TTS",
                     "epoch": lease["epoch"], "ttl_s": 900}, None)
        self.assertEqual(lease["expires_at"], old_expiry)
        self.assertEqual(lease["state"], "active")

    def test_unknown_renew_rejected_but_explicit_release_backfills(self):
        lease = self._expired_lease()
        lease["state"] = "unknown"
        waiter = self._waiter()
        body = {"lease_id": lease["lease_id"], "domain": "TTS",
                "epoch": lease["epoch"], "ttl_s": 900}
        with mock.patch.object(imagehub, "_node_lease_auth",
                               return_value="srv-exp"):
            with self.assertRaises(HTTPException) as cm:
                imagehub.api_cluster_lease_renew(body, None)
            self.assertEqual(cm.exception.status_code, 404)
            self.assertEqual(lease["state"], "unknown")
            result = imagehub.api_cluster_lease_release(body, None)
        self.assertTrue(result["ok"])
        self.assertEqual(lease["state"], "released")
        self.assertIsNotNone(waiter["lease"])
        self.assertEqual(waiter["lease"]["gpus"], {0})


if __name__ == "__main__":
    unittest.main()
