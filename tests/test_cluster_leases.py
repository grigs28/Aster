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
import threading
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


class ClusterLeaseGroupTests(_TempDBTestCase):
    """0.39.82：同域独立不可变租约组、独立等待、整组释放与幂等。

    原自动扩容语义已被取代：同组形状变化必须原子 400，不取并集、不刷新 TTL。
    """

    def setUp(self):
        super().setUp()
        # 组语义测试验证内存账本：阻止 _cluster_ensure 读库和启动 sweeper。
        imagehub._cluster_ready = True
        self._managed = {
            "ai04": [0, 1, 2, 3], "ai05": [0, 1, 2, 3],
            "local": [0, 1, 2, 3], "srv-a": [0, 1, 2, 3],
        }
        self.writes = []
        self._servers = [
            {"id": sid, "address": f"10.0.0.{i + 4}", "enabled": True,
             "drain": False,
             "domains": {"IMG": {"enabled": True},
                         "VID": {"enabled": True},
                         "TTS": {"enabled": True}}}
            for i, sid in enumerate(("ai04", "ai05"))
        ]
        self._p_managed = mock.patch.object(
            imagehub, "_cluster_managed",
            side_effect=lambda sid: list(self._managed.get(str(sid), [])))
        self._p_write = mock.patch.object(
            imagehub, "_cluster_write_lease",
            side_effect=lambda lease: self.writes.append(copy.deepcopy(lease)))
        self._p_servers = mock.patch.dict(
            imagehub._settings, {"servers": self._servers}, clear=False)
        self._wait_events = {}
        self._real_cluster_wait = imagehub._cluster_cv.wait

        def _wait_spy(timeout=None):
            ev = self._wait_events.get(threading.current_thread().name)
            if ev is not None:
                ev.set()
            return self._real_cluster_wait(timeout)

        self._p_wait = mock.patch.object(
            imagehub._cluster_cv, "wait", side_effect=_wait_spy)
        self._p_managed.start()
        self._p_write.start()
        self._p_servers.start()
        self._p_wait.start()

    def tearDown(self):
        self._p_wait.stop()
        self._p_servers.stop()
        self._p_write.stop()
        self._p_managed.stop()
        super().tearDown()

    def _acquire(self, sid, domain, gpus, workers=1, mem=0, ttl_s=0,
                 wait_s=0, group_id="default"):
        return imagehub._cluster_acquire(
            sid, domain, gpus, workers, mem, ttl_s, wait_s,
            group_id=group_id)

    def _release_lease(self, lease):
        with imagehub._cluster_cv:
            ok = imagehub._cluster_release_locked(
                lease["lease_id"], lease["epoch"])
            changed = (imagehub._cluster_dispatch_waiters_locked()
                       if ok else False)
        return ok, changed

    def _active_for_group(self, sid, domain, group_id):
        return [l for l in imagehub._cluster_leases.values()
                if l["server_id"] == sid and l["domain"] == domain
                and l.get("group_id", "default") == group_id
                and l["state"] == "active"]

    def _wait_until(self, pred, timeout=3.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if pred():
                return True
            time.sleep(0.01)
        return pred()

    def _start_acquire(self, *args, name=None, **kwargs):
        out = {}

        def run():
            try:
                out["lease"] = imagehub._cluster_acquire(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001 - 测试记录异常
                out["error"] = exc

        thread = threading.Thread(target=run, daemon=True, name=name)
        thread.start()
        return thread, out

    def _wait_entered_event(self, name):
        """等待线程进入 _cluster_cv.wait 的条件事件（替代固定 sleep 猜测）。"""
        ev = threading.Event()
        self._wait_events[name] = ev
        return ev

    def test_four_single_card_groups_across_servers_independent_release(self):
        """ai04/ai05 四张卡各自成独立单卡组，可逐组独立释放。"""
        a0 = self._acquire("ai04", "IMG", [0], group_id="ai04-g0")
        a1 = self._acquire("ai04", "IMG", [1], group_id="ai04-g1")
        b0 = self._acquire("ai05", "IMG", [0], group_id="ai05-g0")
        b1 = self._acquire("ai05", "IMG", [1], group_id="ai05-g1")
        leases = [a0, a1, b0, b1]
        self.assertEqual(len({l["lease_id"] for l in leases}), 4)
        self.assertEqual([l["gpus"] for l in leases],
                         [{0}, {1}, {0}, {1}])
        self.assertEqual([l["group_id"] for l in leases],
                         ["ai04-g0", "ai04-g1", "ai05-g0", "ai05-g1"])
        self.assertTrue(all(l["state"] == "active" for l in leases))
        # 每个服务器独立累计 epoch
        self.assertEqual((a0["epoch"], a1["epoch"]), (1, 2))
        self.assertEqual((b0["epoch"], b1["epoch"]), (1, 2))

        ok, _ = self._release_lease(a0)
        self.assertTrue(ok)
        self.assertEqual(a0["state"], "released")
        self.assertEqual(a1["state"], "active")
        self.assertEqual(b0["state"], "active")
        self.assertEqual(b1["state"], "active")
        self.assertEqual(imagehub._cluster_free_gpus("ai04"), [0, 2, 3])
        self.assertEqual(imagehub._cluster_free_gpus("ai05"), [2, 3])

        ok, _ = self._release_lease(b0)
        self.assertTrue(ok)
        self.assertEqual((a1["state"], b1["state"]), ("active", "active"))
        self.assertEqual(a1["gpus"], {1})
        self.assertEqual(b1["gpus"], {1})

    def test_two_two_card_groups_on_separate_servers_independent(self):
        """ai04:[0,1] 与 ai05:[0,1] 两个多卡组整组持有、整组释放。"""
        a = self._acquire("ai04", "IMG", [0, 1], group_id="pair-ai04")
        b = self._acquire("ai05", "IMG", [0, 1], group_id="pair-ai05")
        self.assertIsNot(a, b)
        self.assertEqual(a["gpus"], {0, 1})
        self.assertEqual(b["gpus"], {0, 1})
        self.assertTrue(all(l["state"] == "active" for l in (a, b)))

        self._release_lease(a)
        self.assertEqual(a["state"], "released")
        self.assertEqual(a["gpus"], {0, 1})
        self.assertEqual(b["state"], "active")
        self.assertEqual(b["gpus"], {0, 1})
        self.assertEqual(imagehub._cluster_free_gpus("ai04"), [0, 1, 2, 3])
        self.assertEqual(imagehub._cluster_free_gpus("ai05"), [2, 3])

    def test_two_same_machine_two_card_groups_independent(self):
        """同机两张两卡组（[0,1] 与 [2,3]）独立整组释放，无部分退租。"""
        g1 = self._acquire("ai04", "IMG", [0, 1], group_id="pair-a")
        g2 = self._acquire("ai04", "IMG", [2, 3], group_id="pair-b")
        self.assertNotEqual(g1["lease_id"], g2["lease_id"])
        self.assertEqual((g1["gpus"], g2["gpus"]), ({0, 1}, {2, 3}))

        self._release_lease(g1)
        self.assertEqual(g1["state"], "released")
        self.assertEqual(g1["gpus"], {0, 1})
        self.assertEqual(g2["state"], "active")
        self.assertEqual(g2["gpus"], {2, 3})
        self.assertEqual(imagehub._cluster_free_gpus("ai04"), [0, 1])

    def test_same_domain_different_groups_do_not_auto_union(self):
        """同域不同组不再自动并卡扩容；各自获得独立 lease_id 与卡集合。"""
        g1 = self._acquire("ai04", "IMG", [0], group_id="g1")
        g2 = self._acquire("ai04", "IMG", [1], group_id="g2")
        self.assertIsNot(g1, g2)
        self.assertNotEqual(g1["lease_id"], g2["lease_id"])
        self.assertEqual(g1["gpus"], {0})
        self.assertEqual(g2["gpus"], {1})
        self.assertEqual(g1["epoch"], 1)
        self.assertEqual(g2["epoch"], 2)
        active = [l for l in imagehub._cluster_leases.values()
                  if l["server_id"] == "ai04" and l["domain"] == "IMG"
                  and l["state"] == "active"]
        self.assertEqual(sorted(sorted(l["gpus"]) for l in active),
                         [[0], [1]])

    def test_multicard_missing_one_card_waits_then_grants_whole_group(self):
        """多卡缺一张时整组等待，不得先授予半组；释放后整组授予。"""
        holder = self._acquire("ai04", "IMG", [0], group_id="holder")
        thread, out = self._start_acquire(
            "ai04", "IMG", [0, 1], 1, 0, 0, 5, "multi")
        self.assertTrue(self._wait_until(
            lambda: len(imagehub._cluster_waiters) == 1))
        waiter = imagehub._cluster_waiters[0]
        self.assertEqual(waiter["group_id"], "multi")
        self.assertEqual(waiter["gpus"], {0, 1})
        self.assertIsNone(waiter["lease"])
        # 卡 1 空闲也不得部分授予或改写 waiter
        with imagehub._cluster_cv:
            imagehub._cluster_dispatch_waiters_locked()
        self.assertEqual(waiter["gpus"], {0, 1})
        self.assertIsNone(waiter["lease"])
        self.assertNotIn("lease", out)
        self.assertEqual(self._active_for_group("ai04", "IMG", "multi"), [])

        self._release_lease(holder)
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertNotIn("error", out)
        lease = out["lease"]
        self.assertEqual(lease["group_id"], "multi")
        self.assertEqual(lease["gpus"], {0, 1})
        self.assertEqual(lease["state"], "active")
        self.assertEqual(holder["state"], "released")

    def test_multicard_no_cross_server_composition(self):
        """ai04 与 ai05 各只剩一张卡时，两卡组不得跨机拼组，必须等待。"""
        h04 = self._acquire("ai04", "VID", [1], group_id="hold-ai04")
        h05 = self._acquire("ai05", "VID", [1], group_id="hold-ai05")
        with self.assertRaises(TimeoutError):
            self._acquire("ai04", "IMG", [0, 1], wait_s=0,
                          group_id="cross")
        self.assertEqual(self._active_for_group("ai04", "IMG", "cross"), [])
        self.assertEqual(
            [l for l in imagehub._cluster_leases.values()
             if l["server_id"] == "ai05"], [h05])

        thread, out = self._start_acquire(
            "ai04", "IMG", [0, 1], 1, 0, 0, 5, "cross")
        self.assertTrue(self._wait_until(
            lambda: any(w.get("group_id") == "cross"
                        for w in imagehub._cluster_waiters)))
        # 即使 ai05:0 空闲也不得用于 ai04 的两卡组
        with imagehub._cluster_cv:
            imagehub._cluster_dispatch_waiters_locked()
        self.assertNotIn("lease", out)
        self.assertEqual(self._active_for_group("ai04", "IMG", "cross"), [])
        self._release_lease(h04)
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(out["lease"]["gpus"], {0, 1})
        self.assertEqual(out["lease"]["server_id"], "ai04")
        self.assertEqual(h05["state"], "active")

    def test_single_card_groups_wait_and_wake_independently(self):
        """单卡租约组各自等待/唤醒，释放一张只唤醒等待该卡的先入组。"""
        holder = self._acquire("ai04", "IMG", [0], group_id="hold0")
        t1, out1 = self._start_acquire(
            "ai04", "IMG", [0], 1, 0, 0, 5, "w1")
        self.assertTrue(self._wait_until(
            lambda: len(imagehub._cluster_waiters) == 1))
        t2, out2 = self._start_acquire(
            "ai04", "IMG", [0], 1, 0, 0, 5, "w2")
        self.assertTrue(self._wait_until(
            lambda: len(imagehub._cluster_waiters) == 2))
        waiters = sorted(imagehub._cluster_waiters,
                         key=lambda w: w["enqueued_at"])
        self.assertEqual([w["group_id"] for w in waiters], ["w1", "w2"])
        self.assertNotEqual(waiters[0]["id"], waiters[1]["id"])
        self.assertEqual([w["gpus"] for w in waiters], [{0}, {0}])

        # 其它空闲卡的单卡组不受等待组影响，立即授予
        other = self._acquire("ai04", "IMG", [1], group_id="other-card")
        self.assertEqual(other["gpus"], {1})
        self.assertEqual(other["state"], "active")

        self._release_lease(holder)
        t1.join(timeout=3)
        self.assertFalse(t1.is_alive())
        self.assertEqual(out1["lease"]["group_id"], "w1")
        self.assertEqual(out1["lease"]["gpus"], {0})
        self.assertEqual(self._active_for_group("ai04", "IMG", "w2"), [])
        self.assertEqual(self._active_for_group("ai04", "IMG", "w1")[0],
                         out1["lease"])
        self.assertNotIn("lease", out2)

        self._release_lease(out1["lease"])
        t2.join(timeout=3)
        self.assertFalse(t2.is_alive())
        self.assertEqual(out2["lease"]["group_id"], "w2")
        self.assertEqual(out2["lease"]["gpus"], {0})

    def test_same_domain_waiters_not_merged_or_unioned(self):
        """同域不同组 waiter 独立保留各自 gpu 形状，不合并、不求并集。"""
        hold0 = self._acquire("ai04", "VID", [0], group_id="hold-v0")
        hold1 = self._acquire("ai04", "VID", [1], group_id="hold-v1")
        t1, out1 = self._start_acquire(
            "ai04", "IMG", [0], 1, 0, 0, 5, "i1")
        self.assertTrue(self._wait_until(
            lambda: len(imagehub._cluster_waiters) == 1))
        t2, out2 = self._start_acquire(
            "ai04", "IMG", [1], 1, 0, 0, 5, "i2")
        self.assertTrue(self._wait_until(
            lambda: len(imagehub._cluster_waiters) == 2))
        # 同组并发重试共享同组 waiter，不新增 waiter、不并集
        t3_entered = self._wait_entered_event("same-group-retry")
        t3, out3 = self._start_acquire(
            "ai04", "IMG", [0], 1, 0, 0, 5, "i1", name="same-group-retry")
        self.assertTrue(t3_entered.wait(timeout=2))
        self.assertEqual(len(imagehub._cluster_waiters), 2)
        by_group = {w["group_id"]: w for w in imagehub._cluster_waiters}
        self.assertEqual(set(by_group), {"i1", "i2"})
        self.assertEqual(by_group["i1"]["gpus"], {0})
        self.assertEqual(by_group["i2"]["gpus"], {1})
        self.assertNotEqual(by_group["i1"]["id"], by_group["i2"]["id"])

        # 只释放卡 1：i2 授予 [1]，i1/t3 仍等 [0]
        self._release_lease(hold1)
        t2.join(timeout=3)
        self.assertFalse(t2.is_alive())
        self.assertEqual(out2["lease"]["group_id"], "i2")
        self.assertEqual(out2["lease"]["gpus"], {1})
        self.assertNotIn("lease", out1)
        self.assertNotIn("lease", out3)
        self.assertEqual(self._active_for_group("ai04", "IMG", "i1"), [])

        self._release_lease(hold0)
        t1.join(timeout=3)
        t3.join(timeout=3)
        self.assertFalse(t1.is_alive())
        self.assertFalse(t3.is_alive())
        self.assertEqual(out1["lease"]["group_id"], "i1")
        self.assertEqual(out1["lease"]["gpus"], {0})
        self.assertIs(out3["lease"], out1["lease"])

    def test_same_group_wait_shape_mismatch_atomic(self):
        """同组等待期间形状变化必须原子 400，原 waiter/租约不变。"""
        holder = self._acquire("ai04", "IMG", [0], group_id="holder")
        thread, out = self._start_acquire(
            "ai04", "IMG", [0], 1, 0, 0, 5, "wait-g")
        self.assertTrue(self._wait_until(
            lambda: len(imagehub._cluster_waiters) == 1))
        waiter = imagehub._cluster_waiters[0]
        waiter_before = copy.deepcopy(waiter)
        for gpus, workers, mem in (([0, 1], 1, 0), ([0], 2, 0),
                                   ([0], 1, 64)):
            with self.subTest(gpus=gpus, workers=workers, mem=mem):
                with self.assertRaises(ValueError):
                    self._acquire("ai04", "IMG", gpus, workers, mem, 5, 0,
                                  "wait-g")
                self.assertEqual(waiter, waiter_before)
        self.assertEqual(self._active_for_group("ai04", "IMG", "wait-g"), [])
        self._release_lease(holder)
        thread.join(timeout=3)
        self.assertEqual(out["lease"]["gpus"], {0})
        self.assertEqual(out["lease"]["workers"], 1)
        self.assertEqual(out["lease"]["mem_budget_mb"], 0)

    def test_same_group_retry_idempotent_and_shape_mismatch_atomic(self):
        """同组同形状幂等返回同 lease_id/epoch；不同形状原子拒绝且不改旧租约。"""
        lease = self._acquire("ai04", "IMG", [0, 1], 2, 128, 60, 0,
                              "g1")
        original = copy.deepcopy(lease)
        writes_before = len(self.writes)
        # 0.40.9 起复用租约只单调延长 TTL；更短 TTL 不缩短、不写库。
        again = self._acquire("ai04", "IMG", [1, 0], 2, 128, 30, 0,
                              "g1")
        self.assertIs(again, lease)
        self.assertEqual(again["lease_id"], original["lease_id"])
        self.assertEqual(again["epoch"], original["epoch"])
        self.assertEqual(again["gpus"], {0, 1})
        self.assertEqual(again["workers"], 2)
        self.assertEqual(again["mem_budget_mb"], 128)
        self.assertEqual(again["expires_at"], original["expires_at"])
        self.assertEqual(len(self.writes), writes_before)

        variants = [
            ([0], 2, 128),
            ([0, 1], 1, 128),
            ([0, 1], 2, 64),
            ([0, 1, 2], 2, 128),
        ]
        for gpus, workers, mem in variants:
            with self.subTest(gpus=gpus, workers=workers, mem=mem):
                with self.assertRaises(ValueError):
                    self._acquire("ai04", "IMG", gpus, workers, mem, 60, 0,
                                  "g1")
                self.assertEqual(lease, original)
                self.assertEqual(len(self.writes), writes_before)
        self.assertEqual(len(self._active_for_group("ai04", "IMG", "g1")), 1)

        # 不同组可共存但同卡冲突：g2 申请同卡等待/超时，申请其它空闲卡成功
        with self.assertRaises(TimeoutError):
            self._acquire("ai04", "IMG", [0], 1, 0, 0, 0, "g2")
        self.assertEqual(self._active_for_group("ai04", "IMG", "g2"), [])
        self.assertEqual(lease, original)
        other = self._acquire("ai04", "IMG", [2], 1, 0, 0, 0, "g2")
        self.assertEqual(other["gpus"], {2})
        self.assertEqual(other["group_id"], "g2")
        self.assertNotEqual(other["lease_id"], lease["lease_id"])

    def test_group_id_validation_and_default(self):
        """group_id 缺省 default；合法格式 1~64 位且首字符字母数字。"""
        self.assertEqual(imagehub._cluster_group_id(None), "default")
        self.assertEqual(imagehub._cluster_group_id("a"), "a")
        self.assertEqual(imagehub._cluster_group_id("A.b_c-d1"),
                         "A.b_c-d1")
        self.assertEqual(imagehub._cluster_group_id("a" * 64), "a" * 64)
        bad_values = ["", "-bad", ".bad", "_bad", "a b", "a/b", "中文",
                      "a" * 65, 123, True, ["x"]]
        for bad in bad_values:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    imagehub._cluster_group_id(bad)
        with self.assertRaises(ValueError):
            self._acquire("ai04", "IMG", [0], group_id="-bad")
        self.assertEqual(imagehub._cluster_leases, {})
        self.assertEqual(self.writes, [])

    def test_group_id_in_grant_and_observation(self):
        """授予与观测视图返回 group_id，旧无字段租约/waiter 归一为 default。"""
        lease = imagehub._cluster_grant(
            "ai04", "IMG", {0}, 1, 0, 60, group_id="g-obs")
        self.assertEqual(lease["group_id"], "g-obs")
        default_lease = self._acquire("ai04", "IMG", [1])
        self.assertEqual(default_lease["group_id"], "default")
        imagehub._cluster_waiters.append({
            "id": "req-obs", "server_id": "ai05", "domain": "IMG",
            "gpus": {0}, "workers": 1, "mem": 0,
            "enqueued_at": time.time(), "lease": None, "ttl_s": 60,
            "group_id": "g-waiter"})
        imagehub._cluster_waiters.append({
            "id": "req-legacy", "server_id": "ai05", "domain": "VID",
            "gpus": {1}, "workers": 1, "mem": 0,
            "enqueued_at": time.time() + 0.001, "lease": None,
            "ttl_s": 60})
        snap = imagehub._cluster_observation_snapshot()
        by_id = {l["lease_id"]: l for l in snap["leases"]}
        self.assertEqual(by_id[lease["lease_id"]]["group_id"], "g-obs")
        self.assertEqual(by_id[default_lease["lease_id"]]["group_id"],
                         "default")
        waiting = {w["id"]: w for w in snap["waiting"]}
        self.assertEqual(waiting["req-obs"]["group_id"], "g-waiter")
        self.assertEqual(waiting["req-legacy"]["group_id"], "default")

    def test_other_server_same_gpu_independent_and_new_groups(self):
        """另一服务器相同 GPU 编号互不影响；本机不同组独立。"""
        a0 = self._acquire("ai04", "IMG", [0], group_id="a0")
        b0 = self._acquire("ai05", "IMG", [0], group_id="b0")
        self.assertIsNot(a0, b0)
        self.assertEqual((a0["gpus"], b0["gpus"]), ({0}, {0}))
        # ai05 已有 GPU0 的情况下，同服务器新组可拿 GPU1
        b1 = self._acquire("ai05", "IMG", [1], group_id="b1")
        self.assertEqual(b1["gpus"], {1})
        self.assertEqual(b0["gpus"], {0})
        self.assertEqual(a0["state"], "active")

    def test_multicard_ttl_unknown_and_release_whole_group(self):
        """多卡组 TTL 到期整组转 unknown 继续占卡；释放整组后才回填。"""
        lease = self._acquire("ai04", "IMG", [0, 1], ttl_s=60,
                              group_id="ttl-multi")
        lease["expires_at"] = time.time() - 1
        imagehub._cluster_sweep_once()
        self.assertEqual(lease["state"], "unknown")
        self.assertEqual(imagehub._cluster_free_gpus("ai04"), [2, 3])
        # 同域未知租约期间任何新 acquire 立即 400，不入队
        for gid in ("new-g", "ttl-multi"):
            with self.subTest(gid=gid):
                with self.assertRaises(ValueError):
                    self._acquire("ai04", "IMG", [2], wait_s=0,
                                  group_id=gid)
        self.assertEqual(imagehub._cluster_waiters, [])
        self.assertEqual(lease["state"], "unknown")
        # 显式释放整组后卡全部回填
        ok, _ = self._release_lease(lease)
        self.assertTrue(ok)
        self.assertEqual(lease["state"], "released")
        self.assertEqual(lease["gpus"], {0, 1})
        self.assertEqual(imagehub._cluster_free_gpus("ai04"), [0, 1, 2, 3])
        new = self._acquire("ai04", "IMG", [2], group_id="new-g")
        self.assertEqual(new["gpus"], {2})

    def test_same_domain_unknown_blocks_active_group_idempotent_acquire(self):
        """Important1：同域 unknown/draining/expired 检查先于同组 active 幂等复用。

        g1 active GPU0 + g2 unknown GPU1 时，g1 同形状 acquire 必须立即 400，
        租约、epoch 与等待队列保持完全不变。
        """
        g1 = self._acquire("ai04", "IMG", [0], group_id="g1")
        holder_vid = self._acquire("ai04", "VID", [2], group_id="vid-hold")
        g3_entered = self._wait_entered_event("g3-waiter")
        t3, out3 = self._start_acquire(
            "ai04", "IMG", [2], 1, 0, 0, 5, "g3", name="g3-waiter")
        self.assertTrue(g3_entered.wait(timeout=2))
        g2 = imagehub._cluster_grant(
            "ai04", "IMG", {1}, 1, 0, 60, group_id="g2")
        g2["state"] = "unknown"
        leases_before = copy.deepcopy(imagehub._cluster_leases)
        waiters_before = copy.deepcopy(imagehub._cluster_waiters)
        epoch_before = copy.deepcopy(imagehub._cluster_epoch)
        writes_before = len(self.writes)

        with self.assertRaises(ValueError):
            self._acquire("ai04", "IMG", [0], group_id="g1")
        self.assertEqual(imagehub._cluster_leases, leases_before)
        self.assertEqual(imagehub._cluster_waiters, waiters_before)
        self.assertEqual(imagehub._cluster_epoch, epoch_before)
        self.assertEqual(len(self.writes), writes_before)
        self.assertEqual(g1["state"], "active")
        self.assertEqual(g2["state"], "unknown")
        self.assertNotIn("lease", out3)

        # 清理：释放 unknown g2 与占用卡 2 的 VID，让等待线程正常结束
        with imagehub._cluster_cv:
            self.assertTrue(imagehub._cluster_release_locked(
                g2["lease_id"], g2["epoch"]))
            self.assertTrue(imagehub._cluster_release_locked(
                holder_vid["lease_id"], holder_vid["epoch"]))
            imagehub._cluster_dispatch_waiters_locked()
        t3.join(timeout=3)
        self.assertFalse(t3.is_alive())
        self.assertEqual(out3["lease"]["group_id"], "g3")
        self.assertEqual(out3["lease"]["gpus"], {2})

    def test_shared_waiter_survives_short_timeout_subscriber(self):
        """Important2：短超时订阅者离开不得删除仍被长超时订阅者使用的 waiter。"""
        holder = self._acquire("ai04", "IMG", [0], group_id="hold-shared")
        a_entered = self._wait_entered_event("sub-a")
        ta, outa = self._start_acquire(
            "ai04", "IMG", [0], 1, 0, 0, 1, "shared-waiter", name="sub-a")
        self.assertTrue(a_entered.wait(timeout=2))
        self.assertEqual(len(imagehub._cluster_waiters), 1)
        waiter = imagehub._cluster_waiters[0]
        b_entered = self._wait_entered_event("sub-b")
        tb, outb = self._start_acquire(
            "ai04", "IMG", [0], 1, 0, 0, 5, "shared-waiter", name="sub-b")
        self.assertTrue(b_entered.wait(timeout=2))

        # A 短超时先离开；waiter 必须继续保留给 B
        ta.join(timeout=3)
        self.assertFalse(ta.is_alive())
        self.assertIsInstance(outa.get("error"), TimeoutError)
        self.assertNotIn("lease", outa)
        self.assertIn(waiter, imagehub._cluster_waiters)
        self.assertIsNone(waiter["lease"])

        # 中途释放 GPU：B 必须被唤醒并拿到完整租约
        self._release_lease(holder)
        tb.join(timeout=3)
        self.assertFalse(tb.is_alive())
        self.assertNotIn("error", outb)
        lease = outb["lease"]
        self.assertEqual(lease["group_id"], "shared-waiter")
        self.assertEqual(lease["gpus"], {0})
        self.assertIs(self._active_for_group(
            "ai04", "IMG", "shared-waiter")[0], lease)
        self.assertNotIn(waiter, imagehub._cluster_waiters)

    def test_shared_waiter_grant_returns_same_lease_to_all_subscribers(self):
        """同组共享 waiter 授予后所有订阅者读取同一 lease_id/epoch。"""
        holder = self._acquire("ai04", "IMG", [1], group_id="hold-shared2")
        e1 = self._wait_entered_event("sub-1")
        t1, out1 = self._start_acquire(
            "ai04", "IMG", [1], 1, 0, 0, 5, "shared-grant", name="sub-1")
        self.assertTrue(e1.wait(timeout=2))
        e2 = self._wait_entered_event("sub-2")
        t2, out2 = self._start_acquire(
            "ai04", "IMG", [1], 1, 0, 0, 5, "shared-grant", name="sub-2")
        self.assertTrue(e2.wait(timeout=2))
        self.assertEqual(len(imagehub._cluster_waiters), 1)
        waiter = imagehub._cluster_waiters[0]

        self._release_lease(holder)
        t1.join(timeout=3)
        t2.join(timeout=3)
        self.assertFalse(t1.is_alive())
        self.assertFalse(t2.is_alive())
        self.assertNotIn("error", out1)
        self.assertNotIn("error", out2)
        l1, l2 = out1["lease"], out2["lease"]
        self.assertIs(l1, l2)
        self.assertEqual(l1["lease_id"], l2["lease_id"])
        self.assertEqual(l1["epoch"], l2["epoch"])
        self.assertEqual((l1["group_id"], l1["gpus"]),
                         ("shared-grant", {1}))
        self.assertNotIn(waiter, imagehub._cluster_waiters)

    def test_shared_waiter_second_subscriber_never_returns_released_lease(self):
        """Round2：首个订阅者授予后立即释放时，第二订阅者不得返回已释放租约。

        通过替换第二订阅者的 _cluster_cv.wait：释放条件锁并停在 Event 上，
        由主线程在首个订阅者释放租约后才放行其重新抢锁返回，消除概率竞态。
        """
        holder = self._acquire("ai04", "IMG", [0], group_id="hold-r2")
        a_entered = threading.Event()
        b_entered = threading.Event()
        allow_b = threading.Event()
        real_wait = self._real_cluster_wait

        def fake_wait(timeout=None):
            name = threading.current_thread().name
            if name == "round2-a":
                a_entered.set()
                return real_wait(timeout)
            if name == "round2-b":
                b_entered.set()
                imagehub._cluster_cv.release()
                allow_b.wait(timeout=5)
                imagehub._cluster_cv.acquire()
                return True
            return real_wait(timeout)

        ta = tb = None
        outa = outb = {}
        try:
            with mock.patch.object(imagehub._cluster_cv, "wait",
                                   side_effect=fake_wait):
                ta, outa = self._start_acquire(
                    "ai04", "IMG", [0], 1, 0, 0, 5, "round2-g",
                    name="round2-a")
                self.assertTrue(a_entered.wait(timeout=2))
                tb, outb = self._start_acquire(
                    "ai04", "IMG", [0], 1, 0, 0, 5, "round2-g",
                    name="round2-b")
                self.assertTrue(b_entered.wait(timeout=2))
                # 释放原持有者：waiter 被授予，A 醒来，B 被停在 allow_b
                self._release_lease(holder)
                ta.join(timeout=3)
                self.assertFalse(ta.is_alive())
                self.assertNotIn("error", outa)
                lease_a = outa["lease"]
                self.assertEqual(lease_a["state"], "active")
                self.assertEqual(lease_a["gpus"], {0})
                epoch_before = copy.deepcopy(imagehub._cluster_epoch)
                # 首个订阅者在 B 重新抢锁前释放该租约
                self._release_lease(lease_a)
                self.assertEqual(lease_a["state"], "released")
                allow_b.set()
                tb.join(timeout=3)
                self.assertFalse(tb.is_alive())
            self.assertEqual(imagehub._cluster_leases[lease_a["lease_id"]]
                             ["state"], "released")
            self.assertNotIn("lease", outb)
            self.assertIsInstance(outb.get("error"), TimeoutError)
            self.assertEqual(imagehub._cluster_epoch, epoch_before)
            self.assertEqual(self._active_for_group(
                "ai04", "IMG", "round2-g"), [])
            self.assertFalse([
                w for w in imagehub._cluster_waiters
                if w.get("group_id") == "round2-g"])
        finally:
            allow_b.set()
            for thread in (ta, tb):
                if thread is not None and thread.is_alive():
                    thread.join(timeout=3)

    def test_granted_waiter_still_in_queue_not_reused_after_release(self):
        """已授予但订阅者尚未移除的旧 waiter 不得被同组新 acquire 复用。"""
        old = self._acquire("ai04", "IMG", [0], group_id="gw")
        self._release_lease(old)
        self.assertEqual(old["state"], "released")
        stale = {
            "id": "req-stale", "server_id": "ai04", "domain": "IMG",
            "group_id": "gw", "gpus": {0}, "workers": 1, "mem": 0,
            "enqueued_at": time.time() - 1, "lease": old, "ttl_s": 60,
            "refs": 1,
        }
        imagehub._cluster_waiters.append(stale)
        new = self._acquire("ai04", "IMG", [0], group_id="gw")
        self.assertIsNot(new, old)
        self.assertEqual(new["state"], "active")
        self.assertEqual(new["gpus"], {0})
        self.assertEqual(new["group_id"], "gw")
        self.assertNotEqual(new["lease_id"], old["lease_id"])

    def test_dispatch_grant_write_failure_preserves_waiters_epoch_and_cards(self):
        """dispatch 授予写库失败不得改动 waiter 列表/顺序、epoch 或租约卡状态。"""
        now = time.time()
        w_new = {
            "id": "req-new", "server_id": "ai04", "domain": "IMG",
            "group_id": "wg-new", "gpus": {2}, "workers": 1, "mem": 0,
            "enqueued_at": now, "lease": None, "ttl_s": 60, "refs": 1,
        }
        w_old = {
            "id": "req-old", "server_id": "ai04", "domain": "IMG",
            "group_id": "wg-old", "gpus": {1}, "workers": 1, "mem": 0,
            "enqueued_at": now - 10, "lease": None, "ttl_s": 60, "refs": 1,
        }
        # 故意乱序放入，验证失败分支不会原地 sort 改变 waiter 状态
        imagehub._cluster_waiters[:] = [w_new, w_old]
        waiters_before = copy.deepcopy(imagehub._cluster_waiters)
        leases_before = copy.deepcopy(imagehub._cluster_leases)
        epoch_before = copy.deepcopy(imagehub._cluster_epoch)
        imagehub._cluster_write_lease.side_effect = RuntimeError("db down")
        with imagehub._cluster_cv:
            with self.assertRaises(RuntimeError):
                imagehub._cluster_dispatch_waiters_locked()
        self.assertEqual(imagehub._cluster_waiters, waiters_before)
        self.assertEqual(imagehub._cluster_leases, leases_before)
        self.assertEqual(imagehub._cluster_epoch, epoch_before)
        self.assertIsNone(w_old["lease"])
        self.assertIsNone(w_new["lease"])

        # 恢复写库后按 FCFS 授予，epoch 仅在写成功后推进
        imagehub._cluster_write_lease.side_effect = (
            lambda lease: self.writes.append(copy.deepcopy(lease)))
        with imagehub._cluster_cv:
            self.assertTrue(imagehub._cluster_dispatch_waiters_locked())
        self.assertEqual(w_old["lease"]["epoch"], 1)
        self.assertEqual(w_new["lease"]["epoch"], 2)
        self.assertEqual(w_old["lease"]["group_id"], "wg-old")
        self.assertEqual(w_new["lease"]["group_id"], "wg-new")
        self.assertEqual(w_old["lease"]["gpus"], {1})
        self.assertEqual(w_new["lease"]["gpus"], {2})

    def test_multicard_renew_extends_whole_group_expiry(self):
        """多卡租约 renew 只续整个组，不改形状/卡集合/group_id。"""
        lease = self._acquire(
            "ai04", "IMG", [0, 1], 2, 128, 60, 0, "renew-pair")
        old_exp = lease["expires_at"]
        writes_before = len(self.writes)
        with mock.patch.object(imagehub, "_require_admin", return_value=None):
            res = imagehub.api_cluster_renew(
                {"lease_id": lease["lease_id"], "domain": "IMG",
                 "epoch": lease["epoch"], "ttl_s": 900}, None)
        self.assertTrue(res["ok"])
        self.assertGreater(lease["expires_at"], old_exp)
        self.assertEqual(lease["gpus"], {0, 1})
        self.assertEqual((lease["workers"], lease["mem_budget_mb"]),
                         (2, 128))
        self.assertEqual(lease["group_id"], "renew-pair")
        self.assertEqual(lease["state"], "active")
        self.assertEqual(len(self.writes), writes_before + 1)
        self.assertEqual(self.writes[-1]["lease_id"], lease["lease_id"])
        self.assertEqual(self.writes[-1]["group_id"], "renew-pair")
        self.assertEqual(self.writes[-1]["gpus"], {0, 1})

    def test_old_expand_conflict_with_other_domain_rejected(self):
        """旧自动扩容冲突场景：同组形状变化拒绝，旧租约保持原样；跨域占卡无法绕过。"""
        img = self._acquire("local", "IMG", [0])
        original = copy.deepcopy(img)
        vid = self._acquire("local", "VID", [1], group_id="vid-1")
        # 同组追加被其它域占用的卡：形状不一致直接 400，不并集
        with self.assertRaises(ValueError):
            self._acquire("local", "IMG", [0, 1])
        self.assertEqual(img, original)
        # 新组申请已被其它域占用的卡：等待超时，不抢占
        with self.assertRaises(TimeoutError):
            self._acquire("local", "IMG", [1], wait_s=0, group_id="img-2")
        self.assertEqual(vid["state"], "active")
        self.assertEqual(vid["gpus"], {1})

    def test_new_group_write_failure_preserves_original_lease(self):
        """写库失败不发布新组，也不改变旧租约的卡、并发、内存、TTL 与 epoch。"""
        lease = self._acquire("local", "IMG", [0], 1, 0, 60)
        original = copy.deepcopy(lease)
        epoch_before = copy.deepcopy(imagehub._cluster_epoch)
        writes_before = len(self.writes)
        imagehub._cluster_write_lease.side_effect = RuntimeError("db down")
        with self.assertRaises(RuntimeError):
            self._acquire("local", "IMG", [1], workers=2, mem=123, ttl_s=60,
                          group_id="new-g")
        self.assertEqual(lease, original)
        self.assertEqual(self._active_for_group("local", "IMG", "new-g"), [])
        self.assertEqual(len(imagehub._cluster_leases), 1)
        self.assertEqual(imagehub._cluster_epoch, epoch_before)
        self.assertEqual(len(self.writes), writes_before)
        # 同组幂等重试不写库，仍返回旧租约
        same = self._acquire("local", "IMG", [0], 1, 0, 999)
        self.assertIs(same, lease)


class ClusterLeaseGroupPersistenceTests(_TempDBTestCase):
    """group_id 持久化、旧行迁移 default、重启恢复同组幂等。"""

    LEGACY_DDL = (
        "CREATE TABLE cluster_leases("
        "lease_id TEXT PRIMARY KEY, server_id TEXT, domain TEXT, "
        "gpus TEXT, workers INTEGER, mem_budget_mb INTEGER, "
        "epoch BIGINT, state TEXT, "
        "expires_at DOUBLE PRECISION, created DOUBLE PRECISION, "
        "updated DOUBLE PRECISION)")

    def setUp(self):
        super().setUp()
        self._managed = {"ai04": [0, 1, 2, 3], "ai05": [0, 1, 2, 3]}
        self._servers = [
            {"id": sid, "address": f"10.0.0.{i + 4}", "enabled": True,
             "drain": False,
             "domains": {"IMG": {"enabled": True},
                         "VID": {"enabled": True}}}
            for i, sid in enumerate(("ai04", "ai05"))
        ]
        self._p_managed = mock.patch.object(
            imagehub, "_cluster_managed",
            side_effect=lambda sid: list(self._managed.get(str(sid), [])))
        self._p_sweep = mock.patch.object(
            imagehub, "_cluster_sweep_loop", return_value=None)
        self._p_servers = mock.patch.dict(
            imagehub._settings, {"servers": self._servers}, clear=False)
        self._p_managed.start()
        self._p_sweep.start()
        self._p_servers.start()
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

    def _restart(self):
        imagehub._cluster_leases.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_ready = False
        imagehub._cluster_sweeper = None
        imagehub._cluster_ensure()

    def _drop_to_legacy_table(self):
        conn = imagehub.db()
        try:
            conn.execute("DROP TABLE IF EXISTS cluster_leases")
            conn.execute(self.LEGACY_DDL)
            conn.commit()
        finally:
            conn.close()

    def _insert_legacy(self, lease_id, server_id, domain, epoch, state,
                       gpus=(), expires_at=0.0):
        now = time.time()
        conn = imagehub.db()
        try:
            conn.execute(
                "INSERT INTO cluster_leases(lease_id,server_id,domain,gpus,"
                "workers,mem_budget_mb,epoch,state,expires_at,created,updated) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (lease_id, server_id, domain, json.dumps(list(gpus)), 2, 64,
                 epoch, state, expires_at, now, now))
            conn.commit()
        finally:
            conn.close()

    def _row(self, lease_id):
        conn = imagehub.db()
        try:
            return conn.execute(
                "SELECT group_id,gpus,workers,mem_budget_mb,epoch,state "
                "FROM cluster_leases WHERE lease_id=?",
                (lease_id,)).fetchone()
        finally:
            conn.close()

    def test_opengauss_group_id_migration_explicit_and_idempotent(self):
        """openGauss 迁移显式使用 ADD COLUMN IF NOT EXISTS group_id ... default。"""
        statements = []

        class _Recorder:
            rowcount = 1

            def execute(self, sql, *args):
                statements.append(sql)
                return self

            def fetchall(self):
                return []

            def commit(self):
                pass

            def close(self):
                pass

        recorder = _Recorder()
        with mock.patch.object(imagehub, "_pg_enabled", return_value=True), \
                mock.patch.object(imagehub, "db", return_value=recorder), \
                mock.patch.object(imagehub, "_cluster_sweep_loop",
                                  return_value=None):
            for _ in range(2):
                imagehub._cluster_leases.clear()
                imagehub._cluster_epoch.clear()
                imagehub._cluster_ready = False
                imagehub._cluster_sweeper = None
                imagehub._cluster_ensure()
        migrations = [s for s in statements
                      if "ADD COLUMN" in s and "group_id" in s]
        self.assertEqual(len(migrations), 2)
        for sql in migrations:
            self.assertIn(
                "ALTER TABLE cluster_leases ADD COLUMN IF NOT EXISTS", sql)
            self.assertIn("group_id TEXT NOT NULL DEFAULT 'default'", sql)
        self.assertFalse([
            s for s in statements
            if "UPDATE cluster_leases" in s and "group_id" in s])

    def test_legacy_rows_migrate_to_default_and_restore_idempotent(self):
        self._drop_to_legacy_table()
        future = time.time() + 600
        self._insert_legacy("lease-old-active", "ai04", "IMG", 5, "active",
                            gpus=(0, 1), expires_at=future)
        self._insert_legacy("lease-old-rel", "ai04", "IMG", 7, "released",
                            gpus=(2,))
        self._restart()

        conn = imagehub.db()
        try:
            columns = [r[1] for r in conn.execute(
                "PRAGMA table_info(cluster_leases)").fetchall()]
            rows = dict(conn.execute(
                "SELECT lease_id, group_id FROM cluster_leases").fetchall())
        finally:
            conn.close()
        self.assertIn("group_id", columns)
        self.assertEqual(rows["lease-old-active"], "default")
        self.assertEqual(rows["lease-old-rel"], "default")

        lease = imagehub._cluster_leases.get("lease-old-active")
        self.assertIsNotNone(lease)
        self.assertEqual(lease["group_id"], "default")
        self.assertEqual(lease["gpus"], {0, 1})
        self.assertEqual(lease["state"], "active")
        self.assertEqual(imagehub._cluster_epoch["ai04"], 7)
        self.assertNotIn("lease-old-rel", imagehub._cluster_leases)

        # 旧行恢复同组 default 幂等；形状变化 400 且不改旧行
        same = imagehub._cluster_acquire(
            "ai04", "IMG", [1, 0], 2, 64, 300, 0)
        self.assertIs(same, lease)
        self.assertEqual(same["lease_id"], "lease-old-active")
        self.assertEqual(same["epoch"], 5)
        before = self._row("lease-old-active")
        with self.assertRaises(ValueError):
            imagehub._cluster_acquire("ai04", "IMG", [0], 2, 64, 300, 0)
        self.assertIs(imagehub._cluster_leases["lease-old-active"], lease)
        self.assertEqual(self._row("lease-old-active"), before)
        with self.assertRaises(TimeoutError):
            imagehub._cluster_acquire(
                "ai04", "IMG", [0], 1, 0, 0, 0, group_id="other")
        self.assertIs(imagehub._cluster_leases["lease-old-active"], lease)
        # 其它组可用未占用卡并有更高 epoch
        other = imagehub._cluster_acquire(
            "ai04", "IMG", [2], 1, 0, 0, 0, group_id="other")
        self.assertEqual(other["group_id"], "other")
        self.assertEqual(other["gpus"], {2})
        self.assertEqual(other["epoch"], 8)

    def test_group_id_persisted_and_restart_recovery_idempotent(self):
        pair = imagehub._cluster_acquire(
            "ai04", "IMG", [0, 1], 2, 128, 600, 0,
            group_id="gpu-pair-1")
        single = imagehub._cluster_acquire(
            "ai04", "IMG", [2], 1, 0, 600, 0,
            group_id="gpu-single-2")
        default_lease = imagehub._cluster_acquire(
            "ai05", "IMG", [0], 1, 0, 600, 0)
        self.assertEqual(self._row(pair["lease_id"]),
                         ("gpu-pair-1", "[0, 1]", 2, 128,
                          pair["epoch"], "active"))
        self.assertEqual(self._row(single["lease_id"])[0], "gpu-single-2")
        self.assertEqual(self._row(default_lease["lease_id"])[0], "default")
        pair_expiry = pair["expires_at"]

        self._restart()
        restored = imagehub._cluster_leases
        self.assertEqual(len(restored), 3)
        rp = restored[pair["lease_id"]]
        self.assertEqual(rp["group_id"], "gpu-pair-1")
        self.assertEqual(rp["gpus"], {0, 1})
        self.assertEqual((rp["workers"], rp["mem_budget_mb"]), (2, 128))
        self.assertEqual(rp["epoch"], pair["epoch"])
        self.assertEqual(rp["state"], "active")
        rs = restored[single["lease_id"]]
        self.assertEqual((rs["group_id"], rs["gpus"]),
                         ("gpu-single-2", {2}))
        rd = restored[default_lease["lease_id"]]
        self.assertEqual((rd["group_id"], rd["gpus"]), ("default", {0}))
        self.assertEqual(imagehub._cluster_epoch["ai04"],
                         max(pair["epoch"], single["epoch"]))

        # 重启后同组同形状幂等（不重复授予、更短 TTL 不缩短）
        again = imagehub._cluster_acquire(
            "ai04", "IMG", [1, 0], 2, 128, 10, 0,
            group_id="gpu-pair-1")
        self.assertIs(again, rp)
        self.assertEqual(again["lease_id"], pair["lease_id"])
        self.assertEqual(again["epoch"], pair["epoch"])
        self.assertEqual(again["expires_at"], pair_expiry)
        again_single = imagehub._cluster_acquire(
            "ai04", "IMG", [2], 1, 0, 10, 0,
            group_id="gpu-single-2")
        self.assertIs(again_single, rs)
        again_default = imagehub._cluster_acquire(
            "ai05", "IMG", [0], 1, 0, 10, 0)
        self.assertIs(again_default, rd)

        # 同组形状变化原子 400，原数据库行与内存不变
        row_before = self._row(pair["lease_id"])
        with self.assertRaises(ValueError):
            imagehub._cluster_acquire(
                "ai04", "IMG", [0], 2, 128, 600, 0,
                group_id="gpu-pair-1")
        self.assertIs(imagehub._cluster_leases[pair["lease_id"]], rp)
        self.assertEqual(self._row(pair["lease_id"]), row_before)
        self.assertEqual(
            len([l for l in imagehub._cluster_leases.values()
                 if l["server_id"] == "ai04" and l["domain"] == "IMG"
                 and l["group_id"] == "gpu-pair-1"
                 and l["state"] == "active"]), 1)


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
