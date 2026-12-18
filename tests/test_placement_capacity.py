"""Task10 容量语义：中心在途 placement 计入组占用，按组容量共享不可变热租约组。"""
import asyncio
import copy
import os
import tempfile
import time
import unittest
from collections import Counter
from unittest import mock

import app as imagehub  # noqa: E402
import placement  # noqa: E402
import placement_runtime  # noqa: E402

PG_ENV = ("IMAGEHUB_PG_HOST", "IMAGEHUB_PG_PORT", "IMAGEHUB_PG_USER",
          "IMAGEHUB_PG_PASSWORD", "IMAGEHUB_PG_DB", "IMAGEHUB_PG_SCHEMA",
          "IMAGEHUB_PG_DSN")
MODEL = "qwen3-asr-1.7b"


class CapacityBase(unittest.TestCase):
    def setUp(self):
        self._old_db = imagehub.DB_PATH
        self._old_schema = imagehub._schema_ready
        self._old_cluster_ready = imagehub._cluster_ready
        self._old_sweeper = imagehub._cluster_sweeper
        self._old_settings = copy.deepcopy(imagehub._settings)
        self._old_leases = copy.deepcopy(imagehub._cluster_leases)
        self._old_waiters = copy.deepcopy(imagehub._cluster_waiters)
        self._old_epoch = copy.deepcopy(imagehub._cluster_epoch)
        self._old_status = copy.deepcopy(imagehub._cluster_status)
        self._old_shapes = copy.deepcopy(imagehub._cluster_lease_shapes)
        with imagehub._agent_status_lock:
            self._old_agent = copy.deepcopy(imagehub._agent_status)
        self._old_pg = {k: os.environ.get(k) for k in PG_ENV}
        for k in PG_ENV:
            os.environ.pop(k, None)
        self._tmpdir = tempfile.TemporaryDirectory(prefix="placement-capacity-")
        imagehub.DB_PATH = os.path.join(self._tmpdir.name, "imagehub.db")
        imagehub._schema_ready = False
        imagehub._cluster_ready = False
        imagehub._cluster_sweeper = None
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_status.clear()
        imagehub._cluster_lease_shapes.clear()
        imagehub._cluster_placement_reset_state()
        with imagehub._agent_status_lock:
            imagehub._agent_status.clear()
        imagehub._settings.clear()
        imagehub._settings.update({
            "servers": [], "reserved_gpus": [], "local_domains": {},
            "img_models": {}, "tts_models": {}, "asr_models": {},
            "local_agent_token_hash": "", "queue_limit": 500,
            "queue_timeout": 5,
        })
        self._p = mock.patch.object(
            imagehub, "_cluster_sweep_loop", return_value=None)
        self._p.start()
        imagehub._cluster_ensure()

    def tearDown(self):
        self._p.stop()
        imagehub._cluster_placement_reset_state()
        imagehub._cluster_leases.clear()
        imagehub._cluster_leases.update(self._old_leases)
        imagehub._cluster_waiters[:] = self._old_waiters
        imagehub._cluster_epoch.clear()
        imagehub._cluster_epoch.update(self._old_epoch)
        imagehub._cluster_status.clear()
        imagehub._cluster_status.update(self._old_status)
        imagehub._cluster_lease_shapes.clear()
        imagehub._cluster_lease_shapes.update(self._old_shapes)
        imagehub._cluster_ready = self._old_cluster_ready
        imagehub._cluster_sweeper = self._old_sweeper
        with imagehub._agent_status_lock:
            imagehub._agent_status.clear()
            imagehub._agent_status.update(self._old_agent)
        imagehub._settings.clear()
        imagehub._settings.update(self._old_settings)
        imagehub._schema_ready = self._old_schema
        imagehub.DB_PATH = self._old_db
        for k, v in self._old_pg.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmpdir.cleanup()

    def _add_asr_server(self, sid, gpus=(0, 1), per_card=4):
        token = "tok-" + sid
        model_cfg = {
            "enabled": True, "gpus": list(gpus), "workers": per_card,
            "cards": 1, "concurrency": per_card,
            "workers_map": {str(g): per_card for g in gpus},
        }
        srv = {
            "id": sid, "label": sid, "address": "192.168.0.99",
            "agent_port": 5578, "enabled": True, "drain": False,
            "agent_token_hash": imagehub._agent_hash(token),
            "reserved_gpus": [], "gpus_cached": list(gpus),
            "managed_gpus_cached": list(gpus),
            "gpus_cached_at": time.time(),
            "domains": {
                "ASR": {"enabled": True, "managed": True,
                        "models": {MODEL: model_cfg}},
            },
        }
        imagehub._settings["servers"].append(srv)
        st = {
            "online": True,
            "gpus": [{"index": int(g)} for g in gpus],
            "managed_gpus": [int(g) for g in gpus],
            "checked": time.time(),
            "address": srv["address"],
            "agent_port": 5578,
            "config_epoch": imagehub._server_config_epoch(srv),
        }
        with imagehub._agent_status_lock:
            imagehub._agent_status[sid] = st
        models = []
        for g in gpus:
            models.append({
                "model": MODEL,
                "group_id": placement.make_group_id(
                    "ASR", MODEL, [int(g)]),
                "active": 0, "queue": 0, "oldest_wait_s": 0.0,
                "workers": int(per_card), "available": True,
                "loaded": False, "actual_gpus": [],
                "placement_adopt": 1, "center_placement": 1,
            })
        imagehub._cluster_heartbeat_put(sid, {
            "domain": "ASR", "models": models})
        return srv

    def _places(self, n, *, wait_s=0.6, owner_prefix="user"):
        async def run():
            tasks = [
                asyncio.create_task(imagehub._cluster_place(
                    "ASR", MODEL, f"{owner_prefix}:{i}",
                    wait_s=wait_s))
                for i in range(n)
            ]
            return await asyncio.gather(*tasks, return_exceptions=True)
        return asyncio.run(run())


class PlacementCapacityTests(CapacityBase):
    def test_inflight_placements_fill_group_to_capacity_then_next_group(self):
        self._add_asr_server("srv-ai", gpus=(0, 1), per_card=4)
        g0 = placement.make_group_id("ASR", MODEL, [0])
        g1 = placement.make_group_id("ASR", MODEL, [1])
        results = self._places(9)
        ok = [r for r in results if isinstance(r, dict)]
        errs = [r for r in results if isinstance(r, Exception)]
        self.assertEqual(len(ok), 8, results)
        self.assertEqual(len(errs), 1)
        self.assertIsInstance(errs[0], placement_runtime.PlacementTimeout)
        counts = Counter(r["group_id"] for r in ok)
        self.assertEqual(counts, {g0: 4, g1: 4})
        # 同组请求共享同一不可变租约（仅首请求 created_new）
        by_group = {}
        for r in ok:
            by_group.setdefault(r["group_id"], []).append(r)
        for gid, rows in by_group.items():
            lease_ids = {r["lease_id"] for r in rows}
            self.assertEqual(len(lease_ids), 1, (gid, rows))
            self.assertEqual(sum(1 for r in rows if r["created_new_group"]), 1)
            self.assertTrue(all(r["gpus"] == [0 if gid == g0 else 1]
                                for r in rows))
        active_leases = [l for l in imagehub._cluster_leases.values()
                         if l["state"] == "active"]
        self.assertEqual(len(active_leases), 2)

    def test_candidate_remaining_capacity_counts_inflight_and_keeps_group_filled(self):
        self._add_asr_server("srv-ai", gpus=(0, 1), per_card=4)
        g0 = placement.make_group_id("ASR", MODEL, [0])
        g1 = placement.make_group_id("ASR", MODEL, [1])
        p = asyncio.run(imagehub._cluster_place(
            "ASR", MODEL, "user:a", wait_s=0.5))
        self.assertEqual(p["group_id"], g0)
        cands = imagehub._cluster_placement_candidates("ASR", MODEL)
        by_gid = {c["group_id"]: c for c in cands}
        self.assertEqual(by_gid[g0]["inflight_placements"], 1)
        self.assertEqual(by_gid[g0]["remaining_capacity"], 3)
        self.assertEqual(by_gid[g0]["effective_workers"], 4)
        # 在途占用参与排序：已有任务/租约的 g0 仍在 g1 之前，直到填满
        self.assertEqual([c["group_id"] for c in cands], [g0, g1])

    def test_three_gpu_groups_server_lru_rotate_and_fill_group_capacity(self):
        # 01 GPU0 4 work；02 GPU0/1 各 4 work：跨服务器按 LRU 轮转（两台都接任务），
        # 同服务器内仍先把当前 GPU 组填满 4 work 再开同机下一组
        self._add_asr_server("srv-ai01", gpus=(0,), per_card=4)
        self._add_asr_server("srv-ai02", gpus=(0, 1), per_card=4)
        results = self._places(12, wait_s=1.0)
        ok = [r for r in results if isinstance(r, dict)]
        self.assertEqual(len(ok), 12, results)
        # 前两个请求分别落到两台服务器，避免单机空闲
        self.assertEqual({r["server_id"] for r in ok[:2]},
                         {"srv-ai01", "srv-ai02"})
        counts = Counter((r["server_id"], r["group_id"]) for r in ok)
        self.assertEqual(sorted(counts.values()), [4, 4, 4])
        self.assertEqual(len(counts), 3)
        # 每个组内 4 个请求共享同一不可变租约；01 仅 1 个组，02 两个 GPU 组均被填满
        for (sid, gid) in counts:
            rows = [r for r in ok
                    if r["server_id"] == sid and r["group_id"] == gid]
            self.assertEqual(len(rows), 4, (sid, gid))
            self.assertEqual(len(set(r["lease_id"] for r in rows)), 1)
        self.assertEqual(sum(1 for (sid, _g) in counts if sid == "srv-ai01"), 1)
        self.assertEqual(sum(1 for (sid, _g) in counts if sid == "srv-ai02"), 2)

    def test_heartbeat_active_group_stays_first_until_capacity_full(self):
        self._add_asr_server("srv-ai01", gpus=(0,), per_card=4)
        self._add_asr_server("srv-ai02", gpus=(0, 1), per_card=4)
        with imagehub._cluster_cv:
            st = imagehub._cluster_status[("srv-ai01", "ASR")]
            st["models"][0]["active"] = 1
            now = st["updated"]
        cands = imagehub._cluster_placement_candidates(
            "ASR", MODEL, now=now)
        # 01 GPU0 已开始承载 1/4（remaining=3），其余为冷组：
        # 填满优先下仍必须排第一，不能因压力>0 提前分到 02
        self.assertEqual((cands[0]["server_id"], cands[0]["remaining_capacity"]),
                         ("srv-ai01", 3))
        self.assertEqual([c["server_id"] for c in cands[1:]],
                         ["srv-ai02", "srv-ai02"])

    def test_finished_placement_frees_slot_and_wakes_waiter_same_group(self):
        self._add_asr_server("srv-ai", gpus=(0, 1), per_card=4)
        g0 = placement.make_group_id("ASR", MODEL, [0])
        first8 = self._places(8)
        ok = [r for r in first8 if isinstance(r, dict)]
        self.assertEqual(len(ok), 8)
        mgr = imagehub._get_placement_manager()
        g0_rows = [r for r in ok if r["group_id"] == g0]
        self.assertEqual(len(g0_rows), 4)

        async def waiter_then_finish():
            task = asyncio.create_task(imagehub._cluster_place(
                "ASR", MODEL, "user:waiter", wait_s=2.0))
            for _ in range(200):
                if mgr.waiting_count() == 1:
                    break
                await asyncio.sleep(0.01)
            self.assertEqual(mgr.waiting_count(), 1)
            # 结束 GPU0 组上的一个 placement，释放一个容量名额
            mgr.finish_placement(g0_rows[0]["placement_id"])
            return await task
        res = asyncio.run(waiter_then_finish())
        self.assertEqual(res["group_id"], g0)
        self.assertEqual(res["lease_id"], g0_rows[0]["lease_id"])
        self.assertFalse(res["created_new_group"])

    def test_three_groups_across_two_servers_parallel_without_overbooking(self):
        self._add_asr_server("srv-ai01", gpus=(0, 1), per_card=4)
        self._add_asr_server("srv-ai02", gpus=(0,), per_card=4)
        results = self._places(13, wait_s=0.8)
        ok = [r for r in results if isinstance(r, dict)]
        errs = [r for r in results if isinstance(r, Exception)]
        self.assertEqual(len(ok), 12, results)
        self.assertEqual(len(errs), 1)
        self.assertIsInstance(errs[0], placement_runtime.PlacementTimeout)
        counts = Counter((r["server_id"], r["group_id"]) for r in ok)
        self.assertEqual(len(counts), 3)
        self.assertEqual(set(counts.values()), {4})
        self.assertEqual(sum(1 for k in counts if k[0] == "srv-ai01"), 2)
        self.assertEqual(sum(1 for k in counts if k[0] == "srv-ai02"), 1)
        active = [l for l in imagehub._cluster_leases.values()
                  if l["state"] == "active"]
        self.assertEqual(len(active), 3)
        for l in active:
            self.assertNotIn(l["gpus"], ({}, set()))

    def test_capacity_dedups_heartbeat_active_and_inflight_max(self):
        # 心跳 active=2 与中心在途 occupancy 重叠：取 max 去重，不能相加扣减
        self._add_asr_server("srv-ai", gpus=(0,), per_card=4)
        g0 = placement.make_group_id("ASR", MODEL, [0])
        img_hb = [{
            "model": MODEL, "group_id": g0, "active": 2, "queue": 0,
            "oldest_wait_s": 0.0, "workers": 4, "available": True,
            "loaded": False, "actual_gpus": [], "placement_adopt": 1,
            "center_placement": 1,
        }]
        imagehub._cluster_heartbeat_put("srv-ai", {
            "domain": "ASR", "models": img_hb})
        first2 = self._places(2, wait_s=0.8)
        self.assertTrue(all(isinstance(x, dict) for x in first2), first2)
        self.assertTrue(all(x["group_id"] == g0 for x in first2))
        cands = imagehub._cluster_placement_candidates("ASR", MODEL)
        by_gid = {c["group_id"]: c for c in cands}
        self.assertIn(g0, by_gid)
        self.assertEqual(by_gid[g0]["inflight_placements"], 2)
        # max(active=2, inflight=2)=2 -> 剩余 2（旧加法会算成 0 并过滤整组）
        self.assertEqual(by_gid[g0]["remaining_capacity"], 2)
        # 第 3/4 个仍复用同组（容量 4）
        more2 = self._places(2, wait_s=0.8, owner_prefix="u2")
        self.assertTrue(all(isinstance(x, dict) for x in more2), more2)
        self.assertTrue(all(x["group_id"] == g0 for x in more2))
        self.assertEqual(len({x["lease_id"] for x in first2 + more2}), 1)
        # 第 5 个：该组已满，启用第二台节点新组
        self._add_asr_server("srv-ai02", gpus=(0,), per_card=4)
        fifth = self._places(1, wait_s=0.8, owner_prefix="u5")[0]
        self.assertIsInstance(fifth, dict)
        self.assertEqual(fifth["server_id"], "srv-ai02")
        self.assertTrue(fifth["created_new_group"])

    def test_expired_active_lease_excluded_from_candidates(self):
        self._add_asr_server("srv-ai", gpus=(0,), per_card=4)
        with imagehub._cluster_cv:
            imagehub._cluster_leases["lease-exp"] = {
                "lease_id": "lease-exp", "server_id": "srv-ai",
                "domain": "ASR",
                "group_id": placement.make_group_id("ASR", MODEL, [0]),
                "gpus": {0}, "workers": 4, "mem_budget_mb": 0,
                "epoch": 1, "state": "active",
                "expires_at": time.time() - 5, "created": time.time() - 10,
            }
        self.assertEqual(
            imagehub._cluster_placement_candidates("ASR", MODEL), [])


if __name__ == "__main__":
    unittest.main()
