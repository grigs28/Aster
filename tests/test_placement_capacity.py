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
                "group_id": placement.make_group_id("ASR", [int(g)]),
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
    def test_inflight_placements_cycle_by_work_count_without_center_queue(self):
        # 0.40.12：中心不按容量留队；9 个请求立即按组 work 数循环分配：
        # GPU0 4 个 -> GPU1 4 个 -> 回 GPU0 1 个，全部立即返回。
        self._add_asr_server("srv-ai", gpus=(0, 1), per_card=4)
        g0 = placement.make_group_id("ASR", [0])
        g1 = placement.make_group_id("ASR", [1])
        results = self._places(9)
        ok = [r for r in results if isinstance(r, dict)]
        errs = [r for r in results if isinstance(r, Exception)]
        self.assertEqual(len(ok), 9, results)
        self.assertEqual(errs, [])
        counts = Counter(r["group_id"] for r in ok)
        self.assertEqual(counts, {g0: 5, g1: 4})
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
        g0 = placement.make_group_id("ASR", [0])
        g1 = placement.make_group_id("ASR", [1])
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

    def test_three_gpu_groups_cycle_by_work_count_in_fixed_order(self):
        # 按固定组顺序（server_id → GPU 顺序）每组 work 数循环：
        # ai01 GPU0 4 个 -> ai02 GPU0 4 个 -> ai02 GPU1 4 个。
        self._add_asr_server("srv-ai01", gpus=(0,), per_card=4)
        self._add_asr_server("srv-ai02", gpus=(0, 1), per_card=4)
        results = self._places(12, wait_s=1.0)
        ok = [r for r in results if isinstance(r, dict)]
        self.assertEqual(len(ok), 12, results)
        gid01 = placement.make_group_id("ASR", [0])
        gid02_0 = placement.make_group_id("ASR", [0])
        gid02_1 = placement.make_group_id("ASR", [1])
        seq = [(r["server_id"], r["gpus"][0]) for r in ok]
        self.assertEqual(seq, [("srv-ai01", 0)] * 4
                         + [("srv-ai02", 0)] * 4
                         + [("srv-ai02", 1)] * 4)
        counts = Counter((r["server_id"], r["group_id"]) for r in ok)
        self.assertEqual(counts, {
            ("srv-ai01", gid01): 4,
            ("srv-ai02", gid02_0): 4,
            ("srv-ai02", gid02_1): 4,
        })
        for (sid, gid) in counts:
            rows = [r for r in ok
                    if r["server_id"] == sid and r["group_id"] == gid]
            self.assertEqual(len(set(r["lease_id"] for r in rows)), 1)

    def test_candidate_order_is_config_order_and_active_affects_only_observability(self):
        self._add_asr_server("srv-ai01", gpus=(0,), per_card=4)
        self._add_asr_server("srv-ai02", gpus=(0, 1), per_card=4)
        with imagehub._cluster_cv:
            st = imagehub._cluster_status[("srv-ai01", "ASR")]
            st["models"][0]["active"] = 1
            now = st["updated"]
        cands = imagehub._cluster_placement_candidates(
            "ASR", MODEL, now=now)
        # 0.40.12：顺序固定为配置顺序/GPU 顺序；heartbeat active 只影响
        # remaining_capacity 观测值，不参与排序或过滤。
        self.assertEqual((cands[0]["server_id"], cands[0]["remaining_capacity"]),
                         ("srv-ai01", 3))
        self.assertEqual([c["server_id"] for c in cands[1:]],
                         ["srv-ai02", "srv-ai02"])

    def test_cursor_continues_next_cycle_without_waiting_for_finish(self):
        self._add_asr_server("srv-ai", gpus=(0, 1), per_card=4)
        g0 = placement.make_group_id("ASR", [0])
        first8 = self._places(8)
        ok = [r for r in first8 if isinstance(r, dict)]
        self.assertEqual(len(ok), 8)
        mgr = imagehub._get_placement_manager()
        # 第 9 个在中心不等待、不要求先 finish：游标回到 GPU0 组直接分配
        res = asyncio.run(imagehub._cluster_place(
            "ASR", MODEL, "user:next", wait_s=0))
        self.assertEqual(res["group_id"], g0)
        self.assertEqual(res["lease_id"],
                         [r["lease_id"] for r in ok
                          if r["group_id"] == g0][0])
        self.assertFalse(res["created_new_group"])
        self.assertEqual(mgr.waiting_count(), 0)

    def test_three_groups_across_two_servers_all_dispatched_without_wait(self):
        self._add_asr_server("srv-ai01", gpus=(0, 1), per_card=4)
        self._add_asr_server("srv-ai02", gpus=(0,), per_card=4)
        results = self._places(13, wait_s=0.8)
        ok = [r for r in results if isinstance(r, dict)]
        errs = [r for r in results if isinstance(r, Exception)]
        self.assertEqual(len(ok), 13, results)
        self.assertEqual(errs, [])
        counts = Counter((r["server_id"], r["group_id"]) for r in ok)
        self.assertEqual(len(counts), 3)
        self.assertEqual(sorted(counts.values()), [4, 4, 5])
        # 第 13 个继续循环回到首个组（ai01 GPU0）
        first_gid = placement.make_group_id("ASR", [0])
        self.assertEqual(counts[("srv-ai01", first_gid)], 5)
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
        g0 = placement.make_group_id("ASR", [0])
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

    def test_eighteen_concurrent_three_groups_two_work_all_dispatched(self):
        # 用户场景：并发 18，3 个 GPU 组每组 2 work；中心不留队，
        # 18 个全部立即分配，按组循环每组分到 6 个。
        self._add_asr_server("srv-70", gpus=(0, 1), per_card=2)
        self._add_asr_server("srv-71", gpus=(0,), per_card=2)
        results = self._places(18, wait_s=2.0, owner_prefix="burst")
        ok = [r for r in results if isinstance(r, dict)]
        errs = [r for r in results if isinstance(r, Exception)]
        self.assertEqual(len(ok), 18, results)
        self.assertEqual(errs, [])
        counts = Counter((r["server_id"], tuple(r["gpus"])) for r in ok)
        self.assertEqual(counts, {
            ("srv-70", (0,)): 6,
            ("srv-70", (1,)): 6,
            ("srv-71", (0,)): 6,
        })
        # 每组共享一条 active 租约
        active = [l for l in imagehub._cluster_leases.values()
                  if l["state"] == "active"]
        self.assertEqual(len(active), 3)
        self.assertEqual(imagehub._get_placement_manager().waiting_count(), 0)

    def test_cursor_fills_each_group_work_count_and_continues_across_batches(self):
        self._add_asr_server("srv-70", gpus=(0, 1), per_card=2)
        self._add_asr_server("srv-71", gpus=(0,), per_card=2)

        def seq(n, tag):
            return [asyncio.run(imagehub._cluster_place(
                "ASR", MODEL, f"user:{tag}:{i}", wait_s=1.0))
                for i in range(n)]

        first = seq(5, "b1")
        self.assertEqual([(r["server_id"], r["gpus"][0]) for r in first],
                         [("srv-70", 0), ("srv-70", 0),
                          ("srv-70", 1), ("srv-70", 1),
                          ("srv-71", 0)])
        # 下一批继续游标：先补完 srv-71 的第 2 个，再回到 srv-70 GPU0
        second = seq(4, "b2")
        self.assertEqual([(r["server_id"], r["gpus"][0]) for r in second],
                         [("srv-71", 0),
                          ("srv-70", 0), ("srv-70", 0),
                          ("srv-70", 1)])

    def test_cursor_skips_draining_group_and_rejoins_when_available(self):
        self._add_asr_server("srv-70", gpus=(0,), per_card=2)
        self._add_asr_server("srv-71", gpus=(0,), per_card=2)

        def placed():
            return asyncio.run(imagehub._cluster_place(
                "ASR", MODEL, "user:x", wait_s=1.0))

        self.assertEqual(placed()["server_id"], "srv-70")
        self.assertEqual(placed()["server_id"], "srv-70")
        # srv-70 进入 drain：立即跳过，分到 srv-71
        imagehub._settings["servers"][0]["drain"] = True
        self.assertEqual(placed()["server_id"], "srv-71")
        self.assertEqual(placed()["server_id"], "srv-71")
        # srv-70 恢复：游标继续循环回到 srv-70
        imagehub._settings["servers"][0]["drain"] = False
        self.assertEqual(placed()["server_id"], "srv-70")

    def test_cursor_missing_current_group_advances_after_it_not_to_first(self):
        # 审查修复：当前组 B 已用 1/2 后 drain，候选 [A, C] 时应按固定组顺序
        # 从 B 之后继续到 C，而不是回到首组 A。
        for sid in ("srv-a", "srv-b", "srv-c"):
            self._add_asr_server(sid, gpus=(0,), per_card=2)

        def placed():
            return asyncio.run(imagehub._cluster_place(
                "ASR", MODEL, "user:mid", wait_s=1.0))

        self.assertEqual(placed()["server_id"], "srv-a")
        self.assertEqual(placed()["server_id"], "srv-a")
        self.assertEqual(placed()["server_id"], "srv-b")
        imagehub._settings["servers"][1]["drain"] = True
        self.assertEqual(placed()["server_id"], "srv-c")
        self.assertEqual(placed()["server_id"], "srv-c")
        # C 满后回绕到 A
        self.assertEqual(placed()["server_id"], "srv-a")

    def test_input_servers_restricted_request_does_not_pollute_global_cursor(self):
        self._add_asr_server("srv-a", gpus=(0,), per_card=2)
        self._add_asr_server("srv-b", gpus=(0,), per_card=2)

        def placed(tag, servers=None):
            kw = {} if servers is None else {"input_servers": servers}
            return asyncio.run(imagehub._cluster_place(
                "ASR", MODEL, f"user:{tag}", wait_s=1.0, **kw))

        self.assertEqual(placed("g1")["server_id"], "srv-a")
        self.assertEqual(placed("r1", {"srv-b"})["server_id"], "srv-b")
        # 全局游标仍停在 srv-a 的同组第 2 个槽，不被受限请求覆盖
        self.assertEqual(placed("g2")["server_id"], "srv-a")
        self.assertEqual(placed("r2", {"srv-b"})["server_id"], "srv-b")
        self.assertEqual(placed("g3")["server_id"], "srv-b")

    def test_reserved_gpus_invalid_values_fail_closed(self):
        self._add_asr_server("srv-a", gpus=(0,), per_card=2)
        for bad in ("0", ["0"], [True], [-1], [0]):
            with self.subTest(reserved=bad):
                imagehub._settings["servers"][0]["reserved_gpus"] = bad
                self.assertEqual(imagehub._cluster_placement_candidates(
                    "ASR", MODEL), [])
        imagehub._settings["servers"][0]["reserved_gpus"] = None
        self.assertEqual(len(imagehub._cluster_placement_candidates(
            "ASR", MODEL)), 1)

    def _add_dual_domain_server(self, sid="srv-70"):
        token = "tok-" + sid
        model_cfg = {
            "enabled": True, "gpus": [0], "workers": 1, "cards": 1,
            "concurrency": 1, "workers_map": {"0": 1},
        }
        srv = {
            "id": sid, "label": sid, "address": "192.168.0.70",
            "agent_port": 5578, "enabled": True, "drain": False,
            "agent_token_hash": imagehub._agent_hash(token),
            "reserved_gpus": [], "gpus_cached": [0],
            "managed_gpus_cached": [0],
            "gpus_cached_at": time.time(),
            "domains": {
                "TTS": {"enabled": True, "managed": True,
                        "models": {"indextts2": copy.deepcopy(model_cfg)}},
                "IMG": {"enabled": True, "managed": True,
                        "models": {"qwen": copy.deepcopy(model_cfg)}},
            },
        }
        imagehub._settings["servers"].append(srv)
        with imagehub._agent_status_lock:
            imagehub._agent_status[sid] = {
                "online": True, "gpus": [{"index": 0}],
                "managed_gpus": [0], "checked": time.time(),
                "address": srv["address"], "agent_port": 5578,
                "config_epoch": imagehub._server_config_epoch(srv),
            }
        for dom, model in (("TTS", "indextts2"), ("IMG", "qwen")):
            gid = placement.make_group_id(dom, [0])
            imagehub._cluster_heartbeat_put(sid, {
                "domain": dom,
                "models": [{
                    "model": model, "group_id": gid,
                    "active": 0, "queue": 0, "oldest_wait_s": 0.0,
                    "workers": 1, "available": True, "loaded": False,
                    "actual_gpus": [0], "placement_adopt": 1,
                    "center_placement": 1,
                }],
            })

    def test_all_gpus_held_by_tts_makes_img_wait_until_lease_freed(self):
        # 跨域同卡：TTS 已占满 GPU 租约时，IMG 有健康心跳/能力也必须在中心等待；
        # 不拒绝、不抢占；TTS 租约释放后等待中的 IMG 立即获配。
        self._add_dual_domain_server()

        async def run():
            tts = await imagehub._cluster_place(
                "TTS", "indextts2", "user:tts", wait_s=0)
            self.assertEqual(tts["gpus"], [0])
            img_task = asyncio.create_task(imagehub._cluster_place(
                "IMG", "qwen", "user:img", wait_s=2.0))
            mgr = imagehub._get_placement_manager()
            for _ in range(200):
                if mgr.waiting_count() == 1:
                    break
                await asyncio.sleep(0.01)
            self.assertEqual(mgr.waiting_count(), 1)
            self.assertFalse(img_task.done())
            # TTS 占用租约仍活跃：IMG 候选为空（跨域 GPU 被占）
            self.assertEqual(imagehub._cluster_placement_candidates(
                "IMG", "qwen"), [])
            # 释放 TTS 占卡 -> 等待中的 IMG 获得放置
            mgr.finish_placement(tts["placement_id"])
            img = await img_task
            return img

        img = asyncio.run(run())
        self.assertEqual(img["domain"], "IMG")
        self.assertEqual(img["gpus"], [0])
        self.assertEqual(img["server_id"], "srv-70")

    def test_cycle_cursor_shared_across_models_and_reuses_domain_lease(self):
        sid = "srv-ai"
        gpus = (0, 1)
        token = "tok-" + sid
        model_a = "asr-a"
        model_b = "asr-b"
        cfg_a = {"enabled": True, "gpus": list(gpus), "workers": 2,
                 "cards": 1, "concurrency": 2,
                 "workers_map": {"0": 2, "1": 2}}
        cfg_b = {"enabled": True, "gpus": list(gpus), "workers": 1,
                 "cards": 1, "concurrency": 1,
                 "workers_map": {"0": 1, "1": 1}}
        srv = {
            "id": sid, "label": sid, "address": "192.168.0.99",
            "agent_port": 5578, "enabled": True, "drain": False,
            "agent_token_hash": imagehub._agent_hash(token),
            "reserved_gpus": [], "gpus_cached": list(gpus),
            "managed_gpus_cached": list(gpus),
            "gpus_cached_at": time.time(),
            "domains": {
                "ASR": {"enabled": True, "managed": True,
                        "models": {model_a: cfg_a, model_b: cfg_b}},
            },
        }
        imagehub._settings["servers"].append(srv)
        with imagehub._agent_status_lock:
            imagehub._agent_status[sid] = {
                "online": True,
                "gpus": [{"index": int(g)} for g in gpus],
                "managed_gpus": [int(g) for g in gpus],
                "checked": time.time(),
                "address": srv["address"],
                "agent_port": 5578,
                "config_epoch": imagehub._server_config_epoch(srv),
            }
        models_hb = []
        for g in gpus:
            gid = placement.make_group_id("ASR", [int(g)])
            for m, cfg in ((model_a, cfg_a), (model_b, cfg_b)):
                models_hb.append({
                    "model": m, "group_id": gid,
                    "active": 0, "queue": 0, "oldest_wait_s": 0.0,
                    "workers": int(cfg["workers"]), "available": True,
                    "loaded": False, "actual_gpus": [],
                    "placement_adopt": 1, "center_placement": 1,
                })
        imagehub._cluster_heartbeat_put(
            sid, {"domain": "ASR", "models": models_hb})
        g0 = placement.make_group_id("ASR", [0])
        g1 = placement.make_group_id("ASR", [1])

        def placed(model, tag):
            return asyncio.run(imagehub._cluster_place(
                "ASR", model, f"user:{tag}", wait_s=1.0))

        # 模型 A 步长 2：g0, g0, g1
        a1 = placed(model_a, "a1")
        a2 = placed(model_a, "a2")
        a3 = placed(model_a, "a3")
        self.assertEqual([a1["group_id"], a2["group_id"], a3["group_id"]],
                         [g0, g0, g1])
        self.assertEqual([a1["gpus"], a2["gpus"], a3["gpus"]],
                         [[0], [0], [1]])
        self.assertEqual(a1["lease_id"], a2["lease_id"])
        self.assertNotEqual(a1["lease_id"], a3["lease_id"])
        self.assertEqual((a1["workers"], a1["capacity"]), (2, 2))
        self.assertEqual(a1["shape"], placement.lease_shape_for_gpus([0]))
        # 同域不同模型共享游标位置：模型切换后 used 重置，仍从共享 last
        # 组 g1 开始，而不是因新模型无状态回到 g0
        b1 = placed(model_b, "b1")
        self.assertEqual(b1["group_id"], g1)
        self.assertEqual(b1["gpus"], [1])
        # 跨模型复用同一域级 active 租约，placement profile 为模型 B
        self.assertEqual(b1["lease_id"], a3["lease_id"])
        self.assertFalse(b1["created_new_group"])
        self.assertEqual(b1["model"], model_b)
        self.assertEqual((b1["workers"], b1["capacity"]), (1, 1))
        self.assertEqual(b1["shape"], placement.lease_shape_for_gpus([1]))
        # 模型 B 步长 1：下一请求按共享游标换到 g0
        b2 = placed(model_b, "b2")
        self.assertEqual(b2["group_id"], g0)
        self.assertEqual(b2["lease_id"], a1["lease_id"])
        self.assertEqual(b2["shape"], placement.lease_shape_for_gpus([0]))
        # 切回模型 A：游标仍共享 last=g0，used 按模型重置后继续 g0 优先
        a4 = placed(model_a, "a4")
        self.assertEqual(a4["group_id"], g0)
        self.assertEqual(a4["lease_id"], a1["lease_id"])
        # 候选观测：模型 B 的 active 租约同样热可复用且带 canonical shape
        cz = imagehub._cluster_placement_candidates("ASR", model_b)
        self.assertEqual({c["group_id"] for c in cz}, {g0, g1})
        self.assertTrue(all(c["hot"] for c in cz))
        self.assertEqual(
            {c["group_id"]: c["lease_shape"] for c in cz},
            {g0: placement.lease_shape_for_gpus([0]),
             g1: placement.lease_shape_for_gpus([1])})

    def test_cycle_cursor_shared_across_models_alternating_no_starvation(self):
        sid = "srv-ai"
        gpus = (0, 1)
        token = "tok-" + sid
        model_a = "asr-a"
        model_b = "asr-b"
        cfg_a = {"enabled": True, "gpus": list(gpus), "workers": 2,
                 "cards": 1, "concurrency": 2,
                 "workers_map": {"0": 2, "1": 2}}
        cfg_b = {"enabled": True, "gpus": list(gpus), "workers": 1,
                 "cards": 1, "concurrency": 1,
                 "workers_map": {"0": 1, "1": 1}}
        srv = {
            "id": sid, "label": sid, "address": "192.168.0.99",
            "agent_port": 5578, "enabled": True, "drain": False,
            "agent_token_hash": imagehub._agent_hash(token),
            "reserved_gpus": [], "gpus_cached": list(gpus),
            "managed_gpus_cached": list(gpus),
            "gpus_cached_at": time.time(),
            "domains": {
                "ASR": {"enabled": True, "managed": True,
                        "models": {model_a: cfg_a, model_b: cfg_b}},
            },
        }
        imagehub._settings["servers"].append(srv)
        with imagehub._agent_status_lock:
            imagehub._agent_status[sid] = {
                "online": True,
                "gpus": [{"index": int(g)} for g in gpus],
                "managed_gpus": [int(g) for g in gpus],
                "checked": time.time(),
                "address": srv["address"],
                "agent_port": 5578,
                "config_epoch": imagehub._server_config_epoch(srv),
            }
        models_hb = []
        for g in gpus:
            gid = placement.make_group_id("ASR", [int(g)])
            for m, cfg in ((model_a, cfg_a), (model_b, cfg_b)):
                models_hb.append({
                    "model": m, "group_id": gid,
                    "active": 0, "queue": 0, "oldest_wait_s": 0.0,
                    "workers": int(cfg["workers"]), "available": True,
                    "loaded": False, "actual_gpus": [],
                    "placement_adopt": 1, "center_placement": 1,
                })
        imagehub._cluster_heartbeat_put(
            sid, {"domain": "ASR", "models": models_hb})
        g0 = placement.make_group_id("ASR", [0])
        g1 = placement.make_group_id("ASR", [1])
        seq = []
        # 模型 A(ew=2) 与 B(ew=1) 严格交替：B 插入不得重置 A 的已用计数，
        # 也不得让游标永远停留在排序首组 g0（g1 必须被轮转使用）。
        for i in range(4):
            pa = asyncio.run(imagehub._cluster_place(
                "ASR", model_a, f"user:a{i}", wait_s=1.0))
            pb = asyncio.run(imagehub._cluster_place(
                "ASR", model_b, f"user:b{i}", wait_s=1.0))
            seq.extend([pa["group_id"], pb["group_id"]])
        self.assertEqual(
            seq, [g0, g0, g0, g1, g1, g0, g0, g1])
        self.assertIn(g1, seq)
        self.assertNotEqual(seq.count(g0), len(seq))
        # 同组共享同一域级租约（跨模型复用）
        self.assertEqual(
            [c["group_id"] for c in imagehub._cluster_placement_candidates(
                "ASR", model_b)],
            [g0, g1])

    def test_expired_active_lease_excluded_from_candidates(self):
        self._add_asr_server("srv-ai", gpus=(0,), per_card=4)
        with imagehub._cluster_cv:
            imagehub._cluster_leases["lease-exp"] = {
                "lease_id": "lease-exp", "server_id": "srv-ai",
                "domain": "ASR",
                "group_id": placement.make_group_id("ASR", [0]),
                "gpus": {0}, "workers": 4, "mem_budget_mb": 0,
                "epoch": 1, "state": "active",
                "expires_at": time.time() - 5, "created": time.time() - 10,
            }
        self.assertEqual(
            imagehub._cluster_placement_candidates("ASR", MODEL), [])




class PlacementStatePriorityTests(CapacityBase):
    def _mark_warm_loaded(self, sid, gpu=0):
        gid = placement.make_group_id("ASR", [int(gpu)])
        with imagehub._cluster_cv:
            st = imagehub._cluster_status[(sid, "ASR")]
            for m in st.get("models") or []:
                if m.get("group_id") == gid:
                    m["loaded"] = True
                    m["actual_gpus"] = [int(gpu)]
                    m["active"] = 0
                    m["queue"] = 0
                    m["available"] = True
            st["updated"] = time.time()

    def test_warm_loaded_group_preferred_when_no_active_lease(self):
        # 固定顺序中 srv-ai01 在前；srv-ai02 已退租未卸载（loaded=true 无租约）
        # 应优先给热缓存组
        self._add_asr_server("srv-ai01", gpus=(0,), per_card=4)
        self._add_asr_server("srv-ai02", gpus=(0,), per_card=4)
        self._mark_warm_loaded("srv-ai02")
        cands = imagehub._cluster_placement_candidates("ASR", MODEL)
        self.assertEqual([c["server_id"] for c in cands],
                         ["srv-ai02", "srv-ai01"])
        res = asyncio.run(imagehub._cluster_place(
            "ASR", MODEL, "user:warm", wait_s=0.5))
        self.assertEqual(res["server_id"], "srv-ai02")
        self.assertTrue(res["created_new_group"])

    def test_active_open_lease_preferred_over_warm_then_warm_after_full(self):
        # 1) srv-ai01 已有 active 租约且未到 work 数(4)：优先继续给它
        # 2) 达到 work 数后：优先给 srv-ai02 热缓存组而不是轮转/冷组
        self._add_asr_server("srv-ai01", gpus=(0,), per_card=4)
        self._add_asr_server("srv-ai02", gpus=(0,), per_card=4)
        # 先在无热缓存时放置 1 个，建立 srv-ai01 active 租约（work 未满）
        p0 = asyncio.run(imagehub._cluster_place(
            "ASR", MODEL, "user:open0", wait_s=0.5))
        self.assertEqual(p0["server_id"], "srv-ai01")
        self._mark_warm_loaded("srv-ai02")
        cands = imagehub._cluster_placement_candidates("ASR", MODEL)
        self.assertEqual(cands[0]["server_id"], "srv-ai01")
        self.assertGreater(cands[0]["remaining_capacity"], 0)
        self.assertEqual(cands[1]["server_id"], "srv-ai02")
        # active 租约未到 work 数：继续给 srv-ai01 直到满（再放置 3 个）
        rest = self._places(3, wait_s=0.8, owner_prefix="open")
        self.assertTrue(all(isinstance(r, dict) for r in rest), rest)
        self.assertTrue(all(r["server_id"] == "srv-ai01" for r in rest))
        cands = imagehub._cluster_placement_candidates("ASR", MODEL)
        self.assertEqual(cands[0]["server_id"], "srv-ai02")
        self.assertEqual(cands[0]["loaded"], True)
        # srv-ai01 已满 → srv-ai02 热缓存组优先于固定轮转
        more = self._places(1, wait_s=0.8, owner_prefix="spill")
        self.assertIsInstance(more[0], dict)
        self.assertEqual(more[0]["server_id"], "srv-ai02")
        self.assertTrue(more[0]["created_new_group"])

    def test_warm_group_not_preferred_when_loaded_but_active(self):
        # loaded=true 但 active>0（非空闲退租态）不算热缓存；仍按固定顺序
        self._add_asr_server("srv-ai01", gpus=(0,), per_card=4)
        self._add_asr_server("srv-ai02", gpus=(0,), per_card=4)
        self._mark_warm_loaded("srv-ai02")
        with imagehub._cluster_cv:
            st = imagehub._cluster_status[("srv-ai02", "ASR")]
            st["models"][0]["active"] = 1
            st["updated"] = time.time()
        cands = imagehub._cluster_placement_candidates("ASR", MODEL)
        self.assertEqual([c["server_id"] for c in cands],
                         ["srv-ai01", "srv-ai02"])

    def test_multiple_warm_groups_used_before_cold_group(self):
        self._add_asr_server("srv-ai01", gpus=(0,), per_card=1)
        self._add_asr_server("srv-ai02", gpus=(0,), per_card=1)
        self._add_asr_server("srv-ai03", gpus=(0,), per_card=1)
        self._mark_warm_loaded("srv-ai02")
        self._mark_warm_loaded("srv-ai03")
        results = self._places(2, wait_s=0.8, owner_prefix="warm2")
        self.assertTrue(all(isinstance(r, dict) for r in results), results)
        self.assertEqual(sorted(r["server_id"] for r in results),
                         ["srv-ai02", "srv-ai03"])
        self.assertTrue(all(r["created_new_group"] for r in results))

    def test_serial_completed_requests_rotate_by_work_count_not_sticky(self):
        # 请求逐个完成（adopt 后 finish）：active 租约 work 数按投放计数
        # 达到 2 后必须转向 warm 组，不能因 active/inflight 归零永久粘滞
        self._add_asr_server("srv-ai01", gpus=(0,), per_card=2)
        self._add_asr_server("srv-ai02", gpus=(0,), per_card=2)
        mgr = imagehub._get_placement_manager()

        def _place_adopt_finish(owner):
            p = asyncio.run(imagehub._cluster_place(
                "ASR", MODEL, owner, wait_s=0.5))
            payload = {k: p[k] for k in (
                "placement_id", "request_id", "attempt_id", "domain",
                "model", "group_id", "gpus", "workers", "mem_budget_mb")}
            mgr.adopt(payload, server_id=p["server_id"])
            mgr.finish_placement(p["placement_id"])
            return p

        p1 = _place_adopt_finish("user:serial1")
        self.assertEqual(p1["server_id"], "srv-ai01")
        self._mark_warm_loaded("srv-ai02")
        # srv-ai01 active 租约 work=1/2：继续给它（即使 inflight 已清空）
        p2 = _place_adopt_finish("user:serial2")
        self.assertEqual(p2["server_id"], "srv-ai01")
        # srv-ai01 达到 work=2：转向 srv-ai02 热缓存组
        p3 = _place_adopt_finish("user:serial3")
        self.assertEqual(p3["server_id"], "srv-ai02")

    def test_warm_group_not_preferred_when_loaded_but_queue(self):
        self._add_asr_server("srv-ai01", gpus=(0,), per_card=4)
        self._add_asr_server("srv-ai02", gpus=(0,), per_card=4)
        self._mark_warm_loaded("srv-ai02")
        with imagehub._cluster_cv:
            st = imagehub._cluster_status[("srv-ai02", "ASR")]
            st["models"][0]["queue"] = 1
            st["updated"] = time.time()
        cands = imagehub._cluster_placement_candidates("ASR", MODEL)
        self.assertEqual([c["server_id"] for c in cands],
                         ["srv-ai01", "srv-ai02"])


if __name__ == "__main__":
    unittest.main()
