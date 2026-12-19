"""0.39.83 Task 6：中心放置运行时、独立等待与 adopt API。

覆盖：
- 无候选有界等待、超时 504、等待配额 429、取消清理、存储故障 503；
- 放置等待与 `_cluster_waiters` 分离；释放后 FCFS + 域公平唤醒（回填）；
- create/reuse 不可变组及完整形状（gpus/workers/mem/cards/capacity/workers_map）；
- 随机 placement_id；adopt 幂等、owner/server/domain/model/group/形状校验、
  过期/撤销 410；renew/release 旧 epoch 409；
- 新组未 adopt 可撤销；复用组、已 adopt、状态不明绝不按请求释放；
- 仅完整 `error=not_admitted,executed=false,placement_id` 的 400/429/503
  可换候选/重新等待，其它失败不重放；
- Task4 对象 resolver 接通真实 placement（不使用 mock），并保留
  unknown/drain/reserved/epoch 既有安全约束。

所有用例使用临时 SQLite 并清空 PG 环境变量，不访问生产库/账本。
"""
import asyncio
import copy
import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

from fastapi import HTTPException
from fastapi.testclient import TestClient

import app as imagehub  # noqa: E402
import placement  # noqa: E402
import placement_runtime  # noqa: E402

ADMIN_TOKEN = "test-admin-token"
TOK_A = "tok-a"
TOK_B = "tok-b"


def _server_cfg(sid, token, domain="IMG", model="qwen", gpus=(0,),
                workers=1, cards=1, workers_map=None, concurrency=None,
                enabled=True, drain=False, reserved=None, models=None,
                domains=None):
    s = {
        "id": sid, "label": sid, "address": "192.168.0.99",
        "enabled": enabled, "drain": drain,
        "domains": {},
        "agent_token_hash": imagehub._agent_hash(token),
        "managed_gpus_cached": [0, 1, 2, 3],
        "gpus_cached": [0, 1, 2, 3],
        "gpus_cached_at": 0.0,
        "reserved_gpus": list(reserved or []),
    }
    if domains is not None:
        s["domains"] = domains
    else:
        if workers_map is None:
            workers_map = {str(g): 1 for g in gpus} if gpus else {}
        if concurrency is None:
            concurrency = max(1, workers)
        cfg = {"enabled": True, "gpus": list(gpus), "workers": workers,
               "cards": cards, "concurrency": concurrency,
               "workers_map": dict(workers_map)}
        s["domains"] = {
            domain: {"enabled": True, "managed": True,
                     "models": {model: cfg}},
        }
        if models is not None:
            s["domains"][domain]["models"] = copy.deepcopy(models)
    return s


def _shape(gpus=(0,), workers=1, mem=0, cards=1, capacity=1,
           workers_map=None):
    if workers_map is None:
        workers_map = {str(g): workers for g in gpus}
    return {"gpus": sorted(int(g) for g in gpus), "workers": int(workers),
            "mem_budget_mb": int(mem), "cards": int(cards),
            "capacity": int(capacity), "workers_map": dict(workers_map)}


def _fake_candidate(domain, model, server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, mem=0, cards=1, capacity=1,
                    workers_map=None):
    gpus_sorted = sorted(int(g) for g in gpus)
    return {
        "server_id": server_id, "domain": domain.upper(), "model": model,
        "group_id": group_id, "gpus": gpus_sorted,
        "group_workers": int(workers), "workers": int(workers),
        "mem": int(mem), "cards": int(cards), "capacity": int(capacity),
        "workers_map": dict(workers_map or {str(g): workers for g in gpus}),
        "lease_shape": placement.lease_shape_for_gpus(gpus_sorted),
        "effective_workers": int(capacity),
        "remaining_capacity": int(capacity),
        "hot": False, "active": 0, "queue": 0, "oldest_wait_s": 0.0,
        "available": True, "loaded": False,
        "actual_gpus": sorted(int(g) for g in gpus),
        "placement_adopt": 1, "center_placement": 1,
        "updated": time.time(), "server_enabled": True,
        "domain_enabled": True, "model_enabled": True, "drain": False,
        "agent_online": True, "token_ok": True, "reserved_gpus": [],
        "data_allowed": True,
    }


class _FakeLeaseBackend:
    """最小租约后端：支持 hold/free、new/reuse 两种组行为、释放记录。"""

    def __init__(self, reuse=False):
        self.lock = threading.RLock()
        self.tx_lock = threading.RLock()
        self.reuse = reuse
        self.cands = {}
        self.busy = set()
        self.leases = {}       # lease_id -> dict
        self.by_key = {}       # (sid,domain,gid) -> lease_id
        self.epoch = {}
        self.seq = 0
        self.releases = []
        self.acquire_error = None
        self.candidates_calls = 0
        self.acquire_calls = []

    def lease_tx_fn(self, fn):
        with self.tx_lock:
            return fn()

    def add(self, domain, model, **kw):
        cand = _fake_candidate(domain, model, **kw)
        self.cands.setdefault((cand["domain"], model), []).append(cand)
        return cand

    @staticmethod
    def _key(cand):
        return (str(cand["server_id"]), str(cand["domain"]).upper(),
                str(cand["group_id"]))

    def hold(self, domain, model, index=0):
        with self.lock:
            c = self.cands[(domain.upper(), model)][index]
            self.busy.add(self._key(c))

    def free(self, domain, model, index=0):
        with self.lock:
            c = self.cands[(domain.upper(), model)][index]
            key = self._key(c)
            self.busy.discard(key)
            lid = self.by_key.get(key)
            if lid and self.leases.get(lid, {}).get("state") == "active":
                # 模拟组已释放：仅 wait/fair 测试直接回收
                self.leases[lid]["state"] = "released"

    def candidates_fn(self, domain, model, input_servers, now):
        with self.lock:
            self.candidates_calls += 1
            out = []
            allowed = placement.input_server_set(input_servers)
            for cand in self.cands.get((domain.upper(), model), []):
                if allowed is not None and cand["server_id"] not in allowed:
                    continue
                key = self._key(cand)
                lid = self.by_key.get(key)
                lease = self.leases.get(lid) if lid else None
                if lease and lease.get("state") == "active":
                    if not self.reuse:
                        continue
                    out.append(copy.deepcopy(cand))
                    continue
                if key in self.busy:
                    continue
                out.append(copy.deepcopy(cand))
            return out

    def acquire_fn(self, cand, ttl_s):
        with self.lock:
            self.acquire_calls.append(int(ttl_s or 0))
            if self.acquire_error is not None:
                raise self.acquire_error
            key = self._key(cand)
            lid = self.by_key.get(key)
            shape = placement_runtime.normalize_lease_shape(
                cand.get("lease_shape"))
            if shape is None:
                shape = placement.lease_shape_for_gpus(cand["gpus"])
            if shape is None:
                return None
            lease = self.leases.get(lid) if lid else None
            if lease and lease.get("state") == "active":
                if not self.reuse:
                    return None
                if lease.get("shape") != shape:
                    return None
                return dict(copy.deepcopy(lease), created_new=False,
                            shape=copy.deepcopy(shape))
            if key in self.busy:
                return None
            self.seq += 1
            self.epoch[cand["server_id"]] = (
                self.epoch.get(cand["server_id"], 0) + 1)
            lid = "lease-fake-%d" % self.seq
            now = time.time()
            lease = {
                "lease_id": lid, "server_id": cand["server_id"],
                "domain": cand["domain"].upper(),
                "group_id": cand["group_id"], "gpus": list(shape["gpus"]),
                "workers": int(shape["workers"]),
                "mem_budget_mb": int(shape["mem_budget_mb"]),
                "epoch": self.epoch[cand["server_id"]],
                "state": "active",
                "expires_at": (now + ttl_s) if ttl_s else 0.0,
                "created": now, "shape": copy.deepcopy(shape),
            }
            self.leases[lid] = lease
            self.by_key[key] = lid
            self.busy.add(key)
            return dict(copy.deepcopy(lease), created_new=True,
                        shape=copy.deepcopy(shape))

    def release_fn(self, lease_id, epoch):
        with self.tx_lock:
            with self.lock:
                lease = self.leases.get(lease_id)
                if not lease or lease.get("state") not in ("active",
                                                           "unknown"):
                    return False
                if int(epoch) != int(lease["epoch"]):
                    return False
                lease["state"] = "released"
                key = (lease["server_id"], lease["domain"], lease["group_id"])
                self.busy.discard(key)
                self.releases.append((lease_id, int(epoch)))
                return True

    def lease_lookup_fn(self, lease_id):
        with self.lock:
            lease = self.leases.get(lease_id)
            return copy.deepcopy(lease) if lease else None


class _LeaseShapeTests(unittest.TestCase):
    def test_normalize_lease_shape_accepts_only_canonical_domain_shape(self):
        canonical = placement.lease_shape_for_gpus([1, 0])
        self.assertEqual(
            placement_runtime.normalize_lease_shape(canonical), canonical)
        for bad in (
            None, {}, [], "x",
            dict(canonical, gpus=[]),
            dict(canonical, gpus=[0, 0]),
            dict(canonical, workers=3),
            dict(canonical, workers=1),
            dict(canonical, cards=1),
            dict(canonical, capacity=3),
            dict(canonical, mem_budget_mb=1),
            dict(canonical, mem=5),
            dict(canonical, workers_map={"0": 2, "1": 0}),
            dict(canonical, workers_map={"0": 1}),
            dict(canonical, workers_map={"0": 1, "1": 1, "2": 1}),
            # 旧模型级 shape（单卡多 worker）必须被拒绝
            {"gpus": [0], "workers": 2, "mem_budget_mb": 0, "cards": 1,
             "capacity": 2, "workers_map": {"0": 2}},
        ):
            with self.subTest(shape=bad):
                self.assertIsNone(
                    placement_runtime.normalize_lease_shape(bad))
        # 旧格式兼容仍然可解析（不用于域级租约校验）
        legacy = {"gpus": [0], "workers": 2, "mem_budget_mb": 0,
                  "cards": 1, "capacity": 2, "workers_map": {"0": 2}}
        self.assertIsNotNone(placement_runtime.normalize_group_shape(legacy))

    def test_candidate_profile_requires_internal_consistency(self):
        canonical = placement.lease_shape_for_gpus([0, 1])
        good = {
            "group_workers": 3, "workers": 99, "mem": 128, "cards": 2,
            "capacity": 2, "workers_map": {"0": 1, "1": 2},
        }
        self.assertEqual(
            placement_runtime._candidate_profile(good, canonical),
            {"workers": 3, "mem_budget_mb": 128, "cards": 2,
             "capacity": 2, "workers_map": {"0": 1, "1": 2}})
        bad_cases = (
            dict(good, workers_map={"0": 1}),            # 缺卡
            dict(good, workers_map={"0": 1, "1": 2, "2": 1}),  # 多卡
            dict(good, workers_map={"0": -1, "1": 4}),   # 负计数
            dict(good, workers_map={"0": 1, "1": 1}),    # 和不等于 workers
            dict(good, workers_map={"0": 1, "1": True}),  # bool 计数
            dict(good, workers_map={"0": 1, "1": "2"}),  # 非整数
            dict(good, workers_map=["0", "1"]),          # 非对象
            dict(good, workers_map={" 0": 1, "1": 2}),   # 脏 key
            dict(good, group_workers=0, workers=0),      # workers<1
            dict(good, cards=0),
            dict(good, capacity=0),
            dict(good, mem=-1),
        )
        for bad in bad_cases:
            with self.subTest(profile=bad):
                self.assertIsNone(
                    placement_runtime._candidate_profile(bad, canonical))

    def test_candidate_and_result_shape_prefer_canonical_lease_shape(self):
        canonical = placement.lease_shape_for_gpus([0, 1])
        cand = {
            "gpus": [0, 1], "group_workers": 4, "workers": 4, "mem": 512,
            "cards": 2, "capacity": 2,
            "workers_map": {"0": 2, "1": 2},
            "lease_shape": canonical,
        }
        self.assertEqual(
            placement_runtime._candidate_shape(cand), canonical)
        self.assertEqual(
            placement_runtime._result_shape(cand, {"shape": canonical}),
            canonical)
        # 候选 lease_shape 非法 fail-closed，不回退模型 profile
        bad = dict(cand, lease_shape={
            "gpus": [0, 1], "workers": 4, "mem_budget_mb": 0, "cards": 2,
            "capacity": 2, "workers_map": {"0": 2, "1": 2}})
        self.assertIsNone(placement_runtime._candidate_shape(bad))
        self.assertIsNone(
            placement_runtime._result_shape(bad, {"shape": canonical}))
        # 无 lease_shape 字段时按 gpus 推导 canonical
        plain = {k: v for k, v in cand.items() if k != "lease_shape"}
        self.assertEqual(
            placement_runtime._candidate_shape(plain), canonical)


class _ManagerAsyncTests(unittest.IsolatedAsyncioTestCase):
    def _manager(self, backend, **kw):
        params = dict(
            release_fn=backend.release_fn,
            lease_lookup_fn=backend.lease_lookup_fn,
            queue_limit=kw.pop("queue_limit", 50),
            queue_timeout=kw.pop("queue_timeout", 2.0),
            placement_ttl_s=kw.pop("placement_ttl_s", 600.0))
        try:
            mgr = placement_runtime.PlacementManager(
                backend.candidates_fn, backend.acquire_fn,
                lease_tx_fn=backend.lease_tx_fn, **params, **kw)
        except TypeError:
            mgr = placement_runtime.PlacementManager(
                backend.candidates_fn, backend.acquire_fn, **params, **kw)
        stop = getattr(mgr, "shutdown", None)
        if callable(stop):
            self.addCleanup(stop)
        return mgr

    async def test_no_candidate_bounded_wait_timeout_504_and_cleanup(self):
        backend = _FakeLeaseBackend()
        mgr = self._manager(backend, queue_timeout=0.08)
        t0 = time.monotonic()
        with self.assertRaises(placement_runtime.PlacementTimeout) as ctx:
            await mgr.place("IMG", "qwen", "user:alice", wait_s=0.08)
        self.assertEqual(ctx.exception.status_code, 504)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 1.0)
        self.assertEqual(mgr.waiting_count(), 0)
        self.assertEqual(backend.leases, {})
        # wait_s=0 立即超时，不无限等待
        with self.assertRaises(placement_runtime.PlacementTimeout):
            await mgr.place("IMG", "qwen", "user:alice", wait_s=0)
        self.assertEqual(mgr.waiting_count(), 0)

    async def test_wait_quota_429_and_slot_released_after_cancel(self):
        backend = _FakeLeaseBackend()
        backend.add("IMG", "qwen", group_id="grp-a")
        backend.hold("IMG", "qwen")
        mgr = self._manager(backend, queue_limit=1, queue_timeout=5.0)
        first = asyncio.create_task(
            mgr.place("IMG", "qwen", "user:a", wait_s=5.0))
        await asyncio.sleep(0)
        self.assertEqual(mgr.waiting_count(), 1)
        with self.assertRaises(placement_runtime.PlacementQuotaExceeded) as ctx:
            await mgr.place("IMG", "qwen", "user:b", wait_s=5.0)
        self.assertEqual(ctx.exception.status_code, 429)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertEqual(mgr.waiting_count(), 0)
        # 取消释放等待位后新请求可以入队
        second = asyncio.create_task(
            mgr.place("IMG", "qwen", "user:c", wait_s=5.0))
        await asyncio.sleep(0)
        self.assertEqual(mgr.waiting_count(), 1)
        second.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await second
        self.assertEqual(mgr.waiting_count(), 0)

    async def test_storage_failure_503_and_waiter_cleanup(self):
        backend = _FakeLeaseBackend()
        backend.add("IMG", "qwen", group_id="grp-a")
        backend.acquire_error = placement_runtime.PlacementStorageError(
            "租约写入失败")
        mgr = self._manager(backend)
        with self.assertRaises(placement_runtime.PlacementStorageError) as ctx:
            await mgr.place("IMG", "qwen", "user:a", wait_s=1.0)
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertEqual(mgr.waiting_count(), 0)
        self.assertEqual(backend.leases, {})

    async def test_fcfs_same_domain_and_domain_fair_backfill_wakeup(self):
        backend = _FakeLeaseBackend()
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-img")
        backend.add("TTS", "qwen3-tts", server_id="srv-b",
                    group_id="grp-tts")
        backend.hold("IMG", "qwen")
        backend.hold("TTS", "qwen3-tts")
        mgr = self._manager(backend, queue_timeout=5.0)
        a1 = asyncio.create_task(
            mgr.place("IMG", "qwen", "user:a1", wait_s=5.0))
        await asyncio.sleep(0)
        a2 = asyncio.create_task(
            mgr.place("IMG", "qwen", "user:a2", wait_s=5.0))
        await asyncio.sleep(0)
        b1 = asyncio.create_task(
            mgr.place("TTS", "qwen3-tts", "user:b1", wait_s=5.0))
        await asyncio.sleep(0)
        self.assertEqual(mgr.waiting_count(), 3)
        self.assertEqual(backend.leases, {})
        self.assertEqual(backend.releases, [])

        # 同时释放 IMG 与 TTS：按域公平，A1 与 B1 获得，A2（同域 FCFS 后者）等待
        backend.free("IMG", "qwen")
        backend.free("TTS", "qwen3-tts")
        mgr.notify()
        p_a1 = await asyncio.wait_for(a1, timeout=1.0)
        p_b1 = await asyncio.wait_for(b1, timeout=1.0)
        await asyncio.sleep(0.02)
        self.assertFalse(a2.done(), "域公平不得让 IMG 独占两个并发资源")
        self.assertEqual(mgr.waiting_count(), 1)
        self.assertEqual(p_a1["domain"], "IMG")
        self.assertEqual(p_b1["domain"], "TTS")

        # 新组未 adopt 的 A1 按明确 not_admitted 撤销 -> 释放组并唤醒 A2
        r = mgr.reject_placement(p_a1["placement_id"], 429, {
            "error": "not_admitted", "executed": False,
            "placement_id": p_a1["placement_id"],
        })
        self.assertTrue(r["retryable"])
        self.assertTrue(r["released"])
        await asyncio.sleep(0)
        p_a2 = await asyncio.wait_for(a2, timeout=1.0)
        self.assertEqual(p_a2["domain"], "IMG")
        self.assertEqual(mgr.waiting_count(), 0)
        # A1 旧 placement 已撤销
        self.assertIsNone(mgr.resolve_placement(p_a1["placement_id"]))

    async def test_fcfs_same_domain_same_model_waiter_order(self):
        backend = _FakeLeaseBackend()
        backend.add("IMG", "qwen", group_id="grp-a")
        backend.hold("IMG", "qwen")
        mgr = self._manager(backend)
        first = asyncio.create_task(
            mgr.place("IMG", "qwen", "user:first", wait_s=5.0))
        await asyncio.sleep(0)
        second = asyncio.create_task(
            mgr.place("IMG", "qwen", "user:second", wait_s=5.0))
        await asyncio.sleep(0)
        backend.free("IMG", "qwen")
        mgr.notify()
        p1 = await asyncio.wait_for(first, timeout=1.0)
        await asyncio.sleep(0.02)
        self.assertEqual(p1["owner"], "user:first")
        self.assertFalse(second.done())
        # 撤销第一个新组后可唤醒 FCFS 第二个
        mgr.reject_placement(p1["placement_id"], 503, {
            "error": "not_admitted", "executed": False,
            "placement_id": p1["placement_id"],
        })
        p2 = await asyncio.wait_for(second, timeout=1.0)
        self.assertEqual(p2["owner"], "user:second")

    async def test_random_placement_id_and_create_reuse_and_shape_immutable(self):
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("IMG", "qwen", group_id="grp-a", gpus=(0, 1),
                    workers=2, cards=2, capacity=2,
                    workers_map={"0": 1, "1": 1})
        mgr = self._manager(backend)
        p1 = await mgr.place("IMG", "qwen", "user:a", wait_s=0)
        p2 = await mgr.place("IMG", "qwen", "user:b", wait_s=0)
        self.assertRegex(p1["placement_id"], r"^plc_[A-Za-z0-9._:-]{1,127}$")
        self.assertNotEqual(p1["placement_id"], p2["placement_id"])
        self.assertTrue(p1["created_new_group"])
        self.assertFalse(p2["created_new_group"])
        self.assertEqual(p1["lease_id"], p2["lease_id"])
        self.assertEqual(p1["epoch"], p2["epoch"])
        self.assertEqual(p2["state"],
                         placement_runtime.STATE_CENTER_DISPATCHING)
        self.assertEqual(len(backend.leases), 1)
        self.assertEqual(p1["shape"], _shape(
            gpus=(0, 1), workers=2, cards=2, capacity=2,
            workers_map={"0": 1, "1": 1}))

        # 域级租约只绑定卡集 canonical shape：模型 profile（capacity/
        # workers_map/workers）变化不阻止复用，placement 记录新模型 profile
        # 而租约 lease_shape 保持不变。
        backend.cands[("IMG", "qwen")][0]["capacity"] = 1
        p3 = await mgr.place("IMG", "qwen", "user:c", wait_s=0)
        self.assertEqual(p3["lease_id"], p1["lease_id"])
        self.assertFalse(p3["created_new_group"])
        self.assertEqual(p3["capacity"], 1)
        self.assertEqual(p3["shape"], p1["shape"])
        backend.cands[("IMG", "qwen")][0]["capacity"] = 2
        backend.cands[("IMG", "qwen")][0]["workers_map"] = {
            "0": 2, "1": 0}
        backend.cands[("IMG", "qwen")][0]["workers"] = 2
        p4 = await mgr.place("IMG", "qwen", "user:d", wait_s=0)
        self.assertEqual(p4["lease_id"], p1["lease_id"])
        self.assertFalse(p4["created_new_group"])
        self.assertEqual(p4["workers_map"], {"0": 2, "1": 0})
        self.assertEqual(p4["shape"], p1["shape"])
        self.assertEqual(len(backend.leases), 1)
        self.assertEqual(backend.leases[p1["lease_id"]]["state"], "active")

    async def test_cross_model_reuses_domain_lease_with_distinct_profiles(self):
        backend = _FakeLeaseBackend(reuse=True)
        gid = placement.make_group_id("IMG", [0, 1])
        backend.add("IMG", "qwen", group_id=gid, gpus=(0, 1), workers=2,
                    cards=2, capacity=2,
                    workers_map={"0": 1, "1": 1}, mem=0)
        backend.add("IMG", "zimage", group_id=gid, gpus=(0, 1),
                    workers=4, cards=2, capacity=2,
                    workers_map={"0": 2, "1": 2}, mem=2048)
        mgr = self._manager(backend)
        canonical = placement.lease_shape_for_gpus([0, 1])
        pa = await mgr.place("IMG", "qwen", "user:a", wait_s=0)
        self.assertTrue(pa["created_new_group"])
        self.assertEqual(pa["model"], "qwen")
        self.assertEqual((pa["workers"], pa["mem_budget_mb"]), (2, 0))
        self.assertEqual(pa["shape"], canonical)
        self.assertEqual(pa["lease_shape"], canonical)
        # 同域不同模型同 gpus：复用同一 active 域级租约，模型 profile 独立
        pb = await mgr.place("IMG", "zimage", "user:b", wait_s=0)
        self.assertFalse(pb["created_new_group"])
        self.assertEqual(pb["lease_id"], pa["lease_id"])
        self.assertEqual(pb["epoch"], pa["epoch"])
        self.assertEqual(pb["group_id"], gid)
        self.assertEqual(pb["model"], "zimage")
        self.assertEqual((pb["workers"], pb["mem_budget_mb"]), (4, 2048))
        self.assertEqual(pb["workers_map"], {"0": 2, "1": 2})
        self.assertEqual(pb["shape"], canonical)
        self.assertEqual(pb["lease_shape"], canonical)
        lease = backend.leases[pa["lease_id"]]
        self.assertEqual(lease["workers"], 2)
        self.assertEqual(lease["mem_budget_mb"], 0)
        self.assertEqual(lease["shape"], canonical)
        self.assertEqual(len(backend.leases), 1)

        def payload(p):
            return {
                "placement_id": p["placement_id"],
                "request_id": p["request_id"],
                "attempt_id": p["attempt_id"],
                "domain": p["domain"], "model": p["model"],
                "group_id": p["group_id"], "gpus": list(p["gpus"]),
                "workers": int(p["workers"]),
                "mem_budget_mb": int(p["mem_budget_mb"]),
            }

        # 共享租约续期覆盖两个模型的 placement
        renew_exp = time.time() + 12345.0
        self.assertEqual(
            mgr.renew_lease_placements(
                pa["lease_id"], pa["epoch"], renew_exp), 2)
        for p in (pa, pb):
            self.assertGreaterEqual(
                mgr.get_placement(p["placement_id"])["expires_at"],
                renew_exp - 1.0)
        ra = mgr.adopt(payload(pa), server_id="srv-a")
        rb = mgr.adopt(payload(pb), server_id="srv-a")
        self.assertEqual(ra["lease_id"], rb["lease_id"])
        self.assertEqual(ra["epoch"], rb["epoch"])
        self.assertEqual((ra["model"], ra["workers"],
                          ra["mem_budget_mb"]), ("qwen", 2, 0))
        self.assertEqual((ra["cards"], ra["capacity"],
                          ra["workers_map"]), (2, 2, {"0": 1, "1": 1}))
        self.assertEqual((rb["model"], rb["workers"],
                          rb["mem_budget_mb"]), ("zimage", 4, 2048))
        self.assertEqual((rb["cards"], rb["capacity"],
                          rb["workers_map"]), (2, 2, {"0": 2, "1": 2}))
        self.assertEqual(ra["lease_shape"], canonical)
        self.assertEqual(rb["lease_shape"], canonical)
        self.assertEqual(mgr.get_placement(pa["placement_id"])["state"],
                         placement_runtime.STATE_DOMAIN_OWNED)
        self.assertEqual(mgr.get_placement(pb["placement_id"])["state"],
                         placement_runtime.STATE_DOMAIN_OWNED)
        self.assertEqual(
            mgr._lease_placements[pa["lease_id"]],
            {pa["placement_id"], pb["placement_id"]})
        self.assertEqual(
            mgr._lease_adoptions[pa["lease_id"]],
            {pa["placement_id"], pb["placement_id"]})
        self.assertEqual(
            mgr.resolve_placement(pa["placement_id"], "srv-a")["domain"],
            "IMG")
        self.assertEqual(
            mgr.resolve_placement(pb["placement_id"], "srv-a")["domain"],
            "IMG")
        self.assertEqual(
            mgr.group_occupancy().get(("srv-a", "IMG", gid)), 2)

    async def test_invalid_candidate_profile_fails_closed_at_commit(self):
        backend = _FakeLeaseBackend(reuse=False)
        backend.add("IMG", "qwen", group_id=placement.make_group_id(
            "IMG", [0]), gpus=(0,), workers=1, cards=1, capacity=1,
            workers_map={"0": 1})
        backend.cands[("IMG", "qwen")][0]["workers_map"] = {"0": 2}
        mgr = self._manager(backend)
        with self.assertRaises(placement_runtime.PlacementStorageError) as ctx:
            await mgr.place("IMG", "qwen", "user:a", wait_s=0)
        self.assertEqual(ctx.exception.status_code, 503)
        # commit fail-closed 后新组孤儿不得泄漏
        self.assertTrue(all(l["state"] == "released"
                            for l in backend.leases.values()))
        self.assertEqual(
            mgr.get_placement(
                next(iter(mgr._placements)))["state"],
            placement_runtime.STATE_CENTER_FAILED)

    async def test_cross_model_different_gpus_do_not_share_lease(self):
        backend = _FakeLeaseBackend(reuse=True)
        g0 = placement.make_group_id("IMG", [0])
        g1 = placement.make_group_id("IMG", [1])
        backend.add("IMG", "qwen", group_id=g0, gpus=(0,), workers=2,
                    cards=1, capacity=2, workers_map={"0": 2})
        backend.add("IMG", "zimage", group_id=g1, gpus=(1,), workers=1,
                    cards=1, capacity=1)
        mgr = self._manager(backend)
        pa = await mgr.place("IMG", "qwen", "user:a", wait_s=0)
        pb = await mgr.place("IMG", "zimage", "user:b", wait_s=0)
        self.assertNotEqual(pa["group_id"], pb["group_id"])
        self.assertNotEqual(pa["lease_id"], pb["lease_id"])
        self.assertTrue(pa["created_new_group"])
        self.assertTrue(pb["created_new_group"])
        self.assertEqual(pa["gpus"], [0])
        self.assertEqual(pb["gpus"], [1])
        self.assertEqual(len(backend.leases), 2)

    async def test_shared_domain_lease_release_blocked_by_second_model_ref(self):
        backend = _FakeLeaseBackend(reuse=True)
        gid = placement.make_group_id("IMG", [0])
        backend.add("IMG", "qwen", group_id=gid, gpus=(0,), workers=1,
                    cards=1, capacity=1)
        backend.add("IMG", "zimage", group_id=gid, gpus=(0,), workers=2,
                    cards=1, capacity=2, workers_map={"0": 2})
        mgr = self._manager(backend)
        pa = await mgr.place("IMG", "qwen", "user:a", wait_s=0)
        pb = await mgr.place("IMG", "zimage", "user:b", wait_s=0)
        self.assertEqual(pa["lease_id"], pb["lease_id"])
        self.assertTrue(pa["created_new_group"])
        self.assertFalse(pb["created_new_group"])
        # orphan：另一模型 B 仍活跃引用共享租约 -> 不得释放
        expected = {
            "server_id": "srv-a", "domain": "IMG", "group_id": gid,
            "shape": placement.lease_shape_for_gpus([0]),
        }
        self.assertEqual(
            mgr._release_orphan_lease(
                pa["lease_id"], pa["epoch"], expected), "rejected")
        self.assertEqual(
            backend.leases[pa["lease_id"]]["state"], "active")
        # 创建者 A 结束：B 仍引用共享租约 -> 不得释放
        r = mgr.reject_placement(pa["placement_id"], 429, {
            "error": "not_admitted", "executed": False,
            "placement_id": pa["placement_id"]})
        self.assertTrue(r["retryable"])
        self.assertFalse(r["released"])
        self.assertEqual(
            backend.leases[pa["lease_id"]]["state"], "active")
        self.assertEqual(backend.releases, [])
        # B 也终态（未 adopt/未发送）后，共享租约由创建者 A 自动回收
        mgr.finish_placement(pb["placement_id"])
        self.assertEqual(
            backend.leases[pa["lease_id"]]["state"], "released")
        self.assertEqual(len(backend.releases), 1)

    async def test_shared_lease_no_early_release_then_auto_reclaim(self):
        backend = _FakeLeaseBackend(reuse=True)
        gid = placement.make_group_id("IMG", [0])
        backend.add("IMG", "qwen", group_id=gid, gpus=(0,), workers=1,
                    cards=1, capacity=1)
        backend.add("IMG", "zimage", group_id=gid, gpus=(0,), workers=2,
                    cards=1, capacity=2, workers_map={"0": 2})
        mgr = self._manager(backend)
        pa = await mgr.place("IMG", "qwen", "user:a", wait_s=0)
        pb = await mgr.place("IMG", "zimage", "user:b", wait_s=0)
        lid = pa["lease_id"]
        self.assertEqual(lid, pb["lease_id"])
        # A(创建者) 先终态但 B 仍活跃：不得提前释放
        mgr.finish_placement(pa["placement_id"])
        self.assertEqual(backend.leases[lid]["state"], "active")
        self.assertEqual(backend.releases, [])
        self.assertEqual(
            mgr._lease_placements.get(lid, set()), {pb["placement_id"]})
        # B 也终态后自动回收共享租约（虽 B 非创建者）
        mgr.finish_placement(pb["placement_id"])
        self.assertEqual(backend.leases[lid]["state"], "released")
        self.assertEqual(len(backend.releases), 1)

    async def test_release_claim_and_orphan_validate_canonical_lease_shape(self):
        backend = _FakeLeaseBackend(reuse=False)
        gid = placement.make_group_id("IMG", [0, 1])
        backend.add("IMG", "qwen", group_id=gid, gpus=(0, 1), workers=2,
                    cards=2, capacity=2,
                    workers_map={"0": 1, "1": 1})
        mgr = self._manager(backend)
        p = await mgr.place("IMG", "qwen", "user:a", wait_s=0)
        # 租约 shape 被改为旧模型级非法形状：claim 必须 fail-closed 不释放
        model_shape = {"gpus": [0, 1], "workers": 4, "mem_budget_mb": 0,
                       "cards": 2, "capacity": 2,
                       "workers_map": {"0": 2, "1": 2}}
        backend.leases[p["lease_id"]]["shape"] = model_shape
        r = mgr.reject_placement(p["placement_id"], 429, {
            "error": "not_admitted", "executed": False,
            "placement_id": p["placement_id"]})
        self.assertFalse(r["released"])
        self.assertEqual(backend.leases[p["lease_id"]]["state"], "active")
        # 恢复 canonical shape 后可正常按 claim 释放
        backend.leases[p["lease_id"]]["shape"] = (
            placement.lease_shape_for_gpus([0, 1]))
        mgr.finish_placement(p["placement_id"])
        self.assertEqual(backend.leases[p["lease_id"]]["state"], "released")

        # orphan：旧模型级 shape 不自动释放，租约保持占卡
        backend2 = _FakeLeaseBackend(reuse=False)
        backend2.add("IMG", "qwen", server_id="srv-a", group_id=gid,
                     gpus=(0, 1), workers=2, cards=2, capacity=2,
                     workers_map={"0": 1, "1": 1})
        started = threading.Event()
        allow = threading.Event()
        orig_acquire = backend2.acquire_fn

        def acquire_bad_shape(cand, ttl):
            if not started.is_set():
                started.set()
                allow.wait(2.0)
            res = orig_acquire(cand, ttl)
            if isinstance(res, dict) and res.get("lease_id"):
                backend2.leases[res["lease_id"]]["shape"] = model_shape
            return res

        backend2.acquire_fn = acquire_bad_shape
        mgr2 = self._manager(backend2, orphan_max_attempts=2,
                             orphan_retry_delay_s=0.02)
        task = asyncio.create_task(
            mgr2.place("IMG", "qwen", "user:a", wait_s=5.0))
        await asyncio.sleep(0)
        self.assertTrue(started.wait(2.0))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        allow.set()
        await asyncio.sleep(0.25)
        active = [l for l in backend2.leases.values()
                  if l["state"] == "active"]
        self.assertTrue(active, "旧模型级 shape 的 orphan 不得自动释放")

    async def test_adopt_idempotent_shape_server_expiry_and_epoch(self):
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("OCR", "mineru", server_id="srv-a", group_id="grp-ocr",
                    gpus=(0,), workers=1, cards=1, capacity=1,
                    workers_map={"0": 1})
        mgr = self._manager(backend, placement_ttl_s=0.05)
        p = await mgr.place("OCR", "mineru", "user:alice", wait_s=0)
        payload = {
            "placement_id": p["placement_id"], "request_id": p["request_id"],
            "attempt_id": p["attempt_id"], "domain": "OCR",
            "model": "mineru", "group_id": "grp-ocr", "gpus": [0],
            "workers": 1, "mem_budget_mb": 0,
        }
        # server 归属错误 404
        with self.assertRaises(placement_runtime.PlacementNotFound) as ctx:
            mgr.adopt(dict(payload, server_id="srv-b"), server_id="srv-b")
        self.assertEqual(ctx.exception.status_code, 404)
        # 形状/域/模型/组错误均 400，且不改变 placement 状态
        for bad in (
            {"gpus": [0, 1]}, {"workers": 2}, {"mem_budget_mb": 1},
            {"domain": "IMG"}, {"model": "vl"}, {"group_id": "grp-x"},
            {"request_id": "req-other"}, {"attempt_id": "att-other"},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(placement_runtime.PlacementError) as c2:
                    mgr.adopt(dict(payload, **bad), server_id="srv-a")
                self.assertEqual(c2.exception.status_code, 400)
        self.assertEqual(
            mgr.get_placement(p["placement_id"])["state"],
            placement_runtime.STATE_CENTER_DISPATCHING)
        # 首次 adopt 成功 -> DOMAIN_OWNED
        r1 = mgr.adopt(dict(payload, server_id="srv-b"), server_id="srv-a")
        self.assertTrue(r1["ok"])
        self.assertEqual(r1["lease_id"], p["lease_id"])
        self.assertEqual(r1["epoch"], p["epoch"])
        self.assertEqual(r1["server_id"], "srv-a")
        self.assertEqual(mgr.get_placement(p["placement_id"])["state"],
                         placement_runtime.STATE_DOMAIN_OWNED)
        # 幂等重试返回同一 lease_id/epoch，不新建组
        r2 = mgr.adopt(payload, server_id="srv-a")
        self.assertEqual(r2, r1)
        self.assertEqual(len(backend.leases), 1)
        # 过期 placement 返回 410
        await asyncio.sleep(0.08)
        with self.assertRaises(placement_runtime.PlacementGone) as ctx:
            mgr.adopt(payload, server_id="srv-a")
        self.assertEqual(ctx.exception.status_code, 410)

    async def test_rejection_only_complete_not_admitted_retryable(self):
        complete = {
            "error": "not_admitted", "executed": False,
            "placement_id": "plc_x",
        }
        for status in (400, 429, 503):
            self.assertTrue(placement_runtime.is_not_admitted_rejection(
                status, complete, "plc_x"))
        bad_cases = [
            (200, complete), (500, complete), (404, complete),
            (429, {"error": "not_admitted", "placement_id": "plc_x"}),
            (429, {"error": "not_admitted", "executed": True,
                   "placement_id": "plc_x"}),
            (429, {"error": "not_admitted", "executed": 0,
                   "placement_id": "plc_x"}),
            (429, {"error": "denied", "executed": False,
                   "placement_id": "plc_x"}),
            (429, {"error": "not_admitted", "executed": False,
                   "placement_id": "plc_other"}),
            (429, {"error": "not_admitted", "executed": False}),
            (429, "not json"), (429, None), (429, []),
        ]
        for status, body in bad_cases:
            with self.subTest(status=status, body=body):
                self.assertFalse(
                    placement_runtime.is_not_admitted_rejection(
                        status, body, "plc_x"))

    async def test_reject_release_boundaries_new_reused_adopted_uncertain(self):
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("IMG", "qwen", group_id="grp-a", gpus=(0,),
                    workers=1, cards=1, capacity=1)
        mgr = self._manager(backend)

        # 新组未 adopt：明确 not_admitted -> 撤销并释放
        p_new = await mgr.place("IMG", "qwen", "user:a", wait_s=0)
        self.assertTrue(p_new["created_new_group"])
        r = mgr.reject_placement(p_new["placement_id"], 503, {
            "error": "not_admitted", "executed": False,
            "placement_id": p_new["placement_id"]})
        self.assertTrue(r["released"])
        self.assertTrue(r["retryable"])
        lease = backend.leases[p_new["lease_id"]]
        self.assertEqual(lease["state"], "released")
        self.assertEqual(len(backend.releases), 1)

        # 复用组：拒绝只结束请求，不释放组
        p1 = await mgr.place("IMG", "qwen", "user:a", wait_s=0)
        p2 = await mgr.place("IMG", "qwen", "user:b", wait_s=0)
        self.assertTrue(p1["created_new_group"])
        self.assertFalse(p2["created_new_group"])
        r2 = mgr.reject_placement(p2["placement_id"], 429, {
            "error": "not_admitted", "executed": False,
            "placement_id": p2["placement_id"]})
        self.assertTrue(r2["retryable"])
        self.assertFalse(r2["released"])
        self.assertEqual(backend.leases[p1["lease_id"]]["state"], "active")
        # p1/p2 均终态未 adopt/未发送：最后一个引用结束后创建者 p1 自动回收
        r1 = mgr.reject_placement(p1["placement_id"], 429, {
            "error": "not_admitted", "executed": False,
            "placement_id": p1["placement_id"]})
        self.assertTrue(r1["retryable"])
        self.assertTrue(r1["released"])
        self.assertEqual(backend.leases[p1["lease_id"]]["state"], "released")

        # 已 adopt：任何拒绝/失败都不释放、不回退、不重放
        p3 = await mgr.place("IMG", "qwen", "user:c", wait_s=0)
        self.assertTrue(p3["created_new_group"])
        payload = {
            "placement_id": p3["placement_id"],
            "request_id": p3["request_id"],
            "attempt_id": p3["attempt_id"], "domain": "IMG", "model": "qwen",
            "group_id": "grp-a", "gpus": [0], "workers": 1,
            "mem_budget_mb": 0,
        }
        ok = mgr.adopt(payload, server_id="srv-a")
        self.assertEqual(ok["lease_id"], p3["lease_id"])
        r3 = mgr.reject_placement(p3["placement_id"], 429, {
            "error": "not_admitted", "executed": False,
            "placement_id": p3["placement_id"]})
        self.assertFalse(r3["retryable"])
        self.assertFalse(r3["released"])
        self.assertEqual(backend.leases[p3["lease_id"]]["state"], "active")
        self.assertEqual(mgr.get_placement(p3["placement_id"])["state"],
                         placement_runtime.STATE_DOMAIN_OWNED)
        # 已 adopt 后 abort/已发送失败也不释放
        a3 = mgr.abort_placement(p3["placement_id"], sent=False)
        self.assertFalse(a3["released"])
        self.assertFalse(a3["retryable"])
        self.assertEqual(backend.leases[p3["lease_id"]]["state"], "active")

        # 状态不明（已发送后超时/断连）：不释放、不重放
        backend.cands[("IMG", "qwen")][0]["group_id"] = "grp-b"
        backend.cands[("IMG", "qwen")][0]["gpus"] = [1]
        backend.cands[("IMG", "qwen")][0]["lease_shape"] = (
            placement.lease_shape_for_gpus([1]))
        backend.cands[("IMG", "qwen")][0]["actual_gpus"] = [1]
        backend.cands[("IMG", "qwen")][0]["workers_map"] = {"1": 1}
        p4 = await mgr.place("IMG", "qwen", "user:d", wait_s=0)
        self.assertTrue(p4["created_new_group"])
        mgr.mark_sent(p4["placement_id"])
        a4 = mgr.abort_placement(p4["placement_id"])
        self.assertFalse(a4["released"])
        self.assertFalse(a4["retryable"])
        self.assertEqual(backend.leases[p4["lease_id"]]["state"], "active")
        # 不完整/错误拒绝信号视为不明：不得释放/重放
        bad = mgr.reject_placement(p4["placement_id"], 500, {
            "error": "not_admitted", "executed": False,
            "placement_id": p4["placement_id"]})
        self.assertFalse(bad["retryable"])
        self.assertFalse(bad["released"])
        self.assertEqual(backend.leases[p4["lease_id"]]["state"], "active")
        # 未发送前 abort 新组可撤销释放
        backend.cands[("IMG", "qwen")][0]["group_id"] = "grp-c"
        backend.cands[("IMG", "qwen")][0]["gpus"] = [2]
        backend.cands[("IMG", "qwen")][0]["lease_shape"] = (
            placement.lease_shape_for_gpus([2]))
        backend.cands[("IMG", "qwen")][0]["actual_gpus"] = [2]
        backend.cands[("IMG", "qwen")][0]["workers_map"] = {"2": 1}
        p5 = await mgr.place("IMG", "qwen", "user:e", wait_s=0)
        a5 = mgr.abort_placement(p5["placement_id"], sent=False)
        self.assertTrue(a5["released"])
        self.assertTrue(a5["retryable"])
        self.assertEqual(backend.leases[p5["lease_id"]]["state"], "released")

    async def test_exclude_candidate_allows_switch_after_not_admitted(self):
        backend = _FakeLeaseBackend(reuse=False)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a")
        backend.add("IMG", "qwen", server_id="srv-b", group_id="grp-b",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        mgr = self._manager(backend)
        p1 = await mgr.place("IMG", "qwen", "user:a", wait_s=0)
        self.assertEqual(p1["server_id"], "srv-a")
        mgr.reject_placement(p1["placement_id"], 429, {
            "error": "not_admitted", "executed": False,
            "placement_id": p1["placement_id"]})
        p2 = await mgr.place(
            "IMG", "qwen", "user:a", request_id=p1["request_id"],
            attempt_id=p1["attempt_id"] + "2", wait_s=0,
            exclude=[(p1["server_id"], p1["group_id"])])
        self.assertEqual(p2["server_id"], "srv-b")
        self.assertNotEqual(p2["placement_id"], p1["placement_id"])

    async def test_red_mark_sent_sticky_and_finish_not_retryable_but_reclaims(self):
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("IMG", "qwen", group_id="grp-a", gpus=(0,),
                    workers=1, cards=1, capacity=1)
        mgr = self._manager(backend)
        # mark_sent 后显式 abort(sent=False) 不得覆盖粘性 sent
        p1 = await mgr.place("IMG", "qwen", "user:a", wait_s=0)
        mgr.mark_sent(p1["placement_id"])
        r = mgr.abort_placement(p1["placement_id"], sent=False)
        self.assertFalse(r["released"])
        self.assertFalse(r["retryable"])
        self.assertEqual(backend.leases[p1["lease_id"]]["state"], "active")
        self.assertEqual(mgr.get_placement(p1["placement_id"])["state"],
                         placement_runtime.STATE_CENTER_FAILED)
        self.assertFalse(mgr.get_placement(p1["placement_id"])["retryable"])
        # finish 后再 abort：终态不可重试，但未发送未 adopt 的新组安全回收
        backend.cands[("IMG", "qwen")][0]["group_id"] = "grp-b"
        backend.cands[("IMG", "qwen")][0]["gpus"] = [1]
        backend.cands[("IMG", "qwen")][0]["lease_shape"] = (
            placement.lease_shape_for_gpus([1]))
        backend.cands[("IMG", "qwen")][0]["actual_gpus"] = [1]
        backend.cands[("IMG", "qwen")][0]["workers_map"] = {"1": 1}
        p2 = await mgr.place("IMG", "qwen", "user:b", wait_s=0)
        self.assertTrue(p2["created_new_group"])
        mgr.finish_placement(p2["placement_id"])
        self.assertEqual(mgr.get_placement(p2["placement_id"])["state"],
                         placement_runtime.STATE_CENTER_FINISHED)
        r2 = mgr.abort_placement(p2["placement_id"], sent=False)
        self.assertFalse(r2["retryable"])
        self.assertTrue(r2["released"])
        self.assertEqual(backend.leases[p2["lease_id"]]["state"], "released")

    async def test_red_sweep_reclaims_orphan_new_group_only_when_safe(self):
        clock = {"t": time.time()}
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        mgr = self._manager(backend, placement_ttl_s=1.0,
                            clock=lambda: clock["t"])
        p = await mgr.place("IMG", "qwen", "user:a", wait_s=0,
                            placement_ttl_s=1.0)
        self.assertTrue(p["created_new_group"])
        clock["t"] += 2.0
        # 过期 sweep：新组未 adopt/未发送且无其它引用 -> 安全回收
        self.assertEqual(mgr.get_placement(p["placement_id"])["state"],
                         placement_runtime.STATE_CENTER_EXPIRED)
        self.assertEqual(backend.leases[p["lease_id"]]["state"], "released")
        self.assertFalse(mgr.get_placement(p["placement_id"])["retryable"])
        # 复用组过期/已发送/已 adopt 绝不释放
        backend.cands[("IMG", "qwen")][0]["group_id"] = "grp-b"
        backend.cands[("IMG", "qwen")][0]["gpus"] = [1]
        backend.cands[("IMG", "qwen")][0]["lease_shape"] = (
            placement.lease_shape_for_gpus([1]))
        backend.cands[("IMG", "qwen")][0]["actual_gpus"] = [1]
        backend.cands[("IMG", "qwen")][0]["workers_map"] = {"1": 1}
        p_sent = await mgr.place("IMG", "qwen", "user:b", wait_s=0,
                                 placement_ttl_s=1.0)
        mgr.mark_sent(p_sent["placement_id"])
        clock["t"] += 2.0
        self.assertEqual(mgr.get_placement(p_sent["placement_id"])["state"],
                         placement_runtime.STATE_CENTER_EXPIRED)
        self.assertEqual(backend.leases[p_sent["lease_id"]]["state"],
                         "active")

    async def test_red_attempt_index_rejects_duplicate_until_explicit_retry(self):
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("IMG", "qwen", group_id="grp-a", gpus=(0,),
                    workers=1, cards=1, capacity=1)
        mgr = self._manager(backend)
        p1 = await mgr.place("IMG", "qwen", "user:a",
                             request_id="req-1", attempt_id="att-1",
                             wait_s=0)
        # 同 (request_id, attempt_id) 在 DISPATCHING 拒绝新放置
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-1", attempt_id="att-1",
                            wait_s=0)
        # 有效 not_admitted 结束旧尝试后允许显式新 attempt
        r = mgr.reject_placement(p1["placement_id"], 429, {
            "error": "not_admitted", "executed": False,
            "placement_id": p1["placement_id"]})
        self.assertTrue(r["retryable"])
        p2 = await mgr.place("IMG", "qwen", "user:a",
                             request_id="req-1", attempt_id="att-2",
                             wait_s=0)
        self.assertNotEqual(p2["placement_id"], p1["placement_id"])
        # 已 adopt 后同 attempt / 同 request 重试拒绝
        payload = {
            "placement_id": p2["placement_id"],
            "request_id": p2["request_id"], "attempt_id": p2["attempt_id"],
            "domain": "IMG", "model": "qwen", "group_id": "grp-a",
            "gpus": [0], "workers": 1, "mem_budget_mb": 0,
        }
        mgr.adopt(payload, server_id="srv-a")
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-1", attempt_id="att-2",
                            wait_s=0)
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-1", attempt_id="att-3",
                            wait_s=0)

    async def test_red_adopt_atomic_with_release_and_requires_domain_owned_resolve(self):
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("OCR", "mineru", server_id="srv-a", group_id="grp-ocr",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        mgr = self._manager(backend)
        p = await mgr.place("OCR", "mineru", "user:alice", wait_s=0)
        # 未 adopt 前对象 resolver 不得接受 CENTER_DISPATCHING
        self.assertIsNone(mgr.resolve_placement(p["placement_id"]))
        payload = {
            "placement_id": p["placement_id"],
            "request_id": p["request_id"], "attempt_id": p["attempt_id"],
            "domain": "OCR", "model": "mineru", "group_id": "grp-ocr",
            "gpus": [0], "workers": 1, "mem_budget_mb": 0,
        }
        inside = threading.Event()
        release_started = threading.Event()
        observed = []
        orig_validate = mgr._validate_lease_locked

        def slow_validate(*args, **kwargs):
            inside.set()
            release_started.wait(2.0)
            return orig_validate(*args, **kwargs)

        mgr._validate_lease_locked = slow_validate
        orig_release = backend.release_fn

        def release_wrap(lid, epoch):
            release_started.set()
            with backend.tx_lock:
                observed.append(
                    mgr._placements[p["placement_id"]]["state"])
                return orig_release(lid, epoch)

        backend.release_fn = release_wrap
        # 重新绑定 manager 使用的 release_fn（构造时保存）
        mgr._release_fn = release_wrap
        rel_thread = threading.Thread(
            target=lambda: release_wrap(p["lease_id"], p["epoch"]),
            daemon=True)
        rel_thread.start()

        def do_adopt():
            try:
                return mgr.adopt(payload, server_id="srv-a")
            except Exception as exc:  # pragma: no cover
                return exc

        adopt_thread = threading.Thread(
            target=lambda: adopt_result.append(do_adopt()), daemon=True)
        adopt_result = []
        adopt_thread.start()
        self.assertTrue(inside.wait(2.0), "adopt 未进入 lease 校验")
        release_started.set()
        adopt_thread.join(timeout=3.0)
        rel_thread.join(timeout=3.0)
        self.assertTrue(adopt_result)
        if isinstance(adopt_result[0], Exception):
            # 若释放先执行导致 adopt 410/其他，也必须是单一锁序而非双占
            self.assertIsInstance(adopt_result[0],
                                  placement_runtime.PlacementError)
        else:
            self.assertTrue(adopt_result[0]["ok"])
            self.assertEqual(observed, [placement_runtime.STATE_DOMAIN_OWNED])
        # adopt 后 resolver 接受且仅 DOMAIN_OWNED
        p2 = await mgr.place("OCR", "mineru", "user:bob", wait_s=0)
        self.assertIsNone(mgr.resolve_placement(p2["placement_id"]))
        payload2 = dict(payload, placement_id=p2["placement_id"],
                        request_id=p2["request_id"],
                        attempt_id=p2["attempt_id"])
        # 若 p 已被并发 release，p2 可能无 active lease；跳过若已释放
        if backend.leases[p2["lease_id"]]["state"] == "active":
            mgr.adopt(payload2, server_id="srv-a")
            self.assertIsNotNone(mgr.resolve_placement(p2["placement_id"]))

    async def test_red_event_loop_not_blocked_and_notify_nonblocking(self):
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("IMG", "qwen", group_id="grp-a", gpus=(0,),
                    workers=1, cards=1, capacity=1)
        started = threading.Event()
        allow = threading.Event()
        orig_acquire = backend.acquire_fn

        def slow_acquire(cand, ttl_s):
            if not started.is_set():
                started.set()
                allow.wait(2.0)
            return orig_acquire(cand, ttl_s)

        backend.acquire_fn = slow_acquire
        mgr = self._manager(backend)
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.01)

        tick_task = asyncio.create_task(ticker())
        timer = threading.Timer(0.15, allow.set)
        timer.start()
        try:
            p = await asyncio.wait_for(
                mgr.place("IMG", "qwen", "user:a", wait_s=2.0), timeout=2.0)
            self.assertTrue(p["ok"] if "ok" in p else True)
        finally:
            timer.cancel()
            tick_task.cancel()
            try:
                await tick_task
            except asyncio.CancelledError:
                pass
        self.assertTrue(started.is_set())
        self.assertGreaterEqual(ticks, 5,
                                "事件循环在 pump/acquire 回调期间被阻塞")
        # 事件循环内 notify 不阻塞
        t0 = time.monotonic()
        mgr.notify()
        self.assertLess(time.monotonic() - t0, 0.1)

    async def test_red_exclude_tuple_pair_ttl_and_adopt_clock_refresh(self):
        backend = _FakeLeaseBackend(reuse=False)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-b",
                    gpus=(1,), workers=1, cards=1, capacity=1,
                    workers_map={"1": 1})
        mgr = self._manager(backend)
        # 二元 tuple exclude 必须只排除该 (server, group)，不得按 server 通配
        p = await mgr.place("IMG", "qwen", "user:a", wait_s=0,
                            exclude=("srv-a", "grp-a"), ttl_s=0.5)
        self.assertEqual(p["group_id"], "grp-b")
        self.assertGreaterEqual(backend.acquire_calls[-1], 1)
        now = time.time()
        self.assertGreater(backend.leases[p["lease_id"]]["expires_at"], now)
        with self.assertRaises(placement_runtime.PlacementValidationError):
            await mgr.place("IMG", "qwen", "user:a", wait_s=0, ttl_s=0)
        # adopt 在慢锁等待后必须刷新 now，过期 placement 返回 410
        base = time.time()
        fake_clock = {"t": base}
        backend2 = _FakeLeaseBackend(reuse=True)
        backend2.add("OCR", "mineru", server_id="srv-a",
                     group_id="grp-ocr", gpus=(0,), workers=1, cards=1,
                     capacity=1)
        mgr2 = self._manager(backend2, placement_ttl_s=1.0,
                             clock=lambda: fake_clock["t"])
        self.addCleanup(mgr2.shutdown)
        p2 = await mgr2.place("OCR", "mineru", "user:alice", wait_s=0,
                              placement_ttl_s=1.0)
        payload = {
            "placement_id": p2["placement_id"],
            "request_id": p2["request_id"], "attempt_id": p2["attempt_id"],
            "domain": "OCR", "model": "mineru", "group_id": "grp-ocr",
            "gpus": [0], "workers": 1, "mem_budget_mb": 0,
        }
        mgr2._lock.acquire()
        result = []

        def adopt_late():
            try:
                result.append(mgr2.adopt(payload, server_id="srv-a"))
            except Exception as exc:
                result.append(exc)

        th = threading.Thread(target=adopt_late, daemon=True)
        th.start()
        time.sleep(0.08)
        fake_clock["t"] = base + 5.0
        mgr2._lock.release()
        th.join(timeout=2.0)
        self.assertTrue(result)
        self.assertIsInstance(result[0], placement_runtime.PlacementGone)
        self.assertEqual(result[0].status_code, 410)
        self.assertEqual(mgr2.get_placement(p2["placement_id"])["state"],
                         placement_runtime.STATE_CENTER_EXPIRED)

    async def test_red_cross_loop_notify_during_blocked_acquire(self):
        backend = _FakeLeaseBackend(reuse=False)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        backend.add("TTS", "qwen3-tts", server_id="srv-b",
                    group_id="grp-tts", gpus=(0,), workers=1, cards=1,
                    capacity=1)
        started = threading.Event()
        allow = threading.Event()
        orig_acquire = backend.acquire_fn

        def slow_acquire(cand, ttl_s):
            if cand["domain"] == "IMG" and not started.is_set():
                started.set()
                allow.wait(2.0)
            return orig_acquire(cand, ttl_s)

        backend.acquire_fn = slow_acquire
        mgr = self._manager(backend, queue_timeout=5.0)

        def run_loop(coro_factory, out):
            loop = asyncio.new_event_loop()
            try:
                out.append(loop.run_until_complete(coro_factory()))
            except BaseException as exc:  # pragma: no cover
                out.append(exc)
            finally:
                loop.close()

        out1, out2 = [], []
        t1 = threading.Thread(
            target=run_loop,
            args=(lambda: mgr.place("IMG", "qwen", "user:a", wait_s=5.0),
                  out1), daemon=True)
        t1.start()
        self.assertTrue(started.wait(2.0))
        t2 = threading.Thread(
            target=run_loop,
            args=(lambda: mgr.place("TTS", "qwen3-tts", "user:b",
                                    wait_s=5.0), out2), daemon=True)
        t2.start()
        time.sleep(0.05)
        t0 = time.monotonic()
        mgr.notify()
        self.assertLess(time.monotonic() - t0, 0.1,
                        "notify 在 acquire 阻塞期间被 manager 锁阻塞")
        allow.set()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        self.assertEqual(len(out1), 1)
        self.assertEqual(len(out2), 1)
        self.assertNotIsInstance(out1[0], Exception)
        self.assertNotIsInstance(out2[0], Exception)

    async def test_red_sweep_reclaims_reused_sent_adopted_not_released(self):
        clock = {"t": time.time()}
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        mgr = self._manager(backend, placement_ttl_s=1.0,
                            clock=lambda: clock["t"])
        p1 = await mgr.place("IMG", "qwen", "user:a", wait_s=0,
                             placement_ttl_s=1.0)
        p2 = await mgr.place("IMG", "qwen", "user:b", wait_s=0,
                             placement_ttl_s=1.0)
        self.assertFalse(p2["created_new_group"])
        clock["t"] += 2.0
        mgr.get_placement(p2["placement_id"])
        # 未 adopt/未发送的共享引用都过期：创建者可安全自动回收
        self.assertEqual(backend.leases[p1["lease_id"]]["state"], "released")
        # 新组 + 共享复用：其中第二个 placement adopt 后过期也不释放
        clock["t"] = time.time()
        p3 = await mgr.place("IMG", "qwen", "user:c", wait_s=0,
                             placement_ttl_s=1.0)
        p4 = await mgr.place("IMG", "qwen", "user:d", wait_s=0,
                             placement_ttl_s=1.0)
        self.assertTrue(p3["created_new_group"])
        self.assertFalse(p4["created_new_group"])
        payload = {
            "placement_id": p4["placement_id"],
            "request_id": p4["request_id"], "attempt_id": p4["attempt_id"],
            "domain": "IMG", "model": "qwen", "group_id": "grp-a",
            "gpus": [0], "workers": 1, "mem_budget_mb": 0,
        }
        mgr.adopt(payload, server_id="srv-a")
        clock["t"] += 2.0
        mgr.get_placement(p4["placement_id"])
        self.assertEqual(backend.leases[p3["lease_id"]]["state"], "active")


    async def test_red2_release_revalidation_and_new_reference_cancels_claim(self):
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        mgr = self._manager(backend)
        p1 = await mgr.place("IMG", "qwen", "user:a", wait_s=0)
        rec = mgr._placements[p1["placement_id"]]
        now = time.time()
        with mgr._lock:
            rec["state"] = placement_runtime.STATE_CENTER_FINISHED
            rec["failed_reason"] = "finished"
            rec["closed_at"] = now
            rec["sent"] = False
            claim = mgr._claim_release_locked(rec)
        self.assertIsNotNone(claim)
        self.assertTrue(rec["reservation_release_pending"])
        self.assertIn(p1["placement_id"],
                      mgr._pending_release_leases[p1["lease_id"]])
        # 释放 claim 待执行期间，新 placement 复用同组 -> 新引用必须取消 claim
        p2 = await mgr.place("IMG", "qwen", "user:b", wait_s=0)
        self.assertFalse(p2["created_new_group"])
        self.assertEqual(p2["lease_id"], p1["lease_id"])
        self.assertFalse(rec["reservation_release_pending"])
        self.assertEqual(mgr._pending_release_leases, {})
        self.assertEqual(mgr._pending_release_groups, {})
        # 新 placement 再 adopt；随后执行旧 claim 也不得释放 active 租约
        payload2 = {
            "placement_id": p2["placement_id"],
            "request_id": p2["request_id"], "attempt_id": p2["attempt_id"],
            "domain": "IMG", "model": "qwen", "group_id": "grp-a",
            "gpus": [0], "workers": 1, "mem_budget_mb": 0,
        }
        r = mgr.adopt(payload2, server_id="srv-a")
        self.assertEqual(r["lease_id"], p1["lease_id"])
        outcomes = mgr._perform_release_claims([claim])
        self.assertFalse(outcomes.get(p1["placement_id"]))
        self.assertEqual(backend.leases[p1["lease_id"]]["state"], "active")
        self.assertEqual(mgr.get_placement(p2["placement_id"])["state"],
                         placement_runtime.STATE_DOMAIN_OWNED)
        self.assertIsNotNone(mgr.resolve_placement(p2["placement_id"]))

    async def test_red2_release_failure_clears_pending_and_retries(self):
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        mgr = self._manager(backend)
        p = await mgr.place("IMG", "qwen", "user:a", wait_s=0)
        rec = mgr._placements[p["placement_id"]]
        with mgr._lock:
            rec["state"] = placement_runtime.STATE_CENTER_FINISHED
            rec["failed_reason"] = "finished"
            rec["closed_at"] = time.time()
            rec["sent"] = False
            claim = mgr._claim_release_locked(rec)
        self.assertIsNotNone(claim)
        orig_release = backend.release_fn
        calls = {"n": 0}

        def flaky_release(lid, epoch):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("release db down")
            return orig_release(lid, epoch)

        mgr._release_fn = flaky_release
        outcomes = mgr._perform_release_claims([claim])
        self.assertFalse(outcomes.get(p["placement_id"]))
        self.assertFalse(rec["reservation_release_pending"])
        self.assertFalse(rec["reservation_released"])
        self.assertEqual(mgr._pending_release_leases, {})
        self.assertEqual(mgr._pending_release_groups, {})
        self.assertEqual(backend.leases[p["lease_id"]]["state"], "active")
        # 失败后 pending 清理，重试（abort 触发 sweep claim）可成功释放
        r = mgr.abort_placement(p["placement_id"], sent=False)
        self.assertFalse(r["retryable"])
        self.assertTrue(r["released"])
        self.assertEqual(mgr._pending_release_leases, {})
        self.assertEqual(mgr._pending_release_groups, {})
        self.assertEqual(backend.leases[p["lease_id"]]["state"], "released")


    async def test_red3_tx_entry_failure_clears_pending_and_release_error(self):
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        mgr = self._manager(backend)
        p = await mgr.place("IMG", "qwen", "user:a", wait_s=0)
        rec = mgr._placements[p["placement_id"]]
        with mgr._lock:
            rec["state"] = placement_runtime.STATE_CENTER_FINISHED
            rec["failed_reason"] = "finished"
            rec["closed_at"] = time.time()
            rec["sent"] = False
            claim = mgr._claim_release_locked(rec)
        self.assertIsNotNone(claim)
        mgr._lease_tx_fn = lambda fn: (_ for _ in ()).throw(
            RuntimeError("tx entry down"))
        outcomes = mgr._perform_release_claims([claim])
        self.assertFalse(outcomes.get(p["placement_id"]))
        self.assertFalse(rec["reservation_release_pending"])
        self.assertTrue(rec["release_error"])
        self.assertEqual(mgr._pending_release_leases, {})
        self.assertEqual(mgr._pending_release_groups, {})
        self.assertEqual(backend.leases[p["lease_id"]]["state"], "active")

    async def test_red3_missing_or_mismatched_shape_rejected_release_and_commit(self):
        # release: lease shape=None 或缺 shape 必须拒绝并清 pending
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        mgr = self._manager(backend)
        p = await mgr.place("IMG", "qwen", "user:a", wait_s=0)
        rec = mgr._placements[p["placement_id"]]
        with mgr._lock:
            rec["state"] = placement_runtime.STATE_CENTER_FINISHED
            rec["failed_reason"] = "finished"
            rec["closed_at"] = time.time()
            rec["sent"] = False
            claim = mgr._claim_release_locked(rec)
        backend.leases[p["lease_id"]]["shape"] = None
        outcomes = mgr._perform_release_claims([claim])
        self.assertFalse(outcomes.get(p["placement_id"]))
        self.assertFalse(rec["reservation_release_pending"])
        self.assertEqual(backend.leases[p["lease_id"]]["state"], "active")
        # commit: 复用租约 shape=None 必须按 stale 拒绝，不得提交
        backend2 = _FakeLeaseBackend(reuse=True)
        backend2.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                     gpus=(0,), workers=1, cards=1, capacity=1)
        mgr2 = self._manager(backend2)
        p2 = await mgr2.place("IMG", "qwen", "user:a", wait_s=0)
        backend2.leases[p2["lease_id"]]["shape"] = None
        with self.assertRaises(placement_runtime.PlacementTimeout):
            await mgr2.place("IMG", "qwen", "user:b", wait_s=0)
        # orphan: 取消中的 acquire 结果租约 shape 缺失时不得释放
        backend3 = _FakeLeaseBackend(reuse=False)
        backend3.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                     gpus=(0,), workers=1, cards=1, capacity=1)
        started = threading.Event()
        allow = threading.Event()
        orig_acquire = backend3.acquire_fn

        def acquire_bad_shape(cand, ttl):
            if not started.is_set():
                started.set()
                allow.wait(2.0)
            res = orig_acquire(cand, ttl)
            if isinstance(res, dict) and res.get("lease_id"):
                backend3.leases[res["lease_id"]]["shape"] = None
            return res

        backend3.acquire_fn = acquire_bad_shape
        mgr3 = self._manager(backend3)
        task = asyncio.create_task(
            mgr3.place("IMG", "qwen", "user:a", wait_s=5.0))
        await asyncio.sleep(0)
        self.assertTrue(started.wait(2.0))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        allow.set()
        await asyncio.sleep(0.15)
        # 不允许在 shape 缺失时释放租约（lookup/shape fail-closed）
        active = [l for l in backend3.leases.values()
                  if l["state"] == "active"]
        self.assertTrue(active, "shape 缺失时 orphan 不得释放租约")

    async def test_red3_orphan_release_failure_pending_and_retry(self):
        backend = _FakeLeaseBackend(reuse=False)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        started = threading.Event()
        allow = threading.Event()
        orig_acquire = backend.acquire_fn

        def slow_acquire(cand, ttl):
            if not started.is_set():
                started.set()
                allow.wait(2.0)
            return orig_acquire(cand, ttl)

        release_calls = {"n": 0}
        first_failed = threading.Event()
        orig_release = backend.release_fn

        def flaky_release(lid, epoch):
            release_calls["n"] += 1
            if release_calls["n"] == 1:
                first_failed.set()
                raise RuntimeError("release transient")
            return orig_release(lid, epoch)

        backend.acquire_fn = slow_acquire
        backend.release_fn = flaky_release
        mgr = self._manager(backend, orphan_max_attempts=4,
                            orphan_retry_delay_s=0.05)
        task = asyncio.create_task(
            mgr.place("IMG", "qwen", "user:a", wait_s=5.0))
        await asyncio.sleep(0)
        self.assertTrue(started.wait(2.0))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        allow.set()
        self.assertTrue(first_failed.wait(2.0))
        # 首次 orphan 释放失败必须登记 pending，随后有界重试成功释放
        deadline = time.time() + 2.0
        while time.time() < deadline:
            released = [l for l in backend.leases.values()
                        if l["state"] == "released"]
            if released:
                break
            await asyncio.sleep(0.03)
        released = [l for l in backend.leases.values()
                    if l["state"] == "released"]
        self.assertTrue(released, "orphan 释放失败后未重试，租约卡死")
        self.assertEqual(mgr._orphan_releases, {})
        self.assertEqual(release_calls["n"], 2)

    async def test_red3_finish_new_group_immediate_and_missing_flushes(self):
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        mgr = self._manager(backend)
        p = await mgr.place("IMG", "qwen", "user:a", wait_s=0)
        mgr.finish_placement(p["placement_id"])
        self.assertEqual(backend.leases[p["lease_id"]]["state"], "released",
                         "finish 转 FINISHED 后安全新组必须立即 claim/释放")
        # p 不存在时 finish 仍需 finally 处理 sweep claims（回收终态孤儿）
        backend2 = _FakeLeaseBackend(reuse=False)
        backend2.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                     gpus=(0,), workers=1, cards=1, capacity=1)
        mgr2 = self._manager(backend2)
        p2 = await mgr2.place("IMG", "qwen", "user:a", wait_s=0)
        rec2 = mgr2._placements[p2["placement_id"]]
        with mgr2._lock:
            rec2["state"] = placement_runtime.STATE_CENTER_FINISHED
            rec2["failed_reason"] = "finished"
            rec2["closed_at"] = time.time()
            rec2["sent"] = False
        self.assertIsNone(mgr2.finish_placement("plc_missing"))
        await asyncio.sleep(0.05)
        self.assertEqual(backend2.leases[p2["lease_id"]]["state"], "released",
                         "finish(p不存在) 未 finally 调度 sweep claims")
        # p 不存在时 finally 也要 flush pending tombstone
        recs = []
        fail = {"on": True}

        def put_fn(rec):
            if fail["on"]:
                raise RuntimeError("db down")
            recs.append(dict(rec))

        backend3 = _FakeLeaseBackend(reuse=False)
        backend3.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                     gpus=(0,), workers=1, cards=1, capacity=1)
        fail["on"] = False
        mgr3 = self._manager(backend3, attempt_put_fn=put_fn)
        p3 = await mgr3.place("IMG", "qwen", "user:a",
                              request_id="req-f3", attempt_id="att-f3",
                              wait_s=0)
        fail["on"] = True
        mgr3.finish_placement(p3["placement_id"])
        self.assertTrue(mgr3._pending_tombstones)
        fail["on"] = False
        mgr3.finish_placement("plc_missing")
        self.assertEqual(mgr3._pending_tombstones, {})
        self.assertTrue(any(r.get("request_id") == "req-f3" for r in recs))

    async def test_red4_exclude_list_is_server_list_only_tuple_is_pair(self):
        backend = _FakeLeaseBackend(reuse=False)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-b",
                    gpus=(1,), workers=1, cards=1, capacity=1,
                    workers_map={"1": 1})
        backend.add("IMG", "qwen", server_id="srv-b", group_id="grp-c",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        mgr = self._manager(backend)
        # round4 裁定：仅二元 tuple/dict 表示 (server, group) pair；
        # 二元 list[str,str] 仍是服务器列表，不得把两个服务器误当一个 pair。
        self.assertEqual(
            placement_runtime._norm_exclude(["srv-a", "grp-b"]),
            frozenset({("srv-a", None), ("grp-b", None)}))
        self.assertEqual(
            placement_runtime._norm_exclude(("srv-a", "grp-b")),
            frozenset({("srv-a", "grp-b")}))
        self.assertEqual(
            placement_runtime._norm_exclude(
                {"server_id": "srv-a", "group_id": "grp-b"}),
            frozenset({("srv-a", "grp-b")}))
        p = await mgr.place("IMG", "qwen", "user:a", wait_s=0,
                            exclude=["srv-a", "grp-b"])
        self.assertEqual(p["server_id"], "srv-b",
                         "二元 list 应按服务器列表排除 srv-a 全部组")
        self.assertEqual(p["group_id"], "grp-c")
        # tuple pair 仍只排除指定 (server, group)
        p2 = await mgr.place("IMG", "qwen", "user:b", wait_s=0,
                             exclude=("srv-a", "grp-b"))
        self.assertEqual(p2["server_id"], "srv-a")
        self.assertEqual(p2["group_id"], "grp-a")


    async def test_red3_place_sweeps_terminal_claims_and_allows_repeat(self):
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        mgr = self._manager(backend)
        p = await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-c", attempt_id="att-c",
                            wait_s=0)
        rec = mgr._placements[p["placement_id"]]
        with mgr._lock:
            rec["state"] = placement_runtime.STATE_CENTER_FINISHED
            rec["failed_reason"] = "finished"
            rec["closed_at"] = time.time()
            rec["sent"] = False
        # 0.40.13：已终态不阻断同 ID；下一次 place 先执行 sweep 释放未 adopt 新组
        p2 = await mgr.place("IMG", "qwen", "user:a",
                             request_id="req-c", attempt_id="att-c",
                             wait_s=0)
        self.assertEqual(p2["request_id"], "req-c")
        deadline = time.time() + 2.0
        while (time.time() < deadline
               and backend.leases[p["lease_id"]]["state"] == "active"):
            await asyncio.sleep(0.02)
        self.assertEqual(backend.leases[p["lease_id"]]["state"], "released",
                         "place 路径丢失 sweep claims，pending 永久卡")
        self.assertFalse(rec["reservation_release_pending"])
        self.assertEqual(mgr._pending_release_leases, {})

    async def test_red4_waiting_timeout_aborted_same_attempt_reuse_allowed(self):
        backend = _FakeLeaseBackend()
        mgr = self._manager(backend, queue_timeout=0.05)
        with self.assertRaises(placement_runtime.PlacementTimeout):
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-r4-wait",
                            attempt_id="att-r4-wait", wait_s=0)
        # 0.40.13：ABORTED 终态不保留历史防重，允许同 attempt 重试
        with self.assertRaises(placement_runtime.PlacementTimeout):
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-r4-wait",
                            attempt_id="att-r4-wait", wait_s=0)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        again = await mgr.place("IMG", "qwen", "user:a",
                                request_id="req-r4-wait",
                                attempt_id="att-r4-wait", wait_s=0)
        self.assertEqual(again["attempt_id"], "att-r4-wait")
        # 仍在执行中的同 request 新 attempt 拒绝（内存活跃去重）
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-r4-wait",
                            attempt_id="att-r4-wait-2", wait_s=0)
        mgr.finish_placement(again["placement_id"])
        # 终态后同 request 新 attempt 允许
        p2 = await mgr.place("IMG", "qwen", "user:a",
                             request_id="req-r4-wait",
                             attempt_id="att-r4-wait-2", wait_s=0)
        self.assertEqual(p2["attempt_id"], "att-r4-wait-2")

    async def test_red4_async_tombstone_flush_reschedules_new_pending(self):
        backend = _FakeLeaseBackend()
        mgr = self._manager(backend)
        started = threading.Event()
        release = threading.Event()
        recorded = []
        rec_lock = threading.Lock()

        def put_fn(rec):
            with rec_lock:
                recorded.append(
                    (rec.get("request_id"), rec.get("attempt_id")))
                first = len(recorded) == 1
            if first:
                started.set()
                release.wait(2.0)

        mgr._attempt_put_fn = put_fn
        p1 = {"placement_id": "plc_r4_f1", "owner": "user:a",
              "request_id": "req-r4-f1", "attempt_id": "att-r4-f1",
              "state": placement_runtime.STATE_CENTER_FINISHED}
        p2 = {"placement_id": "plc_r4_f2", "owner": "user:a",
              "request_id": "req-r4-f2", "attempt_id": "att-r4-f2",
              "state": placement_runtime.STATE_CENTER_FINISHED}
        with mgr._lock:
            mgr._queue_tombstone_locked(p1)
        mgr._flush_tombstones(sync=False)
        self.assertTrue(started.wait(2.0), "异步 tombstone flush 未启动")
        # 快照后新增记录：任务 finally 必须再调度，不能被吞一次
        with mgr._lock:
            mgr._queue_tombstone_locked(p2)
        release.set()
        deadline = time.time() + 2.0
        while time.time() < deadline:
            with rec_lock:
                keys = set(recorded)
            with mgr._lock:
                pending = dict(mgr._pending_tombstones)
            if keys >= {("req-r4-f1", "att-r4-f1"),
                        ("req-r4-f2", "att-r4-f2")} and not pending:
                break
            await asyncio.sleep(0.01)
        with rec_lock:
            keys = set(recorded)
        self.assertIn(("req-r4-f1", "att-r4-f1"), keys)
        self.assertIn(("req-r4-f2", "att-r4-f2"), keys,
                      "异步 flush 快照后新增 tombstone 被吞")
        with mgr._lock:
            self.assertEqual(mgr._pending_tombstones, {})

    async def test_red4_place_db_conflict_sweeps_and_schedules_claims(self):
        backend = _FakeLeaseBackend(reuse=False)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        conflict = {"on": False}

        def check_fn(owner, request_id, attempt_id, now):
            if conflict["on"]:
                return placement_runtime.STATE_CENTER_FINISHED
            return None

        mgr = self._manager(backend, attempt_check_fn=check_fn,
                            attempt_put_fn=lambda rec: None)
        p = await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-r4-db0",
                            attempt_id="att-r4-db0", wait_s=0)
        rec = mgr._placements[p["placement_id"]]
        with mgr._lock:
            rec["state"] = placement_runtime.STATE_CENTER_FINISHED
            rec["failed_reason"] = "finished"
            rec["closed_at"] = time.time()
            rec["sent"] = False
        conflict["on"] = True
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-r4-db1",
                            attempt_id="att-r4-db1", wait_s=0)
        deadline = time.time() + 2.0
        while (time.time() < deadline
               and backend.leases[p["lease_id"]]["state"] == "active"):
            await asyncio.sleep(0.02)
        self.assertEqual(backend.leases[p["lease_id"]]["state"], "released",
                         "DB 冲突路径未 sweep/调度既有 claims")
        self.assertFalse(rec["reservation_release_pending"])
        self.assertEqual(mgr._pending_release_leases, {})

    async def test_red4_waiting_finish_reject_cancel_deliver_no_pump_commit(self):
        backend = _FakeLeaseBackend(reuse=False)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        backend.hold("IMG", "qwen")
        mgr = self._manager(backend)
        # finish on WAITING: 取消并投递 waiter，后续 pump 不得再提交
        task = asyncio.create_task(
            mgr.place("IMG", "qwen", "user:a", wait_s=5.0))
        await asyncio.sleep(0.05)
        self.assertEqual(mgr.waiting_count(), 1)
        pid = next(iter(mgr._waiters))
        res = mgr.finish_placement(pid)
        self.assertEqual(res["state"],
                         placement_runtime.STATE_CENTER_FINISHED)
        with self.assertRaises(placement_runtime.PlacementGone):
            await asyncio.wait_for(task, timeout=1.0)
        self.assertEqual(mgr.waiting_count(), 0)
        backend.free("IMG", "qwen")
        mgr.notify()
        await asyncio.sleep(0.05)
        self.assertEqual(backend.leases, {})
        self.assertEqual(mgr._placements[pid]["state"],
                         placement_runtime.STATE_CENTER_FINISHED)
        # reject（完整 not_admitted）on WAITING: 取消并投递 waiter，不提交
        backend.hold("IMG", "qwen")
        task2 = asyncio.create_task(
            mgr.place("IMG", "qwen", "user:b", wait_s=5.0))
        await asyncio.sleep(0.05)
        pid2 = next(iter(mgr._waiters))
        r = mgr.reject_placement(pid2, 429, {
            "error": "not_admitted", "executed": False,
            "placement_id": pid2})
        self.assertTrue(r["accepted"])
        self.assertTrue(r["retryable"])
        self.assertFalse(r["released"])
        with self.assertRaises(placement_runtime.PlacementGone):
            await asyncio.wait_for(task2, timeout=1.0)
        self.assertEqual(mgr._placements[pid2]["state"],
                         placement_runtime.STATE_CENTER_ABORTED)
        self.assertEqual(mgr.waiting_count(), 0)
        backend.free("IMG", "qwen")
        mgr.notify()
        await asyncio.sleep(0.05)
        self.assertEqual(backend.leases, {})
        # 无效失败信号 on WAITING 同样取消并投递 waiter，终态不被 pump 覆盖
        backend.hold("IMG", "qwen")
        task3 = asyncio.create_task(
            mgr.place("IMG", "qwen", "user:c", wait_s=5.0))
        await asyncio.sleep(0.05)
        pid3 = next(iter(mgr._waiters))
        r3 = mgr.reject_placement(pid3, 500, {
            "error": "not_admitted", "executed": False,
            "placement_id": pid3})
        self.assertFalse(r3["accepted"])
        self.assertFalse(r3["retryable"])
        with self.assertRaises(placement_runtime.PlacementGone):
            await asyncio.wait_for(task3, timeout=1.0)
        self.assertEqual(mgr._placements[pid3]["state"],
                         placement_runtime.STATE_CENTER_FAILED)
        self.assertEqual(mgr.waiting_count(), 0)
        backend.free("IMG", "qwen")
        mgr.notify()
        await asyncio.sleep(0.05)
        self.assertEqual(backend.leases, {})
        self.assertEqual(mgr._placements[pid3]["state"],
                         placement_runtime.STATE_CENTER_FAILED)

    async def test_red4_orphan_expected_none_or_exception_logs_warning(self):
        for mode in ("none", "raise"):
            backend = _FakeLeaseBackend(reuse=False)
            backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                        gpus=(0,), workers=1, cards=1, capacity=1)
            started = threading.Event()
            allow = threading.Event()
            orig_acquire = backend.acquire_fn

            def slow_acquire(cand, ttl, _started=started, _allow=allow,
                             _orig=orig_acquire):
                if not _started.is_set():
                    _started.set()
                    _allow.wait(2.0)
                return _orig(cand, ttl)

            backend.acquire_fn = slow_acquire
            mgr = self._manager(backend)
            if mode == "none":
                mgr._orphan_expected = lambda *a, **k: None
            else:
                def boom(*a, **k):
                    raise RuntimeError("expected metadata boom")

                mgr._orphan_expected = boom
            task = asyncio.create_task(
                mgr.place("IMG", "qwen", "user:a", wait_s=5.0))
            await asyncio.sleep(0)
            self.assertTrue(started.wait(2.0))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            with self.assertLogs("placement_runtime",
                                 level="WARNING") as cm:
                allow.set()
                await asyncio.sleep(0.2)
            self.assertTrue(
                any(("orphan" in line.lower()
                     or "lease" in line.lower()) for line in cm.output),
                f"{mode} orphan 元数据缺失/异常未记录告警: {cm.output}")

    async def test_red4_orphan_retry_beyond_five_active_release(self):
        backend = _FakeLeaseBackend(reuse=False)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        started = threading.Event()
        allow = threading.Event()
        orig_acquire = backend.acquire_fn

        def slow_acquire(cand, ttl):
            if not started.is_set():
                started.set()
                allow.wait(2.0)
            return orig_acquire(cand, ttl)

        release_calls = {"n": 0}
        orig_release = backend.release_fn

        def flaky_active_release(lid, epoch):
            release_calls["n"] += 1
            if release_calls["n"] <= 6:
                raise RuntimeError("release transient")
            return orig_release(lid, epoch)

        backend.acquire_fn = slow_acquire
        backend.release_fn = flaky_active_release
        mgr = self._manager(backend, orphan_retry_delay_s=0.005)
        task = asyncio.create_task(
            mgr.place("IMG", "qwen", "user:a", wait_s=5.0))
        await asyncio.sleep(0)
        self.assertTrue(started.wait(2.0))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        allow.set()
        deadline = time.time() + 4.0
        while time.time() < deadline:
            if any(l["state"] == "released"
                   for l in backend.leases.values()):
                break
            await asyncio.sleep(0.02)
        released = [l for l in backend.leases.values()
                    if l["state"] == "released"]
        self.assertTrue(
            released, "active 孤儿重试仍受旧 5 次上限截断，未回收")
        self.assertGreater(
            release_calls["n"], 5,
            "active 孤儿重试次数仍被过短的 5 次上限截断")
        self.assertEqual(mgr._orphan_releases, {})

    async def test_red4_orphan_unknown_not_auto_released(self):
        backend = _FakeLeaseBackend(reuse=False)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        started = threading.Event()
        allow = threading.Event()
        orig_acquire = backend.acquire_fn

        def slow_acquire(cand, ttl):
            if not started.is_set():
                started.set()
                allow.wait(2.0)
            return orig_acquire(cand, ttl)

        release_calls = {"n": 0}
        orig_release = backend.release_fn

        def flaky_to_unknown(lid, epoch):
            release_calls["n"] += 1
            with backend.lock:
                backend.leases[lid]["state"] = "unknown"
            raise RuntimeError("release connection lost")

        backend.acquire_fn = slow_acquire
        backend.release_fn = flaky_to_unknown
        mgr = self._manager(backend, orphan_retry_delay_s=0.005)
        task = asyncio.create_task(
            mgr.place("IMG", "qwen", "user:a", wait_s=5.0))
        await asyncio.sleep(0)
        self.assertTrue(started.wait(2.0))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        allow.set()
        deadline = time.time() + 2.0
        while time.time() < deadline:
            with mgr._lock:
                if not mgr._orphan_releases and release_calls["n"]:
                    break
            await asyncio.sleep(0.02)
        lease = next(iter(backend.leases.values()))
        self.assertEqual(
            lease["state"], "unknown",
            "placement 自动回收不得仅凭内存 sent/adopted 释放 unknown")
        self.assertEqual(release_calls["n"], 1,
                         "unknown 租约不应被自动重试释放")
        # 既有显式释放路径仍可确认 unknown 整组释放
        self.assertTrue(backend.release_fn is flaky_to_unknown)
        with backend.lock:
            lease["state"] = "unknown"
        self.assertTrue(orig_release(lease["lease_id"], lease["epoch"]))
        self.assertEqual(lease["state"], "released")

    async def test_red5_timeout_async_tombstone_flush_keeps_loop_ticking(self):
        backend = _FakeLeaseBackend()
        mgr = self._manager(backend)
        recorded = []
        started = threading.Event()

        def slow_put(rec):
            recorded.append((rec.get("request_id"), rec.get("attempt_id")))
            started.set()
            time.sleep(0.25)

        mgr._attempt_put_fn = slow_put
        ticks = []

        async def ticker():
            while True:
                ticks.append(time.monotonic())
                await asyncio.sleep(0.01)

        tick_task = asyncio.create_task(ticker())
        try:
            await asyncio.sleep(0.03)
            t0 = time.monotonic()
            with self.assertRaises(placement_runtime.PlacementTimeout):
                await mgr.place("IMG", "qwen", "user:a",
                                request_id="req-r5-to",
                                attempt_id="att-r5-to", wait_s=0)
            elapsed = time.monotonic() - t0
        finally:
            tick_task.cancel()
            try:
                await tick_task
            except asyncio.CancelledError:
                pass
        # 超时 tombstone 必须在返回 504 前已持久化（异步等待专用执行器）
        self.assertTrue(started.is_set())
        self.assertIn(("req-r5-to", "att-r5-to"), recorded)
        self.assertGreaterEqual(elapsed, 0.2)
        ticks.append(time.monotonic())
        gaps = [b - a for a, b in zip(ticks, ticks[1:])]
        self.assertGreaterEqual(len(ticks), 10,
                                "超时路径阻塞事件循环导致 ticker 停滞")
        self.assertLess(max(gaps), 0.08,
                        f"超时 tombstone flush 阻塞事件循环: {max(gaps):.3f}s")

    async def test_no_per_owner_attempt_quota_over_1024_attempts(self):
        # 0.40.13：移除持久化 per-owner 配额；同一 owner 超过 1024 个不同
        # request/attempt 仍全部正常放置（2000 章批量场景不再 429）。
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("IMG", "qwen", group_id="grp-a")
        mgr = self._manager(backend, queue_limit=50)
        for i in range(1100):
            p = await mgr.place(
                "IMG", "qwen", "key:voicehub",
                request_id=f"req-many-{i}", attempt_id=f"att-many-{i}",
                wait_s=0)
            self.assertEqual(p["request_id"], f"req-many-{i}")
        self.assertEqual(mgr.waiting_count(), 0)

    async def test_red5_cancel_schedules_flush_without_blocking_loop(self):
        backend = _FakeLeaseBackend()
        backend.add("IMG", "qwen", group_id="grp-a")
        backend.hold("IMG", "qwen")
        mgr = self._manager(backend, queue_timeout=5.0)
        recorded = []
        put_started = threading.Event()
        rec_lock = threading.Lock()

        def slow_put(rec):
            with rec_lock:
                recorded.append(
                    (rec.get("request_id"), rec.get("attempt_id")))
            put_started.set()
            time.sleep(0.25)

        mgr._attempt_put_fn = slow_put
        task = asyncio.create_task(
            mgr.place("IMG", "qwen", "user:a",
                      request_id="req-r5-cancel",
                      attempt_id="att-r5-cancel", wait_s=5.0))
        await asyncio.sleep(0.05)
        self.assertEqual(mgr.waiting_count(), 1)
        ticks = []

        async def ticker():
            while True:
                ticks.append(time.monotonic())
                await asyncio.sleep(0.01)

        tick_task = asyncio.create_task(ticker())
        try:
            await asyncio.sleep(0.03)
            t0 = time.monotonic()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            cancel_elapsed = time.monotonic() - t0
            await asyncio.sleep(0.06)
        finally:
            tick_task.cancel()
            try:
                await tick_task
            except asyncio.CancelledError:
                pass
        self.assertLess(cancel_elapsed, 0.1,
                        "取消路径在事件循环内同步 flush 阻塞了取消返回")
        self.assertGreaterEqual(len(ticks), 5)
        self.assertLess(max(b - a for a, b in zip(ticks, ticks[1:])), 0.08,
                        "取消路径 tombstone flush 阻塞事件循环")
        # 专用执行器在后台完成持久化，取消后的 ABORTED 不可复用
        self.assertTrue(put_started.wait(2.0),
                        "取消后未在专用线程执行 tombstone flush")
        deadline = time.time() + 2.0
        while time.time() < deadline:
            with mgr._lock:
                pending_empty = not mgr._pending_tombstones
            if pending_empty:
                break
            await asyncio.sleep(0.01)
        self.assertTrue(pending_empty, "取消后台 tombstone flush 未完成")
        with rec_lock:
            self.assertIn(("req-r5-cancel", "att-r5-cancel"), recorded)
        # 0.40.13：已 ABORTED 不持久化阻断；再次放置进入等待后超时
        with self.assertRaises(placement_runtime.PlacementTimeout):
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-r5-cancel",
                            attempt_id="att-r5-cancel", wait_s=0)

    async def test_sec1_commit_tombstone_quota_429_releases_new_lease(self):
        backend = _FakeLeaseBackend(reuse=False)
        backend.add("IMG", "qwen", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)

        def quota_put(rec):
            raise placement_runtime.PlacementQuotaExceeded(
                "placement 防重放记录配额已满")

        mgr = self._manager(backend, attempt_check_fn=lambda *a: None,
                            attempt_put_fn=quota_put)
        with self.assertRaises(
                placement_runtime.PlacementQuotaExceeded) as ctx:
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-q-commit",
                            attempt_id="att-q-commit", wait_s=0)
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(
            [l for l in backend.leases.values() if l["state"] == "active"],
            [], "配额写失败不得残留新租约")
        self.assertTrue(backend.releases, "配额 429 必须回收已授予的新组")
        self.assertEqual(mgr.waiting_count(), 0)

    async def test_sec2_timeout_flush_failure_maps_503_pending_rejects_key(self):
        backend = _FakeLeaseBackend()
        recorded = []
        fail = {"on": True}

        def flaky_put(rec):
            if fail["on"]:
                raise RuntimeError("attempt db down")
            recorded.append((rec.get("request_id"), rec.get("attempt_id")))

        mgr = self._manager(backend, attempt_put_fn=flaky_put)
        with self.assertRaises(
                placement_runtime.PlacementStorageError) as ctx:
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-to-fail",
                            attempt_id="att-to-fail", wait_s=0)
        self.assertEqual(ctx.exception.status_code, 503)
        key = ("user:a", "req-to-fail", "att-to-fail")
        with mgr._lock:
            self.assertIn(key, mgr._pending_tombstones)
        # pending 期间同 key 明确拒绝复用
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-to-fail",
                            attempt_id="att-to-fail", wait_s=0)
        # 显式检查 _flush_tombstones_async 返回失败 key，不把失败当成功
        failed = await mgr._flush_tombstones_async()
        self.assertIn(key, failed)
        with mgr._lock:
            self.assertIn(key, mgr._pending_tombstones)
        # 存储恢复后 pending 重试成功
        fail["on"] = False
        self.assertEqual(await mgr._flush_tombstones_async(), set())
        with mgr._lock:
            self.assertNotIn(key, mgr._pending_tombstones)
        self.assertIn(("req-to-fail", "att-to-fail"), recorded)

    async def test_sec2_timeout_slow_storage_bounded_503_pending_retry(self):
        backend = _FakeLeaseBackend()
        release = threading.Event()
        started = threading.Event()
        recorded = []

        def slow_put(rec):
            started.set()
            release.wait(2.0)
            recorded.append((rec.get("request_id"), rec.get("attempt_id")))

        mgr = self._manager(backend, attempt_put_fn=slow_put,
                            tombstone_flush_timeout_s=0.15)
        t0 = time.monotonic()
        with self.assertRaises(
                placement_runtime.PlacementStorageError) as ctx:
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-to-slow",
                            attempt_id="att-to-slow", wait_s=0)
        elapsed = time.monotonic() - t0
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertLess(elapsed, 1.0, "慢存储超时等待必须有界")
        self.assertTrue(started.is_set())
        key = ("user:a", "req-to-slow", "att-to-slow")
        with mgr._lock:
            self.assertIn(key, mgr._pending_tombstones)
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-to-slow",
                            attempt_id="att-to-slow", wait_s=0)
        release.set()
        deadline = time.time() + 2.0
        while time.time() < deadline:
            with mgr._lock:
                if key not in mgr._pending_tombstones:
                    break
            await asyncio.sleep(0.01)
        with mgr._lock:
            self.assertNotIn(key, mgr._pending_tombstones)
        self.assertIn(("req-to-slow", "att-to-slow"), recorded)

    async def test_sec2_stream_store_executor_closed_explicit_failure(self):
        backend = _FakeLeaseBackend()
        mgr = self._manager(backend, attempt_put_fn=lambda rec: None)
        mgr._store_executor.shutdown(wait=False)
        with self.assertRaises(placement_runtime.PlacementStorageError):
            await mgr._flush_tombstones_async()
        with self.assertRaises(
                placement_runtime.PlacementStorageError) as ctx:
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-closed",
                            attempt_id="att-closed", wait_s=0)
        self.assertEqual(ctx.exception.status_code, 503)
        key = ("user:a", "req-closed", "att-closed")
        with mgr._lock:
            self.assertIn(key, mgr._pending_tombstones)
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-closed",
                            attempt_id="att-closed", wait_s=0)

    async def test_sec2_cancel_slow_pending_rejects_key_without_blocking_loop(self):
        backend = _FakeLeaseBackend()
        release = threading.Event()
        started = threading.Event()
        recorded = []

        def slow_put(rec):
            started.set()
            release.wait(2.0)
            recorded.append((rec.get("request_id"), rec.get("attempt_id")))

        mgr = self._manager(backend, attempt_put_fn=slow_put,
                            tombstone_flush_timeout_s=2.0)
        task = asyncio.create_task(
            mgr.place("IMG", "qwen", "user:a",
                      request_id="req-cancel-slow",
                      attempt_id="att-cancel-slow", wait_s=5.0))
        await asyncio.sleep(0.03)
        self.assertEqual(mgr.waiting_count(), 1)
        t0 = time.monotonic()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        cancel_elapsed = time.monotonic() - t0
        self.assertLess(cancel_elapsed, 0.2,
                        "取消路径不得同步等待慢存储")
        self.assertTrue(started.wait(2.0))
        key = ("user:a", "req-cancel-slow", "att-cancel-slow")
        with mgr._lock:
            self.assertIn(key, mgr._pending_tombstones)
        # 后台写未完成期间，同 key 明确 409 拒绝（不留下静默重放窗口）
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-cancel-slow",
                            attempt_id="att-cancel-slow", wait_s=0)
        release.set()
        deadline = time.time() + 2.0
        while time.time() < deadline:
            with mgr._lock:
                if key not in mgr._pending_tombstones:
                    break
            await asyncio.sleep(0.01)
        with mgr._lock:
            self.assertNotIn(key, mgr._pending_tombstones)
        self.assertIn(("req-cancel-slow", "att-cancel-slow"), recorded)

    async def test_sec2_bounded_tombstone_queue_concurrent_timeouts(self):
        backend = _FakeLeaseBackend()
        release = threading.Event()
        started = threading.Event()
        recorded = []
        rec_lock = threading.Lock()

        def slow_put(rec):
            started.set()
            release.wait(2.0)
            with rec_lock:
                recorded.append(
                    (rec.get("request_id"), rec.get("attempt_id")))

        mgr = self._manager(
            backend, attempt_put_fn=slow_put, tombstone_queue_limit=1,
            tombstone_flush_timeout_s=0.15)
        t0 = time.monotonic()
        first = asyncio.create_task(
            mgr.place("IMG", "qwen", "user:a",
                      request_id="req-q1", attempt_id="att-q1", wait_s=0))
        self.assertTrue(await asyncio.to_thread(started.wait, 2.0))
        second = asyncio.create_task(
            mgr.place("IMG", "qwen", "user:b",
                      request_id="req-q2", attempt_id="att-q2", wait_s=0))
        for t in (first, second):
            with self.assertRaises(
                    placement_runtime.PlacementStorageError) as ctx:
                await t
            self.assertEqual(ctx.exception.status_code, 503)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 1.5,
                        "有界队列满/慢存储时超时等待不得无界")
        keys = {("user:a", "req-q1", "att-q1"),
                ("user:b", "req-q2", "att-q2")}
        with mgr._lock:
            self.assertTrue(keys.issubset(set(mgr._pending_tombstones)))
        release.set()
        deadline = time.time() + 3.0
        while time.time() < deadline:
            with mgr._lock:
                if not mgr._pending_tombstones:
                    break
            await asyncio.sleep(0.02)
        with mgr._lock:
            self.assertFalse(mgr._pending_tombstones)
        with rec_lock:
            self.assertEqual(
                {rid for rid, _aid in recorded},
                {"req-q1", "req-q2"})


class _RuntimeAppTestCase(unittest.TestCase):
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
        self._old_shapes = copy.deepcopy(imagehub._cluster_lease_shapes)
        self._old_settings = copy.deepcopy(imagehub._settings)
        self._old_admin_token = os.environ.get("IMAGEHUB_ADMIN_TOKEN")
        with imagehub._agent_status_lock:
            self._old_agent_status = copy.deepcopy(imagehub._agent_status)
        self._old_pg_env = {k: os.environ.get(k) for k in self.PG_ENV}
        for key in self.PG_ENV:
            os.environ.pop(key, None)

        self._tmpdir = tempfile.TemporaryDirectory(
            prefix="imagehub-placement-runtime-case-",
            ignore_cleanup_errors=True)
        imagehub.DB_PATH = os.path.join(self._tmpdir.name, "imagehub.db")
        imagehub._schema_ready = False
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_status.clear()
        imagehub._cluster_lease_shapes.clear()
        imagehub._cluster_ready = False
        imagehub._cluster_sweeper = None
        imagehub._cluster_placement_reset_state()
        with imagehub._agent_status_lock:
            imagehub._agent_status.clear()
        imagehub._settings.clear()
        imagehub._settings.update({
            "servers": [
                _server_cfg("srv-a", TOK_A),
                _server_cfg("srv-b", TOK_B),
            ],
            "reserved_gpus": [],
            "local_domains": {},
            "img_models": {},
            "tts_models": {},
            "asr_models": {},
            "queue_limit": 50,
            "queue_timeout": 600,
            "local_agent_token_hash": "",
        })
        os.environ["IMAGEHUB_ADMIN_TOKEN"] = ADMIN_TOKEN
        self.assertFalse(imagehub._pg_enabled())
        self._p_sweep = mock.patch.object(
            imagehub, "_cluster_sweep_loop", return_value=None)
        self._p_sweep.start()
        imagehub._cluster_ensure()
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_status.clear()
        imagehub._cluster_lease_shapes.clear()
        self._publish_agent("srv-a", gpus=(0,))
        self._publish_agent("srv-b", gpus=(0,))
        self.client = TestClient(imagehub.app)
        self.admin_headers = {"X-Admin-Token": ADMIN_TOKEN}

    def tearDown(self):
        self._p_sweep.stop()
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

    def _set_server(self, sid, token, **kw):
        s = _server_cfg(sid, token, **kw)
        lst = [x for x in imagehub._settings["servers"]
               if x.get("id") != sid]
        lst.append(s)
        imagehub._settings["servers"] = lst
        self._publish_agent(sid, gpus=tuple(kw.get("gpus", (0,))))

    def _heartbeat(self, sid, domain, model, gpus=(0,), hb_workers=None,
                   **overrides):
        gid = placement.make_group_id(domain, list(gpus))
        hb = {
            "model": model, "group_id": gid,
            "active": 0, "queue": 0, "oldest_wait_s": 0.0,
            "workers": int(hb_workers if hb_workers is not None else 1),
            "available": True, "loaded": False,
            "actual_gpus": sorted(int(g) for g in gpus),
            "placement_adopt": 1, "center_placement": 1,
        }
        hb.update(overrides)
        imagehub._cluster_heartbeat_put(
            sid, {"domain": domain, "models": [hb]})

    def _place(self, domain, model, owner="user:alice", **kw):
        return asyncio.run(imagehub._cluster_place(
            domain, model, owner, **kw))

    def _adopt_payload(self, p, **overrides):
        body = {
            "placement_id": p["placement_id"],
            "request_id": p["request_id"],
            "attempt_id": p["attempt_id"],
            "domain": p["domain"], "model": p["model"],
            "group_id": p["group_id"], "gpus": list(p["gpus"]),
            "workers": int(p["workers"]),
            "mem_budget_mb": int(p["mem_budget_mb"]),
        }
        body.update(overrides)
        return body

    def _adopt(self, token=TOK_A, **body):
        return self.client.post(
            "/api/cluster/lease/adopt", json=body,
            headers={"X-Agent-Token": token})


class _RuntimeAppHttpTests(_RuntimeAppTestCase):
    def _setup_model(self, domain="IMG", model="qwen", gpus=(0,),
                     workers=1, cards=1, workers_map=None, concurrency=None,
                     **server_kw):
        if workers_map is None:
            workers_map = {str(g): workers for g in gpus}
        if concurrency is None:
            concurrency = max(1, workers)
        self._set_server(
            "srv-a", TOK_A, domain=domain, model=model, gpus=gpus,
            workers=workers, cards=cards, workers_map=workers_map,
            concurrency=concurrency, **server_kw)
        # srv-b 保留有效节点令牌但不配置模型/心跳 -> 证书可鉴权但不成为候选
        self._set_server("srv-b", TOK_B, domains={})
        self._heartbeat("srv-a", domain, model, gpus=gpus,
                        hb_workers=workers)

    def test_create_reuse_immutable_group_and_shape_mismatch_not_reused(self):
        self._setup_model("IMG", "qwen", gpus=(0, 1), workers=2, cards=2,
                          workers_map={"0": 1, "1": 1}, concurrency=2)
        p1 = self._place("IMG", "qwen", owner="user:alice", wait_s=0)
        self.assertEqual(p1["server_id"], "srv-a")
        self.assertEqual(p1["state"],
                         placement_runtime.STATE_CENTER_DISPATCHING)
        self.assertTrue(p1["created_new_group"])
        self.assertEqual(p1["gpus"], [0, 1])
        self.assertEqual(p1["workers"], 2)
        self.assertEqual(p1["cards"], 2)
        self.assertEqual(p1["capacity"], 2)
        self.assertEqual(p1["workers_map"], {"0": 1, "1": 1})
        lease_ids = [lid for lid, l in imagehub._cluster_leases.items()
                     if l["state"] == "active"]
        self.assertEqual(len(lease_ids), 1)
        lease = imagehub._cluster_leases[lease_ids[0]]
        self.assertEqual(lease["group_id"], p1["group_id"])
        self.assertEqual(p1["lease_id"], lease_ids[0])
        # 复用同组同形状：同 lease_id/epoch，不新建组
        p2 = self._place("IMG", "qwen", owner="user:bob", wait_s=0)
        self.assertFalse(p2["created_new_group"])
        self.assertEqual(p2["lease_id"], p1["lease_id"])
        self.assertEqual(p2["epoch"], p1["epoch"])
        self.assertEqual(len(imagehub._cluster_leases), 1)
        # 模型 profile capacity 变化：域级租约仍复用，placement 记录新 profile
        self._set_server(
            "srv-a", TOK_A, domain="IMG", model="qwen", gpus=(0, 1),
            workers=2, cards=2, workers_map={"0": 1, "1": 1},
            concurrency=1)
        self._heartbeat("srv-a", "IMG", "qwen", gpus=(0, 1), hb_workers=2)
        p3 = self._place("IMG", "qwen", owner="user:c", wait_s=0)
        self.assertFalse(p3["created_new_group"])
        self.assertEqual(p3["lease_id"], p1["lease_id"])
        self.assertEqual(p3["capacity"], 1)
        self.assertEqual(p3["workers"], 2)
        # 租约 canonical shape 与模型 profile 分离（模型 workers=2/cards=2）
        self.assertEqual(p3["shape"], placement.lease_shape_for_gpus([0, 1]))
        self.assertEqual(len(imagehub._cluster_leases), 1)
        self.assertEqual(imagehub._cluster_leases[p1["lease_id"]]["state"],
                         "active")
        # workers_map/workers 分布变化但同卡集：仍复用同一域级租约
        self._set_server(
            "srv-a", TOK_A, domain="IMG", model="qwen", gpus=(0, 1),
            workers=3, cards=2, workers_map={"0": 1, "1": 2},
            concurrency=2)
        self._heartbeat("srv-a", "IMG", "qwen", gpus=(0, 1), hb_workers=3)
        p4 = self._place("IMG", "qwen", owner="user:d", wait_s=0)
        self.assertFalse(p4["created_new_group"])
        self.assertEqual(p4["lease_id"], p1["lease_id"])
        self.assertEqual(p4["workers"], 3)
        self.assertEqual(p4["workers_map"], {"0": 1, "1": 2})
        # 卡集变化（新域级 gid）：旧租约仍占卡，新候选 fail-closed 等待
        self._set_server(
            "srv-a", TOK_A, domain="IMG", model="qwen", gpus=(0,),
            workers=1, cards=1, workers_map={"0": 1}, concurrency=1)
        self._heartbeat("srv-a", "IMG", "qwen", gpus=(0,), hb_workers=1)
        with self.assertRaises(placement_runtime.PlacementTimeout):
            self._place("IMG", "qwen", owner="user:e", wait_s=0)
        self.assertEqual(imagehub._cluster_leases[p1["lease_id"]]["state"],
                         "active")

    def test_capacity_one_second_placement_shares_group_without_center_wait(self):
        # 0.40.12：容量 1 的组不再让中心排队；第二个请求立即复用同组租约下发，
        # 由节点自身队列执行。
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p1 = self._place("OCR", "mineru", owner="user:alice", wait_s=0)
        self.assertEqual(p1["gpus"], [0])
        p2 = self._place("OCR", "mineru", owner="user:bob", wait_s=0)
        self.assertEqual(p2["group_id"], p1["group_id"])
        self.assertEqual(p2["lease_id"], p1["lease_id"])
        self.assertEqual(p2["epoch"], p1["epoch"])
        self.assertFalse(p2["created_new_group"])
        self.assertEqual(len([l for l in imagehub._cluster_leases.values()
                              if l["state"] == "active"]), 1)

    def test_adopt_http_contract_validation_idempotent_and_epoch_409(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p = self._place("OCR", "mineru", owner="user:alice", wait_s=0)
        payload = self._adopt_payload(p)
        # 鉴权先于请求体：坏/缺失 token 401
        for headers in ({}, {"X-Agent-Token": "bad"}):
            r = self.client.post("/api/cluster/lease/adopt", json=payload,
                                 headers=headers)
            self.assertEqual(r.status_code, 401, r.text)
        # 非法 JSON/字段
        r = self.client.post(
            "/api/cluster/lease/adopt", content=b"{bad",
            headers={"X-Agent-Token": TOK_A})
        self.assertEqual(r.status_code, 400, r.text)
        r = self._adopt(TOK_A, **dict(payload, extra=1))
        self.assertEqual(r.status_code, 400, r.text)
        for key in ("placement_id", "request_id", "attempt_id", "domain",
                    "model", "group_id", "gpus", "workers",
                    "mem_budget_mb"):
            with self.subTest(missing=key):
                body = dict(payload)
                body.pop(key)
                r = self._adopt(TOK_A, **body)
                self.assertEqual(r.status_code, 400, r.text)
        # 错误节点 404
        r = self._adopt(TOK_B, **payload)
        self.assertEqual(r.status_code, 404, r.text)
        # 形状/域/模型/组不符 400 且 placement 仍可正常 adopt
        for bad in ({"gpus": [0, 1]}, {"workers": 2},
                    {"mem_budget_mb": 8}, {"domain": "IMG"},
                    {"model": "vl"}, {"group_id": "grp-other"}):
            with self.subTest(bad=bad):
                r = self._adopt(TOK_A, **dict(payload, **bad))
                self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(imagehub._cluster_leases[p["lease_id"]]["state"],
                         "active")
        # 成功 adopt（body server_id 只忽略，以 token 映射为准）
        r = self._adopt(TOK_A, **dict(payload, server_id="srv-b"))
        self.assertEqual(r.status_code, 200, r.text)
        ok = r.json()
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["lease_id"], p["lease_id"])
        self.assertEqual(ok["epoch"], p["epoch"])
        self.assertEqual(ok["server_id"], "srv-a")
        self.assertEqual(ok["domain"], "OCR")
        self.assertEqual(ok["model"], "mineru")
        self.assertEqual(ok["group_id"], p["group_id"])
        self.assertEqual(ok["gpus"], [0])
        self.assertEqual(ok["workers"], 1)
        self.assertEqual(ok["mem_budget_mb"], 0)
        self.assertIn("expires_at", ok)
        # 幂等重试
        r2 = self._adopt(TOK_A, **payload)
        self.assertEqual(r2.status_code, 200, r2.text)
        self.assertEqual(r2.json(), ok)
        self.assertEqual(
            imagehub._get_placement_manager().get_placement(
                p["placement_id"])["state"],
            placement_runtime.STATE_DOMAIN_OWNED)
        # renew/release 错误 epoch 409；正确 epoch 正常
        hdr = {"X-Agent-Token": TOK_A}
        odd = dict(payload, lease_id=ok["lease_id"], epoch=ok["epoch"] - 1)
        bad_renew = dict(domain="OCR", lease_id=ok["lease_id"],
                         epoch=ok["epoch"] - 1, ttl_s=300)
        r = self.client.post("/api/cluster/lease/renew", json=bad_renew,
                             headers=hdr)
        self.assertEqual(r.status_code, 409, r.text)
        good_renew = dict(bad_renew, epoch=ok["epoch"])
        r = self.client.post("/api/cluster/lease/renew", json=good_renew,
                             headers=hdr)
        self.assertEqual(r.status_code, 200, r.text)
        bad_rel = dict(domain="OCR", lease_id=ok["lease_id"],
                       epoch=ok["epoch"] - 1)
        r = self.client.post("/api/cluster/lease/release", json=bad_rel,
                             headers=hdr)
        self.assertEqual(r.status_code, 409, r.text)
        self.assertEqual(imagehub._cluster_leases[p["lease_id"]]["state"],
                         "active")
        r = self.client.post(
            "/api/cluster/lease/release",
            json=dict(domain="OCR", lease_id=ok["lease_id"],
                      epoch=ok["epoch"]),
            headers=hdr)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(imagehub._cluster_leases[p["lease_id"]]["state"],
                         "released")

    def test_adopt_expired_lease_410_without_revival_and_revoked_410(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p = self._place("OCR", "mineru", owner="user:alice", wait_s=0)
        # 租约 TTL 过期 -> unknown 占卡，adopt 410，不复活为 active
        imagehub._cluster_leases[p["lease_id"]]["expires_at"] = (
            time.time() - 5)
        r = self._adopt(TOK_A, **self._adopt_payload(p))
        self.assertEqual(r.status_code, 410, r.text)
        self.assertEqual(imagehub._cluster_leases[p["lease_id"]]["state"],
                         "unknown")
        # 同域存在 unknown 时新放置 fail-closed
        with self.assertRaises(placement_runtime.PlacementTimeout):
            self._place("OCR", "mineru", owner="user:bob", wait_s=0)
        # 显式释放 unknown（整组、正确 epoch）后继续
        r = self.client.post(
            "/api/cluster/lease/release",
            json={"lease_id": p["lease_id"], "domain": "OCR",
                  "epoch": p["epoch"]},
            headers={"X-Agent-Token": TOK_A})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(imagehub._cluster_leases[p["lease_id"]]["state"],
                         "released")
        # 未 adopt 的新组在未发送时可撤销，撤销后 410
        p2 = self._place("OCR", "mineru", owner="user:bob", wait_s=0)
        self.assertTrue(p2["created_new_group"])
        res = imagehub._get_placement_manager().abort_placement(
            p2["placement_id"], sent=False)
        self.assertTrue(res["released"])
        self.assertEqual(imagehub._cluster_leases[p2["lease_id"]]["state"],
                         "released")
        r = self._adopt(TOK_A, **self._adopt_payload(p2))
        self.assertEqual(r.status_code, 410, r.text)

    def test_placement_expiry_object_register_and_resolver_not_mocked(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p = self._place("OCR", "mineru", owner="user:alice", wait_s=0,
                        placement_ttl_s=0.05)
        payload = self._adopt_payload(p)
        r = self._adopt(TOK_A, **payload)
        self.assertEqual(r.status_code, 200, r.text)
        # 真实 resolver：不使用 mock，placement -> owner/server/domain
        obj = {"kind": "task", "local_id": "task-1",
               "local_path": "/api/task/task-1", "status": "queued"}
        r = self.client.post(
            "/api/cluster/objects/register",
            json={"placement_id": p["placement_id"], "objects": [obj]},
            headers={"X-Agent-Token": TOK_A})
        self.assertEqual(r.status_code, 200, r.text)
        conn = imagehub.db()
        try:
            row = conn.execute(
                "SELECT owner,server_id,domain FROM cluster_objects "
                "WHERE object_id=?",
                (r.json()["objects"][0]["object_id"],)).fetchone()
        finally:
            conn.close()
        self.assertEqual(tuple(row), ("user:alice", "srv-a", "OCR"))
        # 错节点令牌：resolver 返回 placement 的 server 与 token 不符 -> 404
        r = self.client.post(
            "/api/cluster/objects/register",
            json={"placement_id": p["placement_id"], "objects": [
                dict(obj, local_id="task-2")]},
            headers={"X-Agent-Token": TOK_B})
        self.assertEqual(r.status_code, 404, r.text)
        # FI2：已 adopt 的长同步请求不再被 600s/短 placement TTL 提前强杀
        time.sleep(0.08)
        r = self.client.post(
            "/api/cluster/objects/register",
            json={"placement_id": p["placement_id"], "objects": [
                dict(obj, local_id="task-3")]},
            headers={"X-Agent-Token": TOK_A})
        self.assertEqual(r.status_code, 200, r.text)
        # 即使 placement 记录过期（adopted + active lease + 有界 grant 有效），
        # 非 TTS 也可经 grant 回落注册
        mgr = imagehub._get_placement_manager()
        with mgr._lock:
            mgr._placements[p["placement_id"]]["expires_at"] = time.time() - 1
        r = self.client.post(
            "/api/cluster/objects/register",
            json={"placement_id": p["placement_id"], "objects": [
                dict(obj, local_id="task-4")]},
            headers={"X-Agent-Token": TOK_A})
        self.assertEqual(r.status_code, 200, r.text)
        # 响应结束关闭 placement 后也 410，但租约不按请求释放
        p2 = self._place("OCR", "mineru", owner="user:alice", wait_s=0)
        mgr.finish_placement(p2["placement_id"])
        r = self._adopt(TOK_A, **self._adopt_payload(p2))
        self.assertEqual(r.status_code, 410, r.text)
        self.assertEqual(imagehub._cluster_leases[p2["lease_id"]]["state"],
                         "active")
        # 租约失效/过期后即使 adopted + grant 也拒绝注册（410）
        imagehub._cluster_leases[p["lease_id"]]["expires_at"] = (
            time.time() - 5)
        r = self.client.post(
            "/api/cluster/objects/register",
            json={"placement_id": p["placement_id"], "objects": [
                dict(obj, local_id="task-5")]},
            headers={"X-Agent-Token": TOK_A})
        self.assertEqual(r.status_code, 410, r.text)

    def test_unknown_drain_reserved_and_no_lease_waiter_reuse(self):
        self._setup_model("IMG", "qwen", gpus=(0,), workers=1, cards=1)
        # unknown 同域租约阻断新放置
        imagehub._cluster_leases["lease-unknown"] = {
            "lease_id": "lease-unknown", "server_id": "srv-a",
            "domain": "IMG", "group_id": "grp-old", "gpus": {0},
            "workers": 1, "mem_budget_mb": 0, "epoch": 9,
            "state": "unknown", "expires_at": 0.0, "created": time.time(),
        }
        with self.assertRaises(placement_runtime.PlacementTimeout):
            self._place("IMG", "qwen", wait_s=0)
        self.assertEqual(imagehub._cluster_waiters, [])
        imagehub._cluster_leases.pop("lease-unknown")
        # drain 不授予新组
        self._set_server("srv-a", TOK_A, domain="IMG", model="qwen",
                         gpus=(0,), workers=1, cards=1,
                         workers_map={"0": 1}, concurrency=1, drain=True)
        self._heartbeat("srv-a", "IMG", "qwen", gpus=(0,), hb_workers=1)
        with self.assertRaises(placement_runtime.PlacementTimeout):
            self._place("IMG", "qwen", wait_s=0)
        # reserved 卡不可候选/不可授予
        self._set_server("srv-a", TOK_A, domain="IMG", model="qwen",
                         gpus=(0,), workers=1, cards=1,
                         workers_map={"0": 1}, concurrency=1,
                         reserved=[0])
        self._heartbeat("srv-a", "IMG", "qwen", gpus=(0,), hb_workers=1)
        with self.assertRaises(placement_runtime.PlacementTimeout):
            self._place("IMG", "qwen", wait_s=0)
        self.assertEqual(
            [l for l in imagehub._cluster_leases.values()
             if l["state"] == "active"], [])

    def test_app_storage_failure_503_and_release_wakes_waiting_placement(self):
        self._setup_model("IMG", "qwen", gpus=(0,), workers=1, cards=1)
        # 存储故障：租约写入失败 -> 503，无新租约
        with mock.patch.object(
                imagehub, "_cluster_write_lease",
                side_effect=RuntimeError("db down")):
            with self.assertRaises(placement_runtime.PlacementStorageError) as c:
                self._place("IMG", "qwen", wait_s=0)
            self.assertEqual(c.exception.status_code, 503)
        self.assertEqual(imagehub._cluster_leases, {})
        # 占用 srv-a GPU0 的旧组 -> 新放置只能中心等待；释放后唤醒
        old = self._acquire_admin({
            "server_id": "srv-a", "domain": "IMG", "gpus": [0],
            "workers": 1, "mem_budget_mb": 0, "ttl_s": 300,
            "wait_s": 0, "group_id": "legacy-group"})
        self.assertTrue(old["ok"])
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever, daemon=True)
        thread.start()
        try:
            fut = asyncio.run_coroutine_threadsafe(
                imagehub._cluster_place("IMG", "qwen", "user:alice",
                                        wait_s=5.0), loop)
            deadline = time.time() + 2.0
            while (imagehub._get_placement_manager().waiting_count() == 0
                   and time.time() < deadline):
                time.sleep(0.01)
            self.assertEqual(
                imagehub._get_placement_manager().waiting_count(), 1)
            # 放置 waiter 与 _cluster_waiters 分离
            self.assertEqual(imagehub._cluster_waiters, [])
            self.assertFalse(fut.done())
            r = self.client.post("/api/cluster/release", json={
                "lease_id": old["lease_id"], "domain": "IMG",
                "epoch": old["epoch"]}, headers=self.admin_headers)
            self.assertEqual(r.status_code, 200, r.text)
            p = fut.result(timeout=2.0)
            self.assertEqual(p["state"],
                             placement_runtime.STATE_CENTER_DISPATCHING)
            self.assertEqual(imagehub._cluster_waiters, [])
            self.assertEqual(
                imagehub._cluster_leases[old["lease_id"]]["state"],
                "released")
            self.assertEqual(
                imagehub._cluster_leases[p["lease_id"]]["state"], "active")
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2.0)
            loop.close()

    def test_group_shape_persisted_and_reused_after_cluster_restart(self):
        self._setup_model("IMG", "qwen", gpus=(0,), workers=2, cards=1,
                          workers_map={"0": 2}, concurrency=2)
        p1 = self._place("IMG", "qwen", owner="user:alice", wait_s=0)
        self.assertTrue(p1["created_new_group"])
        self.assertEqual(p1["lease_id"],
                         imagehub._cluster_leases[p1["lease_id"]]["lease_id"])
        self.assertEqual(imagehub._cluster_lease_shapes[p1["lease_id"]],
                         p1["shape"])
        # 模拟中心重启：清空内存租约/放置/形状后从临时 DB 恢复
        imagehub._cluster_placement_reset_state()
        imagehub._cluster_leases.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_ready = False
        imagehub._cluster_sweeper = None
        imagehub._cluster_ensure()
        self.assertIn(p1["lease_id"], imagehub._cluster_leases)
        self.assertEqual(imagehub._cluster_lease_shapes[p1["lease_id"]],
                         p1["shape"])
        p2 = self._place("IMG", "qwen", owner="user:bob", wait_s=0)
        self.assertFalse(p2["created_new_group"])
        self.assertEqual(p2["lease_id"], p1["lease_id"])
        self.assertEqual(p2["epoch"], p1["epoch"])
        self.assertEqual(len(imagehub._cluster_leases), 1)

    def test_shape_store_failure_rolls_back_new_lease_503(self):
        self._setup_model("IMG", "qwen", gpus=(0,), workers=1, cards=1)
        with mock.patch.object(
                imagehub, "_cluster_lease_shape_put",
                side_effect=RuntimeError("shape db down")):
            with self.assertRaises(
                    placement_runtime.PlacementStorageError) as ctx:
                self._place("IMG", "qwen", wait_s=0)
            self.assertEqual(ctx.exception.status_code, 503)
        self.assertEqual(
            [l for l in imagehub._cluster_leases.values()
             if l["state"] == "active"], [])
        self.assertEqual(
            imagehub._get_placement_manager().waiting_count(), 0)
        self.assertEqual(imagehub._cluster_waiters, [])

    def test_two_placements_same_group_adopt_shared_lease_and_owner(self):
        # 组容量=2：两个并发 placement 可共享同一热租约组（Task10 容量语义）
        self._setup_model("OCR", "mineru", gpus=(0,), workers=2, cards=1,
                          workers_map={"0": 2}, concurrency=2)
        p1 = self._place("OCR", "mineru", owner="user:alice", wait_s=0)
        p2 = self._place("OCR", "mineru", owner="user:bob", wait_s=0)
        self.assertTrue(p1["created_new_group"])
        self.assertFalse(p2["created_new_group"])
        self.assertEqual(p1["lease_id"], p2["lease_id"])
        r1 = self._adopt(TOK_A, **self._adopt_payload(p1))
        r2 = self._adopt(TOK_A, **self._adopt_payload(p2))
        self.assertEqual(r1.status_code, 200, r1.text)
        self.assertEqual(r2.status_code, 200, r2.text)
        self.assertEqual(r1.json()["lease_id"], r2.json()["lease_id"])
        self.assertEqual(r1.json()["epoch"], r2.json()["epoch"])
        self.assertEqual(
            len([l for l in imagehub._cluster_leases.values()
                 if l["state"] == "active"]), 1)
        # 两个 placement 推导的 owner 各自独立
        for p, owner in ((p1, "user:alice"), (p2, "user:bob")):
            r = self.client.post(
                "/api/cluster/objects/register",
                json={"placement_id": p["placement_id"], "objects": [{
                    "kind": "task", "local_id": "t-" + owner,
                    "local_path": "/api/task/t-" + owner}]},
                headers={"X-Agent-Token": TOK_A})
            self.assertEqual(r.status_code, 200, r.text)
            conn = imagehub.db()
            try:
                row = conn.execute(
                    "SELECT owner FROM cluster_objects WHERE object_id=?",
                    (r.json()["objects"][0]["object_id"],)).fetchone()
            finally:
                conn.close()
            self.assertEqual(row[0], owner)

    def test_cross_model_domain_lease_reuse_adopt_and_candidates(self):
        models = {
            "qwen": {"enabled": True, "gpus": [0], "workers": 2,
                     "cards": 1, "concurrency": 2,
                     "workers_map": {"0": 2}},
            "zimage": {"enabled": True, "gpus": [0], "workers": 3,
                       "cards": 1, "concurrency": 3,
                       "workers_map": {"0": 3}, "mem": 500},
        }
        self._set_server(
            "srv-a", TOK_A,
            domains={"IMG": {"enabled": True, "managed": True,
                             "models": models}})
        self._publish_agent("srv-a", gpus=(0,))
        self._set_server("srv-b", TOK_B, domains={})
        gid = placement.make_group_id("IMG", [0])
        canonical = placement.lease_shape_for_gpus([0])
        hb_models = []
        for m, w in (("qwen", 2), ("zimage", 3)):
            hb_models.append({
                "model": m, "group_id": gid, "active": 0, "queue": 0,
                "oldest_wait_s": 0.0, "workers": w, "available": True,
                "loaded": False, "actual_gpus": [0],
                "placement_adopt": 1, "center_placement": 1,
            })
        imagehub._cluster_heartbeat_put(
            "srv-a", {"domain": "IMG", "models": hb_models})
        # 两个模型候选都命中同一域级 gid/租约形状，模型 profile 独立
        cq = imagehub._cluster_placement_candidates("IMG", "qwen")
        cz = imagehub._cluster_placement_candidates("IMG", "zimage")
        self.assertEqual([c["group_id"] for c in cq], [gid])
        self.assertEqual([c["group_id"] for c in cz], [gid])
        self.assertEqual(cq[0]["lease_shape"], canonical)
        self.assertEqual(cz[0]["lease_shape"], canonical)
        self.assertEqual((cq[0]["workers"], cq[0]["capacity"]), (2, 2))
        self.assertEqual((cz[0]["workers"], cz[0]["capacity"]), (3, 3))
        self.assertEqual((cz[0]["mem"], cz[0]["workers_map"]),
                         (500, {"0": 3}))
        pa = self._place("IMG", "qwen", owner="user:a", wait_s=0)
        self.assertTrue(pa["created_new_group"])
        self.assertEqual((pa["model"], pa["workers"],
                          pa["mem_budget_mb"], pa["capacity"]),
                         ("qwen", 2, 0, 2))
        self.assertEqual((pa["cards"], pa["workers_map"]),
                         (1, {"0": 2}))
        self.assertEqual(pa["shape"], canonical)
        self.assertEqual(pa["lease_shape"], canonical)
        pb = self._place("IMG", "zimage", owner="user:b", wait_s=0)
        self.assertFalse(pb["created_new_group"])
        self.assertEqual(pb["lease_id"], pa["lease_id"])
        self.assertEqual(pb["epoch"], pa["epoch"])
        self.assertEqual(pb["group_id"], gid)
        self.assertEqual((pb["model"], pb["workers"],
                          pb["mem_budget_mb"], pb["capacity"]),
                         ("zimage", 3, 500, 3))
        self.assertEqual((pb["cards"], pb["workers_map"]),
                         (1, {"0": 3}))
        self.assertEqual(pb["shape"], canonical)
        raw_lease = imagehub._cluster_leases[pa["lease_id"]]
        self.assertEqual((raw_lease["workers"],
                          raw_lease["mem_budget_mb"]), (1, 0))
        self.assertEqual(imagehub._cluster_lease_shapes[pa["lease_id"]],
                         canonical)
        # 跨模型 active 租约：两模型候选均为 hot 可复用，不误判无候选
        cq2 = imagehub._cluster_placement_candidates("IMG", "qwen")
        cz2 = imagehub._cluster_placement_candidates("IMG", "zimage")
        self.assertTrue(cq2 and cq2[0]["hot"])
        self.assertTrue(cz2 and cz2[0]["hot"])
        self.assertEqual(cq2[0]["group_id"], gid)
        self.assertEqual(cz2[0]["group_id"], gid)
        self.assertIn(("srv-a", gid),
                      imagehub._forward_capable_groups("IMG", "zimage"))
        capable_models = imagehub._forward_capable_models("IMG")
        self.assertIn("qwen", capable_models)
        self.assertIn("zimage", capable_models)
        # 两模型分别 adopt 同一 lease_id/epoch，返回各自 placement profile
        ra = self._adopt(TOK_A, **self._adopt_payload(pa))
        rb = self._adopt(TOK_A, **self._adopt_payload(pb))
        self.assertEqual(ra.status_code, 200, ra.text)
        self.assertEqual(rb.status_code, 200, rb.text)
        ja, jb = ra.json(), rb.json()
        self.assertEqual(ja["lease_id"], jb["lease_id"])
        self.assertEqual(ja["epoch"], jb["epoch"])
        self.assertEqual((ja["model"], ja["workers"],
                          ja["mem_budget_mb"], ja["cards"],
                          ja["capacity"], ja["workers_map"]),
                         ("qwen", 2, 0, 1, 2, {"0": 2}))
        self.assertEqual((jb["model"], jb["workers"],
                          jb["mem_budget_mb"], jb["cards"],
                          jb["capacity"], jb["workers_map"]),
                         ("zimage", 3, 500, 1, 3, {"0": 3}))
        self.assertEqual(ja["lease_shape"], canonical)
        self.assertEqual(jb["lease_shape"], canonical)
        mgr = imagehub._get_placement_manager()
        self.assertEqual(
            mgr._lease_placements[pa["lease_id"]],
            {pa["placement_id"], pb["placement_id"]})
        # 两模型 profile 不同、lease canonical shape 相同：对象授权/注册
        # 均可通过（grant_get 不再要求 lease.workers/mem 等于模型 profile）
        for p, model in ((pa, "qwen"), (pb, "zimage")):
            self.assertTrue(
                imagehub._cluster_object_grant_get(
                    p["placement_id"], "srv-a"))
            r = self.client.post(
                "/api/cluster/objects/register",
                json={"placement_id": p["placement_id"], "objects": [{
                    "kind": "task", "local_id": "t-" + model,
                    "local_path": "/api/task/t-" + model,
                    "status": "done"}]},
                headers={"X-Agent-Token": TOK_A})
            self.assertEqual(r.status_code, 200, r.text)
            conn = imagehub.db()
            try:
                row = conn.execute(
                    "SELECT owner FROM cluster_objects WHERE local_id=?",
                    ("t-" + model,)).fetchone()
            finally:
                conn.close()
            self.assertEqual(
                row[0], "user:a" if model == "qwen" else "user:b")

    def test_object_grant_legacy_fallback_only_for_model_gid_without_shape(self):
        self._setup_model("IMG", "qwen", gpus=(0,), workers=1, cards=1,
                          workers_map={"0": 1}, concurrency=1)
        now = time.time()
        old_gid = "grp-" + __import__("hashlib").sha256(
            json.dumps(["IMG", "qwen", [0]],
                       ensure_ascii=False,
                       separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:40]
        domain_gid = placement.make_group_id("IMG", [0])
        self.assertNotEqual(old_gid, domain_gid)

        def setup(gid):
            with imagehub._cluster_cv:
                imagehub._cluster_leases["lease-grant"] = {
                    "lease_id": "lease-grant", "server_id": "srv-a",
                    "domain": "IMG", "group_id": gid, "gpus": {0},
                    "workers": 1, "mem_budget_mb": 0, "epoch": 1,
                    "state": "active", "expires_at": now + 600,
                    "created": now,
                }
                imagehub._cluster_lease_shapes.pop("lease-grant", None)
            imagehub._cluster_object_grant_put("plc_g", {
                "placement_id": "plc_g", "server_id": "srv-a",
                "domain": "IMG", "owner": "user:alice",
                "lease_id": "lease-grant", "epoch": 1,
                "group_id": gid, "gpus": [0], "workers": 1,
                "mem_budget_mb": 0})

        # 旧模型级 gid + 无 shape 记录：保留旧 workers/mem 精确校验兼容
        setup(old_gid)
        grant = imagehub._cluster_object_grant_get("plc_g", "srv-a")
        self.assertIsInstance(grant, dict)
        self.assertEqual(grant["placement_id"], "plc_g")
        # 域级 gid 但无 canonical shape 记录：必须 fail-closed
        setup(domain_gid)
        self.assertIsNone(
            imagehub._cluster_object_grant_get("plc_g", "srv-a"))
        # 域级 gid 且有 canonical shape 记录：正常授权
        with imagehub._cluster_cv:
            imagehub._cluster_lease_shapes["lease-grant"] = (
                placement.lease_shape_for_gpus([0]))
        grant2 = imagehub._cluster_object_grant_get("plc_g", "srv-a")
        self.assertIsInstance(grant2, dict)
        self.assertEqual(grant2["lease_id"], "lease-grant")

    def test_legacy_model_gid_and_shape_lease_not_reused_occupies_gpu(self):
        self._setup_model("IMG", "qwen", gpus=(0,), workers=2, cards=1,
                          workers_map={"0": 2}, concurrency=2)
        gid = placement.make_group_id("IMG", [0])
        old_gid = "grp-" + __import__("hashlib").sha256(
            json.dumps(["IMG", "qwen", [0]],
                       ensure_ascii=False,
                       separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:40]
        self.assertNotEqual(old_gid, gid)
        old_shape = {"gpus": [0], "workers": 2, "mem_budget_mb": 0,
                     "cards": 1, "capacity": 2, "workers_map": {"0": 2}}
        now = time.time()
        # 旧 model-hash gid + 旧模型级 shape 的 active 租约
        with imagehub._cluster_cv:
            imagehub._cluster_leases["lease-old"] = {
                "lease_id": "lease-old", "server_id": "srv-a",
                "domain": "IMG", "group_id": old_gid, "gpus": {0},
                "workers": 2, "mem_budget_mb": 0, "epoch": 1,
                "state": "active", "expires_at": now + 600,
                "created": now,
            }
            imagehub._cluster_lease_shapes["lease-old"] = dict(old_shape)
        self.assertEqual(
            imagehub._cluster_placement_candidates("IMG", "qwen"), [])
        self.assertEqual(imagehub._cluster_free_gpus("srv-a"), [])
        with self.assertRaises(placement_runtime.PlacementTimeout):
            self._place("IMG", "qwen", owner="user:a", wait_s=0)
        self.assertEqual(
            imagehub._cluster_leases["lease-old"]["state"], "active")
        # 旧租约仍可 release；释放后新候选恢复并可创建 canonical 域级租约
        r = self.client.post(
            "/api/cluster/release",
            json={"lease_id": "lease-old", "domain": "IMG", "epoch": 1},
            headers=self.admin_headers)
        self.assertEqual(r.status_code, 200, r.text)
        pa = self._place("IMG", "qwen", owner="user:a", wait_s=0)
        self.assertEqual(pa["group_id"], gid)
        self.assertEqual(pa["shape"], placement.lease_shape_for_gpus([0]))
        mgr = imagehub._get_placement_manager()
        mgr.finish_placement(pa["placement_id"])
        # 新域级 gid 但旧模型级 shape 的租约同样 fail-closed 不复用
        with imagehub._cluster_cv:
            imagehub._cluster_leases["lease-oldshape"] = {
                "lease_id": "lease-oldshape", "server_id": "srv-a",
                "domain": "IMG", "group_id": gid, "gpus": {0},
                "workers": 2, "mem_budget_mb": 0, "epoch": 2,
                "state": "active", "expires_at": now + 600,
                "created": now,
            }
            imagehub._cluster_lease_shapes["lease-oldshape"] = dict(old_shape)
        self.assertEqual(
            imagehub._cluster_placement_candidates("IMG", "qwen"), [])
        with self.assertRaises(placement_runtime.PlacementTimeout):
            self._place("IMG", "qwen", owner="user:b", wait_s=0)
        self.assertEqual(
            imagehub._cluster_leases["lease-oldshape"]["state"], "active")
        r = self.client.post(
            "/api/cluster/release",
            json={"lease_id": "lease-oldshape", "domain": "IMG",
                  "epoch": 2},
            headers=self.admin_headers)
        self.assertEqual(r.status_code, 200, r.text)

    def test_cluster_ensure_reads_legacy_model_lease_shape_and_blocks(self):
        self._setup_model("IMG", "qwen", gpus=(0,), workers=2, cards=1,
                          workers_map={"0": 2}, concurrency=2)
        now = time.time()
        old_gid = "grp-" + __import__("hashlib").sha256(
            json.dumps(["IMG", "qwen", [0]],
                       ensure_ascii=False,
                       separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:40]
        old_shape = {"gpus": [0], "workers": 2, "mem_budget_mb": 0,
                     "cards": 1, "capacity": 2, "workers_map": {"0": 2}}
        conn = imagehub.db()
        try:
            conn.execute(
                "INSERT INTO cluster_leases(lease_id,server_id,domain,gpus,"
                "workers,mem_budget_mb,group_id,epoch,state,expires_at,"
                "created,updated) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                ("lease-legacy-db", "srv-a", "IMG", "[0]", 2, 0, old_gid,
                 7, "active", now + 600, now, now))
            conn.execute(
                "INSERT INTO cluster_lease_shapes(lease_id,server_id,"
                "domain,group_id,shape,updated) VALUES(?,?,?,?,?,?)",
                ("lease-legacy-db", "srv-a", "IMG", old_gid,
                 json.dumps(old_shape, sort_keys=True), now))
            conn.commit()
        finally:
            conn.close()
        # 模拟重启恢复旧行：不报错，旧 gid/shape 保留但新候选 fail-closed
        imagehub._cluster_placement_reset_state()
        imagehub._cluster_leases.clear()
        imagehub._cluster_leases.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_lease_shapes.clear()
        imagehub._cluster_ready = False
        imagehub._cluster_sweeper = None
        imagehub._cluster_ensure()
        self.assertIn("lease-legacy-db", imagehub._cluster_leases)
        self.assertEqual(
            imagehub._cluster_leases["lease-legacy-db"]["group_id"], old_gid)
        self.assertEqual(imagehub._cluster_lease_shapes["lease-legacy-db"],
                         old_shape)
        self.assertEqual(
            imagehub._cluster_placement_candidates("IMG", "qwen"), [])
        with self.assertRaises(placement_runtime.PlacementTimeout):
            self._place("IMG", "qwen", owner="user:a", wait_s=0)
        self.assertEqual(
            imagehub._cluster_leases["lease-legacy-db"]["state"], "active")

    def test_adopt_invalid_owner_404_and_other_failures_no_state_change(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p = self._place("OCR", "mineru", owner="user:alice", wait_s=0)
        mgr = imagehub._get_placement_manager()
        payload = self._adopt_payload(p)
        orig = mgr._placements[p["placement_id"]]["owner"]
        try:
            mgr._placements[p["placement_id"]]["owner"] = "anonymous"
            r = self._adopt(TOK_A, **payload)
            self.assertEqual(r.status_code, 404, r.text)
            # 错误 owner 的 placement 也不能被对象注册 resolver 接受
            r = self.client.post(
                "/api/cluster/objects/register",
                json={"placement_id": p["placement_id"], "objects": [{
                    "kind": "task", "local_id": "bad-owner",
                    "local_path": "/api/task/bad-owner"}]},
                headers={"X-Agent-Token": TOK_A})
            self.assertEqual(r.status_code, 410, r.text)
        finally:
            mgr._placements[p["placement_id"]]["owner"] = orig
        # 恢复后仍可正常 adopt
        r = self._adopt(TOK_A, **payload)
        self.assertEqual(r.status_code, 200, r.text)

    def test_red_object_register_requires_domain_owned_and_registration_lock(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p = self._place("OCR", "mineru", owner="user:alice", wait_s=0)
        obj = {"kind": "task", "local_id": "pre-adopt",
               "local_path": "/api/task/pre-adopt"}
        # 未 adopt 前对象注册必须 410
        r = self.client.post(
            "/api/cluster/objects/register",
            json={"placement_id": p["placement_id"], "objects": [obj]},
            headers={"X-Agent-Token": TOK_A})
        self.assertEqual(r.status_code, 410, r.text)
        r = self._adopt(TOK_A, **self._adopt_payload(p))
        self.assertEqual(r.status_code, 200, r.text)
        # 注册路径解析 placement 时必须同时持有 manager._lock 与 _cluster_cv
        observed = {}
        mgr = imagehub._get_placement_manager()
        orig_resolve = mgr.resolve_placement

        def spy_resolve(pid, server_id=None, **kwargs):
            observed["cluster_owned"] = imagehub._cluster_cv._is_owned()
            observed["manager_owned"] = mgr._lock._is_owned()
            return orig_resolve(pid, server_id, **kwargs)

        with mock.patch.object(mgr, "resolve_placement",
                               side_effect=spy_resolve):
            r = self.client.post(
                "/api/cluster/objects/register",
                json={"placement_id": p["placement_id"], "objects": [
                    dict(obj, local_id="post-adopt")]},
                headers={"X-Agent-Token": TOK_A})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(observed.get("cluster_owned"))
        self.assertTrue(observed.get("manager_owned"))

    def test_red_lease_lookup_storage_failure_503_not_410(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p = self._place("OCR", "mineru", owner="user:alice", wait_s=0)
        imagehub._cluster_leases[p["lease_id"]]["expires_at"] = (
            time.time() - 5)
        with mock.patch.object(
                imagehub, "_cluster_write_lease",
                side_effect=RuntimeError("db down")):
            r = self._adopt(TOK_A, **self._adopt_payload(p))
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(imagehub._cluster_leases[p["lease_id"]]["state"],
                         "active")
        self.assertEqual(
            imagehub._get_placement_manager().get_placement(
                p["placement_id"])["state"],
            placement_runtime.STATE_CENTER_DISPATCHING)

    def test_red_lease_release_cleans_manager_refs_and_shape_cache(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p = self._place("OCR", "mineru", owner="user:alice", wait_s=0)
        mgr = imagehub._get_placement_manager()
        self.assertIn(p["lease_id"], mgr._lease_placements)
        self.assertIn(p["lease_id"], imagehub._cluster_lease_shapes)
        r = self._adopt(TOK_A, **self._adopt_payload(p))
        self.assertEqual(r.status_code, 200, r.text)
        ok = r.json()
        r = self.client.post(
            "/api/cluster/lease/release",
            json={"lease_id": ok["lease_id"], "domain": "OCR",
                  "epoch": ok["epoch"]},
            headers={"X-Agent-Token": TOK_A})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertNotIn(p["lease_id"], mgr._lease_placements)
        self.assertNotIn(p["lease_id"], mgr._lease_adoptions)
        self.assertNotIn(p["lease_id"], imagehub._cluster_lease_shapes)
        conn = imagehub.db()
        try:
            row = conn.execute(
                "SELECT lease_id FROM cluster_lease_shapes WHERE lease_id=?",
                (p["lease_id"],)).fetchone()
        finally:
            conn.close()
        self.assertIsNone(row)
        # 未 adopt 新组显式拒绝释放后同样清理引用/形状缓存/DB 形状
        p2 = self._place("OCR", "mineru", owner="user:bob", wait_s=0)
        r = mgr.reject_placement(p2["placement_id"], 429, {
            "error": "not_admitted", "executed": False,
            "placement_id": p2["placement_id"]})
        self.assertTrue(r["released"])
        self.assertNotIn(p2["lease_id"], mgr._lease_placements)
        self.assertNotIn(p2["lease_id"], imagehub._cluster_lease_shapes)
        conn = imagehub.db()
        try:
            row = conn.execute(
                "SELECT lease_id FROM cluster_lease_shapes WHERE lease_id=?",
                (p2["lease_id"],)).fetchone()
        finally:
            conn.close()
        self.assertIsNone(row)

    def test_red_history_cleanup_removes_orphan_shape_rows_keeps_live(self):
        now = time.time()
        ttl = imagehub._CLUSTER_HISTORY_TTL_S
        conn = imagehub.db()
        try:
            conn.execute(
                "INSERT INTO cluster_leases(lease_id,server_id,domain,gpus,"
                "workers,mem_budget_mb,group_id,epoch,state,expires_at,"
                "created,updated) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                ("lease-old-rel", "srv-a", "IMG", "[0]", 1, 0, "old", 1,
                 "released", 0.0, now - ttl - 100, now - ttl - 100))
            conn.execute(
                "INSERT INTO cluster_leases(lease_id,server_id,domain,gpus,"
                "workers,mem_budget_mb,group_id,epoch,state,expires_at,"
                "created,updated) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                ("lease-active", "srv-a", "IMG", "[1]", 1, 0, "act", 2,
                 "active", now + 600, now, now))
            conn.execute(
                "INSERT INTO cluster_leases(lease_id,server_id,domain,gpus,"
                "workers,mem_budget_mb,group_id,epoch,state,expires_at,"
                "created,updated) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                ("lease-unknown", "srv-a", "IMG", "[2]", 1, 0, "unk", 2,
                 "unknown", now - 10, now, now))
            for lid in ("lease-old-rel", "lease-active", "lease-unknown",
                        "lease-orphan"):
                conn.execute(
                    "INSERT INTO cluster_lease_shapes(lease_id,server_id,"
                    "domain,group_id,shape,updated) VALUES(?,?,?,?,?,?)",
                    (lid, "srv-a", "IMG", "g", "{}", now))
            conn.commit()
        finally:
            conn.close()
        deleted = imagehub._cluster_lease_history_cleanup_once(now)
        self.assertGreaterEqual(deleted, 1)
        conn = imagehub.db()
        try:
            shapes = {r[0] for r in conn.execute(
                "SELECT lease_id FROM cluster_lease_shapes").fetchall()}
        finally:
            conn.close()
        self.assertNotIn("lease-old-rel", shapes)
        self.assertNotIn("lease-orphan", shapes)
        self.assertIn("lease-active", shapes)
        self.assertIn("lease-unknown", shapes)

    def test_red_reset_state_holds_cluster_lock(self):
        self._setup_model("IMG", "qwen", gpus=(0,), workers=1, cards=1)
        self._place("IMG", "qwen", owner="user:alice", wait_s=0)
        done = threading.Event()

        def do_reset():
            imagehub._cluster_placement_reset_state()
            done.set()

        with imagehub._cluster_cv:
            th = threading.Thread(target=do_reset, daemon=True)
            th.start()
            time.sleep(0.05)
            blocked = not done.is_set()
        th.join(timeout=2.0)
        self.assertTrue(blocked,
                        "_cluster_placement_reset_state 未持 _cluster_cv")
        self.assertTrue(done.is_set())

    def test_red2_no_persistent_attempt_history_after_terminal_and_restart(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p1 = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-tomb", attempt_id="att-1",
                         wait_s=0)
        mgr = imagehub._get_placement_manager()
        mgr.finish_placement(p1["placement_id"])
        # 0.40.13：终态历史不再阻断同 ID；重复请求允许再次放置
        p2 = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-tomb", attempt_id="att-1",
                         wait_s=0)
        self.assertNotEqual(p2["placement_id"], p1["placement_id"])
        mgr.finish_placement(p2["placement_id"])
        # 模拟中心重启：不依赖 DB 历史，同 ID 仍允许
        imagehub._cluster_placement_reset_state()
        p3 = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-tomb", attempt_id="att-1",
                         wait_s=0)
        self.assertEqual(p3["request_id"], "req-tomb")
        imagehub._get_placement_manager().finish_placement(
            p3["placement_id"])
        # 正常 ABORTED 后同 attempt / 新 attempt 均允许（无持久化阻断）
        p4 = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-retry", attempt_id="att-r1",
                         wait_s=0)
        mgr2 = imagehub._get_placement_manager()
        r = mgr2.reject_placement(p4["placement_id"], 429, {
            "error": "not_admitted", "executed": False,
            "placement_id": p4["placement_id"]})
        self.assertTrue(r["retryable"])
        self.assertTrue(r["released"])
        p5 = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-retry", attempt_id="att-r1",
                         wait_s=0)
        self.assertEqual(p5["attempt_id"], "att-r1")
        # 未创建/写入任何 cluster_placement_attempts 表（不再持久化防重）
        conn = imagehub.db()
        try:
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name='cluster_placement_attempts'").fetchone()
        finally:
            conn.close()
        self.assertIsNone(row)

    def test_legacy_attempt_table_rows_do_not_block_or_grow(self):
        # 模拟旧版本遗留表且 VoiceHub Key 已有 1024 条满额历史记录：
        # 新版本不再读取/写入该表，不得再 429，也不追加新行。
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        now = time.time()
        conn = imagehub.db()
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS cluster_placement_attempts("
                "owner TEXT NOT NULL, request_id TEXT NOT NULL, "
                "attempt_id TEXT NOT NULL, state TEXT NOT NULL, "
                "placement_id TEXT, updated DOUBLE PRECISION, "
                "expires_at DOUBLE PRECISION, "
                "PRIMARY KEY(owner, request_id, attempt_id))")
            rows = [("key:legacy-full", f"old-{i}", f"att-{i}",
                     "CENTER_PLACEMENT_FINISHED", f"plc_{i}",
                     now, now + 7 * 86400) for i in range(1024)]
            conn.executemany(
                "INSERT INTO cluster_placement_attempts(owner,request_id,"
                "attempt_id,state,placement_id,updated,expires_at) "
                "VALUES(?,?,?,?,?,?,?)", rows)
            conn.commit()
        finally:
            conn.close()
        p = self._place("OCR", "mineru", owner="key:legacy-full",
                        request_id="new-req", attempt_id="new-att", wait_s=0)
        self.assertEqual(p["owner"], "key:legacy-full")
        imagehub._get_placement_manager().finish_placement(
            p["placement_id"])
        imagehub._cluster_sweep_once(now)
        conn = imagehub.db()
        try:
            count = conn.execute(
                "SELECT COUNT(*) FROM cluster_placement_attempts"
            ).fetchone()[0]
            new_row = conn.execute(
                "SELECT 1 FROM cluster_placement_attempts "
                "WHERE request_id='new-req'").fetchone()
        finally:
            conn.close()
        self.assertEqual(count, 1024)
        self.assertIsNone(new_row)

    def test_red3_app_tx_entry_exception_503_for_adopt_and_object_register(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p = self._place("OCR", "mineru", owner="user:alice", wait_s=0)
        # adopt 时 lease_tx 入口 _cluster_ensure 异常 -> 503 而非 500
        client = TestClient(imagehub.app, raise_server_exceptions=False)
        with mock.patch.object(
                imagehub, "_cluster_ensure",
                side_effect=RuntimeError("db down")):
            r = client.post(
                "/api/cluster/lease/adopt",
                json=self._adopt_payload(p),
                headers={"X-Agent-Token": TOK_A})
            self.assertEqual(r.status_code, 503, r.text)
        r = self._adopt(TOK_A, **self._adopt_payload(p))
        self.assertEqual(r.status_code, 200, r.text)
        # 对象注册 resolver 的 lease_tx 入口异常 -> 503 而非 500
        obj = {"kind": "task", "local_id": "tx-err",
               "local_path": "/api/task/tx-err"}
        with mock.patch.object(
                imagehub, "_cluster_ensure",
                side_effect=RuntimeError("db down")):
            r = client.post(
                "/api/cluster/objects/register",
                json={"placement_id": p["placement_id"], "objects": [obj]},
                headers={"X-Agent-Token": TOK_A})
            self.assertEqual(r.status_code, 503, r.text)

    def test_placement_manager_has_no_persistent_attempt_hooks(self):
        mgr = imagehub._get_placement_manager()
        self.assertIsNone(mgr._attempt_check_fn)
        self.assertIsNone(mgr._attempt_put_fn)
        self.assertFalse(hasattr(imagehub, "_placement_attempt_put_sync"))
        self.assertFalse(hasattr(imagehub, "_placement_attempt_check_sync"))

    def test_red3_adopt_validation_failure_marks_expired_without_attempt_table(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p = self._place("OCR", "mineru", owner="user:alice",
                        request_id="req-exp", attempt_id="att-exp",
                        wait_s=0)
        imagehub._cluster_leases[p["lease_id"]]["expires_at"] = (
            time.time() - 5)
        r = self._adopt(TOK_A, **self._adopt_payload(p))
        self.assertEqual(r.status_code, 410, r.text)
        self.assertEqual(
            imagehub._get_placement_manager().get_placement(
                p["placement_id"])["state"],
            placement_runtime.STATE_CENTER_EXPIRED)
        conn = imagehub.db()
        try:
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name='cluster_placement_attempts'").fetchone()
        finally:
            conn.close()
        self.assertIsNone(row)

    def test_red3_cluster_sweep_triggers_placement_sweep_without_heartbeat(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p = self._place("OCR", "mineru", owner="user:alice", wait_s=0)
        mgr = imagehub._get_placement_manager()
        rec = mgr._placements[p["placement_id"]]
        with mgr._lock:
            rec["state"] = placement_runtime.STATE_CENTER_FINISHED
            rec["failed_reason"] = "finished"
            rec["closed_at"] = time.time()
            rec["sent"] = False
        self.assertEqual(imagehub._cluster_leases[p["lease_id"]]["state"],
                         "active")
        # 无心跳、无 API；周期 cluster sweep 必须触发 placement sweep/notify。
        # 有界 store/pump 线程在高并发联合负载下可能排队，使用条件等待+5s
        # 上限，并在失败时输出 lease/placement/pending/pump 诊断证据。
        imagehub._cluster_sweep_once()
        deadline = time.monotonic() + 5.0
        lease_state = "active"
        while time.monotonic() < deadline:
            with imagehub._cluster_cv:
                lease = imagehub._cluster_leases.get(p["lease_id"])
                lease_state = lease["state"] if lease else "missing"
            if lease_state != "active":
                break
            time.sleep(0.01)
        p_state = mgr.get_placement(p["placement_id"])
        diag = {
            "lease_state": lease_state,
            "placement_state": p_state.get("state") if p_state else None,
            "placement_pending": p_state.get("reservation_release_pending")
            if p_state else None,
            "pending_release_leases": dict(mgr._pending_release_leases),
            "pump_running": mgr._pump_running,
            "pump_queued": mgr._pump_queued,
            "pump_pending": mgr._pump_pending,
            "manager_same": imagehub._get_placement_manager() is mgr,
            "db_path": imagehub.DB_PATH,
        }
        self.assertEqual(lease_state, "released", diag)

    def test_red3_active_dedupe_owner_isolated_and_terminal_reuse_allowed(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=2, cards=1,
                          workers_map={"0": 2}, concurrency=2)
        pA = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-shared", attempt_id="att-shared",
                         wait_s=0)
        # 同 owner 同 request/attempt 活跃期间仍去重
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            self._place("OCR", "mineru", owner="user:alice",
                        request_id="req-shared", attempt_id="att-shared",
                        wait_s=0)
        # owner 隔离：bob 同 ID 不受 alice 活跃记录影响
        pB = self._place("OCR", "mineru", owner="user:bob",
                         request_id="req-shared", attempt_id="att-shared",
                         wait_s=0)
        self.assertEqual(pB["owner"], "user:bob")
        mgr = imagehub._get_placement_manager()
        mgr.finish_placement(pA["placement_id"])
        mgr.finish_placement(pB["placement_id"])
        # 共享组由节点/管理员释放（测试直接清租约账本）后模拟重启
        with imagehub._cluster_cv:
            imagehub._cluster_leases.clear()
        imagehub._cluster_placement_reset_state()
        for owner in ("user:alice", "user:bob"):
            p = self._place("OCR", "mineru", owner=owner,
                            request_id="req-shared",
                            attempt_id="att-shared", wait_s=0)
            self.assertEqual(p["owner"], owner)
            imagehub._get_placement_manager().finish_placement(
                p["placement_id"])
        pC = self._place("OCR", "mineru", owner="user:carol",
                         request_id="req-shared", attempt_id="att-shared",
                         wait_s=0)
        self.assertEqual(pC["owner"], "user:carol")

    def test_red4_aborted_sweep_restart_reuse_allowed_and_owner_isolated(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p1 = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-r4-ab", attempt_id="att-r4-ab",
                         wait_s=0)
        mgr = imagehub._get_placement_manager()
        r = mgr.reject_placement(p1["placement_id"], 429, {
            "error": "not_admitted", "executed": False,
            "placement_id": p1["placement_id"]})
        self.assertTrue(r["retryable"])
        self.assertTrue(r["released"])
        self.assertEqual(
            mgr.get_placement(p1["placement_id"])["state"],
            placement_runtime.STATE_CENTER_ABORTED)
        with mgr._lock:
            mgr._sweep_placements_locked(time.time())
        # 0.40.13：ABORTED 后同 attempt 不再永久不可复用
        p2 = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-r4-ab", attempt_id="att-r4-ab",
                         wait_s=0)
        self.assertNotEqual(p2["placement_id"], p1["placement_id"])
        mgr.finish_placement(p2["placement_id"])
        # 重启/终态后同 attempt 仍允许；owner 同 ID 隔离
        imagehub._cluster_placement_reset_state()
        p3 = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-r4-ab", attempt_id="att-r4-ab",
                         wait_s=0)
        self.assertEqual(p3["attempt_id"], "att-r4-ab")
        pB = self._place("OCR", "mineru", owner="user:bob",
                         request_id="req-r4-ab", attempt_id="att-r4-ab",
                         wait_s=0)
        self.assertEqual(pB["owner"], "user:bob")

    def test_red4_new_group_unknown_not_auto_released_explicit_ok(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p = self._place("OCR", "mineru", owner="user:alice", wait_s=0)
        self.assertTrue(p["created_new_group"])
        # 模拟新组未 adopt/未发送但租约 TTL 到期转 unknown
        imagehub._cluster_leases[p["lease_id"]]["state"] = "unknown"
        mgr = imagehub._get_placement_manager()
        # 未发送/未 adopt 的新组终态化也不得自动释放 unknown
        mgr.finish_placement(p["placement_id"])
        self.assertEqual(
            imagehub._cluster_leases[p["lease_id"]]["state"], "unknown",
            "placement 自动回收不得依赖内存 sent/adopted 释放 unknown")
        # 同域 unknown 阻断新放置/不误回填
        with self.assertRaises(placement_runtime.PlacementTimeout):
            self._place("OCR", "mineru", owner="user:bob", wait_s=0)
        # 既有显式节点释放仍可确认 unknown（整组、正确 epoch）
        r = self.client.post(
            "/api/cluster/lease/release",
            json={"lease_id": p["lease_id"], "domain": "OCR",
                  "epoch": p["epoch"]},
            headers={"X-Agent-Token": TOK_A})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(
            imagehub._cluster_leases[p["lease_id"]]["state"], "released")

    def test_sec1_same_owner_unique_attempts_not_quota_limited(self):
        # 0.40.13：不再存在 per-owner/global 累计尝试配额；同 owner 连续 30 个
        # 不同 request/attempt 全部成功且无 429/新表行（代表大批量不被历史锁死）。
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        mgr = imagehub._get_placement_manager()
        for i in range(30):
            p = self._place("OCR", "mineru", owner="key:voicehub",
                            request_id=f"req-many-{i}",
                            attempt_id=f"att-many-{i}", wait_s=0)
            self.assertEqual(p["request_id"], f"req-many-{i}")
            mgr.finish_placement(p["placement_id"])
        self.assertEqual(mgr.waiting_count(), 0)

    def test_sec1_sweep_does_not_touch_legacy_attempt_table(self):
        # 旧表记录不再由 sweep 清理也不参与放置；请求照常成功
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        now = time.time()
        conn = imagehub.db()
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS cluster_placement_attempts("
                "owner TEXT NOT NULL, request_id TEXT NOT NULL, "
                "attempt_id TEXT NOT NULL, state TEXT NOT NULL, "
                "placement_id TEXT, updated DOUBLE PRECISION, "
                "expires_at DOUBLE PRECISION, "
                "PRIMARY KEY(owner, request_id, attempt_id))")
            conn.execute(
                "INSERT INTO cluster_placement_attempts(owner,request_id,"
                "attempt_id,state,placement_id,updated,expires_at) "
                "VALUES(?,?,?,?,?,?,?)",
                ("key:voicehub", "old-exp", "old-att",
                 "CENTER_PLACEMENT_FINISHED", "plc_old",
                 now - 1000, now - 10))
            conn.commit()
        finally:
            conn.close()
        imagehub._cluster_sweep_once(now)
        p = self._place("OCR", "mineru", owner="key:voicehub",
                        request_id="new-after-exp", attempt_id="new-att",
                        wait_s=0)
        self.assertEqual(p["request_id"], "new-after-exp")
        conn = imagehub.db()
        try:
            count = conn.execute(
                "SELECT COUNT(*) FROM cluster_placement_attempts"
            ).fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(count, 1)

    def test_sec1_legacy_attempt_helpers_removed(self):
        self.assertFalse(hasattr(imagehub, "_placement_attempt_put_sync"))
        self.assertFalse(hasattr(imagehub, "_placement_attempt_check_sync"))
        self.assertFalse(hasattr(
            imagehub, "_CLUSTER_PLACEMENT_ATTEMPT_MAX_PER_OWNER"))

    def test_sec1_aborted_then_same_or_new_attempt_allowed(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p1 = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-ab-cap",
                         attempt_id="att-ab-cap1", wait_s=0)
        mgr = imagehub._get_placement_manager()
        r = mgr.reject_placement(p1["placement_id"], 429, {
            "error": "not_admitted", "executed": False,
            "placement_id": p1["placement_id"]})
        self.assertTrue(r["retryable"])
        # ABORTED 后同 attempt 与同 request 新 attempt 均允许
        p2 = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-ab-cap",
                         attempt_id="att-ab-cap1", wait_s=0)
        self.assertEqual(p2["attempt_id"], "att-ab-cap1")
        mgr.finish_placement(p2["placement_id"])
        p3 = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-ab-cap",
                         attempt_id="att-ab-cap2", wait_s=0)
        self.assertEqual(p3["attempt_id"], "att-ab-cap2")

    def test_sec2_restart_unknown_held_no_backfill_active_orphan_ok(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p = self._place("OCR", "mineru", owner="user:alice",
                        request_id="req-sec2-unk", attempt_id="att-sec2-unk",
                        wait_s=0)
        self.assertTrue(p["created_new_group"])
        # TTL 到期转 unknown（未 adopt/未发送，但重启后无法证明）
        imagehub._cluster_leases[p["lease_id"]]["expires_at"] = (
            time.time() - 5)
        imagehub._cluster_sweep_once()
        self.assertEqual(
            imagehub._cluster_leases[p["lease_id"]]["state"], "unknown")
        # 模拟中心进程重启：清空内存 placement runtime/管理器
        imagehub._cluster_placement_reset_state()
        imagehub._cluster_sweep_once()
        deadline = time.time() + 0.5
        while time.time() < deadline:
            time.sleep(0.02)
        self.assertEqual(
            imagehub._cluster_leases[p["lease_id"]]["state"], "unknown",
            "重启后 unknown 组不得自动释放")
        # 不误回填/不新建绕过 unknown 的同域组
        with self.assertRaises(placement_runtime.PlacementTimeout):
            self._place("OCR", "mineru", owner="user:bob",
                        request_id="req-sec2-new", attempt_id="att-sec2-new",
                        wait_s=0)
        self.assertEqual(
            [l for l in imagehub._cluster_leases.values()
             if l["state"] == "active"], [])
        self.assertEqual(imagehub._cluster_waiters, [])
        # 显式管理员确认释放 unknown 后才恢复
        r = self.client.post(
            "/api/cluster/release",
            json={"lease_id": p["lease_id"], "domain": "OCR",
                  "epoch": p["epoch"]},
            headers=self.admin_headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(
            imagehub._cluster_leases[p["lease_id"]]["state"], "released")
        # 正常 active 孤儿仍按原路径回收
        p2 = self._place("OCR", "mineru", owner="user:bob",
                         request_id="req-sec2-act", attempt_id="att-sec2-act",
                         wait_s=0)
        self.assertTrue(p2["created_new_group"])
        self.assertEqual(
            imagehub._cluster_leases[p2["lease_id"]]["state"], "active")
        imagehub._get_placement_manager().finish_placement(
            p2["placement_id"])
        self.assertEqual(
            imagehub._cluster_leases[p2["lease_id"]]["state"], "released")

    def _acquire_admin(self, body):
        r = self.client.post("/api/cluster/acquire", json=body,
                             headers=self.admin_headers)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()


if __name__ == "__main__":
    unittest.main()


class _Fi2AdoptedPlacementTests(unittest.IsolatedAsyncioTestCase):
    def _mgr(self, backend, **kw):
        mgr = placement_runtime.PlacementManager(
            backend.candidates_fn, backend.acquire_fn,
            release_fn=backend.release_fn,
            lease_lookup_fn=backend.lease_lookup_fn,
            lease_tx_fn=backend.lease_tx_fn,
            queue_limit=50, queue_timeout=2.0,
            placement_ttl_s=kw.get("placement_ttl_s", 600.0),
            adopted_placement_ttl_s=kw.get("adopted_placement_ttl_s", 7200.0),
            clock=kw.get("clock", time.time))
        self.addCleanup(mgr.shutdown)
        return mgr

    async def test_adopted_long_request_not_swept_occupancy_kept_and_renew(self):
        clock = {"t": time.time()}
        backend = _FakeLeaseBackend(reuse=True)
        backend.add("IMG", "qwen", server_id="srv-a", group_id="grp-a",
                    gpus=(0,), workers=1, cards=1, capacity=1)
        mgr = self._mgr(backend, placement_ttl_s=600.0,
                        adopted_placement_ttl_s=7200.0,
                        clock=lambda: clock["t"])
        base = clock["t"]
        p = await mgr.place("IMG", "qwen", "user:a", wait_s=0,
                            placement_ttl_s=600.0)
        payload = {
            "placement_id": p["placement_id"],
            "request_id": p["request_id"], "attempt_id": p["attempt_id"],
            "domain": "IMG", "model": "qwen", "group_id": "grp-a",
            "gpus": [0], "workers": 1, "mem_budget_mb": 0,
        }
        d = mgr.adopt(payload, server_id="srv-a")
        lid, ep = d["lease_id"], d["epoch"]
        p_after = mgr.get_placement(p["placement_id"])
        self.assertTrue(p_after["adopted"])
        # adopt 后有效期按 adopted TTL 延长（非 600s 强杀）
        self.assertGreaterEqual(p_after["expires_at"], base + 7200.0 - 1.0)
        # 700s 后（超过默认 placement TTL）仍 DOMAIN_OWNED，占用仍在，可解析
        clock["t"] = base + 700.0
        self.assertEqual(mgr.get_placement(p["placement_id"])["state"],
                         placement_runtime.STATE_DOMAIN_OWNED)
        occ = mgr.group_occupancy(now=clock["t"])
        self.assertEqual(occ.get(("srv-a", "IMG", "grp-a")), 1)
        res = mgr.resolve_placement(p["placement_id"], "srv-a")
        self.assertEqual(res["domain"], "IMG")
        # 租约续期延长 placement 有效期
        self.assertGreaterEqual(
            mgr.renew_lease_placements(lid, ep, base + 10000.0), 1)
        clock["t"] = base + 9000.0
        self.assertEqual(mgr.get_placement(p["placement_id"])["state"],
                         placement_runtime.STATE_DOMAIN_OWNED)
        # 完成/结束前占用不提前消失
        self.assertEqual(
            mgr.group_occupancy(now=clock["t"]).get(
                ("srv-a", "IMG", "grp-a")), 1)
        mgr.finish_placement(p["placement_id"])
        self.assertEqual(mgr.group_occupancy(now=clock["t"]).get(
            ("srv-a", "IMG", "grp-a"), 0), 0)
