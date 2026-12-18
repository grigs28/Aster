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
    return {
        "server_id": server_id, "domain": domain.upper(), "model": model,
        "group_id": group_id, "gpus": sorted(int(g) for g in gpus),
        "group_workers": int(workers), "workers": int(workers),
        "mem": int(mem), "cards": int(cards), "capacity": int(capacity),
        "workers_map": dict(workers_map or {str(g): workers for g in gpus}),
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
            shape = {
                "gpus": sorted(int(g) for g in cand["gpus"]),
                "workers": int(cand["group_workers"]),
                "mem_budget_mb": int(cand["mem"]),
                "cards": int(cand["cards"]),
                "capacity": int(cand["capacity"]),
                "workers_map": dict(cand["workers_map"]),
            }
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
                "group_id": cand["group_id"], "gpus": list(cand["gpus"]),
                "workers": int(cand["group_workers"]),
                "mem_budget_mb": int(cand["mem"]),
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

        # 完整形状变化（仅 capacity 不同；总 workers/mem 相同）不得复用
        backend.cands[("IMG", "qwen")][0]["capacity"] = 1
        with self.assertRaises(placement_runtime.PlacementTimeout):
            await mgr.place("IMG", "qwen", "user:c", wait_s=0)
        # 仅 workers_map 分布不同、总 workers 相同也不得复用
        backend.cands[("IMG", "qwen")][0]["capacity"] = 2
        backend.cands[("IMG", "qwen")][0]["workers_map"] = {
            "0": 2, "1": 0}
        with self.assertRaises(placement_runtime.PlacementTimeout):
            await mgr.place("IMG", "qwen", "user:d", wait_s=0)
        self.assertEqual(len(backend.leases), 1)
        self.assertEqual(backend.leases[p1["lease_id"]]["state"], "active")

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
        # 新组 p1 因已有其它 placement 引用同组，也不得按请求释放
        r1 = mgr.reject_placement(p1["placement_id"], 429, {
            "error": "not_admitted", "executed": False,
            "placement_id": p1["placement_id"]})
        self.assertTrue(r1["retryable"])
        self.assertFalse(r1["released"])
        self.assertEqual(backend.leases[p1["lease_id"]]["state"], "active")

        # 已 adopt：任何拒绝/失败都不释放、不回退、不重放
        p3 = await mgr.place("IMG", "qwen", "user:c", wait_s=0)
        # p1/p2 revoked 后 refs 仍在（ever referenced），p3 复用同组
        self.assertFalse(p3["created_new_group"])
        payload = {
            "placement_id": p3["placement_id"],
            "request_id": p3["request_id"],
            "attempt_id": p3["attempt_id"], "domain": "IMG", "model": "qwen",
            "group_id": "grp-a", "gpus": [0], "workers": 1,
            "mem_budget_mb": 0,
        }
        ok = mgr.adopt(payload, server_id="srv-a")
        self.assertEqual(ok["lease_id"], p1["lease_id"])
        r3 = mgr.reject_placement(p3["placement_id"], 429, {
            "error": "not_admitted", "executed": False,
            "placement_id": p3["placement_id"]})
        self.assertFalse(r3["retryable"])
        self.assertFalse(r3["released"])
        self.assertEqual(backend.leases[p1["lease_id"]]["state"], "active")
        self.assertEqual(mgr.get_placement(p3["placement_id"])["state"],
                         placement_runtime.STATE_DOMAIN_OWNED)
        # 已 adopt 后 abort/已发送失败也不释放
        a3 = mgr.abort_placement(p3["placement_id"], sent=False)
        self.assertFalse(a3["released"])
        self.assertFalse(a3["retryable"])
        self.assertEqual(backend.leases[p1["lease_id"]]["state"], "active")

        # 状态不明（已发送后超时/断连）：不释放、不重放
        backend.cands[("IMG", "qwen")][0]["group_id"] = "grp-b"
        backend.cands[("IMG", "qwen")][0]["gpus"] = [1]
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
        self.assertEqual(backend.leases[p1["lease_id"]]["state"], "active")
        # 第二个 group adopt 后过期也不释放
        clock["t"] = time.time()
        payload = {
            "placement_id": p2["placement_id"],
            "request_id": p2["request_id"], "attempt_id": p2["attempt_id"],
            "domain": "IMG", "model": "qwen", "group_id": "grp-a",
            "gpus": [0], "workers": 1, "mem_budget_mb": 0,
        }
        # p2 已过期无法 adopt；使用新 placement 验证 adopted 过期不释放
        p3 = await mgr.place("IMG", "qwen", "user:c", wait_s=0,
                             placement_ttl_s=1.0)
        mgr.adopt(dict(payload, placement_id=p3["placement_id"],
                       request_id=p3["request_id"],
                       attempt_id=p3["attempt_id"]), server_id="srv-a")
        clock["t"] += 2.0
        mgr.get_placement(p3["placement_id"])
        self.assertEqual(backend.leases[p1["lease_id"]]["state"], "active")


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


    async def test_red3_place_conflict_still_executes_sweep_claims(self):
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
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-c", attempt_id="att-c",
                            wait_s=0)
        deadline = time.time() + 2.0
        while (time.time() < deadline
               and backend.leases[p["lease_id"]]["state"] == "active"):
            await asyncio.sleep(0.02)
        self.assertEqual(backend.leases[p["lease_id"]]["state"], "released",
                         "place 异常路径丢失 sweep claims，pending 永久卡")
        self.assertFalse(rec["reservation_release_pending"])
        self.assertEqual(mgr._pending_release_leases, {})

    async def test_red4_waiting_timeout_aborted_same_attempt_conflict_new_ok(self):
        backend = _FakeLeaseBackend()
        mgr = self._manager(backend, queue_timeout=0.05)
        with self.assertRaises(placement_runtime.PlacementTimeout):
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-r4-wait",
                            attempt_id="att-r4-wait", wait_s=0)
        # WAITING 超时/取消进入 ABORTED 后同 attempt 仍永久不可复用
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-r4-wait",
                            attempt_id="att-r4-wait", wait_s=0)
        # 同 request 的新 attempt_id 允许显式重试
        with self.assertRaises(placement_runtime.PlacementTimeout):
            await mgr.place("IMG", "qwen", "user:a",
                            request_id="req-r4-wait",
                            attempt_id="att-r4-wait-2", wait_s=0)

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
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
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
        gid = placement.make_group_id(domain, model, list(gpus))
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
        # 修改 capacity（workers 总量/mem 不变）：已有组不得误复用
        self._set_server(
            "srv-a", TOK_A, domain="IMG", model="qwen", gpus=(0, 1),
            workers=2, cards=2, workers_map={"0": 1, "1": 1},
            concurrency=1)
        self._heartbeat("srv-a", "IMG", "qwen", gpus=(0, 1), hb_workers=2)
        with self.assertRaises(placement_runtime.PlacementTimeout):
            self._place("IMG", "qwen", owner="user:c", wait_s=0)
        self.assertEqual(len(imagehub._cluster_leases), 1)
        self.assertEqual(imagehub._cluster_leases[p1["lease_id"]]["state"],
                         "active")
        # 仅 workers_map 分布变化（总量相同）也不得误复用
        self._set_server(
            "srv-a", TOK_A, domain="IMG", model="qwen", gpus=(0, 1),
            workers=2, cards=2, workers_map={"0": 2, "1": 0},
            concurrency=2)
        self._heartbeat("srv-a", "IMG", "qwen", gpus=(0, 1), hb_workers=2)
        with self.assertRaises(placement_runtime.PlacementTimeout):
            self._place("IMG", "qwen", owner="user:d", wait_s=0)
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

    def test_red2_tombstone_survives_eviction_restart_and_new_attempt_ok(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        p1 = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-tomb", attempt_id="att-1",
                         wait_s=0)
        mgr = imagehub._get_placement_manager()
        mgr.finish_placement(p1["placement_id"])
        # 结束态可被内存淘汰，但持久化防重放记录不得随淘汰/重启失效
        real_clock = mgr._clock
        mgr._clock = lambda: time.time() + 4000.0
        try:
            self.assertIsNone(mgr.get_placement(p1["placement_id"]))
        finally:
            mgr._clock = real_clock
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            self._place("OCR", "mineru", owner="user:alice",
                        request_id="req-tomb", attempt_id="att-1", wait_s=0)
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            self._place("OCR", "mineru", owner="user:alice",
                        request_id="req-tomb", attempt_id="att-2", wait_s=0)
        # 模拟中心重启：清空内存管理器，仍可从 DB 读取 tombstone 防重放
        imagehub._cluster_placement_reset_state()
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            self._place("OCR", "mineru", owner="user:alice",
                        request_id="req-tomb", attempt_id="att-1", wait_s=0)
        # 正常 ABORTED（有效 not_admitted）后同 attempt 也不可复用；
        # 显式重试必须使用新 attempt_id。
        p2 = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-retry", attempt_id="att-r1",
                         wait_s=0)
        mgr2 = imagehub._get_placement_manager()
        r = mgr2.reject_placement(p2["placement_id"], 429, {
            "error": "not_admitted", "executed": False,
            "placement_id": p2["placement_id"]})
        self.assertTrue(r["retryable"])
        self.assertTrue(r["released"])
        imagehub._cluster_placement_reset_state()
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            self._place("OCR", "mineru", owner="user:alice",
                        request_id="req-retry", attempt_id="att-r1",
                        wait_s=0)
        p3 = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-retry", attempt_id="att-r2",
                         wait_s=0)
        self.assertEqual(p3["request_id"], "req-retry")

    def test_red2_attempt_tombstone_cleanup_time_based_not_count_capped(self):
        now = time.time()
        ddl = ("CREATE TABLE IF NOT EXISTS cluster_placement_attempts("
               "owner TEXT NOT NULL, request_id TEXT NOT NULL, "
               "attempt_id TEXT NOT NULL, state TEXT NOT NULL, "
               "placement_id TEXT, updated DOUBLE PRECISION, "
               "expires_at DOUBLE PRECISION, "
               "PRIMARY KEY(owner, request_id, attempt_id))")
        conn = imagehub.db()
        try:
            conn.execute(ddl)
            conn.execute(
                "INSERT INTO cluster_placement_attempts(owner,request_id,"
                "attempt_id,state,placement_id,updated,expires_at) "
                "VALUES(?,?,?,?,?,?,?)",
                ("user:a", "old-req", "old-att",
                 "CENTER_PLACEMENT_FINISHED", "plc_old",
                 now - 1000, now - 10))
            conn.execute(
                "INSERT INTO cluster_placement_attempts(owner,request_id,"
                "attempt_id,state,placement_id,updated,expires_at) "
                "VALUES(?,?,?,?,?,?,?)",
                ("user:a", "fresh-req", "fresh-att",
                 "CENTER_PLACEMENT_FAILED", "plc_new", now, now + 600))
            rows = []
            for i in range(4200):
                rows.append(("user:a", "flood-%d" % i, "att-%d" % i,
                             "CENTER_PLACEMENT_FINISHED",
                             "plc_flood_%d" % i, now, now + 600))
            conn.executemany(
                "INSERT INTO cluster_placement_attempts(owner,request_id,"
                "attempt_id,state,placement_id,updated,expires_at) "
                "VALUES(?,?,?,?,?,?,?)", rows)
            conn.commit()
        finally:
            conn.close()
        deleted = imagehub._cluster_placement_attempts_cleanup_once(now)
        self.assertGreaterEqual(deleted, 1)
        conn = imagehub.db()
        try:
            ids = {r[0] for r in conn.execute(
                "SELECT request_id FROM cluster_placement_attempts").fetchall()}
        finally:
            conn.close()
        self.assertNotIn("old-req", ids)
        self.assertIn("fresh-req", ids)
        self.assertEqual(len(ids), 4201,
                         "防重放记录不得被数量上限提前淘汰")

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

    def test_red3_tombstone_first_dispatch_write_failure_503_and_dirty_retry(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        orig_put = imagehub._placement_attempt_put_sync
        fail = {"on": True}

        def flaky_put(rec):
            if fail["on"]:
                raise RuntimeError("attempt db down")
            return orig_put(rec)

        with mock.patch.object(
                imagehub, "_placement_attempt_put_sync", side_effect=flaky_put):
            with self.assertRaises(
                    placement_runtime.PlacementStorageError) as ctx:
                self._place("OCR", "mineru", owner="user:alice",
                            request_id="req-fail", attempt_id="att-f1",
                            wait_s=0)
        self.assertEqual(ctx.exception.status_code, 503)
        # 未投递成功：新组必须安全回收，不得残留 active 租约
        self.assertEqual(
            [l for l in imagehub._cluster_leases.values()
             if l["state"] == "active"], [])
        mgr = imagehub._get_placement_manager()
        # 写失败保留 dirty 记录，后续 flush 重试成功并清空 pending
        self.assertTrue(mgr._pending_tombstones)
        self.assertIn(("user:alice", "req-fail", "att-f1"),
                      mgr._pending_tombstones)
        fail["on"] = False
        failed = mgr._flush_tombstones(sync=True)
        self.assertEqual(failed, set())
        self.assertEqual(mgr._pending_tombstones, {})
        conn = imagehub.db()
        try:
            row = conn.execute(
                "SELECT state FROM cluster_placement_attempts "
                "WHERE owner=? AND request_id=? AND attempt_id=?",
                ("user:alice", "req-fail", "att-f1")).fetchone()
        finally:
            conn.close()
        self.assertIsNotNone(row)

    def test_red3_adopt_validation_failure_expired_queues_tombstone(self):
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
                "SELECT state FROM cluster_placement_attempts "
                "WHERE request_id=? AND attempt_id=?",
                ("req-exp", "att-exp")).fetchone()
        finally:
            conn.close()
        self.assertEqual(row[0], placement_runtime.STATE_CENTER_EXPIRED)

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

    def test_red3_owner_isolated_tombstone_same_request_attempt(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        pA = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-shared", attempt_id="att-shared",
                         wait_s=0)
        mgr = imagehub._get_placement_manager()
        mgr.finish_placement(pA["placement_id"])
        # owner B 使用相同 request/attempt 不得被 A 的 tombstone 冲突
        pB = self._place("OCR", "mineru", owner="user:bob",
                         request_id="req-shared", attempt_id="att-shared",
                         wait_s=0)
        self.assertEqual(pB["owner"], "user:bob")
        mgr.finish_placement(pB["placement_id"])
        # 重启后仍按 owner 隔离且 A/B 各自重放均 409
        imagehub._cluster_placement_reset_state()
        for owner in ("user:alice", "user:bob"):
            with self.assertRaises(
                    placement_runtime.PlacementAttemptConflict):
                self._place("OCR", "mineru", owner=owner,
                            request_id="req-shared", attempt_id="att-shared",
                            wait_s=0)
        # owner C 同 request/attempt 不受影响
        pC = self._place("OCR", "mineru", owner="user:carol",
                         request_id="req-shared", attempt_id="att-shared",
                         wait_s=0)
        self.assertEqual(pC["owner"], "user:carol")

    def test_red4_same_attempt_aborted_sweep_restart_409_new_attempt_and_owner(self):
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
        self.assertEqual(mgr._flush_tombstones(sync=True), set())
        # ABORTED 后再 sweep，不能复活/复用
        with mgr._lock:
            mgr._sweep_placements_locked(time.time())
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            self._place("OCR", "mineru", owner="user:alice",
                        request_id="req-r4-ab", attempt_id="att-r4-ab",
                        wait_s=0)
        # 模拟中心重启：DB tombstones 仍阻断同 attempt
        imagehub._cluster_placement_reset_state()
        with self.assertRaises(placement_runtime.PlacementAttemptConflict):
            self._place("OCR", "mineru", owner="user:alice",
                        request_id="req-r4-ab", attempt_id="att-r4-ab",
                        wait_s=0)
        # 同 request 新 attempt_id 成功（组容量需容纳 p2 与后续 pB）
        self._setup_model("OCR", "mineru", gpus=(0,), workers=2, cards=1,
                          workers_map={"0": 2}, concurrency=2)
        p2 = self._place("OCR", "mineru", owner="user:alice",
                         request_id="req-r4-ab", attempt_id="att-r4-ab-new",
                         wait_s=0)
        self.assertNotEqual(p2["placement_id"], p1["placement_id"])
        self.assertEqual(p2["attempt_id"], "att-r4-ab-new")
        # owner 隔离：另一 owner 同 request/attempt 不受影响
        pB = self._place("OCR", "mineru", owner="user:bob",
                         request_id="req-r4-ab", attempt_id="att-r4-ab",
                         wait_s=0)
        self.assertEqual(pB["owner"], "user:bob")
        imagehub._get_placement_manager().finish_placement(
            pB["placement_id"])
        imagehub._cluster_placement_reset_state()
        for owner in ("user:alice", "user:bob"):
            with self.assertRaises(
                    placement_runtime.PlacementAttemptConflict):
                self._place("OCR", "mineru", owner=owner,
                            request_id="req-r4-ab", attempt_id="att-r4-ab",
                            wait_s=0)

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

    def test_sec1_tombstone_caps_per_owner_global_429_no_lease_restart(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        cap_env = {"per_owner": 2, "global": 3}
        with mock.patch.object(
                imagehub, "_CLUSTER_PLACEMENT_ATTEMPT_MAX_PER_OWNER",
                cap_env["per_owner"]), mock.patch.object(
                imagehub, "_CLUSTER_PLACEMENT_ATTEMPT_MAX_GLOBAL",
                cap_env["global"]):
            mgr = imagehub._get_placement_manager()
            for i in range(2):
                p = self._place(
                    "OCR", "mineru", owner="user:alice",
                    request_id=f"req-cap-a{i}",
                    attempt_id=f"att-cap-a{i}", wait_s=0)
                mgr.finish_placement(p["placement_id"])
            conn = imagehub.db()
            try:
                n_rows = conn.execute(
                    "SELECT COUNT(*) FROM cluster_placement_attempts"
                ).fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(n_rows, 2)
            leases_before = len(imagehub._cluster_leases)
            with self.assertRaises(
                    placement_runtime.PlacementQuotaExceeded) as ctx:
                self._place("OCR", "mineru", owner="user:alice",
                            request_id="req-cap-a2",
                            attempt_id="att-cap-a2", wait_s=0)
            self.assertEqual(ctx.exception.status_code, 429)
            self.assertEqual(len(imagehub._cluster_leases), leases_before,
                             "配额满不得产生新租约")
            self.assertEqual(mgr.waiting_count(), 0)
            conn = imagehub.db()
            try:
                self.assertEqual(conn.execute(
                    "SELECT COUNT(*) FROM cluster_placement_attempts"
                ).fetchone()[0], 2)
            finally:
                conn.close()
            # owner 隔离：另一 owner 仍可用剩余全局额
            p_b = self._place("OCR", "mineru", owner="user:bob",
                              request_id="req-cap-b0",
                              attempt_id="att-cap-b0", wait_s=0)
            mgr.finish_placement(p_b["placement_id"])
            # 全局上限满：新 owner 也 429 且不产生租约
            leases_before = len(imagehub._cluster_leases)
            with self.assertRaises(
                    placement_runtime.PlacementQuotaExceeded) as ctx:
                self._place("OCR", "mineru", owner="user:carol",
                            request_id="req-cap-c0",
                            attempt_id="att-cap-c0", wait_s=0)
            self.assertEqual(ctx.exception.status_code, 429)
            self.assertEqual(len(imagehub._cluster_leases), leases_before)
            # 同 attempt 永不复用仍优先返回 409（仍有记录）
            with self.assertRaises(
                    placement_runtime.PlacementAttemptConflict):
                self._place("OCR", "mineru", owner="user:alice",
                            request_id="req-cap-a0",
                            attempt_id="att-cap-a0", wait_s=0)
            # 模拟中心重启：DB 配额记录保留，满额仍 429 且无新租约
            imagehub._cluster_placement_reset_state()
            leases_before = len(imagehub._cluster_leases)
            with self.assertRaises(
                    placement_runtime.PlacementQuotaExceeded):
                self._place("OCR", "mineru", owner="user:alice",
                            request_id="req-cap-a3",
                            attempt_id="att-cap-a3", wait_s=0)
            with self.assertRaises(
                    placement_runtime.PlacementQuotaExceeded):
                self._place("OCR", "mineru", owner="user:carol",
                            request_id="req-cap-c1",
                            attempt_id="att-cap-c1", wait_s=0)
            self.assertEqual(len(imagehub._cluster_leases), leases_before)
            with self.assertRaises(
                    placement_runtime.PlacementAttemptConflict):
                self._place("OCR", "mineru", owner="user:alice",
                            request_id="req-cap-a0",
                            attempt_id="att-cap-a0", wait_s=0)

    def test_sec1_tombstone_expired_cleanup_frees_capacity_and_sweep(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        now = time.time()
        with mock.patch.object(
                imagehub, "_CLUSTER_PLACEMENT_ATTEMPT_MAX_PER_OWNER", 1), \
                mock.patch.object(
                    imagehub, "_CLUSTER_PLACEMENT_ATTEMPT_MAX_GLOBAL", 1):
            p = self._place("OCR", "mineru", owner="user:alice",
                            request_id="req-exp-old",
                            attempt_id="att-exp-old", wait_s=0)
            imagehub._get_placement_manager().finish_placement(
                p["placement_id"])
            # 老化记录为过期；现有 5s sweep 必须频繁清理过期 tombstone
            conn = imagehub.db()
            try:
                conn.execute(
                    "UPDATE cluster_placement_attempts SET updated=?, "
                    "expires_at=? WHERE request_id=?",
                    (now - 1000, now - 10, "req-exp-old"))
                conn.commit()
            finally:
                conn.close()
            imagehub._cluster_sweep_once(now)
            conn = imagehub.db()
            try:
                left = conn.execute(
                    "SELECT COUNT(*) FROM cluster_placement_attempts"
                ).fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(left, 0, "过期 tombstone 未被频繁清理")
            # 容量释放后同 owner 新 attempt 正常获得租约
            p2 = self._place("OCR", "mineru", owner="user:alice",
                             request_id="req-exp-new",
                             attempt_id="att-exp-new", wait_s=0)
            self.assertTrue(p2["created_new_group"])
            imagehub._get_placement_manager().finish_placement(
                p2["placement_id"])
            # 未到期记录不得被清理，仍占配额
            with self.assertRaises(
                    placement_runtime.PlacementQuotaExceeded):
                self._place("OCR", "mineru", owner="user:alice",
                            request_id="req-exp-new2",
                            attempt_id="att-exp-new2", wait_s=0)

    def test_sec1_tombstone_put_hard_cap_update_existing_allowed(self):
        now = time.time()
        with mock.patch.object(
                imagehub, "_CLUSTER_PLACEMENT_ATTEMPT_MAX_PER_OWNER", 2), \
                mock.patch.object(
                    imagehub, "_CLUSTER_PLACEMENT_ATTEMPT_MAX_GLOBAL", 3):
            def rec(owner, rid, aid, state="CENTER_PLACEMENT_FINISHED"):
                return {"owner": owner, "request_id": rid,
                        "attempt_id": aid, "state": state,
                        "placement_id": "plc_" + aid,
                        "updated": now, "expires_at": now + 600}

            imagehub._placement_attempt_put_sync(rec("user:a", "r1", "t1"))
            imagehub._placement_attempt_put_sync(rec("user:a", "r2", "t2"))
            with self.assertRaises(
                    placement_runtime.PlacementQuotaExceeded):
                imagehub._placement_attempt_put_sync(rec(
                    "user:a", "r3", "t3"))
            # 已存在 key 的状态更新不被配额阻断（正常 ABORTED 等）
            imagehub._placement_attempt_put_sync(rec(
                "user:a", "r1", "t1", "CENTER_PLACEMENT_ABORTED"))
            imagehub._placement_attempt_put_sync(rec("user:b", "r1", "t1"))
            with self.assertRaises(
                    placement_runtime.PlacementQuotaExceeded):
                imagehub._placement_attempt_put_sync(rec(
                    "user:b", "r2", "t2"))
            with self.assertRaises(
                    placement_runtime.PlacementQuotaExceeded):
                imagehub._placement_attempt_check_sync(
                    "user:c", "r1", "t1", now)
            conn = imagehub.db()
            try:
                rows = conn.execute(
                    "SELECT owner,request_id,attempt_id,state "
                    "FROM cluster_placement_attempts ORDER BY owner,"
                    "request_id").fetchall()
            finally:
                conn.close()
            self.assertEqual(len(rows), 3)
            self.assertIn(("user:a", "r1", "t1",
                           "CENTER_PLACEMENT_ABORTED"), rows)
            self.assertIn(("user:a", "r2", "t2",
                           "CENTER_PLACEMENT_FINISHED"), rows)
            self.assertIn(("user:b", "r1", "t1",
                           "CENTER_PLACEMENT_FINISHED"), rows)

    def test_sec1_normal_aborted_new_attempt_unaffected_by_cap(self):
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
        with mock.patch.object(
                imagehub, "_CLUSTER_PLACEMENT_ATTEMPT_MAX_PER_OWNER", 2), \
                mock.patch.object(
                    imagehub, "_CLUSTER_PLACEMENT_ATTEMPT_MAX_GLOBAL", 2):
            p1 = self._place("OCR", "mineru", owner="user:alice",
                             request_id="req-ab-cap",
                             attempt_id="att-ab-cap1", wait_s=0)
            mgr = imagehub._get_placement_manager()
            r = mgr.reject_placement(p1["placement_id"], 429, {
                "error": "not_admitted", "executed": False,
                "placement_id": p1["placement_id"]})
            self.assertTrue(r["retryable"])
            # 正常 ABORTED 后同 request 新 attempt 不受配额逻辑破坏
            p2 = self._place("OCR", "mineru", owner="user:alice",
                             request_id="req-ab-cap",
                             attempt_id="att-ab-cap2", wait_s=0)
            self.assertEqual(p2["attempt_id"], "att-ab-cap2")
            mgr.finish_placement(p2["placement_id"])
            # 占用达到 per-owner=2 后新请求才 429（p2 已 FINISHED，同 request
            # 新 attempt 按既有规则先 409；这里用新 request 验证配额 429）
            with self.assertRaises(
                    placement_runtime.PlacementQuotaExceeded):
                self._place("OCR", "mineru", owner="user:alice",
                            request_id="req-ab-cap-other",
                            attempt_id="att-ab-cap3", wait_s=0)
            # 同 attempt 永不复用规则保持
            with self.assertRaises(
                    placement_runtime.PlacementAttemptConflict):
                self._place("OCR", "mineru", owner="user:alice",
                            request_id="req-ab-cap",
                            attempt_id="att-ab-cap1", wait_s=0)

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
