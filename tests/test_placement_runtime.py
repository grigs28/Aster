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
        with self.lock:
            lease = self.leases.get(lease_id)
            if not lease or lease.get("state") not in ("active", "unknown"):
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
        return placement_runtime.PlacementManager(
            backend.candidates_fn, backend.acquire_fn,
            release_fn=backend.release_fn,
            lease_lookup_fn=backend.lease_lookup_fn,
            queue_limit=kw.pop("queue_limit", 50),
            queue_timeout=kw.pop("queue_timeout", 2.0),
            placement_ttl_s=kw.pop("placement_ttl_s", 600.0),
            **kw)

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
            prefix="imagehub-placement-runtime-case-")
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
        # placement 10 分钟/TTL 过期后对象注册 410
        time.sleep(0.08)
        r = self.client.post(
            "/api/cluster/objects/register",
            json={"placement_id": p["placement_id"], "objects": [
                dict(obj, local_id="task-3")]},
            headers={"X-Agent-Token": TOK_A})
        self.assertEqual(r.status_code, 410, r.text)
        # 响应结束关闭 placement 后也 410，但租约不按请求释放
        p2 = self._place("OCR", "mineru", owner="user:alice", wait_s=0)
        imagehub._get_placement_manager().finish_placement(p2["placement_id"])
        r = self._adopt(TOK_A, **self._adopt_payload(p2))
        self.assertEqual(r.status_code, 410, r.text)
        self.assertEqual(imagehub._cluster_leases[p2["lease_id"]]["state"],
                         "active")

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
        self._setup_model("OCR", "mineru", gpus=(0,), workers=1, cards=1)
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

    def _acquire_admin(self, body):
        r = self.client.post("/api/cluster/acquire", json=body,
                             headers=self.admin_headers)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()


if __name__ == "__main__":
    unittest.main()
