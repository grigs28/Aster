"""0.39.83 多服务器放置运行时：中心放置、独立异步等待与 adopt。

0.40.17 起租约改为域级：`group_id` 不含模型，租约形状固定为域级 canonical
`lease_shape`（gpus/cards=workers=capacity=len(gpus)、workers_map 每卡 1、
mem=0）；请求 `model` 与模型级 profile（workers/mem/cards/capacity/
workers_map）仍保存在每个 placement 记录中用于节点上下文/对象授权，但不同
模型 placement 可 adopt 同一域级 lease_id/epoch。所有租约校验（commit/
adopt/resolve/release claim/orphan）只校验租约身份与 canonical lease shape，
不再要求 lease.workers/mem 等于模型 profile；旧模型级 shape 一律 fail-closed。

本模块只负责放置状态机与等待/生命周期编排，不直接访问 settings/数据库/
网络：候选生成、不可变租约组创建/复用与释放通过注入回调复用 app.py 的
`placement.group_candidates`/`_cluster_grant`/`_cluster_acquire` 等既有原语。

关键设计（Task6 fix round1）：
- 状态机使用显式终态与单一 retryable 判定：
  * 活跃：`CENTER_PLACEMENT_WAITING` / `CENTER_DISPATCHING` / `DOMAIN_OWNED`；
  * 终态：`CENTER_PLACEMENT_ABORTED`（唯一可重试终态：未发送撤销/有效
    not_admitted/等待取消超时）、`CENTER_PLACEMENT_FINISHED`（响应结束）、
    `CENTER_PLACEMENT_EXPIRED`（TTL 到期）、`CENTER_PLACEMENT_FAILED`
    （已发送状态不明/存储失败等）。
  * 对象注册/adopt 确认：只有 `DOMAIN_OWNED` 可供对象 resolver 接受；adopt
    成功才进入 `DOMAIN_OWNED`。
- 放置等待对象保存在本模块内部，与 app 的 `_cluster_waiters`（租约组等待）
  完全分离；等待唤醒由本模块专用有界线程池执行候选读取/租约授予/DB 回调，
  事件循环与 notify 只做短临界区状态操作，不阻塞心跳/释放/响应。
- 回调（候选/租约授予/释放/清理）均在 manager._lock 之外执行；需要同时
  持锁的 adopt/对象注册路径统一 `manager._lock -> _cluster_cv` 锁序。
- 0.40.13 起仅保留内存活跃去重：同一 `(owner, request_id, attempt_id)` 或
  同一 `request_id` 存在未终态（WAITING/DISPATCHING/DOMAIN_OWNED）placement
  时拒绝重复放置；终态（FINISHED/ABORTED/EXPIRED/FAILED）不再持久化历史、
  不阻断再次放置。可选 attempt_check_fn/attempt_put_fn 回调仅为历史单元测试
  兼容，生产 app 构造时不注入（不写数据库、无累计配额）。
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import re
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import placement

logger = logging.getLogger(__name__)

STATE_CENTER_WAITING = "CENTER_PLACEMENT_WAITING"
STATE_CENTER_DISPATCHING = "CENTER_DISPATCHING"
STATE_DOMAIN_OWNED = "DOMAIN_OWNED"
STATE_CENTER_ABORTED = "CENTER_PLACEMENT_ABORTED"
STATE_CENTER_FINISHED = "CENTER_PLACEMENT_FINISHED"
STATE_CENTER_EXPIRED = "CENTER_PLACEMENT_EXPIRED"
STATE_CENTER_FAILED = "CENTER_PLACEMENT_FAILED"

# 兼容旧常量名
STATE_WAITING = STATE_CENTER_WAITING
STATE_DISPATCHING = STATE_CENTER_DISPATCHING
STATE_DOMAIN_OWNED = STATE_DOMAIN_OWNED
STATE_ABORTED = STATE_CENTER_ABORTED
STATE_FINISHED = STATE_CENTER_FINISHED
STATE_EXPIRED = STATE_CENTER_EXPIRED
STATE_FAILED = STATE_CENTER_FAILED

LIVE_STATES = frozenset({
    STATE_CENTER_WAITING, STATE_CENTER_DISPATCHING, STATE_DOMAIN_OWNED,
})
TERMINAL_STATES = frozenset({
    STATE_CENTER_ABORTED, STATE_CENTER_FINISHED, STATE_CENTER_EXPIRED,
    STATE_CENTER_FAILED,
})

PLACEMENT_ID_RE = re.compile(r"^plc_[A-Za-z0-9._:-]{1,127}$")
GROUP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
DOMAINS = ("IMG", "VID", "TTS", "ASR", "OCR", "PADDLEOCR", "LLM")
ADOPT_STATUS_CODES = (400, 429, 503)
ADOPT_ALLOWED_KEYS = frozenset({
    "placement_id", "request_id", "attempt_id", "domain", "model",
    "group_id", "gpus", "workers", "mem_budget_mb",
})
ADOPT_REQUIRED_KEYS = (
    "placement_id", "request_id", "attempt_id", "domain", "model",
    "group_id", "gpus", "workers", "mem_budget_mb",
)
_MAX_TERMINAL_PLACEMENTS = 4096
_TERMINAL_RETENTION_S = 3600.0
# TTS 异步任务（synth/design/clone）响应结束即 FINISHED，但节点仍持有组租约并
# 在最长 6h 内注册结果对象；仅保留该域 FINISHED 记录至同一上限（仍受
# _MAX_TERMINAL_PLACEMENTS 与 lease active 校验约束）。
_TTS_FINISHED_RETENTION_S = 6 * 3600.0


class PlacementError(Exception):
    """放置运行时错误基类；`status_code` 供 HTTP 层映射。"""

    status_code = 500

    def __init__(self, detail: str = "放置失败"):
        self.detail = str(detail)
        super().__init__(self.detail)


class PlacementValidationError(PlacementError):
    status_code = 400


class PlacementAttemptConflict(PlacementError):
    """同 request/attempt 存在不可重试的 placement（409）。"""

    status_code = 409


class PlacementTimeout(PlacementError):
    status_code = 504


class PlacementQuotaExceeded(PlacementError):
    status_code = 429


class PlacementUnavailable(PlacementError):
    status_code = 503


class PlacementStorageError(PlacementError):
    status_code = 503


class PlacementNotFound(PlacementError):
    """placement 不属于当前节点/owner 校验失败（404）。"""

    status_code = 404


class PlacementGone(PlacementError):
    """placement 不存在、已过期、已撤销或租约失效（410）。"""

    status_code = 410


class _StaleLease(Exception):
    """候选租约在提交前已释放/代次或形状失效（按候选不可用重试）。"""


def _strict_int(value: Any, *, minimum: int | None = None):
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if minimum is not None and value < minimum:
        return None
    return value


def _strict_number(value: Any, *, minimum: float | None = None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    if minimum is not None and number < minimum:
        return None
    return number


def _valid_owner(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return False
    if (not value or len(value) > 256 or value != value.strip()
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)):
        return False
    if value.lower() in ("anonymous", "user:anonymous"):
        return False
    return True


def _validate_id(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise PlacementValidationError(f"{field} 非法")
    try:
        value.encode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        raise PlacementValidationError(f"{field} 非法")
    if (not value or len(value) > 256 or value != value.strip()
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)):
        raise PlacementValidationError(f"{field} 非法")
    return value


def _normalize_gpus(raw: Any):
    if not isinstance(raw, (list, tuple)):
        return None
    if len(raw) > 64:
        return None
    out = []
    for item in raw:
        g = _strict_int(item, minimum=0)
        if g is None:
            return None
        if g in out:
            return None
        out.append(g)
    out.sort()
    return out


def normalize_group_shape(shape: Any):
    """归一化不可变组完整形状：gpus/workers/mem/cards/capacity/workers_map。

    兼容旧模型级 shape；域级租约校验必须使用 `normalize_lease_shape`。
    """
    if not isinstance(shape, dict):
        return None
    gpus = _normalize_gpus(shape.get("gpus"))
    if not gpus:
        return None
    workers = _strict_int(shape.get("workers"), minimum=1)
    cards = _strict_int(shape.get("cards"), minimum=1)
    capacity = _strict_int(shape.get("capacity"), minimum=1)
    mem = shape.get("mem_budget_mb", shape.get("mem", 0))
    mem = _strict_int(mem, minimum=0)
    raw_map = shape.get("workers_map")
    if (workers is None or cards is None or capacity is None or mem is None
            or not isinstance(raw_map, dict)):
        return None
    norm_map = {}
    for key, value in raw_map.items():
        if isinstance(key, bool):
            return None
        try:
            g = int(key)
        except (TypeError, ValueError):
            return None
        if isinstance(key, str) and str(g) != key.strip():
            return None
        if g < 0:
            return None
        n = _strict_int(value, minimum=0)
        if n is None:
            return None
        norm_map[g] = n
    if sorted(norm_map) != gpus:
        return None
    if sum(norm_map.values()) != workers:
        return None
    return {
        "gpus": list(gpus),
        "workers": int(workers),
        "mem_budget_mb": int(mem),
        "cards": int(cards),
        "capacity": int(capacity),
        "workers_map": {str(g): int(norm_map[g])
                        for g in sorted(norm_map)},
    }


def normalize_lease_shape(shape: Any):
    """归一化/校验域级 canonical 租约形状；不合法返回 None。

    只接受 `lease_shape_for_gpus` 产出的 canonical 形状：
    gpus 升序非负唯一、cards=workers=capacity=len(gpus)、mem_budget_mb=0、
    workers_map 每卡恰好 1；旧模型级 shape 一律返回 None（fail-closed）。
    """
    if not isinstance(shape, dict):
        return None
    norm = normalize_group_shape(shape)
    if norm is None:
        return None
    expected = placement.lease_shape_for_gpus(norm["gpus"])
    if expected is None or norm != expected:
        return None
    # 同时存在旧别名 mem 时也必须为 0（不能被 mem_budget_mb=0 掩盖）
    if "mem" in shape:
        mem_alias = _strict_int(shape.get("mem"), minimum=0)
        if mem_alias != 0:
            return None
    return expected


def _lease_matches_shape(lease: Any, shape: Any) -> bool:
    """租约记录是否与域级 canonical shape/gpus 一致（含 shape 字段校验）。"""
    if not isinstance(lease, dict):
        return False
    norm_shape = normalize_lease_shape(shape)
    if norm_shape is None:
        return False
    lshape = normalize_lease_shape(lease.get("shape"))
    if lshape is None or lshape != norm_shape:
        return False
    return _normalize_gpus(lease.get("gpus")) == norm_shape["gpus"]


def _placement_lease_shape(p: Any):
    """取 placement 记录的域级租约 canonical shape。"""
    if not isinstance(p, dict):
        return None
    raw = p.get("lease_shape")
    if raw is None:
        raw = p.get("shape")
    return normalize_lease_shape(raw)


def _candidate_profile(candidate: Any, shape: dict):
    """从候选提取并严格校验一次请求的模型 profile（不用于租约形状校验）。

    校验内部一致：workers_map 键集合等于租约 gpus、每卡计数 >=0 且总和等于
    workers、workers>=1、cards>=1、capacity>=1、mem_budget_mb>=0；任一不合法
    返回 None，由 commit fail-closed。合法模型 profile 在卡集相同的前提下可
    具有与 canonical lease shape 不同的 workers/mem/cards/capacity/workers_map。
    """
    if not isinstance(candidate, dict) or not isinstance(shape, dict):
        return None
    gpus = shape.get("gpus")
    if not isinstance(gpus, list) or not gpus:
        return None
    workers = _strict_int(candidate.get("group_workers"), minimum=1)
    if workers is None:
        workers = _strict_int(candidate.get("workers"), minimum=1)
    mem_raw = candidate.get("mem")
    if mem_raw is None:
        mem_raw = candidate.get("mem_budget_mb", 0)
    mem = _strict_int(mem_raw, minimum=0)
    cards = _strict_int(candidate.get("cards"), minimum=1)
    capacity = _strict_int(candidate.get("capacity"), minimum=1)
    raw_map = candidate.get("workers_map")
    if (workers is None or workers < 1 or mem is None or cards is None
            or capacity is None or not isinstance(raw_map, dict)):
        return None
    norm_map = {}
    for key, value in raw_map.items():
        if isinstance(key, bool):
            return None
        try:
            g = int(key)
        except (TypeError, ValueError):
            return None
        if isinstance(key, str):
            if str(g) != key.strip() or key != key.strip():
                return None
        elif not isinstance(key, int):
            return None
        if g < 0 or g in norm_map:
            return None
        n = _strict_int(value, minimum=0)
        if n is None:
            return None
        norm_map[g] = n
    if sorted(norm_map) != gpus:
        return None
    if sum(norm_map.values()) != workers:
        return None
    return {
        "workers": int(workers),
        "mem_budget_mb": int(mem),
        "cards": int(cards),
        "capacity": int(capacity),
        "workers_map": {str(g): int(norm_map[g]) for g in sorted(norm_map)},
    }


def _candidate_shape(candidate: Any):
    """解析候选携带的域级 canonical 租约形状（不使用模型 workers/mem 推导）。

    优先 candidate["lease_shape"]（存在但非法则 fail-closed 返回 None）；
    否则由候选 gpus 推导 canonical lease shape。
    """
    if not isinstance(candidate, dict):
        return None
    if "lease_shape" in candidate:
        return normalize_lease_shape(candidate.get("lease_shape"))
    return placement.lease_shape_for_gpus(candidate.get("gpus"))


def _result_shape(candidate: Any, result: Any):
    """解析租约结果 canonical shape：优先 candidate.lease_shape、result.shape，
    回退 lease_shape_for_gpus(gpus)；候选与结果同时给出时必须一致。"""
    cand_shape = _candidate_shape(candidate)
    if isinstance(candidate, dict) and "lease_shape" in candidate \
            and cand_shape is None:
        return None
    if isinstance(result, dict) and "shape" in result:
        rshape = normalize_lease_shape(result.get("shape"))
        if rshape is None:
            return None
        if cand_shape is not None and cand_shape != rshape:
            return None
        return rshape
    if cand_shape is not None:
        return cand_shape
    if isinstance(result, dict):
        return placement.lease_shape_for_gpus(result.get("gpus"))
    return None


def is_not_admitted_rejection(status_code: Any, body: Any,
                              placement_id: Any) -> bool:
    """严格判定节点明确未接单且未执行的拒绝信号。"""
    if isinstance(status_code, bool) or status_code not in ADOPT_STATUS_CODES:
        return False
    if not isinstance(placement_id, str) or not placement_id:
        return False
    data = body
    if isinstance(data, (bytes, bytearray, str)):
        try:
            text = (data.decode("utf-8") if isinstance(data, (bytes, bytearray))
                    else data)
            data = json.loads(
                text, parse_constant=lambda _v: (_ for _ in ()).throw(
                    ValueError("non-finite")))
        except Exception:
            return False
    if not isinstance(data, dict):
        return False
    if data.get("error") != "not_admitted":
        return False
    if data.get("executed") is not False:
        return False
    if data.get("placement_id") != placement_id:
        return False
    return True


def _norm_input_servers(raw: Any):
    if raw is None:
        return None
    if isinstance(raw, str):
        return (raw,)
    if isinstance(raw, bool):
        return ()
    try:
        return tuple(sorted({str(x) for x in raw if x is not None}))
    except TypeError:
        return ()


def _norm_exclude(raw: Any):
    """归一化候选排除项：支持 (server_id, group_id) pair / placement dict /
    server_id 字符串（通配该服务器）。仅二元 tuple / dict 表示 pair；二元
    list[str, str] 仍按服务器列表逐项通配，避免把两个服务器误当一个 pair。"""
    out = set()
    if raw is None:
        return frozenset()

    def add(item):
        if isinstance(item, dict):
            sid = item.get("server_id")
            gid = item.get("group_id")
            if isinstance(sid, str) and sid:
                out.add((sid, gid if isinstance(gid, str) else None))
            return
        if isinstance(item, str):
            if item:
                out.add((item, None))
            return
        if isinstance(item, tuple) and len(item) == 2:
            sid, gid = item
            if isinstance(sid, str) and sid and (
                    gid is None or isinstance(gid, str)):
                out.add((sid, gid if isinstance(gid, str) else None))

    if isinstance(raw, str):
        add(raw)
        return frozenset(out)
    if isinstance(raw, dict):
        add(raw)
        return frozenset(out)
    if isinstance(raw, tuple):
        sid, gid = raw if len(raw) == 2 else (None, None)
        if (len(raw) == 2 and isinstance(sid, str) and sid
                and (gid is None or isinstance(gid, str))):
            out.add((sid, gid if isinstance(gid, str) else None))
            return frozenset(out)
    try:
        items = list(raw)
    except TypeError:
        return frozenset()
    for item in items:
        add(item)
    return frozenset(out)


def _excluded(exclude, server_id, group_id):
    if not exclude:
        return False
    return (server_id, None) in exclude or (server_id, group_id) in exclude


def _call_or_value(value: Any):
    return value() if callable(value) else value


class PlacementManager:
    """中心放置运行时。候选/租约回调在专用有界工作线程执行。"""

    def __init__(self, candidates_fn, acquire_fn, *, release_fn=None,
                 lease_lookup_fn=None, lease_tx_fn=None,
                 lease_cleanup_fn=None, queue_limit=500,
                 queue_timeout=600.0, placement_ttl_s=600.0,
                 adopted_placement_ttl_s=None,
                 clock=time.time, mono_clock=time.monotonic,
                 id_factory=None, pump_workers=1,
                 attempt_check_fn=None, attempt_put_fn=None,
                 attempt_retention_s=604800.0,
                 tombstone_queue_limit=64,
                 tombstone_flush_timeout_s=2.0,
                 orphan_max_attempts=None,
                 orphan_retry_delay_s=0.5,
                 unserved_fn=None, adopt_guard_fn=None):
        if not callable(candidates_fn) or not callable(acquire_fn):
            raise TypeError("candidates_fn/acquire_fn 必须可调用")
        self._candidates_fn = candidates_fn
        self._acquire_fn = acquire_fn
        self._unserved_fn = unserved_fn
        self._adopt_guard_fn = adopt_guard_fn
        self._waiter_seq = 0
        self._pub_lock = threading.Lock()
        self._pub_snapshot = {"version": 0, "waiters": []}
        self._release_fn = release_fn
        self._lease_lookup_fn = lease_lookup_fn
        self._lease_tx_fn = lease_tx_fn
        self._lease_cleanup_fn = lease_cleanup_fn
        self._attempt_check_fn = attempt_check_fn
        self._attempt_put_fn = attempt_put_fn
        try:
            self._attempt_retention_s = max(
                1.0, float(attempt_retention_s))
        except (TypeError, ValueError):
            self._attempt_retention_s = 604800.0
        try:
            self._tombstone_queue_limit = max(
                1, min(1024, int(tombstone_queue_limit or 64)))
        except (TypeError, ValueError):
            self._tombstone_queue_limit = 64
        try:
            self._tombstone_flush_timeout_s = max(
                0.05, min(60.0, float(tombstone_flush_timeout_s)))
        except (TypeError, ValueError):
            self._tombstone_flush_timeout_s = 2.0
        if orphan_max_attempts in (None, 0):
            self._orphan_max_attempts = None
        else:
            try:
                self._orphan_max_attempts = max(
                    1, int(orphan_max_attempts))
            except (TypeError, ValueError):
                self._orphan_max_attempts = None
        try:
            self._orphan_retry_delay_s = max(
                0.001, float(orphan_retry_delay_s))
        except (TypeError, ValueError):
            self._orphan_retry_delay_s = 0.5
        self._queue_limit = queue_limit
        self._queue_timeout = queue_timeout
        self._placement_ttl_s = float(placement_ttl_s)
        if adopted_placement_ttl_s is None:
            self._adopted_placement_ttl_s = self._placement_ttl_s
        else:
            self._adopted_placement_ttl_s = max(
                self._placement_ttl_s, float(adopted_placement_ttl_s))
        self._clock = clock
        self._mono_clock = mono_clock
        self._id_factory = id_factory or self._new_placement_id
        self._lock = threading.RLock()
        self._placements = {}          # placement_id -> dict
        self._waiters = {}             # placement_id -> waiter dict
        self._wait_by_domain = {}      # domain -> collections.deque
        self._domain_order = []
        self._last_served_domain = None
        self._attempt_index = {}       # (request_id, attempt_id) -> pid
        self._request_index = {}       # request_id -> set(pid)
        self._lease_placements = {}    # lease_id -> set(pid)
        self._lease_adoptions = {}     # lease_id -> set(pid)
        self._pending_release_leases = {}  # lease_id -> set(pid)
        self._pending_release_groups = {}  # (sid,dom,gid) -> set(pid)
        self._pending_tombstones = {}  # (owner,rid,aid) -> record
        self._tombstone_seq = 0
        self._tombstone_flush_scheduled = False
        self._flush_errors = {}        # key -> 最近一次持久化异常（如配额 429）
        self._orphan_releases = {}     # lease_id -> retry record
        self._flush_lock = threading.Lock()
        self._seq = 0
        self._pump_running = False
        self._pump_queued = False
        self._pump_pending = False
        self._closed = False
        try:
            workers = max(1, min(4, int(pump_workers or 1)))
        except (TypeError, ValueError):
            workers = 1
        self._executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="aster-placement")
        # attempt 查询与 tombstone 持久化解耦：查询走独立有界线程，
        # tombstone 持久化走专用有界执行器（信号量限制排队上限，调用方
        # 有界等待；不再与查询共享单 worker 导致超时/取消排队无界）。
        self._check_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="aster-placement-check")
        self._tombstone_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="aster-placement-tombstone")
        # 兼容旧属性名：指向专用 tombstone 执行器，不再与 attempt 查询共享。
        self._store_executor = self._tombstone_executor
        self._tombstone_slots = threading.BoundedSemaphore(
            self._tombstone_queue_limit)

    @staticmethod
    def _new_placement_id():
        return "plc_" + secrets.token_urlsafe(24)

    # ---- 防重放 tombstone 持久化 ----
    def _queue_tombstone_locked(self, p, force=False):
        if self._attempt_put_fn is None or not isinstance(p, dict):
            return
        state = p.get("state")
        if not force:
            if state == STATE_CENTER_WAITING:
                return
        now = self._clock()
        self._tombstone_seq += 1
        seq = self._tombstone_seq
        key = (p.get("owner"), p.get("request_id"), p.get("attempt_id"))
        rec = {
            "owner": p.get("owner"),
            "request_id": p.get("request_id"),
            "attempt_id": p.get("attempt_id"),
            "state": state,
            "placement_id": p.get("placement_id"),
            "updated": now,
            "expires_at": now + float(self._attempt_retention_s),
            "_seq": seq,
            "_placement_id": p.get("placement_id"),
        }
        self._pending_tombstones[key] = rec
        p["attempt_persisted"] = True
        p["tombstone_seq"] = seq

    @staticmethod
    def _run_tombstone_task(fn):
        return fn()

    def _release_tombstone_slot(self):
        try:
            self._tombstone_slots.release()
        except ValueError:
            pass

    def _submit_tombstone_task(self, fn):
        """非阻塞提交到专用有界 tombstone 执行器；满/关闭返回 None。"""
        if self._closed:
            return None
        if not self._tombstone_slots.acquire(blocking=False):
            return None
        try:
            fut = self._tombstone_executor.submit(
                self._run_tombstone_task, fn)
        except RuntimeError:
            self._release_tombstone_slot()
            return None
        fut.add_done_callback(lambda _f: self._release_tombstone_slot())
        return fut

    async def _submit_tombstone_task_async(self, fn, timeout):
        """异步有界获取队列槽并提交；不阻塞事件循环，关闭/超时显式失败。"""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, float(timeout))
        while True:
            if self._closed:
                raise PlacementStorageError("tombstone 持久化执行器已关闭")
            if self._tombstone_slots.acquire(blocking=False):
                try:
                    fut = self._tombstone_executor.submit(
                        self._run_tombstone_task, fn)
                except RuntimeError as exc:
                    self._release_tombstone_slot()
                    raise PlacementStorageError(
                        "tombstone 持久化执行器已关闭") from exc
                fut.add_done_callback(
                    lambda _f: self._release_tombstone_slot())
                return fut
            if loop.time() >= deadline:
                raise PlacementStorageError(
                    "tombstone 持久化队列已满或等待超时")
            await asyncio.sleep(0.01)

    async def _flush_tombstones_async(self):
        """事件循环异步路径：在专用有界 tombstone 执行器上完成同步 flush，
        有界等待且不阻塞事件循环；执行器关闭/等待超时/执行异常显式抛
        PlacementStorageError（不得回退到已关闭执行器或当成功）。成功仍
        返回失败 key 集合，调用方必须检查，不能把 failed keys 当成功。"""
        if self._attempt_put_fn is None:
            return set()
        loop = asyncio.get_running_loop()
        timeout = float(self._tombstone_flush_timeout_s)
        deadline = loop.time() + timeout
        fut = await self._submit_tombstone_task_async(
            lambda: self._flush_tombstones(sync=True), timeout)
        while not fut.done():
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise PlacementStorageError(
                    "tombstone 持久化等待超时，pending 已保留待重试")
            await asyncio.sleep(min(0.01, remaining))
        try:
            result = fut.result()
        except PlacementStorageError:
            raise
        except Exception as exc:
            raise PlacementStorageError(
                "tombstone 持久化执行失败") from exc
        return result if isinstance(result, set) else set()

    def _flush_tombstones(self, sync=True):
        """逐条写入，成功后删除；失败保留/恢复同 key 较新记录并返回失败 key
        集合（不提前 clear、不静默吞掉）。"""
        if self._attempt_put_fn is None:
            return set()
        if not sync:
            with self._lock:
                if self._tombstone_flush_scheduled:
                    return set()
                self._tombstone_flush_scheduled = True

            def task():
                try:
                    with self._lock:
                        before = {
                            k: int(r.get("_seq") or 0)
                            for k, r in self._pending_tombstones.items()}
                    self._flush_tombstones(sync=True)
                    again = False
                    with self._lock:
                        self._tombstone_flush_scheduled = False
                        if not self._closed:
                            for k, r in self._pending_tombstones.items():
                                seq = int(r.get("_seq") or 0)
                                if (k not in before
                                        or seq > before.get(k, -1)):
                                    again = True
                                    break
                    # 快照后新增的 pending 记录必须再调度，不能被吞一次；
                    # 仅失败保留的旧记录不立即重排，避免持久层故障时忙循环。
                    if again:
                        self._flush_tombstones(sync=False)
                except BaseException:
                    with self._lock:
                        self._tombstone_flush_scheduled = False
            if self._submit_tombstone_task(task) is None:
                with self._lock:
                    self._tombstone_flush_scheduled = False
            return set()
        failed_keys = set()
        with self._flush_lock:
            with self._lock:
                items = list(self._pending_tombstones.items())
            for key, rec in items:
                ok = True
                err = None
                try:
                    self._attempt_put_fn(dict(rec))
                except Exception as exc:
                    ok = False
                    err = exc
                with self._lock:
                    cur = self._pending_tombstones.get(key)
                    cur_seq = int(cur.get("_seq") or 0) if cur else -1
                    rec_seq = int(rec.get("_seq") or 0)
                    if ok:
                        if cur is not None and cur_seq == rec_seq:
                            self._pending_tombstones.pop(key, None)
                        self._flush_errors.pop(key, None)
                        pid = rec.get("_placement_id")
                        p = self._placements.get(pid) if pid else None
                        if p is not None:
                            p["tombstone_durable_seq"] = max(
                                int(p.get("tombstone_durable_seq") or 0),
                                rec_seq)
                            if rec_seq >= int(p.get("tombstone_seq") or 0):
                                p["tombstone_durable_state"] = str(
                                    rec.get("state") or "")
                    else:
                        if cur is None or cur_seq <= rec_seq:
                            self._pending_tombstones[key] = rec
                            if err is not None:
                                self._flush_errors[key] = err
                        failed_keys.add(key)
        return failed_keys

    # ---- 生命周期/锁辅助 ----
    def shutdown(self, wait: bool = True):
        with self._lock:
            self._closed = True
            self._pump_pending = False
            self._pump_queued = False
        pools = []
        for pool in (self._executor, self._check_executor,
                     self._tombstone_executor):
            if not any(pool is seen for seen in pools):
                pools.append(pool)
        for pool in pools:
            try:
                pool.shutdown(wait=wait, cancel_futures=False)
            except TypeError:  # 兼容旧 Python
                pool.shutdown(wait=wait)

    close = shutdown

    def placement_lock(self):
        """供 app 对象注册路径统一按 manager._lock -> _cluster_cv 持锁。"""
        return self._lock

    def waiting_count(self) -> int:
        with self._lock:
            return len(self._waiters)

    def group_occupancy(self, now=None) -> dict:
        """返回尚未结束（DISPATCHING/DOMAIN_OWNED 且未过期）的 placement
        在 (server_id, domain, group_id) 组的在途占用计数，供中心候选容量
        观测。group_id 为域级租约组，同组不同模型 placement 合并计数；仅作
        域级组占用观测（remaining_capacity/inflight），不按模型拆分，也不
        作为准入过滤条件。"""
        with self._lock:
            clock_now = self._clock() if now is None else now
            out = {}
            for pid, p in self._placements.items():
                if not isinstance(p, dict):
                    continue
                if p.get("state") not in (STATE_CENTER_DISPATCHING,
                                          STATE_DOMAIN_OWNED):
                    continue
                lid = p.get("lease_id")
                if (lid and pid not in
                        (self._lease_placements.get(lid) or set())):
                    # 租约已显式释放/清理：该 placement 不再占用组容量
                    continue
                if not (p.get("state") == STATE_DOMAIN_OWNED
                        and p.get("adopted") is True):
                    exp = p.get("expires_at") or 0.0
                    try:
                        if exp and float(exp) <= float(clock_now):
                            continue
                    except (TypeError, ValueError):
                        continue
                sid = p.get("server_id")
                dom = p.get("domain")
                gid = p.get("group_id")
                if not isinstance(sid, str) or not sid:
                    continue
                if not isinstance(dom, str) or not dom:
                    continue
                if not isinstance(gid, str) or not gid:
                    continue
                key = (sid, dom.upper(), gid)
                out[key] = out.get(key, 0) + 1
            return out

    def _build_waiter_snapshot_locked(self):
        out = []
        for w in self._waiters.values():
            if not isinstance(w, dict):
                continue
            if w.get("cancelled") or w.get("assigned"):
                continue
            ins = w.get("input_servers")
            if ins is not None:
                try:
                    ins = sorted(str(x) for x in ins)
                except Exception:
                    ins = None
            ex = w.get("exclude")
            ex_out = []
            if ex:
                try:
                    for sid, gid in ex:
                        ex_out.append([str(sid), gid if isinstance(gid, str)
                                       else None])
                    ex_out.sort(key=lambda x: (x[0], x[1] or ""))
                except Exception:
                    ex_out = []
            out.append({
                "placement_id": str(w.get("placement_id") or ""),
                "domain": str(w.get("domain") or "").upper(),
                "model": str(w.get("model") or ""),
                "input_servers": ins,
                "exclude": ex_out,
            })
        return {"version": int(self._waiter_seq), "waiters": out}

    def _publish_waiter_snapshot_locked(self):
        """持 self._lock 时发布无锁快照（仅取 _pub_lock，不反向取其它锁）。"""
        snap = self._build_waiter_snapshot_locked()
        with self._pub_lock:
            self._pub_snapshot = snap
        return snap

    def published_waiter_snapshot(self):
        """无 manager._lock 的已发布快照；供中心在 _cluster_cv 内安全读取。"""
        with self._pub_lock:
            return copy.deepcopy(self._pub_snapshot)

    def waiter_snapshot(self):
        """只读返回当前未分配/未取消的放置等待者摘要 + 单调版本号。"""
        with self._lock:
            return self._build_waiter_snapshot_locked()

    def _emit_unserved(self):
        fn = self._unserved_fn
        if not callable(fn):
            return
        try:
            snap = self.waiter_snapshot()
        except Exception:
            return
        try:
            fn(snap)
        except Exception:
            logger.warning("placement unserved callback failed", exc_info=True)

    def waiting_other_domain(self, domain, server_id=None):
        """是否有其它域的 placement 正在等待（用于通知节点释放空闲缓存）。"""
        dom = str(domain or "").upper()
        with self._lock:
            for w in self._waiters.values():
                wd = str(w.get("domain") or "").upper()
                if not wd or wd == dom:
                    continue
                ins = w.get("input_servers")
                if ins is not None and server_id is not None:
                    try:
                        if server_id not in set(ins):
                            continue
                    except TypeError:
                        continue
                return True
        return False

    def renew_lease_placements(self, lease_id, epoch, expires_at):
        """租约续期时同步延长已关联 placement 有效期（长同步请求不被 TTL 强杀）。"""
        lid = str(lease_id or "")
        try:
            ep = int(epoch)
            exp = float(expires_at)
        except (TypeError, ValueError):
            return 0
        if not lid or ep < 0 or not math.isfinite(exp) or exp <= 0:
            return 0
        n = 0
        with self._lock:
            now = self._clock()
            for pid in list(self._lease_placements.get(lid) or ()):
                p = self._placements.get(pid)
                if not isinstance(p, dict):
                    continue
                if (str(p.get("lease_id") or "") != lid
                        or int(p.get("epoch") or 0) != ep):
                    continue
                if p.get("state") not in (STATE_CENTER_DISPATCHING,
                                          STATE_DOMAIN_OWNED):
                    continue
                cur = float(p.get("expires_at") or 0.0)
                new_exp = max(cur, exp, now + self._adopted_placement_ttl_s)
                if new_exp > cur:
                    p["expires_at"] = new_exp
                    n += 1
        return n

    def get_placement(self, placement_id: Any):
        claims = []
        with self._lock:
            claims = self._sweep_placements_locked(self._clock())
            p = self._placements.get(str(placement_id or ""))
        if claims:
            self._perform_release_claims(claims)
        with self._lock:
            extra = self._sweep_placements_locked(self._clock())
        if extra:
            self._perform_release_claims(extra)
        self._flush_tombstones(sync=True)
        with self._lock:
            p = self._placements.get(str(placement_id or ""))
            return self._public_placement(p) if p else None

    # ---- 公共查询/解析 ----
    def resolve_placement(self, placement_id: Any, server_id: Any = None, *,
                          allow_finished_grace_s: float = 0):
        """对象注册 resolver：接受已确认 DOMAIN_OWNED 且租约有效的 placement；
        allow_finished_grace_s>0 时额外允许已 adopt 且刚结束（FINISHED）在宽限期
        内的 placement（异步结果在响应结束后注册，§12.5 宽限后过期）。"""
        if (not isinstance(placement_id, str)
                or not PLACEMENT_ID_RE.fullmatch(placement_id)):
            return None
        claims = []
        result = None
        exc = None
        with self._lock:
            def run():
                now = self._clock()
                claims.extend(self._sweep_placements_locked(now))
                p = self._placements.get(placement_id)
                if not p:
                    return None
                # 协调者裁定：对象注册只允许已确认 DOMAIN_OWNED，不能先于 adopt；
                # 异步任务在响应结束 FINISHED 后可在有限宽限期内由同节点注册结果
                grace = float(allow_finished_grace_s or 0.0)
                if p["state"] == STATE_DOMAIN_OWNED:
                    pass
                elif (grace > 0 and p["state"] == STATE_CENTER_FINISHED
                      and p.get("adopted") is True
                      and server_id is not None
                      and p.get("server_id") == server_id):
                    fin = p.get("finished_at")
                    if fin is None:
                        fin = p.get("closed_at")
                    try:
                        fin_v = float(fin)
                    except (TypeError, ValueError):
                        return None
                    if (not math.isfinite(fin_v) or fin_v <= 0
                            or now > fin_v + grace):
                        return None
                else:
                    return None
                if not _valid_owner(p.get("owner")):
                    return None
                if self._lease_lookup_fn is not None:
                    try:
                        lease = self._lease_lookup_fn(p["lease_id"])
                    except PlacementStorageError:
                        raise
                    except PlacementError:
                        return None
                    except Exception as exc2:
                        raise PlacementStorageError(
                            "租约存储故障") from exc2
                    try:
                        self._validate_lease_locked(p, lease, now)
                    except PlacementGone:
                        return None
                return {
                    "server_id": p["server_id"],
                    "domain": p["domain"],
                    "owner": p["owner"],
                }

            try:
                if self._lease_tx_fn is not None:
                    result = self._lease_tx_fn(run)
                else:
                    result = run()
            except BaseException as err:
                exc = err
        if claims:
            self._perform_release_claims(claims)
        held = False
        try:
            held = bool(self._lock._is_owned())
        except Exception:
            held = False
        if held:
            # 调用方（对象注册 guard）仍持 manager._lock：此处同步 flush 会与
            # 后台 flush 线程形成 lock 反转；由后续正常 flush/sweep 路径持久化，
            # 不另起异步任务（避免延迟写入切换后的 DB）。
            pass
        else:
            self._flush_tombstones(sync=True)
        if exc is not None:
            raise exc
        return result

    # ---- 放置入口 ----
    async def place(self, domain, model, owner=None, *, request_id=None,
                    attempt_id=None, input_servers=None, exclude=None,
                    wait_s=None, ttl_s=900, placement_ttl_s=None):
        dom = str(domain or "").upper()
        if dom not in DOMAINS:
            raise PlacementValidationError("domain 不合法")
        if not isinstance(model, str) or not model or len(model) > 128:
            raise PlacementValidationError("model 非法")
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in model):
            raise PlacementValidationError("model 非法")
        if not _valid_owner(owner):
            raise PlacementValidationError("owner 非法")
        rid = (_validate_id(request_id, "request_id")
               if request_id is not None
               else "req_" + secrets.token_hex(12))
        aid = (_validate_id(attempt_id, "attempt_id")
               if attempt_id is not None
               else "att_" + secrets.token_hex(12))
        # ttl_s 必须为正数；小数保留有效时长且下限 1 秒，不得 int 截成 0=永不过期
        ttl_num = _strict_number(ttl_s, minimum=0.001)
        if ttl_num is None:
            raise PlacementValidationError("ttl_s 必须为正数")
        ttl = max(1, int(math.ceil(ttl_num)))
        if placement_ttl_s is None:
            pttl = float(self._placement_ttl_s)
        else:
            pttl = _strict_number(placement_ttl_s, minimum=0.001)
            if pttl is None:
                raise PlacementValidationError("placement_ttl_s 非法")
        if wait_s is None:
            try:
                wait_val = float(_call_or_value(self._queue_timeout))
            except Exception:
                raise PlacementStorageError("等待配置读取失败")
            if not math.isfinite(wait_val) or wait_val < 0:
                raise PlacementStorageError("等待配置非法")
        else:
            wait_val = _strict_number(wait_s, minimum=0)
            if wait_val is None:
                raise PlacementValidationError("wait_s 非法")
        norm_input = _norm_input_servers(input_servers)
        norm_exclude = _norm_exclude(exclude)

        loop = asyncio.get_running_loop()
        claims = []
        try:
            # 持久化防重放记录检查在专用有界线程执行，不阻塞事件循环；
            # 与进程内索引共同防止终态淘汰/重启后同 attempt 复用。任何状态
            # （含 ABORTED）均不可复用；冲突路径同样执行已有 claims sweep。
            if self._attempt_check_fn is not None:
                try:
                    conflict_state = await loop.run_in_executor(
                        self._check_executor, self._attempt_check_fn,
                        owner, rid, aid, self._clock())
                except PlacementError:
                    raise
                except Exception as exc:
                    raise PlacementStorageError(
                        "attempt 防重放记录读取失败") from exc
                if conflict_state:
                    with self._lock:
                        claims = self._sweep_placements_locked(self._clock())
                    raise PlacementAttemptConflict(
                        "request_id/attempt_id 已存在于防重放记录"
                        "（同 attempt 不可复用，重试须使用新 attempt_id）")
            with self._lock:
                if self._closed:
                    raise PlacementStorageError("放置运行时已关闭")
                try:
                    limit = int(_call_or_value(self._queue_limit))
                except Exception:
                    raise PlacementStorageError("等待配额配置读取失败")
                if limit < 1:
                    limit = 1
                claims = self._sweep_placements_locked(self._clock())
                self._check_attempt_allowed_locked(owner, rid, aid)
                if len(self._waiters) >= limit:
                    raise PlacementQuotaExceeded("中心放置等待队列已满")
                pid = self._make_unique_placement_id_locked()
                now = self._clock()
                p = self._new_placement_record_locked(
                    pid, dom, model, owner, rid, aid, now)
                self._placements[pid] = p
                self._index_placement_locked(pid, p)
                self._seq += 1
                fut = loop.create_future()
                ready = loop.create_future()
                deadline = self._mono_clock() + float(wait_val)
                w = {
                    "placement_id": pid,
                    "seq": self._seq,
                    "domain": dom,
                    "model": model,
                    "owner": owner,
                    "request_id": rid,
                    "attempt_id": aid,
                    "input_servers": norm_input,
                    "exclude": norm_exclude,
                    "ttl_s": ttl,
                    "placement_ttl_s": pttl,
                    "deadline": deadline,
                    "loop": loop,
                    "future": fut,
                    "ready": ready,
                    "wait_once": wait_val <= 0,
                    "cancelled": False,
                    "assigned": False,
                    "attempts": 0,
                }
                self._waiters[pid] = w
                self._waiter_seq += 1
                self._publish_waiter_snapshot_locked()
                from collections import deque as _deque
                dq = self._wait_by_domain.get(dom)
                if dq is None:
                    dq = _deque()
                    self._wait_by_domain[dom] = dq
                    if dom not in self._domain_order:
                        self._domain_order.append(dom)
                dq.append(w)
        finally:
            # 冲突/配额/任何异常时 sweep 产生的 claims 也必须执行或重新排队，
            # 不得让 pending claim 永久卡住。
            self._flush_tombstones(sync=False)
            if claims:
                self._schedule_release_claims(claims)
        self._schedule_pump()
        # 入队即通知优先级观察者（带版本号），避免高优先级 waiter 在 pump
        # 尚未运行时被旧快照覆盖或被低优先级抢占。
        self._emit_unserved()

        if wait_val <= 0:
            if not fut.done() and not ready.done():
                try:
                    await asyncio.wait(
                        [fut, ready], return_when=asyncio.FIRST_COMPLETED)
                except asyncio.CancelledError:
                    self._cancel_waiter(w)
                    raise
                except BaseException:
                    self._cancel_waiter(w)
                    raise
            if fut.done():
                try:
                    return fut.result()
                except BaseException:
                    self._cancel_waiter(w)
                    raise
            await self._cancel_waiter_timed_out(w)
        remaining = max(0.0, w["deadline"] - self._mono_clock())
        if remaining <= 0:
            await self._cancel_waiter_timed_out(w)
        try:
            return await asyncio.wait_for(
                asyncio.shield(fut), timeout=remaining)
        except asyncio.TimeoutError:
            await self._cancel_waiter_timed_out(w)
        except asyncio.CancelledError:
            self._cancel_waiter(w)
            raise
        except BaseException:
            self._cancel_waiter(w)
            raise

    # ---- adopt ----
    def adopt(self, payload, *, server_id):
        data = self._validate_adopt_payload(payload)
        if not isinstance(server_id, str) or not server_id:
            raise PlacementNotFound("placement 归属无效")
        claims = []
        result = None
        exc = None
        # 统一锁序：manager._lock -> _cluster_cv（由 lease_tx_fn 关闭）
        with self._lock:
            def run():
                return self._adopt_locked(data, server_id, claims)

            try:
                if self._lease_tx_fn is not None:
                    result = self._lease_tx_fn(run)
                else:
                    result = run()
            except BaseException as err:
                exc = err
        if claims:
            self._perform_release_claims(claims)
        self._flush_tombstones(sync=True)
        if exc is not None:
            raise exc
        return result

    def _adopt_locked(self, data, server_id, claims):
        now = self._clock()
        claims.extend(self._sweep_placements_locked(now))
        pid = data["placement_id"]
        p = self._placements.get(pid)
        if not p:
            raise PlacementGone("placement 不存在或已过期")
        if p["state"] in TERMINAL_STATES:
            raise PlacementGone("placement 不存在或已过期")
        if p["state"] not in (STATE_CENTER_DISPATCHING,
                              STATE_DOMAIN_OWNED):
            raise PlacementGone("placement 尚未就绪或已失效")
        if not _valid_owner(p.get("owner")):
            raise PlacementNotFound("placement 归属无效")
        if p.get("server_id") != server_id:
            raise PlacementNotFound("placement 不属于当前节点")
        lease = None
        if self._lease_lookup_fn is not None:
            try:
                lease = self._lease_lookup_fn(p["lease_id"])
            except PlacementStorageError:
                raise
            except PlacementError:
                raise
            except Exception as exc:
                raise PlacementStorageError("租约存储故障") from exc
            try:
                self._validate_lease_locked(p, lease, now)
            except PlacementGone:
                if p["state"] == STATE_CENTER_DISPATCHING:
                    p["state"] = STATE_CENTER_EXPIRED
                    p["failed_reason"] = "lease_invalid"
                    p["closed_at"] = now
                    self._queue_tombstone_locked(p)
                raise
        if (p.get("domain") != data["domain"]
                or p.get("model") != data["model"]
                or p.get("group_id") != data["group_id"]):
            raise PlacementValidationError("placement 形状不匹配")
        if (p.get("request_id") != data["request_id"]
                or p.get("attempt_id") != data["attempt_id"]):
            raise PlacementValidationError("request_id/attempt_id 不匹配")
        # adopt 请求绑定本 placement 的模型 profile 与租约卡集；租约形状校验
        # 由 _validate_lease_locked 按域级 canonical shape 完成，不要求租约
        # workers/mem 等于模型 profile。
        if (list(p.get("gpus") or []) != data["gpus"]
                or int(p.get("workers") or 0) != data["workers"]
                or int(p.get("mem_budget_mb") or 0)
                != data["mem_budget_mb"]):
            raise PlacementValidationError("placement 形状不匹配")
        # 中心 GPU 优先级/让路守卫：只拦截首次接单；已 adopt 的幂等重试必须
        # 继续放行，避免响应丢失重试被误判未接单导致租约滞留。
        if callable(self._adopt_guard_fn) and not p.get("adopted"):
            reason = self._adopt_guard_fn(p, lease)
            if reason:
                raise PlacementUnavailable(str(reason))
        # 新 adopt 引用出现：取消同租约待执行释放 claim 并清 pending
        self._cancel_pending_claims_for_lease_locked(p["lease_id"])
        if not p.get("adopted"):
            p["adopted"] = True
            p["state"] = STATE_DOMAIN_OWNED
            p["adopted_at"] = now
            p["sent"] = True
            p.setdefault("adoptions", []).append({
                "request_id": data["request_id"],
                "attempt_id": data["attempt_id"],
                "lease_id": p["lease_id"], "epoch": p["epoch"], "at": now,
            })
            self._lease_adoptions.setdefault(p["lease_id"], set()).add(pid)
            self._queue_tombstone_locked(p)
        # 已 adopt 的长同步请求：有效期按 adopted_placement_ttl_s 延长（有界可配），
        # 后续由租约续期继续延长，避免 600s 默认 TTL 被 sweep 提前过期。
        try:
            cur_exp = float(p.get("expires_at") or 0.0)
        except (TypeError, ValueError):
            cur_exp = 0.0
        p["expires_at"] = max(cur_exp, now + self._adopted_placement_ttl_s)
        epoch = p["epoch"]
        expires_at = 0.0
        if isinstance(lease, dict):
            exp = lease.get("expires_at", 0.0)
            if exp is not None:
                expires_at = float(exp or 0.0)
        # 响应返回该 placement 的模型 profile 形状（节点现有 shape_ok 兼容），
        # 租约身份/卡集来自 placement/lease；租约形状为域级 canonical shape。
        return {
            "ok": True,
            "lease_id": p["lease_id"],
            "epoch": epoch,
            "server_id": p["server_id"],
            "domain": p["domain"],
            "model": p["model"],
            "group_id": p["group_id"],
            "gpus": list(p["gpus"]),
            "workers": int(p["workers"]),
            "mem_budget_mb": int(p["mem_budget_mb"]),
            "cards": int(p.get("cards") or 0),
            "capacity": int(p.get("capacity") or 0),
            "workers_map": copy.deepcopy(p.get("workers_map") or {}),
            "lease_shape": copy.deepcopy(
                p.get("lease_shape", p.get("shape"))),
            "expires_at": expires_at,
        }

    def _validate_adopt_payload(self, payload):
        if not isinstance(payload, dict):
            raise PlacementValidationError("请求体必须是 JSON 对象")
        extra = set(payload) - ADOPT_ALLOWED_KEYS - {"server_id"}
        if extra:
            raise PlacementValidationError("请求体包含不支持的字段")
        for key in ADOPT_REQUIRED_KEYS:
            if key not in payload:
                raise PlacementValidationError(f"缺少字段: {key}")
        pid = payload.get("placement_id")
        if not isinstance(pid, str) or not PLACEMENT_ID_RE.fullmatch(pid):
            raise PlacementValidationError("placement_id 非法")
        rid = _validate_id(payload.get("request_id"), "request_id")
        aid = _validate_id(payload.get("attempt_id"), "attempt_id")
        dom_raw = payload.get("domain")
        if not isinstance(dom_raw, str):
            raise PlacementValidationError("domain 不合法")
        dom = dom_raw.strip().upper()
        if dom not in DOMAINS:
            raise PlacementValidationError("domain 不合法")
        model = payload.get("model")
        if (not isinstance(model, str) or not model or len(model) > 128
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in model)):
            raise PlacementValidationError("model 非法")
        gid = payload.get("group_id")
        if not isinstance(gid, str) or not GROUP_ID_RE.fullmatch(gid):
            raise PlacementValidationError("group_id 非法")
        gpus = _normalize_gpus(payload.get("gpus"))
        if gpus is None:
            raise PlacementValidationError("gpus 非法")
        workers = _strict_int(payload.get("workers"), minimum=0)
        if workers is None:
            raise PlacementValidationError("workers 非法")
        mem = _strict_int(payload.get("mem_budget_mb"), minimum=0)
        if mem is None:
            raise PlacementValidationError("mem_budget_mb 非法")
        return {
            "placement_id": pid, "request_id": rid, "attempt_id": aid,
            "domain": dom, "model": model, "group_id": gid,
            "gpus": gpus, "workers": workers, "mem_budget_mb": mem,
        }

    # ---- 失败/拒绝/撤销/结束 ----
    def reject_placement(self, placement_id, status_code, body):
        """仅完整 not_admitted（未接单未执行）可结束旧尝试并允许（新
        attempt_id）重试；WAITING 终态化必须取消并投递 waiter。"""
        pid = str(placement_id or "")
        claims = []
        waiting_waiter = None
        delivered_exc = None
        result = None
        with self._lock:
            now = self._clock()
            claims.extend(self._sweep_placements_locked(now))
            p = self._placements.get(pid)

            def cancel_waiting():
                nonlocal waiting_waiter, delivered_exc
                w = self._waiters.get(pid)
                if w is not None:
                    w["cancelled"] = True
                    self._remove_waiter_locked(w)
                    waiting_waiter = w
                    delivered_exc = PlacementGone("placement 已结束")

            if not p:
                result = {"accepted": False, "retryable": False,
                          "released": False, "reason": "missing"}
            elif not is_not_admitted_rejection(status_code, body, pid):
                if p["state"] in (STATE_CENTER_WAITING,
                                  STATE_CENTER_DISPATCHING):
                    if p["state"] == STATE_CENTER_WAITING:
                        cancel_waiting()
                    p["state"] = STATE_CENTER_FAILED
                    p["failed_reason"] = "unconfirmed_failure"
                    p["closed_at"] = now
                    p["sent"] = True  # 已收到响应，结果不明不可安全按请求释放
                    self._queue_tombstone_locked(p)
                result = {
                    "accepted": False, "retryable": False,
                    "released": False,
                    "uncertain": p["state"] == STATE_CENTER_FAILED,
                    "placement": self._public_placement(p),
                }
            elif p["state"] == STATE_DOMAIN_OWNED:
                result = {"accepted": True, "retryable": False,
                          "released": False, "reason": "domain_owned",
                          "placement": self._public_placement(p)}
            elif p["state"] == STATE_CENTER_ABORTED:
                result = {"accepted": True, "retryable": True,
                          "released": bool(p.get("reservation_released")),
                          "placement": self._public_placement(p)}
            elif p["state"] in TERMINAL_STATES:
                result = {"accepted": True, "retryable": False,
                          "released": bool(p.get("reservation_released")),
                          "reason": "ended",
                          "placement": self._public_placement(p)}
            elif p["state"] == STATE_CENTER_WAITING:
                # WAITING 未派发即收到有效未接单/拒绝：结束旧尝试并取消
                # waiter，避免 pump 之后又把终态/等待对象提交。
                cancel_waiting()
                p["state"] = STATE_CENTER_ABORTED
                p["failed_reason"] = "not_admitted"
                p["closed_at"] = now
                self._queue_tombstone_locked(p)
                result = {"accepted": True, "retryable": True,
                          "released": False,
                          "placement": self._public_placement(p)}
            elif p["state"] != STATE_CENTER_DISPATCHING:
                result = {"accepted": True, "retryable": False,
                          "released": False, "reason": "not_dispatching",
                          "placement": self._public_placement(p)}
            else:
                p["state"] = STATE_CENTER_ABORTED
                p["failed_reason"] = "not_admitted"
                p["closed_at"] = now
                p["sent"] = True
                self._queue_tombstone_locked(p)
                claim = self._claim_release_locked(p)
                if claim:
                    claims.append(claim)
                self._claim_shared_lease_claims_locked(
                    p.get("lease_id"), claims)
                result = {"accepted": True, "retryable": True,
                          "released": bool(p.get("reservation_released")),
                          "placement": self._public_placement(p)}
        if waiting_waiter is not None:
            self._deliver_waiter(waiting_waiter, exc=delivered_exc)
        outcomes = (self._perform_release_claims(claims)
                    if claims else {})
        with self._lock:
            p2 = self._placements.get(pid)
            if result.get("accepted") and "placement" in result and p2:
                result["released"] = bool(p2.get("reservation_released"))
                if pid in outcomes:
                    result["released"] = bool(outcomes[pid])
                result["placement"] = self._public_placement(p2)
        self._flush_tombstones(sync=True)
        self._emit_unserved()
        self._schedule_pump()
        return result

    def mark_sent(self, placement_id):
        """标记尝试已向节点发送；保留粘性 sent，后续不得覆盖为未发送。"""
        with self._lock:
            p = self._placements.get(str(placement_id or ""))
            if not p:
                return None
            if p["state"] in (STATE_CENTER_DISPATCHING,
                              STATE_DOMAIN_OWNED):
                p["sent"] = True
            return self._public_placement(p)

    def abort_placement(self, placement_id, *, sent=None):
        """结束尝试：仅未发送且未 adopt 的主动撤销可重试；已发送/已 adopt
        /结束态均不可重试，且复用组/已 adopt/已发送绝不按请求释放。"""
        pid = str(placement_id or "")
        claims = []
        waiting_waiter = None
        delivered_exc = None
        result = None
        with self._lock:
            now = self._clock()
            claims.extend(self._sweep_placements_locked(now))
            p = self._placements.get(pid)
            if not p:
                result = {"closed": False, "released": False,
                          "retryable": False, "reason": "missing"}
            elif p["state"] == STATE_DOMAIN_OWNED:
                result = {"closed": False, "released": False,
                          "retryable": False, "reason": "domain_owned",
                          "placement": self._public_placement(p)}
            elif p["state"] in TERMINAL_STATES:
                claim = self._claim_release_locked(p)
                if claim:
                    claims.append(claim)
                self._claim_shared_lease_claims_locked(
                    p.get("lease_id"), claims)
                result = {
                    "closed": True,
                    "released": bool(p.get("reservation_released")),
                    "retryable": p["state"] == STATE_CENTER_ABORTED,
                    "reason": p["state"],
                    "placement": self._public_placement(p),
                }
            elif p["state"] == STATE_CENTER_WAITING:
                w = self._waiters.get(pid)
                if w is not None:
                    w["cancelled"] = True
                    self._remove_waiter_locked(w)
                    waiting_waiter = w
                    delivered_exc = PlacementGone("placement 已撤销")
                p["state"] = STATE_CENTER_ABORTED
                p["failed_reason"] = "aborted"
                p["closed_at"] = now
                self._queue_tombstone_locked(p)
                result = {"closed": True, "released": False,
                          "retryable": True,
                          "placement": self._public_placement(p)}
            elif p["state"] != STATE_CENTER_DISPATCHING:
                result = {"closed": False, "released": False,
                          "retryable": False, "reason": "invalid_state",
                          "placement": self._public_placement(p)}
            else:
                # sent 有效值必须为粘性 p.sent OR 入参
                sticky_sent = bool(p.get("sent")) or bool(sent)
                if sticky_sent:
                    p["sent"] = True
                    p["state"] = STATE_CENTER_FAILED
                    p["failed_reason"] = "uncertain"
                    p["closed_at"] = now
                    self._queue_tombstone_locked(p)
                    result = {"closed": True, "released": False,
                              "retryable": False, "uncertain": True,
                              "placement": self._public_placement(p)}
                else:
                    p["state"] = STATE_CENTER_ABORTED
                    p["failed_reason"] = "aborted"
                    p["closed_at"] = now
                    self._queue_tombstone_locked(p)
                    claim = self._claim_release_locked(p)
                    if claim:
                        claims.append(claim)
                    self._claim_shared_lease_claims_locked(
                        p.get("lease_id"), claims)
                    result = {"closed": True,
                              "released": bool(
                                  p.get("reservation_released")),
                              "retryable": True,
                              "placement": self._public_placement(p)}
        if waiting_waiter is not None:
            self._deliver_waiter(waiting_waiter, exc=delivered_exc)
        outcomes = (self._perform_release_claims(claims)
                    if claims else {})
        with self._lock:
            p2 = self._placements.get(pid)
            if result.get("closed") and "placement" in result and p2:
                if pid in outcomes:
                    result["released"] = bool(outcomes[pid])
                result["retryable"] = p2["state"] == STATE_CENTER_ABORTED
                result["placement"] = self._public_placement(p2)
        self._flush_tombstones(sync=True)
        self._emit_unserved()
        self._schedule_pump()
        return result

    def finish_placement(self, placement_id):
        """响应结束：placement 进入 FINISHED 终态并立即 claim/调度安全新组
        回收；WAITING 的 waiter 必须取消并投递；p 不存在也 finally 处理
        sweep claims 与 tombstone flush。"""
        pid = str(placement_id or "")
        claims = []
        p_result = None
        waiting_waiter = None
        delivered_exc = None
        try:
            with self._lock:
                now = self._clock()
                claims.extend(self._sweep_placements_locked(now))
                p = self._placements.get(pid)
                if p is not None:
                    if p["state"] == STATE_CENTER_WAITING:
                        w = self._waiters.get(pid)
                        if w is not None:
                            w["cancelled"] = True
                            self._remove_waiter_locked(w)
                            waiting_waiter = w
                            delivered_exc = PlacementGone("placement 已结束")
                    if p["state"] not in TERMINAL_STATES:
                        p["state"] = STATE_CENTER_FINISHED
                        p["failed_reason"] = "finished"
                        p["finished_at"] = now
                        p["closed_at"] = now
                        self._queue_tombstone_locked(p)
                    claim = self._claim_release_locked(p)
                    if claim and claim not in claims:
                        claims.append(claim)
                    self._claim_shared_lease_claims_locked(
                        p.get("lease_id"), claims)
                    p_result = p
        finally:
            if waiting_waiter is not None:
                self._deliver_waiter(waiting_waiter, exc=delivered_exc)
            if claims:
                self._perform_release_claims(claims)
            self._flush_tombstones(sync=True)
        with self._lock:
            p = self._placements.get(pid)
            if p is not None:
                p_result = p
            result = self._public_placement(p_result) if p_result else None
        # 结束态释放了该 placement 的组占用；唤醒等待中的放置请求重新评估容量
        self._emit_unserved()
        self._schedule_pump()
        return result

    close_placement = finish_placement

    # ---- 租约释放通知/清理 ----
    def on_lease_released(self, lease_id):
        """app 确认租约已整组 released 后清理引用/形状缓存并唤醒等待者。"""
        lid = str(lease_id or "")
        if not lid:
            return
        with self._lock:
            self._lease_placements.pop(lid, None)
            self._lease_adoptions.pop(lid, None)
        self._run_lease_cleanup(lid)
        self._schedule_pump()

    # ---- 唤醒/调度 ----
    def notify(self):
        """非阻塞唤醒：仅短临界区更新调度标志，回调在专用线程执行。"""
        self._schedule_pump()

    def _schedule_pump(self):
        with self._lock:
            if self._closed:
                return
            if self._pump_running:
                self._pump_pending = True
                return
            if self._pump_queued:
                return
            self._pump_queued = True
        try:
            self._executor.submit(self._pump_worker)
        except RuntimeError:
            with self._lock:
                self._pump_queued = False
                self._pump_running = False

    def _pump_worker(self):
        with self._lock:
            if self._closed:
                self._pump_queued = False
                self._pump_running = False
                return
            self._pump_running = True
            self._pump_queued = False
        try:
            while True:
                with self._lock:
                    self._pump_pending = False
                progress = self._pump_pass()
                self._flush_tombstones(sync=True)
                with self._lock:
                    if self._pump_pending:
                        continue
                    if progress and self._waiters and not self._closed:
                        continue
                    # 清 running 与检查 pending 必须在同一持锁块内，避免丢唤醒
                    self._pump_running = False
                    return
        except BaseException:
            with self._lock:
                self._pump_running = False
                self._pump_queued = False
                self._pump_pending = False
            raise

    def _pump_pass(self):
        with self._lock:
            pending_orphans = list(self._orphan_releases.items())
        mono_now = self._mono_clock()
        for lid, rec in pending_orphans:
            if self._closed:
                break
            next_at = rec.get("next_at")
            if next_at is not None and mono_now < float(next_at):
                continue
            self._handle_orphan_release(
                lid, rec.get("epoch"), rec.get("expected"))
        with self._lock:
            now = self._clock()
            claims = self._sweep_placements_locked(now)
            domains = self._fair_domain_order_locked()
            lists = {d: list(self._wait_by_domain.get(d, ()))
                     for d in domains}
            order = []
            if lists:
                maxlen = max(len(v) for v in lists.values())
                for k in range(maxlen):
                    for d in domains:
                        lst = lists[d]
                        if k < len(lst):
                            order.append(lst[k])
        if claims:
            self._perform_release_claims(claims, notify=False)
        progress = False
        for w in order:
            if self._closed:
                break
            pid = w["placement_id"]
            with self._lock:
                cur = self._waiters.get(pid)
                if cur is not w or w.get("cancelled") or w.get("assigned"):
                    continue
                mono = self._mono_clock()
                if (w["deadline"] <= mono
                        and int(w.get("attempts") or 0) > 0):
                    continue
                w["attempts"] = int(w.get("attempts") or 0) + 1
                dom = w["domain"]
                model = w["model"]
                input_servers = w["input_servers"]
                exclude = w["exclude"]
                ttl = w["ttl_s"]
            try:
                cands = self._candidates_fn(
                    dom, model, input_servers, self._clock())
            except PlacementError as exc:
                self._fail_waiter(w, exc)
                progress = True
                continue
            except Exception:
                self._fail_waiter(
                    w, PlacementStorageError("放置候选读取失败"))
                progress = True
                continue
            if not isinstance(cands, (list, tuple)):
                cands = []
            placed = False
            for cand in cands:
                if self._closed:
                    break
                if not isinstance(cand, dict):
                    continue
                sid = cand.get("server_id")
                gid = cand.get("group_id")
                if not isinstance(sid, str) or not sid:
                    continue
                if not isinstance(gid, str) or not gid:
                    continue
                if _excluded(exclude, sid, gid):
                    continue
                try:
                    result = self._acquire_fn(cand, ttl)
                except PlacementError as exc:
                    self._fail_waiter(w, exc)
                    progress = True
                    placed = True
                    break
                except Exception:
                    self._fail_waiter(
                        w, PlacementStorageError("租约授予失败"))
                    progress = True
                    placed = True
                    break
                if result is None:
                    continue
                orphan = None
                commit_exc = None
                stale = False
                deliver = None
                with self._lock:
                    cur = self._waiters.get(pid)
                    p = self._placements.get(pid)
                    if (cur is not w or w.get("cancelled")
                            or w.get("assigned") or p is None):
                        if (isinstance(result, dict)
                                and result.get("created_new") is True):
                            orphan = self._orphan_from_result(
                                cand, result, "waiter_cancelled")
                    else:
                        try:
                            p = self._commit_placement_locked(
                                w, cand, result)
                        except _StaleLease:
                            stale = True
                            if (isinstance(result, dict)
                                    and result.get("created_new") is True):
                                orphan = self._orphan_from_result(
                                    cand, result, "commit_stale")
                        except PlacementError as exc:
                            commit_exc = exc
                            if (isinstance(result, dict)
                                    and result.get("created_new") is True):
                                orphan = self._orphan_from_result(
                                    cand, result, "commit_failed")
                        else:
                            self._remove_waiter_locked(w)
                            w["assigned"] = True
                            self._last_served_domain = dom
                            deliver = self._public_placement(p)
                if orphan is not None:
                    self._handle_orphan_release(
                        orphan[0], orphan[1], orphan[2])
                if commit_exc is not None:
                    self._fail_waiter(w, commit_exc)
                    progress = True
                    placed = True
                    break
                if stale:
                    continue
                if deliver is not None:
                    key = (deliver.get("owner"), deliver.get("request_id"),
                           deliver.get("attempt_id"))
                    failed_keys = self._flush_tombstones(sync=True)
                    if key in failed_keys:
                        # 首次 DISPATCHING 防重放 tombstone 写失败：不得静默
                        # 成功投递；取消该 placement、安全回收新组并返回
                        # 对应错误（配额满 429 / 其它存储失败 503）。
                        quota_failed = False
                        with self._lock:
                            quota_failed = isinstance(
                                self._flush_errors.get(key),
                                PlacementQuotaExceeded)
                        claim = None
                        with self._lock:
                            p_del = self._placements.get(
                                deliver["placement_id"])
                            if (p_del is not None
                                    and p_del["state"]
                                    == STATE_CENTER_DISPATCHING
                                    and not p_del.get("adopted")
                                    and not p_del.get("sent")):
                                p_del["state"] = STATE_CENTER_ABORTED
                                p_del["failed_reason"] = (
                                    "tombstone_quota_exceeded"
                                    if quota_failed
                                    else "tombstone_store_failed")
                                p_del["closed_at"] = self._clock()
                                self._queue_tombstone_locked(p_del)
                                claim = self._claim_release_locked(p_del)
                        if claim is not None:
                            self._perform_release_claims([claim])
                        self._flush_tombstones(sync=False)
                        fail_exc = (
                            PlacementQuotaExceeded(
                                "placement 防重放记录配额已满")
                            if quota_failed else PlacementStorageError(
                                "attempt 防重放记录写入失败"))
                        self._deliver_waiter(w, exc=fail_exc)
                        progress = True
                        placed = True
                        break
                    self._deliver_waiter(w, result=deliver)
                    progress = True
                    placed = True
                    break
            if not placed:
                with self._lock:
                    still = (self._waiters.get(pid) is w
                             and not w.get("cancelled"))
                if still and w.get("wait_once"):
                    self._signal_waiter_ready(w)
        self._emit_unserved()
        return progress

    def _fair_domain_order_locked(self):
        domains = [d for d in self._domain_order
                   if self._wait_by_domain.get(d)]
        if not domains:
            return []
        last = self._last_served_domain
        if last in domains:
            idx = domains.index(last)
            return domains[idx + 1:] + domains[:idx + 1]
        return domains

    # ---- 等待/投递/取消 ----
    def _remove_waiter_locked(self, w):
        if w is None:
            return
        pid = w.get("placement_id")
        if self._waiters.get(pid) is w:
            self._waiters.pop(pid, None)
            self._waiter_seq += 1
            self._publish_waiter_snapshot_locked()
        dom = w.get("domain")
        dq = self._wait_by_domain.get(dom)
        if dq is not None:
            try:
                dq.remove(w)
            except ValueError:
                pass
            if not dq:
                self._wait_by_domain.pop(dom, None)
                try:
                    self._domain_order.remove(dom)
                except ValueError:
                    pass

    def _cancel_waiter(self, w, timed_out=False, *, defer_flush=False):
        claims = []
        queued_tombstone = False
        with self._lock:
            w["cancelled"] = True
            w["abandoned"] = True
            self._remove_waiter_locked(w)
            pid = w.get("placement_id")
            p = self._placements.get(pid) if pid else None
            if p is not None and not (p["state"] in TERMINAL_STATES):
                if p["state"] == STATE_CENTER_WAITING:
                    p["state"] = STATE_CENTER_ABORTED
                    p["failed_reason"] = (
                        "timeout" if timed_out else "cancelled")
                    p["closed_at"] = self._clock()
                    self._queue_tombstone_locked(p)
                    queued_tombstone = True
                elif (p["state"] == STATE_CENTER_DISPATCHING
                      and not p.get("adopted") and not p.get("sent")):
                    p["state"] = STATE_CENTER_ABORTED
                    p["failed_reason"] = (
                        "timeout" if timed_out else "cancelled")
                    p["closed_at"] = self._clock()
                    self._queue_tombstone_locked(p)
                    queued_tombstone = True
                    claim = self._claim_release_locked(p)
                    if claim:
                        claims.append(claim)
                    self._claim_shared_lease_claims_locked(
                        p.get("lease_id"), claims)
        if claims:
            self._schedule_release_claims(claims)
        self._emit_unserved()
        if defer_flush and queued_tombstone:
            # 异步超时路径由调用方在 raise 前 await 专用执行器完成持久化
            return True
        # 取消分支/无新 tombstone：走专用有界执行器后台 flush，绝不阻塞
        # 事件循环；超时/取消转 ABORTED 仍是已使用 attempt，不得跳过持久化。
        self._flush_tombstones(sync=False)
        return queued_tombstone

    async def _cancel_waiter_timed_out(self, w):
        """超时路径：内存清理后异步有界等待 tombstone 持久化再返回；
        持久化失败/超时/执行器关闭映射 503 而非假成功 504，pending 记录
        保留重试且同 key 在内存中继续拒绝复用；期间不阻塞事件循环。"""
        queued = self._cancel_waiter(w, timed_out=True, defer_flush=True)
        if queued and self._attempt_put_fn is not None:
            key = (w.get("owner"), w.get("request_id"),
                   w.get("attempt_id"))
            failed = await self._flush_tombstones_async()
            with self._lock:
                still_pending = key in self._pending_tombstones
            if key in (failed or set()) or still_pending:
                raise PlacementStorageError(
                    "超时 attempt 防重放记录持久化失败（pending 已保留）")
        raise PlacementTimeout("等待放置超时")

    def _fail_waiter(self, w, exc):
        pid = w["placement_id"]
        with self._lock:
            cur = self._waiters.get(pid)
            if cur is not w:
                return
            self._remove_waiter_locked(w)
            p = self._placements.get(pid)
            if p is not None and p["state"] == STATE_CENTER_WAITING:
                p["state"] = STATE_CENTER_FAILED
                p["failed_reason"] = "storage_error"
                p["closed_at"] = self._clock()
                self._queue_tombstone_locked(p)
        self._flush_tombstones(sync=True)
        self._deliver_waiter(w, exc=exc)
        self._emit_unserved()

    def _deliver_waiter(self, w, result=None, exc=None):
        loop = w.get("loop")
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._deliver_now(w, result, exc)
            return
        if loop is None or loop.is_closed():
            self._deliver_now(w, result, exc)
            return
        try:
            loop.call_soon_threadsafe(self._deliver_now, w, result, exc)
        except RuntimeError:
            self._deliver_now(w, result, exc)

    def _deliver_now(self, w, result=None, exc=None):
        claims = []
        with self._lock:
            fut = w.get("future")
            if w.get("cancelled"):
                pid = w.get("placement_id")
                p = self._placements.get(pid) if pid else None
                if (p is not None
                        and p["state"] == STATE_CENTER_DISPATCHING
                        and not p.get("adopted") and not p.get("sent")):
                    p["state"] = STATE_CENTER_ABORTED
                    p["failed_reason"] = "cancelled"
                    p["closed_at"] = self._clock()
                    self._queue_tombstone_locked(p)
                    claim = self._claim_release_locked(p)
                    if claim:
                        claims.append(claim)
                    self._claim_shared_lease_claims_locked(
                        p.get("lease_id"), claims)
                elif (fut is not None and not fut.done()
                      and exc is not None and not w.get("abandoned")):
                    # 外部 finish/reject/abort 取消 WAITING waiter 时必须投递
                    # 异常，不能只置 cancelled 导致 await 方悬挂到超时。
                    try:
                        fut.set_exception(exc)
                    except Exception:
                        pass
            else:
                if fut is not None and not fut.done():
                    if exc is not None:
                        fut.set_exception(exc)
                    else:
                        fut.set_result(result)
        if claims:
            self._schedule_release_claims(claims)
        self._flush_tombstones(sync=False)

    def _signal_waiter_ready(self, w):
        ready = w.get("ready")
        loop = w.get("loop")
        if ready is None:
            return

        def set_ready():
            if not ready.done():
                ready.set_result(None)

        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            set_ready()
            return
        if loop is None or loop.is_closed():
            try:
                set_ready()
            except Exception:
                pass
            return
        try:
            loop.call_soon_threadsafe(set_ready)
        except RuntimeError:
            pass

    # ---- 状态/索引 ----
    def _new_placement_record_locked(self, pid, domain, model, owner,
                                     request_id, attempt_id, now):
        return {
            "placement_id": pid,
            "request_id": request_id,
            "attempt_id": attempt_id,
            "owner": owner,
            "domain": domain,
            "model": model,
            "state": STATE_CENTER_WAITING,
            "created_at": now,
            "dispatched_at": None,
            "expires_at": 0.0,
            "server_id": None,
            "group_id": None,
            "gpus": [],
            "workers": 0,
            "mem_budget_mb": 0,
            "cards": 0,
            "capacity": 0,
            "workers_map": {},
            "shape": None,
            "lease_shape": None,
            "lease_id": None,
            "epoch": None,
            "created_new_group": False,
            "sent": False,
            "adopted": False,
            "adopted_at": None,
            "adoptions": [],
            "failed_reason": "",
            "closed_at": None,
            "finished_at": None,
            "reservation_release_pending": False,
            "reservation_released": False,
            "release_error": False,
            "attempt_persisted": False,
            "tombstone_seq": 0,
            "tombstone_durable_seq": 0,
            "tombstone_durable_state": "",
        }

    def _index_placement_locked(self, pid, p):
        owner = p.get("owner")
        self._attempt_index[
            (owner, p["request_id"], p["attempt_id"])] = pid
        self._request_index.setdefault(
            (owner, p["request_id"]), set()).add(pid)

    def _unlink_placement_index_locked(self, pid, p):
        if not p:
            return
        owner = p.get("owner")
        key = (owner, p.get("request_id"), p.get("attempt_id"))
        if self._attempt_index.get(key) == pid:
            self._attempt_index.pop(key, None)
        req_key = (owner, p.get("request_id"))
        req = self._request_index.get(req_key)
        if req:
            req.discard(pid)
            if not req:
                self._request_index.pop(req_key, None)

    def _check_attempt_allowed_locked(self, owner, request_id, attempt_id):
        """0.40.13：仅对内存中仍在执行/等待中的 placement 去重；已终态记录
        不阻断后续同 ID 请求（不再持久化防重放历史、不设累计配额）。"""
        key = (owner, request_id, attempt_id)
        # 兼容 PlacementManager 可选持久化回调（生产构造时为 None，不启用）。
        if key in self._pending_tombstones:
            raise PlacementAttemptConflict(
                "同一 request/attempt 的防重放记录正在持久化，禁止复用")
        pid = self._attempt_index.get(key)
        if pid:
            p = self._placements.get(pid)
            if p is None:
                self._attempt_index.pop(key, None)
            elif p["state"] not in TERMINAL_STATES:
                raise PlacementAttemptConflict(
                    "同一 request/attempt 正在执行或等待中，不能重复放置")
        req_key = (owner, request_id)
        for other in list(self._request_index.get(req_key, set())):
            if other == pid:
                continue
            p = self._placements.get(other)
            if p is None:
                self._request_index.get(req_key, set()).discard(other)
                continue
            if p["state"] not in TERMINAL_STATES:
                raise PlacementAttemptConflict(
                    "同一 request 存在正在执行或等待中的尝试")

    @staticmethod
    def _is_retryable(p) -> bool:
        return bool(p and p.get("state") == STATE_CENTER_ABORTED)

    @staticmethod
    def _public_placement(p):
        if not isinstance(p, dict):
            return None
        state = p.get("state")
        out = {
            "placement_id": p.get("placement_id"),
            "request_id": p.get("request_id"),
            "attempt_id": p.get("attempt_id"),
            "owner": p.get("owner"),
            "domain": p.get("domain"),
            "model": p.get("model"),
            "state": state,
            "created_at": p.get("created_at"),
            "dispatched_at": p.get("dispatched_at"),
            "expires_at": p.get("expires_at"),
            "server_id": p.get("server_id"),
            "group_id": p.get("group_id"),
            "gpus": list(p.get("gpus") or []),
            "workers": p.get("workers"),
            "mem_budget_mb": p.get("mem_budget_mb"),
            "cards": p.get("cards"),
            "capacity": p.get("capacity"),
            "workers_map": copy.deepcopy(p.get("workers_map") or {}),
            "shape": copy.deepcopy(
                p.get("lease_shape", p.get("shape"))),
            "lease_shape": copy.deepcopy(
                p.get("lease_shape", p.get("shape"))),
            "lease_id": p.get("lease_id"),
            "epoch": p.get("epoch"),
            "created_new_group": p.get("created_new_group"),
            "sent": bool(p.get("sent")),
            "adopted": bool(p.get("adopted")),
            "adopted_at": p.get("adopted_at"),
            "failed_reason": p.get("failed_reason"),
            "closed_at": p.get("closed_at"),
            "finished_at": p.get("finished_at"),
            "reservation_released": bool(p.get("reservation_released")),
            "reservation_release_pending": bool(
                p.get("reservation_release_pending")),
            # 由显式 state 派生的兼容字段，避免多布尔交叉矛盾
            "retryable": state == STATE_CENTER_ABORTED,
            "revoked": state in (STATE_CENTER_ABORTED,
                                 STATE_CENTER_FAILED),
            "closed": state in TERMINAL_STATES,
            "expired": state == STATE_CENTER_EXPIRED,
            "uncertain": (state == STATE_CENTER_FAILED and
                          p.get("failed_reason") in (
                              "uncertain", "unconfirmed_failure",
                              "storage_error")),
        }
        return out

    # ---- 清扫/回收归属 ----
    def _sweep_placements_locked(self, now):
        cutoff = float(now)
        claims = []
        for p in list(self._placements.values()):
            if p["state"] in (STATE_CENTER_DISPATCHING, STATE_DOMAIN_OWNED):
                exp = p.get("expires_at") or 0.0
                if exp and float(exp) <= cutoff:
                    p["state"] = STATE_CENTER_EXPIRED
                    p["failed_reason"] = "expired"
                    if not p.get("closed_at"):
                        p["closed_at"] = cutoff
                    self._queue_tombstone_locked(p)
            if p["state"] in TERMINAL_STATES:
                claim = self._claim_release_locked(p)
                if claim:
                    claims.append(claim)
        retention = max(_TERMINAL_RETENTION_S,
                        float(self._placement_ttl_s) * 2.0)
        tts_retention = max(retention, _TTS_FINISHED_RETENTION_S)
        terminal = []
        for pid, p in list(self._placements.items()):
            if p["state"] not in TERMINAL_STATES:
                continue
            if p.get("reservation_release_pending"):
                # 释放 claim 执行中不得淘汰记录（否则无法复验/完成回收）
                continue
            # 淘汰前必须确认当前终态的防重放 tombstone 已 durable 写入；
            # 未写成功则保留内存展示记录/索引继续阻断，等待 dirty flush 重试。
            if self._attempt_put_fn is not None:
                key = (p.get("owner"), p.get("request_id"),
                       p.get("attempt_id"))
                pending_rec = self._pending_tombstones.get(key)
                if p.get("tombstone_durable_state") != p["state"]:
                    if not (pending_rec is not None
                            and pending_rec.get("state") == p["state"]):
                        self._queue_tombstone_locked(p, force=True)
                    continue
                if int(p.get("tombstone_durable_seq") or 0) \
                        < int(p.get("tombstone_seq") or 0):
                    continue
            ts = (p.get("closed_at") or p.get("finished_at")
                  or p.get("expires_at") or p.get("created_at") or 0.0)
            ret = retention
            if (p.get("domain") == "TTS"
                    and p.get("state") == STATE_CENTER_FINISHED):
                ret = tts_retention
            if cutoff - float(ts or 0.0) > ret:
                self._queue_tombstone_locked(p, force=True)
                self._placements.pop(pid, None)
                self._unlink_placement_index_locked(pid, p)
                continue
            terminal.append((float(ts or 0.0), pid))
        if len(terminal) > _MAX_TERMINAL_PLACEMENTS:
            terminal.sort()
            for _ts, pid in terminal[:-_MAX_TERMINAL_PLACEMENTS]:
                p = self._placements.pop(pid, None)
                if p:
                    self._queue_tombstone_locked(p, force=True)
                    self._unlink_placement_index_locked(pid, p)
        return claims

    def _clear_pending_claim_locked(self, p):
        if not isinstance(p, dict):
            return
        pid = p.get("placement_id")
        lid = p.get("lease_id")
        p["reservation_release_pending"] = False
        if lid:
            bucket = self._pending_release_leases.get(lid)
            if bucket is not None:
                bucket.discard(pid)
                if not bucket:
                    self._pending_release_leases.pop(lid, None)
        key = (p.get("server_id"), p.get("domain"), p.get("group_id"))
        bucket = self._pending_release_groups.get(key)
        if bucket is not None:
            bucket.discard(pid)
            if not bucket:
                self._pending_release_groups.pop(key, None)

    def _cancel_pending_claims_for_lease_locked(self, lease_id):
        if not lease_id:
            return
        pids = list(self._pending_release_leases.get(lease_id, ()))
        for pid in pids:
            p = self._placements.get(pid)
            if p is not None:
                self._clear_pending_claim_locked(p)
            else:
                bucket = self._pending_release_leases.get(lease_id)
                if bucket is not None:
                    bucket.discard(pid)
                    if not bucket:
                        self._pending_release_leases.pop(lease_id, None)
        if lease_id in self._pending_release_leases:
            self._pending_release_leases.pop(lease_id, None)

    @staticmethod
    def _ref_safe_terminal_locked(p):
        """终态 placement 是否可安全从租约引用集合清理：未 adopt，且未发送
        或明确 not_admitted（确认未执行）。活跃/已 adopt/发送结果不明引用保留。"""
        if not isinstance(p, dict):
            return True
        if p.get("state") not in TERMINAL_STATES:
            return False
        if p.get("adopted") is True:
            return False
        if p.get("sent") and p.get("failed_reason") != "not_admitted":
            return False
        return True

    def _prune_lease_refs_locked(self, lease_id):
        """清理 lease 引用集合中已终态且未 adopt/未发送（或 not_admitted）
        的 placement，避免共享域级租约被已结束引用永久占用；活跃引用与
        已 adopt/结果不明引用保留，不会提前释放租约。"""
        lid = str(lease_id or "")
        if not lid:
            return False
        bucket = self._lease_placements.get(lid)
        if not bucket:
            return False
        removed = False
        for pid in list(bucket):
            p = self._placements.get(pid)
            if self._ref_safe_terminal_locked(p):
                bucket.discard(pid)
                removed = True
        if not bucket:
            self._lease_placements.pop(lid, None)
        return removed

    def _claim_shared_lease_claims_locked(self, lease_id, claims):
        """共享域级租约任一引用终态后清理可回收引用，并复评同租约所有终态
        新组创建者；仍有活跃/已 adopt 引用时 claim 会被拒绝。"""
        lid = str(lease_id or "")
        if not lid:
            return
        self._prune_lease_refs_locked(lid)
        for other in list(self._placements.values()):
            if not isinstance(other, dict):
                continue
            if other.get("lease_id") != lid:
                continue
            if other.get("created_new_group") is not True:
                continue
            if other.get("state") not in TERMINAL_STATES:
                continue
            if (other.get("reservation_release_pending")
                    or other.get("reservation_released")):
                continue
            claim = self._claim_release_locked(other)
            if claim is not None and claim not in claims:
                claims.append(claim)

    def _claim_release_locked(self, p):
        """决定是否可撤销新组预留（锁内发布 pending claim；最终释放前必须
        在 manager._lock -> _cluster_cv 复验全部引用/adopt/epoch/active）。"""
        if p.get("reservation_release_pending") or p.get(
                "reservation_released"):
            return None
        if not p.get("created_new_group") or p.get("adopted"):
            return None
        if p["state"] not in TERMINAL_STATES:
            return None
        # 已发送结果不明绝不释放；仅明确 not_admitted 例外（设计 §7.3）
        if p.get("sent") and p.get("failed_reason") != "not_admitted":
            return None
        lease_id = p.get("lease_id")
        epoch = p.get("epoch")
        if not lease_id or epoch is None:
            return None
        self._prune_lease_refs_locked(lease_id)
        refs = self._lease_placements.get(lease_id, set())
        if refs - {p["placement_id"]}:
            return None
        if self._lease_adoptions.get(lease_id):
            return None
        if self._release_fn is None:
            return None
        p["reservation_release_pending"] = True
        pid = p["placement_id"]
        self._pending_release_leases.setdefault(lease_id, set()).add(pid)
        key = (p.get("server_id"), p.get("domain"), p.get("group_id"))
        self._pending_release_groups.setdefault(key, set()).add(pid)
        return (pid, lease_id, int(epoch))

    def _perform_release_claims(self, claims, notify=True):
        """最终释放：manager._lock -> lease_tx(_cluster_cv) 同一临界区复验
        pending/终态/引用/adopt/epoch/lease 状态；自动回收（含 finish/abort/
        reject/取消/sweep）仅允许 active 租约。unknown 只能经既有显式节点/
        管理员确认释放，不凭进程内 sent/adopted 推断。"""
        outcomes = {}
        released_any = False
        cleanup_leases = []
        for pid, lease_id, epoch in claims:
            ok = False
            p_ref = None
            with self._lock:
                try:
                    def inner():
                        nonlocal ok, p_ref
                        p = self._placements.get(pid)
                        if p is None:
                            self._cancel_pending_claims_for_lease_locked(
                                lease_id)
                            return
                        p_ref = p
                        if not p.get("reservation_release_pending"):
                            return
                        if (p["state"] not in TERMINAL_STATES
                                or not p.get("created_new_group")
                                or p.get("adopted")
                                or (p.get("sent")
                                    and p.get("failed_reason")
                                    != "not_admitted")
                                or p.get("lease_id") != lease_id
                                or p.get("epoch") != int(epoch)):
                            self._clear_pending_claim_locked(p)
                            return
                        self._prune_lease_refs_locked(lease_id)
                        refs = self._lease_placements.get(lease_id, set())
                        if refs - {pid} or self._lease_adoptions.get(
                                lease_id):
                            self._clear_pending_claim_locked(p)
                            return
                        p_shape = _placement_lease_shape(p)
                        p_gpus = _normalize_gpus(p.get("gpus"))
                        # lookup 缺失/canonical shape 缺失或不等一律 fail-closed，拒绝释放
                        if (self._lease_lookup_fn is None or p_shape is None
                                or p_gpus != p_shape["gpus"]):
                            self._clear_pending_claim_locked(p)
                            return
                        try:
                            lease = self._lease_lookup_fn(lease_id)
                        except Exception:
                            self._clear_pending_claim_locked(p)
                            p["release_error"] = True
                            return
                        if not isinstance(lease, dict):
                            self._clear_pending_claim_locked(p)
                            return
                        lepoch = _strict_int(
                            lease.get("epoch"), minimum=0)
                        lstate = str(lease.get("state") or "")
                        if (lease.get("lease_id") != lease_id
                                or lstate != "active"
                                or lepoch != int(epoch)
                                or lease.get("server_id")
                                != p.get("server_id")
                                or str(lease.get("domain") or "").upper()
                                != p.get("domain")
                                or lease.get("group_id") != p.get("group_id")
                                or not _lease_matches_shape(lease, p_shape)):
                            self._clear_pending_claim_locked(p)
                            return
                        if self._release_fn is None:
                            self._clear_pending_claim_locked(p)
                            return
                        # 从验证完成到 release_fn 期间不得释放 manager._lock
                        # 与 _cluster_cv（lease_tx_fn 外层持锁）。
                        try:
                            ok = bool(self._release_fn(lease_id, int(epoch)))
                        except Exception:
                            ok = False
                            p["release_error"] = True
                        self._clear_pending_claim_locked(p)
                        if ok:
                            p["reservation_released"] = True
                            self._lease_placements.pop(lease_id, None)
                            self._lease_adoptions.pop(lease_id, None)
                    if self._lease_tx_fn is not None:
                        self._lease_tx_fn(inner)
                    else:
                        inner()
                except Exception:
                    # lease_tx_fn 入口异常时 inner 尚未执行，p_ref 为 None：
                    # 必须按 pid 查 placement 清 pending 并标记 release_error。
                    p_cur = p_ref if p_ref is not None else \
                        self._placements.get(pid)
                    if p_cur is not None:
                        self._clear_pending_claim_locked(p_cur)
                        p_cur["release_error"] = True
                    ok = False
            outcomes[pid] = ok
            if ok:
                released_any = True
                cleanup_leases.append(lease_id)
        for lid in cleanup_leases:
            self._run_lease_cleanup(lid)
        if released_any and notify:
            self._schedule_pump()
        return outcomes

    def _schedule_release_claims(self, claims):
        if not claims:
            return

        def run():
            try:
                self._perform_release_claims(claims)
            except Exception:
                # 任何未预期异常都解除 pending，允许后续 sweep 重试，避免永久卡
                with self._lock:
                    for pid, _lid, _ep in claims:
                        p = self._placements.get(pid)
                        if p is not None and p.get(
                                "reservation_release_pending"):
                            self._clear_pending_claim_locked(p)
                            p["release_error"] = True

        try:
            self._executor.submit(run)
        except RuntimeError:
            with self._lock:
                for pid, _lid, _ep in claims:
                    p = self._placements.get(pid)
                    if p is not None and p.get("reservation_release_pending"):
                        self._clear_pending_claim_locked(p)
                        p["release_error"] = True

    def _orphan_from_result(self, cand, result, reason):
        """解析孤儿租约身份/完整形状；None 或异常必须显式告警，不得静默
        泄漏新租约。"""
        if not isinstance(result, dict):
            logger.warning(
                "orphan lease result invalid (%s); lease may leak: %r",
                reason, result)
            return None
        lid = result.get("lease_id")
        ep = result.get("epoch")
        if (not isinstance(lid, str) or not lid
                or not isinstance(ep, int) or isinstance(ep, bool)):
            logger.warning(
                "orphan lease identity missing (%s); lease may leak: %r",
                reason, result)
            return None
        try:
            exp = self._orphan_expected(cand, result)
        except Exception:
            logger.warning(
                "orphan lease expected metadata failed (%s); lease %s "
                "may leak", reason, lid, exc_info=True)
            return None
        if exp is None:
            logger.warning(
                "orphan lease expected metadata missing (%s); lease %s "
                "may leak", reason, lid)
            return None
        return (lid, ep, exp)

    @staticmethod
    def _orphan_expected(cand, result):
        shape = _result_shape(cand, result)
        if shape is None or not isinstance(cand, dict) \
                or not isinstance(result, dict):
            return None
        sid = result.get("server_id") or cand.get("server_id")
        dom = str(result.get("domain") or cand.get("domain") or "").upper()
        gid = result.get("group_id") or cand.get("group_id")
        if (not isinstance(sid, str) or not sid or dom not in DOMAINS
                or not isinstance(gid, str) or not gid):
            return None
        expected = {
            "server_id": sid, "domain": dom, "group_id": gid,
            "shape": copy.deepcopy(shape),
        }
        exp_at = _strict_number(result.get("expires_at"), minimum=0)
        if exp_at is not None and exp_at > 0:
            expected["expires_at"] = float(exp_at)
        return expected

    def _release_orphan_lease(self, lease_id, epoch, expected):
        """孤儿新组回收与常规 claim 同路径：manager._lock -> _cluster_cv 下
        复验无引用/adopt/pending、lease active/epoch、server/domain/group/
        gpus/域级 canonical lease shape（不比较模型 profile workers/mem）；
        lookup/租约 shape 缺失或非 canonical fail-closed；仅 active 可自动
        释放，unknown 返回 rejected 交既有显式确认路径。
        返回 "released" / "retryable" / "rejected"。"""
        if self._release_fn is None or self._lease_lookup_fn is None:
            return "rejected"
        if not isinstance(expected, dict):
            return "rejected"
        exp_shape = normalize_lease_shape(expected.get("shape"))
        sid = expected.get("server_id")
        dom = str(expected.get("domain") or "").upper()
        gid = expected.get("group_id")
        if (exp_shape is None or not isinstance(sid, str) or not sid
                or dom not in DOMAINS or not isinstance(gid, str) or not gid):
            return "rejected"
        status = "rejected"
        with self._lock:
            def inner():
                nonlocal status
                self._prune_lease_refs_locked(lease_id)
                if self._lease_placements.get(lease_id):
                    return
                if self._lease_adoptions.get(lease_id):
                    return
                if self._pending_release_leases.get(lease_id):
                    return
                try:
                    lease = self._lease_lookup_fn(lease_id)
                except Exception:
                    status = "retryable"
                    return
                if not isinstance(lease, dict):
                    return
                lepoch = _strict_int(lease.get("epoch"), minimum=0)
                if (lease.get("lease_id") != lease_id
                        or str(lease.get("state") or "") != "active"
                        or lepoch != int(epoch)
                        or lease.get("server_id") != sid
                        or str(lease.get("domain") or "").upper() != dom
                        or lease.get("group_id") != gid
                        or not _lease_matches_shape(lease, exp_shape)):
                    return
                try:
                    ok = bool(self._release_fn(lease_id, int(epoch)))
                except Exception:
                    ok = False
                status = "released" if ok else "retryable"
            try:
                if self._lease_tx_fn is not None:
                    self._lease_tx_fn(inner)
                else:
                    inner()
            except Exception:
                status = "retryable"
        if status == "released":
            with self._lock:
                self._orphan_releases.pop(lease_id, None)
                self._lease_placements.pop(lease_id, None)
                self._lease_adoptions.pop(lease_id, None)
            self._run_lease_cleanup(lease_id)
        return status

    def _orphan_deadline(self, expected, now):
        """按 placement/租约 TTL 设置有界重试窗口（仅用于 active 自动回收；
        unknown 不自动重试，由显式确认路径处理）。"""
        pttl = max(float(self._placement_ttl_s), 1.0)
        deadline = float(now) + pttl
        if isinstance(expected, dict):
            exp = _strict_number(expected.get("expires_at"), minimum=0)
            if exp is not None and exp > 0:
                deadline = max(deadline, float(exp) + pttl)
        return deadline

    def _handle_orphan_release(self, lease_id, epoch, expected):
        """孤儿释放失败登记 pending 并有界退避重试（指数退避、上限受
        placement/租约 TTL 约束，timer + pump/sweep notify）；租约转
        unknown 后停止自动重试并保持占卡，仅由显式节点/管理员确认释放。"""
        if lease_id is None or epoch is None:
            return False
        status = self._release_orphan_lease(lease_id, epoch, expected)
        if status == "released":
            with self._lock:
                self._orphan_releases.pop(lease_id, None)
            return True
        if status != "retryable":
            with self._lock:
                self._orphan_releases.pop(lease_id, None)
            return False
        schedule = False
        delay = 0.0
        with self._lock:
            rec = self._orphan_releases.get(lease_id)
            attempts = int((rec or {}).get("attempts") or 0) + 1
            now = float(self._clock())
            if self._orphan_max_attempts is not None:
                if attempts >= self._orphan_max_attempts:
                    self._orphan_releases.pop(lease_id, None)
                    return False
                deadline = 0.0
            else:
                if rec is not None and rec.get("deadline"):
                    deadline = float(rec["deadline"])
                else:
                    deadline = self._orphan_deadline(expected, now)
                if now >= deadline or attempts > 512:
                    self._orphan_releases.pop(lease_id, None)
                    return False
            delay = min(
                30.0,
                self._orphan_retry_delay_s
                * (2 ** min(max(attempts - 1, 0), 16)))
            delay = max(self._orphan_retry_delay_s, delay)
            self._orphan_releases[lease_id] = {
                "epoch": int(epoch),
                "expected": copy.deepcopy(expected),
                "attempts": attempts,
                "next_at": self._mono_clock() + delay,
                "deadline": deadline,
            }
            schedule = not self._closed
        if schedule:
            def fire():
                if not self._closed:
                    self._schedule_pump()
            timer = threading.Timer(delay, fire)
            timer.daemon = True
            timer.start()
        return False

    def _cleanup_released_lease(self, lease_id):
        with self._lock:
            self._lease_placements.pop(lease_id, None)
            self._lease_adoptions.pop(lease_id, None)
        self._run_lease_cleanup(lease_id)

    def _run_lease_cleanup(self, lease_id):
        fn = self._lease_cleanup_fn
        if fn is None:
            return
        try:
            fn(lease_id)
        except Exception:
            pass

    # ---- 授予提交/租约校验 ----
    def _make_unique_placement_id_locked(self):
        for _ in range(8):
            pid = self._id_factory()
            if isinstance(pid, str) and PLACEMENT_ID_RE.fullmatch(pid) \
                    and pid not in self._placements:
                return pid
        raise PlacementStorageError("无法生成 placement_id")

    def _commit_placement_locked(self, w, cand, result):
        if not isinstance(result, dict) or not isinstance(cand, dict):
            raise PlacementStorageError("租约结果无效")
        shape = _result_shape(cand, result)
        if shape is None:
            raise PlacementStorageError("放置组租约形状无效")
        lease_id = result.get("lease_id")
        if not isinstance(lease_id, str) or not lease_id:
            raise PlacementStorageError("租约 ID 无效")
        epoch = _strict_int(result.get("epoch"), minimum=0)
        if epoch is None or epoch <= 0:
            raise PlacementStorageError("租约 epoch 无效")
        created_new = result.get("created_new") is True
        sid = cand.get("server_id")
        dom = str(cand.get("domain") or "").upper()
        gid = cand.get("group_id")
        model = cand.get("model")
        if not isinstance(model, str) or not model:
            raise PlacementStorageError("候选模型无效")
        gpus = _normalize_gpus(result.get("gpus"))
        rw = _strict_int(result.get("workers"), minimum=0)
        rm = _strict_int(result.get("mem_budget_mb"), minimum=0)
        valid = (
            result.get("server_id") == sid
            and str(result.get("domain") or "").upper() == dom
            and result.get("group_id") == gid
            and str(result.get("state") or "") == "active"
            and gpus == shape["gpus"]
            and rw == shape["workers"]
            and rm == shape["mem_budget_mb"]
        )
        if not valid:
            raise PlacementStorageError("租约与候选形状不一致")
        profile = _candidate_profile(cand, shape)
        if profile is None:
            raise PlacementStorageError("候选模型 profile 无效")

        def inner():
            # 新引用提交检查：lookup 缺失或 lease canonical shape 缺失/不等
            # 一律拒绝；lease 必须仍 active 且代次/身份/租约形状匹配；若旧
            # 终态 placement 的释放 claim 尚 pending，出现新引用则取消 claim。
            if self._lease_lookup_fn is None:
                raise _StaleLease()
            try:
                lease = self._lease_lookup_fn(lease_id)
            except PlacementStorageError:
                raise
            except Exception as exc:
                raise PlacementStorageError("租约存储故障") from exc
            if not isinstance(lease, dict):
                raise _StaleLease()
            lepoch = _strict_int(lease.get("epoch"), minimum=0)
            if (lease.get("lease_id") != lease_id
                    or str(lease.get("state") or "") != "active"
                    or lepoch != epoch
                    or lease.get("server_id") != sid
                    or str(lease.get("domain") or "").upper() != dom
                    or lease.get("group_id") != gid
                    or not _lease_matches_shape(lease, shape)):
                raise _StaleLease()
            self._cancel_pending_claims_for_lease_locked(lease_id)
            self._prune_lease_refs_locked(lease_id)
            now = self._clock()
            p = self._placements.get(w["placement_id"])
            if p is None:
                raise PlacementStorageError("placement 记录丢失")
            if p["state"] != STATE_CENTER_WAITING:
                # 等待期间已 finish/reject/abort 进入终态，不得再提交覆盖。
                raise _StaleLease()
            p.update({
                "server_id": sid,
                "domain": dom,
                "model": model,
                "group_id": gid,
                "gpus": list(shape["gpus"]),
                # 请求模型 profile 与域级 canonical 租约形状分离保存
                "workers": int(profile["workers"]),
                "mem_budget_mb": int(profile["mem_budget_mb"]),
                "cards": int(profile["cards"]),
                "capacity": int(profile["capacity"]),
                "workers_map": copy.deepcopy(profile["workers_map"]),
                "shape": copy.deepcopy(shape),
                "lease_shape": copy.deepcopy(shape),
                "lease_id": lease_id,
                "epoch": epoch,
                "created_new_group": created_new,
                "state": STATE_CENTER_DISPATCHING,
                "dispatched_at": now,
                "expires_at": now + float(w["placement_ttl_s"]),
                "sent": False,
            })
            self._lease_placements.setdefault(lease_id, set()).add(
                p["placement_id"])
            self._queue_tombstone_locked(p)
            return p

        if self._lease_tx_fn is not None:
            return self._lease_tx_fn(inner)
        return inner()

    def _validate_lease_locked(self, p, lease, now):
        if not isinstance(lease, dict):
            raise PlacementGone("placement 租约不存在")
        if lease.get("lease_id") != p.get("lease_id"):
            raise PlacementGone("placement 租约不匹配")
        if str(lease.get("state") or "") != "active":
            raise PlacementGone("placement 租约已失效")
        epoch = _strict_int(lease.get("epoch"), minimum=0)
        if epoch is None or epoch != p.get("epoch"):
            raise PlacementGone("placement 租约代次不匹配")
        exp = lease.get("expires_at", 0.0)
        exp_num = _strict_number(exp, minimum=0)
        if exp_num is None:
            raise PlacementGone("placement 租约过期时间无效")
        if exp_num > 0 and exp_num <= float(now):
            raise PlacementGone("placement 租约已过期")
        p_shape = _placement_lease_shape(p)
        p_gpus = _normalize_gpus(p.get("gpus"))
        if (p_shape is None or p_gpus != p_shape["gpus"]
                or lease.get("server_id") != p.get("server_id")
                or str(lease.get("domain") or "").upper()
                != p.get("domain")
                or lease.get("group_id") != p.get("group_id")
                or not _lease_matches_shape(lease, p_shape)):
            raise PlacementGone("placement 租约形状不匹配")
        return True
