"""0.39.83 多服务器模型级放置运行时：中心放置、独立异步等待与 adopt。

本模块只负责放置状态机与等待/生命周期编排，不直接访问 settings/数据库/
网络：候选生成、不可变租约组创建/复用与释放通过注入回调复用 app.py 的
`placement.group_candidates`/`_cluster_grant`/`_cluster_acquire` 等既有原语。

公开接口：
- `PlacementManager.place(...) -> dict`（async）：按 `(domain, model)` 取候选，
  在中心独立异步等待队列中有界等待，授予/复用不可变组后返回随机
  `placement_id` 的 placement（状态 `CENTER_DISPATCHING`）；
- `PlacementManager.adopt(payload, server_id=...)`：`POST
  /api/cluster/lease/adopt` 的核心，严格按外部契约校验并幂等返回
  `lease_id/epoch`，成功后进入 `DOMAIN_OWNED`；
- `PlacementManager.reject_placement(...)` / `is_not_admitted_rejection(...)`：
  仅完整 `error=not_admitted,executed=false,placement_id` 的 400/429/503 才
  可结束旧尝试并换候选/重新等待；其它失败视为不明，不释放、不重放；
- `PlacementManager.abort_placement(..., sent=...)`：仅尚未发送且未 adopt 时
  可直接撤销；新组未 adopt/未发送/明确未接单且可证明无其它引用/任务时才
  撤销预留并释放组，复用组/已 adopt/状态不明绝不按请求释放。

状态机（成功路径单向）：
`CENTER_PLACEMENT_WAITING -> CENTER_DISPATCHING -> DOMAIN_OWNED`。
放置等待对象保存在本模块内部，与 app 的 `_cluster_waiters`（租约组等待）
完全分离。
"""
from __future__ import annotations

import asyncio
import copy
import json
import math
import re
import secrets
import threading
import time
from typing import Any

STATE_CENTER_WAITING = "CENTER_PLACEMENT_WAITING"
STATE_CENTER_DISPATCHING = "CENTER_DISPATCHING"
STATE_DOMAIN_OWNED = "DOMAIN_OWNED"

# 兼容简写常量（便于外部测试/调用方引用）
STATE_WAITING = STATE_CENTER_WAITING
STATE_DISPATCHING = STATE_CENTER_DISPATCHING
STATE_DOMAIN_OWNED = STATE_DOMAIN_OWNED

PLACEMENT_ID_RE = re.compile(r"^plc_[A-Za-z0-9._:-]{1,127}$")
GROUP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
DOMAINS = ("IMG", "VID", "TTS", "ASR", "OCR", "PADDLEOCR")
ADOPT_STATUS_CODES = (400, 429, 503)
ADOPT_ALLOWED_KEYS = frozenset({
    "placement_id", "request_id", "attempt_id", "domain", "model",
    "group_id", "gpus", "workers", "mem_budget_mb",
})
ADOPT_REQUIRED_KEYS = (
    "placement_id", "request_id", "attempt_id", "domain", "model",
    "group_id", "gpus", "workers", "mem_budget_mb",
)


class PlacementError(Exception):
    """放置运行时错误基类；`status_code` 供 HTTP 层映射。"""

    status_code = 500

    def __init__(self, detail: str = "放置失败"):
        self.detail = str(detail)
        super().__init__(self.detail)


class PlacementValidationError(PlacementError):
    status_code = 400


class PlacementTimeout(PlacementError):
    status_code = 504


class PlacementQuotaExceeded(PlacementError):
    status_code = 429


class PlacementStorageError(PlacementError):
    status_code = 503


class PlacementNotFound(PlacementError):
    """placement 不属于当前节点/owner 校验失败（404）。"""

    status_code = 404


class PlacementGone(PlacementError):
    """placement 不存在、已过期、已撤销或租约失效（410）。"""

    status_code = 410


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

    校验 gpus 非空去重、workers/cards/capacity 为正整数、mem 非负整数、
    workers_map 的键集合与 gpus 一致且总和等于 workers。非法返回 None
    （调用方 fail-closed，不误复用/不误记录）。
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


def _candidate_shape(candidate: Any):
    if not isinstance(candidate, dict):
        return None
    return normalize_group_shape({
        "gpus": candidate.get("gpus"),
        "workers": candidate.get("group_workers", candidate.get("workers")),
        "mem_budget_mb": candidate.get("mem",
                                       candidate.get("mem_budget_mb", 0)),
        "cards": candidate.get("cards"),
        "capacity": candidate.get("capacity"),
        "workers_map": candidate.get("workers_map"),
    })


def _result_shape(candidate: Any, result: Any):
    if isinstance(result, dict) and "shape" in result:
        shape = normalize_group_shape(result.get("shape"))
        if shape is not None:
            return shape
    shape = _candidate_shape(result)
    if shape is not None:
        return shape
    return _candidate_shape(candidate)


def is_not_admitted_rejection(status_code: Any, body: Any,
                              placement_id: Any) -> bool:
    """严格判定节点明确未接单且未执行的拒绝信号。

    仅 400/429/503 + JSON 对象且 `error == "not_admitted"`、
    `executed is False`（严格布尔，非 0）、`placement_id` 精确匹配才返回
    True。缺字段/类型错误/已执行/错 placement/非 JSON/其它状态码一律 False
    （结果不明，禁止换候选或重放）。
    """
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
    """归一化候选排除项：支持 (server_id, group_id) / placement dict /
    server_id 字符串（通配该服务器）。"""
    out = set()
    if raw is None:
        return frozenset()
    items = [raw] if isinstance(raw, (str, dict)) else list(raw)
    for item in items:
        if isinstance(item, dict):
            sid = item.get("server_id")
            gid = item.get("group_id")
            if isinstance(sid, str) and sid:
                out.add((sid, gid if isinstance(gid, str) else None))
            continue
        if isinstance(item, str):
            if item:
                out.add((item, None))
            continue
        if isinstance(item, (tuple, list)) and len(item) == 2:
            sid, gid = item
            if isinstance(sid, str) and sid:
                out.add((sid, gid if isinstance(gid, str) else None))
    return frozenset(out)


def _excluded(exclude, server_id, group_id):
    if not exclude:
        return False
    return (server_id, None) in exclude or (server_id, group_id) in exclude


def _call_or_value(value: Any):
    return value() if callable(value) else value


class PlacementManager:
    """中心放置运行时。所有回调均为同步调用，等待通过 asyncio Future。"""

    def __init__(self, candidates_fn, acquire_fn, *, release_fn=None,
                 lease_lookup_fn=None, queue_limit=500,
                 queue_timeout=600.0, placement_ttl_s=600.0,
                 clock=time.time, mono_clock=time.monotonic,
                 id_factory=None):
        if not callable(candidates_fn) or not callable(acquire_fn):
            raise TypeError("candidates_fn/acquire_fn 必须可调用")
        self._candidates_fn = candidates_fn
        self._acquire_fn = acquire_fn
        self._release_fn = release_fn
        self._lease_lookup_fn = lease_lookup_fn
        self._queue_limit = queue_limit
        self._queue_timeout = queue_timeout
        self._placement_ttl_s = float(placement_ttl_s)
        self._clock = clock
        self._mono_clock = mono_clock
        self._id_factory = id_factory or self._new_placement_id
        self._lock = threading.RLock()
        self._placements = {}          # placement_id -> dict
        self._waiters = {}             # placement_id -> waiter dict
        self._wait_by_domain = {}      # domain -> collections.deque
        self._domain_order = []        # 域首次有等待者顺序（公平轮转基准）
        self._last_served_domain = None
        self._seq = 0
        self._pumping = False
        self._pump_again = False
        self._lease_placements = {}    # lease_id -> set(placement_id)（历史引用）
        self._lease_adoptions = {}     # lease_id -> set(placement_id)

    @staticmethod
    def _new_placement_id():
        return "plc_" + secrets.token_urlsafe(24)

    # ---- 公共查询/观测 ----
    def waiting_count(self) -> int:
        with self._lock:
            return len(self._waiters)

    def get_placement(self, placement_id: Any):
        with self._lock:
            self._sweep_placements_locked(self._clock())
            p = self._placements.get(str(placement_id or ""))
            return self._public_placement(p) if p else None

    def resolve_placement(self, placement_id: Any, server_id: Any = None):
        """对象注册 resolver：仅返回仍有效的 placement 推导信息。

        `server_id` 不在此处判定归属（Task4 在令牌映射后按 404 校验），
        过期/撤销/尚未派发/租约失效均返回 None（调用方映射 410）。
        """
        if not isinstance(placement_id, str) or not PLACEMENT_ID_RE.fullmatch(
                placement_id):
            return None
        with self._lock:
            now = self._clock()
            self._sweep_placements_locked(now)
            p = self._placements.get(placement_id)
            if not p:
                return None
            if p["state"] not in (STATE_CENTER_DISPATCHING,
                                  STATE_DOMAIN_OWNED):
                return None
            if p.get("expired") or p.get("revoked") or p.get("closed"):
                return None
            if not _valid_owner(p.get("owner")):
                return None
            if self._lease_lookup_fn is not None:
                try:
                    lease = self._lease_lookup_fn(p["lease_id"])
                except Exception:
                    return None
                try:
                    self._validate_lease_locked(p, lease, now)
                except PlacementError:
                    return None
            return {
                "server_id": p["server_id"],
                "domain": p["domain"],
                "owner": p["owner"],
            }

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
        ttl = _strict_int(ttl_s, minimum=0)
        if ttl is None:
            ttl = _strict_number(ttl_s, minimum=0)
            if ttl is None:
                raise PlacementValidationError("ttl_s 非法")
            ttl = int(ttl)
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
        with self._lock:
            try:
                limit = int(_call_or_value(self._queue_limit))
            except Exception:
                raise PlacementStorageError("等待配额配置读取失败")
            if limit < 1:
                limit = 1
            if len(self._waiters) >= limit:
                raise PlacementQuotaExceeded("中心放置等待队列已满")
            pid = self._make_unique_placement_id_locked()
            now = self._clock()
            p = self._new_placement_record_locked(
                pid, dom, model, owner, rid, aid, now)
            self._placements[pid] = p
            self._seq += 1
            fut = loop.create_future()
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
                "cancelled": False,
                "assigned": False,
                "attempts": 0,
            }
            self._waiters[pid] = w
            dq = self._wait_by_domain.get(dom)
            if dq is None:
                from collections import deque as _deque
                dq = _deque()
                self._wait_by_domain[dom] = dq
                if dom not in self._domain_order:
                    self._domain_order.append(dom)
            dq.append(w)

        self._pump()
        # 快速路径：pump 已在当前循环内完成授予/失败
        if fut.done():
            try:
                return fut.result()
            except BaseException:
                self._cancel_waiter(w)
                raise
        remaining = max(0.0, w["deadline"] - self._mono_clock())
        if remaining <= 0:
            self._cancel_waiter(w, timed_out=True)
            raise PlacementTimeout("等待放置超时")
        try:
            return await asyncio.wait_for(asyncio.shield(fut), timeout=remaining)
        except asyncio.TimeoutError:
            self._cancel_waiter(w, timed_out=True)
            raise PlacementTimeout("等待放置超时")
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
        pid = data["placement_id"]
        with self._lock:
            now = self._clock()
            self._sweep_placements_locked(now)
            p = self._placements.get(pid)
            if not p:
                raise PlacementGone("placement 不存在或已过期")
            if p.get("expired") or p.get("revoked") or p.get("closed"):
                raise PlacementGone("placement 不存在或已过期")
            if p["state"] not in (STATE_CENTER_DISPATCHING,
                                  STATE_DOMAIN_OWNED):
                raise PlacementGone("placement 尚未就绪或已失效")
            # owner/server 归属校验（错误 owner/server 一律 404）
            if not _valid_owner(p.get("owner")):
                raise PlacementNotFound("placement 归属无效")
            if p.get("server_id") != server_id:
                raise PlacementNotFound("placement 不属于当前节点")
            lease = None
            if self._lease_lookup_fn is not None:
                try:
                    lease = self._lease_lookup_fn(p["lease_id"])
                except PlacementError:
                    raise
                except Exception:
                    raise PlacementGone("placement 租约状态无效")
                try:
                    self._validate_lease_locked(p, lease, now)
                except PlacementError:
                    p["expired"] = True
                    raise
            # domain/model/group/request/attempt/完整形状校验（400）
            if (p.get("domain") != data["domain"]
                    or p.get("model") != data["model"]
                    or p.get("group_id") != data["group_id"]):
                raise PlacementValidationError("placement 形状不匹配")
            if (p.get("request_id") != data["request_id"]
                    or p.get("attempt_id") != data["attempt_id"]):
                raise PlacementValidationError("request_id/attempt_id 不匹配")
            if (list(p.get("gpus") or []) != data["gpus"]
                    or int(p.get("workers") or 0) != data["workers"]
                    or int(p.get("mem_budget_mb") or 0)
                    != data["mem_budget_mb"]):
                raise PlacementValidationError("placement 形状不匹配")
            if not p.get("adopted"):
                p["adopted"] = True
                p["state"] = STATE_DOMAIN_OWNED
                p["adopted_at"] = now
                p.setdefault("adoptions", []).append({
                    "request_id": data["request_id"],
                    "attempt_id": data["attempt_id"],
                    "lease_id": p["lease_id"],
                    "epoch": p["epoch"], "at": now,
                })
                self._lease_adoptions.setdefault(
                    p["lease_id"], set()).add(pid)
            epoch = p["epoch"]
            expires_at = 0.0
            if isinstance(lease, dict):
                exp = lease.get("expires_at", 0.0)
                if exp is not None:
                    expires_at = float(exp or 0.0)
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
        """处理节点响应：仅完整 not_admitted（未接单未执行）可重试。

        返回 dict:
        - accepted: 是否为完整有效拒绝信号；
        - retryable: 是否允许调用方换候选或重新中心等待（旧尝试已结束）；
        - released: 是否撤销并释放了新组预留（仅新组且无其它引用/adopt）。
        """
        pid = str(placement_id or "")
        notify = False
        with self._lock:
            now = self._clock()
            self._sweep_placements_locked(now)
            p = self._placements.get(pid)
            if not p:
                result = {"accepted": False, "retryable": False,
                          "released": False, "reason": "missing"}
            else:
                valid = is_not_admitted_rejection(status_code, body, pid)
                if not valid:
                    owned = (p["state"] == STATE_DOMAIN_OWNED
                             or bool(p.get("adopted")))
                    if not owned:
                        p["uncertain"] = True
                        p["failed_reason"] = "unconfirmed_failure"
                    result = {"accepted": False, "retryable": False,
                              "released": False, "uncertain": not owned,
                              "placement": self._public_placement(p)}
                elif p.get("expired") or p.get("revoked") or p.get("closed"):
                    result = {"accepted": True, "retryable": False,
                              "released": bool(p.get("reservation_released")),
                              "reason": "ended",
                              "placement": self._public_placement(p)}
                elif p.get("adopted") or p["state"] == STATE_DOMAIN_OWNED:
                    # DOMAIN_OWNED 后不得重新放置，也绝不按请求释放
                    result = {"accepted": True, "retryable": False,
                              "released": False, "reason": "domain_owned",
                              "placement": self._public_placement(p)}
                elif p["state"] != STATE_CENTER_DISPATCHING:
                    result = {"accepted": True, "retryable": False,
                              "released": False, "reason": "not_dispatching",
                              "placement": self._public_placement(p)}
                else:
                    p["revoked"] = True
                    p["closed"] = True
                    p["failed_reason"] = "not_admitted"
                    p["closed_at"] = now
                    released, release_err = \
                        self._maybe_release_new_group_locked(p)
                    notify = bool(released)
                    result = {"accepted": True, "retryable": not release_err,
                              "released": released,
                              "placement": self._public_placement(p)}
        if notify:
            self.notify()
        return result

    def mark_sent(self, placement_id):
        """标记尝试已向节点发送；此后超时/断连/结果不明不得重放或换机。"""
        with self._lock:
            p = self._placements.get(str(placement_id or ""))
            if not p:
                return None
            if p["state"] in (STATE_CENTER_DISPATCHING, STATE_DOMAIN_OWNED):
                p["sent"] = True
            return self._public_placement(p)

    def abort_placement(self, placement_id, *, sent=None):
        """结束尚未接单的尝试。

        - 未发送且未 adopt：撤销 placement；新组且可证明无其它引用/adopt 时
          释放组（retryable=True），复用组只结束本次请求不释放组；
        - 已发送/已 adopt/状态不明：不释放，不可重放（retryable=False）。
        """
        pid = str(placement_id or "")
        notify = False
        with self._lock:
            now = self._clock()
            self._sweep_placements_locked(now)
            p = self._placements.get(pid)
            if not p:
                result = {"closed": False, "released": False,
                          "retryable": False, "reason": "missing"}
            elif p.get("expired"):
                result = {"closed": True, "released": False,
                          "retryable": False, "reason": "expired",
                          "placement": self._public_placement(p)}
            elif p.get("adopted") or p["state"] == STATE_DOMAIN_OWNED:
                result = {"closed": False, "released": False,
                          "retryable": False, "reason": "domain_owned",
                          "placement": self._public_placement(p)}
            elif (bool(p.get("sent")) if sent is None else bool(sent)):
                p["uncertain"] = True
                p["failed_reason"] = "uncertain"
                result = {"closed": False, "released": False,
                          "retryable": False, "uncertain": True,
                          "placement": self._public_placement(p)}
            elif p.get("revoked") or p.get("closed"):
                result = {"closed": True,
                          "released": bool(p.get("reservation_released")),
                          "retryable": True,
                          "placement": self._public_placement(p)}
            elif p["state"] == STATE_CENTER_WAITING:
                w = self._waiters.get(pid)
                if w is not None:
                    w["cancelled"] = True
                    self._remove_waiter_locked(w)
                    self._deliver_waiter(w, exc=PlacementGone(
                        "placement 已撤销"))
                p["revoked"] = True
                p["closed"] = True
                p["failed_reason"] = "aborted"
                p["closed_at"] = now
                result = {"closed": True, "released": False,
                          "retryable": True,
                          "placement": self._public_placement(p)}
            elif p["state"] != STATE_CENTER_DISPATCHING:
                result = {"closed": False, "released": False,
                          "retryable": False, "reason": "invalid_state",
                          "placement": self._public_placement(p)}
            else:
                p["revoked"] = True
                p["closed"] = True
                p["failed_reason"] = "aborted"
                p["closed_at"] = now
                released, release_err = \
                    self._maybe_release_new_group_locked(p)
                notify = bool(released)
                result = {"closed": True, "released": released,
                          "retryable": not release_err,
                          "placement": self._public_placement(p)}
        if notify:
            self.notify()
        return result

    def finish_placement(self, placement_id):
        """响应结束：placement 立即过期（后续 adopt/对象注册 410）；不释放租约。"""
        with self._lock:
            now = self._clock()
            p = self._placements.get(str(placement_id or ""))
            if not p:
                return None
            if not p.get("closed"):
                p["closed"] = True
                p["finished_at"] = now
                p["expires_at"] = min(float(p.get("expires_at") or 0.0),
                                      now) if p.get("expires_at") else now
            return self._public_placement(p)

    close_placement = finish_placement

    # ---- 唤醒/内部 ----
    def notify(self):
        """资源释放/心跳等条件变化后唤醒独立放置等待队列。"""
        with self._lock:
            loops = set()
            for w in self._waiters.values():
                if not w.get("cancelled") and not w.get("assigned"):
                    loops.add(w.get("loop"))
        for loop in loops:
            if loop is None or loop.is_closed():
                continue
            try:
                loop.call_soon_threadsafe(self._pump)
            except RuntimeError:
                pass

    def _make_unique_placement_id_locked(self):
        for _ in range(8):
            pid = self._id_factory()
            if isinstance(pid, str) and PLACEMENT_ID_RE.fullmatch(pid) \
                    and pid not in self._placements:
                return pid
        raise PlacementStorageError("无法生成 placement_id")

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
            "lease_id": None,
            "epoch": None,
            "created_new_group": False,
            "sent": False,
            "adopted": False,
            "adopted_at": None,
            "adoptions": [],
            "revoked": False,
            "closed": False,
            "expired": False,
            "uncertain": False,
            "reservation_released": False,
            "failed_reason": "",
        }

    @staticmethod
    def _public_placement(p):
        if not isinstance(p, dict):
            return None
        keys = (
            "placement_id", "request_id", "attempt_id", "owner", "domain",
            "model", "state", "created_at", "dispatched_at", "expires_at",
            "server_id", "group_id", "gpus", "workers", "mem_budget_mb",
            "cards", "capacity", "workers_map", "shape", "lease_id",
            "epoch", "created_new_group", "sent", "adopted", "adopted_at",
            "revoked", "closed", "expired", "uncertain",
            "reservation_released", "failed_reason",
        )
        out = {}
        for key in keys:
            value = p.get(key)
            if key in ("gpus", "shape", "workers_map", "adoptions"):
                out[key] = copy.deepcopy(value)
            else:
                out[key] = value
        out["gpus"] = list(out.get("gpus") or [])
        out["workers_map"] = copy.deepcopy(out.get("workers_map") or {})
        return out

    def _remove_waiter_locked(self, w):
        if w is None:
            return
        pid = w.get("placement_id")
        if self._waiters.get(pid) is w:
            self._waiters.pop(pid, None)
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

    def _cancel_waiter(self, w, timed_out=False):
        notify = False
        with self._lock:
            w["cancelled"] = True
            self._remove_waiter_locked(w)
            pid = w.get("placement_id")
            p = self._placements.get(pid) if pid else None
            if p is not None and not (p.get("revoked") or p.get("closed")):
                if p["state"] == STATE_CENTER_WAITING:
                    p["revoked"] = True
                    p["closed"] = True
                    p["failed_reason"] = (
                        "timeout" if timed_out else "cancelled")
                    p["closed_at"] = self._clock()
                elif (p["state"] == STATE_CENTER_DISPATCHING
                      and not p.get("adopted") and not p.get("sent")):
                    # 分配后调用方未取到（取消/超时竞态）：按未发送撤销
                    p["revoked"] = True
                    p["closed"] = True
                    p["failed_reason"] = (
                        "timeout" if timed_out else "cancelled")
                    p["closed_at"] = self._clock()
                    released, _ = self._maybe_release_new_group_locked(p)
                    notify = bool(released)
        if notify:
            self.notify()

    def _now(self):
        return self._clock()

    def _sweep_placements_locked(self, now):
        cutoff = float(now)
        for p in self._placements.values():
            if p.get("expired") or p.get("revoked"):
                continue
            exp = p.get("expires_at") or 0.0
            if (p["state"] in (STATE_CENTER_DISPATCHING, STATE_DOMAIN_OWNED)
                    and exp and float(exp) <= cutoff):
                p["expired"] = True
        # 终止记录保留有界时间/数量，避免长期运行内存无限增长；
        # 已结束/过期/撤销的 placement 不再参与 adopt/对象注册（均返回 410）。
        retention = max(3600.0, float(self._placement_ttl_s) * 2.0)
        terminal = []
        for pid, p in list(self._placements.items()):
            if not (p.get("expired") or p.get("revoked")
                    or p.get("closed")):
                continue
            ts = (p.get("closed_at") or p.get("finished_at")
                  or p.get("expires_at") or p.get("created_at") or 0.0)
            if cutoff - float(ts or 0.0) > retention:
                self._placements.pop(pid, None)
                continue
            terminal.append((float(ts or 0.0), pid))
        if len(terminal) > 4096:
            terminal.sort()
            for _ts, pid in terminal[:-4096]:
                self._placements.pop(pid, None)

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

    def _pump(self):
        with self._lock:
            if self._pumping:
                self._pump_again = True
                return
            self._pumping = True
        try:
            while True:
                with self._lock:
                    self._pump_again = False
                    self._sweep_placements_locked(self._clock())
                    progress = False
                    for dom in self._fair_domain_order_locked():
                        if self._try_domain_locked(dom):
                            progress = True
                            break
                if not progress:
                    with self._lock:
                        if not self._pump_again:
                            break
        finally:
            with self._lock:
                self._pumping = False

    def _try_domain_locked(self, dom):
        dq = self._wait_by_domain.get(dom)
        if not dq:
            return False
        mono = self._mono_clock()
        for w in list(dq):
            if w.get("cancelled") or w.get("assigned"):
                self._remove_waiter_locked(w)
                continue
            if w["deadline"] <= mono and int(w.get("attempts") or 0) > 0:
                # 过期 waiter 由 place() 超时路径清理；此处不授予
                continue
            w["attempts"] = int(w.get("attempts") or 0) + 1
            try:
                cands = self._candidates_fn(
                    w["domain"], w["model"], w["input_servers"],
                    self._clock())
            except PlacementError as exc:
                self._fail_waiter_locked(w, exc)
                return True
            except Exception:
                self._fail_waiter_locked(
                    w, PlacementStorageError("放置候选读取失败"))
                return True
            if not isinstance(cands, (list, tuple)):
                cands = []
            for cand in cands:
                if not isinstance(cand, dict):
                    continue
                sid = cand.get("server_id")
                gid = cand.get("group_id")
                if not isinstance(sid, str) or not sid:
                    continue
                if not isinstance(gid, str) or not gid:
                    continue
                if _excluded(w.get("exclude"), sid, gid):
                    continue
                try:
                    result = self._acquire_fn(cand, w["ttl_s"])
                except PlacementError as exc:
                    self._fail_waiter_locked(w, exc)
                    return True
                except Exception:
                    self._fail_waiter_locked(
                        w, PlacementStorageError("租约授予失败"))
                    return True
                if result is None:
                    continue
                try:
                    p = self._commit_placement_locked(w, cand, result)
                except PlacementError as exc:
                    self._fail_waiter_locked(w, exc)
                    return True
                self._remove_waiter_locked(w)
                w["assigned"] = True
                self._last_served_domain = dom
                self._deliver_waiter(
                    w, result=self._public_placement(p))
                return True
        return False

    def _fail_waiter_locked(self, w, exc):
        self._remove_waiter_locked(w)
        w["failure"] = exc
        pid = w.get("placement_id")
        p = self._placements.get(pid) if pid else None
        if p is not None and p["state"] == STATE_CENTER_WAITING:
            p["revoked"] = True
            p["closed"] = True
            p["failed_reason"] = "storage_error"
            p["closed_at"] = self._clock()
        self._deliver_waiter(w, exc=exc)

    def _commit_placement_locked(self, w, cand, result):
        if not isinstance(result, dict):
            raise PlacementStorageError("租约结果无效")
        shape = _result_shape(cand, result)
        if shape is None:
            raise PlacementStorageError("放置组完整形状无效")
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
        gpus = _normalize_gpus(result.get("gpus"))
        try:
            workers = int(result.get("workers"))
            mem = int(result.get("mem_budget_mb", 0))
        except (TypeError, ValueError):
            workers = mem = -1
        valid = (
            result.get("server_id") == sid
            and str(result.get("domain") or "").upper() == dom
            and result.get("group_id") == gid
            and str(result.get("state") or "") == "active"
            and gpus == shape["gpus"]
            and workers == shape["workers"]
            and mem == shape["mem_budget_mb"]
        )
        if not valid:
            if created_new and self._release_fn is not None:
                try:
                    self._release_fn(lease_id, epoch)
                except Exception:
                    pass
            raise PlacementStorageError("租约与候选形状不一致")
        now = self._clock()
        p = self._placements.get(w["placement_id"])
        if p is None:
            raise PlacementStorageError("placement 记录丢失")
        p.update({
            "server_id": sid,
            "domain": dom,
            "model": model,
            "group_id": gid,
            "gpus": list(shape["gpus"]),
            "workers": shape["workers"],
            "mem_budget_mb": shape["mem_budget_mb"],
            "cards": shape["cards"],
            "capacity": shape["capacity"],
            "workers_map": copy.deepcopy(shape["workers_map"]),
            "shape": copy.deepcopy(shape),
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
        return p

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
        notify = False
        with self._lock:
            if w.get("cancelled"):
                pid = w.get("placement_id")
                p = self._placements.get(pid) if pid else None
                if p is not None and p["state"] == STATE_CENTER_DISPATCHING \
                        and not p.get("adopted") and not p.get("sent"):
                    released = self._abort_locked_simple(p)
                    notify = bool(released)
            else:
                fut = w.get("future")
                if fut is not None and not fut.done():
                    if exc is not None:
                        fut.set_exception(exc)
                    else:
                        fut.set_result(result)
        if notify:
            self.notify()

    def _abort_locked_simple(self, p):
        if p.get("revoked") or p.get("closed"):
            return bool(p.get("reservation_released"))
        p["revoked"] = True
        p["closed"] = True
        p["failed_reason"] = "cancelled"
        p["closed_at"] = self._clock()
        released, _ = self._maybe_release_new_group_locked(p)
        return bool(released)

    def _maybe_release_new_group_locked(self, p):
        """仅新组且可证明无其它引用/其它 adopt 时撤销并释放整组。"""
        if not p.get("created_new_group") or p.get("adopted"):
            return False, False
        lease_id = p.get("lease_id")
        epoch = p.get("epoch")
        if not lease_id or epoch is None:
            return False, False
        # 必须证明没有其它 placement 引用/其它 adopt/任务
        refs = self._lease_placements.get(lease_id, set())
        if refs - {p["placement_id"]}:
            return False, False
        if self._lease_adoptions.get(lease_id):
            return False, False
        if self._release_fn is None:
            return False, False
        try:
            ok = bool(self._release_fn(lease_id, int(epoch)))
        except Exception:
            return False, True
        if ok:
            p["reservation_released"] = True
        return ok, False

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
        lease_gpus = _normalize_gpus(lease.get("gpus"))
        try:
            lw = int(lease.get("workers"))
            lm = int(lease.get("mem_budget_mb", 0))
        except (TypeError, ValueError):
            raise PlacementGone("placement 租约形状无效")
        if (lease.get("server_id") != p.get("server_id")
                or str(lease.get("domain") or "").upper()
                != p.get("domain")
                or lease.get("group_id") != p.get("group_id")
                or lease_gpus != list(p.get("gpus") or [])
                or lw != int(p.get("workers") or 0)
                or lm != int(p.get("mem_budget_mb") or 0)):
            raise PlacementGone("placement 租约形状不匹配")
        shape = normalize_group_shape(lease.get("shape"))
        if shape is None or shape != p.get("shape"):
            raise PlacementGone("placement 租约完整形状不匹配")
        return True
