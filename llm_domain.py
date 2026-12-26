"""LLM 域节点侧生命周期（心跳、退租、让路、驱逐）。

本模块不导入 ``app``；与节点 BFF 的交互只通过 ``bind(adapter)`` 传入的
适配器完成（settings / warm_enabled / release_lease / lease_post / now /
group_idle_grace_s / vram_release_mb / 可选 unit_host / renew_lease）。

系统原语来自 ``llm_unit`` 模块（C3），通过 ``use_units(module)`` 可注入
假模块；模块尚未导入时按“空调度表”安全返回（全部为空操作）。

账本条目字段沿用 ASR 命名：id(lease_id)、epoch、gpus、model、unit、users、
active、accepting、idle_since、stopping、releasing、release_pending、
release_reason、center_released、warm、warm_pending、yielding、yielding_to。
所有状态修改在模块级 ``threading.RLock`` 内完成；锁内不调用可能阻塞的
系统命令（先在锁内置状态，锁外执行，再回锁核对）。
"""

from __future__ import annotations

import copy
import http.client
import importlib
import logging
import math
import os
import threading
import time
from urllib.parse import quote, quote_from_bytes

import placement
import llm_schema
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, Response, StreamingResponse

logger = logging.getLogger("imagehub")

DOMAIN = llm_schema.DOMAIN

KEEPALIVE_INTERVAL_S = 5.0
STOP_TIMEOUT_S = 120.0
START_TIMEOUT_S = 600.0
RENEW_TTL_S = 1800
DEFAULT_IDLE_GRACE_S = 15.0
DEFAULT_VRAM_RELEASE_MB = 200

_LOCK = threading.RLock()
_ADAPTER = None
_UNITS_DEFAULT = object()
_UNITS = _UNITS_DEFAULT
# 组表键：(model, (gpus...))
_GROUPS: dict = {}
# 中心已授予但本地未能接管的待释放租约（(lease_id, epoch) -> 待释放条目）
_ORPHANS: dict = {}

_STARTED = False
_THREAD_ENABLED = False
_KEEPALIVE_LOCK = threading.Lock()
_KEEPALIVE = {"thread": None, "stop": None}
# 冷退租后台线程表：组键 -> {"thread": Thread, "stop": Event}，防同 key 重入
_RELEASE_THREADS_LOCK = threading.Lock()
_RELEASE_THREADS: dict = {}


class LlmDomainError(Exception):
    """节点侧 LLM 请求生命周期错误（携带建议的 HTTP 状态码与中文说明）。"""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = int(status_code)
        self.detail = str(detail)


# ==================== 原语模块与宿主 ====================


def _units():
    """返回原语模块；默认延迟导入 llm_unit，导不到返回 None。"""
    global _UNITS
    if _UNITS is _UNITS_DEFAULT:
        try:
            _UNITS = importlib.import_module("llm_unit")
        except Exception:
            _UNITS = None
    return _UNITS


def use_units(module) -> None:
    """注入原语模块（生产保持默认 llm_unit；测试注入记录调用的假模块）。"""
    global _UNITS
    _UNITS = module


def _host():
    """解析 llm_unit.C3 约定的 host：优先 adapter.unit_host，缺省 UnitHost()。"""
    adapter = _ADAPTER
    if adapter is not None and hasattr(adapter, "unit_host"):
        try:
            host = adapter.unit_host
        except Exception:
            host = None
        if host is not None:
            return host
    units = _units()
    if units is None:
        return None
    cls = getattr(units, "UnitHost", None)
    if cls is None:
        return None
    try:
        return cls()
    except Exception:
        return None


def _adapter_settings() -> dict:
    adapter = _ADAPTER
    if adapter is None:
        return {}
    fn = getattr(adapter, "settings", None)
    if not callable(fn):
        return {}
    try:
        settings = fn()
    except Exception:
        return {}
    return settings if isinstance(settings, dict) else {}


def _now() -> float:
    adapter = _ADAPTER
    if adapter is not None:
        fn = getattr(adapter, "now", None)
        if callable(fn):
            try:
                val = float(fn())
                if math.isfinite(val):
                    return val
            except Exception:
                pass
    return time.monotonic()


def _warm_enabled() -> bool:
    adapter = _ADAPTER
    if adapter is None:
        return False
    fn = getattr(adapter, "warm_enabled", None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _grace_s() -> float:
    adapter = _ADAPTER
    fn = getattr(adapter, "group_idle_grace_s", None) if adapter else None
    if callable(fn):
        try:
            val = float(fn())
            if math.isfinite(val) and val >= 0:
                return val
        except Exception:
            pass
    return DEFAULT_IDLE_GRACE_S


def _vram_release_mb() -> int:
    adapter = _ADAPTER
    fn = getattr(adapter, "vram_release_mb", None) if adapter else None
    if callable(fn):
        try:
            val = int(fn())
            if val >= 0:
                return val
        except Exception:
            pass
    return DEFAULT_VRAM_RELEASE_MB


def _adapter_release_lease(lease_id, epoch):
    adapter = _ADAPTER
    if adapter is None:
        return False
    fn = getattr(adapter, "release_lease", None)
    if not callable(fn):
        return False
    return fn(str(lease_id), int(epoch))


def _exc_status_code(exc):
    """从适配器抛出的异常提取 HTTP 状态码（urllib.HTTPError / LlmDomainError）。"""
    for attr in ("status_code", "code", "http_status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def _resp_status_code(resp) -> int | None:
    if not isinstance(resp, dict):
        return None
    for key in ("status_code", "code", "http_status", "status"):
        val = resp.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def _track_orphan_locked(lease_id, epoch, model, row, reason):
    """锁内登记一条中心已授予、本地无法接管的待释放租约。"""
    try:
        ep = int(epoch)
    except (TypeError, ValueError):
        return None
    if (isinstance(epoch, bool) or not isinstance(lease_id, str)
            or not lease_id or ep < 0):
        return None
    key = (lease_id, ep)
    cur = _ORPHANS.get(key)
    if cur is None:
        cur = {
            "id": lease_id,
            "epoch": ep,
            "model": str(model or ""),
            "unit": str((row or {}).get("unit") or ""),
            "gpus": list((row or {}).get("gpus") or []),
            "reason": str(reason or ""),
            "last_error": "",
        }
        _ORPHANS[key] = cur
    elif reason:
        cur["reason"] = str(reason)
    return key


def _release_orphan_once(lease_id, epoch) -> bool:
    """向中心释放一条待释放租约；成功（或 404）后移除。"""
    try:
        key = (str(lease_id), int(epoch))
    except (TypeError, ValueError):
        return False
    with _LOCK:
        cur = _ORPHANS.get(key)
        if cur is None:
            return False
        snap = copy.deepcopy(cur)
        if _lease_held_by_group_locked(snap["id"], snap["epoch"]):
            # 租约已被某个账本条目持有，不能按孤儿重复释放
            _ORPHANS.pop(key, None)
            return True
    try:
        rel = _adapter_release_lease(snap["id"], snap["epoch"])
    except Exception as exc:
        rel = False
        err = str(exc)[:160]
    else:
        err = ""
    if rel is False:
        with _LOCK:
            cur = _ORPHANS.get(key)
            if cur is not None:
                cur["last_error"] = "中心释放失败: %s" % err
        return False
    with _LOCK:
        _ORPHANS.pop(key, None)
    return True


def _group_center_releasing_locked(gpus) -> bool:
    """同卡组是否有条目正在向中心释放租约（释放调用进行中）。"""
    target = _target_set(gpus)
    if not target:
        return False
    for entry in _GROUPS.values():
        if not isinstance(entry, dict) or not entry.get("_center_releasing"):
            continue
        try:
            eg = {int(g) for g in (entry.get("gpus") or [])
                  if not isinstance(g, bool)}
        except (TypeError, ValueError):
            continue
        if eg == target:
            return True
    return False


def _lease_held_by_other_group_locked(lease_id, epoch, exclude_key) -> bool:
    """除 exclude_key 外是否还有账本条目持有同一 (lease_id, epoch)。

    共享租约（同域同卡集不同模型）只有最后一个持有者做那一次中心释放；
    仍有其它条目在途/待退/启动中/未退时当前条目只做本地释放。
    """
    lid = str(lease_id or "")
    if not lid:
        return False
    try:
        ep = int(epoch)
    except (TypeError, ValueError):
        return False
    for key, entry in _GROUPS.items():
        if key == exclude_key or not isinstance(entry, dict):
            continue
        if str(entry.get("id") or "") != lid:
            continue
        try:
            if int(entry.get("epoch") or 0) != ep:
                continue
        except (TypeError, ValueError):
            continue
        if entry.get("_center_releasing") or not entry.get("center_released"):
            return True
    return False


def _lease_held_by_group_locked(lease_id, epoch) -> bool:
    """该租约是否正被账本里的已登记组使用（不得按孤儿释放）。"""
    lid = str(lease_id or "")
    if not lid:
        return False
    try:
        ep = int(epoch)
    except (TypeError, ValueError):
        return False
    for entry in _GROUPS.values():
        if not isinstance(entry, dict):
            continue
        if str(entry.get("id") or "") != lid:
            continue
        try:
            if int(entry.get("epoch") or 0) != ep:
                continue
        except (TypeError, ValueError):
            continue
        # 惰性已释放条目不再持有租约，不算占用
        if (entry.get("center_released") and not entry.get("warm")
                and not entry.get("releasing") and not entry.get("stopping")
                and not entry.get("_starting") and not entry.get("warm_pending")
                and not _inflight(entry)):
            continue
        return True
    return False


def _recover_granted_lease(resp, model, row, reason) -> bool:
    """中心已授予租约后的失败路径：记录待释放条目并在锁外释放。"""
    if not isinstance(resp, dict):
        return False
    lid = resp.get("lease_id")
    ep = resp.get("epoch")
    if (not isinstance(lid, str) or not lid or isinstance(ep, bool)
            or not isinstance(ep, int) or ep < 0):
        return False
    with _LOCK:
        if _lease_held_by_group_locked(lid, ep):
            # 同组并发 adopt 共享的租约正被其它请求使用，不能误释放
            return False
        _track_orphan_locked(lid, ep, model, row, reason)
    try:
        _release_orphan_once(lid, ep)
    except Exception:
        logger.warning("LLM 回收租约异常 %s:%s", lid, ep, exc_info=True)
    return True


def _adopt_denial_locked(cur) -> str | None:
    """本地组当前是否拒绝新 adopt；返回可重试的中文说明，可接纳返回 None。"""
    if not isinstance(cur, dict):
        return None
    if cur.get("_center_releasing"):
        return "LLM 租约正在释放，请稍后重试"
    if cur.get("_starting"):
        return "LLM unit 正在启动，请稍后重试"
    if cur.get("_evicting"):
        return "LLM 组正在驱逐，暂不受理新请求"
    if (cur.get("releasing") or cur.get("stopping")
            or cur.get("release_pending")):
        return "LLM 组正在释放，暂不受理新请求"
    if cur.get("yielding"):
        return "LLM 组正在让路，暂不受理新请求"
    if cur.get("accepting") is False:
        if cur.get("warm") and cur.get("center_released"):
            return None  # 暖组复用
        if (cur.get("center_released") and not cur.get("warm")
                and not cur.get("warm_pending")):
            return None  # 冷惰性条目：重新启动
        if cur.get("release_reason") == "config":
            return "LLM 组配置待释放，暂不受理新请求"
        return "LLM 组暂不受理新请求"
    return None


# ==================== 调度表归一化 ====================


def _norm_gpus(raw) -> list[int]:
    if raw is None or isinstance(raw, (str, bytes, bool)):
        return []
    try:
        items = list(raw)
    except TypeError:
        return []
    out = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            continue
        if item not in out:
            out.append(item)
    out.sort()
    return out


def _group_workers(raw: dict, gpus: list[int], concurrency: int) -> int:
    """LLM 每卡组 worker 数固定 1（一个卡组加载 1 个模型实例）。

    与 placement.group_candidates 的 LLM 分支一致；并发数（max num）另作
    调度容量/work 数，不拆成 workers；租约与显存回收按卡数（gpus）办。
    """
    return 1

def _adapter_allowed_gpus():
    """适配器提供的本机实际可租卡；未提供/读取失败返回 None（回退行内卡）。"""
    adapter = _ADAPTER
    fn = getattr(adapter, "allowed_gpus", None) if adapter is not None else None
    if not callable(fn):
        return None
    try:
        raw = fn()
    except Exception:
        return None
    if raw is None:
        return None
    return _norm_gpus(raw)


def _row_view(model: str, raw, allowed_gpus=None) -> dict | None:
    """调度表行归一化：字段规则统一复用 llm_schema（C1/C2）。"""
    if not isinstance(model, str) or not model:
        return None
    if not isinstance(raw, dict):
        return None
    # C1：enabled 缺省 false，必须显式 true 才纳入调度
    if raw.get("enabled") is not True:
        return None
    projected = llm_schema.project_input_models({model: raw}).get(model)
    if not isinstance(projected, dict):
        return None
    raw_gpus = projected.get("gpus")
    if allowed_gpus is not None:
        allowed = list(allowed_gpus)
    else:
        allowed = raw_gpus if isinstance(raw_gpus, list) else []
    try:
        clean = llm_schema.clean_row(model, projected, allowed)
    except ValueError:
        return None
    gpus = list(clean["gpus"])
    concurrency = int(clean["concurrency"])
    return {
        "model": model,
        "unit": clean["unit"],
        "kind": clean["kind"],
        "gpus": gpus,
        "port": int(clean["port"]),
        "concurrency": concurrency,
        "health_path": clean["health_path"],
        "apikey": str(clean.get("apikey") or ""),
        "workers_total": _group_workers(clean, gpus, concurrency),
        "group_id": placement.make_group_id(DOMAIN, gpus),
    }


def _rows() -> dict[str, dict]:
    """当前启用中的 LLM 调度表（model -> 归一化行）；空表或原语缺失返回 {}。"""
    if _units() is None:
        return {}
    settings = _adapter_settings()
    local = settings.get("local_domains")
    if isinstance(local, dict) and local.get("LLM") is False:
        # 服务器级 LLM 域被管理员禁用：视为空调度表（不观测/不驱逐/不自启）
        return {}
    raw_map = settings.get("llm_models")
    if not isinstance(raw_map, dict) or not raw_map:
        return {}
    allowed = _adapter_allowed_gpus()
    out = {}
    for model in sorted(k for k in raw_map if isinstance(k, str)):
        view = _row_view(model, raw_map.get(model), allowed_gpus=allowed)
        if view is not None:
            out[model] = view
    return out


# ==================== 组表辅助 ====================


def _target_set(gpus) -> set[int]:
    if gpus is None or isinstance(gpus, (str, bytes, bool)):
        return set()
    try:
        items = list(gpus)
    except TypeError:
        return set()
    out = set()
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            continue
        out.add(item)
    return out


def _group_key(model, gpus) -> tuple:
    return (str(model or ""), tuple(sorted(int(g) for g in gpus)))


def _find_locked(lease_id, epoch=None, model=None):
    """按 (lease_id, epoch[, model]) 定位账本条目（共享租约需用 model 区分）。"""
    lid = str(lease_id or "")
    if not lid:
        return None
    wanted_model = str(model or "").strip()
    for entry in _GROUPS.values():
        if not isinstance(entry, dict):
            continue
        if str(entry.get("id") or "") != lid:
            continue
        if wanted_model and str(entry.get("model") or "") != wanted_model:
            continue
        if epoch is None:
            return entry
        try:
            if int(entry.get("epoch") or 0) == int(epoch):
                return entry
        except (TypeError, ValueError):
            continue
    return None


def _inflight(entry: dict) -> bool:
    try:
        return (int(entry.get("users") or 0) > 0
                or int(entry.get("active") or 0) > 0)
    except (TypeError, ValueError):
        return True


def _gpus_intersect(entry: dict, target: set[int]) -> bool:
    try:
        eg = {int(g) for g in (entry.get("gpus") or [])
              if not isinstance(g, bool)}
    except (TypeError, ValueError):
        return False
    return bool(eg & target)


def _group_active_like(entry: dict) -> bool:
    """同域活跃/暖组：未被停止/释放，且未处于中心已释放的惰性状态。"""
    if entry.get("releasing") or entry.get("stopping"):
        return False
    if entry.get("warm") or entry.get("warm_pending"):
        return True
    return not entry.get("center_released")


def _snapshot_group(entry: dict) -> dict:
    out = {}
    for key, val in entry.items():
        if str(key).startswith("_"):
            continue
        out[key] = copy.deepcopy(val) if isinstance(val, (list, dict)) else val
    out["starting"] = bool(entry.get("_starting"))
    out["evicting"] = bool(entry.get("_evicting"))
    return out


def _mark_cold_release_locked(entry: dict, reason: str) -> None:
    entry["accepting"] = False
    entry["stopping"] = True
    entry["releasing"] = True
    entry["release_pending"] = True
    entry["release_reason"] = str(reason)
    entry["idle_since"] = None


# ==================== 绑定与保活线程 ====================


def bind(adapter) -> None:
    """绑定节点适配器并重置本模块生命周期状态。"""
    global _ADAPTER, _STARTED, _THREAD_ENABLED
    _stop_keepalive()
    _stop_cold_release_threads()
    with _LOCK:
        _GROUPS.clear()
        _ORPHANS.clear()
    _ADAPTER = adapter
    _STARTED = False
    _THREAD_ENABLED = False


def _stop_keepalive() -> None:
    ev = None
    with _KEEPALIVE_LOCK:
        ev = _KEEPALIVE.get("stop")
        _KEEPALIVE["stop"] = None
        _KEEPALIVE["thread"] = None
    if ev is not None:
        ev.set()


def _stop_cold_release_threads() -> None:
    """置位并清空所有冷退租后台线程（daemon 线程，不等待阻塞中的系统调用）。"""
    with _RELEASE_THREADS_LOCK:
        items = list(_RELEASE_THREADS.items())
        _RELEASE_THREADS.clear()
    for _key, rec in items:
        ev = rec.get("stop") if isinstance(rec, dict) else None
        if ev is not None:
            try:
                ev.set()
            except Exception:
                pass


def _keepalive_running() -> bool:
    with _KEEPALIVE_LOCK:
        thread = _KEEPALIVE.get("thread")
        return bool(thread is not None and thread.is_alive())


def _maybe_start_keepalive(rows: dict) -> None:
    if not (_STARTED and _THREAD_ENABLED):
        return
    if not rows or _units() is None:
        return
    with _KEEPALIVE_LOCK:
        thread = _KEEPALIVE.get("thread")
        stop_ev = _KEEPALIVE.get("stop")
        if (thread is not None and thread.is_alive()
                and not (stop_ev is not None and stop_ev.is_set())):
            return
        stop_ev = threading.Event()
        thread = threading.Thread(
            target=_keepalive_loop, args=(stop_ev,), daemon=True,
            name="llm-domain-keepalive")
        _KEEPALIVE["stop"] = stop_ev
        _KEEPALIVE["thread"] = thread
        try:
            thread.start()
        except Exception:
            _KEEPALIVE["thread"] = None
            _KEEPALIVE["stop"] = None
            logger.warning("LLM 域保活线程启动失败", exc_info=True)


def _keepalive_loop(stop_ev: threading.Event) -> None:
    while not stop_ev.wait(KEEPALIVE_INTERVAL_S):
        if stop_ev.is_set():
            return
        try:
            _keepalive_once()
        except Exception:
            logger.warning("LLM 域保活节拍异常", exc_info=True)


def _renew_one(adapter, lease_id: str, epoch: int) -> str:
    """续租一次；返回 "ok" / "revoked"(404/410) / "conflict"(409) / "error"。

    只有 404、410 视为中心已撤销租约；401/403/408/425/429/5xx/网络错误等
    一律返回 "error"（不改状态，下一拍重试）；409 返回 "conflict" 由调用方
    按当前 epoch 重试确认。
    """
    fn = getattr(adapter, "renew_lease", None)
    post = getattr(adapter, "lease_post", None)

    def _classify(code):
        if code in (404, 410):
            return "revoked"
        if code == 409:
            return "conflict"
        return "error"

    try:
        if callable(fn):
            res = fn(lease_id, epoch)
        elif callable(post):
            res = post("/api/cluster/lease/renew",
                       {"lease_id": lease_id, "epoch": int(epoch),
                        "domain": DOMAIN, "ttl_s": RENEW_TTL_S},
                       15.0)
        else:
            return "error"
    except Exception as exc:
        code = _exc_status_code(exc)
        status = _classify(code)
        if status == "error":
            logger.warning("LLM 租约续期失败 %s:%s: %s", lease_id, epoch,
                           str(exc)[:160])
        return status
    if isinstance(res, dict):
        if res.get("ok") is False:
            return _classify(_resp_status_code(res))
        return "ok"
    if res is False:
        return "error"
    return "ok"


def _mark_revoked_cold_release_locked(cur: dict) -> bool:
    """续租 4xx（租约撤销）：停止接单并准备冷退租；在途归零即可释放。"""
    cur["accepting"] = False
    cur["yielding"] = False
    cur["yielding_to"] = None
    cur.pop("_yield_prev_accepting", None)
    cur["stopping"] = True
    cur["releasing"] = True
    cur["release_pending"] = True
    cur["release_reason"] = cur.get("release_reason") or "revoked"
    cur["idle_since"] = None
    return not _inflight(cur)


def _apply_revoked_result(key, lid: str, ep: int) -> bool:
    """续租 404/410：停止接单并走冷退租；启动中的条目只记录待生效意图。

    先按 (lease_id, epoch) 核对条目身份，旧租约的迟到 404 不影响同键新租约。
    """
    release_now = False
    with _LOCK:
        cur = _GROUPS.get(key)
        if cur is None or cur.get("_evicting"):
            return False
        if (str(cur.get("id") or "") != lid
                or int(cur.get("epoch") or 0) != int(ep)):
            return False
        if cur.get("_starting"):
            cur["_revoked_pending"] = True
            return True
        if (cur.get("center_released") or cur.get("warm")
                or cur.get("warm_pending")):
            return False
        release_now = _mark_revoked_cold_release_locked(cur)
    if release_now:
        try:
            _start_cold_release(key)
        except Exception:
            logger.warning("LLM 撤销租约冷退租启动异常 %s:%s", lid, ep,
                           exc_info=True)
    return True


def _keepalive_once() -> None:
    """一个保活节拍：续租活跃/启动中组租约，重试释放与孤儿租约。"""
    adapter = _ADAPTER
    if adapter is None or _units() is None:
        return
    with _LOCK:
        renew = []
        retry = []
        orphans = list(_ORPHANS.keys())
        for key, entry in _GROUPS.items():
            if not isinstance(entry, dict):
                continue
            if entry.get("_evicting"):
                continue
            lid = str(entry.get("id") or "")
            try:
                ep = int(entry.get("epoch") or 0)
            except (TypeError, ValueError):
                continue
            if entry.get("_starting"):
                # 启动期间照常续租；撤销只记录，待启动收敛后生效
                if lid:
                    renew.append((key, lid, ep))
                continue
            if entry.get("releasing"):
                if not _inflight(entry):
                    retry.append(key)
                continue
            if (entry.get("center_released") or entry.get("warm")
                    or entry.get("warm_pending") or entry.get("stopping")):
                continue
            if lid:
                renew.append((key, lid, ep))
    for key, lid, ep in renew:
        try:
            status = _renew_one(adapter, lid, ep)
        except Exception:
            logger.warning("LLM 租约续期异常 %s:%s", lid, ep, exc_info=True)
            continue
        if status == "revoked":
            _apply_revoked_result(key, lid, ep)
            continue
        if status == "conflict":
            # 409：按条目当前 epoch 重新续租一次，仍冲突则不改状态下一拍重试
            with _LOCK:
                cur = _GROUPS.get(key)
                if cur is None or cur.get("_evicting"):
                    continue
                try:
                    retry_lid = str(cur.get("id") or lid)
                    retry_ep = int(cur.get("epoch") or ep)
                except (TypeError, ValueError):
                    continue
            if not retry_lid:
                continue
            try:
                status2 = _renew_one(adapter, retry_lid, retry_ep)
            except Exception:
                logger.warning("LLM 租约冲突重试异常 %s:%s",
                               retry_lid, retry_ep, exc_info=True)
                continue
            if status2 == "revoked":
                _apply_revoked_result(key, retry_lid, retry_ep)
            continue
        # ok / error：不改状态
        continue
    for key in retry:
        try:
            _start_cold_release(key)
        except Exception:
            logger.warning("LLM 释放重试启动异常 key=%s", key, exc_info=True)
    for lid, ep in orphans:
        try:
            _release_orphan_once(lid, ep)
        except Exception:
            logger.warning("LLM 孤儿租约释放异常 %s:%s", lid, ep,
                           exc_info=True)


def _adopt_running_units(rows: dict) -> int:
    """接管调度表内当前 active 的 unit 为“已退租、warm、accepting=False”。

    BFF 重启后账本为空，但 systemd unit 可能仍在运行并占着显存；按调度表
    逐行探测 unit 实时状态并建立暖组条目，供后续复用/驱逐/退租使用。
    调度表为空或原语缺失时不探测任何 unit；只探测调度表登记过的 unit。
    """
    if not rows or _units() is None:
        return 0
    units = _units()
    host = _host()
    adopted = 0
    for model in sorted(rows):
        row = rows[model]
        try:
            state = units.unit_state(host, row["unit"])
        except Exception:
            state = "unknown"
        if state != "active":
            continue
        key = _group_key(model, row["gpus"])
        with _LOCK:
            cur = _GROUPS.get(key)
            # 同键旧条目若正在释放/启动/驱逐/让路待释放、仍有未退活跃租约
            # 或在途请求，一律跳过，绝不覆盖（I2）。
            if cur is not None and (
                    cur.get("releasing") or cur.get("stopping")
                    or cur.get("release_pending")
                    or cur.get("_evicting") or cur.get("_starting")
                    or (not cur.get("center_released")
                        and not cur.get("warm"))
                    or _inflight(cur)
                    or (cur.get("accepting") is False
                        and cur.get("release_reason") == "config")):
                continue
            same_unit = [
                e for e in _GROUPS.values()
                if isinstance(e, dict) and e is not cur
                and str(e.get("unit") or "") == row["unit"]]
            if any(e.get("releasing") or e.get("stopping")
                   or e.get("release_pending") or e.get("_evicting")
                   or e.get("_starting") for e in same_unit):
                continue
            if any((not e.get("center_released") and not e.get("warm"))
                   or _inflight(e) for e in same_unit):
                continue  # 已有未退的活跃租约/在途请求，不接管为暖组
            if cur is not None and cur.get("warm") \
                    and cur.get("center_released"):
                cur["unit"] = row["unit"]
                cur["kind"] = row["kind"]
                cur["port"] = row["port"]
                cur["health_path"] = row["health_path"]
                cur["group_id"] = row["group_id"]
                continue
            if cur is not None:
                # 惰性/已释放条目：接管为暖组
                cur["center_released"] = True
                cur["warm"] = True
                cur["warm_pending"] = False
                cur["accepting"] = False
                cur["stopping"] = False
                cur["releasing"] = False
                cur["release_pending"] = False
                cur["release_reason"] = None
                cur["yielding"] = False
                cur["yielding_to"] = None
                cur.pop("_yield_prev_accepting", None)
                cur["idle_since"] = None
                cur["last_error"] = ""
                cur["users"] = 0
                cur["active"] = 0
                cur["unit"] = row["unit"]
                cur["kind"] = row["kind"]
                cur["port"] = row["port"]
                cur["health_path"] = row["health_path"]
                cur["group_id"] = row["group_id"]
                adopted += 1
                continue
            _GROUPS[key] = {
                "id": "",
                "epoch": 0,
                "expires": 0.0,
                "gpus": list(row["gpus"]),
                "model": model,
                "unit": row["unit"],
                "users": 0,
                "active": 0,
                "accepting": False,
                "idle_since": None,
                "stopping": False,
                "releasing": False,
                "release_pending": False,
                "release_reason": None,
                "center_released": True,
                "warm": True,
                "warm_pending": False,
                "yielding": False,
                "yielding_to": None,
                "group_id": row["group_id"],
                "kind": row["kind"],
                "port": row["port"],
                "health_path": row["health_path"],
                "last_error": "",
            }
            adopted += 1
    if adopted:
        logger.info("LLM 域接管运行中的 unit %d 个为暖组", adopted)
    return adopted


def startup(start_thread: bool = True) -> None:
    """节点启动钩子：接管运行中的 unit，并按 5 秒节拍保活续租/释放重试。

    没有调度表时不探测 unit、不启动线程；测试传 start_thread=False 可完全
    禁用线程。
    """
    global _STARTED, _THREAD_ENABLED
    _STARTED = True
    _THREAD_ENABLED = bool(start_thread)
    rows = _rows()
    if not rows:
        return
    _adopt_running_units(rows)
    _maybe_start_keepalive(rows)


# ==================== 心跳观测 ====================


def observe():
    """LLM 域心跳 payload；没有调度表或原语模块缺失时返回 None。"""
    rows = _rows()
    if not rows:
        return None
    units = _units()
    if units is None:
        return None
    host = _host()

    file_names = set()
    try:
        files = units.list_unit_files(host)
        for item in (files or []):
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                file_names.add(item["name"])
    except Exception:
        logger.warning("LLM unit 文件列表探测失败", exc_info=True)

    entries = []
    for model in sorted(rows):
        row = rows[model]
        unit = row["unit"]
        gpus = row["gpus"]
        try:
            state = units.unit_state(host, unit)
        except Exception:
            state = "unknown"
        declared_set = None
        try:
            declared = units.unit_declared_gpus(host, unit)
        except Exception:
            declared = None
        if declared is not None:
            try:
                declared_set = {int(g) for g in declared
                                if not isinstance(g, bool)}
            except Exception:
                declared_set = set()
        available = (unit in file_names
                     and (declared_set is None
                          or declared_set == set(gpus)))
        active = 0
        queue = 0
        loaded = False
        actual_list = []
        if state == "active":
            counts = None
            try:
                counts = units.idle_counts(host, row["kind"], unit,
                                           row["port"],
                                           apikey=str(row.get("apikey") or ""))
            except Exception:
                counts = None
            if isinstance(counts, (tuple, list)) and len(counts) == 2:
                raw_active, raw_queue = counts
                if (isinstance(raw_active, int)
                        and not isinstance(raw_active, bool) and raw_active >= 0
                        and isinstance(raw_queue, int)
                        and not isinstance(raw_queue, bool) and raw_queue >= 0):
                    active = raw_active
                    queue = raw_queue
                else:
                    # 指标非法：按不空闲处理（fail-closed）
                    active, queue = 1, 0
            else:
                # /metrics 不可达或非 vLLM 未按约定回报：按不空闲处理
                active, queue = 1, 0
            actual = None
            try:
                actual = units.unit_actual_gpus(host, unit)
            except Exception:
                actual = None
            if actual is not None:
                try:
                    actual_list = sorted({
                        int(g) for g in actual if not isinstance(g, bool)
                        and int(g) >= 0})
                except Exception:
                    actual_list = []
            # 以 unit 实时状态判定已加载：active 且实际占用卡恰好等于组卡；
            # 不依赖账本里是否存在条目（BFF 重启后账本为空仍需如实上报）。
            loaded = bool(actual is not None
                          and set(actual_list) == set(gpus))
        entries.append({
            "model": model,
            "group_id": row["group_id"],
            "active": int(active),
            "queue": int(queue),
            "oldest_wait_s": 0.0,
            "workers": int(row["concurrency"]),
            "available": bool(available),
            "loaded": bool(loaded),
            "actual_gpus": actual_list,
            "placement_adopt": 1,
            "center_placement": 1,
        })

    lease_id = ""
    epoch = 0
    with _LOCK:
        for entry in _GROUPS.values():
            if not isinstance(entry, dict):
                continue
            if (entry.get("center_released") or entry.get("warm")
                    or entry.get("releasing")):
                continue
            if str(entry.get("id") or ""):
                lease_id = str(entry.get("id") or "")
                try:
                    epoch = int(entry.get("epoch") or 0)
                except (TypeError, ValueError):
                    epoch = 0
                break
    active_jobs = sum(item["active"] for item in entries)
    queue_depth = sum(item["queue"] for item in entries)
    loaded_models = sorted(item["model"] for item in entries
                           if item["loaded"])
    queued_oldest = [item["oldest_wait_s"] for item in entries
                     if item["queue"] > 0]
    oldest_wait = max(queued_oldest) if queued_oldest else 0.0
    return {
        "domain": DOMAIN,
        "lease_id": lease_id,
        "epoch": epoch,
        "active_jobs": int(active_jobs),
        "queue_depth": int(queue_depth),
        "loaded_models": loaded_models,
        "gpu_usage": {},
        "oldest_wait_s": float(oldest_wait),
        "models": entries,
    }


def unit_files() -> list[dict]:
    """列出节点 /etc/systemd/system 下的 *.service（供中心下拉候选）。"""
    units = _units()
    if units is None:
        return []
    host = _host()
    try:
        files = units.list_unit_files(host)
    except Exception:
        logger.warning("LLM unit 文件列表探测失败", exc_info=True)
        return []
    out = []
    for item in (files or []):
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        state = item.get("state")
        if isinstance(name, str) and isinstance(state, str):
            out.append({"name": name, "state": state})
    return out


def _host_container_field(host, method, cid) -> str:
    fn = getattr(host, method, None)
    if not callable(fn):
        return ""
    try:
        return str(fn(cid) or "").strip()
    except Exception:
        return ""


def _host_container_files(host, cid) -> list:
    """容器所属 compose 配置文件（优先可选 host 接口，其次 docker inspect 标签）。"""
    fn = getattr(host, "docker_container_config_files", None)
    if callable(fn):
        try:
            val = fn(cid)
        except Exception:
            return []
        if isinstance(val, (list, tuple, set)):
            return [str(p).strip() for p in val if str(p or "").strip()]
        if isinstance(val, str):
            return [p.strip() for p in val.split(",") if p.strip()]
        return []
    docker_fn = getattr(host, "docker", None)
    if not callable(docker_fn):
        return []
    try:
        res = docker_fn(
            "inspect", "--format",
            '{{index .Config.Labels "com.docker.compose.project.config_files"}}',
            "--", cid)
    except Exception:
        return []
    try:
        rc = int(res[0])
        out = str(res[1] or "")
    except Exception:
        return []
    if rc != 0:
        return []
    text = out.strip()
    if not text or text.startswith("<"):
        return []
    return [p.strip() for p in text.split(",") if p.strip()]


def _safe_compose_file_path(path) -> str:
    text = str(path or "").strip()
    if not text or not text.startswith("/"):
        return ""
    if ".." in text.split("/"):
        return ""
    if any(ch in text for ch in "$`()|;&<>\n\r"):
        return ""
    return text


def _host_compose_file_has_cid(host, path, cid) -> bool:
    safe = _safe_compose_file_path(path)
    if not safe or not cid:
        return False
    docker_fn = getattr(host, "docker", None)
    if not callable(docker_fn):
        return False
    try:
        res = docker_fn("compose", "-f", safe, "ps", "-q")
    except Exception:
        return False
    try:
        if int(res[0]) != 0:
            return False
        out = str(res[1] or "")
    except Exception:
        return False
    x = str(cid).strip().lower()
    for item in out.split():
        y = item.strip().lower()
        if not y:
            continue
        if (x == y or (len(x) >= 12 and len(y) >= 12
                       and (x.startswith(y) or y.startswith(x)))):
            return True
    return False


def managed_gpu_pids() -> frozenset[int]:
    """属于已登记 LLM unit 的 GPU 进程 PID 集合。

    ``unit_containers`` 真实实现返回
    ``{"containers": [...], "compose_projects": [...], "compose_files": [...]}``；
    同时兼容旧的列表假对象。容器进程按容器 ID/名称、compose 项目标签与
    compose 配置文件归属到已登记 unit。
    """
    rows = _rows()
    if not rows or _units() is None:
        return frozenset()
    host = _host()
    if host is None:
        return frozenset()
    registered = {row["unit"] for row in rows.values()}
    if not registered:
        return frozenset()
    gpu_apps_fn = getattr(host, "gpu_apps", None)
    if not callable(gpu_apps_fn):
        return frozenset()
    try:
        apps = gpu_apps_fn()
    except Exception:
        return frozenset()
    if apps is None or not isinstance(apps, (list, tuple)):
        return frozenset()
    container_owners = {}
    project_owners = {}
    file_owners = {}
    units = _units()
    container_fn = getattr(units, "unit_containers", None)
    if callable(container_fn):
        for unit in registered:
            try:
                spec = container_fn(host, unit)
            except Exception:
                continue
            names = []
            projects = []
            files = []
            if isinstance(spec, dict):
                raw_names = spec.get("containers") or []
                raw_projects = spec.get("compose_projects") or []
                raw_files = spec.get("compose_files") or []
                if isinstance(raw_names, (list, tuple, set)):
                    names = [str(n) for n in raw_names if n]
                if isinstance(raw_projects, (list, tuple, set)):
                    projects = [str(p) for p in raw_projects if p]
                if isinstance(raw_files, (list, tuple, set)):
                    files = [str(f) for f in raw_files if f]
            elif isinstance(spec, (list, tuple, set)):
                names = [str(n) for n in spec if n]
            for name in names:
                container_owners[name] = unit
            for project in projects:
                project_owners[project] = unit
            for path in files:
                file_owners[os.path.normpath(path)] = unit
    proc_unit_fn = getattr(host, "proc_unit", None)
    proc_container_fn = getattr(host, "proc_container", None)
    pids = set()
    for item in apps:
        try:
            raw_pid = item[0]
        except Exception:
            continue
        if isinstance(raw_pid, bool):
            continue
        try:
            pid = int(raw_pid)
        except (TypeError, ValueError):
            continue
        proc_unit = ""
        if callable(proc_unit_fn):
            try:
                proc_unit = proc_unit_fn(pid) or ""
            except Exception:
                proc_unit = ""
        if isinstance(proc_unit, str) and proc_unit in registered:
            pids.add(pid)
            continue
        if not callable(proc_container_fn):
            continue
        try:
            container = proc_container_fn(pid) or ""
        except Exception:
            container = ""
        if not container:
            continue
        container = str(container).strip()
        if container_owners.get(container):
            pids.add(pid)
            continue
        if container_owners:
            name = _host_container_field(
                host, "docker_container_name", container)
            if name and container_owners.get(name):
                pids.add(pid)
                continue
        if project_owners:
            project = _host_container_field(
                host, "docker_container_project", container)
            if project and project_owners.get(project):
                pids.add(pid)
                continue
        if file_owners:
            matched = False
            for path in _host_container_files(host, container):
                owner = file_owners.get(os.path.normpath(path))
                if owner:
                    matched = True
                    break
            if not matched:
                for path in file_owners:
                    if _host_compose_file_has_cid(host, path, container):
                        matched = True
                        break
            if matched:
                pids.add(pid)
    return frozenset(pids)


# ==================== 查询接口 ====================


def active_lease_domains(gpus) -> set[str]:
    """目标卡上当前活跃（未释放/未暖）LLM 租约的域集合。"""
    target = _target_set(gpus)
    if not target:
        return set()
    with _LOCK:
        for entry in _GROUPS.values():
            if not isinstance(entry, dict):
                continue
            if (entry.get("releasing") or entry.get("stopping")
                    or entry.get("warm") or entry.get("center_released")):
                continue
            if _gpus_intersect(entry, target):
                return {DOMAIN}
    return set()


def has_activity_on_gpus(gpus) -> bool:
    """目标卡上是否存在 LLM 账本条目、孤儿租约或调度表行相交。"""
    target = _target_set(gpus)
    if not target:
        return False
    with _LOCK:
        for entry in _GROUPS.values():
            if isinstance(entry, dict) and _gpus_intersect(entry, target):
                return True
        for cur in _ORPHANS.values():
            if isinstance(cur, dict) and _gpus_intersect(cur, target):
                return True
    for row in _rows().values():
        if set(row["gpus"]) & target:
            return True
    return False


def warm_on_gpus(gpus) -> bool:
    """目标卡上是否存在暖组（中心已释放、unit/显存保留）。"""
    target = _target_set(gpus)
    if not target:
        return False
    with _LOCK:
        for entry in _GROUPS.values():
            if not isinstance(entry, dict):
                continue
            is_warm = bool(entry.get("warm")
                           and entry.get("center_released"))
            if not is_warm and not entry.get("warm_pending"):
                continue
            if _gpus_intersect(entry, target):
                return True
    return False


def warm_pending_on_gpus(gpus) -> bool:
    """目标卡上是否有 LLM 组中心热退租释放进行中（warm_pending）。

    所有域 prepare 等待在途 warm_pending 收敛后再判活跃租约/驱逐，避免中心
    已释放但节点尚未回锁收敛的窗口内误报“仍有活跃租约”。
    """
    target = _target_set(gpus)
    if not target:
        return False
    with _LOCK:
        for entry in _GROUPS.values():
            if not isinstance(entry, dict) or not entry.get("warm_pending"):
                continue
            if _gpus_intersect(entry, target):
                return True
    return False


def has_active_same_domain_group(gpus) -> bool:
    """目标卡上是否存在 LLM 域未停止/未释放的组（活跃或暖）。"""
    target = _target_set(gpus)
    if not target:
        return False
    with _LOCK:
        for entry in _GROUPS.values():
            if not isinstance(entry, dict):
                continue
            if not _group_active_like(entry):
                continue
            if _gpus_intersect(entry, target):
                return True
    return False


# ==================== 驱逐（别的域 prepare 时卸载 LLM unit） ====================


def _matching_ledger_entries_locked(row: dict, model: str) -> list:
    """返回调度表行对应的账本条目（按 unit 或 (model,gpus) 匹配）。"""
    unit = str(row.get("unit") or "")
    gpus = list(row.get("gpus") or [])
    out = []
    for entry in _GROUPS.values():
        if not isinstance(entry, dict):
            continue
        same_unit = str(entry.get("unit") or "") == unit and unit
        same_key = (str(entry.get("model") or "") == str(model)
                    and sorted(int(g) for g in (entry.get("gpus") or [])
                               if not isinstance(g, bool)) == gpus)
        if same_unit or same_key:
            out.append(entry)
    return out


def _finalize_evicted_entries_locked(entries: list) -> None:
    for cur in entries:
        cur["users"] = 0
        cur["active"] = 0
        cur["accepting"] = False
        cur["stopping"] = False
        cur["releasing"] = False
        cur["release_pending"] = False
        cur["warm"] = False
        cur["warm_pending"] = False
        cur["center_released"] = True
        cur["idle_since"] = None
        cur["yielding"] = False
        cur["yielding_to"] = None
        cur.pop("_yield_prev_accepting", None)
        cur.pop("_evicting", None)
        cur.pop("_evict_created", None)
        cur.pop("_center_releasing", None)
        cur["release_reason"] = None
        cur["last_error"] = ""


def _evict_entry_active(cur: dict) -> bool:
    """驱逐回锁时判定条目是否已变成活跃（被 adopt / 未退租约）。"""
    if not isinstance(cur, dict):
        return False
    if cur.get("_starting") or cur.get("accepting") is True:
        return True
    if _inflight(cur):
        return True
    if not cur.get("center_released") and not cur.get("warm"):
        return True
    return False


def _evict_rollback_locked(pending: list, token, detail: str = "",
                           unit_stopped: bool = False) -> bool:
    """恢复仍带本 token 驱逐标记的条目原状态；返回是否发现被激活的条目。

    unit_stopped=True 表示 stop_and_confirm 已成功（unit 已停），只是后续
    核验失败：此时不能恢复成 warm（账本会与“unit 已停”不一致），必须降级
    为冷惰性条目（warm=False、center_released=True），由下一次 adopt 重新启动。
    """
    active_seen = False
    for item in pending:
        cur = _GROUPS.get(item["key"])
        if item.get("created"):
            if cur is item["entry"] and cur.get("_evicting") is token:
                _GROUPS.pop(item["key"], None)
            continue
        if cur is not item["entry"] or cur.get("_evicting") is not token:
            if cur is not None and _evict_entry_active(cur):
                active_seen = True
            continue
        if _evict_entry_active(cur):
            cur.pop("_evicting", None)
            cur.pop("_evict_created", None)
            active_seen = True
            continue
        if unit_stopped:
            cur["accepting"] = False
            cur["warm"] = False
            cur["warm_pending"] = False
            cur["center_released"] = True
            cur["stopping"] = False
            cur["releasing"] = False
            cur["release_pending"] = False
            cur["release_reason"] = None
            cur["idle_since"] = None
            cur["yielding"] = False
            cur["yielding_to"] = None
            cur.pop("_yield_prev_accepting", None)
            cur["last_error"] = detail or "unit 已停止，核验未通过"
        else:
            cur["accepting"] = item["saved_accepting"]
            cur["last_error"] = (detail if detail
                                 else item["saved_last_error"])
        cur.pop("_evicting", None)
        cur.pop("_evict_created", None)
    return active_seen


# 驱逐核验时跳过整卡显存总阈值的哨兵值（只看被驱逐 unit 自身的进程/容器）
_EVICT_VRAM_BYPASS_MB = 1 << 30


def _release_verified_for_evict(host, units, unit, gpus, vram_mb):
    """驱逐核验：只要求被驱逐 unit 自身已退出且无其进程/容器。

    先按正常阈值调用 release_verified；仅当失败原因是整卡显存残留（说明
    unit 已非 active 且卡上没有该 unit 的进程/容器）时，以无限阈值复核，
    跳过同卡其它 unit/外部引擎占用的显存总量。unit 仍有自身进程/容器或
    状态异常时的失败不豁免。
    """
    try:
        verified = units.release_verified(host, unit, gpus, vram_mb)
    except Exception as exc:
        verified = (False, str(exc))
    if not isinstance(verified, (tuple, list)) or len(verified) != 2:
        verified = (False, "核验返回非法")
    v_ok = bool(verified[0])
    v_detail = str(verified[1] or "")
    if v_ok:
        return True, ""
    if "显存残留" not in v_detail:
        return False, v_detail or "核验未通过"
    try:
        again = units.release_verified(host, unit, gpus,
                                       _EVICT_VRAM_BYPASS_MB)
    except Exception as exc:
        return False, str(exc)[:160] or v_detail
    if not isinstance(again, (tuple, list)) or len(again) != 2:
        return False, v_detail
    if bool(again[0]):
        return True, ""
    return False, str(again[1] or v_detail)


def evict_for_prepare(target_gpus, dom, model=None):
    """目标卡准备给 dom 使用前卸载相交的 LLM unit，返回 (ok, detail)。

    以调度表 + unit 实时动作为准（账本只是加速缓存，BFF 重启后账本为空也要
    能驱逐已登记且仍在运行的 unit）：
    - 遍历调度表里 gpus 与目标卡相交的模型行；``dom == "LLM"`` 时必须提供
      请求模型 ``model``，缺失/为空 fail-closed 返回
      ``(False, "LLM 域驱逐需要请求模型")``；跳过请求模型自己的 unit；
    - 命中 unit 在账本里仍有未退的 active 租约时不停止，返回
      ``(False, "LLM 仍有活跃租约")``；
    - 锁内把命中条目置为驱逐中（``_evicting`` 标记 + accepting=False），
      锁外 `stop_and_confirm` 再 `release_verified`，回锁只对仍带标记且未
      变成活跃的条目收敛；任一步失败恢复原状态并返回
      ``(False, 中文说明)``，不放行。
    只处理调度表登记的 unit；调度表为空时不探测任何 unit。
    """
    dom_s = str(dom or "").strip().upper()
    keep_model = None
    if dom_s == DOMAIN:
        if not (isinstance(model, str) and model.strip()):
            return (False, "LLM 域驱逐需要请求模型")
        keep_model = model.strip()
    target = _target_set(target_gpus)
    if not target:
        return (True, "")
    units = _units()
    if units is None:
        return (True, "")
    rows = _rows()
    if not rows:
        return (True, "")
    candidates = []
    for row_model in sorted(rows):
        row = rows[row_model]
        if not (set(row["gpus"]) & target):
            continue
        if dom_s == DOMAIN and row_model == keep_model:
            continue
        candidates.append((row_model, row))
    if not candidates:
        return (True, "")

    token = object()
    pending = []
    with _LOCK:
        # 预检：未退 active 租约 / 启动中 / 已在驱逐 -> fail-closed，不停任何 unit
        for row_model, row in candidates:
            for entry in _matching_ledger_entries_locked(row, row_model):
                if entry.get("_evicting"):
                    return (False, "LLM 驱逐进行中，请稍后重试")
                if entry.get("_starting"):
                    return (False, "LLM 仍有活跃租约")
                if _evict_entry_active(entry):
                    return (False, "LLM 仍有活跃租约")
        # 锁内标记驱逐中（无账本条目的调度表单位也建占位条目以阻止并发 adopt）
        try:
            for row_model, row in candidates:
                entries = _matching_ledger_entries_locked(row, row_model)
                if not entries:
                    key = _group_key(row_model, row["gpus"])
                    if key in _GROUPS:
                        _evict_rollback_locked(pending, token)
                        return (False, "LLM 驱逐无法标记同卡组条目")
                    placeholder = {
                        "id": "",
                        "epoch": 0,
                        "expires": 0.0,
                        "gpus": list(row["gpus"]),
                        "model": row_model,
                        "unit": row["unit"],
                        "users": 0,
                        "active": 0,
                        "accepting": False,
                        "idle_since": None,
                        "stopping": False,
                        "releasing": False,
                        "release_pending": False,
                        "release_reason": None,
                        "center_released": True,
                        "warm": False,
                        "warm_pending": False,
                        "yielding": False,
                        "yielding_to": None,
                        "group_id": row["group_id"],
                        "kind": row["kind"],
                        "port": row["port"],
                        "health_path": row["health_path"],
                        "last_error": "",
                        "_evicting": token,
                        "_evict_created": True,
                    }
                    _GROUPS[key] = placeholder
                    pending.append({
                        "key": key,
                        "entry": placeholder,
                        "created": True,
                        "row_model": row_model,
                        "saved_accepting": False,
                        "saved_last_error": "",
                    })
                    continue
                for entry in entries:
                    key = None
                    for k, val in _GROUPS.items():
                        if val is entry:
                            key = k
                            break
                    if key is None:
                        _evict_rollback_locked(pending, token)
                        return (False, "LLM 驱逐无法定位账本条目")
                    pending.append({
                        "key": key,
                        "entry": entry,
                        "created": False,
                        "row_model": row_model,
                        "saved_accepting": entry.get("accepting", True),
                        "saved_last_error": entry.get("last_error", ""),
                    })
                    entry["accepting"] = False
                    entry["_evicting"] = token
        except Exception as exc:
            _evict_rollback_locked(pending, token)
            logger.warning("LLM 驱逐标记异常", exc_info=True)
            return (False, "LLM 驱逐标记异常：%s" % str(exc)[:120])

    host = _host()
    for row_model, row in candidates:
        unit = str(row["unit"])
        gpus = list(row["gpus"])
        row_items = [m for m in pending if m["row_model"] == row_model]
        try:
            stop_ok = bool(units.stop_and_confirm(host, unit,
                                                  STOP_TIMEOUT_S))
        except Exception:
            logger.warning("LLM unit 停止异常 unit=%s", unit, exc_info=True)
            stop_ok = False
        if not stop_ok:
            detail = "停止失败: %s" % unit
            with _LOCK:
                active_seen = _evict_rollback_locked(pending, token, detail)
            if active_seen:
                return (False, "LLM 驱逐期间出现活跃租约")
            return (False, "LLM unit %s 停止失败" % unit)
        v_ok, v_detail = _release_verified_for_evict(
            host, units, unit, gpus, _vram_release_mb())
        if not v_ok:
            detail = "LLM unit %s 卸载核验未通过" % unit
            if v_detail:
                detail += "：%s" % v_detail
            with _LOCK:
                active_seen = _evict_rollback_locked(
                    pending, token, detail, unit_stopped=True)
            if active_seen:
                return (False, "LLM 驱逐期间出现活跃租约")
            return (False, detail)
        # 回锁核对并只收敛仍带本 token 标记的条目
        with _LOCK:
            matches = _matching_ledger_entries_locked(row, row_model)
            if any(_evict_entry_active(e) for e in matches):
                _evict_rollback_locked(pending, token,
                                       "LLM 驱逐期间出现活跃租约")
                return (False, "LLM 驱逐期间出现活跃租约")
            for item in row_items:
                cur = _GROUPS.get(item["key"])
                if cur is not item["entry"] \
                        or cur.get("_evicting") is not token:
                    _evict_rollback_locked(pending, token,
                                           "LLM 驱逐状态已变更")
                    return (False, "LLM 驱逐状态已变更，放弃收敛")
            for item in row_items:
                if item.get("created"):
                    _GROUPS.pop(item["key"], None)
                else:
                    cur = item["entry"]
                    _finalize_evicted_entries_locked([cur])
                    cur.pop("_evicting", None)
                    cur.pop("_evict_created", None)
            remove_ids = {id(m) for m in row_items}
            pending = [m for m in pending if id(m) not in remove_ids]
    return (True, "")


# ==================== 请求生命周期（adopt / 结束引用） ====================


def _map_adopt_exception(exc) -> LlmDomainError:
    """把中心 adopt 异常映射为节点侧错误（404/409/410 视为未接单）。"""
    if isinstance(exc, LlmDomainError):
        code = int(exc.status_code)
        detail = exc.detail
    else:
        code = _exc_status_code(exc)
        detail = str(exc)[:160]
    if code in (404, 409, 410):
        return LlmDomainError(400, "LLM adopt 未接单（HTTP %d）" % code)
    if code in (400, 429, 503):
        return LlmDomainError(code, "LLM adopt 失败：%s" % detail)
    return LlmDomainError(503, "LLM adopt 结果不明：%s" % detail)


def adopt_placement(model, placement_id, request_id, attempt_id,
                    timeout: float = 15.0) -> dict:
    """为一次 LLM 请求向中心兑换租约并确保对应 unit 已启动/可复用。

    返回 {"lease_id", "epoch", "model", "unit", "gpus", "group_id", "port",
    "health_path", "users"}；失败抛 LlmDomainError(status_code, 中文说明)。
    """
    model_s = str(model or "").strip()
    rows = _rows()
    if not model_s or model_s not in rows:
        raise LlmDomainError(400, "模型不在本机 LLM 调度表: %s" % model_s)
    if not (isinstance(placement_id, str) and placement_id
            and isinstance(request_id, str) and request_id
            and isinstance(attempt_id, str) and attempt_id):
        raise LlmDomainError(400, "缺少或非法 LLM 放置标识")
    row = rows[model_s]
    gpus = list(row["gpus"])
    gid = row["group_id"]
    key = _group_key(model_s, gpus)
    payload = {
        "placement_id": placement_id,
        "request_id": request_id,
        "attempt_id": attempt_id,
        "domain": DOMAIN,
        "model": model_s,
        "group_id": gid,
        "gpus": gpus,
        "workers": int(row["workers_total"]),
        "mem_budget_mb": 0,
    }
    adapter = _ADAPTER
    post = getattr(adapter, "lease_post", None) if adapter is not None else None
    if not callable(post):
        raise LlmDomainError(503, "中心租约回调未配置")
    # 1) 进入 lease_post 前先锁内检查本地条目可接纳（正在启动/驱逐/释放/
    #    让路/配置待释放一律可重试 503，不向中心发起 adopt）；同卡组有租约
    #    正在向中心释放时同样拒绝，避免复用即将被释放的租约。
    with _LOCK:
        denial = _adopt_denial_locked(_GROUPS.get(key))
        if not denial and _group_center_releasing_locked(gpus):
            denial = "LLM 租约正在释放，请稍后重试"
        if denial:
            raise LlmDomainError(503, denial)
    # 2) 向中心兑换租约
    try:
        resp = post("/api/cluster/lease/adopt", payload, float(timeout))
    except Exception as exc:
        raise _map_adopt_exception(exc) from exc
    if not isinstance(resp, dict):
        raise LlmDomainError(503, "LLM adopt 未成功")
    if resp.get("ok") is not True:
        code = _resp_status_code(resp)
        if code in (404, 409, 410):
            raise LlmDomainError(
                400, "LLM adopt 未接单（HTTP %d）" % code)
        if code in (400, 429, 503):
            raise LlmDomainError(
                code, "LLM adopt 失败（HTTP %d）" % code)
        raise LlmDomainError(503, "LLM adopt 未成功")
    lid = resp.get("lease_id")
    ep = resp.get("epoch")
    if (not isinstance(lid, str) or not lid or isinstance(ep, bool)
            or not isinstance(ep, int) or ep < 0):
        raise LlmDomainError(502, "LLM adopt 响应形状不匹配")
    raw_gpus = resp.get("gpus")
    gpus_ok = False
    if isinstance(raw_gpus, list) and all(
            isinstance(g, int) and not isinstance(g, bool) for g in raw_gpus):
        gpus_ok = sorted(raw_gpus) == gpus
    shape_ok = (
        str(resp.get("domain") or "").strip().upper() == DOMAIN
        and resp.get("model") == model_s
        and resp.get("group_id") == gid
        and gpus_ok)
    if "workers" in resp:
        rw = resp.get("workers")
        if isinstance(rw, bool) or rw != payload["workers"]:
            shape_ok = False
    if "mem_budget_mb" in resp:
        rm = resp.get("mem_budget_mb")
        if isinstance(rm, bool) or rm != 0:
            shape_ok = False
    if not shape_ok:
        # 中心已授予租约：任何失败路径都必须登记待释放并回收
        _recover_granted_lease(resp, model_s, row, "adopt_shape")
        raise LlmDomainError(502, "LLM adopt 响应形状不匹配")
    raw_exp = resp.get("expires_at")
    try:
        expires = float(raw_exp) if raw_exp is not None else 0.0
        if not math.isfinite(expires) or expires < 0:
            expires = 0.0
    except (TypeError, ValueError):
        expires = 0.0

    # 3) 锁内采纳或建条目；复核本地状态（期间可能被驱逐/让路/配置变更）
    warm_reuse = False
    with _LOCK:
        cur = _GROUPS.get(key)
        denial = _adopt_denial_locked(cur)
        if not denial and _group_center_releasing_locked(gpus):
            denial = "LLM 租约正在释放，请稍后重试"
        if denial:
            need_recover = True
        else:
            need_recover = False
            if cur is not None:
                was_warm = bool(cur.get("warm")
                                and cur.get("center_released"))
                warm_reuse = was_warm
                cur["id"] = lid
                cur["epoch"] = int(ep)
                cur["expires"] = expires
                cur["model"] = model_s
                cur["unit"] = row["unit"]
                cur["gpus"] = gpus
                cur["group_id"] = gid
                cur["kind"] = row["kind"]
                cur["port"] = row["port"]
                cur["health_path"] = row["health_path"]
                cur["accepting"] = True
                cur["stopping"] = False
                cur["releasing"] = False
                cur["release_pending"] = False
                cur["release_reason"] = None
                cur["center_released"] = False
                cur["warm"] = False
                cur["warm_pending"] = False
                cur["yielding"] = False
                cur["yielding_to"] = None
                cur.pop("_yield_prev_accepting", None)
                cur["idle_since"] = None
                cur["last_error"] = ""
                cur["users"] = int(cur.get("users") or 0) + 1
                cur["active"] = int(cur.get("active") or 0) + 1
                # 暖组复用也要在锁外核验 unit 存活/就绪；置 _starting 阻止
                # 并发 adopt 在核验/补启动完成前拿到成功响应。
                cur["_starting"] = True
                need_start = True
                entry = cur
            else:
                entry = {
                    "id": lid,
                    "epoch": int(ep),
                    "expires": expires,
                    "gpus": gpus,
                    "model": model_s,
                    "unit": row["unit"],
                    "users": 1,
                    "active": 1,
                    "accepting": True,
                    "idle_since": None,
                    "stopping": False,
                    "releasing": False,
                    "release_pending": False,
                    "release_reason": None,
                    "center_released": False,
                    "warm": False,
                    "warm_pending": False,
                    "yielding": False,
                    "yielding_to": None,
                    "group_id": gid,
                    "kind": row["kind"],
                    "port": row["port"],
                    "health_path": row["health_path"],
                    "last_error": "",
                    "_starting": True,
                }
                _GROUPS[key] = entry
                need_start = True
            view = {
                "lease_id": lid,
                "epoch": int(ep),
                "model": model_s,
                "unit": row["unit"],
                "gpus": gpus,
                "group_id": gid,
                "port": row["port"],
                "health_path": row["health_path"],
                "users": int(entry["users"]),
            }
    if need_recover:
        _recover_granted_lease(resp, model_s, row, "adopt_state_changed")
        raise LlmDomainError(503, "LLM 组状态已变化，已回收租约，请重试")
    if not need_start:
        return view

    # 4) 锁外核实/启动 unit（冷组或活跃组 unit 可能已不在；暖组也必须核验）
    units = _units()
    started = True
    if units is None:
        started = False
    else:
        host = _host()
        if warm_reuse:
            try:
                state = units.unit_state(host, row["unit"])
            except Exception:
                state = "unknown"
            ready_ok = (state == "active")
            if ready_ok:
                ready_fn = getattr(units, "is_ready", None)
                if callable(ready_fn):
                    try:
                        ready_ok = bool(ready_fn(
                            host, row["port"], row["health_path"],
                            apikey=str(row.get("apikey") or "")))
                    except Exception:
                        ready_ok = False
            if ready_ok:
                started = True
            else:
                try:
                    started = bool(units.start(
                        host, row["unit"], START_TIMEOUT_S,
                        port=row["port"],
                        health_path=row["health_path"],
                        apikey=str(row.get("apikey") or "")))
                except Exception:
                    logger.warning("LLM unit 启动异常 unit=%s",
                                   row["unit"], exc_info=True)
                    started = False
        else:
            try:
                state = units.unit_state(host, row["unit"])
            except Exception:
                state = "unknown"
            if state != "active":
                try:
                    started = bool(units.start(
                        host, row["unit"], START_TIMEOUT_S,
                        port=row["port"],
                        health_path=row["health_path"],
                        apikey=str(row.get("apikey") or "")))
                except Exception:
                    logger.warning("LLM unit 启动异常 unit=%s",
                                   row["unit"], exc_info=True)
                    started = False
    if started:
        release_now = False
        found = False
        with _LOCK:
            cur = _GROUPS.get(key)
            if (cur is not None and str(cur.get("id") or "") == lid
                    and int(cur.get("epoch") or 0) == int(ep)):
                found = True
                cur.pop("_starting", None)
                revoked = bool(cur.get("_revoked_pending"))
                config_release = bool(
                    cur.get("_config_release")
                    or (cur.get("accepting") is False
                        and cur.get("release_reason") == "config"))
                cur.pop("_revoked_pending", None)
                cur.pop("_config_release", None)
                if revoked:
                    release_now = _mark_revoked_cold_release_locked(cur)
                elif config_release:
                    # 冷启动期间配置变更：尊重待释放意图，不恢复接单
                    cur["accepting"] = False
                    cur["release_reason"] = "config"
                    cur["yielding"] = False
                    cur["yielding_to"] = None
                    cur.pop("_yield_prev_accepting", None)
                    cur["idle_since"] = None
                    cur["last_error"] = ""
                    if not _inflight(cur):
                        _mark_cold_release_locked(cur, "config")
                        release_now = True
                else:
                    cur["accepting"] = True
                view["users"] = int(cur.get("users") or 0)
        if found:
            if release_now:
                try:
                    _start_cold_release(key)
                except Exception:
                    logger.warning("LLM 启动后待释放收敛启动异常 %s:%s",
                                   lid, ep, exc_info=True)
            return view
        _recover_granted_lease(resp, model_s, row, "adopt_identity_changed")
        raise LlmDomainError(503, "LLM 组状态已变化，已回收租约，请重试")

    # 5) 启动失败：仅在 users/active 归零且租约身份复核一致时释放租约
    rel_now = False
    orphan_now = False
    with _LOCK:
        cur = _GROUPS.get(key)
        if (cur is not None and str(cur.get("id") or "") == lid
                and int(cur.get("epoch") or 0) == int(ep)):
            cur.pop("_starting", None)
            cur.pop("_revoked_pending", None)
            cur.pop("_config_release", None)
            cur["users"] = max(0, int(cur.get("users") or 0) - 1)
            cur["active"] = max(0, int(cur.get("active") or 0) - 1)
            cur["last_error"] = "unit 启动失败: %s" % row["unit"]
            if cur["users"] == 0 and cur["active"] == 0:
                cur["accepting"] = False
                cur["stopping"] = True
                cur["releasing"] = True
                cur["release_pending"] = True
                cur["release_reason"] = "start_failed"
                cur["idle_since"] = None
                rel_now = True
            else:
                # 仍有其它请求引用：不得释放租约；停止接单，归零后由 sweep 释放
                cur["accepting"] = False
                cur["release_reason"] = "start_failed"
                cur["idle_since"] = None
        else:
            orphan_now = True
    if rel_now:
        # 启动失败/超时：unit 可能仍在 activating 占显存，释放中心租约前必须
        # 先 stop_and_confirm 再 release_verified；核验不过时不释放，保持
        # releasing 状态交由 sweep/保活重试（_cold_release_key 同样先停再核验）。
        stop_ok = False
        verify_ok = False
        verify_detail = ""
        if units is not None:
            host = _host()
            try:
                stop_ok = bool(units.stop_and_confirm(
                    host, row["unit"], STOP_TIMEOUT_S))
            except Exception:
                logger.warning("LLM 启动失败后停止异常 unit=%s",
                               row["unit"], exc_info=True)
                stop_ok = False
            if stop_ok:
                try:
                    verified = units.release_verified(
                        host, row["unit"], list(row["gpus"]),
                        _vram_release_mb())
                except Exception as exc:
                    verified = (False, str(exc))
                if (isinstance(verified, (tuple, list))
                        and len(verified) == 2):
                    verify_ok = bool(verified[0])
                    verify_detail = str(verified[1] or "")
                else:
                    verify_ok = False
                    verify_detail = "核验返回非法"
        if not stop_ok or not verify_ok:
            detail = (("停止失败: %s" % row["unit"]) if not stop_ok
                      else (verify_detail or "核验未通过"))
            with _LOCK:
                cur = _GROUPS.get(key)
                if (cur is not None and cur.get("releasing")
                        and cur.get("release_reason") == "start_failed"
                        and str(cur.get("id") or "") == lid
                        and int(cur.get("epoch") or 0) == int(ep)):
                    cur["last_error"] = "启动失败后清理未通过: %s" % detail
            raise LlmDomainError(
                503, "LLM unit 启动失败: %s（清理核验未通过：%s）"
                % (row["unit"], detail))
        # 释放前在锁内复核 users、active、租约身份与共享持有者
        other_holds = False
        can_release = False
        captured = None
        with _LOCK:
            cur = _GROUPS.get(key)
            can_release = bool(
                cur is not None and cur.get("releasing")
                and cur.get("release_reason") == "start_failed"
                and int(cur.get("users") or 0) == 0
                and int(cur.get("active") or 0) == 0
                and str(cur.get("id") or "") == lid
                and int(cur.get("epoch") or 0) == int(ep)
                and not cur.get("_center_releasing"))
            if can_release:
                other_holds = _lease_held_by_other_group_locked(
                    lid, ep, key)
                if other_holds:
                    # 共享租约仍有其它条目持有：只做本地释放，由最后一个
                    # 持有者做那一次中心释放
                    cur["center_released"] = True
                    cur["warm"] = False
                    cur["warm_pending"] = False
                    cur["stopping"] = False
                    cur["releasing"] = False
                    cur["release_pending"] = False
                    cur["release_reason"] = None
                    cur["last_error"] = ""
                    cur["accepting"] = False
                    cur["idle_since"] = None
                    cur["users"] = 0
                    cur["active"] = 0
                else:
                    cur["_center_releasing"] = True
                    captured = cur
        if can_release and not other_holds:
            try:
                rel_ok = _adapter_release_lease(lid, ep) is not False
            except Exception:
                rel_ok = False
            with _LOCK:
                captured.pop("_center_releasing", None)
                cur = _GROUPS.get(key)
                if not rel_ok:
                    if cur is captured:
                        cur["last_error"] = "启动失败后中心释放失败"
                elif (cur is captured and cur.get("releasing")
                        and cur.get("release_reason") == "start_failed"
                        and int(cur.get("users") or 0) == 0
                        and int(cur.get("active") or 0) == 0
                        and str(cur.get("id") or "") == lid
                        and int(cur.get("epoch") or 0) == int(ep)):
                    cur["center_released"] = True
                    cur["warm"] = False
                    cur["stopping"] = False
                    cur["releasing"] = False
                    cur["release_pending"] = False
                    cur["release_reason"] = None
                    cur["last_error"] = ""
    elif orphan_now:
        _recover_granted_lease(resp, model_s, row, "start_failed_orphan")
    raise LlmDomainError(503, "LLM unit 启动失败: %s" % row["unit"])


def _find_for_end_locked(lease_id, epoch=None, model=None):
    """请求结束时定位组条目：优先仍有在途引用的同租约条目（共享租约可区分）。

    正在启动（``_starting``）的条目延后选择：共享租约下它的引用不应
    被别的请求结束误扣。
    """
    lid = str(lease_id or "")
    if not lid:
        return None
    wanted_model = str(model or "").strip()
    matches = []
    for entry in _GROUPS.values():
        if not isinstance(entry, dict):
            continue
        if str(entry.get("id") or "") != lid:
            continue
        if epoch is not None:
            try:
                if int(entry.get("epoch") or 0) != int(epoch):
                    continue
            except (TypeError, ValueError):
                continue
        if wanted_model and str(entry.get("model") or "") != wanted_model:
            continue
        matches.append(entry)
    if not matches:
        return None
    ordered = ([e for e in matches if not e.get("_starting")]
               + [e for e in matches if e.get("_starting")])
    for entry in ordered:
        try:
            if (int(entry.get("users") or 0) > 0
                    or int(entry.get("active") or 0) > 0):
                return entry
        except (TypeError, ValueError):
            continue
    return ordered[0]


def end_request(lease_id, epoch=None, model=None) -> None:
    """请求结束：引用减一；归零后开始空闲计时（让路组由 sweep 立即冷退租）。"""
    lid = str(lease_id or "")
    if not lid:
        return
    with _LOCK:
        cur = _find_for_end_locked(lid, epoch, model=model)
        if cur is None:
            return
        cur["users"] = max(0, int(cur.get("users") or 0) - 1)
        cur["active"] = max(0, int(cur.get("active") or 0) - 1)
        if cur["users"] == 0 and cur["active"] == 0:
            if cur.get("yielding"):
                cur["idle_since"] = None
            elif (not cur.get("releasing") and not cur.get("stopping")
                  and not cur.get("center_released")
                  and not cur.get("warm")
                  and not cur.get("warm_pending")):
                if cur.get("idle_since") is None:
                    cur["idle_since"] = _now()


# ==================== 空闲退租与释放 ====================


def _warm_release_current(lid: str, ep: int, idle_at=None, now=None,
                          model=None) -> bool:
    """空闲热退租：只向中心回报释放，不停 unit、不卸载显存。

    共享租约（同域同卡集不同模型）下只有最后一个归零的条目向中心释放；
    其它条目只做本地暖标记。按 (lease_id, epoch, model) 定位条目。
    """
    if _units() is None:
        return False
    now_v = _now() if now is None else float(now)
    grace = _grace_s()
    model_s = str(model or "").strip()
    with _LOCK:
        cur = _find_locked(lid, ep, model=model_s or None)
        if (cur is None or cur.get("warm") or cur.get("center_released")
                or cur.get("releasing") or cur.get("stopping")
                or cur.get("warm_pending") or cur.get("yielding")
                or cur.get("_center_releasing")):
            return False
        if _inflight(cur) or cur.get("accepting") is False:
            return False
        cur_idle = cur.get("idle_since")
        if (isinstance(cur_idle, bool)
                or not isinstance(cur_idle, (int, float))):
            return False
        if idle_at is not None and float(cur_idle) != float(idle_at):
            return False
        if now_v - float(cur_idle) < grace:
            return False
        key = _group_key(cur.get("model"), cur.get("gpus") or [])
        other_holds = _lease_held_by_other_group_locked(lid, ep, key)
        cur["accepting"] = False
        cur["warm_pending"] = True
        cur["idle_since"] = None
        if other_holds:
            # 共享租约仍有其它条目持有：本地暖退租，不调用中心；由最后
            # 一个归零的条目做那一次中心释放。
            cur["warm"] = True
            cur["center_released"] = True
            cur["warm_pending"] = False
            cur["stopping"] = False
            cur["releasing"] = False
            cur["release_pending"] = False
            cur["release_reason"] = None
            cur["yielding"] = False
            cur["yielding_to"] = None
            cur.pop("_yield_prev_accepting", None)
            cur["last_error"] = ""
            return True
        cur["_center_releasing"] = True
        captured = cur
    try:
        rel = _adapter_release_lease(lid, ep)
    except Exception as exc:
        rel = False
        err = str(exc)[:160]
    else:
        err = ""
    if rel is False:
        with _LOCK:
            cur = _GROUPS.get(key)
            if cur is captured:
                cur.pop("_center_releasing", None)
                if (cur.get("warm_pending")
                        and not cur.get("releasing")
                        and not cur.get("stopping")):
                    cur["warm_pending"] = False
                    cur["accepting"] = True
                    cur["idle_since"] = now_v
                    cur["last_error"] = "中心释放失败: %s" % err
            else:
                captured.pop("_center_releasing", None)
        return False
    with _LOCK:
        cur = _GROUPS.get(key)
        if cur is not captured:
            captured.pop("_center_releasing", None)
            return False
        cur.pop("_center_releasing", None)
        if (not cur.get("warm_pending")
                or cur.get("releasing") or cur.get("stopping")):
            return False
        if (str(cur.get("id") or "") != lid
                or int(cur.get("epoch") or 0) != int(ep)):
            return False
        if _inflight(cur):
            return False
        cur["warm"] = True
        cur["center_released"] = True
        cur["warm_pending"] = False
        cur["accepting"] = False
        cur["stopping"] = False
        cur["releasing"] = False
        cur["release_pending"] = False
        cur["release_reason"] = None
        cur["idle_since"] = None
        cur["yielding"] = False
        cur["yielding_to"] = None
        cur.pop("_yield_prev_accepting", None)
        cur["last_error"] = ""
    return True


def _finalize_cold_release_fields_locked(cur: dict) -> None:
    cur["center_released"] = True
    cur["warm"] = False
    cur["warm_pending"] = False
    cur["stopping"] = False
    cur["releasing"] = False
    cur["release_pending"] = False
    cur["accepting"] = False
    cur["idle_since"] = None
    cur["yielding"] = False
    cur["yielding_to"] = None
    cur.pop("_yield_prev_accepting", None)
    cur.pop("_center_releasing", None)
    cur["release_reason"] = None
    cur["last_error"] = ""
    cur["users"] = 0
    cur["active"] = 0


def _same_release_identity(cur: dict, snap: dict) -> bool:
    try:
        return (str(cur.get("id") or "") == str(snap.get("id") or "")
                and int(cur.get("epoch") or 0) == int(snap.get("epoch") or 0)
                and str(cur.get("unit") or "") == str(snap.get("unit") or "")
                and list(cur.get("gpus") or []) == list(snap.get("gpus") or []))
    except (TypeError, ValueError):
        return False


def _cold_release_thread_alive(key) -> bool:
    """指定组键是否正在执行冷退租后台线程。"""
    with _RELEASE_THREADS_LOCK:
        rec = _RELEASE_THREADS.get(key)
        if not isinstance(rec, dict):
            return False
        thread = rec.get("thread")
        stop_ev = rec.get("stop")
        return bool(thread is not None and thread.is_alive()
                    and not (stop_ev is not None and stop_ev.is_set()))


def _cold_release_worker(key, stop_ev) -> None:
    try:
        if stop_ev.is_set():
            return
        try:
            _cold_release_key(key)
        except Exception:
            logger.warning("LLM 冷退租异常 key=%s", key, exc_info=True)
    finally:
        with _RELEASE_THREADS_LOCK:
            rec = _RELEASE_THREADS.get(key)
            if rec is not None and rec.get("stop") is stop_ev:
                _RELEASE_THREADS.pop(key, None)


def _start_cold_release(key) -> bool:
    """启动一次后台冷退租尝试；同 key 已有线程在跑则不重入、不阻塞调用方。"""
    if _units() is None:
        return False
    with _LOCK:
        cur = _GROUPS.get(key)
        if (cur is None or not cur.get("releasing") or _inflight(cur)
                or cur.get("_evicting") or cur.get("_starting")
                or cur.get("_center_releasing")
                or cur.get("_cold_releasing")):
            return False
    with _RELEASE_THREADS_LOCK:
        rec = _RELEASE_THREADS.get(key)
        if isinstance(rec, dict):
            thread = rec.get("thread")
            stop_ev = rec.get("stop")
            if (thread is not None and thread.is_alive()
                    and not (stop_ev is not None and stop_ev.is_set())):
                return False
        stop_ev = threading.Event()
        thread = threading.Thread(
            target=_cold_release_worker, args=(key, stop_ev), daemon=True,
            name="llm-cold-release-%s" % (str(key[0])[:16],))
        _RELEASE_THREADS[key] = {"thread": thread, "stop": stop_ev}
    try:
        thread.start()
    except Exception:
        with _RELEASE_THREADS_LOCK:
            rec = _RELEASE_THREADS.get(key)
            if rec is not None and rec.get("stop") is stop_ev:
                _RELEASE_THREADS.pop(key, None)
        logger.warning("LLM 冷退租线程启动失败 key=%s", key,
                       exc_info=True)
        return False
    return True


def _cold_release_key(key) -> bool:
    """按组键冷退租一次：stop -> release_verified -> 中心 release（如有租约）-> 收敛。

    支持启动接管产生的 ``id=""`` 已退租暖组：``center_released=True`` 时跳过
    中心 release，仅本地停 unit 并核验显存。入口锁内置 ``_cold_releasing``
    防重入标记，同一 key 的 sweep/keepalive 并发调用只会有一次真正执行。
    """
    units = _units()
    if units is None:
        return False
    host = _host()
    with _LOCK:
        cur = _GROUPS.get(key)
        if (cur is None or not cur.get("releasing") or _inflight(cur)
                or cur.get("_evicting") or cur.get("_starting")
                or cur.get("_center_releasing")
                or cur.get("_cold_releasing")):
            return False
        cur["_cold_releasing"] = True
        snap = copy.deepcopy(cur)
        snap.pop("_cold_releasing", None)
    try:
        lid = str(snap.get("id") or "")
        try:
            ep = int(snap.get("epoch") or 0)
        except (TypeError, ValueError):
            ep = 0
        unit = str(snap.get("unit") or "")
        gpus = list(snap.get("gpus") or [])
        try:
            stop_ok = bool(units.stop_and_confirm(
                host, unit, STOP_TIMEOUT_S))
        except Exception:
            logger.warning("LLM unit 停止异常 unit=%s", unit, exc_info=True)
            stop_ok = False
        if not stop_ok:
            with _LOCK:
                cur = _GROUPS.get(key)
                if (cur is not None and cur.get("releasing")
                        and _same_release_identity(cur, snap)):
                    cur["last_error"] = "停止失败: %s" % unit
            return False
        try:
            verified = units.release_verified(host, unit, gpus,
                                              _vram_release_mb())
        except Exception as exc:
            verified = (False, str(exc))
        if not isinstance(verified, (tuple, list)) or len(verified) != 2:
            verified = (False, "核验返回非法")
        v_ok = bool(verified[0])
        v_detail = str(verified[1] or "")
        if not v_ok:
            with _LOCK:
                cur = _GROUPS.get(key)
                if (cur is not None and cur.get("releasing")
                        and _same_release_identity(cur, snap)):
                    cur["last_error"] = v_detail or "核验未通过"
            return False
        captured = None
        if not snap.get("center_released") and lid:
            # 共享租约（同域同卡集不同模型）仍有其它条目持有时不做中心释放，
            # 当前条目在锁内原子地本地释放；由最后一个持有者做那一次中心释放。
            # 锁内置“中心释放进行中”标记，避免并发条目重复调用中心释放、并让
            # 同卡组 adopt 在释放调用期间拒绝（可重试 503）。
            with _LOCK:
                cur = _GROUPS.get(key)
                if (cur is None or not cur.get("releasing")
                        or _inflight(cur) or cur.get("_evicting")
                        or cur.get("_starting")
                        or not _same_release_identity(cur, snap)):
                    return False
                if cur.get("_center_releasing"):
                    return False
                if _lease_held_by_other_group_locked(lid, ep, key):
                    _finalize_cold_release_fields_locked(cur)
                    return True
                cur["_center_releasing"] = True
                captured = cur
            try:
                rel = _adapter_release_lease(lid, ep)
            except Exception as exc:
                rel = False
                v_detail = str(exc)[:160]
            if rel is False:
                with _LOCK:
                    captured.pop("_center_releasing", None)
                    cur = _GROUPS.get(key)
                    if (cur is captured and cur.get("releasing")
                            and _same_release_identity(cur, snap)):
                        cur["last_error"] = "中心释放失败: %s" % v_detail
                return False
        with _LOCK:
            if captured is not None:
                captured.pop("_center_releasing", None)
            cur = _GROUPS.get(key)
            if (cur is None or not cur.get("releasing") or _inflight(cur)
                    or cur.get("_evicting") or cur.get("_starting")
                    or not _same_release_identity(cur, snap)):
                return False
            _finalize_cold_release_fields_locked(cur)
        return True
    finally:
        with _LOCK:
            cur = _GROUPS.get(key)
            if cur is not None:
                cur.pop("_cold_releasing", None)


def idle_release_sweep(now=None) -> None:
    """空闲退租扫描：满宽限热退租（warm）或冷退租；让路组在途归零即冷退租。"""
    if _units() is None:
        return
    now_v = _now() if now is None else float(now)
    warm_enabled = _warm_enabled()
    grace = _grace_s()
    warm_ready = []
    cold_ready = []
    seen = set()
    with _LOCK:
        for key, entry in list(_GROUPS.items()):
            if not isinstance(entry, dict):
                continue
            if entry.get("_evicting") or entry.get("_starting"):
                continue
            lid = str(entry.get("id") or "")
            try:
                ep = int(entry.get("epoch") or 0)
            except (TypeError, ValueError):
                continue
            if entry.get("center_released") and entry.get("warm"):
                if (entry.get("releasing") or entry.get("stopping")
                        or entry.get("release_pending")):
                    if not _inflight(entry) and key not in seen:
                        seen.add(key)
                        cold_ready.append(key)
                    continue
                if warm_enabled or _inflight(entry):
                    continue
                # 中心关闭 warm：卸载旧暖组（中心租约此前已释放；
                # 启动接管条目 id 为空也可按组键本地冷释放）
                entry["warm"] = False
                entry["warm_pending"] = False
                _mark_cold_release_locked(entry, "warm_evict")
                if key not in seen:
                    seen.add(key)
                    cold_ready.append(key)
                continue
            if (entry.get("releasing") or entry.get("stopping")
                    or entry.get("release_pending")):
                if not _inflight(entry) and key not in seen:
                    seen.add(key)
                    cold_ready.append(key)
                continue
            if entry.get("center_released"):
                continue
            if _inflight(entry):
                continue
            if entry.get("yielding"):
                _mark_cold_release_locked(entry, "yield")
                if key not in seen:
                    seen.add(key)
                    cold_ready.append(key)
                continue
            if entry.get("accepting") is False:
                reason = entry.get("release_reason")
                if reason in ("config", "start_failed"):
                    _mark_cold_release_locked(entry, reason)
                    if key not in seen:
                        seen.add(key)
                        cold_ready.append(key)
                continue
            if not lid:
                continue
            idle_since = entry.get("idle_since")
            if (isinstance(idle_since, bool)
                    or not isinstance(idle_since, (int, float))):
                entry["idle_since"] = now_v
                continue
            if now_v - float(idle_since) < grace:
                continue
            if warm_enabled:
                warm_ready.append((key, lid, ep, float(idle_since)))
            else:
                _mark_cold_release_locked(entry, "idle")
                if key not in seen:
                    seen.add(key)
                    cold_ready.append(key)
    for key, lid, ep, idle_at in warm_ready:
        try:
            _warm_release_current(lid, ep, idle_at=idle_at, now=now_v,
                                  model=key[0])
        except Exception:
            logger.warning("LLM 暖退租失败 %s:%s", lid, ep, exc_info=True)
    for key in cold_ready:
        try:
            _start_cold_release(key)
        except Exception:
            logger.warning("LLM 组释放启动异常 key=%s", key,
                           exc_info=True)
    with _LOCK:
        orphan_keys = list(_ORPHANS.keys())
    for lid, ep in orphan_keys:
        try:
            _release_orphan_once(lid, ep)
        except Exception:
            logger.warning("LLM 孤儿租约释放异常 %s:%s", lid, ep,
                           exc_info=True)
    return None


def apply_yield_leases(entries) -> None:
    """应用中心心跳响应的让路列表；非列表保持现状，空列表恢复接单。"""
    if not isinstance(entries, list):
        return
    targets = {}
    for item in entries:
        if not isinstance(item, dict):
            continue
        if str(item.get("domain") or "").strip().upper() != DOMAIN:
            continue
        lid = str(item.get("lease_id") or "")
        epoch = item.get("epoch")
        if not lid or isinstance(epoch, bool):
            continue
        try:
            ep = int(epoch)
        except (TypeError, ValueError):
            continue
        targets[(lid, ep)] = str(item.get("yield_to") or "OCR/mineru")
    with _LOCK:
        for entry in _GROUPS.values():
            if not isinstance(entry, dict):
                continue
            if (entry.get("_evicting") or entry.get("_starting")
                    or entry.get("stopping") or entry.get("releasing")
                    or entry.get("release_pending")
                    or entry.get("center_released") or entry.get("warm")
                    or entry.get("warm_pending")):
                continue
            lid = str(entry.get("id") or "")
            try:
                ep = int(entry.get("epoch") or 0)
            except (TypeError, ValueError):
                continue
            key = (lid, ep)
            if lid and key in targets:
                if not entry.get("yielding"):
                    entry["_yield_prev_accepting"] = entry.get(
                        "accepting", True)
                    entry["yielding"] = True
                entry["yielding_to"] = targets[key]
                entry["accepting"] = False
            elif entry.get("yielding"):
                entry["yielding"] = False
                entry["yielding_to"] = None
                prev = entry.pop("_yield_prev_accepting", True)
                if not (entry.get("stopping") or entry.get("releasing")):
                    entry["accepting"] = bool(prev)


def config_changed() -> None:
    """配置变更收敛：移除/变更的旧组标记待释放，并确保保活线程已启动。"""
    if _units() is None:
        return
    rows = _rows()
    cold_ready = []
    with _LOCK:
        for key, entry in list(_GROUPS.items()):
            if not isinstance(entry, dict):
                continue
            if entry.get("_evicting"):
                continue
            model = str(entry.get("model") or "")
            row = rows.get(model)
            gpus = sorted(int(g) for g in (entry.get("gpus") or [])
                          if not isinstance(g, bool))
            same_row = bool(row is not None
                            and row["unit"] == entry.get("unit")
                            and row["gpus"] == gpus)
            if entry.get("_starting"):
                # 冷启动期间配置变更：只登记待释放意图（不置 releasing，
                # 启动成功回锁时尊重该意图，不把 accepting 置回 True）
                if same_row:
                    entry["kind"] = row["kind"]
                    entry["port"] = row["port"]
                    entry["health_path"] = row["health_path"]
                    entry["group_id"] = row["group_id"]
                else:
                    entry["_config_release"] = True
                    entry["accepting"] = False
                    entry["release_reason"] = "config"
                    entry["idle_since"] = None
                continue
            if same_row:
                entry["kind"] = row["kind"]
                entry["port"] = row["port"]
                entry["health_path"] = row["health_path"]
                entry["group_id"] = row["group_id"]
                continue
            if (entry.get("releasing") or entry.get("stopping")
                    or entry.get("release_pending")):
                cold_ready.append(key)
                continue
            if _inflight(entry):
                # 在途请求跑完后再由 sweep 冷退租
                entry["accepting"] = False
                entry["release_reason"] = "config"
                continue
            entry["accepting"] = False
            entry["warm"] = False
            entry["warm_pending"] = False
            entry["yielding"] = False
            entry["yielding_to"] = None
            entry.pop("_yield_prev_accepting", None)
            _mark_cold_release_locked(entry, "config")
            cold_ready.append(key)
    for key in cold_ready:
        try:
            _start_cold_release(key)
        except Exception:
            logger.warning("LLM 配置收敛冷释放启动异常 key=%s", key,
                           exc_info=True)
    _adopt_running_units(rows)
    _maybe_start_keepalive(rows)


# ==================== 状态与预留接口 ====================


def status() -> dict:
    """节点内部状态快照（供 /api/internal/llm/status）。"""
    rows = _rows()
    with _LOCK:
        groups = [_snapshot_group(entry) for entry in _GROUPS.values()
                  if isinstance(entry, dict)]
        pending_releases = [copy.deepcopy(item)
                            for item in _ORPHANS.values()]
    return {
        "domain": DOMAIN,
        "models": sorted(rows.keys()),
        "groups": groups,
        "pending_releases": pending_releases,
        "keepalive_running": _keepalive_running(),
    }


# ==================== 节点侧原样转发 ====================

_PROXY_CHUNK_SIZE = 65536
# 请求体上限（字节）：超过返回 413，避免无上限缓冲
_PROXY_REQUEST_BODY_LIMIT = 64 * 1024 * 1024
# 小响应缓冲上限（字节）：更大或流式响应逐块透传，避免无上限缓冲
_PROXY_RESPONSE_BUFFER_LIMIT = 1024 * 1024
# 与 app.py 的 _PRE_ADMIT_REJECT_HEADER 同名：adopt 成功前的失败响应带该头，
# 中心据此安全释放未接单的预分配租约。
_PRE_ADMIT_REJECT_HEADER = "X-Aster-Pre-Admit-Rejected"
# 请求转发时丢弃的头：受信放置头由中心独占，节点令牌不上传给 unit；
# 逐跳头与 length/host 交给 http.client 重新生成。
_PROXY_DROP_REQUEST_HEADERS = frozenset({
    "host", "content-length", "connection", "keep-alive", "expect",
    "proxy-authenticate", "proxy-authorization", "proxy-connection",
    "te", "trailer", "trailers", "transfer-encoding", "upgrade",
    "x-node-token",
})
_PROXY_DROP_RESPONSE_HEADERS = frozenset({
    "content-length", "connection", "keep-alive",
    "proxy-authenticate", "proxy-authorization", "te", "trailer",
    "trailers", "transfer-encoding", "upgrade",
})


class _ProxyBodyTooLarge(Exception):
    """请求体超过上限。"""


class _ProxyBodyReadError(Exception):
    """请求体读取失败。"""


def _request_header_str(request, name) -> str:
    try:
        value = request.headers.get(name)
    except Exception:
        return ""
    return value.strip() if isinstance(value, str) else ""


def _reject_response(detail, status_code):
    """adopt 成功前的失败响应（预接单未成立，带内部标记供中心释放）。"""
    return JSONResponse({"detail": detail}, status_code=int(status_code),
                        headers={_PRE_ADMIT_REJECT_HEADER: "1"})


def _request_model(request) -> str:
    return _request_header_str(request, "x-aster-model")


def _request_llm_row(request):
    """匹配本机 LLM 调度表行；X-Aster-Group-Id 存在时必须等于该行 group_id。

    既有 IMG/TTS/ASR/OCR 转发同样带 X-Aster-Model，模型名按域独立；组头
    不匹配时不当作 LLM 请求（LLM 入口未带组头时仍按模型名匹配）。
    """
    try:
        model = _request_model(request)
        if not model:
            return None
        row = _rows().get(model)
        if row is None:
            return None
        try:
            raw_gid = request.headers.get("x-aster-group-id")
        except Exception:
            raw_gid = None
        if raw_gid is not None and str(raw_gid).strip() != row["group_id"]:
            return None
        return row
    except Exception:
        return None


def is_llm_request(request) -> bool:
    """带 X-Aster-Model 且该模型在本机 LLM 调度表里才由 LLM 域处理。"""
    return _request_llm_row(request) is not None


def _scope_path_only(request) -> str:
    """请求路径（不含查询串），用于拒绝名单精确匹配。"""
    try:
        scope = request.scope
    except Exception:
        scope = {}
    if isinstance(scope, dict):
        p = scope.get("path")
        if isinstance(p, str) and p:
            return p
    return _proxy_target(request).split("?", 1)[0]


async def _read_request_body_limited(request, limit: int) -> bytes:
    """读取请求体并在超限时拒绝（先看 Content-Length，再边读边计数）。"""
    raw_cl = None
    try:
        raw_cl = request.headers.get("content-length")
    except Exception:
        raw_cl = None
    if raw_cl is not None:
        try:
            declared = int(str(raw_cl).strip())
        except (TypeError, ValueError):
            declared = None
        if declared is not None and declared > limit:
            raise _ProxyBodyTooLarge()
    chunks = []
    total = 0
    try:
        async for chunk in request.stream():
            if not isinstance(chunk, (bytes, bytearray)):
                continue
            total += len(chunk)
            if total > limit:
                raise _ProxyBodyTooLarge()
            chunks.append(bytes(chunk))
    except _ProxyBodyTooLarge:
        raise
    except Exception as exc:
        raise _ProxyBodyReadError() from exc
    return b"".join(chunks)


def _proxy_target(request) -> str:
    """原样请求目标：保留原始百分号编码路径与查询串，不依赖 Host 头。"""
    try:
        scope = request.scope
    except Exception:
        scope = {}
    if not isinstance(scope, dict):
        scope = {}
    raw = scope.get("raw_path")
    path = ""
    if isinstance(raw, bytes) and raw.startswith(b"/"):
        try:
            path = quote_from_bytes(raw, safe=b"/:@!$&'()*+,;=-._~%")
        except Exception:
            path = ""
    if not path:
        p = scope.get("path")
        if not isinstance(p, str) or not p.startswith("/"):
            p = "/"
        path = quote(p, safe="/:@!$&'()*+,;=-._~")
    qs = scope.get("query_string")
    if isinstance(qs, bytes) and qs:
        try:
            path += "?" + quote_from_bytes(qs, safe=b"/?:@!$&'()*+,;=-._~%[]")
        except Exception:
            pass
    return path


def _proxy_request_headers(request) -> list:
    out = []
    try:
        items = request.headers.items()
    except Exception:
        items = []
    for key, value in items:
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        lk = key.lower()
        if lk.startswith("x-aster-") or lk in _PROXY_DROP_REQUEST_HEADERS:
            continue
        out.append((key, value))
    return out


def _apply_upstream_headers(resp_obj, upstream) -> None:
    try:
        headers = upstream.getheaders()
    except Exception:
        headers = []
    for key, value in headers or []:
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        if key.lower() in _PROXY_DROP_RESPONSE_HEADERS:
            continue
        try:
            resp_obj.headers.append(key, value)
        except Exception:
            continue


def _upstream_is_streaming(upstream) -> bool:
    ctype = (upstream.getheader("content-type") or "")
    if ctype.split(";")[0].strip().lower() == "text/event-stream":
        return True
    te = (upstream.getheader("transfer-encoding") or "").lower()
    if "chunked" in te:
        return True
    return upstream.getheader("content-length") is None


def _response_needs_streaming(upstream, buffer_limit: int) -> bool:
    if _upstream_is_streaming(upstream):
        return True
    raw_cl = upstream.getheader("content-length")
    if isinstance(raw_cl, str):
        try:
            if int(raw_cl.strip()) > int(buffer_limit):
                return True
        except (TypeError, ValueError):
            pass
    return False


def _read_upstream_chunk(upstream) -> bytes:
    try:
        return upstream.read1(_PROXY_CHUNK_SIZE)
    except AttributeError:
        return upstream.read(_PROXY_CHUNK_SIZE)


def _open_upstream(port, method, target, body, headers):
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=None)
    try:
        names = {str(k).lower() for k, _ in headers}
        skips = {}
        if "host" in names:
            skips["skip_host"] = 1
        if "accept-encoding" in names:
            skips["skip_accept_encoding"] = 1
        conn.putrequest(method, target, **skips)
        if body:
            conn.putheader("Content-Length", str(len(body)))
        for key, value in headers:
            conn.putheader(key, value)
        conn.endheaders(body if body else None)
        upstream = conn.getresponse()
    except Exception:
        try:
            conn.close()
        except Exception:
            pass
        raise
    return conn, upstream


def _close_upstream(conn, upstream) -> None:
    if upstream is not None:
        try:
            upstream.close()
        except Exception:
            pass
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


async def proxy(request):
    """节点侧原样转发：按 X-Aster-Model 找到本机 unit，adopt 后逐字节透传。

    调度表里没有该模型（或 X-Aster-Group-Id 与 LLM 行不符）时返回普通 404
    （不访问任何端口、不带 pre-admit 头）。与中心入口一致：拒绝名单路径
    404、只允许 GET/POST。adopt 用与 TTS 相同的受信头
    （X-Aster-Placement-Id / Request-Id / Attempt-Id）；转发时剥离
    X-Aster-* 与 X-Node-Token，其余请求头、方法、路径、查询串、请求体不变；
    响应状态/响应头/响应体原样返回，流式/大响应逐块透传；请求体超限 413。
    """
    row = _request_llm_row(request)
    if row is None:
        return JSONResponse({"detail": "Not Found"}, status_code=404)
    if llm_schema.path_denied(_scope_path_only(request)):
        return JSONResponse({"error": "not found", "reason": "path_denied"},
                            status_code=404)
    model = str(row["model"])
    method = str(getattr(request, "method", "") or "").upper()
    if method not in ("GET", "POST"):
        return JSONResponse({"detail": "LLM 入口只支持 GET 和 POST"},
                            status_code=405)
    try:
        body = await _read_request_body_limited(
            request, _PROXY_REQUEST_BODY_LIMIT)
    except _ProxyBodyTooLarge:
        return _reject_response("请求体过大", 413)
    except _ProxyBodyReadError:
        return _reject_response("读取请求体失败", 400)
    placement_id = _request_header_str(request, "x-aster-placement-id")
    request_id = _request_header_str(request, "x-aster-request-id")
    attempt_id = _request_header_str(request, "x-aster-attempt-id")
    try:
        info = await run_in_threadpool(
            adopt_placement, model, placement_id, request_id, attempt_id)
    except LlmDomainError as exc:
        return _reject_response(exc.detail, exc.status_code)
    except Exception as exc:
        logger.warning("LLM adopt 异常 model=%s: %s", model,
                       str(exc)[:160])
        return _reject_response("LLM adopt 失败", 503)
    lease_id = info.get("lease_id")
    epoch = info.get("epoch")
    port = info.get("port")
    if (not isinstance(lease_id, str) or not lease_id
            or isinstance(epoch, bool) or not isinstance(epoch, int)
            or isinstance(port, bool) or not isinstance(port, int)
            or not 1 <= port <= 65535):
        return _reject_response("LLM adopt 响应形状异常", 502)
    finished = {"done": False}

    def _finish():
        if finished["done"]:
            return
        finished["done"] = True
        try:
            end_request(lease_id, epoch, model=model)
        except Exception:
            logger.warning("LLM 请求结束记录异常 model=%s", model,
                           exc_info=True)

    target = _proxy_target(request)
    headers = _proxy_request_headers(request)
    # 调度表配置了该 unit 的 apikey 时由 Aster 注入（覆盖客户端自带的
    # Authorization/x-api-key）；为空表示 unit 不需要 Key，保持客户端请求头。
    unit_apikey = str(row.get("apikey") or "")
    if unit_apikey:
        headers = [(k, v) for k, v in headers
                   if str(k).lower() not in ("authorization", "x-api-key")]
        headers.append(("Authorization", "Bearer " + unit_apikey))
        headers.append(("x-api-key", unit_apikey))
    conn = None
    upstream = None
    handed_off = False

    def _stream_body(first=b""):
        async def _gen():
            try:
                if first:
                    yield first
                while True:
                    try:
                        chunk = await run_in_threadpool(
                            _read_upstream_chunk, upstream)
                    except Exception:
                        logger.warning("LLM 响应流读取失败 model=%s", model)
                        break
                    if not chunk:
                        break
                    yield chunk
            finally:
                _close_upstream(conn, upstream)
                _finish()
        return _gen()

    def _stream_background():
        _close_upstream(conn, upstream)
        _finish()

    try:
        conn, upstream = await run_in_threadpool(
            _open_upstream, port, method, target, body, headers)
        status = int(getattr(upstream, "status", 0) or 0)
        if _response_needs_streaming(upstream,
                                     _PROXY_RESPONSE_BUFFER_LIMIT):
            stream_resp = StreamingResponse(
                _stream_body(), status_code=status,
                background=BackgroundTask(_stream_background))
            _apply_upstream_headers(stream_resp, upstream)
            handed_off = True
            return stream_resp
        payload = await run_in_threadpool(
            upstream.read, _PROXY_RESPONSE_BUFFER_LIMIT + 1)
        if len(payload) > _PROXY_RESPONSE_BUFFER_LIMIT:
            # 声明长度与实发不一致的超大响应：已读部分 + 余下逐块透传
            stream_resp = StreamingResponse(
                _stream_body(first=payload), status_code=status,
                background=BackgroundTask(_stream_background))
            _apply_upstream_headers(stream_resp, upstream)
            handed_off = True
            return stream_resp
        resp_obj = Response(content=payload, status_code=status)
        _apply_upstream_headers(resp_obj, upstream)
        return resp_obj
    except Exception as exc:
        if handed_off:
            raise
        logger.warning("LLM unit 转发失败 model=%s port=%s: %s", model, port,
                       str(exc)[:160])
        return JSONResponse({"detail": "LLM unit 转发失败"}, status_code=502)
    finally:
        if not handed_off:
            _close_upstream(conn, upstream)
            _finish()
