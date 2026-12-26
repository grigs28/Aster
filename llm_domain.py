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
import importlib
import logging
import math
import threading
import time

import placement

logger = logging.getLogger("imagehub")

DOMAIN = "LLM"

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

_STARTED = False
_THREAD_ENABLED = False
_KEEPALIVE_LOCK = threading.Lock()
_KEEPALIVE = {"thread": None, "stop": None}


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
    """计算 placement 组级总 workers（与 placement.group_candidates 一致）。"""
    wm = raw.get("workers_map")
    if isinstance(wm, dict) and wm:
        total = 0
        found = False
        for key, val in wm.items():
            try:
                g = int(key)
            except (TypeError, ValueError):
                continue
            if g not in gpus:
                continue
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                continue
            if val > 0:
                found = True
            total += val
        if found:
            return max(1, total)
    w = raw.get("workers")
    if isinstance(w, int) and not isinstance(w, bool) and w > 0:
        return w * len(gpus)
    per = max(1, -(-int(concurrency) // len(gpus)))
    return per * len(gpus)


def _row_view(model: str, raw) -> dict | None:
    if not isinstance(model, str) or not model:
        return None
    if not isinstance(raw, dict):
        return None
    # C1：enabled 缺省 false，必须显式 true 才纳入调度
    if raw.get("enabled") is not True:
        return None
    unit = raw.get("unit")
    if not isinstance(unit, str):
        return None
    unit = unit.strip()
    if not unit:
        return None
    if not unit.endswith(".service"):
        unit += ".service"
    gpus = _norm_gpus(raw.get("gpus"))
    if not gpus:
        return None
    port = raw.get("port")
    if (isinstance(port, bool) or not isinstance(port, int)
            or not 1 <= port <= 65535):
        return None
    concurrency = raw.get("concurrency")
    if (isinstance(concurrency, bool) or not isinstance(concurrency, int)
            or concurrency < 1):
        return None
    kind = raw.get("kind")
    if kind not in ("vllm", "other"):
        kind = "vllm"
    health_path = raw.get("health_path")
    if not isinstance(health_path, str) or not health_path.startswith("/"):
        health_path = "/health"
    return {
        "model": model,
        "unit": unit,
        "kind": kind,
        "gpus": gpus,
        "port": port,
        "concurrency": concurrency,
        "health_path": health_path,
        "workers_total": _group_workers(raw, gpus, concurrency),
        "group_id": placement.make_group_id(DOMAIN, gpus),
    }


def _rows() -> dict[str, dict]:
    """当前启用中的 LLM 调度表（model -> 归一化行）；空表或原语缺失返回 {}。"""
    if _units() is None:
        return {}
    settings = _adapter_settings()
    raw_map = settings.get("llm_models")
    if not isinstance(raw_map, dict) or not raw_map:
        return {}
    out = {}
    for model in sorted(k for k in raw_map if isinstance(k, str)):
        view = _row_view(model, raw_map.get(model))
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


def _find_locked(lease_id, epoch=None):
    lid = str(lease_id or "")
    if not lid:
        return None
    for entry in _GROUPS.values():
        if not isinstance(entry, dict):
            continue
        if str(entry.get("id") or "") != lid:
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
    with _LOCK:
        _GROUPS.clear()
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


def _renew_one(adapter, lease_id: str, epoch: int) -> None:
    fn = getattr(adapter, "renew_lease", None)
    if callable(fn):
        fn(lease_id, epoch)
        return
    post = getattr(adapter, "lease_post", None)
    if not callable(post):
        return
    post("/api/cluster/lease/renew",
         {"lease_id": lease_id, "epoch": int(epoch), "domain": DOMAIN,
          "ttl_s": RENEW_TTL_S},
         15.0)


def _keepalive_once() -> None:
    """一个保活节拍：续租活跃组租约，并重试未完成的释放。"""
    adapter = _ADAPTER
    if adapter is None or _units() is None:
        return
    with _LOCK:
        renew = []
        retry = []
        for entry in _GROUPS.values():
            if not isinstance(entry, dict):
                continue
            lid = str(entry.get("id") or "")
            try:
                ep = int(entry.get("epoch") or 0)
            except (TypeError, ValueError):
                continue
            if entry.get("releasing"):
                if not _inflight(entry) and lid:
                    retry.append((lid, ep))
                continue
            if (entry.get("center_released") or entry.get("warm")
                    or entry.get("warm_pending") or entry.get("stopping")):
                continue
            if lid:
                renew.append((lid, ep))
    for lid, ep in renew:
        try:
            _renew_one(adapter, lid, ep)
        except Exception:
            logger.warning("LLM 租约续期失败 %s:%s", lid, ep, exc_info=True)
    for lid, ep in retry:
        try:
            _cold_release_once(lid, ep)
        except Exception:
            logger.warning("LLM 释放重试异常 %s:%s", lid, ep, exc_info=True)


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
            same_unit = [
                e for e in _GROUPS.values()
                if isinstance(e, dict)
                and str(e.get("unit") or "") == row["unit"]]
            if any(e.get("releasing") or e.get("stopping")
                   or e.get("release_pending") for e in same_unit):
                continue
            if any(not e.get("center_released") and not e.get("warm")
                   for e in same_unit):
                continue  # 已有未退的活跃租约，不接管为暖组
            cur = _GROUPS.get(key)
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
                                           row["port"])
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


def managed_gpu_pids() -> frozenset[int]:
    """属于已登记 LLM unit 的 GPU 进程 PID 集合。"""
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
    units = _units()
    container_fn = getattr(units, "unit_containers", None)
    if callable(container_fn):
        for unit in registered:
            try:
                containers = container_fn(host, unit)
            except Exception:
                continue
            if isinstance(containers, (list, tuple, set)):
                for name in containers:
                    if name:
                        container_owners[str(name)] = unit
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
        container = ""
        if callable(proc_container_fn):
            try:
                container = proc_container_fn(pid) or ""
            except Exception:
                container = ""
        if container and str(container) in container_owners:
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
        cur["release_reason"] = None
        cur["last_error"] = ""


def evict_for_prepare(target_gpus, dom, model=None):
    """目标卡准备给 dom 使用前卸载相交的 LLM unit，返回 (ok, detail)。

    以调度表 + unit 实时动作为准（账本只是加速缓存，BFF 重启后账本为空也要
    能驱逐已登记且仍在运行的 unit）：
    - 遍历调度表里 gpus 与目标卡相交的模型行；``dom == "LLM"`` 时跳过请求
      模型自己的 unit（``model`` 给出请求模型；缺省时若交集内账本恰有一个
      活跃租约组，以该组模型为请求模型）；
    - 命中 unit 在账本里仍有未退的 active 租约时不停止，返回
      ``(False, "LLM 仍有活跃租约")``；
    - 否则 `stop_and_confirm` 再 `release_verified`，任一失败返回
      ``(False, 中文说明)``，不放行。
    只处理调度表登记的 unit；调度表为空时不探测任何 unit。
    """
    target = _target_set(target_gpus)
    if not target:
        return (True, "")
    units = _units()
    if units is None:
        return (True, "")
    rows = _rows()
    if not rows:
        return (True, "")
    dom_s = str(dom or "").strip().upper()
    keep_model = None
    if dom_s == DOMAIN:
        if isinstance(model, str) and model.strip():
            keep_model = model.strip()
        else:
            with _LOCK:
                active_models = set()
                for entry in _GROUPS.values():
                    if not isinstance(entry, dict):
                        continue
                    if not _gpus_intersect(entry, target):
                        continue
                    if (not entry.get("center_released")
                            and not entry.get("warm")):
                        active_models.add(str(entry.get("model") or ""))
                if len(active_models) == 1:
                    keep_model = next(iter(active_models))
    candidates = []
    for row_model in sorted(rows):
        row = rows[row_model]
        if not (set(row["gpus"]) & target):
            continue
        if dom_s == DOMAIN and keep_model is not None \
                and row_model == keep_model:
            continue
        candidates.append((row_model, row))
    if not candidates:
        return (True, "")

    # 先整体核对活跃租约（fail-closed）：任一命中 unit 仍有未退 active 租约，
    # 任何 unit 都不停，直接返回失败。
    with _LOCK:
        for row_model, row in candidates:
            for entry in _matching_ledger_entries_locked(row, row_model):
                if (not entry.get("center_released")
                        and not entry.get("warm")):
                    return (False, "LLM 仍有活跃租约")

    host = _host()
    for row_model, row in candidates:
        unit = str(row["unit"])
        gpus = list(row["gpus"])
        try:
            stop_ok = bool(units.stop_and_confirm(host, unit,
                                                  STOP_TIMEOUT_S))
        except Exception:
            logger.warning("LLM unit 停止异常 unit=%s", unit, exc_info=True)
            stop_ok = False
        if not stop_ok:
            with _LOCK:
                for entry in _matching_ledger_entries_locked(row, row_model):
                    entry["last_error"] = "停止失败: %s" % unit
            return (False, "LLM unit %s 停止失败" % unit)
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
                for entry in _matching_ledger_entries_locked(row, row_model):
                    entry["last_error"] = v_detail or "核验未通过"
            detail = "LLM unit %s 卸载核验未通过" % unit
            if v_detail:
                detail += "：%s" % v_detail
            return (False, detail)
        with _LOCK:
            entries = _matching_ledger_entries_locked(row, row_model)
            _finalize_evicted_entries_locked(entries)
    return (True, "")


# ==================== 请求生命周期（adopt / 结束引用） ====================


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
    try:
        resp = post("/api/cluster/lease/adopt", payload, float(timeout))
    except LlmDomainError:
        raise
    except Exception as exc:
        raise LlmDomainError(503, "LLM adopt 失败：%s"
                             % str(exc)[:160]) from exc
    if not isinstance(resp, dict) or resp.get("ok") is not True:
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
        raise LlmDomainError(502, "LLM adopt 响应形状不匹配")
    raw_exp = resp.get("expires_at")
    try:
        expires = float(raw_exp) if raw_exp is not None else 0.0
        if not math.isfinite(expires) or expires < 0:
            expires = 0.0
    except (TypeError, ValueError):
        expires = 0.0

    key = _group_key(model_s, gpus)
    with _LOCK:
        cur = _GROUPS.get(key)
        if cur is not None and (cur.get("releasing")
                                or cur.get("stopping")):
            raise LlmDomainError(503, "LLM 组正在释放，暂不受理新请求")
        if cur is not None:
            was_running = bool(
                (cur.get("warm") and cur.get("center_released"))
                or (cur.get("accepting") and not cur.get("center_released")
                    and not cur.get("warm") and cur.get("id")))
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
            entry = cur
            need_start = not was_running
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

    if need_start:
        units = _units()
        started = True
        if units is None:
            started = False
        else:
            host = _host()
            try:
                state = units.unit_state(host, row["unit"])
            except Exception:
                state = "unknown"
            if state != "active":
                try:
                    started = bool(units.start(
                        host, row["unit"], START_TIMEOUT_S,
                        port=row["port"],
                        health_path=row["health_path"]))
                except Exception:
                    logger.warning("LLM unit 启动异常 unit=%s", row["unit"],
                                   exc_info=True)
                    started = False
        if not started:
            with _LOCK:
                cur = _GROUPS.get(key)
                if (cur is not None and str(cur.get("id") or "") == lid
                        and int(cur.get("epoch") or 0) == int(ep)):
                    cur["users"] = max(0, int(cur.get("users") or 0) - 1)
                    cur["active"] = max(0, int(cur.get("active") or 0) - 1)
                    if cur["users"] == 0:
                        cur["accepting"] = False
                        cur["stopping"] = True
                        cur["releasing"] = True
                        cur["release_pending"] = True
                        cur["release_reason"] = "start_failed"
                        cur["last_error"] = "unit 启动失败: %s" % row["unit"]
                        cur["idle_since"] = None
            rel_ok = False
            try:
                rel_ok = _adapter_release_lease(lid, ep) is not False
            except Exception:
                rel_ok = False
            if rel_ok:
                with _LOCK:
                    cur = _GROUPS.get(key)
                    if (cur is not None
                            and str(cur.get("id") or "") == lid
                            and int(cur.get("epoch") or 0) == int(ep)
                            and cur.get("releasing")
                            and int(cur.get("users") or 0) == 0):
                        cur["center_released"] = True
                        cur["warm"] = False
                        cur["stopping"] = False
                        cur["releasing"] = False
                        cur["release_pending"] = False
                        cur["release_reason"] = None
            raise LlmDomainError(503, "LLM unit 启动失败: %s" % row["unit"])
    return view


def end_request(lease_id, epoch=None) -> None:
    """请求结束：引用减一；归零后开始空闲计时（让路组由 sweep 立即冷退租）。"""
    lid = str(lease_id or "")
    if not lid:
        return
    with _LOCK:
        cur = _find_locked(lid, epoch)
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


def _warm_release_current(lid: str, ep: int, idle_at=None, now=None) -> bool:
    """空闲热退租：只向中心回报释放，不停 unit、不卸载显存。"""
    if _units() is None:
        return False
    now_v = _now() if now is None else float(now)
    grace = _grace_s()
    with _LOCK:
        cur = _find_locked(lid, ep)
        if (cur is None or cur.get("warm") or cur.get("center_released")
                or cur.get("releasing") or cur.get("stopping")
                or cur.get("warm_pending") or cur.get("yielding")):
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
        cur["accepting"] = False
        cur["warm_pending"] = True
        cur["idle_since"] = None
    try:
        rel = _adapter_release_lease(lid, ep)
    except Exception as exc:
        rel = False
        err = str(exc)[:160]
    else:
        err = ""
    if rel is False:
        with _LOCK:
            cur = _find_locked(lid, ep)
            if (cur is not None and cur.get("warm_pending")
                    and not cur.get("releasing")
                    and not cur.get("stopping")):
                cur["warm_pending"] = False
                cur["accepting"] = True
                cur["idle_since"] = now_v
                cur["last_error"] = "中心释放失败: %s" % err
        return False
    with _LOCK:
        cur = _find_locked(lid, ep)
        if (cur is None or not cur.get("warm_pending")
                or cur.get("releasing") or cur.get("stopping")):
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


def _cold_release_once(lid: str, ep: int) -> bool:
    """冷退租一次：stop_and_confirm -> release_verified -> 中心 release -> 收敛。"""
    units = _units()
    if units is None:
        return False
    host = _host()
    with _LOCK:
        cur = _find_locked(lid, ep)
        if cur is None or not cur.get("releasing") or _inflight(cur):
            return False
        snap = copy.deepcopy(cur)
    unit = str(snap.get("unit") or "")
    gpus = list(snap.get("gpus") or [])
    try:
        stop_ok = bool(units.stop_and_confirm(host, unit, STOP_TIMEOUT_S))
    except Exception:
        logger.warning("LLM unit 停止异常 unit=%s", unit, exc_info=True)
        stop_ok = False
    if not stop_ok:
        with _LOCK:
            cur = _find_locked(lid, ep)
            if cur is not None and cur.get("releasing"):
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
            cur = _find_locked(lid, ep)
            if cur is not None and cur.get("releasing"):
                cur["last_error"] = v_detail or "核验未通过"
        return False
    if not snap.get("center_released"):
        try:
            rel = _adapter_release_lease(lid, ep)
        except Exception as exc:
            rel = False
            v_detail = str(exc)[:160]
        if rel is False:
            with _LOCK:
                cur = _find_locked(lid, ep)
                if cur is not None and cur.get("releasing"):
                    cur["last_error"] = "中心释放失败: %s" % v_detail
            return False
    with _LOCK:
        cur = _find_locked(lid, ep)
        if cur is None or not cur.get("releasing") or _inflight(cur):
            return False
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
        cur["release_reason"] = None
        cur["last_error"] = ""
        cur["users"] = 0
        cur["active"] = 0
    return True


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
        for entry in list(_GROUPS.values()):
            if not isinstance(entry, dict):
                continue
            lid = str(entry.get("id") or "")
            try:
                ep = int(entry.get("epoch") or 0)
            except (TypeError, ValueError):
                continue
            if not lid:
                continue
            key = (lid, ep)
            if entry.get("center_released") and entry.get("warm"):
                if (entry.get("releasing") or entry.get("stopping")
                        or entry.get("release_pending")):
                    if not _inflight(entry) and key not in seen:
                        seen.add(key)
                        cold_ready.append(key)
                    continue
                if warm_enabled or _inflight(entry):
                    continue
                # 中心关闭 warm：卸载旧暖组（中心租约此前已释放）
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
                if entry.get("release_reason") == "config":
                    _mark_cold_release_locked(entry, "config")
                    if key not in seen:
                        seen.add(key)
                        cold_ready.append(key)
                continue
            idle_since = entry.get("idle_since")
            if (isinstance(idle_since, bool)
                    or not isinstance(idle_since, (int, float))):
                entry["idle_since"] = now_v
                continue
            if now_v - float(idle_since) < grace:
                continue
            if warm_enabled:
                warm_ready.append((lid, ep, float(idle_since)))
            else:
                _mark_cold_release_locked(entry, "idle")
                if key not in seen:
                    seen.add(key)
                    cold_ready.append(key)
    for lid, ep, idle_at in warm_ready:
        try:
            _warm_release_current(lid, ep, idle_at=idle_at, now=now_v)
        except Exception:
            logger.warning("LLM 暖退租失败 %s:%s", lid, ep, exc_info=True)
    for lid, ep in cold_ready:
        try:
            _cold_release_once(lid, ep)
        except Exception:
            logger.warning("LLM 组释放异常 %s:%s", lid, ep, exc_info=True)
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
            if (entry.get("stopping") or entry.get("releasing")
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
    with _LOCK:
        for key, entry in list(_GROUPS.items()):
            if not isinstance(entry, dict):
                continue
            model = str(entry.get("model") or "")
            row = rows.get(model)
            gpus = sorted(int(g) for g in (entry.get("gpus") or [])
                          if not isinstance(g, bool))
            if (row is not None and row["unit"] == entry.get("unit")
                    and row["gpus"] == gpus):
                entry["kind"] = row["kind"]
                entry["port"] = row["port"]
                entry["health_path"] = row["health_path"]
                entry["group_id"] = row["group_id"]
                continue
            if (entry.get("releasing") or entry.get("stopping")
                    or entry.get("release_pending")):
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
    _adopt_running_units(rows)
    _maybe_start_keepalive(rows)


# ==================== 状态与预留接口 ====================


def status() -> dict:
    """节点内部状态快照（供 /api/internal/llm/status）。"""
    rows = _rows()
    with _LOCK:
        groups = [_snapshot_group(entry) for entry in _GROUPS.values()
                  if isinstance(entry, dict)]
    return {
        "domain": DOMAIN,
        "models": sorted(rows.keys()),
        "groups": groups,
        "keepalive_running": _keepalive_running(),
    }


def is_llm_request(request) -> bool:
    """预留：Task 5 实现（带 X-Aster-Model 且该模型在本机调度表里）。"""
    return False


def proxy(request):
    """预留：Task 5 实现（节点侧原样转发到 unit 端口）。"""
    raise NotImplementedError("LLM 域原样转发由后续任务实现")
