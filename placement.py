"""0.39.83 多服务器域级租约放置：纯函数形状解析、模型心跳与候选打分。

本模块只做纯计算，不读写 settings/数据库/网络：
- `effective_models(server, domain)`：统一模型行 enabled 并解析通用资源形状；
- `group_candidates(server, domain, model, free_gpus)`：按配置 cards 生成
  不可变组候选；group_id 只由 (domain, 成员卡集) 决定（域级租约，不含模型），
  同时保留请求模型级 profile（workers/cards/capacity/mem/workers_map）与
  域级 canonical lease_shape（gpus/cards=workers=capacity=len(gpus)、
  workers_map 每卡 1、mem=0）分离；
- `parse_model_heartbeat(entry)` / `model_heartbeat_fresh(updated, now)` /
  `selectable_model_heartbeat(entry, updated, now)`：严格解析 §12.4 模型级
  心跳，缺字段/非法字段不伪造 0，5s 目标节拍、15s 失效、未来 5s 容差；
- `filter_candidates(candidates, now, input_servers=None)`：候选硬过滤
  （服务器/域/模型启用、drain、Agent/token、reserved、adopt 能力、
  available、容量与输入数据位置）；
- `rank_candidates(candidates, now, rng=None)`：按组容量填满优先排序
  （已占用/热/在途/已加载组优先，剩余容量小者先填满；全部空闲时容量大者
  优先；同层按等待压力/最老等待/热标记）；存在 filling 组时全量排序，仅全部
  冷启动候选且 >3 时用 Power of Two Choices。

enabled 迁移规则（设计 §4.1）：
- 行内显式布尔 enabled 始终优先；
- IMG/VID 旧配置读取 domain.model_enabled（VID 兼容复用 IMG 表），已配置的
  旧行缺默认标记时保留旧语义启用；未配置模型不合成、不自动启用；
- OCR/PADDLEOCR 缺省 false；
- TTS/ASR 旧行没有 enabled 时仅用于迁移显示：有正 worker 为 true，否则 false。
域 enabled、模型 enabled、worker=0 三者分离；组候选需同时满足服务器/域/模型
启用、未 drain、模型 enabled=true 且配置卡有正 worker。
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import re
from fractions import Fraction
from typing import Any, Iterable

GROUP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_DOMAINS = ("IMG", "VID", "TTS", "ASR", "OCR", "PADDLEOCR", "LLM")
_WORKER_DEFAULT = {"IMG": 1, "VID": 1, "OCR": 1, "PADDLEOCR": 1,
                   "LLM": 1, "TTS": 0, "ASR": 0}
_MAX_CARDS = 16


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_optional_int(value: Any):
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_domain(domain: Any) -> str:
    return str(domain or "").upper()


def _server_domains(server: Any) -> dict:
    if not isinstance(server, dict):
        return {}
    domains = server.get("domains")
    return domains if isinstance(domains, dict) else {}


def _domain_cfg(server: Any, domain: str):
    domains = _server_domains(server)
    cfg = domains.get(domain)
    if isinstance(cfg, dict):
        return cfg
    # 容错大小写（设计域名为大写，但调用方可能传小写）
    target = domain.upper()
    for key, value in domains.items():
        if str(key).upper() == target and isinstance(value, dict):
            return value
    return None


def _gpu_list(raw: Any) -> list[int]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            raw = []
    if not isinstance(raw, (list, tuple, set)):
        return []
    out = []
    for item in raw:
        if isinstance(item, dict):
            item = item.get("index")
        if isinstance(item, bool):
            continue
        g = _as_optional_int(item)
        if g is None or g < 0:
            continue
        if g not in out:
            out.append(g)
    out.sort()
    return out


def _parse_model_row(domain: str, model: str, raw_cfg: Any) -> dict | None:
    """解析单个模型行为通用资源形状（不判断 enabled）。"""
    if not isinstance(model, str) or not isinstance(raw_cfg, dict):
        return None
    cfg = raw_cfg
    raw_gpus = cfg.get("gpus")
    legacy_flat = (
        raw_gpus is None
        and not any(k in cfg for k in ("cards", "instances", "workers",
                                       "workers_map", "concurrency",
                                       "gpus"))
        and any(str(k).isdigit() for k in cfg)
    )
    if legacy_flat:
        # 旧格式 {gpu: worker}：归一成等价标准行（保留正 worker 的卡）
        raw_gpus = []
        legacy_map = {}
        for k, v in cfg.items():
            if not str(k).isdigit():
                continue
            g = _as_optional_int(k)
            n = _as_optional_int(v)
            if g is None or g < 0 or n is None or n < 0:
                continue
            raw_gpus.append(g)
            legacy_map[str(g)] = n
        raw_gpus.sort()
        cfg = dict(cfg)
        cfg["gpus"] = raw_gpus
        if "workers" not in cfg:
            cfg["workers"] = max(legacy_map.values()) if legacy_map else 0
        if "workers_map" not in cfg and legacy_map:
            cfg["workers_map"] = legacy_map
        if "cards" not in cfg:
            cfg["cards"] = 1
    gpus = _gpu_list(cfg.get("gpus"))
    raw_map = cfg.get("workers_map")
    map_vals = {}
    if isinstance(raw_map, dict):
        for k, v in raw_map.items():
            g = _as_optional_int(k)
            n = _as_optional_int(v)
            if g is None or g < 0 or n is None or n < 0:
                continue
            map_vals[g] = n
        if not gpus and raw_gpus is None and map_vals:
            gpus = sorted(g for g, n in map_vals.items() if n > 0)
    workers = _as_optional_int(cfg.get("workers"))
    has_authoritative_map = bool(map_vals)
    if has_authoritative_map:
        # workers_map 非空时每卡权威：缺 key 的配置卡=0，不回退到 workers
        workers = max((n for n in map_vals.values() if n > 0), default=0)
    elif workers is None:
        workers = _WORKER_DEFAULT.get(domain, 0)
    if workers is None or workers < 0:
        workers = 0
    per = {}
    for g in gpus:
        if has_authoritative_map:
            n = map_vals.get(g, 0)
        else:
            n = workers
        if n and n > 0:
            per[str(g)] = n
    cards = _as_optional_int(cfg.get("cards"))
    if cards is None or cards <= 0:
        cards = 1
    cards = max(1, min(_MAX_CARDS, cards))
    concurrency = _as_optional_int(cfg.get("concurrency"))
    if concurrency is None or concurrency <= 0:
        total = sum(per.values())
        if cards > 1:
            concurrency = max(1, total // cards) if total > 0 else 0
        else:
            concurrency = total if total > 0 else 0
    return {
        "model": model,
        "gpus": gpus,
        "workers": int(workers),
        "workers_map": {k: per[k] for k in sorted(per, key=int)},
        "cards": int(cards),
        "concurrency": int(concurrency),
    }


def worker_map_positive(raw: Any) -> bool:
    if isinstance(raw, dict):
        return any(_as_optional_int(v) is not None
                   and _as_optional_int(v) > 0 for v in raw.values())
    return False


def _legacy_enabled_map(server: Any, domain: str) -> dict | None:
    dcfg = _domain_cfg(server, domain)
    if isinstance(dcfg, dict) and isinstance(dcfg.get("model_enabled"), dict):
        return dcfg["model_enabled"]
    if domain == "VID":
        img = _domain_cfg(server, "IMG")
        if isinstance(img, dict) and isinstance(img.get("model_enabled"),
                                                  dict):
            return img["model_enabled"]
    return None


def resolve_enabled(server: Any, domain: str, model: str,
                    raw_cfg: dict, parsed: dict) -> bool:
    """按设计 §4.1 解析模型行有效 enabled（只返回模型级启用，不含域启用）。"""
    explicit = raw_cfg.get("enabled") if isinstance(raw_cfg, dict) else None
    if isinstance(explicit, bool):
        return explicit
    if domain in ("OCR", "PADDLEOCR"):
        return False
    if domain in ("TTS", "ASR"):
        # 旧行迁移显示：有正 worker 为 true，无 worker 为 false
        return bool(parsed.get("workers", 0) > 0
                    or any(int(v) > 0
                           for v in (parsed.get("workers_map") or {}).values()))
    legacy = _legacy_enabled_map(server, domain)
    if legacy is not None and model in legacy:
        return bool(legacy[model])
    # IMG/VID 旧配置行没有 enabled/model_enabled：保留旧语义（已配置行启用），
    # 但完全未配置的空行不得自动启用。
    has_config = bool(parsed.get("gpus")) or parsed.get("workers", 0) > 0 or (
        isinstance(raw_cfg, dict)
        and any(k in raw_cfg for k in ("cards", "concurrency")))
    return bool(has_config)


def effective_models(server: Any, domain: str) -> list[dict]:
    """返回服务器某域已配置模型的统一有效形状（不合成未配置模型）。"""
    dom = _normalize_domain(domain)
    dcfg = _domain_cfg(server, dom)
    if not isinstance(dcfg, dict):
        return []
    models = dcfg.get("models")
    if not isinstance(models, dict):
        return []
    out = []
    for model, raw_cfg in models.items():
        parsed = _parse_model_row(dom, model, raw_cfg)
        if parsed is None:
            continue
        parsed["enabled"] = resolve_enabled(server, dom, model, raw_cfg,
                                           parsed)
        # 固定对外字段集合
        out.append({
            "model": parsed["model"],
            "enabled": bool(parsed["enabled"]),
            "gpus": list(parsed["gpus"]),
            "workers": int(parsed["workers"]),
            "workers_map": dict(parsed["workers_map"]),
            "cards": int(parsed["cards"]),
            "concurrency": int(parsed["concurrency"]),
        })
    out.sort(key=lambda item: item["model"])
    return out


def make_group_id(domain: str, gpus: Iterable[int]) -> str:
    """按域和成员卡集生成稳定合法的 1~64 位域级 group_id（不含模型）。"""
    key = json.dumps([str(domain or "").upper(),
                      sorted(int(g) for g in gpus)],
                     ensure_ascii=False, separators=(",", ":"))
    return "grp-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:40]


def lease_shape_for_gpus(gpus: Iterable[int]):
    """返回域级 canonical 租约形状（不绑定模型）；非法/空卡集返回 None。

    canonical 形状：gpus 升序去重非负整数，cards=workers=capacity=len(gpus)，
    workers_map={str(g): 1}，mem_budget_mb=0。
    """
    if gpus is None or isinstance(gpus, (str, bytes, bool)):
        return None
    try:
        items = list(gpus)
    except TypeError:
        return None
    out = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            return None
        if item in out:
            return None
        out.append(item)
    if not out:
        return None
    out.sort()
    return {
        "gpus": list(out),
        "workers": len(out),
        "mem_budget_mb": 0,
        "cards": len(out),
        "capacity": len(out),
        "workers_map": {str(g): 1 for g in out},
    }


def _mem_for_group(raw_cfg: dict, gpus: list[int]) -> int:
    if not isinstance(raw_cfg, dict):
        return 0
    mem_map = raw_cfg.get("mem_map")
    if isinstance(mem_map, dict):
        total = 0
        for g in gpus:
            val = mem_map.get(str(g), mem_map.get(g))
            n = _as_optional_int(val)
            if n and n > 0:
                total += n
        if total:
            return int(total)
    if isinstance(raw_cfg.get("mem_per_card"), (int, float)) and not \
            isinstance(raw_cfg.get("mem_per_card"), bool):
        n = int(raw_cfg["mem_per_card"])
        if n > 0:
            return n * len(gpus)
    for key in ("mem", "mem_budget_mb"):
        val = raw_cfg.get(key)
        n = _as_optional_int(val)
        if n is not None and n >= 0:
            return int(n)
    return 0


def _free_gpu_set(free_gpus: Any):
    if free_gpus is None:
        return None
    if isinstance(free_gpus, bool):
        return set()
    if isinstance(free_gpus, int):
        return {free_gpus} if free_gpus >= 0 else set()
    if isinstance(free_gpus, str):
        return set()
    try:
        items = list(free_gpus)
    except TypeError:
        return set()
    out = set()
    for item in items:
        if isinstance(item, bool):
            continue
        g = _as_optional_int(item)
        if g is not None and g >= 0:
            out.add(g)
    return out


def group_candidates(server: Any, domain: str, model: str,
                     free_gpus: Any) -> list[dict]:
    """按有效模型配置生成候选组（仅形状/候选，不做租约状态读写）。

    `group_id` 是域级租约身份（同域同卡集不同模型相同）；返回 dict 同时携带
    请求模型 profile（workers/mem/capacity/workers_map 等）与域级 canonical
    `lease_shape`，供中心租约与 placement 记录分离保存。
    """
    if not isinstance(server, dict):
        return []
    if server.get("enabled", True) is not True:
        return []
    if server.get("drain") is True:
        return []
    dom = _normalize_domain(domain)
    dcfg = _domain_cfg(server, dom)
    if not isinstance(dcfg, dict) or dcfg.get("enabled") is not True:
        return []
    models = dcfg.get("models")
    if not isinstance(models, dict) or not isinstance(model, str):
        return []
    raw_cfg = models.get(model)
    if not isinstance(raw_cfg, dict):
        return []
    effective = None
    for item in effective_models(server, dom):
        if item["model"] == model:
            effective = item
            break
    if effective is None or effective.get("enabled") is not True:
        return []
    cards = int(effective.get("cards") or 1)
    if cards < 1:
        return []
    is_llm = dom == "LLM"
    cfg_gpus = effective.get("gpus", [])
    if is_llm and cards != len(cfg_gpus):
        # LLM 卡数必须等于整个卡组 GPU 张数，拒绝手工畸形行产生半组
        return []
    per = {}
    for key, value in (effective.get("workers_map") or {}).items():
        g = _as_optional_int(key)
        n = _as_optional_int(value)
        if g is None or g < 0 or n is None or n <= 0:
            continue
        per[g] = n
    reserved = set(_gpu_list(server.get("reserved_gpus") or []))
    if is_llm:
        # LLM：一个卡组（cards 张 GPU）加载 1 个模型实例，资格按完整卡组
        # 的 gpus 判定，不要求 workers_map 每张卡都记正数。
        eligible = sorted(g for g in cfg_gpus if g not in reserved)
    else:
        eligible = sorted(g for g in cfg_gpus
                          if per.get(g, 0) > 0 and g not in reserved)
    if not eligible:
        return []
    free = _free_gpu_set(free_gpus)
    pool = eligible if free is None else [g for g in eligible if g in free]
    if len(pool) < cards:
        return []
    raw_concurrency = _as_optional_int(raw_cfg.get("concurrency"))
    groups = []
    if cards == 1:
        combos = [(g,) for g in pool]
    else:
        combos = list(itertools.combinations(pool, cards))
    for combo in combos:
        member = list(combo)
        if is_llm:
            # LLM 每卡组 worker 数固定 1（整组 1 个模型实例）；并发数即
            # max num，作为组容量/work 数；租约与显存回收按卡数（gpus）办。
            group_workers = 1
            cap_src = raw_concurrency if (raw_concurrency is not None
                                          and raw_concurrency > 0) else \
                (_as_optional_int(effective.get("concurrency")) or 0)
            capacity = max(1, int(cap_src) if cap_src > 0 else 1)
            workers_map = {str(g): (1 if i == 0 else 0)
                           for i, g in enumerate(member)}
        else:
            group_workers = sum(per[g] for g in member)
            if cards == 1:
                capacity = per[member[0]]
            elif raw_concurrency is not None and raw_concurrency > 0:
                capacity = min(int(raw_concurrency), int(group_workers))
            else:
                capacity = max(1, int(group_workers) // cards)
            workers_map = {str(g): per[g] for g in member}
        groups.append({
            "group_id": make_group_id(dom, member),
            "gpus": member,
            "workers": int(group_workers),
            "cards": int(cards),
            "mem": _mem_for_group(raw_cfg, member),
            "capacity": int(capacity),
            "workers_map": workers_map,
            "lease_shape": lease_shape_for_gpus(member),
        })
    groups.sort(key=lambda item: (item["gpus"], item["group_id"]))
    return groups


# ==================== 模型级控制心跳（设计 §12.4） ====================

HEARTBEAT_INTERVAL_S = 5.0
HEARTBEAT_TTL_S = 15.0
HEARTBEAT_FUTURE_TOLERANCE_S = 5.0


def _strict_bool(value: Any):
    return value if isinstance(value, bool) else None


def _strict_nonneg_int(value: Any):
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _strict_flag01(value: Any):
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value in (0, 1) else None


def _strict_pos_int(value: Any):
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _strict_nonneg_number(value: Any):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _strict_gpu_list(value: Any, *, allow_empty: bool):
    if not isinstance(value, list):
        return None
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            return None
        if item not in out:
            out.append(item)
    if not allow_empty and not out:
        return None
    out.sort()
    return out


def _strict_timestamp(value: Any):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def parse_model_heartbeat(entry: Any):
    """严格解析 §12.4 模型级心跳元素；任何控制字段缺失/非法返回 None。

    不伪造 0：缺字段不会按 0/False/[] 补齐；`available`/`loaded` 必须严格
    布尔；能力标志必须严格整数 0/1（放置要求二者均为 1）；`workers` 必须
    为正整数。心跳仍按模型输出；同域同卡集的不同模型共享域级 `group_id`，
    解析/过滤按条目 `model` 独立处理，不做 group_id 全局唯一校验或去重。
    """
    if not isinstance(entry, dict):
        return None
    model = entry.get("model")
    if not isinstance(model, str) or not model:
        return None
    group_id = entry.get("group_id")
    if not isinstance(group_id, str) or not GROUP_ID_RE.fullmatch(group_id):
        return None
    active = _strict_nonneg_int(entry.get("active"))
    queue = _strict_nonneg_int(entry.get("queue"))
    oldest = _strict_nonneg_number(entry.get("oldest_wait_s"))
    workers = _strict_pos_int(entry.get("workers"))
    available = _strict_bool(entry.get("available"))
    loaded = _strict_bool(entry.get("loaded"))
    actual_gpus = _strict_gpu_list(entry.get("actual_gpus"),
                                   allow_empty=True)
    adopt = _strict_flag01(entry.get("placement_adopt"))
    center = _strict_flag01(entry.get("center_placement"))
    if (active is None or queue is None or oldest is None
            or workers is None or available is None or loaded is None
            or actual_gpus is None or adopt is None or center is None):
        return None
    return {
        "model": model,
        "group_id": group_id,
        "active": active,
        "queue": queue,
        "oldest_wait_s": oldest,
        "workers": workers,
        "available": available,
        "loaded": loaded,
        "actual_gpus": actual_gpus,
        "placement_adopt": adopt,
        "center_placement": center,
    }


def model_heartbeat_fresh(updated: Any, now: Any,
                          ttl_s: float = HEARTBEAT_TTL_S,
                          future_tolerance_s: float =
                          HEARTBEAT_FUTURE_TOLERANCE_S):
    """心跳时间新鲜度：超过 15s 或未来超过 5s 视为失效；非法时间失效。"""
    u = _strict_timestamp(updated)
    n = _strict_timestamp(now)
    if u is None or n is None:
        return False
    age = n - u
    if not math.isfinite(age):
        return False
    return -float(future_tolerance_s) <= age <= float(ttl_s)


def selectable_model_heartbeat(entry: Any, updated: Any, now: Any):
    """可参与候选/就绪判定：完整合法、新鲜、available=true 且双能力=1。"""
    parsed = parse_model_heartbeat(entry)
    if parsed is None:
        return None
    if not model_heartbeat_fresh(updated, now):
        return None
    if parsed["available"] is not True:
        return None
    if parsed["placement_adopt"] != 1 or parsed["center_placement"] != 1:
        return None
    return parsed


# ==================== 候选硬过滤与动态打分（设计 §5 / §7.1 / §7.2） ====================

def input_server_set(input_servers: Any):
    """归一化输入数据位置约束：None=无约束；字符串按单个 server_id；
    其它可迭代对象转字符串集合；非法类型返回空集（fail-closed）。"""
    if input_servers is None:
        return None
    if isinstance(input_servers, str):
        return {input_servers}
    try:
        return {str(s) for s in input_servers if s is not None}
    except TypeError:
        return set()


def filter_candidates(candidates: Any, now: Any, *, input_servers=None):
    """过滤掉不满足放置条件的候选；输入候选不被修改。

    候选 dict 需包含：
    - 心跳 §12.4 字段（model/group_id/active/queue/oldest_wait_s/workers/
      available/loaded/actual_gpus/placement_adopt/center_placement）与
      updated 接收时间戳；
    - 候选身份/配置：server_id/domain/model/gpus/reserved_gpus；
    - 硬过滤标记：server_enabled/domain_enabled/model_enabled/drain/
      agent_online/token_ok/data_allowed（缺字段 fail-closed）；
    - 可选容量/热度：capacity/effective_workers/remaining_capacity/hot。
    input_servers=None 表示无输入数据位置约束；集合（含空集）为硬约束，
    绑定输入但位置未知时返回空候选（等待而非去其它节点报不存在）。
    """
    if not isinstance(candidates, (list, tuple)):
        return []
    required_servers = input_server_set(input_servers)
    out = []
    for raw in candidates:
        if not isinstance(raw, dict):
            continue
        sid = raw.get("server_id")
        domain = raw.get("domain")
        model = raw.get("model")
        if not isinstance(sid, str) or not sid:
            continue
        if not isinstance(domain, str) or not domain:
            continue
        dom = _normalize_domain(domain)
        if dom not in _DOMAINS:
            continue
        if not isinstance(model, str) or not model:
            continue
        hb = selectable_model_heartbeat(raw, raw.get("updated"), now)
        if hb is None or hb["model"] != model:
            continue
        # 服务器/域/模型启用、drain、Agent/token 与数据位置为硬约束；
        # 缺字段同样 fail-closed，不默认放行。
        if raw.get("server_enabled") is not True:
            continue
        if raw.get("domain_enabled") is not True:
            continue
        if raw.get("model_enabled") is not True:
            continue
        if raw.get("drain") is not False:
            continue
        if raw.get("agent_online") is not True:
            continue
        if raw.get("token_ok") is not True:
            continue
        if raw.get("data_allowed") is not True:
            continue
        if required_servers is not None and sid not in required_servers:
            continue
        gpus = _strict_gpu_list(raw.get("gpus"), allow_empty=False)
        if gpus is None:
            continue
        raw_reserved = raw.get("reserved_gpus")
        if not isinstance(raw_reserved, list):
            continue
        reserved = _strict_gpu_list(raw_reserved, allow_empty=True)
        if reserved is None:
            continue
        if set(gpus) & set(reserved) or set(hb["actual_gpus"]) & set(reserved):
            continue
        workers = hb["workers"]
        cap = raw.get("capacity")
        if cap is not None:
            cap = _strict_pos_int(cap)
            if cap is None:
                continue
        ew_max = min(workers, cap) if cap is not None else workers
        eff_raw = raw.get("effective_workers")
        if eff_raw is not None:
            ew = _strict_pos_int(eff_raw)
            if ew is None or ew > ew_max:
                continue
        else:
            ew = ew_max
        rem_max = ew - hb["active"]
        rem_raw = raw.get("remaining_capacity")
        if rem_raw is not None:
            rem = _strict_nonneg_int(rem_raw)
            if rem is None:
                continue
            remaining = rem
        else:
            remaining = max(0, rem_max)
        if remaining <= 0 or remaining > rem_max:
            continue
        hot = raw.get("hot", False)
        if not isinstance(hot, bool):
            continue
        item = dict(raw)
        item.update({
            "server_id": sid,
            "domain": dom,
            "model": model,
            "group_id": hb["group_id"],
            "gpus": list(gpus),
            "actual_gpus": list(hb["actual_gpus"]),
            "active": hb["active"],
            "queue": hb["queue"],
            "oldest_wait_s": hb["oldest_wait_s"],
            "workers": workers,
            "available": hb["available"],
            "loaded": hb["loaded"],
            "placement_adopt": hb["placement_adopt"],
            "center_placement": hb["center_placement"],
            "effective_workers": int(ew),
            "remaining_capacity": int(remaining),
            "hot": hot,
        })
        out.append(item)
    return out


def _candidate_is_filling(item: dict) -> bool:
    """候选组是否已开始承载任务/租约/已加载，需要优先继续填满。"""
    try:
        ew = int(item["effective_workers"])
        rem = int(item["remaining_capacity"])
        inflight = int(item.get("inflight_placements") or 0)
        active = int(item.get("active") or 0)
        queue = int(item.get("queue") or 0)
    except (TypeError, ValueError, KeyError):
        return False
    # 只有正在承载在途/排队任务（或中心在途占用）的组属于“填充中”；
    # 纯缓存空闲组（hot/loaded 但 active/queue/inflight=0）归入空闲层，
    # 由 LRU 轮转选组，避免单台缓存组长期霸占所有顺序/低并发请求。
    if inflight > 0 or active > 0 or queue > 0:
        return True
    return rem < ew


def _candidate_rank_key(item: dict):
    """排序键（越小越优）：跨服务器 LRU 轮转 + 同机内按组填满。

    1. server_last_used_at 最久未使用的服务器优先（70/71 均承接任务）；
    2. 同服务器内正在承载任务/在途的组先填满（剩余小者优先），容量满后
       再开同机下一组；空闲组按容量大者优先；
    3. 同层用服务器活跃租约数、等待压力、最老等待与热标记作平局；
       不包含服务器 ID/IP 固定偏好。
    """
    ew = max(1, int(item["effective_workers"]))
    pressure = Fraction(
        int(item["active"]) + int(item["queue"]), ew)
    try:
        oldest = Fraction(item["oldest_wait_s"])
    except (TypeError, ValueError):
        oldest = Fraction(str(item["oldest_wait_s"]))
    is_hot = bool(item.get("hot") is True or item.get("loaded") is True)
    rem = int(item["remaining_capacity"])
    try:
        server_leases = int(item.get("server_active_leases") or 0)
    except (TypeError, ValueError):
        server_leases = 0
    try:
        server_last = float(item.get("server_last_used_at") or 0.0)
    except (TypeError, ValueError):
        server_last = 0.0
    # 跨服务器轮转：优先活跃租约更少的服务器（把 70 的空闲容量用起来），
    # 其次最久未使用时间；同一服务器内仍按组填满优先（活跃/在途组先填满、
    # 剩余小者优先；空闲组容量大者优先），兼顾单组 work 填满。
    if _candidate_is_filling(item):
        return (server_leases, server_last, 0, rem, pressure, oldest,
                0 if is_hot else 1)
    return (server_leases, server_last, 1, -rem, pressure, oldest,
            0 if is_hot else 1)


def rank_candidates(candidates: Any, now: Any, rng=None):
    """过滤并按组填满优先排序候选（历史纯函数；0.40.12 起中心实际放置
    使用 app._placement_cycle_order 的固定组顺序/work 数循环，不再调用本函数）。

    - 存在已占用/已加载/在途组时，全量按填满优先排序，不做随机采样，
      保证同一组在 remaining_capacity 用尽前持续接收任务；
    - 只有全部候选都是空闲组（冷启动）且 >3 时，才用 Power of Two Choices
      选出首个组，随后该组因租约/在途占用成为 filling 组并被持续填满。
    不按服务器 ID/IP 或固定比例分支。rng 为可选扩展（测试/采样用）；默认以
    now 派生确定性随机源，保证相同 (candidates, now) 纯函数结果一致。
    """
    valid = filter_candidates(candidates, now)
    if len(valid) <= 3 or any(_candidate_is_filling(c) for c in valid):
        return sorted(valid, key=_candidate_rank_key)
    if rng is None:
        # 纯函数：相同 (candidates, now) 得到相同排序；生产 time.time() 变化。
        rng = random.Random(repr(now))
    remaining = list(valid)
    ordered = []
    while remaining:
        if len(remaining) == 1:
            ordered.append(remaining.pop())
            break
        i, j = rng.sample(range(len(remaining)), 2)
        best = i if (_candidate_rank_key(remaining[i])
                     <= _candidate_rank_key(remaining[j])) else j
        ordered.append(remaining.pop(best))
    return ordered
