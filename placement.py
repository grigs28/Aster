"""0.39.83 多服务器模型级放置：纯函数形状解析。

本模块只做纯计算，不读写 settings/数据库/网络：
- `effective_models(server, domain)`：统一模型行 enabled 并解析通用资源形状；
- `group_candidates(server, domain, model, free_gpus)`：按配置 cards 生成
  不可变租约组候选（单卡逐组、多卡同机整组，缺卡不给半组）。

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
import re
from typing import Any, Iterable

GROUP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_DOMAINS = ("IMG", "VID", "TTS", "ASR", "OCR", "PADDLEOCR")
_WORKER_DEFAULT = {"IMG": 1, "VID": 1, "OCR": 1, "PADDLEOCR": 1,
                   "TTS": 0, "ASR": 0}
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


def make_group_id(domain: str, model: str, gpus: Iterable[int]) -> str:
    """按域、模型和成员卡集生成稳定合法的 1~64 位 group_id。"""
    key = json.dumps([str(domain or "").upper(), str(model),
                      sorted(int(g) for g in gpus)],
                     ensure_ascii=False, separators=(",", ":"))
    return "grp-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:40]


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
    """按有效模型配置生成不可变组候选（仅形状/候选，不做租约状态读写）。"""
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
    per = {}
    for key, value in (effective.get("workers_map") or {}).items():
        g = _as_optional_int(key)
        n = _as_optional_int(value)
        if g is None or g < 0 or n is None or n <= 0:
            continue
        per[g] = n
    reserved = set(_gpu_list(server.get("reserved_gpus") or []))
    eligible = sorted(g for g in effective.get("gpus", [])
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
        total_workers = sum(per[g] for g in member)
        if cards == 1:
            capacity = per[member[0]]
        elif raw_concurrency is not None and raw_concurrency > 0:
            capacity = min(int(raw_concurrency), total_workers)
        else:
            capacity = max(1, total_workers // cards)
        groups.append({
            "group_id": make_group_id(dom, model, member),
            "gpus": member,
            "workers": int(total_workers),
            "cards": int(cards),
            "mem": _mem_for_group(raw_cfg, member),
            "capacity": int(capacity),
            "workers_map": {str(g): per[g] for g in member},
        })
    groups.sort(key=lambda item: (item["gpus"], item["group_id"]))
    return groups
