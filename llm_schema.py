"""LLM 域模型行校验（中心与节点共用）。"""
from __future__ import annotations

import re

DOMAIN = "LLM"
KINDS = ("vllm", "other")
UNIT_DIR = "/etc/systemd/system"

MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
INPUT_KEYS = ("enabled", "unit", "kind", "gpus", "port", "concurrency",
              "health_path", "apikey", "aliases")
DERIVED_KEYS = frozenset({"cards", "workers", "workers_map"})
_ROW_KEYS = frozenset(INPUT_KEYS)
_MAX_UNIT_LEN = 120

# 按路径精确匹配的管理类端点，默认透传时屏蔽
DENY_PATHS = frozenset({
    "/load", "/unload", "/sleep", "/wake_up", "/reset_prefix_cache",
    "/reset_mm_cache", "/collective_rpc", "/scale_elastic_ep",
    "/init_comm_state", "/apply_model", "/add_speculative_adapters",
    "/register_model", "/unregister_model", "/save_sharded_state",
    "/migrate_sharded_state", "/reinit_distributed_env", "/update_config",
    "/start_profile", "/stop_profile", "/cpu_offload",
})


def normalize_unit(raw):
    """unit 文件名归一化为带 .service 后缀；非法返回 None。"""
    if not isinstance(raw, str) or not raw or len(raw) > _MAX_UNIT_LEN:
        return None
    unit = raw if raw.endswith(".service") else raw + ".service"
    if len(unit) > _MAX_UNIT_LEN:
        return None
    if "/" in unit or "\\" in unit or ".." in unit or unit[0] in "-.":
        return None
    if any(ch.isspace() or ord(ch) < 32 for ch in unit):
        return None
    return unit


def input_row(row):
    """投影出输入行允许的键（INPUT_KEYS，含可选 apikey），丢弃派生字段。"""
    if not isinstance(row, dict):
        return row
    return {k: row[k] for k in INPUT_KEYS if k in row}


def project_input_models(raw):
    """清洗前投影整表：忽略派生键，其余未知键保留给 clean_row 判非法。"""
    if not isinstance(raw, dict):
        return raw
    out = {}
    for model, row in raw.items():
        if not isinstance(row, dict):
            out[model] = row
            continue
        projected = input_row(row)
        projected.update({k: v for k, v in row.items()
                          if k not in _ROW_KEYS and k not in DERIVED_KEYS})
        out[model] = projected
    return out


def _allowed_gpu_set(allowed_gpus):
    out = set()
    for g in allowed_gpus or ():
        if isinstance(g, int) and not isinstance(g, bool):
            out.add(g)
    return out


def clean_row(model, raw, allowed_gpus):
    """校验并归一化一行 LLM 模型配置；非法抛 ValueError。"""
    if not isinstance(model, str) or not MODEL_NAME_RE.fullmatch(model):
        raise ValueError(f"模型名非法: {model!r}")
    if not isinstance(raw, dict):
        raise ValueError(f"LLM.{model}: 配置需为对象")
    unknown = sorted(str(k) for k in set(raw) - _ROW_KEYS)
    if unknown:
        raise ValueError(f"LLM.{model}: 未知字段 {', '.join(unknown)}")
    enabled = raw.get("enabled")
    if not isinstance(enabled, bool):
        raise ValueError(f"LLM.{model}: enabled 需为布尔值")
    unit = normalize_unit(raw.get("unit"))
    if unit is None:
        raise ValueError(f"LLM.{model}: unit 文件名非法")
    kind = raw.get("kind")
    if kind not in KINDS:
        raise ValueError(f"LLM.{model}: kind 需为 {'/'.join(KINDS)}")
    raw_gpus = raw.get("gpus")
    if not isinstance(raw_gpus, list) or not raw_gpus:
        raise ValueError(f"LLM.{model}: gpus 需为非空整数数组")
    allowed = _allowed_gpu_set(allowed_gpus)
    gpus = []
    for g in raw_gpus:
        if isinstance(g, bool) or not isinstance(g, int) or g < 0:
            raise ValueError(f"LLM.{model}: gpus 需为非负整数")
        if g not in allowed:
            raise ValueError(
                f"LLM.{model}: GPU {g} 不在该服务器受管范围")
        if g not in gpus:
            gpus.append(g)
    gpus.sort()
    port = raw.get("port")
    if (isinstance(port, bool) or not isinstance(port, int)
            or not 1 <= port <= 65535):
        raise ValueError(f"LLM.{model}: port 需为 1~65535 的整数")
    concurrency = raw.get("concurrency")
    if (isinstance(concurrency, bool) or not isinstance(concurrency, int)
            or concurrency < 1):
        raise ValueError(f"LLM.{model}: concurrency 需为不小于 1 的整数")
    health_path = raw.get("health_path", "/health")
    if (not isinstance(health_path, str) or not health_path.startswith("/")
            or any(ch.isspace() or ord(ch) < 32 for ch in health_path)):
        raise ValueError(f"LLM.{model}: health_path 需为以 / 开头的路径")
    apikey_raw = raw.get("apikey")
    if apikey_raw is None:
        apikey_raw = ""
    if not isinstance(apikey_raw, str):
        raise ValueError(f"LLM.{model}: apikey 需为字符串")
    apikey = apikey_raw.strip()
    if len(apikey) > 512 or any(
            not (0x21 <= ord(ch) <= 0x7e) for ch in apikey):
        raise ValueError(f"LLM.{model}: apikey 非法（仅接受可见 ASCII）")
    aliases_raw = raw.get("aliases")
    aliases = []
    if aliases_raw is not None:
        if not isinstance(aliases_raw, list):
            raise ValueError(f"LLM.{model}: aliases 需为字符串数组")
        for a in aliases_raw:
            if not isinstance(a, str) or not MODEL_NAME_RE.fullmatch(a):
                raise ValueError(f"LLM.{model}: 别名非法 {a!r}")
            if a == model:
                raise ValueError(f"LLM.{model}: 别名不能与模型名相同")
            if a not in aliases:
                aliases.append(a)
        if len(aliases) > 16:
            raise ValueError(f"LLM.{model}: 别名过多")
    cards = len(gpus)
    # LLM 域一个卡组（cards 张 GPU）只加载 1 个模型实例：每卡组 worker 数固定 1；
    # 并发数（max num）单独表达模型最大并发，不参与 workers 拆分。workers_map
    # 仍覆盖卡组全部 GPU（placement 逐卡键约束），仅首卡记 1、其余记 0。
    workers = 1
    workers_map = {str(g): (1 if i == 0 else 0) for i, g in enumerate(gpus)}
    out = {
        "enabled": enabled,
        "unit": unit,
        "kind": kind,
        "gpus": gpus,
        "port": port,
        "concurrency": concurrency,
        "health_path": health_path,
        "cards": cards,
        "workers": workers,
        "workers_map": workers_map,
    }
    if apikey:
        # 可选：调用该 unit 时附带的 API Key（空/省略表示 unit 不需要 Key）
        out["apikey"] = apikey
    if aliases:
        # 可选：额外可调用的模型别名（/v1/models 一并列出，入口解析到正式名）
        out["aliases"] = aliases
    return out


def clean_models(raw, allowed_gpus):
    """校验整张 LLM 模型表；unit/端口/别名冲突抛 ValueError。"""
    if not isinstance(raw, dict):
        raise ValueError("models 需为对象")
    out = {}
    used_units = {}
    used_ports = {}
    for model, cfg in raw.items():
        row = clean_row(model, cfg, allowed_gpus)
        unit = row["unit"]
        if unit in used_units:
            raise ValueError(
                f"LLM: unit {unit} 重复（{used_units[unit]} 与 {model}）")
        port = row["port"]
        if port in used_ports:
            raise ValueError(
                f"LLM: port {port} 重复（{used_ports[port]} 与 {model}）")
        used_units[unit] = model
        used_ports[port] = model
        out[model] = row
    names = set(out.keys())
    alias_owner = {}
    for model, row in out.items():
        for a in row.get("aliases") or ():
            if a in names:
                raise ValueError(
                    f"LLM: 别名 {a} 与同表模型名冲突（{model}）")
            if a in alias_owner and alias_owner[a] != model:
                raise ValueError(
                    f"LLM: 别名 {a} 重复（{alias_owner[a]} 与 {model}）")
            alias_owner[a] = model
    return out


def configured_models(servers):
    """服务器、LLM 域与模型行都 enabled 为真的模型名。"""
    if isinstance(servers, dict):
        items = [servers] if "domains" in servers else list(servers.values())
    elif servers is None:
        items = []
    else:
        try:
            items = list(servers)
        except TypeError:
            items = []
    out = set()
    for srv in items:
        if not isinstance(srv, dict) or not srv.get("enabled", True):
            continue
        domains = srv.get("domains")
        if not isinstance(domains, dict):
            continue
        llm = domains.get(DOMAIN)
        if not isinstance(llm, dict) or not llm.get("enabled"):
            continue
        models = llm.get("models")
        if not isinstance(models, dict):
            continue
        for name, row in models.items():
            if isinstance(row, dict) and row.get("enabled") is True:
                out.add(str(name))
    return out


def configured_model_map(servers):
    """可调用模型 id -> 正式模型名映射：所有启用模型名及其别名。

    正式模型名优先（若别名与其它启用正式名冲突，不覆盖正式名）。
    """
    if isinstance(servers, dict):
        items = [servers] if "domains" in servers else list(servers.values())
    elif servers is None:
        items = []
    else:
        try:
            items = list(servers)
        except TypeError:
            items = []
    canon = {}
    rows = []
    for srv in items:
        if not isinstance(srv, dict) or not srv.get("enabled", True):
            continue
        domains = srv.get("domains")
        if not isinstance(domains, dict):
            continue
        llm = domains.get(DOMAIN)
        if not isinstance(llm, dict) or not llm.get("enabled"):
            continue
        models = llm.get("models")
        if not isinstance(models, dict):
            continue
        for name, row in models.items():
            if isinstance(row, dict) and row.get("enabled") is True:
                canon[str(name)] = str(name)
                rows.append((str(name), row))
    out = dict(canon)
    for name, row in rows:
        aliases = row.get("aliases")
        if not isinstance(aliases, list):
            continue
        for a in aliases:
            if isinstance(a, str) and a and a not in out:
                out[a] = name
    return out


def path_denied(path):
    """拒绝名单按路径精确匹配（不含查询串）。"""
    if not isinstance(path, str):
        return False
    return path.split("?", 1)[0] in DENY_PATHS
