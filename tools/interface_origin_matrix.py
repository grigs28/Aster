#!/usr/bin/env python3
"""生成并校验 P0b 逐接口回源矩阵。

路由与常量通过AST从源码静态提取，不导入BFF/TTS/ASR运行时模块，避免
触发网关导入期DB维护。BFF 的 TTS 透传子路径取静态网关 routes 与白名单
交集；公开 install.sh 另列 known_contract；OCR/PADDLEOCR 行只列仓库有依据
的已知业务契约。
生成器只是维护工具，测试会独立用AST读取 routes 与静态 JSONL 对账。
"""
import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATRIX_PATH = ROOT / "docs" / "interface-origin-matrix.jsonl"
FIELDS = (
    "source", "method", "path", "domain", "entry", "current_sid",
    "storage", "expected_origin", "owner", "on_target_switch",
    "p2a_status", "coverage",
)
SOURCES = {"bff", "tts_gateway", "asr_gateway", "ocr_gateway", "paddleocr_gateway"}
DOMAINS = {"IMG", "VID", "TTS", "ASR", "OCR", "PADDLEOCR", "CENTER", "MULTI"}
METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}
BUILTIN_DOCS_PATHS = {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
SOURCE_FILES = {
    "bff": ROOT / "app.py",
    "tts_gateway": ROOT / "tts_multi" / "gateway.py",
    "asr_gateway": ROOT / "asr_multi" / "gateway.py",
}
ROUTER_FILES = {
    "bff": (ROOT / "stress36.py",),
}


def _source_tree(source):
    return ast.parse(SOURCE_FILES[source].read_text(encoding="utf-8"))


def _literal_assignment(tree, name):
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(isinstance(target, ast.Name) and target.id == name
               for target in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"找不到常量赋值{name}")


def _tree_route_keys(tree, owner_ids):
    keys = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call):
                continue
            func = decorator.func
            if not (isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and func.value.id in owner_ids):
                continue
            verb = func.attr.lower()
            if verb == "api_route":
                keyword = next((k.value for k in decorator.keywords
                                if k.arg == "methods"), None)
                if keyword is None:
                    continue
                methods = ast.literal_eval(keyword)
            elif verb in {"get", "post", "put", "patch", "delete"}:
                methods = [verb]
            else:
                continue
            if not decorator.args or not isinstance(decorator.args[0], ast.Constant):
                continue
            path = decorator.args[0].value
            if not isinstance(path, str) or path in BUILTIN_DOCS_PATHS:
                continue
            keys.update((method.upper(), path) for method in methods)
    return keys


def fastapi_route_keys(source):
    """静态提取@app/@router路由；不导入运行时模块，不触发其DB维护。"""
    keys = _tree_route_keys(_source_tree(source), {"app"})
    for path in ROUTER_FILES.get(source, ()):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        keys |= _tree_route_keys(tree, {"router"})
    return sorted(keys)


def _path_domain(path, rules):
    for prefix, domain in rules:
        if path == prefix or path.startswith(prefix.rstrip("/") + "/") \
                or (prefix.endswith("/") and path.startswith(prefix)):
            return domain
    return ""


def _gw_path_allowed(path, prefixes):
    p = (path or "").strip("/")
    if not p or ".." in p or "//" in p or "://" in p:
        return False
    return any(p == prefix or p.startswith(prefix + "/") for prefix in prefixes)


def _gw_requires_admin(method, path, admin_paths):
    return path in admin_paths or (path.startswith("api/lora") and method != "GET")


IMG_STORAGE = (
    "srv-70：OUTPUT_DIR/ComfyUI output；jobs（SQLite/openGauss，"
    "无owner/server_id）；_jobs/_dq节点内存"
)
IMG_OWNER = "无owner；中心仅要求登录/有效Key，节点处理不过滤属主"
TTS_STORAGE = (
    "共享 cluster_objects（domain=TTS，owner/server_id）+ 执行节点 "
    "TTS_OUT_DIR/TTS_VOICES_DIR/tts_audio（有owner、server_id；节点按owner+"
    "本机server_id过滤，旧无owner仅管理员、旧无server_id行仅本机文件存在时归属）；"
    "_tts_synth_jobs节点内存；网关tts_jobs.db/VOICES_DIR"
)
VID_STORAGE = "srv-70：_VIDEO_JOBS节点内存；VIDEO_DIR MP4+sidecar JSON（无server_id）"
ASR_STORAGE = (
    "srv-70：ASR网关内存队列；asr_results（有owner、server_id；"
    "节点角色按owner+本节点server_id定位，空server_id旧行按本机旧记录）；"
    "同步音频不落结果文件"
)


def load_rows(path=None):
    source = Path(path) if path else MATRIX_PATH
    rows = []
    with source.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{source}:{lineno} 不是JSON对象")
            rows.append(value)
    return rows


def validate_rows(rows):
    errors = []
    seen = set()
    for i, r in enumerate(rows, 1):
        if not isinstance(r, dict):
            errors.append(f"row {i}: 不是对象")
            continue
        if set(r) != set(FIELDS):
            errors.append(f"row {i}: 字段集不符 {sorted(set(r) ^ set(FIELDS))}")
            continue
        valid_types = True
        for field in FIELDS:
            if not isinstance(r[field], str) or not r[field].strip():
                errors.append(f"row {i}: {field}必须是非空字符串")
                valid_types = False
        if not valid_types:
            continue
        key = (r["source"], r["method"], r["path"])
        if key in seen:
            errors.append(f"row {i}: 重复键{key}")
        seen.add(key)
        if r["source"] not in SOURCES:
            errors.append(f"row {i}: 未知source={r['source']}")
        if r["method"] not in METHODS:
            errors.append(f"row {i}: 未知method={r['method']}")
        if not r["path"].startswith("/"):
            errors.append(f"row {i}: path不是完整绝对路径")
        if r["domain"] not in DOMAINS:
            errors.append(f"row {i}: 未知domain={r['domain']}")
        if r["source"] in {"tts_gateway", "asr_gateway"}:
            allowed_coverage = {"fastapi_exact"}
        elif r["source"] == "bff":
            allowed_coverage = {"fastapi_exact", "known_contract"}
        else:
            allowed_coverage = {"known_contract"}
        if r["coverage"] not in allowed_coverage:
            errors.append(f"row {i}: coverage不在{sorted(allowed_coverage)}")
        if r["source"] == "bff" and r["coverage"] == "known_contract" \
                and not r["path"].startswith("/api/tts/gw/") \
                and not r["path"].startswith("/ocr/mineru/") \
                and not r["path"].startswith("/paddleocr/") \
                and r["path"] != "/api/cluster/agent/install.sh":
            errors.append(f"row {i}: BFF known_contract仅用于TTS透传子路径/OCR-PA中心命名空间/公开install.sh")
    return errors


def _base(source, method, path, domain, entry, sid, storage, origin,
          owner, switch, p2a, coverage="fastapi_exact"):
    return {
        "source": source, "method": method, "path": path, "domain": domain,
        "entry": entry, "current_sid": sid, "storage": storage,
        "expected_origin": origin, "owner": owner,
        "on_target_switch": switch, "p2a_status": p2a, "coverage": coverage,
    }


def _img_row(method, path):
    state_paths = {"/v1/models", "/api/models", "/api/edit/model", "/api/edit/ready"}
    if path in state_paths:
        storage = "srv-70：节点模型/进程状态；无业务结果写入"
        owner = "只读模型/状态；无业务owner"
        switch = "只反映当前srv-70，不是集群聚合；切换后看不到原节点状态"
        p2a = "pending_origin"
    elif path == "/api/models/preload":
        storage = "srv-70：节点图像服务进程与驻留状态；无业务结果"
        owner = "管理员；无业务owner"
        switch = "只预热当前srv-70；切换目标不会迁移原节点驻留状态"
        p2a = "not_applicable"
    elif path == "/v1/design/presets":
        storage = "srv-70：presets（SQLite/openGauss）；无节点文件定位"
        owner = "预置样式无owner；读取不涉及业务对象定位"
        switch = "当前仅读srv-70；多机时需共享或聚合预设，不得把单节点结果当全集"
        p2a = "pending_origin"
    else:
        storage = IMG_STORAGE
        owner = IMG_OWNER
        if path.startswith(("/image/", "/thumb/")):
            switch = (
                "切到新IMG目标会在错误节点读文件并404；P2A必须按文件原执行srv-70回源，"
                "源不可达则失败，禁止换机伪造结果"
            )
        elif path.startswith(("/api/history", "/api/jobs/", "/v1/jobs/")):
            switch = (
                "切到新IMG目标会漏历史或404/误删；P2A必须按job原执行srv-70回源，"
                "源不可达则失败，禁止换机假查"
            )
        else:
            switch = (
                "当前仅回退srv-70；未来新任务可选执行节点，但job/file必须记录执行sid，"
                "后续读取按原节点回源"
            )
        p2a = "pending_owner_and_origin"
    return _base("bff", method, path, "IMG", "center_domain_url_fallback",
                 "srv-70", storage, "srv-70", owner, switch, p2a)


def _vid_row(method, path):
    if path == "/api/video/library/clear":
        return _base(
            "bff", method, path, "VID", "center_domain_url_fallback", "srv-70",
            VID_STORAGE, "srv-70", "仅管理员；清空当前srv-70视频库，非普通owner操作",
            "当前只清srv-70；多机时不得把单节点清空当作全集群清空，需按原执行节点逐项定位",
            "pending_origin",
        )
    if any(x in path for x in ("/jobs/", "/library", "/video/")) and method != "POST":
        switch = (
            "当前切目标会404/漏数据；必须按job/video原执行srv-70回源，"
            "源不可达失败，禁止换机重执行"
        )
    else:
        switch = (
            "当前仅回退srv-70；任务接单后固定执行节点，后续job/content/library"
            "必须按原执行sid回源"
        )
    return _base(
        "bff", method, path, "VID", "center_domain_url_fallback", "srv-70",
        VID_STORAGE, "srv-70",
        "owner=_request_identity；普通用户按owner，管理员可全局",
        switch, "pending_origin",
    )


def _tts_row(method, path):
    if path == "/api/tts/history/clear":
        return _base(
            "bff", method, path, "TTS", "center_tts_data_fanout",
            "live_tts_servers", TTS_STORAGE, "live_tts_servers",
            "仅管理员；中心 fanout 到各 live TTS 节点，节点仅清本机 server_id 行及本机文件（含本机旧无来源行），不跨节点删行",
            "按 server_id 回源各节点分别清理；任节点失败明确返回 unavailable/错误，不静默丢文件",
            "implemented",
        )
    if path == "/api/tts/gw/{path:path}":
        return _base(
            "bff", method, path, "TTS", "center_placement_adopt_or_state",
            "placement_selected_or_tts_servers", TTS_STORAGE,
            "placement_selected_or_tts_servers",
            "动态按子路径/method：api/load、api/unload及非GET api/lora需管理员，其余白名单需有效调用方；见known_contract子路径行",
            "GET 走 live TTS 节点状态 fanout；非 GET 由中心 placement/adopt 选择组并注入受信组头透传节点网关；具体权限/租约见known_contract行",
            "implemented",
        )
    if path == "/api/tts/synth_job/{job_id}":
        return _base(
            "bff", method, path, "TTS", "center_tts_object_origin",
            "object_server_id_or_live_tts_servers",
            "节点 _tts_synth_jobs 内存 job + 持久 tts_audio/cluster_objects（owner/server_id）",
            "object_server_id_or_live_tts_servers",
            "内存job校验owner；持久音频/历史按owner+本机server_id；旧无owner仅管理员",
            "按对象 server_id 回源原执行节点；多节点无对象定位时拒绝跨节点猜测，源不可达失败",
            "implemented",
        )
    state_paths = {"/api/tts/status", "/api/tts/voices",
                   "/api/tts/adapter/status", "/api/tts/groups"}
    admin_paths = {
        "/api/tts/preload", "/api/tts/adapter/load", "/api/tts/adapter/unload",
    }
    regular_control_paths = {"/api/tts/load", "/api/tts/unload"}
    if path == "/api/tts/adapter_speak":
        storage = ("共享 cluster_objects（owner/server_id）+ 执行节点 tts_audio/"
                   "TTS_OUT_DIR；placement/adopt 组租约")
        owner = "仅管理员；合成结果按owner写入 tts_audio（旧无owner仅管理员）"
        switch = "输入adapter与输出绑定placement所选组/节点；按对象server_id回源，缺失/不可达失败，禁止换机重试"
        entry, sid, p2a = "center_placement_adopt", "placement_selected", "implemented"
    elif path == "/api/tts/adapter/status":
        storage = "live TTS 节点 BFF/TTS worker与LoRA驻留状态（组作用域只读）；无业务结果写入"
        owner = "仅管理员；无业务owner"
        switch = "中心按 live 节点 fanout/确定性状态读取；只反映节点状态，不是全局单一实例"
        entry, sid, p2a = "center_tts_state_fanout", "dynamic_tts_servers", "implemented"
    elif path in regular_control_paths:
        storage = "placement/adopt 组租约：节点 BFF/TTS worker进程与驻留状态"
        owner = "有效用户或管理员Key/会话；placement/adopt 组作用域；无业务owner"
        switch = "由中心 placement/adopt 选组并分配租约，不写死单节点；已发出请求不得换机重放"
        entry, sid, p2a = "center_placement_adopt", "placement_selected", "implemented"
    elif path in state_paths:
        storage = "live TTS 节点 BFF/TTS网关/worker进程只读状态（组/节点作用域）；无业务结果写入"
        owner = "已认证调用；只读节点/组状态，无业务owner"
        switch = "中心按 live TTS 节点 fanout 聚合并标注 unavailable；不是固定单节点"
        entry, sid, p2a = "center_tts_state_fanout", "dynamic_tts_servers", "implemented"
    elif path in admin_paths:
        storage = "placement/adopt 组租约：节点 BFF/TTS网关/worker与LoRA驻留状态"
        owner = "管理员；placement/adopt 组作用域；无业务owner"
        switch = "由中心 placement/adopt 选组分配租约；不迁移原节点模型或适配器状态"
        entry, sid, p2a = "center_placement_adopt", "placement_selected", "implemented"
    else:
        storage = TTS_STORAGE
        if path.startswith(("/api/tts/synth_job", "/api/tts/design_job", "/api/tts/clone_job")):
            owner = "内存job校验owner；持久音频/历史按owner+本机server_id；旧无owner仅管理员；placement/adopt组作用域"
        elif any(x in path for x in (
                "history", "audio", "groups", "synth_job", "clone_voices", "voice_library")):
            owner = "owner按中心身份隔离：普通用户仅自己记录/音色，旧无owner仅管理员；管理员可全局；节点按owner+本机server_id过滤"
        else:
            owner = "owner按中心身份写入 tts_audio；普通用户仅自己对象，旧无owner仅管理员；placement/adopt 组作用域"
        if path == "/api/tts/history":
            entry, sid = "center_tts_data_fanout", "shared_cluster_objects_or_live_tts_servers"
            switch = "共享 cluster_objects 按 owner 过滤 + live 节点旧数据分页 fanout/去重；节点按本机 server_id 返回"
        elif path.startswith("/api/tts/audio/") or path.startswith("/api/tts/clone_voices/"):
            entry, sid = "center_tts_object_origin", "object_server_id_or_live_tts_servers"
            switch = "按全局对象 server_id 回源原节点并再次鉴权；无对象旧标识仅单活节点兼容，多节点 fail-closed"
        elif any(x in path for x in ("history", "clone_voices", "voice_library", "groups")):
            entry, sid = "center_tts_data_fanout", "shared_cluster_objects_or_live_tts_servers"
            switch = "共享元数据/ live 节点 fanout 按 owner 过滤合并；节点按 owner+本机 server_id 定位"
        elif any(x in path for x in ("clone", "design", "adapter_speak", "speak", "synth", "batch")):
            entry, sid = "center_placement_adopt", "placement_selected"
            switch = "输入 voice_id/ref_audio 校验 owner/visibility 并参与候选亲和；输出经 placement/adopt 组租约落到执行节点"
        else:
            entry, sid = "center_placement_adopt", "placement_selected"
            switch = "placement/adopt 组作用域；结果对象按 server_id 注册，历史/下载按原节点回源"
        p2a = "implemented"
    return _base("bff", method, path, "TTS", entry, sid,
                 storage, sid, owner, switch, p2a)

def make_tts_gw_contract_row(method, gateway_path, admin_paths, lease_paths):
    """展开BFF catch-all内实际允许且真实存在的网关业务子路径。"""
    subpath = gateway_path.strip("/")
    path = "/api/tts/gw" + gateway_path
    admin = _gw_requires_admin(method, subpath, admin_paths)
    is_get = str(method).upper() == "GET"
    lease = ("组作用域=只读（不建租约）" if is_get
             else "组作用域=需要（中心 placement/adopt 组租约）")
    if admin and gateway_path.startswith("/api/lora"):
        owner = "仅管理员Key通过BFF；但X-Lora-Key被剥离，上游require_lora_write返回403，当前端到端不可用；LoRA资产另有owner/visibility元数据"
    elif admin:
        owner = "仅管理员Key；普通用户Key返回403且不转发上游"
    elif gateway_path == "/api/models":
        owner = "有效用户或管理员Key；只读模型/组状态，无业务owner"
    elif gateway_path == "/api/speak":
        owner = "有效用户或管理员Key；同步任务与tts_jobs无持久owner；结果按owner写 tts_audio/cluster_objects"
    elif gateway_path.startswith("/api/voices"):
        owner = "有效用户或管理员Key；网关音色资产按owner/visibility与组作用域定位"
    elif gateway_path.startswith("/api/lora"):
        owner = "有效用户或管理员Key；中心剥离原caller并统一使用TTS_GATEWAY_KEY，上游service:gateway admin可见全部，不按原caller owner/visibility过滤（已知待办）"
    else:
        owner = "有效用户或管理员Key；只读状态/元数据，无业务owner过滤"

    if gateway_path == "/api/load":
        storage = f"节点 TTS网关模型加载与worker进程；{lease}"
        switch = "中心 placement/adopt 选组分配租约后透传节点网关；已发出的请求不得换机重放"
        p2a = "implemented"
    elif gateway_path == "/api/unload":
        storage = f"节点 TTS网关模型卸载与worker进程；{lease}"
        switch = "仅按已选组作用域卸载；无关 GPU 组保留，已发出的请求不得换机重放"
        p2a = "implemented"
    elif gateway_path == "/api/models":
        storage = f"live TTS 节点网关模型/worker只读状态；{lease}"
        switch = "中心按 live 节点 fanout/状态聚合并标注 unavailable；不是固定单节点"
        p2a = "implemented"
    elif gateway_path == "/api/speak":
        storage = f"节点同步WAV、worker进程、tts_jobs.db 与 tts_audio/cluster_objects；{lease}"
        switch = "同步WAV无需回查；任务只在 placement 所选节点执行，已发出失败禁止换机重放；结果对象按 server_id 回源"
        p2a = "implemented"
    elif gateway_path.startswith("/api/voices"):
        storage = f"节点 tts_multi VOICES_DIR音色音频与元数据（含owner/组作用域）；{lease}"
        switch = "音色绑定资产原节点/组；按 owner/visibility 鉴权并回源，缺失/不可达失败，禁止换机重试"
        p2a = "implemented"
    elif gateway_path.startswith("/api/lora"):
        storage = f"节点 LORA_ROOT适配器文件、owner/visibility元数据与worker状态；{lease}"
        if method == "GET":
            switch = "LoRA资产按 owner/visibility 过滤；中心当前统一以网关服务身份转发（已知待办）"
            p2a = "pending_lora_caller_identity"
        else:
            switch = "当前端到端403不可用，修复跨层写身份前不得当作可用接口；LoRA文件绑定原节点，禁止换机重试"
            p2a = "pending_lora_write_identity"
    elif gateway_path == "/api/pronunciation/capabilities":
        storage = f"节点模型发音能力只读配置；{lease}"
        switch = "只读 live 节点/组模型能力；换目标可能得到不同能力视图"
        p2a = "implemented"
    else:
        storage = f"节点 queue_sched/worker/tts_jobs统计只读状态；{lease}"
        switch = "只读 live 节点/组状态；换目标不会保留原节点状态或任务视图"
        p2a = "implemented"
    entry = "center_tts_state_fanout" if is_get else "center_placement_adopt"
    sid = "dynamic_tts_servers" if is_get else "placement_selected"
    return _base(
        "bff", method, path, "TTS", entry, sid,
        storage, sid, owner, switch, p2a, coverage="known_contract",
    )


def _asr_row(method, path):
    if path == "/api/asr/history":
        return _base(
            "bff", method, path, "ASR", "center_asr_history", "shared_asr_results",
            "srv-70：asr_results（SQLite/openGauss，有owner、server_id）；"
            "节点角色按owner+本节点server_id（含空server_id旧行）过滤并按"
            "created DESC,id DESC稳定排序；输入音频不作为结果文件保存",
            "shared_asr_results",
            "普通用户按owner过滤（不可见他人/旧无owner行），管理员看全局；"
            "GET仅Bearer/session，响应Cache-Control private,no-store",
            "不按域目标转发：中心直接查共享asr_results按owner过滤/稳定排序/分页，"
            "节点角色继续按本机server_id定位",
            "partial_center_history_owner_filter",
        )
    if path == "/api/asr/history/batch-delete":
        owner = ("普通用户仅删自己的且属于本节点server_id的行；管理员可删他人/无owner"
                 "但仍按本节点server_id定位；节点身份未知时仅限空server_id旧行；"
                 "body/header apikey身份一致")
        storage = ("srv-70：asr_results（SQLite/openGauss，有owner、server_id）；"
                   "按owner+本节点server_id（含空server_id旧行）定位")
        switch = "节点按本机server_id定位并禁止跨节点盲删；换节点不能定位原记录"
    elif path == "/api/asr/history/clear":
        owner = ("仅管理员；按本节点server_id（含空server_id旧行）清空，不误删他节点行；"
                 "节点身份未知时只清空server_id旧行")
        storage = ("中心共享asr_results（SQLite/openGauss，有owner、server_id）；"
                   "节点按本节点server_id（含空server_id旧行）定位")
        switch = "不按域目标转发：只在接收节点按本节点范围清空，不得当作全集群清空"
    elif path in {"/api/asr/models", "/api/asr/preload"}:
        owner = "模型只读或管理员预热；无业务owner；带placement头明确拒绝"
        storage = "srv-70：ASR网关worker/模型进程状态；无业务结果"
        switch = "只反映或操作srv-70；切换不会迁移原节点worker状态"
    else:
        owner = "写入asr_results时owner=_request_identity、server_id来自placement/本节点身份；网关同步任务无独立owner"
        storage = ASR_STORAGE
        switch = "同步响应不建job映射/无结果回查；历史按执行节点记录server_id"
    if path in ("/api/asr/history/batch-delete", "/api/asr/history/clear"):
        return _base("bff", method, path, "ASR", "center_asr_history",
                     "shared_asr_results", storage, "shared_asr_results",
                     owner, switch, "partial_center_history_owner_filter")
    return _base("bff", method, path, "ASR", "center_domain_url_fallback",
                 "srv-70", storage, "srv-70", owner, switch, "pending_origin")


def _vid_internal_row(method, path):
    storage = (
        "接收节点VIDEO_DIR中的MP4与sidecar；由中心管理员接口按显式sid调用"
        if path == "/api/internal/video/file/{filename}" else
        "接收节点_VIDEO_JOBS/VIDEO_DIR；由中心管理员聚合接口按显式sid调用"
    )
    switch = (
        "不受domain_targets影响；必须由中心按视频原执行sid调用，源节点不可达则失败"
        if path == "/api/internal/video/file/{filename}" else
        "不受domain_targets影响；中心必须按目标sid调用，失败不得换另一节点执行相同删除/清空"
    )
    return _base(
        "bff", method, path, "VID", "node_internal", "node_local", storage,
        "node_local", "仅节点/管理员内部调用；无普通owner语义，由上层管理员接口鉴权",
        switch, "partial_admin_aggregate_only",
    )


def _vid_admin_row(method, path):
    if path == "/api/servers/videos":
        return _base(
            "bff", method, path, "VID", "center_vid_aggregate", "all_vid_nodes",
            "中心遍历本机及启用VID的节点；各节点VIDEO_DIR与sidecar仍各自保存",
            "per_video_server_id_or_implicit_local", "仅管理员；远端视频补server_id，本机视频为implicit local，非普通owner聚合",
            "不受domain_targets影响；远端逐项按server_id回源，本机按implicit local处理，节点失败保留错误，不得换节点冒名返回",
            "partial_admin_aggregate_only",
        )
    if path == "/api/servers/videos/clear":
        return _base(
            "bff", method, path, "VID", "center_vid_aggregate", "all_vid_nodes",
            "中心遍历本机及所有启用VID的节点并清空各自VIDEO_DIR；逐节点记录错误",
            "all_vid_nodes", "仅管理员；遍历所有启用VID的节点清空，非单视频owner操作",
            "不受domain_targets影响；遍历启用VID节点清空，源节点失败保留错误，禁止换节点重试",
            "partial_admin_aggregate_only",
        )
    if path == "/api/servers/videos/batch-delete":
        sid, origin = "item_server_id", "item_server_id"
        storage = "中心按items[].server_id逐节点调用内部删除；文件仍在各原节点VIDEO_DIR"
    else:
        sid, origin = "path_sid", "path_sid"
        storage = "path_sid指定节点VIDEO_DIR中的MP4/sidecar；中心仅代理或触发内部删除"
    return _base(
        "bff", method, path, "VID", "center_vid_aggregate", sid, storage, origin,
        "仅管理员；按显式server_id定位，非通用owner索引",
        "不受domain_targets影响；按每项server_id回源，源节点失败保留错误，禁止换节点重试",
        "partial_admin_aggregate_only",
    )


def _center_storage_owner(path):
    if path in {"/api/cluster/agent/ca.crt", "/api/cluster/agent/root-ca.crt",
                "/api/cluster/agent/release.pub"}:
        return ("中心公开CA/发布公钥文件；无私钥或业务结果",
                "公开只读下载；无需管理员或Agent token")
    if path == "/api/cluster/agent/{name}":
        return ("中心Agent发布文件：install.sh公开，agent.py等其它文件受Agent token保护",
                "按name分派：install.sh公开只读，agent.py等其它文件需Agent token；见known_contract install.sh行")
    if path.startswith(("/api/admin/", "/api/projects")):
        return (
            "中心DB users/api_keys/audit/presets/projects/assets（生产openGauss）；"
            "项目图片引用另由/image/*回退srv-70",
            "中心会话/Key或管理员；项目资产无跨节点对象定位",
        )
    if path.startswith("/api/cluster/"):
        return (
            "中心settings.json、cluster_* SQLite/openGauss、发布/证书文件与内存任务；"
            "节点状态经Agent/心跳汇总",
            "管理员或节点X-Agent-Token；属控制面，无业务对象owner",
        )
    if path.startswith("/api/servers"):
        return "中心settings.json与Agent状态缓存；目标节点配置仍保存在节点本机", "管理员；显式sid控制面"
    if path.startswith(("/api/power", "/api/docker", "/api/services/", "/api/stress36")):
        return "当前BFF主机的GPU/Docker/服务/压测进程与日志；无业务结果", "管理员；本机控制面"
    if path == "/api/settings":
        return "当前BFF的settings.json；敏感配置不公开展示", "管理员；本机配置"
    if path in {"/api/docs", "/api/tls/cert"}:
        return "中心仓库文档或TLS公钥文件；无私钥/业务结果", "公开只读或页面会话；无业务owner"
    if path in {"/", "/callback", "/logout", "/api/whoami"}:
        return "中心index.html、SSO会话与users表；无域业务结果", "网页会话/SSO身份；无业务对象owner"
    if path == "/api/version":
        return "中心进程APP_VERSION/APP_BUILD；无持久业务数据", "公开只读；无业务owner"
    return "中心本地settings.json/SQLite/openGauss/内存或目标节点控制面；按接口而定", "管理员/会话/节点令牌按接口；无业务对象owner"


def _center_local_row(method, path, entry="center_local", domain="CENTER",
                      sid="local", origin="local"):
    storage, owner = _center_storage_owner(path)
    return _base(
        "bff", method, path, domain, entry, sid, storage, origin, owner,
        "不适用：中心本地或显式sid控制面，不按域目标切换", "not_applicable",
    )


def _agent_install_contract_row():
    return _base(
        "bff", "GET", "/api/cluster/agent/install.sh", "CENTER", "center_local",
        "local", "中心公开install.sh；不含秘密，依靠命令中的SHA-256校验", "local",
        "公开只读下载；无需管理员或Agent token",
        "不适用：中心公开只读安装脚本，不经域目标转发", "not_applicable",
        coverage="known_contract",
    )


def _node_local_row(method, path, domain):
    storage = "接收节点settings.json/模型与worker进程状态；无中心业务结果"
    return _base(
        "bff", method, path, domain, "node_internal", "node_local", storage,
        "node_local", "节点X-Node-Token或管理员；无业务owner",
        "不受domain_targets影响；只在接收请求的同一节点执行，禁止换机代替回调",
        "not_applicable",
    )


def _multi_fallback_row(method, path):
    return _base(
        "bff", method, path, "MULTI", "center_domain_url_fallback", "srv-70",
        "srv-70：当前节点IMG/TTS等进程与队列快照；不是跨节点聚合", "srv-70",
        "只读观测；无业务owner",
        "仅srv-70单点快照，不是集群聚合；切fallback不会保留原节点视图",
        "pending_origin",
    )


OBJECTS_STORAGE = (
    "中心DB cluster_objects表（SQLite/openGauss）：object_id主键与"
    "(server_id,domain,kind,local_id)唯一映射、local_path/owner/status；"
    "只存索引不存节点文件内容"
)
NODE_TOKEN_ONLY = (
    "仅节点X-Agent-Token（令牌映射server_id，忽略请求体自报；"
    "管理员会话/令牌不可替代）"
)
OBJECT_VIEWER_OWNER = (
    "显式API Key（query apikey或Bearer，冲突400、无效401不回退）或登录会话；"
    "管理员Key/会话/X-Admin-Token可见全部，普通用户仅按owner过滤，"
    "旧无owner行仅管理员；匿名401"
)


def _cluster_object_row(method, path):
    if path in {"/api/cluster/objects", "/api/objects"}:
        return _base(
            "bff", method, path, "CENTER", "center_local", "local",
            OBJECTS_STORAGE,
            "per_object_server_id",
            OBJECT_VIEWER_OWNER,
            "不适用：只读中心对象索引，不按域目标转发；对象记录带server_id，"
            "后续内容读取须按原节点回源，源不可达不得换节点假查",
            "pending_origin",
        )
    if path in {"/api/cluster/objects/{object_id}", "/api/objects/{object_id}"}:
        if method == "GET":
            return _base(
                "bff", method, path, "CENTER", "center_local", "local",
                OBJECTS_STORAGE, "object_server_id", OBJECT_VIEWER_OWNER,
                "不适用：按全局object_id只读中心对象索引，不按域目标转发；"
                "返回元数据与命名空间URL，后续内容/删除须按object.server_id回源原节点，"
                "源不可达失败，禁止换机假查",
                "pending_origin",
            )
        return _base(
            "bff", method, path, "CENTER", "center_local", "local",
            "中心DB cluster_objects表（SQLite/openGauss）索引；原节点文件/内容不在中心",
            "object_server_id",
            OBJECT_VIEWER_OWNER + "；越权403，错节点/不存在404",
            "不受域目标影响：先按对象server_id回源原节点、再次鉴权并确认删除成功后才删中心索引；"
            "非IMG/VID或未支持kind固定503 fail-closed且保留索引，原节点404视为已删，"
            "原节点故障502保留索引，禁止只删索引或换节点重试",
            "pending_origin",
        )
    if path in {"/api/cluster/objects/{object_id}/content",
                "/api/objects/{object_id}/content"}:
        return _base(
            "bff", method, path, "CENTER", "center_local", "local",
            OBJECTS_STORAGE + "；按对象定位的原节点文件内容由server_id回源读取",
            "object_server_id", OBJECT_VIEWER_OWNER,
            "不适用：仅IMG/VID的image/thumbnail/job/task/video按object.server_id回源"
            "原节点内部对象接口；本机server_id=local直接读取；原节点404透传、"
            "不可达502，不换节点假查；非IMG/VID/未支持kind 404",
            "pending_origin",
        )
    if path in {"/api/cluster/objects/batch-delete",
                "/api/objects/batch-delete"}:
        return _base(
            "bff", method, path, "CENTER", "center_local", "local",
            OBJECTS_STORAGE + "；批量项分散在不同原节点，内容/文件仍在原节点",
            "per_object_server_id", OBJECT_VIEWER_OWNER + "；逐ID owner过滤，越权/不存在计failed",
            "不适用：逐object_id按object.server_id回源原节点删除并确认后才删各自索引；"
            "非IMG/VID fail-closed 503、原节点故障保留索引并计failed，禁止只删索引或换节点重试",
            "pending_origin",
        )
    if path in ("/api/cluster/objects/register-legacy/renew",
                "/api/cluster/objects/register-legacy/revoke"):
        action = "续期" if path.endswith("/renew") else "终态清理"
        return _base(
            "bff", method, path, "CENTER", "center_local", "local",
            "中心DB cluster_legacy_grants表（token_hash/server_id/domain/"
            "owner/scope/expires_at/not_after，不存grant明文）；"
            + ("仅允许在有效期内延长至有界not_after绝对上限，过期不可复活"
               if path.endswith("/renew") else "按token_hash删除终态任务grant"),
            "token_server_id",
            NODE_TOKEN_ONLY + "且必须持有原grant token（token_hash匹配）；"
            "严格校验server/domain/owner/scope，仅IMG/img_results",
            "不适用：节点凭令牌+原grant token向中心" + action +
            "，不按域目标转发；错节点/错owner/错域/过期fail-closed 403",
            "not_applicable",
        )
    if path == "/api/cluster/objects/register":
        return _base(
            "bff", method, path, "CENTER", "center_local", "local",
            "中心DB cluster_objects表（写入全局object_id与本地四元组映射）；"
            "校验依赖中心进程placement（内存_placements，0.40.13 起不再持久化"
            "cluster_placement_attempts）与cluster_leases表/内存租约",
            "token_server_id",
            NODE_TOKEN_ONLY + "；owner/domain由DOMAIN_OWNED placement推导，请求体不可指定",
            "不适用：节点凭令牌向中心注册对象索引，不按域目标转发；"
            "server_id由令牌且必须与placement归属一致，无效placement/错节点fail-closed",
            "not_applicable",
        )
    return _base(
        "bff", method, path, "CENTER", "center_local", "local",
        "中心DB cluster_objects表（SQLite/openGauss，按全局object_id更新"
        "status/local_path/updated_at）；不依赖placement",
        "object_server_id",
        NODE_TOKEN_ONLY + "；仅可更新server_id匹配的对象，不能改owner/server_id/domain",
        "不适用：只按全局object_id更新中心索引，不按域目标转发；"
        "token server_id与对象不匹配返回404且不变更，禁止跨节点改状态",
        "not_applicable",
    )


def _obj_internal_row(method, path):
    if path == "/api/internal/objects/delete":
        storage = (
            "节点OUTPUT_DIR/THUMB_DIR/jobs/_jobs/VIDEO_DIR/_VIDEO_JOBS；"
            "按(domain,kind,local_id)删除本机IMG/VID对象及关联文件/缩略图/任务"
        )
        switch = (
            "不受domain_targets影响；仅由中心按对象原server_id回源调用，"
            "运行中视频任务409、不存在404，失败不得换节点重试"
        )
    else:
        storage = (
            "节点OUTPUT_DIR/THUMB_DIR/jobs/_jobs/VIDEO_DIR/_VIDEO_JOBS；"
            "按(domain,kind,local_id)读取本机IMG/VID元素（图片/缩略图/job/任务/视频）"
        )
        switch = (
            "不受domain_targets影响；仅由中心按对象原server_id回源调用，"
            "源节点不可达失败，禁止换节点假查"
        )
    return _base(
        "bff", method, path, "MULTI", "node_internal", "node_local", storage,
        "node_local",
        "仅节点X-Node-Token（中心/单机管理员）内部调用；无普通owner语义，"
        "owner由上层对象索引与回源定位保证",
        switch, "partial_admin_aggregate_only",
    )


def _cluster_adopt_row(method, path):
    return _base(
        "bff", method, path, "CENTER", "center_local", "local",
        "中心进程placement状态（内存_placements；0.40.13 起不再写"
        "cluster_placement_attempts 防重放历史表）及cluster_leases表/内存租约；"
        "不写节点业务结果",
        "local",
        NODE_TOKEN_ONLY,
        "不适用：中心本地放置/租约兑换，不按域目标转发；adopt幂等，"
        "过期/撤销410、形状不符400、错节点/owner404、租约存储故障503",
        "not_applicable",
    )


_CENTER_HISTORY_PATHS = {
    "/api/history", "/api/history/batch-delete", "/api/history/{job_id}",
    "/api/jobs/{job_id}", "/image/{filename}", "/thumb/{filename}",
}


def _center_history_row(method, path):
    if path in ("/image/{filename}", "/thumb/{filename}"):
        storage = ("中心DB cluster_objects按(domain=IMG,kind=image/thumbnail)"
                   "定位原节点文件；文件仍在原执行节点OUTPUT_DIR/THUMB_DIR")
        owner = ("登录会话/API Key；普通用户仅自己对象，管理员可见全局含旧无owner；"
                 "匿名401")
        switch = ("不按域目标转发：按对象server_id经Agent回源原节点内部对象接口，"
                  "源不可达失败，禁止换节点假查；旧无owner文件仅管理员可见")
    else:
        storage = ("中心DB cluster_objects（domain=IMG,kind=job）共享元数据；"
                   "旧jobs表首次访问幂等回填owner=NULL（仅管理员），原节点保留结果内容")
        owner = ("登录会话/API Key；普通用户按owner过滤，管理员看全局含旧无owner；"
                 "匿名401；删除再次鉴权")
        switch = ("不按域目标转发：列表查共享元数据统一owner过滤/排序/分页，"
                  "详情/删除按对象server_id先回源原节点并再次鉴权后确认，再删索引；"
                  "源不可达不换机假查/不换机重放")
    return _base("bff", method, path, "IMG", "center_history",
                 "per_object_server_id", storage, "per_object_server_id",
                 owner, switch, "partial_center_history_owner_filter")


def _ocr_center_namespace_row(route):
    domain = route["domain"]
    port = route["target_port"]
    prefix = "/ocr/mineru" if domain == "OCR" else "/paddleocr"
    kind = route["kind"]
    obj_kind = route["object_kind"]
    return _base(
        "bff", route["method"], route["path"], domain,
        "center_namespace_placement", "per_placement_candidate",
        (f"中心命名空间 {prefix}* 剥前缀回源节点{domain}网关:{port}"
         f"（kind={kind},object_kind={obj_kind},model={route['model']},"
         "target_port=" + str(port) + "）；中心预分配不可变租约组并注入8个受信头；"
         "task/结果对象经cluster_objects定位"),
        "per_object_server_id_or_placement_server",
        ("SSO会话或API Key（匿名401，误分类/未确认路径404）；客户端X-Aster-*"
         "头一律剥离，中心只从placement记录注入 placement/request/attempt+5个"
         "形状头；owner由placement推导，读取/删除按owner与原节点再鉴权；旧无owner"
         "仅管理员"),
        ("中心放置器按(domain,model)自动候选并预分配不可变组，不读domain_targets/"
         "不回退DOMAIN_URL；已发送失败/超时不换机重放；对象读写按对象server_id硬约束"
         "回源并重写local_id，任务列表按owner聚合；外部引擎/adopt未验收前不得宣称已上线"),
        "pending_external_contract", coverage="known_contract",
    )


def make_bff_row(method, path, domain_rules):
    if path in _CENTER_HISTORY_PATHS:
        return _center_history_row(method, path)
    if path.startswith("/api/cluster/objects") \
            or path.startswith("/api/objects/"):
        return _cluster_object_row(method, path)
    if path == "/api/objects":
        return _cluster_object_row(method, path)
    if path == "/api/cluster/lease/adopt":
        return _cluster_adopt_row(method, path)
    if path.startswith("/api/internal/video/"):
        return _vid_internal_row(method, path)
    if path.startswith("/api/internal/objects/"):
        return _obj_internal_row(method, path)
    if path == "/api/servers/videos" or path.startswith("/api/servers/videos/") \
            or (path.startswith("/api/servers/{sid}/video/")):
        return _vid_admin_row(method, path)
    if path in ("/api/asr/history", "/api/asr/history/batch-delete",
                "/api/asr/history/clear"):
        return _asr_row(method, path)
    if path == "/api/internal/tts/voice-probe":
        return _node_local_row(method, path, "TTS")
    if path in {"/api/config/status", "/api/internal/preload",
                "/api/internal/gpu/prepare"}:
        return _node_local_row(method, path, "MULTI")
    if path == "/api/internal/image/release":
        return _node_local_row(method, path, "IMG")
    if path == "/api/image/release":
        r = _node_local_row(method, path, "IMG")
        r["entry"] = "node_local"
        return r
    if path == "/api/launch":
        return _base(
            "bff", method, path, "IMG", "center_local", "local",
            "当前BFF主机图像模型预热线程与驻留状态；无业务结果", "local",
            "center/standalone匿名可调用；函数不接收Request且无鉴权（仅记录现状）",
            "不适用：center/standalone本地匿名预热，不经域目标转发；node角色另受_node_gate限制",
            "not_applicable",
        )
    if path in {"/api/status", "/api/status/detail", "/api/queue", "/api/gpu"}:
        return _multi_fallback_row(method, path)
    if path in {"/v1/models", "/api/models", "/api/models/preload", "/v1/jobs/{jid}"}:
        return _img_row(method, path)
    domain = _path_domain(path, domain_rules)
    if domain == "IMG":
        return _img_row(method, path)
    if domain == "VID":
        return _vid_row(method, path)
    if domain == "TTS":
        return _tts_row(method, path)
    if domain == "ASR":
        return _asr_row(method, path)
    if path == "/api/servers":
        sid = "all_configured_nodes" if method == "GET" else "local"
        origin = sid
        return _center_local_row(method, path, sid=sid, origin=origin)
    if path.startswith("/api/servers/{sid}/preload"):
        return _center_local_row(method, path, entry="center_explicit_sid",
                                 domain="MULTI", sid="path_sid", origin="path_sid")
    if path.startswith("/api/servers/{sid}/availability"):
        return _center_local_row(method, path, entry="center_explicit_sid",
                                 domain="ASR", sid="path_sid", origin="path_sid")
    if path.startswith("/api/servers/{sid}"):
        return _center_local_row(method, path, entry="center_explicit_sid",
                                 sid="path_sid", origin="path_sid")
    return _center_local_row(method, path)


def make_tts_gateway_row(method, path):
    admin_paths = {"/api/drain", "/api/load", "/api/unload", "/api/train", "/api/unblock"}
    lora_path = path.startswith("/api/lora")
    object_path = path.startswith(("/api/tts/jobs", "/api/voices", "/api/speak")) or lora_path
    sid = "node_local"
    if path == "/api/tts/jobs":
        storage = "当前节点：网关tts_jobs.db（无owner/server_id）"
        owner = "有效API Key/网关服务Key；任务记录无owner过滤"
        p2a = "not_applicable"
    elif path.startswith("/api/voices"):
        storage = "当前节点：tts_multi VOICES_DIR音色音频与元数据（组作用域）"
        owner = "有效API Key/网关服务Key；音色按组作用域/调用方定位"
        p2a = "implemented"
    elif lora_path:
        storage = "当前节点：LORA_ROOT适配器文件及owner/visibility元数据（无server_id）"
        if method == "GET":
            owner = "有效API Key/网关服务Key；按adapter owner/visibility过滤"
        else:
            owner = "仅X-Lora-Key匹配LORA_WRITE_KEY的服务写身份；普通API/admin Key不能替代"
        p2a = "implemented"
    elif path == "/api/speak":
        storage = "当前节点：同步WAV响应、worker进程与tts_jobs.db；Qwen回调BFF另落tts_audio（owner/server_id）"
        owner = "有效API Key/网关服务Key；同步任务与tts_jobs无owner；placement 组作用域"
        p2a = "implemented"
    else:
        storage = "当前节点：tts_multi进程、queue_sched、worker池与驻留状态（placement 组作用域）"
        if path in admin_paths:
            owner = "网关服务Key或admin API Key；普通用户Key返回403"
        elif path == "/health":
            owner = "公开健康只读；无业务对象owner"
        else:
            owner = "有效API Key/网关服务Key；只读无业务对象owner"
        p2a = "not_applicable"
    if lora_path:
        switch = "LoRA资产绑定当前节点；按owner/visibility鉴权并回源原节点，缺失/不可达失败，禁止换机重试"
    elif object_path:
        switch = "按中心 placement/adopt 组作用域定向到执行节点网关，跨节点不得重放；任务/音色按原节点回源"
    else:
        switch = "不适用：当前节点网关控制/观测，按组作用域隔离，不经静态域目标切换"
    return _base(
        "tts_gateway", method, path, "TTS", "node_gateway", sid,
        storage, sid, owner, switch, p2a,
    )


def make_asr_gateway_row(method, path):
    transcribe = path in {"/api/transcribe", "/v1/audio/transcriptions"}
    public_read = path in {"/health", "/api/models", "/api/status/detail"}
    if public_read:
        owner = "无需ASR管理Key的只读健康/模型状态；无业务owner"
    elif transcribe:
        owner = "ASR_GATEWAY_KEY配置时要求匹配X-Api-Key，未配置则不鉴权；同步结果owner由BFF写入"
    else:
        owner = "ASR_GATEWAY_KEY配置时要求匹配X-Api-Key，未配置则不鉴权；无业务对象owner"
    return _base(
        "asr_gateway", method, path, "ASR", "node_gateway", "srv-70",
        ("srv-70：同步转写响应与网关内存队列；结果历史由BFF写asr_results，网关无结果DB"
         if transcribe else "srv-70：ASR网关queue_sched、worker池与模型驻留状态；无结果DB"),
        "srv-70", owner,
        ("同步响应无网关结果回查；只能在srv-70执行一次，已发出后失败不得换节点重放"
         if transcribe else "不适用：srv-70同节点网关控制/观测，不经中心域目标切换"),
        "pending_origin" if transcribe else "not_applicable",
    )


OCR_PATHS = (
    ("POST", "/api/upload_with_progress"),
    ("POST", "/api/queue/start"),
    ("POST", "/file_parse"),
    ("GET", "/api/tasks"),
    ("GET", "/api/task/{id}"),
    ("GET", "/api/v1/files/{id}/assets"),
    ("GET", "/asset"),
    ("GET", "/api/version"),
    ("GET", "/api/download_zip"),
    ("GET", "/health"),
)


def make_ocr_row(method, path):
    work = method == "POST"
    if path == "/api/version":
        storage = "srv-d314847b：当前MinerU版本只读状态；无任务结果"
        switch = "不经中心；仅反映srv-d314847b当前MinerU版本，换节点可能得到不同版本，不涉及task/asset回源"
        p2a = "not_applicable"
    elif path == "/health":
        storage = "srv-d314847b：ocr_gateway进程serving/waiting与租约快照；无业务结果"
        switch = "不经中心；仅反映srv-d314847b网关/租约状态，不是任务或结果回源，换节点不代表原节点健康"
        p2a = "not_applicable"
    elif work:
        storage = "srv-d314847b：MinerU上传/任务队列及其结果目录；Aster网关不缓存业务内容"
        switch = "不经中心；任务只能在srv-d314847b执行，改指其它节点不得重放上传；旧task/assets仍须回源原节点"
        p2a = "pending_external_contract"
    else:
        storage = "srv-d314847b：MinerU任务元数据与结果目录；Aster无任务/结果索引"
        switch = "不经中心；改指其它节点会漏任务或404，必须回源srv-d314847b，源不可达则失败"
        p2a = "pending_external_contract"
    return _base(
        "ocr_gateway", method, path, "OCR", "external_direct_71", "srv-d314847b",
        storage, "srv-d314847b", "Aster无owner/业务鉴权；MinerU/08自身身份不进入Aster定位",
        switch, p2a, coverage="known_contract",
    )


def make_paddle_row(method, path):
    health = path == "/health"
    return _base(
        "paddleocr_gateway", method, path, "PADDLEOCR", "external_direct_71",
        "srv-d314847b",
        ("srv-d314847b：网关/控制器健康与serving/waiting；无业务结果" if health
         else "srv-d314847b：PaddleOCR控制器ensure/touch与VL/v6同步响应；网关无任务/结果库"),
        "srv-d314847b", "Aster无owner/业务鉴权；同步调用无持久owner",
        ("不经中心；仅反映srv-d314847b网关/控制器健康，换节点不代表原节点健康，不涉及任务结果回源"
         if health else
         "同步响应无网关结果回查；直连迁址不改变已返回结果，已发出失败禁止多机重放"),
        "not_applicable", coverage="known_contract",
    )


def generate_rows():
    bff_tree = _source_tree("bff")
    domain_rules = _literal_assignment(bff_tree, "_FORWARD_DOMAIN_RULES")
    passthrough_paths = _literal_assignment(bff_tree, "_GW_PASSTHROUGH_PATHS")
    lease_paths = _literal_assignment(bff_tree, "_GW_LEASE_PATHS")
    admin_paths = _literal_assignment(bff_tree, "_GW_ADMIN_PATHS")
    rows = []
    for source in ("bff", "tts_gateway", "asr_gateway"):
        for method, path in fastapi_route_keys(source):
            if source == "bff":
                rows.append(make_bff_row(method, path, domain_rules))
            elif source == "tts_gateway":
                rows.append(make_tts_gateway_row(method, path))
            else:
                rows.append(make_asr_gateway_row(method, path))
    gw_contract_keys = [
        (method, path) for method, path in fastapi_route_keys("tts_gateway")
        if method in {"GET", "POST", "DELETE"}
        and _gw_path_allowed(path.strip("/"), passthrough_paths)
    ]
    rows.extend(make_tts_gw_contract_row(method, path, admin_paths, lease_paths)
                for method, path in gw_contract_keys)
    rows.append(_agent_install_contract_row())
    rows.extend(make_ocr_row(method, path) for method, path in OCR_PATHS)
    rows.extend(make_paddle_row(method, path)
                for method, path in (("POST", "/layout-parsing"),
                                     ("POST", "/ocr"), ("GET", "/health")))
    contract = json.loads(
        (ROOT / "docs" / "contracts" / "ocr-paddleocr-routes.json")
        .read_text(encoding="utf-8"))
    rows.extend(_ocr_center_namespace_row(r) for r in contract["routes"])
    return sorted(rows, key=lambda r: (r["source"], r["path"], r["method"]))


def write_rows(rows, path=None):
    target = Path(path) if path else MATRIX_PATH
    with target.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="从真实路由重建JSONL")
    parser.add_argument("--check", action="store_true", help="校验JSONL且与生成结果一致")
    parser.add_argument("--matrix", type=Path, default=MATRIX_PATH)
    args = parser.parse_args(argv)
    if args.generate:
        rows = generate_rows()
        errors = validate_rows(rows)
        if errors:
            raise SystemExit("\n".join(errors))
        write_rows(rows, args.matrix)
        print(f"已生成{args.matrix}：{len(rows)}行")
        return 0
    rows = load_rows(args.matrix)
    errors = validate_rows(rows)
    if args.check and not errors:
        expected = generate_rows()
        if rows != expected:
            errors.append("JSONL与真实路由/元数据生成结果不一致，请用--generate重建并审查diff")
    if errors:
        for error in errors:
            print(error)
        return 1
    counts = {}
    for r in rows:
        counts[r["source"]] = counts.get(r["source"], 0) + 1
    print(f"矩阵校验通过：{len(rows)}行；" + "，".join(
        f"{k}={v}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
