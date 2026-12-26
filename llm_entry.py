"""LLM 域中心入口（8444/8089 专用端口）。

nginx 在 LLM 入口上设置 ``X-Aster-Entry: llm``。只在中心角色且头的值严格等于
``llm`` 时生效；生效后任何路径都按 LLM 域处理：鉴权、拒绝名单、从请求体取
``model``、经中心放置器选节点并原样转发到节点 BFF 的 5569；不解析请求体与
响应体格式。另提供管理员读取节点可登记 systemd unit 清单的中心路由。

入口请求的准入、请求体暂存、放置与流式响应全部复用 app.py 现有转发链路，
本模块只提供入口判定、拒绝名单、模型提取、本地响应和路由分类。
"""
from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

import llm_schema

logger = logging.getLogger("llm_entry")

ENTRY_HEADER = "x-aster-entry"
ENTRY_VALUE = "llm"
DOMAIN = llm_schema.DOMAIN
ALLOWED_METHODS = ("GET", "POST")
METHOD_NOT_ALLOWED_DETAIL = "LLM 入口只支持 GET 和 POST"
_UNITS_TIMEOUT_S = 8
_UNITS_MAX_BYTES = 1024 * 1024


def _app():
    # 延迟导入，避免 app.py 顶层 import llm_entry 时循环导入
    import app as imagehub
    return imagehub


def _header_values(request, name):
    headers = getattr(request, "headers", None)
    if headers is None:
        return []
    values = []
    try:
        for key, value in headers.items():
            if str(key).lower() == name:
                values.append(str(value))
    except Exception:
        return []
    return values


def is_entry(request):
    """仅 center 角色且入口头值严格等于 ``llm`` 时为真。"""
    if request is None:
        return False
    values = _header_values(request, ENTRY_HEADER)
    if len(values) != 1 or values[0] != ENTRY_VALUE:
        return False
    try:
        return str(getattr(_app(), "APP_ROLE", "") or "") == "center"
    except Exception:
        return False


def path_denied(path):
    """拒绝名单：按路径精确匹配（不含查询串）。"""
    return llm_schema.path_denied(path)


def model_from_scan(body_scan):
    """从请求体扫描结果取顶层 ``model``（多次出现取最后一次）；没有给空串。"""
    if not isinstance(body_scan, dict) or body_scan.get("ok") is not True:
        return ""
    occ = body_scan.get("occ")
    if not isinstance(occ, dict):
        return ""
    vals = occ.get("model")
    if not isinstance(vals, list) or not vals:
        return ""
    last = vals[-1]
    if not isinstance(last, str):
        return ""
    return last.strip()


def _configured_model_map():
    """所有服务器 LLM 域启用模型的可调用 id（正式名+别名）-> 正式名。"""
    try:
        servers = _app()._servers_cfg()
    except Exception:
        servers = []
    return llm_schema.configured_model_map(servers)


def _configured_models():
    """所有服务器 LLM 域里启用的模型名与别名（去重排序）。"""
    return sorted(_configured_model_map().keys())


def configured_models():
    """所有服务器 LLM 域里启用的可调用模型 id 集合（含别名）。"""
    return set(_configured_models())


def resolve_model(name):
    """把入口请求的 model（正式名或别名）解析为正式模型名；未知返回 None。"""
    key = str(name or "").strip()
    if not key:
        return None
    return _configured_model_map().get(key)


def _request_path(request):
    try:
        scope = request.scope
        path = scope.get("path") if isinstance(scope, dict) else None
    except Exception:
        path = None
    if isinstance(path, str) and path:
        return path
    try:
        return str(request.url.path or "")
    except Exception:
        return ""


def handle_local(request):
    """入口无需放置的本地响应：GET …/models、GET /health；其余返回 None。"""
    if not is_entry(request):
        return None
    method = str(getattr(request, "method", "") or "").upper()
    if method != "GET":
        return None
    path = _request_path(request)
    if path == "/health":
        return JSONResponse({"ok": True}, status_code=200)
    if path == "/models" or path.endswith("/models"):
        return JSONResponse({
            "object": "list",
            "data": [{"id": m} for m in _configured_models()],
        }, status_code=200)
    return None


def _request_error(detail, reason):
    imagehub = _app()
    return imagehub._ForwardRouteError(400, detail, reason=reason)


def entry_model(body_scan):
    """从请求体扫描结果取 LLM 入口的 ``model``；失败抛 ``_ForwardRouteError(400)``。

    要求请求体是 JSON 对象且顶层带非空 ``model``；空请求体、非 JSON、JSON 非
    对象、读取/扫描失败都按 400 失败关闭，不进入放置。
    """
    if not isinstance(body_scan, dict):
        raise _request_error("LLM 入口请求体读取失败", "body_scan_failed")
    if body_scan.get("ok") is not True:
        err = str(body_scan.get("error") or "")
        if err in ("body_scan_timeout", "body_scan_failed", "spool_error",
                   "body_scan_stopped"):
            raise _request_error("LLM 入口请求体读取失败", "body_scan_failed")
        raise _request_error("LLM 入口请求体必须为 JSON", "non_json")
    fmt = body_scan.get("format")
    if fmt == "empty":
        raise _request_error("LLM 入口请求缺少 model", "missing_model")
    if fmt != "json":
        raise _request_error("LLM 入口请求体必须为 JSON", "non_json")
    if body_scan.get("root_object") is not True:
        raise _request_error("LLM 入口请求体必须为 JSON 对象", "non_json")
    model = model_from_scan(body_scan)
    if not model:
        raise _request_error("LLM 入口请求缺少 model", "missing_model")
    return model


def route_classify(method, path):
    """LLM 入口路由分类：拒绝名单 404、非 GET/POST 405，其余按 LLM 放置。"""
    if path_denied(path):
        return {"mode": "response", "response": JSONResponse(
            {"error": "not found", "reason": "path_denied"},
            status_code=404)}
    if str(method or "").upper() not in ALLOWED_METHODS:
        return {"mode": "response", "response": JSONResponse(
            {"detail": METHOD_NOT_ALLOWED_DETAIL}, status_code=405)}
    return {"mode": "placement", "domain": DOMAIN}


# ---------------- 中心管理员：节点 LLM unit 清单 ----------------

router = APIRouter()


def _node_units(sid):
    """经 Agent 代理读取节点 GET /api/internal/llm/units；返回 (data, error)。"""
    imagehub = _app()
    try:
        base, token = imagehub._forward_target_base(sid, 5569)
    except imagehub._ForwardRouteError as exc:
        return None, str(exc.detail or "节点不可用")
    except Exception:
        return None, "节点不可用"
    headers = imagehub._forward_signed_headers(
        {"Accept": "application/json"}, {}, token)
    rq = urllib.request.Request(
        base + "/api/internal/llm/units", headers=headers, method="GET")
    try:
        with imagehub._AGENT_OPENER.open(rq, timeout=_UNITS_TIMEOUT_S) as r:
            status = int(getattr(r, "status", 200) or 200)
            raw = r.read(_UNITS_MAX_BYTES)
    except urllib.error.HTTPError as exc:
        try:
            exc.close()
        except Exception:
            pass
        return None, f"节点 LLM 单元清单接口返回 HTTP {exc.code}"
    except Exception:
        return None, "节点不可达"
    if status != 200:
        return None, f"节点 LLM 单元清单接口返回 HTTP {status}"
    try:
        data = json.loads((raw or b"").decode("utf-8"))
    except Exception:
        return None, "节点 LLM 单元清单响应不是合法 JSON"
    if not isinstance(data, dict) or data.get("ok") is not True:
        err = ""
        if isinstance(data, dict) and isinstance(data.get("error"), str):
            err = data["error"].strip()[:200]
        return None, err or "节点 LLM 单元清单响应异常"
    units = data.get("units")
    if not isinstance(units, list):
        return None, "节点 LLM 单元清单响应缺少 units"
    for item in units:
        if (not isinstance(item, dict)
                or not isinstance(item.get("name"), str) or not item["name"]
                or not isinstance(item.get("state"), str)):
            return None, "节点 LLM 单元清单条目形状非法"
    return data, ""


def _node_unit_models(sid, port, apikey=""):
    """经 Agent 代理 POST 节点 /api/internal/llm/unit-models；返回 (data, error)。"""
    imagehub = _app()
    try:
        base, token = imagehub._forward_target_base(sid, 5569)
    except imagehub._ForwardRouteError as exc:
        return None, str(exc.detail or "节点不可用")
    except Exception:
        return None, "节点不可用"
    payload = json.dumps({"port": int(port), "apikey": str(apikey or "")}
                         ).encode("utf-8")
    headers = imagehub._forward_signed_headers(
        {"Accept": "application/json",
         "Content-Type": "application/json"}, {}, token)
    rq = urllib.request.Request(
        base + "/api/internal/llm/unit-models", data=payload,
        headers=headers, method="POST")
    try:
        with imagehub._AGENT_OPENER.open(rq, timeout=_UNITS_TIMEOUT_S) as r:
            status = int(getattr(r, "status", 200) or 200)
            raw = r.read(_UNITS_MAX_BYTES)
    except urllib.error.HTTPError as exc:
        try:
            exc.close()
        except Exception:
            pass
        return None, f"节点 unit 模型接口返回 HTTP {exc.code}"
    except Exception:
        return None, "节点不可达"
    if status != 200:
        return None, f"节点 unit 模型接口返回 HTTP {status}"
    try:
        data = json.loads((raw or b"").decode("utf-8"))
    except Exception:
        return None, "节点 unit 模型接口响应不是合法 JSON"
    if not isinstance(data, dict) or data.get("ok") is not True:
        err = ""
        if isinstance(data, dict) and isinstance(data.get("error"), str):
            err = data["error"].strip()[:200]
        return None, err or "节点 unit 模型接口响应异常"
    models = data.get("models")
    if not isinstance(models, list) or not all(
            isinstance(m, str) for m in models):
        return None, "节点 unit 模型接口响应缺少 models"
    return {"ok": True, "models": models}, ""


@router.post("/api/servers/{sid}/llm/unit-models")
async def api_server_llm_unit_models(sid: str, request: Request):
    """管理员：自动获取节点某 unit 的 /v1/models 模型/别名列表。"""
    _app()._require_admin(request)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "models": [],
                             "error": "请求体需为 JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "models": [],
                             "error": "请求体需为 JSON 对象"}, status_code=400)
    port = body.get("port")
    apikey = body.get("apikey") or ""
    if (isinstance(port, bool) or not isinstance(port, int)
            or not 1 <= port <= 65535):
        return JSONResponse({"ok": False, "models": [],
                             "error": "port 需为 1~65535 的整数"},
                            status_code=400)
    if not isinstance(apikey, str) or len(apikey) > 512:
        return JSONResponse({"ok": False, "models": [],
                             "error": "apikey 非法"}, status_code=400)
    data, error = await run_in_threadpool(
        _node_unit_models, str(sid or ""), port, apikey.strip())
    if data is None:
        logger.warning("自动获取 LLM unit 模型失败 sid=%s: %s", sid, error)
        return {"ok": False, "models": [], "error": error or "节点不可用"}
    return data


@router.get("/api/servers/{sid}/llm/units")
def api_server_llm_units(sid: str, request: Request):
    """管理员：经 Agent 代理读取节点可登记为 LLM unit 的 systemd 单元。"""
    _app()._require_admin(request)
    data, error = _node_units(str(sid or ""))
    if data is None:
        logger.warning("读取节点 LLM unit 清单失败 sid=%s: %s", sid, error)
        return {"ok": False, "units": [], "error": error or "节点不可用"}
    return data
