"""节点 BFF 的 LLM 域适配器。

``llm_domain`` 不导入 ``app``；与节点 BFF 的交互（设置、热退租开关、
中心租约回报、时钟、空闲宽限期、显存阈值、unit 宿主）全部经本类的
方法委托给 ``app`` 里现成的回调，供 ``llm_domain.bind(adapter)`` 使用。
"""

from __future__ import annotations

import importlib
import logging
import os
import time

import llm_domain
import llm_unit
from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

logger = logging.getLogger("imagehub")

# 显存回基线阈值（MB）；可由环境变量 IMAGEHUB_LLM_RELEASE_VRAM_MB 覆盖。
LLM_RELEASE_VRAM_MB = 200


def _app():
    """延迟获取 app 模块，避免 app.py 顶部 import 本模块时循环导入。"""
    return importlib.import_module("app")


class _LlmAdapter:
    """llm_domain 的节点适配器。"""

    def settings(self):
        return _app()._settings

    def warm_enabled(self):
        return bool(_app()._gpu_warm_release_effective())

    def release_lease(self, lease_id, epoch):
        """向中心释放 LLM 租约；404 视为已释放，其余错误返回 False。"""
        try:
            _app()._center_release_lease_with_retry(
                str(lease_id), int(epoch), "LLM")
            return True
        except Exception as exc:
            code = getattr(exc, "code", None)
            if code is None:
                code = getattr(exc, "status_code", None)
            if code == 404:
                return True
            logger.warning("LLM 租约释放失败 %s:%s: %s", lease_id, epoch,
                           str(exc)[:160])
            return False

    def lease_post(self, path, body, timeout=30.0):
        """中心租约接口回调（adopt/renew 等）；异常原样抛出供域内分类。"""
        return _app()._center_lease_post(path, body, timeout)

    def now(self):
        return time.monotonic()

    def group_idle_grace_s(self):
        return float(_app()._GROUP_IDLE_RELEASE_S)

    def vram_release_mb(self):
        raw = os.environ.get("IMAGEHUB_LLM_RELEASE_VRAM_MB", "")
        text = str(raw).strip()
        if not text:
            return LLM_RELEASE_VRAM_MB
        try:
            value = int(text)
        except (TypeError, ValueError):
            return LLM_RELEASE_VRAM_MB
        return value if value >= 0 else LLM_RELEASE_VRAM_MB

    @property
    def unit_host(self):
        import llm_unit
        return llm_unit.UnitHost()


# ==================== 节点内部路由与 LLM 兜底转发 ====================

router = APIRouter()


def _internal_guard(request):
    app_mod = _app()
    app_mod._internal_node_auth(request)
    app_mod._require_local(request)


@router.get("/api/internal/llm/units")
def api_internal_llm_units(request: Request):
    """节点内部：LLM 域 unit 文件候选（C6）。"""
    _internal_guard(request)
    return {"ok": True, "units": llm_domain.unit_files()}


@router.get("/api/internal/llm/status")
def api_internal_llm_status(request: Request):
    """节点内部：LLM 域状态快照（C6）。"""
    _internal_guard(request)
    return {"ok": True, **llm_domain.status()}


@router.post("/api/internal/llm/unit-models")
async def api_internal_llm_unit_models(request: Request):
    """节点内部：读取指定端口 unit 的 /v1/models 供中心“自动获取别名”。"""
    _internal_guard(request)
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
    if not isinstance(apikey, str) or len(apikey) > 512 or any(
            not (0x21 <= ord(ch) <= 0x7e) for ch in apikey.strip()):
        return JSONResponse({"ok": False, "models": [],
                             "error": "apikey 非法"}, status_code=400)
    host = llm_domain._host()
    models = await run_in_threadpool(
        llm_unit.fetch_served_models, host, port,
        apikey=apikey.strip(), timeout=5.0)
    if models is None:
        return {"ok": False, "models": [],
                "error": "读取 unit /v1/models 失败（unit 未运行/未监听 127.0.0.1 或鉴权失败）"}
    return {"ok": True, "models": models}


async def api_llm_passthrough(path: str, request: Request):
    """LLM 原样转发处理（不注册为通配路由，避免吞掉既有 405/改变 404）。

    node 角色由 ``_node_gate`` 把 is_llm_request 为真的请求交给这里；
    非 node 角色由 404 异常处理器在 is_llm_request 为真时兜底。为假时返回
    不带 pre-admit 头的普通 404（不处理）。
    """
    if not llm_domain.is_llm_request(request):
        return JSONResponse({"detail": "Not Found"}, status_code=404)
    return await llm_domain.proxy(request)
