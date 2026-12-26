"""OCR/PADDLEOCR 中心命名空间常量、路由表与路径匹配（由 app.py 搬出）。"""
from __future__ import annotations

import re

# ==================== Task10：OCR/PADDLEOCR 命名空间与中心放置路由 ====================
# 机器契约为 docs/contracts/ocr-paddleocr-routes.json；这里是中心实际映射表，
# 测试逐条对齐（路径模式/方法/域/模型/kind/端口/object_kind/upstream_path）。
_OCR_TARGET_PORTS = {"OCR": 5555, "PADDLEOCR": 5562}
_OCR_NAMESPACE_PREFIX = {"OCR": "/ocr/mineru", "PADDLEOCR": "/paddleocr"}
_OCR_PADDLE_ROUTE_TABLE = (
    {"version": 1, "method": "POST", "path": "/ocr/mineru/file_parse",
     "upstream_path": "/file_parse", "domain": "OCR", "model": "mineru",
     "kind": "work", "target_port": 5555, "auth": "sso_or_api_key",
     "object_kind": "task"},
    {"version": 1, "method": "POST",
     "path": "/ocr/mineru/api/upload_with_progress",
     "upstream_path": "/api/upload_with_progress", "domain": "OCR",
     "model": "mineru", "kind": "work", "target_port": 5555,
     "auth": "sso_or_api_key", "object_kind": "upload"},
    {"version": 1, "method": "POST", "path": "/ocr/mineru/api/queue/start",
     "upstream_path": "/api/queue/start", "domain": "OCR",
     "model": "mineru", "kind": "work", "target_port": 5555,
     "auth": "sso_or_api_key", "object_kind": "task"},
    {"version": 1, "method": "GET", "path": "/ocr/mineru/api/tasks",
     "upstream_path": "/api/tasks", "domain": "OCR", "model": "mineru",
     "kind": "aggregate", "target_port": 5555, "auth": "sso_or_api_key",
     "object_kind": "task_collection"},
    {"version": 1, "method": "GET", "path": "/ocr/mineru/api/task/{id}",
     "upstream_path": "/api/task/{id}", "domain": "OCR", "model": "mineru",
     "kind": "read", "target_port": 5555, "auth": "sso_or_api_key",
     "object_kind": "task"},
    {"version": 1, "method": "GET", "path": "/ocr/mineru/api/download_zip",
     "upstream_path": "/api/download_zip", "domain": "OCR",
     "model": "mineru", "kind": "read", "target_port": 5555,
     "auth": "sso_or_api_key", "object_kind": "zip"},
    {"version": 1, "method": "GET",
     "path": "/ocr/mineru/api/v1/files/{id}/assets",
     "upstream_path": "/api/v1/files/{id}/assets", "domain": "OCR",
     "model": "mineru", "kind": "read", "target_port": 5555,
     "auth": "sso_or_api_key", "object_kind": "asset"},
    {"version": 1, "method": "GET", "path": "/ocr/mineru/asset",
     "upstream_path": "/asset", "domain": "OCR", "model": "mineru",
     "kind": "read", "target_port": 5555, "auth": "sso_or_api_key",
     "object_kind": "asset"},
    {"version": 1, "method": "GET",
     "path": "/ocr/mineru/output/raw/{path:path}",
     "upstream_path": "/output/raw/{path:path}", "domain": "OCR",
     "model": "mineru", "kind": "read", "target_port": 5555,
     "auth": "sso_or_api_key", "object_kind": "output"},
    {"version": 1, "method": "GET", "path": "/ocr/mineru/api/version",
     "upstream_path": "/api/version", "domain": "OCR", "model": "mineru",
     "kind": "read", "target_port": 5555, "auth": "sso_or_api_key",
     "object_kind": "none"},
    {"version": 1, "method": "GET", "path": "/ocr/mineru/health",
     "upstream_path": "/health", "domain": "OCR", "model": "mineru",
     "kind": "health", "target_port": 5555, "auth": "sso_or_api_key",
     "object_kind": "none"},
    {"version": 1, "method": "GET", "path": "/ocr/mineru/",
     "upstream_path": "/", "domain": "OCR", "model": "mineru",
     "kind": "static", "target_port": 5555, "auth": "sso_or_api_key",
     "object_kind": "none"},
    {"version": 1, "method": "POST", "path": "/paddleocr/layout-parsing",
     "upstream_path": "/layout-parsing", "domain": "PADDLEOCR",
     "model": "vl", "kind": "work", "target_port": 5562,
     "auth": "sso_or_api_key", "object_kind": "response_file"},
    {"version": 1, "method": "POST", "path": "/paddleocr/ocr",
     "upstream_path": "/ocr", "domain": "PADDLEOCR", "model": "v6",
     "kind": "work", "target_port": 5562, "auth": "sso_or_api_key",
     "object_kind": "response_file"},
    {"version": 1, "method": "GET", "path": "/paddleocr/health",
     "upstream_path": "/health", "domain": "PADDLEOCR", "model": None,
     "kind": "health", "target_port": 5562, "auth": "sso_or_api_key",
     "object_kind": "none"},
)
_OCR_ROUTE_REGEX_CACHE = {}


def _ocr_route_regex(pattern):
    rx = _OCR_ROUTE_REGEX_CACHE.get(pattern)
    if rx is not None:
        return rx
    out = []
    pos = 0
    for m in re.finditer(r"\{([A-Za-z_][A-Za-z0-9_]*)(?::([A-Za-z]+))?\}", pattern):
        out.append(re.escape(pattern[pos:m.start()]))
        name, conv = m.group(1), m.group(2)
        if conv == "path":
            out.append(f"(?P<{name}>.+)")
        else:
            out.append(f"(?P<{name}>[^/]+)")
        pos = m.end()
    out.append(re.escape(pattern[pos:]))
    rx = re.compile("^" + "".join(out) + "$")
    _OCR_ROUTE_REGEX_CACHE[pattern] = rx
    return rx


def _forward_path_has_bad_segments(decoded_path):
    if not isinstance(decoded_path, str) or not decoded_path.startswith("/"):
        return True
    if "\\" in decoded_path:
        return True
    # 只禁止路径穿越/空段；OCR output/raw 的其余编码内容保持原样
    for seg in decoded_path.split("/"):
        if seg in (".", ".."):
            return True
    return "//" in decoded_path


def _ocr_route_match(method, path):
    """按机器契约精确匹配中心 OCR/PADDLEOCR 路径（未知/未确认删除 fail-closed None）。"""
    meth = str(method or "").upper()
    if not isinstance(path, str) or _forward_path_has_bad_segments(path):
        return None
    for spec in _OCR_PADDLE_ROUTE_TABLE:
        if spec["method"] != meth:
            continue
        if "{" in spec["path"]:
            m = _ocr_route_regex(spec["path"]).match(path)
            if not m:
                continue
            params = {k: m.group(k) for k in m.groupdict()}
            if any(not v for v in params.values()):
                return None
            out = dict(spec)
            out["params"] = params
            return out
        if spec["path"] == path:
            out = dict(spec)
            out["params"] = {}
            return out
    return None
