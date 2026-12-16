"""OCR/PADDLEOCR 中心命名空间机器契约的结构与映射完整性测试。

本文件只校验 docs/contracts/ocr-paddleocr-routes.json 的 schema、路径/端口/model
映射与已知契约覆盖；app.py 实际路由逐条对齐测试在 Task 10 扩展，这里不导入 app。
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "docs" / "contracts" / "ocr-paddleocr-routes.json"

REQUIRED_FIELDS = {
    "version", "method", "path", "domain", "model",
    "kind", "target_port", "auth", "object_kind",
}
ALLOWED_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"}
ALLOWED_KINDS = {"work", "read", "aggregate", "static", "health", "delete"}
ALLOWED_OBJECT_KINDS = {
    "none", "upload", "task", "task_collection", "zip",
    "asset", "output", "response_file",
}
DOMAIN_PORTS = {"OCR": 5555, "PADDLEOCR": 5562}
DOMAIN_PREFIXES = {"OCR": "/ocr/mineru", "PADDLEOCR": "/paddleocr"}
WORK_MODELS = {
    "OCR": {"mineru"},
    "PADDLEOCR": {"vl", "v6"},
}
NON_WORK_MODELS = {
    "OCR": {None, "mineru"},
    "PADDLEOCR": {None, "vl", "v6"},
}
REQUIRED_KNOWN_ROUTES = {
    ("POST", "/ocr/mineru/file_parse"): ("OCR", "mineru", "work", 5555),
    ("POST", "/ocr/mineru/api/upload_with_progress"): ("OCR", "mineru", "work", 5555),
    ("POST", "/ocr/mineru/api/queue/start"): ("OCR", "mineru", "work", 5555),
    ("GET", "/ocr/mineru/api/tasks"): ("OCR", "mineru", "aggregate", 5555),
    ("GET", "/ocr/mineru/api/task/{id}"): ("OCR", "mineru", "read", 5555),
    ("GET", "/ocr/mineru/api/download_zip"): ("OCR", "mineru", "read", 5555),
    ("GET", "/ocr/mineru/api/v1/files/{id}/assets"): ("OCR", "mineru", "read", 5555),
    ("GET", "/ocr/mineru/asset"): ("OCR", "mineru", "read", 5555),
    ("GET", "/ocr/mineru/output/raw/{path:path}"): ("OCR", "mineru", "read", 5555),
    ("GET", "/ocr/mineru/api/version"): ("OCR", "mineru", "read", 5555),
    ("GET", "/ocr/mineru/health"): ("OCR", "mineru", "health", 5555),
    ("GET", "/ocr/mineru/"): ("OCR", "mineru", "static", 5555),
    ("POST", "/paddleocr/layout-parsing"): ("PADDLEOCR", "vl", "work", 5562),
    ("POST", "/paddleocr/ocr"): ("PADDLEOCR", "v6", "work", 5562),
    ("GET", "/paddleocr/health"): ("PADDLEOCR", None, "health", 5562),
}


def _load():
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def _routes():
    data = _load()
    assert isinstance(data, dict)
    routes = data.get("routes")
    assert isinstance(routes, list) and routes
    return data, routes


def test_contract_file_parses_and_has_version_metadata():
    data, routes = _routes()
    assert isinstance(data["version"], int) and data["version"] >= 1
    assert data["completeness"] == "known_contract"
    assert data["unknown_path_policy"] == "fail_closed_404"
    for route in routes:
        assert route["version"] == data["version"]


def test_each_route_has_all_required_fields_with_valid_values():
    _, routes = _routes()
    for route in routes:
        missing = REQUIRED_FIELDS - set(route)
        assert not missing, f"{route.get('method')} {route.get('path')} 缺少字段 {missing}"
        label = f"{route['method']} {route['path']}"
        assert isinstance(route["version"], int) and route["version"] >= 1, label
        assert route["method"] in ALLOWED_METHODS, label
        assert isinstance(route["path"], str) and route["path"].startswith("/"), label
        assert route["domain"] in DOMAIN_PORTS, label
        assert route["kind"] in ALLOWED_KINDS, label
        if route["kind"] == "work":
            assert route["model"] in WORK_MODELS[route["domain"]], label
        else:
            assert route["model"] in NON_WORK_MODELS[route["domain"]], label
        assert type(route["target_port"]) is int, label
        assert route["target_port"] == DOMAIN_PORTS[route["domain"]], label
        assert route["auth"] == "sso_or_api_key", label
        assert route["object_kind"] in ALLOWED_OBJECT_KINDS, label


def test_routes_are_unique_and_namespaced_to_domain_prefix():
    _, routes = _routes()
    seen = set()
    for route in routes:
        key = (route["method"], route["path"])
        assert key not in seen, f"重复路由 {key}"
        seen.add(key)
        prefix = DOMAIN_PREFIXES[route["domain"]]
        assert route["path"].startswith(prefix + "/") or route["path"] == prefix + "/", key
        assert route["auth"] != "anonymous", key


def test_upstream_path_is_exact_prefix_strip_mapping():
    _, routes = _routes()
    for route in routes:
        prefix = DOMAIN_PREFIXES[route["domain"]]
        expected = route["path"][len(prefix):] or "/"
        assert route.get("upstream_path") == expected, (
            f"{route['method']} {route['path']} upstream_path 应为 {expected}"
        )


def test_work_routes_declare_explicit_model_and_correct_port():
    _, routes = _routes()
    work_routes = [r for r in routes if r["kind"] == "work"]
    assert work_routes, "必须覆盖工作路径"
    for route in work_routes:
        label = f"{route['method']} {route['path']}"
        assert route["model"] in WORK_MODELS[route["domain"]], (
            f"{label} 工作路径模型必须明确为 {WORK_MODELS[route['domain']]}"
        )
        assert route["target_port"] == DOMAIN_PORTS[route["domain"]], label
    mapping = {(r["method"], r["path"]): r["model"] for r in work_routes}
    assert mapping[("POST", "/ocr/mineru/file_parse")] == "mineru"
    assert mapping[("POST", "/ocr/mineru/api/upload_with_progress")] == "mineru"
    assert mapping[("POST", "/ocr/mineru/api/queue/start")] == "mineru"
    assert mapping[("POST", "/paddleocr/layout-parsing")] == "vl"
    assert mapping[("POST", "/paddleocr/ocr")] == "v6"


def test_non_work_routes_allow_null_model_and_only_known_model_names():
    _, routes = _routes()
    for route in routes:
        if route["kind"] == "work":
            continue
        assert route["model"] in NON_WORK_MODELS[route["domain"]], (
            f"{route['method']} {route['path']} model={route['model']} 非法"
        )
        assert route["model"] != "gateway", "非工作路由不得固化 gateway，模型未知/不适用应为 null"


def test_pa_health_model_is_null_and_work_models_are_explicit():
    _, routes = _routes()
    health = next(r for r in routes if r["method"] == "GET" and r["path"] == "/paddleocr/health")
    assert health["model"] is None
    pa_work = {
        (r["method"], r["path"]): r["model"]
        for r in routes if r["domain"] == "PADDLEOCR" and r["kind"] == "work"
    }
    assert pa_work == {
        ("POST", "/paddleocr/layout-parsing"): "vl",
        ("POST", "/paddleocr/ocr"): "v6",
    }


def test_known_contract_covers_all_kinds_and_required_routes():
    data, routes = _routes()
    kinds = {r["kind"] for r in routes}
    assert kinds == ALLOWED_KINDS - {"delete"}, f"已知可执行 kind 不完整: {kinds}"
    pending = data.get("pending_external_contract")
    assert isinstance(pending, list) and pending
    assert {r["kind"] for r in pending} == {"delete"}
    assert kinds | {r["kind"] for r in pending} == ALLOWED_KINDS

    by_key = {(r["method"], r["path"]): r for r in routes}
    for key, (domain, model, kind, port) in REQUIRED_KNOWN_ROUTES.items():
        assert key in by_key, f"缺少已知契约路由 {key}"
        route = by_key[key]
        assert (route["domain"], route["model"], route["kind"], route["target_port"]) == (
            domain, model, kind, port
        ), key

    assert {r["domain"] for r in routes} == {"OCR", "PADDLEOCR"}


def test_pending_delete_route_is_not_executable_known_contract():
    data, routes = _routes()
    executable = {(r["method"], r["path"]) for r in routes}
    pending = data.get("pending_external_contract")
    assert isinstance(pending, list) and pending
    for route in pending:
        label = f"{route.get('method')} {route.get('path')}"
        missing = REQUIRED_FIELDS - set(route)
        assert not missing, f"{label} 缺少字段 {missing}"
        assert route["contract_status"] == "pending_external_contract", label
        assert isinstance(route["version"], int) and route["version"] >= 1, label
        assert route["method"] in ALLOWED_METHODS, label
        assert route["kind"] in ALLOWED_KINDS, label
        assert route["domain"] in DOMAIN_PORTS, label
        assert type(route["target_port"]) is int, label
        assert route["target_port"] == DOMAIN_PORTS[route["domain"]], label
        assert route["auth"] == "sso_or_api_key", label
        assert route["object_kind"] in ALLOWED_OBJECT_KINDS, label
        assert (route["method"], route["path"]) not in executable, (
            f"pending 路由 {label} 不得进入已知可执行集合"
        )
        prefix = DOMAIN_PREFIXES[route["domain"]]
        assert route["path"].startswith(prefix + "/"), label
        assert route.get("upstream_path") == route["path"][len(prefix):], label
    assert ("DELETE", "/ocr/mineru/api/task/{id}") in {
        (r["method"], r["path"]) for r in pending
    }
    assert not any(r["kind"] == "delete" for r in routes), "未确认删除路由不得作为已知可执行路由"


def test_unknown_paths_are_not_claimed_as_catch_all_upstream():
    data, routes = _routes()
    assert data["completeness"] == "known_contract"
    for route in routes:
        path = route["path"]
        assert path not in {"/ocr/mineru/{path:path}", "/paddleocr/{path:path}"}, path
        if "{path:path}" in path:
            assert path == "/ocr/mineru/output/raw/{path:path}", path
    # 静态入口只在 MinerU 命名空间下，中心根与平台版本不在此契约中。
    assert not any(r["path"] == "/" for r in routes)
    assert not any(r["path"] == "/api/version" for r in routes)
    assert not any(r["path"] == "/ocr/mineru/api/version" and r["kind"] != "read" for r in routes)


def test_auth_policy_requires_aster_auth_for_all_routes():
    _, routes = _routes()
    for route in routes:
        assert route["auth"] == "sso_or_api_key", (
            f"{route['method']} {route['path']} 必须要求 Aster SSO 或 API Key"
        )
        assert route["auth"] != "none"
