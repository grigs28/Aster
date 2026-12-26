"""P0b Task 3：逐接口回源矩阵与真实路由对账。

路由使用AST静态提取，不导入BFF/TTS/ASR运行时模块。仅路由行为测试导入
BFF，且在导入前强制隔离全部相关DB与输出路径。
"""
import ast
import asyncio
import json
import os
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

TMP = tempfile.mkdtemp(prefix="imagehub-interface-matrix-")
os.environ["IMAGEHUB_DB"] = os.path.join(TMP, "imagehub.db")
os.environ["IMAGEHUB_SETTINGS"] = os.path.join(TMP, "settings.json")
os.environ["IMAGEHUB_THUMBS"] = os.path.join(TMP, "thumbs")
os.environ["IMAGEHUB_RUN"] = os.path.join(TMP, "run")
os.environ["IMAGEHUB_OUTPUT"] = os.path.join(TMP, "output")
os.environ["IMAGEHUB_TTS_OUT"] = os.path.join(TMP, "tts")
os.environ["IMAGEHUB_TTS_BATCH_ROOT"] = os.path.join(TMP, "tts-batch")
os.environ["IMAGEHUB_TTS_VOICES"] = os.path.join(TMP, "tts-voices")
os.environ["TTS_JOBS_DB"] = os.path.join(TMP, "tts_jobs.db")

import app as imagehub  # noqa: E402
from tools.interface_origin_matrix import load_rows, validate_rows  # noqa: E402


BUILTIN_DOCS_PATHS = {
    "/openapi.json",
    "/docs",
    "/docs/oauth2-redirect",
    "/redoc",
}
REQUIRED_FIELDS = {
    "source", "method", "path", "domain", "entry", "current_sid",
    "storage", "expected_origin", "owner", "on_target_switch",
    "p2a_status", "coverage",
}
ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = {
    "bff": ROOT / "app.py",
    "tts_gateway": ROOT / "tts_multi" / "gateway.py",
    "asr_gateway": ROOT / "asr_multi" / "gateway.py",
}
ROUTER_FILES = {"bff": (ROOT / "stress36.py",)}
ROWS = load_rows()
ROW_MAP = {(r["source"], r["method"], r["path"]): r for r in ROWS}


def actual_fastapi_keys(source):
    """测试独立AST提取路由，绝不执行网关模块顶层代码。"""
    trees = [(ast.parse(SOURCE_FILES[source].read_text(encoding="utf-8")),
              {"app"})]
    for path in ROUTER_FILES.get(source, ()):
        trees.append((ast.parse(path.read_text(encoding="utf-8")),
                      {"router"}))
    keys = set()
    for tree, owners in trees:
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for decorator in node.decorator_list:
                if not isinstance(decorator, ast.Call):
                    continue
                func = decorator.func
                if not (isinstance(func, ast.Attribute)
                        and isinstance(func.value, ast.Name)
                        and func.value.id in owners):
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
                if (not decorator.args
                        or not isinstance(decorator.args[0], ast.Constant)):
                    continue
                path = decorator.args[0].value
                if not isinstance(path, str) or path in BUILTIN_DOCS_PATHS:
                    continue
                keys.update((source, method.upper(), path)
                            for method in methods)
    return keys


def test_generate_rows_has_no_runtime_import_or_db_side_effect():
    script = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
import tools.interface_origin_matrix as matrix
rows = matrix.generate_rows()
loaded = {{'app', 'tts_multi.gateway', 'asr_multi.gateway'}} & set(sys.modules)
assert not loaded, loaded
print('rows=' + str(len(rows)))
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        text=True, capture_output=True, env=os.environ.copy(), check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().startswith("rows=")
    assert not Path(os.environ["TTS_JOBS_DB"]).exists()


def row(source, method, path):
    return ROW_MAP[(source, method, path)]


@pytest.mark.parametrize("source", sorted(SOURCE_FILES))
def test_fastapi_routes_match_matrix_exactly(source):
    actual = actual_fastapi_keys(source)
    recorded = {
        key for key in ROW_MAP
        if key[0] == source and ROW_MAP[key]["coverage"] == "fastapi_exact"
    }
    assert recorded == actual, (
        f"missing={sorted(actual - recorded)!r}; "
        f"extra={sorted(recorded - actual)!r}"
    )


def test_matrix_schema_and_multimethod_split():
    assert validate_rows(ROWS) == []
    assert len(ROW_MAP) == len(ROWS)
    assert all(set(r) == REQUIRED_FIELDS for r in ROWS)
    assert all(r["method"] in {"GET", "POST", "PUT", "PATCH", "DELETE"}
               for r in ROWS)
    actual_keys = set().union(*(actual_fastapi_keys(source) for source in SOURCE_FILES))
    assert all(r["coverage"] == "fastapi_exact"
               for key, r in ROW_MAP.items() if key in actual_keys)
    assert all(r["coverage"] == "known_contract"
               for r in ROWS if r["source"] in {"ocr_gateway", "paddleocr_gateway"})
    assert all(r["coverage"] == "known_contract"
               for key, r in ROW_MAP.items()
               if key[0] == "bff" and key not in actual_keys)
    keys = {(r["source"], r["method"], r["path"]) for r in ROWS}
    assert {
        ("bff", "GET", "/api/tts/gw/{path:path}"),
        ("bff", "POST", "/api/tts/gw/{path:path}"),
        ("bff", "DELETE", "/api/tts/gw/{path:path}"),
    } <= keys
    assert ("bff", "GET", "/api/docs") in keys
    assert not any(key[2] in BUILTIN_DOCS_PATHS for key in keys)


def test_tts_gw_catchall_rows_defer_to_subpath_contract():
    for method in ("GET", "POST", "DELETE"):
        r = row("bff", method, "/api/tts/gw/{path:path}")
        assert r["owner"] == (
            "动态按子路径/method：api/load、api/unload及非GET api/lora需管理员，"
            "其余白名单需有效调用方；见known_contract子路径行"
        )
        assert "共享 cluster_objects" in r["storage"]
        assert r["entry"] == "center_placement_adopt_or_state"


def test_tts_gw_known_contract_matches_allowlist_and_gateway_routes():
    expected = {
        ("bff", "GET", "/api/tts/gw/api/models"),
        ("bff", "POST", "/api/tts/gw/api/speak"),
        ("bff", "POST", "/api/tts/gw/api/voices/clone"),
        ("bff", "GET", "/api/tts/gw/api/pronunciation/capabilities"),
        ("bff", "POST", "/api/tts/gw/api/voices/design"),
        ("bff", "GET", "/api/tts/gw/api/voices"),
        ("bff", "GET", "/api/tts/gw/api/queue"),
        ("bff", "GET", "/api/tts/gw/api/status/detail"),
        ("bff", "GET", "/api/tts/gw/api/lora"),
        ("bff", "GET", "/api/tts/gw/api/lora/status"),
        ("bff", "POST", "/api/tts/gw/api/lora/preload"),
        ("bff", "POST", "/api/tts/gw/api/lora/unload"),
        ("bff", "POST", "/api/tts/gw/api/lora/upload"),
        ("bff", "DELETE", "/api/tts/gw/api/lora/{adapter_id}"),
        ("bff", "POST", "/api/tts/gw/api/load"),
        ("bff", "POST", "/api/tts/gw/api/unload"),
    }
    actual = {
        key for key, r in ROW_MAP.items()
        if key[0] == "bff" and r["coverage"] == "known_contract"
        and key[2].startswith("/api/tts/gw/")
    }
    assert actual == expected
    gateway_keys = actual_fastapi_keys("tts_gateway")
    lease_paths = {
        "/api/tts/gw/api/speak",
        "/api/tts/gw/api/voices/clone",
        "/api/tts/gw/api/voices/design",
        "/api/tts/gw/api/lora/preload",
        "/api/tts/gw/api/load",
    }
    for key in expected:
        source, method, path = key
        r = ROW_MAP[key]
        subpath = path.removeprefix("/api/tts/gw/")
        gateway_path = path.removeprefix("/api/tts/gw")
        assert ("tts_gateway", method, gateway_path) in gateway_keys
        assert imagehub._gw_path_allowed(subpath)
        requires_admin = (
            subpath in {"api/load", "api/unload"}
            or (subpath.startswith("api/lora") and method != "GET")
        )
        assert imagehub._gw_requires_admin(method, subpath) == requires_admin
        if requires_admin:
            if subpath.startswith("api/lora"):
                assert r["owner"] == (
                    "仅管理员Key通过BFF；但X-Lora-Key被剥离，上游require_lora_write返回403，"
                    "当前端到端不可用；LoRA资产另有owner/visibility元数据"
                )
                assert "当前端到端403不可用" in r["on_target_switch"]
            else:
                assert r["owner"] == "仅管理员Key；普通用户Key返回403且不转发上游"
        elif subpath.startswith("api/lora"):
            assert r["owner"] == (
                "有效用户或管理员Key；中心剥离原caller并统一使用TTS_GATEWAY_KEY，"
                "上游service:gateway admin可见全部，不按原caller owner/visibility过滤（已知待办）"
            )
            assert r["p2a_status"] == "pending_lora_caller_identity"
        else:
            assert r["owner"].startswith("有效用户或管理员Key；")
        if method == "GET":
            assert "组作用域=只读" in r["storage"], key
            assert r["entry"] == "center_tts_state_fanout"
            assert r["current_sid"] == "dynamic_tts_servers"
            assert r["expected_origin"] == "dynamic_tts_servers"
        else:
            assert "组作用域=需要" in r["storage"], key
            assert r["entry"] == "center_placement_adopt"
            assert r["current_sid"] == "placement_selected"
            assert r["expected_origin"] == "placement_selected"
        assert r["coverage"] == "known_contract"


def test_tts_gw_admin_and_regular_rows_exact():
    assert row("bff", "POST", "/api/tts/gw/api/load") == {
        "source": "bff", "method": "POST", "path": "/api/tts/gw/api/load",
        "domain": "TTS", "entry": "center_placement_adopt",
        "current_sid": "placement_selected",
        "storage": "节点 TTS网关模型加载与worker进程；组作用域=需要（中心 placement/adopt 组租约）",
        "expected_origin": "placement_selected",
        "owner": "仅管理员Key；普通用户Key返回403且不转发上游",
        "on_target_switch": "中心 placement/adopt 选组分配租约后透传节点网关；已发出的请求不得换机重放",
        "p2a_status": "implemented", "coverage": "known_contract",
    }
    assert row("bff", "POST", "/api/tts/gw/api/lora/upload") == {
        "source": "bff", "method": "POST", "path": "/api/tts/gw/api/lora/upload",
        "domain": "TTS", "entry": "center_placement_adopt",
        "current_sid": "placement_selected",
        "storage": "节点 LORA_ROOT适配器文件、owner/visibility元数据与worker状态；组作用域=需要（中心 placement/adopt 组租约）",
        "expected_origin": "placement_selected",
        "owner": "仅管理员Key通过BFF；但X-Lora-Key被剥离，上游require_lora_write返回403，当前端到端不可用；LoRA资产另有owner/visibility元数据",
        "on_target_switch": "当前端到端403不可用，修复跨层写身份前不得当作可用接口；LoRA文件绑定原节点，禁止换机重试",
        "p2a_status": "pending_lora_write_identity", "coverage": "known_contract",
    }
    assert row("bff", "GET", "/api/tts/gw/api/models") == {
        "source": "bff", "method": "GET", "path": "/api/tts/gw/api/models",
        "domain": "TTS", "entry": "center_tts_state_fanout",
        "current_sid": "dynamic_tts_servers",
        "storage": "live TTS 节点网关模型/worker只读状态；组作用域=只读（不建租约）",
        "expected_origin": "dynamic_tts_servers",
        "owner": "有效用户或管理员Key；只读模型/组状态，无业务owner",
        "on_target_switch": "中心按 live 节点 fanout/状态聚合并标注 unavailable；不是固定单节点",
        "p2a_status": "implemented", "coverage": "known_contract",
    }
    assert row("bff", "POST", "/api/tts/gw/api/speak") == {
        "source": "bff", "method": "POST", "path": "/api/tts/gw/api/speak",
        "domain": "TTS", "entry": "center_placement_adopt",
        "current_sid": "placement_selected",
        "storage": "节点同步WAV、worker进程、tts_jobs.db 与 tts_audio/cluster_objects；组作用域=需要（中心 placement/adopt 组租约）",
        "expected_origin": "placement_selected",
        "owner": "有效用户或管理员Key；同步任务与tts_jobs无持久owner；结果按owner写 tts_audio/cluster_objects",
        "on_target_switch": "同步WAV无需回查；任务只在 placement 所选节点执行，已发出失败禁止换机重放；结果对象按 server_id 回源",
        "p2a_status": "implemented", "coverage": "known_contract",
    }


def test_bff_lora_get_uses_gateway_service_admin_not_original_caller():
    for path in ("/api/tts/gw/api/lora", "/api/tts/gw/api/lora/status"):
        r = row("bff", "GET", path)
        assert r["owner"] == (
            "有效用户或管理员Key；中心剥离原caller并统一使用TTS_GATEWAY_KEY，"
            "上游service:gateway admin可见全部，不按原caller owner/visibility过滤（已知待办）"
        )
        assert r["p2a_status"] == "pending_lora_caller_identity"
        assert "owner/visibility元数据" in r["storage"]
    # 同一上游接口直连时才按原请求身份过滤；两层不能共用一句owner描述。
    direct = row("tts_gateway", "GET", "/api/lora")
    assert direct["owner"] == "有效API Key/网关服务Key；按adapter owner/visibility过滤"
    assert direct["p2a_status"] == "implemented"


def test_tts_gateway_lora_assets_and_admin_rows_exact():
    read_lora = row("tts_gateway", "GET", "/api/lora")
    assert read_lora["owner"] == "有效API Key/网关服务Key；按adapter owner/visibility过滤"
    assert read_lora["storage"] == (
        "当前节点：LORA_ROOT适配器文件及owner/visibility元数据（无server_id）"
    )
    assert read_lora["p2a_status"] == "implemented"
    write_lora = row("tts_gateway", "POST", "/api/lora/upload")
    assert write_lora["owner"] == (
        "仅X-Lora-Key匹配LORA_WRITE_KEY的服务写身份；普通API/admin Key不能替代"
    )
    assert write_lora["storage"] == read_lora["storage"]
    assert write_lora["p2a_status"] == "implemented"
    for method, path in (
            ("POST", "/api/load"), ("POST", "/api/unload"),
            ("POST", "/api/drain"), ("POST", "/api/train"),
            ("POST", "/api/unblock")):
        assert row("tts_gateway", method, path)["owner"] == (
            "网关服务Key或admin API Key；普通用户Key返回403"
        )


def _ordinary_session_request():
    request = mock.Mock()
    request.session = {"user": {"id": "ordinary", "username": "ordinary",
                                "is_admin": False}}
    request.scope = {}
    request.headers = {}
    return request


def test_tts_load_unload_accept_regular_session_but_preload_is_admin():
    request = _ordinary_session_request()
    with mock.patch.object(imagehub, "_tts_lease_acquire", return_value="1:1"), \
            mock.patch.object(imagehub, "_tts_begin_request", return_value=True), \
            mock.patch.object(imagehub, "_tts_end_request"), \
            mock.patch.object(imagehub, "_tts_obs_extra_load", return_value=nullcontext()), \
            mock.patch.object(imagehub, "_tts_lease_put"):
        assert imagehub.api_tts_load(request)["ok"] is True
    with mock.patch.object(imagehub, "_tts_stop"):
        assert imagehub.api_tts_unload(request)["ok"] is True
    with pytest.raises(HTTPException) as exc:
        imagehub.api_tts_preload({"model": "qwen3-tts"}, request)
    assert exc.value.status_code == 403
    for path in ("/api/tts/load", "/api/tts/unload"):
        r = row("bff", "POST", path)
        assert r["owner"] == "有效用户或管理员Key/会话；placement/adopt 组作用域；无业务owner"
        assert r["p2a_status"] == "implemented"
        assert r["entry"] == "center_placement_adopt"
    assert row("bff", "POST", "/api/tts/preload")["owner"] == "管理员；placement/adopt 组作用域；无业务owner"


def test_adapter_status_and_speak_require_admin_in_behavior_and_matrix():
    request = _ordinary_session_request()
    with pytest.raises(HTTPException) as exc:
        imagehub.api_tts_adapter_status(request)
    assert exc.value.status_code == 403
    with pytest.raises(HTTPException) as exc:
        imagehub.api_tts_adapter_speak(mock.Mock(), request)
    assert exc.value.status_code == 403
    status = row("bff", "GET", "/api/tts/adapter/status")
    assert status["owner"] == "仅管理员；无业务owner"
    speak = row("bff", "POST", "/api/tts/adapter_speak")
    assert speak["owner"] == "仅管理员；合成结果按owner写入 tts_audio（旧无owner仅管理员）"
    assert speak["p2a_status"] == "implemented"
    assert speak["entry"] == "center_placement_adopt"


def test_launch_is_anonymous_center_local_and_matrix_matches():
    thread = mock.Mock()
    with mock.patch.object(imagehub, "APP_ROLE", "center"), \
            mock.patch.object(imagehub, "_model_enabled", return_value=True), \
            mock.patch.object(imagehub, "_model_ready", return_value=True), \
            mock.patch.object(imagehub.threading, "Thread", return_value=thread):
        result = imagehub.api_launch(imagehub.LaunchReq(model="qwen"))
    assert result["status"] == "launching"
    thread.start.assert_called_once()
    r = row("bff", "POST", "/api/launch")
    assert r["entry"] == "center_local"
    assert r["current_sid"] == "local"
    assert r["owner"] == "center/standalone匿名可调用；函数不接收Request且无鉴权（仅记录现状）"


def test_bff_lora_writes_strip_required_header_and_are_end_to_end_403():
    body = b""
    received = False

    async def receive():
        nonlocal received
        if received:
            return {"type": "http.disconnect"}
        received = True
        return {"type": "http.request", "body": body}

    request = Request({
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "path": "/api/tts/gw/api/lora/upload",
        "raw_path": b"/api/tts/gw/api/lora/upload", "query_string": b"",
        "root_path": "", "scheme": "https",
        "headers": [(b"x-lora-key", b"caller-secret"),
                    (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 5569),
        "session": {"user": {"username": "admin", "is_admin": True}},
    }, receive)
    seen = []

    class Forbidden:
        status = 403
        headers = {"Content-Type": "application/json"}

        def read(self):
            return b'{"detail":"need x-lora-key"}'

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_open(req, timeout=None):
        seen.append(req)
        return Forbidden()

    with mock.patch.dict(os.environ, {"TTS_GATEWAY_KEY": "service-key"}), \
            mock.patch.object(imagehub._AGENT_OPENER, "open", side_effect=fake_open):
        response = asyncio.run(imagehub.api_tts_gw("api/lora/upload", request))
    assert response.status_code == 403
    headers = {k.lower(): v for k, v in seen[0].header_items()}
    assert "x-lora-key" not in headers
    assert headers["x-api-key"] == "service-key"
    for method, path in (
            ("POST", "/api/tts/gw/api/lora/upload"),
            ("POST", "/api/tts/gw/api/lora/preload"),
            ("POST", "/api/tts/gw/api/lora/unload"),
            ("DELETE", "/api/tts/gw/api/lora/{adapter_id}")):
        r = row("bff", method, path)
        assert "当前端到端不可用" in r["owner"]
        assert "当前端到端403不可用" in r["on_target_switch"]


def test_agent_public_downloads_and_dynamic_install_contract_exact():
    public_owner = "公开只读下载；无需管理员或Agent token"
    for path in ("/api/cluster/agent/ca.crt", "/api/cluster/agent/root-ca.crt",
                 "/api/cluster/agent/release.pub"):
        r = row("bff", "GET", path)
        assert r["owner"] == public_owner
        assert r["p2a_status"] == "not_applicable"
    dynamic = row("bff", "GET", "/api/cluster/agent/{name}")
    assert dynamic["owner"] == (
        "按name分派：install.sh公开只读，agent.py等其它文件需Agent token；"
        "见known_contract install.sh行"
    )
    install = row("bff", "GET", "/api/cluster/agent/install.sh")
    assert install == {
        "source": "bff", "method": "GET", "path": "/api/cluster/agent/install.sh",
        "domain": "CENTER", "entry": "center_local", "current_sid": "local",
        "storage": "中心公开install.sh；不含秘密，依靠命令中的SHA-256校验",
        "expected_origin": "local", "owner": public_owner,
        "on_target_switch": "不适用：中心公开只读安装脚本，不经域目标转发",
        "p2a_status": "not_applicable", "coverage": "known_contract",
    }


def test_tts_and_vid_library_clear_are_admin_only():
    tts_clear = row("bff", "POST", "/api/tts/history/clear")
    assert "仅管理员" in tts_clear["owner"]
    assert "本机 server_id" in tts_clear["owner"]
    assert tts_clear["p2a_status"] == "implemented"
    vid_clear = row("bff", "POST", "/api/video/library/clear")
    assert vid_clear["owner"] == "仅管理员；清空当前srv-70视频库，非普通owner操作"
    assert vid_clear["p2a_status"] == "pending_origin"
    # 普通列表仍保留各自owner语义，不能被clear的管理员分支覆盖。
    assert "普通用户仅自己" in row("bff", "GET", "/api/tts/history")["owner"]
    assert "普通用户按owner" in row("bff", "GET", "/api/video/library")["owner"]


def test_asr_gateway_public_and_guarded_auth_rows_exact():
    for path in ("/health", "/api/models", "/api/status/detail"):
        assert row("asr_gateway", "GET", path)["owner"] == (
            "无需ASR管理Key的只读健康/模型状态；无业务owner"
        )
    for method, path in (
            ("GET", "/api/queue"), ("POST", "/api/load"),
            ("POST", "/api/unload")):
        assert row("asr_gateway", method, path)["owner"] == (
            "ASR_GATEWAY_KEY配置时要求匹配X-Api-Key，未配置则不鉴权；无业务对象owner"
        )
    for path in ("/api/transcribe", "/v1/audio/transcriptions"):
        assert row("asr_gateway", "POST", path)["owner"] == (
            "ASR_GATEWAY_KEY配置时要求匹配X-Api-Key，未配置则不鉴权；同步结果owner由BFF写入"
        )


def test_ocr_and_paddle_health_version_are_node_state_not_task_origin():
    version = row("ocr_gateway", "GET", "/api/version")
    assert version["on_target_switch"] == (
        "不经中心；仅反映srv-d314847b当前MinerU版本，换节点可能得到不同版本，不涉及task/asset回源"
    )
    assert version["p2a_status"] == "not_applicable"
    health = row("ocr_gateway", "GET", "/health")
    assert health["on_target_switch"] == (
        "不经中心；仅反映srv-d314847b网关/租约状态，不是任务或结果回源，换节点不代表原节点健康"
    )
    assert health["p2a_status"] == "not_applicable"
    paddle = row("paddleocr_gateway", "GET", "/health")
    assert paddle["on_target_switch"] == (
        "不经中心；仅反映srv-d314847b网关/控制器健康，换节点不代表原节点健康，不涉及任务结果回源"
    )
    assert paddle["p2a_status"] == "not_applicable"


@pytest.mark.parametrize("field", sorted(REQUIRED_FIELDS))
@pytest.mark.parametrize("bad_value", [None, []])
def test_validate_rows_bad_field_types_never_crash(field, bad_value):
    malformed = row("bff", "GET", "/api/version").copy()
    malformed[field] = bad_value
    errors = validate_rows([malformed])
    assert errors
    assert any("row 1" in error for error in errors)


def test_ocr_known_contract_routes():
    expected = {
        ("ocr_gateway", "POST", "/api/upload_with_progress"),
        ("ocr_gateway", "POST", "/api/queue/start"),
        ("ocr_gateway", "POST", "/file_parse"),
        ("ocr_gateway", "GET", "/api/tasks"),
        ("ocr_gateway", "GET", "/api/task/{id}"),
        ("ocr_gateway", "GET", "/api/v1/files/{id}/assets"),
        ("ocr_gateway", "GET", "/asset"),
        ("ocr_gateway", "GET", "/api/version"),
        ("ocr_gateway", "GET", "/api/download_zip"),
        ("ocr_gateway", "GET", "/health"),
    }
    actual = {key for key in ROW_MAP if key[0] == "ocr_gateway"}
    assert actual == expected
    for key in expected:
        r = ROW_MAP[key]
        assert r["domain"] == "OCR"
        assert r["entry"] == "external_direct_71"
        assert r["current_sid"] == "srv-d314847b"
        assert r["expected_origin"] == "srv-d314847b"
        expected_p2a = ("not_applicable" if r["path"] in {"/api/version", "/health"}
                        else "pending_external_contract")
        assert r["p2a_status"] == expected_p2a
        assert r["coverage"] == "known_contract"


def test_paddleocr_closed_gateway_contract_routes():
    expected = {
        ("paddleocr_gateway", "POST", "/layout-parsing"),
        ("paddleocr_gateway", "POST", "/ocr"),
        ("paddleocr_gateway", "GET", "/health"),
    }
    actual = {key for key in ROW_MAP if key[0] == "paddleocr_gateway"}
    assert actual == expected
    for key in expected:
        r = ROW_MAP[key]
        assert r["domain"] == "PADDLEOCR"
        assert r["entry"] == "external_direct_71"
        assert r["current_sid"] == "srv-d314847b"
        assert r["expected_origin"] == "srv-d314847b"
        assert r["p2a_status"] == "not_applicable"
        assert r["coverage"] == "known_contract"


def test_known_img_file_row_exact():
    assert row("bff", "GET", "/image/{filename}") == {
        "source": "bff",
        "method": "GET",
        "path": "/image/{filename}",
        "domain": "IMG",
        "entry": "center_history",
        "current_sid": "per_object_server_id",
        "storage": "中心DB cluster_objects按(domain=IMG,kind=image/thumbnail)定位原节点文件；文件仍在原执行节点OUTPUT_DIR/THUMB_DIR",
        "expected_origin": "per_object_server_id",
        "owner": "登录会话/API Key；普通用户仅自己对象，管理员可见全局含旧无owner；匿名401",
        "on_target_switch": "不按域目标转发：按对象server_id经Agent回源原节点内部对象接口，源不可达失败，禁止换节点假查；旧无owner文件仅管理员可见",
        "p2a_status": "partial_center_history_owner_filter",
        "coverage": "fastapi_exact",
    }


def test_known_vid_internal_and_admin_rows_exact():
    assert row("bff", "GET", "/api/internal/video/file/{filename}") == {
        "source": "bff",
        "method": "GET",
        "path": "/api/internal/video/file/{filename}",
        "domain": "VID",
        "entry": "node_internal",
        "current_sid": "node_local",
        "storage": "接收节点VIDEO_DIR中的MP4与sidecar；由中心管理员接口按显式sid调用",
        "expected_origin": "node_local",
        "owner": "仅节点/管理员内部调用；无普通owner语义，由上层管理员接口鉴权",
        "on_target_switch": "不受domain_targets影响；必须由中心按视频原执行sid调用，源节点不可达则失败",
        "p2a_status": "partial_admin_aggregate_only",
        "coverage": "fastapi_exact",
    }
    assert row("bff", "GET", "/api/servers/videos") == {
        "source": "bff",
        "method": "GET",
        "path": "/api/servers/videos",
        "domain": "VID",
        "entry": "center_vid_aggregate",
        "current_sid": "all_vid_nodes",
        "storage": "中心遍历本机及启用VID的节点；各节点VIDEO_DIR与sidecar仍各自保存",
        "expected_origin": "per_video_server_id_or_implicit_local",
        "owner": "仅管理员；远端视频补server_id，本机视频为implicit local，非普通owner聚合",
        "on_target_switch": "不受domain_targets影响；远端逐项按server_id回源，本机按implicit local处理，节点失败保留错误，不得换节点冒名返回",
        "p2a_status": "partial_admin_aggregate_only",
        "coverage": "fastapi_exact",
    }


def test_known_vid_clear_all_nodes_row_exact():
    assert row("bff", "POST", "/api/servers/videos/clear") == {
        "source": "bff",
        "method": "POST",
        "path": "/api/servers/videos/clear",
        "domain": "VID",
        "entry": "center_vid_aggregate",
        "current_sid": "all_vid_nodes",
        "storage": "中心遍历本机及所有启用VID的节点并清空各自VIDEO_DIR；逐节点记录错误",
        "expected_origin": "all_vid_nodes",
        "owner": "仅管理员；遍历所有启用VID的节点清空，非单视频owner操作",
        "on_target_switch": "不受domain_targets影响；遍历启用VID节点清空，源节点失败保留错误，禁止换节点重试",
        "p2a_status": "partial_admin_aggregate_only",
        "coverage": "fastapi_exact",
    }


def test_known_tts_async_and_asr_history_rows_exact():
    assert row("bff", "GET", "/api/tts/synth_job/{job_id}") == {
        "source": "bff",
        "method": "GET",
        "path": "/api/tts/synth_job/{job_id}",
        "domain": "TTS",
        "entry": "center_tts_object_origin",
        "current_sid": "object_server_id_or_live_tts_servers",
        "storage": "节点 _tts_synth_jobs 内存 job + 持久 tts_audio/cluster_objects（owner/server_id）",
        "expected_origin": "object_server_id_or_live_tts_servers",
        "owner": "内存job校验owner；持久音频/历史按owner+本机server_id；旧无owner仅管理员",
        "on_target_switch": "按对象 server_id 回源原执行节点；多节点无对象定位时拒绝跨节点猜测，源不可达失败",
        "p2a_status": "implemented",
        "coverage": "fastapi_exact",
    }
    assert row("bff", "GET", "/api/asr/history") == {
        "source": "bff",
        "method": "GET",
        "path": "/api/asr/history",
        "domain": "ASR",
        "entry": "center_asr_history",
        "current_sid": "shared_asr_results",
        "storage": "srv-70：asr_results（SQLite/openGauss，有owner、server_id）；"
                   "节点角色按owner+本节点server_id（含空server_id旧行）过滤并按"
                   "created DESC,id DESC稳定排序；输入音频不作为结果文件保存",
        "expected_origin": "shared_asr_results",
        "owner": "普通用户按owner过滤（不可见他人/旧无owner行），管理员看全局；"
                 "GET仅Bearer/session，响应Cache-Control private,no-store",
        "on_target_switch": "不按域目标转发：中心直接查共享asr_results按owner过滤/稳定排序/分页，"
                            "节点角色继续按本机server_id定位",
        "p2a_status": "partial_center_history_owner_filter",
        "coverage": "fastapi_exact",
    }


def test_cluster_object_and_adopt_rows_match_implementation():
    node_token_only = (
        "仅节点X-Agent-Token（令牌映射server_id，忽略请求体自报；"
        "管理员会话/令牌不可替代）"
    )
    for path in ("/api/cluster/objects", "/api/objects"):
        r = row("bff", "GET", path)
        assert r["entry"] == "center_local"
        assert r["current_sid"] == "local"
        assert r["expected_origin"] == "per_object_server_id"
        assert "cluster_objects" in r["storage"]
        assert "按owner过滤" in r["owner"]
        assert r["p2a_status"] == "pending_origin"
    for path in ("/api/cluster/objects/{object_id}",
                 "/api/objects/{object_id}"):
        get_r = row("bff", "GET", path)
        del_r = row("bff", "DELETE", path)
        assert get_r["expected_origin"] == "object_server_id"
        assert get_r["p2a_status"] == "pending_origin"
        assert del_r["expected_origin"] == "object_server_id"
        assert del_r["p2a_status"] == "pending_origin"
        assert "503" in del_r["on_target_switch"]
    reg = row("bff", "POST", "/api/cluster/objects/register")
    rep = row("bff", "POST", "/api/cluster/objects/report")
    adopt = row("bff", "POST", "/api/cluster/lease/adopt")
    for r in (reg, rep, adopt):
        assert r["owner"].startswith(node_token_only)
        assert r["p2a_status"] == "not_applicable"
        assert r["entry"] == "center_local"
        assert r["current_sid"] == "local"
    assert reg["expected_origin"] == "token_server_id"
    assert "DOMAIN_OWNED" in reg["owner"]
    assert rep["expected_origin"] == "object_server_id"
    assert "不依赖placement" in rep["storage"]
    renew = row("bff", "POST", "/api/cluster/objects/register-legacy/renew")
    revoke = row("bff", "POST", "/api/cluster/objects/register-legacy/revoke")
    for r in (renew, revoke):
        assert r["owner"].startswith(node_token_only)
        assert r["p2a_status"] == "not_applicable"
        assert r["entry"] == "center_local"
    assert "token_hash" in renew["owner"]
    assert "not_after" in renew["storage"]
    assert "revoke" in revoke["path"]
    assert adopt["expected_origin"] == "local"
    assert "_placements" in adopt["storage"]
    assert "410" in adopt["on_target_switch"]


def production_routing():
    settings = {
        "servers": [
            {
                "id": "srv-70", "address": "192.168.0.70", "agent_port": 5578,
                "enabled": True, "drain": False,
                "domains": {d: {"enabled": True}
                            for d in ("IMG", "VID", "TTS", "ASR")},
            },
            {
                "id": "srv-d314847b", "address": "192.168.0.71", "agent_port": 5578,
                "enabled": True, "drain": False,
                "domains": {d: {"enabled": True}
                            for d in ("IMG", "VID", "TTS", "ASR")},
            },
        ],
    }
    return mock.patch.dict(imagehub._settings, settings, clear=False), \
        mock.patch.object(imagehub, "_fwd_tokens", return_value={
            "srv-70": "token-70", "srv-d314847b": "token-71"}), \
        mock.patch.object(imagehub, "DOMAIN_URL", "https://192.168.0.70:8443")


def _matches_forward_prefixes(path):
    return any(
        path == prefix
        or path.startswith(prefix.rstrip("/") + "/")
        or (prefix.endswith("/") and path.startswith(prefix))
        for prefix in imagehub._FORWARD_PREFIXES
    )


def test_every_bff_entry_agrees_with_forward_prefixes():
    forwarded_entries = {"center_domain_target", "center_domain_url_fallback",
                         "center_namespace_placement", "center_placement_adopt",
                         "center_placement_adopt_or_state", "center_tts_state_fanout",
                         "center_tts_data_fanout", "center_tts_object_origin"}
    for r in (x for x in ROWS if x["source"] == "bff"):
        label = f"{r['method']} {r['path']} entry={r['entry']}"
        matched = _matches_forward_prefixes(r["path"])
        if r["entry"] in forwarded_entries:
            assert matched, label
        else:
            assert not matched, label


class _ForwardResponse:
    status = 200
    headers = {"Content-Type": "application/json"}

    def __init__(self):
        self._buf = b'{"ok":true,"from":"upstream-70"}'

    def read(self, n=-1):
        if not self._buf:
            return b""
        if n is None or n < 0 or n >= len(self._buf):
            out, self._buf = self._buf, b""
            return out
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_real_middleware_forwards_fallback_to_domain_url_70_with_token():
    seen = []

    def fake_open(req, timeout=None):
        seen.append(req)
        return _ForwardResponse()

    patches = production_routing()
    with patches[0], patches[1], patches[2], \
            mock.patch.object(imagehub, "APP_ROLE", "center"), \
            mock.patch.object(imagehub, "DOMAIN_TOKEN", "domain-token-70"), \
            mock.patch.object(imagehub._AGENT_OPENER, "open",
                              side_effect=fake_open):
        response = TestClient(imagehub.app).get("/api/models?probe=1")
    assert response.status_code == 200
    assert response.json() == {"ok": True, "from": "upstream-70"}
    assert len(seen) == 1
    request = seen[0]
    assert request.full_url == "https://192.168.0.70:8443/api/models?probe=1"
    assert request.get_method() == "GET"
    headers = {k.lower(): v for k, v in request.header_items()}
    assert headers["x-agent-token"] == "domain-token-70"


def test_real_middleware_does_not_forward_center_local_route():
    patches = production_routing()
    with patches[0], patches[1], patches[2], \
            mock.patch.object(imagehub, "APP_ROLE", "center"), \
            mock.patch.object(imagehub, "DOMAIN_TOKEN", "domain-token-70"), \
            mock.patch.object(imagehub._AGENT_OPENER, "open") as upstream:
        response = TestClient(imagehub.app).get("/api/version")
    assert response.status_code == 200
    assert response.json()["name"] == "Aster"
    upstream.assert_not_called()


def test_every_bff_path_uses_real_forward_target_with_production_config():
    patches = production_routing()
    with patches[0], patches[1], patches[2]:
        for r in (x for x in ROWS if x["source"] == "bff"):
            path = r["path"]
            actual = imagehub._forward_target(path)
            label = f"{r['method']} {path}"
            if imagehub._path_domain(path):
                # Task10：受管域（含 OCR/PADDLEOCR 命名空间）必须中心放置，
                # 不再读取 domain_targets，也不回退 DOMAIN_URL
                assert actual == ("PLACE", None, ""), label
            elif _matches_forward_prefixes(path):
                assert actual == (
                    "https://192.168.0.70:8443", imagehub.DOMAIN_TOKEN, ""
                ), label
            else:
                assert actual == (None, None, ""), label


def test_ocr_paddleocr_center_namespace_uses_center_placement():
    contract = json.loads((ROOT / "docs" / "contracts" /
                           "ocr-paddleocr-routes.json").read_text(
                               encoding="utf-8"))
    patches = production_routing()
    with patches[0], patches[1], patches[2]:
        for r in contract["routes"]:
            path = (r["path"].replace("{id}", "id1")
                    .replace("{path:path}", "dir/f.txt"))
            assert imagehub._path_domain(path) == r["domain"], path
            assert imagehub._forward_target(path) == ("PLACE", None, ""), path
        # 旧外部 direct 网关相对路径不经中心转发（命名空间才是中心入口）
        for r in (x for x in ROWS
                  if x["source"] in {"ocr_gateway", "paddleocr_gateway"}):
            assert imagehub._path_domain(r["path"]) == "", r["path"]


def test_matrix_does_not_claim_p2a_or_multi_node_completion():
    assert not any(r["p2a_status"] in {"done", "complete", "enabled"}
                   for r in ROWS)
    assert not any(r["current_sid"] == "srv-d314847b"
                   for r in ROWS if r["domain"] == "TTS")
    tts_sids = {r["current_sid"] for r in ROWS
                if r["domain"] == "TTS"}
    assert tts_sids <= {"placement_selected",
                        "placement_selected_or_tts_servers",
                        "dynamic_tts_servers", "live_tts_servers",
                        "shared_cluster_objects_or_live_tts_servers",
                        "object_server_id_or_live_tts_servers", "node_local"}
    assert {r["entry"] for r in ROWS if r["domain"] == "TTS"} <= {
        "center_placement_adopt", "center_placement_adopt_or_state",
        "center_tts_state_fanout", "center_tts_data_fanout",
        "center_tts_object_origin", "node_gateway", "node_internal"}
    assert {r["current_sid"] for r in ROWS
            if r["entry"] == "center_domain_url_fallback"} == {"srv-70"}
