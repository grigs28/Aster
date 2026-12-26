"""LLM 域模型行 schema 测试（C1/C2）。"""
import pytest

import llm_schema

ALLOWED = [0, 1, 2, 3]


def _valid(**over):
    row = {"enabled": True, "unit": "qwen.service", "kind": "vllm",
           "gpus": [2, 3], "port": 8001, "concurrency": 8}
    row.update(over)
    return row


def test_module_constants():
    assert llm_schema.DOMAIN == "LLM"
    assert llm_schema.KINDS == ("vllm", "other")
    assert llm_schema.UNIT_DIR == "/etc/systemd/system"
    assert isinstance(llm_schema.DENY_PATHS, frozenset)


def test_clean_row_output_shape():
    row = llm_schema.clean_row("m1", _valid(gpus=[3, 2]), ALLOWED)
    assert row == {
        "enabled": True,
        "unit": "qwen.service",
        "kind": "vllm",
        "gpus": [2, 3],
        "port": 8001,
        "concurrency": 8,
        "health_path": "/health",
        "cards": 2,
        "workers": 4,
        "workers_map": {"2": 4, "3": 4},
    }


def test_clean_row_gpus_dedupe_and_ceil_workers():
    row = llm_schema.clean_row("m1", _valid(gpus=[3, 2, 3]), ALLOWED)
    assert row["gpus"] == [2, 3]
    assert row["cards"] == 2
    row = llm_schema.clean_row(
        "m2", _valid(gpus=[0, 1, 2], concurrency=4), ALLOWED)
    assert row["cards"] == 3
    assert row["workers"] == 2
    assert row["workers_map"] == {"0": 2, "1": 2, "2": 2}


def test_clean_row_custom_health_path_and_other_kind():
    row = llm_schema.clean_row(
        "m1", _valid(kind="other", health_path="/ready"), ALLOWED)
    assert row["kind"] == "other"
    assert row["health_path"] == "/ready"
    row = llm_schema.clean_row(
        "m1", _valid(unit="my-unit"), ALLOWED)
    assert row["unit"] == "my-unit.service"


@pytest.mark.parametrize("raw,expected", [
    ("qwen", "qwen.service"),
    ("qwen.service", "qwen.service"),
    ("Qwen_Qwen3-Embedding-4B", "Qwen_Qwen3-Embedding-4B.service"),
    ("lued_Qwen3.8-27B-INT8-W8A16-MTP-2x.service",
     "lued_Qwen3.8-27B-INT8-W8A16-MTP-2x.service"),
])
def test_normalize_unit_ok(raw, expected):
    assert llm_schema.normalize_unit(raw) == expected


@pytest.mark.parametrize("raw", [
    None, 123, "", " ", "a/b", "/a", "a..b", "..", "-a", ".a",
    "a" * 121, "a" * 113 + ".service", "a b", "a\nb",
])
def test_normalize_unit_invalid(raw):
    assert llm_schema.normalize_unit(raw) is None


@pytest.mark.parametrize("unit", [
    "a/b.service", "/a.service", "a..b", "-a", ".a", "a" * 121,
    "", None, 5,
])
def test_clean_row_invalid_unit_raises(unit):
    with pytest.raises(ValueError):
        llm_schema.clean_row("m1", _valid(unit=unit), ALLOWED)


@pytest.mark.parametrize("over", [
    {"kind": "vLLM"},
    {"kind": ""},
    {"kind": None},
    {"port": 0},
    {"port": 65536},
    {"port": -1},
    {"port": True},
    {"port": "8001"},
    {"gpus": []},
    {"gpus": [9]},
    {"gpus": [0, 9]},
    {"gpus": "0"},
    {"gpus": [True]},
    {"gpus": None},
    {"concurrency": 0},
    {"concurrency": -1},
    {"concurrency": True},
    {"concurrency": "4"},
    {"enabled": "yes"},
    {"enabled": 1},
    {"enabled": None},
    {"health_path": ""},
    {"health_path": "health"},
    {"health_path": 5},
    {"unit": None},
])
def test_clean_row_invalid_field_raises(over):
    with pytest.raises(ValueError):
        llm_schema.clean_row("m1", _valid(**over), ALLOWED)


def test_clean_row_requires_enabled():
    raw = _valid()
    raw.pop("enabled")
    with pytest.raises(ValueError):
        llm_schema.clean_row("m1", raw, ALLOWED)


@pytest.mark.parametrize("over", [
    {"unknown": 1},
    {"workers": 4},
    {"cards": 2},
    {"workers_map": {"2": 4}},
])
def test_clean_row_unknown_key_raises(over):
    with pytest.raises(ValueError):
        llm_schema.clean_row("m1", _valid(**over), ALLOWED)


@pytest.mark.parametrize("raw", [None, [], "x", 5])
def test_clean_row_non_object_raises(raw):
    with pytest.raises(ValueError):
        llm_schema.clean_row("m1", raw, ALLOWED)


@pytest.mark.parametrize("model", [
    "", "-m", ".m", "a/b", "a" * 129, "m 1", None, 5,
])
def test_clean_row_bad_model_name_raises(model):
    with pytest.raises(ValueError):
        llm_schema.clean_row(model, _valid(), ALLOWED)


def test_clean_models_ok_and_empty():
    assert llm_schema.clean_models({}, ALLOWED) == {}
    out = llm_schema.clean_models({
        "m1": _valid(unit="a.service", port=8001, gpus=[2, 3]),
        "m2": _valid(unit="b", port=8002, gpus=[0], concurrency=1),
    }, ALLOWED)
    assert set(out) == {"m1", "m2"}
    assert out["m1"]["unit"] == "a.service"
    assert out["m1"]["workers"] == 4
    assert out["m2"]["unit"] == "b.service"
    assert out["m2"]["workers_map"] == {"0": 1}


@pytest.mark.parametrize("raw", [None, [], "x", 5])
def test_clean_models_non_object_raises(raw):
    with pytest.raises(ValueError):
        llm_schema.clean_models(raw, ALLOWED)


def test_clean_models_duplicate_unit_raises():
    with pytest.raises(ValueError):
        llm_schema.clean_models({
            "m1": _valid(unit="a.service", port=8001),
            "m2": _valid(unit="a", port=8002),
        }, ALLOWED)


def test_clean_models_duplicate_port_raises():
    with pytest.raises(ValueError):
        llm_schema.clean_models({
            "m1": _valid(unit="a.service", port=8001),
            "m2": _valid(unit="b.service", port=8001),
        }, ALLOWED)


def test_clean_models_invalid_row_raises():
    with pytest.raises(ValueError):
        llm_schema.clean_models({
            "m1": _valid(unit="a.service", port=8001),
            "m2": _valid(unit="b.service", port=8002, gpus=[9]),
        }, ALLOWED)


def test_configured_models_only_enabled_rows():
    servers = [
        {"id": "s1", "domains": {"LLM": {"enabled": True, "models": {
            "m1": {"enabled": True, "unit": "a.service"},
            "m2": {"enabled": False, "unit": "b.service"},
        }}}},
        {"id": "s2", "domains": {"LLM": {"enabled": True, "models": {
            "m3": {"enabled": True, "unit": "c.service"},
        }}}},
        {"id": "s3", "domains": {"IMG": {"enabled": True, "models": {
            "qwen": {"enabled": True}}}}},
        {"id": "s4"},
        None,
        {"id": "s5", "domains": {"LLM": {"models": {"m4": {}, "m5": "x"}}}},
    ]
    assert llm_schema.configured_models(servers) == {"m1", "m3"}


def test_path_denied_exact_match():
    assert llm_schema.path_denied("/load") is True
    assert llm_schema.path_denied("/load?x=1") is True
    assert llm_schema.path_denied("/sleep") is True
    assert llm_schema.path_denied("/scale_elastic_ep") is True
    assert llm_schema.path_denied("/v1/chat/completions") is False
    assert llm_schema.path_denied("/health") is False
    assert llm_schema.path_denied("/metrics") is False
    assert llm_schema.path_denied("/load/") is False
    assert llm_schema.path_denied("/v1/load") is False
    assert llm_schema.path_denied("") is False
    assert llm_schema.path_denied(None) is False


def test_deny_paths_initial_values():
    expected = {
        "/load", "/unload", "/sleep", "/wake_up", "/reset_prefix_cache",
        "/reset_mm_cache", "/collective_rpc", "/scale_elastic_ep",
        "/init_comm_state", "/apply_model", "/add_speculative_adapters",
        "/register_model", "/unregister_model", "/save_sharded_state",
        "/migrate_sharded_state", "/reinit_distributed_env", "/update_config",
        "/start_profile", "/stop_profile", "/cpu_offload",
    }
    assert llm_schema.DENY_PATHS == frozenset(expected)
