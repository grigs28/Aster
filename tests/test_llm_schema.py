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
        "workers": 1,
        "workers_map": {"2": 1, "3": 0},
    }


def test_clean_row_gpus_dedupe_and_group_worker_fixed_one():
    row = llm_schema.clean_row("m1", _valid(gpus=[3, 2, 3]), ALLOWED)
    assert row["gpus"] == [2, 3]
    assert row["cards"] == 2
    assert row["workers"] == 1
    assert row["workers_map"] == {"2": 1, "3": 0}
    row = llm_schema.clean_row(
        "m2", _valid(gpus=[0, 1, 2], concurrency=4), ALLOWED)
    assert row["cards"] == 3
    # LLM 每卡组 worker 数固定 1（整组加载 1 个模型实例），并发独立为 max num
    assert row["workers"] == 1
    assert row["concurrency"] == 4
    assert row["workers_map"] == {"0": 1, "1": 0, "2": 0}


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
    assert out["m1"]["workers"] == 1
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


def test_input_row_projects_input_keys():
    cleaned = llm_schema.clean_row(
        "m1", _valid(gpus=[2, 3]), ALLOWED)
    assert set(cleaned) - set(llm_schema.INPUT_KEYS) == {
        "cards", "workers", "workers_map"}
    row = llm_schema.input_row(cleaned)
    assert row == {
        "enabled": True,
        "unit": "qwen.service",
        "kind": "vllm",
        "gpus": [2, 3],
        "port": 8001,
        "concurrency": 8,
        "health_path": "/health",
    }
    assert set(llm_schema.input_row({
        "enabled": True, "unit": "a", "kind": "vllm", "gpus": [0],
        "port": 1, "concurrency": 1, "health_path": "/health",
        "apikey": "sk-1", "aliases": ["a1"], "cards": 99, "extra": 1,
    })) == set(llm_schema.INPUT_KEYS)
    assert llm_schema.input_row(None) is None


def test_project_input_models_keeps_other_unknown_keys():
    raw = {"m1": {
        "enabled": True, "unit": "a", "kind": "vllm", "gpus": [0],
        "port": 1, "concurrency": 1, "cards": 99, "workers": 99,
        "workers_map": {"0": 99}, "bogus": 1,
    }}
    out = llm_schema.project_input_models(raw)
    assert "cards" not in out["m1"]
    assert "workers" not in out["m1"]
    assert "workers_map" not in out["m1"]
    assert out["m1"]["bogus"] == 1
    with pytest.raises(ValueError):
        llm_schema.clean_models(out, ALLOWED)


def test_configured_models_requires_server_domain_and_row_enabled():
    servers = [
        {"id": "s1", "domains": {"LLM": {"enabled": True, "models": {
            "m1": {"enabled": True, "unit": "a.service"},
            "m2": {"enabled": False, "unit": "b.service"},
        }}}},
        {"id": "s2", "enabled": True, "domains": {"LLM": {
            "enabled": False, "models": {
                "m3": {"enabled": True, "unit": "c.service"}}}}},
        {"id": "s3", "enabled": False, "domains": {"LLM": {
            "enabled": True, "models": {
                "m4": {"enabled": True, "unit": "d.service"}}}}},
        {"id": "s4", "enabled": True, "domains": {"LLM": {"models": {
            "m5": {"enabled": True, "unit": "e.service"}}}}},
        {"id": "s5", "enabled": True, "domains": {"IMG": {
            "enabled": True, "models": {"qwen": {"enabled": True}}}}},
        None,
        {"id": "s6", "enabled": True, "domains": {"LLM": {
            "enabled": True, "models": {"m6": {"enabled": True}}}}},
        {"id": "s7", "domains": {"LLM": {"enabled": True, "models": {
            "m7": {}, "m8": "x"}}}},
    ]
    assert llm_schema.configured_models(servers) == {"m1", "m6"}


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

def test_clean_row_apikey_optional_and_validation():
    row = llm_schema.clean_row("m1", _valid(), ALLOWED)
    assert "apikey" not in row
    row = llm_schema.clean_row("m1", _valid(apikey=""), ALLOWED)
    assert "apikey" not in row
    row = llm_schema.clean_row("m1", _valid(apikey="  sk-unit-1  "), ALLOWED)
    assert row["apikey"] == "sk-unit-1"
    assert llm_schema.input_row(row)["apikey"] == "sk-unit-1"
    for bad in (123, ["x"], "x" * 513, "bad\nkey", "bad\x00key", "密钥"):
        with pytest.raises(ValueError):
            llm_schema.clean_row("m1", _valid(apikey=bad), ALLOWED)

def test_clean_row_aliases_and_configured_model_map():
    row = llm_schema.clean_row(
        "m1", _valid(aliases=["alias-a", "alias-b", "alias-a"]), ALLOWED)
    assert row["aliases"] == ["alias-a", "alias-b"]
    assert llm_schema.input_row(row)["aliases"] == ["alias-a", "alias-b"]
    row2 = llm_schema.clean_row("m1", _valid(aliases=[]), ALLOWED)
    assert "aliases" not in row2
    for bad in ("x", ["m1"], ["bad/alias"], [123],
                ["a%d" % i for i in range(17)]):
        with pytest.raises(ValueError):
            llm_schema.clean_row("m1", _valid(aliases=bad), ALLOWED)
    servers = [
        {"id": "s1", "domains": {"LLM": {"enabled": True, "models": {
            "m1": {"enabled": True, "aliases": ["a1", "a2"]},
            "m2": {"enabled": True, "aliases": ["a1", "m1"]},
            "off": {"enabled": False, "aliases": ["a3"]},
        }}}},
        {"id": "s2", "enabled": False, "domains": {"LLM": {
            "enabled": True, "models": {"m3": {"enabled": True,
                                               "aliases": ["a4"]}}}}},
    ]
    mp = llm_schema.configured_model_map(servers)
    assert mp["m1"] == "m1" and mp["m2"] == "m2"
    assert mp["a1"] == "m1"
    assert mp["a2"] == "m1"
    assert mp["m1"] == "m1" and "a3" not in mp and "a4" not in mp

def test_clean_models_rejects_alias_conflicts():
    with pytest.raises(ValueError):
        llm_schema.clean_models({
            "m1": _valid(unit="a", port=8001, gpus=[0], concurrency=1,
                         aliases=["m2"]),
            "m2": _valid(unit="b", port=8002, gpus=[1], concurrency=1),
        }, ALLOWED)
    with pytest.raises(ValueError):
        llm_schema.clean_models({
            "m1": _valid(unit="a", port=8001, gpus=[0], concurrency=1,
                         aliases=["same"]),
            "m2": _valid(unit="b", port=8002, gpus=[1], concurrency=1,
                         aliases=["same"]),
        }, ALLOWED)

