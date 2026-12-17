"""IMG/VID/TTS 组配置校验、节点依赖 preflight 与组级心跳口径。

覆盖 2026-12-17 组租卡规则 Task A / 心跳能力口径的最小实现：
- TTS cards 固定 1；h3v/k6 cards 固定 1；h3ray 启用行 cards=2；
- 多卡 IMG 模型（qwen/moss/edit）单卡配置保留为无候选状态，不拒绝；
- _model_ready 检查真实可执行依赖（h3 二进制、tela/raylight 镜像、直连 app/cwd、k6 cwd）；
- 无 ComfyUI 能力的本机不合成 comfy-only 组，心跳 available=false；
- IMG/VID 心跳 active/queue/oldest 仅归属实际加载组，不重复写入多组。
"""

import copy
import json
import os
import time

import pytest
from fastapi import HTTPException

import app as imagehub
import placement


@pytest.fixture(autouse=True)
def _reset_preflight_caches(monkeypatch):
    monkeypatch.setattr(imagehub, "_DOCKER_IMAGE_CACHE", {})
    yield


def _write(path, text="x", executable=False):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    if executable:
        os.chmod(path, 0o755)
    return path


# ---------------------------------------------------------------------------
# 配置校验
# ---------------------------------------------------------------------------

def test_tts_cards_normalized_to_one_for_raw_and_base_rows():
    out = imagehub._clean_tts_models(
        {"cosyvoice3": {"gpus": [0, 1], "workers": 1, "cards": 2,
                        "concurrency": 1}},
        allowed_gpus=[0, 1], base={})
    assert out["cosyvoice3"]["cards"] == 1
    assert out["cosyvoice3"]["gpus"] == [0, 1]

    out2 = imagehub._clean_tts_models(
        {}, allowed_gpus=[0, 1],
        base={"indextts2": {"gpus": [0], "workers": 1, "cards": 2,
                            "concurrency": 2}})
    assert out2["indextts2"]["cards"] == 1


def test_vid_pool_cards_normalized_to_one():
    out = imagehub._clean_img_models(
        {"h3v": {"gpus": [0, 1], "workers": 1, "cards": 2,
                 "concurrency": 2},
         "k6": {"gpus": [0, 1], "workers": 1, "cards": 2,
                "concurrency": 2},
         "h3t": {"gpus": [0, 1], "workers": 1, "cards": 2,
                 "concurrency": 2}},
        allowed_gpus=[0, 1])
    assert out["h3v"]["cards"] == 1
    assert out["k6"]["cards"] == 1
    assert out["h3t"]["cards"] == 1
    # gpus 1~2 / 1~4 既有范围保持
    assert out["h3v"]["gpus"] == [0, 1]
    assert out["k6"]["gpus"] == [0, 1]


def test_h3ray_enabled_requires_cards_two_and_disabled_stays_lenient():
    out = imagehub._clean_img_models(
        {"h3ray": {"enabled": True, "gpus": [0, 1], "workers": 1,
                   "cards": 2}}, allowed_gpus=[0, 1])
    assert out["h3ray"]["cards"] == 2
    # 缺省 cards 仍按双卡推导为 2
    legacy = imagehub._clean_img_models(
        {"h3ray": {"gpus": [0, 1], "workers": 1}}, allowed_gpus=[0, 1])
    assert legacy["h3ray"]["cards"] == 2

    with pytest.raises(HTTPException) as ei:
        imagehub._clean_img_models(
            {"h3ray": {"enabled": True, "gpus": [0, 1], "workers": 1,
                       "cards": 1}}, allowed_gpus=[0, 1])
    assert ei.value.status_code == 400
    assert "cards=2" in str(ei.value.detail)
    with pytest.raises(HTTPException) as ei:
        imagehub._clean_img_models(
            {"h3ray": {"gpus": [0, 1], "workers": 1, "cards": 1}},
            allowed_gpus=[0, 1])
    assert ei.value.status_code == 400
    assert "cards=2" in str(ei.value.detail)

    # 禁用行放宽：卡数/受管范围/workers_map 不严格拒绝
    disabled = imagehub._clean_img_models(
        {"h3ray": {"enabled": False, "gpus": [0], "workers": 1,
                   "cards": 1, "workers_map": {"9": 2, "0": 1}}},
        allowed_gpus=[0, 1])
    assert disabled["h3ray"]["enabled"] is False
    assert disabled["h3ray"]["gpus"] == [0]


def test_multi_card_img_models_with_single_gpu_are_kept():
    """71 既有 qwen/moss/edit gpus=[0]、cards=2 是允许状态（无组候选）。"""
    for m in ("qwen", "moss", "edit"):
        out = imagehub._clean_img_models(
            {m: {"enabled": True, "gpus": [0], "workers": 1, "cards": 2,
                 "concurrency": 1}}, allowed_gpus=[0])
        assert out[m]["gpus"] == [0]
        assert out[m]["cards"] == 2
        assert placement.group_candidates(out, "IMG", m, [0]) == []


# ---------------------------------------------------------------------------
# _model_ready preflight
# ---------------------------------------------------------------------------

def test_model_ready_h3_requires_executable_binary_and_needs(monkeypatch,
                                                             tmp_path):
    binp = _write(str(tmp_path / "sd-server"), "bin", executable=True)
    weight = _write(str(tmp_path / "h3.gguf"))
    monkeypatch.setattr(imagehub, "_SD_CPP_SERVER", binp)
    monkeypatch.setitem(
        imagehub.SERVICES, "h3",
        dict(imagehub.SERVICES["h3"], needs=[weight]))
    assert imagehub._model_ready("h3") is True
    os.chmod(binp, 0o644)
    assert imagehub._model_ready("h3") is False
    os.chmod(binp, 0o755)
    os.remove(weight)
    assert imagehub._model_ready("h3") is False
    _write(weight)
    os.remove(binp)
    assert imagehub._model_ready("h3") is False


def test_model_ready_tela_and_raylight_require_docker_images(monkeypatch,
                                                             tmp_path):
    weight = _write(str(tmp_path / "w.safetensors"))
    for key in ("h3t", "h3v", "h3v2", "h3ray"):
        monkeypatch.setitem(
            imagehub.SERVICES, key,
            dict(imagehub.SERVICES[key], needs=[weight]))
    calls = []

    def fake_docker(image, *args, **kwargs):
        calls.append(image)
        return image == imagehub._TELA_IMAGE

    monkeypatch.setattr(imagehub, "_docker_image_present", fake_docker)
    assert imagehub._model_ready("h3t") is True
    assert imagehub._model_ready("h3v") is True
    assert imagehub._model_ready("h3ray") is False
    assert imagehub._TELA_IMAGE in calls
    assert imagehub._RAYLIGHT_IMAGE in calls

    monkeypatch.setattr(imagehub, "_docker_image_present",
                        lambda image, *a, **k: True)
    assert imagehub._model_ready("h3ray") is True


def test_model_ready_direct_service_checks_cwd_app_and_needs(monkeypatch,
                                                             tmp_path):
    cwd = tmp_path / "svc"
    cwd.mkdir()
    weight = _write(str(cwd / "model_index.json"))
    app_file = _write(str(cwd / "fake_zimage_server.py"))
    monkeypatch.setitem(
        imagehub.SERVICES, "zimage",
        dict(imagehub.SERVICES["zimage"], cwd=str(cwd), needs=[weight],
             app="fake_zimage_server:app"))
    assert imagehub._model_ready("zimage") is True
    os.remove(app_file)
    assert imagehub._model_ready("zimage") is False
    _write(app_file)
    os.remove(weight)
    assert imagehub._model_ready("zimage") is False
    _write(weight)
    monkeypatch.setitem(
        imagehub.SERVICES, "zimage",
        dict(imagehub.SERVICES["zimage"], cwd=str(tmp_path / "missing"),
             needs=[weight], app="fake_zimage_server:app"))
    assert imagehub._model_ready("zimage") is False


def test_model_ready_k6_requires_cwd_and_needs(monkeypatch, tmp_path):
    weight = _write(str(tmp_path / "model_index.json"))
    monkeypatch.setitem(
        imagehub.SERVICES, "k6",
        dict(imagehub.SERVICES["k6"], cwd=str(tmp_path / "missing-k6"),
             needs=[weight]))
    assert imagehub._model_ready("k6") is False
    monkeypatch.setitem(
        imagehub.SERVICES, "k6",
        dict(imagehub.SERVICES["k6"], cwd=str(tmp_path), needs=[weight]))
    assert imagehub._model_ready("k6") is True


def test_docker_image_present_cached_and_fail_closed(monkeypatch):
    calls = []

    class _R:
        returncode = 0

    def fake_run(cmd, *args, **kwargs):
        calls.append(list(cmd))
        return _R()

    monkeypatch.setattr(imagehub.subprocess, "run", fake_run)
    assert imagehub._docker_image_present("tela:test") is True
    assert imagehub._docker_image_present("tela:test") is True
    assert len(calls) == 1
    assert calls[0][:3] == ["docker", "image", "inspect"]

    monkeypatch.setattr(imagehub, "_DOCKER_IMAGE_CACHE", {})

    def boom(*args, **kwargs):
        raise OSError("docker unavailable")

    monkeypatch.setattr(imagehub.subprocess, "run", boom)
    assert imagehub._docker_image_present("raylight:test") is False
    # 失败也缓存，避免每次心跳重复调用
    assert imagehub._docker_image_present("raylight:test") is False


def test_docker_image_deadline_budget_and_short_negative_cache(monkeypatch):
    monkeypatch.setattr(imagehub, "_DOCKER_IMAGE_CACHE", {})

    def forbidden(*args, **kwargs):
        raise AssertionError("deadline 已过不应调用 docker")

    monkeypatch.setattr(imagehub.subprocess, "run", forbidden)
    with imagehub._preflight_deadline(10.0, lambda: 10.5):
        assert imagehub._docker_image_present("tela:deadline") is False
    assert "tela:deadline" not in imagehub._DOCKER_IMAGE_CACHE

    class _R0:
        returncode = 1

    monkeypatch.setattr(imagehub.subprocess, "run",
                        lambda *a, **k: _R0())
    assert imagehub._docker_image_present("neg:img") is False
    assert imagehub._DOCKER_IMAGE_NEG_TTL_S < imagehub._DOCKER_IMAGE_TTL_S
    ts, ok = imagehub._DOCKER_IMAGE_CACHE["neg:img"]
    assert ok is False
    imagehub._DOCKER_IMAGE_CACHE["neg:img"] = (
        ts - imagehub._DOCKER_IMAGE_NEG_TTL_S - 1.0, ok)

    class _R1:
        returncode = 0

    monkeypatch.setattr(imagehub.subprocess, "run",
                        lambda *a, **k: _R1())
    assert imagehub._docker_image_present("neg:img") is True


def test_load_settings_normalizes_old_pool_cards(tmp_path, monkeypatch):
    old = {"img_models": {
        "h3v": {"gpus": [0, 1], "workers": 1, "cards": 2,
                "concurrency": 2},
        "k6": {"gpus": [0, 1], "workers": 1, "cards": 2,
               "concurrency": 2},
        "h3t": {"gpus": [0, 1], "workers": 1, "cards": 2,
                "concurrency": 2},
        "h3ray": {"enabled": True, "gpus": [0, 1], "workers": 1,
                  "cards": 1, "concurrency": 1},
        "moss": {"enabled": True, "gpus": [0], "workers": 1, "cards": 2,
                 "concurrency": 1},
    }}
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(old), encoding="utf-8")
    monkeypatch.setattr(imagehub, "SETTINGS_FILE", str(path))
    loaded = imagehub._load_settings()
    img = loaded["img_models"]
    assert img["h3v"]["cards"] == 1
    assert img["k6"]["cards"] == 1
    assert img["h3t"]["cards"] == 1
    assert img["h3ray"]["cards"] == 2
    assert img["moss"]["cards"] == 2 and img["moss"]["gpus"] == [0]

    # 禁用 h3ray 行保持语义/形状，不强制改造
    disabled = imagehub._normalize_img_model_cards({
        "h3ray": {"enabled": False, "gpus": [0], "cards": 1}})
    assert disabled["h3ray"]["enabled"] is False
    assert disabled["h3ray"]["cards"] == 1
    assert disabled["h3ray"]["gpus"] == [0]


def test_local_server_cfg_normalizes_old_pool_cards(monkeypatch):
    _set_local_img(monkeypatch, {
        "h3v": {"enabled": True, "gpus": [0, 1], "workers": 1,
                "cards": 2, "concurrency": 2},
        "k6": {"enabled": True, "gpus": [0, 1], "workers": 1,
               "cards": 2, "concurrency": 2},
        "h3t": {"enabled": True, "gpus": [0, 1], "workers": 1,
                "cards": 2, "concurrency": 2},
        "moss": {"enabled": True, "gpus": [0], "workers": 1,
                 "cards": 2, "concurrency": 1},
    })
    cfg = imagehub._cluster_local_server_cfg()
    img = cfg["domains"]["IMG"]["models"]
    vid = cfg["domains"]["VID"]["models"]
    assert img["h3t"]["cards"] == 1
    assert vid["h3v"]["cards"] == 1
    assert vid["k6"]["cards"] == 1
    assert img["moss"]["cards"] == 2 and img["moss"]["gpus"] == [0]
    groups = placement.group_candidates(cfg, "VID", "h3v", None)
    assert len(groups) == 2
    assert all(g["cards"] == 1 for g in groups)


def test_center_old_server_config_normalizes_cards(monkeypatch):
    old_srv = {
        "id": "srv-old", "enabled": True,
        "gpus_cached": [0, 1], "managed_gpus_cached": [0, 1],
        "gpus_cached_at": time.time(), "reserved_gpus": [],
        "domains": {
            "VID": {"enabled": True, "managed": True, "models": {
                "h3v": {"enabled": True, "gpus": [0, 1], "workers": 1,
                        "cards": 2, "concurrency": 2},
                "h3ray": {"enabled": True, "gpus": [0, 1], "workers": 1,
                          "cards": 1, "concurrency": 1},
            }},
            "IMG": {"enabled": True, "managed": True, "models": {
                "h3t": {"enabled": True, "gpus": [0, 1], "workers": 1,
                        "cards": 2, "concurrency": 2},
                "moss": {"enabled": True, "gpus": [0], "workers": 1,
                         "cards": 2, "concurrency": 1},
            }},
        },
    }
    monkeypatch.setitem(imagehub._settings, "servers", [old_srv])
    monkeypatch.setitem(imagehub._settings, "img_models", {})
    monkeypatch.setattr(imagehub, "_comfy_capable", lambda: False)
    entries = dict(imagehub._cluster_server_entries())
    srv = entries["srv-old"]
    assert srv["domains"]["VID"]["models"]["h3v"]["cards"] == 1
    assert srv["domains"]["VID"]["models"]["h3ray"]["cards"] == 2
    assert srv["domains"]["IMG"]["models"]["h3t"]["cards"] == 1
    assert srv["domains"]["IMG"]["models"]["moss"]["cards"] == 2
    assert srv["domains"]["IMG"]["models"]["moss"]["gpus"] == [0]
    groups = placement.group_candidates(srv, "VID", "h3v", None)
    assert len(groups) == 2 and all(g["cards"] == 1 for g in groups)

    payload = imagehub._cluster_config_payload(old_srv)
    assert payload["domains"]["VID"]["models"]["h3v"]["cards"] == 1
    assert payload["domains"]["VID"]["models"]["h3ray"]["cards"] == 2
    assert payload["domains"]["IMG"]["models"]["h3t"]["cards"] == 1
    shapes = imagehub._cluster_domain_shapes(old_srv)
    vid_shape = [s for s in shapes if s["domain"] == "VID"][0]
    assert vid_shape["models"]["h3v"]["cards"] == 1
    assert vid_shape["models"]["h3ray"]["cards"] == 2


def test_comfy_capable_and_comfy_only_model_ready(monkeypatch, tmp_path):
    main = _write(str(tmp_path / "main.py"), "print(1)")
    monkeypatch.setattr(imagehub, "_COMFY_MAIN", main)
    assert imagehub._comfy_capable() is True
    weight = _write(str(tmp_path / "w.safetensors"))
    monkeypatch.setitem(
        imagehub.MODELS, "flux2klein",
        dict(imagehub.MODELS["flux2klein"], needs=[weight]))
    assert imagehub._model_ready("flux2klein") is True
    os.remove(main)
    assert imagehub._comfy_capable() is False
    assert imagehub._model_ready("flux2klein") is False


def test_enrich_local_comfy_only_requires_capability(monkeypatch):
    cfg = {
        "id": "local",
        "domains": {"IMG": {
            "enabled": True, "managed": True,
            "models": {"qwen": {"enabled": True, "gpus": [0, 1],
                                "workers": 1, "cards": 2,
                                "concurrency": 1}},
            "model_enabled": {"qwen": True, "flux2klein": True},
        }},
    }
    monkeypatch.setattr(imagehub, "_comfy_capable", lambda: False)
    out = imagehub._enrich_comfy_only_img_cfg(copy.deepcopy(cfg))
    assert "flux2klein" not in out["domains"]["IMG"]["models"]

    monkeypatch.setattr(imagehub, "_comfy_capable", lambda: True)
    out2 = imagehub._enrich_comfy_only_img_cfg(copy.deepcopy(cfg))
    assert out2["domains"]["IMG"]["models"]["flux2klein"]["gpus"] == [0, 1]

    # 中心对远端服务器的形状合成不受中心本机能力影响
    monkeypatch.setattr(imagehub, "_comfy_capable", lambda: False)
    remote = copy.deepcopy(cfg)
    remote["id"] = "srv-a"
    out3 = imagehub._enrich_comfy_only_img_cfg(remote)
    assert "flux2klein" in out3["domains"]["IMG"]["models"]


# ---------------------------------------------------------------------------
# 心跳：可用性与组级 active/queue/oldest
# ---------------------------------------------------------------------------

def _set_local_img(monkeypatch, img_models, domain="IMG"):
    monkeypatch.setitem(imagehub._settings, "img_models", img_models)
    monkeypatch.setitem(imagehub._settings, "local_domains",
                        {"IMG": True, "VID": True})
    monkeypatch.setitem(imagehub._settings, "reserved_gpus", [])
    monkeypatch.setitem(imagehub._settings, "model_enabled", {})
    monkeypatch.setattr(imagehub, "_SERVICE_GPUS", {})
    monkeypatch.setattr(imagehub, "_svc_alive_cached", lambda _k: False)
    monkeypatch.setattr(imagehub, "_comfy_running", lambda timeout=2: False)
    monkeypatch.setitem(imagehub._state, "loaded", None)


def test_img_heartbeat_available_requires_preflight(monkeypatch):
    _set_local_img(monkeypatch, {
        "zimage": {"enabled": True, "gpus": [0], "workers": 1, "cards": 1},
    })
    monkeypatch.setattr(imagehub, "_model_ready", lambda _m: False)
    entries = imagehub._node_obs_img_models("IMG", sched_targets={})
    assert len(entries) == 1
    assert entries[0]["available"] is False
    assert entries[0]["loaded"] is False
    assert entries[0]["actual_gpus"] == []

    monkeypatch.setattr(imagehub, "_model_ready", lambda _m: True)
    entries2 = imagehub._node_obs_img_models("IMG", sched_targets={})
    assert entries2[0]["available"] is True

    # 预检异常 fail-closed，不崩溃
    def boom(_m):
        raise RuntimeError("preflight failed")

    monkeypatch.setattr(imagehub, "_model_ready", boom)
    entries3 = imagehub._node_obs_img_models("IMG", sched_targets={})
    assert entries3[0]["available"] is False


def test_img_heartbeat_metrics_only_on_loaded_group(monkeypatch):
    _set_local_img(monkeypatch, {
        "zimage": {"enabled": True, "gpus": [0, 1], "workers": 1,
                   "cards": 1, "workers_map": {"0": 1, "1": 1}},
    })
    monkeypatch.setattr(imagehub, "_model_ready", lambda _m: True)
    monkeypatch.setattr(imagehub, "_svc_alive_cached",
                        lambda k: k == "zimage")
    monkeypatch.setattr(imagehub, "_SERVICE_GPUS", {"zimage": [0]})
    monkeypatch.setitem(imagehub._state, "loaded", "zimage")
    targets = {"direct:zimage": {
        "active": 2, "waiting": 3, "oldest_wait_s": 4.5}}
    entries = imagehub._node_obs_img_models("IMG", sched_targets=targets)
    g0 = [e for e in entries
          if e["group_id"] == placement.make_group_id("IMG", "zimage", [0])][0]
    g1 = [e for e in entries
          if e["group_id"] == placement.make_group_id("IMG", "zimage", [1])][0]
    assert g0["loaded"] is True and g0["actual_gpus"] == [0]
    assert g0["active"] == 2 and g0["queue"] == 3
    assert g0["oldest_wait_s"] == 4.5
    assert g1["loaded"] is False and g1["actual_gpus"] == []
    assert g1["active"] == 0 and g1["queue"] == 0
    assert g1["oldest_wait_s"] == 0.0
    assert len(entries) == 2
    assert len([e for e in entries if e["loaded"]]) == 1


def test_img_heartbeat_multi_loaded_groups_do_not_duplicate_metrics(
        monkeypatch):
    _set_local_img(monkeypatch, {
        "h3v": {"enabled": True, "gpus": [0, 1], "workers": 1,
                "cards": 1, "workers_map": {"0": 1, "1": 1}},
    }, domain="VID")
    monkeypatch.setattr(imagehub, "_model_ready", lambda _m: True)
    monkeypatch.setattr(imagehub, "_svc_alive_cached",
                        lambda k: k in ("h3v", "h3v2"))
    monkeypatch.setattr(imagehub, "_SERVICE_GPUS",
                        {"h3v": [0], "h3v2": [1]})
    targets = {"direct:h3v": {
        "active": 1, "waiting": 1, "oldest_wait_s": 2.0}}
    entries = imagehub._node_obs_img_models("VID", sched_targets=targets)
    assert len(entries) == 2
    assert all(e["loaded"] is True for e in entries)
    # 模型级指标只有一组携带，不得重复写进两组
    assert sum(e["active"] for e in entries) == 1
    assert sum(e["queue"] for e in entries) == 1
    assert max(e["oldest_wait_s"] for e in entries) == 2.0
    assert min(e["oldest_wait_s"] for e in entries) == 0.0


def test_img_heartbeat_cold_multi_groups_preserve_known_queue(monkeypatch):
    _set_local_img(monkeypatch, {
        "zimage": {"enabled": True, "gpus": [0, 1], "workers": 1,
                   "cards": 1, "workers_map": {"0": 1, "1": 1}},
    })
    monkeypatch.setattr(imagehub, "_model_ready", lambda _m: True)
    targets = {"direct:zimage": {
        "active": 1, "waiting": 4, "oldest_wait_s": 6.0}}
    entries = imagehub._node_obs_img_models("IMG", sched_targets=targets)
    assert len(entries) == 2
    assert all(e["loaded"] is False for e in entries)
    # 无 loaded 组不得把已知指标伪造为 0：归到首个候选组一次，不丢不重复
    assert sum(e["active"] for e in entries) == 1
    assert sum(e["queue"] for e in entries) == 4
    assert max(e["oldest_wait_s"] for e in entries) == 6.0
    carrying = [e for e in entries if e["queue"] == 4]
    assert len(carrying) == 1
    assert carrying[0]["active"] == 1
    assert carrying[0]["oldest_wait_s"] == 6.0
    other = [e for e in entries if e is not carrying[0]]
    assert len(other) == 1
    assert other[0]["active"] == 0 and other[0]["queue"] == 0
    assert other[0]["oldest_wait_s"] == 0.0


def test_img_heartbeat_multi_loaded_attributes_by_ledger_users(monkeypatch):
    _set_local_img(monkeypatch, {
        "h3v": {"enabled": True, "gpus": [0, 1], "workers": 1,
                "cards": 1, "workers_map": {"0": 1, "1": 1}},
    }, domain="VID")
    monkeypatch.setattr(imagehub, "_model_ready", lambda _m: True)
    monkeypatch.setattr(imagehub, "_svc_alive_cached",
                        lambda k: k in ("h3v", "h3v2"))
    monkeypatch.setattr(imagehub, "_SERVICE_GPUS",
                        {"h3v": [0], "h3v2": [1]})
    gid0 = placement.make_group_id("VID", "h3v", [0])
    gid1 = placement.make_group_id("VID", "h3v", [1])
    meta1 = {"placement_id": "plc_m1", "model": "h3v",
             "group_id": gid1, "gpus": [1], "workers": 1,
             "mem_budget_mb": 0}
    plan = {"svc": "h3v", "pool": True, "gpus": [1], "slots": ["h3v2"]}
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._img_group_new_entry_locked(
            meta1, "VID", plan, "lease-m1", 1, time.time() + 1800,
            users=2, resident=True)
    try:
        targets = {"direct:h3v": {
            "active": 2, "waiting": 3, "oldest_wait_s": 4.0}}
        entries = imagehub._node_obs_img_models("VID", sched_targets=targets)
        by_gid = {e["group_id"]: e for e in entries}
        # 两组均已加载；按租约实际引用（ledger users）归属到真实负载组一次
        assert by_gid[gid0]["loaded"] is True
        assert by_gid[gid1]["loaded"] is True
        assert by_gid[gid1]["active"] == 2
        assert by_gid[gid1]["queue"] == 3
        assert by_gid[gid1]["oldest_wait_s"] == 4.0
        assert by_gid[gid0]["active"] == 0
        assert by_gid[gid0]["queue"] == 0
        assert by_gid[gid0]["oldest_wait_s"] == 0.0
    finally:
        with imagehub._IMG_GROUPS_LOCK:
            imagehub._IMG_GROUPS.pop("lease-m1", None)


def test_img_heartbeat_deadline_limits_docker_preflight(monkeypatch,
                                                        tmp_path):
    weight = _write(str(tmp_path / "w.safetensors"))
    monkeypatch.setitem(
        imagehub.SERVICES, "h3t",
        dict(imagehub.SERVICES["h3t"], needs=[weight]))
    _set_local_img(monkeypatch, {
        "h3t": {"enabled": True, "gpus": [0], "workers": 1, "cards": 1},
    })
    monkeypatch.setattr(imagehub, "_DOCKER_IMAGE_CACHE", {})
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(args)
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(imagehub.subprocess, "run", fake_run)
    entries = imagehub._node_obs_img_models(
        "IMG", sched_targets={}, deadline=10.0, clock=lambda: 11.0)
    assert calls == []
    assert len(entries) == 1
    assert entries[0]["model"] == "h3t"
    assert entries[0]["available"] is False


def test_img_heartbeat_invalid_sched_target_skips_instead_of_zero(
        monkeypatch):
    _set_local_img(monkeypatch, {
        "zimage": {"enabled": True, "gpus": [0], "workers": 1, "cards": 1},
    })
    monkeypatch.setattr(imagehub, "_model_ready", lambda _m: True)
    entries = imagehub._node_obs_img_models(
        "IMG", sched_targets={"direct:zimage": {"active": True}})
    assert [e for e in entries if e["model"] == "zimage"] == []


def test_img_heartbeat_releasing_group_not_available(monkeypatch):
    _set_local_img(monkeypatch, {
        "zimage": {"enabled": True, "gpus": [0], "workers": 1, "cards": 1},
    })
    monkeypatch.setattr(imagehub, "_model_ready", lambda _m: True)
    gid = placement.make_group_id("IMG", "zimage", [0])
    meta = {"placement_id": "plc_rel_hb", "model": "zimage",
            "group_id": gid, "gpus": [0], "workers": 1,
            "mem_budget_mb": 0}
    plan = {"svc": "zimage", "pool": False, "gpus": [0], "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._img_group_new_entry_locked(
            meta, "IMG", plan, "lease-rel-hb", 1,
            time.time() + 1800, users=0, resident=False)
        imagehub._IMG_GROUPS["lease-rel-hb"].update(
            stopping=True, releasing=True)
    try:
        entries = imagehub._node_obs_img_models("IMG", sched_targets={})
        match = [e for e in entries if e["group_id"] == gid]
        assert len(match) == 1
        assert match[0]["available"] is False
    finally:
        with imagehub._IMG_GROUPS_LOCK:
            imagehub._IMG_GROUPS.pop("lease-rel-hb", None)
