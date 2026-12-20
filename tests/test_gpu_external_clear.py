import types
import pytest
import app as imagehub


def _ext(cid="cid1", name="mineru-web", pid=100, gpu=0, mem=7000,
         container=True):
    return {"pid": pid, "gpu": gpu, "mem_mb": mem,
            "container": name if container else "",
            "container_id": cid if container else "", "unknown": False}


def test_clear_external_unload_success_no_stop(monkeypatch):
    calls = {"http": [], "run": []}
    seq = [[ _ext() ], [], []]

    def apps():
        return [(e["pid"], e["gpu"], e["mem_mb"])
                for e in (seq.pop(0) if seq else [])]

    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem", apps)
    monkeypatch.setattr(imagehub, "_proc_docker_container_id",
                        lambda pid: "cid1")
    monkeypatch.setattr(imagehub, "_docker_running_containers",
                        lambda: {"cid1": "mineru-web"})
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie",
                        lambda pid: False)
    monkeypatch.setattr(imagehub, "_gpu_clear_read_env_file",
                        lambda path: {"MINERU_CTRL_TOKEN": "tok",
                                      "MINERU_CTRL_LISTEN_PORT": "5555"})
    monkeypatch.setattr(imagehub, "_gpu_http_json",
                        lambda url, payload, headers, timeout: (
                            calls["http"].append(url) or (True, {"status": 200})))
    def fake_run(cmd, **kw):
        calls["run"].append(cmd)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(imagehub.subprocess, "run", fake_run)
    # first probe in clear + unload poll: simulate unload already freed below threshold
    seq[:] = [[ _ext(mem=7000) ], [_ext(mem=700)]]
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res["ok"] is True and res["stage"] == "unload"
    assert calls["http"] == ["http://127.0.0.1:5555/control/unload"]
    assert not calls["run"]


def test_clear_external_unload_fails_stops_container(monkeypatch):
    calls = {"http": [], "run": []}
    state = {"stopped": False}

    def apps():
        if state["stopped"]:
            return []
        return [(100, 0, 7000)]

    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem", apps)
    monkeypatch.setattr(imagehub, "_proc_docker_container_id",
                        lambda pid: "cid1")
    monkeypatch.setattr(imagehub, "_docker_running_containers",
                        lambda: {"cid1": "mineru-web"})
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie",
                        lambda pid: False)
    monkeypatch.setattr(imagehub, "_gpu_http_json",
                        lambda url, payload, headers, timeout: (
                            calls["http"].append(url) or (False, {"error": "busy"})))

    def fake_run(cmd, **kw):
        calls["run"].append(cmd)
        if "stop" in cmd:
            state["stopped"] = True
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(imagehub.subprocess, "run", fake_run)
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res["ok"] is True and res["stage"] == "stop"
    assert any("stop_container:mineru-web" in a for a in res["actions"])
    assert not any("kill_container" in a for a in res["actions"])


def test_clear_external_stop_fails_then_kills(monkeypatch):
    calls = {"run": []}
    state = {"killed": False}

    def apps():
        if state["killed"]:
            return []
        return [(100, 0, 7000)]

    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem", apps)
    monkeypatch.setattr(imagehub, "_proc_docker_container_id",
                        lambda pid: "cid1")
    monkeypatch.setattr(imagehub, "_docker_running_containers",
                        lambda: {"cid1": "mineru-web"})
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie",
                        lambda pid: False)
    monkeypatch.setattr(imagehub, "_gpu_http_json",
                        lambda *a, **k: (False, {"error": "down"}))

    def fake_run(cmd, **kw):
        calls["run"].append(cmd)
        if "kill" in cmd:
            state["killed"] = True
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(imagehub.subprocess, "run", fake_run)
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res["ok"] is True and res["stage"] == "kill"
    assert any("kill_container:mineru-web" in a for a in res["actions"])
    assert calls["run"][-1][1] == "kill"


def test_clear_external_ignores_aster_managed_processes(monkeypatch):
    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem",
                        lambda: [(200, 0, 8000), (201, 0, 500)])
    monkeypatch.setattr(imagehub, "_proc_docker_container_id",
                        lambda pid: "cid-img" if pid == 200 else "")
    monkeypatch.setattr(imagehub, "_docker_running_containers",
                        lambda: {"cid-img": "imagehub-h3t-g0"})
    monkeypatch.setattr(imagehub, "_read_proc_argv",
                        lambda pid: ["python", "-m", "tts_multi.workers.moss"])
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie", lambda pid: False)
    ran = []
    monkeypatch.setattr(imagehub.subprocess, "run",
                        lambda *a, **k: ran.append(a))
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res == {"ok": True, "actions": []}
    assert not ran


def test_clear_external_probe_unavailable_skip(monkeypatch):
    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem", lambda: None)
    res = imagehub._gpu_clear_unleased_external([0])
    assert res["ok"] is True and res["skipped"] == "probe_unavailable"


def test_clear_external_non_container_term_then_kill(monkeypatch):
    state = {"killed": False}

    def apps():
        if state["killed"]:
            return []
        return [(300, 0, 5000)]

    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem", apps)
    monkeypatch.setattr(imagehub, "_proc_docker_container_id", lambda pid: "")
    monkeypatch.setattr(imagehub, "_docker_running_containers", lambda: {})
    monkeypatch.setattr(imagehub, "_read_proc_argv",
                        lambda pid: ["python", "some_external.py"])
    monkeypatch.setattr(imagehub, "_proc_starttime", lambda pid: 12345)
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie", lambda pid: False)
    killed = []
    monkeypatch.setattr(imagehub, "_gpu_pidfd_open", lambda pid: 990)
    monkeypatch.setattr(imagehub.os, "close", lambda fd: None)

    def fake_send(fd, sig):
        killed.append((300, sig))
        if sig == imagehub.signal.SIGKILL:
            state["killed"] = True

    monkeypatch.setattr(imagehub.signal, "pidfd_send_signal", fake_send,
                        raising=False)
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res["ok"] is True and res["stage"] == "kill"
    sigs = [s for _, s in killed]
    assert imagehub.signal.SIGTERM in sigs
    assert imagehub.signal.SIGKILL in sigs


def test_gpu_clear_for_lease_raises_503_on_failure(monkeypatch):
    monkeypatch.setattr(imagehub, "_gpu_clear_unleased_external",
                        lambda gpus: {"ok": False, "detail": "stuck"})
    monkeypatch.setattr(imagehub, "_gpu_active_lease_domains", lambda g: set())
    monkeypatch.setattr(imagehub, "_GPU_LAST_DOMAIN", {})
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._gpu_clear_for_lease([0], domain="TTS")
    assert ei.value.status_code == 503


def test_gpu_clear_for_lease_skips_same_domain_and_existing_lease(monkeypatch):
    called = []
    monkeypatch.setattr(imagehub, "_gpu_clear_unleased_external",
                        lambda gpus: called.append(list(gpus)) or {"ok": True})
    monkeypatch.setattr(imagehub, "_GPU_LAST_DOMAIN", {})
    monkeypatch.setattr(imagehub, "_gpu_active_lease_domains", lambda g: set())
    r1 = imagehub._gpu_clear_for_lease([0], domain="TTS")
    self1 = imagehub._GPU_LAST_DOMAIN.get(0)
    r2 = imagehub._gpu_clear_for_lease([0], domain="TTS")
    assert self1 == "TTS" and r1.get("ok") and r2.get("skipped") == "same_domain"
    assert called == [[0]]
    # 域切换才清
    r3 = imagehub._gpu_clear_for_lease([0], domain="IMG")
    assert r3.get("ok") and len(called) == 2
    # 已有其它域活跃租约不清缓存（清除同域记录模拟跨域前状态）
    imagehub._GPU_LAST_DOMAIN.clear()
    monkeypatch.setattr(imagehub, "_gpu_active_lease_domains",
                        lambda g: {"TTS"})
    r4 = imagehub._gpu_clear_for_lease([0], domain="IMG")
    assert r4.get("skipped") == "existing_other_lease"
    assert len(called) == 2


def test_clear_external_probe_unavailable_fail_closed_on_gpu_host(monkeypatch):
    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem", lambda: None)
    monkeypatch.setattr(imagehub, "_gpu_probe_required", lambda: True)
    res = imagehub._gpu_clear_unleased_external([0])
    assert res["ok"] is False
    assert "探针不可用" in res["detail"]


def test_image_session_restores_pending_when_gpu_clear_fails(monkeypatch):
    old = imagehub._state.get("image_pending", 0)
    imagehub._state["image_pending"] = old

    def fake_tts(*a, **k):
        with imagehub._cond:
            imagehub._state["image_pending"] = (
                imagehub._state.get("image_pending", 0) + 1)

    def fail_clear(gpus, **kw):
        raise imagehub.HTTPException(503, "clear failed")

    monkeypatch.setattr(imagehub, "_img_placement_current",
                        lambda: {"gpus": [0]})
    monkeypatch.setattr(imagehub, "_asr_release_for_image_scoped",
                        lambda gpus: None)
    monkeypatch.setattr(imagehub, "_tts_release_for_image", fake_tts)
    monkeypatch.setattr(imagehub, "_gpu_clear_for_lease", fail_clear)
    try:
        with pytest.raises(imagehub.HTTPException):
            with imagehub._image_session():
                pass
        assert imagehub._state.get("image_pending", 0) == old
    finally:
        imagehub._state["image_pending"] = old


def test_clear_external_pid_identity_mismatch_skips_signal(monkeypatch):
    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem",
                        lambda: [(300, 0, 5000)])
    monkeypatch.setattr(imagehub, "_proc_docker_container_id", lambda pid: "")
    monkeypatch.setattr(imagehub, "_docker_running_containers", lambda: {})
    monkeypatch.setattr(imagehub, "_proc_starttime", lambda pid: 111)
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie", lambda pid: False)
    calls = {"n": 0}

    def argv(pid):
        calls["n"] += 1
        # 首次探测为 external；之后每次读取都变化（模拟 PID 复用）
        return ["python", "external.py"] if calls["n"] == 1 else [
            "python", f"other{calls['n']}.py"]

    monkeypatch.setattr(imagehub, "_read_proc_argv", argv)
    killed = []
    monkeypatch.setattr(imagehub.os, "kill",
                        lambda pid, sig: killed.append((pid, sig)))
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res["ok"] is False
    assert not killed
    assert any("skip_identity" in a for a in res["actions"])


def test_k6_and_aster_argv_recognized_as_managed():
    assert imagehub._gpu_proc_is_aster_managed(
        ["python", "-m", "uvicorn", "kandinsky6_service:app",
         "--port", "5574"]) is True
    assert imagehub._gpu_proc_is_aster_managed(
        ["python", "/opt/ComfyUI/main.py"]) is True
    assert imagehub._gpu_proc_is_aster_managed(
        ["python", "/opt/vLLM/imagehub/0_imagehub.py"]) is True
    assert imagehub._gpu_proc_is_aster_managed(
        ["python", "-m", "uvicorn", "app:app"]) is False
    assert imagehub._gpu_proc_is_aster_managed(
        ["python", "some_external.py"]) is False


def test_protected_vllm_process_not_killed_and_fails_closed(monkeypatch):
    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem",
                        lambda: [(400, 0, 8000)])
    monkeypatch.setattr(imagehub, "_proc_docker_container_id", lambda pid: "")
    monkeypatch.setattr(imagehub, "_docker_running_containers", lambda: {})
    monkeypatch.setattr(imagehub, "_proc_starttime", lambda pid: 222)
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie", lambda pid: False)
    monkeypatch.setattr(imagehub, "_read_proc_argv",
                        lambda pid: ["python", "-m", "vllm.entrypoints.openai.api_server"])
    killed = []
    monkeypatch.setattr(imagehub, "_gpu_signal_pid",
                        lambda e, sig: killed.append((e.get("pid"), sig)) or "ok")
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res["ok"] is False
    assert not killed
    assert any("skip_unknown" in a for a in res["actions"])


def test_gpu_parse_loopback_listen_rejects_non_loopback():
    assert imagehub._gpu_parse_loopback_listen("127.0.0.1:7870") == (
        "127.0.0.1", 7870)
    assert imagehub._gpu_parse_loopback_listen("0.0.0.0:7870") is None
    assert imagehub._gpu_parse_loopback_listen(
        "127.0.0.1:7870/path") is None
    assert imagehub._gpu_parse_loopback_listen(
        "user@127.0.0.1:7870") is None


def test_clear_external_unrecognized_container_is_protected(monkeypatch):
    """未知/共享容器（如 vLLM）不得被 stop/kill；fail-closed 报告残留。"""
    state = {"stopped": False, "killed": False}

    def fake_run(cmd, *a, **k):
        if "stop" in cmd:
            state["stopped"] = True
        if "kill" in cmd:
            state["killed"] = True
        raise AssertionError("不得操作未知容器")

    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem",
                        lambda: [(500, 0, 7000)])
    monkeypatch.setattr(imagehub, "_proc_docker_container_id",
                        lambda pid: "cid-vllm")
    monkeypatch.setattr(imagehub, "_docker_running_containers",
                        lambda: {"cid-vllm": "vllm-qwen36"})
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie",
                        lambda pid: False)
    monkeypatch.setattr(imagehub.subprocess, "run", fake_run)
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res["ok"] is False
    assert not state["stopped"] and not state["killed"]
