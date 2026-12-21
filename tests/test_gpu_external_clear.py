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
    monkeypatch.setattr(
        imagehub, "_gpu_clear_read_env_file",
        lambda path: {"MINERU_CTRL_TOKEN": "tok",
                      "MINERU_CTRL_LISTEN_PORT": "5555"})
    monkeypatch.setattr(imagehub, "_gpu_http_json",
                        lambda url, payload, headers, timeout: (
                            calls["http"].append(url) or (False, {
                                "status": 503,
                                "body": {"error": "unsupported_operation"}})))
    monkeypatch.setattr(imagehub, "_gpu_container_binding_ok",
                        lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_gpu_external_engine_idle",
                        lambda *a, **k: True)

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
    monkeypatch.setattr(
        imagehub, "_gpu_clear_read_env_file",
        lambda path: {"MINERU_CTRL_TOKEN": "tok",
                      "MINERU_CTRL_LISTEN_PORT": "5555"})
    monkeypatch.setattr(
        imagehub, "_gpu_http_json",
        lambda *a, **k: (False, {"status": 503, "body": {
            "error": "unsupported_operation"}}))
    monkeypatch.setattr(imagehub, "_gpu_container_binding_ok",
                        lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_gpu_external_engine_idle",
                        lambda *a, **k: True)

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


def _pa_setup(monkeypatch, apps_fn, http_fn, name="paddle-vl18-0", cid="cid-pa0"):
    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem", apps_fn)
    monkeypatch.setattr(imagehub, "_proc_docker_container_id",
                        lambda pid: cid)
    monkeypatch.setattr(imagehub, "_docker_running_containers",
                        lambda: {cid: name})
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie",
                        lambda pid: False)
    monkeypatch.setattr(
        imagehub, "_gpu_clear_read_env_file",
        lambda path: {"PADDLEOCR_CTRL_CONTROL_LISTEN": "127.0.0.1:7870",
                      "PADDLEOCR_CTRL_CONTROLLER_TOKEN_FILE": "/tmp/pa.token"})
    monkeypatch.setattr(imagehub, "_gpu_secure_read_text", lambda path: "tok")
    monkeypatch.setattr(imagehub, "_gpu_http_json", http_fn)


def test_paddle_scoped_release_gpus_only_clears_target(monkeypatch):
    state = {"cleared": False}
    calls = []

    def apps():
        if state["cleared"]:
            return [(101, 1, 7000)]      # GPU1 的 PA 容器仍在
        return [(100, 0, 7000), (101, 1, 7000)]

    def proc_cid(pid):
        return "cid-pa0" if pid == 100 else "cid-pa1"

    def http(url, payload, headers, timeout):
        calls.append((url, payload))
        state["cleared"] = True
        return True, {"status": 200, "body": {
            "status": "completed", "scoped": True, "gpus": [0]}}

    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem", apps)
    monkeypatch.setattr(imagehub, "_proc_docker_container_id", proc_cid)
    monkeypatch.setattr(imagehub, "_docker_running_containers",
                        lambda: {"cid-pa0": "paddle-vl18-0",
                                 "cid-pa1": "paddle-vl18-1"})
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie",
                        lambda pid: False)
    monkeypatch.setattr(imagehub, "_gpu_clear_read_env_file",
                        lambda path: {"PADDLEOCR_CTRL_CONTROL_LISTEN": "127.0.0.1:7870",
                                      "PADDLEOCR_CTRL_CONTROLLER_TOKEN_FILE": "/tmp/pa.token"})
    monkeypatch.setattr(imagehub, "_gpu_secure_read_text", lambda path: "tok")
    monkeypatch.setattr(imagehub, "_gpu_external_scoped_capable",
                        lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_gpu_http_json", http)
    monkeypatch.setattr(imagehub.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("scoped 成功不应 docker stop/kill")))
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res["ok"] is True and res["stage"] == "unload"
    assert calls and calls[0][0].endswith("/release")
    assert calls[0][1] == {"force": False, "gpus": [0]}
    assert not any("skip:other_gpu_active" in a for a in res["actions"])


def test_paddle_busy_or_cleanup_failed_blocks_container_fallback(monkeypatch):
    for status, body, expect in (
            (409, {"error": "busy", "code": "active"}, "busy"),
            (409, {"error": "release_conflict", "code": "release_in_progress"}, "busy"),
            (503, {"error": "release_failed", "code": "cleanup_failed"}, "fail")):
        ran = []
        _pa_setup(
            monkeypatch,
            apps_fn=lambda: [(100, 0, 7000)],
            http_fn=lambda url, payload, headers, timeout, st=status, bd=body: (
                False, {"status": st, "body": bd}),
        )
        monkeypatch.setattr(imagehub.subprocess, "run",
                            lambda *a, **k: ran.append(a))
        res = imagehub._gpu_clear_unleased_external(
            [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
        assert res["ok"] is False
        assert not ran
        assert any(expect in a for a in res["actions"])


def test_paddle_unsupported_falls_back_target_container_with_binding(
        monkeypatch):
    state = {"stopped": False}

    def apps():
        return [] if state["stopped"] else [(100, 0, 7000)]

    _pa_setup(
        monkeypatch, apps_fn=apps,
        http_fn=lambda *a, **k: (False, {"status": 503, "body": {
            "error": "unsupported_operation"}}),
    )
    monkeypatch.setattr(imagehub, "_gpu_container_binding_ok",
                        lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_gpu_external_engine_idle",
                        lambda *a, **k: True)

    def fake_run(cmd, **kw):
        if "stop" in cmd:
            state["stopped"] = True
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(imagehub.subprocess, "run", fake_run)
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res["ok"] is True and res["stage"] == "stop"
    assert any("stop_container:paddle-vl18-0" in a for a in res["actions"])


def test_paddle_unsupported_shared_container_fail_closed(monkeypatch):
    ran = []
    _pa_setup(
        monkeypatch, apps_fn=lambda: [(100, 0, 7000)],
        http_fn=lambda *a, **k: (False, {"status": 503, "body": {
            "error": "unsupported_operation"}}),
    )
    monkeypatch.setattr(imagehub, "_gpu_container_binding_ok",
                        lambda *a, **k: False)
    monkeypatch.setattr(imagehub.subprocess, "run",
                        lambda *a, **k: ran.append(a))
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res["ok"] is False
    assert not ran
    assert any("skip_unsafe_binding" in a for a in res["actions"])


def test_paddle_scoped_gpus_mismatch_fail_closed(monkeypatch):
    ran = []
    _pa_setup(
        monkeypatch, apps_fn=lambda: [(100, 0, 7000)],
        http_fn=lambda *a, **k: (True, {"status": 200, "body": {
            "status": "completed", "scoped": True, "gpus": [1]}}),
    )
    monkeypatch.setattr(imagehub.subprocess, "run",
                        lambda *a, **k: ran.append(a))
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res["ok"] is False
    assert not ran
    assert any("scoped_mismatch" in a for a in res["actions"])


def test_mineru_scoped_unload_gpus_response(monkeypatch):
    state = {"cleared": False}
    calls = []

    def apps():
        return [] if state["cleared"] else [(100, 0, 7000)]

    def http(url, payload, headers, timeout):
        calls.append((url, payload))
        state["cleared"] = True
        return True, {"status": 200, "body": {
            "ok": True, "cards": [{"gpu": 0, "ok": True}]}}

    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem", apps)
    monkeypatch.setattr(imagehub, "_proc_docker_container_id",
                        lambda pid: "cid-m0")
    monkeypatch.setattr(imagehub, "_docker_running_containers",
                        lambda: {"cid-m0": "mineru-web-0"})
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie",
                        lambda pid: False)
    monkeypatch.setattr(
        imagehub, "_gpu_clear_read_env_file",
        lambda path: {"MINERU_CTRL_TOKEN": "tok",
                      "MINERU_CTRL_LISTEN_PORT": "5555"})
    monkeypatch.setattr(imagehub, "_gpu_http_json", http)
    monkeypatch.setattr(imagehub.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("scoped 成功不应 stop/kill")))
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res["ok"] is True and res["stage"] == "unload"
    assert calls and calls[0][0].endswith("/control/unload")
    assert calls[0][1] == {"gpus": [0]}


def test_mineru_busy_blocks_container_fallback(monkeypatch):
    ran = []
    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem",
                        lambda: [(100, 0, 7000)])
    monkeypatch.setattr(imagehub, "_proc_docker_container_id",
                        lambda pid: "cid-m0")
    monkeypatch.setattr(imagehub, "_docker_running_containers",
                        lambda: {"cid-m0": "mineru-web-0"})
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie",
                        lambda pid: False)
    monkeypatch.setattr(
        imagehub, "_gpu_clear_read_env_file",
        lambda path: {"MINERU_CTRL_TOKEN": "tok",
                      "MINERU_CTRL_LISTEN_PORT": "5555"})
    monkeypatch.setattr(
        imagehub, "_gpu_http_json",
        lambda *a, **k: (False, {"status": 409, "body": {
            "ok": False, "error": "busy", "busy_gpus": [0]}}))
    monkeypatch.setattr(imagehub.subprocess, "run",
                        lambda *a, **k: ran.append(a))
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res["ok"] is False and not ran


def test_container_binding_checks_cards_inspect_and_other_gpu(monkeypatch):
    monkeypatch.setattr(imagehub, "_gpu_cards_containers_map",
                        lambda: {"paddle-vl18-0": {0},
                                 "paddle-vl18-1": {1}})
    monkeypatch.setattr(imagehub, "_gpu_docker_inspect_gpus",
                        lambda name: {0} if name.endswith("-0") else {1})
    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem",
                        lambda: [(100, 0, 7000)])
    monkeypatch.setattr(imagehub, "_proc_docker_container_id",
                        lambda pid: "cid0")
    monkeypatch.setattr(imagehub, "_docker_running_containers",
                        lambda: {"cid0": "paddle-vl18-0"})
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie",
                        lambda pid: False)
    assert imagehub._gpu_container_binding_ok(
        "paddle-vl18-0", "cid0", [0]) is True
    assert imagehub._gpu_container_binding_ok(
        "paddle-vl18-0", "cid0", [1]) is False
    assert imagehub._gpu_container_binding_ok(
        "paddle-vl18-1", "cid1", [0]) is False
    # inspect 无法确认 -> fail-closed
    monkeypatch.setattr(imagehub, "_gpu_docker_inspect_gpus", lambda name: None)
    assert imagehub._gpu_container_binding_ok(
        "paddle-vl18-0", "cid0", [0]) is False
    # 同容器在其它 GPU 有进程 -> fail-closed
    monkeypatch.setattr(imagehub, "_gpu_docker_inspect_gpus",
                        lambda name: {0})
    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem",
                        lambda: [(100, 0, 7000), (101, 1, 500)])
    monkeypatch.setattr(imagehub, "_proc_docker_container_id",
                        lambda pid: "cid0")
    assert imagehub._gpu_container_binding_ok(
        "paddle-vl18-0", "cid0", [0]) is False


def test_gpu_cards_containers_map_parses_pa_and_mineru(monkeypatch):
    files = {
        "/etc/pa.json": ('{"cards":{"0":{"vl":{"containers":["a-0"]},'
                         '"v6":{"containers":["b-0"]}},'
                         '"1":{"vl":{"containers":["a-1"]},'
                         '"v6":{"containers":["b-1"]}}}}'),
        "/etc/mu.json": ('{"cards":{"0":{"gpu":0,"container":"m-0"},'
                         '"1":{"gpu":1,"container":"m-1"}}}'),
    }
    envs = {
        imagehub._GPU_CLEAR_PADDLE_ENV: {"PADDLEOCR_CTRL_CARD_SPECS_FILE": "/etc/pa.json"},
        imagehub._GPU_CLEAR_MINERU_ENV: {"MINERU_CTRL_CARDS_FILE": "/etc/mu.json"},
    }
    monkeypatch.setattr(imagehub, "_gpu_clear_read_env_file",
                        lambda path: envs.get(path, {}))
    monkeypatch.setattr(imagehub, "_gpu_secure_read_json_text",
                        lambda path: files.get(path, ""))
    m = imagehub._gpu_cards_containers_map()
    info = imagehub._gpu_cards_container_info()
    assert m["a-0"] == {0} and m["a-1"] == {1}
    assert m["b-0"] == {0} and m["b-1"] == {1}
    assert m["m-0"] == {0} and m["m-1"] == {1}
    assert info["a-0"]["engines"] == {"paddle"}
    assert info["m-0"]["engines"] == {"mineru"}


def test_gpu_docker_inspect_gpus_parses_device_ids_and_fail_closed(monkeypatch):
    def fake_run(cmd, *a, **k):
        return types.SimpleNamespace(
            returncode=0,
            stdout='[{"Driver":"","Count":0,"DeviceIDs":["1"],'
                   '"Capabilities":[["gpu"]],"Options":{}}]\n',
            stderr="")
    monkeypatch.setattr(imagehub.subprocess, "run", fake_run)
    assert imagehub._gpu_docker_inspect_gpus("x") == {1}

    monkeypatch.setattr(
        imagehub.subprocess, "run",
        lambda *a, **k: types.SimpleNamespace(
            returncode=0, stdout='[{"Driver":"","Count":1,"DeviceIDs":null,'
                                 '"Capabilities":[["gpu"]]}]\n', stderr=""))
    assert imagehub._gpu_docker_inspect_gpus("x") is None
    monkeypatch.setattr(
        imagehub.subprocess, "run",
        lambda *a, **k: types.SimpleNamespace(returncode=1, stdout="", stderr=""))
    assert imagehub._gpu_docker_inspect_gpus("x") is None


def test_transport_error_and_202_block_container_fallback(monkeypatch):
    for res in ((False, {"error": "timed out"}),
                (False, {"status": 202, "body": {"status": "accepted"}})):
        ran = []
        _pa_setup(monkeypatch, apps_fn=lambda: [(100, 0, 7000)],
                  http_fn=lambda *a, _r=res, **k: _r)
        monkeypatch.setattr(imagehub, "_gpu_container_binding_ok",
                            lambda *a, **k: True)
        monkeypatch.setattr(imagehub, "_gpu_external_engine_idle",
                            lambda *a, **k: True)
        monkeypatch.setattr(imagehub.subprocess, "run",
                            lambda *a, **k: ran.append(a))
        out = imagehub._gpu_clear_unleased_external(
            [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
        assert out["ok"] is False and not ran


def test_paddle_no_token_fails_closed_no_fallback(monkeypatch):
    ran = []
    _pa_setup(monkeypatch, apps_fn=lambda: [(100, 0, 7000)],
              http_fn=lambda *a, **k: (_ for _ in ()).throw(
                  AssertionError("无 token 不应调用控制器")))
    monkeypatch.setattr(imagehub, "_gpu_secure_read_text", lambda path: "")
    monkeypatch.setattr(imagehub, "_gpu_container_binding_ok",
                        lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_gpu_external_engine_idle",
                        lambda *a, **k: True)
    monkeypatch.setattr(imagehub.subprocess, "run",
                        lambda *a, **k: ran.append(a))
    out = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert out["ok"] is False and not ran
    assert any("fail:no_token" in a for a in out["actions"])


def test_paddle_unsupported_requires_idle_confirmation(monkeypatch):
    ran = []
    _pa_setup(monkeypatch, apps_fn=lambda: [(100, 0, 7000)],
              http_fn=lambda *a, **k: (False, {"status": 503, "body": {
                  "error": "unsupported_operation"}}))
    monkeypatch.setattr(imagehub, "_gpu_container_binding_ok",
                        lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_gpu_external_engine_idle",
                        lambda *a, **k: False)
    monkeypatch.setattr(imagehub.subprocess, "run",
                        lambda *a, **k: ran.append(a))
    out = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert out["ok"] is False and not ran
    assert any("fallback_blocked:paddle" in a for a in out["actions"])


def test_paddle_scoped_ok_residual_fail_closed_no_stop(monkeypatch):
    ran = []
    _pa_setup(monkeypatch, apps_fn=lambda: [(100, 0, 7000)],
              http_fn=lambda *a, **k: (True, {"status": 200, "body": {
                  "status": "completed", "scoped": True, "gpus": [0]}}))
    monkeypatch.setattr(imagehub, "_gpu_container_binding_ok",
                        lambda *a, **k: True)
    monkeypatch.setattr(imagehub.subprocess, "run",
                        lambda *a, **k: ran.append(a))
    out = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert out["ok"] is False and not ran
    assert any("仍有残留" in str(out.get("detail")) for _ in [0])


def test_cards_custom_name_engine_and_strict_parse(monkeypatch):
    files = {
        "/etc/pa.json": ('{"cards":{"0":{"vl":{"containers":["custom-pa-0"]}},'
                         '"1":{"vl":{"containers":"bad"}}}}'),
        "/etc/mu.json": ('{"cards":{"0":{"gpu":true,"container":"bad-bool"},'
                         '"1":{"gpu":1,"container":"custom-mu-1"}}}'),
    }
    envs = {
        imagehub._GPU_CLEAR_PADDLE_ENV: {"PADDLEOCR_CTRL_CARD_SPECS_FILE": "/etc/pa.json"},
        imagehub._GPU_CLEAR_MINERU_ENV: {"MINERU_CTRL_CARDS_FILE": "/etc/mu.json"},
    }
    monkeypatch.setattr(imagehub, "_gpu_clear_read_env_file",
                        lambda path: envs.get(path, {}))
    monkeypatch.setattr(imagehub, "_gpu_secure_read_json_text",
                        lambda path: files.get(path, ""))
    info = imagehub._gpu_cards_container_info()
    assert "custom-pa-0" in info and info["custom-pa-0"]["gpus"] == {0}
    assert info["custom-pa-0"]["engines"] == {"paddle"}
    assert "custom-mu-1" in info and info["custom-mu-1"]["gpus"] == {1}
    assert "bad-bool" not in info
    assert imagehub._gpu_container_engine("custom-pa-0", info) == "paddle"
    assert imagehub._gpu_container_engine("custom-mu-1", info) == "mineru"


def test_scoped_gpus_valid_requires_ascending_exact():
    assert imagehub._gpu_scoped_gpus_valid([0, 1], [1, 0])
    assert not imagehub._gpu_scoped_gpus_valid([1, 0], [0, 1])
    assert not imagehub._gpu_scoped_gpus_valid([0, 0], [0])
    assert not imagehub._gpu_scoped_gpus_valid([True], [1])


def _pa_health_fixture(**over):
    d = {
        "controller": "paddleocr-controller", "version": "0.4.1",
        "state": "idle", "startup_pending": False, "lease_held": False,
        "engines": {
            "vl": {"state": "idle", "loaded": False, "waiters": 0,
                   "inflight": 0},
            "v6": {"state": "idle", "loaded": False, "waiters": 0,
                   "inflight": 0},
        },
        "inflight": {"total": 0, "vl": 0, "v6": 0},
        "gpu": {"free": True},
    }
    d.update(over)
    return d


def _mineru_health_fixture(**over):
    card = {
        "gpu": 0, "model_state": "idle", "active": 0, "active_tasks": 0,
        "running_tasks": 0, "queued_tasks": 0, "inflight": 0,
        "placement_refs": 0, "read_refs": 0, "lease": False,
    }
    d = {"ok": True, "serving": 0, "waiting": 0, "inflight_total": 0,
         "active_requests": 0, "waiting_requests": 0, "cards": [card]}
    d.update(over)
    return d


def test_paddle_health_idle_real_fixture_and_busy_fields():
    assert imagehub._gpu_paddle_health_idle(_pa_health_fixture()) is True
    assert imagehub._gpu_paddle_health_idle(
        _pa_health_fixture(startup_pending=True)) is False
    assert imagehub._gpu_paddle_health_idle(
        _pa_health_fixture(lease_held=True)) is False
    assert imagehub._gpu_paddle_health_idle(
        _pa_health_fixture(ensure_waiters=1)) is False
    assert imagehub._gpu_paddle_health_idle(
        _pa_health_fixture(state="ready")) is False
    d = _pa_health_fixture()
    d["engines"]["vl"]["inflight"] = 1
    assert imagehub._gpu_paddle_health_idle(d) is False
    d2 = _pa_health_fixture()
    d2["engines"]["vl"]["ensure_waiters"] = 1
    assert imagehub._gpu_paddle_health_idle(d2) is False
    # 缺失 engines / state 不接受
    assert imagehub._gpu_paddle_health_idle({"state": "idle"}) is False
    assert imagehub._gpu_paddle_health_idle({"engines": {}}) is False


def test_mineru_health_idle_real_fixture_and_missing_fields():
    assert imagehub._gpu_mineru_health_idle(_mineru_health_fixture(), [0]) is True
    # 其它 GPU 活跃时全局计数可非 0；目标卡空闲仍允许目标容器 fallback
    assert imagehub._gpu_mineru_health_idle(
        _mineru_health_fixture(waiting=1), [0]) is True
    # 但全局必需字段缺失/非法仍 fail-closed
    d_missing = _mineru_health_fixture()
    del d_missing["serving"]
    assert imagehub._gpu_mineru_health_idle(d_missing, [0]) is False
    assert imagehub._gpu_mineru_health_idle(
        _mineru_health_fixture(serving="0"), [0]) is False
    d = _mineru_health_fixture()
    d["cards"][0]["tasks"] = 1
    assert imagehub._gpu_mineru_health_idle(d, [0]) is False
    d2 = _mineru_health_fixture()
    del d2["cards"][0]["active_tasks"]
    assert imagehub._gpu_mineru_health_idle(d2, [0]) is False
    d3 = _mineru_health_fixture()
    d3["cards"][0]["lease"] = True
    assert imagehub._gpu_mineru_health_idle(d3, [0]) is False
    d4 = _mineru_health_fixture()
    d4["cards"][0]["model_state"] = "loaded_hot"
    assert imagehub._gpu_mineru_health_idle(d4, [0]) is True
    d5 = _mineru_health_fixture()
    d5["cards"][0]["model_state"] = "ready"
    assert imagehub._gpu_mineru_health_idle(d5, [0]) is False
    d6 = _mineru_health_fixture()
    d6["cards"][0]["gpu"] = 1
    assert imagehub._gpu_mineru_health_idle(d6, [0]) is False


def test_response_classify_200_error_body_and_malformed():
    assert imagehub._gpu_ext_resp_classify(
        True, {"status": 200, "body": {"ok": False, "error": "busy"}}) == "busy"
    assert imagehub._gpu_ext_resp_classify(
        True, {"status": 200, "body": {
            "ok": False, "error": "release_failed",
            "code": "cleanup_failed"}}) == "failed"
    assert imagehub._gpu_ext_resp_classify(
        True, {"status": 200, "body": {"status": "completed",
                                       "scoped": True, "gpus": [0]}}) == "ok"
    assert imagehub._gpu_ext_resp_classify(
        True, {"status": 302, "body": {}}) == "failed"
    assert imagehub._gpu_ext_resp_classify(
        True, {"status": 204, "body": {}}) == "failed"
    assert imagehub._gpu_ext_resp_classify(True, "bad") == "failed"
    assert imagehub._gpu_ext_resp_classify(
        False, {"error": "timed out"}) == "failed"


def test_mineru_scoped_ok_rejects_bad_ok_and_error_body():
    res = {"status": 200, "body": {"scoped": True, "ok": "false",
                                   "gpus": [0]}}
    assert imagehub._gpu_mineru_scoped_ok(True, res, [0]) is False
    res2 = {"status": 200, "body": {"scoped": True, "gpus": [0],
                                    "error": "busy"}}
    assert imagehub._gpu_mineru_scoped_ok(True, res2, [0]) is False
    res3 = {"status": 200, "body": {"scoped": True, "gpus": [0],
                                    "status": "completed"}}
    assert imagehub._gpu_mineru_scoped_ok(True, res3, [0]) is True


def test_custom_container_name_from_cards_calls_scoped_controller(monkeypatch):
    calls = []
    monkeypatch.setattr(
        imagehub, "_gpu_cards_container_info",
        lambda: {"custom-pa-0": {"gpus": {0}, "engines": {"paddle"}}})
    monkeypatch.setattr(
        imagehub, "_gpu_clear_read_env_file",
        lambda path: {"PADDLEOCR_CTRL_CONTROL_LISTEN": "127.0.0.1:7870",
                      "PADDLEOCR_CTRL_CONTROLLER_TOKEN_FILE": "/tmp/tok"})
    monkeypatch.setattr(imagehub, "_gpu_secure_read_text",
                        lambda path: "tok")
    monkeypatch.setattr(imagehub, "_gpu_engine_on_other_gpus",
                        lambda *a, **k: False)
    monkeypatch.setattr(
        imagehub, "_gpu_http_json",
        lambda url, payload, headers, timeout: (
            calls.append((url, payload)) or
            (True, {"status": 200, "body": {
                "status": "completed", "scoped": True, "gpus": [0]}})))
    actions = []
    ext = [{"pid": 100, "gpu": 0, "mem_mb": 7000,
            "container": "custom-pa-0", "container_id": "cid", "unknown": False}]
    outcomes = imagehub._gpu_try_unload_external(
        ext, actions, target_gpus=[0])
    assert outcomes["paddle"] == "scoped_ok"
    assert calls and calls[0][0].endswith("/release")
    assert calls[0][1] == {"force": False, "gpus": [0]}


def test_paddle_health_idle_missing_required_fields_fail_closed():
    d = _pa_health_fixture()
    del d["startup_pending"]
    assert imagehub._gpu_paddle_health_idle(d) is False
    d = _pa_health_fixture()
    del d["lease_held"]
    assert imagehub._gpu_paddle_health_idle(d) is False
    d = _pa_health_fixture()
    del d["engines"]["vl"]["waiters"]
    assert imagehub._gpu_paddle_health_idle(d) is False
    d = _pa_health_fixture()
    del d["engines"]["vl"]["state"]
    assert imagehub._gpu_paddle_health_idle(d) is False
    d = _pa_health_fixture()
    del d["inflight"]["total"]
    assert imagehub._gpu_paddle_health_idle(d) is False
    assert imagehub._gpu_paddle_health_idle(
        _pa_health_fixture(serving=1)) is False
    assert imagehub._gpu_paddle_health_idle(
        _pa_health_fixture(waiting=1)) is False


def test_response_classify_200_nonbool_ok_and_failed_status():
    assert imagehub._gpu_ext_resp_classify(
        True, {"status": 200, "body": {"ok": "false"}}) == "failed"
    assert imagehub._gpu_ext_resp_classify(
        True, {"status": 200, "body": {"status": "failed"}}) == "failed"
    assert imagehub._gpu_ext_resp_classify(
        True, {"status": 200, "body": "raw"}) == "failed"


def test_scoped_preflight_skips_when_other_gpu_and_unconfirmed(monkeypatch):
    # PA：另一 GPU 有 PA 容器且能力未确认 -> 不调用 /release，走目标容器安全 fallback
    state = {"stopped": False}

    def apps():
        if state["stopped"]:
            return [(101, 1, 7000)]
        return [(100, 0, 7000), (101, 1, 7000)]

    calls = []
    _pa_setup(
        monkeypatch, apps_fn=apps,
        http_fn=lambda *a, **k: calls.append(1) or (True, {
            "status": 200, "body": {"status": "completed",
                                    "scoped": True, "gpus": [0]}}),
    )
    monkeypatch.setattr(imagehub, "_gpu_engine_on_other_gpus",
                        lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_gpu_external_scoped_capable",
                        lambda *a, **k: False)
    monkeypatch.setattr(imagehub, "_gpu_container_binding_ok",
                        lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_gpu_external_engine_idle",
                        lambda *a, **k: True)

    def fake_run(cmd, **kw):
        if "stop" in cmd:
            state["stopped"] = True
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(imagehub.subprocess, "run", fake_run)
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res["ok"] is True and res["stage"] == "stop"
    assert calls == []
    assert any("skip:scoped_unconfirmed_other_gpu" in a for a in res["actions"])


def test_scoped_preflight_mineru_skips_without_capability(monkeypatch):
    ran = []
    monkeypatch.setattr(
        imagehub, "_gpu_cards_container_info",
        lambda: {"mineru-web-0": {"gpus": {0}, "engines": {"mineru"}}})
    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem",
                        lambda: [(100, 0, 7000), (101, 1, 7000)])
    monkeypatch.setattr(imagehub, "_proc_docker_container_id",
                        lambda pid: "cid-m0" if pid == 100 else "cid-m1")
    monkeypatch.setattr(imagehub, "_docker_running_containers",
                        lambda: {"cid-m0": "mineru-web-0",
                                 "cid-m1": "mineru-web-1"})
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie",
                        lambda pid: False)
    monkeypatch.setattr(
        imagehub, "_gpu_clear_read_env_file",
        lambda path: {"MINERU_CTRL_TOKEN": "tok",
                      "MINERU_CTRL_LISTEN_PORT": "5555"})
    monkeypatch.setattr(
        imagehub, "_gpu_http_json",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("能力未确认且有其它 GPU 同引擎，不得调用可能全局的 unload")))
    monkeypatch.setattr(imagehub, "_gpu_container_binding_ok",
                        lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_gpu_external_engine_idle",
                        lambda *a, **k: True)
    ext = [{"pid": 100, "gpu": 0, "mem_mb": 7000,
            "container": "mineru-web-0", "container_id": "cid-m0",
            "unknown": False}]
    actions = []
    outcomes = imagehub._gpu_try_unload_external(
        ext, actions, target_gpus=[0])
    assert outcomes["mineru"] == "unsupported"
    assert any("skip:scoped_unconfirmed_other_gpu" in a for a in actions)


def test_scoped_capability_health_parsing(monkeypatch):
    class _Res:
        def __init__(self, body):
            self.body = body
    monkeypatch.setattr(
        imagehub, "_gpu_clear_read_env_file",
        lambda path: {"PADDLEOCR_CTRL_CONTROL_LISTEN": "127.0.0.1:7870",
                      "PADDLEOCR_CTRL_CONTROLLER_TOKEN_FILE": "/tmp/tok",
                      "MINERU_CTRL_TOKEN": "tok",
                      "MINERU_CTRL_LISTEN_PORT": "5555"})
    monkeypatch.setattr(imagehub, "_gpu_secure_read_text", lambda p: "tok")
    bodies = {"pa": {"version": "0.4.1"}, "mu": {"version": "0.1.0"}}
    monkeypatch.setattr(
        imagehub, "_gpu_http_get_json",
        lambda url, headers, timeout: (
            True, {"status": 200, "body": (bodies["pa"] if "7870" in url else bodies["mu"])}))
    assert imagehub._gpu_external_scoped_capable("paddle") is False
    assert imagehub._gpu_external_scoped_capable("mineru") is False
    bodies["pa"] = {"version": "0.4.2"}
    assert imagehub._gpu_external_scoped_capable("paddle") is True
    bodies["pa"] = {"version": "0.4.1", "release_scoped": True}
    assert imagehub._gpu_external_scoped_capable("paddle") is True
    bodies["mu"] = {"version": "0.1.0", "scoped_unload": True}
    assert imagehub._gpu_external_scoped_capable("mineru") is True


def test_small_engine_container_still_cleaned_below_residual_threshold(monkeypatch):
    state = {"cleared": False}

    def apps():
        return [] if state["cleared"] else [(100, 0, 674)]

    calls = []

    def http(url, payload, headers, timeout):
        calls.append((url, payload))
        state["cleared"] = True
        return True, {"status": 200, "body": {
            "status": "completed", "scoped": True, "gpus": [0]}}

    _pa_setup(monkeypatch, apps_fn=apps, http_fn=http)
    monkeypatch.setattr(imagehub, "_gpu_engine_on_other_gpus",
                        lambda *a, **k: False)
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res["ok"] is True and res["stage"] == "unload"
    assert calls and calls[0][1] == {"force": False, "gpus": [0]}
    assert any("paddle_release=ok:scoped" in a for a in res["actions"])


def test_skip_engines_filters_own_engine_and_cleans_other(monkeypatch):
    state = {"mineru_cleared": False}

    def apps():
        out = [(100, 0, 674)]       # PA warm 本域容器（应保留）
        if not state["mineru_cleared"]:
            out.append((200, 0, 7000))  # MinerU 其它引擎（应清理）
        return out

    calls = []

    def http(url, payload, headers, timeout):
        calls.append((url, payload))
        if url.endswith("/control/unload"):
            state["mineru_cleared"] = True
            return True, {"status": 200, "body": {
                "ok": True, "cards": [{"gpu": 0, "ok": True}]}}
        raise AssertionError("skip_engines 应过滤本域 PA，不调用 /release")

    info = {"paddle-vl18-0": {"gpus": {0}, "engines": {"paddle"}},
            "mineru-web-0": {"gpus": {0}, "engines": {"mineru"}}}
    monkeypatch.setattr(imagehub, "_gpu_cards_container_info", lambda: info)
    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem", apps)
    monkeypatch.setattr(
        imagehub, "_proc_docker_container_id",
        lambda pid: "cid-pa" if pid == 100 else "cid-mu")
    monkeypatch.setattr(
        imagehub, "_docker_running_containers",
        lambda: {"cid-pa": "paddle-vl18-0", "cid-mu": "mineru-web-0"})
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie",
                        lambda pid: False)
    monkeypatch.setattr(
        imagehub, "_gpu_clear_read_env_file",
        lambda path: {
            imagehub._GPU_CLEAR_PADDLE_ENV: {
                "PADDLEOCR_CTRL_CONTROL_LISTEN": "127.0.0.1:7870",
                "PADDLEOCR_CTRL_CONTROLLER_TOKEN_FILE": "/tmp/tok"},
            imagehub._GPU_CLEAR_MINERU_ENV: {
                "MINERU_CTRL_TOKEN": "tok",
                "MINERU_CTRL_LISTEN_PORT": "5555"},
        }.get(path, {}))
    monkeypatch.setattr(imagehub, "_gpu_secure_read_text", lambda p: "tok")
    monkeypatch.setattr(imagehub, "_gpu_engine_on_other_gpus",
                        lambda *a, **k: False)
    monkeypatch.setattr(imagehub, "_gpu_http_json", http)
    monkeypatch.setattr(imagehub.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("不应 docker stop/kill")))
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0,
        skip_engines={"paddle"})
    assert res["ok"] is True and res["stage"] == "unload"
    assert len(calls) == 1 and calls[0][0].endswith("/control/unload")
    assert calls[0][1] == {"gpus": [0]}
