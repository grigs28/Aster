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
    state = {"phase": 0, "killed": False}

    def apps():
        if state["killed"]:
            return []
        return [(300, 0, 5000)]

    monkeypatch.setattr(imagehub, "_gpu_compute_apps_with_mem", apps)
    monkeypatch.setattr(imagehub, "_proc_docker_container_id", lambda pid: "")
    monkeypatch.setattr(imagehub, "_read_proc_argv",
                        lambda pid: ["python", "some_external.py"])
    monkeypatch.setattr(imagehub, "_proc_is_kernel_or_zombie", lambda pid: False)
    killed = []
    monkeypatch.setattr(imagehub.os, "kill",
                        lambda pid, sig: (killed.append((pid, sig)) or
                                          (state.update(killed=True)
                                           if sig == imagehub.signal.SIGKILL
                                           else None)))
    res = imagehub._gpu_clear_unleased_external(
        [0], unload_wait_s=0, stop_wait_s=0, kill_wait_s=0)
    assert res["ok"] is True and res["stage"] == "kill"
    sigs = [s for _, s in killed]
    assert imagehub.signal.SIGTERM in sigs
    assert imagehub.signal.SIGKILL in sigs


def test_gpu_clear_for_lease_raises_503_on_failure(monkeypatch):
    monkeypatch.setattr(imagehub, "_gpu_clear_unleased_external",
                        lambda gpus: {"ok": False, "detail": "stuck"})
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._gpu_clear_for_lease([0])
    assert ei.value.status_code == 503
