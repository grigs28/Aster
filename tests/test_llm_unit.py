"""llm_unit 原语测试：全部系统调用经假 host 注入，不触碰真实 systemd/GPU。"""
import os

import pytest

import llm_unit


class FakeHost:
    """记录调用并返回预设结果的普通假 host 对象。"""

    def __init__(self, *, systemctl_handler=None, http_get_text=None,
                 http_status=None, gpu_apps=None, proc_unit=None,
                 proc_container=None, docker_gpus=None,
                 proc_start_epoch=None, unit_dir=None, docker=None):
        self.calls = []  # ("systemctl"/"docker"/..., args, timeout)
        self._systemctl_handler = systemctl_handler or (
            lambda *a, **k: (0, "", ""))
        self._http_get_text = http_get_text
        self._http_status = http_status
        self._gpu_apps = gpu_apps
        self._proc_unit = proc_unit
        self._proc_container = proc_container
        self._docker_gpus = docker_gpus
        self._proc_start_epoch = proc_start_epoch
        self._unit_dir = unit_dir if unit_dir is not None else (
            lambda: "/etc/systemd/system")
        self._docker = docker

    def systemctl(self, *args, timeout=None):
        self.calls.append(("systemctl", tuple(args), timeout))
        return self._systemctl_handler(*args, timeout=timeout)

    def docker(self, *args, timeout=None):
        self.calls.append(("docker", tuple(args), timeout))
        if callable(self._docker):
            return self._docker(*args, timeout=timeout)
        return (0, "", "")

    def http_get_text(self, url, timeout=None, headers=None):
        self.calls.append(("http_get_text", (url,), timeout))
        self.last_http_headers = dict(headers or {})
        if callable(self._http_get_text):
            return self._http_get_text(url, timeout=timeout)
        return self._http_get_text

    def http_status(self, url, timeout=None, headers=None):
        self.calls.append(("http_status", (url,), timeout))
        self.last_http_headers = dict(headers or {})
        if callable(self._http_status):
            return self._http_status(url, timeout=timeout)
        return self._http_status

    def gpu_apps(self):
        self.calls.append(("gpu_apps", (), None))
        if callable(self._gpu_apps):
            return self._gpu_apps()
        return self._gpu_apps

    def proc_unit(self, pid):
        self.calls.append(("proc_unit", (pid,), None))
        if callable(self._proc_unit):
            return self._proc_unit(pid)
        return self._proc_unit or ""

    def proc_container(self, pid):
        self.calls.append(("proc_container", (pid,), None))
        if callable(self._proc_container):
            return self._proc_container(pid)
        return self._proc_container or ""

    def docker_gpus(self, container):
        self.calls.append(("docker_gpus", (container,), None))
        if callable(self._docker_gpus):
            return self._docker_gpus(container)
        return self._docker_gpus

    def proc_start_epoch(self, pid):
        self.calls.append(("proc_start_epoch", (pid,), None))
        if callable(self._proc_start_epoch):
            return self._proc_start_epoch(pid)
        return self._proc_start_epoch

    def unit_dir(self):
        self.calls.append(("unit_dir", (), None))
        if callable(self._unit_dir):
            return self._unit_dir()
        return self._unit_dir


def _prop_handler(props):
    """按 --property=<name> 返回 systemctl show 值。"""
    def handler(*args, **kwargs):
        for name, value in props.items():
            if f"--property={name}" in args:
                return (0, value, "")
        return (0, "", "")
    return handler


def _sys_calls(host, cmd=None):
    calls = [c for c in host.calls if c[0] == "systemctl"]
    if cmd is not None:
        calls = [c for c in calls if c[1] and c[1][0] == cmd]
    return calls


# ---------------------------------------------------------------- unit_state

@pytest.mark.parametrize("stdout,expected", [
    ("active\n", "active"),
    ("activating\n", "active"),
    ("inactive\n", "inactive"),
    ("failed\n", "inactive"),
    ("unknown\n", "unknown"),
    ("", "unknown"),
])
def test_unit_state(stdout, expected):
    host = FakeHost(systemctl_handler=lambda *a, **k: (0, stdout, ""))
    assert llm_unit.unit_state(host, "a.service") == expected
    calls = _sys_calls(host, "is-active")
    assert len(calls) == 1
    assert calls[0][1] == ("is-active", "a.service")


def test_unit_state_nonzero_rc_with_inactive_stdout():
    host = FakeHost(systemctl_handler=lambda *a, **k: (3, "inactive\n", ""))
    assert llm_unit.unit_state(host, "a.service") == "inactive"


def test_unit_state_exception_is_unknown():
    def boom(*a, **k):
        raise RuntimeError("systemctl 不可用")
    host = FakeHost(systemctl_handler=boom)
    assert llm_unit.unit_state(host, "a.service") == "unknown"


# --------------------------------------------------------- unit_declared_gpus

def test_unit_declared_gpus_from_environment():
    host = FakeHost(systemctl_handler=_prop_handler({
        "Environment": "FOO=bar CUDA_VISIBLE_DEVICES=2,3",
        "ExecStart": "",
    }))
    assert llm_unit.unit_declared_gpus(host, "a.service") == frozenset({2, 3})


def test_unit_declared_gpus_from_exec_gpus():
    exec_start = (
        '{ path=/usr/bin/docker ; argv[]=docker run --gpus "device=2,3" '
        '--name qwen4-w4a16 img ; ignore_errors=no }')
    host = FakeHost(systemctl_handler=_prop_handler({
        "Environment": "",
        "ExecStart": exec_start,
    }))
    assert llm_unit.unit_declared_gpus(host, "a.service") == frozenset({2, 3})


def test_unit_declared_gpus_none_when_undeclared():
    host = FakeHost(systemctl_handler=_prop_handler({
        "Environment": "", "ExecStart": ""}))
    assert llm_unit.unit_declared_gpus(host, "a.service") is None


# ----------------------------------------------------------- unit_actual_gpus

def test_unit_actual_gpus_by_cgroup_unit():
    host = FakeHost(
        gpu_apps=lambda: [(11, 2, 1000), (12, 3, 1000), (13, 0, 500)],
        proc_unit=lambda pid: {11: "a.service", 12: "a.service",
                               13: "b.service"}.get(pid, ""),
    )
    assert llm_unit.unit_actual_gpus(host, "a.service") == frozenset({2, 3})


def test_unit_actual_gpus_probe_unavailable_is_none():
    host = FakeHost(gpu_apps=lambda: None)
    assert llm_unit.unit_actual_gpus(host, "a.service") is None


def test_unit_actual_gpus_probe_exception_is_none():
    def boom():
        raise RuntimeError("nvidia-smi 异常")
    host = FakeHost(gpu_apps=boom)
    assert llm_unit.unit_actual_gpus(host, "a.service") is None


def test_unit_actual_gpus_container():
    exec_start = (
        '{ path=/usr/bin/docker ; argv[]=docker run --gpus "device=2,3" '
        '--name qwen4 img ; ignore_errors=no }')

    def sys(*args, **kwargs):
        if args and args[0] == "show" and "--property=ExecStart" in args:
            return (0, exec_start, "")
        return (0, "", "")

    host = FakeHost(
        systemctl_handler=sys,
        gpu_apps=lambda: [(21, 2, 5000), (22, 0, 5000)],
        proc_unit=lambda pid: "",
        proc_container=lambda pid: {21: "qwen4", 22: "other"}.get(pid, ""),
        docker_gpus=lambda c: (frozenset({2, 3}) if c == "qwen4"
                               else frozenset({0})),
    )
    assert llm_unit.unit_actual_gpus(host, "docker-x.service") == \
        frozenset({2, 3})


def test_unit_actual_gpus_container_resolves_id_to_name():
    exec_start = (
        '{ path=/usr/bin/docker ; argv[]=docker run --name qwen4 img '
        '; ignore_errors=no }')

    def sys(*args, **kwargs):
        if args and args[0] == "show" and "--property=ExecStart" in args:
            return (0, exec_start, "")
        return (0, "", "")

    host = FakeHost(
        systemctl_handler=sys,
        gpu_apps=lambda: [(31, 2, 1000)],
        proc_unit=lambda pid: "",
        proc_container=lambda pid: "deadbeef123456",
        docker_gpus=lambda c: frozenset({2}) if c == "deadbeef123456" else None,
    )
    host.docker_container_name = lambda cid: "qwen4"
    assert llm_unit.unit_actual_gpus(host, "docker-x.service") == \
        frozenset({2})


# ----------------------------------------------------------------- idle_counts

VLLM_METRICS = """# HELP vllm:num_requests_running running
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="m"} 3.0
vllm:num_requests_waiting{model_name="m"} 1.0
"""


def test_idle_counts_vllm():
    host = FakeHost(http_get_text=VLLM_METRICS)
    assert llm_unit.idle_counts(host, "vllm", "a.service", 8000) == (3, 1)
    gets = [c for c in host.calls if c[0] == "http_get_text"]
    assert gets[0][1][0] == "http://127.0.0.1:8000/metrics"


def test_idle_counts_vllm_zero():
    text = ("vllm:num_requests_running{model_name=\"m\"} 0.0\n"
            "vllm:num_requests_waiting{model_name=\"m\"} 0.0\n")
    host = FakeHost(http_get_text=text)
    assert llm_unit.idle_counts(host, "vllm", "a.service", 8000) == (0, 0)


def test_idle_counts_vllm_sums_multiple_lines():
    text = (
        'vllm:num_requests_running{model_name="a"} 1\n'
        'vllm:num_requests_running{model_name="b"} 2\n'
        'vllm:num_requests_waiting{model_name="a"} 1\n'
        'vllm:num_requests_waiting{model_name="b"} 0\n'
    )
    host = FakeHost(http_get_text=text)
    assert llm_unit.idle_counts(host, "vllm", "a.service", 8000) == (3, 1)


def test_idle_counts_vllm_unavailable():
    for value in (None, "", "vllm:num_requests_running 0\n",
                  "vllm:num_requests_running NaN\n"
                  "vllm:num_requests_waiting 0\n"):
        host = FakeHost(http_get_text=value)
        assert llm_unit.idle_counts(host, "vllm", "a.service", 8000) is None

    def boom(*a, **k):
        raise RuntimeError("http 报错")
    host = FakeHost(http_get_text=boom)
    assert llm_unit.idle_counts(host, "vllm", "a.service", 8000) is None


@pytest.mark.parametrize("status_text,expected", [
    ("IDLE", (0, 0)),
    ("BUSY", (1, 0)),
    ("", None),
    ("xx", None),
])
def test_idle_counts_other_status_text(status_text, expected):
    def handler(*args, **kwargs):
        if "--property=StatusText" in args:
            return (0, status_text, "")
        return (0, "", "")
    host = FakeHost(systemctl_handler=handler)
    assert llm_unit.idle_counts(host, "other", "a.service", 8000) == expected


# ------------------------------------------------------------------- is_ready

def test_is_ready_200():
    host = FakeHost(http_status=lambda url, timeout=None: 200)
    assert llm_unit.is_ready(host, 8001, "/health") is True
    call = [c for c in host.calls if c[0] == "http_status"][0]
    assert call[1][0] == "http://127.0.0.1:8001/health"


@pytest.mark.parametrize("code", [204, 404, 503, None])
def test_is_ready_other_status(code):
    host = FakeHost(http_status=lambda url, timeout=None: code)
    assert llm_unit.is_ready(host, 8001, "/health") is False


def test_is_ready_exception():
    def boom(url, timeout=None):
        raise RuntimeError("连接失败")
    host = FakeHost(http_status=boom)
    assert llm_unit.is_ready(host, 8001, "/health") is False


# ----------------------------------------------------------------------- start

def test_start_waits_ready():
    state = {"started": False}

    def sys(*args, **kwargs):
        if args and args[0] == "start":
            state["started"] = True
            return (0, "", "")
        return (0, "", "")

    host = FakeHost(
        systemctl_handler=sys,
        http_status=lambda url, timeout=None: 200 if state["started"] else None,
    )
    assert llm_unit.start(host, "a.service", 1.0, port=8001,
                          health_path="/health") is True
    starts = _sys_calls(host, "start")
    assert len(starts) == 1
    assert starts[0][1] == ("start", "a.service")
    assert any(c[0] == "http_status" for c in host.calls)


def test_start_timeout():
    host = FakeHost(http_status=lambda url, timeout=None: 503)
    assert llm_unit.start(host, "a.service", 0.05, port=8001,
                          health_path="/health") is False
    assert len(_sys_calls(host, "start")) == 1


def test_start_without_port_waits_active():
    state = {"active": False}

    def sys(*args, **kwargs):
        if args and args[0] == "start":
            state["active"] = True
            return (0, "", "")
        if args and args[0] == "is-active":
            return (0, "active\n" if state["active"] else "inactive\n", "")
        return (0, "", "")

    host = FakeHost(systemctl_handler=sys)
    assert llm_unit.start(host, "a.service", 0.5) is True
    assert not any(c[0] == "http_status" for c in host.calls)


def test_start_timeout_budget_includes_systemctl_start(monkeypatch):
    clock = {"t": 200.0}
    monkeypatch.setattr(llm_unit.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(llm_unit.time, "sleep",
                        lambda s: clock.__setitem__(
                            "t", clock["t"] + float(s)))

    def sys(*args, **kwargs):
        if args and args[0] == "start":
            clock["t"] += 1.0
            return (0, "", "")
        return (0, "", "")

    host = FakeHost(systemctl_handler=sys,
                    http_status=lambda url, timeout=None: 503)
    assert llm_unit.start(host, "a.service", 1.0, port=8001,
                          health_path="/health") is False
    assert clock["t"] - 200.0 <= 1.05


def test_start_command_failure():
    host = FakeHost(systemctl_handler=lambda *a, **k: (1, "", "失败"))
    assert llm_unit.start(host, "a.service", 0.2, port=8001,
                          health_path="/health") is False
    assert not any(c[0] == "http_status" for c in host.calls)


# ------------------------------------------------------------ stop_and_confirm

def test_stop_and_confirm_timely_inactive_no_kill():
    state = {"active": True}

    def sys(*args, **kwargs):
        cmd = args[0] if args else ""
        if cmd == "stop":
            state["active"] = False
            return (0, "", "")
        if cmd == "is-active":
            return (0, "active\n" if state["active"] else "inactive\n", "")
        return (0, "", "")

    host = FakeHost(systemctl_handler=sys)
    assert llm_unit.stop_and_confirm(host, "a.service", 0.5) is True
    cmds = [c[1][0] for c in host.calls if c[0] == "systemctl"]
    assert cmds[0] == "stop"
    assert "kill" not in cmds


def test_stop_and_confirm_kill_only_after_stop_timeout():
    state = {"killed": False}

    def sys(*args, **kwargs):
        cmd = args[0] if args else ""
        if cmd == "stop":
            return (0, "", "")
        if cmd == "is-active":
            return (0, "inactive\n" if state["killed"] else "active\n", "")
        if cmd == "kill":
            state["killed"] = True
            return (0, "", "")
        return (0, "", "")

    host = FakeHost(systemctl_handler=sys)
    assert llm_unit.stop_and_confirm(host, "a.service", 0.05) is True
    seq = [c[1] for c in host.calls if c[0] == "systemctl"]
    stop_idx = next(i for i, a in enumerate(seq) if a[0] == "stop")
    kills = [(i, a) for i, a in enumerate(seq) if a[0] == "kill"]
    assert len(kills) == 1
    kill_idx, kill_args = kills[0]
    assert kill_idx > stop_idx
    assert kill_args == ("kill", "--kill-who=all", "--signal=SIGKILL",
                         "a.service")


def test_stop_and_confirm_timeout_budget_not_doubled(monkeypatch):
    clock = {"t": 100.0}
    monkeypatch.setattr(llm_unit.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(llm_unit.time, "sleep",
                        lambda s: clock.__setitem__(
                            "t", clock["t"] + float(s)))

    def sys(*args, **kwargs):
        cmd = args[0] if args else ""
        if cmd == "is-active":
            return (0, "active\n", "")
        if cmd == "show":
            return (0, "", "")
        return (0, "", "")

    host = FakeHost(systemctl_handler=sys)
    assert llm_unit.stop_and_confirm(host, "a.service", 1.0) is False
    assert clock["t"] - 100.0 <= 1.05


def test_stop_and_confirm_still_active_after_kill_returns_false():
    def sys(*args, **kwargs):
        cmd = args[0] if args else ""
        if cmd == "is-active":
            return (0, "active\n", "")
        return (0, "", "")

    host = FakeHost(systemctl_handler=sys)
    assert llm_unit.stop_and_confirm(host, "a.service", 0.03) is False
    seq = [c[1] for c in host.calls if c[0] == "systemctl"]
    stop_idx = next(i for i, a in enumerate(seq) if a[0] == "stop")
    kill_idx = next(i for i, a in enumerate(seq) if a[0] == "kill")
    assert kill_idx > stop_idx


def test_stop_and_confirm_docker_kills_each_container():
    state = {"killed": False}
    exec_start = (
        '{ path=/usr/bin/docker ; argv[]=docker run --gpus "device=2,3" '
        '--name c1 img ; ignore_errors=no }')
    exec_stop = (
        '{ path=/usr/bin/docker ; argv[]=/usr/bin/docker stop -t 30 c1 c2 '
        '; ignore_errors=no }')

    def sys(*args, **kwargs):
        cmd = args[0] if args else ""
        if cmd == "show":
            if "--property=ExecStart" in args:
                return (0, exec_start, "")
            if "--property=ExecStop" in args:
                return (0, exec_stop, "")
            return (0, "", "")
        if cmd == "is-active":
            return (0, "inactive\n" if state["killed"] else "active\n", "")
        if cmd == "kill":
            state["killed"] = True
            return (0, "", "")
        return (0, "", "")

    host = FakeHost(systemctl_handler=sys)
    assert llm_unit.stop_and_confirm(host, "docker-x.service", 0.05) is True
    docker_calls = [c[1] for c in host.calls if c[0] == "docker"]
    assert ("kill", "c1") in docker_calls
    assert ("kill", "c2") in docker_calls
    # systemctl stop → systemctl kill → docker kill
    idx_stop = next(i for i, c in enumerate(host.calls)
                    if c[0] == "systemctl" and c[1][0] == "stop")
    idx_kill = next(i for i, c in enumerate(host.calls)
                    if c[0] == "systemctl" and c[1][0] == "kill")
    idx_docker = next(i for i, c in enumerate(host.calls)
                      if c[0] == "docker" and c[1][:1] == ("kill",))
    assert idx_stop < idx_kill < idx_docker


def test_stop_and_confirm_timely_inactive_still_docker_kills():
    state = {"active": True}
    exec_start = (
        '{ path=/usr/bin/docker ; argv[]=docker run --gpus "device=2,3" '
        '--name c1 img ; ignore_errors=no }')

    def sys(*args, **kwargs):
        cmd = args[0] if args else ""
        if cmd == "show":
            if "--property=ExecStart" in args:
                return (0, exec_start, "")
            return (0, "", "")
        if cmd == "stop":
            state["active"] = False
            return (0, "", "")
        if cmd == "is-active":
            return (0, "active\n" if state["active"] else "inactive\n", "")
        return (0, "", "")

    host = FakeHost(systemctl_handler=sys)
    assert llm_unit.stop_and_confirm(host, "docker-x.service", 0.5) is True
    assert not any(c[0] == "systemctl" and c[1] and c[1][0] == "kill"
                   for c in host.calls)
    kill_calls = [c[1] for c in host.calls
                  if c[0] == "docker" and c[1][:1] == ("kill",)]
    assert ("kill", "c1") in kill_calls


def test_stop_and_confirm_compose_file_without_project_kills_containers():
    state = {"killed": False}
    exec_cmd = (
        '{ path=/usr/bin/docker ; argv[]=docker compose -f '
        '/opt/qwen3.8-flash-next-2x/docker-compose.yml up -d '
        '; ignore_errors=no }')

    def sys(*args, **kwargs):
        cmd = args[0] if args else ""
        if cmd == "show":
            if "--property=ExecStart" in args:
                return (0, exec_cmd, "")
            if "--property=ExecStop" in args:
                return (0, exec_cmd.replace("up -d", "down"), "")
            return (0, "", "")
        if cmd == "is-active":
            return (0, "inactive\n" if state["killed"] else "active\n", "")
        if cmd == "kill":
            state["killed"] = True
            return (0, "", "")
        return (0, "", "")

    def docker_fn(*args, **kwargs):
        if args and args[:1] == ("compose",):
            assert args == ("compose", "-f",
                            "/opt/qwen3.8-flash-next-2x/docker-compose.yml",
                            "ps", "-q")
            return (0, "aaaaaaaaaaaa1111\nbbbbbbbbbbbb2222\n", "")
        if args and args[0] == "kill":
            return (0, "", "")
        return (1, "", "unexpected")

    host = FakeHost(systemctl_handler=sys, docker=docker_fn)
    assert llm_unit.stop_and_confirm(host, "compose.service", 0.05) is True
    docker_calls = [c[1] for c in host.calls if c[0] == "docker"]
    assert ("compose", "-f",
            "/opt/qwen3.8-flash-next-2x/docker-compose.yml",
            "ps", "-q") in docker_calls
    kill_calls = [c for c in docker_calls if c[:1] == ("kill",)]
    assert kill_calls == [("kill", "aaaaaaaaaaaa1111"),
                          ("kill", "bbbbbbbbbbbb2222")]
    # compose 文件路径绝不能作为 docker kill 的参数
    assert ("kill", "/opt/qwen3.8-flash-next-2x/docker-compose.yml") not in \
        docker_calls


def test_stop_and_confirm_compose_project_uses_label_filter():
    state = {"killed": False}
    exec_cmd = (
        '{ path=/usr/bin/docker ; argv[]=docker compose -f '
        '/opt/app/compose.yml -p myproj up -d ; ignore_errors=no }')

    def sys(*args, **kwargs):
        cmd = args[0] if args else ""
        if cmd == "show":
            if "--property=ExecStart" in args:
                return (0, exec_cmd, "")
            if "--property=ExecStop" in args:
                return (0, exec_cmd.replace("up -d", "down"), "")
            return (0, "", "")
        if cmd == "is-active":
            return (0, "inactive\n" if state["killed"] else "active\n", "")
        if cmd == "kill":
            state["killed"] = True
            return (0, "", "")
        return (0, "", "")

    def docker_fn(*args, **kwargs):
        if args and args[0] == "ps":
            return (0, "aaaaaaaaaaaa1111\nbbbbbbbbbbbb2222\n", "")
        if args and args[0] == "kill":
            return (0, "", "")
        return (1, "", "unexpected")

    host = FakeHost(systemctl_handler=sys, docker=docker_fn)
    assert llm_unit.stop_and_confirm(host, "compose.service", 0.05) is True
    docker_calls = [c[1] for c in host.calls if c[0] == "docker"]
    assert ("ps", "--filter",
            "label=com.docker.compose.project=myproj", "-q") in docker_calls
    kill_calls = [c for c in docker_calls if c[:1] == ("kill",)]
    assert kill_calls == [("kill", "aaaaaaaaaaaa1111"),
                          ("kill", "bbbbbbbbbbbb2222")]
    # 项目名绝不能作为 docker kill 的参数
    assert ("kill", "myproj") not in docker_calls


# ------------------------------------------------------------ release_verified

def _release_host(*, state="inactive", apps=(), proc_unit=None):
    def sys(*args, **kwargs):
        if args and args[0] == "is-active":
            return (0, state + "\n", "")
        return (0, "", "")
    return FakeHost(
        systemctl_handler=sys,
        gpu_apps=lambda: apps,
        proc_unit=proc_unit or (lambda pid: "other.service"),
    )


def test_release_verified_all_clear():
    host = _release_host(apps=[(11, 0, 100)])
    assert llm_unit.release_verified(host, "a.service", [0], 200) == (True, "")


def test_release_verified_unit_still_active():
    host = _release_host(state="active", apps=[])
    ok, detail = llm_unit.release_verified(host, "a.service", [0], 200)
    assert ok is False
    assert detail
    assert "a.service" in detail


def test_release_verified_unit_process_on_target_gpu():
    host = _release_host(
        apps=[(11, 0, 1000), (12, 1, 100)],
        proc_unit=lambda pid: "a.service" if pid == 11 else "other.service",
    )
    ok, detail = llm_unit.release_verified(host, "a.service", [0], 4096)
    assert ok is False
    assert "11" in detail or "a.service" in detail


def test_release_verified_vram_over_threshold():
    host = _release_host(apps=[(11, 0, 250)])
    ok, detail = llm_unit.release_verified(host, "a.service", [0], 200)
    assert ok is False
    assert "250" in detail and "200" in detail


def test_release_verified_multi_card_any_card_over():
    host = _release_host(apps=[(11, 0, 50), (12, 1, 250)])
    ok, detail = llm_unit.release_verified(host, "a.service", [0, 1], 200)
    assert ok is False
    assert "GPU 1" in detail and "250" in detail


def test_release_verified_gpu_probe_exception():
    def boom():
        raise RuntimeError("探针异常")
    host = _release_host(apps=None)
    host._gpu_apps = boom
    ok, detail = llm_unit.release_verified(host, "a.service", [0], 200)
    assert ok is False
    assert detail


def test_release_verified_vram_at_threshold_ok():
    host = _release_host(apps=[(11, 0, 200)])
    assert llm_unit.release_verified(host, "a.service", [0], 200) == (True, "")


def test_release_verified_gpu_probe_unavailable():
    host = _release_host(apps=None)
    ok, detail = llm_unit.release_verified(host, "a.service", [0], 200)
    assert ok is False
    assert detail


def test_release_verified_unit_state_unknown():
    host = _release_host(state="unknown", apps=[])
    ok, detail = llm_unit.release_verified(host, "a.service", [0], 200)
    assert ok is False
    assert detail


def test_release_verified_compose_file_container_counts_as_unit():
    exec_start = (
        '{ path=/usr/bin/docker ; argv[]=docker compose -f '
        '/opt/qwen3.8-flash-next-2x/docker-compose.yml up -d '
        '; ignore_errors=no }')

    def sys(*args, **kwargs):
        if args and args[0] == "is-active":
            return (0, "inactive\n", "")
        if args and args[0] == "show" and "--property=ExecStart" in args:
            return (0, exec_start, "")
        return (0, "", "")

    host = FakeHost(
        systemctl_handler=sys,
        gpu_apps=lambda: [(21, 0, 100)],
        proc_unit=lambda pid: "",
        proc_container=lambda pid: "abcdef123456" if pid == 21 else "",
        docker_gpus=lambda c: None,
    )
    host.docker_container_config_files = lambda cid: (
        ["/opt/qwen3.8-flash-next-2x/docker-compose.yml"]
        if cid == "abcdef123456" else [])
    ok, detail = llm_unit.release_verified(
        host, "compose.service", [0], 4096)
    assert ok is False
    assert detail


def test_unit_actual_gpus_compose_file_container():
    exec_start = (
        '{ path=/usr/bin/docker ; argv[]=docker compose -f '
        '/opt/qwen3.8-flash-next-2x/docker-compose.yml up -d '
        '; ignore_errors=no }')

    def sys(*args, **kwargs):
        if args and args[0] == "show" and "--property=ExecStart" in args:
            return (0, exec_start, "")
        return (0, "", "")

    host = FakeHost(
        systemctl_handler=sys,
        gpu_apps=lambda: [(41, 2, 1000)],
        proc_unit=lambda pid: "",
        proc_container=lambda pid: "abcdef123456" if pid == 41 else "",
        docker_gpus=lambda c: None,
    )
    host.docker_container_config_files = lambda cid: (
        ["/opt/qwen3.8-flash-next-2x/docker-compose.yml"]
        if cid == "abcdef123456" else [])
    assert llm_unit.unit_actual_gpus(host, "compose.service") == \
        frozenset({2})


def test_release_verified_container_process_counts_as_unit():
    exec_start = (
        '{ path=/usr/bin/docker ; argv[]=docker run --gpus "device=2,3" '
        '--name c1 img ; ignore_errors=no }')

    def sys(*args, **kwargs):
        if args and args[0] == "is-active":
            return (0, "inactive\n", "")
        if args and args[0] == "show" and "--property=ExecStart" in args:
            return (0, exec_start, "")
        return (0, "", "")

    host = FakeHost(
        systemctl_handler=sys,
        gpu_apps=lambda: [(21, 0, 100)],
        proc_unit=lambda pid: "",
        proc_container=lambda pid: "c1" if pid == 21 else "",
        docker_gpus=lambda c: frozenset({0}),
    )
    ok, detail = llm_unit.release_verified(host, "docker-x.service", [0], 4096)
    assert ok is False
    assert detail


# --------------------------------------------------------------- unit_pid

def test_unit_pid():
    host = FakeHost(systemctl_handler=_prop_handler({"MainPID": "12345\n"}))
    assert llm_unit.unit_pid(host, "a.service") == 12345


def test_unit_pid_zero_or_error_is_none():
    host = FakeHost(systemctl_handler=_prop_handler({"MainPID": "0\n"}))
    assert llm_unit.unit_pid(host, "a.service") is None

    def boom(*a, **k):
        raise RuntimeError("失败")
    host = FakeHost(systemctl_handler=boom)
    assert llm_unit.unit_pid(host, "a.service") is None


# ------------------------------------------------------------- unit_containers

_EMPTY_CONTAINERS = {"containers": [], "compose_projects": []}


def test_unit_containers_run_and_stop_dedupe():
    exec_start = (
        '{ path=/usr/bin/docker ; argv[]=docker run --gpus "device=2,3" '
        '--name qwen4-w4a16 img ; ignore_errors=no }')
    exec_stop = (
        '{ path=/usr/bin/docker ; argv[]=/usr/bin/docker stop -t 30 '
        'qwen4-w4a16 ; ignore_errors=no }')
    host = FakeHost(systemctl_handler=_prop_handler({
        "ExecStart": exec_start, "ExecStop": exec_stop}))
    assert llm_unit.unit_containers(host, "a.service") == {
        "containers": ["qwen4-w4a16"], "compose_projects": []}


def test_unit_containers_stop_multiple_names_and_equals_name():
    exec_start = (
        '{ path=/usr/bin/docker ; argv[]=docker run --name=alpha img '
        '; ignore_errors=no }')
    exec_stop = (
        '{ path=/usr/bin/docker ; argv[]=docker stop -t 30 alpha beta '
        '; ignore_errors=no }')
    host = FakeHost(systemctl_handler=_prop_handler({
        "ExecStart": exec_start, "ExecStop": exec_stop}))
    assert llm_unit.unit_containers(host, "a.service") == {
        "containers": ["alpha", "beta"], "compose_projects": []}


def test_unit_containers_compose_path_not_used_as_project_name():
    start = ('{ path=/usr/bin/docker ; argv[]=docker compose -f '
             '/opt/qwen3.8-flash-next-2x/docker-compose.yml up -d '
             '; ignore_errors=no }')
    stop = ('{ path=/usr/bin/docker ; argv[]=docker compose -f '
            '/opt/qwen3.8-flash-next-2x/docker-compose.yml down '
            '; ignore_errors=no }')
    host = FakeHost(systemctl_handler=_prop_handler({
        "ExecStart": start, "ExecStop": stop}))
    assert llm_unit.unit_containers(host, "a.service") == {
        "containers": [], "compose_projects": [],
        "compose_files": ["/opt/qwen3.8-flash-next-2x/docker-compose.yml"]}


def test_unit_containers_compose_explicit_project_name():
    start = ('{ path=/usr/bin/docker ; argv[]=docker compose -f '
             '/opt/app/compose.yml -p my-proj up -d ; ignore_errors=no }')
    host = FakeHost(systemctl_handler=_prop_handler({
        "ExecStart": start, "ExecStop": ""}))
    assert llm_unit.unit_containers(host, "a.service") == {
        "containers": [], "compose_projects": ["my-proj"]}


@pytest.mark.parametrize("project_arg", [
    '"$PROJ"',
    "${PROJ}",
    "'$(echo x)'",
    "`id`",
    "'(proj)'",
    "'good;bad'",
    "'a|b'",
    "'a&b'",
    '"unterminated',
    "good;bad",
])
def test_unit_containers_compose_rejects_shell_meta(project_arg):
    start = (
        '{ path=/usr/bin/docker ; argv[]=docker compose -f '
        '/opt/app/compose.yml -p ' + project_arg + ' up -d '
        '; ignore_errors=no }')
    host = FakeHost(systemctl_handler=_prop_handler({
        "ExecStart": start, "ExecStop": ""}))
    assert llm_unit.unit_containers(host, "a.service") == _EMPTY_CONTAINERS


@pytest.mark.parametrize("file_arg", [
    '"/opt/$DIR/compose.yml"',
    '/opt/a;b/compose.yml',
    '"/opt/`id`/compose.yml"',
    '"/opt/a|b/compose.yml"',
    '"/opt/unterminated',
    'relative/compose.yml',
    '/opt/../etc/passwd',
])
def test_unit_containers_compose_rejects_unsafe_file_value(file_arg):
    start = ('{ path=/usr/bin/docker ; argv[]=docker compose -f '
             + file_arg + ' -p my-proj up -d ; ignore_errors=no }')
    host = FakeHost(systemctl_handler=_prop_handler({
        "ExecStart": start, "ExecStop": ""}))
    assert llm_unit.unit_containers(host, "a.service") == _EMPTY_CONTAINERS


def test_unit_containers_ignores_dynamic_stop_args():
    stop = ('{ path=/bin/sh ; argv[]=docker stop $(docker ps -q) '
            '; ignore_errors=no }')
    host = FakeHost(systemctl_handler=_prop_handler({
        "ExecStart": "", "ExecStop": stop}))
    assert llm_unit.unit_containers(host, "a.service") == _EMPTY_CONTAINERS


def test_unit_containers_none_or_error():
    host = FakeHost(systemctl_handler=_prop_handler({
        "ExecStart": "{ path=/usr/bin/vllm ; argv[]=/usr/bin/vllm serve m ; "
                     "ignore_errors=no }",
        "ExecStop": "",
    }))
    assert llm_unit.unit_containers(host, "a.service") == _EMPTY_CONTAINERS

    def boom(*a, **k):
        raise RuntimeError("失败")
    host = FakeHost(systemctl_handler=boom)
    assert llm_unit.unit_containers(host, "a.service") == _EMPTY_CONTAINERS


# ------------------------------------------------------------ list_unit_files

def test_list_unit_files_filters_and_states(tmp_path):
    (tmp_path / "b.service").write_text("x")
    (tmp_path / "a.service").write_text("x")
    (tmp_path / "c.txt").write_text("x")
    (tmp_path / "dir.service").mkdir()
    (tmp_path / "link.service").symlink_to(tmp_path / "a.service")
    try:
        os.mkfifo(tmp_path / "fifo.service")
    except (AttributeError, OSError):
        pass
    states = {"a.service": "active", "b.service": "inactive"}

    def sys(*args, **kwargs):
        if args and args[0] == "is-active":
            return (0, states.get(args[1], "inactive") + "\n", "")
        return (0, "", "")

    host = FakeHost(systemctl_handler=sys, unit_dir=lambda: str(tmp_path))
    assert llm_unit.list_unit_files(host) == [
        {"name": "a.service", "state": "active"},
        {"name": "b.service", "state": "inactive"},
    ]


def test_list_unit_files_missing_dir_returns_empty(tmp_path):
    host = FakeHost(unit_dir=lambda: str(tmp_path / "不存在"))
    assert llm_unit.list_unit_files(host) == []


# ------------------------------------------------------------------ UnitHost

def test_unit_host_defaults():
    host = llm_unit.UnitHost()
    assert host.unit_dir() == "/etc/systemd/system"
    assert host.proc_unit(999999999) == ""
    assert host.proc_container(999999999) == ""
    assert host.proc_start_epoch(999999999) is None
    started = host.proc_start_epoch(os.getpid())
    assert isinstance(started, float) and started > 0


class _NvidiaSmiResult:
    def __init__(self, stdout, returncode=0):
        self.stdout = stdout
        self.stderr = ""
        self.returncode = returncode


def _install_nvidia_smi(monkeypatch, gpu_out, app_out):
    def fake_run(cmd, *args, **kwargs):
        if "--query-gpu=index,uuid" in cmd:
            return _NvidiaSmiResult(gpu_out)
        if "--query-compute-apps=pid,gpu_uuid,used_memory" in cmd:
            return _NvidiaSmiResult(app_out)
        raise AssertionError(f"意外命令: {cmd}")
    monkeypatch.setattr(llm_unit.subprocess, "run", fake_run)


@pytest.mark.parametrize("gpu_out,app_out", [
    ("", ""),
    ("0, GPU-a\n", "123, GPU-a, [N/A]\n"),
    ("0, GPU-a\n", "123, GPU-a\n"),
    ("0, GPU-a\n", "123, GPU-unknown, 100\n"),
    ("0, \n", "123, GPU-a, 100\n"),
    ("x, GPU-a\n", "123, GPU-a, 100\n"),
])
def test_unit_host_gpu_apps_strict_returns_none(monkeypatch, gpu_out, app_out):
    _install_nvidia_smi(monkeypatch, gpu_out, app_out)
    host = llm_unit.UnitHost()
    assert host.gpu_apps() is None

    def sys(*args, **kwargs):
        if args and args[0] == "is-active":
            return (0, "inactive\n", "")
        return (0, "", "")

    fake = FakeHost(systemctl_handler=sys, gpu_apps=host.gpu_apps)
    ok, detail = llm_unit.release_verified(fake, "a.service", [0], 200)
    assert ok is False
    assert detail


def test_unit_host_gpu_apps_parses_valid_output(monkeypatch):
    _install_nvidia_smi(
        monkeypatch,
        "0, GPU-a\n1, GPU-b\n",
        "11, GPU-b, 1000\n12, GPU-a, 0\n\n",
    )
    assert llm_unit.UnitHost().gpu_apps() == [(11, 1, 1000), (12, 0, 0)]

def test_probe_requests_carry_apikey_when_configured():
    host = FakeHost()
    host._http_get_text = "vllm:num_requests_running 1\nvllm:num_requests_waiting 0\n"
    assert llm_unit.idle_counts(host, "vllm", "u.service", 8000,
                                apikey="sk-unit") == (1, 0)
    assert host.last_http_headers == {
        "Authorization": "Bearer sk-unit", "x-api-key": "sk-unit"}
    host._http_status = 200
    assert llm_unit.is_ready(host, 8000, "/health", apikey="sk-unit")
    assert host.last_http_headers == {
        "Authorization": "Bearer sk-unit", "x-api-key": "sk-unit"}
    host.last_http_headers = {}
    assert llm_unit.is_ready(host, 8000, "/health")
    assert host.last_http_headers == {}

def test_fetch_served_models_parses_and_carries_apikey():
    host = FakeHost()
    host._http_get_text = ('{"object":"list","data":['
                           '{"id":"muse-x"},{"id":"glimmer-x"},'
                           '{"id":"muse-x"},{"id":""}]}')
    got = llm_unit.fetch_served_models(host, 5566, apikey="sk-u")
    assert got == ["muse-x", "glimmer-x"]
    assert host.last_http_headers == {
        "Authorization": "Bearer sk-u", "x-api-key": "sk-u"}
    host._http_get_text = "not json"
    assert llm_unit.fetch_served_models(host, 5566) is None
    host._http_get_text = '{"data":"bad"}'
    assert llm_unit.fetch_served_models(host, 5566) is None
    assert llm_unit.fetch_served_models(host, 0) is None
    assert llm_unit.fetch_served_models(host, True) is None

