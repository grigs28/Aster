"""TTS 网关 hard 卸载与持票 hold 的聚焦回归测试。

不启动真实 worker、不访问 GPU；进程、端口与 BFF 调用均在系统边界替换。
"""
import contextlib
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import queue_sched
import tts_multi.gateway as tg


class FakeProc:
    def __init__(self, pid=100, exited=False, wait_error=None):
        self.pid = pid
        self.returncode = 0 if exited else None
        self.wait_error = wait_error
        self.terminated = 0
        self.killed = 0
        self.waits = 0

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated += 1

    def kill(self):
        self.killed += 1

    def wait(self, timeout=None):
        self.waits += 1
        if self.wait_error is not None:
            raise self.wait_error
        if self.returncode is None:
            self.returncode = -9 if self.killed else 0
        return self.returncode


@pytest.fixture(autouse=True)
def clean_gateway_state(monkeypatch):
    for model in tg.WORKERS:
        tg._sched.unblock(model)
    tg._procs.clear()
    tg._proc_gpus.clear()
    tg._draining.clear()
    getattr(tg, "_KNOWN_GROUPS", {}).clear()
    registry = getattr(tg, "_release_op", None)
    if registry is not None:
        registry.clear()
        registry.update(generation=0, token="", operation_id="", state="idle",
                        models=[], result=None)
    monkeypatch.setattr(tg, "_settings_readable", lambda: True)
    monkeypatch.setattr(tg, "_proc_owned_tts", lambda _p: True)
    monkeypatch.setattr(tg.time, "sleep", lambda _s: None)
    yield
    for model in tg.WORKERS:
        tg._sched.unblock(model)
    tg._procs.clear()
    tg._proc_gpus.clear()
    tg._draining.clear()
    getattr(tg, "_KNOWN_GROUPS", {}).clear()
    tg._resident["model"] = None
    if registry is not None:
        registry.clear()
        registry.update(generation=0, token="", operation_id="", state="idle",
                        models=[], result=None)


def one_pool(model, port, aux=()):
    w = {"port": port, "gpus": [0]}
    if aux:
        w["aux"] = tuple(aux)
    return [w]


def patch_no_external_ports(monkeypatch, calls=None, error=None):
    def kill(port, *args, **kwargs):
        if calls is not None:
            calls.append(port)
        if error is not None:
            raise error
        return True

    monkeypatch.setattr(tg, "_kill_port", kill)
    monkeypatch.setattr(tg, "_kill_port_strict", kill, raising=False)


def test_default_unload_remains_soft_and_unblocks(monkeypatch):
    calls = []
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_wait_idle", lambda _models: [])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    monkeypatch.setattr(tg, "_unload_model",
                        lambda model, hard=False: calls.append((model, hard)))

    assert tg.unload({"model": "moss"}) == {"ok": True}
    assert calls == [("moss", False)]
    assert not tg._sched.is_blocked("moss")


def test_hard_requires_caller_hold_token(monkeypatch):
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    with pytest.raises(HTTPException) as exc:
        tg.unload({"model": "moss", "hard": True})
    assert exc.value.status_code == 400


def test_hard_terminates_tracked_draining_and_all_aux_ports(monkeypatch):
    current = FakeProc(101)
    old = FakeProc(102)
    tg._procs.update({("moss15", 5900): current, ("moss15", 5902): old})
    tg._draining[("moss15", 5902)] = {"since": 0, "pid": 102, "warned": False}
    monkeypatch.setattr(tg, "_pool",
                        lambda _m: one_pool("moss15", 5900, (5901,)))
    monkeypatch.setattr(tg, "_wait_idle", lambda _models: [])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    ports = []
    patch_no_external_ports(monkeypatch, ports)

    result = tg.unload({"model": "moss15", "hard": True,
                        "hold_token": "lease-1:7", "operation_id": "op-1"})

    assert result["ok"] is True
    assert result["hold_token"] == "lease-1:7"
    assert result["operation_id"] == "op-1"
    assert result["hold"] is True and result["blocked"] is True
    assert result["skipped"] == []
    assert current.terminated == 1 and current.waits >= 1
    assert old.terminated == 1 and old.waits >= 1
    assert set(ports) == {5900, 5901, 5902, 5903}
    assert not tg._procs and not tg._draining and not tg._proc_gpus
    assert tg._sched.is_blocked("moss15")


def test_hard_verifies_draining_record_without_proc_and_cleans_metadata(monkeypatch):
    tg._draining[("moss", 5721)] = {"since": 0, "pid": 999, "warned": False}
    tg._proc_gpus[("moss", 5721)] = (0,)
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_wait_idle", lambda _models: [])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    ports = []
    patch_no_external_ports(monkeypatch, ports)

    result = tg.unload({"model": "moss", "hard": True,
                        "hold_token": "lease-draining:1"})

    assert result["ok"] is True
    assert set(ports) == {5720, 5721}
    assert not tg._draining and not tg._proc_gpus


def test_late_live_process_prevents_partial_tracking_cleanup(monkeypatch):
    old = FakeProc(101, exited=True)
    late = FakeProc(102)
    tg._procs[("moss", 5720)] = old
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))

    def add_late_process(_port):
        tg._procs[("moss", 5721)] = late
        return True

    monkeypatch.setattr(tg, "_kill_port_strict", add_late_process, raising=False)
    with pytest.raises(RuntimeError):
        tg._hard_release_model("moss")

    assert tg._procs[("moss", 5720)] is old
    assert tg._procs[("moss", 5721)] is late


def test_hard_kills_live_draining_pid_even_without_listener(monkeypatch):
    tg._draining[("moss", 5721)] = {"since": 0, "pid": 4242, "warned": False}
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_wait_idle", lambda _models: [])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    patch_no_external_ports(monkeypatch)  # 无监听者不能冒充 PID 已退出
    monkeypatch.setattr(tg, "_pid_owned_tts", lambda _pid: True)
    monkeypatch.setattr(tg.os, "pidfd_open", lambda _pid: 424, raising=False)
    closed = []
    monkeypatch.setattr(tg.os, "close", lambda fd: closed.append(fd))
    alive = {"value": True}
    monkeypatch.setattr(tg, "_pid_gone", lambda _pid: not alive["value"])
    signals = []

    def fake_kill(_pid, sig, **_kwargs):
        signals.append(sig)
        alive["value"] = False  # SIGTERM 后 /proc 消失
        return True

    monkeypatch.setattr(tg, "safe_kill", fake_kill)

    result = tg.unload({"model": "moss", "hard": True,
                        "hold_token": "lease-live-pid:1"})

    assert result["ok"] is True
    assert signals == [tg.signal.SIGTERM]
    assert closed == [424]
    assert not tg._draining


def test_hard_fails_when_draining_pid_survives_without_listener(monkeypatch):
    tg._draining[("moss", 5721)] = {"since": 0, "pid": 4243, "warned": False}
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_wait_idle", lambda _models: [])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    patch_no_external_ports(monkeypatch)
    monkeypatch.setattr(tg, "_pid_owned_tts", lambda _pid: True)
    monkeypatch.setattr(tg, "_pid_gone", lambda _pid: False)
    monkeypatch.setattr(tg.os, "pidfd_open", lambda _pid: 425, raising=False)
    monkeypatch.setattr(tg.os, "close", lambda _fd: None)
    monkeypatch.setattr(tg, "HARD_TERM_TIMEOUT_S", 0.01)
    monkeypatch.setattr(tg, "HARD_KILL_TIMEOUT_S", 0.01)
    signals = []
    monkeypatch.setattr(tg, "safe_kill",
                        lambda _pid, sig, **_kw: signals.append(sig) or True)

    with pytest.raises(HTTPException) as exc:
        tg.unload({"model": "moss", "hard": True,
                   "hold_token": "lease-stuck-pid:1"})

    assert exc.value.status_code == 503
    assert signals == [tg.signal.SIGTERM, tg.signal.SIGKILL]
    assert tg._draining[("moss", 5721)]["pid"] == 4243
    assert tg._sched.is_blocked("moss")


def test_termination_exception_keeps_tracking_and_blocks_retry(monkeypatch):
    proc = FakeProc(101, wait_error=TimeoutError("wait failed"))
    tg._procs[("moss", 5720)] = proc
    tg._draining[("moss", 5720)] = {"since": 0, "pid": 101, "warned": False}
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_wait_idle", lambda _models: [])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    patch_no_external_ports(monkeypatch)

    with pytest.raises(HTTPException) as exc:
        tg.unload({"model": "moss", "hard": True, "hold_token": "lease-x:2"})

    assert exc.value.status_code == 503
    assert tg._procs[("moss", 5720)] is proc
    assert ("moss", 5720) in tg._draining
    assert tg._sched.is_blocked("moss")
    assert tg._release_op["state"] == "failed"
    assert tg._release_op["token"] == "lease-x:2"


def test_unknown_tracked_process_is_never_signalled(monkeypatch):
    proc = FakeProc(101)
    tg._procs[("moss", 5720)] = proc
    monkeypatch.setattr(tg, "_proc_owned_tts", lambda _p: False)
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_wait_idle", lambda _models: [])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    patch_no_external_ports(monkeypatch)

    with pytest.raises(HTTPException) as exc:
        tg.unload({"model": "moss", "hard": True, "hold_token": "lease-owner:1"})

    assert exc.value.status_code == 503
    assert proc.terminated == 0 and proc.killed == 0 and proc.waits == 0
    assert tg._procs[("moss", 5720)] is proc


def test_orphan_validation_failure_closes_already_open_pidfds(monkeypatch):
    monkeypatch.setattr(tg, "_port_pids_strict", lambda _port: [101, 102])
    monkeypatch.setattr(tg, "_pid_gone", lambda _pid: False)
    monkeypatch.setattr(tg, "_pid_owned_tts", lambda pid: pid == 101)
    monkeypatch.setattr(tg.os, "pidfd_open", lambda pid: pid + 1000,
                        raising=False)
    closed = []
    monkeypatch.setattr(tg.os, "close", lambda fd: closed.append(fd))

    with pytest.raises(RuntimeError):
        tg._kill_port_strict(5720)

    assert closed == [1101]


def test_unknown_port_state_is_failure_not_zero_health(monkeypatch):
    proc = FakeProc(101, exited=True)
    tg._procs[("moss", 5720)] = proc
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_wait_idle", lambda _models: [])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    patch_no_external_ports(monkeypatch, error=RuntimeError("ss unavailable"))

    with pytest.raises(HTTPException) as exc:
        tg.unload({"model": "moss", "hard": True, "hold_token": "lease-x:3"})

    assert exc.value.status_code == 503
    assert tg._procs[("moss", 5720)] is proc
    assert tg._sched.is_blocked("moss")


def test_hold_resume_conflicts_and_unblock_are_token_scoped(monkeypatch):
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_wait_idle", lambda _models: [])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    patch_no_external_ports(monkeypatch)
    calls = []
    monkeypatch.setattr(tg, "_terminate_tracked_strict",
                        lambda _model: calls.append(_model), raising=False)

    req = {"model": "moss", "hard": True, "hold_token": "lease-a:9",
           "operation_id": "op-a"}
    first = tg.unload(req)
    # 模拟第一次响应丢失：同 token/operation 恢复原代次，不再次终止。
    resumed = tg.unload(dict(req))
    assert resumed == first
    assert calls == ["moss"]

    with pytest.raises(HTTPException) as exc:
        tg.unload({"model": "moss", "hard": True, "hold_token": "lease-b:10"})
    assert exc.value.status_code == 409
    with pytest.raises(HTTPException) as exc:
        tg.unload({"model": "moss", "hard": False})
    assert exc.value.status_code == 409
    with pytest.raises(HTTPException) as exc:
        tg.unload({"model": "moss", "hard": True,
                   "hold_token": "lease-a:9", "operation_id": "other-op"})
    assert exc.value.status_code == 409
    assert tg._sched.is_blocked("moss")

    assert hasattr(tg, "unblock"), "缺少 /api/unblock 处理器"
    with pytest.raises(HTTPException) as exc:
        tg.unblock({"hold_token": "wrong"})
    assert exc.value.status_code == 403
    assert tg._sched.is_blocked("moss")

    released = tg.unblock({"hold_token": "lease-a:9"})
    assert released["ok"] is True and released["blocked"] is False
    assert not tg._sched.is_blocked("moss")
    # unblock 响应丢失后仍可用原 token 幂等重试。
    assert tg.unblock({"hold_token": "lease-a:9"}) == released


def test_unblock_failure_keeps_hold_and_same_token_can_retry(monkeypatch):
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_wait_idle", lambda _models: [])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    patch_no_external_ports(monkeypatch)
    tg.unload({"model": "moss", "hard": True, "hold_token": "lease-u:1"})
    original = tg._sched.unblock
    calls = []

    def fail_once(model):
        calls.append(model)
        original(model)
        if len(calls) == 1:
            raise RuntimeError("injected unblock failure")

    monkeypatch.setattr(tg._sched, "unblock", fail_once)
    with pytest.raises(HTTPException) as exc:
        tg.unblock({"hold_token": "lease-u:1"})
    assert exc.value.status_code == 503
    assert tg._sched.is_blocked("moss")
    assert tg._release_op["state"] == "held"

    monkeypatch.setattr(tg._sched, "unblock", original)
    assert tg.unblock({"hold_token": "lease-u:1"})["blocked"] is False
    assert not tg._sched.is_blocked("moss")


def test_old_token_cannot_unload_a_new_generation(monkeypatch):
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_wait_idle", lambda _models: [])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    patch_no_external_ports(monkeypatch)
    tg.unload({"model": "moss", "hard": True, "hold_token": "old:1"})
    tg.unblock({"hold_token": "old:1"})
    tg.unload({"model": "moss", "hard": True, "hold_token": "new:2"})

    with pytest.raises(HTTPException) as exc:
        tg.unload({"model": "moss", "hard": True, "hold_token": "old:1"})
    assert exc.value.status_code == 409
    with pytest.raises(HTTPException) as exc:
        tg.unblock({"hold_token": "old:1"})
    assert exc.value.status_code == 403
    assert tg._release_op["token"] == "new:2"
    assert tg._sched.is_blocked("moss")


def test_direct_start_and_ensure_obey_blocked(monkeypatch):
    real_start = tg._start
    tg._sched.block("moss")
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_reconcile_draining", lambda _m: None)
    monkeypatch.setattr(tg, "_alive_workers", lambda _m: [])
    monkeypatch.setattr(tg, "_loaded_workers", lambda _m: [])
    monkeypatch.setattr(tg, "_unload_asr", lambda *a, **k: True)
    start = SimpleNamespace(calls=0)

    def forbidden_start(_model, _w):
        start.calls += 1
        return False

    monkeypatch.setattr(tg, "_start", forbidden_start)
    popen = SimpleNamespace(calls=0)
    monkeypatch.setattr(tg.subprocess, "Popen",
                        lambda *a, **k: setattr(popen, "calls", popen.calls + 1))

    # 恢复真实 _start 验证最底层 Popen 门控。
    monkeypatch.setattr(tg, "_start", real_start)
    tg._sched.block("moss")
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_proc_owned_tts", lambda _p: True)
    monkeypatch.setattr(tg.subprocess, "Popen",
                        lambda *a, **k: setattr(popen, "calls", popen.calls + 1))
    assert tg._start("moss", {"port": 5720, "gpus": [0]}) is False
    assert tg._ensure_worker("moss") is None
    assert tg._ensure_model("moss") is False
    assert popen.calls == 0


def test_speak_load_clone_design_preload_and_reconcile_do_not_bypass_hold(monkeypatch):
    real_reconcile = tg._reconcile_draining
    for model in tg.WORKERS:
        tg._sched.block(model)
    monkeypatch.setattr(tg, "_pool", lambda m: one_pool(m, tg.WORKERS[m]["port"]))
    monkeypatch.setattr(tg, "_reconcile_draining", lambda _m: None)
    monkeypatch.setattr(tg, "_alive_workers", lambda _m: [])
    monkeypatch.setattr(tg, "_loaded_workers", lambda _m: [])
    monkeypatch.setattr(tg, "_unload_asr", lambda *a, **k: True)
    monkeypatch.setattr(tg, "_lora_meta", lambda *a, **k: {})
    monkeypatch.setattr(tg.os.path, "isdir", lambda _p: True)
    starts = []
    ensures = []
    popens = []
    monkeypatch.setattr(tg, "_start", lambda *a: starts.append(a) or False)
    monkeypatch.setattr(tg, "_service_ready", lambda *a: ensures.append(a) or True)
    monkeypatch.setattr(tg.subprocess, "Popen", lambda *a, **k: popens.append(a))

    for call in (
        lambda: tg.speak({"model": "moss", "text": "hello"}),
        lambda: tg.load({"model": "moss"}),
        lambda: tg.design({"model": "moss-vg", "text": "hello"}),
    ):
        with pytest.raises(queue_sched.QueueBlocked):
            call()

    with pytest.raises(HTTPException):
        tg.clone(file=SimpleNamespace(), model="moss")
    with pytest.raises(HTTPException):
        tg.lora_preload({"model": "qwen3-tts", "adapter_id": "adapter"})

    proc = FakeProc(101)
    tg._procs[("moss", 5721)] = proc
    tg._draining[("moss", 5721)] = {"since": 0, "pid": 101, "warned": False}
    drain_stop = []
    monkeypatch.setattr(tg, "_drain_stop_worker", lambda *a: drain_stop.append(a))
    monkeypatch.setattr(tg, "_probe_active", lambda *a: 0)
    # 调用真实后台对账函数（上面 monkeypatch 仅用于其他入口）。
    monkeypatch.setattr(tg, "_reconcile_draining", real_reconcile)
    tg._reconcile_draining("moss")

    assert starts == [] and ensures == [] and popens == [] and drain_stop == []
    assert tg._procs[("moss", 5721)] is proc


def test_check_and_start_cannot_insert_into_hold(monkeypatch):
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    monkeypatch.setattr(tg, "_unload_model", lambda *a, **k: None)
    blocked = threading.Event()
    finish = threading.Event()

    def wait_idle(_models):
        blocked.set()
        assert finish.wait(2)
        return []

    monkeypatch.setattr(tg, "_wait_idle", wait_idle)
    popens = []
    monkeypatch.setattr(tg.subprocess, "Popen",
                        lambda *a, **k: popens.append(a) or FakeProc(500))
    monkeypatch.setattr(tg, "_alive_port", lambda *a, **k: True)
    hard = threading.Thread(target=tg.unload, args=({
        "model": "moss", "hard": True, "hold_token": "lease-race:1"},))
    hard.start()
    assert blocked.wait(2)
    starter = threading.Thread(
        target=tg._start, args=("moss", {"port": 5720, "gpus": [0]}))
    starter.start()
    try:
        time.sleep(0.05)
        finish.set()
        hard.join(2)
        starter.join(2)
    finally:
        finish.set()
        hard.join(2)
        starter.join(2)
    assert not hard.is_alive() and not starter.is_alive()
    assert popens == []
    assert tg._sched.is_blocked("moss")


def test_reconcile_live_bare_pid_survives_then_hard_stays_failed(monkeypatch):
    tg._draining[("moss", 5721)] = {"since": 0, "pid": 4343, "warned": False}
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_pid_gone", lambda _pid: False)
    monkeypatch.setattr(tg, "_pid_owned_tts", lambda _pid: True)
    monkeypatch.setattr(tg.os, "pidfd_open", lambda _pid: 434, raising=False)
    monkeypatch.setattr(tg.os, "close", lambda _fd: None)
    monkeypatch.setattr(tg, "safe_kill", lambda *_a, **_kw: True)
    monkeypatch.setattr(tg, "HARD_TERM_TIMEOUT_S", 0.01)
    monkeypatch.setattr(tg, "HARD_KILL_TIMEOUT_S", 0.01)
    monkeypatch.setattr(tg, "_wait_idle", lambda _models: [])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    patch_no_external_ports(monkeypatch)

    tg._reconcile_draining_unlocked("moss")
    with pytest.raises(HTTPException) as exc:
        tg.unload({"model": "moss", "hard": True,
                   "hold_token": "lease-reconcile-live:1"})

    assert exc.value.status_code == 503
    assert tg._draining[("moss", 5721)]["pid"] == 4343


def test_reconcile_clears_bare_draining_after_confirmed_exit(monkeypatch):
    tg._draining[("moss", 5721)] = {"since": 0, "pid": 4344, "warned": False}
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_pid_gone", lambda _pid: True)

    tg._reconcile_draining_unlocked("moss")

    assert ("moss", 5721) not in tg._draining


def test_admitted_request_releases_active_while_hard_drains(monkeypatch):
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    monkeypatch.setattr(tg, "_unload_model", lambda *a, **k: None)
    ticket = tg._sched.submit("moss")
    assert ticket._event.wait(1)
    worker_done = threading.Event()
    worker_error = []

    def finish_admitted():
        try:
            # 旧实现 hard 持 _release_op_lock 调 _wait_idle，这里将互等。
            tg._reconcile_draining("moss")
            ticket.release()
            worker_done.set()
        except Exception as exc:
            worker_error.append(exc)

    def wait_idle(_models):
        thread = threading.Thread(target=finish_admitted)
        thread.start()
        thread.join(0.5)
        return [] if worker_done.is_set() else ["moss"]

    monkeypatch.setattr(tg, "_wait_idle", wait_idle)
    try:
        result = tg.unload({"model": "moss", "hard": True,
                            "hold_token": "lease-drain-lock:1"})
    finally:
        ticket.release()
    assert worker_error == []
    assert worker_done.is_set(), "已准入请求未能取得锁并释放 active"
    assert ticket.state == queue_sched.Ticket.RELEASED
    assert result["hold"] is True


def test_reconcile_probe_zero_does_not_clear_live_bare_pid(monkeypatch):
    tg._draining[("moss", 5721)] = {"since": 0, "pid": 4545, "warned": False}
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_pid_gone", lambda _pid: False)
    monkeypatch.setattr(tg, "_probe_active", lambda *_a: 0)
    monkeypatch.setattr(tg, "_drain_stop_worker", lambda *_a: True)

    tg._reconcile_draining_unlocked("moss")

    assert tg._draining[("moss", 5721)]["pid"] == 4545


def test_reconcile_old_gone_preserves_replacement_proc_and_hard_checks_it(monkeypatch):
    key = ("moss", 5720)
    replacement = FakeProc(202)
    tg._procs[key] = replacement
    tg._proc_gpus[key] = (0,)
    tg._draining[key] = {"since": 0, "pid": 101, "warned": False}
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_pid_gone", lambda pid: pid == 101)
    monkeypatch.setattr(tg, "_proc_owned_tts", lambda _p: True)
    monkeypatch.setattr(tg, "_wait_idle", lambda _models: [])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    patch_no_external_ports(monkeypatch)

    tg._reconcile_draining_unlocked("moss")

    assert key not in tg._draining
    assert tg._procs[key] is replacement
    assert tg._proc_gpus[key] == (0,)
    result = tg.unload({"model": "moss", "hard": True,
                        "hold_token": "lease-replacement:1"})
    assert result["hold"] is True
    assert replacement.terminated == 1 and replacement.waits >= 1
    assert key not in tg._procs


def test_reconcile_pending_old_gone_preserves_replacement_proc(monkeypatch):
    key = ("moss", 5720)
    replacement = FakeProc(202)

    class ReplacingPidProc(FakeProc):
        @property
        def pid(self):
            # tracked→draining 建记录后、pending 清理前发生 PID 替换。
            tg._procs[key] = replacement
            return 101

        @pid.setter
        def pid(self, value):
            self._pid = value

    tg._procs[key] = ReplacingPidProc(101)
    tg._proc_gpus[key] = (0,)
    monkeypatch.setattr(tg, "_pool", lambda _m: [])
    monkeypatch.setattr(tg, "_pid_gone", lambda pid: pid == 101)

    tg._reconcile_draining_unlocked("moss")

    assert key not in tg._draining
    assert tg._procs[key] is replacement
    assert tg._proc_gpus[key] == (0,)


def test_reconcile_new_popen_does_not_hide_live_old_pid(monkeypatch):
    current = FakeProc(202)
    tg._procs[("moss", 5720)] = current
    tg._draining[("moss", 5720)] = {"since": 0, "pid": 101, "warned": False}
    monkeypatch.setattr(tg, "_pool", lambda _m: one_pool("moss", 5720))
    monkeypatch.setattr(tg, "_pid_gone", lambda _pid: False)
    monkeypatch.setattr(tg, "_probe_active", lambda *_a: 0)
    monkeypatch.setattr(tg, "_drain_stop_worker", lambda *_a: True)

    tg._reconcile_draining_unlocked("moss")

    assert tg._draining[("moss", 5720)]["pid"] == 101
    assert tg._procs[("moss", 5720)] is current


def test_start_does_not_replace_exited_popen_while_old_draining_pid_lives(monkeypatch):
    current = FakeProc(202, exited=True)
    tg._procs[("moss", 5720)] = current
    tg._draining[("moss", 5720)] = {"since": 0, "pid": 101, "warned": False}
    monkeypatch.setattr(tg, "_pid_gone", lambda _pid: False)
    popens = []
    monkeypatch.setattr(tg.subprocess, "Popen",
                        lambda *a, **k: popens.append(a) or FakeProc(303))
    monkeypatch.setattr(tg, "_alive_port", lambda *_a, **_k: True)

    assert tg._start("moss", {"port": 5720, "gpus": [0]}) is False
    assert popens == []
    assert tg._draining[("moss", 5720)]["pid"] == 101
    assert tg._procs[("moss", 5720)] is current


@pytest.mark.parametrize("entry", ["load", "speak"])
def test_admission_context_exists_before_wait_returns(monkeypatch, entry):
    monkeypatch.setattr(tg, "_pool", lambda m:
                        one_pool("moss", 5720) if m == "moss" else [])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    monkeypatch.setattr(tg, "_unload_model", lambda *a, **k: None)
    monkeypatch.setattr(tg, "_alive_workers", lambda _m: [])
    monkeypatch.setattr(tg, "_tts_job_start", lambda *_a: None)
    monkeypatch.setattr(tg, "_tts_job_status", lambda *_a: None)
    monkeypatch.setattr(tg, "_pick_worker_for",
                        lambda *_a: {"port": 5720, "gpus": [0]})
    monkeypatch.setattr(tg.requests, "post", lambda *a, **k: SimpleNamespace(
        status_code=200, content=b"wav", headers={}))
    service_auth = []
    monkeypatch.setattr(tg, "_service_ready",
                        lambda model: service_auth.append(
                            tg._has_active_admission(model)) or True)

    admitted = threading.Event()
    allow_wait_return = threading.Event()
    drain_started = threading.Event()
    worker_done = threading.Event()
    registrations = []
    wait_tickets = []
    original_wait = queue_sched.Ticket.wait

    def gated_wait(ticket):
        original_wait(ticket)
        wait_tickets.append(ticket)
        registrations.append(tg._admission_ticket.get())
        admitted.set()               # scheduler 已 ADMITTED，wait 尚未返回
        assert allow_wait_return.wait(2)

    monkeypatch.setattr(queue_sched.Ticket, "wait", gated_wait)
    worker_error = []

    def run_entry():
        try:
            if entry == "load":
                tg.load({"model": "moss"})
            else:
                tg.speak({"model": "moss", "text": "hello"},
                         request=SimpleNamespace(headers={}))
        except Exception as exc:
            worker_error.append(exc)
        finally:
            worker_done.set()

    worker = threading.Thread(target=run_entry)
    worker.start()
    assert admitted.wait(1)

    def wait_idle(models):
        drain_started.set()
        worker.join(1)
        return [] if all(tg._sched.target_idle(m) for m in models) else ["moss"]

    monkeypatch.setattr(tg, "_wait_idle", wait_idle)
    hard_result = []
    hard_error = []
    hard = threading.Thread(target=lambda: _call_capture(
        tg.unload, {"model": "moss", "hard": True,
                    "hold_token": f"lease-wait-window:{entry}"},
        hard_result, hard_error))
    hard.start()
    assert drain_started.wait(1)
    allow_wait_return.set()
    worker.join(2)
    hard.join(2)

    assert registrations == wait_tickets, \
        "ticket.wait 返回前必须已登记 admission context"
    assert worker_error == []
    assert service_auth == [True]
    assert hard_error == [] and hard_result[0]["hold"] is True


def test_preblocked_admitted_load_can_start_before_hard(monkeypatch):
    monkeypatch.setattr(tg, "_pool", lambda m:
                        one_pool("moss", 5720) if m == "moss" else [])
    monkeypatch.setattr(tg, "_with_switch_locks",
                        lambda _m: contextlib.nullcontext())
    monkeypatch.setattr(tg, "_loaded_workers", lambda _m: [])
    monkeypatch.setattr(tg, "_alive_workers", lambda _m: [])
    monkeypatch.setattr(tg, "_bff_image_busy", lambda: False)
    monkeypatch.setattr(tg, "_free_mem_for", lambda _gpus: 64000)
    monkeypatch.setattr(tg, "_gpu_total", lambda _gpu: 64000)
    monkeypatch.setattr(tg, "_wait_free_for", lambda *_a: True)
    monkeypatch.setattr(tg, "_bff_release_image_backends", lambda *a, **k: None)
    monkeypatch.setattr(tg, "_reconcile_draining_unlocked", lambda _m: None)
    starts = []
    monkeypatch.setattr(tg, "_start", lambda *_a: starts.append(1) or True)
    monkeypatch.setattr(tg, "_ensure_model",
                        lambda model: tg._ensure_worker(model) is not None)
    hard_calls = []
    monkeypatch.setattr(tg, "_unload_model",
                        lambda *a, **k: hard_calls.append(
                            threading.current_thread().name))
    original_service = tg._service_ready
    service_entered = threading.Event()
    proceed = threading.Event()
    drain_started = threading.Event()
    worker_done = threading.Event()
    worker_error = []

    def gated_service(model):
        service_entered.set()          # load 已 ADMITTED/active=1，尚未 start
        assert proceed.wait(2)
        return original_service(model)

    monkeypatch.setattr(tg, "_service_ready", gated_service)

    def run_load():
        try:
            tg.load({"model": "moss"})
        except Exception as exc:
            worker_error.append(exc)
        finally:
            worker_done.set()

    worker = threading.Thread(target=run_load, name="admitted-load")
    worker.start()
    assert service_entered.wait(1)

    def wait_idle(models):
        drain_started.set()
        worker.join(1)
        return [] if all(tg._sched.target_idle(m) for m in models) else ["moss"]

    monkeypatch.setattr(tg, "_wait_idle", wait_idle)
    req = {"model": "moss", "hard": True,
           "hold_token": "lease-active-start:1"}
    hard_result = []
    hard_error = []
    hard = threading.Thread(target=lambda: _call_capture(
        tg.unload, req, hard_result, hard_error), name="hard-release")
    hard.start()
    assert drain_started.wait(1)
    reentry_result = []
    reentry_error = []
    reentry = threading.Thread(target=lambda: _call_capture(
        tg.unload, dict(req), reentry_result, reentry_error))
    reentry.start()
    proceed.set()
    worker.join(2)
    hard.join(2)
    reentry.join(2)

    assert worker_error == [], "block 前已 active 的 load 不应被 503"
    assert starts == [1], "既有 active 的必需 worker-start 必须完成"
    assert hard_error == [] and hard_result[0]["hold"] is True
    assert hard_calls == ["admitted-load", "hard-release"], \
        "同 token 重入不得执行第二个 hard"
    if reentry_error:
        assert reentry_error[0].status_code == 409
    else:
        assert reentry_result[0] == hard_result[0]
    assert tg._sched.target_idle("moss")


def _call_capture(func, arg, results, errors):
    try:
        results.append(func(arg))
    except Exception as exc:
        errors.append(exc)


def test_health_hard_budget_grows_with_workers_and_covers_components(monkeypatch):
    monkeypatch.setattr(tg, "_alive_workers", lambda _m: [])
    monkeypatch.setattr(tg, "_pool",
                        lambda _m: one_pool("moss", 5720) if _m == "moss" else [])
    first = tg.health()["hard_release_budget_s"]
    # 300 drain + 125 worker + 25 port + 126 Qwen BFF/探测 + 60 margin。
    assert first == 636
    assert type(first) is int

    monkeypatch.setattr(tg, "_pool",
                        lambda _m: one_pool("moss", 5720) + one_pool("moss", 5721)
                        if _m == "moss" else [])
    second = tg.health()["hard_release_budget_s"]
    # 新增一个 worker：软卸载+健康 125s，新增一个端口终止预算 25s。
    assert second == 786
    assert second > first

    tg._procs[("moss15", 5900)] = FakeProc(101, exited=True)
    tg._draining[("moss15", 5902)] = {"since": 0, "pid": 102, "warned": False}
    monkeypatch.setattr(tg, "_pool", lambda _m:
                        one_pool("moss15", 5900, (5901,))
                        if _m == "moss15" else [])
    detailed = tg.health()["hard_release_budget_s"]
    # 300 + 125 worker + 150 tracked/bare/ports + 126 Qwen + 60 margin。
    assert detailed == 761

    tg._procs.clear()
    tg._draining.clear()
    monkeypatch.setattr(tg, "_pool", lambda _m:
                        one_pool("qwen3-tts", 5940)
                        if _m == "qwen3-tts" else [])
    qwen = tg.health()["hard_release_budget_s"]
    # Qwen 另含 BFF unload 120s 和两次状态探测 6s。
    assert qwen == 636


def test_scheduler_never_admits_queued_ticket_after_block():
    sched = queue_sched.Scheduler(
        limit_fn=lambda: 10, timeout_fn=lambda: 1,
        debounce_fn=lambda: 0, hot_fn=lambda: "moss",
        concurrency_fn=lambda _target: 1)
    try:
        ticket = sched.submit("moss")
        assert ticket._event.wait(1)
        ticket.release()
        waiting = sched.submit("moss")
        sched.block("moss")
        time.sleep(0.05)
        assert sched.is_blocked("moss")
        assert waiting.state == queue_sched.Ticket.WAITING
        sched.unblock("moss")
        assert waiting._event.wait(1)
        waiting.release()
    finally:
        sched.stop()
