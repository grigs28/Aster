"""网关缩池对账（draining）单元测试。

只使用 mock 的 Popen / 健康探针 / 进程表，不启动真实模型进程、不占 GPU。
覆盖：缩池空闲即停、忙实例任务结束后才停、配置不变不动、端口复用等旧进程退出。
"""
import pytest

import tts_multi.gateway as tg
import asr_multi.gateway as ag


class FakeProc:
    """最小 Popen 替身：poll 可控，terminate/kill 记为已退出。"""

    def __init__(self, pid, exit_after_polls=None):
        self.pid = pid
        self.returncode = None
        self.terminated = False
        self.killed = False
        self._polls = 0
        self._exit_after = exit_after_polls

    def poll(self):
        self._polls += 1
        if self.returncode is not None:
            return self.returncode
        if self._exit_after is not None and self._polls > self._exit_after:
            self.returncode = 0
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    # 测试用假 pool，不读真实 settings.json
    monkeypatch.setattr(tg, "_settings_readable", lambda: True)
    monkeypatch.setattr(ag, "_settings_readable", lambda: True)
    for mod in (tg, ag):
        mod._procs.clear()
        mod._proc_gpus.clear()
        mod._draining.clear()
    yield
    for mod in (tg, ag):
        mod._procs.clear()
        mod._proc_gpus.clear()
        mod._draining.clear()


# ── TTS ──────────────────────────────────────────────────────────

def _tts_pool(monkeypatch, ports):
    monkeypatch.setattr(tg, "_pool",
                        lambda model: [{"port": p, "gpus": [0]} for p in ports])


def test_tts_shrink_idle_worker_stopped(monkeypatch):
    model, keep, stale = "moss", 5720, 5721
    _tts_pool(monkeypatch, [keep])
    p_keep, p_stale = FakeProc(101), FakeProc(102)
    tg._procs.update({(model, keep): p_keep, (model, stale): p_stale})
    tg._proc_gpus.update({(model, keep): (0,), (model, stale): (0,)})
    monkeypatch.setattr(tg, "_probe_active", lambda port, m: 0)
    monkeypatch.setattr(tg, "_proc_owned_tts", lambda p: True)
    monkeypatch.setattr(tg, "_kill_port", lambda port: None)

    tg._reconcile_draining(model)

    assert (model, keep) in tg._procs
    assert (model, stale) not in tg._procs
    assert p_stale.terminated and not p_keep.terminated
    assert (model, stale) not in tg._draining


def test_tts_busy_worker_stopped_after_task(monkeypatch):
    model, stale = "moss", 5721
    _tts_pool(monkeypatch, [5720])
    p_stale = FakeProc(102)
    tg._procs[(model, stale)] = p_stale
    tg._proc_gpus[(model, stale)] = (0,)
    active = iter([1, 0])
    monkeypatch.setattr(tg, "_probe_active",
                        lambda port, m: next(active, 0))
    monkeypatch.setattr(tg, "_proc_owned_tts", lambda p: True)
    monkeypatch.setattr(tg, "_kill_port", lambda port: None)

    tg._reconcile_draining(model)
    assert (model, stale) in tg._procs, "active>0 时不能停"
    assert (model, stale) in tg._draining
    assert not p_stale.terminated

    tg._reconcile_draining(model)
    assert (model, stale) not in tg._procs
    assert p_stale.terminated
    assert (model, stale) not in tg._draining


def test_tts_config_unchanged_does_nothing(monkeypatch):
    model = "moss"
    _tts_pool(monkeypatch, [5720, 5721])
    tg._procs.update({(model, 5720): FakeProc(101),
                      (model, 5721): FakeProc(102)})
    tg._proc_gpus.update({(model, 5720): (0,), (model, 5721): (0,)})

    def boom(*a, **k):
        raise AssertionError("配置不变时不应探测或停止")

    monkeypatch.setattr(tg, "_probe_active", boom)
    monkeypatch.setattr(tg, "_drain_stop_worker", boom)

    tg._reconcile_draining(model)
    assert set(tg._procs) == {(model, 5720), (model, 5721)}
    assert not tg._draining


def test_tts_port_reuse_waits_old_exit_then_starts(monkeypatch):
    model, port = "moss", 5721
    old = FakeProc(102, exit_after_polls=2)     # 等待期间自行退出
    new = FakeProc(202)
    tg._procs[(model, port)] = old
    tg._proc_gpus[(model, port)] = (0,)
    tg._draining[(model, port)] = {"since": 0, "pid": old.pid,
                                   "warned": False}
    calls = []

    def fake_popen(cmd, **kwargs):
        calls.append(cmd)
        return new

    monkeypatch.setattr(tg.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(tg, "_alive_port", lambda p, m=None: True)
    monkeypatch.setattr(tg, "_kill_port", lambda p: None)

    # 旧进程仍在：立即失败，不阻塞请求线程
    assert tg._start(model, {"port": port, "gpus": [0]}) is False
    assert calls == []
    # 对账在任务结束后停掉旧进程；下一次启动才按新配置拉起
    old.returncode = 0
    ok = tg._start(model, {"port": port, "gpus": [0]})

    assert ok is True
    assert tg._procs[(model, port)] is new, "必须重新拉起，不能复用旧进程"
    assert (model, port) not in tg._draining
    assert len(calls) == 1


# ── ASR ──────────────────────────────────────────────────────────

def _asr_pool(monkeypatch, ports):
    monkeypatch.setattr(ag, "_pool",
                        lambda model: [{"port": p, "gpus": [0]} for p in ports])


def test_asr_shrink_idle_worker_stopped(monkeypatch):
    model, keep, stale = "paraformer-zh", 5760, 5761
    _asr_pool(monkeypatch, [keep])
    p_keep, p_stale = FakeProc(301), FakeProc(302)
    ag._procs.update({(model, keep): p_keep, (model, stale): p_stale})
    ag._proc_gpus.update({(model, keep): (0,), (model, stale): (0,)})
    monkeypatch.setattr(ag, "_health",
                        lambda port, m=None: {"ok": True, "loaded": True,
                                              "active": 0})
    monkeypatch.setattr(ag, "_proc_owned", lambda p: True)

    ag._reconcile_draining(model)

    assert (model, keep) in ag._procs
    assert (model, stale) not in ag._procs
    assert p_stale.terminated and not p_keep.terminated
    assert (model, stale) not in ag._draining


def test_asr_busy_worker_stopped_after_task(monkeypatch):
    model, stale = "paraformer-zh", 5761
    _asr_pool(monkeypatch, [5760])
    p_stale = FakeProc(302)
    ag._procs[(model, stale)] = p_stale
    ag._proc_gpus[(model, stale)] = (0,)
    # 第 1 次对账探针=1（忙）；第 2 次对账=0；_stop_workers 内部复核=0
    states = iter([1, 0, 0])
    monkeypatch.setattr(ag, "_health",
                        lambda port, m=None: {"ok": True, "loaded": True,
                                              "active": next(states, 0)})
    monkeypatch.setattr(ag, "_proc_owned", lambda p: True)

    ag._reconcile_draining(model)
    assert (model, stale) in ag._procs, "active>0 时不能停"
    assert (model, stale) in ag._draining
    assert not p_stale.terminated

    ag._reconcile_draining(model)
    assert (model, stale) not in ag._procs
    assert p_stale.terminated
    assert (model, stale) not in ag._draining


def test_asr_config_unchanged_does_nothing(monkeypatch):
    model = "paraformer-zh"
    _asr_pool(monkeypatch, [5760, 5761])
    ag._procs.update({(model, 5760): FakeProc(301),
                      (model, 5761): FakeProc(302)})
    ag._proc_gpus.update({(model, 5760): (0,), (model, 5761): (0,)})

    def boom(*a, **k):
        raise AssertionError("配置不变时不应探测或停止")

    monkeypatch.setattr(ag, "_health", boom)
    monkeypatch.setattr(ag, "_stop_workers", boom)

    ag._reconcile_draining(model)
    assert set(ag._procs) == {(model, 5760), (model, 5761)}
    assert not ag._draining


def test_asr_port_reuse_waits_old_exit_then_starts(monkeypatch):
    model, port = "paraformer-zh", 5761
    old = FakeProc(302, exit_after_polls=2)
    new = FakeProc(402)
    ag._procs[(model, port)] = old
    ag._proc_gpus[(model, port)] = (0,)
    ag._draining[(model, port)] = {"since": 0, "pid": old.pid,
                                   "warned": False}
    calls = []

    def fake_popen(cmd, **kwargs):
        calls.append(cmd)
        return new

    monkeypatch.setattr(ag.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(ag, "_free_mem", lambda gpu: 1 << 30)
    monkeypatch.setattr(ag, "_health",
                        lambda port, m=None: {"ok": True, "loaded": True,
                                              "active": 0})

    assert ag._start(model, {"port": port, "gpus": [0]}) is False
    assert calls == []
    old.returncode = 0
    ok = ag._start(model, {"port": port, "gpus": [0]})

    assert ok is True
    assert ag._procs[(model, port)] is new, "必须重新拉起，不能复用旧进程"
    assert (model, port) not in ag._draining
    assert len(calls) == 1
