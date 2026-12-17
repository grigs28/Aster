"""TTS 网关按组调度/容量语义测试（同模型多 GPU 组并行、组容量、legacy 兼容）。"""

import json
import threading
import time
from types import SimpleNamespace

import pytest

import placement
import queue_sched
import tts_multi.gateway as tg


class FakeResp:
    def __init__(self, status_code=200, content=b"RIFFwav", data=None,
                 headers=None, text="ok"):
        self.status_code = status_code
        self.content = content
        self._data = data if data is not None else {}
        self.headers = headers or {}
        self.text = text

    def json(self):
        return self._data


def _headers(group_id, model="cosyvoice3", gpus="0", workers="1"):
    return {
        "X-Aster-Group-Id": group_id,
        "X-Aster-Model": model,
        "X-Aster-Gpus": gpus,
        "X-Aster-Workers": workers,
        "X-Aster-Mem-Budget-Mb": "0",
    }


def _req(headers=None):
    return SimpleNamespace(
        headers={k.lower(): str(v) for k, v in (headers or {}).items()},
        method="POST", url="/api/speak",
    )


def _wait_until(cond, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


@pytest.fixture(autouse=True)
def clean_gateway(monkeypatch, tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({
        "tts_models": {
            "cosyvoice3": {"enabled": True, "gpus": [0, 1],
                           "workers": 1, "workers_map": {"0": 1, "1": 1},
                           "cards": 1, "concurrency": 1},
            "moss": {"enabled": True, "gpus": [0],
                     "workers": 1, "workers_map": {"0": 1},
                     "cards": 1, "concurrency": 1},
        }
    }), encoding="utf-8")
    monkeypatch.setattr(tg, "SETTINGS_FILE", str(settings))
    monkeypatch.setattr(tg, "_settings_readable", lambda: True)
    monkeypatch.setattr(tg, "_proc_owned_tts", lambda _p: True)
    real_sleep = time.sleep
    monkeypatch.setattr(tg.time, "sleep",
                        lambda _s: real_sleep(min(_s, 0.01)))
    monkeypatch.setattr(tg, "_tts_job_start", lambda *_a: "jid")
    monkeypatch.setattr(tg, "_tts_job_status", lambda *_a: None)
    monkeypatch.setattr(tg, "_service_ready", lambda _m: True)
    tg._GROUP_SCOPE.set(None)
    tg._procs.clear()
    tg._proc_gpus.clear()
    tg._draining.clear()
    getattr(tg, "_KNOWN_GROUPS", {}).clear()
    tg._GROUP_METRICS.clear()
    tg._GROUP_HOLDS.clear()
    tg._sched.unblock("cosyvoice3")
    tg._sched.unblock("moss")
    registry = tg._release_op
    registry.clear()
    registry.update(generation=0, token="", operation_id="", state="idle",
                    models=[], result=None)
    yield
    tg._GROUP_SCOPE.set(None)
    tg._procs.clear()
    tg._proc_gpus.clear()
    tg._draining.clear()
    getattr(tg, "_KNOWN_GROUPS", {}).clear()
    tg._GROUP_METRICS.clear()
    tg._GROUP_HOLDS.clear()
    tg._sched.unblock("cosyvoice3")
    tg._sched.unblock("moss")
    registry.clear()
    registry.update(generation=0, token="", operation_id="", state="idle",
                    models=[], result=None)


def _patch_speak_worker(monkeypatch, on_post):
    def fake_pick(model, adapter=""):
        pool = tg._pool(model)
        return pool[0] if pool else None

    def fake_post(url, **kw):
        return on_post(url, kw)

    monkeypatch.setattr(tg, "_pick_worker_for", fake_pick)
    monkeypatch.setattr(tg.requests, "post", fake_post)


def _speak_thread(text, headers, results, errors):
    def run():
        try:
            r = tg.speak({"model": "cosyvoice3", "text": text},
                         _req(headers))
            results[text] = r.status_code
        except Exception as exc:  # pragma: no cover - 失败时给出原因
            errors[text] = exc
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def test_same_model_two_groups_run_in_parallel(monkeypatch):
    gid0 = placement.make_group_id("TTS", "cosyvoice3", [0])
    gid1 = placement.make_group_id("TTS", "cosyvoice3", [1])
    entered = {}
    lock = threading.Lock()
    both = threading.Event()
    release = threading.Event()

    def on_post(url, kw):
        text = kw["json"]["text"]
        with lock:
            entered[text] = url
            if len(entered) >= 2:
                both.set()
        # 若调度器把两组串行，先到的请求会卡在这里等第二个，超时失败
        assert both.wait(3), f"两 GPU 组未并行，仅进入: {entered}"
        assert release.wait(3)
        return FakeResp(status_code=200, content=b"wav-" + text.encode())

    _patch_speak_worker(monkeypatch, on_post)
    results, errors = {}, {}
    hdr0 = _headers(gid0, gpus="0")
    hdr1 = _headers(gid1, gpus="1")
    t0 = _speak_thread("a", hdr0, results, errors)
    t1 = _speak_thread("b", hdr1, results, errors)
    try:
        assert both.wait(3), f"两组未并行: entered={entered} errors={errors}"
        # 两个组各自并发上限均为 1（scope 校验后的 filtered worker 数）
        snap = tg._sched.snapshot()
        tgt0 = tg._group_target_name("cosyvoice3", gid0)
        tgt1 = tg._group_target_name("cosyvoice3", gid1)
        assert snap["targets"][tgt0]["concurrency"] == 1
        assert snap["targets"][tgt1]["concurrency"] == 1
        assert snap["targets"][tgt0]["active"] == 1
        assert snap["targets"][tgt1]["active"] == 1
    finally:
        release.set()
        t0.join(3)
        t1.join(3)
    assert errors == {}
    assert results == {"a": 200, "b": 200}
    assert set(entered.values()) == {f"http://127.0.0.1:5580/speak",
                                     f"http://127.0.0.1:5581/speak"}


def test_group_capacity_full_waits_inside_group_and_other_group_runs(
        monkeypatch):
    gid0 = placement.make_group_id("TTS", "cosyvoice3", [0])
    gid1 = placement.make_group_id("TTS", "cosyvoice3", [1])
    started = threading.Event()
    releases = {"a": threading.Event(), "b": threading.Event(),
                "c": threading.Event()}
    posts = []
    lock = threading.Lock()

    def on_post(url, kw):
        text = kw["json"]["text"]
        with lock:
            posts.append(text)
        if text == "a":
            started.set()
        assert releases[text].wait(3)
        return FakeResp(status_code=200, content=b"wav-" + text.encode())

    _patch_speak_worker(monkeypatch, on_post)
    results, errors = {}, {}
    hdr0 = _headers(gid0, gpus="0")
    hdr1 = _headers(gid1, gpus="1")
    ta = _speak_thread("a", hdr0, results, errors)
    assert started.wait(3)
    # 另一组在 A 仍占用 GPU0 组容量时可并行进入
    tb = _speak_thread("b", hdr1, results, errors)
    assert _wait_until(lambda: "b" in posts), f"gid1 被 gid0 阻塞: {posts}"
    # 第三请求同属已满的 gid0：必须等待本组容量，不挤占也不阻塞 gid1
    tc = _speak_thread("c", hdr0, results, errors)
    assert _wait_until(
        lambda: tg._group_metrics_snapshot("cosyvoice3", gid0)["waiting"] == 1)
    time.sleep(0.15)
    with lock:
        assert "c" not in posts, "组容量已满时第三请求不得被放行"
    m0 = tg._group_metrics_snapshot("cosyvoice3", gid0)
    m1 = tg._group_metrics_snapshot("cosyvoice3", gid1)
    assert m0["active"] == 1 and m0["waiting"] == 1
    assert m1["active"] == 1 and m1["waiting"] == 0
    # 释放 gid0 的 A：C 在本组获得准入，B 仍独立运行不受影响
    releases["a"].set()
    assert _wait_until(lambda: "c" in posts), "A 释放后同组等待请求应获准入"
    assert "b" not in (results or {})
    m0 = tg._group_metrics_snapshot("cosyvoice3", gid0)
    assert m0["active"] == 1 and m0["waiting"] == 0
    releases["b"].set()
    releases["c"].set()
    ta.join(3)
    tb.join(3)
    tc.join(3)
    assert errors == {}
    assert results == {"a": 200, "b": 200, "c": 200}
    for gid in (gid0, gid1):
        m = tg._group_metrics_snapshot("cosyvoice3", gid)
        assert m["active"] == 0 and m["waiting"] == 0


def test_legacy_requests_keep_model_target_and_pool_concurrency():
    admitted = []
    lock = threading.Lock()
    release = threading.Event()

    def run():
        with tg._admit_scoped("cosyvoice3") as ticket:
            with lock:
                admitted.append(ticket.target)
            release.wait(3)

    threads = [threading.Thread(target=run, daemon=True) for _ in range(2)]
    for t in threads:
        t.start()
    assert _wait_until(lambda: len(admitted) == 2), admitted
    assert admitted == ["cosyvoice3", "cosyvoice3"]
    snap = tg._sched.snapshot()
    assert "cosyvoice3" in snap["targets"]
    assert snap["targets"]["cosyvoice3"]["concurrency"] == 2
    assert snap["targets"]["cosyvoice3"]["active"] == 2
    # 第 3 个 legacy 请求按整池并发 2 排队等待
    third = threading.Thread(target=run, daemon=True)
    third.start()
    assert _wait_until(
        lambda: tg._sched.snapshot()["targets"]["cosyvoice3"]["waiting"] == 1)
    with lock:
        assert len(admitted) == 2
    release.set()
    for t in threads + [third]:
        t.join(3)
    assert _wait_until(lambda: len(admitted) == 3)
    assert set(admitted) == {"cosyvoice3"}
    # legacy model block 语义保持：新提交被 QueueBlocked 拒绝
    tg._sched.block("cosyvoice3")
    with pytest.raises(queue_sched.QueueBlocked):
        tg._sched.submit("cosyvoice3")
    tg._sched.unblock("cosyvoice3")


def test_group_ensure_lock_and_hold_isolated_between_groups():
    gid0 = placement.make_group_id("TTS", "cosyvoice3", [0])
    gid1 = placement.make_group_id("TTS", "cosyvoice3", [1])
    scope0 = tg._group_scope_from_headers(_headers(gid0, gpus="0"))
    scope1 = tg._group_scope_from_headers(_headers(gid1, gpus="1"))

    tok = tg._GROUP_SCOPE.set(scope0)
    try:
        lock0 = tg._ensure_lock("cosyvoice3")
        assert tg._ensure_lock("cosyvoice3") is lock0
    finally:
        tg._GROUP_SCOPE.reset(tok)
    tok = tg._GROUP_SCOPE.set(scope1)
    try:
        lock1 = tg._ensure_lock("cosyvoice3")
        legacy_lock = tg._ensure_lock("moss")
    finally:
        tg._GROUP_SCOPE.reset(tok)
    tok = tg._GROUP_SCOPE.set(None)
    try:
        model_lock = tg._ensure_lock("cosyvoice3")
    finally:
        tg._GROUP_SCOPE.reset(tok)
    # 同模型不同 GPU 组、legacy 模型级加载锁互不串行
    assert lock0 is not lock1
    assert model_lock not in (lock0, lock1)
    assert legacy_lock is not lock0 and legacy_lock is not lock1

    # group A held 不得让 group B 的启动门被 block；A 自己仍 fail-closed
    with tg._GROUP_HOLDS_LOCK:
        tg._GROUP_HOLDS[("cosyvoice3", gid0)] = {
            "state": "held", "token": "lease-0:1",
            "operation_id": "lease-0:1", "scope": scope0,
            "attempt": "x", "generation": 1, "result": {},
        }
    assert tg._sched.is_blocked("cosyvoice3") is False
    tok = tg._GROUP_SCOPE.set(scope1)
    try:
        assert tg._start_blocked("cosyvoice3") is False
    finally:
        tg._GROUP_SCOPE.reset(tok)
    tok = tg._GROUP_SCOPE.set(scope0)
    try:
        assert tg._start_blocked("cosyvoice3") is True
    finally:
        tg._GROUP_SCOPE.reset(tok)


def test_scoped_design_uses_group_target_and_group_metrics(monkeypatch):
    gid0 = placement.make_group_id("TTS", "cosyvoice3", [0])
    started = threading.Event()
    release = threading.Event()
    urls = []

    def fake_pick(model):
        pool = tg._pool(model)
        return pool[0] if pool else None

    def fake_post(url, **kw):
        urls.append(url)
        started.set()
        assert release.wait(3)
        return FakeResp(status_code=200,
                        content=b'{"voice_id":"v1"}',
                        data={"voice_id": "v1"})

    monkeypatch.setattr(tg, "_pick_worker", fake_pick)
    monkeypatch.setattr(tg.requests, "post", fake_post)
    hdr = _headers(gid0, gpus="0")
    req = SimpleNamespace(headers={k.lower(): str(v)
                                   for k, v in hdr.items()})
    results, errors = [], []

    def run():
        try:
            results.append(tg.design(
                {"model": "cosyvoice3", "description": "d", "text": "hi"},
                req))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert started.wait(3)
    metrics = tg._group_metrics_snapshot("cosyvoice3", gid0)
    assert metrics["active"] == 1 and metrics["waiting"] == 0
    target = tg._group_target_name("cosyvoice3", gid0)
    assert tg._sched.target_idle(target) is False
    release.set()
    t.join(3)
    assert errors == []
    assert results and results[0].status_code == 200
    assert urls == ["http://127.0.0.1:5580/voices/design"]
    metrics = tg._group_metrics_snapshot("cosyvoice3", gid0)
    assert metrics["active"] == 0 and metrics["waiting"] == 0
    assert tg._sched.target_idle(target) is True
