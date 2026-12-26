"""LLM 域节点侧生命周期（llm_domain.py）测试。

覆盖：
- 空调度表时全部是空操作，不调用任何 units 原语；
- 模型级心跳的字段、available/loaded/actual_gpus 与 placement 解析；
- 空闲只退租（warm）、冷退租（stop→verify→release 顺序与失败闭环）；
- 在途不退租；暖组同模型 adopt 复用；让路立即冷退租与解除恢复；
- evict_for_prepare（跨域停全部相交 unit、同域保留请求模型自己的 unit、失败不放行）；
- active_lease_domains / warm_on_gpus / has_active_same_domain_group / managed_gpu_pids；
- 保活节拍续租与释放重试；
- units 模块缺失时按空调度表安全返回。
"""

import copy
import os
import tempfile
import threading
import time

import pytest

TMP = tempfile.mkdtemp(prefix="imagehub-llm-domain-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import placement  # noqa: E402
import llm_domain  # noqa: E402


def _row(unit="llm-a.service", gpus=(2, 3), concurrency=4, port=8000,
         kind="vllm", enabled=True, health_path="/health"):
    gpus = list(gpus)
    return {
        "enabled": bool(enabled),
        "unit": unit,
        "kind": kind,
        "gpus": gpus,
        "port": int(port),
        "concurrency": int(concurrency),
        "health_path": health_path,
        "cards": len(gpus),
        "workers": 1,
        "workers_map": {str(g): (1 if i == 0 else 0)
                        for i, g in enumerate(gpus)},
    }


class FakeHost:
    """假 host：只提供 llm_unit.C3 约定的 host 方法。"""

    def __init__(self, log):
        self.log = log
        self.apps = []
        self.proc_units = {}
        self.proc_containers = {}
        self.container_names = {}
        self.container_projects = {}
        self.container_files = {}

    def gpu_apps(self):
        self.log.append(("host.gpu_apps",))
        return list(self.apps) if self.apps is not None else None

    def proc_unit(self, pid):
        self.log.append(("host.proc_unit", pid))
        return self.proc_units.get(pid, "")

    def proc_container(self, pid):
        self.log.append(("host.proc_container", pid))
        return self.proc_containers.get(pid, "")

    def docker_gpus(self, container):
        self.log.append(("host.docker_gpus", container))
        return None

    def docker_container_name(self, container):
        return self.container_names.get(str(container), "")

    def docker_container_project(self, container):
        return self.container_projects.get(str(container), "")

    def docker_container_config_files(self, container):
        return list(self.container_files.get(str(container), []))


class FakeUnits:
    """假 llm_unit 模块：记录所有原语调用并返回预设结果。"""

    def __init__(self, log):
        self.log = log
        self.files = []
        self.states = {}
        self.declared = {}
        self.actual = {}
        self.idle = {}
        self.ready = {}
        self.containers = {}
        self.start_ok = True
        self.stop_ok = True
        self.verify = (True, "")
        self.start_started = threading.Event()
        self.start_gate = None
        self.stop_started = threading.Event()
        self.stop_gate = None
        self.stop_hook = None

    def _rec(self, name, *args):
        self.log.append((name,) + args)

    def unit_state(self, host, unit):
        self._rec("unit_state", host, unit)
        return self.states.get(unit, "inactive")

    def unit_declared_gpus(self, host, unit):
        self._rec("unit_declared_gpus", host, unit)
        return self.declared.get(unit)

    def idle_counts(self, host, kind, unit, port, apikey=""):
        self._rec("idle_counts", host, kind, unit, port)
        return self.idle.get(unit)

    def is_ready(self, host, port, health_path, timeout=2.0, apikey=""):
        self._rec("is_ready", host, port, health_path, timeout)
        return bool(self.ready.get(port, False))

    def start(self, host, unit, timeout_s, port=None, health_path="/health",
              apikey=""):
        self._rec("start", host, unit, timeout_s, port, health_path)
        if self.start_gate is not None:
            self.start_started.set()
            self.start_gate.wait(5.0)
        ok = bool(self.start_ok)
        if ok:
            self.states[unit] = "active"
            if port is not None:
                self.ready[int(port)] = True
        return ok

    def stop_and_confirm(self, host, unit, timeout_s):
        self._rec("stop_and_confirm", host, unit, timeout_s)
        if self.stop_gate is not None:
            self.stop_started.set()
            self.stop_gate.wait(5.0)
        if self.stop_hook is not None:
            if self.stop_hook(unit) is False:
                return False
        return bool(self.stop_ok)

    def release_verified(self, host, unit, gpus, vram_mb):
        self._rec("release_verified", host, unit, tuple(gpus), vram_mb)
        if callable(self.verify):
            return self.verify(unit, gpus, vram_mb)
        return self.verify

    def list_unit_files(self, host):
        self._rec("list_unit_files", host)
        return [dict(x) for x in self.files]

    def unit_actual_gpus(self, host, unit):
        self._rec("unit_actual_gpus", host, unit)
        return self.actual.get(unit)

    def unit_containers(self, host, unit):
        self._rec("unit_containers", host, unit)
        spec = self.containers.get(unit) or {}
        if isinstance(spec, dict):
            out = {
                "containers": list(spec.get("containers") or []),
                "compose_projects": list(
                    spec.get("compose_projects") or []),
            }
            if spec.get("compose_files"):
                out["compose_files"] = list(
                    spec.get("compose_files") or [])
            return out
        return {"containers": list(spec), "compose_projects": []}


class _FakeHttpError(Exception):
    def __init__(self, code, message=""):
        super().__init__(message or ("HTTP %d" % code))
        self.code = int(code)


class FakeAdapter:
    """假 adapter：记录中心回调和租约回报。"""

    def __init__(self, log):
        self.log = log
        self.settings_data = {"llm_models": {}}
        self.warm = True
        self.now_value = 1000.0
        self.grace = 15.0
        self.vram = 200
        self.release_ok = True
        self.release_calls = []
        self.lease_post_calls = []
        self.errors = {}
        self.adopt_response_override = None
        self._adopt_seq = 0
        self._group_leases = {}
        self.unit_host = None

    def settings(self):
        return self.settings_data

    def warm_enabled(self):
        return bool(self.warm)

    def release_lease(self, lease_id, epoch):
        self.release_calls.append((lease_id, epoch))
        self.log.append(("release_lease", lease_id, epoch))
        if not self.release_ok:
            return False
        for gid, val in list(self._group_leases.items()):
            if val == (lease_id, epoch):
                self._group_leases.pop(gid, None)
        return True

    def lease_post(self, path, body, timeout):
        self.lease_post_calls.append((path, copy.deepcopy(body), timeout))
        self.log.append(("lease_post", path))
        if path in self.errors:
            err = self.errors[path]
            if isinstance(err, Exception):
                raise err
            if isinstance(err, tuple):
                raise _FakeHttpError(err[0], err[1])
            raise _FakeHttpError(int(err))
        if path == "/api/cluster/lease/adopt":
            if self.adopt_response_override is not None:
                return copy.deepcopy(self.adopt_response_override)
            gid = body["group_id"]
            if gid in self._group_leases:
                lid, ep = self._group_leases[gid]
            else:
                self._adopt_seq += 1
                lid = "L%d" % self._adopt_seq
                ep = self._adopt_seq
                self._group_leases[gid] = (lid, ep)
            return {
                "ok": True,
                "lease_id": lid,
                "epoch": ep,
                "domain": "LLM",
                "model": body["model"],
                "group_id": gid,
                "gpus": list(body["gpus"]),
                "workers": body["workers"],
                "mem_budget_mb": body["mem_budget_mb"],
                "expires_at": self.now_value + 1800.0,
            }
        if path == "/api/cluster/lease/renew":
            return {"ok": True}
        return {"ok": True}

    def now(self):
        return self.now_value

    def group_idle_grace_s(self):
        return self.grace

    def vram_release_mb(self):
        return self.vram


class Env:
    def __init__(self, log, host, units, adapter):
        self.log = log
        self.host = host
        self.units = units
        self.adapter = adapter

    def set_models(self, mapping):
        self.adapter.settings_data = {"llm_models": copy.deepcopy(mapping)}

    def group(self, model=None, lease_id=None):
        groups = llm_domain.status().get("groups") or []
        for g in groups:
            if model is not None and g.get("model") != model:
                continue
            if lease_id is not None and g.get("id") != lease_id:
                continue
            return g
        return None


@pytest.fixture
def env():
    log = []
    host = FakeHost(log)
    units = FakeUnits(log)
    adapter = FakeAdapter(log)
    adapter.unit_host = host
    llm_domain.bind(adapter)
    llm_domain.use_units(units)
    e = Env(log, host, units, adapter)
    yield e
    # 收尾：停掉可能启动的保活线程，并恢复默认原语模块哨兵（避免影响后续
    # 同一 pytest 进程里的其它测试文件）
    llm_domain._stop_keepalive()
    # 解除适配器绑定并清空组表：节点接线后的心跳观测会读 adapter 设置，
    # 残留的假调度表会让后续测试多出 LLM 域。
    llm_domain.bind(None)
    llm_domain.use_units(llm_domain._UNITS_DEFAULT)


def _unit_calls(log):
    names = {
        "unit_state", "unit_declared_gpus", "idle_counts", "is_ready",
        "start", "stop_and_confirm", "release_verified", "list_unit_files",
        "unit_actual_gpus", "unit_containers",
    }
    return [entry for entry in log if entry and entry[0] in names]


def _adopt(env, model="m1"):
    return llm_domain.adopt_placement(model, "plc_1", "req-1", "att-1")


def _wait_until(pred, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.005)
    return bool(pred())


def _release_thread_alive(key):
    fn = getattr(llm_domain, "_cold_release_thread_alive", None)
    if not callable(fn):
        return False
    try:
        return bool(fn(key))
    except Exception:
        return False


def _wait_release_idle(key, timeout=3.0):
    return _wait_until(lambda: not _release_thread_alive(key), timeout)


def _warm_group(env, model="m1"):
    env.adapter.warm = True
    info = _adopt(env, model)
    llm_domain.end_request(info["lease_id"], info["epoch"])
    llm_domain.idle_release_sweep(now=env.adapter.now_value + env.adapter.grace)
    env.log.clear()
    env.adapter.release_calls.clear()
    return info


def test_empty_schedule_all_noops(env):
    env.set_models({})
    env.units.files = [{"name": "llm-a.service", "state": "active"}]
    env.host.apps = [(101, 2, 500)]

    assert llm_domain.observe() is None
    llm_domain.idle_release_sweep()
    llm_domain.apply_yield_leases([
        {"domain": "LLM", "lease_id": "L1", "epoch": 1,
         "yield_to": "OCR/mineru"}])
    llm_domain.config_changed()
    llm_domain.startup(start_thread=False)
    # 空表即使默认 startup() 也不启动保活线程
    llm_domain.startup()
    assert llm_domain.active_lease_domains([0]) == set()
    assert llm_domain.warm_on_gpus([0]) is False
    assert llm_domain.evict_for_prepare([0], "IMG") == (True, "")
    assert llm_domain.has_active_same_domain_group([0]) is False
    assert llm_domain.managed_gpu_pids() == frozenset()
    assert llm_domain.status().get("keepalive_running") is False

    assert env.log == []
    assert _unit_calls(env.log) == []
    assert env.host.log == []


def test_missing_units_module_is_safe_noop(env):
    env.set_models({"m1": _row()})
    llm_domain.use_units(None)
    env.log.clear()

    assert llm_domain.observe() is None
    llm_domain.idle_release_sweep()
    llm_domain.config_changed()
    assert llm_domain.active_lease_domains([2]) == set()
    assert llm_domain.warm_on_gpus([2]) is False
    assert llm_domain.evict_for_prepare([2], "IMG") == (True, "")
    assert llm_domain.has_active_same_domain_group([2]) is False
    assert llm_domain.managed_gpu_pids() == frozenset()
    assert llm_domain.unit_files() == []
    assert env.log == []


def test_observe_heartbeat_fields_and_availability(env):
    env.set_models({"m1": _row()})
    unit = "llm-a.service"
    env.units.files = [{"name": unit, "state": "inactive"}]
    env.units.states[unit] = "inactive"
    env.units.declared[unit] = None

    out = llm_domain.observe()
    assert out is not None
    assert out["domain"] == "LLM"
    entry = out["models"][0]
    expected = {
        "model": "m1",
        "group_id": placement.make_group_id("LLM", [2, 3]),
        "active": 0,
        "queue": 0,
        "oldest_wait_s": 0.0,
        "workers": 4,
        "available": True,
        "loaded": False,
        "actual_gpus": [],
        "placement_adopt": 1,
        "center_placement": 1,
    }
    assert entry == expected
    now = 1234.0
    assert placement.parse_model_heartbeat(entry) == expected
    assert placement.selectable_model_heartbeat(entry, now, now) is not None

    # unit 文件不存在 -> available 为假
    env.units.files = []
    assert llm_domain.observe()["models"][0]["available"] is False

    # unit 声明的卡与调度表不一致 -> available 为假
    env.units.files = [{"name": unit, "state": "inactive"}]
    env.units.declared[unit] = frozenset({2})
    assert llm_domain.observe()["models"][0]["available"] is False

    # unit 运行中：active/queue 取 idle_counts，loaded/actual_gpus 反映实际用卡
    env.units.declared[unit] = frozenset({2, 3})
    env.units.states[unit] = "active"
    env.units.idle[unit] = (2, 1)
    env.units.actual[unit] = frozenset({2, 3})
    env.units.ready[8000] = True
    entry = llm_domain.observe()["models"][0]
    assert entry["active"] == 2
    assert entry["queue"] == 1
    assert entry["loaded"] is True
    assert entry["actual_gpus"] == [2, 3]
    assert entry["available"] is True
    assert placement.parse_model_heartbeat(entry) is not None


def test_idle_warm_only_releases_lease(env):
    env.set_models({"m1": _row()})
    env.adapter.warm = True
    env.adapter.grace = 15.0
    env.adapter.now_value = 1000.0

    info = _adopt(env)
    lid, ep = info["lease_id"], info["epoch"]
    starts = [c for c in env.log if c[0] == "start"]
    assert len(starts) == 1
    # 启动 unit 时传入模型行的 port 与 health_path
    assert starts[0][2:] == ("llm-a.service", 600.0, 8000, "/health")
    llm_domain.end_request(lid, ep)
    env.log.clear()
    env.adapter.release_calls.clear()

    llm_domain.idle_release_sweep(now=1014.0)
    assert env.adapter.release_calls == []

    llm_domain.idle_release_sweep(now=1015.0)
    assert env.adapter.release_calls == [(lid, ep)]
    g = env.group(model="m1")
    assert g["center_released"] is True
    assert g["warm"] is True
    assert g["accepting"] is False
    assert _unit_calls(env.log) == []  # 不调用 stop/systemctl


def test_cold_release_stops_verifies_then_releases(env):
    env.set_models({"m1": _row()})
    env.adapter.warm = False
    env.adapter.grace = 15.0
    env.adapter.now_value = 2000.0

    info = _adopt(env)
    lid, ep = info["lease_id"], info["epoch"]
    llm_domain.end_request(lid, ep)
    env.log.clear()
    env.adapter.release_calls.clear()

    llm_domain.idle_release_sweep(now=2015.0)
    assert _wait_release_idle(("m1", (2, 3)))

    names = [c[0] for c in env.log]
    assert "stop_and_confirm" in names
    assert "release_verified" in names
    assert "release_lease" in names
    assert (names.index("stop_and_confirm")
            < names.index("release_verified")
            < names.index("release_lease"))
    verify_calls = [c for c in env.log if c[0] == "release_verified"]
    assert verify_calls and verify_calls[0][2] == "llm-a.service"
    assert verify_calls[0][3] == (2, 3)
    assert verify_calls[0][4] == 200
    assert env.adapter.release_calls == [(lid, ep)]
    g = env.group(model="m1")
    assert g["center_released"] is True
    assert g["warm"] is False
    assert g["releasing"] is False
    assert g["stopping"] is False
    assert g["accepting"] is False


def test_cold_release_verify_failure_keeps_releasing_and_retries(env):
    env.set_models({"m1": _row()})
    env.adapter.warm = False
    env.adapter.now_value = 3000.0
    env.units.verify = lambda unit, gpus, vram: (
        False, "目标卡显存 350MB 超过阈值")

    info = _adopt(env)
    lid, ep = info["lease_id"], info["epoch"]
    llm_domain.end_request(lid, ep)
    env.log.clear()
    env.adapter.release_calls.clear()

    llm_domain.idle_release_sweep(now=3015.0)
    assert _wait_release_idle(("m1", (2, 3)))
    assert env.adapter.release_calls == []
    g = env.group(model="m1")
    assert g["releasing"] is True
    assert g["center_released"] is False
    assert "显存 350MB" in (g.get("last_error") or "")
    assert g.get("release_reason")  # 记录触发原因

    # 保活节拍重试释放：核验恢复后回报中心并收敛
    env.units.verify = (True, "")
    env.log.clear()
    llm_domain._keepalive_once()
    assert _wait_release_idle(("m1", (2, 3)))
    assert env.adapter.release_calls == [(lid, ep)]
    g = env.group(model="m1")
    assert g["center_released"] is True
    assert g["releasing"] is False


def test_inflight_blocks_release(env):
    env.set_models({"m1": _row()})
    env.adapter.warm = True
    env.adapter.now_value = 4000.0

    info = _adopt(env)
    lid, ep = info["lease_id"], info["epoch"]
    env.log.clear()
    env.adapter.release_calls.clear()
    before = copy.deepcopy(env.group(model="m1"))

    llm_domain.idle_release_sweep(now=5000.0)
    assert env.adapter.release_calls == []
    assert _unit_calls(env.log) == []
    g = env.group(model="m1")
    assert g["users"] == 1
    assert g["active"] == 1
    assert g["accepting"] is True
    assert g["idle_since"] is None
    # 在途组的状态（含空闲计时）不被 sweep 改动
    assert g == before

    llm_domain.end_request(lid, ep)
    assert env.group(model="m1")["users"] == 0
    # 归零后开始计时；宽限未满不退租
    llm_domain.idle_release_sweep(now=4010.0)
    assert env.adapter.release_calls == []


def test_warm_group_reused_by_same_model_adopt(env):
    env.set_models({"m1": _row()})
    _warm_group(env)
    g = env.group(model="m1")
    assert g["warm"] is True and g["center_released"] is True
    assert g["accepting"] is False

    env.log.clear()
    env.adapter.release_calls.clear()
    env.adapter.lease_post_calls.clear()
    info = llm_domain.adopt_placement("m1", "plc_2", "req-2", "att-2")
    assert env.adapter.lease_post_calls[-1][0] == \
        "/api/cluster/lease/adopt"
    g = env.group(model="m1")
    assert g["accepting"] is True
    assert g["warm"] is False
    assert g["center_released"] is False
    assert g["id"] == info["lease_id"]
    # 复用已加载的 unit：只核验 unit 存活/就绪，不重新 start/stop
    call_names = [c[0] for c in _unit_calls(env.log)]
    assert "start" not in call_names
    assert "stop_and_confirm" not in call_names
    assert "unit_state" in call_names
    assert all(n in ("unit_state", "is_ready") for n in call_names)
    assert env.adapter.release_calls == []


def test_yield_immediate_cold_release_and_restore(env):
    env.set_models({"m1": _row()})
    env.adapter.warm = True  # 让路仍然冷退租，不走热退租
    env.adapter.now_value = 6000.0

    info = _adopt(env)
    lid, ep = info["lease_id"], info["epoch"]
    yield_entry = {"domain": "LLM", "lease_id": lid, "epoch": ep,
                   "yield_to": "OCR/mineru"}
    llm_domain.apply_yield_leases([yield_entry])
    g = env.group(model="m1")
    assert g["yielding"] is True
    assert g["accepting"] is False
    assert g["yielding_to"] == "OCR/mineru"

    # 让路列表清空后恢复接单（尚未释放）
    llm_domain.apply_yield_leases([])
    g = env.group(model="m1")
    assert g["yielding"] is False
    assert g["accepting"] is True
    assert env.adapter.release_calls == []

    # 重新让路：在途未归零不退租
    llm_domain.apply_yield_leases([yield_entry])
    env.log.clear()
    llm_domain.idle_release_sweep(now=6000.0)
    assert env.adapter.release_calls == []
    assert _unit_calls(env.log) == []

    # 在途归零即冷退租，不等宽限
    llm_domain.end_request(lid, ep)
    env.log.clear()
    env.adapter.release_calls.clear()
    llm_domain.idle_release_sweep(now=6000.0)
    assert _wait_release_idle(("m1", (2, 3)))
    names = [c[0] for c in env.log]
    assert "stop_and_confirm" in names
    assert "release_verified" in names
    assert env.adapter.release_calls == [(lid, ep)]
    g = env.group(model="m1")
    assert g["center_released"] is True
    assert g["warm"] is False
    assert g["releasing"] is False
    assert g["accepting"] is False


def test_active_warm_and_same_domain_queries(env):
    env.set_models({"m1": _row()})
    info = _adopt(env)
    assert llm_domain.active_lease_domains([3]) == {"LLM"}
    assert llm_domain.active_lease_domains([0]) == set()
    assert llm_domain.warm_on_gpus([3]) is False
    assert llm_domain.has_active_same_domain_group([2, 3]) is True
    assert llm_domain.has_active_same_domain_group([0]) is False

    llm_domain.end_request(info["lease_id"], info["epoch"])
    llm_domain.idle_release_sweep(now=env.adapter.now_value + 15.0)
    assert llm_domain.active_lease_domains([3]) == set()
    assert llm_domain.warm_on_gpus([3]) is True
    assert llm_domain.warm_on_gpus([0]) is False
    assert llm_domain.has_active_same_domain_group([2, 3]) is True


def test_evict_for_prepare_cross_domain(env):
    env.set_models({"m1": _row()})
    _warm_group(env)
    assert llm_domain.warm_on_gpus([2, 3]) is True

    # 目标卡不相交：不动任何 unit
    ok, detail = llm_domain.evict_for_prepare([0], "IMG")
    assert (ok, detail) == (True, "")
    assert _unit_calls(env.log) == []
    assert llm_domain.warm_on_gpus([2, 3]) is True

    ok, detail = llm_domain.evict_for_prepare([3], "IMG")
    assert (ok, detail) == (True, "")
    names = [c[0] for c in env.log]
    assert names.count("stop_and_confirm") == 1
    assert names.count("release_verified") == 1
    stop = [c for c in env.log if c[0] == "stop_and_confirm"][0]
    assert stop[2] == "llm-a.service"
    assert names.index("stop_and_confirm") < names.index("release_verified")
    assert llm_domain.warm_on_gpus([2, 3]) is False
    assert llm_domain.active_lease_domains([2, 3]) == set()
    g = env.group(model="m1")
    assert g["warm"] is False
    assert g["center_released"] is True


def test_evict_for_prepare_fail_closed(env):
    env.set_models({"m1": _row()})
    _warm_group(env)
    before = copy.deepcopy(env.group(model="m1"))

    env.units.stop_ok = False
    ok, detail = llm_domain.evict_for_prepare([2, 3], "IMG")
    assert ok is False
    assert detail and ("llm-a.service" in detail or "停止失败" in detail)
    assert "release_verified" not in [c[0] for c in env.log]
    assert llm_domain.warm_on_gpus([2, 3]) is True
    g = env.group(model="m1")
    assert g["evicting"] is False
    for field in ("id", "epoch", "unit", "gpus", "users", "active",
                  "accepting", "stopping", "releasing", "release_pending",
                  "release_reason", "center_released", "warm",
                  "warm_pending", "idle_since", "yielding"):
        assert g[field] == before[field], field

    env.log.clear()
    env.units.stop_ok = True
    env.units.verify = (False, "显存残留 300MB")
    ok, detail = llm_domain.evict_for_prepare([2, 3], "IMG")
    assert ok is False
    assert detail
    assert "显存残留 300MB" in detail or "核验" in detail
    # stop 已成功但 verify 失败：不能把条目恢复成 warm（unit 已停），
    # 必须降级为冷态，等下一次 adopt 重新启动。
    assert llm_domain.warm_on_gpus([2, 3]) is False
    g = env.group(model="m1")
    assert g["evicting"] is False
    assert g["accepting"] is False
    assert g["warm"] is False
    assert g["warm_pending"] is False
    assert g["center_released"] is True
    assert g["stopping"] is False
    assert g["releasing"] is False
    assert "显存残留" in (g.get("last_error") or "")
    assert g["id"] == before["id"] and g["epoch"] == before["epoch"]
    assert g["unit"] == before["unit"]

    # 下一次 adopt 看到冷惰性条目会重新启动 unit
    env.units.states["llm-a.service"] = "inactive"
    env.units.ready[8000] = False
    env.units.verify = (True, "")
    env.log.clear()
    env.adapter.lease_post_calls.clear()
    info2 = llm_domain.adopt_placement("m1", "plc_2", "req-2", "att-2")
    names = [c[0] for c in env.log]
    assert "unit_state" in names
    assert "start" in names
    g = env.group(model="m1")
    assert g["accepting"] is True
    assert g["warm"] is False
    assert g["center_released"] is False
    assert g["id"] == info2["lease_id"]


def test_evict_for_prepare_same_domain_keeps_request_model(env):
    env.set_models({
        "m1": _row(unit="llm-a.service", gpus=[2, 3]),
        "m2": _row(unit="llm-b.service", gpus=[2, 3]),
    })
    env.units.states["llm-a.service"] = "active"
    env.units.states["llm-b.service"] = "active"
    _warm_group(env, model="m1")
    info = llm_domain.adopt_placement("m2", "plc_2", "req-2", "att-2")
    assert info["lease_id"] == "L2"
    env.log.clear()

    ok, detail = llm_domain.evict_for_prepare([2, 3], "LLM", model="m2")
    assert (ok, detail) == (True, "")
    stops = [c for c in env.log if c[0] == "stop_and_confirm"]
    verifies = [c for c in env.log if c[0] == "release_verified"]
    assert len(stops) == 1 and stops[0][2] == "llm-a.service"
    assert len(verifies) == 1 and verifies[0][2] == "llm-a.service"
    # 请求模型自己的 unit 不停
    assert all(c[2] != "llm-b.service" for c in stops)
    g2 = env.group(model="m2")
    assert g2["accepting"] is True
    assert g2["center_released"] is False
    assert llm_domain.active_lease_domains([2, 3]) == {"LLM"}
    g1 = env.group(model="m1")
    assert g1["warm"] is False


def test_managed_gpu_pids_and_unit_files(env):
    env.set_models({"m1": _row(unit="llm-a.service")})
    env.host.apps = [(101, 0, 100), (102, 2, 500), (103, 3, 600)]
    env.host.proc_units = {
        101: "other.service",
        102: "llm-a.service",
        103: "llm-a.service",
    }
    assert llm_domain.managed_gpu_pids() == frozenset({102, 103})

    env.host.apps = None
    assert llm_domain.managed_gpu_pids() == frozenset()

    env.units.files = [{"name": "b.service", "state": "inactive"},
                       {"name": "a.service", "state": "active"}]
    assert llm_domain.unit_files() == [
        {"name": "b.service", "state": "inactive"},
        {"name": "a.service", "state": "active"},
    ]


def test_observe_after_restart_reflects_running_unit(env):
    """BFF 重启后账本为空：心跳仍按调度表与 unit 实时状态上报。"""
    env.set_models({"m1": _row(gpus=(2, 3))})
    unit = "llm-a.service"
    env.units.files = [{"name": unit, "state": "active"}]
    env.units.states[unit] = "active"
    env.units.declared[unit] = frozenset({2, 3})
    env.units.idle[unit] = (0, 0)
    env.units.actual[unit] = frozenset({2, 3})
    assert llm_domain.status()["groups"] == []

    entry = llm_domain.observe()["models"][0]
    assert entry["loaded"] is True
    assert entry["actual_gpus"] == [2, 3]
    assert entry["available"] is True
    assert entry["active"] == 0
    assert entry["queue"] == 0
    assert placement.parse_model_heartbeat(entry) is not None


def test_evict_after_restart_stops_scheduled_unit(env):
    """账本为空但调度表登记的 unit 在跑：按调度表驱逐，不依赖账本。"""
    env.set_models({"m1": _row(gpus=(3,))})
    assert llm_domain.status()["groups"] == []
    env.log.clear()

    ok, detail = llm_domain.evict_for_prepare([3], "IMG")
    assert (ok, detail) == (True, "")
    names = [c[0] for c in env.log]
    assert "stop_and_confirm" in names
    assert "release_verified" in names
    assert names.index("stop_and_confirm") < names.index("release_verified")
    stop = [c for c in env.log if c[0] == "stop_and_confirm"][0]
    assert stop[2] == "llm-a.service"
    verify = [c for c in env.log if c[0] == "release_verified"][0]
    assert verify[2] == "llm-a.service"
    assert verify[3] == (3,)
    assert "release_lease" not in names


def test_evict_fails_closed_when_llm_lease_active(env):
    """该组仍有未退的 active 租约时不停止 unit，返回失败。"""
    env.set_models({"m1": _row(gpus=(3,))})
    _adopt(env)
    assert llm_domain.status()["groups"]
    env.log.clear()

    ok, detail = llm_domain.evict_for_prepare([3], "IMG")
    assert ok is False
    assert "活跃租约" in detail
    assert "stop_and_confirm" not in [c[0] for c in env.log]
    assert "release_verified" not in [c[0] for c in env.log]


def test_startup_adopts_running_unit_as_warm(env):
    """startup 接管调度表里 active 的 unit 为已退租暖组。"""
    env.set_models({"m1": _row(gpus=(2, 3))})
    unit = "llm-a.service"
    env.units.states[unit] = "active"
    env.log.clear()

    llm_domain.startup(start_thread=False)
    g = env.group(model="m1")
    assert g is not None
    assert g["center_released"] is True
    assert g["warm"] is True
    assert g["accepting"] is False
    assert llm_domain.warm_on_gpus([2, 3]) is True
    names = [c[0] for c in env.log]
    assert "unit_state" in names
    assert "start" not in names
    assert "stop_and_confirm" not in names


def test_config_changed_adopts_running_unit_as_warm(env):
    """config_changed 同样接管 active unit 为暖组。"""
    env.set_models({"m1": _row(gpus=(2, 3))})
    env.units.states["llm-a.service"] = "active"
    assert llm_domain.status()["groups"] == []
    env.log.clear()

    llm_domain.config_changed()
    g = env.group(model="m1")
    assert g is not None
    assert g["center_released"] is True
    assert g["warm"] is True
    assert g["accepting"] is False
    assert "unit_state" in [c[0] for c in env.log]


def test_keepalive_renews_active_lease(env):
    env.set_models({"m1": _row()})
    info = _adopt(env)
    env.adapter.lease_post_calls.clear()
    env.log.clear()

    llm_domain._keepalive_once()
    paths = [c[0] for c in env.adapter.lease_post_calls]
    assert "/api/cluster/lease/renew" in paths
    renew = [c for c in env.adapter.lease_post_calls
             if c[0] == "/api/cluster/lease/renew"][0]
    body = renew[1]
    assert body["lease_id"] == info["lease_id"]
    assert body["epoch"] == info["epoch"]
    assert body["domain"] == "LLM"


def test_concurrent_adopt_during_start_rejected(env):
    """S1：并发 adopt 遇到正在启动的条目不会在 unit 就绪前返回成功。"""
    env.set_models({"m1": _row()})
    gate = threading.Event()
    env.units.start_gate = gate
    env.units.start_started.clear()
    result = {}

    def run_first():
        try:
            result["info"] = llm_domain.adopt_placement(
                "m1", "plc_1", "req-1", "att-1")
        except Exception as exc:  # pragma: no cover - 断言失败时输出
            result["err"] = exc

    t = threading.Thread(target=run_first, daemon=True)
    t.start()
    try:
        assert env.units.start_started.wait(3.0)
        g = env.group(model="m1")
        assert g["starting"] is True
        with pytest.raises(llm_domain.LlmDomainError) as ei:
            llm_domain.adopt_placement("m1", "plc_2", "req-2", "att-2")
        assert ei.value.status_code == 503
        assert "启动" in ei.value.detail
        assert env.adapter._adopt_seq == 1  # 并发 adopt 未向中心发起
        assert "info" not in result
    finally:
        gate.set()
        t.join(3.0)
    assert not t.is_alive()
    assert result.get("info", {}).get("lease_id") == "L1"
    g = env.group(model="m1")
    assert g["starting"] is False
    assert g["accepting"] is True


def test_start_failure_with_inflight_users_does_not_release(env):
    """S1：启动失败且 users>0 不调用 release_lease；归零后才释放。"""
    env.set_models({"m1": _row()})
    info = _adopt(env)
    lid, ep = info["lease_id"], info["epoch"]
    assert env.group(model="m1")["users"] == 1

    env.units.states["llm-a.service"] = "inactive"
    env.units.start_ok = False
    env.log.clear()
    env.adapter.release_calls.clear()
    with pytest.raises(llm_domain.LlmDomainError) as ei:
        llm_domain.adopt_placement("m1", "plc_2", "req-2", "att-2")
    assert ei.value.status_code == 503
    assert env.adapter.release_calls == []  # 仍有在途请求，不释放租约
    g = env.group(model="m1")
    assert g["users"] == 1 and g["active"] == 1
    assert g["accepting"] is False
    assert g["release_reason"] == "start_failed"
    assert g["center_released"] is False
    assert g["starting"] is False

    llm_domain.end_request(lid, ep)
    assert env.group(model="m1")["users"] == 0
    env.log.clear()
    env.adapter.release_calls.clear()
    llm_domain.idle_release_sweep(now=env.adapter.now_value + 1.0)
    assert _wait_release_idle(("m1", (2, 3)))
    assert env.adapter.release_calls == [(lid, ep)]
    g = env.group(model="m1")
    assert g["releasing"] is False
    assert g["center_released"] is True


def test_start_failure_with_zero_users_releases_lease(env):
    """S1：users==0 时启动失败才会释放中心租约。"""
    env.set_models({"m1": _row()})
    env.units.start_ok = False
    env.log.clear()
    with pytest.raises(llm_domain.LlmDomainError) as ei:
        llm_domain.adopt_placement("m1", "plc_1", "req-1", "att-1")
    assert ei.value.status_code == 503
    assert env.adapter.release_calls == [("L1", 1)]
    g = env.group(model="m1")
    assert g["users"] == 0 and g["active"] == 0
    assert g["center_released"] is True
    assert g["releasing"] is False


def test_adopt_shape_failure_after_grant_releases_lease(env):
    """I5：lease_post 成功后校验失败必须记录并释放租约。"""
    env.set_models({"m1": _row()})
    env.adapter.adopt_response_override = {
        "ok": True, "lease_id": "L9", "epoch": 5, "domain": "LLM",
        "model": "m1", "group_id": "bad-group", "gpus": [2, 3],
        "workers": 1, "mem_budget_mb": 0,
    }
    with pytest.raises(llm_domain.LlmDomainError) as ei:
        llm_domain.adopt_placement("m1", "plc_1", "req-1", "att-1")
    assert ei.value.status_code == 502
    assert env.adapter.release_calls == [("L9", 5)]
    assert env.group(model="m1") is None
    assert llm_domain.status()["pending_releases"] == []

    # 释放失败时保留待释放条目，由保活节拍重试
    env.adapter.release_calls.clear()
    env.adapter.release_ok = False
    env.adapter.adopt_response_override = {
        "ok": True, "lease_id": "L10", "epoch": 6, "domain": "LLM",
        "model": "m1", "group_id": "bad-group", "gpus": [2, 3],
        "workers": 1, "mem_budget_mb": 0,
    }
    with pytest.raises(llm_domain.LlmDomainError) as ei:
        llm_domain.adopt_placement("m1", "plc_2", "req-2", "att-2")
    assert ei.value.status_code == 502
    assert env.adapter.release_calls == [("L10", 6)]
    assert len(llm_domain.status()["pending_releases"]) == 1
    env.adapter.release_ok = True
    env.adapter.release_calls.clear()
    llm_domain._keepalive_once()
    assert env.adapter.release_calls == [("L10", 6)]
    assert llm_domain.status()["pending_releases"] == []


def test_adopt_maps_center_status_codes(env):
    """I5：404/409/410 视为未接单（400），其它映射为可重试 503。"""
    env.set_models({"m1": _row()})
    env.adapter.errors["/api/cluster/lease/adopt"] = (410, "placement gone")
    with pytest.raises(llm_domain.LlmDomainError) as ei:
        llm_domain.adopt_placement("m1", "plc_1", "req-1", "att-1")
    assert ei.value.status_code == 400
    assert "未接单" in ei.value.detail
    env.adapter.errors["/api/cluster/lease/adopt"] = (503, "center down")
    with pytest.raises(llm_domain.LlmDomainError) as ei:
        llm_domain.adopt_placement("m1", "plc_1", "req-1", "att-1")
    assert ei.value.status_code == 503
    assert env.group(model="m1") is None


def test_adopt_rejected_when_config_pending_release(env):
    """I6：accepting=False 的配置待释放条目拒绝新 adopt（可重试 503）。"""
    env.set_models({"m1": _row(unit="llm-a.service")})
    _adopt(env)  # users=1 在途
    env.set_models({"m1": _row(unit="llm-b.service")})
    env.units.states["llm-a.service"] = "active"
    env.units.states["llm-b.service"] = "active"
    llm_domain.config_changed()
    g = env.group(model="m1")
    assert g["accepting"] is False
    assert g["release_reason"] == "config"
    assert g["unit"] == "llm-a.service"  # I2：不被接管覆盖

    env.adapter.lease_post_calls.clear()
    seq = env.adapter._adopt_seq
    with pytest.raises(llm_domain.LlmDomainError) as ei:
        llm_domain.adopt_placement("m1", "plc_2", "req-2", "att-2")
    assert ei.value.status_code == 503
    assert env.adapter.lease_post_calls == []
    assert env.adapter._adopt_seq == seq


def test_adopt_rejected_when_yielding(env):
    """I6：正在让路的条目拒绝新 adopt（可重试 503）。"""
    env.set_models({"m1": _row()})
    info = _adopt(env)
    llm_domain.apply_yield_leases([{
        "domain": "LLM", "lease_id": info["lease_id"],
        "epoch": info["epoch"], "yield_to": "OCR/mineru"}])
    g = env.group(model="m1")
    assert g["yielding"] is True and g["accepting"] is False

    env.adapter.lease_post_calls.clear()
    seq = env.adapter._adopt_seq
    with pytest.raises(llm_domain.LlmDomainError) as ei:
        llm_domain.adopt_placement("m1", "plc_2", "req-2", "att-2")
    assert ei.value.status_code == 503
    assert "让路" in ei.value.detail
    assert env.adapter.lease_post_calls == []
    assert env.adapter._adopt_seq == seq


def test_evict_marks_evicting_and_rejects_adopt_during_stop(env):
    """I1：驱逐先标驱逐中；期间 adopt 被拒（fail-closed），完成后收敛。"""
    env.set_models({"m1": _row()})
    _warm_group(env)
    gate = threading.Event()
    env.units.stop_gate = gate
    env.units.stop_started.clear()
    result = {}

    def run_evict():
        result["res"] = llm_domain.evict_for_prepare([2, 3], "IMG")

    t = threading.Thread(target=run_evict, daemon=True)
    t.start()
    try:
        assert env.units.stop_started.wait(3.0)
        g = env.group(model="m1")
        assert g["evicting"] is True
        assert g["accepting"] is False
        env.adapter.lease_post_calls.clear()
        with pytest.raises(llm_domain.LlmDomainError) as ei:
            llm_domain.adopt_placement("m1", "plc_x", "req-x", "att-x")
        assert ei.value.status_code == 503
        assert "驱逐" in ei.value.detail
        assert env.adapter.lease_post_calls == []
    finally:
        gate.set()
        t.join(3.0)
    assert not t.is_alive()
    assert result["res"] == (True, "")
    g = env.group(model="m1")
    assert g["evicting"] is False
    assert g["warm"] is False
    assert g["center_released"] is True


def test_evict_fails_closed_if_entry_becomes_active_mid_evict(env):
    """I1：回锁发现条目变为活跃时失败关闭，不抹掉未退租约记录。"""
    env.set_models({"m1": _row()})
    _warm_group(env)
    env.log.clear()

    def flip_active(unit):
        with llm_domain._LOCK:
            for entry in llm_domain._GROUPS.values():
                if entry.get("unit") == unit:
                    entry["accepting"] = True
                    entry["center_released"] = False
                    entry["warm"] = False
                    entry["id"] = "L9"
                    entry["epoch"] = 9
                    entry["users"] = 1
                    entry["active"] = 1
        return True

    env.units.stop_hook = flip_active
    ok, detail = llm_domain.evict_for_prepare([2, 3], "IMG")
    assert ok is False
    assert "活跃" in detail
    g = env.group(model="m1")
    assert g["accepting"] is True
    assert g["center_released"] is False
    assert g["warm"] is False
    assert g["id"] == "L9" and g["epoch"] == 9
    assert g["users"] == 1 and g["active"] == 1
    assert g["evicting"] is False


def test_evict_same_domain_without_model_fails_closed(env):
    """I4：dom == LLM 且缺失 model 时 fail-closed，不反推请求模型。"""
    env.set_models({"m1": _row(gpus=[2, 3])})
    env.units.states["llm-a.service"] = "active"
    env.log.clear()
    ok, detail = llm_domain.evict_for_prepare([2, 3], "LLM")
    assert ok is False
    assert "需要请求模型" in detail
    assert _unit_calls(env.log) == []


def test_adopt_running_units_does_not_overwrite_releasing(env):
    """I2：同键旧条目正在释放时，startup/config 接管不得覆盖。"""
    env.set_models({"m1": _row(unit="llm-a.service")})
    info = _adopt(env)
    llm_domain.end_request(info["lease_id"], info["epoch"])
    env.set_models({"m1": _row(unit="llm-b.service")})
    env.units.states["llm-a.service"] = "active"
    env.units.states["llm-b.service"] = "active"
    env.units.stop_ok = False  # 冻结在 releasing，观察 config_changed 不覆盖旧条目
    env.log.clear()
    llm_domain.config_changed()
    assert _wait_release_idle(("m1", (2, 3)))
    g = env.group(model="m1")
    assert g["unit"] == "llm-a.service"
    assert g["releasing"] is True
    assert g["center_released"] is False
    assert g["warm"] is False
    assert g["id"] == info["lease_id"]


def test_adopt_running_units_does_not_overwrite_inflight(env):
    """I2：同键旧条目有在途请求/未退租约时，接管不得覆盖。"""
    env.set_models({"m1": _row(unit="llm-a.service")})
    info = _adopt(env)
    assert env.group(model="m1")["users"] == 1
    env.set_models({"m1": _row(unit="llm-b.service")})
    env.units.states["llm-a.service"] = "active"
    env.units.states["llm-b.service"] = "active"
    llm_domain.config_changed()
    g = env.group(model="m1")
    assert g["unit"] == "llm-a.service"
    assert g["warm"] is False
    assert g["center_released"] is False
    assert g["users"] == 1 and g["active"] == 1
    assert g["accepting"] is False
    assert g["release_reason"] == "config"
    assert g["id"] == info["lease_id"]


def test_startup_adopted_warm_group_cold_released_without_lease_id(env):
    """I3：id="" 的已退租暖组在中心关闭 warm 后可本地冷退租。"""
    env.set_models({"m1": _row(gpus=(2, 3))})
    env.units.states["llm-a.service"] = "active"
    llm_domain.startup(start_thread=False)
    g = env.group(model="m1")
    assert g["id"] == "" and g["warm"] is True
    assert g["center_released"] is True
    env.adapter.warm = False
    env.log.clear()
    env.adapter.release_calls.clear()

    llm_domain.idle_release_sweep(now=env.adapter.now_value)
    assert _wait_release_idle(("m1", (2, 3)))
    names = [c[0] for c in env.log]
    assert "stop_and_confirm" in names
    assert "release_verified" in names
    assert env.adapter.release_calls == []  # 无租约 id，不调用中心释放
    g = env.group(model="m1")
    assert g["warm"] is False
    assert g["releasing"] is False
    assert g["center_released"] is True


def test_startup_adopted_warm_group_config_and_keepalive_release(env):
    """I3：config_changed 标出的释放与保活重试同样支持 id="" 暖组。"""
    env.set_models({"m1": _row(gpus=(2, 3))})
    env.units.states["llm-a.service"] = "active"
    llm_domain.startup(start_thread=False)
    assert env.group(model="m1")["id"] == ""
    env.units.verify = (False, "显存残留")
    env.log.clear()
    env.adapter.release_calls.clear()
    env.set_models({})
    llm_domain.config_changed()
    assert _wait_release_idle(("m1", (2, 3)))
    g = env.group(model="m1")
    assert g["releasing"] is True
    assert g["warm"] is False
    assert "stop_and_confirm" in [c[0] for c in env.log]
    assert env.adapter.release_calls == []
    assert "显存残留" in (g.get("last_error") or "")

    env.units.verify = (True, "")
    env.log.clear()
    llm_domain._keepalive_once()
    assert _wait_release_idle(("m1", (2, 3)))
    names = [c[0] for c in env.log]
    assert "stop_and_confirm" in names
    assert "release_verified" in names
    assert env.adapter.release_calls == []
    g = env.group(model="m1")
    assert g["releasing"] is False
    assert g["center_released"] is True


def test_keepalive_renew_4xx_stops_accepting_and_cold_releases(env):
    """I6：续租返回 4xx 停止接单并走冷退租（在途归零后释放）。"""
    env.set_models({"m1": _row()})
    info = _adopt(env)
    lid, ep = info["lease_id"], info["epoch"]
    env.adapter.errors["/api/cluster/lease/renew"] = (404, "lease revoked")
    env.log.clear()
    env.adapter.release_calls.clear()

    llm_domain._keepalive_once()
    g = env.group(model="m1")
    assert g["accepting"] is False
    assert g["releasing"] is True
    assert g["release_reason"] == "revoked"

    env.adapter.lease_post_calls.clear()
    seq = env.adapter._adopt_seq
    with pytest.raises(llm_domain.LlmDomainError) as ei:
        llm_domain.adopt_placement("m1", "plc_2", "req-2", "att-2")
    assert ei.value.status_code == 503
    assert env.adapter.lease_post_calls == []
    assert env.adapter._adopt_seq == seq

    env.adapter.errors.pop("/api/cluster/lease/renew", None)
    llm_domain.end_request(lid, ep)
    env.log.clear()
    env.adapter.release_calls.clear()
    llm_domain.idle_release_sweep(now=env.adapter.now_value)
    assert _wait_release_idle(("m1", (2, 3)))
    assert env.adapter.release_calls == [(lid, ep)]
    g = env.group(model="m1")
    assert g["center_released"] is True
    assert g["releasing"] is False


def test_config_removed_during_cold_start_releases_old_unit(env):
    """A：冷启动期间移除模型，启动成功尊重待释放意图并释放旧 unit。"""
    env.set_models({"m1": _row()})
    gate = threading.Event()
    env.units.start_gate = gate
    env.units.start_started.clear()
    result = {}

    def run_first():
        try:
            result["info"] = llm_domain.adopt_placement(
                "m1", "plc_1", "req-1", "att-1")
        except Exception as exc:  # pragma: no cover
            result["err"] = exc

    t = threading.Thread(target=run_first, daemon=True)
    t.start()
    try:
        assert env.units.start_started.wait(3.0)
        env.set_models({})
        llm_domain.config_changed()
        g = env.group(model="m1")
        assert g["starting"] is True
        assert g["accepting"] is False
        assert g["release_reason"] == "config"
        assert g["releasing"] is False  # 只登记意图，不提前置 releasing
    finally:
        gate.set()
        t.join(3.0)
    assert not t.is_alive()
    info = result.get("info")
    assert info is not None and info["lease_id"] == "L1"
    g = env.group(model="m1")
    assert g["starting"] is False
    assert g["accepting"] is False  # 不把 accepting 置回 True
    assert g["release_reason"] == "config"
    assert g["unit"] == "llm-a.service"
    assert g["warm"] is False

    llm_domain.end_request(info["lease_id"], info["epoch"])
    env.log.clear()
    env.adapter.release_calls.clear()
    llm_domain.idle_release_sweep(now=env.adapter.now_value)
    assert _wait_release_idle(("m1", (2, 3)))
    names = [c[0] for c in env.log]
    assert "stop_and_confirm" in names
    assert "release_verified" in names
    stop = [c for c in env.log if c[0] == "stop_and_confirm"][0]
    assert stop[2] == "llm-a.service"
    assert env.adapter.release_calls == [("L1", 1)]
    g = env.group(model="m1")
    assert g["center_released"] is True
    assert g["releasing"] is False


def test_unit_renamed_during_cold_start_releases_old_unit(env):
    """A：冷启动期间同键改 unit，旧 unit 被标为待释放而非被新配置覆盖。"""
    env.set_models({"m1": _row(unit="llm-a.service")})
    gate = threading.Event()
    env.units.start_gate = gate
    env.units.start_started.clear()
    result = {}

    def run_first():
        try:
            result["info"] = llm_domain.adopt_placement(
                "m1", "plc_1", "req-1", "att-1")
        except Exception as exc:  # pragma: no cover
            result["err"] = exc

    t = threading.Thread(target=run_first, daemon=True)
    t.start()
    try:
        assert env.units.start_started.wait(3.0)
        env.set_models({"m1": _row(unit="llm-b.service")})
        env.units.states["llm-b.service"] = "active"
        env.log.clear()
        llm_domain.config_changed()
        g = env.group(model="m1")
        assert g["unit"] == "llm-a.service"
        assert g["starting"] is True
        assert g["accepting"] is False
        assert g["release_reason"] == "config"
    finally:
        gate.set()
        t.join(3.0)
    assert not t.is_alive()
    info = result.get("info")
    assert info is not None and info["lease_id"] == "L1"
    g = env.group(model="m1")
    assert g["unit"] == "llm-a.service"
    assert g["warm"] is False
    assert g["accepting"] is False
    assert g["release_reason"] == "config"

    llm_domain.end_request(info["lease_id"], info["epoch"])
    env.log.clear()
    env.adapter.release_calls.clear()
    llm_domain.idle_release_sweep(now=env.adapter.now_value)
    assert _wait_release_idle(("m1", (2, 3)))
    stops = [c for c in env.log if c[0] == "stop_and_confirm"]
    assert [c[2] for c in stops] == ["llm-a.service"]
    assert env.adapter.release_calls == [("L1", 1)]
    g = env.group(model="m1")
    assert g["center_released"] is True
    assert g["releasing"] is False


def test_shared_lease_released_once_by_last_holder(env):
    """B：共享租约（同卡组不同模型）由最后一个持有者做那一次中心释放。"""
    env.set_models({
        "m1": _row(unit="llm-a.service", gpus=[2, 3]),
        "m2": _row(unit="llm-b.service", gpus=[2, 3]),
    })
    env.units.states["llm-a.service"] = "active"
    env.units.states["llm-b.service"] = "active"
    env.adapter.warm = False
    env.adapter.grace = 15.0
    env.adapter.now_value = 1000.0

    info1 = llm_domain.adopt_placement("m1", "plc_1", "req-1", "att-1")
    info2 = llm_domain.adopt_placement("m2", "plc_2", "req-2", "att-2")
    assert info1["lease_id"] == info2["lease_id"] == "L1"
    assert info1["epoch"] == info2["epoch"] == 1

    # 第一个持有者归零并冷退租：另一条目仍持有同租约，不调中心释放
    llm_domain.end_request("L1", 1)
    assert env.group(model="m1")["users"] == 0
    assert env.group(model="m2")["users"] == 1
    env.log.clear()
    env.adapter.release_calls.clear()
    llm_domain.idle_release_sweep(now=1015.0)
    assert _wait_release_idle(("m1", (2, 3)))
    assert env.adapter.release_calls == []
    g1 = env.group(model="m1")
    g2 = env.group(model="m2")
    assert g1["center_released"] is True
    assert g1["releasing"] is False
    assert g2["center_released"] is False

    # 最后一个持有者释放时才调用中心 release 一次
    llm_domain.end_request("L1", 1)
    assert env.group(model="m2")["users"] == 0
    env.log.clear()
    env.adapter.release_calls.clear()
    llm_domain.idle_release_sweep(now=1015.0)
    assert _wait_release_idle(("m2", (2, 3)))
    assert env.adapter.release_calls == [("L1", 1)]
    g2 = env.group(model="m2")
    assert g2["center_released"] is True
    assert g2["releasing"] is False


def test_keepalive_renew_non_revoked_errors_do_not_change_state(env):
    """C：401/429/500/网络错误不改状态，下一拍重试。"""
    env.set_models({"m1": _row()})
    info = _adopt(env)
    for err in ((401, "unauthorized"), (429, "rate limited"),
                (500, "server error"), TimeoutError("network down")):
        env.adapter.errors["/api/cluster/lease/renew"] = err
        env.log.clear()
        env.adapter.release_calls.clear()
        llm_domain._keepalive_once()
        g = env.group(model="m1")
        assert g["accepting"] is True
        assert g["releasing"] is False
        assert g["stopping"] is False
        assert g["center_released"] is False
        assert g["users"] == 1 and g["active"] == 1
        assert g["release_reason"] is None
        assert g["id"] == info["lease_id"]
        assert _unit_calls(env.log) == []
        assert env.adapter.release_calls == []


def test_keepalive_renew_409_does_not_tear_unit(env):
    """C：409 先按当前 epoch 重试确认，不立即拆 unit 或改状态。"""
    env.set_models({"m1": _row()})
    info = _adopt(env)
    env.adapter.errors["/api/cluster/lease/renew"] = (409, "epoch conflict")
    env.log.clear()
    env.adapter.lease_post_calls.clear()
    env.adapter.release_calls.clear()
    llm_domain._keepalive_once()
    g = env.group(model="m1")
    assert g["accepting"] is True
    assert g["releasing"] is False
    assert g["center_released"] is False
    assert g["users"] == 1 and g["active"] == 1
    assert g["id"] == info["lease_id"]
    assert _unit_calls(env.log) == []
    assert env.adapter.release_calls == []
    renews = [c for c in env.adapter.lease_post_calls
              if c[0] == "/api/cluster/lease/renew"]
    assert len(renews) >= 1
    assert renews[-1][1]["epoch"] == info["epoch"]


def test_keepalive_renews_while_starting_and_revoked_applies_after_start(env):
    """E：启动期间照常续租；撤销只记录，启动收敛后才停止接单并冷退租。"""
    env.set_models({"m1": _row()})
    gate = threading.Event()
    env.units.start_gate = gate
    env.units.start_started.clear()
    result = {}

    def run_first():
        try:
            result["info"] = llm_domain.adopt_placement(
                "m1", "plc_1", "req-1", "att-1")
        except Exception as exc:  # pragma: no cover
            result["err"] = exc

    t = threading.Thread(target=run_first, daemon=True)
    t.start()
    try:
        assert env.units.start_started.wait(3.0)
        g = env.group(model="m1")
        assert g["starting"] is True
        env.adapter.lease_post_calls.clear()
        llm_domain._keepalive_once()
        renews = [c for c in env.adapter.lease_post_calls
                  if c[0] == "/api/cluster/lease/renew"]
        assert len(renews) == 1
        assert renews[0][1]["lease_id"] == "L1"
        assert renews[0][1]["epoch"] == 1

        # 启动期间续租返回 404：只记录，不立即拆/释放
        env.adapter.errors["/api/cluster/lease/renew"] = (404, "revoked")
        env.log.clear()
        env.adapter.release_calls.clear()
        llm_domain._keepalive_once()
        g = env.group(model="m1")
        assert g["starting"] is True
        assert g["releasing"] is False
        assert _unit_calls(env.log) == []
        assert env.adapter.release_calls == []
    finally:
        gate.set()
        t.join(3.0)
    assert not t.is_alive()
    info = result.get("info")
    assert info is not None and info["lease_id"] == "L1"
    env.adapter.errors.pop("/api/cluster/lease/renew", None)
    g = env.group(model="m1")
    assert g["starting"] is False
    assert g["accepting"] is False
    assert g["releasing"] is True
    assert g["release_reason"] == "revoked"

    llm_domain.end_request(info["lease_id"], info["epoch"])
    env.log.clear()
    env.adapter.release_calls.clear()
    llm_domain.idle_release_sweep(now=env.adapter.now_value)
    assert _wait_release_idle(("m1", (2, 3)))
    assert env.adapter.release_calls == [("L1", 1)]
    g = env.group(model="m1")
    assert g["center_released"] is True
    assert g["releasing"] is False


def test_evict_marking_early_return_rolls_back(env, monkeypatch):
    """D：标记循环早返回时回滚已置的驱逐标记。"""
    env.set_models({
        "m0": _row(unit="llm-a.service", gpus=[0, 1], port=8000),
        "m1": _row(unit="llm-b.service", gpus=[2, 3], port=8001),
    })
    env.units.states["llm-a.service"] = "active"
    env.units.states["llm-b.service"] = "active"
    _warm_group(env, model="m0")
    _warm_group(env, model="m1")
    orig = llm_domain._matching_ledger_entries_locked

    def fake_match(row, model):
        if model == "m1":
            return []
        return orig(row, model)

    monkeypatch.setattr(llm_domain, "_matching_ledger_entries_locked",
                        fake_match)
    env.log.clear()
    ok, detail = llm_domain.evict_for_prepare([0, 1, 2, 3], "IMG")
    assert ok is False
    assert "无法标记" in detail
    for model in ("m0", "m1"):
        g = env.group(model=model)
        assert g["evicting"] is False
        assert g["warm"] is True
        assert g["accepting"] is False
    assert _unit_calls(env.log) == []


def test_evict_marking_exception_rolls_back(env, monkeypatch):
    """D：标记循环意外异常时回滚已置的驱逐标记。"""
    env.set_models({
        "m0": _row(unit="llm-a.service", gpus=[0, 1], port=8000),
        "m1": _row(unit="llm-b.service", gpus=[2, 3], port=8001),
    })
    env.units.states["llm-a.service"] = "active"
    env.units.states["llm-b.service"] = "active"
    _warm_group(env, model="m0")
    _warm_group(env, model="m1")
    orig = llm_domain._matching_ledger_entries_locked
    calls = {"m1": 0}

    def fake_match(row, model):
        if model == "m1":
            calls["m1"] += 1
            if calls["m1"] >= 2:  # 预检通过后，标记阶段抛异常
                raise RuntimeError("boom")
        return orig(row, model)

    monkeypatch.setattr(llm_domain, "_matching_ledger_entries_locked",
                        fake_match)
    env.log.clear()
    ok, detail = llm_domain.evict_for_prepare([0, 1, 2, 3], "IMG")
    assert ok is False
    assert "标记异常" in detail
    for model in ("m0", "m1"):
        g = env.group(model=model)
        assert g["evicting"] is False
        assert g["warm"] is True
        assert g["accepting"] is False
    assert _unit_calls(env.log) == []


def test_evict_for_prepare_skips_whole_gpu_vram_for_inactive_unit(env):
    """准备驱逐核验：unit 非 active 且无自身进程/容器时，外部显存残留不阻断。"""
    env.set_models({"m1": _row(gpus=[2, 3])})
    env.units.states["llm-a.service"] = "inactive"
    seen = []

    def verify(unit, gpus, vram):
        seen.append((unit, tuple(gpus), vram))
        if vram < 1000:
            return (False, "GPU 2 显存残留 5000 MB 超过阈值 %g MB" % vram)
        return (True, "")

    env.units.verify = verify
    env.log.clear()
    ok, detail = llm_domain.evict_for_prepare([2, 3], "IMG")
    assert (ok, detail) == (True, "")
    assert len(seen) == 2
    assert seen[0] == ("llm-a.service", (2, 3), 200)
    assert seen[1][0] == "llm-a.service" and seen[1][2] >= 1000


def test_evict_for_prepare_unit_process_failure_not_bypassed(env):
    """非显存残留类核验失败（unit 仍有自身进程）不重试、不放行。"""
    env.set_models({"m1": _row(gpus=[2, 3])})
    seen = []

    def verify(unit, gpus, vram):
        seen.append((unit, tuple(gpus), vram))
        return (False, "目标卡 2 上仍有 %s 进程 pid=99" % unit)

    env.units.verify = verify
    env.log.clear()
    ok, detail = llm_domain.evict_for_prepare([2, 3], "IMG")
    assert ok is False
    assert "进程" in detail
    assert len(seen) == 1


def test_evict_for_prepare_same_domain_keep_model_vram_not_blocking(env):
    """同卡组多模型：被驱逐 unit 的核验忽略 keep_model 占用的整卡显存。"""
    env.set_models({
        "m1": _row(unit="llm-a.service", gpus=[2, 3], port=8000),
        "m2": _row(unit="llm-b.service", gpus=[2, 3], port=8001),
    })
    env.units.states["llm-a.service"] = "active"
    env.units.states["llm-b.service"] = "active"
    _warm_group(env, model="m1")
    llm_domain.adopt_placement("m2", "plc_2", "req-2", "att-2")

    def verify(unit, gpus, vram):
        if unit == "llm-b.service":
            return (True, "")
        if vram < 1000:
            return (False, "GPU 2 显存残留 9000 MB 超过阈值 %g MB" % vram)
        return (True, "")

    env.units.verify = verify
    env.log.clear()
    ok, detail = llm_domain.evict_for_prepare([2, 3], "LLM", model="m2")
    assert (ok, detail) == (True, "")
    stops = [c for c in env.log if c[0] == "stop_and_confirm"]
    assert [c[2] for c in stops] == ["llm-a.service"]
    verifies = [c for c in env.log if c[0] == "release_verified"]
    assert [c[2] for c in verifies] == ["llm-a.service",
                                        "llm-a.service"]


def test_rows_align_with_llm_schema(env):
    """调度表归一化对齐 llm_schema：非法行不进入调度表。"""
    env.adapter.settings_data = {"llm_models": {
        "ok": _row(unit="llm-ok.service", gpus=[2, 3], port=8000),
        "bad-unit": _row(unit="bad/unit.service", gpus=[2, 3], port=8001),
        "bad-kind": dict(_row(unit="llm-k.service", gpus=[0], port=8002),
                         kind="weird"),
        "bad-health": dict(_row(unit="llm-h.service", gpus=[0], port=8003),
                           health_path="no-slash"),
        "extra-key": dict(_row(unit="llm-x.service", gpus=[0], port=8004),
                          unknown=1),
        "disabled": _row(unit="llm-d.service", gpus=[0], port=8005,
                         enabled=False),
    }}
    assert llm_domain.status()["models"] == ["ok"]
    rows = llm_domain._rows()
    assert list(rows) == ["ok"]
    assert rows["ok"]["unit"] == "llm-ok.service"
    assert rows["ok"]["group_id"] == placement.make_group_id("LLM", [2, 3])
    assert rows["ok"]["workers_total"] == 1


# ── Task 7 追加要求 A/B：归一化、迟到 404、共享租约释放竞态、启动失败清理、end_request ──

def test_domain_constant_and_rows_allowed_gpus(env):
    """A：DOMAIN 与 llm_schema 对齐；空表为空操作；allowed_gpus 用适配器提供值。"""
    import llm_schema
    assert llm_domain.DOMAIN == llm_schema.DOMAIN == "LLM"
    env.set_models({})
    assert llm_domain._rows() == {}
    env.adapter.allowed_gpus = lambda: [2]
    env.set_models({
        "ok": _row(unit="llm-ok.service", gpus=[2], port=8000),
        "bad": _row(unit="llm-bad.service", gpus=[3], port=8001),
    })
    rows = llm_domain._rows()
    assert list(rows) == ["ok"]
    assert rows["ok"]["gpus"] == [2]


def test_late_revoked_404_does_not_touch_new_lease_same_key(env):
    """B1：同键新租约启动中收到旧租约迟到 404，不得误写 _revoked_pending。"""
    key = ("m1", (2, 3))
    with llm_domain._LOCK:
        llm_domain._GROUPS[key] = {
            "id": "L2", "epoch": 2, "users": 1, "active": 1,
            "model": "m1", "unit": "llm-a.service", "gpus": [2, 3],
            "_starting": True, "accepting": False,
        }
    try:
        assert llm_domain._apply_revoked_result(key, "L1", 1) is False
        assert not llm_domain._GROUPS[key].get("_revoked_pending")
        assert llm_domain._apply_revoked_result(key, "L2", 2) is True
        assert llm_domain._GROUPS[key].get("_revoked_pending") is True
    finally:
        with llm_domain._LOCK:
            llm_domain._GROUPS.clear()


def test_shared_lease_center_release_race_single_call_and_adopt_rejected(env):
    """B2：共享租约中心释放进行中：并发不重复释放，同卡组 adopt 拒绝。"""
    env.set_models({
        "m1": _row(unit="llm-a.service", gpus=[2, 3]),
        "m2": _row(unit="llm-b.service", gpus=[2, 3]),
    })
    env.units.states["llm-a.service"] = "active"
    env.units.states["llm-b.service"] = "active"
    env.adapter.warm = False
    info1 = _adopt(env, "m1")
    info2 = _adopt(env, "m2")
    assert info1["lease_id"] == info2["lease_id"] == "L1"
    llm_domain.end_request("L1", 1, model="m1")
    llm_domain.end_request("L1", 1, model="m2")
    k1 = ("m1", (2, 3))
    k2 = ("m2", (2, 3))
    with llm_domain._LOCK:
        for k in (k1, k2):
            llm_domain._mark_cold_release_locked(llm_domain._GROUPS[k], "idle")
    entered = threading.Event()
    gate = threading.Event()
    calls = []
    real_release = env.adapter.release_lease

    def blocked_release(lid, ep):
        calls.append((lid, ep))
        entered.set()
        gate.wait(5.0)
        return real_release(lid, ep)

    env.adapter.release_lease = blocked_release
    threads = []
    for k in (k1, k2):
        t = threading.Thread(
            target=llm_domain._cold_release_key, args=(k,), daemon=True)
        threads.append(t)
        t.start()
    try:
        assert entered.wait(3.0)
        # 只有一个释放调用到达中心；另一个条目只做本地释放
        assert calls == [("L1", 1)]
        assert any(t.is_alive() for t in threads)
        # 同卡组 adopt 遇到正在中心释放的租约：拒绝（503），不向中心发 adopt
        env.adapter.lease_post_calls.clear()
        seq = env.adapter._adopt_seq
        for model, plc in (("m1", "plc_3"), ("m2", "plc_4")):
            with pytest.raises(llm_domain.LlmDomainError) as ei:
                llm_domain.adopt_placement(model, plc, "req-" + model,
                                           "att-" + model)
            assert ei.value.status_code == 503
            assert "释放" in ei.value.detail
        assert env.adapter.lease_post_calls == []
        assert env.adapter._adopt_seq == seq
        # 释放进行中重复调用不得再次进入中心释放
        assert llm_domain._cold_release_key(k1) is False
        assert llm_domain._cold_release_key(k2) is False
        assert calls == [("L1", 1)]
    finally:
        gate.set()
        for t in threads:
            t.join(3.0)
    assert all(not t.is_alive() for t in threads)
    assert calls == [("L1", 1)]
    for model in ("m1", "m2"):
        g = env.group(model=model)
        assert g["center_released"] is True
        assert g["releasing"] is False


def test_warm_release_shared_lease_only_last_holder_calls_center(env):
    """B3：热退租共享租约只有最后一个归零条目向中心释放一次。"""
    env.set_models({
        "m1": _row(unit="llm-a.service", gpus=[2, 3]),
        "m2": _row(unit="llm-b.service", gpus=[2, 3]),
    })
    env.units.states["llm-a.service"] = "active"
    env.units.states["llm-b.service"] = "active"
    env.adapter.warm = True
    info1 = _adopt(env, "m1")
    info2 = _adopt(env, "m2")
    assert info1["lease_id"] == info2["lease_id"] == "L1"
    llm_domain.end_request("L1", 1, model="m1")
    llm_domain.end_request("L1", 1, model="m2")
    env.adapter.release_calls.clear()
    # 第一个条目热退租：m2 仍持有共享租约，不调用中心
    assert llm_domain._warm_release_current(
        "L1", 1, idle_at=1000.0, now=1015.0, model="m1") is True
    assert env.adapter.release_calls == []
    g1 = env.group(model="m1")
    g2 = env.group(model="m2")
    assert g1["warm"] is True and g1["center_released"] is True
    assert g2["warm"] is False and g2["center_released"] is False
    # 最后一个条目热退租时才调用一次中心释放
    assert llm_domain._warm_release_current(
        "L1", 1, idle_at=1000.0, now=1015.0, model="m2") is True
    assert env.adapter.release_calls == [("L1", 1)]
    g2 = env.group(model="m2")
    assert g2["warm"] is True and g2["center_released"] is True


def test_start_failure_stops_and_verifies_before_center_release(env):
    """B4：启动失败后先 stop_and_confirm + release_verified，核验不过不释放。"""
    env.set_models({"m1": _row(unit="llm-a.service", gpus=[2, 3])})
    env.units.states["llm-a.service"] = "inactive"
    env.units.start_ok = False
    env.units.stop_ok = True
    env.units.verify = (False, "unit 仍是 active")
    env.log.clear()
    env.adapter.release_calls.clear()
    with pytest.raises(llm_domain.LlmDomainError) as ei:
        llm_domain.adopt_placement("m1", "plc_1", "req-1", "att-1")
    assert ei.value.status_code == 503
    names = [c[0] for c in env.log]
    assert "stop_and_confirm" in names
    assert "release_verified" in names
    assert env.adapter.release_calls == []
    g = env.group(model="m1")
    assert g["center_released"] is False
    assert g["releasing"] is True
    assert g["release_reason"] == "start_failed"

    # 核验通过后由 sweep 完成冷退租并只调用一次中心释放
    env.units.stop_ok = True
    env.units.verify = (True, "")
    env.log.clear()
    env.adapter.release_calls.clear()
    llm_domain.idle_release_sweep(now=env.adapter.now_value)
    assert _wait_release_idle(("m1", (2, 3)))
    assert env.adapter.release_calls == [("L1", 1)]
    g = env.group(model="m1")
    assert g["center_released"] is True
    assert g["releasing"] is False


def test_start_failure_stop_failure_does_not_release(env):
    """B4：启动失败且 stop_and_confirm 失败时不释放中心租约，留待重试。"""
    env.set_models({"m1": _row()})
    env.units.start_ok = False
    env.units.stop_ok = False
    env.adapter.release_calls.clear()
    with pytest.raises(llm_domain.LlmDomainError) as ei:
        llm_domain.adopt_placement("m1", "plc_1", "req-1", "att-1")
    assert ei.value.status_code == 503
    assert env.adapter.release_calls == []
    g = env.group(model="m1")
    assert g["center_released"] is False
    assert g["releasing"] is True
    assert g["release_reason"] == "start_failed"


def test_end_request_shared_lease_decrements_by_model(env):
    """B5：共享租约下 end_request 按 model 扣减到正确条目。"""
    env.set_models({
        "m1": _row(unit="llm-a.service", gpus=[2, 3]),
        "m2": _row(unit="llm-b.service", gpus=[2, 3]),
    })
    env.units.states["llm-a.service"] = "active"
    env.units.states["llm-b.service"] = "active"
    info1 = _adopt(env, "m1")
    info2 = _adopt(env, "m2")
    assert info1["lease_id"] == info2["lease_id"] == "L1"
    assert env.group(model="m1")["users"] == 1
    assert env.group(model="m2")["users"] == 1
    llm_domain.end_request(info1["lease_id"], info1["epoch"], model="m1")
    assert env.group(model="m1")["users"] == 0
    assert env.group(model="m2")["users"] == 1
    llm_domain.end_request(info2["lease_id"], info2["epoch"], model="m2")
    assert env.group(model="m2")["users"] == 0
    assert env.group(model="m1")["users"] == 0


def test_warm_pending_on_gpus_reports_releasing_warm_entries(env):
    """B3/E：热退租中心释放进行中（warm_pending）需对 prepare 可见。"""
    env.set_models({"m1": _row(gpus=[2, 3])})
    env.units.states["llm-a.service"] = "active"
    _adopt(env)
    assert llm_domain.warm_pending_on_gpus([2]) is False
    with llm_domain._LOCK:
        llm_domain._GROUPS[("m1", (2, 3))]["warm_pending"] = True
    assert llm_domain.warm_pending_on_gpus([3]) is True
    assert llm_domain.warm_pending_on_gpus([0]) is False

# ── 终审 Important 修复：暖组存活核验 / 冷释放后台化 / 容器归属 / 域禁用 ──

def test_warm_group_with_unit_inactive_restarts_unit(env):
    """暖组复用前核验 unit；unit 已崩溃/被停时必须重新 start。"""
    env.set_models({"m1": _row()})
    _warm_group(env)
    g = env.group(model="m1")
    assert g["warm"] is True and g["center_released"] is True
    env.units.states["llm-a.service"] = "inactive"
    env.units.ready[8000] = False
    env.log.clear()

    info = llm_domain.adopt_placement("m1", "plc_2", "req-2", "att-2")
    names = [c[0] for c in env.log]
    assert "unit_state" in names
    assert "start" in names
    g = env.group(model="m1")
    assert g["accepting"] is True
    assert g["warm"] is False
    assert g["center_released"] is False
    assert g["starting"] is False
    assert info["lease_id"] == "L2"
    assert env.units.states["llm-a.service"] == "active"


def test_warm_group_with_unit_active_not_ready_restarts_unit(env):
    """暖组 unit systemd active 但健康检查未就绪时也走 start 等待就绪。"""
    env.set_models({"m1": _row()})
    _warm_group(env)
    env.units.states["llm-a.service"] = "active"
    env.units.ready[8000] = False
    env.log.clear()

    llm_domain.adopt_placement("m1", "plc_2", "req-2", "att-2")
    names = [c[0] for c in env.log]
    assert "is_ready" in names
    assert "start" in names
    g = env.group(model="m1")
    assert g["accepting"] is True
    assert g["starting"] is False


def test_cold_release_sweep_nonblocking_and_no_reentrant_stop(env):
    """stop 阻塞时 sweep/keepalive 立即返回，且同一 key 只调用一次 stop。"""
    env.set_models({"m1": _row()})
    env.adapter.warm = False
    info = _adopt(env)
    llm_domain.end_request(info["lease_id"], info["epoch"])
    gate = threading.Event()
    env.units.stop_gate = gate
    env.units.stop_started.clear()
    ret = {}
    done = threading.Event()

    def run_sweep():
        try:
            llm_domain.idle_release_sweep(
                now=env.adapter.now_value + 15.0)
        finally:
            done.set()

    t = threading.Thread(target=run_sweep, daemon=True)
    t.start()
    try:
        assert env.units.stop_started.wait(3.0)
        assert done.wait(0.5), "冷退租阻塞了共享 sweeper"
        assert not t.is_alive()
        t0 = time.monotonic()
        llm_domain.idle_release_sweep(now=env.adapter.now_value + 20.0)
        llm_domain._keepalive_once()
        elapsed = time.monotonic() - t0
        assert elapsed < 0.5, "重复 sweep/keepalive 被冷退租阻塞"
        time.sleep(0.05)
        stops = [c for c in env.log if c[0] == "stop_and_confirm"]
        assert len(stops) == 1
    finally:
        gate.set()
        t.join(3.0)
    assert _wait_release_idle(("m1", (2, 3)))
    g = env.group(model="m1")
    assert g["center_released"] is True
    assert g["releasing"] is False
    assert env.adapter.release_calls == [
        (info["lease_id"], info["epoch"])]


def test_keepalive_renews_all_leases_before_background_release(env):
    """续租 4xx 触发的冷释放不得阻塞保活线程继续续租其它组。"""
    env.set_models({
        "m1": _row(unit="llm-a.service", gpus=[2, 3], port=8000),
        "m2": _row(unit="llm-b.service", gpus=[0, 1], port=8001),
    })
    env.adapter.warm = False
    env.adapter.now_value = 1000.0
    info1 = llm_domain.adopt_placement("m1", "plc_1", "req-1", "att-1")
    llm_domain.end_request(info1["lease_id"], info1["epoch"])
    info2 = llm_domain.adopt_placement("m2", "plc_2", "req-2", "att-2")
    gate = threading.Event()
    env.units.stop_gate = gate
    env.units.stop_started.clear()
    renewed = []

    def renew(lid, ep):
        renewed.append(lid)
        if lid == info1["lease_id"]:
            raise _FakeHttpError(404, "revoked")
        return {"ok": True}

    env.adapter.renew_lease = renew
    env.adapter.release_calls.clear()
    env.log.clear()
    done = threading.Event()

    def run_keepalive():
        try:
            llm_domain._keepalive_once()
        finally:
            done.set()

    t = threading.Thread(target=run_keepalive, daemon=True)
    t.start()
    try:
        assert env.units.stop_started.wait(3.0)
        assert done.wait(0.5), "冷释放阻塞了保活续租"
        assert not t.is_alive()
        assert info2["lease_id"] in renewed
        assert env.adapter.release_calls == []
        stops = [c for c in env.log if c[0] == "stop_and_confirm"]
        assert len(stops) == 1
    finally:
        gate.set()
        t.join(3.0)
    assert _wait_release_idle(("m1", (2, 3)))
    assert env.adapter.release_calls == [
        (info1["lease_id"], info1["epoch"])]


def test_managed_gpu_pids_recognizes_docker_and_compose_units(env):
    """真实 unit_containers dict 形状：容器名 / compose 项目 / compose 文件均能归属。"""
    env.set_models({
        "m1": _row(unit="llm-a.service", gpus=[2, 3], port=8000),
        "m2": _row(unit="llm-b.service", gpus=[0, 1], port=8001),
    })
    env.units.containers = {
        "llm-a.service": {"containers": ["qwen4"],
                          "compose_projects": []},
        "llm-b.service": {"containers": [],
                          "compose_projects": ["qwenproj"],
                          "compose_files": ["/opt/qwen/compose.yml"]},
    }
    env.host.apps = [(301, 2, 100), (302, 3, 100), (303, 0, 100),
                     (304, 1, 100), (305, 0, 50)]
    env.host.proc_units = {301: "", 302: "", 303: "", 304: "", 305: ""}
    env.host.proc_containers = {
        301: "aaaa1111bbbb", 302: "cccc2222dddd", 303: "eeee3333ffff",
        304: "999988887777", 305: "555566667777",
    }
    env.host.container_names = {
        "aaaa1111bbbb": "qwen4", "cccc2222dddd": "other"}
    env.host.container_projects = {
        "eeee3333ffff": "qwenproj", "999988887777": "other"}
    env.host.container_files = {
        "555566667777": ["/opt/qwen/compose.yml"]}
    assert llm_domain.managed_gpu_pids() == frozenset({301, 303, 305})


def test_domain_disabled_rows_observe_evict_and_config_changed_converge(env):
    """服务器 LLM 域 enabled=false：不再观测/驱逐，config_changed 收敛老组。"""
    mapping = {"m1": _row()}
    env.adapter.settings_data = {
        "llm_models": copy.deepcopy(mapping),
        "local_domains": {"LLM": True},
    }
    env.adapter.warm = False
    env.adapter.now_value = 5000.0
    info = _adopt(env)
    llm_domain.end_request(info["lease_id"], info["epoch"])
    env.log.clear()
    env.adapter.release_calls.clear()

    env.adapter.settings_data["local_domains"] = {"LLM": False}
    assert llm_domain._rows() == {}
    assert llm_domain.observe() is None
    assert llm_domain.evict_for_prepare([2, 3], "IMG") == (True, "")
    assert _unit_calls(env.log) == []
    assert env.group(model="m1") is not None

    llm_domain.config_changed()
    assert _wait_release_idle(("m1", (2, 3)))
    names = [c[0] for c in env.log]
    assert "stop_and_confirm" in names
    assert "release_verified" in names
    assert env.adapter.release_calls == [
        (info["lease_id"], info["epoch"])]
    g = env.group(model="m1")
    assert g["center_released"] is True
    assert g["releasing"] is False
    assert g["warm"] is False
    assert llm_domain.observe() is None
    assert llm_domain.evict_for_prepare([2, 3], "IMG") == (True, "")
