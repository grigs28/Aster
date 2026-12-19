"""Task3A：ASR 域级租约同 lease/group_id 多模型适配聚焦测试。

覆盖：
- BFF 同 lease_id/epoch 先后 adopt 不同 ASR 模型（不同 workers profile）；
- 转发头/网关加载/卸载按请求模型 profile；
- 共享 gid 释放按模型卸载并全量核验（unknown/400 受控跳过但 GPU 核验 fail-closed）；
- 同 gid 多模型心跳独立（loaded/actual/active/available）；
- ASR 网关同 gid/重叠 GPU 两模型互斥串行、不打断在途、按序切换；
- 跨域 TTS 卸载兼容 TTS 同 gid 多模型 groups。
"""

import contextlib
import copy
import io
import json
import os
import tempfile
import threading
import time
import urllib.error

import pytest
from starlette.requests import Request

TMP = tempfile.mkdtemp(prefix="imagehub-asr-mm-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import app as imagehub  # noqa: E402
import placement  # noqa: E402
import asr_multi.gateway as ag  # noqa: E402

QMODEL = "qwen3-asr-1.7b"
PMODEL = "paraformer-zh"
SMODEL = "sensevoice-small"


def _gid(gpus):
    return placement.make_group_id("ASR", list(gpus))


def _request(headers=None, path="/v1/audio/transcriptions", method="POST"):
    items = [(k.lower().encode(), str(v).encode())
             for k, v in (headers or {}).items()]
    return Request({
        "type": "http", "asgi": {"version": "3.0"},
        "http_version": "1.1", "method": method, "scheme": "https",
        "path": path, "raw_path": path.encode(),
        "query_string": b"", "headers": items,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 5569), "session": {},
    }, lambda: None)


def _headers(model, gpus=(0,), workers=1, mem=0, placement_id="plc_mm"):
    return {
        "X-Aster-Placement-Id": placement_id,
        "X-Aster-Request-Id": "req-mm",
        "X-Aster-Attempt-Id": "att-mm",
        "X-Aster-Model": model,
        "X-Aster-Group-Id": _gid(gpus),
        "X-Aster-Gpus": json.dumps(list(gpus)),
        "X-Aster-Workers": str(workers),
        "X-Aster-Mem-Budget-Mb": str(mem),
    }


class _Center:
    def __init__(self, lease_id="lease-shared", epoch=1):
        self.lease_id = lease_id
        self.epoch = epoch
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, path, payload, timeout=30):
        with self.lock:
            self.calls.append((path, copy.deepcopy(payload)))
        if path.endswith("/acquire"):
            raise AssertionError("must not acquire(default)")
        if path.endswith("/adopt"):
            return {
                "ok": True, "lease_id": self.lease_id,
                "epoch": self.epoch, "server_id": "srv-mm",
                "domain": payload["domain"], "model": payload["model"],
                "group_id": payload["group_id"],
                "gpus": list(payload["gpus"]),
                "workers": payload["workers"],
                "mem_budget_mb": payload["mem_budget_mb"],
                "expires_at": time.time() + 1800,
            }
        if path.endswith("/release") or path.endswith("/renew"):
            return {"ok": True}
        raise AssertionError(path)

    def paths(self):
        return [p for p, _ in self.calls]


def _configure(monkeypatch, model, gpus=(0,), workers=1):
    asr_models = dict(imagehub._settings.get("asr_models") or {})
    asr_models[model] = {
        "enabled": True, "gpus": list(gpus), "workers": workers,
        "cards": 1,
        "workers_map": {str(g): int(workers) for g in gpus},
    }
    monkeypatch.setitem(imagehub._settings, "asr_models", asr_models)
    local_domains = dict(imagehub._settings.get("local_domains") or {})
    local_domains["ASR"] = True
    monkeypatch.setitem(imagehub._settings, "local_domains", local_domains)


def _configure_both(monkeypatch, gpus=(0,)):
    _configure(monkeypatch, QMODEL, gpus, 2)
    _configure(monkeypatch, PMODEL, gpus, 8)


@pytest.fixture(autouse=True)
def bff_env(monkeypatch):
    old_role = imagehub.APP_ROLE
    old_settings = copy.deepcopy(imagehub._settings)
    old_cfg = copy.deepcopy(getattr(imagehub, "_CLUSTER_CFG", {}))
    old_groups = copy.deepcopy(imagehub._ASR_GROUPS)
    old_threads = dict(imagehub._ASR_GROUP_THREADS)
    old_stop = dict(imagehub._ASR_GROUP_STOP)
    old_active = imagehub._asr_active
    old_gpu_active = dict(getattr(imagehub, "_asr_gpu_active", {}) or {})
    old_active_unknown = getattr(imagehub, "_asr_active_unknown", 0)
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS.clear()
        imagehub._ASR_GROUP_THREADS.clear()
        imagehub._ASR_GROUP_STOP.clear()
    imagehub._asr_active = 0
    imagehub._asr_gpu_active = {}
    imagehub._asr_active_unknown = 0
    imagehub.APP_ROLE = "node"
    monkeypatch.setattr(imagehub, "_asr_group_start_renewer",
                        lambda entry=None: None)
    monkeypatch.setattr(imagehub, "_asr_group_start_release_retry",
                        lambda entry=None: None)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    monkeypatch.setattr(imagehub, "_read_proc_argv", lambda _pid: [])
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    yield
    imagehub.APP_ROLE = old_role
    imagehub._settings.clear()
    imagehub._settings.update(old_settings)
    if hasattr(imagehub, "_CLUSTER_CFG"):
        imagehub._CLUSTER_CFG.clear()
        imagehub._CLUSTER_CFG.update(old_cfg)
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS.clear()
        imagehub._ASR_GROUPS.update(old_groups)
        imagehub._ASR_GROUP_THREADS.clear()
        imagehub._ASR_GROUP_THREADS.update(old_threads)
        imagehub._ASR_GROUP_STOP.clear()
        imagehub._ASR_GROUP_STOP.update(old_stop)
    imagehub._asr_active = old_active
    imagehub._asr_gpu_active = old_gpu_active
    imagehub._asr_active_unknown = old_active_unknown


class _FakeResp:
    def __init__(self, body=b"{}", status=200):
        self._body = body if isinstance(body, bytes) else body.encode()
        self.status = status
        self.code = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n=-1):
        out, self._body = self._body, b""
        return out


# ---------------------------------------------------------------------------
# BFF：同 lease 多模型 adopt / headers / load / unload
# ---------------------------------------------------------------------------

def test_bff_same_lease_adopt_two_models_profiles_and_refcount(monkeypatch):
    _configure_both(monkeypatch)
    center = _Center()
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    hdr_q = _headers(QMODEL, workers=2, placement_id="plc_q")
    hdr_p = _headers(PMODEL, workers=8, placement_id="plc_p")
    ctx_q = imagehub._asr_adopt_placement(_request(hdr_q), QMODEL)
    ctx_p = imagehub._asr_adopt_placement(_request(hdr_p), PMODEL)
    assert ctx_q["lease_id"] == ctx_p["lease_id"] == "lease-shared"
    assert ctx_q["model"] == QMODEL and ctx_q["workers"] == 2
    assert ctx_p["model"] == PMODEL and ctx_p["workers"] == 8
    assert ctx_p["group_id"] == _gid([0])
    assert center.paths() == ["/api/cluster/lease/adopt"] * 2
    entry = imagehub._asr_group_snapshot("lease-shared")
    assert entry["users"] == 2
    assert set(entry["models"]) == {QMODEL, PMODEL}
    assert entry["models"][QMODEL]["workers"] == 2
    assert entry["models"][PMODEL]["workers"] == 8
    assert set(entry["used_profiles"]) == {QMODEL, PMODEL}
    # 兼容字段仍指向首个模型，不破坏旧读取
    assert entry["model"] == QMODEL and entry["workers"] == 2
    # 请求模型 profile 头正确
    hq = imagehub._asr_gateway_group_headers(ctx_q)
    hp = imagehub._asr_gateway_group_headers(ctx_p)
    assert (hq["X-Asr-Model"], hq["X-Asr-Workers"]) == (QMODEL, "2")
    assert (hp["X-Asr-Model"], hp["X-Asr-Workers"]) == (PMODEL, "8")
    assert hq["X-Asr-Group-Id"] == hp["X-Asr-Group-Id"] == _gid([0])
    # 引用计数：首个结束不释放，第二个归零才进入 releasing
    imagehub._asr_group_release_ref(ctx_q["lease_id"])
    entry = imagehub._asr_group_snapshot("lease-shared")
    assert entry["users"] == 1 and entry["releasing"] is False
    imagehub._asr_group_release_ref(ctx_p["lease_id"])
    entry = imagehub._asr_group_snapshot("lease-shared")
    assert entry["users"] == 0 and entry["releasing"] is True
    assert entry["accepting"] is False


def test_bff_binding_plan_rejects_model_not_supporting_lease_card(monkeypatch):
    # qwen 配在 GPU0，paraformer 只在 GPU1：paraformer 请求 GPU0 域租约未接单拒绝
    _configure(monkeypatch, QMODEL, gpus=(0,), workers=2)
    _configure(monkeypatch, PMODEL, gpus=(1,), workers=8)
    center = _Center()
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    ctx = imagehub._asr_adopt_placement(
        _request(_headers(QMODEL, gpus=(0,), workers=2, placement_id="plc_q")),
        QMODEL)
    assert ctx["lease_id"] == "lease-shared"
    with pytest.raises(imagehub._TTSNotAdmitted) as ei:
        imagehub._asr_adopt_placement(
            _request(_headers(PMODEL, gpus=(0,), workers=8,
                              placement_id="plc_bad_card")),
            PMODEL)
    assert ei.value.status_code == 400
    assert center.paths() == ["/api/cluster/lease/adopt"]
    imagehub._asr_group_release_ref(ctx["lease_id"])


def test_bff_load_headers_use_request_model_profile(monkeypatch):
    _configure_both(monkeypatch)
    center = _Center()
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._asr_adopt_placement(
        _request(_headers(QMODEL, workers=2)), QMODEL)
    ctx_p = imagehub._asr_adopt_placement(
        _request(_headers(PMODEL, workers=8)), PMODEL)
    seen = []

    class _FakeUrlopen:
        def __call__(self, rq, timeout=None):
            hdr = {k.lower(): v for k, v in rq.header_items()}
            seen.append((rq.full_url, json.loads(rq.data.decode()), hdr))
            return _FakeResp(b'{"ok":true}')

    monkeypatch.setattr(imagehub.urllib.request, "urlopen", _FakeUrlopen())
    assert imagehub._asr_gateway_load_group(ctx_p) is True
    assert len(seen) == 1
    url, body, hdr = seen[0]
    assert url.endswith("/api/load")
    assert body == {"model": PMODEL}
    assert hdr["x-asr-group-id"] == _gid([0])
    assert hdr["x-asr-model"] == PMODEL
    assert hdr["x-asr-gpus"] == "0"
    assert hdr["x-asr-workers"] == "8"
    assert hdr["x-asr-mem-budget-mb"] == "0"


def test_bff_release_shared_lease_unloads_each_model_profile(monkeypatch):
    _configure_both(monkeypatch)
    center = _Center()
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._asr_adopt_placement(
        _request(_headers(QMODEL, workers=2)), QMODEL)
    imagehub._asr_adopt_placement(
        _request(_headers(PMODEL, workers=8)), PMODEL)
    entry = imagehub._asr_group_snapshot("lease-shared")
    seen = []

    class _FakeUrlopen:
        def __call__(self, rq, timeout=None):
            hdr = {k.lower(): v for k, v in rq.header_items()}
            body = json.loads(rq.data.decode())
            seen.append((rq.full_url, body, hdr))
            return _FakeResp(b'{"ok":true}')

    monkeypatch.setattr(imagehub.urllib.request, "urlopen", _FakeUrlopen())
    assert imagehub._asr_group_try_unload_group(entry) is True
    assert len(seen) == 2
    by_model = {body["model"]: (body, hdr) for _u, body, hdr in seen}
    assert set(by_model) == {QMODEL, PMODEL}
    qb, qh = by_model[QMODEL]
    pb, ph = by_model[PMODEL]
    assert qb["workers"] == 2 and qh["x-asr-workers"] == "2"
    assert pb["workers"] == 8 and ph["x-asr-workers"] == "8"
    for body, hdr in (qb, qh), (pb, ph):
        assert body["group_id"] == _gid([0])
        assert hdr["x-asr-group-id"] == _gid([0])
        assert hdr["x-asr-gpus"] == "0"


def test_bff_release_covers_local_config_model_on_lease_gpus(monkeypatch):
    # entry 仅用过 qwen；租约卡上同 gid 的 paraformer 也可能被网关加载过
    _configure_both(monkeypatch)
    center = _Center()
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    imagehub._asr_adopt_placement(
        _request(_headers(QMODEL, workers=2)), QMODEL)
    entry = imagehub._asr_group_snapshot("lease-shared")
    profiles = imagehub._asr_release_model_profiles(entry)
    assert set(profiles) == {QMODEL, PMODEL}
    assert profiles[PMODEL]["workers"] == 8
    seen = []

    class _FakeUrlopen:
        def __call__(self, rq, timeout=None):
            hdr = {k.lower(): v for k, v in rq.header_items()}
            seen.append((json.loads(rq.data.decode()), hdr))
            return _FakeResp(b'{"ok":true}')

    monkeypatch.setattr(imagehub.urllib.request, "urlopen", _FakeUrlopen())
    assert imagehub._asr_group_try_unload_group(entry) is True
    assert {b["model"] for b, _h in seen} == {QMODEL, PMODEL}
    pb = next(b for b, _h in seen if b["model"] == PMODEL)
    assert pb["workers"] == 8


def test_bff_shared_lease_release_verify_checks_all_models_and_processes(
        monkeypatch):
    meta = {"placement_id": "plc-v", "model": QMODEL,
            "group_id": _gid([0]), "gpus": [0], "workers": 2,
            "mem_budget_mb": 0}
    with imagehub._ASR_GROUPS_LOCK:
        entry = imagehub._asr_group_new_entry_locked(
            meta, "lease-v", 1, time.time() + 1800, users=0,
            accepting=False, stopping=True, releasing=True)
        imagehub._asr_entry_merge_profile_locked(
            entry, PMODEL, {"workers": 8, "mem_budget_mb": 0})
    state = {"active_p": 0, "loaded_p": False, "loading": {}}

    def qsnap(timeout=2.0):
        return {
            "targets": {
                f"asr:{QMODEL}": {"active": 0, "waiting": 0,
                                  "oldest_wait_s": 0.0},
                f"asr:{PMODEL}": {"active": state["active_p"],
                                  "waiting": 0, "oldest_wait_s": 0.0},
            },
            "loading": dict(state["loading"]), "loading_total": 0,
            "groups": [
                {"model": QMODEL, "group_id": _gid([0]), "gpus": [0],
                 "workers": 2, "active": 0, "waiting": 0,
                 "oldest_wait_s": 0.0},
                {"model": PMODEL, "group_id": _gid([0]), "gpus": [0],
                 "workers": 8, "active": state["active_p"], "waiting": 0,
                 "oldest_wait_s": 0.0},
            ],
        }

    def msnap(timeout=2.0):
        return {"ok": True, "models": {
            QMODEL: {"available": True, "configured": 2, "running": 0,
                     "loaded": 0, "workers": [
                         {"port": 5750, "gpus": [0], "alive": False},
                         {"port": 5751, "gpus": [0], "alive": False}]},
            PMODEL: {"available": True, "configured": 8, "running": 0,
                     "loaded": 0, "workers": [
                         {"port": 5760 + i, "gpus": [0], "alive": False}
                         for i in range(8)]},
        }}

    def dsnap(timeout=2.0):
        rows = []
        if state["loaded_p"]:
            rows.append({"port": 5760, "gpus": [0], "active": 0, "mem": 1})
        return {"ok": True, "models": {QMODEL: [], PMODEL: rows}}

    monkeypatch.setattr(imagehub, "_asr_queue_snapshot", qsnap)
    monkeypatch.setattr(imagehub, "_asr_gateway_models_snapshot", msnap)
    monkeypatch.setattr(imagehub, "_asr_gateway_detail_snapshot", dsnap)
    assert imagehub._asr_group_release_verified(entry) is True
    # 共享 gid：请求模型之外的其它模型槽位忙/加载中都必须阻塞释放核验
    state["active_p"] = 1
    assert imagehub._asr_group_release_verified(entry) is False
    state["active_p"] = 0
    state["loading"] = {PMODEL: 1}
    assert imagehub._asr_group_release_verified(entry) is False
    state["loading"] = {}
    state["loaded_p"] = True
    assert imagehub._asr_group_release_verified(entry) is False
    state["loaded_p"] = False
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps",
                        lambda: [(999, 0)])
    monkeypatch.setattr(
        imagehub, "_read_proc_argv",
        lambda pid: ["python", "-m", "asr_multi.workers.funasr_worker"])
    assert imagehub._asr_group_release_verified(entry) is False


def test_bff_release_verified_requires_all_model_rows_and_selective_gpu_rows(
        monkeypatch):
    meta = {"placement_id": "plc-rv2", "model": QMODEL,
            "group_id": _gid([0]), "gpus": [0], "workers": 2,
            "mem_budget_mb": 0}
    with imagehub._ASR_GROUPS_LOCK:
        entry = imagehub._asr_group_new_entry_locked(
            meta, "lease-rv2", 1, time.time() + 1800, users=0)
        imagehub._asr_entry_merge_profile_locked(
            entry, PMODEL, {"workers": 8, "mem_budget_mb": 0})
    queue = {
        "targets": {
            f"asr:{QMODEL}": {"active": 0, "waiting": 0,
                              "oldest_wait_s": 0.0},
            f"asr:{PMODEL}": {"active": 0, "waiting": 0,
                              "oldest_wait_s": 0.0},
        },
        "loading": {}, "loading_total": 0,
        "groups": [
            {"model": QMODEL, "group_id": _gid([0]), "gpus": [0],
             "workers": 2, "active": 0, "waiting": 0,
             "oldest_wait_s": 0.0},
            {"model": PMODEL, "group_id": _gid([0]), "gpus": [0],
             "workers": 8, "active": 0, "waiting": 0,
             "oldest_wait_s": 0.0},
        ],
    }
    base_models = {"ok": True, "models": {
        QMODEL: {"available": True, "configured": 2, "running": 0,
                 "loaded": 0, "groups": [
                     {"model": QMODEL, "group_id": _gid([0]),
                      "gpus": [0], "workers": 2}],
                 "workers": [
                     {"port": 5750, "gpus": [0], "alive": False},
                     {"port": 5751, "gpus": [0], "alive": False}]},
        PMODEL: {"available": True, "configured": 8, "running": 0,
                 "loaded": 0, "groups": [
                     {"model": PMODEL, "group_id": _gid([0]),
                      "gpus": [0], "workers": 8}],
                 "workers": [
                     {"port": 5760 + i, "gpus": [0], "alive": False}
                     for i in range(8)]},
    }}
    base_detail = {"ok": True, "models": {QMODEL: [], PMODEL: []}}
    state = {"models": base_models, "detail": base_detail}
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                        lambda timeout=2.0: copy.deepcopy(queue))
    monkeypatch.setattr(imagehub, "_asr_gateway_models_snapshot",
                        lambda timeout=2.0: copy.deepcopy(state["models"]))
    monkeypatch.setattr(imagehub, "_asr_gateway_detail_snapshot",
                        lambda timeout=2.0: copy.deepcopy(state["detail"]))
    assert imagehub._asr_group_release_verified(entry) is True
    # 非目标卡（GPU1）畸形 alive/loaded 行不毒化本组释放核验
    m_other = copy.deepcopy(base_models)
    m_other["models"][QMODEL]["workers"].append(
        {"port": 5799, "gpus": [1], "alive": "bad", "loaded": "bad"})
    m_other["models"]["other-model"] = {
        "available": True, "configured": 1, "running": 0, "loaded": 0,
        "workers": [{"port": 5798, "gpus": [1], "alive": "bad"}]}
    d_other = copy.deepcopy(base_detail)
    d_other["models"][QMODEL].append({"port": 5799, "gpus": [1]})
    d_other["models"]["other-model"] = [{"port": 5798, "gpus": [1]}]
    state["models"], state["detail"] = m_other, d_other
    assert imagehub._asr_group_release_verified(entry) is True
    # 多模型缺 models 行 / 缺 detail list 行 / 空 detail 均 fail-closed
    m_missing = copy.deepcopy(base_models)
    m_missing["models"].pop(PMODEL)
    state["models"], state["detail"] = m_missing, base_detail
    assert imagehub._asr_group_release_verified(entry) is False
    d_missing = copy.deepcopy(base_detail)
    d_missing["models"].pop(PMODEL)
    state["models"], state["detail"] = base_models, d_missing
    assert imagehub._asr_group_release_verified(entry) is False
    state["models"], state["detail"] = base_models, {
        "ok": True, "models": {}}
    assert imagehub._asr_group_release_verified(entry) is False
    # 本卡畸形 alive 仍 fail-closed
    m_bad = copy.deepcopy(base_models)
    m_bad["models"][QMODEL]["workers"][0]["alive"] = "bad"
    state["models"], state["detail"] = m_bad, base_detail
    assert imagehub._asr_group_release_verified(entry) is False
    # 非 required 模型行 workers 非 list 不得跳过其 groups 校验（匹配 gid 即
    # 成为 required 并因缺 list 失败）
    m_grp_bad = copy.deepcopy(base_models)
    m_grp_bad["models"]["other-bad"] = {
        "available": True, "workers": "bad",
        "groups": [{"model": "other-bad", "group_id": _gid([0]),
                    "gpus": [0], "workers": 1}]}
    state["models"], state["detail"] = m_grp_bad, base_detail
    assert imagehub._asr_group_release_verified(entry) is False


def test_bff_release_after_config_deleted_gateway_restart_queue_evidence(
        monkeypatch):
    _configure(monkeypatch, QMODEL, gpus=(0,), workers=2)
    meta = {"placement_id": "plc-del", "model": QMODEL,
            "group_id": _gid([0]), "gpus": [0], "workers": 2,
            "mem_budget_mb": 0}
    with imagehub._ASR_GROUPS_LOCK:
        entry = imagehub._asr_group_new_entry_locked(
            meta, "lease-del", 1, time.time() + 1800, users=0)
    # 配置已删除 + 网关重启：groups/targets 均无 qwen；仅剩另一卡 PMODEL
    queue = {
        "targets": {f"asr:{PMODEL}": {
            "active": 0, "waiting": 0, "oldest_wait_s": 0.0}},
        "loading": {}, "loading_total": 0,
        "groups": [{"model": PMODEL, "group_id": _gid([1]), "gpus": [1],
                    "workers": 8, "active": 0, "waiting": 0,
                    "oldest_wait_s": 0.0}],
    }
    models = {"ok": True, "models": {
        QMODEL: {"available": True, "configured": 0, "running": 0,
                 "loaded": 0, "workers": [], "groups": []},
        PMODEL: {"available": True, "configured": 8, "running": 0,
                 "loaded": 0, "groups": [
                     {"model": PMODEL, "group_id": _gid([1]),
                      "gpus": [1], "workers": 8}],
                 "workers": [
                     {"port": 5776 + i, "gpus": [1], "alive": False}
                     for i in range(8)]},
    }}
    detail = {"ok": True, "models": {QMODEL: [], PMODEL: []}}
    state = {"models": models, "detail": detail}
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                        lambda timeout=2.0: copy.deepcopy(queue))
    monkeypatch.setattr(imagehub, "_asr_gateway_models_snapshot",
                        lambda timeout=2.0: copy.deepcopy(state["models"]))
    monkeypatch.setattr(imagehub, "_asr_gateway_detail_snapshot",
                        lambda timeout=2.0: copy.deepcopy(state["detail"]))
    # 无 evidence 时 _asr_group_queue_idle 仍 fail-closed（缺 target）
    assert imagehub._asr_group_queue_idle(entry, queue) is False
    # 结合 models/detail 明确 configured=0 且无 worker/known 组 -> 受控视为空闲
    assert imagehub._asr_group_release_verified(entry) is True
    # 缺组/target 但目标卡仍有 alive worker -> fail-closed
    m_cfg = copy.deepcopy(models)
    m_cfg["models"][QMODEL]["configured"] = 1
    m_cfg["models"][QMODEL]["workers"] = [
        {"port": 5750, "gpus": [0], "alive": True, "loaded": False}]
    state["models"] = m_cfg
    assert imagehub._asr_group_release_verified(entry) is False
    # detail 缺该模型行 / 空 detail 均 fail-closed
    state["models"] = models
    state["detail"] = {"ok": True, "models": {PMODEL: []}}
    assert imagehub._asr_group_release_verified(entry) is False
    state["detail"] = {"ok": True, "models": {}}
    assert imagehub._asr_group_release_verified(entry) is False
    # detail 缺该模型行/空 detail 时证据函数自身也必须 False
    assert imagehub._asr_group_queue_idle(
        entry, queue, gateway_models=models,
        gateway_detail={"ok": True, "models": {PMODEL: []}}) is False
    assert imagehub._asr_group_queue_idle(
        entry, queue, gateway_models=models,
        gateway_detail={"ok": True, "models": {}}) is False
    # detail 仍在租约卡有 loaded worker -> fail-closed
    state["detail"] = {"ok": True, "models": {
        QMODEL: [{"port": 5750, "gpus": [0]}], PMODEL: []}}
    assert imagehub._asr_group_release_verified(entry) is False


@pytest.mark.parametrize("mode", ["disabled", "moved", "deleted_restart"])
def test_bff_release_queue_evidence_disabled_moved_and_restart(
        monkeypatch, mode):
    _configure(monkeypatch, QMODEL, gpus=(0,), workers=2)
    meta = {"placement_id": "plc-evm", "model": QMODEL,
            "group_id": _gid([0]), "gpus": [0], "workers": 2,
            "mem_budget_mb": 0}
    with imagehub._ASR_GROUPS_LOCK:
        entry = imagehub._asr_group_new_entry_locked(
            meta, "lease-evm", 1, time.time() + 1800, users=0)
    queue = {"targets": {}, "loading": {}, "loading_total": 0,
             "groups": []}
    detail = {"ok": True, "models": {QMODEL: []}}
    if mode == "disabled":
        # 配置行仍存在但已禁用：网关重启后无 groups/target，dead worker 配置行
        row = {"available": True, "configured": 2, "running": 0,
               "loaded": 0, "groups": [], "workers": [
                   {"port": 5750, "gpus": [0], "alive": False,
                    "loaded": False},
                   {"port": 5751, "gpus": [0], "alive": False,
                    "loaded": False}]}
    elif mode == "moved":
        # 配置已迁卡到 GPU1：租约 GPU0 无 alive/loaded worker
        group1 = {"model": QMODEL, "group_id": _gid([1]),
                  "gpus": [1], "workers": 8}
        row = {"available": True, "configured": 8, "running": 0,
               "loaded": 0, "groups": [group1], "workers": [
                   {"port": 5776 + i, "gpus": [1], "alive": False,
                    "loaded": False} for i in range(8)]}
        queue["groups"] = [{"model": QMODEL, "group_id": _gid([1]),
                            "gpus": [1], "workers": 8, "active": 0,
                            "waiting": 0, "oldest_wait_s": 0.0}]
        queue["targets"] = {f"asr:{QMODEL}:{_gid([1])}": {
            "active": 0, "waiting": 0, "oldest_wait_s": 0.0}}
    else:
        # 配置已删除 + 网关重启
        row = {"available": True, "configured": 0, "running": 0,
               "loaded": 0, "groups": [], "workers": []}
    models = {"ok": True, "models": {QMODEL: row}}
    state = {"models": models, "detail": detail}
    monkeypatch.setattr(imagehub, "_asr_queue_snapshot",
                        lambda timeout=2.0: copy.deepcopy(queue))
    monkeypatch.setattr(imagehub, "_asr_gateway_models_snapshot",
                        lambda timeout=2.0: copy.deepcopy(state["models"]))
    monkeypatch.setattr(imagehub, "_asr_gateway_detail_snapshot",
                        lambda timeout=2.0: copy.deepcopy(state["detail"]))
    assert imagehub._asr_group_release_verified(entry) is True
    # 目标卡 worker 存活/已加载或 detail 残留 -> fail-closed
    bad = copy.deepcopy(models)
    if bad["models"][QMODEL]["workers"]:
        # 放入一张属于租约 GPU0 的 worker 并置 alive
        bad["models"][QMODEL]["workers"].append(
            {"port": 5750, "gpus": [0], "alive": True, "loaded": False})
    else:
        bad["models"][QMODEL]["workers"].append(
            {"port": 5750, "gpus": [0], "alive": True, "loaded": False})
    state["models"] = bad
    assert imagehub._asr_group_release_verified(entry) is False
    state["models"] = models
    state["detail"] = {"ok": True, "models": {
        QMODEL: [{"port": 5750, "gpus": [0]}]}}
    assert imagehub._asr_group_release_verified(entry) is False


def test_bff_unload_group_400_strict_and_no_global_fallback(monkeypatch):
    _configure(monkeypatch, QMODEL, gpus=(0,), workers=2)
    meta = {"placement_id": "plc-400", "model": QMODEL,
            "group_id": _gid([0]), "gpus": [0], "workers": 2,
            "mem_budget_mb": 0}
    with imagehub._ASR_GROUPS_LOCK:
        entry = imagehub._asr_group_new_entry_locked(
            meta, "lease-400", 1, time.time() + 1800, users=0)
    snap = {"ok": True, "models": {
        QMODEL: {"available": True, "configured": 2, "running": 0,
                 "loaded": 0, "workers": [
                     {"port": 5750, "gpus": [0], "alive": False,
                      "loaded": False},
                     {"port": 5751, "gpus": [0], "alive": False,
                      "loaded": False}]}}}
    monkeypatch.setattr(imagehub, "_asr_gateway_models_snapshot",
                        lambda timeout=2.0: copy.deepcopy(snap))
    body_state = {"body": b"{}", "requests": []}

    def make_urlopen():
        def fake(rq, timeout=None):
            body_state["requests"].append(rq)
            raise urllib.error.HTTPError(
                rq.full_url, 400, "bad", {}, io.BytesIO(body_state["body"]))
        return fake

    monkeypatch.setattr(imagehub.urllib.request, "urlopen", make_urlopen())
    # 明确未知模型 + 确认无 worker -> 受控跳过
    body_state["body"] = json.dumps({"detail": "未知模型"}).encode()
    assert imagehub._asr_gateway_unload_group(entry) is True
    body_state["body"] = json.dumps({"code": "no_scope"}).encode()
    assert imagehub._asr_gateway_unload_group(entry) is True
    # 畸形响应体 / 其它 400 -> 返回 False
    body_state["body"] = b"{}"
    assert imagehub._asr_gateway_unload_group(entry) is False
    body_state["body"] = json.dumps({"detail": "bad group"}).encode()
    assert imagehub._asr_gateway_unload_group(entry) is False
    # 明确未知模型但网关仍有存活/加载 worker -> fail-closed False
    body_state["body"] = json.dumps({"detail": "未知模型"}).encode()
    snap_alive = copy.deepcopy(snap)
    snap_alive["models"][QMODEL]["workers"][0]["alive"] = True
    monkeypatch.setattr(imagehub, "_asr_gateway_models_snapshot",
                        lambda timeout=2.0: copy.deepcopy(snap_alive))
    assert imagehub._asr_gateway_unload_group(entry) is False
    # 模型清单缺测 -> 不能作为跳过依据
    monkeypatch.setattr(imagehub, "_asr_gateway_models_snapshot",
                        lambda timeout=2.0: None)
    assert imagehub._asr_gateway_unload_group(entry) is False
    # 跨域 _asr_gateway_unload(gpus)：冲突组卸载失败不得回落全局 /api/unload {}
    with imagehub._ASR_GROUPS_LOCK:
        imagehub._ASR_GROUPS["lease-400"]["users"] = 0
    body_state["requests"].clear()
    body_state["body"] = json.dumps({"detail": "bad group"}).encode()
    assert imagehub._asr_gateway_unload(gpus=[0]) is False
    assert len(body_state["requests"]) == 1
    req = body_state["requests"][0]
    assert json.loads(req.data.decode()).get("model") == QMODEL
    assert not any(json.loads(r.data.decode()) == {}
                   for r in body_state["requests"])


# ---------------------------------------------------------------------------
# BFF：同 gid 多模型心跳独立
# ---------------------------------------------------------------------------

def test_bff_heartbeat_same_gid_two_models_independent(monkeypatch):
    _configure_both(monkeypatch)
    meta = {"placement_id": "plc-hb", "model": QMODEL,
            "group_id": _gid([0]), "gpus": [0], "workers": 2,
            "mem_budget_mb": 0}
    with imagehub._ASR_GROUPS_LOCK:
        entry = imagehub._asr_group_new_entry_locked(
            meta, "lease-hb", 1, time.time() + 1800, users=1)
        # qwen 租约正在释放：仅影响已使用模型 qwen，不影响未使用的 paraformer
        entry.update(accepting=False, stopping=True, releasing=True)
    qworkers = [
        {"port": 5750, "gpus": [0], "alive": True},
        {"port": 5751, "gpus": [0], "alive": True},
    ]
    pworkers = [
        {"port": 5760 + i, "gpus": [0], "alive": False} for i in range(8)
    ]
    queue = {
        "targets": {
            f"asr:{QMODEL}": {"active": 0, "waiting": 0,
                              "oldest_wait_s": 0.0},
            f"asr:{PMODEL}": {"active": 0, "waiting": 1,
                              "oldest_wait_s": 0.4},
        },
        "loading": {}, "loading_total": 0,
        "groups": [
            {"model": QMODEL, "group_id": _gid([0]), "gpus": [0],
             "workers": 2, "active": 1, "waiting": 0,
             "oldest_wait_s": 0.0},
            {"model": PMODEL, "group_id": _gid([0]), "gpus": [0],
             "workers": 8, "active": 0, "waiting": 1,
             "oldest_wait_s": 0.4},
        ],
    }
    models = {"ok": True, "models": {
        QMODEL: {"available": True, "configured": 2, "running": 2,
                 "loaded": 2, "workers": qworkers},
        PMODEL: {"available": True, "configured": 8, "running": 0,
                 "loaded": 0, "workers": pworkers},
    }}
    detail = {"ok": True, "models": {
        QMODEL: [{"port": 5750, "gpus": [0], "active": 1, "mem": 1},
                 {"port": 5751, "gpus": [0], "active": 0, "mem": 1}],
        PMODEL: [],
    }}
    entries = imagehub._node_obs_asr_models(
        queue_snap=queue, gateway_models=models, gateway_detail=detail)
    by_model = {e["model"]: e for e in entries}
    assert set(by_model) == {QMODEL, PMODEL}
    q = by_model[QMODEL]
    p = by_model[PMODEL]
    assert q["group_id"] == p["group_id"] == _gid([0])
    # 租约正在释放 -> 已使用模型 qwen 不可用；未使用模型 paraformer 仍可用冷态
    assert q["available"] is False
    assert q["loaded"] is True and q["actual_gpus"] == [0]
    assert p["available"] is True
    assert p["loaded"] is False and p["actual_gpus"] == []
    assert p["workers"] == 8 and p["active"] == 0 and p["queue"] == 1
    assert p["oldest_wait_s"] == 0.4


# ---------------------------------------------------------------------------
# ASR 网关：同 gid 多模型状态独立 / 互斥串行 / 按序切换
# ---------------------------------------------------------------------------

GATEWAY_CFG = {
    "asr_idle_ttl_s": 1,
    "asr_models": {
        QMODEL: {"gpus": [0], "workers": 2, "cards": 1,
                 "workers_map": {"0": 2}},
        PMODEL: {"gpus": [0], "workers": 8, "cards": 1,
                 "workers_map": {"0": 8}},
    },
}


class _GResp:
    def __init__(self, status=200, data=None):
        self.status_code = status
        self._data = data if data is not None else {}

    def json(self):
        return self._data


class _Upload:
    filename = "a.wav"
    content_type = "audio/wav"

    def __init__(self):
        self.file = io.BytesIO(b"RIFF")


class _GatewayHarness:
    def __init__(self):
        self.state = {}
        self.load_posts = []
        self.unload_posts = []
        self.stopped = []
        self.transcribe_posts = []
        self.events = []
        self.lock = threading.Lock()
        self.block_port = None
        self.enter_event = threading.Event()
        self.release_event = threading.Event()

    def health(self, port, model=None):
        with self.lock:
            st = self.state.get(int(port))
            if not st:
                return None
            if model and st.get("model") != model:
                return None
            return dict(st)

    def start(self, model, w):
        with self.lock:
            self.state[int(w["port"])] = {
                "ok": True, "model": model, "loaded": False, "active": 0,
                "gpus": list(w["gpus"]),
            }
            self.events.append(("start", model, int(w["port"])))
        return True

    def post(self, url, **kw):
        port = int(url.split("127.0.0.1:", 1)[1].split("/", 1)[0])
        path = "/" + url.split("127.0.0.1:%d/" % port, 1)[1]
        if path == "/load":
            with self.lock:
                if port in self.state:
                    self.state[port]["loaded"] = True
                self.load_posts.append(port)
                self.events.append(("load", port))
            return _GResp(200, {"ok": True})
        if path == "/unload":
            with self.lock:
                if port in self.state:
                    self.state[port]["loaded"] = False
                self.unload_posts.append(port)
                self.events.append(("unload", port))
            return _GResp(200, {"ok": True})
        if path == "/transcribe":
            with self.lock:
                self.transcribe_posts.append((self.state.get(port, {}).get(
                    "model"), port))
                model = self.state.get(port, {}).get("model")
                if port in self.state:
                    self.state[port]["active"] = 1
                self.events.append(("transcribe_start", model, port))
            if self.block_port == port:
                self.enter_event.set()
                self.release_event.wait(5)
            with self.lock:
                if port in self.state:
                    self.state[port]["active"] = 0
                self.events.append(("transcribe_end", model, port))
            return _GResp(200, {"text": "ok", "port": port})
        return _GResp(200, {})

    def stop_workers(self, model, force=False, ports=None):
        if ports is None:
            ports = [w["port"] for w in ag._pool(model)]
        for p in ports:
            self.stopped.append((model, int(p)))
            self.events.append(("stop", model, int(p)))
        with self.lock:
            for p in ports:
                self.state.pop(int(p), None)


class _FakeProc:
    def __init__(self, pid):
        self.pid = pid

    def poll(self):
        return None


@pytest.fixture
def gw(monkeypatch):
    old = {
        "_known": dict(ag._KNOWN_GROUPS),
        "_managed": dict(ag._MANAGED_GROUPS),
        "_procs": dict(ag._procs), "_proc_gpus": dict(ag._proc_gpus),
        "_draining": dict(ag._draining),
        "_metrics": copy.deepcopy(ag._GROUP_METRICS),
        "_pending": copy.deepcopy(ag._pending),
        "_rr": dict(ag._rr), "_last": dict(ag._last_used),
        "_hot": dict(ag._hot_cache), "_key": ag.ASR_GATEWAY_KEY,
        "_owners": {k: dict(v) for k, v in ag._GPU_OWNERS.items()},
        "_switch": copy.deepcopy(ag._SWITCH_OWNERS),
        "_admit_waiting": ag._ADMIT_WAITING,
        "_admit_seq": ag._ADMIT_SEQ,
        "_wait_seq": ag._WAIT_SEQ,
    }
    with ag._pool_lock:
        ag._procs.clear(); ag._proc_gpus.clear(); ag._draining.clear()
        ag._MANAGED_GROUPS.clear(); ag._KNOWN_GROUPS.clear()
    with ag._ADMIT_CV:
        ag._ADMIT_QUEUE.clear(); ag._GPU_OWNERS.clear()
        ag._SWITCH_OWNERS.clear()
        ag._ADMIT_WAITING = 0
        ag._ADMIT_SEQ = 0
    ag._WAIT_SEQ = 0
    with ag._GROUP_METRICS_LOCK:
        ag._GROUP_METRICS.clear()
    with ag._pending_lock:
        ag._pending.clear()
    with ag._rr_lock:
        ag._rr.clear()
    with ag._last_lock:
        ag._last_used.clear()
    ag._hot_cache["model"] = None
    ag.ASR_GATEWAY_KEY = ""
    h = _GatewayHarness()
    monkeypatch.setattr(ag, "_settings", lambda: copy.deepcopy(GATEWAY_CFG))
    monkeypatch.setattr(ag, "_settings_readable", lambda: False)
    monkeypatch.setattr(ag, "_health", h.health)
    monkeypatch.setattr(ag, "_start", h.start)
    monkeypatch.setattr(ag, "_stop_workers", h.stop_workers)
    monkeypatch.setattr(ag, "_proc_owned", lambda p: True)
    monkeypatch.setattr(ag, "_bff_image_busy_on_gpus", lambda gpus: False)
    monkeypatch.setattr(ag, "_bff_release_image_backends", lambda gpus=None: True)
    monkeypatch.setattr(ag, "_free_mem", lambda g: 1 << 20)
    monkeypatch.setattr(ag, "_gpu_total", lambda g: 1 << 20)
    monkeypatch.setattr(ag.requests, "post", h.post)

    def fake_get(url, **kw):
        if "/api/queue" in url and ag.TTS_GATEWAY_URL in url:
            return _GResp(200, {"ok": True, "groups": []})
        if "/api/models" in url and ag.TTS_GATEWAY_URL in url:
            return _GResp(200, {"ok": True, "models": {}})
        if "/health" in url and ag.TTS_GATEWAY_URL in url:
            return _GResp(200, {"ok": True, "resident": None,
                                "workers": {}, "loading_total": 0})
        raise AssertionError("unexpected GET " + url)

    monkeypatch.setattr(ag.requests, "get", fake_get)
    try:
        yield h
    finally:
        with ag._pool_lock:
            ag._procs.clear(); ag._procs.update(old["_procs"])
            ag._proc_gpus.clear(); ag._proc_gpus.update(old["_proc_gpus"])
            ag._draining.clear(); ag._draining.update(old["_draining"])
            ag._MANAGED_GROUPS.clear(); ag._MANAGED_GROUPS.update(old["_managed"])
            ag._KNOWN_GROUPS.clear(); ag._KNOWN_GROUPS.update(old["_known"])
        with ag._ADMIT_CV:
            ag._ADMIT_QUEUE.clear(); ag._GPU_OWNERS.clear()
            ag._GPU_OWNERS.update(old["_owners"])
            ag._SWITCH_OWNERS.clear()
            ag._SWITCH_OWNERS.update(old["_switch"])
            ag._ADMIT_WAITING = old["_admit_waiting"]
            ag._ADMIT_SEQ = old["_admit_seq"]
        ag._WAIT_SEQ = old["_wait_seq"]
        with ag._GROUP_METRICS_LOCK:
            ag._GROUP_METRICS.clear(); ag._GROUP_METRICS.update(old["_metrics"])
        with ag._pending_lock:
            ag._pending.clear(); ag._pending.update(old["_pending"])
        with ag._rr_lock:
            ag._rr.clear(); ag._rr.update(old["_rr"])
        with ag._last_lock:
            ag._last_used.clear(); ag._last_used.update(old["_last"])
        ag._hot_cache.clear(); ag._hot_cache.update(old["_hot"])
        ag.ASR_GATEWAY_KEY = old["_key"]


def _gw_req(headers=None, path="/api/load", method="POST"):
    items = [(k.lower().encode(), str(v).encode())
             for k, v in (headers or {}).items()]
    return Request({
        "type": "http", "asgi": {"version": "3.0"},
        "http_version": "1.1", "method": method, "scheme": "http",
        "path": path, "raw_path": path.encode(),
        "query_string": b"", "headers": items,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 5577),
    }, lambda: None)


def _gw_headers(model, gpus=(0,), workers=1):
    return {
        "X-Asr-Group-Id": _gid(gpus),
        "X-Asr-Model": model,
        "X-Asr-Gpus": ",".join(str(g) for g in gpus),
        "X-Asr-Workers": str(workers),
        "X-Asr-Mem-Budget-Mb": "0",
    }


def _wait_until(pred, timeout=4.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if pred():
                return True
        except Exception:
            pass
        time.sleep(0.02)
    return False


def test_gateway_same_gid_two_models_load_status_and_switch(gw):
    r = ag.load({"model": QMODEL},
                request=_gw_req(_gw_headers(QMODEL, workers=2)))
    assert r["ok"] is True and r["gpus"] == [0] and r["workers"] == 2
    assert sorted(gw.load_posts) == [5750, 5751]
    ms = ag.models()["models"]
    qg = {g["group_id"]: g for g in ms[QMODEL]["groups"]}[_gid([0])]
    pg = {g["group_id"]: g for g in ms[PMODEL]["groups"]}[_gid([0])]
    assert qg["loaded"] is True and qg["workers"] == 2
    assert qg["gpus"] == [0] and qg["ports"] == [5750, 5751]
    assert pg["loaded"] is False and pg["workers"] == 8
    # 两模型同域级 gid 在 /api/queue 与 /api/models 独立输出
    q = ag.queue(_gw_req(method="GET", path="/api/queue"))
    qrows = {(g["model"], g["group_id"]): g for g in q["groups"]}
    assert (QMODEL, _gid([0])) in qrows and (PMODEL, _gid([0])) in qrows
    assert qrows[(QMODEL, _gid([0]))]["workers"] == 2
    assert qrows[(PMODEL, _gid([0]))]["workers"] == 8
    detail = ag.status_detail()["models"]
    assert len(detail[QMODEL]) == 2 and detail[PMODEL] == []
    # 同 gid 切到另一模型：卸载/停止同卡旧模型 worker 后加载新模型
    gw.events.clear()
    r2 = ag.load({"model": PMODEL},
                 request=_gw_req(_gw_headers(PMODEL, workers=8)))
    assert r2["ok"] is True and r2["workers"] == 8
    assert sorted(gw.load_posts[-8:]) == list(range(5760, 5768))
    assert all(p not in gw.state for p in (5750, 5751))
    ms2 = ag.models()["models"]
    qg2 = {g["group_id"]: g for g in ms2[QMODEL]["groups"]}[_gid([0])]
    pg2 = {g["group_id"]: g for g in ms2[PMODEL]["groups"]}[_gid([0])]
    assert qg2["loaded"] is False
    assert pg2["loaded"] is True and pg2["ports"] == list(range(5760, 5768))
    detail2 = ag.status_detail()["models"]
    assert detail2[QMODEL] == [] and len(detail2[PMODEL]) == 8


def test_gateway_same_gid_concurrent_transcribe_serialized_no_interrupt(gw):
    assert ag.load({"model": QMODEL},
                   request=_gw_req(_gw_headers(QMODEL, workers=2)))["ok"]
    sc_q = ag._normalize_group_scope(QMODEL, _gid([0]), [0], 2, 0)
    sc_p = ag._normalize_group_scope(PMODEL, _gid([0]), [0], 8, 0)
    gw.block_port = 5750
    out_q = {}
    t_q = threading.Thread(
        target=lambda: out_q.update(
            ag._do_transcribe(_Upload(), QMODEL, "auto", "", "json",
                              scope=sc_q)))
    t_q.start()
    assert gw.enter_event.wait(3)
    # 模型 A 在途：模型 B 的请求必须准入等待，不得切换/卸载 A
    out_p = {}
    err_p = {}

    def run_p():
        try:
            out_p["r"] = ag._do_transcribe(
                _Upload(), PMODEL, "auto", "", "json", scope=sc_p)
        except Exception as e:
            err_p["e"] = e

    t_p = threading.Thread(target=run_p)
    t_p.start()
    assert _wait_until(
        lambda: ag._group_metrics_snapshot(PMODEL, _gid([0]))["waiting"] == 1)
    time.sleep(0.15)
    assert not any(ev[0] == "stop" and ev[1] == QMODEL
                   for ev in gw.events)
    assert not any(ev[0] == "transcribe_start" and ev[1] == PMODEL
                   for ev in gw.events)
    assert gw.state[5750]["loaded"] is True
    gw.release_event.set()
    t_q.join(6); t_p.join(6)
    assert not t_q.is_alive() and not t_p.is_alive()
    assert out_q["port"] in (5750, 5751)
    assert "e" not in err_p
    assert out_p["r"]["port"] in range(5760, 5768)
    ev_names = [ev[0] for ev in gw.events]
    # A 转写结束后才停止/切换并启动 B
    a_end = next(i for i, ev in enumerate(gw.events)
                 if ev == ("transcribe_end", QMODEL, out_q["port"]))
    first_stop_a = next(i for i, ev in enumerate(gw.events)
                        if ev[0] == "stop" and ev[1] == QMODEL)
    assert a_end < first_stop_a
    assert "load" in ev_names


def test_gateway_load_waits_for_other_model_active_before_switch(gw):
    assert ag.load({"model": QMODEL},
                   request=_gw_req(_gw_headers(QMODEL, workers=2)))["ok"]
    with gw.lock:
        gw.state[5750]["active"] = 1
    out = {}
    err = {}

    def do_load():
        try:
            out["r"] = ag.load(
                {"model": PMODEL},
                request=_gw_req(_gw_headers(PMODEL, workers=8)))
        except Exception as e:
            err["e"] = e

    t = threading.Thread(target=do_load)
    t.start()
    time.sleep(0.2)
    # A 仍在途：B 的加载不得硬卸载/停止 A
    assert gw.state.get(5750, {}).get("loaded") is True
    assert not any(ev[0] == "stop" and ev[1] == QMODEL for ev in gw.events)
    assert not any(ev[0] == "load" and ev[1] in range(5760, 5768)
                   for ev in gw.events)
    with gw.lock:
        gw.state[5750]["active"] = 0
    t.join(5)
    assert not t.is_alive()
    assert "e" not in err and out.get("r", {}).get("ok") is True
    assert 5750 not in gw.state and 5751 not in gw.state
    assert gw.state[5760]["loaded"] is True


def test_gateway_three_models_same_gpu_load_and_transcribe_no_deadlock(
        gw, monkeypatch):
    cfg = copy.deepcopy(GATEWAY_CFG)
    cfg["asr_models"][SMODEL] = {
        "gpus": [0], "workers": 1, "cards": 1, "workers_map": {"0": 1}}
    monkeypatch.setattr(ag, "_settings", lambda: copy.deepcopy(cfg))
    monkeypatch.setattr(ag, "ASR_SWITCH_WAIT", 8.0)
    assert ag.load({"model": SMODEL},
                   request=_gw_req(_gw_headers(SMODEL, workers=1)))["ok"]
    sc_c = ag._normalize_group_scope(SMODEL, _gid([0]), [0], 1, 0)
    sc_b = ag._normalize_group_scope(PMODEL, _gid([0]), [0], 8, 0)
    gw.block_port = 5810
    res = {}
    t_c = threading.Thread(
        target=lambda: res.update(
            c=ag._do_transcribe(_Upload(), SMODEL, "auto", "", "json",
                                scope=sc_c)))
    t_c.start()
    assert gw.enter_event.wait(3)
    err_b = {}

    def run_b():
        try:
            res["b"] = ag._do_transcribe(
                _Upload(), PMODEL, "auto", "", "json", scope=sc_b)
        except Exception as e:
            err_b["e"] = e

    t_b = threading.Thread(target=run_b)
    t_b.start()
    assert _wait_until(
        lambda: ag._group_metrics_snapshot(PMODEL, _gid([0]))["waiting"] == 1)
    out_a = {}
    err_a = {}

    def run_a():
        try:
            out_a["r"] = ag.load(
                {"model": QMODEL},
                request=_gw_req(_gw_headers(QMODEL, workers=2)))
        except Exception as e:
            err_a["e"] = e

    t_a = threading.Thread(target=run_a)
    t_a.start()
    time.sleep(0.25)
    # A 不得持 GPU 锁等待/加载，也不得打断 C/B
    assert not any(ev[0] == "load" and ev[1] in (5750, 5751)
                   for ev in gw.events)
    gw.release_event.set()
    for t in (t_c, t_b, t_a):
        t.join(10)
        assert not t.is_alive()
    assert not err_b and not err_a
    assert res["b"]["port"] in range(5760, 5768)
    assert out_a["r"]["ok"] is True
    assert gw.state[5750]["loaded"] and gw.state[5751]["loaded"]
    assert ag._SWITCH_OWNERS == {}
    seq = [ev for ev in gw.events if ev[0] in (
        "transcribe_end", "stop", "load")]
    # C 在途时不得停止 C / 加载 B 或 A
    c_end = next(i for i, ev in enumerate(gw.events)
                 if ev[0] == "transcribe_end" and ev[1] == SMODEL)
    first_stop = next(i for i, ev in enumerate(gw.events) if ev[0] == "stop")
    assert c_end < first_stop
    assert seq


def test_gateway_switch_timeout_and_admission_timeout_cleanup(
        gw, monkeypatch):
    monkeypatch.setattr(ag, "ASR_SWITCH_WAIT", 0.3)
    assert ag.load({"model": QMODEL},
                   request=_gw_req(_gw_headers(QMODEL, workers=2)))["ok"]
    with gw.lock:
        gw.state[5750]["active"] = 1
    with pytest.raises(ag.HTTPException) as ei:
        ag.load({"model": PMODEL},
                request=_gw_req(_gw_headers(PMODEL, workers=8)))
    assert ei.value.status_code == 503
    assert ag._SWITCH_OWNERS == {}
    assert ag._GPU_OWNERS == {}
    assert ag._ADMIT_QUEUE == [] and ag._ADMIT_WAITING == 0
    assert gw.state[5750]["loaded"] is True
    assert not any(ev[0] == "load" and ev[1] in range(5760, 5768)
                   for ev in gw.events)
    # 占位已取得但 prepare 失败：释放占位不泄漏，不加载新模型
    with gw.lock:
        gw.state[5750]["active"] = 0
    orig_prepare = ag._switch_prepare_unload_others
    monkeypatch.setattr(ag, "_switch_prepare_unload_others",
                        lambda *a, **k: False)
    with pytest.raises(ag.HTTPException) as ei2:
        ag.load({"model": PMODEL},
                request=_gw_req(_gw_headers(PMODEL, workers=8)))
    assert ei2.value.status_code == 503
    assert ag._SWITCH_OWNERS == {}
    assert gw.state[5750]["loaded"] is True
    monkeypatch.setattr(ag, "_switch_prepare_unload_others", orig_prepare)
    # 准入等待超时计数清理（同卡其它模型 active 阻塞）
    monkeypatch.setattr(ag, "ASR_SWITCH_WAIT", 8.0)
    sc_q = ag._normalize_group_scope(QMODEL, _gid([0]), [0], 2, 0)
    sc_p = ag._normalize_group_scope(PMODEL, _gid([0]), [0], 8, 0)
    started = threading.Event()
    release = threading.Event()

    def hold_q():
        with ag._admit_scope(sc_q, timeout_s=2):
            started.set()
            release.wait(3)

    t = threading.Thread(target=hold_q)
    t.start()
    assert started.wait(2)
    with pytest.raises(ag.queue_sched.QueueTimeout):
        with ag._admit_scope(sc_p, timeout_s=0.05):
            pass
    assert ag._ADMIT_WAITING == 0 and ag._ADMIT_QUEUE == []
    assert ag._group_metrics_snapshot(PMODEL, _gid([0]))["waiting"] == 0
    release.set()
    t.join(3)
    assert ag._GPU_OWNERS == {}
    assert ag._SWITCH_OWNERS == {}


def test_gateway_tracked_unhealthy_worker_is_busy_not_idle(gw, monkeypatch):
    assert ag.load({"model": QMODEL},
                   request=_gw_req(_gw_headers(QMODEL, workers=2)))["ok"]
    with ag._pool_lock:
        ag._procs[(QMODEL, 5750)] = _FakeProc(9101)
        ag._proc_gpus[(QMODEL, 5750)] = (0,)
    orig_health = ag._health

    def missing_health(port, model=None):
        if int(port) == 5750:
            return None
        return orig_health(port, model)

    monkeypatch.setattr(ag, "_health", missing_health)
    assert ag._workers_active_checked(
        QMODEL, [{"port": 5750, "gpus": [0]}]) is None
    monkeypatch.setattr(ag, "ASR_SWITCH_WAIT", 0.25)
    with pytest.raises(ag.HTTPException) as ei:
        ag.load({"model": PMODEL},
                request=_gw_req(_gw_headers(PMODEL, workers=8)))
    assert ei.value.status_code == 503
    assert gw.state[5750]["loaded"] is True
    assert not any(ev[0] == "stop" for ev in gw.events)
    assert not any(ev[0] == "load" and ev[1] in range(5760, 5768)
                   for ev in gw.events)
    assert ag._SWITCH_OWNERS == {}
    # /health 返回非 dict 同样按不确定忙处理
    monkeypatch.setattr(
        ag, "_health",
        lambda port, model=None: ("bad" if int(port) == 5750
                                  else orig_health(port, model)))
    assert ag._workers_active_checked(
        QMODEL, [{"port": 5750, "gpus": [0]}]) is None
    # 即使无跟踪进程，/health 探针非 dict 畸形也按不确定忙
    with ag._pool_lock:
        ag._procs.pop((QMODEL, 5750), None)
        ag._proc_gpus.pop((QMODEL, 5750), None)
    assert ag._workers_active_checked(
        QMODEL, [{"port": 5750, "gpus": [0]}]) is None


def test_gateway_switch_prepare_refuses_unconfirmed_worker_exit(gw, monkeypatch):
    assert ag.load({"model": QMODEL},
                   request=_gw_req(_gw_headers(QMODEL, workers=2)))["ok"]
    with ag._pool_lock:
        ag._procs[(QMODEL, 5750)] = _FakeProc(9201)
        ag._proc_gpus[(QMODEL, 5750)] = (0,)
    orig_health = ag._health
    monkeypatch.setattr(
        ag, "_health",
        lambda port, model=None: (None if int(port) == 5750
                                  else orig_health(port, model)))
    monkeypatch.setattr(ag, "_workers_active_checked", lambda m, ws: 0)
    monkeypatch.setattr(ag, "_stop_workers", lambda *a, **k: None)
    # 可见但健康未知/进程仍存活，停止未确认 -> 拒绝切换
    assert ag._switch_prepare_unload_others(PMODEL, {0}) is False


def test_gateway_admitted_active_reload_ignores_other_waiting_ticket(
        gw, monkeypatch):
    cfg = copy.deepcopy(GATEWAY_CFG)
    cfg["asr_models"][SMODEL] = {
        "gpus": [0], "workers": 1, "cards": 1, "workers_map": {"0": 1}}
    monkeypatch.setattr(ag, "_settings", lambda: copy.deepcopy(cfg))
    monkeypatch.setattr(ag, "ASR_SWITCH_WAIT", 0.8)
    sc_b = ag._normalize_group_scope(PMODEL, _gid([0]), [0], 8, 0)
    sc_c = ag._normalize_group_scope(SMODEL, _gid([0]), [0], 1, 0)
    c_granted = threading.Event()
    c_done = threading.Event()

    def wait_c():
        with ag._admit_scope(sc_c, timeout_s=3):
            c_granted.set()
        c_done.set()

    with ag._admit_scope(sc_b, timeout_s=2):
        # B 已准入 active=1（持有 GPU owner/metrics active）
        t_c = threading.Thread(target=wait_c)
        t_c.start()
        assert _wait_until(
            lambda: ag._group_metrics_snapshot(
                SMODEL, _gid([0]))["waiting"] == 1)
        res = {}

        def ensure_b():
            res["ok"] = ag._ensure(PMODEL, scope=sc_b)

        t_b = threading.Thread(target=ensure_b)
        t_b.start()
        t_b.join(4)
        assert not t_b.is_alive()
        # 已准入 B 重载忽略 C waiting，不被互卡 600s
        assert res.get("ok") is True
        assert gw.state.get(5760, {}).get("loaded") is True
        assert not c_granted.is_set()
    assert _wait_until(lambda: c_done.is_set(), 4.0)
    t_c.join(3)
    assert c_done.is_set()
    assert ag._SWITCH_OWNERS == {}


def test_gateway_concurrent_load_and_transcribe_two_models_no_deadlock(
        gw, monkeypatch):
    monkeypatch.setattr(ag, "ASR_SWITCH_WAIT", 4.0)
    sc_q = ag._normalize_group_scope(QMODEL, _gid([0]), [0], 2, 0)
    sc_p = ag._normalize_group_scope(PMODEL, _gid([0]), [0], 8, 0)
    barrier = threading.Barrier(2, timeout=3)
    results = {}
    errors = {}

    def run(name, model, scope, headers):
        try:
            barrier.wait()
            # 模拟 BFF：先按组 load 再转写
            ag.load({"model": model}, request=_gw_req(headers))
            results[name] = ag._do_transcribe(
                _Upload(), model, "auto", "", "json", scope=scope)
        except Exception as e:
            errors[name] = e

    t1 = threading.Thread(
        target=run, args=("q", QMODEL, sc_q,
                          _gw_headers(QMODEL, workers=2)))
    t2 = threading.Thread(
        target=run, args=("p", PMODEL, sc_p,
                          _gw_headers(PMODEL, workers=8)))
    t1.start(); t2.start()
    t1.join(8); t2.join(8)
    assert not t1.is_alive() and not t2.is_alive()
    assert not errors
    assert results["q"]["port"] in (5750, 5751)
    assert results["p"]["port"] in range(5760, 5768)
    assert ag._SWITCH_OWNERS == {}
    assert ag._GPU_OWNERS == {}
    assert ag._ADMIT_QUEUE == [] and ag._ADMIT_WAITING == 0


def test_gateway_unload_tts_same_gid_two_models_unloads_all(monkeypatch):
    calls = []
    state = {"groups": [
        {"model": "m1", "group_id": "grp-a", "gpus": [0], "workers": 1,
         "loaded": True, "active": 0, "queue": 0, "actual_gpus": [0],
         "mem_budget_mb": 0},
        {"model": "m2", "group_id": "grp-a", "gpus": [0], "workers": 1,
         "loaded": True, "active": 0, "queue": 0, "actual_gpus": [0],
         "mem_budget_mb": 0},
    ], "models": {
        "m1": {"workers": [{"port": 1, "gpus": [0], "alive": True}]},
        "m2": {"workers": [{"port": 2, "gpus": [0], "alive": True}]},
    }}

    def fake_get(url, **kw):
        if url.endswith("/api/queue"):
            return _GResp(200, {"ok": True, "groups": copy.deepcopy(
                state["groups"])})
        if url.endswith("/api/models"):
            return _GResp(200, {"ok": True, "models": copy.deepcopy(
                state["models"])})
        raise AssertionError(url)

    def fake_post(url, **kw):
        payload = kw.get("json") or {}
        calls.append((payload, kw.get("headers") or {}))
        if url.endswith("/api/unload"):
            for g in state["groups"]:
                if g["model"] == payload.get("model") and \
                        g["group_id"] == payload.get("group_id"):
                    g["loaded"] = False
        return _GResp(200, {"ok": True})

    monkeypatch.setattr(ag.requests, "get", fake_get)
    monkeypatch.setattr(ag.requests, "post", fake_post)
    assert ag._unload_tts([0]) is True
    assert len(calls) == 2
    assert {p.get("model") for p, _h in calls} == {"m1", "m2"}
    for payload, headers in calls:
        assert payload["group_id"] == "grp-a" and payload["gpus"] == [0]
        assert headers["X-Aster-Model"] == payload["model"]
        assert headers["X-Aster-Group-Id"] == "grp-a"
    # 有一条模型未卸载/仍占用目标卡：fail-closed
    state["groups"][1]["loaded"] = True
    state["models"]["m2"]["workers"][0]["alive"] = True
    monkeypatch.setattr(
        ag.requests, "post",
        lambda url, **kw: (calls.append((kw.get("json") or {}, kw.get("headers") or {})),
                           _GResp(200, {"ok": True}))[1])
    assert ag._unload_tts([0]) is False
