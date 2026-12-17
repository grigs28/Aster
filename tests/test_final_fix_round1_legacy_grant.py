"""Task 11 终核 R1：legacy grant 有界续期/清理与节点续租联动。"""
import copy
import hashlib
import json
import os
import re
import threading
import time
from unittest import mock

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

import app as imagehub

PG_ENV = ("IMAGEHUB_PG_HOST", "IMAGEHUB_PG_PORT", "IMAGEHUB_PG_USER",
          "IMAGEHUB_PG_PASSWORD", "IMAGEHUB_PG_DB", "IMAGEHUB_PG_SCHEMA",
          "IMAGEHUB_PG_DSN")


class _CompatConn:
    """SQLite 测试用：把 openGauss 的 ON DUPLICATE KEY UPDATE 翻译为 ON CONFLICT。"""

    def __init__(self, conn):
        self._c = conn

    def execute(self, sql, params=()):
        sql2 = sql
        if "ON DUPLICATE KEY UPDATE" in sql2:
            sql2 = sql2.replace("ON DUPLICATE KEY UPDATE",
                                "ON CONFLICT(id) DO UPDATE SET")
            sql2 = re.sub(r"VALUES\(([A-Za-z0-9_]+)\)", r"excluded.\1", sql2)
        return self._c.execute(sql2, params)

    def __getattr__(self, name):
        return getattr(self._c, name)


@pytest.fixture
def env(tmp_path, monkeypatch):
    for k in PG_ENV:
        monkeypatch.delenv(k, raising=False)
    out_dir = str(tmp_path / "output")
    os.makedirs(out_dir, exist_ok=True)
    monkeypatch.setattr(imagehub, "DB_PATH", str(tmp_path / "imagehub.db"))
    monkeypatch.setattr(imagehub, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(imagehub, "_schema_ready", False)
    monkeypatch.setattr(imagehub, "_CLUSTER_OBJECTS_SCHEMA_KEY", None)
    monkeypatch.setattr(imagehub, "_settings", {
        "servers": [], "reserved_gpus": [], "local_domains": {},
        "img_models": {}, "tts_models": {}, "asr_models": {},
        "local_agent_token_hash": "",
    })
    monkeypatch.setattr(imagehub, "_jobs", copy.deepcopy(imagehub._jobs))
    monkeypatch.setattr(imagehub, "_LEGACY_JOB_GRANTS", {})
    monkeypatch.setattr(imagehub, "_LEGACY_JOB_GRANT_META", {})
    monkeypatch.setattr(imagehub, "_LEGACY_JOB_GRANT_RENEW_THREAD",
                        {"t": None})
    monkeypatch.setattr(imagehub, "_cluster_leases", {})
    monkeypatch.setattr(imagehub, "_cluster_lease_shapes", {})
    monkeypatch.setattr(imagehub, "_cluster_epoch", {})
    monkeypatch.setattr(imagehub, "_cluster_waiters", [])
    monkeypatch.setattr(imagehub, "_cluster_ready", False)
    monkeypatch.setattr(imagehub, "_placement_manager_instance", None)
    monkeypatch.setattr(imagehub, "_dq", {"queue": [], "running": False,
                                          "lock": threading.Lock()})
    monkeypatch.setattr(imagehub, "APP_ROLE", "center")
    imagehub._ensure_schema()
    real_db = imagehub.db
    monkeypatch.setattr(
        imagehub, "db",
        lambda readonly=False: _CompatConn(real_db(readonly=readonly)))
    yield monkeypatch
    # 先清理并唤醒续期线程，再让 monkeypatch 还原全局
    with imagehub._LEGACY_JOB_GRANTS_COND:
        imagehub._LEGACY_JOB_GRANTS.clear()
        imagehub._LEGACY_JOB_GRANT_META.clear()
        imagehub._LEGACY_JOB_GRANTS_COND.notify_all()
        t = imagehub._LEGACY_JOB_GRANT_RENEW_THREAD.get("t")
    if t is not None and t is not threading.current_thread() and \
            hasattr(t, "join"):
        try:
            t.join(timeout=1.0)
        except Exception:
            pass


def _add_server(env, sid="srv-70", token="tok-70"):
    srv = {
        "id": sid, "label": sid, "address": "192.168.0.70",
        "agent_port": 5578, "enabled": True, "drain": False,
        "agent_token_hash": imagehub._agent_hash(token),
        "reserved_gpus": [], "gpus_cached": [0],
        "managed_gpus_cached": [0], "gpus_cached_at": time.time(),
        "domains": {"IMG": {"enabled": True, "managed": True, "models": {
            "qwen": {"enabled": True, "gpus": [0], "workers": 1,
                     "cards": 1, "concurrency": 1}}}},
    }
    imagehub._settings["servers"].append(srv)
    return srv


def _grant_row(token):
    conn = imagehub.db()
    try:
        return conn.execute(
            "SELECT server_id,domain,owner,scope,expires_at,not_after "
            "FROM cluster_legacy_grants WHERE token_hash=?",
            (imagehub._cluster_legacy_grant_token_hash(token),)).fetchone()
    finally:
        conn.close()


def _set_grant_expiry(token, expires_at=None, not_after=None):
    sets = []
    vals = []
    if expires_at is not None:
        sets.append("expires_at=?")
        vals.append(float(expires_at))
    if not_after is not None:
        sets.append("not_after=?")
        vals.append(float(not_after))
    vals.append(imagehub._cluster_legacy_grant_token_hash(token))
    conn = imagehub.db()
    try:
        conn.execute(
            "UPDATE cluster_legacy_grants SET " + ", ".join(sets) +
            " WHERE token_hash=?", tuple(vals))
        conn.commit()
    finally:
        conn.close()


class _FakeCenter:
    def __init__(self, fail_non_job_register=False):
        self.calls = []
        self.fail_non_job_register = fail_non_job_register

    def __call__(self, path, body, timeout=15):
        self.calls.append((path, copy.deepcopy(body)))
        if path == "/api/cluster/objects/register-legacy":
            if self.fail_non_job_register and body.get("objects") and any(
                    o.get("kind") != "job" for o in body["objects"]):
                raise imagehub.urllib.error.HTTPError(
                    "https://center" + path, 403, "forbidden", {}, None)
            objs = []
            for o in body["objects"]:
                oid = "obj_" + hashlib.md5(
                    f"{o['kind']}:{o['local_id']}".encode()).hexdigest()
                objs.append({"kind": o["kind"], "local_id": o["local_id"],
                             "object_id": oid,
                             "url": f"/api/objects/{oid}/content"})
            return {"ok": True, "objects": objs}
        if path == "/api/cluster/objects/report":
            return {"ok": True, "objects": []}
        if path == "/api/cluster/objects/register-legacy/renew":
            return {"ok": True, "expires_at": time.time() + 1800,
                    "not_after": time.time() + 86400}
        if path == "/api/cluster/objects/register-legacy/revoke":
            return {"ok": True, "revoked": True}
        raise AssertionError(path)


def test_center_legacy_grant_renew_authz_bounds_and_no_resurrect(env):
    _add_server(env, "srv-70", "tok-70")
    _add_server(env, "srv-71", "tok-71")
    client = TestClient(imagehub.app)
    h70 = {"X-Agent-Token": "tok-70"}
    h71 = {"X-Agent-Token": "tok-71"}
    # 续期间隔必须严格小于 TTL/3，最大寿命有界且 >= TTL
    assert imagehub._CLUSTER_LEGACY_GRANT_RENEW_INTERVAL_S < \
        imagehub._CLUSTER_LEGACY_GRANT_TTL_S / 3.0
    assert imagehub._CLUSTER_LEGACY_GRANT_MAX_LIFETIME_S >= \
        imagehub._CLUSTER_LEGACY_GRANT_TTL_S

    grant = imagehub._cluster_legacy_grant_issue("srv-70", "IMG", "user:1")
    assert grant
    row = _grant_row(grant)
    assert row is not None and row[5] is not None and row[5] > row[4]
    now = time.time()
    _set_grant_expiry(grant, expires_at=now + 5)
    old_row = _grant_row(grant)
    # 缺令牌 / 他节点令牌 / 错 owner / 错域 / 错 scope / 错 token 均拒绝
    assert client.post("/api/cluster/objects/register-legacy/renew",
                       json={"grant": grant}).status_code == 401
    assert client.post("/api/cluster/objects/register-legacy/renew",
                       json={"grant": grant}, headers=h71).status_code == 403
    for bad_body in (
            {"grant": grant, "owner": "user:2"},
            {"grant": grant, "domain": "TTS"},
            {"grant": grant, "scope": "other"},
            {"grant": "bad-grant-token"},
    ):
        assert client.post("/api/cluster/objects/register-legacy/renew",
                           json=bad_body, headers=h70).status_code == 403
    # 合法续期：只延长到 now+TTL 且不超过 not_after
    r = client.post("/api/cluster/objects/register-legacy/renew",
                    headers=h70,
                    json={"grant": grant, "domain": "IMG",
                          "owner": "user:1", "scope": "img_results"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True
    new_row = _grant_row(grant)
    assert new_row[4] > old_row[4]
    assert new_row[4] <= new_row[5]
    assert body["expires_at"] <= body["not_after"]
    # 续期后注册 job 成功
    r = client.post(
        "/api/cluster/objects/register-legacy", headers=h70,
        json={"domain": "IMG", "owner": "user:1", "grant": grant,
              "objects": [{"kind": "job", "local_id": "longjob",
                           "local_path": "/api/jobs/longjob",
                           "status": "done"}]})
    assert r.status_code == 200, r.text

    # 绝对上限：续期不得越过 not_after
    grant2 = imagehub._cluster_legacy_grant_issue("srv-70", "IMG", "user:1")
    now = time.time()
    _set_grant_expiry(grant2, expires_at=now + 5, not_after=now + 30)
    r = client.post("/api/cluster/objects/register-legacy/renew",
                    json={"grant": grant2}, headers=h70)
    assert r.status_code == 200, r.text
    cap = r.json()["expires_at"]
    assert cap <= now + 31
    assert _grant_row(grant2)[4] <= _grant_row(grant2)[5]
    # not_after 到期后不可续期/注册，且行被清理不复活
    _set_grant_expiry(grant2, not_after=now - 1)
    assert client.post("/api/cluster/objects/register-legacy/renew",
                       json={"grant": grant2}, headers=h70).status_code == 403
    assert _grant_row(grant2) is None
    assert client.post(
        "/api/cluster/objects/register-legacy", headers=h70,
        json={"domain": "IMG", "owner": "user:1", "grant": grant2,
              "objects": [{"kind": "job", "local_id": "late",
                           "local_path": "/api/jobs/late"}]}).status_code == 403
    assert client.post("/api/cluster/objects/register-legacy/renew",
                       json={"grant": grant2}, headers=h70).status_code == 403

    # 过期 grant 不可复活（续期 403、注册 403、行删除）
    grant3 = imagehub._cluster_legacy_grant_issue("srv-70", "IMG", "user:1")
    _set_grant_expiry(grant3, expires_at=time.time() - 1)
    assert client.post("/api/cluster/objects/register-legacy/renew",
                       json={"grant": grant3}, headers=h70).status_code == 403
    assert _grant_row(grant3) is None
    assert client.post(
        "/api/cluster/objects/register-legacy", headers=h70,
        json={"domain": "IMG", "owner": "user:1", "grant": grant3,
              "objects": [{"kind": "job", "local_id": "expired",
                           "local_path": "/api/jobs/expired"}]}
    ).status_code == 403

    # 未续期过期 -> 403；过期前续期 -> 200 注册成功
    grant_a = imagehub._cluster_legacy_grant_issue("srv-70", "IMG", "user:1")
    _set_grant_expiry(grant_a, expires_at=time.time() - 1)
    assert client.post(
        "/api/cluster/objects/register-legacy", headers=h70,
        json={"domain": "IMG", "owner": "user:1", "grant": grant_a,
              "objects": [{"kind": "job", "local_id": "no-renew",
                           "local_path": "/api/jobs/no-renew"}]}
    ).status_code == 403
    grant_b = imagehub._cluster_legacy_grant_issue("srv-70", "IMG", "user:1")
    _set_grant_expiry(grant_b, expires_at=time.time() + 1)
    assert client.post("/api/cluster/objects/register-legacy/renew",
                       json={"grant": grant_b}, headers=h70).status_code == 200
    r = client.post(
        "/api/cluster/objects/register-legacy", headers=h70,
        json={"domain": "IMG", "owner": "user:1", "grant": grant_b,
              "objects": [
                  {"kind": "job", "local_id": "renewed",
                   "local_path": "/api/jobs/renewed", "status": "done"},
                  {"kind": "image", "local_id": "renewed.png",
                   "local_path": "/image/renewed.png", "status": "done"},
                  {"kind": "thumbnail", "local_id": "renewed.png",
                   "local_path": "/thumb/renewed.png", "status": "done"}]})
    assert r.status_code == 200, r.text

    # 终态清理：错 owner 拒绝且不删；正确撤销后注册 403
    grant4 = imagehub._cluster_legacy_grant_issue("srv-70", "IMG", "user:1")
    assert client.post("/api/cluster/objects/register-legacy/revoke",
                       json={"grant": grant4, "owner": "user:2"},
                       headers=h70).status_code == 403
    assert _grant_row(grant4) is not None
    r = client.post("/api/cluster/objects/register-legacy/revoke",
                    json={"grant": grant4, "domain": "IMG",
                          "owner": "user:1", "scope": "img_results"},
                    headers=h70)
    assert r.status_code == 200 and r.json().get("revoked") is True
    assert _grant_row(grant4) is None
    assert client.post(
        "/api/cluster/objects/register-legacy", headers=h70,
        json={"domain": "IMG", "owner": "user:1", "grant": grant4,
              "objects": [{"kind": "job", "local_id": "revoked",
                           "local_path": "/api/jobs/revoked"}]}
    ).status_code == 403
    assert client.post("/api/cluster/objects/register-legacy/revoke",
                       json={"grant": grant4}, headers=h70).status_code == 403


def _submit_compare_request(grant="grant-tok"):
    scope = {"type": "http", "method": "POST", "path": "/api/compare",
             "raw_path": b"/api/compare", "query_string": b"",
             "headers": [(b"x-aster-legacy-grant", grant.encode())],
             "client": ("1.1.1.1", 1),
             "server": ("127.0.0.1", 5569), "session": {}}
    return Request(scope, lambda: None)


def test_node_compare_periodic_renew_then_terminal_revoke(env, monkeypatch):
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    fake = _FakeCenter()
    monkeypatch.setattr(imagehub, "_center_lease_post", fake)
    monkeypatch.setattr(imagehub, "_req_api_identity",
                        lambda request, apikey=None: ("user:1", False))
    monkeypatch.setattr(imagehub, "_model_enabled", lambda k: True)
    monkeypatch.setattr(imagehub, "_model_ready", lambda k: True)
    monkeypatch.setattr(imagehub, "_prewarm_thumbs", lambda *a, **k: None)
    gate = threading.Event()
    started = threading.Event()

    def fake_run_model(mk, *a, **k):
        started.set()
        gate.wait(5)
        return {"model": mk, "status": "ok", "image": "longcmp.png",
                "duration": 1.0}

    monkeypatch.setattr(imagehub, "run_model", fake_run_model)
    monkeypatch.setattr(imagehub, "_CLUSTER_LEGACY_GRANT_RENEW_INTERVAL_S",
                        0.05)
    from app import CompareReq
    out = imagehub.api_compare(
        CompareReq(prompt="p", models=["qwen"]),
        _submit_compare_request("grant-tok"))
    jid = out["job_id"]
    assert started.wait(3)
    # 在途期间后台定时器续期（间隔 < TTL/3）
    deadline = time.time() + 3
    while time.time() < deadline:
        if any(p == "/api/cluster/objects/register-legacy/renew"
               for p, _b in fake.calls):
            break
        time.sleep(0.01)
    renews = [b for p, b in fake.calls
              if p == "/api/cluster/objects/register-legacy/renew"]
    assert renews, fake.calls
    assert renews[0]["grant"] == "grant-tok"
    assert renews[0]["owner"] == "user:1"
    assert renews[0]["domain"] == "IMG"
    assert renews[0]["scope"] == "img_results"
    assert imagehub._legacy_job_grant_get(jid) == "grant-tok"
    gate.set()
    deadline = time.time() + 5
    while time.time() < deadline:
        if (any(p == "/api/cluster/objects/register-legacy/revoke"
                for p, _b in fake.calls)
                and imagehub._legacy_job_grant_get(jid) == ""):
            break
        time.sleep(0.01)
    paths = [p for p, _b in fake.calls]
    assert "/api/cluster/objects/register-legacy/revoke" in paths
    assert paths.index("/api/cluster/objects/report") < \
        paths.index("/api/cluster/objects/register-legacy/revoke")
    reg = [b for p, b in fake.calls
           if p == "/api/cluster/objects/register-legacy"
           and any(o["kind"] == "image" for o in b["objects"])]
    assert reg and {o["kind"] for o in reg[0]["objects"]} == {
        "image", "thumbnail"}
    assert reg[0]["grant"] == "grant-tok"
    revoke = [b for p, b in fake.calls
              if p == "/api/cluster/objects/register-legacy/revoke"]
    assert revoke[0]["grant"] == "grant-tok"
    assert revoke[0]["owner"] == "user:1"
    assert imagehub._legacy_job_grant_get(jid) == ""


def test_node_design_async_queued_renew_then_terminal_revoke(env, monkeypatch):
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    fake = _FakeCenter()
    monkeypatch.setattr(imagehub, "_center_lease_post", fake)
    monkeypatch.setattr(imagehub, "_api_authed", lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_request_identity",
                        lambda request, apikey=None: "user:1")
    monkeypatch.setattr(imagehub, "_design_generate",
                        lambda *a, **k: ("longasync.png", 1.0))
    monkeypatch.setattr(imagehub, "_prewarm_thumbs", lambda *a, **k: None)
    # 提交阶段阻止启动 worker/续期线程，手动触发一次续期验证排队期间刷新
    monkeypatch.setattr(imagehub, "_legacy_grant_renew_start_locked",
                        lambda: None)
    real_thread = imagehub.threading.Thread
    monkeypatch.setattr(imagehub.threading, "Thread",
                        lambda **kw: mock.Mock(start=lambda: None))
    scope = {"type": "http", "method": "POST", "path": "/v1/design/async",
             "raw_path": b"/v1/design/async", "query_string": b"",
             "headers": [(b"x-aster-legacy-grant", b"grant-async")],
             "client": ("1.1.1.1", 1),
             "server": ("127.0.0.1", 5569), "session": {}}
    from app import AsyncReq
    out = imagehub.api_design_async(
        AsyncReq(prompt="p", control_image="x"), Request(scope, lambda: None))
    jid = out["job_id"]
    assert imagehub._legacy_job_grant_get(jid) == "grant-async"
    assert imagehub._legacy_grant_renew_once() == 1
    renews = [b for p, b in fake.calls
              if p == "/api/cluster/objects/register-legacy/renew"]
    assert renews and renews[0]["grant"] == "grant-async"
    assert renews[0]["domain"] == "IMG" and renews[0]["scope"] == "img_results"
    # worker 完成（终态）：注册结果并清理 grant
    monkeypatch.setattr(imagehub.threading, "Thread", real_thread)
    imagehub._dq_worker()
    reg = [b for p, b in fake.calls
           if p == "/api/cluster/objects/register-legacy"
           and any(o["kind"] == "image" for o in b["objects"])]
    assert reg and reg[0]["grant"] == "grant-async"
    paths = [p for p, _b in fake.calls]
    assert "/api/cluster/objects/report" in paths
    assert "/api/cluster/objects/register-legacy/revoke" in paths
    assert imagehub._legacy_job_grant_get(jid) == ""


def test_node_compare_register_403_still_reports_job_status(env, monkeypatch):
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    fake = _FakeCenter(fail_non_job_register=True)
    monkeypatch.setattr(imagehub, "_center_lease_post", fake)
    monkeypatch.setattr(imagehub, "_req_api_identity",
                        lambda request, apikey=None: ("user:1", False))
    monkeypatch.setattr(imagehub, "_model_enabled", lambda k: True)
    monkeypatch.setattr(imagehub, "_model_ready", lambda k: True)
    monkeypatch.setattr(imagehub, "_prewarm_thumbs", lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "run_model",
                        lambda mk, *a, **k: {"model": mk, "status": "ok",
                                             "image": "missing.png",
                                             "duration": 1.0})
    from app import CompareReq
    out = imagehub.api_compare(
        CompareReq(prompt="p", models=["qwen"]),
        _submit_compare_request("grant-expired"))
    jid = out["job_id"]
    deadline = time.time() + 5
    while time.time() < deadline:
        if (any(p == "/api/cluster/objects/register-legacy/revoke"
                for p, _b in fake.calls)
                and imagehub._legacy_job_grant_get(jid) == ""):
            break
        time.sleep(0.01)
    reports = [b for p, b in fake.calls if p == "/api/cluster/objects/report"]
    assert any(r.get("objects") and r["objects"][0].get("status") == "done"
               for r in reports), fake.calls
    paths = [p for p, _b in fake.calls]
    assert paths.index("/api/cluster/objects/report") < \
        paths.index("/api/cluster/objects/register-legacy/revoke")
    assert imagehub._legacy_job_grant_get(jid) == ""


def test_node_restart_clears_legacy_grant_registry_and_interrupts_jobs(
        env, monkeypatch):
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    conn = imagehub.db()
    try:
        conn.execute(
            "INSERT INTO jobs(id,prompt,models,created,results,status,owner) "
            "VALUES(?,?,?,?,?,?,?)",
            ("restart-job", "p", json.dumps(["qwen"]), time.time(), "[]",
             "running", "user:1"))
        conn.commit()
    finally:
        conn.close()
    monkeypatch.setattr(imagehub, "_schema_ready", False)
    imagehub._ensure_schema()
    conn = imagehub.db(readonly=True)
    try:
        st = conn.execute("SELECT status FROM jobs WHERE id=?",
                          ("restart-job",)).fetchone()[0]
    finally:
        conn.close()
    assert st == "interrupted"
    monkeypatch.setattr(imagehub, "_legacy_grant_renew_start_locked",
                        lambda: None)
    imagehub._legacy_job_grant_set("restart-job", "grant-restart",
                                   owner="user:1")
    imagehub._legacy_grants_node_startup()
    assert imagehub._LEGACY_JOB_GRANTS == {}
    assert imagehub._LEGACY_JOB_GRANT_META == {}


def test_node_lease_renew_refreshes_placement_and_object_grant(
        env, monkeypatch):
    _add_server(env, "srv-70", "tok-70")
    lid = "lease-renew-1"
    epoch = 2
    now = time.time()
    monkeypatch.setattr(imagehub, "_cluster_ready", True)
    monkeypatch.setattr(imagehub, "_cluster_leases", {
        lid: {"lease_id": lid, "server_id": "srv-70", "domain": "IMG",
              "gpus": {0}, "workers": 1, "mem_budget_mb": 0,
              "group_id": "grp-a", "epoch": epoch, "state": "active",
              "expires_at": now + 900, "created": now},
    })
    writes = []
    monkeypatch.setattr(imagehub, "_cluster_write_lease",
                        lambda l: writes.append(copy.deepcopy(l)))

    class _Mgr:
        def __init__(self):
            self._lock = threading.RLock()
            self.renewed = []
            self._placements = {
                "plc_renew": {
                    "placement_id": "plc_renew", "server_id": "srv-70",
                    "domain": "IMG", "owner": "user:1",
                    "lease_id": lid, "epoch": epoch, "group_id": "grp-a",
                    "gpus": [0], "workers": 1, "mem_budget_mb": 0,
                    "adopted": True, "state": "DOMAIN_OWNED",
                },
            }

        def renew_lease_placements(self, lease_id, ep, expires_at):
            self.renewed.append((lease_id, ep, expires_at))
            return 1

    mgr = _Mgr()
    monkeypatch.setattr(imagehub, "_placement_manager_instance", mgr)
    placement = dict(mgr._placements["plc_renew"])
    imagehub._cluster_object_grant_put("plc_renew", placement)
    conn = imagehub.db()
    try:
        imagehub._cluster_object_grant_ensure(conn)
        conn.execute(
            "UPDATE cluster_object_grants SET expires_at=? "
            "WHERE placement_id='plc_renew'", (now + 5,))
        conn.commit()
    finally:
        conn.close()
    client = TestClient(imagehub.app)
    r = client.post(
        "/api/cluster/lease/renew", headers={"X-Agent-Token": "tok-70"},
        json={"lease_id": lid, "epoch": epoch, "domain": "IMG",
              "ttl_s": 1200})
    assert r.status_code == 200, r.text
    assert writes and writes[-1]["expires_at"] > now + 1000
    assert len(mgr.renewed) == 1
    assert mgr.renewed[0][0] == lid and mgr.renewed[0][1] == epoch
    assert mgr.renewed[0][2] == pytest.approx(writes[-1]["expires_at"])
    conn = imagehub.db()
    try:
        exp = conn.execute(
            "SELECT expires_at FROM cluster_object_grants "
            "WHERE placement_id='plc_renew'").fetchone()[0]
    finally:
        conn.close()
    assert exp > now + 1000
