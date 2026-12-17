"""Task 11 终审 FC1：/api/compare 与 /v1/design/async 结果注册共享对象。"""
import base64
import copy
import hashlib
import json
import os
import tempfile
import time
from unittest import mock

import re
import pytest
from itsdangerous import TimestampSigner

import app as imagehub
from fastapi.testclient import TestClient

SESSION_COOKIE = "imagehub_session"
PG_ENV = ("IMAGEHUB_PG_HOST", "IMAGEHUB_PG_PORT", "IMAGEHUB_PG_USER",
          "IMAGEHUB_PG_PASSWORD", "IMAGEHUB_PG_DB", "IMAGEHUB_PG_SCHEMA",
          "IMAGEHUB_PG_DSN")


def _session_cookie(user):
    data = base64.b64encode(json.dumps({"user": user}).encode("utf-8"))
    return TimestampSigner(str(imagehub.SESSION_SECRET)).sign(data).decode()


class _Resp:
    def __init__(self, body=b"", status=200, headers=None):
        self.status = status
        self._buf = body
        self.headers = headers or {"Content-Type": "application/json"}

    def read(self, n=-1):
        if not self._buf:
            return b""
        if n is None or n < 0 or n >= len(self._buf):
            out, self._buf = self._buf, b""
            return out
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Opener:
    def __init__(self):
        self.jobs = {}
        self.images = {}

    def open(self, req, timeout=None):
        url = req.full_url
        if "/api/internal/objects/IMG/job/" in url:
            lid = imagehub.unquote(url.rsplit("/", 1)[-1].split("?")[0])
            if lid not in self.jobs:
                raise imagehub.urllib.error.HTTPError(url, 404, "nf", {}, None)
            return _Resp(json.dumps(self.jobs[lid]).encode())
        if "/api/internal/objects/IMG/image/" in url:
            name = imagehub.unquote(url.rsplit("/", 1)[-1].split("?")[0])
            if name not in self.images:
                raise imagehub.urllib.error.HTTPError(url, 404, "nf", {}, None)
            return _Resp(self.images[name], 200, {"Content-Type": "image/png"})
        if "/api/internal/objects/IMG/thumbnail/" in url:
            name = imagehub.unquote(url.rsplit("/", 1)[-1].split("?")[0])
            if name not in self.images:
                raise imagehub.urllib.error.HTTPError(url, 404, "nf", {}, None)
            return _Resp(self.images[name], 200, {"Content-Type": "image/jpeg"})
        raise imagehub.urllib.error.HTTPError(url, 404, "nf", {}, None)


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
    monkeypatch.setattr(imagehub, "APP_ROLE", "center")
    imagehub._ensure_schema()
    real_db = imagehub.db
    monkeypatch.setattr(imagehub, "db",
                        lambda readonly=False: _CompatConn(real_db(readonly=readonly)))
    yield monkeypatch


def _make_center_node(monkeypatch, opener, sid="srv-70", token="tok-70"):
    srv = {
        "id": sid, "label": sid, "address": "192.168.0.70",
        "agent_port": 5578, "enabled": True, "drain": False,
        "agent_token_hash": imagehub._agent_hash(token),
        "reserved_gpus": [], "gpus_cached": [0],
        "managed_gpus_cached": [0], "gpus_cached_at": time.time(),
        "domains": {"IMG": {"enabled": True, "models": {
            "qwen": {"enabled": True, "gpus": [0], "workers": 1,
                     "cards": 1, "concurrency": 1}}}},
    }
    imagehub._settings["servers"].append(srv)
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", opener)
    monkeypatch.setattr(imagehub, "_fwd_tokens", lambda: {sid: token})
    monkeypatch.setattr(imagehub, "_agent_plain_tokens", lambda: {sid: token})
    return srv


def test_center_legacy_register_and_queries_user_admin(env, tmp_path):
    opener = _Opener()
    _make_center_node(env, opener)
    client = TestClient(imagehub.app)
    # 认证：无/错令牌 401；错域/错 kind 400
    body = {"domain": "IMG", "owner": "user:1", "objects": [
        {"kind": "job", "local_id": "cmpjob1",
         "local_path": "/api/jobs/cmpjob1", "status": "running"}]}
    assert client.post("/api/cluster/objects/register-legacy",
                       json=body).status_code == 401
    hdr = {"X-Agent-Token": "tok-70"}
    bad = dict(body, domain="TTS")
    assert client.post("/api/cluster/objects/register-legacy", json=bad,
                       headers=hdr).status_code == 400
    # 无中心 grant 拒绝，禁止节点自报任意 owner
    assert client.post("/api/cluster/objects/register-legacy", json=body,
                       headers=hdr).status_code == 401
    grant = imagehub._cluster_legacy_grant_issue("srv-70", "IMG", "user:1")
    assert grant
    bad2 = {"domain": "IMG", "owner": "user:1", "grant": grant,
            "objects": [{"kind": "video", "local_id": "x"}]}
    assert client.post("/api/cluster/objects/register-legacy", json=bad2,
                       headers=hdr).status_code == 400
    # 注册 job + image + thumbnail（必须携带 grant）
    objs = [
        {"kind": "job", "local_id": "cmpjob1",
         "local_path": "/api/jobs/cmpjob1", "status": "done"},
        {"kind": "image", "local_id": "cmp1.png",
         "local_path": "/image/cmp1.png", "status": "done"},
        {"kind": "thumbnail", "local_id": "cmp1.png",
         "local_path": "/thumb/cmp1.png", "status": "done"},
    ]
    # owner 不匹配/错误 grant 拒绝
    assert client.post(
        "/api/cluster/objects/register-legacy",
        json={"domain": "IMG", "owner": "user:2", "objects": objs,
              "grant": grant}, headers=hdr).status_code == 403
    assert client.post(
        "/api/cluster/objects/register-legacy",
        json={"domain": "IMG", "objects": objs, "grant": "bad-grant-token"},
        headers=hdr).status_code == 403
    r = client.post("/api/cluster/objects/register-legacy",
                    json={"domain": "IMG", "owner": "user:1",
                          "objects": objs, "grant": grant}, headers=hdr)
    assert r.status_code == 200, r.text
    entries = r.json()["objects"]
    assert [e["kind"] for e in entries] == ["job", "image", "thumbnail"]
    # 数据库 owner/server 正确
    conn = imagehub.db()
    try:
        rows = conn.execute(
            "SELECT kind,server_id,owner FROM cluster_objects "
            "WHERE domain='IMG' AND local_id IN ('cmpjob1','cmp1.png')"
        ).fetchall()
    finally:
        conn.close()
    assert len(rows) == 3
    for _k, sid, owner in rows:
        assert sid == "srv-70"
        assert owner == "user:1"
    # 节点回源数据
    opener.jobs["cmpjob1"] = {
        "id": "cmpjob1", "prompt": "p", "models": ["qwen"],
        "created": 100.0, "status": "done",
        "results": [{"model": "qwen", "status": "ok",
                     "image": "cmp1.png", "duration": 1.0}]}
    opener.images["cmp1.png"] = b"PNGDATA"
    alice = {"Cookie": f"{SESSION_COOKIE}=" + _session_cookie(
        {"id": "1", "username": "alice", "is_admin": False})}
    bob = {"Cookie": f"{SESSION_COOKIE}=" + _session_cookie(
        {"id": "2", "username": "bob", "is_admin": False})}
    admin = {"Cookie": f"{SESSION_COOKIE}=" + _session_cookie(
        {"id": "9", "username": "root", "is_admin": True})}
    for hdr_u in (alice, admin):
        rr = client.get("/api/jobs/cmpjob1", headers=hdr_u)
        assert rr.status_code == 200, rr.text
        assert rr.json()["local_id"] == "cmpjob1"
        assert rr.json()["prompt"] == "p"
        rr = client.get("/api/history", headers=hdr_u)
        assert rr.status_code == 200, rr.text
        assert any(x.get("local_id") == "cmpjob1" for x in rr.json())
        rr = client.get("/image/cmp1.png", headers=hdr_u)
        assert rr.status_code == 200 and rr.content == b"PNGDATA"
        rr = client.get("/thumb/cmp1.png", headers=hdr_u)
        assert rr.status_code == 200 and rr.content == b"PNGDATA"
    # 普通用户 bob 不可见/不可读
    assert client.get("/api/jobs/cmpjob1", headers=bob).status_code == 404
    assert client.get("/api/history", headers=bob).json() == []
    assert client.get("/image/cmp1.png", headers=bob).status_code in (403, 404)


def test_node_compare_registers_job_image_thumbnail(env, monkeypatch):
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    calls = []

    def fake_center(path, body, timeout=15):
        calls.append((path, copy.deepcopy(body)))
        if path == "/api/cluster/objects/register-legacy":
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

    monkeypatch.setattr(imagehub, "_center_lease_post", fake_center)
    monkeypatch.setattr(imagehub, "_req_api_identity",
                        lambda request, apikey=None: ("user:1", False))
    monkeypatch.setattr(imagehub, "_model_enabled", lambda k: True)
    monkeypatch.setattr(imagehub, "_model_ready", lambda k: True)
    monkeypatch.setattr(imagehub, "_prewarm_thumbs", lambda *a, **k: None)
    monkeypatch.setattr(imagehub, "run_model",
                        lambda mk, *a, **k: {"model": mk, "status": "ok",
                                             "image": "cmpnew.png",
                                             "duration": 1.0})
    imagehub._jobs.clear()
    from starlette.requests import Request
    scope = {"type": "http", "method": "POST", "path": "/api/compare",
             "raw_path": b"/api/compare", "query_string": b"",
             "headers": [(b"x-aster-legacy-grant", b"grant-tok")],
             "client": ("1.1.1.1", 1),
             "server": ("127.0.0.1", 5569), "session": {}}
    req = Request(scope, lambda: None)
    from app import CompareReq
    out = imagehub.api_compare(
        CompareReq(prompt="p", models=["qwen"]), req)
    jid = out["job_id"]
    # 等后台 run_job 完成
    deadline = time.time() + 5
    while time.time() < deadline:
        if (any(p == "/api/cluster/objects/report" for p, _b in calls)
                and any(p == "/api/cluster/objects/register-legacy/revoke"
                        for p, _b in calls)):
            break
        time.sleep(0.02)
    reg_bodies = [b for p, b in calls
                  if p == "/api/cluster/objects/register-legacy"]
    assert len(reg_bodies) >= 2, calls
    first = reg_bodies[0]
    assert first["domain"] == "IMG" and first["owner"] == "user:1"
    assert first["grant"] == "grant-tok"
    assert first["objects"][0]["kind"] == "job"
    assert first["objects"][0]["local_id"] == jid
    kinds = set()
    for b in reg_bodies[1:]:
        for o in b["objects"]:
            kinds.add((o["kind"], o["local_id"]))
    assert ("image", "cmpnew.png") in kinds
    assert ("thumbnail", "cmpnew.png") in kinds
    assert any(p == "/api/cluster/objects/report" for p, _b in calls)
    assert any(p == "/api/cluster/objects/register-legacy/revoke"
               for p, _b in calls)
    assert imagehub._legacy_job_grant_get(jid) == ""
    # 本地 jobs 表有记录，api_job 可查
    conn = imagehub.db()
    row = conn.execute("SELECT owner FROM jobs WHERE id=?", (jid,)).fetchone()
    conn.close()
    assert row and row[0] == "user:1"


def test_node_design_async_registers_job_image_thumbnail(env, monkeypatch):
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    calls = []

    def fake_center(path, body, timeout=15):
        calls.append((path, copy.deepcopy(body)))
        if path == "/api/cluster/objects/register-legacy":
            return {"ok": True, "objects": [
                {"kind": o["kind"], "local_id": o["local_id"],
                 "object_id": "obj_" + hashlib.md5(
                     f"{o['kind']}:{o['local_id']}".encode()).hexdigest(),
                 "url": "/x"} for o in body["objects"]]}
        if path == "/api/cluster/objects/report":
            return {"ok": True, "objects": []}
        if path == "/api/cluster/objects/register-legacy/renew":
            return {"ok": True, "expires_at": time.time() + 1800,
                    "not_after": time.time() + 86400}
        if path == "/api/cluster/objects/register-legacy/revoke":
            return {"ok": True, "revoked": True}
        raise AssertionError(path)

    monkeypatch.setattr(imagehub, "_center_lease_post", fake_center)
    monkeypatch.setattr(imagehub, "_api_authed", lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_request_identity",
                        lambda request, apikey=None: "user:1")
    monkeypatch.setattr(imagehub, "_design_generate",
                        lambda *a, **k: ("async1.png", 1.0))
    monkeypatch.setattr(imagehub, "_prewarm_thumbs", lambda *a, **k: None)
    real_thread = imagehub.threading.Thread
    monkeypatch.setattr(imagehub.threading, "Thread",
                        lambda **kw: mock.Mock(start=lambda: None))
    from starlette.requests import Request
    scope = {"type": "http", "method": "POST", "path": "/v1/design/async",
             "raw_path": b"/v1/design/async", "query_string": b"",
             "headers": [(b"x-aster-legacy-grant", b"grant-tok")],
             "client": ("1.1.1.1", 1),
             "server": ("127.0.0.1", 5569), "session": {}}
    req = Request(scope, lambda: None)
    from app import AsyncReq
    imagehub._dq["queue"].clear()
    imagehub._dq["running"] = False
    out = imagehub.api_design_async(
        AsyncReq(prompt="p", control_image="x"), req)
    jid = out["job_id"]
    assert len(calls) == 1
    assert calls[0][0] == "/api/cluster/objects/register-legacy"
    assert calls[0][1]["objects"][0]["kind"] == "job"
    assert calls[0][1]["objects"][0]["local_id"] == jid
    assert calls[0][1]["owner"] == "user:1"
    assert calls[0][1]["grant"] == "grant-tok"
    # 恢复真实 Thread 后手动跑 worker 一次
    monkeypatch.setattr(imagehub.threading, "Thread", real_thread)
    imagehub._dq_worker()
    reg_bodies = [b for p, b in calls
                  if p == "/api/cluster/objects/register-legacy"]
    assert len(reg_bodies) == 2
    kinds = {(o["kind"], o["local_id"]) for o in reg_bodies[1]["objects"]}
    assert ("image", "async1.png") in kinds
    assert ("thumbnail", "async1.png") in kinds
    assert any(p == "/api/cluster/objects/report" for p, _b in calls)
    assert any(p == "/api/cluster/objects/register-legacy/revoke"
               for p, _b in calls)
    assert imagehub._legacy_job_grant_get(jid) == ""


def test_design_async_queue_full_leaves_no_job_or_object(env, monkeypatch):
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    calls = []
    monkeypatch.setattr(imagehub, "_node_objects_register_legacy",
                        lambda *a, **k: calls.append((a, k)) or {})
    monkeypatch.setattr(imagehub, "_api_authed", lambda *a, **k: True)
    monkeypatch.setattr(imagehub, "_request_identity",
                        lambda request, apikey=None: "user:1")
    monkeypatch.setattr(imagehub, "_queue_limit", lambda: 1)
    imagehub._dq["queue"].clear()
    imagehub._dq["running"] = False
    imagehub._dq["reserved"] = 0
    imagehub._dq["queue"].append(("busy", {}, None))
    from starlette.requests import Request
    scope = {"type": "http", "method": "POST", "path": "/v1/design/async",
             "raw_path": b"/v1/design/async", "query_string": b"",
             "headers": [(b"x-aster-legacy-grant", b"grant-tok")],
             "client": ("1.1.1.1", 1),
             "server": ("127.0.0.1", 5569), "session": {}}
    req = Request(scope, lambda: None)
    from app import AsyncReq
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub.api_design_async(
            AsyncReq(prompt="p", control_image="x"), req)
    assert ei.value.status_code == 429
    assert calls == []
    assert imagehub._dq.get("reserved", 0) == 0
    conn = imagehub.db()
    try:
        n = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    finally:
        conn.close()
    assert n == 0
    imagehub._dq["queue"].clear()
    imagehub._dq["running"] = False


def test_center_direct_single_issues_fresh_grant_not_client_header(
        env, monkeypatch):
    import asyncio
    from starlette.requests import Request
    monkeypatch.setattr(imagehub, "APP_ROLE", "center")
    monkeypatch.setattr(imagehub, "_forward_principal",
                        lambda request, state=None: ("user:1", False))
    monkeypatch.setattr(imagehub, "_forward_single_domain_server",
                        lambda dom: "srv-70")
    issued = []
    monkeypatch.setattr(
        imagehub, "_cluster_legacy_grant_issue",
        lambda sid, dom, owner: (issued.append((sid, dom, owner))
                                 or "center-grant-xyz"))
    monkeypatch.setattr(
        imagehub, "_forward_target_base",
        lambda sid, port: ("http://192.168.0.70:5578/agent/proxy/5569", "tok"))
    scope = {"type": "http", "method": "POST", "path": "/api/compare",
             "raw_path": b"/api/compare", "query_string": b"",
             "headers": [(b"x-aster-legacy-grant", b"client-forged")],
             "client": ("1.1.1.1", 1), "server": ("127.0.0.1", 5569),
             "session": {}}
    req = Request(scope, lambda: None)
    plan = asyncio.run(imagehub._forward_build_plan(
        req, "/api/compare", "POST", None, {},
        request_id="req-1", attempt_id="att-1"))
    assert plan["mode"] == "forward"
    assert issued == [("srv-70", "IMG", "user:1")]
    assert plan["trusted_headers"]["X-Aster-Legacy-Grant"] == \
        "center-grant-xyz"
