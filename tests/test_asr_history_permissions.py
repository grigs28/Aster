"""Task9 组2：同步转写无需 job 映射；ASR 历史 owner/server 权限隔离。"""

import contextlib
import copy
import hashlib
import json
import os
import tempfile
import time
import urllib.request
from unittest import mock

import pytest

TMP = tempfile.mkdtemp(prefix="imagehub-asr-history-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import app as imagehub  # noqa: E402
import placement  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def _hash(key):
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _owner(key):
    return "key:" + _hash(key)


def _make_key(conn, key, name, role="user"):
    conn.execute(
        "INSERT INTO api_keys(name,key_hash,role,enabled,created) "
        "VALUES(?,?,?,?,?)", (name, _hash(key), role, 1, time.time()))


def _seed_row(conn, rid, owner, server_id, created, text="t"):
    conn.execute(
        "INSERT INTO asr_results(id,created,model,language,text,chars,"
        "duration,elapsed,rtf,owner,server_id) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (rid, created, "qwen3-asr-1.7b", "auto", text, len(text),
         1.0, 0.5, 0.5, owner, server_id))


@pytest.fixture(autouse=True)
def env(monkeypatch):
    old_role = imagehub.APP_ROLE
    old_node_token = imagehub.NODE_TOKEN
    old_cfg = copy.deepcopy(getattr(imagehub, "_CLUSTER_CFG", {}))
    old_settings = copy.deepcopy(imagehub._settings)
    old_groups = copy.deepcopy(getattr(imagehub, "_ASR_GROUPS", {}))
    old_threads = dict(getattr(imagehub, "_ASR_GROUP_THREADS", {}) or {})
    old_stop = dict(getattr(imagehub, "_ASR_GROUP_STOP", {}) or {})
    imagehub.APP_ROLE = "node"
    imagehub.NODE_TOKEN = ""
    if hasattr(imagehub, "_CLUSTER_CFG"):
        imagehub._CLUSTER_CFG["server_id"] = "srv-a"
    if hasattr(imagehub, "_ASR_GROUPS"):
        with imagehub._ASR_GROUPS_LOCK:
            imagehub._ASR_GROUPS.clear()
            imagehub._ASR_GROUP_THREADS.clear()
            imagehub._ASR_GROUP_STOP.clear()
    monkeypatch.setattr(imagehub, "_asr_group_start_renewer",
                        lambda entry=None: None, raising=False)
    monkeypatch.setattr(imagehub, "_asr_group_start_release_retry",
                        lambda entry=None: None, raising=False)
    monkeypatch.setattr(imagehub, "_cluster_cfg_cache_save",
                        lambda *a, **k: None)

    key_u1 = "ak-u1-" + os.urandom(6).hex()
    key_u2 = "ak-u2-" + os.urandom(6).hex()
    key_admin = "ak-adm-" + os.urandom(6).hex()
    created_ids = []
    conn = imagehub.db()
    try:
        _make_key(conn, key_u1, "u1")
        _make_key(conn, key_u2, "u2")
        _make_key(conn, key_admin, "admin", "admin")
        conn.commit()
    finally:
        conn.close()
    yield {
        "u1": key_u1, "u2": key_u2, "admin": key_admin,
        "u1_owner": _owner(key_u1), "u2_owner": _owner(key_u2),
        "ids": created_ids,
    }
    conn = imagehub.db()
    try:
        for rid in created_ids:
            conn.execute("DELETE FROM asr_results WHERE id=?", (rid,))
        for k in (key_u1, key_u2, key_admin):
            conn.execute("DELETE FROM api_keys WHERE key_hash=?", (_hash(k),))
        conn.commit()
    finally:
        conn.close()
    imagehub.APP_ROLE = old_role
    imagehub.NODE_TOKEN = old_node_token
    if hasattr(imagehub, "_CLUSTER_CFG"):
        imagehub._CLUSTER_CFG.clear()
        imagehub._CLUSTER_CFG.update(old_cfg)
    imagehub._settings.clear()
    imagehub._settings.update(old_settings)
    if hasattr(imagehub, "_ASR_GROUPS"):
        with imagehub._ASR_GROUPS_LOCK:
            imagehub._ASR_GROUPS.clear()
            imagehub._ASR_GROUPS.update(old_groups)
            imagehub._ASR_GROUP_THREADS.clear()
            imagehub._ASR_GROUP_THREADS.update(old_threads)
            imagehub._ASR_GROUP_STOP.clear()
            imagehub._ASR_GROUP_STOP.update(old_stop)


def _seed(env, rows):
    """rows: [(id, owner, server_id, created)]"""
    conn = imagehub.db()
    try:
        for rid, owner, sid, created in rows:
            _seed_row(conn, rid, owner, sid, created)
            env["ids"].append(rid)
        conn.commit()
    finally:
        conn.close()


def _auth(key):
    return {"Authorization": "Bearer " + key}


def _db_ids():
    conn = imagehub.db(readonly=True)
    try:
        return {r[0] for r in conn.execute("SELECT id FROM asr_results")}
    finally:
        conn.close()


def test_history_list_owner_and_no_owner_isolation(env):
    u1 = env["u1_owner"]
    u2 = env["u2_owner"]
    _seed(env, [
        ("h-u1-a", u1, "srv-a", 100.0),
        ("h-u1-b", u1, "srv-b", 200.0),
        ("h-u2-a", u2, "srv-a", 300.0),
        ("h-legacy-owner", u1, None, 50.0),
        ("h-noowner", None, "srv-a", 400.0),
        ("h-emptyowner", "", "srv-a", 410.0),
    ])
    c = TestClient(imagehub.app)
    # 节点角色：列表也按本节点 server_id（含旧空 server_id）定位 + owner 过滤
    r = c.get("/api/asr/history?limit=50", headers=_auth(env["u1"]))
    assert r.status_code == 200, r.text
    assert r.headers.get("cache-control") == "private, no-store"
    body = r.json()
    ids = [row["id"] for row in body["rows"]]
    assert ids == ["h-u1-a", "h-legacy-owner"]
    assert body["total"] == 2
    assert all("server_id" in row for row in body["rows"])
    by_id = {row["id"]: row for row in body["rows"]}
    assert by_id["h-u1-a"]["server_id"] == "srv-a"
    assert by_id["h-legacy-owner"]["server_id"] is None
    # 普通用户按 server_id 只收窄自己的记录，不扩大权限；跨节点行节点侧不可见
    r = c.get("/api/asr/history?server_id=srv-b", headers=_auth(env["u1"]))
    assert r.status_code == 200
    assert r.json()["rows"] == [] and r.json()["total"] == 0
    r = c.get("/api/asr/history?server_id=srv-a", headers=_auth(env["u1"]))
    assert [x["id"] for x in r.json()["rows"]] == ["h-u1-a"]
    r = c.get("/api/asr/history?server_id=bad/id",
              headers=_auth(env["u1"]))
    assert r.status_code == 400
    # 节点管理员：只见本节点 + 旧空 server_id 行（含无 owner 旧行）
    r = c.get("/api/asr/history?limit=50", headers=_auth(env["admin"]))
    assert r.status_code == 200
    assert r.json()["total"] == 5
    assert {x["id"] for x in r.json()["rows"]} == {
        "h-u1-a", "h-u2-a", "h-legacy-owner", "h-noowner", "h-emptyowner"}

    # 中心角色（共享元数据聚合）：按 owner 过滤全局并稳定排序，管理员看全局
    imagehub.APP_ROLE = "center"
    r = c.get("/api/asr/history?limit=50", headers=_auth(env["u1"]))
    assert r.status_code == 200
    assert [x["id"] for x in r.json()["rows"]] == [
        "h-u1-b", "h-u1-a", "h-legacy-owner"]
    r = c.get("/api/asr/history?limit=50", headers=_auth(env["admin"]))
    assert r.status_code == 200
    assert r.json()["total"] == 6
    assert {x["id"] for x in r.json()["rows"]} == {
        "h-u1-a", "h-u1-b", "h-u2-a", "h-legacy-owner",
        "h-noowner", "h-emptyowner"}
    imagehub.APP_ROLE = "node"

    # 匿名/无效凭据 401；GET 不再接受 query apikey
    assert c.get("/api/asr/history").status_code == 401
    assert c.get("/api/asr/history?apikey=" + env["u1"]).status_code == 401
    assert c.get("/api/asr/history",
                 headers=_auth("bad-key")).status_code == 401


def test_history_stable_order_and_pagination_with_ties(env):
    u1 = env["u1_owner"]
    u2 = env["u2_owner"]
    rows = [
        ("h-tie-a", u1, "srv-a", 100.0),
        ("h-tie-b", u1, "srv-a", 100.0),
        ("h-tie-c", u1, "srv-b", 100.0),
        ("h-mid", u1, "srv-b", 150.0),
        ("h-old", u1, "srv-a", 50.0),
        ("h-other", u2, "srv-a", 150.0),
    ]
    _seed(env, rows)
    imagehub.APP_ROLE = "center"
    c = TestClient(imagehub.app)
    full = c.get("/api/asr/history?limit=50",
                 headers=_auth(env["u1"])).json()["rows"]
    assert [x["id"] for x in full] == [
        "h-mid", "h-tie-c", "h-tie-b", "h-tie-a", "h-old"]
    pages = []
    for off in (0, 2, 4):
        r = c.get(f"/api/asr/history?limit=2&offset={off}",
                  headers=_auth(env["u1"]))
        assert r.status_code == 200
        assert r.json()["total"] == 5
        pages.extend(r.json()["rows"])
    assert [x["id"] for x in pages] == [x["id"] for x in full]
    # 越界页为空但 total 不变
    r = c.get("/api/asr/history?limit=2&offset=10",
              headers=_auth(env["u1"]))
    assert r.status_code == 200
    assert r.json()["rows"] == [] and r.json()["total"] == 5


def test_history_batch_delete_owner_server_and_legacy_rules(env):
    u1 = env["u1_owner"]
    u2 = env["u2_owner"]
    _seed(env, [
        ("h-d-u1-a", u1, "srv-a", 100.0),
        ("h-d-u1-legacy", u1, None, 90.0),
        ("h-d-u1-b", u1, "srv-b", 110.0),
        ("h-d-u2-a", u2, "srv-a", 120.0),
        ("h-d-noowner", None, "srv-a", 130.0),
    ])
    c = TestClient(imagehub.app)
    # 匿名 401
    assert c.post("/api/asr/history/batch-delete",
                  json={"ids": ["h-d-u1-a"]}).status_code == 401
    # 普通用户 u1：只删自己的且属于本节点 server_id（空 server_id 旧行视为本机旧记录）
    r = c.post("/api/asr/history/batch-delete",
               headers=_auth(env["u1"]),
               json={"ids": ["h-d-u1-a", "h-d-u1-legacy", "h-d-u1-b",
                             "h-d-u2-a", "h-d-noowner", "missing"],
                     "apikey": env["u1"]})
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "deleted": 2}
    remaining = _db_ids()
    assert "h-d-u1-a" not in remaining and "h-d-u1-legacy" not in remaining
    assert {"h-d-u1-b", "h-d-u2-a", "h-d-noowner"} <= remaining
    # u2 记录未被 u1 影响，u2 仍只见自己的
    u2_rows = c.get("/api/asr/history?limit=50",
                    headers=_auth(env["u2"])).json()["rows"]
    assert [x["id"] for x in u2_rows] == ["h-d-u2-a"]
    # body apikey 身份一致：不带 Authorization 也用 body key 归属；无效 body key 401
    r = c.post("/api/asr/history/batch-delete",
               json={"ids": ["h-d-u2-a"], "apikey": env["u1"]})
    assert r.status_code == 200 and r.json()["deleted"] == 0
    r = c.post("/api/asr/history/batch-delete",
               json={"ids": ["h-d-u1-b"], "apikey": "bad-key"})
    assert r.status_code == 401
    # 管理员可删他人/无 owner 行，但仍按本节点 server 定位，不跨节点盲删
    r = c.post("/api/asr/history/batch-delete",
               headers=_auth(env["admin"]),
               json={"ids": ["h-d-u2-a", "h-d-noowner", "h-d-u1-b"]})
    assert r.status_code == 200 and r.json() == {"ok": True, "deleted": 2}
    remaining = _db_ids()
    assert "h-d-u1-b" in remaining
    assert "h-d-u2-a" not in remaining and "h-d-noowner" not in remaining
    # 管理员操作不改变 owner 隔离：u1 节点视角只见本节点行（srv-b 行仍留在 DB）
    u1_left = c.get("/api/asr/history?limit=50",
                    headers=_auth(env["u1"])).json()["rows"]
    assert u1_left == []
    assert "h-d-u1-b" in _db_ids()
    # 切到 srv-b 的身份后管理员才能删 srv-b 行
    imagehub._CLUSTER_CFG["server_id"] = "srv-b"
    r = c.post("/api/asr/history/batch-delete",
               headers=_auth(env["admin"]),
               json={"ids": ["h-d-u1-b"]})
    assert r.status_code == 200 and r.json()["deleted"] == 1


def test_history_clear_admin_only_and_server_scoped(env):
    u1 = env["u1_owner"]
    u2 = env["u2_owner"]
    _seed(env, [
        ("h-c-u1-a", u1, "srv-a", 100.0),
        ("h-c-u2-a", u2, "srv-a", 110.0),
        ("h-c-legacy", u1, None, 120.0),
        ("h-c-u1-b", u1, "srv-b", 130.0),
        ("h-c-noowner", None, "srv-a", 140.0),
    ])
    c = TestClient(imagehub.app)
    assert c.post("/api/asr/history/clear",
                  headers=_auth(env["u1"])).status_code == 403
    assert c.post("/api/asr/history/clear",
                  headers=_auth(env["u2"])).status_code == 403
    r = c.post("/api/asr/history/clear", headers=_auth(env["admin"]))
    assert r.status_code == 200, r.text
    # srv-a 行 + legacy 空 server_id 清空；srv-b 行保留
    assert r.json() == {"ok": True, "deleted": 4}
    assert _db_ids() == {"h-c-u1-b"}
    imagehub._CLUSTER_CFG["server_id"] = "srv-b"
    r = c.post("/api/asr/history/clear", headers=_auth(env["admin"]))
    assert r.status_code == 200 and r.json()["deleted"] == 1
    assert _db_ids() == set()


def test_sync_transcription_no_job_mapping_and_history_origin(monkeypatch, env):
    model = "qwen3-asr-1.7b"
    asr_models = dict(imagehub._settings.get("asr_models") or {})
    asr_models[model] = {"enabled": True, "gpus": [0], "workers": 1,
                         "cards": 1, "workers_map": {"0": 1}}
    monkeypatch.setitem(imagehub._settings, "asr_models", asr_models)
    local_domains = dict(imagehub._settings.get("local_domains") or {})
    local_domains["ASR"] = True
    monkeypatch.setitem(imagehub._settings, "local_domains", local_domains)
    monkeypatch.setitem(imagehub._settings, "api_store",
                        {"image": True, "video": True, "voice": True,
                         "asr": True})
    calls = []

    def center(path, payload, timeout=30):
        calls.append((path, copy.deepcopy(payload)))
        if path.endswith("/acquire"):
            raise AssertionError("must not acquire(default)")
        if path.endswith("/adopt"):
            return {
                "ok": True, "lease_id": "lease-hist", "epoch": 3,
                "server_id": "srv-asr", "domain": "ASR", "model": model,
                "group_id": placement.make_group_id("ASR", model, [0]),
                "gpus": [0], "workers": 1, "mem_budget_mb": 0,
                "expires_at": time.time() + 1800,
            }
        if path.endswith("/release") or path.endswith("/renew"):
            return {"ok": True}
        raise AssertionError("unexpected center call: " + path)

    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    monkeypatch.setattr(imagehub, "_tts_authed", lambda *a, **k: True)

    @contextlib.contextmanager
    def fake_session(timeout=900, gpus=None):
        yield

    monkeypatch.setattr(imagehub, "_asr_resource_session", fake_session)

    class _Resp:
        headers = mock.Mock()

        def __init__(self):
            self.headers.get_content_type = lambda: "application/json"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            return b'{"text":"unique-sync-text"}'

    monkeypatch.setattr(imagehub.urllib.request, "urlopen",
                        lambda req, timeout=None: _Resp())
    # 不调用中心对象注册/任务映射
    monkeypatch.setattr(
        imagehub, "_node_objects_register",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("sync ASR response must not register job mapping")))
    hdr = {
        "X-Aster-Placement-Id": "plc_sync",
        "X-Aster-Request-Id": "req-sync",
        "X-Aster-Attempt-Id": "att-sync",
        "X-Aster-Model": model,
        "X-Aster-Group-Id": placement.make_group_id("ASR", model, [0]),
        "X-Aster-Gpus": json.dumps([0]),
        "X-Aster-Workers": "1",
        "X-Aster-Mem-Budget-Mb": "0",
    }
    c = TestClient(imagehub.app)
    r = c.post("/v1/audio/transcriptions", headers={**hdr,
                **_auth(env["u1"])},
               data={"model": model, "language": "auto",
                     "response_format": "json"},
               files={"file": ("a.wav", b"RIFF", "audio/wav")})
    assert r.status_code == 200, r.text
    assert r.json() == {"text": "unique-sync-text"}
    assert "job" not in r.json() and "object_id" not in r.json()
    assert [p for p, _ in calls] == ["/api/cluster/lease/adopt"]
    conn = imagehub.db(readonly=True)
    try:
        row = conn.execute(
            "SELECT owner,server_id,text FROM asr_results "
            "WHERE text='unique-sync-text' ORDER BY created DESC"
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    assert row[0] == env["u1_owner"]
    assert row[1] == "srv-asr"
    assert row[2] == "unique-sync-text"
    # cleanup row written by this test
    conn = imagehub.db()
    try:
        conn.execute("DELETE FROM asr_results WHERE text='unique-sync-text'")
        conn.commit()
    finally:
        conn.close()
    assert imagehub._asr_group_snapshot("lease-hist") is not None


def test_history_unknown_node_server_fails_closed_to_legacy_rows_only(env):
    u1 = env["u1_owner"]
    u2 = env["u2_owner"]
    _seed(env, [
        ("h-u-a", u1, "srv-a", 100.0),
        ("h-u-b", u2, "srv-b", 110.0),
        ("h-u-legacy", u1, "", 120.0),
        ("h-u-legacy-other", u2, None, 130.0),
    ])
    imagehub._CLUSTER_CFG["server_id"] = ""
    c = TestClient(imagehub.app)
    # 节点身份未知：普通用户只能删自己的无来源旧行，不跨节点盲删已归属行
    r = c.post("/api/asr/history/batch-delete",
               headers=_auth(env["u1"]),
               json={"ids": ["h-u-a", "h-u-legacy", "h-u-legacy-other"]})
    assert r.status_code == 200 and r.json()["deleted"] == 1
    left = _db_ids()
    assert "h-u-a" in left and "h-u-b" in left
    assert "h-u-legacy-other" in left and "h-u-legacy" not in left
    # 管理员清空同样只清无来源旧行
    r = c.post("/api/asr/history/clear", headers=_auth(env["admin"]))
    assert r.status_code == 200 and r.json()["deleted"] == 1
    assert _db_ids() == {"h-u-a", "h-u-b"}
