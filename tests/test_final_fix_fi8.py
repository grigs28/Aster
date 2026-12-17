"""Task 11 FI8：共享 DB 下 TTS history 按节点 server_id 隔离（列表/删除/清空/下载）。"""
import copy
import io
import os
import tempfile
import time
import zipfile

import pytest
from fastapi.testclient import TestClient

import app as imagehub


class _NodeEnv:
    def __init__(self, monkeypatch):
        self.m = monkeypatch
        self.tmp = tempfile.TemporaryDirectory(prefix="fi8-tts-hist-")
        self.old = {
            "DB_PATH": imagehub.DB_PATH,
            "schema": imagehub._schema_ready,
            "role": imagehub.APP_ROLE,
            "cfg": copy.deepcopy(imagehub._CLUSTER_CFG),
            "tts_out": imagehub.TTS_OUT_DIR,
            "objkey": imagehub._CLUSTER_OBJECTS_SCHEMA_KEY,
        }
        self.m.setattr(imagehub, "_schema_ready", False)
        self.m.setattr(imagehub, "_CLUSTER_OBJECTS_SCHEMA_KEY", None)
        imagehub.DB_PATH = os.path.join(self.tmp.name, "imagehub.db")
        imagehub.APP_ROLE = "node"
        self.dir_a = os.path.join(self.tmp.name, "out-a")
        self.dir_b = os.path.join(self.tmp.name, "out-b")
        os.makedirs(self.dir_a, exist_ok=True)
        os.makedirs(self.dir_b, exist_ok=True)
        imagehub._ensure_schema()
        self.m.setattr(imagehub, "_tts_authed", lambda *a, **k: True)
        self.m.setattr(imagehub, "_req_api_identity",
                        lambda request, apikey=None: ("user:1", False))
        self.client = TestClient(imagehub.app)

    def use_node(self, sid, out_dir):
        imagehub._CLUSTER_CFG["server_id"] = sid
        imagehub.TTS_OUT_DIR = out_dir

    def insert_row(self, jid, file_name, server_id, owner="user:1",
                   created=None):
        conn = imagehub.db()
        try:
            conn.execute(
                "INSERT INTO tts_audio(id,created,variant,text,language,"
                "speaker,instruct,file,duration,elapsed,size,status,model,"
                "grp,voice,owner,server_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,"
                "?,?,?,?,?)",
                (jid, created or time.time(), "custom", "hi", "Chinese",
                 "Vivian", "", file_name, 0.1, 0.1, 10, "ok", "qwen3-tts",
                 "g", "V", owner, server_id))
            conn.commit()
        finally:
            conn.close()

    def write_wav(self, out_dir, name):
        with open(os.path.join(out_dir, name), "wb") as f:
            f.write(b"RIFF" + name.encode())

    def close(self):
        imagehub.DB_PATH = self.old["DB_PATH"]
        imagehub._schema_ready = self.old["schema"]
        imagehub.APP_ROLE = self.old["role"]
        imagehub._CLUSTER_CFG.clear()
        imagehub._CLUSTER_CFG.update(self.old["cfg"])
        imagehub.TTS_OUT_DIR = self.old["tts_out"]
        imagehub._CLUSTER_OBJECTS_SCHEMA_KEY = self.old["objkey"]
        self.tmp.cleanup()


@pytest.fixture
def node_env(monkeypatch):
    env = _NodeEnv(monkeypatch)
    yield env
    env.close()


def _setup_two_nodes(env):
    # A 两条；B 一条；legacy 无 server_id 各一条（文件分别位于 A/B）
    env.use_node("srv-a", env.dir_a)
    for arc in ("a1.wav", "a2.wav"):
        env.write_wav(env.dir_a, arc)
    env.insert_row("a1", "a1.wav", "srv-a", created=10)
    env.insert_row("a2", "a2.wav", "srv-a", created=20)
    env.write_wav(env.dir_a, "legacy-a.wav")
    env.insert_row("la", "legacy-a.wav", None, created=30)
    env.use_node("srv-b", env.dir_b)
    env.write_wav(env.dir_b, "b1.wav")
    env.insert_row("b1", "b1.wav", "srv-b", created=40)
    env.write_wav(env.dir_b, "legacy-b.wav")
    env.insert_row("lb", "legacy-b.wav", "", created=50)


def test_fi8_history_list_and_index_scoped_per_node(node_env):
    _setup_two_nodes(node_env)
    conn = imagehub.db(readonly=True)
    try:
        idx = {r[1] for r in conn.execute("PRAGMA index_list(tts_audio)")}
    finally:
        conn.close()
    assert "idx_tts_audio_server_owner" in idx
    # 回填前、server_id 未知：只允许 null/'' 且本机文件存在的旧行（有界扫描）
    node_env.use_node("", node_env.dir_a)
    d = node_env.client.get("/api/tts/history?limit=50").json()
    assert {x["id"] for x in d["rows"]} == {"la"}
    # 节点 A 仅见 A 行 + 本机文件 legacy-a（不见 B 行/legacy-b）
    node_env.use_node("srv-a", node_env.dir_a)
    r = node_env.client.get("/api/tts/history?limit=50")
    assert r.status_code == 200, r.text
    d = r.json()
    assert {x["id"] for x in d["rows"]} == {"a1", "a2", "la"}
    assert d["total"] == 3
    assert all(x["server_id"] == "srv-a" for x in d["rows"])
    # 节点 B 仅见 B 行 + legacy-b
    node_env.use_node("srv-b", node_env.dir_b)
    r = node_env.client.get("/api/tts/history?limit=50")
    d = r.json()
    assert {x["id"] for x in d["rows"]} == {"b1", "lb"}
    assert d["total"] == 2
    assert all(x["server_id"] == "srv-b" for x in d["rows"])
    # 已回填后旧行均已归属各自节点；未知 server_id 节点不再看到其它节点行
    node_env.use_node("", node_env.dir_a)
    d = node_env.client.get("/api/tts/history?limit=50").json()
    assert {x["id"] for x in d["rows"]} == set()
    conn = imagehub.db(readonly=True)
    try:
        sids = dict(conn.execute(
            "SELECT id,server_id FROM tts_audio WHERE id IN ('la','lb')"))
    finally:
        conn.close()
    assert sids == {"la": "srv-a", "lb": "srv-b"}


def test_fi8_delete_and_batch_delete_do_not_cross_node(node_env):
    _setup_two_nodes(node_env)
    # 节点 A 删 B 行 -> 404，B 元数据与文件仍在
    node_env.use_node("srv-a", node_env.dir_a)
    assert node_env.client.delete("/api/tts/history/b1").status_code == 404
    assert os.path.isfile(os.path.join(node_env.dir_b, "b1.wav"))
    # 节点 A 删 legacy-b（文件在 B）-> 404，不删共享元数据
    assert node_env.client.delete("/api/tts/history/lb").status_code == 404
    # 节点 B 删自己行成功并删文件
    node_env.use_node("srv-b", node_env.dir_b)
    r = node_env.client.delete("/api/tts/history/b1")
    assert r.status_code == 200, r.text
    assert not os.path.exists(os.path.join(node_env.dir_b, "b1.wav"))
    # batch-delete 跨节点只删本节点归属
    node_env.use_node("srv-a", node_env.dir_a)
    r = node_env.client.post("/api/tts/history/batch-delete",
                             json={"ids": ["a1", "lb", "b1"]})
    assert r.status_code == 200 and r.json()["deleted"] == 1
    conn = imagehub.db(readonly=True)
    try:
        ids = {r[0] for r in conn.execute("SELECT id FROM tts_audio")}
    finally:
        conn.close()
    assert "a1" not in ids and "lb" in ids
    assert not os.path.exists(os.path.join(node_env.dir_a, "a1.wav"))
    # 未知 server_id 节点：非空 server_id 行拒绝删除
    node_env.use_node("", node_env.dir_a)
    assert node_env.client.delete("/api/tts/history/a2").status_code == 404


def test_fi8_clear_only_removes_local_rows_and_files(node_env):
    _setup_two_nodes(node_env)
    node_env.m.setattr(imagehub, "_require_admin", lambda r: None)
    node_env.use_node("srv-a", node_env.dir_a)
    r = node_env.client.post("/api/tts/history/clear")
    assert r.status_code == 200, r.text
    assert r.json()["deleted"] == 3
    conn = imagehub.db(readonly=True)
    try:
        ids = {r[0] for r in conn.execute("SELECT id FROM tts_audio")}
    finally:
        conn.close()
    # B 的行与文件不受影响
    assert ids == {"b1", "lb"}
    assert os.path.isfile(os.path.join(node_env.dir_b, "b1.wav"))
    assert os.path.isfile(os.path.join(node_env.dir_b, "legacy-b.wav"))
    assert not os.path.exists(os.path.join(node_env.dir_a, "a1.wav"))
    assert not os.path.exists(os.path.join(node_env.dir_a, "legacy-a.wav"))
    # B 清空自身
    node_env.use_node("srv-b", node_env.dir_b)
    r = node_env.client.post("/api/tts/history/clear")
    assert r.status_code == 200 and r.json()["deleted"] == 2
    conn = imagehub.db(readonly=True)
    try:
        assert conn.execute("SELECT COUNT(*) FROM tts_audio").fetchone()[0] == 0
    finally:
        conn.close()
    assert not os.path.exists(os.path.join(node_env.dir_b, "b1.wav"))


def test_fi8_batch_download_scoped_and_center_preserves_server_id(
        node_env):
    _setup_two_nodes(node_env)
    # 节点 A 请求 B 的 id 与 legacy-b：无本机归属 -> 404
    node_env.use_node("srv-a", node_env.dir_a)
    assert node_env.client.post(
        "/api/tts/history/batch-download",
        json={"ids": ["b1"]}).status_code == 404
    assert node_env.client.post(
        "/api/tts/history/batch-download",
        json={"ids": ["lb"]}).status_code == 404
    # 本机 legacy-a 可下载
    r = node_env.client.post("/api/tts/history/batch-download",
                             json={"ids": ["la"]})
    assert r.status_code == 200, r.text
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert any(name.endswith("_la.wav") or "la" in name
               for name in z.namelist())

    # 中心 fanout 合并保留节点返回的真实 server_id（不再统一覆盖为查询 sid）
    import asyncio
    from starlette.requests import Request
    from app import _forward_build_data_list_response
    imagehub.APP_ROLE = "center"
    node_env.m.setattr(imagehub, "_forward_live_domain_servers",
                       lambda dom, require_capability=False: [
                           ("srv-a", {}), ("srv-b", {})])
    node_env.m.setattr(imagehub, "_cluster_objects_call",
                       lambda fn, write=False: [])
    calls = {"n": 0}

    async def fake_fanout(request, domain, url_path, method="GET",
                          timeout=4.0, query=None, require_capability=True,
                          servers=None):
        calls["n"] += 1
        rows_a = [{"id": "a1", "created": 10, "file": "a1.wav",
                   "local_id": "a1", "server_id": "srv-a"}]
        rows_b = [{"id": "b1", "created": 40, "file": "b1.wav",
                   "local_id": "b1", "server_id": "srv-b"}]
        return [
            ("srv-a", (200, [], __import__("json").dumps(
                {"rows": rows_a, "total": 1}).encode())),
            ("srv-b", (200, [], __import__("json").dumps(
                {"rows": rows_b, "total": 1}).encode())),
        ]

    node_env.m.setattr(imagehub, "_forward_fanout_http", fake_fanout)
    scope = {"type": "http", "method": "GET", "path": "/api/tts/history",
             "raw_path": b"/api/tts/history", "query_string": b"",
             "headers": [], "client": ("1.1.1.1", 1),
             "server": ("127.0.0.1", 5569), "session": {}}
    req = Request(scope, lambda: None)

    class _RespObj:
        def __init__(self):
            self.headers = {}
            self.status_code = 200
            self.body = b""

    resp = asyncio.run(_forward_build_data_list_response(
        req, "/api/tts/history", {"domain": "TTS", "mode": "data_list"},
        "user:1", False))
    body = resp.body.decode("utf-8")
    assert '"server_id": "srv-a"' in body or '"server_id":"srv-a"' in body
    assert '"server_id": "srv-b"' in body or '"server_id":"srv-b"' in body


def test_fi8_security_delete_where_normalizes_non_node_ids(node_env):
    from unittest import mock
    with mock.patch.object(imagehub, "APP_ROLE", "center"):
        where, params = imagehub._tts_history_delete_where(
            [("jid1", "f.wav", "srv-a")], None, True, None)
        assert "id IN (?)" in where and params == ["jid1"]
        assert imagehub._tts_history_delete_where([], None, True, None) == (
            None, None)


def test_fi8_security_legacy_scan_cap_fails_closed(node_env, monkeypatch):
    _setup_two_nodes(node_env)
    node_env.use_node("", node_env.dir_a)
    monkeypatch.setattr(imagehub, "_TTS_HISTORY_LEGACY_SCAN_CAP", 1)
    r = node_env.client.get("/api/tts/history?limit=50")
    assert r.status_code == 503
