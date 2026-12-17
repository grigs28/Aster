"""Task10：中心 IMG 历史/对象 owner 过滤、旧数据回填与按 server_id 回源测试。"""
import base64
import copy
import json
import os
import tempfile
import time
import unittest
from unittest import mock

from itsdangerous import TimestampSigner

TMP = tempfile.mkdtemp(prefix="imagehub-history-center-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))

import app as imagehub  # noqa: E402
import placement  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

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


class _HistoryOpener:
    def __init__(self):
        self.requests = []
        self.jobs = {}
        self.images = {}
        self.fail_hosts = set()
        self.deletes = []

    def open(self, req, timeout=None):
        self.requests.append(req)
        url = req.full_url
        for host in self.fail_hosts:
            if host in url:
                raise RuntimeError("origin offline")
        if "/api/internal/objects/IMG/job/" in url:
            lid = url.rsplit("/", 1)[-1]
            lid = imagehub.unquote(lid)
            if lid not in self.jobs:
                raise imagehub.urllib.error.HTTPError(
                    url, 404, "not found", {}, None)
            return _Resp(json.dumps(self.jobs[lid]).encode())
        if "/api/internal/objects/IMG/image/" in url:
            name = imagehub.unquote(url.rsplit("/", 1)[-1].split("?")[0])
            if name not in self.images:
                raise imagehub.urllib.error.HTTPError(
                    url, 404, "not found", {}, None)
            return _Resp(self.images[name], 200,
                         {"Content-Type": "image/png"})
        if "/api/internal/objects/IMG/thumbnail/" in url:
            name = imagehub.unquote(url.rsplit("/", 1)[-1].split("?")[0])
            if name not in self.images:
                raise imagehub.urllib.error.HTTPError(
                    url, 404, "not found", {}, None)
            return _Resp(self.images[name], 200,
                         {"Content-Type": "image/jpeg"})
        if url.endswith("/api/internal/objects/delete"):
            body = json.loads((req.data or b"{}").decode("utf-8"))
            self.deletes.append(body)
            return _Resp(b'{"ok":true}')
        raise imagehub.urllib.error.HTTPError(url, 404, "not found", {}, None)


class _HistoryCenterBase(unittest.TestCase):
    def setUp(self):
        self._old = {
            "DB_PATH": imagehub.DB_PATH,
            "schema_ready": imagehub._schema_ready,
            "cluster_ready": imagehub._cluster_ready,
            "sweeper": imagehub._cluster_sweeper,
            "settings": copy.deepcopy(imagehub._settings),
            "role": imagehub.APP_ROLE,
            "out": imagehub.OUTPUT_DIR,
            "obj_schema_key": imagehub._CLUSTER_OBJECTS_SCHEMA_KEY,
            "pg": {k: os.environ.get(k) for k in PG_ENV},
        }
        self._old_backfill = set(
            getattr(imagehub, "_LEGACY_HISTORY_BACKFILL_DONE", set()))
        self._old_backfill_fail = copy.deepcopy(
            getattr(imagehub, "_LEGACY_HISTORY_BACKFILL_FAIL_UNTIL", {}))
        for k in PG_ENV:
            os.environ.pop(k, None)
        self._tmpdir = tempfile.TemporaryDirectory(prefix="hist-center-case-")
        imagehub.DB_PATH = os.path.join(self._tmpdir.name, "imagehub.db")
        imagehub.OUTPUT_DIR = os.path.join(self._tmpdir.name, "output")
        os.makedirs(imagehub.OUTPUT_DIR, exist_ok=True)
        imagehub._schema_ready = False
        imagehub._CLUSTER_OBJECTS_SCHEMA_KEY = None
        imagehub._LEGACY_HISTORY_BACKFILL_DONE.clear()
        imagehub._LEGACY_HISTORY_BACKFILL_FAIL_UNTIL.clear()
        imagehub._LEGACY_HISTORY_BACKFILL_FAIL_UNTIL.update(
            {"retry_s": 60.0, "by_key": {}})
        imagehub._settings.clear()
        imagehub._settings.update({
            "servers": [], "reserved_gpus": [], "local_domains": {},
            "img_models": {}, "tts_models": {}, "asr_models": {},
            "local_agent_token_hash": "",
        })
        imagehub.APP_ROLE = "center"
        imagehub._ensure_schema()
        self.opener = _HistoryOpener()
        self.tokens = {}
        self.patches = [
            mock.patch.object(imagehub, "_AGENT_OPENER", self.opener),
            mock.patch.object(imagehub, "_fwd_tokens",
                              side_effect=lambda: dict(self.tokens)),
            mock.patch.object(imagehub, "_agent_plain_tokens",
                              side_effect=lambda: dict(self.tokens)),
        ]
        for p in self.patches:
            p.start()
        self.client = TestClient(imagehub.app)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        imagehub._LEGACY_HISTORY_BACKFILL_DONE.clear()
        imagehub._LEGACY_HISTORY_BACKFILL_DONE.update(self._old_backfill)
        imagehub._LEGACY_HISTORY_BACKFILL_FAIL_UNTIL.clear()
        imagehub._LEGACY_HISTORY_BACKFILL_FAIL_UNTIL.update(
            self._old_backfill_fail)
        imagehub.APP_ROLE = self._old["role"]
        imagehub.DB_PATH = self._old["DB_PATH"]
        imagehub.OUTPUT_DIR = self._old["out"]
        imagehub._schema_ready = self._old["schema_ready"]
        imagehub._cluster_ready = self._old["cluster_ready"]
        imagehub._cluster_sweeper = self._old["sweeper"]
        imagehub._CLUSTER_OBJECTS_SCHEMA_KEY = self._old["obj_schema_key"]
        imagehub._settings.clear()
        imagehub._settings.update(self._old["settings"])
        for k, v in self._old["pg"].items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmpdir.cleanup()

    def _server(self, sid, address, token, img_enabled=True):
        srv = {
            "id": sid, "label": sid, "address": address, "agent_port": 5578,
            "enabled": True, "drain": False,
            "agent_token_hash": imagehub._agent_hash(token),
            "reserved_gpus": [], "gpus_cached": [0],
            "managed_gpus_cached": [0], "gpus_cached_at": time.time(),
            "domains": {"IMG": {
                "enabled": bool(img_enabled),
                "models": {"qwen": {"enabled": bool(img_enabled),
                                    "gpus": [0], "workers": 1,
                                    "cards": 1, "concurrency": 1}}
                if img_enabled else {}}},
        }
        self.tokens[sid] = token
        imagehub._settings["servers"].append(srv)
        return srv

    def _insert_object(self, obj_id, *, server_id, domain="IMG", kind="job",
                       local_id, local_path=None, owner="user:1",
                       status="done", created_at=100.0):
        if local_path is None:
            if kind == "job":
                local_path = f"/api/jobs/{local_id}"
            elif kind == "image":
                local_path = f"/image/{local_id}"
            elif kind == "thumbnail":
                local_path = f"/thumb/{local_id}"
            else:
                local_path = f"/{kind}/{local_id}"
        conn = imagehub.db()
        try:
            imagehub._cluster_objects_ensure_schema(conn)
            conn.execute(
                "INSERT INTO cluster_objects(object_id,server_id,domain,kind,"
                "local_id,local_path,owner,status,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (obj_id, server_id, domain, kind, local_id, local_path,
                 owner, status, float(created_at), float(created_at)))
            conn.commit()
        finally:
            conn.close()
        return obj_id

    def _insert_legacy_job(self, jid, *, prompt="legacy", image="old.png",
                           created=50.0, status="done"):
        conn = imagehub.db()
        try:
            conn.execute(
                "INSERT INTO jobs(id,prompt,models,created,results,status) "
                "VALUES(?,?,?,?,?,?)",
                (jid, prompt, json.dumps(["qwen"]), float(created),
                 json.dumps([{"model": "qwen", "status": "ok",
                              "image": image, "duration": 1.0,
                              "size": "64x64", "seed": 1}]), status))
            conn.commit()
        finally:
            conn.close()

    def _h(self, user=None):
        user = user or {"id": "1", "username": "alice", "is_admin": False}
        return {"Cookie": f"{SESSION_COOKIE}={_session_cookie(user)}"}

    def _admin(self):
        return self._h({"id": "9", "username": "root", "is_admin": True})

    def _bob(self):
        return self._h({"id": "2", "username": "bob", "is_admin": False})

    def _job_json(self, jid, prompt, created, image):
        return {
            "id": jid, "prompt": prompt, "models": ["qwen"],
            "created": created, "status": "done",
            "results": [{"model": "qwen", "status": "ok",
                         "image": image, "duration": 1.0,
                         "size": "64x64", "seed": 1}],
        }


class HistoryCenterTests(_HistoryCenterBase):
    def test_legacy_history_backfill_visible_admin_only_and_origin_routed(self):
        self._server("srv-70", "192.168.0.70", "tok-70", img_enabled=True)
        self._insert_legacy_job("legacy-job-1", prompt="old prompt",
                                image="old.png", created=50.0)
        self.opener.jobs["legacy-job-1"] = self._job_json(
            "legacy-job-1", "old prompt", 50.0, "old.png")
        self.opener.images["old.png"] = b"OLD-PNG"
        # 管理员首次访问触发回填并看到旧历史（旧行保留在 jobs 表）
        r = self.client.get("/api/history", headers=self._admin())
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(len(d), 1, d)
        item = d[0]
        self.assertEqual(item["prompt"], "old prompt")
        self.assertEqual(item["server_id"], "srv-70")
        self.assertEqual(item["id"], item["object_id"])
        self.assertTrue(item["id"].startswith("obj_"))
        self.assertEqual(item["images"][0]["image"], "old.png")
        self.assertEqual(r.headers.get("x-total-count"), "1")
        origin_urls = [x.full_url for x in self.opener.requests]
        self.assertTrue(any(
            "192.168.0.70:5578/agent/proxy/5569/api/internal/objects/IMG/job/"
            "legacy-job-1" in u for u in origin_urls), origin_urls)
        # 普通用户看不到旧无 owner 行
        r_user = self.client.get("/api/history", headers=self._h())
        self.assertEqual(r_user.status_code, 200, r_user.text)
        self.assertEqual(r_user.json(), [])
        self.assertEqual(r_user.headers.get("x-total-count"), "0")
        r_job = self.client.get("/api/jobs/legacy-job-1", headers=self._h())
        self.assertIn(r_job.status_code, (403, 404), r_job.text)
        r_img = self.client.get("/image/old.png", headers=self._h())
        self.assertIn(r_img.status_code, (403, 404), r_img.text)
        # 管理员可按旧 local id 读取；图片/缩略图按对象 server_id 回源
        r_ajobs = self.client.get("/api/jobs/legacy-job-1", headers=self._admin())
        self.assertEqual(r_ajobs.status_code, 200, r_ajobs.text)
        self.assertEqual(r_ajobs.json()["prompt"], "old prompt")
        r_aimg = self.client.get("/image/old.png", headers=self._admin())
        self.assertEqual(r_aimg.status_code, 200, r_aimg.text)
        self.assertEqual(r_aimg.content, b"OLD-PNG")
        r_thumb = self.client.get("/thumb/old.png?w=160",
                                  headers=self._admin())
        self.assertEqual(r_thumb.status_code, 200, r_thumb.text)
        # 旧 jobs 表行未被删除
        conn = imagehub.db()
        try:
            self.assertIsNotNone(conn.execute(
                "SELECT 1 FROM jobs WHERE id='legacy-job-1'").fetchone())
        finally:
            conn.close()

    def _setup_two_users(self):
        self._server("srv-70", "192.168.0.70", "tok-70", img_enabled=True)
        self._server("srv-71", "192.168.0.71", "tok-71", img_enabled=True)
        oa = "obj_" + "a" * 32
        ob = "obj_" + "b" * 32
        oa_img = "obj_" + "1" * 32
        oa_thumb = "obj_" + "2" * 32
        ob_img = "obj_" + "3" * 32
        old = "obj_" + "f" * 32
        self._insert_object(oa, server_id="srv-70", kind="job",
                            local_id="job-a", owner="user:1",
                            created_at=300.0)
        self._insert_object(oa_img, server_id="srv-70", kind="image",
                            local_id="a.png", owner="user:1",
                            created_at=300.0)
        self._insert_object(oa_thumb, server_id="srv-70", kind="thumbnail",
                            local_id="a.png", owner="user:1",
                            created_at=300.0)
        self._insert_object(ob, server_id="srv-71", kind="job",
                            local_id="job-b", owner="user:2",
                            created_at=200.0)
        self._insert_object(ob_img, server_id="srv-71", kind="image",
                            local_id="b.png", owner="user:2",
                            created_at=200.0)
        self._insert_object(old, server_id="srv-70", kind="job",
                            local_id="job-old", owner=None,
                            created_at=100.0)
        self.opener.jobs["job-a"] = self._job_json(
            "job-a", "prompt A", 300.0, "a.png")
        self.opener.jobs["job-b"] = self._job_json(
            "job-b", "prompt B", 200.0, "b.png")
        self.opener.jobs["job-old"] = self._job_json(
            "job-old", "old", 100.0, "old.png")
        self.opener.images["a.png"] = b"AAA"
        self.opener.images["b.png"] = b"BBB"
        return oa, ob, oa_img, oa_thumb, ob_img, old

    def test_two_users_and_admin_owner_isolation_and_origin_server(self):
        oa, ob, oa_img, oa_thumb, ob_img, old = self._setup_two_users()
        r = self.client.get("/api/history", headers=self._h())
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual([x["object_id"] for x in d], [oa])
        self.assertEqual(d[0]["server_id"], "srv-70")
        self.assertEqual(d[0]["prompt"], "prompt A")
        self.assertTrue(any("192.168.0.70" in q.full_url
                            for q in self.opener.requests))
        r_b = self.client.get("/api/history", headers=self._bob())
        self.assertEqual([x["object_id"] for x in r_b.json()], [ob])
        self.assertEqual(r_b.json()[0]["server_id"], "srv-71")
        r_admin = self.client.get("/api/history", headers=self._admin())
        self.assertEqual([x["object_id"] for x in r_admin.json()],
                         [oa, ob, old])
        # 分页/排序由共享元数据统一执行
        r_page = self.client.get("/api/history?limit=1&offset=1",
                                 headers=self._admin())
        self.assertEqual(r_page.json()[0]["object_id"], ob)
        self.assertEqual(r_page.headers.get("x-total-count"), "3")
        # 单个 job：按对象 server_id 回源；越权不可读且不触达上游
        r_j = self.client.get(f"/api/jobs/{oa}", headers=self._h())
        self.assertEqual(r_j.status_code, 200, r_j.text)
        self.assertEqual(r_j.json()["prompt"], "prompt A")
        self.assertEqual(r_j.json()["server_id"], "srv-70")
        before = len(self.opener.requests)
        r_jb = self.client.get(f"/api/jobs/{oa}", headers=self._bob())
        self.assertIn(r_jb.status_code, (403, 404))
        self.assertEqual(len(self.opener.requests), before)
        # 图片/缩略图按对象原节点回源；越权不可读
        r_img = self.client.get("/image/a.png", headers=self._h())
        self.assertEqual(r_img.status_code, 200, r_img.text)
        self.assertEqual(r_img.content, b"AAA")
        self.assertTrue(self.opener.requests[-1].full_url.startswith(
            "http://192.168.0.70:5578/agent/proxy/5569/api/internal/objects/"
            "IMG/image/a.png"))
        r_thumb = self.client.get("/thumb/a.png?w=160", headers=self._h())
        self.assertEqual(r_thumb.status_code, 200, r_thumb.text)
        self.assertEqual(r_thumb.content, b"AAA")
        before = len(self.opener.requests)
        self.assertIn(self.client.get("/image/a.png",
                                      headers=self._bob()).status_code,
                      (403, 404))
        self.assertEqual(len(self.opener.requests), before)
        # 管理员可见并回源 legacy 无 owner 对象
        r_admin_job = self.client.get("/api/jobs/job-old",
                                      headers=self._admin())
        self.assertEqual(r_admin_job.status_code, 200, r_admin_job.text)

    def test_delete_and_batch_delete_reauthorize_and_route_origin(self):
        oa, ob, oa_img, oa_thumb, ob_img, old = self._setup_two_users()
        # 越权删除：不触达上游，索引保留
        r_bad = self.client.delete(f"/api/history/{oa}", headers=self._bob())
        self.assertIn(r_bad.status_code, (403, 404))
        self.assertEqual(self.opener.deletes, [])
        # 本人删除：先回源原节点确认成功，再删索引与关联图片/缩略图索引
        r_ok = self.client.delete(f"/api/history/{oa}", headers=self._h())
        self.assertEqual(r_ok.status_code, 200, r_ok.text)
        self.assertEqual(r_ok.json()["deleted_images"], 1)
        self.assertEqual(self.opener.deletes[-1],
                         {"domain": "IMG", "kind": "job",
                          "local_id": "job-a"})
        conn = imagehub.db()
        try:
            ids = {r[0] for r in conn.execute(
                "SELECT object_id FROM cluster_objects").fetchall()}
        finally:
            conn.close()
        self.assertNotIn(oa, ids)
        self.assertNotIn(oa_img, ids)
        self.assertNotIn(oa_thumb, ids)
        # 批量删除：普通用户只能删自己的，他人条目计 failed/跳过
        oa2 = "obj_" + "c" * 32
        self._insert_object(oa2, server_id="srv-70", kind="job",
                            local_id="job-a2", owner="user:1",
                            created_at=310.0)
        self.opener.jobs["job-a2"] = self._job_json(
            "job-a2", "prompt A2", 310.0, "a2.png")
        self.opener.images["a2.png"] = b"A2"
        r_batch = self.client.post(
            "/api/history/batch-delete", json={"ids": [oa2, ob]},
            headers=self._bob())
        self.assertEqual(r_batch.status_code, 200, r_batch.text)
        self.assertEqual(r_batch.json()["deleted_jobs"], 1)
        self.assertEqual(r_batch.json()["deleted_images"], 1)
        conn = imagehub.db()
        try:
            ids = {r[0] for r in conn.execute(
                "SELECT object_id FROM cluster_objects").fetchall()}
        finally:
            conn.close()
        self.assertIn(oa2, ids)
        self.assertNotIn(ob, ids)
        # 管理员清空历史包含旧无 owner 对象
        r_admin = self.client.delete(f"/api/history/{old}",
                                     headers=self._admin())
        self.assertEqual(r_admin.status_code, 200, r_admin.text)

    def test_origin_offline_returns_unavailable_no_cross_node_fallback(self):
        oa, ob, oa_img, oa_thumb, ob_img, old = self._setup_two_users()
        self.opener.fail_hosts.add("192.168.0.70")
        r = self.client.get(f"/api/jobs/{oa}", headers=self._h())
        self.assertEqual(r.status_code, 502, r.text)
        urls = [q.full_url for q in self.opener.requests]
        self.assertTrue(urls)
        self.assertFalse(any("192.168.0.71" in u for u in urls))
        # 列表保留条目但标注不可用，不换另一台假查
        r_list = self.client.get("/api/history", headers=self._h())
        self.assertEqual(r_list.status_code, 200, r_list.text)
        self.assertEqual(len(r_list.json()), 1)
        self.assertTrue(r_list.json()[0].get("unavailable"))


    def test_clear_history_owner_scoped_and_admin_all(self):
        oa, ob, oa_img, oa_thumb, ob_img, old = self._setup_two_users()
        r = self.client.delete("/api/history", headers=self._h())
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["deleted_jobs"], 1)
        conn = imagehub.db()
        try:
            ids = {x[0] for x in conn.execute(
                "SELECT object_id FROM cluster_objects WHERE kind='job'")}
        finally:
            conn.close()
        self.assertNotIn(oa, ids)
        self.assertIn(ob, ids)
        self.assertIn(old, ids)
        r_admin = self.client.delete("/api/history", headers=self._admin())
        self.assertEqual(r_admin.status_code, 200, r_admin.text)
        self.assertEqual(r_admin.json()["deleted_jobs"], 2)
        conn = imagehub.db()
        try:
            ids = [x[0] for x in conn.execute(
                "SELECT object_id FROM cluster_objects WHERE kind='job'")]
        finally:
            conn.close()
        self.assertEqual(ids, [])

    def test_center_history_endpoints_require_auth(self):
        self._setup_two_users()
        for method, path in (
                ("GET", "/api/history"),
                ("DELETE", "/api/history"),
                ("POST", "/api/history/batch-delete"),
                ("DELETE", "/api/history/obj_" + "a" * 32),
                ("GET", "/api/jobs/obj_" + "a" * 32),
                ("GET", "/image/a.png"),
                ("GET", "/thumb/a.png")):
            kwargs = {"json": {"ids": []}} if method == "POST" else {}
            r = self.client.request(method, path, **kwargs)
            self.assertEqual(r.status_code, 401, (method, path, r.text))
        self.assertEqual(self.opener.requests, [])

    def test_i6_backfill_center_only_single_executor_and_attribution(self):
        self._server("srv-70", "192.168.0.70", "tok-70", img_enabled=True)
        self._insert_legacy_job("bi-1", prompt="p1", image="i1.png",
                                created=10.0)
        # 节点角色启动钩子不得自动回填
        imagehub.APP_ROLE = "node"
        with mock.patch.object(imagehub.threading, "Thread") as th:
            imagehub._legacy_history_backfill_startup()
        th.assert_not_called()
        conn = imagehub.db()
        try:
            imagehub._cluster_objects_ensure_schema(conn)
            n = conn.execute("SELECT COUNT(*) FROM cluster_objects").fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(n, 0)
        # 中心角色钩子会启动后台回填线程
        imagehub.APP_ROLE = "center"
        with mock.patch.object(imagehub.threading, "Thread") as th:
            imagehub._legacy_history_backfill_startup()
        th.assert_called_once()
        # 并发调用（force=True 绕过 done 集）仍只会插入一次（幂等/锁）
        import threading as _th
        results = []
        barrier = _th.Barrier(2)

        def worker():
            barrier.wait(2)
            results.append(imagehub._legacy_img_history_backfill_once(
                force=True))
        threads = [_th.Thread(target=worker) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
        # 1 job + 1 image + 1 thumbnail = 3 对象，仅一个线程插入
        self.assertEqual(sorted(results), [0, 3])
        self.assertEqual(imagehub._legacy_img_history_backfill_once(force=True), 0)
        conn = imagehub.db()
        try:
            rows = conn.execute(
                "SELECT server_id, kind, local_id, owner FROM cluster_objects "
                "ORDER BY kind").fetchall()
        finally:
            conn.close()
        self.assertEqual({r[0] for r in rows}, {"srv-70"})
        self.assertTrue(all(r[3] is None for r in rows))
        self.assertEqual({r[1] for r in rows},
                         {"job", "image", "thumbnail"})
        # 多 IMG 节点且未指定 server_id：拒绝猜测，不写入
        self._server("srv-71", "192.168.0.71", "tok-71", img_enabled=True)
        self._insert_legacy_job("bi-2", prompt="p2", image="i2.png",
                                created=20.0)
        self.assertEqual(
            imagehub._legacy_img_history_backfill_once(force=True), 0)
        conn = imagehub.db()
        try:
            row = conn.execute(
                "SELECT 1 FROM cluster_objects WHERE kind='job' AND "
                "local_id='bi-2'").fetchone()
        finally:
            conn.close()
        self.assertIsNone(row)
        # 显式 server_id 可权威回填
        self.assertEqual(
            imagehub._legacy_img_history_backfill_once(
                server_id="srv-71", force=True), 3)
        conn = imagehub.db()
        try:
            row = conn.execute(
                "SELECT server_id FROM cluster_objects WHERE kind='job' AND "
                "local_id='bi-2'").fetchone()
        finally:
            conn.close()
        self.assertEqual(row[0], "srv-71")

    def test_history_list_origin_fetch_bounded_deadline(self):
        self._server("srv-70", "192.168.0.70", "tok-70", img_enabled=True)
        for i in range(8):
            oid = "obj_" + f"{i:032x}"
            self._insert_object(
                oid, server_id="srv-70", kind="job", local_id=f"slow-{i}",
                owner="user:1", created_at=float(i))

        def slow(req, timeout=None):
            time.sleep(0.6)
            return _Resp(json.dumps({
                "id": "slow", "prompt": "p", "models": ["qwen"],
                "created": 1.0, "status": "done", "results": []}).encode())

        self.opener.open = slow
        with mock.patch.object(imagehub,
                               "_HISTORY_LIST_ORIGIN_DEADLINE_S", 0.2), \
                mock.patch.object(imagehub,
                                  "_HISTORY_LIST_ORIGIN_WORKERS", 4):
            t0 = time.monotonic()
            r = self.client.get("/api/history", headers=self._admin())
            elapsed = time.monotonic() - t0
        self.assertEqual(r.status_code, 200, r.text)
        self.assertLess(elapsed, 1.0, elapsed)
        d = r.json()
        self.assertEqual(len(d), 8)
        self.assertTrue(all(x.get("unavailable") for x in d), d)
        self.assertTrue(all(x.get("error") == "origin_timeout" for x in d))
        time.sleep(0.65)

    def test_delete_job_child_cleanup_owner_and_server_scoped(self):
        self._server("srv-70", "192.168.0.70", "tok-70", img_enabled=True)
        self._server("srv-71", "192.168.0.71", "tok-71", img_enabled=True)
        job_a = "obj_" + "a" * 32
        child_b_owner1 = "obj_" + "b" * 32
        child_a_owner2 = "obj_" + "c" * 32
        self._insert_object(job_a, server_id="srv-70", kind="job",
                            local_id="job-a", owner="user:1",
                            created_at=10.0)
        self._insert_object(child_b_owner1, server_id="srv-70", kind="image",
                            local_id="b.png", owner="user:1",
                            created_at=10.0)
        self._insert_object(child_a_owner2, server_id="srv-70", kind="image",
                            local_id="a.png", owner="user:2",
                            created_at=10.0)
        self.opener.jobs["job-a"] = {
            "id": "job-a", "prompt": "A", "models": ["qwen"],
            "created": 10.0, "status": "done",
            "results": [{"model": "qwen", "status": "ok", "image": "a.png"},
                        {"model": "qwen", "status": "ok", "image": "b.png"}],
        }
        r = self.client.delete(f"/api/history/{job_a}", headers=self._h())
        self.assertEqual(r.status_code, 200, r.text)
        conn = imagehub.db()
        try:
            ids = {x[0] for x in conn.execute(
                "SELECT object_id FROM cluster_objects").fetchall()}
        finally:
            conn.close()
        self.assertNotIn(job_a, ids)
        self.assertNotIn(child_b_owner1, ids)
        self.assertIn(child_a_owner2, ids)


if __name__ == "__main__":
    unittest.main()
