"""0.39.82 Task 3：HTTP API group_id 与安全兼容测试。

通过真实 FastAPI HTTP 接口（管理端与节点端）与独立临时 SQLite 账本验证：
- 管理端/节点 acquire 可选 group_id、响应回显、同组幂等、同组形状变化 400、
  非法 group_id 400；
- release 携带 gpus（含多卡部分 gpus）必须 400 且不改变组；正常整组释放；
  重复/错误 epoch 不释放新一代租约；
- 节点 token 不能读取/释放其它服务器租约组；default 旧调用兼容；
  drain/服务器禁用不授予新组。

每个用例使用独立临时 SQLite、清空 PG 环境变量、隔离集群内存态，不触碰
开发机/生产账本，不启动真实 sweeper 或 Agent 网络。
"""
import copy
import os
import tempfile
import unittest
from unittest import mock

import app as imagehub  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

ADMIN_TOKEN = "test-admin-token"
TOK_A = "tok-a"
TOK_B = "tok-b"


def _server(sid, token, enabled=True, drain=False):
    return {
        "id": sid, "label": sid, "address": "192.168.0.99",
        "enabled": enabled, "drain": drain, "domains": {},
        "agent_token_hash": imagehub._agent_hash(token),
        "managed_gpus_cached": [0, 1, 2, 3],
        "gpus_cached": [0, 1, 2, 3],
        "gpus_cached_at": 0.0,
        "reserved_gpus": [],
    }


class _TempDBHttpTestCase(unittest.TestCase):
    PG_ENV = ("IMAGEHUB_PG_HOST", "IMAGEHUB_PG_PORT", "IMAGEHUB_PG_USER",
              "IMAGEHUB_PG_PASSWORD", "IMAGEHUB_PG_DB", "IMAGEHUB_PG_SCHEMA",
              "IMAGEHUB_PG_DSN")

    def setUp(self):
        self._old_db_path = imagehub.DB_PATH
        self._old_schema_ready = imagehub._schema_ready
        self._old_cluster_ready = imagehub._cluster_ready
        self._old_cluster_sweeper = imagehub._cluster_sweeper
        self._old_leases = copy.deepcopy(imagehub._cluster_leases)
        self._old_waiters = copy.deepcopy(imagehub._cluster_waiters)
        self._old_epoch = copy.deepcopy(imagehub._cluster_epoch)
        self._old_status = copy.deepcopy(imagehub._cluster_status)
        self._old_settings = copy.deepcopy(imagehub._settings)
        self._old_admin_token = os.environ.get("IMAGEHUB_ADMIN_TOKEN")
        self._old_pg_env = {k: os.environ.get(k) for k in self.PG_ENV}
        for key in self.PG_ENV:
            os.environ.pop(key, None)

        self._tmpdir = tempfile.TemporaryDirectory(
            prefix="imagehub-cluster-lease-groups-api-")
        imagehub.DB_PATH = os.path.join(self._tmpdir.name, "imagehub.db")
        imagehub._schema_ready = False
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_status.clear()
        imagehub._cluster_ready = False
        imagehub._cluster_sweeper = None
        imagehub._settings.clear()
        imagehub._settings.update({
            "servers": [_server("srv-a", TOK_A), _server("srv-b", TOK_B)],
            "reserved_gpus": [],
            "local_domains": {},
            "img_models": {},
            "tts_models": {},
            "asr_models": {},
            "local_agent_token_hash": "",
        })
        os.environ["IMAGEHUB_ADMIN_TOKEN"] = ADMIN_TOKEN
        self.assertFalse(imagehub._pg_enabled())
        self.assertTrue(self._db_path_isolated(),
                        f"DB_PATH 未隔离到临时目录: {imagehub.DB_PATH}")

        self._managed = {"srv-a": [0, 1, 2, 3],
                         "srv-b": [0, 1, 2, 3],
                         "local": [0, 1, 2, 3]}
        self._p_managed = mock.patch.object(
            imagehub, "_cluster_managed",
            side_effect=lambda sid: list(self._managed.get(str(sid), [])))
        self._p_managed.start()
        # 只建表并置 _cluster_ready=True，阻止后台 sweeper 在线程中访问 DB；
        # 路由写库仍走真实临时 SQLite。
        with mock.patch.object(imagehub, "_cluster_sweep_loop",
                               return_value=None):
            imagehub._cluster_ensure()
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_status.clear()
        self.client = TestClient(imagehub.app)
        self.admin_headers = {"X-Admin-Token": ADMIN_TOKEN}
        self.node_a_headers = {"X-Agent-Token": TOK_A}
        self.node_b_headers = {"X-Agent-Token": TOK_B}

    def tearDown(self):
        self._p_managed.stop()
        imagehub._cluster_leases.clear()
        imagehub._cluster_leases.update(self._old_leases)
        imagehub._cluster_waiters[:] = self._old_waiters
        imagehub._cluster_epoch.clear()
        imagehub._cluster_epoch.update(self._old_epoch)
        imagehub._cluster_status.clear()
        imagehub._cluster_status.update(self._old_status)
        imagehub._cluster_ready = self._old_cluster_ready
        imagehub._cluster_sweeper = self._old_cluster_sweeper
        imagehub._settings.clear()
        imagehub._settings.update(self._old_settings)
        imagehub._schema_ready = self._old_schema_ready
        imagehub.DB_PATH = self._old_db_path
        if self._old_admin_token is None:
            os.environ.pop("IMAGEHUB_ADMIN_TOKEN", None)
        else:
            os.environ["IMAGEHUB_ADMIN_TOKEN"] = self._old_admin_token
        for key, value in self._old_pg_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._tmpdir.cleanup()

    def _db_path_isolated(self):
        root = os.path.realpath(self._tmpdir.name) + os.sep
        return os.path.realpath(imagehub.DB_PATH).startswith(root)

    def _db_rows(self):
        self.assertFalse(imagehub._pg_enabled())
        self.assertTrue(self._db_path_isolated())
        conn = imagehub.db()
        try:
            conn.row_factory = __import__("sqlite3").Row
            rows = conn.execute(
                "SELECT lease_id, server_id, domain, gpus, workers, "
                "mem_budget_mb, group_id, epoch, state, expires_at "
                "FROM cluster_leases ORDER BY created, lease_id").fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def _post(self, path, body, headers=None, expect=200):
        r = self.client.post(path, json=body,
                             headers=headers or self.admin_headers)
        self.assertEqual(r.status_code, expect,
                         f"{path} {body} -> {r.status_code}: {r.text}")
        return r.json() if r.content else None

    def _acquire_admin(self, body, expect=200):
        return self._post("/api/cluster/acquire", body,
                          headers=self.admin_headers, expect=expect)

    def _acquire_node(self, body, token="a", expect=200):
        headers = (self.node_a_headers if token == "a"
                   else self.node_b_headers)
        return self._post("/api/cluster/lease/acquire", body,
                          headers=headers, expect=expect)

    def _release_admin(self, body, expect=200):
        return self._post("/api/cluster/release", body,
                          headers=self.admin_headers, expect=expect)

    def _release_node(self, body, token="a", expect=200):
        headers = (self.node_a_headers if token == "a"
                   else self.node_b_headers)
        return self._post("/api/cluster/lease/release", body,
                          headers=headers, expect=expect)

    def _renew_node(self, body, token="a", expect=200):
        headers = (self.node_a_headers if token == "a"
                   else self.node_b_headers)
        return self._post("/api/cluster/lease/renew", body,
                          headers=headers, expect=expect)


class ClusterLeaseGroupsApiTests(_TempDBHttpTestCase):
    def test_admin_acquire_group_id_echo_idempotent_shape_mismatch_invalid(self):
        """管理端 acquire：group_id 回显、同组幂等、形状变化原子 400、非法 400。"""
        body = {"server_id": "srv-a", "domain": "IMG", "gpus": [0, 1],
                "workers": 2, "mem_budget_mb": 128, "ttl_s": 300,
                "wait_s": 0, "group_id": "img-pair"}
        first = self._acquire_admin(body)
        self.assertTrue(first["ok"])
        self.assertEqual(first["group_id"], "img-pair")
        self.assertEqual(first["gpus"], [0, 1])
        self.assertEqual(first["workers"], 2)
        self.assertEqual(first["epoch"], 1)
        rows = self._db_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["group_id"], "img-pair")
        self.assertEqual(rows[0]["state"], "active")
        stored_expiry = rows[0]["expires_at"]

        # 同组同形状重试：返回同一 lease_id/epoch；0.40.9 起复用单调顺延 TTL。
        second = self._acquire_admin(dict(body, ttl_s=999))
        self.assertEqual(second["lease_id"], first["lease_id"])
        self.assertEqual(second["epoch"], first["epoch"])
        self.assertGreater(second["expires_at"], stored_expiry)
        self.assertEqual(second["group_id"], "img-pair")
        rows = self._db_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["expires_at"], second["expires_at"])
        self.assertEqual(rows[0]["state"], "active")

        # 同组形状变化：400 且原租约/写库不变。
        self._acquire_admin(dict(body, workers=3), expect=400)
        self._acquire_admin(dict(body, gpus=[0]), expect=400)
        self._acquire_admin(dict(body, mem_budget_mb=64), expect=400)
        rows = self._db_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["lease_id"], first["lease_id"])
        self.assertEqual(rows[0]["gpus"], "[0, 1]")
        self.assertEqual(rows[0]["workers"], 2)
        self.assertEqual(rows[0]["mem_budget_mb"], 128)
        self.assertEqual(rows[0]["state"], "active")
        self.assertEqual(
            imagehub._cluster_leases[first["lease_id"]]["state"], "active")

        # 不同组独立创建新代次。
        other = self._acquire_admin({
            "server_id": "srv-a", "domain": "IMG", "gpus": [2],
            "workers": 1, "ttl_s": 300, "wait_s": 0,
            "group_id": "img-single"})
        self.assertNotEqual(other["lease_id"], first["lease_id"])
        self.assertEqual(other["group_id"], "img-single")
        self.assertEqual(other["epoch"], 2)
        self.assertEqual(len(self._db_rows()), 2)

        invalid_group_ids = ["", " bad", "-bad", "bad space", "中文",
                             "a" * 65, "bad\n", 123, True,
                             ["g"], {"id": "g"}]
        for bad in invalid_group_ids:
            self._acquire_admin({
                "server_id": "srv-a", "domain": "IMG", "gpus": [3],
                "workers": 1, "wait_s": 0, "group_id": bad}, expect=400)
        # 非法请求不产生新租约，也不改动已有组。
        self.assertEqual(len(self._db_rows()), 2)
        self.assertEqual(
            imagehub._cluster_leases[first["lease_id"]]["state"], "active")

    def test_node_acquire_group_id_echo_idempotent_shape_mismatch_invalid(self):
        """节点端 acquire：group_id 回显、同组幂等、形状变化 400、非法 400。"""
        body = {"domain": "TTS", "gpus": [0], "workers": 1,
                "ttl_s": 300, "wait_s": 0, "group_id": "tts-g1"}
        first = self._acquire_node(body)
        self.assertEqual(first["server_id"], "srv-a")
        self.assertEqual(first["group_id"], "tts-g1")
        self.assertEqual(first["gpus"], [0])
        self.assertEqual(first["epoch"], 1)
        repeat = self._acquire_node(dict(body, ttl_s=900))
        self.assertEqual(repeat["lease_id"], first["lease_id"])
        self.assertEqual(repeat["epoch"], first["epoch"])
        self.assertGreater(repeat["expires_at"], first["expires_at"])
        self.assertEqual(repeat["group_id"], "tts-g1")
        self.assertEqual(len(self._db_rows()), 1)

        self._acquire_node(dict(body, gpus=[0, 1]), expect=400)
        self._acquire_node(dict(body, workers=2), expect=400)
        rows = self._db_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["state"], "active")
        self.assertEqual(rows[0]["gpus"], "[0]")
        self.assertEqual(rows[0]["group_id"], "tts-g1")

        for bad in ["", "-x", "x" * 65, "x y", "中文", 12]:
            self._acquire_node(dict(body, group_id=bad), expect=400)
        self.assertEqual(len(self._db_rows()), 1)

    def test_multicard_release_with_gpus_is_400_and_keeps_group_active(self):
        """release 携带任意 gpus（含部分）必须 400 且组仍 active/占用卡。"""
        lease = self._acquire_admin({
            "server_id": "srv-a", "domain": "IMG", "gpus": [0, 1],
            "workers": 2, "ttl_s": 300, "wait_s": 0,
            "group_id": "pair-rel"})
        base = {"lease_id": lease["lease_id"], "domain": "IMG",
                "epoch": lease["epoch"]}

        # 部分 gpus 在管理端与节点端都必须拒绝，不能变成部分/整组释放。
        self._release_admin(dict(base, gpus=[0]), expect=400)
        self._release_admin(dict(base, gpus=[0, 1]), expect=400)
        self._release_admin(dict(base, gpus=[]), expect=400)
        self._release_node(dict(base, gpus=[1]), expect=400)
        rows = self._db_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["state"], "active")
        self.assertEqual(rows[0]["gpus"], "[0, 1]")
        live = imagehub._cluster_leases[lease["lease_id"]]
        self.assertEqual(live["state"], "active")
        self.assertEqual(live["gpus"], {0, 1})
        self.assertEqual(imagehub._cluster_free_gpus("srv-a"), [2, 3])

        # 正常整组 release：两张卡一起释放。
        self.assertTrue(self._release_admin(base)["ok"])
        rows = self._db_rows()
        self.assertEqual(rows[0]["state"], "released")
        self.assertEqual(rows[0]["gpus"], "[0, 1]")
        self.assertEqual(live["state"], "released")
        self.assertEqual(imagehub._cluster_free_gpus("srv-a"), [0, 1, 2, 3])

    def test_node_release_rejects_partial_gpus_and_epoch_protects_new_lease(self):
        """节点端多卡整组释放；重复/错误 epoch 不释放新代次租约。"""
        body = {"domain": "VID", "gpus": [0, 1], "workers": 2,
                "ttl_s": 300, "wait_s": 0, "group_id": "vid-pair"}
        l1 = self._acquire_node(body)
        rel1 = {"lease_id": l1["lease_id"], "domain": "VID",
                "epoch": l1["epoch"]}

        self._release_node(dict(rel1, gpus=[0]), expect=400)
        self.assertEqual(
            imagehub._cluster_leases[l1["lease_id"]]["state"], "active")
        self.assertEqual(self._db_rows()[0]["state"], "active")

        # 错误 epoch（admin 与 node）均 409 且不释放。
        self._post("/api/cluster/release",
                   dict(rel1, epoch=l1["epoch"] + 1),
                   headers=self.admin_headers, expect=409)
        self._release_node(dict(rel1, epoch=l1["epoch"] + 1), expect=409)
        self.assertEqual(
            imagehub._cluster_leases[l1["lease_id"]]["state"], "active")

        self.assertTrue(self._release_node(rel1)["ok"])
        self.assertEqual(
            imagehub._cluster_leases[l1["lease_id"]]["state"], "released")
        self.assertEqual(self._db_rows()[0]["state"], "released")

        # 同组重新申请得到新代次（新 lease_id/epoch），旧租约仍 released。
        l2 = self._acquire_node(body)
        self.assertNotEqual(l2["lease_id"], l1["lease_id"])
        self.assertEqual(l2["epoch"], l1["epoch"] + 1)
        self.assertEqual(l2["group_id"], "vid-pair")

        # 重复释放旧代次、用旧 lease_id 配新 epoch 都不能影响新代次。
        old_dup = dict(rel1)
        self._release_node(old_dup, expect=404)
        self._post("/api/cluster/release", old_dup,
                   headers=self.admin_headers, expect=404)
        self._release_node(dict(rel1, epoch=l2["epoch"]), expect=404)
        self._post("/api/cluster/release", dict(rel1, epoch=l2["epoch"]),
                   headers=self.admin_headers, expect=404)

        # 新代次收到旧 epoch 必须 409；新代次仍 active 且整组占用两张卡。
        rel2 = {"lease_id": l2["lease_id"], "domain": "VID",
                "epoch": l2["epoch"]}
        self._release_node(dict(rel2, epoch=l1["epoch"]), expect=409)
        self._post("/api/cluster/release", dict(rel2, epoch=l1["epoch"]),
                   headers=self.admin_headers, expect=409)
        live2 = imagehub._cluster_leases[l2["lease_id"]]
        self.assertEqual(live2["state"], "active")
        self.assertEqual(live2["gpus"], {0, 1})
        self.assertEqual(imagehub._cluster_free_gpus("srv-a"), [2, 3])
        rows = {r["lease_id"]: r for r in self._db_rows()}
        self.assertEqual(rows[l1["lease_id"]]["state"], "released")
        self.assertEqual(rows[l2["lease_id"]]["state"], "active")

        self.assertTrue(self._release_node(rel2)["ok"])
        self.assertEqual(live2["state"], "released")
        self.assertEqual(imagehub._cluster_free_gpus("srv-a"), [0, 1, 2, 3])

    def test_default_legacy_acquire_compat_admin_and_node(self):
        """省略 group_id 兼容旧 default 组；显式 default 与省略同组幂等。"""
        admin_body = {"server_id": "srv-a", "domain": "IMG",
                      "gpus": [0], "workers": 1, "ttl_s": 300,
                      "wait_s": 0}
        a1 = self._acquire_admin(admin_body)
        self.assertEqual(a1["group_id"], "default")
        a2 = self._acquire_admin(dict(admin_body, ttl_s=600))
        self.assertEqual(a2["lease_id"], a1["lease_id"])
        self.assertEqual(a2["epoch"], a1["epoch"])
        self.assertEqual(a2["group_id"], "default")
        a3 = self._acquire_admin(dict(admin_body, group_id="default"))
        self.assertEqual(a3["lease_id"], a1["lease_id"])
        self.assertEqual(a3["group_id"], "default")

        node_body = {"domain": "TTS", "gpus": [0], "workers": 1,
                     "ttl_s": 300, "wait_s": 0}
        n1 = self._acquire_node(node_body, token="b")
        self.assertEqual(n1["group_id"], "default")
        self.assertEqual(n1["server_id"], "srv-b")
        n2 = self._acquire_node(dict(node_body, group_id="default"), token="b")
        self.assertEqual(n2["lease_id"], n1["lease_id"])
        self.assertEqual(n2["group_id"], "default")

        rows = self._db_rows()
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["group_id"] for r in rows}, {"default"})
        self.assertEqual({r["state"] for r in rows}, {"active"})

        # 显式新 group_id 与 default 是独立组，获得新 lease_id。
        n3 = self._acquire_node(dict(node_body, gpus=[1],
                                     group_id="tts-custom"), token="b")
        self.assertNotEqual(n3["lease_id"], n1["lease_id"])
        self.assertEqual(n3["group_id"], "tts-custom")
        self.assertEqual(n3["epoch"], 2)
        by_id = {r["lease_id"]: r for r in self._db_rows()}
        self.assertEqual(by_id[a1["lease_id"]]["group_id"], "default")
        self.assertEqual(by_id[a1["lease_id"]]["state"], "active")

    def test_node_token_isolated_from_other_server_group_read_and_release(self):
        """节点 token 不能读取/释放/续约其它服务器租约组，也不能用管理接口。"""
        b_lease = self._acquire_node({
            "domain": "VID", "gpus": [0], "workers": 1,
            "ttl_s": 300, "wait_s": 0, "group_id": "b-group"}, token="b")
        self.assertEqual(b_lease["server_id"], "srv-b")

        # token A 请求体伪造 server_id=srv-b 也被忽略，只会落在 srv-a。
        a_lease = self._acquire_node({
            "server_id": "srv-b", "domain": "VID", "gpus": [1],
            "workers": 1, "ttl_s": 300, "wait_s": 0,
            "group_id": "a-group"}, token="a")
        self.assertEqual(a_lease["server_id"], "srv-a")
        self.assertNotEqual(a_lease["lease_id"], b_lease["lease_id"])
        # 即使 group_id 与 srv-b 相同，也只在 srv-a 建独立组，不返回 srv-b 租约。
        same_name = self._acquire_node({
            "server_id": "srv-b", "domain": "VID", "gpus": [2],
            "workers": 1, "ttl_s": 300, "wait_s": 0,
            "group_id": "b-group"}, token="a")
        self.assertEqual(same_name["server_id"], "srv-a")
        self.assertNotEqual(same_name["lease_id"], b_lease["lease_id"])
        self.assertEqual(same_name["group_id"], "b-group")

        # token A 释放/续约 srv-b 租约：404，且 srv-b 租约仍 active。
        self._release_node({"lease_id": b_lease["lease_id"],
                            "domain": "VID", "epoch": b_lease["epoch"]},
                           token="a", expect=404)
        self._renew_node({"lease_id": b_lease["lease_id"],
                          "domain": "VID", "epoch": b_lease["epoch"],
                          "ttl_s": 900}, token="a", expect=404)
        live_b = imagehub._cluster_leases[b_lease["lease_id"]]
        self.assertEqual(live_b["state"], "active")
        self.assertEqual(imagehub._cluster_free_gpus("srv-b"), [1, 2, 3])
        self._release_node({"lease_id": b_lease["lease_id"],
                            "domain": "VID", "epoch": b_lease["epoch"]},
                           token="b", expect=200)
        self.assertEqual(live_b["state"], "released")
        self.assertEqual(live_b["gpus"], {0})
        # 用另一个未释放的 srv-b 组验证跨服务器释放/管理端越权均不生效。
        b_lease2 = self._acquire_node({
            "domain": "VID", "gpus": [0], "workers": 1,
            "ttl_s": 300, "wait_s": 0, "group_id": "b-group"}, token="b")
        self._release_node({"lease_id": b_lease2["lease_id"],
                            "domain": "VID", "epoch": b_lease2["epoch"]},
                           token="a", expect=404)
        self._release_node({"lease_id": b_lease2["lease_id"],
                            "domain": "VID", "epoch": b_lease2["epoch"],
                            "gpus": [0]}, token="b", expect=400)
        live_b2 = imagehub._cluster_leases[b_lease2["lease_id"]]
        self.assertEqual(live_b2["state"], "active")
        rows = {r["lease_id"]: r for r in self._db_rows()}
        self.assertEqual(rows[b_lease2["lease_id"]]["state"], "active")

        # 节点 token 不能调用管理端读取/释放接口。
        self.assertEqual(self.client.get(
            "/api/cluster/status", headers=self.node_a_headers).status_code,
            403)
        self._post("/api/cluster/release",
                   {"lease_id": b_lease2["lease_id"], "domain": "VID",
                    "epoch": b_lease2["epoch"]},
                   headers=self.node_a_headers, expect=403)
        self._post("/api/cluster/acquire",
                   {"server_id": "srv-b", "domain": "VID", "gpus": [3],
                    "wait_s": 0, "group_id": "stolen"},
                   headers=self.node_a_headers, expect=403)
        self.assertEqual(live_b2["state"], "active")
        self.assertEqual(self.client.post(
            "/api/cluster/lease/acquire",
            json={"domain": "VID", "gpus": [0], "wait_s": 0},
            headers={"X-Agent-Token": "invalid"}).status_code, 401)

    def test_drain_and_disabled_server_do_not_grant_new_group(self):
        """drain 与禁用服务器不授予新组，也不写入租约/数据库。"""
        self._settings_servers()[0]["drain"] = True
        drain_body = {"server_id": "srv-a", "domain": "IMG", "gpus": [0],
                      "workers": 1, "wait_s": 0, "group_id": "drain-adm"}
        self._acquire_admin(drain_body, expect=400)
        self._acquire_node({"domain": "IMG", "gpus": [0], "workers": 1,
                            "wait_s": 0, "group_id": "drain-node"},
                           expect=400)
        self.assertEqual(self._db_rows(), [])
        self.assertEqual(imagehub._cluster_leases, {})

        # 解除 drain，禁用 srv-b：节点 token 401，管理端 acquire 400。
        self._settings_servers()[0]["drain"] = False
        self._settings_servers()[1]["enabled"] = False
        self._acquire_node({"domain": "IMG", "gpus": [0], "workers": 1,
                            "wait_s": 0, "group_id": "off-node"},
                           token="b", expect=401)
        self._acquire_admin({
            "server_id": "srv-b", "domain": "IMG", "gpus": [0],
            "workers": 1, "wait_s": 0, "group_id": "off-admin"}, expect=400)
        self.assertEqual(self._db_rows(), [])
        self.assertEqual(imagehub._cluster_leases, {})

    def _settings_servers(self):
        return imagehub._settings["servers"]


if __name__ == "__main__":
    unittest.main()
