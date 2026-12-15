"""GPU 卡池 P0a Task 1：只读槽位与资源形状快照测试（0.39.60）。

只验证观测视图：不得调用 acquire/release/grant、不得修改租约/配置、
不得泄漏 Agent token/哈希。每个用例使用独立临时 SQLite、隔离 PG 环境与
集群内存态，避免触及开发机或生产账本。
"""
import copy
import json
import os
import tempfile
import time
import unittest
from unittest import mock

import app as imagehub  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


class _TempDBTestCase(unittest.TestCase):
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
        with imagehub._agent_status_lock:
            self._old_agent_status = copy.deepcopy(imagehub._agent_status)
        self._old_pg_env = {k: os.environ.get(k) for k in self.PG_ENV}
        for key in self.PG_ENV:
            os.environ.pop(key, None)
        self._tmpdir = tempfile.TemporaryDirectory(
            prefix="imagehub-cluster-obs-case-")
        imagehub.DB_PATH = os.path.join(self._tmpdir.name, "imagehub.db")
        imagehub._schema_ready = False
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_status.clear()
        imagehub._cluster_ready = True
        imagehub._cluster_sweeper = None
        with imagehub._agent_status_lock:
            imagehub._agent_status.clear()
        imagehub._settings.clear()
        imagehub._settings.update({
            "servers": [],
            "reserved_gpus": [],
            "local_domains": {},
            "img_models": {},
            "tts_models": {},
            "asr_models": {},
            "local_agent_token_hash": "",
        })
        self.assertFalse(imagehub._pg_enabled())

    def tearDown(self):
        imagehub._cluster_leases.clear()
        imagehub._cluster_leases.update(self._old_leases)
        imagehub._cluster_waiters[:] = self._old_waiters
        imagehub._cluster_epoch.clear()
        imagehub._cluster_epoch.update(self._old_epoch)
        imagehub._cluster_status.clear()
        imagehub._cluster_status.update(self._old_status)
        imagehub._cluster_ready = self._old_cluster_ready
        imagehub._cluster_sweeper = self._old_cluster_sweeper
        with imagehub._agent_status_lock:
            imagehub._agent_status.clear()
            imagehub._agent_status.update(self._old_agent_status)
        imagehub._settings.clear()
        imagehub._settings.update(self._old_settings)
        imagehub._schema_ready = self._old_schema_ready
        imagehub.DB_PATH = self._old_db_path
        for key, value in self._old_pg_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._tmpdir.cleanup()

    # ---- helpers ----
    def _server(self, sid, **kw):
        s = {
            "id": sid, "label": sid, "address": "192.168.0.99",
            "enabled": True, "drain": False,
            "domains": {},
            "gpus_cached": [], "gpus_cached_at": time.time(),
            "reserved_gpus": [],
        }
        s.update(kw)
        return s

    def _set_servers(self, *servers):
        imagehub._settings["servers"] = list(servers)

    def _agent(self, sid, online=True, gpus=(), **extra):
        st = {
            "online": bool(online),
            "gpus": [{"index": int(g)} for g in gpus],
            "managed_gpus": [int(g) for g in gpus],
            "checked": time.time(),
        }
        st.update(extra)
        with imagehub._agent_status_lock:
            imagehub._agent_status[str(sid)] = st

    def _lease(self, lid, sid, domain, gpus, state="active",
               expires_at=0.0, epoch=1):
        l = {
            "lease_id": lid, "server_id": sid, "domain": domain,
            "gpus": set(gpus), "workers": 1, "mem_budget_mb": 0,
            "epoch": epoch, "state": state, "expires_at": expires_at,
            "created": time.time(),
        }
        imagehub._cluster_leases[lid] = l
        return l

    @staticmethod
    def _slot_map(snap):
        return {(s["server_id"], int(s["gpu"])): s for s in snap["slots"]}

    @staticmethod
    def _shape_map(snap):
        return {(s["server_id"], s["domain"]): s for s in snap["shapes"]}


class ClusterObservabilityTests(_TempDBTestCase):
    def test_guard_legacy_status_fields_pass_before_change(self):
        """保护用例：现有 /api/cluster/status 旧字段语义在改造前后不变。"""
        self._set_servers(self._server("srv-a", domains={
            "IMG": {"enabled": True, "managed": True,
                    "models": {"qwen": {"gpus": [0], "workers": 1}}}}))
        self._lease("lease-a", "srv-a", "IMG", [0],
                    expires_at=time.time() + 600)
        with mock.patch.object(imagehub, "_require_admin", return_value=None), \
                mock.patch.object(imagehub, "_cluster_managed",
                                  side_effect=lambda sid: [0, 1]):
            r = TestClient(imagehub.app).get("/api/cluster/status")
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertTrue(d["ok"])
        self.assertIn("servers", d)
        self.assertIn("domains", d)
        self.assertEqual(d["servers"]["local"]["managed_gpus"], [0, 1])
        self.assertEqual(d["servers"]["srv-a"]["managed_gpus"], [0, 1])
        self.assertEqual(d["servers"]["srv-a"]["free_gpus"], [1])
        self.assertEqual(d["servers"]["srv-a"]["leases"][0]["lease_id"],
                         "lease-a")

    def test_guard_released_lease_server_still_listed_legacy(self):
        """保护用例：旧口径 servers 键包含账本中任何状态租约的 server_id。"""
        self._set_servers(self._server("srv-old"))
        self._lease("lease-old", "srv-old", "IMG", [0], state="released")
        with mock.patch.object(imagehub, "_require_admin", return_value=None), \
                mock.patch.object(imagehub, "_cluster_managed",
                                  side_effect=lambda sid: [0]):
            r = TestClient(imagehub.app).get("/api/cluster/status")
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertIn("srv-old", d["servers"])
        self.assertEqual(d["servers"]["srv-old"]["leases"], [])
        self.assertEqual(d["servers"]["srv-old"]["free_gpus"], [0])

    def test_configured_server_without_lease_appears(self):
        self._set_servers(self._server(
            "srv-idle",
            domains={
                "IMG": {"enabled": True, "managed": True,
                        "models": {"qwen": {"gpus": [0], "workers": 1,
                                            "cards": 1}}},
            }))
        self._agent("srv-idle", True, [0, 1])
        snap = imagehub._cluster_observation_snapshot()
        for key in ("slots", "shapes", "leases", "waiting", "domains"):
            self.assertIn(key, snap)
        slots = self._slot_map(snap)
        self.assertIn(("srv-idle", 0), slots)
        self.assertIn(("srv-idle", 1), slots)
        self.assertEqual(slots[("srv-idle", 0)]["state"], "free")
        self.assertEqual(slots[("srv-idle", 0)]["health"], "ok")
        self.assertIsNone(slots[("srv-idle", 0)]["holder"])
        self.assertIsNone(slots[("srv-idle", 0)]["lease_id"])
        self.assertFalse(slots[("srv-idle", 0)]["reserved"])
        shapes = self._shape_map(snap)
        self.assertIn(("srv-idle", "IMG"), shapes)
        img = shapes[("srv-idle", "IMG")]
        self.assertEqual(img["domain"], "IMG")
        self.assertTrue(img["enabled"])
        self.assertTrue(img["managed"])
        self.assertEqual(img["source"], "server")
        self.assertEqual(img["models"]["qwen"]["gpus"], [0])
        self.assertEqual(snap["leases"], [])

    def test_cross_server_same_gpu_holders_do_not_leak(self):
        self._set_servers(
            self._server("srv-a"),
            self._server("srv-b"),
        )
        self._agent("srv-a", True, [0])
        self._agent("srv-b", True, [0])
        self._lease("lease-a", "srv-a", "IMG", [0],
                    expires_at=time.time() + 600, epoch=1)
        self._lease("lease-b", "srv-b", "VID", [0],
                    expires_at=time.time() + 600, epoch=1)
        leases = list(imagehub._cluster_leases.values())
        a = imagehub._cluster_slot_view(
            "srv-a", imagehub._agent_status_get("srv-a"), leases)
        b = imagehub._cluster_slot_view(
            "srv-b", imagehub._agent_status_get("srv-b"), leases)
        self.assertEqual(a[0]["holder"], "IMG")
        self.assertEqual(a[0]["lease_id"], "lease-a")
        self.assertEqual(a[0]["state"], "held")
        self.assertEqual(b[0]["holder"], "VID")
        self.assertEqual(b[0]["lease_id"], "lease-b")
        self.assertEqual(b[0]["state"], "held")

        snap = imagehub._cluster_observation_snapshot()
        slots = self._slot_map(snap)
        self.assertEqual(slots[("srv-a", 0)]["holder"], "IMG")
        self.assertEqual(slots[("srv-a", 0)]["lease_id"], "lease-a")
        self.assertEqual(slots[("srv-b", 0)]["holder"], "VID")
        self.assertEqual(slots[("srv-b", 0)]["lease_id"], "lease-b")

    def test_active_released_and_expired_leases_are_not_free(self):
        self._set_servers(self._server("srv-a"))
        self._agent("srv-a", True, [0, 1, 2])
        self._lease("lease-active", "srv-a", "IMG", [0],
                    state="active", expires_at=time.time() + 600)
        self._lease("lease-released", "srv-a", "VID", [1],
                    state="released", expires_at=0.0)
        self._lease("lease-expired", "srv-a", "TTS", [2],
                    state="active", expires_at=time.time() - 30)
        snap = imagehub._cluster_observation_snapshot()
        slots = self._slot_map(snap)
        self.assertEqual(slots[("srv-a", 0)]["state"], "held")
        self.assertEqual(slots[("srv-a", 0)]["holder"], "IMG")
        self.assertEqual(slots[("srv-a", 0)]["lease_id"], "lease-active")
        # released 租约不持有槽位，但 P0a 不凭释放记录断言已卸载/空闲
        self.assertIsNone(slots[("srv-a", 1)]["holder"])
        self.assertIsNone(slots[("srv-a", 1)]["lease_id"])
        self.assertNotEqual(slots[("srv-a", 1)]["state"], "free")
        # 过期 active 租约也不能显示为确定 free
        self.assertNotEqual(slots[("srv-a", 2)]["state"], "free")
        self.assertEqual(slots[("srv-a", 2)]["holder"], "TTS")
        self.assertEqual(slots[("srv-a", 2)]["lease_id"], "lease-expired")
        by_id = {l["lease_id"]: l for l in snap["leases"]}
        self.assertEqual(by_id["lease-active"]["state"], "active")
        self.assertEqual(by_id["lease-released"]["state"], "released")
        self.assertEqual(by_id["lease-expired"]["state"], "active")
        self.assertEqual(by_id["lease-released"]["gpus"], [1])

    def test_offline_slots_are_unknown_and_reserved_never_free(self):
        self._set_servers(
            self._server("srv-off", gpus_cached=[0, 1, 2],
                         reserved_gpus=[2]),
            self._server("srv-nostatus", gpus_cached=[0]),
            self._server("srv-on", reserved_gpus=[1]),
        )
        self._agent("srv-off", False, [])
        self._agent("srv-on", True, [0, 1])
        snap = imagehub._cluster_observation_snapshot()
        slots = self._slot_map(snap)
        self.assertEqual(slots[("srv-off", 0)]["state"], "unknown")
        self.assertEqual(slots[("srv-off", 0)]["health"], "offline")
        self.assertEqual(slots[("srv-off", 1)]["state"], "unknown")
        self.assertEqual(slots[("srv-off", 2)]["state"], "reserved")
        self.assertTrue(slots[("srv-off", 2)]["reserved"])
        self.assertEqual(slots[("srv-nostatus", 0)]["state"], "unknown")
        self.assertEqual(slots[("srv-nostatus", 0)]["health"], "unknown")
        self.assertEqual(slots[("srv-on", 1)]["state"], "reserved")
        self.assertEqual(slots[("srv-on", 1)]["health"], "ok")
        self.assertEqual(slots[("srv-on", 0)]["state"], "free")
        for key, slot in slots.items():
            if key[0] == "srv-off" or key == ("srv-nostatus", 0):
                self.assertNotEqual(slot["state"], "free", key)

    def test_multimodel_shapes_preserve_each_model_without_union(self):
        srv = self._server("srv-shape", domains={
            "IMG": {
                "enabled": True, "managed": True,
                "models": {
                    "qwen": {"gpus": [0], "workers": 1, "cards": 1,
                             "concurrency": 1},
                    "zimage": {"gpus": [1, 2], "workers": 2, "cards": 2},
                },
            },
            "VID": {
                "enabled": True, "managed": True,
                "models": {"tela": {"gpus": [0, 1], "workers": 1,
                                    "cards": 2}},
            },
            "TTS": {
                "enabled": False, "managed": False,
                "models": {"cosyvoice3": {"gpus": [3], "workers": 2,
                                          "cards": 1}},
            },
        })
        self._set_servers(srv)
        shapes = imagehub._cluster_domain_shapes(srv)
        by_dom = {(s["server_id"], s["domain"]): s for s in shapes}
        img = by_dom[("srv-shape", "IMG")]
        self.assertEqual(img["models"]["qwen"],
                         {"gpus": [0], "workers": 1, "cards": 1,
                          "concurrency": 1})
        self.assertEqual(img["models"]["zimage"],
                         {"gpus": [1, 2], "workers": 2, "cards": 2})
        self.assertNotIn("gpus", img)
        self.assertNotIn("workers", img)
        vid = by_dom[("srv-shape", "VID")]
        self.assertEqual(vid["models"]["tela"]["gpus"], [0, 1])
        self.assertEqual(vid["models"]["tela"]["workers"], 1)
        self.assertEqual(vid["models"]["tela"]["cards"], 2)
        tts = by_dom[("srv-shape", "TTS")]
        self.assertFalse(tts["enabled"])
        self.assertFalse(tts["managed"])
        self.assertEqual(tts["models"]["cosyvoice3"]["cards"], 1)

        snap = imagehub._cluster_observation_snapshot()
        snap_img = self._shape_map(snap)[("srv-shape", "IMG")]
        self.assertEqual(snap_img["models"]["qwen"]["gpus"], [0])
        self.assertEqual(snap_img["models"]["zimage"]["gpus"], [1, 2])
        # 返回副本：修改快照不得污染服务器配置
        snap_img["models"]["qwen"]["gpus"].append(99)
        self.assertEqual(
            srv["domains"]["IMG"]["models"]["qwen"]["gpus"], [0])

    def test_snapshot_does_not_leak_tokens_or_hashes(self):
        secrets = ("TOK-PLAIN-SECRET", "HASH-SECRET-VALUE",
                   "LOCAL-HASH-SECRET", "AGENT-STATUS-SECRET",
                   "MODEL-EXTRA-SECRET")
        srv = self._server(
            "srv-sec",
            agent_token="TOK-PLAIN-SECRET",
            agent_token_hash="HASH-SECRET-VALUE",
            domains={
                "IMG": {"enabled": True, "managed": True,
                        "models": {"qwen": {
                            "gpus": [0], "workers": 1, "cards": 1,
                            "api_token": "MODEL-EXTRA-SECRET"}}},
            },
        )
        self._set_servers(srv)
        imagehub._settings["local_agent_token_hash"] = "LOCAL-HASH-SECRET"
        self._agent("srv-sec", True, [0], token="AGENT-STATUS-SECRET")
        snap = imagehub._cluster_observation_snapshot()
        dumped = json.dumps(snap, ensure_ascii=False, sort_keys=True)
        for secret in secrets:
            self.assertNotIn(secret, dumped)
        self.assertNotIn("agent_token", dumped)
        self.assertNotIn("token_hash", dumped)
        # 额外非形状字段不随 models 原样外泄
        shape = self._shape_map(snap)[("srv-sec", "IMG")]
        self.assertNotIn("api_token", shape["models"]["qwen"])

        with mock.patch.object(imagehub, "_require_admin", return_value=None), \
                mock.patch.object(imagehub, "_cluster_managed",
                                  return_value=[0]):
            r = TestClient(imagehub.app).get("/api/cluster/status")
        self.assertEqual(r.status_code, 200, r.text)
        for secret in secrets:
            self.assertNotIn(secret, r.text)

    def test_snapshot_is_read_only_no_control_or_settings_write(self):
        self._set_servers(self._server(
            "srv-a",
            domains={"IMG": {"enabled": True, "managed": True,
                             "models": {"qwen": {"gpus": [0],
                                                 "workers": 1}}}}))
        self._agent("srv-a", True, [0, 1])
        self._lease("lease-a", "srv-a", "IMG", [0],
                    expires_at=time.time() + 600)
        imagehub._cluster_waiters.append({
            "id": "req-1", "server_id": "srv-a", "domain": "VID",
            "gpus": {1}, "workers": 1, "mem": 64,
            "enqueued_at": time.time(), "lease": None, "ttl_s": 60})
        imagehub._cluster_status[("srv-a", "IMG")] = {
            "server_id": "srv-a", "domain": "IMG", "lease_id": "lease-a",
            "epoch": 1, "active_jobs": 1, "queue_depth": 2,
            "loaded": '["qwen"]', "gpu_usage": '{"0": 1024}',
            "updated": time.time()}
        leases_before = copy.deepcopy(imagehub._cluster_leases)
        waiters_before = copy.deepcopy(imagehub._cluster_waiters)
        servers_before = copy.deepcopy(imagehub._settings["servers"])

        forbidden = [
            "_cluster_acquire", "_cluster_release_locked", "_cluster_grant",
            "_cluster_write_lease", "_cluster_dispatch_waiters_locked",
            "_save_settings", "_save_servers", "_cluster_sweep_loop",
        ]
        patches = [
            mock.patch.object(imagehub, name,
                              side_effect=AssertionError(name + " called"))
            for name in forbidden
        ]
        for p in patches:
            p.start()
        try:
            snap = imagehub._cluster_observation_snapshot()
            with mock.patch.object(imagehub, "_require_admin",
                                   return_value=None), \
                    mock.patch.object(imagehub, "_cluster_managed",
                                      return_value=[0, 1]):
                r = TestClient(imagehub.app).get("/api/cluster/status")
            self.assertEqual(r.status_code, 200, r.text)
        finally:
            for p in reversed(patches):
                p.stop()

        self.assertEqual(imagehub._cluster_leases, leases_before)
        self.assertEqual(imagehub._cluster_waiters, waiters_before)
        self.assertEqual(imagehub._settings["servers"], servers_before)
        # 快照副本与内存态隔离
        self.assertEqual(len(snap["waiting"]), 1)
        self.assertEqual(snap["waiting"][0]["gpus"], [1])
        self.assertEqual(snap["waiting"][0]["domain"], "VID")
        self.assertEqual(snap["waiting"][0]["position"], 1)
        self.assertEqual(snap["domains"][0]["loaded"], ["qwen"])
        self.assertEqual(snap["domains"][0]["gpu_usage"], {"0": 1024})
        snap["waiting"][0]["gpus"].append(99)
        snap["domains"][0]["loaded"].append("zimage")
        self.assertEqual(imagehub._cluster_waiters[0]["gpus"], {1})
        self.assertEqual(
            imagehub._cluster_status[("srv-a", "IMG")]["loaded"],
            '["qwen"]')

    def test_snapshot_waiting_skips_granted_and_marks_position(self):
        self._set_servers(self._server("srv-a"))
        now = time.time()
        imagehub._cluster_waiters.extend([
            {"id": "req-granted", "server_id": "srv-a", "domain": "IMG",
             "gpus": {0}, "workers": 1, "mem": 0, "enqueued_at": now,
             "lease": {"lease_id": "lease-x"}, "ttl_s": 60},
            {"id": "req-wait", "server_id": "srv-a", "domain": "VID",
             "gpus": {1}, "workers": 2, "mem": 32,
             "enqueued_at": now + 1, "lease": None, "ttl_s": 60},
        ])
        snap = imagehub._cluster_observation_snapshot()
        self.assertEqual([w["id"] for w in snap["waiting"]], ["req-wait"])
        self.assertEqual(snap["waiting"][0]["position"], 2)
        self.assertEqual(snap["waiting"][0]["mem_budget_mb"], 32)
        self.assertEqual(snap["waiting"][0]["workers"], 2)

    def test_api_status_adds_slots_and_shapes_backward_compatible(self):
        self._set_servers(
            self._server("srv-idle", domains={
                "IMG": {"enabled": True, "managed": True,
                        "models": {"qwen": {"gpus": [1], "workers": 1}}},
            }),
            self._server("srv-held"),
        )
        self._agent("srv-idle", True, [0, 1])
        self._agent("srv-held", True, [0])
        self._lease("lease-held", "srv-held", "VID", [0],
                    expires_at=time.time() + 600)
        with mock.patch.object(imagehub, "_require_admin", return_value=None), \
                mock.patch.object(imagehub, "_cluster_managed",
                                  side_effect=lambda sid: [0, 1]):
            r = TestClient(imagehub.app).get("/api/cluster/status")
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        for key in ("ok", "servers", "domains", "slots", "shapes"):
            self.assertIn(key, d)
        # 旧 servers 字段保持原口径：只含 local 与有活动租约/等待的服务器
        self.assertIn("local", d["servers"])
        self.assertIn("srv-held", d["servers"])
        self.assertNotIn("srv-idle", d["servers"])
        # 新 slots/shapes 覆盖无租约的已配置服务器
        slot_map = {(s["server_id"], s["gpu"]): s for s in d["slots"]}
        self.assertIn(("srv-idle", 0), slot_map)
        self.assertEqual(slot_map[("srv-idle", 0)]["state"], "free")
        self.assertEqual(slot_map[("srv-held", 0)]["holder"], "VID")
        shape_map = {(s["server_id"], s["domain"]): s for s in d["shapes"]}
        self.assertIn(("srv-idle", "IMG"), shape_map)
        self.assertEqual(shape_map[("srv-idle", "IMG")]
                         ["models"]["qwen"]["gpus"], [1])

    def test_local_shapes_and_reserved_slots_present(self):
        imagehub._settings.update({
            "local_domains": {"IMG": True},
            "img_models": {"qwen": {"gpus": [0], "workers": 1,
                                    "cards": 1}},
            "reserved_gpus": [1],
        })
        self._agent("local", True, [0, 1])
        snap = imagehub._cluster_observation_snapshot()
        shapes = self._shape_map(snap)
        self.assertIn(("local", "IMG"), shapes)
        img = shapes[("local", "IMG")]
        self.assertEqual(img["source"], "local")
        self.assertTrue(img["enabled"])
        self.assertEqual(img["models"]["qwen"]["gpus"], [0])
        slots = self._slot_map(snap)
        self.assertEqual(slots[("local", 0)]["state"], "free")
        self.assertEqual(slots[("local", 1)]["state"], "reserved")
        self.assertTrue(slots[("local", 1)]["reserved"])


if __name__ == "__main__":
    unittest.main()
