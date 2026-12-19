"""GPU 卡池 P0a Task 1 与 P0b Task 2：只读槽位/形状快照与 server_time 测试（0.39.60/0.39.65）。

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
            prefix="imagehub-cluster-obs-case-",
            ignore_cleanup_errors=True)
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
        srv = (imagehub._agent_local_cfg() if str(sid) == "local"
               else imagehub._server_cfg_by_id(sid))
        st = {
            "online": bool(online),
            "gpus": [{"index": int(g)} for g in gpus],
            "managed_gpus": [int(g) for g in gpus],
            "checked": time.time(),
        }
        if srv:
            st.update({"address": str(srv.get("address") or ""),
                       "agent_port": imagehub._agent_port(srv),
                       "config_epoch": imagehub._server_config_epoch(srv)})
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

    def test_unknown_lease_is_not_listed_as_free_gpu(self):
        self._set_servers(self._server("srv-a"))
        self._lease("lease-unknown", "srv-a", "TTS", [0], state="unknown",
                    expires_at=time.time() - 1)
        with mock.patch.object(imagehub, "_require_admin", return_value=None), \
                mock.patch.object(imagehub, "_cluster_managed",
                                  side_effect=lambda sid: [0, 1]):
            r = TestClient(imagehub.app).get("/api/cluster/status")
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()["servers"]["srv-a"]
        self.assertEqual(d["free_gpus"], [1])
        self.assertEqual(d["leases"], [])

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

    def test_group_id_in_snapshot_and_status_observation(self):
        """0.39.82：租约/waiter 观测与 /api/cluster/status 返回 group_id；旧无字段归 default。"""
        self._set_servers(self._server("srv-a"))
        self._agent("srv-a", True, [0, 1])
        default_lease = self._lease(
            "lease-default", "srv-a", "IMG", [0],
            expires_at=time.time() + 600)
        grouped = self._lease(
            "lease-grouped", "srv-a", "VID", [1],
            expires_at=time.time() + 600)
        grouped["group_id"] = "gpu-vid-1"
        now = time.time()
        imagehub._cluster_waiters.extend([
            {"id": "req-grouped", "server_id": "srv-a", "domain": "TTS",
             "gpus": {0}, "workers": 1, "mem": 0, "enqueued_at": now,
             "lease": None, "ttl_s": 60, "group_id": "gpu-tts-1"},
            {"id": "req-legacy", "server_id": "srv-a", "domain": "ASR",
             "gpus": {1}, "workers": 1, "mem": 0, "enqueued_at": now + 0.1,
             "lease": None, "ttl_s": 60},
        ])
        snap = imagehub._cluster_observation_snapshot()
        leases = {l["lease_id"]: l for l in snap["leases"]}
        self.assertEqual(leases["lease-default"]["group_id"], "default")
        self.assertEqual(leases["lease-grouped"]["group_id"], "gpu-vid-1")
        waiting = {w["id"]: w for w in snap["waiting"]}
        self.assertEqual(waiting["req-grouped"]["group_id"], "gpu-tts-1")
        self.assertEqual(waiting["req-legacy"]["group_id"], "default")

        with mock.patch.object(imagehub, "_require_admin", return_value=None), \
                mock.patch.object(imagehub, "_cluster_managed",
                                  side_effect=lambda sid: [0, 1]):
            r = TestClient(imagehub.app).get("/api/cluster/status")
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        status_leases = {l["lease_id"]: l
                         for l in d["servers"]["srv-a"]["leases"]}
        self.assertEqual(status_leases["lease-default"]["group_id"],
                         "default")
        self.assertEqual(status_leases["lease-grouped"]["group_id"],
                         "gpu-vid-1")
        status_waiting = {w["domain"]: w
                          for w in d["servers"]["srv-a"]["waiting"]}
        self.assertEqual(status_waiting["TTS"]["group_id"], "gpu-tts-1")
        self.assertEqual(status_waiting["ASR"]["group_id"], "default")
        # 只读观测不得改写内存租约/waiter
        self.assertEqual(default_lease["gpus"], {0})
        self.assertEqual(grouped["gpus"], {1})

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

    def test_api_status_adds_server_time_without_changing_legacy_fields(self):
        """GET /api/cluster/status 仅新增 server_time=服务端 time.time()，旧字段不变。"""
        self._set_servers(self._server("srv-a", domains={
            "IMG": {"enabled": True, "managed": True,
                    "models": {"qwen": {"gpus": [0], "workers": 1}}}}))
        self._lease("lease-a", "srv-a", "IMG", [0],
                    expires_at=time.time() + 600)
        with mock.patch.object(imagehub, "_require_admin", return_value=None), \
                mock.patch.object(imagehub, "_cluster_managed",
                                  side_effect=lambda sid: [0, 1]), \
                mock.patch.object(imagehub.time, "time",
                                  return_value=1765767890.125):
            r = TestClient(imagehub.app).get("/api/cluster/status")
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["server_time"], 1765767890.125)
        self.assertEqual(
            set(d.keys()),
            {"ok", "servers", "domains", "slots", "shapes", "server_time"})
        # 旧字段结构/语义不变
        self.assertEqual(d["servers"]["srv-a"]["managed_gpus"], [0, 1])
        self.assertEqual(d["servers"]["srv-a"]["free_gpus"], [1])
        self.assertEqual(
            d["servers"]["srv-a"]["leases"][0]["lease_id"], "lease-a")
        self.assertIn("local", d["servers"])
        self.assertTrue(d["ok"])
        # server_time 只读展示，不改变租约/队列/心跳状态
        self.assertTrue(imagehub._cluster_leases)
        self.assertEqual(imagehub._cluster_waiters, [])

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

    def test_center_local_shapes_skipped_and_local_not_schedulable(self):
        """center 角色本机历史配置不再投影为 shapes，local 标记不可调度。"""
        imagehub._settings.update({
            "local_domains": {"IMG": True},
            "img_models": {"qwen": {"gpus": [0], "workers": 1,
                                    "cards": 1}},
        })
        self._agent("local", True, [0, 1])
        with mock.patch.object(imagehub, "APP_ROLE", "center"):
            snap = imagehub._cluster_observation_snapshot()
            shapes = self._shape_map(snap)
            self.assertNotIn(("local", "IMG"), shapes)
            with mock.patch.object(imagehub, "_require_admin",
                                   return_value=None):
                r = TestClient(imagehub.app).get("/api/servers")
            self.assertEqual(r.status_code, 200, r.text)
            local = next(s for s in r.json()["servers"]
                         if s.get("id") == "local")
            self.assertEqual(local.get("role"), "center")
            self.assertIs(local.get("schedulable"), False)
        # 非 center 角色（standalone/node）仍保留本机 shapes 与可调度标记
        with mock.patch.object(imagehub, "APP_ROLE", "standalone"):
            snap = imagehub._cluster_observation_snapshot()
            self.assertIn(("local", "IMG"), self._shape_map(snap))
            with mock.patch.object(imagehub, "_require_admin",
                                   return_value=None):
                r = TestClient(imagehub.app).get("/api/servers")
            local = next(s for s in r.json()["servers"]
                         if s.get("id") == "local")
            self.assertEqual(local.get("role"), "standalone")
            self.assertIs(local.get("schedulable"), True)

    def test_local_shapes_include_ocr_and_paddleocr_without_gpu_derivation(self):
        """本机 shapes 补齐 OCR/PADDLEOCR 只读域，models 为空且不推导 GPU。"""
        imagehub._settings.update({
            "local_domains": {"IMG": False, "OCR": False,
                              "PADDLEOCR": True},
            "img_models": {"qwen": {"gpus": [0], "workers": 1,
                                    "cards": 1}},
            "reserved_gpus": [],
        })
        self._agent("local", True, [0, 1])
        snap = imagehub._cluster_observation_snapshot()
        shapes = self._shape_map(snap)
        self.assertIn(("local", "OCR"), shapes)
        self.assertIn(("local", "PADDLEOCR"), shapes)
        ocr = shapes[("local", "OCR")]
        paddle = shapes[("local", "PADDLEOCR")]
        self.assertEqual(ocr["source"], "local")
        self.assertEqual(paddle["source"], "local")
        self.assertFalse(ocr["enabled"])
        self.assertTrue(paddle["enabled"])
        self.assertTrue(ocr["managed"])
        self.assertTrue(paddle["managed"])
        self.assertEqual(ocr["models"], {})
        self.assertEqual(paddle["models"], {})
        for shape in (ocr, paddle):
            self.assertNotIn("gpus", shape)
            self.assertNotIn("workers", shape)
            self.assertNotIn("cards", shape)
        # 其它本机域形状仍保留，不因拆分出错
        self.assertIn(("local", "IMG"), shapes)
        self.assertFalse(shapes[("local", "IMG")]["enabled"])
        self.assertEqual(
            shapes[("local", "IMG")]["models"]["qwen"]["gpus"], [0])

    def test_gpu_negative_values_skipped_in_readonly_sanitizer(self):
        """只读 GPU 清洗跳过负整数（状态/保留/缓存/租约/waiter）。"""
        self.assertEqual(
            imagehub._cluster_gpu_int_list(
                [-1, 0, "-2", 1, True, "x", 2.9]),
            [0, 1, 2])
        self.assertEqual(imagehub._cluster_gpu_int_list(
            [{"index": -3}, {"index": 1}, {"index": -1}]), [1])
        self._set_servers(self._server(
            "srv-neg", gpus_cached=[-5, 0], reserved_gpus=[-6, 2]))
        self._agent("srv-neg", gpus=(-1, 0, -2, 2))
        self._lease("lease-neg", "srv-neg", "IMG", [-3, 1],
                    expires_at=time.time() + 600)
        imagehub._cluster_waiters.append({
            "id": "w-neg", "server_id": "srv-neg", "domain": "VID",
            "gpus": {-4, 1}, "workers": 1, "mem": 0,
            "enqueued_at": time.time(), "lease": None, "ttl_s": 60})
        snap = imagehub._cluster_observation_snapshot()
        for slot in snap["slots"]:
            self.assertGreaterEqual(slot["gpu"], 0, slot)
        for lease in snap["leases"]:
            self.assertTrue(all(g >= 0 for g in lease["gpus"]), lease)
        self.assertEqual(snap["waiting"][0]["gpus"], [1])
        slots = self._slot_map(snap)
        self.assertIn(("srv-neg", 0), slots)
        self.assertIn(("srv-neg", 1), slots)
        self.assertIn(("srv-neg", 2), slots)
        self.assertNotIn(("srv-neg", -1), slots)
        self.assertNotIn(("srv-neg", -2), slots)


# ============================================================================
# P0a 行为基线（Task 4）：对比 P0a 改造前（7281775）保存的真实调用序列。
# 基线 fixture 由改造前 app.py 通过真实函数 + mock 外部副作用生成；
# 当前实现无论是否穿插只读观测刷新，均必须与基线逐项完全一致。
# ============================================================================
import types  # noqa: E402

import queue_sched  # noqa: E402

P0A_BASELINE = json.loads(r"""{"forward":[["no_domain",[null,null,""]],["no_targets",[null,null,""]],["no_server",["ERR","no_server","srv-a"]],["img_ok",["http://10.0.0.10:5578/agent/proxy/5569","tok","srv-a"]],["vid_ok",["http://10.0.0.10:5578/agent/proxy/5569","tok","srv-a"]],["tts_ok",["http://10.0.0.10:5578/agent/proxy/5569","tok","srv-a"]],["drain",["ERR","server_draining","srv-a"]],["domain_disabled",["ERR","domain_disabled","srv-a"]],["no_address",["ERR","no_address","srv-a"]],["disabled_server",["ERR","no_server","srv-a"]],["no_token",["ERR","no_agent_token","srv-a"]],["url_shortcut",["https://center.example","domtok","srv-a"]]],"lease":{"admin":[["http","acquire_img",200],["body","acquire_img",{"epoch":1,"gpus":[0],"group_id":"default","lease_id":"lease-000000000001","mem_budget_mb":0,"workers":1}],["http","acquire_img_reuse",200],["body","acquire_img_reuse",{"epoch":1,"gpus":[0],"group_id":"default","lease_id":"lease-000000000001","mem_budget_mb":0,"workers":1}],["http","acquire_img_shape_mismatch",400],["body","acquire_img_shape_mismatch",{"detail":"同组已有租约但形状不一致"}],["http","acquire_img_group2",200],["body","acquire_img_group2",{"epoch":2,"gpus":[1],"group_id":"img-g2","lease_id":"lease-000000000002","mem_budget_mb":0,"workers":1}],["http","renew_img",200],["body","renew_img",{"ok":true}],["http","acquire_vid_conflict",504],["body","acquire_vid_conflict",{"detail":"等待 GPU 租约超时"}],["http","acquire_vid_other_card",200],["body","acquire_vid_other_card",{"epoch":3,"gpus":[2],"group_id":"default","lease_id":"lease-000000000004","mem_budget_mb":0,"workers":1}],["http","release_img",200],["body","release_img",{"ok":true}],["http","release_img_again",404],["body","release_img_again",{"detail":"租约不存在或已释放"}],["http","renew_vid",200],["body","renew_vid",{"ok":true}],["http","release_vid",200],["body","release_vid",{"ok":true}],["http","renew_released",404],["body","renew_released",{"detail":"租约不存在或已释放"}],["writes",[["write","lease-000000000001","active",[0],1,0,1],["write","lease-000000000001","active",[0],1,0,1],["write","lease-000000000002","active",[1],1,0,2],["write","lease-000000000001","active",[0],1,0,1],["write","lease-000000000004","active",[2],1,0,3],["write","lease-000000000001","released",[0],1,0,1],["write","lease-000000000004","active",[2],1,0,3],["write","lease-000000000004","released",[2],1,0,3]]]],"node":[["http","node_acquire",200],["body","node_acquire",{"epoch":1,"gpus":[0],"group_id":"default","lease_id":"lease-000000000001","server_id":"srv-a","workers":1}],["http","node_renew",200],["body","node_renew",{"ok":true}],["http","node_renew_bad_epoch",409],["body","node_renew_bad_epoch",{"detail":"epoch 不匹配"}],["http","node_release",200],["body","node_release",{"ok":true}],["http","node_release_again",404],["body","node_release_again",{"detail":"租约不存在或已释放"}],["writes",[["write","lease-000000000001","active",[0],1,0,1],["write","lease-000000000001","active",[0],1,0,1],["write","lease-000000000001","released",[0],1,0,1]]]]},"model":{"comfy":[["stop","qwen"],["stop","zimage"],["stop","moss"],["stop","edit"],["stop","h3"],["stop","h3t"],["stop","h3v"],["stop","h3v2"],["stop","h3ray"],["stop","k6"],["stop","k6b"],["stop","k6c"],["stop","k6d"],["save_state",null],["ensure_comfy"],["comfy_post","/free",{"free_memory":true,"unload_models":true}],["sleep",3],["apply_devices","qwen"],["submit_wait"],["result",{"duration":1.0,"image":"out.png","model":"qwen","seed":1,"size":"64x64","status":"ok"},"qwen"],["stop","qwen"],["stop","zimage"],["stop","moss"],["stop","edit"],["stop","h3"],["stop","h3t"],["stop","h3v"],["stop","h3v2"],["stop","h3ray"],["stop","k6"],["stop","k6b"],["stop","k6c"],["stop","k6d"],["save_state",null],["ensure_comfy"],["apply_devices","qwen"],["submit_wait"],["result",{"duration":1.0,"image":"out.png","model":"qwen","seed":1,"size":"64x64","status":"ok"},"qwen"],["stop","qwen"],["stop","zimage"],["stop","moss"],["stop","edit"],["stop","h3"],["stop","h3t"],["stop","h3v"],["stop","h3v2"],["stop","h3ray"],["stop","k6"],["stop","k6b"],["stop","k6c"],["stop","k6d"],["save_state",null],["ensure_comfy"],["comfy_post","/free",{"free_memory":true,"unload_models":true}],["sleep",3],["apply_devices","zimage"],["submit_wait"],["result",{"duration":1.0,"image":"out.png","model":"zimage","seed":2,"size":"64x64","status":"ok"},"zimage"]],"direct":[["config_refresh"],["asr_release"],["stop","zimage"],["stop","moss"],["stop","edit"],["stop","h3"],["stop","h3t"],["stop","h3v"],["stop","h3v2"],["stop","h3ray"],["stop","k6"],["stop","k6b"],["stop","k6c"],["stop","k6d"],["start","qwen"],["save_state","qwen"],["state","qwen",1],["config_refresh"],["asr_release"],["state","qwen",2],["state","qwen",1],["state","qwen",0],["config_refresh"],["asr_release"],["stop","qwen"],["stop","moss"],["stop","edit"],["stop","h3"],["stop","h3t"],["stop","h3v"],["stop","h3v2"],["stop","h3ray"],["stop","k6"],["stop","k6b"],["stop","k6c"],["stop","k6d"],["start","zimage"],["save_state","zimage"],["state","zimage",1],["state","zimage",0]]},"queue":[{"admitted":["a0","a1","b1","b2","c1"],"events":[["submit","a0","A","waiting",0],["d1","dispatch",true,"A",0,0,{"A":[1,0]}],["submit","a1","A","waiting",0],["submit","b1","B","waiting",0],["submit","b2","B","waiting",1],["submit","c1","C","waiting",0],["d2","dispatch",false,"A",4,0,{"A":[1,1],"B":[0,2],"C":[0,1]}],["release","a0","released"],["d3","dispatch",true,"A",3,0,{"A":[1,0],"B":[0,2],"C":[0,1]}],["release","a1","released"],["d4","dispatch",true,"B",2,0,{"A":[0,0],"B":[1,1],"C":[0,1]}],["release","b1","released"],["d5","dispatch",true,"B",1,0,{"A":[0,0],"B":[1,0],"C":[0,1]}],["release","b2","released"],["d6","dispatch",true,"C",0,0,{"A":[0,0],"B":[0,0],"C":[1,0]}],["release","c1","released"],["d7","dispatch",false,"A",0,0,{"A":[0,0],"B":[0,0],"C":[0,0]}]],"name":"q1"},{"admitted":["c1","c2","c3","b1","b2"],"events":[["submit","b1","B","waiting",0],["submit","b2","B","waiting",1],["submit","c1","C","waiting",0],["submit","c2","C","waiting",1],["submit","c3","C","waiting",2],["d1","dispatch",true,"C",4,0,{"B":[0,2],"C":[1,2]}],["d2","dispatch",false,"C",4,0,{"B":[0,2],"C":[1,2]}],["release","c1","released"],["d3","dispatch",true,"C",3,0,{"B":[0,2],"C":[1,1]}],["release","c2","released"],["d4","dispatch",true,"C",2,0,{"B":[0,2],"C":[1,0]}],["release","c3","released"],["d5","dispatch",true,"B",1,0,{"B":[1,1],"C":[0,0]}],["release","b1","released"],["d6","dispatch",true,"B",0,0,{"B":[1,0],"C":[0,0]}],["release","b2","released"],["d7","dispatch",false,null,0,0,{"B":[0,0],"C":[0,0]}]],"name":"q2"},{"admitted":["a1","b1"],"events":[["submit","b1","B","waiting",0],["d1","dispatch",false,"A",1,5000,{"B":[0,1]}],["clock",4.0],["d2","dispatch",false,"A",1,1000,{"B":[0,1]}],["submit","a1","A","waiting",0],["d3","dispatch",true,"A",1,0,{"A":[1,0],"B":[0,1]}],["release","a1","released"],["d4","dispatch",false,"A",1,5000,{"A":[0,0],"B":[0,1]}],["clock",8.0],["d5","dispatch",false,"A",1,1000,{"A":[0,0],"B":[0,1]}],["clock",9.0],["d6","dispatch",true,"B",0,0,{"A":[0,0],"B":[1,0]}]],"name":"q3"}]}""")


# Task10：受管域不再按 domain_targets/DOMAIN_URL 静态转发，而是返回 PLACE 标记
# 由中心放置器自动选 server/group；非托管 /api/status 保持本地/DOMAIN_URL 语义。
P0A_BASELINE["forward"] = [
    [name, ([None, None, ""] if name == "no_domain"
            else ["PLACE", None, ""])]
    for name, _ in P0A_BASELINE["forward"]
]


class P0aBehaviorBaselineTests(_TempDBTestCase):
    # ---- _forward_target ----
    def _run_forward(self, observe=False):
        srv = {"id": "srv-a", "address": "10.0.0.10", "agent_port": 5578,
               "enabled": True, "drain": False,
               "domains": {"IMG": {"enabled": True},
                           "VID": {"enabled": True},
                           "TTS": {"enabled": True}}}

        def srv_variant(**kw):
            x = json.loads(json.dumps(srv))
            x.update(kw)
            return x

        cases = [
            ("no_domain", "/api/status", {}),
            ("no_targets", "/v1/images/generations", {}),
            ("no_server", "/v1/images/generations",
             {"domain_targets": {"IMG": "srv-a"}}),
            ("img_ok", "/v1/images/generations",
             {"domain_targets": {"IMG": "srv-a"}, "servers": [srv]}),
            ("vid_ok", "/api/video/jobs/abc",
             {"domain_targets": {"VID": "srv-a"}, "servers": [srv]}),
            ("tts_ok", "/v1/audio/speech",
             {"domain_targets": {"TTS": "srv-a"}, "servers": [srv]}),
            ("drain", "/v1/images/generations",
             {"domain_targets": {"IMG": "srv-a"},
              "servers": [srv_variant(drain=True)]}),
            ("domain_disabled", "/v1/images/generations",
             {"domain_targets": {"IMG": "srv-a"},
              "servers": [srv_variant(
                  domains={"IMG": {"enabled": False}})]}),
            ("no_address", "/v1/images/generations",
             {"domain_targets": {"IMG": "srv-a"},
              "servers": [srv_variant(address="")]}),
            ("disabled_server", "/v1/images/generations",
             {"domain_targets": {"IMG": "srv-a"},
              "servers": [srv_variant(enabled=False)]}),
            ("no_token", "/v1/images/generations",
             {"domain_targets": {"IMG": "srv-a"}, "servers": [srv]}),
            ("url_shortcut", "/v1/images/generations",
             {"domain_targets": {"IMG": "srv-a"},
              "servers": [srv_variant(address="https://center.example:5578")]}),
        ]
        out = []
        for name, path, cfg in cases:
            tokens = {"srv-a": "tok"} if name != "no_token" else {}
            durl = "https://center.example" if name == "url_shortcut" else ""
            dtok = "domtok" if name == "url_shortcut" else ""
            if observe:
                imagehub._cluster_observation_snapshot()
            with mock.patch.dict(imagehub._settings, cfg, clear=True), \
                    mock.patch.object(imagehub, "_fwd_tokens",
                                      return_value=tokens), \
                    mock.patch.object(imagehub, "DOMAIN_URL", durl), \
                    mock.patch.object(imagehub, "DOMAIN_TOKEN", dtok):
                res = list(imagehub._forward_target(path))
            if observe:
                with mock.patch.object(imagehub, "_require_admin",
                                       return_value=None), \
                        mock.patch.object(imagehub, "_cluster_managed",
                                          side_effect=lambda sid: [0, 1]):
                    TestClient(imagehub.app).get("/api/cluster/status")
                imagehub._cluster_observation_snapshot()
            out.append([name, res])
        return out

    def test_p0a_baseline_forward_target_unchanged_by_observation(self):
        plain = self._run_forward(False)
        observed = self._run_forward(True)
        self.assertEqual(plain, P0A_BASELINE["forward"])
        self.assertEqual(observed, P0A_BASELINE["forward"])

    # ---- acquire / release / renew ----
    def _run_lease(self, observe=False):
        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_status.clear()
        with imagehub._agent_status_lock:
            imagehub._agent_status.clear()
        events = []
        writes = []
        ids = iter(range(1, 100))

        def fake_uuid():
            n = next(ids)
            return types.SimpleNamespace(hex="%012d" % n)

        def rec_write(lease):
            writes.append(["write", lease["lease_id"], lease["state"],
                           sorted(lease["gpus"]), lease["workers"],
                           lease["mem_budget_mb"], lease["epoch"]])

        def obs():
            if not observe:
                return
            imagehub._cluster_observation_snapshot()
            with mock.patch.object(imagehub, "_require_admin",
                                   return_value=None), \
                    mock.patch.object(imagehub, "_cluster_managed",
                                      side_effect=lambda sid: [0, 1, 2]):
                TestClient(imagehub.app).get("/api/cluster/status")

        srv = {"id": "srv-a", "address": "10.0.0.10", "enabled": True,
               "drain": False,
               "domains": {"IMG": {"enabled": True},
                           "VID": {"enabled": True},
                           "TTS": {"enabled": True}}}
        with mock.patch.dict(imagehub._settings,
                             {"servers": [srv], "domain_targets": {}},
                             clear=True), \
                mock.patch.object(imagehub, "_require_admin",
                                  return_value=None), \
                mock.patch.object(imagehub, "_cluster_managed",
                                  side_effect=lambda sid: [0, 1, 2]), \
                mock.patch.object(imagehub, "_cluster_write_lease",
                                  side_effect=rec_write), \
                mock.patch.object(imagehub, "uuid") as uuid_mod:
            uuid_mod.uuid4.side_effect = fake_uuid
            client = TestClient(imagehub.app)

            def post(label, path, body, expect=200):
                obs()
                r = client.post(path, json=body)
                events.append(["http", label, r.status_code])
                try:
                    data = r.json()
                except Exception:
                    data = None
                if isinstance(data, dict) and "lease_id" in data:
                    events.append(["body", label, {
                        k: data.get(k) for k in
                        ("lease_id", "epoch", "group_id", "gpus", "workers",
                         "mem_budget_mb")}])
                elif isinstance(data, dict) and "expires_at" in data:
                    events.append(["body", label, {"ok": data.get("ok")}])
                elif isinstance(data, dict):
                    events.append(["body", label, data])
                obs()
                self.assertEqual(r.status_code, expect, (label, r.text))
                return data if isinstance(data, dict) else None

            l1 = post("acquire_img", "/api/cluster/acquire", {
                "server_id": "srv-a", "domain": "IMG", "gpus": [0],
                "workers": 1, "ttl_s": 300, "wait_s": 0})
            post("acquire_img_reuse", "/api/cluster/acquire", {
                "server_id": "srv-a", "domain": "IMG", "gpus": [0],
                "workers": 1, "ttl_s": 300, "wait_s": 0})
            # 0.39.82：同组不可变，形状变化必须原子 400，不再自动扩容。
            post("acquire_img_shape_mismatch", "/api/cluster/acquire", {
                "server_id": "srv-a", "domain": "IMG", "gpus": [0, 1],
                "workers": 2, "mem_budget_mb": 64, "ttl_s": 300,
                "wait_s": 0}, expect=400)
            post("acquire_img_group2", "/api/cluster/acquire", {
                "server_id": "srv-a", "domain": "IMG", "gpus": [1],
                "workers": 1, "ttl_s": 300, "wait_s": 0,
                "group_id": "img-g2"})
            post("renew_img", "/api/cluster/renew", {
                "lease_id": l1["lease_id"], "domain": "IMG",
                "epoch": l1["epoch"], "ttl_s": 600})
            # wait_s=-1：admin 入口用 `wait_s or 30`，0 会退回 30s；
            # -1 使其立即走 _cluster_acquire 的 timeout 分支，保持基线事件不变。
            post("acquire_vid_conflict", "/api/cluster/acquire", {
                "server_id": "srv-a", "domain": "VID", "gpus": [0],
                "workers": 1, "ttl_s": 300, "wait_s": -1}, expect=504)
            l2 = post("acquire_vid_other_card", "/api/cluster/acquire", {
                "server_id": "srv-a", "domain": "VID", "gpus": [2],
                "workers": 1, "ttl_s": 300, "wait_s": 0})
            post("release_img", "/api/cluster/release", {
                "lease_id": l1["lease_id"], "domain": "IMG",
                "epoch": l1["epoch"]})
            post("release_img_again", "/api/cluster/release", {
                "lease_id": l1["lease_id"], "domain": "IMG",
                "epoch": l1["epoch"]}, expect=404)
            post("renew_vid", "/api/cluster/renew", {
                "lease_id": l2["lease_id"], "domain": "VID",
                "epoch": l2["epoch"], "ttl_s": 400})
            post("release_vid", "/api/cluster/release", {
                "lease_id": l2["lease_id"], "domain": "VID",
                "epoch": l2["epoch"]})
            post("renew_released", "/api/cluster/renew", {
                "lease_id": l2["lease_id"], "domain": "VID",
                "epoch": l2["epoch"], "ttl_s": 400}, expect=404)
            events.append(["writes", list(writes)])

        imagehub._cluster_leases.clear()
        imagehub._cluster_waiters.clear()
        imagehub._cluster_epoch.clear()
        imagehub._cluster_status.clear()
        events2 = []
        writes2 = []
        ids2 = iter(range(1, 100))

        def fake_uuid2():
            n = next(ids2)
            return types.SimpleNamespace(hex="%012d" % n)

        def rec_write2(lease):
            writes2.append(["write", lease["lease_id"], lease["state"],
                            sorted(lease["gpus"]), lease["workers"],
                            lease["mem_budget_mb"], lease["epoch"]])

        with mock.patch.dict(imagehub._settings,
                             {"servers": [srv], "domain_targets": {}},
                             clear=True), \
                mock.patch.object(imagehub, "_node_lease_auth",
                                  return_value="srv-a"), \
                mock.patch.object(imagehub, "_cluster_managed",
                                  side_effect=lambda sid: [0, 1, 2]), \
                mock.patch.object(imagehub, "_cluster_write_lease",
                                  side_effect=rec_write2), \
                mock.patch.object(imagehub, "uuid") as uuid_mod2:
            uuid_mod2.uuid4.side_effect = fake_uuid2
            client = TestClient(imagehub.app)

            def post2(label, path, body, expect=200):
                obs()
                r = client.post(path, json=body)
                events2.append(["http", label, r.status_code])
                data = r.json() if r.content else None
                if isinstance(data, dict) and "lease_id" in data:
                    events2.append(["body", label, {
                        k: data.get(k) for k in
                        ("lease_id", "epoch", "server_id", "group_id",
                         "gpus", "workers")}])
                elif isinstance(data, dict) and "expires_at" in data:
                    events2.append(["body", label, {"ok": data.get("ok")}])
                elif isinstance(data, dict):
                    events2.append(["body", label, data])
                obs()
                self.assertEqual(r.status_code, expect, (label, r.text))
                return data if isinstance(data, dict) else None

            ln = post2("node_acquire", "/api/cluster/lease/acquire", {
                "domain": "TTS", "gpus": [0], "workers": 1,
                "ttl_s": 300, "wait_s": 0})
            post2("node_renew", "/api/cluster/lease/renew", {
                "lease_id": ln["lease_id"], "domain": "TTS",
                "epoch": ln["epoch"], "ttl_s": 900})
            post2("node_renew_bad_epoch", "/api/cluster/lease/renew", {
                "lease_id": ln["lease_id"], "domain": "TTS",
                "epoch": ln["epoch"] + 1, "ttl_s": 900}, expect=409)
            post2("node_release", "/api/cluster/lease/release", {
                "lease_id": ln["lease_id"], "domain": "TTS",
                "epoch": ln["epoch"]})
            post2("node_release_again", "/api/cluster/lease/release", {
                "lease_id": ln["lease_id"], "domain": "TTS",
                "epoch": ln["epoch"]}, expect=404)
            events2.append(["writes", list(writes2)])
        return {"admin": events, "node": events2}

    def test_p0a_baseline_acquire_release_renew_sequence(self):
        plain = self._run_lease(False)
        observed = self._run_lease(True)
        self.assertEqual(plain, P0A_BASELINE["lease"])
        self.assertEqual(observed, P0A_BASELINE["lease"])

    # ---- domain queue_sched order ----
    def _run_queue(self, observe=False):
        def scenario(name, hot, conc, debounce, ops):
            hot_box = {"v": hot}
            clock_box = {"t": 0.0}
            sched = queue_sched.Scheduler(
                limit_fn=lambda: 500, timeout_fn=lambda: 0,
                debounce_fn=lambda: debounce,
                hot_fn=lambda: hot_box["v"],
                concurrency_fn=lambda target: conc.get(target, 1),
                clock=lambda: clock_box["t"])
            sched.stop()
            sched._thread.join(timeout=2)
            events = []
            tickets = []
            admitted = []

            def dispatch(label):
                if observe:
                    imagehub._cluster_observation_snapshot()
                with sched._lock:
                    result = sched._dispatch_locked(clock_box["t"])
                for tname, ticket in tickets:
                    if ticket.state == ticket.ADMITTED and \
                            tname not in admitted:
                        admitted.append(tname)
                snap = sched.snapshot()
                events.append([label, "dispatch", bool(result),
                               snap["current"], snap["waiting"],
                               snap["debounce_ms"],
                               {k: [v["active"], v["waiting"]]
                                for k, v in sorted(snap["targets"].items())}])

            for op in ops:
                kind = op[0]
                if kind == "submit":
                    tname, target = op[1], op[2]
                    ticket = sched.submit(target)
                    tickets.append((tname, ticket))
                    events.append(["submit", tname, target, ticket.state,
                                   ticket.position()])
                elif kind == "dispatch":
                    dispatch(op[1])
                elif kind == "release":
                    ticket = dict(tickets)[op[1]]
                    ticket.release()
                    events.append(["release", op[1], ticket.state])
                elif kind == "clock":
                    clock_box["t"] = op[1]
                    events.append(["clock", op[1]])
                elif kind == "hot":
                    hot_box["v"] = op[1]
                    events.append(["hot", op[1]])
            sched.stop()
            return {"name": name, "admitted": admitted, "events": events}

        q1 = scenario("q1", "A", {"A": 1, "B": 1, "C": 1}, 0, [
            ("submit", "a0", "A"), ("dispatch", "d1"),
            ("submit", "a1", "A"), ("submit", "b1", "B"),
            ("submit", "b2", "B"), ("submit", "c1", "C"),
            ("dispatch", "d2"),
            ("release", "a0"), ("dispatch", "d3"),
            ("release", "a1"), ("dispatch", "d4"),
            ("release", "b1"), ("dispatch", "d5"),
            ("release", "b2"), ("dispatch", "d6"),
            ("release", "c1"), ("dispatch", "d7")])
        q2 = scenario("q2", None, {"A": 1, "B": 1, "C": 1}, 0, [
            ("submit", "b1", "B"), ("submit", "b2", "B"),
            ("submit", "c1", "C"), ("submit", "c2", "C"),
            ("submit", "c3", "C"),
            ("dispatch", "d1"), ("dispatch", "d2"),
            ("release", "c1"), ("dispatch", "d3"),
            ("release", "c2"), ("dispatch", "d4"),
            ("release", "c3"), ("dispatch", "d5"),
            ("release", "b1"), ("dispatch", "d6"),
            ("release", "b2"), ("dispatch", "d7")])
        q3 = scenario("q3", "A", {"A": 1, "B": 1, "C": 1}, 5, [
            ("submit", "b1", "B"), ("dispatch", "d1"),
            ("clock", 4.0), ("dispatch", "d2"),
            ("submit", "a1", "A"), ("dispatch", "d3"),
            ("release", "a1"), ("dispatch", "d4"),
            ("clock", 8.0), ("dispatch", "d5"),
            ("clock", 9.0), ("dispatch", "d6")])
        return [q1, q2, q3]

    def test_p0a_baseline_domain_queue_sched_order(self):
        plain = self._run_queue(False)
        observed = self._run_queue(True)
        self.assertEqual(plain, P0A_BASELINE["queue"])
        self.assertEqual(observed, P0A_BASELINE["queue"])

    # ---- model load / unload calls ----
    def _run_model(self, observe=False):
        events = []

        def obs():
            if observe:
                imagehub._cluster_observation_snapshot()

        old_state = copy.deepcopy(imagehub._state)
        try:
            imagehub._state.update({
                "loaded": None, "comfy_loaded": None, "active": 0,
                "switching": False, "target": None, "image_pending": 0})
            with mock.patch.dict(imagehub._settings,
                                 {"gate": False, "img_models": {}},
                                 clear=False), \
                    mock.patch.object(
                        imagehub, "_cluster_config_refresh",
                        side_effect=lambda: events.append(
                            ["config_refresh"])), \
                    mock.patch.object(
                        imagehub, "_asr_release_for_image",
                        side_effect=lambda: events.append(["asr_release"])), \
                    mock.patch.object(imagehub, "_model_enabled",
                                      return_value=True), \
                    mock.patch.object(imagehub, "_svc_alive_cached",
                                      return_value=True), \
                    mock.patch.object(
                        imagehub, "stop_service",
                        side_effect=lambda k: events.append(["stop", k])), \
                    mock.patch.object(
                        imagehub, "start_service",
                        side_effect=lambda k, timeout=600: (
                            events.append(["start", k]), True)[1]), \
                    mock.patch.object(
                        imagehub, "_save_state",
                        side_effect=lambda k: events.append(
                            ["save_state", k])):
                obs()
                imagehub.acquire_model("qwen")
                events.append(["state", imagehub._state["loaded"],
                               imagehub._state["active"]])
                obs()
                imagehub.acquire_model("qwen")
                events.append(["state", imagehub._state["loaded"],
                               imagehub._state["active"]])
                obs()
                imagehub.release_model()
                events.append(["state", imagehub._state["loaded"],
                               imagehub._state["active"]])
                obs()
                imagehub.release_model()
                events.append(["state", imagehub._state["loaded"],
                               imagehub._state["active"]])
                obs()
                imagehub.acquire_model("zimage")
                events.append(["state", imagehub._state["loaded"],
                               imagehub._state["active"]])
                obs()
                imagehub.release_model()
                events.append(["state", imagehub._state["loaded"],
                               imagehub._state["active"]])
        finally:
            imagehub._state.clear()
            imagehub._state.update(old_state)

        comfy_events = []
        old_comfy = copy.deepcopy(imagehub._comfy_state)
        try:
            imagehub._comfy_state.update(
                {"model": None, "confirmed_model": None})
            with mock.patch.object(
                    imagehub, "stop_service",
                    side_effect=lambda k: comfy_events.append(["stop", k])), \
                    mock.patch.object(
                        imagehub, "_save_state",
                        side_effect=lambda k: comfy_events.append(
                            ["save_state", k])), \
                    mock.patch.object(
                        imagehub, "ensure_comfy",
                        side_effect=lambda timeout=240: (
                            comfy_events.append(["ensure_comfy"]), True)[1]), \
                    mock.patch.object(
                        imagehub, "comfy_post",
                        side_effect=lambda path, payload: (
                            comfy_events.append(
                                ["comfy_post", path, payload]),
                            {"prompt_id": "p"})[1]), \
                    mock.patch.object(
                        imagehub, "_submit_wait",
                        side_effect=lambda wf, timeout=1800: (
                            comfy_events.append(["submit_wait"]),
                            (True, ["out.png"], "", 1.0))[1]), \
                    mock.patch.object(
                        imagehub.time, "sleep",
                        side_effect=lambda s: comfy_events.append(
                            ["sleep", s])), \
                    mock.patch.object(
                        imagehub, "_apply_comfy_devices",
                        side_effect=lambda k: comfy_events.append(
                            ["apply_devices", k])):
                obs()
                res1 = imagehub._run_comfy("qwen", "p", 64, 64, 1)
                comfy_events.append(
                    ["result", res1, imagehub._comfy_state.get("model")])
                obs()
                res2 = imagehub._run_comfy("qwen", "p", 64, 64, 1)
                comfy_events.append(
                    ["result", res2, imagehub._comfy_state.get("model")])
                obs()
                res3 = imagehub._run_comfy("zimage", "p", 64, 64, 2)
                comfy_events.append(
                    ["result", res3, imagehub._comfy_state.get("model")])
        finally:
            imagehub._comfy_state.clear()
            imagehub._comfy_state.update(old_comfy)
        return {"direct": events, "comfy": comfy_events}

    def test_p0a_baseline_model_load_unload_sequence(self):
        plain = self._run_model(False)
        observed = self._run_model(True)
        self.assertEqual(plain, P0A_BASELINE["model"])
        self.assertEqual(observed, P0A_BASELINE["model"])


if __name__ == "__main__":
    unittest.main()
