import copy
import os
import tempfile
import time
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="imagehub-cluster-cfg-")
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ["IMAGEHUB_ADMIN_TOKEN"] = "test-admin-token"

import app as imagehub  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

ADMIN = {"X-Admin-Token": "test-admin-token"}


def _server(sid, token, mg=(0,), domains=None, enabled=True):
    return {"id": sid, "label": sid, "address": "192.168.0.99",
            "enabled": enabled, "drain": False,
            "domains": domains or {},
            "agent_token_hash": imagehub._agent_hash(token),
            "managed_gpus_cached": list(mg),
            "gpus_cached": list(mg),
            "gpus_cached_at": time.time(),
            "config_epoch": "ep-" + sid, "config_revision": 0}


class ClusterConfigCenterTests(unittest.TestCase):
    def setUp(self):
        self._old_servers = imagehub._settings.get("servers")
        self._old_local_hash = imagehub._settings.get("local_agent_token_hash")
        self._old_settings_file = imagehub.SETTINGS_FILE
        self._dir = tempfile.mkdtemp(prefix="imagehub-cluster-center-")
        imagehub.SETTINGS_FILE = os.path.join(self._dir, "settings.json")
        imagehub._settings["servers"] = [
            _server("srv-a", "tok-a"),
            _server("srv-b", "tok-b"),
        ]
        imagehub._settings["local_agent_token_hash"] = ""
        self.c = TestClient(imagehub.app)

    def tearDown(self):
        imagehub.SETTINGS_FILE = self._old_settings_file
        imagehub._settings["servers"] = self._old_servers or []
        imagehub._settings["local_agent_token_hash"] = self._old_local_hash or ""

    def _patch(self, sid, body):
        return self.c.patch(f"/api/servers/{sid}", json=body, headers=ADMIN)

    def test_token_isolated_and_only_managed(self):
        imagehub._settings["servers"][0]["domains"] = {
            "IMG": {"enabled": True, "managed": True,
                    "models": {"qwen": {"gpus": [0], "workers": 1}}},
            "ASR": {"enabled": True, "managed": False,
                    "models": {"paraformer-zh": {"gpus": [0], "workers": 1}}},
        }
        r = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"})
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(d["server_id"], "srv-a")
        self.assertEqual(set(d["domains"]), {"IMG"})
        self.assertEqual(d["domains"]["IMG"]["models"]["qwen"]["gpus"], [0])
        self.assertNotIn("srv-b", r.text)
        # 无 token / 错误 token 一律 401
        self.assertEqual(self.c.get("/api/cluster/config").status_code, 401)
        self.assertEqual(self.c.get(
            "/api/cluster/config",
            headers={"X-Agent-Token": "nope"}).status_code, 401)

    def test_disabled_server_token_rejected(self):
        imagehub._settings["servers"][0]["enabled"] = False
        r = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"})
        self.assertEqual(r.status_code, 401)

    def test_disabled_managed_domain_still_returned(self):
        imagehub._settings["servers"][0]["domains"] = {
            "TTS": {"enabled": False, "managed": True,
                    "models": {"cosyvoice3": {"gpus": [0], "cards": 1,
                                              "workers": 2,
                                              "concurrency": 2}},
                    "tts_gpu_workers": {"0": 1}},
        }
        d = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"}).json()
        self.assertFalse(d["domains"]["TTS"]["enabled"])
        self.assertEqual(d["domains"]["TTS"]["tts_gpu_workers"], {"0": 1})

    def test_patch_models_bumps_revision_keeps_epoch(self):
        r = self._patch("srv-a", {"domains": {"IMG": {
            "enabled": True,
            "models": {"qwen": {"gpus": [0], "workers": 2}}}}})
        self.assertEqual(r.status_code, 200, r.text)
        s = imagehub._server_cfg_by_id("srv-a")
        assert s is not None
        self.assertEqual(s["config_revision"], 1)
        self.assertEqual(s["config_epoch"], "ep-srv-a")
        d = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"}).json()
        self.assertEqual(d["revision"], 1)
        self.assertEqual(d["domains"]["IMG"]["models"]["qwen"]["workers"], 2)

    def test_accepts_actual_gpu_outside_managed_list(self):
        # 简化口径：调度范围 = 节点实际 GPU，不受历史 managed_gpus 限制
        imagehub._settings["servers"][0]["managed_gpus_cached"] = [0]
        imagehub._settings["servers"][0]["gpus_cached"] = [0, 1, 2, 3]
        r = self._patch("srv-a", {"domains": {"IMG": {
            "models": {"qwen": {"gpus": [2], "workers": 1}}}}})
        self.assertEqual(r.status_code, 200, r.text)
        d = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"}).json()
        self.assertEqual(d["domains"]["IMG"]["models"]["qwen"]["gpus"], [2])

    def test_api_store_roundtrip(self):
        r = self._patch("srv-a", {"domains": {"IMG": {
            "models": {"qwen": {"gpus": [0], "workers": 1}},
            "api_store": False}}})
        self.assertEqual(r.status_code, 200, r.text)
        d = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"}).json()
        self.assertIs(d["domains"]["IMG"]["api_store"], False)

    def test_vid_timeout_roundtrip(self):
        r = self._patch("srv-a", {"domains": {"VID": {
            "models": {"h3v": {"gpus": [0], "workers": 1}},
            "video_timeout_s": 0}}})
        self.assertEqual(r.status_code, 200, r.text)
        d = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"}).json()
        self.assertEqual(d["domains"]["VID"]["video_timeout_s"], 0)

    def test_ocr_domain_api_store_and_timeout(self):
        r = self._patch("srv-a", {"domains": {"OCR": {
            "enabled": True, "api_store": False, "timeout_s": 120}}})
        self.assertEqual(r.status_code, 200, r.text)
        d = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"}).json()
        self.assertEqual(d["domains"]["OCR"]["api_store"], False)
        self.assertEqual(d["domains"]["OCR"]["timeout_s"], 120)

    def test_ocr_paddleocr_standard_models_roundtrip(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = list(range(8))
        srv["reserved_gpus"] = [6]
        models = {
            "OCR": {"mineru": {
                "gpus": [1, 3], "workers": 2, "cards": 2, "concurrency": 6,
                "workers_map": {"1": 1, "3": 2}}},
            "PADDLEOCR": {
                "vl": {"gpus": [2, 4], "workers": 3, "cards": 2,
                       "concurrency": 5},
                "v6": {"gpus": [7], "workers": 4, "cards": 1,
                       "concurrency": 2}},
        }
        r = self._patch("srv-a", {"domains": {
            "OCR": {"enabled": True, "api_store": False,
                    "timeout_s": 120, "retention_days": 7,
                    "models": models["OCR"], "managed": True},
            "PADDLEOCR": {"enabled": True, "models": models["PADDLEOCR"],
                          "managed": True},
        }})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        self.assertEqual(saved["config_revision"], 1)
        payload = self.c.get("/api/cluster/config",
                             headers={"X-Agent-Token": "tok-a"}).json()
        for domain in ("OCR", "PADDLEOCR"):
            self.assertEqual(saved["domains"][domain]["models"], models[domain])
            self.assertEqual(payload["domains"][domain]["models"],
                             models[domain])
            self.assertNotIn("managed", saved["domains"][domain])
            self.assertNotIn("managed", payload["domains"][domain])
            self.assertNotIn("gpus", saved["domains"][domain])
            self.assertNotIn("gpus", payload["domains"][domain])
        self.assertEqual(payload["domains"]["OCR"]["api_store"], False)
        self.assertEqual(payload["domains"]["OCR"]["timeout_s"], 120)
        self.assertEqual(payload["domains"]["OCR"]["retention_days"], 7)

    def test_ocr_paddleocr_standard_models_default_disabled_preserves_enabled(self):
        imagehub._settings["servers"] = [
            _server("srv-a", "tok-a", mg=(0, 1), domains={
                "OCR": {"enabled": True},
                "PADDLEOCR": {"enabled": False}}),
            _server("srv-b", "tok-b", mg=(2, 3)),
        ]
        r = self._patch("srv-a", {"domains": {
            "OCR": {"models": {"mineru": {"gpus": [1]}}},
            "PADDLEOCR": {"models": {"vl": {"gpus": [0]}}}}})
        self.assertEqual(r.status_code, 200, r.text)
        r = self._patch("srv-b", {"domains": {
            "OCR": {"models": {"mineru": {"gpus": [2]}}},
            "PADDLEOCR": {"models": {"v6": {"gpus": [3]}}}}})
        self.assertEqual(r.status_code, 200, r.text)
        saved_a = imagehub._server_cfg_by_id("srv-a")
        self.assertIs(saved_a["domains"]["OCR"]["enabled"], True)
        self.assertIs(saved_a["domains"]["PADDLEOCR"]["enabled"], False)
        payload_a = self.c.get("/api/cluster/config",
                               headers={"X-Agent-Token": "tok-a"}).json()
        self.assertIs(payload_a["domains"]["OCR"]["enabled"], True)
        self.assertIs(payload_a["domains"]["PADDLEOCR"]["enabled"], False)
        saved_b = imagehub._server_cfg_by_id("srv-b")
        payload_b = self.c.get("/api/cluster/config",
                               headers={"X-Agent-Token": "tok-b"}).json()
        for domain in ("OCR", "PADDLEOCR"):
            self.assertFalse(saved_b["domains"][domain].get("enabled"))
            self.assertIs(payload_b["domains"][domain]["enabled"], False)
            self.assertNotIn("managed", saved_b["domains"][domain])

    def test_ocr_paddleocr_standard_models_migrate_legacy_gpus(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1]
        srv["domains"] = {"OCR": {"enabled": True, "gpus": [0]}}
        model = {"gpus": [1], "workers": 1, "cards": 1,
                 "concurrency": 1, "workers_map": {"1": 1}}
        r = self._patch("srv-a", {"domains": {"OCR": {
            "models": {"mineru": model}}}})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        self.assertEqual(saved["config_revision"], 1)
        self.assertEqual(saved["domains"]["OCR"]["models"], {"mineru": model})
        self.assertNotIn("gpus", saved["domains"]["OCR"])
        payload = self.c.get("/api/cluster/config",
                             headers={"X-Agent-Token": "tok-a"}).json()
        self.assertEqual(payload["domains"]["OCR"]["models"],
                         {"mineru": model})
        self.assertNotIn("gpus", payload["domains"]["OCR"])
        r = self._patch("srv-a", {"domains": {"OCR": {
            "models": {"mineru": model}}}})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(imagehub._server_cfg_by_id("srv-a")
                         ["config_revision"], 1)

    def test_ocr_paddleocr_standard_models_empty_clears_without_gpu_cache(self):
        srv = imagehub._settings["servers"][0]
        srv["domains"] = {"PADDLEOCR": {
            "enabled": True, "gpus": [0],
            "models": {"vl": {"gpus": [0], "workers": 1, "cards": 1,
                              "concurrency": 1}}}}
        srv["gpus_cached_at"] = 0
        srv["config_revision"] = 4
        r = self._patch("srv-a", {"domains": {
            "PADDLEOCR": {"models": {}}}})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        self.assertEqual(saved["config_revision"], 5)
        self.assertEqual(saved["domains"]["PADDLEOCR"]["models"], {})
        self.assertNotIn("gpus", saved["domains"]["PADDLEOCR"])
        payload = self.c.get("/api/cluster/config",
                             headers={"X-Agent-Token": "tok-a"}).json()
        self.assertEqual(payload["domains"]["PADDLEOCR"]["models"], {})
        self.assertNotIn("gpus", payload["domains"]["PADDLEOCR"])
        r = self._patch("srv-a", {"domains": {
            "PADDLEOCR": {"models": {}}}})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(imagehub._server_cfg_by_id("srv-a")
                         ["config_revision"], 5)

    def test_ocr_paddleocr_standard_models_empty_migrates_legacy_gpus(self):
        srv = imagehub._settings["servers"][0]
        srv["config_revision"] = 4
        original = copy.deepcopy(srv)
        for domain in ("OCR", "PADDLEOCR"):
            with self.subTest(domain=domain):
                migrated = copy.deepcopy(original)
                migrated["domains"] = {domain: {
                    "enabled": True, "gpus": [0]}}
                imagehub._settings["servers"][0] = migrated
                r = self._patch("srv-a", {"domains": {
                    domain: {"models": {}}}})
                self.assertEqual(r.status_code, 200, r.text)
                saved = imagehub._server_cfg_by_id("srv-a")
                self.assertEqual(saved["config_revision"], 5)
                self.assertEqual(saved["domains"][domain]["models"], {})
                self.assertNotIn("gpus", saved["domains"][domain])
                payload = self.c.get(
                    "/api/cluster/config",
                    headers={"X-Agent-Token": "tok-a"}).json()
                self.assertEqual(payload["domains"][domain]["models"], {})
                self.assertNotIn("gpus", payload["domains"][domain])
                r = self._patch("srv-a", {"domains": {
                    domain: {"models": {}}}})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(imagehub._server_cfg_by_id("srv-a")
                                 ["config_revision"], 5)

    def test_ocr_paddleocr_standard_models_reject_invalid_atomically(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1]
        original_models = {
            "OCR": {"mineru": {"gpus": [0], "workers": 1, "cards": 1,
                               "concurrency": 1}},
            "PADDLEOCR": {"vl": {"gpus": [0], "workers": 1, "cards": 1,
                                 "concurrency": 1}},
        }
        srv["domains"] = {
            domain: {"enabled": False, "gpus": [0],
                     "models": copy.deepcopy(models)}
            for domain, models in original_models.items()}
        srv["config_revision"] = 4
        original = copy.deepcopy(srv)
        invalid_rows = (
            ("outside", {"gpus": [3]}),
            ("bool", {"gpus": [True]}),
            ("map_gpu", {"gpus": [1], "workers_map": {"0": 1}}),
            ("map_workers_zero", {"gpus": [1], "workers_map": {"1": 0}}),
            ("map_workers_high", {"gpus": [1], "workers_map": {"1": 17}}),
            ("row_type", None),
        )
        for domain, model in (("OCR", "mineru"), ("PADDLEOCR", "vl")):
            cases = [(label, {model: row}) for label, row in invalid_rows]
            cases.extend((("unknown", {"unknown": {"gpus": [1]}}),
                          ("models_type", [])))
            for label, models in cases:
                with self.subTest(domain=domain, case=label):
                    imagehub._settings["servers"][0] = copy.deepcopy(original)
                    r = self._patch("srv-a", {"domains": {domain: {
                        "enabled": True, "models": models}}})
                    self.assertEqual(r.status_code, 400, r.text)
                    self.assertEqual(imagehub._settings["servers"][0], original)

    def test_ocr_paddleocr_standard_models_identity_guard_unchanged(self):
        srv = imagehub._settings["servers"][0]
        srv["config_revision"] = 4
        original = copy.deepcopy(srv)
        for domain, model in (("OCR", "mineru"), ("PADDLEOCR", "vl")):
            with self.subTest(domain=domain):
                imagehub._settings["servers"][0] = copy.deepcopy(original)
                r = self._patch("srv-a", {
                    "address": "192.168.0.100",
                    "domains": {domain: {"models": {model: {
                        "gpus": [0], "workers": 1, "cards": 1,
                        "concurrency": 1}}}}})
                self.assertEqual(r.status_code, 400, r.text)
                self.assertEqual(imagehub._settings["servers"][0], original)

    def test_ocr_paddleocr_gpu_roundtrip_preserves_existing_fields(self):
        srv = imagehub._settings["servers"][0]
        srv["managed_gpus_cached"] = [0]
        srv["gpus_cached"] = [0, 1]
        domains = {}
        for domain in ("OCR", "PADDLEOCR"):
            domains[domain] = {"enabled": True, "api_store": False,
                               "timeout_s": 120, "retention_days": 7,
                               "gpus": [1]}
        r = self._patch("srv-a", {"domains": domains})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        self.assertEqual(saved["config_revision"], 1)
        self.assertEqual(saved["config_epoch"], "ep-srv-a")
        payload = self.c.get("/api/cluster/config",
                             headers={"X-Agent-Token": "tok-a"}).json()
        self.assertEqual(payload["revision"], 1)
        for domain in ("OCR", "PADDLEOCR"):
            self.assertNotIn("managed", saved["domains"][domain])
            self.assertEqual(saved["domains"][domain]["gpus"], [1])
            self.assertEqual(payload["domains"][domain], {
                "enabled": True, "api_store": False, "timeout_s": 120,
                "retention_days": 7, "gpus": [1]})

    def test_ocr_paddleocr_gpu_omitted_preserves_value_and_revision(self):
        imagehub._settings["servers"][0]["gpus_cached"] = [0, 1]
        r = self._patch("srv-a", {"domains": {
            "OCR": {"gpus": [1]}, "PADDLEOCR": {"gpus": [1]}}})
        self.assertEqual(r.status_code, 200, r.text)
        r = self._patch("srv-a", {"domains": {
            "OCR": {}, "PADDLEOCR": {}}})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        self.assertEqual(saved["config_revision"], 1)
        for domain in ("OCR", "PADDLEOCR"):
            self.assertEqual(saved["domains"][domain]["gpus"], [1])
        r = self._patch("srv-a", {"domains": {
            "OCR": {"enabled": True}, "PADDLEOCR": {"api_store": False}}})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        self.assertEqual(saved["config_revision"], 2)
        payload = self.c.get("/api/cluster/config",
                             headers={"X-Agent-Token": "tok-a"}).json()
        for domain in ("OCR", "PADDLEOCR"):
            self.assertEqual(saved["domains"][domain]["gpus"], [1])
            self.assertEqual(payload["domains"][domain]["gpus"], [1])

    def test_ocr_paddleocr_gpu_omitted_does_not_create_default(self):
        r = self._patch("srv-a", {"domains": {
            "OCR": {"enabled": True}, "PADDLEOCR": {"enabled": True}}})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        payload = self.c.get("/api/cluster/config",
                             headers={"X-Agent-Token": "tok-a"}).json()
        for domain in ("OCR", "PADDLEOCR"):
            self.assertNotIn("gpus", saved["domains"][domain])
            self.assertNotIn("gpus", payload["domains"][domain])

    def test_ocr_paddleocr_gpu_rejects_invalid_values_atomically(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1]
        srv["domains"] = {
            domain: {"enabled": False, "api_store": True, "timeout_s": 30,
                     "retention_days": 7, "gpus": [0]}
            for domain in ("OCR", "PADDLEOCR")}
        srv["config_revision"] = 4
        original = copy.deepcopy(srv)
        invalid = ([], [0, 1], "1", ["1"], [-1], [True], [1.0], [3])
        for domain in ("OCR", "PADDLEOCR"):
            for gpus in invalid:
                with self.subTest(domain=domain, gpus=gpus):
                    r = self._patch("srv-a", {"domains": {domain: {
                        "enabled": True, "gpus": gpus}}})
                    self.assertEqual(r.status_code, 400, r.text)
                    self.assertEqual(imagehub._settings["servers"][0], original)

    def test_ocr_paddleocr_gpu_rejects_reserved_gpu_atomically(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1, 2]
        srv["reserved_gpus"] = [2]
        srv["config_revision"] = 4
        original = copy.deepcopy(srv)
        for domain in ("OCR", "PADDLEOCR"):
            with self.subTest(domain=domain):
                r = self._patch("srv-a", {"domains": {domain: {
                    "enabled": True, "gpus": [2]}}})
                self.assertEqual(r.status_code, 400, r.text)
                self.assertEqual(imagehub._settings["servers"][0], original)

    def test_ocr_paddleocr_gpu_identity_change_rejects_cached_config_atomically(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1]
        srv["reserved_gpus"] = []
        srv["config_revision"] = 4
        original = copy.deepcopy(srv)
        changes = (("address", {"address": "192.168.0.100"}),
                   ("id", {"id": "srv-renamed"}),
                   ("enabled", {"enabled": False}))
        for change, fields in changes:
            for domain in ("OCR", "PADDLEOCR"):
                with self.subTest(change=change, domain=domain):
                    imagehub._settings["servers"][0] = copy.deepcopy(original)
                    body = dict(fields)
                    body["domains"] = {domain: {"gpus": [1]}}
                    with mock.patch.object(imagehub, "_agent_status_get",
                                           return_value={}):
                        r = self._patch("srv-a", body)
                    self.assertEqual(r.status_code, 400, r.text)
                    self.assertEqual(imagehub._settings["servers"][0], original)

    def test_identity_gpu_config_rejects_incoming_configs_for_all_domains(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1]
        srv["config_revision"] = 4
        original = copy.deepcopy(srv)
        online = {"online": True,
                  "gpus": [{"index": 0}, {"index": 1}]}
        cases = (
            ("IMG", {"models": {"qwen": {"gpus": [1], "workers": 1}}}),
            ("VID", {"models": {"h3v": {"gpus": [1], "workers": 1}}}),
            ("TTS", {"tts_gpu_workers": {"1": 1}}),
            ("ASR", {"models": {"paraformer-zh": {
                "gpus": [1], "workers": 1}}}),
            ("OCR", {"gpus": [1]}),
            ("PADDLEOCR", {"gpus": [1]}),
        )
        for domain, config in cases:
            with self.subTest(domain=domain):
                imagehub._settings["servers"][0] = copy.deepcopy(original)
                with mock.patch.object(imagehub, "_agent_status_get",
                                       return_value=online):
                    r = self._patch("srv-a", {
                        "address": "192.168.0.100",
                        "domains": {domain: config}})
                self.assertEqual(r.status_code, 400, r.text)
                self.assertEqual(imagehub._settings["servers"][0], original)

    def test_identity_gpu_config_rejects_persisted_config_without_domains(self):
        srv = imagehub._settings["servers"][0]
        srv["domains"] = {"OCR": {"enabled": True, "gpus": [1]}}
        srv["config_revision"] = 4
        original = copy.deepcopy(srv)
        online = {"online": True,
                  "gpus": [{"index": 0}, {"index": 1}]}
        with mock.patch.object(imagehub, "_agent_status_get",
                               return_value=online):
            r = self._patch("srv-a", {
                "label": " renamed ", "address": "192.168.0.100"})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(imagehub._settings["servers"][0], original)

    def test_identity_gpu_config_rejects_agent_port_change_atomically(self):
        srv = imagehub._settings["servers"][0]
        srv["config_revision"] = 4
        original = copy.deepcopy(srv)
        online = {"online": True,
                  "gpus": [{"index": 0}, {"index": 1}]}
        with mock.patch.object(imagehub, "_agent_status_get",
                               return_value=online):
            r = self._patch("srv-a", {
                "agent_port": 5599, "domains": {"OCR": {"gpus": [1]}}})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(imagehub._settings["servers"][0], original)

    def test_identity_gpu_config_allows_clean_server_identity_changes(self):
        srv = imagehub._settings["servers"][0]
        srv["domains"] = {}
        original = copy.deepcopy(srv)
        changes = (("address", {"address": "192.168.0.100"}),
                   ("id", {"id": "srv-clean-renamed"}),
                   ("agent_port", {"agent_port": 5599}),
                   ("enabled", {"enabled": False}))
        for change, fields in changes:
            with self.subTest(change=change):
                imagehub._settings["servers"][0] = copy.deepcopy(original)
                r = self._patch("srv-a", dict(fields))
                self.assertEqual(r.status_code, 200, r.text)
                saved = imagehub._settings["servers"][0]
                for key, value in fields.items():
                    self.assertEqual(saved[key], value)
                self.assertEqual(saved["domains"], {})
                self.assertEqual(saved["config_revision"], 0)

    def test_ocr_paddleocr_gpu_online_identity_changes_rejected_atomically(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1]
        srv["reserved_gpus"] = []
        srv["config_revision"] = 4
        original = copy.deepcopy(srv)
        online = {"online": True,
                  "gpus": [{"index": 0}, {"index": 1}]}
        changes = (("address", {"address": "192.168.0.100"}),
                   ("id", {"id": "srv-renamed"}),
                   ("enabled", {"enabled": False}))
        for change, fields in changes:
            for domain in ("OCR", "PADDLEOCR"):
                with self.subTest(change=change, domain=domain):
                    imagehub._settings["servers"][0] = copy.deepcopy(original)
                    body = dict(fields)
                    body["domains"] = {domain: {"gpus": [1]}}
                    with mock.patch.object(imagehub, "_agent_status_get",
                                           return_value=online):
                        r = self._patch("srv-a", body)
                    self.assertEqual(r.status_code, 400, r.text)
                    self.assertEqual(imagehub._settings["servers"][0], original)

    def test_ocr_paddleocr_gpu_online_unchanged_identity_accepted(self):
        srv = imagehub._settings["servers"][0]
        srv["config_revision"] = 4
        online = {"online": True,
                  "gpus": [{"index": 0}, {"index": 1}]}
        for domain in ("OCR", "PADDLEOCR"):
            with self.subTest(domain=domain):
                imagehub._settings["servers"][0] = copy.deepcopy(srv)
                with mock.patch.object(imagehub, "_agent_status_get",
                                       return_value=online):
                    r = self._patch("srv-a", {"domains": {
                        domain: {"gpus": [1]}}})
                self.assertEqual(r.status_code, 200, r.text)
                saved = imagehub._server_cfg_by_id("srv-a")
                self.assertEqual(saved["domains"][domain]["gpus"], [1])
                self.assertEqual(saved["config_revision"], 5)

    def test_ocr_paddleocr_gpu_same_patch_new_reserved_rejected_atomically(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1]
        srv["reserved_gpus"] = []
        srv["config_revision"] = 4
        original = copy.deepcopy(srv)
        for domain in ("OCR", "PADDLEOCR"):
            with self.subTest(domain=domain):
                imagehub._settings["servers"][0] = copy.deepcopy(original)
                r = self._patch("srv-a", {
                    "reserved_gpus": [1],
                    "domains": {domain: {"enabled": True, "gpus": [1]}}})
                self.assertEqual(r.status_code, 400, r.text)
                self.assertEqual(imagehub._settings["servers"][0], original)

    def test_ocr_paddleocr_gpu_same_patch_removed_reserved_accepted(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1]
        srv["reserved_gpus"] = [1]
        srv["config_revision"] = 4
        original = copy.deepcopy(srv)
        for domain in ("OCR", "PADDLEOCR"):
            with self.subTest(domain=domain):
                imagehub._settings["servers"][0] = copy.deepcopy(original)
                r = self._patch("srv-a", {
                    "reserved_gpus": [],
                    "domains": {domain: {"gpus": [1]}}})
                self.assertEqual(r.status_code, 200, r.text)
                saved = imagehub._server_cfg_by_id("srv-a")
                self.assertEqual(saved["reserved_gpus"], [])
                self.assertEqual(saved["domains"][domain]["gpus"], [1])
                self.assertEqual(saved["config_revision"], 5)
                payload = self.c.get(
                    "/api/cluster/config",
                    headers={"X-Agent-Token": "tok-a"}).json()
                self.assertEqual(payload["domains"][domain]["gpus"], [1])

    def test_ocr_paddleocr_gpu_rejects_stale_cache_atomically(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached_at"] = 0
        srv["config_revision"] = 4
        original = copy.deepcopy(srv)
        for domain in ("OCR", "PADDLEOCR"):
            with self.subTest(domain=domain):
                r = self._patch("srv-a", {"domains": {domain: {
                    "enabled": True, "gpus": [0]}}})
                self.assertEqual(r.status_code, 400, r.text)
                self.assertEqual(imagehub._settings["servers"][0], original)

    def test_ocr_paddleocr_gpu_servers_are_isolated(self):
        imagehub._settings["servers"] = [
            _server("srv-a", "tok-a", mg=(0, 1)),
            _server("srv-b", "tok-b", mg=(2, 3)),
        ]
        for sid, gpu in (("srv-a", 1), ("srv-b", 2)):
            r = self._patch(sid, {"domains": {
                "OCR": {"gpus": [gpu]},
                "PADDLEOCR": {"gpus": [gpu]}}})
            self.assertEqual(r.status_code, 200, r.text)
        for token, sid, gpu in (("tok-a", "srv-a", 1),
                                ("tok-b", "srv-b", 2)):
            payload = self.c.get("/api/cluster/config",
                                 headers={"X-Agent-Token": token}).json()
            self.assertEqual(payload["server_id"], sid)
            self.assertEqual(payload["revision"], 1)
            for domain in ("OCR", "PADDLEOCR"):
                self.assertEqual(payload["domains"][domain]["gpus"], [gpu])
                self.assertNotIn("managed", payload["domains"][domain])

    def test_img_model_enabled_roundtrip(self):
        r = self._patch("srv-a", {"domains": {"IMG": {
            "models": {"qwen": {"gpus": [0], "workers": 1}},
            "model_enabled": {"qwen": False, "flux2klein": False}}}})
        self.assertEqual(r.status_code, 200, r.text)
        d = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"}).json()
        self.assertIs(d["domains"]["IMG"]["model_enabled"]["qwen"], False)
        self.assertIs(d["domains"]["IMG"]["model_enabled"]["flux2klein"], False)

    def test_managed_toggle_true_false(self):
        r = self._patch("srv-a", {"domains": {"TTS": {
            "managed": True,
            "models": {"qwen3-tts": {"gpus": [0], "workers": 1}},
            "tts_gpu_workers": {"0": 1}}}})
        self.assertEqual(r.status_code, 200, r.text)
        t = imagehub._settings["servers"][0]["domains"]["TTS"]
        self.assertTrue(t.get("managed"))
        self.assertIn("qwen3-tts", t.get("models") or {})
        r = self._patch("srv-a", {"domains": {"TTS": {"managed": False}}})
        self.assertEqual(r.status_code, 200, r.text)
        t = imagehub._settings["servers"][0]["domains"]["TTS"]
        self.assertFalse(t.get("managed"))

    def test_reject_gpu_outside_managed(self):
        r = self._patch("srv-a", {"domains": {"IMG": {
            "models": {"qwen": {"gpus": [3], "workers": 1}}}}})
        self.assertEqual(r.status_code, 400)

    def test_reject_model_in_wrong_domain(self):
        r = self._patch("srv-a", {"domains": {"VID": {
            "models": {"qwen": {"gpus": [0], "workers": 1}}}}})
        self.assertEqual(r.status_code, 400)

    def test_tts_requires_gpu_workers(self):
        r = self._patch("srv-a", {"domains": {"TTS": {
            "models": {"cosyvoice3": {"gpus": [0], "workers": 1}}}}})
        self.assertEqual(r.status_code, 400)

    def test_tts_ok_with_gpu_workers(self):
        r = self._patch("srv-a", {"domains": {"TTS": {
            "models": {"cosyvoice3": {"gpus": [0], "workers": 2}},
            "tts_gpu_workers": {"0": 1}}}})
        self.assertEqual(r.status_code, 200, r.text)
        d = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"}).json()
        self.assertEqual(d["domains"]["TTS"]["tts_gpu_workers"], {"0": 1})

    def test_token_collision_prefers_registered_server(self):
        # 历史状态：70 令牌与中心 local 令牌相同；应归属已注册服务器而不是 local
        imagehub._settings["local_agent_token_hash"] = imagehub._agent_hash(
            "tok-a")
        r = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["server_id"], "srv-a")

    def test_local_token_maps_to_local_and_empty_domains(self):
        imagehub._settings["local_agent_token_hash"] = imagehub._agent_hash(
            "tok-local")
        r = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-local"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["server_id"], "local")
        self.assertEqual(r.json()["domains"], {})

    def test_patch_drain_false_clears_post_drain(self):
        """POST drain 后，PATCH {"drain": false} 必须真实解除（UI 复用该路径）。"""
        r = self.c.post("/api/servers/srv-a/drain", headers=ADMIN)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(imagehub._server_cfg_by_id("srv-a")["drain"])
        r = self._patch("srv-a", {"drain": False})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertFalse(imagehub._server_cfg_by_id("srv-a")["drain"])

    def test_patch_drain_false_is_idempotent(self):
        imagehub._settings["servers"][0]["drain"] = False
        r = self._patch("srv-a", {"drain": False})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertFalse(imagehub._server_cfg_by_id("srv-a")["drain"])


if __name__ == "__main__":
    unittest.main()


class ClusterGpuCacheTests(unittest.TestCase):
    def setUp(self):
        self._old = imagehub._settings.get("servers")
        imagehub._settings["servers"] = [_server("srv-a", "tok-a")]
        self.c = TestClient(imagehub.app)

    def tearDown(self):
        imagehub._settings["servers"] = self._old or []
        with imagehub._agent_status_lock:
            imagehub._agent_status.pop("srv-a", None)

    def test_stale_cache_not_authorized(self):
        imagehub._settings["servers"][0]["gpus_cached_at"] = 0
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"IMG": {"models": {
                "qwen": {"gpus": [0], "workers": 1}}}}})
        self.assertEqual(r.status_code, 400)

    def test_reserved_gpus_rejected(self):
        imagehub._settings["servers"][0]["gpus_cached"] = [0, 1, 2]
        imagehub._settings["servers"][0]["gpus_cached_at"] = time.time()
        imagehub._settings["servers"][0]["reserved_gpus"] = [2]
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"IMG": {"models": {
                "qwen": {"gpus": [2], "workers": 1}}}}})
        self.assertEqual(r.status_code, 400)
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"IMG": {"models": {
                "qwen": {"gpus": [1], "workers": 1}}}}})
        self.assertEqual(r.status_code, 200, r.text)

    def test_online_empty_gpus_ignores_cache(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0]
        srv["gpus_cached_at"] = time.time()
        with imagehub._agent_status_lock:
            imagehub._agent_status["srv-a"] = {
                "online": True, "gpus": [], "managed_gpus": [],
                "checked": time.time()}
        self.assertEqual(imagehub._server_managed_gpus(srv), [])

    def test_lease_managed_requires_live_agent(self):
        # 缓存再新也不能给租约；只有实时 Agent 上报才算
        imagehub._settings["servers"][0]["gpus_cached"] = [0, 1, 2, 3]
        imagehub._settings["servers"][0]["gpus_cached_at"] = time.time()
        self.assertEqual(imagehub._cluster_managed("srv-a"), [])


if __name__ == "__main__":
    unittest.main()


class ClusterFallbackTests(unittest.TestCase):
    def setUp(self):
        self._old = imagehub._settings.get("servers")
        imagehub._settings["servers"] = [_server("srv-a", "tok-a", mg=(0,))]
        self.c = TestClient(imagehub.app)

    def tearDown(self):
        imagehub._settings["servers"] = self._old or []
        with imagehub._agent_status_lock:
            imagehub._agent_status.pop("srv-a", None)

    def test_fallback_accepts_known_model(self):
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"IMG": {"models": {
                "qwen": {"gpus": [0], "workers": 1}}, "fallback": "zimage"}}})
        self.assertEqual(r.status_code, 200, r.text)

    def test_fallback_rejects_model_outside_domain(self):
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"IMG": {"models": {
                "qwen": {"gpus": [0], "workers": 1}},
                "fallback": "cosyvoice3"}}})
        self.assertEqual(r.status_code, 400)


class ServerConfigEndpointTests(unittest.TestCase):
    """GET /api/servers/{sid}/config：中心预填节点当前生效配置。"""

    def setUp(self):
        self._old_servers = imagehub._settings.get("servers")
        self._saved = {k: imagehub._settings.get(k)
                       for k in imagehub._EFFECTIVE_CFG_KEYS}
        imagehub._settings["servers"] = [_server("srv-a", "tok-a")]
        self.c = TestClient(imagehub.app)

    def tearDown(self):
        imagehub._settings["servers"] = self._old_servers or []
        for k, v in self._saved.items():
            if v is None:
                imagehub._settings.pop(k, None)
            else:
                imagehub._settings[k] = v

    def test_local_returns_effective(self):
        imagehub._settings["img_models"] = {
            "qwen": {"gpus": [0], "workers": 2}}
        imagehub._settings["tts_models"] = {
            "qwen3-tts": {"gpus": [0], "workers": 1}}
        imagehub._settings["tts_gpu_workers"] = {"0": 1}
        imagehub._settings["asr_models"] = {}
        imagehub._settings["img_fallback"] = "zimage"
        imagehub._settings["tts_fallback"] = ""
        imagehub._settings["asr_fallback"] = "paraformer-zh"
        r = self.c.get("/api/servers/local/config", headers=ADMIN)
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertTrue(d["ok"])
        eff = d["effective"]
        self.assertEqual(set(eff), set(imagehub._EFFECTIVE_CFG_KEYS))
        self.assertEqual(eff["img_models"]["qwen"]["workers"], 2)
        self.assertEqual(eff["tts_gpu_workers"], {"0": 1})
        self.assertEqual(eff["img_fallback"], "zimage")
        self.assertIn("applied", d)
        self.assertNotIn("servers", r.text)

    def test_remote_proxies_to_agent_and_normalizes(self):
        sample = {
            "ok": True,
            "pull_enabled": True,
            "effective": {
                "img_models": {"qwen": {"gpus": [0, 1], "workers": 1}},
                "tts_models": {}, "tts_gpu_workers": {"0": 2},
                "asr_models": {}, "img_fallback": "",
                "tts_fallback": "", "asr_fallback": "paraformer-zh"},
            "epoch": "ep-70", "revision": 7, "applied_at": 123.0,
            "pending_restart": ["IMG/VID"], "last_error": ""}
        calls = {}

        def fake_get(url, tok, timeout=3):
            calls["url"] = url
            calls["tok"] = tok
            return sample

        with mock.patch.object(
                imagehub, "_agent_plain_tokens",
                return_value={"srv-a": "tok-a"}), \
                mock.patch.object(imagehub, "_agent_get_json",
                                  side_effect=fake_get):
            r = self.c.get("/api/servers/srv-a/config", headers=ADMIN)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(
            calls["url"],
            "http://192.168.0.99:5578/agent/proxy/5569/api/config/status")
        self.assertEqual(calls["tok"], "tok-a")
        d = r.json()
        self.assertTrue(d["ok"])
        self.assertEqual(d["effective"], sample["effective"])
        self.assertEqual(d["applied"]["epoch"], "ep-70")
        self.assertEqual(d["applied"]["revision"], 7)
        self.assertEqual(d["applied"]["pending_restart"], ["IMG/VID"])
        self.assertNotIn("tok-a", r.text)

    def test_remote_agent_failure_returns_502(self):
        with mock.patch.object(
                imagehub, "_agent_plain_tokens",
                return_value={"srv-a": "tok-a"}), \
                mock.patch.object(imagehub, "_agent_get_json",
                                  side_effect=OSError("connection refused")):
            r = self.c.get("/api/servers/srv-a/config", headers=ADMIN)
        self.assertEqual(r.status_code, 502)
        self.assertNotIn("tok-a", r.text)

    def test_missing_server_404(self):
        r = self.c.get("/api/servers/nope/config", headers=ADMIN)
        self.assertEqual(r.status_code, 404)

    def test_missing_token_503(self):
        with mock.patch.object(imagehub, "_agent_plain_tokens",
                               return_value={}):
            r = self.c.get("/api/servers/srv-a/config", headers=ADMIN)
        self.assertEqual(r.status_code, 503)
        self.assertNotIn("tok-a", r.text)

    def test_requires_admin(self):
        r = self.c.get("/api/servers/local/config")
        self.assertEqual(r.status_code, 403)
