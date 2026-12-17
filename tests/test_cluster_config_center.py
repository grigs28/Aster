import copy
import os
import tempfile
import threading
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
                "enabled": False, "gpus": [1, 3], "workers": 2,
                "cards": 2, "concurrency": 6,
                "workers_map": {"1": 1, "3": 2}}},
            "PADDLEOCR": {
                "vl": {"enabled": False, "gpus": [2, 4], "workers": 3,
                       "cards": 2, "concurrency": 5},
                "v6": {"enabled": False, "gpus": [7], "workers": 4,
                       "cards": 1, "concurrency": 2}},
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

    def test_ocr_paddleocr_model_row_enabled_roundtrip_and_idempotent(self):
        imagehub._settings["servers"][0]["gpus_cached"] = [0, 1, 2]
        models = {
            "OCR": {"mineru": {
                "enabled": True, "gpus": [0, 1], "workers": 2,
                "cards": 2, "concurrency": 3,
                "workers_map": {"0": 1, "1": 2}}},
            "PADDLEOCR": {
                "vl": {"enabled": False, "gpus": [1], "workers": 2,
                       "cards": 1, "concurrency": 2},
                "v6": {"enabled": True, "gpus": [2], "workers": 3,
                       "cards": 1, "concurrency": 4}},
        }
        body = {"domains": {domain: {"models": value}
                            for domain, value in models.items()}}
        r = self._patch("srv-a", body)
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        self.assertEqual(saved["config_revision"], 1)
        payload = self.c.get("/api/cluster/config",
                             headers={"X-Agent-Token": "tok-a"}).json()
        for domain in ("OCR", "PADDLEOCR"):
            self.assertEqual(saved["domains"][domain]["models"], models[domain])
            self.assertEqual(payload["domains"][domain]["models"],
                             models[domain])
        self.assertIs(saved["domains"]["OCR"]["models"]["mineru"]["enabled"],
                      True)
        self.assertIs(saved["domains"]["PADDLEOCR"]["models"]["vl"]["enabled"],
                      False)
        r = self._patch("srv-a", body)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(imagehub._server_cfg_by_id("srv-a")
                         ["config_revision"], 1)

    def test_ocr_paddleocr_model_row_enabled_defaults_false(self):
        imagehub._settings["servers"][0]["gpus_cached"] = [0, 1, 2]
        r = self._patch("srv-a", {"domains": {
            "OCR": {"models": {"mineru": {"gpus": [0]}}},
            "PADDLEOCR": {"models": {
                "vl": {"gpus": [1]}, "v6": {"gpus": [2]}}}}})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        payload = self.c.get("/api/cluster/config",
                             headers={"X-Agent-Token": "tok-a"}).json()
        for domain, model in (("OCR", "mineru"),
                              ("PADDLEOCR", "vl"),
                              ("PADDLEOCR", "v6")):
            self.assertIs(saved["domains"][domain]["models"][model]["enabled"],
                          False)
            self.assertIs(payload["domains"][domain]["models"][model]["enabled"],
                          False)

    def test_ocr_paddleocr_model_row_enabled_rejects_non_bool_atomically(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1, 2]
        srv["domains"] = {
            "OCR": {"models": {"mineru": {
                "enabled": True, "gpus": [0], "workers": 1}}},
            "PADDLEOCR": {"models": {"vl": {
                "enabled": False, "gpus": [1], "workers": 1}}},
        }
        srv["config_revision"] = 4
        original = copy.deepcopy(srv)
        for domain, model in (("OCR", "mineru"),
                              ("PADDLEOCR", "vl"),
                              ("PADDLEOCR", "v6")):
            for value in ("false", "true", 0, 1, None):
                with self.subTest(domain=domain, model=model, value=value):
                    imagehub._settings["servers"][0] = copy.deepcopy(original)
                    r = self._patch("srv-a", {"domains": {domain: {
                        "enabled": True, "models": {model: {
                            "enabled": value, "gpus": [0], "workers": 1}}}}})
                    self.assertEqual(r.status_code, 400, r.text)
                    self.assertEqual(imagehub._settings["servers"][0], original)

    def test_ocr_paddleocr_standard_models_migrate_legacy_gpus(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1]
        srv["domains"] = {"OCR": {"enabled": True, "gpus": [0]}}
        model = {"enabled": False, "gpus": [1], "workers": 1, "cards": 1,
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
        invalid = ([0, 1], "1", ["1"], [-1], [True], [1.0], [3])
        for domain in ("OCR", "PADDLEOCR"):
            for gpus in invalid:
                with self.subTest(domain=domain, gpus=gpus):
                    imagehub._settings["servers"][0] = copy.deepcopy(original)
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
            "models": {"qwen3-tts": {"enabled": True, "gpus": [0],
                                      "workers": 1}},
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
            "models": {"cosyvoice3": {"enabled": True, "gpus": [0],
                                      "workers": 2}},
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
                "checked": time.time(), "address": srv["address"],
                "agent_port": imagehub._agent_port(srv)}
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


class ClusterAgentIdentityAndClearTests(unittest.TestCase):
    def setUp(self):
        self._old_servers = imagehub._settings.get("servers")
        self._old_settings_file = imagehub.SETTINGS_FILE
        self._dir = tempfile.mkdtemp(prefix="imagehub-agent-identity-")
        imagehub.SETTINGS_FILE = os.path.join(self._dir, "settings.json")
        imagehub._settings["servers"] = [_server("srv-a", "tok-a")]
        with imagehub._agent_status_lock:
            self._old_status = copy.deepcopy(imagehub._agent_status)
            imagehub._agent_status.clear()
        self.c = TestClient(imagehub.app)

    def tearDown(self):
        imagehub.SETTINGS_FILE = self._old_settings_file
        imagehub._settings["servers"] = self._old_servers or []
        with imagehub._agent_status_lock:
            imagehub._agent_status.clear()
            imagehub._agent_status.update(self._old_status)

    def _patch(self, body):
        return self.c.patch("/api/servers/srv-a", json=body, headers=ADMIN)

    def _status(self, srv, **updates):
        status = {"online": True, "gpus": [{"index": 0}, {"index": 1}],
                  "managed_gpus": [], "checked": time.time(),
                  "address": srv["address"],
                  "agent_port": imagehub._agent_port(srv),
                  "config_epoch": srv.get("config_epoch") or ""}
        status.update(updates)
        return status

    def _put_status(self, sid, status):
        with imagehub._agent_status_lock:
            imagehub._agent_status[sid] = status

    def test_model_domains_reserved_changes_use_request_copy(self):
        cases = (
            ("IMG", {"models": {"qwen": {"gpus": [1], "workers": 1}}}),
            ("VID", {"models": {"h3v": {"gpus": [1], "workers": 1}}}),
            ("TTS", {"models": {"cosyvoice3": {
                "enabled": True, "gpus": [1], "workers": 1}},
                "tts_gpu_workers": {"1": 1}}),
            ("ASR", {"models": {"paraformer-zh": {
                "enabled": True, "gpus": [1], "workers": 1}}}),
        )
        original = _server("srv-a", "tok-a", mg=(0, 1))
        for domain, config in cases:
            for action in ("add", "remove", "disable", "clear"):
                with self.subTest(domain=domain, action=action):
                    srv = copy.deepcopy(original)
                    if action in ("remove", "clear"):
                        srv["reserved_gpus"] = [1] if action == "remove" else []
                        srv["domains"] = {domain: copy.deepcopy(config)}
                    imagehub._settings["servers"] = [srv]
                    before = copy.deepcopy(srv)
                    body = {"domains": {domain: copy.deepcopy(config)}}
                    expected = 200
                    if action == "add":
                        body["reserved_gpus"] = [1]
                        expected = 400
                    elif action == "remove":
                        body["reserved_gpus"] = []
                    elif action == "disable":
                        body["enabled"] = False
                        expected = 400
                    else:
                        body["enabled"] = False
                        body["reserved_gpus"] = []
                        body["domains"][domain]["models"] = {}
                        if domain == "TTS":
                            body["domains"][domain]["tts_gpu_workers"] = {}
                        expected = 200
                    r = self._patch(body)
                    self.assertEqual(r.status_code, expected, r.text)
                    saved = imagehub._settings["servers"][0]
                    if expected == 400:
                        self.assertEqual(saved, before)
                    elif action == "clear":
                        self.assertFalse(saved["enabled"])
                        self.assertFalse(
                            imagehub._cluster_domains_have_gpu_config(
                                saved["domains"]))
                    else:
                        self.assertTrue(
                            imagehub._cluster_domains_have_gpu_config(
                                saved["domains"]))

    def test_tts_real_models_empty_workers_rejected_atomically(self):
        srv = imagehub._settings["servers"][0]
        original = copy.deepcopy(srv)
        body = {"domains": {"TTS": {
            "models": {"cosyvoice3": {"gpus": [0], "workers": 1}},
            "tts_gpu_workers": {}}}}
        r = self._patch(body)
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(imagehub._settings["servers"][0], original)
        with self.assertRaises(ValueError):
            imagehub._cluster_cfg_validate(body["domains"])

    def test_tts_empty_payload_validate_apply_preserves_other_domains(self):
        r = self._patch({"domains": {
            "IMG": {"models": {"qwen": {"gpus": [0], "workers": 1}}},
            "TTS": {"models": {}, "tts_gpu_workers": {}},
        }})
        self.assertEqual(r.status_code, 200, r.text)
        payload = imagehub._cluster_config_payload(
            imagehub._server_cfg_by_id("srv-a"))
        with mock.patch.object(imagehub, "_cluster_cfg_allowed_gpus",
                               return_value=[0, 1, 2, 3]):
            cleaned = imagehub._cluster_cfg_validate(payload["domains"])
        self.assertEqual(cleaned["TTS"]["tts_gpu_workers"], {})
        self.assertIn("qwen", cleaned["IMG"]["models"])
        settings_before = copy.deepcopy(imagehub._settings)
        with imagehub._CLUSTER_CFG_LOCK:
            cfg_before = copy.deepcopy(imagehub._CLUSTER_CFG)
            imagehub._CLUSTER_CFG["epoch"] = ""
            imagehub._CLUSTER_CFG["revision"] = 0
            imagehub._CLUSTER_CFG["snapshot"] = None
        try:
            imagehub._settings["img_models"] = {
                "h3v": {"gpus": [3], "workers": 1}}
            imagehub._settings["asr_models"] = {
                "paraformer-zh": {"gpus": [3], "workers": 1}}
            with mock.patch.object(imagehub, "_cluster_cfg_allowed_gpus",
                                   return_value=[0, 1, 2, 3]), \
                    mock.patch.object(imagehub, "_apply_tts_worker_specs"), \
                    mock.patch.object(imagehub, "_cluster_cfg_cache_save"):
                result = imagehub._cluster_cfg_apply(payload)
            self.assertEqual(result, "applied")
            self.assertIn("h3v", imagehub._settings["img_models"])
            self.assertIn("qwen", imagehub._settings["img_models"])
            self.assertIn("paraformer-zh", imagehub._settings["asr_models"])
            self.assertEqual(imagehub._settings["tts_gpu_workers"], {})
        finally:
            imagehub._settings.clear()
            imagehub._settings.update(settings_before)
            with imagehub._CLUSTER_CFG_LOCK:
                imagehub._CLUSTER_CFG.clear()
                imagehub._CLUSTER_CFG.update(cfg_before)

    def test_payload_normalizes_legacy_model_enabled_without_mutation(self):
        srv = imagehub._settings["servers"][0]
        srv["domains"] = {
            "OCR": {"models": {"mineru": {"gpus": [0], "workers": 1}}},
            "PADDLEOCR": {"models": {
                "vl": {"enabled": True, "gpus": [0]},
                "v6": {"enabled": False, "gpus": [1]}}},
        }
        original = copy.deepcopy(srv)
        payload = imagehub._cluster_config_payload(srv)
        self.assertIs(payload["domains"]["OCR"]["models"]["mineru"]["enabled"],
                      False)
        self.assertIs(payload["domains"]["PADDLEOCR"]["models"]["vl"]["enabled"],
                      True)
        self.assertIs(payload["domains"]["PADDLEOCR"]["models"]["v6"]["enabled"],
                      False)
        payload["domains"]["OCR"]["models"]["mineru"]["gpus"].append(1)
        self.assertEqual(srv, original)
        response = self.c.get("/api/cluster/config",
                              headers={"X-Agent-Token": "tok-a"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIs(response.json()["domains"]["OCR"]["models"]["mineru"]
                      ["enabled"], False)

    def test_legacy_gpus_clear_rejects_remaining_model_binding(self):
        srv = imagehub._settings["servers"][0]
        srv["domains"] = {"OCR": {
            "gpus": [0],
            "models": {"mineru": {"enabled": True, "gpus": [0], "workers": 1}}}}
        original = copy.deepcopy(srv)
        r = self._patch({"domains": {"OCR": {"gpus": []}}})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(imagehub._settings["servers"][0], original)
        r = self._patch({"domains": {"OCR": {"gpus": [], "models": {}}}})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        self.assertEqual(saved["domains"]["OCR"]["models"], {})
        self.assertNotIn("gpus", saved["domains"]["OCR"])

    def test_agent_status_requires_matching_identity_and_freshness(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = []
        srv["gpus_cached_at"] = time.time()
        cases = (("matching", {}, [0, 1]),
                 ("old_address", {"address": "192.168.0.100"}, []),
                 ("old_port", {"agent_port": 5599}, []),
                 ("stale", {"checked": 0}, []))
        for name, updates, expected in cases:
            with self.subTest(case=name):
                self._put_status("srv-a", self._status(srv, **updates))
                direct = imagehub._agent_status_get("srv-a")
                if expected:
                    self.assertEqual(len(direct.get("gpus") or []), 2)
                else:
                    self.assertEqual(direct, {})
                self.assertEqual(imagehub._server_managed_gpus(srv), expected)

    def test_agent_poll_records_server_identity(self):
        srv = imagehub._settings["servers"][0]
        response = {"gpus": [{"index": 1}], "managed_gpus": [1],
                    "resident": {}, "services": {}, "version": "test"}
        with mock.patch.object(imagehub, "_agent_plain_tokens",
                               return_value={"srv-a": "tok-a"}), \
                mock.patch.object(imagehub, "_agent_get_json",
                                  return_value=response):
            imagehub._agent_poll_once(srv)
        status = imagehub._agent_status_get("srv-a")
        self.assertEqual(status["address"], srv["address"])
        self.assertEqual(status["agent_port"], imagehub._agent_port(srv))
        self.assertEqual(status["config_epoch"], srv["config_epoch"])
        self.assertGreater(status["checked"], time.time() - 5)
        self.assertEqual(imagehub._server_managed_gpus(srv), [1])

    def test_old_agent_poll_does_not_write_back_new_identity(self):
        old = copy.deepcopy(imagehub._settings["servers"][0])
        current = copy.deepcopy(old)
        current["address"] = "192.168.0.100"
        current["gpus_cached"] = []
        current["gpus_cached_at"] = time.time()
        imagehub._settings["servers"][0] = current
        response = {"gpus": [{"index": 1}], "managed_gpus": [1]}
        with mock.patch.object(imagehub, "_agent_plain_tokens",
                               return_value={"srv-a": "tok-a"}), \
                mock.patch.object(imagehub, "_agent_get_json",
                                  return_value=response):
            imagehub._agent_poll_once(old)
        saved = imagehub._server_cfg_by_id("srv-a")
        self.assertEqual(saved["gpus_cached"], [])
        self.assertEqual(imagehub._server_managed_gpus(saved), [])

    def test_inflight_poll_cannot_republish_after_delete_or_rename(self):
        for action in ("delete", "rename"):
            with self.subTest(action=action):
                old = _server("srv-a", "tok-a")
                imagehub._settings["servers"] = [old]
                started = threading.Event()
                release = threading.Event()

                def slow_get(*args, **kwargs):
                    started.set()
                    release.wait(2)
                    return {"gpus": [{"index": 1}], "managed_gpus": [1]}

                with mock.patch.object(imagehub, "_agent_plain_tokens",
                                       return_value={"srv-a": "tok-a"}), \
                        mock.patch.object(imagehub, "_agent_get_json",
                                          side_effect=slow_get):
                    thread = threading.Thread(
                        target=imagehub._agent_poll_once, args=(old,))
                    thread.start()
                    self.assertTrue(started.wait(1))
                    if action == "delete":
                        r = self.c.delete("/api/servers/srv-a", headers=ADMIN)
                    else:
                        r = self._patch({"id": "srv-renamed"})
                    self.assertEqual(r.status_code, 200, r.text)
                    release.set()
                    thread.join(2)
                self.assertFalse(thread.is_alive())
                self.assertEqual(imagehub._agent_status_get("srv-a"), {})
                self.assertEqual(imagehub._agent_status_get("srv-renamed"), {})
                self.assertEqual(imagehub._cluster_managed("srv-a"), [])
                self.assertEqual(imagehub._cluster_managed("srv-renamed"), [])

    def test_old_poll_cannot_republish_after_readd_same_identity(self):
        old = _server("srv-a", "tok-a")
        old["config_epoch"] = "ep-old"
        current = copy.deepcopy(old)
        current["config_epoch"] = "ep-new"
        imagehub._settings["servers"] = [current]
        response = {"gpus": [{"index": 1}], "managed_gpus": [1]}
        with mock.patch.object(imagehub, "_agent_plain_tokens",
                               return_value={"srv-a": "tok-a"}), \
                mock.patch.object(imagehub, "_agent_get_json",
                                  return_value=response):
            imagehub._agent_poll_once(old)
        self.assertEqual(imagehub._agent_status_get("srv-a"), {})
        self.assertEqual(imagehub._cluster_managed("srv-a"), [])

    def test_slow_poll_cannot_overwrite_newer_checked_status(self):
        srv = imagehub._settings["servers"][0]
        newer = self._status(srv, checked=time.time() + 1,
                             gpus=[{"index": 0}])
        self._put_status("srv-a", newer)
        with mock.patch.object(imagehub, "_agent_plain_tokens",
                               return_value={"srv-a": "tok-a"}), \
                mock.patch.object(imagehub, "_agent_get_json",
                                  return_value={"gpus": [{"index": 1}]}):
            imagehub._agent_poll_once(srv)
        status = imagehub._agent_status_get("srv-a")
        self.assertEqual(status["checked"], newer["checked"])
        self.assertEqual(status["gpus"], [{"index": 0}])

    def test_disabled_poll_and_reenable_wait_for_new_report(self):
        srv = imagehub._settings["servers"][0]
        self._put_status("srv-a", self._status(srv))
        r = self._patch({"enabled": False})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(imagehub._agent_status_get("srv-a"), {})
        response = {"gpus": [{"index": 1}], "managed_gpus": [1]}
        with mock.patch.object(imagehub, "_agent_plain_tokens",
                               return_value={"srv-a": "tok-a"}), \
                mock.patch.object(imagehub, "_agent_get_json",
                                  return_value=response):
            imagehub._agent_poll_once(imagehub._server_cfg_by_id("srv-a"))
        self.assertEqual(imagehub._agent_status_get("srv-a"), {})
        self.assertEqual(imagehub._cluster_managed("srv-a"), [])
        self.assertEqual(imagehub._settings["servers"][0].get(
            "gpus_cached") or [], [])
        slots = imagehub._cluster_slot_view(
            "srv-a", self._status(srv), [])
        self.assertFalse(any(slot["state"] == "free" for slot in slots))
        r = self._patch({"enabled": True})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(imagehub._server_managed_gpus(
            imagehub._server_cfg_by_id("srv-a")), [])
        self.assertEqual(imagehub._cluster_managed("srv-a"), [])
        with mock.patch.object(imagehub, "_agent_plain_tokens",
                               return_value={"srv-a": "tok-a"}), \
                mock.patch.object(imagehub, "_agent_get_json",
                                  return_value=response):
            imagehub._agent_poll_once(imagehub._server_cfg_by_id("srv-a"))
        self.assertEqual(imagehub._cluster_managed("srv-a"), [1])

    def test_expired_online_status_does_not_fallback_to_cache(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0]
        srv["gpus_cached_at"] = time.time()
        self._put_status("srv-a", self._status(srv, checked=0))
        self.assertEqual(imagehub._server_managed_gpus(srv), [])

    def test_parallel_poll_cycle_and_scaled_freshness(self):
        self.assertTrue(hasattr(imagehub, "_agent_poll_batch"))
        targets = [_server(f"srv-{i}", f"tok-{i}") for i in range(20)]
        lock = threading.Lock()
        active = [0, 0]
        calls = []

        def fake_poll(srv):
            with lock:
                active[0] += 1
                active[1] = max(active[1], active[0])
            time.sleep(0.03)
            with lock:
                calls.append(srv["id"])
                active[0] -= 1

        with mock.patch.object(imagehub, "_agent_poll_once",
                               side_effect=fake_poll):
            imagehub._agent_poll_batch(targets)
        self.assertEqual(len(calls), len(targets))
        self.assertGreater(active[1], 1)
        self.assertLessEqual(active[1], 8)
        imagehub._settings["servers"] = [
            _server(f"srv-{i}", f"tok-{i}") for i in range(40)]
        srv = imagehub._settings["servers"][0]
        status = self._status(srv, checked=time.time() - 35)
        self._put_status(srv["id"], status)
        self.assertEqual(imagehub._agent_status_get(srv["id"])["gpus"],
                         status["gpus"])

    def test_identity_changes_clear_agent_status(self):
        changes = (("address", {"address": "192.168.0.100"}),
                   ("agent_port", {"agent_port": 5599}),
                   ("id", {"id": "srv-renamed"}))
        original = _server("srv-a", "tok-a")
        for name, fields in changes:
            with self.subTest(change=name):
                imagehub._settings["servers"] = [copy.deepcopy(original)]
                self._put_status("srv-a", self._status(original))
                self._put_status("srv-renamed", self._status(original))
                r = self._patch(dict(fields))
                self.assertEqual(r.status_code, 200, r.text)
                with imagehub._agent_status_lock:
                    self.assertNotIn("srv-a", imagehub._agent_status)
                    if name == "id":
                        self.assertNotIn("srv-renamed", imagehub._agent_status)

    def test_delete_clears_agent_status(self):
        srv = imagehub._settings["servers"][0]
        self._put_status("srv-a", self._status(srv))
        r = self.c.delete("/api/servers/srv-a", headers=ADMIN)
        self.assertEqual(r.status_code, 200, r.text)
        with imagehub._agent_status_lock:
            self.assertNotIn("srv-a", imagehub._agent_status)

    def test_disabled_server_managed_gpus_empty_even_online(self):
        srv = imagehub._settings["servers"][0]
        srv["enabled"] = False
        srv["gpus_cached"] = [0, 1]
        srv["gpus_cached_at"] = time.time()
        self._put_status("srv-a", self._status(srv))
        self.assertEqual(imagehub._server_managed_gpus(srv), [])

    def test_disable_only_does_not_reject_real_config(self):
        srv = imagehub._settings["servers"][0]
        srv["domains"] = {"OCR": {"enabled": True, "gpus": [0]}}
        r = self._patch({"enabled": False})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        self.assertFalse(saved["enabled"])
        self.assertEqual(saved["domains"]["OCR"]["gpus"], [0])
        self.assertEqual(saved["config_revision"], 0)

    def test_disable_and_clear_legacy_gpus(self):
        original = _server("srv-a", "tok-a")
        for domain in ("OCR", "PADDLEOCR"):
            with self.subTest(domain=domain):
                srv = copy.deepcopy(original)
                srv["domains"] = {domain: {"enabled": True, "gpus": [0]}}
                imagehub._settings["servers"] = [srv]
                r = self._patch({"enabled": False, "domains": {
                    domain: {"gpus": []}}})
                self.assertEqual(r.status_code, 200, r.text)
                saved = imagehub._server_cfg_by_id("srv-a")
                self.assertFalse(saved["enabled"])
                self.assertEqual(saved["domains"][domain]["gpus"], [])
                self.assertEqual(saved["config_revision"], 1)
                payload = imagehub._cluster_config_payload(saved)
                self.assertEqual(payload["domains"][domain]["gpus"], [])

    def test_identity_change_allows_post_merge_clear(self):
        original = _server("srv-a", "tok-a")
        cases = (("legacy", {"gpus": [0]}, {"gpus": []}),
                 ("models", {"models": {"engine": {
                     "gpus": [0], "workers": 1}}}, {"models": {}}))
        for domain in ("OCR", "PADDLEOCR"):
            for name, old_config, clear in cases:
                with self.subTest(domain=domain, case=name):
                    srv = copy.deepcopy(original)
                    srv["domains"] = {domain: dict(old_config)}
                    imagehub._settings["servers"] = [srv]
                    body = {"address": "192.168.0.100",
                            "domains": {domain: clear}}
                    r = self._patch(body)
                    self.assertEqual(r.status_code, 200, r.text)
                    saved = imagehub._server_cfg_by_id("srv-a")
                    self.assertEqual(saved["config_revision"], 1)
                    self.assertFalse(imagehub._cluster_domains_have_gpu_config(
                        saved["domains"]))
                    if name == "legacy":
                        self.assertEqual(saved["domains"][domain]["gpus"], [])
                    else:
                        self.assertEqual(saved["domains"][domain]["models"], {})

    def test_empty_configs_do_not_block_identity_change(self):
        srv = imagehub._settings["servers"][0]
        srv["domains"] = {
            "OCR": {"gpus": []},
            "PADDLEOCR": {"models": {}},
            "IMG": {"models": {"qwen": {"gpus": [], "workers_map": {}}}},
            "TTS": {"models": {}, "tts_gpu_workers": {"0": 0}},
        }
        r = self._patch({"address": "192.168.0.100"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(imagehub._server_cfg_by_id("srv-a")["address"],
                         "192.168.0.100")

    def test_tts_disable_and_clear_models_and_workers(self):
        srv = imagehub._settings["servers"][0]
        srv["domains"] = {"TTS": {
            "enabled": True, "managed": True,
            "models": {"cosyvoice3": {"gpus": [0], "workers": 1,
                                      "cards": 1, "concurrency": 1}},
            "tts_gpu_workers": {"0": 1}}}
        r = self._patch({"enabled": False, "domains": {"TTS": {
            "models": {}, "tts_gpu_workers": {}}}})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        self.assertFalse(saved["enabled"])
        self.assertEqual(saved["domains"]["TTS"]["tts_gpu_workers"], {})
        self.assertFalse(imagehub._cluster_domains_have_gpu_config(
            saved["domains"]))


class ClusterConfigModelEnabledTests(unittest.TestCase):
    """Task 2：标准模型行 enabled 统一、旧配置迁移与保存校验。"""

    def setUp(self):
        self._old_servers = imagehub._settings.get("servers")
        self._old_settings_file = imagehub.SETTINGS_FILE
        self._dir = tempfile.mkdtemp(prefix="imagehub-cluster-enabled-")
        imagehub.SETTINGS_FILE = os.path.join(self._dir, "settings.json")
        imagehub._settings["servers"] = [_server("srv-a", "tok-a", mg=(0, 1, 2))]
        self.c = TestClient(imagehub.app)

    def tearDown(self):
        imagehub.SETTINGS_FILE = self._old_settings_file
        imagehub._settings["servers"] = self._old_servers or []

    def _patch(self, body):
        return self.c.patch("/api/servers/srv-a", json=body, headers=ADMIN)

    def test_standard_rows_include_enabled_and_img_legacy_model_enabled_sync(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1, 2]
        body = {"domains": {"IMG": {
            "enabled": True, "managed": True,
            "models": {
                "qwen": {"enabled": False, "gpus": [0], "workers": 1,
                         "cards": 1, "concurrency": 1},
                "zimage": {"enabled": True, "gpus": [1], "workers": 1,
                           "cards": 1, "concurrency": 1}},
            "model_enabled": {"flux2klein": False},
        }}}
        r = self._patch(body)
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        models = saved["domains"]["IMG"]["models"]
        self.assertIs(models["qwen"]["enabled"], False)
        self.assertIs(models["zimage"]["enabled"], True)
        # 写标准 models 时同步旧 model_enabled，并保留未配置模型旧标记
        me = saved["domains"]["IMG"]["model_enabled"]
        self.assertIs(me["qwen"], False)
        self.assertIs(me["zimage"], True)
        self.assertIs(me["flux2klein"], False)
        payload = self.c.get("/api/cluster/config",
                             headers={"X-Agent-Token": "tok-a"}).json()
        self.assertIs(payload["domains"]["IMG"]["models"]["qwen"]["enabled"],
                      False)
        self.assertIs(payload["domains"]["IMG"]["models"]["zimage"]["enabled"],
                      True)
        self.assertIs(payload["domains"]["IMG"]["model_enabled"]["qwen"], False)
        self.assertIs(payload["domains"]["IMG"]["model_enabled"]["flux2klein"],
                      False)

    def test_img_patch_with_legacy_model_enabled_only_syncs_rows(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1]
        r = self._patch({"domains": {"IMG": {
            "models": {"qwen": {"gpus": [0], "workers": 1}},
            "model_enabled": {"qwen": False}}}})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        self.assertIs(saved["domains"]["IMG"]["models"]["qwen"]["enabled"],
                      False)
        self.assertIs(saved["domains"]["IMG"]["model_enabled"]["qwen"], False)

    def test_configured_gpu_without_enabled_is_not_auto_enabled(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1, 2]
        r = self._patch({"domains": {
            "IMG": {"models": {"qwen": {"gpus": [0], "workers": 1}}},
            "VID": {"models": {"h3v": {"gpus": [1], "workers": 1}}},
            "OCR": {"models": {"mineru": {"gpus": [2], "workers": 1}}},
        }})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        self.assertIs(saved["domains"]["IMG"]["models"]["qwen"]["enabled"],
                      False)
        self.assertIs(saved["domains"]["VID"]["models"]["h3v"]["enabled"],
                      False)
        self.assertIs(saved["domains"]["OCR"]["models"]["mineru"]["enabled"],
                      False)

    def test_tts_asr_patch_requires_explicit_enabled_bool_atomically(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1]
        srv["config_revision"] = 4
        original = copy.deepcopy(srv)
        invalid = (
            ("TTS", {"cosyvoice3": {"gpus": [0], "workers": 2}},
             {"tts_gpu_workers": {"0": 1}}),
            ("TTS", {"cosyvoice3": {"enabled": "true", "gpus": [0],
                                    "workers": 2}},
             {"tts_gpu_workers": {"0": 1}}),
            ("ASR", {"paraformer-zh": {"gpus": [1], "workers": 1}}, {}),
            ("ASR", {"paraformer-zh": {"enabled": 1, "gpus": [1],
                                       "workers": 1}}, {}),
        )
        for domain, models, extra in invalid:
            with self.subTest(domain=domain, models=models):
                imagehub._settings["servers"][0] = copy.deepcopy(original)
                body = {"domains": {domain: dict({"models": models}, **extra)}}
                r = self._patch(body)
                self.assertEqual(r.status_code, 400, r.text)
                self.assertEqual(imagehub._settings["servers"][0], original)
        # 显式布尔：enabled=false 保留 GPU/worker 配置，不自动清空
        imagehub._settings["servers"][0] = copy.deepcopy(original)
        r = self._patch({"domains": {
            "TTS": {"models": {"cosyvoice3": {
                "enabled": False, "gpus": [0], "workers": 2}},
                "tts_gpu_workers": {"0": 1}},
            "ASR": {"models": {"paraformer-zh": {
                "enabled": True, "gpus": [1], "workers": 1}}},
        }})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        tts = saved["domains"]["TTS"]["models"]["cosyvoice3"]
        self.assertIs(tts["enabled"], False)
        self.assertEqual(tts["gpus"], [0])
        self.assertEqual(tts["workers"], 2)
        asr = saved["domains"]["ASR"]["models"]["paraformer-zh"]
        self.assertIs(asr["enabled"], True)
        self.assertEqual(asr["gpus"], [1])

    def test_payload_migrates_legacy_tts_asr_img_rows_without_mutation(self):
        srv = imagehub._settings["servers"][0]
        srv["domains"] = {
            "IMG": {"enabled": True, "managed": True,
                    "model_enabled": {"qwen": False},
                    "models": {
                        "qwen": {"gpus": [0], "workers": 1, "cards": 1,
                                 "concurrency": 1},
                        "zimage": {"gpus": [1], "workers": 1, "cards": 1,
                                   "concurrency": 1}}},
            "TTS": {"enabled": True, "managed": True, "models": {
                "qwen3-tts": {"gpus": [0], "workers": 1, "cards": 1,
                              "concurrency": 1},
                "cosyvoice3": {"gpus": [1], "workers": 0, "cards": 1,
                               "concurrency": 0}}},
            "ASR": {"enabled": True, "managed": True, "models": {
                "paraformer-zh": {"gpus": [0], "workers": 2, "cards": 1,
                                  "concurrency": 2},
                "sensevoice-small": {"gpus": [], "workers": 0, "cards": 1,
                                     "concurrency": 0}}},
            "OCR": {"enabled": True, "managed": True, "models": {
                "mineru": {"gpus": [0], "workers": 1, "cards": 1,
                           "concurrency": 1}}},
            "PADDLEOCR": {"enabled": True, "managed": True, "models": {
                "vl": {"enabled": True, "gpus": [1], "workers": 1,
                       "cards": 1, "concurrency": 1},
                "v6": {"gpus": [2], "workers": 1, "cards": 1,
                       "concurrency": 1}}},
        }
        original = copy.deepcopy(srv)
        payload = self.c.get("/api/cluster/config",
                             headers={"X-Agent-Token": "tok-a"}).json()
        self.assertEqual(srv, original)
        img = payload["domains"]["IMG"]["models"]
        self.assertIs(img["qwen"]["enabled"], False)
        self.assertIs(img["zimage"]["enabled"], True)
        self.assertIs(payload["domains"]["IMG"]["model_enabled"]["qwen"], False)
        tts = payload["domains"]["TTS"]["models"]
        self.assertIs(tts["qwen3-tts"]["enabled"], True)
        self.assertIs(tts["cosyvoice3"]["enabled"], False)
        asr = payload["domains"]["ASR"]["models"]
        self.assertIs(asr["paraformer-zh"]["enabled"], True)
        self.assertIs(asr["sensevoice-small"]["enabled"], False)
        self.assertIs(
            payload["domains"]["OCR"]["models"]["mineru"]["enabled"], False)
        self.assertIs(
            payload["domains"]["PADDLEOCR"]["models"]["vl"]["enabled"], True)
        self.assertIs(
            payload["domains"]["PADDLEOCR"]["models"]["v6"]["enabled"], False)


class ClusterConfigRound1FixTests(unittest.TestCase):
    """Task2 fix round1：C1/I1/I2/I3 中心保存与下发边界。"""

    def setUp(self):
        self._old_servers = imagehub._settings.get("servers")
        self._old_settings_file = imagehub.SETTINGS_FILE
        self._dir = tempfile.mkdtemp(prefix="imagehub-cluster-r1-")
        imagehub.SETTINGS_FILE = os.path.join(self._dir, "settings.json")
        imagehub._settings["servers"] = [
            _server("srv-a", "tok-a", mg=(0, 1, 2))]
        self.c = TestClient(imagehub.app)

    def tearDown(self):
        imagehub.SETTINGS_FILE = self._old_settings_file
        imagehub._settings["servers"] = self._old_servers or []

    def _patch(self, body):
        return self.c.patch("/api/servers/srv-a", json=body, headers=ADMIN)

    def _payload(self):
        return self.c.get("/api/cluster/config",
                          headers={"X-Agent-Token": "tok-a"}).json()

    def test_c1_existing_old_img_vid_rows_preserve_legacy_enabled_on_patch(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1, 2]
        old_models = {
            "qwen": {"gpus": [0], "workers": 1, "cards": 1,
                     "concurrency": 1}}
        for legacy_me in (None, {}, {"zimage": True}):
            with self.subTest(legacy_me=legacy_me):
                srv = _server("srv-a", "tok-a", mg=(0, 1, 2))
                srv["domains"] = {"IMG": {
                    "enabled": True, "managed": True,
                    "models": copy.deepcopy(old_models)}}
                if legacy_me is not None:
                    srv["domains"]["IMG"]["model_enabled"] = dict(legacy_me)
                imagehub._settings["servers"] = [srv]
                before = copy.deepcopy(srv)
                payload = self._payload()
                self.assertIs(
                    payload["domains"]["IMG"]["models"]["qwen"]["enabled"],
                    True)
                self.assertEqual(imagehub._settings["servers"][0], before)
                # 旧客户端：原样 PATCH 同一 models（不带 enabled）
                r = self._patch({"domains": {"IMG": {
                    "enabled": True, "managed": True,
                    "models": copy.deepcopy(old_models),
                    "model_enabled": {"zimage": False}}}})
                self.assertEqual(r.status_code, 200, r.text)
                saved = imagehub._server_cfg_by_id("srv-a")
                self.assertIs(
                    saved["domains"]["IMG"]["models"]["qwen"]["enabled"],
                    True)
                # 新增行没有旧有效 enabled：默认 false，不自动启用
                r = self._patch({"domains": {"IMG": {
                    "enabled": True, "managed": True,
                    "models": {
                        "qwen": copy.deepcopy(old_models["qwen"]),
                        "moss": {"gpus": [1], "workers": 1,
                                 "cards": 1, "concurrency": 1},
                    }}}})
                self.assertEqual(r.status_code, 200, r.text)
                saved = imagehub._server_cfg_by_id("srv-a")
                self.assertIs(
                    saved["domains"]["IMG"]["models"]["qwen"]["enabled"],
                    True)
                self.assertIs(
                    saved["domains"]["IMG"]["models"]["moss"]["enabled"],
                    False)

    def test_c1_existing_old_vid_row_preserves_enabled_on_patch(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1]
        srv["domains"] = {"VID": {
            "enabled": True, "managed": True,
            "models": {"h3v": {"gpus": [1], "workers": 1,
                               "cards": 1, "concurrency": 1}}}}
        old = copy.deepcopy(srv)
        payload = self._payload()
        self.assertIs(payload["domains"]["VID"]["models"]["h3v"]["enabled"],
                      True)
        r = self._patch({"domains": {"VID": {
            "enabled": True, "managed": True,
            "models": {"h3v": {"gpus": [1], "workers": 1,
                               "cards": 1, "concurrency": 1}}}}})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        self.assertIs(
            saved["domains"]["VID"]["models"]["h3v"]["enabled"], True)
        self.assertEqual(saved["config_revision"], 1)
        self.assertEqual(old["domains"]["VID"]["models"]["h3v"].get("enabled"),
                         None)

    def test_i1_tts_asr_saved_rows_all_explicit_bool_and_roundtrip(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1]
        r = self._patch({"domains": {
            "TTS": {"enabled": True, "managed": True,
                    "tts_gpu_workers": {"0": 1},
                    "models": {"cosyvoice3": {
                        "enabled": True, "gpus": [0], "workers": 2,
                        "cards": 1, "concurrency": 2}}},
            "ASR": {"enabled": True, "managed": True,
                    "models": {"paraformer-zh": {
                        "enabled": True, "gpus": [1], "workers": 2,
                        "cards": 1, "concurrency": 2}}},
        }})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        for domain in ("TTS", "ASR"):
            rows = saved["domains"][domain]["models"]
            self.assertGreater(len(rows), 1)
            for m, row in rows.items():
                self.assertIsInstance(row.get("enabled"), bool,
                                      f"{domain}.{m} enabled 缺失")
                if m not in ("cosyvoice3", "paraformer-zh"):
                    self.assertIs(row["enabled"], False)
        # 共享 cleaner 缺省行也必须显式 enabled=false
        tts_clean = imagehub._clean_tts_models({
            "cosyvoice3": {"enabled": True, "gpus": [0], "workers": 2}},
            allowed_gpus=[0, 1], base={})
        asr_clean = imagehub._clean_asr_models({
            "paraformer-zh": {"enabled": True, "gpus": [1], "workers": 2}},
            allowed_gpus=[0, 1], base={})
        for clean in (tts_clean, asr_clean):
            for m, row in clean.items():
                self.assertIsInstance(row.get("enabled"), bool,
                                      f"cleaner {m} enabled 缺失")
        payload = self._payload()
        for domain in ("TTS", "ASR"):
            for m, row in payload["domains"][domain]["models"].items():
                self.assertIsInstance(row.get("enabled"), bool,
                                      f"payload {domain}.{m}")
        # GET 后原样 PATCH 必须 200 且幂等
        body = {"domains": {d: {
            "enabled": payload["domains"][d]["enabled"],
            "managed": True,
            "models": copy.deepcopy(payload["domains"][d]["models"]),
            **({"tts_gpu_workers":
                payload["domains"][d]["tts_gpu_workers"]}
               if d == "TTS" else {}),
        } for d in ("TTS", "ASR")}}
        rev_before = saved["config_revision"]
        r = self._patch(body)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(imagehub._server_cfg_by_id("srv-a")
                         ["config_revision"], rev_before)

    def test_i2_img_row_enabled_conflicts_with_legacy_model_enabled_400(self):
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0]
        srv["config_revision"] = 4
        original = copy.deepcopy(srv)
        for row_enabled, legacy in ((True, False), (False, True)):
            with self.subTest(row=row_enabled, legacy=legacy):
                imagehub._settings["servers"][0] = copy.deepcopy(original)
                r = self._patch({"domains": {"IMG": {
                    "enabled": True, "managed": True,
                    "models": {"qwen": {
                        "enabled": row_enabled, "gpus": [0],
                        "workers": 1, "cards": 1, "concurrency": 1}},
                    "model_enabled": {"qwen": legacy}}}})
                self.assertEqual(r.status_code, 400, r.text)
                self.assertEqual(imagehub._settings["servers"][0], original)

    def test_i3_img_default_concurrency_derived_and_group_capacity(self):
        import placement
        srv = imagehub._settings["servers"][0]
        srv["gpus_cached"] = [0, 1]
        r = self._patch({"domains": {"IMG": {
            "enabled": True, "managed": True,
            "models": {"qwen": {
                "enabled": True, "gpus": [0, 1], "workers": 4,
                "workers_map": {"0": 4, "1": 2}, "cards": 2}}}}})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        cfg = saved["domains"]["IMG"]["models"]["qwen"]
        self.assertEqual(cfg["concurrency"], 3)
        groups = placement.group_candidates(saved, "IMG", "qwen", [0, 1])
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["workers"], 6)
        self.assertEqual(groups[0]["capacity"], 3)
        self.assertEqual(groups[0]["workers_map"], {"0": 4, "1": 2})


class ClusterConfigCleanerBaseCompatTests(unittest.TestCase):
    """Minor5：共享 cleaner 对 base 已有旧行无 enabled 也补显式 bool。"""

    def test_cleaner_base_old_rows_get_explicit_enabled(self):
        tts = imagehub._clean_tts_models(
            {"cosyvoice3": {"enabled": True, "gpus": [0], "workers": 2}},
            allowed_gpus=[0, 1, 2],
            base={"indextts2": {"gpus": [1], "workers": 2,
                                "cards": 1, "concurrency": 2},
                  "moss": {"gpus": [2], "workers": 0,
                           "cards": 1, "concurrency": 0}})
        for m, row in tts.items():
            self.assertIsInstance(row.get("enabled"), bool, m)
        self.assertIs(tts["indextts2"]["enabled"], True)
        self.assertIs(tts["moss"]["enabled"], False)
        self.assertIs(tts["cosyvoice3"]["enabled"], True)
        asr = imagehub._clean_asr_models(
            {"paraformer-zh": {"enabled": False, "gpus": [0],
                               "workers": 1}},
            allowed_gpus=[0, 1],
            base={"sensevoice-small": {"gpus": [1], "workers": 2,
                                       "cards": 1, "concurrency": 2},
                  "whisper-large-v3-turbo": {"gpus": [], "workers": 0,
                                             "cards": 1, "concurrency": 0}})
        for m, row in asr.items():
            self.assertIsInstance(row.get("enabled"), bool, m)
        self.assertIs(asr["sensevoice-small"]["enabled"], True)
        self.assertIs(asr["whisper-large-v3-turbo"]["enabled"], False)
        self.assertIs(asr["paraformer-zh"]["enabled"], False)


class LocalSettingsEnabledSyncTests(unittest.TestCase):
    """Task2 fix round1 I4：本机 /api/settings 两表示同步与 comfy 统一开关。"""

    def setUp(self):
        self._old_settings = copy.deepcopy(imagehub._settings)
        self._old_settings_file = imagehub.SETTINGS_FILE
        self._dir = tempfile.mkdtemp(prefix="imagehub-local-enabled-")
        imagehub.SETTINGS_FILE = os.path.join(self._dir, "settings.json")
        imagehub._settings.update({
            "img_models": {}, "model_enabled": {}, "tts_models": {},
            "asr_models": {}, "tts_gpu_workers": {"0": 1},
            "servers": [], "local_domains": {}})
        self.c = TestClient(imagehub.app)
        self.p_gpu = mock.patch.object(imagehub, "_gpu_indices",
                                       return_value=[0, 1])
        self.p_tts = mock.patch.object(imagehub, "_apply_tts_worker_specs")
        self.p_gpu.start()
        self.p_tts.start()

    def tearDown(self):
        self.p_gpu.stop()
        self.p_tts.stop()
        imagehub._settings.clear()
        imagehub._settings.update(self._old_settings)
        imagehub.SETTINGS_FILE = self._old_settings_file

    def test_i4_img_row_enabled_syncs_model_enabled_and_comfy_visible(self):
        r = self.c.post("/api/settings", headers=ADMIN, json={
            "img_models": {
                "qwen": {"gpus": [0], "workers": 1, "cards": 1,
                         "enabled": False},
                "zimage": {"gpus": [1], "workers": 1, "cards": 1,
                           "enabled": True},
            }})
        self.assertEqual(r.status_code, 200, r.text)
        g = self.c.get("/api/settings").json()
        self.assertIs(g["model_enabled"].get("qwen"), False)
        self.assertIs(g["model_enabled"].get("zimage"), True)
        self.assertFalse(imagehub._model_enabled("qwen"))
        self.assertTrue(imagehub._model_enabled("zimage"))
        self.assertEqual(imagehub._comfy_visible_gpus(), [1])

    def test_i4_old_client_model_enabled_only_syncs_row(self):
        r = self.c.post("/api/settings", headers=ADMIN, json={
            "img_models": {"qwen": {"gpus": [0], "workers": 1,
                                    "cards": 1, "enabled": False},
                           "zimage": {"gpus": [1], "workers": 1,
                                      "cards": 1, "enabled": False}}})
        self.assertEqual(r.status_code, 200, r.text)
        r = self.c.post("/api/settings", headers=ADMIN,
                        json={"model_enabled": {"qwen": True}})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(imagehub._model_enabled("qwen"))
        self.assertIs(
            imagehub._settings["img_models"]["qwen"].get("enabled"), True)
        g = self.c.get("/api/settings").json()
        self.assertIs(g["model_enabled"].get("qwen"), True)
        self.assertEqual(imagehub._comfy_visible_gpus(), [0])

    def test_i4_same_request_conflict_400_atomic(self):
        r = self.c.post("/api/settings", headers=ADMIN, json={
            "img_models": {"qwen": {"gpus": [0], "workers": 1,
                                    "cards": 1, "enabled": False}}})
        self.assertEqual(r.status_code, 200, r.text)
        before = copy.deepcopy(imagehub._settings)
        r = self.c.post("/api/settings", headers=ADMIN, json={
            "img_models": {"qwen": {"gpus": [0], "workers": 1,
                                    "cards": 1, "enabled": False}},
            "model_enabled": {"qwen": True}})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(imagehub._settings, before)

    def test_local_unconfigured_default_disabled_legacy_row_enabled(self):
        self.assertFalse(imagehub._model_enabled("qwen"))
        self.assertFalse(imagehub._model_enabled("flux2klein"))
        imagehub._settings["img_models"] = {
            "qwen": {"gpus": [0], "workers": 1}}
        self.assertTrue(imagehub._model_enabled("qwen"))
        imagehub._settings["model_enabled"] = {"flux2klein": True}
        self.assertTrue(imagehub._model_enabled("flux2klein"))


class ClusterConfigDisabledVidModelTests(unittest.TestCase):
    """VID 行明确 enabled=false 时放宽 GPU 数量/受管范围校验。"""

    def setUp(self):
        self._old_servers = imagehub._settings.get("servers")
        self._old_settings_file = imagehub.SETTINGS_FILE
        self._dir = tempfile.mkdtemp(prefix="imagehub-cluster-disabled-vid-")
        imagehub.SETTINGS_FILE = os.path.join(self._dir, "settings.json")
        self._reset_servers()
        self.c = TestClient(imagehub.app)

    def tearDown(self):
        imagehub.SETTINGS_FILE = self._old_settings_file
        imagehub._settings["servers"] = self._old_servers or []

    def _reset_servers(self):
        imagehub._settings["servers"] = [
            _server("srv-a", "tok-a", mg=(0, 1, 2, 3, 4))]

    def _patch(self, body):
        return self.c.patch("/api/servers/srv-a", json=body, headers=ADMIN)

    def _patch_vid_row(self, model, row):
        return self._patch({"domains": {"VID": {
            "enabled": True, "models": {model: row}}}})

    def test_vid_disabled_h3ray_accepts_any_gpu_count_and_keeps_disabled(self):
        for gpus in ([], [0], [0, 1, 2]):
            with self.subTest(gpus=gpus):
                self._reset_servers()
                r = self._patch_vid_row("h3ray", {
                    "enabled": False, "gpus": list(gpus),
                    "workers": 1, "cards": 1, "concurrency": 1})
                self.assertEqual(r.status_code, 200, r.text)
                saved = imagehub._server_cfg_by_id("srv-a")
                row = saved["domains"]["VID"]["models"]["h3ray"]
                self.assertIs(row["enabled"], False)
                self.assertEqual(row["gpus"], sorted(gpus))

    def test_vid_disabled_h3ray_ignores_invalid_gpu_and_workers_map(self):
        r = self._patch_vid_row("h3ray", {
            "enabled": False, "gpus": [0, 9], "workers": 1,
            "workers_map": {"0": 2, "9": 3, "bad": 4}})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        row = saved["domains"]["VID"]["models"]["h3ray"]
        self.assertIs(row["enabled"], False)
        self.assertEqual(row["gpus"], [0])
        self.assertEqual(row.get("workers_map"), {"0": 2})
        self.assertEqual(row["workers"], 2)

    def test_vid_enabled_h3ray_still_requires_exactly_two_gpus(self):
        r = self._patch_vid_row("h3ray", {
            "enabled": True, "gpus": [0], "workers": 1})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertIn("Raylight 双卡必须是正好 2 张 GPU", r.text)
        self._reset_servers()
        r = self._patch_vid_row("h3ray", {
            "enabled": True, "gpus": [0, 1], "workers": 1})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        row = saved["domains"]["VID"]["models"]["h3ray"]
        self.assertIs(row["enabled"], True)
        self.assertEqual(row["gpus"], [0, 1])

    def test_vid_legacy_h3ray_without_enabled_stays_strict(self):
        r = self._patch_vid_row("h3ray", {"gpus": [0], "workers": 1})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertIn("Raylight 双卡必须是正好 2 张 GPU", r.text)

    def test_vid_h3v_k6_disabled_relaxed_and_enabled_strict(self):
        cases = (
            ("h3v", [0, 1, 2], "Tela 视频可选 1~2 张 GPU"),
            ("k6", [0, 1, 2, 3, 4], "k6 可选 1~4 张 GPU"),
        )
        for model, over_gpus, message in cases:
            with self.subTest(model=model, enabled=False):
                self._reset_servers()
                r = self._patch_vid_row(model, {
                    "enabled": False, "gpus": over_gpus, "workers": 1})
                self.assertEqual(r.status_code, 200, r.text)
                saved = imagehub._server_cfg_by_id("srv-a")
                row = saved["domains"]["VID"]["models"][model]
                self.assertIs(row["enabled"], False)
                self.assertEqual(row["gpus"], sorted(over_gpus))
            with self.subTest(model=model, enabled=True):
                self._reset_servers()
                r = self._patch_vid_row(model, {
                    "enabled": True, "gpus": over_gpus, "workers": 1})
                self.assertEqual(r.status_code, 400, r.text)
                self.assertIn(message, r.text)

    def test_vid_enabled_row_still_rejects_removed_gpu(self):
        r = self._patch_vid_row("h3ray", {
            "enabled": True, "gpus": [9], "workers": 1})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertIn("GPU 不在该服务器受管范围", r.text)
