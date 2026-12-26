"""LLM 域配置链路测试：中心清洗/下发/patch 与节点校验/落盘。"""
import os
import tempfile
import time
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="imagehub-llm-config-")
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ["IMAGEHUB_ADMIN_TOKEN"] = "test-admin-token"

import app as imagehub  # noqa: E402
import placement  # noqa: E402
import placement_runtime  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

ADMIN = {"X-Admin-Token": "test-admin-token"}
ALLOWED = [0, 1, 2, 3]


def _llm_row(**over):
    row = {"enabled": True, "unit": "qwen.service", "kind": "vllm",
           "gpus": [2, 3], "port": 8001, "concurrency": 8}
    row.update(over)
    return row


def _cleaned_llm_row(**over):
    row = {
        "enabled": True,
        "unit": "qwen.service",
        "kind": "vllm",
        "gpus": [2, 3],
        "port": 8001,
        "concurrency": 8,
        "health_path": "/health",
        "cards": 2,
        "workers": 1,
        "workers_map": {"2": 1, "3": 0},
    }
    row.update(over)
    return row


def _input_llm_row(**over):
    row = {"enabled": True, "unit": "qwen.service", "kind": "vllm",
           "gpus": [2, 3], "port": 8001, "concurrency": 8,
           "health_path": "/health"}
    row.update(over)
    return row


def _server(sid, token, gpus=(0, 1, 2, 3), domains=None, enabled=True):
    return {"id": sid, "label": sid, "address": "192.168.0.99",
            "enabled": enabled, "drain": False,
            "domains": domains or {},
            "agent_token_hash": imagehub._agent_hash(token),
            "managed_gpus_cached": list(gpus),
            "gpus_cached": list(gpus),
            "gpus_cached_at": time.time(),
            "config_epoch": "ep-" + sid, "config_revision": 0}


def _snap(rev, epoch="e1", domains=None):
    return {"ok": True, "schema_version": 1, "server_id": "srv-a",
            "epoch": epoch, "revision": rev,
            "domains": domains or {}}


class LlmConfigCenterTests(unittest.TestCase):
    def setUp(self):
        self._old_servers = imagehub._settings.get("servers")
        self._old_local_hash = imagehub._settings.get("local_agent_token_hash")
        self._old_settings_file = imagehub.SETTINGS_FILE
        self._dir = tempfile.mkdtemp(prefix="imagehub-llm-center-")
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

    def test_clean_cluster_models_llm_normalizes(self):
        out = imagehub._clean_cluster_models(
            "LLM", {"m1": _llm_row()}, ALLOWED)
        self.assertEqual(out, {"m1": _cleaned_llm_row()})
        self.assertEqual(
            imagehub._clean_cluster_models("LLM", {}, ALLOWED), {})

    def test_clean_cluster_models_llm_rejects_invalid(self):
        bad_cases = (
            {"m1": _llm_row(kind="bad")},
            {"m1": _llm_row(unit="../x")},
            {"m1": _llm_row(gpus=[9])},
            {"m1": _llm_row(gpus=[])},
            {"m1": _llm_row(port=0)},
            {"m1": _llm_row(concurrency=0)},
            {"m1": _llm_row(enabled="yes")},
            {"m1": _llm_row(extra=1)},
            {"m1": _llm_row(unit="a.service", port=8001),
             "m2": _llm_row(unit="a.service", port=8002)},
            {"m1": _llm_row(unit="a.service", port=8001),
             "m2": _llm_row(unit="b.service", port=8001)},
        )
        for bad in bad_cases:
            with self.subTest(bad=bad), self.assertRaises(HTTPException) as cm:
                imagehub._clean_cluster_models("LLM", bad, ALLOWED)
            self.assertEqual(cm.exception.status_code, 400)
        for bad in (None, [], "x"):
            with self.subTest(bad=bad), self.assertRaises(HTTPException) as cm:
                imagehub._clean_cluster_models("LLM", bad, ALLOWED)
            self.assertEqual(cm.exception.status_code, 400)

    def test_payload_outputs_llm_domain(self):
        srv = imagehub._settings["servers"][0]
        srv["domains"] = {"LLM": {
            "enabled": True,
            "models": {"m1": _cleaned_llm_row()}}}
        payload = imagehub._cluster_config_payload(srv)
        self.assertEqual(
            payload["domains"]["LLM"],
            {"enabled": True, "models": {"m1": _input_llm_row()}})
        row = payload["domains"]["LLM"]["models"]["m1"]
        for key in ("cards", "workers", "workers_map"):
            self.assertNotIn(key, row)

    def test_clean_cluster_models_llm_ignores_derived_and_rejects_unknown(self):
        row = {**_llm_row(), "cards": 99, "workers": 99,
               "workers_map": {"2": 99}}
        out = imagehub._clean_cluster_models("LLM", {"m1": row}, ALLOWED)
        self.assertEqual(out, {"m1": _cleaned_llm_row()})
        with self.assertRaises(HTTPException) as cm:
            imagehub._clean_cluster_models(
                "LLM", {"m1": {**_llm_row(), "cards": 2, "bogus": 1}},
                ALLOWED)
        self.assertEqual(cm.exception.status_code, 400)

    def test_payload_omits_llm_when_unconfigured(self):
        imagehub._settings["servers"] = [
            _server("srv-a", "tok-a", domains={
                "IMG": {"enabled": True, "managed": True, "models": {
                    "qwen": {"enabled": True, "gpus": [0], "workers": 1}}}}),
            _server("srv-b", "tok-b"),
        ]
        for srv in imagehub._settings["servers"]:
            payload = imagehub._cluster_config_payload(srv)
            self.assertNotIn("LLM", payload["domains"])
        r = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertNotIn("LLM", r.json()["domains"])

    def test_patch_llm_models_roundtrip_and_clear(self):
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"LLM": {"enabled": True,
                                "models": {"m1": _llm_row()}}}})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        self.assertIs(saved["domains"]["LLM"]["enabled"], True)
        self.assertEqual(saved["domains"]["LLM"]["models"],
                         {"m1": _cleaned_llm_row()})

        r = self.c.get("/api/cluster/config",
                       headers={"X-Agent-Token": "tok-a"})
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertIs(d["domains"]["LLM"]["enabled"], True)
        self.assertEqual(d["domains"]["LLM"]["models"],
                         {"m1": _input_llm_row()})

        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"LLM": {"enabled": False, "models": {}}}})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        self.assertIs(saved["domains"]["LLM"]["enabled"], False)
        self.assertEqual(saved["domains"]["LLM"]["models"], {})

    def test_patch_llm_out_of_range_gpu_400(self):
        srv = imagehub._server_cfg_by_id("srv-a")
        original = dict(srv.get("domains") or {})
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"LLM": {"enabled": True, "models": {
                "m1": _llm_row(gpus=[9])}}}})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(
            (imagehub._server_cfg_by_id("srv-a") or {}).get("domains"),
            original)

    def test_patch_llm_ignores_forged_cards(self):
        row = {**_llm_row(), "cards": 99, "workers": 99,
               "workers_map": {"2": 99}}
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"LLM": {"enabled": True, "models": {"m1": row}}}})
        self.assertEqual(r.status_code, 200, r.text)
        saved = imagehub._server_cfg_by_id("srv-a")
        got = saved["domains"]["LLM"]["models"]["m1"]
        self.assertEqual(got["cards"], 2)
        self.assertEqual(got["workers"], 1)
        self.assertEqual(got["workers_map"], {"2": 1, "3": 0})

    def test_patch_back_get_servers_llm_row(self):
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"LLM": {"enabled": True,
                                "models": {"m1": _llm_row()}}}})
        self.assertEqual(r.status_code, 200, r.text)
        before = imagehub._server_cfg_by_id("srv-a")["domains"]["LLM"]
        with mock.patch.object(imagehub, "api_gpu", return_value=[]):
            r = self.c.get("/api/servers", headers=ADMIN)
        self.assertEqual(r.status_code, 200, r.text)
        srv = next(s for s in r.json()["servers"] if s["id"] == "srv-a")
        llm_domain = srv["domains"]["LLM"]
        self.assertEqual(llm_domain["models"]["m1"]["cards"], 2)
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN,
                         json={"domains": {"LLM": llm_domain}})
        self.assertEqual(r.status_code, 200, r.text)
        after = imagehub._server_cfg_by_id("srv-a")["domains"]["LLM"]
        self.assertEqual(after, before)

    def test_patch_llm_apikey_optional_and_clear(self):
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"LLM": {"enabled": True, "models": {
                "m1": _llm_row(apikey="sk-unit-1")}}}})
        self.assertEqual(r.status_code, 200, r.text)
        row = imagehub._server_cfg_by_id("srv-a")["domains"]["LLM"]["models"]["m1"]
        self.assertEqual(row["apikey"], "sk-unit-1")
        payload = imagehub._cluster_config_payload(
            imagehub._server_cfg_by_id("srv-a"))
        self.assertEqual(
            payload["domains"]["LLM"]["models"]["m1"]["apikey"], "sk-unit-1")
        # 再保存空 apikey 表示不需要 Key，配置中清空
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"LLM": {"enabled": True, "models": {
                "m1": _llm_row(apikey="")}}}})
        self.assertEqual(r.status_code, 200, r.text)
        row = imagehub._server_cfg_by_id("srv-a")["domains"]["LLM"]["models"]["m1"]
        self.assertNotIn("apikey", row)
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"LLM": {"enabled": True, "models": {
                "m1": _llm_row(apikey="bad\nkey")}}}})
        self.assertEqual(r.status_code, 400, r.text)
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"LLM": {"enabled": True, "models": {
                "m1": _llm_row(aliases=["alias-a", "alias-b"])}}}})
        self.assertEqual(r.status_code, 200, r.text)
        row = imagehub._server_cfg_by_id("srv-a")["domains"]["LLM"]["models"]["m1"]
        self.assertEqual(row["aliases"], ["alias-a", "alias-b"])
        self.assertIn("alias-a", imagehub.llm_entry.configured_models())
        self.assertEqual(imagehub.llm_entry.resolve_model("alias-a"), "m1")
        self.assertEqual(imagehub.llm_entry.resolve_model("m1"), "m1")
        self.assertIsNone(imagehub.llm_entry.resolve_model("no-such"))


class LlmConfigNodeTests(unittest.TestCase):
    def setUp(self):
        self._old_settings = imagehub._settings
        self._old_settings_file = imagehub.SETTINGS_FILE
        self._old_cache = imagehub.CLUSTER_CONFIG_CACHE
        self._old_cfg = dict(imagehub._CLUSTER_CFG)
        self.dir = tempfile.mkdtemp(prefix="imagehub-llm-node-")
        imagehub.SETTINGS_FILE = os.path.join(self.dir, "settings.json")
        imagehub.CLUSTER_CONFIG_CACHE = os.path.join(
            self.dir, "cluster-config.json")
        imagehub._settings = imagehub._load_settings()
        imagehub._settings["llm_models"] = {}
        imagehub._CLUSTER_CFG.update({
            "epoch": "", "revision": 0, "applied_at": 0.0,
            "last_try": 0.0, "last_error": "", "pending_restart": [],
            "pending_revisions": {}, "pending_applied_at": {},
            "pending_ready_instances": {}, "retry_pending": False,
            "snapshot": None, "loaded": True})
        self.p = mock.patch.object(
            imagehub, "_gpu_indices", return_value=ALLOWED)
        self.p.start()

    def tearDown(self):
        self.p.stop()
        imagehub._settings = self._old_settings
        imagehub.SETTINGS_FILE = self._old_settings_file
        imagehub.CLUSTER_CONFIG_CACHE = self._old_cache
        imagehub._CLUSTER_CFG.clear()
        imagehub._CLUSTER_CFG.update(self._old_cfg)

    def test_validate_llm_block(self):
        with mock.patch.object(imagehub, "_cluster_cfg_allowed_gpus",
                               return_value=ALLOWED):
            cleaned = imagehub._cluster_cfg_validate({"LLM": {
                "enabled": True, "models": {"m1": _llm_row()}}})
            self.assertEqual(cleaned, {"LLM": {
                "enabled": True, "models": {"m1": _cleaned_llm_row()}}})
            for key, value in (("cards", 99), ("workers", 99),
                               ("workers_map", {"2": 99})):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    imagehub._cluster_cfg_validate({"LLM": {
                        "enabled": True, "models": {
                            "m1": {**_llm_row(), key: value}}}})
            with self.assertRaises(ValueError):
                imagehub._cluster_cfg_validate({"LLM": {
                    "enabled": True, "models": {
                        "m1": {**_llm_row(), "bogus": 1}}}})
            cleaned = imagehub._cluster_cfg_validate({"LLM": {
                "enabled": False, "models": {}}})
            self.assertEqual(cleaned, {"LLM": {
                "enabled": False, "models": {}}})
            # 缺省 enabled 与中心口径一致为 false
            cleaned = imagehub._cluster_cfg_validate({"LLM": {
                "models": {}}})
            self.assertEqual(cleaned, {"LLM": {
                "enabled": False, "models": {}}})

    def test_validate_llm_invalid_unit_raises(self):
        with mock.patch.object(imagehub, "_cluster_cfg_allowed_gpus",
                               return_value=ALLOWED):
            for bad in (_llm_row(unit="../x"), _llm_row(unit="-bad"),
                        _llm_row(unit="a/b"), _llm_row(unit="a" * 121),
                        _llm_row(gpus=[9])):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    imagehub._cluster_cfg_validate({"LLM": {
                        "enabled": True, "models": {"m1": bad}}})
            with self.assertRaises(ValueError):
                imagehub._cluster_cfg_validate({"LLM": {
                    "enabled": True, "models": {
                        "m1": _llm_row(unit="a.service", port=8001),
                        "m2": _llm_row(unit="a.service", port=8002)}}})

    def test_apply_llm_models_and_clear(self):
        d = _snap(1, epoch="e-llm", domains={"LLM": {
            "enabled": True, "models": {"m1": _llm_row()}}})
        with mock.patch.object(imagehub, "_apply_tts_worker_specs"):
            self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertEqual(imagehub._settings["llm_models"],
                         {"m1": _cleaned_llm_row()})
        self.assertIs(imagehub._settings["local_domains"]["LLM"], True)

        d2 = _snap(2, epoch="e-llm", domains={"LLM": {
            "enabled": False, "models": {}}})
        with mock.patch.object(imagehub, "_apply_tts_worker_specs"):
            self.assertEqual(imagehub._cluster_cfg_apply(d2), "applied")
        self.assertEqual(imagehub._settings["llm_models"], {})
        self.assertIs(imagehub._settings["local_domains"]["LLM"], False)

    def test_local_server_cfg_llm_block(self):
        imagehub._settings["llm_models"] = {}
        cfg = imagehub._cluster_local_server_cfg()
        self.assertNotIn("LLM", cfg["domains"])
        imagehub._settings["llm_models"] = {"m1": _cleaned_llm_row()}
        cfg = imagehub._cluster_local_server_cfg()
        self.assertIn("LLM", cfg["domains"])
        self.assertEqual(cfg["domains"]["LLM"]["models"],
                         {"m1": _cleaned_llm_row()})
        self.assertIn("enabled", cfg["domains"]["LLM"])


class LlmConfigEndToEndTests(unittest.TestCase):
    def setUp(self):
        self._old_settings = imagehub._settings
        self._old_settings_file = imagehub.SETTINGS_FILE
        self._old_cache = imagehub.CLUSTER_CONFIG_CACHE
        self._old_cfg = dict(imagehub._CLUSTER_CFG)
        self.dir = tempfile.mkdtemp(prefix="imagehub-llm-e2e-")
        imagehub.SETTINGS_FILE = os.path.join(self.dir, "settings.json")
        imagehub.CLUSTER_CONFIG_CACHE = os.path.join(
            self.dir, "cluster-config.json")
        imagehub._settings = imagehub._load_settings()
        imagehub._settings["servers"] = [_server("srv-a", "tok-a")]
        imagehub._settings["local_agent_token_hash"] = ""
        imagehub._settings["llm_models"] = {}
        imagehub._CLUSTER_CFG.update({
            "epoch": "", "revision": 0, "applied_at": 0.0,
            "last_try": 0.0, "last_error": "", "pending_restart": [],
            "pending_revisions": {}, "pending_applied_at": {},
            "pending_ready_instances": {}, "retry_pending": False,
            "snapshot": None, "loaded": True})
        self.p = mock.patch.object(
            imagehub, "_gpu_indices", return_value=ALLOWED)
        self.p.start()
        self.c = TestClient(imagehub.app)

    def tearDown(self):
        self.p.stop()
        imagehub._settings = self._old_settings
        imagehub.SETTINGS_FILE = self._old_settings_file
        imagehub.CLUSTER_CONFIG_CACHE = self._old_cache
        imagehub._CLUSTER_CFG.clear()
        imagehub._CLUSTER_CFG.update(self._old_cfg)

    def test_center_payload_applies_on_node(self):
        r = self.c.patch("/api/servers/srv-a", headers=ADMIN, json={
            "domains": {"LLM": {"enabled": True,
                                "models": {"m1": _llm_row()}}}})
        self.assertEqual(r.status_code, 200, r.text)
        srv = imagehub._server_cfg_by_id("srv-a")
        payload = imagehub._cluster_config_payload(srv)
        llm = payload["domains"]["LLM"]
        self.assertIs(llm["enabled"], True)
        row = llm["models"]["m1"]
        self.assertEqual(row, _input_llm_row())
        for key in ("cards", "workers", "workers_map"):
            self.assertNotIn(key, row)
        with mock.patch.object(imagehub, "_apply_tts_worker_specs"):
            result = imagehub._cluster_cfg_apply(payload)
        self.assertEqual(result, "applied")
        self.assertEqual(imagehub._settings["llm_models"],
                         {"m1": _cleaned_llm_row()})
        self.assertIs(imagehub._settings["local_domains"]["LLM"], True)


class LlmDomainSetsTests(unittest.TestCase):
    def test_domain_sets_include_llm(self):
        for coll in (imagehub._DOMAINS, imagehub._CLUSTER_DOMAINS,
                     placement._DOMAINS, placement_runtime.DOMAINS):
            self.assertIn("LLM", coll)
        self.assertEqual(placement._WORKER_DEFAULT["LLM"], 1)
        self.assertIn("LLM", imagehub._NODE_OBS_DOMAINS)
        self.assertIn("LLM", imagehub._DEPLOY_GATE_EXTRA_DOMAINS)
        self.assertNotIn("LLM", imagehub._CLUSTER_MODEL_DOMAINS)
        self.assertIn("llm_models", imagehub._DEF_SETTINGS)
        self.assertIn("llm_models", imagehub._EFFECTIVE_CFG_KEYS)
