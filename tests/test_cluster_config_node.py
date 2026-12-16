import json
import os
import stat
import tempfile
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="imagehub-cluster-node-")
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))

import app as imagehub  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def _snap(rev, epoch="e1", domains=None):
    return {"ok": True, "schema_version": 1, "server_id": "srv-a",
            "epoch": epoch, "revision": rev,
            "domains": domains or {}}


class ClusterConfigNodeTests(unittest.TestCase):
    def setUp(self):
        self._old_settings = imagehub._settings
        self._old_settings_file = imagehub.SETTINGS_FILE
        self._old_cache = imagehub.CLUSTER_CONFIG_CACHE
        self._old_cfg = dict(imagehub._CLUSTER_CFG)
        self.dir = tempfile.mkdtemp(prefix="imagehub-cluster-node-case-")
        imagehub.SETTINGS_FILE = os.path.join(self.dir, "settings.json")
        imagehub.CLUSTER_CONFIG_CACHE = os.path.join(
            self.dir, "cluster-config.json")
        imagehub._settings = imagehub._load_settings()
        imagehub._settings["managed_gpus"] = [0]
        imagehub._settings["img_models"] = {}
        imagehub._settings["tts_models"] = {}
        imagehub._settings["tts_gpu_workers"] = {"0": 1}
        imagehub._settings["asr_models"] = {}
        imagehub._CLUSTER_CFG.update({
            "epoch": "", "revision": 0, "applied_at": 0.0,
            "last_try": 0.0, "last_error": "", "pending_restart": [],
            "pending_revisions": {}, "retry_pending": False,
            "snapshot": None, "loaded": True})
        self.p = mock.patch.object(imagehub, "_gpu_indices", return_value=[0])
        self.p.start()

    def tearDown(self):
        self.p.stop()
        imagehub._settings = self._old_settings
        imagehub.SETTINGS_FILE = self._old_settings_file
        imagehub.CLUSTER_CONFIG_CACHE = self._old_cache
        imagehub._CLUSTER_CFG.clear()
        imagehub._CLUSTER_CFG.update(self._old_cfg)

    def _start_ready(self, svc_key, on_ready=None):
        calls = [0]

        def alive(_key):
            calls[0] += 1
            if calls[0] == 1:
                return False
            if on_ready:
                on_ready()
            return True

        proc = mock.Mock(pid=4321)
        proc.poll.return_value = None
        with mock.patch.object(imagehub, "svc_alive", side_effect=alive), \
                mock.patch.object(imagehub.subprocess, "Popen", return_value=proc), \
                mock.patch.object(imagehub, "_k6_verify_or_stop"), \
                mock.patch.object(imagehub, "_svc_health_set"), \
                mock.patch.object(imagehub.time, "sleep"), \
                mock.patch("builtins.open", mock.mock_open()):
            self.assertTrue(imagehub.start_service(svc_key, timeout=1))

    def test_apply_img_and_cache_permissions(self):
        d = _snap(2, domains={"IMG": {"enabled": True, "models": {
            "qwen": {"gpus": [0], "workers": 2}}}})
        self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertEqual(imagehub._settings["img_models"]["qwen"]["gpus"], [0])
        self.assertEqual(imagehub._settings["img_models"]["qwen"]["workers"], 2)
        self.assertEqual(imagehub._CLUSTER_CFG["revision"], 2)
        self.assertIn("IMG", imagehub._CLUSTER_CFG["pending_restart"])
        self.assertNotIn("VID", imagehub._CLUSTER_CFG["pending_restart"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {"IMG": 2})
        mode = stat.S_IMODE(os.stat(imagehub.CLUSTER_CONFIG_CACHE).st_mode)
        self.assertEqual(mode, 0o600)
        with open(imagehub.CLUSTER_CONFIG_CACHE, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["applied"]["revision"], 2)

    def test_apply_img_preserves_unmanaged_k6_and_h3v(self):
        imagehub._settings["img_models"] = {
            "qwen": {"gpus": [0], "workers": 1},
            "k6": {"gpus": [0], "workers": 1},
            "h3v": {"gpus": [0], "workers": 1},
        }
        d = _snap(2, domains={"IMG": {"enabled": True, "models": {
            "qwen": {"gpus": [0], "workers": 2}}}})
        self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertEqual(imagehub._settings["img_models"]["k6"],
                         {"gpus": [0], "workers": 1})
        self.assertEqual(imagehub._settings["img_models"]["h3v"],
                         {"gpus": [0], "workers": 1})

    def test_apply_vid_empty_models_clears_k6_and_vid_models(self):
        imagehub._settings["img_models"] = {
            "qwen": {"gpus": [0], "workers": 1},
            "k6": {"gpus": [0], "workers": 1},
            "h3v": {"gpus": [0], "workers": 1},
            "h3ray": {"gpus": [0, 1], "workers": 1},
        }
        d = _snap(2, domains={"VID": {"enabled": True, "models": {}}})
        self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertEqual(imagehub._settings["img_models"], {
            "qwen": {"gpus": [0], "workers": 1}})

    def test_img_vid_pending_revisions_are_independent(self):
        imagehub._cluster_cfg_apply(_snap(2, domains={
            "IMG": {"enabled": True, "models": {
                "qwen": {"gpus": [0], "workers": 1}}}}))
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["IMG"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {"IMG": 2})

        imagehub._cluster_cfg_apply(_snap(3, domains={
            "VID": {"enabled": True, "models": {}}}))
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["IMG", "VID"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"],
                         {"IMG": 2, "VID": 3})

        imagehub._cluster_cfg_apply(_snap(4, domains={
            "IMG": {"enabled": True, "models": {}}}))
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"],
                         {"IMG": 4, "VID": 3})

    def test_asr_applies_without_pending_restart(self):
        imagehub._cluster_cfg_apply(_snap(2, domains={
            "ASR": {"enabled": True, "models": {
                "paraformer-zh": {"gpus": [0], "workers": 1}}}}))
        self.assertNotIn("ASR", imagehub._CLUSTER_CFG["pending_restart"])
        self.assertNotIn("ASR", imagehub._CLUSTER_CFG["pending_revisions"])

    def test_direct_start_clears_only_same_domain_and_revision(self):
        imagehub._CLUSTER_CFG.update({
            "revision": 4, "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 4, "VID": 4}})
        imagehub._cluster_cfg_cache_save(_snap(4))
        self._start_ready("qwen")
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["VID"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {"VID": 4})
        with open(imagehub.CLUSTER_CONFIG_CACHE, encoding="utf-8") as f:
            cached = json.load(f)["applied"]
        self.assertEqual(cached["pending_restart"], ["VID"])
        self.assertEqual(cached["pending_revisions"], {"VID": 4})

        imagehub._CLUSTER_CFG.update({
            "revision": 5, "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 5, "VID": 4}})

        def newer_config_arrives():
            imagehub._CLUSTER_CFG.update({
                "revision": 6, "pending_revisions": {"IMG": 6, "VID": 4}})

        self._start_ready("qwen", on_ready=newer_config_arrives)
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["IMG", "VID"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"],
                         {"IMG": 6, "VID": 4})

        imagehub._CLUSTER_CFG.update({
            "revision": 6, "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 6, "VID": 6}})
        self._start_ready("h3v")
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["IMG"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {"IMG": 6})

    def test_direct_alive_reuse_clears_same_epoch_revision(self):
        imagehub._CLUSTER_CFG.update({
            "epoch": "e-live", "revision": 4,
            "pending_restart": ["IMG"], "pending_revisions": {"IMG": 4}})
        with mock.patch.object(imagehub, "svc_alive", return_value=True), \
                mock.patch.object(imagehub, "_svc_health_set"), \
                mock.patch.object(imagehub.subprocess, "Popen") as popen:
            self.assertTrue(imagehub.start_service("qwen", timeout=1))
        popen.assert_not_called()
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], [])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {})

    def test_k6_alive_verified_reuse_clears_same_epoch_revision(self):
        imagehub._CLUSTER_CFG.update({
            "epoch": "e-k6", "revision": 5,
            "pending_restart": ["VID"], "pending_revisions": {"VID": 5}})
        with mock.patch.object(imagehub, "svc_alive", return_value=True), \
                mock.patch.object(imagehub, "_k6_loopback_ok", return_value=True), \
                mock.patch.object(imagehub, "_k6_proc_ok", return_value=True), \
                mock.patch.object(imagehub, "_k6_health_ok", return_value=True), \
                mock.patch.object(imagehub, "_svc_health_set"), \
                mock.patch.object(imagehub.subprocess, "Popen") as popen:
            self.assertTrue(imagehub.start_service("k6", timeout=1))
        popen.assert_not_called()
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], [])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {})

    def test_parent_exit_child_ready_uses_epoch_and_revision(self):
        imagehub._CLUSTER_CFG.update({
            "epoch": "e-parent", "revision": 3,
            "pending_restart": ["IMG"],
            "pending_revisions": {"IMG": 2}})
        proc = mock.Mock(pid=4321, returncode=0)
        proc.poll.return_value = 0
        with mock.patch.object(imagehub, "svc_alive",
                               side_effect=[False, False, True]), \
                mock.patch.object(imagehub.subprocess, "Popen", return_value=proc), \
                mock.patch.object(imagehub, "_k6_verify_or_stop"), \
                mock.patch.object(imagehub, "_svc_health_set"), \
                mock.patch.object(imagehub.time, "sleep"), \
                mock.patch("builtins.open", mock.mock_open()):
            self.assertTrue(imagehub.start_service("qwen", timeout=1))
        self.assertNotIn("IMG", imagehub._CLUSTER_CFG["pending_restart"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {})

    def test_comfy_start_clears_only_img_with_same_revision(self):
        imagehub._CLUSTER_CFG.update({
            "revision": 7, "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 7, "VID": 7}})
        with mock.patch.object(imagehub, "_comfy_sync_gpus", return_value=False), \
                mock.patch.object(imagehub, "_comfy_alive", side_effect=[False, True]), \
                mock.patch.object(imagehub.subprocess, "run"), \
                mock.patch.object(imagehub.time, "sleep"):
            self.assertTrue(imagehub.ensure_comfy(timeout=1))
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["VID"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {"VID": 7})

        imagehub._CLUSTER_CFG.update({
            "revision": 8, "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 8, "VID": 7}})

        def newer_config_arrives():
            imagehub._CLUSTER_CFG["revision"] = 9
            imagehub._CLUSTER_CFG["pending_revisions"]["IMG"] = 9

        alive_calls = [0]

        def alive_with_newer_config():
            alive_calls[0] += 1
            if alive_calls[0] == 1:
                return False
            newer_config_arrives()
            return True

        with mock.patch.object(imagehub, "_comfy_sync_gpus", return_value=False), \
                mock.patch.object(imagehub, "_comfy_alive",
                                  side_effect=alive_with_newer_config), \
                mock.patch.object(imagehub.subprocess, "run"), \
                mock.patch.object(imagehub.time, "sleep"):
            self.assertTrue(imagehub.ensure_comfy(timeout=1))
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["IMG", "VID"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"],
                         {"IMG": 9, "VID": 7})

    def test_direct_start_uses_domain_epoch_and_revision(self):
        imagehub._CLUSTER_CFG.update({
            "epoch": "e1", "revision": 3,
            "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 2, "VID": 3}})
        self._start_ready("qwen")
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["VID"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {"VID": 3})

        imagehub._CLUSTER_CFG.update({
            "epoch": "e1", "revision": 4,
            "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 4, "VID": 3}})

        def epoch_changes():
            imagehub._CLUSTER_CFG["epoch"] = "e2"

        self._start_ready("qwen", on_ready=epoch_changes)
        self.assertIn("IMG", imagehub._CLUSTER_CFG["pending_restart"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"]["IMG"], 4)

    def test_comfy_fast_reuse_uses_domain_epoch_and_revision(self):
        imagehub._CLUSTER_CFG.update({
            "epoch": "e1", "revision": 3,
            "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 2, "VID": 3}})
        with mock.patch.object(imagehub, "_comfy_sync_gpus", return_value=False), \
                mock.patch.object(imagehub, "_comfy_alive", return_value=True):
            self.assertTrue(imagehub.ensure_comfy(timeout=1))
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["VID"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {"VID": 3})

        imagehub._CLUSTER_CFG.update({
            "epoch": "e1", "revision": 4,
            "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 4, "VID": 3}})

        def alive_with_new_epoch():
            imagehub._CLUSTER_CFG["epoch"] = "e2"
            return True

        with mock.patch.object(imagehub, "_comfy_sync_gpus", return_value=False), \
                mock.patch.object(imagehub, "_comfy_alive",
                                  side_effect=alive_with_new_epoch):
            self.assertTrue(imagehub.ensure_comfy(timeout=1))
        self.assertIn("IMG", imagehub._CLUSTER_CFG["pending_restart"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"]["IMG"], 4)

    def test_same_revision_unchanged(self):
        d = _snap(2, domains={"IMG": {"enabled": True, "models": {
            "qwen": {"gpus": [0], "workers": 1}}}})
        imagehub._cluster_cfg_apply(d)
        self.assertEqual(imagehub._cluster_cfg_apply(d), "unchanged")

    def test_epoch_change_allows_lower_revision(self):
        imagehub._cluster_cfg_apply(_snap(5, epoch="e1", domains={}))
        d = _snap(1, epoch="e2", domains={"ASR": {"enabled": True, "models": {
            "paraformer-zh": {"gpus": [0], "workers": 1}}}})
        self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertEqual(imagehub._CLUSTER_CFG["epoch"], "e2")
        self.assertEqual(imagehub._settings["asr_models"]["paraformer-zh"],
                         {"gpus": [0], "cards": 1, "workers": 1,
                          "concurrency": 1})

    def test_reject_gpu_outside_managed_keeps_settings(self):
        before = json.dumps(imagehub._settings, sort_keys=True)
        d = _snap(3, domains={"IMG": {"enabled": True, "models": {
            "qwen": {"gpus": [3], "workers": 1}}}})
        with self.assertRaises(ValueError):
            imagehub._cluster_cfg_apply(d)
        self.assertEqual(json.dumps(imagehub._settings, sort_keys=True), before)
        self.assertEqual(imagehub._CLUSTER_CFG["revision"], 0)

    def test_tts_busy_keeps_pending(self):
        with mock.patch.object(imagehub, "_apply_tts_worker_specs",
                               side_effect=Exception("busy")):
            d = _snap(4, domains={"TTS": {
                "enabled": True,
                "models": {"cosyvoice3": {"gpus": [0], "workers": 2}},
                "tts_gpu_workers": {"0": 1}}})
            self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertIn("TTS", imagehub._CLUSTER_CFG["pending_restart"])
        self.assertEqual(imagehub._CLUSTER_CFG["last_error"], "busy")
        self.assertEqual(imagehub._settings["tts_gpu_workers"], {"0": 1})
        self.assertEqual(
            imagehub._settings["tts_models"]["cosyvoice3"]["workers"], 2)

    def test_save_preserves_settings_mode(self):
        imagehub._settings["backend"] = "direct"
        self.assertTrue(imagehub._save_settings())
        os.chmod(imagehub.SETTINGS_FILE, 0o640)
        self.assertTrue(imagehub._save_settings())
        mode = stat.S_IMODE(os.stat(imagehub.SETTINGS_FILE).st_mode)
        self.assertEqual(mode, 0o640)

    def test_tts_apply_uses_worker_specs(self):
        d = _snap(4, domains={"TTS": {
            "enabled": True,
            "models": {"qwen3-tts": {"gpus": [0], "workers": 1}},
            "tts_gpu_workers": {"0": 1}}})
        with mock.patch.object(imagehub, "_tts_config_busy",
                               return_value=False), \
                mock.patch.object(imagehub, "_tts_adopt", return_value=True), \
                mock.patch.object(imagehub, "_tts_stop"), \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=True):
            self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertEqual(imagehub.TTS_WORKERS,
                         [{"port": imagehub.TTS_PORT, "gpu": 0}])
        self.assertFalse(imagehub._CLUSTER_CFG["retry_pending"])

    def test_tts_failure_retries_same_revision(self):
        d = _snap(5, domains={"TTS": {
            "enabled": True,
            "models": {"qwen3-tts": {"gpus": [0], "workers": 1}},
            "tts_gpu_workers": {"0": 1}}})
        with mock.patch.object(imagehub, "_apply_tts_worker_specs",
                               side_effect=Exception("busy")):
            imagehub._cluster_cfg_apply(d)
        self.assertTrue(imagehub._CLUSTER_CFG["retry_pending"])
        with mock.patch.object(imagehub, "_tts_config_busy",
                               return_value=False), \
                mock.patch.object(imagehub, "_tts_adopt", return_value=True), \
                mock.patch.object(imagehub, "_tts_stop"), \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=True):
            self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertFalse(imagehub._CLUSTER_CFG["retry_pending"])
        self.assertEqual(imagehub._CLUSTER_CFG["last_error"], "")

    def test_tts_retry_survives_cache_reload(self):
        d = _snap(5, domains={"TTS": {
            "enabled": True,
            "models": {"qwen3-tts": {"gpus": [0], "workers": 1}},
            "tts_gpu_workers": {"0": 1}}})
        with mock.patch.object(imagehub, "_apply_tts_worker_specs",
                               side_effect=Exception("busy")):
            imagehub._cluster_cfg_apply(d)
        with open(imagehub.CLUSTER_CONFIG_CACHE, encoding="utf-8") as f:
            cached = json.load(f)
        self.assertEqual(cached["snapshot"]["revision"], 5)
        self.assertEqual(cached["applied"]["last_error"], "busy")
        self.assertTrue(cached["applied"]["retry_pending"])

        imagehub._CLUSTER_CFG.update({
            "epoch": "", "revision": 0, "applied_at": 0.0,
            "last_error": "", "pending_restart": [], "pending_revisions": {},
            "retry_pending": False, "snapshot": None, "loaded": False})
        imagehub._cluster_cfg_cache_load()
        self.assertEqual(imagehub._CLUSTER_CFG["revision"], 5)
        self.assertEqual(imagehub._CLUSTER_CFG["last_error"], "busy")
        self.assertTrue(imagehub._CLUSTER_CFG["retry_pending"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {"TTS": 5})
        self.assertEqual(imagehub._CLUSTER_CFG["snapshot"]["revision"], 5)

        with mock.patch.object(imagehub, "_tts_config_busy", return_value=False), \
                mock.patch.object(imagehub, "_tts_adopt", return_value=True), \
                mock.patch.object(imagehub, "_tts_stop"), \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=True):
            self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertFalse(imagehub._CLUSTER_CFG["retry_pending"])
        self.assertEqual(imagehub._CLUSTER_CFG["last_error"], "")
        self.assertNotIn("TTS", imagehub._CLUSTER_CFG["pending_restart"])
        self.assertNotIn("TTS", imagehub._CLUSTER_CFG["pending_revisions"])
        with open(imagehub.CLUSTER_CONFIG_CACHE, encoding="utf-8") as f:
            applied = json.load(f)["applied"]
        self.assertFalse(applied["retry_pending"])
        self.assertEqual(applied["last_error"], "")

    def _retry_tts_with_extra_port(self, stop_confirmed):
        d = _snap(5, domains={"TTS": {
            "enabled": True,
            "models": {"qwen3-tts": {"gpus": [0], "workers": 1}},
            "tts_gpu_workers": {"0": 1}}})
        new_port = imagehub.TTS_PORT
        old_port = new_port + 1
        pids = {new_port: 4100, old_port: 4101}
        workers = [{"port": new_port, "gpu": 0}]
        tts_state = {"proc": None, "state": "stopped", "error": None,
                     "active": 0, "pending": 0, "workers": {}}
        with mock.patch.object(imagehub, "TTS_WORKERS", workers), \
                mock.patch.dict(imagehub._tts, tts_state, clear=False):
            with mock.patch.object(imagehub, "_apply_tts_worker_specs",
                                   side_effect=Exception("busy")):
                imagehub._cluster_cfg_apply(d)
            imagehub._CLUSTER_CFG.update({
                "epoch": "", "revision": 0, "applied_at": 0.0,
                "last_error": "", "pending_restart": [], "pending_revisions": {},
                "retry_pending": False, "snapshot": None, "loaded": False})
            imagehub._cluster_cfg_cache_load()

            # 模拟重启：新 specs 已重建，同时接管当前端口和一个旧端口进程。
            imagehub._tts["workers"] = {
                port: {"proc": None, "pid": pid, "state": "ready", "error": None,
                       "adopted": [{"pid": pid, "pidfd": None, "starttime": "1"}]}
                for port, pid in pids.items()}
            imagehub._tts["state"] = "ready"
            imagehub._tts["adopted_ports"] = [old_port]
            alive = set(pids.values())
            killed = []

            def proc_state(pid):
                if int(pid) not in alive:
                    raise FileNotFoundError(pid)
                return "S", "1"

            def listener(port):
                pid = pids.get(int(port))
                return pid if pid in alive else None

            def kill(pid, _sig, **_kwargs):
                killed.append(int(pid))
                if stop_confirmed:
                    alive.discard(int(pid))
                return stop_confirmed

            with mock.patch.object(imagehub, "_tts_adopt", return_value=True), \
                    mock.patch.object(imagehub, "_tts_config_busy", return_value=False), \
                    mock.patch.object(imagehub, "_proc_state_starttime",
                                      side_effect=proc_state), \
                    mock.patch.object(imagehub, "_pid_on_port_strict",
                                      side_effect=listener), \
                    mock.patch.object(imagehub, "safe_kill", side_effect=kill), \
                    mock.patch.object(imagehub.time, "sleep"):
                result = imagehub._cluster_cfg_apply(d)
            return {"result": result, "killed": killed,
                    "retry": imagehub._CLUSTER_CFG["retry_pending"],
                    "last_error": imagehub._CLUSTER_CFG["last_error"],
                    "worker_ports": set(imagehub._tts["workers"]),
                    "state": imagehub._tts["state"]}

    def test_tts_retry_reconciles_adopted_and_extra_port_workers(self):
        outcome = self._retry_tts_with_extra_port(stop_confirmed=True)
        self.assertEqual(outcome["result"], "applied")
        self.assertEqual(set(outcome["killed"]), {4100, 4101})
        self.assertFalse(outcome["retry"])
        self.assertEqual(outcome["last_error"], "")
        self.assertEqual(outcome["worker_ports"], {imagehub.TTS_PORT})
        self.assertEqual(outcome["state"], "stopped")

    def test_tts_retry_stays_pending_when_extra_port_cannot_stop(self):
        outcome = self._retry_tts_with_extra_port(stop_confirmed=False)
        self.assertTrue(outcome["retry"])
        self.assertIn("停止未确认", outcome["last_error"])
        self.assertIn(imagehub.TTS_PORT + 1, outcome["worker_ports"])
        self.assertNotEqual(outcome["state"], "stopped")

    def test_tts_adopt_discovers_worker_on_old_port(self):
        new_port = imagehub.TTS_PORT
        old_port = new_port + 1
        argv = {
            4100: ["python", "-m", "tts_service.app", "--port", str(new_port)],
            4101: ["python", "-m", "tts_service.app", f"--port={old_port}"],
        }
        workers = [{"port": new_port, "gpu": 0}]
        tts_state = {"proc": None, "state": "stopped", "error": None,
                     "active": 0, "pending": 0,
                     "workers": {new_port: {"proc": None, "state": "stopped",
                                            "error": None}}}

        def track(pid, port):
            return {"pid": int(pid), "pidfd": None, "starttime": "1"}

        with mock.patch.object(imagehub, "TTS_WORKERS", workers), \
                mock.patch.dict(imagehub._tts, tts_state, clear=False), \
                mock.patch.object(imagehub.os, "listdir",
                                  return_value=["4100", "4101", str(os.getpid())]), \
                mock.patch.object(imagehub, "_read_proc_argv",
                                  side_effect=lambda pid: argv[int(pid)]), \
                mock.patch.object(imagehub, "_tts_json", return_value=None), \
                mock.patch.object(imagehub, "_pid_on_port_strict", return_value=None), \
                mock.patch.object(imagehub, "_tts_track_adopted_pid",
                                  side_effect=track):
            imagehub._tts_adopt()
            self.assertIn(old_port, imagehub._tts["workers"])
            self.assertEqual(
                imagehub._tts["workers"][old_port]["adopted"][0]["pid"], 4101)

    def test_unchanged_success_clears_cached_network_error(self):
        d = _snap(6, domains={"IMG": {"enabled": True, "models": {
            "qwen": {"gpus": [0], "workers": 1}}}})
        imagehub._cluster_cfg_apply(d)
        old_role = imagehub.APP_ROLE
        old_pull = imagehub.CLUSTER_CONFIG_PULL
        try:
            imagehub.APP_ROLE = "node"
            imagehub.CLUSTER_CONFIG_PULL = True
            with mock.patch.object(imagehub, "_center_get_json",
                                   side_effect=OSError("down")):
                imagehub._cluster_config_refresh(force=True)
            self.assertEqual(imagehub._CLUSTER_CFG["last_error"], "down")
            with mock.patch.object(imagehub, "_center_get_json", return_value=d):
                imagehub._cluster_config_refresh(force=True)
        finally:
            imagehub.APP_ROLE = old_role
            imagehub.CLUSTER_CONFIG_PULL = old_pull
        self.assertEqual(imagehub._CLUSTER_CFG["last_error"], "")
        with open(imagehub.CLUSTER_CONFIG_CACHE, encoding="utf-8") as f:
            cached = json.load(f)
        self.assertEqual(cached["applied"]["last_error"], "")
        self.assertEqual(cached["snapshot"]["revision"], 6)

    def test_cache_load_splits_legacy_img_vid_pending(self):
        with open(imagehub.CLUSTER_CONFIG_CACHE, "w", encoding="utf-8") as f:
            json.dump({"snapshot": _snap(3), "applied": {
                "epoch": "e1", "revision": 3, "applied_at": 1.0,
                "pending_restart": ["IMG/VID"]}}, f)
        imagehub._cluster_cfg_cache_load()
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["IMG", "VID"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"],
                         {"IMG": 3, "VID": 3})

    def test_apply_api_store_per_domain(self):
        imagehub._settings["api_store"] = {"image": True, "video": True,
                                           "voice": True, "asr": True}
        d = _snap(8, domains={"IMG": {"enabled": True, "api_store": False,
                                      "models": {}}})
        self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertFalse(imagehub._settings["api_store"]["image"])
        self.assertTrue(imagehub._settings["api_store"]["video"])

    def test_apply_vid_timeout(self):
        imagehub._settings["video_timeout_s"] = 600
        d = _snap(9, domains={"VID": {"enabled": True, "video_timeout_s": 0,
                                      "models": {"h3v": {"gpus": [0]}}}})
        self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertEqual(imagehub._settings["video_timeout_s"], 0)

    def test_apply_model_enabled_and_tts_enabled(self):
        imagehub._settings["model_enabled"] = {"zimage": True}
        imagehub._settings["tts_enabled"] = True
        d = _snap(10, domains={
            "IMG": {"enabled": True, "model_enabled": {"qwen": False}},
            "TTS": {"enabled": False, "models": {},
                    "tts_gpu_workers": {"0": 1}}})
        self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertFalse(imagehub._settings["model_enabled"]["qwen"])
        self.assertTrue(imagehub._settings["model_enabled"]["zimage"])
        self.assertFalse(imagehub._settings["tts_enabled"])

    def test_apply_local_domains_enabled(self):
        """抽屉的域启用必须落到节点 local_domains（不只是中心路由）。"""
        imagehub._settings["local_domains"] = {"IMG": True}
        d = _snap(11, domains={
            "TTS": {"enabled": False, "models": {},
                    "tts_gpu_workers": {"0": 1}},
            "ASR": {"enabled": True, "models": {}}})
        self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertFalse(imagehub._settings["local_domains"]["TTS"])
        self.assertTrue(imagehub._settings["local_domains"]["ASR"])
        self.assertTrue(imagehub._settings["local_domains"]["IMG"])

    def test_save_failure_rolls_back(self):
        imagehub._settings["img_models"] = {
            "zimage": {"gpus": [0], "workers": 1}}
        with mock.patch.object(imagehub, "_save_settings", return_value=False):
            d = _snap(6, domains={"IMG": {"enabled": True, "models": {
                "qwen": {"gpus": [0], "workers": 1}}}})
            with self.assertRaises(RuntimeError):
                imagehub._cluster_cfg_apply(d)
        self.assertEqual(imagehub._settings["img_models"],
                         {"zimage": {"gpus": [0], "workers": 1}})
        self.assertEqual(imagehub._CLUSTER_CFG["revision"], 0)

    def test_pullprev_failure_aborts_before_mutation(self):
        self.assertTrue(imagehub._save_settings())
        with open(imagehub.SETTINGS_FILE, "rb") as f:
            before_file = f.read()
        before_settings = json.dumps(imagehub._settings, sort_keys=True)
        d = _snap(6, domains={"IMG": {"enabled": True, "models": {
            "qwen": {"gpus": [0], "workers": 1}}}})
        with mock.patch.object(imagehub.shutil, "copy2",
                               side_effect=OSError("backup failed")), \
                mock.patch.object(imagehub, "_save_settings",
                                  wraps=imagehub._save_settings) as save:
            with self.assertRaisesRegex(OSError, "backup failed"):
                imagehub._cluster_cfg_apply(d)
            save.assert_not_called()
        self.assertEqual(json.dumps(imagehub._settings, sort_keys=True),
                         before_settings)
        with open(imagehub.SETTINGS_FILE, "rb") as f:
            self.assertEqual(f.read(), before_file)
        self.assertEqual(imagehub._CLUSTER_CFG["revision"], 0)


class RefreshTests(unittest.TestCase):
    def setUp(self):
        self._old_cfg = dict(imagehub._CLUSTER_CFG)
        self._old_role = imagehub.APP_ROLE
        self._old_pull = imagehub.CLUSTER_CONFIG_PULL
        self._old_mg = imagehub._settings.get("managed_gpus")
        imagehub._CLUSTER_CFG.update({
            "epoch": "", "revision": 0, "applied_at": 0.0,
            "last_try": 0.0, "last_error": "", "pending_restart": [],
            "pending_revisions": {}, "retry_pending": False,
            "snapshot": None, "loaded": True})
        self.p = mock.patch.object(imagehub, "_gpu_indices", return_value=[0])
        self.p.start()
        imagehub._settings["managed_gpus"] = [0]

    def tearDown(self):
        self.p.stop()
        imagehub.APP_ROLE = self._old_role
        imagehub.CLUSTER_CONFIG_PULL = self._old_pull
        imagehub._settings["managed_gpus"] = self._old_mg
        imagehub._CLUSTER_CFG.clear()
        imagehub._CLUSTER_CFG.update(self._old_cfg)

    def test_refresh_disabled_by_default(self):
        imagehub.APP_ROLE = "node"
        imagehub.CLUSTER_CONFIG_PULL = False
        with mock.patch.object(imagehub, "_center_get_json") as g:
            imagehub._cluster_config_refresh(force=True)
            g.assert_not_called()

    def test_refresh_applies_and_never_raises(self):
        imagehub.APP_ROLE = "node"
        imagehub.CLUSTER_CONFIG_PULL = True
        d = _snap(7, domains={"IMG": {"enabled": True, "models": {
            "qwen": {"gpus": [0], "workers": 1}}}})
        with mock.patch.object(imagehub, "_center_get_json", return_value=d):
            imagehub._cluster_config_refresh(force=True)
        self.assertEqual(imagehub._settings["img_models"]["qwen"]["gpus"], [0])
        with mock.patch.object(imagehub, "_center_get_json",
                               side_effect=OSError("down")):
            imagehub._cluster_config_refresh(force=True)
        self.assertIn("down", imagehub._CLUSTER_CFG["last_error"])

    def test_background_refresh_respects_auth_backoff(self):
        with mock.patch.object(imagehub, "_cluster_cfg_cache_load"), \
                mock.patch.object(imagehub, "_cluster_config_refresh") as refresh, \
                mock.patch.object(imagehub.time, "sleep",
                                  side_effect=RuntimeError("stop loop")):
            with self.assertRaisesRegex(RuntimeError, "stop loop"):
                imagehub._cluster_config_loop()
        refresh.assert_called_once_with()


class NodeConfigStatusTests(unittest.TestCase):
    """节点 GET /api/config/status 暴露 effective，且不泄漏敏感字段。"""

    def setUp(self):
        self._old_settings = imagehub._settings
        self._old_settings_file = imagehub.SETTINGS_FILE
        self._old_cfg = dict(imagehub._CLUSTER_CFG)
        self._old_role = imagehub.APP_ROLE
        imagehub.APP_ROLE = "node"
        self.dir = tempfile.mkdtemp(prefix="imagehub-cluster-status-")
        imagehub.SETTINGS_FILE = os.path.join(self.dir, "settings.json")
        imagehub._settings = imagehub._load_settings()
        imagehub._settings.update({
            "img_models": {"qwen": {"gpus": [0, 1], "workers": 1}},
            "tts_models": {"qwen3-tts": {"gpus": [0], "workers": 1}},
            "tts_gpu_workers": {"0": 2},
            "asr_models": {"paraformer-zh": {"gpus": [0], "workers": 1}},
            "img_fallback": "zimage", "tts_fallback": "",
            "asr_fallback": "paraformer-zh",
            "servers": [{"id": "srv-a",
                         "agent_token_hash": "SECRET-TOKEN-HASH"}],
        })
        imagehub._CLUSTER_CFG.update({
            "epoch": "ep-70", "revision": 9, "applied_at": 456.0,
            "last_try": 0.0, "last_error": "", "pending_restart": ["IMG/VID"],
            "loaded": True})
        self.c = TestClient(imagehub.app)

    def tearDown(self):
        imagehub._settings = self._old_settings
        imagehub.SETTINGS_FILE = self._old_settings_file
        imagehub._CLUSTER_CFG.clear()
        imagehub._CLUSTER_CFG.update(self._old_cfg)
        imagehub.APP_ROLE = self._old_role

    def test_status_includes_effective_without_secrets(self):
        r = self.c.get("/api/config/status")
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["revision"], 9)
        eff = d["effective"]
        self.assertEqual(set(eff), set(imagehub._EFFECTIVE_CFG_KEYS))
        self.assertEqual(eff["img_models"]["qwen"]["gpus"], [0, 1])
        self.assertEqual(eff["tts_gpu_workers"], {"0": 2})
        self.assertEqual(eff["img_fallback"], "zimage")
        self.assertEqual(eff["asr_fallback"], "paraformer-zh")
        self.assertNotIn("servers", eff)
        self.assertNotIn("agent_token_hash", r.text)
        self.assertNotIn("SECRET-TOKEN-HASH", r.text)


if __name__ == "__main__":
    unittest.main()
