import copy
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
            "pending_revisions": {}, "pending_applied_at": {},
            "pending_ready_instances": {}, "retry_pending": False,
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
                mock.patch.object(imagehub, "_pid_on_port_strict", return_value=4321), \
                mock.patch.object(imagehub, "_proc_state_starttime",
                                  return_value=("S", "100")), \
                mock.patch.object(imagehub, "_proc_start_epoch",
                                  side_effect=lambda *_args: imagehub.time.time()), \
                mock.patch.object(imagehub, "_k6_verify_or_stop"), \
                mock.patch.object(imagehub, "_svc_health_set"), \
                mock.patch.object(imagehub.time, "sleep"), \
                mock.patch("builtins.open", mock.mock_open()):
            self.assertTrue(imagehub.start_service(svc_key, timeout=1))

    @staticmethod
    def _open_with_proc_stat(path, *args, **kwargs):
        data = ("cpu  1 0 1 1 0 0 1 0 0 0\n"
                "btime 1000\n")
        return mock.mock_open(read_data=data if path == "/proc/stat" else "")()

    def _assert_alive_process_is_restarted(self, svc_key, *, pid_matches=True,
                                           proc_state=("S", "100")):
        domain = "VID" if svc_key.startswith("k6") else "IMG"
        imagehub._CLUSTER_CFG.update({
            "epoch": "e-stale", "revision": 5, "pending_restart": [domain],
            "pending_revisions": {domain: 5},
            "pending_applied_at": {domain: 1002.0}})
        proc = mock.Mock(pid=4321)
        proc.poll.return_value = None
        epoch_calls = [0]

        def start_epoch(_pid, _starttime):
            epoch_calls[0] += 1
            return 1001.0 if epoch_calls[0] == 1 else imagehub.time.time()

        with mock.patch.object(imagehub, "svc_alive",
                               side_effect=[True, False, True]), \
                mock.patch.object(imagehub, "_read_pid", return_value=4321), \
                mock.patch.object(imagehub, "_proc_state_starttime",
                                  side_effect=[proc_state, ("S", "100"),
                                               ("S", "100")]), \
                mock.patch.object(imagehub, "_proc_start_epoch",
                                  side_effect=start_epoch), \
                mock.patch.object(imagehub, "_pid_matches",
                                  return_value=pid_matches), \
                mock.patch.object(imagehub, "_pid_on_port_strict", return_value=4321), \
                mock.patch.object(imagehub.os, "sysconf", return_value=100), \
                mock.patch.object(imagehub, "stop_service") as stop, \
                mock.patch.object(imagehub.subprocess, "Popen",
                                  return_value=proc) as popen, \
                mock.patch.object(imagehub, "_k6_loopback_ok", return_value=True), \
                mock.patch.object(imagehub, "_k6_proc_ok", return_value=True), \
                mock.patch.object(imagehub, "_k6_health_ok", return_value=True), \
                mock.patch.object(imagehub, "_k6_verify_or_stop"), \
                mock.patch.object(imagehub, "_svc_health_set"), \
                mock.patch.object(imagehub.time, "sleep"), \
                mock.patch("builtins.open", side_effect=self._open_with_proc_stat):
            self.assertTrue(imagehub.start_service(svc_key, timeout=1))
        stop.assert_called_once_with(svc_key)
        popen.assert_called_once()

    def test_direct_alive_stale_process_restarts_instead_of_reuse(self):
        self._assert_alive_process_is_restarted("qwen")

    def test_direct_alive_pid_reuse_is_not_trusted(self):
        self._assert_alive_process_is_restarted("qwen", pid_matches=False)

    def test_direct_alive_unknown_process_time_is_not_trusted(self):
        self._assert_alive_process_is_restarted("qwen", proc_state=None)

    def test_k6_alive_stale_process_restarts_instead_of_reuse(self):
        self._assert_alive_process_is_restarted("k6")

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
        self.assertGreater(imagehub._CLUSTER_CFG["pending_applied_at"]["IMG"], 0)
        mode = stat.S_IMODE(os.stat(imagehub.CLUSTER_CONFIG_CACHE).st_mode)
        self.assertEqual(mode, 0o600)
        with open(imagehub.CLUSTER_CONFIG_CACHE, encoding="utf-8") as f:
            cached = json.load(f)["applied"]
        self.assertEqual(cached["revision"], 2)
        self.assertEqual(cached["pending_applied_at"],
                         imagehub._CLUSTER_CFG["pending_applied_at"])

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
            "pending_restart": ["IMG"], "pending_revisions": {"IMG": 4},
            "pending_applied_at": {"IMG": 1000.0}})
        with mock.patch.object(imagehub, "svc_alive", return_value=True), \
                mock.patch.object(imagehub, "_read_pid", return_value=4321), \
                mock.patch.object(imagehub, "_proc_state_starttime",
                                  return_value=("S", "100")), \
                mock.patch.object(imagehub, "_pid_matches", return_value=True), \
                mock.patch.object(imagehub.os, "sysconf", return_value=100), \
                mock.patch.object(imagehub, "_svc_health_set"), \
                mock.patch("builtins.open", side_effect=self._open_with_proc_stat), \
                mock.patch.object(imagehub.subprocess, "Popen") as popen:
            self.assertTrue(imagehub.start_service("qwen", timeout=1))
        popen.assert_not_called()
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], [])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {})
        self.assertEqual(imagehub._CLUSTER_CFG["pending_applied_at"], {})

    def test_k6_alive_verified_reuse_clears_same_epoch_revision(self):
        imagehub._CLUSTER_CFG.update({
            "epoch": "e-k6", "revision": 5,
            "pending_restart": ["VID"], "pending_revisions": {"VID": 5},
            "pending_applied_at": {"VID": 1000.0}})
        with mock.patch.object(imagehub, "svc_alive", return_value=True), \
                mock.patch.object(imagehub, "_read_pid", return_value=4321), \
                mock.patch.object(imagehub, "_proc_state_starttime",
                                  return_value=("S", "100")), \
                mock.patch.object(imagehub, "_pid_matches", return_value=True), \
                mock.patch.object(imagehub.os, "sysconf", return_value=100), \
                mock.patch.object(imagehub, "_k6_loopback_ok", return_value=True), \
                mock.patch.object(imagehub, "_k6_proc_ok", return_value=True), \
                mock.patch.object(imagehub, "_k6_health_ok", return_value=True), \
                mock.patch.object(imagehub, "_svc_health_set"), \
                mock.patch("builtins.open", side_effect=self._open_with_proc_stat), \
                mock.patch.object(imagehub.subprocess, "Popen") as popen:
            self.assertTrue(imagehub.start_service("k6", timeout=1))
        popen.assert_not_called()
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], [])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {})
        self.assertEqual(imagehub._CLUSTER_CFG["pending_applied_at"], {})

    def test_start_service_same_popen_allows_proc_clock_quantization(self):
        proc = mock.Mock(pid=4321)
        proc.poll.return_value = None
        with mock.patch.object(imagehub, "svc_alive", side_effect=[False, True]), \
                mock.patch.object(imagehub.subprocess, "Popen", return_value=proc), \
                mock.patch.object(imagehub, "_pid_on_port_strict", return_value=4321), \
                mock.patch.object(imagehub, "_proc_state_starttime",
                                  return_value=("S", "100")), \
                mock.patch.object(imagehub, "_proc_start_epoch", return_value=1001.0), \
                mock.patch.object(imagehub, "_k6_verify_or_stop"), \
                mock.patch.object(imagehub, "_svc_health_set"), \
                mock.patch.object(imagehub.time, "sleep"), \
                mock.patch("builtins.open", mock.mock_open()):
            self.assertTrue(imagehub.start_service("qwen", timeout=0.01))

    def test_start_service_rejects_old_listener_before_new_popen_ready(self):
        proc = mock.Mock(pid=4321)
        proc.poll.return_value = None
        alive_calls = [0]

        def old_listener_becomes_healthy(_key):
            alive_calls[0] += 1
            return alive_calls[0] > 1

        with mock.patch.object(imagehub, "svc_alive",
                               side_effect=old_listener_becomes_healthy), \
                mock.patch.object(imagehub.subprocess, "Popen", return_value=proc), \
                mock.patch.object(imagehub, "_pid_on_port_strict", return_value=9999), \
                mock.patch.object(imagehub, "_proc_state_starttime",
                                  return_value=("S", "100")), \
                mock.patch.object(imagehub, "_proc_start_epoch", return_value=1001.0), \
                mock.patch.object(imagehub, "_k6_verify_or_stop"), \
                mock.patch.object(imagehub, "_svc_health_set"), \
                mock.patch.object(imagehub.time, "sleep"), \
                mock.patch("builtins.open", mock.mock_open()):
            with self.assertRaises(RuntimeError):
                imagehub.start_service("qwen", timeout=0.01)

    def test_parent_exit_child_ready_rejects_pre_popen_listener(self):
        proc = mock.Mock(pid=4321, returncode=0)
        proc.poll.return_value = 0
        alive_calls = [0]

        def old_listener_becomes_healthy(_key):
            alive_calls[0] += 1
            return alive_calls[0] > 2

        def proc_state(pid):
            return "S", "100" if int(pid) == 4321 else "50"

        def start_epoch(_pid, starttime):
            return 1000.0 + int(starttime) / 100.0

        with mock.patch.object(imagehub, "svc_alive",
                               side_effect=old_listener_becomes_healthy), \
                mock.patch.object(imagehub.subprocess, "Popen", return_value=proc), \
                mock.patch.object(imagehub, "_pid_on_port_strict", return_value=9999), \
                mock.patch.object(imagehub, "_proc_state_starttime",
                                  side_effect=proc_state), \
                mock.patch.object(imagehub, "_proc_start_epoch",
                                  side_effect=start_epoch), \
                mock.patch.object(imagehub, "_k6_verify_or_stop"), \
                mock.patch.object(imagehub, "_svc_health_set"), \
                mock.patch.object(imagehub.time, "sleep"), \
                mock.patch("builtins.open", mock.mock_open()):
            with self.assertRaises(RuntimeError):
                imagehub.start_service("qwen", timeout=1)

    def test_vid_multi_instance_pending_waits_for_whole_pool(self):
        for primary, secondary, model in (("k6", "k6b", "k6"),
                                          ("h3v", "h3v2", "h3v")):
            with self.subTest(model=model):
                imagehub._settings["img_models"] = {
                    model: {"gpus": [0, 1], "workers": 1}}
                imagehub._CLUSTER_CFG.update({
                    "epoch": "e-pool", "revision": 6,
                    "pending_restart": ["VID"], "pending_revisions": {"VID": 6},
                    "pending_applied_at": {"VID": 1000.0}})
                self._start_ready(primary)
                # 首实例已就绪，但第二实例仍可能是旧代次，域级状态不能提前完成。
                self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["VID"])
                self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"],
                                 {"VID": 6})
                self._start_ready(secondary)
                self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], [])
                self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {})

    def test_vid_shrunk_pool_rejects_old_out_of_pool_instance(self):
        imagehub._settings["img_models"] = {
            "k6": {"gpus": [0], "workers": 1}}
        imagehub._CLUSTER_CFG.update({
            "epoch": "e-shrunk", "revision": 7,
            "pending_restart": ["VID"], "pending_revisions": {"VID": 7},
            "pending_applied_at": {"VID": 1000.0}})
        self._start_ready("k6b")
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["VID"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {"VID": 7})

    def test_vid_ready_checks_members_for_every_required_length(self):
        for required in (["k6"], ["k6", "k6b"], ["k6", "k6b", "k6c"]):
            with self.subTest(required=required):
                imagehub._CLUSTER_CFG.update({
                    "epoch": "e-required", "revision": 8,
                    "pending_restart": ["VID"],
                    "pending_revisions": {"VID": 8},
                    "pending_applied_at": {"VID": 1000.0},
                    "pending_ready_instances": {}})
                with mock.patch.object(
                        imagehub, "_cluster_cfg_required_instances",
                        return_value=required):
                    for outsider in ("k6b", "h3v2", "k6d"):
                        if outsider in required:
                            continue
                        imagehub._cluster_cfg_mark_ready(
                            "VID", "e-required", 8, svc_key=outsider)
                        self.assertEqual(
                            imagehub._CLUSTER_CFG["pending_restart"], ["VID"])
                        self.assertEqual(
                            imagehub._CLUSTER_CFG["pending_revisions"],
                            {"VID": 8})
                    for index, member in enumerate(required):
                        imagehub._cluster_cfg_mark_ready(
                            "VID", "e-required", 8, svc_key=member)
                        if index + 1 < len(required):
                            self.assertEqual(
                                imagehub._CLUSTER_CFG["pending_restart"], ["VID"])
                            self.assertEqual(
                                imagehub._CLUSTER_CFG["pending_revisions"],
                                {"VID": 8})
                self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], [])
                self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {})
                self.assertEqual(imagehub._CLUSTER_CFG["pending_applied_at"], {})
                self.assertEqual(imagehub._CLUSTER_CFG["pending_ready_instances"], {})

    def _h3_descendant_outcome(self, listener_pid, relation_for_pid, svc_key="h3"):
        proc = mock.Mock(pid=4321, returncode=0)
        proc.poll.return_value = 0
        alive_calls = [0]
        listener_calls = [0]
        sock = mock.Mock()
        sock.connect_ex.return_value = 1
        sock.__enter__ = mock.Mock(return_value=sock)
        sock.__exit__ = mock.Mock(return_value=False)

        def alive(_key):
            alive_calls[0] += 1
            return alive_calls[0] > 2

        def listener(_port):
            listener_calls[0] += 1
            return None if listener_calls[0] == 1 else listener_pid

        def proc_state(pid):
            return "S", "100" if int(pid) == 4321 else "300"

        with mock.patch.object(imagehub, "svc_alive", side_effect=alive), \
                mock.patch.object(imagehub.subprocess, "Popen", return_value=proc), \
                mock.patch.object(imagehub.subprocess, "run",
                                  return_value=mock.Mock(stdout="30000\n")), \
                mock.patch.object(imagehub.socket, "socket", return_value=sock), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  side_effect=listener), \
                mock.patch.object(imagehub, "_proc_state_starttime",
                                  side_effect=proc_state), \
                mock.patch.object(imagehub, "_proc_start_epoch",
                                  side_effect=lambda _pid, ticks:
                                  1000.0 + int(ticks) / 100.0), \
                mock.patch.object(imagehub, "_proc_relation",
                                  create=True, side_effect=relation_for_pid), \
                mock.patch.object(imagehub, "_pid_matches", return_value=True), \
                mock.patch.object(imagehub, "_k6_verify_or_stop"), \
                mock.patch.object(imagehub, "_svc_health_set"), \
                mock.patch.object(imagehub.time, "sleep"), \
                mock.patch("builtins.open", mock.mock_open()):
            return imagehub.start_service(svc_key, timeout=1)

    def test_h3_descendant_rejects_unrelated_new_pid(self):
        with self.assertRaises(RuntimeError):
            self._h3_descendant_outcome(
                9999, lambda pid: {"ppid": 1, "pgid": int(pid), "sid": int(pid)})

    def test_h3_descendant_accepts_child_in_popen_process_group(self):
        self.assertTrue(self._h3_descendant_outcome(
            4322, lambda _pid: {"ppid": 4321, "pgid": 4321, "sid": 4321}))

    def test_h3_descendant_rejects_child_outside_popen_session(self):
        with self.assertRaises(RuntimeError):
            self._h3_descendant_outcome(
                4322, lambda _pid: {"ppid": 4321, "pgid": 4321, "sid": 9999})

    def test_parent_exit_normal_service_rejects_any_descendant(self):
        with self.assertRaises(RuntimeError):
            self._h3_descendant_outcome(
                4322, lambda _pid: {"ppid": 4321, "pgid": 4321, "sid": 4321},
                svc_key="qwen")

    def _docker_listener_outcome(self, argv):
        proc = mock.Mock(pid=4321)
        proc.poll.return_value = None
        alive_calls = [0]
        listener_calls = [0]

        def alive(_key):
            alive_calls[0] += 1
            return alive_calls[0] > 1

        def listener(_port):
            listener_calls[0] += 1
            return None if listener_calls[0] == 1 else 9999

        container = {"id": "container-new", "started_at": imagehub.time.time() + 1,
                     "pid": 5555, "ip": "172.17.0.2", "container_port": 8765}
        with mock.patch.object(imagehub, "svc_alive", side_effect=alive), \
                mock.patch.object(imagehub.subprocess, "Popen", return_value=proc), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  side_effect=listener), \
                mock.patch.object(imagehub, "_proc_state_starttime",
                                  side_effect=lambda pid:
                                  ("S", "100" if int(pid) == 4321 else "300")), \
                mock.patch.object(imagehub, "_proc_start_epoch",
                                  side_effect=lambda _pid, ticks:
                                  1000.0 + int(ticks) / 100.0), \
                mock.patch.object(imagehub, "_docker_container_identity",
                                  create=True, return_value=container), \
                mock.patch.object(imagehub, "_read_proc_argv", return_value=argv), \
                mock.patch.object(imagehub, "_k6_verify_or_stop"), \
                mock.patch.object(imagehub, "_svc_health_set"), \
                mock.patch.object(imagehub.time, "sleep"), \
                mock.patch("builtins.open", mock.mock_open()):
            return imagehub.start_service("h3v", timeout=0.01)

    def test_docker_ready_rejects_unrelated_listener_pid(self):
        with self.assertRaises(RuntimeError):
            self._docker_listener_outcome(["python", "-m", "fake_server"])

    def test_docker_ready_accepts_matching_container_proxy(self):
        argv = ["/usr/bin/docker-proxy", "-proto", "tcp",
                "-host-ip", "127.0.0.1", "-host-port", "5573",
                "-container-ip", "172.17.0.2", "-container-port", "8765"]
        self.assertTrue(self._docker_listener_outcome(argv))

    def test_parent_exit_child_ready_uses_epoch_and_revision(self):
        imagehub._CLUSTER_CFG.update({
            "epoch": "e-parent", "revision": 3,
            "pending_restart": ["IMG"],
            "pending_revisions": {"IMG": 2}})
        self.assertTrue(self._h3_descendant_outcome(
            4322, lambda _pid: {"ppid": 4321, "pgid": 4321, "sid": 4321}))
        self.assertNotIn("IMG", imagehub._CLUSTER_CFG["pending_restart"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {})

    def test_comfy_start_clears_only_img_with_same_revision(self):
        identity = {"pid": 4401, "starttime": "100", "started_at": 1001.0}
        imagehub._CLUSTER_CFG.update({
            "revision": 7, "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 7, "VID": 7},
            "pending_applied_at": {"IMG": 1000.0, "VID": 1000.0}})
        with mock.patch.object(imagehub, "_comfy_sync_gpus", return_value=False), \
                mock.patch.object(imagehub, "_comfy_alive", side_effect=[False, True]), \
                mock.patch.object(imagehub, "_comfy_process_identity",
                                  return_value=identity), \
                mock.patch.object(imagehub.subprocess, "run"), \
                mock.patch.object(imagehub.time, "sleep"):
            self.assertTrue(imagehub.ensure_comfy(timeout=1))
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["VID"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {"VID": 7})

        imagehub._CLUSTER_CFG.update({
            "revision": 8, "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 8, "VID": 7},
            "pending_applied_at": {"IMG": 1000.0, "VID": 1000.0}})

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
                mock.patch.object(imagehub, "_comfy_process_identity",
                                  return_value=identity), \
                mock.patch.object(imagehub.subprocess, "run"), \
                mock.patch.object(imagehub.time, "sleep"):
            self.assertTrue(imagehub.ensure_comfy(timeout=1))
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["IMG", "VID"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"],
                         {"IMG": 9, "VID": 7})

    def test_comfy_sync_retries_reload_using_systemd_actual_state(self):
        dropin = os.path.join(self.dir, "gpu.conf")
        state = {"need": "yes", "reloads": 0}

        def run(cmd, *args, **kwargs):
            if "show" in cmd:
                return imagehub.subprocess.CompletedProcess(
                    cmd, 0, stdout=state["need"] + "\n")
            if "daemon-reload" in cmd:
                state["reloads"] += 1
                if state["reloads"] == 1:
                    return imagehub.subprocess.CompletedProcess(cmd, 1)
                state["need"] = "no"
                return imagehub.subprocess.CompletedProcess(cmd, 0)
            raise AssertionError(cmd)

        with mock.patch.object(imagehub, "COMFY_DROPIN", dropin), \
                mock.patch.object(imagehub, "_comfy_visible_gpus", return_value=[0]), \
                mock.patch.object(imagehub.subprocess, "run", side_effect=run):
            self.assertIsNone(imagehub._comfy_sync_gpus())
            self.assertTrue(imagehub._comfy_sync_gpus())
            self.assertFalse(imagehub._comfy_sync_gpus())
        self.assertEqual(state["reloads"], 2)

    def test_comfy_sync_same_text_unknown_reload_state_fails_closed(self):
        dropin = os.path.join(self.dir, "gpu.conf")
        with open(dropin, "w", encoding="utf-8") as f:
            f.write('[Service]\nEnvironment="CUDA_VISIBLE_DEVICES=0"\n')
        unknown = imagehub.subprocess.CompletedProcess(
            ["systemctl", "show"], 0, stdout="unknown\n")
        with mock.patch.object(imagehub, "COMFY_DROPIN", dropin), \
                mock.patch.object(imagehub, "_comfy_visible_gpus", return_value=[0]), \
                mock.patch.object(imagehub.subprocess, "run", return_value=unknown):
            self.assertIsNone(imagehub._comfy_sync_gpus())

    def test_comfy_restart_same_pid_new_starttime_is_not_new_generation(self):
        imagehub._CLUSTER_CFG.update({
            "epoch": "e-comfy", "revision": 7, "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 7, "VID": 7},
            "pending_applied_at": {"IMG": 1000.0, "VID": 1000.0}})
        old = {"pid": 4400, "starttime": "100", "started_at": 1001.0}
        reused_pid = {"pid": 4400, "starttime": "300", "started_at": 1003.0}
        with mock.patch.object(imagehub, "_comfy_sync_gpus", return_value=True), \
                mock.patch.object(imagehub, "_comfy_alive",
                                  side_effect=[True, False, True]), \
                mock.patch.object(imagehub, "_comfy_process_identity",
                                  side_effect=[old, reused_pid]), \
                mock.patch.object(imagehub, "_pid_exited", return_value=True), \
                mock.patch.object(imagehub.subprocess, "run"), \
                mock.patch.object(imagehub.time, "sleep"):
            self.assertFalse(imagehub.ensure_comfy(timeout=1))
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"],
                         {"IMG": 7, "VID": 7})

    def test_comfy_sync_daemon_reload_failure_is_not_unchanged(self):
        dropin = os.path.join(self.dir, "gpu.conf")
        failed = imagehub.subprocess.CompletedProcess(
            ["systemctl", "daemon-reload"], 1, stderr="failed")
        with mock.patch.object(imagehub, "COMFY_DROPIN", dropin), \
                mock.patch.object(imagehub, "_comfy_visible_gpus", return_value=[0]), \
                mock.patch.object(imagehub.subprocess, "run", return_value=failed):
            self.assertIsNone(imagehub._comfy_sync_gpus())

    def test_comfy_sync_failure_keeps_pending_and_returns_false(self):
        imagehub._CLUSTER_CFG.update({
            "epoch": "e-comfy", "revision": 7, "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 7, "VID": 7},
            "pending_applied_at": {"IMG": 1000.0, "VID": 1000.0}})
        with mock.patch.object(imagehub, "_comfy_sync_gpus", return_value=None), \
                mock.patch.object(imagehub, "_comfy_alive", return_value=True):
            self.assertFalse(imagehub.ensure_comfy(timeout=1))
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["IMG", "VID"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"],
                         {"IMG": 7, "VID": 7})

    def test_comfy_restart_without_new_generation_keeps_pending(self):
        imagehub._CLUSTER_CFG.update({
            "epoch": "e-comfy", "revision": 7, "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 7, "VID": 7},
            "pending_applied_at": {"IMG": 1000.0, "VID": 1000.0}})
        old = {"pid": 4400, "starttime": "100", "started_at": 1001.0}
        with mock.patch.object(imagehub, "_comfy_sync_gpus", return_value=True), \
                mock.patch.object(imagehub, "_comfy_alive",
                                  side_effect=[True, False, True]), \
                mock.patch.object(imagehub, "_comfy_process_identity",
                                  side_effect=[old, old]), \
                mock.patch.object(imagehub, "_pid_exited", return_value=True), \
                mock.patch.object(imagehub.subprocess, "run"), \
                mock.patch.object(imagehub.time, "sleep"):
            self.assertFalse(imagehub.ensure_comfy(timeout=1))
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"],
                         {"IMG": 7, "VID": 7})

    def test_comfy_restart_old_process_not_exited_keeps_pending(self):
        imagehub._CLUSTER_CFG.update({
            "epoch": "e-comfy", "revision": 7, "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 7, "VID": 7},
            "pending_applied_at": {"IMG": 1000.0, "VID": 1000.0}})
        old = {"pid": 4400, "starttime": "100", "started_at": 1001.0}
        with mock.patch.object(imagehub, "_comfy_sync_gpus", return_value=True), \
                mock.patch.object(imagehub, "_comfy_alive",
                                  side_effect=[True, False, True]), \
                mock.patch.object(imagehub, "_comfy_process_identity",
                                  return_value=old), \
                mock.patch.object(imagehub, "_pid_exited", return_value=False), \
                mock.patch.object(imagehub.subprocess, "run"), \
                mock.patch.object(imagehub.time, "sleep"):
            self.assertFalse(imagehub.ensure_comfy(timeout=1))
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"],
                         {"IMG": 7, "VID": 7})

    def test_comfy_alive_stale_process_restarts_before_mark_ready(self):
        imagehub._CLUSTER_CFG.update({
            "epoch": "e-comfy", "revision": 7, "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 7, "VID": 7},
            "pending_applied_at": {"IMG": 1002.0, "VID": 1000.0}})
        old = {"pid": 4400, "starttime": "100", "started_at": 1001.0}
        new = {"pid": 4401, "starttime": "300", "started_at": 1003.0}
        with mock.patch.object(imagehub, "_comfy_sync_gpus", return_value=False), \
                mock.patch.object(imagehub, "_comfy_alive",
                                  side_effect=[True, False, True]), \
                mock.patch.object(imagehub, "_comfy_process_identity",
                                  side_effect=[old, new]), \
                mock.patch.object(imagehub, "_pid_exited", return_value=True), \
                mock.patch.object(imagehub.subprocess, "run") as run, \
                mock.patch.object(imagehub.time, "sleep"):
            self.assertTrue(imagehub.ensure_comfy(timeout=1))
        self.assertTrue(any(call.args[0][1] == "restart"
                            for call in run.call_args_list))
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["VID"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {"VID": 7})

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
        identity = {"pid": 4401, "starttime": "100", "started_at": 1001.0}
        imagehub._CLUSTER_CFG.update({
            "epoch": "e1", "revision": 3,
            "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 2, "VID": 3},
            "pending_applied_at": {"IMG": 1000.0, "VID": 1000.0}})
        with mock.patch.object(imagehub, "_comfy_sync_gpus", return_value=False), \
                mock.patch.object(imagehub, "_comfy_process_identity",
                                  return_value=identity), \
                mock.patch.object(imagehub, "_comfy_alive", return_value=True):
            self.assertTrue(imagehub.ensure_comfy(timeout=1))
        self.assertEqual(imagehub._CLUSTER_CFG["pending_restart"], ["VID"])
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {"VID": 3})

        imagehub._CLUSTER_CFG.update({
            "epoch": "e1", "revision": 4,
            "pending_restart": ["IMG", "VID"],
            "pending_revisions": {"IMG": 4, "VID": 3},
            "pending_applied_at": {"IMG": 1000.0, "VID": 1000.0}})

        def alive_with_new_epoch():
            imagehub._CLUSTER_CFG["epoch"] = "e2"
            return True

        with mock.patch.object(imagehub, "_comfy_sync_gpus", return_value=False), \
                mock.patch.object(imagehub, "_comfy_process_identity",
                                  return_value=identity), \
                mock.patch.object(imagehub.subprocess, "run"), \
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

    def test_center_payload_keeps_unmanaged_tts_marker(self):
        server = {"id": "srv-a", "config_epoch": "e1", "config_revision": 6,
                  "domains": {"TTS": {"managed": False}}}
        payload = imagehub._cluster_config_payload(server)
        self.assertEqual(payload["domains"], {"TTS": {"managed": False}})

    def test_tts_unmanaged_cancels_retry_without_rewriting_unchanged(self):
        managed = _snap(5, domains={"TTS": {
            "enabled": True, "managed": True,
            "models": {"qwen3-tts": {"gpus": [0], "workers": 1}},
            "tts_gpu_workers": {"0": 1}}})
        with mock.patch.object(imagehub, "_apply_tts_worker_specs",
                               side_effect=Exception("busy")):
            imagehub._cluster_cfg_apply(managed)
        imagehub._CLUSTER_CFG["pending_ready_instances"] = {
            "TTS": {"epoch": "e1", "revision": 5,
                    "required": ["qwen3-tts"], "ready": []}}
        before_settings = json.loads(json.dumps(imagehub._settings))
        unmanaged = _snap(6, domains={"TTS": {"managed": False}})
        with mock.patch.object(imagehub, "_apply_tts_worker_specs") as apply_specs, \
                mock.patch.object(imagehub, "_save_settings") as save_settings:
            self.assertEqual(imagehub._cluster_cfg_apply(unmanaged), "applied")
        apply_specs.assert_not_called()
        save_settings.assert_not_called()
        self.assertEqual(imagehub._settings, before_settings)
        self.assertEqual(imagehub._CLUSTER_CFG["revision"], 6)
        self.assertFalse(imagehub._CLUSTER_CFG["retry_pending"])
        self.assertEqual(imagehub._CLUSTER_CFG["last_error"], "")
        self.assertNotIn("TTS", imagehub._CLUSTER_CFG["pending_restart"])
        self.assertNotIn("TTS", imagehub._CLUSTER_CFG["pending_revisions"])
        self.assertNotIn("TTS", imagehub._CLUSTER_CFG["pending_applied_at"])
        self.assertNotIn("TTS", imagehub._CLUSTER_CFG["pending_ready_instances"])
        with open(imagehub.CLUSTER_CONFIG_CACHE, encoding="utf-8") as f:
            cached = json.load(f)
        self.assertEqual(cached["snapshot"], unmanaged)
        self.assertFalse(cached["applied"]["retry_pending"])

        with mock.patch.object(imagehub, "_cluster_cfg_cache_save",
                               wraps=imagehub._cluster_cfg_cache_save) as cache_save, \
                mock.patch.object(imagehub, "_save_settings") as save_settings, \
                mock.patch.object(imagehub, "_apply_tts_worker_specs") as apply_specs:
            self.assertEqual(imagehub._cluster_cfg_apply(unmanaged), "unchanged")
        cache_save.assert_not_called()
        save_settings.assert_not_called()
        apply_specs.assert_not_called()

    def test_tts_retry_rejects_lower_revision_in_same_epoch(self):
        current = _snap(5, domains={"TTS": {
            "enabled": True,
            "models": {"qwen3-tts": {"gpus": [0], "workers": 1}},
            "tts_gpu_workers": {"0": 1}}})
        with mock.patch.object(imagehub, "_apply_tts_worker_specs",
                               side_effect=Exception("busy")):
            imagehub._cluster_cfg_apply(current)
        older = _snap(4, domains=current["domains"])
        with mock.patch.object(imagehub, "_apply_tts_worker_specs") as apply_specs:
            self.assertEqual(imagehub._cluster_cfg_apply(older), "unchanged")
        apply_specs.assert_not_called()
        self.assertEqual(imagehub._CLUSTER_CFG["revision"], 5)
        self.assertEqual(imagehub._CLUSTER_CFG["snapshot"], current)
        self.assertEqual(imagehub._CLUSTER_CFG["pending_revisions"], {"TTS": 5})
        self.assertTrue(imagehub._CLUSTER_CFG["retry_pending"])
        self.assertEqual(imagehub._CLUSTER_CFG["last_error"], "busy")

    def test_tts_retry_rejects_different_snapshot_at_same_revision(self):
        current = _snap(5, domains={"TTS": {
            "enabled": True,
            "models": {"qwen3-tts": {"gpus": [0], "workers": 1}},
            "tts_gpu_workers": {"0": 1}}})
        with mock.patch.object(imagehub, "_apply_tts_worker_specs",
                               side_effect=Exception("busy")):
            imagehub._cluster_cfg_apply(current)
        different = _snap(5, domains={"TTS": {
            "enabled": True,
            "models": {"qwen3-tts": {"gpus": [0], "workers": 2}},
            "tts_gpu_workers": {"0": 1}}})
        with mock.patch.object(imagehub, "_apply_tts_worker_specs") as apply_specs:
            self.assertEqual(imagehub._cluster_cfg_apply(different), "unchanged")
        apply_specs.assert_not_called()
        self.assertEqual(imagehub._CLUSTER_CFG["snapshot"], current)
        self.assertEqual(imagehub._settings["tts_models"]["qwen3-tts"]["workers"], 1)
        self.assertTrue(imagehub._CLUSTER_CFG["retry_pending"])
        self.assertEqual(imagehub._CLUSTER_CFG["last_error"], "busy")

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

    def test_tts_start_rejects_untracked_ready_listener(self):
        port = imagehub.TTS_PORT
        worker = {"state": "stopped", "proc": None, "pid": None,
                  "adopted": [], "adopt_scan_unknown": False, "error": None}
        with mock.patch.object(imagehub, "TTS_WORKERS", [{"port": port, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_tts_json",
                                  return_value={"ok": True, "state": "ready"}), \
                mock.patch.object(imagehub, "_pid_on_port_strict", return_value=4100), \
                mock.patch.object(imagehub, "_asr_gateway_unload"), \
                mock.patch.object(imagehub.os.path, "exists", return_value=False):
            self.assertFalse(imagehub._tts_start(timeout=0))

    def test_tts_begin_request_rejects_untracked_ready_listener(self):
        port = imagehub.TTS_PORT
        worker = {"state": "ready", "proc": None, "pid": None,
                  "adopted": [], "adopt_scan_unknown": False, "error": None}
        imagehub._settings["tts_enabled"] = True
        with mock.patch.dict(imagehub._tts, {"active": 0, "state": "ready"},
                             clear=False), \
                mock.patch.object(imagehub, "TTS_WORKERS", [{"port": port, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_tts_json",
                                  return_value={"ok": True, "state": "ready"}), \
                mock.patch.object(imagehub, "_pid_on_port_strict", return_value=4100), \
                mock.patch.object(imagehub, "_wait_asr_idle", return_value=True), \
                mock.patch.object(imagehub, "_wait_image_idle", return_value=True), \
                mock.patch.object(imagehub, "_arbiter_acquire", return_value=True), \
                mock.patch.object(imagehub, "_arbiter_release"), \
                mock.patch.object(imagehub, "_image_busy", return_value=False), \
                mock.patch.object(imagehub, "stop_service"), \
                mock.patch.object(imagehub, "_stop_comfy"), \
                mock.patch.object(imagehub, "_save_state"), \
                mock.patch.object(imagehub, "_tts_start", return_value=False):
            self.assertFalse(imagehub._tts_begin_request(timeout=1))
            self.assertEqual(imagehub._tts["active"], 0)

    def test_tts_start_reuses_tracked_proc_only_with_matching_listener(self):
        port = imagehub.TTS_PORT
        proc = mock.Mock(pid=4321)
        proc.poll.return_value = None
        worker = {"state": "ready", "proc": proc, "pid": proc.pid,
                  "adopted": [], "adopt_scan_unknown": False, "error": None}
        with mock.patch.object(imagehub, "TTS_WORKERS", [{"port": port, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_tts_json",
                                  return_value={"ok": True, "state": "ready"}), \
                mock.patch.object(imagehub, "_pid_on_port_strict", return_value=4321):
            self.assertTrue(imagehub._tts_start(timeout=0))

    def test_tts_unknown_adopted_can_heal_after_scan_and_process_disappear(self):
        port = imagehub.TTS_PORT
        worker = {"state": "stopped", "proc": None, "pid": None, "error": None}
        with mock.patch.dict(imagehub._tts,
                             {"state": "stopped", "proc": None}, clear=False), \
                mock.patch.object(imagehub, "TTS_WORKERS", [{"port": port, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_tts_json", return_value=None), \
                mock.patch.object(imagehub, "_pid_on_port_strict", return_value=None), \
                mock.patch.object(imagehub, "_tts_scan_worker_pids",
                                  side_effect=[[4321], []]), \
                mock.patch.object(imagehub, "_tts_scan_all_worker_pids",
                                  side_effect=[{port: [4321]}, {}]), \
                mock.patch.object(imagehub, "_tts_track_adopted_pid", return_value=None), \
                mock.patch.object(imagehub.os, "stat",
                                  return_value=mock.Mock(st_uid=os.getuid())), \
                mock.patch.object(imagehub, "_proc_state_starttime",
                                  side_effect=FileNotFoundError(4321)):
            imagehub._tts_adopt()
            self.assertTrue(worker.get("adopted"))
            self.assertFalse(imagehub._tts_local_workers_stopped())
            imagehub._tts_adopt()
            self.assertEqual(worker.get("adopted"), [])
            self.assertTrue(imagehub._tts_local_workers_stopped())

    def test_tts_scan_skips_foreign_uid_before_accepting_records(self):
        port = imagehub.TTS_PORT
        argv = {
            4100: ["python", "-m", "tts_service.app", "--port", str(port)],
            4101: ["python", "-m", "tts_service.app", "--port", str(port)],
        }
        uids = {4100: os.getuid() + 1, 4101: os.getuid()}
        with mock.patch.object(imagehub.os, "listdir", return_value=["4100", "4101"]), \
                mock.patch.object(imagehub, "_read_proc_argv",
                                  side_effect=lambda pid: argv[int(pid)]), \
                mock.patch.object(imagehub.os, "stat",
                                  side_effect=lambda path: mock.Mock(
                                      st_uid=uids[int(str(path).rsplit("/", 1)[-1])])):
            self.assertEqual(imagehub._tts_scan_worker_pids(port), [4101])
            self.assertEqual(imagehub._tts_scan_all_worker_pids(), {port: [4101]})

    def test_tts_scan_requires_exact_module_argv_element(self):
        port = imagehub.TTS_PORT
        argv = {
            4100: ["python", "-m", "not_tts_service.app", "--port", str(port)],
            4101: ["python", "-m", "tts_service.app.extra", "--port", str(port)],
            4102: ["python", "-m", "tts_service.app", "--port", str(port)],
        }
        with mock.patch.object(imagehub.os, "listdir",
                               return_value=["4100", "4101", "4102"]), \
                mock.patch.object(imagehub, "_read_proc_argv",
                                  side_effect=lambda pid: argv[int(pid)]), \
                mock.patch.object(imagehub.os, "stat",
                                  return_value=mock.Mock(st_uid=os.getuid())):
            self.assertEqual(imagehub._tts_scan_worker_pids(port), [4102])
            self.assertEqual(imagehub._tts_scan_all_worker_pids(), {port: [4102]})

    def test_tts_foreign_listener_is_skipped_not_adopted_as_unknown(self):
        port = imagehub.TTS_PORT
        workers = [{"port": port, "gpu": 0}]
        tts_state = {"proc": None, "state": "stopped", "error": None,
                     "active": 0, "pending": 0,
                     "workers": {port: {"proc": None, "state": "stopped",
                                        "error": None}}}
        with mock.patch.object(imagehub, "TTS_WORKERS", workers), \
                mock.patch.dict(imagehub._tts, tts_state, clear=False), \
                mock.patch.object(imagehub, "_tts_scan_all_worker_pids",
                                  return_value={}), \
                mock.patch.object(imagehub, "_tts_scan_worker_pids", return_value=[]), \
                mock.patch.object(imagehub, "_tts_json",
                                  return_value={"ok": True, "state": "ready"}), \
                mock.patch.object(imagehub, "_pid_on_port_strict", return_value=4100), \
                mock.patch.object(imagehub, "_proc_state_starttime",
                                  return_value=("S", "1")), \
                mock.patch.object(imagehub, "_read_proc_argv",
                                  return_value=["python", "-m", "tts_service.app",
                                                "--port", str(port)]), \
                mock.patch.object(imagehub.os, "stat",
                                  return_value=mock.Mock(st_uid=os.getuid() + 1)):
            imagehub._tts_adopt()
            worker = imagehub._tts["workers"][port]
            self.assertEqual(worker.get("adopted"), [])
            self.assertIsNone(worker.get("pid"))
            self.assertEqual(imagehub._tts.get("adopted_ports"), [])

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
                mock.patch.object(imagehub.os, "stat",
                                  return_value=mock.Mock(st_uid=os.getuid())), \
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
        self.assertEqual(imagehub._CLUSTER_CFG["pending_applied_at"],
                         {"IMG": 1.0, "VID": 1.0})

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


    def test_apply_standard_enabled_rows_to_local_settings(self):
        """Task 2：中心下发标准 enabled 字段在节点校验/应用中的落盘与兼容。"""
        d = _snap(2, domains={
            "IMG": {"enabled": True, "models": {
                "qwen": {"enabled": False, "gpus": [0], "workers": 1},
                "zimage": {"enabled": True, "gpus": [0], "workers": 1}}},
            "TTS": {"enabled": True, "tts_gpu_workers": {"0": 1},
                    "models": {
                        "cosyvoice3": {"enabled": False, "gpus": [0],
                                       "workers": 2},
                        "qwen3-tts": {"enabled": True, "gpus": [0],
                                      "workers": 1}}},
            "ASR": {"enabled": True, "models": {
                "paraformer-zh": {"enabled": False, "gpus": [0],
                                  "workers": 1}}},
        })
        with mock.patch.object(imagehub, "_apply_tts_worker_specs"), \
                mock.patch.object(imagehub, "_tts_config_busy",
                                  return_value=False):
            self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertIs(imagehub._settings["img_models"]["qwen"]["enabled"],
                      False)
        self.assertIs(imagehub._settings["img_models"]["zimage"]["enabled"],
                      True)
        self.assertFalse(imagehub._model_enabled("qwen"))
        self.assertTrue(imagehub._model_enabled("zimage"))
        self.assertIs(
            imagehub._settings["tts_models"]["cosyvoice3"]["enabled"], False)
        self.assertEqual(
            imagehub._settings["tts_models"]["cosyvoice3"]["gpus"], [0])
        self.assertIs(
            imagehub._settings["tts_models"]["qwen3-tts"]["enabled"], True)
        self.assertFalse(imagehub._tts_model_enabled("cosyvoice3"))
        self.assertTrue(imagehub._tts_model_enabled("qwen3-tts"))
        self.assertIs(
            imagehub._settings["asr_models"]["paraformer-zh"]["enabled"],
            False)
        # 旧快照缺 enabled 仍兼容读取
        old = _snap(3, domains={"IMG": {"enabled": True, "models": {
            "qwen": {"gpus": [0], "workers": 1}}}})
        with mock.patch.object(imagehub, "_save_settings", return_value=True):
            self.assertEqual(imagehub._cluster_cfg_apply(old), "applied")
        self.assertNotIn("enabled", imagehub._settings["img_models"]["qwen"])


    def test_apply_ocr_paddleocr_standard_models_enabled_and_effective(self):
        """I8：节点校验/保存 OCR/PA 标准 rows enabled 并在 effective 展示。"""
        import placement
        d = _snap(2, domains={
            "OCR": {"enabled": True, "models": {
                "mineru": {"enabled": True, "gpus": [0], "workers": 1,
                           "cards": 1, "concurrency": 1}}},
            "PADDLEOCR": {"enabled": True, "models": {
                "vl": {"enabled": False, "gpus": [0], "workers": 1,
                       "cards": 1, "concurrency": 1},
                "v6": {"gpus": [0], "workers": 1, "cards": 1,
                       "concurrency": 1}}},
        })
        with mock.patch.object(imagehub, "_apply_tts_worker_specs"):
            self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertIs(imagehub._settings["ocr_models"]["mineru"]["enabled"],
                      True)
        self.assertIs(
            imagehub._settings["paddleocr_models"]["vl"]["enabled"], False)
        self.assertIs(
            imagehub._settings["paddleocr_models"]["v6"]["enabled"], False)
        eff = imagehub._effective_cfg_snapshot()
        self.assertIn("ocr_models", eff)
        self.assertIn("paddleocr_models", eff)
        local_cfg = imagehub._cluster_local_server_cfg()
        ocr = placement.effective_models(local_cfg, "OCR")
        self.assertEqual([(r["model"], r["enabled"]) for r in ocr],
                         [("mineru", True)])
        pa = {r["model"]: r["enabled"]
              for r in placement.effective_models(local_cfg, "PADDLEOCR")}
        self.assertEqual(pa, {"v6": False, "vl": False})
        # 非法 enabled 原子拒绝
        before = json.dumps(imagehub._settings, sort_keys=True)
        bad = _snap(3, domains={"OCR": {"enabled": True, "models": {
            "mineru": {"enabled": "true", "gpus": [0], "workers": 1}}}})
        with self.assertRaises(ValueError):
            imagehub._cluster_cfg_apply(bad)
        self.assertEqual(json.dumps(imagehub._settings, sort_keys=True), before)

    def test_n1_save_load_restart_same_revision_keeps_ocr_paddle_effective(self):
        """N1：ocr_models/paddleocr_models 入默认配置，重启同 rev 仍有效。"""
        import placement
        d = _snap(2, domains={
            "OCR": {"enabled": True, "models": {
                "mineru": {"enabled": True, "gpus": [0], "workers": 1,
                           "cards": 1, "concurrency": 1}}},
            "PADDLEOCR": {"enabled": True, "models": {
                "vl": {"enabled": True, "gpus": [0], "workers": 1,
                       "cards": 1, "concurrency": 1}}},
        })
        with mock.patch.object(imagehub, "_apply_tts_worker_specs"):
            self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        self.assertIn("ocr_models", imagehub._DEF_SETTINGS)
        self.assertIn("paddleocr_models", imagehub._DEF_SETTINGS)
        # 模拟重启：从磁盘重载 settings 与 cluster-config 缓存
        reloaded = imagehub._load_settings()
        self.assertIn("ocr_models", reloaded)
        self.assertIn("paddleocr_models", reloaded)
        self.assertIs(reloaded["ocr_models"]["mineru"]["enabled"], True)
        self.assertIs(
            reloaded["paddleocr_models"]["vl"]["enabled"], True)
        imagehub._settings = reloaded
        imagehub._CLUSTER_CFG.update({
            "epoch": "", "revision": 0, "applied_at": 0.0,
            "last_error": "", "pending_restart": [], "pending_revisions": {},
            "retry_pending": False, "snapshot": None, "loaded": False})
        imagehub._cluster_cfg_cache_load()
        self.assertEqual(imagehub._cluster_cfg_apply(d), "unchanged")
        eff = imagehub._effective_cfg_snapshot()
        self.assertTrue(eff["ocr_models"]["mineru"]["enabled"])
        self.assertTrue(eff["paddleocr_models"]["vl"]["enabled"])
        local_cfg = imagehub._cluster_local_server_cfg()
        self.assertEqual(
            placement.effective_models(local_cfg, "OCR")[0]["enabled"], True)
        self.assertEqual(
            placement.effective_models(local_cfg, "PADDLEOCR")[0]["enabled"],
            True)

    def test_minor1_local_server_payload_includes_ocr_paddle_models(self):
        """Minor1：/api/servers local payload 含 OCR/PA 域与标准 models。"""
        d = _snap(2, domains={
            "OCR": {"enabled": True, "models": {
                "mineru": {"enabled": True, "gpus": [0], "workers": 1,
                           "cards": 1, "concurrency": 1}}},
            "PADDLEOCR": {"enabled": True, "models": {
                "vl": {"enabled": False, "gpus": [0], "workers": 1,
                       "cards": 1, "concurrency": 1}}},
        })
        with mock.patch.object(imagehub, "_apply_tts_worker_specs"):
            self.assertEqual(imagehub._cluster_cfg_apply(d), "applied")
        req = mock.Mock(headers={})
        with mock.patch.object(imagehub, "api_gpu", return_value=[]), \
                mock.patch.object(imagehub, "_domain_state",
                                  return_value={}), \
                mock.patch.object(imagehub, "_primary_ip",
                                  return_value="127.0.0.1"):
            payload = imagehub._local_server_payload(req)
        self.assertIn("OCR", payload["domains"])
        self.assertIn("PADDLEOCR", payload["domains"])
        self.assertEqual(payload["domains"]["OCR"]["models"],
                         imagehub._settings["ocr_models"])
        self.assertEqual(payload["domains"]["PADDLEOCR"]["models"],
                         imagehub._settings["paddleocr_models"])
        self.assertIs(
            payload["domains"]["OCR"]["models"]["mineru"]["enabled"], True)
        self.assertIs(
            payload["domains"]["PADDLEOCR"]["models"]["vl"]["enabled"], False)
        local_cfg = imagehub._cluster_local_server_cfg()
        self.assertEqual(payload["domains"]["OCR"]["models"],
                         local_cfg["domains"]["OCR"]["models"])
        self.assertEqual(payload["domains"]["PADDLEOCR"]["models"],
                         local_cfg["domains"]["PADDLEOCR"]["models"])

    def test_minor3_old_snapshot_without_ocr_models_key_preserves_rows(self):
        """Minor3：旧快照 OCR/PA 无 models 键不得把本地标准行清成 {}。"""
        first = _snap(2, domains={
            "OCR": {"enabled": True, "models": {
                "mineru": {"enabled": True, "gpus": [0], "workers": 1,
                           "cards": 1, "concurrency": 1}}},
            "PADDLEOCR": {"enabled": True, "models": {
                "vl": {"enabled": False, "gpus": [0], "workers": 1,
                       "cards": 1, "concurrency": 1}}},
        })
        with mock.patch.object(imagehub, "_apply_tts_worker_specs"):
            self.assertEqual(imagehub._cluster_cfg_apply(first), "applied")
        saved_ocr = copy.deepcopy(imagehub._settings["ocr_models"])
        saved_pa = copy.deepcopy(imagehub._settings["paddleocr_models"])
        old = _snap(3, domains={
            "OCR": {"enabled": False, "api_store": False},
            "PADDLEOCR": {"enabled": False, "timeout_s": 30},
        })
        with mock.patch.object(imagehub, "_apply_tts_worker_specs"):
            self.assertEqual(imagehub._cluster_cfg_apply(old), "applied")
        self.assertEqual(imagehub._settings["ocr_models"], saved_ocr)
        self.assertEqual(imagehub._settings["paddleocr_models"], saved_pa)
        self.assertFalse(imagehub._settings["local_domains"]["OCR"])
        # 显式 models:{} 仍允许清空
        clear = _snap(4, domains={
            "OCR": {"enabled": False, "models": {}},
            "PADDLEOCR": {"enabled": False, "models": {}},
        })
        with mock.patch.object(imagehub, "_apply_tts_worker_specs"):
            self.assertEqual(imagehub._cluster_cfg_apply(clear), "applied")
        self.assertEqual(imagehub._settings["ocr_models"], {})
        self.assertEqual(imagehub._settings["paddleocr_models"], {})


class NodeDisabledVidModelValidationTests(unittest.TestCase):
    """节点校验：VID 禁用行放宽 GPU 形状/受管范围，启用行仍严格。"""

    def _validate(self, domains):
        with mock.patch.object(imagehub, "_cluster_cfg_allowed_gpus",
                               return_value=[0, 1, 2, 3, 4]):
            return imagehub._cluster_cfg_validate(domains)

    def test_accepts_disabled_vid_rows_with_any_gpu_count(self):
        cases = (
            ("h3ray", []), ("h3ray", [0]), ("h3ray", [9]),
            ("h3v", []), ("h3v", [0, 1, 2]),
            ("k6", []), ("k6", [0, 1, 2, 3, 4]),
        )
        for model, gpus in cases:
            with self.subTest(model=model, gpus=gpus):
                cleaned = self._validate({"VID": {
                    "enabled": True,
                    "models": {model: {
                        "enabled": False, "gpus": gpus, "workers": 1}}}})
                row = cleaned["VID"]["models"][model]
                self.assertIs(row["enabled"], False)
                self.assertEqual(
                    row["gpus"], sorted(g for g in gpus if g in (0, 1, 2, 3, 4)))

    def test_disabled_h3ray_invalid_workers_map_does_not_reject(self):
        cleaned = self._validate({"VID": {
            "enabled": True,
            "models": {"h3ray": {
                "enabled": False, "gpus": [0], "workers": 1,
                "workers_map": {"9": 2, "0": 3}}}}})
        row = cleaned["VID"]["models"]["h3ray"]
        self.assertIs(row["enabled"], False)
        self.assertEqual(row["workers_map"], {"0": 3})
        self.assertEqual(row["workers"], 3)

    def test_center_cleaned_disabled_h3ray_row_is_accepted_as_whole_domain(self):
        center_models = imagehub._clean_cluster_models(
            "VID", {"h3ray": {"enabled": False, "gpus": [0],
                              "workers": 1}},
            [0, 1, 2, 3, 4])
        cleaned = self._validate({"VID": {
            "enabled": True, "models": center_models}})
        row = cleaned["VID"]["models"]["h3ray"]
        self.assertIs(row["enabled"], False)
        self.assertEqual(row["gpus"], [0])

    def test_rejects_enabled_or_legacy_vid_rows_with_bad_shapes(self):
        cases = (
            ("h3ray", {"enabled": True, "gpus": [0]},
             "Raylight 双卡必须是正好 2 张 GPU"),
            ("h3ray", {"gpus": [0]}, "Raylight 双卡必须是正好 2 张 GPU"),
            ("h3v", {"enabled": True, "gpus": [0, 1, 2]},
             "Tela 视频可选 1~2 张 GPU"),
            ("k6", {"enabled": True, "gpus": [0, 1, 2, 3, 4]},
             "k6 可选 1~4 张 GPU"),
        )
        for model, row, message in cases:
            with self.subTest(model=model, row=row):
                with self.assertRaises(ValueError) as ctx:
                    self._validate({"VID": {
                        "enabled": True, "models": {model: row}}})
                self.assertIn(message, str(ctx.exception))

class RefreshTests(unittest.TestCase):
    def setUp(self):
        self._old_cfg = dict(imagehub._CLUSTER_CFG)
        self._old_role = imagehub.APP_ROLE
        self._old_pull = imagehub.CLUSTER_CONFIG_PULL
        self._old_mg = imagehub._settings.get("managed_gpus")
        imagehub._CLUSTER_CFG.update({
            "epoch": "", "revision": 0, "applied_at": 0.0,
            "last_try": 0.0, "last_error": "", "pending_restart": [],
            "pending_revisions": {}, "pending_applied_at": {},
            "pending_ready_instances": {}, "retry_pending": False,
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
