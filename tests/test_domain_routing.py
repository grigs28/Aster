import copy
import os
import tempfile
import time
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="imagehub-domain-routing-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))

import app as imagehub  # noqa: E402
import placement  # noqa: E402


class DomainRoutingTests(unittest.TestCase):
    def test_openai_audio_paths_are_not_img(self):
        self.assertEqual(imagehub._path_domain("/v1/audio/speech"), "TTS")
        self.assertEqual(
            imagehub._path_domain("/v1/audio/transcriptions"), "ASR")
        self.assertEqual(
            imagehub._path_domain("/v1/audio/speech/extra"), "TTS")

    def test_image_paths_still_img(self):
        self.assertEqual(
            imagehub._path_domain("/v1/images/generations"), "IMG")
        self.assertEqual(imagehub._path_domain("/api/compare"), "IMG")
        self.assertEqual(imagehub._path_domain("/v1/design/run"), "IMG")

    def test_domain_targets_not_public(self):
        from fastapi.testclient import TestClient
        c = TestClient(imagehub.app)
        self.assertNotIn("domain_targets", c.get("/api/settings").json())

    def test_native_tts_asr(self):
        self.assertEqual(imagehub._path_domain("/api/tts/speak"), "TTS")
        self.assertEqual(imagehub._path_domain("/api/asr/models"), "ASR")
        self.assertEqual(imagehub._path_domain("/api/asr/preload"), "ASR")
        self.assertEqual(imagehub._path_domain("/api/asr/history"), "")
        self.assertEqual(imagehub._path_domain("/api/video/run"), "VID")


class PlacementRoutingTests(unittest.TestCase):
    """Task10 组1：删除 domain_targets 静态路由与受管域 DOMAIN_URL 兜底。"""

    def setUp(self):
        self._old_settings = copy.deepcopy(imagehub._settings)
        self._old_servers_cfg = copy.deepcopy(imagehub._settings.get("servers"))
        self._old_status = copy.deepcopy(imagehub._cluster_status)
        with imagehub._agent_status_lock:
            self._old_agent = copy.deepcopy(imagehub._agent_status)
        self._old_domain_url = imagehub.DOMAIN_URL
        self._old_domain_token = imagehub.DOMAIN_TOKEN
        imagehub._cluster_status.clear()
        with imagehub._agent_status_lock:
            imagehub._agent_status.clear()

    def tearDown(self):
        imagehub._settings.clear()
        imagehub._settings.update(self._old_settings)
        imagehub._cluster_status.clear()
        imagehub._cluster_status.update(self._old_status)
        with imagehub._agent_status_lock:
            imagehub._agent_status.clear()
            imagehub._agent_status.update(self._old_agent)
        imagehub.DOMAIN_URL = self._old_domain_url
        imagehub.DOMAIN_TOKEN = self._old_domain_token

    def _server(self, sid, gpus=(0,), **kw):
        srv = {
            "id": sid, "label": sid, "address": "192.168.0.99",
            "agent_port": 5578, "enabled": True, "drain": False,
            "agent_token_hash": imagehub._agent_hash("tok-" + sid),
            "reserved_gpus": [], "gpus_cached": list(gpus),
            "managed_gpus_cached": list(gpus),
            "gpus_cached_at": time.time(),
            "domains": {
                "IMG": {"enabled": True, "models": {
                    "qwen": {"enabled": True, "gpus": list(gpus),
                             "workers": 1, "cards": 1, "concurrency": 1}}},
            },
        }
        srv.update(kw)
        return srv

    def _agent(self, sid, online=True, gpus=(0,)):
        srv = imagehub._server_cfg_by_id(sid)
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
        with imagehub._agent_status_lock:
            imagehub._agent_status[sid] = st

    def _heartbeat(self, sid, domain="IMG", model="qwen", gpus=(0,), **hw):
        entry = {
            "model": model,
            "group_id": placement.make_group_id(domain, model, list(gpus)),
            "active": 0, "queue": 0, "oldest_wait_s": 0.0,
            "workers": 1, "available": True, "loaded": False,
            "actual_gpus": list(gpus),
            "placement_adopt": 1, "center_placement": 1,
        }
        entry.update(hw)
        imagehub._cluster_status[(sid, domain)] = {
            "server_id": sid, "domain": domain,
            "lease_id": "", "epoch": 0, "active_jobs": 0, "queue_depth": 0,
            "oldest_wait_s": 0.0, "loaded": "[]", "gpu_usage": "{}",
            "models": [entry], "updated": time.time(),
        }

    def test_managed_domains_use_center_placement_not_domain_targets_or_domain_url(self):
        self.assertEqual(imagehub._FORWARD_PLACE, "PLACE")
        with mock.patch.dict(imagehub._settings,
                             {"domain_targets": {"IMG": "srv-a",
                                                 "TTS": "srv-a",
                                                 "OCR": "srv-a",
                                                 "PADDLEOCR": "srv-a"},
                              "servers": [self._server("srv-a")]},
                             clear=False), \
                mock.patch.object(imagehub, "_fwd_tokens",
                                  return_value={"srv-a": "tok-a"}), \
                mock.patch.object(imagehub, "DOMAIN_URL",
                                  "https://192.168.0.70:8443"), \
                mock.patch.object(imagehub, "DOMAIN_TOKEN", "domain-token"):
            for path in ("/v1/images/generations", "/api/edit",
                         "/api/video/generations", "/v1/audio/speech",
                         "/v1/audio/transcriptions", "/api/tts/speak",
                         "/api/asr/models", "/ocr/mineru/file_parse",
                         "/ocr/mineru/health", "/paddleocr/ocr"):
                with self.subTest(path=path):
                    self.assertEqual(imagehub._forward_target(path),
                                     ("PLACE", None, ""))
            # 非托管本地状态路径保留 DOMAIN_URL 兜底（与受管域分离）
            self.assertEqual(
                imagehub._forward_target("/api/status"),
                ("https://192.168.0.70:8443", "domain-token", ""))

    def test_domain_targets_residual_is_not_read_or_public(self):
        self.assertNotIn("domain_targets", imagehub._DEF_SETTINGS)
        with mock.patch.dict(imagehub._settings,
                             {"domain_targets": {"IMG": "srv-static"},
                              "servers": [self._server("srv-auto")]},
                             clear=False), \
                mock.patch.object(imagehub, "DOMAIN_URL", ""):
            self.assertEqual(
                imagehub._forward_target("/v1/images/generations"),
                ("PLACE", None, ""))
        from fastapi.testclient import TestClient
        c = TestClient(imagehub.app)
        self.assertNotIn("domain_targets", c.get("/api/settings").json())

    def test_same_domain_two_servers_auto_candidates_without_targets(self):
        srv_a = self._server("srv-a", gpus=(0,))
        srv_b = self._server("srv-b", gpus=(1,))
        imagehub._settings["servers"] = [srv_a, srv_b]
        imagehub._settings["domain_targets"] = {"IMG": "srv-b"}
        self._agent("srv-a", True, [0])
        self._agent("srv-b", True, [1])
        self._heartbeat("srv-a", gpus=(0,), active=0, queue=1, workers=1)
        self._heartbeat("srv-b", gpus=(1,), active=0, queue=0, workers=1)
        with mock.patch.object(imagehub, "_cluster_free_gpus",
                               side_effect=lambda sid: (
                                   [0] if sid == "srv-a" else [1])), \
                mock.patch.object(imagehub.time, "time",
                                  return_value=self._now_ts()):
            cands = imagehub._cluster_placement_candidates("IMG", "qwen")
        self.assertEqual({c["server_id"] for c in cands},
                         {"srv-a", "srv-b"})
        # 0.39.95 填满优先：srv-a 已有 queue 占用，先填满该组再选空闲 srv-b
        self.assertEqual(cands[0]["server_id"], "srv-a")
        self.assertEqual(imagehub._cluster_multi_server_ready("IMG"),
                         True)

    def _now_ts(self):
        return list(imagehub._cluster_status.values())[0]["updated"]

    def test_no_config_or_capability_never_falls_back_to_single_node(self):
        # 无配置/无心跳/缺能力/不可用：候选为空、多机不就绪；受管路由仍需中心放置
        imagehub._settings["servers"] = [self._server("srv-a")]
        self._agent("srv-a", True, [0])
        with mock.patch.object(imagehub, "_cluster_free_gpus",
                               return_value=[0]):
            self.assertEqual(
                imagehub._cluster_placement_candidates("IMG", "qwen"), [])
            self.assertFalse(imagehub._cluster_multi_server_ready("IMG"))
            self._heartbeat("srv-a", placement_adopt=0)
            self.assertEqual(
                imagehub._cluster_placement_candidates("IMG", "qwen"), [])
            self._heartbeat("srv-a", center_placement=0)
            self.assertEqual(
                imagehub._cluster_placement_candidates("IMG", "qwen"), [])
            self._heartbeat("srv-a", available=False)
            self.assertEqual(
                imagehub._cluster_placement_candidates("IMG", "qwen"), [])
            self._heartbeat("srv-a", gpus=(), workers=0)
            self.assertEqual(
                imagehub._cluster_placement_candidates("IMG", "qwen"), [])

    def test_two_servers_need_valid_config_and_capability_for_multi_server(self):
        srv_a = self._server("srv-a", gpus=(0,))
        srv_b = self._server("srv-b", gpus=(1,),
                             domains={"IMG": {"enabled": False,
                                              "models": {}}})
        imagehub._settings["servers"] = [srv_a, srv_b]
        self._agent("srv-a", True, [0])
        self._agent("srv-b", True, [1])
        self._heartbeat("srv-a", gpus=(0,))
        self._heartbeat("srv-b", gpus=(1,))
        with mock.patch.object(imagehub, "_cluster_free_gpus",
                               side_effect=lambda sid: (
                                   [0] if sid == "srv-a" else [1])):
            self.assertFalse(imagehub._cluster_multi_server_ready("IMG"))
            self._heartbeat("srv-b", gpus=(1,), placement_adopt=0)
            self.assertFalse(imagehub._cluster_multi_server_ready("IMG"))


if __name__ == "__main__":
    unittest.main()
