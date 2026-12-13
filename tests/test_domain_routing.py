import os
import tempfile
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="imagehub-domain-routing-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))

import app as imagehub  # noqa: E402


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
        self.assertEqual(imagehub._path_domain("/api/asr/transcribe"), "ASR")
        self.assertEqual(imagehub._path_domain("/api/video/run"), "VID")


class DrainForwardTests(unittest.TestCase):
    """0.39.57：drain 服务器不再接收新的静态入口转发。"""

    @staticmethod
    def _settings(drain):
        return {
            "domain_targets": {"IMG": "srv-a"},
            "servers": [{
                "id": "srv-a", "address": "10.0.0.10", "agent_port": 5578,
                "enabled": True, "drain": drain,
                "domains": {"IMG": {"enabled": True}},
            }],
        }

    def _forward(self, drain):
        with mock.patch.dict(imagehub._settings, self._settings(drain),
                             clear=False), \
                mock.patch.object(imagehub, "_fwd_tokens",
                                  return_value={"srv-a": "tok"}), \
                mock.patch.object(imagehub, "DOMAIN_URL", ""):
            return imagehub._forward_target("/v1/images/generations")

    def test_drain_blocks_forwarding(self):
        """enabled=true、域 enabled=true 时，drain 仍必须拒绝新任务。"""
        self.assertEqual(self._forward(True),
                         ("ERR", "server_draining", "srv-a"))

    def test_non_drain_forwarding_unchanged(self):
        """非 drain 且启用时维持原有代理 URL 语义。"""
        self.assertEqual(
            self._forward(False),
            ("http://10.0.0.10:5578/agent/proxy/5569", "tok", "srv-a"))


if __name__ == "__main__":
    unittest.main()
