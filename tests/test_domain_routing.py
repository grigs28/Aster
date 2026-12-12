import os
import tempfile
import unittest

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


if __name__ == "__main__":
    unittest.main()
