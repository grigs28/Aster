import io
import os
import tempfile
import unittest
import wave

TMP = tempfile.mkdtemp(prefix="imagehub-tts-batch-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_TTS_OUT", os.path.join(TMP, "tts"))

import app as imagehub  # noqa: E402
import tts_service.app as tts_app  # noqa: E402
from tts_service.models import FakeEngine  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def _wav_bytes(seconds=0.2, sr=24000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * int(sr * seconds))
    return buf.getvalue()


def _write_wav(path, seconds=0.2, sr=24000):
    with open(path, "wb") as f:
        f.write(_wav_bytes(seconds, sr))


class WorkerBatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="tts-worker-batch-")
        self.old_batch = tts_app.BATCH_ROOT
        self.old_asset = tts_app.ASSET_ROOT
        tts_app.BATCH_ROOT = os.path.join(self.tmp, "jobs")
        tts_app.ASSET_ROOT = self.tmp
        os.makedirs(os.path.join(self.tmp, "voices"), exist_ok=True)
        self.ref = os.path.join(self.tmp, "voices", "ref.wav")
        _write_wav(self.ref)
        self.app = tts_app.create_app(FakeEngine())
        self.assertTrue(self.app.state.ready.wait(3))
        self.c = TestClient(self.app)

    def tearDown(self):
        tts_app.BATCH_ROOT = self.old_batch
        tts_app.ASSET_ROOT = self.old_asset

    def test_batch_custom_design_clone(self):
        items = [
            {"id": "a", "variant": "custom", "text": "第一段。",
             "language": "Chinese", "speaker": "Serena", "instruct": "平静"},
            {"id": "b", "variant": "custom", "text": "第二段。",
             "language": "Chinese", "speaker": "Serena", "instruct": "平静"},
            {"id": "c", "variant": "design", "text": "系统面板。",
             "language": "Chinese", "instruct": "平静电子音"},
            {"id": "d", "variant": "clone", "text": "克隆。",
             "language": "Chinese", "ref_audio": self.ref,
             "ref_text": "参考文本"},
        ]
        r = self.c.post("/api/tts/batch", json={
            "job_id": "job1", "items": items, "max_new_tokens": 512})
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual({x["id"] for x in data["items"]}, {"a", "b", "c", "d"})
        for item in data["items"]:
            self.assertIsNone(item["error"])
            self.assertTrue(os.path.isfile(os.path.join(
                tts_app.BATCH_ROOT, "job1", item["file"])))

    def test_batch_validation(self):
        bad = self.c.post("/api/tts/batch", json={
            "job_id": "bad/../id", "items": []})
        self.assertEqual(bad.status_code, 400)
        dup = self.c.post("/api/tts/batch", json={
            "job_id": "j2", "items": [
                {"id": "a", "variant": "custom", "text": "x",
                 "speaker": "Serena"},
                {"id": "a", "variant": "custom", "text": "y",
                 "speaker": "Serena"}]})
        self.assertEqual(dup.status_code, 400)


class BatchLogicTests(unittest.TestCase):
    def test_estimate_tokens(self):
        self.assertGreaterEqual(imagehub._estimate_tts_tokens("字" * 200), 800)
        self.assertEqual(imagehub._estimate_tts_tokens("字" * 3000), 8000)

    def test_pack_custom_batches(self):
        items = [imagehub.TTSBatchItem(
            id=f"c{i}", variant="custom", text="字" * 200,
            language="Chinese", speaker="Serena") for i in range(4)]
        batches = imagehub._pack_batch_groups(items, 12000, 3)
        self.assertEqual([len(b) for b in batches], [3, 1])
        self.assertEqual(len({x.id for b in batches for x in b}), 4)

    def test_pack_long_text_splits(self):
        items = [imagehub.TTSBatchItem(
            id=f"c{i}", variant="custom", text="字" * 3000,
            language="Chinese", speaker="Serena") for i in range(2)]
        batches = imagehub._pack_batch_groups(items, 12000, 3)
        self.assertEqual([len(b) for b in batches], [1, 1])

    def test_pack_design_is_single(self):
        items = [imagehub.TTSBatchItem(
            id=f"d{i}", variant="design", text="字" * 10,
            language="Chinese", instruct="电子音") for i in range(2)]
        batches = imagehub._pack_batch_groups(items, 12000, 3)
        self.assertEqual([len(b) for b in batches], [1, 1])

    def test_clone_voice_registry_and_resolve(self):
        tmp = tempfile.mkdtemp(prefix="tts-voice-")
        old = imagehub.TTS_VOICES_DIR
        imagehub.TTS_VOICES_DIR = tmp
        try:
            src = os.path.join(tmp, "in.wav")
            _write_wav(src)
            meta = imagehub._save_voice(src, "参考文本", "测试")
            self.assertTrue(imagehub._VOICE_ID_RE.fullmatch(meta["id"]))
            loaded = imagehub._load_voice(meta["id"])
            self.assertEqual(loaded["ref_text"], "参考文本")
            self.assertEqual(len(imagehub._list_voices()), 1)
            item = imagehub.TTSBatchItem(
                id="x", variant="clone", text="克隆", language="Chinese",
                voice_id=meta["id"])
            resolved = imagehub._resolve_batch_items([item])[0]
            self.assertEqual(resolved.ref_audio, loaded["ref_audio"])
        finally:
            imagehub.TTS_VOICES_DIR = old


if __name__ == "__main__":
    unittest.main()
