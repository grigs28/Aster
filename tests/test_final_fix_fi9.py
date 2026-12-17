"""Task 11 FI9：/api/tts/batch clone ref_audio 绝对路径按音色 owner 校验。"""
import json
import os
import tempfile

import pytest

import app as imagehub


@pytest.fixture
def voices_env(monkeypatch):
    tmp = tempfile.TemporaryDirectory(prefix="fi9-voices-")
    old = imagehub.TTS_VOICES_DIR
    monkeypatch.setattr(imagehub, "TTS_VOICES_DIR", tmp.name)
    yield tmp.name
    imagehub.TTS_VOICES_DIR = old
    tmp.cleanup()


def _make_voice(root, vid, owner, public=False):
    wav = os.path.join(root, vid + ".wav")
    meta = {"id": vid, "name": vid, "ref_text": "t", "file": vid + ".wav",
            "duration": 1.0, "created": 1.0, "x_vector_only_mode": False,
            "description": "", "owner": owner}
    if public:
        meta["public"] = True
        meta["visibility"] = "public"
    with open(wav, "wb") as f:
        f.write(b"RIFF")
    with open(os.path.join(root, vid + ".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return wav


def _item(ref_audio):
    return imagehub.TTSBatchItem(
        id="i1", variant="clone", text="hi", language="Chinese",
        ref_audio=ref_audio, ref_text="t")


def test_batch_clone_ref_audio_enforces_voice_owner_visibility(voices_env):
    root = voices_env
    priv = _make_voice(root, "v_aaaaaaaaaaaaaaaa", "user:2")
    pub = _make_voice(root, "v_bbbbbbbbbbbbbbbb", "user:2", public=True)
    own = _make_voice(root, "v_cccccccccccccccc", "user:1")
    # 普通用户 user:1 不得借绝对路径使用他人私有音色
    with pytest.raises(imagehub.HTTPException) as ei:
        imagehub._resolve_batch_items(
            [_item(priv)], viewer_owner="user:1", is_admin=False)
    assert ei.value.status_code == 404
    # 公开音色、自己的音色允许
    out = imagehub._resolve_batch_items(
        [_item(pub), _item(own)], viewer_owner="user:1", is_admin=False)
    assert len(out) == 2
    # 管理员可使用
    out = imagehub._resolve_batch_items(
        [_item(priv)], viewer_owner="user:9", is_admin=True)
    assert len(out) == 1
    # 音色库内缺少 meta 的文件普通用户 fail-closed
    orphan = os.path.join(root, "v_dddddddddddddddd.wav")
    with open(orphan, "wb") as f:
        f.write(b"RIFF")
    with pytest.raises(imagehub.HTTPException):
        imagehub._resolve_batch_items(
            [_item(orphan)], viewer_owner="user:1", is_admin=False)
