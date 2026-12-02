"""公共工具：音色库、音频时长、显存查询。"""
import json
import os
import subprocess
import time
import uuid
import wave

VOICES_DIR = os.environ.get("TTS_VOICES_DIR", "/opt/vLLM/imagehub/tts_voices")
if not os.path.isdir(VOICES_DIR):
    try:
        os.makedirs(VOICES_DIR, exist_ok=True)
    except PermissionError:
        VOICES_DIR = "/tmp/tts_voices"
        os.makedirs(VOICES_DIR, exist_ok=True)


def wav_bytes(wav, sr):
    """把 tensor 波形编码为 wav 字节（写临时文件，兼容新版 torchaudio）。"""
    import tempfile
    import torchaudio
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        torchaudio.save(path, wav, sr)
        with open(path, "rb") as f:
            return f.read()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def gpu_mem(idx=0):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(idx), "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"], text=True)
        return int(out.strip())
    except Exception:
        return -1


def wav_duration(path):
    try:
        with wave.open(path, "rb") as w:
            return round(w.getnframes() / float(w.getframerate()), 3)
    except Exception:
        return 0.0


def voice_dir(voice_id):
    return os.path.join(VOICES_DIR, voice_id)


def save_voice(wav_bytes, name="", ref_text="", description="", kind="clone", duration=None):
    voice_id = "v_" + uuid.uuid4().hex[:16]
    d = voice_dir(voice_id)
    os.makedirs(d, exist_ok=True)
    wav_path = os.path.join(d, "ref.wav")
    with open(wav_path, "wb") as f:
        f.write(wav_bytes)
    meta = {
        "id": voice_id,
        "name": name or voice_id,
        "ref_text": ref_text,
        "description": description,
        "kind": kind,
        "duration": duration if duration is not None else wav_duration(wav_path),
        "created": time.time(),
    }
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def load_voice(voice_id):
    d = voice_dir(voice_id)
    meta_path = os.path.join(d, "meta.json")
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(voice_id)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    meta["ref_wav"] = os.path.join(d, "ref.wav")
    return meta


def list_voices():
    out = []
    if not os.path.isdir(VOICES_DIR):
        return out
    for name in sorted(os.listdir(VOICES_DIR)):
        try:
            out.append(load_voice(name))
        except Exception:
            pass
    return out


def delete_voice(voice_id):
    import shutil
    d = voice_dir(voice_id)
    if not os.path.isdir(d):
        return False
    shutil.rmtree(d)
    return True
