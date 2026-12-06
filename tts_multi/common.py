"""公共工具：音色库、音频时长、显存查询。"""
import json
import os
import re
import subprocess
import time
import uuid
import wave

VOICES_DIR = os.environ.get("TTS_VOICES_DIR", "/opt/vLLM/imagehub/tts_voices")
os.makedirs(VOICES_DIR, mode=0o700, exist_ok=True)

VOICE_ID_RE = re.compile(r"^v_[a-f0-9]{16}$")
MAX_CLONE_BYTES = 20 * 1024 * 1024


def _proc_starttime(pid):
    """读取 /proc/<pid>/stat 的 starttime（第 22 字段），用于回退 os.kill 时防 PID 复用。"""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            data = f.read()
        tail = data[data.rindex(b")") + 2:].split()
        return tail[19].decode("ascii", "ignore")
    except Exception:
        return None


LANGS = {"zh": "Chinese", "en": "English", "ja": "Japanese", "ko": "Korean",
         "fr": "French", "de": "German", "es": "Spanish", "it": "Italian",
         "ru": "Russian", "pt": "Portuguese", "yue": "Cantonese",
         "th": "Thai", "vi": "Vietnamese", "ar": "Arabic"}


_LANG_ALIASES = {
    "mandarin": "Chinese", "cantonese": "Cantonese",
    "中文": "Chinese", "汉语": "Chinese", "普通话": "Chinese",
    "英语": "English", "英文": "English", "粤语": "Cantonese",
    "日语": "Japanese", "日文": "Japanese", "韩语": "Korean",
}


def clean_language(raw):
    """语言字段白名单化：去控制字符；接受语言代码及其 BCP-47 变体
    （zh-CN / zh_CN）、映射后的英文名与常见别名；其余抛 ValueError。"""
    v = re.sub(r"[\x00-\x1f\x7f]", "", raw or "").strip()[:64]
    if not v or v.lower() == "auto":
        return None
    key = v.lower().replace("_", "-")
    if key in LANGS:
        return LANGS[key]
    base = key.split("-", 1)[0]
    if base in LANGS:
        return LANGS[base]
    if v in set(LANGS.values()):
        return v
    value_map = {x.lower(): x for x in LANGS.values()}   # english -> English
    if key in value_map:
        return value_map[key]
    if base in value_map:
        return value_map[base]
    if key in _LANG_ALIASES:
        return _LANG_ALIASES[key]
    if v in _LANG_ALIASES:
        return _LANG_ALIASES[v]
    raise ValueError("unsupported language")


def safe_kill(pid, sig, expect_argv0=None, expect_substr=None, expect_uid=None,
              pidfd=None):
    """向进程发信号：优先 pidfd（先打开再校验，PID 不会被复用），本机 Python
    无 pidfd_open 时回退 os.kill（发前复验 cmdline/uid，明确存在极小 PID 复用窗口）。
    返回是否已发送。"""
    import signal as _signal
    if not pid or pid <= 0 or pid == os.getpid():
        return False
    fd = pidfd
    own_fd = False
    st_before = None
    if fd is None:
        try:
            fd = os.pidfd_open(pid)      # 先打开：之后 /proc/<pid> 一定指同一进程
            own_fd = True
        except (AttributeError, OSError):
            fd = None
            st_before = _proc_starttime(pid)   # 无 pidfd：记录 starttime 防复用
    try:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = [x.decode("utf-8", "ignore") for x in f.read().split(b"\0") if x]
        except Exception:
            return False
        joined = " ".join(argv)
        if expect_argv0 and (not argv or os.path.basename(argv[0]) != expect_argv0):
            return False
        if expect_substr and expect_substr not in joined:
            return False
        if expect_uid is not None:
            try:
                if os.stat(f"/proc/{pid}").st_uid != expect_uid:
                    return False
            except OSError:
                return False
        try:
            if fd is not None:
                _signal.pidfd_send_signal(fd, sig)
            else:
                if st_before is None or _proc_starttime(pid) != st_before:
                    return False         # 校验后进程已变化，放弃
                os.kill(pid, sig)
            return True
        except OSError:
            return False
    finally:
        if own_fd and fd is not None:
            try:
                os.close(fd)
            except Exception:
                pass


def check_voice_id(voice_id):
    """严格校验 voice_id 并返回安全的绝对目录（防路径遍历）。"""
    if not isinstance(voice_id, str) or not VOICE_ID_RE.match(voice_id):
        raise ValueError("invalid voice_id")
    base = os.path.realpath(VOICES_DIR)
    d = os.path.realpath(os.path.join(base, voice_id))
    if os.path.commonpath([base, d]) != base or d == base:
        raise ValueError("invalid voice_id")
    return d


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
    return check_voice_id(voice_id)


def save_voice(wav_bytes, name="", ref_text="", description="", kind="clone", duration=None):
    if len(wav_bytes) > MAX_CLONE_BYTES:
        raise ValueError("音频文件超过 20MB")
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
