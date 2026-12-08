"""GPT-SoVITS V5 worker：托管官方 api_v2.py 子进程并代理 /tts。

仓库：/opt/vLLM/GPT-SoVITS（.venv）
配置：tts_multi/workers/tts_infer_v5.yaml（v5dev）
运行：
  /opt/vLLM/GPT-SoVITS/.venv/bin/python -m tts_multi.workers.gpt_sovits_worker \
      --port 5700 --srv-port 5701
"""
import argparse
import ctypes
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave

REPO = "/opt/vLLM/GPT-SoVITS"
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import io

import requests
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field

from tts_multi.common import (gpu_mem, save_voice, load_voice, list_voices,
                              delete_voice, wav_duration)

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "tts_infer_v5.yaml")
OUT_DIR = "/opt/vLLM/tts_out"
os.makedirs(OUT_DIR, exist_ok=True)

app = FastAPI(title="GPT-SoVITS V5 Worker")
_lock = threading.Lock()
_active_count = {"n": 0}
_active_lock = threading.Lock()
SRV_PORT = 5701
_proc = None
_state = {"load_s": 0.0}

_LANG = {"chinese": "zh", "zh": "zh", "中文": "zh",
         "english": "en", "en": "en", "英文": "en",
         "japanese": "ja", "ja": "ja", "日文": "ja",
         "korean": "ko", "ko": "ko", "韩语": "ko",
         "cantonese": "yue", "yue": "yue", "粤语": "yue"}


def _active_inc():
    with _active_lock:
        _active_count["n"] += 1


def _active_dec():
    with _active_lock:
        _active_count["n"] -= 1


def _lang(raw, text=""):
    v = (raw or "").strip().lower().replace("_", "-")
    if v and v != "auto":
        for key in (v, v.split("-", 1)[0]):
            if key in _LANG:
                return _LANG[key]
    if re.search(r"[가-힯]", text):
        return "ko"
    if re.search(r"[぀-ヿ]", text):
        return "ja"
    if re.search(r"[一-鿿]", text):
        return "zh"
    return "en"


def _pdeathsig():
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, signal.SIGTERM, 0, 0, 0)
    except Exception:
        pass


def _loaded():
    if _proc is None or _proc.poll() is not None:
        return False
    try:
        r = requests.get(f"http://127.0.0.1:{SRV_PORT}/docs", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def _stop_proc():
    global _proc
    if _proc is not None and _proc.poll() is None:
        try:
            _proc.terminate()
            _proc.wait(timeout=20)
        except Exception:
            try:
                _proc.kill()
            except Exception:
                pass
    _proc = None


@app.get("/health")
def health():
    return {"ok": True, "model": "gpt-sovits", "loaded": _loaded(),
            "mem": gpu_mem(), "active": _active_count["n"]}


@app.post("/load")
def load():
    global _proc
    with _lock:
        if _loaded():
            return {"ok": True, "already": True, "load_s": _state["load_s"],
                    "mem": gpu_mem(), "active": _active_count["n"]}
        _stop_proc()
        t0 = time.time()
        cmd = [sys.executable, "api_v2.py",
               "-a", "127.0.0.1", "-p", str(SRV_PORT), "-c", CONFIG]
        log = open(f"/tmp/gpt_sovits_{SRV_PORT}.log", "ab")
        _proc = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=log,
                                 preexec_fn=_pdeathsig)
        deadline = time.time() + 900
        while time.time() < deadline:
            if _proc.poll() is not None:
                raise HTTPException(503, "GPT-SoVITS API server 启动失败，查看 /tmp/gpt_sovits_*.log")
            if _loaded():
                _state["load_s"] = round(time.time() - t0, 2)
                return {"ok": True, "load_s": _state["load_s"],
                        "mem": gpu_mem(), "active": _active_count["n"]}
            time.sleep(2)
        _stop_proc()
        raise HTTPException(503, "GPT-SoVITS 加载超时")


@app.post("/unload")
def unload():
    with _lock:
        _stop_proc()
    return {"ok": True, "mem": gpu_mem(), "active": _active_count["n"]}


class SpeakReq(BaseModel):
    text: str = Field(..., max_length=20000)
    language: str = Field("auto", max_length=64)
    speaker: str = Field("", max_length=256)
    voice_id: str = Field("", max_length=128)
    instruct: str = Field("", max_length=2000)   # 暂不支持，保留字段
    emo_audio: str = Field("", max_length=512)
    emo_alpha: float = 1.0
    speed_factor: float = 1.0
    seed: int = -1
    sample_steps: int = 0


def _cleanup(path):
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def _canonical_ref(src_path):
    """把任意上传音频解码成 24k 单声道 WAV（最多 11s），按实际解码结果算时长。
    不信任容器头，避免伪造时长绕过 3~10 秒限制。"""
    fd, out = tempfile.mkstemp(prefix="gsv_ref_", suffix=".wav")
    os.close(fd)
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-loglevel", "error",
             "-protocol_whitelist", "file", "-i", src_path,
             "-t", "11", "-ac", "1", "-ar", "24000", "-f", "wav", out],
            check=True, timeout=60,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with wave.open(out, "rb") as w:
            sr = w.getframerate()
            dur = w.getnframes() / float(sr) if sr else 0.0
        if dur <= 0:
            raise ValueError("empty audio")
        return out, dur
    except Exception:
        _cleanup(out)
        raise HTTPException(400, "无法解析音频文件")


@app.post("/speak")
def speak(req: SpeakReq):
    _active_inc()
    try:
        return _speak_impl(req)
    finally:
        _active_dec()


def _speak_impl(req: SpeakReq):
    if not _loaded():
        raise HTTPException(503, "模型未加载，请先 POST /load")
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(400, "text 不能为空")
    if not req.voice_id:
        raise HTTPException(400, "GPT-SoVITS 需要 voice_id（参考音频）")
    try:
        v = load_voice(req.voice_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    prompt_text = (v.get("ref_text") or "").strip()[:2000]
    if not prompt_text:
        raise HTTPException(400, "GPT-SoVITS 需要参考音频的文字稿（ref_text）")
    text_lang = _lang(req.language, text)
    prompt_lang = _lang("", prompt_text)
    spd = float(req.speed_factor or 1.0)
    if not math.isfinite(spd) or spd <= 0:
        raise HTTPException(400, "speed_factor 必须是大于 0 的有限数")
    spd = max(0.25, min(4.0, spd))
    canon, ref_dur = _canonical_ref(v["ref_wav"])
    try:
        if ref_dur < 3 or ref_dur > 10:
            raise HTTPException(
                400,
                f"GPT-SoVITS 参考音频需 3~10 秒（当前 {ref_dur:.2f}s），请更换音色")
        payload = {
            "text": text, "text_lang": text_lang,
            "ref_audio_path": canon, "prompt_text": prompt_text,
            "prompt_lang": prompt_lang, "media_type": "wav",
            "streaming_mode": False, "speed_factor": spd,
            "seed": int(req.seed if req.seed is not None else -1),
        }
        if req.sample_steps and req.sample_steps > 0:
            payload["sample_steps"] = max(1, min(64, int(req.sample_steps)))
        with _lock:
            t0 = time.time()
            r = requests.post(f"http://127.0.0.1:{SRV_PORT}/tts", json=payload,
                              timeout=1800)
            dt = time.time() - t0
    finally:
        _cleanup(canon)
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text[:400])
    data = r.content
    out = os.path.join(OUT_DIR, "gsv_" + uuid.uuid4().hex + ".wav")
    with open(out, "wb") as f:
        f.write(data)
    try:
        info = sf.info(io.BytesIO(data))
        dur = info.frames / info.samplerate
        sr = info.samplerate
    except Exception:
        dur, sr = wav_duration(out), 48000
    print(f"speak chars={len(text)} lang={text_lang} audio={dur:.2f}s "
          f"wall={dt:.2f}s rtf={dt/dur:.3f}", flush=True)
    return FileResponse(out, media_type="audio/wav",
                        background=BackgroundTask(_cleanup, out),
                        headers={"X-Audio-Seconds": str(round(dur, 3)),
                                 "X-Elapsed": str(round(dt, 3)),
                                 "X-RTF": str(round(dt / dur, 4)) if dur else "0",
                                 "X-Sample-Rate": str(sr)})


@app.post("/voices/clone")
async def clone(file: UploadFile = File(...),
                name: str = Form("", max_length=256),
                ref_text: str = Form("", max_length=2000)):
    if not (ref_text or "").strip():
        raise HTTPException(400, "GPT-SoVITS 需要 ref_text（参考音频完整文字稿）")
    data = await file.read(20 * 1024 * 1024 + 1)
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(400, "音频文件超过 20MB")
    suffix = os.path.splitext(file.filename or "ref.wav")[1].lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
        suffix = ".wav"
    fd, tmp_in = tempfile.mkstemp(prefix="gsv_up_", suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        canon, dur = _canonical_ref(tmp_in)
    finally:
        _cleanup(tmp_in)
    try:
        if dur < 3 or dur > 10:
            raise HTTPException(
                400, f"GPT-SoVITS 参考音频需 3~10 秒（当前 {dur:.2f}s）")
        with open(canon, "rb") as f:
            wav_bytes = f.read()
        meta = save_voice(wav_bytes, name=name, ref_text=ref_text, kind="clone")
    finally:
        _cleanup(canon)
    return {"ok": True, **meta}


@app.post("/voices/design")
def design(req: dict):
    raise HTTPException(501, "GPT-SoVITS 不支持无参考的音色设计；请用参考音频克隆")


@app.get("/voices")
def voices():
    return {"ok": True, "voices": list_voices()}


@app.delete("/voices/{voice_id}")
def voice_delete(voice_id: str):
    if not delete_voice(voice_id):
        raise HTTPException(404, "voice_id 不存在")
    return {"ok": True}


@app.post("/train")
def train(req: dict):
    raise HTTPException(501, "GPT-SoVITS 训练请使用官方 WebUI/脚本")


def main():
    global SRV_PORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5700)
    ap.add_argument("--srv-port", type=int, default=5701)
    args = ap.parse_args()
    SRV_PORT = args.srv_port
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
