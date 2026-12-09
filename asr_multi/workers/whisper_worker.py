"""Whisper large-v3-turbo worker（transformers pipeline）。

运行：
  ASR_MODEL_DIR=/opt/models/openai/whisper-large-v3-turbo \
  /opt/vLLM/asr/.venv/bin/python -m asr_multi.workers.whisper_worker --port 5780
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

from tts_multi.common import gpu_mem, wav_duration

MODEL_DIR = os.environ.get("ASR_MODEL_DIR",
                           "/opt/models/openai/whisper-large-v3-turbo")
MODEL_NAME = os.environ.get("ASR_MODEL_NAME", "whisper-large-v3-turbo")
MAX_UPLOAD = 200 * 1024 * 1024
MAX_AUDIO_SECONDS = 1200
_DEMUX = {".wav": "wav", ".mp3": "mp3", ".flac": "flac",
          ".ogg": "ogg", ".opus": "ogg", ".m4a": "mov",
          ".aac": "aac", ".webm": "matroska"}

app = FastAPI(title="Whisper Worker")
_lock = threading.Lock()
_active_count = {"n": 0}
_active_lock = threading.Lock()
_state = {"pipe": None, "load_s": 0.0}

_LANG = {"zh": "zh", "chinese": "zh", "中文": "zh",
         "yue": "yue", "粤语": "yue", "en": "en", "english": "en",
         "ja": "ja", "japanese": "ja", "ko": "ko", "korean": "ko",
         "fr": "fr", "de": "de", "es": "es", "it": "it", "pt": "pt",
         "ru": "ru", "ar": "ar", "th": "th", "vi": "vi"}


def _active_inc():
    with _active_lock:
        _active_count["n"] += 1


def _active_dec():
    with _active_lock:
        _active_count["n"] -= 1


def _loaded():
    return _state["pipe"] is not None


def _cleanup(path):
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def _canonical_audio(src_path):
    ext = os.path.splitext(src_path)[1].lower()
    demux = _DEMUX.get(ext)
    if not demux:
        raise HTTPException(400, "不支持的音频格式（仅 wav/mp3/flac/ogg/opus/m4a/aac/webm）")
    fd, out = tempfile.mkstemp(prefix="asr_", suffix=".wav")
    os.close(fd)
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-loglevel", "error",
             "-protocol_whitelist", "file", "-f", demux,
             "-i", src_path,
             "-t", str(MAX_AUDIO_SECONDS + 1), "-ac", "1", "-ar", "16000",
             "-f", "wav", out],
            check=True, timeout=120,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        dur = wav_duration(out)
        if dur <= 0:
            raise ValueError("empty audio")
        if dur > MAX_AUDIO_SECONDS:
            raise HTTPException(400, f"音频不能超过 {MAX_AUDIO_SECONDS} 秒")
        return out, dur
    except HTTPException:
        _cleanup(out)
        raise
    except Exception:
        _cleanup(out)
        raise HTTPException(400, "无法解析音频文件")


def _lang(raw):
    v = (raw or "").strip().lower().replace("_", "-")
    if not v or v == "auto":
        return None
    for k in (v, v.split("-", 1)[0]):
        if k in _LANG:
            return _LANG[k]
    return v.split("-", 1)[0]


@app.get("/health")
def health():
    return {"ok": True, "model": MODEL_NAME, "loaded": _loaded(),
            "mem": gpu_mem(), "active": _active_count["n"]}


@app.post("/load")
def load():
    with _lock:
        if _loaded():
            return {"ok": True, "already": True, "load_s": _state["load_s"],
                    "mem": gpu_mem(), "active": _active_count["n"]}
        t0 = time.time()
        proc = AutoProcessor.from_pretrained(MODEL_DIR)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            MODEL_DIR, dtype=torch.bfloat16, low_cpu_mem_usage=True,
            use_safetensors=True).to("cuda:0")
        _state["pipe"] = pipeline(
            "automatic-speech-recognition", model=model,
            tokenizer=proc.tokenizer, feature_extractor=proc.feature_extractor,
            dtype=torch.bfloat16, device=0)
        _state["load_s"] = round(time.time() - t0, 2)
    return {"ok": True, "load_s": _state["load_s"], "mem": gpu_mem(),
            "active": _active_count["n"]}


@app.post("/unload")
def unload():
    with _lock:
        if _active_count["n"] > 0:
            raise HTTPException(409, "有在途请求，稍后再卸载")
        _state["pipe"] = None
        # 模型常带引用环，只置 None 不会立即释放；gc 后再 empty_cache
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    return {"ok": True, "mem": gpu_mem(), "active": _active_count["n"]}


@app.post("/transcribe")
def transcribe(file: UploadFile = File(...),
               language: str = Form("auto"),
               prompt: str = Form(""),
               response_format: str = Form("json")):
    _active_inc()
    try:
        return _transcribe_impl(file, language, prompt, response_format)
    finally:
        _active_dec()


def _transcribe_impl(file, language, prompt, response_format):
    if not _loaded():
        raise HTTPException(503, "模型未加载，请先 POST /load")
    if response_format not in ("json", "text"):
        raise HTTPException(400, "response_format 仅支持 json / text")
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(400, "音频文件超过 200MB")
    suffix = os.path.splitext(file.filename or "audio.wav")[1].lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
        suffix = ".wav"
    fd, tmp_in = tempfile.mkstemp(prefix="asr_up_", suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        wav, dur = _canonical_audio(tmp_in)
    finally:
        _cleanup(tmp_in)
    try:
        gen = {}
        lang = _lang(language)
        if lang:
            gen["language"] = lang
        if (prompt or "").strip():
            gen["initial_prompt"] = prompt.strip()[:1000]
        with _lock:
            t0 = time.time()
            r = _state["pipe"](wav, generate_kwargs=gen,
                               return_timestamps=False)
            dt = time.time() - t0
        text = (r.get("text") or "").strip()
        print(f"transcribe audio={dur:.2f}s wall={dt:.2f}s "
              f"rtf={dt/dur:.3f} lang={lang or 'auto'}", flush=True)
        if response_format == "text":
            return PlainTextResponse(text)
        return {"text": text, "language": lang or "",
                "duration": round(dur, 3),
                "elapsed": round(dt, 3),
                "rtf": round(dt / dur, 4) if dur else 0}
    finally:
        _cleanup(wav)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5780)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
