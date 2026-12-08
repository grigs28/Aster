"""Fish Audio S2 Pro worker：托管官方 tools.api_server 子进程并代理请求。

仓库：/opt/vLLM/fish-speech（.venv 环境）
权重：/opt/models/fishaudio/s2-pro
运行：
  /opt/vLLM/fish-speech/.venv/bin/python -m tts_multi.workers.fish_s2_worker \
      --port 5690 --srv-port 5691
"""
import argparse
import ctypes
import os
import signal
import subprocess
import sys
import threading
import time
import uuid

REPO = "/opt/vLLM/fish-speech"
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import io

import ormsgpack
import requests
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse, Response
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field

from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest
from tts_multi.common import (gpu_mem, save_voice, load_voice, list_voices,
                              delete_voice, wav_duration)

MODEL_DIR = os.environ.get("FISH_S2_MODEL", "/opt/models/fishaudio/s2-pro")
OUT_DIR = "/opt/vLLM/tts_out"
os.makedirs(OUT_DIR, exist_ok=True)

app = FastAPI(title="Fish Audio S2 Pro Worker")
_lock = threading.Lock()
_active_count = {"n": 0}
_active_lock = threading.Lock()
SRV_PORT = 0
_proc = None
_state = {"load_s": 0.0}


def _active_inc():
    with _active_lock:
        _active_count["n"] += 1


def _active_dec():
    with _active_lock:
        _active_count["n"] -= 1


def _loaded():
    if _proc is None or _proc.poll() is not None:
        return False
    try:
        r = requests.get(f"http://127.0.0.1:{SRV_PORT}/v1/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def _pdeathsig():
    """父进程死时给子进程发 SIGTERM，避免网关硬卸载后遗留 API server。"""
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, signal.SIGTERM, 0, 0, 0)   # PR_SET_PDEATHSIG
    except Exception:
        pass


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
    return {"ok": True, "model": "fish-s2-pro", "loaded": _loaded(),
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
        cmd = [
            sys.executable, "-m", "tools.api_server",
            "--llama-checkpoint-path", MODEL_DIR,
            "--decoder-checkpoint-path", os.path.join(MODEL_DIR, "codec.pth"),
            "--listen", f"127.0.0.1:{SRV_PORT}",
            "--workers", "1",
            "--device", "cuda",
        ]
        log = open(f"/tmp/fish_s2_{SRV_PORT}.log", "ab")
        _proc = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=log,
                                 preexec_fn=_pdeathsig)
        deadline = time.time() + 900
        while time.time() < deadline:
            if _proc.poll() is not None:
                raise HTTPException(503, "S2-Pro API server 启动失败，查看 /tmp/fish_s2_*.log")
            try:
                r = requests.get(f"http://127.0.0.1:{SRV_PORT}/v1/health", timeout=3)
                if r.status_code == 200:
                    _state["load_s"] = round(time.time() - t0, 2)
                    return {"ok": True, "load_s": _state["load_s"],
                            "mem": gpu_mem(), "active": _active_count["n"]}
            except Exception:
                pass
            time.sleep(2)
        _stop_proc()
        raise HTTPException(503, "S2-Pro 加载超时")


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
    instruct: str = Field("", max_length=2000)
    emo_audio: str = Field("", max_length=512)
    emo_alpha: float = 1.0
    seed: int = 0
    chunk_length: int = 200
    max_new_tokens: int = 0


def _cleanup(path):
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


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
    ins = (req.instruct or "").strip()
    if ins and not text.lstrip().startswith("["):
        text = f"[{ins}] {text}"        # 行内 tag：instruct 作为开头标签
    refs = []
    if req.voice_id:
        try:
            v = load_voice(req.voice_id)
        except ValueError as e:
            raise HTTPException(400, str(e))
        ref_text = (v.get("ref_text") or "").strip()
        if not ref_text:
            raise HTTPException(400, "S2-Pro 克隆需要参考音频的文字稿（ref_text）")
        with open(v["ref_wav"], "rb") as f:
            refs.append(ServeReferenceAudio(audio=f.read(), text=ref_text))
    else:
        raise HTTPException(400, "S2-Pro 需要 voice_id（参考音频克隆）")
    kwargs = dict(text=text, references=refs, format="wav", streaming=False,
                  use_memory_cache="on", chunk_length=max(100, min(1000, int(req.chunk_length))))
    if req.seed:
        kwargs["seed"] = int(req.seed)
    if req.max_new_tokens and req.max_new_tokens > 0:
        # 官方 API server 上限 1500；防止请求方无限放大解码预算
        kwargs["max_new_tokens"] = max(1, min(1500, int(req.max_new_tokens)))
    body = ormsgpack.packb(ServeTTSRequest(**kwargs).model_dump(exclude_none=True))
    with _lock:
        t0 = time.time()
        r = requests.post(f"http://127.0.0.1:{SRV_PORT}/v1/tts?format=msgpack",
                          data=body,
                          headers={"Content-Type": "application/msgpack"},
                          timeout=1800)
        dt = time.time() - t0
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text[:400])
    data = r.content
    out = os.path.join(OUT_DIR, "fish_" + uuid.uuid4().hex + ".wav")
    with open(out, "wb") as f:
        f.write(data)
    try:
        info = sf.info(io.BytesIO(data))
        dur = info.frames / info.samplerate
        sr = info.samplerate
    except Exception:
        dur, sr = wav_duration(out), 44100
    print(f"speak chars={len(text)} audio={dur:.2f}s wall={dt:.2f}s "
          f"rtf={dt/dur:.3f}", flush=True)
    return FileResponse(out, media_type="audio/wav",
                        background=BackgroundTask(_cleanup, out),
                        headers={"X-Audio-Seconds": str(round(dur, 3)),
                                 "X-Elapsed": str(round(dt, 3)),
                                 "X-RTF": str(round(dt / dur, 4)) if dur else "0",
                                 "X-Sample-Rate": str(sr)})


@app.post("/voices/clone")
async def clone(file: UploadFile = File(...), name: str = Form(""),
                ref_text: str = Form("")):
    if not (ref_text or "").strip():
        raise HTTPException(400, "S2-Pro 克隆需要 ref_text（参考音频完整文字稿）")
    data = await file.read()
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(400, "音频文件超过 20MB")
    try:
        info = sf.info(io.BytesIO(data))
        if info.frames <= 0 or info.samplerate <= 0:
            raise ValueError
        if info.frames / info.samplerate > 60:
            raise HTTPException(400, "参考音频不能超过 60 秒")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "无法解析音频文件")
    meta = save_voice(data, name=name, ref_text=ref_text, kind="clone")
    return {"ok": True, **meta}


@app.post("/voices/design")
def design(req: dict):
    raise HTTPException(501, "S2-Pro 不支持无参考的音色设计；请用参考音频克隆")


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
    raise HTTPException(501, "S2-Pro 微调不在当前 worker 内")


def main():
    global SRV_PORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5690)
    ap.add_argument("--srv-port", type=int, default=5691)
    args = ap.parse_args()
    SRV_PORT = args.srv_port
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
