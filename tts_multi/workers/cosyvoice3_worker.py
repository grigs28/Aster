"""CosyVoice3 worker：独立进程 + conda cosyvoice 环境。

运行：
  /opt/conda3/envs/cosyvoice/bin/python -m tts_multi.workers.cosyvoice3_worker --port 5580
"""
import argparse
import io
import os
import sys
import threading
import time

sys.path.append("/opt/vLLM/cosyvoice-test/CosyVoice")
sys.path.append("/opt/vLLM/cosyvoice-test/CosyVoice/third_party/Matcha-TTS")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import io

import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import Response
from pydantic import BaseModel

from tts_multi.common import (gpu_mem, save_voice, load_voice, list_voices,
                              delete_voice, wav_bytes)

MODEL_DIR = os.environ.get("COSYVOICE3_MODEL",
                           "/opt/models/FunAudioLLM/Fun-CosyVoice3-0.5B")
DEFAULT_REF = "/opt/vLLM/cosyvoice-test/CosyVoice/asset/zero_shot_prompt.wav"
DEFAULT_PROMPT_TEXT = "You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。"

app = FastAPI(title="CosyVoice3 Worker")
_lock = threading.Lock()
_active_count = {"n": 0}
_active_lock = threading.Lock()


def _active_inc():
    with _active_lock:
        _active_count["n"] += 1


def _active_dec():
    with _active_lock:
        _active_count["n"] -= 1
_state = {"model": None, "load_s": 0.0, "loaded_at": 0.0}


class SpeakReq(BaseModel):
    text: str
    language: str = "auto"
    speaker: str = ""
    voice_id: str = ""
    instruct: str = ""
    speed: float = 1.0


def _get_model():
    if _state["model"] is None:
        raise HTTPException(503, "模型未加载，请先 POST /load")
    return _state["model"]


def _validate_audio(data):
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(400, "音频文件超过 20MB")
    try:
        info = sf.info(io.BytesIO(data))
    except Exception:
        raise HTTPException(400, "无法解析音频文件")
    if info.frames <= 0 or info.samplerate <= 0:
        raise HTTPException(400, "无效音频文件")
    if info.frames / info.samplerate > 60:
        raise HTTPException(400, "参考音频不能超过 60 秒")


def _synth(m, text, ref_wav, prompt_text, instruct, speed):
    import torch
    chunks = []
    if instruct:
        # CosyVoice3 的 instruct2 需要完整的 assistant 提示格式；
        # 设计接口已包装过（含 <|endofprompt|>），/speak 传原始指令时这里补包装。
        if "<|endofprompt|>" not in instruct:
            instruct = "You are a helpful assistant. " + instruct + "<|endofprompt|>"
        gen = m.inference_instruct2(text, instruct, ref_wav,
                                    stream=False, speed=speed)
    else:
        gen = m.inference_zero_shot(text, prompt_text, ref_wav,
                                    stream=False, speed=speed)
    for j in gen:
        chunks.append(j["tts_speech"])
    if not chunks:
        raise HTTPException(500, "合成没有输出")
    wav = torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]
    return wav, m.sample_rate


@app.get("/health")
def health():
    return {"ok": True, "model": "cosyvoice3", "loaded": _state["model"] is not None,
            "mem": gpu_mem(), "active": _active_count["n"]}


@app.post("/load")
def load():
    with _lock:
        if _state["model"] is not None:
            return {"ok": True, "already": True, "load_s": _state["load_s"],
                    "mem": gpu_mem(), "active": _active_count["n"]}
        t0 = time.time()
        from cosyvoice.cli.cosyvoice import AutoModel
        _state["model"] = AutoModel(model_dir=MODEL_DIR)
        _state["load_s"] = round(time.time() - t0, 2)
        _state["loaded_at"] = time.time()
    return {"ok": True, "load_s": _state["load_s"], "mem": gpu_mem(),
            "sample_rate": _state["model"].sample_rate}


@app.post("/unload")
def unload():
    with _lock:
        _state["model"] = None
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    return {"ok": True, "mem": gpu_mem(), "active": _active_count["n"]}


@app.post("/speak")
def speak(req: SpeakReq):
    _active_inc()
    try:
        return _speak_impl(req)
    finally:
        _active_dec()


def _speak_impl(req: SpeakReq):
    m = _get_model()
    ref_wav, prompt_text = DEFAULT_REF, DEFAULT_PROMPT_TEXT
    if req.voice_id:
        try:
            v = load_voice(req.voice_id)
        except ValueError as e:
            raise HTTPException(400, str(e))
        ref_wav = v["ref_wav"]
        prompt_text = "You are a helpful assistant.<|endofprompt|>" + (v.get("ref_text") or "")
    with _lock:
        t0 = time.time()
        wav, sr = _synth(m, req.text, ref_wav, prompt_text, req.instruct, req.speed)
        dt = time.time() - t0
        data = wav_bytes(wav, sr)
        dur = wav.shape[1] / sr
    print(f"speak chars={len(req.text)} audio={dur:.2f}s wall={dt:.2f}s "
          f"rtf={dt/dur:.3f}", flush=True)
    return Response(content=data, media_type="audio/wav",
                    headers={"X-Audio-Seconds": str(round(dur, 3)),
                             "X-Elapsed": str(round(dt, 3)),
                             "X-RTF": str(round(dt / dur, 4)) if dur else "0",
                             "X-Sample-Rate": str(sr)})


@app.post("/voices/clone")
async def clone(file: UploadFile = File(...), name: str = Form(""),
                ref_text: str = Form("")):
    data = await file.read()
    _validate_audio(data)
    meta = save_voice(data, name=name, ref_text=ref_text, kind="clone")
    return {"ok": True, **meta}


@app.post("/voices/design")
def design(req: dict):
    _active_inc()
    try:
        return _design_impl(req)
    finally:
        _active_dec()


def _design_impl(req: dict):
    m = _get_model()
    description = (req.get("description") or "").strip()
    text = (req.get("text") or "你好，这是根据文字描述生成的声音。").strip()
    name = (req.get("name") or "").strip()
    if not description:
        raise HTTPException(400, "description 必填")
    instruct = "You are a helpful assistant. " + description + "<|endofprompt|>"
    with _lock:
        t0 = time.time()
        wav, sr = _synth(m, text, DEFAULT_REF, DEFAULT_PROMPT_TEXT, instruct, 1.0)
        data = wav_bytes(wav, sr)
        dur = wav.shape[1] / sr
    meta = save_voice(data, name=name or "designed", ref_text=text,
                      description=description, kind="design",
                      duration=round(dur, 2))
    return {"ok": True, **meta, "elapsed": round(time.time() - t0, 2),
            "sample_seconds": round(dur, 2)}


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
    raise HTTPException(
        501, "CosyVoice3 微调请使用官方 examples/libritts 脚本，"
             "当前 worker 未启用训练接口")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5580)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
