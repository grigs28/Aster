"""MOSS-VoiceGenerator worker：文字描述生成音色（设计层）。

运行：
  /opt/conda3/envs/moss-tts/bin/python -m tts_multi.workers.moss_voicegen_worker --port 5730
"""
import argparse
import io
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import Response
from pydantic import BaseModel

from tts_multi.common import (gpu_mem, save_voice, load_voice, list_voices,
                              delete_voice, wav_bytes)

MODEL_DIR = os.environ.get(
    "MOSS_VG_MODEL", "/opt/models/OpenMOSS/MOSS-VoiceGenerator")

app = FastAPI(title="MOSS-VoiceGenerator Worker")
_lock = threading.Lock()
_active_count = {"n": 0}
_active_lock = threading.Lock()


def _active_inc():
    with _active_lock:
        _active_count["n"] += 1


def _active_dec():
    with _active_lock:
        _active_count["n"] -= 1
_state = {"processor": None, "model": None, "load_s": 0.0}


class SpeakReq(BaseModel):
    text: str
    language: str = "auto"
    speaker: str = ""
    voice_id: str = ""
    instruct: str = ""


def _get_pair():
    if _state["model"] is None:
        raise HTTPException(503, "模型未加载，请先 POST /load")
    return _state["processor"], _state["model"]


def _validate_audio(data):
    import io as _io
    import soundfile as sf
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(400, "音频文件超过 20MB")
    try:
        info = sf.info(_io.BytesIO(data))
    except Exception:
        raise HTTPException(400, "无法解析音频文件")
    if info.frames <= 0 or info.samplerate <= 0:
        raise HTTPException(400, "无效音频文件")


@app.get("/health")
def health():
    return {"ok": True, "model": "moss-vg",
            "loaded": _state["model"] is not None, "mem": gpu_mem(), "active": _active_count["n"]}


@app.post("/load")
def load():
    with _lock:
        if _state["model"] is not None:
            return {"ok": True, "already": True, "load_s": _state["load_s"],
                    "mem": gpu_mem(), "active": _active_count["n"]}
        t0 = time.time()
        import torch
        from transformers import AutoModel, AutoProcessor
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
        if hasattr(processor, "audio_tokenizer"):
            processor.audio_tokenizer = processor.audio_tokenizer.to("cuda:0")
        dtype = torch.bfloat16
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        model = AutoModel.from_pretrained(
            MODEL_DIR, trust_remote_code=True, dtype=dtype).to("cuda:0")
        model.eval()
        _state["processor"] = processor
        _state["model"] = model
        _state["load_s"] = round(time.time() - t0, 2)
    return {"ok": True, "load_s": _state["load_s"], "mem": gpu_mem(),
            "sample_rate": _state["processor"].model_config.sampling_rate}


@app.post("/unload")
def unload():
    with _lock:
        _state["processor"] = None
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
    processor, model = _get_pair()
    import torch
    instruction = (req.instruct or "").strip()
    if req.voice_id:
        v = load_voice(req.voice_id)
        instruction = instruction or (v.get("description") or "")
    if not instruction:
        raise HTTPException(400, "moss-vg 需要 instruct（音色描述）")
    msg = processor.build_user_message(text=req.text, instruction=instruction)
    batch = processor([msg], mode="generation")
    input_ids = batch["input_ids"].to("cuda:0")
    attention_mask = batch["attention_mask"].to("cuda:0")
    with _lock:
        t0 = time.time()
        with torch.no_grad():
            outputs = model.generate(input_ids=input_ids,
                                     attention_mask=attention_mask,
                                     max_new_tokens=4096)
        dt = time.time() - t0
        sr = processor.model_config.sampling_rate
        chunks = []
        for message in processor.decode(outputs):
            audio = message.audio_codes_list[0]
            if audio.ndim == 1:
                audio = audio.unsqueeze(0)
            chunks.append(audio)
        if not chunks:
            raise HTTPException(500, "合成没有输出")
        wav = torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]
        data = wav_bytes(wav.detach().cpu().float(), sr)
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
    processor, model = _get_pair()
    description = (req.get("description") or "").strip()
    text = (req.get("text") or "你好，这是根据文字描述生成的声音。").strip()
    name = (req.get("name") or "").strip()
    if not description:
        raise HTTPException(400, "description 必填")
    import torch
    msg = processor.build_user_message(text=text, instruction=description)
    batch = processor([msg], mode="generation")
    input_ids = batch["input_ids"].to("cuda:0")
    attention_mask = batch["attention_mask"].to("cuda:0")
    with _lock:
        t0 = time.time()
        with torch.no_grad():
            outputs = model.generate(input_ids=input_ids,
                                     attention_mask=attention_mask,
                                     max_new_tokens=4096)
        sr = processor.model_config.sampling_rate
        chunks = []
        for message in processor.decode(outputs):
            audio = message.audio_codes_list[0]
            if audio.ndim == 1:
                audio = audio.unsqueeze(0)
            chunks.append(audio)
        if not chunks:
            raise HTTPException(500, "合成没有输出")
        wav = torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]
        data = wav_bytes(wav.detach().cpu().float(), sr)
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
    raise HTTPException(501, "MOSS-VoiceGenerator 训练请参考官方 finetuning")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5730)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
