"""Breeze TTS 2 worker：独立进程 + qwen-tts 环境。

仓库：/opt/vLLM/breeze-tts（官方 PyTorch 推理）
权重：/opt/models/BreezeBlue/Breeze-TTS-2
运行：
  /opt/conda3/envs/qwen-tts/bin/python -m tts_multi.workers.breeze_worker --port 5680
"""
import argparse
import gc
import os
import sys
import threading
import time
import uuid

sys.path.insert(0, "/opt/vLLM/breeze-tts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import io
from pathlib import Path

import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel

from tts_multi.common import (gpu_mem, save_voice, load_voice, list_voices,
                              delete_voice, wav_duration)

MODEL_DIR = os.environ.get("BREEZE_MODEL", "/opt/models/BreezeBlue/Breeze-TTS-2")
OUT_DIR = "/opt/vLLM/tts_out"
os.makedirs(OUT_DIR, exist_ok=True)

app = FastAPI(title="Breeze TTS 2 Worker")
_lock = threading.Lock()
_active_count = {"n": 0}
_active_lock = threading.Lock()


def _active_inc():
    with _active_lock:
        _active_count["n"] += 1


def _active_dec():
    with _active_lock:
        _active_count["n"] -= 1


_state = {"runtime": None, "tokenizer": None, "model": None,
          "audio_tokenizer": None, "load_s": 0.0}


class SpeakReq(BaseModel):
    text: str
    language: str = "auto"
    speaker: str = ""
    voice_id: str = ""
    instruct: str = ""
    emo_audio: str = ""
    emo_alpha: float = 1.0
    cfg_scale: float = 0.0      # <=0: 克隆 1.0 / 带 instruct 时 4.0
    seed: int = 42


def _cleanup(path):
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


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


def _loaded():
    return _state["runtime"] is not None


@app.get("/health")
def health():
    return {"ok": True, "model": "breeze-tts", "loaded": _loaded(),
            "mem": gpu_mem(), "active": _active_count["n"]}


@app.post("/load")
def load():
    from breeze_infer.runtime import (load_runtime, set_all_seeds,
                                      update_generation_config_for_breeze)
    from models.fast_streaming import (FastBreezeStreamingRuntime,
                                       FastStreamingConfig)
    with _lock:
        if _loaded():
            return {"ok": True, "already": True, "load_s": _state["load_s"],
                    "mem": gpu_mem(), "active": _active_count["n"]}
        t0 = time.time()
        tokenizer, model, audio_tokenizer = load_runtime(
            Path(MODEL_DIR), device="cuda:0", attn_implementation="eager")
        update_generation_config_for_breeze(model)
        config = FastStreamingConfig(
            max_new_tokens=1500, max_seq_len=2048, fast_all=False,
            fast_text_encoder=False, fast_backbone_prefill=False,
            fast_backbone_decode=False, fast_depth_decoder=False,
            fast_codec=False, repetition_penalty=1.1)
        runtime = FastBreezeStreamingRuntime(
            model, audio_tokenizer, config, tokenizer=tokenizer)
        _state.update(runtime=runtime, tokenizer=tokenizer, model=model,
                      audio_tokenizer=audio_tokenizer,
                      load_s=round(time.time() - t0, 2))
    return {"ok": True, "load_s": _state["load_s"], "mem": gpu_mem(),
            "active": _active_count["n"]}


@app.post("/unload")
def unload():
    with _lock:
        _state.update(runtime=None, tokenizer=None, model=None,
                      audio_tokenizer=None)
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    return {"ok": True, "mem": gpu_mem(), "active": _active_count["n"]}


@app.post("/speak")
def speak(req: SpeakReq):
    _active_inc()
    try:
        return _speak_impl(req)
    finally:
        _active_dec()


def _speak_impl(req: SpeakReq):
    if _state["runtime"] is None:
        raise HTTPException(503, "模型未加载，请先 POST /load")
    ins = (req.instruct or "").strip()
    text = (req.text or "").strip()
    if req.emo_audio:
        raise HTTPException(400, "emo_audio 不支持；请用 voice_id + instruct")
    if not text:
        raise HTTPException(400, "text 不能为空")
    ref_path = None
    ref_text = None
    if req.voice_id:
        try:
            v = load_voice(req.voice_id)
        except ValueError as e:
            raise HTTPException(400, str(e))
        ref_text = (v.get("ref_text") or "").strip()
        if not ref_text:
            raise HTTPException(400, "Breeze 克隆需要参考音频的完整文字稿（ref_text）")
        ref_path = v["ref_wav"]
    elif not ins:
        raise HTTPException(400, "Breeze 需要 voice_id（克隆/方向）或 instruct（音色设计）")
    cfg = float(req.cfg_scale or 0)
    if cfg <= 0:
        cfg = 4.0 if ins else 1.0
    out = os.path.join(OUT_DIR, "breeze_" + uuid.uuid4().hex + ".wav")
    with _lock:
        t0 = time.time()
        dur = _render(text, ins, ref_path, ref_text, cfg, int(req.seed or 42), out)
        dt = time.time() - t0
    print(f"speak chars={len(text)} audio={dur:.2f}s wall={dt:.2f}s "
          f"rtf={dt/dur:.3f}", flush=True)
    return FileResponse(out, media_type="audio/wav",
                        background=BackgroundTask(_cleanup, out),
                        headers={"X-Audio-Seconds": str(dur),
                                 "X-Elapsed": str(round(dt, 3)),
                                 "X-RTF": str(round(dt / dur, 4)) if dur else "0",
                                 "X-Sample-Rate": str(_state["runtime"].sample_rate)})


def _render(text, instruction, ref_audio_path, ref_text, cfg, seed, out):
    """调用官方 eager 运行时生成一条 WAV；调用方需持有 _lock。"""
    from breeze_infer.runtime import set_all_seeds
    from breeze_infer.templates import (get_template, prepare_inputs,
                                        select_template_name)
    request = {"id": uuid.uuid4().hex[:12], "text": text, "speaker": "S0"}
    if ref_audio_path:
        request["ref_audio_path"] = ref_audio_path
        request["ref_text"] = ref_text
    if instruction:
        request["instruction"] = instruction
    template = get_template(select_template_name(request))
    inputs = prepare_inputs(
        _state["tokenizer"], _state["audio_tokenizer"], _state["model"],
        [request], template, guidance_scale=cfg,
        guidance_scale_ref=None, guidance_scale_ins=None)
    set_all_seeds(seed)
    rt = _state["runtime"]
    with sf.SoundFile(out, mode="w", samplerate=rt.sample_rate,
                      channels=1, subtype="PCM_16") as f:
        for chunk in rt.iter_audio_chunks(inputs, request_id=request["id"],
                                          seed=seed):
            f.write(chunk.audio)
    return wav_duration(out)


@app.post("/voices/clone")
async def clone(file: UploadFile = File(...), name: str = Form(""),
                ref_text: str = Form("")):
    if not (ref_text or "").strip():
        raise HTTPException(400, "Breeze 克隆需要 ref_text（参考音频完整文字稿）")
    data = await file.read()
    _validate_audio(data)
    meta = save_voice(data, name=name, ref_text=ref_text, kind="clone")
    return {"ok": True, **meta}


@app.post("/voices/design")
def design(req: dict):
    """按文字描述造一条音色样本，并保存为可复用音色（ref_text=样本文本）。"""
    if _state["runtime"] is None:
        raise HTTPException(503, "模型未加载，请先 POST /load")
    description = (req.get("description") or req.get("instruct") or "").strip()
    text = (req.get("text") or "你好，这是根据文字描述生成的声音。").strip()
    name = (req.get("name") or "").strip()
    if not description:
        raise HTTPException(400, "description 必填")
    out = os.path.join(OUT_DIR, "breeze_design_" + uuid.uuid4().hex + ".wav")
    with _lock:
        t0 = time.time()
        dur = _render(text, description, None, None, 4.0, 42, out)
    with open(out, "rb") as f:
        data = f.read()
    try:
        os.unlink(out)
    except OSError:
        pass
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
    raise HTTPException(501, "Breeze TTS 2 微调不在当前 worker 内")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5680)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
