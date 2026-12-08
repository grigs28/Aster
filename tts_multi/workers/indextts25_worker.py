"""IndexTTS-2.5 worker：独立进程 + /opt/vLLM/indextts-test/.venv 环境。

2.5 代码在同一个 index-tts 仓库：indextts.infer_v2_5.IndexTTS2。
运行：
  /opt/vLLM/indextts-test/.venv/bin/python -m tts_multi.workers.indextts25_worker --port 5660
"""
import argparse
import os
import re
import sys
import threading
import time
import uuid

sys.path.insert(0, "/opt/vLLM/indextts-test/index-tts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import io

import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel

from tts_multi.common import (gpu_mem, save_voice, load_voice, list_voices,
                              delete_voice, wav_duration)

MODEL_DIR = os.environ.get("INDEXTTS25_MODEL", "/opt/models/IndexTeam/IndexTTS-2.5")
DEFAULT_REF = "/opt/vLLM/cosyvoice-test/CosyVoice/asset/zero_shot_prompt.wav"
OUT_DIR = "/opt/vLLM/tts_out"
os.makedirs(OUT_DIR, exist_ok=True)

app = FastAPI(title="IndexTTS2.5 Worker")
_lock = threading.Lock()
_active_count = {"n": 0}
_active_lock = threading.Lock()


def _active_inc():
    with _active_lock:
        _active_count["n"] += 1


def _active_dec():
    with _active_lock:
        _active_count["n"] -= 1


_state = {"model": None, "load_s": 0.0}

# 2.5 支持的语种（其余语种按 Auto 检测）
_LANG_ALIASES = {
    "zh": "zh", "chinese": "zh", "mandarin": "zh", "中文": "zh",
    "en": "en", "english": "en", "英文": "en",
    "ja": "ja", "japanese": "ja", "日文": "ja",
    "es": "es", "spanish": "es",
    "ar": "ar", "arabic": "ar",
}


def _norm_lang(raw, text):
    v = (raw or "").strip().lower().replace("_", "-")
    if v and v != "auto":
        for key in (v, v.split("-", 1)[0]):
            if key in _LANG_ALIASES:
                return _LANG_ALIASES[key]
    # Auto：按字符集判断，缺省英文
    if re.search(r"[؀-ۿ]", text):
        return "ar"
    if re.search(r"[぀-ヿ]", text):
        return "ja"
    if re.search(r"[一-鿿]", text):
        return "zh"
    return "en"


class SpeakReq(BaseModel):
    text: str
    language: str = "auto"
    speaker: str = ""
    voice_id: str = ""
    instruct: str = ""
    emo_audio: str = ""
    emo_alpha: float = 1.0
    max_text_tokens_per_segment: int = 120
    duration_factor: float = 1.0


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


def _get_model():
    if _state["model"] is None:
        raise HTTPException(503, "模型未加载，请先 POST /load")
    return _state["model"]


@app.get("/health")
def health():
    return {"ok": True, "model": "indextts2-5",
            "loaded": _state["model"] is not None,
            "mem": gpu_mem(), "active": _active_count["n"]}


@app.post("/load")
def load():
    with _lock:
        if _state["model"] is not None:
            return {"ok": True, "already": True, "load_s": _state["load_s"],
                    "mem": gpu_mem(), "active": _active_count["n"]}
        t0 = time.time()
        from indextts.infer_v2_5 import IndexTTS2
        _state["model"] = IndexTTS2(
            cfg_path=os.path.join(MODEL_DIR, "config.yaml"),
            model_dir=MODEL_DIR, use_bf16=True, device="cuda:0",
            use_cuda_kernel=False, use_torch_compile=False, use_qwen_emo=True)
        _state["load_s"] = round(time.time() - t0, 2)
    return {"ok": True, "load_s": _state["load_s"], "mem": gpu_mem(),
            "active": _active_count["n"]}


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
    if req.emo_audio:
        raise HTTPException(400, "emo_audio 已禁用，请用 voice_id 或 instruct")
    ref = DEFAULT_REF
    if req.voice_id:
        try:
            ref = load_voice(req.voice_id)["ref_wav"]
        except ValueError as e:
            raise HTTPException(400, str(e))
    out = os.path.join(OUT_DIR, "idx25_" + uuid.uuid4().hex + ".wav")
    lang = _norm_lang(req.language, req.text)
    with _lock:
        t0 = time.time()
        m.infer(ref, req.text, output_path=out, lang=lang,
                emo_audio_prompt=None,
                emo_alpha=req.emo_alpha,
                use_emo_text=bool(req.instruct),
                emo_text=req.instruct or None,
                max_text_tokens_per_segment=req.max_text_tokens_per_segment,
                duration_factor=req.duration_factor)
        dt = time.time() - t0
        dur = wav_duration(out)
    print(f"speak chars={len(req.text)} lang={lang} audio={dur:.2f}s "
          f"wall={dt:.2f}s rtf={dt/dur:.3f}", flush=True)
    return FileResponse(out, media_type="audio/wav",
                        background=BackgroundTask(_cleanup, out),
                        headers={"X-Audio-Seconds": str(dur),
                                 "X-Elapsed": str(round(dt, 3)),
                                 "X-RTF": str(round(dt / dur, 4)) if dur else "0",
                                 "X-Language": lang})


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
        raise HTTPException(
            501, "IndexTTS-2.5 没有独立的音色设计模型；请用 /voices/clone 上传参考音频，"
                 "或使用 speak 的 instruct 字段控制情绪（映射到 emo_text）")
    finally:
        _active_dec()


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
    raise HTTPException(501, "IndexTTS-2.5 微调请参考官方 fine-tune 文档，"
                             "当前 worker 未启用训练接口")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5660)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
