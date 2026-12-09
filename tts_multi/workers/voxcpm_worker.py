"""VoxCPM2 worker：2B 开源 TTS（Apache-2.0，48kHz）。

能力：
  - design：无参考音频，按文字描述生成音色样本并保存；
  - clone：参考音频克隆（可选 ref_text 走极致克隆）；
  - style：参考音频 + instruct 的可控克隆（描述前缀写进文本）。

运行：
  /opt/vLLM/VoxCPM2/.venv/bin/python -m tts_multi.workers.voxcpm_worker \
      --port 5740
"""
import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from tts_multi.common import (gpu_mem, save_voice, load_voice, list_voices,
                              delete_voice, wav_duration)

MODEL_DIR = os.environ.get("VOXCPM_MODEL_DIR",
                           "/opt/models/OpenBMB/VoxCPM2")
LORA_DIR = os.environ.get("VOXCPM_LORA_DIR", "/opt/models/VoxCPM2-lora")
_LORA_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
OUT_DIR = "/opt/vLLM/tts_out"
os.makedirs(OUT_DIR, exist_ok=True)

MAX_TEXT = 5000
MAX_UPLOAD = 20 * 1024 * 1024
MAX_REF_SECONDS = 60

app = FastAPI(title="VoxCPM2 Worker")
_lock = threading.Lock()
_active_count = {"n": 0}
_active_lock = threading.Lock()
_state = {"model": None, "sr": 48000, "load_s": 0.0, "adapter": ""}


def _active_inc():
    with _active_lock:
        _active_count["n"] += 1


def _active_dec():
    with _active_lock:
        _active_count["n"] -= 1


def _loaded():
    return _state["model"] is not None


def _cleanup(path):
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def _canonical_ref(src_path):
    """解码为 16k 单声道规范 WAV，按实际帧数限长，避免伪造容器头。"""
    fd, out = tempfile.mkstemp(prefix="vox_ref_", suffix=".wav")
    os.close(fd)
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-loglevel", "error",
             "-protocol_whitelist", "file", "-i", src_path,
             "-t", str(MAX_REF_SECONDS + 1), "-ac", "1", "-ar", "16000",
             "-f", "wav", out],
            check=True, timeout=60,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with wave.open(out, "rb") as w:
            sr = w.getframerate()
            dur = w.getnframes() / float(sr) if sr else 0.0
        if dur <= 0:
            raise ValueError("empty audio")
        if dur > MAX_REF_SECONDS:
            raise HTTPException(400, f"参考音频不能超过 {MAX_REF_SECONDS} 秒")
        return out, dur
    except HTTPException:
        _cleanup(out)
        raise
    except Exception:
        _cleanup(out)
        raise HTTPException(400, "无法解析音频文件")


def _seed_all(seed):
    seed = int(seed if seed is not None else -1)
    if seed < 0:
        seed = random.randint(0, 2 ** 31 - 1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def _prefix(desc, text):
    desc = (desc or "").strip()
    return f"({desc}){text}" if desc else text


class SpeakReq(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT)
    language: str = Field("auto", max_length=64)
    adapter_id: str = Field("", max_length=64)
    voice_id: str = Field("", max_length=128)
    instruct: str = Field("", max_length=2000)
    cfg_value: float = 2.0
    inference_timesteps: int = 10
    seed: int = -1


def _adapter_dir(adapter_id):
    if not adapter_id or not _LORA_ID.fullmatch(adapter_id):
        raise HTTPException(400, "adapter_id 非法")
    d = os.path.realpath(os.path.join(LORA_DIR, adapter_id))
    root = os.path.realpath(LORA_DIR)
    if not d.startswith(root + os.sep) or not os.path.isdir(d):
        raise HTTPException(404, f"adapter 不存在: {adapter_id}")
    if not os.path.isfile(os.path.join(d, "lora_weights.safetensors")):
        raise HTTPException(400, f"adapter 缺少 lora_weights.safetensors: {adapter_id}")
    return d


def _adapter_config(adapter_id):
    """只校验并返回 (目录, LoRAConfig)，不碰共享状态。"""
    d = _adapter_dir(adapter_id)
    try:
        with open(os.path.join(d, "lora_config.json"), encoding="utf-8") as f:
            cfg = (json.load(f).get("lora_config") or {})
    except Exception:
        raise HTTPException(400, f"adapter 配置无效: {adapter_id}")
    allowed = {"enable_lm", "enable_dit", "enable_proj", "r", "alpha",
               "dropout", "target_modules_lm", "target_modules_dit",
               "target_proj_modules"}
    from voxcpm.model.voxcpm import LoRAConfig
    try:
        lc = LoRAConfig(**{k: v for k, v in cfg.items() if k in allowed})
    except Exception:
        raise HTTPException(400, f"adapter 配置无效: {adapter_id}")
    return d, lc


def _load_model_locked(adapter_id=""):
    """调用方持有 _lock；先校验，再卸载；加载失败尽量恢复旧状态。"""
    if _state["model"] is not None and (_state["adapter"] or "") == adapter_id:
        return
    from voxcpm import VoxCPM
    adapter_dir = None
    lc = None
    if adapter_id:
        adapter_dir, lc = _adapter_config(adapter_id)   # 校验在卸载之前
    old_adapter = _state["adapter"] or ""
    old_sr = _state["sr"]
    old_load = _state["load_s"]
    t0 = time.time()
    _state["model"] = None
    _state["adapter"] = ""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        if adapter_id:
            model = VoxCPM.from_pretrained(
                MODEL_DIR, load_denoiser=False, optimize=False,
                local_files_only=True, device="cuda",
                lora_config=lc, lora_weights_path=adapter_dir)
        else:
            model = VoxCPM.from_pretrained(
                MODEL_DIR, load_denoiser=False, optimize=False,
                local_files_only=True, device="cuda")
    except Exception as e:
        try:
            if old_adapter:
                d2, lc2 = _adapter_config(old_adapter)
                old_model = VoxCPM.from_pretrained(
                    MODEL_DIR, load_denoiser=False, optimize=False,
                    local_files_only=True, device="cuda",
                    lora_config=lc2, lora_weights_path=d2)
            else:
                old_model = VoxCPM.from_pretrained(
                    MODEL_DIR, load_denoiser=False, optimize=False,
                    local_files_only=True, device="cuda")
            _state.update(model=old_model, adapter=old_adapter, sr=old_sr,
                          load_s=old_load)
        except Exception:
            _state.update(model=None, adapter="", sr=old_sr, load_s=old_load)
        raise HTTPException(500, f"模型加载失败: {e}")
    _state["model"] = model
    _state["adapter"] = adapter_id
    _state["sr"] = int(getattr(model.tts_model, "sample_rate", 48000) or 48000)
    _state["load_s"] = round(time.time() - t0, 2)


@app.get("/health")
def health():
    return {"ok": True, "model": "voxcpm2", "loaded": _loaded(),
            "adapter": _state["adapter"],
            "mem": gpu_mem(), "active": _active_count["n"]}


@app.get("/api/lora")
def loras():
    out = []
    try:
        names = sorted(os.listdir(LORA_DIR))
    except OSError:
        names = []
    for name in names:
        if not _LORA_ID.fullmatch(name):
            continue
        d = os.path.join(LORA_DIR, name)
        if not os.path.isfile(os.path.join(d, "lora_weights.safetensors")):
            continue
        out.append({"id": name,
                    "base": "voxcpm2",
                    "size": os.path.getsize(os.path.join(
                        d, "lora_weights.safetensors"))})
    return {"ok": True, "adapters": out}


@app.post("/load")
def load():
    with _lock:
        if _loaded():
            return {"ok": True, "already": True, "load_s": _state["load_s"],
                    "mem": gpu_mem(), "active": _active_count["n"]}
        _load_model_locked("")
    return {"ok": True, "load_s": _state["load_s"], "mem": gpu_mem(),
            "active": _active_count["n"], "sample_rate": _state["sr"],
            "adapter": _state["adapter"]}


@app.post("/unload")
def unload():
    with _lock:
        _state["model"] = None
        _state["adapter"] = ""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {"ok": True, "mem": gpu_mem(), "active": _active_count["n"]}


def _render(text, voice, instruct, cfg, steps, seed, out):
    model = _state["model"]
    kwargs = {
        "text": _prefix(instruct, text),
        "cfg_value": float(cfg),
        "inference_timesteps": int(steps),
        "max_len": 4096,
        "retry_badcase": True,
    }
    if voice:
        ref = voice["ref_wav"]
        ref_text = (voice.get("ref_text") or "").strip()
        if ref_text and not (instruct or "").strip():
            # 无风格指令时走极致克隆：prompt 续写 + reference 音色，
            # 保真度最高。
            kwargs.update(prompt_wav_path=ref, prompt_text=ref_text,
                          reference_wav_path=ref)
        else:
            # 有 instruct 时必须走 reference-only 可控克隆；prompt 续写
            # 模式会把括号描述当正文续写，导致读出描述/乱码。
            kwargs.update(reference_wav_path=ref)
    _seed_all(seed)
    wav = model.generate(**kwargs)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    sf.write(out, wav, _state["sr"], subtype="PCM_16")
    return wav_duration(out)


class AdapterReq(BaseModel):
    adapter_id: str = Field(..., max_length=64)


@app.post("/adapter/load")
def adapter_load(req: AdapterReq):
    with _lock:
        if _active_count["n"] > 1:
            raise HTTPException(409, "有其它请求在途，暂不能加载 adapter")
        _load_model_locked((req.adapter_id or "").strip())
    return {"ok": True, "adapter": _state["adapter"],
            "load_s": _state["load_s"], "mem": gpu_mem()}


@app.post("/adapter/unload")
def adapter_unload():
    with _lock:
        if _active_count["n"] > 1:
            raise HTTPException(409, "有其它请求在途，暂不能卸载 adapter")
        _load_model_locked("")
    return {"ok": True, "adapter": _state["adapter"],
            "load_s": _state["load_s"], "mem": gpu_mem()}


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
    if len(text) > MAX_TEXT:
        raise HTTPException(400, f"text 不能超过 {MAX_TEXT} 字（请分段）")
    voice = None
    if req.voice_id:
        try:
            voice = load_voice(req.voice_id)
        except ValueError as e:
            raise HTTPException(400, str(e))
    elif not (req.instruct or "").strip() and not (req.adapter_id or "").strip():
        raise HTTPException(400, "VoxCPM2 需要 voice_id（克隆）、instruct（设计）或 adapter_id（LoRA）")
    cfg = float(req.cfg_value or 2.0)
    if not math.isfinite(cfg) or cfg <= 0:
        cfg = 2.0
    cfg = max(0.5, min(10.0, cfg))
    steps = int(req.inference_timesteps or 10)
    steps = max(1, min(64, steps))
    out = os.path.join(OUT_DIR, "vox_" + uuid.uuid4().hex + ".wav")
    with _lock:
        if not _loaded():
            raise HTTPException(503, "模型未加载，请重试")
        want = (req.adapter_id or "").strip()
        if want != (_state["adapter"] or ""):
            if _active_count["n"] > 1:
                raise HTTPException(409, "有其它请求在途，暂不能切换 adapter")
            _load_model_locked(want)
        if not _loaded():
            raise HTTPException(503, "adapter 加载失败")
        t0 = time.time()
        dur = _render(text, voice, req.instruct, cfg, steps, req.seed, out)
        dt = time.time() - t0
    print(f"speak chars={len(text)} audio={dur:.2f}s wall={dt:.2f}s "
          f"rtf={dt/dur:.3f}", flush=True)
    return FileResponse(out, media_type="audio/wav",
                        background=BackgroundTask(_cleanup, out),
                        headers={"X-Audio-Seconds": str(round(dur, 3)),
                                 "X-Elapsed": str(round(dt, 3)),
                                 "X-RTF": str(round(dt / dur, 4)) if dur else "0",
                                 "X-Sample-Rate": str(_state["sr"]),
                                 "X-LoRA-Adapter": _state["adapter"]})


@app.post("/voices/clone")
async def clone(file: UploadFile = File(...),
                name: str = Form("", max_length=256),
                ref_text: str = Form("", max_length=2000)):
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(400, "音频文件超过 20MB")
    suffix = os.path.splitext(file.filename or "ref.wav")[1].lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
        suffix = ".wav"
    fd, tmp_in = tempfile.mkstemp(prefix="vox_up_", suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        canon, dur = _canonical_ref(tmp_in)
    finally:
        _cleanup(tmp_in)
    try:
        with open(canon, "rb") as f:
            wav_bytes = f.read()
        meta = save_voice(wav_bytes, name=name, ref_text=ref_text, kind="clone")
    finally:
        _cleanup(canon)
    return {"ok": True, **meta, "duration": round(dur, 2)}


@app.post("/voices/design")
def design(req: dict):
    """按文字描述生成一条样本并保存为设计音色（无参考音频）。"""
    if not _loaded():
        raise HTTPException(503, "模型未加载，请先 POST /load")
    description = (req.get("description") or req.get("instruct") or "").strip()
    text = (req.get("text") or "你好，这是根据文字描述生成的声音。").strip()
    name = (req.get("name") or "").strip()
    if not description:
        raise HTTPException(400, "description 必填")
    if len(description) > 1000:
        raise HTTPException(400, "description 不能超过 1000 字")
    if len(name) > 256:
        raise HTTPException(400, "name 不能超过 256 字")
    if len(text) > MAX_TEXT:
        raise HTTPException(400, f"text 不能超过 {MAX_TEXT} 字")
    out = os.path.join(OUT_DIR, "vox_design_" + uuid.uuid4().hex + ".wav")
    with _lock:
        t0 = time.time()
        dur = _render(text, None, description, 2.0, 10, 42, out)
    with open(out, "rb") as f:
        data = f.read()
    _cleanup(out)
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
    raise HTTPException(501, "VoxCPM2 微调请使用官方脚本")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5740)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
