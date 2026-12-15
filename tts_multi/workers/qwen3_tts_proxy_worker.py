"""Qwen3-TTS 代理 worker：把网关请求转发到 BFF（5569）的本地 TTS 接口。

不管理进程/模型生命周期——Qwen3-TTS 由 BFF 自管（图像↔TTS 互斥仲裁保留）。
本 worker 只做：health 状态桥接、/load 预热、speak/design/clone 转发、unload 调 BFF。
网关队列（queue_sched）统一调度。

运行：
  python -m tts_multi.workers.qwen3_tts_proxy_worker --port 5940
"""
import argparse
import io
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import requests
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import Response, JSONResponse
from pydantic import BaseModel, Field

from tts_multi.common import gpu_mem, list_voices, delete_voice

BFF = os.environ.get("IMAGEHUB_BFF", "https://127.0.0.1:5569")
CA = os.environ.get("IMAGEHUB_CA", "/etc/imagehub/tls/imagehub.crt")
NODE_TOKEN = os.environ.get("IMAGEHUB_NODE_TOKEN", "").strip()
TTS_GATEWAY_KEY = os.environ.get("TTS_GATEWAY_KEY", "").strip()
USER_KEY = os.environ.get("QWEN_TTS_USER_KEY", "")     # BFF user key（speak/design/clone）
ADMIN_KEY = os.environ.get("QWEN_TTS_ADMIN_KEY", "")   # BFF admin key（preload/unload）


def _bff_headers(extra=None, dispatched=False):
    """节点鉴权；dispatch 标记只用于实际已由网关入队的回调。"""
    h = dict(extra or {})
    if NODE_TOKEN:
        h["X-Node-Token"] = NODE_TOKEN
    if dispatched and TTS_GATEWAY_KEY:
        h["X-TTS-Gateway-Dispatched"] = "1"
        h["X-TTS-Gateway-Key"] = TTS_GATEWAY_KEY
    return h

app = FastAPI(title="Qwen3-TTS Proxy Worker")
_active_count = {"n": 0}
_active_lock = threading.Lock()


def _active_inc():
    with _active_lock:
        _active_count["n"] += 1


def _active_dec():
    with _active_lock:
        _active_count["n"] -= 1


class SpeakReq(BaseModel):
    text: str = Field(..., max_length=2000)
    language: str = "auto"
    speaker: str = ""
    voice_id: str = ""
    instruct: str = ""
    tokens: int = 0
    adapter_id: str = Field("", max_length=64)
    store: bool = True


class AdapterReq(BaseModel):
    adapter_id: str = Field("", max_length=64)


def _post(path, payload, key, timeout=1800, bearer=False):
    # BFF 管理员接口（preload/unload）只认 Authorization: Bearer；
    # speak/design/clone 等用户接口认 body 里的 apikey 字段（调用方负责放入）
    dispatched = path in ("/api/tts/speak", "/api/tts/voices/design",
                          "/api/tts/adapter_speak")
    headers = _bff_headers(
        {"Authorization": f"Bearer {key}"} if bearer else {},
        dispatched=dispatched)
    return requests.post(BFF + path, json=payload, timeout=timeout,
                         headers=headers, verify=CA)


def _get(path, key, timeout=15):
    return requests.get(BFF + path, params={"apikey": key},
                        headers=_bff_headers(), verify=CA, timeout=timeout)


def _ready():
    """BFF tts_service 是否已加载（health.ok）。"""
    try:
        r = requests.get("http://127.0.0.1:5570/health", timeout=4)
        return bool(r.json().get("ok"))
    except Exception:
        return False


def _bff_status():
    try:
        r = requests.get(BFF + "/api/tts/status", headers=_bff_headers(),
                         verify=CA, timeout=4)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}


_adapter_cache = {"ts": 0.0, "id": ""}
_adapter_cache_lock = threading.Lock()


def _bff_adapter():
    now = time.time()
    with _adapter_cache_lock:
        c = _adapter_cache
        if now - c["ts"] < 5:
            return c["id"]
    try:
        ad = (_bff_status().get("adapter") or {}).get("id") or ""
    except Exception:
        ad = ""
    with _adapter_cache_lock:
        _adapter_cache.update(ts=time.time(), id=ad)
    return ad


@app.get("/health")
def health():
    return {"ok": True, "model": "qwen3-tts", "loaded": _ready(),
            "adapter": _bff_adapter(),
            "mem": gpu_mem(), "active": _active_count["n"]}


@app.post("/load")
def load():
    if _ready():
        return {"ok": True, "already": True, "mem": gpu_mem(),
                "active": _active_count["n"]}
    r = _post("/api/tts/preload", {"model": "qwen3-tts"}, ADMIN_KEY,
              timeout=600, bearer=True)
    if r.status_code != 200:
        raise HTTPException(503, f"Qwen3-TTS 预热失败: {r.text[:300]}")
    return {"ok": True, "mem": gpu_mem()}


@app.post("/unload")
def unload():
    r = _post("/api/tts/unload", {}, ADMIN_KEY, timeout=120, bearer=True)
    return {"ok": True, "mem": gpu_mem(), "active": _active_count["n"],
            "bff_status": r.status_code}


@app.post("/adapter/load")
def adapter_load(req: AdapterReq):
    if not (req.adapter_id or "").strip():
        raise HTTPException(400, "adapter_id 必填")
    r = _post("/api/tts/adapter/load", {"adapter_id": req.adapter_id},
              ADMIN_KEY, timeout=900, bearer=True)
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text[:400])
    with _adapter_cache_lock:
        _adapter_cache.update(ts=0.0, id="")
    return r.json()


@app.post("/adapter/unload")
def adapter_unload():
    r = _post("/api/tts/adapter/unload", {}, ADMIN_KEY, timeout=900,
              bearer=True)
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text[:400])
    with _adapter_cache_lock:
        _adapter_cache.update(ts=0.0, id="")
    return r.json()


@app.get("/adapter/status")
def adapter_status():
    return {"ok": True, "adapter": _bff_status().get("adapter")}


@app.post("/speak")
def speak(req: SpeakReq):
    _active_inc()
    try:
        return _speak_impl(req)
    finally:
        _active_dec()


def _speak_impl(req: SpeakReq):
    vid = (req.voice_id or "").strip()
    ins = (req.instruct or "").strip()
    if req.adapter_id:
        if vid or ins:
            raise HTTPException(400, "adapter 与 voice_id/instruct 不能同时使用")
        return _adapter_speak(req)
    if vid and ins:
        raise HTTPException(
            400, "qwen3-tts: voice_id（克隆）与 instruct（VoiceDesign 造音色）"
                 "不能同时使用；要克隆请去掉 instruct，要设计请去掉 voice_id")
    if vid:
        return _clone_speak(req, vid)      # voice_id → 克隆（Base 子模型）
    # 原 speaker 调用保持不变：instruct → 设计，否则 → 预置 CustomVoice
    variant = "design" if ins else "custom"
    speaker = (req.speaker or "Vivian").strip()
    payload = {"variant": variant, "text": req.text,
               "language": req.language if req.language != "auto" else "Auto",
               "speaker": speaker if variant == "custom" else None,
               "instruct": req.instruct or None,
               "store": bool(req.store),
               "apikey": USER_KEY}
    t0 = time.time()
    r = _post("/api/tts/speak", payload, USER_KEY, timeout=1800)
    dt = time.time() - t0
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text[:400])
    return _audio_response(r.content, dt)


def _adapter_speak(req: SpeakReq):
    """LoRA adapter 合成：BFF 负责加载/切换与 speaker embedding。"""
    payload = {"adapter_id": req.adapter_id, "text": req.text,
               "language": req.language if req.language != "auto" else "Auto",
               "max_new_tokens": 4096}
    t0 = time.time()
    r = _post("/api/tts/adapter_speak", payload, ADMIN_KEY, timeout=1800,
              bearer=True)
    dt = time.time() - t0
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text[:400])
    ad = r.headers.get("X-LoRA-Adapter") or req.adapter_id
    return _audio_response(r.content, dt, ad)


def _clone_speak(req: SpeakReq, voice_id: str):
    """按 BFF 音色库的 voice_id 克隆：取参考音频，调本地 /api/tts/clone。"""
    r = requests.get(BFF + f"/api/tts/clone_voices/{voice_id}/audio",
                     params={"apikey": USER_KEY}, headers=_bff_headers(),
                     verify=CA, timeout=60)
    if r.status_code == 404:
        raise HTTPException(404, f"音色不存在: {voice_id}")
    if r.status_code != 200:
        raise HTTPException(r.status_code, "音色参考音频读取失败")
    ref = r.content
    data = {"text": req.text,
            "language": req.language if req.language != "auto" else "Auto",
            "ref_text": "", "x_vector_only_mode": "true",
            "apikey": USER_KEY}
    t0 = time.time()
    resp = requests.post(BFF + "/api/tts/clone", data=data,
                         files={"ref_audio": ("ref.wav", ref, "audio/wav")},
                         headers=_bff_headers(dispatched=True), verify=CA,
                         timeout=1800)
    dt = time.time() - t0
    if resp.status_code != 200:
        raise HTTPException(resp.status_code, resp.text[:400])
    return _audio_response(resp.content, dt)


def _audio_response(data: bytes, dt: float, adapter: str = ""):
    try:
        info = sf.info(io.BytesIO(data))
        dur = info.frames / info.samplerate
        sr = info.samplerate
    except Exception:
        dur, sr = 0.0, 24000
    print(f"speak audio={dur:.2f}s wall={dt:.2f}s "
          f"rtf={dt/dur:.3f}" if dur else "speak done", flush=True)
    headers = {"X-Audio-Seconds": str(round(dur, 3)),
               "X-Elapsed": str(round(dt, 3)),
               "X-RTF": str(round(dt / dur, 4)) if dur else "0",
               "X-Sample-Rate": str(sr)}
    if adapter:
        headers["X-LoRA-Adapter"] = adapter
    return Response(content=data, media_type="audio/wav", headers=headers)


@app.post("/voices/design")
def design(req: dict):
    _active_inc()
    try:
        return _design_impl(req)
    finally:
        _active_dec()


def _design_impl(req: dict):
    description = (req.get("description") or req.get("instruct") or "").strip()
    if not description:
        raise HTTPException(400, "description 必填")
    payload = {"description": description,
               "sample_text": req.get("text") or "你好，这是根据文字描述生成的声音。",
               "language": req.get("language") or "Auto",
               "name": req.get("name") or "",
               "apikey": USER_KEY}
    r = _post("/api/tts/voices/design", payload, USER_KEY, timeout=1800)
    resp = JSONResponse(r.json(), status_code=r.status_code)
    resp.headers["X-Model-Used"] = "qwen3-tts"
    return resp


@app.post("/voices/clone")
async def clone(file: UploadFile = File(...), name: str = Form(""),
                ref_text: str = Form("")):
    data = await file.read()
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(400, "音频文件超过 20MB")
    r = requests.post(BFF + "/api/tts/voices/clone",
                      files={"ref_audio": (file.filename or "ref.wav", data)},
                      data={"name": name, "ref_text": ref_text, "apikey": USER_KEY},
                      headers=_bff_headers(), verify=CA, timeout=120)
    return JSONResponse(r.json(), status_code=r.status_code)


@app.get("/voices")
def voices():
    r = _get("/api/tts/clone_voices", USER_KEY, timeout=30)
    return JSONResponse(r.json(), status_code=r.status_code)


@app.delete("/voices/{voice_id}")
def voice_delete(voice_id: str):
    r = requests.delete(BFF + f"/api/tts/clone_voices/{voice_id}",
                        params={"apikey": USER_KEY}, verify=CA, timeout=30)
    return JSONResponse(r.json(), status_code=r.status_code)


@app.post("/train")
def train(req: dict):
    raise HTTPException(501, "Qwen3-TTS 训练请用官方 finetuning")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5940)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
