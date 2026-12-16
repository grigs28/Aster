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
import re
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import requests
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form
from fastapi.responses import Response, JSONResponse
from pydantic import BaseModel, Field

from tts_multi.common import gpu_mem, list_voices, delete_voice

BFF = os.environ.get("IMAGEHUB_BFF", "https://127.0.0.1:5569")
CA = os.environ.get("IMAGEHUB_CA", "/etc/imagehub/tls/imagehub.crt")
NODE_TOKEN = os.environ.get("IMAGEHUB_NODE_TOKEN", "").strip()
TTS_GATEWAY_KEY = os.environ.get("TTS_GATEWAY_KEY", "").strip()
USER_KEY = os.environ.get("QWEN_TTS_USER_KEY", "")     # BFF user key（speak/design/clone）
ADMIN_KEY = os.environ.get("QWEN_TTS_ADMIN_KEY", "")   # BFF admin key（preload/unload）


_GROUP_HEADER_NAMES = (
    "X-Aster-Group-Id", "X-Aster-Model", "X-Aster-Gpus",
    "X-Aster-Workers", "X-Aster-Mem-Budget-Mb",
)
_GROUP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _hget(headers, name):
    if headers is None:
        return None
    try:
        val = headers.get(name)
    except Exception:
        val = None
    if val is not None:
        return str(val).strip()
    low = name.lower()
    try:
        items = headers.items()
    except Exception:
        return None
    for k, v in items:
        if str(k).lower() == low:
            return str(v).strip()
    return None


def _parse_group_gpus(raw):
    text = str(raw or "").strip()
    if not text:
        return None
    if text.startswith("["):
        import json as _json
        try:
            vals = _json.loads(text)
        except Exception:
            return None
    else:
        try:
            vals = [int(x.strip()) for x in text.split(",") if x.strip()]
        except ValueError:
            return None
    if not isinstance(vals, list) or not vals:
        return None
    out = []
    for x in vals:
        if isinstance(x, bool) or not isinstance(x, int) or x < 0:
            return None
        if x not in out:
            out.append(x)
    out.sort()
    return out


def _group_headers_from_request(request):
    """解析受信组形状头（由网关按 placement 作用域注入）；部分/非法直接 400。"""
    if request is None:
        return None
    headers = getattr(request, "headers", None)
    present = {}
    for name in _GROUP_HEADER_NAMES:
        val = _hget(headers, name)
        if val is not None and val != "":
            present[name] = val
    if not present:
        return None
    for required in ("X-Aster-Group-Id", "X-Aster-Model", "X-Aster-Gpus",
                     "X-Aster-Workers"):
        if required not in present:
            raise HTTPException(400, f"组形状头缺少 {required}")
    gid = present["X-Aster-Group-Id"]
    if not _GROUP_ID_RE.fullmatch(gid):
        raise HTTPException(400, "组 group_id 非法")
    if not present["X-Aster-Model"]:
        raise HTTPException(400, "组 model 非法")
    gpus = _parse_group_gpus(present["X-Aster-Gpus"])
    if gpus is None:
        raise HTTPException(400, "组 gpus 非法")
    try:
        workers = int(present["X-Aster-Workers"])
    except (TypeError, ValueError):
        raise HTTPException(400, "组 workers 非法")
    if str(workers) != present["X-Aster-Workers"] or workers <= 0:
        raise HTTPException(400, "组 workers 非法")
    mem = 0
    if "X-Aster-Mem-Budget-Mb" in present:
        try:
            mem = int(present["X-Aster-Mem-Budget-Mb"])
        except (TypeError, ValueError):
            raise HTTPException(400, "组 mem_budget_mb 非法")
        if str(mem) != present["X-Aster-Mem-Budget-Mb"] or mem < 0:
            raise HTTPException(400, "组 mem_budget_mb 非法")
    return {
        "X-Aster-Group-Id": gid,
        "X-Aster-Model": present["X-Aster-Model"],
        "X-Aster-Gpus": ",".join(str(g) for g in gpus),
        "X-Aster-Workers": str(workers),
        "X-Aster-Mem-Budget-Mb": str(mem),
    }


def _bff_headers(extra=None, dispatched=False, group_headers=None):
    """节点鉴权；dispatch 标记只用于实际已由网关入队的回调。"""
    h = dict(extra or {})
    if NODE_TOKEN:
        h["X-Node-Token"] = NODE_TOKEN
    if dispatched and TTS_GATEWAY_KEY:
        h["X-TTS-Gateway-Dispatched"] = "1"
        h["X-TTS-Gateway-Key"] = TTS_GATEWAY_KEY
    if group_headers:
        h.update(group_headers)
    return h

app = FastAPI(title="Qwen3-TTS Proxy Worker")
_active_count = {"n": 0}
_active_lock = threading.Lock()
_GROUP_ACTIVE = {}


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


def _post(path, payload, key, timeout=1800, bearer=False, group_headers=None):
    # BFF 管理员接口（preload/unload）只认 Authorization: Bearer；
    # speak/design/clone 等用户接口认 body 里的 apikey 字段（调用方负责放入）
    dispatched = path in (
        "/api/tts/speak", "/api/tts/voices/design", "/api/tts/adapter_speak",
        "/api/tts/preload", "/api/tts/unload", "/api/tts/adapter/load",
        "/api/tts/adapter/unload")
    headers = _bff_headers(
        {"Authorization": f"Bearer {key}"} if bearer else {},
        dispatched=dispatched, group_headers=group_headers)
    return requests.post(BFF + path, json=payload, timeout=timeout,
                         headers=headers, verify=CA)


def _get(path, key, timeout=15, group_headers=None, dispatched=False):
    return requests.get(
        BFF + path, params={"apikey": key},
        headers=_bff_headers(dispatched=dispatched,
                             group_headers=group_headers),
        verify=CA, timeout=timeout)


def _ready(group_headers=None):
    """BFF tts_service 是否已加载（组上下文时查询该组作用域状态）。"""
    st = _bff_status(group_headers)
    return bool(st.get("loaded"))


def _bff_status(group_headers=None):
    try:
        r = requests.get(
            BFF + "/api/tts/status",
            headers=_bff_headers(
                dispatched=bool(group_headers),
                group_headers=group_headers),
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
def health(request: Request = None):
    group_headers = _group_headers_from_request(request)
    if group_headers:
        st = _bff_status(group_headers)
        loaded = bool(st.get("loaded"))
        active = int(st.get("active") or 0)
        ad = st.get("adapter")
        adapter = (ad.get("id") if isinstance(ad, dict)
                   else ad if isinstance(ad, str) else "")
    else:
        st = _bff_status()
        loaded = bool(st.get("loaded"))
        active = _active_count["n"]
        adapter = _bff_adapter()
    return {"ok": True, "model": "qwen3-tts", "loaded": loaded,
            "adapter": adapter, "mem": gpu_mem(), "active": active}


@app.post("/load")
def load(request: Request = None):
    group_headers = _group_headers_from_request(request)
    if group_headers:
        if group_headers.get("X-Aster-Model") != "qwen3-tts":
            raise HTTPException(400, "组模型不是 qwen3-tts")
        if _ready(group_headers):
            return {"ok": True, "already": True, "mem": gpu_mem(),
                    "active": 0}
        r = _post("/api/tts/preload", {"model": "qwen3-tts"}, ADMIN_KEY,
                  timeout=600, bearer=True, group_headers=group_headers)
        if r.status_code != 200:
            raise HTTPException(503, f"Qwen3-TTS 组预热失败: {r.text[:300]}")
        return {"ok": True, "mem": gpu_mem()}
    if _ready():
        return {"ok": True, "already": True, "mem": gpu_mem(),
                "active": _active_count["n"]}
    r = _post("/api/tts/preload", {"model": "qwen3-tts"}, ADMIN_KEY,
              timeout=600, bearer=True)
    if r.status_code != 200:
        raise HTTPException(503, f"Qwen3-TTS 预热失败: {r.text[:300]}")
    return {"ok": True, "mem": gpu_mem()}


@app.post("/unload")
def unload(request: Request = None):
    group_headers = _group_headers_from_request(request)
    if group_headers:
        if group_headers.get("X-Aster-Model") != "qwen3-tts":
            raise HTTPException(400, "组模型不是 qwen3-tts")
        r = _post("/api/tts/unload", {}, ADMIN_KEY, timeout=120, bearer=True,
                  group_headers=group_headers)
        if r.status_code != 200:
            raise HTTPException(
                r.status_code if r.status_code >= 400 else 503,
                getattr(r, "text", "")[:300])
        return {"ok": True, "mem": gpu_mem(), "active": 0,
                "bff_status": r.status_code}
    r = _post("/api/tts/unload", {}, ADMIN_KEY, timeout=120, bearer=True)
    return {"ok": True, "mem": gpu_mem(), "active": _active_count["n"],
            "bff_status": r.status_code}


@app.post("/adapter/load")
def adapter_load(req: AdapterReq, request: Request = None):
    group_headers = _group_headers_from_request(request)
    if group_headers and group_headers.get("X-Aster-Model") != "qwen3-tts":
        raise HTTPException(400, "组模型不是 qwen3-tts")
    if not (req.adapter_id or "").strip():
        raise HTTPException(400, "adapter_id 必填")
    r = _post("/api/tts/adapter/load", {"adapter_id": req.adapter_id},
              ADMIN_KEY, timeout=900, bearer=True,
              group_headers=group_headers)
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text[:400])
    with _adapter_cache_lock:
        _adapter_cache.update(ts=0.0, id="")
    return r.json()


@app.post("/adapter/unload")
def adapter_unload(request: Request = None):
    group_headers = _group_headers_from_request(request)
    if group_headers and group_headers.get("X-Aster-Model") != "qwen3-tts":
        raise HTTPException(400, "组模型不是 qwen3-tts")
    r = _post("/api/tts/adapter/unload", {}, ADMIN_KEY, timeout=900,
              bearer=True, group_headers=group_headers)
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text[:400])
    with _adapter_cache_lock:
        _adapter_cache.update(ts=0.0, id="")
    return r.json()


@app.get("/adapter/status")
def adapter_status(request: Request = None):
    group_headers = _group_headers_from_request(request)
    return {"ok": True,
            "adapter": _bff_status(group_headers).get("adapter")}


@app.post("/speak")
def speak(req: SpeakReq, request: Request = None):
    group_headers = _group_headers_from_request(request)
    gid = group_headers.get("X-Aster-Group-Id") if group_headers else None
    if gid:
        with _active_lock:
            _GROUP_ACTIVE[gid] = _GROUP_ACTIVE.get(gid, 0) + 1
    _active_inc()
    try:
        return _speak_impl(req, group_headers)
    finally:
        _active_dec()
        if gid:
            with _active_lock:
                left = _GROUP_ACTIVE.get(gid, 1) - 1
                if left > 0:
                    _GROUP_ACTIVE[gid] = left
                else:
                    _GROUP_ACTIVE.pop(gid, None)


def _speak_impl(req: SpeakReq, group_headers=None):
    vid = (req.voice_id or "").strip()
    ins = (req.instruct or "").strip()
    if req.adapter_id:
        if vid or ins:
            raise HTTPException(400, "adapter 与 voice_id/instruct 不能同时使用")
        return _adapter_speak(req, group_headers)
    if vid and ins:
        raise HTTPException(
            400, "qwen3-tts: voice_id（克隆）与 instruct（VoiceDesign 造音色）"
                 "不能同时使用；要克隆请去掉 instruct，要设计请去掉 voice_id")
    if vid:
        return _clone_speak(req, vid, group_headers)  # voice_id → 克隆（Base 子模型）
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
    r = _post("/api/tts/speak", payload, USER_KEY, timeout=1800,
              group_headers=group_headers)
    dt = time.time() - t0
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text[:400])
    return _audio_response(r.content, dt)


def _adapter_speak(req: SpeakReq, group_headers=None):
    """LoRA adapter 合成：BFF 负责加载/切换与 speaker embedding。"""
    payload = {"adapter_id": req.adapter_id, "text": req.text,
               "language": req.language if req.language != "auto" else "Auto",
               "max_new_tokens": 4096}
    t0 = time.time()
    r = _post("/api/tts/adapter_speak", payload, ADMIN_KEY, timeout=1800,
              bearer=True, group_headers=group_headers)
    dt = time.time() - t0
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text[:400])
    ad = r.headers.get("X-LoRA-Adapter") or req.adapter_id
    return _audio_response(r.content, dt, ad)


def _clone_speak(req: SpeakReq, voice_id: str, group_headers=None):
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
                         headers=_bff_headers(dispatched=True,
                                              group_headers=group_headers),
                         verify=CA, timeout=1800)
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
def design(req: dict, request: Request = None):
    group_headers = _group_headers_from_request(request)
    _active_inc()
    try:
        return _design_impl(req, group_headers)
    finally:
        _active_dec()


def _design_impl(req: dict, group_headers=None):
    description = (req.get("description") or req.get("instruct") or "").strip()
    if not description:
        raise HTTPException(400, "description 必填")
    payload = {"description": description,
               "sample_text": req.get("text") or "你好，这是根据文字描述生成的声音。",
               "language": req.get("language") or "Auto",
               "name": req.get("name") or "",
               "apikey": USER_KEY}
    r = _post("/api/tts/voices/design", payload, USER_KEY, timeout=1800,
              group_headers=group_headers)
    resp = JSONResponse(r.json(), status_code=r.status_code)
    resp.headers["X-Model-Used"] = "qwen3-tts"
    return resp


@app.post("/voices/clone")
async def clone(request: Request = None, file: UploadFile = File(...),
                name: str = Form(""), ref_text: str = Form("")):
    group_headers = _group_headers_from_request(request)
    data = await file.read()
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(400, "音频文件超过 20MB")
    r = requests.post(BFF + "/api/tts/voices/clone",
                      files={"ref_audio": (file.filename or "ref.wav", data)},
                      data={"name": name, "ref_text": ref_text, "apikey": USER_KEY},
                      headers=_bff_headers(
                          dispatched=bool(group_headers),
                          group_headers=group_headers),
                      verify=CA, timeout=120)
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
