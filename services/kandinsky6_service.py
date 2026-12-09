"""Kandinsky 6.0 Lite 文生视频 + 44kHz 音频服务（diffusers）。

- 与 Tela 相同的异步接口：POST /v1/videos → GET /v1/videos/{id} → GET /v1/videos/{id}/content
- 模型：kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers（3B，蒸馏 10 步，MIT）
- 单卡 + CPU offload；24GB 3090 可跑 480×864 / 5 秒

运行：
  CUDA_VISIBLE_DEVICES=1 KANDINSKY_MODEL_DIR=/opt/kandinsky6-lite \
  /opt/conda3/envs/imagegen/bin/python -m uvicorn services.kandinsky6_service:app \
    --host 127.0.0.1 --port 5574
"""
import hashlib
import hmac
import os
import threading
import time
import uuid
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

MODEL_DIR = os.environ.get("KANDINSKY_MODEL_DIR", "/opt/kandinsky6-lite")
OUT_DIR = os.environ.get("KANDINSKY_OUT", "/tmp/kandinsky6_out")
TOKEN = os.environ.get("K6_TOKEN", "")
os.makedirs(OUT_DIR, exist_ok=True)


def _check(request: Request):
    """内部令牌；未配置时只依赖回环绑定。"""
    if TOKEN and request.headers.get("x-k6-token") != TOKEN:
        raise HTTPException(401, "需要内部令牌")

app = FastAPI(title="Kandinsky 6 Lite")
_load_lock = threading.Lock()
_gen_lock = threading.Lock()
_state = {"pipe": None, "ready": False, "load_s": 0.0, "error": ""}
_jobs = {}
_jobs_lock = threading.Lock()


def _mem():
    try:
        import subprocess
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4).stdout.strip()
        return int(out.split()[0]) if out else 0
    except Exception:
        return 0


def _set(job_id, **kw):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job:
            job.update(kw)


def _load():
    with _load_lock:
        if _state["ready"]:
            return
        from diffusers import Kandinsky6TI2VAPipeline
        t0 = time.time()
        pipe = Kandinsky6TI2VAPipeline.from_pretrained(
            MODEL_DIR, torch_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()
        try:
            pipe.vae.enable_tiling()
        except Exception:
            pass
        _state.update(pipe=pipe, ready=True,
                      load_s=round(time.time() - t0, 1), error="")


class VideoReq(BaseModel):
    prompt: str = ""
    size: str = "480x864"
    seconds: float = 5.0
    audio: str = "generate"
    seed: Optional[int] = None


@app.get("/health")
def health(request: Request):
    # 挑战-响应：只对本次 nonce 返回 HMAC，静态截图无法重放
    nonce = request.headers.get("x-k6-nonce", "")
    sig = ""
    if TOKEN and nonce:
        sig = hmac.new(TOKEN.encode(), b"k6-health:" + nonce.encode(),
                       hashlib.sha256).hexdigest()
    return {"ok": True, "ready": _state["ready"],
            "model": "kandinsky6-lite", "mem": _mem(),
            "load_s": _state["load_s"], "error": _state["error"],
            "auth": sig}


@app.post("/load")
def load(request: Request):
    _check(request)
    try:
        _load()
    except Exception as e:
        _state["error"] = str(e)[:300]
        raise HTTPException(503, f"Kandinsky 6 加载失败: {e}")
    return {"ok": True, "load_s": _state["load_s"], "mem": _mem()}


def _generate(job_id, req):
    try:
        _set(job_id, status="running", progress=5)
        _load()
        pipe = _state["pipe"]
        try:
            w, h = [int(x) for x in req.size.lower().split("x")]
        except Exception:
            raise ValueError("size 必须是 宽x高")
        if not (256 <= w <= 1024 and 256 <= h <= 1024):
            raise ValueError("宽高需在 256~1024")
        if w % 16 or h % 16:
            raise ValueError("宽高必须是 16 的倍数")
        secs = max(1.0, min(5.0, float(req.seconds or 5)))
        # 帧数需满足 1 + k*4
        frames = 1 + max(4, int(round((secs * 24) / 4)) * 4)
        if w * h * frames > 400_000_000:
            raise ValueError("分辨率×帧数过大")
        _set(job_id, progress=10)
        gen = None
        if req.seed is not None:
            gen = torch.Generator("cpu").manual_seed(int(req.seed))
        with _gen_lock:
            out = pipe(
                prompt=req.prompt,
                height=h,
                width=w,
                num_frames=frames,
                num_inference_steps=10,
                guidance_scale=1.0,
                sample_audio=(req.audio != "none"),
                generator=gen,
            )
        _set(job_id, progress=90)
        from diffusers.utils import encode_video
        path = os.path.join(OUT_DIR, f"k6_{job_id}.mp4")
        audio = None
        if req.audio != "none":
            a = getattr(out, "audio", None)
            if isinstance(a, (list, tuple)):
                a = a[0] if len(a) else None
            # 不能对 tensor 做布尔判断；按维度补 batch 维
            if a is not None and torch.is_tensor(a) and a.ndim == 2:
                a = a.unsqueeze(0)
            audio = a
        encode_video(out.frames[0], fps=24, output_path=path, audio=audio,
                     audio_sample_rate=pipe.audio_sample_rate)
        _set(job_id, status="completed", progress=100, file=path,
             duration=round(time.time() - _jobs[job_id]["t0"], 1),
             frames=frames, size=f"{w}x{h}", seconds=secs)
    except Exception as e:
        _set(job_id, status="failed", error=str(e)[:500],
             duration=round(time.time() - _jobs[job_id]["t0"], 1))
    finally:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


@app.post("/v1/videos")
def create_video(req: VideoReq, request: Request):
    _check(request)
    if not (req.prompt or "").strip():
        raise HTTPException(400, "prompt 不能为空")
    if len(req.prompt) > 6000:
        raise HTTPException(400, "prompt 不能超过 6000 字")
    if req.audio not in ("generate", "none", "forced"):
        raise HTTPException(400, "audio 只能是 generate/none")
    jid = uuid.uuid4().hex[:12]
    with _jobs_lock:
        _jobs[jid] = {"id": jid, "status": "queued", "progress": 0,
                      "t0": time.time(), "file": None, "error": ""}
    threading.Thread(target=_generate, args=(jid, req), daemon=True).start()
    return {"id": jid, "status": "queued"}


@app.get("/v1/videos/{job_id}")
def video_status(job_id: str, request: Request):
    _check(request)
    with _jobs_lock:
        job = dict(_jobs.get(job_id) or {})
    if not job:
        raise HTTPException(404, "任务不存在")
    job.pop("t0", None)
    job.pop("file", None)          # 不暴露服务器绝对路径
    err = job.get("error") or ""
    if err:
        job["error"] = (err.replace(OUT_DIR, "<out>")
                           .replace(MODEL_DIR, "<model>"))[:300]
    return job


@app.get("/v1/videos/{job_id}/content")
def video_content(job_id: str, request: Request):
    _check(request)
    with _jobs_lock:
        job = dict(_jobs.get(job_id) or {})
    if job.get("status") != "completed" or not job.get("file"):
        raise HTTPException(409, "视频尚未完成")
    if not os.path.isfile(job["file"]):
        raise HTTPException(404, "视频文件不存在")
    return FileResponse(job["file"], media_type="video/mp4",
                        filename=os.path.basename(job["file"]))


@app.delete("/v1/videos/{job_id}")
def video_delete(job_id: str, request: Request):
    _check(request)
    with _jobs_lock:
        job = _jobs.pop(job_id, None)
    if job and job.get("file"):
        try:
            os.unlink(job["file"])
        except OSError:
            pass
    return {"ok": True}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5574)
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
