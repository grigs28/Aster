"""统一 TTS 网关：管理 CosyVoice3 / IndexTTS2 / MOSS-TTS 三个 worker。

网关本身不加载 torch，只做进程管理和请求转发。
运行：
  /opt/conda3/envs/imagegen/bin/python -m tts_multi.gateway --port 5576
"""
import argparse
import hashlib
import os
import sqlite3
import subprocess
import threading
import time

import requests
import uvicorn
from fastapi import (Depends, FastAPI, HTTPException, Request,
                      UploadFile, File, Form)
from fastapi.responses import JSONResponse, Response

BASE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BASE)
PY_COSY = "/opt/conda3/envs/cosyvoice/bin/python"
PY_IDX = "/opt/vLLM/indextts-test/.venv/bin/python"
PY_MOSS = "/opt/conda3/envs/moss-tts/bin/python"

WORKERS = {
    "cosyvoice3": {
        "port": 5580, "py": PY_COSY,
        "mod": "tts_multi.workers.cosyvoice3_worker",
        "desc": "Fun-CosyVoice3-0.5B（阿里）：最快、最省显存，支持克隆+文字设计",
    },
    "indextts2": {
        "port": 5581, "py": PY_IDX,
        "mod": "tts_multi.workers.indextts2_worker",
        "desc": "IndexTTS2 1.5B（B站）：情绪/时长控制强，支持克隆",
    },
    "moss": {
        "port": 5582, "py": PY_MOSS,
        "mod": "tts_multi.workers.moss_worker",
        "desc": "MOSS-TTS-Local 1.7B（OpenMOSS）：长文本稳定，支持克隆",
    },
}

app = FastAPI(title="TTS Multi Gateway")
GATEWAY_KEY = os.environ.get("TTS_GATEWAY_KEY", "").strip()
IMAGEHUB_DB = os.environ.get("IMAGEHUB_DB", "/opt/vLLM/imagehub/imagehub.db")


def _key_role(raw):
    """返回 ImageHub API Key 的角色（enabled=1 才有效），否则 None。"""
    if not raw:
        return None
    h = hashlib.sha256(raw.encode()).hexdigest()
    try:
        con = sqlite3.connect(f"file:{IMAGEHUB_DB}?mode=ro", uri=True, timeout=2)
        try:
            row = con.execute(
                "SELECT enabled, role FROM api_keys WHERE key_hash=?", (h,)).fetchone()
        finally:
            con.close()
        if row and row[0]:
            return (row[1] or "user").lower()
    except Exception:
        pass
    return None


def _request_key(request: Request):
    key = (request.headers.get("x-api-key")
           or request.query_params.get("apikey") or "")
    if not key:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            key = auth[7:].strip()
    return key


def require_key(request: Request):
    """生成类接口：任意有效 ImageHub Key 或 TTS_GATEWAY_KEY。"""
    key = _request_key(request)
    if GATEWAY_KEY and key == GATEWAY_KEY:
        return
    if _key_role(key):
        return
    raise HTTPException(401, "API Key 无效")


def require_admin(request: Request):
    """管理类接口（load/unload/train）：admin Key 或 TTS_GATEWAY_KEY。"""
    key = _request_key(request)
    if GATEWAY_KEY and key == GATEWAY_KEY:
        return
    role = _key_role(key)
    if not role:
        raise HTTPException(401, "API Key 无效")
    if role != "admin":
        raise HTTPException(403, "需要 admin 权限")


_procs = {}
_load_lock = threading.Lock()


def _ensure_loaded(model):
    """单飞加载，且不驱逐其他驻留模型（切换模型需要 admin）。

    返回 "ok" | "busy"（其他模型已驻留）| "fail"。
    """
    if _alive(model):
        return "ok"
    with _load_lock:
        if _alive(model):
            return "ok"
        for m in WORKERS:
            if m != model and _alive(m):
                return "busy"
        if not _start_worker(model):
            return "fail"
        r = requests.post(_url(model, "/load"), timeout=TIMEOUT["load"])
        if r.status_code != 200:
            return "fail"
        _active["model"] = model
        return "ok"
_active: dict = {"model": None}

TIMEOUT = {"health": 5, "load": 900, "speak": 3600, "voices": 120, "train": 600}


def _url(model, path):
    return f"http://127.0.0.1:{WORKERS[model]['port']}{path}"


def _alive(model):
    try:
        r = requests.get(_url(model, "/health"), timeout=TIMEOUT["health"])
        return r.status_code == 200 and r.json().get("ok")
    except Exception:
        return False


def _start_worker(model, wait=120):
    if _alive(model):
        return True
    w = WORKERS[model]
    log = open(f"/tmp/tts_{model}.log", "ab")
    p = subprocess.Popen(
        [w["py"], "-m", w["mod"], "--port", str(w["port"])],
        cwd=REPO, stdout=log, stderr=log, start_new_session=True)
    _procs[model] = p
    t0 = time.time()
    while time.time() - t0 < wait:
        if _alive(model):
            return True
        if p.poll() is not None:
            return False
        time.sleep(1)
    return False


def _stop_worker(model, kill=False):
    p = _procs.pop(model, None)
    if p and p.poll() is None:
        if kill:
            p.kill()
        else:
            try:
                p.terminate()
                p.wait(timeout=20)
            except Exception:
                p.kill()
    if _alive(model):
        try:
            requests.post(_url(model, "/unload"), timeout=60)
        except Exception:
            pass


def _unload_all(except_model=None):
    for m in WORKERS:
        if m == except_model:
            continue
        if _alive(m):
            try:
                requests.post(_url(m, "/unload"), timeout=60)
            except Exception:
                pass


@app.get("/health")
def health():
    return {"ok": True, "active": _active["model"],
            "workers": {m: _alive(m) for m in WORKERS}}


@app.get("/api/models", dependencies=[Depends(require_key)])
def models():
    out = {}
    for m, w in WORKERS.items():
        info = {"port": w["port"], "desc": w["desc"], "running": _alive(m),
                "loaded": False}
        if info["running"]:
            try:
                h = requests.get(_url(m, "/health"), timeout=5).json()
                info["loaded"] = h.get("loaded", False)
                info["mem"] = h.get("mem")
            except Exception:
                pass
        out[m] = info
    return {"ok": True, "active": _active["model"], "models": out}


@app.post("/api/load", dependencies=[Depends(require_admin)])
def load(req: dict):
    model = (req.get("model") or "").strip()
    if model not in WORKERS:
        raise HTTPException(400, f"model 必须是 {list(WORKERS)}")
    _unload_all(except_model=model)
    if not _start_worker(model):
        raise HTTPException(503, f"{model} worker 启动失败，见 /tmp/tts_{model}.log")
    try:
        r = requests.post(_url(model, "/load"), timeout=TIMEOUT["load"])
    except Exception as e:
        raise HTTPException(503, f"{model} 加载失败: {e}")
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text)
    _active["model"] = model
    return r.json()


@app.post("/api/unload", dependencies=[Depends(require_admin)])
def unload(req: dict | None = None):
    model = (req or {}).get("model") or _active["model"]
    if model and model in WORKERS and _alive(model):
        r = requests.post(_url(model, "/unload"), timeout=120)
        _active["model"] = None
        return r.json()
    _unload_all()
    _active["model"] = None
    return {"ok": True}


@app.post("/api/speak", dependencies=[Depends(require_key)])
def speak(req: dict):
    model = (req.get("model") or _active["model"] or "").strip()
    if model not in WORKERS:
        raise HTTPException(400, "请先 POST /api/load，或在请求里指定 model")
    state = _ensure_loaded(model)
    if state == "busy":
        raise HTTPException(409, f"当前驻留的是 {_active['model']}，"
                                 f"切换模型需要 admin 调用 /api/load")
    if state != "ok":
        raise HTTPException(503, f"{model} 加载失败")
    try:
        r = requests.post(_url(model, "/speak"), json=req, timeout=TIMEOUT["speak"])
    except requests.Timeout:
        raise HTTPException(504, "推理超时")
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text)
    headers = {k: v for k, v in r.headers.items()
               if k.lower().startswith("x-")}
    return Response(content=r.content, media_type="audio/wav", headers=headers)


@app.post("/api/voices/clone", dependencies=[Depends(require_key)])
async def clone(file: UploadFile = File(...), name: str = Form(""),
                ref_text: str = Form(""), model: str = Form("")):
    m = (model or _active["model"] or "").strip()
    if m not in WORKERS:
        raise HTTPException(400, "请先 /api/load，或传 model 字段")
    if not _alive(m):
        raise HTTPException(503, f"{m} 未运行")
    data = await file.read()
    r = requests.post(_url(m, "/voices/clone"),
                      files={"file": (file.filename or "ref.wav", data)},
                      data={"name": name, "ref_text": ref_text}, timeout=120)
    return JSONResponse(r.json(), status_code=r.status_code)


@app.post("/api/voices/design", dependencies=[Depends(require_key)])
def design(req: dict):
    m = (req.get("model") or _active["model"] or "").strip()
    if m not in WORKERS:
        raise HTTPException(400, "请先 /api/load")
    if not _alive(m):
        raise HTTPException(503, f"{m} 未运行")
    r = requests.post(_url(m, "/voices/design"), json=req, timeout=1800)
    return JSONResponse(r.json(), status_code=r.status_code)


@app.get("/api/voices", dependencies=[Depends(require_key)])
def voices():
    m = _active["model"]
    if not m:
        # 音色库是共享目录，随便找一个运行中的 worker 即可
        for cand in WORKERS:
            if _alive(cand):
                m = cand
                break
    if not m:
        raise HTTPException(503, "没有运行中的 worker")
    r = requests.get(_url(m, "/voices"), timeout=60)
    return JSONResponse(r.json(), status_code=r.status_code)


@app.post("/api/train", dependencies=[Depends(require_admin)])
def train(req: dict):
    m = (req.get("model") or _active["model"] or "").strip()
    if m not in WORKERS:
        raise HTTPException(400, "请先 /api/load")
    r = requests.post(_url(m, "/train"), json=req, timeout=TIMEOUT["train"])
    return JSONResponse(r.json(), status_code=r.status_code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5576)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
