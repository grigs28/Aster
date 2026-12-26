"""3.6 对话压测路由（从 app.py 搬出）。"""
import json
import logging
import os
import threading
import time
import urllib.request

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

VLLM_CHAT = os.environ.get("VLLM_CHAT", "http://127.0.0.1:5563/v1/chat/completions")
VLLM_MODEL = os.environ.get("VLLM_MODEL", "qwen-3")
_s36 = {"running": False, "ok": 0, "err": 0, "start": 0, "conc": 4, "duration": 0}
_s36_stop = threading.Event()
_lock = threading.Lock()


class Stress36Req(BaseModel):
    conc: int = 4
    duration: int = 300


def _s36_worker():
    prompt = ("请详细解释大语言模型推理中的 KV 缓存、连续批处理与投机解码，并举例说明。") * 3
    payload = json.dumps({"model": VLLM_MODEL,
                          "messages": [{"role": "user", "content": prompt}],
                          "max_tokens": 256, "temperature": 0.8}).encode()
    while not _s36_stop.is_set():
        if _s36["duration"] and time.time() - _s36["start"] > _s36["duration"]:
            break
        try:
            req = urllib.request.Request(VLLM_CHAT, data=payload,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                r.read()
            with _lock:
                _s36["ok"] += 1
        except Exception:
            with _lock:
                _s36["err"] += 1
            time.sleep(1)


def _s36_monitor(logger=None):
    logger = logger or logging.getLogger("imagehub")
    while not _s36_stop.is_set():
        if _s36["duration"] and time.time() - _s36["start"] > _s36["duration"]:
            break
        time.sleep(1)
    _s36_stop.set()
    time.sleep(1)
    with _lock:
        _s36["running"] = False
    logger.info(f"3.6 压测结束 ok={_s36['ok']} err={_s36['err']}")


def build_router(require_admin, logger):
    router = APIRouter()

    @router.post("/api/stress36/start")
    def api_stress36_start(req: Stress36Req, request: Request):
        require_admin(request)
        global _s36
        if _s36["running"]:
            raise HTTPException(409, "压测正在进行中")
        _s36_stop.clear()
        with _lock:
            _s36 = {"running": True, "ok": 0, "err": 0, "start": time.time(),
                    "conc": max(1, min(req.conc, 32)),
                    "duration": max(0, req.duration)}
        for _ in range(_s36["conc"]):
            threading.Thread(target=_s36_worker, daemon=True).start()
        threading.Thread(target=_s36_monitor, args=(logger,),
                         daemon=True).start()
        logger.info(
            f"3.6 压测开始 conc={_s36['conc']} duration={_s36['duration']}s")
        return {"ok": True, **_s36}

    @router.post("/api/stress36/stop")
    def api_stress36_stop(request: Request):
        require_admin(request)
        _s36_stop.set()
        with _lock:
            _s36["running"] = False
        return {"ok": True, **_s36}

    @router.get("/api/stress36/status")
    def api_stress36_status():
        d = dict(_s36)
        d["elapsed"] = round(time.time() - d["start"], 0) if d["start"] else 0
        return d

    return router
