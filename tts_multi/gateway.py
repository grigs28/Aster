"""统一 TTS 网关：管理 CosyVoice3 / IndexTTS2 / MOSS-TTS worker 池。

每个模型按 settings.json 的 tts_models 配置（{gpu: worker数}）启动多个 worker，
每个 worker 绑定一张 GPU，请求在模型池内轮询。

运行：
  /opt/conda3/envs/imagegen/bin/python -m tts_multi.gateway --port 5576
"""
import argparse
import contextlib
import hashlib
import json
import os
import re
import signal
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
SETTINGS_FILE = os.environ.get("IMAGEHUB_SETTINGS", "/opt/vLLM/imagehub/settings.json")

WORKERS = {
    "cosyvoice3": {
        "port": 5580, "py": PY_COSY,
        "mod": "tts_multi.workers.cosyvoice3_worker",
        "desc": "Fun-CosyVoice3-0.5B（阿里）：最快、最省显存，支持克隆+文字设计",
    },
    "indextts2": {
        "port": 5650, "py": PY_IDX,
        "mod": "tts_multi.workers.indextts2_worker",
        "desc": "IndexTTS2 1.5B（B站）：情绪/时长控制强，支持克隆",
    },
    "moss": {
        "port": 5720, "py": PY_MOSS,
        "mod": "tts_multi.workers.moss_worker",
        "desc": "MOSS-TTS-Local 1.7B（OpenMOSS）：长文本稳定，支持克隆",
    },
    "moss-vg": {
        "port": 5800, "py": PY_MOSS,
        "mod": "tts_multi.workers.moss_voicegen_worker",
        "desc": "MOSS-VoiceGenerator 1.7B：文字描述生成音色（设计层），显存约 22G",
    },
}

app = FastAPI(title="TTS Multi Gateway")
GATEWAY_KEY = os.environ.get("TTS_GATEWAY_KEY", "").strip()
IMAGEHUB_DB = os.environ.get("IMAGEHUB_DB", "/opt/vLLM/imagehub/imagehub.db")

_procs = {}          # (model, port) -> Popen
_rr = {}             # model -> round-robin 计数
_pool_lock = threading.RLock()
_fallback_cond = threading.Condition()
_fallback_state = {"loading": False}
def _sched_params():
    """排队上限 / 排队超时 / 切换防抖（与 ImageHub settings 一致）。"""
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            d = json.load(f)
        return (max(1, int(d.get("queue_limit") or 500)),
                max(1, int(d.get("queue_timeout") or 600)),
                max(0, int(d.get("switch_debounce_ms") or 300)))
    except Exception:
        return 500, 600, 300


_waiting_lock = threading.Lock()
_waiting = {"n": 0}


def _active_on(model):
    n = 0
    for w in _alive_workers(model):
        try:
            h = requests.get(_url(w["port"], "/health"), timeout=5).json()
            n += int(h.get("active") or 0)
        except Exception:
            pass
    return n


def _wait_idle(except_model, timeout):
    """等其他模型在途请求归零（ImageHub active==0 语义），超时返回 False。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        busy = False
        for other in WORKERS:
            if other == except_model:
                continue
            if _active_on(other) > 0:
                busy = True
                break
        if not busy:
            return True
        time.sleep(1)
    return False


_switch_locks_guard = threading.Lock()
_switch_locks = {}


def _gpu_switch_lock(g):
    with _switch_locks_guard:
        return _switch_locks.setdefault(int(g), threading.Lock())

TIMEOUT = {"health": 5, "load": 900, "speak": 3600, "voices": 120, "train": 600}

# 每个 worker 的显存需求（MiB 估算，含余量）
MODEL_MEM = {"cosyvoice3": 6000, "indextts2": 11000, "moss": 16000,
             "moss-vg": 17000}


def _free_mem(idx=0):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(idx), "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"], text=True)
        return int(out.strip())
    except Exception:
        return None


def _free_mem_for(gpus):
    vals = [_free_mem(g) for g in gpus]
    if any(v is None for v in vals):
        return None
    return min(vals)


def _wait_free_for(gpus, need, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        free = _free_mem_for(gpus)
        if free is None or free >= need:
            return free is not None
        time.sleep(1)
    free = _free_mem_for(gpus)
    return free is not None and free >= need


@contextlib.contextmanager
def _with_switch_locks(model):
    """获取该模型切换涉及的全部 GPU 锁（目标 + 可能被驱逐模型），排序获取防死锁。"""
    gpus = set()
    for w in _pool(model):
        gpus.update(w["gpus"])
    for other in WORKERS:
        if other != model:
            for w in _pool(other):
                gpus.update(w["gpus"])
    locks = [_gpu_switch_lock(g) for g in sorted(gpus)]
    acquired = []
    try:
        for lk in locks:
            if not lk.acquire(timeout=180):
                raise TimeoutError("switch lock busy")
            acquired.append(lk)
        yield
    finally:
        for lk in reversed(acquired):
            lk.release()


def _ensure_worker(model):
    """只确保 worker 进程存活（不加载模型），用于 clone 这类不需要推理的操作。"""
    workers = _alive_workers(model)
    if workers:
        return workers[0]
    pool = _pool(model)
    if not pool:
        return None
    if not _start(model, pool[0]):
        return None
    return pool[0]


def _switch_model(model):
    """ImageHub 语义：可插队、等其他模型跑完再切、排队上限/超时/防抖。

    返回 "ok" | "full"(429) | "timeout"(504) | "fail"(503)。
    """
    need = MODEL_MEM.get(model, 8000)
    if _loaded_workers(model):
        return "ok"                       # 已加载直接服务（插队）
    pool = _pool(model)
    if not pool:
        return "fail"
    limit, timeout, debounce = _sched_params()
    with _waiting_lock:
        if _waiting["n"] >= limit:
            return "full"
        _waiting["n"] += 1
    try:
        if not _wait_idle(model, timeout):
            return "timeout"
        if debounce > 0:
            time.sleep(debounce / 1000.0)
        try:
            with _with_switch_locks(model):
                if _loaded_workers(model):
                    return "ok"
                gpus = pool[0]["gpus"]
                if _free_mem_for(gpus) is None:
                    return "fail"
                for other in WORKERS:
                    if other != model and _alive_workers(other):
                        _unload_model(other, hard=True)
                if not _wait_free_for(gpus, need, 120):
                    return "fail"
                return "ok" if _ensure_model(model) else "fail"
        except TimeoutError:
            return "ok" if _loaded_workers(model) else "fail"
    finally:
        with _waiting_lock:
            _waiting["n"] -= 1


# ── 鉴权 ──────────────────────────────────────────────────────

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
    key = _request_key(request)
    if GATEWAY_KEY and key == GATEWAY_KEY:
        return
    if _key_role(key):
        return
    raise HTTPException(401, "API Key 无效")


def require_admin(request: Request):
    key = _request_key(request)
    if GATEWAY_KEY and key == GATEWAY_KEY:
        return
    role = _key_role(key)
    if not role:
        raise HTTPException(401, "API Key 无效")
    if role != "admin":
        raise HTTPException(403, "需要 admin 权限")


# ── 配置与 worker 池 ──────────────────────────────────────────

def _tts_models_cfg():
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            d = json.load(f)
        tm = d.get("tts_models") or {}
        return {m: tm.get(m) or {} for m in WORKERS}
    except Exception:
        return {m: {} for m in WORKERS}


def _next_base(model):
    """下一个模型的端口基址（保证 worker 端口不越界）。"""
    names = list(WORKERS)
    idx = names.index(model)
    if idx + 1 < len(names):
        return WORKERS[names[idx + 1]]["port"]
    return 65535


def _pool(model):
    """[{port, gpus}]，来自 settings 的 {gpus: [...], cards: k}。

    cards = 每个 worker 需要的 GPU 数；实例数 = len(gpus) // cards。
    例：gpus=[0,1,2,3], cards=2 -> 2 个 worker，分别用 [0,1] 和 [2,3]。
    兼容旧格式 {gpu: n}（取第一个非零项）。
    """
    cfg = _tts_models_cfg().get(model) or {}
    base = WORKERS[model]["port"]
    if "gpus" in cfg or "cards" in cfg or "instances" in cfg:
        gpus = [int(g) for g in (cfg.get("gpus") or [])]
        cards = int(cfg.get("cards") or 1)
        workers = int(cfg.get("workers") or 0)
        if not gpus or cards < 1 or cards > len(gpus) or workers <= 0:
            return []
        if workers > 64 or base + workers > _next_base(model):
            return []
        out = []
        for i in range(workers):
            start = (i * cards) % len(gpus)
            slot = [gpus[(start + j) % len(gpus)] for j in range(cards)]
            out.append({"port": base + i, "gpus": slot})
        return out
    items = []
    for k, v in cfg.items():
        try:
            items.append((int(k), int(v)))
        except (TypeError, ValueError):
            continue
    items = [(g, n) for g, n in sorted(items) if n > 0]
    if not items:
        return []
    return [{"port": base + i, "gpus": [items[0][0]]}
            for i in range(items[0][1])]


def _url(port, path):
    return f"http://127.0.0.1:{port}{path}"


def _alive_port(port, model=None):
    try:
        r = requests.get(_url(port, "/health"), timeout=TIMEOUT["health"])
        if r.status_code != 200:
            return False
        data = r.json()
        if not data.get("ok"):
            return False
        if model is not None and data.get("model") != model:
            return False
        return True
    except Exception:
        return False


def _alive_workers(model):
    return [w for w in _pool(model) if _alive_port(w["port"], model)]


def _is_loaded(port, model):
    try:
        r = requests.get(_url(port, "/health"), timeout=5)
        d = r.json()
        return bool(d.get("ok") and d.get("model") == model and d.get("loaded"))
    except Exception:
        return False


def _loaded_workers(model):
    return [w for w in _pool(model) if _is_loaded(w["port"], model)]


def _start(model, w):
    key = (model, w["port"])
    with _pool_lock:
        p = _procs.get(key)
        if p is not None and p.poll() is None:
            return True
    info = WORKERS[model]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in w["gpus"])
    log = open(f"/tmp/tts_{model}_{w['port']}.log", "ab")
    p = subprocess.Popen(
        [info["py"], "-m", info["mod"], "--port", str(w["port"])],
        cwd=REPO, env=env, stdout=log, stderr=log, start_new_session=True)
    with _pool_lock:
        _procs[key] = p
    t0 = time.time()
    while time.time() - t0 < 120:
        if _alive_port(w["port"], model):
            return True
        if p.poll() is not None:
            return False
        time.sleep(1)
    return False


def _ensure_model(model):
    """确保该模型的池中 worker 全部启动并加载模型。返回是否可用。"""
    pool = _pool(model)
    if not pool:
        return False
    with _pool_lock:
        ok = False
        for w in pool:
            if not _alive_port(w["port"]):
                if not _start(model, w):
                    continue
            try:
                r = requests.post(_url(w["port"], "/load"), timeout=TIMEOUT["load"])
                if r.status_code == 200:
                    ok = True
            except Exception:
                pass
        return ok


def _pick_worker(model):
    """在已加载模型的 worker 中轮询。"""
    workers = _loaded_workers(model)
    if not workers:
        return None
    i = _rr.get(model, 0)
    _rr[model] = i + 1
    return workers[i % len(workers)]


def _kill_port(port):
    """按端口杀 tts_multi worker 进程（校验 cmdline 与 UID，避免误杀）。"""
    try:
        out = subprocess.check_output(
            ["ss", "-H", "-lntp"], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return
    uid = os.getuid()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            if int(parts[3].rsplit(":", 1)[1]) != int(port):
                continue
        except (ValueError, IndexError):
            continue
        m = re.search(r"pid=(\d+)", line)
        if not m:
            continue
        pid = int(m.group(1))
        try:
            pidfd = os.pidfd_open(pid)
        except (AttributeError, OSError):
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().decode("utf-8", "ignore")
            if "tts_multi.workers" not in cmd:
                continue
            if os.stat(f"/proc/{pid}").st_uid != uid:
                continue
            signal.pidfd_send_signal(pidfd, signal.SIGTERM)
        except Exception:
            continue
        finally:
            try:
                os.close(pidfd)
            except Exception:
                pass


def _unload_model(model, hard=False):
    for w in _pool(model):
        if _alive_port(w["port"]):
            try:
                requests.post(_url(w["port"], "/unload"), timeout=120)
            except Exception:
                pass
    if hard:
        # 进程退出才能保证 CUDA 上下文释放（模型对象残留时 empty_cache 不够）
        with _pool_lock:
            procs = [(k, _procs.pop(k)) for k in list(_procs) if k[0] == model]
        for _, p in procs:
            if p is not None and p.poll() is None:
                try:
                    p.terminate()
                    p.wait(timeout=20)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
        # 兜底：按端口找 PID（gateway 重启后 _procs 可能不含旧进程）
        for w in _pool(model):
            _kill_port(w["port"])


# ── 接口 ──────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"ok": True, "workers": {m: len(_alive_workers(m)) for m in WORKERS}}


@app.get("/api/models", dependencies=[Depends(require_key)])
def models():
    out = {}
    for m, info in WORKERS.items():
        pool = _pool(m)
        alive = _alive_workers(m)
        out[m] = {
            "desc": info["desc"],
            "configured": len(pool),
            "running": len(alive),
            "workers": [{"port": w["port"], "gpus": w["gpus"],
                         "alive": w["port"] in [a["port"] for a in alive]}
                        for w in pool],
        }
    return {"ok": True, "models": out}


@app.post("/api/load", dependencies=[Depends(require_admin)])
def load(req: dict):
    model = (req.get("model") or "").strip()
    if model not in WORKERS:
        raise HTTPException(400, f"model 必须是 {list(WORKERS)}")
    if not _pool(model):
        raise HTTPException(409, f"{model} 未在 settings.json 的 tts_models 中配置并发数")
    if not _switch_model(model):
        raise HTTPException(503, f"{model} 加载失败（显存不足或服务异常），见 /tmp/tts_{model}_*.log")
    return {"ok": True, "workers": len(_alive_workers(model))}


@app.post("/api/unload", dependencies=[Depends(require_admin)])
def unload(req: dict | None = None):
    model = (req or {}).get("model") or ""
    if model and model in WORKERS:
        try:
            with _with_switch_locks(model):
                _unload_model(model)
        except TimeoutError:
            raise HTTPException(503, "切换锁繁忙，请重试")
        return {"ok": True}
    for m in WORKERS:
        _unload_model(m)
    return {"ok": True}


@app.post("/api/speak", dependencies=[Depends(require_key)])
def speak(req: dict):
    model = (req.get("model") or "").strip()
    if model not in WORKERS:
        raise HTTPException(400, f"model 必须是 {list(WORKERS)}")
    if not _pool(model):
        raise HTTPException(409, f"{model} 未配置并发数（settings.json tts_models）")
    state = _switch_model(model)
    if state == "full":
        raise HTTPException(429, "TTS 排队已满，请稍后重试")
    if state == "timeout":
        raise HTTPException(504, "TTS 排队超时（等待其他模型任务结束）")
    if state != "ok":
        raise HTTPException(503, f"{model} 加载失败（显存不足或服务异常）")
    w = _pick_worker(model)
    if w is None:
        raise HTTPException(503, f"{model} 无可用 worker")
    try:
        r = requests.post(_url(w["port"], "/speak"), json=req,
                          timeout=TIMEOUT["speak"])
    except requests.Timeout:
        raise HTTPException(504, "推理超时")
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text)
    headers = {k: v for k, v in r.headers.items() if k.lower().startswith("x-")}
    return Response(content=r.content, media_type="audio/wav", headers=headers)


@app.post("/api/voices/clone", dependencies=[Depends(require_key)])
async def clone(file: UploadFile = File(...), name: str = Form(""),
                ref_text: str = Form(""), model: str = Form("")):
    m = (model or "").strip()
    if m not in WORKERS:
        raise HTTPException(400, f"model 必须是 {list(WORKERS)}")
    w = _ensure_worker(m)
    if w is None:
        raise HTTPException(503, f"{m} worker 不可用")
    data = await file.read()
    r = requests.post(_url(w["port"], "/voices/clone"),
                      files={"file": (file.filename or "ref.wav", data)},
                      data={"name": name, "ref_text": ref_text}, timeout=120)
    return JSONResponse(r.json(), status_code=r.status_code)


def _tts_fallback():
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            return (json.load(f).get("tts_fallback") or "").strip()
    except Exception:
        return ""


def _design_with(model, req):
    """在指定模型上执行设计；返回 Response 或 None（表示应尝试兜底）。"""
    if not _pool(model):
        return None
    state = _switch_model(model)
    if state == "full":
        raise HTTPException(429, "TTS 排队已满，请稍后重试")
    if state == "timeout":
        raise HTTPException(504, "TTS 排队超时")
    if state != "ok":
        return None
    w = _pick_worker(model)
    if w is None:
        return None
    req2 = dict(req)
    req2["model"] = model
    r = requests.post(_url(w["port"], "/voices/design"), json=req2, timeout=1800)
    if r.status_code in (501, 503):
        try:
            detail = r.json().get("detail")
        except Exception:
            detail = None
        resp = JSONResponse({"detail": detail or "设计后端暂不可用"},
                            status_code=r.status_code)
        resp.headers["X-Model-Used"] = model
        return resp
    resp = JSONResponse(r.json(), status_code=r.status_code)
    resp.headers["X-Model-Used"] = model
    return resp


def _ensure_fallback_loaded(fb):
    """加载兜底模型：Condition 原子单飞，等待有硬超时，网络 I/O 一律在锁外。"""
    if _alive_workers(fb):
        return True
    deadline = time.monotonic() + 300
    with _fallback_cond:
        while _fallback_state["loading"]:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            _fallback_cond.wait(timeout=remaining)
        _fallback_state["loading"] = True
    try:
        if _alive_workers(fb):
            return True
        ok = _switch_model(fb) == "ok"
    finally:
        with _fallback_cond:
            _fallback_state["loading"] = False
            _fallback_cond.notify_all()
    return ok


def _fallback_design(m, req):
    """兜底：未加载时先卸载其他驻留模型腾显存，再加载兜底（用户确认的方案 A）。"""
    fb = _tts_fallback()
    if fb and fb != m and fb in WORKERS:
        if not _ensure_fallback_loaded(fb):
            return None
        w = _pick_worker(fb)
        if w is None:
            return None
        req2 = dict(req)
        req2["model"] = fb
        r = requests.post(_url(w["port"], "/voices/design"), json=req2, timeout=1800)
        if r.status_code == 200:
            resp = JSONResponse(r.json(), status_code=200)
            resp.headers["X-Model-Used"] = fb
            resp.headers["X-Model-Requested"] = m
            return resp
    return None


DESIGN_CAPABLE = {"cosyvoice3", "moss-vg"}


@app.post("/api/voices/design", dependencies=[Depends(require_key)])
def design(req: dict):
    m = (req.get("model") or "").strip()
    if m not in WORKERS:
        raise HTTPException(400, f"model 必须是 {list(WORKERS)}")
    if m not in DESIGN_CAPABLE:
        fb = _fallback_design(m, req)
        if fb is not None:
            return fb
        raise HTTPException(
            501, f"{m} 不支持音色设计；兜底模型（tts_fallback）未加载，请管理员预热"
                 f"（支持设计的模型：{sorted(DESIGN_CAPABLE)}）")
    first = _design_with(m, req)
    if first is not None and first.status_code == 200:
        first.headers["X-Model-Requested"] = m
        return first
    fb = _fallback_design(m, req)
    if fb is not None:
        return fb
    if first is not None:
        return first
    raise HTTPException(503, f"{m} 加载失败")


@app.get("/api/voices", dependencies=[Depends(require_key)])
def voices():
    for m in WORKERS:
        if _alive_workers(m):
            w = _pick_worker(m)
            if w is None:
                continue
            r = requests.get(_url(w["port"], "/voices"), timeout=60)
            return JSONResponse(r.json(), status_code=r.status_code)
    raise HTTPException(503, "没有运行中的 worker")


@app.post("/api/train", dependencies=[Depends(require_admin)])
def train(req: dict):
    m = (req.get("model") or "").strip()
    if m not in WORKERS:
        raise HTTPException(400, f"model 必须是 {list(WORKERS)}")
    state = _switch_model(m)
    if state == "full":
        raise HTTPException(429, "TTS 排队已满，请稍后重试")
    if state == "timeout":
        raise HTTPException(504, "TTS 排队超时")
    if state != "ok":
        raise HTTPException(503, f"{m} 加载失败")
    w = _pick_worker(m)
    if w is None:
        raise HTTPException(503, f"{m} 无可用 worker")
    r = requests.post(_url(w["port"], "/train"), json=req, timeout=TIMEOUT["train"])
    return JSONResponse(r.json(), status_code=r.status_code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5576)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
