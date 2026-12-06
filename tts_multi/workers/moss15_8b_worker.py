"""MOSS-TTS-v1.5 8B（GGUF q8_0，audio.cpp）worker。

本 worker 不直接跑推理：管理一个常驻 audiocpp_server 子进程（OpenAI 风格
POST /v1/audio/speech），负责其生命周期与请求转发。
模型：8B delay-pattern + MOSS-Audio-Tokenizer v1，24 kHz 单声道，中英克隆。

运行：
  python -m tts_multi.workers.moss15_8b_worker --port 5920
"""
import argparse
import io
import json
import os
import re
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import requests
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import Response
from pydantic import BaseModel, Field

from tts_multi.common import (gpu_mem, save_voice, load_voice, list_voices,
                              delete_voice, safe_kill, clean_language)

SERVER_BIN = os.environ.get("AUDIOCPP_SERVER",
                            "/opt/vLLM/audiocpp/build/bin/audiocpp_server")
GGUF = os.environ.get(
    "MOSS15_8B_GGUF",
    "/opt/models/OpenMOSS/MOSS-TTS-v1.5-GGUF/moss_tts_v15_q8_0_codec_f16.gguf")
SRV_PORT = int(os.environ.get("MOSS15_8B_SRV_PORT", "5921"))
RUN_DIR = os.path.join(os.path.expanduser("~"), ".cache", "tts_multi")
os.makedirs(RUN_DIR, mode=0o700, exist_ok=True)   # 私有目录，防 /tmp 预置 symlink
CFG_PATH = os.path.join(RUN_DIR, f"audiocpp_moss15_8b_{SRV_PORT}.json")
LOG_PATH = os.path.join(RUN_DIR, f"audiocpp_moss15_8b_{SRV_PORT}.log")
MAX_FRAMES = 7500                                 # 时长上限：12.5 帧/s ≈ 600 秒
DEFAULT_REF = "/opt/vLLM/cosyvoice-test/CosyVoice/asset/zero_shot_prompt.wav"

app = FastAPI(title="MOSS-TTS v1.5 8B GGUF Worker")
_lock = threading.Lock()
_active_count = {"n": 0}
_active_lock = threading.Lock()
_state = {"proc": None, "loaded": False}


def _active_inc():
    with _active_lock:
        _active_count["n"] += 1


def _active_dec():
    with _active_lock:
        _active_count["n"] -= 1


class SpeakReq(BaseModel):
    text: str = Field(..., max_length=20000)
    language: str = Field("auto", max_length=64)
    speaker: str = ""
    voice_id: str = ""
    instruct: str = ""
    tokens: int = 0


def _srv(path):
    return f"http://127.0.0.1:{SRV_PORT}{path}"


def _srv_up():
    try:
        r = requests.get(_srv("/health"), timeout=3)
        return r.status_code == 200 and r.json().get("status") == "ok"
    except Exception:
        return False


def _ensure_server():
    """确保 audio.cpp server 常驻（启动即加载模型，lazy_load=false）。"""
    if _srv_up():
        return True                       # 已有 server 在跑（含 worker 重启后接管）
    p = _state["proc"]
    if p is None or p.poll() is not None:
        cfg = {
            "host": "127.0.0.1", "port": SRV_PORT, "backend": "cuda", "device": 0,
            "threads": 4, "lazy_load": False, "max_loaded_models": 1,
            "idle_unload_ms": 0,
            "models": [{
                "id": "moss15-8b", "family": "moss_tts_v15", "path": GGUF,
                "task": "clon", "mode": "offline",
            }],
        }
        with open(CFG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        log = open(LOG_PATH, "ab")
        _state["proc"] = subprocess.Popen(
            [SERVER_BIN, "--config", CFG_PATH, "--log"],
            cwd=os.path.dirname(os.path.dirname(os.path.dirname(SERVER_BIN))),
            stdout=log, stderr=log, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 60:
        if _srv_up():
            return True
        time.sleep(1)
    return False


@app.get("/health")
def health():
    return {"ok": True, "model": "moss15-8b", "loaded": _state["loaded"],
            "mem": gpu_mem(), "active": _active_count["n"]}


@app.post("/load")
def load():
    with _lock:
        if _state["loaded"] and _srv_up():
            return {"ok": True, "already": True, "mem": gpu_mem(),
                    "active": _active_count["n"]}
        if not _ensure_server():
            raise HTTPException(503, "audio.cpp server 启动失败，见 /tmp/audiocpp_moss15_8b.log")
        # server 的 eager 配置只注册条目；用一次短合成真实触发加载并验证全链路
        t0 = time.time()
        r = requests.post(_srv("/v1/audio/speech"),
                          json={"model": "moss15-8b", "input": "预热",
                                "voice_ref": DEFAULT_REF,
                                "options": {"duration_frames": 120}}, timeout=300)
        if r.status_code != 200:
            raise HTTPException(503, f"模型加载失败: {r.text[:300]}")
        _state["loaded"] = True
        return {"ok": True, "load_s": round(time.time() - t0, 2), "mem": gpu_mem()}


_OOM_LINE_RES = (
    re.compile(rb"^ggml_backend_cuda_buffer_type_alloc_buffer:.*cudamalloc failed: out of memory",
               re.I | re.M),
    re.compile(rb"^alloc_tensor_range: failed to allocate cuda0 buffer", re.I | re.M),
)
_last_restart = {"t": 0.0}
RESTART_MIN_INTERVAL = 60.0


def _log_size():
    try:
        return os.path.getsize(LOG_PATH)
    except OSError:
        return 0


def _log_oom_since(off):
    """读本次请求新增日志，只认 ggml 行首签名；分块流式扫描（每块 1MB），
    最多扫 32MB；超过时同时扫起点段与结尾段，不对整段做拼接。"""
    try:
        size = os.path.getsize(LOG_PATH)
        start = max(0, off)
        if size <= start:
            return False
        limit = 32 * 1024 * 1024

        def scan_at(pos, n):
            prev = b""
            remaining = max(0, n)
            with open(LOG_PATH, "rb") as f:
                f.seek(pos)
                while remaining > 0:
                    chunk = f.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    buf = prev + chunk
                    if any(r.search(buf) for r in _OOM_LINE_RES):
                        return True
                    prev = chunk[-512:]
                    remaining -= len(chunk)
            return False

        if scan_at(start, min(size - start, limit)):
            return True
        if size - start > limit:
            return scan_at(max(start, size - limit), limit)
        return False
    except Exception:
        return False


def _oom_response(r, log_off):
    """仅当 5xx 且本次请求期间 server 日志出现 CUDA 分配失败时判定 OOM。
    不使用响应体或请求参数（可被输入影响），也不扫描旧日志。"""
    return r.status_code in (500, 503) and _log_oom_since(log_off)


def _restart_server():
    """OOM 后彻底重启 audio.cpp server。全程持 _lock，并限制重启频率。"""
    with _lock:
        now = time.time()
        if now - _last_restart["t"] < RESTART_MIN_INTERVAL:
            return False            # 刚重启过：不再连续拉起，由调用方返回 503
        _last_restart["t"] = now
        p = _state["proc"]
        _state["proc"] = None
        _state["loaded"] = False
        try:
            requests.post(_srv("/v1/tasks/unload_all_models"), timeout=10)
        except Exception:
            pass
        if p is not None and p.poll() is None:
            try:
                p.terminate()
                p.wait(timeout=15)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        _kill_server_by_port()
        t0 = time.time()
        while time.time() - t0 < 30 and _srv_up():
            time.sleep(0.5)
        return _ensure_server()


def _kill_server_by_port():
    """按端口杀 audiocpp_server（worker 重启接管后 _state['proc'] 为空时的兜底）。"""
    import re
    import signal
    try:
        out = subprocess.check_output(["ss", "-H", "-lntp"], text=True,
                                      stderr=subprocess.DEVNULL)
    except Exception:
        return
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            if int(parts[3].rsplit(":", 1)[1]) != SRV_PORT:
                continue
        except (ValueError, IndexError):
            continue
        m = re.search(r"pid=(\d+)", line)
        if not m:
            continue
        pid = int(m.group(1))
        safe_kill(pid, signal.SIGTERM, expect_argv0="audiocpp_server",
                  expect_uid=os.getuid())


@app.post("/unload")
def unload():
    with _lock:
        try:
            requests.post(_srv("/v1/tasks/unload_all_models"), timeout=60)
        except Exception:
            pass
        p = _state["proc"]
        _state["proc"] = None
        _state["loaded"] = False
        if p is not None and p.poll() is None:
            try:
                p.terminate()
                p.wait(timeout=15)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        _kill_server_by_port()           # 兜底：接管来的 server 也要杀掉，保证显存释放
    return {"ok": True, "mem": gpu_mem(), "active": _active_count["n"]}


@app.post("/speak")
def speak(req: SpeakReq):
    _active_inc()
    try:
        return _speak_impl(req)
    finally:
        _active_dec()


def _speak_impl(req: SpeakReq):
    if not _state["loaded"]:
        raise HTTPException(503, "模型未加载，请先 POST /load")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", req.text or "")
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    ref = DEFAULT_REF
    if req.voice_id:
        try:
            ref = load_voice(req.voice_id)["ref_wav"]
        except ValueError as e:
            raise HTTPException(400, str(e))
    payload = {"model": "moss15-8b", "input": text, "voice_ref": ref}
    pauses = re.findall(r"\[pause\s+([0-9.]+)s?\]", text)
    if any(float(p) > 60 for p in pauses) or sum(float(p) for p in pauses) > 300:
        raise HTTPException(400, "[pause] 单段不能超过 60s、总计不能超过 300s")
    try:
        lang_val = clean_language(req.language)
    except ValueError:
        raise HTTPException(400, "不支持的 language")
    if lang_val:
        payload["language"] = lang_val
    # 时长护栏：按文本长度估算上限（12 帧/字 ≈ 4 倍余量；12.5 帧/s），
    # 最少 120 帧（约 9.6s），最多 MAX_FRAMES（600s）。未显式指定 tokens 时
    # 也下发上限，避免模型不收敛时一路生成到 4096 token（7 字生成 327s 的根因）。
    est = max(120, min(MAX_FRAMES, len(text) * 12))
    if req.tokens and req.tokens > 0:
        if req.tokens > MAX_FRAMES:
            raise HTTPException(400, f"tokens 不能超过 {MAX_FRAMES}（约 600 秒音频）")
        est = min(est, req.tokens)
    payload["options"] = {"duration_frames": est}
    log_off = _log_size()
    t0 = time.time()
    try:
        r = requests.post(_srv("/v1/audio/speech"), json=payload, timeout=1800)
    except requests.ConnectionError:
        # 自愈门控：仅当 server 健康检查也失败（确认进程死亡）才重启重试；
        # 连接重置/中断时 server 可能仍在执行该请求，直接报错不重复生成
        if _srv_up():
            raise HTTPException(504, "server 连接中断（请求可能已在执行），未重复生成")
        with _lock:
            _state["loaded"] = False
        load()                        # load 内部持 _lock 重启 server + 预热
        r = requests.post(_srv("/v1/audio/speech"), json=payload, timeout=1800)
    if r.status_code != 200 and _oom_response(r, log_off):
        print("[oom] moss15-8b 显存不足，自动重启 server 后重试一次", flush=True)
        if not _restart_server():
            print("[oom] 重启被限频（60 秒内已重启过），本次返回 503", flush=True)
            raise HTTPException(503, "显存不足，语音服务刚重启过，请稍后重试")
        _state["loaded"] = False
        try:
            load()                   # 重新拉起并预热；失败会抛 503
        except HTTPException as e:
            print(f"[oom] 重启后加载失败: {e.detail}", flush=True)
            raise
        log_off = _log_size()
        r = requests.post(_srv("/v1/audio/speech"), json=payload, timeout=1800)
    dt = time.time() - t0
    if r.status_code != 200:
        if _oom_response(r, log_off):
            _restart_server()        # 重试仍 OOM：彻底重启，避免后续请求连续失败
            raise HTTPException(503, "显存不足，已自动重启语音服务，请重试")
        raise HTTPException(r.status_code, r.text[:400])
    data = r.content
    try:
        info = sf.info(io.BytesIO(data))
        dur = info.frames / info.samplerate
        sr = info.samplerate
    except Exception:
        dur, sr = 0.0, 24000
    print(f"speak chars={len(req.text)} audio={dur:.2f}s wall={dt:.2f}s "
          f"rtf={dt/dur:.3f}" if dur else "speak done", flush=True)
    return Response(content=data, media_type="audio/wav",
                    headers={"X-Audio-Seconds": str(round(dur, 3)),
                             "X-Elapsed": str(round(dt, 3)),
                             "X-RTF": str(round(dt / dur, 4)) if dur else "0",
                             "X-Sample-Rate": str(sr)})


@app.post("/voices/clone")
async def clone(file: UploadFile = File(...), name: str = Form(""),
                ref_text: str = Form("")):
    data = await file.read()
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(400, "音频文件超过 20MB")
    try:
        info = sf.info(io.BytesIO(data))
    except Exception:
        raise HTTPException(400, "无法解析音频文件")
    if info.frames / info.samplerate > 60:
        raise HTTPException(400, "参考音频不能超过 60 秒")
    meta = save_voice(data, name=name, ref_text=ref_text, kind="clone")
    return {"ok": True, **meta}


@app.post("/voices/design")
def design(req: dict):
    raise HTTPException(501, "moss15-8b 不支持音色设计，请走兜底模型（cosyvoice3 / moss-vg）")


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
    raise HTTPException(501, "GGUF 推理不支持训练")


def main():
    global SRV_PORT, CFG_PATH, LOG_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5920)
    ap.add_argument("--srv-port", type=int, default=SRV_PORT)
    args = ap.parse_args()
    SRV_PORT = args.srv_port
    CFG_PATH = os.path.join(RUN_DIR, f"audiocpp_moss15_8b_{SRV_PORT}.json")
    LOG_PATH = os.path.join(RUN_DIR, f"audiocpp_moss15_8b_{SRV_PORT}.log")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
