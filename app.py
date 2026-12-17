#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ImageHub BFF：直连 diffusers 图像服务（不再经过 ComfyUI）
  POST /api/compare  {prompt, models:[...], width?, height?, seed?}
  GET  /api/jobs/{id}
  GET  /api/models
  GET  /api/history
  GET  /image/{filename}

后端服务（同一时间只驻留一个，共享 GPU2/3）：
  qwen   5566  Qwen-Image-2.1-Turbo   (CUDA 2,3)
  zimage 5565  Z-Image-Turbo          (CUDA 2)
  moss   5567  MOSS-Image-SFT         (CUDA 2,3 split)
  edit   5560  Qwen-Image-Edit-2511   (CUDA 2,3 split)
"""
import base64
import asyncio
import anyio
import collections
import copy
import contextlib
import functools
import io
import hashlib
import hmac
import json
import logging
import math
import os
import queue
import queue_sched
import placement
import placement_runtime
import cluster_objects
import forward_spool
try:
    import pgdb
except Exception:            # psycopg2 未安装时保持本地 SQLite
    pgdb = None
import random
import secrets
import re
import shlex
import shutil
import signal
import socket
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
import uuid
import ssl
import urllib.error
import urllib.request
import wave
import zipfile
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.responses import (FileResponse, JSONResponse, HTMLResponse,
                              RedirectResponse, StreamingResponse)
from starlette.middleware.sessions import SessionMiddleware
from starlette.concurrency import run_in_threadpool
from urllib.parse import quote, quote_from_bytes, unquote, unquote_plus
from pydantic import BaseModel
try:
    from tts_multi.common import safe_kill
except ImportError:
    # 中心 50 不部署节点 TTS 包；节点缺失该能力时停止路径必须失败关闭。
    safe_kill = None

APP_VERSION = "0.39.85"        # 版本规则：主.次.修订，每段 0-99，0.99.99→1.0.0
APP_BUILD = "2026-12-17"
_BOOT_TS = time.time()          # 进程启动时间（面板显示运行时长）

logger = logging.getLogger("imagehub")
logging.basicConfig(level=logging.INFO)

OUTPUT_DIR = os.environ.get("IMAGEHUB_OUTPUT", "/opt/vLLM/imagehub/output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("IMAGEHUB_DB", os.path.join(BASE_DIR, "imagehub.db"))
RUN_DIR = os.environ.get("IMAGEHUB_RUN", os.path.join(BASE_DIR, "run"))
os.makedirs(RUN_DIR, exist_ok=True)


def _k6_token():
    """k6 内部令牌：持久化到 run/k6_token（仅本人、0600、普通文件）。

    读取时用 O_NOFOLLOW + fstat 校验实际打开的 fd；不安全的文件删除重建。
    """
    path = os.path.join(RUN_DIR, "k6_token")

    def _safe_read():
        import stat
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            return None
        try:
            st = os.fstat(fd)
            if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid()
                    or (st.st_mode & 0o777) != 0o600 or st.st_size > 128):
                return None
            data = os.read(fd, 128)
            return data.decode("utf-8").strip() or None
        except (OSError, UnicodeDecodeError):
            return None
        finally:
            os.close(fd)

    tok = _safe_read()
    if tok:
        return tok
    try:
        os.unlink(path)
    except OSError:
        pass
    tok = uuid.uuid4().hex
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(tok)
    except OSError:
        # 并发创建：重新读一次安全文件
        return _safe_read() or tok
    return tok


def _k6_loopback_ok(port=5574):
    """已运行的 k6 是否只监听回环；探针失败/无结果按不安全处理。"""
    try:
        import shutil
        import subprocess
        ss = ("/usr/sbin/ss" if os.path.exists("/usr/sbin/ss")
              else (shutil.which("ss") or "/usr/bin/ss"))
        r = subprocess.run([ss, "-ltnH", f"sport = :{port}"],
                           capture_output=True, text=True, timeout=4)
        if r.returncode != 0:
            return False
        out = r.stdout or ""
    except Exception:
        return False
    lines = [x for x in out.splitlines() if x.strip()]
    if not lines:
        return False
    return all(("127.0.0.1:%d" % port) in x or ("[::1]:%d" % port) in x
               for x in lines)


def _k6_health_sig(nonce):
    import hashlib
    import hmac
    return hmac.new(K6_TOKEN.encode(), b"k6-health:" + nonce.encode(),
                    hashlib.sha256).hexdigest()


def _k6_health_ok(port=5574):
    """挑战-响应：/health 必须对本次随机 nonce 返回正确 HMAC。"""
    import hmac
    import secrets
    nonce = secrets.token_hex(16)
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/health",
            headers={"X-K6-Nonce": nonce})
        with urllib.request.urlopen(req, timeout=3) as r:
            body = r.read(4097)
        if len(body) > 4096:
            return False
        d = json.loads(body)
        sig = str(d.get("auth") or "")
        return bool(d.get("ok") and sig
                    and hmac.compare_digest(sig, _k6_health_sig(nonce)))
    except Exception:
        return False


def _k6_proc_ok(svc_key, port):
    """确认监听端口的进程就是本 BFF 启动的那个 k6 实例（pidfile+uid）。"""
    pid = _pid_on_port(port)
    want = _read_pid(svc_key)
    if not pid or not want or int(pid) != int(want):
        return False
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().decode("utf-8", "ignore")
        if "kandinsky" not in cmd.lower():
            return False
        return os.stat(f"/proc/{pid}").st_uid == os.getuid()
    except OSError:
        return False


def _k6_verify_or_stop(svc_key, port):
    """k6 启动/复用后确认：监听回环、进程归属正确且健康接口持有令牌。"""
    if not str(svc_key).startswith("k6"):
        return True
    if (_k6_loopback_ok(port) and _k6_proc_ok(svc_key, port)
            and _k6_health_ok(port)):
        return True
    logger.warning("k6 监听/令牌校验失败，停止实例")
    stop_service(svc_key)
    _svc_health_set(svc_key, False)
    raise RuntimeError("k6 监听或令牌校验失败，已停止")


K6_TOKEN = _k6_token()
LEGACY_DIRS = ["/opt/ComfyUI/output"]
THUMB_DIR = os.environ.get("IMAGEHUB_THUMBS", os.path.join(BASE_DIR, "thumbs"))
os.makedirs(THUMB_DIR, exist_ok=True)
PY_BIN = os.environ.get("IMAGEHUB_PY", "/opt/conda3/envs/imagegen/bin/python")

# ComfyUI 后端（可切换）
COMFY = "http://127.0.0.1:5568"
COMFY_OUTPUT = "/opt/ComfyUI/output"
COMFY_INPUT = "/opt/ComfyUI/input"

# TTS 服务（Qwen3-TTS 1.7B 三变体；2 个 worker，各绑一张 GPU）
TTS_PORT = int(os.environ.get("IMAGEHUB_TTS_PORT", "5570"))
ASR_GATEWAY_URL = os.environ.get("ASR_GATEWAY_URL", "http://127.0.0.1:5577")
ASR_GATEWAY_KEY = os.environ.get("ASR_GATEWAY_KEY", "")
# OCR 域网关健康地址（只读观测；默认本机 5555 MinerU / 5562 PaddleOCR）
OCR_GATEWAY_URL = os.environ.get(
    "IMAGEHUB_OCR_GATEWAY_URL", "http://127.0.0.1:5555").rstrip("/")
PADDLEOCR_GATEWAY_URL = os.environ.get(
    "IMAGEHUB_PADDLEOCR_GATEWAY_URL", "http://127.0.0.1:5562").rstrip("/")
TTS_WORKER_PORTS = [int(x) for x in os.environ.get(
    "IMAGEHUB_TTS_PORTS", f"{TTS_PORT},{TTS_PORT + 1}").split(",") if x.strip()]
if not TTS_WORKER_PORTS:
    TTS_WORKER_PORTS = [TTS_PORT]
TTS_WORKERS = [{"port": p, "gpu": i} for i, p in enumerate(TTS_WORKER_PORTS)]
_tts_default_gpus = sorted({int(w["gpu"]) for w in TTS_WORKERS}) or [0, 1]
_tts_default_per_gpu = 1
_tts_gpu_counts = {}
for _w in TTS_WORKERS:
    _tts_gpu_counts[int(_w["gpu"])] = _tts_gpu_counts.get(int(_w["gpu"]), 0) + 1
if _tts_gpu_counts:
    _tts_default_per_gpu = max(_tts_gpu_counts.values())
TTS_PY = os.environ.get("IMAGEHUB_TTS_PY", "/opt/conda3/envs/qwen-tts/bin/python")
TTS_LORA_DIR = os.path.realpath(os.environ.get(
    "IMAGEHUB_TTS_LORA_DIR", "/opt/models/Qwen3-TTS-lora"))
TTS_MODELS = {
    "custom": os.environ.get("IMAGEHUB_TTS_CUSTOM", "/opt/models/Qwen3-TTS/CustomVoice"),
    "design": os.environ.get("IMAGEHUB_TTS_DESIGN", "/opt/models/Qwen3-TTS/VoiceDesign"),
    "clone": os.environ.get("IMAGEHUB_TTS_CLONE", "/opt/models/Qwen3-TTS/Base"),
}
_tts = {"proc": None, "state": "stopped", "error": None, "active": 0,
        "pending": 0, "workers": {}, "adopted_ports": []}
_tts_lock = threading.RLock()
_tts_rr = {"i": 0}
_tts_rr_lock = threading.Lock()
_arbiter_q = collections.deque()
_arbiter_lock = threading.Lock()
_asr_active = 0   # 在途 ASR 请求（不含加载）
TTS_MAX_UPLOAD = int(os.environ.get("IMAGEHUB_TTS_MAX_UPLOAD",
                                    str(20 * 1024 * 1024)))
TTS_OUT_DIR = os.environ.get("IMAGEHUB_TTS_OUT", os.path.join(OUTPUT_DIR, "tts"))
TTS_BATCH_ROOT = os.environ.get(
    "IMAGEHUB_TTS_BATCH_ROOT", os.path.join(TTS_OUT_DIR, "jobs"))
TTS_VOICES_DIR = os.environ.get(
    "IMAGEHUB_TTS_VOICES", os.path.join(TTS_OUT_DIR, "voices"))
os.makedirs(TTS_OUT_DIR, exist_ok=True)
os.makedirs(TTS_BATCH_ROOT, exist_ok=True)
os.makedirs(TTS_VOICES_DIR, exist_ok=True)

SETTINGS_FILE = (os.environ.get("IMAGEHUB_SETTINGS")
                 or os.path.join(BASE_DIR, "settings.json"))
_DEF_SETTINGS = {"backend": "direct", "gate": False, "clocks": False,
                 "queue_limit": 500, "queue_timeout": 600,
                 "switch_debounce_ms": 300, "model_concurrency": {},
                 "model_enabled": {},
                 "tts_gpu_workers": {str(g): int(_tts_default_per_gpu)
                                     for g in _tts_default_gpus},
                 "tts_models": {"qwen3-tts": {}, "cosyvoice3": {},
                                "indextts2": {}, "moss": {}},
                 "tts_enabled": True, "img_models": {},
                 "asr_models": {}, "ocr_models": {}, "paddleocr_models": {},
                 "asr_idle_ttl_s": 300, "asr_fallback": "paraformer-zh",
                 "tts_fallback": "", "img_fallback": "",
                 "api_store": {"image": True, "video": True, "voice": True,
                               "asr": True, "ocr": True, "paddleocr": True},
                 "domain_timeouts": {}, "domain_retention_days": {},
                 "video_ttl_days": 7,
                 "api_temp_ttl_h": 24, "asr_ttl_h": 168,
                 "vid_tela_instances": 1, "video_timeout_s": 0,
                 "servers": [], "managed_gpus": [],
                 "local_agent_token_hash": ""}

TTS_MULTI_MODELS = ("cosyvoice3", "indextts2", "indextts2-5", "breeze-tts",
                    "fish-s2-pro", "gpt-sovits", "moss", "moss15",
                    "moss15-8b", "voxcpm2")
# audio.cpp 运行时只能用单卡：每个实例固定 1 卡，多卡 = 多实例（worker 数）
AUDIO_CPP_MODELS = ("moss15", "moss15-8b")
TTS_CFG_MODELS = ("qwen3-tts", "moss-vg") + TTS_MULTI_MODELS
# TTS 每卡 worker 上限（worker 数按「每卡」存储；audio.cpp 固定 1）
TTS_PER_CARD_MAX = {"qwen3-tts": 1, "cosyvoice3": 5, "indextts2": 2,
                    "indextts2-5": 2, "breeze-tts": 2, "fish-s2-pro": 1, "gpt-sovits": 3,
                    "moss": 1, "moss-vg": 1, "moss15": 1,
                    "moss15-8b": 1, "voxcpm2": 2}
# ASR 模型（轻量，可与 IMG/TTS 共卡；cards 固定 1）
ASR_CFG_MODELS = ("qwen3-asr-1.7b", "paraformer-zh", "sensevoice-small",
                  "whisper-large-v3-turbo", "granite-speech-4.1-2b")
ASR_PER_CARD_MAX = {"qwen3-asr-1.7b": 4, "paraformer-zh": 16,
                    "sensevoice-small": 16, "whisper-large-v3-turbo": 10,
                    "granite-speech-4.1-2b": 4}
IMG_MODELS = ("qwen", "zimage", "moss", "edit", "h3", "h3t", "h3v", "h3ray")


def _load_settings():
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            d = json.load(f)
        out = dict(_DEF_SETTINGS)
        for k in _DEF_SETTINGS:
            if k in d:
                out[k] = d[k]
        # 兼容旧字段 tts_gpus / tts_per_gpu
        if "tts_gpu_workers" not in d and ("tts_gpus" in d or "tts_per_gpu" in d):
            gpus = d.get("tts_gpus") or _tts_default_gpus
            try:
                per = max(0, int(d.get("tts_per_gpu") or 1))
            except (TypeError, ValueError):
                per = 1
            out["tts_gpu_workers"] = {str(int(g)): per for g in gpus}
        return out
    except Exception:
        return dict(_DEF_SETTINGS)


_SETTINGS_LOCK = threading.RLock()


def _settings_file_meta():
    """沿用现有 settings.json 的权限/属主；新文件默认 0640（显式，不靠 umask）。"""
    try:
        st = os.stat(SETTINGS_FILE)
        return stat.S_IMODE(st.st_mode), st.st_uid, st.st_gid
    except OSError:
        return 0o640, os.geteuid(), os.getegid()


def _save_settings():
    """原子写 settings.json；返回是否成功（pull 需要知道失败）。"""
    tmp = ""
    try:
        with _SETTINGS_LOCK:
            mode, uid, gid = _settings_file_meta()
            # 唯一临时名：避免并发写者互相覆盖同一个 .tmp
            tmp = (f"{SETTINGS_FILE}.{os.getpid()}."
                   f"{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
            # 保留上一版，供 pull 应用失败/人工回滚
            if os.path.exists(SETTINGS_FILE):
                try:
                    shutil.copy2(SETTINGS_FILE, SETTINGS_FILE + ".prev")
                except OSError:
                    pass
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                os.fchmod(f.fileno(), mode)
                try:
                    os.fchown(f.fileno(), uid, gid)
                except OSError:
                    pass
                json.dump(_settings, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, SETTINGS_FILE)
            try:
                os.chmod(SETTINGS_FILE, mode)
            except OSError:
                pass
            try:
                dfd = os.open(os.path.dirname(SETTINGS_FILE), os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            except OSError:
                pass
        return True
    except Exception as e:
        logger.error(f"保存 settings.json 失败：{e}")
        try:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        return False


def _api_store(kind):
    return bool((_settings.get("api_store") or {}).get(kind, True))


API_TEMP_JSON = os.path.join(RUN_DIR, "api_temp.json")
_api_temp_lock = threading.Lock()


def _api_temp_add(path):
    """记录 API 调用的临时文件，供 24h 清理。"""
    try:
        p = os.path.realpath(path)
        now = time.time()
        with _api_temp_lock:
            items = []
            try:
                with open(API_TEMP_JSON, encoding="utf-8") as f:
                    items = json.load(f)
            except Exception:
                items = []
            items = [x for x in items if isinstance(x, dict) and x.get("p")]
            items.append({"p": p, "t": now})
            with open(API_TEMP_JSON, "w", encoding="utf-8") as f:
                json.dump(items[-5000:], f)
    except Exception:
        logger.warning("API 临时文件记录失败", exc_info=True)


def _api_temp_cleanup():
    ttl = max(1, int(_settings.get("api_temp_ttl_h") or 24)) * 3600
    now = time.time()
    try:
        with _api_temp_lock:
            try:
                with open(API_TEMP_JSON, encoding="utf-8") as f:
                    items = json.load(f)
            except Exception:
                return 0
            keep, removed = [], 0
            for x in items:
                p = x.get("p") if isinstance(x, dict) else None
                t = float(x.get("t") or 0) if isinstance(x, dict) else 0
                if not p:
                    continue
                if now - t < ttl:
                    keep.append({"p": p, "t": t})
                    continue
                try:
                    if os.path.isfile(p):
                        os.unlink(p)
                    removed += 1
                except OSError:
                    pass
            with open(API_TEMP_JSON, "w", encoding="utf-8") as f:
                json.dump(keep, f)
        if removed:
            logger.info("API 临时文件清理: %d 个", removed)
        return removed
    except Exception:
        logger.warning("API 临时文件清理失败", exc_info=True)
        return 0


def _asr_prune():
    days = (_settings.get("domain_retention_days") or {}).get("ASR")
    if days is not None:
        try:
            days = int(days)
        except (TypeError, ValueError):
            days = 0
        if days <= 0:
            return
        ttl = days * 86400
    else:
        ttl = max(1, int(_settings.get("asr_ttl_h") or 168)) * 3600
    conn = db()
    try:
        cur = conn.execute("DELETE FROM asr_results WHERE created < ?",
                           (time.time() - ttl,))
        n = cur.rowcount
        # 每个 owner 各留最近 10000 条，避免一个租户把其他人的记录挤掉
        conn.execute(
            "DELETE FROM asr_results WHERE id IN ("
            "SELECT id FROM ("
            "SELECT id, ROW_NUMBER() OVER (PARTITION BY owner "
            "ORDER BY created DESC) AS rn FROM asr_results) WHERE rn > 10000)")
        # 全局兜底上限，远大于单租户配额，只防磁盘失控
        conn.execute(
            "DELETE FROM asr_results WHERE id NOT IN ("
            "SELECT id FROM asr_results ORDER BY created DESC LIMIT 200000)")
        conn.commit()
        if n:
            logger.info("ASR 历史清理: %d 条", n)
        return n
    except Exception:
        logger.warning("ASR 历史清理失败", exc_info=True)
        return 0
    finally:
        conn.close()


def _api_temp_loop():
    while True:
        try:
            _api_temp_cleanup()
        except Exception:
            pass
        try:
            _asr_prune()
        except Exception:
            pass
        time.sleep(3600)



def _clocks_set(on):
    """锁定/恢复 GPU 频率（约基础频率 1410MHz），平滑电流阶跃"""
    for i in range(4):
        cmd = (["nvidia-smi", "-i", str(i), "-lgc", "1410"] if on
               else ["nvidia-smi", "-i", str(i), "-rgc"])
        try:
            subprocess.run(cmd, capture_output=True, timeout=10)
        except Exception:
            pass


_settings = _load_settings()

_gpu_idx_cache = {"t": 0.0, "idx": []}
_gpu_idx_lock = threading.Lock()


def _gpu_indices():
    """探测本机 GPU 编号；无 GPU/探测失败返回空列表。缓存 60s，单飞刷新。"""
    now = time.time()
    with _gpu_idx_lock:
        if now - _gpu_idx_cache["t"] < 60 and _gpu_idx_cache["idx"]:
            return list(_gpu_idx_cache["idx"])
        # 无论成功失败都记录时间，避免失败时被并发请求反复打爆
        _gpu_idx_cache["t"] = now
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5).stdout
            idx = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
            if idx:
                _gpu_idx_cache["idx"] = idx
                return idx
        except Exception:
            pass
        return list(_gpu_idx_cache["idx"])


def _clean_tts_gpu_workers(raw, allowed_gpus=None):
    """{gpu: worker数}；0 表示不用该 GPU，正数为并发 worker 数（不设单卡上限）。"""
    allowed = set(allowed_gpus if allowed_gpus is not None
                  else _gpu_indices())
    out = {}
    for k, v in (raw or {}).items():
        try:
            gpu = int(k)
        except (TypeError, ValueError):
            continue
        if gpu not in allowed:
            continue
        try:
            n = int(v)
        except (TypeError, ValueError):
            n = 0
        n = max(0, n)
        if n > 0:
            out[str(gpu)] = n
    if not out:
        raise HTTPException(
            400, f"至少为一个 GPU 设置 worker 数（可用 {sorted(allowed)}）")
    if sum(out.values()) > 64:
        raise HTTPException(400, "TTS worker 总数不能超过 64（防误操作）")
    return {k: out[k] for k in sorted(out, key=int)}


def _derive_conc(cards, per, workers, gpu_count, minimum=1):
    """标准并发缺省：sum(worker 配额) / cards（不固定 1）。"""
    total = sum(int(v) for v in per.values()) if per else int(workers) * int(gpu_count)
    if total <= 0:
        return minimum
    return max(minimum, total // max(1, int(cards)))


def _clean_img_models(raw, allowed_gpus=None):
    """图像模型 GPU 配置：{model: {gpus: [卡...]}}，空 = 用 SERVICES 默认。"""
    allowed = set(allowed_gpus if allowed_gpus is not None
                  else _gpu_indices())
    out = {}
    for m, cfg in (raw or {}).items():
        if m not in IMG_MODELS and m != "k6":
            continue
        gpus = []
        for g in (cfg or {}).get("gpus") or []:
            try:
                g = int(g)
            except (TypeError, ValueError):
                continue
            if g in allowed and g not in gpus:
                gpus.append(g)
        if gpus:
            if m == "h3v" and not (1 <= len(gpus) <= 2):
                raise HTTPException(400, "Tela 视频可选 1~2 张 GPU")
            if m == "k6" and not (1 <= len(gpus) <= 4):
                raise HTTPException(400, "k6 可选 1~4 张 GPU")
            if m == "h3ray" and len(gpus) != 2:
                raise HTTPException(400, "Raylight 双卡必须是正好 2 张 GPU")
            try:
                workers = int((cfg or {}).get("workers") or 1)
            except (TypeError, ValueError):
                workers = 1
            workers = max(1, min(16, workers))
            per = {}
            raw_per = (cfg or {}).get("workers_map")
            if isinstance(raw_per, dict):
                for g, n in raw_per.items():
                    try:
                        gi, ni = int(g), int(n)
                    except (TypeError, ValueError):
                        raise HTTPException(400, f"{m}: workers_map 非法")
                    if gi not in gpus or ni < 1 or ni > 16:
                        raise HTTPException(
                            400, f"{m}: workers_map 的 GPU/worker 数非法")
                    per[str(gi)] = ni
                if per:
                    workers = max(per.values())
            try:
                cards = int((cfg or {}).get("cards") or len(gpus) or 1)
            except (TypeError, ValueError):
                cards = len(gpus) or 1
            cards = max(1, min(16, cards))
            raw_conc = (cfg or {}).get("concurrency")
            if raw_conc is None or isinstance(raw_conc, bool):
                conc = _derive_conc(cards, per, workers, len(gpus), 1)
            else:
                try:
                    conc = int(raw_conc)
                except (TypeError, ValueError):
                    conc = 0
                if conc <= 0:
                    conc = _derive_conc(cards, per, workers, len(gpus), 1)
            conc = max(1, min(16, conc))
            if "enabled" in (cfg or {}):
                ev = (cfg or {}).get("enabled")
                if not isinstance(ev, bool):
                    raise HTTPException(400, f"{m}: enabled 需为布尔值")
            item = {"gpus": sorted(gpus), "workers": workers,
                    "cards": cards, "concurrency": conc}
            if isinstance((cfg or {}).get("enabled"), bool):
                item["enabled"] = bool((cfg or {})["enabled"])
            for mem_key in ("mem", "mem_budget_mb"):
                mem_v = (cfg or {}).get(mem_key)
                if isinstance(mem_v, int) and not isinstance(mem_v, bool) and mem_v >= 0:
                    item[mem_key] = mem_v
            if per:
                item["workers_map"] = {k: per[k] for k in sorted(per, key=int)}
            out[m] = item
    return out


def _clean_tts_models(raw, allowed_gpus=None, base=None):
    """多模型 TTS 配置：{model: {gpus: [卡...], workers: 每卡 worker 数}}。

    TTS 每个实例只占一张卡（cards 固定 1）；网关按
    总实例 = 勾选卡数 × 每卡 worker 启动 worker。
    audio.cpp 系列每卡固定 1 个实例；兼容旧格式 {gpu: worker 数}。
    base 传 {} 表示不合并本机旧配置（中心校验/整表快照用）。
    """
    allowed = set(allowed_gpus if allowed_gpus is not None
                  else _gpu_indices())
    # 以现有配置为底，避免部分更新时清空其他模型
    if base is None:
        base = dict(_settings.get("tts_models") or {})
    raw_keys = set((raw or {}).keys())
    out = {}
    for m in TTS_CFG_MODELS:
        cfg = base.get(m) or {}
        if cfg:
            out[m] = dict(cfg)
    for m, cfg in (raw or {}).items():
        if m not in TTS_CFG_MODELS:
            continue
        cfg = cfg or {}
        if "enabled" in cfg and not isinstance(cfg.get("enabled"), bool):
            raise HTTPException(400, f"{m}: enabled 需为布尔值")
        if "gpus" in cfg or "cards" in cfg or "instances" in cfg:
            gpus = []
            for g in (cfg.get("gpus") or []):
                try:
                    g = int(g)
                except (TypeError, ValueError):
                    continue
                if g in allowed and g not in gpus:
                    gpus.append(g)
            try:
                workers = int(cfg.get("workers") or 0)
            except (TypeError, ValueError):
                workers = 0
            workers = max(0, min(64, workers))
            workers = min(workers, TTS_PER_CARD_MAX.get(m, 64))
            permax = TTS_PER_CARD_MAX.get(m, 64)
            per = {}
            raw_per = cfg.get("workers_map")
            if isinstance(raw_per, dict):
                for g, n in raw_per.items():
                    try:
                        gi, ni = int(g), int(n)
                    except (TypeError, ValueError):
                        raise HTTPException(400, f"{m}: workers_map 非法")
                    if gi not in gpus or ni < 1 or ni > permax:
                        raise HTTPException(
                            400, f"{m}: workers_map 的 GPU/worker 数非法")
                    per[str(gi)] = ni
                if per:
                    workers = max(per.values())
            try:
                cards = int(cfg.get("cards") or 1)
            except (TypeError, ValueError):
                cards = 1
            cards = max(1, min(16, cards))
            raw_conc = cfg.get("concurrency")
            if raw_conc is None or isinstance(raw_conc, bool):
                conc = 0
            else:
                try:
                    conc = int(raw_conc)
                except (TypeError, ValueError):
                    conc = 0
            conc = max(0, min(64, conc))
            if conc <= 0:
                total = (sum(per.values()) if per
                         else workers * len(gpus))
                if total > 0:
                    conc = min(64, max(1, total // cards))
            enabled = cfg.get("enabled")
            if not gpus or workers <= 0:
                item = {"gpus": [], "cards": cards, "workers": 0,
                        "concurrency": conc}
            else:
                item = {"gpus": sorted(gpus), "cards": cards,
                        "workers": workers, "concurrency": conc}
                if per:
                    item["workers_map"] = {
                        k: per[k] for k in sorted(per, key=int)}
            if isinstance(enabled, bool):
                item["enabled"] = enabled
            for mem_key in ("mem", "mem_budget_mb"):
                mem_v = cfg.get(mem_key)
                if isinstance(mem_v, int) and not isinstance(mem_v, bool) and mem_v >= 0:
                    item[mem_key] = mem_v
            out[m] = item
        else:
            # 旧格式 {gpu: worker数}：等价于「每卡 worker 数」
            items = []
            for k, v in cfg.items():
                try:
                    gpu = int(k)
                    n = int(v)
                except (TypeError, ValueError):
                    continue
                if gpu in allowed and n > 0:
                    items.append((gpu, n))
            items.sort()
            if items:
                workers = min(items[0][1], TTS_PER_CARD_MAX.get(m, 64))
                out[m] = {"gpus": [items[0][0]], "cards": 1,
                          "workers": workers, "concurrency": workers}
            else:
                out[m] = {"gpus": [], "cards": 1, "workers": 0,
                          "concurrency": 0}
            if isinstance(cfg.get("enabled"), bool):
                out[m]["enabled"] = cfg["enabled"]
    for m in TTS_CFG_MODELS:
        if m not in out:
            out[m] = {"gpus": [], "cards": 1, "workers": 0,
                      "concurrency": 0, "enabled": False}
    for m in TTS_CFG_MODELS:
        if "lora_reserve_base" in (base.get(m) or {}):
            out[m].setdefault("lora_reserve_base",
                              base[m]["lora_reserve_base"])
    for m, item in out.items():
        if m in raw_keys or isinstance(item.get("enabled"), bool):
            continue
        wm = item.get("workers_map")
        if isinstance(wm, dict) and wm:
            positive = any(isinstance(v, int) and not isinstance(v, bool)
                           and v > 0 for v in wm.values())
        else:
            positive = (int(item.get("workers") or 0) > 0)
        item["enabled"] = bool(positive)
    for m, c in out.items():
        wm = c.get("workers_map")
        total = (sum(int(v) for v in wm.values())
                 if isinstance(wm, dict) else
                 int(c.get("workers") or 0) * len(c.get("gpus") or []))
        if total > 64:
            raise HTTPException(
                400, f"{m}: 总实例数 {total}（卡数×每卡 worker）超过 64")
    return out


def _clean_asr_models(raw, allowed_gpus=None, base=None):
    """ASR 配置：{model: {gpus: [卡...], workers: 每卡 worker 数}}。
    每实例只占一张卡；总实例 = 卡数 × 每卡 worker；cards 固定 1。"""
    allowed = set(allowed_gpus if allowed_gpus is not None
                  else _gpu_indices())
    if base is None:
        base = dict(_settings.get("asr_models") or {})
    raw_keys = set((raw or {}).keys())
    out = {}
    for m in ASR_CFG_MODELS:
        cfg = base.get(m) or {}
        if cfg:
            out[m] = dict(cfg)
    for m, cfg in (raw or {}).items():
        if m not in ASR_CFG_MODELS:
            continue
        cfg = cfg or {}
        if "enabled" in cfg and not isinstance(cfg.get("enabled"), bool):
            raise HTTPException(400, f"{m}: enabled 需为布尔值")
        gpus = []
        for g in (cfg.get("gpus") or []):
            try:
                g = int(g)
            except (TypeError, ValueError):
                continue
            if g in allowed and g not in gpus:
                gpus.append(g)
        try:
            workers = int(cfg.get("workers") or 0)
        except (TypeError, ValueError):
            workers = 0
        workers = min(max(0, workers), ASR_PER_CARD_MAX.get(m, 64))
        permax = ASR_PER_CARD_MAX.get(m, 64)
        per = {}
        raw_per = cfg.get("workers_map")
        if isinstance(raw_per, dict):
            for g, n in raw_per.items():
                try:
                    gi, ni = int(g), int(n)
                except (TypeError, ValueError):
                    raise HTTPException(400, f"{m}: workers_map 非法")
                if gi not in gpus or ni < 1 or ni > permax:
                    raise HTTPException(
                        400, f"{m}: workers_map 的 GPU/worker 数非法")
                per[str(gi)] = ni
            if per:
                workers = max(per.values())
        try:
            conc = int(cfg.get("concurrency") or 0)
        except (TypeError, ValueError):
            conc = 0
        conc = max(0, min(64, conc))
        if conc <= 0:
            conc = (sum(per.values()) if per else workers * len(gpus))
        try:
            cards = int(cfg.get("cards") or 1)
        except (TypeError, ValueError):
            cards = 1
        cards = 1
        item = {"gpus": sorted(gpus), "cards": cards, "workers": workers,
                "concurrency": conc}
        if isinstance(cfg.get("enabled"), bool):
            item["enabled"] = cfg["enabled"]
        for mem_key in ("mem", "mem_budget_mb"):
            mem_v = cfg.get(mem_key)
            if isinstance(mem_v, int) and not isinstance(mem_v, bool) and mem_v >= 0:
                item[mem_key] = mem_v
        if per:
            item["workers_map"] = {k: per[k] for k in sorted(per, key=int)}
        out[m] = item
    for m in ASR_CFG_MODELS:
        if m not in out:
            out[m] = {"gpus": [], "cards": 1, "workers": 0,
                      "concurrency": 0, "enabled": False}
    for m, item in out.items():
        if m in raw_keys or isinstance(item.get("enabled"), bool):
            continue
        wm = item.get("workers_map")
        if isinstance(wm, dict) and wm:
            positive = any(isinstance(v, int) and not isinstance(v, bool)
                           and v > 0 for v in wm.values())
        else:
            positive = (int(item.get("workers") or 0) > 0)
        item["enabled"] = bool(positive)
    for m, c in out.items():
        wm = c.get("workers_map")
        total = (sum(int(v) for v in wm.values())
                 if isinstance(wm, dict) else
                 int(c.get("workers") or 0) * len(c.get("gpus") or []))
        if total > 64:
            raise HTTPException(
                400, f"{m}: 总实例数 {total}（卡数×每卡 worker）超过 64")
    return out


def _tts_worker_specs(gpu_workers):
    specs = []
    port = TTS_PORT
    for key in sorted(gpu_workers, key=int):
        n = max(0, int(gpu_workers[key]))
        for _ in range(n):
            specs.append({"port": port, "gpu": int(key)})
            port += 1
    return specs


def _rebuild_tts_workers():
    cfg = _settings.get("tts_gpu_workers") or {}
    if not cfg:
        cfg = {str(g): int(_tts_default_per_gpu) for g in _tts_default_gpus}
    specs = _tts_worker_specs(cfg)
    if not specs:
        specs = [{"port": TTS_PORT + i, "gpu": g}
                 for i, g in enumerate(_tts_default_gpus)]
    if specs != TTS_WORKERS:
        TTS_WORKERS[:] = specs
    with _tts_lock:
        _tts["workers"] = {
            w["port"]: {"proc": None, "state": "stopped", "error": None}
            for w in TTS_WORKERS
        }
        _tts["adopted_ports"] = []


_rebuild_tts_workers()


def _queue_limit():
    try:
        return max(1, min(2000, int(_settings.get("queue_limit", 500))))
    except Exception:
        return 500


def _domain_for_target(target):
    t = str(target or "")
    if t.startswith("direct:"):
        m = t.split(":", 1)[1]
        return ("VID" if (m in ("h3v", "h3v2", "h3ray")
                          or m.startswith("k6")) else "IMG")
    if t == "tts" or t.startswith("tts"):
        return "TTS"
    if "asr" in t:
        return "ASR"
    return "IMG"


def _queue_timeout(target=None):
    """队列等待上限；0 视为不限时，排队仍用 14400s 安全上限。"""
    t = str(target or "")
    if t.startswith(("direct:h3v", "direct:h3ray", "direct:k6")):
        v = _video_timeout_s()
        return float(v if v > 0 else 14400)
    try:
        dom = _domain_for_target(target)
        to = (_settings.get("domain_timeouts") or {}).get(dom)
        if to is not None:
            to = int(to)
            return float(to if to > 0 else 14400)
    except (TypeError, ValueError):
        pass
    try:
        return max(1.0, float(_settings.get("queue_timeout", 600)))
    except Exception:
        return 600.0


def _switch_debounce_s():
    try:
        ms = float(_settings.get("switch_debounce_ms", 300))
    except Exception:
        ms = 300.0
    return max(0.0, min(5.0, ms / 1000.0))


def _model_enabled(model_key):
    """标准模型行 enabled 优先；旧 model_enabled 次之；未配置模型不自动启用。"""
    im = _settings.get("img_models") or {}
    cfg = im.get(model_key)
    if isinstance(cfg, dict) and isinstance(cfg.get("enabled"), bool):
        return bool(cfg["enabled"])
    m = _settings.get("model_enabled") or {}
    if model_key in m:
        return bool(m[model_key])
    # 旧本机配置：已有 GPU/worker 行且两处均无显式标记时保留旧启用语义
    return isinstance(cfg, dict) and bool(cfg.get("gpus") or cfg.get("workers"))


def _first_enabled_model():
    for k, spec in MODELS.items():
        if not spec.get("hidden") and _model_enabled(k):
            return k
    return None


_MAIN_LOOP = None


async def _apply_thread_limit_async():
    """让同步接口的线程池能容纳大队列（默认 500 个等待 + 64 个机动）。"""
    try:
        from anyio.to_thread import current_default_thread_limiter
        lim = current_default_thread_limiter()
        limit = _queue_limit()
        lim.total_tokens = max(64, (limit if limit > 0 else 500) + 64)
    except Exception as e:
        logger.warning(f"调整线程池上限失败: {e}")


def _schedule_thread_limit():
    loop = _MAIN_LOOP
    if loop is None or not loop.is_running():
        return
    try:
        asyncio.run_coroutine_threadsafe(_apply_thread_limit_async(), loop)
    except Exception as e:
        logger.warning(f"调度线程池上限更新失败: {e}")

# ---- 读取 /opt/vLLM/imagehub/.env（不打印密钥）----
def _load_env():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


_load_env()
YZ_LOGIN_URL = os.environ.get("YZ_LOGIN_URL", "http://192.168.0.8")
YZ_APP_ID = os.environ.get("YZ_APP_ID", "125")
YZ_APP_SECRET = os.environ.get("YZ_APP_SECRET", "")
SESSION_SECRET = os.environ.get("SESSION_SECRET", "imagehub-dev-secret-change-me")
SSO_ENABLED = bool(YZ_APP_SECRET)


def _tls_enabled():
    cert = os.environ.get("IMAGEHUB_TLS_CERT")
    key = os.environ.get("IMAGEHUB_TLS_KEY")
    return bool(cert and key and os.path.isfile(cert) and os.path.isfile(key))


# ==================== 中心/节点角色 ====================
# standalone：单机（默认，行为不变）
# center：Web/API 中心，把域请求转发给节点域 API（经 Agent 单端口）
# node：节点域服务（当前与 standalone 相同，保留给后续拆分）
APP_ROLE = os.environ.get("IMAGEHUB_ROLE", "standalone").strip().lower()
DOMAIN_URL = os.environ.get("IMAGEHUB_DOMAIN_URL", "").strip().rstrip("/")
DOMAIN_TOKEN = os.environ.get("IMAGEHUB_DOMAIN_TOKEN", "").strip()
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_AGENT_OPENER = urllib.request.build_opener(_NoRedirect)

NODE_TOKEN = os.environ.get("IMAGEHUB_NODE_TOKEN", "").strip()
# 中心 ↔ 节点网页身份签名专用密钥：两端共用，不随任何请求发送。
# 未配置时网页身份转发 fail-closed（不签名/不验签），API Key/Bearer 不受影响。
IDENTITY_KEY = os.environ.get("IMAGEHUB_IDENTITY_KEY", "").strip()
if APP_ROLE in ("center", "node"):
    if not IDENTITY_KEY:
        logger.warning(
            "IMAGEHUB_IDENTITY_KEY 未配置：网页身份转发将 fail-closed"
            "（Bearer/API Key 不受影响）")
    elif len(IDENTITY_KEY) < 32:
        logger.warning(
            "IMAGEHUB_IDENTITY_KEY 长度不足 32，建议部署时使用高熵随机值")
if APP_ROLE not in ("standalone", "center", "node"):
    raise RuntimeError(f"未知 IMAGEHUB_ROLE: {APP_ROLE}")
if APP_ROLE == "node":
    if not NODE_TOKEN:
        raise RuntimeError("IMAGEHUB_ROLE=node 需要 IMAGEHUB_NODE_TOKEN")
    if os.environ.get("IMAGEHUB_HOST", "") != "127.0.0.1":
        raise RuntimeError("IMAGEHUB_ROLE=node 必须设置 IMAGEHUB_HOST=127.0.0.1")
_INSECURE_SECRETS = {"", "imagehub-dev-secret-change-me", "changeme", "secret"}
if len(SESSION_SECRET) < 32 or SESSION_SECRET in _INSECURE_SECRETS:
    if APP_ROLE == "center":
        raise RuntimeError("IMAGEHUB_ROLE=center 需要至少 32 字节的 SESSION_SECRET")
    SESSION_SECRET = secrets.token_urlsafe(48)
    logger.warning("SESSION_SECRET 未配置或过弱，已生成随机值（重启后会话失效）")
_FORWARD_PREFIXES = (
    "/v1/", "/api/compare", "/api/edit", "/api/design/", "/api/video/",
    "/api/tts/", "/api/asr/", "/api/status", "/api/models", "/api/queue",
    "/api/gpu", "/api/history", "/api/jobs/", "/image/", "/thumb/",
    "/video/", "/ocr/mineru/", "/paddleocr/",
)

app = FastAPI(title="Aster")
_FORWARD_READ_ONLY = ("/api/status", "/api/models", "/api/queue", "/api/gpu")

# 中心在途转发计数：路径命中转发范围即 +1（含 body 读取与鉴权），
# 所有返回/异常 finally 配对 -1；401/匿名请求也必须先计入，避免慢请求造成假空闲。
# 只读观测，供部署空闲闸门判断中心是否仍有在途转发；不参与路由/调度。
_FORWARD_ACTIVE = 0
_FORWARD_ANON_ACTIVE = 0
_FORWARD_IP_ACTIVE = {}
_FORWARD_ACTIVE_LOCK = threading.Lock()
try:
    _FORWARD_BODY_TIMEOUT_S = max(0.1, min(300.0, float(
        os.environ.get("IMAGEHUB_FORWARD_BODY_TIMEOUT_S", "30"))))
except (TypeError, ValueError):
    _FORWARD_BODY_TIMEOUT_S = 30.0


def _forward_env_int(name, default, minimum=0):
    try:
        return max(minimum, int(os.environ.get(name, str(default))))
    except (TypeError, ValueError):
        return default


_FORWARD_SPOOL_DIR = os.environ.get("IMAGEHUB_FORWARD_SPOOL_DIR", "").strip()
if not _FORWARD_SPOOL_DIR:
    if os.path.isdir("/mnt/HDD"):
        _FORWARD_SPOOL_DIR = "/mnt/HDD/Aster/spool/center-forward"
    else:
        _FORWARD_SPOOL_DIR = os.path.join(RUN_DIR, "forward_spool")
# 中心转发请求体有界暂存（设计 §7 / 方案 §8.4 初始默认值）
_FORWARD_SPOOL_KWARGS = dict(
    memory_budget=_forward_env_int(
        "IMAGEHUB_FORWARD_SPOOL_MEMORY_BUDGET",
        forward_spool.DEFAULT_MEMORY_BUDGET),
    disk_budget=_forward_env_int(
        "IMAGEHUB_FORWARD_SPOOL_DISK_BUDGET",
        forward_spool.DEFAULT_DISK_BUDGET),
    domain_disk_budget=_forward_env_int(
        "IMAGEHUB_FORWARD_SPOOL_DOMAIN_DISK_BUDGET",
        forward_spool.DEFAULT_DOMAIN_DISK_BUDGET),
    min_free_bytes=_forward_env_int(
        "IMAGEHUB_FORWARD_SPOOL_MIN_FREE",
        forward_spool.DEFAULT_MIN_FREE_BYTES),
    spool_dir=_FORWARD_SPOOL_DIR,
    max_request_bytes=_forward_env_int(
        "IMAGEHUB_FORWARD_SPOOL_MAX_BYTES",
        forward_spool.DEFAULT_MAX_BYTES, minimum=1),
    chunk_size=_forward_env_int(
        "IMAGEHUB_FORWARD_SPOOL_CHUNK_SIZE",
        forward_spool.DEFAULT_CHUNK_SIZE, minimum=1),
    # 未鉴权暂存（body apikey 尚未校验）同一来源 IP 同时占用的磁盘字节上限；
    # 全局/每域的未鉴权上限由 SpoolBudget 按对应预算的 50% 派生（Task 5b）
    anon_ip_disk_budget=_forward_env_int(
        "IMAGEHUB_FORWARD_ANON_IP_DISK_MAX",
        forward_spool.DEFAULT_ANON_IP_DISK_BUDGET, minimum=0),
)
if os.environ.get("IMAGEHUB_FORWARD_SPOOL_MEMORY_THRESHOLD", "").strip():
    # 显式配置仍严格校验 threshold <= max（非法 import 失败）
    _FORWARD_SPOOL_KWARGS["memory_threshold"] = _forward_env_int(
        "IMAGEHUB_FORWARD_SPOOL_MEMORY_THRESHOLD",
        forward_spool.DEFAULT_MEMORY_THRESHOLD, minimum=1)
# 未显式设置 threshold 时省略参数，由 SpoolBudget 以 max 自动收敛默认阈值
_FORWARD_SPOOL_BUDGET = forward_spool.SpoolBudget(**_FORWARD_SPOOL_KWARGS)
_FORWARD_RESPONSE_CHUNK_SIZE = _forward_env_int(
    "IMAGEHUB_FORWARD_RESPONSE_CHUNK_SIZE",
    forward_spool.DEFAULT_CHUNK_SIZE, minimum=1)
_FORWARD_WORKER_SKIPPED = object()
# 仅用于匿名只读 GET/HEAD 带 body 的 ≤1MiB 内存探测上限；
# 不再限制 JSON/无 Content-Type 的请求体 apikey 大请求（走通用暂存）
_FORWARD_AUTH_BODY_MAX = 1 * forward_spool.MIB
_FORWARD_HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate",
    "proxy-authorization", "proxy-connection", "te", "trailer",
    "transfer-encoding", "upgrade",
})


def _forward_inflight_env_limit():
    for name in ("IMAGEHUB_FORWARD_MAX_INFLIGHT",
                 "IMAGEHUB_FORWARD_INFLIGHT_MAX",
                 "IMAGEHUB_FORWARD_INFLIGHT_LIMIT"):
        raw = os.environ.get(name)
        if raw is not None and str(raw).strip() != "":
            return max(1, min(100000, _forward_env_int(
                name, 512, minimum=1)))
    return 512


def _forward_env_int_first(names, default, minimum=0, maximum=None):
    for name in names:
        raw = os.environ.get(name)
        if raw is not None and str(raw).strip() != "":
            val = _forward_env_int(name, default, minimum=minimum)
            if maximum is not None:
                val = min(maximum, val)
            return val
    return default


# 全局「转发中 + 待关闭」硬上限：准入原子预留，满则新转发 503 不产生新上游响应
_FORWARD_INFLIGHT_MAX = _forward_inflight_env_limit()
# 匿名/body-key 慢请求按 client IP 的独立上限（默认 32）与为认证请求保留的全局名额
_FORWARD_ANON_PER_IP_MAX = max(1, min(10000, _forward_env_int_first((
    "IMAGEHUB_FORWARD_ANON_PER_IP_MAX",
    "IMAGEHUB_FORWARD_PER_IP_MAX",
    "IMAGEHUB_FORWARD_PER_IP_LIMIT"), 32, minimum=1)))
_FORWARD_AUTH_RESERVE = max(0, min(100000, _forward_env_int_first((
    "IMAGEHUB_FORWARD_AUTH_RESERVE",
    "IMAGEHUB_FORWARD_AUTH_RESERVED"), 64, minimum=0)))
# 未鉴权暂存同一来源 IP 的磁盘字节之和上限（默认 256MiB；与 budget 共用一值）
_FORWARD_ANON_IP_DISK_MAX = max(0, int(_FORWARD_SPOOL_BUDGET.anon_ip_disk_budget))
# 落盘后的 body apikey 提取总时限（秒）：线程无法被终止，超时失败关闭并
# 置位停止事件让后台线程尽快退出，其结果一律丢弃
try:
    _FORWARD_APIKEY_EXTRACT_TIMEOUT_S = max(0.05, min(120.0, float(
        os.environ.get("IMAGEHUB_FORWARD_APIKEY_EXTRACT_TIMEOUT_S", "10"))))
except (TypeError, ValueError):
    _FORWARD_APIKEY_EXTRACT_TIMEOUT_S = 10.0


def _forward_active_count():
    with _FORWARD_ACTIVE_LOCK:
        return int(_FORWARD_ACTIVE)


def _forward_active_inc():
    global _FORWARD_ACTIVE
    with _FORWARD_ACTIVE_LOCK:
        _FORWARD_ACTIVE += 1


def _forward_active_dec():
    global _FORWARD_ACTIVE
    with _FORWARD_ACTIVE_LOCK:
        if _FORWARD_ACTIVE > 0:
            _FORWARD_ACTIVE -= 1


def _forward_anon_global_limit(limit=None):
    """匿名/body-key 可用的全局名额：为认证请求保留一部分全局槽位。"""
    lim = max(1, int(_FORWARD_INFLIGHT_MAX if limit is None else limit))
    reserve = max(0, int(_FORWARD_AUTH_RESERVE))
    # 小上限配置下保留额度不超过 1/4，避免匿名/body-key 在测试或小容量场景被饿死
    reserve = min(reserve, max(0, lim // 4))
    return max(0, lim - reserve)


def _forward_reserve_temp():
    """原子预留临时全局槽（先于便宜分类，覆盖鉴权 DB 工作）；返回 (token, reason)。"""
    global _FORWARD_ACTIVE
    limit = max(1, int(_FORWARD_INFLIGHT_MAX))
    with _FORWARD_ACTIVE_LOCK:
        if _FORWARD_ACTIVE >= limit:
            return None, "forward_inflight_limit"
        _FORWARD_ACTIVE += 1
        return {"mode": "temp", "ip": ""}, ""


def _forward_release_admission(token):
    """幂等释放 admission token 持有的全局/匿名/per-IP 计数（只释放一次）。"""
    global _FORWARD_ACTIVE, _FORWARD_ANON_ACTIVE
    if not isinstance(token, dict):
        return False
    with _FORWARD_ACTIVE_LOCK:
        mode = token.get("mode")
        if mode in (None, "released"):
            return False
        if _FORWARD_ACTIVE > 0:
            _FORWARD_ACTIVE -= 1
        if mode == "anon":
            if _FORWARD_ANON_ACTIVE > 0:
                _FORWARD_ANON_ACTIVE -= 1
            ip_key = str(token.get("ip") or "unknown")
            cur = _FORWARD_IP_ACTIVE.get(ip_key, 0) - 1
            if cur > 0:
                _FORWARD_IP_ACTIVE[ip_key] = cur
            else:
                _FORWARD_IP_ACTIVE.pop(ip_key, None)
        token["mode"] = "released"
        token["ip"] = ""
        return True


def _forward_upgrade_admission_to_auth(token):
    """把匿名/per-IP token 原子升级为认证全局 token（不改变全局计数、不双份）。"""
    global _FORWARD_ANON_ACTIVE
    if not isinstance(token, dict):
        return False
    with _FORWARD_ACTIVE_LOCK:
        mode = token.get("mode")
        if mode == "auth":
            return True
        if mode != "anon":
            return False
        ip_key = str(token.get("ip") or "unknown")
        if _FORWARD_ANON_ACTIVE > 0:
            _FORWARD_ANON_ACTIVE -= 1
        cur = _FORWARD_IP_ACTIVE.get(ip_key, 0) - 1
        if cur > 0:
            _FORWARD_IP_ACTIVE[ip_key] = cur
        else:
            _FORWARD_IP_ACTIVE.pop(ip_key, None)
        token["mode"] = "auth"
        token["ip"] = ""
        return True


def _forward_admit_after_identity(token, authenticated=True, client_ip=None):
    """临时槽 -> 认证全局槽或匿名/per-IP 槽。

    - 认证：保留同一全局槽，仅标记 auth；
    - 匿名/body-key：检查匿名保留额度与 per-IP 上限后原子转换；失败立即
      释放临时槽且只释放一次，返回 (False, reason)。
    """
    global _FORWARD_ACTIVE, _FORWARD_ANON_ACTIVE
    if not isinstance(token, dict):
        return False, "forward_inflight_limit"
    with _FORWARD_ACTIVE_LOCK:
        mode = token.get("mode")
        if mode == "released":
            return False, "forward_inflight_limit"
        if authenticated:
            if mode == "anon":
                ip_key = str(token.get("ip") or "unknown")
                if _FORWARD_ANON_ACTIVE > 0:
                    _FORWARD_ANON_ACTIVE -= 1
                cur = _FORWARD_IP_ACTIVE.get(ip_key, 0) - 1
                if cur > 0:
                    _FORWARD_IP_ACTIVE[ip_key] = cur
                else:
                    _FORWARD_IP_ACTIVE.pop(ip_key, None)
            token["mode"] = "auth"
            token["ip"] = ""
            return True, ""
        if mode == "anon":
            return True, ""
        if mode != "temp":
            return False, "forward_inflight_limit"
        anon_limit = _forward_anon_global_limit()
        if anon_limit <= 0 or _FORWARD_ANON_ACTIVE >= anon_limit:
            if _FORWARD_ACTIVE > 0:
                _FORWARD_ACTIVE -= 1
            token["mode"] = "released"
            token["ip"] = ""
            return False, "forward_anon_reserved"
        ip_key = str(client_ip or "unknown")
        per_ip = max(1, int(_FORWARD_ANON_PER_IP_MAX))
        if _FORWARD_IP_ACTIVE.get(ip_key, 0) >= per_ip:
            if _FORWARD_ACTIVE > 0:
                _FORWARD_ACTIVE -= 1
            token["mode"] = "released"
            token["ip"] = ""
            return False, "forward_source_limit"
        _FORWARD_ANON_ACTIVE += 1
        _FORWARD_IP_ACTIVE[ip_key] = _FORWARD_IP_ACTIVE.get(ip_key, 0) + 1
        token["mode"] = "anon"
        token["ip"] = ip_key
        return True, ""


def _forward_try_admit_ex(authenticated=True, client_ip=None):
    """兼容包装：临时槽 -> 分类转换；返回 (ok, reason)。"""
    token, reason = _forward_reserve_temp()
    if token is None:
        return False, reason
    return _forward_admit_after_identity(
        token, authenticated=authenticated, client_ip=client_ip)


def _forward_try_admit(authenticated=True, client_ip=None):
    """原子检查并预留名额；默认保持旧调用方式（认证/全局上限）。"""
    ok, _ = _forward_try_admit_ex(authenticated=authenticated,
                                  client_ip=client_ip)
    return ok


def _forward_release_admit(authenticated=True, client_ip=None):
    """与 _forward_try_admit_ex 配对释放全局/匿名/per-IP 计数并清理零桶。"""
    global _FORWARD_ACTIVE, _FORWARD_ANON_ACTIVE
    with _FORWARD_ACTIVE_LOCK:
        if _FORWARD_ACTIVE > 0:
            _FORWARD_ACTIVE -= 1
        if not authenticated:
            if _FORWARD_ANON_ACTIVE > 0:
                _FORWARD_ANON_ACTIVE -= 1
            ip_key = str(client_ip or "unknown")
            cur = _FORWARD_IP_ACTIVE.get(ip_key, 0) - 1
            if cur > 0:
                _FORWARD_IP_ACTIVE[ip_key] = cur
            else:
                _FORWARD_IP_ACTIVE.pop(ip_key, None)


def _forward_anon_active_count():
    with _FORWARD_ACTIVE_LOCK:
        return int(_FORWARD_ANON_ACTIVE)


def _forward_per_ip_active(client_ip):
    key = str(client_ip or "unknown")
    with _FORWARD_ACTIVE_LOCK:
        return int(_FORWARD_IP_ACTIVE.get(key, 0))


def _forward_ip_active_total():
    with _FORWARD_ACTIVE_LOCK:
        return sum(int(v) for v in _FORWARD_IP_ACTIVE.values())


class _ForwardLease:
    """单次中心转发的在途计数与迟到 worker 防派发状态机（锁内幂等）。

    进入转发范围即由调用方 inc 并置 counted=True。`_do` 入口调用
    `worker_start()`：若外层已经结束而 worker 尚未启动，返回 False，
    `_do` 不再向上游发请求。已启动 worker 在外层取消时继续计数到线程结束；
    未启动则 outer_done 释放，迟到 worker 不会重新计入或转发。
    """

    def __init__(self, admission=None):
        self._lock = threading.Lock()
        self._counted = True
        self._worker_started = False
        self._worker_done = False
        self._outer_done = False
        self._admission = admission if isinstance(admission, dict) else None

    def _release_counted(self):
        if self._admission is None:
            _forward_active_dec()
        else:
            _forward_release_admission(self._admission)

    def upgrade_to_authenticated(self):
        """body apikey 验证成功后把匿名/IP 预留原子升级为认证全局槽。"""
        if self._admission is not None:
            _forward_upgrade_admission_to_auth(self._admission)

    def worker_start(self):
        with self._lock:
            if self._worker_started or self._worker_done:
                return False
            if self._outer_done:
                return False
            self._worker_started = True
            return True

    def worker_done(self):
        with self._lock:
            if self._worker_done:
                return
            self._worker_done = True
            if self._counted:
                self._counted = False
                self._release_counted()

    def outer_done(self):
        with self._lock:
            if self._outer_done:
                return
            self._outer_done = True
            if not self._worker_started and self._counted:
                self._counted = False
                self._release_counted()

    def retry_reset(self):
        """节点明确 not_admitted 后进入新放置尝试：保留请求级准入计数，
        仅重置本轮 worker 状态机（不释放 admission）。"""
        with self._lock:
            if self._outer_done or not self._worker_started:
                return False
            self._worker_started = False
            self._worker_done = False
            return True

    def response_handoff(self):
        """worker 已拿到上游响应，是否可交给响应流继续持有计数。"""
        with self._lock:
            if self._worker_done or self._outer_done:
                return False
            return True

# 路径 -> 域；受管域一律经中心放置器自动选 server/group（无 domain_targets 偏好）
_FORWARD_DOMAIN_RULES = (
    # 先精确分类 /v1/audio/*，再收窄图像前缀，避免 /v1/ 一刀切把 TTS/ASR 送到 IMG
    ("/v1/audio/speech", "TTS"),
    ("/v1/audio/transcriptions", "ASR"),
    ("/api/tts/", "TTS"),
    ("/api/asr/", "ASR"),
    ("/api/video/", "VID"),
    ("/video/", "VID"),
    ("/api/design/", "IMG"),
    ("/v1/design/", "IMG"),
    ("/v1/images/", "IMG"),
    ("/api/compare", "IMG"),
    ("/api/edit", "IMG"),
    ("/api/history", "IMG"),
    ("/api/jobs/", "IMG"),
    ("/image/", "IMG"),
    ("/thumb/", "IMG"),
    ("/ocr/mineru/", "OCR"),
    ("/paddleocr/", "PADDLEOCR"),
)


def _path_domain(path):
    for pre, dom in _FORWARD_DOMAIN_RULES:
        if path == pre or path.startswith(pre.rstrip("/") + "/") or \
                (pre.endswith("/") and path.startswith(pre)):
            return dom
    return ""


_FWD_TOKEN_CACHE = {"at": 0.0, "tokens": {}}


def _fwd_tokens():
    """Agent 明文令牌缓存（5s），避免每个转发请求同步读盘。"""
    now = time.time()
    if now - _FWD_TOKEN_CACHE["at"] > 5:
        _FWD_TOKEN_CACHE["tokens"] = _agent_plain_tokens()
        _FWD_TOKEN_CACHE["at"] = now
    return _FWD_TOKEN_CACHE["tokens"]


_FORWARD_PLACE = "PLACE"


def _forward_target(path):
    """路由目标 seam：返回 (url_prefix_or_marker, token, sid)。

    - 受管域（IMG/VID/TTS/ASR/OCR/PADDLEOCR）：一律返回
      ``(_FORWARD_PLACE, None, "")``，必须由中心放置器按有效模型配置/心跳/
      容量/数据位置自动选择 server/group 并预分配租约；不读取
      ``domain_targets``，也不回退全局 ``IMAGEHUB_DOMAIN_URL`` 单机兜底。
    - 非托管本地/多域状态路径（如 ``/api/status``）：保留原有全局
      ``DOMAIN_URL`` 兜底（未配置时返回 ``(None, None, "")`` 走本地路由）。
    """
    dom = _path_domain(path)
    if dom:
        return _FORWARD_PLACE, None, ""
    if DOMAIN_URL:
        return DOMAIN_URL, DOMAIN_TOKEN, ""
    return None, None, ""


def _forward_is_read_only(path, method):
    if method not in ("GET", "HEAD"):
        return False
    return any(path == p or path.startswith(p.rstrip("/") + "/")
               or (p.endswith("/") and path.startswith(p))
               for p in _FORWARD_READ_ONLY)


def _forward_header(request, name, default=""):
    headers = getattr(request, "headers", None)
    if headers is None:
        return default
    try:
        val = headers.get(name)
    except Exception:
        val = None
    if val is not None:
        return val
    try:
        lname = name.lower()
        for k, v in headers.items():
            if str(k).lower() == lname:
                return v
    except Exception:
        pass
    return default


def _forward_declared_content_length(request):
    raw = _forward_header(request, "content-length", "")
    if raw is None or raw == "":
        return None
    try:
        n = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return n if n >= 0 else None


def _forward_session_user(request):
    try:
        sess = getattr(request, "session", None) or {}
    except Exception:
        sess = {}
    if not isinstance(sess, dict):
        return None
    user = sess.get("user")
    return user if isinstance(user, dict) and user else None


def _forward_pre_auth_ok(request):
    """仅用 session/Bearer/X-Api-Key/query apikey 预鉴权，不读取请求体。"""
    if _forward_session_user(request):
        return True
    try:
        if _api_key_user(request):
            return True
    except Exception:
        pass
    xk = str(_forward_header(request, "x-api-key", "")).strip()
    if xk:
        try:
            if _key_valid(xk)[0]:
                return True
        except Exception:
            pass
    q = ""
    try:
        q = request.query_params.get("apikey") or ""
    except Exception:
        q = ""
    if q:
        try:
            if _key_valid(q)[0]:
                return True
        except Exception:
            pass
    return False


def _forward_body_auth_supported(request):
    """body apikey 兼容路径：仅 JSON（或无 Content-Type）请求。

    大 multipart/二进制请求未预鉴权时直接 401，不解析、不占用暂存盘。
    """
    ct = str(_forward_header(request, "content-type", "")).strip()
    main = ct.split(";", 1)[0].strip().lower()
    if not main:
        return True
    return main == "application/json" or main.endswith("+json")


def _forward_auth_ok(request, body=None):
    # 中心侧先鉴权，避免成为匿名请求的“替身”；body=None 时仅做头部/会话预鉴权
    if _forward_pre_auth_ok(request):
        return True
    if body is None:
        return False
    try:
        d = json.loads(body or b"{}")
    except Exception:
        d = {}
    if isinstance(d, dict) and d.get("apikey"):
        try:
            ok, _ = _key_valid(str(d["apikey"]))
        except Exception:
            ok = False
        if ok:
            return True
    return False


_FORWARD_SCAN_WS_RE = re.compile(rb"[ \t\r\n]+")
_FORWARD_SCAN_STRUCT_RE = re.compile(rb'["{}\[\]]')
_FORWARD_SCAN_BARE_RE = re.compile(rb"[^ \t\r\n,}\]]+")
_FORWARD_BACKSLASH = bytes((92,))


class _ForwardScanStopped(Exception):
    """提取线程的协作式停止信号（提取总时限已到）；不属于 JSON 语义。"""


class _ForwardChunkCursor:
    """跨分块字节游标：用 C 实现的 bytes.find / 正则在分块上定位结构字节与
    转义，不对大字符串内容做 Python 逐字节循环，扫描代价与请求体大小线性。

    状态机与原逐字节版本逐条一致（tests/test_forward_spool.py 的行为基准）；
    ``stop`` 置位后，在取下一分块前抛 ``_ForwardScanStopped``。
    """

    def __init__(self, chunks, stop=None):
        self._it = iter(chunks)
        self._buf = b""
        self._pos = 0
        self._eof = False
        self._stop = stop

    def _fill(self):
        if self._pos < len(self._buf):
            return True
        if self._eof:
            return False
        stop = self._stop
        while True:
            if stop is not None and stop.is_set():
                raise _ForwardScanStopped()
            try:
                chunk = next(self._it)
            except StopIteration:
                self._buf = b""
                self._pos = 0
                self._eof = True
                return False
            if chunk is None:
                continue
            if isinstance(chunk, memoryview):
                chunk = chunk.tobytes()
            elif isinstance(chunk, bytearray):
                chunk = bytes(chunk)
            elif not isinstance(chunk, bytes):
                chunk = bytes(chunk)
            self._buf = chunk
            self._pos = 0
            if chunk:
                return True

    def peek(self):
        if not self._fill():
            return -1
        return self._buf[self._pos]

    def get(self):
        b = self.peek()
        if b != -1:
            self._pos += 1
        return b

    def skip_ws(self):
        while True:
            if not self._fill():
                return -1
            m = _FORWARD_SCAN_WS_RE.match(self._buf, self._pos)
            if m is None:
                return self._buf[self._pos]
            self._pos = m.end()

    def _skip_escape(self):
        """已消费反斜杠：跳过被转义的字符（u 转义再跳 4 个十六进制位）。"""
        eb = self.get()
        if eb == -1:
            return False
        if eb == 117:  # u
            for _ in range(4):
                if self.get() == -1:
                    return False
        return True

    def skip_string(self):
        """当前已消费开头引号；跳到闭合引号（未闭合返回 False）。"""
        while True:
            if not self._fill():
                return False
            buf = self._buf
            start = self._pos
            q = buf.find(b'"', start)
            bs = buf.find(_FORWARD_BACKSLASH, start)
            if bs != -1 and (q == -1 or bs < q):
                self._pos = bs + 1
                if not self._skip_escape():
                    return False
                continue
            if q != -1:
                self._pos = q + 1
                return True
            self._pos = len(buf)

    def read_string(self, max_collect=8192):
        """当前已消费开头引号；返回 (decoded_or_None, closed_ok)。"""
        out = bytearray()
        truncated = False

        def append(seg):
            nonlocal truncated
            if not seg or truncated:
                return
            room = max_collect - len(out)
            if len(seg) > room:
                if room > 0:
                    out.extend(seg[:room])
                truncated = True
            else:
                out.extend(seg)

        while True:
            if not self._fill():
                return None, False
            buf = self._buf
            start = self._pos
            q = buf.find(b'"', start)
            bs = buf.find(_FORWARD_BACKSLASH, start)
            if q != -1 and (bs == -1 or q < bs):
                if q > start:
                    append(buf[start:q])
                self._pos = q + 1
                if truncated:
                    return None, True
                try:
                    return json.loads(b'"' + bytes(out) + b'"'), True
                except Exception:
                    return None, True
            if bs != -1:
                if bs > start:
                    append(buf[start:bs])
                self._pos = bs + 1
                eb = self.get()
                if eb == -1:
                    return None, False
                if eb == 117:
                    seq = bytearray((92, eb))
                    for _ in range(4):
                        hb = self.get()
                        if hb == -1:
                            return None, False
                        seq.append(hb)
                    append(bytes(seq))
                else:
                    append(bytes((92, eb)))
                continue
            append(buf[start:])
            self._pos = len(buf)

    def skip_value(self, first):
        if first == -1:
            return False
        if first == 34:  # "
            self.get()  # 消费开头引号
            return self.skip_string()
        if first in (123, 91):  # { [
            self.get()
            depth = 1
            while depth > 0:
                if not self._fill():
                    return False
                pos = self._pos
                while True:
                    m = _FORWARD_SCAN_STRUCT_RE.search(self._buf, pos)
                    if m is None:
                        self._pos = len(self._buf)
                        break
                    c = m.group(0)[0]
                    self._pos = m.start() + 1
                    if c == 34:
                        if not self.skip_string():
                            return False
                        # skip_string 可能已跨越多个分块：从当前 _pos 继续
                        break
                    if c in (123, 91):
                        depth += 1
                    else:
                        depth -= 1
                        if depth == 0:
                            return True
                    pos = self._pos
        if first in (125, 93, 44, 58):
            return False
        while True:
            if not self._fill():
                return True
            m = _FORWARD_SCAN_BARE_RE.match(self._buf, self._pos)
            if m is None:
                return True
            self._pos = m.end()


def _forward_scan_toplevel_string(cur, field="apikey"):
    """顶层 JSON 对象逐键扫描：返回最后一个 ``field`` 字符串值，畸形返回空串。"""
    b = cur.skip_ws()
    if b != 123:  # {
        return ""
    cur.get()
    result = ""
    while True:
        b = cur.skip_ws()
        if b == -1:
            return ""
        if b == 125:  # }
            return result
        if b == 44:
            cur.get()
            continue
        if b != 34:
            return ""
        cur.get()
        key, ok = cur.read_string(max_collect=256)
        if not ok or not isinstance(key, str):
            return ""
        b = cur.skip_ws()
        if b != 58:  # :
            return ""
        cur.get()
        b = cur.skip_ws()
        if key == field:
            if b == 34:
                cur.get()
                val, vok = cur.read_string(max_collect=4096)
                if not vok:
                    return ""
                result = val if isinstance(val, str) else ""
            else:
                if not cur.skip_value(b):
                    return ""
                result = ""
        else:
            if not cur.skip_value(b):
                return ""
        b = cur.skip_ws()
        if b == 125:
            return result
        if b == 44:
            cur.get()
            continue
        return ""


def _forward_extract_json_string_stream(spool, field="apikey", stop=None):
    """从暂存流中提取顶层 JSON 对象的字符串字段，避免大请求整体进内存。

    ``stop`` 已置位（提取总时限已到）时不读盘直接返回空串；扫描中置位则在
    下一分块前停止并返回空串。
    """
    if stop is not None and stop.is_set():
        return ""
    if spool.size <= 0:
        return ""
    if spool.size <= 1024 * 1024:
        try:
            d = json.loads(spool.read_all() or b"{}")
        except Exception:
            return ""
        if isinstance(d, dict):
            val = d.get(field)
            if isinstance(val, str):
                return val
            if field == "apikey" and val:
                try:
                    return str(val)
                except Exception:
                    return ""
        return ""
    cur = _ForwardChunkCursor(spool.iter_chunks_sync(64 * 1024), stop=stop)
    try:
        return _forward_scan_toplevel_string(cur, field)
    except _ForwardScanStopped:
        return ""


def _forward_spool_apikey(spool, stop=None):
    """从暂存提取 body apikey；``stop`` 已置位则不读盘直接返回空串。"""
    if stop is not None and stop.is_set():
        return ""
    try:
        return _forward_extract_json_string_stream(spool, "apikey", stop=stop)
    except forward_spool.SpoolError:
        raise
    except Exception:
        return ""


def _forward_spool_error_response(exc):
    status = int(getattr(exc, "status_code", 503) or 503)
    payload = {"error": getattr(exc, "error", "spool_error")}
    reason = getattr(exc, "reason", None)
    if reason:
        payload["reason"] = reason
    limit = getattr(exc, "limit", None)
    if limit is not None:
        payload["limit"] = limit
    return JSONResponse(payload, status_code=status)


def _forward_spool_quota_response(exc):
    """暂存配额不足（含未鉴权/每来源 IP 上限）：统一 429 语义。"""
    payload = {"error": "暂存配额已满", "reason": getattr(exc, "reason", None)}
    limit = getattr(exc, "limit", None)
    if limit is not None:
        payload["limit"] = limit
    return JSONResponse(payload, status_code=429)


class _ForwardExtractTimeout(Exception):
    """落盘后的 body apikey 提取超过总时限（失败关闭，映射 503）。"""


async def _forward_extract_apikey_bounded(spool):
    """在工作线程提取落盘请求体的 apikey，受总时限约束。

    线程无法被终止：``abandon_on_cancel`` 保证时限一到调用方立即得到控制，
    随后置位停止事件让提取线程在下一个分块前退出；其返回值被丢弃，不会在
    时限之后改动任何共享状态。spool 与计量的释放由调用方 finally 完成。
    """
    stop = threading.Event()
    try:
        return await asyncio.wait_for(
            anyio.to_thread.run_sync(_forward_spool_apikey, spool, stop,
                                     abandon_on_cancel=True),
            timeout=_FORWARD_APIKEY_EXTRACT_TIMEOUT_S)
    except asyncio.TimeoutError:
        stop.set()
        raise _ForwardExtractTimeout() from None


_NODE_ALLOW_EXACT = ("/api/status", "/api/models", "/api/queue", "/api/gpu",
                     "/api/version", "/api/compare", "/api/edit",
                     "/api/config/status", "/api/internal/image/release",
                     "/api/internal/preload")
_NODE_ALLOW_PREFIX = ("/v1/", "/api/design/", "/api/video/", "/api/tts/",
                      "/api/asr/", "/api/history", "/api/jobs/", "/image/",
                      "/thumb/", "/video/", "/api/internal/video/",
                      "/api/internal/objects/")


def _node_allowed(path):
    return (path in _NODE_ALLOW_EXACT
            or any(path.startswith(p) for p in _NODE_ALLOW_PREFIX))


# 中心 → 节点：网页会话身份 payload（Base64URL JSON）+ 独立 HMAC-SHA256 签名。
# 密钥使用中心与节点共用的专用环境变量 IMAGEHUB_IDENTITY_KEY，不复用
# 随请求发送的 Agent Token / NODE_TOKEN；缺失时两端 fail-closed。
# 节点只有在 X-Node-Token 校验通过、且签名/过期/一次性 nonce 全部通过后，
# 才把身份写入 request.scope["forwarded_user"]（仅本请求有效，不写 session）。
FORWARD_USER_HEADER = "X-Imagehub-User"
FORWARD_SIG_HEADER = "X-Imagehub-User-Signature"
_FORWARD_REQUEST_DROP = frozenset({
    "host", "content-length", "x-agent-token", "x-node-token",
    "x-tts-gateway-dispatched", "cookie",
    FORWARD_USER_HEADER.lower(), FORWARD_SIG_HEADER.lower(),
}) | _FORWARD_HOP_BY_HOP
# 受信放置/路由头前缀（小写）：客户端提供的同名头在构造上游请求时按前缀
# 整体剥离（精确匹配集合无法枚举 x-aster-* 的全部变体）。这些头只能由中心
# 在后续任务（任务 10）从 placement 记录注入，且必须在该过滤之后再注入。
_FORWARD_TRUSTED_HEADER_PREFIX = "x-aster-"
_FORWARD_USER_FIELDS = ("id", "username", "display_name")
_FORWARD_USER_STR_MAX = 200
_FORWARD_USER_B64_MAX = 4096
_FORWARD_USER_TTL = 60          # 秒；中心签发到节点验签的最大有效期
_FORWARD_EXP_SKEW = 5           # 秒；允许的时钟偏差（过去 5s / 未来 65s）
_FORWARD_SIG_LEN = 64           # HMAC-SHA256 hex
_FORWARD_NONCE_USER_MAX = 1000      # 每 principal（id/username）独立上限
_FORWARD_NONCE_GLOBAL_MAX = 10000   # 全局硬上限；满则 fail-closed
_FORWARD_NONCES = {}                # nonce -> exp（全局去重）
_FORWARD_NONCES_BY_USER = {}        # principal -> {nonce: exp}
_FORWARD_NONCE_LOCK = threading.Lock()


def _forward_sign(payload, key):
    """对身份 payload 字符串做 HMAC-SHA256，返回 hex。"""
    return hmac.new(str(key).encode("utf-8"), payload.encode("ascii"),
                    hashlib.sha256).hexdigest()


def _forward_nonce_accept(nonce, exp, principal):
    """一次性 nonce：按 principal 分桶 + 全局硬上限，绝不淘汰存活 nonce。

    - 重复 nonce 直接拒绝；
    - 每次先清理过期项（保留 exp 后 5s 时钟偏差内的项，避免提前放行重放）；
    - 单用户满只拒绝该用户；全局满则 fail-closed 拒绝新请求；
    - 任何情况下都不淘汰仍存活的 nonce，避免重放绕过。
    """
    now = time.time()
    with _FORWARD_NONCE_LOCK:
        if nonce in _FORWARD_NONCES:
            return False
        expire_before = now - _FORWARD_EXP_SKEW
        for p in list(_FORWARD_NONCES_BY_USER):
            bucket = _FORWARD_NONCES_BY_USER[p]
            for n in [n for n, e in bucket.items() if e < expire_before]:
                bucket.pop(n, None)
                _FORWARD_NONCES.pop(n, None)
            if not bucket:
                _FORWARD_NONCES_BY_USER.pop(p, None)
        bucket = _FORWARD_NONCES_BY_USER.get(principal) or {}
        if len(bucket) >= _FORWARD_NONCE_USER_MAX:
            return False
        if len(_FORWARD_NONCES) >= _FORWARD_NONCE_GLOBAL_MAX:
            return False
        if not _FORWARD_NONCES_BY_USER.get(principal):
            _FORWARD_NONCES_BY_USER[principal] = bucket
        bucket[nonce] = exp
        _FORWARD_NONCES[nonce] = exp
        return True


def _encode_forward_user(user, key):
    """生成 (payload, signature)；无密钥或无有效身份返回空串。"""
    if not key or not isinstance(user, dict):
        return "", ""
    out = {}
    for k in _FORWARD_USER_FIELDS:
        v = user.get(k)
        if v is None or isinstance(v, (dict, list)):
            continue
        s = str(v).strip()[:_FORWARD_USER_STR_MAX]
        if s:
            out[k] = s
    if not out.get("id") and not out.get("username"):
        return "", ""
    out["is_admin"] = user.get("is_admin") is True
    out["exp"] = int(time.time()) + _FORWARD_USER_TTL
    out["nonce"] = secrets.token_urlsafe(16)
    raw = json.dumps(out, ensure_ascii=False,
                     separators=(",", ":")).encode("utf-8")
    payload = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return payload, _forward_sign(payload, key)


def _decode_forward_user(raw, signature, key):
    """校验签名/过期/重放后返回身份；任何失败返回 None，不抛异常。"""
    try:
        if not key or not raw or not signature:
            return None
        payload = str(raw).strip()
        sig = str(signature).strip()
        if not payload or len(payload) > _FORWARD_USER_B64_MAX:
            return None
        # 严格字符集校验：即使有 HMAC，也先拒绝非法 base64/签名形态
        if not re.fullmatch(r"[A-Za-z0-9_-]+", payload):
            return None
        if len(sig) != _FORWARD_SIG_LEN or not re.fullmatch(r"[0-9a-f]+", sig):
            return None
        if not hmac.compare_digest(_forward_sign(payload, key), sig):
            return None
        pad = "=" * (-len(payload) % 4)
        raw_bytes = base64.b64decode(payload + pad, altchars=b"-_",
                                     validate=True)
        obj = json.loads(raw_bytes.decode("utf-8"))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    raw_exp = obj.get("exp")
    # exp 必须是 int（拒绝 bool/字符串），并限制在过去 5s ~ 未来 65s
    if isinstance(raw_exp, bool) or not isinstance(raw_exp, int):
        return None
    now = int(time.time())
    if (raw_exp < now - _FORWARD_EXP_SKEW
            or raw_exp > now + _FORWARD_USER_TTL + _FORWARD_EXP_SKEW):
        return None
    exp = raw_exp
    nonce = obj.get("nonce")
    if not isinstance(nonce, str) or not (8 <= len(nonce) <= 128):
        return None
    out = {}
    for k in _FORWARD_USER_FIELDS:
        v = obj.get(k)
        if v is None or isinstance(v, (dict, list)):
            continue
        s = str(v).strip()[:_FORWARD_USER_STR_MAX]
        if s:
            out[k] = s
    if not out.get("id") and not out.get("username"):
        return None
    out["is_admin"] = obj.get("is_admin") is True
    principal = (("id:" + out["id"]) if out.get("id")
                 else ("user:" + out["username"]))
    if not _forward_nonce_accept(nonce, exp, principal):
        return None
    return out


def _request_user(request):
    """统一身份读取：节点转发身份（仅本请求）优先，其次网页 session。"""
    if request is None:
        return {}
    forwarded = request.scope.get("forwarded_user")
    if isinstance(forwarded, dict) and forwarded:
        return forwarded
    try:
        sess = request.session or {}
    except Exception:
        sess = {}
    if not isinstance(sess, dict):
        return {}
    u = sess.get("user") or {}
    return u if isinstance(u, dict) else {}


@app.middleware("http")
async def _node_gate(request: Request, call_next):
    if APP_ROLE != "node":
        return await call_next(request)
    if NODE_TOKEN:
        got = (request.headers.get("x-node-token") or "").strip()
        if not hmac.compare_digest(got, NODE_TOKEN):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        # 先验 X-Node-Token，再验身份 payload 的 HMAC/过期/nonce；
        # 身份只放 request.scope，绝不写 session，避免签出可重放 Cookie。
        forwarded = _decode_forward_user(
            request.headers.get(FORWARD_USER_HEADER),
            request.headers.get(FORWARD_SIG_HEADER),
            IDENTITY_KEY)
        if forwarded:
            request.scope["forwarded_user"] = forwarded
    # 白名单判定与 Starlette 路由同源：用不受 Host 头影响的 scope["path"]
    confusion = _forward_target_confusion(request)
    if confusion:
        return _forward_target_confusion_response(confusion)
    path = _forward_scope_path(request)
    if not _node_allowed(path):
        return JSONResponse({"error": "not found"}, status_code=404)
    return await call_next(request)


_FORWARD_HOST_BAD_CHARS = frozenset("/?#")
_FORWARD_PATH_BAD_CHARS = frozenset("?#")


def _forward_is_control(c):
    """C0 控制字符（0x00–0x1f）、DEL（0x7f）与 C1 控制字符（0x80–0x9f）。"""
    o = ord(c)
    return o < 0x20 or 0x7f <= o <= 0x9f


def _forward_scope_path(request):
    """不受 Host 头影响的规范化请求路径：ASGI ``scope["path"]``（服务端已
    解码、不含 query）。前缀/只读/域判定与本地路由同源；转发仍用原始
    ``scope["raw_path"]``（见 ``_forward_raw_path``）。"""
    try:
        scope = request.scope
        path = scope.get("path") if isinstance(scope, dict) else None
    except Exception:
        path = None
    if path is None or not str(path):
        # 没有 scope 的请求对象（真实 ASGI Request 必有 scope）：退回 url.path
        try:
            return str(request.url.path or "")
        except Exception:
            return ""
    return str(path)


def _forward_has_scope_path(request):
    try:
        scope = request.scope
    except Exception:
        return False
    return isinstance(scope, dict) and scope.get("path") is not None


def _forward_target_confusion(request):
    """判定串与转发串是否可能分歧；返回原因字符串（调用方 400）或空串。

    Starlette 的 ``request.url`` 用 ``Host`` 头 + ``scope["path"]`` 重拼后再
    切分：Host 含路径分隔符或 ``?`` ``#`` 时 ``request.url.path`` 会偏离
    ``scope["path"]``；路径解码后含 ``?`` ``#``（原请求的 ``%3F`` ``%23``）
    同样会在重拼时被切开。转发用 ``scope["raw_path"]``，两者一旦分歧，
    以 ``request.url.path`` 做的前缀/只读/域判定就可被绕过。
    """
    host = str(_forward_header(request, "host", "") or "")
    for c in host:
        if (c in _FORWARD_HOST_BAD_CHARS or c == chr(92)
                or _forward_is_control(c)):
            return "bad_host"
    path = _forward_scope_path(request)
    for c in path:
        # 与 Host 同口径：C0/C1 控制字符与 DEL 一律失败关闭。按解码后字符的
        # 码点判定，中文等多字节 UTF-8 路径的码点不在该区间，不受影响
        if c in _FORWARD_PATH_BAD_CHARS or _forward_is_control(c):
            return "bad_path"
    if not _forward_has_scope_path(request):
        # 判定串即 request.url.path，无转发串可比（无 scope 的请求对象）
        return ""
    try:
        if request.url.path != path:
            return "path_mismatch"
    except Exception:
        return "path_mismatch"
    return ""


def _forward_target_confusion_response(reason):
    return JSONResponse({"error": "非法请求目标", "reason": reason},
                        status_code=400)


def _forward_client_ip(request):
    """取 ASGI client 源地址（不信任可伪造转发头）；缺失归入 unknown。"""
    client = None
    try:
        client = request.scope.get("client")
    except Exception:
        client = None
    if not client:
        try:
            client = getattr(request, "client", None)
        except Exception:
            client = None
    host = ""
    if isinstance(client, (tuple, list)) and client:
        host = str(client[0] or "").strip()
    elif client is not None:
        host = str(getattr(client, "host", "") or "").strip()
    return host[:128] if host else "unknown"


def _forward_admission_reject(reason):
    if reason == "forward_source_limit":
        return JSONResponse(
            {"error": "来源转发并发已满",
             "reason": reason,
             "limit": int(_FORWARD_ANON_PER_IP_MAX)},
            status_code=429)
    limit = (int(_forward_anon_global_limit())
             if reason == "forward_anon_reserved"
             else int(_FORWARD_INFLIGHT_MAX))
    return JSONResponse(
        {"error": "转发并发已满", "reason": reason, "limit": limit},
        status_code=503)


@app.middleware("http")
async def _center_forward(request: Request, call_next):
    if APP_ROLE != "center":
        return await call_next(request)
    # 判定与转发同源：前缀/只读/域判定一律用不受 Host 影响的 scope["path"]；
    # Host 或编码 ? / # 会让 request.url.path 偏离转发串（scope["raw_path"]），
    # 此类请求失败关闭——既不转发，也不落到中心本地路由
    confusion = _forward_target_confusion(request)
    if confusion:
        return _forward_target_confusion_response(confusion)
    path = _forward_scope_path(request)
    if not any(path == p or path.startswith(p.rstrip("/") + "/") or
               (p.endswith("/") and path.startswith(p))
               for p in _FORWARD_PREFIXES):
        return await call_next(request)
    # 1) 先原子预留临时全局槽：鉴权 DB 工作也受全局 512 约束且 deploy gate 不空闲
    token, reason = _forward_reserve_temp()
    if token is None:
        return _forward_admission_reject(reason)
    try:
        # 2) 廉价身份分类（不读请求体；临时槽已占）
        is_read_only = _forward_is_read_only(path, request.method)
        real_authed = bool(_forward_auth_ok(request, None))
        client_ip = "" if real_authed else _forward_client_ip(request)
        # 3) 临时槽原子转换为认证槽或匿名/per-IP 槽；转换失败立即释放
        ok, reason = _forward_admit_after_identity(
            token, authenticated=real_authed, client_ip=client_ip)
        if not ok:
            return _forward_admission_reject(reason)
        lease = _ForwardLease(admission=token)
    except BaseException:
        # 分类/转换异常：幂等释放临时槽（只释放一次）
        _forward_release_admission(token)
        raise
    try:
        return await _center_forward_inner(
            request, call_next, path, lease,
            identity=(real_authed, is_read_only))
    finally:
        lease.outer_done()


def _forward_raw_path(request, fallback_path):
    """保留客户端原始百分号编码路径；未编码中文/字节按 UTF-8 百分号编码。

    回退用 ``scope["path"]``（解码路径）而不是 ``request.url.path``：后者
    受 Host 头影响，可能与判定串不同源。
    """
    raw = None
    try:
        raw = request.scope.get("raw_path")
    except Exception:
        raw = None
    if isinstance(raw, bytes) and raw.startswith(b"/"):
        try:
            return quote_from_bytes(raw, safe=b"/:@!$&'()*+,;=-._~%")
        except Exception:
            pass
    path = fallback_path if isinstance(fallback_path, str) else None
    if path is None:
        path = _forward_scope_path(request)
    try:
        return quote(path, safe="/:@!$&'()*+,;=-._~")
    except Exception:
        return path or "/"


def _forward_raw_query(request):
    # 只信 scope["query_string"]：request.url.query 由 Host 头重拼而来，Host
    # 含 ? 时会被带偏；scope 缺失时视为无 query
    try:
        raw = request.scope.get("query_string")
    except Exception:
        raw = None
    if isinstance(raw, bytes):
        if not raw:
            return ""
        try:
            return quote_from_bytes(raw,
                                    safe=b"/?:@!$&'()*+,;=-._~%[]")
        except Exception:
            pass
    return ""


# ==================== Task10：OCR/PADDLEOCR 命名空间与中心放置路由 ====================
# 机器契约为 docs/contracts/ocr-paddleocr-routes.json；这里是中心实际映射表，
# 测试逐条对齐（路径模式/方法/域/模型/kind/端口/object_kind/upstream_path）。
_OCR_TARGET_PORTS = {"OCR": 5555, "PADDLEOCR": 5562}
_OCR_NAMESPACE_PREFIX = {"OCR": "/ocr/mineru", "PADDLEOCR": "/paddleocr"}
_OCR_PADDLE_ROUTE_TABLE = (
    {"version": 1, "method": "POST", "path": "/ocr/mineru/file_parse",
     "upstream_path": "/file_parse", "domain": "OCR", "model": "mineru",
     "kind": "work", "target_port": 5555, "auth": "sso_or_api_key",
     "object_kind": "task"},
    {"version": 1, "method": "POST",
     "path": "/ocr/mineru/api/upload_with_progress",
     "upstream_path": "/api/upload_with_progress", "domain": "OCR",
     "model": "mineru", "kind": "work", "target_port": 5555,
     "auth": "sso_or_api_key", "object_kind": "upload"},
    {"version": 1, "method": "POST", "path": "/ocr/mineru/api/queue/start",
     "upstream_path": "/api/queue/start", "domain": "OCR",
     "model": "mineru", "kind": "work", "target_port": 5555,
     "auth": "sso_or_api_key", "object_kind": "task"},
    {"version": 1, "method": "GET", "path": "/ocr/mineru/api/tasks",
     "upstream_path": "/api/tasks", "domain": "OCR", "model": "mineru",
     "kind": "aggregate", "target_port": 5555, "auth": "sso_or_api_key",
     "object_kind": "task_collection"},
    {"version": 1, "method": "GET", "path": "/ocr/mineru/api/task/{id}",
     "upstream_path": "/api/task/{id}", "domain": "OCR", "model": "mineru",
     "kind": "read", "target_port": 5555, "auth": "sso_or_api_key",
     "object_kind": "task"},
    {"version": 1, "method": "GET", "path": "/ocr/mineru/api/download_zip",
     "upstream_path": "/api/download_zip", "domain": "OCR",
     "model": "mineru", "kind": "read", "target_port": 5555,
     "auth": "sso_or_api_key", "object_kind": "zip"},
    {"version": 1, "method": "GET",
     "path": "/ocr/mineru/api/v1/files/{id}/assets",
     "upstream_path": "/api/v1/files/{id}/assets", "domain": "OCR",
     "model": "mineru", "kind": "read", "target_port": 5555,
     "auth": "sso_or_api_key", "object_kind": "asset"},
    {"version": 1, "method": "GET", "path": "/ocr/mineru/asset",
     "upstream_path": "/asset", "domain": "OCR", "model": "mineru",
     "kind": "read", "target_port": 5555, "auth": "sso_or_api_key",
     "object_kind": "asset"},
    {"version": 1, "method": "GET",
     "path": "/ocr/mineru/output/raw/{path:path}",
     "upstream_path": "/output/raw/{path:path}", "domain": "OCR",
     "model": "mineru", "kind": "read", "target_port": 5555,
     "auth": "sso_or_api_key", "object_kind": "output"},
    {"version": 1, "method": "GET", "path": "/ocr/mineru/api/version",
     "upstream_path": "/api/version", "domain": "OCR", "model": "mineru",
     "kind": "read", "target_port": 5555, "auth": "sso_or_api_key",
     "object_kind": "none"},
    {"version": 1, "method": "GET", "path": "/ocr/mineru/health",
     "upstream_path": "/health", "domain": "OCR", "model": "mineru",
     "kind": "health", "target_port": 5555, "auth": "sso_or_api_key",
     "object_kind": "none"},
    {"version": 1, "method": "GET", "path": "/ocr/mineru/",
     "upstream_path": "/", "domain": "OCR", "model": "mineru",
     "kind": "static", "target_port": 5555, "auth": "sso_or_api_key",
     "object_kind": "none"},
    {"version": 1, "method": "POST", "path": "/paddleocr/layout-parsing",
     "upstream_path": "/layout-parsing", "domain": "PADDLEOCR",
     "model": "vl", "kind": "work", "target_port": 5562,
     "auth": "sso_or_api_key", "object_kind": "response_file"},
    {"version": 1, "method": "POST", "path": "/paddleocr/ocr",
     "upstream_path": "/ocr", "domain": "PADDLEOCR", "model": "v6",
     "kind": "work", "target_port": 5562, "auth": "sso_or_api_key",
     "object_kind": "response_file"},
    {"version": 1, "method": "GET", "path": "/paddleocr/health",
     "upstream_path": "/health", "domain": "PADDLEOCR", "model": None,
     "kind": "health", "target_port": 5562, "auth": "sso_or_api_key",
     "object_kind": "none"},
)
_OCR_ROUTE_REGEX_CACHE = {}


def _ocr_route_regex(pattern):
    rx = _OCR_ROUTE_REGEX_CACHE.get(pattern)
    if rx is not None:
        return rx
    out = []
    pos = 0
    for m in re.finditer(r"\{([A-Za-z_][A-Za-z0-9_]*)(?::([A-Za-z]+))?\}", pattern):
        out.append(re.escape(pattern[pos:m.start()]))
        name, conv = m.group(1), m.group(2)
        if conv == "path":
            out.append(f"(?P<{name}>.+)")
        else:
            out.append(f"(?P<{name}>[^/]+)")
        pos = m.end()
    out.append(re.escape(pattern[pos:]))
    rx = re.compile("^" + "".join(out) + "$")
    _OCR_ROUTE_REGEX_CACHE[pattern] = rx
    return rx


def _forward_path_has_bad_segments(decoded_path):
    if not isinstance(decoded_path, str) or not decoded_path.startswith("/"):
        return True
    if "\\" in decoded_path:
        return True
    # 只禁止路径穿越/空段；OCR output/raw 的其余编码内容保持原样
    for seg in decoded_path.split("/"):
        if seg in (".", ".."):
            return True
    return "//" in decoded_path


def _ocr_route_match(method, path):
    """按机器契约精确匹配中心 OCR/PADDLEOCR 路径（未知/未确认删除 fail-closed None）。"""
    meth = str(method or "").upper()
    if not isinstance(path, str) or _forward_path_has_bad_segments(path):
        return None
    for spec in _OCR_PADDLE_ROUTE_TABLE:
        if spec["method"] != meth:
            continue
        if "{" in spec["path"]:
            m = _ocr_route_regex(spec["path"]).match(path)
            if not m:
                continue
            params = {k: m.group(k) for k in m.groupdict()}
            if any(not v for v in params.values()):
                return None
            out = dict(spec)
            out["params"] = params
            return out
        if spec["path"] == path:
            out = dict(spec)
            out["params"] = {}
            return out
    return None


class _ForwardRouteError(Exception):
    def __init__(self, status_code, detail="", *, reason="", headers=None):
        self.status_code = int(status_code)
        self.detail = str(detail or "forward route error")
        self.reason = str(reason or "")
        self.headers = headers or {}
        super().__init__(self.detail)


def _forward_route_error_response(exc):
    payload = {"error": exc.detail}
    if exc.reason:
        payload["reason"] = exc.reason
    return JSONResponse(payload, status_code=int(exc.status_code),
                        headers=exc.headers or None)


def _forward_namespace_raw_path(request, prefix, expected_decoded_path):
    """剥离命名空间前缀并保留原始百分号编码；编码/解码不一致一律 400。"""
    try:
        raw = request.scope.get("raw_path")
    except Exception:
        raw = None
    path = _forward_scope_path(request)
    if not isinstance(raw, bytes) or not raw.startswith(b"/"):
        raw = path.encode("utf-8")
    prefix_b = prefix.encode("ascii")
    if not path.startswith(prefix):
        raise _ForwardRouteError(400, "非法命名空间路径", reason="namespace_prefix")
    if not raw.startswith(prefix_b):
        raise _ForwardRouteError(400, "命名空间路径编码不一致", reason="namespace_encoding")
    rest = raw[len(prefix_b):]
    try:
        raw_up = quote_from_bytes(rest, safe=b"/:@!$&'()*+,;=-._~%")
        decoded_rest = unquote(raw_up)
    except Exception:
        raise _ForwardRouteError(400, "命名空间路径编码非法", reason="namespace_encoding")
    if decoded_rest != expected_decoded_path:
        raise _ForwardRouteError(400, "命名空间路径解码不一致", reason="namespace_encoding")
    if not raw_up.startswith("/"):
        raw_up = "/" + raw_up
    return raw_up


# ---- 请求体字段读取（受现有有界暂存约束，不新增整包内存缓冲） ----
def _forward_json_object_small(spool, limit=1024 * 1024):
    if spool is None or getattr(spool, "size", 0) <= 0:
        return {}
    if spool.size > limit:
        return None
    try:
        d = json.loads(spool.read_all() or b"{}")
    except Exception:
        return None
    return d if isinstance(d, dict) else None


def _forward_json_string_field(spool, field):
    if spool is None or getattr(spool, "size", 0) <= 0:
        return ""
    if spool.size <= 1024 * 1024:
        d = _forward_json_object_small(spool)
        if isinstance(d, dict) and isinstance(d.get(field), str):
            return d.get(field)
        return ""
    try:
        return _forward_extract_json_string_stream(spool, field)
    except Exception:
        return ""


def _forward_form_or_query_field(spool, request, field, max_scan=262144):
    q = ""
    try:
        q = request.query_params.get(field) or ""
    except Exception:
        q = ""
    if q:
        return str(q)
    if spool is None or getattr(spool, "size", 0) <= 0:
        return ""
    ct = str(_forward_header(request, "content-type", "")).lower()
    try:
        first = spool.iter_chunks_sync(65536)
        buf = b""
        try:
            for chunk in first:
                buf += chunk
                if len(buf) >= max_scan:
                    break
        finally:
            try:
                first.close()
            except Exception:
                pass
    except Exception:
        return ""
    if "multipart/form-data" in ct:
        marker = ('name="%s"' % field).encode("utf-8")
        idx = buf.find(marker)
        if idx < 0:
            return ""
        head_end = buf.find(b"\r\n\r\n", idx)
        if head_end < 0:
            return ""
        val_start = head_end + 4
        val_end = buf.find(b"\r\n", val_start)
        if val_end < 0:
            val_end = len(buf)
        try:
            return buf[val_start:val_end].decode("utf-8", "strict").strip()
        except Exception:
            return ""
    if "application/x-www-form-urlencoded" in ct:
        m = re.search(rb"(?:^|&)" + re.escape(field.encode()) + rb"=([^&]+)", buf)
        if m:
            try:
                return unquote_plus(m.group(1).decode("ascii", "ignore")).strip()
            except Exception:
                return ""
    return ""


def _forward_read_json_fields(spool, fields):
    if spool is None or getattr(spool, "size", 0) <= 0:
        return {}
    if spool.size <= 1024 * 1024:
        d = _forward_json_object_small(spool)
        if not isinstance(d, dict):
            return {}
        return {k: d[k] for k in fields if k in d}
    out = {}
    for f in fields:
        v = _forward_json_string_field(spool, f)
        if v:
            out[f] = v
    return out


# ---- 受管域模型解析与中心放置 ----
_VIDEO_MODEL_TO_CONFIG = {"tela": "h3v", "h3ray": "h3ray",
                          "h3v": "h3v", "raylight": "h3ray", "k6": "k6"}
_DOMAIN_DEFAULT_MODEL = {
    "IMG": "qwen", "VID": "h3v", "TTS": "qwen3-tts",
    "ASR": "qwen3-asr-1.7b", "OCR": "mineru", "PADDLEOCR": "vl",
}


def _forward_domain_request_meta(domain, path, method, request, spool):
    """返回 (model_or_None, input_servers_or_None) 供中心放置选候选。"""
    dom = str(domain or "").upper()
    body_field = ""
    if method not in ("GET", "HEAD", "OPTIONS"):
        ct = str(_forward_header(request, "content-type", "")).lower()
        if "application/json" in ct or not ct or "+json" in ct:
            body_field = _forward_json_string_field(spool, "model")
        else:
            body_field = _forward_form_or_query_field(spool, request, "model")
    q_model = ""
    try:
        q_model = str(request.query_params.get("model") or "").strip()
    except Exception:
        q_model = ""
    raw_model = str(body_field or q_model or "").strip()
    if dom == "IMG":
        if path in ("/api/edit",):
            return "edit", None
        if path.startswith("/v1/design/") or path.startswith("/api/design/"):
            low = raw_model.lower()
            key = "qwen" if not low else MODEL_ALIASES.get(low, raw_model)
            return key, None
        if path == "/v1/images/generations":
            low = raw_model.lower()
            if low in ("auto", "loaded", "current"):
                return None, None
            key = "qwen" if not low else MODEL_ALIASES.get(low, raw_model)
            return key, None
        if path == "/api/compare":
            if raw_model:
                low = raw_model.lower()
                return MODEL_ALIASES.get(low, raw_model), None
            return None, None
        if raw_model:
            low = raw_model.lower()
            return MODEL_ALIASES.get(low, raw_model), None
        return None, None
    if dom == "VID":
        if raw_model:
            return _VIDEO_MODEL_TO_CONFIG.get(raw_model.lower(), raw_model), None
        if path == "/api/video/generations":
            return "h3v", None
        return None, None
    if dom == "TTS":
        return (raw_model or "qwen3-tts"), None
    if dom == "ASR":
        if raw_model:
            return raw_model, None
        if path == "/v1/audio/transcriptions":
            return "qwen3-asr-1.7b", None
        return None, None
    return None, None


def _forward_domain_configured_models(domain, input_servers=None):
    dom = str(domain or "").upper()
    allowed = placement.input_server_set(input_servers)
    models = set()
    for sid, server in _cluster_server_entries():
        if allowed is not None and sid not in allowed:
            continue
        if not isinstance(server, dict):
            continue
        try:
            rows = placement.effective_models(server, dom)
        except Exception:
            rows = []
        for row in rows:
            if (isinstance(row, dict) and row.get("enabled") is True
                    and isinstance(row.get("model"), str)
                    and row.get("model")):
                models.add(row["model"])
    return sorted(models)


def _forward_pick_model(domain, input_servers=None, now=None):
    dom = str(domain or "").upper()
    if now is None:
        now = time.time()
    models = _forward_domain_configured_models(dom, input_servers)
    cands = []
    for m in models:
        try:
            cands.extend(_cluster_placement_candidates(
                dom, m, now=now, input_servers=input_servers))
        except Exception:
            continue
    if cands:
        try:
            ranked = placement.rank_candidates(cands, now)
        except Exception:
            ranked = []
        if ranked:
            return ranked[0]["model"]
    default = _DOMAIN_DEFAULT_MODEL.get(dom, "")
    if default and (not models or default in models):
        return default
    return models[0] if models else default


def _forward_make_request_ids(owner):
    """生成按字节限长的 request_id/attempt_id（三列复合主键 openGauss B-tree 安全）。

    默认各 34 字节；当 owner 较长时自动缩短，使 owner+request_id+attempt_id
    总字节不超过 200。
    """
    try:
        owner_b = len(str(owner).encode("utf-8"))
    except Exception:
        owner_b = 9999
    budget = 200 - owner_b
    if budget < 12:
        raise _ForwardRouteError(401, "身份标识过长", reason="owner_too_long")
    each = budget // 2
    n_hex = min(16, max(1, (each - 2) // 2))
    rid = "r_" + secrets.token_hex(n_hex)
    aid = "a_" + secrets.token_hex(n_hex)
    return rid, aid


def _forward_new_attempt_id(owner, used=()):
    try:
        owner_b = len(str(owner).encode("utf-8"))
    except Exception:
        owner_b = 9999
    budget = 200 - owner_b
    if budget < 12:
        raise _ForwardRouteError(401, "身份标识过长", reason="owner_too_long")
    each = budget // 2
    n_hex = min(16, max(1, (each - 2) // 2))
    for _ in range(8):
        aid = "a_" + secrets.token_hex(n_hex)
        if aid not in used:
            return aid
    raise _ForwardRouteError(503, "无法生成唯一 attempt_id", reason="id_exhausted")


async def _forward_place_for_route(domain, model, owner, input_servers,
                                   request_id, attempt_id, exclude=None):
    dom = str(domain or "").upper()
    if not owner or not placement_runtime._valid_owner(owner):
        raise _ForwardRouteError(401, "需要登录或 API Key", reason="owner")
    rid = request_id or _forward_make_request_ids(owner)[0]
    aid = attempt_id or _forward_make_request_ids(owner)[1]
    chosen = model
    if not chosen:
        chosen = _forward_pick_model(dom, input_servers)
    if not chosen:
        raise _ForwardRouteError(400, "未知模型", reason="model")
    try:
        return await _cluster_place(
            dom, chosen, owner, request_id=rid, attempt_id=aid,
            input_servers=input_servers, exclude=exclude, ttl_s=900)
    except placement_runtime.PlacementError as exc:
        raise _ForwardRouteError(
            getattr(exc, "status_code", 503) or 503,
            getattr(exc, "detail", str(exc)) or "放置失败",
            reason="placement_" + type(exc).__name__.lower()) from exc
    except Exception as exc:
        logger.warning("center placement failed", exc_info=True)
        raise _ForwardRouteError(503, "放置存储故障", reason="placement_storage") from exc


def _forward_target_base(server_id, target_port):
    s = _agent_server_cfg(server_id)
    host = _agent_host(s) if isinstance(s, dict) else ""
    if not s or not host:
        raise _ForwardRouteError(503, "域目标不可用", reason="no_address")
    tok = str(_fwd_tokens().get(server_id) or "")
    if not tok:
        raise _ForwardRouteError(503, "域目标不可用", reason="no_agent_token")
    port = _agent_port(s)
    return f"http://{host}:{port}/agent/proxy/{int(target_port)}", tok


def _forward_principal(request, state=None):
    """统一转发身份 -> (owner, is_admin)；owner 与对象/历史权限口径一致。"""
    state = state if isinstance(state, dict) else {}
    try:
        admin_token = _admin_token_ok(request)
    except Exception:
        admin_token = False
    if request is not None:
        try:
            user = _request_user(request)
        except Exception:
            user = {}
        if isinstance(user, dict) and user:
            try:
                owner = _request_identity(request, None)
            except Exception:
                owner = ""
            if owner and not owner.endswith(":anonymous"):
                return owner, bool(user.get("is_admin")) or admin_token
    candidates = []
    if request is not None:
        try:
            auth = request.headers.get("authorization", "")
        except Exception:
            auth = ""
        if auth.lower().startswith("bearer "):
            candidates.append(auth[7:].strip())
        try:
            qvals = request.query_params.getlist("apikey")
        except Exception:
            qvals = []
        if qvals:
            candidates.append(str(qvals[0] or "").strip())
        try:
            xk = str(request.headers.get("x-api-key") or "").strip()
        except Exception:
            xk = ""
        if xk:
            candidates.append(xk)
    bk = str(state.get("body_apikey") or "").strip()
    if bk:
        candidates.append(bk)
    for key in candidates:
        if not key:
            continue
        try:
            ok, info = _key_valid(key)
        except Exception:
            ok, info = False, None
        if ok and info and info.get("name") != "anonymous":
            owner = "key:" + _hash_key(key)
            admin = (bool(info.get("is_admin") or info.get("role") == "admin")
                     or admin_token)
            return owner, admin
    if admin_token:
        return "token:admin", True
    return "", False


def _forward_select_placement_model_headers(placement):
    if not isinstance(placement, dict):
        return {}
    gpus = placement.get("gpus")
    try:
        gpus_json = json.dumps(sorted(int(g) for g in (gpus or [])),
                               separators=(",", ":"))
    except Exception:
        gpus_json = "[]"
    return {
        "X-Aster-Placement-Id": str(placement.get("placement_id") or ""),
        "X-Aster-Request-Id": str(placement.get("request_id") or ""),
        "X-Aster-Attempt-Id": str(placement.get("attempt_id") or ""),
        "X-Aster-Model": str(placement.get("model") or ""),
        "X-Aster-Group-Id": str(placement.get("group_id") or ""),
        "X-Aster-Gpus": gpus_json,
        "X-Aster-Workers": str(int(placement.get("workers") or 0)),
        "X-Aster-Mem-Budget-Mb": str(int(placement.get("mem_budget_mb") or 0)),
    }


async def _forward_build_plan(request, path, method, spool, state, *,
                              request_id, attempt_id, exclude=None):
    """为受管域解析 (domain, model, upstream path/query, input_servers) 并预分配 placement。"""
    dom = _path_domain(path)
    if not dom:
        raise _ForwardRouteError(503, "域目标不可用", reason="no_domain")
    owner, is_admin = _forward_principal(request, state)
    upstream_raw_path = None
    query_override = None
    input_servers = None
    model = None
    target_port = 5569
    if dom in ("OCR", "PADDLEOCR"):
        route = _ocr_route_match(method, path)
        if route is None:
            raise _ForwardRouteError(404, "not found", reason="unknown_ocr_route")
        if not owner and not is_admin:
            raise _ForwardRouteError(401, "需要登录或 API Key", reason="auth")
        if route["kind"] == "aggregate":
            resp = _forward_ocr_aggregate_response(
                request, owner=owner, is_admin=is_admin)
            return {"mode": "response", "response": resp}
        prepared = _forward_ocr_prepare_request(
            request, route, path, spool, owner=owner, is_admin=is_admin)
        if prepared.get("mode") == "response":
            return prepared
        upstream_raw_path = prepared["upstream_raw_path"]
        query_override = prepared.get("query_override")
        input_servers = prepared.get("input_servers")
        model = route["model"]
        target_port = route["target_port"]
        domain = route["domain"]
    else:
        domain = dom
        if not owner and not is_admin:
            raise _ForwardRouteError(401, "需要登录或 API Key", reason="auth")
        model, input_servers = _forward_domain_request_meta(
            dom, path, method, request, spool)
    if not owner:
        # 仅有管理员令牌等无普通 owner 时使用稳定系统 owner
        owner = "token:admin"
    placement = await _forward_place_for_route(
        domain, model, owner, input_servers, request_id, attempt_id, exclude)
    sid = str(placement.get("server_id") or "")
    base, token = _forward_target_base(sid, target_port)
    if upstream_raw_path is None:
        upstream_raw_path = _forward_raw_path(request, path)
    if query_override is None:
        query_override = _forward_raw_query(request)
    return {
        "mode": "forward", "domain": domain,
        "model": placement.get("model"), "target_port": int(target_port),
        "url_prefix": base, "token": token, "server_id": sid,
        "url_path": upstream_raw_path, "query": query_override,
        "placement": placement, "owner": owner, "is_admin": is_admin,
    }


def _forward_ocr_prepare_request(request, route, path, spool, *, owner, is_admin):
    """OCR/PA 命名空间请求预处理（prefix strip；对象定位/重写在 Task10 组3实现）。"""
    domain = route["domain"]
    prefix = _OCR_NAMESPACE_PREFIX[domain]
    upstream_decoded = path[len(prefix):] or "/"
    upstream_raw = _forward_namespace_raw_path(request, prefix, upstream_decoded)
    kind = route["kind"]
    if kind == "work" or route.get("object_kind") == "none" or kind in ("health", "static"):
        # work 路由仍解析定位字段作为候选硬约束（无定位字段则 None）
        fields = {}
        if kind == "work":
            jd = _forward_read_json_fields(spool, [
                "object_id", "upload_id", "file_id", "voice_id"])
            for k in ("object_id", "upload_id", "file_id", "voice_id"):
                v = jd.get(k)
                if not isinstance(v, str) or not v:
                    qv = _forward_form_or_query_field(spool, request, k)
                    v = qv
                if isinstance(v, str) and v:
                    fields[k] = v
            input_servers = None
            if fields:
                try:
                    input_servers = _cluster_objects_call(
                        lambda conn: cluster_objects.resolve_input_servers(
                            conn, fields, viewer_owner=owner,
                            is_admin=is_admin), write=False)
                except Exception as exc:
                    raise _ForwardRouteError(
                        404, "输入对象不存在或无权访问",
                        reason="input_location") from exc
                if input_servers == set():
                    raise _ForwardRouteError(
                        404, "输入对象不存在或无权访问",
                        reason="input_location")
        else:
            input_servers = None
        return {"upstream_raw_path": upstream_raw, "query_override": None,
                "input_servers": input_servers}
    return _forward_ocr_prepare_object(
        request, route, path, spool, upstream_raw,
        owner=owner, is_admin=is_admin)


def _forward_ocr_aggregate_response(request, *, owner, is_admin):
    """MinerU 任务列表聚合读：查共享 cluster_objects，统一 owner 过滤/排序/分页。"""
    qp = request.query_params
    allowed = {"apikey", "limit", "offset", "status", "server_id"}
    for key in qp.keys():
        if key not in allowed:
            return JSONResponse({"error": "不支持的查询参数"},
                                status_code=400,
                                headers={"Cache-Control": "private, no-store"})
    if len(qp.getlist("apikey")) > 1:
        return JSONResponse({"error": "参数重复: apikey"}, status_code=400,
                            headers={"Cache-Control": "private, no-store"})
    limit = 50
    offset = 0
    if "limit" in qp:
        raw = qp.get("limit") or ""
        if not re.fullmatch(r"[0-9]{1,6}", raw):
            return JSONResponse({"error": "limit 非法"}, status_code=400)
        limit = int(raw)
        if not 1 <= limit <= 200:
            return JSONResponse({"error": "limit 必须在 1~200 之间"},
                                status_code=400)
    if "offset" in qp:
        raw = qp.get("offset") or ""
        if not re.fullmatch(r"[0-9]{1,7}", raw):
            return JSONResponse({"error": "offset 非法"}, status_code=400)
        offset = int(raw)
        if not 0 <= offset <= 1000000:
            return JSONResponse({"error": "offset 非法"}, status_code=400)
    status = None
    server_id = None
    try:
        if "status" in qp:
            status = cluster_objects.validate_status(qp.get("status"))
        if "server_id" in qp:
            server_id = cluster_objects.validate_server_id(qp.get("server_id"))
    except cluster_objects.ObjectValidationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    try:
        data = _cluster_objects_call(
            lambda conn: cluster_objects.list_objects(
                conn, viewer_owner=owner, is_admin=is_admin, domain="OCR",
                kind="task", status=status, server_id=server_id,
                sort="created_at", order="desc", limit=limit, offset=offset),
            write=False)
    except HTTPException as exc:
        return JSONResponse({"error": str(exc.detail)},
                            status_code=exc.status_code,
                            headers={"Cache-Control": "private, no-store"})
    tasks = []
    for obj in data.get("objects") or []:
        tasks.append({
            "id": obj.get("object_id"),
            "task_id": obj.get("object_id"),
            "object_id": obj.get("object_id"),
            "local_id": obj.get("local_id"),
            "status": obj.get("status"),
            "created_at": obj.get("created_at"),
            "updated_at": obj.get("updated_at"),
            "server_id": obj.get("server_id"),
            "url": obj.get("url"),
        })
    resp = JSONResponse({
        "ok": True, "tasks": tasks, "total": int(data.get("total") or 0),
        "limit": limit, "offset": offset,
    })
    resp.headers["X-Total-Count"] = str(int(data.get("total") or 0))
    resp.headers["Cache-Control"] = "private, no-store"
    return resp


def _forward_ocr_object_error(status_code, detail="对象不存在"):
    raise _ForwardRouteError(int(status_code), detail,
                             reason="object_location")


def _forward_ocr_lookup_global(object_id, *, domain, kinds, owner, is_admin):
    try:
        if (not isinstance(object_id, str)
                or not cluster_objects.OBJECT_ID_RE.fullmatch(object_id)):
            cluster_objects.validate_object_id(object_id)

        def fn(conn):
            obj = cluster_objects.get_object(conn, object_id)
            if obj is None:
                raise cluster_objects.ObjectNotFound("对象不存在")
            if str(obj.get("domain") or "") != domain:
                raise cluster_objects.ObjectNotFound("对象不存在")
            if kinds and str(obj.get("kind") or "") not in kinds:
                raise cluster_objects.ObjectNotFound("对象不存在")
            cluster_objects.authorize_object(
                obj, viewer_owner=owner, is_admin=is_admin)
            return obj
        return _cluster_objects_call(fn, write=False)
    except HTTPException as exc:
        _forward_ocr_object_error(exc.status_code, str(exc.detail or "对象不存在"))
    except cluster_objects.ObjectValidationError:
        _forward_ocr_object_error(404)


def _forward_ocr_lookup_legacy(local_id, *, domain, kinds, owner, is_admin):
    try:
        cluster_objects.validate_local_id(local_id)
    except cluster_objects.ObjectValidationError:
        _forward_ocr_object_error(404)

    def fn(conn):
        rows = cluster_objects._visible_local_rows(
            conn, local_id, viewer_owner=owner, is_admin=is_admin,
            kinds=kinds, domain=domain)
        if not rows:
            raise cluster_objects.ObjectNotFound("对象不存在")
        if len(rows) > 1:
            raise cluster_objects.ObjectAmbiguous("本地标识匹配到多个对象")
        return rows[0]
    try:
        return _cluster_objects_call(fn, write=False)
    except HTTPException as exc:
        _forward_ocr_object_error(
            exc.status_code, str(exc.detail or "对象不存在"))


def _forward_ocr_resolve_value(value, *, domain, kinds, owner, is_admin):
    if not isinstance(value, str) or not value:
        _forward_ocr_object_error(404)
    if value.startswith("obj_"):
        return _forward_ocr_lookup_global(
            value, domain=domain, kinds=kinds, owner=owner,
            is_admin=is_admin)
    return _forward_ocr_lookup_legacy(
        value, domain=domain, kinds=kinds, owner=owner, is_admin=is_admin)


def _forward_rewrite_exact(raw, old, new_encoded, *, required):
    if old in raw:
        return raw.replace(old, new_encoded)
    if required:
        raise _ForwardRouteError(400, "对象定位编码不一致",
                                 reason="object_encoding")
    return raw


def _forward_ocr_prepare_object(request, route, path, spool, upstream_raw, *,
                                owner, is_admin):
    domain = route["domain"]
    kinds_map = {
        "/ocr/mineru/api/task/{id}": ("task",),
        "/ocr/mineru/api/v1/files/{id}/assets": ("asset", "file", "upload"),
        "/ocr/mineru/asset": ("asset", "output", "file", "upload"),
        "/ocr/mineru/output/raw/{path:path}": ("output", "asset", "task"),
        "/ocr/mineru/api/download_zip": ("zip", "task", "upload"),
        "/paddleocr/layout-parsing": ("response_file",),
        "/paddleocr/ocr": ("response_file",),
    }
    kinds = kinds_map.get(route["path"], ())
    params = route.get("params") or {}
    obj = None
    old_obj_id = ""
    in_path_global = False
    raw_query = _forward_raw_query(request)
    if params.get("id"):
        value = params["id"]
        obj = _forward_ocr_resolve_value(
            value, domain=domain, kinds=kinds, owner=owner,
            is_admin=is_admin)
        if value.startswith("obj_"):
            old_obj_id = value
            in_path_global = True
    elif route["path"] == "/ocr/mineru/output/raw/{path:path}":
        decoded_rest = path[len(_OCR_NAMESPACE_PREFIX["OCR"]):] or "/"
        m = re.search(r"obj_[0-9a-f]{32}", decoded_rest)
        if m:
            old_obj_id = m.group(0)
            in_path_global = True
            obj = _forward_ocr_resolve_value(
                old_obj_id, domain=domain, kinds=kinds, owner=owner,
                is_admin=is_admin)
        else:
            sub = decoded_rest[len("/output/raw/"):] if decoded_rest.startswith(
                "/output/raw/") else decoded_rest.lstrip("/")
            first = sub.split("/", 1)[0] if sub else ""
            if first:
                try:
                    obj = _forward_ocr_lookup_legacy(
                        first, domain=domain, kinds=kinds, owner=owner,
                        is_admin=is_admin)
                except _ForwardRouteError:
                    obj = None
            if obj is None:
                _forward_ocr_object_error(404)
    else:
        keys = ("object_id", "task_id", "taskId", "id", "file_id",
                "upload_id", "zip_id", "path")
        picked = None
        for key in keys:
            vals = request.query_params.getlist(key)
            if vals:
                v = str(vals[0] or "").strip()
                if v:
                    picked = v
                    break
        if not picked:
            _forward_ocr_object_error(404)
        if picked.startswith("obj_"):
            old_obj_id = picked
            obj = _forward_ocr_resolve_value(
                picked, domain=domain, kinds=kinds, owner=owner,
                is_admin=is_admin)
        else:
            candidate = picked
            obj = None
            try:
                obj = _forward_ocr_lookup_legacy(
                    candidate, domain=domain, kinds=kinds, owner=owner,
                    is_admin=is_admin)
            except _ForwardRouteError:
                obj = None
            if obj is None and "/" in candidate:
                base = candidate.rstrip("/").split("/")[-1]
                if base:
                    try:
                        obj = _forward_ocr_lookup_legacy(
                            base, domain=domain, kinds=kinds, owner=owner,
                            is_admin=is_admin)
                    except _ForwardRouteError:
                        obj = None
            if obj is None:
                _forward_ocr_object_error(404)
    sid = str(obj.get("server_id") or "")
    if not sid:
        _forward_ocr_object_error(404)
    local_id = str(obj.get("local_id") or "")
    new_enc = quote(local_id, safe="")
    rewritten_path = upstream_raw
    rewritten_query = raw_query
    if old_obj_id:
        if in_path_global:
            rewritten_path = _forward_rewrite_exact(
                upstream_raw, old_obj_id, new_enc, required=True)
        rewritten_query = _forward_rewrite_exact(
            rewritten_query, old_obj_id, new_enc, required=False)
    return {
        "upstream_raw_path": rewritten_path,
        "query_override": rewritten_query,
        "input_servers": {sid},
        "object": obj,
    }


def _forward_signed_headers(base_headers, sess_user, token):
    """每次实际发送尝试前重新生成身份签名（60s exp + 一次性 nonce）。"""
    headers = dict(base_headers)
    if token:
        headers["X-Agent-Token"] = token
    # 专用身份密钥缺失时不注入身份（fail-closed）；Agent/Node Token 不能替代
    ident, ident_sig = (_encode_forward_user(sess_user, IDENTITY_KEY)
                        if sess_user and IDENTITY_KEY else ("", ""))
    if ident:
        headers[FORWARD_USER_HEADER] = ident
        headers[FORWARD_SIG_HEADER] = ident_sig
    return headers


def _forward_close_response(resp):
    if resp is None:
        return
    close = getattr(resp, "close", None)
    if callable(close):
        try:
            close()
            return
        except Exception:
            pass
    exit_fn = getattr(resp, "__exit__", None)
    if callable(exit_fn):
        try:
            exit_fn(None, None, None)
        except Exception:
            pass


_FORWARD_CLOSE_WORKERS = max(
    1, min(16, _forward_env_int(
        "IMAGEHUB_FORWARD_CLOSE_WORKERS", 4, minimum=1)))


class _ForwardClosePool:
    """固定数量 daemon 线程 + 有界（受全局准入上限约束）的后台响应关闭池。

    - pending 可 drain、不丢弃提交；生产路径中每个响应来自已通过全局
      ``_FORWARD_INFLIGHT_MAX`` 准入的转发，lease 计数保持到显式 close 完成，
      因此主池与 fallback 池的 pending 总数均受该硬上限约束。
    - 固定 daemon 线程数量；预启动后即使后续线程创建失败，仍可把关闭任务
      放入已有 worker 的 pending 队列，由非事件循环线程执行。
    """

    def __init__(self, workers, name_prefix="aster-fwd-close-"):
        self._workers = int(workers)
        self._name_prefix = name_prefix
        self._cond = threading.Condition()
        self._pending = collections.deque()
        self._threads = []
        self._start_lock = threading.Lock()

    def _ensure_started(self):
        if len(self._threads) >= self._workers:
            return
        with self._start_lock:
            while len(self._threads) < self._workers:
                idx = len(self._threads)
                t = threading.Thread(
                    target=self._run,
                    name=f"{self._name_prefix}{idx}",
                    daemon=True)
                t.start()
                self._threads.append(t)

    def _run(self):
        while True:
            with self._cond:
                while not self._pending:
                    self._cond.wait()
                task = self._pending.popleft()
            try:
                task()
            except BaseException:
                pass

    def submit(self, task):
        self._ensure_started()
        with self._cond:
            self._pending.append(task)
            self._cond.notify()
        return True

    def enqueue_existing(self, task):
        """不创建新线程：仅当已有预启动 worker 时入 pend 并通知。"""
        with self._cond:
            if not self._threads:
                return False
            self._pending.append(task)
            self._cond.notify()
            return True

    def pending_count(self):
        with self._cond:
            return len(self._pending)

    def worker_count(self):
        return len(self._threads)


_FORWARD_CLOSE_POOL = _ForwardClosePool(_FORWARD_CLOSE_WORKERS)
_FORWARD_CLOSE_FALLBACK_POOL = _ForwardClosePool(
    1, name_prefix="aster-close-fallback-")


def _forward_prestart_close_pools():
    for pool in (_FORWARD_CLOSE_POOL, _FORWARD_CLOSE_FALLBACK_POOL):
        try:
            pool._ensure_started()
        except Exception:
            pass


# 预启动固定 daemon workers：线程创建失败发生后仍可由已有 worker 关闭响应
_forward_prestart_close_pools()


def _forward_close_pending_count():
    return (_FORWARD_CLOSE_POOL.pending_count()
            + _FORWARD_CLOSE_FALLBACK_POOL.pending_count())


def _forward_close_status():
    return {
        "inflight_limit": max(1, int(_FORWARD_INFLIGHT_MAX)),
        "active_forwards": _forward_active_count(),
        "pending_close": _forward_close_pending_count(),
        "close_workers": _FORWARD_CLOSE_POOL.worker_count(),
        "fallback_close_workers": _FORWARD_CLOSE_FALLBACK_POOL.worker_count(),
        "close_pool_pending": _FORWARD_CLOSE_POOL.pending_count(),
        "close_fallback_pending": _FORWARD_CLOSE_FALLBACK_POOL.pending_count(),
        "anon_active": _forward_anon_active_count(),
        "anon_global_limit": _forward_anon_global_limit(),
        "anon_per_ip_limit": max(1, int(_FORWARD_ANON_PER_IP_MAX)),
        "anon_ip_buckets": _forward_ip_active_total(),
    }


_FORWARD_CLOSE_LOG_LOCK = threading.Lock()
_FORWARD_CLOSE_LOG_LAST = [0.0]
_FORWARD_CLOSE_FALLBACK_LOG_LAST = [0.0]


def _forward_log_close_backlog():
    pending = _forward_close_pending_count()
    if pending <= 0:
        return
    limit = max(1, int(_FORWARD_INFLIGHT_MAX))
    threshold = max(1, min(64, limit))
    if pending < threshold:
        return
    now = time.monotonic()
    with _FORWARD_CLOSE_LOG_LOCK:
        if now - _FORWARD_CLOSE_LOG_LAST[0] < 5.0:
            return
        _FORWARD_CLOSE_LOG_LAST[0] = now
    logger.warning("转发响应后台关闭积压 pending_close=%d inflight_limit=%d",
                   pending, limit)


def _forward_log_close_fallback_used():
    now = time.monotonic()
    with _FORWARD_CLOSE_LOG_LOCK:
        if now - _FORWARD_CLOSE_FALLBACK_LOG_LAST[0] < 5.0:
            return
        _FORWARD_CLOSE_FALLBACK_LOG_LAST[0] = now
    logger.warning("转发响应用主关闭池不可用，使用保底关闭路径")


def _forward_run_close_task(resp, on_done):
    try:
        try:
            _forward_close_response(resp)
        except Exception:
            pass
    finally:
        if on_done is not None:
            try:
                on_done()
            except Exception:
                pass


def _forward_try_shutdown_socket(resp):
    """最后兜底前尽力非阻塞 shutdown 底层 socket，帮助打断阻塞 read。"""
    try:
        sock = getattr(resp, "_sock", None)
        if sock is None:
            fp = getattr(resp, "fp", None)
            if fp is not None:
                sock = getattr(fp, "_sock", None)
                if sock is None:
                    raw = getattr(fp, "raw", None)
                    sock = getattr(raw, "_sock", None)
        shutdown = getattr(sock, "shutdown", None)
        if callable(shutdown):
            shutdown(socket.SHUT_RDWR)
    except Exception:
        pass


def _forward_dispatch_close(resp, on_done=None):
    """调度后台显式 close，close 完成后回调 on_done；任何路径不丢弃。

    顺序：主池 submit -> fallback 池 submit -> 已预启动 worker 直接入 pend ->
    一次性 daemon 线程 -> 事件循环内绝不阻塞（保留计数并限频重试）。
    """
    if resp is None:
        if on_done is not None:
            try:
                on_done()
            except Exception:
                pass
        return True
    task = lambda: _forward_run_close_task(resp, on_done)
    try:
        _FORWARD_CLOSE_POOL.submit(task)
        _forward_log_close_backlog()
        return True
    except Exception:
        pass
    try:
        if _FORWARD_CLOSE_FALLBACK_POOL.worker_count() > 0:
            _forward_log_close_fallback_used()
        _FORWARD_CLOSE_FALLBACK_POOL.submit(task)
        _forward_log_close_backlog()
        return True
    except Exception:
        pass
    # 启动/入队异常：仍可利用模块加载时预启动的 worker（不创建新线程）
    for pool in (_FORWARD_CLOSE_POOL, _FORWARD_CLOSE_FALLBACK_POOL):
        try:
            if pool.enqueue_existing(task):
                _forward_log_close_fallback_used()
                _forward_log_close_backlog()
                return True
        except Exception:
            pass
    try:
        t = threading.Thread(
            target=_forward_run_close_task,
            args=(resp, on_done),
            name="aster-close-fallback-once",
            daemon=True)
        t.start()
        _forward_log_close_backlog()
        return True
    except Exception:
        pass
    # 无法创建任何线程：事件循环内绝不同步 close（会冻结事件循环）；
    # 非事件循环线程（如 GC 线程）可直接执行。
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        _forward_run_close_task(resp, on_done)
        return True
    _forward_try_shutdown_socket(resp)
    try:
        loop.run_in_executor(None, _forward_run_close_task, resp, on_done)
        return True
    except Exception:
        pass

    def _retry_close():
        _forward_dispatch_close(resp, on_done)

    loop.call_later(0.1, _retry_close)
    _forward_log_close_backlog()
    return True


def _forward_schedule_close(resp, on_done=None):
    """兼容包装：调度后台显式 close，可选 close 完成后回调 on_done。"""
    return _forward_dispatch_close(resp, on_done)


def _forward_close_and_release(resp, on_done):
    """调度 close+回调；若 schedule 被替换/返回 False 仍走安全 dispatch。"""
    ok = False
    try:
        ok = bool(_forward_schedule_close(resp, on_done))
    except Exception:
        ok = False
    if ok:
        return True
    return _forward_dispatch_close(resp, on_done)

def _forward_read_response(resp, size):
    # 有界分块读取；禁止 r.read() 无参整体缓冲 ZIP/大响应
    chunk = resp.read(size)
    if chunk is None:
        return b""
    if isinstance(chunk, memoryview):
        return chunk.tobytes()
    if isinstance(chunk, bytearray):
        return bytes(chunk)
    return chunk


async def _forward_read_response_async(resp, size):
    # 上游阻塞 read 放在可放弃的线程池任务里：客户端取消/断连不等待 900s
    return await anyio.to_thread.run_sync(
        _forward_read_response, resp, size, abandon_on_cancel=True)


def _forward_connection_tokens(items):
    tokens = set()
    for k, v in items:
        if str(k).lower() == "connection":
            for tok in str(v).split(","):
                tok = tok.strip().lower()
                if tok:
                    tokens.add(tok)
    return tokens


class _ForwardUpstreamFinalizer:
    """幂等释放上游响应与在途转发计数（响应 __call__ finally 兜底）。"""

    def __init__(self, resp, lease: _ForwardLease, on_done=None):
        self._resp = resp
        self._lease = lease
        self._on_done = on_done
        self._lock = threading.Lock()
        self._done = False

    def __call__(self):
        with self._lock:
            if self._done:
                return
            self._done = True
            resp = self._resp
            self._resp = None

        def _done():
            try:
                self._lease.worker_done()
            finally:
                if self._on_done is not None:
                    try:
                        self._on_done()
                    except Exception:
                        pass
        # close 与计数解耦：后台线程显式 close 完成后才释放 lease，避免
        # close 阻塞期间 deploy gate 误判空闲；事件循环本身不等待 close。
        _forward_close_and_release(resp, _done)


class _ForwardBodyIterator:
    """可显式 aclose 的上游响应分块迭代器；关闭/异常也触发幂等清理。"""

    def __init__(self, resp, finalizer, chunk_size):
        self._resp = resp
        self._finalizer = finalizer
        self._chunk_size = int(chunk_size)
        self._done = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._done:
            raise StopAsyncIteration
        try:
            chunk = await _forward_read_response_async(
                self._resp, self._chunk_size)
        except BaseException:
            self._done = True
            self._finalizer()
            raise
        if not chunk:
            self._done = True
            self._finalizer()
            raise StopAsyncIteration
        return chunk

    async def aclose(self):
        self._done = True
        self._finalizer()

    def __del__(self):
        try:
            self._finalizer()
        except Exception:
            pass


class _ForwardStreamingResponse(StreamingResponse):
    """在最外层 ASGI __call__ 的 finally 幂等关闭上游并释放 lease。

    即使客户端在首 chunk 前断连、下游背压取消或阻塞 read 被取消，也不依赖
    body_iterator 的 finally 是否执行，避免 resp 与 _FORWARD_ACTIVE 永久泄漏。
    """

    def __init__(self, *args, finalizer, **kwargs):
        super().__init__(*args, **kwargs)
        self._forward_finalizer = finalizer

    def finalize(self):
        fin = getattr(self, "_forward_finalizer", None)
        if fin is not None:
            try:
                fin()
            except Exception:
                pass

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.finalize()

    def __del__(self):
        try:
            self.finalize()
        except Exception:
            pass


class _ForwardCleanupResponse:
    """本地 call_next 响应包装：响应真正完成后才关闭请求 spool。"""

    def __init__(self, inner, finalizer):
        self._inner = inner
        self._finalizer = finalizer
        self._lock = threading.Lock()
        self._done = False

    def finalize(self):
        with self._lock:
            if self._done:
                return
            self._done = True
        try:
            self._finalizer()
        except Exception:
            pass

    async def __call__(self, scope, receive, send):
        try:
            await self._inner(scope, receive, send)
        finally:
            self.finalize()

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __del__(self):
        try:
            self.finalize()
        except Exception:
            pass


async def _center_forward_inner(request: Request, call_next, path: str,
                               lease: _ForwardLease, identity=None):
    """预鉴权 -> 流式有界暂存 -> 转发/本地重放；所有路径 finally 清理。"""
    if identity is not None:
        real_authed, is_read_only = identity
    else:
        is_read_only = _forward_is_read_only(path, request.method)
        # 1) 先做不读请求体的预鉴权（session/Bearer/X-Api-Key/query）
        real_authed = bool(_forward_auth_ok(request, None))
    domain = _path_domain(path)
    budget = _FORWARD_SPOOL_BUDGET
    spool = None
    state = {"transferred": False}
    anon_source = None
    try:
        pre_ok = True if is_read_only else real_authed
        body_auth = False
        anon_readonly_body = False
        auth_limit = min(_FORWARD_AUTH_BODY_MAX,
                         int(budget.max_request_bytes))
        if not pre_ok:
            # 未预鉴权且非 JSON body-key 兼容路径（如 multipart/二进制）：
            # 401 前不读体不落盘；JSON/无 Content-Type 走与其它请求相同的
            # 通用暂存（1MiB 内存阈值 / 磁盘配额 / 64MiB 硬上限），接收完整后
            # 再从暂存校验 body apikey（落盘用流式扫描，不整体读回内存）
            if not _forward_body_auth_supported(request):
                return JSONResponse({"error": "需要登录或 API Key"},
                                    status_code=401)
            body_auth = True
            # 未鉴权暂存受独立的未鉴权磁盘上限与来源 IP 字节上限约束；
            # 声明长度已可判定来源超限的请求在读体前拒绝且不落盘（429，与
            # 累计超限同一语义）。只有会落盘的请求（声明 > 内存阈值）才预检：
            # 留在内存的小请求体不占磁盘额度，不应被来源磁盘额度误拒；声明
            # 很小但实际落盘的由累计判定拦下。声明超过单请求硬上限的仍交给
            # 413 预检
            anon_source = _forward_client_ip(request)
            declared = _forward_declared_content_length(request)
            if (declared is not None
                    and declared <= int(budget.max_request_bytes)
                    and declared > int(budget.memory_threshold)
                    and budget.anon_ip_would_exceed(anon_source, declared)):
                return _forward_spool_quota_response(
                    forward_spool.SpoolQuotaExceeded(
                        "per-source anonymous spool bytes exceeded",
                        reason="anon_ip_disk_quota",
                        limit=budget.anon_ip_disk_budget))
        elif is_read_only and not real_authed:
            # 只读 GET/HEAD 匿名无 body 兼容保持；声明有 body 直接拒绝，
            # 未声明时仅以 <=1MiB 内存暂存探测，任何实际 body 也拒绝（不落盘）
            declared = _forward_declared_content_length(request)
            if declared is not None and declared > 0:
                return JSONResponse({"error": "需要登录或 API Key"},
                                    status_code=401)
            anon_readonly_body = True
        # 2) request.stream() 分块写入有界 spool；413/429/503/408 均清理
        try:
            if anon_readonly_body:
                # 匿名只读 GET/HEAD 带 body 仍拒绝：仅 <=1MiB 内存探测不落盘
                spool = await forward_spool.spool_request(
                    request, budget=budget, domain=domain,
                    memory_threshold=auth_limit, max_bytes=auth_limit,
                    timeout=_FORWARD_BODY_TIMEOUT_S, allow_disk=False)
            else:
                # 认证请求与未预鉴权 JSON/无 Content-Type body-key 路径使用
                # 相同通用暂存配额与 64MiB 上限；未鉴权暂存的磁盘字节另计入
                # 未鉴权（全局/每域/来源 IP）计量，校验成功后转入已鉴权
                spool = await forward_spool.spool_request(
                    request, budget=budget, domain=domain,
                    timeout=_FORWARD_BODY_TIMEOUT_S,
                    anon=body_auth, source=anon_source if body_auth else None)
        except forward_spool.SpoolTimeout:
            return JSONResponse({"error": "请求体读取超时"}, status_code=408)
        except forward_spool.SpoolTooLarge as e:
            if anon_readonly_body:
                return JSONResponse({"error": "需要登录或 API Key"},
                                    status_code=401)
            return JSONResponse(
                {"error": "请求体过大", "limit": e.limit}, status_code=413)
        except forward_spool.SpoolQuotaExceeded as e:
            return _forward_spool_quota_response(e)
        except forward_spool.SpoolStorageError as e:
            return JSONResponse(
                {"error": "暂存存储不可用", "reason": e.reason},
                status_code=503)
        except asyncio.CancelledError:
            raise
        except Exception:
            return JSONResponse({"error": "请求体读取失败"}, status_code=400)
        if anon_readonly_body:
            if spool.size > 0:
                return JSONResponse({"error": "需要登录或 API Key"},
                                    status_code=401)
        # 3) body apikey 兼容：接收完整后从暂存校验；落盘用流式扫描，
        #    不整体读回内存，且受总时限约束；读盘故障/提取超时按 503
        if body_auth:
            try:
                apikey = ""
                if spool.on_disk:
                    apikey = await _forward_extract_apikey_bounded(spool)
                    ok = False
                    if apikey:
                        try:
                            ok, _ = _key_valid(apikey)
                        except Exception:
                            ok = False
                else:
                    body_raw = spool.read_all()
                    ok = bool(_forward_auth_ok(request, body_raw))
                    if ok:
                        try:
                            bd = json.loads(body_raw or b"{}")
                        except Exception:
                            bd = {}
                        if isinstance(bd, dict) and isinstance(bd.get("apikey"), str):
                            apikey = bd["apikey"].strip()
                if ok and apikey:
                    if isinstance(state, dict):
                        state["body_apikey"] = apikey
            except _ForwardExtractTimeout:
                return JSONResponse(
                    {"error": "请求体校验超时", "reason": "body_auth_timeout"},
                    status_code=503)
            except forward_spool.SpoolError as e:
                return _forward_spool_error_response(e)
            except Exception:
                ok = False
            if not ok:
                return JSONResponse({"error": "需要登录或 API Key"},
                                    status_code=401)
            # body apikey 验证成功：匿名/IP 预留原子升级为认证全局槽，
            # 磁盘占用同步从未鉴权计量转入已鉴权计量
            if lease is not None:
                lease.upgrade_to_authenticated()
            spool.promote_to_authenticated()
        # 计数由外层在进入转发范围时建立；此处只负责 body/鉴权与后续转发。
        return await _center_forward_authorized(
            request, call_next, path, spool, lease, state)
    finally:
        if spool is not None and not state.get("transferred"):
            spool.close()


class _ForwardPlacementGuard:
    """单次转发尝试的 placement 生命周期（sent/abort/finish 幂等、不阻塞事件循环持锁）。"""

    def __init__(self, manager, placement_id):
        self._manager = manager
        self._pid = str(placement_id or "")
        self._lock = threading.Lock()
        self._started = False
        self._sent = False
        self._done = False

    def begin(self):
        with self._lock:
            if self._done or self._started:
                return False
            self._started = True
            return True

    def is_done(self):
        with self._lock:
            return self._done

    def sent(self):
        with self._lock:
            return self._sent

    def abort_if_not_started(self):
        with self._lock:
            if self._done or self._started:
                return False
            self._done = True
        try:
            self._manager.abort_placement(self._pid, sent=False)
        except Exception:
            logger.warning("placement abort(unsent) failed", exc_info=True)
        return True

    def mark_sent(self):
        with self._lock:
            if self._done:
                return False
            self._sent = True
        try:
            self._manager.mark_sent(self._pid)
        except Exception:
            logger.warning("placement mark_sent failed", exc_info=True)
        return True

    def abort(self, sent=None):
        with self._lock:
            if self._done:
                return False
            self._done = True
            use_sent = bool(self._sent or sent)
        try:
            self._manager.abort_placement(self._pid, sent=use_sent)
        except Exception:
            logger.warning("placement abort failed", exc_info=True)
        return True

    def reject(self, status_code, body):
        with self._lock:
            if self._done:
                return None
            self._done = True
        try:
            return self._manager.reject_placement(self._pid, status_code, body)
        except Exception:
            logger.warning("placement reject failed", exc_info=True)
            return None

    def finish(self):
        with self._lock:
            if self._done:
                return False
            self._done = True
        try:
            self._manager.finish_placement(self._pid)
        except Exception:
            logger.warning("placement finish failed", exc_info=True)
        return True


def _forward_read_body_bounded_sync(resp, limit=65536):
    """有界读取上游错误响应体（用于识别 not_admitted JSON）；超限返回 None。"""
    buf = bytearray()
    while True:
        want = min(65536, int(limit) - len(buf) + 1)
        if want <= 0:
            return None
        chunk = _forward_read_response(resp, want)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > int(limit):
            return None
    return bytes(buf)


async def _center_forward_authorized(request: Request, call_next, path: str,
                                     spool, lease: _ForwardLease,
                                     state=None):
    state = state if isinstance(state, dict) else {}
    target, token, tsid = _forward_target(path)
    if target == "ERR":
        return JSONResponse({"error": "域目标不可用",
                             "reason": token, "server_id": tsid},
                            status_code=503)
    if not target:
        if not DOMAIN_URL:
            # 本地路由：请求流已被 spool 消费，必须安装可重放 ASGI receive；
            # spool 清理挂到响应真正完成（而非中间件返回响应头即关闭）。
            forward_spool.install_replay_receive(request, spool)
            response = await call_next(request)
            try:
                wrapped = _ForwardCleanupResponse(response, spool.close)
            except BaseException:
                spool.close()
                raise
            if isinstance(state, dict):
                state["transferred"] = True
            return wrapped
        target, token = DOMAIN_URL, DOMAIN_TOKEN
    request_items = list(request.headers.items())
    conn_tokens = _forward_connection_tokens(request_items)
    base_headers = {}
    for k, v in request_items:
        lk = k.lower()
        # 身份 payload/签名只允许中心生成：剥离客户端伪造头与标准 hop-by-hop 头
        if lk in _FORWARD_REQUEST_DROP or lk in conn_tokens:
            continue
        # 受信放置头（x-aster-*，大小写不敏感）客户端一律不得自带：与域/路径
        # 无关地在此剥离；中心注入只能发生在本过滤之后
        if lk.startswith(_FORWARD_TRUSTED_HEADER_PREFIX):
            continue
        base_headers[k] = v
    sess_user = request.session.get("user") or {}
    if not isinstance(sess_user, dict):
        sess_user = {}
    else:
        sess_user = dict(sess_user)
    body_size = spool.size
    fixed_request_id = None
    used_attempts = set()
    exclude = []
    placement_manager = None

    for _attempt_no in range(8):
        placement_guard = None
        placement = None
        placement_id = ""
        url_path = None
        query = None
        target_base = target
        if target == _FORWARD_PLACE:
            owner_hint, _adm = _forward_principal(request, state)
            if not owner_hint:
                owner_hint = "token:admin"
            if fixed_request_id is None:
                fixed_request_id, _aid0 = _forward_make_request_ids(owner_hint)
            try:
                attempt_id = _forward_new_attempt_id(owner_hint, used_attempts)
                plan = await _forward_build_plan(
                    request, path, request.method, spool, state,
                    request_id=fixed_request_id, attempt_id=attempt_id,
                    exclude=tuple(exclude) if exclude else None)
            except _ForwardRouteError as exc:
                if placement_guard is not None:
                    placement_guard.abort_if_not_started()
                return _forward_route_error_response(exc)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("forward route plan failed", exc_info=True)
                return JSONResponse({"error": "域目标不可用",
                                     "reason": "route_plan_failed"},
                                    status_code=503)
            if not isinstance(plan, dict):
                return JSONResponse({"error": "域目标不可用",
                                     "reason": "route_plan_failed"},
                                    status_code=503)
            if plan.get("mode") == "response":
                resp = plan.get("response")
                if resp is not None:
                    return resp
                return JSONResponse({"error": "域目标不可用",
                                     "reason": "route_plan_failed"},
                                    status_code=503)
            placement = plan.get("placement")
            if not isinstance(placement, dict) or not placement.get("placement_id"):
                return JSONResponse({"error": "域目标不可用",
                                     "reason": "placement_missing"},
                                    status_code=503)
            placement_id = str(placement.get("placement_id") or "")
            placement_manager = _get_placement_manager()
            placement_guard = _ForwardPlacementGuard(
                placement_manager, placement_id)
            target_base = plan.get("url_prefix") or ""
            token = plan.get("token") or ""
            tsid = plan.get("server_id") or ""
            url_path = plan.get("url_path")
            query = plan.get("query")
            used_attempts.add(placement.get("attempt_id") or "")
        if url_path is None:
            url_path = _forward_raw_path(request, path)
        if query is None:
            query = _forward_raw_query(request)
        url = target_base + url_path
        if query:
            url += "?" + query
        attempt_headers = dict(base_headers)
        if placement is not None:
            # 受信头只能来自已选 placement 记录；在客户端头过滤完成之后注入
            attempt_headers.update(
                _forward_select_placement_model_headers(placement))
        method = request.method

        def _do(headers_base=attempt_headers, req_url=url,
                req_token=token, guard=placement_guard):
            if not lease.worker_start():
                if guard is not None:
                    guard.abort_if_not_started()
                return _FORWARD_WORKER_SKIPPED
            if guard is not None and not guard.begin():
                lease.worker_done()
                return _FORWARD_WORKER_SKIPPED
            data = None
            close_data = None
            resp = None
            sent_attempt = False
            try:
                data, close_data = spool.make_request_data()
                # 实际发送前才签身份（等待期间不生成 nonce）
                headers = _forward_signed_headers(
                    headers_base, sess_user, req_token)
                if body_size > 0:
                    headers["Content-Length"] = str(body_size)
                req = urllib.request.Request(
                    req_url, data=data, headers=headers, method=method)
                sent_attempt = True
                if guard is not None:
                    guard.mark_sent()
                try:
                    resp = _AGENT_OPENER.open(req, timeout=900)
                    status = getattr(resp, "status", 0)
                    hdrs = list(resp.headers.items()) if resp.headers else []
                except urllib.error.HTTPError as e:
                    resp = e
                    status = e.code
                    hdrs = list(e.headers.items()) if e.headers else []
                if not lease.response_handoff():
                    if guard is not None:
                        guard.abort(sent=True)
                    # 外层已取消/结束：关闭与计数交后台 close 完成后一起释放
                    _forward_close_and_release(resp, lease.worker_done)
                    return _FORWARD_WORKER_SKIPPED
                return status, hdrs, resp
            except BaseException:
                if guard is not None:
                    try:
                        guard.abort(sent=bool(sent_attempt or guard.sent()))
                    except Exception:
                        pass
                if resp is not None:
                    _forward_close_and_release(resp, lease.worker_done)
                else:
                    lease.worker_done()
                raise
            finally:
                if close_data is not None:
                    try:
                        close_data()
                    except Exception:
                        pass

        try:
            result = await run_in_threadpool(_do)
        except asyncio.CancelledError:
            if placement_guard is not None:
                placement_guard.abort_if_not_started()
            raise
        except Exception:
            if placement_guard is not None:
                placement_guard.abort_if_not_started()
                if not placement_guard.is_done():
                    placement_guard.abort(sent=placement_guard.sent())
            # 工作线程未启动即失败时由外层 outer_done 释放；已由 _do 的
            # worker_done 释放则为幂等 no-op。
            return JSONResponse({"error": "域 API 不可达",
                                 "reason": "domain_unreachable"},
                                status_code=503)
        if result is _FORWARD_WORKER_SKIPPED:
            if placement_guard is not None:
                placement_guard.abort_if_not_started()
                if not placement_guard.is_done():
                    placement_guard.abort(sent=placement_guard.sent())
            return JSONResponse({"error": "域 API 不可达",
                                 "reason": "domain_unreachable"},
                                status_code=503)
        status, hdrs, resp = result
        resp_conn_tokens = _forward_connection_tokens(hdrs)
        skip = _FORWARD_HOP_BY_HOP | resp_conn_tokens | {
            "content-length", "set-cookie"}
        out_headers = {}
        ctype = None
        for k, v in hdrs:
            lk = k.lower()
            if lk in skip:
                continue
            out_headers[k] = v
            if lk == "content-type":
                ctype = v
        if placement_guard is not None and int(status or 0) in (400, 429, 503):
            body = await run_in_threadpool(
                _forward_read_body_bounded_sync, resp, 65536)
            if body is not None and placement_runtime.is_not_admitted_rejection(
                    status, body, placement_id):
                # 节点明确未接单且未执行：结束旧尝试并换候选/重新等待（新 attempt_id）
                placement_guard.reject(status, body)
                try:
                    _forward_close_response(resp)
                except Exception:
                    pass
                lease.retry_reset()
                exclude.append((placement.get("server_id"),
                                placement.get("group_id")))
                continue
            if body is not None:
                # 未携带完整 not_admitted 信号：结果不明，不重放/不按请求释放
                placement_guard.reject(status, body)
                try:
                    _forward_close_response(resp)
                except Exception:
                    pass
                lease.worker_done()
                return Response(content=body, status_code=status,
                                headers=out_headers, media_type=ctype)
            placement_guard.abort(sent=True)
            try:
                _forward_close_response(resp)
            except Exception:
                pass
            lease.worker_done()
            return JSONResponse({"error": "上游响应非法",
                                 "reason": "unconfirmed_failure"},
                                status_code=502)
        finalizer = _ForwardUpstreamFinalizer(
            resp, lease,
            on_done=(placement_guard.finish
                     if placement_guard is not None else None))
        body_iterator = _ForwardBodyIterator(
            resp, finalizer, _FORWARD_RESPONSE_CHUNK_SIZE)
        try:
            return _ForwardStreamingResponse(
                body_iterator, status_code=status, headers=out_headers,
                media_type=ctype, finalizer=finalizer)
        except BaseException:
            finalizer()
            raise
    return JSONResponse({"error": "放置重试次数超限",
                         "reason": "not_admitted_limit"}, status_code=502)

app.add_middleware(SessionMiddleware, secret_key=SESSION_SECRET,
                   session_cookie="imagehub_session", max_age=8 * 3600,
                   https_only=_tls_enabled())


@app.exception_handler(queue_sched.QueueTimeout)
async def _queue_timeout_handler(request, exc):
    return JSONResponse(
        status_code=504,
        content={"error": "timeout", "message": str(exc),
                 "target": exc.target, "waited_s": exc.waited_s,
                 "position": exc.position},
    )


@app.exception_handler(queue_sched.QueueFull)
async def _queue_full_handler(request, exc):
    return JSONResponse(
        status_code=429,
        content={"error": "queue_full", "message": str(exc),
                 "limit": exc.limit, "waiting": exc.waiting},
        headers={"Retry-After": "5"},
    )
_jobs = {}
_lock = threading.Lock()
_STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state.json")


def _load_state():
    try:
        with open(_STATE_FILE, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("loaded") in MODELS:
            return d["loaded"]
    except Exception:
        pass
    return None


def _save_state(model_key):
    try:
        with open(_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump({"loaded": model_key, "ts": time.time()}, f)
    except Exception:
        pass


_state = {"loaded": None, "comfy_loaded": None, "active": 0, "switching": False,
          "target": None, "image_pending": 0}
_cond = threading.Condition()

# ---- 健康快照（小黑板）：后台刷新，状态/调度只读内存，不再实时探测 ----
_svc_health = {}
_svc_health_ts = {}
_svc_health_lock = threading.Lock()


def _svc_health_set(svc_key, ok):
    with _svc_health_lock:
        _svc_health[svc_key] = bool(ok)
        _svc_health_ts[svc_key] = time.monotonic()


def _svc_alive_cached(svc_key):
    with _svc_health_lock:
        return bool(_svc_health.get(svc_key))


def _health_refresh_once():
    for k in SERVICES:
        try:
            ok = svc_alive(k)
            if ok and str(k).startswith("k6"):
                ok = (_k6_loopback_ok(SERVICES[k]["port"])
                      and _k6_proc_ok(k, SERVICES[k]["port"])
                      and _k6_health_ok(SERVICES[k]["port"]))
        except Exception:
            ok = False
        _svc_health_set(k, ok)


def _health_loop():
    while True:
        try:
            _health_refresh_once()
        except Exception:
            pass
        time.sleep(5)


# ==================== 直连后端服务 ====================
# 每个服务是一个独立 uvicorn 进程（FastAPI + diffusers），端口固定。
# GPU2/3 显存有限，同一时间只驻留一个服务，切换 = 停旧进程 + 起新进程。
SERVICES = {
    "qwen": {
        "port": 5566, "cwd": "/opt/models/Qwen/Qwen-Image-2.1-Turbo",
        "app": "qwenimage_server:app",
        "env": {"CUDA_VISIBLE_DEVICES": "0,1", "QIMAGE_VAE_TILING": "1"},
        "needs": ["/opt/models/Qwen/Qwen-Image-2.1-Turbo/model_index.json"],
    },
    "zimage": {
        "port": 5565, "cwd": "/opt/models/Tongyi-MAI/Z-Image-Turbo",
        "app": "zimage_server:app", "env": {"CUDA_VISIBLE_DEVICES": "0,1", "ZIMAGE_BALANCED": "1"},
        "needs": ["/opt/models/Tongyi-MAI/Z-Image-Turbo/model_index.json"],
    },
    "moss": {
        "port": 5567, "cwd": "/opt/models/OpenMOSS/MOSS-Image-SFT",
        "app": "moss_server:app", "env": {"CUDA_VISIBLE_DEVICES": "0,1", "MOSS_SPLIT": "1"},
        "needs": ["/opt/models/OpenMOSS/MOSS-Image-SFT/model_index.json"],
    },
    "edit": {
        "port": 5560, "cwd": "/opt/models/Qwen/Qwen-Image-Edit-2511",
        "app": "qwen_edit_server:app",
        "env": {"CUDA_VISIBLE_DEVICES": "0,1", "EDIT_MODE": "split"},
        "needs": [
            "/opt/models/Qwen/Qwen-Image-Edit-2511/model_index.json",
            "/opt/models/Comfy-Org/Qwen-Image-Edit-2511-gguf/qwen-image-edit-2511-Q6_K.gguf",
        ],
    },
    "h3": {
        "port": 5568, "cwd": "/opt/sd.cpp",
        "cmd": ["/opt/sd.cpp/build/bin/sd-server", "--listen-ip", "127.0.0.1",
                "--listen-port", "5568",
                "--diffusion-model", "/opt/models/Unsloth/MiniMax-H3-Image-GGUF/h3_ud_q6k_xl.gguf",
                "--llm", "/opt/models/Unsloth/MiniMax-H3-GGUF/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
                "--vae", "/opt/models/MiniMax/MiniMax-H3-Image/vae/diffusion_pytorch_model.safetensors",
                "--backend", "diffusion=CUDA0,llm=CUDA1,vae=CUDA1"],
        "env": {"CUDA_VISIBLE_DEVICES": "0,1"}, "health_path": "/v1/models", "api": "sdcpp",
        "needs": ["/opt/models/Unsloth/MiniMax-H3-Image-GGUF/h3_ud_q6k_xl.gguf",
                  "/opt/models/Unsloth/MiniMax-H3-GGUF/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
                  "/opt/models/MiniMax/MiniMax-H3-Image/vae/diffusion_pytorch_model.safetensors"],
    },
    "h3t": {
        "port": 5572, "cwd": BASE_DIR,
        "cmd": [os.path.join(BASE_DIR, "tools", "tela_h3.sh")],
        "health_path": "/health", "api": "tela",
        "container": "imagehub-h3t", "container_port": 8765,
        "needs": ["/opt/tela-models/diffusion_models/minimax-h3-image-int4.safetensors",
                  "/opt/tela-models/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors",
                  "/opt/tela-models/vae/ostris_h3_image_vae_fp16.safetensors"],
    },
    "h3v": {
        "port": 5573, "cwd": BASE_DIR,
        "cmd": [os.path.join(BASE_DIR, "tools", "tela_h3v.sh")],
        "health_path": "/health", "api": "tela",
        "container": "imagehub-h3v", "container_port": 8765,
        "needs": ["/opt/tela-models/diffusion_models/minimax-h3-fl2va-int4.safetensors",
                  "/opt/tela-models/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors",
                  "/opt/tela-models/vae/minimax_h3_video_vae_int8_convrot.safetensors",
                  "/opt/tela-models/vae/minimax_h3_audio_vae_fp32.safetensors"],
    },
    "h3v2": {
        "port": 5575, "cwd": BASE_DIR,
        "cmd": [os.path.join(BASE_DIR, "tools", "tela_h3v2.sh")],
        "health_path": "/health", "api": "tela",
        "container": "imagehub-h3v2", "container_port": 8765,
        "needs": ["/opt/tela-models/diffusion_models/minimax-h3-fl2va-int4.safetensors",
                  "/opt/tela-models/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors",
                  "/opt/tela-models/vae/minimax_h3_video_vae_int8_convrot.safetensors",
                  "/opt/tela-models/vae/minimax_h3_audio_vae_fp32.safetensors"],
    },
    "h3ray": {
        "port": 8190, "cwd": BASE_DIR,
        "cmd": [os.path.join(BASE_DIR, "tools", "raylight_h3.sh")],
        "health_path": "/system_stats", "api": "raylight",
        "container": "raylight-h3", "container_port": 8189,
        "needs": ["/opt/raylight-models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                  "/opt/raylight-models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                  "/opt/raylight-models/vae/minimax_h3_video_vae_fp16.safetensors",
                  "/opt/raylight-models/vae/minimax_h3_audio_vae_fp32.safetensors"],
    },
    "k6": {
        "port": 5574, "cwd": "/opt/kandinsky6-service",
        "app": "kandinsky6_service:app",
        "health_path": "/health",
        "env": {"KANDINSKY_MODEL_DIR": "/opt/kandinsky6-lite",
                "CUDA_VISIBLE_DEVICES": "1"},
        "needs": ["/opt/kandinsky6-lite/model_index.json"],
    },
    # k6 多实例：每张卡一个进程（端口依次 5579/5581/5583）
    "k6b": {
        "port": 5579, "cwd": "/opt/kandinsky6-service",
        "app": "kandinsky6_service:app",
        "health_path": "/health",
        "env": {"KANDINSKY_MODEL_DIR": "/opt/kandinsky6-lite",
                "CUDA_VISIBLE_DEVICES": "0"},
        "needs": ["/opt/kandinsky6-lite/model_index.json"],
    },
    "k6c": {
        "port": 5581, "cwd": "/opt/kandinsky6-service",
        "app": "kandinsky6_service:app",
        "health_path": "/health",
        "env": {"KANDINSKY_MODEL_DIR": "/opt/kandinsky6-lite",
                "CUDA_VISIBLE_DEVICES": "0"},
        "needs": ["/opt/kandinsky6-lite/model_index.json"],
    },
    "k6d": {
        "port": 5583, "cwd": "/opt/kandinsky6-service",
        "app": "kandinsky6_service:app",
        "health_path": "/health",
        "env": {"KANDINSKY_MODEL_DIR": "/opt/kandinsky6-lite",
                "CUDA_VISIBLE_DEVICES": "0"},
        "needs": ["/opt/kandinsky6-lite/model_index.json"],
    },
}

# k6 内部令牌在 SERVICES 定义后注入（持久化，BFF 重启后仍可复用已驻留实例）
SERVICES["k6"]["env"]["K6_TOKEN"] = K6_TOKEN
for _k6x in ("k6b", "k6c", "k6d"):
    SERVICES[_k6x]["env"]["K6_TOKEN"] = K6_TOKEN

def _model_ready(model_key):
    """模型是否可用：服务已接入且权重文件存在"""
    spec = MODELS.get(model_key)
    if not spec:
        return False
    if spec.get("comfy_only"):
        return all(os.path.exists(p) for p in spec.get("needs", []))
    svc = SERVICES.get(spec["svc"], {})
    if svc.get("pending") or not (svc.get("app") or svc.get("cmd")):
        return False
    return all(os.path.exists(p) for p in svc.get("needs", []))


MODELS = {
    "h3": {"name": "h3", "svc": "h3", "label": "MiniMax H3-Image",
           "size": (1024, 1024), "max_size": 2048, "warm": (768, 768),
           "note": "sd.cpp GGUF UD-Q6，6步，中文文字最强",
           "gpus": "GPU2+GPU3 · DiT@2 编码器@3"},
    "h3t": {"name": "h3t", "svc": "h3t", "label": "MiniMax H3-Image (Tela)",
            "size": (1024, 1024), "max_size": 2048, "warm": (1024, 1024),
            "note": "Tela INT4 W4A8，单卡，速度/显存优化；用于与 h3 对比",
            "gpus": "GPU1 · 单卡", "direct_only": True},
    "h3v": {"name": "h3v", "svc": "h3v", "label": "MiniMax H3 Video (Tela)",
            "size": (736, 1024), "max_size": 2048, "warm": (736, 1024),
            "note": "Tela FL2VA INT4，文生视频 + 32kHz 音频",
            "gpus": "GPU0 · 单卡", "hidden": True, "direct_only": True},
    "h3ray": {"name": "h3ray", "svc": "h3ray", "label": "MiniMax H3 Video (Raylight)",
              "size": (768, 1024), "max_size": 2048, "warm": (768, 1024),
              "note": "Raylight 双卡 USP，ComfyUI 后端",
              "gpus": "GPU0+GPU1", "hidden": True, "direct_only": True},
    "k6": {"name": "k6", "svc": "k6", "label": "Kandinsky 6 Lite",
           "size": (480, 864), "max_size": 1024, "warm": (480, 864),
           "note": "Kandinsky 6.0 Lite 3B（MIT），10 步蒸馏，5 秒 + 44kHz 音频",
           "gpus": "GPU1 · 单卡", "hidden": True, "direct_only": True},
    "qwen": {"name": "qwen", "svc": "qwen", "label": "Qwen-Image-2.1-Turbo",
             "size": (1024, 1024), "max_size": 2048, "warm": (640, 640),
             "note": "Elo1047，8步，中文排版强",
             "gpus": "GPU2+GPU3 · DiT@2 编码器@3"},
    "zimage": {"name": "zimage", "svc": "zimage", "label": "Z-Image-Turbo",
               "size": (1024, 1024), "max_size": 2048, "warm": (640, 640),
               "note": "6B 极速模型，8步",
               "gpus": "GPU2 · 单卡全驻留"},
    "moss": {"name": "moss", "svc": "moss", "label": "MOSS-Image-SFT",
             "size": (1024, 1024), "max_size": 2048, "warm": (640, 640),
             "note": "布局/海报专精，25步",
             "gpus": "GPU2+GPU3 · 编码器@2 DiT@3"},
    "flux2klein": {
        "name": "flux2klein", "svc": "comfy", "label": "FLUX.2 Klein 4B",
        "size": (1024, 1024), "max_size": 2048, "warm": (1024, 1024),
        "note": "4 步蒸馏，速度最快，英文/写实强",
        "gpus": "ComfyUI · GPU0/1",
        "comfy_only": True,
        "needs": [
            "/opt/ComfyUI/models/diffusion_models/flux-2-klein-4b-fp8.safetensors",
            "/opt/ComfyUI/models/text_encoders/qwen_3_4b.safetensors",
            "/opt/ComfyUI/models/vae/flux2-vae.safetensors",
        ],
    },
    "nemotron": {
        "name": "nemotron", "svc": "comfy", "label": "Nemotron-30B-A3B",
        "size": (1024, 1024), "max_size": 2048, "warm": (1024, 1024),
        "note": "自回归 30B/3B W4A8，写实/长提示词强",
        "gpus": "ComfyUI · GPU0/1",
        "comfy_only": True,
        "needs": [
            "/opt/ComfyUI/models/diffusion_models/nemotron-image/"
            "nemotron_labs_image_30b_a3b_w4a8.safetensors",
            "/opt/ComfyUI/models/vae/nemotron-image/"
            "nemotron_labs_image_tokenizer_bf16.safetensors",
            "/opt/ComfyUI/models/text_encoders/qwen_3_4b.safetensors",
        ],
    },
}


# 恢复上次驻留模型（BFF 重启后 auto 仍可用）
try:
    _state["loaded"] = _load_state()
    if _state["loaded"]:
        logger.info(f"恢复驻留模型状态: {_state['loaded']}")
except Exception:
    pass


# ==================== 工具函数 ====================
_schema_lock = threading.Lock()
_schema_ready = False


def _pg_enabled():
    """是否使用 openGauss；配置了 PG 但驱动不可用时拒绝回退（fail-closed）。"""
    configured = bool(os.environ.get("IMAGEHUB_PG_DSN") or os.environ.get("IMAGEHUB_PG_HOST"))
    if not configured:
        return False
    if pgdb is None:
        raise RuntimeError("已配置 IMAGEHUB_PG_*，但 psycopg2/pgdb 不可用；拒绝回退 SQLite")
    return True


def _ensure_schema():
    """建表、WAL、迁移、索引、启动中断标记，只执行一次。"""
    global _schema_ready
    if _schema_ready:
        return
    if _pg_enabled():
        pgdb.ensure_schema()
        _schema_ready = True
        return
    with _schema_lock:
        if _schema_ready:
            return
        conn = sqlite3.connect(DB_PATH, timeout=5)
        try:
            conn.execute("""CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY, prompt TEXT, models TEXT, created REAL,
                results TEXT)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS users(
                id TEXT PRIMARY KEY, username TEXT, display_name TEXT,
                is_admin INTEGER DEFAULT 0, source TEXT DEFAULT 'yz',
                synced_at REAL, updated_at REAL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS api_keys(
                id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, key_hash TEXT UNIQUE,
                role TEXT DEFAULT 'user', enabled INTEGER DEFAULT 1,
                created REAL, last_used REAL, quota_json TEXT)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS audit(
                id INTEGER PRIMARY KEY AUTOINCREMENT, actor TEXT, action TEXT,
                detail TEXT, created REAL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS presets(
                id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, value TEXT, created REAL,
                UNIQUE(kind, value))""")
            conn.execute("""CREATE TABLE IF NOT EXISTS projects(
                id TEXT PRIMARY KEY, name TEXT, owner TEXT, created REAL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS assets(
                id TEXT PRIMARY KEY, project_id TEXT, kind TEXT, path TEXT,
                meta TEXT, created REAL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS tts_audio(
                id TEXT PRIMARY KEY, created REAL NOT NULL, variant TEXT, text TEXT,
                language TEXT, speaker TEXT, instruct TEXT, file TEXT,
                duration REAL, elapsed REAL, size INTEGER,
                status TEXT DEFAULT 'ok', error TEXT)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS asr_results(
                id TEXT PRIMARY KEY, created REAL NOT NULL, model TEXT,
                language TEXT, text TEXT, chars INTEGER,
                duration REAL, elapsed REAL, rtf REAL, owner TEXT,
                server_id TEXT)""")
            conn.execute("""CREATE INDEX IF NOT EXISTS idx_asr_results_created
                ON asr_results(created DESC)""")
            try:
                conn.execute("ALTER TABLE asr_results ADD COLUMN owner TEXT")
                conn.commit()
            except Exception:
                pass
            # owner 索引必须放在 ALTER 之后：旧库建表时没有 owner 列
            try:
                conn.execute("ALTER TABLE asr_results ADD COLUMN server_id TEXT")
                conn.commit()
            except Exception:
                pass
            try:
                conn.execute("""CREATE INDEX IF NOT EXISTS idx_asr_results_owner
                    ON asr_results(owner, created DESC)""")
                conn.execute("""CREATE INDEX IF NOT EXISTS
                    idx_asr_results_server_owner
                    ON asr_results(server_id, owner, created DESC)""")
            except Exception:
                logger.warning("ASR owner/server 索引创建失败", exc_info=True)
            conn.execute("PRAGMA journal_mode=WAL")
            try:
                conn.execute("ALTER TABLE jobs ADD COLUMN status TEXT DEFAULT 'done'")
                conn.commit()
            except Exception:
                pass
            try:
                conn.execute("ALTER TABLE api_keys ADD COLUMN key_plain TEXT")
                conn.commit()
            except Exception:
                pass
            try:
                conn.execute("ALTER TABLE jobs ADD COLUMN project TEXT")
                conn.commit()
            except Exception:
                pass
            # 语音记录：所属模型 / 生成批次（同批多音色为一组）/ 音色标签
            for _col, _typ in (("model", "TEXT"), ("grp", "TEXT"), ("voice", "TEXT")):
                try:
                    conn.execute(f"ALTER TABLE tts_audio ADD COLUMN {_col} {_typ}")
                    conn.commit()
                except Exception:
                    pass
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_project_created "
                         "ON jobs(project, created DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tts_audio_created "
                         "ON tts_audio(created DESC)")
            conn.execute("UPDATE jobs SET status='interrupted' "
                         "WHERE status IN ('running','queued')")
            conn.commit()
        finally:
            conn.close()
        _schema_ready = True


def db(readonly=False):
    if _pg_enabled():
        pgdb.ensure_schema()
        return pgdb.connect(readonly=readonly)
    _ensure_schema()
    if readonly:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=5)
    else:
        conn = sqlite3.connect(DB_PATH, timeout=5)
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


# ==================== 缩略图 ====================
_thumb_locks = {}
_thumb_locks_guard = threading.Lock()
_thumb_q = queue.Queue(maxsize=2000)
_thumb_workers_started = False
_thumb_workers_lock = threading.Lock()


def _thumb_path(filename, w):
    name = os.path.basename(filename)
    w = max(64, min(int(w), 1024))
    return os.path.join(THUMB_DIR, f"{os.path.splitext(name)[0]}_{w}.jpg")


def _find_source(filename):
    name = os.path.basename(filename)
    for d in [OUTPUT_DIR] + LEGACY_DIRS:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return None


def _thumb_lock(out):
    with _thumb_locks_guard:
        return _thumb_locks.setdefault(out, threading.Lock())


def _ensure_thumb(filename, w):
    from PIL import Image
    w = max(64, min(int(w), 1024))
    name = os.path.basename(filename)
    out = _thumb_path(name, w)
    if os.path.isfile(out):
        return out
    with _thumb_lock(out):
        if os.path.isfile(out):
            return out
        src = _find_source(name)
        if not src:
            return None
        im = Image.open(src).convert("RGB")
        im.thumbnail((w, w * 8))
        fd, tmp = tempfile.mkstemp(prefix=".thumb_", suffix=".jpg", dir=THUMB_DIR)
        os.close(fd)
        try:
            im.save(tmp, "JPEG", quality=82)
            os.replace(tmp, out)
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
    return out


def _thumb_worker():
    while True:
        image, w = _thumb_q.get()
        try:
            _ensure_thumb(image, w)
        except Exception as e:
            logger.warning(f"缩略图预生成失败 {image} w={w}: {e}")
        finally:
            _thumb_q.task_done()


def _start_thumb_workers():
    global _thumb_workers_started
    with _thumb_workers_lock:
        if _thumb_workers_started:
            return
        _thumb_workers_started = True
        for _ in range(2):
            threading.Thread(target=_thumb_worker, daemon=True,
                             name="thumb-worker").start()


def _prewarm_thumbs(results):
    _start_thumb_workers()
    for r in results or []:
        if not isinstance(r, dict) or r.get("status") != "ok":
            continue
        image = r.get("image")
        if not image:
            continue
        for w in (160, 480, 1024):
            try:
                _thumb_q.put_nowait((image, w))
            except queue.Full:
                logger.warning("缩略图预生成队列已满，跳过剩余任务")
                return


def _prewarm_history_thumbs(limit=200):
    try:
        conn = db(readonly=True)
        rows = conn.execute("SELECT results FROM jobs ORDER BY created DESC LIMIT ?",
                            (limit,)).fetchall()
        conn.close()
    except Exception as e:
        logger.warning(f"读取历史缩略图回填失败: {e}")
        return
    for (raw,) in rows:
        try:
            results = json.loads(raw or "[]")
        except Exception:
            continue
        _prewarm_thumbs(results)


def http_post(url, payload, timeout=1800, headers=None):
    h = {"Content-Type": "application/json"}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def svc_alive(svc_key, timeout=3):
    svc = SERVICES.get(svc_key)
    if not svc or svc.get("pending"):
        return False
    try:
        hp = svc.get("health_path", "/health")
        with urllib.request.urlopen(f"http://127.0.0.1:{svc['port']}{hp}", timeout=timeout) as r:
            if r.status != 200:
                return False
            if svc.get("api") == "tela":
                try:
                    d = json.loads(r.read())
                except Exception:
                    return False
                return bool(d.get("ok") and d.get("ready"))
            return True
    except Exception:
        return False


def _pidfile(svc_key):
    return os.path.join(RUN_DIR, f"{svc_key}.pid")


def _read_pid(svc_key):
    try:
        with open(_pidfile(svc_key)) as f:
            return int(f.read().strip())
    except Exception:
        return None


def _pid_on_port_strict(port):
    """无监听返回 None；命令缺失、非零退出或超时均显式失败。"""
    ss = ("/usr/sbin/ss" if os.path.exists("/usr/sbin/ss")
          else (shutil.which("ss") or "/usr/bin/ss"))
    result = subprocess.run([ss, "-lptnH", f"sport = :{port}"],
                            capture_output=True, text=True, timeout=5)
    if result.returncode != 0:
        raise RuntimeError(f"端口 {port} 探测失败")
    m = re.search(r"pid=(\d+)", result.stdout)
    if result.stdout.strip() and not m:
        raise RuntimeError(f"端口 {port} 存在监听但无法确认 PID")
    return int(m.group(1)) if m else None


def _pid_on_port(port):
    """旧调用方兼容；安全释放决策必须使用 strict 版本。"""
    try:
        return _pid_on_port_strict(port)
    except Exception:
        return None


def _tts_url(path, port=None):
    return f"http://127.0.0.1:{port or TTS_WORKERS[0]['port']}{path}"


def _tts_json(path, timeout=5, port=None):
    """GET TTS 服务 JSON；不可达返回 None。"""
    try:
        with urllib.request.urlopen(_tts_url(path, port), timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


def _tts_call(method, path, body=None, data=None, content_type=None,
              timeout=600, port=None):
    """调用 TTS 服务，返回 (status, bytes, content_type)；不抛网络异常。"""
    headers = {}
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    elif content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(_tts_url(path, port), data=data, headers=headers,
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), r.headers.get("content-type", "")
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers.get("content-type", "application/json")
    except Exception as e:
        return 503, json.dumps({"detail": f"TTS 服务不可用: {e}"}).encode(), "application/json"


def _tts_detail(body):
    try:
        return json.loads(body).get("detail") or body.decode(errors="replace")[:200]
    except Exception:
        return body.decode(errors="replace")[:200]


def _tts_worker(port):
    return _tts["workers"].setdefault(
        port, {"proc": None, "pid": None, "state": "stopped", "error": None})


def _tts_all_worker_specs():
    """当前 specs 与全量扫描发现的旧端口并集，停止/确认不得漏掉。"""
    by_port = {int(w["port"]): w for w in TTS_WORKERS}
    for port in _tts.get("adopted_ports") or []:
        try:
            port = int(port)
        except (TypeError, ValueError):
            continue
        by_port.setdefault(port, {"port": port})
    return [by_port[port] for port in sorted(by_port)]


def _proc_state_starttime(pid):
    pid = int(pid)
    if pid <= 0:
        raise ValueError("invalid pid")
    with open(f"/proc/{pid}/stat", "rb") as f:
        data = f.read()
    tail = data[data.rindex(b")") + 2:].split()
    return tail[0].decode("ascii", "ignore"), tail[19].decode("ascii", "ignore")


def _proc_relation(pid):
    """读取 PPid/PGID/SID；调用方据此做进程组亲缘 fencing。"""
    pid = int(pid)
    if pid <= 0:
        raise ValueError("invalid pid")
    with open(f"/proc/{pid}/stat", "rb") as f:
        data = f.read()
    tail = data[data.rindex(b")") + 2:].split()
    return {"ppid": int(tail[1]), "pgid": int(tail[2]), "sid": int(tail[3])}


def _proc_start_epoch(pid, starttime=None):
    """把 /proc 的启动刻度换成 wall-clock；任何未知都返回 None。"""
    try:
        if starttime is None:
            _state, starttime = _proc_state_starttime(pid)
        ticks = int(starttime)
        hz = int(os.sysconf("SC_CLK_TCK"))
        if ticks < 0 or hz <= 0:
            return None
        btime = None
        with open("/proc/stat", encoding="ascii") as f:
            for line in f:
                if line.startswith("btime "):
                    btime = int(line.split()[1])
                    break
        if btime is None or btime <= 0:
            return None
        started = btime + ticks / float(hz)
        return started if math.isfinite(started) else None
    except (OSError, ValueError, TypeError, IndexError, AttributeError):
        return None


def _pid_exited(pid, starttime=None):
    """不存在、starttime 已变化或 zombie 表示原进程消失；未知失败。"""
    try:
        state, current_starttime = _proc_state_starttime(pid)
    except FileNotFoundError:
        return True
    except (OSError, ValueError, TypeError, IndexError, AttributeError):
        return False
    if starttime is not None and current_starttime != str(starttime):
        return True
    return state == "Z"


def _read_proc_argv(pid):
    with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
        return [x.decode("utf-8", "ignore")
                for x in f.read().split(b"\0") if x]


def _tts_cmdline_port(argv):
    """从完整命令行提取 TTS worker 端口，用于发现已不在新 specs 的进程。"""
    if "tts_service.app" not in argv:
        return None
    for i, arg in enumerate(argv):
        value = None
        if arg == "--port" and i + 1 < len(argv):
            value = argv[i + 1]
        elif arg.startswith("--port="):
            value = arg.split("=", 1)[1]
        if value is None:
            continue
        try:
            port = int(value)
        except (TypeError, ValueError):
            continue
        if 1 <= port <= 65535:
            return port
    return None


def _tts_cmdline_matches(argv, port):
    if "tts_service.app" not in argv:
        return False
    port = str(int(port))
    for i, arg in enumerate(argv):
        if arg == "--port" and i + 1 < len(argv) and argv[i + 1] == port:
            return True
        if arg == f"--port={port}":
            return True
    return False


def _tts_track_adopted_pid(pid, port):
    """先尝试 pidfd 固定身份，再复核命令行、UID 与 starttime。"""
    fd = None
    try:
        try:
            fd = os.pidfd_open(int(pid))
        except (AttributeError, OSError):
            # 与 safe_kill 一致：无 pidfd 时用前后一致的 starttime fencing。
            fd = None
        _state, starttime = _proc_state_starttime(pid)
        argv = _read_proc_argv(pid)
        if not _tts_cmdline_matches(argv, port):
            raise ValueError("not a matching TTS worker")
        if os.stat(f"/proc/{int(pid)}").st_uid != os.getuid():
            raise ValueError("TTS worker UID mismatch")
        _state, current_starttime = _proc_state_starttime(pid)
        if current_starttime != starttime:
            raise ValueError("TTS worker PID reused during adoption")
        return {"pid": int(pid), "pidfd": fd, "starttime": starttime}
    except (OSError, ValueError, TypeError, AttributeError, IndexError):
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        return None


def _tts_scan_own_argv(pid):
    """扫描只接受本 UID 进程；None=读取/验证未知，空列表=跳过。"""
    try:
        if os.stat(f"/proc/{int(pid)}").st_uid != os.getuid():
            return []
        return _read_proc_argv(pid)
    except (FileNotFoundError, ProcessLookupError):
        return []
    except (OSError, ValueError, TypeError):
        return None


def _tts_scan_worker_pids(port):
    """扫描本机同端口 TTS cmdline，包括尚未/不再监听的进程。"""
    try:
        names = os.listdir("/proc")
    except OSError:
        return None
    pids = []
    for name in names:
        if not name.isdigit() or int(name) == os.getpid():
            continue
        argv = _tts_scan_own_argv(int(name))
        if argv is None:
            return None
        if argv and _tts_cmdline_matches(argv, port):
            pids.append(int(name))
    return pids


def _tts_scan_all_worker_pids():
    """一次扫描全部 tts_service.app，返回 {port: [pid]}；扫描未知则失败关闭。"""
    try:
        names = os.listdir("/proc")
    except OSError:
        return None
    found = {}
    for name in names:
        if not name.isdigit() or int(name) == os.getpid():
            continue
        argv = _tts_scan_own_argv(int(name))
        if argv is None:
            return None
        if not argv:
            continue
        port = _tts_cmdline_port(argv)
        if port is not None:
            found.setdefault(port, []).append(int(name))
    return found


def _tts_adopted_record_exited(record):
    """已复用的 PID 不是可释放的旧进程；等复用进程也消失后再确认。"""
    if not record.get("starttime"):
        return False
    try:
        state, starttime = _proc_state_starttime(record["pid"])
    except FileNotFoundError:
        return True
    except (OSError, ValueError, TypeError, IndexError, AttributeError):
        return False
    if starttime != str(record["starttime"]):
        return False
    return state == "Z"


def _tts_port_pid_adopt_conflict(st, pid):
    """监听 PID 若已是 adopted 记录的新进程，禁止端口兜底误杀。"""
    for record in st.get("adopted") or []:
        if int(record.get("pid") or 0) != int(pid):
            continue
        expected = record.get("starttime")
        if not expected:
            return True
        try:
            _state, current = _proc_state_starttime(pid)
        except (OSError, ValueError, TypeError, IndexError, AttributeError):
            return True
        if current != str(expected):
            return True
    return False


def _tts_close_adopted(records):
    for record in records:
        try:
            os.close(record["pidfd"])
        except (OSError, KeyError, TypeError):
            pass


def _tts_worker_release_confirmed(port, st):
    """Popen、/proc 与 strict 端口三路都确认，才允许释放执行权。"""
    if st.get("adopt_scan_unknown"):
        return False
    proc = st.get("proc")
    try:
        if proc is not None and proc.poll() is None:
            return False
    except Exception:
        return False
    pid = st.get("pid")
    if pid is None and proc is not None:
        pid = getattr(proc, "pid", None)
    adopted = st.get("adopted") or []
    if any(not _tts_adopted_record_exited(record) for record in adopted):
        return False
    if not adopted and pid is not None and not _pid_exited(pid):
        return False
    try:
        return _pid_on_port_strict(port) is None
    except Exception:
        return False


def _asr_gateway_unload(mark_groups=True):
    """释放 ASR；ASR 有活动任务时返回 409，不强行卸载。

    图像/TTS 入口每次都会调用本函数；ASR 明确空闲（无 loaded/running）时
    直接跳过，避免网关日志里“不停的卸载”。状态查不到时仍按原逻辑调用。
    网关确认空闲/已卸载且当前无 ASR 在途请求时，通知 ASR 组账本推进已就绪
    持久组的整组释放（Task9；mark_groups=False 供内部/测试显式禁用）。
    """
    def _done():
        if mark_groups and _asr_active == 0 and _ASR_GROUPS:
            try:
                _asr_groups_mark_unloaded()
            except Exception:
                logger.warning("ASR 组释放标记失败", exc_info=True)
        if _ASR_GROUPS:
            try:
                _asr_rearm_releasing_groups()
            except Exception:
                logger.warning("ASR 组释放重入失败", exc_info=True)
        return True

    try:
        with urllib.request.urlopen(ASR_GATEWAY_URL + "/api/models",
                                    timeout=5) as r:
            models = (json.loads(r.read().decode("utf-8"))
                      .get("models") or {})
        if models and not any(
                int(m.get("running") or 0) or int(m.get("loaded") or 0)
                for m in models.values() if isinstance(m, dict)):
            return _done()
    except Exception:
        pass
    try:
        rq = urllib.request.Request(
            ASR_GATEWAY_URL + "/api/unload",
            data=json.dumps({}).encode(), method="POST",
            headers={"Content-Type": "application/json",
                     "X-Api-Key": ASR_GATEWAY_KEY})
        with urllib.request.urlopen(rq, timeout=60) as r:
            r.read()
        return _done()
    except urllib.error.HTTPError as e:
        return False
    except Exception:
        return False


def _asr_active_inc():
    global _asr_active
    with _cond:
        _asr_active += 1
        _cond.notify_all()


def _asr_active_dec():
    global _asr_active
    with _cond:
        _asr_active = max(0, _asr_active - 1)
        _cond.notify_all()


def _wait_asr_idle(timeout):
    deadline = time.time() + timeout
    with _cond:
        while _asr_active > 0:
            left = deadline - time.time()
            if left <= 0:
                return False
            _cond.wait(min(left, 2))
    return True


def _asr_release_for_image(timeout=900):
    """图像加载前释放 ASR；等 ASR 在途任务完成后卸载，不 kill。"""
    deadline = time.time() + timeout
    while True:
        left = deadline - time.time()
        if left <= 0 or not _wait_asr_idle(left):
            raise HTTPException(504, "等待 ASR 任务结束超时，暂时无法加载图像模型")
        left = deadline - time.time()
        if left <= 0 or not _arbiter_acquire(left):
            raise HTTPException(504, "等待 ASR 资源排队超时")
        unloaded = False
        try:
            # 拿到票后复核，防止等待期间又有 ASR 请求进入
            with _cond:
                if _asr_active > 0:
                    continue
            try:
                with urllib.request.urlopen(
                        ASR_GATEWAY_URL + "/api/models", timeout=10) as r:
                    models = (json.loads(r.read().decode("utf-8"))
                              .get("models") or {})
            except Exception:
                return
            if not any(int(v.get("loaded") or 0) for v in models.values()):
                try:
                    _asr_groups_mark_unloaded()
                    _asr_rearm_releasing_groups()
                except Exception:
                    logger.warning("ASR 组释放标记失败", exc_info=True)
                return
            unloaded = _asr_gateway_unload()
        finally:
            _arbiter_release()
        if unloaded:
            # 网关返回成功不代表显存已释放：等 loaded 全部归零再让图像加载，
            # 否则会出现「ASR 已卸载但 GPU 还被 worker 占着」导致图像 OOM。
            wait_until = time.time() + 60
            while time.time() < wait_until:
                try:
                    with urllib.request.urlopen(
                            ASR_GATEWAY_URL + "/api/models", timeout=10) as r:
                        models = (json.loads(r.read().decode("utf-8"))
                                  .get("models") or {})
                    if not any(int(v.get("loaded") or 0)
                               for v in models.values()):
                        break
                except Exception:
                    break
                time.sleep(2)
            try:
                _asr_groups_mark_unloaded()
                _asr_rearm_releasing_groups()
            except Exception:
                logger.warning("ASR 组释放标记失败", exc_info=True)
            time.sleep(2)   # 给 CUDA 分配器留一点释放时间
            return
        if time.time() >= deadline:
            raise HTTPException(504, "ASR 仍在卸载，请稍后重试")
        time.sleep(2)


def _image_release_for_asr():
    """ASR 加载前停图像后端；调用方已确认图像空闲。"""
    for k in SERVICES:
        try:
            stop_service(k)
        except Exception:
            pass
    try:
        _stop_comfy()
    except Exception:
        pass
    with _cond:
        _state["loaded"] = None
        _state["comfy_loaded"] = None
    _save_state(None)


@contextlib.contextmanager
def _asr_resource_session(timeout=900):
    """ASR 资源窗口：拿票→停图像→放票→标记 ASR active；不长时间占票。

    ASR 已经 active 时直接复用窗口：并发请求无需再次等待图像空闲/停图像，
    否则每条请求都重复释放后端，既慢又让并发请求看起来串行。
    """
    global _asr_active
    with _cond:
        if _asr_active > 0:
            _asr_active += 1
            _cond.notify_all()
            reuse = True
        else:
            reuse = False
    if reuse:
        try:
            yield
        finally:
            _asr_active_dec()
        return
    deadline = time.time() + timeout
    while True:
        left = deadline - time.time()
        if left <= 0 or not _wait_image_idle(left):
            raise HTTPException(504, "等待图像任务结束超时，暂时无法加载 ASR 模型")
        left = deadline - time.time()
        if left <= 0 or not _arbiter_acquire(left):
            raise HTTPException(504, "等待 ASR 资源排队超时")
        acquired = True
        try:
            if _image_busy():
                continue
            with _cond:
                already = _asr_active > 0
            if not already:
                _image_release_for_asr()
            _asr_active_inc()
            _arbiter_release()
            acquired = False
            break
        finally:
            if acquired:
                _arbiter_release()
    try:
        yield
    finally:
        _asr_active_dec()


def _tts_ready_reuse_safe(st, port):
    """ready 复用必须绑定当前 proc，或唯一且身份已核验的 adopted listener。"""
    if st.get("adopt_scan_unknown"):
        return False
    adopted = st.get("adopted") or []
    if not adopted:
        proc = st.get("proc")
        if proc is None:
            return False
        try:
            if proc.poll() is not None:
                return False
            return _pid_on_port_strict(port) == int(proc.pid)
        except (OSError, ValueError, TypeError, AttributeError):
            return False
    if st.get("proc") is not None or len(adopted) != 1:
        return False
    record = adopted[0]
    expected = record.get("starttime")
    if not expected:
        return False
    try:
        pid = int(record["pid"])
        if _pid_on_port_strict(port) != pid:
            return False
        state, current = _proc_state_starttime(pid)
    except (OSError, ValueError, TypeError, IndexError, AttributeError):
        return False
    return current == str(expected) and state != "Z"


def _tts_start(timeout=300, specs=None):
    """启动 TTS worker（默认全部；specs 仅启动指定 placement 组 worker）。"""
    target_specs = list(TTS_WORKERS) if specs is None else [dict(w) for w in specs]
    with _tts_lock:
        # 1) 先看现有 worker
        all_ready = True
        for w in target_specs:
            st = _tts_worker(w["port"])
            health = _tts_json("/health", timeout=2, port=w["port"])
            if health and health.get("state") == "ready":
                if _tts_ready_reuse_safe(st, w["port"]):
                    st["state"] = "ready"
                    st["error"] = None
                    if "gpu" in w:
                        st["gpu"] = int(w.get("gpu") or 0)
                    continue
                st["state"] = "error"
                st["error"] = "TTS adopted worker ready 身份不安全"
            if health and health.get("state") == "error":
                st["state"] = "error"
                st["error"] = health.get("error") or "TTS 加载失败"
                _tts["state"] = "error"
                _tts["error"] = st["error"]
                if specs is None:
                    _tts_stop(reset_error=False)
                else:
                    _tts_stop(reset_error=False, specs=target_specs)
                return False
            all_ready = False
        if all_ready:
            _tts["state"] = "ready"
            _tts["error"] = None
            return True

        # adopted 非 ready 或扫描身份未知时，先完整停止；未确认绝不启动新 proc。
        if any((_tts_worker(w["port"]).get("adopt_scan_unknown")
                or (_tts_worker(w["port"]).get("adopted")
                    and _tts_worker(w["port"]).get("state") != "ready"))
               for w in target_specs):
            if specs is None:
                _tts_stop(reset_error=False)
                stopped_ok = _tts_local_workers_stopped()
            else:
                _tts_stop(reset_error=False, specs=target_specs)
                stopped_ok = _tts_local_workers_stopped(specs=target_specs)
            if not stopped_ok:
                _tts["state"] = "stopping"
                _tts["error"] = "TTS adopted worker 停止未确认，禁止启动新 worker"
                return False

        # 只有确实要启动 worker 时才释放 ASR
        _asr_gateway_unload()
        if not os.path.exists(TTS_PY):
            _tts["state"] = "error"
            _tts["error"] = f"TTS Python 不存在: {TTS_PY}"
            return False
        for path in TTS_MODELS.values():
            if not os.path.isdir(path):
                _tts["state"] = "error"
                _tts["error"] = f"模型目录不存在: {path}"
                return False

        # 2) 启动缺失的 worker；已健康的 adopted/直连 worker 直接复用
        for w in target_specs:
            st = _tts_worker(w["port"])
            if st.get("state") == "ready":
                continue
            proc = st.get("proc")
            if proc and proc.poll() is None:
                continue
            env = os.environ.copy()
            # 身份签名密钥只留在 BFF，不能传给模型子进程
            env.pop("IMAGEHUB_IDENTITY_KEY", None)
            env.update({
                "CUDA_VISIBLE_DEVICES": str(w["gpu"]),
                "PYTHONPATH": BASE_DIR,
                "HF_HUB_OFFLINE": "1",
                "TTS_BATCH_ROOT": TTS_BATCH_ROOT,
                "TTS_ASSET_ROOT": TTS_OUT_DIR,
            })
            cmd = [TTS_PY, "-m", "tts_service.app", "--host", "127.0.0.1",
                   "--port", str(w["port"]),
                   "--custom", TTS_MODELS["custom"],
                   "--design", TTS_MODELS["design"],
                   "--clone", TTS_MODELS["clone"],
                   "--devices", "cuda:0,cuda:0,cuda:0"]
            log_path = os.environ.get(
                "IMAGEHUB_TTS_LOG", f"/var/log/imagehub_tts_{w['port']}.log")
            try:
                log = open(log_path, "ab")
            except OSError:
                log = open(os.path.join(
                    RUN_DIR, f"imagehub_tts_{w['port']}.log"), "ab")
            try:
                proc = subprocess.Popen(
                    cmd, cwd=BASE_DIR, env=env, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True)
            except Exception as e:  # noqa: BLE001
                _tts["state"] = "error"
                _tts["error"] = f"TTS worker {w['port']} 启动失败: {e}"
                if specs is None:
                    _tts_stop(reset_error=False)
                else:
                    _tts_stop(reset_error=False, specs=target_specs)
                return False
            finally:
                log.close()
            st["proc"] = proc
            st["pid"] = proc.pid
            st["state"] = "loading"
            st["error"] = None
            if "gpu" in w:
                st["gpu"] = int(w.get("gpu") or 0)

        _tts["proc"] = _tts_worker(target_specs[0]["port"]).get("proc")
        _tts["state"] = "loading"
        _tts["error"] = None

        # 3) 等所有 worker 就绪
        t0 = time.time()
        while time.time() - t0 < timeout:
            states = []
            for w in target_specs:
                st = _tts_worker(w["port"])
                health = _tts_json("/health", timeout=2, port=w["port"])
                if health and health.get("state") == "ready":
                    if _tts_ready_reuse_safe(st, w["port"]):
                        st["state"] = "ready"
                        st["error"] = None
                    else:
                        st["state"] = "error"
                        st["error"] = "TTS worker ready 身份与监听不一致"
                elif health and health.get("state") == "error":
                    st["state"] = "error"
                    st["error"] = health.get("error") or "TTS 加载失败"
                else:
                    proc = st.get("proc")
                    if proc is not None and proc.poll() is not None:
                        st["state"] = "error"
                        st["error"] = f"TTS worker {w['port']} 退出（code={proc.returncode}）"
                states.append(st["state"])
            if all(s == "ready" for s in states):
                _tts["state"] = "ready"
                _tts["error"] = None
                return True
            if any(s == "error" for s in states):
                bad = next(_tts_worker(w["port"]) for w in target_specs
                           if _tts_worker(w["port"])["state"] == "error")
                _tts["state"] = "error"
                _tts["error"] = bad.get("error") or "TTS 加载失败"
                if specs is None:
                    _tts_stop(reset_error=False)
                else:
                    _tts_stop(reset_error=False, specs=target_specs)
                return False
            time.sleep(2)
        _tts["state"] = "error"
        _tts["error"] = "TTS 加载超时"
        if specs is None:
            _tts_stop(reset_error=False)
        else:
            _tts_stop(reset_error=False, specs=target_specs)
        return False


def _tts_stop(timeout=60, reset_error=True, specs=None):
    """停止 TTS worker；未经进程与端口复核不得丢弃身份或报告 stopped。"""
    with _tts_lock:
        workers = _tts_all_worker_specs() if specs is None else [dict(w) for w in specs]
        procs = []
        adopted = []
        legacy_adopted = []
        proc_pids = set()
        adopted_pids = set()
        for w in workers:
            st = _tts_worker(w["port"])
            proc = st.get("proc")
            st["state"] = "stopping"
            if proc is not None:
                st["pid"] = st.get("pid") or getattr(proc, "pid", None)
                try:
                    if proc.poll() is None:
                        proc.terminate()
                        procs.append(proc)
                        proc_pids.add(int(proc.pid))
                except Exception as e:
                    logger.warning(f"TTS worker {w['port']} 终止失败: {e}")
            # proc 与 adopted 是独立所有权记录；同 PID 才由 proc 路径去重。
            for record in st.get("adopted") or []:
                pid = int(record["pid"])
                if pid in proc_pids or pid in adopted_pids:
                    continue
                adopted.append((w["port"], record))
                adopted_pids.add(pid)
            if (proc is None and not st.get("adopted")
                    and st.get("pid") is not None
                    and int(st["pid"]) not in proc_pids):
                legacy_adopted.append((w["port"], int(st["pid"])))
        for proc in procs:
            try:
                proc.wait(timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    logger.warning(f"TTS worker PID {proc.pid} SIGKILL 后仍未退出")
        for port, record in adopted:
            pid = int(record["pid"])
            starttime = record.get("starttime")
            if not starttime:
                logger.warning(
                    f"TTS worker {port} PID {pid} 缺少原始 starttime，禁止发信号")
                continue
            if _pid_exited(pid, starttime):
                continue
            if not safe_kill(pid, signal.SIGTERM,
                             expect_substr="tts_service.app",
                             expect_uid=os.getuid(), pidfd=record.get("pidfd")):
                logger.warning(f"TTS worker {port} PID {pid} 身份复核失败，未发信号")
                continue
            t0 = time.time()
            while (time.time() - t0 < timeout
                   and not _pid_exited(pid, starttime)):
                time.sleep(1)
            if not _pid_exited(pid, starttime):
                safe_kill(pid, signal.SIGKILL,
                          expect_substr="tts_service.app",
                          expect_uid=os.getuid(), pidfd=record.get("pidfd"))
        for port, pid in legacy_adopted:
            if _pid_exited(pid):
                continue
            if not safe_kill(pid, signal.SIGTERM,
                             expect_substr="tts_service.app",
                             expect_uid=os.getuid()):
                continue
            t0 = time.time()
            while time.time() - t0 < timeout and not _pid_exited(pid):
                time.sleep(1)
            if not _pid_exited(pid):
                safe_kill(pid, signal.SIGKILL,
                          expect_substr="tts_service.app",
                          expect_uid=os.getuid())
        for w in workers:
            try:
                pid = _pid_on_port_strict(w["port"])
            except Exception as e:
                logger.warning(f"TTS worker {w['port']} 端口复核失败: {e}")
                continue
            if pid:
                st = _tts_worker(w["port"])
                if _tts_port_pid_adopt_conflict(st, pid):
                    logger.warning(
                        f"TTS 端口 {w['port']} PID {pid} 已复用或身份未知，"
                        "禁止端口兜底发信号")
                    continue
                if not safe_kill(pid, signal.SIGTERM,
                                 expect_substr="tts_service.app",
                                 expect_uid=os.getuid()):
                    logger.warning(f"TTS 端口 {w['port']} PID {pid} 身份不符，未发信号")
                    continue
                t0 = time.time()
                while time.time() - t0 < timeout:
                    try:
                        if _pid_on_port_strict(w["port"]) is None:
                            break
                    except Exception:
                        pass
                    time.sleep(1)
                try:
                    pid = _pid_on_port_strict(w["port"])
                except Exception:
                    continue
                if pid:
                    if _tts_port_pid_adopt_conflict(st, pid):
                        logger.warning(
                            f"TTS 端口 {w['port']} PID {pid} 在 TERM 后已复用"
                            "或身份未知，禁止 SIGKILL")
                        continue
                    safe_kill(pid, signal.SIGKILL,
                              expect_substr="tts_service.app",
                              expect_uid=os.getuid())
        all_stopped = True
        for w in workers:
            st = _tts_worker(w["port"])
            if _tts_worker_release_confirmed(w["port"], st):
                _tts_close_adopted(st.get("adopted") or [])
                st["adopted"] = []
                st["proc"] = None
                st["pid"] = None
                st["state"] = "stopped"
                st["error"] = None
            else:
                st["state"] = "stopping"
                st["error"] = "TTS worker 停止未确认"
                all_stopped = False
        if specs is None:
            _tts["proc"] = (None if all_stopped or not TTS_WORKERS else
                            _tts_worker(TTS_WORKERS[0]["port"]).get("proc"))
            _tts["state"] = "stopped" if all_stopped else "stopping"
            if all_stopped:
                _tts["adopted_ports"] = []
            if reset_error and all_stopped:
                _tts["error"] = None
            elif not all_stopped:
                _tts["error"] = "TTS worker 停止未确认"
        else:
            if not all_stopped:
                _tts["state"] = "stopping"
                _tts["error"] = "TTS worker 停止未确认"
            else:
                remaining = [_tts_worker(w["port"]).get("state")
                             for w in TTS_WORKERS]
                if all(s == "stopped" for s in remaining):
                    _tts["state"] = "stopped"
                    _tts["proc"] = None
                    _tts["adopted_ports"] = []
                    if reset_error:
                        _tts["error"] = None
                elif any(s == "ready" for s in remaining):
                    _tts["state"] = "ready"
                    _tts["proc"] = next(
                        (_tts_worker(w["port"]).get("proc")
                         for w in TTS_WORKERS
                         if _tts_worker(w["port"]).get("state") == "ready"),
                        None)
                else:
                    _tts["state"] = "stopped"
                    _tts["proc"] = None
                if reset_error:
                    _tts["error"] = None


def _tts_config_busy():
    if (_tts.get("active", 0) > 0 or _tts.get("pending", 0) > 0
            or _tts.get("state") in ("loading", "stopping")):
        return True
    try:
        if _sched is not None:
            t = _sched.snapshot().get("targets", {}).get("tts", {})
            if t.get("active") or t.get("waiting"):
                return True
    except Exception:
        pass
    return False


def _apply_tts_worker_specs(specs, force=False):
    """应用新的 TTS GPU/worker 配置；重试时强制对实际进程与旧端口对账。"""
    if specs == TTS_WORKERS and not force:
        return False
    if _tts_config_busy():
        raise HTTPException(409, "TTS 正在加载/生成，请先释放 TTS 再修改 GPU 配置")
    if force and _tts_adopt() is False:
        raise HTTPException(409, "TTS worker 进程扫描未知，保留重试")
    workers = _tts_all_worker_specs()
    if (force or _tts.get("state") != "stopped" or any(
            _tts_worker(w["port"]).get("proc")
            or _tts_worker(w["port"]).get("pid")
            or _tts_worker(w["port"]).get("adopted")
            for w in workers)):
        _tts_stop()
        if not _tts_local_workers_stopped():
            raise HTTPException(409, "TTS worker 停止未确认，保留原 GPU 配置")
    TTS_WORKERS[:] = specs
    with _tts_lock:
        _tts["workers"] = {
            w["port"]: {"proc": None, "pid": None,
                        "state": "stopped", "error": None}
            for w in specs
        }
        _tts["proc"] = None
        _tts["state"] = "stopped"
        _tts["adopted_ports"] = []
        _tts["active"] = 0
        _tts["pending"] = 0
        _tts["error"] = None
    logger.info(f"TTS 配置更新: {TTS_WORKERS}")
    return True


def _tts_adopt():
    """接管全部匹配 worker（含旧端口）；pidfd、cmdline、UID、starttime 均需核验。"""
    discovered = _tts_scan_all_worker_pids()
    workers = list(TTS_WORKERS)
    known_ports = {int(w["port"]) for w in workers}
    extra_ports = []
    for port in sorted(discovered or {}):
        if port not in known_ports:
            workers.append({"port": port})
            known_ports.add(port)
            extra_ports.append(port)
    if discovered is not None:
        _tts["adopted_ports"] = extra_ports
    for w in workers:
        port = w["port"]
        health = _tts_json("/health", timeout=2, port=port)
        st = _tts_worker(port)
        records = st.setdefault("adopted", [])
        by_pid = {int(record["pid"]): record for record in records}
        unknown = False
        scanned = _tts_scan_worker_pids(port)
        st["adopt_scan_unknown"] = scanned is None
        if scanned is None:
            unknown = True
            candidates = []
        else:
            candidates = list(scanned)
            # 不可核验记录不能永久卡死：只在后续扫描已消失且 /proc 也不存在时自愈。
            for old_pid, record in list(by_pid.items()):
                if old_pid in candidates or record.get("starttime"):
                    continue
                try:
                    _proc_state_starttime(old_pid)
                except FileNotFoundError:
                    records[:] = [item for item in records
                                  if int(item.get("pid") or 0) != old_pid]
                    by_pid.pop(old_pid, None)
                    _tts_close_adopted([record])
                except (OSError, ValueError, TypeError, IndexError, AttributeError):
                    pass
        listener_pid = None
        try:
            listener_pid = _pid_on_port_strict(port)
        except Exception as e:
            if health:
                unknown = True
                st["error"] = f"TTS worker {port} PID 探测失败: {e}"
        if health and listener_pid is None:
            unknown = True
            st["error"] = st.get("error") or f"TTS worker {port} PID 未知"
        if listener_pid is not None and listener_pid not in candidates:
            candidates.append(listener_pid)
        for pid in candidates:
            if pid in by_pid:
                continue
            try:
                foreign_uid = os.stat(f"/proc/{int(pid)}").st_uid != os.getuid()
            except (FileNotFoundError, ProcessLookupError):
                # 让原有 track 再 fencing；进程消失不等同于已证明外 UID。
                foreign_uid = False
            except OSError:
                unknown = True
                continue
            if foreign_uid:
                # 外 UID 进程不属于本 BFF，跳过而非留下永久不可释放记录。
                unknown = True
                continue
            record = _tts_track_adopted_pid(pid, port)
            if record is None:
                unknown = True
                # 未核验身份也必须留下不可释放记录，不能被最终确认顺手清掉。
                record = {"pid": int(pid), "pidfd": None, "starttime": None}
            records.append(record)
            by_pid[pid] = record
        st["pid"] = records[0]["pid"] if records else None
        if health:
            if unknown or listener_pid not in by_pid:
                st["state"] = "error"
                st["error"] = st.get("error") or "TTS worker 身份未完整核验"
            elif health.get("ok"):
                st["state"] = "ready"
                st["error"] = None
            else:
                st["state"] = health.get("state", "error")
                st["error"] = health.get("error")
        elif unknown or records or st.get("proc") is not None:
            st["state"] = "error"
            st["error"] = "TTS worker 进程仍存在但未确认健康/监听"
        else:
            st["state"] = "stopped"
            st["error"] = None
    states = [_tts_worker(w["port"])["state"] for w in TTS_WORKERS]
    if all(s == "ready" for s in states):
        _tts["state"] = "ready"
        _tts["error"] = None
    elif any(s == "error" for s in states):
        _tts["state"] = "error"
        _tts["error"] = next((_tts_worker(w["port"]).get("error")
                              for w in TTS_WORKERS
                              if _tts_worker(w["port"])["state"] == "error"), None)
    elif any(s == "loading" for s in states):
        _tts["state"] = "loading"
    elif all(s == "stopped" for s in states):
        _tts["state"] = "stopped"
        _tts["error"] = None
    return discovered is not None


def _wav_duration_bytes(data):
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            return round(w.getnframes() / float(w.getframerate()), 2)
    except Exception:
        return 0.0


def _tts_save_result(variant, text, language, speaker, instruct, data, elapsed,
                     model="qwen3-tts", grp=None, voice=""):
    """把合成结果写入 TTS 专用语音库（不写 jobs、不进图库）。"""
    name = f"tts_{uuid.uuid4().hex}.wav"
    path = os.path.join(TTS_OUT_DIR, name)
    os.makedirs(TTS_OUT_DIR, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    jid = uuid.uuid4().hex
    conn = db()
    try:
        conn.execute(
            "INSERT INTO tts_audio(id,created,variant,text,language,speaker,instruct,"
            "file,duration,elapsed,size,status,model,grp,voice) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (jid, time.time(), variant, text, language or "", speaker or "",
             instruct or "", name, _wav_duration_bytes(data),
             round(elapsed, 1), len(data), "ok", model or "qwen3-tts",
             grp or None, voice or ""))
        conn.commit()
    finally:
        conn.close()
    return jid, name


def _tts_history_audio(filename):
    name = os.path.basename(filename or "")
    if not name or name != filename:
        return None
    path = os.path.join(TTS_OUT_DIR, name)
    return path if os.path.isfile(path) else None


_MULTIPART_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MULTIPART_ALLOWED_TYPES = {
    "audio/wav", "audio/x-wav", "audio/wave", "audio/mpeg", "audio/mp3",
    "audio/mp4", "audio/x-m4a", "audio/aac", "audio/flac", "audio/x-flac",
    "audio/ogg", "audio/opus", "audio/webm", "audio/amr", "audio/x-ms-wma",
    "application/octet-stream",
}


def _safe_multipart_filename(name):
    """只保留基础名与安全字符，阻止 CRLF/引号注入与路径穿越。"""
    base = os.path.basename((name or "").replace("\\", "/"))
    base = base.replace("\r", "").replace("\n", "").replace('"', "")
    base = _MULTIPART_FILENAME_RE.sub("_", base).strip("._")
    return (base or "file")[:120]


def _safe_multipart_ctype(ctype):
    c = (ctype or "").split(";")[0].strip().lower()
    return c if c in _MULTIPART_ALLOWED_TYPES else "application/octet-stream"


def _multipart_encode(fields, files):
    """构造 multipart/form-data，避免给 BFF 增加新依赖。"""
    boundary = "----imagehub" + uuid.uuid4().hex
    out = []
    for key, value in fields.items():
        out.append((f"--{boundary}\r\nContent-Disposition: form-data; "
                    f"name=\"{key}\"\r\n\r\n{value}\r\n").encode())
    for key, (filename, data, ctype) in files.items():
        out.append((f"--{boundary}\r\nContent-Disposition: form-data; "
                    f"name=\"{key}\"; filename=\"{_safe_multipart_filename(filename)}\"\r\n"
                    f"Content-Type: {_safe_multipart_ctype(ctype)}\r\n\r\n").encode())
        out.append(data + b"\r\n")
    out.append(f"--{boundary}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={boundary}"


# ==================== GPU 资源仲裁（图像 ↔ TTS 互斥） ====================
def _arbiter_acquire(timeout: float = 600):
    """FIFO 票号：所有后端切换按到达顺序串行，避免图像/TTS 同时抢显存。"""
    ev = threading.Event()
    with _arbiter_lock:
        _arbiter_q.append(ev)
        if _arbiter_q[0] is ev:
            ev.set()
    if ev.wait(timeout):
        return True
    with _arbiter_lock:
        if ev in _arbiter_q:
            was_head = _arbiter_q[0] is ev
            _arbiter_q.remove(ev)
            if was_head and _arbiter_q:
                _arbiter_q[0].set()
    return False


def _arbiter_release():
    with _arbiter_lock:
        if _arbiter_q:
            _arbiter_q.popleft()
        if _arbiter_q:
            _arbiter_q[0].set()


def _image_busy():
    """图像侧是否有正在运行或即将运行的请求（不含“已加载但空闲”）。"""
    with _cond:
        if (_state.get("active", 0) or _state.get("switching")
                or _state.get("image_pending", 0)):
            return True
    with _lock:
        running_job = any(j.get("status") == "running" for j in _jobs.values())
    with _dq["lock"]:
        dq = bool(_dq.get("running") or _dq.get("queue"))
    return bool(running_job or dq or _comfy_lock.locked())


def _wait_image_idle(timeout):
    deadline = time.time() + timeout
    while _image_busy():
        left = deadline - time.time()
        if left <= 0:
            return False
        with _cond:
            _cond.wait(min(left, 2))
    return True


def _tts_all_ready(specs=None):
    workers = list(TTS_WORKERS) if specs is None else list(specs)
    if not workers:
        return False
    for w in workers:
        h = _tts_json("/health", timeout=2, port=w["port"])
        if not (h and h.get("state") == "ready"):
            return False
        if not _tts_ready_reuse_safe(_tts_worker(w["port"]), w["port"]):
            return False
    return True


def _tts_pick_worker(lane=None, ports=None):
    """选一个 TTS worker：lane 指定优先，否则轮询。"""
    ports = [w["port"] for w in TTS_WORKERS] if ports is None else list(ports)
    try:
        lane = int(lane) if lane is not None else None
    except (TypeError, ValueError):
        lane = None
    if lane is not None and 0 <= lane < len(ports):
        return ports[lane]
    with _tts_rr_lock:
        port = ports[_tts_rr["i"] % len(ports)]
        _tts_rr["i"] += 1
    return port


def _tts_lora_meta(adapter_id):
    """读取 Qwen3-TTS LoRA adapter 元数据；拒绝路径穿越。"""
    aid = (adapter_id or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", aid):
        raise HTTPException(400, "adapter_id 非法")
    root = TTS_LORA_DIR
    d = os.path.realpath(os.path.join(root, aid))
    if not d.startswith(root + os.sep) or not os.path.isdir(d):
        raise HTTPException(404, f"adapter 不存在: {aid}")
    for name in ("adapter_model.safetensors", "adapter_config.json",
                 "speaker_embedding.safetensors"):
        if not os.path.isfile(os.path.join(d, name)):
            raise HTTPException(400, f"adapter 缺少 {name}")
    try:
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        raise HTTPException(500, f"adapter 元数据损坏: {aid}")
    if (meta.get("base") or "") != "qwen3-tts":
        raise HTTPException(400, "adapter 不是 Qwen3-TTS")
    speaker = str(meta.get("speaker") or "speaker")[:64]
    try:
        speaker_id = int(meta.get("speaker_id", 3000))
        scale = float(meta.get("lora_scale", 0.3))
    except (TypeError, ValueError):
        raise HTTPException(500, f"adapter 元数据无效: {aid}")
    wrap = meta.get("wrap") if meta.get("wrap") in ("talker", "model") else "talker"
    return {"adapter_id": aid, "dir": d, "speaker": speaker,
            "speaker_id": speaker_id, "scale": max(0.05, min(1.0, scale)),
            "wrap": wrap}


def _tts_begin_request(timeout=600, group=None):
    """TTS 请求入口：确保 TTS 已加载；必要时等图像任务结束并停掉图像后端。

    等图像空闲时**不持有仲裁票**，否则多模型对比的下一张图会拿不到票而死锁。
    group 不为空时只启动/校验该 placement 组的 worker（绑组卡/模型）。
    """
    if not _settings.get("tts_enabled", True):
        raise HTTPException(403, "TTS 已禁用（设置页「启用模型」可开启）")
    if group is not None:
        return _tts_group_begin_request(timeout, group)
    deadline = time.time() + timeout
    while True:
        left = deadline - time.time()
        if left <= 0 or not _wait_asr_idle(left):
            _tts["state"] = "error"
            _tts["error"] = "等待 ASR 任务结束超时"
            return False
        left = deadline - time.time()
        if left <= 0 or not _wait_image_idle(left):
            _tts["state"] = "error"
            _tts["error"] = "等待图像任务结束超时"
            return False
        left = deadline - time.time()
        if left <= 0 or not _arbiter_acquire(left):
            _tts["state"] = "error"
            _tts["error"] = "等待 TTS 切换排队超时"
            return False
        try:
            if _tts_all_ready():
                with _cond:
                    _tts["state"] = "ready"
                    _tts["active"] += 1
                return True
            if _image_busy():
                continue
            for k in SERVICES:
                try:
                    stop_service(k)
                except Exception:
                    pass
            try:
                _stop_comfy()
            except Exception:
                pass
            with _cond:
                _state["loaded"] = None
                _state["comfy_loaded"] = None
            _save_state(None)
            if not _tts_start(timeout=300):
                return False
            with _cond:
                _tts["active"] += 1
            return True
        finally:
            _arbiter_release()


def _tts_end_request(group=None):
    with _cond:
        _tts["active"] = max(0, _tts["active"] - 1)
        _cond.notify_all()
    if group is not None:
        ready_entry = None
        with _TTS_LEASE_CV:
            cur = _tts_group_lookup_locked(group.get("id"),
                                           group.get("epoch"))
            if cur is not None:
                cur["active"] = max(0, int(cur.get("active") or 0) - 1)
                if (cur.get("stopping") and not cur.get("users")
                        and not cur.get("active") and not cur.get("pending")):
                    ready_entry = cur
                _TTS_LEASE_CV.notify_all()
        if ready_entry is not None:
            _tts_group_start_release_retry(ready_entry)


def _tts_group_begin_request(timeout, entry):
    """仅确保 placement 组对应的 worker/模型就绪并登记 active。"""
    lid = entry.get("id")
    ep = int(entry.get("epoch") or 0)
    specs = list(entry.get("worker_specs") or [])
    if not specs:
        _tts["state"] = "error"
        _tts["error"] = "TTS 组缺少本地 worker 绑定"
        return False
    deadline = time.time() + timeout
    while True:
        with _TTS_LEASE_CV:
            cur = _TTS_GROUPS.get(lid)
            if (cur is None or int(cur.get("epoch") or 0) != ep
                    or not cur.get("accepting", True) or cur.get("stopping")):
                _tts["state"] = "error"
                _tts["error"] = "TTS 组已停止新放置"
                return False
        left = deadline - time.time()
        if left <= 0 or not _wait_asr_idle(left):
            _tts["state"] = "error"
            _tts["error"] = "等待 ASR 任务结束超时"
            return False
        left = deadline - time.time()
        if left <= 0 or not _wait_image_idle(left):
            _tts["state"] = "error"
            _tts["error"] = "等待图像任务结束超时"
            return False
        left = deadline - time.time()
        if left <= 0 or not _arbiter_acquire(left):
            _tts["state"] = "error"
            _tts["error"] = "等待 TTS 切换排队超时"
            return False
        try:
            if _tts_all_ready(specs):
                with _TTS_LEASE_CV:
                    cur = _TTS_GROUPS.get(lid)
                    if (cur is None or int(cur.get("epoch") or 0) != ep
                            or not cur.get("accepting", True)
                            or cur.get("stopping")):
                        _tts["state"] = "error"
                        _tts["error"] = "TTS 组已停止新放置"
                        return False
                    cur["pending"] = max(0, int(cur.get("pending") or 0) - 1)
                    waiting = cur.get("waiting_since") or {}
                    if waiting:
                        oldest_key = min(waiting, key=waiting.get)
                        waiting.pop(oldest_key, None)
                    cur["active"] = int(cur.get("active") or 0) + 1
                with _cond:
                    _tts["state"] = "ready"
                    _tts["active"] += 1
                return True
            if _image_busy():
                continue
            for k in SERVICES:
                try:
                    stop_service(k)
                except Exception:
                    pass
            try:
                _stop_comfy()
            except Exception:
                pass
            with _cond:
                _state["loaded"] = None
                _state["comfy_loaded"] = None
            _save_state(None)
            if not _tts_start(timeout=300, specs=specs):
                return False
            with _TTS_LEASE_CV:
                cur = _TTS_GROUPS.get(lid)
                if (cur is None or int(cur.get("epoch") or 0) != ep
                        or not cur.get("accepting", True)
                        or cur.get("stopping")):
                    _tts["state"] = "error"
                    _tts["error"] = "TTS 组已停止新放置"
                    return False
                cur["pending"] = max(0, int(cur.get("pending") or 0) - 1)
                waiting = cur.get("waiting_since") or {}
                if waiting:
                    oldest_key = min(waiting, key=waiting.get)
                    waiting.pop(oldest_key, None)
                cur["active"] = int(cur.get("active") or 0) + 1
            with _cond:
                _tts["active"] += 1
            return True
        finally:
            _arbiter_release()


def _gateway_idle(timeout=10):
    """tts_multi 网关是否没有在途任务。

    - 队列不可达 → 空闲（此时卸载同样无法送达，不会造成破坏；避免图像被依赖故障拖垮）
    - active=0 → 空闲
    - 队列已确认 active>0 但健康接口异常 → 忙（fail-closed，无法确认是否真在生成）
    - 有「新鲜」的 loading（worker 启动中，<600s）→ 忙
    - 有存活 worker 且 active>0 → 真的在生成 → 忙
    - active>0 但 worker 全未加载且无 loading → 只是「等图像」的排队，视为空闲
    """
    gw = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
    key = os.environ.get("TTS_GATEWAY_KEY", "")
    # ① 队列探测：仅「连接被拒/重置/DNS 失败」按空闲（依赖服务未运行或重启中，
    # 此时卸载同样送不达）；超时、HTTP 错误、解析失败属不可判定，按忙处理。
    try:
        rq = urllib.request.Request(f"{gw}/api/queue", headers={"X-Api-Key": key})
        with urllib.request.urlopen(rq, timeout=timeout) as r:
            d = json.loads(r.read())
    except Exception as e:
        reason = getattr(e, "reason", e)
        if isinstance(reason, (ConnectionRefusedError, ConnectionResetError,
                               socket.gaierror)):
            logger.warning(f"网关队列连接失败（服务未运行/重启中），按空闲处理: {e}")
            return True
        logger.warning(f"网关队列探测异常（超时/HTTP/解析），按忙处理: {e}")
        return False
    active = sum(int(t.get("active") or 0)
                 for t in d.get("targets", {}).values())
    if active == 0:
        return True
    # ② 健康探测：queue 已确认有 active，这里失败无法判断，按忙处理
    try:
        rq2 = urllib.request.Request(f"{gw}/health")
        with urllib.request.urlopen(rq2, timeout=timeout) as r:
            h = json.loads(r.read())
    except Exception as e:
        logger.warning(f"网关健康检查失败（active={active}），按忙处理: {e}")
        return False
    # 只把「新鲜」的加载算作忙；兼容两种格式（dict 带 age_s / 旧整数）
    loads = h.get("loading") or {}
    fresh = False
    if loads:
        for v in loads.values():
            age = float(v.get("age_s") or 0) if isinstance(v, dict) else 0.0
            if age < 600:
                fresh = True
                break
    elif int(h.get("loading_total") or 0) > 0:
        fresh = True                       # 旧格式仅有总数：保守按忙
    if fresh:
        return False
    # 关键：只看“当前驻留模型(hot)”上的 active。
    # 网关可能已 admit 了另一个模型、但它在等图像（active>0 属于非 hot），
    # 这时不能拿总 worker 数当忙，否则和网关的 busy 判断互相等待直到超时。
    hot = d.get("hot")
    tg = d.get("targets") or {}
    if hot:
        try:
            return int((tg.get(hot) or {}).get("active") or 0) == 0
        except (TypeError, ValueError):
            return False
    workers = int(sum((h.get("workers") or {}).values()))
    return workers == 0                    # 无 hot：全在等图像则空闲


def _gateway_unload_all():
    """图像互斥：让 tts_multi 网关卸载全部模型（在其任务跑完后调用）。

    每个图像/视频请求都会调用本函数；网关明确空闲（无驻留、无存活 worker、
    无加载）时直接跳过，避免日志里“不停的卸载”。状态查不到时仍按原逻辑卸载。
    """
    gw = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
    key = os.environ.get("TTS_GATEWAY_KEY", "")
    try:
        with urllib.request.urlopen(f"{gw}/health", timeout=5) as r:
            h = json.loads(r.read().decode("utf-8"))
        # fail-closed：只有 payload 完整且明确空闲才跳过；字段缺失、类型不对、
        # 值解析失败一律按“不确定”处理，继续走卸载。
        if not isinstance(h, dict) or h.get("ok") is not True:
            raise ValueError("health 不完整")
        for k in ("resident", "workers", "loading_total"):
            if k not in h:
                raise ValueError(f"health 缺字段 {k}")
        workers = h.get("workers")
        if not isinstance(workers, dict) or not workers:
            raise ValueError("workers 不完整")
        counts = [int(v) for v in workers.values()]
        if (not h.get("resident")
                and int(h.get("loading_total") or 0) == 0
                and all(c == 0 for c in counts)):
            return
    except Exception:
        pass
    try:
        rq = urllib.request.Request(f"{gw}/api/unload", data=b"{}", method="POST",
                                    headers={"Content-Type": "application/json",
                                             "X-Api-Key": key})
        with urllib.request.urlopen(rq, timeout=30) as r:
            r.read()
    except Exception as e:
        logger.warning(f"网关模型卸载失败（忽略继续图像加载）: {e}")


def _gateway_drain(seconds=5):
    """图像优先：通知网关让等待中的 TTS 请求让位，避免与 _gateway_idle 环等待。
    只做几秒兜底——图像在途时 BFF 的 busy 一直是 True，网关靠它判断即可。"""
    gw = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
    key = os.environ.get("TTS_GATEWAY_KEY", "")
    try:
        rq = urllib.request.Request(
            f"{gw}/api/drain", data=json.dumps({"seconds": seconds}).encode(),
            method="POST",
            headers={"Content-Type": "application/json", "X-Api-Key": key})
        with urllib.request.urlopen(rq, timeout=10) as r:
            r.read()
    except Exception as e:
        logger.warning(f"网关 drain 通知失败（忽略）: {e}")


def _tts_release_for_image(timeout=900):
    """图像请求入口：等 TTS 生成结束，停掉整个 TTS 服务，再让图像加载。"""
    if not _arbiter_acquire(timeout):
        raise RuntimeError("等待图像任务排队超时")
    try:
        if not _wait_asr_idle(timeout):
            raise RuntimeError("等待 ASR 任务结束超时")
        _asr_gateway_unload()
        deadline = time.time() + timeout
        while True:
            with _cond:
                active = _tts["active"]
                state = _tts["state"]
            if active > 0:
                left = deadline - time.time()
                if left <= 0:
                    raise RuntimeError("等待 TTS 生成结束超时")
                with _cond:
                    _cond.wait(min(left, 2))
                continue
            if state != "stopped" or any(
                    _tts_json("/health", timeout=2, port=w["port"])
                    for w in TTS_WORKERS):
                _tts_stop()
            # 互斥：先通知网关让位（等待中的 TTS 保持等待），再等真正的在途生成结束并全卸。
            # drain 窗口只留 5s 兜底：图像请求从进门起 BFF 就报 busy（仲裁队列非空），
            # 网关靠 busy 就能挡住 TTS，不需要长窗口白等；若网关还有真实在途生成，
            # 等它跑完（上限 60s），超时则放弃本次图像请求，绝不在 TTS 生成中强卸。
            _gateway_drain(5)
            # 与排队超时共用同一个设置，避免视频等 TTS 只有 60s
            gw_deadline = time.time() + _queue_timeout()
            while not _gateway_idle():
                if time.time() > gw_deadline:
                    raise RuntimeError("等待 TTS 在途生成结束超时")
                time.sleep(2)
            _gateway_unload_all()
            with _cond:
                _state["image_pending"] = _state.get("image_pending", 0) + 1
            return
    finally:
        _arbiter_release()


def _image_done():
    with _cond:
        _state["image_pending"] = max(0, _state.get("image_pending", 0) - 1)
        _cond.notify_all()


@contextlib.contextmanager
def _image_session():
    _asr_release_for_image()
    _tts_release_for_image()
    try:
        yield
    finally:
        _image_done()


def _pid_matches(pid, svc_key):
    """pid 可能被系统复用；只对命令匹配的进程发进程组信号。"""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().decode(errors="ignore").replace("\x00", " ")
    except OSError:
        return False
    svc = SERVICES.get(svc_key) or {}
    needle = svc.get("app") or os.path.basename(
        (svc.get("cmd") or [""])[0])
    return bool(needle and needle in cmd)


def stop_service(svc_key):
    """停止服务：Docker 容器按容器名停止，原生进程按进程组/端口兜底。"""
    import signal
    _img_svc_stop_bump(svc_key)       # 先记停服代次，避免并发 bind 把已停服务标 resident
    svc = SERVICES.get(svc_key) or {}
    container = svc.get("container")
    if container:
        try:
            import subprocess
            subprocess.run(["/usr/bin/docker", "stop", "-t", "10", container],
                           capture_output=True, text=True, timeout=40)
        except Exception:
            logger.warning("docker stop %s 失败", container, exc_info=True)
    pid = _read_pid(svc_key)
    if pid and _pid_matches(pid, svc_key):
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except Exception:
            try:
                os.kill(pid, signal.SIGTERM)
            except Exception:
                pass
        t0 = time.time()
        while time.time() - t0 < 20:
            if not svc_alive(svc_key):
                break
            time.sleep(1)
        if svc_alive(svc_key):
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except Exception:
                pass
            time.sleep(3)
    # 兜底：端口仍在监听说明是旧进程（非本进程启动），按端口找 PID 杀掉
    if svc_alive(svc_key):
        port = SERVICES[svc_key]["port"]
        pid2 = _pid_on_port(port)
        if pid2:
            try:
                os.kill(pid2, signal.SIGTERM)
                time.sleep(5)
                if svc_alive(svc_key):
                    os.kill(pid2, signal.SIGKILL)
            except Exception:
                pass
    try:
        os.remove(_pidfile(svc_key))
    except Exception:
        pass
    _svc_health_set(svc_key, False)
    _SERVICE_GPUS.pop(svc_key, None)
    _img_group_release_svc(svc_key)   # 服务已停：绑定在它上面的组租约整组释放（Task8）


def _service_pid_identity(pid, allow_zombie=False):
    try:
        pid = int(pid)
        state, starttime = _proc_state_starttime(pid)
        if state == "Z" and not allow_zombie:
            return None
        started_at = _proc_start_epoch(pid, starttime)
        if started_at is None:
            return None
        return {"pid": pid, "starttime": str(starttime),
                "started_at": started_at}
    except (OSError, ValueError, TypeError, IndexError, AttributeError):
        return None


def _service_listener_identity(svc_key):
    try:
        pid = _pid_on_port_strict(SERVICES[svc_key]["port"])
        return _service_pid_identity(pid) if pid is not None else None
    except Exception:
        return None


def _service_process_started_at(svc_key):
    """仅凭健康端口不能复用 pending；pidfile、命令身份和启动时间缺一不可。"""
    try:
        pid = _read_pid(svc_key)
        if not pid or not _pid_matches(pid, svc_key):
            return None
        identity = _service_pid_identity(pid)
        return identity.get("started_at") if identity else None
    except (OSError, ValueError, TypeError, IndexError, AttributeError):
        return None


def _docker_container_identity(svc_key):
    """返回容器代次及端口身份；无法证明运行/映射关系时失败关闭。"""
    svc = SERVICES.get(svc_key) or {}
    container = svc.get("container")
    container_port = svc.get("container_port")
    if not container or not container_port:
        return None
    try:
        import datetime
        result = subprocess.run(
            ["/usr/bin/docker", "inspect", "--format",
             "{{.Id}} {{.State.StartedAt}} {{.State.Running}} "
             "{{.State.Pid}} {{.NetworkSettings.IPAddress}}", container],
            capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            return None
        parts = (result.stdout or "").strip().split()
        if len(parts) != 5:
            return None
        cid, raw_started, running, raw_pid, ip = parts
        if running.lower() != "true" or int(raw_pid) <= 0 or not ip:
            return None
        started_at = datetime.datetime.fromisoformat(
            raw_started.replace("Z", "+00:00")).timestamp()
        mapped = subprocess.run(
            ["/usr/bin/docker", "port", container, f"{container_port}/tcp"],
            capture_output=True, text=True, timeout=10)
        if mapped.returncode != 0:
            return None
        port_ok = False
        for line in (mapped.stdout or "").splitlines():
            host, sep, raw_port = line.strip().rpartition(":")
            if (sep and host.strip("[]") in ("127.0.0.1", "::1")
                    and int(raw_port) == int(svc["port"])):
                port_ok = True
        if not port_ok:
            return None
        return {"id": cid, "started_at": started_at, "pid": int(raw_pid),
                "ip": ip, "container_port": int(container_port)}
    except (OSError, ValueError, TypeError, IndexError, AttributeError):
        return None


def _docker_listener_matches(svc_key, listener, popen_wall):
    container = _docker_container_identity(svc_key)
    if not container or popen_wall is None:
        return False
    try:
        if float(container["started_at"]) < float(popen_wall):
            return False
        if int(listener["pid"]) == int(container["pid"]):
            return True
        argv = _read_proc_argv(listener["pid"])
        if not argv or os.path.basename(argv[0]) != "docker-proxy":
            return False

        def flag(name):
            return argv[argv.index(name) + 1] if name in argv else None

        return (flag("-host-ip") in ("127.0.0.1", "::1")
                and int(flag("-host-port")) == int(SERVICES[svc_key]["port"])
                and flag("-container-ip") == container["ip"]
                and int(flag("-container-port")) == int(container["container_port"]))
    except (OSError, ValueError, TypeError, IndexError, AttributeError):
        return False


def start_service(svc_key, timeout=600):
    """启动直连服务并等待 /health 就绪"""
    svc = SERVICES[svc_key]
    if svc.get("pending") or not (svc.get("app") or svc.get("cmd")):
        raise RuntimeError(f"服务 {svc_key} 尚未接入")
    start_domain = _cluster_cfg_service_domain(svc_key)
    with _CLUSTER_CFG_LOCK:
        start_epoch = str(_CLUSTER_CFG.get("epoch") or "")
        start_revision = (_CLUSTER_CFG.get("pending_revisions") or {}).get(
            start_domain)
        start_applied_at = (_CLUSTER_CFG.get("pending_applied_at") or {}).get(
            start_domain)
        start_pending = bool(start_domain and (
            start_domain in (_CLUSTER_CFG.get("pending_restart") or [])
            or start_revision is not None))

    def _process_satisfies_pending():
        if not start_pending:
            return True
        if start_revision is None:
            return False
        try:
            applied_at = float(start_applied_at)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(applied_at) or applied_at <= 0:
            return False
        started_at = _service_process_started_at(svc_key)
        return started_at is not None and started_at >= applied_at

    if svc_alive(svc_key):
        verified = True
        if str(svc_key).startswith("k6"):
            # 只复用能同时通过回环与令牌 HMAC 校验的实例
            verified = (_k6_loopback_ok(svc["port"])
                        and _k6_proc_ok(svc_key, svc["port"])
                        and _k6_health_ok(svc["port"]))
            if not verified:
                logger.warning("k6 实例无法验证来源/令牌，停止后重启")
        if verified and _img_placement_current() is not None:
            with _SERVICE_GPUS_LOCK:
                recorded = _SERVICE_GPUS.get(svc_key)
            if recorded is None:
                _img_record_service_gpus(svc_key, env=None)
                with _SERVICE_GPUS_LOCK:
                    recorded = _SERVICE_GPUS.get(svc_key)
            if _img_ctx_needs_restart(svc_key):
                verified = False   # 运行实例实际卡与 placement 组卡不一致：停止后按组卡重启
        if verified and _process_satisfies_pending():
            _svc_health_set(svc_key, True)
            _img_record_service_gpus(svc_key, env=None)
            _cluster_cfg_mark_ready(start_domain, start_epoch, start_revision,
                                    svc_key=svc_key)
            return True
        if verified:
            logger.warning("%s 进程早于配置应用时间或身份未知，停止后重启", svc_key)
        stop_service(svc_key)
        if svc_alive(svc_key):
            raise RuntimeError(f"{svc_key} 旧实例仍在监听，无法安全停止")
    env = os.environ.copy()
    env.update({k: str(v) for k, v in svc.get("env", {}).items()})
    # 身份签名密钥只留在 BFF，不能传给模型子进程（也防止 svc env 重新带入）
    env.pop("IMAGEHUB_IDENTITY_KEY", None)
    _img_gpus = (_settings.get("img_models", {}).get(svc_key) or {}).get("gpus")
    if svc_key in ("k6", "k6b", "k6c", "k6d"):
        # k6 多实例：按 k6 的 gpus 顺序绑定到各实例（每卡一个进程）
        k6g = ((_settings.get("img_models") or {}).get("k6") or {}).get("gpus") or []
        idx = {"k6": 0, "k6b": 1, "k6c": 2, "k6d": 3}[svc_key]
        _img_gpus = [int(k6g[idx])] if idx < len(k6g) else []
    if svc_key == "h3v2" and not _img_gpus:
        # 第二 Tela 实例沿用 h3v 的选卡（第二个 GPU）
        _img_gpus = ((_settings.get("img_models") or {}).get("h3v") or {}).get("gpus") or []
    if _img_ctx_overrides_gpus(svc_key):
        # placement（Task8）：非实例池服务按组卡精确启动，真实服务用卡=组卡；
        # 实例池实例由组卡选槽，仍按配置派生各实例的卡
        _img_gpus = list(_img_placement_current()["gpus"])
    if svc_key in ("h3t", "h3v", "h3v2"):
        # Tela 容器按单卡运行，GPU 由设置页决定；h3v2 用另一张 0/1 卡
        if svc_key == "h3v2":
            if _img_gpus and len(_img_gpus) >= 2:
                env["TELA_GPU"] = str(_img_gpus[1])
            elif _img_gpus:
                env["TELA_GPU"] = "0" if int(_img_gpus[0]) == 1 else "1"
            else:
                env["TELA_GPU"] = "0"
        elif _img_gpus:
            env["TELA_GPU"] = str(_img_gpus[0])
        else:
            env["TELA_GPU"] = "1" if svc_key in ("h3t", "h3v") else "0"
    if svc_key == "h3ray":
        # Raylight 容器用 RAYLIGHT_GPUS 选卡；必须两张，容器内编号仍是 0,1
        if _img_gpus and len(_img_gpus) >= 2:
            env["RAYLIGHT_GPUS"] = ",".join(str(g) for g in _img_gpus[:2])
        else:
            env["RAYLIGHT_GPUS"] = "0,1"
    if _img_gpus:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in _img_gpus)
        if len(_img_gpus) < 2:
            # 只给 1 张卡时必须关掉分卡模式，否则服务里写死的 cuda:1 会越界
            if svc_key == "zimage":
                env["ZIMAGE_BALANCED"] = "0"
            elif svc_key == "qwen":
                env["QIMAGE_SPLIT"] = "0"
            elif svc_key == "moss":
                env["MOSS_SPLIT"] = "0"
            elif svc_key == "edit" and env.get("EDIT_MODE") == "split":
                env["EDIT_MODE"] = "offload"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    log = open(f"/var/log/imagehub_{svc_key}.log", "ab", buffering=0)
    if svc.get("cmd"):
        cmd = list(svc["cmd"])
    else:
        # 所有直连服务只给本机 BFF 用，统一绑回环（跨机经 Agent 单端口）
        _host = "127.0.0.1"
        cmd = [PY_BIN, "-m", "uvicorn", svc["app"], "--host", _host,
               "--port", str(svc["port"])]
    if svc_key == "h3" and "--backend" in cmd and _img_gpus:
        # sd.cpp 后端分配跟随设置：单卡全部 CUDA0，双卡 DiT=CUDA0 / LLM+VAE=CUDA1
        spec = ("diffusion=CUDA0,llm=CUDA0,vae=CUDA0" if len(_img_gpus) < 2
                else "diffusion=CUDA0,llm=CUDA1,vae=CUDA1")
        cmd[cmd.index("--backend") + 1] = spec
    if svc_key == "h3":
        # 与 ComfyUI 共用 5568：等它真正释放端口再启动，避免 bind 失败（退出码 0）
        import socket
        t_wait = time.time()
        while time.time() - t_wait < 60:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if s.connect_ex(("127.0.0.1", svc["port"])) != 0:
                    break                     # 端口空闲
            time.sleep(1)
        # 等上一个服务真正释放显存（sd.cpp 需要 ~16.5G VRAM，不足会静默退出 0）
        def _gpu_free(idx):
            try:
                out = subprocess.run(
                    ["nvidia-smi", "-i", str(idx), "--query-gpu=memory.free",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5).stdout.strip()
                return int(out)
            except Exception:
                return None
        gpu_idx = (_img_gpus or [0])[0]
        t_wait = time.time()
        while time.time() - t_wait < 90:
            free = _gpu_free(gpu_idx)
            if free is not None and free >= 18500:
                break
            time.sleep(2)
    logger.info(f"启动服务 {svc_key}: {' '.join(cmd)} (cwd={svc['cwd']})")
    previous_listener = (_service_listener_identity(svc_key)
                         if svc.get("container") or svc_key == "h3" else None)
    popen_wall = time.time() if svc.get("container") else None
    p = subprocess.Popen(cmd, cwd=svc["cwd"], env=env, stdout=log, stderr=log,
                         start_new_session=True)
    popen_identity = _service_pid_identity(p.pid, allow_zombie=True)
    popen_relation = _proc_relation(p.pid) if svc_key == "h3" else None
    with open(_pidfile(svc_key), "w") as f:
        f.write(str(p.pid))

    def _listener_matches_popen(allow_descendant=False):
        current = _service_listener_identity(svc_key)
        if current is None or popen_identity is None:
            return False
        try:
            if float(current["started_at"]) < float(popen_identity["started_at"]):
                return False
        except (KeyError, TypeError, ValueError):
            return False
        same_popen = (
            current["pid"] == int(p.pid)
            and current["starttime"] == popen_identity["starttime"])
        if not allow_descendant:
            # 普通服务：健康必须来自本次仍在运行的 Popen 本身。
            try:
                return same_popen and p.poll() is None
            except (TypeError, ValueError, AttributeError):
                return False
        if same_popen:
            return p.poll() is None
        if current["pid"] == int(p.pid):
            # 父进程已退出后，同 PID 不同刻度是不可接受的 PID 复用。
            return False
        if previous_listener and (
                current["pid"] == previous_listener["pid"]
                and current["starttime"] == previous_listener["starttime"]):
            return False
        if svc.get("container"):
            return _docker_listener_matches(svc_key, current, popen_wall)
        if svc_key != "h3":
            return False
        try:
            relation = _proc_relation(current["pid"])
            if (not popen_relation
                    or int(popen_relation["pgid"]) != int(p.pid)
                    or int(popen_relation["sid"]) != int(p.pid)
                    or int(relation["pgid"]) != int(p.pid)
                    or int(relation["sid"]) != int(p.pid)):
                return False
            # 父进程存活时必须是直接子代；退出后允许被重新收养，但 PGID/SID 不变。
            if int(relation["ppid"]) != int(p.pid) and p.poll() is None:
                return False
            return _pid_matches(current["pid"], svc_key)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return False

    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(3)
        if svc_alive(svc_key) and _listener_matches_popen(
                allow_descendant=bool(svc.get("container"))):
            _k6_verify_or_stop(svc_key, svc["port"])
            _svc_health_set(svc_key, True)
            _img_record_service_gpus(svc_key, env=env)
            _cluster_cfg_mark_ready(start_domain, start_epoch, start_revision,
                                    svc_key=svc_key)
            logger.info(f"服务 {svc_key} 就绪（{time.time()-t0:.0f}s）")
            return True
        if p.poll() is not None:
            # 有些服务（sd.cpp）加载后会 fork/退出父进程，端口随后才就绪；
            # 只有正常退出（0）才给子进程宽限，异常退出直接失败。
            if p.returncode == 0:
                for _ in range(6):
                    time.sleep(2)
                    if svc_alive(svc_key) and _listener_matches_popen(
                            allow_descendant=True):
                        _k6_verify_or_stop(svc_key, svc["port"])
                        _svc_health_set(svc_key, True)
                        _img_record_service_gpus(svc_key, env=env)
                        _cluster_cfg_mark_ready(
                            start_domain, start_epoch, start_revision,
                            svc_key=svc_key)
                        logger.info(f"服务 {svc_key} 就绪（父进程已退出，端口可用）")
                        return True
            _svc_health_set(svc_key, False)
            try:
                os.remove(_pidfile(svc_key))
            except OSError:
                pass
            raise RuntimeError(f"服务 {svc_key} 启动失败，退出码 {p.returncode}，"
                               f"详见 /var/log/imagehub_{svc_key}.log")
    _svc_health_set(svc_key, False)
    raise RuntimeError(f"服务 {svc_key} 启动超时")


VLLM_METRICS = os.environ.get("VLLM_METRICS", "http://127.0.0.1:5563/metrics")


def _vllm_running():
    """当前 vLLM 正在执行的请求数；查不到返回 0（不阻塞）"""
    try:
        with urllib.request.urlopen(VLLM_METRICS, timeout=3) as r:
            for line in r.read().decode(errors="ignore").splitlines():
                if line.startswith("vllm:num_requests_running"):
                    return float(line.rsplit(" ", 1)[-1])
    except Exception:
        pass
    return 0.0


def _wait_vllm_idle(max_wait=25):
    """等 3.6 空闲（连续 3 次采样为 0）再动 GPU2/3，避免整机冻结。
    超时返回 False，由调用方快速失败，绝不硬闯。"""
    t0 = time.time()
    calm = 0
    while time.time() - t0 < max_wait:
        if _vllm_running() <= 0:
            calm += 1
            if calm >= 3:
                return True
        else:
            calm = 0
            logger.info(f"等待 3.6 空闲（running={_vllm_running():.0f}）")
        time.sleep(2)
    logger.warning(f"等待 3.6 空闲超时（{max_wait}s），放弃本次切换")
    return False


def acquire_model(model_key):
    """获取模型使用权：同模型并行、跨模型排队；切换 = 停旧服务 + 起新服务"""
    try:
        _cluster_config_refresh()
    except Exception:
        pass
    if not _model_enabled(model_key):
        raise RuntimeError(f"模型 {model_key} 已禁用")
    _asr_release_for_image()
    svc_key = MODELS[model_key]["svc"]
    reuse = False
    with _cond:
        while True:
            if _state["switching"]:
                _cond.wait(); continue
            if _state["loaded"] == svc_key:
                if _svc_alive_cached(svc_key):
                    if _img_ctx_needs_restart(svc_key):
                        # placement 组卡与当前驻留卡不一致：不得复用，等在途归零后
                        # 在组卡上重启（不抢占）
                        logger.info(f"{svc_key} 驻留卡与 placement 组卡不一致，按组卡重启")
                        _state["loaded"] = None
                    else:
                        _state["active"] += 1
                        reuse = True
                        break
                # 状态残留但服务已不在：按未加载处理，走切换流程
                logger.warning(f"状态显示 {svc_key} 已加载，但服务无响应，重新启动")
                _state["loaded"] = None
            if _state["active"] > 0:
                _cond.wait(); continue
            _state["switching"] = True
            _state["loaded"] = None
            _state["target"] = model_key
            break
    if reuse:
        _img_group_bind_ctx(svc_key)
        return
    ok = False
    try:
        # 可选门控（默认关闭）：IMAGEHUB_GATE=1 时等 3.6 空闲再切换
        if _settings.get("gate") and not _wait_vllm_idle():
            raise RuntimeError("对话服务 3.6 正在繁忙，暂停图像模型切换，请稍后再试")
        # GPU2/3 只能驻留一个图像服务
        for k in SERVICES:
            if k != svc_key:
                stop_service(k)
        if _img_ctx_targets(svc_key):
            # placement 按组卡重启：先停掉旧卡上的实例（含其组租约释放），再按组卡启动
            stop_service(svc_key)
        start_service(svc_key)
        ok = True
    finally:
        with _cond:
            _state["switching"] = False
            _state["target"] = None
            if ok:
                _state["loaded"] = svc_key
                _state["active"] += 1
            _cond.notify_all()
        if ok:
            _save_state(svc_key)
        elif _img_placement_current() is not None:
            # placement 组卡上启动失败：清掉可能残留的半启动实例，避免“未驻留却占卡”
            try:
                stop_service(svc_key)
            except Exception:
                logger.warning(f"{svc_key} 启动失败后清理残留实例失败",
                               exc_info=True)
    if not ok:
        raise RuntimeError(f"模型 {model_key} 启动失败")
    _img_group_bind_ctx(svc_key)


def release_model():
    with _cond:
        _state["active"] = max(0, _state["active"] - 1)
        _cond.notify_all()


# ==================== ComfyUI 后端（可切换） ====================
def comfy_post(path, payload):
    req = urllib.request.Request(COMFY + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())



def _comfy_alive(timeout=2):
    try:
        with urllib.request.urlopen(f"{COMFY}/system_stats", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False



COMFY_DROPIN = "/etc/systemd/system/comfyui-h3.service.d/gpu.conf"


def _comfy_visible_gpus():
    """ComfyUI 进程可见 GPU = 设置里已启用图像模型 gpus 的并集（默认 0,1）。"""
    im = _settings.get("img_models") or {}
    gpus = set()
    for k, v in im.items():
        if not _model_enabled(k):
            continue
        for g in (v or {}).get("gpus") or []:
            try:
                gpus.add(int(g))
            except (TypeError, ValueError):
                continue
    return sorted(gpus) or [0, 1]


def _comfy_need_daemon_reload():
    """以 systemd 实际状态判断 drop-in 是否尚未生效；未知必须失败关闭。"""
    try:
        result = subprocess.run(
            ["systemctl", "show", "comfyui-h3.service",
             "--property=NeedDaemonReload", "--value"],
            capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            return None
        value = (result.stdout or "").strip().lower()
        if value == "yes":
            return True
        if value == "no":
            return False
    except Exception:
        pass
    return None


def _comfy_sync_gpus():
    """写 GPU drop-in；True=变更，False=未变更，None=失败。"""
    want = ('[Service]\nEnvironment="CUDA_VISIBLE_DEVICES='
            + ",".join(str(g) for g in _comfy_visible_gpus()) + '"\n')
    try:
        with open(COMFY_DROPIN, encoding="utf-8") as f:
            cur = f.read()
    except OSError:
        cur = ""
    need_reload = _comfy_need_daemon_reload()
    if need_reload is None:
        return None
    if cur.strip() == want.strip() and not need_reload:
        return False
    try:
        if cur.strip() != want.strip():
            os.makedirs(os.path.dirname(COMFY_DROPIN), exist_ok=True)
            with open(COMFY_DROPIN, "w", encoding="utf-8") as f:
                f.write(want)
        result = subprocess.run(["systemctl", "daemon-reload"],
                                capture_output=True, timeout=60)
        if result.returncode != 0:
            raise RuntimeError("systemctl daemon-reload 失败")
        logger.info(f"ComfyUI 可见 GPU 更新为 {_comfy_visible_gpus()}")
        return True
    except Exception as e:
        logger.warning(f"写入 ComfyUI GPU drop-in 失败: {e}")
        return None


def _comfy_process_identity():
    """systemd MainPID + /proc 启动刻度共同标识一个 ComfyUI 进程代次。"""
    try:
        result = subprocess.run(
            ["systemctl", "show", "comfyui-h3.service",
             "--property=MainPID", "--value"],
            capture_output=True, text=True, timeout=10, check=True)
        pid = int((result.stdout or "").strip())
        if pid <= 0:
            return None
        state, starttime = _proc_state_starttime(pid)
        if state == "Z":
            return None
        started_at = _proc_start_epoch(pid, starttime)
        if started_at is None:
            return None
        return {"pid": pid, "starttime": str(starttime),
                "started_at": started_at}
    except Exception:
        return None


def ensure_comfy(timeout=240):
    """确保 ComfyUI 在运行；pending 只能由配置后的真实新进程代次确认。"""
    with _CLUSTER_CFG_LOCK:
        start_epoch = str(_CLUSTER_CFG.get("epoch") or "")
        start_revision = (_CLUSTER_CFG.get("pending_revisions") or {}).get("IMG")
        start_applied_at = (_CLUSTER_CFG.get("pending_applied_at") or {}).get("IMG")
        start_pending = bool(
            "IMG" in (_CLUSTER_CFG.get("pending_restart") or [])
            or start_revision is not None)

    def _identity_satisfies_pending(identity):
        if not start_pending:
            return True
        if start_revision is None or identity is None:
            return False
        try:
            applied_at = float(start_applied_at)
            started_at = float(identity.get("started_at"))
        except (TypeError, ValueError, AttributeError):
            return False
        return (math.isfinite(applied_at) and math.isfinite(started_at)
                and applied_at > 0 and started_at >= applied_at)

    changed = _comfy_sync_gpus()
    if changed is None:
        logger.error("ComfyUI GPU 配置同步失败，保留 IMG pending")
        return False
    restarted = False
    old_identity = None
    if _comfy_alive():
        if not changed and not start_pending:
            return True
        old_identity = _comfy_process_identity()
        if not changed and _identity_satisfies_pending(old_identity):
            _cluster_cfg_mark_ready("IMG", start_epoch, start_revision)
            return True
        logger.info("ComfyUI GPU 配置或进程代次需要更新，重启服务")
        if old_identity is None:
            logger.error("无法确认 ComfyUI 当前进程代次，拒绝直接复用/重启确认")
            return False
        try:
            subprocess.run(["systemctl", "restart", "comfyui-h3.service"],
                           capture_output=True, timeout=120, check=True)
        except Exception as e:
            logger.warning(f"重启 ComfyUI 失败: {e}")
            return False
        restarted = True
        for _ in range(30):
            if _pid_exited(old_identity["pid"], old_identity["starttime"]):
                break
            time.sleep(2)
        else:
            logger.error("ComfyUI 旧进程未退出，拒绝确认新配置")
            return False
        _comfy_state["model"] = None
        _comfy_state["confirmed_model"] = None
    _comfy_state["confirmed_model"] = None
    if not restarted:
        logger.info("ComfyUI 未运行，正在启动 comfyui-h3.service ...")
        try:
            subprocess.run(["systemctl", "start", "comfyui-h3.service"],
                           capture_output=True, timeout=60, check=True)
        except Exception as e:
            logger.warning(f"启动 ComfyUI 失败: {e}")
            return False
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(2)
        if not _comfy_alive():
            continue
        identity = (_comfy_process_identity()
                    if restarted or start_pending else None)
        if (restarted or start_pending) and identity is None:
            continue
        if restarted:
            same_pid = identity.get("pid") == old_identity.get("pid")
            try:
                not_newer = float(identity.get("started_at")) <= float(
                    old_identity.get("started_at"))
            except (TypeError, ValueError):
                not_newer = True
            if same_pid or not_newer:
                logger.error("ComfyUI restart 后进程代次未更新，保留 IMG pending")
                return False
        if not _identity_satisfies_pending(identity):
            logger.error("ComfyUI 进程早于 IMG 配置应用时间，保留 pending")
            return False
        _cluster_cfg_mark_ready("IMG", start_epoch, start_revision)
        logger.info(f"ComfyUI 已就绪（{time.time()-t0:.0f}s）")
        return True
    logger.error("ComfyUI 启动超时")
    return False



def comfy_free():
    """卸载 ComfyUI 已加载模型（仅在切换模型时调用）"""
    _comfy_state["confirmed_model"] = None
    try:
        comfy_post("/free", {"unload_models": True, "free_memory": True})
    except Exception:
        pass
    time.sleep(3)



def _submit_wait(wf, timeout=1800):
    """提交工作流并等待完成，返回 (ok, images, error, duration)"""
    t0 = time.time()
    try:
        pid = comfy_post("/prompt", {"prompt": wf})["prompt_id"]
    except Exception as e:
        return False, [], f"提交失败: {e}", 0
    while time.time() - t0 < timeout:
        time.sleep(2)
        try:
            with urllib.request.urlopen(f"{COMFY}/history/{pid}", timeout=10) as r:
                hist = json.loads(r.read())
        except Exception:
            continue
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "error":
                msg = ""
                for m in st.get("messages", []):
                    if m[0] == "execution_error":
                        msg = m[1].get("exception_message", "")[:300]
                return False, [], msg or "执行错误", round(time.time() - t0, 1)
            imgs = [im.get("filename") for n in hist[pid].get("outputs", {}).values()
                    for im in n.get("images", [])]
            return True, imgs, "", round(time.time() - t0, 1)
    return False, [], "timeout", timeout




# ComfyUI 工作流设备：按 settings.img_models.<模型>.gpus 分配（不再是写死 cuda:0/1）
_DIT_DEV = "cuda:0"
_TE_DEV = "cuda:1"


def _apply_comfy_devices(model_key):
    """按设置把 DiT/VAE 与文本编码器放到配置的 GPU 上。

    ComfyUI 的 CUDA_VISIBLE_DEVICES 是「已启用模型 gpus 的并集」，物理卡号会被
    重编号为 0..N-1，因此这里必须换算成逻辑序号（并集里的下标）。
    gpus 只配 1 张时文本编码器与 DiT 同卡，否则取第二张。
    """
    global _DIT_DEV, _TE_DEV
    gpus = (_settings.get("img_models", {}).get(model_key) or {}).get("gpus") or [0, 1]
    try:
        gpus = [int(g) for g in gpus]
    except (TypeError, ValueError):
        gpus = [0, 1]
    vis = _comfy_visible_gpus()

    def _logical(phys):
        return vis.index(phys) if phys in vis else 0

    _DIT_DEV = f"cuda:{_logical(gpus[0])}"
    _TE_DEV = f"cuda:{_logical(gpus[1])}" if len(gpus) > 1 else _DIT_DEV


def wf_h3(prompt, w, h, seed):
    return {
        "1": {"class_type": "UnetLoaderGGUFMultiGPU",
              "inputs": {"unet_name": "MiniMax-H3-Image-Pruned-Q5_K_M.gguf", "device": _DIT_DEV}},
        "2": {"class_type": "CLIPLoaderGGUFMultiGPU",
              "inputs": {"clip_name": "qwen3vl_32b_minimax_h3-Q4_K_M.gguf", "type": "minimax", "device": _TE_DEV}},
        "3": {"class_type": "VAELoaderMultiGPU",
              "inputs": {"vae_name": "minimax_h3_vae.safetensors", "device": _DIT_DEV}},
        "4": {"class_type": "MiniMaxH3ImageConditioning",
              "inputs": {"clip": ["2", 0], "prompt": prompt, "width": w, "height": h}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "6": {"class_type": "KSampler",
              "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0],
                         "latent_image": ["4", 1], "seed": seed, "steps": 6, "cfg": 1.0,
                         "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["3", 0]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "hub_h3"}},
    }



def wf_qwen(prompt, w, h, seed):
    return {
        "1": {"class_type": "UNETLoaderMultiGPU",
              "inputs": {"unet_name": "qwen_image_2.1_turbo_bf16.safetensors", "weight_dtype": "default", "device": _DIT_DEV}},
        "2": {"class_type": "QwenImage21Cache", "inputs": {"model": ["1", 0], "device": "auto", "dtype": "default"}},
        "3": {"class_type": "CLIPLoaderMultiGPU",
              "inputs": {"clip_name": "qwen3vl_8b_bf16.safetensors", "type": "qwen_image", "device": _TE_DEV}},
        "4": {"class_type": "VAELoaderMultiGPU",
              "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors", "device": _DIT_DEV}},
        "5": {"class_type": "TextEncodeQwenImage21",
              "inputs": {"clip": ["3", 0], "prompt": prompt, "negative_prompt": "",
                         "resolution": 1024, "images": []}},
        "6": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "9": {"class_type": "ManualSigmas",
              "inputs": {"sigmas": "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"}},
        "10": {"class_type": "CFGGuider",
               "inputs": {"model": ["2", 0], "positive": ["5", 0], "negative": ["5", 1], "cfg": 1.0}},
        "11": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["7", 0], "guider": ["10", 0], "sampler": ["8", 0],
                          "sigmas": ["9", 0], "latent_image": ["6", 0]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": "hub_qwen"}},
    }



def wf_zimage(prompt, w, h, seed):
    return {
        "1": {"class_type": "UNETLoaderMultiGPU",
              "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default", "device": _DIT_DEV}},
        "2": {"class_type": "CLIPLoaderMultiGPU",
              "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2", "device": _TE_DEV}},
        "3": {"class_type": "VAELoaderMultiGPU",
              "inputs": {"vae_name": "ae.safetensors", "device": _DIT_DEV}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "8": {"class_type": "KSampler",
              "inputs": {"model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0],
                         "latent_image": ["7", 0], "seed": seed, "steps": 8, "cfg": 1.0,
                         "sampler_name": "res_multistep", "scheduler": "simple", "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "hub_zimage"}},
    }



def wf_moss(prompt, w, h, seed):
    return {
        "1": {"class_type": "UNETLoaderMultiGPU",
              "inputs": {"unet_name": "moss_image_sft_bf16.safetensors", "weight_dtype": "default", "device": _DIT_DEV}},
        "2": {"class_type": "CLIPLoaderMultiGPU",
              "inputs": {"clip_name": "qwen3.5_9b_bf16.safetensors", "type": "moss_image", "device": _TE_DEV}},
        "3": {"class_type": "VAELoaderMultiGPU",
              "inputs": {"vae_name": "flux2-vae.safetensors", "device": _DIT_DEV}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "7": {"class_type": "KSampler",
              "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0],
                         "latent_image": ["6", 0], "seed": seed, "steps": 25, "cfg": 2.5,
                         "sampler_name": "er_sde", "scheduler": "simple", "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "hub_moss"}},
    }



def wf_qwen_edit(prompt, image_name, w, h, seed, steps=40, cfg=4.0):
    return {
        "1": {"class_type": "UnetLoaderGGUFMultiGPU",
              "inputs": {"unet_name": "qwen-image-edit-2511-Q6_K.gguf", "device": _DIT_DEV}},
        "2": {"class_type": "CLIPLoaderMultiGPU",
              "inputs": {"clip_name": "qwen_2.5_vl_7b_bf16.safetensors",
                         "type": "qwen_image", "device": _TE_DEV}},
        "3": {"class_type": "VAELoaderMultiGPU",
              "inputs": {"vae_name": "wan_2.1_vae.safetensors", "device": _DIT_DEV}},
        "4": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "5": {"class_type": "ImageScaleToTotalPixels",
              "inputs": {"image": ["4", 0], "upscale_method": "lanczos",
                         "megapixels": 2.0, "resolution_steps": 16}},
        "6": {"class_type": "TextEncodeQwenImageEditPlus",
              "inputs": {"clip": ["2", 0], "prompt": prompt, "vae": ["3", 0],
                         "image1": ["5", 0]}},
        "7": {"class_type": "TextEncodeQwenImageEditPlus",
              "inputs": {"clip": ["2", 0], "prompt": "", "vae": ["3", 0],
                         "image1": ["5", 0]}},
        "8": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3}},
        "9": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "10": {"class_type": "KSampler",
               "inputs": {"model": ["8", 0], "positive": ["6", 0], "negative": ["7", 0],
                          "latent_image": ["9", 0], "seed": seed, "steps": steps, "cfg": cfg,
                          "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
        "12": {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": "hub_edit"}},
    }




def wf_qwen_cn(control_name, control_type, strength, prompt, w, h, seed, mask_name=None):
    """Qwen-Image-2.1 + Fun ControlNet Union（控制图已在 ComfyUI input 目录）"""
    wf = wf_qwen(prompt, w, h, seed)
    if control_type in ("canny", "lineart"):
        wf["20"] = {"class_type": "LoadImage", "inputs": {"image": control_name}}
        wf["21"] = {"class_type": "Canny",
                    "inputs": {"image": ["20", 0], "low_threshold": 0.4, "high_threshold": 0.8}}
        ctrl_src = ["21", 0]
    else:  # depth / normal / raw：用户上传的就是控制图
        wf["20"] = {"class_type": "LoadImage", "inputs": {"image": control_name}}
        ctrl_src = ["20", 0]
    wf["22"] = {"class_type": "ModelPatchLoader",
                "inputs": {"name": "qwen_image_2.1_fun_controlnet_union_int8_convrot.safetensors"}}
    wf["23"] = {"class_type": "QwenImageDiffsynthControlnet",
                "inputs": {"model": ["2", 0], "model_patch": ["22", 0], "vae": ["4", 0],
                           "image": ctrl_src, "strength": float(strength)}}
    if mask_name:
        wf["30"] = {"class_type": "LoadImageMask",
                    "inputs": {"image": mask_name, "channel": "red"}}
        wf["23"]["inputs"]["mask"] = ["30", 0]
    wf["10"]["inputs"]["model"] = ["23", 0]
    wf["13"]["inputs"]["filename_prefix"] = "hub_cn"
    return wf


# 工作流注册表：同一模型可按功能选用不同工作流
def wf_flux2klein(prompt, w, h, seed):
    """FLUX.2 Klein 4B（ComfyUI，4 步蒸馏）。"""
    return {
        "70": {"class_type": "UNETLoader",
               "inputs": {"unet_name": "flux-2-klein-4b-fp8.safetensors",
                          "weight_dtype": "default"}},
        "71": {"class_type": "CLIPLoader",
               "inputs": {"clip_name": "qwen_3_4b.safetensors",
                          "type": "flux2", "device": "default"}},
        "72": {"class_type": "VAELoader",
               "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "74": {"class_type": "CLIPTextEncode",
               "inputs": {"clip": ["71", 0], "text": prompt}},
        "76": {"class_type": "ConditioningZeroOut",
               "inputs": {"conditioning": ["74", 0]}},
        "63": {"class_type": "CFGGuider",
               "inputs": {"model": ["70", 0], "positive": ["74", 0],
                          "negative": ["76", 0], "cfg": 1.0}},
        "66": {"class_type": "EmptyFlux2LatentImage",
               "inputs": {"width": w, "height": h, "batch_size": 1}},
        "62": {"class_type": "Flux2Scheduler",
               "inputs": {"steps": 4, "width": w, "height": h}},
        "61": {"class_type": "KSamplerSelect",
               "inputs": {"sampler_name": "euler"}},
        "73": {"class_type": "RandomNoise",
               "inputs": {"noise_seed": seed}},
        "64": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["73", 0], "guider": ["63", 0],
                          "sampler": ["61", 0], "sigmas": ["62", 0],
                          "latent_image": ["66", 0]}},
        "65": {"class_type": "VAEDecode",
               "inputs": {"samples": ["64", 0], "vae": ["72", 0]}},
        "9": {"class_type": "SaveImage",
              "inputs": {"images": ["65", 0],
                         "filename_prefix": "hub_flux2klein"}},
    }


def wf_nemotron(prompt, w, h, seed):
    """Nemotron-Labs-Image-30B-A3B（ComfyUI 自定义节点）。"""
    return {
        "1": {"class_type": "NemotronImageLoader",
              "inputs": {
                  "model_name": "nemotron-image/"
                                "nemotron_labs_image_30b_a3b_w4a8.safetensors",
                  "experts": "auto", "engine": "auto"}},
        "2": {"class_type": "NemotronImageGenerate",
              "inputs": {"model": ["1", 0], "prompt": prompt,
                         "width": w, "height": h, "seed": seed,
                         "batch_size": 1, "temperature": 0.9,
                         "top_p": 1.0, "top_k": 0}},
        "3": {"class_type": "NemotronImageDecoderLoader",
              "inputs": {"vae_name": "nemotron-image/"
                                    "nemotron_labs_image_tokenizer_bf16.safetensors"}},
        "4": {"class_type": "VAEDecode",
              "inputs": {"samples": ["2", 0], "vae": ["3", 0]}},
        "5": {"class_type": "SaveImage",
              "inputs": {"images": ["4", 0],
                         "filename_prefix": "hub_nemotron"}},
    }


WF_BUILDERS = {"h3": wf_h3, "qwen": wf_qwen, "zimage": wf_zimage, "moss": wf_moss,
               "flux2klein": wf_flux2klein, "nemotron": wf_nemotron}
MODEL_WORKFLOWS = {
    "qwen": {"t2i": wf_qwen, "controlnet": wf_qwen_cn},
    "h3": {"t2i": wf_h3},
    "zimage": {"t2i": wf_zimage},
    "moss": {"t2i": wf_moss},
    "flux2klein": {"t2i": wf_flux2klein},
    "nemotron": {"t2i": wf_nemotron},
}


def _sdcpp_generate(port, prompt, w, h, seed, timeout=1800):
    """sd-server 原生异步接口（h3）：提交任务 → 轮询结果，返回 b64"""
    payload = {"prompt": prompt, "negative_prompt": "低质量，模糊",
               "width": w, "height": h, "steps": 6, "cfg_scale": 1.0,
               "sampling_method": "euler", "scheduler": "simple",
               "batch_count": 1}
    if seed is not None:
        payload["seed"] = int(seed)
    job = http_post(f"http://127.0.0.1:{port}/sdcpp/v1/img_gen", payload, timeout=60)
    jid = job.get("id")
    if not jid:
        raise RuntimeError(f"sd-server 提交失败: {job}")
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(2)
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/sdcpp/v1/jobs/{jid}", timeout=10) as r:
                st = json.loads(r.read())
        except Exception:
            continue
        if st.get("error"):
            raise RuntimeError(f"sd-server 错误: {st['error'].get('message')}")
        if st.get("status") == "completed":
            imgs = (st.get("result") or {}).get("images") or []
            if not imgs:
                raise RuntimeError("sd-server 未返回图片")
            return imgs[0].get("b64_json")
    raise RuntimeError("sd-server 生成超时")


_comfy_lock = threading.Lock()
_comfy_state = {"model": None, "confirmed_model": None}

# ==================== 入队调度器（严格优先 + 人多优先） ====================
_sched = None


def _hot_target():
    """当前已加载的目标；只读内存快照，不做网络探测。"""
    if _tts.get("state") == "ready":
        return "tts"
    svc = _state.get("loaded")
    if svc and _svc_alive_cached(svc):
        for mk, spec in MODELS.items():
            if spec.get("svc") == svc and not spec.get("comfy_only"):
                return "direct:" + mk
    cm = _comfy_state.get("model")
    if cm:
        return "comfy:" + cm
    return None


def _tts_total_workers():
    """已配置 TTS 模型中最大的总实例数（勾选卡数 × 每卡 worker）。
    模型之间互斥，BFF 队列并发取最大值，避免多 worker 模型被 qwen3 的
    worker 数压住；网关自己还会按模型的实例数排队。"""
    best = 0
    for m, c in (_settings.get("tts_models") or {}).items():
        if not isinstance(c, dict):
            continue
        try:
            if "gpus" in c or "workers" in c:
                per = min(int(c.get("workers") or 0),
                          TTS_PER_CARD_MAX.get(m, 64))
                best = max(best, per * len(c.get("gpus") or []))
            else:
                best = max(best, sum(max(0, int(v)) for v in c.values()))
        except (TypeError, ValueError):
            continue
    return best


def _target_concurrency(target):
    if target == "tts":
        # TTS 并发 = 当前配置下最大的总实例数（卡数 × 每卡 worker）
        return max(1, _tts_total_workers(), len(TTS_WORKERS))
    if target == "direct:h3v":
        # Tela 池：设置里选几张卡就几个实例，每实例独占一张卡
        return _tela_pool_size()
    if target == "direct:k6":
        # k6 多实例：每张卡一个进程
        return _k6_pool_size()
    if target.startswith("comfy:") or target.startswith("direct:"):
        # 直连 pipeline 不是线程安全的、ComfyUI 全局串行，均固定 1
        return 1
    return 1


def _ensure_scheduler():
    global _sched
    if _sched is None:
        _sched = queue_sched.Scheduler(
            limit_fn=_queue_limit,
            timeout_fn=_queue_timeout,
            debounce_fn=_switch_debounce_s,
            hot_fn=_hot_target,
            concurrency_fn=_target_concurrency,
        )
    return _sched


def _target_for(model_key, backend=None):
    be = (backend or _settings.get("backend", "comfy") or "comfy").lower()
    spec = MODELS.get(model_key, {})
    if spec.get("direct_only"):
        return "direct:" + model_key
    if be in ("comfy", "comfyui", "com") or spec.get("comfy_only"):
        return "comfy:" + model_key
    return "direct:" + model_key


@contextlib.contextmanager
def _admit(target, weight=1):
    if _sched is None:
        yield None
        return
    with _sched.admit(target, weight):
        yield


def _comfy_prepare(model_key):
    """仅在切换底座模型时卸载；同模型（含 ControlNet patch）直接复用"""
    if _comfy_state["model"] != model_key:
        logger.info(f"ComfyUI 切换底座模型 {_comfy_state['model']} -> {model_key}，卸载后重载")
        comfy_free()
        _comfy_state["model"] = model_key
        _comfy_state["confirmed_model"] = None


def _req_backend(backend=None, legacy=None):
    """请求级后端：comfyui|comfy → ComfyUI；direct → 直连；留空 → 全局设置（默认 comfyui）"""
    v = (backend or legacy or "").strip().lower()
    if v in ("comfyui", "comfy", "com"):
        return "comfy"
    if v in ("direct", "直接", "直连"):
        return "direct"
    return _settings.get("backend", "comfy")


def _comfy_running(timeout=2):
    try:
        with urllib.request.urlopen(f"{COMFY}/system_stats",
                                    timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _stop_comfy():
    """直连模式下停掉 ComfyUI，避免显存冲突"""
    _img_svc_stop_bump("comfy")       # 先记停服代次，避免并发 bind 误复活
    try:
        _stop_comfy_impl()
    finally:
        # ComfyUI 已停（或本就未运行）：绑定在它上面的组租约整组释放（Task8）
        _img_group_release_svc("comfy")


def _stop_comfy_impl():
    """直连模式下停掉 ComfyUI，避免显存冲突"""
    _comfy_state["confirmed_model"] = None
    if not _comfy_running():
        return
    _comfy_state["model"] = None
    try:
        subprocess.run(["systemctl", "stop", "comfyui-h3"], capture_output=True, timeout=60)
    except Exception:
        pass
    t0 = time.time()
    while time.time() - t0 < 60 and _comfy_alive(2):
        time.sleep(2)


def _run_comfy(model_key, prompt, w, h, seed):
    """ComfyUI 后端：停直连服务 → 起 ComfyUI → 提交工作流 → 读输出图"""
    with _comfy_lock:
        t0 = time.time()
        for k in SERVICES:
            stop_service(k)
        with _cond:
            _state["loaded"] = None
        _save_state(None)
        if not ensure_comfy():
            return {"model": model_key, "status": "error", "error": "ComfyUI 未就绪", "duration": 0}
        _comfy_prepare(model_key)
        _img_group_bind_ctx("comfy")      # placement 组租约绑定到 ComfyUI（Task8）
        with _cond:
            # 开始生成就如实显示当前模型；原来只在生成成功后更新，
            # 生成期间状态条仍显示上一个模型（如已加载 flux2klein 却已在跑 nemotron）
            _state["comfy_loaded"] = model_key
        _apply_comfy_devices(model_key)        # 按设置分配 DiT/文本编码器到 GPU
        builder = WF_BUILDERS.get(model_key)
        if not builder:
            return {"model": model_key, "status": "error",
                    "error": f"ComfyUI 后端不支持 {model_key}", "duration": 0}
        ok, imgs, err, dur = _submit_wait(builder(prompt, w, h, seed))
        if not ok:
            return {"model": model_key, "status": "error", "error": err, "duration": dur}
        name = imgs[0] if imgs else None
        with _cond:
            _state["comfy_loaded"] = model_key if name else None
        _comfy_state["confirmed_model"] = model_key if name else None
        return {"model": model_key, "status": "ok", "image": name,
                "duration": dur, "size": f"{w}x{h}", "seed": seed}


def _run_model_impl(model_key, prompt, width, height, seed, backend=None):
    spec = MODELS[model_key]
    if not _model_enabled(model_key):
        return {"model": model_key, "status": "error", "error": "模型已禁用",
                "duration": 0}
    w, h = (width or spec["size"][0]), (height or spec["size"][1])
    cap = spec.get("max_size")
    if cap and max(w, h) > cap:
        return {"model": model_key, "status": "error",
                "error": f"{model_key} 最大支持 {cap}×{cap}（当前 {w}×{h}）", "duration": 0}
    backend = backend or _settings.get("backend", "comfy")
    if spec.get("comfy_only"):
        backend = "comfy"
    if spec.get("direct_only"):
        backend = "direct"
    if backend == "comfy":
        try:
            logger.info(f"[comfy][{model_key}] prompt={prompt[:60]!r} size={w}x{h}")
            return _run_comfy(model_key, prompt, w, h, seed)
        except Exception as e:
            return {"model": model_key, "status": "error", "error": str(e)[:300], "duration": 0}
    try:
        _stop_comfy()
        acquire_model(model_key)
    except Exception as e:
        return {"model": model_key, "status": "error", "error": str(e)[:300], "duration": 0}
    try:
        logger.info(f"[{model_key}] prompt={prompt[:60]!r} size={w}x{h} seed={seed}")
        svc = SERVICES[spec["svc"]]
        port = svc["port"]
        t0 = time.time()
        if svc.get("api") == "sdcpp":
            b64 = _sdcpp_generate(port, prompt, w, h, seed)
        else:
            d = http_post(f"http://127.0.0.1:{port}/v1/images/generations",
                          {"prompt": prompt, "size": f"{w}x{h}", "seed": seed,
                           "n": 1, "response_format": "b64_json"}, timeout=1800)
            item = (d.get("data") or [{}])[0]
            b64 = item.get("b64_json")
        if not b64:
            return {"model": model_key, "status": "error",
                    "error": "服务未返回图片", "duration": round(time.time() - t0, 1)}
        name = f"hub_{model_key}_{uuid.uuid4().hex[:8]}.png"
        with open(os.path.join(OUTPUT_DIR, name), "wb") as f:
            f.write(base64.b64decode(b64))
        return {"model": model_key, "status": "ok", "image": name,
                "duration": round(time.time() - t0, 1), "size": f"{w}x{h}",
                "seed": seed}
    except Exception as e:
        return {"model": model_key, "status": "error",
                "error": str(e)[:300], "duration": 0}
    finally:
        release_model()


def run_model(model_key, prompt, width, height, seed, backend=None):
    be = (backend or _settings.get("backend", "comfy") or "comfy").lower()
    if MODELS.get(model_key, {}).get("comfy_only"):
        be = "comfy"
    if MODELS.get(model_key, {}).get("direct_only"):
        be = "direct"
    with _admit(_target_for(model_key, be)):
        with _image_session():
            return _run_model_impl(model_key, prompt, width, height, seed,
                                   backend=be)


def _admin_seed():
    raw = os.environ.get("IMAGEHUB_ADMINS", "grigs")
    return {x.strip() for x in raw.split(",") if x.strip()}


def _hash_key(k):
    import hashlib
    return hashlib.sha256(k.encode()).hexdigest()


def _api_authed(apikey, request=None):
    """外部调用必须有 Key（body apikey 或 Authorization: Bearer）；网页登录会话可直接调用"""
    if apikey:
        ok, _ = _key_valid(apikey)
        return ok
    if request is not None:
        if _request_user(request):
            return True
        if _api_key_user(request):
            return True
    return False


def _key_valid(raw):
    """校验请求体中的 apikey；返回 (ok, info)"""
    if not raw:
        return True, {"name": "anonymous", "role": "user", "is_admin": False}
    h = _hash_key(raw.strip())
    try:
        conn = db()
        row = conn.execute("SELECT name, role, enabled FROM api_keys WHERE key_hash=?",
                           (h,)).fetchone()
        if row and row[2]:
            conn.execute("UPDATE api_keys SET last_used=? WHERE key_hash=?", (time.time(), h))
            conn.commit()
        conn.close()
    except Exception:
        return False, None
    if not row or not row[2]:
        return False, None
    return True, {"name": row[0], "role": row[1], "is_admin": row[1] == "admin"}


def _api_key_user(request):
    """Bearer key → {name, role, is_admin}"""
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        return None
    h = _hash_key(auth[7:].strip())
    try:
        conn = db()
        row = conn.execute("SELECT name, role, enabled FROM api_keys WHERE key_hash=?",
                           (h,)).fetchone()
        if row and row[2]:
            conn.execute("UPDATE api_keys SET last_used=? WHERE key_hash=?", (time.time(), h))
            conn.commit()
        conn.close()
    except Exception:
        return None
    if not row or not row[2]:
        return None
    return {"name": row[0], "role": row[1], "is_admin": row[1] == "admin"}


def _admin_token_ok(request):
    """常量时间校验 X-Admin-Token；未配置或空请求头一律 False。"""
    tok = os.environ.get("IMAGEHUB_ADMIN_TOKEN", "")
    if not tok:
        return False
    got = request.headers.get("x-admin-token", "")
    if not got:
        return False
    try:
        got_b = str(got).encode("utf-8")
        tok_b = str(tok).encode("utf-8")
    except UnicodeEncodeError:
        return False
    return hmac.compare_digest(got_b, tok_b)


def _is_admin(request):
    if _admin_token_ok(request):
        return True
    u = _api_key_user(request)
    if u and u.get("is_admin"):
        return True
    sess = _request_user(request)
    return bool(sess.get("is_admin"))


def _require_admin(request):
    if not _is_admin(request):
        raise HTTPException(403, "需要管理员权限")


def _audit(actor, action, detail=None):
    try:
        conn = db()
        conn.execute("INSERT INTO audit(actor,action,detail,created) VALUES(?,?,?,?)",
                     (actor, action,
                      json.dumps(detail if detail is not None else "",
                                 ensure_ascii=False)[:2000],
                      time.time()))
        conn.commit()
        conn.close()
    except Exception:
        pass


def _upsert_user(u):
    """登录时同步 yz-login 用户；is_admin 以本地为准（新用户按种子/票据初始化）"""
    uid = str(u.get("id") or u.get("username") or "")
    if not uid:
        return 0
    now = time.time()
    conn = db()
    row = conn.execute("SELECT is_admin FROM users WHERE id=?", (uid,)).fetchone()
    if row is None:
        seed_admin = 1 if (u.get("username") in _admin_seed() or u.get("is_admin")) else 0
        conn.execute("INSERT INTO users VALUES(?,?,?,?,?,?,?)",
                     (uid, u.get("username"), u.get("display_name"), seed_admin, "yz", now, now))
        is_admin = seed_admin
    else:
        conn.execute("UPDATE users SET username=?, display_name=?, synced_at=? WHERE id=?",
                     (u.get("username"), u.get("display_name"), now, uid))
        is_admin = row[0]
    conn.commit()
    conn.close()
    return is_admin


def _upsert_job_result(job_id, prompt, models, created, results, status):
    conn = db()
    try:
        conn.execute(
            "INSERT INTO jobs(id,prompt,models,created,results,status) "
            "VALUES(?,?,?,?,?,?) ON DUPLICATE KEY UPDATE "
            "results=VALUES(results), status=VALUES(status)",
            (job_id, prompt, json.dumps(models), created,
             json.dumps(results), status),
        )
        conn.commit()
    finally:
        conn.close()


def record_job(prompt, model_keys, results, status="done", project=None):
    """把单次生成写入历史（供 /v1 与 /api/edit 使用）"""
    jid = uuid.uuid4().hex[:12]
    try:
        conn = db()
        conn.execute("INSERT INTO jobs(id,prompt,models,created,results,status,project) "
                     "VALUES (?,?,?,?,?,?,?) ON DUPLICATE KEY UPDATE "
                     "prompt=VALUES(prompt), models=VALUES(models), created=VALUES(created), "
                     "results=VALUES(results), status=VALUES(status), project=VALUES(project)",
                     (jid, prompt, json.dumps(model_keys), time.time(),
                      json.dumps(results), status, project))
        conn.commit()
        conn.close()
        _prewarm_thumbs(results)
    except Exception as e:
        logger.warning(f"写入历史失败: {e}")
    return jid


def run_job(job_id, prompt, model_keys, width, height, seed, backend=None):
    """对比任务：所有模型同时进入队列（并发提交），由调度器排队依次执行。

    并发提交的目的：对比期间各目标都在队列中以等待人数占位，
    TTS 等其它目标无法插队；实际执行仍由 GPU 调度串行化。
    """
    created = _jobs.get(job_id, {}).get("created", time.time())
    results = []
    lock = threading.Lock()

    def _work(mk):
        try:
            r = run_model(mk, prompt, width, height, seed, backend=backend)
        except Exception as e:
            r = {"model": mk, "status": "error", "error": str(e)[:300]}
        with lock:                       # 结果按完成顺序追加（前端按 model 匹配）
            results.append(r)
            with _lock:
                _jobs[job_id]["results"] = list(results)
            try:
                _upsert_job_result(job_id, prompt, model_keys, created,
                                   list(results), "running")
            except Exception:
                pass

    threads = [threading.Thread(target=_work, args=(mk,), daemon=True)
               for mk in model_keys]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with _lock:
        _jobs[job_id]["status"] = "done"
    _upsert_job_result(job_id, prompt, model_keys, created, list(results), "done")
    _prewarm_thumbs(results)



# ==================== GPU 功耗控制 ====================
def _power_info():
    """读取各 GPU 功耗信息；无 GPU/无 nvidia-smi 时返回空列表（中心无卡）。"""
    try:
        r = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,power.limit,power.default_limit,"
             "power.min_limit,power.max_limit",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    if r.returncode != 0:
        return []
    out = (r.stdout or "").strip()
    rows = []
    for line in out.split("\n"):
        p = [x.strip() for x in line.split(",")]
        if len(p) < 5:
            continue
        try:
            rows.append({"index": int(p[0]),
                         "limit": int(float(p[1])),
                         "default": int(float(p[2])),
                         "min": int(float(p[3])),
                         "max": int(float(p[4]))})
        except (TypeError, ValueError):
            continue
    return rows


class PowerReq(BaseModel):
    gpu: str = "all"          # "all" 或 "0".."3"
    limit: Optional[int] = None   # None = 恢复默认


@app.get("/api/power")
def api_power():
    return _power_info()


@app.post("/api/power")
def api_set_power(req: PowerReq, request: Request):
    _require_admin(request)
    info = {r["index"]: r for r in _power_info()}
    targets = list(info.keys()) if str(req.gpu) == "all" else [int(req.gpu)]
    changed = []
    for i in targets:
        if i not in info:
            continue
        g = info[i]
        val = g["default"] if req.limit is None else int(req.limit)
        if not (g["min"] <= val <= g["max"]):
            raise HTTPException(400, f"GPU{i} 功耗需在 {g['min']}~{g['max']}W 之间")
        r = subprocess.run(["nvidia-smi", "-i", str(i), "-pl", str(val)],
                           capture_output=True, text=True, timeout=20)
        if r.returncode != 0:
            raise HTTPException(500, f"GPU{i} 设置失败: {(r.stderr or r.stdout)[:200]}")
        changed.append({"index": i, "limit": val})
    logger.info(f"功耗调整: {changed}")
    return {"ok": True, "changed": changed, "current": _power_info()}


# ==================== OpenAI 兼容接口 ====================
MODEL_ALIASES = {
    "h3": "h3", "h3-image": "h3", "minimax-h3": "h3", "minimax_h3": "h3",
    "h3t": "h3t", "h3-tela": "h3t", "tela": "h3t",
    "h3t-image": "h3t", "minimax-h3-tela": "h3t",
    "qwen": "qwen", "qwen-image": "qwen", "qwen-image-2.1": "qwen",
    "qwen-image-2.1-turbo": "qwen",
    "zimage": "zimage", "z-image": "zimage", "z-image-turbo": "zimage",
    "moss": "moss", "moss-image": "moss",
    "flux2klein": "flux2klein", "flux-2-klein": "flux2klein",
    "flux2-klein": "flux2klein", "flux-klein": "flux2klein",
    "flux": "flux2klein", "flux2": "flux2klein",
    "nemotron": "nemotron", "nemotron-image": "nemotron",
    "nemotron-labs-image": "nemotron", "nemotron-30b": "nemotron",
}


class OAIImageRequest(BaseModel):
    prompt: str
    model: Optional[str] = "qwen"
    backend: Optional[str] = None  # 生成后端：comfyui | direct；留空用全局设置（默认 comfyui）
    com: Optional[str] = None      # 兼容旧参数（等同 backend），后续可移除
    apikey: Optional[str] = None   # 可选：调用密钥，留空匿名调用
    only_loaded: bool = False   # true=只用当前已加载模型，不触发切换
    n: int = 1
    size: str = "1024x1024"
    response_format: str = "b64_json"
    seed: Optional[int] = None


@app.get("/v1/models")
def v1_models():
    return {"object": "list",
            "data": [{"id": k, "object": "model", "owned_by": "imagehub",
                      "label": v["label"], "default_size": list(v["size"]),
                      "max_size": v.get("max_size"),
                      "capabilities": (["t2i", "edit"] if k == "edit" else
                                       (["t2i", "controlnet"] if k == "qwen" else ["t2i"]))}
                     for k, v in MODELS.items() if not v.get("hidden")
                     and _model_enabled(k)]}


@app.post("/v1/images/generations")
def v1_generate(req: OAIImageRequest, request: Request):
    with _img_placement_guard(request, "IMG"):
        return _v1_generate_impl(req, request)


def _v1_generate_impl(req: OAIImageRequest, request: Request):
    if not _api_authed(getattr(req, "apikey", None), request):
        raise HTTPException(401, "需要 API Key（网页登录状态可直接调用）")
    raw_key = (req.model or "auto").strip()
    if (raw_key.lower() in ("auto", "loaded", "current")
            and _tts_header_str(request, _TTS_PLACE_HEADER)):
        # 中心已为具体模型放置：auto/loaded/current 一律按 placement 模型执行
        raw_key = _tts_header_str(request, _TTS_PLACE_MODEL_HEADER) or raw_key
    lowered = raw_key.lower()
    # model=auto/loaded/current：直接使用当前已加载模型
    if lowered in ("auto", "loaded", "current"):
        with _cond:
            cur = _state["loaded"]
        if cur and _model_enabled(cur):
            key = cur                      # 有已加载且启用的模型 → 直接用
        elif req.only_loaded:
            raise HTTPException(503, {
                "error": ("当前已加载模型已禁用" if cur else
                          "当前没有已加载的模型（only_loaded=true 不加载）"),
                "hint": "去掉 only_loaded 或显式指定 model",
                "loaded": cur,
            })
        else:
            key = "qwen" if _model_enabled("qwen") else _first_enabled_model()
            if not key:
                raise HTTPException(503, {"error": "没有启用的模型"})
            logger.info("auto: 无可用已加载模型，回落到 %s", key)
    else:
        key = MODEL_ALIASES.get(lowered, raw_key)
        if key not in MODELS:
            raise HTTPException(400, f"未知模型 {raw_key}，可用: {list(MODELS)} + auto")
        if not _model_enabled(key):
            raise HTTPException(403, {"error": f"模型 {key} 已禁用",
                                      "hint": "管理员可在设置页重新启用"})
        if not _model_ready(key):
            raise HTTPException(503, {"error": f"模型 {key} 尚未就绪",
                                      "hint": "权重或服务配置未完成"})
        if req.only_loaded:
            with _cond:
                cur = _state["loaded"]
            if cur != key:
                raise HTTPException(409, {
                    "error": f"当前已加载的是 {cur or '无'}，未加载 {key}",
                    "hint": "去掉 only_loaded 会自动切换（约 20~40 秒）",
                    "loaded": cur,
                    "requested": key,
                })
    try:
        w, h = [int(x) for x in req.size.lower().split("x")]
    except Exception:
        raise HTTPException(400, "size 格式应为 1024x1024")
    _be = (_req_backend(getattr(req, "backend", None), getattr(req, "com", None))
           or "comfy").lower()
    if MODELS[key].get("comfy_only"):
        _be = "comfy"
    if MODELS[key].get("direct_only"):
        _be = "direct"
    _img_placement_ensure(request, "IMG", key, backend=_be)
    res = run_model(key, req.prompt, w, h, req.seed if req.seed is not None else 42,
                    backend=_req_backend(getattr(req, "backend", None),
                                        getattr(req, "com", None)))
    if res.get("status") != "ok" or not res.get("image"):
        err = res.get("error", "生成失败")
        if "最大支持" in err:
            raise HTTPException(400, err)
        raise HTTPException(500, err)
    data = []
    if req.response_format == "b64_json":
        # ComfyUI 输出在 /opt/ComfyUI/output，直连输出在 OUTPUT_DIR；统一走回退查找
        path = _find_source(res["image"])
        if not path:
            raise HTTPException(500, f"找不到生成结果文件: {res['image']}")
        with open(path, "rb") as f:
            data.append({"b64_json": base64.b64encode(f.read()).decode(),
                         "revised_prompt": req.prompt})
    else:
        data.append({"url": f"/image/{res['image']}", "revised_prompt": req.prompt})
    if _api_store("image"):
        job_id = record_job(req.prompt, [key],
                            [{"model": key, "status": "ok", "image": res["image"],
                              "duration": res.get("duration"), "size": res.get("size"),
                              "seed": res.get("seed")}])
    else:
        job_id = None
        src = _find_source(res["image"])
        if src:
            _api_temp_add(src)
    out = {"created": int(time.time()), "data": data,
           "model": key, "duration_s": res.get("duration"),
           "size": res.get("size"), "job_id": job_id}
    ctx = _img_placement_current()
    if ctx is not None:
        # placement 请求：结果注册为全局对象并把图片 URL 指向中心对象路径
        reg = _img_register_generated_objects(
            ctx, image_name=res["image"], job_id=job_id)
        img_obj = reg.get("image")
        if img_obj:
            data[0]["object_id"] = img_obj["object_id"]
            if "url" in data[0]:
                data[0]["url"] = img_obj["url"]
        out["objects"] = reg
    return out


# ==================== 图片编辑（Qwen-Image-Edit-2511 直连服务） ====================
EDIT_LABEL = "Qwen-Image-Edit-2511"
EDIT_NEEDS = SERVICES["edit"]["needs"]

MODELS["edit"] = {"name": "edit", "svc": "edit", "label": EDIT_LABEL,
                  "size": (1024, 1024), "warm": (1024, 1024), "hidden": True,
                  "note": "上传图片 + 指令编辑", "gpus": "GPU2+GPU3 · DiT@2 编码器@3"}


class EditReq(BaseModel):
    prompt: str
    image_b64: str
    seed: Optional[int] = None
    steps: int = 20


def _api_edit_impl(req: EditReq, with_job_id=False):
    if not _model_enabled("edit"):
        raise HTTPException(403, {"error": "编辑模型已禁用"})
    if not all(os.path.exists(p) for p in EDIT_NEEDS):
        raise HTTPException(503, {"error": "编辑模型权重尚未就绪",
                                  "hint": "需要 diffusers 组件 + GGUF DiT"})
    raw = req.image_b64.split(",")[-1]
    try:
        base64.b64decode(raw)
    except Exception:
        raise HTTPException(400, "图片 base64 解析失败")
    if _settings.get("backend") == "comfy":
        # ComfyUI 编辑路径
        os.makedirs(COMFY_INPUT, exist_ok=True)
        name = f"hub_edit_{uuid.uuid4().hex[:8]}.png"
        with open(os.path.join(COMFY_INPUT, name), "wb") as f:
            f.write(base64.b64decode(raw))
        with _comfy_lock:
            if not ensure_comfy():
                raise HTTPException(503, "ComfyUI 未就绪")
            comfy_free()
            _apply_comfy_devices("edit")      # 按设置的 GPU 分配（避免沿用上个模型的设备）
            _img_group_bind_ctx("comfy")      # placement 组租约绑定到 ComfyUI（Task8）
            t0 = time.time()
            ok, imgs, err, dur = _submit_wait(
                wf_qwen_edit(req.prompt, name, 1024, 1024,
                             req.seed if req.seed is not None else 42, req.steps))
        if not ok:
            return {"status": "error", "error": err, "duration": dur}
        _jid = record_job(req.prompt, ["edit"],
                          [{"model": "edit", "status": "ok",
                            "image": imgs[0] if imgs else None, "duration": dur}])
        _out = {"status": "ok", "image": imgs[0] if imgs else None,
                "duration": dur, "model": EDIT_LABEL}
        if with_job_id:
            _out["job_id"] = _jid
        return _out
    try:
        acquire_model("edit")
    except Exception as e:
        raise HTTPException(503, f"编辑服务启动失败: {str(e)[:200]}")
    try:
        port = SERVICES["edit"]["port"]
        t0 = time.time()
        d = http_post(f"http://127.0.0.1:{port}/v1/images/generations",
                      {"prompt": req.prompt, "image": raw, "size": "1024x1024",
                       "seed": req.seed if req.seed is not None else 42,
                       "num_inference_steps": req.steps,
                       "response_format": "b64_json"}, timeout=1800)
        item = (d.get("data") or [{}])[0]
        b64 = item.get("b64_json")
        if not b64:
            return {"status": "error", "error": "编辑服务未返回图片",
                    "duration": round(time.time() - t0, 1)}
        name = f"hub_edit_{uuid.uuid4().hex[:8]}.png"
        with open(os.path.join(OUTPUT_DIR, name), "wb") as f:
            f.write(base64.b64decode(b64))
        _jid = record_job(req.prompt, ["edit"],
                          [{"model": "edit", "status": "ok", "image": name,
                            "duration": round(time.time() - t0, 1)}])
        _out = {"status": "ok", "image": name,
                "duration": round(time.time() - t0, 1), "model": EDIT_LABEL}
        if with_job_id:
            _out["job_id"] = _jid
        return _out
    except Exception as e:
        return {"status": "error", "error": str(e)[:300],
                "duration": round(time.time() - t0, 1)}
    finally:
        release_model()


@app.post("/api/edit")
def api_edit(req: EditReq, request: Request):
    with _img_placement_guard(request, "IMG"):
        be = (_settings.get("backend", "comfy") or "comfy").lower()
        ctx = _img_placement_ensure(request, "IMG", "edit", backend=be)
        target = "comfy:qwen" if be == "comfy" else "direct:edit"
        with _admit(target):
            with _image_session():
                res = (_api_edit_impl(req, with_job_id=True)
                       if ctx is not None else _api_edit_impl(req))
        if (ctx is not None and isinstance(res, dict)
                and res.get("status") == "ok" and res.get("image")):
            reg = _img_register_generated_objects(
                ctx, image_name=res["image"], job_id=res.get("job_id"))
            img_obj = reg.get("image")
            if img_obj:
                res["object_id"] = img_obj["object_id"]
                res["url"] = img_obj["url"]
            res["objects"] = reg
        return res


@app.get("/api/edit/model")
def api_edit_model():
    return {"key": "edit", "label": EDIT_LABEL,
            "note": "上传图片 + 指令进行编辑（20 步）",
            "ready": all(os.path.exists(p) for p in EDIT_NEEDS),
            "enabled": _model_enabled("edit")}


@app.get("/api/edit/ready")
def api_edit_ready():
    return {"ready": all(os.path.exists(p) for p in EDIT_NEEDS)}


# ==================== API ====================
class CompareReq(BaseModel):
    prompt: str
    models: List[str]
    backend: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    seed: Optional[int] = None


class VideoReq(BaseModel):
    model: str = "tela"
    prompt: str = ""
    size: str = "736x1024"
    seconds: float = 3.0
    frames: Optional[int] = None
    steps: Optional[int] = None
    audio: str = "generate"
    seed: Optional[int] = None
    apikey: Optional[str] = None


_VIDEO_JOBS = {}
_VIDEO_JOBS_LOCK = threading.Lock()
VIDEO_DIR = os.path.join(OUTPUT_DIR, "video")
os.makedirs(VIDEO_DIR, exist_ok=True)


def _video_retention_once():
    """删除超过 video_ttl_days（默认 7 天）的视频与 sidecar。"""
    try:
        days = int(_settings.get("video_ttl_days", 7))
    except (TypeError, ValueError):
        days = 7
    if days <= 0:
        return 0
    cutoff = time.time() - days * 86400
    removed = 0
    try:
        names = os.listdir(VIDEO_DIR)
    except OSError:
        return 0
    for fn in names:
        if not (fn.endswith(".mp4") or fn.endswith(".json")):
            continue
        path = os.path.join(VIDEO_DIR, fn)
        try:
            if os.path.getmtime(path) < cutoff:
                os.remove(path)
                removed += 1
        except OSError:
            continue
    return removed


def _video_retention_loop():
    time.sleep(60)
    while True:
        try:
            n = _video_retention_once()
            if n:
                logger.info("视频保留清理：删除 %s 个过期文件", n)
        except Exception:
            logger.exception("视频保留清理失败")
        time.sleep(86400)


def _video_set(job_id, **kw):
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(job_id)
        if job:
            job.update(kw)


def _video_get_json(url, timeout=10, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


_RAYLIGHT_PRESETS = [
    (1344, 768, "Горизонт 16:9 — 1344x768 (максимум)"),
    (1152, 640, "Горизонт 16:9 — 1152x640"),
    (864, 480, "Горизонт 16:9 — 864x480 (быстро)"),
    (1024, 768, "Горизонт 4:3 — 1024x768"),
    (768, 1344, "Вертикаль 9:16 — 768x1344 (Shorts, Reels)"),
    (640, 1152, "Вертикаль 9:16 — 640x1152"),
    (480, 864, "Вертикаль 9:16 — 480x864 (быстро)"),
    (768, 1024, "Вертикаль 3:4 — 768x1024"),
    (768, 768, "Квадрат 1:1 — 768x768"),
]


def _raylight_match(w, h):
    """按画幅比例优先、面积次之，选最接近的 Raylight 预设。

    返回 (宽, 高, 预设字符串)；预设字符串必须与节点 H3Resolution 的选项完全一致。
    """
    req_ar = math.log(max(1, w) / max(1, h))
    req_area = math.log(max(1, w) * max(1, h))
    best = None
    for pw, ph, label in _RAYLIGHT_PRESETS:
        ar = abs(math.log(pw / ph) - req_ar)
        area = abs(math.log(pw * ph) - req_area)
        score = ar * 4 + area * 0.25
        if best is None or score < best[0]:
            best = (score, pw, ph, label)
    if best is None:
        return 768, 768, "Квадрат 1:1 — 768x768"
    return best[1], best[2], best[3]


def _raylight_find_output(entry):
    outs = (entry or {}).get("outputs") or {}
    for _node, out in outs.items():
        for key in ("images", "gifs", "videos", "files"):
            items = out.get(key) if isinstance(out, dict) else None
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict) and (it.get("filename") or "").lower().endswith(".mp4"):
                        return it
    return None


def _video_worker_raylight(job_id, req):
    t0 = time.time()
    try:
        if not _model_enabled("h3ray"):
            raise RuntimeError("模型 h3ray 已禁用")
        if not _model_ready("h3ray"):
            raise RuntimeError("h3ray 模型未就绪")
        _video_set(job_id, status="waiting", progress=0)
        with _admit(_target_for("h3ray", "direct")):
            with _image_session():
                _stop_comfy()
                _video_set(job_id, status="starting", progress=0)
                acquire_model("h3ray")
                try:
                    port = SERVICES["h3ray"]["port"]
                    try:
                        w, h = [int(x) for x in req.size.lower().split("x")]
                    except Exception:
                        w, h = 768, 1024
                    tpl = os.path.join(BASE_DIR, "tools", "raylight_h3_t2v.json")
                    with open(tpl, encoding="utf-8") as f:
                        graph = json.load(f)
                    graph["1"]["inputs"]["GPU_SELECT"] = "0,1"
                    graph["1"]["inputs"]["GPU"] = 2
                    rw, rh, preset = _raylight_match(w, h)
                    graph["9"]["inputs"]["preset"] = preset
                    _video_set(job_id, size=f"{rw}x{rh}")
                    # 双保险：工作流只认 seconds，入口已校验，这里再夹一次
                    secs = float(req.seconds or 3)
                    if not (1 <= secs <= 15):
                        secs = 3.0
                    graph["11"]["inputs"]["seconds"] = secs
                    # 步数：6 步 turbo 会明显软化音频，默认 8 步
                    steps = int(req.steps or 8)
                    if not (4 <= steps <= 30):
                        steps = 8
                    graph["10"]["inputs"]["value"] = steps
                    graph["12"]["inputs"]["prompt"] = req.prompt
                    seed = int(req.seed) if req.seed is not None else random.randint(1, 2**31 - 1)
                    graph["14"]["inputs"]["noise_seed"] = seed
                    graph["18"]["inputs"]["filename_prefix"] = f"video/raylight_{job_id}"
                    r = http_post(f"http://127.0.0.1:{port}/prompt",
                                  {"prompt": graph, "client_id": job_id}, timeout=120)
                    pid = r.get("prompt_id")
                    if not pid:
                        raise RuntimeError("Raylight 未返回 prompt_id")
                    _video_set(job_id, status="running", progress=10,
                               tela_id=pid)
                    _tmo = _video_timeout_s()
                    deadline = (time.time() + _tmo) if _tmo > 0 else None
                    item = None
                    entry = {}
                    while deadline is None or time.time() < deadline:
                        time.sleep(3)
                        with _VIDEO_JOBS_LOCK:
                            _cur = _VIDEO_JOBS.get(job_id)
                        if not _cur or _cur.get("status") == "cancelled":
                            raise RuntimeError("任务已取消")
                        hist = _video_get_json(
                            f"http://127.0.0.1:{port}/history/{pid}", timeout=15)
                        entry = hist.get(pid) or {}
                        if entry:
                            item = _raylight_find_output(entry)
                            if item:
                                break
                            st = entry.get("status") or {}
                            if st.get("status_str") == "error":
                                raise RuntimeError("Raylight 生成失败")
                            _video_set(job_id, status="running", progress=60)
                    if not item:
                        raise RuntimeError(f"Raylight 生成超时（{_tmo}s）")
                    _video_set(job_id, status="running", progress=90)
                    from urllib.parse import quote as _q
                    fn = item.get("filename") or ""
                    sub = item.get("subfolder") or ""
                    typ = item.get("type") or "output"
                    url = (f"http://127.0.0.1:{port}/view?filename={_q(fn)}"
                           f"&subfolder={_q(sub)}&type={_q(typ)}")
                    with _VIDEO_JOBS_LOCK:
                        store = bool((_VIDEO_JOBS.get(job_id) or {}).get("store", True))
                    name = (f"vid_{job_id}.mp4" if store
                            else f"tmp_api_vid_{job_id}.mp4")
                    out_path = os.path.join(VIDEO_DIR, name)
                    _video_download(url, out_path, timeout=300)
                    if not store:
                        _api_temp_add(out_path)
                    _video_set(job_id, status="completed", progress=100,
                               file=name, url=f"/video/{name}",
                               duration=round(time.time() - t0, 1),
                               bytes=os.path.getsize(out_path),
                               tela={"wall_ms": int((time.time() - t0) * 1000)})
                    if store:
                        with _VIDEO_JOBS_LOCK:
                            job = dict(_VIDEO_JOBS.get(job_id) or {})
                        job.update(model="raylight", seed=seed)
                        _video_write_meta(job)
                    # 删除 Raylight 自己的输出，避免重复占盘
                    try:
                        src = os.path.realpath(os.path.join(
                            "/opt/raylight-output", sub or "", fn))
                        root = os.path.realpath("/opt/raylight-output") + os.sep
                        if src.startswith(root) and os.path.isfile(src):
                            os.unlink(src)
                    except OSError:
                        pass
                finally:
                    release_model()
    except Exception as e:
        logger.exception("Raylight 视频任务失败: %s", job_id)
        _video_set(job_id, status="failed", error=str(e)[:500],
                   duration=round(time.time() - t0, 1))


def _video_worker(job_id, req):
    """视频任务独立线程：从入队到 MP4 下载完成，全程持有图像会话。

    placement 任务：接管请求线程移交的组租约上下文（不再 adopt），结束时释放引用。
    """
    with _VIDEO_JOBS_LOCK:
        _job = _VIDEO_JOBS.get(job_id) or {}
        _vmodel = _job.get("model", "tela")
        _pctx = _job.get("placement")
        if _job.get("status") == "cancelled":
            cancelled = True
        else:
            cancelled = False
    if cancelled:
        if _pctx is not None:
            try:
                _video_placement_finish(job_id)
            except Exception:
                logger.warning("视频任务取消失败状态上报异常: %s", job_id,
                               exc_info=True)
            _video_clear_placement(job_id)
            _img_group_release_ref(_pctx.get("lease_id"))
        return
    try:
        if _pctx is None:
            return _video_worker_dispatch(job_id, req, _vmodel)
        with _img_placement_scope(_pctx):
            return _video_worker_dispatch(job_id, req, _vmodel)
    finally:
        if _pctx is not None:
            try:
                _video_placement_finish(job_id)
            except Exception:
                logger.warning("视频任务结果状态上报异常: %s", job_id,
                               exc_info=True)
            _video_clear_placement(job_id)
            _img_group_release_ref(_pctx.get("lease_id"))


def _video_worker_dispatch(job_id, req, vmodel):
    if vmodel == "raylight":
        return _video_worker_raylight(job_id, req)
    if vmodel == "k6":
        return _video_worker_http(job_id, req, "k6")
    return _video_worker_http(job_id, req, "h3v")


class SlotPool:
    """通用槽位池：谁空谁接，拿到即标记，finally 释放。

    slots_fn 每次调用返回当前槽位列表，实例数调整无需重建池。
    占用以本地标记为准；进程崩溃导致的残留由调用方 finally 释放兜底。
    """

    def __init__(self, slots_fn):
        self._slots_fn = slots_fn
        self._cond = threading.Condition()
        self._active = {}

    def slots(self):
        return list(self._slots_fn())

    def acquire(self, timeout=120, what="实例", match=None):
        """取一个空闲槽位；match(slot) 为真才可用（placement 按组卡选槽）。"""
        deadline = time.time() + timeout
        with self._cond:
            while True:
                for slot in self._slots_fn():
                    if self._active.get(slot, 0) == 0 and (
                            match is None or match(slot)):
                        self._active[slot] = 1
                        return slot
                left = deadline - time.time()
                if left <= 0:
                    raise RuntimeError(f"等待{what}超时")
                self._cond.wait(min(left, 2))

    def release(self, slot):
        with self._cond:
            self._active[slot] = max(0, self._active.get(slot, 0) - 1)
            self._cond.notify_all()

    def snapshot(self):
        out = {}
        slots = self._slots_fn()
        with self._cond:
            for s in slots:
                out[s] = self._active.get(s, 0)
        return out


def _video_timeout_s():
    """0 = 完全不限；其他值 60~14400 秒。

    设置缺失/损坏时回退 3600，只有显式配置 0 才视为不限。
    """
    raw = _settings.get("video_timeout_s", 0)
    try:
        v = int(raw)
    except (TypeError, ValueError):
        v = 0
    return 0 if v == 0 else min(14400, max(60, v))


def _tela_pool_size():
    try:
        n = int(_settings.get("vid_tela_instances") or 1)
    except (TypeError, ValueError):
        n = 1
    g = ((_settings.get("img_models") or {}).get("h3v") or {}).get("gpus") or []
    # 新规则：选了几张卡就几个实例；未配置时才用旧 vid_tela_instances
    n = len(g) if g else n
    return max(1, min(2, n))


def _tela_pool_services():
    return ["h3v", "h3v2"][:_tela_pool_size()]


_TELA_POOL = SlotPool(_tela_pool_services)


def _k6_pool_size():
    g = ((_settings.get("img_models") or {}).get("k6") or {}).get("gpus") or []
    return max(1, min(4, len(g) or 1))


def _k6_pool_services():
    return ["k6", "k6b", "k6c", "k6d"][:_k6_pool_size()]


_K6_POOL = SlotPool(_k6_pool_services)


def _video_worker_http(job_id, req, svc_key):
    """Tela / Kandinsky 共用的异步 HTTP 视频接口。"""
    t0 = time.time()
    pool_slot = None
    pool_counted = False
    try:
        if not _model_enabled(svc_key):
            raise RuntimeError(f"模型 {svc_key} 已禁用")
        if not _model_ready(svc_key):
            raise RuntimeError(f"{svc_key} 模型未就绪")
        _video_set(job_id, status="waiting", progress=0)
        with _admit(_target_for(svc_key, "direct")):
            with _image_session():
                _stop_comfy()
                _video_set(job_id, status="starting", progress=0)
                if svc_key == "h3v":
                    # Tela 池：每个实例独占一张卡；整机只保留池内服务
                    pool_slot = _TELA_POOL.acquire(what="Tela 实例",
                                                   match=_img_pool_slot_match())
                    work_svc = pool_slot
                elif svc_key == "k6":
                    # k6 多实例：每张卡一个进程
                    pool_slot = _K6_POOL.acquire(what="Kandinsky6 实例",
                                                 match=_img_pool_slot_match())
                    work_svc = pool_slot
                else:
                    work_svc = svc_key
                    acquire_model(work_svc)
                try:
                    _video_set(job_id, svc=work_svc)
                    if pool_slot:
                        pool_svcs = (_tela_pool_services() if svc_key == "h3v"
                                     else _k6_pool_services())
                        keep = set(pool_svcs) | {work_svc}
                        for k in SERVICES:
                            if k not in keep:
                                stop_service(k)
                        start_service(work_svc)
                        _img_group_bind_ctx(work_svc)
                        with _cond:
                            _state["loaded"] = ("h3v" if svc_key == "h3v"
                                                else "k6")
                            _state["active"] += 1
                        pool_counted = True
                    port = SERVICES[work_svc]["port"]
                    hdr = None
                    if work_svc in ("k6", "k6b", "k6c", "k6d"):
                        # 发令牌前确认实例只监听回环且健康接口校验通过
                        if not (_k6_loopback_ok(SERVICES[work_svc]["port"])
                                and _k6_proc_ok(work_svc,
                                                SERVICES[work_svc]["port"])
                                and _k6_health_ok(SERVICES[work_svc]["port"])):
                            raise RuntimeError(
                                f"{work_svc} 未通过回环/令牌校验，拒绝发送 K6 token")
                        hdr = {"X-K6-Token": SERVICES["k6"]["env"]["K6_TOKEN"]}
                    payload = {"prompt": req.prompt, "size": req.size,
                               "audio": req.audio}
                    if work_svc in ("k6", "k6b", "k6c", "k6d"):
                        payload["seconds"] = float(req.seconds)
                    elif req.frames:
                        payload["frames"] = int(req.frames)
                    else:
                        payload["seconds"] = float(req.seconds)
                    if req.seed is not None:
                        payload["seed"] = int(req.seed)
                    if work_svc in ("h3v", "h3v2") and req.steps is not None:
                        # Tela（h3v 池）支持 steps，官方 POST /v1/videos 接受该字段
                        payload["steps"] = int(req.steps)
                    r = http_post(f"http://127.0.0.1:{port}/v1/videos",
                                  payload, timeout=120, headers=hdr)
                    vid = r.get("id")
                    if not vid:
                        raise RuntimeError("视频服务未返回任务 ID")
                    _video_set(job_id, status="running", tela_id=vid,
                               progress=0)
                    _tmo = _video_timeout_s()
                    deadline = (time.time() + _tmo) if _tmo > 0 else None
                    st = {}
                    while deadline is None or time.time() < deadline:
                        time.sleep(2)
                        with _VIDEO_JOBS_LOCK:
                            _cur = _VIDEO_JOBS.get(job_id)
                        if not _cur or _cur.get("status") == "cancelled":
                            raise RuntimeError("任务已取消")
                        st = _video_get_json(
                            f"http://127.0.0.1:{port}/v1/videos/{vid}",
                            timeout=15, headers=hdr)
                        status = (st.get("status") or "").lower()
                        prog = int(st.get("progress") or 0)
                        _video_set(job_id, status="running",
                                   progress=max(0, min(100, prog)))
                        if status == "completed":
                            break
                        if status == "failed":
                            err = st.get("error")
                            msg = err.get("message") if isinstance(err, dict) else err
                            raise RuntimeError(msg or "视频生成失败")
                    else:
                        raise RuntimeError(f"视频生成超时（{_tmo}s）")
                    with _VIDEO_JOBS_LOCK:
                        store = bool((_VIDEO_JOBS.get(job_id) or {}).get("store", True))
                    name = (f"vid_{job_id}.mp4" if store
                            else f"tmp_api_vid_{job_id}.mp4")
                    out_path = os.path.join(VIDEO_DIR, name)
                    _video_download(
                        f"http://127.0.0.1:{port}/v1/videos/{vid}/content",
                        out_path, timeout=300, headers=hdr)
                    if not store:
                        _api_temp_add(out_path)
                    try:
                        req_del = urllib.request.Request(
                            f"http://127.0.0.1:{port}/v1/videos/{vid}",
                            method="DELETE", headers=hdr or {})
                        urllib.request.urlopen(req_del, timeout=10).read()
                    except Exception:
                        pass
                    meta = (st.get("tela") or {})
                    _video_set(job_id, status="completed", progress=100,
                               file=name, url=f"/video/{name}",
                               duration=round(time.time() - t0, 1),
                               bytes=os.path.getsize(out_path),
                               tela=meta)
                    if store:
                        with _VIDEO_JOBS_LOCK:
                            job = dict(_VIDEO_JOBS.get(job_id) or {})
                        if job:
                            _video_write_meta(job)
                finally:
                    _video_set(job_id, svc=None)
                    if pool_slot:
                        if pool_counted:
                            with _cond:
                                _state["active"] = max(0, _state["active"] - 1)
                                _cond.notify_all()
                        if svc_key == "h3v":
                            _TELA_POOL.release(pool_slot)
                        else:
                            _K6_POOL.release(pool_slot)
                    else:
                        release_model()
    except Exception as e:
        logger.exception("视频任务失败: %s", job_id)
        _video_set(job_id, status="failed", error=str(e)[:500],
                   duration=round(time.time() - t0, 1))


def _video_public(job):
    out = {k: job.get(k) for k in
           ("id", "model", "status", "progress", "prompt", "size", "seconds",
            "frames", "steps", "audio", "seed", "created", "file", "url",
            "duration", "bytes", "error", "tela")}
    for _k in ("object_id", "objects"):
        if job.get(_k) is not None:
            out[_k] = job.get(_k)
    return out


def _video_clear_placement(job_id):
    """worker 结束后清理内存 job 的 placement 凭据（保留 objects/object_id 等最小信息）。"""
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(job_id)
        if isinstance(job, dict):
            job.pop("placement", None)


def _video_meta_path(name):
    base = os.path.basename(name)
    if not base.endswith(".mp4"):
        return None
    return os.path.join(VIDEO_DIR, base[:-4] + ".json")


def _video_write_meta(job):
    name = job.get("file") or ""
    path = _video_meta_path(name)
    if not path:
        return
    meta = dict(job)
    meta.pop("progress", None)
    meta.pop("error", None)
    meta.pop("placement", None)       # 放置凭据只在请求/adopt/首次注册期间有效
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except Exception:
        logger.warning("视频元数据写入失败: %s", name, exc_info=True)


def _video_read_meta(name):
    path = _video_meta_path(name)
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _video_backfill():
    """把历史 MP4 补进视频库；内存里还有 job 时带上原始 prompt。"""
    try:
        names = [n for n in os.listdir(VIDEO_DIR) if n.endswith(".mp4")]
    except OSError:
        return
    for name in names:
        if name.startswith("tmp_api_"):
            continue
        mp = _video_meta_path(name)
        if mp and os.path.isfile(mp):
            continue
        jid = name[4:-4] if name.startswith("vid_") else name[:-4]
        with _VIDEO_JOBS_LOCK:
            job = dict(_VIDEO_JOBS.get(jid) or {})
        meta = job or {"id": jid, "prompt": "历史测试视频", "size": "",
                       "seconds": None, "audio": "generate",
                       "created": os.path.getmtime(os.path.join(VIDEO_DIR, name)),
                       "status": "completed"}
        meta.update(file=name, url=f"/video/{name}",
                    status="completed", progress=None)
        _video_write_meta(meta)


def _video_owner(apikey, request):
    """视频任务归属：与 _request_identity 同一套校验，Bearer 也归到对应 key。"""
    return _request_identity(request, apikey)


def _request_identity(request, apikey=None):
    """调用方身份：只采用通过校验的凭据，避免用未校验字段伪造 owner。"""
    raw = str(apikey or "").strip()
    if raw:
        try:
            ok, _ = _key_valid(raw)
        except Exception:
            ok = False
        if ok:
            return "key:" + _hash_key(raw)
    if request is not None and _api_key_user(request):
        auth = request.headers.get("authorization") or ""
        return "key:" + _hash_key(auth[7:].strip())
    u = _request_user(request) if request is not None else {}
    return "user:" + str(u.get("id") or u.get("username") or "anonymous")


def _video_can_read(job, apikey, request):
    if not _api_authed(apikey, request):
        return False
    if _is_admin(request):
        return True
    return bool(job.get("owner")) and job.get("owner") == _video_owner(apikey, request)


def _video_download(url, path, max_bytes=512 * 1024 * 1024, timeout=300,
                    headers=None):
    """流式下载 MP4，限制最大字节数，避免把大响应读进内存。"""
    try:
        req = urllib.request.Request(url, headers=headers or {})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            cl = r.headers.get("Content-Length")
            if cl and int(cl) > max_bytes:
                raise RuntimeError("视频文件超过 512MB")
            total = 0
            with open(path, "wb") as f:
                while True:
                    b = r.read(1024 * 1024)
                    if not b:
                        break
                    total += len(b)
                    if total > max_bytes:
                        raise RuntimeError("视频文件超过 512MB")
                    f.write(b)
        return total
    except Exception:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise


@app.post("/api/video/generations")
def api_video_generations(req: VideoReq, request: Request):
    with _img_placement_guard(request, "VID"):
        return _api_video_generations_impl(req, request)


def _api_video_generations_impl(req: VideoReq, request: Request):
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    try:
        clen = int(request.headers.get("content-length") or 0)
    except ValueError:
        clen = 0
    if clen > 65536:
        raise HTTPException(413, "请求体过大")
    vmodel = (req.model or "tela").strip().lower()
    if vmodel not in ("tela", "raylight", "k6"):
        raise HTTPException(400, "model 只能是 tela/raylight/k6")
    svc_key = {"tela": "h3v", "raylight": "h3ray", "k6": "k6"}[vmodel]
    if not _model_enabled(svc_key):
        raise HTTPException(403, f"模型 {svc_key} 已禁用")
    if not _model_ready(svc_key):
        raise HTTPException(503, f"{svc_key} 模型未就绪")
    raw_prompt = req.prompt or ""
    if len(raw_prompt) > 8000:
        raise HTTPException(400, "prompt 过长")
    prompt = raw_prompt.strip()
    if not prompt:
        raise HTTPException(400, "prompt 不能为空")
    if len(prompt) > 6000:
        raise HTTPException(400, "prompt 不能超过 6000 字")
    m = re.fullmatch(r"(\d{2,5})x(\d{2,5})", (req.size or "").strip())
    if not m:
        raise HTTPException(400, "size 必须是 宽x高")
    w, h = int(m.group(1)), int(m.group(2))
    if not (480 <= w <= 2048 and 480 <= h <= 2048):
        raise HTTPException(400, "视频宽高需在 480~2048（最小分辨率 480）")
    if req.frames is not None:
        req.frames = int(req.frames)
        if not (5 <= req.frames <= 481):
            raise HTTPException(400, "frames 需在 5~481")
        frames_est = req.frames
    else:
        frames_est = int(math.ceil(float(req.seconds) * 24))
    # 规范化为秒；Raylight 只按 seconds 执行，必须独立校验上限，
    # 否则传 frames 时 seconds 会绕过校验直接进入工作流
    secs = frames_est / 24.0 if req.frames is not None else float(req.seconds)
    if not (1 <= secs <= 15) and (vmodel == "raylight" or req.frames is None):
        raise HTTPException(400, "seconds 需在 1~15")
    if vmodel == "k6" and req.frames is not None:
        raise HTTPException(400, "Kandinsky 6 只支持 seconds，不支持 frames")
    if vmodel == "k6" and not (1 <= secs <= 5):
        raise HTTPException(400, "Kandinsky 6 支持 1~5 秒")
    if w * h * max(1, frames_est) > 400_000_000:
        raise HTTPException(400, "分辨率×帧数过大")
    audio = (req.audio or "generate").lower()
    if audio not in ("generate", "none", "forced"):
        raise HTTPException(400, "audio 只能是 generate/none/forced")
    if req.steps is not None:
        req.steps = int(req.steps)
        if not (4 <= req.steps <= 30):
            raise HTTPException(400, "steps 需在 4~30")
    # 只把校验后的值传给 worker
    req.prompt = prompt
    req.size = f"{w}x{h}"
    req.audio = audio
    req.seconds = secs
    if req.seed is not None:
        req.seed = int(req.seed)
    # 先完成不依赖 placement 的内存元数据计算，避免 handoff 后、try 前抛异常泄漏引用
    jid = uuid.uuid4().hex[:12]
    api_call = bool(req.apikey) or bool(_api_key_user(request))
    store = (not api_call) or _api_store("video")
    # placement：输入全部校验后再 adopt；租约引用移交给 worker 线程（跨请求边界）
    _pctx = _img_placement_ensure(request, "VID", svc_key, backend="direct",
                                  handoff=True)
    try:
        with _VIDEO_JOBS_LOCK:
            _VIDEO_JOBS[jid] = {"id": jid, "model": vmodel,
                                "status": "queued", "progress": 0,
                                "store": store,
                                "prompt": prompt, "size": f"{w}x{h}",
                                "seconds": req.seconds, "frames": req.frames,
                                # Tela 未传 steps 时服务端走默认 6 步；传了则按请求记录
                                "steps": (6 if vmodel == "tela" and req.steps is None
                                          else req.steps),
                                "audio": audio, "seed": req.seed,
                                "owner": _video_owner(req.apikey, request),
                                "created": time.time()}
            if _pctx is not None:
                _VIDEO_JOBS[jid]["placement"] = _pctx
        if _pctx is not None:
            # 内存 job 必须先持久化定位对象再返回成功；失败回滚 job 与租约引用
            video_name = f"vid_{jid}.mp4" if store else None
            obj_reqs = [{"kind": "task", "local_id": jid,
                         "local_path": f"/api/video/jobs/{jid}",
                         "status": "queued"}]
            if video_name:
                obj_reqs.append({"kind": "video", "local_id": video_name,
                                 "local_path": f"/video/{video_name}",
                                 "status": "queued"})
            reg = _node_objects_register(_pctx, obj_reqs)
            ids = {kind: item["object_id"]
                   for (kind, _lid), item in reg.items()}
            with _VIDEO_JOBS_LOCK:
                job = _VIDEO_JOBS.get(jid)
                if job is not None:
                    job["objects"] = ids
                    if ids.get("task"):
                        job["object_id"] = ids["task"]
        threading.Thread(target=_video_worker, args=(jid, req),
                         daemon=True).start()
    except BaseException:
        # 任务登记/线程启动失败：回滚 job 与 移交的租约引用，不能留下无主的 held 租约
        with _VIDEO_JOBS_LOCK:
            _VIDEO_JOBS.pop(jid, None)
        if _pctx is not None:
            _img_group_release_ref(_pctx.get("lease_id"))
        raise
    with _VIDEO_JOBS_LOCK:
        return _video_public(_VIDEO_JOBS[jid])


@app.post("/api/video/jobs/{job_id}/cancel")
def api_video_cancel(job_id: str, request: Request,
                     req: Optional[dict] = None):
    """停止视频任务：只允许停止排队/运行中的任务。"""
    apikey = (req or {}).get("apikey") if isinstance(req, dict) else None
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "任务不存在")
        if not _video_can_read(job, apikey, request):
            raise HTTPException(401, "需要登录或 API Key")
        if job.get("status") not in ("queued", "running"):
            raise HTTPException(409, "任务已结束，无法停止")
        job["status"] = "cancelled"
        job["error"] = "用户已停止"
        model = job.get("model", "tela")
        svc = job.get("svc")
        pid = job.get("tela_id")
    try:
        if model == "raylight" and pid:
            # 只中断正在执行的那条 prompt，避免误伤后续任务
            port = SERVICES["h3ray"]["port"]
            try:
                q = _video_get_json(f"http://127.0.0.1:{port}/queue", timeout=5)
                running = [x[1] for x in (q.get("queue_running") or [])
                           if isinstance(x, list) and len(x) > 1]
                if running and running[0] != pid:
                    running = []
            except Exception:
                running = [pid]
            if running:
                http_post(f"http://127.0.0.1:{port}/interrupt", {}, timeout=10)
        elif svc and svc_alive(svc):
            stop_service(svc)
    except Exception:
        logger.warning("停止视频后端失败: %s", job_id, exc_info=True)
    return {"ok": True, "id": job_id, "status": "cancelled"}


@app.get("/api/video/jobs/{job_id}")
def api_video_job(job_id: str, request: Request,
                  apikey: Optional[str] = None):
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "任务不存在")
        if not _video_can_read(job, apikey, request):
            raise HTTPException(401, "需要登录或 API Key")
        return _video_public(job)


@app.get("/api/video/jobs/{job_id}/content")
def api_video_content(job_id: str, request: Request,
                      apikey: Optional[str] = None):
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "任务不存在")
        if not _video_can_read(job, apikey, request):
            raise HTTPException(401, "需要登录或 API Key")
        name = job.get("file")
        status = job.get("status")
    if status != "completed" or not name:
        raise HTTPException(409, "视频尚未完成")
    path = os.path.join(VIDEO_DIR, os.path.basename(name))
    if not os.path.isfile(path):
        raise HTTPException(404, "视频文件不存在")
    return FileResponse(path, media_type="video/mp4",
                        filename=os.path.basename(name))


@app.get("/video/{filename}")
def serve_video(filename: str, request: Request,
                apikey: Optional[str] = None):
    name = os.path.basename(filename or "")
    if not name or name != filename or not name.endswith(".mp4"):
        raise HTTPException(404, "视频不存在")
    with _VIDEO_JOBS_LOCK:
        job = next((j for j in _VIDEO_JOBS.values()
                    if j.get("file") == name), None)
        if not job:
            meta = _video_read_meta(name)
            if meta:
                job = meta
        if not job or not _video_can_read(job, apikey, request):
            raise HTTPException(401, "需要登录或 API Key")
    path = os.path.join(VIDEO_DIR, name)
    if not os.path.isfile(path):
        raise HTTPException(404, "视频不存在")
    return FileResponse(path, media_type="video/mp4")


def _video_library_items(limit=100):
    """本机视频库列表（不按 owner 过滤；调用方负责权限）。"""
    _video_backfill()
    out = []
    try:
        names = [n for n in os.listdir(VIDEO_DIR) if n.endswith(".mp4")]
    except OSError:
        names = []
    for name in names:
        if name.startswith("tmp_api_"):
            continue
        meta = _video_read_meta(name)
        if not meta:
            continue
        out.append({"id": meta.get("id") or name[4:-4],
                    "file": name, "url": f"/video/{name}",
                    "prompt": meta.get("prompt") or "",
                    "size": meta.get("size") or "",
                    "seconds": meta.get("seconds"),
                    "frames": meta.get("frames"),
                    "audio": meta.get("audio") or "generate",
                    "model": meta.get("model") or "tela",
                    "seed": meta.get("seed"),
                    "created": meta.get("created") or 0,
                    "duration": meta.get("duration")})
    out.sort(key=lambda x: x.get("created") or 0, reverse=True)
    limit = max(1, min(500, int(limit or 100)))
    return out[:limit]


@app.get("/api/video/library")
def api_video_library(request: Request, apikey: Optional[str] = None,
                      limit: int = 100):
    if not _api_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    admin = _is_admin(request)
    ident = _video_owner(apikey, request)
    out = _video_library_items(limit)
    if not admin:
        out = [v for v in _video_library_items(500)
               if (_video_read_meta(v["file"]) or {}).get("owner") == ident][:max(1, min(200, int(limit or 100)))]
    return {"ok": True, "videos": out}


def _internal_node_auth(request):
    """内部接口：节点必须显式带正确 node token；中心/单机要求管理员。"""
    if APP_ROLE == "node":
        got = (request.headers.get("x-node-token") or "").strip()
        if not NODE_TOKEN or not hmac.compare_digest(got, NODE_TOKEN):
            raise HTTPException(401, "unauthorized")
        return
    _require_admin(request)


@app.get("/api/internal/video/library")
def api_internal_video_library(request: Request):
    _internal_node_auth(request)
    return {"ok": True, "videos": _video_library_items(500)}


@app.post("/api/internal/video/delete/{video_id}")
def api_internal_video_delete(video_id: str, request: Request):
    """内部/管理员：删除本机视频（不做 owner 过滤）。"""
    _internal_node_auth(request)
    if not re.fullmatch(r"[A-Za-z0-9]{1,64}", video_id or ""):
        raise HTTPException(400, "video_id 非法")
    name = f"vid_{video_id}.mp4"
    path = os.path.join(VIDEO_DIR, name)
    if not os.path.isfile(path):
        raise HTTPException(404, "视频不存在")
    for pth in (path, _video_meta_path(name)):
        try:
            os.remove(pth)
        except OSError:
            pass
    return {"ok": True}


@app.post("/api/internal/video/clear")
def api_internal_video_clear(request: Request):
    """内部/管理员：清空本机视频库（物理删除）。"""
    _internal_node_auth(request)
    removed = 0
    try:
        names = os.listdir(VIDEO_DIR)
    except OSError:
        names = []
    for fn in names:
        if not (fn.startswith("vid_") and
                (fn.endswith(".mp4") or fn.endswith(".json"))):
            continue
        try:
            os.remove(os.path.join(VIDEO_DIR, fn))
            removed += 1
        except OSError:
            pass
    return {"ok": True, "removed": removed}


@app.get("/api/internal/video/file/{filename}")
def api_internal_video_file(filename: str, request: Request):
    """内部/管理员：直接读视频文件，不做 owner 过滤。"""
    _internal_node_auth(request)
    name = os.path.basename(filename or "")
    if not name or name != filename or not name.endswith(".mp4"):
        raise HTTPException(404, "视频不存在")
    path = os.path.join(VIDEO_DIR, name)
    if not os.path.isfile(path):
        raise HTTPException(404, "视频不存在")
    return FileResponse(path, media_type="video/mp4", filename=name)


@app.delete("/api/video/library/{video_id}")
def api_video_library_delete(video_id: str, request: Request,
                             apikey: Optional[str] = None):
    if not _api_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    if not re.fullmatch(r"[A-Za-z0-9]{1,64}", video_id or ""):
        raise HTTPException(400, "video_id 非法")
    name = f"vid_{video_id}.mp4"
    meta_path = _video_meta_path(name)
    meta = _video_read_meta(name)
    if not os.path.isfile(os.path.join(VIDEO_DIR, name)):
        raise HTTPException(404, "视频不存在")
    if not _is_admin(request) and meta.get("owner") != _video_owner(apikey, request):
        raise HTTPException(403, "无权删除该视频")
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(video_id)
        if job and job.get("status") in ("queued", "running"):
            raise HTTPException(409, "视频正在生成，不能删除")
        _VIDEO_JOBS.pop(video_id, None)
    for p in (os.path.join(VIDEO_DIR, name), meta_path):
        try:
            if p:
                os.unlink(p)
        except OSError:
            pass
    return {"ok": True}

class VideoLibraryBatchReq(BaseModel):
    ids: List[str] = []
    apikey: Optional[str] = None


def _video_library_delete_one(video_id, request, apikey):
    if not re.fullmatch(r"[A-Za-z0-9]{1,64}", video_id or ""):
        return False
    name = f"vid_{video_id}.mp4"
    meta_path = _video_meta_path(name)
    meta = _video_read_meta(name)
    path = os.path.join(VIDEO_DIR, name)
    if not os.path.isfile(path):
        return False
    if not _is_admin(request) and meta.get("owner") != _video_owner(apikey, request):
        raise HTTPException(403, f"无权删除: {video_id}")
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(video_id)
        if job and job.get("status") in ("queued", "running"):
            raise HTTPException(409, f"视频正在生成: {video_id}")
        _VIDEO_JOBS.pop(video_id, None)
    for pth in (path, meta_path):
        try:
            if pth:
                os.unlink(pth)
        except OSError:
            pass
    return True


@app.post("/api/video/library/batch-delete")
def api_video_library_batch_delete(req: VideoLibraryBatchReq, request: Request):
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    ids = list(dict.fromkeys(req.ids or []))[:200]
    deleted = 0
    for vid in ids:
        if _video_library_delete_one(vid, request, req.apikey):
            deleted += 1
    return {"ok": True, "deleted": deleted}


@app.post("/api/video/library/clear")
def api_video_library_clear(request: Request):
    _require_admin(request)
    deleted = 0
    try:
        names = [n for n in os.listdir(VIDEO_DIR) if n.endswith(".mp4")]
    except OSError:
        names = []
    for name in names:
        if not name.startswith("vid_"):
            continue
        vid = name[4:-4]
        try:
            if _video_library_delete_one(vid, request, None):
                deleted += 1
        except HTTPException:
            continue
    return {"ok": True, "deleted": deleted}


def _gpu_label(model_key):
    """卡片上的 GPU 文案：按 settings.img_models 的 gpus 动态生成。"""
    spec = MODELS.get(model_key) or {}
    gpus = (_settings.get("img_models", {}).get(model_key) or {}).get("gpus") or []
    try:
        gpus = [int(g) for g in gpus]
    except (TypeError, ValueError):
        gpus = []
    if spec.get("comfy_only"):
        vis = _comfy_visible_gpus()
        return "ComfyUI · " + ("GPU" + "+".join(str(g) for g in vis))
    if not gpus:
        return "未配置 GPU"
    txt = "GPU" + "+".join(str(g) for g in gpus)
    if _req_backend(None) == "comfy":
        return "ComfyUI · " + txt
    return txt + ("（单卡）" if len(gpus) == 1 else "")


@app.get("/api/models")
def api_models():
    out = []
    for k, v in MODELS.items():
        if v.get("hidden"):
            continue
        out.append({"key": k, "label": v["label"], "default_size": list(v["size"]),
                    "max_size": v.get("max_size"), "note": v["note"],
                    "gpus": _gpu_label(k), "ready": _model_ready(k),
                    "enabled": _model_enabled(k)})
    return out


@app.post("/api/compare")
def api_compare(req: CompareReq, request: Request):
    # 多模型对比需要每个模型各自的 placement 组，单个 placement 无法覆盖：明确未接单拒绝
    _img_reject_unhandled_placement(request, "多模型对比暂不支持单个 placement")
    if len(req.models) > len(MODELS):
        raise HTTPException(400, f"模型数量超过上限（{len(MODELS)}）")
    disabled = [m for m in req.models if m in MODELS and not _model_enabled(m)]
    # 去重并保持顺序：防止重复模型占用多个队列名额/线程
    keys = list(dict.fromkeys(
        m for m in req.models if m in MODELS and _model_enabled(m)))
    if not keys:
        raise HTTPException(403, {"error": "未选择启用中的模型",
                                  "disabled": disabled})
    skipped = [k for k in keys if not _model_ready(k)]
    keys = [k for k in keys if k not in skipped]
    if not keys:
        raise HTTPException(503, {"error": "所选模型均未就绪", "skipped": skipped,
                                  "disabled": disabled})
    job_id = uuid.uuid4().hex[:12]
    with _lock:
        _jobs[job_id] = {"id": job_id, "status": "running", "prompt": req.prompt,
                         "models": keys, "results": [], "created": time.time(),
                         "skipped": skipped}
    seed = req.seed if req.seed is not None else 42
    threading.Thread(target=run_job, daemon=True,
                     args=(job_id, req.prompt, keys, req.width, req.height, seed,
                           _req_backend(getattr(req, "backend", None)))).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str):
    j = _jobs.get(job_id)
    if not j:
        conn = db(readonly=True)
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        conn.close()
        if not row:
            raise HTTPException(404, "job not found")
        status = row[5] if len(row) > 5 and row[5] else "done"
        return {"id": row[0], "prompt": row[1], "models": json.loads(row[2]),
                "created": row[3], "results": json.loads(row[4]),
                "status": status, "project": row[6] if len(row) > 6 else None}
    return j


class LaunchReq(BaseModel):
    model: str


@app.post("/api/launch")
def api_launch(req: LaunchReq):
    if req.model not in MODELS:
        raise HTTPException(400, "未知模型")
    if not _model_enabled(req.model):
        raise HTTPException(403, {"error": f"模型 {req.model} 已禁用"})
    if not _model_ready(req.model):
        raise HTTPException(503, {"error": f"模型 {req.model} 尚未就绪",
                                  "hint": "权重或服务配置未完成"})
    spec = MODELS[req.model]
    ww, wh = spec.get("warm", (640, 640))
    threading.Thread(target=run_model, daemon=True,
                     args=(req.model, "warmup", ww, wh, 1)).start()
    return {"status": "launching", "model": req.model, "size": f"{ww}x{wh}"}


_gpu_cache = {"t": 0, "data": None}


@app.get("/api/gpu")
def api_gpu():
    import subprocess
    now = time.time()
    if _gpu_cache["data"] is not None and now - _gpu_cache["t"] < 2:
        return _gpu_cache["data"]
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,power.draw,power.limit,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip()
        rows = []
        for line in out.split("\n"):
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 7:
                rows.append({"index": int(parts[0]), "used": int(parts[1]), "total": int(parts[2]),
                             "power_draw": int(float(parts[3])), "power_limit": int(float(parts[4])),
                             "temp": int(parts[5]), "sm": int(parts[6].rstrip("%"))})
        _gpu_cache["t"] = now
        _gpu_cache["data"] = rows
        return rows
    except Exception:
        return []


# ==================== 多服务器（server-first） ====================
_SERVER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
try:
    _GPU_CACHE_MAX_S = max(60, int(
        os.environ.get("CLUSTER_GPU_CACHE_MAX_S", "86400")))
except (TypeError, ValueError):
    _GPU_CACHE_MAX_S = 86400


def _servers_cfg():
    v = _settings.get("servers")
    return v if isinstance(v, list) else []


def _save_servers(lst):
    _settings["servers"] = lst
    _save_settings()


_DOMAINS = ("IMG", "VID", "TTS", "ASR", "OCR", "PADDLEOCR")


def _local_domain_on(k):
    d = _settings.get("local_domains")
    if isinstance(d, dict) and k in d:
        return bool(d.get(k))
    return True


_MODEL_ENABLED_KEYS = tuple(IMG_MODELS) + ("flux2klein", "nemotron")

_CLUSTER_MODEL_DOMAINS = {
    "IMG": tuple(m for m in IMG_MODELS if m not in ("h3v", "h3ray")),
    "VID": ("h3v", "h3ray", "k6"),
    "TTS": TTS_CFG_MODELS,
    "ASR": ASR_CFG_MODELS,
}

_CLUSTER_OCR_MODEL_DOMAINS = {
    "OCR": ("mineru",),
    "PADDLEOCR": ("vl", "v6"),
}


def _server_cfg_by_id(sid):
    for s in _servers_cfg():
        if isinstance(s, dict) and str(s.get("id") or "") == str(sid):
            return s
    return None


def _agent_gpu_indices(st):
    out = set()
    for g in ((st or {}).get("gpus") or []):
        if isinstance(g, dict) and g.get("index") is not None:
            try:
                out.add(int(g["index"]))
            except (TypeError, ValueError):
                pass
    return sorted(out)


def _server_managed_gpus(s):
    """该服务器可选 GPU = 节点实际 GPU − 操作者保留卡。

    实时 Agent 上报优先；离线时只允许用“启用服务器 + 未过期”的缓存做预配。
    租约路径不使用缓存（见 _cluster_managed）。
    """
    sid = str((s or {}).get("id") or "")
    if not (s or {}).get("enabled", True):
        return []
    if sid == "local":
        try:
            actual = sorted(int(g) for g in _gpu_indices())
        except Exception:
            return []
    else:
        raw = _agent_status_raw(sid)
        st = _agent_status_get(sid, s)
        if raw.get("online") and not st:
            return []
        actual = _agent_gpu_indices(st)
        if (st or {}).get("online"):
            # Agent 在线：以实时结果为准，哪怕报告 0 张卡，也不能用旧缓存翻盘
            pass
        else:
            if (not (s or {}).get("enabled", True)):
                return []
            try:
                ts = float((s or {}).get("gpus_cached_at") or 0)
            except (TypeError, ValueError):
                ts = 0.0
            now = time.time()
            if (not ts or ts > now + 300
                    or now - ts > _GPU_CACHE_MAX_S):
                return []
            cached = (s or {}).get("gpus_cached") or []
            for g in cached:
                try:
                    gi = int(g)
                except (TypeError, ValueError):
                    continue
                if gi >= 0 and gi not in actual:
                    actual.append(gi)
            actual.sort()
    reserved = set()
    for g in ((s or {}).get("reserved_gpus") or []):
        try:
            reserved.add(int(g))
        except (TypeError, ValueError):
            continue
    return [g for g in actual if g not in reserved]


def _server_config_epoch(s):
    e = str((s or {}).get("config_epoch") or "")
    if e:
        return e
    # 旧服务器没有 epoch：用确定值兜底，避免中心重启后 epoch 漂移导致节点重放
    sid = str((s or {}).get("id") or "")
    return hashlib.sha256(("aster-config-epoch:" + sid).encode()
                          ).hexdigest()[:12]


def _server_config_revision(s):
    try:
        return max(0, int((s or {}).get("config_revision") or 0))
    except (TypeError, ValueError):
        return 0


def _clean_cluster_models(domain, raw, allowed_gpus, legacy_enabled=None,
                          existing_models=None):
    """中心侧校验某域的整表配置（不合并中心本机 settings）。

    标准模型行统一包含显式布尔 enabled：
    - IMG/VID 缺省时兼容旧 domain.model_enabled 或旧行 enabled，否则 false；
    - OCR/PADDLEOCR 缺省 false（既有清洗器）；
    - TTS/ASR 新保存必须显式布尔 enabled，旧配置仅在读取/下发时迁移显示。
    """
    if not isinstance(raw, dict):
        raise HTTPException(400, "models 需为对象")
    allowed_keys = _CLUSTER_MODEL_DOMAINS.get(domain)
    if allowed_keys is None:
        allowed_keys = _CLUSTER_OCR_MODEL_DOMAINS.get(domain)
    if allowed_keys is None:
        raise HTTPException(400, f"{domain} 不支持下发模型表")
    for m in raw:
        if m not in allowed_keys:
            raise HTTPException(400, f"{domain}: 不支持的模型 {m}")
    if not raw:
        return {}
    if not allowed_gpus:
        raise HTTPException(
            400, "该服务器暂无受管 GPU 信息（Agent 未上报/离线），无法配置")
    if domain in _CLUSTER_OCR_MODEL_DOMAINS:
        return _clean_cluster_ocr_models(domain, raw, allowed_gpus)
    if domain in ("IMG", "VID"):
        for m, cfg in raw.items():
            if cfg is not None and not isinstance(cfg, dict):
                raise HTTPException(400, f"{domain}.{m}: 配置需为对象")
            if isinstance(cfg, dict) and "enabled" in cfg \
                    and not isinstance(cfg.get("enabled"), bool):
                raise HTTPException(400, f"{domain}.{m}: enabled 需为布尔值")
        out = _clean_img_models(raw, allowed_gpus=allowed_gpus)
        for m, cfg in raw.items():
            if (cfg or {}).get("gpus") and m not in out:
                raise HTTPException(
                    400, f"{domain}.{m}: GPU 不在该服务器受管范围")
        existing = existing_models if isinstance(existing_models, dict) else {}
        legacy = legacy_enabled if isinstance(legacy_enabled, dict) else {}
        for m, item in out.items():
            raw_cfg = raw.get(m) if isinstance(raw.get(m), dict) else {}
            if isinstance(raw_cfg.get("enabled"), bool):
                item["enabled"] = raw_cfg["enabled"]
            elif m in legacy:
                item["enabled"] = bool(legacy[m])
            else:
                old_row = existing.get(m)
                if isinstance(old_row, dict):
                    if isinstance(old_row.get("enabled"), bool):
                        item["enabled"] = old_row["enabled"]
                    else:
                        # 旧配置已有行无 enabled：保留旧有效语义（启用）
                        item["enabled"] = True
                else:
                    item["enabled"] = False
        return out
    if domain == "TTS":
        for m, cfg in raw.items():
            if not isinstance(cfg, dict):
                raise HTTPException(400, f"TTS.{m}: 配置需为对象")
            if not isinstance(cfg.get("enabled"), bool):
                raise HTTPException(
                    400, f"TTS.{m}: 新保存必须显式指定布尔 enabled")
        out = _clean_tts_models(raw, allowed_gpus=allowed_gpus, base={})
        for m, cfg in raw.items():
            if (cfg or {}).get("gpus") and not (out.get(m) or {}).get("gpus"):
                raise HTTPException(
                    400, f"TTS.{m}: GPU 不在该服务器受管范围")
        for m, item in out.items():
            if m in raw and isinstance(raw[m].get("enabled"), bool):
                item["enabled"] = bool(raw[m]["enabled"])
            else:
                item["enabled"] = False
        return out
    for m, cfg in raw.items():
        if not isinstance(cfg, dict):
            raise HTTPException(400, f"ASR.{m}: 配置需为对象")
        if not isinstance(cfg.get("enabled"), bool):
            raise HTTPException(
                400, f"ASR.{m}: 新保存必须显式指定布尔 enabled")
    out = _clean_asr_models(raw, allowed_gpus=allowed_gpus, base={})
    for m, cfg in raw.items():
        if (cfg or {}).get("gpus") and not (out.get(m) or {}).get("gpus"):
            raise HTTPException(400, f"ASR.{m}: GPU 不在该服务器受管范围")
    for m, item in out.items():
        if m in raw and isinstance(raw[m].get("enabled"), bool):
            item["enabled"] = bool(raw[m]["enabled"])
        else:
            item["enabled"] = False
    return out


def _clean_cluster_tts_workers(raw, allowed_gpus):
    if raw == {}:
        return {}
    out = _clean_tts_gpu_workers(raw, allowed_gpus=allowed_gpus)
    for k, v in (raw or {}).items():
        try:
            g, n = int(k), int(v)
        except (TypeError, ValueError):
            continue
        if n > 0 and str(g) not in out:
            raise HTTPException(400, f"TTS GPU {g} 不在该服务器受管范围")
    return out


def _clean_cluster_domain_gpus(domain, raw, allowed_gpus):
    """OCR/PADDLEOCR 首版仅允许选择一张当前可用物理卡。"""
    if not isinstance(raw, list) or len(raw) != 1:
        raise HTTPException(400, f"{domain}.gpus 需为单卡 GPU 编号数组")
    gpu = raw[0]
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise HTTPException(400, f"{domain}.gpus 需为非负整数")
    if gpu not in allowed_gpus:
        if not allowed_gpus:
            raise HTTPException(400, "待节点上报 GPU，且缓存未过期")
        raise HTTPException(400, f"{domain}: GPU {gpu} 不在该服务器受管范围")
    return [gpu]


def _clean_cluster_ocr_models(domain, raw, allowed_gpus):
    out = {}
    allowed = set(allowed_gpus)
    for model, config in raw.items():
        if not isinstance(config, dict):
            raise HTTPException(400, f"{domain}.{model}: 配置需为对象")
        enabled = config.get("enabled", False)
        if not isinstance(enabled, bool):
            raise HTTPException(400, f"{domain}.{model}: enabled 需为布尔值")
        raw_gpus = config.get("gpus")
        if not isinstance(raw_gpus, list) or not raw_gpus:
            raise HTTPException(400, f"{domain}.{model}: gpus 需为非空数组")
        gpus = []
        for gpu in raw_gpus:
            if (isinstance(gpu, bool) or not isinstance(gpu, int)
                    or gpu < 0 or gpu not in allowed):
                raise HTTPException(
                    400, f"{domain}.{model}: GPU {gpu} 不在该服务器受管范围")
            if gpu not in gpus:
                gpus.append(gpu)
        try:
            workers = int(config.get("workers") or 1)
        except (TypeError, ValueError):
            workers = 1
        workers = max(1, min(16, workers))
        per = {}
        raw_per = config.get("workers_map")
        if raw_per is not None and not isinstance(raw_per, dict):
            raise HTTPException(400, f"{domain}.{model}: workers_map 需为对象")
        for gpu, count in (raw_per or {}).items():
            try:
                gpu, count = int(gpu), int(count)
            except (TypeError, ValueError):
                raise HTTPException(400, f"{domain}.{model}: workers_map 非法")
            if gpu not in gpus or count < 1 or count > 16:
                raise HTTPException(400, f"{domain}.{model}: workers_map 非法")
            per[str(gpu)] = count
        if per:
            workers = max(per.values())
        try:
            cards = int(config.get("cards") or len(gpus) or 1)
        except (TypeError, ValueError):
            cards = len(gpus) or 1
        cards = max(1, min(16, cards))
        raw_conc = config.get("concurrency")
        if raw_conc is None or isinstance(raw_conc, bool):
            concurrency = _derive_conc(cards, per, workers, len(gpus), 1)
        else:
            try:
                concurrency = int(raw_conc)
            except (TypeError, ValueError):
                concurrency = 0
            if concurrency <= 0:
                concurrency = _derive_conc(cards, per, workers, len(gpus), 1)
        concurrency = max(1, min(16, concurrency))
        item = {"enabled": enabled, "gpus": sorted(gpus), "workers": workers,
                "cards": cards, "concurrency": concurrency}
        for mem_key in ("mem", "mem_budget_mb"):
            mem_v = config.get(mem_key)
            if isinstance(mem_v, int) and not isinstance(mem_v, bool) and mem_v >= 0:
                item[mem_key] = mem_v
        if per:
            item["workers_map"] = {
                gpu: per[gpu] for gpu in sorted(per, key=int)}
        out[model] = item
    return out


def _cluster_models_have_gpu_config(models):
    if not isinstance(models, dict):
        return bool(models)
    for config in models.values():
        if not isinstance(config, dict):
            continue
        if config.get("gpus"):
            return True
        workers_map = config.get("workers_map")
        if isinstance(workers_map, dict):
            for count in workers_map.values():
                try:
                    if int(count) > 0:
                        return True
                except (TypeError, ValueError):
                    continue
    return False


def _cluster_domains_have_gpu_config(domains):
    if not isinstance(domains, dict):
        return False
    for domain, config in domains.items():
        if domain not in _DOMAINS or not isinstance(config, dict):
            continue
        if config.get("gpus") or _cluster_models_have_gpu_config(
                config.get("models") or {}):
            return True
        workers = config.get("tts_gpu_workers")
        if isinstance(workers, dict):
            for count in workers.values():
                try:
                    if int(count) > 0:
                        return True
                except (TypeError, ValueError):
                    continue
    return False


def _cluster_config_payload(s):
    """只输出 managed 域配置；TTS 非受管标记用于取消节点旧重试。"""
    sid = str((s or {}).get("id") or "")
    doms = {}
    for k, v in ((s or {}).get("domains") or {}).items():
        if not isinstance(v, dict):
            continue
        if k in ("OCR", "PADDLEOCR"):
            item = {"enabled": bool(v.get("enabled"))}
            if isinstance(v.get("api_store"), bool):
                item["api_store"] = v["api_store"]
            if isinstance(v.get("timeout_s"), int):
                item["timeout_s"] = v["timeout_s"]
            if isinstance(v.get("retention_days"), int):
                item["retention_days"] = v["retention_days"]
            if isinstance(v.get("models"), dict):
                models = copy.deepcopy(v["models"])
                for config in models.values():
                    if isinstance(config, dict):
                        config.setdefault("enabled", False)
                item["models"] = models
            else:
                gpus = v.get("gpus")
                if isinstance(gpus, list) and not gpus:
                    item["gpus"] = []
                elif (isinstance(gpus, list) and len(gpus) == 1
                        and not isinstance(gpus[0], bool)
                        and isinstance(gpus[0], int) and gpus[0] >= 0):
                    item["gpus"] = [gpus[0]]
            doms[str(k)] = item
            continue
        if k not in _CLUSTER_MODEL_DOMAINS:
            continue
        if not v.get("managed"):
            if k == "TTS":
                doms[str(k)] = {"managed": False}
            continue
        raw_models = (v.get("models") if isinstance(v.get("models"), dict)
                      else {})
        eff_models = {}
        try:
            eff_models = {row["model"]: row
                          for row in placement.effective_models(s, k)}
        except Exception:
            eff_models = {}
        models_payload = copy.deepcopy(raw_models)
        for m, cfg in models_payload.items():
            if not isinstance(cfg, dict):
                continue
            row = eff_models.get(m)
            if row is not None:
                cfg["enabled"] = bool(row.get("enabled"))
            elif k in ("OCR", "PADDLEOCR"):
                cfg.setdefault("enabled", False)
            elif "enabled" not in cfg:
                cfg["enabled"] = False
        item = {"enabled": bool(v.get("enabled")),
                "models": models_payload}
        if isinstance(v.get("fallback"), str) and v.get("fallback"):
            item["fallback"] = v["fallback"]
        if k == "TTS" and isinstance(v.get("tts_gpu_workers"), dict):
            tw = {}
            for g, n in v["tts_gpu_workers"].items():
                try:
                    gi, ni = int(g), int(n)
                except (TypeError, ValueError):
                    continue
                if gi >= 0 and ni > 0:
                    tw[str(gi)] = ni
            item["tts_gpu_workers"] = tw
        if isinstance(v.get("api_store"), bool):
            item["api_store"] = v["api_store"]
        if k == "IMG":
            me = {}
            if isinstance(v.get("model_enabled"), dict):
                me = {mm: bool(mv) for mm, mv in v["model_enabled"].items()
                      if mm in _MODEL_ENABLED_KEYS}
            for mm, cfg in models_payload.items():
                if (isinstance(cfg, dict)
                        and isinstance(cfg.get("enabled"), bool)
                        and mm in _MODEL_ENABLED_KEYS):
                    me[mm] = bool(cfg["enabled"])
            if me or isinstance(v.get("model_enabled"), dict) or models_payload:
                item["model_enabled"] = me
        if isinstance(v.get("retention_days"), int):
            item["retention_days"] = v["retention_days"]
        if isinstance(v.get("timeout_s"), int):
            item["timeout_s"] = v["timeout_s"]
        if k == "VID" and isinstance(v.get("video_timeout_s"), int):
            item["video_timeout_s"] = v["video_timeout_s"]
        doms[str(k)] = item
    return {"server_id": sid,
            "epoch": _server_config_epoch(s),
            "revision": _server_config_revision(s),
            "domains": doms}


def _domain_state():
    """本机四域状态：stopped / loading / ready / busy（仅供 UI 展示）。"""
    out = {}
    # IMG
    try:
        img_active = int(_state.get("active") or 0)
        snap = _sched.snapshot() if _sched is not None else {}
        tg = (snap or {}).get("targets") or {}
        tgt_active = sum(int((v or {}).get("active") or 0)
                         for t, v in tg.items()
                         if str(t).startswith(("direct:", "comfy:")))
    except Exception:
        img_active = tgt_active = 0
    if img_active > 0 or tgt_active > 0 or int(_state.get("image_pending") or 0) > 0:
        out["IMG"] = "busy"
    elif _state.get("switching"):
        out["IMG"] = "loading"
    elif _state.get("loaded") or _state.get("comfy_loaded"):
        out["IMG"] = "ready"
    else:
        out["IMG"] = "stopped"
    # VID
    try:
        sts = [str((j or {}).get("status") or "") for j in _VIDEO_JOBS.values()]
    except Exception:
        sts = []
    if any(x == "running" for x in sts):
        out["VID"] = "busy"
    elif any(x in ("waiting", "starting", "queued") for x in sts):
        out["VID"] = "loading"
    elif any(_svc_alive_cached(k) for k in ("h3v", "h3v2", "h3ray", "k6")):
        out["VID"] = "ready"
    else:
        out["VID"] = "stopped"
    # TTS（网关队列快照）
    q = _gateway_queue_snapshot()
    if q:
        tg = q.get("targets") or {}
        act = sum(int((v or {}).get("active") or 0) for v in tg.values())
        loading = int(q.get("loading_total") or 0)
        if act > 0:
            out["TTS"] = "busy"
        elif loading > 0:
            out["TTS"] = "loading"
        elif q.get("hot"):
            out["TTS"] = "ready"
        else:
            out["TTS"] = "stopped"
    else:
        out["TTS"] = "stopped"
    # ASR（网关模型状态；无 active 计数，loaded 视为就绪）
    try:
        rq = urllib.request.Request(ASR_GATEWAY_URL + "/api/models")
        with urllib.request.urlopen(rq, timeout=2) as r:
            ms = (json.loads(r.read().decode("utf-8")).get("models") or {})
        st = [(int(m.get("running") or 0), int(m.get("loaded") or 0))
              for m in ms.values() if isinstance(m, dict)]
        if any(l > 0 for _r, l in st):
            out["ASR"] = "ready"
        elif any(rr > 0 for rr, _l in st):
            out["ASR"] = "loading"
        else:
            out["ASR"] = "stopped"
    except Exception:
        out["ASR"] = "stopped"
    return out


def _local_server_payload(request):
    gpus = []
    for g in api_gpu():
        total = int(g.get("total") or 0)
        used = int(g.get("used") or 0)
        gpus.append({"index": g.get("index"), "used": used,
                     "free": max(0, total - used), "total": total,
                     "util": g.get("sm"), "temp": g.get("temp")})
    _dst = _domain_state()
    return {
        "id": "local", "label": _settings.get("local_label") or "本机（当前服务器）",
        "address": (_settings.get("local_address") or _primary_ip()
                    or request.headers.get("host", "")),
        "online": True, "local": True, "enabled": True, "drain": False,
        "domains": {
            "IMG": {"enabled": _local_domain_on("IMG"), "state": _dst.get("IMG", "stopped"),
                    "models": _settings.get("img_models") or {},
                    "api_store": _api_store("image"),
                    "timeout_s": (_settings.get("domain_timeouts") or {}).get("IMG"),
                    "retention_days": (_settings.get("domain_retention_days") or {}).get("IMG"),
                    "model_enabled": dict(_settings.get("model_enabled") or {})},
            "VID": {"enabled": _local_domain_on("VID"), "state": _dst.get("VID", "stopped"), "models": {
                "tela": {"instances": _settings.get("vid_tela_instances") or 1},
                "raylight": {}},
                    "api_store": _api_store("video"),
                    "timeout_s": (_settings.get("domain_timeouts") or {}).get("VID"),
                    "retention_days": (_settings.get("domain_retention_days") or {}).get("VID", _settings.get("video_ttl_days")),
                    "video_timeout_s": _settings.get("video_timeout_s")},
            "TTS": {"enabled": _local_domain_on("TTS"), "state": _dst.get("TTS", "stopped"),
                    "models": _settings.get("tts_models") or {},
                    "api_store": _api_store("voice"),
                    "timeout_s": (_settings.get("domain_timeouts") or {}).get("TTS"),
                    "retention_days": (_settings.get("domain_retention_days") or {}).get("TTS")},
            "ASR": {"enabled": _local_domain_on("ASR"), "state": _dst.get("ASR", "stopped"),
                    "models": _settings.get("asr_models") or {},
                    "api_store": _api_store("asr"),
                    "timeout_s": (_settings.get("domain_timeouts") or {}).get("ASR"),
                    "retention_days": (_settings.get("domain_retention_days") or {}).get("ASR")},
            "OCR": {"enabled": _local_domain_on("OCR"), "state": _dst.get("OCR", "stopped"),
                    "models": copy.deepcopy(_settings.get("ocr_models") or {}),
                    "api_store": _api_store("ocr"),
                    "timeout_s": (_settings.get("domain_timeouts") or {}).get("OCR"),
                    "retention_days": (_settings.get("domain_retention_days") or {}).get("OCR")},
            "PADDLEOCR": {"enabled": _local_domain_on("PADDLEOCR"), "state": _dst.get("PADDLEOCR", "stopped"),
                    "models": copy.deepcopy(_settings.get("paddleocr_models") or {}),
                    "api_store": _api_store("paddleocr"),
                    "timeout_s": (_settings.get("domain_timeouts") or {}).get("PADDLEOCR"),
                    "retention_days": (_settings.get("domain_retention_days") or {}).get("PADDLEOCR")},
        },
        "gpus": gpus,
        "resident": {"img": _state.get("loaded"), "tts": _tts.get("state"),
                     "tela": _TELA_POOL.snapshot()},
    }


@app.get("/api/servers")
def api_servers(request: Request):
    _require_admin(request)
    local = _local_server_payload(request)
    lst = _agent_status_get("local")
    local.update({"agent_online": bool(lst.get("online")),
                  "agent_url": lst.get("url") or "",
                  "agent_checked": lst.get("checked"),
                  "agent_error": lst.get("error") or "",
                  "agent_installed": bool(_settings.get("local_agent_token_hash")),
                  "agent_version": lst.get("version") or ""})
    out = [local]
    for s in _servers_cfg():
        if not isinstance(s, dict):
            continue
        st = _agent_status_get(s.get("id"))
        online = bool(st.get("online"))
        note = ""
        if not online:
            note = st.get("error") or "正在探测 Agent…"
        out.append({"id": s.get("id"), "label": s.get("label") or s.get("id"),
                    "address": s.get("address") or "", "online": online,
                    "local": False, "enabled": bool(s.get("enabled", True)),
                    "drain": bool(s.get("drain")),
                    "domains": s.get("domains") or {},
                    "config_epoch": _server_config_epoch(s),
                    "config_revision": _server_config_revision(s),
                    "managed_gpus_cached": s.get("managed_gpus_cached") or [],
                    "gpus_cached": s.get("gpus_cached") or [],
                    "gpus_cached_at": s.get("gpus_cached_at") or 0,
                    "reserved_gpus": s.get("reserved_gpus") or [],
                    "gpus": st.get("gpus") or [],
                    "managed_gpus": st.get("managed_gpus") or [],
                    "resident": st.get("resident") or {},
                    "services": st.get("services") or {},
                    "agent_url": st.get("url") or "",
                    "agent_installed": bool(s.get("agent_token_hash")),
                    "agent_version": st.get("version") or "",
                    "agent_checked": st.get("checked"),
                    "agent_error": st.get("error") or "",
                    "note": note})
    return {"servers": out}


@app.get("/api/servers/{sid}/status")
def api_server_status(sid: str, request: Request):
    """即时探测某台服务器（不等待后台轮询）。"""
    _require_admin(request)
    if sid == "local":
        payload = _local_server_payload(request)
        payload["agent"] = _agent_poll_once(_agent_local_cfg())
        return payload
    s = next((x for x in _servers_cfg()
              if isinstance(x, dict) and x.get("id") == sid), None)
    if not s:
        raise HTTPException(404, "服务器不存在")
    return _agent_poll_once(s)


@app.get("/api/servers/{sid}/config")
def api_server_config(sid: str, request: Request):
    """读取某台服务器当前生效的调度配置（管理员）。"""
    _require_admin(request)
    if sid == "local":
        return {"ok": True, "effective": _effective_cfg_snapshot(),
                "applied": _cluster_cfg_applied_snapshot()}
    s = _server_cfg_by_id(sid)
    if not s:
        raise HTTPException(404, "服务器不存在")
    tok = str(_agent_plain_tokens().get(sid) or "")
    if not tok:
        raise HTTPException(
            503, "缺少该服务器的 Agent token 明文，请重新生成安装命令")
    host = _agent_host(s)
    if not host:
        raise HTTPException(503, "服务器地址为空")
    # Agent 代理到节点 BFF，并注入 X-Node-Token；本端点本身是中心本地管理员接口
    url = (f"http://{host}:{_agent_port(s)}"
           "/agent/proxy/5569/api/config/status")
    try:
        d = _agent_get_json(url, tok, timeout=5)
    except urllib.error.HTTPError as e:
        raise HTTPException(502, f"节点配置接口返回 HTTP {e.code}")
    except Exception as e:
        raise HTTPException(502, f"代理节点配置失败：{str(e)[:200]}")
    if not isinstance(d, dict):
        raise HTTPException(502, "节点配置响应格式非法")
    eff = d.get("effective")
    return {"ok": True,
            "effective": eff if isinstance(eff, dict) else {},
            "applied": {"epoch": d.get("epoch") or "",
                        "revision": d.get("revision") or 0,
                        "applied_at": d.get("applied_at") or 0,
                        "pending_restart": d.get("pending_restart") or [],
                        "last_error": d.get("last_error") or ""}}


@app.get("/api/servers/videos")
def api_servers_videos(request: Request):
    """管理员：聚合各节点视频库，按服务器分组。"""
    _require_admin(request)
    groups = []
    if _local_domain_on("VID"):
        groups.append({"server_id": "local",
                       "label": _settings.get("local_label") or "本机",
                       "videos": _video_library_items(500)})
    for s in _servers_cfg():
        if not isinstance(s, dict) or not s.get("enabled", True):
            continue
        dom = (s.get("domains") or {}).get("VID") or {}
        if not dom.get("enabled", False):
            continue
        sid = str(s.get("id") or "")
        tok = str(_agent_plain_tokens().get(sid) or "")
        host = _agent_host(s)
        item = {"server_id": sid, "label": s.get("label") or sid,
                "videos": [], "error": ""}
        if not tok or not host:
            item["error"] = "缺少 Agent 令牌或地址"
            groups.append(item)
            continue
        url = (f"http://{host}:{_agent_port(s)}"
               "/agent/proxy/5569/api/internal/video/library")
        try:
            d = _agent_get_json(url, tok, timeout=8)
            vids = d.get("videos") or []
            for v in vids:
                if not isinstance(v, dict):
                    continue
                fn = str(v.get("file") or "")
                if not re.fullmatch(r"vid_[A-Za-z0-9]+\.mp4", fn):
                    continue
                v["server_id"] = sid
                v["url"] = f"/api/servers/{sid}/video/{fn}"
                item["videos"].append(v)
        except urllib.error.HTTPError as e:
            item["error"] = f"HTTP {e.code}"
        except Exception as e:
            item["error"] = str(e)[:120]
        groups.append(item)
    return {"ok": True, "servers": groups}


def _server_video_token_host(sid):
    s = _server_cfg_by_id(sid)
    if not s:
        return None, None, None, "服务器不存在"
    tok = str(_agent_plain_tokens().get(sid) or "")
    host = _agent_host(s)
    if not tok or not host:
        return s, None, None, "缺少 Agent 令牌或地址"
    return s, tok, host, ""


def _server_video_delete_one(sid, vid):
    if sid == "local":
        name = f"vid_{vid}.mp4"
        path = os.path.join(VIDEO_DIR, name)
        if not os.path.isfile(path):
            return False
        for pth in (path, _video_meta_path(name)):
            try:
                os.remove(pth)
            except OSError:
                pass
        return True
    s, tok, host, err = _server_video_token_host(sid)
    if err:
        return False
    url = (f"http://{host}:{_agent_port(s)}"
           f"/agent/proxy/5569/api/internal/video/delete/{vid}")
    try:
        req = urllib.request.Request(url, data=b"{}", method="POST",
                                     headers={"X-Agent-Token": tok,
                                              "Content-Type": "application/json"})
        with _AGENT_OPENER.open(req, timeout=15) as r:
            r.read(65536)
        return True
    except Exception:
        return False


@app.post("/api/servers/videos/batch-delete")
def api_servers_videos_batch_delete(req: dict, request: Request):
    """管理员：跨服务器删除选中视频（物理删除）。"""
    _require_admin(request)
    items = req.get("items") if isinstance(req, dict) else None
    if not isinstance(items, list) or not items:
        raise HTTPException(400, "items 不能为空")
    ok = failed = 0
    for it in items[:1000]:
        if not isinstance(it, dict):
            failed += 1
            continue
        sid = str(it.get("server_id") or "local")
        vid = str(it.get("id") or "")
        if not re.fullmatch(r"[A-Za-z0-9]{1,64}", vid):
            failed += 1
            continue
        if _server_video_delete_one(sid, vid):
            ok += 1
        else:
            failed += 1
    return {"ok": True, "deleted": ok, "failed": failed}


@app.post("/api/servers/videos/clear")
def api_servers_videos_clear(request: Request):
    """管理员：清空所有服务器视频库（物理删除）。"""
    _require_admin(request)
    removed = 0
    errors = []
    def clear_local():
        nonlocal removed
        try:
            names = os.listdir(VIDEO_DIR)
        except OSError:
            names = []
        for fn in names:
            if fn.startswith("vid_") and (fn.endswith(".mp4")
                                          or fn.endswith(".json")):
                try:
                    os.remove(os.path.join(VIDEO_DIR, fn))
                    removed += 1
                except OSError:
                    pass
    if _local_domain_on("VID"):
        clear_local()
    for s in _servers_cfg():
        if not isinstance(s, dict) or not s.get("enabled", True):
            continue
        dom = (s.get("domains") or {}).get("VID") or {}
        if not dom.get("enabled", False):
            continue
        sid = str(s.get("id") or "")
        _s, tok, host, err = _server_video_token_host(sid)
        if err:
            errors.append(f"{sid}: {err}")
            continue
        url = (f"http://{host}:{_agent_port(_s)}"
               "/agent/proxy/5569/api/internal/video/clear")
        try:
            req = urllib.request.Request(url, data=b"{}", method="POST",
                                         headers={"X-Agent-Token": tok,
                                                  "Content-Type": "application/json"})
            with _AGENT_OPENER.open(req, timeout=15) as r:
                d = json.loads(r.read(65536))
                removed += int(d.get("removed") or 0)
        except Exception as e:
            errors.append(f"{sid}: {str(e)[:80]}")
    return {"ok": True, "removed": removed, "errors": errors}


@app.get("/api/servers/{sid}/video/{name}")
def api_server_video(sid: str, name: str, request: Request):
    """管理员：经节点代理读取视频内容。"""
    _require_admin(request)
    nm = os.path.basename(name or "")
    if not nm or nm != name or not re.fullmatch(r"vid_[A-Za-z0-9]+\.mp4", nm):
        raise HTTPException(404, "视频不存在")
    if sid == "local":
        path = os.path.join(VIDEO_DIR, nm)
        if not os.path.isfile(path):
            raise HTTPException(404, "视频不存在")
        return FileResponse(path, media_type="video/mp4", filename=nm)
    s = _server_cfg_by_id(sid)
    if not s:
        raise HTTPException(404, "服务器不存在")
    tok = str(_agent_plain_tokens().get(sid) or "")
    host = _agent_host(s)
    if not tok or not host:
        raise HTTPException(503, "缺少 Agent 令牌或地址")
    url = (f"http://{host}:{_agent_port(s)}"
           f"/agent/proxy/5569/api/internal/video/file/{nm}")
    try:
        req = urllib.request.Request(url, headers={"X-Agent-Token": tok})
        with _AGENT_OPENER.open(req, timeout=60) as r:
            body = r.read(512 * 1024 * 1024 + 1)
    except urllib.error.HTTPError as e:
        raise HTTPException(404 if e.code == 404 else 502,
                            f"节点视频接口 HTTP {e.code}")
    except Exception as e:
        raise HTTPException(502, f"代理视频失败：{str(e)[:120]}")
    if len(body) > 512 * 1024 * 1024:
        raise HTTPException(413, "视频过大")
    return Response(content=body, media_type="video/mp4",
                    headers={"Content-Disposition": f'inline; filename="{nm}"',
                             "Cache-Control": "private, no-store"})


@app.delete("/api/servers/{sid}/video/{video_id}")
def api_server_video_delete(sid: str, video_id: str, request: Request):
    _require_admin(request)
    if not re.fullmatch(r"[A-Za-z0-9]{1,64}", video_id or ""):
        raise HTTPException(400, "video_id 非法")
    if sid == "local":
        name = f"vid_{video_id}.mp4"
        path = os.path.join(VIDEO_DIR, name)
        if not os.path.isfile(path):
            raise HTTPException(404, "视频不存在")
        for pth in (path, _video_meta_path(name)):
            try:
                os.remove(pth)
            except OSError:
                pass
        return {"ok": True}
    s = _server_cfg_by_id(sid)
    if not s:
        raise HTTPException(404, "服务器不存在")
    tok = str(_agent_plain_tokens().get(sid) or "")
    host = _agent_host(s)
    if not tok or not host:
        raise HTTPException(503, "缺少 Agent 令牌或地址")
    url = (f"http://{host}:{_agent_port(s)}"
           f"/agent/proxy/5569/api/internal/video/delete/{video_id}")
    try:
        req = urllib.request.Request(url, method="POST", data=b"{}",
                                     headers={"X-Agent-Token": tok,
                                              "Content-Type": "application/json"})
        with _AGENT_OPENER.open(req, timeout=15) as r:
            r.read(65536)
    except urllib.error.HTTPError as e:
        raise HTTPException(404 if e.code == 404 else 502,
                            f"节点删除失败 HTTP {e.code}")
    except Exception as e:
        raise HTTPException(502, f"代理删除失败：{str(e)[:120]}")
    return {"ok": True}


@app.post("/api/servers")
def api_server_add(req: dict, request: Request):
    _require_admin(request)
    sid = str(req.get("id") or "").strip()
    addr = str(req.get("address") or "").strip()
    if not addr:
        raise HTTPException(400, "address 不能为空")
    lst = _servers_cfg()
    if not sid:
        # UI 不显示 id：服务端自动生成唯一的内部标识
        used = {str((x or {}).get("id") or "") for x in lst}
        for _ in range(20):
            sid = "srv-" + uuid.uuid4().hex[:8]
            if sid not in used and sid != "local":
                break
        else:
            raise HTTPException(500, "无法生成服务器 id")
    if not _SERVER_ID_RE.fullmatch(sid) or sid == "local":
        raise HTTPException(400, "id 需为 1~64 位字母数字._-，且不能是 local")
    if any((x or {}).get("id") == sid for x in lst):
        raise HTTPException(409, "服务器 id 已存在")
    doms = {}
    if isinstance(req.get("domains"), dict):
        for k, v in req["domains"].items():
            if k in _DOMAINS and isinstance(v, dict):
                doms[k] = {"enabled": bool(v.get("enabled"))}
    with _SETTINGS_LOCK:
        lst.append({"id": sid, "label": str(req.get("label") or addr),
                    "address": addr, "enabled": True, "drain": False,
                    "domains": doms,
                    "config_epoch": uuid.uuid4().hex[:12],
                    "config_revision": 0,
                    "agent_port": _AGENT_DEFAULT_PORT})
        _save_servers(lst)
    return {"ok": True}


@app.patch("/api/servers/{sid}")
def api_server_patch(sid: str, req: dict, request: Request):
    _require_admin(request)
    try:
        clen = int(request.headers.get("content-length") or 0)
    except (TypeError, ValueError):
        clen = 0
    if clen > 512 * 1024:
        raise HTTPException(413, "请求体过大")
    if sid == "local":
        # 本机可改显示名/显示地址；id 固定为 local（服务器注册锚点）
        if str(req.get("id") or "").strip() not in ("", "local"):
            raise HTTPException(400, "本机 id 固定为 local，不能修改")
        changed = False
        with _SETTINGS_LOCK:
            if "label" in req:
                v = str(req.get("label") or "本机（当前服务器）")
                if _settings.get("local_label") != v:
                    _settings["local_label"] = v
                    changed = True
            if "address" in req:
                addr = str(req.get("address") or "").strip()
                if addr and _settings.get("local_address") != addr:
                    _settings["local_address"] = addr
                    changed = True
            if isinstance(req.get("domains"), dict):
                d = dict(_settings.get("local_domains") or {})
                tos = dict(_settings.get("domain_timeouts") or {})
                rmap = dict(_settings.get("domain_retention_days") or {})
                pending_ttl = None
                for k, v in req["domains"].items():
                    if k in _DOMAINS and isinstance(v, dict):
                        if "enabled" in v:
                            bv = bool(v.get("enabled"))
                            if d.get(k) != bv:
                                d[k] = bv
                                changed = True
                            if k == "TTS" and _settings.get("tts_enabled") != bv:
                                _settings["tts_enabled"] = bv
                                changed = True
                        if k == "IMG" and isinstance(v.get("model_enabled"), dict):
                            me = dict(_settings.get("model_enabled") or {})
                            for mm, mv in v["model_enabled"].items():
                                if mm in _MODEL_ENABLED_KEYS:
                                    me[mm] = bool(mv)
                            _settings["model_enabled"] = me
                            changed = True
                        if "retention_days" in v:
                            try:
                                rd = int(v.get("retention_days") or 0)
                            except (TypeError, ValueError):
                                raise HTTPException(400, "retention_days 需为 0~365")
                            rd = max(0, min(365, rd))
                            if rmap.get(k) != rd:
                                rmap[k] = rd
                                changed = True
                            if k == "VID":
                                pending_ttl = rd
                        if "timeout_s" in v:
                            try:
                                tv = int(v.get("timeout_s") or 0)
                            except (TypeError, ValueError):
                                raise HTTPException(400, "timeout_s 需为 0~14400")
                            tv = max(0, min(14400, tv))
                            if tos.get(k) != tv:
                                tos[k] = tv
                                changed = True
                        if "api_store" in v:
                            mp = {"IMG": "image", "VID": "video",
                                  "TTS": "voice", "ASR": "asr",
                                  "OCR": "ocr", "PADDLEOCR": "paddleocr"}
                            st = dict(_settings.get("api_store") or {})
                            if k in mp and st.get(mp[k]) != bool(v.get("api_store")):
                                st[mp[k]] = bool(v.get("api_store"))
                                _settings["api_store"] = st
                                changed = True
                _settings["local_domains"] = d
                _settings["domain_timeouts"] = tos
                _settings["domain_retention_days"] = rmap
                if (pending_ttl is not None
                        and _settings.get("video_ttl_days") != pending_ttl):
                    _settings["video_ttl_days"] = pending_ttl
                    changed = True
            if changed:
                _save_settings()
        return {"ok": True}
    lst = _servers_cfg()
    for idx, s in enumerate(lst):
        if (s or {}).get("id") != sid:
            continue
        # 先深拷贝并在副本上完成全部修改/校验；任何 400 都不污染原对象
        new = copy.deepcopy(s)
        new_id = str(req.get("id") or "").strip()
        if new_id and new_id != sid:
            if not _SERVER_ID_RE.fullmatch(new_id) or new_id == "local":
                raise HTTPException(400, "新 id 需为 1~64 位字母数字._-，且不能是 local")
            if any((x or {}).get("id") == new_id for x in lst):
                raise HTTPException(409, "服务器 id 已存在")
            new["id"] = new_id
        if "label" in req:
            new["label"] = str(req.get("label") or new.get("label"))
        if "address" in req:
            addr = str(req.get("address") or "").strip()
            if addr:
                new["address"] = addr
        if "agent_port" in req:
            try:
                p = int(req.get("agent_port") or 0)
            except (TypeError, ValueError):
                raise HTTPException(400, "agent_port 需为 1~65535")
            if not 0 < p < 65536:
                raise HTTPException(400, "agent_port 需为 1~65535")
            new["agent_port"] = p
        if "enabled" in req:
            new["enabled"] = bool(req.get("enabled"))
        if "drain" in req:
            new["drain"] = bool(req.get("drain"))
        if "reserved_gpus" in req:
            rg = []
            for g in (req.get("reserved_gpus") or []):
                try:
                    g = int(g)
                except (TypeError, ValueError):
                    raise HTTPException(400, "reserved_gpus 需为整数列表")
                if g < 0:
                    raise HTTPException(400, "reserved_gpus 需为非负整数")
                if g not in rg:
                    rg.append(g)
            new["reserved_gpus"] = sorted(rg)
        # 身份变化使旧缓存失效；单纯禁用不视为身份变化
        identity_changed = (new.get("address") != s.get("address")
                            or new.get("id") != sid
                            or _agent_port(new) != _agent_port(s))
        if identity_changed or not new.get("enabled", True):
            new.pop("gpus_cached", None)
            new.pop("gpus_cached_at", None)
            new.pop("managed_gpus_cached", None)
        if identity_changed:
            merged = copy.deepcopy(new.get("domains") or {})
            if isinstance(req.get("domains"), dict):
                for k, v in req["domains"].items():
                    if k not in _DOMAINS or not isinstance(v, dict):
                        continue
                    cur = dict(merged.get(k) or {})
                    cur.update(v)
                    if "models" in v:
                        cur.pop("gpus", None)
                    merged[k] = cur
            if _cluster_domains_have_gpu_config(merged):
                raise HTTPException(
                    400, "服务器身份已变化，请先清空域 GPU/模型配置并等待节点重新上报")
        if isinstance(req.get("domains"), dict):
            d = dict(new.get("domains") or {})
            changed = False
            for k, v in req["domains"].items():
                if k not in _DOMAINS or not isinstance(v, dict):
                    continue
                cur = dict(d.get(k) or {})
                if k == "IMG" and isinstance(v.get("model_enabled"), dict):
                    me = dict(cur.get("model_enabled") or {})
                    for mm, mv in v["model_enabled"].items():
                        if mm in _MODEL_ENABLED_KEYS:
                            me[mm] = bool(mv)
                    if cur.get("model_enabled") != me:
                        cur["model_enabled"] = me
                        changed = True
                if "enabled" in v:
                    bv = bool(v.get("enabled"))
                    if cur.get("enabled") != bv:
                        cur["enabled"] = bv
                        changed = True
                if "retention_days" in v:
                    try:
                        rd = int(v.get("retention_days") or 0)
                    except (TypeError, ValueError):
                        raise HTTPException(400, "retention_days 需为 0~365")
                    if not 0 <= rd <= 365:
                        raise HTTPException(400, "retention_days 需为 0~365")
                    if cur.get("retention_days") != rd:
                        cur["retention_days"] = rd
                        changed = True
                if k in ("OCR", "PADDLEOCR"):
                    if "gpus" in v:
                        raw_gpus = v.get("gpus")
                        if (isinstance(raw_gpus, list) and not raw_gpus
                                and "models" not in v
                                and _cluster_models_have_gpu_config(
                                    cur.get("models"))):
                            raise HTTPException(
                                400, "models 仍有 GPU 绑定，请同时提供 models:{}")
                        cleaned = ([] if isinstance(raw_gpus, list)
                                   and not raw_gpus else
                                   _clean_cluster_domain_gpus(
                                       k, raw_gpus, _server_managed_gpus(new)))
                        if cur.get("gpus") != cleaned:
                            cur["gpus"] = cleaned
                            changed = True
                    if "models" in v:
                        cleaned = _clean_cluster_models(
                            k, v.get("models"), _server_managed_gpus(new))
                        current_models = cur.get("models")
                        if (not isinstance(current_models, dict)
                                or current_models != cleaned):
                            cur["models"] = cleaned
                            changed = True
                        if "gpus" in cur:
                            cur.pop("gpus")
                            changed = True
                    if "timeout_s" in v:
                        try:
                            tv = int(v.get("timeout_s") or 0)
                        except (TypeError, ValueError):
                            raise HTTPException(400, "timeout_s 需为 0~14400")
                        if not 0 <= tv <= 14400:
                            raise HTTPException(400, "timeout_s 需为 0~14400")
                        if cur.get("timeout_s") != tv:
                            cur["timeout_s"] = tv
                            changed = True
                    if "api_store" in v:
                        bv = bool(v.get("api_store"))
                        if cur.get("api_store") != bv:
                            cur["api_store"] = bv
                            changed = True
                    d[k] = cur
                    continue
                if k in _CLUSTER_MODEL_DOMAINS:
                    mg = _server_managed_gpus(new)
                    if "managed" in v:
                        bv = bool(v.get("managed"))
                        if cur.get("managed") != bv:
                            cur["managed"] = bv
                            changed = True
                    if "models" in v:
                        raw_models = v.get("models") or {}
                        if (k == "IMG"
                                and isinstance(v.get("model_enabled"), dict)
                                and isinstance(raw_models, dict)):
                            me_in = v.get("model_enabled") or {}
                            for mm, mcfg in raw_models.items():
                                if (mm in _MODEL_ENABLED_KEYS
                                        and mm in me_in
                                        and isinstance(mcfg, dict)
                                        and isinstance(mcfg.get("enabled"),
                                                       bool)
                                        and bool(me_in[mm])
                                        != mcfg["enabled"]):
                                    raise HTTPException(
                                        400,
                                        f"IMG.{mm}: 模型行 enabled 与 "
                                        "model_enabled 冲突")
                        cleaned = _clean_cluster_models(
                            k, raw_models, mg,
                            legacy_enabled=(cur.get("model_enabled")
                                            if k == "IMG" else None),
                            existing_models=cur.get("models"))
                        if cur.get("models") != cleaned:
                            cur["models"] = cleaned
                            changed = True
                        if not cur.get("managed"):
                            cur["managed"] = True
                            changed = True
                        if k == "IMG":
                            me = dict(cur.get("model_enabled") or {})
                            for model, row in cleaned.items():
                                if (isinstance(row, dict)
                                        and isinstance(row.get("enabled"),
                                                       bool)
                                        and me.get(model) != row["enabled"]):
                                    me[model] = row["enabled"]
                                    changed = True
                            if me != (cur.get("model_enabled") or {}):
                                cur["model_enabled"] = me
                                changed = True
                        if k == "TTS":
                            tw = v.get("tts_gpu_workers")
                            if isinstance(tw, dict):
                                if (not tw and _cluster_models_have_gpu_config(
                                        cleaned)):
                                    raise HTTPException(
                                        400, "TTS 有模型 GPU 绑定时不能清空 tts_gpu_workers")
                                twc = _clean_cluster_tts_workers(tw, mg)
                                if cur.get("tts_gpu_workers") != twc:
                                    cur["tts_gpu_workers"] = twc
                                    changed = True
                            elif (not cur.get("tts_gpu_workers")
                                    and _cluster_models_have_gpu_config(cur["models"])):
                                raise HTTPException(
                                    400, "TTS 需同时提供 tts_gpu_workers")
                    if "timeout_s" in v:
                        try:
                            tv = int(v.get("timeout_s") or 0)
                        except (TypeError, ValueError):
                            raise HTTPException(400, "timeout_s 需为 0~14400")
                        if not 0 <= tv <= 14400:
                            raise HTTPException(400, "timeout_s 需为 0~14400")
                        if cur.get("timeout_s") != tv:
                            cur["timeout_s"] = tv
                            changed = True
                    if k == "VID" and "video_timeout_s" in v:
                        try:
                            vt = int(v.get("video_timeout_s") or 0)
                        except (TypeError, ValueError):
                            raise HTTPException(400, "video_timeout_s 需为 0~14400")
                        if not 0 <= vt <= 14400:
                            raise HTTPException(400, "video_timeout_s 需为 0~14400")
                        if cur.get("video_timeout_s") != vt:
                            cur["video_timeout_s"] = vt
                            changed = True
                    if "api_store" in v:
                        bv = bool(v.get("api_store"))
                        if cur.get("api_store") != bv:
                            cur["api_store"] = bv
                            changed = True
                    if k in ("IMG", "TTS", "ASR") and "fallback" in v:
                        fbv = str(v.get("fallback") or "").strip()
                        if fbv and fbv not in _CLUSTER_MODEL_DOMAINS[k]:
                            raise HTTPException(
                                400, f"{k}: 兜底模型 {fbv} 不在该域模型列表")
                        if cur.get("fallback") != fbv:
                            cur["fallback"] = fbv
                            changed = True
                    if (k == "IMG" and isinstance(v.get("model_enabled"), dict)
                            and isinstance(cur.get("models"), dict)):
                        synced = copy.deepcopy(cur["models"])
                        row_changed = False
                        for model, enabled in v["model_enabled"].items():
                            if model not in _MODEL_ENABLED_KEYS:
                                continue
                            row = synced.get(model)
                            if isinstance(row, dict):
                                bv = bool(enabled)
                                if row.get("enabled") != bv:
                                    row["enabled"] = bv
                                    row_changed = True
                        if row_changed:
                            cur["models"] = synced
                            changed = True
                d[k] = cur
            new["domains"] = d
            if changed:
                new["config_revision"] = _server_config_revision(s) + 1
                new.setdefault("config_epoch", _server_config_epoch(new))
                new["config_updated_at"] = time.strftime(
                    "%Y-%m-%dT%H:%M:%S%z")
        with _SETTINGS_LOCK:
            lst[idx] = new
            _save_servers(lst)
            if identity_changed or not new.get("enabled", True):
                with _agent_status_lock:
                    _agent_status.pop(sid, None)
                    _agent_status.pop(str(new.get("id") or sid), None)
        _audit((request.session.get("user") or {}).get("username", "admin"),
               "server.config", {"sid": sid,
                                 "revision": new.get("config_revision")})
        return {"ok": True}
    raise HTTPException(404, "服务器不存在")


@app.delete("/api/servers/{sid}")
def api_server_del(sid: str, request: Request):
    _require_admin(request)
    if sid == "local":
        raise HTTPException(400, "不能移除本机")
    with _SETTINGS_LOCK:
        lst = [s for s in _servers_cfg() if (s or {}).get("id") != sid]
        _save_servers(lst)
        with _agent_status_lock:
            _agent_status.pop(sid, None)
    return {"ok": True}


@app.post("/api/servers/{sid}/drain")
def api_server_drain(sid: str, request: Request):
    _require_admin(request)
    if sid == "local":
        raise HTTPException(400, "本机不支持 drain（会中断自身服务）")
    with _SETTINGS_LOCK:
        lst = _servers_cfg()
        for s in lst:
            if (s or {}).get("id") == sid:
                s["drain"] = True
                _save_servers(lst)
                return {"ok": True}
    raise HTTPException(404, "服务器不存在")


# ==================== 中心调度：GPU 租约（两级调度·阶段 A） ====================
# 中心只管资源与域互斥：受管 GPU 账本、租约/epoch、等待队列（FCFS+回填）、TTL。
# 域实例（server_id, domain）负责收任务、加载、干活、卸载、上报。

_CLUSTER_DOMAINS = ("IMG", "VID", "TTS", "ASR", "OCR", "PADDLEOCR")
_cluster_cv = threading.Condition()
_cluster_leases = {}      # lease_id -> dict
_cluster_lease_shapes = {}  # lease_id -> 不可变组完整形状（gpus/workers/mem/cards/capacity/workers_map）
_cluster_waiters = []     # [{id, server_id, domain, group_id, gpus:set, workers, mem, enqueued_at, lease}]
_cluster_epoch = {}       # server_id -> int
_cluster_status = {}      # (server_id, domain) -> dict
_cluster_ready = False
_cluster_sweeper = None
_CLUSTER_GROUP_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def _cluster_group_id(raw):
    """规范化/校验租约组标识；省略（None）使用默认组 default。"""
    if raw is None:
        return "default"
    if not isinstance(raw, str) or not _CLUSTER_GROUP_ID_RE.fullmatch(raw):
        raise ValueError("group_id 非法")
    return raw


def _cluster_stored_group_id(raw):
    """内部/恢复路径：缺失或非法旧值保守归为 default。"""
    if raw is None or raw == "":
        return "default"
    try:
        return _cluster_group_id(raw)
    except ValueError:
        return "default"
try:
    _CLUSTER_HISTORY_TTL_S = max(3600, int(os.environ.get(
        "IMAGEHUB_CLUSTER_HISTORY_TTL_S", "604800")))
except (TypeError, ValueError):
    _CLUSTER_HISTORY_TTL_S = 604800


def _cluster_server_ok(server_id):
    """local 或已注册、启用的服务器（跨机租约由节点令牌认证后进入）。"""
    sid = str(server_id or "")
    if sid == "local":
        return True
    return any(isinstance(s, dict) and str(s.get("id") or "") == sid
               and bool(s.get("enabled", True))
               for s in _servers_cfg())


def _cluster_server_draining(server_id):
    """drain 门控：只阻止新任务/新租约，不参与 release/renew 的服务器校验。"""
    s = _server_cfg_by_id(server_id)
    return bool(s is not None and s.get("drain"))


def _cluster_managed(server_id):
    """租约可用 GPU：必须来自实时探测（远端 Agent 在线，本机 nvidia-smi）。

    离线缓存只用于配置预配，不参与租约授权；保留卡从可用集合中扣除。
    """
    sid = str(server_id or "")
    if sid == "local":
        try:
            actual = sorted(int(g) for g in _gpu_indices())
        except Exception:
            actual = []
        reserved = set()
        for g in (_settings.get("reserved_gpus") or []):
            try:
                reserved.add(int(g))
            except (TypeError, ValueError):
                continue
        return [g for g in actual if g not in reserved]
    try:
        s = _server_cfg_by_id(sid)
        if not s or not s.get("enabled", True):
            return []
        actual = _agent_gpu_indices(_agent_status_get(sid, s))
        reserved = set()
        for g in ((s or {}).get("reserved_gpus") or []):
            try:
                reserved.add(int(g))
            except (TypeError, ValueError):
                continue
        return [g for g in actual if g not in reserved]
    except Exception:
        return []


_CLUSTER_LEASE_SHAPES_DDL = """CREATE TABLE IF NOT EXISTS cluster_lease_shapes(
    lease_id TEXT PRIMARY KEY, server_id TEXT, domain TEXT, group_id TEXT,
    shape TEXT, updated DOUBLE PRECISION)"""


def _cluster_lease_shape_put(lease, shape):
    """持久化不可变组完整形状（不改 cluster_leases 既有列协议）。

    写库成功后才发布内存形状；失败抛出，由调用方回滚新组并返回 503。
    """
    norm = placement_runtime.normalize_group_shape(shape)
    if norm is None:
        raise ValueError("group shape 非法")
    lid = str(lease.get("lease_id") or "")
    if not lid:
        raise ValueError("lease_id 非法")
    raw = json.dumps(norm, sort_keys=True, separators=(",", ":"))
    sid = str(lease.get("server_id") or "")
    dom = str(lease.get("domain") or "")
    gid = _cluster_stored_group_id(lease.get("group_id"))
    now = time.time()
    conn = db()
    try:
        conn.execute(_CLUSTER_LEASE_SHAPES_DDL)
        cur = conn.execute(
            "UPDATE cluster_lease_shapes SET server_id=?, domain=?, "
            "group_id=?, shape=?, updated=? WHERE lease_id=?",
            (sid, dom, gid, raw, now, lid))
        if cur.rowcount == 0:
            conn.execute(
                "INSERT INTO cluster_lease_shapes(lease_id,server_id,domain,"
                "group_id,shape,updated) VALUES(?,?,?,?,?,?)",
                (lid, sid, dom, gid, raw, now))
        conn.commit()
    finally:
        conn.close()
    _cluster_lease_shapes[lid] = norm
    return norm


def _cluster_ensure():
    global _cluster_ready, _cluster_sweeper
    with _cluster_cv:
        if _cluster_ready:
            return
        now = time.time()
        conn = db()
        try:
            conn.execute("""CREATE TABLE IF NOT EXISTS cluster_leases(
                lease_id TEXT PRIMARY KEY, server_id TEXT, domain TEXT,
                gpus TEXT, workers INTEGER, mem_budget_mb INTEGER,
                group_id TEXT NOT NULL DEFAULT 'default',
                epoch BIGINT, state TEXT,
                expires_at DOUBLE PRECISION, created DOUBLE PRECISION,
                updated DOUBLE PRECISION)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS cluster_requests(
                id TEXT PRIMARY KEY, server_id TEXT, domain TEXT,
                gpus TEXT, workers INTEGER, mem_budget_mb INTEGER,
                state TEXT, enqueued_at DOUBLE PRECISION,
                decided_at DOUBLE PRECISION)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS cluster_status(
                server_id TEXT, domain TEXT, lease_id TEXT, epoch BIGINT,
                active_jobs INTEGER, queue_depth INTEGER,
                loaded TEXT, gpu_usage TEXT, updated DOUBLE PRECISION,
                oldest_wait_s DOUBLE PRECISION,
                PRIMARY KEY(server_id, domain))""")
            try:
                if _pg_enabled():
                    conn.execute(
                        "ALTER TABLE cluster_status ADD COLUMN IF NOT EXISTS "
                        "oldest_wait_s DOUBLE PRECISION")
                else:
                    conn.execute("ALTER TABLE cluster_status "
                                 "ADD COLUMN oldest_wait_s DOUBLE PRECISION")
            except Exception:
                pass  # SQLite 已存在列；openGauss 走 IF NOT EXISTS，不中止事务
            try:
                if _pg_enabled():
                    conn.execute(
                        "ALTER TABLE cluster_leases ADD COLUMN IF NOT EXISTS "
                        "group_id TEXT NOT NULL DEFAULT 'default'")
                else:
                    conn.execute(
                        "ALTER TABLE cluster_leases ADD COLUMN "
                        "group_id TEXT NOT NULL DEFAULT 'default'")
            except Exception:
                pass  # SQLite 已有 group_id 列；旧行由 ALTER 默认值回填为 default
            shapes_ok = False
            try:
                conn.execute("SAVEPOINT cluster_shapes_ddl")
                conn.execute(_CLUSTER_LEASE_SHAPES_DDL)
                conn.execute("RELEASE SAVEPOINT cluster_shapes_ddl")
                shapes_ok = True
            except Exception:
                try:
                    conn.execute(
                        "ROLLBACK TO SAVEPOINT cluster_shapes_ddl")
                    conn.execute("RELEASE SAVEPOINT cluster_shapes_ddl")
                except Exception:
                    pass
                logger.warning(
                    "cluster_lease_shapes DDL 失败，跳过形状恢复", exc_info=True)
            # 过期只转 unknown，绝不转 released；重启后仍须恢复原卡占用。
            conn.execute(
                "UPDATE cluster_leases SET state='unknown', updated=? "
                "WHERE state='active' AND expires_at > 0 AND expires_at <= ?",
                (now, now))
            conn.commit()
            # epoch 下限用聚合查询：released / unknown / active 都贡献该
            # server 的最大 epoch，且不随租约历史增长而读取全表。
            epoch_rows = conn.execute(
                "SELECT server_id, MAX(epoch) FROM cluster_leases "
                "GROUP BY server_id").fetchall()
            # active 与 unknown 都装回活动账本：unknown 不是空闲，必须等待
            # 节点显式 release（带 lease_id/epoch）后才允许回填。
            rows = conn.execute(
                "SELECT lease_id,server_id,domain,gpus,workers,mem_budget_mb,"
                "epoch,state,expires_at,created,group_id FROM cluster_leases "
                "WHERE state='active' OR state='unknown'").fetchall()
            shape_rows = []
            if shapes_ok:
                try:
                    shape_rows = conn.execute(
                        "SELECT s.lease_id, s.shape FROM cluster_lease_shapes s "
                        "JOIN cluster_leases l ON l.lease_id=s.lease_id "
                        "WHERE l.state IN ('active','unknown')").fetchall()
                except Exception:
                    logger.warning(
                        "cluster_lease_shapes 读取失败，跳过形状恢复",
                        exc_info=True)
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                    shape_rows = []
        finally:
            conn.close()
        for sid, max_epoch in epoch_rows:
            _cluster_epoch[sid] = max(_cluster_epoch.get(sid, 0),
                                      int(max_epoch or 0))
        for r in rows:
            (lid, sid, dom, gpus, workers, mem, epoch, state, exp, created,
             group_id) = r
            try:
                gset = {int(g) for g in json.loads(gpus or "[]")}
            except Exception:
                gset = set()
            _cluster_leases[lid] = {
                "lease_id": lid, "server_id": sid, "domain": dom,
                "gpus": gset, "workers": int(workers or 0),
                "mem_budget_mb": int(mem or 0),
                "group_id": _cluster_stored_group_id(group_id),
                "epoch": int(epoch or 0),
                "state": state, "expires_at": float(exp or 0),
                "created": float(created or 0)}
        _cluster_lease_shapes.clear()
        for lid, raw_shape in shape_rows:
            try:
                parsed = json.loads(raw_shape or "")
            except Exception:
                continue
            norm = placement_runtime.normalize_group_shape(parsed)
            if norm is not None:
                _cluster_lease_shapes[str(lid)] = norm
        _cluster_ready = True
        _cluster_sweeper = threading.Thread(target=_cluster_sweep_loop,
                                            name="cluster-sweep", daemon=True)
        _cluster_sweeper.start()


def _cluster_free_gpus(server_id, need=None):
    managed = set(_cluster_managed(server_id))
    busy = set()
    for l in _cluster_leases.values():
        if (l["server_id"] == server_id
                and l["state"] in ("active", "unknown", "draining", "expired")):
            busy |= l["gpus"]
    free = managed - busy
    if need is not None:
        return need <= free
    return sorted(free)


# ---- P0a 只读观测：槽位 / 域资源形状快照（不参与任何控制决策） ----
# 仅从现有配置、Agent 缓存与租约账本构造独立影子视图；不调用 acquire/
# release/grant，不写租约或 settings，不修改调度/路由/模型生命周期。
_CLUSTER_SHAPE_MODEL_KEYS = (
    "gpus", "workers", "cards", "concurrency", "workers_map",
    "instances", "lora_reserve_base",
)


def _cluster_as_int(value, default=0):
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _cluster_as_float(value, default=0.0):
    if isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _cluster_gpu_int_list(raw):
    """把 GPU 列表/gpus 字段归一化为去重升序整数列表（失败项忽略）。"""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            raw = []
    if not isinstance(raw, (list, tuple, set)):
        return []
    out = []
    for item in raw:
        if isinstance(item, dict):
            item = item.get("index")
        if isinstance(item, bool):
            continue
        try:
            g = int(item)
        except (TypeError, ValueError):
            continue
        if g < 0:
            continue
        if g not in out:
            out.append(g)
    out.sort()
    return out


def _cluster_copy_shape_models(raw):
    """逐模型复制资源形状字段；白名单字段，保留原始 gpus/workers/cards。"""
    if not isinstance(raw, dict):
        return {}
    out = {}
    for model, cfg in raw.items():
        if not isinstance(cfg, dict):
            continue
        item = {}
        for key in _CLUSTER_SHAPE_MODEL_KEYS:
            if key not in cfg:
                continue
            val = cfg[key]
            if key == "gpus" and isinstance(val, (list, tuple)):
                item[key] = list(val)
            else:
                item[key] = copy.deepcopy(val)
        out[str(model)] = item
    return out


def _cluster_domain_shapes(server):
    """按域逐模型返回资源形状：不合并各模型卡集，不解析/调度模型。"""
    server = server if isinstance(server, dict) else {}
    sid = str(server.get("id") or "")
    source = "local" if sid == "local" else "server"
    domains = server.get("domains")
    if not isinstance(domains, dict):
        return []
    out = []
    for dom, cfg in domains.items():
        if not isinstance(cfg, dict):
            continue
        out.append({
            "server_id": sid,
            "domain": str(dom),
            "enabled": bool(cfg.get("enabled")),
            "managed": bool(cfg.get("managed")),
            "source": source,
            "models": _cluster_copy_shape_models(cfg.get("models")),
        })
    return out


def _cluster_local_server_cfg():
    """把本机 settings 整理成与远端 server 同构的只读形状来源。"""
    img_models = _settings.get("img_models")
    img_models = img_models if isinstance(img_models, dict) else {}
    tts_models = _settings.get("tts_models")
    tts_models = tts_models if isinstance(tts_models, dict) else {}
    asr_models = _settings.get("asr_models")
    asr_models = asr_models if isinstance(asr_models, dict) else {}
    ocr_models = _settings.get("ocr_models")
    ocr_models = ocr_models if isinstance(ocr_models, dict) else {}
    paddleocr_models = _settings.get("paddleocr_models")
    paddleocr_models = (paddleocr_models
                        if isinstance(paddleocr_models, dict) else {})

    def _subset(src, domain):
        allowed = _CLUSTER_MODEL_DOMAINS.get(domain, ())
        return {m: cfg for m, cfg in src.items() if m in allowed}

    return {
        "id": "local",
        "reserved_gpus": list(_settings.get("reserved_gpus") or []),
        "domains": {
            "IMG": {"enabled": _local_domain_on("IMG"), "managed": True,
                    "models": _subset(img_models, "IMG"),
                    "model_enabled": dict(_settings.get("model_enabled")
                                          or {})},
            "VID": {"enabled": _local_domain_on("VID"), "managed": True,
                    "models": _subset(img_models, "VID"),
                    "model_enabled": dict(_settings.get("model_enabled")
                                          or {})},
            "TTS": {"enabled": _local_domain_on("TTS"), "managed": True,
                    "models": copy.deepcopy(tts_models)},
            "ASR": {"enabled": _local_domain_on("ASR"), "managed": True,
                    "models": copy.deepcopy(asr_models)},
            "OCR": {"enabled": _local_domain_on("OCR"), "managed": True,
                    "models": copy.deepcopy(ocr_models)},
            "PADDLEOCR": {"enabled": _local_domain_on("PADDLEOCR"),
                          "managed": True,
                          "models": copy.deepcopy(paddleocr_models)},
        },
    }


def _cluster_slot_view(server_id, agent_status, leases):
    """构造单服务器只读槽位视图；跨服同号 GPU 按 server_id 隔离。

    state: free / held / reserved / unknown；health: ok / offline / unknown。
    离线、reserved、过期或已释放租约涉及的槽位都不展示为确定 free。
    """
    sid = str(server_id or "")
    status = agent_status if isinstance(agent_status, dict) else {}
    online = bool(status.get("online"))
    has_status = bool(status)
    live = _cluster_gpu_int_list(status.get("gpus") or [])
    live_set = set(live)

    srv = None if sid == "local" else _server_cfg_by_id(sid)
    disabled = sid != "local" and (not srv or not srv.get("enabled", True))
    if disabled:
        online = False
        has_status = False
        live = []
        live_set = set()
    if sid == "local":
        reserved_raw = _settings.get("reserved_gpus") or []
        cached_raw = []
    else:
        reserved_raw = (srv or {}).get("reserved_gpus") or []
        cached_raw = list((srv or {}).get("gpus_cached") or [])
        mgc = (srv or {}).get("managed_gpus_cached")
        if isinstance(mgc, list):
            cached_raw.extend(mgc)
    reserved = set(_cluster_gpu_int_list(reserved_raw))
    if disabled:
        cached_raw = []

    rel_leases = []
    for l in (leases or []):
        if not isinstance(l, dict):
            continue
        if str(l.get("server_id") or "") != sid:
            continue
        rel_leases.append({
            "lease_id": str(l.get("lease_id") or ""),
            "domain": str(l.get("domain") or ""),
            "gpus": set(_cluster_gpu_int_list(l.get("gpus"))),
            "state": str(l.get("state") or ""),
            "expires_at": _cluster_as_float(l.get("expires_at"), 0.0),
        })

    indices = set()
    if online:
        indices.update(live)
    else:
        indices.update(_cluster_gpu_int_list(cached_raw))
    indices.update(reserved)
    for l in rel_leases:
        indices.update(l["gpus"])

    now = time.time()
    active_by_gpu = {}
    nonactive_gpus = set()
    expired_gpus = set()
    for l in rel_leases:
        occupied = l["state"] in ("active", "unknown", "draining", "expired")
        expired = occupied and (l["state"] != "active" or (
            l["expires_at"] > 0 and l["expires_at"] <= now))
        if occupied:
            for g in l["gpus"]:
                active_by_gpu.setdefault(g, []).append(l)
                if expired:
                    expired_gpus.add(g)
        else:
            nonactive_gpus.update(l["gpus"])

    slots = []
    for gpu in sorted(indices):
        active = sorted(active_by_gpu.get(gpu, []),
                        key=lambda x: (x["lease_id"], x["domain"]))
        lease = active[0] if active else None
        is_reserved = gpu in reserved
        if online:
            health = "ok" if gpu in live_set else "unknown"
        elif has_status:
            health = "offline"
        else:
            health = "unknown"
        holder = None
        lease_id = None
        if lease is not None:
            holder = lease["domain"] or None
            lease_id = lease["lease_id"] or None
        if is_reserved:
            state = "reserved"
        elif lease is not None and gpu not in expired_gpus:
            state = "held"
        elif lease is not None and gpu in expired_gpus:
            state = "unknown"
        elif gpu in nonactive_gpus:
            state = "unknown"
        elif not online:
            state = "unknown"
        elif gpu not in live_set:
            state = "unknown"
        else:
            state = "free"
        slots.append({
            "server_id": sid,
            "gpu": gpu,
            "state": state,
            "holder": holder,
            "lease_id": lease_id,
            "health": health,
            "reserved": is_reserved,
        })
    return slots


def _cluster_observation_snapshot():
    """只读观测快照：slots / shapes / leases / waiting / domains。

    锁内只复制租约、waiter、心跳状态；锁外读取 Agent 缓存并构造视图。
    waiting 只来自现有 _cluster_waiters（P0/P1/扩容租约 waiter），不包含
    P2C HTTP 放置 waiter，也不代表全域任务队列。
    """
    with _cluster_cv:
        raw_leases = []
        for l in _cluster_leases.values():
            if not isinstance(l, dict):
                continue
            raw_leases.append({
                "lease_id": str(l.get("lease_id") or ""),
                "server_id": str(l.get("server_id") or ""),
                "domain": str(l.get("domain") or ""),
                "group_id": _cluster_stored_group_id(l.get("group_id")),
                "gpus": _cluster_gpu_int_list(l.get("gpus")),
                "workers": _cluster_as_int(l.get("workers"), 0),
                "mem_budget_mb": _cluster_as_int(
                    l.get("mem_budget_mb"), 0),
                "epoch": _cluster_as_int(l.get("epoch"), 0),
                "state": str(l.get("state") or ""),
                "expires_at": _cluster_as_float(l.get("expires_at"), 0.0),
                "created": _cluster_as_float(l.get("created"), 0.0),
            })
        raw_waiters = []
        for w in list(_cluster_waiters):
            if not isinstance(w, dict):
                continue
            raw_waiters.append({
                "id": str(w.get("id") or ""),
                "server_id": str(w.get("server_id") or ""),
                "domain": str(w.get("domain") or ""),
                "group_id": _cluster_stored_group_id(w.get("group_id")),
                "gpus": _cluster_gpu_int_list(w.get("gpus")),
                "workers": _cluster_as_int(w.get("workers"), 0),
                "mem_budget_mb": _cluster_as_int(w.get("mem"), 0),
                "enqueued_at": _cluster_as_float(
                    w.get("enqueued_at"), 0.0),
                "granted": w.get("lease") is not None,
            })
        raw_status = []
        for (sid, dom), st in list(_cluster_status.items()):
            st = dict(st) if isinstance(st, dict) else {}
            raw_models = st.get("models")
            raw_status.append({
                "server_id": str(st.get("server_id") or sid),
                "domain": str(st.get("domain") or dom),
                "lease_id": str(st.get("lease_id") or ""),
                "epoch": _cluster_as_int(st.get("epoch"), 0),
                "active_jobs": _cluster_as_int(st.get("active_jobs"), 0),
                "queue_depth": _cluster_as_int(st.get("queue_depth"), 0),
                "oldest_wait_s": st.get("oldest_wait_s"),
                "loaded_raw": st.get("loaded"),
                "gpu_usage_raw": st.get("gpu_usage"),
                "models_raw": raw_models if isinstance(raw_models, list) else [],
                "updated": _cluster_as_float(st.get("updated"), 0.0),
            })

    leases_copy = sorted(raw_leases,
                         key=lambda x: (x["server_id"], x["lease_id"]))
    waiting_copy = []
    for pos, w in enumerate(sorted(
            raw_waiters, key=lambda x: x["enqueued_at"])):
        if w["granted"]:
            continue
        waiting_copy.append({
            "id": w["id"],
            "server_id": w["server_id"],
            "domain": w["domain"],
            "group_id": w["group_id"],
            "gpus": list(w["gpus"]),
            "workers": w["workers"],
            "mem_budget_mb": w["mem_budget_mb"],
            "enqueued_at": w["enqueued_at"],
            "position": pos + 1,
        })

    domains_copy = []
    for row in raw_status:
        try:
            loaded = json.loads(row.pop("loaded_raw") or "[]")
        except Exception:
            loaded = []
        try:
            gpu_usage = json.loads(row.pop("gpu_usage_raw") or "{}")
        except Exception:
            gpu_usage = {}
        row["loaded"] = loaded
        row["gpu_usage"] = gpu_usage
        row["models"] = copy.deepcopy(row.pop("models_raw", []))
        domains_copy.append(row)

    servers_cfg = [s for s in _servers_cfg() if isinstance(s, dict)]
    order = []
    seen = set()

    def _add_sid(sid):
        sid = str(sid or "")
        if not sid or sid in seen:
            return
        seen.add(sid)
        order.append(sid)

    _add_sid("local")
    for s in servers_cfg:
        _add_sid(s.get("id"))
    for l in leases_copy:
        _add_sid(l["server_id"])
    for w in raw_waiters:
        _add_sid(w["server_id"])

    slots = []
    for sid in order:
        agent_status = _agent_status_get(sid)
        slots.extend(_cluster_slot_view(sid, agent_status, leases_copy))

    cfg_by_id = {}
    for s in servers_cfg:
        sid = str(s.get("id") or "")
        if sid and sid not in cfg_by_id:
            cfg_by_id[sid] = s
    local_cfg = _cluster_local_server_cfg()
    shapes = []
    for sid in order:
        if sid == "local":
            shapes.extend(_cluster_domain_shapes(local_cfg))
        elif sid in cfg_by_id:
            shapes.extend(_cluster_domain_shapes(cfg_by_id[sid]))

    return {
        "slots": slots,
        "shapes": shapes,
        "leases": leases_copy,
        "waiting": waiting_copy,
        "domains": domains_copy,
    }


def _cluster_write_lease(l):
    gid = _cluster_stored_group_id(l.get("group_id"))
    conn = db()
    try:
        vals = (json.dumps(sorted(l["gpus"])), l["workers"], l["mem_budget_mb"],
                gid, l["epoch"], l["state"], l["expires_at"], time.time(),
                l["lease_id"])
        cur = conn.execute(
            "UPDATE cluster_leases SET gpus=?, workers=?, mem_budget_mb=?, "
            "group_id=?, epoch=?, state=?, expires_at=?, updated=? "
            "WHERE lease_id=?", vals)
        if cur.rowcount == 0:
            conn.execute(
                "INSERT INTO cluster_leases(lease_id,server_id,domain,gpus,workers,"
                "mem_budget_mb,group_id,epoch,state,expires_at,created,updated) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (l["lease_id"], l["server_id"], l["domain"],
                 json.dumps(sorted(l["gpus"])), l["workers"],
                 l["mem_budget_mb"], gid, l["epoch"], l["state"],
                 l["expires_at"], l["created"], time.time()))
        conn.commit()
    finally:
        conn.close()


def _cluster_grant(server_id, domain, gpus, workers, mem, ttl_s,
                   group_id="default"):
    gid = _cluster_group_id(group_id)
    next_epoch = int(_cluster_epoch.get(server_id, 0)) + 1
    now = time.time()
    lid = "lease-" + uuid.uuid4().hex[:12]
    l = {"lease_id": lid, "server_id": server_id, "domain": domain,
         "group_id": gid, "gpus": {int(g) for g in (gpus or [])},
         "workers": int(workers or 0), "mem_budget_mb": int(mem or 0),
         "epoch": next_epoch, "state": "active",
         "expires_at": (now + ttl_s) if ttl_s else 0.0, "created": now}
    _cluster_write_lease(l)
    _cluster_epoch[server_id] = next_epoch
    _cluster_leases[lid] = l
    return l


def _cluster_expire_locked(l, now=None):
    """过期 active 转 unknown；数据库成功后才发布内存状态。"""
    now = time.time() if now is None else float(now)
    if not (l["state"] == "active" and l["expires_at"]
            and l["expires_at"] <= now):
        return False
    updated = dict(l)
    updated["state"] = "unknown"
    _cluster_write_lease(updated)
    l["state"] = "unknown"
    return True


def _cluster_release_locked(lease_id, epoch=None):
    l = _cluster_leases.get(lease_id)
    if not l or l["state"] not in ("active", "unknown"):
        return False
    if epoch is not None and int(epoch) != l["epoch"]:
        return False
    updated = dict(l)
    updated["state"] = "released"
    _cluster_write_lease(updated)
    l["state"] = "released"
    return True


def _cluster_dispatch_waiters_locked():
    """回填：按 enqueued_at 顺序，能放下的就授予。"""
    changed = False
    ordered = sorted(_cluster_waiters, key=lambda w: w["enqueued_at"])
    remain = []
    for w in ordered:
        if w["lease"] is not None:
            remain.append(w)
            continue
        # drain 期间不授予存量 waiter：保留在队列，由原 wait_s 超时自然退出；
        # 解除 drain 后下一轮 dispatch 可正常授予。
        if _cluster_server_draining(w["server_id"]):
            remain.append(w)
            continue
        # 与新 acquire 同一道门：禁用/删除服务器的存量 waiter 不得授予；
        # 同域 unknown 未解除时也不能换张卡绕过。
        if not _cluster_server_ok(w["server_id"]):
            remain.append(w)
            continue
        now = time.time()
        blocked = False
        for l in _cluster_leases.values():
            if l["server_id"] != w["server_id"] or l["domain"] != w["domain"]:
                continue
            _cluster_expire_locked(l, now)
            if l["state"] in ("unknown", "draining", "expired"):
                blocked = True
        if blocked:
            remain.append(w)
            continue
        if w["gpus"] and w["gpus"] <= set(_cluster_free_gpus(w["server_id"])):
            l = _cluster_grant(
                w["server_id"], w["domain"], w["gpus"], w["workers"],
                w["mem"], w.get("ttl_s", 0),
                _cluster_stored_group_id(w.get("group_id")))
            w["lease"] = l
            changed = True
        remain.append(w)
    _cluster_waiters[:] = remain
    if changed:
        _cluster_cv.notify_all()
    return changed


def _cluster_lease_history_cleanup_once(now=None):
    """删除过期 released 历史，保留每服务器最大 epoch 下界。

    只清理数据库历史，不修改内存 `_cluster_leases`，因此不改变现有观测
    中 released 槽位的保守 unknown 语义。`updated<=0` 视为未知时间，保留。
    lease 历史删除与 shape 孤儿清理使用独立连接/事务：openGauss 中 shape
    语句失败不会使已执行的 lease 删除被连带回滚，且 deleted 仅在提交后返回。
    """
    now = time.time() if now is None else float(now)
    cutoff = now - _CLUSTER_HISTORY_TTL_S
    deleted = 0
    conn = db()
    try:
        rows = conn.execute(
            "SELECT server_id, MAX(epoch) FROM cluster_leases "
            "GROUP BY server_id").fetchall()
        for sid, max_epoch in rows:
            cur = conn.execute(
                "DELETE FROM cluster_leases WHERE server_id=? "
                "AND state='released' AND updated > 0 AND updated < ? "
                "AND epoch < ?",
                (sid, cutoff, int(max_epoch or 0)))
            deleted += max(0, int(cur.rowcount or 0))
        conn.commit()
    finally:
        conn.close()
    # 联动清理不存在 lease 的形状行（独立事务，失败不影响已提交的 lease 删除）
    orphan_shape_ids = []
    conn = db()
    try:
        conn.execute(_CLUSTER_LEASE_SHAPES_DDL)
        orphan_shape_ids = [r[0] for r in conn.execute(
            "SELECT s.lease_id FROM cluster_lease_shapes s "
            "WHERE NOT EXISTS (SELECT 1 FROM cluster_leases l "
            "WHERE l.lease_id=s.lease_id)").fetchall()]
        conn.execute(
            "DELETE FROM cluster_lease_shapes WHERE NOT EXISTS ("
            "SELECT 1 FROM cluster_leases l "
            "WHERE l.lease_id=cluster_lease_shapes.lease_id)")
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        orphan_shape_ids = []
        logger.warning(
            "cluster lease shape history cleanup failed", exc_info=True)
    finally:
        conn.close()
    for lid in orphan_shape_ids:
        _cluster_lease_shapes.pop(str(lid), None)
    try:
        _cluster_placement_attempts_cleanup_once(now)
    except Exception:
        logger.warning(
            "cluster placement attempt cleanup failed", exc_info=True)
    return deleted


def _cluster_sweep_once(now=None):
    """执行一轮 TTL 与 waiter 对账；过期只转 unknown，不产生空闲卡。
    同步触发中心放置 sweep/notify（有界工作线程执行），并按时（默认每小时，
    挂在现有 5s sweep 上）清理过期防重放 tombstone，不依赖心跳/API。"""
    global _cluster_placement_attempts_next_cleanup
    now = time.time() if now is None else float(now)
    with _cluster_cv:
        for l in list(_cluster_leases.values()):
            _cluster_expire_locked(l, now)
        _cluster_dispatch_waiters_locked()
    _cluster_placement_notify()
    try:
        _placement_lease_cleanup_flush_pending(now)
    except Exception:
        logger.warning(
            "cluster lease shape cleanup retry failed", exc_info=True)
    if now >= _cluster_placement_attempts_next_cleanup:
        try:
            _cluster_placement_attempts_cleanup_once(now)
            _cluster_placement_attempts_next_cleanup = (
                now + float(_CLUSTER_PLACEMENT_ATTEMPT_CLEANUP_INTERVAL_S))
        except Exception:
            # 失败按短退避重试（≤60s），避免每 5s sweep 刷屏重试
            _cluster_placement_attempts_next_cleanup = (
                now + min(
                    float(_CLUSTER_PLACEMENT_ATTEMPT_CLEANUP_INTERVAL_S),
                    60.0))
            logger.warning(
                "cluster placement attempt cleanup failed", exc_info=True)


def _cluster_sweep_loop():
    next_history = time.time() + 55  # 启动后至少 60s（首次 5s tick 后）
    while True:
        time.sleep(5)
        try:
            _cluster_sweep_once()
            # 历史清理不持有租约锁，不阻塞授予/释放；失败留到次日重试。
            now = time.time()
            if now >= next_history:
                next_history = now + 86400
                _cluster_lease_history_cleanup_once(now)
        except Exception:
            logger.warning("cluster sweep failed", exc_info=True)


def _cluster_acquire(server_id, domain, gpus, workers, mem, ttl_s, wait_s,
                     group_id="default"):
    gid = _cluster_group_id(group_id)
    # drain 只拒绝新租约；release/renew 走独立路径，不在此拦截
    if _cluster_server_draining(server_id):
        raise ValueError("server_draining")
    gpus = {int(g) for g in (gpus or [])}
    if not gpus:
        raise ValueError("gpus 不能为空")
    managed = set(_cluster_managed(server_id))
    if not gpus <= managed:
        raise ValueError(f"gpus 必须属于受管卡 {sorted(managed)}")
    workers = int(workers or 0)
    mem = int(mem or 0)
    with _cluster_cv:
        _cluster_ensure()
        # 先处理同域过期租约，避免 sweeper 间隙复用。
        now = time.time()
        for l in _cluster_leases.values():
            if l["server_id"] != server_id or l["domain"] != domain:
                continue
            _cluster_expire_locked(l, now)
        # 同域未确认释放的租约（任意组）保守阻断新 acquire，不入队；
        # 该检查必须先于同组 active 幂等复用，避免同域 unknown 期间返回 200。
        if any(l["server_id"] == server_id and l["domain"] == domain
               and l["state"] in ("unknown", "draining", "expired")
               for l in _cluster_leases.values()):
            raise ValueError("同域存在未确认释放的租约")
        # 同组已有 active 租约：同形状幂等返回；形状不同原子 400，不改旧组。
        for l in _cluster_leases.values():
            if (l["server_id"] != server_id or l["domain"] != domain
                    or _cluster_stored_group_id(l.get("group_id")) != gid
                    or l["state"] != "active"):
                continue
            if (l["gpus"] == gpus and int(l["workers"]) == workers
                    and int(l["mem_budget_mb"]) == mem):
                return l
            raise ValueError("同组已有租约但形状不一致")
        # 同组并发/重试共享本组 waiter；不同组各自独立，不得合并/求并集。
        w = None
        for x in _cluster_waiters:
            if (x["server_id"] == server_id and x["domain"] == domain
                    and _cluster_stored_group_id(x.get("group_id")) == gid
                    and x.get("lease") is None):
                w = x
                break
        if w is not None:
            same_shape = (set(w["gpus"]) == gpus
                          and int(w.get("workers") or 0) == workers
                          and int(w.get("mem") or 0) == mem)
            if not same_shape:
                raise ValueError("同组已有等待请求但形状不一致")
            w["refs"] = int(w.get("refs") or 0) + 1
        else:
            if _cluster_free_gpus(server_id, gpus):
                return _cluster_grant(
                    server_id, domain, gpus, workers, mem, ttl_s, gid)
            w = {"id": "req-" + uuid.uuid4().hex[:12],
                 "server_id": server_id, "domain": domain,
                 "group_id": gid, "gpus": set(gpus),
                 "workers": workers, "mem": mem,
                 "enqueued_at": time.time(), "lease": None,
                 "ttl_s": int(ttl_s or 0), "refs": 1}
            _cluster_waiters.append(w)
        deadline = time.time() + max(0.0, float(wait_s or 0))
        while w["lease"] is None and time.time() < deadline:
            _cluster_cv.wait(min(1.0, max(0.05, deadline - time.time())))
        lease = w["lease"]
        # 只有最后一个订阅者离开且未授予时才移除 waiter；已授予或仍有其它
        # 订阅者等待时保留（授予后所有订阅者读取同一 lease_id/epoch）。
        w["refs"] = max(0, int(w.get("refs") or 1) - 1)
        if w["refs"] == 0:
            try:
                _cluster_waiters.remove(w)
            except ValueError:
                pass
        if lease is None:
            raise TimeoutError("等待 GPU 租约超时")
        # 共享 waiter 的其它订阅者可能已先返回并释放该租约；必须在锁内
        # 确认仍是当前 active 租约后才可返回，禁止返回 released/unknown 等。
        if (lease.get("state") != "active"
                or _cluster_leases.get(lease.get("lease_id")) is not lease):
            raise TimeoutError("等待的 GPU 租约已释放或失效")
        return lease


@app.post("/api/cluster/acquire")
def api_cluster_acquire(req: dict, request: Request):
    _require_admin(request)
    sid = str(req.get("server_id") or "local")
    if not _cluster_server_ok(sid):
        raise HTTPException(400, "阶段 A 仅支持 server_id=local")
    dom = str(req.get("domain") or "").upper()
    if dom not in _CLUSTER_DOMAINS:
        raise HTTPException(400, "domain 必须是 IMG/VID/TTS/ASR")
    try:
        l = _cluster_acquire(sid, dom,
                             req.get("gpus") or [], req.get("workers") or 0,
                             req.get("mem_budget_mb") or 0,
                             int(req.get("ttl_s") or 300),
                             int(req.get("wait_s") or 30),
                             group_id=req.get("group_id"))
    except TimeoutError as e:
        raise HTTPException(504, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "lease_id": l["lease_id"], "epoch": l["epoch"],
            "group_id": l.get("group_id", "default"),
            "gpus": sorted(l["gpus"]), "workers": l["workers"],
            "mem_budget_mb": l["mem_budget_mb"],
            "expires_at": l["expires_at"]}


@app.post("/api/cluster/release")
def api_cluster_release(req: dict, request: Request):
    _require_admin(request)
    if "gpus" in req:
        raise HTTPException(400, "release 必须整组释放，不接受 gpus")
    lid = str(req.get("lease_id") or "")
    dom = str(req.get("domain") or "").upper()
    epoch = req.get("epoch")
    if epoch is None:
        raise HTTPException(400, "epoch 必须提供")
    if not dom:
        raise HTTPException(400, "domain 必须提供")
    with _cluster_cv:
        _cluster_ensure()
        l = _cluster_leases.get(lid)
        # 管理员的显式 release 兼作退役/禁用服务器的人工强制恢复入口；
        # 不再要求服务器仍启用，否则 unknown 会失去清理路径。
        if not l or l["state"] not in ("active", "unknown"):
            raise HTTPException(404, "租约不存在或已释放")
        if l["domain"] != dom:
            raise HTTPException(403, "domain 与租约不匹配")
        if int(epoch) != int(l["epoch"]):
            raise HTTPException(409, "epoch 不匹配")
        ok = _cluster_release_locked(lid, int(epoch))
        if ok:
            _cluster_dispatch_waiters_locked()
    if ok:
        _cluster_placement_on_lease_released(lid)
    return {"ok": True}


@app.post("/api/cluster/renew")
def api_cluster_renew(req: dict, request: Request):
    _require_admin(request)
    lid = str(req.get("lease_id") or "")
    dom = str(req.get("domain") or "").upper()
    epoch = req.get("epoch")
    if epoch is None:
        raise HTTPException(400, "epoch 必须提供")
    if not dom:
        raise HTTPException(400, "domain 必须提供")
    with _cluster_cv:
        _cluster_ensure()
        l = _cluster_leases.get(lid)
        if not l or l["state"] != "active" or not _cluster_server_ok(l["server_id"]):
            raise HTTPException(404, "租约不存在或已释放")
        if l["domain"] != dom:
            raise HTTPException(403, "domain 与租约不匹配")
        if int(epoch) != int(l["epoch"]):
            raise HTTPException(409, "epoch 不匹配")
        if _cluster_expire_locked(l):
            raise HTTPException(404, "租约已过期，等待确认释放")
        ttl = int(req.get("ttl_s") or 300)
        updated = dict(l)
        updated["expires_at"] = (time.time() + ttl) if ttl else 0.0
        _cluster_write_lease(updated)
        l["expires_at"] = updated["expires_at"]
    return {"ok": True, "expires_at": l["expires_at"]}


@app.post("/api/cluster/lease/acquire")
def api_cluster_lease_acquire(req: dict, request: Request):
    """节点侧申请租约（X-Agent-Token，server_id 由令牌决定）。"""
    sid = _node_lease_auth(request)
    dom = str(req.get("domain") or "").upper()
    if dom not in _CLUSTER_DOMAINS:
        raise HTTPException(400, "domain 不合法")
    # 服务端夹紧等待/租约时长，避免单请求长期占用线程
    wait_s = max(0, min(int(req.get("wait_s") or 600), 600))
    ttl_s = max(30, min(int(req.get("ttl_s") or 900), 86400))
    try:
        l = _cluster_acquire(sid, dom, req.get("gpus") or [],
                             req.get("workers") or 0,
                             req.get("mem_budget_mb") or 0,
                             ttl_s, wait_s, group_id=req.get("group_id"))
    except TimeoutError:
        raise HTTPException(504, "等待 GPU 租约超时")
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "lease_id": l["lease_id"], "epoch": l["epoch"],
            "server_id": l["server_id"],
            "group_id": l.get("group_id", "default"),
            "gpus": sorted(l["gpus"]),
            "workers": l["workers"], "expires_at": l["expires_at"]}


# ==================== 中心放置运行时（0.39.83 Task6） ====================
_placement_manager_instance = None
_placement_manager_lock = threading.RLock()
_CLUSTER_PLACEMENT_TTL_S = 600.0


def _placement_candidates_for(domain, model, input_servers, now):
    return _cluster_placement_candidates(
        domain, model, now=now, input_servers=input_servers)


def _placement_acquire_candidate(candidate, ttl_s):
    """创建或复用不可变租约组；复用必须匹配完整形状（含 workers_map/
    cards/capacity），不复用形状不明或变化的历史组。"""
    if not isinstance(candidate, dict):
        return None
    shape = placement_runtime.normalize_group_shape({
        "gpus": candidate.get("gpus"),
        "workers": candidate.get("group_workers",
                                 candidate.get("workers")),
        "mem_budget_mb": candidate.get("mem",
                                       candidate.get("mem_budget_mb", 0)),
        "cards": candidate.get("cards"),
        "capacity": candidate.get("capacity"),
        "workers_map": candidate.get("workers_map"),
    })
    if shape is None:
        return None
    sid = candidate.get("server_id")
    dom = str(candidate.get("domain") or "").upper()
    gid = candidate.get("group_id")
    if (not isinstance(sid, str) or not sid or dom not in _CLUSTER_DOMAINS
            or not isinstance(gid, str) or not gid):
        return None
    try:
        _cluster_group_id(gid)
    except ValueError:
        return None
    gpus = list(shape["gpus"])
    workers = int(shape["workers"])
    mem = int(shape["mem_budget_mb"])
    ttl = int(ttl_s or 0)
    with _cluster_cv:
        _cluster_ensure()
        now = time.time()
        for l in list(_cluster_leases.values()):
            if l["server_id"] != sid or l["domain"] != dom:
                continue
            _cluster_expire_locked(l, now)
        existing = None
        for l in _cluster_leases.values():
            if (l["server_id"] == sid and l["domain"] == dom
                    and _cluster_stored_group_id(l.get("group_id")) == gid
                    and l["state"] == "active"):
                if existing is not None:
                    return None
                existing = l
        created = existing is None
        if not created:
            l = existing
            if (set(l.get("gpus") or []) != set(gpus)
                    or int(l.get("workers") or 0) != workers
                    or int(l.get("mem_budget_mb") or 0) != mem):
                return None
            stored = _cluster_lease_shapes.get(l["lease_id"])
            if stored is None or stored != shape:
                return None
        try:
            lease = _cluster_acquire(
                sid, dom, gpus, workers, mem, ttl, 0, group_id=gid)
        except (TimeoutError, ValueError):
            return None
        except placement_runtime.PlacementError:
            raise
        except Exception as exc:
            logger.warning("placement lease acquire failed", exc_info=True)
            raise placement_runtime.PlacementStorageError(
                "租约存储故障") from exc
        if not created:
            if lease.get("lease_id") != existing.get("lease_id"):
                return None
        else:
            try:
                _cluster_lease_shape_put(lease, shape)
            except Exception as exc:
                logger.warning(
                    "placement lease shape store failed", exc_info=True)
                try:
                    if _cluster_release_locked(
                            lease["lease_id"], lease["epoch"]):
                        _cluster_dispatch_waiters_locked()
                except Exception:
                    pass
                raise placement_runtime.PlacementStorageError(
                    "租约形状存储故障") from exc
        return {
            "lease_id": lease["lease_id"],
            "server_id": lease["server_id"],
            "domain": lease["domain"],
            "group_id": _cluster_stored_group_id(lease.get("group_id")),
            "gpus": sorted(int(g) for g in lease["gpus"]),
            "workers": int(lease["workers"]),
            "mem_budget_mb": int(lease["mem_budget_mb"]),
            "epoch": int(lease["epoch"]),
            "state": lease["state"],
            "expires_at": float(lease.get("expires_at") or 0.0),
            "created_new": bool(created),
            "shape": copy.deepcopy(shape),
        }


def _placement_release_lease(lease_id, epoch):
    """放置预分配撤销：manager 已复验新组从未 adopt/sent（或明确 not_admitted）
    且无其它引用/adopt/pending、lease/epoch/完整形状一致；自动释放仅允许
    active 租约。unknown 只能走既有显式节点/管理员确认释放路径，不得仅凭
    进程内 sent/adopted 标志（进程重启后无法证明未发送）自动释放。"""
    with _cluster_cv:
        _cluster_ensure()
        l = _cluster_leases.get(str(lease_id or ""))
        if not l or l.get("state") != "active":
            return False
        ok = _cluster_release_locked(lease_id, epoch)
        if ok:
            _cluster_dispatch_waiters_locked()
        return bool(ok)


def _placement_lease_get(lease_id):
    try:
        with _cluster_cv:
            _cluster_ensure()
            l = _cluster_leases.get(str(lease_id or ""))
            if not l:
                return None
            now = time.time()
            if l["state"] == "active":
                _cluster_expire_locked(l, now)
            out = {
                "lease_id": l["lease_id"],
                "server_id": l["server_id"],
                "domain": l["domain"],
                "group_id": _cluster_stored_group_id(l.get("group_id")),
                "gpus": sorted(int(g) for g in l["gpus"]),
                "workers": int(l["workers"]),
                "mem_budget_mb": int(l["mem_budget_mb"]),
                "epoch": int(l["epoch"]),
                "state": l["state"],
                "expires_at": float(l.get("expires_at") or 0.0),
                "created": float(l.get("created") or 0.0),
            }
            shape = _cluster_lease_shapes.get(l["lease_id"])
            if shape is not None:
                out["shape"] = copy.deepcopy(shape)
            return out
    except placement_runtime.PlacementError:
        raise
    except Exception as exc:
        # DB/ensure/expire 写失败不得被映射成 410；状态未被 _cluster_expire_locked
        # 发布修改，保持 active 并返回 503。
        logger.warning("placement lease lookup failed", exc_info=True)
        raise placement_runtime.PlacementStorageError(
            "租约存储故障") from exc


def _placement_lease_tx(fn):
    """adopt/对象解析/commit 的租约事务：在 manager._lock -> _cluster_cv
    锁序下持 cluster 锁执行 fn；入口 _cluster_ensure 异常包 503，防止
    adopt/对象注册落 500。"""
    with _cluster_cv:
        try:
            _cluster_ensure()
        except placement_runtime.PlacementError:
            raise
        except Exception as exc:
            logger.warning("placement lease tx ensure failed", exc_info=True)
            raise placement_runtime.PlacementStorageError(
                "租约存储故障") from exc
        return fn()


_PLACEMENT_LEASE_CLEANUP_LOCK = threading.Lock()
_PLACEMENT_LEASE_CLEANUP_STATE = {"fail_until": 0.0, "pending": set()}
_PLACEMENT_LEASE_CLEANUP_RETRY_S = 60.0
_PLACEMENT_LEASE_CLEANUP_PENDING_MAX = 1024


def _placement_lease_cleanup(lease_id, now=None):
    lid = str(lease_id or "")
    if not lid:
        return
    with _cluster_cv:
        l = _cluster_leases.get(lid)
        if l and l.get("state") in ("active", "unknown"):
            return
    now = time.time() if now is None else float(now)
    with _PLACEMENT_LEASE_CLEANUP_LOCK:
        state = _PLACEMENT_LEASE_CLEANUP_STATE
        if now < float(state.get("fail_until") or 0.0):
            pending = state.setdefault("pending", set())
            if len(pending) < _PLACEMENT_LEASE_CLEANUP_PENDING_MAX:
                pending.add(lid)
            return
    try:
        conn = db()
        try:
            conn.execute(_CLUSTER_LEASE_SHAPES_DDL)
            conn.execute(
                "DELETE FROM cluster_lease_shapes WHERE lease_id=?", (lid,))
            conn.commit()
        finally:
            conn.close()
    except Exception:
        with _PLACEMENT_LEASE_CLEANUP_LOCK:
            state = _PLACEMENT_LEASE_CLEANUP_STATE
            state["fail_until"] = now + _PLACEMENT_LEASE_CLEANUP_RETRY_S
            pending = state.setdefault("pending", set())
            if len(pending) < _PLACEMENT_LEASE_CLEANUP_PENDING_MAX:
                pending.add(lid)
        logger.warning("cluster lease shape cleanup failed", exc_info=True)
        return
    with _cluster_cv:
        _cluster_lease_shapes.pop(lid, None)
    with _PLACEMENT_LEASE_CLEANUP_LOCK:
        _PLACEMENT_LEASE_CLEANUP_STATE.setdefault("pending", set()).discard(lid)


def _placement_lease_cleanup_flush_pending(now=None):
    """sweep 重试释放时失败的 shape 清理（冷却期满后批量补齐）。"""
    now = time.time() if now is None else float(now)
    with _PLACEMENT_LEASE_CLEANUP_LOCK:
        state = _PLACEMENT_LEASE_CLEANUP_STATE
        pending = state.get("pending") or set()
        if not pending or now < float(state.get("fail_until") or 0.0):
            return 0
        items = list(pending)
    done = 0
    for lid in items:
        _placement_lease_cleanup(lid, now=now)
        with _PLACEMENT_LEASE_CLEANUP_LOCK:
            if lid not in (_PLACEMENT_LEASE_CLEANUP_STATE.get("pending")
                           or set()):
                done += 1
    return done


_CLUSTER_PLACEMENT_ATTEMPTS_LOCK = threading.RLock()
_CLUSTER_PLACEMENT_ATTEMPTS_SCHEMA_KEY = None
_CLUSTER_PLACEMENT_ATTEMPTS_DDL = """CREATE TABLE IF NOT EXISTS cluster_placement_attempts(
    owner TEXT NOT NULL,
    request_id TEXT NOT NULL,
    attempt_id TEXT NOT NULL,
    state TEXT NOT NULL,
    placement_id TEXT,
    updated DOUBLE PRECISION,
    expires_at DOUBLE PRECISION,
    PRIMARY KEY(owner, request_id, attempt_id))"""
try:
    _CLUSTER_PLACEMENT_ATTEMPT_RETENTION_S = max(
        86400.0, float(os.environ.get(
            "IMAGEHUB_PLACEMENT_ATTEMPT_RETENTION_S",
            str(max(_CLUSTER_HISTORY_TTL_S, 86400)))))
except (TypeError, ValueError):
    _CLUSTER_PLACEMENT_ATTEMPT_RETENTION_S = 604800.0


def _bounded_env_int(name, default, minimum, maximum):
    """有界数值配置：无效值回退 default，越界夹紧到 [minimum, maximum]。"""
    raw = os.environ.get(name)
    if raw is None:
        return int(default)
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return int(default)
    return max(int(minimum), min(int(maximum), value))


def _bounded_config_int(value, default, minimum, maximum):
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = int(default)
    return max(int(minimum), min(int(maximum), number))


_CLUSTER_PLACEMENT_ATTEMPT_MAX_PER_OWNER_DEFAULT = 1024
_CLUSTER_PLACEMENT_ATTEMPT_MAX_GLOBAL_DEFAULT = 100000
_CLUSTER_PLACEMENT_ATTEMPT_MAX_PER_OWNER = _bounded_env_int(
    "IMAGEHUB_PLACEMENT_ATTEMPT_MAX_PER_OWNER",
    _CLUSTER_PLACEMENT_ATTEMPT_MAX_PER_OWNER_DEFAULT, 1, 100000)
_CLUSTER_PLACEMENT_ATTEMPT_MAX_GLOBAL = _bounded_env_int(
    "IMAGEHUB_PLACEMENT_ATTEMPT_MAX_GLOBAL",
    _CLUSTER_PLACEMENT_ATTEMPT_MAX_GLOBAL_DEFAULT, 1, 1000000)
_CLUSTER_PLACEMENT_ATTEMPT_CLEANUP_INTERVAL_S = _bounded_env_int(
    "IMAGEHUB_PLACEMENT_ATTEMPT_CLEANUP_INTERVAL_S", 3600, 5, 86400)
_cluster_placement_attempts_next_cleanup = 0.0


def _placement_attempt_max_per_owner():
    raw = os.environ.get("IMAGEHUB_PLACEMENT_ATTEMPT_MAX_PER_OWNER")
    if raw is not None:
        return _bounded_env_int(
            "IMAGEHUB_PLACEMENT_ATTEMPT_MAX_PER_OWNER",
            _CLUSTER_PLACEMENT_ATTEMPT_MAX_PER_OWNER, 1, 100000)
    return _bounded_config_int(
        _CLUSTER_PLACEMENT_ATTEMPT_MAX_PER_OWNER,
        _CLUSTER_PLACEMENT_ATTEMPT_MAX_PER_OWNER_DEFAULT, 1, 100000)


def _placement_attempt_max_global():
    raw = os.environ.get("IMAGEHUB_PLACEMENT_ATTEMPT_MAX_GLOBAL")
    if raw is not None:
        return _bounded_env_int(
            "IMAGEHUB_PLACEMENT_ATTEMPT_MAX_GLOBAL",
            _CLUSTER_PLACEMENT_ATTEMPT_MAX_GLOBAL, 1, 1000000)
    return _bounded_config_int(
        _CLUSTER_PLACEMENT_ATTEMPT_MAX_GLOBAL,
        _CLUSTER_PLACEMENT_ATTEMPT_MAX_GLOBAL_DEFAULT, 1, 1000000)


def _placement_attempts_delete_expired_conn(conn, now):
    """按保留期删除过期 tombstone（不删除未到期行；调用方持共享锁）。"""
    now = float(now)
    cutoff = now - _CLUSTER_PLACEMENT_ATTEMPT_RETENTION_S
    cur = conn.execute(
        "DELETE FROM cluster_placement_attempts "
        "WHERE (expires_at > 0 AND expires_at <= ?) "
        "OR ((expires_at IS NULL OR expires_at <= 0) "
        "AND updated > 0 AND updated <= ?)", (now, cutoff))
    return max(0, int(cur.rowcount or 0))


def _placement_attempts_counts_conn(conn, owner):
    total = conn.execute(
        "SELECT COUNT(*) FROM cluster_placement_attempts"
    ).fetchone()[0]
    own = conn.execute(
        "SELECT COUNT(*) FROM cluster_placement_attempts WHERE owner=?",
        (owner,)).fetchone()[0]
    return int(total or 0), int(own or 0)


def _placement_attempts_schema_key():
    if _pg_enabled():
        return ("pg", os.environ.get("IMAGEHUB_PG_HOST", ""),
                os.environ.get("IMAGEHUB_PG_DB", ""),
                os.environ.get("IMAGEHUB_PG_SCHEMA", ""),
                "dsn" if os.environ.get("IMAGEHUB_PG_DSN") else "")
    return ("sqlite", os.path.realpath(DB_PATH))


def _placement_attempts_ensure(conn):
    """按后端+库位置缓存 schema-ready，避免每次检查/写入重复 DDL。"""
    global _CLUSTER_PLACEMENT_ATTEMPTS_SCHEMA_KEY
    key = _placement_attempts_schema_key()
    if _CLUSTER_PLACEMENT_ATTEMPTS_SCHEMA_KEY == key:
        return
    with _CLUSTER_PLACEMENT_ATTEMPTS_LOCK:
        if _CLUSTER_PLACEMENT_ATTEMPTS_SCHEMA_KEY == key:
            return
        conn.execute(_CLUSTER_PLACEMENT_ATTEMPTS_DDL)
        conn.commit()
        _CLUSTER_PLACEMENT_ATTEMPTS_SCHEMA_KEY = key


def _placement_attempt_check_sync(owner, request_id, attempt_id, now):
    """持久化防重放查询（按 owner 隔离）：同 owner 下同一
    (request_id,attempt_id) 在任何状态（含 ABORTED）且未过期即冲突；同
    request_id 仅存在非 ABORTED 且未过期记录时冲突（允许新 attempt_id）。
    不同 owner 不冲突且不泄露。新 key 受 per-owner/全局硬上限约束，满额
    返回 429（优先清理已过期 tombstone，但不淘汰未到期防重放记录）。"""
    own = str(owner or "")
    rid = str(request_id or "")
    aid = str(attempt_id or "")
    if not own or not rid or not aid:
        return None
    now = float(now)
    with _CLUSTER_PLACEMENT_ATTEMPTS_LOCK:
        conn = db()
        try:
            _placement_attempts_ensure(conn)
            row = conn.execute(
                "SELECT state FROM cluster_placement_attempts "
                "WHERE owner=? AND request_id=? AND attempt_id=? "
                "AND (expires_at IS NULL OR expires_at <= 0 "
                "OR expires_at > ?)",
                (own, rid, aid, now)
            ).fetchone()
            if row:
                return str(row[0])
            row = conn.execute(
                "SELECT state FROM cluster_placement_attempts "
                "WHERE owner=? AND request_id=? AND state != ? "
                "AND (expires_at IS NULL OR expires_at <= 0 "
                "OR expires_at > ?)",
                (own, rid,
                 placement_runtime.STATE_CENTER_ABORTED, now)
            ).fetchone()
            if row:
                return str(row[0])
            max_owner = _placement_attempt_max_per_owner()
            max_global = _placement_attempt_max_global()
            total, own_count = _placement_attempts_counts_conn(conn, own)
            if own_count >= max_owner or total >= max_global:
                # 仅在触顶时机会性清理过期 tombstone；未到期行绝不淘汰。
                if _placement_attempts_delete_expired_conn(conn, now):
                    conn.commit()
                    total, own_count = _placement_attempts_counts_conn(
                        conn, own)
                if own_count >= max_owner or total >= max_global:
                    raise placement_runtime.PlacementQuotaExceeded(
                        "placement 防重放记录配额已满")
            return None
        finally:
            conn.close()


def _placement_attempt_put_sync(record):
    """持久化 attempt 防重放记录（owner,request_id,attempt_id 键；任何状态
    含 ABORTED 均不可复用，终态淘汰/重启后仍 409；重试须新 attempt_id）。
    新 key 插入必须同时满足 per-owner 与全局硬上限（满额抛 429，不插入、
    不淘汰未到期防重放行）；已有 key 的状态更新不受上限阻断，保证正常
    ABORTED/终态落盘。使用共享锁+单连接事务，兼容 openGauss/SQLite 的
    UPDATE→INSERT（不使用 ON CONFLICT）。"""
    if not isinstance(record, dict):
        return
    own = str(record.get("owner") or "")
    rid = str(record.get("request_id") or "")
    aid = str(record.get("attempt_id") or "")
    state = str(record.get("state") or "")
    if not own or not rid or not aid or not state:
        raise ValueError("attempt tombstone 字段不完整")
    pid = str(record.get("placement_id") or "")
    try:
        updated = float(record.get("updated") or time.time())
    except (TypeError, ValueError):
        updated = time.time()
    try:
        expires = float(record.get("expires_at") or 0.0)
    except (TypeError, ValueError):
        expires = 0.0
    now = time.time()
    with _CLUSTER_PLACEMENT_ATTEMPTS_LOCK:
        conn = db()
        try:
            _placement_attempts_ensure(conn)
            row = conn.execute(
                "SELECT updated FROM cluster_placement_attempts "
                "WHERE owner=? AND request_id=? AND attempt_id=?",
                (own, rid, aid)).fetchone()
            if row is not None:
                if row[0] is not None:
                    try:
                        if float(row[0]) > updated:
                            return
                    except (TypeError, ValueError):
                        pass
                conn.execute(
                    "UPDATE cluster_placement_attempts SET state=?, "
                    "placement_id=?, updated=?, expires_at=? "
                    "WHERE owner=? AND request_id=? AND attempt_id=?",
                    (state, pid, updated, expires, own, rid, aid))
                conn.commit()
                return
            max_owner = _placement_attempt_max_per_owner()
            max_global = _placement_attempt_max_global()
            total, own_count = _placement_attempts_counts_conn(conn, own)
            if own_count >= max_owner or total >= max_global:
                if _placement_attempts_delete_expired_conn(conn, now):
                    conn.commit()
                    total, own_count = _placement_attempts_counts_conn(
                        conn, own)
                if own_count >= max_owner or total >= max_global:
                    raise placement_runtime.PlacementQuotaExceeded(
                        "placement 防重放记录配额已满")
            conn.execute(
                "INSERT INTO cluster_placement_attempts(owner,request_id,"
                "attempt_id,state,placement_id,updated,expires_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (own, rid, aid, state, pid, updated, expires))
            conn.commit()
        finally:
            conn.close()


def _cluster_placement_attempts_cleanup_once(now=None):
    """按时间保留期清理防重放 tombstone（与 put 共用锁/事务；不按数量洪流
    提前淘汰未到期记录）。"""
    now = time.time() if now is None else float(now)
    with _CLUSTER_PLACEMENT_ATTEMPTS_LOCK:
        conn = db()
        try:
            _placement_attempts_ensure(conn)
            deleted = _placement_attempts_delete_expired_conn(conn, now)
            conn.commit()
            return deleted
        finally:
            conn.close()


def _get_placement_manager():
    global _placement_manager_instance
    with _placement_manager_lock:
        if _placement_manager_instance is None:
            _placement_manager_instance = placement_runtime.PlacementManager(
                _placement_candidates_for, _placement_acquire_candidate,
                release_fn=_placement_release_lease,
                lease_lookup_fn=_placement_lease_get,
                lease_tx_fn=_placement_lease_tx,
                lease_cleanup_fn=_placement_lease_cleanup,
                attempt_check_fn=_placement_attempt_check_sync,
                attempt_put_fn=_placement_attempt_put_sync,
                attempt_retention_s=_CLUSTER_PLACEMENT_ATTEMPT_RETENTION_S,
                queue_limit=lambda: _queue_limit(),
                queue_timeout=lambda: _queue_timeout(),
                placement_ttl_s=_CLUSTER_PLACEMENT_TTL_S,
                pump_workers=1)
        return _placement_manager_instance


def _cluster_placement_reset_state():
    global _placement_manager_instance
    old = None
    global _CLUSTER_PLACEMENT_ATTEMPTS_SCHEMA_KEY
    global _cluster_placement_attempts_next_cleanup
    with _placement_manager_lock:
        old = _placement_manager_instance
        _placement_manager_instance = None
        with _cluster_cv:
            _cluster_lease_shapes.clear()
        _CLUSTER_PLACEMENT_ATTEMPTS_SCHEMA_KEY = None
        _cluster_placement_attempts_next_cleanup = 0.0
    if old is not None:
        shutdown = getattr(old, "shutdown", None)
        if callable(shutdown):
            try:
                shutdown(wait=False)
            except Exception:
                pass


def _cluster_placement_notify():
    mgr = _placement_manager_instance
    if mgr is None:
        return
    try:
        mgr.notify()
    except Exception:
        logger.warning("placement notify failed", exc_info=True)


def _cluster_placement_on_lease_released(lease_id):
    lid = str(lease_id or "")
    mgr = _placement_manager_instance
    if mgr is not None:
        try:
            mgr.on_lease_released(lid)
            return
        except Exception:
            logger.warning(
                "placement lease release cleanup failed", exc_info=True)
    try:
        _placement_lease_cleanup(lid)
    except Exception:
        pass


@contextlib.contextmanager
def _cluster_placement_registration_guard():
    """对象注册路径统一持 manager._lock -> _cluster_cv，确保 placement
    租约校验与对象落库之间不被并发 release 插入。"""
    mgr = _get_placement_manager()
    with mgr.placement_lock():
        with _cluster_cv:
            yield


async def _cluster_place(domain, model, owner=None, **kwargs):
    return await _get_placement_manager().place(
        domain, model, owner, **kwargs)


def _cluster_adopt_sync(server_id, payload):
    try:
        return _get_placement_manager().adopt(payload, server_id=server_id)
    except placement_runtime.PlacementError as exc:
        raise HTTPException(exc.status_code, exc.detail)


def _node_lease_owned(lid, epoch, dom, sid, allow_unknown=False):
    with _cluster_cv:
        _cluster_ensure()
        l = _cluster_leases.get(lid)
        states = ("active", "unknown") if allow_unknown else ("active",)
        if not l or l["state"] not in states or l["server_id"] != sid:
            raise HTTPException(404, "租约不存在或已释放")
        if l["domain"] != dom:
            raise HTTPException(403, "domain 与租约不匹配")
        if int(epoch) != int(l["epoch"]):
            raise HTTPException(409, "epoch 不匹配")
        if l["state"] == "active" and _cluster_expire_locked(l) and not allow_unknown:
            raise HTTPException(404, "租约已过期，等待确认释放")
        return l


@app.post("/api/cluster/lease/release")
def api_cluster_lease_release(req: dict, request: Request):
    sid = _node_lease_auth(request)
    if "gpus" in req:
        raise HTTPException(400, "release 必须整组释放，不接受 gpus")
    lid = str(req.get("lease_id") or "")
    dom = str(req.get("domain") or "").upper()
    epoch = req.get("epoch")
    if epoch is None:
        raise HTTPException(400, "epoch 必须提供")
    l = _node_lease_owned(lid, int(epoch), dom, sid, allow_unknown=True)
    with _cluster_cv:
        ok = _cluster_release_locked(l["lease_id"], int(epoch))
        if ok:
            _cluster_dispatch_waiters_locked()
    if ok:
        _cluster_placement_on_lease_released(l["lease_id"])
    return {"ok": bool(ok)}


@app.post("/api/cluster/lease/renew")
def api_cluster_lease_renew(req: dict, request: Request):
    sid = _node_lease_auth(request)
    lid = str(req.get("lease_id") or "")
    dom = str(req.get("domain") or "").upper()
    epoch = req.get("epoch")
    if epoch is None:
        raise HTTPException(400, "epoch 必须提供")
    l = _node_lease_owned(lid, int(epoch), dom, sid)
    with _cluster_cv:
        # 所有权检查与写入之间可能经过 sweeper；必须在同一锁内复核，
        # 不得对已经 unknown 的租约返回续租成功。
        if l["state"] != "active" or _cluster_expire_locked(l):
            raise HTTPException(404, "租约不存在或已过期")
        ttl = int(req.get("ttl_s") or 900)
        updated = dict(l)
        updated["expires_at"] = (time.time() + ttl) if ttl else 0.0
        _cluster_write_lease(updated)
        l["expires_at"] = updated["expires_at"]
    return {"ok": True, "expires_at": l["expires_at"]}


@app.post("/api/cluster/lease/adopt")
async def api_cluster_lease_adopt(request: Request):
    """节点按 placement_id 兑换预分配租约（X-Agent-Token，严格外部契约）。

    先鉴权再读严格 JSON；server_id 只来自令牌，请求体自报 server_id 被忽略。
    成功返回当前 lease_id/epoch 并进入 DOMAIN_OWNED；过期/撤销 410，
    形状/域/模型/组不符 400，错误节点/owner 404。
    """
    sid = _node_lease_auth(request)
    payload = await _cluster_object_read_json(request)
    return await run_in_threadpool(_cluster_adopt_sync, sid, payload)


@app.get("/api/cluster/config")
def api_cluster_config(request: Request):
    """节点拉取自己的域调度表（X-Agent-Token → server_id，按服务器隔离）。"""
    sid = _node_lease_auth(request)
    s = None
    if sid == "local":
        body = {"server_id": "local", "epoch": "", "revision": 0,
                "domains": {}}
    else:
        s = _server_cfg_by_id(sid)
        if s is None:
            # 令牌映射成功但服务器已删除：按无效令牌处理，避免枚举
            raise HTTPException(401, "节点令牌无效")
        body = _cluster_config_payload(s)
    body.update({"ok": True, "schema_version": 1,
                 "updated_at": str(s.get("config_updated_at") or "")
                 if s else ""})
    resp = JSONResponse(body)
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["Vary"] = "X-Agent-Token"
    return resp


def _cluster_hb_nonneg_int(req, key):
    """心跳计数字段：缺省/None=0；只接受非负整数（拒绝布尔/负数/其它类型）。"""
    val = req.get(key)
    if val is None:
        return 0
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise HTTPException(400, f"{key} 必须是非负整数")
    return val


def _cluster_hb_oldest_wait(req):
    """缺字段/None=unknown；提供时仅接受非负有限 int/float。"""
    value = req.get("oldest_wait_s")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HTTPException(400, "oldest_wait_s 必须是非负有限数值")
    try:
        number = float(value)
    except OverflowError:
        raise HTTPException(400, "oldest_wait_s 超出有限数值范围")
    if not math.isfinite(number) or value < 0:
        raise HTTPException(400, "oldest_wait_s 必须是非负有限数值")
    return number


_CLUSTER_HB_MAX_MODELS = 256
_CLUSTER_HB_MAX_BODY = 65536
_CLUSTER_HB_MAX_DEPTH = 32


def _cluster_hb_json_check(value, depth=0):
    """递归校验严格 JSON 值：拒绝 NaN/Infinity 与非 JSON 对象/非字符串键。"""
    if depth > _CLUSTER_HB_MAX_DEPTH:
        raise HTTPException(400, "models 嵌套过深")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise HTTPException(400, "models 包含非有限数值")
        return
    if isinstance(value, list):
        for item in value:
            _cluster_hb_json_check(item, depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise HTTPException(400, "models 对象键必须是字符串")
            _cluster_hb_json_check(item, depth + 1)
        return
    raise HTTPException(400, "models 包含非法 JSON 值")


def _cluster_hb_models(req):
    """校验可选 models 数组结构并递归校验严格 JSON/有限数值/大小上限。

    结构非法或含 NaN/Infinity/超大载荷在入口直接 400，不写内存/DB；
    控制字段缺失/非法不在此伪造默认值，原样保存在心跳状态中，由候选/
    就绪判定 fail-closed 排除，不会当作 0/False 可选。
    """
    raw = req.get("models")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise HTTPException(400, "models 必须是数组")
    if len(raw) > _CLUSTER_HB_MAX_MODELS:
        raise HTTPException(400, "models 数量超出上限")
    for item in raw:
        if not isinstance(item, dict):
            raise HTTPException(400, "models 元素必须是对象")
    _cluster_hb_json_check(raw)
    try:
        encoded = json.dumps(
            raw, ensure_ascii=False, allow_nan=False,
            separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, OverflowError):
        raise HTTPException(400, "models 不是合法 JSON 数据")
    if len(encoded) > _CLUSTER_HB_MAX_BODY:
        raise HTTPException(400, "models 超过大小上限")
    return copy.deepcopy(raw)


def _cluster_hb_payload(req):
    """校验并规范化心跳负载；错误输入明确 400，不写内存/DB。"""
    if not isinstance(req, dict):
        raise HTTPException(400, "心跳负载必须是 JSON 对象")
    dom = str(req.get("domain") or "").upper()
    if dom not in _CLUSTER_DOMAINS:
        raise HTTPException(400, "domain 必须是 " + "/".join(_CLUSTER_DOMAINS))
    lease_id = req.get("lease_id")
    if lease_id is None:
        lease_id = ""
    elif not isinstance(lease_id, str):
        raise HTTPException(400, "lease_id 必须是字符串")
    loaded = req.get("loaded_models")
    if loaded is None:
        loaded = []
    elif (not isinstance(loaded, list)
          or any(not isinstance(x, str) for x in loaded)):
        raise HTTPException(400, "loaded_models 必须是字符串数组")
    gpu_usage = req.get("gpu_usage")
    if gpu_usage is None:
        gpu_usage = {}
    elif not isinstance(gpu_usage, dict):
        raise HTTPException(400, "gpu_usage 必须是对象")
    for k, v in gpu_usage.items():
        if not isinstance(k, str):
            raise HTTPException(400, "gpu_usage 键必须是字符串")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise HTTPException(400, "gpu_usage 值必须是非负数值")
        if isinstance(v, float) and not math.isfinite(v):
            raise HTTPException(400, "gpu_usage 值必须是非负数值")
        if v < 0:
            raise HTTPException(400, "gpu_usage 值必须是非负数值")
    return {
        "domain": dom,
        "lease_id": lease_id,
        "epoch": _cluster_hb_nonneg_int(req, "epoch"),
        "active_jobs": _cluster_hb_nonneg_int(req, "active_jobs"),
        "queue_depth": _cluster_hb_nonneg_int(req, "queue_depth"),
        "oldest_wait_s": _cluster_hb_oldest_wait(req),
        "loaded": json.dumps(loaded),
        "gpu_usage": json.dumps(gpu_usage),
        "models": _cluster_hb_models(req),
    }


def _cluster_heartbeat_put(server_id: str, req: dict) -> dict:
    """统一校验并写入心跳内存/现有 cluster_status 表（观测值，不参与控制）。

    server_id 由调用方给定：管理端取 body（默认 local），节点端只取 token
    映射结果，忽略 body 中的 server_id。DB 失败语义与旧端点一致：内存状态
    已更新、记录日志并仍返回 ok，不抛 500。
    """
    if not isinstance(req, dict):
        raise HTTPException(400, "心跳负载必须是 JSON 对象")
    sid = str(server_id or "")
    if not _cluster_server_ok(sid):
        raise HTTPException(400, "阶段 A 仅支持 server_id=local")
    hb = _cluster_hb_payload(req)
    dom = hb["domain"]
    st = {"server_id": sid, "domain": dom,
          "lease_id": hb["lease_id"], "epoch": hb["epoch"],
          "active_jobs": hb["active_jobs"],
          "queue_depth": hb["queue_depth"],
          "oldest_wait_s": hb["oldest_wait_s"],
          "loaded": hb["loaded"], "gpu_usage": hb["gpu_usage"],
          "models": hb["models"],
          "updated": time.time()}
    with _cluster_cv:
        _cluster_status[(sid, dom)] = st
    try:
        conn = db()
        try:
            vals = (st["lease_id"], st["epoch"], st["active_jobs"],
                    st["queue_depth"], st["loaded"], st["gpu_usage"],
                    st["updated"], st["oldest_wait_s"], sid, dom)
            cur = conn.execute(
                "UPDATE cluster_status SET lease_id=?, epoch=?, active_jobs=?, "
                "queue_depth=?, loaded=?, gpu_usage=?, updated=?, oldest_wait_s=? "
                "WHERE server_id=? AND domain=?", vals)
            if cur.rowcount == 0:
                conn.execute(
                    "INSERT INTO cluster_status(server_id,domain,lease_id,epoch,"
                    "active_jobs,queue_depth,loaded,gpu_usage,updated,oldest_wait_s) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (sid, dom, st["lease_id"], st["epoch"], st["active_jobs"],
                     st["queue_depth"], st["loaded"], st["gpu_usage"], st["updated"],
                     st["oldest_wait_s"]))
            conn.commit()
        finally:
            conn.close()
    except Exception:
        logger.warning("cluster heartbeat 写入失败", exc_info=True)
    _cluster_placement_notify()
    return {"ok": True}


def _cluster_domain_cfg_enabled(server, domain):
    if not isinstance(server, dict):
        return False
    domains = server.get("domains")
    if not isinstance(domains, dict):
        return False
    dom = str(domain or "").upper()
    cfg = domains.get(dom)
    if not isinstance(cfg, dict):
        for key, value in domains.items():
            if str(key).upper() == dom and isinstance(value, dict):
                cfg = value
                break
    return isinstance(cfg, dict) and cfg.get("enabled") is True


def _cluster_candidate_agent_ready(sid, server):
    """候选要求：Agent 在线新鲜（身份匹配）且本节点 Agent token 已配置。"""
    if sid == "local":
        cfg = _agent_local_cfg()
        token_ok = bool(_settings.get("local_agent_token_hash"))
    else:
        cfg = server
        token_ok = bool((server or {}).get("agent_token_hash"))
    try:
        st = _agent_status_get(sid, cfg)
    except Exception:
        st = {}
    online = isinstance(st, dict) and st.get("online") is True
    return online, token_ok


def _cluster_candidate_leases_snapshot():
    with _cluster_cv:
        out = []
        for l in list(_cluster_leases.values()):
            if not isinstance(l, dict):
                continue
            gpus = set(_cluster_gpu_int_list(l.get("gpus")))
            out.append({
                "lease_id": str(l.get("lease_id") or ""),
                "server_id": str(l.get("server_id") or ""),
                "domain": str(l.get("domain") or "").upper(),
                "group_id": _cluster_stored_group_id(l.get("group_id")),
                "gpus": gpus,
                "workers": _cluster_as_int(l.get("workers"), 0),
                "mem_budget_mb": _cluster_as_int(
                    l.get("mem_budget_mb"), 0),
                "state": str(l.get("state") or ""),
            })
        return out


def _cluster_server_entries():
    """返回 (sid, server_cfg) 只读视图：含本机 local 与中心配置服务器。"""
    out = []
    seen = set()
    local = _cluster_local_server_cfg()
    local_sid = str(local.get("id") or "local")
    out.append((local_sid, local))
    seen.add(local_sid)
    for s in _servers_cfg():
        if not isinstance(s, dict):
            continue
        sid = str(s.get("id") or "")
        if not sid or sid in seen:
            continue
        seen.add(sid)
        out.append((sid, s))
    return out


def _cluster_placement_candidates(domain, model, *, now=None,
                                  input_servers=None):
    """按 (domain, model) 生成过滤并排序后的中心放置候选（只读）。

    过滤链：服务器/域/模型 enabled、drain、Agent/token、同域 unknown/
    draining/expired fail-closed、模型级心跳新鲜完整且 available+双能力、
    reserved、组容量/整组空闲卡、输入数据位置硬约束。
    未接模型心跳（无 models 或全部非法/过期）的域返回空，不进入多机放置。
    """
    dom = str(domain or "").upper()
    if dom not in _CLUSTER_DOMAINS:
        return []
    if not isinstance(model, str) or not model:
        return []
    if now is None:
        now = time.time()
    if (isinstance(now, bool) or not isinstance(now, (int, float))
            or not math.isfinite(float(now))):
        return []
    allowed_servers = placement.input_server_set(input_servers)
    leases = _cluster_candidate_leases_snapshot()
    candidates = []
    for sid, server in _cluster_server_entries():
        if not isinstance(server, dict):
            continue
        if server.get("enabled", True) is not True:
            continue
        if server.get("drain", False) is not False:
            continue
        if not _cluster_domain_cfg_enabled(server, dom):
            continue
        try:
            eff_models = {row["model"]: row
                          for row in placement.effective_models(server, dom)}
        except Exception:
            eff_models = {}
        eff_row = eff_models.get(model)
        if not isinstance(eff_row, dict) or eff_row.get("enabled") is not True:
            continue
        online, token_ok = _cluster_candidate_agent_ready(sid, server)
        if not online or not token_ok:
            continue
        sid_leases = [l for l in leases
                      if l["server_id"] == sid and l["domain"] == dom]
        if any(l["state"] in ("unknown", "draining", "expired")
               for l in sid_leases):
            continue
        with _cluster_cv:
            st = _cluster_status.get((sid, dom))
            if not isinstance(st, dict):
                continue
            updated = st.get("updated")
            raw_models = st.get("models")
            raw_models = (copy.deepcopy(raw_models)
                          if isinstance(raw_models, list) else [])
        if not raw_models:
            continue
        try:
            groups = placement.group_candidates(server, dom, model, None)
        except Exception:
            groups = []
        by_gid = {}
        for g in groups:
            if isinstance(g, dict) and isinstance(g.get("group_id"), str):
                by_gid.setdefault(g["group_id"], g)
        if not by_gid:
            continue
        try:
            free = set(int(g) for g in _cluster_free_gpus(sid))
        except Exception:
            free = set()
        reserved_raw = server.get("reserved_gpus")
        if reserved_raw is None:
            reserved_raw = []
        data_allowed = (allowed_servers is None or sid in allowed_servers)
        seen_gids = set()
        for entry in raw_models:
            hb = placement.selectable_model_heartbeat(entry, updated, now)
            if hb is None or hb["model"] != model:
                continue
            gid = hb["group_id"]
            if gid in seen_gids:
                continue
            seen_gids.add(gid)
            group = by_gid.get(gid)
            if group is None:
                continue
            try:
                group_gpus = {int(g) for g in (group.get("gpus") or [])}
                group_workers = int(group.get("workers") or 0)
                group_capacity = int(group.get("capacity") or 0)
                group_mem = int(group.get("mem") or 0)
            except (TypeError, ValueError):
                continue
            if not group_gpus or group_workers <= 0 or group_capacity <= 0:
                continue
            actual = set(hb["actual_gpus"])
            if actual and actual != group_gpus:
                continue
            if hb["loaded"] and actual != group_gpus:
                continue
            ew = min(group_capacity, hb["workers"])
            if ew <= 0:
                continue
            active_leases = [l for l in sid_leases
                             if l["group_id"] == gid
                             and l["state"] == "active"]
            if len(active_leases) > 1:
                continue
            if active_leases:
                lease = active_leases[0]
                if (set(lease["gpus"]) != group_gpus
                        or int(lease["workers"]) != group_workers
                        or int(lease["mem_budget_mb"]) != group_mem):
                    continue
                remaining = ew - hb["active"]
                if remaining <= 0:
                    continue
                hot = True
            else:
                if not group_gpus <= free:
                    continue
                remaining = ew - hb["active"]
                if remaining <= 0:
                    continue
                hot = False
            candidates.append({
                "server_id": sid,
                "domain": dom,
                "model": model,
                "group_id": gid,
                "gpus": sorted(group_gpus),
                "group_workers": int(group_workers),
                "mem": int(group_mem),
                "workers_map": copy.deepcopy(group.get("workers_map") or {}),
                "cards": int(group.get("cards") or len(group_gpus)),
                "capacity": group_capacity,
                "effective_workers": ew,
                "remaining_capacity": remaining,
                "hot": hot,
                "active": hb["active"],
                "queue": hb["queue"],
                "oldest_wait_s": hb["oldest_wait_s"],
                "workers": hb["workers"],
                "available": hb["available"],
                "loaded": hb["loaded"],
                "actual_gpus": list(hb["actual_gpus"]),
                "placement_adopt": hb["placement_adopt"],
                "center_placement": hb["center_placement"],
                "updated": updated,
                "server_enabled": True,
                "domain_enabled": True,
                "model_enabled": True,
                "drain": False,
                "agent_online": online,
                "token_ok": token_ok,
                "reserved_gpus": copy.deepcopy(reserved_raw),
                "data_allowed": data_allowed,
            })
    return placement.rank_candidates(candidates, now)


def _cluster_multi_server_ready(domain, now=None):
    """域多机就绪：同一 (domain, model) 至少两个不同服务器当前可选。

    直接复用 `_cluster_placement_candidates` 的同一单服务器模型资格链：
    服务器/域/模型 enabled、drain、Agent/token、同域 unknown/draining/
    expired fail-closed、模型心跳新鲜完整且 available+双能力、reserved、
    actual_gpus/loaded 形状、Agent 实际 GPU 与整组/组容量。只有旧域级心跳、
    模型心跳缺失/非法/过期/无能力标志或不同模型各一台时一律 false；不把
    框架/配置存在冒充为多机就绪。本函数只读，不参与控制。
    """
    dom = str(domain or "").upper()
    if dom not in _CLUSTER_DOMAINS:
        return False
    if now is None:
        now = time.time()
    if (isinstance(now, bool) or not isinstance(now, (int, float))
            or not math.isfinite(float(now))):
        return False
    models = set()
    for _sid, server in _cluster_server_entries():
        if not isinstance(server, dict):
            continue
        try:
            rows = placement.effective_models(server, dom)
        except Exception:
            rows = []
        for row in rows:
            if (isinstance(row, dict) and row.get("enabled") is True
                    and isinstance(row.get("model"), str)
                    and row.get("model")):
                models.add(row["model"])
    for model in sorted(models):
        try:
            cands = _cluster_placement_candidates(dom, model, now=now)
        except Exception:
            cands = []
        servers = {c.get("server_id") for c in cands
                   if isinstance(c, dict)}
        if len(servers) >= 2:
            return True
    return False

@app.post("/api/cluster/heartbeat")
def api_cluster_heartbeat(req: dict, request: Request):
    """旧管理员心跳入口（保留管理员鉴权与 body server_id 语义）。"""
    _require_admin(request)
    sid = str(req.get("server_id") or "local") if isinstance(req, dict) else "local"
    return _cluster_heartbeat_put(sid, req)


@app.post("/api/cluster/lease/heartbeat")
async def api_cluster_lease_heartbeat(request: Request):
    """节点侧心跳入口（X-Agent-Token，server_id 由令牌决定，忽略 body）。

    先鉴权再流式读取请求体：坏/缺失/禁用 token 无论请求体形态都返回 401，
    避免 FastAPI 请求体预解析在鉴权前返回 422；读取时按实际分块字节计数，
    硬上限 64 KiB（不信任 Content-Length），超限立即 413；合法 token 下
    坏 JSON/Unicode/非对象/标量/无 body 返回明确 400，且不回显请求体内容。
    """
    sid = _node_lease_auth(request)
    chunks = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > _CLUSTER_HB_MAX_BODY:
            raise HTTPException(413, "请求体超过 64 KiB 上限")
        chunks.append(chunk)
    if total == 0:
        raise HTTPException(400, "请求体不是合法 JSON")
    try:
        payload = json.loads(b"".join(chunks))
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        raise HTTPException(400, "请求体不是合法 JSON")
    if not isinstance(payload, dict):
        raise HTTPException(400, "心跳负载必须是 JSON 对象")
    return await run_in_threadpool(_cluster_heartbeat_put, sid, payload)


# ==================== 全局对象注册、定位与权限（0.39.83 Task4） ====================
_CLUSTER_OBJECTS_SCHEMA_LOCK = threading.Lock()
_CLUSTER_OBJECTS_WRITE_LOCK = threading.RLock()
_CLUSTER_OBJECTS_SCHEMA_KEY = None
_CLUSTER_OBJECTS_MAX_BODY = 1024 * 1024
_PLACEMENT_ID_RE = re.compile(r"^plc_[A-Za-z0-9._:-]{1,127}$")


def _cluster_objects_schema_key():
    if _pg_enabled():
        return ("pg", os.environ.get("IMAGEHUB_PG_HOST", ""),
                os.environ.get("IMAGEHUB_PG_DB", ""),
                os.environ.get("IMAGEHUB_PG_SCHEMA", ""),
                "dsn" if os.environ.get("IMAGEHUB_PG_DSN") else "")
    return ("sqlite", os.path.realpath(DB_PATH))


def _cluster_objects_ensure_schema(conn):
    """建表/迁移 cluster_objects；按后端+库位置缓存，不触碰生产库配置以外路径。"""
    global _CLUSTER_OBJECTS_SCHEMA_KEY
    key = _cluster_objects_schema_key()
    if _CLUSTER_OBJECTS_SCHEMA_KEY == key:
        return
    with _CLUSTER_OBJECTS_SCHEMA_LOCK:
        if _CLUSTER_OBJECTS_SCHEMA_KEY == key:
            return
        cluster_objects.ensure_schema(conn, pg=_pg_enabled())
        conn.commit()
        _CLUSTER_OBJECTS_SCHEMA_KEY = key


def _cluster_objects_http_error(exc):
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, cluster_objects.ObjectValidationError):
        return HTTPException(400, str(exc))
    if isinstance(exc, (cluster_objects.ObjectConflict,
                        cluster_objects.ObjectAmbiguous)):
        return HTTPException(409, str(exc))
    if isinstance(exc, cluster_objects.ObjectNotFound):
        return HTTPException(404, str(exc))
    if isinstance(exc, cluster_objects.ObjectForbidden):
        return HTTPException(403, str(exc))
    return None


def _cluster_objects_call(fn, *, write=False):
    """执行对象 DB 操作；写操作串行化并在同一事务内提交/回滚。"""
    ctx = _CLUSTER_OBJECTS_WRITE_LOCK if write else contextlib.nullcontext()
    with ctx:
        conn = None
        try:
            conn = db()
            _cluster_objects_ensure_schema(conn)
            result = fn(conn)
            if write:
                conn.commit()
            return result
        except Exception as exc:
            if conn is not None:
                try:
                    conn.rollback()
                except Exception:
                    pass
            mapped = _cluster_objects_http_error(exc)
            if mapped is not None and mapped is not exc:
                raise mapped from exc
            raise
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass


def _cluster_object_resolve_placement(placement_id, server_id):
    """placement 运行时 resolver：仅已确认 DOMAIN_OWNED 的 placement 可注册对象。

    过期、撤销、未派发/未 adopt 或租约失效 fail-closed 410；租约存储故障保持
    503，不误映射 410。server 归属由 Task4 按令牌映射结果再次 404 校验。
    """
    try:
        res = _get_placement_manager().resolve_placement(
            placement_id, server_id)
    except placement_runtime.PlacementError as exc:
        raise HTTPException(exc.status_code, exc.detail)
    if not isinstance(res, dict):
        raise HTTPException(410, "placement 不存在或已过期")
    return res


def _cluster_objects_register_sync(server_id, payload):
    if not isinstance(payload, dict):
        raise HTTPException(400, "请求体必须是 JSON 对象")
    extra = set(payload) - {"placement_id", "objects"}
    if extra:
        raise HTTPException(400, "请求体包含不支持的字段")
    pid = payload.get("placement_id")
    if not isinstance(pid, str) or not _PLACEMENT_ID_RE.fullmatch(pid):
        raise HTTPException(400, "placement_id 非法")
    if "objects" not in payload:
        raise HTTPException(400, "缺少 objects")
    objects = payload.get("objects")
    # manager._lock -> _cluster_cv 持锁覆盖 placement 解析与对象落库，禁止
    # 校验后释放锁再注册导致并发 release 插入。
    with _cluster_placement_registration_guard():
        placement = _cluster_object_resolve_placement(pid, server_id)
        if not isinstance(placement, dict):
            raise HTTPException(410, "placement 无效或已过期")
        if placement.get("server_id") != server_id:
            raise HTTPException(404, "placement 不属于当前节点")
        try:
            domain = cluster_objects.validate_domain(placement.get("domain"))
            owner = cluster_objects.validate_owner(placement.get("owner"))
        except cluster_objects.ObjectValidationError as exc:
            raise HTTPException(410, "placement 数据无效") from exc
        return _cluster_objects_call(
            lambda conn: cluster_objects.register_objects(
                conn, server_id=server_id, domain=domain, owner=owner,
                objects=objects, now=time.time(), pg=_pg_enabled()),
            write=True)


def _cluster_objects_report_sync(server_id, payload):
    if not isinstance(payload, dict):
        raise HTTPException(400, "请求体必须是 JSON 对象")
    extra = set(payload) - {"objects"}
    if extra:
        raise HTTPException(400, "请求体包含不支持的字段")
    if "objects" not in payload:
        raise HTTPException(400, "缺少 objects")
    objects = payload.get("objects")
    return _cluster_objects_call(
        lambda conn: cluster_objects.report_objects(
            conn, server_id=server_id, objects=objects, now=time.time()),
        write=True)


def _cluster_json_no_constants(_value):
    raise ValueError("非有限数值")


def _cluster_json_unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("JSON 键重复")
        out[key] = value
    return out


def _cluster_json_depth_check(value, depth=0):
    if depth > 16:
        raise ValueError("JSON 嵌套过深")
    if isinstance(value, dict):
        for item in value.values():
            _cluster_json_depth_check(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _cluster_json_depth_check(item, depth + 1)


async def _cluster_object_read_json(request):
    chunks = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > _CLUSTER_OBJECTS_MAX_BODY:
            raise HTTPException(413, "请求体超过 1 MiB 上限")
        chunks.append(chunk)
    if total == 0:
        raise HTTPException(400, "请求体不是合法 JSON")
    try:
        text = b"".join(chunks).decode("utf-8")
        payload = json.loads(
            text, parse_constant=_cluster_json_no_constants,
            object_pairs_hook=_cluster_json_unique_pairs)
        _cluster_json_depth_check(payload)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError,
            RecursionError):
        raise HTTPException(400, "请求体不是合法 JSON")
    if not isinstance(payload, dict):
        raise HTTPException(400, "请求体必须是 JSON 对象")
    return payload


@app.post("/api/cluster/objects/register")
async def api_cluster_objects_register(request: Request):
    """节点令牌注册对象；server 由令牌映射，domain/owner 由 placement 推导。"""
    sid = _node_lease_auth(request)
    payload = await _cluster_object_read_json(request)
    objects = await run_in_threadpool(
        _cluster_objects_register_sync, sid, payload)
    return {"ok": True, "objects": objects}


@app.post("/api/cluster/objects/report")
async def api_cluster_objects_report(request: Request):
    """节点令牌按全局对象 ID 更新状态/路径；不依赖长期 placement。"""
    sid = _node_lease_auth(request)
    payload = await _cluster_object_read_json(request)
    objects = await run_in_threadpool(
        _cluster_objects_report_sync, sid, payload)
    return {"ok": True, "objects": objects}


def _cluster_objects_viewer(request):
    """网页/API Key 统一身份；匿名 401。返回 (owner, is_admin)。

    显式凭据（query apikey 或 Bearer）必须有效且不匿名，且不因无效而回退
    session；query 与 Bearer 的 owner/admin 角色判定完全一致，二者同时给出
    不同凭据时按冲突 400 拒绝。
    """
    values = request.query_params.getlist("apikey")
    if len(values) > 1:
        raise HTTPException(400, "参数重复: apikey")
    query_key = str(values[0] or "").strip() if values else ""
    auth = request.headers.get("authorization", "")
    bearer_key = (auth[7:].strip()
                  if auth.lower().startswith("bearer ") else "")
    if query_key and bearer_key and query_key != bearer_key:
        raise HTTPException(400, "API 凭据冲突")
    explicit_key = query_key or bearer_key
    admin_token = _admin_token_ok(request)
    if explicit_key:
        ok, info = _key_valid(explicit_key)
        if not ok or not info or info.get("name") == "anonymous":
            raise HTTPException(401, "API Key 无效")
        owner = "key:" + _hash_key(explicit_key)
        admin = (bool(info.get("is_admin") or info.get("role") == "admin")
                 or admin_token)
        return owner, admin
    user = _request_user(request)
    if user:
        owner = _request_identity(request, None)
        if not owner or owner.endswith(":anonymous"):
            raise HTTPException(401, "需要登录或 API Key")
        return owner, bool(user.get("is_admin")) or admin_token
    if admin_token or _is_admin(request):
        return _request_identity(request, None), True
    raise HTTPException(401, "需要登录或 API Key")


def _cluster_objects_list_params(request):
    qp = request.query_params
    allowed = {"apikey", "domain", "kind", "status", "server_id", "sort",
               "order", "limit", "offset"}
    for key in qp.keys():
        if key not in allowed:
            raise HTTPException(400, "包含不支持的查询参数")
        if len(qp.getlist(key)) != 1:
            raise HTTPException(400, f"参数重复: {key}")
    domain = qp.get("domain")
    kind = qp.get("kind")
    status = qp.get("status")
    server_id = qp.get("server_id")
    sort = qp.get("sort") if "sort" in qp else "created_at"
    order = qp.get("order") if "order" in qp else "desc"
    try:
        if domain is not None:
            domain = cluster_objects.validate_domain(domain)
        if kind is not None:
            kind = cluster_objects.validate_kind(kind)
        if status is not None:
            status = cluster_objects.validate_status(status)
        if server_id is not None:
            server_id = cluster_objects.validate_server_id(server_id)
    except cluster_objects.ObjectValidationError as exc:
        raise HTTPException(400, str(exc))
    limit_raw = qp.get("limit")
    offset_raw = qp.get("offset")
    if limit_raw is None:
        limit = cluster_objects.DEFAULT_LIST_LIMIT
    else:
        if not re.fullmatch(r"[0-9]{1,6}", limit_raw):
            raise HTTPException(400, "limit 非法")
        limit = int(limit_raw)
        if not 1 <= limit <= cluster_objects.MAX_LIST_LIMIT:
            raise HTTPException(
                400, f"limit 必须在 1~{cluster_objects.MAX_LIST_LIMIT} 之间")
    if offset_raw is None:
        offset = 0
    else:
        if not re.fullmatch(r"[0-9]{1,7}", offset_raw):
            raise HTTPException(400, "offset 非法")
        offset = int(offset_raw)
        if not 0 <= offset <= cluster_objects.MAX_LIST_OFFSET:
            raise HTTPException(
                400, f"offset 必须在 0~{cluster_objects.MAX_LIST_OFFSET} 之间")
    if sort not in ("created_at", "updated_at", "object_id", "kind",
                    "domain", "status"):
        raise HTTPException(400, "sort 非法")
    if not isinstance(order, str) or order.lower() not in ("asc", "desc"):
        raise HTTPException(400, "order 必须是 asc/desc")
    return {
        "domain": domain, "kind": kind, "status": status,
        "server_id": server_id, "sort": sort, "order": order.lower(),
        "limit": limit, "offset": offset,
    }


@app.get("/api/cluster/objects")
@app.get("/api/objects")
def api_cluster_objects_list(request: Request):
    viewer_owner, admin = _cluster_objects_viewer(request)
    params = _cluster_objects_list_params(request)
    data = _cluster_objects_call(
        lambda conn: cluster_objects.list_objects(
            conn, viewer_owner=viewer_owner, is_admin=admin, **params),
        write=False)
    resp = JSONResponse({"ok": True, **data})
    resp.headers["X-Total-Count"] = str(data["total"])
    resp.headers["Cache-Control"] = "private, no-store"
    return resp


def _cluster_objects_resolve_viewer(object_id, *, viewer_owner=None,
                                    is_admin=False,
                                    expected_server_id=None):
    if (not isinstance(object_id, str)
            or not cluster_objects.OBJECT_ID_RE.fullmatch(object_id)):
        raise HTTPException(404, "对象不存在")

    def fn(conn):
        if expected_server_id is not None:
            obj = cluster_objects.locate_for_server(
                conn, object_id, expected_server_id)
            cluster_objects.authorize_object(
                obj, viewer_owner=viewer_owner, is_admin=is_admin)
        else:
            obj = cluster_objects.get_authorized(
                conn, object_id, viewer_owner=viewer_owner,
                is_admin=is_admin)
        return cluster_objects.public_object(obj)

    return _cluster_objects_call(fn, write=False)


def _cluster_objects_no_store_json(payload, status_code=200):
    resp = JSONResponse(payload, status_code=status_code)
    resp.headers["Cache-Control"] = "private, no-store"
    return resp


@app.get("/api/cluster/objects/{object_id}")
@app.get("/api/objects/{object_id}")
def api_cluster_object_get(object_id: str, request: Request):
    try:
        viewer_owner, admin = _cluster_objects_viewer(request)
        obj = _cluster_objects_resolve_viewer(
            object_id, viewer_owner=viewer_owner, is_admin=admin)
        return _cluster_objects_no_store_json({"ok": True, "object": obj})
    except HTTPException as exc:
        return _cluster_objects_no_store_json(
            {"detail": exc.detail}, exc.status_code)


def _cluster_object_remote_delete(obj):
    """按对象 server_id 回源原节点删除并确认成功；非 IMG/VID 仍 fail-closed 503。"""
    _center_object_delete_origin(obj)


@app.get("/api/cluster/objects/{object_id}/content")
@app.get("/api/objects/{object_id}/content")
def api_cluster_object_content(object_id: str, request: Request,
                               w: Optional[int] = None):
    try:
        viewer_owner, admin = _cluster_objects_viewer(request)
        obj = _cluster_objects_resolve_viewer(
            object_id, viewer_owner=viewer_owner, is_admin=admin)
        return _center_object_content(obj, w=w)
    except HTTPException as exc:
        return _cluster_objects_no_store_json(
            {"detail": exc.detail}, exc.status_code)


class ObjectBatchDeleteReq(BaseModel):
    object_ids: List[str] = []


@app.post("/api/cluster/objects/batch-delete")
@app.post("/api/objects/batch-delete")
def api_cluster_objects_batch_delete(req: ObjectBatchDeleteReq, request: Request):
    try:
        viewer_owner, admin = _cluster_objects_viewer(request)
        ids = req.object_ids
        if not isinstance(ids, list) or not ids:
            raise HTTPException(400, "object_ids 不能为空")
        if len(ids) > 200:
            raise HTTPException(400, "object_ids 一次最多 200 个")
        if any(not isinstance(oid, str)
               or not cluster_objects.OBJECT_ID_RE.fullmatch(oid)
               for oid in ids):
            raise HTTPException(400, "object_id 非法")
        deleted = 0
        failed = 0
        for oid in ids:
            try:
                obj = _cluster_objects_resolve_viewer(
                    oid, viewer_owner=viewer_owner, is_admin=admin)
                _cluster_object_remote_delete(obj)
                _cluster_objects_delete_record(
                    oid, viewer_owner=viewer_owner, is_admin=admin,
                    expected_server_id=obj.get("server_id"))
                deleted += 1
            except HTTPException:
                failed += 1
            except Exception:
                failed += 1
        return {"ok": True, "deleted": deleted, "failed": failed}
    except HTTPException as exc:
        return _cluster_objects_no_store_json(
            {"detail": exc.detail}, exc.status_code)


@app.delete("/api/cluster/objects/{object_id}")
@app.delete("/api/objects/{object_id}")
def api_cluster_object_delete(object_id: str, request: Request):
    try:
        viewer_owner, admin = _cluster_objects_viewer(request)
        obj = _cluster_objects_resolve_viewer(
            object_id, viewer_owner=viewer_owner, is_admin=admin)
        # 先按真实 server_id 回源并确认删除成功，之后才允许删除中心索引
        _cluster_object_remote_delete(obj)
        deleted = _cluster_objects_delete_record(
            object_id, viewer_owner=viewer_owner, is_admin=admin,
            expected_server_id=obj.get("server_id"))
        return _cluster_objects_no_store_json({"ok": True, "object": deleted})
    except HTTPException as exc:
        return _cluster_objects_no_store_json(
            {"detail": exc.detail}, exc.status_code)


def _cluster_objects_delete_record(object_id, *, viewer_owner=None,
                                   is_admin=False,
                                   expected_server_id=None):
    """节点回源删除已确认成功后，删除中心索引记录（真实鉴权/DB）。

    Task4 只提供核心记录删除入口，不伪造节点文件已删除；Task10 回源流程须先完成
    原节点定位、鉴权与远端删除，再调用本函数。
    """
    if (not isinstance(object_id, str)
            or not cluster_objects.OBJECT_ID_RE.fullmatch(object_id)):
        raise HTTPException(404, "对象不存在")

    def fn(conn):
        obj = cluster_objects.delete_object_record(
            conn, object_id, viewer_owner=viewer_owner,
            is_admin=is_admin, expected_server_id=expected_server_id)
        return cluster_objects.public_object(obj)

    return _cluster_objects_call(fn, write=True)


def _cluster_object_input_servers(fields, *, viewer_owner=None,
                                  is_admin=False):
    return _cluster_objects_call(
        lambda conn: cluster_objects.resolve_input_servers(
            conn, fields, viewer_owner=viewer_owner, is_admin=is_admin),
        write=False)


def _cluster_object_resolve_legacy(local_id, *, viewer_owner=None,
                                   is_admin=False, kind=None, domain=None):
    def fn(conn):
        obj = cluster_objects.resolve_legacy_object(
            conn, local_id, viewer_owner=viewer_owner, is_admin=is_admin,
            kind=kind, domain=domain)
        return cluster_objects.public_object(obj)

    return _cluster_objects_call(fn, write=False)


# ==================== IMG/VID 结果对象注册、回源与删除（0.39.83 Task8） ====================
_OBJ_ORIGIN_KINDS = {
    "IMG": ("image", "thumbnail", "job"),
    "VID": ("video", "task"),
}
_CENTER_OBJECT_MAX_BYTES = 512 * 1024 * 1024


def _job_row_exists(jid):
    try:
        conn = db(readonly=True)
        try:
            row = conn.execute("SELECT 1 FROM jobs WHERE id=?",
                               (str(jid),)).fetchone()
            return row is not None
        finally:
            conn.close()
    except Exception:
        return False


def _node_objects_register(ctx, objects):
    """节点：把 placement 请求产出对象注册到中心；失败抛普通 503。

    adopt 已完成，注册失败不得包装成 not_admitted（由调用方保持普通错误）。
    返回 {(kind, local_id): 注册结果}。
    """
    if ctx is None:
        return {}
    objects = list(objects or [])
    if not objects:
        return {}
    pid = str(ctx.get("placement_id") or "")
    if not pid:
        raise HTTPException(503, "缺少 placement_id，无法注册结果对象")
    try:
        d = _center_lease_post(
            "/api/cluster/objects/register",
            {"placement_id": pid, "objects": objects}, timeout=15)
    except Exception as e:
        logger.warning(f"节点结果对象注册失败: {str(e)[:160]}")
        raise HTTPException(503, "结果对象注册失败") from e
    if not isinstance(d, dict) or d.get("ok") is not True:
        raise HTTPException(503, "结果对象注册响应非法")
    entries = d.get("objects")
    if not isinstance(entries, list) or len(entries) != len(objects):
        raise HTTPException(503, "结果对象注册响应形状不匹配")
    by_key = {}
    for req, res in zip(objects, entries):
        if not isinstance(res, dict):
            raise HTTPException(503, "结果对象注册响应非法")
        oid = res.get("object_id")
        if (not isinstance(oid, str)
                or not cluster_objects.OBJECT_ID_RE.fullmatch(oid)
                or res.get("kind") != req.get("kind")
                or res.get("local_id") != req.get("local_id")):
            raise HTTPException(503, "结果对象注册响应形状不匹配")
        item = dict(res)
        if not isinstance(item.get("url"), str) or not item["url"]:
            item["url"] = f"/api/objects/{oid}/content"
        by_key[(req.get("kind"), req.get("local_id"))] = item
    return by_key


def _node_objects_report(objects):
    """节点：按全局对象 ID 上报状态/路径（不依赖 placement）。"""
    objects = list(objects or [])
    if not objects:
        return None
    try:
        return _center_lease_post(
            "/api/cluster/objects/report", {"objects": objects}, timeout=15)
    except Exception as e:
        logger.warning(f"节点结果对象状态上报失败: {str(e)[:160]}")
        return None


def _img_register_generated_objects(ctx, *, image_name, job_id=None,
                                    job_status="done"):
    """IMG 生成结果（v1/edit/design）：job（已落库才可回源）+ image + thumbnail。"""
    if ctx is None or not image_name:
        return {}
    name = str(image_name)
    objects = []
    if job_id and _job_row_exists(job_id):
        objects.append({"kind": "job", "local_id": str(job_id),
                        "local_path": f"/api/jobs/{job_id}",
                        "status": job_status})
    objects.append({"kind": "image", "local_id": name,
                    "local_path": f"/image/{name}", "status": "done"})
    objects.append({"kind": "thumbnail", "local_id": name,
                    "local_path": f"/thumb/{name}", "status": "done"})
    by_key = _node_objects_register(ctx, objects)
    return {kind: item for (kind, _lid), item in by_key.items()}


def _video_placement_finish(job_id):
    """视频任务结束（成功/失败/取消）：按已注册全局对象 ID 上报最终状态与路径。"""
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(job_id)
        job = dict(job) if isinstance(job, dict) else {}
    if not job:
        return None
    objects = job.get("objects")
    if not isinstance(objects, dict):
        return None
    status = str(job.get("status") or "failed")
    items = []
    task_oid = objects.get("task")
    if isinstance(task_oid, str) and task_oid:
        items.append({"object_id": task_oid, "status": status,
                      "local_path": f"/api/video/jobs/{job_id}"})
    video_oid = objects.get("video")
    if isinstance(video_oid, str) and video_oid:
        name = os.path.basename(str(job.get("file") or f"vid_{job_id}.mp4"))
        items.append({"object_id": video_oid, "status": status,
                      "local_path": f"/video/{name}"})
    if not items:
        return None
    return _node_objects_report(items)


def _internal_object_validate(domain, kind, local_id):
    try:
        dom = cluster_objects.validate_domain(domain)
        cluster_objects.validate_local_id(local_id)
        cluster_objects.validate_kind(kind)
    except cluster_objects.ObjectValidationError:
        raise HTTPException(404, "对象不存在")
    if kind not in _OBJ_ORIGIN_KINDS.get(dom, ()):
        raise HTTPException(404, "对象不存在")
    return dom, kind, local_id


def _remove_thumb_files(image_name):
    stem = os.path.splitext(os.path.basename(str(image_name or "")))[0]
    if not stem:
        return 0
    try:
        names = os.listdir(THUMB_DIR)
    except OSError:
        return 0
    removed = 0
    for fn in names:
        if fn == f"{stem}.jpg" or (fn.startswith(stem + "_")
                                   and fn.endswith(".jpg")):
            try:
                os.remove(os.path.join(THUMB_DIR, fn))
                removed += 1
            except OSError:
                pass
    return removed


def _internal_video_job(jid):
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(jid)
        if isinstance(job, dict):
            out = dict(job)
            out.setdefault("id", jid)
            return out
    for name in (f"vid_{jid}.mp4", f"tmp_api_vid_{jid}.mp4"):
        meta = _video_read_meta(name)
        if meta:
            meta.setdefault("id", jid)
            meta.setdefault("file", name)
            return meta
    raise HTTPException(404, "任务不存在")


def _internal_delete_job(jid):
    with _lock:
        mem_job = dict(_jobs.get(jid) or {}) if isinstance(_jobs.get(jid), dict) else {}
    conn = db()
    try:
        row = conn.execute("SELECT results FROM jobs WHERE id=?", (jid,)).fetchone()
        if row is None and not mem_job:
            raise HTTPException(404, "job not found")
        if row is None:
            results = mem_job.get("results") or []
        else:
            try:
                results = json.loads(row[0] or "[]")
            except Exception:
                results = []
            conn.execute("DELETE FROM jobs WHERE id=?", (jid,))
            conn.commit()
    finally:
        conn.close()
    with _lock:
        _jobs.pop(jid, None)
    for r in results if isinstance(results, list) else []:
        img = r.get("image") if isinstance(r, dict) else None
        if not img:
            continue
        path = _find_source(img)
        if path:
            try:
                os.remove(path)
            except OSError:
                pass
        _remove_thumb_files(img)
    return {"ok": True}


def _internal_delete_image_file(name):
    path = _find_source(name)
    if not path:
        raise HTTPException(404, "not found")
    try:
        os.remove(path)
    except OSError:
        raise HTTPException(404, "not found")
    _remove_thumb_files(name)
    return {"ok": True}


def _internal_delete_thumbnail_file(name):
    removed = _remove_thumb_files(name)
    if not removed:
        raise HTTPException(404, "not found")
    return {"ok": True}


def _internal_delete_video_task(jid):
    with _VIDEO_JOBS_LOCK:
        job = _VIDEO_JOBS.get(jid)
        job = dict(job) if isinstance(job, dict) else None
    name = os.path.basename((job or {}).get("file") or f"vid_{jid}.mp4")
    meta = _video_read_meta(name)
    path = os.path.join(VIDEO_DIR, name)
    if job is None and not meta and not os.path.isfile(path):
        raise HTTPException(404, "任务不存在")
    status = (job or meta or {}).get("status")
    if status in ("queued", "running", "starting", "waiting"):
        raise HTTPException(409, "视频正在生成，不能删除")
    with _VIDEO_JOBS_LOCK:
        _VIDEO_JOBS.pop(jid, None)
    for p in (path, _video_meta_path(name)):
        if p:
            try:
                os.remove(p)
            except OSError:
                pass
    return {"ok": True}


def _internal_delete_video_file(name):
    base = os.path.basename(str(name or ""))
    if (not base or base != name or not base.endswith(".mp4")
            or "/" in name or "\\" in name):
        raise HTTPException(404, "视频不存在")
    path = os.path.join(VIDEO_DIR, base)
    if not os.path.isfile(path):
        raise HTTPException(404, "视频不存在")
    with _VIDEO_JOBS_LOCK:
        for _jid, job in _VIDEO_JOBS.items():
            if isinstance(job, dict) and job.get("file") == base and \
                    job.get("status") in ("queued", "running", "starting",
                                          "waiting"):
                raise HTTPException(409, "视频正在生成，不能删除")
    try:
        os.remove(path)
    except OSError:
        pass
    meta_path = _video_meta_path(base)
    if meta_path:
        try:
            os.remove(meta_path)
        except OSError:
            pass
    with _VIDEO_JOBS_LOCK:
        for jid, job in list(_VIDEO_JOBS.items()):
            if isinstance(job, dict) and job.get("file") == base:
                _VIDEO_JOBS.pop(jid, None)
    return {"ok": True}


def _object_json_private_no_store(payload, status_code=200):
    return JSONResponse(payload, status_code=status_code,
                        headers={"Cache-Control": "private, no-store"})


def _internal_object_delete(dom, kind, local_id):
    if dom == "IMG":
        if kind == "job":
            return _internal_delete_job(local_id)
        if kind == "image":
            return _internal_delete_image_file(local_id)
        if kind == "thumbnail":
            return _internal_delete_thumbnail_file(local_id)
    elif dom == "VID":
        if kind == "task":
            return _internal_delete_video_task(local_id)
        if kind == "video":
            return _internal_delete_video_file(local_id)
    raise HTTPException(404, "对象不存在")


@app.get("/api/internal/objects/{domain}/{kind}/{local_id}")
def api_internal_object_content(domain: str, kind: str, local_id: str,
                                request: Request, w: int = 160):
    """节点内部内容回源（节点令牌）：按 (domain, kind, local_id) 直接取本机对象。"""
    _internal_node_auth(request)
    dom, kind, local_id = _internal_object_validate(domain, kind, local_id)
    if dom == "IMG":
        if kind == "image":
            path = _find_source(local_id)
            if not path:
                raise HTTPException(404, "not found")
            return FileResponse(path, headers={"Cache-Control": "private, no-store"})
        if kind == "thumbnail":
            try:
                out = _ensure_thumb(local_id, w)
            except Exception as e:
                raise HTTPException(500, f"缩略图生成失败: {str(e)[:120]}")
            if not out:
                raise HTTPException(404, "not found")
            return FileResponse(out, media_type="image/jpeg",
                                headers={"Cache-Control": "private, no-store"})
        if kind == "job":
            return _object_json_private_no_store(api_job(local_id))
    elif dom == "VID":
        if kind == "task":
            return _object_json_private_no_store(
                _video_public(_internal_video_job(local_id)))
        if kind == "video":
            base = os.path.basename(local_id)
            if base != local_id or not base.endswith(".mp4"):
                raise HTTPException(404, "视频不存在")
            path = os.path.join(VIDEO_DIR, base)
            if not os.path.isfile(path):
                raise HTTPException(404, "视频不存在")
            return FileResponse(path, media_type="video/mp4",
                                headers={"Cache-Control": "private, no-store"})
    raise HTTPException(404, "对象不存在")


@app.post("/api/internal/objects/delete")
async def api_internal_object_delete(request: Request):
    """节点内部删除（节点令牌）：按 (domain, kind, local_id) 删除本机对象。"""
    _internal_node_auth(request)
    payload = await _cluster_object_read_json(request)
    extra = set(payload) - {"domain", "kind", "local_id"}
    if extra:
        raise HTTPException(400, "请求体包含不支持的字段")
    domain = payload.get("domain")
    kind = payload.get("kind")
    local_id = payload.get("local_id")
    if not all(isinstance(v, str) for v in (domain, kind, local_id)):
        raise HTTPException(400, "domain/kind/local_id 必须是字符串")
    dom, kind, local_id = _internal_object_validate(domain, kind, local_id)
    result = await run_in_threadpool(_internal_object_delete, dom, kind, local_id)
    return _object_json_private_no_store(result)


def _center_object_origin_request(server_id):
    base = _agent_base_for(server_id)
    tok = str(_agent_plain_tokens().get(server_id) or "")
    if not base or not tok:
        raise HTTPException(503, "缺少 Agent 令牌或地址")
    return base, tok


def _center_object_content(obj, w=None):
    dom = str(obj.get("domain") or "")
    kind = str(obj.get("kind") or "")
    local_id = str(obj.get("local_id") or "")
    if (dom not in _OBJ_ORIGIN_KINDS
            or kind not in _OBJ_ORIGIN_KINDS[dom]):
        raise HTTPException(404, "对象内容不支持")
    sid = str(obj.get("server_id") or "")
    if sid == "local":
        if dom == "IMG":
            if kind == "image":
                path = _find_source(local_id)
                if not path:
                    raise HTTPException(404, "not found")
                return FileResponse(path, headers={"Cache-Control": "private, no-store"})
            if kind == "thumbnail":
                try:
                    out = _ensure_thumb(local_id, w or 160)
                except Exception as e:
                    raise HTTPException(500, f"缩略图生成失败: {str(e)[:120]}")
                if not out:
                    raise HTTPException(404, "not found")
                return FileResponse(out, media_type="image/jpeg",
                                    headers={"Cache-Control": "private, no-store"})
            if kind == "job":
                return _object_json_private_no_store(api_job(local_id))
        elif dom == "VID":
            if kind == "task":
                return _object_json_private_no_store(
                    _video_public(_internal_video_job(local_id)))
            if kind == "video":
                base = os.path.basename(local_id)
                if base != local_id or not base.endswith(".mp4"):
                    raise HTTPException(404, "视频不存在")
                path = os.path.join(VIDEO_DIR, base)
                if not os.path.isfile(path):
                    raise HTTPException(404, "视频不存在")
                return FileResponse(path, media_type="video/mp4",
                                    headers={"Cache-Control": "private, no-store"})
        raise HTTPException(404, "对象不存在")
    base, tok = _center_object_origin_request(sid)
    url = (base + "/agent/proxy/5569/api/internal/objects/"
           f"{dom}/{kind}/{quote(local_id, safe='')}")
    if kind == "thumbnail" and w is not None:
        url += f"?w={int(w)}"
    req = urllib.request.Request(url, headers={"X-Agent-Token": tok},
                                 method="GET")
    try:
        r = _AGENT_OPENER.open(req, timeout=60)
    except urllib.error.HTTPError as e:
        if 300 <= e.code < 400:
            # 禁止跟随重定向：不读出响应体、不向 Location 转发节点令牌
            raise HTTPException(502, f"原节点内容接口 HTTP {e.code}")
        try:
            e.read(1024)
        except Exception:
            pass
        raise HTTPException(404 if e.code == 404 else 502,
                            f"原节点内容接口 HTTP {e.code}")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(502, f"原节点不可达: {str(e)[:120]}")
    try:
        _status = int(getattr(r, "status", 200) or 200)
        if _status == 404:
            raise HTTPException(404, "原节点对象不存在")
        if _status >= 300 or _status < 200:
            raise HTTPException(502, f"原节点内容接口 HTTP {_status}")
        _cl = None
        try:
            _cl = (r.headers.get("Content-Length")
                   if getattr(r, "headers", None) is not None else None)
        except Exception:
            _cl = None
        if _cl is not None:
            try:
                if int(_cl) > _CENTER_OBJECT_MAX_BYTES:
                    raise HTTPException(413, "对象过大")
            except (TypeError, ValueError):
                pass
        ctype = (r.headers.get("Content-Type")
                 if getattr(r, "headers", None) is not None
                 else None) or "application/octet-stream"
    except HTTPException:
        try:
            r.close()
        except Exception:
            pass
        raise
    except Exception as e:
        try:
            r.close()
        except Exception:
            pass
        raise HTTPException(502, f"原节点内容响应非法: {str(e)[:120]}")

    def _iter_origin():
        total = 0
        try:
            while True:
                try:
                    chunk = r.read(1024 * 1024)
                except Exception:
                    break
                if not chunk:
                    break
                total += len(chunk)
                if total > _CENTER_OBJECT_MAX_BYTES:
                    break
                yield chunk
        finally:
            close = getattr(r, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
            exit_fn = getattr(r, "__exit__", None)
            if callable(exit_fn):
                try:
                    exit_fn(None, None, None)
                except Exception:
                    pass

    return StreamingResponse(_iter_origin(), media_type=ctype,
                             headers={"Cache-Control": "private, no-store"})


def _center_object_delete_origin(obj):
    """按对象 server_id 回源原节点删除；确认成功后调用方才可删除中心索引。

    非 IMG/VID 域保持 fail-closed 503；原节点 404 视为已删除；节点故障 502 且保留索引。
    """
    dom = str(obj.get("domain") or "")
    kind = str(obj.get("kind") or "")
    local_id = str(obj.get("local_id") or "")
    if (dom not in _OBJ_ORIGIN_KINDS
            or kind not in _OBJ_ORIGIN_KINDS[dom]):
        raise HTTPException(503, "原节点回源删除尚未接入")
    sid = str(obj.get("server_id") or "")
    if sid == "local":
        try:
            _internal_object_delete(dom, kind, local_id)
        except HTTPException as exc:
            if exc.status_code == 404:
                return                # 本机对象已不存在：视为已删除
            raise
        return
    base, tok = _center_object_origin_request(sid)
    url = base + "/agent/proxy/5569/api/internal/objects/delete"
    body = json.dumps({"domain": dom, "kind": kind,
                       "local_id": local_id}).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"X-Agent-Token": tok, "Content-Type": "application/json"})
    try:
        with _AGENT_OPENER.open(req, timeout=30) as r:
            _status = int(getattr(r, "status", 200) or 200)
            if _status == 404:
                return
            if _status == 409:
                raise HTTPException(409, "原节点对象正在使用，不能删除")
            if _status >= 300 or _status < 200:
                raise HTTPException(502, f"原节点删除失败 HTTP {_status}")
            r.read(64 * 1024)
    except urllib.error.HTTPError as e:
        if 300 <= e.code < 400:
            # 禁止跟随重定向：不读出响应体、不向 Location 转发节点令牌
            raise HTTPException(502, f"原节点删除失败 HTTP {e.code}")
        try:
            e.read(1024)
        except Exception:
            pass
        if e.code == 404:
            return                    # 原节点已无该对象：视为已删除
        if e.code == 409:
            raise HTTPException(409, "原节点对象正在使用，不能删除")
        raise HTTPException(502, f"原节点删除失败 HTTP {e.code}")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(502, f"原节点不可达: {str(e)[:120]}")


def _agent_server_cfg(sid):
    if sid == "local":
        return {"id": "local",
                "address": _settings.get("local_address") or _primary_ip(),
                "agent_port": _AGENT_DEFAULT_PORT}
    for s in _servers_cfg():
        if isinstance(s, dict) and s.get("id") == sid:
            return s
    return None


def _agent_base_for(sid):
    s = _agent_server_cfg(sid)
    if not s:
        return ""
    host = _agent_host(s)
    port = _agent_port(s)
    return f"http://{host}:{port}" if host else ""


def _agent_exec(sid, body, timeout=60):
    base = _agent_base_for(sid)
    tok = _agent_plain_tokens().get(sid)
    if not base or not tok:
        raise HTTPException(400, f"Agent 未配置: {sid}")
    req = urllib.request.Request(
        base + "/agent/exec", data=json.dumps(body).encode(),
        headers={"X-Agent-Token": tok, "Content-Type": "application/json"},
        method="POST")
    try:
        with _AGENT_OPENER.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        try:
            d = json.loads(e.read().decode() or "{}")
        except Exception:
            d = {}
        raise HTTPException(e.code, d.get("error") or f"Agent HTTP {e.code}")
    except Exception as e:
        raise HTTPException(502, f"Agent 不可达: {str(e)[:160]}")


_model_jobs = {}
_model_jobs_lock = threading.Lock()


def _model_job_update(jid, **kw):
    with _model_jobs_lock:
        j = _model_jobs.get(jid)
        if j:
            j.update(kw)
            j["updated"] = time.time()


def _model_install_worker(jid, target, vendor, model, files,
                          source="", repo="", revision=""):
    try:
        _model_job_update(jid, status="checking", message="检查目标机")
        has = _agent_exec(target, {"op": "model.has", "vendor": vendor,
                                   "model": model}, timeout=30)
        if has.get("exists"):
            _model_job_update(jid, status="done", message="目标机已有该模型",
                              result=has)
            return
        sids = [s.get("id") for s in _servers_cfg()
                if isinstance(s, dict) and s.get("id")]
        if "local" not in sids:
            sids.append("local")
        source = None
        for sid in sids:
            if sid == target:
                continue
            try:
                h = _agent_exec(sid, {"op": "model.has", "vendor": vendor,
                                      "model": model}, timeout=20)
            except HTTPException:
                continue
            if h.get("exists"):
                source = sid
                prefix = h.get("path") or ""
                break
        if source:
            _model_job_update(jid, status="transferring",
                              message=f"从 {source} 直传")
            tcfg = _agent_server_cfg(target)
            ticket = uuid.uuid4().hex
            _agent_exec(source, {"op": "transfer.allow", "ticket": ticket,
                                 "prefix": prefix,
                                 "target_ip": _agent_host(tcfg) or "",
                                 "ttl": 3600}, timeout=20)
            res = _agent_exec(target, {
                "op": "model.fetch", "vendor": vendor, "model": model,
                "base_url": _agent_base_for(source), "ticket": ticket},
                timeout=21600)
            _model_job_update(jid, status="done", message="直传完成",
                              source=source, result=res)
            return
        if files:
            _model_job_update(jid, status="downloading",
                              message="外网下载")
            res = _agent_exec(target, {"op": "model.pull", "vendor": vendor,
                                       "model": model, "files": files,
                                       "source": source or "url",
                                       "repo": repo, "revision": revision},
                              timeout=21600)
            _model_job_update(jid, status="done", message="下载完成",
                              source="external", result=res)
            return
        _model_job_update(jid, status="failed",
                          message="其他节点没有该模型，且未提供外网文件清单")
    except HTTPException as e:
        _model_job_update(jid, status="failed", message=str(e.detail)[:300])
    except Exception as e:
        _model_job_update(jid, status="failed", message=str(e)[:300])


@app.post("/api/cluster/models/install")
def api_cluster_model_install(req: dict, request: Request):
    _require_admin(request)
    target = str((req or {}).get("target") or "")
    vendor = str((req or {}).get("vendor") or "")
    model = str((req or {}).get("model") or "")
    files = (req or {}).get("files")
    source = str((req or {}).get("source") or "")
    repo = str((req or {}).get("repo") or "")
    revision = str((req or {}).get("revision") or "")
    if not target or not vendor or not model:
        raise HTTPException(400, "target/vendor/model 必填")
    if not _agent_server_cfg(target):
        raise HTTPException(404, "目标服务器不存在")
    if files is not None and not isinstance(files, list):
        raise HTTPException(400, "files 必须是数组")
    jid = uuid.uuid4().hex[:12]
    with _model_jobs_lock:
        _model_jobs[jid] = {"id": jid, "target": target, "vendor": vendor,
                            "model": model, "status": "queued",
                            "message": "排队", "source": "",
                            "started": time.time(), "updated": time.time()}
        if len(_model_jobs) > 200:
            for k in sorted(_model_jobs, key=lambda x: _model_jobs[x]["started"])[:50]:
                _model_jobs.pop(k, None)
    threading.Thread(target=_model_install_worker,
                     args=(jid, target, vendor, model, files,
                           source, repo, revision),
                     daemon=True, name="model-install").start()
    return {"ok": True, "job_id": jid}


@app.get("/api/cluster/models/jobs/{jid}")
def api_cluster_model_job(jid: str, request: Request):
    _require_admin(request)
    with _model_jobs_lock:
        j = dict(_model_jobs.get(jid) or {})
    if not j:
        raise HTTPException(404, "任务不存在")
    return j


@app.get("/api/cluster/models")
def api_cluster_models(request: Request):
    _require_admin(request)
    sids = ["local"] + [s.get("id") for s in _servers_cfg()
                        if isinstance(s, dict) and s.get("id")]
    out = []
    for sid in sids:
        try:
            d = _agent_exec(sid, {"op": "model.inventory"}, timeout=20)
            out.append({"server_id": sid, "ok": True,
                        "models": d.get("models") or []})
        except HTTPException as e:
            out.append({"server_id": sid, "ok": False, "error": e.detail})
    return {"servers": out}


@app.post("/api/cluster/models/transfer")
def api_cluster_model_transfer(req: dict, request: Request):
    _require_admin(request)
    target = str((req or {}).get("target") or "")
    source = str((req or {}).get("source") or "")
    vendor = str((req or {}).get("vendor") or "")
    model = str((req or {}).get("model") or "")
    try:
        ttl = int((req or {}).get("ttl") or 600)
    except (TypeError, ValueError):
        ttl = 600
    if not target or not source or not vendor or not model:
        raise HTTPException(400, "target/source/vendor/model 必填")
    if target == source:
        raise HTTPException(400, "source 与 target 不能相同")
    tcfg = _agent_server_cfg(target)
    scfg = _agent_server_cfg(source)
    if not tcfg or not scfg:
        raise HTTPException(404, "服务器不存在")
    has = _agent_exec(source, {"op": "model.has", "vendor": vendor,
                               "model": model}, timeout=30)
    if not has.get("exists"):
        raise HTTPException(404, "源端没有该模型")
    ticket = uuid.uuid4().hex
    _agent_exec(source, {"op": "transfer.allow", "ticket": ticket,
                         "prefix": has.get("path") or "",
                         "target_ip": _agent_host(tcfg) or "",
                         "ttl": ttl}, timeout=20)
    return {"ok": True, "ticket": ticket, "base_url": _agent_base_for(source),
            "vendor": vendor, "model": model, "target": target,
            "source": source, "prefix": has.get("path") or "", "ttl": ttl,
            "hint": "目标 Agent exec model.fetch {vendor,model,base_url,ticket}"}


@app.get("/api/cluster/status")
def api_cluster_status(request: Request):
    _require_admin(request)
    with _cluster_cv:
        _cluster_ensure()
    snap = _cluster_observation_snapshot()

    # 旧字段保持原口径与结构：local、账本中任意状态租约 server_id、租约 waiter server_id
    active_by_sid = {}
    occupied_by_sid = {}
    for l in snap["leases"]:
        if l["state"] in ("active", "unknown", "draining", "expired"):
            occupied_by_sid.setdefault(l["server_id"], []).append(l)
        if l["state"] != "active":
            continue
        active_by_sid.setdefault(l["server_id"], []).append(l)
    # 旧口径：账本中任意状态的租约 server_id 与 local 都出现
    sids = {l["server_id"] for l in snap["leases"]} | {"local"}
    for w in snap["waiting"]:
        sids.add(w["server_id"])
    servers = {}
    for sid in list(sids):
        managed = _cluster_managed(sid)
        busy = set()
        for l in occupied_by_sid.get(sid, []):
            busy.update(l["gpus"])
        servers[sid] = {
            "managed_gpus": managed,
            "free_gpus": sorted(set(managed) - busy),
            "leases": [], "waiting": [],
        }
    for sid, rows in active_by_sid.items():
        if sid not in servers:
            managed = _cluster_managed(sid)
            busy = set()
            for l in occupied_by_sid.get(sid, []):
                busy.update(l["gpus"])
            servers[sid] = {
                "managed_gpus": managed,
                "free_gpus": sorted(set(managed) - busy),
                "leases": [], "waiting": [],
            }
        for l in rows:
            servers[sid]["leases"].append({
                "lease_id": l["lease_id"], "domain": l["domain"],
                "group_id": l.get("group_id", "default"),
                "gpus": sorted(l["gpus"]), "workers": l["workers"],
                "mem_budget_mb": l["mem_budget_mb"], "epoch": l["epoch"],
                "expires_at": l["expires_at"]})
    for w in snap["waiting"]:
        sid = w["server_id"]
        if sid not in servers:
            managed = _cluster_managed(sid)
            busy = set()
            for l in occupied_by_sid.get(sid, []):
                busy.update(l["gpus"])
            servers[sid] = {
                "managed_gpus": managed,
                "free_gpus": sorted(set(managed) - busy),
                "leases": [], "waiting": [],
            }
        servers[sid]["waiting"].append({
            "domain": w["domain"], "group_id": w.get("group_id", "default"),
            "position": w["position"],
            "gpus": sorted(w["gpus"]), "enqueued_at": w["enqueued_at"]})
    return {"ok": True, "servers": servers, "domains": snap["domains"],
            "slots": snap["slots"], "shapes": snap["shapes"],
            "server_time": time.time()}


# ==================== 部署空闲闸门：只读聚合状态 ====================
_DEPLOY_GATE_BASE_DOMAINS = ("IMG", "VID", "TTS", "ASR")
_DEPLOY_GATE_EXTRA_DOMAINS = ("OCR", "PADDLEOCR")
_DEPLOY_GATE_HB_MAX_AGE_S = 30.0
_DEPLOY_GATE_HB_FUTURE_SKEW_S = 5.0
_DEPLOY_GATE_NODE_TIMEOUT_S = 5


def _deploy_gate_add_reason(reasons, reason):
    if reason not in reasons:
        reasons.append(reason)


def _deploy_gate_is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _deploy_gate_is_zero_int(value):
    return _deploy_gate_is_int(value) and value == 0


def _deploy_gate_is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _deploy_gate_hb_fresh(updated, server_time):
    if not (_deploy_gate_is_finite_number(updated)
            and _deploy_gate_is_finite_number(server_time)):
        return False
    try:
        u = float(updated)
        now = float(server_time)
    except (TypeError, ValueError, OverflowError):
        return False
    if u <= 0:
        return False
    age = now - u
    return (-_DEPLOY_GATE_HB_FUTURE_SKEW_S
            <= age <= _DEPLOY_GATE_HB_MAX_AGE_S)


def _deploy_gate_domains_summary(rows):
    out = []
    if not isinstance(rows, list):
        return out
    for row in rows:
        if not isinstance(row, dict):
            continue
        item = dict(row)
        upd = item.get("updated")
        if not _deploy_gate_is_finite_number(upd):
            item["updated"] = None
        out.append(item)
    return out


def _deploy_gate_check_node_status(sid, st, reasons):
    """检查节点 BFF /api/status；返回 domains dict（缺失/非法返回 None）。"""
    if st.get("busy") is not False:
        _deploy_gate_add_reason(reasons, f"node_busy:{sid}")
    if st.get("switching") is not False:
        _deploy_gate_add_reason(reasons, f"node_switching:{sid}")

    q = st.get("queue")
    if not isinstance(q, dict):
        _deploy_gate_add_reason(reasons, f"node_queue_invalid:{sid}")
    else:
        w = q.get("waiting")
        if not _deploy_gate_is_int(w):
            _deploy_gate_add_reason(reasons, f"node_queue_invalid:{sid}")
        elif w != 0:
            _deploy_gate_add_reason(reasons, f"node_queue_busy:{sid}")
        targets = q.get("targets")
        if not isinstance(targets, dict):
            _deploy_gate_add_reason(reasons, f"node_queue_invalid:{sid}")
        else:
            for node in targets.values():
                if not isinstance(node, dict):
                    _deploy_gate_add_reason(
                        reasons, f"node_queue_invalid:{sid}")
                    continue
                for field in ("active", "waiting"):
                    v = node.get(field)
                    if not _deploy_gate_is_int(v):
                        _deploy_gate_add_reason(
                            reasons, f"node_queue_invalid:{sid}")
                    elif v != 0:
                        _deploy_gate_add_reason(
                            reasons, f"node_queue_busy:{sid}")

    tq = st.get("tts_queue")
    if not isinstance(tq, dict):
        _deploy_gate_add_reason(reasons, f"node_tts_queue_invalid:{sid}")
    else:
        for field in ("waiting", "loading_total"):
            v = tq.get(field)
            if not _deploy_gate_is_int(v):
                _deploy_gate_add_reason(
                    reasons, f"node_tts_queue_invalid:{sid}")
            elif v != 0:
                _deploy_gate_add_reason(
                    reasons, f"node_tts_queue_busy:{sid}")
        targets = tq.get("targets")
        if not isinstance(targets, dict):
            _deploy_gate_add_reason(reasons, f"node_tts_queue_invalid:{sid}")
        else:
            for node in targets.values():
                if not isinstance(node, dict):
                    _deploy_gate_add_reason(
                        reasons, f"node_tts_queue_invalid:{sid}")
                    continue
                for field in ("active", "waiting"):
                    v = node.get(field)
                    if not _deploy_gate_is_int(v):
                        _deploy_gate_add_reason(
                            reasons, f"node_tts_queue_invalid:{sid}")
                    elif v != 0:
                        _deploy_gate_add_reason(
                            reasons, f"node_tts_queue_busy:{sid}")

    tts = st.get("tts")
    if not isinstance(tts, dict):
        _deploy_gate_add_reason(reasons, f"node_tts_invalid:{sid}")
    else:
        for field in ("active", "pending"):
            v = tts.get(field)
            if not _deploy_gate_is_int(v):
                _deploy_gate_add_reason(reasons, f"node_tts_invalid:{sid}")
            elif v != 0:
                _deploy_gate_add_reason(reasons, f"node_tts_busy:{sid}")

    if "pools" not in st:
        _deploy_gate_add_reason(reasons, f"node_tela_invalid:{sid}")
    else:
        pools = st.get("pools")
        if not isinstance(pools, dict) or "tela" not in pools:
            _deploy_gate_add_reason(reasons, f"node_tela_invalid:{sid}")
        else:
            tela = pools.get("tela")
            if not isinstance(tela, dict):
                _deploy_gate_add_reason(reasons, f"node_tela_invalid:{sid}")
            else:
                for val in tela.values():
                    if not _deploy_gate_is_finite_number(val):
                        _deploy_gate_add_reason(
                            reasons, f"node_tela_invalid:{sid}")
                    elif val != 0:
                        _deploy_gate_add_reason(
                            reasons, f"node_tela_busy:{sid}")

    doms = st.get("domains")
    if not isinstance(doms, dict):
        _deploy_gate_add_reason(reasons, f"node_domains_invalid:{sid}")
        return None
    for dom, val in doms.items():
        if val not in ("stopped", "ready"):
            _deploy_gate_add_reason(
                reasons, f"node_domain_not_idle:{sid}:{dom}")
    return doms


def _deploy_gate_is_local(sid, cfg):
    """与 CLI 一致：id=local 或显式 local=true 均不参与节点闸门。"""
    return sid == "local" or (isinstance(cfg, dict)
                              and cfg.get("local") is True)


def _deploy_gate_evaluate(server_time, active_forwards, leases, waiting,
                          heartbeat_domains, servers_cfg, node_statuses):
    """纯判定函数：fail-closed 汇总中心/节点/心跳，返回 idle 与 reasons。"""
    reasons = []
    if not _deploy_gate_is_int(active_forwards):
        _deploy_gate_add_reason(reasons, "active_forwards_invalid")
    elif active_forwards != 0:
        _deploy_gate_add_reason(
            reasons, f"active_forwards={active_forwards}")

    leases_list = leases if isinstance(leases, list) else []
    if not isinstance(leases, list):
        _deploy_gate_add_reason(reasons, "leases_invalid")
    active_leases = sum(
        1 for l in leases_list
        if isinstance(l, dict) and l.get("state") == "active")
    if active_leases:
        _deploy_gate_add_reason(reasons, f"active_leases={active_leases}")
    unresolved_leases = sum(
        1 for l in leases_list
        if isinstance(l, dict) and l.get("state") not in ("active", "released"))
    if unresolved_leases:
        _deploy_gate_add_reason(
            reasons, f"unresolved_leases={unresolved_leases}")

    waiting_list = waiting if isinstance(waiting, list) else []
    if not isinstance(waiting, list):
        _deploy_gate_add_reason(reasons, "waiting_invalid")
    waiting_count = len(waiting_list)
    if waiting_count:
        _deploy_gate_add_reason(reasons, f"waiting={waiting_count}")

    hb_rows = heartbeat_domains if isinstance(heartbeat_domains, list) else []
    if not isinstance(heartbeat_domains, list):
        _deploy_gate_add_reason(reasons, "heartbeat_domains_invalid")
    hb_by_key = {}
    for row in hb_rows:
        if not isinstance(row, dict):
            _deploy_gate_add_reason(reasons, "heartbeat_domains_invalid")
            continue
        sid = str(row.get("server_id") or "")
        dom = str(row.get("domain") or "")
        hb_by_key[(sid, dom)] = row
        if not _deploy_gate_hb_fresh(row.get("updated"), server_time):
            _deploy_gate_add_reason(
                reasons, f"stale_heartbeat:{sid}:{dom}")
        if not (_deploy_gate_is_zero_int(row.get("active_jobs"))
                and _deploy_gate_is_zero_int(row.get("queue_depth"))):
            _deploy_gate_add_reason(
                reasons, f"heartbeat_busy:{sid}:{dom}")

    status_map = node_statuses if isinstance(node_statuses, dict) else {}
    servers_summary = {}
    cfg_list = servers_cfg if isinstance(servers_cfg, list) else []
    for cfg in cfg_list:
        if not isinstance(cfg, dict):
            _deploy_gate_add_reason(reasons, "server_cfg_invalid")
            continue
        sid = str(cfg.get("id") or "")
        if not sid:
            _deploy_gate_add_reason(reasons, "server_cfg_invalid")
            continue
        if _deploy_gate_is_local(sid, cfg):
            continue
        if not bool(cfg.get("enabled", True)):
            continue
        s_reasons = []
        drained = cfg.get("drain") is True
        if not drained:
            _deploy_gate_add_reason(
                s_reasons, f"server_not_drained:{sid}")
        st = status_map.get(sid)
        bff_domains = None
        if not isinstance(st, dict):
            node_state = "unreachable"
            _deploy_gate_add_reason(
                s_reasons, f"node_status_unreachable:{sid}")
        else:
            node_state = "ok"
            bff_domains = _deploy_gate_check_node_status(
                sid, st, s_reasons)
        required = []
        if isinstance(bff_domains, dict):
            for dom in _DEPLOY_GATE_BASE_DOMAINS:
                if dom not in bff_domains:
                    _deploy_gate_add_reason(
                        s_reasons, f"node_domain_invalid:{sid}:{dom}")
                    required.append(dom)
                elif bff_domains.get(dom) != "stopped":
                    required.append(dom)
        s_domains_cfg = cfg.get("domains")
        if not isinstance(s_domains_cfg, dict):
            s_domains_cfg = {}
        for dom in _DEPLOY_GATE_EXTRA_DOMAINS:
            dcfg = s_domains_cfg.get(dom)
            enabled = isinstance(dcfg, dict) and bool(dcfg.get("enabled"))
            if enabled or (sid, dom) in hb_by_key:
                required.append(dom)
        for dom in required:
            if (sid, dom) not in hb_by_key:
                _deploy_gate_add_reason(
                    s_reasons, f"missing_heartbeat:{sid}:{dom}")
        for r in s_reasons:
            _deploy_gate_add_reason(reasons, r)
        servers_summary[sid] = {
            "drained": drained,
            "node_status": node_state,
            "reasons": list(s_reasons),
        }

    return {
        "idle": not reasons,
        "reasons": reasons,
        "active_leases": active_leases,
        "unresolved_leases": unresolved_leases,
        "waiting": waiting_count,
        "servers": servers_summary,
        "domains": _deploy_gate_domains_summary(heartbeat_domains),
    }


@app.get("/api/cluster/deploy-gate/status")
def api_cluster_deploy_gate_status(request: Request):
    """管理员只读部署空闲闸门：聚合中心在途/租约/等待/心跳与节点 BFF。"""
    _require_admin(request)
    with _cluster_cv:
        _cluster_ensure()
    snap = _cluster_observation_snapshot()
    servers_cfg = list(_servers_cfg())
    tokens = _agent_plain_tokens()
    if not isinstance(tokens, dict):
        tokens = {}
    node_statuses = {}
    for s in servers_cfg:
        if not isinstance(s, dict):
            continue
        sid = str(s.get("id") or "")
        if not sid or _deploy_gate_is_local(sid, s):
            continue
        if not bool(s.get("enabled", True)):
            continue
        if sid in node_statuses:
            continue
        host = _agent_host(s)
        tok = str(tokens.get(sid) or "")
        if not host or not tok:
            node_statuses[sid] = None
            continue
        url = (f"http://{host}:{_agent_port(s)}"
               "/agent/proxy/5569/api/status")
        try:
            d = _agent_get_json(url, tok,
                                timeout=_DEPLOY_GATE_NODE_TIMEOUT_S)
        except Exception:
            d = None
        node_statuses[sid] = d if isinstance(d, dict) else None
    # 节点查询完成后再采集时间与在途计数，心跳新鲜度按同一时刻判定。
    server_time = time.time()
    active_forwards = _forward_active_count()
    result = _deploy_gate_evaluate(
        server_time=server_time,
        active_forwards=active_forwards,
        leases=snap.get("leases"),
        waiting=snap.get("waiting"),
        heartbeat_domains=snap.get("domains"),
        servers_cfg=servers_cfg,
        node_statuses=node_statuses,
    )
    payload = {
        "ok": True,
        "idle": result["idle"],
        "reasons": result["reasons"],
        "server_time": server_time,
        "active_forwards": active_forwards,
        "forward_inflight_limit": max(1, int(_FORWARD_INFLIGHT_MAX)),
        "forward_close_pending": _forward_close_pending_count(),
        "forward_anon_active": _forward_anon_active_count(),
        "forward_anon_per_ip_limit": max(1, int(_FORWARD_ANON_PER_IP_MAX)),
        "active_leases": result["active_leases"],
        "unresolved_leases": result["unresolved_leases"],
        "waiting": result["waiting"],
        "servers": result["servers"],
        "domains": result["domains"],
    }
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


# ==================== 每机 Agent：安装与分发（阶段 B 基础） ====================
_AGENT_FILES = {"install.sh": "tools/install_agent.sh", "agent.py": "agent.py"}


def _primary_ip():
    """本机内网 IPv4（local_address 缺失/为回环时兜底）。"""
    import socket
    try:
        out = socket.gethostbyname_ex(socket.gethostname())[2]
        for ip in out:
            if not ip.startswith("127."):
                return ip
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.0.1", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass
    return ""


def _agent_hash(tok):
    return hashlib.sha256(str(tok).encode("utf-8")).hexdigest()


# ---- 出站轮询：中心 -> Agent -------------------------------------------------
# settings 只存 token 的 SHA-256（入站校验用）；中心主动探测 Agent 需要明文，
# 因此单独存 run/agent_tokens.json（0600，不随 settings 接口返回）。
_AGENT_TOK_FILE = os.path.join(RUN_DIR, "agent_tokens.json")
_AGENT_DEFAULT_PORT = 5578
_agent_status = {}          # sid -> 最近一次探测结果
_agent_status_lock = threading.Lock()


def _agent_plain_tokens():
    try:
        with open(_AGENT_TOK_FILE, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _agent_token_put(sid, tok):
    d = _agent_plain_tokens()
    d[str(sid)] = str(tok)
    tmp = _AGENT_TOK_FILE + ".tmp"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(d, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, _AGENT_TOK_FILE)
        os.chmod(_AGENT_TOK_FILE, 0o600)
    except OSError as e:
        logger.warning(f"保存 Agent token 明文失败: {e}")


def _agent_host(s):
    """服务器登记地址里的主机名（忽略其端口，Agent 端口单独配置）。"""
    from urllib.parse import urlsplit
    addr = str((s or {}).get("address") or "").strip()
    if not addr:
        return ""
    raw = addr if "://" in addr else "//" + addr
    try:
        return urlsplit(raw).hostname or ""
    except Exception:
        return ""


def _agent_port(s):
    try:
        p = int((s or {}).get("agent_port") or _AGENT_DEFAULT_PORT)
        return p if 0 < p < 65536 else _AGENT_DEFAULT_PORT
    except (TypeError, ValueError):
        return _AGENT_DEFAULT_PORT


def _agent_get_json(url, tok, timeout=3):
    req = urllib.request.Request(
        url, headers={"X-Agent-Token": tok, "Accept": "application/json"})
    with _AGENT_OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _agent_config_identity_matches(server, res):
    return (str((server or {}).get("address") or "")
            == str((res or {}).get("address") or "")
            and _agent_port(server) == int((res or {}).get("agent_port") or 0)
            and _server_config_epoch(server)
            == str((res or {}).get("config_epoch") or ""))


def _agent_publish_status(s, res):
    """在统一锁顺序下发布仍属于当前服务器身份的最新状态。"""
    sid = str((s or {}).get("id") or "")
    with _SETTINGS_LOCK:
        current = (_agent_local_cfg() if sid == "local"
                   else _server_cfg_by_id(sid))
        if (not current or not current.get("enabled", True)
                or not _agent_config_identity_matches(current, res)):
            return False, {}
        with _agent_status_lock:
            prev = _agent_status.get(sid) or {}
            try:
                newer = (str(prev.get("config_epoch") or "")
                         == str(res.get("config_epoch") or "")
                         and float(prev.get("checked") or 0)
                         > float(res.get("checked") or 0))
            except (TypeError, ValueError):
                newer = False
            if newer:
                return False, prev
            _agent_status[sid] = res
        if sid and sid != "local" and res.get("online"):
            try:
                actual = _agent_gpu_indices(res)
                dirty = False
                if (res.get("managed_gpus")
                        and current.get("managed_gpus_cached")
                        != res["managed_gpus"]):
                    current["managed_gpus_cached"] = res["managed_gpus"]
                    dirty = True
                if current.get("gpus_cached") != actual:
                    current["gpus_cached"] = actual
                    dirty = True
                try:
                    old_ts = float(current.get("gpus_cached_at") or 0)
                except (TypeError, ValueError):
                    old_ts = 0.0
                if time.time() - old_ts > 300:
                    current["gpus_cached_at"] = time.time()
                    dirty = True
                if dirty:
                    _save_settings()
            except Exception:
                pass
        return True, prev


def _agent_poll_once(s):
    """探测一台服务器的 Agent，返回归一化状态（不抛异常）。"""
    sid = str((s or {}).get("id") or "")
    host = _agent_host(s)
    port = _agent_port(s)
    tok = str(_agent_plain_tokens().get(sid) or "")
    res = {"id": sid, "online": False, "checked": time.time(),
           "address": str((s or {}).get("address") or ""),
           "agent_port": port, "config_epoch": _server_config_epoch(s),
           "url": f"http://{host}:{port}" if host else "",
           "error": "", "gpus": [], "managed_gpus": [],
           "resident": {}, "loading": [], "services": {}, "version": ""}
    if not host:
        res["error"] = "服务器地址为空"
    elif not tok:
        res["error"] = "未保存 Agent token 明文，请重新生成安装命令（会轮换 token 并需重装）"
    else:
        try:
            d = _agent_get_json(f"http://{host}:{port}/agent/status", tok)
            def _num(x, cast=int):
                try:
                    return cast(float(x))
                except (TypeError, ValueError):
                    return None

            gpus = []
            for g in (d.get("gpus") or []):
                if not isinstance(g, dict):
                    continue
                try:
                    idx = int(g.get("index"))
                except (TypeError, ValueError):
                    continue
                total = _num(g.get("total_mb"), int) or 0
                used = _num(g.get("used_mb"), int) or 0
                gpus.append({"index": idx,
                             "name": str(g.get("name") or "")[:80],
                             "used": used, "free": max(0, total - used),
                             "total": total, "util": _num(g.get("util"), int),
                             "temp": _num(g.get("temp"), int),
                             "power_draw": _num(g.get("power_draw"), float),
                             "power_limit": _num(g.get("power_limit"), float)})
            mg = []
            for x in (d.get("managed_gpus") or []):
                try:
                    mg.append(int(x))
                except (TypeError, ValueError):
                    pass
            res.update({"online": True, "gpus": gpus,
                        "managed_gpus": mg,
                        "resident": d.get("resident") or {},
                        "loading": d.get("loading") or [],
                        "services": d.get("services") or {},
                        "version": str(d.get("version") or "")})
        except urllib.error.HTTPError as e:
            if e.code == 401:
                res["error"] = "token 无效（401），请重新生成安装命令"
            else:
                res["error"] = f"Agent 返回 HTTP {e.code}"
        except Exception as e:
            res["error"] = f"连接失败：{e}"
    published, prev = _agent_publish_status(s, res)
    if published and (not prev or prev.get("online") != res["online"]
            or (res.get("error") and res["error"] != prev.get("error"))):
        if res["online"]:
            logger.info(f"Agent {sid} 在线 {res['url']}")
        else:
            logger.warning(f"Agent {sid} 离线 {res['url']}：{res['error']}")
    return res


def _agent_status_fresh_window_s():
    count = len(_servers_cfg()) + 1
    waves = max(1, (count + 7) // 8)
    return max(30.0, 2 * waves * 4 + 10.0)


def _agent_status_matches_server(st, server):
    if (not isinstance(st, dict) or not isinstance(server, dict)
            or not server.get("enabled", True)):
        return False
    try:
        checked = float(st.get("checked") or 0)
        port = int(st.get("agent_port") or 0)
    except (TypeError, ValueError):
        return False
    now = time.time()
    if (not checked or checked > now + 5
            or now - checked > _agent_status_fresh_window_s()):
        return False
    return (str(st.get("address") or "")
            == str(server.get("address") or "")
            and port == _agent_port(server)
            and str(st.get("config_epoch") or "")
            == _server_config_epoch(server))


def _agent_status_raw(sid):
    with _agent_status_lock:
        st = _agent_status.get(str(sid))
        return dict(st) if st else {}


def _agent_status_get(sid, server=None):
    st = _agent_status_raw(sid)
    if server is None:
        server = (_agent_local_cfg() if str(sid) == "local"
                  else _server_cfg_by_id(sid))
    if server is None or not _agent_status_matches_server(st, server):
        return {}
    return st


def _agent_local_cfg():
    """中心所在机也作为一台服务器参与 Agent 轮询（中心模型：每台机都有 Agent）。"""
    addr = str(_settings.get("local_address") or "").strip()
    if not addr or addr.startswith("127.") or addr.startswith("localhost"):
        addr = _primary_ip() or "127.0.0.1"
    return {"id": "local", "address": addr,
            "agent_port": _AGENT_DEFAULT_PORT}


def _agent_poll_batch(targets):
    from concurrent.futures import ThreadPoolExecutor
    targets = [s for s in targets if isinstance(s, dict)]
    if not targets:
        return []
    with ThreadPoolExecutor(max_workers=min(8, len(targets))) as pool:
        return list(pool.map(_agent_poll_once, targets))


def _agent_poll_loop(interval=5.0):
    while True:
        try:
            targets = list(_servers_cfg()) + [_agent_local_cfg()]
            _agent_poll_batch(targets)
        except Exception:
            pass
        time.sleep(interval)


def _agent_cert_path():
    return os.environ.get("IMAGEHUB_TLS_CERT", "/etc/imagehub/tls/imagehub.crt")


def _agent_cert_bytes():
    try:
        with open(_agent_cert_path(), "rb") as f:
            return f.read()
    except OSError:
        return b""


def _agent_install_script():
    """install.sh 内容（注入 agent.py 的 SHA-256）。"""
    try:
        with open(os.path.join(BASE_DIR, "tools", "install_agent.sh"),
                  encoding="utf-8") as f:
            content = f.read()
        with open(os.path.join(BASE_DIR, "agent.py"), "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        rel_pub = os.environ.get("IMAGEHUB_AGENT_RELEASE_PUB",
                                 os.path.join(BASE_DIR, "agent-release.pub"))
        with open(rel_pub, "rb") as f:
            pub_digest = hashlib.sha256(f.read()).hexdigest()
        content = content.replace('EXPECTED_SHA="__AGENT_SHA256__"',
                                   f'EXPECTED_SHA="{digest}"')
        return content.replace('"__RELEASE_PUB_SHA256__"',
                               f'"{pub_digest}"')
    except OSError:
        return ""


# Agent 清单只下发启动所需的非机密环境变量；TOKEN/SECRET/KEY 一律不出中心
_AGENT_ENV_ALLOW = {
    "CUDA_VISIBLE_DEVICES", "QIMAGE_VAE_TILING", "ZIMAGE_BALANCED",
    "MOSS_SPLIT", "EDIT_MODE", "KANDINSKY_MODEL_DIR",
}


def _agent_service_manifest():
    """节点服务清单：Agent 据此执行白名单启停（不下发任意命令/机密）。"""
    svcs = {}
    for name, s in SERVICES.items():
        if not isinstance(s, dict):
            continue
        if not (s.get("app") or s.get("cmd") or s.get("container")):
            continue
        if name == "k6" or str(name).startswith("k6"):
            # k6 启动需要 K6_TOKEN；在节点级密钥注入方案落地前不交给 Agent
            continue
        env = {str(k): str(v) for k, v in (s.get("env") or {}).items()
               if str(k) in _AGENT_ENV_ALLOW}
        if str(s.get("env", {}).get("K6_TOKEN") or ""):
            env.pop("K6_TOKEN", None)
        svcs[name] = {
            "port": int(s.get("port") or 0),
            "cwd": s.get("cwd") or BASE_DIR,
            "app": s.get("app") or "",
            "cmd": [str(x) for x in (s.get("cmd") or [])],
            "env": env,
            "container": s.get("container") or "",
            "health_path": s.get("health_path") or "/health",
            "api": s.get("api") or "",
            "timeout": 600,
        }
    # OCR（MinerU）是 Docker 容器，不在 SERVICES 里，单独登记
    svcs["ocr"] = {"port": 5555, "cwd": "/", "app": "", "cmd": [],
                   "env": {}, "container": "mineru-web",
                   "health_path": "/", "api": "mineru", "timeout": 300}
    # PaddleOCR 三引擎（71）：VL 产线 / VL vLLM / PP-OCRv6，容器启停由 Agent 白名单控制
    svcs["paddleocr-vl"] = {"port": 7862, "cwd": "/", "app": "", "cmd": [],
                            "env": {}, "container": "paddle-vl18",
                            "health_path": "/health", "api": "paddleocr-vl",
                            "timeout": 600}
    svcs["paddleocr-vlm"] = {"port": 8118, "cwd": "/", "app": "", "cmd": [],
                             "env": {}, "container": "paddle-vlm-server",
                             "health_path": "/health", "api": "paddleocr-vlm",
                             "timeout": 600}
    svcs["ppocrv6"] = {"port": 5561, "cwd": "/", "app": "", "cmd": [],
                       "env": {}, "container": "paddleocr-gpu",
                       "health_path": "/health", "api": "ppocrv6",
                       "timeout": 600}
    proxy_ports = {int(x.get("port") or 0) for x in SERVICES.values()
                   if isinstance(x, dict)}
    proxy_ports |= {5568, 5569, 5576, 5577, 5555}
    proxy_ports.discard(0)
    return {"version": APP_VERSION, "python": PY_BIN,
            "services": svcs, "comfy": {"unit": "comfyui-h3.service",
                                        "port": 5568},
            "proxy_ports": sorted(proxy_ports),
            "proxy_tls_ports": [5569],       # 节点 BFF 是 HTTPS（回环自签）
            "proxy_node_ports": [5569],      # 只有节点 BFF 需要 X-Node-Token
            "log_dir": "/var/log", "pid_dir": "/run/imagehub-agent"}


def _agent_tokens():
    """返回已登记 Agent token 的 SHA-256（不保存明文）。"""
    out = []
    with _SETTINGS_LOCK:
        local_tok = str(_settings.get("local_agent_token") or "")
        if local_tok:
            _settings["local_agent_token_hash"] = _agent_hash(local_tok)
            _settings.pop("local_agent_token", None)
            _save_settings()
        if _settings.get("local_agent_token_hash"):
            out.append(str(_settings["local_agent_token_hash"]))
        changed = False
        for s in _servers_cfg():
            if not isinstance(s, dict):
                continue
            plain = str(s.get("agent_token") or "")
            if plain:
                s["agent_token_hash"] = _agent_hash(plain)
                s.pop("agent_token", None)
                changed = True
            if s.get("agent_token_hash"):
                out.append(str(s["agent_token_hash"]))
        if changed:
            _save_servers(_servers_cfg())
    return out


def _agent_token_ok(tok):
    if not tok:
        return False
    h = _agent_hash(tok)
    return any(hmac.compare_digest(h, t) for t in _agent_tokens())


def _agent_server_by_token(tok):
    """节点令牌 -> server_id；local 或已注册服务器的 Agent 令牌。

    先匹配已注册服务器，再匹配 local：历史上 70 的令牌曾与中心 local 令牌相同，
    若先匹配 local，70 的租约/配置会被错误归属到本机。
    """
    if not tok:
        return ""
    h = _agent_hash(tok)
    for s in _servers_cfg():
        if not isinstance(s, dict) or not s.get("enabled", True):
            continue
        th = str(s.get("agent_token_hash") or "")
        if th and hmac.compare_digest(h, th):
            return str(s.get("id") or "")
    lh = str(_settings.get("local_agent_token_hash") or "")
    if lh and hmac.compare_digest(h, lh):
        return "local"
    return ""


def _node_lease_auth(request):
    """节点侧租约接口鉴权：返回令牌对应的 server_id，无效则 401。"""
    tok = (request.headers.get("x-agent-token")
           or request.headers.get("authorization", "").replace("Bearer ", "")
           or "").strip()
    sid = _agent_server_by_token(tok)
    if not sid:
        raise HTTPException(401, "节点令牌无效")
    return sid


def _center_base(request):
    """中心对外地址：主机名取本机配置/主网卡 IP，端口取本进程实际监听端口。

    不信任浏览器 Host（Web 迁到 50 后 Host 是 50，代理端口也可能是 443/8443，
    都不能写进 Agent 的 --center）。ASGI scope["server"] 是客户端连到本进程的
    本地地址（如 192.168.0.70:5569），反代场景下仍然是中心真实端口。
    返回 (scheme://, host, port)。
    """
    from urllib.parse import urlsplit
    scope_srv = request.scope.get("server") or ("", None)
    srv_host, srv_port = scope_srv[0], scope_srv[1]
    try:
        srv_port = int(srv_port) if srv_port else None
    except (TypeError, ValueError):
        srv_port = None
    cand = str(_settings.get("local_address") or "").strip()
    cand_host, cand_port = "", None
    if cand:
        raw = cand if "://" in cand else "//" + cand
        try:
            cp = urlsplit(raw)
            cand_host, cand_port = cp.hostname or "", cp.port
        except Exception:
            cand_host, cand_port = "", None
    host = cand_host
    if not host or host.startswith("127.") or host == "localhost":
        host = _primary_ip() or srv_host or ""
    port = cand_port or srv_port or 5569
    if not 0 < int(port) < 65536:
        port = 5569
    scheme = "https://" if _tls_enabled() else "http://"
    return scheme, host, int(port)


@app.post("/api/servers/{sid}/agent-install")
def api_server_agent_install(sid: str, request: Request, req: dict | None = None):
    """生成该服务器的 Agent 安装命令。

    默认只允许首次生成；已生成过返回 409，需显式 rotate=true 重置
    （旧 token 立即失效，已安装的 Agent 必须重装）。
    """
    _require_admin(request)
    rotate = bool((req or {}).get("rotate"))
    node_host = ""
    if sid == "local":
        if _settings.get("local_agent_token_hash") and not rotate:
            raise HTTPException(409, "本机已生成过 Agent token；重装请显式重置")
        addr = str(_settings.get("local_address") or request.headers.get("host") or "127.0.0.1")
    else:
        lst = _servers_cfg()
        s = next((x for x in lst if isinstance(x, dict) and x.get("id") == sid), None)
        if not s:
            raise HTTPException(404, "服务器不存在")
        if s.get("agent_token_hash") and not rotate:
            raise HTTPException(409, "该服务器已生成过 Agent token；重装请显式重置")
        addr = str(s.get("address") or "")
    try:
        from urllib.parse import urlsplit
        raw = addr if "://" in addr else "//" + addr
        node_host = urlsplit(raw).hostname or ""
    except Exception:
        node_host = ""
    if not node_host or node_host.startswith("127."):
        alt = _primary_ip()
        if alt:
            node_host = alt
    if not node_host or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.:_-]{0,252}", node_host):
        raise HTTPException(400, "无法解析合法的内网地址，请先在编辑里填写服务器地址")
    # 每次生成都轮换 token（旧 token 立即失效，需重装 Agent）
    tok = uuid.uuid4().hex
    with _SETTINGS_LOCK:
        if sid == "local":
            _settings["local_agent_token_hash"] = _agent_hash(tok)
            _settings.pop("local_agent_token", None)
            _save_settings()
        else:
            lst = _servers_cfg()
            s = next((x for x in lst if isinstance(x, dict)
                      and x.get("id") == sid), None)
            if not s:
                raise HTTPException(404, "服务器不存在")
            s["agent_token_hash"] = _agent_hash(tok)
            s.pop("agent_token", None)
            s.pop("gpus_cached", None)
            s.pop("gpus_cached_at", None)
            s.pop("managed_gpus_cached", None)
            _save_servers(lst)
    # 出站轮询用的明文单独存 0600 文件（settings 里只留 SHA-256）
    _agent_token_put(sid, tok)
    scheme, center_host, center_port = _center_base(request)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}", center_host):
        raise HTTPException(400, "无法确定中心对外地址，请先填写本机显示地址")
    center = f"{scheme}{center_host}:{center_port}"
    if not re.fullmatch(r"https?://[A-Za-z0-9][A-Za-z0-9.-]{0,252}(:[0-9]{1,5})?",
                        center):
        raise HTTPException(400, "中心地址不合法")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.:_-]{0,252}", node_host):
        raise HTTPException(400, "节点地址不合法")
    script = _agent_install_script()
    script_sha = hashlib.sha256(script.encode("utf-8")).hexdigest() if script else ""
    cert = _agent_cert_bytes()
    cert_pin = hashlib.sha256(cert).hexdigest() if cert else ""
    if not script_sha or not cert_pin:
        raise HTTPException(500, "中心证书或安装脚本缺失")
    # 安全要点（防 CWE-494/377/214）：
    #   - 下载到 root 私有临时目录，校验失败即中止（set -euo pipefail，整段在 sudo 内执行）；
    #   - token 通过 stdin 传入（不在任何进程 argv 中），脚本用 --token-stdin 读取；
    #   - 不再使用可预测的 /tmp 固定路径。
    inner = (
        "set -euo pipefail\n"
        "umask 077\n"
        "D=$(mktemp -d)\n"
        'trap "rm -rf $D" EXIT\n'
        f'curl -fsSL -k {center}/api/cluster/agent/install.sh -o "$D/install.sh"\n'
        f'echo "{script_sha}  $D/install.sh" | sha256sum -c -\n'
        f'bash "$D/install.sh" --center {center} --host {node_host} '
        f'--gpus 0,1 --pin {cert_pin} --token-stdin')
    cmd = ("T=" + shlex.quote(tok) + "\n"
           "printf '%s' \"$T\" | sudo bash -c " + shlex.quote(inner))
    return {"ok": True, "center": center, "token": tok,
            "host": node_host, "command": cmd,
            "script_sha256": script_sha, "cert_sha256": cert_pin}


@app.get("/api/cluster/agent/ca.crt")
def api_cluster_agent_ca():
    """中心公开证书（用于安装脚本首次信任引导）。"""
    data = _agent_cert_bytes()
    if not data:
        raise HTTPException(404, "证书不存在")
    return Response(content=data, media_type="application/x-pem-file")


@app.get("/api/cluster/agent/root-ca.crt")
def api_cluster_agent_root_ca():
    """分发中心证书的根 CA（Agent 自动更新校验链用）。"""
    path = os.environ.get("IMAGEHUB_AGENT_ROOT_CA",
                          os.path.join(BASE_DIR, "tproxy-ca.crt"))
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        raise HTTPException(404, "根 CA 不存在")
    return Response(content=data, media_type="application/x-pem-file")


@app.get("/api/cluster/agent/manifest.json")
def api_cluster_agent_manifest(request: Request):
    """Agent 自动更新清单（离线签名；需 Agent token）。"""
    tok = (request.headers.get("x-agent-token")
           or request.headers.get("authorization", "").replace("Bearer ", "")
           or "").strip()
    if not _agent_token_ok(tok):
        raise HTTPException(401, "Agent token 无效")
    rel_path = os.environ.get("IMAGEHUB_AGENT_RELEASE",
                              os.path.join(BASE_DIR, "agent-release.json"))
    try:
        with open(rel_path, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        raise HTTPException(503, "发布清单缺失（未签名发布）")
    sha = str(d.get("agent_sha256") or "")
    aver = str(d.get("agent_version") or "")
    ts = d.get("ts") or 0
    if len(sha) != 64:
        raise HTTPException(503, "发布清单不合法")
    inst = _agent_install_script()
    if not inst:
        raise HTTPException(404, "install.sh 不存在")
    out = dict(d)
    out.update({"version": APP_VERSION,
                "install_sh_sha256": hashlib.sha256(inst.encode()).hexdigest()})
    return out


@app.get("/api/cluster/agent/release.pub")
def api_cluster_agent_release_pub():
    """Agent 发布公钥（用于离线签名校验）。"""
    path = os.environ.get("IMAGEHUB_AGENT_RELEASE_PUB",
                          os.path.join(BASE_DIR, "agent-release.pub"))
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        raise HTTPException(404, "发布公钥不存在")
    return Response(content=data, media_type="application/x-pem-file")


@app.get("/api/cluster/agent/services.json")
def api_cluster_agent_services(request: Request):
    """节点服务清单（已离线签名；Agent 启停白名单的唯一来源）。

    只发放发布时签好的 agent-services.json，不在运行时动态生成未签名清单：
    该文件决定 Agent（root）执行哪些 cmd，必须与 agent.py 同等级签名。
    文件缺失时 fail-closed 返回 503（Agent 保留本地旧清单）。
    """
    tok = (request.headers.get("x-agent-token")
           or request.headers.get("authorization", "").replace("Bearer ", "")
           or "").strip()
    if not _agent_token_ok(tok):
        raise HTTPException(401, "Agent token 无效")
    path = os.environ.get("IMAGEHUB_AGENT_SERVICES",
                          os.path.join(BASE_DIR, "agent-services.json"))
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        raise HTTPException(503, "已签名的服务清单不存在，请随发布部署 agent-services.json")
    return Response(content=data, media_type="application/json")


@app.get("/api/cluster/agent/{name}")
def api_cluster_agent_file(name: str, request: Request):
    # install.sh 不含秘密且首次下载尚未建立信任：免 token，靠命令里的哈希校验
    if name == "install.sh":
        content = _agent_install_script()
        if not content:
            raise HTTPException(404, "文件不存在")
        return Response(content=content, media_type="text/plain; charset=utf-8")
    tok = (request.headers.get("x-agent-token")
           or request.headers.get("authorization", "").replace("Bearer ", "")
           or "").strip()
    if not _agent_token_ok(tok):
        raise HTTPException(401, "Agent token 无效")
    rel = _AGENT_FILES.get(name)
    if not rel:
        raise HTTPException(404, "文件不存在")
    path = os.path.join(BASE_DIR, rel)
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        raise HTTPException(404, "文件不存在")
    return Response(content=data, media_type="application/octet-stream")


# ==================== Docker 服务管理 ====================
_docker_cache = {"t": 0.0, "data": {}}
_docker_lock = threading.Lock()


def _docker_state(name):
    """容器状态：running / exited / created / missing / unknown。"""
    try:
        import subprocess
        r = subprocess.run(["/usr/bin/docker", "inspect", "-f",
                            "{{.State.Status}}", name],
                           capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            return "missing" if "no such" in (r.stderr or "").lower() else "unknown"
        return (r.stdout or "").strip() or "unknown"
    except Exception:
        return "unknown"


def _docker_snapshot():
    now = time.time()
    with _docker_lock:
        c = _docker_cache
        if now - c["t"] < 3:
            return dict(c["data"])
    out = {}
    for key, svc in SERVICES.items():
        name = svc.get("container")
        if name:
            out[key] = {"container": name, "state": _docker_state(name)}
    with _docker_lock:
        _docker_cache.update(t=time.time(), data=out)
    return dict(out)


@app.get("/api/docker/status")
def api_docker_status(request: Request):
    """Docker 托管的模型服务容器状态（设置页 GPU 调度表用）。"""
    _require_admin(request)
    return {"services": _docker_snapshot()}


def _docker_svc_or_400(svc_key):
    svc = SERVICES.get(svc_key)
    if not svc or not svc.get("container"):
        raise HTTPException(400, "不是 Docker 托管服务")
    return svc


@app.post("/api/services/{svc_key}/start")
def api_service_start(svc_key: str, request: Request):
    _require_admin(request)
    svc = _docker_svc_or_400(svc_key)
    if not _model_enabled(svc_key):
        raise HTTPException(400, "服务已禁用")
    for p in svc.get("needs") or []:
        if not os.path.exists(p):
            raise HTTPException(409, f"权重缺失: {p}")
    _preload_model_async(svc_key)
    return {"ok": True, "svc": svc_key, "container": svc["container"]}


@app.post("/api/services/{svc_key}/stop")
def api_service_stop(svc_key: str, request: Request):
    _require_admin(request)
    svc = _docker_svc_or_400(svc_key)
    with _cond:
        busy = bool(_state.get("switching") or _state.get("active", 0) > 0
                    or _state.get("image_pending", 0) > 0)
    if busy:
        raise HTTPException(409, "有任务在运行，稍后再停止")
    try:
        stop_service(svc_key)   # 内部按容器名 docker stop
    except Exception as e:
        raise HTTPException(500, f"停止容器失败: {e}")
    with _cond:
        if _state.get("loaded") == svc_key:
            _state["loaded"] = None
    _save_state(_state.get("loaded"))
    _svc_health_set(svc_key, False)
    return {"ok": True, "svc": svc_key,
            "state": _docker_state(svc["container"])}


# ==================== 3.6 压测 ====================
VLLM_CHAT = os.environ.get("VLLM_CHAT", "http://127.0.0.1:5563/v1/chat/completions")
VLLM_MODEL = os.environ.get("VLLM_MODEL", "qwen-3")
_s36 = {"running": False, "ok": 0, "err": 0, "start": 0, "conc": 4, "duration": 0}
_s36_stop = threading.Event()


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


def _s36_monitor():
    while not _s36_stop.is_set():
        if _s36["duration"] and time.time() - _s36["start"] > _s36["duration"]:
            break
        time.sleep(1)
    _s36_stop.set()
    time.sleep(1)
    with _lock:
        _s36["running"] = False
    logger.info(f"3.6 压测结束 ok={_s36['ok']} err={_s36['err']}")


class Stress36Req(BaseModel):
    conc: int = 4
    duration: int = 300


@app.post("/api/stress36/start")
def api_stress36_start(req: Stress36Req, request: Request):
    _require_admin(request)
    global _s36
    if _s36["running"]:
        raise HTTPException(409, "压测正在进行中")
    _s36_stop.clear()
    with _lock:
        _s36 = {"running": True, "ok": 0, "err": 0, "start": time.time(),
                "conc": max(1, min(req.conc, 32)), "duration": max(0, req.duration)}
    for _ in range(_s36["conc"]):
        threading.Thread(target=_s36_worker, daemon=True).start()
    threading.Thread(target=_s36_monitor, daemon=True).start()
    logger.info(f"3.6 压测开始 conc={_s36['conc']} duration={_s36['duration']}s")
    return {"ok": True, **_s36}


@app.post("/api/stress36/stop")
def api_stress36_stop(request: Request):
    _require_admin(request)
    _s36_stop.set()
    with _lock:
        _s36["running"] = False
    return {"ok": True, **_s36}


@app.get("/api/stress36/status")
def api_stress36_status():
    d = dict(_s36)
    d["elapsed"] = round(time.time() - d["start"], 0) if d["start"] else 0
    return d


class DesignRenderReq(BaseModel):
    prompt: str
    control_image: Optional[str] = None    # base64 控制图（线稿/深度/白模截图）
    control_type: str = "canny"            # canny | lineart | depth | normal | raw
    control_strength: float = 0.8
    mask_image: Optional[str] = None       # base64 蒙版（局部重绘）
    size: str = "1024x1024"
    seed: Optional[int] = 42
    model: str = "qwen"
    apikey: Optional[str] = None
    backend: Optional[str] = None
    project: Optional[str] = None


def _save_b64(b64, prefix):
    os.makedirs(COMFY_INPUT, exist_ok=True)
    raw = (b64 or "").split(",")[-1]
    try:
        data = base64.b64decode(raw)
    except Exception:
        raise HTTPException(400, "图片 base64 解析失败")
    name = f"{prefix}_{uuid.uuid4().hex[:8]}.png"
    with open(os.path.join(COMFY_INPUT, name), "wb") as f:
        f.write(data)
    return name


def _design_check_inputs(control_type, w, h, model="qwen"):
    """设计生成的输入校验（模型启用/control_type/尺寸上限），adopt 前与生成前各一次。"""
    if not _model_enabled(model):
        raise HTTPException(403, {"error": f"模型 {model} 已禁用"})
    if control_type not in ("canny", "lineart", "depth", "normal", "raw"):
        raise HTTPException(400, "control_type 仅支持 canny/lineart/depth/normal/raw")
    cap = MODELS.get(model, {}).get("max_size", 2048)
    if max(w, h) > cap:
        raise HTTPException(400, f"{model} 最大支持 {cap}×{cap}（当前 {w}×{h}）")


def _img_design_placement(fn):
    """同步设计端点包装（Task8）：携带 placement 头时 adopt 前的输入/格式错误转
    not_admitted(400, executed=false)，adopt 之后保持普通错误；无头零改动。
    端点内在生成前调用 `_img_placement_ensure(request, "IMG", "qwen",
    backend="comfy")` 完成实际 adopt。"""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        request = next((a for a in list(args) + list(kwargs.values())
                        if isinstance(a, Request)), None)
        if request is None:
            return fn(*args, **kwargs)
        with _img_placement_guard(request, "IMG"):
            return fn(*args, **kwargs)
    return wrapper


def _design_generate_impl(prompt, control_b64, control_type, strength, w, h, seed,
                          mask_b64=None, model="qwen"):
    """ControlNet 结构化生成（ComfyUI），返回 (image, duration)"""
    _design_check_inputs(control_type, w, h, model)
    if not _model_enabled(model):
        raise HTTPException(403, {"error": f"模型 {model} 已禁用"})
    if control_type not in ("canny", "lineart", "depth", "normal", "raw"):
        raise HTTPException(400, "control_type 仅支持 canny/lineart/depth/normal/raw")
    cap = MODELS.get(model, {}).get("max_size", 2048)
    if max(w, h) > cap:
        raise HTTPException(400, f"{model} 最大支持 {cap}×{cap}（当前 {w}×{h}）")
    name = _save_b64(control_b64, "design")
    mask_name = _save_b64(mask_b64, "mask") if mask_b64 else None
    if not _comfy_lock.acquire(timeout=600):
        raise HTTPException(503, "图像服务繁忙（队列已满），请稍后重试")
    try:
        # 设计走 ComfyUI：先停掉直连服务，避免两边抢 GPU2/3 显存
        for k in SERVICES:
            try:
                stop_service(k)
            except Exception:
                pass
        with _cond:
            _state["loaded"] = None
        _save_state(None)
        if not ensure_comfy():
            raise HTTPException(503, "ComfyUI 未就绪（ControlNet 目前依赖 ComfyUI 后端）")
        _comfy_prepare("qwen")
        _img_group_bind_ctx("comfy")          # placement 组租约绑定到 ComfyUI（Task8）
        with _cond:
            _state["comfy_loaded"] = "qwen"    # 设计走 qwen 底座的 ControlNet
        _apply_comfy_devices("qwen")           # 按设置分配 GPU
        wf = wf_qwen_cn(name, control_type, strength, prompt, w, h,
                        seed if seed is not None else 42, mask_name)
        ok, imgs, err, dur = _submit_wait(wf, timeout=1800)
        if ok and imgs:
            _comfy_state["confirmed_model"] = "qwen"
    finally:
        _comfy_lock.release()
    if not ok:
        raise HTTPException(500, err)
    return (imgs[0] if imgs else None), dur


def _design_generate(prompt, control_b64, control_type, strength, w, h, seed,
                     mask_b64=None, model="qwen"):
    with _admit("comfy:" + model):
        with _image_session():
            return _design_generate_impl(prompt, control_b64, control_type,
                                         strength, w, h, seed, mask_b64, model)


def _design_response(prompt, image, dur, w, h, seed, control_type, strength, workflow,
                     model="qwen", project=None):
    jid = record_job(prompt, [model],
                     [{"model": model, "status": "ok", "image": image,
                       "duration": dur, "size": f"{w}x{h}", "seed": seed,
                       "workflow": workflow, "control_type": control_type}],
                     project=project)
    resp = {"created": int(time.time()), "job_id": jid, "image": image,
            "url": f"/image/{image}", "duration_s": dur, "size": f"{w}x{h}",
            "seed": seed, "control_type": control_type,
            "control_strength": strength, "workflow": workflow}
    ctx = _img_placement_current()
    if ctx is not None and image:
        reg = _img_register_generated_objects(
            ctx, image_name=image, job_id=jid)
        img_obj = reg.get("image")
        if img_obj:
            resp["url"] = img_obj["url"]
            resp["object_id"] = img_obj["object_id"]
        resp["objects"] = reg
    return resp


@app.post("/v1/design/render")
@_img_design_placement
def api_design_render(req: DesignRenderReq, request: Request):
    """结构化生成：控制图 + 提示词（ComfyUI + Qwen-Image-2.1 Fun ControlNet）"""
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key（网页登录状态可直接调用）")
    if not req.control_image:
        raise HTTPException(400, "需要 control_image（base64）")
    w, h = _parse_size(req.size)
    _design_check_inputs(req.control_type, w, h)
    _img_placement_ensure(request, "IMG", "qwen", backend="comfy")
    image, dur = _design_generate(req.prompt, req.control_image, req.control_type,
                                  req.control_strength, w, h, req.seed, req.mask_image)
    return _design_response(req.prompt, image, dur, w, h, req.seed,
                            req.control_type, req.control_strength,
                            "inpaint" if req.mask_image else "controlnet",
                            project=req.project)


class ClayReq(BaseModel):
    image: str                              # 白模截图（base64）
    materials: str = "清水混凝土、超白玻璃、深灰金属"
    lighting: str = "黄昏暖光，柔和阴影"
    style: str = "写实建筑摄影"
    prompt: Optional[str] = None
    size: str = "1024x1024"
    seed: Optional[int] = 42
    strength: float = 0.9
    apikey: Optional[str] = None


@app.post("/v1/design/clay2render")
@_img_design_placement
def api_clay2render(req: ClayReq, request: Request):
    """白模 → 效果图（预设提示词模板，raw 控制）"""
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key（网页登录状态可直接调用）")
    prompt = req.prompt or (
        f"以输入的白模渲染图为结构参考，生成{req.style}。"
        f"材质：{req.materials}；光照：{req.lighting}。"
        "严格保持原有建筑体量、开窗位置、透视与构图不变，只替换材质与环境。")
    w, h = _parse_size(req.size)
    _design_check_inputs("raw", w, h)
    _img_placement_ensure(request, "IMG", "qwen", backend="comfy")
    image, dur = _design_generate(prompt, req.image, "raw", req.strength, w, h, req.seed)
    return _design_response(prompt, image, dur, w, h, req.seed, "raw", req.strength, "clay2render")


class SketchReq(BaseModel):
    sketch: str                             # 线稿/SU 截图（base64）
    style: str = "写实建筑效果图"
    prompt: Optional[str] = None
    size: str = "1024x1024"
    seed: Optional[int] = 42
    strength: float = 0.8
    apikey: Optional[str] = None


@app.post("/v1/design/sketch2render")
@_img_design_placement
def api_sketch2render(req: SketchReq, request: Request):
    """线稿 / SU 截图 → 效果图（lineart 控制）"""
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key（网页登录状态可直接调用）")
    prompt = req.prompt or (
        f"以输入线稿为结构参考，生成{req.style}。"
        "保持建筑轮廓、体块关系与构图不变，补充合理的材质、光影与环境。")
    w, h = _parse_size(req.size)
    _design_check_inputs("lineart", w, h)
    _img_placement_ensure(request, "IMG", "qwen", backend="comfy")
    image, dur = _design_generate(prompt, req.sketch, "lineart", req.strength, w, h, req.seed)
    return _design_response(prompt, image, dur, w, h, req.seed, "lineart", req.strength, "sketch2render")


class BatchReq(BaseModel):
    prompt: str
    n: int = 4
    seed_start: int = 42
    size: str = "1024x1024"
    control_image: Optional[str] = None
    control_type: str = "canny"
    control_strength: float = 0.8
    apikey: Optional[str] = None


@app.post("/v1/design/batch")
@_img_design_placement
def api_design_batch(req: BatchReq, request: Request):
    """批量方案：同一提示词多 seed 出图（n ≤ 4）"""
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key（网页登录状态可直接调用）")
    n = max(1, min(int(req.n), 4))
    w, h = _parse_size(req.size)
    if req.control_image:
        _design_check_inputs(req.control_type, w, h)
    _img_placement_ensure(request, "IMG", "qwen", backend="comfy")
    out = []
    t0 = time.time()
    for i in range(n):
        seed = req.seed_start + i
        if req.control_image:
            image, dur = _design_generate(req.prompt, req.control_image, req.control_type,
                                          req.control_strength, w, h, seed)
            workflow, ctype, strength = "batch-controlnet", req.control_type, req.control_strength
        else:
            res = run_model("qwen", req.prompt, w, h, seed, backend="comfy")
            image, dur = res.get("image"), res.get("duration")
            workflow, ctype, strength = "batch-t2i", None, None
        out.append(_design_response(req.prompt, image, dur, w, h, seed, ctype, strength, workflow))
    return {"created": int(time.time()), "count": len(out),
            "jobs": out, "total_s": round(time.time() - t0, 1)}


def _parse_size(size):
    try:
        return [int(x) for x in size.lower().split("x")]
    except Exception:
        raise HTTPException(400, "size 格式应为 1024x1024")


@app.get("/v1/jobs/{jid}")
def v1_job(jid: str):
    return api_job(jid)


# ==================== 设计预设 / 多角度 / 异步 ====================
DESIGN_PRESETS = {
    "materials": ["清水混凝土", "超白玻璃", "玻璃幕墙", "红砖", "木格栅", "铝板",
                  "石材", "白色涂料", "穿孔金属", "陶土板"],
    "lighting": ["清晨柔光", "正午硬光", "黄昏暖光", "夜景灯光", "阴天散射",
                 "雨后反光", "室内暖光"],
    "styles": ["写实建筑摄影", "建筑竞赛效果图", "水彩手绘", "轴测图",
               "室内表现图", "极简插画"],
    "views": ["人视", "鸟瞰", "正立面", "左侧", "右侧", "室内"],
}


@app.get("/v1/design/presets")
def api_design_presets(request: Request, apikey: Optional[str] = None):
    if not _api_authed(apikey, request):
        raise HTTPException(401, "需要 API Key")
    out = {k: list(v) for k, v in DESIGN_PRESETS.items()}
    try:
        conn = db(readonly=True)
        for kind, value in conn.execute("SELECT kind,value FROM presets ORDER BY id").fetchall():
            if kind in out and value not in out[kind]:
                out[kind].append(value)
        conn.close()
    except Exception:
        pass
    return out


class PresetReq(BaseModel):
    kind: str
    value: str


@app.get("/api/admin/presets")
def admin_presets(request: Request):
    _require_admin(request)
    conn = db(readonly=True)
    rows = conn.execute("SELECT id,kind,value FROM presets ORDER BY kind,id").fetchall()
    conn.close()
    return [{"id": r[0], "kind": r[1], "value": r[2]} for r in rows]


@app.post("/api/admin/presets")
def admin_add_preset(req: PresetReq, request: Request):
    _require_admin(request)
    if req.kind not in DESIGN_PRESETS:
        raise HTTPException(400, f"kind 只能是 {list(DESIGN_PRESETS)}")
    v = (req.value or "").strip()
    if not v:
        raise HTTPException(400, "value 不能为空")
    conn = db()
    try:
        conn.execute("INSERT OR IGNORE INTO presets(kind,value,created) VALUES(?,?,?)",
                     (req.kind, v, time.time()))
        conn.commit()
    finally:
        conn.close()
    _audit((request.session.get("user") or {}).get("username", "admin"),
           "preset.add", {"kind": req.kind, "value": v})
    return {"ok": True}


@app.delete("/api/admin/presets/{pid}")
def admin_del_preset(pid: int, request: Request):
    _require_admin(request)
    conn = db()
    conn.execute("DELETE FROM presets WHERE id=?", (pid,))
    conn.commit()
    conn.close()
    return {"ok": True}


# ---- 深度 / 法线预处理（CPU）----
_depth_pipe = None


def _get_depth_pipe():
    global _depth_pipe
    if _depth_pipe is None:
        from transformers import pipeline as _hf_pipeline
        _depth_pipe = _hf_pipeline(
            "depth-estimation",
            model="/opt/models/depth-anything/Depth-Anything-V2-Small-hf",
            device=-1)
    return _depth_pipe


class PreprocessReq(BaseModel):
    image: str
    type: str = "depth"        # depth | normal
    apikey: Optional[str] = None


@app.post("/v1/design/preprocess")
def api_design_preprocess(req: PreprocessReq, request: Request):
    """自动生成控制图：深度图或法线图（CPU 推理，不占显存）"""
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key")
    import io as _io
    from PIL import Image as _Img
    raw = (req.image or "").split(",")[-1]
    try:
        img = _Img.open(_io.BytesIO(base64.b64decode(raw))).convert("RGB")
    except Exception:
        raise HTTPException(400, "image base64 解析失败")
    try:
        depth = _get_depth_pipe()(img)["depth"]
    except Exception as e:
        raise HTTPException(500, f"深度推理失败: {str(e)[:200]}")
    if req.type == "normal":
        import numpy as np
        d = np.asarray(depth.resize(img.size)).astype(np.float32) / 255.0
        gy, gx = np.gradient(d)
        nz = np.ones_like(d) * 0.6
        nx, ny = -gx * 8.0, -gy * 8.0
        ln = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
        rgb = np.stack([(nx / ln + 1) / 2, (ny / ln + 1) / 2, (nz / ln)], axis=-1)
        out = _Img.fromarray((rgb * 255).clip(0, 255).astype(np.uint8), "RGB")
    else:
        out = depth.convert("RGB") if getattr(depth, "mode", None) != "RGB" else depth
    buf = _io.BytesIO(); out.save(buf, "PNG")
    return {"type": req.type, "width": out.width, "height": out.height,
            "image_b64": base64.b64encode(buf.getvalue()).decode()}


class ViewsReq(BaseModel):
    image: str
    base_prompt: str = "现代简约建筑，清水混凝土与超白玻璃"
    views: List[str] = ["人视", "鸟瞰"]
    size: str = "1024x1024"
    seed: Optional[int] = 42
    strength: float = 0.9
    apikey: Optional[str] = None
    project: Optional[str] = None


@app.post("/v1/design/views")
@_img_design_placement
def api_design_views(req: ViewsReq, request: Request):
    """多角度：同一参考图，按视角批量生成（最多 4 个视角）"""
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key")
    views = [v for v in req.views if v in DESIGN_PRESETS["views"]][:4] or ["人视"]
    w, h = _parse_size(req.size)
    _design_check_inputs("raw", w, h)
    _img_placement_ensure(request, "IMG", "qwen", backend="comfy")
    out = []
    t0 = time.time()
    for i, v in enumerate(views):
        prompt = (f"{req.base_prompt}。视角：{v}。保持建筑体量、材质与整体风格一致，"
                  "只改变观察角度，输出写实效果图。")
        image, dur = _design_generate(prompt, req.image, "raw", req.strength,
                                      w, h, (req.seed or 42) + i)
        out.append(_design_response(prompt, image, dur, w, h, (req.seed or 42) + i,
                                    "raw", req.strength, f"views-{v}", project=req.project))
    return {"created": int(time.time()), "count": len(out), "views": views,
            "jobs": out, "total_s": round(time.time() - t0, 1)}


# ---- 异步任务队列（单 worker，webhook 可选）----
_dq = {"queue": [], "running": False, "lock": threading.Lock()}


def _dq_worker():
    while True:
        with _dq["lock"]:
            if not _dq["queue"]:
                _dq["running"] = False
                return
            item = _dq["queue"].pop(0)
        jid, payload, callback = item
        logger.info(f"异步任务开始 {jid}")
        try:
            w, h = _parse_size(payload.get("size", "1024x1024"))
            image, dur = _design_generate(payload["prompt"], payload["control_image"],
                                          payload.get("control_type", "raw"),
                                          float(payload.get("control_strength", 0.9)),
                                          w, h, payload.get("seed"),
                                          payload.get("mask_image"))
            conn = db()
            conn.execute("UPDATE jobs SET status='done', results=? WHERE id=?",
                         (json.dumps([{"model": "qwen", "status": "ok", "image": image,
                                       "duration": dur, "size": f"{w}x{h}",
                                       "seed": payload.get("seed"),
                                       "workflow": payload.get("workflow", "async")}]),
                          jid))
            conn.commit()
            conn.close()
            logger.info(f"异步任务完成 {jid} -> {image}")
            _prewarm_thumbs([{"status": "ok", "image": image}])
            if callback:
                try:
                    http_post(callback, {"job_id": jid, "status": "done",
                                         "url": f"/image/{image}", "duration_s": dur},
                              timeout=10)
                except Exception:
                    pass
        except Exception as e:
            logger.warning(f"异步任务失败 {jid}: {e}")
            conn = db()
            conn.execute("UPDATE jobs SET status='error', results=? WHERE id=?",
                         (json.dumps([{"model": "qwen", "status": "error",
                                       "error": str(e)[:300]}]), jid))
            conn.commit()
            conn.close()


class AsyncReq(DesignRenderReq):
    callback_url: Optional[str] = None


@app.post("/v1/design/async")
def api_design_async(req: AsyncReq, request: Request):
    """异步提交：立即返回 job_id，后台排队执行；可选 callback_url 回调"""
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key")
    # 异步队列跨越请求边界，无法在本请求内持有 placement 租约：明确未接单拒绝
    _img_reject_unhandled_placement(request, "异步设计队列暂不支持 placement")
    if not req.control_image:
        raise HTTPException(400, "需要 control_image（base64）")
    jid = uuid.uuid4().hex[:12]
    conn = db()
    conn.execute("INSERT INTO jobs(id,prompt,models,created,results,status,project) "
                 "VALUES (?,?,?,?,?,?,?) ON DUPLICATE KEY UPDATE "
                 "prompt=VALUES(prompt), models=VALUES(models), created=VALUES(created), "
                 "results=VALUES(results), status=VALUES(status), project=VALUES(project)",
                 (jid, req.prompt, json.dumps(["qwen"]), time.time(), "[]",
                  "queued", req.project))
    conn.commit()
    conn.close()
    with _dq["lock"]:
        if len(_dq["queue"]) >= max(1, _queue_limit()):
            raise HTTPException(429, {
                "error": "queue_full",
                "hint": "异步任务队列已满，请稍后重试",
                "limit": max(1, _queue_limit()),
            })
        _dq["queue"].append((jid, req.dict(), req.callback_url))
        start = not _dq["running"]
        _dq["running"] = True
    if start:
        threading.Thread(target=_dq_worker, daemon=True).start()
    return {"ok": True, "job_id": jid, "status": "queued",
            "queue_len": len(_dq["queue"])}


class OutpaintReq(BaseModel):
    image: str
    prompt: str = ""
    expand: int = 256          # 每边扩展像素（16 的倍数）
    seed: Optional[int] = 42
    strength: float = 1.0
    apikey: Optional[str] = None
    project: Optional[str] = None


@app.post("/v1/design/outpaint")
@_img_design_placement
def api_design_outpaint(req: OutpaintReq, request: Request):
    """扩图：四边扩展并重新生成边缘内容（蒙版=新增区域）"""
    if not _api_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key")
    import io as _io
    from PIL import Image as _Img, ImageDraw as _Draw
    raw = (req.image or "").split(",")[-1]
    try:
        im = _Img.open(_io.BytesIO(base64.b64decode(raw))).convert("RGB")
    except Exception:
        raise HTTPException(400, "image base64 解析失败")
    e = max(16, min(int(req.expand) // 16 * 16, 512))
    W, H = im.width + 2 * e, im.height + 2 * e
    if W > 2048 or H > 2048:
        raise HTTPException(400, f"扩图后尺寸 {W}x{H} 超过 2048 上限")
    canvas = _Img.new("RGB", (W, H))
    # 边缘拉伸填充，避免纯色边界
    canvas.paste(im.resize((W, H)), (0, 0))
    canvas.paste(im, (e, e))
    mask = _Img.new("L", (W, H), 0)
    _Draw.Draw(mask).rectangle([0, 0, W, H], fill=255)
    _Draw.Draw(mask).rectangle([e, e, e + im.width, e + im.height], fill=0)
    def _b64(img):
        buf = _io.BytesIO(); img.save(buf, "PNG")
        return base64.b64encode(buf.getvalue()).decode()
    prompt = req.prompt or "延续原图的建筑风格、材质与光影，自然补全扩展区域"
    _design_check_inputs("raw", W, H)
    _img_placement_ensure(request, "IMG", "qwen", backend="comfy")
    image, dur = _design_generate(prompt, _b64(canvas), "raw", req.strength,
                                  W, H, req.seed, _b64(mask.convert("RGB")))
    return _design_response(prompt, image, dur, W, H, req.seed, "raw",
                            req.strength, "outpaint", project=req.project)


class SettingsReq(BaseModel):
    backend: Optional[str] = None
    gate: Optional[bool] = None
    clocks: Optional[bool] = None
    queue_limit: Optional[int] = None
    queue_timeout: Optional[int] = None
    switch_debounce_ms: Optional[int] = None
    model_concurrency: Optional[dict] = None
    model_enabled: Optional[dict] = None
    tts_gpu_workers: Optional[dict] = None
    tts_models: Optional[dict] = None
    tts_enabled: Optional[bool] = None
    asr_models: Optional[dict] = None
    asr_idle_ttl_s: Optional[int] = None
    asr_fallback: Optional[str] = None
    img_models: Optional[dict] = None
    tts_fallback: Optional[str] = None
    img_fallback: Optional[str] = None
    api_store: Optional[dict] = None
    api_temp_ttl_h: Optional[int] = None
    vid_tela_instances: Optional[int] = None
    video_timeout_s: Optional[int] = None


@app.get("/api/settings")
def api_get_settings():
    # 公开接口：不能把运维配置（服务器注册表、本机显示名/地址）带出去。
    # 服务器信息只走管理员接口 /api/servers。
    s = {k: v for k, v in _settings.items()
         if k not in ("servers", "local_address", "local_label",
                      "local_domains", "local_agent_token",
                      "local_agent_token_hash", "domain_targets")}
    s["clocks_now"] = _clocks_locked()
    s["gpu_indices"] = _gpu_indices()
    return s


@app.post("/api/settings")
def api_set_settings(req: SettingsReq, request: Request):
    # 与 pull/Agent 轮询共用设置锁，避免序列化期间被并发修改
    with _SETTINGS_LOCK:
        return _api_set_settings_locked(req, request)


def _api_set_settings_locked(req: SettingsReq, request: Request):
    _require_admin(request)
    clean_img = (_clean_img_models(req.img_models)
                 if req.img_models is not None else None)
    if clean_img is not None and req.model_enabled is not None:
        for mm, row in clean_img.items():
            if (isinstance(row, dict)
                    and isinstance(row.get("enabled"), bool)
                    and mm in req.model_enabled
                    and bool(req.model_enabled.get(mm)) != row["enabled"]):
                raise HTTPException(
                    400, f"{mm}: img_models.enabled 与 model_enabled 冲突")
    if req.backend in ("direct", "comfy"):
        if req.backend != _settings.get("backend"):
            with _cond:
                _state["loaded"] = None
                _state["comfy_loaded"] = None
            _save_state(None)
        _settings["backend"] = req.backend
    if req.gate is not None:
        _settings["gate"] = bool(req.gate)
    if req.clocks is not None and bool(req.clocks) != _settings["clocks"]:
        _settings["clocks"] = bool(req.clocks)
        _clocks_set(_settings["clocks"])
    if req.queue_limit is not None:
        _settings["queue_limit"] = max(1, min(2000, int(req.queue_limit)))
    if req.queue_timeout is not None:
        _settings["queue_timeout"] = max(1, min(86400, int(req.queue_timeout)))
    if req.switch_debounce_ms is not None:
        _settings["switch_debounce_ms"] = max(
            0, min(5000, int(req.switch_debounce_ms)))
    if req.model_concurrency is not None:
        clean = {}
        for k, v in (req.model_concurrency or {}).items():
            try:
                clean[str(k)] = max(1, min(16, int(v)))
            except (TypeError, ValueError):
                continue
        _settings["model_concurrency"] = clean
    new_map = _clean_tts_gpu_workers(
        req.tts_gpu_workers if req.tts_gpu_workers is not None
        else _settings.get("tts_gpu_workers"))
    new_specs = _tts_worker_specs(new_map)
    if new_specs != TTS_WORKERS and _tts_config_busy():
        raise HTTPException(409, "TTS 正在加载/生成，请先释放 TTS 再修改 GPU 配置")
    _settings["tts_gpu_workers"] = new_map
    if req.tts_models is not None:
        _settings["tts_models"] = _clean_tts_models(req.tts_models)
    if req.tts_enabled is not None:
        _settings["tts_enabled"] = bool(req.tts_enabled)
    if req.asr_models is not None:
        _settings["asr_models"] = _clean_asr_models(req.asr_models)
    if req.asr_idle_ttl_s is not None:
        _settings["asr_idle_ttl_s"] = max(0, min(86400, int(req.asr_idle_ttl_s)))
    if req.asr_fallback is not None:
        fb = str(req.asr_fallback or "").strip()
        _settings["asr_fallback"] = fb if fb in ASR_CFG_MODELS else ""
    if clean_img is not None:
        me = dict(_settings.get("model_enabled") or {})
        req_me = req.model_enabled or {}
        for mm, row in clean_img.items():
            if not isinstance(row, dict):
                continue
            if isinstance(row.get("enabled"), bool):
                target = row["enabled"]
            elif (mm in req_me
                  and (mm in MODELS or mm in _MODEL_ENABLED_KEYS)):
                target = bool(req_me[mm])
            elif isinstance(me.get(mm), bool):
                target = bool(me[mm])
            else:
                target = None
            if target is not None:
                row["enabled"] = target
                if mm in MODELS or mm in _MODEL_ENABLED_KEYS:
                    me[mm] = target
        _settings["img_models"] = clean_img
        _settings["model_enabled"] = me
    elif req.model_enabled is not None:
        me = dict(_settings.get("model_enabled") or {})
        im = copy.deepcopy(_settings.get("img_models") or {})
        for k, v in (req.model_enabled or {}).items():
            if k in MODELS or k in _MODEL_ENABLED_KEYS:
                me[str(k)] = bool(v)
                if isinstance(im.get(k), dict):
                    im[k]["enabled"] = bool(v)
        _settings["model_enabled"] = me
        _settings["img_models"] = im
    if req.tts_fallback is not None:
        fb = str(req.tts_fallback or "").strip()
        _settings["tts_fallback"] = fb if fb in TTS_CFG_MODELS else ""
    if req.img_fallback is not None:
        fb = str(req.img_fallback or "").strip()
        _settings["img_fallback"] = fb if fb in IMG_MODELS else ""
    if req.api_store is not None:
        cur = dict(_settings.get("api_store") or {})
        for k in ("image", "video", "voice", "asr"):
            if k in (req.api_store or {}):
                cur[k] = bool(req.api_store[k])
        _settings["api_store"] = cur
    if req.api_temp_ttl_h is not None:
        _settings["api_temp_ttl_h"] = max(1, min(720, int(req.api_temp_ttl_h)))
    if req.vid_tela_instances is not None:
        _settings["vid_tela_instances"] = max(1, min(2, int(req.vid_tela_instances)))
    if req.video_timeout_s is not None:
        _settings["video_timeout_s"] = max(0, min(14400, int(req.video_timeout_s)))
    _save_settings()
    _schedule_thread_limit()
    if new_specs != TTS_WORKERS:
        _apply_tts_worker_specs(new_specs)
    logger.info(f"设置已保存: {_settings}")
    return {"ok": True, **_settings, "clocks_now": _clocks_locked(),
            "gpu_indices": _gpu_indices()}


def _clocks_locked():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.applications.graphics", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip().split("\n")
        return all(int(x) and int(x) < 1600 for x in out if x.strip())
    except Exception:
        return False


def _preload_default():
    """启动后自动加载默认模型（qwen）；等 3.6 就绪且空闲后再加载，避免并发分配显存"""
    if os.environ.get("IMAGEHUB_PRELOAD", "qwen").strip() in ("", "0", "off"):
        return
    if _tts.get("state") in ("ready", "loading") or any(
            _tts_json("/health", timeout=2, port=w["port"])
            for w in TTS_WORKERS):
        logger.info("TTS 已加载/加载中，跳过图像预加载")
        return
    target = os.environ.get("IMAGEHUB_PRELOAD", "qwen").strip() or "qwen"
    if not _model_enabled(target):
        logger.info(f"预加载目标 {target} 已禁用，跳过预加载")
        return
    time.sleep(10)
    try:
        t0 = time.time()
        while time.time() - t0 < 300:
            ready = False
            try:
                with urllib.request.urlopen("http://127.0.0.1:5563/v1/models", timeout=3) as r:
                    ready = r.status == 200
            except Exception:
                ready = False
            if ready and _vllm_running() <= 0:
                break
            time.sleep(5)
        if target not in MODELS:
            return
        if _settings.get("backend") == "direct":
            with _image_session():
                acquire_model(target)
                release_model()
        else:
            # ComfyUI 后端：跑一次小尺寸预热
            ww, wh = MODELS[target].get("warm", (640, 640))
            run_model(target, "warmup", ww, wh, 42)
        logger.info(f"启动预加载完成: {target}")
    except Exception as e:
        logger.warning(f"启动预加载失败: {e}")


@app.on_event("startup")
def _node_bind_check():
    """node 角色启动自检：本进程的所有监听必须是回环，否则拒绝服务。"""
    if APP_ROLE != "node":
        return
    try:
        out = subprocess.run(["ss", "-ltnpH"], capture_output=True,
                             text=True, timeout=5).stdout
    except Exception:
        logger.warning("node 绑定自检失败（ss 不可用）", exc_info=True)
        return
    pid = str(os.getpid())
    bad = []
    for line in out.splitlines():
        if f"pid={pid}" not in line:
            continue
        parts = line.split()
        local = parts[3] if len(parts) > 3 else ""
        host = local.rsplit(":", 1)[0]
        if host not in ("127.0.0.1", "::1", "[::1]"):
            bad.append(local)
    if bad:
        logger.error(f"node 角色检测到非回环监听 {bad}，拒绝服务")
        os._exit(3)


@app.on_event("startup")
def _on_startup_schema():
    _ensure_schema()
    _health_refresh_once()
    threading.Thread(target=_health_loop, daemon=True,
                     name="svc-health").start()
    threading.Thread(target=_api_temp_loop, daemon=True,
                     name="api-temp-clean").start()
    _ensure_scheduler()
    threading.Thread(target=_agent_poll_loop, daemon=True,
                     name="agent-poll").start()
    threading.Thread(target=_prewarm_history_thumbs, daemon=True).start()


@app.on_event("startup")
async def _on_startup_event_loop():
    global _MAIN_LOOP
    _MAIN_LOOP = asyncio.get_running_loop()
    await _apply_thread_limit_async()


@app.on_event("startup")
def _adopt_running_services():
    """接管重启前已在运行的直连服务，避免状态丢失"""
    for k in SERVICES:
        try:
            if svc_alive(k):
                if (str(k).startswith("k6")
                        and not (_k6_loopback_ok(SERVICES[k]["port"])
                                 and _k6_proc_ok(k, SERVICES[k]["port"])
                                 and _k6_health_ok(SERVICES[k]["port"]))):
                    logger.warning("k6 接管校验失败（回环/令牌），停止实例")
                    stop_service(k)
                    continue
                with _cond:
                    _state["loaded"] = k
                _svc_health_set(k, True)
                _img_record_service_gpus(k, env=None)
                _save_state(k)
                logger.info(f"接管已在运行的服务: {k}")
                return
        except Exception:
            pass
    # 没有服务在跑：清掉 state.json 里残留的“已驻留”，避免状态页谎报
    with _cond:
        _state["loaded"] = None
    _save_state(None)


@app.on_event("startup")
def _adopt_tts_service():
    try:
        _tts_adopt()
    except Exception:
        pass


@app.on_event("startup")
def _video_retention_start():
    threading.Thread(target=_video_retention_loop, daemon=True,
                     name="video-retention").start()


@app.on_event("startup")
def _cluster_config_start():
    if APP_ROLE == "node" and CLUSTER_CONFIG_PULL:
        threading.Thread(target=_cluster_config_loop, daemon=True,
                         name="cluster-config").start()


@app.on_event("startup")
def _cluster_heartbeat_startup():
    _cluster_heartbeat_start()


_preload_lock = threading.Lock()


def _preload_model_async(model_key):
    if model_key not in MODELS:
        return
    def run():
        with _preload_lock:
            try:
                if MODELS[model_key].get("comfy_only"):
                    ensure_comfy()
                    logger.info(f"预热 ComfyUI 完成: {model_key}")
                    return
                with _image_session():
                    acquire_model(model_key)
                    release_model()
                logger.info(f"预热完成: {model_key}")
            except Exception as e:
                logger.warning(f"预热失败: {model_key}: {e}")
    threading.Thread(target=run, daemon=True).start()


def _do_preload_tts(model):
    if model not in TTS_CFG_MODELS:
        raise HTTPException(400, f"模型不存在: {model}")
    gw = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
    key = os.environ.get("TTS_GATEWAY_KEY", "")
    tok = _tts_lease_acquire(int(_settings.get("queue_timeout") or 600),
                             observe_wait=True)
    if not tok:
        raise HTTPException(503, "TTS 等待 GPU 租约超时")
    try:
        if model == "qwen3-tts":
            with _tts_obs_extra_load():
                ok = _tts_begin_request(timeout=600)
                if ok:
                    _tts_end_request()
            if not ok:
                raise HTTPException(503, _tts.get("error") or "Qwen3-TTS 加载失败")
            return {"ok": True, "model": model}
        body = json.dumps({"model": model}).encode()
        req = urllib.request.Request(
            f"{gw}/api/load", data=body, method="POST",
            headers={"Content-Type": "application/json", "X-Api-Key": key})
        with urllib.request.urlopen(req, timeout=900) as r:
            r.read()
        return {"ok": True, "model": model}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(503, f"预热失败: {e}")
    finally:
        _tts_lease_put(tok)


def _do_preload_tts_group(entry, token):
    """内部网关代理回调：只预热已 adopt 组，不 acquire(default)/不 put 租约。"""
    try:
        if entry.get("model") != "qwen3-tts":
            raise HTTPException(400, "preload 组模型必须为 qwen3-tts")
        ok = _tts_begin_request(timeout=600, group=entry)
        if ok:
            _tts_end_request(group=entry)
        if not ok:
            raise HTTPException(503, _tts.get("error") or "Qwen3-TTS 加载失败")
        return {"ok": True, "model": entry.get("model"),
                "group_id": entry.get("group_id")}
    finally:
        _tts_lease_put(token)


@app.post("/api/tts/preload")
def api_tts_preload(req: dict, request: Request):
    _require_admin(request)
    _tts_reject_unhandled_placement(request)
    model = (req or {}).get("model")
    if _tts_shape_headers_present(request):
        resolved = _tts_internal_group_resolve(
            request, model if isinstance(model, str) else None,
            require_accepting=True, add_ref=True)
        return _do_preload_tts_group(resolved["entry"], resolved["token"])
    return _do_preload_tts(model)


def _do_preload_model(model):
    if model not in MODELS:
        raise HTTPException(400, f"模型不存在: {model}")
    if not _model_enabled(model):
        raise HTTPException(400, "模型已禁用")
    spec = MODELS[model]
    if spec.get("comfy_only"):
        if not ensure_comfy():
            raise HTTPException(503, "ComfyUI 启动失败")
        return {"ok": True, "model": model, "note": "ComfyUI 已就绪"}
    for p in spec.get("needs") or []:
        if not os.path.exists(p):
            raise HTTPException(409, f"权重缺失: {p}")
    _preload_model_async(model)
    return {"ok": True, "model": model}


@app.post("/api/models/preload")
def api_preload(req: dict, request: Request):
    _require_admin(request)
    return _do_preload_model((req or {}).get("model"))


@app.on_event("startup")
def _on_startup_preload():
    threading.Thread(target=_preload_default, daemon=True).start()


# ==================== 管理后台 ====================
class UserAdminReq(BaseModel):
    is_admin: bool


class KeyReq(BaseModel):
    name: str = ""
    role: str = "user"      # user | admin


@app.get("/api/admin/users")
def admin_users(request: Request):
    _require_admin(request)
    conn = db(readonly=True)
    rows = conn.execute("SELECT id,username,display_name,is_admin,source,synced_at "
                        "FROM users ORDER BY is_admin DESC, username").fetchall()
    conn.close()
    return [{"id": r[0], "username": r[1], "display_name": r[2],
             "is_admin": bool(r[3]), "source": r[4], "synced_at": r[5]} for r in rows]


PROTECTED_USERS = {"grigs"}


@app.delete("/api/admin/users/{uid}")
def admin_del_user(uid: str, request: Request):
    _require_admin(request)
    conn = db()
    row = conn.execute("SELECT username FROM users WHERE id=?", (uid,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404, "用户不存在")
    if (row[0] or "") in PROTECTED_USERS:
        conn.close()
        raise HTTPException(403, "该用户受保护，不可删除")
    conn.execute("DELETE FROM users WHERE id=?", (uid,))
    conn.commit()
    conn.close()
    _audit((request.session.get("user") or {}).get("username", "admin"), "user.delete", {"uid": uid})
    return {"ok": True}


@app.post("/api/admin/users/{uid}")
def admin_set_user(uid: str, req: UserAdminReq, request: Request):
    _require_admin(request)
    conn = db()
    row = conn.execute("SELECT username FROM users WHERE id=?", (uid,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404, "用户不存在（需先登录过一次）")
    if (row[0] or "") in PROTECTED_USERS:
        conn.close()
        raise HTTPException(403, "该用户受保护，不可修改")
    cur = conn.execute("UPDATE users SET is_admin=?, updated_at=? WHERE id=?",
                       (1 if req.is_admin else 0, time.time(), uid))
    conn.commit()
    ok = cur.rowcount > 0
    conn.close()
    if not ok:
        raise HTTPException(404, "用户不存在（需先登录过一次）")
    _audit((request.session.get("user") or {}).get("username", "admin"),
           "user.set_admin", {"uid": uid, "is_admin": req.is_admin})
    return {"ok": True}


@app.get("/api/admin/keys")
def admin_keys(request: Request):
    _require_admin(request)
    conn = db(readonly=True)
    rows = conn.execute("SELECT id,name,role,enabled,created,last_used,key_plain "
                        "FROM api_keys ORDER BY id DESC").fetchall()
    conn.close()
    return [{"id": r[0], "name": r[1], "role": r[2], "enabled": bool(r[3]),
             "created": r[4], "last_used": r[5], "key": r[6]} for r in rows]


@app.post("/api/admin/keys")
def admin_create_key(req: KeyReq, request: Request):
    _require_admin(request)
    if req.role not in ("user", "admin"):
        raise HTTPException(400, "role 只能是 user 或 admin")
    name = (req.name or "").strip() or f"key-{time.strftime('%m%d-%H%M%S')}"
    raw = "ih-" + uuid.uuid4().hex + uuid.uuid4().hex[:8]
    conn = db()
    conn.execute("INSERT INTO api_keys(name,key_hash,role,enabled,created,key_plain) "
                 "VALUES(?,?,?,1,?,?)",
                 (name, _hash_key(raw), req.role, time.time(), raw))
    conn.commit()
    conn.close()
    _audit((request.session.get("user") or {}).get("username", "admin"),
           "key.create", {"name": name, "role": req.role})
    return {"ok": True, "key": raw, "note": "只显示一次，请立即保存"}


@app.delete("/api/admin/keys/{kid}")
def admin_delete_key(kid: int, request: Request):
    _require_admin(request)
    conn = db()
    conn.execute("DELETE FROM api_keys WHERE id=?", (kid,))
    conn.commit()
    conn.close()
    _audit((request.session.get("user") or {}).get("username", "admin"), "key.delete", {"id": kid})
    return {"ok": True}


@app.get("/api/admin/audit")
def admin_audit(request: Request, limit: int = 100):
    _require_admin(request)
    conn = db(readonly=True)
    rows = conn.execute("SELECT id,actor,action,detail,created FROM audit "
                        "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [{"id": r[0], "actor": r[1], "action": r[2], "detail": r[3], "created": r[4]}
            for r in rows]


# ==================== 项目 / 素材 ====================
class ProjectReq(BaseModel):
    name: str


@app.get("/api/projects")
def api_projects():
    conn = db(readonly=True)
    rows = conn.execute("SELECT id,name,owner,created FROM projects ORDER BY created DESC").fetchall()
    conn.close()
    return [{"id": r[0], "name": r[1], "owner": r[2], "created": r[3]} for r in rows]


@app.post("/api/projects")
def api_create_project(req: ProjectReq):
    name = (req.name or "").strip()
    if not name:
        raise HTTPException(400, "项目名不能为空")
    pid = uuid.uuid4().hex[:8]
    conn = db()
    conn.execute("INSERT INTO projects VALUES(?,?,?,?)", (pid, name, "", time.time()))
    conn.commit()
    conn.close()
    return {"ok": True, "id": pid, "name": name}


@app.get("/api/projects/{pid}/assets")
def api_project_assets(pid: str):
    conn = db(readonly=True)
    rows = conn.execute("SELECT id,prompt,results,created FROM jobs WHERE project=? ORDER BY created DESC LIMIT 100",
                        (pid,)).fetchall()
    conn.close()
    out = []
    for r in rows:
        try:
            res = json.loads(r[2] or "[]")
        except Exception:
            res = []
        out.append({"job": r[0], "prompt": r[1], "created": r[3],
                    "images": [x.get("image") for x in res if x.get("image")]})
    return out


# ==================== TTS 路由 ====================
def _tts_authed(apikey, request):
    return _api_authed(apikey, request) or bool(_api_key_user(request))


class TTSSpeakReq(BaseModel):
    variant: str = "custom"
    text: str = ""
    language: str = "Auto"
    speaker: Optional[str] = None
    instruct: Optional[str] = None
    lane: Optional[int] = None
    apikey: Optional[str] = None
    store: bool = True


class TTSAdapterReq(BaseModel):
    adapter_id: str = ""


class TTSAdapterSpeakReq(BaseModel):
    adapter_id: str = ""
    text: str = ""
    language: str = "Auto"
    max_new_tokens: int = 4096


class TTSSpeechReq(BaseModel):
    input: str = ""
    voice: str = "Vivian"
    language: str = "Auto"
    response_format: str = "wav"
    apikey: Optional[str] = None


class TTSBatchItem(BaseModel):
    id: str
    variant: str = "custom"
    text: str = ""
    language: str = "Auto"
    speaker: Optional[str] = None
    instruct: Optional[str] = None
    voice_id: Optional[str] = None
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None
    x_vector_only_mode: bool = False


class TTSBatchReq(BaseModel):
    items: List[TTSBatchItem]
    max_batch_tokens: int = 12000
    max_batch_items: int = 3
    apikey: Optional[str] = None


class TTSDesignReq(BaseModel):
    model: str = "qwen3-tts"     # qwen3-tts 走本地服务，其余走网关
    description: str = ""
    sample_text: str = ""
    name: str = ""
    language: str = "Chinese"
    apikey: Optional[str] = None


def _tts_status_scoped(entry):
    specs = [dict(w) for w in (entry.get("worker_specs") or [])]
    workers = []
    states = []
    total_active = 0
    total_pending = 0
    models = {}
    adapter = None
    error = None
    for w in specs:
        r = _tts_json("/api/status", timeout=3, port=w["port"]) or {}
        st = _tts_worker(w["port"]).get("state", "stopped")
        if r:
            st = r.get("state") or st
            total_active += int(r.get("active", 0) or 0)
            total_pending += int(r.get("pending", 0) or 0)
            if not models:
                models = r.get("models", {}) or {}
            if r.get("adapter"):
                adapter = r["adapter"]
            error = error or r.get("error")
        states.append(st)
        workers.append({"port": w["port"], "gpu": w.get("gpu"),
                        "state": st,
                        "active": int(r.get("active", 0) or 0),
                        "pending": int(r.get("pending", 0) or 0),
                        "models": r.get("models", {}) or {},
                        "adapter": r.get("adapter"),
                        "error": r.get("error")})
    if not states:
        state = "stopped"
    elif any(s == "error" for s in states):
        state = "error"
    elif any(s == "loading" for s in states):
        state = "loading"
    elif all(s == "ready" for s in states):
        state = "ready"
    elif any(s == "stopped" for s in states):
        state = "stopped"
    else:
        state = "stopped"
    with _cond:
        loaded_img = _state.get("loaded") or _state.get("comfy_loaded")
    return {"loaded": state == "ready", "state": state,
            "active": total_active, "pending": total_pending,
            "models": models, "workers": workers, "adapter": adapter,
            "error": error or _tts.get("error"),
            "group": {"group_id": entry.get("group_id"),
                      "model": entry.get("model"),
                      "gpus": list(entry.get("gpus") or []),
                      "workers": int(entry.get("workers") or 0)},
            "image": {"loaded": loaded_img, "busy": _image_busy()}}


@app.get("/api/tts/status")
def api_tts_status(request: Request = None):
    if request is not None and _tts_shape_headers_present(request):
        resolved = _tts_internal_group_resolve(
            request, None, require_accepting=False, add_ref=False,
            allow_missing=True)
        meta = resolved["meta"]
        if meta["model"] != "qwen3-tts":
            raise HTTPException(400, "status 组模型必须为 qwen3-tts")
        entry = resolved["entry"]
        if entry is None:
            with _cond:
                loaded_img = _state.get("loaded") or _state.get("comfy_loaded")
            return {"loaded": False, "state": "stopped", "active": 0,
                    "pending": 0, "models": {}, "workers": [],
                    "adapter": None, "error": None,
                    "group": {"group_id": meta["group_id"],
                              "model": meta["model"],
                              "gpus": meta["gpus"],
                              "workers": meta["workers"]},
                    "image": {"loaded": loaded_img, "busy": _image_busy()}}
        return _tts_status_scoped(entry)
    with _cond:
        loaded = _state.get("loaded") or _state.get("comfy_loaded")
    workers = []
    states = []
    total_active = 0
    total_pending = 0
    models = {}
    adapter = None
    error = None
    for w in TTS_WORKERS:
        r = _tts_json("/api/status", timeout=3, port=w["port"]) or {}
        st = _tts_worker(w["port"]).get("state", "stopped")
        if r:
            st = r.get("state") or st
            total_active += int(r.get("active", 0) or 0)
            total_pending += int(r.get("pending", 0) or 0)
            if not models:
                models = r.get("models", {}) or {}
            if r.get("adapter"):
                adapter = r["adapter"]
            error = error or r.get("error")
        states.append(st)
        workers.append({"port": w["port"], "gpu": w["gpu"], "state": st,
                        "active": int(r.get("active", 0) or 0),
                        "pending": int(r.get("pending", 0) or 0),
                        "models": r.get("models", {}) or {},
                        "adapter": r.get("adapter"),
                        "error": r.get("error")})
    if any(s == "error" for s in states):
        state = "error"
    elif any(s == "loading" for s in states):
        state = "loading"
    elif states and all(s == "ready" for s in states):
        state = "ready"
    elif any(s == "stopped" for s in states):
        state = "stopped"
    else:
        state = _tts.get("state", "stopped")
    if _tts.get("state") in ("loading", "error"):
        state = _tts["state"]
    active = total_active if state == "ready" else int(_tts.get("active", 0) or 0)
    pending = total_pending if state == "ready" else int(_tts.get("pending", 0) or 0)
    return {"loaded": state == "ready", "state": state,
            "active": active, "pending": pending,
            "models": models, "workers": workers, "adapter": adapter,
            "error": error or _tts.get("error"),
            "image": {"loaded": loaded, "busy": _image_busy()}}


@app.post("/api/tts/load")
def api_tts_load(request: Request, apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    _tts_reject_unhandled_placement(request)
    _tts_reject_unhandled_group_context(request)
    tok = _tts_lease_acquire(int(_settings.get("queue_timeout") or 600),
                             observe_wait=True)
    if not tok:
        raise HTTPException(503, "TTS 等待 GPU 租约超时")
    try:
        with _tts_obs_extra_load():
            ok = _tts_begin_request(timeout=600)
            if ok:
                _tts_end_request()
        if not ok:
            raise HTTPException(503, _tts.get("error") or "TTS 启动失败")
        return {"ok": True, "state": _tts["state"]}
    finally:
        _tts_lease_put(tok)


@app.post("/api/tts/unload")
def api_tts_unload(request: Request, apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    _tts_reject_unhandled_placement(request)
    if _tts_shape_headers_present(request):
        resolved = _tts_internal_group_resolve(
            request, None, require_accepting=False, add_ref=False,
            allow_missing=True)
        meta = resolved["meta"]
        if meta["model"] != "qwen3-tts":
            raise HTTPException(400, "unload 组模型必须为 qwen3-tts")
        entry = resolved["entry"]
        if entry is None:
            return {"ok": True, "already": True, "state": _tts["state"]}
        specs = [dict(w) for w in (entry.get("worker_specs") or [])]
        _tts_stop(specs=specs, reset_error=False)
        if not _tts_local_workers_stopped(specs=specs):
            raise HTTPException(503, "TTS 组 worker 停止未确认")
        return {"ok": True, "state": _tts["state"],
                "group_id": entry.get("group_id")}
    _tts_stop()
    return {"ok": True, "state": _tts["state"]}


@app.get("/api/tts/voices")
def api_tts_voices():
    code, body, _ = _tts_call("GET", "/api/voices", timeout=10,
                              port=TTS_WORKERS[0]["port"])
    if code != 200:
        raise HTTPException(code if code >= 400 else 503, _tts_detail(body))
    return JSONResponse(json.loads(body))


def _tts_audio_response(body):
    return Response(content=body, media_type="audio/wav",
                    headers={"Content-Disposition": 'attachment; filename="tts.wav"'})


# ---- TTS 域租约（node 角色，经中心 /api/cluster/lease/*） ----
# 0.39.83 Task7：placement 预分配租约按 lease_id/group_id 管理多个不可变组；
# `_TTS_LEASE` 仅保留为历史 default acquire 路径的 legacy 槽位，组路径不得串写。
_TTS_LEASE = {"id": "", "epoch": 0, "expires": 0.0, "users": 0,
              "acquiring": False, "releasing": False, "release_token": ""}
_TTS_GROUPS = {}          # lease_id -> group lease entry (adopt 后持久组)
_TTS_LEASE_LOCK = threading.Lock()
_TTS_LEASE_CV = threading.Condition(_TTS_LEASE_LOCK)
_TTS_LEASE_THREAD = {"t": None, "release": None}
_TTS_RELEASE_LOCK = threading.Lock()


class _TTSNotAdmitted(Exception):
    """节点在未接单且未执行时返回外部契约的 not_admitted 拒绝信号。"""

    def __init__(self, status_code, placement_id, reason=""):
        self.status_code = int(status_code)
        self.placement_id = str(placement_id or "")
        self.reason = str(reason or "")
        super().__init__(self.reason or "not_admitted")


def _tts_not_admitted_body(exc):
    return {"error": "not_admitted", "executed": False,
            "placement_id": exc.placement_id}


@app.exception_handler(_TTSNotAdmitted)
async def _tts_not_admitted_handler(request, exc):
    resp = JSONResponse(_tts_not_admitted_body(exc),
                        status_code=exc.status_code)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.exception_handler(RequestValidationError)
async def _tts_request_validation_handler(request, exc):
    pid = _tts_header_str(request, _TTS_PLACE_HEADER)
    if pid:
        resp = JSONResponse(
            _tts_not_admitted_body(_TTSNotAdmitted(400, pid[:256],
                                                   "输入格式校验失败")),
            status_code=400)
        resp.headers["Cache-Control"] = "no-store"
        return resp
    return await request_validation_exception_handler(request, exc)

# TTS 只读观测计数（不参与任何控制/准入；短锁保护，观测只读取快照）
_TTS_OBS_LOCK = threading.Lock()
_TTS_OBS = {"lease_waiters": 0, "extra_load_active": 0}
_TTS_OBS_WAIT_TIMES = {}


def _tts_obs_adjust(name, delta):
    with _TTS_OBS_LOCK:
        cur = int(_TTS_OBS.get(name) or 0)
        _TTS_OBS[name] = max(0, cur + int(delta))


def _tts_obs_snapshot(include_wait=False):
    with _TTS_OBS_LOCK:
        out = {
            "lease_waiters": _node_obs_nonneg_int(
                _TTS_OBS.get("lease_waiters", 0), "obs.lease_waiters"),
            "extra_load_active": _node_obs_nonneg_int(
                _TTS_OBS.get("extra_load_active", 0),
                "obs.extra_load_active"),
        }
        if include_wait:
            # 计数与最早等待使用同一锁内快照，避免网关网络前后代次不一致。
            out["lease_oldest_s"] = (
                max(0.0, time.monotonic() - min(_TTS_OBS_WAIT_TIMES.values()))
                if _TTS_OBS_WAIT_TIMES else None)
        return out


def _tts_obs_wait_enter(key):
    with _TTS_OBS_LOCK:
        if key in _TTS_OBS_WAIT_TIMES:
            return
        _TTS_OBS_WAIT_TIMES[key] = time.monotonic()
        _TTS_OBS["lease_waiters"] = len(_TTS_OBS_WAIT_TIMES)


def _tts_obs_wait_exit(key):
    with _TTS_OBS_LOCK:
        if _TTS_OBS_WAIT_TIMES.pop(key, None) is not None:
            _TTS_OBS["lease_waiters"] = len(_TTS_OBS_WAIT_TIMES)


@contextlib.contextmanager
def _tts_obs_extra_load():
    _tts_obs_adjust("extra_load_active", 1)
    try:
        yield
    finally:
        _tts_obs_adjust("extra_load_active", -1)


class _LeaseNoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _node_center_creds():
    """node 角色：从 env 或 /etc/imagehub/agent.env 取中心地址与 Agent 令牌。"""
    center = os.environ.get("IMAGEHUB_AGENT_CENTER", "").strip().rstrip("/")
    token = os.environ.get("IMAGEHUB_AGENT_TOKEN", "").strip()
    if center and token:
        return center, token
    try:
        d = {}
        with open("/etc/imagehub/agent.env", encoding="utf-8") as f:
            for line in f:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    d[k] = v
        return (d.get("IMAGEHUB_AGENT_CENTER", "").rstrip("/"),
                d.get("IMAGEHUB_AGENT_TOKEN", ""))
    except Exception:
        return "", ""


def _center_lease_post(path, body, timeout=30):
    center, token = _node_center_creds()
    if not center.startswith("https://"):
        raise ValueError("中心必须是 HTTPS")
    ctx = ssl.create_default_context(
        cafile=os.environ.get("IMAGEHUB_AGENT_CA",
                              "/etc/imagehub/agent-ca.crt"))
    opener = urllib.request.build_opener(
        _LeaseNoRedirect, urllib.request.HTTPSHandler(context=ctx))
    req = urllib.request.Request(
        center + path, data=json.dumps(body).encode(), method="POST",
        headers={"X-Agent-Token": token, "Content-Type": "application/json"})
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read(1024 * 1024).decode())


# ---- 节点被动域心跳（P0a Task 3）：只读观测，不参与任何控制 ----
_CLUSTER_HB_INTERVAL_S = placement.HEARTBEAT_INTERVAL_S
_CLUSTER_HB_CYCLE_BUDGET_S = placement.HEARTBEAT_INTERVAL_S
_CLUSTER_HB_POST_TIMEOUT_S = 5.0
_CLUSTER_HB_LOG_INTERVAL_S = 60.0
_CLUSTER_HB_LOG = {"ts": 0.0}
_CLUSTER_HB_LOG_LOCK = threading.Lock()
_CLUSTER_HB_THREAD = {"t": None}
_CLUSTER_HB_START_LOCK = threading.Lock()


def _cluster_hb_warn(msg):
    """限频告警：同一窗口只记录一条，避免中心不可达刷屏。"""
    now = time.time()
    with _CLUSTER_HB_LOG_LOCK:
        if now - float(_CLUSTER_HB_LOG.get("ts") or 0.0) < \
                _CLUSTER_HB_LOG_INTERVAL_S:
            return
        _CLUSTER_HB_LOG["ts"] = now
    logger.warning(msg)


def _node_obs_nonneg_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"观测字段 {name} 不是非负整数")
    return value


def _node_obs_oldest_wait(value, name):
    """None=unknown；否则仅接受非负有限 int/float。"""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"观测字段 {name} 不是非负有限等待时长")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"观测字段 {name} 超出有限数值范围")
    if not math.isfinite(number) or value < 0:
        raise ValueError(f"观测字段 {name} 不是非负有限等待时长")
    return number


def _node_obs_health_oldest(health, waiting, domain):
    """非法值总拒绝；空队列忽略陈旧数值，非空缺失为 unknown。"""
    value = _node_obs_oldest_wait(
        health.get("oldest_wait_s"), domain + ".oldest_wait_s")
    return 0.0 if waiting == 0 else value


def _node_obs_oldest_max(values, waiting=0):
    if waiting and any(v is None for v in values):
        return None
    values = [v for v in values if v is not None]
    if values:
        return max(values)
    return None if waiting else 0.0


def _node_obs_comfy_loaded(deadline=None, clock=None):
    """只读确认 ComfyUI 当前已加载模型：需存活探测 + 加载确认均可靠。"""
    model = _comfy_state.get("model")
    confirmed = _comfy_state.get("confirmed_model")
    if (not isinstance(confirmed, str) or not confirmed
            or not isinstance(model, str) or model != confirmed):
        return []
    timeout = 2.0
    if deadline is not None:
        clock = clock or time.monotonic
        remaining = deadline - clock()
        if remaining <= 0:
            return []
        timeout = min(timeout, remaining)
    try:
        alive = _comfy_running(timeout=timeout)
    except Exception:
        alive = False
    if not alive:
        return []
    return [confirmed]


def _asr_queue_snapshot(timeout=2.0):
    """只读读取 ASR 网关队列快照；受调用方 timeout 限制，最多 2s。

    不可达/非 200/非法 JSON/非对象均返回 None，由观测方跳过 ASR，不伪造 0。
    不跟随重定向（复用 _AGENT_OPENER），不调用任何控制接口。
    """
    try:
        timeout = float(timeout)
    except (TypeError, ValueError):
        return None
    if timeout <= 0:
        return None
    timeout = min(2.0, timeout)
    try:
        rq = urllib.request.Request(
            ASR_GATEWAY_URL + "/api/queue",
            headers={"X-Api-Key": ASR_GATEWAY_KEY})
        with _AGENT_OPENER.open(rq, timeout=timeout) as r:
            data = json.loads(r.read())
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _gateway_health_snapshot(base_url, timeout):
    """只读读取 OCR/PADDLEOCR 网关 GET /health；最多 2s，失败返回 None。

    复用禁重定向 _AGENT_OPENER；不调用任何控制接口。timeout<=0、非法 timeout、
    不可达/非 200/坏 JSON/非对象均返回 None，由调用方跳过对应域、不伪造 0。
    """
    try:
        timeout = float(timeout)
    except (TypeError, ValueError):
        return None
    if timeout <= 0:
        return None
    timeout = min(2.0, timeout)
    if not isinstance(base_url, str) or not base_url.strip():
        return None
    url = base_url.rstrip("/") + "/health"
    try:
        rq = urllib.request.Request(url, method="GET")
        with _AGENT_OPENER.open(rq, timeout=timeout) as r:
            status = getattr(r, "status", None)
            if status is None:
                getcode = getattr(r, "getcode", None)
                status = getcode() if callable(getcode) else None
            if status != 200:
                return None
            data = json.loads(r.read())
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _node_obs_check_health_domain(health, expected):
    """health 若携带 domain 字段必须匹配期望域名（缺省允许）。"""
    if "domain" in health and health["domain"] != expected:
        raise ValueError(f"网关 health domain 不是 {expected}")


def _node_obs_ocr_payload(health):
    """严格校验 OCR 网关 /health 并转换为域心跳 payload。

    要求 ok is True、serving/waiting 存在且为非负整数（拒绝 bool/负/字符串/
    浮点/缺字段）；active=serving，queue=waiting。OCR 网关 health 不暴露可靠
    的已加载模型名，因此 loaded_models 固定为 []（不猜测）；lease_id="",
    epoch=0, gpu_usage={}。
    """
    if not isinstance(health, dict):
        raise ValueError("OCR 网关 health 不是对象")
    if health.get("ok") is not True:
        raise ValueError("OCR 网关 health ok 不为 true")
    _node_obs_check_health_domain(health, "OCR")
    serving = _node_obs_nonneg_int(health.get("serving"), "OCR.serving")
    waiting = _node_obs_nonneg_int(health.get("waiting"), "OCR.waiting")
    return {
        "domain": "OCR",
        "lease_id": "",
        "epoch": 0,
        "active_jobs": serving,
        "queue_depth": waiting,
        "loaded_models": [],
        "gpu_usage": {},
        "oldest_wait_s": _node_obs_health_oldest(health, waiting, "OCR"),
    }


def _node_obs_paddle_payload(health):
    """严格校验 PADDLEOCR 网关 /health 并转换为域心跳 payload。

    要求 ok is True、controller 为对象且 controller.ok is True、
    engines_state=="known"、engines 为对象、serving/waiting 为非负整数；
    每个 engine 值须为对象且 ready 为严格 bool；loaded_models 为 ready=True
    的 engine 名排序列表（engines 为空且 known 时是真实空列表）。控制器不可达/
    unknown/字段缺失或非法时抛出，由调用方跳过 PADDLEOCR、不伪造 0。
    """
    if not isinstance(health, dict):
        raise ValueError("PADDLEOCR 网关 health 不是对象")
    if health.get("ok") is not True:
        raise ValueError("PADDLEOCR 网关 health ok 不为 true")
    _node_obs_check_health_domain(health, "PADDLEOCR")
    controller = health.get("controller")
    if not isinstance(controller, dict) or controller.get("ok") is not True:
        raise ValueError("PADDLEOCR 控制器不可达或未就绪")
    if health.get("engines_state") != "known":
        raise ValueError("PADDLEOCR engines_state 不是 known")
    engines = health.get("engines")
    if not isinstance(engines, dict):
        raise ValueError("PADDLEOCR engines 不是对象")
    serving = _node_obs_nonneg_int(health.get("serving"),
                                   "PADDLEOCR.serving")
    waiting = _node_obs_nonneg_int(health.get("waiting"),
                                   "PADDLEOCR.waiting")
    loaded = []
    for name, node in engines.items():
        if not isinstance(name, str) or not name:
            raise ValueError("PADDLEOCR engine 名不是非空字符串")
        if not isinstance(node, dict):
            raise ValueError(f"PADDLEOCR engine {name} 不是对象")
        ready = node.get("ready")
        if not isinstance(ready, bool):
            raise ValueError(f"PADDLEOCR engine {name}.ready 不是 bool")
        if ready:
            loaded.append(name)
    return {
        "domain": "PADDLEOCR",
        "lease_id": "",
        "epoch": 0,
        "active_jobs": serving,
        "queue_depth": waiting,
        "loaded_models": sorted(set(loaded)),
        "gpu_usage": {},
        "oldest_wait_s": _node_obs_health_oldest(health, waiting, "PADDLEOCR"),
    }


def _node_obs_asr_loaded(hot):
    """从 ASR 队列快照 hot 解析已加载模型；None/缺失为空列表。"""
    if hot is None:
        return []
    if not isinstance(hot, str) or not hot.startswith("asr:"):
        raise ValueError("ASR hot 不是 asr:<model>")
    model = hot[len("asr:"):]
    if not model:
        raise ValueError("ASR hot 缺少模型名")
    return [model]


def _node_obs_asr_payload(snap):
    """严格校验 ASR 队列快照并转换为域心跳 payload。

    targets 必须为对象；asr:<model> 目标的 active/waiting 必须存在且为
    非负整数（拒绝 bool/负/字符串/浮点，缺字段不猜）。hot 为 None/缺失时
    loaded_models=[]，其余非法结构跳过 ASR。loading_total 必须存在且为
    非负整数；loading 若出现必须为 str→非负整数对象。
    """
    if not isinstance(snap, dict):
        raise ValueError("ASR 队列快照不是对象")
    targets = snap.get("targets")
    if not isinstance(targets, dict):
        raise ValueError("ASR 队列快照缺少 targets")
    active = 0
    waiting = 0
    oldest_values = []
    for target, node in targets.items():
        if not isinstance(target, str):
            raise ValueError("ASR 调度目标名不是字符串")
        if not target.startswith("asr:"):
            continue
        if not target[len("asr:"):]:
            raise ValueError("ASR 调度目标缺少模型名")
        if not isinstance(node, dict):
            raise ValueError("ASR 调度目标快照不是对象")
        active += _node_obs_nonneg_int(node.get("active"),
                                       target + ".active")
        node_waiting = _node_obs_nonneg_int(node.get("waiting"),
                                            target + ".waiting")
        waiting += node_waiting
        oldest = _node_obs_oldest_wait(
            node.get("oldest_wait_s"), target + ".oldest_wait_s")
        if node_waiting:
            oldest_values.append(oldest)
    hot = snap.get("hot") if "hot" in snap else None
    loaded = _node_obs_asr_loaded(hot)
    if "loading" in snap:
        loading = snap["loading"]
        if not isinstance(loading, dict):
            raise ValueError("ASR loading 不是对象")
        for model, n in loading.items():
            if not isinstance(model, str):
                raise ValueError("ASR loading 模型名不是字符串")
            _node_obs_nonneg_int(n, f"loading.{model}")
    if "loading_total" not in snap:
        raise ValueError("ASR 队列快照缺少 loading_total")
    loading_total = _node_obs_nonneg_int(snap["loading_total"],
                                         "loading_total")
    if loading_total:
        oldest_values.append(None)  # 加载没有可靠的等待起始时间
    return {
        "domain": "ASR",
        "lease_id": "",
        "epoch": 0,
        "active_jobs": active,
        "queue_depth": waiting + loading_total,
        "loaded_models": sorted(set(loaded)),
        "gpu_usage": {},
        "oldest_wait_s": _node_obs_oldest_max(
            oldest_values, waiting + loading_total),
    }


def _tts_groups_obs_snapshot():
    """只读快照当前组租约的活动/等待计数（供域级/模型级观测复用）。"""
    out = []
    now = time.monotonic()
    with _TTS_LEASE_CV:
        for cur in _TTS_GROUPS.values():
            if not isinstance(cur, dict):
                continue
            waiting = cur.get("waiting_since") or {}
            oldest = None
            if isinstance(waiting, dict) and waiting:
                vals = []
                for ts in waiting.values():
                    if isinstance(ts, (int, float)) and not isinstance(ts, bool):
                        vals.append(max(0.0, now - float(ts)))
                if vals:
                    oldest = max(vals)
            out.append({
                "model": cur.get("model"),
                "group_id": cur.get("group_id"),
                "active": int(cur.get("active") or 0),
                "pending": int(cur.get("pending") or 0),
                "oldest": oldest,
                "stopping": bool(cur.get("stopping") or cur.get("releasing")),
            })
    return out


def _node_obs_tts_payload(deadline=None, clock=None, sched_targets=None,
                          sched_error=None, _obs_ctx=None):
    """严格只读组合 TTS 域心跳观测；不可靠/非法来源整体跳过（抛出由调用方处理）。

    固定口径：
    - active_jobs = max(本地 qwen active, 网关 qwen3-tts active)
                    + 网关 non-qwen active + async running-between-items。
      本地 qwen active = 本地 _sched tts target active + extra_load_active
      （本地 qwen load/preload 不在本地 sched 中，加载期间计入 extra）。
      网关 qwen3-tts 与本地 Qwen 存在嵌套/转交重叠，取 max 去重不双计。
    - queue_depth = 本地 _sched tts target waiting + lease_waiters
                    + async queued jobs + 网关所有 targets waiting
                    + loading_extra；
      loading_extra = max(0, loading_total - 网关 active 合计)，避免
      loading_total 已计入 gateway active 时双计，同时确保持续加载不报空闲 0。
    - async running job 只有在没有 item 处于 running（between items）时计入
      active；item running 时由下层（本地 sched / 网关 / 租约等待）计数。
    - loaded_models：本地 _tts state=ready -> qwen3-tts，合并 gateway hot
      （合法非空字符串；None 表示无），排序去重，不猜测。
    - lease_id/epoch 只读 _TTS_LEASE（无租约 id 时为空/0）；gpu_usage={}。
    本地 _sched 与网关快照都必须可靠且字段严格合法，否则跳过 TTS、不伪造 0。
    """
    clock = clock or time.monotonic
    if sched_targets is None:
        if sched_error is not None:
            raise sched_error
        sched_targets = _node_sched_targets()
    if not isinstance(sched_targets, dict):
        raise ValueError("TTS 本地调度快照不可用")
    local_sched_active = 0
    local_sched_waiting = 0
    local_oldest = []
    for target, node in sched_targets.items():
        if not isinstance(target, str):
            raise ValueError("调度目标名不是字符串")
        if not (_domain_for_target(target) == "TTS" or target == "tts"):
            continue
        if not isinstance(node, dict):
            raise ValueError("调度目标快照不是对象")
        local_sched_active += _node_obs_nonneg_int(
            node.get("active"), target + ".active")
        node_waiting = _node_obs_nonneg_int(
            node.get("waiting"), target + ".waiting")
        local_sched_waiting += node_waiting
        oldest = _node_obs_oldest_wait(
            node.get("oldest_wait_s"), target + ".oldest_wait_s")
        if node_waiting:
            local_oldest.append(oldest)

    with _cond:
        local_state = _tts.get("state", "stopped")
    if not isinstance(local_state, str):
        raise ValueError("本地 TTS state 不是字符串")
    async_oldest = []
    with _tts_synth_jobs_lock:
        async_queued = 0
        between_items_active = 0
        now_wall = time.time()
        now_mono = time.monotonic()
        for job in _tts_synth_jobs.values():
            if not isinstance(job, dict):
                raise ValueError("async TTS 任务不是对象")
            status = job.get("status")
            if status == "queued":
                async_queued += 1
                created = job.get("created")
                created_mono = job.get("created_mono")
                if (isinstance(created_mono, (int, float))
                        and not isinstance(created_mono, bool)):
                    async_oldest.append(_node_obs_oldest_wait(
                        now_mono - float(created_mono), "async.created_mono"))
                elif isinstance(created, bool) or not isinstance(created, (int, float)):
                    async_oldest.append(None)
                else:
                    async_oldest.append(_node_obs_oldest_wait(
                        now_wall - float(created), "async.created"))
            elif status == "running":
                items = job.get("items") or []
                if not isinstance(items, list):
                    raise ValueError("async TTS 任务 items 不是数组")
                has_running = any(
                    isinstance(it, dict) and it.get("status") == "running"
                    for it in items)
                if not has_running:
                    between_items_active += 1
    with _TTS_LEASE_CV:
        lease_id = _TTS_LEASE.get("id", "")
        lease_epoch = _TTS_LEASE.get("epoch", 0)
    if not isinstance(lease_id, str):
        raise ValueError("TTS 租约 id 不是字符串")
    lease_epoch = _node_obs_nonneg_int(lease_epoch, "_TTS_LEASE.epoch")
    if not lease_id:
        lease_epoch = 0
    obs = _tts_obs_snapshot(include_wait=True)
    lease_waiters = obs["lease_waiters"]
    extra_load_active = obs["extra_load_active"]

    timeout = 2.0
    if deadline is not None:
        remaining = deadline - clock()
        if remaining <= 0:
            raise ValueError("心跳 deadline 已过，跳过 TTS 网关快照")
        timeout = min(timeout, remaining)
    snap = _gateway_queue_snapshot(timeout=timeout)
    if not isinstance(snap, dict):
        raise ValueError("TTS 网关队列快照不可达或响应非法")
    targets = snap.get("targets")
    if not isinstance(targets, dict):
        raise ValueError("TTS 队列快照缺少 targets")
    gw_qwen_active = 0
    gw_nonqwen_active = 0
    gw_waiting = 0
    gw_oldest = []
    for model, node in targets.items():
        if not isinstance(model, str) or not model:
            raise ValueError("TTS 网关目标名不是非空字符串")
        if not isinstance(node, dict):
            raise ValueError("TTS 网关目标快照不是对象")
        act = _node_obs_nonneg_int(node.get("active"),
                                   f"gateway.{model}.active")
        wait = _node_obs_nonneg_int(node.get("waiting"),
                                    f"gateway.{model}.waiting")
        oldest = _node_obs_oldest_wait(
            node.get("oldest_wait_s"), f"gateway.{model}.oldest_wait_s")
        if wait:
            gw_oldest.append(oldest)
        if model == "qwen3-tts":
            gw_qwen_active += act
        else:
            gw_nonqwen_active += act
        gw_waiting += wait
    if "loading" in snap:
        loading = snap["loading"]
        if not isinstance(loading, dict):
            raise ValueError("TTS loading 不是对象")
        for model, n in loading.items():
            if not isinstance(model, str) or not model:
                raise ValueError("TTS loading 模型名不是非空字符串")
            _node_obs_nonneg_int(n, f"loading.{model}")
    if "loading_total" not in snap:
        raise ValueError("TTS 队列快照缺少 loading_total")
    loading_total = _node_obs_nonneg_int(snap["loading_total"],
                                         "loading_total")
    hot = snap.get("hot") if "hot" in snap else None
    loaded = []
    if hot is not None:
        if not isinstance(hot, str) or not hot:
            raise ValueError("TTS hot 不是合法非空字符串")
        loaded.append(hot)
    if local_state == "ready":
        loaded.append("qwen3-tts")
    gw_active_total = gw_qwen_active + gw_nonqwen_active
    loading_extra = max(0, loading_total - gw_active_total)
    local_qwen_active = local_sched_active + extra_load_active
    group_rows = _tts_groups_obs_snapshot()
    group_qwen_active = sum(max(0, r["active"]) for r in group_rows
                            if r.get("model") == "qwen3-tts")
    group_nonqwen_active = sum(max(0, r["active"]) for r in group_rows
                               if r.get("model") != "qwen3-tts")
    group_pending = sum(max(0, r["pending"]) for r in group_rows)
    active_jobs = (max(local_qwen_active, gw_qwen_active, group_qwen_active)
                   + max(gw_nonqwen_active, group_nonqwen_active)
                   + between_items_active)
    queue_depth = (local_sched_waiting + lease_waiters + async_queued
                   + gw_waiting + group_pending + loading_extra)
    oldest_values = local_oldest + gw_oldest + async_oldest
    for r in group_rows:
        if r["pending"]:
            oldest_values.append(round(r["oldest"], 3)
                                 if r["oldest"] is not None else None)
    if lease_waiters:
        oldest_values.append(obs["lease_oldest_s"])
    if loading_extra:
        oldest_values.append(None)
    oldest_wait_s = _node_obs_oldest_max(oldest_values, queue_depth)
    if isinstance(_obs_ctx, dict):
        _obs_ctx["gateway_snap"] = copy.deepcopy(snap)
    return {
        "domain": "TTS",
        "lease_id": lease_id,
        "epoch": lease_epoch,
        "active_jobs": active_jobs,
        "queue_depth": queue_depth,
        "oldest_wait_s": oldest_wait_s,
        "loaded_models": sorted(set(loaded)),
        "gpu_usage": {},
    }


def _node_obs_tts_models(gateway_snap=None):
    """按本地配置不可变组生成 §12.4 模型级心跳（只读；不伪造缺失字段）。

    qwen3-tts 以 BFF 本地真实 worker 进程/状态与其 GPU 绑定生成 actual_gpus；
    网关模型以网关 /api/queue 返回的 groups 实际状态为准，冷节点无组快照时
    仅显式上报冷态（actual_gpus=[]、loaded=false、active/queue=0）。缺失/
    非法控制字段不猜测；所有新节点组声明 placement_adopt=1/center_placement=1。
    """
    try:
        cfg = _cluster_local_server_cfg()
    except Exception:
        return []
    dom_cfg = (cfg.get("domains") or {}).get("TTS") if isinstance(cfg, dict) else None
    if not isinstance(dom_cfg, dict) or dom_cfg.get("enabled") is not True:
        return []
    try:
        eff_rows = placement.effective_models(cfg, "TTS")
    except Exception:
        eff_rows = []
    group_entries = []
    with _TTS_LEASE_CV:
        for cur in _TTS_GROUPS.values():
            if not isinstance(cur, dict):
                continue
            waiting = cur.get("waiting_since") or {}
            oldest = 0.0
            if isinstance(waiting, dict) and waiting:
                vals = []
                for ts in waiting.values():
                    if isinstance(ts, (int, float)) and not isinstance(ts, bool):
                        vals.append(max(0.0, time.monotonic() - float(ts)))
                if vals:
                    oldest = max(vals)
            group_entries.append({
                "model": cur.get("model"), "group_id": cur.get("group_id"),
                "active": int(cur.get("active") or 0),
                "pending": int(cur.get("pending") or 0),
                "oldest": oldest,
                "stopping": bool(cur.get("stopping") or cur.get("releasing")),
            })
    snap = gateway_snap if isinstance(gateway_snap, dict) else {}
    raw_groups = snap.get("groups")
    snap_groups = {}
    if isinstance(raw_groups, list):
        for item in raw_groups:
            if isinstance(item, dict):
                key = (item.get("model"), item.get("group_id"))
                snap_groups.setdefault(key, item)
    targets = snap.get("targets") if isinstance(snap.get("targets"), dict) else {}
    loading = snap.get("loading") if isinstance(snap.get("loading"), dict) else {}
    out = []
    for row in eff_rows:
        if not isinstance(row, dict) or row.get("enabled") is not True:
            continue
        model = row.get("model")
        if model not in TTS_CFG_MODELS:
            continue
        try:
            groups = placement.group_candidates(cfg, "TTS", model, None)
        except Exception:
            groups = []
        for g in groups:
            if not isinstance(g, dict):
                continue
            gid = g.get("group_id")
            gpus = [int(x) for x in (g.get("gpus") or [])]
            workers = int(g.get("workers") or 0)
            if (not isinstance(gid, str) or not gid or not gpus
                    or workers <= 0):
                continue
            matching = [e for e in group_entries
                        if e["model"] == model and e["group_id"] == gid]
            active = sum(max(0, e["active"]) for e in matching)
            pending = sum(max(0, e["pending"]) for e in matching)
            oldest = max([e["oldest"] for e in matching] or [0.0])
            stopping = bool(matching) and all(e["stopping"]
                                              for e in matching)
            if model == "qwen3-tts":
                specs = [w for w in TTS_WORKERS
                         if int(w.get("gpu") or 0) in set(gpus)]
                specs.sort(key=lambda w: int(w.get("port") or 0))
                actual = []
                ready_all = bool(specs)
                for w in specs:
                    port = int(w["port"])
                    st = (_tts.get("workers") or {}).get(port)
                    if not isinstance(st, dict):
                        ready_all = False
                        continue
                    state = st.get("state")
                    proc = st.get("proc")
                    alive = (state in ("ready", "loading", "stopping")
                             or any(not _tts_adopted_record_exited(r)
                                    for r in (st.get("adopted") or [])))
                    if proc is not None:
                        try:
                            if proc.poll() is None:
                                alive = True
                        except Exception:
                            pass
                    if not alive:
                        ready_all = False
                        continue
                    if state != "ready":
                        ready_all = False
                    gpu = st.get("gpu")
                    if isinstance(gpu, bool) or not isinstance(gpu, int):
                        gpu = None
                    if gpu is None:
                        try:
                            pid = int(st.get("pid") or getattr(proc, "pid"))
                            with open(f"/proc/{pid}/environ", "rb") as f:
                                env = f.read().split(b"\0")
                            for item in env:
                                if item.startswith(b"CUDA_VISIBLE_DEVICES="):
                                    val = item.split(b"=", 1)[1].decode(
                                        "ascii", "ignore").strip()
                                    if val.isdigit():
                                        gpu = int(val)
                                    break
                        except Exception:
                            gpu = None
                    if gpu is not None and gpu in set(gpus):
                        actual.append(gpu)
                actual_gpus = sorted(set(actual))
                loaded = bool(ready_all and len(specs) == workers
                              and actual_gpus == gpus)
                worker_count = workers
                available = not stopping and bool(specs)
                oldest_wait_s = round(float(oldest), 3)
            else:
                item = snap_groups.get((model, gid))
                if item is None:
                    # 网关快照缺 groups：不得伪造 available/placement 能力，
                    # fail-closed 跳过该组（冷态也由网关 groups 显式上报）。
                    continue
                else:
                    try:
                        if (item.get("model") != model
                                or item.get("group_id") != gid
                                or list(item.get("gpus") or []) != gpus):
                            continue
                        w_cnt = item.get("workers")
                        if isinstance(w_cnt, bool) or not isinstance(w_cnt, int)                                 or w_cnt <= 0:
                            continue
                        n_active = item.get("active")
                        n_queue = item.get("queue")
                        if (isinstance(n_active, bool) or not isinstance(n_active, int)
                                or n_active < 0):
                            continue
                        if (isinstance(n_queue, bool) or not isinstance(n_queue, int)
                                or n_queue < 0):
                            continue
                        n_loaded = item.get("loaded")
                        n_avail = item.get("available")
                        if not isinstance(n_loaded, bool) or not isinstance(n_avail, bool):
                            continue
                        n_old = item.get("oldest_wait_s")
                        if (isinstance(n_old, bool)
                                or not isinstance(n_old, (int, float))
                                or not math.isfinite(float(n_old))
                                or float(n_old) < 0):
                            continue
                        raw_actual = item.get("actual_gpus")
                        if not isinstance(raw_actual, list):
                            continue
                        actual_gpus = []
                        for x in raw_actual:
                            if isinstance(x, bool) or not isinstance(x, int)                                     or x < 0 or x not in gpus:
                                raise ValueError("actual_gpus 非法")
                            if x not in actual_gpus:
                                actual_gpus.append(x)
                        actual_gpus.sort()
                        if n_loaded and actual_gpus != gpus:
                            continue
                        adopt_flag = item.get("placement_adopt")
                        center_flag = item.get("center_placement")
                        if adopt_flag != 1 or center_flag != 1:
                            continue
                    except Exception:
                        continue
                    worker_count = w_cnt
                    active = n_active
                    pending = n_queue
                    oldest_wait_s = round(float(n_old), 3)
                    loaded = n_loaded
                    available = bool(n_avail and not stopping)
            entry = {
                "model": model, "group_id": gid,
                "active": int(active), "queue": int(pending),
                "oldest_wait_s": float(oldest_wait_s),
                "workers": int(worker_count),
                "available": bool(available),
                "loaded": bool(loaded),
                "actual_gpus": list(actual_gpus),
                "placement_adopt": 1, "center_placement": 1,
            }
            # 自身至少保证严格 §12.4 形状；不合法则不上报该组
            if placement.parse_model_heartbeat(entry) is not None:
                out.append(entry)
    out.sort(key=lambda e: (e["model"], e["group_id"]))
    return out


def _node_obs_img_models(domain, sched_targets=None, deadline=None, clock=None):
    """按本地配置不可变组生成 IMG/VID 的 §12.4 模型级心跳（只读、不伪造）。

    - 冷节点同样上报 available=true、active/queue=0 与双能力标志；
    - active/queue/oldest_wait_s 只取实时 queue_sched 快照（真实排队/执行），
      不从 `_IMG_GROUPS` 租约账本推算；
    - loaded/actual_gpus 只反映真实驻留服务：共享 BFF 同一时刻只驻留一个
      直连服务或 ComfyUI，账本里并存的多个 resident/active 组不得冒充并行
      运行；实例池（Tela/k6）按真实存活槽位的用卡归属到对应组卡；
    - 实际用卡未知或与组卡不一致时如实上报 loaded=false/actual_gpus=[]。
    """
    dom = str(domain or "").upper()
    if dom not in ("IMG", "VID"):
        return []
    try:
        cfg = _cluster_local_server_cfg()
    except Exception:
        return []
    dcfg = (cfg.get("domains") or {}).get(dom) if isinstance(cfg, dict) else None
    if not isinstance(dcfg, dict) or dcfg.get("enabled") is not True:
        return []
    try:
        eff_rows = placement.effective_models(cfg, dom)
    except Exception:
        return []
    targets = sched_targets if isinstance(sched_targets, dict) else {}
    with _IMG_GROUPS_LOCK:
        ledger = [copy.deepcopy(e) for e in _IMG_GROUPS.values()
                  if isinstance(e, dict)]
    with _cond:
        loaded_svc = _state.get("loaded")
    alive_cache = {}

    def _alive(svc_key):
        key = str(svc_key)
        if key not in alive_cache:
            try:
                alive_cache[key] = bool(_svc_alive_cached(key))
            except Exception:
                alive_cache[key] = False
        return alive_cache[key]

    with _SERVICE_GPUS_LOCK:
        svc_gpus = {}
        for key, val in _SERVICE_GPUS.items():
            try:
                svc_gpus[key] = sorted(int(g) for g in (val or []))
            except (TypeError, ValueError):
                svc_gpus[key] = None
    comfy_loaded_model = None
    comfy_gpus = []
    comfy_model = _comfy_state.get("model")
    comfy_conf = _comfy_state.get("confirmed_model")
    if (isinstance(comfy_conf, str) and comfy_conf
            and comfy_conf == comfy_model):
        timeout = 2.0
        if deadline is not None:
            clock = clock or time.monotonic
            remaining = deadline - clock()
            if remaining <= 0:
                timeout = 0.0
            else:
                timeout = min(timeout, remaining)
        alive = False
        if timeout > 0:
            try:
                alive = bool(_comfy_running(timeout=timeout))
            except Exception:
                alive = False
        if alive:
            try:
                vis = sorted(set(int(g) for g in _comfy_visible_gpus()))
            except Exception:
                vis = []
            if vis:
                comfy_loaded_model = comfy_conf
                comfy_gpus = vis

    def _model_queue(model):
        active = 0
        waiting = 0
        oldest_values = []
        for target, node in targets.items():
            if not isinstance(target, str):
                continue
            if not (target.startswith("direct:")
                    or target.startswith("comfy:")):
                continue
            if target.split(":", 1)[1] != model:
                continue
            if not isinstance(node, dict):
                raise ValueError(f"调度目标快照不是对象: {target}")
            active += _node_obs_nonneg_int(node.get("active"),
                                           target + ".active")
            node_waiting = _node_obs_nonneg_int(node.get("waiting"),
                                                 target + ".waiting")
            waiting += node_waiting
            oldest = _node_obs_oldest_wait(node.get("oldest_wait_s"),
                                            target + ".oldest_wait_s")
            if node_waiting:
                oldest_values.append(oldest)
        oldest_wait = (_node_obs_oldest_max(oldest_values, waiting)
                       if waiting else 0.0)
        return active, waiting, float(oldest_wait)

    def _group_runtime(model, gpus):
        spec = MODELS.get(model) or {}
        pool = _IMG_POOL_SERVICES.get(model)
        if pool:
            # 实例池：每个槽位独立服务，按真实存活实例的用卡匹配该组
            for slot in pool:
                if not _alive(slot):
                    continue
                cur = svc_gpus.get(slot)
                if cur is not None and cur == gpus:
                    return True, list(cur)
        else:
            svc_key = spec.get("svc")
            if svc_key and svc_key != "comfy":
                if loaded_svc == svc_key and _alive(svc_key):
                    cur = svc_gpus.get(svc_key)
                    if cur is not None and cur == gpus:
                        return True, list(cur)
        if comfy_loaded_model == model and comfy_gpus == gpus:
            return True, list(comfy_gpus)
        return False, []

    out = []
    for row in eff_rows:
        if not isinstance(row, dict) or row.get("enabled") is not True:
            continue
        model = row.get("model")
        if model not in MODELS:
            continue
        if model not in _CLUSTER_MODEL_DOMAINS.get(dom, ()):
            continue
        try:
            groups = placement.group_candidates(cfg, dom, model, None)
        except Exception:
            groups = []
        if not groups:
            continue
        try:
            active_total, queue_total, oldest_total = _model_queue(model)
        except Exception:
            continue
        for g in groups:
            if not isinstance(g, dict):
                continue
            gid = g.get("group_id")
            if not isinstance(gid, str) or not gid:
                continue
            try:
                gpus = sorted(set(int(x) for x in (g.get("gpus") or [])))
                workers = int(g.get("workers") or 0)
            except (TypeError, ValueError):
                continue
            if not gpus or workers <= 0:
                continue
            matches = [e for e in ledger
                       if e.get("model") == model
                       and e.get("group_id") == gid]
            orphan_block = any(bool(e.get("orphan_only"))
                               for e in matches)
            stopping = bool(matches) and (
                all(bool(e.get("stopping") or e.get("releasing"))
                    for e in matches)
                or orphan_block)
            loaded, actual = _group_runtime(model, gpus)
            entry = {
                "model": model,
                "group_id": gid,
                "active": int(active_total if loaded else 0),
                "queue": int(queue_total),
                "oldest_wait_s": round(float(oldest_total), 3),
                "workers": int(workers),
                "available": bool(not stopping),
                "loaded": bool(loaded),
                "actual_gpus": list(actual),
                "placement_adopt": 1,
                "center_placement": 1,
            }
            if placement.parse_model_heartbeat(entry) is not None:
                out.append(entry)
    out.sort(key=lambda e: (e["model"], e["group_id"]))
    return out


def _node_obs_asr_models(queue_snap=None, *, gateway_models=None,
                         gateway_detail=None, deadline=None, clock=None):
    """按本地有效 ASR 配置不可变组生成 §12.4 模型级心跳（只读、不伪造）。

    - 冷节点（网关可达且配置组存在）也上报 available=true、active/queue=0、
      loaded=false、actual_gpus=[] 与双能力标志；
    - active/queue/oldest_wait_s 来自 ASR 网关 /api/queue；queue 为模型级
      共享值，active 仅在组真实已加载（完整 worker 集）时上报；
    - loaded/actual_gpus 来自网关真实 worker 状态（/api/models 与
      /api/status/detail），按实际加载 worker 的 GPU 归属到对应组；实际 GPU
      不在组卡或与组卡不符时不得声称已加载；
    - 网关状态/队列快照缺失、非法或 oldest 缺测时跳过对应模型/全部模型，
      不伪造 0、不把缺测当多机就绪。
    """
    try:
        cfg = _cluster_local_server_cfg()
    except Exception:
        return []
    dcfg = ((cfg.get("domains") or {}).get("ASR")
            if isinstance(cfg, dict) else None)
    if not isinstance(dcfg, dict) or dcfg.get("enabled") is not True:
        return []
    try:
        eff_rows = placement.effective_models(cfg, "ASR")
    except Exception:
        return []
    model_groups = []
    for row in eff_rows:
        if not isinstance(row, dict) or row.get("enabled") is not True:
            continue
        model = row.get("model")
        if model not in ASR_CFG_MODELS:
            continue
        try:
            groups = placement.group_candidates(cfg, "ASR", model, None)
        except Exception:
            groups = []
        valid = []
        for g in groups:
            if not isinstance(g, dict):
                continue
            gid = g.get("group_id")
            if not isinstance(gid, str) or not gid:
                continue
            try:
                gpus = sorted(set(int(x) for x in (g.get("gpus") or [])))
                workers = int(g.get("workers") or 0)
            except (TypeError, ValueError):
                continue
            if not gpus or workers <= 0:
                continue
            valid.append((gid, gpus, workers))
        if valid:
            model_groups.append((model, valid, _asr_row_pool_gpus(row)))
    if not model_groups:
        return []
    if not isinstance(queue_snap, dict):
        return []
    try:
        _node_obs_asr_payload(queue_snap)
    except Exception:
        return []
    targets = queue_snap.get("targets")
    if not isinstance(targets, dict):
        return []
    stats = {}
    for target, node in targets.items():
        if not isinstance(target, str):
            return []
        if not target.startswith("asr:"):
            continue
        mname = target[len("asr:"):]
        if not mname or not isinstance(node, dict):
            return []
        try:
            active = _node_obs_nonneg_int(node.get("active"),
                                          target + ".active")
            waiting = _node_obs_nonneg_int(node.get("waiting"),
                                           target + ".waiting")
            oldest = _node_obs_oldest_wait(
                node.get("oldest_wait_s"), target + ".oldest_wait_s")
        except Exception:
            return []
        stats[mname] = {"active": active, "waiting": waiting,
                        "oldest": oldest}
    clock = clock or time.monotonic

    def _timeout():
        if deadline is None:
            return 2.0
        rem = deadline - clock()
        if not math.isfinite(rem) or rem <= 0:
            return 0.0
        return min(2.0, float(rem))

    if gateway_models is None:
        t = _timeout()
        if t <= 0:
            return []
        gateway_models = _asr_gateway_models_snapshot(timeout=t)
    if gateway_detail is None:
        t = _timeout()
        if t <= 0:
            return []
        gateway_detail = _asr_gateway_detail_snapshot(timeout=t)
    if (not isinstance(gateway_models, dict)
            or gateway_models.get("ok") is not True):
        return []
    gm_models = gateway_models.get("models")
    if not isinstance(gm_models, dict):
        return []
    if (not isinstance(gateway_detail, dict)
            or gateway_detail.get("ok") is not True):
        return []
    dm_models = gateway_detail.get("models")
    if not isinstance(dm_models, dict):
        return []
    with _ASR_GROUPS_LOCK:
        ledger = [copy.deepcopy(e) for e in _ASR_GROUPS.values()
                  if isinstance(e, dict)]
    out = []
    for model, groups, pool_gpus in model_groups:
        mrow = gm_models.get(model)
        if not isinstance(mrow, dict):
            continue
        available_field = mrow.get("available")
        if not isinstance(available_field, bool):
            continue
        m_workers = mrow.get("workers")
        if not isinstance(m_workers, list) or not m_workers:
            continue
        workers_ok = True
        for w in m_workers:
            if not isinstance(w, dict):
                workers_ok = False
                break
            wg = w.get("gpus")
            alive = w.get("alive")
            if (not isinstance(wg, list) or not wg
                    or any(isinstance(g, bool) or not isinstance(g, int)
                           or g < 0 for g in wg)
                    or not isinstance(alive, bool)):
                workers_ok = False
                break
        if not workers_ok:
            continue
        loaded_field = mrow.get("loaded")
        if (isinstance(loaded_field, bool)
                or not isinstance(loaded_field, int) or loaded_field < 0):
            continue
        drow = dm_models.get(model)
        if not isinstance(drow, list):
            continue
        loaded_units = []
        detail_ok = True
        for item in drow:
            if not isinstance(item, dict):
                detail_ok = False
                break
            ig = item.get("gpus")
            if (not isinstance(ig, list) or not ig
                    or any(isinstance(g, bool) or not isinstance(g, int)
                           or g < 0 for g in ig)):
                detail_ok = False
                break
            loaded_units.append(tuple(sorted(set(ig))))
        if not detail_ok:
            continue
        if int(loaded_field) != len(loaded_units):
            # 网关 /api/models loaded 与 /api/status/detail 实际加载 worker 数
            # 不一致：测量不完整，缺测不多机
            continue
        loaded_gpus_all = set()
        for u in loaded_units:
            loaded_gpus_all.update(u)
        st = stats.get(model, {"active": 0, "waiting": 0, "oldest": None})
        waiting = int(st.get("waiting") or 0)
        if waiting > 0:
            oldest = st.get("oldest")
            if oldest is None:
                continue
            oldest_val = float(oldest)
        else:
            oldest_val = 0.0
        pool_set = set(pool_gpus or ())
        for gid, gpus, workers in groups:
            gset = set(gpus)
            servable = bool(pool_set) and gset == pool_set
            matching = [u for u in loaded_units if u and set(u) <= gset]
            actual = set()
            for u in matching:
                actual.update(u)
            loaded = bool(
                servable and loaded_gpus_all == gset
                and len(matching) >= workers and actual == gset)
            actual_out = (sorted(actual)
                          if loaded_gpus_all == gset and actual else [])
            if not servable:
                # 多卡配置上的单卡/子集组无法由网关单独加载：不可放置且不得
                # 声称已加载/占用组卡
                loaded = False
                actual_out = []
            matches = [e for e in ledger
                       if e.get("model") == model
                       and e.get("group_id") == gid]
            orphan_block = any(bool(e.get("orphan_only")) for e in matches)
            stopping = orphan_block or (bool(matches) and all(
                bool(e.get("stopping") or e.get("releasing")
                     or e.get("accepting") is False)
                for e in matches))
            available = bool(available_field and not stopping and servable)
            entry = {
                "model": model,
                "group_id": gid,
                "active": (int(st.get("active") or 0)
                           if loaded and servable else 0),
                "queue": int(waiting),
                "oldest_wait_s": round(oldest_val, 3),
                "workers": int(workers),
                "available": available,
                "loaded": bool(loaded),
                "actual_gpus": actual_out,
                "placement_adopt": 1,
                "center_placement": 1,
            }
            if placement.parse_model_heartbeat(entry) is not None:
                out.append(entry)
    out.sort(key=lambda e: (e["model"], e["group_id"]))
    return out


def _node_obs_loaded_models(domain, deadline=None, clock=None):
    """只从现有快照映射已驻留模型；直连需健康确认，ComfyUI 需存活+加载确认。"""
    models = []
    with _cond:
        loaded_svc = _state.get("loaded")
    if domain == "IMG":
        if (loaded_svc and _svc_alive_cached(loaded_svc)
                and _domain_for_target("direct:" + str(loaded_svc)) == "IMG"):
            for mk, spec in MODELS.items():
                if (spec.get("svc") == loaded_svc
                        and not spec.get("comfy_only")
                        and _domain_for_target("direct:" + mk) == "IMG"):
                    models.append(mk)
        if models:
            return sorted(set(str(m) for m in models))
        # 直连未确认存活时才看 ComfyUI，避免同时报旧 Comfy 模型或重复
        return sorted(set(_node_obs_comfy_loaded(deadline, clock)))
    elif domain == "VID":
        if (loaded_svc and _svc_alive_cached(loaded_svc)
                and _domain_for_target("direct:" + str(loaded_svc)) == "VID"):
            for mk, spec in MODELS.items():
                if (spec.get("svc") == loaded_svc
                        and _domain_for_target("direct:" + mk) == "VID"):
                    models.append(mk)
            if str(loaded_svc) == "h3v2":
                models.append("h3v")
            if str(loaded_svc).startswith("k6"):
                models.append("k6")
    return sorted(set(str(m) for m in models))


def _node_sched_targets():
    if _sched is None:
        return None
    snap = _sched.snapshot()
    if not isinstance(snap, dict):
        raise ValueError("调度快照不是对象")
    targets = snap.get("targets")
    if not isinstance(targets, dict):
        raise ValueError("调度快照缺少 targets")
    return targets


def _node_obs_target_domain(target):
    """只认调度器中的 IMG/VID 图像目标；tts/asr/未知目标不混入。"""
    if not isinstance(target, str):
        return None
    if not target.startswith(("direct:", "comfy:")):
        return None
    dom = _domain_for_target(target)
    return dom if dom in ("IMG", "VID") else None


def _node_obs_from_targets(domain, targets, deadline=None, clock=None):
    active = 0
    waiting = 0
    oldest_values = []
    for target, node in targets.items():
        if not isinstance(target, str):
            raise ValueError("调度目标名不是字符串")
        if _node_obs_target_domain(target) != domain:
            continue
        if not isinstance(node, dict):
            raise ValueError("调度目标快照不是对象")
        active += _node_obs_nonneg_int(node.get("active"),
                                       target + ".active")
        node_waiting = _node_obs_nonneg_int(node.get("waiting"),
                                            target + ".waiting")
        waiting += node_waiting
        oldest = _node_obs_oldest_wait(
            node.get("oldest_wait_s"), target + ".oldest_wait_s")
        if node_waiting:
            oldest_values.append(oldest)
    return {
        "domain": domain,
        "lease_id": "",
        "epoch": 0,
        "active_jobs": active,
        "queue_depth": waiting,
        "loaded_models": _node_obs_loaded_models(domain, deadline, clock),
        "gpu_usage": {},
        "oldest_wait_s": _node_obs_oldest_max(oldest_values, waiting),
    }


def _node_obs_enabled_img_vid_domains():
    """从本机只读 shapes 取已启用的 IMG/VID 域；不修改配置、不做控制。"""
    cfg = _cluster_local_server_cfg()
    shapes = _cluster_domain_shapes(cfg)
    enabled = set()
    for shape in shapes or []:
        if not isinstance(shape, dict):
            continue
        sid = shape.get("server_id")
        if sid not in (None, "", "local"):
            continue
        dom = str(shape.get("domain") or "").upper()
        if dom in ("IMG", "VID") and bool(shape.get("enabled")):
            enabled.add(dom)
    return enabled


def _node_domain_observation(deadline=None, clock=None):
    """仅返回有可靠来源的域观测（P0b：IMG/VID/ASR/TTS/OCR/PADDLEOCR）。

    IMG/VID 仅在本机只读 shapes 中对应域存在且 enabled 时上报（取自本地
    queue_sched 快照）；缺失/禁用跳过，不伪造 0。ASR 只读读取 ASR 网关
    /api/queue，映射 active/waiting（含 loading_total）与 hot 已加载模型。
    TTS 由只读统一适配器组合本地 _sched tts target、租约等待、加载 active、
    异步 synth 任务、网关 targets/loading 与本地/网关 Qwen 去重；本地 sched
    或网关快照不可达/结构或字段非法时跳过 TTS、不伪造 0。OCR/PADDLEOCR 只读
    读取各自网关 GET /health：OCR 映射 serving/waiting（loaded_models 无可靠
    模型名固定 []）；PADDLEOCR 要求 controller.ok 且 engines_state=="known"，
    engines ready 名映射 loaded_models，控制器不可达/unknown 跳过、不伪造 0。
    网关不可达/非 200/非法 JSON/结构或字段非法时跳过对应域；单域采集或解析
    异常仅跳过该域。本函数只读，不改变队列/模型/租约/路由。
    """
    clock = clock or time.monotonic
    out = []
    try:
        enabled_domains = _node_obs_enabled_img_vid_domains()
    except Exception as e:
        enabled_domains = set()
        _cluster_hb_warn(
            f"节点域观测跳过 IMG/VID: 形状读取失败 {type(e).__name__}: "
            f"{str(e)[:120]}")
    sched_targets = None
    sched_error = None
    if enabled_domains:
        try:
            sched_targets = _node_sched_targets()
        except Exception as e:
            sched_error = e
    if sched_targets is not None:
        for domain in ("IMG", "VID"):
            if domain not in enabled_domains:
                continue
            try:
                payload = _node_obs_from_targets(
                    domain, sched_targets, deadline=deadline, clock=clock)
                payload["models"] = _node_obs_img_models(
                    domain, sched_targets=sched_targets,
                    deadline=deadline, clock=clock)
                out.append(payload)
            except Exception as e:
                _cluster_hb_warn(
                    f"节点域观测跳过 {domain}: {type(e).__name__}: "
                    f"{str(e)[:120]}")
    elif sched_error is not None:
        _cluster_hb_warn(
            f"节点域观测跳过 IMG/VID: {type(sched_error).__name__}: "
            f"{str(sched_error)[:120]}")
    # ASR：只读网关队列快照；与 IMG/VID 单域隔离，失败跳过不伪造 0
    try:
        timeout = 2.0
        if deadline is not None:
            remaining = deadline - clock()
            if remaining <= 0:
                raise ValueError("心跳 deadline 已过，跳过 ASR 网关快照")
            timeout = min(timeout, remaining)
        snap = _asr_queue_snapshot(timeout=timeout)
        if snap is None:
            raise ValueError("ASR 网关队列快照不可达或响应非法")
        payload = _node_obs_asr_payload(snap)
        payload["models"] = _node_obs_asr_models(
            queue_snap=snap, deadline=deadline, clock=clock)
        out.append(payload)
    except Exception as e:
        _cluster_hb_warn(
            f"节点域观测跳过 ASR: {type(e).__name__}: {str(e)[:120]}")
    # TTS：只读统一适配器；与 IMG/VID/ASR 单域隔离，失败跳过不伪造 0
    try:
        tts_ctx = {}
        payload = _node_obs_tts_payload(
            deadline=deadline, clock=clock, sched_targets=sched_targets,
            sched_error=sched_error, _obs_ctx=tts_ctx)
        if payload is not None:
            payload["models"] = _node_obs_tts_models(
                tts_ctx.get("gateway_snap"))
            out.append(payload)
    except Exception as e:
        _cluster_hb_warn(
            f"节点域观测跳过 TTS: {type(e).__name__}: {str(e)[:120]}")
    # OCR / PADDLEOCR：只读网关 /health；各自独立 try/except，单域失败跳过
    for domain, base_url, convert in (
            ("OCR", OCR_GATEWAY_URL, _node_obs_ocr_payload),
            ("PADDLEOCR", PADDLEOCR_GATEWAY_URL,
             _node_obs_paddle_payload)):
        try:
            timeout = 2.0
            if deadline is not None:
                remaining = deadline - clock()
                if remaining <= 0:
                    raise ValueError(
                        f"心跳 deadline 已过，跳过 {domain} 网关健康快照")
                timeout = min(timeout, remaining)
            health = _gateway_health_snapshot(base_url, timeout)
            if health is None:
                raise ValueError(
                    f"{domain} 网关 health 不可达或响应非法")
            out.append(convert(health))
        except Exception as e:
            _cluster_hb_warn(
                f"节点域观测跳过 {domain}: {type(e).__name__}: "
                f"{str(e)[:120]}")
    return out


def _cluster_heartbeat_once(deadline=None, clock=None):
    """被动发送一轮域心跳；网络/鉴权/中心故障只限频记录，不抛出、不控制。"""
    clock = clock or time.monotonic
    try:
        _asr_rearm_releasing_groups()
    except Exception:
        logger.warning("ASR 组释放重入失败", exc_info=True)
    for payload in _node_domain_observation(deadline=deadline, clock=clock):
        timeout = _CLUSTER_HB_POST_TIMEOUT_S
        if deadline is not None:
            remaining = deadline - clock()
            if remaining <= 0:
                break
            timeout = min(timeout, remaining)
        dom = payload.get("domain") if isinstance(payload, dict) else "?"
        try:
            _center_lease_post("/api/cluster/lease/heartbeat", payload,
                               timeout=timeout)
        except urllib.error.HTTPError as e:
            _cluster_hb_warn(f"节点心跳失败 domain={dom}: HTTP {e.code}")
        except Exception as e:
            _cluster_hb_warn(
                f"节点心跳失败 domain={dom}: {type(e).__name__}: "
                f"{str(e)[:120]}")


def _cluster_heartbeat_loop(clock=None, sleep=None):
    """独立被动守护循环：5s 目标节拍；单轮含采集/发送均受 deadline 约束。"""
    if APP_ROLE != "node":
        return
    clock = clock or time.monotonic
    sleep = sleep or time.sleep
    while True:
        start = clock()
        deadline = start + _CLUSTER_HB_CYCLE_BUDGET_S
        try:
            _cluster_heartbeat_once(deadline=deadline, clock=clock)
        except Exception as e:
            _cluster_hb_warn(
                f"节点心跳循环异常: {type(e).__name__}: {str(e)[:120]}")
        elapsed = clock() - start
        delay = _CLUSTER_HB_INTERVAL_S - elapsed
        sleep(delay if delay > 0 else 0.0)


def _cluster_heartbeat_start():
    """仅 node 角色启动被动心跳线程（幂等）。"""
    if APP_ROLE != "node":
        return
    with _CLUSTER_HB_START_LOCK:
        t = _CLUSTER_HB_THREAD.get("t")
        if t is not None and t.is_alive():
            return
        t = threading.Thread(target=_cluster_heartbeat_loop, daemon=True,
                             name="cluster-heartbeat")
        _CLUSTER_HB_THREAD["t"] = t
        t.start()


# ---- 中心配置下拉（node pull） ----
CLUSTER_CONFIG_PULL = os.environ.get("CLUSTER_CONFIG_PULL", "0").strip().lower() \
    in ("1", "true", "yes", "on")
try:
    CLUSTER_CONFIG_TTL_S = max(10, min(3600, int(
        os.environ.get("CLUSTER_CONFIG_TTL_S", "60"))))
except (TypeError, ValueError):
    CLUSTER_CONFIG_TTL_S = 60
CLUSTER_CONFIG_CACHE = os.path.join(RUN_DIR, "cluster-config.json")

_CLUSTER_CFG = {"epoch": "", "revision": 0, "applied_at": 0.0,
                "server_id": "",
                "last_try": 0.0, "last_error": "", "pending_restart": [],
                "pending_revisions": {}, "pending_applied_at": {},
                "pending_ready_instances": {}, "retry_pending": False,
                "snapshot": None, "loaded": False}
_CLUSTER_CFG_LOCK = threading.RLock()


def _cluster_cfg_cache_load():
    try:
        with open(CLUSTER_CONFIG_CACHE, encoding="utf-8") as f:
            d = json.load(f)
        ap = d.get("applied") if isinstance(d, dict) else None
        if isinstance(ap, dict):
            rev = int(ap.get("revision") or 0)
            pending = []
            for item in ap.get("pending_restart") or []:
                domains = ("IMG", "VID") if item == "IMG/VID" else (str(item),)
                for dom in domains:
                    # ASR 由网关在下次请求重读，不需要永久待重启标记。
                    if dom != "ASR" and dom and dom not in pending:
                        pending.append(dom)
            pending_revisions = {}
            raw_revisions = ap.get("pending_revisions")
            if isinstance(raw_revisions, dict):
                for dom in pending:
                    try:
                        pending_revisions[dom] = int(raw_revisions.get(dom))
                    except (TypeError, ValueError):
                        pass
            for dom in pending:
                if pending_revisions.get(dom) is None:
                    pending_revisions[dom] = rev
            applied_at = float(ap.get("applied_at") or 0)
            raw_applied_at = ap.get("pending_applied_at")
            pending_applied_at = {}
            for dom in pending:
                raw_value = (raw_applied_at.get(dom)
                             if isinstance(raw_applied_at, dict) else None)
                try:
                    pending_applied_at[dom] = float(
                        applied_at if raw_value is None else raw_value)
                except (TypeError, ValueError):
                    pending_applied_at[dom] = 0.0
            with _CLUSTER_CFG_LOCK:
                cached_sid = d.get("server_id")
                if (isinstance(cached_sid, str) and cached_sid
                        and _SERVER_ID_RE.fullmatch(cached_sid)):
                    _CLUSTER_CFG["server_id"] = cached_sid
                _CLUSTER_CFG["epoch"] = str(ap.get("epoch") or "")
                _CLUSTER_CFG["revision"] = rev
                _CLUSTER_CFG["applied_at"] = applied_at
                _CLUSTER_CFG["pending_restart"] = pending
                _CLUSTER_CFG["pending_revisions"] = pending_revisions
                _CLUSTER_CFG["pending_applied_at"] = pending_applied_at
                # 实例级 ready 只对本进程内的代次确认有效，重启后必须重验。
                _CLUSTER_CFG["pending_ready_instances"] = {}
                _CLUSTER_CFG["last_error"] = str(ap.get("last_error") or "")[:200]
                _CLUSTER_CFG["retry_pending"] = bool(ap.get(
                    "retry_pending", "TTS" in pending))
                snap = d.get("snapshot")
                _CLUSTER_CFG["snapshot"] = (copy.deepcopy(snap)
                                             if isinstance(snap, dict) else None)
                _CLUSTER_CFG["loaded"] = True
    except OSError:
        pass
    except Exception as e:
        logger.warning(f"读取 cluster-config 缓存失败：{e}")


def _cluster_cfg_cache_save(snapshot=None):
    try:
        with _CLUSTER_CFG_LOCK:
            if snapshot is not None:
                _CLUSTER_CFG["snapshot"] = copy.deepcopy(snapshot)
            pending = list(_CLUSTER_CFG["pending_restart"])
            pending_revisions = {
                dom: int((_CLUSTER_CFG.get("pending_revisions") or {}).get(dom))
                for dom in pending
                if (_CLUSTER_CFG.get("pending_revisions") or {}).get(dom) is not None
            }
            pending_applied_at = {}
            for dom in pending:
                try:
                    value = float((_CLUSTER_CFG.get("pending_applied_at") or {}).get(dom))
                    pending_applied_at[dom] = value if math.isfinite(value) else 0.0
                except (TypeError, ValueError):
                    pending_applied_at[dom] = 0.0
            data = {"server_id": _CLUSTER_CFG.get("server_id") or "",
                    "applied": {
                "epoch": _CLUSTER_CFG["epoch"],
                "revision": _CLUSTER_CFG["revision"],
                "applied_at": _CLUSTER_CFG["applied_at"],
                "pending_restart": pending,
                "pending_revisions": pending_revisions,
                "pending_applied_at": pending_applied_at,
                "last_error": _CLUSTER_CFG["last_error"],
                "retry_pending": bool(_CLUSTER_CFG.get("retry_pending")),
            }, "snapshot": copy.deepcopy(_CLUSTER_CFG.get("snapshot"))}
        tmp = (f"{CLUSTER_CONFIG_CACHE}.{os.getpid()}."
               f"{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, CLUSTER_CONFIG_CACHE)
    except Exception as e:
        logger.warning(f"写 cluster-config 缓存失败：{e}")


def _cluster_cfg_service_domain(svc_key):
    if svc_key in ("h3v", "h3v2", "h3ray", "k6", "k6b", "k6c", "k6d"):
        return "VID"
    if svc_key in _CLUSTER_MODEL_DOMAINS["IMG"]:
        return "IMG"
    return None


def _cluster_cfg_required_instances(domain, svc_key):
    if domain == "VID" and svc_key in ("k6", "k6b", "k6c", "k6d"):
        return list(_k6_pool_services())
    if domain == "VID" and svc_key in ("h3v", "h3v2"):
        return list(_tela_pool_services())
    return [svc_key] if svc_key else []


def _cluster_cfg_mark_ready(domain, epoch, revision, svc_key=None):
    """同域同代次就绪；VID 池必须本次要求的实例全部确认后才清 pending。"""
    if not domain or revision is None:
        return
    required = _cluster_cfg_required_instances(domain, svc_key)
    with _CLUSTER_CFG_LOCK:
        revisions = dict(_CLUSTER_CFG.get("pending_revisions") or {})
        if (str(_CLUSTER_CFG.get("epoch") or "") != epoch
                or revisions.get(domain) != revision):
            return
        progress_map = dict(_CLUSTER_CFG.get("pending_ready_instances") or {})
        if required and svc_key not in required:
            return
        if len(required) > 1:
            if svc_key not in required:
                return
            progress = progress_map.get(domain) or {}
            if (str(progress.get("epoch") or "") != epoch
                    or progress.get("revision") != revision
                    or list(progress.get("required") or []) != required):
                progress = {"epoch": epoch, "revision": revision,
                            "required": required, "ready": []}
            ready = set(progress.get("ready") or [])
            ready.add(svc_key)
            progress["ready"] = sorted(ready)
            progress_map[domain] = progress
            _CLUSTER_CFG["pending_ready_instances"] = progress_map
            if not set(required).issubset(ready):
                return
        progress_map.pop(domain, None)
        _CLUSTER_CFG["pending_ready_instances"] = progress_map
        revisions.pop(domain, None)
        _CLUSTER_CFG["pending_revisions"] = revisions
        applied_at = dict(_CLUSTER_CFG.get("pending_applied_at") or {})
        applied_at.pop(domain, None)
        _CLUSTER_CFG["pending_applied_at"] = applied_at
        _CLUSTER_CFG["pending_restart"] = [
            item for item in (_CLUSTER_CFG.get("pending_restart") or [])
            if item != domain]
    _cluster_cfg_cache_save()


def _cluster_cfg_allowed_gpus():
    try:
        local = sorted({int(g) for g in _gpu_indices()})
    except Exception:
        local = []
    if not local:
        raise ValueError("本机探测不到可用 GPU")
    return local


def _cluster_cfg_validate(domains):
    """校验中心下发的域表（节点独立校验，非法整域拒绝）。"""
    if not isinstance(domains, dict):
        raise ValueError("domains 需为对象")
    out = {}
    allowed = None
    for k, v in domains.items():
        if k in ("OCR", "PADDLEOCR"):
            if not isinstance(v, dict):
                raise ValueError(f"{k}: 域配置需为对象")
            item = {"enabled": bool(v.get("enabled", True))}
            if "api_store" in v:
                item["api_store"] = bool(v.get("api_store"))
            if "timeout_s" in v:
                try:
                    tv = int(v.get("timeout_s") or 0)
                except (TypeError, ValueError):
                    raise ValueError("timeout_s 需为 0~14400")
                if not 0 <= tv <= 14400:
                    raise ValueError("timeout_s 需为 0~14400")
                item["timeout_s"] = tv
            if isinstance(v.get("models"), dict):
                raw_models = v.get("models")
                if raw_models:
                    if allowed is None:
                        allowed = _cluster_cfg_allowed_gpus()
                    try:
                        item["models"] = _clean_cluster_ocr_models(
                            k, raw_models, allowed)
                    except HTTPException as e:
                        raise ValueError(str(e.detail))
                else:
                    item["models"] = {}
            out[k] = item
            continue
        if k not in _CLUSTER_MODEL_DOMAINS:
            raise ValueError(f"未知域 {k}")
        if not isinstance(v, dict):
            raise ValueError(f"{k}: 域配置需为对象")
        models = v.get("models") or {}
        if not isinstance(models, dict):
            raise ValueError(f"{k}: models 需为对象")
        if allowed is None:
            allowed = _cluster_cfg_allowed_gpus()
        for m in models:
            if m not in _CLUSTER_MODEL_DOMAINS[k]:
                raise ValueError(f"{k}: 不支持的模型 {m}")
        fb = str(v.get("fallback") or "").strip()
        if fb:
            if k == "VID" or fb not in _CLUSTER_MODEL_DOMAINS[k]:
                raise ValueError(f"{k}: 兜底模型 {fb} 不合法")
        try:
            if k in ("IMG", "VID"):
                clean = _clean_img_models(models, allowed_gpus=allowed)
                for m, cfg in models.items():
                    if (cfg or {}).get("gpus") and m not in clean:
                        raise ValueError(f"{k}.{m}: GPU 不在受管范围")
                out[k] = {"enabled": bool(v.get("enabled", True)),
                          "models": clean, "fallback": fb}
            elif k == "TTS":
                clean = _clean_tts_models(models, allowed_gpus=allowed,
                                          base={})
                for m, cfg in models.items():
                    if ((cfg or {}).get("gpus")
                            and not (clean.get(m) or {}).get("gpus")):
                        raise ValueError(f"TTS.{m}: GPU 不在受管范围")
                tw = v.get("tts_gpu_workers")
                if not isinstance(tw, dict):
                    raise ValueError("TTS: 缺少 tts_gpu_workers")
                if not tw and _cluster_models_have_gpu_config(clean):
                    raise ValueError("TTS 有模型 GPU 绑定时不能清空 tts_gpu_workers")
                tw = ({} if not tw else
                      _clean_tts_gpu_workers(tw, allowed_gpus=allowed))
                out[k] = {"enabled": bool(v.get("enabled", True)),
                          "models": clean, "tts_gpu_workers": tw,
                          "fallback": fb}
            else:
                clean = _clean_asr_models(models, allowed_gpus=allowed,
                                          base={})
                for m, cfg in models.items():
                    if ((cfg or {}).get("gpus")
                            and not (clean.get(m) or {}).get("gpus")):
                        raise ValueError(f"ASR.{m}: GPU 不在受管范围")
                out[k] = {"enabled": bool(v.get("enabled", True)),
                          "models": clean, "fallback": fb}
        except HTTPException as e:
            raise ValueError(str(e.detail))
    for k, item in out.items():
        if "api_store" in domains[k]:
            item["api_store"] = bool(domains[k].get("api_store"))
        if k == "IMG" and isinstance(domains[k].get("model_enabled"), dict):
            item["model_enabled"] = {
                mm: bool(mv) for mm, mv in domains[k]["model_enabled"].items()
                if mm in _MODEL_ENABLED_KEYS}
        if "retention_days" in domains[k]:
            try:
                rd = int(domains[k].get("retention_days") or 0)
            except (TypeError, ValueError):
                raise ValueError("retention_days 需为 0~365")
            if not 0 <= rd <= 365:
                raise ValueError("retention_days 需为 0~365")
            item["retention_days"] = rd
        if "timeout_s" in domains[k]:
            try:
                tv = int(domains[k].get("timeout_s") or 0)
            except (TypeError, ValueError):
                raise ValueError("timeout_s 需为 0~14400")
            if not 0 <= tv <= 14400:
                raise ValueError("timeout_s 需为 0~14400")
            item["timeout_s"] = tv
        if k == "VID" and "video_timeout_s" in domains[k]:
            try:
                vt = int(domains[k].get("video_timeout_s") or 0)
            except (TypeError, ValueError):
                raise ValueError("video_timeout_s 需为 0~14400")
            if not 0 <= vt <= 14400:
                raise ValueError("video_timeout_s 需为 0~14400")
            item["video_timeout_s"] = vt
    return out


def _cluster_cfg_apply(data):
    """应用一份中心快照；返回 applied/unchanged/error 文本。"""
    epoch = str(data.get("epoch") or "")[:64]
    try:
        rev = max(0, int(data.get("revision") or 0))
    except (TypeError, ValueError):
        raise ValueError("revision 非法")
    domains = data.get("domains") or {}
    unmanaged = set()
    if isinstance(domains, dict):
        unmanaged = {str(k) for k, v in domains.items()
                     if isinstance(v, dict) and v.get("managed") is False}
        if unmanaged:
            # 非受管域保留节点最后配置，只取消该中心域遗留的应用状态。
            domains = {k: v for k, v in domains.items()
                       if str(k) not in unmanaged}
    raw_sid = data.get("server_id")
    new_sid = (raw_sid if isinstance(raw_sid, str) and raw_sid
               and _SERVER_ID_RE.fullmatch(raw_sid) else None)
    sid_changed = False
    with _CLUSTER_CFG_LOCK:
        retry_tts = bool(_CLUSTER_CFG.get("retry_pending"))
        same_epoch = _CLUSTER_CFG["epoch"] == epoch
        retry_current = bool(
            retry_tts and same_epoch
            and rev == _CLUSTER_CFG["revision"]
            and data == _CLUSTER_CFG.get("snapshot"))
        unchanged = (same_epoch and rev <= _CLUSTER_CFG["revision"]
                     and not retry_current)
        old_sid = str(_CLUSTER_CFG.get("server_id") or "")
        if new_sid is not None and new_sid != old_sid:
            sid_changed = True
            if unchanged:
                # 升级/重启后 revision/epoch 未变也必须学习并落盘 server_id
                _CLUSTER_CFG["server_id"] = new_sid
        had_error = bool(_CLUSTER_CFG.get("last_error"))
        if unchanged and not retry_tts:
            _CLUSTER_CFG["last_error"] = ""
    if unchanged:
        if sid_changed or (had_error and not retry_tts):
            _cluster_cfg_cache_save()
        return "unchanged"
    cleaned = _cluster_cfg_validate(domains)
    changed = []
    with _SETTINGS_LOCK:
        # 回滚点是写入前置条件；复制失败必须保留现有内存和 settings 文件。
        if os.path.exists(SETTINGS_FILE):
            shutil.copy2(SETTINGS_FILE, SETTINGS_FILE + ".pullprev")
        old = {k: _settings.get(k) for k in
               ("img_models", "tts_models", "tts_gpu_workers", "asr_models",
                "ocr_models", "paddleocr_models",
                "img_fallback", "tts_fallback", "asr_fallback", "api_store",
                "video_timeout_s", "domain_timeouts",
                "domain_retention_days", "video_ttl_days", "model_enabled",
                "tts_enabled", "local_domains")}
        try:
            if "IMG" in cleaned or "VID" in cleaned:
                img = dict(_settings.get("img_models") or {})
                if "IMG" in cleaned:
                    for m in _CLUSTER_MODEL_DOMAINS["IMG"]:
                        img.pop(m, None)
                    img.update(cleaned["IMG"]["models"])
                if "VID" in cleaned:
                    for m in _CLUSTER_MODEL_DOMAINS["VID"]:
                        img.pop(m, None)
                    img.update(cleaned["VID"]["models"])
                _settings["img_models"] = img
                me = dict(_settings.get("model_enabled") or {})
                for dom in ("IMG", "VID"):
                    if dom not in cleaned:
                        continue
                    for model, cfg in (cleaned[dom].get("models") or {}).items():
                        if (isinstance(cfg, dict)
                                and isinstance(cfg.get("enabled"), bool)):
                            me[model] = bool(cfg["enabled"])
                if "IMG" in cleaned and isinstance(
                        cleaned["IMG"].get("model_enabled"), dict):
                    for model, enabled in cleaned["IMG"]["model_enabled"].items():
                        me[model] = bool(enabled)
                if me != (_settings.get("model_enabled") or {}):
                    _settings["model_enabled"] = me
                if "IMG" in cleaned:
                    changed.append("IMG")
                if "VID" in cleaned:
                    changed.append("VID")
            if "TTS" in cleaned:
                _settings["tts_enabled"] = bool(
                    cleaned["TTS"].get("enabled", True))
                # 节点本地字段（如 lora_reserve_base）中心不感知，按模型保留
                new_tts = dict(cleaned["TTS"]["models"])
                old_tts = _settings.get("tts_models") or {}
                for m, cfg in new_tts.items():
                    lr = (old_tts.get(m) or {}).get("lora_reserve_base")
                    if lr is not None and isinstance(cfg, dict):
                        cfg.setdefault("lora_reserve_base", lr)
                _settings["tts_models"] = new_tts
                _settings["tts_gpu_workers"] = cleaned["TTS"]["tts_gpu_workers"]
                changed.append("TTS")
            if "ASR" in cleaned:
                # models:{} = 清空覆盖，回到节点默认（空），不是“全部禁用”
                _settings["asr_models"] = (cleaned["ASR"]["models"]
                                           if cleaned["ASR"]["models"] else {})
                changed.append("ASR")
            if "OCR" in cleaned:
                if "models" in cleaned["OCR"]:
                    _settings["ocr_models"] = (
                        cleaned["OCR"].get("models")
                        if isinstance(cleaned["OCR"].get("models"), dict)
                        else {})
                changed.append("OCR")
            if "PADDLEOCR" in cleaned:
                if "models" in cleaned["PADDLEOCR"]:
                    _settings["paddleocr_models"] = (
                        cleaned["PADDLEOCR"].get("models")
                        if isinstance(cleaned["PADDLEOCR"].get("models"), dict)
                        else {})
                changed.append("PADDLEOCR")
            for dom, key in (("IMG", "img_fallback"),
                             ("TTS", "tts_fallback"),
                             ("ASR", "asr_fallback")):
                if dom in cleaned and "fallback" in cleaned[dom]:
                    fb = cleaned[dom]["fallback"]
                    if _settings.get(key) != fb:
                        _settings[key] = fb
            store = dict(_settings.get("api_store") or {})
            for dom, kind in (("IMG", "image"), ("VID", "video"),
                              ("TTS", "voice"), ("ASR", "asr"),
                              ("OCR", "ocr"), ("PADDLEOCR", "paddleocr")):
                if dom in cleaned and "api_store" in cleaned[dom]:
                    store[kind] = bool(cleaned[dom]["api_store"])
            if store != (_settings.get("api_store") or {}):
                _settings["api_store"] = store
            ld = dict(_settings.get("local_domains") or {})
            for dom, item in cleaned.items():
                if "enabled" in item:
                    ld[dom] = bool(item["enabled"])
            if ld != (_settings.get("local_domains") or {}):
                _settings["local_domains"] = ld
            rets = dict(_settings.get("domain_retention_days") or {})
            for dom, item in cleaned.items():
                if "retention_days" in item:
                    rets[dom] = int(item["retention_days"])
            if rets != (_settings.get("domain_retention_days") or {}):
                _settings["domain_retention_days"] = rets
            if "VID" in cleaned and "retention_days" in cleaned["VID"]:
                _settings["video_ttl_days"] = int(
                    cleaned["VID"]["retention_days"])
            if "VID" in cleaned and "video_timeout_s" in cleaned["VID"]:
                _settings["video_timeout_s"] = int(
                    cleaned["VID"]["video_timeout_s"])
            tos = dict(_settings.get("domain_timeouts") or {})
            for dom, item in cleaned.items():
                if "timeout_s" in item:
                    tos[dom] = int(item["timeout_s"])
            if tos != (_settings.get("domain_timeouts") or {}):
                _settings["domain_timeouts"] = tos
            if (cleaned or not unmanaged) and not _save_settings():
                raise RuntimeError("写 settings.json 失败")
        except Exception:
            for k, v in old.items():
                _settings[k] = v
            raise
    last_error = ""
    if "TTS" in changed:
        try:
            _apply_tts_worker_specs(
                _tts_worker_specs(_settings["tts_gpu_workers"]), force=retry_tts)
        except Exception as e:
            # 忙时 409：保留 pending，下个 TTL 重试
            last_error = str(getattr(e, "detail", e))[:200]
    now = time.time()
    with _CLUSTER_CFG_LOCK:
        pending = []
        for item in _CLUSTER_CFG.get("pending_restart") or []:
            domains = ("IMG", "VID") if item == "IMG/VID" else (str(item),)
            for dom in domains:
                if dom != "ASR" and dom and dom not in pending:
                    pending.append(dom)
        pending_revisions = dict(_CLUSTER_CFG.get("pending_revisions") or {})
        pending_applied_at = dict(_CLUSTER_CFG.get("pending_applied_at") or {})
        pending_ready_instances = dict(
            _CLUSTER_CFG.get("pending_ready_instances") or {})
        for dom in ("IMG", "VID", "TTS", "ASR"):
            if dom in changed or dom in unmanaged:
                pending = [item for item in pending if item != dom]
                pending_revisions.pop(dom, None)
                pending_applied_at.pop(dom, None)
                pending_ready_instances.pop(dom, None)
        for dom in ("IMG", "VID"):
            if dom in changed:
                pending.append(dom)
                pending_revisions[dom] = rev
                pending_applied_at[dom] = now
        if "TTS" in changed and last_error:
            pending.append("TTS")
            pending_revisions["TTS"] = rev
            pending_applied_at["TTS"] = now
        if "TTS" in unmanaged:
            retry_pending = False
            effective_error = ""
        else:
            retry_pending = (bool(last_error) if "TTS" in changed
                             else bool(_CLUSTER_CFG.get("retry_pending")))
            effective_error = (last_error if "TTS" in changed else
                               (_CLUSTER_CFG.get("last_error") or ""
                                if retry_pending else ""))
        _CLUSTER_CFG.update({
            "epoch": epoch, "revision": rev, "applied_at": now,
            "last_error": effective_error, "pending_restart": pending,
            "pending_revisions": pending_revisions,
            "pending_applied_at": pending_applied_at,
            "pending_ready_instances": pending_ready_instances,
            "retry_pending": retry_pending, "loaded": True})
        if new_sid is not None:
            _CLUSTER_CFG["server_id"] = new_sid
    _cluster_cfg_cache_save(data)
    logger.info(f"应用中心配置 epoch={epoch or '-'} revision={rev} "
                f"changed={','.join(changed) or '-'} "
                f"pending={','.join(pending) or '-'}")
    return "applied" if changed or unmanaged else "unchanged"


def _center_get_json(path, timeout=3):
    center, token = _node_center_creds()
    if not center.startswith("https://"):
        raise ValueError("中心必须是 HTTPS")
    if not token:
        raise ValueError("缺少 Agent 令牌")
    ctx = ssl.create_default_context(
        cafile=os.environ.get("IMAGEHUB_AGENT_CA",
                              "/etc/imagehub/agent-ca.crt"))
    opener = urllib.request.build_opener(
        _LeaseNoRedirect, urllib.request.HTTPSHandler(context=ctx))
    req = urllib.request.Request(
        center + path, method="GET", headers={"X-Agent-Token": token})
    with opener.open(req, timeout=timeout) as r:
        raw = r.read(256 * 1024 + 1)
    if len(raw) > 256 * 1024:
        raise ValueError("配置响应过大")
    d = json.loads(raw.decode())
    if not isinstance(d, dict):
        raise ValueError("配置响应非对象")
    return d


def _cluster_config_refresh(force=False):
    """拉取并应用中心配置；任何异常只记录，不影响业务。"""
    if APP_ROLE != "node" or not CLUSTER_CONFIG_PULL:
        return
    now = time.time()
    with _CLUSTER_CFG_LOCK:
        if not force and now - _CLUSTER_CFG["last_try"] < CLUSTER_CONFIG_TTL_S:
            return
        _CLUSTER_CFG["last_try"] = now
    try:
        with _CLUSTER_CFG_LOCK:
            if not _CLUSTER_CFG["loaded"]:
                _CLUSTER_CFG["loaded"] = True
                _cluster_cfg_cache_load()
        d = _center_get_json("/api/cluster/config", timeout=3)
        if not d.get("ok"):
            raise ValueError("中心返回失败")
        _cluster_cfg_apply(d)
    except urllib.error.HTTPError as e:
        msg = f"HTTP {e.code}"
        with _CLUSTER_CFG_LOCK:
            _CLUSTER_CFG["last_error"] = msg
            if e.code in (401, 403):
                # 令牌问题退避到约 10 分钟，避免每 TTL 打无效请求
                _CLUSTER_CFG["last_try"] = now + max(
                    0, 600 - CLUSTER_CONFIG_TTL_S)
        logger.warning(f"拉取中心配置失败：{msg}")
        _cluster_cfg_cache_save()
    except Exception as e:
        with _CLUSTER_CFG_LOCK:
            _CLUSTER_CFG["last_error"] = str(e)[:200]
        logger.warning(f"拉取中心配置失败：{e}")
        _cluster_cfg_cache_save()


def _cluster_config_loop():
    _cluster_cfg_cache_load()
    while True:
        try:
            _cluster_config_refresh()
        except Exception:
            pass
        time.sleep(CLUSTER_CONFIG_TTL_S)


_EFFECTIVE_CFG_KEYS = ("img_models", "tts_models", "tts_gpu_workers",
                       "asr_models", "ocr_models", "paddleocr_models",
                       "img_fallback", "tts_fallback",
                       "asr_fallback", "api_store", "video_timeout_s",
                       "domain_timeouts", "domain_retention_days",
                       "video_ttl_days", "model_enabled", "tts_enabled")


def _effective_cfg_snapshot():
    """当前生效的调度配置；只暴露调度字段，不含 servers/token 等敏感信息。"""
    with _SETTINGS_LOCK:
        out = {}
        for k in _EFFECTIVE_CFG_KEYS:
            if k.endswith("_fallback"):
                default = ""
            elif k == "video_timeout_s":
                default = 0
            else:
                default = {}
            v = _settings.get(k, default)
            if v is None:
                v = default
            out[k] = copy.deepcopy(v)
        return out


def _cluster_cfg_applied_snapshot():
    with _CLUSTER_CFG_LOCK:
        return {"epoch": _CLUSTER_CFG["epoch"],
                "revision": _CLUSTER_CFG["revision"],
                "applied_at": _CLUSTER_CFG["applied_at"],
                "pending_restart": list(_CLUSTER_CFG["pending_restart"]),
                "last_error": _CLUSTER_CFG["last_error"]}


@app.get("/api/config/status")
def api_config_status(request: Request):
    """节点回报的配置应用状态（节点侧由 node gate 鉴权；中心/单机需管理员）。"""
    if APP_ROLE != "node":
        _require_admin(request)
    effective = _effective_cfg_snapshot()
    with _CLUSTER_CFG_LOCK:
        return {"ok": True,
                "pull_enabled": bool(CLUSTER_CONFIG_PULL),
                "epoch": _CLUSTER_CFG["epoch"],
                "revision": _CLUSTER_CFG["revision"],
                "applied_at": _CLUSTER_CFG["applied_at"],
                "pending_restart": list(_CLUSTER_CFG["pending_restart"]),
                "last_error": _CLUSTER_CFG["last_error"],
                "effective": effective}


def _tts_lease_keepalive():
    while True:
        time.sleep(600)
        with _TTS_LEASE_CV:
            lid, epoch = _TTS_LEASE["id"], _TTS_LEASE["epoch"]
            releasing = _TTS_LEASE.get("releasing")
        if not lid:
            return
        if releasing:
            continue
        try:
            d = _center_lease_post("/api/cluster/lease/renew",
                                   {"lease_id": lid, "epoch": epoch,
                                    "domain": "TTS", "ttl_s": 1800},
                                   timeout=15)
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                logger.warning(f"TTS 租约已撤销（HTTP {e.code}），等待已授权用户完成")
                start_release = False
                with _TTS_LEASE_CV:
                    if _TTS_LEASE["id"] == lid:
                        _TTS_LEASE["releasing"] = True
                        _TTS_LEASE["release_token"] = f"{lid}:{epoch}"
                        if _TTS_LEASE_THREAD.get("t") is threading.current_thread():
                            _TTS_LEASE_THREAD["t"] = None
                        # 已 acquire 的 users 仍有执行权；不在此时停模型或放卡。
                        start_release = int(_TTS_LEASE.get("users") or 0) == 0
                        _TTS_LEASE_CV.notify_all()
                if start_release:
                    _tts_lease_start_release_retry(lid, epoch)
                return
            continue
        except Exception:
            continue
        with _TTS_LEASE_CV:
            if _TTS_LEASE["id"] == lid:
                _TTS_LEASE["expires"] = float(
                    d.get("expires_at") or time.time() + 1800)


def _tts_lease_token():
    lid, epoch = _TTS_LEASE["id"], _TTS_LEASE["epoch"]
    return f"{lid}:{epoch}" if lid else ""


def _tts_lease_start_renewer_locked():
    t = _TTS_LEASE_THREAD["t"]
    if t is None or not t.is_alive():
        t = threading.Thread(target=_tts_lease_keepalive, daemon=True,
                             name="tts-lease-renew")
        _TTS_LEASE_THREAD["t"] = t
        t.start()


def _tts_lease_acquire(wait_s=600, observe_wait=False):
    """TTS 请求前拿 (本机, TTS) 租约；成功返回租约 token（id:epoch）。

    observe_wait=True 仅用于本地 sched 未覆盖的入口（_gw_post/api_tts_gw/
    /api/tts/load/preload）：只在真正进入条件等待、向中心申请或重试 sleep
    时计入只读观测 lease_waiters；快速命中已有租约不计，finally 保证配对。
    """
    if APP_ROLE != "node":
        return "local"
    if _node_legacy_placement_blocked("TTS"):
        logger.warning("TTS 组租约存在，拒绝 legacy acquire(default)")
        return ""
    center, token = _node_center_creds()
    if not center or not token:
        logger.error("TTS 租约：节点缺少中心地址/Agent 令牌，拒绝 TTS")
        return ""
    wait = max(30, min(int(wait_s), 600))
    deadline = time.time() + wait + 30
    waited = False
    obs_wait_key = uuid.uuid4().hex

    def _mark_wait():
        nonlocal waited
        if observe_wait and not waited:
            _tts_obs_wait_enter(obs_wait_key)
            waited = True

    try:
        while True:
            with _TTS_LEASE_CV:
                while True:
                    if (_TTS_LEASE.get("releasing")
                            or _TTS_LEASE.get("acquiring")):
                        left = deadline - time.time()
                        if left <= 0:
                            return ""
                        _mark_wait()
                        _TTS_LEASE_CV.wait(min(1.0, left))
                        continue
                    if (_TTS_LEASE["id"]
                            and time.time() < _TTS_LEASE["expires"]
                            and _tts_lease_token() not in _TTS_LEASE.get(
                                "late_releases", {})):
                        _TTS_LEASE["users"] = int(
                            _TTS_LEASE.get("users") or 0) + 1
                        _tts_lease_start_renewer_locked()
                        return _tts_lease_token()
                    _TTS_LEASE["acquiring"] = True
                    break
            gpus = sorted({int(w.get("gpu") or 0)
                           for w in TTS_WORKERS}) or [0]
            workers = max(1, len(TTS_WORKERS))
            ok = False
            d = {}
            _mark_wait()
            try:
                d = _center_lease_post(
                    "/api/cluster/lease/acquire",
                    {"domain": "TTS", "gpus": gpus, "workers": workers,
                     "ttl_s": 1800, "wait_s": wait},
                    timeout=wait + 30)
                ok = bool(d.get("lease_id"))
            except urllib.error.HTTPError as e:
                logger.warning(f"TTS 租约申请失败: HTTP {e.code}")
            except Exception as e:
                logger.warning(f"TTS 租约申请失败: {str(e)[:160]}")
            token = ""
            rel_token = ""
            late_pending = False
            with _TTS_LEASE_CV:
                _TTS_LEASE["acquiring"] = False
                granted_key = f"{d.get('lease_id')}:{int(d.get('epoch') or 0)}"
                late_pending = granted_key in _TTS_LEASE.get("late_releases", {})
                if (ok and not _TTS_LEASE.get("releasing")
                        and not late_pending):
                    lid = str(d.get("lease_id") or "")
                    epoch = int(d.get("epoch") or 0)
                    same_generation = (
                        _TTS_LEASE["id"] == lid
                        and int(_TTS_LEASE["epoch"] or 0) == epoch)
                    users = (int(_TTS_LEASE.get("users") or 0) + 1
                             if same_generation else 1)
                    _TTS_LEASE.update(id=lid, epoch=epoch,
                                      expires=float(d.get("expires_at") or
                                                    time.time() + 1800),
                                      users=users)
                    _tts_lease_start_renewer_locked()
                    token = _tts_lease_token()
                else:
                    ok = False   # 释放进行中：不安装刚拿到的租约，退回并重试
                    rel_token = str(_TTS_LEASE.get("release_token") or "")
                _TTS_LEASE_CV.notify_all()
            if token:
                return token
            granted = f"{d.get('lease_id')}:{int(d.get('epoch') or 0)}"
            if (not ok and d.get("lease_id") and granted != rel_token
                    and not late_pending):
                lid = str(d.get("lease_id") or "")
                epoch = int(d.get("epoch") or 0)
                # 首次同步网络前登记，但不启动后台，覆盖在途竞态窗口。
                _tts_late_release_mark(lid, epoch, first_sync=True)
                try:
                    _center_lease_post(
                        "/api/cluster/lease/release",
                        {"lease_id": lid, "epoch": epoch,
                         "domain": "TTS"}, timeout=15)
                except urllib.error.HTTPError as e:
                    if e.code == 404:
                        _tts_late_release_clear(lid, epoch)
                    else:
                        logger.warning(f"TTS 回退刚授予的租约失败: HTTP {e.code}")
                        _tts_late_release_defer(lid, epoch)
                except Exception as e:
                    logger.warning(f"TTS 回退刚授予的租约失败: {str(e)[:160]}")
                    _tts_late_release_defer(lid, epoch)
                else:
                    _tts_late_release_clear(lid, epoch)
            elif late_pending:
                # 同一迟到代次只能等原 pending 释放，不能取消 pending 后复用。
                _tts_late_release_start_retry()
            if time.time() >= deadline:
                return ""
            _mark_wait()
            time.sleep(1)
    finally:
        if waited:
            _tts_obs_wait_exit(obs_wait_key)


def _tts_late_release_mark(lid, ep, first_sync=False):
    with _TTS_LEASE_CV:
        key = f"{lid}:{ep}"
        pending = _TTS_LEASE.setdefault("late_releases", {})
        pending[key] = (lid, ep)
        if first_sync:
            _TTS_LEASE.setdefault("late_release_sync", set()).add(key)
        else:
            _TTS_LEASE.setdefault("late_release_sync", set()).discard(key)


def _tts_late_release_clear(lid, ep):
    with _TTS_LEASE_CV:
        key = f"{lid}:{ep}"
        if _TTS_LEASE.get("late_releases", {}).get(key) == (lid, ep):
            _TTS_LEASE["late_releases"].pop(key, None)
        _TTS_LEASE.setdefault("late_release_sync", set()).discard(key)
        _TTS_LEASE_CV.notify_all()


def _tts_late_release_defer(lid, ep):
    """独立保存迟到 grant；失败重试不得改写当前代次的 release_token。"""
    _tts_late_release_mark(lid, ep)
    _tts_late_release_start_retry()


def _tts_late_release_start_retry():
    with _TTS_LEASE_CV:
        pending = _TTS_LEASE.get("late_releases", {})
        first_sync = _TTS_LEASE.get("late_release_sync", set())
        if not any(key not in first_sync for key in pending):
            return
        t = _TTS_LEASE_THREAD.get("late_release")
        if t is not None and t.is_alive():
            return
        t = threading.Thread(target=_tts_late_release_retry, daemon=True,
                             name="tts-late-lease-release")
        _TTS_LEASE_THREAD["late_release"] = t
        t.start()


def _tts_late_release_retry():
    while True:
        with _TTS_LEASE_CV:
            pending = _TTS_LEASE.setdefault("late_releases", {})
            first_sync = _TTS_LEASE.get("late_release_sync", set())
            items = [value for key, value in pending.items()
                     if key not in first_sync]
            if not items:
                if (_TTS_LEASE_THREAD.get("late_release")
                        is threading.current_thread()):
                    _TTS_LEASE_THREAD["late_release"] = None
                _TTS_LEASE_CV.notify_all()
                return
        failed = False
        for lid, ep in items:
            with _TTS_LEASE_CV:
                current_same = (_TTS_LEASE.get("id") == lid
                                and int(_TTS_LEASE.get("epoch") or 0) == ep)
                current_users = int(_TTS_LEASE.get("users") or 0)
                if _TTS_LEASE.get("late_releases", {}).get(
                        f"{lid}:{ep}") != (lid, ep):
                    continue
                if current_same:
                    # 防御已安装代次：users>0 会释放执行权，users=0 也可能正在 hard。
                    logger.warning(
                        f"TTS 迟到租约 {lid}:{ep} 已安装(users={current_users})，"
                        "跳过直接 release")
                    failed = True
                    continue
            try:
                _center_lease_post(
                    "/api/cluster/lease/release",
                    {"lease_id": lid, "epoch": ep, "domain": "TTS"},
                    timeout=15)
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    failed = True
                    continue
            except Exception as e:
                failed = True
                logger.warning(f"TTS 迟到租约重试释放失败: {str(e)[:160]}")
                continue
            _tts_late_release_clear(lid, ep)
        if failed:
            time.sleep(5)


def _tts_domain_idle_for_release():
    """pending/父 job 不代表执行；single-flight 已保证 users=0。"""
    with _cond:
        return not (_tts.get("active") or _tts.get("state") == "loading")


def _tts_local_workers_stopped(specs=None):
    """确认 BFF 托管 worker 的 Popen、/proc 与端口均已释放；未知失败。"""
    with _tts_lock:
        if specs is None:
            if _tts.get("state") != "stopped":
                return False
            workers = _tts_all_worker_specs()
        else:
            workers = list(specs)
        for w in workers:
            st = _tts_worker(w["port"])
            if (st.get("state") != "stopped"
                    or not _tts_worker_release_confirmed(w["port"], st)):
                return False
    return True


def _tts_gateway_json(path, method="GET", timeout=10, payload=None):
    """释放专用严格网关请求：禁重定向、非对象失败。"""
    gw = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
    key = os.environ.get("TTS_GATEWAY_KEY", "")
    data = (json.dumps(payload or {}).encode()
            if method.upper() != "GET" else None)
    headers = {"X-Api-Key": key}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{gw}{path}", data=data, method=method.upper(),
                                 headers=headers)
    with _AGENT_OPENER.open(req, timeout=timeout) as response:
        result = json.loads(response.read())
    if not isinstance(result, dict):
        raise RuntimeError("TTS 网关返回非对象")
    return result


def _tts_gateway_unblock(hold_token):
    """unblock 必须明确 ok；若回显 token 则必须与当前代次一致。"""
    result = _tts_gateway_json(
        "/api/unblock", method="POST", timeout=15,
        payload={"hold_token": hold_token})
    if (result.get("ok") is not True
            or ("hold_token" in result
                and result.get("hold_token") != hold_token)):
        raise RuntimeError("TTS 网关未确认 unblock")


def _tts_release_domain_once(lid, ep):
    """本地停止→网关 hard+hold→健康核验→中心 release→同 token unblock。"""
    with _TTS_LEASE_CV:
        resume_token = _TTS_LEASE.get("hold_token")
        unblock_pending = (_TTS_LEASE.get("center_released") is True
                           and bool(resume_token))
    if unblock_pending:
        # 中心已确认释放：响应丢失后只重试同 token unblock，不再 hard 卸载。
        _tts_gateway_unblock(resume_token)
        return
    if not _tts_domain_idle_for_release():
        raise RuntimeError("TTS 本地仍有执行任务")
    _tts_stop()
    if not _tts_local_workers_stopped():
        raise RuntimeError("TTS 本地 worker/端口未全部释放")
    queue = _tts_gateway_json("/api/queue", timeout=10)
    targets = queue.get("targets")
    if not isinstance(targets, dict) or type(queue.get("loading_total")) is not int:
        raise RuntimeError("TTS 网关队列状态不完整")
    if queue["loading_total"] != 0:
        raise RuntimeError("TTS 网关仍在加载")
    for target in targets.values():
        if not isinstance(target, dict):
            raise RuntimeError("TTS 网关目标状态非法")
        active, waiting = target.get("active"), target.get("waiting")
        if (type(active) is not int or type(waiting) is not int
                or active != 0 or waiting != 0):
            raise RuntimeError("TTS 网关仍有在途/等待请求或计数非法")

    budget_health = _tts_gateway_json("/health", timeout=10)
    budget = budget_health.get("hard_release_budget_s")
    # 保留原 1800s 下限；预算必须完整覆盖并额外留 60s，上限 86400s。
    if type(budget) is not int or not 1 <= budget <= 86340:
        raise RuntimeError("TTS 网关 hard_release_budget_s 缺失或非法")
    hard_timeout = max(1800, budget + 60)
    with _TTS_LEASE_CV:
        hold_token = _TTS_LEASE.get("hold_token") or uuid.uuid4().hex
        _TTS_LEASE["hold_token"] = hold_token
        _TTS_LEASE["operation_id"] = hold_token
    held = False
    released = False
    try:
        result = _tts_gateway_json(
            "/api/unload", method="POST", timeout=hard_timeout,
            payload={"hard": True, "hold": True,
                     "hold_token": hold_token, "operation_id": hold_token})
        held = (result.get("hold") is True
                and result.get("blocked") is True)
        if (result.get("ok") is not True or not held
                or result.get("hold_token") != hold_token
                or result.get("skipped") != []):
            raise RuntimeError("TTS 网关 hard/hold 未全部确认")
        health = _tts_gateway_json("/health", timeout=10)
        workers = health.get("workers")
        if health.get("ok") is not True or health.get("resident") is not None:
            raise RuntimeError("TTS 网关仍有驻留模型或健康状态未知")
        if (not isinstance(workers, dict) or not workers
                or any(type(v) is not int or v != 0 for v in workers.values())):
            raise RuntimeError("TTS 网关 worker 未全部退出")
        generation = result.get("generation")
        blocked = health.get("blocked")
        if (type(generation) is not int
                or health.get("hold_state") != "held"
                or health.get("hold_generation") != generation
                or not isinstance(blocked, dict)
                or set(blocked) != set(workers)
                or any(v is not True for v in blocked.values())):
            raise RuntimeError("TTS 网关 hold 代次或阻塞状态不匹配")
        if type(health.get("loading_total")) is not int or health["loading_total"] != 0:
            raise RuntimeError("TTS 网关仍有加载任务")
        try:
            _center_lease_post("/api/cluster/lease/release",
                               {"lease_id": lid, "epoch": ep, "domain": "TTS"},
                               timeout=15)
        except urllib.error.HTTPError as e:
            # 只有全域 hard/端口终态确认后，中心已释放才作为幂等成功。
            if e.code != 404:
                raise
        released = True
        with _TTS_LEASE_CV:
            if _TTS_LEASE.get("release_token") == f"{lid}:{ep}":
                _TTS_LEASE["center_released"] = True
    finally:
        # 中心未确认释放时保留 hold 与 token，供同代次重试，绝不提前放人。
        if held and released:
            _tts_gateway_unblock(hold_token)


def _tts_lease_finish_release(lid, ep):
    with _TTS_LEASE_CV:
        if _TTS_LEASE.get("release_token") != f"{lid}:{ep}":
            return
        if (_TTS_LEASE["id"] == lid and int(_TTS_LEASE["epoch"]) == ep):
            _TTS_LEASE.update(id="", epoch=0, expires=0.0, users=0)
        _TTS_LEASE["releasing"] = False
        _TTS_LEASE["release_token"] = ""
        _TTS_LEASE.pop("hold_token", None)
        _TTS_LEASE.pop("operation_id", None)
        _TTS_LEASE.pop("center_released", None)
        if _TTS_LEASE_THREAD.get("release") is threading.current_thread():
            _TTS_LEASE_THREAD["release"] = None
        _TTS_LEASE_CV.notify_all()


def _tts_lease_release_current(lid, ep):
    """single-flight；旧代次直接完成，不得卸载新租约。"""
    with _TTS_RELEASE_LOCK:
        with _TTS_LEASE_CV:
            current = (_TTS_LEASE.get("release_token") == f"{lid}:{ep}"
                       and _TTS_LEASE.get("id") == lid
                       and int(_TTS_LEASE.get("epoch") or 0) == ep
                       and _TTS_LEASE.get("releasing") is True
                       and int(_TTS_LEASE.get("users") or 0) == 0)
            if not current:
                return True
        try:
            _tts_release_domain_once(lid, ep)
        except Exception as e:
            logger.warning(f"TTS 租约安全释放未完成: {str(e)[:160]}")
            return False
        _tts_lease_finish_release(lid, ep)
        return True


def _tts_lease_release_retry(lid, ep):
    while True:
        if _tts_lease_release_current(lid, ep):
            return
        time.sleep(5)


def _tts_lease_start_release_retry(lid, ep):
    with _TTS_LEASE_CV:
        if (_TTS_LEASE.get("release_token") != f"{lid}:{ep}"
                or _TTS_LEASE.get("id") != lid
                or _TTS_LEASE.get("releasing") is not True
                or int(_TTS_LEASE.get("users") or 0) != 0):
            return
        t = _TTS_LEASE_THREAD.get("release")
        if t is not None and t.is_alive():
            return
        t = threading.Thread(target=_tts_lease_release_retry, args=(lid, ep),
                             daemon=True, name="tts-lease-release")
        _TTS_LEASE_THREAD["release"] = t
        t.start()


def _tts_lease_put(token):
    """匹配 token 即减 users；即使 releasing 也不能丢失最后一次 put。

    0.39.83：组租约（placement adopt 的持久不可变组）按 lease_id/group_id
    独立记账；普通请求结束只释放引用，绝不按请求自动 release 整组。
    legacy default `_TTS_LEASE` 保持原 P1 安全释放 v2 行为不变。
    """
    if APP_ROLE != "node" or not token or token == "local":
        return
    try:
        lid, ep = token.rsplit(":", 1)
        ep = int(ep)
    except (ValueError, AttributeError):
        return
    group_entry = None
    group_need_release = False
    with _TTS_LEASE_CV:
        entry = _tts_group_lookup_locked(lid, ep)
        if entry is not None:
            entry["users"] = max(0, int(entry.get("users") or 0) - 1)
            if entry["users"] > 0:
                _TTS_LEASE_CV.notify_all()
                return
            group_need_release = bool(
                entry.get("stopping") or entry.get("releasing"))
            if group_need_release and not entry.get("active") \
                    and not entry.get("pending"):
                group_entry = entry
            _TTS_LEASE_CV.notify_all()
            if group_entry is None:
                return
        elif _TTS_LEASE["id"] != lid or int(_TTS_LEASE["epoch"]) != ep:
            return
        else:
            _TTS_LEASE["users"] = max(0, int(_TTS_LEASE.get("users") or 0) - 1)
            if _TTS_LEASE["users"] > 0:
                return
            _TTS_LEASE["releasing"] = True
            _TTS_LEASE["release_token"] = f"{lid}:{ep}"
            _TTS_LEASE_CV.notify_all()
    if group_entry is not None:
        _tts_group_start_release_retry(group_entry)
        return
    _tts_lease_start_release_retry(lid, ep)


# ==================== TTS 多组租约与节点 adopt（0.39.83 Task7） ====================
_TTS_PLACE_HEADER = "x-aster-placement-id"
_TTS_PLACE_REQ_HEADER = "x-aster-request-id"
_TTS_PLACE_ATTEMPT_HEADER = "x-aster-attempt-id"
_TTS_PLACE_MODEL_HEADER = "x-aster-model"
_TTS_PLACE_GROUP_HEADER = "x-aster-group-id"
_TTS_PLACE_GPUS_HEADER = "x-aster-gpus"
_TTS_PLACE_WORKERS_HEADER = "x-aster-workers"
_TTS_PLACE_MEM_HEADER = "x-aster-mem-budget-mb"
# 以下两项的键是组 entry 自己的 store key（_tts_group_key）：普通组为
# lease_id，孤儿隔离组为 lease_id:epoch[:N]。释放/完成清理必须按该键弹出，
# 不得按 lease_id 猜测。
_TTS_GROUP_THREADS = {}   # store key -> {"renew": Thread, "release": Thread}
_TTS_GROUP_STOP = {}      # store key -> threading.Event（唤醒/终止组后台线程）


def _tts_parse_gpus_header(raw):
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    value = None
    try:
        value = json.loads(text)
    except Exception:
        parts = [p.strip() for p in text.split(",") if p.strip()]
        try:
            value = [int(p) for p in parts]
        except (TypeError, ValueError):
            return None
    if isinstance(value, int) and not isinstance(value, bool):
        value = [value]
    elif isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        try:
            value = [int(p) for p in parts]
        except (TypeError, ValueError):
            return None
    if not isinstance(value, list) or not value or len(value) > 64:
        return None
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            return None
        if item in out:
            return None
        out.append(item)
    out.sort()
    return out


def _tts_header_str(request, name):
    """安全读取单个请求头为 str；测试 mock/缺失头一律返回空串。"""
    if request is None:
        return ""
    headers = getattr(request, "headers", None)
    if headers is None:
        return ""
    try:
        val = headers.get(name)
    except Exception:
        val = None
    if not isinstance(val, str):
        return ""
    return val.strip()


def _tts_placement_meta_from_request(request, model=None):
    """解析受信 X-Aster-* placement 头；无 placement 头返回 None（legacy 路径）。"""
    if request is None:
        return None
    pid = _tts_header_str(request, _TTS_PLACE_HEADER)
    if not pid:
        return None

    def bad(reason):
        raise _TTSNotAdmitted(400, pid[:256], reason)

    if not re.fullmatch(r"plc_[A-Za-z0-9._:-]{1,127}", pid):
        bad("placement_id 非法")
    rid = _tts_header_str(request, _TTS_PLACE_REQ_HEADER)
    aid = _tts_header_str(request, _TTS_PLACE_ATTEMPT_HEADER)
    if (not rid or len(rid) > 256 or rid != rid.strip()
            or any(ord(c) < 32 or ord(c) == 127 for c in rid)):
        bad("request_id 非法")
    if (not aid or len(aid) > 256 or aid != aid.strip()
            or any(ord(c) < 32 or ord(c) == 127 for c in aid)):
        bad("attempt_id 非法")
    hmodel = _tts_header_str(request, _TTS_PLACE_MODEL_HEADER)
    target_model = (model or "").strip()
    if hmodel and target_model and hmodel != target_model:
        bad("模型与 placement 不匹配")
    eff_model = hmodel or target_model
    if (not eff_model or len(eff_model) > 128
            or any(ord(c) < 32 or ord(c) == 127 for c in eff_model)):
        bad("缺少或非法 model")
    gid = _tts_header_str(request, _TTS_PLACE_GROUP_HEADER)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", gid):
        bad("group_id 非法")
    gpus = _tts_parse_gpus_header((_tts_header_str(request, _TTS_PLACE_GPUS_HEADER) or None))
    if gpus is None:
        bad("gpus 非法")
    raw_workers = (_tts_header_str(request, _TTS_PLACE_WORKERS_HEADER) or None)
    if raw_workers is None:
        bad("缺少 workers")
    try:
        workers = int(str(raw_workers).strip())
    except (TypeError, ValueError):
        bad("workers 非法")
    if str(workers) != str(raw_workers).strip() or workers <= 0:
        bad("workers 非法")
    raw_mem = (_tts_header_str(request, _TTS_PLACE_MEM_HEADER) or None)
    mem = 0
    if raw_mem is not None and str(raw_mem).strip() != "":
        try:
            mem = int(str(raw_mem).strip())
        except (TypeError, ValueError):
            bad("mem_budget_mb 非法")
        if mem < 0:
            bad("mem_budget_mb 非法")
    return {
        "placement_id": pid, "request_id": rid, "attempt_id": aid,
        "model": eff_model, "group_id": gid, "gpus": gpus,
        "workers": workers, "mem_budget_mb": mem,
    }


def _tts_group_binding_plan(meta):
    """校验本地 TTS 模型/组形状并返回 qwen 本地 worker specs（网关模型为 []）。

    显式配置行（enabled/gpus/workers/workers_map/旧扁平行）必须命中配置组，
    并受域/模型 enabled、worker>0、reserved 约束；只有模型行确实缺失或空占位
    （旧部署 tts_gpu_workers/TTS_WORKERS 控制 qwen）才允许 legacy fallback。
    """
    pid = meta["placement_id"]
    model = meta["model"]
    gid = meta["group_id"]
    gpus = meta["gpus"]
    if model not in TTS_CFG_MODELS:
        raise _TTSNotAdmitted(400, pid, "不支持的 TTS 模型")
    cfg = _cluster_local_server_cfg()
    dom_cfg = ((cfg.get("domains") or {}).get("TTS")
               if isinstance(cfg, dict) else None)
    if not isinstance(dom_cfg, dict) or dom_cfg.get("enabled") is not True:
        raise _TTSNotAdmitted(400, pid, "TTS 域未启用")
    models = dom_cfg.get("models")
    models = models if isinstance(models, dict) else {}
    raw_row = models.get(model)
    explicit_row = isinstance(raw_row, dict) and bool(raw_row)
    if explicit_row and isinstance(raw_row.get("enabled"), bool):
        if raw_row.get("enabled") is not True:
            raise _TTSNotAdmitted(400, pid, "TTS 模型未启用")
    try:
        groups = placement.group_candidates(cfg, "TTS", model, None)
    except Exception:
        groups = []
    matched = None
    for g in groups:
        if isinstance(g, dict) and g.get("group_id") == gid:
            matched = g
            break
    if explicit_row:
        if matched is None:
            raise _TTSNotAdmitted(400, pid, "模型/组未在本节点配置")
        if (list(matched.get("gpus") or []) != list(gpus)
                or int(matched.get("workers") or 0) != int(meta["workers"])
                or int(matched.get("mem") or 0) != int(meta["mem_budget_mb"])):
            raise _TTSNotAdmitted(400, pid, "配置组形状与 placement 不匹配")
    elif model == "qwen3-tts":
        # 兼容旧部署：仅当 qwen3-tts 模型行缺失/空占位（由
        # tts_gpu_workers/TTS_WORKERS 控制）时允许 fallback。
        expected_gid = placement.make_group_id("TTS", model, gpus)
        if gid != expected_gid:
            raise _TTSNotAdmitted(400, pid, "group_id 与组形状不匹配")
        if int(meta["mem_budget_mb"]) != 0:
            raise _TTSNotAdmitted(400, pid, "配置组形状与 placement 不匹配")
        reserved = set()
        for g in (cfg.get("reserved_gpus") or []):
            if isinstance(g, bool):
                continue
            try:
                reserved.add(int(g))
            except (TypeError, ValueError):
                pass
        if reserved & set(gpus):
            raise _TTSNotAdmitted(400, pid, "placement 组包含 reserved GPU")
    else:
        raise _TTSNotAdmitted(400, pid, "模型/组未在本节点配置")
    if model != "qwen3-tts":
        return []
    specs = [dict(w) for w in TTS_WORKERS
             if int(w.get("gpu") or 0) in set(gpus)]
    specs.sort(key=lambda w: int(w.get("port") or 0))
    actual_gpus = sorted({int(w.get("gpu") or 0) for w in specs})
    if len(specs) != int(meta["workers"]) or actual_gpus != list(gpus):
        raise _TTSNotAdmitted(400, pid, "本地 worker 无法绑定 placement 组卡/数量")
    return specs


def _tts_group_key(entry):
    if not isinstance(entry, dict):
        return ""
    return str(entry.get("_store_key") or entry.get("id") or "")


def _tts_group_lookup_locked(lease_id, epoch=None):
    """按 (lease_id, epoch) 定位组记录；支持同 lease_id 的孤儿隔离 key。"""
    key = str(lease_id or "")
    primary = _TTS_GROUPS.get(key)
    if epoch is None:
        return primary
    try:
        ep = int(epoch)
    except (TypeError, ValueError):
        return None
    if primary is not None and int(primary.get("epoch") or 0) == ep:
        return primary
    for item in _TTS_GROUPS.values():
        if (item is not primary and str(item.get("id") or "") == key
                and int(item.get("epoch") or 0) == ep):
            return item
    return None


def _tts_group_snapshot(lease_id=None, group_id=None, epoch=None):
    with _TTS_LEASE_CV:
        entry = None
        if lease_id is not None:
            if epoch is not None:
                entry = _tts_group_lookup_locked(lease_id, epoch)
            else:
                entry = _TTS_GROUPS.get(str(lease_id))
                if entry is None:
                    for item in _TTS_GROUPS.values():
                        if str(item.get("id") or "") == str(lease_id):
                            entry = item
                            break
        elif group_id is not None:
            gid = str(group_id)
            for item in _TTS_GROUPS.values():
                if item.get("group_id") == gid:
                    entry = item
                    break
        if entry is None:
            return None
        return copy.deepcopy(entry)


def _tts_group_start_renewer_locked(entry):
    if not isinstance(entry, dict) or not entry.get("id"):
        return
    key = _tts_group_key(entry)
    _tts_group_stop_event_locked(key)
    threads = _TTS_GROUP_THREADS.setdefault(key, {})
    t = threads.get("renew")
    if t is not None and t.is_alive():
        return
    t = threading.Thread(target=_tts_group_keepalive,
                         args=(entry["id"], int(entry.get("epoch") or 0), key),
                         daemon=True,
                         name=f"tts-group-renew-{str(entry.get('group_id'))[:12]}")
    threads["renew"] = t
    t.start()


def _tts_group_keepalive(lid, ep, key=None):
    key = key or str(lid)
    with _TTS_LEASE_CV:
        stop_ev = _tts_group_stop_event_locked(key)
    while True:
        if stop_ev.wait(600):
            return
        with _TTS_LEASE_CV:
            if stop_ev.is_set():
                return
            entry = _TTS_GROUPS.get(key)
            if (entry is None or str(entry.get("id") or "") != str(lid)
                    or int(entry.get("epoch") or 0) != int(ep)):
                threads = _TTS_GROUP_THREADS.get(key)
                if threads and threads.get("renew") is threading.current_thread():
                    threads.pop("renew", None)
                return
            if entry.get("releasing") or entry.get("stopping"):
                continue
        try:
            d = _center_lease_post(
                "/api/cluster/lease/renew",
                {"lease_id": lid, "epoch": int(ep), "domain": "TTS",
                 "ttl_s": 1800}, timeout=15)
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                logger.warning(
                    f"TTS 组租约已撤销（HTTP {e.code}）：{lid}:{ep}，停止新放置")
                ready_entry = None
                with _TTS_LEASE_CV:
                    entry = _TTS_GROUPS.get(key)
                    if (entry is not None
                            and str(entry.get("id") or "") == str(lid)
                            and int(entry.get("epoch") or 0) == int(ep)):
                        entry["accepting"] = False
                        entry["stopping"] = True
                        entry["releasing"] = True
                        entry["release_token"] = f"{lid}:{int(ep)}"
                        threads = _TTS_GROUP_THREADS.get(key)
                        if threads and threads.get("renew") is threading.current_thread():
                            threads.pop("renew", None)
                        if (not entry.get("users") and not entry.get("active")
                                and not entry.get("pending")):
                            ready_entry = entry
                        _TTS_LEASE_CV.notify_all()
                if ready_entry is not None:
                    _tts_group_start_release_retry(ready_entry)
                return
            continue
        except Exception:
            continue
        with _TTS_LEASE_CV:
            entry = _TTS_GROUPS.get(key)
            if (entry is not None
                    and str(entry.get("id") or "") == str(lid)
                    and int(entry.get("epoch") or 0) == int(ep)):
                try:
                    exp = float((d or {}).get("expires_at") or 0.0)
                except (TypeError, ValueError):
                    exp = 0.0
                if exp > 0:
                    entry["expires"] = exp


def _tts_group_new_entry_locked(lid, ep, exp, meta, specs, users=1,
                                accepting=True, stopping=False,
                                releasing=False, store_key=None,
                                orphan_only=False):
    entry = {
        "id": lid, "epoch": ep, "expires": exp, "users": int(users),
        "acquiring": False, "releasing": bool(releasing),
        "release_token": (f"{lid}:{ep}" if releasing else ""),
        "group_id": meta["group_id"], "model": meta["model"],
        "gpus": list(meta["gpus"]), "workers": int(meta["workers"]),
        "mem_budget_mb": int(meta["mem_budget_mb"]), "persistent": True,
        "accepting": bool(accepting), "stopping": bool(stopping),
        "active": 0, "pending": 0,
        "waiting_since": {}, "worker_specs": [dict(w) for w in specs],
        "hold_token": None, "operation_id": None, "center_released": None,
        "created": time.time(),
    }
    key = str(store_key) if store_key is not None else str(lid)
    if store_key is not None:
        entry["_store_key"] = key
    if orphan_only:
        entry["orphan_only"] = True
    _TTS_GROUPS[key] = entry
    _TTS_GROUP_STOP.pop(key, None)
    return entry


def _tts_group_new_orphan_locked(meta, specs, lid, ep, exp):
    """为中心已 adopt 成功但本地无法安装的 lease 建可释放隔离 entry。

    幂等：同 (lease_id, epoch) 的孤儿已存在时直接复用同一 entry，绝不
    再分配 `:N` 副本；调用方据此重入释放重试不会重复、也不会丢失。
    该 (lease_id, epoch) 已被非孤儿 entry 占用时返回 None 且不新增任何
    存储，由调用方失败关闭。
    """
    lid = str(lid)
    ep = int(ep)
    existing = _tts_group_lookup_locked(lid, ep)
    if existing is not None:
        return existing if existing.get("orphan_only") else None
    store_key = None
    if lid in _TTS_GROUPS:
        # 同 lease_id 旧账本占着主键：用 lease_id:epoch 隔离；此时已确认
        # 没有同 (lid, ep) 的 entry，仍冲突只可能是 key 空间碰撞，递增 :N
        base = f"{lid}:{ep}"
        store_key = base
        idx = 1
        while store_key in _TTS_GROUPS:
            store_key = f"{base}:{idx}"
            idx += 1
    return _tts_group_new_entry_locked(
        lid, ep, exp, meta, specs, users=0, accepting=False,
        stopping=True, releasing=True, store_key=store_key,
        orphan_only=True)


def _tts_group_orphan_conflict_locked(meta, specs, lid, ep, exp, detail):
    """本地安装冲突：取/建该 lease 的可释放孤儿并挂到 409 异常上。

    孤儿无法建立（同 (lid, ep) 被非孤儿占用）时失败关闭：抛普通
    HTTPException 且不新增任何存储；绝不再是 not_admitted。
    """
    orphan = _tts_group_new_orphan_locked(meta, specs, lid, ep, exp)
    if orphan is None:
        raise HTTPException(503, "TTS 组 lease 已被占用，未新增待释放记录")
    exc = HTTPException(409, detail)
    exc.orphan_entry = orphan
    return exc


def _tts_group_stop_event_locked(lid):
    ev = _TTS_GROUP_STOP.get(lid)
    if ev is None:
        ev = threading.Event()
        _TTS_GROUP_STOP[lid] = ev
    return ev


def _tts_group_install_adopt_locked(d, meta, specs, pid):
    """adopt 已获中心成功后的本地组安装；任何失败返回普通 HTTPException，
    绝不再发 not_admitted（避免中心误判未接单而重试）。"""
    lid = d["lease_id"]
    ep = d["epoch"]
    exp = float(d["expires_at"])
    existing = _TTS_GROUPS.get(lid)
    if existing is not None:
        if int(existing.get("epoch") or 0) != ep:
            # 旧 epoch 账本保留；为新 epoch 建隔离可释放 entry（同
            # (lid, ep) 重复触发时复用既有孤儿，不再分配 :N 副本）
            raise _tts_group_orphan_conflict_locked(
                meta, specs, lid, ep, exp, "同 lease_id epoch 不匹配")
        if (not existing.get("accepting", True)
                or existing.get("stopping") or existing.get("releasing")):
            raise HTTPException(503, "TTS 组已停止新放置")
        existing["users"] = int(existing.get("users") or 0) + 1
        existing["expires"] = max(float(existing.get("expires") or 0.0), exp)
        return existing
    if _tts_group_lookup_locked(lid, ep) is not None:
        raise HTTPException(503, "TTS 组已停止新放置")
    for other in list(_TTS_GROUPS.values()):
        if other.get("group_id") == meta["group_id"]:
            raise _tts_group_orphan_conflict_locked(
                meta, specs, lid, ep, exp, "同组已存在其它 active 租约")
    return _tts_group_new_entry_locked(
        lid, ep, exp, meta, specs, users=1)


def _tts_adopt_placement(request, model=None):
    """携带 X-Aster-Placement-Id 时只向中心 adopt，绝不回退 acquire(default)。"""
    meta = _tts_placement_meta_from_request(request, model)
    if meta is None:
        return None
    pid = meta["placement_id"]
    specs = _tts_group_binding_plan(meta)
    if APP_ROLE != "node":
        raise _TTSNotAdmitted(503, pid, "仅节点角色支持 placement adopt")
    center, token = _node_center_creds()
    if not center or not token:
        raise _TTSNotAdmitted(503, pid, "节点缺少中心地址或 Agent 令牌")
    payload = {
        "placement_id": pid, "request_id": meta["request_id"],
        "attempt_id": meta["attempt_id"], "domain": "TTS",
        "model": meta["model"], "group_id": meta["group_id"],
        "gpus": list(meta["gpus"]), "workers": int(meta["workers"]),
        "mem_budget_mb": int(meta["mem_budget_mb"]),
    }
    try:
        d = _center_lease_post("/api/cluster/lease/adopt", payload, timeout=15)
    except urllib.error.HTTPError as e:
        # 中心明确返回错误：adopt 未成功，节点未执行；节点契约只允许
        # 400/429/503，404/409/410 映射为 400（不原样透传）。
        if e.code in (404, 409, 410):
            status = 400
        elif e.code in (400, 429, 503):
            status = e.code
        else:
            status = 503
        logger.warning(f"TTS adopt 失败: HTTP {e.code}")
        raise _TTSNotAdmitted(status, pid, f"adopt HTTP {e.code}") from e
    except Exception as e:
        # 网络超时/断连：中心 adopt 结果不明，绝不能伪称未接单（否则中心可能重试）
        logger.warning(f"TTS adopt 结果不明: {str(e)[:160]}")
        raise HTTPException(503, "TTS adopt 结果不明（中心响应丢失）") from e
    if not isinstance(d, dict) or d.get("ok") is not True:
        raise HTTPException(502, "TTS adopt 响应非法")
    lid = d.get("lease_id")
    ep = d.get("epoch")
    exp = d.get("expires_at")
    lid_ok = (isinstance(lid, str) and bool(lid) and len(lid) <= 128
              and not any(ord(c) < 32 or ord(c) == 127 for c in lid))
    ep_ok = (not isinstance(ep, bool) and isinstance(ep, int) and ep >= 0)
    exp_ok = (not isinstance(exp, bool)
              and isinstance(exp, (int, float))
              and math.isfinite(float(exp)) and float(exp) >= 0)
    shape_ok = (
        str(d.get("domain") or "").upper() == "TTS"
        and d.get("model") == meta["model"]
        and d.get("group_id") == meta["group_id"]
        and d.get("gpus") == list(meta["gpus"])
        and d.get("workers") == int(meta["workers"])
        and d.get("mem_budget_mb") == int(meta["mem_budget_mb"]))
    if not (lid_ok and ep_ok and exp_ok and shape_ok):
        # 中心已返回成功，节点必须保留可释放本地 entry 并安排回收，不能回 not_admitted。
        # 同 (lid, ep) 已有孤儿时幂等复用并重入释放重试（不重复、不丢失）；
        # 被非孤儿占用时 orphan 为 None，不新增任何存储。
        orphan = None
        if lid_ok and ep_ok:
            with _TTS_LEASE_CV:
                orphan = _tts_group_new_orphan_locked(
                    meta, specs, lid, ep, float(exp) if exp_ok else 0.0)
        if orphan is not None:
            _tts_group_start_release_retry(orphan)
        raise HTTPException(502, "TTS adopt 响应形状不匹配，已保留本地待释放记录")
    clean = {"lease_id": lid, "epoch": ep, "expires_at": float(exp),
             "domain": "TTS", "model": meta["model"],
             "group_id": meta["group_id"], "gpus": list(meta["gpus"]),
             "workers": int(meta["workers"]),
             "mem_budget_mb": int(meta["mem_budget_mb"])}
    orphan = None
    try:
        with _TTS_LEASE_CV:
            entry = _tts_group_install_adopt_locked(clean, meta, specs, pid)
            _tts_group_start_renewer_locked(entry)
            _TTS_LEASE_CV.notify_all()
    except HTTPException as exc:
        orphan = getattr(exc, "orphan_entry", None)
        if orphan is not None:
            _tts_group_start_release_retry(orphan)
        raise
    return {"entry": entry, "token": f"{lid}:{ep}", "model": meta["model"]}


@contextlib.contextmanager
def _tts_pre_adopt_errors(request):
    """携带 placement 的请求在 adopt 前的输入/绑定/格式校验失败统一转
    not_admitted(400, executed=false, placement_id)；adopt 之后不进入此上下文。"""
    pid = _tts_header_str(request, _TTS_PLACE_HEADER)
    if not pid:
        yield
        return
    try:
        yield
    except _TTSNotAdmitted:
        raise
    except HTTPException as exc:
        detail = getattr(exc, "detail", "")
        if not isinstance(detail, str):
            try:
                detail = json.dumps(detail, ensure_ascii=False)
            except Exception:
                detail = str(detail)
        raise _TTSNotAdmitted(400, pid[:256], detail[:200]) from exc


def _tts_reject_unhandled_placement(request, reason="该 TTS 入口尚未支持 placement"):
    pid = _tts_header_str(request, _TTS_PLACE_HEADER)
    if pid:
        raise _TTSNotAdmitted(400, pid[:256], reason)


_TTS_SHAPE_HEADER_NAMES = (
    _TTS_PLACE_MODEL_HEADER, _TTS_PLACE_GROUP_HEADER,
    _TTS_PLACE_GPUS_HEADER, _TTS_PLACE_WORKERS_HEADER,
    _TTS_PLACE_MEM_HEADER,
)


def _tts_shape_headers_present(request):
    return any(_tts_header_str(request, name)
               for name in _TTS_SHAPE_HEADER_NAMES)


def _tts_internal_shape_meta(request, model=None):
    """解析仅由本机可信网关/代理回调携带的组形状头（无 placement_id）。

    非受信来源携带任何 X-Aster 形状头一律拒绝，避免伪造组上下文绕过。
    """
    if not _tts_shape_headers_present(request):
        return None
    if not _tts_gateway_dispatched(request):
        raise HTTPException(403, "TTS 组上下文必须来自受信网关代理")

    def bad(reason):
        raise HTTPException(400, reason)

    hmodel = _tts_header_str(request, _TTS_PLACE_MODEL_HEADER)
    target_model = (model or "").strip()
    if hmodel and target_model and hmodel != target_model:
        bad("模型与组上下文不匹配")
    eff_model = hmodel or target_model
    if (not eff_model or len(eff_model) > 128
            or any(ord(c) < 32 or ord(c) == 127 for c in eff_model)):
        bad("缺少或非法 model")
    gid = _tts_header_str(request, _TTS_PLACE_GROUP_HEADER)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", gid):
        bad("group_id 非法")
    gpus = _tts_parse_gpus_header(_tts_header_str(request,
                                                  _TTS_PLACE_GPUS_HEADER))
    if gpus is None:
        bad("gpus 非法")
    raw_workers = _tts_header_str(request, _TTS_PLACE_WORKERS_HEADER)
    if not raw_workers:
        bad("缺少 workers")
    try:
        workers = int(raw_workers)
    except (TypeError, ValueError):
        bad("workers 非法")
    if str(workers) != raw_workers or workers <= 0:
        bad("workers 非法")
    raw_mem = _tts_header_str(request, _TTS_PLACE_MEM_HEADER)
    mem_present = bool(raw_mem)
    mem = 0
    if mem_present:
        try:
            mem = int(raw_mem)
        except (TypeError, ValueError):
            bad("mem_budget_mb 非法")
        if str(mem) != raw_mem or mem < 0:
            bad("mem_budget_mb 非法")
    return {"model": eff_model, "group_id": gid, "gpus": gpus,
            "workers": workers, "mem_budget_mb": mem,
            "mem_present": mem_present}


def _tts_internal_group_resolve(request, model=None, *, require_accepting=True,
                                add_ref=True, allow_missing=False):
    meta = _tts_internal_shape_meta(request, model)
    if meta is None:
        return None
    entry = None
    token = ""
    with _TTS_LEASE_CV:
        for item in _TTS_GROUPS.values():
            if item.get("group_id") == meta["group_id"]:
                entry = item
                break
        if entry is None:
            if allow_missing:
                return {"meta": meta, "entry": None, "token": ""}
            raise HTTPException(503, "TTS 组不存在或已释放")
        if (entry.get("model") != meta["model"]
                or list(entry.get("gpus") or []) != list(meta["gpus"])
                or int(entry.get("workers") or 0) != int(meta["workers"])):
            raise HTTPException(409, "TTS 组形状与上下文不匹配")
        if (meta.get("mem_present")
                and int(meta["mem_budget_mb"])
                != int(entry.get("mem_budget_mb") or 0)):
            raise HTTPException(409, "TTS 组内存预算与上下文不匹配")
        if require_accepting and (
                not entry.get("accepting", True)
                or entry.get("stopping") or entry.get("releasing")):
            raise HTTPException(503, "TTS 组已停止新放置")
        if add_ref:
            entry["users"] = int(entry.get("users") or 0) + 1
            token = f"{entry['id']}:{int(entry.get('epoch') or 0)}"
            _TTS_LEASE_CV.notify_all()
    return {"meta": meta, "entry": entry, "token": token}


def _node_legacy_placement_blocked(domain):
    """节点域已有中心 placement 组租约/hold 时，拒绝无 placement 头的 legacy 请求，
    防止旧直连绕过组 hold 使用同一张卡（不与 adopt 双轨）。"""
    if APP_ROLE != "node":
        return False
    dom = str(domain or "").upper()
    if dom == "TTS":
        with _TTS_LEASE_CV:
            return any(isinstance(e, dict) for e in _TTS_GROUPS.values())
    if dom in ("IMG", "VID"):
        with _IMG_GROUPS_LOCK:
            for e in _IMG_GROUPS.values():
                if not isinstance(e, dict):
                    continue
                ed = str(e.get("domain") or "IMG").upper()
                if (dom == "VID" and ed == "VID") or (dom == "IMG" and ed == "IMG"):
                    return True
            return False
    if dom == "ASR":
        with _ASR_GROUPS_LOCK:
            return any(isinstance(e, dict) for e in _ASR_GROUPS.values())
    return False


def _tts_request_group_context(request, model=None):
    """返回受信组上下文：中心 placement 走 adopt；本机网关代理回调按已 adopt
    的本地组引用，绝不走 legacy acquire(default)。"""
    if _tts_header_str(request, _TTS_PLACE_HEADER):
        return _tts_adopt_placement(request, model)
    resolved = _tts_internal_group_resolve(
        request, model, require_accepting=True, add_ref=True)
    if resolved is None:
        if _node_legacy_placement_blocked("TTS"):
            raise HTTPException(
                503, "TTS 已启用中心放置，拒绝无 placement 的旧直连请求")
        return None
    entry = resolved["entry"]
    return {"entry": entry, "token": resolved["token"],
            "model": entry["model"]}


def _tts_reject_unhandled_group_context(request, reason="该 TTS 入口尚未支持组上下文"):
    if not _tts_shape_headers_present(request):
        return
    if not _tts_gateway_dispatched(request):
        raise HTTPException(403, "TTS 组上下文必须来自受信网关代理")
    raise HTTPException(400, reason)


def _tts_group_request_release(group_id_or_lid):
    """停止组新放置；仅当组引用/active/pending 全 0 时才启动整组释放重试。"""
    ready_entry = None
    with _TTS_LEASE_CV:
        entry = _TTS_GROUPS.get(str(group_id_or_lid))
        if entry is None:
            for item in _TTS_GROUPS.values():
                if item.get("group_id") == str(group_id_or_lid):
                    entry = item
                    break
        if entry is None:
            return False
        entry["accepting"] = False
        entry["stopping"] = True
        entry["releasing"] = True
        entry["release_token"] = f"{entry['id']}:{int(entry.get('epoch') or 0)}"
        if (not entry.get("users") and not entry.get("active")
                and not entry.get("pending")):
            ready_entry = entry
        _TTS_LEASE_CV.notify_all()
    if ready_entry is None:
        return False
    _tts_group_start_release_retry(ready_entry)
    return True


def _tts_group_start_release_retry(entry=None):
    if not isinstance(entry, dict):
        return
    lid = str(entry.get("id") or "")
    ep = int(entry.get("epoch") or 0)
    key = _tts_group_key(entry)
    with _TTS_LEASE_CV:
        cur = _TTS_GROUPS.get(key)
        if (cur is None or str(cur.get("id") or "") != lid
                or int(cur.get("epoch") or 0) != ep
                or not cur.get("stopping") or not cur.get("releasing")
                or cur.get("release_token") != f"{lid}:{ep}"
                or cur.get("users") or cur.get("active") or cur.get("pending")):
            return
        _tts_group_stop_event_locked(key)
        threads = _TTS_GROUP_THREADS.setdefault(key, {})
        t = threads.get("release")
        if t is not None and t.is_alive():
            return
        t = threading.Thread(target=_tts_group_release_retry,
                             args=(lid, ep, key), daemon=True,
                             name=f"tts-group-release-{str(cur.get('group_id'))[:12]}")
        threads["release"] = t
        t.start()


def _tts_group_release_retry(lid, ep, key=None):
    with _TTS_LEASE_CV:
        if key is not None and key in _TTS_GROUPS:
            cur = _TTS_GROUPS.get(key)
        else:
            # 有保护的回退：按 (id, epoch) 精确定位，不碰同 lease 的其它 epoch
            cur = _tts_group_lookup_locked(lid, ep)
        if (cur is None or str(cur.get("id") or "") != str(lid)
                or int(cur.get("epoch") or 0) != int(ep)):
            # 组已 finish/不存在：绝不重建孤儿 stop event/线程
            return
        # 清理键贯穿：stop event 必须挂在 entry 自己的 store key 上，
        # 否则完成清理按该键弹出后会留下残留
        key = _tts_group_key(cur)
        stop_ev = _TTS_GROUP_STOP.get(key)
        if stop_ev is None:
            stop_ev = _tts_group_stop_event_locked(key)
    while True:
        if stop_ev.is_set():
            return
        if _tts_group_release_current(lid, ep, key=key):
            return
        if stop_ev.wait(5):
            return


def _tts_group_prepare_ready(entry):
    """确保 placement 组 worker/模型就绪（不 acquire/不直接释放引用）。"""
    if not isinstance(entry, dict):
        return False
    if not _tts_begin_request(timeout=600, group=entry):
        return False
    _tts_end_request(group=entry)
    return True


def _tts_group_gateway_path(path, entry):
    query = urllib.parse.urlencode({
        "model": entry.get("model") or "",
        "group_id": entry.get("group_id") or "",
        "gpus": ",".join(str(g) for g in (entry.get("gpus") or [])),
        "workers": str(int(entry.get("workers") or 0)),
        "mem_budget_mb": str(int(entry.get("mem_budget_mb") or 0)),
    })
    return f"{path}?{query}"


def _tts_gpu_compute_apps():
    """查询 GPU 计算进程 [(pid, gpu_index)]；nvidia-smi 不可用返回 None。"""
    try:
        gpu_out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        if gpu_out.returncode != 0:
            return None
        uuid_to_idx = {}
        for line in gpu_out.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                uuid_to_idx[parts[1]] = int(parts[0])
        app_out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        if app_out.returncode != 0:
            return None
        out = []
        for line in app_out.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            idx = uuid_to_idx.get(parts[1])
            if idx is None:
                continue
            out.append((pid, idx))
        return out
    except Exception:
        return None


def _tts_gpu_release_verified(entry):
    """整组释放前的显存/进程核验：BFF worker 已停且组卡上无残留 TTS 计算进程。"""
    specs = entry.get("worker_specs") or []
    if specs and not _tts_local_workers_stopped(specs=specs):
        return False
    apps = _tts_gpu_compute_apps()
    if apps is None:
        return False
    gpus = set(int(g) for g in (entry.get("gpus") or []))
    markers = ("tts_service.app", "tts_multi.workers", "audiocpp_server")
    for pid, idx in apps:
        if idx not in gpus:
            continue
        argv = _read_proc_argv(pid)
        if not argv:
            return False
        joined = " ".join(str(a) for a in argv)
        if any(marker in joined for marker in markers):
            return False
    return True


def _tts_group_release_once(entry):
    """组空闲后：停止/卸载组 worker -> 显存核验 -> 中心整组 release -> 同 token unblock。"""
    lid = entry["id"]
    ep = int(entry["epoch"])
    key = _tts_group_key(entry)
    with _TTS_LEASE_CV:
        cur = _TTS_GROUPS.get(key)
        if (cur is None or str(cur.get("id") or "") != str(lid)
                or int(cur.get("epoch") or 0) != ep
                or cur.get("release_token") != f"{lid}:{ep}"
                or not cur.get("releasing")):
            return
        if cur.get("users") or cur.get("active") or cur.get("pending"):
            raise RuntimeError("TTS 组仍存在在途引用，禁止释放")
        snap = copy.deepcopy(cur)
        resume_token = cur.get("hold_token")
        unblock_pending = (cur.get("center_released") is True
                           and bool(resume_token))
    if unblock_pending:
        _tts_gateway_unblock(resume_token)
        return
    if snap.get("orphan_only"):
        # 本地安装冲突/形状失败的孤儿：未绑定真实资源，只回收中心租约，
        # 不触碰同组/同 lease 的既有 active 账本与 worker。
        _center_release_group_lease(lid, ep)
        return
    model = snap["model"]
    gid = snap["group_id"]
    gpus = list(snap["gpus"])
    workers = int(snap["workers"])
    specs = list(snap.get("worker_specs") or [])
    if model == "qwen3-tts" and specs:
        # 本地只停本组 specs，禁止全局 _tts_stop 影响其它组
        _tts_stop(specs=specs, reset_error=False)
        if not _tts_local_workers_stopped(specs=specs):
            raise RuntimeError("TTS 本地组 worker/端口未全部释放")

    # 所有模型（含经网关 qwen3-tts 代理的路径）都走网关组作用域
    # hard/hold 卸载与健康核验，确保 qwen 代理 worker/resident 一并退出。
    path = _tts_group_gateway_path("/api/queue", snap)
    queue = _tts_gateway_json(path, timeout=10)
    targets = queue.get("targets")
    if not isinstance(targets, dict) or type(queue.get("loading_total")) is not int:
        raise RuntimeError("TTS 网关组队列状态不完整")
    if queue["loading_total"] != 0:
        raise RuntimeError("TTS 网关组仍在加载")
    for target in targets.values():
        if not isinstance(target, dict):
            raise RuntimeError("TTS 网关组目标状态非法")
        active, waiting = target.get("active"), target.get("waiting")
        if (type(active) is not int or type(waiting) is not int
                or active != 0 or waiting != 0):
            raise RuntimeError("TTS 网关组仍有在途/等待请求或计数非法")
    health_path = _tts_group_gateway_path("/health", snap)
    budget_health = _tts_gateway_json(health_path, timeout=10)
    budget = budget_health.get("hard_release_budget_s")
    if type(budget) is not int or not 1 <= budget <= 86340:
        raise RuntimeError("TTS 网关 hard_release_budget_s 缺失或非法")
    hard_timeout = max(1800, budget + 60)
    with _TTS_LEASE_CV:
        cur = _TTS_GROUPS.get(key)
        if (cur is None or str(cur.get("id") or "") != str(lid)
                or int(cur.get("epoch") or 0) != ep
                or cur.get("release_token") != f"{lid}:{ep}"):
            return
        hold_token = cur.get("hold_token") or uuid.uuid4().hex
        cur["hold_token"] = hold_token
        cur["operation_id"] = hold_token
    held = False
    released = False
    try:
        result = _tts_gateway_json(
            "/api/unload", method="POST", timeout=hard_timeout,
            payload={"hard": True, "hold": True, "hold_token": hold_token,
                     "operation_id": hold_token, "model": model,
                     "group_id": gid, "gpus": gpus, "workers": workers,
                     "mem_budget_mb": int(snap.get("mem_budget_mb") or 0)})
        held = (result.get("hold") is True
                and result.get("blocked") is True)
        if (result.get("ok") is not True or not held
                or result.get("hold_token") != hold_token
                or result.get("skipped") != []):
            raise RuntimeError("TTS 网关组 hard/hold 未全部确认")
        health = _tts_gateway_json(health_path, timeout=10)
        worker_map = health.get("workers")
        if health.get("ok") is not True or health.get("resident") is not None:
            raise RuntimeError("TTS 网关组仍有驻留模型或健康状态未知")
        if (not isinstance(worker_map, dict) or not worker_map
                or any(type(v) is not int or v != 0
                       for v in worker_map.values())):
            raise RuntimeError("TTS 网关组 worker 未全部退出")
        generation = result.get("generation")
        blocked = health.get("blocked")
        if (type(generation) is not int
                or health.get("hold_state") != "held"
                or health.get("hold_generation") != generation
                or not isinstance(blocked, dict)
                or set(blocked) != set(worker_map)
                or any(v is not True for v in blocked.values())):
            raise RuntimeError("TTS 网关组 hold 代次或阻塞状态不匹配")
        if type(health.get("loading_total")) is not int                 or health["loading_total"] != 0:
            raise RuntimeError("TTS 网关组仍有加载任务")
        if not _tts_gpu_release_verified(snap):
            raise RuntimeError("TTS 组显存未确认释放")
        _center_release_group_lease(lid, ep)
        released = True
        with _TTS_LEASE_CV:
            cur = _TTS_GROUPS.get(key)
            if (cur is not None and str(cur.get("id") or "") == str(lid)
                    and cur.get("release_token") == f"{lid}:{ep}"):
                cur["center_released"] = True
    finally:
        if held and released:
            _tts_gateway_unblock(hold_token)


def _center_release_group_lease(lid, ep):
    try:
        _center_lease_post("/api/cluster/lease/release",
                           {"lease_id": lid, "epoch": int(ep),
                            "domain": "TTS"}, timeout=15)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise


def _tts_group_finish_release(lid, ep, key=None):
    """整组释放完成后的清理：按该 entry 自己的 store key 弹出三个映射。

    key 给定时只认该 key 且 (id, epoch) 匹配的 entry，不匹配即视为已清理，
    绝不回退去猜别的 key；key 缺省才按 (id, epoch) 回退，且只清理
    release_token 匹配、处于 releasing 的 entry——不会弹掉同 lease_id 的
    其它 epoch，也不触碰同 group_id 的原 active 组。
    """
    lid = str(lid)
    ep = int(ep)
    token = f"{lid}:{ep}"
    stop_ev = None
    with _TTS_LEASE_CV:
        cur = None
        if key is not None:
            cand = _TTS_GROUPS.get(key)
            if (cand is not None and str(cand.get("id") or "") == lid
                    and int(cand.get("epoch") or 0) == ep):
                cur = cand
        else:
            cur = _tts_group_lookup_locked(lid, ep)
        if cur is None:
            return
        if (cur.get("release_token") != token
                or not cur.get("releasing")):
            return
        key = _tts_group_key(cur)
        _TTS_GROUPS.pop(key, None)
        _TTS_GROUP_THREADS.pop(key, None)
        stop_ev = _TTS_GROUP_STOP.pop(key, None)
        _TTS_LEASE_CV.notify_all()
    if stop_ev is not None:
        stop_ev.set()


def _tts_group_release_current(lid, ep, key=None):
    with _TTS_RELEASE_LOCK:
        with _TTS_LEASE_CV:
            cur = None
            if key is not None:
                cand = _TTS_GROUPS.get(key)
                if (cand is not None and str(cand.get("id") or "") == str(lid)
                        and int(cand.get("epoch") or 0) == int(ep)):
                    cur = cand
            if cur is None:
                cur = _tts_group_lookup_locked(lid, ep)
            if cur is None:
                return True
            if int(cur.get("epoch") or 0) != int(ep):
                return True
            if (not cur.get("stopping") or not cur.get("releasing")
                    or cur.get("release_token") != f"{lid}:{int(ep)}"):
                return True
            if cur.get("users") or cur.get("active") or cur.get("pending"):
                return False
            snap = copy.deepcopy(cur)
            key = _tts_group_key(cur)
            threads = _TTS_GROUP_THREADS.setdefault(key, {})
            threads["release"] = threading.current_thread()
        try:
            _tts_group_release_once(snap)
        except Exception as e:
            logger.warning(f"TTS 组安全释放未完成: {str(e)[:160]}")
            return False
        # 清理键贯穿：完成清理只认刚释放的 entry 自己的 store key
        _tts_group_finish_release(lid, int(ep), key=key)
        return True


# ==================== IMG/VID 节点 adopt 与结果回源（0.39.83 Task8） ====================
# 共享 BFF 单驻留：同一时刻只驻留一个直连服务或 ComfyUI；Tela/k6 是每卡一个实例的
# 槽位池。携带 X-Aster-Placement-Id 的请求只向中心 adopt（绝不 acquire(default)），
# adopt 后照常进入同一个 queue_sched 目标（同模型插队/不抢占语义不变）；组卡必须与
# 真实服务用卡一致：单卡/多卡组按组卡启动服务，实例池按组卡选槽。无 placement 头的
# legacy 请求不进入本段任何分支。
PlacementNotAdmitted = _TTSNotAdmitted   # 复用已注册的 not_admitted 异常处理器

_IMG_GROUPS = {}              # lease_id -> 组租约 entry（adopt 后安装）
_IMG_GROUPS_LOCK = threading.RLock()
_IMG_GROUP_RELEASE_LOCK = threading.Lock()
_IMG_GROUP_THREADS = {}       # lease_id -> {"renew": Thread, "release": Thread}
_IMG_GROUP_STOP = {}          # store_key -> threading.Event（keepalive 停止事件）
_IMG_SVC_STOP_GEN = {}        # svc_key -> 单调递增停服代次（bind 探测窗口 TOCTOU）
_SERVICE_GPUS = {}            # svc_key -> start_service 实际使用的 GPU 列表（只读记录）
_SERVICE_GPUS_LOCK = threading.RLock()
_IMG_PLACEMENT_TLS = threading.local()
# 实例池模型：模型键 -> 每卡一个实例的服务键（与 SlotPool 一致）
_IMG_POOL_SERVICES = {"h3v": ("h3v", "h3v2"), "k6": ("k6", "k6b", "k6c", "k6d")}
_IMG_K6_SLOT_INDEX = {"k6": 0, "k6b": 1, "k6c": 2, "k6d": 3}
# 真实服务至少需要的卡数（Raylight 双卡 USP 固定两张）
_IMG_SVC_MIN_CARDS = {"h3ray": 2}


class _ImgAdoptUncertain(HTTPException):
    """adopt 已向中心发出后结果不明/已成功但安装失败：不得包装成 not_admitted。"""


def _img_int_gpus(raw):
    out = []
    if raw is None:
        return out
    if isinstance(raw, str):
        raw = [p.strip() for p in raw.split(",") if p.strip()]
    if isinstance(raw, (int,)) and not isinstance(raw, bool):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return []
    for item in raw:
        if isinstance(item, bool):
            return []
        try:
            g = int(item)
        except (TypeError, ValueError):
            return []
        if g < 0:
            return []
        if g not in out:
            out.append(g)
    return out


def _img_model_cfg_gpus(model):
    img_models = _settings.get("img_models") or {}
    row = img_models.get(model) if isinstance(img_models, dict) else None
    if not isinstance(row, dict):
        return []
    return _img_int_gpus(row.get("gpus"))


def _img_svc_real_gpus(svc_key):
    """服务按当前配置实际会使用的 GPU（与 start_service 选卡逻辑一致，只读）。

    返回 [] 表示配置非法/无法确定。实例池实例返回该实例的单卡。
    """
    svc = SERVICES.get(svc_key)
    if not isinstance(svc, dict):
        return []
    cfg = _img_model_cfg_gpus(svc_key)
    if svc_key in _IMG_K6_SLOT_INDEX:
        k6g = _img_model_cfg_gpus("k6")
        idx = _IMG_K6_SLOT_INDEX[svc_key]
        if idx < len(k6g):
            return [k6g[idx]]
        return _img_int_gpus((svc.get("env") or {}).get("CUDA_VISIBLE_DEVICES"))
    if svc_key == "h3v2" and not cfg:
        cfg = _img_model_cfg_gpus("h3v")
    if svc_key in ("h3t", "h3v", "h3v2"):
        if svc_key == "h3v2":
            if len(cfg) >= 2:
                tela = str(cfg[1])
            elif cfg:
                tela = "0" if int(cfg[0]) == 1 else "1"
            else:
                tela = "0"
        elif cfg:
            tela = str(cfg[0])
        else:
            tela = "1" if svc_key in ("h3t", "h3v") else "0"
        return _img_int_gpus(tela)
    if svc_key == "h3ray":
        return list(cfg[:2]) if len(cfg) >= 2 else [0, 1]
    if cfg:
        return list(cfg)
    return _img_int_gpus((svc.get("env") or {}).get("CUDA_VISIBLE_DEVICES"))


def _img_group_binding_plan(meta, domain, backend=None):
    """按本地有效配置校验 placement 组形状，并给出真实服务绑定方案。

    任何不符都抛 not_admitted(400)（未接单、未执行）：组必须是本节点配置生成的
    不可变组且形状一致；直连服务按组卡启动（实例池按组卡选槽，Raylight 必须双卡）；
    ComfyUI 的可见 GPU 必须与组卡一致（不按请求改写 ComfyUI 的卡）。
    """
    pid = meta["placement_id"]
    model = meta["model"]
    gid = meta["group_id"]
    gpus = list(meta["gpus"])
    dom = str(domain or "").upper()
    spec = MODELS.get(model)
    if (dom not in ("IMG", "VID")
            or model not in _CLUSTER_MODEL_DOMAINS.get(dom, ())
            or not isinstance(spec, dict)):
        raise PlacementNotAdmitted(400, pid, "不支持的模型/域")
    cfg = _cluster_local_server_cfg()
    dom_cfg = ((cfg.get("domains") or {}).get(dom)
               if isinstance(cfg, dict) else None)
    if not isinstance(dom_cfg, dict) or dom_cfg.get("enabled") is not True:
        raise PlacementNotAdmitted(400, pid, f"{dom} 域未启用")
    try:
        groups = placement.group_candidates(cfg, dom, model, None)
    except Exception:
        groups = []
    matched = None
    for g in groups:
        if isinstance(g, dict) and g.get("group_id") == gid:
            matched = g
            break
    if matched is None:
        raise PlacementNotAdmitted(400, pid, "模型/组未在本节点配置")
    if (list(matched.get("gpus") or []) != gpus
            or int(matched.get("workers") or 0) != int(meta["workers"])
            or int(matched.get("mem") or 0) != int(meta["mem_budget_mb"])):
        raise PlacementNotAdmitted(400, pid, "配置组形状与 placement 不匹配")
    svc_key = spec.get("svc")
    use_comfy = (backend == "comfy" or spec.get("comfy_only")) and \
        not spec.get("direct_only")
    if use_comfy:
        try:
            vis = sorted(set(int(g) for g in _comfy_visible_gpus()))
        except Exception:
            vis = None
        if vis != gpus:
            raise PlacementNotAdmitted(
                400, pid, "ComfyUI 可见 GPU 与 placement 组不一致")
        return {"svc": "comfy", "pool": False, "gpus": gpus, "slots": []}
    pool = _IMG_POOL_SERVICES.get(svc_key)
    if pool:
        if len(gpus) != 1:
            raise PlacementNotAdmitted(400, pid, "实例池模型只接受单卡组")
        # 只在当前实际存在的池槽（按配置卡数）里按组卡选槽
        active = set(_img_pool_active_slots(svc_key))
        slots = [s for s in pool if s in active
                 and _img_svc_real_gpus(s) == gpus]
        if not slots:
            raise PlacementNotAdmitted(400, pid, "placement 组卡不在本节点实例池")
        return {"svc": svc_key, "pool": True, "gpus": gpus, "slots": slots}
    if len(gpus) < _IMG_SVC_MIN_CARDS.get(svc_key, 1):
        raise PlacementNotAdmitted(400, pid, "真实服务所需卡数与 placement 组不一致")
    real = _img_svc_real_gpus(svc_key)
    if not real or not set(gpus) <= set(real):
        raise PlacementNotAdmitted(400, pid, "placement 组卡不在本节点模型配置内")
    return {"svc": svc_key, "pool": False, "gpus": gpus, "slots": []}


def _img_placement_current():
    ctx = getattr(_IMG_PLACEMENT_TLS, "ctx", None)
    return ctx if isinstance(ctx, dict) else None


def _img_placement_tls_clear():
    for name in ("ctx", "adopting", "adopted"):
        try:
            delattr(_IMG_PLACEMENT_TLS, name)
        except AttributeError:
            pass


def _img_ctx_targets(svc_key):
    """当前 placement 上下文是否要求由该（非实例池）服务承载。"""
    ctx = _img_placement_current()
    if ctx is None:
        return False
    plan = ctx.get("plan") or {}
    return plan.get("svc") == svc_key and not plan.get("pool")


def _img_ctx_overrides_gpus(svc_key):
    return _img_ctx_targets(svc_key) and bool(_img_placement_current().get("gpus"))


def _img_ctx_expected_gpus(svc_key):
    """当前 placement 上下文要求该服务使用的组卡；不要求/不匹配槽返回 None。

    非实例池服务要求 plan.svc == svc_key；实例池只要求 svc_key 是 plan.slots 中的槽。
    """
    ctx = _img_placement_current()
    if ctx is None:
        return None
    plan = ctx.get("plan") or {}
    if plan.get("pool"):
        slots = list(plan.get("slots") or [])
        if svc_key not in slots:
            return None
    elif plan.get("svc") != svc_key:
        return None
    return [int(g) for g in ctx.get("gpus") or []]


def _img_ctx_needs_restart(svc_key):
    """驻留实例的实际用卡与 placement 组卡不一致（或未知）时不得复用。"""
    expected = _img_ctx_expected_gpus(svc_key)
    if not expected:
        return False
    with _SERVICE_GPUS_LOCK:
        cur = _SERVICE_GPUS.get(svc_key)
    return (cur is None
            or sorted(int(g) for g in cur) != sorted(expected))


def _img_pool_slot_match():
    """实例池按组卡选槽：只在 placement 上下文且模型为实例池模型时限定槽位。"""
    ctx = _img_placement_current()
    if ctx is None:
        return None
    plan = ctx.get("plan") or {}
    if not plan.get("pool"):
        return None
    allowed = set(plan.get("slots") or [])
    return lambda slot: slot in allowed


def _img_record_service_gpus(svc_key, env=None):
    """记录服务实例实际使用的 GPU：优先本次启动 env，其次 /proc/<pid>/environ；
    读取不到则不记录（调用方按“用卡未知”处理）。"""
    gpus = None
    if env is not None:
        gpus = _img_gpus_from_env(svc_key, env)
    else:
        try:
            pid = _read_pid(svc_key)
        except Exception:
            pid = None
        if pid:
            try:
                with open(f"/proc/{int(pid)}/environ", "rb") as f:
                    items = f.read().split(b"\0")
                proc_env = {}
                for item in items:
                    if b"=" in item:
                        k, v = item.split(b"=", 1)
                        try:
                            proc_env[k.decode("ascii", "ignore")] = v.decode(
                                "ascii", "ignore")
                        except Exception:
                            continue
                gpus = _img_gpus_from_env(svc_key, proc_env)
            except Exception:
                gpus = None
    if not gpus:
        return
    with _SERVICE_GPUS_LOCK:
        _SERVICE_GPUS[svc_key] = list(gpus)


def _img_gpus_from_env(svc_key, env):
    if not isinstance(env, dict):
        return []
    if svc_key in ("h3t", "h3v", "h3v2"):
        return _img_int_gpus(env.get("TELA_GPU"))
    if svc_key == "h3ray":
        return _img_int_gpus(env.get("RAYLIGHT_GPUS"))
    return _img_int_gpus(env.get("CUDA_VISIBLE_DEVICES"))


@contextlib.contextmanager
def _img_placement_scope(ctx):
    """worker 线程接管请求线程移交的 placement 上下文（不再 adopt）。"""
    old = getattr(_IMG_PLACEMENT_TLS, "ctx", None)
    _IMG_PLACEMENT_TLS.ctx = ctx
    try:
        yield ctx
    finally:
        _IMG_PLACEMENT_TLS.ctx = old


def _img_group_new_entry_locked(meta, dom, plan, lid, ep, exp, users=1,
                                resident=False, orphan_only=False,
                                store_key=None):
    entry = {
        "id": lid, "epoch": int(ep), "expires": float(exp),
        "domain": dom, "model": meta["model"], "group_id": meta["group_id"],
        "gpus": list(meta["gpus"]), "workers": int(meta["workers"]),
        "mem_budget_mb": int(meta["mem_budget_mb"]),
        "placement_id": meta["placement_id"],
        "users": int(users), "resident": bool(resident), "svc": None,
        "svc_gpus": [], "pool": bool(plan.get("pool")),
        # never_bound：只在创建时置位，首次绑定服务后永久 False（释放核验口径依据）
        "never_bound": not resident,
        "plan_svc": (plan or {}).get("svc"),
        "plan_slots": list((plan or {}).get("slots") or []),
        "accepting": True, "stopping": bool(orphan_only),
        "releasing": bool(orphan_only),
        "release_pending": False, "center_released": False,
        "release_reason": "orphan" if orphan_only else None,
        "state_gen": 0,
        "orphan_only": bool(orphan_only), "created": time.time(),
    }
    key = str(store_key) if store_key is not None else str(lid)
    if store_key is not None:
        entry["_store_key"] = key
    _IMG_GROUPS[key] = entry
    return entry


def _img_group_lookup_locked(lease_id, epoch=None):
    """按 (lease_id, epoch) 定位组记录；支持同 lease_id 新 epoch 的隔离 key。"""
    lid = str(lease_id or "")
    primary = _IMG_GROUPS.get(lid)
    if epoch is None:
        return primary
    try:
        ep = int(epoch)
    except (TypeError, ValueError):
        return None
    if primary is not None and int(primary.get("epoch") or 0) == ep:
        return primary
    for item in _IMG_GROUPS.values():
        if (item is not primary and str(item.get("id") or "") == lid
                and int(item.get("epoch") or 0) == ep):
            return item
    return None


def _img_group_key(entry):
    if not isinstance(entry, dict):
        return ""
    return str(entry.get("_store_key") or entry.get("id") or "")


def _img_group_bump_locked(entry):
    """在 _IMG_GROUPS_LOCK 下递增条目的状态代次（可变身份状态变更均需调用）。"""
    if isinstance(entry, dict):
        entry["state_gen"] = int(entry.get("state_gen") or 0) + 1


def _img_svc_stop_bump(svc_key):
    """停服入口调用：单调递增该服务的停服代次（在真正停服/取释放锁之前调用）。"""
    key = str(svc_key or "")
    if not key:
        return
    with _IMG_GROUPS_LOCK:
        _IMG_SVC_STOP_GEN[key] = int(_IMG_SVC_STOP_GEN.get(key) or 0) + 1


def _img_svc_stop_gen_locked(svc_key):
    return int(_IMG_SVC_STOP_GEN.get(str(svc_key or "")) or 0)


_IMG_GROUP_STATE_FIELDS = (
    "resident", "svc", "svc_gpus", "releasing", "stopping",
    "release_pending", "superseded_by", "accepting", "release_reason",
    "never_bound", "center_released",
)


def _img_group_state(entry):
    """可变身份状态快照（用于锁外探针后 TOCTOU 复核与 generation 校验）。"""
    if not isinstance(entry, dict):
        return None
    out = {}
    for field in _IMG_GROUP_STATE_FIELDS:
        val = entry.get(field)
        if field == "svc_gpus":
            val = copy.deepcopy(list(val or []))
        out[field] = val
    out["users"] = int(entry.get("users") or 0)
    out["epoch"] = int(entry.get("epoch") or 0)
    out["store_key"] = _img_group_key(entry)
    out["state_gen"] = int(entry.get("state_gen") or 0)
    return out


def _img_group_snapshot(lease_id):
    with _IMG_GROUPS_LOCK:
        entry = _img_group_lookup_locked(lease_id)
        return copy.deepcopy(entry) if entry is not None else None


def _img_group_stop_event_locked(lid):
    ev = _IMG_GROUP_STOP.get(lid)
    if ev is None:
        ev = threading.Event()
        _IMG_GROUP_STOP[lid] = ev
    return ev


def _img_group_stop_keepalive_locked(entry):
    """停止该条目的旧 keepalive 线程（只按 _store_key 唯一键，不影响同 lease_id 主条目）。"""
    if not isinstance(entry, dict):
        return
    key = _img_group_key(entry)
    if not key:
        return
    ev = _IMG_GROUP_STOP.pop(key, None)
    if ev is not None:
        ev.set()


def _img_group_cancel_release_retry_locked(entry):
    """通知该条目的释放重试线程退出（若仍在等待）；释放线程使用独立事件。"""
    if not isinstance(entry, dict):
        return
    key = _img_group_key(entry)
    threads = _IMG_GROUP_THREADS.get(key) or {}
    ev = threads.get("release_stop")
    if ev is not None:
        ev.set()


def _img_group_start_renewer(entry):
    """组租约续期：驻留/等待期间每 600s 续 1800s；中心 4xx 视为撤销，停止新放置。

    确定性替换旧 keepalive：为旧线程 set 其专属事件、创建新事件与新线程，
    避免重 adopt 时因旧线程短暂仍 alive 而丢失续期。
    """
    lid = str(entry.get("id") or "")
    if not lid:
        return
    key = _img_group_key(entry) or lid
    with _IMG_GROUPS_LOCK:
        threads = _IMG_GROUP_THREADS.setdefault(key, {})
        old_ev = _IMG_GROUP_STOP.pop(key, None)
        if old_ev is not None:
            old_ev.set()
        ev = threading.Event()
        _IMG_GROUP_STOP[key] = ev
        t = threading.Thread(target=_img_group_keepalive,
                             args=(lid, int(entry.get("epoch") or 0), ev),
                             daemon=True,
                             name=f"img-group-renew-{lid[:12]}")
        threads["renew"] = t
        t.start()


def _img_group_keepalive(lid, ep, stop_ev=None):
    if stop_ev is None:
        with _IMG_GROUPS_LOCK:
            entry0 = _img_group_lookup_locked(lid, ep)
            key0 = _img_group_key(entry0) if entry0 is not None else str(lid)
            stop_ev = _IMG_GROUP_STOP.get(key0)
            if stop_ev is None:
                stop_ev = _IMG_GROUP_STOP.get(str(lid))
            if stop_ev is None:
                stop_ev = _img_group_stop_event_locked(key0)
    while True:
        if stop_ev.wait(600):
            return
        ready = None
        with _IMG_GROUPS_LOCK:
            entry = _img_group_lookup_locked(lid, ep)
            if entry is None or int(entry.get("epoch") or 0) != int(ep):
                return
            if entry.get("releasing"):
                continue
            dom = entry.get("domain") or "IMG"
        try:
            d = _center_lease_post(
                "/api/cluster/lease/renew",
                {"lease_id": lid, "epoch": int(ep), "domain": dom,
                 "ttl_s": 1800}, timeout=15)
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                logger.warning(
                    f"IMG/VID 组租约已撤销（HTTP {e.code}）：{lid}:{ep}，停止新放置")
                with _IMG_GROUPS_LOCK:
                    entry = _img_group_lookup_locked(lid, ep)
                    if (entry is not None
                            and int(entry.get("epoch") or 0) == int(ep)):
                        entry["accepting"] = False
                        entry["stopping"] = True
                        entry["releasing"] = True
                        entry["release_reason"] = "revoked"
                        _img_group_bump_locked(entry)
                        if not entry.get("users") and not entry.get("resident"):
                            ready = copy.deepcopy(entry)
                if ready is not None:
                    _img_group_start_release_retry(ready)
                return
            continue
        except Exception:
            continue
        with _IMG_GROUPS_LOCK:
            entry = _img_group_lookup_locked(lid, ep)
            if (entry is not None
                    and int(entry.get("epoch") or 0) == int(ep)):
                try:
                    exp = float((d or {}).get("expires_at") or 0.0)
                except (TypeError, ValueError):
                    exp = 0.0
                if exp > 0:
                    entry["expires"] = exp


def _img_adopt_placement(request, domain, model=None, backend=None):
    """携带 X-Aster-Placement-Id 时只向中心 adopt，绝不回退 acquire(default)。"""
    meta = _tts_placement_meta_from_request(request, model)
    if meta is None:
        if _node_legacy_placement_blocked(domain):
            raise HTTPException(
                503, "IMG/VID 已启用中心放置，拒绝无 placement 的旧直连请求")
        return None
    pid = meta["placement_id"]
    dom = str(domain or "").upper()
    plan = _img_group_binding_plan(meta, dom, backend)
    if APP_ROLE != "node":
        raise PlacementNotAdmitted(503, pid, "仅节点角色支持 placement adopt")
    center, token = _node_center_creds()
    if not center or not token:
        raise PlacementNotAdmitted(503, pid, "节点缺少中心地址或 Agent 令牌")
    payload = {
        "placement_id": pid, "request_id": meta["request_id"],
        "attempt_id": meta["attempt_id"], "domain": dom,
        "model": meta["model"], "group_id": meta["group_id"],
        "gpus": list(meta["gpus"]), "workers": int(meta["workers"]),
        "mem_budget_mb": int(meta["mem_budget_mb"]),
    }
    # 与整组释放串行化：adopt 的中心调用与本地安装期间不得有同租约的 release 在途；
    # 孤儿 entry 的释放重试在锁外启动（重试线程自行获取释放锁）
    pending_orphans = []
    try:
        with _IMG_GROUP_RELEASE_LOCK:
            _IMG_PLACEMENT_TLS.adopting = True
            try:
                d = _center_lease_post("/api/cluster/lease/adopt", payload, timeout=15)
            except urllib.error.HTTPError as e:
                # 中心明确返回错误：adopt 未成功、节点未执行；节点契约只允许
                # 400/429/503，404/409/410 映射为 400（不原样透传）。
                if e.code in (404, 409, 410):
                    status = 400
                elif e.code in (400, 429, 503):
                    status = e.code
                else:
                    status = 503
                logger.warning(f"IMG/VID adopt 失败: HTTP {e.code}")
                raise PlacementNotAdmitted(status, pid, f"adopt HTTP {e.code}") from e
            except Exception as e:
                # 网络超时/断连：中心 adopt 结果不明，绝不能伪称未接单（否则中心可能重试）
                logger.warning(f"IMG/VID adopt 结果不明: {str(e)[:160]}")
                raise _ImgAdoptUncertain(503, "adopt 结果不明（中心响应丢失）") from e
            finally:
                _IMG_PLACEMENT_TLS.adopting = False
            if not isinstance(d, dict) or d.get("ok") is not True:
                raise _ImgAdoptUncertain(502, "adopt 响应非法")
            lid = d.get("lease_id")
            ep = d.get("epoch")
            exp = d.get("expires_at")
            lid_ok = (isinstance(lid, str) and bool(lid) and len(lid) <= 128
                      and not any(ord(c) < 32 or ord(c) == 127 for c in lid))
            ep_ok = (not isinstance(ep, bool) and isinstance(ep, int) and ep >= 0)
            exp_ok = (not isinstance(exp, bool)
                      and isinstance(exp, (int, float))
                      and math.isfinite(float(exp)) and float(exp) >= 0)
            shape_ok = (
                str(d.get("domain") or "").upper() == dom
                and d.get("model") == meta["model"]
                and d.get("group_id") == meta["group_id"]
                and list(d.get("gpus") or []) == list(meta["gpus"])
                and d.get("workers") == int(meta["workers"])
                and d.get("mem_budget_mb") == int(meta["mem_budget_mb"]))
            if not (lid_ok and ep_ok and exp_ok and shape_ok):
                # 中心已返回成功，节点必须保留可释放本地 entry 并安排回收，不能回 not_admitted
                orphan = None
                if lid_ok and ep_ok:
                    with _IMG_GROUPS_LOCK:
                        existing = [e for e in _IMG_GROUPS.values()
                                    if isinstance(e, dict)
                                    and str(e.get("id") or "") == lid]
                        if not existing:
                            orphan = _img_group_new_entry_locked(
                                meta, dom, plan, lid, ep,
                                float(exp) if exp_ok else 0.0, users=0,
                                resident=False, orphan_only=True)
                        else:
                            for e in existing:
                                if e.get("orphan_only"):
                                    orphan = copy.deepcopy(e)
                                    break
                if orphan is not None:
                    pending_orphans.append(orphan)
                raise _ImgAdoptUncertain(
                    502, "adopt 响应形状不匹配，已保留本地待释放记录")
            entry = None
            probe_snap = None
            with _IMG_GROUPS_LOCK:
                same_lid = [e for e in _IMG_GROUPS.values()
                            if isinstance(e, dict)
                            and str(e.get("id") or "") == lid]
                if any(e.get("orphan_only") for e in same_lid):
                    # 同租约的孤儿（含隔离 key 的待释放记录）：不得复用其标志，
                    # 拒绝本次 adopt（中心已成功 → 普通错误，不回 not_admitted）
                    raise _ImgAdoptUncertain(503, "同租约本地待释放记录尚未回收")
                entry = next(
                    (e for e in same_lid
                     if int(e.get("epoch") or 0) == int(ep)), None)
                if (entry is not None
                        and (entry.get("domain") != dom
                             or entry.get("model") != meta["model"]
                             or entry.get("group_id") != meta["group_id"])):
                    # 同 lease_id 在本地对应另一个组：账本冲突，拒绝复用
                    raise _ImgAdoptUncertain(409, "同 lease_id 对应不同组，拒绝复用")
                if entry is None and same_lid:
                    # 本地存在同 lease_id 的其它 epoch 记录：保留旧账本，
                    # 为新 epoch 建隔离可释放 entry 并拒绝复用
                    orphan = _img_group_new_entry_locked(
                        meta, dom, plan, lid, ep, float(exp), users=0,
                        resident=False, orphan_only=True,
                        store_key=f"{lid}:{int(ep)}")
                    pending_orphans.append(copy.deepcopy(orphan))
                    raise _ImgAdoptUncertain(409, "同 lease_id epoch 不匹配")
                if entry is None:
                    entry = _img_group_new_entry_locked(
                        meta, dom, plan, lid, ep, float(exp), users=1)
                else:
                    probe_snap = copy.deepcopy(entry)
                probe_state = _img_group_state(entry)
            if probe_snap is not None:
                # 存活探测在锁外执行（confirm=True 二次确认，避免假阴性不可逆标死）
                service_live = bool(
                    probe_snap.get("resident")
                    and not probe_snap.get("superseded_by")
                    and _img_group_bound_service_live(probe_snap, confirm=True))
                with _IMG_GROUPS_LOCK:
                    cur = _img_group_lookup_locked(lid, ep)
                    if (cur is None
                            or _img_group_state(cur) != probe_state):
                        # 探测窗口内并发 bind/stop/release_svc 等改变状态：
                        # 放弃本次探测结论，不覆盖新状态
                        raise _ImgAdoptUncertain(
                            409, "adopt 探测期间本地组账本发生变化")
                    entry = cur
                    # 中心已确认该租约有效：恢复接单。只有确认旧绑定服务仍真实
                    # 存活且用卡==组卡（且未被新组接管）才可清释放标记并保持驻留；
                    # 否则清除 stale resident 并保留 release_pending 以便失败时释放。
                    entry["users"] = int(entry.get("users") or 0) + 1
                    entry["expires"] = max(float(entry.get("expires") or 0.0),
                                           float(exp))
                    entry["accepting"] = True
                    _img_group_cancel_release_retry_locked(entry)
                    entry["stopping"] = False
                    entry["releasing"] = False
                    if service_live:
                        entry["release_pending"] = False
                        entry["superseded_by"] = None
                        entry["release_reason"] = None
                    else:
                        # 旧绑定服务已停/未起/处于停服释放窗口/被新组接管：
                        # 重置 stale resident，保留 release_pending 重新推进释放
                        entry["release_pending"] = True
                        entry["superseded_by"] = None
                        entry["release_reason"] = None
                        entry["resident"] = False
                        entry["svc"] = None
                        entry["svc_gpus"] = []
                    _img_group_bump_locked(entry)
    finally:
        while pending_orphans:
            _img_group_start_release_retry(pending_orphans.pop(0))
    _img_group_start_renewer(entry)
    ctx = {
        "placement_id": pid, "request_id": meta["request_id"],
        "attempt_id": meta["attempt_id"], "domain": dom,
        "model": meta["model"], "group_id": meta["group_id"],
        "gpus": list(meta["gpus"]), "workers": int(meta["workers"]),
        "mem_budget_mb": int(meta["mem_budget_mb"]),
        "lease_id": lid, "epoch": int(ep), "expires_at": float(exp),
        "plan": plan, "handed_off": False,
    }
    _IMG_PLACEMENT_TLS.ctx = ctx
    _IMG_PLACEMENT_TLS.adopted = True
    return ctx


def _img_placement_ensure(request, domain, model, backend=None, *,
                          handoff=False):
    """工作入口内在模型/后端确定后调用：幂等 adopt；handoff=True 时把租约引用
    移交给 worker 线程（请求线程退出不释放）。无 placement 头返回 None。"""
    cur = _img_placement_current()
    if cur is not None:
        return cur
    if not _tts_header_str(request, _TTS_PLACE_HEADER):
        if _node_legacy_placement_blocked(domain):
            raise HTTPException(
                503, "IMG/VID 已启用中心放置，拒绝无 placement 的旧直连请求")
        return None
    ctx = _img_adopt_placement(request, domain, model, backend)
    if ctx is None:
        return None
    if handoff:
        ctx["handed_off"] = True
        _IMG_PLACEMENT_TLS.ctx = None
    return ctx


@contextlib.contextmanager
def _img_placement_guard(request, domain):
    """IMG/VID 工作入口统一包装：无 placement 头零改动（但该域已有 placement
    组租约时拒绝旧直连）；有头时 adopt 前的输入/格式错误转
    not_admitted(400, executed=false)，adopt 之后保持普通错误。"""
    pid = _tts_header_str(request, _TTS_PLACE_HEADER)
    if not pid:
        if _node_legacy_placement_blocked(domain):
            raise HTTPException(
                503, "IMG/VID 已启用中心放置，拒绝无 placement 的旧直连请求")
        yield
        return
    try:
        yield
    except (_ImgAdoptUncertain, PlacementNotAdmitted):
        raise
    except HTTPException as exc:
        if (_img_placement_current() is not None
                or getattr(_IMG_PLACEMENT_TLS, "adopted", False)):
            # adopt 已成功（含 handoff 清除 ctx 后）：已接单后的失败，不能回 not_admitted
            raise
        detail = getattr(exc, "detail", "")
        if not isinstance(detail, str):
            try:
                detail = json.dumps(detail, ensure_ascii=False)
            except Exception:
                detail = str(detail)
        raise PlacementNotAdmitted(400, pid[:256], detail[:200]) from exc
    finally:
        ctx = _img_placement_current()
        _IMG_PLACEMENT_TLS.adopted = False
        if ctx is not None:
            _IMG_PLACEMENT_TLS.ctx = None
            if not ctx.get("handed_off"):
                _img_group_release_ref(ctx["lease_id"])


def _img_reject_unhandled_placement(request,
                                    reason="该 IMG/VID 入口尚未支持 placement"):
    pid = _tts_header_str(request, _TTS_PLACE_HEADER)
    if pid:
        raise PlacementNotAdmitted(400, pid[:256], reason)


def _img_group_release_ref(lease_id):
    """请求结束：引用减一；未驻留或驻留但绑定服务已不在/异常时推进整组释放。"""
    lid = str(lease_id or "")
    ready = None
    resident_snap = None
    with _IMG_GROUPS_LOCK:
        entry = _img_group_lookup_locked(lid)
        if entry is None:
            return
        entry["users"] = max(0, int(entry.get("users") or 0) - 1)
        _img_group_bump_locked(entry)
        if entry["users"] == 0:
            if (entry.get("release_pending") or entry.get("releasing")
                    or not entry.get("resident")):
                entry["releasing"] = True
                entry["stopping"] = True
                if not entry.get("release_reason"):
                    entry["release_reason"] = "pending"
                _img_group_bump_locked(entry)
                _img_group_stop_keepalive_locked(entry)
                ready = copy.deepcopy(entry)
            else:
                resident_snap = copy.deepcopy(entry)
    if resident_snap is not None:
        # 驻留条目绑定的服务若已死/不在 _SERVICE_GPUS 或组卡不符：
        # 发起释放（仍由 fail-closed 卸载核验决定能否真正 release）
        if not _img_group_bound_service_live(resident_snap, confirm=True):
            snap_state = _img_group_state(resident_snap)
            with _IMG_GROUPS_LOCK:
                cur = _img_group_lookup_locked(lid)
                if (cur is not None
                        and _img_group_state(cur) == snap_state
                        and int(cur.get("users") or 0) == 0
                        and cur.get("resident")
                        and not cur.get("releasing")):
                    cur["releasing"] = True
                    cur["stopping"] = True
                    # 显式标记释放由瞬时探针确认失败触发（release_once 仅可恢复该原因）
                    cur["release_reason"] = "probe"
                    _img_group_bump_locked(cur)
                    _img_group_stop_keepalive_locked(cur)
                    ready = copy.deepcopy(cur)
    if ready is not None:
        _img_group_start_release_retry(ready)


def _img_group_bind_ctx(svc_key):
    """服务已为当前 placement 请求驻留：把组租约绑定到该服务（记录实际用卡）。
    只有请求线程内（placement 上下文存在）才生效；legacy 无上下文直接返回。
    绑定前确认服务真实存活且实际用卡与组卡一致；探测前记录条目完整状态与
    服务停服代次，取锁后两者均未变化才绑定，避免把探测窗口内已停服/已被
    接管/状态已变化的条目覆盖回来；失败时不得冒充驻留或清 release_pending。"""
    ctx = _img_placement_current()
    if ctx is None:
        return False
    lid = str(ctx.get("lease_id") or "")
    group_gpus = sorted(int(g) for g in ctx.get("gpus") or [])
    with _IMG_GROUPS_LOCK:
        entry0 = _img_group_lookup_locked(lid, ctx.get("epoch"))
        if entry0 is None or entry0.get("orphan_only"):
            return False
        bind_state = _img_group_state(entry0)
        stop_gen0 = _img_svc_stop_gen_locked(svc_key)
    if svc_key == "comfy":
        # ComfyUI 不经 start_service 记录：bind 时复核存活与可见卡（失败二次确认）
        if not _img_group_comfy_live_probe(group_gpus, confirm=True):
            logger.warning(
                "ComfyUI 未存活或可见用卡与 placement 组卡不一致/暂时不可达，"
                "拒绝绑定组租约")
            return False
        actual = list(group_gpus)
    else:
        with _SERVICE_GPUS_LOCK:
            actual = _SERVICE_GPUS.get(svc_key)
        if actual is None or sorted(int(g) for g in actual) != group_gpus:
            logger.warning(
                f"{svc_key} 实际用卡 {actual} 与 placement 组卡 {ctx.get('gpus')} "
                "不一致或未知，拒绝绑定组租约")
            return False
        if not _img_group_svc_live_probe(svc_key, confirm=True):
            logger.warning(f"{svc_key} 服务未存活或暂时不可达，拒绝绑定组租约")
            return False
        actual = list(actual)
    replaced = []
    # 与 adopt 探针窗口串行化：状态变更在 _IMG_GROUP_RELEASE_LOCK 下进行
    with _IMG_GROUP_RELEASE_LOCK:
        with _IMG_GROUPS_LOCK:
            entry = _img_group_lookup_locked(lid, ctx.get("epoch"))
            if entry is None or entry.get("orphan_only"):
                return False
            if _img_group_state(entry) != bind_state:
                logger.warning(
                    f"{svc_key} 绑定探测期间条目状态发生变化，放弃绑定组租约")
                return False
            if _img_svc_stop_gen_locked(svc_key) != stop_gen0:
                logger.warning(
                    f"{svc_key} 绑定探测期间服务已停服，拒绝绑定组租约")
                return False
            new_key = _img_group_key(entry)
            for other in list(_IMG_GROUPS.values()):
                if other is entry or other.get("svc") != svc_key:
                    continue
                if svc_key == "comfy" and other.get("model") == entry.get("model"):
                    continue          # ComfyUI 同模型同进程：同一服务的既有绑定
                other["releasing"] = True
                other["stopping"] = True
                other["release_pending"] = True
                other["superseded_by"] = new_key
                other["release_reason"] = "superseded"
                _img_group_bump_locked(other)
                _img_group_stop_keepalive_locked(other)
                _img_group_cancel_release_retry_locked(other)
                replaced.append(copy.deepcopy(other))
            entry["resident"] = True
            entry["never_bound"] = False
            entry["release_pending"] = False
            entry["stopping"] = False
            entry["releasing"] = False
            entry["superseded_by"] = None
            entry["release_reason"] = None
            entry["svc"] = svc_key
            entry["svc_gpus"] = list(actual)
            _img_group_bump_locked(entry)
    for item in replaced:
        _img_group_start_release_retry(item)
    return True


def _img_group_release_svc(svc_key):
    """服务已停止（或 ComfyUI 已停）：绑定在它上面的组整组释放（后台执行）。"""
    _img_svc_stop_bump(svc_key)
    if not _IMG_GROUPS:
        return
    ready = []
    # 与 adopt 探针窗口串行化：状态变更在 _IMG_GROUP_RELEASE_LOCK 下进行
    with _IMG_GROUP_RELEASE_LOCK:
        with _IMG_GROUPS_LOCK:
            for entry in _IMG_GROUPS.values():
                if entry.get("svc") != svc_key:
                    continue
                entry["releasing"] = True
                entry["stopping"] = True
                entry["release_pending"] = True   # 引用归零后由 release_ref 继续推进
                entry["release_reason"] = "svc_stop"
                _img_group_bump_locked(entry)
                _img_group_stop_keepalive_locked(entry)
                ready.append(copy.deepcopy(entry))
    for item in ready:
        _img_group_start_release_retry(item)


def _img_group_start_release_retry(entry):
    """启动释放重试线程：使用独立的释放停止事件（绝不复用 keepalive 事件）。"""
    if not isinstance(entry, dict):
        return
    lid = str(entry.get("id") or "")
    ep = int(entry.get("epoch") or 0)
    with _IMG_GROUPS_LOCK:
        cur = _img_group_lookup_locked(lid, ep)
        if (cur is None or not cur.get("releasing") or cur.get("users")):
            return
        key = _img_group_key(cur)
        threads = _IMG_GROUP_THREADS.setdefault(key, {})
        t = threads.get("release")
        old_stop = threads.get("release_stop")
        if (t is not None and t.is_alive()
                and not (old_stop is not None and old_stop.is_set())):
            return
        stop_ev = threading.Event()
        threads["release_stop"] = stop_ev
        t = threading.Thread(target=_img_group_release_retry,
                             args=(lid, ep, key, stop_ev), daemon=True,
                             name=f"img-group-release-{lid[:12]}")
        threads["release"] = t
        t.start()


def _img_group_release_retry(lid, ep, key=None, stop_ev=None):
    key = key or str(lid)
    if stop_ev is None:
        stop_ev = threading.Event()
    for _ in range(720):          # 最多约 1 小时；失败保留账本等待下次停止再试
        if stop_ev.is_set():
            return
        if _img_group_release_current(lid, ep):
            return
        with _IMG_GROUPS_LOCK:
            cur = _img_group_lookup_locked(lid, ep)
            if cur is None or not cur.get("releasing"):
                return
        if stop_ev.wait(5):
            return


def _img_containers_stopped(containers):
    """docker inspect 确认容器已停止/不存在；docker 不可用或状态未知返回 None。"""
    for name in containers:
        if not name:
            continue
        try:
            r = subprocess.run(
                ["/usr/bin/docker", "inspect", "-f", "{{.State.Running}}",
                 str(name)], capture_output=True, text=True, timeout=15)
        except Exception:
            return None
        out = (r.stdout or "").strip().lower()
        if r.returncode == 0:
            if out != "false":
                return False
            continue
        if "no such object" in (r.stderr or "").lower():
            continue          # 容器不存在：视为已停止
        return None
    return True


def _img_group_gpus_clear(gpus):
    """组卡上不得有任何计算进程（fail-closed：nvidia-smi 不可用即不确认）。"""
    apps = _tts_gpu_compute_apps()
    if apps is None:
        return False
    for _pid, idx in apps:
        if idx in gpus:
            return False
    return True


def _img_group_svc_slots(svc_key):
    """模型级计划展开：实例池模型键展开为全部可能槽位（仅未绑定条目/plan 使用）。"""
    return _IMG_POOL_SERVICES.get(svc_key, (svc_key,))


def _img_group_slot_containers(slots):
    containers = []
    for slot in slots or ():
        svc = SERVICES.get(slot) or {}
        if svc.get("container"):
            containers.append(svc["container"])
    return containers


def _img_group_plan_containers(svc_key):
    return _img_group_slot_containers(_img_group_svc_slots(svc_key))


def _img_group_verify_slots(entry):
    """释放核验范围：已绑定条目只查实际绑定槽；never_bound/未绑定按 plan 全槽。"""
    if not isinstance(entry, dict):
        return ()
    bound = entry.get("svc")
    if bound:
        return (str(bound),)
    plan_slots = entry.get("plan_slots")
    if isinstance(plan_slots, (list, tuple)) and plan_slots:
        return tuple(str(s) for s in plan_slots if s)
    plan_svc = entry.get("plan_svc")
    if not plan_svc:
        return ()
    return tuple(_img_group_svc_slots(plan_svc))


_IMG_GROUP_PROBE_RETRY_DELAY_S = 0.1


def _img_group_comfy_live_probe(group_gpus, confirm=False):
    """ComfyUI 存活且可见卡==组卡；首次失败退避重探一次（区分瞬时超时）。"""
    try:
        expected = sorted(int(g) for g in group_gpus)
    except (TypeError, ValueError):
        return False

    def once():
        try:
            if not _comfy_running(timeout=2):
                return False
            vis = sorted(set(int(g) for g in _comfy_visible_gpus()))
        except Exception:
            return False
        return vis == expected

    if once():
        return True
    if not confirm:
        return False
    try:
        time.sleep(_IMG_GROUP_PROBE_RETRY_DELAY_S)
    except Exception:
        pass
    return once()


def _img_group_svc_live_probe(svc_key, confirm=False):
    """单服务健康探针；首次失败退避重探一次（避免瞬时超时被当死亡）。"""
    def once():
        try:
            return bool(svc_alive(svc_key, timeout=2))
        except Exception:
            return False

    if once():
        return True
    if not confirm:
        return False
    try:
        time.sleep(_IMG_GROUP_PROBE_RETRY_DELAY_S)
    except Exception:
        pass
    return once()


def _img_group_probe_bound_service_once(entry):
    if not isinstance(entry, dict):
        return False
    svc_key = entry.get("svc")
    if not svc_key:
        return False
    try:
        expected = sorted(int(g) for g in (entry.get("gpus") or []))
    except (TypeError, ValueError):
        return False
    if not expected:
        return False
    if svc_key == "comfy":
        return _img_group_comfy_live_probe(expected, confirm=False)
    if not _img_group_svc_live_probe(svc_key, confirm=False):
        return False
    with _SERVICE_GPUS_LOCK:
        cur = _SERVICE_GPUS.get(svc_key)
    if cur is None:
        return False
    try:
        return sorted(int(g) for g in cur) == expected
    except (TypeError, ValueError):
        return False


def _img_group_bound_service_live(entry, confirm=False):
    """条目绑定服务当前是否真实存活且真实用卡仍等于组卡（只读探测）。

    confirm=True 时首次失败退避重探一次：只有两次都失败才判定不可用，
    调用方据此区分“暂时不可达/假阴性”与“确认已死”，避免不可逆标 releasing。
    """
    if _img_group_probe_bound_service_once(entry):
        return True
    if not confirm:
        return False
    try:
        time.sleep(_IMG_GROUP_PROBE_RETRY_DELAY_S)
    except Exception:
        pass
    return _img_group_probe_bound_service_once(entry)


def _img_group_service_owner_pids(svc_key):
    """尽力获取该服务/容器当前拥有的进程 PID 集合（不可得时返回空集）。"""
    pids = set()
    key = str(svc_key or "")
    if key == "comfy":
        try:
            from urllib.parse import urlsplit
            port = urlsplit(COMFY).port or 5568
            p = _pid_on_port_strict(int(port))
            if p:
                pids.add(int(p))
        except Exception:
            pass
        return pids
    try:
        pid = _read_pid(key)
        if pid:
            pids.add(int(pid))
    except Exception:
        pass
    svc = SERVICES.get(key) or {}
    container = svc.get("container")
    if container:
        try:
            r = subprocess.run(
                ["/usr/bin/docker", "top", str(container), "-eo", "pid"],
                capture_output=True, text=True, timeout=10)
            if r.returncode == 0:
                for line in (r.stdout or "").splitlines()[1:]:
                    parts = line.split()
                    if parts and parts[0].isdigit():
                        pids.add(int(parts[0]))
        except Exception:
            pass
    return pids


def _img_group_service_markers(svc_key):
    """精确 argv token 集合：完整命令路径/basename、唯一 -m 模块名、完整容器名。

    绝不返回短服务键或做子串匹配；共享模块（如 k6 各槽共用 kandinsky6_service:app）
    不作为唯一定位符，只依赖权威 owner pid。
    """
    key = str(svc_key or "")
    if key == "comfy":
        return ("/opt/ComfyUI/main.py", "ComfyUI")
    svc = SERVICES.get(key) or {}
    out = []
    app = svc.get("app")
    if app:
        same = sum(1 for s in SERVICES.values()
                   if isinstance(s, dict) and s.get("app") == app)
        if same == 1:
            out.append(str(app))
    cmd = svc.get("cmd") or []
    if cmd:
        full = str(cmd[0])
        base = os.path.basename(full)
        out.append(full)
        same_base = sum(
            1 for s in SERVICES.values()
            if isinstance(s, dict) and (s.get("cmd") or [])
            and os.path.basename(str(s["cmd"][0])) == base)
        if same_base == 1:
            out.append(base)
    if svc.get("container"):
        out.append(str(svc["container"]))
    return tuple(x for x in out if x)


def _img_group_argv_matches_service(argv, svc_key):
    """有边界的 argv 归属匹配：精确 token（或 ComfyUI 目录完整路径限定）。"""
    if not isinstance(argv, (list, tuple)) or not argv:
        return False
    tokens = set(_img_group_service_markers(svc_key))
    for raw in argv:
        arg = str(raw)
        if arg in tokens:
            return True
        if str(svc_key) == "comfy" and "/" in arg:
            try:
                norm = os.path.normpath(arg)
            except Exception:
                continue
            # 完整限定路径：/opt/ComfyUI/... 下的可执行/主模块，不接受裸 main.py
            if norm.startswith("/opt/ComfyUI/") and os.path.basename(norm) in (
                    "main.py", "ComfyUI"):
                return True
    return False


def _img_group_gpus_clear_owned(gpus, svc_key):
    """组卡上计算进程核验：无进程，或全部进程可归属到 svc_key 当前占用。

    pid 归属优先用服务 pidfile / 容器 docker top；也接受命令行含服务标识
    （app/命令脚本/容器名/服务键）。nvidia-smi 不可用、进程 argv 不可读或存在
    无法归属的任何进程时一律 fail-closed 返回 False。
    """
    apps = _tts_gpu_compute_apps()
    if apps is None:
        return False
    relevant = []
    for pid, idx in apps:
        try:
            ipid, iidx = int(pid), int(idx)
        except (TypeError, ValueError):
            return False
        if iidx in gpus:
            relevant.append(ipid)
    if not relevant:
        return True
    if svc_key == "comfy":
        try:
            if not _comfy_running(timeout=2):
                return False
        except Exception:
            return False
    owners = _img_group_service_owner_pids(svc_key)
    for pid in relevant:
        if pid in owners:
            continue
        try:
            argv = _read_proc_argv(pid)
        except Exception:
            return False
        if not argv:
            return False
        if _img_group_argv_matches_service(argv, svc_key):
            continue
        return False
    return True


def _img_pool_active_slots(svc_key):
    """实例池当前实际存在的槽（与 SlotPool 的 slots_fn 一致）。"""
    try:
        if svc_key == "h3v":
            return list(_tela_pool_services())
        if svc_key == "k6":
            return list(_k6_pool_services())
    except Exception:
        return []
    return [svc_key]


def _img_group_release_verified(entry):
    """整组释放前核验（fail-closed）：

    - 已绑定条目只核验实际绑定槽（bound entry），never_bound 才按 plan 全槽；
    - 从未绑定任何服务且其方案服务未在组卡上启动过：仍须确认组卡显存清空、
      容器已停；
    - ComfyUI 仍在组卡上运行、或组卡上仍有计算进程：未释放；
    - 直连/实例池服务：绑定槽（或未绑定 plan 槽）仍在组卡上运行或用卡未知：
      未释放；容器服务还须 docker inspect 确认已停止；
    - superseded_by 接管捷径：仅当新旧组卡集合一致、新绑定服务真实存活、旧槽
      容器归属新组（或已停）且组卡上计算进程全部可归属新服务时才成立；
    - nvidia-smi 不可用（无法核验）一律不确认，保留 entry 待重试/人工确认。
    """
    gpus = set(int(g) for g in (entry.get("gpus") or []))
    svc_key = entry.get("svc") or entry.get("plan_svc")
    if not svc_key:
        # 仅明确标注的孤儿 entry 从未触碰资源；方案/服务未知的组不得 fail-open
        return bool(entry.get("orphan_only"))
    slots = _img_group_verify_slots(entry)
    containers = _img_group_slot_containers(slots)
    sup = entry.get("superseded_by")
    if sup:
        with _IMG_GROUPS_LOCK:
            new_entry = _IMG_GROUPS.get(str(sup))
            new_entry = copy.deepcopy(new_entry) if isinstance(new_entry, dict) else None
        if (new_entry is not None
                and new_entry.get("resident")
                and not new_entry.get("releasing")
                and new_entry.get("svc") == svc_key):
            try:
                new_gpus = set(int(g) for g in (new_entry.get("gpus") or []))
            except (TypeError, ValueError):
                new_gpus = set()
            if new_gpus == gpus:
                container_ok = True
                if containers:
                    st = _img_containers_stopped(containers)
                    if st is True:
                        container_ok = True
                    elif st is False and new_entry.get("svc") == svc_key:
                        # 同服务容器正由新组占用（同一容器名）
                        container_ok = True
                    else:
                        container_ok = False
                if (container_ok
                        and _img_group_bound_service_live(new_entry)
                        and _img_group_gpus_clear_owned(
                            gpus, new_entry.get("svc") or svc_key)):
                    return True
    if entry.get("never_bound") and not entry.get("resident"):
        # 从未绑定过服务（不可变标志）：方案服务（含同模型池槽）若仍在组卡上
        # 运行或用卡未知，不放行；仍须 nvidia-smi 确认组卡无计算进程且容器已停
        for slot in slots:
            if not svc_alive(slot, timeout=2):
                continue
            with _SERVICE_GPUS_LOCK:
                cur = _SERVICE_GPUS.get(slot)
            if cur is None or set(int(g) for g in cur) & gpus:
                return False
        if containers and _img_containers_stopped(containers) is not True:
            return False
        return _img_group_gpus_clear(gpus)
    if svc_key == "comfy":
        if _comfy_running(2):
            try:
                vis = set(int(g) for g in _comfy_visible_gpus())
            except Exception:
                return False
            if vis & gpus:
                return False
        return _img_group_gpus_clear(gpus)
    for slot in slots:
        if not svc_alive(slot, timeout=2):
            continue
        with _SERVICE_GPUS_LOCK:
            cur = _SERVICE_GPUS.get(slot)
        if cur is None or set(int(g) for g in cur) & gpus:
            return False                   # 仍在组卡上运行，或用卡未知
    if containers and _img_containers_stopped(containers) is not True:
        return False
    return _img_group_gpus_clear(gpus)


def _img_center_release_group_lease(entry):
    lid = str(entry.get("id") or "")
    try:
        _center_lease_post("/api/cluster/lease/release",
                           {"lease_id": lid, "epoch": int(entry.get("epoch") or 0),
                            "domain": entry.get("domain") or "IMG"},
                           timeout=15)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise


def _img_group_release_once(entry):
    """未驻留/孤儿：只回收中心租约；已驻留：卸载核验 -> 中心整组 release。

    核验在锁外执行（可能访问 nvidia-smi/docker/端口），向中心 release 前重新加锁
    确认 entry 仍存在、仍在释放、引用为 0、epoch 一致，否则放弃（防 TOCTOU）。
    """
    lid = str(entry.get("id") or "")
    ep = int(entry.get("epoch") or 0)
    with _IMG_GROUPS_LOCK:
        cur = _img_group_lookup_locked(lid, ep)
        if cur is None or not cur.get("releasing") or cur.get("users"):
            return False
        snap = copy.deepcopy(cur)
    if not snap.get("orphan_only"):
        # 仅恢复“由瞬时探针失败标记的释放”（release_reason=="probe"）；
        # stop_service/superseded/revoked 等主动释放禁止恢复。锁外探针前记录
        # 完整可变状态+generation，重加锁后任一字段变化都放弃恢复且不修改 entry。
        can_recover = bool(
            snap.get("release_reason") == "probe"
            and snap.get("resident") and snap.get("svc")
            and not snap.get("superseded_by")
            and snap.get("accepting", True) is not False)
        if can_recover and _img_group_bound_service_live(snap, confirm=True):
            snap_state = _img_group_state(snap)
            restored = None
            with _IMG_GROUPS_LOCK:
                cur = _img_group_lookup_locked(lid, ep)
                if (cur is not None
                        and _img_group_state(cur) == snap_state
                        and cur.get("releasing")
                        and not cur.get("users")
                        and cur.get("resident")
                        and cur.get("svc") == snap.get("svc")
                        and cur.get("superseded_by") is None
                        and cur.get("accepting", True) is not False
                        and cur.get("release_reason") == "probe"):
                    cur["releasing"] = False
                    cur["stopping"] = False
                    cur["release_pending"] = False
                    cur["resident"] = True
                    cur["release_reason"] = None
                    _img_group_bump_locked(cur)
                    restored = copy.deepcopy(cur)
                else:
                    # 探测窗口内状态已变化（或被并发 bind/stop/supersede）：
                    # 放弃恢复、不改 entry，使用最新状态继续正常释放流程
                    cur = _img_group_lookup_locked(lid, ep)
                    if (cur is None or not cur.get("releasing")
                            or cur.get("users")
                            or int(cur.get("epoch") or 0) != ep):
                        return False
                    snap = copy.deepcopy(cur)
            if restored is not None:
                _img_group_start_renewer(restored)
                return False
        if not _img_group_release_verified(snap):
            raise RuntimeError("IMG/VID 组服务/显存未确认释放")
    with _IMG_GROUPS_LOCK:
        cur = _img_group_lookup_locked(lid, ep)
        if (cur is None or not cur.get("releasing") or cur.get("users")
                or int(cur.get("epoch") or 0) != ep):
            return False                    # 已被重新 adopt/撤销释放：放弃
        if _img_group_state(cur) != _img_group_state(snap):
            return False                    # 核验期间状态变化：放弃本次释放
        if snap.get("resident") and not snap.get("orphan_only"):
            cur["resident"] = False         # TOCTOU 重检通过后再清驻留标记
            _img_group_bump_locked(cur)
    _img_center_release_group_lease(snap)
    with _IMG_GROUPS_LOCK:
        cur = _img_group_lookup_locked(lid, ep)
        if cur is not None:
            cur["center_released"] = True
            _img_group_bump_locked(cur)
    return True


def _img_group_finish_release(lid, ep):
    events = []
    with _IMG_GROUPS_LOCK:
        cur = _img_group_lookup_locked(lid, ep)
        if cur is None:
            return
        key = _img_group_key(cur)
        _IMG_GROUPS.pop(key, None)
        threads = _IMG_GROUP_THREADS.pop(key, None)
        if isinstance(threads, dict):
            rs = threads.get("release_stop")
            if rs is not None:
                events.append(rs)
        # 只清理该条目自己的 store key；隔离孤儿 key=lid:ep 不得动主条目 lid 事件
        ev = _IMG_GROUP_STOP.pop(key, None)
        if ev is not None:
            events.append(ev)
    for ev in events:
        ev.set()


def _img_group_release_current(lid, ep):
    """整组释放（单飞）：全程持 _IMG_GROUP_RELEASE_LOCK，与 adopt 串行化，
    释放期间不得被重新 adopt。"""
    with _IMG_GROUP_RELEASE_LOCK:
        with _IMG_GROUPS_LOCK:
            cur = _img_group_lookup_locked(lid, ep)
            if cur is None:
                return True
            if not cur.get("releasing"):
                return True
            if cur.get("users"):
                return False
            threads = _IMG_GROUP_THREADS.setdefault(_img_group_key(cur), {})
            threads["release"] = threading.current_thread()
        try:
            done = _img_group_release_once(cur)
        except Exception as e:
            logger.warning(f"IMG/VID 组安全释放未完成: {str(e)[:160]}")
            return False
        if not done:
            return False
        _img_group_finish_release(lid, int(ep))
        return True



# ==================== ASR 节点 adopt 与组租约（0.39.85 Task9） ====================
# ASR 网关（5577）内部有自己的 queue_sched/worker 池；携带 X-Aster-Placement-Id
# 的请求必须先向中心 adopt（绝不回退 acquire），形状不符在 adopt 前明确
# not_admitted(400, executed=false)；adopt 成功后才进入本地资源窗口与网关加载/排队。
# 组账本按 lease_id/epoch 独立管理：请求结束只减引用，持久组不按请求释放；
# 租约撤销/网关卸载核验通过后才整组释放。无 placement 头的 legacy 请求不进入本段。
_ASR_GROUPS = {}              # store key -> 组租约 entry（adopt 后安装）
_ASR_GROUPS_LOCK = threading.RLock()
_ASR_RELEASE_LOCK = threading.Lock()
_ASR_GROUP_THREADS = {}       # store key -> {"renew": Thread, "release": Thread}
_ASR_GROUP_STOP = {}          # store key -> threading.Event（keepalive 停止事件）
_ASR_GROUP_STATE_FIELDS = (
    "accepting", "stopping", "releasing", "release_pending",
    "release_reason", "center_released",
)
_ASR_RELEASE_RETRY_FAST_S = 5.0
_ASR_RELEASE_RETRY_SLOW_S = 30.0
_ASR_RELEASE_RETRY_LONG_S = 120.0
_ASR_RELEASE_WARN_INTERVAL_S = 60.0
_ASR_RELEASE_LOG_LOCK = threading.Lock()
_ASR_RELEASE_LOG_LAST = {}


def _asr_group_key(entry):
    if not isinstance(entry, dict):
        return ""
    return str(entry.get("_store_key") or entry.get("id") or "")


def _asr_group_lookup_locked(lease_id, epoch=None):
    """按 (lease_id, epoch) 定位组记录；支持同 lease_id 的隔离 key。"""
    key = str(lease_id or "")
    primary = _ASR_GROUPS.get(key)
    if epoch is None:
        if primary is not None:
            return primary
        for item in _ASR_GROUPS.values():
            if str(item.get("id") or "") == key:
                return item
        return None
    try:
        ep = int(epoch)
    except (TypeError, ValueError):
        return None
    if primary is not None and int(primary.get("epoch") or 0) == ep:
        return primary
    for item in _ASR_GROUPS.values():
        if (item is not primary and str(item.get("id") or "") == key
                and int(item.get("epoch") or 0) == ep):
            return item
    return None


def _asr_group_bump_locked(entry):
    if isinstance(entry, dict):
        entry["state_gen"] = int(entry.get("state_gen") or 0) + 1


def _asr_group_state(entry):
    if not isinstance(entry, dict):
        return None
    out = {}
    for field in _ASR_GROUP_STATE_FIELDS:
        out[field] = entry.get(field)
    out["users"] = int(entry.get("users") or 0)
    out["epoch"] = int(entry.get("epoch") or 0)
    out["store_key"] = _asr_group_key(entry)
    out["state_gen"] = int(entry.get("state_gen") or 0)
    out["gpus"] = list(entry.get("gpus") or [])
    return out


def _asr_group_snapshot(lease_id, epoch=None):
    with _ASR_GROUPS_LOCK:
        entry = _asr_group_lookup_locked(lease_id, epoch)
        return copy.deepcopy(entry) if entry is not None else None


def _asr_group_stop_event_locked(key):
    ev = _ASR_GROUP_STOP.get(key)
    if ev is None:
        ev = threading.Event()
        _ASR_GROUP_STOP[key] = ev
    return ev


def _asr_group_stop_keepalive_locked(entry):
    if not isinstance(entry, dict):
        return
    key = _asr_group_key(entry)
    if not key:
        return
    ev = _ASR_GROUP_STOP.pop(key, None)
    if ev is not None:
        ev.set()


def _asr_group_cancel_release_retry_locked(entry):
    if not isinstance(entry, dict):
        return
    key = _asr_group_key(entry)
    threads = _ASR_GROUP_THREADS.get(key) or {}
    ev = threads.get("release_stop")
    if ev is not None:
        ev.set()


def _asr_group_new_entry_locked(meta, lid, ep, exp, users=1,
                               accepting=True, stopping=False,
                               releasing=False, store_key=None,
                               orphan_only=False, server_id=""):
    entry = {
        "id": str(lid), "epoch": int(ep), "expires": float(exp),
        "domain": "ASR", "model": meta["model"],
        "group_id": meta["group_id"], "gpus": list(meta["gpus"]),
        "workers": int(meta["workers"]),
        "mem_budget_mb": int(meta["mem_budget_mb"]),
        "placement_id": meta["placement_id"],
        "server_id": str(server_id or ""),
        "users": int(users), "accepting": bool(accepting),
        "stopping": bool(stopping), "releasing": bool(releasing),
        "release_pending": False, "center_released": False,
        "release_reason": "orphan" if orphan_only else None,
        "orphan_only": bool(orphan_only), "state_gen": 0,
        "created": time.time(),
    }
    key = str(store_key) if store_key is not None else str(lid)
    if store_key is not None:
        entry["_store_key"] = key
    _ASR_GROUPS[key] = entry
    _ASR_GROUP_STOP.pop(key, None)
    return entry


def _asr_group_new_orphan_locked(meta, lid, ep, exp, server_id=""):
    """adopt 已获中心成功但本地无法安装时的可释放孤儿；同 (lid, ep) 幂等。"""
    lid = str(lid)
    ep = int(ep)
    existing = _asr_group_lookup_locked(lid, ep)
    if existing is not None:
        return existing if existing.get("orphan_only") else None
    store_key = None
    if lid in _ASR_GROUPS:
        base = f"{lid}:{ep}"
        store_key = base
        idx = 1
        while store_key in _ASR_GROUPS:
            store_key = f"{base}:{idx}"
            idx += 1
    return _asr_group_new_entry_locked(
        meta, lid, ep, exp, users=0, accepting=False, stopping=True,
        releasing=True, store_key=store_key, orphan_only=True,
        server_id=server_id)


def _asr_group_orphan_conflict_locked(meta, lid, ep, exp, detail,
                                      server_id=""):
    orphan = _asr_group_new_orphan_locked(
        meta, lid, ep, exp, server_id=server_id)
    if orphan is None:
        raise HTTPException(503, "ASR 组 lease 已被占用，未新增待释放记录")
    exc = HTTPException(409, detail)
    exc.orphan_entry = orphan
    return exc


def _asr_row_pool_gpus(row):
    """模型有效配置实际会启动 worker 的 GPU 集合（workers_map 非空按每卡权威）。"""
    if not isinstance(row, dict):
        return []
    out = []
    wm = row.get("workers_map")
    if isinstance(wm, dict):
        for k, v in wm.items():
            try:
                gi, n = int(k), int(v)
            except (TypeError, ValueError):
                continue
            if gi < 0 or n <= 0 or isinstance(v, bool) or isinstance(k, bool):
                continue
            if gi not in out:
                out.append(gi)
    if out:
        return sorted(out)
    for g in (row.get("gpus") or []):
        if isinstance(g, bool):
            continue
        try:
            gi = int(g)
        except (TypeError, ValueError):
            continue
        if gi >= 0 and gi not in out:
            out.append(gi)
    return sorted(out)


def _asr_group_binding_plan(meta):
    """按本地有效 ASR 配置校验不可变组形状（不另造口径）。

    ASR 的 cards 固定 1，workers_map 非空时按每卡 worker 数（缺 key 卡=0）
    生成逐卡独立组；多卡/错误 worker/错误 group_id 一律未接单拒绝。
    """
    pid = meta["placement_id"]
    model = meta["model"]
    gid = meta["group_id"]
    gpus = list(meta["gpus"])
    if model not in ASR_CFG_MODELS:
        raise _TTSNotAdmitted(400, pid, "不支持的 ASR 模型")
    try:
        cfg = _cluster_local_server_cfg()
    except Exception:
        cfg = {}
    dom_cfg = ((cfg.get("domains") or {}).get("ASR")
               if isinstance(cfg, dict) else None)
    if not isinstance(dom_cfg, dict) or dom_cfg.get("enabled") is not True:
        raise _TTSNotAdmitted(400, pid, "ASR 域未启用")
    eff_row = None
    try:
        for row in placement.effective_models(cfg, "ASR"):
            if isinstance(row, dict) and row.get("model") == model:
                eff_row = row
                break
    except Exception:
        eff_row = None
    if (not isinstance(eff_row, dict)
            or eff_row.get("enabled") is not True):
        raise _TTSNotAdmitted(400, pid, "模型/组未在本节点配置")
    pool_gpus = _asr_row_pool_gpus(eff_row)
    try:
        groups = placement.group_candidates(cfg, "ASR", model, None)
    except Exception:
        groups = []
    matched = None
    for g in groups:
        if isinstance(g, dict) and g.get("group_id") == gid:
            matched = g
            break
    if matched is None:
        raise _TTSNotAdmitted(400, pid, "模型/组未在本节点配置")
    if (sorted(int(g) for g in (matched.get("gpus") or [])) != gpus
            or int(matched.get("workers") or 0) != int(meta["workers"])
            or int(matched.get("mem") or 0) != int(meta["mem_budget_mb"])):
        raise _TTSNotAdmitted(400, pid, "配置组形状与 placement 不匹配")
    if int(matched.get("cards") or 0) != len(gpus):
        raise _TTSNotAdmitted(400, pid, "配置组卡数与 placement 不匹配")
    if not pool_gpus or sorted(gpus) != sorted(pool_gpus):
        # ASR 网关按模型整池加载全部配置卡 worker，无法只加载单卡子集；
        # 多卡配置上的单卡/子集组必须 fail-closed 拒绝，避免占用组外 GPU。
        raise _TTSNotAdmitted(
            400, pid,
            "ASR 网关按模型整池加载，组卡必须等于模型配置全部用卡")
    return {"model": model, "group_id": gid, "gpus": gpus,
            "workers": int(meta["workers"]),
            "mem_budget_mb": int(meta["mem_budget_mb"])}


def _asr_group_install_adopt_locked(d, meta, server_id=""):
    """中心 adopt 已成功后安装本地组；任何失败保持普通 HTTPException。"""
    lid = d["lease_id"]
    ep = d["epoch"]
    exp = float(d["expires_at"])
    existing = _ASR_GROUPS.get(lid)
    if existing is not None:
        if int(existing.get("epoch") or 0) != ep:
            raise _asr_group_orphan_conflict_locked(
                meta, lid, ep, exp, "同 lease_id epoch 不匹配",
                server_id=server_id)
        if (existing.get("orphan_only")
                or not existing.get("accepting", True)
                or existing.get("stopping") or existing.get("releasing")):
            raise HTTPException(503, "ASR 组已停止新放置")
        existing["users"] = int(existing.get("users") or 0) + 1
        if server_id and existing.get("server_id") != server_id:
            existing["server_id"] = server_id
        existing["expires"] = max(float(existing.get("expires") or 0.0), exp)
        existing["accepting"] = True
        existing["stopping"] = False
        existing["releasing"] = False
        existing["release_pending"] = False
        existing["release_reason"] = None
        existing["superseded_by"] = None
        _asr_group_bump_locked(existing)
        return existing
    if _asr_group_lookup_locked(lid, ep) is not None:
        raise HTTPException(503, "ASR 组已停止新放置")
    for other in list(_ASR_GROUPS.values()):
        if other.get("orphan_only"):
            continue
        if other.get("group_id") == meta["group_id"]:
            raise _asr_group_orphan_conflict_locked(
                meta, lid, ep, exp, "同组已存在其它 active 租约",
                server_id=server_id)
    return _asr_group_new_entry_locked(
        meta, lid, ep, exp, users=1, server_id=server_id)


def _asr_adopt_placement(request, model=None):
    """携带 X-Aster-Placement-Id 时只向中心 adopt，绝不回退 acquire(default)。"""
    meta = _tts_placement_meta_from_request(request, model)
    if meta is None:
        return None
    try:
        _asr_rearm_releasing_groups()
    except Exception:
        pass
    pid = meta["placement_id"]
    plan = _asr_group_binding_plan(meta)
    if APP_ROLE != "node":
        raise _TTSNotAdmitted(503, pid, "仅节点角色支持 placement adopt")
    center, token = _node_center_creds()
    if not center or not token:
        raise _TTSNotAdmitted(503, pid, "节点缺少中心地址或 Agent 令牌")
    payload = {
        "placement_id": pid, "request_id": meta["request_id"],
        "attempt_id": meta["attempt_id"], "domain": "ASR",
        "model": meta["model"], "group_id": meta["group_id"],
        "gpus": list(meta["gpus"]), "workers": int(meta["workers"]),
        "mem_budget_mb": int(meta["mem_budget_mb"]),
    }
    pending_orphans = []
    entry = None
    try:
        with _ASR_RELEASE_LOCK:
            try:
                d = _center_lease_post(
                    "/api/cluster/lease/adopt", payload, timeout=15)
            except urllib.error.HTTPError as e:
                if e.code in (404, 409, 410):
                    status = 400
                elif e.code in (400, 429, 503):
                    status = e.code
                else:
                    status = 503
                logger.warning(f"ASR adopt 失败: HTTP {e.code}")
                raise _TTSNotAdmitted(status, pid,
                                      f"adopt HTTP {e.code}") from e
            except Exception as e:
                logger.warning(f"ASR adopt 结果不明: {str(e)[:160]}")
                raise HTTPException(
                    503, "ASR adopt 结果不明（中心响应丢失）") from e
            if not isinstance(d, dict) or d.get("ok") is not True:
                raise HTTPException(502, "ASR adopt 响应非法")
            lid = d.get("lease_id")
            ep = d.get("epoch")
            exp = d.get("expires_at")
            lid_ok = (isinstance(lid, str) and bool(lid) and len(lid) <= 128
                      and not any(ord(c) < 32 or ord(c) == 127 for c in lid))
            ep_ok = (not isinstance(ep, bool) and isinstance(ep, int)
                     and ep >= 0)
            exp_ok = (not isinstance(exp, bool)
                      and isinstance(exp, (int, float))
                      and math.isfinite(float(exp)) and float(exp) >= 0)
            shape_ok = (
                str(d.get("domain") or "").upper() == "ASR"
                and d.get("model") == meta["model"]
                and d.get("group_id") == meta["group_id"]
                and list(d.get("gpus") or []) == list(meta["gpus"])
                and d.get("workers") == int(meta["workers"])
                and d.get("mem_budget_mb") == int(meta["mem_budget_mb"]))
            if not (lid_ok and ep_ok and exp_ok and shape_ok):
                orphan = None
                if lid_ok and ep_ok:
                    with _ASR_GROUPS_LOCK:
                        existing = [e for e in _ASR_GROUPS.values()
                                    if isinstance(e, dict)
                                    and str(e.get("id") or "") == lid]
                        if not existing:
                            orphan = _asr_group_new_entry_locked(
                                meta, lid, ep,
                                float(exp) if exp_ok else 0.0, users=0,
                                accepting=False, stopping=True,
                                releasing=True, orphan_only=True)
                        else:
                            for e in existing:
                                if e.get("orphan_only"):
                                    orphan = copy.deepcopy(e)
                                    break
                if orphan is not None:
                    pending_orphans.append(orphan)
                raise HTTPException(
                    502, "ASR adopt 响应形状不匹配，已保留本地待释放记录")
            server_id = ""
            raw_sid = d.get("server_id")
            sid_changed = False
            if (isinstance(raw_sid, str) and raw_sid
                    and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}",
                                     raw_sid)):
                server_id = raw_sid
                with _CLUSTER_CFG_LOCK:
                    if str(_CLUSTER_CFG.get("server_id") or "") != server_id:
                        _CLUSTER_CFG["server_id"] = server_id
                        sid_changed = True
            if sid_changed:
                try:
                    _cluster_cfg_cache_save()
                except Exception:
                    logger.warning("ASR server_id 持久化失败", exc_info=True)
            clean = {"lease_id": lid, "epoch": ep, "expires_at": float(exp),
                     "domain": "ASR", "model": meta["model"],
                     "group_id": meta["group_id"],
                     "gpus": list(meta["gpus"]),
                     "workers": int(meta["workers"]),
                     "mem_budget_mb": int(meta["mem_budget_mb"])}
            orphan = None
            try:
                with _ASR_GROUPS_LOCK:
                    same_lid = [e for e in _ASR_GROUPS.values()
                                if isinstance(e, dict)
                                and str(e.get("id") or "") == lid]
                    if any(e.get("orphan_only") for e in same_lid):
                        raise HTTPException(
                            503, "同租约本地待释放记录尚未回收")
                    entry = next(
                        (e for e in same_lid
                         if int(e.get("epoch") or 0) == int(ep)), None)
                    if entry is not None and (
                            entry.get("domain") != "ASR"
                            or entry.get("model") != meta["model"]
                            or entry.get("group_id") != meta["group_id"]):
                        raise HTTPException(
                            409, "同 lease_id 对应不同组，拒绝复用")
                    if entry is None:
                        entry = _asr_group_install_adopt_locked(
                            clean, meta, server_id=server_id)
                    else:
                        entry = _asr_group_install_adopt_locked(
                            clean, meta, server_id=server_id)
                    _asr_group_bump_locked(entry)
            except HTTPException as exc:
                orphan = getattr(exc, "orphan_entry", None)
                if orphan is not None:
                    pending_orphans.append(copy.deepcopy(orphan))
                raise
    finally:
        while pending_orphans:
            _asr_group_start_release_retry(pending_orphans.pop(0))
    try:
        _asr_group_start_renewer(entry)
    except Exception as exc:
        logger.warning("ASR 组续期线程启动失败，回收本次引用", exc_info=True)
        ready = None
        with _ASR_GROUPS_LOCK:
            cur = _asr_group_lookup_locked(
                entry.get("id"), entry.get("epoch"))
            if cur is not None:
                cur["users"] = max(0, int(cur.get("users") or 0) - 1)
                cur["accepting"] = False
                cur["stopping"] = True
                cur["releasing"] = True
                cur["release_pending"] = True
                cur["release_reason"] = (
                    cur.get("release_reason") or "adopt_error")
                _asr_group_bump_locked(cur)
                _asr_group_stop_keepalive_locked(cur)
                ready = copy.deepcopy(cur)
        if ready is not None:
            try:
                _asr_group_start_release_retry(ready)
            except Exception:
                pass
        raise HTTPException(503, "ASR 组续期启动失败") from exc
    return {
        "entry": entry, "placement_id": pid,
        "request_id": meta["request_id"], "attempt_id": meta["attempt_id"],
        "domain": "ASR", "model": meta["model"],
        "group_id": meta["group_id"], "gpus": list(meta["gpus"]),
        "workers": int(meta["workers"]),
        "mem_budget_mb": int(meta["mem_budget_mb"]),
        "lease_id": entry["id"], "epoch": int(entry["epoch"]),
        "expires_at": float(entry["expires"]),
        "server_id": entry.get("server_id") or "",
        "plan": plan,
    }


@contextlib.contextmanager
def _asr_pre_adopt_errors(request):
    """携带 placement 的请求在 adopt 前的输入校验失败转 not_admitted(400)。"""
    pid = _tts_header_str(request, _TTS_PLACE_HEADER)
    if not pid:
        yield
        return
    try:
        yield
    except (_TTSNotAdmitted, HTTPException) as exc:
        if isinstance(exc, _TTSNotAdmitted):
            raise
        detail = getattr(exc, "detail", "")
        if not isinstance(detail, str):
            try:
                detail = json.dumps(detail, ensure_ascii=False)
            except Exception:
                detail = str(detail)
        raise _TTSNotAdmitted(400, pid[:256], detail[:200]) from exc


def _asr_reject_unhandled_placement(request,
                                    reason="该 ASR 入口尚未支持 placement"):
    pid = _tts_header_str(request, _TTS_PLACE_HEADER)
    if pid:
        raise _TTSNotAdmitted(400, pid[:256], reason)


def _asr_group_start_renewer(entry):
    """组租约续期：等待/驻留期间每 600s 续 1800s；中心 4xx 视为撤销。"""
    if not isinstance(entry, dict) or not entry.get("id"):
        return
    lid = str(entry.get("id"))
    ep = int(entry.get("epoch") or 0)
    key = _asr_group_key(entry) or lid
    with _ASR_GROUPS_LOCK:
        old_ev = _ASR_GROUP_STOP.pop(key, None)
        if old_ev is not None:
            old_ev.set()
        ev = threading.Event()
        _ASR_GROUP_STOP[key] = ev
        threads = _ASR_GROUP_THREADS.setdefault(key, {})
        t = threading.Thread(target=_asr_group_keepalive,
                             args=(lid, ep, ev), daemon=True,
                             name=f"asr-group-renew-{lid[:12]}")
        threads["renew"] = t
        try:
            t.start()
        except Exception:
            threads.pop("renew", None)
            ev = _ASR_GROUP_STOP.pop(key, None)
            if ev is not None:
                ev.set()
            raise


def _asr_group_keepalive(lid, ep, stop_ev=None):
    if stop_ev is None:
        with _ASR_GROUPS_LOCK:
            entry0 = _asr_group_lookup_locked(lid, ep)
            key0 = (_asr_group_key(entry0) if entry0 is not None
                    else str(lid))
            stop_ev = _ASR_GROUP_STOP.get(key0)
            if stop_ev is None:
                stop_ev = _asr_group_stop_event_locked(key0)
    while True:
        if stop_ev.wait(600):
            return
        ready = None
        with _ASR_GROUPS_LOCK:
            if stop_ev.is_set():
                return
            entry = _asr_group_lookup_locked(lid, ep)
            if entry is None or int(entry.get("epoch") or 0) != int(ep):
                return
            if entry.get("releasing"):
                continue
        try:
            d = _center_lease_post(
                "/api/cluster/lease/renew",
                {"lease_id": lid, "epoch": int(ep), "domain": "ASR",
                 "ttl_s": 1800}, timeout=15)
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                logger.warning(
                    f"ASR 组租约已撤销（HTTP {e.code}）：{lid}:{ep}，停止新放置")
                with _ASR_GROUPS_LOCK:
                    entry = _asr_group_lookup_locked(lid, ep)
                    if (entry is not None
                            and int(entry.get("epoch") or 0) == int(ep)):
                        entry["accepting"] = False
                        entry["stopping"] = True
                        entry["releasing"] = True
                        entry["release_reason"] = "revoked"
                        _asr_group_bump_locked(entry)
                        _asr_group_stop_keepalive_locked(entry)
                        if not entry.get("users"):
                            ready = copy.deepcopy(entry)
                if ready is not None:
                    _asr_group_start_release_retry(ready)
                return
            continue
        except Exception:
            continue
        with _ASR_GROUPS_LOCK:
            entry = _asr_group_lookup_locked(lid, ep)
            if (entry is not None
                    and int(entry.get("epoch") or 0) == int(ep)):
                try:
                    exp = float((d or {}).get("expires_at") or 0.0)
                except (TypeError, ValueError):
                    exp = 0.0
                if exp > 0:
                    entry["expires"] = exp


def _asr_group_release_retry_delay_s(attempt):
    """释放重试退避：前 12 次 5s，其后 30s，再后 120s（不永久放弃）。"""
    try:
        n = int(attempt)
    except (TypeError, ValueError):
        n = 0
    if n < 12:
        return float(_ASR_RELEASE_RETRY_FAST_S)
    if n < 32:
        return float(_ASR_RELEASE_RETRY_SLOW_S)
    return float(_ASR_RELEASE_RETRY_LONG_S)


def _asr_release_warn_throttled(key, msg):
    now = time.monotonic()
    with _ASR_RELEASE_LOG_LOCK:
        last = _ASR_RELEASE_LOG_LAST.get(str(key))
        if (last is not None
                and now - last < float(_ASR_RELEASE_WARN_INTERVAL_S)):
            return
        _ASR_RELEASE_LOG_LAST[str(key)] = now
    logger.warning(msg)


def _asr_rearm_releasing_groups():
    """扫描 releasing && users==0 组并重新拉起释放重试（无活跃线程时）。"""
    ready = []
    with _ASR_GROUPS_LOCK:
        for entry in _ASR_GROUPS.values():
            if not isinstance(entry, dict):
                continue
            if (entry.get("releasing")
                    and not int(entry.get("users") or 0)):
                ready.append(copy.deepcopy(entry))
    for item in ready:
        try:
            _asr_group_start_release_retry(item)
        except Exception:
            logger.warning("ASR 组释放重试重入失败", exc_info=True)
    return len(ready)


def _asr_groups_any_active_users_locked():
    for entry in _ASR_GROUPS.values():
        if int(entry.get("users") or 0) > 0:
            return True
    return False


def _asr_group_try_unload_idle(entry):
    """释放核验失败时若网关完全空闲，主动整网关卸载停 worker 后重试核验。

    仅当当前无 ASR 在途请求（_asr_active==0）、无任何带引用组、队列快照
    合法且所有 asr 目标 active/waiting/loading=0 时允许；否则 fail-closed。
    """
    if not isinstance(entry, dict):
        return False
    with _cond:
        if _asr_active > 0:
            return False
    with _ASR_GROUPS_LOCK:
        if _asr_groups_any_active_users_locked():
            return False
    snap = _asr_queue_snapshot(timeout=2.0)
    if not isinstance(snap, dict):
        return False
    targets = snap.get("targets")
    if not isinstance(targets, dict):
        return False
    loading_total = snap.get("loading_total")
    if (isinstance(loading_total, bool)
            or not isinstance(loading_total, int) or loading_total != 0):
        return False
    for target, node in targets.items():
        if not isinstance(target, str):
            return False
        if not target.startswith("asr:"):
            continue
        if not isinstance(node, dict):
            return False
        for field in ("active", "waiting"):
            val = node.get(field)
            if (isinstance(val, bool) or not isinstance(val, int)
                    or val != 0):
                return False
    try:
        return bool(_asr_gateway_unload(mark_groups=False))
    except Exception:
        return False


def _asr_group_release_ref(lease_id):
    """请求结束：引用减一；持久组不按请求释放，仅推进已标记释放的组。"""
    lid = str(lease_id or "")
    ready = None
    with _ASR_GROUPS_LOCK:
        entry = _asr_group_lookup_locked(lid)
        if entry is None:
            return
        entry["users"] = max(0, int(entry.get("users") or 0) - 1)
        _asr_group_bump_locked(entry)
        if entry["users"] == 0 and (
                entry.get("releasing") or entry.get("stopping")
                or entry.get("release_pending")):
            entry["releasing"] = True
            entry["stopping"] = True
            if not entry.get("release_reason"):
                entry["release_reason"] = "pending"
            _asr_group_bump_locked(entry)
            _asr_group_stop_keepalive_locked(entry)
            ready = copy.deepcopy(entry)
    if ready is not None:
        _asr_group_start_release_retry(ready)


def _asr_groups_mark_unloaded():
    """ASR 网关已确认卸载/空闲：把引用为 0 的持久组标为待释放并启动重试。"""
    ready = []
    with _ASR_GROUPS_LOCK:
        for entry in _ASR_GROUPS.values():
            if entry.get("orphan_only"):
                continue
            if int(entry.get("users") or 0) != 0:
                continue
            entry["accepting"] = False
            entry["stopping"] = True
            entry["releasing"] = True
            entry["release_pending"] = True
            entry["release_reason"] = entry.get("release_reason") or "gateway_idle"
            _asr_group_bump_locked(entry)
            _asr_group_stop_keepalive_locked(entry)
            ready.append(copy.deepcopy(entry))
    for item in ready:
        _asr_group_start_release_retry(item)
    return len(ready)


def _asr_gateway_json_snapshot(path, timeout=2.0):
    try:
        timeout = float(timeout)
    except (TypeError, ValueError):
        return None
    if timeout <= 0:
        return None
    timeout = min(2.0, timeout)
    try:
        rq = urllib.request.Request(
            ASR_GATEWAY_URL + path,
            headers={"X-Api-Key": ASR_GATEWAY_KEY})
        with _AGENT_OPENER.open(rq, timeout=timeout) as r:
            data = json.loads(r.read())
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _asr_gateway_models_snapshot(timeout=2.0):
    return _asr_gateway_json_snapshot("/api/models", timeout=timeout)


def _asr_gateway_detail_snapshot(timeout=2.0):
    return _asr_gateway_json_snapshot("/api/status/detail", timeout=timeout)


def _asr_group_release_verified(entry):
    """整组释放前核验（fail-closed）：网关队列空闲、组卡无已加载 worker、
    组卡无残留计算进程；任一来源缺测/非法均不确认。"""
    if not isinstance(entry, dict):
        return False
    gpus = set(int(g) for g in (entry.get("gpus") or []))
    model = str(entry.get("model") or "")
    if not gpus or not model:
        return False
    snap = _asr_queue_snapshot(timeout=2.0)
    if not isinstance(snap, dict):
        return False
    targets = snap.get("targets")
    if not isinstance(targets, dict):
        return False
    loading_total = snap.get("loading_total")
    if (isinstance(loading_total, bool)
            or not isinstance(loading_total, int) or loading_total != 0):
        return False
    for target, node in targets.items():
        if not isinstance(target, str) or not target.startswith("asr:"):
            continue
        if not isinstance(node, dict):
            return False
        active = node.get("active")
        waiting = node.get("waiting")
        if (isinstance(active, bool) or not isinstance(active, int)
                or active != 0):
            return False
        if (isinstance(waiting, bool) or not isinstance(waiting, int)
                or waiting != 0):
            return False
    models = _asr_gateway_models_snapshot(timeout=2.0)
    if not isinstance(models, dict) or models.get("ok") is not True:
        return False
    mrow = (models.get("models") or {}).get(model) \
        if isinstance(models.get("models"), dict) else None
    if not isinstance(mrow, dict):
        return False
    workers = mrow.get("workers")
    if not isinstance(workers, list):
        return False
    for w in workers:
        if not isinstance(w, dict):
            return False
        wg = w.get("gpus")
        alive = w.get("alive")
        if (not isinstance(wg, list)
                or any(isinstance(g, bool) or not isinstance(g, int) or g < 0
                       for g in wg)):
            return False
        if not isinstance(alive, bool):
            return False
        if set(wg) & gpus and alive:
            return False
    detail = _asr_gateway_detail_snapshot(timeout=2.0)
    if not isinstance(detail, dict) or detail.get("ok") is not True:
        return False
    dmodels = detail.get("models")
    if not isinstance(dmodels, dict):
        return False
    drow = dmodels.get(model)
    if not isinstance(drow, list):
        return False
    for item in drow:
        if not isinstance(item, dict):
            return False
        ig = item.get("gpus")
        if (not isinstance(ig, list)
                or any(isinstance(g, bool) or not isinstance(g, int) or g < 0
                       for g in ig)):
            return False
        if set(ig) & gpus:
            return False
    apps = _tts_gpu_compute_apps()
    if apps is None:
        return False
    for _pid, idx in apps:
        if idx in gpus:
            return False
    return True


def _asr_group_release_once(entry):
    """整组释放：核验 -> 中心 release；释放前复核 entry 仍存在/仍释放/无引用。"""
    lid = str(entry.get("id") or "")
    ep = int(entry.get("epoch") or 0)
    with _ASR_GROUPS_LOCK:
        cur = _asr_group_lookup_locked(lid, ep)
        if (cur is None or not cur.get("releasing")
                or cur.get("users")
                or int(cur.get("epoch") or 0) != ep):
            return False
        snap = copy.deepcopy(cur)
    if not _asr_group_release_verified(snap):
        if _asr_group_try_unload_idle(snap):
            if not _asr_group_release_verified(snap):
                raise RuntimeError("ASR 组服务/显存未确认释放")
        else:
            raise RuntimeError("ASR 组服务/显存未确认释放")
    with _ASR_GROUPS_LOCK:
        cur = _asr_group_lookup_locked(lid, ep)
        if (cur is None or not cur.get("releasing")
                or cur.get("users")
                or int(cur.get("epoch") or 0) != ep):
            return False
        if _asr_group_state(cur) != _asr_group_state(snap):
            return False
        _asr_group_bump_locked(cur)
    try:
        _center_lease_post(
            "/api/cluster/lease/release",
            {"lease_id": lid, "epoch": ep, "domain": "ASR"}, timeout=15)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    with _ASR_GROUPS_LOCK:
        cur = _asr_group_lookup_locked(lid, ep)
        if cur is not None:
            cur["center_released"] = True
            _asr_group_bump_locked(cur)
    return True


def _asr_group_finish_release(lid, ep):
    events = []
    with _ASR_GROUPS_LOCK:
        cur = _asr_group_lookup_locked(lid, ep)
        if cur is None:
            return
        key = _asr_group_key(cur)
        _ASR_GROUPS.pop(key, None)
        threads = _ASR_GROUP_THREADS.pop(key, None)
        if isinstance(threads, dict):
            rs = threads.get("release_stop")
            if rs is not None:
                events.append(rs)
        ev = _ASR_GROUP_STOP.pop(key, None)
        if ev is not None:
            events.append(ev)
    with _ASR_RELEASE_LOG_LOCK:
        _ASR_RELEASE_LOG_LAST.pop(str(key), None)
    for ev in events:
        ev.set()


def _asr_group_release_current(lid, ep):
    """整组释放（单飞）：持 _ASR_RELEASE_LOCK 与 adopt 串行化。"""
    with _ASR_RELEASE_LOCK:
        with _ASR_GROUPS_LOCK:
            cur = _asr_group_lookup_locked(lid, ep)
            if cur is None:
                return True
            if not cur.get("releasing"):
                return True
            if cur.get("users"):
                return False
        try:
            done = _asr_group_release_once(cur)
        except Exception as e:
            _asr_release_warn_throttled(
                _asr_group_key(cur) or lid,
                f"ASR 组安全释放未完成: {str(e)[:160]}")
            return False
        if not done:
            return False
        _asr_group_finish_release(lid, int(ep))
        return True


def _asr_group_start_release_retry(entry):
    """启动释放重试线程：独立 release_stop 事件，不复用 keepalive 事件。"""
    if not isinstance(entry, dict):
        return
    lid = str(entry.get("id") or "")
    ep = int(entry.get("epoch") or 0)
    with _ASR_GROUPS_LOCK:
        cur = _asr_group_lookup_locked(lid, ep)
        if (cur is None or not cur.get("releasing")
                or cur.get("users")):
            return
        key = _asr_group_key(cur)
        threads = _ASR_GROUP_THREADS.setdefault(key, {})
        t = threads.get("release")
        old_stop = threads.get("release_stop")
        if (t is not None and t.is_alive()
                and not (old_stop is not None and old_stop.is_set())):
            return
        stop_ev = threading.Event()
        threads["release_stop"] = stop_ev
        t = threading.Thread(target=_asr_group_release_retry,
                             args=(lid, ep, key, stop_ev), daemon=True,
                             name=f"asr-group-release-{lid[:12]}")
        threads["release"] = t
        t.start()


def _asr_group_release_retry(lid, ep, key=None, stop_ev=None):
    """持续释放重试：退避降频（5s→30s→120s），不永久放弃；可被重入唤醒。"""
    key = key or str(lid)
    if stop_ev is None:
        stop_ev = threading.Event()
    attempt = 0
    while True:
        if stop_ev.is_set():
            return
        try:
            if _asr_group_release_current(lid, ep):
                return
        except Exception as e:
            _asr_release_warn_throttled(
                key, f"ASR 组释放重试异常: {str(e)[:160]}")
        with _ASR_GROUPS_LOCK:
            cur = _asr_group_lookup_locked(lid, ep)
            if cur is None or not cur.get("releasing"):
                return
        delay = _asr_group_release_retry_delay_s(attempt)
        attempt += 1
        if stop_ev.wait(delay):
            return

TTS_DISPATCH_KEY = os.environ.get("TTS_GATEWAY_KEY", "").strip()


def _tts_gateway_dispatched(request):
    """仅同机、有效节点令牌 + 独立网关凭据的 tts_multi 代理可快速回调。"""
    if APP_ROLE != "node" or not NODE_TOKEN or not TTS_DISPATCH_KEY:
        return False
    host = getattr(getattr(request, "client", None), "host", "") or ""
    if host not in ("127.0.0.1", "::1", "localhost"):
        return False
    got = (request.headers.get("x-node-token") or "").strip()
    marker = (request.headers.get("x-tts-gateway-dispatched") or "").strip()
    key = (request.headers.get("x-tts-gateway-key") or "").strip()
    return (hmac.compare_digest(got, NODE_TOKEN)
            and hmac.compare_digest(key, TTS_DISPATCH_KEY)
            and marker == "1")


def _tts_generation(call, weight=1, gateway_dispatched=False, group=None,
                    group_token=""):
    """TTS 生成统一入口：pending 只统计“还在等待”的请求。

    可信 tts_multi 代理已在网关 queue_sched 入队，回调 BFF 时不再重复
    `_admit`；中心租约仍由本函数 acquire/put，并保留 begin/end 生命周期。
    group 不为空时为 placement 已 adopt 组：只引用该组租约（不再 acquire），
    请求结束只减 users，不按请求 release 整组。
    """
    if group is not None:
        lid = group.get("id")
        ep = int(group.get("epoch") or 0)
        wait_key = uuid.uuid4().hex
        with _cond:
            _tts["pending"] += 1
        with _TTS_LEASE_CV:
            cur = _tts_group_lookup_locked(lid, ep)
            if cur is not None and cur.get("accepting", True) \
                    and not cur.get("stopping"):
                cur["pending"] = int(cur.get("pending") or 0) + 1
                cur.setdefault("waiting_since", {})[wait_key] = time.monotonic()
                _TTS_LEASE_CV.notify_all()
            else:
                cur = None
        if cur is None:
            with _cond:
                _tts["pending"] = max(0, _tts["pending"] - 1)
            _tts_lease_put(group_token)
            raise HTTPException(503, "TTS 组已停止新放置")
        pending_cleared = False
        try:
            if not _tts_begin_request(timeout=600, group=group):
                raise HTTPException(
                    503, _tts.get("error") or "TTS 资源繁忙，请稍后重试")
            pending_cleared = True
            with _cond:
                _tts["pending"] = max(0, _tts["pending"] - 1)
            try:
                return call()
            finally:
                _tts_end_request(group=group)
        finally:
            if not pending_cleared:
                with _cond:
                    _tts["pending"] = max(0, _tts["pending"] - 1)
                with _TTS_LEASE_CV:
                    cur = _tts_group_lookup_locked(lid, ep)
                    if cur is not None:
                        cur["pending"] = max(0, int(cur.get("pending") or 0) - 1)
                        (cur.get("waiting_since") or {}).pop(wait_key, None)
                        _TTS_LEASE_CV.notify_all()
            _tts_lease_put(group_token)
    with _cond:
        _tts["pending"] += 1
    waiting = True
    try:
        if gateway_dispatched:
            # 网关已入队：只去掉重复的本地 _admit；中心租约仍由 BFF 负责。
            tok = _tts_lease_acquire(
                int(_settings.get("queue_timeout") or 600))
            if not tok:
                raise HTTPException(503, "TTS 等待 GPU 租约超时")
            try:
                if not _tts_begin_request(timeout=600):
                    raise HTTPException(503, _tts.get("error") or "TTS 资源繁忙，请稍后重试")
                waiting = False
                with _cond:
                    _tts["pending"] = max(0, _tts["pending"] - 1)
                try:
                    return call()
                finally:
                    _tts_end_request()
            finally:
                _tts_lease_put(tok)
        with _admit("tts", weight):
            tok = _tts_lease_acquire(
                int(_settings.get("queue_timeout") or 600))
            if not tok:
                raise HTTPException(503, "TTS 等待 GPU 租约超时")
            try:
                if not _tts_begin_request(timeout=600):
                    raise HTTPException(503, _tts.get("error") or "TTS 资源繁忙，请稍后重试")
                waiting = False
                with _cond:
                    _tts["pending"] = max(0, _tts["pending"] - 1)
                try:
                    return call()
                finally:
                    _tts_end_request()
            finally:
                _tts_lease_put(tok)
    finally:
        if waiting:
            with _cond:
                _tts["pending"] = max(0, _tts["pending"] - 1)


def _validate_tts_speak(variant, text, language, speaker, instruct):
    """BFF 侧先校验，避免非法请求触发停图像 + 加载 TTS 的 30~120s 切换。"""
    if variant not in ("custom", "design"):
        raise HTTPException(400, "variant 必须是 custom 或 design")
    if not (text or "").strip():
        raise HTTPException(400, "text 不能为空")
    if len(text) > 2000:
        raise HTTPException(400, "text 不能超过 2000 字")
    if not (language or "").strip():
        raise HTTPException(400, "language 不能为空")
    if variant == "custom" and not (speaker or "").strip():
        raise HTTPException(400, "custom 需要 speaker")
    if variant == "design" and not (instruct or "").strip():
        raise HTTPException(400, "design 需要 instruct")


# ==================== Clone 音色库（voice_id 复用） ====================
_VOICE_ID_RE = re.compile(r"^v_[A-Za-z0-9]{8,32}$")


def _voice_paths(voice_id):
    if not _VOICE_ID_RE.fullmatch(voice_id or ""):
        return None, None
    base = os.path.join(TTS_VOICES_DIR, voice_id)
    return base + ".wav", base + ".json"


def _load_voice(voice_id):
    wav, meta = _voice_paths(voice_id)
    if not wav or not os.path.isfile(wav) or not os.path.isfile(meta):
        return None
    try:
        with open(meta, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    data["id"] = voice_id
    data["ref_audio"] = wav
    return data


def _list_voices():
    out = []
    try:
        names = sorted(os.listdir(TTS_VOICES_DIR))
    except OSError:
        return out
    for name in names:
        if not name.endswith(".json"):
            continue
        vid = name[:-5]
        data = _load_voice(vid)
        if data:
            data.pop("ref_audio", None)
            out.append(data)
    return out


def _save_voice(wav_path, ref_text, name="", description="",
                x_vector_only_mode=False):
    """把已转好的 24k 单声道 WAV 注册为可复用音色。"""
    voice_id = "v_" + uuid.uuid4().hex[:16]
    dst_wav, dst_meta = _voice_paths(voice_id)
    os.makedirs(TTS_VOICES_DIR, exist_ok=True)
    try:
        os.replace(wav_path, dst_wav)
    except OSError:
        # /tmp 与输出目录可能不在同一文件系统，跨设备时用 move 兜底
        import shutil
        shutil.move(wav_path, dst_wav)
    try:
        with wave.open(dst_wav, "rb") as w:
            duration = round(w.getnframes() / float(w.getframerate()), 2)
    except Exception:
        duration = 0.0
    meta = {"id": voice_id, "name": name or voice_id,
            "ref_text": ref_text or "", "file": os.path.basename(dst_wav),
            "duration": duration, "created": time.time(),
            "x_vector_only_mode": bool(x_vector_only_mode),
            "description": description or ""}
    with open(dst_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def _convert_ref_to_wav(src, dst):
    """把上传的参考音频转成 24k 单声道 WAV，限制 60 秒。"""
    cmd = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error",
           "-protocol_whitelist", "file", "-i", src,
           "-t", "60", "-ac", "1", "-ar", "24000", "-f", "wav", dst]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=180)
    except (subprocess.CalledProcessError, FileNotFoundError,
            subprocess.TimeoutExpired):
        raise HTTPException(400, "无法解析参考音频")
    try:
        with wave.open(dst, "rb") as w:
            duration = w.getnframes() / float(w.getframerate())
    except Exception:
        raise HTTPException(400, "参考音频转换失败")
    if duration <= 0 or duration > 60:
        raise HTTPException(400, "参考音频时长需在 60 秒以内")
    return duration


# ==================== 批量合成（2 个 worker 动态分 batch） ====================
def _batch_item_dict(item):
    if hasattr(item, "model_dump"):
        return item.model_dump()
    return item.dict()


def _estimate_tts_tokens(text):
    """保守估算单条需要的 max_new_tokens；12Hz 约 2.5–3 帧/字。"""
    return min(8000, max(256, int(len(text or "") * 3) + 256))


def _resolve_batch_items(items):
    out = []
    voice_root = os.path.realpath(TTS_VOICES_DIR) + os.sep
    for it in items:
        if it.variant == "clone" and it.voice_id:
            voice = _load_voice(it.voice_id)
            if not voice:
                raise HTTPException(400, f"{it.id}: voice_id 不存在")
            it.ref_audio = voice["ref_audio"]
            it.ref_text = voice.get("ref_text", "")
            it.x_vector_only_mode = bool(voice.get("x_vector_only_mode"))
        if it.variant == "clone":
            if not (it.ref_audio or "").strip():
                raise HTTPException(400, f"{it.id}: clone 需要 voice_id 或 ref_audio")
            real = os.path.realpath(it.ref_audio)
            if not real.startswith(voice_root) or not os.path.isfile(real):
                raise HTTPException(400, f"{it.id}: ref_audio 不在音色库目录")
        out.append(it)
    return out


def _pack_batch_groups(items, max_tokens, max_items):
    """按 variant/speaker/voice 分组，再按 token 预算和条数打包。"""
    groups = {}
    for it in items:
        if it.variant == "design":
            key = ("design", it.id)
        elif it.variant == "clone":
            key = ("clone", os.path.realpath(it.ref_audio or ""),
                   it.ref_text or "", bool(it.x_vector_only_mode))
        else:
            key = ("custom", it.speaker or "", it.language or "Auto")
        groups.setdefault(key, []).append(it)
    batches = []
    for key, group in groups.items():
        if key[0] == "design":
            for it in group:
                batches.append([it])
            continue
        cur, cur_tokens = [], 0
        for it in group:
            tokens = _estimate_tts_tokens(it.text)
            if cur and (len(cur) >= max_items
                        or cur_tokens + tokens > max_tokens):
                batches.append(cur)
                cur, cur_tokens = [], 0
            cur.append(it)
            cur_tokens += tokens
        if cur:
            batches.append(cur)
    return batches


def _run_tts_batch(req):
    if not req.items:
        raise HTTPException(400, "items 不能为空")
    if len(req.items) > 200:
        raise HTTPException(400, "items 不能超过 200 条")
    ids = set()
    for it in req.items:
        if not (it.id or "").strip() or it.id in ids:
            raise HTTPException(400, "item id 不能为空或重复")
        ids.add(it.id)
        if it.variant not in ("custom", "clone", "design"):
            raise HTTPException(400, f"{it.id}: 未知 variant")
        if not (it.text or "").strip():
            raise HTTPException(400, f"{it.id}: text 不能为空")
        if len(it.text) > 8000:
            raise HTTPException(400, f"{it.id}: text 不能超过 8000 字")
        if not (it.language or "").strip():
            raise HTTPException(400, f"{it.id}: language 不能为空")
        if it.variant == "custom" and not (it.speaker or "").strip():
            raise HTTPException(400, f"{it.id}: custom 需要 speaker")
        if it.variant == "design" and not (it.instruct or "").strip():
            raise HTTPException(400, f"{it.id}: design 需要 instruct")
    req.items = _resolve_batch_items(req.items)
    max_tokens = max(512, min(30000, int(req.max_batch_tokens)))
    max_items = max(1, min(16, int(req.max_batch_items)))
    batches = _pack_batch_groups(req.items, max_tokens, max_items)

    if not _tts_begin_request(timeout=600):
        raise HTTPException(503, _tts.get("error") or "TTS 资源繁忙，请稍后重试")
    try:
        job_id = uuid.uuid4().hex
        job_dir = os.path.join(TTS_BATCH_ROOT, job_id)
        os.makedirs(job_dir, exist_ok=True)
        q = queue.Queue()
        for batch in batches:
            q.put((batch, max(_estimate_tts_tokens(it.text) for it in batch)))
        results = []
        results_lock = threading.Lock()
        errors = []

        def _lane(port):
            while True:
                try:
                    batch, max_new = q.get_nowait()
                except queue.Empty:
                    return
                body = {"job_id": job_id,
                        "items": [_batch_item_dict(it) for it in batch],
                        "max_new_tokens": max_new}
                code, resp, _ = _tts_call(
                    "POST", "/api/tts/batch", body=body, timeout=7200,
                    port=port)
                if code == 200:
                    try:
                        data = json.loads(resp)
                        with results_lock:
                            results.extend(data.get("items") or [])
                    except Exception as e:  # noqa: BLE001
                        with results_lock:
                            errors.append(str(e))
                else:
                    err = _tts_detail(resp)
                    with results_lock:
                        for it in batch:
                            results.append({"id": it.id, "file": None,
                                            "duration": 0, "error": err})

        threads = [threading.Thread(target=_lane, args=(w["port"],), daemon=True)
                   for w in TTS_WORKERS]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        manifest = {"job_id": job_id, "created": time.time(),
                    "items": results, "errors": errors}
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("manifest.json",
                       json.dumps(manifest, ensure_ascii=False, indent=2))
            for item in results:
                name = item.get("file")
                if not name:
                    continue
                path = os.path.join(job_dir, os.path.basename(name))
                if os.path.isfile(path):
                    z.write(path, arcname="audio/" + os.path.basename(name))
        return Response(
            content=buf.getvalue(), media_type="application/zip",
            headers={"Content-Disposition":
                     f'attachment; filename="tts_{job_id}.zip"'})
    finally:
        _tts_end_request()


@app.post("/api/tts/batch")
def api_tts_batch(req: TTSBatchReq, request: Request):
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    _tts_reject_unhandled_placement(request)
    _tts_reject_unhandled_group_context(request)
    # 批量任务同时占用所有 TTS worker 槽位
    with _admit("tts", weight=max(1, len(TTS_WORKERS))):
        tok = _tts_lease_acquire(
            int(_settings.get("queue_timeout") or 600))
        if not tok:
            raise HTTPException(503, "TTS 等待 GPU 租约超时")
        try:
            return _run_tts_batch(req)
        finally:
            _tts_lease_put(tok)


@app.post("/api/tts/voices/clone")
def api_tts_clone_voice(request: Request,
                        ref_text: str = Form(""),
                        name: str = Form(""),
                        x_vector_only_mode: str = Form("false"),
                        apikey: str = Form(""),
                        ref_audio: UploadFile = File(...)):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    _tts_reject_unhandled_placement(request)
    if _tts_shape_headers_present(request):
        _tts_internal_group_resolve(
            request, None, require_accepting=False, add_ref=False,
            allow_missing=True)
    xv = (x_vector_only_mode or "").lower() in ("1", "true", "yes", "on")
    if not xv and not (ref_text or "").strip():
        raise HTTPException(400, "注册克隆音色需要 ref_text，或启用 x_vector_only_mode")
    if len(ref_text or "") > 2000:
        raise HTTPException(400, "ref_text 不能超过 2000 字")
    data = ref_audio.file.read(TTS_MAX_UPLOAD + 1)
    if len(data) > TTS_MAX_UPLOAD:
        raise HTTPException(400, f"参考音频超过 {TTS_MAX_UPLOAD // (1024 * 1024)}MB")
    suffix = os.path.splitext(ref_audio.filename or "ref.wav")[1].lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
        suffix = ".wav"
    fd, tmp = tempfile.mkstemp(prefix="imagehub-voice-", suffix=suffix)
    converted = tmp + ".wav"
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        _convert_ref_to_wav(tmp, converted)
        meta = _save_voice(converted, ref_text, name, x_vector_only_mode=xv)
        return JSONResponse({"ok": True, **meta})
    finally:
        for p in (tmp, converted):
            try:
                os.remove(p)
            except OSError:
                pass


@app.get("/api/tts/clone_voices")
def api_tts_clone_voices(request: Request, apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    # 只返回展示所需字段；ref_text / description / 路径不回传给调用方
    voices = []
    for v in _list_voices():
        voices.append({k: v.get(k) for k in
                       ("id", "name", "duration", "created",
                        "x_vector_only_mode")})
    return {"voices": voices}


@app.get("/api/tts/clone_voices/{voice_id}/audio")
def api_tts_clone_voice_audio(voice_id: str, request: Request,
                              apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    wav, _ = _voice_paths(voice_id)
    if not wav or not os.path.isfile(wav):
        raise HTTPException(404, "音色不存在")
    return FileResponse(wav, media_type="audio/wav",
                        filename=f"{voice_id}.wav")


@app.delete("/api/tts/clone_voices/{voice_id}")
def api_tts_clone_voice_delete(voice_id: str, request: Request,
                               apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    wav, meta = _voice_paths(voice_id)
    if not wav:
        raise HTTPException(404, "音色不存在")
    for p in (wav, meta):
        try:
            os.remove(p)
        except OSError:
            pass
    return {"ok": True}


@app.post("/api/tts/voices/design")
def api_tts_design_voice(req: TTSDesignReq, request: Request):
    """Design 一次 → 存为 Clone 音色，后续所有 lane 复用同一参考音频。"""
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    _tts_reject_unhandled_placement(request)
    model = (req.model or "qwen3-tts").strip()
    if model not in DESIGN_CAPABLE_MODELS:
        raise HTTPException(400, f"模型 {model} 不支持声音设计")
    if not _tts_model_enabled(model):
        raise HTTPException(400, f"模型 {model} 未启用")
    if not (req.description or "").strip():
        raise HTTPException(400, "description 不能为空")
    if len(req.description) > 1000:
        raise HTTPException(400, "description 不能超过 1000 字")
    if not (req.sample_text or "").strip():
        raise HTTPException(400, "sample_text 不能为空")
    if len(req.sample_text) > 2000:
        raise HTTPException(400, "sample_text 不能超过 2000 字")
    if len(req.name or "") > 256:
        raise HTTPException(400, "name 不能超过 256 字")
    t0 = time.time()
    if model == "qwen3-tts":
        payload = {"variant": "design", "text": req.sample_text,
                   "language": req.language, "speaker": None,
                   "instruct": req.description}
        group_ctx = _tts_request_group_context(request, "qwen3-tts")
        if group_ctx is not None:
            entry = group_ctx["entry"]
            ports = [int(w["port"])
                     for w in (entry.get("worker_specs") or [])]
            port = _tts_pick_worker(0, ports=ports)
            code, body, _ = _tts_generation(
                lambda: _tts_call("POST", "/api/tts/speak", body=payload,
                                  timeout=1800, port=port),
                gateway_dispatched=_tts_gateway_dispatched(request),
                group=entry, group_token=group_ctx["token"])
        else:
            port = _tts_pick_worker(0)
            code, body, _ = _tts_generation(
                lambda: _tts_call("POST", "/api/tts/speak", body=payload,
                                  timeout=1800, port=port),
                gateway_dispatched=_tts_gateway_dispatched(request))
    else:
        _tts_reject_unhandled_group_context(request)
        # 网关设计（Breeze/CosyVoice3/MOSS-VG）：无参考音频，按描述生成样本，
        # 保存为本地设计音色；后续合成复用同一参考音频，避免每卡音色漂移。
        payload = json.dumps({"model": model, "text": req.sample_text,
                              "language": req.language,
                              "instruct": req.description}).encode()
        code, body = _gw_post("/api/speak", payload, "application/json",
                              timeout=1800)
    elapsed = time.time() - t0
    if code != 200:
        detail = (_tts_detail(body) if model == "qwen3-tts"
                  else body.decode("utf-8", "ignore")[:200])
        raise HTTPException(code if code >= 400 else 503, detail)
    voice_id = "v_" + uuid.uuid4().hex[:16]
    wav, meta = _voice_paths(voice_id)
    os.makedirs(TTS_VOICES_DIR, exist_ok=True)
    with open(wav, "wb") as f:
        f.write(body)
    try:
        with wave.open(wav, "rb") as w:
            duration = round(w.getnframes() / float(w.getframerate()), 2)
    except Exception:
        duration = 0.0
    data = {"id": voice_id, "name": req.name or voice_id, "model": model,
            "ref_text": req.sample_text, "file": os.path.basename(wav),
            "duration": duration, "created": time.time(),
            "x_vector_only_mode": False,
            "description": req.description, "elapsed": round(elapsed, 1)}
    with open(meta, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return {"ok": True, **data}


_GW_PASSTHROUGH_PATHS = (
    "api/models", "api/speak", "api/voices", "api/pronunciation",
    "api/queue", "api/status/detail", "api/lora", "api/load", "api/unload",
)
_GW_LEASE_PATHS = ("api/speak", "api/voices/clone", "api/voices/design",
                   "api/lora/preload", "api/load")
_GW_ADMIN_PATHS = ("api/load", "api/unload")
_GW_MAX_BODY = 32 * 1024 * 1024


def _gw_path_allowed(path):
    p = (path or "").strip("/")
    if not p or ".." in p or "//" in p or "://" in p:
        return False
    return any(p == x or p.startswith(x + "/")
               for x in _GW_PASSTHROUGH_PATHS)


def _gw_caller(request):
    """返回调用者身份（name/role）。X-Api-Key / Bearer / ?apikey / 网页会话。"""
    xk = (request.headers.get("x-api-key") or "").strip()
    if xk:
        ok, info = _key_valid(xk)
        if ok:
            return info or {"name": "anonymous", "role": "user"}
    q = (request.query_params.get("apikey") or "").strip()
    if q:
        ok, info = _key_valid(q)
        if ok:
            return info or {"name": "anonymous", "role": "user"}
    u = _api_key_user(request)
    if u:
        return u
    # 统一身份：网页 session 或节点转发身份（全部转发域）
    sess = _request_user(request)
    if sess:
        return {"name": sess.get("username") or sess.get("name") or "session",
                "role": "admin" if sess.get("is_admin") else "user"}
    raise HTTPException(401, "需要 API Key")


def _gw_requires_admin(method, p):
    if p in _GW_ADMIN_PATHS:
        return True
    # LoRA 写操作在网关是 admin；GET 列表/状态只读
    return p.startswith("api/lora") and method != "GET"


_GW_TEXT_LIMITS = {"qwen3-tts": 2000, "voxcpm2": 5000}
_GW_MAX_INSTRUCT = 2000
_GW_MAX_PRON = 512
# 这些模型的 pronunciations 会展开成拼音/音素 token，需要预留额外长度
_GW_PRON_EXPAND = {"indextts2", "indextts2-5", "moss15", "moss15-8b",
                   "fish-s2-pro", "voxcpm2"}


def _gw_text_limit(model):
    return _GW_TEXT_LIMITS.get(model, 20000)


def _gw_opt_str(d, key, maxlen):
    v = d.get(key)
    if v is None:
        return
    if not isinstance(v, str):
        raise HTTPException(400, f"{key} 必须是字符串")
    if len(v) > maxlen:
        raise HTTPException(400, f"{key} 不能超过 {maxlen} 字符")


def _gw_validate_speak(d, model):
    text = d.get("text")
    if not isinstance(text, str) or not text.strip():
        raise HTTPException(400, "text 不能为空")
    limit = _gw_text_limit(model)
    if len(text) > limit:
        raise HTTPException(400, f"text 不能超过 {limit} 字")
    for k, n in (("language", 64), ("speaker", 256), ("voice_id", 64),
                 ("adapter_id", 64), ("instruct", _GW_MAX_INSTRUCT)):
        _gw_opt_str(d, k, n)
    tt = d.get("tts_text")
    if tt is not None:
        if not isinstance(tt, dict) or len(tt) > len(TTS_CFG_MODELS) + 8:
            raise HTTPException(400, "tts_text 必须是模型名到文本的对象")
        for k, v in tt.items():
            if not isinstance(k, str) or len(k) > 64 \
                    or not isinstance(v, str):
                raise HTTPException(400, "tts_text 的键/值非法")
            vlim = _gw_text_limit(k)
            if len(v) > vlim:
                raise HTTPException(400, f"tts_text[{k}] 不能超过 {vlim} 字")
        if model in tt and not tt[model].strip():
            raise HTTPException(400, f"tts_text[{model}] 不能为空")
    pr = d.get("pronunciations")
    if pr is not None:
        if not isinstance(pr, list) or len(pr) > _GW_MAX_PRON:
            raise HTTPException(400, "pronunciations 最多 512 条")
        for it in pr:
            if not isinstance(it, dict):
                raise HTTPException(400, "pronunciations 每项必须是对象")
            t, p = it.get("text"), it.get("pinyin")
            if t is not None and (not isinstance(t, str) or len(t) > 32):
                raise HTTPException(400, "pronunciations.text 最长 32 字")
            if p is not None and (not isinstance(p, str) or len(p) > 64):
                raise HTTPException(400, "pronunciations.pinyin 最长 64 字符")
        if model in _GW_PRON_EXPAND and len(text) + 16 * len(pr) > limit:
            raise HTTPException(
                400, f"pronunciations 展开后可能超过 {limit} 字")


def _gw_validate_body(p, body):
    """与网关同名接口保持一致的入参校验，避免用管理员代发越权/超大请求。"""
    if p not in ("api/speak", "api/voices/design", "api/load",
                 "api/lora/preload"):
        return
    try:
        d = json.loads(body.decode("utf-8") or "{}")
    except Exception:
        raise HTTPException(400, "请求体不是合法 JSON")
    if not isinstance(d, dict):
        raise HTTPException(400, "请求体必须是对象")
    if p in ("api/speak", "api/voices/design", "api/load"):
        model = str(d.get("model") or "").strip()
        if model not in TTS_CFG_MODELS:
            raise HTTPException(400, f"model 必须是 {list(TTS_CFG_MODELS)}")
    if p == "api/speak":
        _gw_validate_speak(d, model)
    if p == "api/voices/design":
        desc = d.get("description")
        if desc is None:
            desc = d.get("instruct")
        if not isinstance(desc, str) or not desc.strip():
            raise HTTPException(400, "description 不能为空")
        if len(desc) > _GW_MAX_INSTRUCT:
            raise HTTPException(
                400, f"description 不能超过 {_GW_MAX_INSTRUCT} 字符")
        text = d.get("text")
        if text is not None:
            if not isinstance(text, str):
                raise HTTPException(400, "text 必须是字符串")
            limit = _gw_text_limit(model)
            if len(text) > limit:
                raise HTTPException(400, f"text 不能超过 {limit} 字")
        _gw_opt_str(d, "name", 256)
    if p == "api/lora/preload":
        aid = str(d.get("adapter_id") or "")
        if not aid or len(aid) > 64:
            raise HTTPException(400, "adapter_id 必填且不超过 64 字符")


@app.api_route("/api/tts/gw/{path:path}", methods=["GET", "POST", "DELETE"])
async def api_tts_gw(path: str, request: Request):
    """网关透传：VoiceHub 的 /api/models、/api/speak、/api/voices/* 等。

    只转发白名单路径与二进制响应；GPU 请求纳入 TTS 租约。调用方 ImageHub
    API Key 在这里校验后丢弃，改用网关服务 Key（节点网关不读中心 PG）。
    """
    caller = _gw_caller(request)
    has_placement = bool(_tts_header_str(request, _TTS_PLACE_HEADER))
    body = b""
    with _tts_pre_adopt_errors(request):
        if not _gw_path_allowed(path):
            raise HTTPException(404, "网关路径不在白名单")
        p = path.strip("/")
        if _gw_requires_admin(request.method, p) \
                and caller.get("role") != "admin":
            raise HTTPException(403, "该网关操作需要管理员 Key")
        try:
            clen = int(request.headers.get("content-length") or 0)
        except (TypeError, ValueError):
            clen = 0
        if clen > _GW_MAX_BODY:
            raise HTTPException(413, "请求体过大")
        body = await request.body()
        if len(body) > _GW_MAX_BODY:
            raise HTTPException(413, "请求体过大")
        if request.method != "GET":
            _gw_validate_body(p, body)
        if has_placement and p not in ("api/speak", "api/load"):
            _tts_reject_unhandled_placement(
                request, "该网关路径不支持 placement 组")
    need_lease = any(p == x or p.startswith(x) for x in _GW_LEASE_PATHS)
    lease = ""
    placement_ctx = None
    if has_placement:
        body_model = None
        try:
            if body:
                parsed = json.loads(body.decode("utf-8"))
                if isinstance(parsed, dict) and isinstance(parsed.get("model"), str):
                    body_model = parsed.get("model").strip() or None
        except Exception:
            body_model = None
        placement_ctx = await run_in_threadpool(
            _tts_adopt_placement, request, body_model)
        if placement_ctx is not None:
            lease = placement_ctx["token"]
    elif need_lease:
        lease = await run_in_threadpool(
            _tts_lease_acquire,
            int(_settings.get("queue_timeout") or 600), observe_wait=True)
        if not lease:
            raise HTTPException(503, "TTS 等待 GPU 租约超时")
    group_active_entry = None
    if placement_ctx is not None:
        entry = placement_ctx["entry"]
        rejected = False
        # qwen3-tts 经网关代理时，真正的组活动由代理回调 /api/tts/speak
        # （_tts_generation(group=...)）登记，父转发不得重复计数；
        # 其它网关模型由父转发布记组 active。
        track_parent_active = placement_ctx["model"] != "qwen3-tts"
        with _TTS_LEASE_CV:
            cur = _TTS_GROUPS.get(entry.get("id"))
            if (cur is not None
                    and int(cur.get("epoch") or 0)
                    == int(entry.get("epoch") or 0)):
                if not cur.get("accepting", True) or cur.get("stopping"):
                    rejected = True
                elif track_parent_active:
                    cur["active"] = int(cur.get("active") or 0) + 1
                    group_active_entry = cur
            else:
                rejected = True
        if rejected:
            _tts_lease_put(lease)
            # adopt 已成功后再停止属于已接单失败，不能回 not_admitted
            raise HTTPException(503, "TTS 组已停止新放置")
    try:
        if placement_ctx is not None and \
                placement_ctx["model"] == "qwen3-tts":
            # 确保 qwen 组本地 worker 就绪（真实绑定组卡），再转发网关；
            # 网关 qwen 代理回调携带组头，不再二次 acquire(default)。
            ok_ready = await run_in_threadpool(
                _tts_group_prepare_ready, placement_ctx["entry"])
            if not ok_ready:
                raise HTTPException(
                    503, _tts.get("error") or "Qwen3-TTS 组加载失败")
        gw = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
        key = os.environ.get("TTS_GATEWAY_KEY", "")
        url = gw + "/" + p
        # query 只信 scope["query_string"]（request.url.query 由 Host 头重拼，
        # Host 含 ? 时会被带偏）
        raw_query = _forward_raw_query(request)
        if raw_query:
            url += "?" + raw_query
        headers = {}
        for k, v in request.headers.items():
            lk = k.lower()
            if lk in ("host", "content-length", "connection",
                      "cookie", "authorization", "x-api-key",
                      "x-node-token", "x-agent-token",
                      "x-lora-key", "x-principal",
                      "accept-encoding") or lk.startswith("x-aster-"):
                continue
            headers[k] = v
        if key:
            headers["X-Api-Key"] = key
        if placement_ctx is not None:
            entry = placement_ctx["entry"]
            headers["X-Aster-Group-Id"] = entry["group_id"]
            headers["X-Aster-Model"] = entry["model"]
            headers["X-Aster-Gpus"] = ",".join(
                str(g) for g in entry["gpus"])
            headers["X-Aster-Workers"] = str(entry["workers"])
            headers["X-Aster-Mem-Budget-Mb"] = str(
                int(entry.get("mem_budget_mb") or 0))
        rq = urllib.request.Request(
            url, data=body if body else None, headers=headers,
            method=request.method)

        def _do():
            try:
                with _AGENT_OPENER.open(rq, timeout=1800) as r:
                    return r.status, list(r.headers.items()), r.read()
            except urllib.error.HTTPError as e:
                return (e.code,
                        list(e.headers.items()) if e.headers else [],
                        e.read())

        status, hdrs, data = await run_in_threadpool(_do)
        if placement_ctx is not None and status in (400, 429, 503):
            try:
                err_body = json.loads(data.decode("utf-8"))
            except Exception:
                err_body = None
            if isinstance(err_body, dict) and (
                    err_body.get("error") == "not_admitted"
                    or isinstance(err_body.get("detail"), dict)
                    and err_body["detail"].get("error") == "not_admitted"):
                data = json.dumps({
                    "error": "tts_backend_rejected",
                    "executed_unknown": True,
                    "reason": "组请求已接单后后端拒绝，不得按未接单重试",
                }).encode("utf-8")
    finally:
        if group_active_entry is not None:
            ready_entry = None
            with _TTS_LEASE_CV:
                cur = _TTS_GROUPS.get(group_active_entry.get("id"))
                if (cur is not None
                        and int(cur.get("epoch") or 0)
                        == int(group_active_entry.get("epoch") or 0)):
                    cur["active"] = max(0, int(cur.get("active") or 0) - 1)
                    if (cur.get("stopping") and not cur.get("users")
                            and not cur.get("active")
                            and not cur.get("pending")):
                        ready_entry = cur
                    _TTS_LEASE_CV.notify_all()
            if ready_entry is not None:
                await run_in_threadpool(
                    _tts_group_start_release_retry, ready_entry)
        if lease:
            _tts_lease_put(lease)
    skip = {"content-length", "content-type", "transfer-encoding",
            "connection", "set-cookie", "content-encoding"}
    out_headers = {k: v for k, v in hdrs if k.lower() not in skip}
    ctype = next((v for k, v in hdrs if k.lower() == "content-type"), None)
    return Response(content=data, status_code=status,
                    headers=out_headers, media_type=ctype)


@app.post("/api/tts/speak")
def api_tts_speak(req: TTSSpeakReq, request: Request):
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    with _tts_pre_adopt_errors(request):
        _validate_tts_speak(req.variant, req.text, req.language,
                            req.speaker, req.instruct)
        payload = {"variant": req.variant, "text": req.text,
                   "language": req.language, "speaker": req.speaker,
                   "instruct": req.instruct}
    placement_ctx = _tts_request_group_context(request, "qwen3-tts")
    if placement_ctx is not None:
        entry = placement_ctx["entry"]
        ports = [int(w["port"]) for w in (entry.get("worker_specs") or [])]
        port = _tts_pick_worker(req.lane, ports=ports)
        t0 = time.time()
        code, body, _ = _tts_generation(
            lambda: _tts_call("POST", "/api/tts/speak", body=payload,
                              timeout=1800, port=port),
            gateway_dispatched=_tts_gateway_dispatched(request),
            group=entry, group_token=placement_ctx["token"])
    else:
        port = _tts_pick_worker(req.lane)
        t0 = time.time()
        code, body, _ = _tts_generation(
            lambda: _tts_call("POST", "/api/tts/speak", body=payload, timeout=1800,
                              port=port),
            gateway_dispatched=_tts_gateway_dispatched(request))
    elapsed = time.time() - t0
    if code != 200:
        raise HTTPException(code if code >= 400 else 503, _tts_detail(body))
    if req.store:
        try:
            _tts_save_result(req.variant, req.text, req.language, req.speaker or "",
                             req.instruct or "", body, elapsed)
        except Exception:
            logger.warning("TTS 记录写入失败", exc_info=True)
    return _tts_audio_response(body)


@app.post("/api/tts/adapter/load")
def api_tts_adapter_load(req: TTSAdapterReq, request: Request):
    """把 Qwen3-TTS LoRA adapter 加载到所有 TTS worker（管理员）。"""
    _require_admin(request)
    _tts_reject_unhandled_placement(request)
    meta = _tts_lora_meta(req.adapter_id)
    group_ctx = _tts_request_group_context(request, "qwen3-tts")
    specs = ([dict(w) for w in (group_ctx["entry"].get("worker_specs") or [])]
             if group_ctx is not None else list(TTS_WORKERS))

    def call():
        loaded = []
        try:
            for w in specs:
                code, body, _ = _tts_call(
                    "POST", "/adapter/load", body=meta, timeout=900,
                    port=w["port"])
                if code != 200:
                    raise HTTPException(
                        code if code >= 400 else 503, _tts_detail(body))
                loaded.append(w["port"])
            return loaded
        except HTTPException:
            for p in loaded:
                _tts_call("POST", "/adapter/unload", body={}, timeout=120,
                          port=p)
            raise

    if group_ctx is not None:
        ports = _tts_generation(
            call, group=group_ctx["entry"],
            group_token=group_ctx["token"])
    else:
        ports = _tts_generation(call)
    return {"ok": True, "adapter_id": meta["adapter_id"],
            "speaker": meta["speaker"], "speaker_id": meta["speaker_id"],
            "scale": meta["scale"], "wrap": meta["wrap"], "workers": ports}


@app.post("/api/tts/adapter/unload")
def api_tts_adapter_unload(request: Request):
    _require_admin(request)
    _tts_reject_unhandled_placement(request)
    group_ctx = _tts_request_group_context(request, "qwen3-tts")
    try:
        workers = ([dict(w) for w in (group_ctx["entry"].get("worker_specs")
                                      or [])]
                   if group_ctx is not None else list(TTS_WORKERS))
        done, skipped, failed = [], [], []
        for w in workers:
            if _tts_worker(w["port"])["state"] != "ready":
                skipped.append(w["port"])
                continue
            code, body, _ = _tts_call("POST", "/adapter/unload", body={},
                                      timeout=120, port=w["port"])
            if code == 200:
                done.append(w["port"])
            else:
                failed.append({"port": w["port"], "code": code,
                               "detail": _tts_detail(body)})
        if failed:
            raise HTTPException(
                409, f"部分 worker 卸载失败（可能有请求在途）: {failed}")
        return {"ok": True, "unloaded": done, "skipped": skipped}
    finally:
        if group_ctx is not None:
            _tts_lease_put(group_ctx["token"])


@app.get("/api/tts/adapter/status")
def api_tts_adapter_status(request: Request):
    _require_admin(request)
    out = []
    for w in TTS_WORKERS:
        code, body, _ = _tts_call("GET", "/adapter/status", timeout=10,
                                  port=w["port"])
        if code == 200:
            try:
                out.append({"port": w["port"],
                            "adapter": json.loads(body).get("adapter")})
            except Exception:
                out.append({"port": w["port"], "adapter": None})
        else:
            out.append({"port": w["port"], "adapter": None,
                        "error": _tts_detail(body)})
    return {"ok": True, "workers": out}


@app.post("/api/tts/adapter_speak")
def api_tts_adapter_speak(req: TTSAdapterSpeakReq, request: Request):
    """用 Qwen3-TTS LoRA adapter 合成。管理员专用，供 TTS 网关代理调用。"""
    _require_admin(request)
    with _tts_pre_adopt_errors(request):
        meta = _tts_lora_meta(req.adapter_id)
        text = (req.text or "").strip()
        if not text:
            raise HTTPException(400, "text 不能为空")
        if len(text) > 2000:
            raise HTTPException(400, "text 不能超过 2000 字")
        language = (req.language or "Auto").strip() or "Auto"
        n = max(64, min(8192, int(req.max_new_tokens or 4096)))
    group_ctx = _tts_request_group_context(request, "qwen3-tts")

    def call():
        port = _picked_port()
        code, body, _ = _tts_call("POST", "/adapter/load", body=meta,
                                  timeout=900, port=port)
        if code != 200:
            raise HTTPException(code if code >= 400 else 503,
                                _tts_detail(body))
        code, body, _ = _tts_call(
            "POST", "/api/tts/adapter_speak",
            body={"adapter_id": meta["adapter_id"], "text": text,
                  "language": language, "max_new_tokens": n},
            timeout=1800, port=port)
        if code != 200:
            raise HTTPException(code if code >= 400 else 503,
                                _tts_detail(body))
        return body

    if group_ctx is not None:
        entry = group_ctx["entry"]
        ports = [int(w["port"]) for w in (entry.get("worker_specs") or [])]

        def _picked_port():
            return _tts_pick_worker(ports=ports)
        try:
            t0 = time.time()
            data = _tts_generation(
                call, gateway_dispatched=_tts_gateway_dispatched(request),
                group=entry, group_token=group_ctx["token"])
        except Exception:
            raise
    else:
        def _picked_port():
            return _tts_pick_worker()
        t0 = time.time()
        data = _tts_generation(
            call, gateway_dispatched=_tts_gateway_dispatched(request))
    elapsed = time.time() - t0
    try:
        _tts_save_result("adapter", text, language, meta["adapter_id"], "",
                         data, elapsed, model="qwen3-tts")
    except Exception:
        logger.warning("TTS adapter 记录写入失败", exc_info=True)
    resp = _tts_audio_response(data)
    resp.headers["X-LoRA-Adapter"] = meta["adapter_id"]
    resp.headers["X-LoRA-Scale"] = str(meta["scale"])
    resp.headers["X-Speaker"] = meta["speaker"]
    return resp


@app.post("/api/tts/clone")
def api_tts_clone(request: Request,
                  text: str = Form(""), language: str = Form("Auto"),
                  ref_text: str = Form(""), x_vector_only_mode: str = Form("false"),
                  apikey: str = Form(""),
                  ref_audio: UploadFile = File(...)):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    with _tts_pre_adopt_errors(request):
        if not (text or "").strip():
            raise HTTPException(400, "text 不能为空")
        if len(text) > 2000:
            raise HTTPException(400, "text 不能超过 2000 字")
        if not (language or "").strip():
            raise HTTPException(400, "language 不能为空")
        xv = (x_vector_only_mode or "").lower() in ("1", "true", "yes", "on")
        if not xv and not (ref_text or "").strip():
            raise HTTPException(400, "克隆需要 ref_text，或启用 x_vector_only_mode")
        data = ref_audio.file.read(TTS_MAX_UPLOAD + 1)
        if len(data) > TTS_MAX_UPLOAD:
            raise HTTPException(400, f"参考音频超过 {TTS_MAX_UPLOAD // (1024 * 1024)}MB")
        body, ctype = _multipart_encode(
            {"text": text, "language": language, "ref_text": ref_text,
             "x_vector_only_mode": x_vector_only_mode},
            {"ref_audio": (ref_audio.filename or "ref.wav", data,
                           ref_audio.content_type or "application/octet-stream")})
    t0 = time.time()
    placement_ctx = _tts_request_group_context(request, "qwen3-tts")
    if placement_ctx is not None:
        entry = placement_ctx["entry"]
        ports = [int(w["port"]) for w in (entry.get("worker_specs") or [])]
        port = _tts_pick_worker(ports=ports)
        code, resp, _ = _tts_generation(
            lambda: _tts_call("POST", "/api/tts/clone", data=body,
                              content_type=ctype, timeout=1800, port=port),
            gateway_dispatched=_tts_gateway_dispatched(request),
            group=entry, group_token=placement_ctx["token"])
    else:
        port = _tts_pick_worker()
        code, resp, _ = _tts_generation(
            lambda: _tts_call("POST", "/api/tts/clone", data=body,
                              content_type=ctype, timeout=1800, port=port),
            gateway_dispatched=_tts_gateway_dispatched(request))
    elapsed = time.time() - t0
    if code != 200:
        raise HTTPException(code if code >= 400 else 503, _tts_detail(resp))
    try:
        _tts_save_result("clone", text, language, "", ref_text or "", resp, elapsed)
    except Exception:
        logger.warning("TTS 记录写入失败", exc_info=True)
    return _tts_audio_response(resp)


# ==================== 音色库（预设 + 克隆/设计）与整组合成 ====================
TTS_MODEL_INFO = {
    "qwen3-tts": ("Qwen3-TTS 1.7B",
                  "三合一（预设/设计/克隆），BFF 自管生命周期，代理转发"),
    "cosyvoice3": ("CosyVoice3",
                   "Fun-CosyVoice3-0.5B（阿里）：最快、最省显存，支持克隆+文字设计"),
    "indextts2": ("IndexTTS2", "IndexTTS2 1.5B（B站）：情绪/时长控制强，支持克隆"),
    "indextts2-5": ("IndexTTS-2.5",
                    "IndexTTS-2.5 0.8B（B站）：中英日西阿、情绪/语速控制，RTF 约 0.2"),
    "breeze-tts": ("Breeze TTS 2",
                   "Breeze TTS 2 3B：中英，音色设计/克隆/方向（情绪语速），流式低延迟；权重非商用"),
    "fish-s2-pro": ("Fish Audio S2 Pro",
                    "Fish Audio S2 Pro 4.56B：80+ 语言，克隆 + 行内 tag 情绪控制；权重非商用"),
    "gpt-sovits": ("GPT-SoVITS V5",
                   "GPT-SoVITS V5：5 秒零样本克隆，中英日韩粤，语速控制；MIT 许可"),
    "moss": ("MOSS-TTS", "MOSS-TTS-Local 1.7B（OpenMOSS）：长文本稳定，支持克隆"),
    "moss-vg": ("MOSS-VG", "MOSS-VoiceGenerator：按文字描述设计音色"),
    "moss15": ("MOSS-TTS v1.5 BF16", "MOSS-TTS-Local v1.5 4B GGUF bf16（audio.cpp）："
                                      "48kHz、31 语言、[pause] 停顿控制"),
    "moss15-8b": ("MOSS-TTS v1.5 8B", "MOSS-TTS-v1.5 8B GGUF q8_0（audio.cpp）："
                                      "中英克隆，RTF 约 0.4"),
    "voxcpm2": ("VoxCPM2", "VoxCPM2 2B（OpenBMB）：48kHz、30 语言+9 方言，"
                            "音色设计/克隆/风格；Apache-2.0"),
}
TTS_MODEL_LABELS = {k: v[0] for k, v in TTS_MODEL_INFO.items()}
# 各模型现有能力：design=造音色（描述生成新音色），style=情绪/风格指令
TTS_MODEL_CAPS = {
    "qwen3-tts": {"preset": True, "clone": True, "design": True, "style": False},
    "cosyvoice3": {"preset": False, "clone": True, "design": True, "style": True},
    "indextts2": {"preset": False, "clone": True, "design": False, "style": True},
    "indextts2-5": {"preset": False, "clone": True, "design": False, "style": True},
    "breeze-tts": {"preset": False, "clone": True, "design": True, "style": True},
    "fish-s2-pro": {"preset": False, "clone": True, "design": False, "style": True},
    "gpt-sovits": {"preset": False, "clone": True, "design": False, "style": False},
    "moss": {"preset": False, "clone": True, "design": False, "style": False},
    "moss-vg": {"preset": False, "clone": True, "design": True, "style": False},
    "moss15": {"preset": False, "clone": True, "design": False, "style": False},
    "moss15-8b": {"preset": False, "clone": True, "design": False, "style": False},
    "voxcpm2": {"preset": False, "clone": True, "design": True, "style": True, "lora": True},
}
# 可接收 voice_id（克隆/设计音色）的网关模型（qwen3-tts 走本地服务，单独处理）
_GATEWAY_VOICE_MODELS = ("cosyvoice3", "indextts2", "indextts2-5",
                         "breeze-tts", "fish-s2-pro", "gpt-sovits", "moss",
                         "moss-vg", "moss15", "moss15-8b", "voxcpm2",
                         )


def _tts_model_enabled(m):
    """模型是否真正可用：模型 enabled 未关闭且有可启动 worker 池。
    不能用 dict 真值判断——{} 与 {"workers":0,...} 都会误判。"""
    cfg = (_settings.get("tts_models") or {}).get(m) or {}
    if isinstance(cfg.get("enabled"), bool) and not cfg["enabled"]:
        return False
    try:
        if "gpus" in cfg or "cards" in cfg or "instances" in cfg:
            gpus = [int(g) for g in (cfg.get("gpus") or [])]
            workers = int(cfg.get("workers") or 0)
            return bool(gpus) and workers > 0
        inst = 0
        for _k, v in cfg.items():      # 兼容旧格式 {gpu: worker 数}
            try:
                inst += max(0, int(v))
            except (TypeError, ValueError):
                continue
        return inst > 0
    except (TypeError, ValueError):
        return False
_TTS_PRESET_FALLBACK = ["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric",
                        "Ryan", "Aiden", "Ono_Anna", "Sohee"]
_gw_voice_cache = {}          # 本库 voice_id -> 网关侧 voice_id（音色库全模型共享）
_gw_voice_lock = threading.Lock()


def _tts_presets():
    """预设音色：本地 qwen 服务就绪时取 /api/voices，否则用内置列表。"""
    try:
        code, body, _ = _tts_call("GET", "/api/voices", timeout=5,
                                  port=TTS_WORKERS[0]["port"])
        if code == 200:
            names = [s.get("name") for s in (json.loads(body).get("speakers") or [])
                     if s.get("name")]
            if names:
                return names
    except Exception:
        pass
    return list(_TTS_PRESET_FALLBACK)


def _voice_label_of(v):
    return ("设计音色 · " if (v.get("description") or "").strip()
            else "克隆音色 · ") + (v.get("name") or v.get("id") or "")


def _gw_post(path, data, content_type, timeout=1800):
    gw = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
    key = os.environ.get("TTS_GATEWAY_KEY", "")
    tok = _tts_lease_acquire(int(_settings.get("queue_timeout") or 600),
                             observe_wait=True)
    if not tok:
        raise HTTPException(503, "TTS 等待 GPU 租约超时")
    try:
        rq = urllib.request.Request(gw + path, data=data, method="POST",
                                    headers={"Content-Type": content_type,
                                             "X-Api-Key": key})
        try:
            with _AGENT_OPENER.open(rq, timeout=timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
        except Exception:
            logger.warning("TTS 网关不可达", exc_info=True)
            raise HTTPException(503, "TTS 网关不可达")
    finally:
        _tts_lease_put(tok)


def _gw_register_wav(model, key, name, ref_wav_bytes, ref_text=""):
    """把参考音频注册到网关音色库，返回网关 voice_id（按 key 缓存，音色库共享）。"""
    with _gw_voice_lock:
        hit = _gw_voice_cache.get(key)
    if hit:
        return hit
    body, ctype = _multipart_encode(
        {"model": model, "name": name or key or "", "ref_text": ref_text or ""},
        {"file": ("ref.wav", ref_wav_bytes, "audio/wav")})
    code, resp = _gw_post("/api/voices/clone", body, ctype, timeout=180)
    try:
        gid = json.loads(resp).get("id")
    except Exception:
        gid = None
    if code != 200 or not gid:
        raise HTTPException(503, f"网关 {model} 音色注册失败: "
                                 + resp.decode("utf-8", "ignore")[:160])
    with _gw_voice_lock:
        _gw_voice_cache[key] = gid
    return gid


def _gw_register_voice(model, voice, ref_wav_bytes):
    return _gw_register_wav(model, voice.get("id"),
                            voice.get("name") or voice.get("id") or "",
                            ref_wav_bytes, voice.get("ref_text") or "")


# 以能力表为唯一事实来源，避免与 TTS_MODEL_CAPS 漂移（新增设计模型自动生效）
DESIGN_CAPABLE_MODELS = tuple(m for m, c in TTS_MODEL_CAPS.items()
                              if c.get("design"))


def _tts_design_item(model, text, language, description):
    """声音设计：qwen3-tts 走本地服务，其余走网关 instruct。"""
    label = "声音设计"
    if model == "qwen3-tts":
        payload = {"variant": "design", "text": text, "language": language,
                   "speaker": None, "instruct": description}
        port = _tts_pick_worker()
        code, body, _ = _tts_generation(
            lambda: _tts_call("POST", "/api/tts/speak", body=payload,
                              timeout=1800, port=port))
        if code != 200:
            raise HTTPException(code if code >= 400 else 503, _tts_detail(body))
        return body, "design", "", label
    data = json.dumps({"model": model, "text": text, "language": language,
                       "instruct": description}).encode()
    code, resp = _gw_post("/api/speak", data, "application/json", timeout=1800)
    if code != 200:
        raise HTTPException(code if code >= 400 else 503,
                            resp.decode("utf-8", "ignore")[:200])
    return resp, "design", "", label


def _tts_clone_item(model, text, language, ref_bytes, ref_text, x_vector_only):
    """声音克隆：qwen3-tts 走本地服务；其余模型注册到网关音色库后按 voice_id 合成。"""
    label = "声音克隆"
    if model == "qwen3-tts":
        body, ctype = _multipart_encode(
            {"text": text, "language": language, "ref_text": ref_text or "",
             "x_vector_only_mode": "true" if x_vector_only else "false"},
            {"ref_audio": ("ref.wav", ref_bytes, "audio/wav")})
        port = _tts_pick_worker()
        code, resp, _ = _tts_generation(
            lambda: _tts_call("POST", "/api/tts/clone", data=body,
                              content_type=ctype, timeout=1800, port=port))
        if code != 200:
            raise HTTPException(code if code >= 400 else 503, _tts_detail(resp))
        return resp, "clone", "", label
    import hashlib as _hl
    key = "upload:" + _hl.sha256(ref_bytes).hexdigest()[:16]
    gid = _gw_register_wav(model, key, label, ref_bytes, ref_text or "")
    data = json.dumps({"model": model, "text": text, "language": language,
                       "voice_id": gid}).encode()
    code, resp = _gw_post("/api/speak", data, "application/json", timeout=1800)
    if code != 200:
        raise HTTPException(code if code >= 400 else 503,
                            resp.decode("utf-8", "ignore")[:200])
    return resp, "clone", "", label


def _tts_job_item(kind, job, it):
    if kind == "design":
        return _tts_design_item(it["model"], job["text"], job["language"],
                                job["description"])
    if kind == "clone":
        return _tts_clone_item(it["model"], job["text"], job["language"],
                               job["ref_bytes"], job.get("ref_text", ""),
                               job.get("xv", False))
    req = TTSSynthItem(model=it["model"], kind=it["kind"],
                       voice_id=it.get("voice_id"), speaker=it.get("speaker"),
                       name=it.get("voice"))
    return _tts_synth_item(req, job["text"], job["language"])


def _tts_synth_item(it, text, language):
    """按一条 {model,kind,voice_id,speaker} 合成，返回 (wav, variant, speaker, label)。"""
    if it.model == "qwen3-tts":
        if it.kind == "preset":
            speaker = (it.speaker or it.name or "").strip()
            if not speaker:
                raise HTTPException(400, "预设音色缺少 speaker")
            payload = {"variant": "custom", "text": text, "language": language,
                       "speaker": speaker, "instruct": None}
            port = _tts_pick_worker()
            code, body, _ = _tts_generation(
                lambda: _tts_call("POST", "/api/tts/speak", body=payload,
                                  timeout=1800, port=port))
            if code != 200:
                raise HTTPException(code if code >= 400 else 503, _tts_detail(body))
            return body, "custom", speaker, "自定义音色 · " + speaker
        voice = _load_voice(it.voice_id or "")
        if not voice:
            raise HTTPException(400, f"音色不存在: {it.voice_id}")
        with open(voice["ref_audio"], "rb") as f:
            ref = f.read()
        ref_text = voice.get("ref_text") or ""
        body, ctype = _multipart_encode(
            {"text": text, "language": language, "ref_text": ref_text,
             "x_vector_only_mode": "false" if ref_text else "true"},
            {"ref_audio": ("ref.wav", ref, "audio/wav")})
        port = _tts_pick_worker()
        code, resp, _ = _tts_generation(
            lambda: _tts_call("POST", "/api/tts/clone", data=body,
                              content_type=ctype, timeout=1800, port=port))
        if code != 200:
            raise HTTPException(code if code >= 400 else 503, _tts_detail(resp))
        return resp, "clone", voice.get("name") or voice["id"], _voice_label_of(voice)

    if it.model in _GATEWAY_VOICE_MODELS:
        voice = _load_voice(it.voice_id or "")
        if not voice:
            raise HTTPException(400, f"音色不存在: {it.voice_id}")
        with open(voice["ref_audio"], "rb") as f:
            ref = f.read()
        gid = _gw_register_voice(it.model, voice, ref)
        payload = json.dumps({"model": it.model, "text": text,
                              "language": language, "voice_id": gid}).encode()
        code, resp = _gw_post("/api/speak", payload, "application/json", timeout=1800)
        if code != 200:
            raise HTTPException(code if code >= 400 else 503,
                                resp.decode("utf-8", "ignore")[:200])
        return resp, "clone", voice.get("name") or voice["id"], _voice_label_of(voice)

    raise HTTPException(400, f"模型 {it.model} 暂不支持按音色合成")


class TTSSynthItem(BaseModel):
    model: str = "qwen3-tts"
    kind: str = "preset"        # preset | clone | design
    voice_id: Optional[str] = None
    speaker: Optional[str] = None
    name: Optional[str] = None


class TTSSynthReq(BaseModel):
    text: str = ""
    language: str = "Auto"
    items: List[TTSSynthItem] = []
    apikey: Optional[str] = None


@app.get("/api/tts/voice_library")
def api_tts_voice_library(request: Request, apikey: Optional[str] = None):
    """全部音色 + 每个音色支持（可勾选）的模型。"""
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    # 只对外提供管理员在设置里启用的模型（tts_models 非空即启用），
    # 不在 UI 上宣传未配置的模型（可用性由管理员配置决定）
    enabled = [m for m in TTS_MODEL_INFO if _tts_model_enabled(m)]
    caps = {m: TTS_MODEL_CAPS.get(m, {}) for m in enabled}
    preset_models = [m for m in enabled if caps[m].get("preset")]
    clone_models = [m for m in enabled if caps[m].get("clone")]
    preset_names = _tts_presets() if preset_models else []
    voices = []
    for name in preset_names:
        voices.append({"key": "preset:" + name, "kind": "preset", "name": name,
                       "label": "自定义音色 · " + name,
                       "models": preset_models})
    for v in _list_voices():
        kind = "design" if (v.get("description") or "").strip() else "clone"
        voices.append({"key": "voice:" + v["id"], "kind": kind, "name": v.get("name") or v["id"],
                       "voice_id": v["id"], "label": _voice_label_of(v),
                       "models": clone_models,
                       "duration": v.get("duration"), "created": v.get("created")})
    models_out = []
    for m in enabled:
        c = caps[m]
        models_out.append({
            "id": m, "label": TTS_MODEL_INFO[m][0], "desc": TTS_MODEL_INFO[m][1],
            "capabilities": {
                "preset": preset_names if c.get("preset") else [],
                "clone": bool(c.get("clone")),
                "design": bool(c.get("design")),
                "style": bool(c.get("style")),
                "lora": bool(c.get("lora")),
            },
        })
    return {"models": models_out, "voices": voices}


@app.post("/api/tts/synth_group")
def api_tts_synth_group(req: TTSSynthReq, request: Request):
    """按「音色 × 模型」多选整组合成，结果同一 grp 落语音库。"""
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    _tts_reject_unhandled_placement(request)
    _tts_reject_unhandled_group_context(request)
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(400, "text 不能为空")
    if len(text) > 2000:
        raise HTTPException(400, "text 不能超过 2000 字")
    items = req.items or []
    if not items:
        raise HTTPException(400, "请至少选择一个音色")
    if len(items) > 32:
        raise HTTPException(400, "一次最多 32 个音色组合")
    for it in items:
        if not _tts_model_enabled(it.model):
            raise HTTPException(400, f"模型 {it.model} 未启用")
    grp = uuid.uuid4().hex[:6]
    out = []
    for it in items:
        t0 = time.time()
        label = it.name or it.voice_id or it.speaker or ""
        try:
            wav, variant, speaker, label = _tts_synth_item(it, text, req.language)
            elapsed = time.time() - t0
            jid, name = _tts_save_result(
                variant, text, req.language, speaker, "", wav, elapsed,
                model=it.model, grp=grp, voice=label)
            out.append({"id": jid, "model": it.model,
                        "model_label": TTS_MODEL_LABELS.get(it.model, it.model),
                        "voice": label, "file": name,
                        "duration": _wav_duration_bytes(wav),
                        "elapsed": round(elapsed, 1), "size": len(wav)})
        except HTTPException as e:
            out.append({"model": it.model, "voice": label, "error": str(e.detail)})
        except Exception as e:
            out.append({"model": it.model, "voice": label, "error": str(e)[:200]})
    return {"grp": grp, "items": out}


_tts_synth_jobs = {}
_tts_synth_jobs_lock = threading.Lock()
_tts_synth_run_lock = threading.Lock()   # 同一时间只跑一批，避免并发抢显存


def _tts_prune_jobs():
    """只清理已结束（done）的旧任务；排队/运行中的任务永不按数量淘汰。
    排队/运行中超过 6 小时仍无结果（异常僵死）才强制丢弃，避免永久占用配额。"""
    now = time.time()
    active = {jid: j for jid, j in _tts_synth_jobs.items()
              if j["status"] in ("queued", "running")
              and now - j["created"] <= 6 * 3600}
    done = [(jid, j) for jid, j in _tts_synth_jobs.items()
            if j["status"] not in ("queued", "running")
            and now - j["created"] <= 3600]
    if len(done) > 100:
        done = sorted(done, key=lambda kv: kv[1]["created"])[-100:]
    new = dict(active)
    new.update(dict(done))
    _tts_synth_jobs.clear()
    _tts_synth_jobs.update(new)


def _tts_caller(request, apikey=None):
    """返回**已校验**的调用者身份（u:<用户> 或 k:<Key 哈希>），无效返回 None。

    只信任真正通过校验的凭据：显式传了 apikey 就必须有效（不能退回用 Bearer/
    会话冒充）；没传才看网页会话，再看 Bearer。避免用没校验过的字符串当归属
    绕过按用户限流或任务归属。
    """
    key = (apikey or "").strip()
    if key:
        ok, info = _key_valid(key)
        if not ok or not info or info.get("name") == "anonymous":
            return None
        return "k:" + _hash_key(key)[:16]
    sess = getattr(request, "session", None) or {}
    user = sess.get("user") or {}
    if user:
        return "u:" + str(user.get("username") or user.get("id") or "?")
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        raw = auth[7:].strip()
        ok, info = _key_valid(raw)
        if ok and info and info.get("name") != "anonymous":
            return "k:" + _hash_key(raw)[:16]
    return None


def _tts_synth_worker(job_id):
    with _tts_synth_run_lock:
        with _tts_synth_jobs_lock:
            job = _tts_synth_jobs.get(job_id)
            if job:
                job["status"] = "running"
        if not job:
            return
        kind = job.get("kind", "compare")
        text, language = job["text"], job["language"]
        try:
            for it in job["items"]:
                with _tts_synth_jobs_lock:
                    it["status"] = "running"
                t0 = time.time()
                try:
                    wav, variant, speaker, label = _tts_job_item(kind, job, it)
                    elapsed = time.time() - t0
                    jid, name = _tts_save_result(
                        variant, text, language, speaker, "", wav, elapsed,
                        model=it["model"], grp=job["grp"], voice=label)
                    with _tts_synth_jobs_lock:
                        it.update({"status": "ok", "id": jid, "file": name,
                                   "voice": label,
                                   "duration": _wav_duration_bytes(wav),
                                   "elapsed": round(elapsed, 1), "size": len(wav)})
                except HTTPException as e:
                    with _tts_synth_jobs_lock:
                        it.update({"status": "error", "error": str(e.detail)[:300],
                                   "elapsed": round(time.time() - t0, 1)})
                except Exception:
                    logger.warning("语音合成失败", exc_info=True)
                    with _tts_synth_jobs_lock:
                        it.update({"status": "error", "error": "合成失败",
                                   "elapsed": round(time.time() - t0, 1)})
        finally:
            job.pop("ref_bytes", None)      # 克隆上传的参考音频不长期驻留
            with _tts_synth_jobs_lock:
                job["status"] = "done"


def _tts_job_submit(job, owner):
    """统一入队：配额检查（每人 2 个、全局 4 个）后启动后台线程。"""
    with _tts_synth_jobs_lock:
        _tts_prune_jobs()
        outstanding = [j for j in _tts_synth_jobs.values()
                       if j["status"] in ("queued", "running")]
        mine = sum(1 for j in outstanding if j.get("owner") == owner)
        if mine >= 2:
            raise HTTPException(429, "你已有语音合成任务在排队，请稍后再试")
        if len(outstanding) >= 4:
            raise HTTPException(429, "语音合成任务已满，请稍后再试")
        job.setdefault("created_mono", time.monotonic())
        _tts_synth_jobs[job["id"]] = job
    threading.Thread(target=_tts_synth_worker, args=(job["id"],), daemon=True).start()
    return {"job_id": job["id"], "grp": job["grp"]}


@app.post("/api/tts/synth_job")
def api_tts_synth_job(req: TTSSynthReq, request: Request):
    """异步整组合成：立即返回 job_id，前端轮询逐条出结果。"""
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    _tts_reject_unhandled_placement(request)
    _tts_reject_unhandled_group_context(request)
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(400, "text 不能为空")
    if len(text) > 2000:
        raise HTTPException(400, "text 不能超过 2000 字")
    items = req.items or []
    if not items:
        raise HTTPException(400, "请至少选择一个音色")
    if len(items) > 32:
        raise HTTPException(400, "一次最多 32 个音色组合")
    for it in items:
        if not _tts_model_enabled(it.model):
            raise HTTPException(400, f"模型 {it.model} 未启用")
    grp = uuid.uuid4().hex[:6]
    job_id = uuid.uuid4().hex[:12]
    out = []
    for it in items:
        if it.kind == "preset":
            label = "自定义音色 · " + (it.speaker or it.name or "").strip()
        else:
            v = _load_voice(it.voice_id or "")
            label = _voice_label_of(v) if v else (it.name or it.voice_id or "")
        out.append({"model": it.model,
                    "model_label": TTS_MODEL_LABELS.get(it.model, it.model),
                    "kind": it.kind, "voice_id": it.voice_id,
                    "speaker": it.speaker, "voice": label,
                    "status": "queued", "id": None, "file": None,
                    "duration": 0, "elapsed": 0, "size": 0, "error": None})
    owner = _tts_caller(request, req.apikey)
    if not owner:
        raise HTTPException(401, "API Key 无效（不要同时混用无效 apikey 与 Bearer）")
    job = {"id": job_id, "status": "queued", "created": time.time(),
           "owner": owner, "kind": "compare",
           "grp": grp, "text": text, "language": req.language,
           "items": out}
    return _tts_job_submit(job, owner)


class TTSDesignJobReq(BaseModel):
    text: str = ""
    language: str = "Auto"
    description: str = ""
    models: List[str] = []
    apikey: Optional[str] = None


@app.post("/api/tts/design_job")
def api_tts_design_job(req: TTSDesignJobReq, request: Request):
    """声音设计（多模型）：描述 + 文本，逐模型合成一条。"""
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    _tts_reject_unhandled_placement(request)
    _tts_reject_unhandled_group_context(request)
    text = (req.text or "").strip()
    description = (req.description or "").strip()
    if not text:
        raise HTTPException(400, "text 不能为空")
    if len(text) > 2000:
        raise HTTPException(400, "text 不能超过 2000 字")
    if not description:
        raise HTTPException(400, "声音描述不能为空")
    if len(description) > 1000:
        raise HTTPException(400, "声音描述不能超过 1000 字")
    models = list(dict.fromkeys(m for m in (req.models or []) if m))
    if not models:
        raise HTTPException(400, "请至少选择一个模型")
    for m in models:
        if m not in DESIGN_CAPABLE_MODELS:
            raise HTTPException(400, f"模型 {m} 不支持声音设计")
        if not _tts_model_enabled(m):
            raise HTTPException(400, f"模型 {m} 未启用")
    owner = _tts_caller(request, req.apikey)
    if not owner:
        raise HTTPException(401, "API Key 无效")
    out = [{"model": m, "model_label": TTS_MODEL_LABELS.get(m, m),
            "kind": "design", "voice_id": None, "speaker": None,
            "voice": "声音设计", "status": "queued", "id": None, "file": None,
            "duration": 0, "elapsed": 0, "size": 0, "error": None} for m in models]
    job = {"id": uuid.uuid4().hex[:12], "status": "queued", "created": time.time(),
           "owner": owner, "kind": "design", "grp": uuid.uuid4().hex[:6],
           "text": text, "language": req.language, "description": description,
           "items": out}
    return _tts_job_submit(job, owner)


@app.post("/api/tts/clone_job")
async def api_tts_clone_job(request: Request, text: str = Form(""),
                            language: str = Form("Auto"),
                            ref_text: str = Form(""),
                            x_vector_only_mode: str = Form("false"),
                            models: str = Form("[]"), apikey: str = Form(""),
                            ref_audio: UploadFile = File(...)):
    """声音克隆（多模型）：上传参考音频，逐模型克隆合成一条。"""
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    _tts_reject_unhandled_placement(request)
    _tts_reject_unhandled_group_context(request)
    text = (text or "").strip()
    if not text:
        raise HTTPException(400, "text 不能为空")
    if len(text) > 2000:
        raise HTTPException(400, "text 不能超过 2000 字")
    if not (language or "").strip():
        raise HTTPException(400, "language 不能为空")
    xv = (x_vector_only_mode or "").lower() in ("1", "true", "yes", "on")
    if not xv and not (ref_text or "").strip():
        raise HTTPException(400, "克隆需要 ref_text，或启用 x_vector_only_mode")
    if len(ref_text or "") > 2000:
        raise HTTPException(400, "ref_text 不能超过 2000 字")
    try:
        mlist = json.loads(models)
    except Exception:
        mlist = [x.strip() for x in (models or "").split(",") if x.strip()]
    if not isinstance(mlist, list):
        raise HTTPException(400, "models 必须是字符串数组")
    mlist = list(dict.fromkeys(str(m) for m in mlist if m))
    if not mlist:
        raise HTTPException(400, "请至少选择一个模型")
    for m in mlist:
        if not _tts_model_enabled(m):
            raise HTTPException(400, f"模型 {m} 未启用")
    data = ref_audio.file.read(TTS_MAX_UPLOAD + 1)
    if len(data) > TTS_MAX_UPLOAD:
        raise HTTPException(400, f"参考音频超过 {TTS_MAX_UPLOAD // (1024 * 1024)}MB")
    suffix = os.path.splitext(ref_audio.filename or "ref.wav")[1].lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
        suffix = ".wav"
    fd, tmp = tempfile.mkstemp(prefix="imagehub-clonejob-", suffix=suffix)
    converted = tmp + ".wav"
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        _convert_ref_to_wav(tmp, converted)
        with open(converted, "rb") as f:
            ref_bytes = f.read()
    finally:
        for p in (tmp, converted):
            try:
                os.remove(p)
            except OSError:
                pass
    owner = _tts_caller(request, apikey)
    if not owner:
        raise HTTPException(401, "API Key 无效")
    out = [{"model": m, "model_label": TTS_MODEL_LABELS.get(m, m),
            "kind": "clone", "voice_id": None, "speaker": None,
            "voice": "声音克隆", "status": "queued", "id": None, "file": None,
            "duration": 0, "elapsed": 0, "size": 0, "error": None} for m in mlist]
    job = {"id": uuid.uuid4().hex[:12], "status": "queued", "created": time.time(),
           "owner": owner, "kind": "clone", "grp": uuid.uuid4().hex[:6],
           "text": text, "language": language, "ref_bytes": ref_bytes,
           "ref_text": ref_text or "", "xv": xv, "items": out}
    return _tts_job_submit(job, owner)


@app.get("/api/tts/synth_job/{job_id}")
def api_tts_synth_job_get(job_id: str, request: Request,
                          apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    caller = _tts_caller(request, apikey)
    if not caller:
        raise HTTPException(401, "API Key 无效")
    with _tts_synth_jobs_lock:
        job = _tts_synth_jobs.get(job_id)
        if job and job.get("owner") != caller:
            job = None                      # 归属不符按不存在处理，不泄露他人任务
        if job:
            pub = {k: v for k, v in job.items() if k != "ref_bytes"}   # 二进制不外传
            view = json.loads(json.dumps(pub, ensure_ascii=False))
        else:
            view = None
    if not view:
        raise HTTPException(404, "任务不存在或已过期")
    view["done"] = sum(1 for x in view["items"]
                       if x["status"] in ("ok", "error"))
    return view


@app.get("/api/tts/groups")
def api_tts_groups(request: Request, limit: int = 50,
                   apikey: Optional[str] = None):
    """语音库批次列表（最近 limit 个组）。"""
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    limit = max(1, min(int(limit), 200))
    conn = db(readonly=True)
    try:
        rows = conn.execute(
            "SELECT grp, COUNT(*), MIN(created), GROUP_CONCAT(DISTINCT model), "
            "GROUP_CONCAT(DISTINCT voice) FROM tts_audio WHERE grp IS NOT NULL "
            "AND grp<>'' GROUP BY grp ORDER BY MIN(created) DESC LIMIT ?",
            (limit,)).fetchall()
    finally:
        conn.close()
    return {"groups": [{"grp": r[0], "count": r[1], "created": r[2],
                        "models": r[3] or "", "voices": r[4] or ""} for r in rows]}


@app.post("/v1/audio/speech")
def v1_audio_speech(req: TTSSpeechReq, request: Request):
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要 API Key（网页登录状态可直接调用）")
    with _tts_pre_adopt_errors(request):
        if req.response_format not in ("wav",):
            raise HTTPException(400, "只支持 response_format=wav")
        if not (req.input or "").strip():
            raise HTTPException(400, "input 不能为空")
        if len(req.input) > 2000:
            raise HTTPException(400, "input 不能超过 2000 字")
    placement_ctx = _tts_request_group_context(request, "qwen3-tts")
    if placement_ctx is not None:
        # placement 请求直接走 BFF 组内生成（真实绑定组卡/组 worker），
        # 不经网关 qwen 代理，避免二次 acquire(default) 或选错端口。
        entry = placement_ctx["entry"]
        ports = [int(w["port"]) for w in (entry.get("worker_specs") or [])]
        port = _tts_pick_worker(ports=ports)
        speaker = (req.voice or "Vivian").strip() or "Vivian"
        language = (req.language or "Auto").strip() or "Auto"
        payload = {"variant": "custom", "text": req.input,
                   "language": language, "speaker": speaker,
                   "instruct": None, "store": bool(_api_store("voice"))}
        t0 = time.time()
        code, audio, _ = _tts_generation(
            lambda: _tts_call("POST", "/api/tts/speak", body=payload,
                              timeout=1800, port=port),
            gateway_dispatched=_tts_gateway_dispatched(request),
            group=entry, group_token=placement_ctx["token"])
        if code != 200:
            raise HTTPException(code if code >= 400 else 503,
                                _tts_detail(audio))
        if _api_store("voice"):
            try:
                _tts_save_result("custom", req.input, language, speaker, "",
                                 audio, time.time() - t0, model="qwen3-tts")
            except Exception:
                logger.warning("TTS 记录写入失败", exc_info=True)
        return _tts_audio_response(audio)
    # 非 placement 兼容路径：统一经 TTS 网关（5576）调度。
    gw = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
    key = os.environ.get("TTS_GATEWAY_KEY", "")
    body = json.dumps({"model": "qwen3-tts", "text": req.input,
                       "language": req.language, "speaker": req.voice}).encode()
    hdrs = {"Content-Type": "application/json", "X-Api-Key": key}
    if not _api_store("voice"):
        hdrs["X-Store-Library"] = "0"
    rq = urllib.request.Request(
        f"{gw}/api/speak", data=body, method="POST", headers=hdrs)
    try:
        with urllib.request.urlopen(rq, timeout=1800) as r:
            audio = r.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")[:300]
        raise HTTPException(e.code if e.code >= 400 else 503, detail)
    except Exception:
        logger.warning("TTS 网关不可达", exc_info=True)
        raise HTTPException(503, "TTS 网关不可达")
    return _tts_audio_response(audio)


@app.get("/api/asr/models")
def api_asr_models(request: Request):
    """ASR 网关模型与 worker 状态（设置页 / 前端选择用）。"""
    _asr_reject_unhandled_placement(request)
    try:
        rq = urllib.request.Request(ASR_GATEWAY_URL + "/api/models")
        with urllib.request.urlopen(rq, timeout=10) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise HTTPException(e.code, e.read().decode("utf-8", "ignore")[:200])
    except Exception:
        raise HTTPException(503, "ASR 网关不可达")
    return data


def _do_preload_asr(model):
    model = (model or "").strip()
    if model not in ASR_CFG_MODELS:
        raise HTTPException(400, "未知 ASR 模型")
    with _asr_resource_session():
        body = json.dumps({"model": model}).encode()
        rq = urllib.request.Request(ASR_GATEWAY_URL + "/api/load", data=body,
                                    method="POST",
                                    headers={"Content-Type":
                                             "application/json",
                                             "X-Api-Key": ASR_GATEWAY_KEY})
        try:
            with urllib.request.urlopen(rq, timeout=1800) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise HTTPException(e.code if e.code >= 400 else 503,
                                e.read().decode("utf-8", "ignore")[:300])
        except Exception:
            raise HTTPException(503, "ASR 网关不可达")


@app.post("/api/asr/preload")
def api_asr_preload(req: dict, request: Request):
    _require_admin(request)
    _asr_reject_unhandled_placement(request)
    return _do_preload_asr((req or {}).get("model"))


@app.post("/api/internal/preload")
def api_internal_preload(req: dict, request: Request):
    """内部接口：中心经 Agent 请求节点预热指定域的模型。

    节点角色要求 X-Node-Token；单机/中心要求管理员。与 UI 的
    「预热」按钮共用同一套实现，避免中心重复维护调度逻辑。
    """
    _internal_node_auth(request)
    dom = str((req or {}).get("domain") or "").strip().upper()
    model = str((req or {}).get("model") or "").strip()
    if dom in ("IMG", "VID"):
        return _do_preload_model(model)
    if dom == "TTS":
        return _do_preload_tts(model)
    if dom == "ASR":
        return _do_preload_asr(model)
    raise HTTPException(400, "domain 必须是 IMG/VID/TTS/ASR")


def _asr_transcribe_blocking(model, language, prompt, response_format,
                             filename, data, content_type):
    """同步线程内占用 ASR 资源窗口并调用网关。

    资源窗口包含等待图像空闲、排队拿票、停图像后端和长时间轮询；放在 async
    端点里会阻塞整个 BFF 事件循环，令并发请求端到端串行化。
    """
    with _asr_resource_session():
        body, ctype = _multipart_encode(
            {"model": model, "language": language or "auto",
             "prompt": prompt or "", "response_format": response_format},
            {"file": (filename, data, content_type)})
        rq = urllib.request.Request(
            ASR_GATEWAY_URL + "/v1/audio/transcriptions", data=body,
            method="POST", headers={"Content-Type": ctype,
                                    "X-Api-Key": ASR_GATEWAY_KEY})
        try:
            with urllib.request.urlopen(rq, timeout=1800) as r:
                return (r.read(),
                        r.headers.get_content_type() or "application/json")
        except urllib.error.HTTPError as e:
            raise HTTPException(e.code if e.code >= 400 else 503,
                                e.read().decode("utf-8", "ignore")[:300])
        except Exception:
            logger.warning("ASR 网关不可达", exc_info=True)
            raise HTTPException(503, "ASR 网关不可达")


async def _asr_adopt_for_request(request, model):
    """在线程中执行 adopt；协程取消时等待后台完成并释放已安装引用。"""
    task = asyncio.ensure_future(
        run_in_threadpool(_asr_adopt_placement, request, model))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        def _cleanup(fut):
            try:
                res = fut.result()
            except Exception:
                return
            if isinstance(res, dict) and res.get("lease_id"):
                try:
                    _asr_group_release_ref(res.get("lease_id"))
                except Exception:
                    logger.warning("ASR adopt 取消清理失败", exc_info=True)
        task.add_done_callback(_cleanup)
        raise


@app.post("/v1/audio/transcriptions")
async def v1_audio_transcriptions(
        request: Request,
        file: UploadFile = File(...),
        model: str = Form("qwen3-asr-1.7b"),
        language: str = Form("auto"),
        prompt: str = Form(""),
        response_format: str = Form("json"),
        apikey: str = Form("")):
    """OpenAI 兼容语音转文字；实际由 ASR 网关（5577）调度。"""
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要 API Key（网页登录状态可直接调用）")
    with _asr_pre_adopt_errors(request):
        if model not in ASR_CFG_MODELS:
            raise HTTPException(400, f"model 必须是 {list(ASR_CFG_MODELS)}")
        if response_format not in ("json", "text"):
            raise HTTPException(400, "response_format 仅支持 json / text")
        data = await file.read(200 * 1024 * 1024 + 1)
        if len(data) > 200 * 1024 * 1024:
            raise HTTPException(400, "音频文件超过 200MB")
    if (not _tts_header_str(request, _TTS_PLACE_HEADER)
            and _node_legacy_placement_blocked("ASR")):
        raise HTTPException(
            503, "ASR 已启用中心放置，拒绝无 placement 的旧直连请求")
    placement_ctx = None
    if _tts_header_str(request, _TTS_PLACE_HEADER):
        placement_ctx = await _asr_adopt_for_request(request, model)
    try:
        out, mt = await run_in_threadpool(
            _asr_transcribe_blocking, model, language, prompt,
            response_format, file.filename or "audio.wav", data,
            file.content_type or "audio/wav")
        if _api_store("asr"):
            try:
                text = ""
                meta = {}
                if mt == "application/json":
                    meta = json.loads(out.decode("utf-8"))
                    text = str(meta.get("text") or "")
                else:
                    text = out.decode("utf-8", "ignore")
                conn = db()
                try:
                    origin_sid = _asr_origin_server_id(placement_ctx)
                    conn.execute(
                        "INSERT INTO asr_results(id,created,model,language,text,chars,"
                        "duration,elapsed,rtf,owner,server_id) "
                        "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                        (uuid.uuid4().hex, time.time(), model,
                         language or "auto", text, len(text),
                         meta.get("duration"), meta.get("elapsed"),
                         meta.get("rtf"), _request_identity(request, apikey),
                         origin_sid))
                    conn.commit()
                finally:
                    conn.close()
            except Exception:
                logger.warning("ASR 结果入库失败", exc_info=True)
        return Response(content=out, media_type=mt)
    finally:
        if placement_ctx is not None:
            _asr_group_release_ref(placement_ctx["lease_id"])


def _node_local_server_id():
    """本节点 server_id（由中心配置下发/缓存得知）；未知返回空串。"""
    cfg = globals().get("_CLUSTER_CFG")
    sid = str((cfg or {}).get("server_id") or "").strip()
    if sid and _SERVER_ID_RE.fullmatch(sid):
        return sid
    return ""


def _asr_local_server_id():
    if APP_ROLE != "node":
        return "local"
    return _node_local_server_id()


def _asr_origin_server_id(placement_ctx=None):
    if isinstance(placement_ctx, dict):
        sid = str(placement_ctx.get("server_id") or "").strip()
        if sid and _SERVER_ID_RE.fullmatch(sid):
            return sid
    return _asr_local_server_id()


def _asr_history_actor(request, apikey=None):
    """ASR 历史调用方身份 (owner, is_admin)：权限按 owner 判定，凭据一致。

    显式 apikey（body/query）若给出必须有效且不回退 session/Bearer；
    无显式 apikey 时按 Bearer Key 或网页会话身份；匿名/无效一律 401。
    """
    admin_token = _admin_token_ok(request)
    explicit = str(apikey or "").strip()
    if explicit:
        ok, info = _key_valid(explicit)
        if not ok or not info or info.get("name") == "anonymous":
            raise HTTPException(401, "API Key 无效")
        admin = bool(info.get("is_admin") or info.get("role") == "admin"
                     or admin_token)
        return "key:" + _hash_key(explicit), admin
    if request is not None:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            raw = auth[7:].strip()
            ok, info = _key_valid(raw)
            if not ok or not info or info.get("name") == "anonymous":
                raise HTTPException(401, "API Key 无效")
            admin = bool(info.get("is_admin") or info.get("role") == "admin"
                         or admin_token)
            return "key:" + _hash_key(raw), admin
        u = _request_user(request)
        if u:
            uid = str(u.get("id") or u.get("username") or "")
            if uid and uid != "anonymous":
                return "user:" + uid, bool(u.get("is_admin")) or admin_token
    raise HTTPException(401, "需要登录或 API Key")


def _asr_history_scope_where(owner, admin, server_scope=None,
                             base_where=None, base_params=None):
    where = list(base_where or [])
    params = list(base_params or [])
    if not admin:
        where.append("owner=?")
        params.append(owner)
    # 节点角色永不省略 server 谓词（列表/删除/清空一致定位本节点及其
    # 无来源旧行；中心角色聚合读取共享元数据时按 owner 过滤全局）。
    if server_scope is None and APP_ROLE == "node":
        server_scope = _asr_local_server_id()
    if server_scope is not None:
        if server_scope:
            where.append(
                "(server_id=? OR server_id IS NULL OR server_id='')")
            params.append(server_scope)
        else:
            # 节点 server_id 未知：只允许处理无来源旧记录，禁止跨节点盲删
            where.append("(server_id IS NULL OR server_id='')")
    sql = (" WHERE " + " AND ".join(where)) if where else ""
    return sql, tuple(params)


@app.get("/api/asr/history")
def api_asr_history(request: Request, limit: int = 20, offset: int = 0,
                    server_id: Optional[str] = None):
    ident, admin = _asr_history_actor(request, None)
    _asr_reject_unhandled_placement(request)
    limit = max(1, min(int(limit), 100))
    offset = max(0, int(offset))
    base_where, base_params = [], []
    if server_id is not None:
        try:
            sid = cluster_objects.validate_server_id(server_id)
        except cluster_objects.ObjectValidationError as exc:
            raise HTTPException(400, str(exc))
        base_where.append("server_id=?")
        base_params.append(sid)
    where, params = _asr_history_scope_where(
        ident, admin, base_where=base_where, base_params=base_params)
    conn = db(readonly=True)
    try:
        total = conn.execute("SELECT COUNT(*) FROM asr_results" + where,
                             params).fetchone()[0]
        rows = conn.execute(
            "SELECT id,created,model,language,text,chars,duration,elapsed,rtf,"
            "server_id FROM asr_results" + where +
            " ORDER BY created DESC, id DESC LIMIT ? OFFSET ?",
            (*params, limit, offset)).fetchall()
    finally:
        conn.close()
    keys = ["id", "created", "model", "language", "text", "chars",
            "duration", "elapsed", "rtf", "server_id"]
    resp = JSONResponse({
        "rows": [dict(zip(keys, r)) for r in rows],
        "total": total, "limit": limit, "offset": offset})
    resp.headers["Cache-Control"] = "private, no-store"
    return resp


class ASRHistoryReq(BaseModel):
    ids: List[str] = []
    apikey: Optional[str] = None


@app.post("/api/asr/history/batch-delete")
def api_asr_history_batch_delete(req: ASRHistoryReq, request: Request):
    ident, admin = _asr_history_actor(request, req.apikey)
    _asr_reject_unhandled_placement(request)
    ids = list(dict.fromkeys(req.ids or []))[:200]
    if not ids:
        return {"ok": True, "deleted": 0}
    local_sid = _asr_local_server_id()
    q = ",".join("?" * len(ids))
    where, params = _asr_history_scope_where(
        ident, admin, local_sid, [f"id IN ({q})"], list(ids))
    conn = db()
    try:
        cur = conn.execute("DELETE FROM asr_results" + where, params)
        conn.commit()
        n = cur.rowcount
    finally:
        conn.close()
    return {"ok": True, "deleted": n}


@app.post("/api/asr/history/clear")
def api_asr_history_clear(request: Request):
    _require_admin(request)
    _asr_reject_unhandled_placement(request)
    local_sid = _asr_local_server_id()
    conn = db()
    try:
        if local_sid:
            cur = conn.execute(
                "DELETE FROM asr_results WHERE server_id=? "
                "OR server_id IS NULL OR server_id=''", (local_sid,))
        else:
            cur = conn.execute(
                "DELETE FROM asr_results WHERE server_id IS NULL "
                "OR server_id=''")
        conn.commit()
        n = cur.rowcount
    finally:
        conn.close()
    return {"ok": True, "deleted": n}


@app.get("/api/tts/history")
def api_tts_history(request: Request, limit: int = 10, offset: int = 0,
                    grp: Optional[str] = None, model: Optional[str] = None,
                    apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    limit = max(1, min(int(limit), 50))
    offset = max(0, int(offset))
    where, params = [], []
    if grp:
        where.append("grp=?")
        params.append(grp)
    if model:
        where.append("model=?")
        params.append(model)
    wsql = (" WHERE " + " AND ".join(where)) if where else ""
    conn = db(readonly=True)
    try:
        total = conn.execute("SELECT COUNT(*) FROM tts_audio" + wsql,
                             params).fetchone()[0]
        rows = conn.execute(
            "SELECT id,created,variant,text,language,speaker,instruct,file,"
            "duration,elapsed,size,model,grp,voice FROM tts_audio" + wsql +
            " ORDER BY created DESC LIMIT ? OFFSET ?",
            (*params, limit, offset)).fetchall()
    finally:
        conn.close()
    keys = ["id", "created", "variant", "text", "language", "speaker", "instruct",
            "file", "duration", "elapsed", "size", "model", "grp", "voice"]
    return {"rows": [dict(zip(keys, r)) for r in rows], "total": total,
            "limit": limit, "offset": offset}


@app.get("/api/tts/audio/{filename}")
def api_tts_audio(filename: str, request: Request,
                  apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    path = _tts_history_audio(filename)
    if not path:
        raise HTTPException(404, "音频不存在")
    return FileResponse(path, media_type="audio/wav")


@app.delete("/api/tts/history/{jid}")
def api_tts_history_delete(jid: str, request: Request,
                           apikey: Optional[str] = None):
    if not _tts_authed(apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    conn = db()
    try:
        row = conn.execute("SELECT file FROM tts_audio WHERE id=?", (jid,)).fetchone()
        if not row:
            raise HTTPException(404, "记录不存在")
        conn.execute("DELETE FROM tts_audio WHERE id=?", (jid,))
        conn.commit()
    finally:
        conn.close()
    path = _tts_history_audio(row[0])
    if path:
        try:
            os.remove(path)
        except OSError:
            pass
    return {"ok": True}


class TTSDeleteReq(BaseModel):
    ids: List[str] = []
    apikey: Optional[str] = None


@app.post("/api/tts/history/batch-delete")
def api_tts_history_batch_delete(req: TTSDeleteReq, request: Request):
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    ids = list(dict.fromkeys(req.ids or []))[:200]
    if not ids:
        return {"ok": True, "deleted": 0}
    conn = db()
    try:
        q = ",".join("?" * len(ids))
        rows = conn.execute(f"SELECT file FROM tts_audio WHERE id IN ({q})",
                            ids).fetchall()
        conn.execute(f"DELETE FROM tts_audio WHERE id IN ({q})", ids)
        conn.commit()
    finally:
        conn.close()
    for row in rows:
        path = _tts_history_audio(row[0])
        if path:
            try:
                os.remove(path)
            except OSError:
                pass
    return {"ok": True, "deleted": len(rows)}

@app.post("/api/tts/history/clear")
def api_tts_history_clear(request: Request):
    _require_admin(request)
    conn = db()
    try:
        rows = conn.execute("SELECT file FROM tts_audio").fetchall()
        conn.execute("DELETE FROM tts_audio")
        conn.commit()
    finally:
        conn.close()
    for row in rows:
        path = _tts_history_audio(row[0])
        if path:
            try:
                os.remove(path)
            except OSError:
                pass
    return {"ok": True, "deleted": len(rows)}


@app.post("/api/tts/history/batch-download")
def api_tts_history_batch_download(req: TTSDeleteReq, request: Request):
    """把选中的语音打包成 zip；单条请直接用 /api/tts/audio/{file}。"""
    if not _tts_authed(req.apikey, request):
        raise HTTPException(401, "需要登录或 API Key")
    ids = list(dict.fromkeys(req.ids or []))[:200]
    if not ids:
        raise HTTPException(400, "请选择要下载的记录")
    conn = db(readonly=True)
    try:
        q = ",".join("?" * len(ids))
        rows = conn.execute(
            f"SELECT id,created,variant,file FROM tts_audio WHERE id IN ({q})",
            ids).fetchall()
    finally:
        conn.close()
    buf = io.BytesIO()
    count = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for jid, created, variant, name in rows:
            path = _tts_history_audio(name)
            if not path:
                continue
            ts = time.strftime("%Y%m%d-%H%M%S", time.localtime(created or 0))
            arc = f"{ts}_{variant or 'tts'}_{jid[:8]}.wav"
            z.write(path, arcname=arc)
            count += 1
    if not count:
        raise HTTPException(404, "没有可下载的音频")
    fn = f"tts-audio-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    return Response(content=buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{fn}"'})


@app.get("/api/docs")
def api_docs():
    """下载完整的 API 调用说明（Markdown）。"""
    path = os.path.join(BASE_DIR, "docs", "ImageHub调用说明.md")
    if not os.path.isfile(path):
        raise HTTPException(404, "说明文档不存在")
    return FileResponse(path, media_type="text/markdown; charset=utf-8",
                        filename="ImageHub-API.md")


@app.get("/api/tls/cert")
def api_tls_cert():
    """下载 HTTPS 公钥证书；私钥永远不对外。"""
    path = os.environ.get("IMAGEHUB_TLS_CERT") or "/etc/imagehub/tls/imagehub.crt"
    if not os.path.isfile(path):
        raise HTTPException(404, "证书不存在")
    return FileResponse(path, media_type="application/x-x509-ca-cert",
                        filename="imagehub.crt")


@app.get("/api/version")
def api_version():
    return {"name": "Aster", "name_cn": "星枢", "version": APP_VERSION,
            "build": APP_BUILD}


def _busy():
    with _cond:
        active = _state.get("active", 0)
        switching = _state.get("switching", False)
        image_pending = _state.get("image_pending", 0)
    with _lock:
        running_job = any(j.get("status") == "running" for j in _jobs.values())
    with _dq["lock"]:
        dq_running = _dq.get("running")
        dq_queued = bool(_dq.get("queue"))
    tts_busy = (_tts.get("state") == "loading" or _tts.get("active", 0) > 0
                or _tts.get("pending", 0) > 0)
    queue_waiting = 0
    if _sched is not None:
        try:
            queue_waiting = int(_sched.snapshot().get("waiting", 0) or 0)
        except Exception:
            queue_waiting = 0
    with _arbiter_lock:
        switch_waiting = bool(_arbiter_q)
    return bool(
        active or switching or image_pending or running_job or dq_running or dq_queued
        or _comfy_lock.locked() or tts_busy or switch_waiting or queue_waiting
    )


def _image_release_core():
    """停掉 ComfyUI + 直连服务，释放图像后端占用的显存。"""
    if _image_busy():
        raise HTTPException(409, "图像后端正在忙，拒绝释放")
    if not _comfy_lock.acquire(timeout=60):
        raise HTTPException(409, "图像后端切换中，请稍后重试")
    try:
        stopped = []
        for k in SERVICES:
            try:
                stop_service(k)
                stopped.append(k)
            except Exception:
                pass
        try:
            _stop_comfy()
            stopped.append("comfyui")
        except Exception:
            pass
        with _cond:
            _state["loaded"] = None
            _state["comfy_loaded"] = None
        try:
            _save_state(None)
        except Exception:
            pass
        logger.info(f"TTS 请求释放图像后端: {stopped}")
        return {"ok": True, "stopped": stopped}
    finally:
        _comfy_lock.release()


def _require_local(request):
    host = getattr(getattr(request, "client", None), "host", "") or ""
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(403, "仅允许本机调用")


@app.post("/api/internal/image/release")
def api_internal_image_release(request: Request):
    """内部接口：节点网关（TTS/ASR）请 BFF 停掉图像后端。

    节点角色要求 X-Node-Token（网关与 BFF 同机），单机/中心要求管理员。
    仅接受本机回环调用；图像忙时拒绝（409），避免打断在途生成。
    """
    _internal_node_auth(request)
    _require_local(request)
    return _image_release_core()


@app.post("/api/image/release")
def api_image_release(request: Request):
    """兼容旧路径：仅管理员（中心/单机）本机调用。"""
    _require_admin(request)
    _require_local(request)
    return _image_release_core()


@app.post("/api/servers/{sid}/preload")
def api_server_preload(sid: str, req: dict, request: Request):
    """管理员：为某台服务器的指定域预热模型（经 Agent 到节点内部接口）。"""
    _require_admin(request)
    dom = str((req or {}).get("domain") or "").strip().upper()
    model = str((req or {}).get("model") or "").strip()
    if dom not in ("IMG", "VID", "TTS", "ASR"):
        raise HTTPException(400, "domain 必须是 IMG/VID/TTS/ASR")
    if sid == "local":
        if dom in ("IMG", "VID"):
            return _do_preload_model(model)
        if dom == "TTS":
            return _do_preload_tts(model)
        return _do_preload_asr(model)
    s = _server_cfg_by_id(sid)
    if not s:
        raise HTTPException(404, "服务器不存在")
    tok = str(_agent_plain_tokens().get(sid) or "")
    host = _agent_host(s)
    if not tok or not host:
        raise HTTPException(503, "缺少 Agent 令牌或地址")
    url = (f"http://{host}:{_agent_port(s)}"
           "/agent/proxy/5569/api/internal/preload")
    body = json.dumps({"domain": dom, "model": model}).encode()
    try:
        rq = urllib.request.Request(
            url, data=body, method="POST",
            headers={"X-Agent-Token": tok, "Content-Type": "application/json"})
        # 禁止自动跟随重定向，避免 X-Agent-Token 被转发到第三方地址
        with _AGENT_OPENER.open(rq, timeout=1800) as r:
            raw = r.read(65536)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")[:300]
        raise HTTPException(502 if e.code >= 500 else e.code,
                            f"节点预热失败 HTTP {e.code}: {detail}")
    except Exception as e:
        raise HTTPException(502, f"代理预热失败：{str(e)[:200]}")
    try:
        out = json.loads(raw.decode("utf-8") or "{}")
    except Exception:
        out = {}
    if not isinstance(out, dict):
        out = {}
    out.setdefault("ok", True)
    return out


@app.get("/api/servers/{sid}/availability")
def api_server_availability(sid: str, request: Request):
    """管理员：读取某台服务器的模型可用性（当前提供 ASR available）。"""
    _require_admin(request)
    if sid == "local":
        try:
            rq = urllib.request.Request(
                ASR_GATEWAY_URL + "/api/models",
                headers={"X-Api-Key": ASR_GATEWAY_KEY})
            with _AGENT_OPENER.open(rq, timeout=5) as r:
                d = json.loads(r.read().decode("utf-8"))
        except Exception:
            return {"ok": True, "asr": {}}
        models = d.get("models") if isinstance(d, dict) else None
        avail = {m: bool((v or {}).get("available"))
                 for m, v in (models or {}).items() if isinstance(v, dict)}
        return {"ok": True, "asr": avail}
    s = _server_cfg_by_id(sid)
    if not s:
        raise HTTPException(404, "服务器不存在")
    tok = str(_agent_plain_tokens().get(sid) or "")
    host = _agent_host(s)
    if not tok or not host:
        raise HTTPException(503, "缺少 Agent 令牌或地址")
    url = (f"http://{host}:{_agent_port(s)}"
           "/agent/proxy/5569/api/asr/models")
    try:
        d = _agent_get_json(url, tok, timeout=8)
    except Exception:
        return {"ok": True, "asr": {}}
    models = d.get("models") if isinstance(d, dict) else None
    avail = {m: bool((v or {}).get("available"))
             for m, v in (models or {}).items() if isinstance(v, dict)}
    return {"ok": True, "asr": avail}


@app.get("/api/queue")
def api_queue():
    if _sched is None:
        return {"current": None, "hot": None, "waiting": 0, "limit": 0,
                "debounce_ms": 0, "targets": {}}
    return _sched.snapshot()


def _gateway_queue_snapshot(timeout=2):
    """TTS 网关队列快照（供 UI 展示），不可达返回 None。"""
    gw = os.environ.get("TTS_GATEWAY_URL", "http://127.0.0.1:5576")
    key = os.environ.get("TTS_GATEWAY_KEY", "")
    try:
        rq = urllib.request.Request(f"{gw}/api/queue",
                                    headers={"X-Api-Key": key})
        with urllib.request.urlopen(rq, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


@app.get("/api/status")
async def api_status():
    backend = _settings.get("backend", "comfy")
    with _cond:
        direct = _state["loaded"]
        comfy = _state["comfy_loaded"]
        if direct and _svc_alive_cached(direct):
            loaded = direct          # 直连服务确实在跑，优先如实报告
            backend_now = "direct"
        elif comfy:
            loaded = comfy
            backend_now = "comfy"
        else:
            loaded = None
            backend_now = backend
        img_pending = _state.get("image_pending", 0)
        payload = {"loaded": loaded, "active": _state["active"],
                   # ComfyUI 路径不走 active 计数，用待办/锁补一个「确实在跑」的信号
                   "img_running": bool(_state["active"] > 0 or _state["switching"]
                                       or img_pending > 0 or _comfy_lock.locked()),
                   "switching": _state["switching"], "target": _state["target"],
                   "backend": backend_now, "version": APP_VERSION,
                   "tls": _tls_enabled(),
                   "tts": {"state": _tts["state"], "active": _tts["active"],
                           "pending": _tts["pending"],
                           "error": _tts.get("error")}}
    payload["queue"] = _sched.snapshot() if _sched is not None else None
    payload["pools"] = {"tela": _TELA_POOL.snapshot()}
    # 预留态：拿到调度票但还没开始加载的视频任务，单列 reserved
    _resv = {}
    with _VIDEO_JOBS_LOCK:
        for _j in _VIDEO_JOBS.values():
            if _j.get("status") in ("waiting", "starting"):
                _svc = {"tela": "h3v", "raylight": "h3ray",
                        "k6": "k6"}.get(_j.get("model"))
                if _svc:
                    _t = "direct:" + _svc
                    _resv[_t] = _resv.get(_t, 0) + 1
    _tg = (payload.get("queue") or {}).get("targets")
    if isinstance(_tg, dict):
        for _t, _n in _resv.items():
            _node = _tg.setdefault(_t, {"active": 0, "waiting": 0,
                                        "concurrency": 1,
                                        "oldest_wait_s": 0.0})
            _node["reserved"] = _n
        # IMG 两阶段：拿到票但目标还没加载好 = starting（加载中，不算运行中）
        _loaded_svc = _state.get("loaded")
        _comfy_now = _comfy_state.get("model")
        for _t, _node in _tg.items():
            if not isinstance(_node, dict):
                continue
            _act = int(_node.get("active") or 0)
            if not _act:
                continue
            if _t.startswith("direct:"):
                _mk = _t.split(":", 1)[1]
                _svc = (MODELS.get(_mk) or {}).get("svc")
                if _svc and (_svc != _loaded_svc
                             or not _svc_alive_cached(_svc)):
                    _node["starting"] = _act
            elif _t.startswith("comfy:"):
                _mk = _t.split(":", 1)[1]
                if _comfy_now != _mk:
                    _node["starting"] = _act
    payload["busy"] = _busy()
    payload["tts_queue"] = await run_in_threadpool(_gateway_queue_snapshot)
    payload["domains"] = await run_in_threadpool(_domain_state)
    return payload


_jobs_stats_cache = {"ts": 0.0, "data": None}
_jobs_stats_lock = threading.Lock()


def _jobs_stats():
    """全站任务统计（30s 缓存，面板轮询不打表）。"""
    now = time.time()
    with _jobs_stats_lock:
        c = _jobs_stats_cache
        if c["data"] is not None and now - c["ts"] < 30:
            return c["data"]
    st = {"total": 0, "done": 0, "interrupted": 0, "images": 0}
    try:
        conn = db(readonly=True)
        try:
            st["total"] = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
            st["done"] = conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE status='done'").fetchone()[0]
            st["interrupted"] = conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE status='interrupted'").fetchone()[0]
            try:
                if _pg_enabled():
                    _img = conn.execute(
                        "SELECT COUNT(*) FROM jobs, jsonb_array_elements(results::jsonb) e "
                        "WHERE e->>'status'='ok'").fetchone()[0]
                else:
                    _img = conn.execute(
                        "SELECT COUNT(*) FROM jobs, json_each(jobs.results) "
                        "WHERE json_extract(json_each.value,'$.status')='ok'").fetchone()[0]
                st["images"] = int(_img or 0)
            except Exception:
                st["images"] = 0
        finally:
            conn.close()
    except Exception:
        logger.warning("任务统计查询失败", exc_info=True)
    with _jobs_stats_lock:
        _jobs_stats_cache.update(ts=now, data=st)
    return st


@app.get("/api/status/detail")
def api_status_detail():
    """供 /opt/vLLM/model-status 面板详情抽屉使用（HyperInkling 风格字段）。

    结构对应该面板：model/version/boot/time、live{running,waiting,kv}、
    counters{finished{stop,length},generated,prompt}、settings；完整原始数据
    另放在 queue/tts_queue/backend 里，面板升级后可继续取用。
    """
    now = time.time()
    with _cond:
        direct = _state["loaded"]
        comfy = _state["comfy_loaded"]
        loaded = direct if (direct and _svc_alive_cached(direct)) else comfy
        switching = _state["switching"]
    q = _sched.snapshot() if _sched is not None else {}
    targets = q.get("targets") or {}
    img_running = sum(int(v.get("active") or 0) for v in targets.values())
    img_waiting = int(q.get("waiting") or 0)
    tq = _gateway_queue_snapshot() or {}
    tt = tq.get("targets") or {}
    tts_running = sum(int(v.get("active") or 0) for v in tt.values())
    tts_waiting = sum(int(v.get("waiting") or 0) for v in tt.values())
    st = _jobs_stats()
    kv = 0.0
    try:
        gpus = api_gpu()
        if gpus and gpus[0].get("total"):
            kv = gpus[0].get("used", 0) / gpus[0]["total"]
    except Exception:
        kv = 0.0
    return {
        "model": "ImageHub" + (f" · {loaded}" if loaded else ""),
        "version": APP_VERSION,
        "boot": _BOOT_TS,
        "time": now,
        "max_model_len": 2048,            # 单边最大出图尺寸
        "live": {"running": img_running, "waiting": img_waiting,
                 "decode": 0, "prefill": 0, "kv": round(kv, 3),
                 "acceptance": 0},
        "counters": {"finished": {"stop": st.get("done", 0),
                                  "length": st.get("interrupted", 0)},
                     "generated": st.get("images", 0),
                     "prompt": st.get("total", 0),
                     "ttft_s": 0, "queue_s": 0, "itl_s": 0},
        "settings": {"max_seqs": 1},      # 直连/ComfyUI 图像并发固定 1
        "backend": _settings.get("backend", "comfy"),
        "switching": switching,
        "loaded": loaded,
        "queue": q,
        "tts": {"hot": tq.get("hot"), "loading": tq.get("loading_total", 0),
                "running": tts_running, "waiting": tts_waiting},
        "tts_queue": tq,
    }


@app.get("/api/history")
def api_history(response: Response, limit: int = 30, offset: int = 0):
    limit = max(1, min(int(limit), 200))
    offset = max(0, int(offset))
    conn = db(readonly=True)
    total = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    rows = conn.execute("SELECT id,prompt,models,created,results,status FROM jobs "
                        "ORDER BY created DESC LIMIT ? OFFSET ?",
                        (limit, offset)).fetchall()
    conn.close()
    response.headers["X-Total-Count"] = str(total)
    out = []
    for r in rows:
        try:
            results = json.loads(r[4]) if r[4] else []
        except Exception:
            results = []
        out.append({"id": r[0], "prompt": r[1], "models": json.loads(r[2]),
                    "created": r[3], "status": r[5] or "done",
                    "images": [{"model": x.get("model"), "image": x.get("image"),
                                "duration": x.get("duration"), "size": x.get("size"),
                                "seed": x.get("seed")}
                               for x in results if x.get("status") == "ok" and x.get("image")]})
    return out


@app.delete("/api/history")
def api_clear_history():
    """清空全部历史记录及其图片"""
    conn = db()
    rows = conn.execute("SELECT results FROM jobs").fetchall()
    conn.execute("DELETE FROM jobs")
    conn.commit()
    conn.close()
    removed = 0
    for (raw,) in rows:
        try:
            results = json.loads(raw or "[]")
        except Exception:
            continue
        for r in results:
            img = r.get("image") if isinstance(r, dict) else None
            if img:
                path = os.path.join(OUTPUT_DIR, os.path.basename(img))
                try:
                    os.remove(path)
                    removed += 1
                except Exception:
                    pass
    with _lock:
        _jobs.clear()
    logger.info(f"清空历史：{len(rows)} 条记录，{removed} 张图片")
    return {"ok": True, "deleted_jobs": len(rows), "deleted_images": removed}


class BatchDeleteReq(BaseModel):
    ids: List[str]


@app.post("/api/history/batch-delete")
def api_batch_delete(req: BatchDeleteReq):
    """批量删除选中的历史记录及图片"""
    conn = db()
    removed = 0
    deleted = 0
    for jid in req.ids:
        row = conn.execute("SELECT results FROM jobs WHERE id=?", (jid,)).fetchone()
        if not row:
            continue
        try:
            results = json.loads(row[0] or "[]")
        except Exception:
            results = []
        conn.execute("DELETE FROM jobs WHERE id=?", (jid,))
        deleted += 1
        for r in results:
            img = r.get("image") if isinstance(r, dict) else None
            if img:
                path = os.path.join(OUTPUT_DIR, os.path.basename(img))
                try:
                    os.remove(path)
                    removed += 1
                except Exception:
                    pass
        with _lock:
            _jobs.pop(jid, None)
    conn.commit()
    conn.close()
    logger.info(f"批量删除：{deleted} 条记录，{removed} 张图片")
    return {"ok": True, "deleted_jobs": deleted, "deleted_images": removed}


@app.delete("/api/history/{job_id}")
def api_delete_history(job_id: str):
    """删除一条对比记录（同时删除其生成的图片文件）"""
    conn = db()
    row = conn.execute("SELECT results FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404, "记录不存在")
    try:
        results = json.loads(row[0] or "[]")
    except Exception:
        results = []
    conn.execute("DELETE FROM jobs WHERE id=?", (job_id,))
    conn.commit()
    conn.close()
    removed = 0
    for r in results:
        img = r.get("image") if isinstance(r, dict) else None
        if img:
            path = os.path.join(OUTPUT_DIR, os.path.basename(img))
            try:
                os.remove(path)
                removed += 1
            except Exception:
                pass
    with _lock:
        _jobs.pop(job_id, None)
    logger.info(f"删除记录 {job_id}，图片 {removed} 张")
    return {"ok": True, "deleted_images": removed}


@app.get("/thumb/{filename}")
def thumb(filename: str, w: int = 160):
    """缩略图：服务端缩放并缓存，避免浏览器解码几十 MB 原图"""
    try:
        out = _ensure_thumb(filename, w)
    except Exception as e:
        raise HTTPException(500, f"缩略图生成失败: {str(e)[:120]}")
    if not out:
        raise HTTPException(404, "not found")
    return FileResponse(out, media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=86400"})


@app.get("/image/{filename}")
def image(filename: str):
    name = os.path.basename(filename)
    for d in [OUTPUT_DIR] + LEGACY_DIRS:
        path = os.path.join(d, name)
        if os.path.isfile(path):
            return FileResponse(path)
    raise HTTPException(404, "not found")


def _verify_ticket(ticket: str):
    """调用 yz-login 验证 ticket（带应用身份）"""
    url = (f"{YZ_LOGIN_URL}/api/ticket/verify?ticket={quote(ticket)}"
           f"&app_id={YZ_APP_ID}&app_secret={quote(YZ_APP_SECRET)}")
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            data = json.loads(r.read())
        if data.get("ok"):
            return {"id": data.get("id"), "username": data.get("username"),
                    "display_name": data.get("display_name"),
                    "is_admin": data.get("is_admin")}
    except Exception as e:
        logger.warning(f"ticket 验证失败: {e}")
    return None


def _do_login(request: Request):
    user = _verify_ticket(request.query_params.get("ticket", ""))
    if not user:
        return HTMLResponse("<h3>登录验证失败，请重试</h3><a href='/'>返回</a>", status_code=403)
    is_admin = _upsert_user(user)
    user["is_admin"] = bool(is_admin)
    request.session["user"] = user
    return RedirectResponse("/")


@app.get("/callback")
def callback(request: Request):
    """yz-login 回调（兼容注册 URL 配成 / 或 /callback）"""
    return _do_login(request)


@app.get("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse(f"{YZ_LOGIN_URL}/logout?from=id:{YZ_APP_ID}")


@app.get("/api/whoami")
def whoami(request: Request):
    """当前登录用户（网页用，API 无需登录）"""
    return {"sso_enabled": SSO_ENABLED, "user": request.session.get("user")}


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    # 陷阱一：注册 URL 可能是 / 或 /callback，这里都处理 ticket
    if request.query_params.get("ticket"):
        return _do_login(request)
    user = request.session.get("user")
    # 陷阱二：只在页面入口做登录跳转，/api 与 /image 完全放行
    if SSO_ENABLED and not user:
        return RedirectResponse(f"{YZ_LOGIN_URL}/login?from=id:{YZ_APP_ID}")
    with open(os.path.join(BASE_DIR, "index.html"), encoding="utf-8") as f:
        html = f.read()
    if user:
        import hashlib as _hl
        _uid = _hl.sha256(str(user.get("id") or user.get("username") or "")
                          .encode()).hexdigest()[:16]
        chip = (f'<span id="ihUser" data-uid="{_uid}" style="display:none"></span>'
                f'<span class="userchip">👤 {user.get("display_name") or user.get("username")}'
                f' · <a href="/logout">退出</a></span>')
    else:
        chip = '<span id="ihUser" data-uid="anon" style="display:none"></span>'
    html = html.replace("<!--VERSION-->", APP_VERSION)
    html = html.replace("<!--USER-->", chip)
    return HTMLResponse(html, headers={
        "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
        "Pragma": "no-cache",
        "Expires": "0",
    })
