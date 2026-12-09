"""ImageHub TTS 服务：三个 Qwen3-TTS 1.7B 变体，内部端口 5570。"""
import argparse
import logging
import os
import re
import tempfile
import threading
import time

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from . import audio
from .models import BaseEngine, create_engine

logger = logging.getLogger("tts_service")

# BFF 与本服务共享的目录：BFF 传 job_id，本服务写入 <BATCH_ROOT>/<job_id>/
BATCH_ROOT = os.path.abspath(os.environ.get(
    "TTS_BATCH_ROOT", "/opt/vLLM/imagehub/output/tts/jobs"))
ASSET_ROOT = os.path.abspath(os.environ.get(
    "TTS_ASSET_ROOT", "/opt/vLLM/imagehub/output/tts"))
MAX_BATCH_ITEMS = int(os.environ.get("TTS_MAX_BATCH_ITEMS", "200"))
MAX_BATCH_TEXT = int(os.environ.get("TTS_MAX_BATCH_TEXT", "8000"))
ADAPTER_ROOT = os.path.abspath(os.environ.get(
    "TTS_ADAPTER_ROOT", "/opt/models/Qwen3-TTS-lora"))


class SpeakReq(BaseModel):
    variant: str = ""
    text: str = ""
    language: str = "Auto"
    speaker: str | None = None
    instruct: str | None = None


class BatchItem(BaseModel):
    id: str
    variant: str = "custom"
    text: str = ""
    language: str = "Auto"
    speaker: str | None = None
    instruct: str | None = None
    voice_id: str | None = None
    ref_audio: str | None = None
    ref_text: str | None = None
    x_vector_only_mode: bool = False


class BatchReq(BaseModel):
    job_id: str
    items: list[BatchItem]
    max_new_tokens: int = 2048


class OpenAISpeechReq(BaseModel):
    model: str = "tts-1"
    input: str = ""
    voice: str = "Vivian"
    response_format: str = "wav"
    language: str = "Auto"


class AdapterReq(BaseModel):
    adapter_id: str = ""
    dir: str = ""
    speaker: str = "speaker"
    speaker_id: int = 3000
    scale: float = 0.3
    wrap: str = "talker"


class AdapterSpeakReq(BaseModel):
    adapter_id: str = ""
    text: str = ""
    language: str = "Auto"
    max_new_tokens: int = 4096


def create_app(engine: BaseEngine) -> FastAPI:
    app = FastAPI(title="ImageHub TTS")
    app.state.engine = engine
    app.state.ready = threading.Event()
    app.state.tts = {"state": "loading", "error": None, "active": 0, "pending": 0}
    app.state.gen_lock = threading.Lock()
    app.state.cond = threading.Condition()

    def _load() -> None:
        try:
            engine.load()
            with app.state.cond:
                app.state.tts["state"] = "ready"
                app.state.cond.notify_all()
        except Exception as e:  # noqa: BLE001 - 加载失败要暴露给 /health
            logger.exception("TTS 模型加载失败")
            with app.state.cond:
                app.state.tts["state"] = "error"
                app.state.tts["error"] = str(e)[:500]
                app.state.cond.notify_all()
        finally:
            app.state.ready.set()

    threading.Thread(target=_load, daemon=True, name="tts-load").start()

    def _require_ready() -> None:
        st = app.state.tts
        if st["state"] == "loading":
            raise HTTPException(503, "TTS 模型正在加载")
        if st["state"] != "ready":
            raise HTTPException(503, f"TTS 不可用: {st.get('error') or st['state']}")

    def _run(fn):
        _require_ready()
        with app.state.cond:
            app.state.tts["pending"] += 1
        with app.state.gen_lock:
            with app.state.cond:
                app.state.tts["pending"] -= 1
                app.state.tts["active"] += 1
            try:
                wavs, sr = fn()
                data = audio.wav_bytes(wavs, sr)
            finally:
                with app.state.cond:
                    app.state.tts["active"] -= 1
                    app.state.cond.notify_all()
        return Response(content=data, media_type="audio/wav",
                        headers={"Content-Disposition": 'attachment; filename="tts.wav"'})

    # ── 批量合成：BFF 把一批 items 发给一个 worker，worker 写共享目录 ──
    def _flatten(wav):
        try:
            import numpy as np
        except Exception:  # noqa: BLE001 - 没装 numpy 时保持原样
            return wav
        if isinstance(wav, (list, tuple)):
            if not wav:
                return wav
            if not hasattr(wav[0], "__len__"):
                # 已经是平坦的采样列表
                return np.asarray(wav, dtype=np.float32)
            if len(wav) == 1:
                wav = wav[0]
            else:
                return np.concatenate([np.asarray(x) for x in wav])
        return np.asarray(wav)

    def _write_wav(path, wav, sr):
        try:
            import soundfile as sf
            sf.write(path, _flatten(wav), int(sr), subtype="PCM_16")
        except Exception:  # noqa: BLE001 - 回退到标准库 WAV 编码
            with open(path, "wb") as f:
                f.write(audio.wav_bytes(_flatten(wav), int(sr)))

    def _safe_item_name(idx, item_id):
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", item_id or "")
        name = name[:60].strip("_") or "item"
        return f"{idx:04d}_{name}.wav"

    def _validate_batch(req):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", req.job_id or ""):
            raise HTTPException(400, "job_id 不合法")
        if not req.items:
            raise HTTPException(400, "items 不能为空")
        if len(req.items) > MAX_BATCH_ITEMS:
            raise HTTPException(400, f"items 不能超过 {MAX_BATCH_ITEMS} 条")
        ids = set()
        asset_root = os.path.realpath(ASSET_ROOT) + os.sep
        for it in req.items:
            if not (it.id or "").strip() or it.id in ids:
                raise HTTPException(400, "item id 不能为空或重复")
            ids.add(it.id)
            if it.variant not in ("custom", "clone", "design"):
                raise HTTPException(400, f"{it.id}: 未知 variant")
            if not (it.text or "").strip():
                raise HTTPException(400, f"{it.id}: text 不能为空")
            if len(it.text) > MAX_BATCH_TEXT:
                raise HTTPException(400, f"{it.id}: text 超过 {MAX_BATCH_TEXT} 字")
            if not (it.language or "").strip():
                raise HTTPException(400, f"{it.id}: language 不能为空")
            if it.variant == "custom" and not (it.speaker or "").strip():
                raise HTTPException(400, f"{it.id}: custom 需要 speaker")
            if it.variant == "design" and not (it.instruct or "").strip():
                raise HTTPException(400, f"{it.id}: design 需要 instruct")
            if it.variant == "clone":
                if not (it.ref_audio or "").strip():
                    raise HTTPException(400, f"{it.id}: clone 需要 ref_audio")
                if len(it.ref_text or "") > 2000:
                    raise HTTPException(400, f"{it.id}: ref_text 不能超过 2000 字")
                real = os.path.realpath(it.ref_audio)
                if not real.startswith(asset_root) or not os.path.isfile(real):
                    raise HTTPException(
                        400, f"{it.id}: ref_audio 不在允许目录或不存在")

    def _do_batch(req):
        t0 = time.time()
        job_dir = os.path.join(BATCH_ROOT, req.job_id)
        os.makedirs(job_dir, exist_ok=True)
        max_new = max(256, min(8192, int(req.max_new_tokens or 2048)))

        groups = {}
        for idx, it in enumerate(req.items):
            if it.variant == "design":
                key = ("design", idx)
            elif it.variant == "clone":
                key = ("clone", os.path.realpath(it.ref_audio or ""),
                       it.ref_text or "", bool(it.x_vector_only_mode))
            else:
                key = ("custom", it.speaker or "", it.language or "Auto",
                       it.instruct or "")
            groups.setdefault(key, []).append((idx, it))

        out = []
        for key, pairs in groups.items():
            variant = key[0]
            try:
                if variant == "custom":
                    wavs, sr = engine.speak_custom_batch(
                        [it.text for _, it in pairs],
                        [it.language for _, it in pairs],
                        [it.speaker for _, it in pairs],
                        [it.instruct or "" for _, it in pairs],
                        max_new)
                elif variant == "clone":
                    _, ref_audio, ref_text, xv = key
                    wavs, sr = engine.speak_clone_batch(
                        [it.text for _, it in pairs], "Auto", ref_audio,
                        ref_text, xv, max_new)
                else:
                    wavs, sr = [], None
                    for _, it in pairs:
                        w, s = engine.speak_design(it.text, it.language,
                                                   it.instruct)
                        wavs.append(w)
                        sr = s
                wav_list = list(wavs) if isinstance(wavs, (list, tuple)) else [wavs]
                if len(wav_list) != len(pairs):
                    raise RuntimeError(
                        f"批量返回数量不匹配: {len(wav_list)} != {len(pairs)}")
                for (idx, it), wav in zip(pairs, wav_list):
                    name = _safe_item_name(idx, it.id)
                    path = os.path.join(job_dir, name)
                    _write_wav(path, wav, sr)
                    out.append({"id": it.id, "file": name,
                                "duration": round(audio.wav_duration(path), 2),
                                "error": None})
            except Exception as e:  # noqa: BLE001 - 单组失败不影响其它组
                # 只记录 variant/条数，避免把 ref_text/instruct 等用户文本写进日志
                logger.exception("批量合成失败: variant=%s items=%d",
                                 key[0], len(pairs))
                for _, it in pairs:
                    out.append({"id": it.id, "file": None, "duration": 0,
                                "error": str(e)[:500]})
        return {"job_id": req.job_id, "items": out,
                "wall_s": round(time.time() - t0, 2)}

    def _run_batch(req):
        _require_ready()
        with app.state.cond:
            app.state.tts["pending"] += 1
        with app.state.gen_lock:
            with app.state.cond:
                app.state.tts["pending"] -= 1
                app.state.tts["active"] += 1
            try:
                return _do_batch(req)
            finally:
                with app.state.cond:
                    app.state.tts["active"] -= 1
                    app.state.cond.notify_all()

    def _validate_speak(req: SpeakReq) -> None:
        if req.variant not in ("custom", "design"):
            raise HTTPException(400, "variant 必须是 custom 或 design")
        if not (req.text or "").strip():
            raise HTTPException(400, "text 不能为空")
        if len(req.text) > 2000:
            raise HTTPException(400, "text 不能超过 2000 字")
        if not (req.language or "").strip():
            raise HTTPException(400, "language 不能为空")
        if req.variant == "custom" and not (req.speaker or "").strip():
            raise HTTPException(400, "custom 需要 speaker")
        if req.variant == "design" and not (req.instruct or "").strip():
            raise HTTPException(400, "design 需要 instruct")

    @app.get("/health")
    def health():
        st = app.state.tts
        return {"ok": st["state"] == "ready", "state": st["state"],
                "error": st.get("error"),
                "adapter": engine.adapter_info()}

    @app.get("/api/status")
    def status():
        st = app.state.tts
        models = {}
        if st["state"] == "ready":
            try:
                models = engine.status().get("models", {})
            except Exception:  # noqa: BLE001 - 状态查询不能拖垮服务
                models = {}
        return {"state": st["state"], "error": st.get("error"),
                "active": st["active"], "pending": st["pending"],
                "models": models, "adapter": engine.adapter_info()}

    @app.get("/api/voices")
    def voices():
        _require_ready()
        return engine.voices()

    @app.post("/api/tts/speak")
    def speak(req: SpeakReq):
        _validate_speak(req)
        if req.variant == "custom":
            return _run(lambda: engine.speak_custom(
                req.text, req.language, req.speaker, req.instruct))
        return _run(lambda: engine.speak_design(
            req.text, req.language, req.instruct))

    @app.post("/api/tts/batch")
    def batch(req: BatchReq):
        _validate_batch(req)
        return _run_batch(req)

    @app.post("/api/tts/clone")
    def clone(text: str = Form(""), language: str = Form("Auto"),
              ref_text: str = Form(""), x_vector_only_mode: str = Form("false"),
              ref_audio: UploadFile = File(...)):
        if not (text or "").strip():
            raise HTTPException(400, "text 不能为空")
        if len(text) > 2000:
            raise HTTPException(400, "text 不能超过 2000 字")
        if not (language or "").strip():
            raise HTTPException(400, "language 不能为空")
        xv = (x_vector_only_mode or "").lower() in ("1", "true", "yes", "on")
        if not xv and not (ref_text or "").strip():
            raise HTTPException(400, "克隆需要 ref_text，或启用 x_vector_only_mode")

        suffix = os.path.splitext(ref_audio.filename or "ref.wav")[1].lower()
        if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
            suffix = ".wav"
        fd, path = tempfile.mkstemp(prefix="imagehub-tts-ref-", suffix=suffix)
        converted = path + ".wav"
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(ref_audio.file.read())
            try:
                audio.convert_to_wav(path, converted)
            except ValueError as e:
                raise HTTPException(400, str(e))
            return _run(lambda: engine.speak_clone(
                text, language, converted, ref_text or None, xv))
        finally:
            for p in (path, converted):
                try:
                    os.remove(p)
                except OSError:
                    pass

    @app.post("/v1/audio/speech")
    def openai_speech(req: OpenAISpeechReq):
        if req.response_format not in ("wav",):
            raise HTTPException(400, "只支持 response_format=wav")
        if not (req.input or "").strip():
            raise HTTPException(400, "input 不能为空")
        if len(req.input) > 2000:
            raise HTTPException(400, "input 不能超过 2000 字")
        return _run(lambda: engine.speak_custom(
            req.input, req.language, req.voice))

    # ── Qwen3-TTS LoRA adapter（仅 Base / clone 变体）──────────────────
    def _adapter_meta(req: AdapterReq) -> dict:
        _require_ready()
        aid = (req.adapter_id or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", aid):
            raise HTTPException(400, "adapter_id 非法")
        root = os.path.realpath(ADAPTER_ROOT)
        d = os.path.realpath(req.dir or os.path.join(root, aid))
        if not d.startswith(root + os.sep) or not os.path.isdir(d):
            raise HTTPException(400, "adapter 目录非法")
        for name in ("adapter_model.safetensors", "adapter_config.json",
                     "speaker_embedding.safetensors"):
            if not os.path.isfile(os.path.join(d, name)):
                raise HTTPException(400, f"adapter 缺少 {name}")
        if req.wrap not in ("talker", "model"):
            raise HTTPException(400, "wrap 必须是 talker/model")
        if not (0 <= int(req.speaker_id) < 3072):
            raise HTTPException(400, "speaker_id 越界")
        return {"id": aid, "dir": d,
                "speaker": (req.speaker or "speaker")[:64],
                "speaker_id": int(req.speaker_id),
                "scale": max(0.05, min(1.0, float(req.scale))),
                "wrap": req.wrap}

    @app.post("/adapter/load")
    def adapter_load(req: AdapterReq):
        meta = _adapter_meta(req)
        if not app.state.gen_lock.acquire(blocking=False):
            raise HTTPException(409, "有生成请求在途，暂不能切换 adapter")
        try:
            info = engine.load_adapter(meta)
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001 - 加载失败要暴露原因
            logger.exception("adapter 加载失败: %s", meta.get("id"))
            raise HTTPException(500, f"adapter 加载失败: {e}")
        finally:
            app.state.gen_lock.release()
        return {"ok": True, "adapter": info}

    @app.post("/adapter/unload")
    def adapter_unload():
        _require_ready()
        if not app.state.gen_lock.acquire(blocking=False):
            raise HTTPException(409, "有生成请求在途，暂不能卸载 adapter")
        try:
            engine.unload_adapter()
        finally:
            app.state.gen_lock.release()
        return {"ok": True, "adapter": None}

    @app.get("/adapter/status")
    def adapter_status():
        return {"ok": True, "adapter": engine.adapter_info()}

    @app.post("/api/tts/adapter_speak")
    def adapter_speak(req: AdapterSpeakReq):
        _require_ready()
        if not (req.text or "").strip():
            raise HTTPException(400, "text 不能为空")
        if len(req.text) > 2000:
            raise HTTPException(400, "text 不能超过 2000 字")
        if not (req.language or "").strip():
            raise HTTPException(400, "language 不能为空")
        info = engine.adapter_info()
        if not info or info.get("id") != req.adapter_id:
            raise HTTPException(409, "adapter 未加载")
        n = max(64, min(8192, int(req.max_new_tokens or 4096)))
        return _run(lambda: engine.speak_adapter(req.text, req.language, n))

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="ImageHub TTS service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5570)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--custom")
    parser.add_argument("--design")
    parser.add_argument("--clone")
    parser.add_argument("--devices", default="cuda:0,cuda:0,cuda:1")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s")
    if args.fake:
        engine: BaseEngine = create_engine(True, {})
    else:
        engine = create_engine(False, {
            "custom": args.custom, "design": args.design, "clone": args.clone,
        }, tuple(args.devices.split(",")))
    uvicorn.run(create_app(engine), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
