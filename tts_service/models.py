"""TTS 引擎抽象与假引擎（测试/无 GPU 环境用）。"""
import hashlib
import math
import os
import threading
import time
from collections import OrderedDict

SPEAKER_META = [
    {"name": "Vivian", "description": "Bright, slightly edgy young female voice.",
     "native_language": "Chinese"},
    {"name": "Serena", "description": "Warm, gentle young female voice.",
     "native_language": "Chinese"},
    {"name": "Uncle_Fu", "description": "Seasoned male voice with a low, mellow timbre.",
     "native_language": "Chinese"},
    {"name": "Dylan", "description": "Youthful Beijing male voice with a clear, natural timbre.",
     "native_language": "Chinese (Beijing Dialect)"},
    {"name": "Eric", "description": "Lively Chengdu male voice with a slightly husky brightness.",
     "native_language": "Chinese (Sichuan Dialect)"},
    {"name": "Ryan", "description": "Dynamic male voice with strong rhythmic drive.",
     "native_language": "English"},
    {"name": "Aiden", "description": "Sunny American male voice with a clear midrange.",
     "native_language": "English"},
    {"name": "Ono_Anna", "description": "Playful Japanese female voice with a light, nimble timbre.",
     "native_language": "Japanese"},
    {"name": "Sohee", "description": "Warm Korean female voice with rich emotion.",
     "native_language": "Korean"},
]

LANGUAGES = ["Auto", "Chinese", "English", "Japanese", "Korean", "German",
             "French", "Russian", "Portuguese", "Spanish", "Italian"]


class BaseEngine:
    """三个变体的统一接口；返回值统一为 (samples, sample_rate)。"""

    def load(self) -> None:
        raise NotImplementedError

    def status(self) -> dict:
        return {"state": "ready",
                "models": {"custom": "ready", "design": "ready", "clone": "ready"}}

    def voices(self) -> dict:
        raise NotImplementedError

    def speak_custom(self, text: str, language: str, speaker: str,
                     instruct: str | None = None):
        raise NotImplementedError

    def speak_design(self, text: str, language: str, instruct: str):
        raise NotImplementedError

    def speak_clone(self, text: str, language: str, ref_audio_path: str,
                    ref_text: str | None, x_vector_only_mode: bool):
        raise NotImplementedError

    def speak_custom_batch(self, texts, language, speakers, instructs,
                           max_new_tokens: int = 2048):
        raise NotImplementedError

    def speak_clone_batch(self, texts, language, ref_audio_path, ref_text,
                          x_vector_only_mode, max_new_tokens: int = 2048):
        raise NotImplementedError

    def adapter_info(self):
        return None

    def load_adapter(self, meta: dict):
        raise NotImplementedError

    def unload_adapter(self) -> None:
        return None

    def speak_adapter(self, text, language, max_new_tokens=4096):
        raise NotImplementedError


class FakeEngine(BaseEngine):
    """不占显存的假引擎：固定正弦波，用于接口/队列测试。"""

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.max_parallel = 0
        self._now = 0
        self._mu = threading.Lock()

    def load(self) -> None:
        return None

    def voices(self) -> dict:
        return {"speakers": [dict(s) for s in SPEAKER_META],
                "languages": list(LANGUAGES)}

    def _work(self) -> None:
        with self._mu:
            self._now += 1
            self.max_parallel = max(self.max_parallel, self._now)
        try:
            if self.delay:
                time.sleep(self.delay)
        finally:
            with self._mu:
                self._now -= 1

    def _tone(self, sr: int = 24000, seconds: float = 0.5):
        n = int(sr * seconds)
        return [0.2 * math.sin(2 * math.pi * 440 * i / sr) for i in range(n)], sr

    def speak_custom(self, text, language, speaker, instruct=None):
        self._work()
        return self._tone()

    def speak_design(self, text, language, instruct):
        self._work()
        return self._tone()

    def speak_clone(self, text, language, ref_audio_path, ref_text,
                    x_vector_only_mode):
        self._work()
        return self._tone()

    def speak_custom_batch(self, texts, language, speakers, instructs,
                           max_new_tokens=2048):
        self._work()
        return [self._tone()[0] for _ in texts], 24000

    def speak_clone_batch(self, texts, language, ref_audio_path, ref_text,
                          x_vector_only_mode, max_new_tokens=2048):
        self._work()
        return [self._tone()[0] for _ in texts], 24000

    def adapter_info(self):
        return getattr(self, "_adapter", None)

    def load_adapter(self, meta: dict):
        self._adapter = {"id": meta.get("id"), "speaker": meta.get("speaker"),
                         "speaker_id": meta.get("speaker_id"),
                         "scale": meta.get("scale"), "wrap": meta.get("wrap")}
        return self._adapter

    def unload_adapter(self) -> None:
        self._adapter = None

    def speak_adapter(self, text, language, max_new_tokens=4096):
        self._work()
        return self._tone()


class QwenEngine(BaseEngine):
    """官方 qwen-tts 包装：三个 1.7B 变体分别加载到指定 GPU。"""

    def __init__(self, custom_path: str, design_path: str, clone_path: str,
                 devices: tuple[str, str, str] = ("cuda:0", "cuda:0", "cuda:1")):
        if len(devices) != 3:
            raise ValueError("devices 需要三个值，例如 cuda:0,cuda:0,cuda:1")
        self.custom_path = custom_path
        self.design_path = design_path
        self.clone_path = clone_path
        self.devices = tuple(devices)
        self._custom = None
        self._design = None
        self._clone = None
        self._clone_prompts = OrderedDict()
        self._clone_cache_max = max(
            1, int(os.environ.get("TTS_CLONE_CACHE_MAX", "16")))
        # LoRA adapter 只作用于 Base（clone）变体；一次一个
        self._peft = None
        self._adapter = None
        self._root = None
        self._orig_talker = None
        self._orig_clone_model = None
        self._saved = {}

    def load(self) -> None:
        import torch
        from qwen_tts import Qwen3TTSModel

        self._custom = Qwen3TTSModel.from_pretrained(
            self.custom_path, device_map=self.devices[0], dtype=torch.bfloat16)
        self._design = Qwen3TTSModel.from_pretrained(
            self.design_path, device_map=self.devices[1], dtype=torch.bfloat16)
        self._clone = Qwen3TTSModel.from_pretrained(
            self.clone_path, device_map=self.devices[2], dtype=torch.bfloat16)

    def status(self) -> dict:
        def state(model):
            return "ready" if model is not None else "missing"
        return {"state": "ready",
                "models": {"custom": state(self._custom),
                           "design": state(self._design),
                           "clone": state(self._clone)},
                "devices": {"custom": self.devices[0],
                            "design": self.devices[1],
                            "clone": self.devices[2]}}

    def voices(self) -> dict:
        return {"speakers": [dict(s) for s in SPEAKER_META],
                "languages": self._custom.get_supported_languages()}

    @staticmethod
    def _first(wavs):
        # 官方返回 [np.ndarray]；测试里的假模型可能直接返回一维浮点列表
        if isinstance(wavs, (list, tuple)) and wavs and hasattr(wavs[0], "__len__"):
            return wavs[0]
        return wavs

    def speak_custom(self, text, language, speaker, instruct=None):
        wavs, sr = self._custom.generate_custom_voice(
            text=text, language=language, speaker=speaker, instruct=instruct)
        return self._first(wavs), sr

    def speak_design(self, text, language, instruct):
        if not (instruct or "").strip():
            raise ValueError("design 需要 instruct")
        wavs, sr = self._design.generate_voice_design(
            text=text, language=language, instruct=instruct)
        return self._first(wavs), sr

    def speak_clone(self, text, language, ref_audio_path, ref_text,
                    x_vector_only_mode):
        if self._peft is None:
            wavs, sr = self._clone.generate_voice_clone(
                text=text, language=language, ref_audio=ref_audio_path,
                ref_text=ref_text, x_vector_only_mode=x_vector_only_mode)
            return self._first(wavs), sr
        # adapter 已加载时，base 克隆必须显式关掉 LoRA 并恢复 base 模型类型
        root = self._root
        saved = root.tts_model_type
        root.tts_model_type = "base"
        try:
            with self._peft.disable_adapter():
                wavs, sr = self._clone.generate_voice_clone(
                    text=text, language=language, ref_audio=ref_audio_path,
                    ref_text=ref_text, x_vector_only_mode=x_vector_only_mode)
        finally:
            root.tts_model_type = saved
        return self._first(wavs), sr

    # ------------------------------------------------------------------
    # LoRA adapter（仅 Base / clone 变体）
    # ------------------------------------------------------------------

    def adapter_info(self):
        if not self._adapter:
            return None
        return {"id": self._adapter["id"], "speaker": self._adapter["speaker"],
                "speaker_id": self._adapter["speaker_id"],
                "scale": self._adapter["scale"],
                "wrap": self._adapter["wrap"]}

    def load_adapter(self, meta: dict) -> dict:
        """加载/切换 PEFT adapter。调用方需保证没有在途生成。"""
        import json
        import torch
        from peft import PeftModel
        from peft.tuners.lora import LoraLayer
        from safetensors.torch import load_file

        aid = str(meta["id"])
        adir = str(meta["dir"])
        if self._adapter and self._adapter.get("id") == aid:
            self._adapter["scale"] = float(meta.get("scale") or 0.3)
            self._apply_scale()
            return self.adapter_info()

        self.unload_adapter()
        root = self._clone.model
        self._root = root
        wrap = "talker" if (meta.get("wrap") or "talker") == "talker" else "model"
        try:
            if wrap == "talker":
                self._orig_talker = root.talker
                pm = PeftModel.from_pretrained(
                    root.talker, adir, adapter_name="default",
                    is_trainable=False)
                root.talker = pm
                talker = pm.base_model.model
            else:
                self._orig_clone_model = root
                pm = PeftModel.from_pretrained(
                    root, adir, adapter_name="default", is_trainable=False)
                self._clone.model = pm
                talker = root.talker
        except Exception:
            self.unload_adapter()
            raise

        self._peft = pm
        scale = float(meta.get("scale") or 0.3)
        scale = max(0.05, min(1.0, scale))
        self._adapter = {"id": aid, "dir": adir,
                         "speaker": str(meta.get("speaker") or "speaker"),
                         "speaker_id": int(meta.get("speaker_id") or 3000),
                         "scale": scale, "wrap": wrap}
        self._apply_scale()

        # 保存原状态，便于切回 base
        cfg = root.config.talker_config
        self._saved = {
            "spk_id": dict(cfg.spk_id or {}),
            "dialect": dict(cfg.spk_is_dialect or {}),
            "tts_type": root.tts_model_type,
            "config_type": root.config.tts_model_type,
            "supported": getattr(root, "supported_speakers", None),
        }
        spk_id = {self._adapter["speaker"]: self._adapter["speaker_id"]}
        dialect = {}
        for name in ("tts_config.json", "config.json"):
            p = os.path.join(adir, name)
            if not os.path.isfile(p):
                continue
            try:
                with open(p, encoding="utf-8") as f:
                    tc = (json.load(f).get("talker_config") or {})
            except Exception:
                continue
            if isinstance(tc.get("spk_id"), dict) and tc["spk_id"]:
                spk_id = {str(k): int(v) for k, v in tc["spk_id"].items()}
                if self._adapter["speaker"] not in spk_id:
                    spk_id[self._adapter["speaker"]] = self._adapter["speaker_id"]
            if isinstance(tc.get("spk_is_dialect"), dict):
                dialect = dict(tc["spk_is_dialect"])
            break
        cfg.spk_id.update(spk_id)
        cfg.spk_is_dialect.update(dialect)
        root.config.tts_model_type = "custom_voice"
        root.tts_model_type = "custom_voice"
        root.supported_speakers = list(cfg.spk_id.keys())

        try:
            emb = load_file(os.path.join(adir, "speaker_embedding.safetensors"))
        except Exception as e:
            self.unload_adapter()
            raise ValueError(f"speaker_embedding.safetensors 无法解析: {e}")
        vec = emb.get("target_speaker_embedding")
        if vec is None:
            vec = emb.get("speaker_embedding")
        if vec is None:
            self.unload_adapter()
            raise ValueError("speaker_embedding.safetensors 缺少 speaker_embedding")
        weight = talker.model.codec_embedding.weight
        sid = int(self._adapter["speaker_id"])
        if sid >= weight.shape[0] or vec.numel() != weight.shape[1]:
            self.unload_adapter()
            raise ValueError(f"speaker embedding 与模型不匹配: id={sid}")
        self._saved["emb_row"] = weight.data[sid].clone()
        with torch.no_grad():
            weight.data[sid] = vec.reshape(-1).to(
                device=weight.device, dtype=weight.dtype)
        return self.adapter_info()

    def unload_adapter(self) -> None:
        if not self._peft:
            self._peft = None
            self._adapter = None
            return
        try:
            root = self._root
            if self._orig_talker is not None:
                root.talker = self._orig_talker
            if self._orig_clone_model is not None:
                self._clone.model = self._orig_clone_model
            saved = self._saved or {}
            cfg = root.config.talker_config
            if "spk_id" in saved:
                cfg.spk_id.clear()
                cfg.spk_id.update(saved["spk_id"])
            if "dialect" in saved:
                cfg.spk_is_dialect.clear()
                cfg.spk_is_dialect.update(saved["dialect"])
            if "tts_type" in saved:
                root.tts_model_type = saved["tts_type"]
            if "config_type" in saved:
                root.config.tts_model_type = saved["config_type"]
            if "supported" in saved:
                root.supported_speakers = saved["supported"]
            if "emb_row" in saved and self._adapter:
                tid = int(self._adapter["speaker_id"])
                w = root.talker.model.codec_embedding.weight
                if tid < w.shape[0]:
                    w.data[tid] = saved["emb_row"]
        finally:
            self._peft = None
            self._adapter = None
            self._root = None
            self._orig_talker = None
            self._orig_clone_model = None
            self._saved = {}

    def _apply_scale(self) -> None:
        if not self._peft or not self._adapter:
            return
        from peft.tuners.lora import LoraLayer
        names = self._peft.active_adapter
        names = list(names) if isinstance(names, (list, tuple)) else [names]
        for m in self._peft.modules():
            if isinstance(m, LoraLayer):
                for n in names:
                    if n in getattr(m, "scaling", {}):
                        m.set_scale(n, self._adapter["scale"])

    def speak_adapter(self, text, language, max_new_tokens=4096):
        if not self._peft or not self._adapter:
            raise ValueError("adapter 未加载")
        root = self._root
        root.config.tts_model_type = "custom_voice"
        root.tts_model_type = "custom_voice"
        wavs, sr = self._clone.generate_custom_voice(
            text=text, language=language,
            speaker=self._adapter["speaker"],
            non_streaming_mode=True,
            max_new_tokens=int(max_new_tokens))
        return self._first(wavs), sr

    @staticmethod
    def _file_sha256(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def _clone_prompt(self, ref_audio_path, ref_text, x_vector_only_mode):
        """按参考音频内容哈希缓存 clone prompt；LRU 限制条数，避免内存膨胀。"""
        ref_text = ref_text or ""
        if len(ref_text) > 2000:
            raise ValueError("ref_text 不能超过 2000 字")
        key = (self._file_sha256(ref_audio_path), ref_text,
               bool(x_vector_only_mode))
        prompt = self._clone_prompts.get(key)
        if prompt is not None:
            self._clone_prompts.move_to_end(key)
            return prompt
        import soundfile as sf
        audio, sr = sf.read(ref_audio_path)
        try:
            prompt = self._clone.create_voice_clone_prompt(
                ref_audio=(audio, sr), ref_text=ref_text or None,
                x_vector_only_mode=x_vector_only_mode)
        except TypeError:
            # 兼容不同 qwen-tts 版本的签名
            prompt = self._clone.create_voice_clone_prompt(
                ref_audio=(audio, sr), ref_text=ref_text or None)
        self._clone_prompts[key] = prompt
        while len(self._clone_prompts) > self._clone_cache_max:
            self._clone_prompts.popitem(last=False)
        return prompt

    def speak_custom_batch(self, texts, language, speakers, instructs,
                           max_new_tokens=2048):
        n = len(texts)
        langs = language if isinstance(language, (list, tuple)) else [language] * n
        wavs, sr = self._custom.generate_custom_voice(
            text=list(texts), language=list(langs), speaker=list(speakers),
            instruct=list(instructs), non_streaming_mode=True,
            max_new_tokens=max_new_tokens)
        return wavs, sr

    def speak_clone_batch(self, texts, language, ref_audio_path, ref_text,
                          x_vector_only_mode, max_new_tokens=2048):
        prompt = self._clone_prompt(ref_audio_path, ref_text,
                                    x_vector_only_mode)
        if self._peft is None:
            wavs, sr = self._clone.generate_voice_clone(
                text=list(texts), voice_clone_prompt=prompt,
                non_streaming_mode=True, max_new_tokens=max_new_tokens)
            return wavs, sr
        root = self._root
        saved = root.tts_model_type
        root.tts_model_type = "base"
        try:
            with self._peft.disable_adapter():
                wavs, sr = self._clone.generate_voice_clone(
                    text=list(texts), voice_clone_prompt=prompt,
                    non_streaming_mode=True, max_new_tokens=max_new_tokens)
        finally:
            root.tts_model_type = saved
        return wavs, sr


def create_engine(fake: bool, paths: dict,
                  devices: tuple[str, str, str] = ("cuda:0", "cuda:0", "cuda:1")
                  ) -> BaseEngine:
    if fake:
        return FakeEngine()
    return QwenEngine(paths["custom"], paths["design"], paths["clone"], devices)

