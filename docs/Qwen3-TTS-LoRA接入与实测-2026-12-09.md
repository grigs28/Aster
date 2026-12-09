# Qwen3-TTS LoRA 接入与实测

日期：2026-12-09  
版本：ImageHub 1.21.0  
范围：TTS 网关 `192.168.0.70:5576` 的 `qwen3-tts` LoRA adapter；BFF `tts_service` 的 PEFT 加载与 speaker embedding。

## 一、结论

- Qwen3-TTS 的 LoRA 只作用于 **Base（clone）子模型**；
- adapter 格式：**PEFT** + `speaker_embedding.safetensors` + 可选 `tts_config.json`；
- 已实测公开 1.7B adapter：上传、列表、预热、合成、卸载、删除、409/404 全部通过；
- CustomVoice / VoiceDesign 不受 adapter 影响；
- 加载 adapter 后，Base 克隆会自动关闭 LoRA，仍按原参考音频克隆；
- ACL、写 Key、审计口径与 VoxCPM2 一致。

实测（RTX 3090，yuna 1.7B adapter，rank 16 / alpha 32 / scale 0.3）：

```text
上传：200，source=peft，wrap=talker
首次 adapter 合成：总耗时 19.6s（含 TTS 加载 + adapter 加载），
                 推理 elapsed 7.35s，音频 2.8s / 24kHz
第二次 adapter 合成：音频 2.16s
Base 克隆（adapter 已加载）：200
Base 克隆（adapter 卸载后）：200
CustomVoice：200
删除使用中 adapter：409
卸载后立即删除：200
再次删除：404
```

## 二、为什么 PEFT 需要 speaker embedding

Qwen3-TTS 的 Base 模型本身是“参考音频克隆”模型；LoRA 微调把目标说话人的音色写进了：

- `adapter_model.safetensors`：LoRA 权重；
- `speaker_embedding.safetensors`：目标说话人向量；
- `tts_config.json`：`talker_config.spk_id` 映射（如 `yuna: 3000`）。

推理时必须：

1. 用 PEFT 把 adapter 注入模型；
2. 把 `tts_model_type` 切到 `custom_voice`；
3. 把 speaker embedding 写入 `codec_embedding.weight[spk_id]`；
4. 调 `generate_custom_voice(speaker=...)`。

因此不能只上传一个 `adapter_model.safetensors`。

## 三、架构

```text
客户端
  └── TTS 网关 :5576
        ├── /api/lora/*          adapter 注册、ACL、上传/删除
        └── qwen3-tts 代理 worker :5940/5941
              └── BFF :5569
                    ├── /api/tts/adapter/load|unload|status（管理员）
                    ├── /api/tts/adapter_speak（管理员）
                    └── tts_service worker :5570/5571
                          └── QwenEngine
                                ├── CustomVoice 模型（不受影响）
                                ├── VoiceDesign 模型（不受影响）
                                └── Base 模型 + PEFT adapter
```

要点：

- adapter 状态在 **BFF TTS 服务**内，不在代理 worker；
- 网关只负责注册、ACL、鉴权与转发；
- BFF 把 adapter 加载到所有 TTS worker；
- 每次 adapter 请求会确保目标 worker 已加载对应 adapter；
- 同一时刻每个 worker 只保留一个 adapter，切换时先卸载再加载；
- 有生成请求在途时切换 adapter 返回 409。

## 四、依赖

```bash
/opt/conda3/envs/qwen-tts/bin/pip install peft==0.22.0
```

- qwen-tts 环境：`peft 0.22.0`，`transformers 4.57.3`；
- peft 0.22 对 transformers < 5.6 有弃用警告，实测不影响；
- `safetensors` 已随 transformers 安装。

## 五、存储

```text
/opt/models/Qwen3-TTS-lora/<adapter_id>/
  adapter_model.safetensors
  adapter_config.json
  speaker_embedding.safetensors
  tts_config.json        # 可选
  meta.json
```

`meta.json`：

```json
{
  "id": "yuna",
  "base": "qwen3-tts",
  "source": "peft",
  "speaker": "yuna",
  "speaker_id": 3000,
  "lora_scale": 0.3,
  "wrap": "talker",
  "owner": "service:voicehub",
  "visibility": "public",
  "sha256": "...",
  "size": 77001600,
  "created": 1796808957.5
}
```

`wrap` 由 adapter key 前缀自动判断：

- `base_model.model.talker.*` → `model`（PEFT 包整模型）；
- 其它（如 `base_model.model.model.*`、`base_model.model.code_predictor.*`）→ `talker`。

## 六、API

### 1. 列表

```bash
curl -H 'X-Api-Key: ih-...' \
  'http://192.168.0.70:5576/api/lora?model=qwen3-tts'
```

只返回当前 Key 可见的 adapter；字段含 `owner`、`visibility`、`owned`。

### 2. 上传

```bash
curl -X POST http://192.168.0.70:5576/api/lora/upload \
  -H 'X-LoRA-Key: <LORA_WRITE_KEY>' \
  -F model=qwen3-tts \
  -F adapter_id=yuna \
  -F owner=service:voicehub \
  -F visibility=public \
  -F lora_scale=0.3 \
  -F file=@adapter_model.safetensors \
  -F config=@adapter_config.json \
  -F speaker_embedding=@speaker_embedding.safetensors \
  -F tts_config=@tts_config.json
```

校验：

- `adapter_config.json` 必须是 PEFT `LORA`，不支持 `modules_to_save`；
- rank 1~256，alpha > 0；
- `base_model_name_or_path` 为空或包含 `qwen3-tts`；
- `speaker_embedding` 必须是 1 维，长度 1024 或 2048；
- `speaker_id` 0~3071；
- 已存在默认 409，`overwrite=true` 才覆盖；使用中不允许覆盖。

### 3. 预热 / 卸载 / 状态

```bash
curl -X POST http://127.0.0.1:5576/api/lora/preload \
  -H 'X-LoRA-Key: <LORA_WRITE_KEY>' -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts","adapter_id":"yuna"}'

curl -X POST http://127.0.0.1:5576/api/lora/unload \
  -H 'X-LoRA-Key: <LORA_WRITE_KEY>' -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts","adapter_id":"yuna"}'

curl -H 'X-Api-Key: ih-...' \
  'http://127.0.0.1:5576/api/lora/status?model=qwen3-tts'
```

### 4. 合成

```bash
curl -X POST http://192.168.0.70:5576/api/speak \
  -H 'X-Api-Key: ih-...' -H 'Content-Type: application/json' \
  -d '{
    "model":"qwen3-tts",
    "adapter_id":"yuna",
    "text":"こんにちは、今日はいい天気ですね。",
    "language":"Japanese"
  }' -o out.wav
```

- 不能同时传 `voice_id` 或 `instruct`；
- 返回头：`X-LoRA-Adapter`、`X-Audio-Seconds`、`X-RTF`；
- adapter 未加载时请求会按需加载（首次较慢）。

### 5. 删除

```bash
curl -X DELETE \
  'http://127.0.0.1:5576/api/lora/yuna?model=qwen3-tts' \
  -H 'X-LoRA-Key: <LORA_WRITE_KEY>'
```

使用中 409；先 `/api/lora/unload` 再删除。

## 七、ACL 与鉴权

- 列表、合成：普通 `X-Api-Key`，按 `visibility/owner` 过滤；
- 上传、删除、preload、unload：`X-LoRA-Key: <LORA_WRITE_KEY>`；
- 普通 Key / admin Key 不能写 adapter；
- VoiceHub 服务端可用 `X-LoRA-Key` + `X-Principal: service:voicehub` 代理用户身份；
- `private`：仅 owner + admin；`public`：所有有效 Key；
- 无权使用返回 404，不暴露存在性。

## 八、能力标记

`GET /api/models`：

```json
"qwen3-tts": {
  "capabilities": {
    "preset": true, "clone": true, "design": true, "style": false,
    "lora": false,
    "lora_peft": true
  }
}
```

- `lora=false` 是刻意的兼容标记：VoiceHub 现有 LoRA 上传流程只发送单文件，
  不兼容 Qwen3-TTS 的 `speaker_embedding`；
- 新流程应判断 `lora_peft=true`，并上传 4 个文件；
- VoxCPM2 仍为 `lora=true`。

## 九、行为说明

1. **只影响 Base**
   - adapter 注入 clone 变体；
   - CustomVoice / VoiceDesign 保持原模型。

2. **Base 克隆自动绕过 adapter**
   - `speak_clone` 在 adapter 已加载时临时 `disable_adapter()`，
     并把 `tts_model_type` 切回 `base`；
   - 生成结束恢复。

3. **切换成本**
   - 同一 worker 切换 adapter 需要卸载再加载（PEFT 权重约 77MB）；
   - 实测加载 < 1s（不含首次 TTS 启动）；
   - 有生成在途返回 409。

4. **多 worker**
   - BFF 有 2 个 TTS worker，adapter 按需加载到被选中的那个；
   - `/api/tts/adapter/load` 会显式加载到所有 worker；
   - `/api/tts/status` 返回每个 worker 的 adapter。

5. **显存**
   - adapter 只增加约 77MB（rank 16）；
   - 不影响 Base 模型显存占用。

6. **网关重启接管**
   - 网关启动时会探测 BFF `/api/tts/status`；
   - 若 qwen3-tts 仍驻留，会把 `resident` 设为 `qwen3-tts`；
   - 下一个其它模型的请求会先卸载 BFF TTS，避免显存被“看不见”的模型占用；
   - 删除/覆盖前直接查 BFF 状态，不依赖代理 worker 的 5s health 缓存。

## 十、限制

- 只支持 Qwen3-TTS 1.7B Base 变体的 PEFT LoRA；
- 需要 `speaker_embedding.safetensors`，缺省无法使用；
- 单个 adapter 的 `lora_scale` 固定在 `meta.json`，暂不支持单请求覆盖；
- 不支持 `modules_to_save`、DoRA、LoRA 合并导出；
- adapter 是 BFF 级全局状态，不做 worker 级预留；
- 暂无 UI 管理入口，只能用 HTTP；
- VoiceHub 侧尚未适配 `lora_peft` 上传流程。

## 十一、实测记录

```text
2026-12-09  adapter: newtype-2038/qwen3-tts-yuna-lora
  rank 16 / alpha 32 / scale 0.3 / wrap=talker
  speaker_id 3000

上传：200
列表：yuna 可见
预热：200（worker 5940）
首次合成：
  HTTP 200
  X-LoRA-Adapter: yuna
  X-Audio-Seconds: 2.8
  X-Elapsed: 7.35
  X-Sample-Rate: 24000
第二次合成：2.16s 音频
Base 克隆（adapter 加载中）：200
Base 克隆（adapter 卸载后）：200
CustomVoice：200
私有 adapter：
  普通用户 Key 列表不可见
  普通用户 Key 合成 404
  service:test + X-LoRA-Key 可见且可合成
删除：
  使用中 409
  卸载后立即删除 200
  再次删除 404
```

回归：VoxCPM2 `fdspeech` 未受影响。

## 十二、后续

1. VoiceHub 适配 `lora_peft`（多文件上传、speaker 选择）；
2. 单请求 `lora_scale`；
3. UI 管理入口；
4. 多 adapter 常驻与热切换（PEFT `load_adapter` / `set_adapter`）；
5. adapter 配额、审核、版本回滚。
