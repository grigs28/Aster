# TTS 多模型 API 调用说明

最后更新：2026-12-14

## 0. 接口速查（客户端只看这一节）

### 0.1 唯一地址

```text
BASE = https://192.168.0.50:8443/api/tts/gw
```

下文所有路径都拼在 `BASE` 后面。客户端只需要这一个地址，不要使用其它内网地址或端口。

鉴权：

```text
X-Api-Key: ih-...
```

- Key 在 ImageHub 管理页「API Key」生成或查看，必须 `enabled=1`；
- 普通 Key 可以合成/克隆/设计/查询；`api/load`、`api/unload` 需要 admin Key；
- LoRA preload/unload/upload/delete 是内部运维操作，网关只认 `X-Lora-Key`；
  中心转发会剥离该头，即使使用 admin Key 也不能经 `50:8443` 调用。未配置
  `LORA_WRITE_KEY` 时网关返回 503。客户端只能查询并使用服务端已预置的 adapter；
- 合成成功返回 `audio/wav` 二进制；失败返回 JSON，可能是 `{"detail":"..."}`，
  队列类错误为 `{"error":"...","message":"..."}`（还带有队列详情），HTTP 状态码 4xx/5xx。

### 0.2 接口表

| 方法 | 路径（拼在 BASE 后） | 用途 | Key |
|---|---|---|---|
| GET | `/api/models` | 模型列表、能力、采样率、是否已配置 | 普通 |
| POST | `/api/speak` | 合成语音，返回 WAV | 普通 |
| POST | `/api/voices/clone` | 上传参考音频注册克隆音色 | 普通 |
| POST | `/api/voices/design` | 文字描述生成音色 | 普通 |
| GET | `/api/voices` | 已注册音色列表 | 普通 |
| GET | `/api/pronunciation/capabilities` | 各模型拼音能力 | 普通 |
| GET | `/api/queue` | 队列状态 | 普通 |
| GET | `/api/status/detail` | 服务/模型状态 | 普通 |
| POST | `/api/load` | 预加载模型 | **admin** |
| POST | `/api/unload` | 卸载模型 | **admin** |
| GET | `/api/lora` | adapter 列表 | 普通 |
| POST | `/api/lora/preload` | 预加载 adapter | **内部：`X-Lora-Key`，中心外不可直接调用** |
| POST | `/api/lora/unload` | 卸载 adapter | **内部：`X-Lora-Key`，中心外不可直接调用** |

### 0.3 第一步：查模型

```bash
curl -s https://192.168.0.50:8443/api/tts/gw/api/models \
  -H 'X-Api-Key: ih-...'
```

返回（节选）：

```json
{
  "ok": true,
  "models": {
    "qwen3-tts": {
      "capabilities": {"preset": true, "clone": true, "design": true,
                       "style": false, "lora": false, "lora_peft": true},
      "sample_rate": 24000,
      "configured": 1,
      "running": 0
    },
    "cosyvoice3": {
      "capabilities": {"preset": false, "clone": true, "design": true,
                       "style": true, "lora": false, "lora_peft": false},
      "sample_rate": 24000,
      "configured": 4,
      "running": 0
    }
  }
}
```

字段含义：

- `capabilities.preset`：支持 `speaker` 预置音色；
- `capabilities.clone`：支持 `voice_id` 克隆；
- `capabilities.design`：支持 `instruct`/`description` 设计音色；
- `capabilities.style`：支持情绪/风格 `instruct`；
- `capabilities.lora`：支持原生 LoRA 单文件；`lora_peft`：支持 PEFT adapter（Qwen）；
- `configured`：已配置的实例数；`/api/models` 不返回未配置的模型；
- `sample_rate`：输出采样率。

只调用 `/api/models` 返回的模型；未返回的模型表示当前不可用，不要调用。

### 0.4 合成：POST /api/speak

请求头：

```text
X-Api-Key: ih-...
Content-Type: application/json
```

请求体字段：

| 字段 | 必填 | 说明 |
|---|---|---|
| `model` | 是 | 模型 ID，来自 `/api/models`，且 `configured > 0` |
| `text` | 是 | 合成文本；上限：通用 20000 字，qwen3-tts 2000 字，voxcpm2 5000 字 |
| `language` | 否 | `auto` / `chinese` / `english` / `French` … |
| `speaker` | 否 | 预置音色，仅 qwen3-tts：`Vivian`、`Serena`、`Uncle_Fu`、`Dylan`、`Eric`、`Ryan`、`Aiden`、`Ono_Anna`、`Sohee` |
| `voice_id` | 否 | 克隆音色 ID，`/api/voices/clone` 返回 |
| `instruct` | 否 | 设计/风格指令；qwen3-tts 为设计（与 `voice_id` 互斥），cosyvoice3/indextts2 为情绪/风格，可与 `voice_id` 同用 |
| `tts_text` | 否 | 按模型给出的实际读法，如 `{"indextts2-5":"银<行|HANG2>行<长|ZHANG3>来了。"}` |
| `pronunciations` | 否 | 拼音数组 `[{"text":"行","pinyin":"HANG2","occurrence":1}]`，最多 512 条 |
| `adapter_id` | 否 | LoRA adapter ID（`capabilities.lora=true` 或 `lora_peft=true`） |
| `speed` | 否 | 语速，cosyvoice3 |
| `emo_alpha` | 否 | 情感强度，默认 1.0，indextts2 系列；`emo_audio` 已禁用，请使用 `voice_id` 或 `instruct` |

示例（Qwen 预置音色）：

```bash
curl -s -D headers.txt -o out.wav \
  -X POST https://192.168.0.50:8443/api/tts/gw/api/speak \
  -H 'X-Api-Key: ih-...' \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts","text":"你好，这是语音测试。","language":"chinese","speaker":"Vivian"}'
```

成功响应：

```text
HTTP/1.1 200 OK
Content-Type: audio/wav
X-Audio-Seconds: 3.04
X-Elapsed: 4.05
X-RTF: 1.33
X-Sample-Rate: 24000
X-Pronunciation-Mode: homophone_only
X-Pronunciation-Applied: 0

<WAV 二进制>
```

注意：`X-Sample-Rate` 按模型返回，不保证所有模型都有；`X-Elapsed` 不包含中心等待、排队和模型加载时间。

失败响应：

```json
{"detail": "qwen3-tts 加载失败（显存不足或服务异常）"}
```

### 0.5 克隆音色：POST /api/voices/clone

`multipart/form-data`：

| 字段 | 必填 | 说明 |
|---|---|---|
| `model` | 是 | 音色要用于哪个模型 |
| `file` | 是 | 参考音频（wav，≤ 20MB，建议 3~10 秒） |
| `name` | 否 | 音色名称，最长 256 字符 |
| `ref_text` | 按模型 | 参考音频对应文字，最长 2000 字；是否可省略见下表 |

`ref_text` 不能笼统视为可选：

| 模型 | 要求 |
|---|---|
| qwen3-tts（本网关注册路径） | 必填；若要使用 x-vector-only，请走 ImageHub 原生克隆接口并显式设置 `x_vector_only_mode=true` |
| breeze-tts | 纯克隆时必填；使用 `voice_id + instruct` 做 direction 时按设计/风格流程处理 |
| fish-s2-pro | 必填 |
| gpt-sovits | 必填，参考音频必须为 3~10 秒 |
| 其它支持克隆的模型 | 按 worker 返回的 400 提示补齐；不要把空 `ref_text` 当作通用保证 |

```bash
curl -s -X POST https://192.168.0.50:8443/api/tts/gw/api/voices/clone \
  -H 'X-Api-Key: ih-...' \
  -F 'model=qwen3-tts' \
  -F 'file=@ref.wav' \
  -F 'name=我的音色' \
  -F 'ref_text=参考音频的文字'
```

返回：

```json
{"ok": true, "id": "v_xxx", "duration": 6.1}
```

之后合成时传 `"voice_id": "v_xxx"`。

### 0.6 设计音色：POST /api/voices/design

```bash
curl -s -X POST https://192.168.0.50:8443/api/tts/gw/api/voices/design \
  -H 'X-Api-Key: ih-...' -H 'Content-Type: application/json' \
  -d '{"model":"cosyvoice3","description":"年轻女性，温柔，语速偏慢","text":"你好，这是设计出来的声音。"}'
```

| 字段 | 必填 | 说明 |
|---|---|---|
| `model` | 是 | 支持 `capabilities.design=true` 的模型 |
| `description` | 是 | 音色描述 |
| `text` | 否 | 试听文本，省略时用服务端默认句 |
| `name` | 否 | 音色名称 |

返回 `{"ok":true,"id":"v_xxx",...}`，后续用 `voice_id` 合成。

### 0.7 其他 ImageHub 接口（不是网关透传）

如果不想走多模型网关，也可以用 ImageHub 自己的 OpenAI 兼容接口：

```bash
curl -s -o out.wav https://192.168.0.50:8443/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"你好","voice":"Vivian","language":"Chinese","response_format":"wav","apikey":"ih-..."}'
```

- `POST /v1/audio/speech`：单个 qwen 语音，`apikey` 放请求体，`input` ≤2000 字；
- `POST /api/tts/speak`：`variant` 仅 `custom` / `design`，`text` ≤2000 字；
- `POST /api/tts/batch`：**仅 Qwen3-TTS**，批量合成并返回 ZIP（`manifest.json` + `audio/*.wav`）。
  - `items` 最多 200 条；每条 `id` 必填且唯一，`variant` 仅 `custom` / `clone` / `design`，单条 `text` ≤8000 字；
  - 默认 `max_batch_tokens=12000`、`max_batch_items=3`，可按生成预算调低；
  - **HTTP 200 的 ZIP 仍可能包含逐条失败**，必须检查 `manifest.json` 中每项的 `error`（以及批次汇总 `errors`），不能仅凭 HTTP 200 判断全部成功。

### 0.8 错误码

| HTTP | 含义 | 处理 |
|---|---|---|
| 400/422 | 参数错误：model 不在列表、text 为空/超长、body 非 JSON | 按 `detail` 修正请求 |
| 401 | 没带 Key / Key 无效 | 加 `X-Api-Key` |
| 403 | 普通 Key 调了 admin 接口，或 LoRA 写操作未提供合法内部凭据 | load/unload 用 admin Key；LoRA 写操作不要经中心调用 |
| 404 | 路径不在白名单，或音色/adapter 不存在 | 检查路径和资源 ID |
| 409 | 模型未配置并发、卸载/adapter 冲突 | 先修正配置或等待冲突操作结束 |
| 413 | 中心请求体超过 32MB | 减小文本/参考音频或分批上传 |
| 429 | 队列满 | 降低并发或重试 |
| 503 | 模型加载失败或资源等待超时 | 稍后重试 |
| 501 | 该模型不支持此功能（如 design） | 换支持该能力的模型 |
| 504 | 排队或推理超时 | 减少文本或稍后重试 |

### 0.9 给 AI/程序的调用规则

1. 先 `GET /api/models`，只从 `configured > 0` 的模型里选；
2. 调 `POST /api/speak`，必须带 `model` + `text`；
3. 用 `capabilities` 决定传 `speaker` / `voice_id` / `instruct`：
   - preset → `speaker`
   - clone → `voice_id`
   - design/style → `instruct`
4. 同一时间只驻留一个模型（同一模型可多实例并发），切换模型会有加载时间；
5. 不要在客户端调用 `/api/load`、`/api/unload`（admin 操作，服务端自动处理）；
6. 响应是 WAV 字节流，按 `Content-Type: audio/wav` 保存即可。

### 0.10 机器可读摘要

```json
{
  "base_url": "https://192.168.0.50:8443/api/tts/gw",
  "auth": {"header": "X-Api-Key", "required": true},
  "endpoints": {
    "models": {"method": "GET", "path": "/api/models"},
    "speak": {
      "method": "POST", "path": "/api/speak",
      "content_type": "application/json",
      "required": ["model", "text"],
      "optional": ["language", "speaker", "voice_id", "instruct",
                   "tts_text", "pronunciations", "adapter_id"],
      "response": "audio/wav"
    },
    "clone": {
      "method": "POST", "path": "/api/voices/clone",
      "content_type": "multipart/form-data",
      "required": ["model", "file"],
      "optional": ["name"],
      "conditional": {"ref_text": "是否必填按模型而定，见 §0.5"},
      "response": {"ok": true, "id": "v_xxx"}
    },
    "design": {
      "method": "POST", "path": "/api/voices/design",
      "content_type": "application/json",
      "required": ["model", "description"], "optional": ["text", "name"],
      "response": {"ok": true, "id": "v_xxx"}
    },
    "voices": {"method": "GET", "path": "/api/voices"},
    "pronunciation": {"method": "GET", "path": "/api/pronunciation/capabilities"},
    "queue": {"method": "GET", "path": "/api/queue"},
    "status": {"method": "GET", "path": "/api/status/detail"}
  },
  "error_format": {
    "generic": {"detail": "string"},
    "queue": {"error": "string", "message": "string"}
  },
  "success_headers": {
    "usual": ["X-Audio-Seconds", "X-Elapsed", "X-RTF",
              "X-Pronunciation-Mode", "X-Pronunciation-Applied"],
    "conditional": ["X-Sample-Rate", "X-Model-Requested", "X-Model-Used"]
  },
  "notes": ["X-Elapsed 不含中心等待/排队/加载", "HTTP 200 ZIP 也需检查 manifest 逐条错误"]
}
```

## 1. 调用流程（客户端视角）

1. `GET /api/models` 拿模型列表；
2. 只选 `configured > 0` 的模型；
3. `POST /api/speak` 传 `model` + `text`（需要音色时加 `speaker`/`voice_id`/`instruct`）；
4. 把 `audio/wav` 响应保存为文件。

模型加载、切换、排队、显存互斥都由服务端自动处理。客户端不需要调用
`/api/load`、`/api/unload`，也不需要知道任何内部端口。

## 2. 模型对比（RTX 3090 24GB 实测）

| 模型 | 参数量 | 加载显存 | 280 字 RTF | 2841 字 RTF | 2841 字耗时 | 24G 可跑 |
|---|---:|---:|---:|---:|---:|---:|
| **cosyvoice3** | 0.5B | 3.8G | 0.371 | 0.379 | 239s | 5 个 |
| **indextts2** | 1.5B | 8.1G | 0.713 | 0.696 | 377s | 2 个 |
| **indextts2-5** | 0.8B bf16 | 实测约 8G | 官方 0.20~0.29 | — | — | 2 个（22.05kHz） |
| **breeze-tts** | 3B bf16 | 实测约 8.7~8.9G | 官方 0.32（H100 fast） | — | — | 2 个（24kHz，权重非商用） |
| **gpt-sovits** | V5 bf16 | 实测约 2.5G | 实测 RTF 1.32（3090） | — | — | 3 个（48kHz，MIT） |
| **voxcpm2** | 2B bf16 | 实测约 5.4~6.0G | 实测 RTF 0.79~0.88（3090） | — | — | 2 个（48kHz，Apache-2.0） |
| **fish-s2-pro** | 4.56B bf16 | 实测约 20.1G | 实测 RTF 1.15~1.28（3090）；官方 0.195（H200） | — | — | 1 个（44.1kHz，权重非商用） |
| **moss** | 1.7B | 13.4G | 1.314 | 1.393 | 1367s | 1 个 |
| **moss-vg** | 1.7B | 21.2G | — | — | — | 1 个（独占） |
| **moss15** | 4B bf16（官方包） | 约 20G | 0.417（短句稳态） | — | — | 1 个（audio.cpp，每卡 1） |
| **moss15-8b** | 8B q8_0 | 13.2G | 0.319（短句稳态） | — | — | 1 个 |
| qwen3-tts（现用） | 1.7B×3 | 12.4G | — | 1.180 | 1158s | 1 个 |

RTF = 生成耗时 / 音频时长，越低越快。

**能力矩阵**（`/api/models` 与 `/api/tts/voice_library` 返回 `capabilities`）：

| 模型 | 预置 preset | 设计 design（造音色） | 风格 style（情绪/语气） | 克隆 clone |
|---|---|---|---|---|
| qwen3-tts | ✅ 9 个 speaker | ✅ VoiceDesign | ❌ | ✅ |
| cosyvoice3 | ❌ | ✅ instruct 设计 | ✅ instruct2 | ✅ |
| moss-vg | ❌ | ✅ 音色描述 | ❌ | ⚠️ 设计音色复用，不是普通参考音频克隆 |
| indextts2 | ❌ | ❌ | ✅ emo_text + emo_alpha | ✅ |
| indextts2-5 | ❌ | ❌ | ✅ emo_text + emo_alpha + duration_factor | ✅ |
| breeze-tts | ❌ | ✅ instruction | ✅ instruction（direction） | ✅ voice_id + ref_text |
| voxcpm2 | ❌ | ✅ 描述生成 | ✅ 可控克隆（描述前缀） | ✅ voice_id；带 ref_text 为极致克隆 |
| fish-s2-pro | ❌ | ❌ | ✅ 行内 [tag] | ✅ voice_id + ref_text |
| gpt-sovits | ❌ | ❌ | ❌（仅语速） | ✅ voice_id + ref_text |
| moss / moss15 系列 | ❌ | ❌ | ❌ | ✅ |

MOSS-VG 的 worker 只读取音色 `description`，不读取参考音频，因此表中的“设计音色复用”不能按普通参考音频克隆理解；无描述/instruct 时会返回 400。

GPT-SoVITS V5 的接入、参考音频限制与字典实测见 `docs/GPT-SoVITS-V5接入与字典测试-2026-12-08.md`；其发音控制为 `homophone_only`，需用 `tts_text` 传同音字。

VoxCPM2 的安装、显存/RTF 实测与 API 示例见 `docs/VoxCPM2接入与实测-2026-12-08.md`；其发音控制为 `homophone_only`。

`design` 和 `style` 是两种不同能力：Qwen 的 `instruct` 是造音色（与 `voice_id` 互斥，同时传返回 400）；CosyVoice3 / IndexTTS2 的 `instruct` 是情绪/风格，可与 `voice_id` 同时使用。

**Qwen 三个子模型的路由**（同一服务内同时驻留）：

| 请求字段 | 子模型 |
|---|---|
| `speaker`（无 instruct/voice_id） | CustomVoice 预置 |
| `instruct`（无 voice_id） | VoiceDesign 造音色 |
| `voice_id`（无 instruct） | Base 克隆 |
| `voice_id` + `instruct` | 400（互斥） |
| `speaker` + voice_id/instruct | speaker 忽略 |

## 3. 接口

### 3.0 通用契约（详细参数）

**入口**（客户端只需要 `50:8443`）：

| 调用方 | 地址 | 说明 |
|---|---|---|
| **VoiceHub / 其他系统** | `https://192.168.0.50:8443/api/tts/gw/*` | 网关原样透传；**外部推荐入口** |
| ImageHub 自己的接口 | `https://192.168.0.50:8443/api/tts/*`、`/v1/audio/speech` | qwen 的 variant/speaker 那套业务接口 |

- 资源调度由服务端自动处理，客户端无需关心。
- 所有模型共用一个 `model` 参数；`/api/models` 只列设置页启用的模型并带 `capabilities`。
- `/api/speak` 在模型未加载时自动拉起并加载；同一张卡同时只驻留一个模型，切换会卸载其他模型。
- 合成为 WAV 二进制，元数据在响应头（`X-Audio-Seconds`/`X-Elapsed`/`X-RTF`，`X-Sample-Rate` 按模型返回）；
  `X-Elapsed` 不含中心等待、排队和加载时间。错误可能是 `{"detail":"..."}`，队列错误也可能是
  `{"error":"...","message":"..."}`；排队上限/超时返回 429/504，客户端按状态码和实际错误体重试。
- 模型之间的差异**只写在各自小节**，通用契约不再重复：

| 差异项 | 位置 |
|---|---|
| 合成参数与适用模型 | §3.4 参数表 |
| 发音控制（拼音/音素） | §3.4.1 |
| 克隆音色 | §3.5 |
| 设计音色 / 风格 | §3.6，模型专属格式见 §3.6.1–§3.6.3 |
| 能力矩阵（preset/design/style/clone） | §2 |
| 显存/RTF/并发 | §2 |

### 3.0.1 鉴权

所有接口复用 **ImageHub 的 API Key**（管理页「API Key」里生成，`enabled=1` 有效）。
外部统一走中心透传，Key 放 `X-Api-Key`（也兼容 `?apikey=` / Bearer）：

```bash
curl -H 'X-Api-Key: ih-...' https://192.168.0.50:8443/api/tts/gw/api/models
```

服务端先校验 Key，再按角色分级：

| 接口 | 要求 |
|---|---|
| `POST /api/speak`、`GET /api/models`、`GET /api/voices`、`/api/voices/clone`、`/api/voices/design`、`/api/pronunciation/*`、`/api/queue`、`/api/status/detail` | 任意有效 Key（user） |
| `POST /api/load`、`/api/unload` | **admin** Key |
| LoRA preload/unload/upload/delete | 内部 `X-Lora-Key`；中心外不可直接调用，未配置时返回 503 |

`/api/speak` 在模型未加载时会**自动拉起并加载**，外部程序（VoiceHub 等）无需调用 `/api/load`。

### 3.1 健康检查

客户端用 `/api/models` 判断模型是否可用：

```bash
curl -s https://192.168.0.50:8443/api/tts/gw/api/models \
  -H 'X-Api-Key: ih-...'
```

看 `configured`（是否启用）和 `running`（是否已加载）。网关的 `/health` 是内部路径，
不在透传白名单里，客户端不用访问。

### 3.2 模型列表

```bash
curl -H 'X-Api-Key: ih-...' https://192.168.0.50:8443/api/tts/gw/api/models
```

返回设置页启用的模型（未勾选 GPU / 未配置 worker 的不返回）、每个 worker 的运行/加载状态与能力：

```json
{
  "ok": true,
  "models": {
    "cosyvoice3": {
      "desc": "...", "sample_rate": 24000,
      "capabilities": {"preset": false, "clone": true, "design": true},
      "configured": 4, "running": 0, "workers": [...]
    }
  }
}
```

OpenAI 风格的 `/v1/models` 网关内部可用，但**不在透传白名单**；客户端统一用
`/api/models`。

### 3.2.1 状态详情（供监控面板）

```bash
curl -H 'X-Api-Key: ih-...' https://192.168.0.50:8443/api/tts/gw/api/status/detail
```

须带 `X-Api-Key`（或 `Authorization: Bearer`）；model-status 面板在服务配置里填 `api_key` 即可。
字段与 ImageHub `/api/status/detail` 一致：`model`（含驻留模型）、`version`、
`boot`/`time`、`live.running/waiting/kv`（运行、排队、GPU 显存占用率）、
`counters.finished.stop/length`（任务 done/interrupted）、`generated`（累计字符）、
`prompt`（累计请求）、`workers`、`queue`（完整队列快照）。统计 30s 缓存。

### 3.3 加载模型（按参数）

```bash
curl -X POST https://192.168.0.50:8443/api/tts/gw/api/load \
  -H 'X-Api-Key: ih-admin-...' \
  -H 'Content-Type: application/json' \
  -d '{"model":"cosyvoice3"}'
```

- `model` 从 `/api/models` 返回的已配置模型中选择，不要写死为 cosyvoice3/indextts2/moss；
- 需要 **admin Key**；未配置并发/worker 的模型返回 409；
- 会先卸载其他已加载模型（24G 卡同时只驻留一个）；
- 成功响应为 `{"ok":true,"workers":N}`，其中 N 是已启动 worker 数；`load_s/mem` 仅是部分 worker 内部字段，不是网关 `/api/load` 的统一响应。

### 3.4 合成语音

```bash
curl -X POST https://192.168.0.50:8443/api/tts/gw/api/speak \
  -H 'X-Api-Key: ih-...' \
  -H 'Content-Type: application/json' \
  -d '{"model":"cosyvoice3","text":"你好，这是测试。","language":"auto"}' \
  -o out.wav
```

参数：

| 字段 | 说明 | 适用模型 |
|---|---|---|
| `model` | 模型 ID（必填；需在设置页启用） | 全部 |
| `text` | 要合成的文本 | 全部 |
| `language` | `auto` / `chinese` / `english` / `French` 等 | 全部 |
| `voice_id` | 克隆音色 ID（/api/voices/clone 返回） | 全部 clone=true 模型（含 qwen3-tts） |
| `speaker` | 预置音色（CustomVoice） | qwen3-tts；`capabilities.preset` 只是布尔能力标记，speaker 名单见 `tts_service/models.py` 或 `/api/tts/voices` |
| `instruct` | 设计/风格指令：qwen3-tts 为 VoiceDesign（造新音色，与 voice_id 互斥，同时传返回 400）；cosyvoice3/indextts2 为风格/情绪，可与 voice_id 同用；breeze-tts 无 voice_id 时为无参考设计，有 voice_id 时为 direction（保留音色改情绪/语速）；voxcpm2 无 voice_id 时为描述设计，有 voice_id 时为可控克隆（描述前缀） | 见能力表 |
| `speed` | 语速 | cosyvoice3 |
| `emo_alpha` | 情感强度，默认 1.0；`emo_audio` 已禁用，请使用 `voice_id` 或 `instruct` | indextts2 / indextts2-5 |
| `max_text_tokens_per_segment` | 分段上限，默认 120 | indextts2 / indextts2-5 |
| `duration_factor` | 时长倍率，默认 1.0 | indextts2-5 |
| `speed_factor` | 语速倍率，默认 1.0，范围 0.25~4 | gpt-sovits |
| `tokens` | 基础 moss 接收但不参与生成；moss15 系列仅限制估算的 `duration_frames`，不代表精确秒数 | moss / moss15 系列 |

默认会写入服务端语音库。若不本次写入，请使用请求头 `X-Store-Library: 0`；
仅传 JSON `"store": false` 不保证关闭。

### 3.4.1 发音控制（发音词典由 VoiceHub 维护，网关只做转换）

能力查询：

```bash
curl -H 'X-Api-Key: ih-...' https://192.168.0.50:8443/api/tts/gw/api/pronunciation/capabilities
# {"indextts2-5":"inline_annotation","indextts2":"mixed_pinyin",
#  "moss15":"mixed_pinyin","moss15-8b":"mixed_pinyin",
#  "cosyvoice3":"homophone_only", ...}
```

`/api/speak` 新增两个可选字段，二选一：

1. **`tts_text`（推荐）**：VoiceHub 直接给出每个模型要读的文本，网关按 `model` 取值：

```json
{"model":"indextts2-5","text":"银行行长来了。","voice_id":"v_xxx",
 "tts_text":{"indextts2-5":"银<行|HANG2>行<长|ZHANG3>来了。",
             "cosyvoice3":"银行航掌来了。"}}
```

2. **`pronunciations`**：网关按模型能力自动转换：

```json
{"model":"indextts2-5","text":"银行行长来了。","voice_id":"v_xxx",
 "pronunciations":[
   {"text":"行","pinyin":"HANG2","occurrence":1},
   {"text":"行","pinyin":"HANG2","occurrence":2},
   {"text":"长","pinyin":"ZHANG3"}]}
```

| 模型 | 模式 | 网关处理 |
|---|---|---|
| indextts2-5 | `inline_annotation` | 单字/词 → `<字|PINYIN>`，只标注命中的字 |
| indextts2 | `mixed_pinyin` | 命中字词替换为大写拼音 token（`HANG2`），不追加原字 |
| moss15 / moss15-8b | `mixed_pinyin` | 替换为小写带调拼音（`hang2 zhang3 `） |
| fish-s2-pro | `fish_phoneme` | 命中字替换为 `<\|phoneme_start\|>hang2<\|phoneme_end\|>` |
| voxcpm2 | `brace_pinyin` | 命中字替换为 `{hang2}`（替换原字） |
| cosyvoice3 / qwen3-tts / breeze-tts / gpt-sovits / moss / moss-vg | `homophone_only` | 不改文本；同音字替换由 VoiceHub 负责，或直接用 `tts_text` |

- UI 模型名后的「拼」徽章表示该模型能直接读拼音：IndexTTS-2.5 用 `<字|PINYIN>`、IndexTTS-2 用大写 token（`HENG4ZAO1`）、MOSS15 用小写带调（`heng4 zao1`）、Fish S2 Pro 用音素标签、VoxCPM2 用 `{hang2}`；其它模型只能走同音字 `tts_text`；
- `occurrence` 从 1 开始，省略表示文本中所有出现；
- 限制：`pronunciations` 最多 512 条，单条 `text` ≤32 字、`pinyin` ≤64 字符；`text` ≤20000 字；
- 响应头：`X-Pronunciation-Mode`（实际模式）、`X-Pronunciation-Applied`（生效条数）；
- 各模型拼音能力的完整实测、未接入原因和建议见 `docs/TTS拼音能力实测-2026-12-08.md`。

预置音色示例（只有 qwen3-tts 有）：

```bash
curl -X POST https://192.168.0.50:8443/api/tts/gw/api/speak \
  -H 'X-Api-Key: ih-...' -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts","text":"你好，这是预置音色。","language":"Chinese","speaker":"Vivian"}' \
  -o preset.wav
```

响应头携带：

- `X-Audio-Seconds`：音频时长
- `X-Elapsed`：生成耗时
- `X-RTF`：实时率
- `X-Sample-Rate`：采样率

### 3.5 克隆音色

```bash
curl -X POST https://192.168.0.50:8443/api/tts/gw/api/voices/clone \
  -H 'X-Api-Key: ih-...' \
  -F 'model=cosyvoice3' -F 'file=@ref.wav' -F 'name=我的音色' -F 'ref_text=参考音频的文字'
# {"ok":true,"id":"v_xxx","duration":6.1,...}
```

之后在 `/api/speak` 里传 `"voice_id": "v_xxx"` 即可用该音色：

```bash
curl -X POST https://192.168.0.50:8443/api/tts/gw/api/speak \
  -H 'X-Api-Key: ih-...' -H 'Content-Type: application/json' \
  -d '{"model":"cosyvoice3","text":"你好，这是克隆音色。","language":"Chinese","voice_id":"v_xxx"}' \
  -o clone.wav
```

- 所有 clone=true 的模型都支持（qwen3-tts 也可，注册时 `model=qwen3-tts`）；
- 网关按 `voice_id` 自动取已注册音色并合成，不需要每次重传参考音频；
- 先查 `GET /api/models` 的 `capabilities.clone` 可确认模型是否支持。

### 3.6 设计音色（文字描述生成声音）

```bash
curl -X POST https://192.168.0.50:8443/api/tts/gw/api/voices/design \
  -H 'X-Api-Key: ih-...' \
  -H 'Content-Type: application/json' \
  -d '{"model":"cosyvoice3","description":"年轻女性，温柔，语速偏慢","text":"你好，这是设计出来的声音。"}'
```

- **qwen3-tts**（VoiceDesign）、**cosyvoice3**（instruct2）、**moss-vg**（MOSS-VoiceGenerator）、**breeze-tts**（instruction，reference-free）和 **voxcpm2**（描述前缀）支持
- `model: "moss-vg"` 时走 MOSS-VoiceGenerator，无需参考音频，纯文字描述生成音色
- `model: "breeze-tts"` 时按 instruction 直接生成新音色（不传 voice_id），无需参考音频；设计/方向默认 `cfg_scale=4.0`
- Breeze 的三种用法：`instruct`（无 voice_id）= 无参考设计；`voice_id + instruct` = direction（保留音色改情绪/语速）；`voice_id + ref_text`（无 instruct）= 纯克隆
- Breeze 支持行内发声标签：英文 `(laugh)` / `(sigh)` / `(cough)`，中文 `[笑]` / `[叹气]` / `[咳嗽]`
- 返回 `id`（即 `voice_id`），后续可直接用
- 不具备设计能力的模型（indextts2 / moss / moss15 系列）收到设计请求时，网关按 `tts_fallback` 改写为可设计模型；没有可用兜底则返回 **501**。发生兜底时客户端必须检查 `X-Model-Requested` 与 `X-Model-Used`，确认实际执行模型，不能假设请求模型未变化

实测（2026-12-08，3090）：Breeze 设计接口 6.4s 生成 2.72s 样本（24kHz）；`voice_id + instruct` 的 direction 带 `[笑]` 标签合成 2.48s；ImageHub `POST /api/tts/voices/design`（`model=breeze-tts`）可保存为设计音色并复用。

### 3.6.1 VoxCPM2（48kHz，设计/克隆/风格）

VoxCPM2 用「文本开头的括号描述」表达设计和风格，网关的 `instruct` 会自动加上括号前缀：

音色设计（无 `voice_id`）：

```json
{"model":"voxcpm2","text":"你好，这是设计测试。","instruct":"年轻女性，声音温柔清澈，语速稍慢"}
```

可控克隆（`voice_id` + `instruct`）：

```json
{"model":"voxcpm2","text":"你好，这是风格控制测试。","voice_id":"v_xxx","instruct":"轻松愉快，语速稍快"}
```

极致克隆（`voice_id` 对应的音色带 `ref_text` 时，worker 自动同时传 prompt + reference）：

```json
{"model":"voxcpm2","text":"你好，这是极致克隆测试。","voice_id":"v_xxx"}
```

- 输出 **48kHz**，参考音频由 worker 规范化为 16kHz 单声道（≤60 秒）；
- 单次文本**硬上限 5000 字**，更长请分段；
- `cfg_value` 默认 2.0，`inference_timesteps` 默认 10；
- 有 `instruct` 时 worker 强制走 reference-only 可控克隆；极致克隆（prompt + 转写）只在无 `instruct` 时使用，避免把括号描述当正文读出来；
- 实测 3090：加载 10.9s、单实例峰值约 5.65GB、RTF 0.79~0.88；2 个/卡。

### 3.6.2 VoxCPM2 LoRA（原生格式）

- 能力：`GET /api/models` 的 `voxcpm2.capabilities.lora=true`；
- adapter 列表：`GET /api/tts/gw/api/lora?model=voxcpm2`；
- 合成：`/api/speak` 传 `adapter_id`，可只传 adapter，不传 `voice_id`/`instruct`；
- 响应头 `X-LoRA-Adapter`；
- LoRA 上传/删除需要 `X-Lora-Key`，不在客户端透传范围；客户端只能使用服务端已预置的 adapter。

### 3.6.3 Qwen3-TTS LoRA（PEFT + speaker embedding）

只作用于 Base（clone）子模型；CustomVoice / VoiceDesign 不受影响。

- 能力：`GET /api/models` 的 `qwen3-tts.capabilities.lora_peft=true`
  （`lora=false` 是兼容旧单文件上传流程的标记）；
- adapter 列表：`GET /api/tts/gw/api/lora?model=qwen3-tts`；
- 预热/卸载属于内部运维：使用 `X-Lora-Key`，**不是 admin Key**。中心会剥离该头，因此不要经 `50:8443` 调用；未配置 `LORA_WRITE_KEY` 时返回 503。客户端只使用已预置 adapter；
- 合成：

```bash
curl -X POST https://192.168.0.50:8443/api/tts/gw/api/speak \
  -H 'X-Api-Key: ih-...' -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts","adapter_id":"yuna",
       "text":"こんにちは、今日はいい天気ですね。","language":"Japanese"}' \
  -o out.wav
```

- `adapter_id` 与 `voice_id` / `instruct` 互斥；
- 响应头 `X-LoRA-Adapter`；
- LoRA 上传/删除需要 `X-Lora-Key`，不在客户端透传范围；客户端只能使用服务端已预置的 adapter。

### 3.7 音色列表 / 删除

```bash
curl -s https://192.168.0.50:8443/api/tts/gw/api/voices \
  -H 'X-Api-Key: ih-...'
```

如果没有模型驻留，可能返回 503；先完成一次合成或预加载再查。

`GET /api/voices` 只返回**当前运行中的首个 worker** 的音色库，不是全模型聚合，也不支持用 `model` 查询切换。没有运行 worker 时可能返回 503；先完成一次合成或预加载再查。

删除音色（`DELETE /api/voices/{id}`）当前未开放，按现有路由返回 **404**。

### 3.9 VoiceHub 客户端接入

VoiceHub 统一走中心：

```text
tts.gateway_url = https://192.168.0.50:8443/api/tts/gw
tts.gateway_key = <ImageHub API Key>
```

VoiceHub 现有路径拼接（`/api/models`、`/api/speak`、`/api/voices/*`）不用改，

| 模式 | 地址 | 模型 | 说明 |
|---|---|---|---|
| `gateway` | `https://192.168.0.50:8443/api/tts/gw` | `qwen3-tts` / `cosyvoice3` / `indextts2` / `moss` 等 | **当前推荐**；单条 `/api/speak` |
| `imagehub` | `https://192.168.0.50:8443` | Qwen3-TTS | 旧接口，`/v1/audio/speech`、`/api/tts/batch` |

注意事项：

- 鉴权头是 `X-Api-Key`；`api/load`、`api/unload` 需要 admin Key，LoRA 写操作则只认内部
  `X-Lora-Key`，中心会剥离该头，不能按 admin Key 调用；
- 首次合成自动加载模型，**不要**调用 `/api/load`；
- 可用模型以 `/api/models` 实时返回为准，不要把“只有 Qwen 有资源、其它模型固定 503”
  当作永久配置。未配置模型可能返回 409，加载失败才通常是 503；
- 请求体上限 32MB；`/api/speak` 的 `text` 上限：通用 20000 字、qwen3-tts 2000 字、voxcpm2 5000 字；
- 连续渲染若出现“每隔一批慢约 8 秒”，是服务端空闲释放后的冷加载；
  由服务端调优，不要在 VoiceHub 侧做预热。

## 4. 错误码

| 状态 | 含义 |
|---|---|
| 400/422 | 参数错误（model 不存在、缺 text、超长等） |
| 401 | 缺少或无效 API Key |
| 403 | 普通 Key 调用了 admin 接口，或 LoRA 写操作缺少内部 `X-Lora-Key` |
| 404 | 路径不在白名单，或音色/adapter 不存在 |
| 409 | 模型未配置并发、卸载或 adapter 操作冲突 |
| 413 | 中心请求体超过 32MB |
| 429 | 排队已满（queue_limit，响应带 Retry-After） |
| 501 | 该模型不支持该功能（如 design / train），或未配置可用设计兜底 |
| 503 | 模型未运行或加载失败 |
| 504 | 排队超时（queue_timeout）或推理超时 |

错误响应体可能是 `{"detail":"..."}`，队列错误还可能是
`{"error":"...","message":"..."}`，应同时兼容。中心代理与网关的长任务超时时间不同，
最终返回码还受节点/中心链路影响，**不要假设所有长任务都固定返回 504**，需按实际环境验证。

## 5. 调用示例（Python）

```python
import requests

B = "https://192.168.0.50:8443/api/tts/gw"
H = {"X-Api-Key": "ih-..."}

# 1. 查模型（只选 configured > 0 的）
models = requests.get(f"{B}/api/models", headers=H).json()["models"]
assert models["qwen3-tts"]["configured"] > 0

# 2. 克隆音色（可选；model 必填）
with open("ref.wav", "rb") as f:
    vid = requests.post(f"{B}/api/voices/clone", headers=H,
                        files={"file": f},
                        data={"model": "qwen3-tts", "name": "旁白",
                              "ref_text": "参考文字"}).json()["id"]

# 3. 合成（服务端自动加载模型，不需要 /api/load）
r = requests.post(f"{B}/api/speak", headers=H, json={
    "model": "qwen3-tts",
    "text": "这是一段使用克隆音色合成的测试。",
    "language": "chinese",
    "voice_id": vid,
})
r.raise_for_status()
open("out.wav", "wb").write(r.content)
print(r.headers.get("X-Audio-Seconds"), r.headers.get("X-RTF"))
```
