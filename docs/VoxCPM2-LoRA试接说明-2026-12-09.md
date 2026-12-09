# VoxCPM2 LoRA 试接说明

日期：2026-12-09  
范围：网关 `192.168.0.70:5576` 的 `voxcpm2` LoRA adapter 试用。  
状态：**网关侧单 adapter 已跑通**；VoiceHub 上传/列表/合成/删除/404/409 联调已全部通过（2026-12-09）。还不是完整的 adapter 注册/上传平台，缺配额、审核与版本回滚。

## 一、结论

- 选型：**VoxCPM2**（原生 LoRA 接口最完整）；
- 适配器：`voidful/FDSpeech-VoxCPM2`
  - 启动目录：`/opt/models/VoxCPM2-lora/fdspeech`
  - 文件：`lora_weights.safetensors`（70MB）+ `lora_config.json`
  - rank 32 / alpha 32，LM + DiT + 部分投影
- 网关 `voxcpm2` 已支持：
  - `/api/models` → `capabilities.lora = true`
  - `/api/speak` → `adapter_id`
  - `/api/lora` → 列出可用 adapter
- 当前只启用 **fdspeech** 一个 adapter。

## 二、调用方式

### 1. 查询能力

```bash
curl -H 'X-Api-Key: ih-...' \
  http://192.168.0.70:5576/api/models
```

`voxcpm2.capabilities`：

```json
{"clone":true,"design":true,"style":true,"lora":true}
```

### 2. 列出 adapter

```bash
curl -H 'X-Api-Key: ih-...' \
  http://192.168.0.70:5576/api/lora?model=voxcpm2
```

返回：

```json
{
  "ok": true,
  "adapters": [
    {"id": "fdspeech", "base": "voxcpm2", "size": 73400320}
  ]
}
```

### 3. 上传 adapter（admin）

```bash
curl -X POST http://192.168.0.70:5576/api/lora/upload \
  -H 'X-LoRA-Key: <LORA_WRITE_KEY>' \
  -H 'X-Principal: user:alice' \
  -F model=voxcpm2 \
  -F adapter_id=myvoice \
  -F owner=user:alice \
  -F visibility=private \
  -F file=@lora_weights.safetensors \
  -F config=@lora_config.json
```

- 支持两种格式：
  - 原生：`lora_weights.safetensors` + `lora_config.json`
  - PEFT：`adapter_model.safetensors` + `adapter_config.json`，上传时自动转换
- 只接受 safetensors，最大 512MB；config 最大 1MB；
- `adapter_id` 只允许字母数字 `._-`，1~64 字符；
- `owner` 必须是**不可变主体 ID**（如 `user:alice`、`k:<key-hash16>`），不能用可变显示名；
- `visibility=private|public`；
- `base_model` 必须是 VoxCPM；
- 返回 `sha256`、`source=native|peft`；
- 已存在默认 409，传 `overwrite=true` 才覆盖；正在使用的 adapter 不允许覆盖；
- 存储目录：`/opt/models/VoxCPM2-lora/<adapter_id>/`。

写接口鉴权：

- 上传/删除/preload/unload 使用 **`X-LoRA-Key: <LORA_WRITE_KEY>`**；
- 普通 API Key 和 admin Key 都不能写 adapter；
- `LORA_WRITE_KEY` 只在网关服务端环境变量里，不下发浏览器。

删除：

```bash
curl -X DELETE http://192.168.0.70:5576/api/lora/myvoice \
  -H 'X-Api-Key: <admin-key>'
```

adapter 正被 worker 使用时返回 409，先切回 base 再删。

ACL：

- `private`：只有 owner + admin 可见/可用；
- `public`：所有有效 Key 可用；
- 列表只返回可见 adapter；
- 无权使用返回 404，不暴露存在性；
- `/api/lora/status` 也会隐藏无权查看的 adapter ID；
- 缺失/invalid `meta.json` 默认 **private、owner 为空**，不会 fail-open 成 public；
- 仅 `fdspeech` 显式注册为 builtin/public；
- `project` 字段已保留，但当前 ACL 只实现 private/public/owner。

服务代理身份：

- VoiceHub 服务端可带 `X-LoRA-Key` + `X-Principal: user:<id>`；
- 网关只信任 `X-LoRA-Key` 持有者设置的 principal；
- 普通调用者仍用 `X-Api-Key`，身份为 `k:<key-hash16>`；
- 浏览器不能拿到 `X-LoRA-Key`。

### 4. Base worker 预留

```json
"voxcpm2": {
  "gpus": [0, 1],
  "workers": 2,
  "lora_reserve_base": 1
}
```

- 至少保留 1 个纯 base worker；
- adapter 请求不会加载到 reserved worker；
- base 请求优先 reserved worker；
- 状态：`GET /api/lora/status`；
- 预热：`POST /api/lora/preload {"adapter_id":"..."}`；
- 卸载回 base：`POST /api/lora/unload {"adapter_id":"..."}`；
- 4 worker + reserve 1 = 3 个 adapter-capable；2 worker + reserve 1 = 1 个 adapter-capable。

### 5. 用 adapter 合成

```bash
curl -X POST http://192.168.0.70:5576/api/speak \
  -H 'X-Api-Key: ih-...' \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"voxcpm2",
    "text":"Hello, this is a LoRA adapter test.",
    "language":"English",
    "adapter_id":"fdspeech"
  }' \
  -o out.wav
```

- 可以不带 `voice_id` / `instruct`，只要有 `adapter_id`；
- 响应头：
  - `X-LoRA-Adapter: fdspeech`
  - `X-Audio-Seconds`
  - `X-RTF`

### 6. 恢复 base

不传 `adapter_id` 即可：

```json
{
  "model":"voxcpm2",
  "text":"Base request.",
  "language":"English",
  "instruct":"clear neutral voice"
}
```

网关会优先把 base 请求派给未加载 adapter 的 worker。

## 三、实测

| 项目 | 结果 |
|---|---|
| base 加载（4 worker） | 约 46s |
| 第一次 adapter 请求 | 约 **14.4s**（含该 worker 加载 base+adapter） |
| 第二次 adapter 请求 | 约 **1.68s**，RTF **0.687**，直接复用 adapter worker |
| base 请求（adapter 已存在） | 约 3.77s，派给 base worker，`X-LoRA-Adapter` 为空 |
| adapter 音频 | 2.4s / 48kHz |
| 显存 | 单 worker 约 5.4G；4 worker 共约 21G |

第一次请求慢是因为该 worker 要从 base 重新加载为 `base + adapter`；之后同一 worker 复用。

## 四、行为说明

1. **adapter 是 worker 级状态**
   - 每个 worker 独立加载；
   - 网关优先选择 `adapter_id` 匹配的 worker；
   - 没有匹配时选空闲 worker，该 worker 会加载 adapter。

2. **base 与 adapter 可以并存**
   - 不同 worker 可分别处于 base / adapter 状态；
   - base 请求优先去 base worker；
   - adapter 请求优先去 adapter worker。

3. **切换 adapter 的成本**
   - 只能按 worker 重载 base+adapter；
   - 不同 rank/target 的 adapter 需要重新初始化，不能热替换；
   - 有其它在途请求时切换 adapter 返回 409；
   - invalid adapter 不会卸载当前 base，返回 404/400 后 base 继续可用。

4. **adapter 亲和**
   - 有匹配 adapter 的 worker 优先；
   - 没有匹配时只选 base worker 首次加载；
   - 如果所有 worker 都已加载 adapter，没有 base worker，base 请求返回 503，需先卸载/释放一个 worker。

5. **限制**
   - 当前只支持 **VoxCPM2**；
   - 原生格式和可转换的 PEFT 格式都支持；
   - PEFT 只在 key 能映射到 VoxCPM2 已知模块时可用，不支持 modules_to_save；
   - 不支持运行时 `lora_scale`（VoxCPM 原生接口暂未暴露）；
   - 不能通过 BFF `/v1/audio/speech`（那是本地 Qwen3-TTS）；请直接调网关 `5576`；
   - 已开放 HTTP 上传/删除，但暂时没有按用户配额、审核和版本回滚。

## 五、给 VoiceHub 的联调清单

1. 查 `/api/models`，确认 `voxcpm2.capabilities.lora=true`；
2. 查 `/api/lora`，拿到 `fdspeech`；
3. （可选）用 admin Key 上传自己的 adapter，再查列表；
4. `/api/speak` 带 `adapter_id=fdspeech`，不带 voice/instruct；
5. 校验响应头 `X-LoRA-Adapter: fdspeech`；
6. 再发一次不带 `adapter_id` 的请求，确认回到 base；
7. 再发一次 adapter 请求，确认命中 adapter worker、耗时下降；
8. 删除测试 adapter，确认列表和 404/409 行为；
9. 记录 RTF 和首包/总耗时，反馈给网关侧。

### 联调结果（VoiceHub 侧，2026-12-09）

VoiceHub 0.3.5 按上述清单全部通过，详细记录见 `/opt/VoiceHub/docs/22-角色音色类型与模型能力.md` 第十二节。

| # | 项目 | 结果 |
|---|---|---|
| 1 | `/api/models` 的 `voxcpm2.lora=true` | ✅ |
| 2 | `/api/lora` 拿到 `fdspeech` | ✅ 网关与 VoiceHub 均通过 |
| 3 | 上传自己的 adapter + 列表 | ✅ 真实 fdspeech 副本上传 200，列表可见，`source=native` |
| 4 | `/api/speak` 带 `adapter_id=fdspeech` | ✅ 网关直连与 VoiceHub 引擎均通过 |
| 5 | 响应头 `X-LoRA-Adapter: fdspeech` | ✅ |
| 6 | 不带 `adapter_id` 的 base 请求 | ✅ `X-LoRA-Adapter` 为空 |
| 7 | adapter 再次请求 | ✅ 命中 adapter worker |
| 8 | 删除测试 adapter / 404 / 409 | ✅ 使用中删除 409；unload 后删除 200；删除不存在 404 |
| 9 | RTF / 耗时记录 | ✅ |

真实链路补测（VoiceHub → 网关）：

```text
上传 fdspeech 副本 fdspeechvh807292：200，source=native，owner=service:voicehub，public
列表：fdspeech + fdspeechvh807292
用新 adapter 合成：15.15s，输出 3.84s / 48kHz / 单声道
立即删除：409 adapter 正被 worker 使用
网关 unload：200
再次删除：200
删除不存在 adapter：404
最终列表：只剩 fdspeech
```

50 侧环境：

```text
VOICEHUB_LORA_WRITE_KEY=<网关 LORA_WRITE_KEY>
VOICEHUB_LORA_PRINCIPAL=service:voicehub
VOICEHUB_LORA_VISIBILITY=public
```

`voicehub-web` 已按新 env 重建。联调后网关复查：仅 `fdspeech`（builtin/public），4 个 worker 中 5742 加载 `fdspeech`，5743 为 reserved base，无残留测试 adapter。


## 六、错误约定

| 情况 | 返回 |
|---|---|
| 非 VoxCPM2 模型传 `adapter_id` | 400 |
| `adapter_id` 不存在 | 404 |
| adapter 缺少 `lora_weights.safetensors` | 400 |
| adapter 配置损坏 | 400 |
| adapter 与 base 不匹配 | 400/500，不静默忽略 |

## 七、后续

1. adapter 上传/注册 API（safetensors-only、配额、checksum）；
2. `lora_scale` 运行时参数；
3. 多 adapter 热切换；
4. Qwen3-TTS Base LoRA；
5. VoiceHub `builtin_lora` / `lora` 迁移到同一 `adapter_id`。
