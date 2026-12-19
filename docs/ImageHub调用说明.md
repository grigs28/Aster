# ImageHub 调用说明

> **Web/API 入口（2026-12-11 起；多机放置 0.39.87 起）**：**https://192.168.0.50:8443**（50 nginx → 中心 127.0.0.1:5569 → 按有效模型配置/心跳/数据亲和中心放置转发到候选节点域 API；SSO 回调指向 50）。外部调用统一用这个地址。**0.40.17 现行口径（域级租约）**：中心只把卡租给域，租约身份 `(server_id, domain, group_id)`，`group_id = make_group_id(domain, sorted(gpus))` 不含模型；租约形状为域级 canonical 卡形状，请求 placement 仍保留本次请求 `model` 与模型级 profile；不同模型 placement 可 adopt 同一 active 域租约，节点按请求模型在域内加载/切换；详见 [域级租约规则](域级租约规则-2026-12-19.md) 与第 6 节。
> 50 使用 TProxy Root CA 签发的证书（SAN=IP:192.168.0.50），装过 TProxy 根 CA 的机器不会报证书错误；
> 节点本机/SSH 隧道排障可直连 70:5569；外部客户端不要直连。
> 节点内部地址（仅运维/排障直连）：`https://192.168.0.70:5569`，外部调用不要用。
> 证书：**50 入口**使用 TProxy Root CA 签发的证书（点右上角「证书」下载 `tproxy-ca.crt`）；
> 50:8443 入口使用 TProxy CA：示例统一用 `--cacert tproxy-ca.crt`（或系统已信任该 CA 时省略）。
> 70:5569 仅节点内部直连，使用自签证书 `/etc/imagehub/tls/imagehub.crt`；外部调用不要用。TTS 接口见第九节。
> 本文档可下载：`GET /api/docs`，或 API 页右上角「下载 API 说明」。
> 底层：**双后端**——直连 diffusers（GPU0/1，文生图/编辑）与 ComfyUI（GPU0/1，ControlNet 设计）
> 支持按需加载、常驻复用、同模型并行、跨模型排队；3.6（vLLM）独立运行在 GPU2/3

> **鉴权（2026-11-21 起）**：外部调用必须带 API Key（请求体 `apikey` 或 `Authorization: Bearer`），
> 无 Key 返回 401。网页登录状态可直接调用。Key 在「管理 → API Key」查看/复制。

## 一、总览

| 接口 | 方法 | 用途 |
|------|------|------|
| `/v1/images/generations` | POST | **OpenAI 兼容**：单模型文生图（支持 `backend`/`apikey`） |
| `/v1/design/render` | POST | ControlNet 结构化生成（控制图 + 强度 + 可选蒙版） |
| `/v1/design/clay2render` | POST | 白模 → 效果图 |
| `/v1/design/sketch2render` | POST | 线稿/SU 截图 → 效果图 |
| `/v1/design/views` | POST | 多角度批量（人视/鸟瞰/立面等，≤4） |
| `/v1/design/batch` | POST | 同提示词多 seed（≤4） |
| `/v1/design/outpaint` | POST | 四边扩图（+expand 像素） |
| `/v1/design/async` | POST | 异步任务（排队 + 可选 webhook 回调） |
| `/v1/design/preprocess` | POST | 自动深度图 / 法线图（CPU，约 3 秒） |
| `/v1/design/presets` | GET | 材质/光照/风格/视角预设 |
| `/v1/jobs/{id}` | GET | 任务查询（同步/异步通用） |
| `/v1/models` | GET | 模型列表（含 capabilities / max_size） |
| `/api/compare` | POST | 多模型对比（一次提交，依次出图） |
| `/api/edit` | POST | 图片编辑（Qwen-Image-Edit-2511，上传图片+指令） |
| `/api/launch` | POST | 预热加载某模型（不生成） |
| `/api/status` | GET | 当前驻留模型 / 并发数 / 是否在切换 |
| `/thumb/{filename}?w=N` | GET | 缩略图（服务端缩放并缓存） |
| `/image/{filename}` | GET | 访问生成结果原图 |
| `/api/history?limit=&offset=` | GET | 历史分页（响应头 `X-Total-Count`） |
| `/` | GET | 网页界面 |

**可用模型 key**：`h3`、`qwen`、`zimage`、`moss`、`flux2klein`、`nemotron`
（别名：`minimax-h3`、`qwen-image-2.1-turbo`、`z-image-turbo`、`moss-image`、`flux`/`flux-2-klein`、`nemotron-image`；`flux2klein`/`nemotron` 仅走 ComfyUI）

| key | 模型 | 默认尺寸 | 典型耗时（已加载） |
|-----|------|---------|------------------|
| `h3` | MiniMax H3-Image | 2048×2048 | 5~10s |
| `qwen` | Qwen-Image-2.1-Turbo | 1024×1024 | 10~20s |
| `zimage` | Z-Image-Turbo | 1024×1024 | 4~8s |
| `moss` | MOSS-Image-SFT | 1024×1024 | 30~48s |
| `flux2klein` | FLUX.2 Klein 4B | 1024×1024 | 约 10s（4 步，ComfyUI） |
| `nemotron` | Nemotron-30B-A3B | 1024×1024 | 约 30~60s（ComfyUI，首次加载更久） |

> 首次请求某模型会自动加载（+20~40 秒）；之后同模型请求直接复用。

## 二、OpenAI 兼容调用

### curl

```bash
curl -X POST https://192.168.0.50:8443/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "h3",
    "prompt": "赛博朋克城市夜景，霓虹灯招牌写着杭州",
    "size": "2048x2048",
    "response_format": "url"
  }'
```

返回：

```json
{
  "created": 1795111111,
  "data": [{"url": "/image/hub_h3_00001_.png", "revised_prompt": "..."}],
  "model": "h3",
  "duration_s": 7.3,
  "size": "2048x2048"
}
```

- `response_format`: `url`（返回相对路径，拼 `https://192.168.0.50:8443` 访问）或 `b64_json`（base64）
- 完整图片地址：`https://192.168.0.50:8443/image/hub_h3_00001_.png`

### Python（OpenAI SDK）

```python
from openai import OpenAI
import base64

client = OpenAI(base_url="https://192.168.0.50:8443/v1", api_key="none")

r = client.images.generate(
    model="qwen",                  # h3 / qwen / zimage / moss
    prompt="水彩风格的橘猫坐在窗台看雨",
    size="1024x1024",
    response_format="b64_json",
)
img = base64.b64decode(r.data[0].b64_json)
open("out.png", "wb").write(img)
```

### Python（requests，不依赖 SDK）

```python
import requests, base64
r = requests.post("https://192.168.0.50:8443/v1/images/generations", json={
    "model": "zimage",
    "prompt": "cyberpunk city at night",
    "size": "1024x1024",
    "response_format": "b64_json",
}, timeout=600)
r.raise_for_status()
d = r.json()
open("out.png", "wb").write(base64.b64decode(d["data"][0]["b64_json"]))
print("耗时", d.get("duration_s"), "秒")
```

### backend / apikey 参数

| 参数 | 取值 | 说明 |
|---|---|---|
| `apikey` | 管理页生成的 Key | **必填**（或 `Authorization: Bearer`） |
| `backend` | `comfyui` / `direct` | 可选；留空用全局设置 |
| `seed` | 整数 | 可选，默认 42 |
| `size` | `宽x高` | 单边 ≤2048（服务端校验） |

```bash
curl -X POST https://192.168.0.50:8443/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","prompt":"赛博朋克城市夜景","size":"1024x1024",
       "seed":42,"backend":"direct","apikey":"<你的KEY>","response_format":"url"}'
```

### model 参数特殊值

| model 值 | 行为 |
|----------|------|
| `h3` / `qwen` / `qwen_uc` / `zimage` / `moss` / `flux2klein` / `nemotron` | 指定模型；未加载则自动加载；`flux2klein`/`nemotron` 仅 ComfyUI |
| **`auto`**（别名 `loaded` / `current`） | **优先用当前已加载模型**；没有已加载模型时**回落加载 h3** |

配合 `only_loaded` 参数（默认 false）：

| 组合 | 行为 |
|------|------|
| `{"model":"h3","only_loaded":true}` | 若当前已加载的不是 h3 → **返回 409**，不切换不加载 |
| `{"model":"auto","only_loaded":true}` | 若有已加载模型 → 用它；**没有则返回 503**（不加载） |
| `{"model":"auto"}` | 有已加载用已加载；没有则加载 h3 |

示例：

```bash
# 只用已加载的模型，绝不触发加载（适合低延迟场景）
curl -X POST https://192.168.0.50:8443/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","only_loaded":true,"prompt":"a cat","response_format":"url"}'
```

错误返回（仅限 `only_loaded=true` 时）：

```json
{"detail":{"error":"当前已加载的是 zimage，未加载 h3",
           "hint":"去掉 only_loaded 会自动切换（约 20~40 秒）",
           "loaded":"zimage","requested":"h3"}}
```

### 查看模型列表

```bash
curl https://192.168.0.50:8443/v1/models
```

## 三、多模型对比

```bash
curl -X POST https://192.168.0.50:8443/api/compare \
  -H "Content-Type: application/json" \
  -d '{"prompt":"赛博朋克城市夜景","models":["h3","qwen","zimage","moss"],"seed":42}'
# → {"job_id":"xxx"}
# flux2klein / nemotron 也可以放进 models（仅 ComfyUI；首次加载较久）

curl https://192.168.0.50:8443/api/jobs/xxx
```

返回的 `results` 数组按模型顺序给出 `status/duration/image`。

可选参数：`width`、`height`（不给用模型默认）、`seed`（默认 42）。

## 四、图片编辑（Qwen-Image-Edit-2511）

```bash
curl -X POST https://192.168.0.50:8443/api/edit \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "把背景换成夜晚的赛博朋克街道",
    "image_b64": "data:image/png;base64,<...>",
    "steps": 40,
    "seed": 42
  }'
```

返回 `{"status":"ok","image":"hub_edit_xxx.png","duration":36.5}`。
网页端也有"图片编辑"面板，可直接上传图片。

## 五、预热与状态

```bash
# 预热（提前加载，避免首个请求等待）
curl -X POST https://192.168.0.50:8443/api/launch -d '{"model":"h3"}' \
  -H "Content-Type: application/json"

# 状态
curl https://192.168.0.50:8443/api/status
# {"loaded":"h3","active":0,"switching":false}
```

### 状态详情（供监控面板）

`GET /api/status/detail`：无需鉴权（与 `/api/status` 同级），字段对齐 `/opt/vLLM/model-status`
面板的详情抽屉：

| 字段 | 含义 |
|------|------|
| `model` / `version` / `boot` / `time` | 名称（含当前模型）、版本、进程启动时间、当前时间 |
| `live.running` / `live.waiting` | 图像队列当前运行数 / 等待数 |
| `live.kv` | GPU0 显存占用率（0~1） |
| `counters.finished.stop` / `length` | 历史任务成功数 / 中断数 |
| `counters.generated` / `prompt` | 累计生成图片数 / 累计请求数（30s 缓存） |
| `backend` / `switching` / `loaded` | 当前后端（direct/comfy）、是否切换中、当前模型 |
| `queue` / `tts_queue` | 图像队列与 TTS 网关队列的完整快照 |
| `tts` | 网关驻留模型、加载中数量、语音运行/等待数 |

> 0.40.15：节点角色 `/api/status` 的 `tts_queue` 仍是本机网关队列快照；中心（`APP_ROLE=center`，含中间件转发后覆盖）`/api/status` 与 `/api/status/detail` 改为经 Agent 代理聚合全部启用 TTS 节点 BFF 的本地 `tts_queue`：target key 形如 `model@group:<group_id>@<server_id>`（跨节点同名 group 不覆盖），`hot` 为各节点已加载模型名去重逗号拼接，`active`/`waiting` 为各节点网关 target 的真实运行/等待聚合；顶部队列展示为 `TTS 运行 X · 等待 Y`。不可达节点跳过，全部不可达返回 `null`。**0.40.17 起**：`group_id` 为域级（`make_group_id(domain, sorted(gpus))` 不含模型），同一 TTS 节点同一 GPU 组的多个模型共享同一域级 `group_id`，中心 active 域租约可跨模型复用，节点在同一租约内按请求模型切换。

TTS 网关（`http://<host>:5576`）对应两个接口，均需带 `X-Api-Key`（或 `Authorization: Bearer`）；model-status 面板在服务配置里填 `api_key` 即可：

```bash
curl -H "X-Api-Key: ih-..." http://192.168.0.70:5576/v1/models         # OpenAI 兼容模型列表
curl -H "X-Api-Key: ih-..." http://192.168.0.70:5576/api/status/detail # 同一结构：运行/排队、任务 done/interrupted、累计字符、驻留模型、worker 数
```

## 六、调度行为（重要）

> **多服务器放置与域级租约（0.40.17 现行口径，已随 0.40.17 部署 50/71/70；2026-12-19，代码 HEAD `3410a16`，版本 `APP_VERSION=0.40.17`/`APP_BUILD=2026-12-19`；部署与验收事实见 NOTICE；当前生产 0.40.24（2026-12-19，代码 HEAD `9e91110`；0.40.24 官方清单含 PA 5562 + 0.40.23 GB 级大文件流式与 Agent 0.7.4 + 0.40.17 域级租约基础 + 0.40.18/0.40.19 UI + 0.40.20 不再启动预加载 + 0.40.21 四域统一 GPU 组空闲 15 秒退租 + 0.40.22 71 GPU0 MinerU 优先级让路））**：中心按 `(server_id, domain, model)` 有效配置、模型级心跳（`models[]`，5s 节拍/15s 失效，缺字段不伪造 0）与输入数据亲和（如 `voice_id`）过滤候选，按固定组顺序（`server_id → gpus → group_id`）与请求模型 `effective_workers` 循环投放（0.40.12 起不再用 `remaining_capacity<=0` 过滤/截留，`remaining_capacity` 仅作观测、能力检查与循环步长），无候选/无空闲卡时中心有界等待（超时 504、配额 429）。**中心只把卡租给域**：租约身份 `(server_id, domain, group_id)`，`group_id = make_group_id(domain, sorted(gpus))` 不含模型；租约形状为域级 canonical 卡形状（`gpus`/`cards=workers=capacity=len(gpus)`/`workers_map={g:1}`/`mem_budget_mb=0`），不再绑定模型级 workers/mem。每个请求的 placement 仍保留请求 `model` 与模型级 profile（资格/能力/数据亲和过滤、节点上下文、对象授权、转发头 `X-Aster-Model`/`X-Aster-Workers`/`X-Aster-Mem-Budget-Mb` 等）；不同模型 placement 可 adopt 同一 active 域租约（同一 `lease_id/epoch`）：adopt 请求携带 placement 身份、请求 `model` 及 placement 模型 profile 的 `gpus/workers/mem_budget_mb`（不携带 `lease_shape`）；中心依据 placement 记录的 `lease_shape` 校验域级 canonical 租约形状（`placement_runtime` commit/validate/claim）并返回 placement 模型形状及 `lease_shape`；节点只用本地 `group_candidates` 校验域级 `group_id`/`gpus` 与请求模型 profile 并核对 adopt 响应模型形状（不读取 `lease_shape`），随后在该域内按请求模型加载/切换（TTS/ASR/IMG/VID）；同卡形状模型共享，多卡 `cards>1` 保持整组、不拆给单卡模型；心跳按模型上报但同 GPU 组模型共享域级 `group_id`；active 域租约按 `(server, domain, gpus/group_id)` 跨模型复用，无 active 域租约且无空闲卡时按原语义等待；cycle 游标按 `(domain, scope)` 共享位置、按模型 `used_map` 计数与当前模型 `effective_workers` 步长。旧模型级 `group_id`/shape 租约不复用，需维护窗口释放后三机同窗口升级、禁止混版。节点释放覆盖该租约曾使用/全部相关模型及 GPU/进程/端口核验（fail-closed），配置收敛按域级 `(gid, gpus)`（任一启用模型仍支持卡集则保留租约，仅移除禁用/删除模型并保留 `used_profiles`，无任何启用模型支持时才整组释放），0.40.21 起 IMG/VID/ASR/TTS 统一按 GPU 组整组空闲 15 秒退租并释放显存（整组模型引用/active/pending 归零后计时，15 秒内新请求复用取消计时；TTS 不再长期缓存；配置收敛/撤销/停服/跨域让卡等仍立即释放）；0.40.22 起 71 GPU0 上 MinerU（OCR/mineru）优先级高于其它域：MinerU 请求未获租约且当前无可用 active MinerU 租约时，中心保留 71 GPU0 并让低优先级租约 yielding（停新准入、在途完成后按 15 秒空闲退租释放），释放后优先回填 MinerU；可执行范围仅限 center-adopted 且注册模型、TTS 内部回调模型授权收紧、错误分类 fail-closed，客户端入站 `X-Aster-*` 头一律剥离。完整规则见 [域级租约规则](域级租约规则-2026-12-19.md)。

- 每个请求进入统一队列，目标分为 `direct:<模型>`、`comfy:<模型>`、`tts`。
- 当前已加载目标严格优先，其请求可插队；当前目标空闲且无等待后，系统选等待人数最多的目标加载（平票取最早）。
- 切换前有防抖（默认 300ms，设置页 200~500ms）；期间当前模型来请求会取消切换。
- 排队等待超过 `queue_timeout`（默认 600s）返回 **504**；全局等待数达到 `queue_limit`（默认 500）立即返回 **429**。
- `GET /api/queue`：查看 `current`、`waiting`、`limit`、各目标 `active/waiting/concurrency/oldest_wait_s`。
- `GET /api/status` 同样包含 `queue` 字段。
- 管理员可在设置页关闭某个模型；关闭后该模型返回 **403**（`error=模型 X 已禁用`），`/v1/models` 不再列出。
- TTS 在设置页独立配置（v1.16.0 起）：每行勾选 GPU + 填「每卡 worker 数」；总实例 = 勾选卡数 × 每卡 worker，按卡均分，每个实例独占一张卡；卡数固定 1。audio.cpp 系列（moss15 各版本）每卡固定 1 个、不可调，其它模型上限见各行（qwen3 1 / cosyvoice3 5 / indextts2 2 / moss 1 / moss-vg 1）。并发 = 总实例数；修改时 TTS 运行中会返回 409，需先释放 TTS。

| 场景 | 行为 | 耗时 |
|------|------|------|
| 同一模型连续请求 | 直接复用已加载模型 | 仅生成耗时 |
| 请求不同模型 | **等当前生成跑完** → 卸载 → 加载新模型 → 生成 | +20~40s |
| 同模型并发 | **并行排队执行**（ComfyUI 内部队列） | 顺序完成 |
| 跨模型并发 | **排队**，不打断任何正在跑的生成 | 按顺序 |
| 空闲时 | **不自动卸载**，模型一直驻留 | 0 |

- 同时只有一个重模型驻留（显存 48G 限制，H3/Qwen/MOSS 各需约 28~38G）
- 切换只在 `active == 0` 时进行，运行中的任务不会被中断
- `api/status` 的 `active` 是当前生成中的请求数，`switching` 表示正在换模型

## 七、注意事项

1. `n` 参数目前只支持 1（每次请求生成 1 张）
2. 尺寸建议：`h3` 用 2048×2048（模型有效区间 4~20MP），其余用 1024×1024
3. 超时设置：首次请求（含加载）建议客户端超时 ≥ 120 秒，MOSS 生成建议 ≥ 180 秒
4. 需要 API Key（见第一节）；请勿直接暴露到公网
5. 生成图存放在 `/opt/ComfyUI/output/`，可通过 `/image/{文件名}` 访问

## 八、错误码

| HTTP | 含义 | 处理 |
|------|------|------|
| 400 | 模型名、size 或参数错误 | 检查 `model`/`size`/必填字段 |
| 401 | 缺少/无效 API Key，或未登录 | 检查 `apikey` / Bearer / 会话 |
| 500 | 生成失败（显存/模型加载/CUDA） | 查看返回 `detail`；必要时重启 `comfyui-h3.service` |
| 404 | 图片/语音记录不存在 | 确认文件名或记录 ID |
| 503 | 模型或 TTS 加载中、排队超时 | 稍后重试；查看 `/api/status`、`/api/tts/status` |

## 九、语音合成（TTS）

TTS 有两层入口：ImageHub 的本地 Qwen3-TTS 服务（内部 `127.0.0.1:5570/5571`，对外经 `5569`）和多模型网关（`5576`，支持 qwen3-tts / cosyvoice3 / indextts2 / indextts2-5 / breeze-tts / fish-s2-pro / gpt-sovits / voxcpm2 / moss / moss-vg / moss15 系列）。两者都与图像模型**互斥**：图像请求会先停 TTS，TTS 请求会先停图像；双方忙则 FIFO 排队。ASR 走独立网关 `asr_multi`（内部 `127.0.0.1:5577`），对外经 `/v1/audio/transcriptions`；ASR 与 IMG/TTS **互斥、不共卡**（加载前先释放对方），不参与 TTS 模型切换。Qwen 的每个本地 worker 都加载三个 1.7B 子模型（CustomVoice / VoiceDesign / Base），首次加载约 8 秒。

**能力矩阵**（`/api/models` 与 `/api/tts/voice_library` 都返回 `capabilities`）：

| 模型 | 预置 preset | 设计 design（造音色） | 风格 style（情绪/语气） | 克隆 clone |
|---|---|---|---|---|
| qwen3-tts | ✅ CustomVoice 9 个 speaker | ✅ VoiceDesign | ❌ | ✅ Base |
| cosyvoice3 | ❌ | ✅ instruct 设计 | ✅ instruct2 | ✅ voice_id |
| moss-vg | ❌ | ✅ 音色描述 | ❌ | ✅ voice_id |
| indextts2 | ❌ | ❌ | ✅ emo_text + emo_alpha | ✅ voice_id |
| indextts2-5 | ❌ | ❌ | ✅ emo_text + emo_alpha | ✅ voice_id |
| breeze-tts | ❌ | ✅ instruction | ✅ instruction（direction） | ✅ voice_id + ref_text |
| voxcpm2 | ❌ | ✅ 描述生成 | ✅ 可控克隆（描述前缀） | ✅ voice_id；带 ref_text 为极致克隆 |
| fish-s2-pro | ❌ | ❌ | ✅ 行内 [tag] | ✅ voice_id + ref_text |
| gpt-sovits | ❌ | ❌ | ❌（仅语速） | ✅ voice_id + ref_text |
| moss / moss15 系列 | ❌ | ❌ | ❌ | ✅ voice_id |

- 预置：只有 qwen3-tts，speaker 名单见 `/api/tts/voices` 或 voice_library 的 `capabilities.preset`；
- UI 模型名后的「拼」徽章表示可直接读拼音：IndexTTS-2.5 `<字|PINYIN>`、IndexTTS-2 大写 token、MOSS15 小写带调、Fish S2 Pro 音素标签、VoxCPM2 `{hang2}`；其它模型只能走同音字 `tts_text`；完整实测见 `docs/TTS拼音能力实测-2026-12-08.md`；
- `design` = 按描述生成新音色；`style` = 给已有音色加情绪/语气，是两种不同能力；
- Breeze TTS 2 的 design/style 都由 `instruct` 表达：不传 `voice_id` 是 reference-free 设计，传 `voice_id` 是 direction（保留音色改情绪/语速）；支持 `(laugh)` / `[笑]` 等行内发声标签；
- 克隆：所有已启用模型，先用 `voice_id` 注册参考音频，再按 `voice_id` 合成；
- Qwen 的 `instruct` 属于 design，和 `voice_id` 互斥，同时传返回 400；CosyVoice3 / IndexTTS2 的 `instruct` 属于 style，可与 `voice_id` 同时使用。

**Qwen 三个子模型怎么选**（同一服务内同时驻留，不是三个可独立加载的模型）：

| 请求字段 | 实际使用的子模型 |
|---|---|
| `speaker`（无 `instruct`/`voice_id`） | CustomVoice（9 个预置音色） |
| `instruct`（无 `voice_id`） | VoiceDesign（按描述造新音色） |
| `voice_id`（无 `instruct`） | Base（参考音频克隆） |
| `voice_id` + `instruct` | **400**：克隆与设计互斥，不会静默丢弃其中一个 |
| `speaker` + `voice_id` 或 `instruct` | `speaker` 被忽略（以克隆/设计为准） |

- 三个子模型随 Qwen 服务一起加载，三种入口随时可调用；
- 单个请求只会走其中一个子模型；多个请求可在不同 worker 上并行（每个 worker 内部仍串行推理）。

### 鉴权

与图像 API 一致：

- POST：请求体或表单 `apikey`
- GET：查询参数 `?apikey=`
- 也支持 `Authorization: Bearer ih-...` 或网页登录会话
- 无 Key/会话返回 401

> **已知遗留（2026-12-17）**：multipart 表单 `apikey`（`/v1/audio/transcriptions`、`/api/tts/voices/clone`、`/api/tts/clone`、`/api/tts/clone_job`）经中心原本就返回 401（0.39.82 及 0.39.85 均如此），下方示例中的 `-F "apikey=..."` 仅作历史记录；请改用 `Authorization: Bearer ih-...` 或网页登录会话，切勿以表单 `apikey` 调用中心。待后续修正文档或实现。

### POST /v1/audio/speech（OpenAI 兼容，CustomVoice）

```bash
curl --cacert tproxy-ca.crt -X POST https://192.168.0.50:8443/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"你好，欢迎使用 ImageHub。","voice":"Vivian","language":"Chinese","response_format":"wav","apikey":"ih-..."}' \
  -o out.wav
```

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `input` | string | 是 | 文本，≤2000 字 |
| `voice` | string | 否 | 默认 `Vivian`；另有 Serena / Uncle_Fu / Dylan / Eric / Ryan / Aiden / Ono_Anna / Sohee |
| `language` | string | 否 | `Auto`（默认）/ Chinese / English / Japanese / Korean / German / French / Russian / Portuguese / Spanish / Italian |
| `response_format` | string | 否 | 只支持 `wav` |
| `apikey` | string | 是 | 也可用 Bearer 或网页会话 |

响应：`audio/wav`，24kHz 单声道。

### POST /v1/audio/transcriptions（OpenAI 兼容，ASR）

> **注意**：下方 `-F "apikey=..."` 表单鉴权经中心返回 401（见上文“已知遗留”），请改用 `Authorization: Bearer ih-...` 或网页登录会话。

```bash
curl --cacert tproxy-ca.crt -X POST https://192.168.0.50:8443/v1/audio/transcriptions \
  -H "Authorization: Bearer ih-..." \
  -F "model=qwen3-asr-1.7b" \
  -F "language=Chinese" \
  -F "response_format=json" \
  -F "file=@audio.wav"
```

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `file` | file | 是 | 音频文件，≤200MB、≤20 分钟 |
| `model` | string | 否 | `qwen3-asr-1.7b`（默认）/ `paraformer-zh` / `sensevoice-small` / `whisper-large-v3-turbo` |
| `language` | string | 否 | `auto` 或语言名/代码 |
| `prompt` | string | 否 | 热词/上下文提示 |
| `response_format` | string | 否 | `json` / `text` |
| `apikey` | string | 是 | 也可用 Bearer 或网页会话 |

响应：

```json
{"text":"他今天去银行取钱，行长同意了他的申请。","language":"Chinese","duration":3.84,"elapsed":0.72,"rtf":0.19}
```

SenseVoice 额外返回 `emotion` / `events`；详见 `docs/ASR接入与实测-2026-12-09.md`。

### POST /api/tts/speak（自定义音色 / 声音设计）

```bash
# 自定义音色
{"variant":"custom","text":"你好","language":"Chinese","speaker":"Vivian","instruct":"温柔平静","apikey":"ih-..."}

# 声音设计（instruct 必填）
{"variant":"design","text":"你好","language":"Chinese","instruct":"一位年轻女性，温柔、清晰、语速稍慢","apikey":"ih-..."}
```

| 参数 | 必填 | 说明 |
|------|------|------|
| `variant` | 是 | `custom` / `design` |
| `text` | 是 | 文本，≤2000 字 |
| `language` | 否 | 默认 `Auto` |
| `speaker` | custom 必填 | 预设音色名 |
| `instruct` | design 必填 | 声音描述或语气指令 |
| `lane` | 否 | `0` / `1`；不传则 2 个 worker 轮询 |

### POST /api/tts/batch（批量合成，返回 ZIP）

适合一次提交一章的多个分段；服务端按 variant/speaker/voice 分组，按 `max_batch_tokens` 动态分 batch，2 个 worker 并行，返回 `manifest.json` + `audio/*.wav`。

```bash
curl --cacert tproxy-ca.crt -X POST https://192.168.0.50:8443/api/tts/batch \
  -H "Content-Type: application/json" \
  -d '{
    "apikey":"ih-...",
    "max_batch_tokens":12000,
    "max_batch_items":3,
    "items":[
      {"id":"c1","variant":"custom","text":"第一段","language":"Chinese","speaker":"Serena","instruct":"平静叙述"},
      {"id":"c2","variant":"clone","text":"第二段","language":"Chinese","voice_id":"v_xxx"}
    ]
  }' -o tts_batch.zip
```

- 单条文本 ≤8000 字；200 字可 batch=3，3000 字建议 batch=1–2
- `variant=clone` 时用 `voice_id`（先通过 `/api/tts/voices/clone` 注册），不再重复上传参考音频
- 返回 ZIP 内 `manifest.json` 的 `items[]` 带 `id/file/duration/error`；失败条目单独标错，不影响其它条目

### 克隆音色库（voice_id 复用）

```bash
# 注册：上传参考音频（≤60s/≤20MB），返回 voice_id
curl --cacert tproxy-ca.crt -X POST https://192.168.0.50:8443/api/tts/voices/clone \
  -F "apikey=ih-..." -F "name=旁白参考" -F "ref_text=参考音频里说的内容" \
  -F "ref_audio=@ref.wav"

# 列表 / 试听 / 删除
curl --cacert tproxy-ca.crt "https://192.168.0.50:8443/api/tts/clone_voices?apikey=ih-..."
curl --cacert tproxy-ca.crt "https://192.168.0.50:8443/api/tts/clone_voices/v_xxx/audio?apikey=ih-..." -o ref.wav
curl --cacert tproxy-ca.crt -X DELETE "https://192.168.0.50:8443/api/tts/clone_voices/v_xxx?apikey=ih-..."

# Design 一次 → 存为 Clone 音色，避免跨 lane 漂移
curl --cacert tproxy-ca.crt -X POST https://192.168.0.50:8443/api/tts/voices/design \
  -H "Content-Type: application/json" \
  -d '{"apikey":"ih-...","model":"breeze-tts","description":"年轻女声，清亮，平静叙述","sample_text":"这是设计音色的参考文本。","name":"旁白"}'

- `model` 默认 `qwen3-tts`；支持 qwen3-tts / cosyvoice3 / moss-vg / breeze-tts / voxcpm2，其余模型返回 400；
- Breeze 为 reference-free 设计：按 description 生成样本并保存为设计音色，后续合成复用；
- Breeze 的 `voice_id + instruct` 是 direction（保留音色改情绪/语速），`voice_id + ref_text` 无 instruct 为纯克隆；
- VoxCPM2 为描述前缀设计：无 voice_id 时按 description 生成；有 voice_id + instruct 时为可控克隆；带 ref_text 时走极致克隆。输出 48kHz，单次文本建议 ≤5000 字。

### POST /api/tts/clone（声音克隆，multipart）

```bash
curl --cacert tproxy-ca.crt -X POST https://192.168.0.50:8443/api/tts/clone \
  -F "apikey=ih-..." \
  -F "text=你好，这是克隆测试" -F "language=Chinese" \
  -F "ref_text=参考音频里说的内容" -F "ref_audio=@ref.wav" \
  -o clone.wav
```

参考音频 ≤60 秒 / ≤20MB，支持 wav/mp3/m4a；不填 `ref_text` 需 `x_vector_only_mode=true`（克隆质量会下降）。

### 语音库（音色 × 模型，批次记录）

```bash
# 全部音色 + 每个音色支持的模型
curl --cacert tproxy-ca.crt "https://192.168.0.50:8443/api/tts/voice_library?apikey=ih-..."
# models[] 带 capabilities {preset:[speaker...], clone, design}；voices[].models 为可用模型

# 整组合成：勾选的「音色 × 模型」各合成一条，同批结果共用一个 grp
curl --cacert tproxy-ca.crt -X POST https://192.168.0.50:8443/api/tts/synth_group \
  -H "Content-Type: application/json" \
  -d '{"text":"你好，语音库测试。","language":"Auto",
       "items":[{"model":"qwen3-tts","kind":"preset","speaker":"Vivian"},
                {"model":"qwen3-tts","kind":"clone","voice_id":"v_..."}]}'

# 最近批次 / 按批次查记录
curl --cacert tproxy-ca.crt "https://192.168.0.50:8443/api/tts/groups?limit=50&apikey=ih-..."
curl --cacert tproxy-ca.crt "https://192.168.0.50:8443/api/tts/history?grp=abc123&apikey=ih-..."
```

记录新增字段：`model`（合成模型）、`grp`（生成批次）、`voice`（音色标签）。

### 外部调用：预置音色 / 克隆音色

**预置音色（只有 qwen3-tts 有）**

```bash
# 方式一：ImageHub OpenAI 兼容接口
curl --cacert tproxy-ca.crt -X POST https://192.168.0.50:8443/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"你好，这是预置音色。","voice":"Vivian","language":"Chinese","response_format":"wav","apikey":"ih-..."}' \
  -o preset.wav

# 方式二：TTS 网关
curl -H "X-Api-Key: ih-..." -X POST http://192.168.0.70:5576/api/speak \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-tts","text":"你好，这是预置音色。","language":"Chinese","speaker":"Vivian"}' \
  -o preset.wav
```

预置 speaker 名单：`GET /api/tts/voices`，或 voice_library 里 `capabilities.preset`（Vivian / Serena / Uncle_Fu / Dylan / Eric / Ryan / Aiden / Ono_Anna / Sohee）。

**克隆音色（先注册 voice_id，再合成）**

```bash
# 1) 注册参考音频（BFF 本地音色库）
curl --cacert tproxy-ca.crt -X POST https://192.168.0.50:8443/api/tts/voices/clone \
  -F apikey=ih-... -F name=旁白 -F ref_text='参考音频里说的内容' -F ref_audio=@ref.wav
# => {"ok":true,"id":"v_...", ...}

# 2) 用 voice_id 合成（同步返回 WAV）
curl --cacert tproxy-ca.crt -X POST https://192.168.0.50:8443/api/tts/synth_job \
  -H "Content-Type: application/json" \
  -d '{"text":"你好，这是克隆音色。","language":"Auto",
       "items":[{"model":"cosyvoice3","kind":"clone","voice_id":"v_..."}]}'
# => {"job_id":"..."}；轮询 GET /api/tts/jobs/{job_id} 取结果
```

```bash
# 网关路径：注册时指定 model，之后 speak 传 voice_id；所有克隆能力模型通用
curl -H "X-Api-Key: ih-..." -X POST http://192.168.0.70:5576/api/voices/clone \
  -F model=cosyvoice3 -F name=旁白 -F ref_text='参考音频里说的内容' -F file=@ref.wav
# => {"id":"..."}

curl -H "X-Api-Key: ih-..." -X POST http://192.168.0.70:5576/api/speak \
  -H "Content-Type: application/json" \
  -d '{"model":"cosyvoice3","text":"你好，这是克隆音色。","language":"Chinese","voice_id":"<上一步 id>"}' \
  -o clone.wav
```

- qwen3-tts 同样支持网关 `voice_id` 克隆（注册时 `model=qwen3-tts`）；
- 不带 `ref_text` 注册时需 `x_vector_only_mode=true`（BFF），网关注册直接传 `ref_text` 或不传；
- 预置音色与克隆入口都按能力提供：`GET /api/models` 的 `capabilities` 可先判断模型支持哪一种。


### 语音记录

```bash
# 列表
curl --cacert tproxy-ca.crt \
  "https://192.168.0.50:8443/api/tts/history?limit=10&offset=0&apikey=ih-..."

# 播放/下载
curl --cacert tproxy-ca.crt \
  "https://192.168.0.50:8443/api/tts/audio/tts_xxx.wav?apikey=ih-..." -o out.wav

# 删除单条 / 批量删除 / 打包下载
curl --cacert tproxy-ca.crt -X DELETE \
  "https://192.168.0.50:8443/api/tts/history/记录ID?apikey=ih-..."
curl --cacert tproxy-ca.crt -X POST -H "Content-Type: application/json" \
  -d '{"ids":["id1","id2"],"apikey":"ih-..."}' \
  https://192.168.0.50:8443/api/tts/history/batch-delete
curl --cacert tproxy-ca.crt -X POST -H "Content-Type: application/json" \
  -d '{"ids":["id1","id2"],"apikey":"ih-..."}' \
  https://192.168.0.50:8443/api/tts/history/batch-download -o tts.zip
```

记录字段：`id`、`created`、`variant`、`text`、`language`、`speaker`、`instruct`、`file`、`duration`（音频时长）、`elapsed`（生成用时）、`size`。

### 状态与手动加载

- `GET /api/tts/status`：`loading/ready/error`、active/pending、三个模型状态、图像侧状态
- `GET /api/tts/voices`：预设音色和支持语言
- `POST /api/tts/load?apikey=...` / `POST /api/tts/unload?apikey=...`：手动加载/释放

### TTS 注意事项

- 单条文本 ≤2000 字；批量 ≤8000 字；参考音频 ≤60 秒 / ≤20MB
- 生成记录写入 TTS 专用语音库（`tts_audio` 表 + `output/tts/`），不写图像 `jobs`、不进图库；批量任务结果在 `output/tts/jobs/<job_id>/` 并以 ZIP 返回
- 图像与 TTS 不共存：图像请求会停 TTS 两个 worker，TTS 请求会停图像服务（单节点内按 `(server_id, gpu)` 互斥；多机下由中心放置到候选节点，跨节点可并行）；**0.40.17 起**同租约或 GPU 重叠的模型互斥、切换不打断在途请求，释放覆盖该租约曾使用/全部相关模型并做 GPU/进程/端口核验（fail-closed），配置收敛按域级 `(gid, gpus)`（任一启用模型仍支持卡集则保留租约，仅移除禁用/删除模型并保留 `used_profiles`，无任何启用模型支持时才整组释放）；详见 [域级租约规则](域级租约规则-2026-12-19.md)
- 首次加载约 8 秒（2 个 worker 各加载三个模型）；状态和排队可通过 `/api/tts/status` 查看（含 `workers[]`）
