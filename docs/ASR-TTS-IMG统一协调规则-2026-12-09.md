# ASR / TTS / IMG 统一协调规则

> **状态：已作废（历史参考），不要再按本文改代码。**
> 本文设计的是“按卡显存准入、允许跨类共卡、不默认整类互斥、公平不饿死”的模型；
> 现行规则是**四域整域互斥、允许饿死、一张卡同一时刻只驻留一个大模型**。
> 现行术语与关系见 [调度模型总览](调度模型总览-2026-12-11.md)，
> 域内细则见 [多域调度规则](多域调度规则-2026-12-10.md)。

日期：2026-12-09  
范围：ImageHub 的 IMG（图像）、TTS（语音合成）、ASR（语音识别）三类模型在同一台 GPU 服务器上的显存、驻留、排队、抢占、标签与可观测性规则。  
状态：已作废（历史参考）。

## 一、目标

1. **不 OOM**：任何加载/切换前按卡做显存准入，宁可排队也不赌。
2. **不杀在途**：活动请求、流式连接、已拿票未完成的请求不能被驱逐。
3. **可解释**：为什么排队、为什么切换、为什么拒绝，状态接口能看出来。
4. **公平**：高优先级可插队，但不能无限饿死低优先级。
5. **任务完成才切换**：ASR/TTS/IMG 互斥，清理只发生在当前类在途任务完成之后。
6. **统一标签**：`IMG` / `TTS` / `ASR` 三类在 API、UI、状态页用同一套语义。

## 二、术语

| 术语 | 含义 |
|---|---|
| 资源组 | 一组共用显存的 GPU，如 `gpu01` = GPU0/1；vLLM 的 GPU2/3 不在此组 |
| 类别 | `img` / `tts` / `asr` |
| 实例 | 一张卡上的一个模型进程，如一个 TTS worker、一个 ASR worker |
| 重模型 | IMG/TTS 主模型，单实例通常 4~22GB，一张卡同时只放一个 |
| 轻模型 | ASR 小模型，通常 1~6GB；仍与 IMG/TTS 互斥，不共卡 |
| 租约 | 请求获得的一次资源使用权，含类别、模型、优先级、过期时间 |
| 驻留集 | 当前每张卡上已加载的实例集合 |
| 活动 | `active > 0` 或流式连接未结束；活动实例不可驱逐 |
| 冷启动成本 | ASR < TTS < IMG/ComfyUI，用于排队/切换耗时预估 |

## 三、现状基线

- IMG 直连服务与 ComfyUI 共用 GPU0/1；vLLM 固定 GPU2/3。
- IMG 与 TTS 目前通过 BFF 的 `_arbiter_acquire/_arbiter_release` 做 FIFO 串行化：
  - 图像请求入口先停 TTS；
  - TTS 请求入口先等图像空闲并停直连/ComfyUI。
- TTS 网关内部：
  - `_service_ready` 按卡聚合 `WORKER_MEM`，需求 = 每卡 worker 数 × 单实例显存 + 2GB 余量；
  - `PER_CARD_MAX` 限制每卡实例数；
  - 同一时间只加载一个 TTS 模型，切换前卸载其它 TTS 模型；
  - `_pick_worker` 读 `/health.active`，优先空闲 worker，全忙选最闲、平票轮询。
- ASR 已接入，但 ASR/TTS/IMG 按本规则互斥：ASR 不能与 TTS/IMG 同时驻留。

> 现状是“IMG ↔ TTS 互斥”，本文把它升级为“按卡显存准入 + 分类驻留 + 统一排队”，不再默认整类互斥。

## 四、统一资源模型

### 4.1 GPU 归属

| GPU | 归属 | 说明 |
|---|---|---|
| 0/1 | IMG / TTS / ASR 共享资源组 | 按本文规则协调 |
| 2/3 | vLLM | 不参与本协调器，不接收 IMG/TTS/ASR |
| 其它 | 按 `resource_groups` 配置 | 允许后续扩卡 |

### 4.2 实例属性

每个实例注册时必须声明：

```json
{
  "id": "asr:qwen3-asr-1.7b:gpu0:0",
  "class": "asr",
  "model": "asr:qwen3-asr-1.7b",
  "gpus": [0],
  "mem_mb": 6000,
  "per_card_max": 2,
  "cold_start_ms": 15000,
  "priority": 5,
  "streaming": true,
  "ttl_s": 600
}
```

- `mem_mb` 必须是实测 + 余量，不能拿参数量估算；
- `per_card_max` 是该模型每卡实例上限；
- `cold_start_ms` 用于切换耗时预估；
- `streaming` 表示流式租约，不能被中途驱逐；
- `ttl_s` 是空闲回收时间，0 表示常驻。

### 4.3 显存准入公式

对每张卡 `g`：

```text
sum(resident[g].mem_mb) + incoming.mem_mb + margin_mb <= total_mb[g]
```

- `margin_mb` 默认 2048；
- 同一张卡上多个实例的 `mem_mb` 先相加，再与总显存比较；
- 空闲显存读不到时，**拒绝加载**，不猜测；
- 单实例需求本身超过卡容量时直接拒绝，不驱逐其它模型。

## 五、协调规则

### R1 分类驻留（互斥）

- 每个资源组内，**同一时刻只驻留一个类别**：IMG、TTS、ASR 三选一；
- IMG 重模型最多 1 个；
- TTS 同一时间最多 1 个模型族（不同 TTS 模型不共存）；
- **ASR 同类一次只驻留一个模型**，不同 ASR 模型不共存；
- ASR 不与 IMG/TTS 共卡；切换类必须先等在途任务完成，再卸载。

### R2 TTS 模型族互斥

- 同一 TTS 网关内，不同 TTS 模型不同时加载；
- 切换 TTS 模型前必须等当前 TTS 队列排空；
- 正在合成的 TTS 请求不能被新模型切换打断。

### R3 清理顺序

三类互斥后不再需要“共卡驱逐排序”，只按类切换：

1. 新请求拿全局号牌；
2. 等当前类 `active=0`、流式结束、租约释放；
3. 卸载当前类；
4. 加载目标类。

禁止清理：

- `active > 0` 的实例；
- 持有未释放租约的实例；
- 流式连接中的 ASR/TTS 实例；
- 正在转写/生成/加载/卸载中的实例。

> 关键：**清理发生在转换任务完成之后，不是请求到达时。**

### R4 跨类互斥

| 已驻留 \ 新请求 | IMG | TTS | ASR |
|---|---|---|---|
| IMG | 同模型可并行；不同 IMG 模型需切换 | 等 IMG 任务完成 → 卸载 → 加载 TTS | 等 IMG 任务完成 → 卸载 → 加载 ASR |
| TTS | 等 TTS 任务完成 → 卸载 → 加载 IMG | 同模型族内排队；换模型需排空 | 等 TTS 任务完成 → 卸载 → 加载 ASR |
| ASR | 等 ASR 任务完成 → 卸载 → 加载 IMG | 等 ASR 任务完成 → 卸载 → 加载 TTS | 同类一次一个模型；换模型等任务完成 |

原则：**互斥、排队、不抢占；活动任务永远不清理。**

### R5 不中途抢占

- 高优先级请求可以**插队**，但不能 kill 正在生成的请求；
- 需要让路时，等当前请求自然结束或超时；
- 只有显式取消、客户端断开、服务超时才能终止；
- 批量任务可设置 `cancelable=true`，允许在切换点被取消。

### R6 统一队列

- 每个资源组一个逻辑队列，三类请求共用号牌；
- 排序：`优先级` → `等待时长` → `FIFO`；
- 优先级：

| 优先级 | 典型请求 |
|---|---|
| P0 | 实时 ASR 流、短 TTS（≤30s）、交互式单图 |
| P1 | 普通 TTS、普通图像生成 |
| P2 | 批量 TTS、批量 ASR、批量图像 |

- 老化：等待超过 `aging_s`（默认 300s）提升一级，最高到 P0，防止饿死；
- 当前已加载目标可优先接单，但连续插队超过 `max_wait_s` 后必须让位一次；
- 每用户/Key 最多 `max_outstanding` 个未完成请求，超出 429；
- 队列总量超过 `queue_limit` 返回 429；等待超过 `queue_timeout` 返回 504。

### R7 租约与流式

- 请求进入调度即拿租约；租约包含 `class`、`model`、`priority`、`expires_at`；
- 流式 ASR/TTS 在连接期间持续续租；
- 客户端断开、超时、异常都必须释放租约；
- 租约未释放的实例不能被驱逐。

### R8 加载/卸载串行化

- 每张卡一把切换锁；
- 切换顺序：停止接单 → 等待活动归零 → 卸载 → 加载 → 健康检查 → 恢复接单；
- 切换前有 200~500ms 防抖，避免抖动；
- 加载失败回滚到上一个可用模型，并记录 `switch_failed`；
- 同一模型连续失败 3 次进入冷却，冷却期内直接排队或返回 503。

### R9 Worker 分配

- 总实例 = 勾选卡数 × 每卡 worker 数；
- 前 `per` 个实例落第一张卡，再落第二张卡，依次均分；
- audio.cpp 系列每卡固定 1 个实例；
- TTS 派活“谁空谁接”：优先 `active=0`，全忙选最小 `active`，平票轮询；
- ASR 流式请求按 `session_id` 粘滞到同一实例，避免断流重连；
- ASR 非流式可轮询/最闲优先。

### R10 空闲回收

- ASR：空闲 `ttl_s` 后回收，给 TTS/IMG 让路；
- TTS/IMG：当前类任务完成后，若队列有其它类等待，再卸载；
- 回收只发生在空闲实例上；
- 回收前记录 `last_used_at`，避免刚用完就卸。

### R11 故障与 OOM

- 实例 OOM/崩溃后标记 `unhealthy`，不自动无限重启；
- 重启退避：1s、5s、30s、5min，最多 3 次；
- OOM 不得通过驱逐活动实例来“恢复”；
- 连续 OOM 的模型进入 `degraded`，状态页显示原因；
- 孤儿进程启动时清扫，避免占卡。

### R12 API 命名空间

统一用前缀避免模型名冲突：

| 类别 | 前缀 | 示例 |
|---|---|---|
| IMG | `img:` 或现有短名 | `qwen`、`img:qwen` |
| TTS | `tts:` | `tts:voxcpm2`、`tts:indextts2-5` |
| ASR | `asr:` | `asr:qwen3-1.7b`、`asr:paraformer-zh` |

- `/v1/images/generations` 只接受 `img` 类；
- `/v1/audio/speech` 只接受 `tts` 类；
- `/v1/audio/transcriptions` 只接受 `asr` 类；
- 旧短名保留别名，但状态与日志统一显示命名空间。

### R13 能力标签

所有模型返回统一 `capabilities`，再用 UI 标签呈现：

```json
{
  "class": "asr",
  "capabilities": {
    "streaming": true,
    "timestamps": true,
    "language_id": true,
    "pinyin": false
  },
  "tags": ["ASR", "流式", "时间戳"]
}
```

TTS 继续使用 `preset / clone / design / style` 和「拼」「48kHz」标签；ASR 使用 `ASR`、`流式`、`时间戳`、`方言` 等标签；IMG 使用 `IMG`、`ComfyUI`、`ControlNet` 等标签。

### R14 可观测性

`/api/status` 必须同时给出三类：

```json
{
  "resource_groups": {
    "gpu01": {"gpus":[0,1], "resident":[...], "free_mb":[12000,11000]}
  },
  "queue": {"total":3, "by_class":{"img":1,"tts":1,"asr":1}},
  "models": {
    "img:qwen": {"state":"loaded","active":1,"mem_mb":21000},
    "tts:voxcpm2": {"state":"idle","active":0,"mem_mb":9000},
    "asr:qwen3-1.7b": {"state":"loaded","active":2,"mem_mb":6000}
  },
  "evictions": [{"time":..., "victim":"asr:...", "reason":"tts_admission"}],
  "switches": [{"time":..., "from":"...", "to":"...", "result":"ok"}]
}
```

指标至少包含：

- 每模型 `active`、`queue_depth`、`load_s`、`mem_mb`、`rtf`；
- 每卡 `used/free`、实例数；
- `evictions_total`、`oom_total`、`switch_fail_total`；
- 队列表头等待时长、P0/P1/P2 分布。

### R15 配置

```json
{
  "resource_groups": {
    "gpu01": {"gpus": [0, 1], "vram_margin_mb": 2048}
  },
  "classes": {
    "img": {"priority": 10, "max_heavy": 1},
    "tts": {"priority": 20, "max_heavy": 1},
    "asr": {"priority": 5, "max_light": 4}
  },
  "models": {
    "img:qwen": {"class":"img","gpus":[0,1],"mem_mb":21000,"per_card_max":1},
    "tts:voxcpm2": {"class":"tts","gpus":[0,1],"workers":1,"mem_mb":9000,"per_card_max":2},
    "asr:qwen3-1.7b": {"class":"asr","gpus":[0,1],"workers":2,"mem_mb":6000,"per_card_max":2,"streaming":true}
  },
  "scheduler": {
    "aging_s": 300,
    "max_wait_s": 600,
    "queue_limit": 500,
    "queue_timeout_s": 600,
    "switch_debounce_ms": 300,
    "max_retries": 3
  }
}
```

## 六、冲突决策表

| 场景 | 决策 |
|---|---|
| ASR 到达，TTS/IMG 活动 | ASR 排队；等 TTS/IMG 任务完成 → 卸载 → 加载 ASR |
| ASR 流式进行中，IMG/TTS 请求到达 | IMG/TTS 排队，等 ASR 流结束；不杀流 |
| TTS 到达，IMG 活动 | 排队；等 IMG 任务完成 → 卸载 → 加载 TTS |
| TTS 到达，ASR 活动 | 排队；等 ASR 任务完成 → 卸载 → 加载 TTS |
| IMG 到达，TTS/ASR 活动 | 排队；等当前类任务完成 → 卸载 → 加载 IMG |
| 两个 TTS 模型同时请求 | 先到先服务；切换需排空，后到排队 |
| 两个 ASR 模型同时请求 | ASR 同类一次一个：等当前 ASR 任务完成 → 卸载旧模型 → 加载新模型 |
| 高优先级 P0 到达，P2 批量活动 | 不抢占活动批量；P0 插队等待，P2 结束后优先 |
| 队列等待超过 max_wait | 老化提级；仍无法调度则返回 504 并说明原因 |

## 七、分阶段落地

### Phase 1：规则与标签（本文）

- 统一 `IMG/TTS/ASR` 标签；
- 文档、状态字段、模型注册表先统一；
- 不改变现有 IMG/TTS 行为。

### Phase 2：ASR 接入

- 新增 ASR 服务与模型注册表；
- 先按独立显存池运行；ASR 与 TTS/IMG 互斥，不共卡；
- 状态页增加 ASR 分区；
- 完成 Qwen3-ASR / Paraformer / SenseVoice 至少一个通道。
- 2026-12-09 进展：ASR 网关 :5577 已接入 Qwen3-ASR、Paraformer、SenseVoice、Whisper；租约/优先级仍在 Phase 3。

### Phase 3：统一协调器

> 2026-12-09 进展：IMG↔TTS、TTS↔ASR、IMG↔ASR 三个方向都已接入释放/等待逻辑；跨类统一号牌仍可继续收敛。

- 把 BFF 的 IMG/TTS 仲裁与网关的 TTS 调度合并为一个逻辑协调器；
- 引入租约、优先级、老化、按卡准入；
- 驱逐/切换记录进入审计。

### Phase 4：抢占与公平

- 支持 P0 插队、P2 可取消；
- 每用户配额、最大等待、饥饿保护；
- 端到端压测：IMG/TTS/ASR 混合、流式、批量。

### Phase 5：可视化

- 统一状态页展示三类模型、驻留集、队列、驱逐原因；
- 标签、颜色、文案统一：`IMG` / `TTS` / `ASR`。

## 八、验收标准

1. 混合压测 30 分钟无 OOM、无活动请求被驱逐；
2. ASR 与 TTS/IMG 不会同时驻留；状态页能显示当前类、排队类和切换原因；
3. TTS 换模型时排空，不打断在途请求；
4. P0 请求在 P2 批量结束后获得优先调度；无永久饥饿；
5. 所有拒绝都有明确原因（429/504/503 + reason）；
6. 状态接口能回答“现在哪张卡放了什么、为什么在排队、上次驱逐了谁”。

## 九、非目标

- 不做跨机调度；
- 不做模型热迁移；
- 不把 vLLM GPU2/3 纳入本协调器；
- 不在本阶段做 ASR 模型精度评测（见 `docs/ASR模型调研-2026-12-09.md`）。

## 十、参考

- `docs/TTS调度逻辑说明.md`：TTS 号牌调度、每卡 worker、切换与门控；
- `docs/TTS拼音能力实测-2026-12-08.md`：TTS 能力标签与实测；
- `docs/ASR模型调研-2026-12-09.md`：ASR 选型与 3090 部署建议；
- `queue_sched.py`：号牌队列、优先级、防抖、超时；
- `app.py` 的 `_arbiter_acquire/_arbiter_release`、`_tts_begin_request`、`_image_session`；
- `tts_multi/gateway.py` 的 `_service_ready`、`WORKER_MEM`、`PER_CARD_MAX`、`_pick_worker`。

## 四域统一调度实现（2026-12-10）

IMG / VID / TTS / ASR 现在共用同一套 `queue_sched` 语义：

```text
hot 判定：
  IMG/VID  = _state.loaded + 服务健康
  TTS      = _resident + worker 健康回退（快照丢失时扫 worker）
  ASR      = _loaded_workers(model)（直接查 worker /health）

放行顺序：
  当前目标/hot 队列非空 → 先放行同模型请求（插队）
  当前目标彻底空闲     → 多数派选下一个目标
  切换前防抖、可取消；等待超过 queue_timeout 返回 504
```

关键点：

- **ASR 已接入 queue_sched**（原先只有自己的 `_ensure` 锁）：转写请求持有租约直到 worker 返回，期间不会被切换；已加载的 ASR 模型优先。
- **拿票 ≠ 运行**：VID 任务拆成 `waiting → starting → running`，`/api/status.queue.targets` 增加 `reserved`；队列芯片在未加载时显示「准备中」。
- **等待上限统一**：视频等 TTS、ASR 等图像、TTS 等图像都用设置里的 `queue_timeout`（默认 600s）。
- **TTS 死锁修复**：
  - `_gateway_idle` 只看 hot 模型上的 active，非 hot 的 active 属于“等图像”排队；
  - `_hot_target` 在 `_resident` 为空时扫 worker 健康，恢复“已加载模型优先”，避免误切 indextts2。
- **单目标并发**：ASR 并发 = worker 数；Tela 池并发 = 实例数；其余直连/ComfyUI 固定 1。

仍待完善：`queue_sched` 内部仍是“admit 即 active”，`reserved` 是对外派生态；真正的 reserved→active 两阶段需要改调度器内部。
