# IMG/VID/TTS 按组租卡运行规则

最后更新：2026-12-17

状态：**用户已确认口径，规划/实施中。截至本记录（2026-12-17）仅 0.39.88 已部署 50/71/70（代码 HEAD `7338f2f`），本次未部署新代码**。0.39.88 已具备中心 `placement.group_candidates` 与节点 `_img_group_*` / `_tts_group_*` 及“组释放核验仅判定本域残留进程”修复；IMG/VID 同模型多组并行与干完退租、ComfyUI/容器多组隔离、TTS 同模型多组/容量验证、71 依赖补齐与 ComfyUI-only 模型清理仍待实施与验收，不得据此宣称已完成或已上线。

相关文档：
- 设计权威：`docs/superpowers/specs/2026-12-17-multi-server-placement-design.md`（§4–§6、§12.4、§22）
- 实施计划：`docs/superpowers/plans/2026-12-17-multi-server-placement.md`（文末后续计划）
- 同规则参照：`docs/ASR多卡按组运行与租约容量规则-2026-12-17.md`
- 方案与术语：`docs/GPU卡池多机调度方案-2026-12-14.md`、`docs/调度模型总览-2026-12-11.md`、`docs/多域调度规则-2026-12-10.md`
- 配置表说明：`docs/中心GPU调度配置-OCR-MinerU与PaddleOCR接入要求-2026-12-16.md`（第 12 节）

---

## 1. 目标语义（用户原话整理）

1. **所有 IMG/VID/TTS 模型按组租卡**：同模型可以在不同 GPU 上并行运行不同组；**一个任务只租一个组**；组内容量按 `workers_map` / `concurrency`；组容量已满时中心租下一组；**干完退租**。
2. **多卡模型必须整组租同一服务器上的多卡**：`cards > 1`（如 IMG 的 qwen/moss/edit `cards=2`、VID 的 h3ray `cards=2`）时，必须同一台服务器同时有 `cards` 张空闲卡才能租到整组；缺一张卡就没有该组候选。71 只有单卡，**71 单卡不候选**。
3. **71 不运行 ComfyUI**：把 71 上 ComfyUI-only 模型 `flux2klein`、`nemotron` 去掉——中心 71 IMG `model_enabled` 置 false，中心 IMG `models` 表本来也无它们；不要为 71 补 ComfyUI 依赖。71 的 IMG/VID 先补齐非 ComfyUI 依赖后上线（从 70 只读复制 `/opt/sd.cpp`、Docker 镜像 `tela:0.5.18*` 与 `raylight:2x3090`；71 已有 zimage/kandinsky6/tela-models 权重与 `tools` 脚本）；同时把 71 `qwen3-asr` 的 `/opt/vLLM/asr/.venv` 中 `huggingface-hub` 0.32.0 → 0.34.4 修复纳入本次依赖补齐。
4. **71 最终可运行范围**：IMG `zimage`/`h3`/`h3t`（`cards=1`）；VID `h3v`/`k6`（`cards=1`；`h3ray` `cards=2` 不候选）；TTS 12 模型（原生，无 Docker）；ASR 5 模型；OCR/PADDLEOCR 保持。IMG 的 `qwen`/`moss`/`edit` 在 71 因 `cards=2`、单卡不候选。

## 2. 基本概念与术语

| 概念 | 规则 |
|---|---|
| 租约组 | 键 `(server_id, domain, group_id)`；不可变形状 `gpus / workers / workers_map / mem_budget_mb / cards / capacity`；`group_id` 由 `placement.make_group_id(domain, model, gpus)` 按域、模型、成员卡集确定性生成；不跨机、不扩缩容、不部分退租 |
| `cards=1` 每卡一组 | 模型配置卡中每张正 worker 且非 reserved 的卡各形成一个独立单卡组；同模型多张卡 = 多个组，可分别租用/共享容量/并行 |
| `cards>1` 同机整组 | 从同一服务器有效配置卡中选 `cards` 张卡组合成一个组（`itertools.combinations`）；缺卡无候选，不存在半组、跨机拼卡、只退部分卡 |
| 容量 capacity | `cards=1`：`capacity = workers_map[g]`（该卡 worker 数）；`cards>1`：配置了正 `concurrency` 时 `capacity = min(concurrency, total_workers)`，否则 `capacity = max(1, total_workers // cards)`；`workers = Σ workers_map[g]` |
| 组内排队/并发 | 组的有效容量即该组可同时承接的请求数；前 `capacity` 个任务复用同一热组（节点 `users` 递增），第 `capacity+1` 个请求该组 `remaining_capacity<=0` 被过滤，中心选择下一组或中心放置等待；组内按域队列/并发执行 |
| 干完退租 | 组内最后一个请求结束、在途引用归零（节点 `users==0`）→ 组停止新放置（`stopping`）→ 只停/卸载本组卡上的该组服务或 worker → 卸载与显存/进程核验通过 → 向中心整组 `release` → 卡退回空闲。单请求失败绝不释放仍有其它引用的共享组；当前 ASR/TTS 已按此实现，IMG/VID 仍保留 resident 组（见 §3.3 缺口） |
| 跨域同卡互斥 | 互斥键 `(server_id, gpu)`；同一时刻一张卡只属于一个域（IMG/VID/TTS/ASR/OCR/PADDLEOCR 之间互斥）；跨域让路仅针对冲突 GPU，不冲突的其它组继续运行；多卡组要求全部成员卡空闲 |
| 同模型多组并行 | 同一模型在不同 GPU（同机不同卡组或跨服务器组）上并行不同组，各自独立租约、独立加载、独立释放；目标要求 IMG/VID/TTS 也具备此能力（当前节点侧存在单实例限制，见 §3.3） |
| 热组复用 | 已有同形状 active 租约且剩余容量 > 0 的组；新请求复用同一租约组（不新建租约）；中心在途 placement 占用计入 `remaining_capacity`，不能只依赖最多 5s 滞后的心跳 `active` |

## 3. 当前现状（0.39.88 已部署，2026-12-17）

### 3.1 已具备

- **中心**：`placement.group_candidates` 生成不可变组候选（`cards=1` 每卡一组、`cards>1` 同机组合、缺卡无候选、容量按 `workers_map`/`concurrency`）；`rank_candidates` 动态打分；`PlacementManager` 独立等待、预分配、adopt、tombstone；在途 placement 占用计入组剩余容量；节点模型级心跳（`models[]`）5s 节拍、15s 失效；0.39.83 起删除 `domain_targets` 静态路由与受管域 `DOMAIN_URL` 回退；0.39.87 起 IMG/VID/TTS/ASR 业务路由按模型级候选/中心放置。
- **节点 BFF**：`_img_group_*`（IMG/VID adopt、按组形状校验、绑定真实服务用卡、请求引用、续期、释放核验与重试）、`_tts_group_*`（TTS 组 adopt、网关 group scope `hard/hold` 卸载与健康核验、`users==0` 即整组释放）、`_asr_group_*`（ASR 单卡组按容量运行）；跨域让路按目标 GPU 冲突收敛；受信 `X-Aster-*` 头只由中心注入、客户端同名头剥离。
- **0.39.88 释放核验修复（已部署 50/71/70，代码 HEAD `7338f2f`）**：`_asr_group_release_verified` 只按 ASR worker 标记判定残留；`_tts_gpu_release_verified` 按 TTS 标记判定；IMG `_img_group_gpus_clear` 按 IMG/VID 服务 argv 标记（含共享 `kandinsky6_service:app`、ComfyUI 路径）判定；同卡常驻外部 MinerU/PaddleOCR/ComfyUI 不再误阻塞本域组释放；`nvidia-smi` 不可用、argv 不可读/为空、标记计算异常均 fail-closed 拒绝释放。生产 ASR 多任务实测 3 卡分配、干完退租恢复、无残留租约。
- **71 已配置现状（0.39.87 部署时）**：71 ASR `managed=true`，5 模型 `gpus:[0]`、`cards=1`；71 TTS `managed=true`，12 模型 `gpus:[0]`、`tts_gpu_workers {"0":1}`；71 IMG `managed=true`（qwen `enabled=false`；zimage/h3/h3t `cards=1`；moss/edit `cards=2` 且仅 `gpus[0]`，不会成为组候选）；71 VID `enabled=false`；OCR/PADDLEOCR `enabled=true`；71 `asr-multi` 已启用；70+71 ASR 3 卡候选就绪。

### 3.2 目标运行范围（71）

| 域 | 模型 | `cards` / 条件 | 说明 |
|---|---|---|---|
| IMG | `zimage`、`h3`、`h3t` | `cards=1` | 71 单卡可成为组候选；`h3` 用 sd.cpp，`h3t` 用 Tela |
| IMG | `qwen`、`moss`、`edit` | `cards=2` | 71 仅单卡，不产生候选；不租半组 |
| IMG | `flux2klein`、`nemotron` | ComfyUI-only | 71 不运行 ComfyUI，移除/禁用 |
| VID | `h3v`、`k6` | `cards=1` | 71 单卡可成为组候选；`h3v` 用 Tela，`k6` 用 Kandinsky6 |
| VID | `h3ray` | `cards=2` | 71 单卡不候选；镜像按依赖清单补齐但不启用为候选 |
| TTS | 12 模型（`qwen3-tts`、`moss-vg`、`cosyvoice3`、`indextts2`、`indextts2-5`、`breeze-tts`、`fish-s2-pro`、`gpt-sovits`、`moss`、`moss15`、`moss15-8b`、`voxcpm2`） | 每卡 worker 配置；71 `gpus:[0]` | 原生运行，无 Docker |
| ASR | `qwen3-asr-1.7b`、`paraformer-zh`、`sensevoice-small`、`whisper-large-v3-turbo`、`granite-speech-4.1-2b` | `cards=1`；71 `gpus:[0]` | 修复 ASR venv 后 71 qwen 恢复；其它 ASR 模型逐一验证 |
| OCR/PADDLEOCR | 保持现有 | 保持 | 外部 MinerU/PADDLEOCR/Agent 未接入中心多机调度，新命名空间按设计返回 503 |

### 3.3 已知缺口（待实施/待验证）

1. **IMG/VID 直连服务单实例与端口按 `svc_key`**：`SERVICES` 中每个 `svc_key` 固定单端口（如 `zimage` 5565、`qwen` 5566、`moss` 5567、`h3`/`h3t` 相关端口、`edit` 5560）；`_SERVICE_GPUS` 为 `svc_key -> 单组 GPU`。`_img_group_bind_ctx` 绑定新组时会 supersede 同 `svc_key` 的既有组（ComfyUI 同模型例外）。因此同一节点同一模型的 `cards=1` 多组（如 zimage 在 GPU0/GPU1 两组）目前无法真正并行运行；中心候选生成也未排除“同节点同 `svc_key` 已被另一组占用”的组合。需为同模型多组做按组实例/端口/槽位隔离，或在中心候选与心跳侧显式只暴露一个可并行组，禁止静默抢占在途组。
2. **ComfyUI/容器单实例命名**：ComfyUI 为单进程（`ensure_comfy` / `_comfy_lock`），容器服务命名固定（`imagehub-h3t`、`imagehub-h3v`、`imagehub-h3v2`、`raylight-h3` 等），一个容器名只能承载一个组；实例池模型 `h3v`（槽 `h3v`/`h3v2`）与 `k6`（槽 `k6`/`k6b`/`k6c`/`k6d`）需按组卡选槽并保证同模型多组、跨域让路与释放核验不串组。ComfyUI 多组并行（同模型或不同模型）需按可见 GPU 与组绑定逐项验证或明确限制为一次一组。
3. **IMG/VID `users==0` 未干完退租**：当前 `_img_group_release_ref` 请求结束后对 `resident` 且绑定服务仍存活的组保留（仅非驻留、`release_pending`/`releasing`、服务停止或探针失败时推进释放），与用户确认的“干完退租”不一致；需改为按组 `users==0` → `stopping` → 停止本组服务/容器 → 卸载/显存核验 → 整组 release（不影响其它组）。
4. **TTS 同模型多组/容量待验证**：`_tts_group_*` 已按组 adopt 与 `users==0` 释放、网关按 group scope `hard/hold` 卸载；但同一模型多个组（同机不同卡组或跨 70/71）并行时，组容量（每卡 worker 数）、组内队列目标、`TTS_WORKERS`/port 分配、心跳组级 active/queue 与释放核验需端到端验证；TTS 心跳需确认不把模型级数据重复到每个组。
5. **IMG/VID 组级心跳指标**：当前 `_node_obs_img_models` 每组一条记录，但 `active`/`queue`/`oldest_wait_s` 仍按模型级队列汇总后写入各组（仅 `loaded`/`actual_gpus`/`available` 按组区分），与 ASR/TTS 的组级口径不一致；需按组统计或明确口径，缺测/非法不伪造 0。
6. **71 依赖缺口**：缺 `/opt/sd.cpp`（`h3` sd-server）与 Docker 镜像 `tela:0.5.18*`、`raylight:2x3090`；71 `qwen3-asr` 因 `/opt/vLLM/asr/.venv` 中 `huggingface-hub==0.32.0` 不满足 `transformers` 要求（`>=0.34,<1.0`）启动 ImportError / 503“组加载失败”；71 现有 IMG/VID 配置需按 §4 清理并验证候选与依赖。
7. **71 外部 ComfyUI 进程与常驻 OCR/PA**：0.39.88 仅修复释放核验不误判，未改变同卡外部/跨域进程的显存与互斥治理；71 不部署/不启用 ComfyUI；同卡外部 MinerU/PaddleOCR 仍常驻，跨域互斥需按既有规则处理。

## 4. 71 清理与依赖补齐清单（规划/实施中）

> 原则：从 70 **只读复制**（不修改 70 的文件、镜像、配置或进程），71 不补任何 ComfyUI 依赖。

### 4.1 ComfyUI-only 模型清理

- 71 不运行 ComfyUI：不安装 ComfyUI、不启动 `comfyui-h3`、不准备 `flux2klein`/`nemotron` 权重或工作流。
- 中心 71 IMG `model_enabled` 将 `flux2klein`、`nemotron` 置 `false`；中心 IMG `models` 表本来也无它们（不应新增行）。节点本地如有旧 `model_enabled` 残留，随中心下发/配置同步清理或保持禁用，不进入有效模型与组候选。
- 71 对 `flux2klein`/`nemotron` 的请求不应产生候选，也不得回退到不可用的 ComfyUI 路径。

### 4.2 依赖补齐与修复

| 项目 | 71 当前状态 | 动作 | 用途 |
|---|---|---|---|
| `/opt/sd.cpp` | 缺失 | 从 70 只读复制同路径（含构建产物 `build/bin/sd-server` 与所需运行库/模型配置） | IMG `h3`（sd.cpp，5568） |
| Docker 镜像 `tela:0.5.18*` | 缺失 | 从 70 只读复制（`docker save`/`load` 或等价只读方式，逐镜像核对 tag/digest） | IMG `h3t`、VID `h3v`（Tela） |
| Docker 镜像 `raylight:2x3090` | 缺失 | 从 70 只读复制并核对 tag/digest | VID `h3ray` 依赖完整性；71 单卡 `cards=2` 仍不候选 |
| zimage 权重 | 已有 | 只读核对路径/权限/哈希，不重复拷贝 | IMG `zimage` |
| kandinsky6 权重 | 已有 | 只读核对路径/权限/哈希，不重复拷贝 | VID `k6` |
| tela-models 权重 | 已有 | 只读核对路径/权限/哈希，不重复拷贝 | IMG `h3t`、VID `h3v` |
| `tools` 脚本 | 已有 | 只读核对脚本与 systemd/wrapper 路径、权限 | 运维/启停脚本 |
| `/opt/vLLM/asr/.venv` `huggingface-hub` | `0.32.0`（不满足 `transformers` 要求 `>=0.34,<1.0`，qwen3-asr worker ImportError / 503） | 升级至 `0.34.4`（含依赖兼容核对），核验 `transformers` 可导入、`qwen3-asr-1.7b` worker 能启动并完成一次转写 | ASR 71 `qwen3-asr-1.7b`；其余 4 个 ASR 模型逐一验证 |
| ComfyUI 及 flux2klein/nemotron 依赖 | 不适用 | **不安装、不补齐** | 71 不运行 ComfyUI |

### 4.3 71 上线前置与验收范围

- 71 中心配置：IMG 域 `managed`/`enabled` 按最终范围开启，`zimage`/`h3`/`h3t` `cards=1`；`qwen`/`moss`/`edit` 明确 `cards=2`（单卡不候选）或按用户决定保持禁用；`flux2klein`/`nemotron` 禁用/无量表行；VID 域开启后 `h3v`/`k6` `cards=1`、`h3ray` `cards=2`（单卡不候选）；TTS 12 模型、ASR 5 模型保持受管；OCR/PADDLEOCR 保持。
- 71 每张卡仍按 `(server_id, gpu)` 与 OCR/PADDLEOCR/TTS/ASR 互斥；71 不因补镜像而启用 ComfyUI 或双卡模型。
- 部署/变更仍走维护窗口（drain → 三次空闲 → 部署 → 只读验收 → release），不在本记录中执行。

## 5. 分层职责

### 5.1 中心

- 有效配置：按 `servers[].domains[domain].models[model]` 统一解析模型 `enabled`、`gpus`、`workers_map`、`cards`、`concurrency`；域/模型启用与 worker=0 分离；reserved 卡不参与组生成。
- 组生成与放置：`placement.group_candidates` 生成 `cards=1` 每卡独立组、`cards>1` 同机整组组合；`rank_candidates` 按等待压力 `(active+queue)/有效 worker 配额` → 剩余容量 → 最老等待 → 热租约平局加分排序；禁止按服务器 ID/IP/固定比例分流。
- 容量与在途：`remaining_capacity = capacity − max(心跳 active, 中心在途 placement 占用)`；在途占用覆盖已分配/已发送/已 adopt 未 finish/未过期请求；请求结束/超时/撤销释放占用；容量满的组不再进入候选，超容量中心预分配/租用下一组或进入中心放置等待（超限 429、超时 504）。
- 多卡整组：只在同一服务器满足 `cards` 张同时空闲候选卡时生成组并原子授予；缺卡无组、不跨机、不半组。
- 配置变更：禁用模型/域、移除 GPU、修改 `cards`/`workers_map`/`concurrency` 只停止旧形状的新放置，不直接删除/释放 active/unknown 旧组；旧组按“停止放置→在途归零→卸载核验→整组释放”退出。
- 心跳契约：仅使用新鲜（5s 节拍、15s 失效、未来 5s 容差）且字段完整的 `models[]` 组记录；缺失/非法不伪造 0，不把未接入模型心跳的节点标为多机就绪；同域存在 unknown/draining/expired 时新组/新放置 fail-closed。

### 5.2 节点 BFF

- adopt 校验：`_img_group_binding_plan` / `_tts_group_binding_plan`（及 ASR 对应逻辑）用本地有效配置的 `group_candidates` 校验 `group_id`、`gpus`、`workers`、`mem_budget_mb` 完全匹配；不匹配返回未执行 `not_admitted(400)`，绝不二次 acquire。
- 组生命周期：adopt 成功后只加载/绑定该组卡的服务或 worker；组内请求引用计数累加；`users==0` 时停止本组新放置、只停/卸载本组卡资源、做本域残留进程与显存核验（fail-closed）后向中心整组 release；其它组不受影响；单请求失败不释放共享组。
- 同模型多组隔离：每个组独立的服务实例/槽位/容器/端口或显式拒绝不可并行组合；禁止同 `svc_key` 后绑定组静默 supersede 仍在途组；组卡与真实服务用卡必须一致（`_SERVICE_GPUS` / ComfyUI 可见 GPU / Docker 容器身份）。
- 跨域让路：只停止/卸载与目标组卡冲突的其它域组或 legacy worker；多卡目标要求全部成员卡空闲；遵守“等空闲→卸载→核验显存释放”顺序；不冲突组继续运行。
- 心跳：按不可变组每组上报一条 `models[]` 记录；`active`/`queue`/`oldest_wait_s` 组级口径（不得把模型级 active 重复写入多组），`loaded`/`actual_gpus` 仅在该组全部 worker 加载且实际用卡恰等于组卡时为真；能力标志 `placement_adopt=1`、`center_placement=1`；缺测/非法不伪造 0。
- 释放核验（0.39.88 已部署）：只按本域/本组服务标记判定残留进程；同卡其它域/外部进程不阻塞；`nvidia-smi` 不可用、argv 不可读/为空、标记计算异常均 fail-closed。
- 配置变更/重启：配置收敛对旧组停止放置并按核验后释放；重启后恢复账本/重新 adopt；TTL 到期只转 unknown、卡继续占用，不凭内存标志自动释放。

### 5.3 执行层（服务、实例池、TTS/ASR 网关）

- IMG/VID 直连服务：按组 `CUDA_VISIBLE_DEVICES` 绑定组卡；同模型多组需多实例/多槽位（池化或按组端口块），组释放只停本组实例/容器；`h3ray` 必须双卡组；ComfyUI 单进程/固定可见 GPU，组卡必须与 ComfyUI 可见卡一致，单实例不能并行承载多个组。
- TTS：`qwen3-tts` 本地 worker 按组卡/specs 绑定与停止；其余 11 模型经网关按 group scope 加载/路由/卸载（`hard/hold`、hold_token、健康核验），同模型多组需网关按组隔离 worker/端口/队列；原生运行，无 Docker。
- ASR：按既有 Task 9b 规则（单卡按组、网关组作用域、固定 `(model,gpu)` 端口块）保持；修复 71 ASR venv 后 71 qwen 参与 ASR 组候选。
- OCR/PADDLEOCR：外部 MinerU/PADDLEOCR/Agent 未接入；不在本次改动范围，中心命名空间对外仍按设计返回 503。

## 6. 容量、候选与心跳字段

### 6.1 组形状与容量（中心配置）

```text
group = {
  group_id: make_group_id(domain, model, gpus),  # 确定性，1~64 位
  gpus: [int, ...],          # cards=1 单卡；cards>1 同机 cards 张
  cards: int,
  workers_map: {gpu: n},     # 每卡 worker 数
  workers: sum(workers_map), # 总 worker 数
  capacity: int,             # cards=1: workers_map[g]；cards>1: min(concurrency,total) 或 max(1,total//cards)
  mem_budget_mb: int
}
```

- 有效容量只由组形状与配置决定；心跳不新增 capacity 字段，中心用配置组 `capacity` 减占用计算 `remaining_capacity`。
- `cards=1` 示例：zimage 配 `gpus:[0,1]`、`workers_map:{"0":1,"1":1}` → 两个组：GPU0 组容量 1、GPU1 组容量 1。
- `cards=2` 示例：qwen 配 `gpus:[0,1]`、`workers_map:{"0":1,"1":1}`、`concurrency:1` → 一个整组 `gpus:[0,1]`、`capacity=1`；71 仅有 `gpus:[0]` 时无候选。

### 6.2 模型级/组级心跳 `models[]`

节点心跳每个不可变组一条记录，字段沿用设计 §12.4：

```json
{
  "model": "zimage", "group_id": "grp-...",
  "active": 0, "queue": 0, "oldest_wait_s": 0.0,
  "workers": 1, "available": true,
  "loaded": false, "actual_gpus": [0],
  "placement_adopt": 1, "center_placement": 1
}
```

- `available`：配置存在、域/模型启用且节点支持该组形状/资源可用（冷组可 `available=true, active/queue=0, loaded=false`）。
- `active`：该组在途请求数（组级）；`queue`、`oldest_wait_s`：该组等待口/最老等待（缺测/非法跳组，不伪造 0）。
- `workers`：组 worker 数；`loaded`/`actual_gpus`：仅该组全部 worker 已加载且实际加载用卡恰等于组卡时为真/对应卡列表。
- `placement_adopt=1` 且 `center_placement=1`：支持中心放置/adopt；旧节点缺标志不被选中。
- 失效规则：目标节拍 5s，超过 15s 未更新或时间戳超前 >5s 视为失效；失效/缺字段不得选为候选。

### 6.3 候选过滤与打分（按组）

1. 服务器启用、未 drain；域启用；模型行 `enabled=true`；存在有效组（`cards=1` 单卡组 / `cards>1` 同机整组）；Agent/令牌/目标端口契约可用。
2. 组 `remaining_capacity>0`（可复用热组/已有 active 租约），或当前服务器满足整组空闲卡（新建租约）；多卡缺一张即无候选。
3. 输入数据亲和（如已有 `voice_id` 必须去持有节点）为硬约束；请求结果/历史读取按对象定位原节点，不参与负载打分。
4. 排序：等待压力 `(active+queue)/有效 worker 配额` 低者 → 可满足形状的剩余容量高者 → 最老等待公平保护 → 热租约仅作平局加分；候选 >3 时用 Power of Two Choices。
5. 在途 placement 占用与心跳 `active` 取保守较大值扣除；释放/超时/撤销后归还。

## 7. 生命周期、时间线与异常

### 7.1 正常时间线

设 70 有 GPU0/GPU1 两张卡，zimage `cards=1`、每卡容量 1；71 有 GPU0 一张卡：

1. 任务 #1 到达 → 中心候选 70 GPU0 组、70 GPU1 组、71 GPU0 组（若 71 已上线且配置启用）；按打分选一组 → 预分配不可变租约 → 转发携带 placement/组形状受信头 → 节点 adopt → 节点只在组卡上启动该组服务 → 生成 → 完成。
2. 任务 #2 与 #1 同时到达且 GPU0 组容量已满 → GPU0 组被过滤 → 中心选 GPU1 组（同机不同卡）或 71 GPU0 组（跨机）→ 新建租约并并行执行。**目标要求同模型多组可并行**（当前受 §3.3 单实例缺口限制）。
3. 每组 `users==0` → 停止该组新放置 → 只停该组卡服务/ worker → 卸载/显存与进程核验 → 整组 release → 该卡空闲，可被同模型新组或其它域使用；其它组继续运行不受影响。
4. 多卡模型（qwen/moss/edit `cards=2`、h3ray `cards=2`）：仅当某服务器同时有 2 张空闲候选卡时组成整组并授予；71 单卡无候选；70 若仅 1 张空闲则等待/选其它满足条件的服务器，不租半组。

### 7.2 异常与边界

| 场景 | 处理 |
|---|---|
| 配置/形状不匹配或组不匹配 | 节点 adopt 前校验失败返回未执行 `not_admitted(400)`（`executed:false`）；中心仅在尚未发送/确认未执行时换候选或重新等待；记录 attempt 作废，不复用 |
| 组加载失败 | 已 adopt 后加载失败不得包装为 `not_admitted`，不换机重放；节点保留本地组记录并按停止放置→卸载核验→释放重试清理，错误如实返回（如 503/500）；单请求失败不释放仍有其它引用的共享组 |
| 客户端取消/断连/超时 | 等待队列中的 placement 取消并清理；已发送/已 adopt 的结果不明不重放；请求引用释放，`users==0` 时推进整组释放，不留租约/占用泄漏 |
| 中心/节点配置变更 | 禁用模型/域、移除 GPU、改 `cards`/`workers_map`/`concurrency`：旧形状停止新放置；旧 active/unknown 组按在途归零→卸载核验→整组释放退出；形状不可变，不扩缩容、不部分退租（71 移除 flux2klein/nemotron 同此路径） |
| 节点重启 | 内存中租约/组账本与在途请求不持久化；重启后按中心 adopt/续期恢复已 adopt 组，未完成任务标记 interrupted；active 租约 TTL 到期转 unknown 继续占卡，只有节点/管理员显式确认后才释放；旧进程残留按 fail-closed 核验，不冒充已释放 |
| TTL 到期/未知 | TTL 到期只把租约转 unknown，卡继续占用；同域存在 unknown/draining/expired 时新组与新放置 fail-closed，不伪造 0/可用 |
| 跨域争卡 | 同一 `(server_id,gpu)` 只允许一个域；冲突时按 GPU 粒度让路（停/卸载冲突组→显存核验→新域加载），不冲突组不受影响；多卡组要求整组卡空闲 |
| 71 依赖缺失或 venv 不匹配 | 缺失 `/opt/sd.cpp`/镜像或 ASR venv 不满足时对应模型不能加载/候选不得声明可用；qwen3-asr 修复前 71 请求返回 503 属已知现状，修复后须实测通过才计入可用候选 |

## 8. 验收清单（规划/实施中，均待实施后勾选）

> 以下为本次确认口径对应的验收项；截至 2026-12-17 除 §3.1 已部署的 0.39.88 能力外，以下项均未宣称通过，保持未勾选。

- [ ] 同模型 `cards=1` 多组：70 GPU0 与 GPU1 各自独立租约、独立加载/运行/心跳/释放，两个请求真正并行（不互相 supersede）；跨 70/71 同模型组同样独立并行。
- [ ] 组容量：`capacity` 来自 `workers_map`（单卡）或 `concurrency`/`workers_map`（多卡）；前 `capacity` 个并发复用同一租约（租约 ID 相同、`users` 递增），第 `capacity+1` 个租下一组或中心等待；不超额放置。
- [ ] 干完退租：组 `users==0` → 只停止/卸载本组卡资源 → 核验无本域残留进程/显存释放 → 中心整组 release → 卡空闲；其它组不受影响；单请求失败不释放共享组。
- [ ] 多卡整组：qwen/moss/edit `cards=2` 与 h3ray `cards=2` 整组同机原子授予；缺 1 张卡无候选、不跨机/不半组；71 单卡对上述模型无候选。
- [ ] TTS 12 模型按组：组内容量、同模型多组隔离、网关 group scope `hard/hold` 卸载与健康核验、`users==0` 释放、心跳组级 active/queue 均验证通过。
- [ ] 心跳字段：每组独立 `model/group_id/active/queue/oldest_wait_s/workers/available/loaded/actual_gpus/placement_adopt/center_placement`；不把模型级 active 复制到多组；缺测/非法不伪造 0；IMG/VID 组级指标修复。
- [ ] 跨域：IMG/VID/TTS/ASR/OCR/PA 同卡互斥；让路只停冲突 GPU/组；多卡组要求全卡空闲；不冲突组继续运行。
- [ ] 异常：配置形状不匹配 `not_admitted`、加载失败不换机、取消无泄漏、配置变更旧组收敛释放、节点重启/unknown/TTL 不误释放、核验 fail-closed。
- [ ] 71 清理：71 无 ComfyUI 进程/服务；`flux2klein`/`nemotron` 在 71 非候选（中心 `model_enabled=false`、IMG models 表无行）；请求不误入 ComfyUI。
- [ ] 71 依赖：`/opt/sd.cpp`、`tela:0.5.18*`、`raylight:2x3090` 从 70 只读复制完成且 70 无变更；zimage/kandinsky6/tela-models 权重与 tools 脚本核对通过；71 `/opt/vLLM/asr/.venv` `huggingface-hub==0.34.4`，`transformers` 可导入，`qwen3-asr-1.7b` 启动并完成转写，其余 ASR 模型逐一验证。
- [ ] 71 最终范围：IMG `zimage`/`h3`/`h3t`、VID `h3v`/`k6`（`cards=1`）可候选并完成真实生成；`qwen`/`moss`/`edit`/`h3ray` 不候选；TTS 12 模型、ASR 5 模型、OCR/PADDLEOCR 保持；71 单卡跨域互斥正常。
- [ ] 权限/审计：两个普通用户 + 管理员隔离、客户端 `X-Aster-*`/`server_id` 伪造剥离、审计记录不变。

## 9. 实施阶段与状态

| 阶段 | 内容 | 状态 |
|---|---|---|
| 0 | 0.39.88 部署：ASR/TTS/IMG 释放核验仅判定本域残留进程 | **已完成并已部署 50/71/70（2026-12-17，代码 HEAD `7338f2f`）** |
| A | 71 清理 ComfyUI-only 模型 + 只读复制依赖 + ASR venv 修复 + 配置校正 | 待实施 |
| B | IMG/VID 按组并行：同模型多组服务/容器/端口隔离、`users==0` 干完退租、组级心跳指标 | 待实施 |
| C | TTS 同模型多组/容量、组级心跳与释放核验端到端验证 | 待实施/待验证 |
| D | 测试、独立审查、维护窗口部署与 §8 验收 | 待实施 |

> 截至 2026-12-17，本次仅新增/更新文档，未部署新代码；0.39.88 已部署的事实保持不变。
