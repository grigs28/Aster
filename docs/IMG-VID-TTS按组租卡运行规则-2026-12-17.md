# IMG/VID/TTS 按组租卡运行规则

最后更新：2026-12-19

状态：**0.40.21/0.40.22 现行口径：IMG/VID/ASR/TTS 统一按 GPU 组整组空闲 15 秒退租并释放显存（已部署 50/71/70）；0.40.22 起 71 GPU0 的 MinerU（OCR/mineru）优先级高于其它域，低优先级域停止新准入后按 15 秒空闲退租让路（已部署，代码 HEAD `8c6333c`，详见 `docs/域级租约规则-2026-12-19.md` §5/§6 与 NOTICE）；0.40.17 域级租约基础 + 0.40.18–0.40.20 继续有效**。历史：用户已确认口径；IMG/VID 多实例多组并行、71 依赖补齐/清理与主要真实节点验收已通过，随 0.39.89–0.39.93 部署 50/71/70（2026-12-18 00:15–01:15，最终代码 HEAD `1cc9069`）；剩余项见 §3.3/§8。0.39.88 的域内释放核验修复继续有效；0.39.89 实现 IMG/VID 同模型多 GPU 组并行（实例键/动态端口 16000–16099、按 GPU 驱逐、队列组目标、池槽/容器隔离、组级心跳）与 IMG/VID 干完退租（`users==0` 停止本组资源核验后整组释放），0.39.90 热修 `direct_only` 模型不受节点 `backend=comfy` 心跳过滤影响；0.39.91 修 Docker 28 容器身份 IP（`NetworkSettings.Networks`），0.39.92 基础键直连 `svc_alive` 增加端口监听归属校验（避免 71 外部 `laya-serve` 占用 5560 被误判 edit 存活），0.39.93 容器 `svc_alive` 要求容器身份成功、未知 fail-closed；70/71 本地 `settings.json` `backend` 由 `comfy` 改为 `direct`。71 已完成依赖补齐（`/opt/sd.cpp`、`tela:0.5.18*`/`raylight:2x3090`、ASR venv `huggingface-hub 0.34.4`）与 ComfyUI-only 清理（`flux2klein`/`nemotron` 禁用）。真实节点验收已通过 71 zimage/h3/h3t、h3v/k6、71 ASR 5 模型全部真实转写（qwen3-asr/paraformer-zh/sensevoice-small/whisper-large-v3-turbo/granite-speech-4.1-2b）、70 TTS qwen3-tts 2 并发双组、70 h3t 动态容器 2 并发、70 h3ray 双卡整组、71 同卡跨域互斥（IMG zimage↔ASR qwen3-asr，租约清空），测试数据已清理无残留；仍待验证：TTS 其余模型多组/容量复用、跨 70/71 同模型并行、其它域跨域组合；base 真实重启接管未形成（动态/base 由单测覆盖）。最终生产版本 0.39.93（三机）。OCR/PA 外部契约未接入仍 503，不宣称全部业务多机上线。

> **0.40.17 现行口径（2026-12-19，域级租约）**：中心只把卡租给域；租约身份 `(server_id, domain, group_id)`，`group_id = make_group_id(domain, sorted(gpus))` **不含模型**；租约形状为域级 canonical 卡形状（`gpus`、`cards=workers=capacity=len(gpus)`、`workers_map={g:1}`、`mem_budget_mb=0`），不再绑定模型级 workers/mem。请求 placement 仍保留本次请求 `model` 与模型级 profile（资格/能力/数据亲和过滤、节点上下文、对象授权、转发头）；不同模型 placement 可 adopt 同一 active 域租约，节点在该域内按请求模型加载/切换（TTS/ASR/IMG/VID；同卡形状模型共享，多卡 `cards>1` 保持整组、不拆给单卡模型）；心跳仍按模型上报但同 GPU 组模型共享域级 `group_id`；中心仍按请求模型过滤，active 域租约按 `(server, domain, gpus/group_id)` 跨模型复用，无 active 且无空闲卡按原语义等待；cycle 游标按 `(domain, scope)` 共享位置、按模型 `used_map` 计数与当前模型 `effective_workers` 步长；旧模型级 `group_id`/shape 租约不复用，需维护窗口释放后三机同窗口升级，禁止混版。完整规则见 `docs/域级租约规则-2026-12-19.md` 与设计 §25。**已随 0.40.17 部署 50/71/70（2026-12-19，代码 HEAD `3410a16`，版本 `APP_VERSION=0.40.17`/`APP_BUILD=2026-12-19`；部署与验收事实见 NOTICE；当前生产 0.40.24（2026-12-19，代码 HEAD `9e91110`；0.40.24 官方清单含 PA 5562 + 0.40.23 GB 级大文件流式与 Agent 0.7.4 + 0.40.17 域级租约基础 + 0.40.18/0.40.19 UI + 0.40.20 不再启动预加载 + 0.40.21 四域统一 GPU 组空闲 15 秒退租 + 0.40.22 71 GPU0 MinerU 优先级让路））。下文 0.39.89–0.39.93 部署与验收（§3/§4/§8/§9）为 0.40.16 及之前历史版本记录，保留原文；文中旧“`make_group_id(domain, model, gpus)`/租约形状绑定模型”条款已按 0.40.17 现行口径改写或标注。**

相关文档：
- 现行规则：`docs/域级租约规则-2026-12-19.md`（0.40.17 域级租约）
- 设计权威：`docs/superpowers/specs/2026-12-17-multi-server-placement-design.md`（§4–§6、§12.4、§22；§25 为 0.40.17 现行口径）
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
| 租约组（0.40.17 现行） | 键 `(server_id, domain, group_id)`；`group_id = placement.make_group_id(domain, sorted(gpus))` **不含模型**，同域同卡集不同模型共享同一 `group_id`；租约不可变形状为域级 canonical 卡形状（`gpus`、`cards=workers=capacity=len(gpus)`、`workers_map={g:1}`、`mem_budget_mb=0`）；请求 placement 另存请求 `model` 与模型级 profile（`workers/workers_map/cards/capacity/mem` 从请求模型配置推导，用于过滤/节点上下文/对象授权/转发头）；不跨机、不扩缩容、不部分退租。**历史（0.39.83–0.40.16）**：`group_id = make_group_id(domain, model, gpus)` 且租约形状绑定模型级 `workers/mem` |
| 域级 canonical 租约形状（0.40.17） | 租约形状只描述域租到的卡：`gpus`（升序去重非负整数）、`cards=len(gpus)`、`workers=len(gpus)`、`capacity=len(gpus)`、`workers_map={str(g):1}`、`mem_budget_mb=0`；canonical 租约形状由中心校验（`placement_runtime` commit/validate/claim 依据 placement 记录的 `lease_shape`，保留 `placement.model` 校验）；adopt 请求携带 placement 身份、请求 `model` 及 placement 模型 profile 的 `gpus/workers/mem_budget_mb`（不携带 `lease_shape`），中心返回 placement 模型形状及 `lease_shape`；节点只用本地 `group_candidates` 校验域级 `group_id`/`gpus` 与请求模型 profile 并核对 adopt 响应模型形状（不读取 `lease_shape`）；旧模型级 shape 租约不复用、fail-closed |
| 同租约多模型切换（0.40.17） | 不同模型的 placement 可 adopt 同一 active 域租约（相同 `lease_id/epoch`）；节点拿到域租约后按请求模型在该域内加载/切换（TTS/ASR/IMG/VID，经既有 `queue_sched`/hot/加载卸载）；同租约或重叠 GPU 模型互斥、不打断在途；释放覆盖该租约曾使用/全部相关模型及 GPU/进程/端口核验（fail-closed）；统一按 GPU 组整组空闲 15 秒退租（0.40.21；TTS 不再长期缓存；新请求复用取消计时，安全/跨域场景立即释放） |
| 多卡不拆分（0.40.17） | `cards>1` 租约保持同机整组约束；同卡形状模型共享域租约；**不把多卡租约拆给单卡模型**；`cards=1` 单卡组可按同卡形状跨模型复用 |
| 循环游标（0.40.17） | cycle 游标按 `(domain, scope)` 共享位置（不再按模型独立），按模型 `used_map` 计数，切组步长使用当前请求模型的 `effective_workers`；候选仍按请求模型资格/能力/数据亲和过滤，active 域租约按 `(server,domain,gpus/group_id)` 跨模型复用；无 active 域租约且无空闲卡时按原语义等待 |
| `cards=1` 每卡一组 | 模型配置卡中每张正 worker 且非 reserved 的卡各形成一个独立单卡组；同模型多张卡 = 多个组，可分别租用/共享容量/并行；同一卡组上的不同模型（同卡形状）共享同一域级 `group_id` |
| `cards>1` 同机整组 | 从同一服务器有效配置卡中选 `cards` 张卡组合成一个组（`itertools.combinations`）；缺卡无候选，不存在半组、跨机拼卡、只退部分卡 |
| 容量 capacity | 租约域级 canonical `capacity = len(gpus)` 仅用于形状/占用记账；请求模型级 profile：`cards=1` 时 `capacity = workers_map[g]`（该卡 worker 数），`cards>1` 时配置了正 `concurrency` 为 `capacity = min(concurrency, total_workers)`，否则 `capacity = max(1, total_workers // cards)`；`workers = Σ workers_map[g]`；0.40.12 起中心不再用 `remaining_capacity<=0` 过滤/截留请求，`remaining_capacity` 仅作观测、能力检查与按 `effective_workers` 的循环步长；节点域内并发仍使用请求模型 profile 的 `effective_workers`/`capacity` |
| 组内排队/并发 | **历史（0.40.11 及之前；0.40.12 起改写）**：组的有效容量即该组可同时承接的请求数；前 `capacity` 个任务复用同一热组（节点 `users` 递增），第 `capacity+1` 个请求该组 `remaining_capacity<=0` 被过滤，中心选择下一组或中心放置等待。**0.40.12 起**中心不再按 `remaining_capacity<=0` 过滤/截留请求，所有并发请求按固定组顺序与当前模型 `effective_workers` 循环直接下发节点，由节点自身队列按 work 数排队并发执行；`remaining_capacity` 仅作观测与能力检查 |
| 干完退租 | 组内最后一个请求结束、在途引用归零（节点 `users==0`）→ 组停止新放置（`stopping`）→ 只停/卸载本组卡上的该组服务/实例/槽位/容器 → 卸载与显存/进程核验通过 → 向中心整组 `release` → 卡退回空闲。单请求失败绝不释放仍有其它引用的共享组；IMG/VID 自 0.39.89 起同模式（legacy 无 placement 热驻留行为保持）。**0.39.96 起 TTS 组不再在 users==0 自动卸载缓存**：空闲 TTS 组保留租约与已加载模型/worker，同模型后续请求直接复用；仅域切换（中心有其它域 placement 等待时心跳响应 `release_idle` 信号）或显式卸载/租约撤销/配置收敛时释放空闲组并清显存 |
| 跨域同卡互斥 | 互斥键 `(server_id, gpu)`；同一时刻一张卡只属于一个域（IMG/VID/TTS/ASR/OCR/PADDLEOCR 之间互斥）；跨域让路仅针对冲突 GPU，不冲突的其它组继续运行；多卡组要求全部成员卡空闲；实例停止中（`inst_stopping`）跨域仍计为忙，ASR/TTS 不误判图像空闲 |
| 同模型多组并行 | 同一模型在不同 GPU（同机不同卡组或跨服务器组）上并行不同组，各自独立租约、独立加载、独立释放；IMG/VID 自 0.39.89 起通过实例键 `svc@g1,g2` 与动态端口/容器/槽位隔离实现同模型多组并行（同一节点同模型不同卡组不再互相 supersede/误停） |
| 热组复用 | 已有同形状 active 租约的组；新请求复用同一租约组（不新建租约；**0.40.17 起** active 域租约按 `(server,domain,gpus/group_id)` 可跨模型复用）；**0.40.12 起不再以 `remaining_capacity<=0` 过滤/截留**（历史 0.40.11 及之前：要求剩余容量 > 0）；中心在途 placement 占用计入 `remaining_capacity`（覆盖已分配/已发送/已 adopt 未 finish/未过期），仅作观测与能力检查，不单独依赖最多 5s 滞后的心跳 `active` |
| 音色双机一致（0.39.98–0.40.0） | TTS 音色（`voice_id` + `meta.json`/`ref.wav` 或 flat `.json`/`.wav`）在 70/71 必须都存在且内容 SHA-256 一致；创建/删除任一台后经中心同步另一台，同步失败请求 503 强一致；冲突以 `srv-70` 为准覆盖 71（旧文件备份到 `tts_voices_voice_sync_backup`）；中心放置用 `/api/internal/tts/voice-probe` 的 `content_hash/hash_supported` 校验全部存活 TTS 节点，一致时 `input_servers` 同时包含 70/71，缺失/不一致 fail-closed 503。现有音色采用双向并集、70 权威冲突覆盖 |
| 填满优先（0.39.95） | 候选组一旦开始承载任务/租约（active/queue/inflight/hot/已加载），持续优先该组直到 `remaining_capacity` 用尽；多组半满时优先剩余最小（最快填满）的组；组满后才选下一个空闲组。例：01 GPU0 4 work、02 GPU0/1 各 4 work 时，前 4 个请求都租/复用 01 GPU0 同组租约，第 5 个起才租第二个 GPU 组。**（0.40.12 起由下方“统一循环投放”取代）** |
| 集群 TTS 队列显示（0.40.14） | 中心 UI 顶部队列展示改为 `TTS 运行 X · 等待 Y`（X/Y 为全部启用 TTS 节点本地网关 target 的 active/waiting 聚合，跨节点同名 group 以 `@server_id` 区分）；中心 `/api/status` 经 Agent 读取各节点 BFF 本地 `tts_queue` 聚合，不再只展示单节点快照；节点本地 UI 仍展示本机队列 |
| 放置去重（0.40.13） | 移除持久化 `cluster_placement_attempts` 防重放历史写入/查询与 per-owner/global 累计配额（旧表不再读写，遗留行不参与准入）；仅保留 `PlacementManager` 内存中对未终态 placement（WAITING/DISPATCHING/DOMAIN_OWNED）的同 `(owner, request_id, attempt_id)` / 同 `request_id` 去重（并发 409）；节点 `placement_id` adopt 幂等与对象授权语义保持；重复请求/终态后同 ID 允许重复执行（重复就重复），无 429 累计限制 |
| 统一循环投放（0.40.12；0.40.17 游标域级共享） | 所有域（TTS/IMG/VID/ASR/OCR/PADDLEOCR）统一：中心只保留基础健康/资格过滤（启用、非 drain、Agent/token、心跳新鲜与能力、形状/GPU、输入位置、跨域卡占用）；不再按本域组 active/inflight 容量在中心截留请求。候选按稳定固定顺序（`server_id → gpus → group_id`）排序，每组连续分配其 `effective_workers`（work 数）个后切下一组并循环（如 3 组各 2 work、18 并发 → 每组 6 个全部立即下发），节点自身队列负责排队与实际并发；**0.40.17 起** cycle 游标按 `(domain, scope)` 共享位置，按模型 `used_map` 计数，切组步长使用当前请求模型的 `effective_workers`；没有可用租约/候选仍保持等待；全部卡被 TTS 活跃租约占满时 IMG 请求等待释放，不抢占、不直接报错 |
| 0.40.36 状态优先级（现行） | 先按租约状态优先排序，再以固定组顺序/work 循环兜底：① 当前 cycle 组存在 active 租约且按模型 `used_map` 累计投放未达 `effective_workers`（work 数）→ 优先继续投放该组；② active 未满组不存在或已达 work 数 → 同域 `hot` 非 True、`loaded=true`、`available=true`、`active=0`、`queue=0`、`actual_gpus==组卡` 的已退租未卸载热缓存组优先；③ 其余保持固定组顺序循环。硬过滤（drain/reserved/input_servers/exclude/71 GPU0 优先级等）仍先行。详见 [中心租约状态优先级](中心租约状态优先级-2026-12-24.md) |

## 3. 当前现状（0.39.89–0.39.93 已部署，2026-12-18）

### 3.1 已具备

- **中心**：`placement.group_candidates` 生成不可变组候选（`cards=1` 每卡一组、`cards>1` 同机组合、缺卡无候选、容量按 `workers_map`/`concurrency`）。**0.40.17 现行**：`group_id = make_group_id(domain, sorted(gpus))` 不含模型；每组同时返回请求模型级 profile 与域级 canonical `lease_shape`；中心按请求模型做资格/能力/数据亲和过滤，active 域租约按 `(server,domain,gpus/group_id)` 跨模型复用；cycle 游标按 `(domain, scope)` 共享位置、按模型 `used_map` 计数与当前模型 `effective_workers` 步长；旧模型级 `group_id`/shape 租约不复用（fail-closed）。**历史（0.39.83–0.40.16）**：`group_id` 按域/模型/成员卡生成、租约形状绑定模型。0.40.12 起固定组顺序/work 数循环投放（`_placement_cycle_order`），0.40.13 起移除持久化防重放表并仅保留内存活跃 placement 去重；`PlacementManager` 独立等待、预分配、adopt；在途 placement 占用计入组剩余容量（0.40.12 起仅作观测/能力检查，不再用于过滤/截留）；节点模型级心跳（`models[]`）5s 节拍、15s 失效；0.39.83 起删除 `domain_targets` 静态路由与受管域 `DOMAIN_URL` 回退；0.39.87 起 IMG/VID/TTS/ASR 业务路由按模型级候选/中心放置；0.39.89 起 `queue_sched` 支持组目标 `direct:<model>:<gid>` 并行准入与组容量并发。
- **节点 BFF**：`_img_group_*`（IMG/VID adopt、按组形状校验、绑定真实服务用卡、请求引用、续期、释放核验与重试）、`_tts_group_*`（TTS 组 adopt、网关 group scope `hard/hold` 卸载与健康核验；0.39.96 起 `users==0` 保留缓存租约，域切换/显式卸载时整组释放）、`_asr_group_*`（ASR 单卡组按容量运行）；跨域让路按目标 GPU 冲突收敛；受信 `X-Aster-*` 头只由中心注入、客户端同名头剥离。**0.40.17 现行**：TTS/ASR/IMG/VID BFF 与网关支持同租约多模型切换——按请求模型 profile 构造 headers/加载/卸载；同租约或重叠 GPU 模型互斥、不打断在途；释放覆盖曾使用/全部相关模型及 GPU/进程/端口核验 fail-closed；配置收敛按域级 `(gid, gpus)`：任一启用模型仍支持该卡集则保留租约，仅移除禁用/删除模型（保留 `used_profiles`），无任何启用模型支持时才整组释放；仅 center-adopted 注册模型可执行、错误分类 fail-closed。外部未租约 GPU 进程清理仅域切换触发（`_gpu_clear_for_lease(gpus, domain)`），同域已有缓存/租约不重复清显存。
- **0.39.88 释放核验修复（代码 HEAD `7338f2f`，已部署 50/71/70）**：`_asr_group_release_verified` 只按 ASR worker 标记判定残留；`_tts_gpu_release_verified` 按 TTS 标记判定；IMG `_img_group_gpus_clear` 按 IMG/VID 服务 argv 标记（含共享 `kandinsky6_service:app`、ComfyUI 路径）判定；同卡常驻外部 MinerU/PaddleOCR/ComfyUI 不再误阻塞本域组释放；`nvidia-smi` 不可用、argv 不可读/为空、标记计算异常均 fail-closed 拒绝释放。生产 ASR 多任务实测 3 卡分配、干完退租恢复、无残留租约。
- **0.39.89 IMG/VID 多实例多组并行（已实现并部署 50/71/70，2026-12-18 00:15–00:2x）**：
  - 实例键 `svc@g1,g2` 与实例定义注册表：动态端口专用段 16000–16099（与 5555–6000 现有端口段隔离，监听归属校验）、pidfile/日志/容器名/健康状态按实例隔离；基础键与 legacy 行为保持兼容；动态容器与池槽（`h3v`/`k6`）按组隔离；`_adopt_dynamic_running_instances` 负责重启接管。
  - `acquire_model` 按 GPU 冲突收敛：同模型不同卡组、不同模型不相交卡可并行加载运行；同卡跨模型等待在途归零后驱逐，多卡整组保持；`inst_stopping` 在 `_image_busy` / `_image_busy_target_gpus` 中计入跨域 busy（未知 fail-closed）。
  - `_img_group_bind_ctx`/释放/停止保护按实例键隔离，不再互相 supersede/误停；组停止只停本实例容器/进程/槽位，共享端口监听按 pid/argv 归属判定（如 5568 的 ComfyUI 与 h3 不互相阻塞）。
  - 组级心跳：`_model_queue` 按组目标统计 `active/queue/oldest`，组心跳 `active/queue/oldest_wait_s/loaded/actual_gpus` 按组区分；legacy 模型级目标按“不丢失、不重复”归属一次。
  - 提交链 `0d214ff` → `ed14bd3` → `53c280e` → `d75b4a8` → `813d731` → `9bbd24e`（版本 0.39.89）；`813d731` 修复 `inst_stopping` 跨域 busy 与 Minor 1–6。
- **0.39.89 IMG/VID 干完退租（提交链 `88d0a73` → `3e154d2` → `7246274` → `6a29d39` → `2016008`）**：`_img_group_release_ref` 在驻留组最后一个引用归零时立即进入 `releasing/stopping(idle)`，不再保留 resident、不等 keepalive TTL；停止步骤只停本组绑定服务/实例池槽/ComfyUI，复核其它活跃组、在途引用、`_state`、槽位占用与 ComfyUI 锁避免误停；停止确认容器/进程/端口已停后才清理状态并返回，失败保留账本重试且不向中心 release；释放核验沿用 0.39.88 域内进程标记；legacy 无 placement 热驻留行为保持。
- **0.39.90 热修（代码 HEAD `a8a1ee8`，已部署 50/71/70）**：`direct_only` 模型（h3t/h3v/h3ray/k6）不受节点 `backend=comfy` 心跳过滤影响；此前 0.39.89 部署后发现 70/71 `direct_only` 心跳被误过滤，已热修并补回归测试。
- **审查与测试**：干完退租经多轮复审最终 Approved；多实例 `0d214ff`→…→`813d731` 经 4 轮复审最终 Approved（`/tmp/re4-review-img-multigroup.md`），自动安全审查各项已处理；完整 pytest（`813d731` 及 `a8a1ee8`）均 `10 failed / 1870 passed / 598 subtests`（失败恰为既有基线：library_perf 2、tts_bff 2、tts_history 6）；聚焦 268 passed / 132 subtests；`py_compile` 通过。
- **71 现状（2026-12-18 补齐与清理后）**：71 ASR 5 模型 `gpus:[0]`、`cards=1`，`asr-multi` 重启后新依赖生效；71 TTS 12 模型 `gpus:[0]`、`tts_gpu_workers {"0":1}`；71 IMG 中心 `model_enabled` 中 `flux2klein`/`nemotron=false`（rev17），心跳仅 h3/h3t/zimage（3 组）；71 VID 心跳 h3v/k6（2 组，h3ray disabled）；OCR/PADDLEOCR `enabled=true` 保持；71 不运行 ComfyUI；缺 `/opt/tela-cache` 由首次 `docker run` 自动创建。
- **部署后只读验收（0.39.90）**：心跳新鲜（2–3s），全部 `available=true` 无 false：71 IMG 3、VID 2、ASR 5、TTS 12；70 IMG 5（flux2klein、nemotron、qwen、h3t×2）、VID 5（h3ray/h3v/k6 等）、ASR 10、TTS 24；`leases=[]` 无租约。注：70 节点 `settings.backend=comfy`，非 `direct_only` 的 zimage/moss/edit/h3 单卡（`cards=1`）组在心跳中被过滤（设计行为；如需 70 暴露需把 `backend` 改 `direct` 或调整 cards/配置）；71 `backend=comfy` 但可见卡 `[0]` 与 zimage/h3/h3t 单卡组一致故 3 组可见。
- **0.39.91–0.39.93 补强（已实现并部署 50/71/70，2026-12-18 00:30–01:15，代码 HEAD `1cc9069`）**：
  - `990603b`（0.39.91）：`_docker_container_identity` 改用 `NetworkSettings.Networks` 枚举 IP（Docker 28 无顶层 `IPAddress`），修复 h3t/h3v/h3ray 容器 `start_service` 永久等待就绪超时（71 h3t 曾超时 6min 卡租约，已清理）。
  - `34c837b`（0.39.92）：基础键直连服务 `svc_alive` 增加端口监听归属校验，避免 71 外部 `laya-serve` 占用 5560 被误判为 edit 存活（曾导致 71 启动时错误“接管 edit”、视频/驱逐报“停止冲突图像实例 edit 未确认”）。
  - `1cc9069`（0.39.93）：容器服务 `svc_alive` 要求 `_docker_container_identity` 成功（运行 + 端口映射），身份未知 fail-closed（自动安全审查收尾）。
  - 节点配置切换：70/71 本地 `settings.json` 的 `backend` 由 `comfy` 改为 `direct`（备份 `/opt/vLLM/imagehub/settings.json.bak-20261218-before-backend-direct`，维护窗口重启 `imagehub`）；目的：71 不运行 ComfyUI、direct 服务按组卡执行，70 的 zimage/moss/edit/h3 单卡组重新进入心跳/候选。变更后心跳：71 IMG 3（h3、h3t、zimage）/VID 2（h3v、k6）；70 IMG 13（edit×2、h3×2、h3t×2、moss×2、zimage×2、qwen、flux2klein、nemotron）/VID 5（h3ray、h3v×2、k6×2），全部 `available=true`。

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

### 3.3 真实节点验收结果与剩余缺口（截至 2026-12-18）

> 原 §3.3 的 IMG/VID 单实例/固定端口、容器单实例命名、`users==0` 未退租、组级心跳汇总、71 依赖缺失与 ComfyUI-only 清理已在 0.39.89/0.39.90 实现；0.39.91–0.39.93 又修复 Docker 28 身份 IP、基础键直连端口归属、容器健康身份 fail-closed，并完成主要真实节点验收。以下记录已通过项与剩余待办。

**已通过的真实节点验收（均经中心 placement，测试后清理历史/视频/图片输出，最终 `lease=[]`）：**

- 71 IMG：`zimage` 512x512 HTTP 200 24.5s；`h3`（sd.cpp 单卡）512x512 200 141.2s（约 34G 权重实际可加载/推理，显存风险解除）；`h3t`（Tela）512x512 200 7.1s（首次因 Docker 28 IP bug 卡 6min，0.39.91 修复后通过）；VID `h3v`（Tela）480x480 1s 200 16.6s；VID `k6` 480x480 1s 200 33.4s。均观测到对应组租约（如 grp-6ceb6d/077156/6580ab/259c85/e215d4），完成后租约清空。
- 71 ASR：5 模型全部真实转写 HTTP 200（drain `srv-70` 定向 71 GPU0）——`qwen3-asr-1.7b` 13.9s（grp-74ef8b，workers=2）、`paraformer-zh` 54.5s（grp-726601，workers=8）、`sensevoice-small` 51.5s（grp-f227f6，workers=8）、`whisper-large-v3-turbo` 41.4s（grp-a9b6ff，workers=8）、`granite-speech-4.1-2b` 16.9s（grp-bdad5d，workers=3）；各租约完成后清空，最终 `leases=[]`，`asr_results` 测试行已清理恢复 8 行（`jobs`=15、`tts_audio`=116）。
- 70 TTS：`qwen3-tts` 2 并发（`store=false`）同时租 GPU0/GPU1 两组（grp-93d8ba、grp-9f2510，各 `workers=1`），两请求均 200（24.6s/35.3s），先完成组释放后另一组继续，最终 `leases=[]`。
- 70 IMG `h3t` 动态容器 2 并发：分别启动 `imagehub-h3t-g0`（GPU0 端口 16037）与 `imagehub-h3t-g1`（GPU1 端口 16015）独立动态容器，两请求均 200（24.8s/25.7s），两组租约并行后清空，容器自动移除。
- 70 VID `h3ray` 双卡整组：`raylight-h3` 容器 GPU(0,1) 整组，480x480 1s 视频 200 181.8s，完成后租约清空、容器移除。
- 71 同卡跨域互斥：drain `srv-70` 后，在 71 GPU0 并发发起 IMG `zimage` 与 ASR `qwen3-asr-1.7b`；中心先授 IMG 组 grp-6ceb6d，IMG 200（23.3s）并释放后，再授 ASR 组 grp-74ef8b，ASR 200（38.7s），最终 `leases=[]`；测试图片与 `asr_results` 行已清理（`asr_results` 恢复 8、`jobs`=15、`tts_audio`=116，无残留）。
- 70 base 服务重启接管：unit 测试覆盖；真实 `systemctl restart imagehub` 会停止 cgroup 内子服务，重启后无运行中服务可接管，未形成真实接管场景；动态/base 实例重启接管由单元测试覆盖（如实记录）。

**剩余缺口/待验证：**

1. **跨 70/71 同模型并行、其它域跨域组合与 base 真实重启接管**：71 同卡跨域互斥（IMG `zimage` ↔ ASR `qwen3-asr-1.7b`）已通过（drain 70 后中心先授 IMG 组并释放、再授 ASR 组，`leases=[]`）；跨 70/71 同模型组同时压测、IMG/VID 与 TTS/OCR/PADDLEOCR 跨域并发让路、`_adopt_dynamic_running_instances` 真实重启接管（`systemctl restart imagehub` 停 cgroup 子服务、重启后无运行中服务可接管；动态/base 由单元测试覆盖）仍待验证。
2. **TTS 其余模型与单组容量复用**：`qwen3-tts` 2 并发双组（各 workers=1）已通过；其余 11 模型在多组/容量（单组 workers>1 复用同一租约）、跨 70/71 组隔离与网关 group scope 释放仍待端到端验证。
3. **配置/健康语义注意事项**：70/71 `settings.json` `backend` 已改 `direct`（此前 70 `backend=comfy` 会按设计过滤非 `direct_only` 单卡组）；Docker 28 无顶层 `IPAddress`，容器身份必须从 `NetworkSettings.Networks` 取 IP（0.39.91 已修）；基础键直连 `svc_alive` 需端口监听归属校验，容器 `svc_alive` 需容器身份成功（0.39.92/0.39.93），否则易被同端口外部进程（71 的 `laya-serve` 占 5560）误判；ComfyUI 本身仍为单进程/固定可见 GPU（设计限制；71 不运行 ComfyUI）。
4. **剩余非阻塞 Minor**（独立复审遗留）：release 锁长持、损坏 pidfile 需人工清理、`_stop_comfy_impl` 重复探测、动态 store 性能、queue 冲突公平性等。
5. **71 外部常驻 OCR/PA 与显存治理**：0.39.88 仅修复释放核验不误判，未改变同卡常驻外部 MinerU/PaddleOCR 的显存/互斥治理；71 不部署/不启用 ComfyUI；跨域互斥按既有规则处理。

## 4. 71 清理与依赖补齐清单（已完成，2026-12-18）

> 原则：从 70 **只读复制**（不修改 70 的文件、镜像、配置或进程），71 不补任何 ComfyUI 依赖。本节动作已于 2026-12-18 完成并经部署后只读验收。

### 4.1 ComfyUI-only 模型清理（已完成）

- 71 不运行 ComfyUI：未安装 ComfyUI、未启动 `comfyui-h3`、未准备 `flux2klein`/`nemotron` 权重或工作流。
- 中心 71 IMG `model_enabled` 中 `flux2klein`、`nemotron` 已置 `false`（中心 rev17）；中心 IMG `models` 表本来也无它们（未新增行）。节点本地旧 `model_enabled` 保持禁用，不进入有效模型与组候选。
- 部署后 71 心跳仅 IMG h3/h3t/zimage（3 组），无 `flux2klein`/`nemotron`；71 对这两模型的请求不产生候选，也不回退到不可用的 ComfyUI 路径。

### 4.2 依赖补齐与修复（已完成）

| 项目 | 结果 | 用途 |
|---|---|---|
| `/opt/sd.cpp` | 已从 70 只读复制（1.4G；`sd-server` SHA-256 前缀 `ce7efc76…` 与 70 一致） | IMG `h3`（sd.cpp，5568） |
| Docker 镜像 `tela:0.5.18-ffmpeg` / `tela:0.5.18` | 已从 70 加载；镜像 ID 前缀 `3d162bee` / `2a2d521c` 与 70 一致 | IMG `h3t`、VID `h3v`（Tela） |
| Docker 镜像 `raylight:2x3090` | 已从 70 加载；镜像 ID 前缀 `4e4293b5` 与 70 一致 | VID `h3ray` 依赖完整性；71 单卡 `cards=2` 仍不候选 |
| zimage / kandinsky6 / tela-models / raylight-models 权重 | 71 已有，核对一致（只读，未重复拷贝） | IMG `zimage`、`h3t`；VID `k6`、`h3v`、`h3ray` |
| `tools` 脚本 | 71 已有，核对一致 | 运维/启停脚本 |
| `/opt/vLLM/asr/.venv` | 已修复：`huggingface-hub 0.34.4`、`numpy 2.2.6`、`soundfile 0.13.1`（及 `hf-xet 1.8.2`）；`qwen_asr`/worker 导入通过；0.39.89 部署重启 `asr-multi` 后新依赖生效；71 ASR 5 模型全部真实转写 200（qwen3-asr 13.9s、paraformer-zh 54.5s、sensevoice-small 51.5s、whisper-large-v3-turbo 41.4s、granite-speech-4.1-2b 16.9s），租约清空 | ASR 71 5 模型全部实测通过 |
| ComfyUI 及 flux2klein/nemotron 依赖 | **未安装、未补齐** | 71 不运行 ComfyUI |
| `/opt/tela-cache` | 71 缺失，首次 `docker run` 自动创建 | Tela 容器缓存 |

### 4.3 71 上线配置与验收范围（0.39.91–0.39.93 真实验收通过）

- 71 中心配置：IMG 域 `zimage`/`h3`/`h3t` `cards=1`；`qwen`/`moss`/`edit` `cards=2`（单卡不候选）；`flux2klein`/`nemotron` 禁用/无模型行；VID 域 `h3v`/`k6` `cards=1`（71 心跳 2 组）、`h3ray` `cards=2`（单卡不候选，心跳 disabled）；TTS 12 模型、ASR 5 模型保持受管；OCR/PADDLEOCR 保持。
- 部署后只读心跳验收：71 IMG 3 组（h3、h3t、zimage）、VID 2 组（h3v、k6）、ASR 5 组、TTS 12 组全部 `available=true`；无租约残留（`leases=[]`）。
- 真实节点验收（经中心 placement，测试后清理）：IMG `zimage` 512x512 200 24.5s、`h3`（sd.cpp 单卡，约 34G 权重）512x512 200 141.2s、`h3t`（Tela，0.39.91 修复 Docker 28 IP 后）512x512 200 7.1s；VID `h3v` 480x480 1s 200 16.6s、`k6` 480x480 1s 200 33.4s；ASR 5 模型全部转写 200（`qwen3-asr-1.7b` 13.9s、`paraformer-zh` 54.5s、`sensevoice-small` 51.5s、`whisper-large-v3-turbo` 41.4s、`granite-speech-4.1-2b` 16.9s）。均观测组租约并在完成后清空（`asr_results` 恢复 8 行、`jobs`=15、`tts_audio`=116，无残留）。
- 注意：71 上外部 `laya-serve` 占用 5560，0.39.92 起基础键直连 `svc_alive` 校验端口监听归属，不再误判为 `edit` 存活；71 不运行 ComfyUI，`settings.json` `backend` 已改为 `direct`。
- 71 每张卡仍按 `(server_id, gpu)` 与 OCR/PADDLEOCR/TTS/ASR 互斥；71 不因补镜像而启用 ComfyUI 或双卡模型。
- 部署/变更仍走维护窗口（drain → 三次空闲 → 部署 → 只读验收 → release），本次 0.39.89–0.39.93 与 backend 切换已按维护窗口完成（见 §9）。

## 5. 分层职责

### 5.1 中心

- 有效配置：按 `servers[].domains[domain].models[model]` 统一解析模型 `enabled`、`gpus`、`workers_map`、`cards`、`concurrency`；域/模型启用与 worker=0 分离；reserved 卡不参与组生成。
- 组生成与放置：`placement.group_candidates` 生成 `cards=1` 每卡独立组、`cards>1` 同机整组组合。**0.40.17 现行**：组身份为域级 `(server_id,domain,group_id)`，`group_id = make_group_id(domain, sorted(gpus))` 不含模型；租约形状为域级 canonical 卡形状（`gpus/cards=workers=capacity=len(gpus)`、`workers_map={g:1}`、`mem_budget_mb=0`）；请求 placement 保留请求 `model` 与模型级 profile；中心候选仍按请求模型能力/资格/数据亲和过滤（0.40.12 起不再用 `remaining_capacity<=0` 过滤/截留请求，`remaining_capacity` 仅作观测与能力检查），active 域租约按 `(server,domain,gpus/group_id)` 跨模型复用；无 active 域租约且无空闲卡时按原语义等待。cycle 游标按 `(domain, scope)` 共享位置、按模型 `used_map` 计数与当前模型 `effective_workers` 步长。0.40.12 起统一循环投放（稳定组顺序 `server_id→gpus→group_id`，每组连续分配当前模型 `effective_workers` 个后切下一组）；不再按服务器 ID/IP/固定比例分流。
- 容量与在途：`remaining_capacity = max(0, effective_workers − max(心跳 active, 中心在途 placement 占用))`；在途占用覆盖已分配/已发送/已 adopt 未 finish/未过期请求；请求结束/超时/撤销释放占用。**0.40.12 起**中心不再用 `remaining_capacity<=0` 过滤/截留请求，容量满的组仍可被选择并直接下发节点，由节点自身队列按 work 数并发执行；`remaining_capacity` 仅作观测、能力检查与按 `effective_workers` 的循环步长；无可用租约/候选时仍按中心放置等待（超限 429、超时 504）。
- 多卡整组：只在同一服务器满足 `cards` 张同时空闲候选卡时生成组并原子授予；缺卡无组、不跨机、不半组；**0.40.17 起多卡租约保持整组，不拆给单卡模型**；同卡形状模型共享域租约。
- 配置变更：禁用模型/域、移除 GPU、修改 `cards`/`workers_map`/`concurrency` 只停止旧形状的新放置，不直接删除/释放 active/unknown 旧组；旧组按“停止放置→在途归零→卸载核验→整组释放”退出。
- 心跳契约：仅使用新鲜（5s 节拍、15s 失效、未来 5s 容差）且字段完整的 `models[]` 组记录；缺失/非法不伪造 0，不把未接入模型心跳的节点标为多机就绪；同域存在 unknown/draining/expired 时新组/新放置 fail-closed。**0.40.17 起**心跳仍按模型上报，但同一 GPU 组的不同模型共享同一域级 `group_id`；旧模型级 `group_id`/shape 的 active/unknown 租约不复用、需维护窗口释放后升级（三机同窗口、禁止混版）。

### 5.2 节点 BFF

- adopt 校验：`_img_group_binding_plan` / `_tts_group_binding_plan`（及 ASR 对应逻辑）——**0.40.17 起** canonical 租约形状由中心校验（`placement_runtime` 的 commit/validate/claim 依据 placement 记录的 `lease_shape`）；节点只用本地 `group_candidates` 校验域级 `group_id`/`gpus` 与本次 placement 的请求模型 profile，并核对 adopt 响应中的模型形状（节点不读取 `lease_shape`）；adopt 请求携带 placement 身份、请求 `model` 及 placement 模型 profile 的 `gpus/workers/mem_budget_mb`（不携带 `lease_shape`）；不匹配返回未执行 `not_admitted(400)`，绝不二次 acquire。历史（0.39.83–0.40.16）：节点按模型级 `group_id/gpus/workers/mem_budget_mb` 完全匹配。
- 组生命周期：adopt 成功后只加载/绑定该组卡的服务或 worker；同租约可承载多个请求模型（按请求模型 profile 加载/切换）；组内请求引用计数累加；`users==0` 时停止本组新放置、只停/卸载本组卡资源、**释放覆盖该租约曾使用/全部相关模型**并做本域残留进程与显存核验（fail-closed）后向中心整组 release（TTS 按 0.39.96 缓存规则保留，域切换/显式卸载时整组释放）；其它组不受影响；单请求失败不释放共享组。
- 同模型多组/同租约多模型隔离：每个组独立的服务实例/槽位/容器/端口或显式拒绝不可并行组合；同租约或 GPU 重叠的模型互斥、切换不打断在途请求；禁止同 `svc_key` 后绑定组静默 supersede 仍在途组；组卡与真实服务用卡必须一致（`_SERVICE_GPUS` / ComfyUI 可见 GPU / Docker 容器身份）。
- 跨域让路：只停止/卸载与目标组卡冲突的其它域组或 legacy worker；多卡目标要求全部成员卡空闲；遵守“等空闲→卸载→核验显存释放”顺序；不冲突组继续运行。
- 心跳：按不可变组/模型上报 `models[]` 记录；**0.40.17 起**同一 GPU 组不同模型共享域级 `group_id`；`active`/`queue`/`oldest_wait_s` 组级口径（不得把模型级 active 重复写入多组），`loaded`/`actual_gpus` 仅在该组全部 worker 加载且实际用卡恰等于组卡时为真；能力标志 `placement_adopt=1`、`center_placement=1`；缺测/非法不伪造 0。
- 释放核验（0.39.88 已部署；0.40.17 扩展覆盖全部相关模型）：只按本域/本组服务标记判定残留进程；同卡其它域/外部进程不阻塞；**0.40.17 起**释放须覆盖该租约曾使用/全部相关模型的 GPU/进程/端口核验，未知/异常 fail-closed 不向中心 release；`nvidia-smi` 不可用、argv 不可读/为空、标记计算异常均 fail-closed。
- 配置变更/重启：配置收敛按域级 `(gid, gpus)`：只要任一启用模型仍支持该卡集则保留租约，仅移除禁用/删除模型（保留 `used_profiles`）；无任何启用模型支持该卡集时才整组释放（停止放置→在途归零→卸载核验→整组释放退出）；旧模型级 `group_id`/shape 的 active/unknown 组不自动改写、不复用；重启后恢复账本/重新 adopt；TTL 到期只转 unknown、卡继续占用，不凭内存标志自动释放。
- 安全：仅 center-adopted 且在本节点注册/启用的模型可执行，未知/未授权模型拒绝；客户端入站 `X-Aster-*` 头一律剥离、受信头只由中心从 placement 注入；TTS 内部回调模型授权收紧；错误分类 fail-closed（仅明确未执行才 `not_admitted`，已 adopt 后的失败按普通错误处理、不换机重放）。

### 5.3 执行层（服务、实例池、TTS/ASR 网关）

- IMG/VID 直连服务：按组 `CUDA_VISIBLE_DEVICES` 绑定组卡；0.39.89 起同模型多组使用实例键 `svc@g1,g2`、动态端口专用段 16000–16099（监听归属校验）与按实例隔离的 pidfile/日志/容器名/健康状态，`_adopt_dynamic_running_instances` 负责重启接管；实例池 `h3v`/`k6` 按组卡选槽，Raylight 按组实例隔离；组释放只停本组实例/容器；`h3ray` 必须双卡组；**0.40.17 起**同租约可按请求模型重算加载/服务 plan，同卡形状模型共享域级租约，同租约/重叠 GPU 模型互斥不打断在途，释放覆盖曾使用相关模型；ComfyUI 仍为单进程/固定可见 GPU，组卡必须与 ComfyUI 可见卡一致，单实例不能并行承载多个组（设计限制）。
- TTS：`qwen3-tts` 本地 worker 按组卡/specs 绑定与停止；其余 11 模型经网关按 group scope 加载/路由/卸载（`hard/hold`、hold_token、健康核验），同模型多组需网关按组隔离 worker/端口/队列；**0.40.17 起**网关 scope 以请求模型 + 域级 `group_id`/gpus 工作，同租约跨模型切换时卸载旧模型、按请求模型 profile 加载，同 gid 多模型状态与释放正确；原生运行，无 Docker。
- ASR：按既有 Task 9b 规则（单卡按组、网关组作用域、固定 `(model,gpu)` 端口块）保持；**0.40.17 起**同租约多模型切换同样适配网关 scope/卸载/队列，释放覆盖曾使用相关模型；修复 71 ASR venv 后 71 qwen 参与 ASR 组候选。
- OCR/PADDLEOCR：外部 MinerU/PADDLEOCR/Agent 未接入；不在本次改动范围，中心命名空间对外仍按设计返回 503。

## 6. 容量、候选与心跳字段

### 6.1 组形状与容量（中心配置）

```text
# 0.40.17 现行：域级租约身份/形状与请求模型 profile 分离
lease = {
  group_id: make_group_id(domain, sorted(gpus)),  # 域级，不含 model；1~64 位
  gpus: [int, ...],          # 升序去重；cards=1 单卡；cards>1 同机 cards 张
  cards: len(gpus),
  workers: len(gpus),
  capacity: len(gpus),
  workers_map: {str(g): 1 for g in gpus},
  mem_budget_mb: 0
}
placement_model_profile = {   # 本次请求模型级 profile（placement 记录/转发头）
  model: str,
  gpus: [int, ...],
  cards: int,
  workers_map: {gpu: n},     # 每卡 worker 数（模型配置）
  workers: sum(workers_map), # 总 worker 数
  capacity: int,             # cards=1: workers_map[g]；cards>1: min(concurrency,total) 或 max(1,total//cards)
  mem_budget_mb: int
}
```

- **历史（0.39.83–0.40.16）**：`group_id = make_group_id(domain, model, gpus)`，租约形状即上述模型级 `gpus/cards/workers_map/workers/capacity/mem_budget_mb`；0.40.17 起这些模型级字段留在 `placement_model_profile`，租约使用域级 canonical `lease` 形状。
- 有效容量/并发仍由请求模型 profile 与配置决定；心跳不新增 capacity 字段，中心用请求模型配置 `effective_workers` 减占用计算 `remaining_capacity`（观测口径；0.40.12 起不再用于过滤/截留，仅用于能力检查与循环步长）；域级 canonical `capacity=len(gpus)` 仅用于租约形状/占用记账校验。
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

- **0.40.17 起**：心跳仍按模型逐条上报，但同一 GPU 组的不同模型使用同一个域级 `group_id`（`make_group_id(domain, sorted(gpus))`）；中心候选按请求模型资格/能力/数据亲和过滤，active 域租约按 `(server,domain,gpus/group_id)` 跨模型复用；canonical 租约形状由中心校验（`placement_runtime` commit/validate/claim），节点只用本地 `group_candidates` 校验域级 `group_id`/`gpus` 与本次 placement 请求模型 profile，并核对 adopt 响应模型形状（不读取 `lease_shape`）。
- `available`：配置存在、域/模型启用且节点支持该组形状/资源可用（冷组可 `available=true, active/queue=0, loaded=false`）。
- `active`：该组在途请求数（组级）；`queue`、`oldest_wait_s`：该组等待口/最老等待（缺测/非法跳组，不伪造 0）。
- `workers`：组 worker 数；`loaded`/`actual_gpus`：仅该组全部 worker 已加载且实际加载用卡恰等于组卡时为真/对应卡列表。
- `placement_adopt=1` 且 `center_placement=1`：支持中心放置/adopt；旧节点缺标志不被选中。
- 组级统计（0.39.89 已实现）：`_node_obs_img_models` 按组目标 `direct:<model>:<gid>` 精确取 `active/queue/oldest_wait_s`，仅无组维度的 legacy 模型级目标按“不丢失、不重复”归属到主组一次；冷组无目标快照记 0；`loaded`/`actual_gpus` 按组判定。
- 后端过滤（0.39.90 热修后；生产 0.39.91+ 已改 `backend=direct`）：`direct_only` 模型（h3t/h3v/h3ray/k6）不受节点 `backend=comfy` 心跳过滤影响；非 `direct_only` 且 `backend=comfy` 时只暴露与 ComfyUI 可见 GPU 完全一致的组（曾导致 70 单卡组被过滤，71 仅 3 组可见）。2026-12-18 已把 70/71 `settings.json` `backend` 由 `comfy` 改为 `direct`（备份 `settings.json.bak-20261218-before-backend-direct`）；变更后心跳 71 IMG 3（h3/h3t/zimage）/VID 2（h3v/k6）、70 IMG 13（edit×2、h3×2、h3t×2、moss×2、zimage×2、qwen、flux2klein、nemotron）/VID 5（h3ray、h3v×2、k6×2），全部 `available=true`。
- 失效规则：目标节拍 5s，超过 15s 未更新或时间戳超前 >5s 视为失效；失效/缺字段不得选为候选。

### 6.3 候选过滤与循环顺序（按组，0.40.12）

1. 服务器启用、未 drain；域启用；模型行 `enabled=true`；存在有效组（`cards=1` 单卡组 / `cards>1` 同机整组）；Agent/令牌/目标端口契约可用；模型级心跳新鲜、完整且 `available+placement_adopt+center_placement` 齐全；形状/实际 GPU 一致；输入数据亲和（如 `voice_id`）为硬约束。
2. 0.40.12 起不再用 `remaining_capacity>0` 过滤同域组：已有 active 租约的组只要形状一致始终可选（多个请求共享该租约，节点排队）；**0.40.17 起** active 域租约按 `(server,domain,gpus/group_id)` 匹配并可跨模型复用，同卡形状模型共享、多卡 `cards>1` 保持整组不拆给单卡模型；无 active 域租约的组要求整组卡当前空闲（未被任何域租约占用），多卡缺一张即无候选；跨域全部卡被 TTS 活跃租约占用时 IMG 无候选并保持等待（无 active 域租约且无空闲卡按原语义等待），不抢占、不报错。
3. 排序固定为“按稳定组顺序（`server_id → gpus → group_id`）、每组连续 `effective_workers`（work 数）个后切下一组并循环”；**0.40.17 起** cycle 游标按 `(domain, scope)` 共享位置（不再按模型独立），按模型 `used_map` 计数，切组步长使用当前请求模型的 `effective_workers`，跨批次连续（受限请求不污染全局游标）；不可用/被 drain 的组跳过，当前组不可用时按固定顺序跳到其后下一个可用组；去掉 LRU、活跃租约数、队列压力、最老等待、热标记等动态计算。历史（0.40.12–0.40.16）：游标按 `(domain, model, input_servers 作用域)` 独立。
4. `remaining_capacity = max(0, effective_workers - max(hb.active, inflight))` 仅作为观测字段，不再作为准入/排队条件；所有并发请求直接下发节点，由节点自身队列按 work 数并发执行、完成一个节点立即补下一个；无可用租约/候选时仍沿用既有等待/超时行为。

## 7. 生命周期、时间线与异常

### 7.1 正常时间线

设 70 有 GPU0/GPU1 两张卡，zimage `cards=1`、每卡容量 1；71 有 GPU0 一张卡：

1. 任务 #1 到达 → 中心候选 70 GPU0 组、70 GPU1 组、71 GPU0 组（若 71 已上线且配置启用）；按打分选一组 → 预分配不可变租约 → 转发携带 placement/组形状受信头 → 节点 adopt → 节点只在组卡上启动该组服务 → 生成 → 完成。
2. 任务 #2 与 #1 同时到达且 GPU0 组容量已满 → GPU0 组被过滤 → 中心选 GPU1 组（同机不同卡）或 71 GPU0 组（跨机）→ 新建租约并并行执行。0.39.89 起同模型多组通过实例键/动态端口/容器/槽位隔离可并行（不再互相 supersede）；0.39.91–0.39.93 真实节点已验证 70 h3t 动态容器 GPU0/GPU1 两组并行、70 TTS qwen3-tts 双组并行、70 h3ray 双卡整组；跨 70/71 同模型并行仍待压测。
3. 每组 `users==0` → 停止该组新放置 → 只停该组卡服务/ worker → 卸载/显存与进程核验 → 整组 release → 该卡空闲，可被同模型新组或其它域使用；其它组继续运行不受影响。
4. 多卡模型（qwen/moss/edit `cards=2`、h3ray `cards=2`）：仅当某服务器同时有 2 张空闲候选卡时组成整组并授予；71 单卡无候选；70 若仅 1 张空闲则等待/选其它满足条件的服务器，不租半组；**0.40.17 起**多卡租约不拆给单卡模型。
5. **0.40.17 同租约多模型**：同一域级租约 `(server_id, domain, group_id)` 先后接收不同模型 placement（例如同卡 `cards=1` 的 TTS `indextts2` 与 `breeze-tts`、或 IMG `zimage` 与 `h3t`）；后续模型 adopt 同一 active 租约（同一 `lease_id/epoch`），节点按请求模型 profile 卸载/切换/加载后执行，不新建第二份租约；释放覆盖该租约曾使用/全部相关模型与 GPU/进程/端口。多卡整组租约不能服务单卡形状模型。

### 7.2 异常与边界

| 场景 | 处理 |
|---|---|
| 配置/形状不匹配或组不匹配 | 节点 adopt 前校验失败返回未执行 `not_admitted(400)`（`executed:false`）；**0.40.17 起** canonical 租约形状由中心校验（`placement_runtime` 的 commit/validate/claim 依据 placement 记录的 `lease_shape`），节点只用本地 `group_candidates` 校验域级 `group_id`/`gpus` 与请求 `model` 及模型级 profile，并核对 adopt 响应模型形状（不读取 `lease_shape`）；adopt 请求携带 placement 身份、请求 `model` 及 placement 模型 profile 的 `gpus/workers/mem_budget_mb`；中心仅在尚未发送/确认未执行时换候选或重新等待；记录 attempt 作废，不复用 |
| 组加载失败 | 已 adopt 后加载失败不得包装为 `not_admitted`，不换机重放；节点保留本地组记录并按停止放置→卸载核验→释放重试清理，错误如实返回（如 503/500）；单请求失败不释放仍有其它引用的共享组 |
| 客户端取消/断连/超时 | 等待队列中的 placement 取消并清理；已发送/已 adopt 的结果不明不重放；请求引用释放，`users==0` 时推进整组释放，不留租约/占用泄漏 |
| 中心/节点配置变更 | 禁用模型/域、移除 GPU、改 `cards`/`workers_map`/`concurrency`：旧形状停止新放置；旧 active/unknown 组按在途归零→卸载核验→整组释放退出；形状不可变，不扩缩容、不部分退租（71 移除 flux2klein/nemotron 同此路径）。**0.40.17 起**配置收敛按域级 `(gid, gpus)`：只要任一启用模型仍支持该卡集则保留租约，仅移除禁用/删除模型（保留 `used_profiles`）；无任何启用模型支持该卡集时才整组释放；旧模型级 `group_id`/shape 租约不自动改写、不复用（fail-closed），需维护窗口释放后三机同窗口升级、禁止混版 |
| 节点重启 | 内存中租约/组账本与在途请求不持久化；重启后按中心 adopt/续期恢复已 adopt 组，未完成任务标记 interrupted；active 租约 TTL 到期转 unknown 继续占卡，只有节点/管理员显式确认后才释放；旧进程残留按 fail-closed 核验，不冒充已释放 |
| TTL 到期/未知 | TTL 到期只把租约转 unknown，卡继续占用；同域存在 unknown/draining/expired 时新组与新放置 fail-closed，不伪造 0/可用 |
| 跨域争卡 | 同一 `(server_id,gpu)` 只允许一个域；冲突时按 GPU 粒度让路（停/卸载冲突组→显存核验→新域加载），不冲突组不受影响；多卡组要求整组卡空闲 |
| 71 依赖缺失或 venv 不匹配 | 缺失 `/opt/sd.cpp`/镜像或 ASR venv 不满足时对应模型不能加载/候选不得声明可用。2026-12-18 已补齐 `/opt/sd.cpp`、`tela:0.5.18*`/`raylight:2x3090` 镜像并把 ASR venv 修为 `huggingface-hub 0.34.4`；真实验收已通过 71 h3（34G 单卡 141.2s）、h3t（7.1s）与 ASR 5 模型全部转写（qwen3-asr 13.9s、paraformer-zh 54.5s、sensevoice-small 51.5s、whisper-large-v3-turbo 41.4s、granite-speech-4.1-2b 16.9s） |
| 容器身份/直连健康误判 | Docker 28 无顶层 `IPAddress`，`_docker_container_identity` 必须从 `NetworkSettings.Networks` 枚举 IP（0.39.91，否则 h3t/h3v/h3ray `start_service` 就绪超时）；基础键直连 `svc_alive` 必须校验端口监听归属（0.39.92，防 71 外部 `laya-serve` 占 5560 被误判 edit 存活）；容器 `svc_alive` 要求容器身份成功（运行+端口映射），未知 fail-closed（0.39.93） |
| 动态实例停止/驱逐异常 | 停止只在确认容器/进程/端口已停后清理状态并返回成功，失败保留账本重试且不向中心 release；`inst_stopping` 计入跨域 busy；未知用卡/owner 身份 fail-closed；损坏 pidfile 需人工清理（剩余非阻塞 Minor）；`ComfyUI` 探测/停止确认与共享 5568 端口按 pid/argv 归属判定 |

## 8. 验收清单（0.39.93 更新：已实测项标通过，剩余项待验）

> 0.39.89–0.39.93 已实现多实例并行、干完退租、组级心跳、Docker 28/健康身份补强与 `backend=direct` 切换，完成独立复审 Approved 与维护窗口部署；真实节点验收见 §3.3（均经中心 placement，测试后清理，最终 `lease=[]`）。`1cc9069` 聚焦 276 passed / 16 subtests；完整 pytest `10 failed / 1873 passed / 598 subtests`（失败恰为既有基线 library_perf 2、tts_bff 2、tts_history 6）。未勾选项不宣称通过。

- [x] 同模型 `cards=1` 同机多组：70 `h3t` 动态容器 2 并发（`imagehub-h3t-g0` GPU0 端口 16037、`imagehub-h3t-g1` GPU1 端口 16015）两请求均 200（24.8s/25.7s），两组租约并行后清空、容器自动移除，不互相 supersede。
- [ ] 跨 70/71 同模型组同时并行压测（本轮未单独压测，待验）。
- [ ] 组容量：70 TTS `qwen3-tts` 2 并发（`store=false`）租到 GPU0/GPU1 两组（grp-93d8ba、grp-9f2510，各 `workers=1`）均 200，先完成组释放后另一组继续；**单组 `capacity>1` 时前 N 请求复用同一租约、第 N+1 租下一组的复用计数仍待实测**。
- [x] 干完退租：71 IMG/VID 六模型、71 qwen3-asr、70 TTS 双组、70 h3t 动态容器双组、70 h3ray 双卡整组均完成后租约清空；70 TTS 先完成组释放另一组继续；测试后 `lease=[]`。
- [x] 多卡整组：70 `h3ray` `cards=2` 整组（`raylight-h3` 容器 GPU(0,1)）480x480 1s 视频 200 181.8s，完成后租约清空、容器移除；71 单卡心跳无 qwen/moss/edit/h3ray 组；中心整组形状/缺卡无候选规则沿用。
- [ ] TTS 12 模型按组：`qwen3-tts` 2 并发双组已通过；其余 11 模型多组/容量、跨 70/71 组隔离与组级 active/queue 仍待端到端验证。
- [x] 心跳字段：`backend=direct` 后心跳 71 IMG 3（h3/h3t/zimage）/VID 2（h3v/k6）/ASR 5/TTS 12、70 IMG 13（edit×2、h3×2、h3t×2、moss×2、zimage×2、qwen、flux2klein、nemotron）/VID 5（h3ray、h3v×2、k6×2）/ASR 10/TTS 24，全部 `available=true`；组级统计修复已部署，缺测/非法不伪造 0 由单测覆盖。
- [x] 跨域：71 同卡跨域互斥实测通过——drain `srv-70` 后在 71 GPU0 并发发起 IMG `zimage` 与 ASR `qwen3-asr-1.7b`，中心先授 IMG 组 grp-6ceb6d，IMG 200（23.3s）并释放后，再授 ASR 组 grp-74ef8b，ASR 200（38.7s），最终 `leases=[]`；测试图片与 `asr_results` 行已清理（`asr_results` 恢复 8、`jobs`=15、`tts_audio`=116）。其余域组合（IMG/VID↔TTS/OCR/PA）跨域并发让路未单独压测。
- [ ] 异常：配置形状不匹配 `not_admitted`、加载失败不换机、取消无泄漏、配置变更旧组收敛释放、核验 fail-closed 由单测/复审覆盖；**真实 base 重启接管未形成（`systemctl restart imagehub` 会停止 cgroup 内子服务，重启后无运行中服务可接管；动态/base 实例重启接管由单元测试覆盖）；unknown/TTL 等真实场景待验**。
- [x] 71 清理：71 无 ComfyUI 进程/服务；`flux2klein`/`nemotron` 非候选（中心 `model_enabled=false` rev17、IMG models 表无行）；真实 zimage/h3/h3t 请求均通过，未见误入 ComfyUI。
- [x] 71 依赖复制与核对：`/opt/sd.cpp`（1.4G，`sd-server` SHA-256 `ce7efc76…` 与 70 一致）、`tela:0.5.18-ffmpeg`/`tela:0.5.18`/`raylight:2x3090`（镜像 ID 前缀 `3d162bee`/`2a2d521c`/`4e4293b5` 与 70 一致）从 70 只读复制完成；zimage/kandinsky6/tela-models/raylight-models 权重与 tools 脚本核对一致；71 ASR venv `huggingface-hub 0.34.4`、`numpy 2.2.6`、`soundfile 0.13.1`、`hf-xet 1.8.2`，`qwen_asr`/worker 导入通过，`asr-multi` 重启后生效。
- [x] 71 ASR 5 模型全部真实转写通过（drain `srv-70` 定向 71 GPU0，各租约完成后清空，最终 `leases=[]`）：`qwen3-asr-1.7b` 200 13.9s（grp-74ef8b，workers=2）、`paraformer-zh` 200 54.5s（grp-726601，workers=8）、`sensevoice-small` 200 51.5s（grp-f227f6，workers=8）、`whisper-large-v3-turbo` 200 41.4s（grp-a9b6ff，workers=8）、`granite-speech-4.1-2b` 200 16.9s（grp-bdad5d，workers=3）；`asr_results` 测试行已清理恢复 8 行（`jobs`=15、`tts_audio`=116）。
- [x] 71 最终范围：IMG `zimage` 512x512 200 24.5s、`h3` 512x512 200 141.2s（约 34G 单卡可加载/推理，显存风险解除）、`h3t` 512x512 200 7.1s（0.39.91 修复后）；VID `h3v` 480x480 1s 200 16.6s、`k6` 480x480 1s 200 33.4s；ASR 5 模型全部转写通过；`qwen`/`moss`/`edit`/`h3ray` 在 71 不候选；TTS 12 模型、ASR 5 模型、OCR/PADDLEOCR 保持；71 同卡 IMG↔ASR 跨域互斥已通过，**其它域跨域并发组合未单独压测**。
- [ ] 权限/审计：两个普通用户 + 管理员隔离、客户端 `X-Aster-*`/`server_id` 伪造剥离、审计记录不变（本轮未重复验证）。

## 9. 实施阶段与状态

| 阶段 | 内容 | 状态 |
|---|---|---|
| 0 | 0.39.88 部署：ASR/TTS/IMG 释放核验仅判定本域残留进程 | **已完成并已部署 50/71/70（2026-12-17，代码 HEAD `7338f2f`）** |
| A | 71 清理 ComfyUI-only 模型 + 只读复制依赖 + ASR venv 修复 + 配置校正 | **已完成并实测通过（2026-12-18）：依赖复制/核对、venv 修复、rev17 配置；71 zimage/h3/h3t、h3v/k6 与 ASR 5 模型全部真实 200（qwen3-asr 13.9s、paraformer-zh 54.5s、sensevoice-small 51.5s、whisper-large-v3-turbo 41.4s、granite-speech-4.1-2b 16.9s）** |
| B | IMG/VID 按组并行：同模型多组服务/容器/端口隔离、`users==0` 干完退租、组级心跳指标 | **已实现并随 0.39.89–0.39.93 部署（最终代码 HEAD `1cc9069`）；独立复审 Approved；真实节点 70 h3t 动态容器 2 并发、70 h3ray 双卡整组、70 TTS 双组、71 同卡跨域互斥（IMG↔ASR）已通过；跨 70/71 同模型并行、其它域跨域组合与 base 真实重启接管待验** |
| C | TTS 同模型多组/容量、组级心跳与释放核验端到端验证 | **部分验收（`qwen3-tts` 2 并发双组通过）；其余 11 模型多组/容量复用待验** |
| D | 测试、独立审查、维护窗口部署与 §8 验收 | **0.39.89–0.39.93 与 `backend=direct` 切换部署完成（`1cc9069` 聚焦 276 passed / 16 subtests；完整 pytest `10 failed / 1873 passed / 598 subtests`，失败恰为既有基线）；独立复审 Approved；主要真实节点验收通过（含 71 同卡跨域互斥、数据清理无残留），剩余项见 §8；最终生产版本 0.39.93（三机）** |

补充记录（2026-12-18）：
- 0.39.89 部署：三机落位 `app.py`、`queue_sched.py`、`tts_multi/gateway.py`（50 无 tts），备份 `.bak-20261218-0.39.88-before-9bbd24e`；重启 `imagehub-center`，71/70 重启 `imagehub`/`tts-multi`/`asr-multi`；三机 `/api/version=0.39.89`、哈希一致，日志仅既有 `ss` 警告。
- 0.39.90 部署：仅 `app.py` 落位三机，备份 `.bak-20261218-0.39.89-before-a8a1ee8`；三机 `/api/version=0.39.90`、11/11/8 文件哈希一致；`imagehub-center` Traceback 0，节点仅既有 `ss` 警告。
- 0.39.91–0.39.93 部署（均维护窗口 engage→verify 3 次空闲→部署→verify 3 次空闲→release）：0.39.91（`990603b`）状态目录 `/tmp/aster-win-03991.Zk1Hn5`（已 release 删除 state），仅 `app.py` 落位 50/71/70，备份 `.bak-20261218-0.39.90-before-990603b`，三机版本 0.39.91；0.39.92（`34c837b`）目录 `/tmp/aster-win-03992.RqCXmo`，仅 `app.py`，备份 `.bak-20261218-0.39.91-before-34c837b`，三机版本 0.39.92；0.39.93（`1cc9069`）目录 `/tmp/aster-win-03993.muwy42`，仅 `app.py`，备份 `.bak-20261218-0.39.92-before-1cc9069`，三机版本 0.39.93。
- 节点配置切换：70/71 `settings.json` `backend` 由 `comfy` 改为 `direct`（备份 `/opt/vLLM/imagehub/settings.json.bak-20261218-before-backend-direct`），维护窗口目录 `/tmp/aster-win-backend.PYDoMR`，仅重启 71/70 `imagehub`；变更后心跳 71 IMG 3/VID 2、70 IMG 13/VID 5，全部 `available=true`。
- 真实节点验收见 §3.3（71 IMG/VID/ASR 5 模型、70 TTS 双组、70 h3t 动态容器双组、70 h3ray 双卡整组、71 同卡跨域互斥；测试后清理，`lease=[]`）。本次（2026-12-18）仅更新文档，未部署新代码；`1cc9069` 聚焦 276 passed / 16 subtests；完整 pytest `10 failed / 1873 passed / 598 subtests`（失败恰为既有基线 library_perf 2、tts_bff 2、tts_history 6；相对 0.39.90 `a8a1ee8` 的 1870 passed 新增 3 个通过用例）；`py_compile` 通过；剩余非阻塞 Minor 见 §3.3。
- 最终验收补记（文档 HEAD 后补）：71 同卡跨域互斥——drain `srv-70` 后在 71 GPU0 并发发起 IMG `zimage` 与 ASR `qwen3-asr-1.7b`，中心先授 IMG 组 grp-6ceb6d，IMG 200（23.3s）并释放后，再授 ASR 组 grp-74ef8b，ASR 200（38.7s），最终 `leases=[]`。71 ASR 其余 4 模型（drain `srv-70` 定向 71 GPU0）全部真实转写 200：`paraformer-zh` 54.5s（grp-726601，workers=8）、`sensevoice-small` 51.5s（grp-f227f6，workers=8）、`whisper-large-v3-turbo` 41.4s（grp-a9b6ff，workers=8）、`granite-speech-4.1-2b` 16.9s（grp-bdad5d，workers=3）；加 `qwen3-asr-1.7b` 13.9s（grp-74ef8b，workers=2），71 ASR 5 模型全部实测通过，最终 `leases=[]`。测试图片与 `asr_results` 行已清理（`asr_results` 恢复 8、`jobs`=15、`tts_audio`=116，无残留）。真实 `systemctl restart imagehub` 会停止 cgroup 内子服务，重启后无运行中服务可接管，动态/base 实例重启接管由单元测试覆盖。最终生产版本 0.39.93（三机）。**以上 §9 及 §3/§4/§8 的部署与验收记录均为 0.40.16 及之前历史版本；0.40.17 域级租约改造的部署与验收记录以 NOTICE 为准。**

## 10. 0.40.17 域级租约现行口径要点（2026-12-19）

> 本节为域级租约改造（`docs/superpowers/plans/2026-12-19-domain-level-lease.md`）的现行规则摘要；完整规则见 `docs/域级租约规则-2026-12-19.md` 与设计 §25。**已随 0.40.17 部署 50/71/70（2026-12-19，代码 HEAD `3410a16`，版本 `APP_VERSION=0.40.17`/`APP_BUILD=2026-12-19`；部署与验收事实见 NOTICE；当前生产 0.40.24（2026-12-19，代码 HEAD `9e91110`；0.40.24 官方清单含 PA 5562 + 0.40.23 GB 级大文件流式与 Agent 0.7.4 + 0.40.17 域级租约基础 + 0.40.18/0.40.19 UI + 0.40.20 不再启动预加载 + 0.40.21 四域统一 GPU 组空闲 15 秒退租 + 0.40.22 71 GPU0 MinerU 优先级让路）；完整 pytest `10 failed / 2020 passed / 631 subtests`，失败恰为既有基线；各任务与文档审查修复后 Approved，无剩余 Critical/Important）。**

1. **中心只把卡租给域**：租约身份 `(server_id, domain, group_id)`，`group_id = make_group_id(domain, sorted(gpus))` 不含模型；租约形状为域级 canonical 卡形状（`gpus`/`cards=workers=capacity=len(gpus)`/`workers_map={g:1}`/`mem_budget_mb=0`）；请求 placement 保留本次 `model` 与模型级 profile（供资格/能力/数据亲和过滤、节点上下文、对象授权、转发头）。
2. **同租约多模型 adopt**：不同模型 placement 可 adopt 同一 active 域租约（相同 `lease_id/epoch`）；adopt 请求携带 placement 身份、请求 `model` 及 placement 模型 profile 的 `gpus/workers/mem_budget_mb`（不携带 `lease_shape`）；中心依据 placement 记录的 `lease_shape` 校验域级 canonical 租约形状并返回 placement 模型形状及 `lease_shape`；节点只用本地 `group_candidates` 校验域级 `group_id`/`gpus` 与请求模型 profile 并核对 adopt 响应模型形状（不读取 `lease_shape`）；保留 `placement.model` 校验；不同模型不因模型不同被拒或新建第二份租约。
3. **节点域内切换**：TTS/ASR/IMG/VID BFF 与网关按请求模型 profile 构造 headers/加载/卸载；同租约或重叠 GPU 模型互斥、不打断在途；同卡形状模型共享；多卡 `cards>1` 保持整组、不拆给单卡模型；释放覆盖曾使用/全部相关模型及 GPU/进程/端口核验 fail-closed；配置收敛按域级 `(gid, gpus)`：任一启用模型仍支持该卡集则保留租约，仅移除禁用/删除模型（保留 `used_profiles`），无任何启用模型支持时才整组释放；IMG/VID/ASR/TTS 统一按 GPU 组整组空闲 15 秒退租（0.40.21；所有模型计数归零后计时，新请求/adopt 复用取消；配置收敛/撤销/停服/跨域让卡等仍立即释放；宽限期内 legacy 不得进入占用组）；仅 center-adopted 注册模型可执行、TTS 内部回调模型授权收紧、错误分类 fail-closed。
4. **心跳与投放**：心跳按模型上报但同 GPU 组模型共享域级 `group_id`；中心按请求模型过滤资格/能力/数据亲和，active 域租约为 `(server, domain, gpus/group_id)` 匹配跨模型复用；无 active 域租约且无空闲卡按原语义等待；cycle 游标按 `(domain, scope)` 共享位置、按模型 `used_map` 计数与当前模型 `effective_workers` 步长。
5. **兼容与升级**：旧模型级 `group_id`/shape 的 active/unknown 租约不复用、不自动改写（fail-closed，仍占卡）；升级前维护窗口释放旧活跃租约，50/71/70 三机同窗口升级，禁止混版；回滚同窗口。
6. **验收（已随 0.40.17 部署 50/71/70；2026-12-19，代码 HEAD `3410a16`；当前生产 0.40.24，代码 HEAD `9e91110`，0.40.24 官方清单含 PA 5562 + 0.40.23 GB 级大文件流式与 Agent 0.7.4 + 0.40.17 域级租约基础 + 0.40.18/0.40.19 UI + 0.40.20 不再启动预加载 + 0.40.21 四域统一 GPU 组空闲 15 秒退租 + 0.40.22 71 GPU0 MinerU 优先级让路；部署与验收记录见 NOTICE）**：同租约多模型切换（TTS/ASR/IMG/VID，TTS 与 ASR 节点/网关用例、IMG/VID 同卡形状复用）、跨模型 adopt 同一 `lease_id/epoch`、旧模型级租约 fail-closed、cycle 游标共享/步长、释放覆盖全部相关模型与核验 fail-closed、配置收敛与安全（未授权模型拒绝/头剥离/错误分类）；完整 pytest（`3410a16`）`10 failed / 2020 passed / 631 subtests`，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6）；新增聚焦测试含 `tests/test_asr_domain_lease_multimodel.py`、`tests/test_img_domain_lease_multimodel.py` 与 TTS 大量新增用例。
