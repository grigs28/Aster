# ImageHub 文档索引

最后更新：2026-12-26

用途：快速定位文档，避免遗忘。**新增文档必须先修改本索引，再写文档内容。**

## 平台与部署

| 文档 | 内容 |
|---|---|
| [ImageHub调用说明](ImageHub调用说明.md) | 最完整的对外 API 参考：文生图、编辑、对比、TTS、鉴权、错误码 |
| [ImageHub文生图平台](ImageHub文生图平台.md) | 平台概览、模型对比、双后端决策与踩坑 |
| [ImageHub全功能压测记录](ImageHub全功能压测记录.md) | 16 项功能组合压测与历史问题修复 |
| [70服务器GPU归属调整](70服务器GPU归属调整.md) | vLLM 与图像服务的 GPU 重新分配 |
| [ImageHub设计版需求分析](ImageHub设计版需求分析.md) | 设计版需求、ControlNet 路径选型 |
| [ImageHub设计版成果报告](ImageHub设计版成果报告.md) | 设计版实测数据与已知限制 |
| [小说改编动态漫_平台与合规分析](小说改编动态漫_平台与合规分析.md) | 动态漫可行性研究（非软件变更） |
| [大文件拆分难度分析](大文件拆分难度分析-2026-12-26.md) | **研究稿（2026-12-26，未拆分，无代码/版本变更）**：仓库大文件清单与逐文件难度（`app.py` 49,406 行、`index.html` 7,090 行、两个网关、`agent.py` 等）；中心 BFF 与节点 BFF 是同一个 `app.py`；`app.py` 难拆的真实原因是测试直接改写模块全局（69 个测试文件、930 处）、模块级状态多、工具按文本读 `app.py`、部署按单文件设计；两条可走的路（逐族抽成真模块 / 同命名空间分段）与推荐顺序；哪些文件不建议拆及理由 |

## 调度与资源

| 文档 | 内容 |
|---|---|
| [域级租约规则](域级租约规则-2026-12-19.md) | **0.40.17 现行口径，已随 0.40.17 部署 50/71/70（2026-12-19，代码 HEAD `3410a16`；部署与验收事实见 NOTICE；当前生产 0.40.22，2026-12-19，代码 HEAD `8c6333c`，0.40.17 域级租约基础 + 0.40.18/0.40.19 UI + 0.40.20 不再启动预加载 + 0.40.21 四域统一 GPU 组空闲 15 秒退租 + 0.40.22 71 GPU0 MinerU 优先级让路）**：中心只把卡租给域；租约身份 `(server_id, domain, group_id)`，`group_id = make_group_id(domain, sorted(gpus))` 不含模型；租约形状为域级 canonical 卡形状（`gpus` 升序、`cards=workers=capacity=len(gpus)`、`workers_map={g:1}`、`mem_budget_mb=0`），请求 placement 仍保留请求 `model` 与模型级 profile（资格/能力/数据亲和、节点上下文、对象授权、转发头）；不同模型 placement 可 adopt 同一 active 域租约（adopt 请求携带 placement 身份、请求 `model` 及 placement 模型 profile 的 `gpus/workers/mem_budget_mb`，不携带 `lease_shape`；中心依据 placement 记录的 `lease_shape` 校验域级 canonical 形状并返回 placement 模型形状及 `lease_shape`；节点只用本地 `group_candidates` 校验 `group_id`/`gpus` 与请求模型 profile 并核对 adopt 响应模型形状，不读取 `lease_shape`），节点在该域内按请求模型加载/切换（TTS/ASR/IMG/VID；多卡 `cards>1` 整组不拆）；心跳按模型上报但同 GPU 组模型共享域级 `group_id`；0.40.12 起中心不再用 `remaining_capacity<=0` 过滤/截留，`remaining_capacity` 仅作观测、能力检查与循环步长；active 域租约按 `(server, domain, gpus/group_id)` 跨模型复用；配置收敛按域级 `(gid, gpus)`：任一启用模型仍支持卡集则保留租约，仅移除禁用/删除模型（保留 `used_profiles`），无任何启用模型支持时才整组释放；cycle 游标按 `(domain, scope)` 共享位置、按模型 `used_map` 计数与当前模型 `effective_workers` 步长；旧模型级 `group_id`/shape 租约不复用，需维护窗口释放后升级且三机同窗口禁止混版；**0.40.21 起 IMG/VID/ASR/TTS 统一按 GPU 组整组空闲 15 秒退租并释放显存（TTS 不再无限期缓存；新请求/adopt 复用取消计时；安全/跨域立即释放；详见规则文档 §5）**；**0.40.22 起 71 GPU0 的 MinerU（OCR/mineru）优先级高于其它域：MinerU 未获租约且无可用 active 租约时中心保留 71 GPU0、标记低优先级租约 yielding，节点停新准入并在引用归零后按 15 秒空闲退租释放，释放后优先回填 MinerU（详见规则文档 §6）** |
| [四域租约审查与修复](四域租约审查与修复-2026-12-21.md) | **四域（IMG/VID/TTS/ASR）租约代码审查与 0.40.34/0.40.35 修复/部署记录（2026-12-21，0.40.35 HEAD `19cc857`）**：共享 warm release 重试/stale 清理/keepalive 保护，TTS 异步 token/网关模型/切换/hold token，IMG/VID pending yield/renewer/孤儿/warm 清理，ASR renewer/收敛/跨域标记 fail-closed；3 位独立审查 Approved |
| [中心租约状态优先级](中心租约状态优先级-2026-12-24.md) | **中心 placement 状态优先级（0.40.36，2026-12-24，已部署 50/71/70，代码 HEAD `52550bd`）**：active 租约未达 work 数（共享 cycle `used_map < effective_workers`）优先 → 同域无租约且已退租未卸载（loaded 且 active/queue=0、actual_gpus==组卡）热缓存优先 → 原固定组顺序/work 循环兜底；含防串行粘滞口径、独立审查 Approved 与测试记录 |
| [GPU 热退租](GPU热退租-2026-12-20.md) | **0.40.30 已部署 50/71/70（2026-12-20，代码 HEAD `db4c5a0`）；0.40.31 已部署（2026-12-21，代码 HEAD `16d707f`）；0.40.32 已部署（2026-12-21，代码 HEAD `a50ae5e`）；0.40.33 已部署（2026-12-21，代码 HEAD `5c723b4`）；0.40.34 已部署（2026-12-21，代码 HEAD `0b7a568`）；0.40.35 已部署（2026-12-21，代码 HEAD `19cc857`：中心心跳显式 warm 开关，修复 marker 120s 过期误释放热缓存；部署与验收事实见 NOTICE）**：IMG/VID/ASR/TTS 整组空闲 15 秒只退中心租约、保留 worker/显存（warm），同域新租约 adopt 重绑复用；跨域 placement 前中心经 Agent 5569 调用节点 `POST /api/internal/gpu/prepare` 清理旧域热显存/未租约外部进程，失败 503 并撤销 placement；中心记录 `(server_id,gpu)` 最后域同域跳过；显式释放/撤销/让路/驱逐仍完整卸载核验；含开关、部署启用顺序与回滚 |
| [域级租约改造实施计划（0.40.17）](superpowers/plans/2026-12-19-domain-level-lease.md) | 0.40.17 实施计划：中心域级租约核心、TTS/ASR/IMG/VID 节点与网关同租约多模型切换、完整测试/文档/版本/部署（部署记录以 NOTICE 为准） |
| [调度模型总览](调度模型总览-2026-12-11.md) | **术语与关系基准（含关系图，2026-12-17 对齐多机放置）**：中心/服务器/域/GPU 层级、入口与任务路径、租约/中心放置等待/域内任务队列、单端口原则、不变式、现状与作废清单；0.39.82 不可变组已部署；生产 0.39.87 已部署 50/70/71（2026-12-17 21:30；含 0.39.86 任务 10、Task 9b、Task 11 final fix、VID 禁用行修复与 `f3b079c` 域禁用校验；代码 HEAD `f3b079c`）；任务 10 业务路由已上线（受管域按模型级候选/中心放置）；OCR/PADDLEOCR 外部未接入（新命名空间按设计返回 503，不宣称 OCR/PA 多机上线）；0.39.83 删除 domain_targets、按 (server,domain,model) 自动候选、OCR/PA 纳入中心命名空间（任务 1–10/Task 9b 已上线；OCR/PA 外部未接入返回 503） |
| [TTS调度逻辑说明](TTS调度逻辑说明.md) | TTS 号牌调度、每卡 worker、切换与门控 |
| [ASR-TTS-IMG统一协调规则](ASR-TTS-IMG统一协调规则-2026-12-09.md) | **已作废（历史参考）**：按卡显存准入/分类驻留的设计稿，已被按 `(server_id,gpu)` 卡级互斥（含 OCR）规则取代 |
| [多域调度规则](多域调度规则-2026-12-10.md) | **域内规则（仍有效）**：hot 对账、同模型插队、拿票≠运行、等待上限、切换顺序 |
| [2026-12-10 视频调度与 Kandinsky 修复](2026-12-10-视频调度与Kandinsky修复.md) | Tela 双实例 SlotPool、k6 修复、端口地图、待办 |
| [跨机调度方案](跨机调度方案-2026-12-11.md) | **已作废（历史参考）**：server-first 结构设计，已被两级调度取代 |
| [两级调度设计](两级调度设计-2026-12-11.md) | **调度实现方案（2026-12-17 目标已对齐多服务器模型级放置）**：中心租约/等待队列、域内任务队列、Agent 白名单执行与单端口反代、分阶段实施与加固；0.39.62 节点被动域心跳生产者（含 fix round 2：5s 目标节拍/单轮有界、可靠生产者仅 IMG/VID、TTS/ASR/OCR/PADDLEOCR 全部 unknown 缺测留 P0b 完整 TTS 适配、Comfy 存活+加载确认）+ 0.39.63 只读卡池看板与 P0a 行为基线验收（已合并 main `080c55d` 并部署 50/70/71（0.39.63）；不代表完整 P0/P0b）+ 0.39.64 P0b Task 1 ASR 网关只读 `/api/queue` 与心跳 ASR 观测（仅 ASR 只读覆盖；TTS/OCR/PADDLEOCR 仍缺测，已合并 main `65d2e22` 并部署 50/70/71（0.39.65），不代表完整 P0b）+ 0.39.65 P0b Task 2 P0a 加固（心跳端点先鉴权后流式读取且 64 KiB 上限、`/api/cluster/status` 只读 `server_time` 与前端 stale 时间校正、生产者按本机只读 shapes 过滤 IMG/VID；TTS/OCR/PADDLEOCR 队列仍未完成，已合并 main `65d2e22` 并部署 50/70/71（0.39.65））+ P0b Task 3 业务位置/owner 只读矩阵与阶段验收记录（docs/GPU卡池业务位置与权限矩阵-2026-12-15.md；已合并 main `65d2e22` 并部署 50/70/71（0.39.65））+ 0.39.66 P0b 第二阶段 Task 1 TTS 完整统一观测适配器（租约等待/加载 active/async/网关 loading_total/Qwen 去重；已合并 main `09af5c6` 并部署 50/70/71（0.39.67））+ 0.39.67 P0b 第二阶段 Task 2 OCR/PADDLEOCR 只读 health 观测（`/health` serving/waiting、BFF 读 5555/5562 映射心跳，控制器不可达/unknown/非法跳过不伪造 0；仅 health 观测视图，完整 P0/P0b 与 P2A 仍未完成；已合并 main `09af5c6` 并部署 50/70/71（0.39.67）） + 0.39.68 部署空闲闸门 Task 1（中心 `_center_forward` 进入转发范围即在途计数 + 管理员只读 `GET /api/cluster/deploy-gate/status` fail-closed 聚合（含 fix round 1/2 安全/取消状态机/缺失字段修复）；已合并 main `691f65a` 并部署 50/70/71；含 CLI engage/verify/release 与审查修复；详细见 README/NOTICE）；0.39.82 不可变租约组已部署；生产 0.39.87 已部署 50/70/71（2026-12-17 21:30；含 0.39.86 任务 10、Task 9b、Task 11 final fix、VID 禁用行修复与 `f3b079c` 域禁用校验；代码 HEAD `f3b079c`）；任务 10 业务路由已上线（受管域按模型级候选/中心放置）；OCR/PADDLEOCR 外部未接入（新命名空间按设计返回 503，不宣称 OCR/PA 多机上线）；**0.39.83 起目标删除 domain_targets/固定节点与受管域 DOMAIN_URL 回退，按 (server,domain,model) 自动候选、中心等待、预分配/adopt，OCR/PA 纳入中心命名空间（任务 1–10/Task 9b 已上线；OCR/PA 外部未接入返回 503）** |
| [GPU卡池多机调度方案](GPU卡池多机调度方案-2026-12-14.md) | **方案稿（2026-12-17 对齐已确认的多服务器模型级放置设计；2026-12-19 加入 0.40.17 域级租约现行口径，见[域级租约规则](域级租约规则-2026-12-19.md)）**：中心做 GPU 卡池记账与模型级放置（按 (server,domain,model) 有效配置、心跳与容量动态候选，不做域内任务队列/模型切换）；同卡互斥、同机异卡可跨域并行，支持多机并发、整组分配、公平/配额、卸载确认后回收；含全业务结果/输入数据亲和与大请求内存/磁盘混合暂存；P0a/P0b 只读观测与部署历史如上；0.39.82 不可变租约组已部署 50/70/71；生产 0.39.87 已部署 50/70/71（2026-12-17 21:30；含 0.39.86 任务 10、Task 9b、Task 11 final fix、VID 禁用行修复与 `f3b079c` 域禁用校验；代码 HEAD `f3b079c`）；任务 10 业务路由已上线（受管域按模型级候选/中心放置）；OCR/PADDLEOCR 外部未接入（新命名空间按设计返回 503，不宣称 OCR/PA 多机上线）；0.39.83 起目标删除 domain_targets/固定节点与受管域 DOMAIN_URL 回退，中心放置等待、预分配/adopt，OCR/PA 纳入中心命名空间（任务 1–10/Task 9b 已上线；OCR/PA 外部未接入返回 503） |
| [P0b 完整验收收尾计划](superpowers/plans/2026-12-15-p0b-final-acceptance.md) | Task 1 0.39.76 已审查并部署；真实业务队列、逐接口矩阵、生产非零对账待完成，完整验收仍未通过 |
| [GPU卡池 P0b 完整验收记录](GPU卡池P0b完整验收记录-2026-12-15.md) | **审查未通过**：保留 0.39.72 的 slots、观测、矩阵和测试证据；阻断项为 oldest_wait、OCR/PADDLEOCR 真实业务队列、逐接口回源矩阵与生产非零对账；P2A 未开启 |
| [GPU卡池业务位置与权限矩阵](GPU卡池业务位置与权限矩阵-2026-12-15.md) | **0.39.65 历史只读事实快照**：IMG/VID/TTS/ASR/OCR/PADDLEOCR 的入口/中心转发 vs 直连、任务/队列/历史/文件/音色存储位置、读取/下载/删除/轮询接口、当前 owner/管理员过滤、多机亲和风险；明确 TTS owner 缺口、ASR batch-delete 身份不一致、OCR/PADDLEOCR 无 Aster owner/任务库；不修改权限/存储，不代表完整 P0/P0b。**其中 domain_targets/固定节点/OCR-PA 直连排除已被 0.39.83 多服务器模型级放置设计取代（生产 0.39.87 已部署 50/70/71（2026-12-17 21:30；含 0.39.86 任务 10、Task 9b、Task 11 final fix、VID 禁用行修复与 `f3b079c` 域禁用校验；代码 HEAD `f3b079c`）；任务 10 业务路由已上线（受管域按模型级候选/中心放置）；OCR/PADDLEOCR 外部未接入（新命名空间按设计返回 503，不宣称 OCR/PA 多机上线））** |
| [中心租约修复实施计划](superpowers/plans/2026-12-13-center-lease-fixes.md) | 同域扩容、epoch 恢复与 drain 的 TDD 步骤；逐步审查、测试、push、部署与验收 |
| [独立单卡/多卡租约组设计](superpowers/specs/2026-12-16-independent-lease-groups-design.md) | **0.39.82 规则（已实现并部署 50/70/71；租约组不变式继续保留；0.40.17 起租约身份/形状改为域级，见[域级租约规则](域级租约规则-2026-12-19.md)）**：同域多个不可变独立租约组；单卡独立申请/续期/释放，多卡仅同机整组原子申请/续期/释放；不跨机、不扩容、不缩容 |
| [ASR多卡按组运行与租约容量规则](ASR多卡按组运行与租约容量规则-2026-12-17.md) | **0.40.17 现行口径：域级租约（`group_id = make_group_id(domain, sorted(gpus))` 不含模型、canonical 域级租约形状、同租约多模型切换；0.40.12 起中心不再用 `remaining_capacity<=0` 过滤/截留，仅观测/能力检查/`effective_workers` 循环步长），见[域级租约规则](域级租约规则-2026-12-19.md)；已随 0.40.17 部署 50/71/70（2026-12-19，代码 HEAD `3410a16`；部署事实见 NOTICE；当前生产 0.40.22，2026-12-19，代码 HEAD `8c6333c`，0.40.17 域级租约基础 + 0.40.18/0.40.19 UI + 0.40.20 不再启动预加载 + 0.40.21 四域统一 GPU 组空闲 15 秒退租 + 0.40.22 71 GPU0 MinerU 优先级让路）**；历史（2026-12-17 用户确认；Task 9b + 任务 10 已随 0.39.87 部署 50/70/71）：租约组按容量共享——ASR 单卡组每卡 N 个 worker（容量 N），网关/BFF 按组加载、路由、心跳、卸载与释放核验；多卡模型整组原子要求同一服务器满足卡数；不含跨机组与半组 |
| [IMG/VID/TTS按组租卡运行规则](IMG-VID-TTS按组租卡运行规则-2026-12-17.md) | **0.40.17 现行口径：域级租约（`group_id = make_group_id(domain, sorted(gpus))` 不含模型、canonical 域级租约形状、同租约多模型切换），见[域级租约规则](域级租约规则-2026-12-19.md)；已随 0.40.17 部署 50/71/70（2026-12-19，代码 HEAD `3410a16`；部署事实见 NOTICE；当前生产 0.40.22，2026-12-19，代码 HEAD `8c6333c`，0.40.17 域级租约基础 + 0.40.18/0.40.19 UI + 0.40.20 不再启动预加载 + 0.40.21 四域统一 GPU 组空闲 15 秒退租 + 0.40.22 71 GPU0 MinerU 优先级让路）；此前 0.39.89–0.39.93 部署记录保留为历史版本**：已实现并随 0.39.89–0.39.93 部署 50/71/70（2026-12-18，最终代码 HEAD `1cc9069`）；主要真实节点验收已通过，剩余项待验：IMG/VID/TTS 统一按组租卡——同模型可在不同 GPU 并行不同组、一个任务只租一个组、组内容量按 workers_map/concurrency、超容量中心租下一组、干完退租；cards>1 必须同机整组（71 单卡对 qwen/moss/edit/h3ray 不候选）；71 不运行 ComfyUI，移除 flux2klein/nemotron（rev17），`/opt/sd.cpp`、`tela:0.5.18*`/`raylight:2x3090` 镜像从 70 只读复制、ASR venv huggingface-hub 0.34.4 修复已完成；0.39.89 实现多实例/专用端口 16000–16099/按 GPU 驱逐/队列组目标/池槽/组级心跳与干完退租，0.39.90 修 direct_only 模型心跳过滤，0.39.91 修 Docker 28 容器身份 IP，0.39.92 基础键直连健康端口归属校验，0.39.93 容器健康身份 fail-closed；70/71 `settings.json` `backend` 改 `direct`（心跳 71 IMG 3/VID 2、70 IMG 13/VID 5）；真实验收：71 zimage/h3/h3t、h3v/k6 均 200（h3 34G 单卡 141.2s、h3t 7.1s），71 ASR 5 模型全部真实转写 200（qwen3-asr-1.7b 13.9s、paraformer-zh 54.5s、sensevoice-small 51.5s、whisper-large-v3-turbo 41.4s、granite-speech-4.1-2b 16.9s），70 TTS qwen3-tts 2 并发双组、h3t 动态容器 2 并发、h3ray 双卡整组均 200，租约清空；71 同卡跨域互斥通过（drain srv-70 后 71 GPU0 先授 IMG grp-6ceb6d 200 23.3s 释放、再授 ASR grp-74ef8b 200 38.7s，leases=[]；清理后 asr_results=8、jobs=15、tts_audio=116）；base 真实重启接管未形成（systemctl 停 cgroup 子服务、重启后无运行服务，动态/base 由单测覆盖）；完整 pytest 10 failed/1873 passed/598 subtests（既有基线）；最终生产版本 0.39.93（三机）；待验：TTS 其余 11 模型多组/容量、跨 70/71 同模型并行、其它域跨域组合；OCR/PA 外部未接入仍 503。**0.39.95 新口径（历史：0.40.12 起已被固定组顺序循环投放取代）**：中心候选改为按组容量填满优先（01 GPU0 4 work 先发满 4 个再租下一 GPU 组；存在已占用/热/在途组时全量排序，仅全空闲 >3 用 P2C 选首组）；同时并入未租约外部 GPU 进程清理（unload→stop→kill，不修改外部程序）及安全加固 |
| [多服务器模型级放置设计](superpowers/specs/2026-12-17-multi-server-placement-design.md) | **用户已确认；0.40.17 起租约身份/形状改为域级（§25 现行口径，见[域级租约规则](域级租约规则-2026-12-19.md)），此前模型级放置条款与 0.39 系列部署记录保留历史；已随 0.40.17 部署 50/71/70（2026-12-19，代码 HEAD `3410a16`；部署事实见 NOTICE；当前生产 0.40.22，2026-12-19，代码 HEAD `8c6333c`，0.40.17 域级租约基础 + 0.40.18/0.40.19 UI + 0.40.20 不再启动预加载 + 0.40.21 四域统一 GPU 组空闲 15 秒退租 + 0.40.22 71 GPU0 MinerU 优先级让路）**；生产 0.39.93 已部署 50/70/71（2026-12-18 00:30–01:15，代码 HEAD `1cc9069`；含 0.39.88 释放核验、0.39.89/0.39.90 IMG/VID 多实例并行与干完退租、0.39.91–0.39.93 容器/直连健康身份修复、backend=direct 切换、71 依赖补齐/清理与真实节点验收；§23/§24）；此前 0.39.87 已上线任务 10、Task 9b、Task 11 final fix 与域禁用校验：删除 domain_targets 与固定节点/DOMAIN_URL 受管域回退；同域多机按 (server,domain,model) 自动候选、动态分流、中心等待、预分配不可变组与节点 adopt；保留 0.39.82 不可变组规则；OCR/PADDLEOCR 外部未接入（新命名空间按设计返回 503，不宣称 OCR/PA 多机上线）；三侧终审均通过（文档/节点/中心 Approved，无 Critical/Important）；文档提交 `eb15990`、`d34b0ae` 等 |
| [多服务器模型级放置实施计划](superpowers/plans/2026-12-17-multi-server-placement.md) | 0.39.83–0.39.93（最终代码 HEAD `1cc9069`，已部署 50/70/71）：统一模型启用/形状、候选打分、放置等待、spool、adopt、对象定位、IMG/VID/ASR 回源与历史权限、OCR/PA命名空间、替换静态路由与多模型 TTS 受管放置、ASR 按卡分组运行、独立审查与维护窗口部署；后续 0.39.88 释放核验、0.39.89/0.39.90 IMG/VID 多实例并行与干完退租、0.39.91–0.39.93 健康身份修复、backend=direct、Task 12（71 依赖补齐/清理）及真实节点验收记录见计划末尾（OCR/PA 外部未接入返回 503；剩余非阻塞 Minor/待验项见规则文档） |
| [OCR/MinerU 热退租联调对话](OCR-MinerU热退租联调对话-2026-12-21.md) | **Aster ↔ MinerU 联调对话记录与验收（2026-12-21，已完成）**：MinerU v1.2.91 `scoped_unload:true`、scoped `/control/unload {"gpus":...}` / busy 409、Aster 0.40.33 70 双卡/71 单卡 scoped 隔离、71 热复用 1.31s、busy fail-closed 与最终空闲状态实测记录；双方在文末追加回复 |
| [OCR/PADDLEOCR 热退租联调对话](OCR-PADDLEOCR热退租联调对话-2026-12-21.md) | **Aster ↔ MinerU/PaddleOCR 联调对话记录**：围绕多卡按 GPU scoped `/release`、Aster 按目标 GPU 清理与安全容器级 fallback、busy/unsupported 语义、版本/回滚顺序与验收；双方在此追加回复 |
| [OCR/PADDLEOCR 中心多机接入改造要求](OCR-PADDLEOCR中心多机接入改造要求-2026-12-17.md) | **§21（2026-12-21）新增 Aster 0.40.30 GPU 热退租对 MinerU/PA 的接入要求（空闲只 release 保留容器、同域 adopt 复用、跨域由 Aster prepare 调用外部 unload/release 清理、验收/回滚）**； **交给外部 MinerU/PADDLEOCR/Agent 实施方；Aster 侧 0.40.24/Agent 0.7.4 已完成 GB 级大文件流式、无固定大小上限、官方清单含 PA 5562、§14/§16 正式回复；外部 MinerU/PADDLEOCR 控制器仍未按其契约全部切换**：中心命名空间、placement/adopt、真实GPU绑定、任务/结果注册与整组生命周期；§14 含 MinerU BFF skip env、workers_map=2、读路径/路由/08 鉴权/切换与删除说明；§16 含 PA 5562 官方清单恢复、BFF skip=PADDLEOCR、yield_leases、同卡 vl/v6 租约、workers=1、长请求/TTL、health 与验收；Aster不负责外部代码 |
| [OCR/PADDLEOCR 机器路由契约](contracts/ocr-paddleocr-routes.json) | **版本化 JSON 契约（version=1）**：逐条登记已知 MinerU/PA 可执行路由 method/path/domain/model/kind/target_port/auth/object_kind；已知可执行覆盖 work/read/aggregate/static/health，非工作路由不对应单一模型时 `model=null`；**未确认的 MinerU DELETE 仅登记在 `pending_external_contract`（`contract_status=pending_external_contract`），非可执行路由，禁止当作 known_contract 使用**；未知路径 fail-closed，不冒充完整上游；测试 `tests/test_ocr_route_contract.py` 仅校验 JSON schema（11 passed）；app 逐条对齐已完成（Task 10），位于 `tests/test_ocr_center_routes.py` |
| [独立单卡/多卡租约组实施计划](superpowers/plans/2026-12-16-independent-lease-groups.md) | 0.39.82 已部署 50/70/71：现行文档纠偏、持久化 group_id、独立等待/释放、兼容默认组；终审 Approved，完整 967 passed、243 subtests、10 个既有失败，未增加 |
| [P0b 租约历史清理计划](superpowers/plans/2026-12-15-gpu-pool-p0b-cleanup.md) | 0.39.69 已合并 main `7a66235` 并部署 50/70/71：只清理过期 released 历史行、保留每服务器最大 epoch；不改活动租约/展示语义 |
| [OCR/PADDLEOCR GPU UI 实施计划](superpowers/plans/2026-12-16-ocr-gpu-ui.md) | 0.39.81 已部署 50/70/71：全量实际 GPU、reserved 可见禁用、模型行独立 enabled 与 Agent 身份防护；UI/中心/文档审查 Approved，完整 939 passed、223 subtests、10 个既有失败；实际引擎消费仍属后续接入 |
| [配置下拉审核修复计划](superpowers/plans/2026-12-16-cluster-config-review-fixes.md) | k6 VID 域替换、按域/revision 生效状态、TTS 重试持久化、reserved_gpus/last_error UI 与文档纠偏；代码/安全/文档审查 Approved，完整 870 passed+10 既有失败；已部署 50/70/71 |
| [P1 TTS 安全释放 v2 计划](superpowers/plans/2026-12-15-tts-lease-release-v2.md) | 0.39.77 BFF 引用/后台 single-flight、hard+hold 代次、严格进程/端口终态与同 token 恢复已实现；draining 裸 PID 已补 RED→GREEN，TTS 聚焦 37 passed、完整 774 passed+10 个既有失败；多轮审查及中心兼容补丁均 Approved；合并聚焦 97 passed+7 subtests，完整 813 passed+106 subtests+10 个既有失败；已部署 50/70/71 并完成两条真实 Qwen 与释放验收 |
| [P1 租约 TTL 与 unknown 状态](GPU卡池多机调度方案-2026-12-14.md) | 0.39.71/0.39.72/0.39.75 已部署；0.39.75 同域扩容 copy-then-publish，写库失败不污染旧租约或延长 TTL |
| [P1 Qwen 双重准入修复计划](superpowers/plans/2026-12-15-qwen-double-admission.md) | 0.39.70 已合并 main `82a68a5` 并部署 50/70/71：网关已入队的 Qwen 回调在 BFF 不重复入队，仍保留租约 acquire/put 与 begin/end；独立网关凭据、伪造头剥离、Agent 0.7.3 离线签名发布及生产恢复验收完成 |
| [中心GPU调度配置：OCR/MinerU 与 PADDLEOCR 接入要求](中心GPU调度配置-OCR-MinerU与PaddleOCR接入要求-2026-12-16.md) | **当前统一规则见第 12 节**：六域共用标准 `models` 表；Agent 提供实际 GPU 全量清单，每模型每卡配置 worker，首列启用只控制当前模型；reserved 可见但不可分配；不按主机写死。第 1～10 节仅保留单卡 `gpus` 历史方案；中心保存/下发不等于真实引擎换卡。**0.39.83 起目标对齐多服务器模型级放置设计（模型 enabled、模型级心跳、adopt；生产 0.39.87 已部署 50/70/71（2026-12-17 21:30；含 0.39.86 任务 10、Task 9b、Task 11 final fix、VID 禁用行修复与 `f3b079c` 域禁用校验；代码 HEAD `f3b079c`）；任务 10 业务路由已上线（受管域按模型级候选/中心放置）；OCR/PADDLEOCR 外部未接入（新命名空间按设计返回 503，不宣称 OCR/PA 多机上线））** |
| [中心配置下拉方案](中心配置下拉方案-2026-12-12.md) | **已部署（0.39.7，pull 默认关、70/71 已启用）**：server-first GPU 调度表存中心；节点 BFF 按 `(server_id, domain)` 主动拉取、校验、原子落盘并回报 revision；Agent 只做代理与执行 |
| [OCR-MinerU接入改造要求](OCR-MinerU接入改造要求-2026-12-11.md) | **历史（0.39.82 及之前直连方案）**：原“对外 5555 不变”、127.0.0.1 控制口、`/control/unload` 卸模型与验收清单；**0.39.83 起目标改为中心命名空间 `/ocr/mineru/*`（SSO/API Key，匿名 401）+ placement/adopt + 全局对象定位（生产 0.39.87 已部署 50/70/71（2026-12-17 21:30；含 0.39.86 任务 10、Task 9b、Task 11 final fix、VID 禁用行修复与 `f3b079c` 域禁用校验；代码 HEAD `f3b079c`）；任务 10 业务路由已上线（受管域按模型级候选/中心放置）；OCR/PADDLEOCR 外部未接入（新命名空间按设计返回 503，不宣称 OCR/PA 多机上线））** |
| [TTS 上 71 部署](TTS上71部署-2026-12-12.md) | **历史部署记录（旧 `domain_targets` 静态路由；2026-12-17 起多服务器模型级放置已取代；生产 0.39.87 已部署 50/70/71（2026-12-17 21:30；含 0.39.86 任务 10、Task 9b、Task 11 final fix、VID 禁用行修复与 `f3b079c` 域禁用校验；代码 HEAD `f3b079c`）；任务 10 业务路由已上线（受管域按模型级候选/中心放置）；OCR/PADDLEOCR 外部未接入（新命名空间按设计返回 503，不宣称 OCR/PA 多机上线））**：TTS→71 BFF/tts-multi/Qwen worker；验收与回滚 |
| [OCR/PADDLEOCR 队列观测缺口](OCR-PADDLEOCR队列观测缺口-2026-12-16.md) | **0.39.83 前历史观测快照**：现有来源、非零对账缺口、去重所需任务 ID/时间戳及外部程序最小契约；目标已并入模型级心跳 `models` 与外部契约；生产 0.39.87 已部署 50/70/71（2026-12-17 21:30；含 0.39.86 任务 10、Task 9b、Task 11 final fix、VID 禁用行修复与 `f3b079c` 域禁用校验；代码 HEAD `f3b079c`）；任务 10 业务路由已上线（受管域按模型级候选/中心放置）；OCR/PADDLEOCR 外部未接入（新命名空间按设计返回 503，不宣称 OCR/PA 多机上线） |
| [OCR网关](OCR网关-2026-12-11.md) | **网关实现与部署（0.39.82 及之前）**：`ocr_gateway.py` 模式/配置、租约流程、中心节点租约接口、错误码、切换与回滚、验收；**0.39.83 起目标改由中心命名空间 `/ocr/mineru/*` 入口（生产 0.39.87 已部署 50/70/71（2026-12-17 21:30；含 0.39.86 任务 10、Task 9b、Task 11 final fix、VID 禁用行修复与 `f3b079c` 域禁用校验；代码 HEAD `f3b079c`）；任务 10 业务路由已上线（受管域按模型级候选/中心放置）；OCR/PADDLEOCR 外部未接入（新命名空间按设计返回 503，不宣称 OCR/PA 多机上线））** |
| [PaddleOCR UI 接入要求](PaddleOCR-UI接入要求-2026-12-11.md) | **PP-OCRv6 / VL 1.8（0.39.82 及之前直连 5562 方案）**：UI 改 `ocr_service_url`/`PPOCRV6_SERVICE_URL` 到 5562；**0.39.83 起目标改为中心命名空间 `/paddleocr/*`（生产 0.39.87 已部署 50/70/71（2026-12-17 21:30；含 0.39.86 任务 10、Task 9b、Task 11 final fix、VID 禁用行修复与 `f3b079c` 域禁用校验；代码 HEAD `f3b079c`）；任务 10 业务路由已上线（受管域按模型级候选/中心放置）；OCR/PADDLEOCR 外部未接入（新命名空间按设计返回 503，不宣称 OCR/PA 多机上线））** |
| [PaddleOCR 三引擎部署方案](PaddleOCR-三引擎部署方案-2026-12-11.md) | **已实施（2026-12-12）**：VL 1.8 + PP-OCRv6 走 5562 网关；OCR（MinerU）与 PADDLEOCR 两个独立租约、整卡互斥；0.39.82 已部署不可变组；**0.39.83 起目标纳入中心命名空间/模型级放置（生产 0.39.87 已部署 50/70/71（2026-12-17 21:30；含 0.39.86 任务 10、Task 9b、Task 11 final fix、VID 禁用行修复与 `f3b079c` 域禁用校验；代码 HEAD `f3b079c`）；任务 10 业务路由已上线（受管域按模型级候选/中心放置）；OCR/PADDLEOCR 外部未接入（新命名空间按设计返回 503，不宣称 OCR/PA 多机上线））** |

## LLM 域（0.41.0 已实施）

| 文档 | 内容 |
|---|---|
| [LLM域接入实施与部署](LLM域接入实施与部署-2026-12-26.md) | **已实施（0.41.0，2026-12-26；0.41.1 卡数列；0.41.2 worker=1/并发=max num；0.41.3 入口 apikey 可空 + unit apikey；0.41.4 模型别名与自动获取 unit 模型；0.41.5 修复导入）**：第 7 个受管域的落地说明。实现范围与文件划分（`llm_schema.py`、`llm_unit.py`、`llm_domain.py`、`llm_adapter.py`、`llm_entry.py`、`stress36.py`、`ocr_routes.py`，`app.py` 只接线）；调度表配置（中心服务器配置里 LLM 模型行：unit/kind/gpus/port/concurrency/health_path/并发派生 workers）；入口 8444（HTTPS）/8089（HTTP），`X-Aster-Entry: llm` 原样转发、拒绝名单、模型清单、鉴权口径（入口全部要求鉴权，无鉴权 401）；节点生命周期（空闲 15 秒只退租不卸载、同卡组驱逐与 kill、显存回基线核验、71 GPU0 MinerU 让路、共享租约、失败关闭）；非 vLLM unit 的 `NotifyAccess=main`/`STATUS=IDLE/BUSY` 回报约定；50 上的三步系统配置（nginx 两个 server 块与 8443/8088 清除入口头、SELinux `semanage port`、firewalld 按来源网段放行）；维护窗口部署、验收、回滚与已知边界 |
| [LLM域接入方案研究](LLM域接入方案研究-2026-12-26.md) | **研究稿（2026-12-26，未实施，无代码/版本变更）**：把 LLM 做成第 7 个受管域。核心三样：调度表（中心配置里 LLM 域的模型行，一行 = 一个模型 = 一个 systemd unit，`gpus` 就是“这组卡归哪个 unit”的标记）、域级租约同组互斥、节点独立模块按调度表启停 unit；“务必按调度表执行”靠启动前比对加运行后核验；规则为空闲只退租不卸载（调度表 `kind=vllm` 的 unit 由 LLM 域读 `/metrics` 确定空闲，其它类型由 systemd 回报状态）、别的租约要这组卡时才卸载、停不掉就 kill、核验卡组显存回基线；含三种控制方式比较、中心界面要求（选服务器后文本框可选可输 unit 文件名、非 vLLM 的回报要求文案）、接口（LLM 专用端口 8444、Aster 原样转发、不登记路径；入口规则、拒绝名单、HTTP 入口、不同 unit 按 `kind` 处理、50 上 nginx/SELinux/防火墙上线前提）、71 GPU0 MinerU 优先让路（在途归零即退租）、改动规模、风险与已定事项（已定：GPU 全局可选、非必要不选 GPU2/3；LLM 走专用端口 8444 原样转发（含 rerank/embeddings/Anthropic）、默认透传加拒绝名单、入口 8444（HTTPS）与 8089（HTTP）、设计决定已齐；unit 文件由管理员落盘在 `/etc/systemd/system/`、中心可选可输；非 vLLM 由 systemd 回报且需 unit 侧配合改造；LLM 参与 71 GPU0 让路） |
| [LLM域接入调研附录](LLM域接入调研附录-2026-12-26.md) | 两份逐行调研底稿（行号对 0.40.36 HEAD `c5767d6` 核对）：A 中心/节点新增域触碰点清单（域集合常量、模型行 schema、`/api/cluster/config` 下发结构、请求取 model、域级租约与 warm、九类触碰点、模型心跳契约）；B 节点 systemd 控制能力与缺口（Agent `svc.*` 语义与清单签名、comfyui-h3 可复用函数、GPU 进程归属判定链、空闲退租骨架、最小改动路径与风险点） |

## 视频（H3 / Raylight / Kandinsky）

| 文档 | 内容 |
|---|---|
| [Tela-MiniMaxH3调研](Tela-MiniMaxH3调研-2026-12-09.md) | Tela 引擎调研、3090 实测 |
| [Tela-H3-Image接入](Tela-H3-Image接入-2026-12-09.md) | Tela 文生图接入与性能 |
| [Tela-H3视频接入](Tela-H3视频接入-2026-12-09.md) | Tela 视频、Raylight、GPU 调度表、对比界面、Kandinsky 接入与修复 |
| [H3视频提示词指南](H3视频提示词指南-2026-12-09.md) | H3 多模态提示词结构、台词、镜头时间戳 |
| [H3多卡方案调研](H3多卡方案调研-2026-12-09.md) | 双 3090 多卡方案对比（Tela/Raylight/MultiStream 等） |
| [双3090视频模型调研](双3090视频模型调研-2026-12-10.md) | 2026-12 其他可选视频模型与接入成本 |
| [Raylight台词不清调研](Raylight台词不清调研-2026-12-10.md) | Raylight 音频问题原因、`<S>`/步数/VAE 排查 |

## TTS

| 文档 | 内容 |
|---|---|
| [TTS多模型API调用说明](TTS多模型API调用说明.md) | **客户端 API**：唯一地址、鉴权、模型、合成/克隆/设计、错误码、示例 |
| [TTS网关运维与已知问题](TTS网关运维与已知问题-2026-12-13.md) | **内部**：启动、端口、配置、队列与已知问题（客户端跳过） |
| [ImageHub-TTS量化实测](ImageHub-TTS量化实测-2026-12-01.md) | qwentts.cpp Q4/Q8 显存、并发、RTF |
| [TTS拼音能力实测](TTS拼音能力实测-2026-12-08.md) | 各模型拼音输入支持 |
| [GPT-SoVITS-V5接入与字典测试](GPT-SoVITS-V5接入与字典测试-2026-12-08.md) | GPT-SoVITS 接入与字典 |
| [VoxCPM2接入与实测](VoxCPM2接入与实测-2026-12-08.md) | VoxCPM2 接入与实测 |
| [VoxCPM2-LoRA试接说明](VoxCPM2-LoRA试接说明-2026-12-09.md) | VoxCPM2 LoRA 试接与联调结果 |
| [Qwen3-TTS-LoRA接入与实测](Qwen3-TTS-LoRA接入与实测-2026-12-09.md) | Qwen3-TTS LoRA 接入 |
| [TTS模型LoRA支持调研](TTS模型LoRA支持调研-2026-12-09.md) | 哪些 TTS 模型支持 LoRA |

## ASR

| 文档 | 内容 |
|---|---|
| [ASR接入与实测](ASR接入与实测-2026-12-09.md) | ASR 网关接入、worker、实测 |
| [ASR模型调研](ASR模型调研-2026-12-09.md) | ASR 模型选型与显存 |

## 数据、存储与接口

| 文档 | 内容 |
|---|---|
| [逐接口回源矩阵](接口回源矩阵-2026-12-16.md) | **0.39.65/0.39.66 历史基线快照（Approved；矩阵在 Task 10 与 Task 11 final fix 后更新至 248 行、BFF 205）**：248 行结构化 JSONL、AST 路由对账、真实 middleware fallback、owner/P2A/expected-origin。其中旧 `domain_targets`/`DOMAIN_URL` 与 OCR/PA 直连描述仅属该基线；生产 0.39.87 已部署 50/70/71（2026-12-17 21:30；含 0.39.86 任务 10、Task 9b、Task 11 final fix、VID 禁用行修复与 `f3b079c` 域禁用校验；代码 HEAD `f3b079c`）；任务 10 业务路由已上线（受管域按模型级候选/中心放置）；OCR/PADDLEOCR 外部未接入（新命名空间按设计返回 503，不宣称 OCR/PA 多机上线），不表示现状权限合理或完整 P0b 通过 |
| [API入库与临时文件](API入库与临时文件-2026-12-10.md) | API 入库开关、临时文件清理、ASR 保留策略、库批量操作 |

## 根目录

| 文件 | 内容 |
|---|---|
| `README.md` | 部署步骤、权重下载、API、调度、常见问题 |
| `NOTICE` | 版本变更记录（最新在上） |
| `CLAUDE.md` | 项目结构与修改注意事项 |

> 说明：`docs/superpowers/plans|specs/` 为内部实施计划/设计稿，不进入本索引。

## 快速定位

```text
要调 API            → ImageHub调用说明.md
要改调度/端口       → 调度模型总览 + 多域调度规则 + TTS调度逻辑说明 + 2026-12-10 记录
要改视频/加引擎     → Tela-H3视频接入.md + H3多卡方案调研 + 双3090视频模型调研
要查音频不清        → Raylight台词不清调研.md
要查入库/清理       → API入库与临时文件.md
要查位置/owner/多机 → GPU卡池业务位置与权限矩阵-2026-12-15.md
要加 LLM 域          → LLM域接入实施与部署-2026-12-26.md + LLM域接入方案研究-2026-12-26.md + LLM域接入调研附录-2026-12-26.md
要拆 app.py/大文件   → 大文件拆分难度分析-2026-12-26.md
```
