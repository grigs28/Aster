# Aster 多服务器模型级放置设计

日期：2026-12-17
状态：**用户已确认，实施中；生产 0.39.93 已部署 50/71/70（2026-12-18 00:30–01:15，代码 HEAD `1cc9069`；含 0.39.83–0.39.93 已上线内容：多服务器模型级放置、ASR 按卡分组、0.39.88 释放核验、0.39.89/0.39.90 IMG/VID 多实例并行与干完退租、0.39.91–0.39.93 容器/直连健康身份修复、70/71 `backend=direct` 切换与主要真实节点验收通过；逐版部署记录见 §15–§24，此前 0.39.87 三侧终审 Approved 无 Critical/Important）；OCR/PADDLEOCR 外部未接入（新命名空间按设计返回 503，不宣称 OCR/PA 多机上线）**。0.39.82 独立不可变租约组规则继续保留。**0.40.17 域级租约已实现并部署 50/71/70（2026-12-19，代码 HEAD `3410a16`，版本 `APP_VERSION=0.40.17`/`APP_BUILD=2026-12-19`；现行口径见 §25 与 NOTICE）。**
> **0.40.17 现行口径（2026-12-19）**：中心只把卡租给域；租约身份 `(server_id, domain, group_id)`，`group_id = make_group_id(domain, sorted(gpus))` 不含模型；租约形状改为域级 canonical 卡形状（`gpus`/`cards=workers=capacity=len(gpus)`/`workers_map={g:1}`/`mem_budget_mb=0`），请求 placement 仍保留请求 `model` 与模型级 profile。详见 §25 与 [域级租约规则](../../域级租约规则-2026-12-19.md)。**已随 0.40.17 部署 50/71/70（2026-12-19，代码 HEAD `3410a16`，版本 `APP_VERSION=0.40.17`/`APP_BUILD=2026-12-19`；部署与验收事实见 NOTICE；当前生产 0.40.24（2026-12-19，代码 HEAD `9e91110`；0.40.24 官方清单含 PA 5562 + 0.40.23 GB 级大文件流式与 Agent 0.7.4 + 0.40.17 域级租约基础 + 0.40.18/0.40.19 UI + 0.40.20 不再启动预加载 + 0.40.21 四域统一 GPU 组空闲 15 秒退租 + 0.40.22 71 GPU0 MinerU 优先级让路，详见 NOTICE））。** 本文 §1–§12 中“`group_id` 按域、模型、成员卡生成”“租约绑定模型级 workers/mem/形状”等表述属于 0.39.83–0.40.16 历史口径，已被 §25 取代（不再作为现行条款）；§13–§24 为历史实施/部署记录，保留不变。

权威来源：用户最新决定 + `docs/GPU卡池多机调度方案-2026-12-14.md`；旧静态路由条款（`domain_targets`、固定节点、受管域 `DOMAIN_URL` 回退、中心无模型知识、OCR/PA 直连排除）被本设计取代。
配套外部契约：[OCR/PADDLEOCR 中心多机接入改造要求](../../OCR-PADDLEOCR中心多机接入改造要求-2026-12-17.md)；机器路由契约：[ocr-paddleocr-routes.json](../../contracts/ocr-paddleocr-routes.json)

## 1. 目标

实现真正的多服务器调度，而非静态转发：

1. 请求按 `(domain,model)` 找齐所有服务器候选，再按有效不可变域级租约组、容量、队列和数据位置选择 `(server_id,domain,model)`。**0.40.17 起**租约身份为 `(server_id,domain,group_id)` 且 `group_id` 不含模型；placement 仍记录请求模型与模型级 profile（见 §25）。
2. 同一域在两台或多台服务器有有效配置时，必须自动参与分流；禁止写死 70/71 或固定比例。
3. 删除 `domain_targets` 现行机制。被管理域不得通过全局 `DOMAIN_URL` 静默退回固定单机。
4. 无可用候选时请求在中心有界等待；获得整组资源后中心预分配租约再转发，节点 adopt，禁止二次 acquire。
5. IMG/VID/TTS/ASR/OCR/PADDLEOCR 使用同一套候选、放置、等待和防重复执行规则；OCR/PA 的外部网关、控制器与 Agent 改造由外部实施方按配套文档完成。
6. 保留 0.39.82 不可变租约组：单卡独立组，多卡同机整组；不跨机、不扩容、不缩容、不多卡部分退租。

## 2. 非目标与边界

- 中心不执行模型、不接管域内 `queue_sched`，不决定节点内部如何切换已放置模型。
- 不引入 Kubernetes/Ray/Redis 等新基础设施；优先复用 openGauss 与现有 Agent。
- 不抢占、不杀在途；结果不确定的请求不在另一台重放。
- 本轮只修改 Aster 中心、Aster 节点 BFF、测试与文档，不修改外部 MinerU/PADDLEOCR/Agent 代码。
- 中心支持 OCR/PA 接口和 adopt 协议，不等于外部引擎已完成接入；生产启用须以真实验收为准。
- 多机能力按域验收和启用；某域真实租约、数据亲和或权限未通过时，不得伪装成该域已多机运行。

## 3. 方案选择

### 采用：统一放置器替代静态转发

新增候选解析、动态打分、中心放置等待、预分配和 adopt 协议。`_forward_target` 可替换为放置器接口，无需保留其返回形状。

### 不采用

- **保留 domain_targets 作为偏好**：仍会把旧配置变成隐性单目标/优先级，违背用户删除决定。
- **仅遍历服务器后随机/轮询**：会选中未启用模型、无数据或无实际容量的节点，且不能激活冷节点容量。
- **中心租约等待与节点 acquire 双轨**：会产生双管理方、重复等待和重复组，禁止。
- **OCR/PA 根路径原样挂载**：与 Aster `/`、`/api/version`、`/api/queue` 等冲突，采用命名空间。

## 4. 统一有效配置与租约组形状

### 4.1 模型启用统一

中心唯一事实源为 `servers[].domains[domain].models[model]`。候选生成必须同时检查：

- `server.enabled=true`、`server.drain=false`；
- 域 `enabled=true`；
- 模型行 `enabled=true`；
- 模型存在有效 worker/GPU 配置；
- 服务器在线、Agent/token 可用，目标业务服务已声明可用。

模型启用需要统一为模型行 `enabled`，兼容旧存储：

- IMG 旧 `domain.model_enabled` 继续读取，写标准 models 时同步生成模型行 enabled；未配置模型不得自动启用。
- OCR/PADDLEOCR 使用现有模型行 enabled，缺省 false。
- TTS/ASR 旧行没有 enabled 时，仅用于迁移显示：有正 worker 的旧配置视为 true、无 worker 为 false；新保存必须显式布尔。
- 域 enabled、模型 enabled、worker=0 分离；配 GPU 不自动启用。
- `managed` 不再作为额外路由开关；是否进入候选由上述有效配置决定。

### 4.2 不可变组生成

通用字段：`gpus`、`workers_map`、`workers`、`cards`、`concurrency`。中心只解析通用资源形状，不写模型专用分支。**0.40.17 起**这些模型级字段保留在请求 placement 的模型 profile 中；租约本身使用域级 canonical 卡形状（`gpus`/`cards=workers=capacity=len(gpus)`/`workers_map={g:1}`/`mem_budget_mb=0`），不再绑定模型级 workers/mem，详见 §25。

- `cards=1`：每张正 worker GPU 可形成独立单卡组。
- `cards=N>1`：从该模型在该服务器可用配置卡中选择同一台机器的 N 张卡形成一个组；缺 N 张就不能授予半组。
- 不固定静态分组顺序。组由成员卡集合标识，使任意满足 N 的同机空闲组合都可被使用。
- **0.40.17 现行**：`group_id` 由中心按域和成员卡集稳定生成：`make_group_id(domain, sorted(gpus))`，**不含模型**；同域同卡集不同模型共享同一 `group_id`。格式沿用 1～64 位规则；同组同形状（域级 canonical 形状）幂等，形状变化原子 400。历史（0.39.83–0.40.16）：`group_id` 曾按域、模型、成员卡生成且租约形状绑定模型。
- **0.40.17 现行**：租约资源记录保存域级 canonical 形状（`gpus`/`cards`/`workers`/`capacity`/`workers_map`/`mem_budget_mb=0`）与 `(server_id,domain,group_id)`，续期/释放/TTL 都按整组；模型级 workers/mem/cards/并发配额保存在请求 placement 的模型 profile 中，供节点按请求模型推导。历史口径中“租约资源记录含模型级 workers 总量/mem/并发配额”不再属于租约形状。
- 配置中的卡数、worker=0、reserved 与实际 Agent GPU 清单严格分离。

### 4.3 有效容量

- 单卡组有效容量是该卡 worker 配额；多卡组按该组可用实例/worker 配额，不把双卡简单算成两倍。
- 同域同模型可在同一服务器存在多个独立组；通用规则为组不得因请求结束而自动 release。**例外（I7 裁定）**：ASR 单卡非驻留组按 [ASR 多卡按组运行与租约容量规则](../../ASR多卡按组运行与租约容量规则-2026-12-17.md) 执行“组内 `users==0` 即停止放置 → 停止本组卡 worker → 卸载/显存核验 → 整组释放（用户明确‘干完退租’）”；TTS 非驻留组同模式。该规则文档为 ASR 验收依据，本条通用句对 ASR 单卡非驻留组不适用。
- **历史（0.40.11 及之前）**：同组已持卡但容量已满时，可继续寻找其它组；A 热组不能压过 B 的空闲容量。**0.40.12 起**中心不再用 `remaining_capacity<=0` 过滤/截留请求，`remaining_capacity` 仅作观测与能力检查；请求按固定组顺序与当前模型 `effective_workers` 循环下发，并发由节点自身队列执行（见 §5 现行口径）。

## 5. 候选过滤与动态打分

> **现行口径（0.40.12 起，0.40.17 补充游标）**：中心只保留基础健康/资格过滤（服务器/域/模型 enabled、非 drain、Agent/token、模型心跳新鲜与能力、形状/GPU、输入资产位置、跨域卡占用）；**不再用 `remaining_capacity<=0` 过滤/截留请求，`remaining_capacity` 仅作观测、能力检查与按当前模型 `effective_workers` 的循环步长**。候选按稳定固定顺序（`server_id → gpus → group_id`）排序，每组连续分配当前模型 `effective_workers` 个后切下一组循环，节点自身队列负责排队与并发；无可用租约/候选时保持等待。**0.40.17 起** active 域租约按 `(server, domain, gpus/group_id)` 匹配并跨模型复用；cycle 游标按 `(domain, scope)` 共享位置，按模型 `used_map` 计数与当前模型 `effective_workers` 步长。下文旧容量过滤/动态排序/P2C 条款仅为 0.40.11 及之前历史记录。

候选依次满足：

1. 服务器、域、模型启用，未 drain；
2. 请求模型在目标节点有效配置且节点声明可用；
3. Agent 在线、令牌可用、目标端口契约已就绪；
4. 已有可复用的 active 域租约/同形状租约组，或当前能满足整组空闲卡（0.40.12 起不再用 `remaining_capacity<=0` 过滤/截留，`remaining_capacity` 仅作观测与能力检查；**0.40.17 起** active 域租约按 `(server, domain, gpus/group_id)` 匹配并可跨模型复用；无 active 域租约且无空闲卡时按原语义等待，见 §25）；
5. 输入资产位置允许，例如已有 `voice_id` 只能去持有该音色的节点；
6. 请求所需结果/任务读取必须定位原节点，不参与普通负载打分。

**历史排序因子（0.40.11 及之前；0.40.12 起已被固定组顺序循环投放取代，不再作为现行准入/排序规则）**：

1. 预计等待压力 `(active+queue)/有效 worker 配额`，低者优先；
2. 可满足形状的剩余有效容量，高者优先；
3. 最老等待与公平保护；
4. 热租约只在容量/等待相近时作平局加分。

**历史（0.40.11 及之前）**：候选不超过 3 个时全量比较，更多时使用 Power of Two Choices。禁止按服务器 ID、IP 或固定 50:50/2:1 配额分支；2:1 只能是受控等同容量测试的自然结果。

心跳缺失、过期或字段非法时不得伪造 0。用于控制的字段须明确升级为控制输入；缺失的容量/队列信息不得让节点获得不公平优先，具体采用保守不可选或显式降权并在文档/测试中固定。

## 6. 中心放置、等待与状态机

### 6.1 独立放置等待队列

- HTTP 放置等待对象不得混入 `_cluster_waiters`；后者只处理租约组授予。
- 新队列有界，沿用 `queue_limit/queue_timeout`；超限 429、超时 504、存储故障 503。
- 按域公平、FCFS+回填；客户端断开/取消必须清理。
- 不持久化任务；中心重启不恢复等待请求。
- 请求体按第 7 节完整暂收后才占等待位，避免慢上传长期占票。

### 6.2 状态互斥

```text
CENTER_PLACEMENT_WAITING → CENTER_DISPATCHING → DOMAIN_OWNED
```

- **0.40.17 起**中心选择请求 `(server_id,domain,model)` 与域级租约 `(server_id,domain,group_id)` 的初始卡组，create/reuse 域级 canonical 不可变组；租约不绑定模型，placement 保留请求 `model` 与模型级 profile（历史 0.39.83–0.40.16：选择 `(server_id,domain,model,group_id)` 且租约形状绑定模型）。
- 转发携带随机、不可猜测的 `placement_id`；客户端伪造同名头一律剥离。
- 节点通过自身令牌向中心 adopt 兑换租约，完成入域队列/活动登记后才确认接单；**0.40.17 起**不同模型的 placement 可 adopt 同一 active 域租约（同一 `lease_id/epoch`），节点按请求模型在该域内切换（见 §25）。
- 只有尚未向节点发送时可直接换候选；节点明确未接单且未执行的拒绝，可选择立即换候选或重新中心等待，旧尝试必须结束。
- 同一 `(owner, request_id, attempt_id)` 一旦使用即永久不可复用（包括未接单/撤销/拒绝等 ABORTED 终态）；任何重试都必须创建新 placement 并使用新的 `attempt_id`，同 `request_id` 仅在旧尝试均已结束为可重试终态时允许新 `attempt_id`。
- 已发送后的超时、断连、结果不明不得重放；DOMAIN_OWNED 后不得重新放置。
- 每个请求/尝试有稳定 `request_id` 与独立 `attempt_id`，节点 adopt 幂等，不得产生重复任务或第二个资源等待。

### 6.3 预分配组清理

- 复用已有组时，单个请求失败绝不释放组。
- 新组在尚未 adopt、未发送、明确未接单时，可作为失败的放置预留撤销；必须证明没有其它 adopt/任务。
- 一旦 adopt 或执行状态不明，组交由域生命周期管理，不按请求释放。
- 正常释放仍须停止该组新放置、active/queue=0、卸载与显存核验后整组 release。
- TTL 到期实际只转 unknown，卡继续占用；同域未确认租约时新 acquire/adopt 新组 fail-closed。
- 中心放置的自动撤销/回收仅适用于 active 租约；unknown 只能经节点或管理员显式确认释放，重启后不得凭进程内 sent/adopted 标志自动释放或误回填。

## 7. 请求/响应流式与身份

- 替换中心选目标前 `await request.body()` 全量读取：先预鉴权，再按 `request.stream()` 分块接收。
- 小请求驻内存，大请求使用有上限的 `SpooledTemporaryFile`/专用临时目录；按实际字节计数，Content-Length 仅作预检。
- 初始默认沿用方案：1 MiB 单请求内存阈值、64 MiB 请求硬上限、全局/域磁盘配额、目录 0700、文件 0600、finally 清理；生产以全链路最小限制为准。
- 磁盘故障 fail-closed 503，不回退无界内存；配额满 429。
- 本地 `call_next` 必须使用可重放 ASGI receive，或仅对确定需要远程放置的路径启用 spool。
- 网页身份 60 秒签名和一次性 nonce 必须在等待结束、实际发送前生成；允许的每次事前重试重新签名。
- 响应按流式转发实现，ZIP/大文件不得因中心新增 `r.read()` 被完整缓冲；当前 Agent 完整缓冲的边界由外部 Agent 改造解决，未改造前不得宣称全链路有界。

## 8. 数据、结果与权限

采用共享轻量元数据 + 节点文件回源：

- openGauss 记录通用 `object_id/kind/domain/server_id/owner/created_at/status/path`；文件仍留执行节点。
- 业务记录能与定位同事务写入时必须同事务；内存 job 必须先持久化定位再返回成功。
- 列表查共享元数据并统一 owner 过滤、排序、分页；下载/删除按 server_id 回源原节点并再次鉴权。
- 客户端传入 server_id 不作为信任依据；同名冲突 fail-closed。
- 旧无 owner 数据默认仅管理员可见，不能因多机聚合变成全用户共享；后续如需回填另行迁移。
- IMG/VID 覆盖任务、历史、图片、缩略图、视频与批量操作。
- TTS 覆盖同步/异步 job、WAV、批次、历史和音色；已有 voice_id 是候选硬约束。
- ASR 覆盖历史、批量删除/清空和 owner 过滤；同步转写响应无需 job 映射。
- OCR 覆盖 task 列表/轮询、ZIP、assets、output；PADDLEOCR 同步响应若含本地文件 URL 同样注册定位。

跨节点权限验收使用两个普通用户和一个管理员，验证错节点 404、越权不可读/不可删、列表不串用户。

## 9. OCR/PADDLEOCR 中心入口

新增命名空间，中心剥前缀后回源：

- `https://192.168.0.50:8443/ocr/mineru/...` → 目标节点 MinerU 网关 5555；
- `https://192.168.0.50:8443/paddleocr/...` → 目标节点 PADDLEOCR 网关 5562。

示例：

- `/ocr/mineru/file_parse`、`/ocr/mineru/api/upload_with_progress`、`/ocr/mineru/api/queue/start`；
- `/ocr/mineru/api/tasks`、`/ocr/mineru/api/task/{id}`、`/ocr/mineru/api/download_zip`、`/ocr/mineru/output/...`；
- `/paddleocr/layout-parsing` → VL，`/paddleocr/ocr` → v6。

中心 `/` 与 `/api/version` 永远保留 Aster 语义；MinerU 对应 UI/版本只在命名空间内。保留原始百分号编码、query 和流式 body，不重复解码中文/空格路径。

Aster 实现命名空间路由、候选、placement/adopt、对象索引和权限。外部实施方负责真实 GPU 绑定、adopt 调用、结果注册、Agent 端口/流式改造及旧直连退出，详见 `docs/OCR-PADDLEOCR中心多机接入改造要求-2026-12-17.md`。

## 10. 迁移与回滚

- 删除默认配置、路由、测试和现行文档对 `domain_targets` 的依赖；旧 settings 中残留字段不再读取，不自动变成偏好。
- 被管理域不再使用 DOMAIN_URL 单机兜底；非中心管理的本地路由保持原行为。
- 现有 default 组仅用于旧调用兼容和迁移，不与 P2C 同域双轨管理。每个域切换时停止旧本地 acquire，再启用中心放置。
- 先完成模型配置迁移和只读候选预览，再逐域完成 P1/P2A/P2B/P2C 验收与生产切换。
- 回滚按域恢复旧版本和旧入口；禁止在新旧两版同时接收同一域请求。生产部署始终使用维护窗口。

## 11. 验收

1. 同域两节点均自动成为候选，无需任何 domain_targets；不同 server ID/GPU 数量/workers_map/cards 可异构。
2. 持续请求可激活冷节点；容量、队列变化会改变选择，热卡不形成永久粘滞。
3. 单卡逐组退、多卡同机整组退；无半组、无跨机、无自动扩缩容。
4. 无候选中心等待、超时 504、配额 429；释放后唤醒，客户端取消无泄漏。
5. adopt 幂等、shape mismatch 拒绝、无二次 acquire；已发送失败不重复执行。
6. 两节点任务/历史/文件/音色查询稳定，权限隔离通过；OCR 任务和产物回原节点。
7. 大请求/响应、超时、取消、磁盘故障和配额均有界；不隐瞒 Agent 尚未流式化的边界。
8. 完整 pytest、独立代码/安全/文档审查、push、维护窗口部署和真实双节点验收全部通过后，才可宣称对应域多机上线。

## 12. Builder 审查后的确定裁定

### 12.1 全局对象 ID 与 URL

- 上游 task/file/asset ID 只在 `(server_id,domain,kind,local_id)` 内唯一，不要求不同节点本地 ID 不冲突。
- 中心注册时生成全局 `obj_<uuid>`；对象表以全局 ID 为主键，并保存上述本地唯一四元组。
- 注册响应返回全局 ID 和对应中心命名空间 URL。外部网关在向上游响应客户端之前完成注册并替换为全局 ID/中心 URL；若响应已开始流式发送仍未注册，则该响应不得宣称支持中心回源。
- 新客户端一律使用全局对象路径，例如 `/api/objects/{obj_id}/content` 或命名空间任务路径中的全局 ID。中心转发时把全局 ID 映射回原节点 local_id/path。
- 旧只带本地 ID/文件名的路径仅在 owner 可见范围内唯一匹配时兼容；重复即 fail-closed。全局 ID 不参与打分，不泄露节点选择凭据。

### 12.2 机器可读路由契约

- 新增版本化 `docs/contracts/ocr-paddleocr-routes.json`，字段至少含 `version/method/path/domain/model/kind/target_port/auth/object_kind`。
- kind 为 `work|read|aggregate|static|health|delete`；工作路径必须明确 OCR=mineru、PA=vl/v6，禁止靠含糊前缀猜模型。
- 该 JSON 是外部交付和测试契约；Aster app 中的实际映射必须与它由测试逐条对齐，不要求生产动态下载外部注册表。

### 12.3 多请求输入亲和

- 上传本身产生带 home server 的全局 file/upload 对象；后续 queue/start、编辑、识别必须使用返回的全局对象 ID。
- 通用定位字段支持 `object_id/upload_id/file_id/voice_id`；命中已有对象时，节点位置是硬约束，无卡则等待，不去其它节点报不存在。
- 上游只认本地 ID 时，由外部网关使用中心注册响应完成全局↔本地映射。无法提供稳定 ID 的多步上游流程不得开启多机。
- 上传/输入对象按既有保留期清理；执行结果不明不触发换机或删除原对象。

### 12.4 模型级控制心跳

在现有节点心跳增加可选 `models` 数组，元素为：

```json
{
  "model": "vl", "group_id": "...",
  "active": 0, "queue": 0, "oldest_wait_s": 0.0,
  "workers": 1, "available": true,
  "loaded": false, "actual_gpus": [0],
  "placement_adopt": 1, "center_placement": 1
}
```

- 原域级字段保持兼容；候选打分只使用新鲜、字段完整的模型/组数据。
- **0.40.17 起**：心跳仍按模型输出，但同一 GPU 组的不同模型共享同一域级 `group_id`（`make_group_id(domain, sorted(gpus))`）；中心候选仍按请求模型能力/资格过滤，active 域租约的匹配/复用按 `(server, domain, gpus/group_id)` 跨模型进行（见 §25）。
- 心跳目标节拍 5 秒，超过 15 秒或未来超过 5 秒视为失效；非法/缺失控制字段时对应模型/组不可选，不伪造 0。
- 冷节点也必须上报 available=true、active/queue=0 和能力标志，才能获得首次放置；未接入模型心跳的域不得开启多机。
- OCR/PA 可由外部控制器经节点令牌产生该字段；Aster IMG/VID/TTS/ASR 由节点 BFF 产生。

### 12.5 adopt 与拒绝信号

- adopt 输入不包含 epoch；中心按 placement 找到当前租约并校验形状，响应返回当前 lease_id/epoch。过期/已撤销 placement 返回 410；renew/release 才使用 epoch 409。**0.40.17 起**：adopt 请求携带 placement 身份、请求 `model` 及 placement 模型 profile 的 `gpus/workers/mem_budget_mb`（不携带 `lease_shape`、不含 epoch）；中心依据 placement 记录的 `lease_shape` 校验域级 canonical 租约形状（`gpus/domain/group_id/cards=workers=capacity=len(gpus)`/`workers_map={g:1}`/`mem_budget_mb=0`）并返回 placement 模型形状及 `lease_shape`，不再要求租约 `workers/mem` 等于请求模型 profile；保留 `placement.model` 校验。
- 中心在转发请求时除 `X-Aster-Placement-Id / Request-Id / Attempt-Id` 外，必须从已选 placement 记录注入完整受信形状头：`X-Aster-Model`、`X-Aster-Group-Id`、`X-Aster-Gpus`（JSON 数组或逗号分隔非负整数）、`X-Aster-Workers`（正整数）、`X-Aster-Mem-Budget-Mb`（非负整数，缺省 0）。节点凭 placement_id 向中心 adopt，并使用这些受信头填写 adopt 请求体的 `gpus/workers/mem_budget_mb`（placement 模型 profile，不携带 `lease_shape`）；中心/节点的所有客户端入站同名 `X-Aster-*` 头一律剥离，只允许中心从 placement 记录生成，禁止客户端伪造。Task10 每条中心转发路径都必须注入这 5 个形状头并有逐条测试，否则节点无法在 adopt 前确定选中组形状。**0.40.17 起**：`X-Aster-Model`、`X-Aster-Workers`、`X-Aster-Mem-Budget-Mb` 等取本次请求模型 profile（节点上下文/对象授权/加载用），`X-Aster-Group-Id`/`X-Aster-Gpus` 为域级租约身份与卡集；adopt 请求携带 placement 身份、请求 `model` 及 placement 模型 profile 的 `gpus/workers/mem_budget_mb`（不携带 `lease_shape`）；中心依据 placement 记录的 `lease_shape` 校验域级 canonical 租约形状并返回 placement 模型形状及 `lease_shape`。
- placement 只在转发/adopt/首次对象注册期间有效，响应结束或 10 分钟宽限后过期。后续 report/read/delete 使用全局对象 ID，不长期保存放置凭据。
- 节点明确未接单且未执行时，响应必须为 429/400/503 之一，并包含 JSON `{"error":"not_admitted","executed":false,"placement_id":"..."}`。缺字段、响应不符或已开始执行都视为结果不明，禁止换机。adopt 已成功（或中心响应结果不明）后的失败不得再返回 `not_admitted`，节点须保留可释放本地组记录并返回普通错误，避免中心误判未接单重试或遗留租约。
- owner 归属最初请求 placement 的用户；同组其它请求不改变既有对象 owner。

### 12.6 上线能力与配置变更

- 中心只选择模型心跳中 `placement_adopt=1` 且 `center_placement=1` 的节点/组；旧节点缺少能力不会被选中。
- 节点收到 `X-Aster-Placement-Id` 后必须 adopt；不支持该能力的节点明确拒绝，禁止回退本地 default acquire。
- 禁用模型、移除 GPU、修改 cards/workers_map 只停止旧形状的新放置，不修改/释放 active/unknown 旧组。旧组按停止放置→在途归零→卸载核验→整组释放退出。
- 同域存在 unknown/draining/expired 时，该域新组与新放置均 fail-closed；vl/v6 虽为独立组，也遵守该保守规则。

### 12.7 OCR/PA 鉴权与旧数据（用户已确认）

- 网页使用 Aster SSO；脚本使用现有 Aster API Key（Authorization Bearer 或既有 apikey 兼容路径）；匿名请求一律 401。
- 切换后旧 5555/5562 无鉴权直连停用；旧无 owner 对象仅管理员可见。
- 对象注册由 placement 和节点令牌推导 owner/server，外部不得指定其它 owner/server。

## 13. Step 1 核验记录与已知项（2026-12-17）

- 独立核验确认 0.39.46 起既有问题：普通用户经 `/api/tts/gw` 可列/用他人 private 音色适配器（BFF 用网关服务 Key 转发，网关按 admin 判定）；本分支未扩大，生产现有适配器仅 fdspeech（public）；用户未指示本次修复，记为待办（报告 `verify-p2-report.md`）。
- 本分支 Task 5 曾引入的 Host 头路径判定绕过（`Host: x/api/status` + 匿名 `GET /api/history`）已由 Task 5b R5 修复，并有 10 条测试；P3 核验的路径编码差异不可利用（报告 `verify-p3-report.md`）。
- 既有文档与实现不一致（0.39.82 中心即不支持）：multipart 表单 apikey（`/v1/audio/transcriptions`、`/api/tts/voices/clone`、`/api/tts/clone`、`/api/tts/clone_job`）经中心原本就 401，而 `docs/ImageHub调用说明.md`、`index.html` 示例写成支持；本次不改实现，待后续修正文档或实现。
- 模型启用语义：标准行 `enabled` > `model_enabled` > 旧行含 gpus/workers 才启用，否则未配置不自动启用（`CLAUDE.md` 旧描述已过时）。
- 尚未部署：生产仍为 0.39.82；部署待 70 OCR 心跳恢复（对方正在 70 部署 PADDLEOCR/MinerU 并保持该两域启用，用户指示不改其配置）与维护窗口。部署将一并带上 70/71 的 `index.html` 更新到 0.39.81+ 版本，以及 70/71 的 `tts_multi/workers/qwen3_tts_proxy_worker.py` 带上 0.39.70 网关回调信任边界改动。
- 已知待办：Task 10 才切换业务路由并登记/注入受信头；节点纵深（无身份无 Key 只放行只读）未做；外部 MinerU/PADDLEOCR/Agent 未接入；openGauss 新表已在 50 只回滚探针验证，生产首次建表待部署后观察日志；每来源 IP 口径沿用 ASGI client 地址（nginx XFF 信任链已核实）；网关 `main()` `--host` 默认 0.0.0.0 留待任务 10。

## 14. Step 2 任务 8 记录（2026-12-17，HEAD `2608c52`，已推送未部署）

- 任务 8 实现 IMG/VID 节点 adopt（只 adopt 不二次 acquire、形状不符未执行拒绝）、组卡与真实服务用卡一致（queue_sched 同模型插队/不抢占保持）、结果按全局对象注册与 server 回源、模型心跳如实保留共享 BFF 单驻留限制。
- 首轮独立审查 Spec ❌ / Needs fixes（Critical 3：释放事件复用致中心 release 从不发出、孤儿条目不标 releasing、`/api/edit` ComfyUI 未绑定组；Important 6：视频 placement 凭据落盘、handoff 泄漏窗口、Tela 池槽容器误并用、重 adopt renewer/状态、superseded 捷径不可达、既有 `/api/history` 等未走共享元数据）。fix round 1–4（`d15a3af`、`df60034`、`f029357`、`11c82cb`、`2608c52`）后 Spec ✅ / Approved，无开放 Critical/Important。
- I6 由主会话裁定延后到任务 10（生产在任务 10 前无 cluster_objects 历史数据，现在切换会让现有历史变空），已写入任务 10 上下文。
- 测试：`dad0898` 完整 pytest 10 failed / 1425 passed / 570 subtests；HEAD `2608c52` 10 failed / 1433 passed / 570 subtests，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6）；宽聚焦 18 文件 720 passed / 555 subtests；矩阵校验 228 行通过（新增登记 6 条路由）。
- 延期 Minor：`ensure_comfy` restart 未递增停服代次；adopt 持释放锁做探测/中心 HTTP；bind 探测窗口外部崩溃短暂 resident（`release_ref` 兜底）；service owner pid 未核启动时间；历史接口与部分悬空对象索引等（详见实施计划文末）。
- 尚未部署：生产仍 0.39.82；Step 1（0.39.83）与 Step 2（0.39.84）均待维护窗口；闸门当前仅剩 `missing_heartbeat:srv-70:OCR`（70 MinerU 心跳未出现，对方部署中；保持 70 OCR/PADDLEOCR 启用）。

## 15. 0.39.84 生产部署记录（2026-12-17）

- 部署提交 `44edba4`（APP_VERSION 0.39.84，APP_BUILD 2026-12-17），包含整个 0.39.83（Step 1 任务 1–7 + 7b/5b 安全回补）与 0.39.84（任务 8 + 审查 fix round 1–4 + 推送后安全审查修复 `5da4d16`/`44edba4`）。0.39.83 未单独部署，随 0.39.84 直接上线；任务 9 代码（分支至 `f8bd93c`）未部署。
- 维护窗口（用户 14:47 确认“现在部署 0.39.84”）：14:47 `deploy_idle_gate.py engage --no-ocr-block`（drain `srv-d314847b`、`srv-70`；不阻断 OCR 直连端口，避免影响对方在 70 的 OCR/PA 测试），verify 连续 3 次空闲。14:47–14:50 按 50→71→70 落位：50 `/opt/Aster` 6 个文件，71/70 `/opt/vLLM/imagehub` 8 个文件；逐机 sha256sum 与 `44edba4` 清单一致；备份后缀 `.bak-20261217-0.39.82-before-44edba4`；重启 imagehub-center / imagehub + tts-multi，本机版本 0.39.84。一并带上 70/71 的 `index.html`（原 0.39.80 版本）与 `qwen3_tts_proxy_worker.py`（原 12-13 版本，缺 0.39.70 网关回调信任边界改动）两处既有漂移。
- 部署后只读核验：公开 `/api/version`=0.39.84、`/api/models`=200 且 7 个模型 enabled=true、ready=true；三机文件哈希复核一致；50 日志无 Traceback（70/71 各一条既有 `_node_bind_check` 的 `ss` 命令不存在警告，非本次引入）；70/71 OCR 5555 与 PADDLEOCR 5562 `/health`=200；71 config last_error 空 revision=11，70 last_error 空 revision=21。
- 部署后 verify：因对方在 70 跑 OCR 测试（queue=2）报 `heartbeat_busy:srv-70:OCR`、随后 IMG 也忙，未自动 release；14:55:52 另一个操作方从 50 本机 PATCH `/api/servers/srv-d314847b` 与 `srv-70` 清除 drain（业务恢复）；主会话停止等待脚本、复核三机哈希一致，并执行 `deploy_idle_gate.py release` 关闭状态文件（幂等；drain 已 false，无 OCR iptables 规则）。
- 最终态（只读）：闸门 reasons 仅剩 `server_not_drained:srv-d314847b`、`server_not_drained:srv-70`（正常非窗口态），active_forwards=0、active_leases=0、waiting=0、unresolved=0；71 与 70 全部域（含 OCR/PADDLEOCR）心跳 1.6–3.0s 新鲜、active/queue=0。
- 未制造测试租约/测试业务数据；未改 70/71 的启用配置；未部署任务 9 代码。临时目录 `/tmp/aster-deploy-step1` 不入库，窗口状态目录 `/tmp/aster-win-03984.B03cLq` 已清理。
- 边界：0.39.84 业务路由仍是 0.39.82 的静态路由（`domain_targets`），任务 10 才切换；本次上线不代表 OCR/PA/Agent 已接入多机调度。

## 16. 0.39.85 生产部署记录（2026-12-17 15:02–15:04）

- 部署提交 `c97a000`（APP_VERSION 0.39.85，APP_BUILD 2026-12-17），包含任务 9（ASR 节点 adopt 与租约组生命周期、ASR 历史 owner/server 权限、ASR 模型级心跳、审查 fix round 1：server_id 持久化/空身份 fail-closed/释放重入/多卡整池组限制）与并入的“部署就绪阻断 4 防御性修复”（`_cluster_ensure` 形状 DDL 隔离、历史清理事务拆分、attempts 清理退避、release 清理限流）。
- 审查与测试：任务 9 首轮 Spec ❌（Important 3：I1 `server_id` 未生效、I2 释放重试 1h 后不重启/网关 idle 卸载不通知/让路不触发、I3 多卡配置 cards=1 单卡组被接受但网关整池加载跨组用卡）；fix round 1 复审 Spec ✅ / Approved，无 Critical/Important。HEAD `c97a000` 完整 pytest 10 failed / 1509 passed / 570 subtests，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6），无新增；矩阵 228 行通过。
- 部署文件集合 9 个：app.py、index.html、pgdb.py、placement.py、placement_runtime.py、cluster_objects.py、forward_spool.py（三机）；`tts_multi/gateway.py`、`tts_multi/workers/qwen3_tts_proxy_worker.py`（70/71）。`pgdb.py` 变更：`asr_results` 新列 `server_id` 与索引 `idx_asr_results_server_owner`（openGauss DDL 幂等 + SQLite 迁移同步 + `tools/migrate_sqlite_pg.py` 字段同步）。
- 维护窗口（状态目录 `/tmp/aster-win-03985.YWNVsI`，已清理）：engage `--no-ocr-block`（drain `srv-d314847b`、`srv-70`），部署前 verify 连续 3 次空闲；按 50→71→70 落位（逐机 sha256 与 `c97a000` 清单一致；备份后缀 `.bak-20261217-0.39.84-before-c97a000`；py_compile 与新模块导入检查通过；重启 imagehub-center / imagehub+tts-multi；本机版本均 0.39.85）；部署后 verify 连续 3 次空闲；release 恢复 drain=false 并删除状态文件。
- openGauss 迁移核验：部署前只回滚探针验证 `ADD COLUMN IF NOT EXISTS`（含重复）、`CREATE INDEX IF NOT EXISTS`（含重复）通过、临时 schema 零残留；部署前 `asr_results` 9 行无 `server_id` 列，部署后 `server_id` 列与索引存在、9 行旧行 `server_id` 为空（旧行按“仅管理员/本机管理员”旧行规则处理）。
- 部署后只读验收：公开 `/api/version`=0.39.85、`/api/models`=200 且 7 模型 enabled/ready=true；闸门 reasons 只剩正常 `server_not_drained:srv-d314847b`、`server_not_drained:srv-70`，active_forwards=0、active_leases=0、unresolved=0；71/70 全部域（含 OCR/PADDLEOCR）心跳 3.7–4.9s 新鲜、active/queue=0；70/71 日志仅有既有 `_node_bind_check` 的 `ss` 命令不存在警告，50 日志无 Traceback；节点配置 last_error 空（71 rev11、70 rev21）。
- 已知观察与待办：`srv-70` 的 5 个 ASR 模型心跳 `available=false`（因多卡配置 gpus[0,1] + 整池 fail-closed；任务 10 切换 ASR 路由前需把 ASR 模型改单卡配置或等外部网关支持按卡加载，否则 ASR 无候选）；业务路由仍是静态 `domain_targets`（任务 10 切换）；外部 OCR/PA/Agent 仍未接入中心多机调度（未宣称上线）。
- 未制造测试租约/测试业务数据；未改 70/71 启用配置。

## 17. 任务 10（0.39.86）实现与审查记录（2026-12-17，代码提交 `bec7767`；含于 0.39.87，已随 0.39.87 部署，见 §21）

- 范围：替换静态路由 + OCR/PADDLEOCR 中心命名空间 + 历史闭环 + 多模型 TTS 受管放置。提交链从 `36f9cae`（删除 `domain_targets` 与受管域 `DOMAIN_URL` 回退）到 `23078a4`（APP_VERSION 0.39.86）、`bec7767`，含 fix round 1–5、帽点 breaker（`ca527c0`）与收尾修复（`f3dc299`）。
- 关键行为：节点对无 placement 头的旧直连在域有活跃 placement 占用时拒绝（legacy 门控）；仅节点真正支持 adopt 的提交/工作接口走中心放置 + 8 个受信头注入（注入在过滤循环后、客户端 `x-aster-*` 剥离）；多模型 TTS 全部 distinct 模型按字典序真实受管放置（同节点硬约束、`X-Aster-Extra-Placements` 中心注入、节点逐 placement adopt、失败安全撤销/释放）；确定性 pre-admit 错误保留原状态/detail，不转 `not_admitted`、不换组，中心安全撤销并释放新建组、内部头剥离；无候选/无能力快速 503；OCR/PA 命名空间 `/ocr/mineru/*`→5555、`/paddleocr/*`→VL/v6 5562，仅 work 路由 adopt，read/health/static 不建租约；历史接口共享元数据 owner 闭环与旧数据回填；在途 placement 计入组剩余容量 `remaining=ew-max(active,inflight)`。
- 审查与测试：首轮 4 Critical（非 adopt 入口强放置挂起/租约泄漏、DOMAIN_OWNED 后 `not_admitted` 重放、ASR/OCR/PA 无候选挂 600s、TTS/视频数据亲和缺失）+ 7 Important；后续各轮 Critical/Important 均修复；最终第 8 次复审 Spec ✅ / Approved，无 Critical/Important。完整 pytest（`bec7767` 阶段）10 failed / 1621 passed / 580 subtests，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6），无新增；矩阵 244 行通过（当时；最终 248 行见 §20）。
- 最终延期 Minor：剩余回归测试缺口（多入口 extras/auto_release 真实停组、双 server 分裂、base/busy 全量 abort、节点 500/门禁 401、grant disabled/drain/expiry/epoch、local grant 等）；状态字符串硬编码；schema 缓存 key 未含 PG DSN/ALTER 异常仍缓存；`_tts_release_ctx_tokens` 清理顺序；grant 未校验具体模型 enabled；保留口径（probe lora 默认 voxcpm2、历史 max_pages/5000 截断、流式 models 混合元素、`_tts_caller` 双轨、单条 job 15s）。
- 部署前状态与上线前置（后已随 0.39.87 部署，见 §21）：当时生产 0.39.85，业务路由静态。任务 10 部署不得早于 Task 9b + 中心 ASR 配置（70 每卡 workers，如需 3 卡给 71 加 ASR 模型行，否则 ASR 无候选会快速 503）；OCR/PA 中心命名空间为新增接口，在外部 MinerU/PADDLEOCR/Agent 改造交付前返回明确 503，不宣称多机上线；需维护窗口按流程部署并验收（另见 `docs/ASR多卡按组运行与租约容量规则-2026-12-17.md`）。
- Task 9b（ASR 按卡分组运行）后已完成实现、审查并推送（见 §18）；规则文档已登记 INDEX（提交 `3d3c895`）。

## 18. Task 9b（0.39.87）实现与审查记录（2026-12-17，阶段代码 HEAD `3287009`；最终代码 HEAD `f3b079c` 含 Task 11 final fix、VID 禁用行修复与域禁用校验，已随 0.39.87 部署，见 §21）

- 范围：0.39.87（`APP_VERSION=0.39.87`、`APP_BUILD=2026-12-17`）为 Task 9b ASR 按卡分组运行，包含 0.39.86 全部内容；后于 2026-12-17 21:30 部署 50/71/70（见 §21）。
- 提交链（拣选后哈希）：`be2bcec` → `74f0732` → `03b82d9` → `d11870f` → `0925055` → `97f3fbf` → `50c3f47` → `7314d4c` → `3287009`（含 fix round1/2 与推送前安全收尾）。
- 关键行为：ASR 单卡组按 GPU 独立组（如 GPU0 组 `workers=4` 容量 4）；前 N 并发复用同组，第 N+1 个中心才租下一张卡；不同 ASR 模型不同 GPU 可并发（按 GPU 冲突准入）；组级心跳 active/queue/oldest/loaded/actual_gpus/available 准确；跨域（图像/TTS）按目标 GPU 冲突只停冲突 ASR 组；网关固定 `(model,gpu)` 端口块导致 qwen GPU1（5754/5755）、paraformer GPU1（5776）等端口变化，部署 `asr-multi` 需维护窗口同步；legacy 无 placement 行为保持；网关不可达且无占用证据时需正向 GPU 进程探针确认无 ASR 进程才让路，否则 fail-closed。
- 审查与裁定：首轮 Spec ❌：Critical C1（配置变更旧组释放永久失败）+ Important I1–I10；fix round1 后 C2（端口按配置顺序漂移重叠）+ I11（占用证据只凭账本，网关不可达而 legacy worker 仍占卡时放行）+ I12（`_KNOWN_GROUPS` 不清理致缩容后心跳永久不可用）；fix round2 复审 Spec ✅ / Quality Approved，无 Critical/Important。推送前自动安全审查 4 项已收尾修复（`3287009`）。主会话裁定：I7——ASR 保留 `users==0` 即 stopping→卸载核验→release（用户明确“干完退租”，规则文档为验收依据；任务 7 TTS 同模式；设计 §4.3 该句对 ASR 单卡非驻留组不适用）。
- 测试证据（`3287009` 阶段）：完整 pytest 10 failed / 1678 passed / 580 subtests，失败恰为既有基线；矩阵 244 行通过（当时；最终 248 行见 §20）。
- 延期 Minor：成功分支 mark_unloaded/rearm 异常仅 log；`/proc` 扫描依赖 `PF_KTHREAD` 识别内核线程、`/proc` 不可读会 fail-closed 阻塞让路（保守）；`_group_ports_for_scope` 同卡配置变化并发越界理论多停；GPU≥2 固定块可能越界返回 `[]`；`_KNOWN_GROUPS` LRU/256；`_asr_group_queue_idle` 前缀保守误判；`models()` GET 触发 reconcile 读副作用；`/proc` environ 路径缺独立单测；端口块变更部署说明。
- 部署状态：0.39.87 已部署 50/71/70（2026-12-17 21:30，见 §21；0.39.86 含于 0.39.87）；任务 10 路由已上线；中心 ASR 配置与 71 `asr-multi` 已就绪，ASR 3 卡候选就绪；OCR/PA 外部未接入，新命名空间返回 503，不宣称 OCR/PA 多机上线。

## 19. 0.39.86/0.39.87 维护窗口部署前置与回滚清单（部署前记录，后已按此执行，见 §21）

- 部署范围（部署前记录）：0.39.86（任务 10）与 0.39.87（Task 9b）随后于 2026-12-17 21:30 一次性部署（见 §21）；上线前置：中心 ASR 配置（70 每卡 workers；71 ASR 模型行已配置，5 模型 gpus[0] workers 2/8/8/8/3）；OCR/PA 新命名空间在外部 MinerU/PADDLEOCR/Agent 交付前返回明确 503，不宣称多机上线。
- 变更文件（`git diff --name-status c97a000..3c7e1ea` 运行文件）：`app.py`、`asr_multi/gateway.py`、`pgdb.py`、`placement.py`、`placement_runtime.py`、`tts_multi/gateway.py`、`tools/migrate_sqlite_pg.py`。逐文件→主机：中心 50 `/opt/Aster` 放 `app.py`、`index.html`、`pgdb.py`、`placement.py`、`placement_runtime.py`、`cluster_objects.py`、`forward_spool.py`；节点 70/71 `/opt/vLLM/imagehub` 放上述 7 个文件 + `tts_multi/gateway.py` + `tts_multi/workers/qwen3_tts_proxy_worker.py` + `asr_multi/gateway.py`（部署时 71 已启用 asr-multi）；`tools/migrate_sqlite_pg.py` 仅迁移/运维侧；50 不运行 asr-multi/tts-multi。逐机 `sha256sum` 与代码提交清单一致后重启。
- 重启服务：50 重启 `imagehub-center`；71 重启 `imagehub` + `tts-multi`；70 重启 `imagehub` + `tts-multi` + `asr-multi`。`asr-multi` 端口按 `(model,gpu)` 固定 `per_card_max` 块分配，部署前确认端口变化（qwen GPU1 5754/5755、paraformer GPU1 5776 等）并与 imagehub/tts 同窗口升级。
- 回滚备份：部署前按既有方式对 50/71/70 旧文件保存备份（命名建议 `*.bak-20261217-0.39.85-before-<部署提交短哈希>`），保留 0.39.85 `c97a000` 对应文件集合；回滚恢复备份并重启同组服务。
- 数据库迁移核验：`pgdb.py` 新增 `jobs.owner`、`tts_audio.owner/server_id` 列与 `idx_tts_audio_server_owner` 索引（`ALTER TABLE ... ADD COLUMN IF NOT EXISTS`），`app.py` 新增 `cluster_object_grants`、`cluster_legacy_grants` 表及索引（另有既有 `asr_results.server_id`、`cluster_objects`、`cluster_lease_shapes`、`cluster_placement_attempts`；含 SQLite 迁移与 `tools/migrate_sqlite_pg.py` 字段同步）。部署前在 openGauss 用只回滚探针验证新增列/表/索引/唯一冲突回滚 DDL 幂等、零残留；部署后核对列/表存在与旧行回填规则（旧无 owner 数据按仅管理员可见）。
- 维护窗口流程：`deploy_idle_gate.py engage --no-ocr-block`（drain 两节点）→ 连续 3 次空闲（active_forwards=0 active_leases=0 waiting=0）→ 按 50→71→70 部署并重启 → 只读验收（公开 `/api/version`、`/api/models`、三机哈希、心跳、健康、日志无 Traceback）→ `verify` 三次空闲 → `release` 恢复 drain 并清理状态文件。未制造测试租约/业务数据；未改 70/71 启用配置。

## 20. Task 11 终审与 final fix 记录（0.39.87 内容扩展，最终代码 HEAD `f3b079c`，已随 0.39.87 部署）

- 代码提交链（拣选后）：`3287009` → 文档 `91d3bd4`/`f810513`/`e0db31e` → final fix 提交 `a2b1bc6`、`35d0991`、`f536d5e`、`3df76e7`、`ee07c66`、`ed58e0a`、`d62fb6f`、`feaa6c4`、`5148f96`、`7eb7cfe`、`1a2c9aa`、`f39a246`、`70f19d2`、`551b769`、`33274e8`、`8037eca`、`4f1abf9`、`898ef7d`（+ 测试隔离 `8dca2fa`）→ 终核 R1 `5598790` → VID 禁用行修复 `3c7e1ea`（原 `7b1e5ad`）→ 域禁用校验修复 `f3b079c`。
- VID 禁用行修复（`3c7e1ea`，原 `7b1e5ad`）：修复 VID 域取消启用 h3ray（enabled=false）后保存仍提示需要双卡——前后端（`index.html` `srvDrawerValidate`、`app.py` `_clean_img_models`/`_clean_cluster_models`）现在只在模型行 `enabled!==false` 时校验 h3ray 正好 2 卡 / h3v 1~2 / k6 1~4 及受管 GPU 范围；明确禁用的行放宽数量/范围校验但仍规范化并保留 enabled=false；启用行与旧无 enabled 行严格校验不变。经 review-task10 独立审查 Approved（无 Critical/Important）。
- 域禁用校验修复（`f3b079c`）：前端 `srvDrawerValidate` 在非 OCR/PA 域 `enabled!==true` 时直接跳过模型表/卡数校验（域整体未勾选时即使旧 dirty 模型行也不会再被「必须正好选择 2 张 GPU / 无模型表」阻断），并补充 2 个前端行为测试。独立审查（review-vid-guard）进行中；主会话复核与测试通过（`tests/test_cluster_config_ocr_ui.py` 31 passed）。版本为 0.39.87，包含 0.39.86 全部内容；已随 0.39.87 部署 50/71/70（见 §21，部署提交 `f3b079c`）。
- 终审结果：**三侧终审均通过**——文档终审 Approved、节点侧终核 Approved、中心侧复核 Approved（无 Critical/Important）；VID 禁用行修复经 review-task10 独立审查 Approved（无 Critical/Important）；中心侧原剩 FC1 legacy grant 无续期已由 `5598790` 修复（新增 `/api/cluster/objects/register-legacy/renew|revoke`，节点在途 compare/design async 后台周期续期、终态 revoke、重启标记 interrupted；节点 `/api/cluster/lease/renew` 联动 placement/grant 续期；TTS 异步宽限与 6h 任务期一致）并复核通过。最终代码 HEAD `f3b079c`；文档提交 `eb15990`、`d34b0ae` 等；最终完整 pytest（`f3b079c`）10 failed / 1754 passed / 598 subtests（既有基线 10：library_perf 2、tts_bff 2、tts_history 6）、矩阵 248 行（BFF 205）、openGauss 只回滚探针通过。
- final fix 主要内容：FC1——`/api/compare` 与 `/v1/design/async` 结果注册共享对象（含 legacy 注册路径、中心签发短期 grant、队列满回滚），legacy grant 周期续期/终态清理（见上）。FN1——TTS 主组/额外组 `users==0` 即停止放置并整组释放（与 ASR I7 一致）；FN2——配置禁用/删行/移除 GPU/修改形状后旧 IMG/VID/TTS 组按停止放置→在途归零→卸载核验→整组释放退出，TTS 网关旧 scope 仍可按已记录端口卸载。FI2——非 TTS 已 adopt 长请求（edit/design/OCR/PA）placement 续期/占用保留与有界 grant 回落（不再 600s 强制过期丢结果）。FI1——ComfyUI-only flux2klein/nemotron 纳入 IMG 域受管模型与候选。FI3——节点白名单放行 `/api/edit/model`、`/api/edit/ready`；FI4——中心显式排除 local 候选/转发（防本机 Agent 回环）。FI5——TTS 批量下载流式落盘合并、明确 502/限制失败、临时目录与解压/条目/预算有界。FI6/FI7——跨域让路按目标 GPU 冲突收敛（只停/等冲突卡组或 legacy worker、不误停无关组、卸载返回值检查 fail-closed、arbiter 后复核）；legacy 本地 qwen worker 停止/核验覆盖。FI8——`tts_audio` 增加 `server_id`（pgdb ALTER + SQLite 迁移 + 回填/回退规则），共享 DB 下 TTS 历史列表/删除/批量/清空按节点/server_id 隔离。FI9——TTS batch clone `ref_audio` 目录按音色 owner/public 校验。FI10——接口矩阵更新（248 行，bff 205）与真实 placement/owner/server_id/fanout 实现一致。FI11——qwen TTS 心跳 `available` 严格校验 specs/workers/gpus 形状。其他——新表 `cluster_object_grants`、`cluster_legacy_grants`（openGauss/SQLite 兼容 DDL，只回滚探针已通过）；TTS 关键路径非归属进程探针、空 models fail-closed、arbiter 内组标记等安全收尾。
- 测试与迁移证据：主会话最终完整 pytest（`f3b079c`）10 failed / 1754 passed / 598 subtests，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6；比 `3c7e1ea` 多 2 个新前端行为测试）；`tests/test_cluster_config_ocr_ui.py` 31 passed；矩阵 248 行（BFF 205）通过；`py_compile` 通过；openGauss 只回滚探针（新表/新列/索引/幂等/唯一冲突回滚）全部通过零残留。
- 数据库迁移新增（部署核对）：`cluster_object_grants`、`cluster_legacy_grants` 表及索引、`tts_audio.server_id` 列与 `idx_tts_audio_server_owner`（另有既有的 `asr_results.server_id`、`cluster_objects`、`cluster_lease_shapes`、`cluster_placement_attempts`）。
- 终审延期 Minor：节点侧（`_img_group_release_svc` `release_reason`、TTS 网关 `_KNOWN_GROUPS` 仅内存重启丢旧 scope、`_tts_stop_local_workers_for_gpus` markers 与 legacy ASR 503 边缘、`_unload_asr` 空 models `{}`、TTS 直连 group token 与对象注册竞态、gpus 释放最终组 mark 在 arbiter 外、同 uid 空 argv fail-closed）；中心侧复核残留有界/延期 Minor：legacy grant `not_after` 默认 24h 可调、TTS FINISHED 记录仍受全局 4096 终态上限、续期网络失败日志刷 warning、schema 缓存 key 未含 DSN/ALTER 异常缓存、guard 同步 DB、`_node_gate` 未自剥 `X-Aster-*`。
- 部署状态：0.39.87 已部署 50/71/70（2026-12-17 21:30，见 §21）；OCR/PA 外部未接入（新命名空间返回 503，不宣称多机上线）。

## 21. 0.39.87 生产部署记录（2026-12-17 21:28–21:31）

- 部署提交/代码 HEAD `f3b079c`（`APP_VERSION=0.39.87`、`APP_BUILD=2026-12-17`；含 0.39.86 任务 10、Task 9b、Task 11 final fix、`3c7e1ea` VID 禁用行修复与 `f3b079c` 域禁用校验）。0.39.86 未单独部署，已随 0.39.87 上线；生产旧版本 0.39.85 被替换。
- 前置配置：用户在中心把 71 `managed` 勾选并保存（中心 rev14，21:25:35 节点 71 应用 epoch `ea794498d144` rev14）：71 ASR `managed=true`，5 模型 `enabled=true, gpus:[0]`、`workers_map {"0":2/8/8/8/3}`、`cards:1`、fallback paraformer-zh；71 TTS `managed=true`，12 模型 `gpus:[0]`、`tts_gpu_workers {"0":1}`、fallback moss-vg；71 IMG `managed=true`，6 模型（qwen `enabled=false`；zimage/h3/h3t `cards=1`；moss/edit 仍 `cards=2` 且仅 `gpus[0]`，已知不会成为 0.39.87 组候选，部署未改动，需用户另决定是否改 `cards=1`）；71 VID `enabled=false` 未改；OCR/PADDLEOCR `enabled=true` 有中心模型表。71 `asr-multi`：21:28 复制 70 的 `/etc/systemd/system/asr-multi.service` 到 71（含同套 EnvironmentFile/ASR_GATEWAY_KEY/TTS_GATEWAY_KEY），`daemon-reload` + `enable --now asr-multi`，active/enabled、监听 `127.0.0.1:5577`，21:30 随 0.39.87 重启；71 现运行 asr-multi，部署包含 `asr_multi/gateway.py`。
- 维护窗口：`deploy_idle_gate.py engage --no-ocr-block`（21:29 左右）→ verify 连续三次空闲 → 50→71→70 install/restart/verify → 部署后 verify 连续三次空闲 → release 恢复 drain 并删除状态文件（目录 `/tmp/aster-win-03987.6zmSfX`）。
- 部署文件与备份：50 `/opt/Aster` 落位 `app.py`、`index.html`、`pgdb.py`、`placement.py`、`placement_runtime.py`、`cluster_objects.py`（`forward_spool.py` 已一致跳过），py_compile/新模块导入通过，`/api/version=0.39.87`、`/api/models` 200。71 `/opt/vLLM/imagehub`：上述 7 + `tts_multi/gateway.py` 落位 + `tts_multi/workers/qwen3_tts_proxy_worker.py` 跳过 + `asr_multi/gateway.py` 落位，10 文件哈希一致，imagehub/tts-multi/asr-multi 全部 active、版本 0.39.87。70 同 71（10 文件哈希一致、三服务 active、版本 0.39.87）。备份后缀 `.bak-20261217-0.39.85-before-f3b079c`（50：6 个文件；71/70：8 个文件，含 `asr_multi/gateway.py` 与 `tts_multi/gateway.py`）。
- 日志与验收：tts-multi/asr-multi 无 Traceback；71/70 imagehub 仅既有 `ss` 不存在绑定自检警告 traceback；50 imagehub 启动有“旧 IMG 历史回填失败（保留旧数据，稍后重试）: 多个 IMG 节点且未指定 server_id，拒绝猜测旧历史归属”的既有多 IMG 保护警告（非致命）。部署后只读验收：三机 `/api/version=0.39.87`；心跳新鲜（约 3–5s）：70 ASR 5 模型 × GPU0/1 共 10 个单卡组全部 `available=true`（qwen 每卡 2、paraformer/sensevoice/whisper 每卡 8、granite 每卡 3），71 ASR 5 模型 GPU0 单卡组全部 `available=true`（workers 2/8/8/8/3），70+71 TTS 各 12 模型全部 `available=true`（ASR 3 卡候选就绪：71 GPU0 + 70 GPU0/1）。openGauss 只读核对：`cluster_lease_shapes`、`cluster_object_grants`、`cluster_objects`、`cluster_placement_attempts` 存在；列 `tts_audio.owner`、`tts_audio.server_id`、`jobs.owner`、`asr_results.server_id` 存在；索引 `idx_tts_audio_server_owner` 存在；`cluster_legacy_grants` 为懒创建（首次 IMG legacy grant 签发时 `_cluster_legacy_grant_ensure` 建表，当前未建，属设计行为）。
- 测试证据：主会话在 `f3b079c` 顺序跑完整 pytest 10 failed / 1754 passed / 598 subtests（失败恰为既有基线：library_perf 2、tts_bff 2、tts_history 6；比 `3c7e1ea` 的 1752 passed 多 2 个新前端测试）；`tests/test_cluster_config_ocr_ui.py` 31 passed；矩阵 248 行（BFF 205）。
- 边界：未动 23/34/GPU2/3/managed_gpus；未改 `agent.py`；OCR/PADDLEOCR 命名空间外部 MinerU/PADDLEOCR/Agent 尚未接入，新命名空间按设计返回 503，不宣称 OCR/PA 多机上线。

## 22. 0.39.88 现状与 IMG/VID/TTS 按组租卡口径（2026-12-17 用户确认，规划/实施中）

- 部署事实：截至 2026-12-17，仅 0.39.88 已部署 50/71/70（代码 HEAD `7338f2f`），内容为域组释放核验仅判定本域残留进程（`_asr_group_release_verified`/`_tts_gpu_release_verified`/`_img_group_gpus_clear` 按本域工具标记判定，`nvidia-smi`/argv 异常 fail-closed）；**本轮 IMG/VID/TTS 规则与 71 依赖补齐尚未实施/部署新代码**。
- 用户确认口径（IMG/VID/TTS 与 ASR 同一套按组语义，规则文档 `docs/IMG-VID-TTS按组租卡运行规则-2026-12-17.md`）：
  1. 所有 IMG/VID/TTS 模型按组租卡：同模型可在不同 GPU 上并行不同组；一个任务只租一个组；组内容量按 `workers_map`/`concurrency`；超容量时中心租下一组；干完退租（`users==0` 停止本组→卸载核验→整组 release）。
  2. 多卡模型 `cards>1` 必须整组租同一服务器上的多卡（qwen/moss/edit/h3ray `cards=2`）；缺卡无候选；71 单卡不候选。
  3. 71 不运行 ComfyUI：移除/禁用 ComfyUI-only `flux2klein`/`nemotron`（中心 71 IMG `model_enabled=false`；中心 IMG models 表本来也无它们），不补 ComfyUI 依赖。
  4. 71 先补齐非 ComfyUI 依赖后上线 IMG/VID：从 70 只读复制 `/opt/sd.cpp`、Docker 镜像 `tela:0.5.18*`/`raylight:2x3090`；71 已有 zimage/kandinsky6/tela-models 权重与 tools 脚本；同时将 71 `/opt/vLLM/asr/.venv` 的 `huggingface-hub` 0.32.0 升至 0.34.4 修复 qwen3-asr 503。
  5. 71 最终可运行范围：IMG `zimage`/`h3`/`h3t`（`cards=1`）；VID `h3v`/`k6`（`cards=1`，`h3ray` `cards=2` 不候选）；TTS 12 模型（原生无 Docker）；ASR 5 模型；OCR/PADDLEOCR 保持；qwen/moss/edit 在 71 单卡不候选。
- 与 §4.3 的关系：§4.3“组不得因请求结束而自动 release”的通用句对 IMG/VID/TTS 非驻留/按组租卡组按用户“干完退租”口径不适用，具体验收以 `docs/IMG-VID-TTS按组租卡运行规则-2026-12-17.md` 为准（与 ASR I7/TTS FN1 一致）；IMG/VID 当前 `_img_group_release_ref` 保留 resident 组为待修复缺口，不得当作已满足。
- 已确认但未实施/未验证的缺口：IMG/VID 直连服务单实例/端口按 `svc_key`（同模型多组并行受限）、ComfyUI/容器单实例命名、IMG/VID `users==0` 干完退租未落地、IMG/VID 组级心跳指标仍为模型级汇总、TTS 同模型多组/容量待端到端验证、71 依赖与配置清理。
- 状态标注：规划/实施中（截至 2026-12-17；0.39.88 已部署；本次未部署新代码；§8 验收清单全部待实施后验证）。**后续：上述缺口已由 0.39.89/0.39.90 实现并部署 50/71/70（2026-12-18，代码 HEAD `a8a1ee8`），详见 §23；真实节点端到端验收仍待办。**

## 23. 0.39.89/0.39.90 实现与部署记录（2026-12-18）

- 部署事实：0.39.89（代码 HEAD `9bbd24e`）与 0.39.90 热修（代码 HEAD `a8a1ee8`）已部署 50/71/70（2026-12-18 00:15–00:2x）；文档 `APP_VERSION=0.39.90`、`APP_BUILD=2026-12-17`。0.39.89 实现 IMG/VID 干完退租、同模型多 GPU 组并行与 71 依赖补齐/清理；0.39.90 修复 `direct_only` 模型被节点 `backend=comfy` 心跳过滤。
- 代码提交链：干完退租 `88d0a73`（`users==0` 停本组资源核验后整组释放）→ `3e154d2`（停止 TOCTOU/探针失败卡死/状态保留）→ `7246274`（池槽占用/快路径保护/共享端口归属）→ `6a29d39`（ComfyUI 探测/停止确认与 ALREADY pidfile 身份 fail-closed）→ `2016008`（池槽兄弟槽过度 BUSY/共享池残留/共享端口健康归属）；多实例 `0d214ff`（同模型多 GPU 组并行、实例键 `svc@g1,g2`、动态实例端口 16000–16099、按 GPU 驱逐、`queue_sched` 组目标 `direct:<model>:<gid>`、池槽/容器隔离、组级心跳）→ `ed14bd3`（测试污染与心跳/DB 竞态）→ `53c280e`（C1 动态端口专用段+监听归属、C2 同实例在途保护、自动安全 4 项、I1–I5）→ `d75b4a8`（bind 回滚/容器未知 fail-closed/全 base 接管/驱逐锁外探测、Minor）→ `813d731`（`inst_stopping` 跨域 busy、Minor 1–6）→ `9bbd24e`（版本 0.39.89）→ `a8a1ee8`（0.39.90 `direct_only` 热修）。
- 关键实现：动态端口专用段 16000–16099 与 5555–6000 隔离并校验监听归属；容器名/pidfile/日志/健康状态按实例隔离；基础键与 legacy 行为兼容；`_adopt_dynamic_running_instances` 重启接管；同卡跨模型等在途归零后驱逐，多卡整组保持；组停止只停本实例容器/进程/槽位，ComfyUI 探测/停止确认与 5568 共享端口按 pid/argv 归属判定；`inst_stopping` 计入跨域 busy（未知 fail-closed）；组级心跳 `active/queue/oldest/loaded/actual_gpus` 按组统计。
- 审查：干完退租 `88d0a73`→`2016008` 多轮复审最终 Approved；多实例 `0d214ff`→…→`813d731` 经 4 轮复审最终 Approved（`/tmp/re4-review-img-multigroup.md`），自动安全审查各项已处理。剩余非阻塞 Minor：release 锁长持、损坏 pidfile 需人工清理、`_stop_comfy_impl` 重复探测、动态 store 性能、queue 冲突公平性等。
- 测试证据：完整 pytest（`813d731` 及 `a8a1ee8`）均 `10 failed / 1870 passed / 598 subtests`，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6）；聚焦 268 passed / 132 subtests；`py_compile` 通过。
- 71 依赖补齐与配置清理（已完成）：从 70 只读复制 `/opt/sd.cpp`（1.4G，`sd-server` SHA-256 前缀 `ce7efc76…` 与 70 一致）；加载 Docker 镜像 `tela:0.5.18-ffmpeg`/`tela:0.5.18`/`raylight:2x3090`（ID 前缀 `3d162bee`/`2a2d521c`/`4e4293b5` 与 70 一致）；未复制 ComfyUI-only 依赖；71 原有 zimage/kandinsky6/tela-models/raylight-models 权重与 `tools` 脚本核对一致；71 `/opt/vLLM/asr/.venv` 修复为 `huggingface-hub 0.34.4`、`numpy 2.2.6`、`soundfile 0.13.1`（及 `hf-xet 1.8.2`），`qwen_asr`/worker 导入通过，0.39.89 部署重启 `asr-multi` 后生效；中心 71 IMG `model_enabled` `flux2klein`/`nemotron=false`（rev17）；71 缺 `/opt/tela-cache`（首次 docker run 自动创建）。
- 维护窗口部署：0.39.89 状态目录 `/tmp/aster-win-03989.xBqkBi`（已 release 清理）；50/71/70 落位 `app.py`、`queue_sched.py`、`tts_multi/gateway.py`（50 无 tts），备份 `.bak-20261218-0.39.88-before-9bbd24e`；三机 `/api/version=0.39.89`，哈希一致，日志仅既有 `ss` 警告。0.39.90 状态目录 `/tmp/aster-win-03990.jBqyIL`（已 release 清理）；仅 `app.py` 落位三机，备份 `.bak-20261218-0.39.89-before-a8a1ee8`；三机 `/api/version=0.39.90`，11/11/8 文件哈希一致；`imagehub-center` Traceback 0，节点仅既有 `ss` 警告 2 行。
- 部署后只读验收（0.39.90）：心跳新鲜（2–3s）全部 `available=true` 无 false：71 IMG 3（h3、h3t、zimage）、VID 2（h3v、k6）、ASR 5、TTS 12；70 IMG 5（flux2klein、nemotron、qwen、h3t×2）、VID 5（h3ray/h3v/k6 等）、ASR 10、TTS 24；`leases=[]` 无租约。70 `settings.backend=comfy` 使非 `direct_only` 单卡组（zimage/moss/edit/h3）按设计被心跳过滤；71 `backend=comfy` 但可见卡 `[0]` 与 zimage/h3/h3t 单卡组一致故 3 组可见。
- 边界与待办：真实节点动态容器（h3t/h3ray）多组启动/停止/重启接管、71 单卡 h3（约 34G 权重）/h3t（约 26G 权重）显存可行性、TTS 多组端到端、跨域释放仍待实测验收；OCR/PADDLEOCR 外部契约未接入仍返回 503，不宣称全部业务多机上线。**后续：0.39.91–0.39.93 修复与真实节点验收记录见 §24。**

## 24. 0.39.91–0.39.93 修复、backend=direct 与真实节点验收记录（2026-12-18 00:30–01:15）

- 版本/提交：`990603b`（0.39.91）、`34c837b`（0.39.92）、`1cc9069`（0.39.93，代码 HEAD），已部署 50/71/70（`APP_VERSION=0.39.93`、`APP_BUILD=2026-12-17`）。
- 修复内容：
  - 0.39.91 `990603b`：Docker 28 容器身份 IP 修复——`_docker_container_identity` 改用 `NetworkSettings.Networks` 枚举 IP（Docker 28 无顶层 `IPAddress`），修复 h3t/h3v/h3ray 容器服务 `start_service` 永久等待就绪超时（实测 71 h3t 曾超时 6min 卡租约，已清理）；补测试。
  - 0.39.92 `34c837b`：基础键直连服务 `svc_alive` 增加端口监听归属校验，避免 71 上外部 `laya-serve` 占用 5560 被误判为 edit 存活（曾导致 71 启动时错误“接管 edit”、视频/驱逐报“停止冲突图像实例 edit 未确认”）；补测试。
  - 0.39.93 `1cc9069`：容器服务 `svc_alive` 要求 `_docker_container_identity` 成功（运行 + 端口映射），未知 fail-closed（自动安全审查收尾）；补测试。
- 节点配置：70/71 本地 `settings.json` `backend` 由 `comfy` 改为 `direct`（备份 `/opt/vLLM/imagehub/settings.json.bak-20261218-before-backend-direct`，维护窗口目录 `/tmp/aster-win-backend.PYDoMR`，仅重启 71/70 `imagehub`）；71 不运行 ComfyUI、direct 服务按组卡执行；70 单卡组重新进入心跳/候选。变更后心跳：71 IMG 3（h3/h3t/zimage）/VID 2（h3v/k6）；70 IMG 13 组（edit×2、h3×2、h3t×2、moss×2、zimage×2、qwen、flux2klein、nemotron）/VID 5 组（h3ray、h3v×2、k6×2），全部 `available=true`。
- 维护窗口部署（均 engage→verify 3 次空闲→部署→verify 3 次空闲→release）：0.39.91 目录 `/tmp/aster-win-03991.Zk1Hn5`（已 release 删除 state），仅 `app.py` 落位 50/71/70，备份 `.bak-20261218-0.39.90-before-990603b`，三机版本 0.39.91；0.39.92 目录 `/tmp/aster-win-03992.RqCXmo`，仅 `app.py`，备份 `.bak-20261218-0.39.91-before-34c837b`，三机版本 0.39.92；0.39.93 目录 `/tmp/aster-win-03993.muwy42`，仅 `app.py`，备份 `.bak-20261218-0.39.92-before-1cc9069`，三机版本 0.39.93。
- 真实节点验收（均经中心 placement，测试后清理历史/视频/图片输出，最终 `lease=[]`）：
  - 71 IMG：`zimage` 512x512 HTTP 200 24.5s；`h3`（sd.cpp 单卡，约 34G 权重）512x512 200 141.2s（显存风险解除）；`h3t`（Tela）512x512 200 7.1s（首次因 Docker 28 IP bug 卡 6min，0.39.91 修复后通过）；VID `h3v`（Tela）480x480 1s 200 16.6s；VID `k6` 480x480 1s 200 33.4s。均观测到对应组租约（如 grp-6ceb6d/077156/6580ab/259c85/e215d4），完成后清空。
  - 71 ASR：5 模型全部真实转写 HTTP 200（drain `srv-70` 定向 71 GPU0）——`qwen3-asr-1.7b` 13.9s（grp-74ef8b，workers=2）、`paraformer-zh` 54.5s（grp-726601，workers=8）、`sensevoice-small` 51.5s（grp-f227f6，workers=8）、`whisper-large-v3-turbo` 41.4s（grp-a9b6ff，workers=8）、`granite-speech-4.1-2b` 16.9s（grp-bdad5d，workers=3）；各租约完成后清空，最终 `leases=[]`，`asr_results` 测试行清理恢复 8 行（`jobs`=15、`tts_audio`=116）。
  - 70 TTS：`qwen3-tts` 2 并发（`store=false`）同时租 GPU0/GPU1 两组（grp-93d8ba、grp-9f2510，各 `workers=1`），两请求均 200（24.6s/35.3s），先完成组释放后另一组继续，最终 `leases=[]`。
  - 70 IMG `h3t` 动态容器 2 并发：分别启动 `imagehub-h3t-g0`（GPU0 端口 16037）与 `imagehub-h3t-g1`（GPU1 端口 16015）独立动态容器，两请求均 200（24.8s/25.7s），两组租约并行后清空，容器自动移除。
  - 70 VID `h3ray` 双卡整组：`raylight-h3` 容器 GPU(0,1) 整组，480x480 1s 视频 200 181.8s，完成后租约清空、容器移除。
  - 71 同卡跨域互斥：drain `srv-70` 后在 71 GPU0 并发发起 IMG `zimage` 与 ASR `qwen3-asr-1.7b`；中心先授 IMG 组 grp-6ceb6d，IMG 200（23.3s）并释放后，再授 ASR 组 grp-74ef8b，ASR 200（38.7s），最终 `leases=[]`；测试图片与 `asr_results` 行已清理（`asr_results` 恢复 8、`jobs`=15、`tts_audio`=116，无残留）。
  - 70 base 服务重启接管：unit 测试覆盖；真实 `systemctl restart imagehub` 会停止 cgroup 内子服务，重启后无运行中服务可接管，未形成真实接管场景；动态/base 实例重启接管由单元测试覆盖（如实记录）。
- 测试与剩余项：`1cc9069` 聚焦 276 passed / 16 subtests；完整 pytest `10 failed / 1873 passed / 598 subtests`（失败恰为既有基线 library_perf 2、tts_bff 2、tts_history 6；相对 0.39.90 `a8a1ee8` 的 1870 passed 新增 3 个通过用例）。跨域互斥（71 同卡 IMG↔ASR）与 71 ASR 5 模型全部真实转写已通过；待验/剩余：TTS 其余 11 模型多组/容量复用、跨 70/71 同模型并行、其它域跨域组合、base 真实重启接管（未形成，动态/base 单测覆盖）；动态 store 性能/损坏 pidfile 人工清理等非阻塞 Minor 保留；OCR/PADDLEOCR 外部契约未接入仍 503。最终生产版本 0.39.93（三机）；本记录文档 HEAD 后补。

## 25. 域级租约（0.40.17 现行口径，2026-12-19）

> 本节取代 §1–§12 中一切“租约/租约形状绑定模型”“`group_id` 按域、模型、成员卡生成”的现行表述；§13–§24 为历史版本记录，保留原文。目标与已裁定口径见 `docs/superpowers/plans/2026-12-19-domain-level-lease.md`，简明规则见 `docs/域级租约规则-2026-12-19.md`。**已随 0.40.17 部署 50/71/70（2026-12-19，代码 HEAD `3410a16`；完整 pytest `10 failed / 2020 passed / 631 subtests`，失败恰为既有基线；各任务与文档审查修复后 Approved，无剩余 Critical/Important）；当前生产 0.40.24（2026-12-19，代码 HEAD `9e91110`；0.40.24 官方清单含 PA 5562 + 0.40.23 GB 级大文件流式与 Agent 0.7.4 + 0.40.17 域级租约基础 + 0.40.18/0.40.19 UI + 0.40.20 不再启动预加载 + 0.40.21 四域统一 GPU 组空闲 15 秒退租 + 0.40.22 71 GPU0 MinerU 优先级让路）；生产部署与验收事实以 NOTICE 部署记录为准。**

### 25.1 中心只把卡租给域

- **租约身份**：`(server_id, domain, group_id)`；`group_id = make_group_id(domain, sorted(gpus))`，**不含模型**。同一服务器、同一域、同一成员卡集上的不同模型共享同一域级 `group_id`。
- **域级 canonical 租约形状**：`gpus`（升序去重非负整数）、`cards=len(gpus)`、`workers=len(gpus)`、`capacity=len(gpus)`、`workers_map={str(g): 1}`、`mem_budget_mb=0`。租约形状不再绑定模型级 `workers/mem/cards/capacity/workers_map`；多卡（`cards>1`）保持同机整组，不拆分给单卡模型。
- **请求 placement 保留模型**：每个 placement 仍带请求 `model` 与模型级 profile（`workers/cards/capacity/workers_map/mem_budget_mb` 等）。用于中心按请求模型做资格/能力/数据亲和过滤、节点上下文、对象授权和转发头（`X-Aster-Model`/`X-Aster-Workers`/`X-Aster-Mem-Budget-Mb` 等）。
- **跨模型 adopt**：不同模型的 placement 可 adopt 同一个 active 域租约（相同 `lease_id/epoch`）。adopt 请求携带 placement 身份、请求 `model` 及 placement 模型 profile 的 `gpus/workers/mem_budget_mb`（不携带 `lease_shape`）；中心依据 placement 记录的 `lease_shape` 校验域级 canonical 租约形状（`gpus/domain/group_id` 等），返回 placement 模型形状及 `lease_shape`，不再要求租约 `workers/mem` 等于模型 profile，但保留 `placement.model` 校验。
- **心跳与候选**：心跳仍按模型上报 `models[]`，但同一 GPU 组不同模型共享域级 `group_id`；中心候选仍按请求模型能力/资格/数据亲和过滤，active 域租约按 `(server, domain, gpus/group_id)` 匹配并跨模型复用；无 active 域租约且无空闲卡时按原语义等待（不抢占、不伪造空闲）。
- **循环投放**：cycle 游标按 `(domain, scope)` 共享位置，不再按模型独立；按模型 `used_map` 计数，切组步长使用当前请求模型的 `effective_workers`。
- **容量口径**：0.40.12 起中心不再用 `remaining_capacity<=0` 过滤/截留请求；`remaining_capacity` 仅作观测、能力检查与按 `effective_workers` 的循环步长。请求模型 profile 的 `effective_workers`/`capacity` 仍用于节点域内并发与循环步长；域级 canonical `capacity=len(gpus)` 仅用于租约形状/占用记账校验。
- **placement 记录**：分离保存 `lease_shape`（域级 canonical）与模型 profile；中心（`placement_runtime` commit/validate/release claim/orphan）依据 placement/租约记录的 `lease_shape` 校验域级 canonical 租约形状的 `gpus/domain/group_id`；adopt 请求携带 placement 身份、请求 `model` 及 placement 模型 profile 的 `gpus/workers/mem_budget_mb`，响应返回 placement 模型形状及 `lease_shape`。

### 25.2 节点行为（TTS/ASR/IMG/VID）

- TTS/ASR/IMG/VID 节点 BFF 与网关支持同租约多模型切换：按请求模型 profile 构造转发/网关 headers、加载/卸载模型，通过既有 `queue_sched`/hot/加载卸载逻辑在一次域租约内切换。
- 同租约或 GPU 重叠的模型互斥，切换不打断在途请求（在途归零后再卸载/加载）。
- adopt 形状校验：canonical 租约形状由中心校验（`placement_runtime` 的 commit/validate/claim 依据 placement 记录的 `lease_shape`）；节点只用本地 `group_candidates` 校验域级 `group_id`/`gpus` 与本次 placement 的请求模型 profile，并核对 adopt 响应中的模型形状（节点不读取 `lease_shape`）；不匹配返回未执行 `not_admitted(400)`，不二次 acquire。
- 释放覆盖该租约曾使用/全部相关模型，并核验 GPU/进程/端口；未知或异常 fail-closed，不向中心 release；单请求失败不释放仍有引用的共享组。
- 配置收敛按域级 `(gid, gpus)`：只要任一启用模型仍支持该卡集则保留租约，仅移除禁用/删除模型配置（保留 `used_profiles`）；无任何启用模型支持该卡集时才整组释放（停止放置→在途归零→卸载核验→整组释放退出）；禁用模型/移除 GPU/改形状只停止不适配形状的新放置。
- **0.40.22 GPU 组优先级让路（现行）**：71 GPU0 的 MinerU（OCR/mineru）优先级高于其它所有域；仅当 MinerU 请求未获租约、当前无可用 active MinerU 租约（已有 70 GPU0 等租约时不影响 71）且 71 GPU0 被其它域占租时，中心对非 OCR active 租约标记 yielding/reservation，过滤低优先级候选/禁止 active 复用/新建、adopt 首次守卫（已 adopt 幂等重试放行）、等待回填优先 MinerU；心跳响应服务器级 `yield_leases`，节点（含 legacy TTS）仅停新准入、不打断在途，引用归零后沿用 15 秒空闲退租，MinerU 别处获租或等待消失即清除恢复；外部 MinerU/PA 控制器按外部契约消费让路。
- **0.40.21 统一整组空闲 15 秒退租（现行）**：IMG/VID/ASR/TTS 按域级 GPU 组租约独立计时，整组所有模型引用/active/pending 归零后等待 15 秒无新请求复用即整组卸载显存/核验并中心 release；15 秒内的新请求/adopt 复用取消计时；TTS 不再无限期空闲缓存；配置收敛无模型支持、租约撤销、服务停止/superseded、跨域让卡等仍立即释放；多卡组整组原子、多组互不影响；宽限期内 legacy 请求不得进入占用组；TTS adopt 与 sweeper 按组短锁串行并记录已释放墓碑防迟到重建。详见 `docs/域级租约规则-2026-12-19.md` §5。
- 安全：仅 center-adopted 且在本节点注册/启用的模型可执行；客户端入站 `X-Aster-*` 头剥离，受信头只由中心从 placement 注入；TTS 内部回调模型授权收紧；错误分类 fail-closed（仅明确未执行才 `not_admitted`，已 adopt 后失败按普通错误，不换机重放）。

### 25.3 兼容、升级与回滚

- 旧模型级 `group_id`/shape 的 active/unknown 租约**不自动改写、不被新候选复用，安全 fail-closed**（仍占卡，可 release）。
- 升级前需在维护窗口释放旧活跃租约；50/71/70 三机同窗口完成升级，**禁止混版运行**。回滚同样按同窗口执行，不在新旧版本间同时承接同一域请求。
- `group_id` 格式沿用 1～64 位字母/数字/点/下划线/短横线、首字符字母或数字；旧外部调用方未传 `group_id` 的 `default` 兼容仅保留给旧接口，不用于中心域级放置。
