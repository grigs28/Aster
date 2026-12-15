# GPU 卡池 P0a 基础只读事实源与观测实施计划

> **2026-12-15 部署补充**：四个任务及最终 fix wave 均已完成、审查并推送；`main` 已快进至代码提交 `080c55d`，50/70/71 已部署 0.39.63。生产验收、一次性部署窗口、回滚文件和完整测试结果见 NOTICE。下文各 Step 的“暂不部署”为实施期间历史约束；P0b 与后续生产部署仍需完整可靠 idle gate。

> **当前状态（2026-12-15 最终）**：本分支已push远端 `feat/gpu-pool-p0-observability`，未部署生产；Task 1–4 与最终审查 fix wave 已完成，版本保持 0.39.63。计划中的“暂不部署/不部署生产”均指不部署 50/70/71，不代表未 push。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改变任何路由、租约、域内队列或模型生命周期行为的前提下，完成 **P0a 基础观测**：展示全服务器 GPU 槽位、逐模型资源形状和租约差异，并建立可用域节点被动心跳与只读看板。P0a 不包含 P0b 完整观测（全域队列、全业务位置/owner 矩阵与完整 P0 验收）。

**Architecture:** 中心从现有服务器配置、Agent 缓存和租约账本构造独立影子视图；节点 BFF 通过每机 Agent token 上报现有可靠可观测指标（P0a 最终仅 IMG/VID；TTS 与 ASR/OCR/PADDLEOCR 缺测保持 unknown）。观测只读、失败只标记 unknown/stale，不进入任何控制决策；看板扩展既有服务器页，不新增调度按钮。

**Tech Stack:** Python 3.12、FastAPI/Starlette、SQLite/openGauss 兼容层、unittest/pytest、Node `vm`、systemd。

**Spec:** `docs/GPU卡池多机调度方案-2026-12-14.md` 第十二节 P0a；关联 `docs/调度模型总览-2026-12-11.md`、`docs/两级调度设计-2026-12-11.md`。

## Global Constraints

- 本计划仅覆盖 **P0a 基础只读观测**（快照、可用域心跳、只读看板）；不得宣称覆盖所有域队列或完成“完整 P0”。P0b 补齐 ASR/OCR/PADDLEOCR 等全域队列、**TTS 完整统一适配器**（异步 synth/design/clone、网关 `_gw_post` 租约等待、本地 load/preload、gateway `loading_total`、双路径去重）、全业务路由/任务/历史/文件/音色持久化位置与 owner 权限矩阵、完整 P0 验收，需另立计划实施。
- 中心只管 `(server_id,gpu)`、域 GPU 配置和租约；不解析模型、不新增模型路由或任务执行队列，不做模型/执行/worker 调度。
- P0a 不实现 P2C：P0/P1 现行仍是中心静态转发，域提出初始 GPU 需求并 acquire，中心授予；P2C 的 HTTP 放置 waiter 与 P0/P1/扩容租约 waiter 对象不同，`_cluster_dispatch_waiters_locked` 只能复用授予原语，不能混装 HTTP 请求。
- 通用规则是同卡互斥、同机异卡可并行；P0a 只展示目标视图，**不启用**同机异卡并行，也不删除现有同机 unload。
- 冻结 `_forward_target`、`_cluster_acquire`、`_cluster_dispatch_waiters_locked`、`_cluster_sweep_loop`、`queue_sched`、`acquire_model`、`_tts_begin_request`、`_image_session` 的行为。
- 行为基线断言：相同配置和请求序列下，`_forward_target` 返回值、acquire/release/renew 调用序列、域内 queue_sched 顺序及模型加载/unload 调用序列必须与 P0a 前完全一致。
- 记录当前 Qwen TTS 经 `tts_multi` 的真实域内双重准入（网关 queue_sched 后 proxy 回调节点 BFF 再次 `_admit("tts")` 并进入 `_tts_lease_acquire`，第二次通常只增引用、不新增中心租约）；它是 P1 前专项，不在 P0a/P0b 只读阶段修。
- 不修改 `agent.py`，不提升 Agent 版本、不重新签名或重启 Agent；心跳生产者位于节点 BFF。
- 不自动排除 GPU2/3 或改变 `reserved_gpus` 语义；P0a 如实显示配置与账本差距。
- 不修改业务结果路由、历史聚合、owner、请求 spool、中心放置等待或 TTL 回收。
- 不提交既有无关修改：`docs/PaddleOCR-*`、`tts_multi/workers/qwen3_tts_proxy_worker.py`、`.sbot`。
- 在干净工作树实施；Task 1 写测试前先运行 `python3 -m pytest -q` 并保存完整失败名单；每任务先记录新测试 RED，再最小实现 GREEN；完整测试失败集合与当次基线逐项比较，不能沿用历史“10 个失败”冒充新基线。
- 每任务由独立 reviewer 审查，主线程处理后依次提交、push（**暂不部署**）、更新 NOTICE/方案/两级设计；版本依次为 0.39.60、0.39.61、0.39.62、0.39.63 仅为实施时版本规划，所有任务当前均不得部署生产。
- **所有生产部署暂缓**：部署前须另立并完成“完整统一 idle gate”前置计划，覆盖中心活动转发、受影响节点 IMG/VID/TTS 同步及 synth/design/clone 异步、ASR、OCR/PADDLEOCR、队列，能阻止新请求并连续空闲确认；未知即不部署。本计划不设计、不实现半可靠闸门。

## Review Focus

- 离线、reserved、released/expired、unknown 不能被展示成确定 free（Task 1 状态矩阵测试）。
- 域形状必须逐模型保留原始 `gpus/workers/cards`，不能求并集后伪造成域需求（Task 1 多模型形状测试）。
- 节点 token 只能写自己的 `server_id`，旧管理员心跳保持兼容（Task 2 鉴权测试）。
- 采集失败、中心不可达或 401 不得伪造 0，也不得触发租约/模型动作（Task 3 被动性测试）。
- 看板内容必须转义，且观测刷新不得调用 acquire/release/unload/drain（Task 4 UI 与主流程冻结测试）。
- Task 4 只做 **P0a 阶段验收**，不得称为 P0 总验收；缺测域必须保持 unknown，文档不得宣称所有域队列已覆盖。

## 范围边界：P0a 与 P0b

- **本计划（P0a 基础观测）**：全服务器只读槽位/形状/租约快照、可靠域（仅 IMG/VID）心跳生产者、只读看板、P0a 阶段验收；TTS 与 ASR/OCR/PADDLEOCR 全部保持缺测/unknown（TTS 不做网关采集/数值上报）。
- **P0b（不在本计划，另立计划）**：补齐 ASR/OCR/PADDLEOCR 等全域队列观测；**TTS 完整适配**（异步 synth/design/clone、网关 `_gw_post` 租约等待、本地 load/preload、gateway `loading_total`、本地与网关双路径去重）；全业务路由、任务/历史/文件/音色持久化位置与 owner 权限矩阵只读盘点；完整 P0 验收，不得用 P0a 结果替代。
- **统一 idle gate 前置（独立计划）**：覆盖中心活动转发、受影响节点 IMG/VID/TTS 同步及 synth/design/clone 异步、ASR、OCR/PADDLEOCR、队列，阻止新请求并连续空闲确认，状态未知即不部署；本计划不设计或实现半可靠闸门。

---

### Task 1: 全服务器只读槽位与资源形状快照

**Files:**
- Modify: `app.py:63-64,5352-5382,5512-5528,6336-6469,7037-7075`
- Create: `tests/test_cluster_observability.py`
- Modify: `README.md`、`NOTICE`、`docs/GPU卡池多机调度方案-2026-12-14.md`、`docs/两级调度设计-2026-12-11.md`、`docs/INDEX.md`

**Interfaces:**
- Consumes: `_servers_cfg()`、`_agent_status_get(sid)`、`_cluster_leases`、`_cluster_waiters`、`_cluster_status`、`_cluster_managed(server_id)`。
- Produces: `_cluster_domain_shapes(server: dict) -> list[dict]`，逐模型返回 `domain/enabled/managed/source/models`，不合并卡集。
- Produces: `_cluster_slot_view(server_id: str, agent_status: dict, leases: list[dict]) -> list[dict]`，每槽含 `server_id/gpu/state/holder/lease_id/health`。
- Produces: `_cluster_observation_snapshot() -> dict`，返回 `slots/shapes/leases/waiting/domains`；其中 `waiting` 仅复制现有 `_cluster_waiters`（P0/P1/扩容租约 waiter），不混装 P2C HTTP 放置 waiter，也不代表全域任务队列；`GET /api/cluster/status` 向后兼容增加 `slots/shapes`，原字段不变。

- [ ] **Step 1: 写失败测试**

在 `tests/test_cluster_observability.py` 使用独立临时 SQLite、隔离 PG 环境和集群内存态。覆盖：无租约的已配置服务器出现；跨服同号 GPU 不串 holder；active/released 租约显示正确；离线为 unknown；reserved 不为 free；多模型卡集不求并集；无 token/hash 泄漏；构造快照不调用 acquire/release/grant 或写 settings。

- [ ] **Step 2: 验证 RED**

Run: `python3 -m pytest -q tests/test_cluster_observability.py`
Expected: 因缺少 `slots/shapes` 或新函数而失败；保护用例保持通过。

- [ ] **Step 3: 最小实现**

在锁内复制租约、waiter、心跳快照，锁外读取 Agent 缓存并构造视图。离线槽位显示 unknown，reserved 独立显示；不硬编码排除 GPU2/3，不修改租约或配置。扩展现有 `/api/cluster/status`，不新增第二套租约计算。

- [ ] **Step 4: 验证 GREEN 与冻结行为**

Run: `python3 -m pytest -q tests/test_cluster_observability.py tests/test_cluster_leases.py tests/test_cluster_config_center.py tests/test_domain_routing.py tests/test_queue_sched.py`
Expected: 全部通过；`_forward_target` 和租约行为测试无变化。

Run: `python3 -m pytest -q`
Expected: 新测试通过，失败集合相对当次基线不增加。

- [ ] **Step 5: 版本、文档、独立审查**

版本改为 0.39.60，README badge 同步；NOTICE 和方案记录 P0a 实际字段、已知 unknown 边界及“只读不参与控制”。独立 reviewer 检查秘密泄漏、锁内网络、状态误报和冻结区 diff，并确认只覆盖 P0a 基础观测、未宣称完整 P0、所有任务暂不部署。

- [ ] **Step 6: 提交、push，暂不部署**

仅暂存本任务文件，提交 `feat: 增加GPU卡池只读观测快照（0.39.60）` 并附 Claude Code attribution；push 后暂停。本任务暂不部署 50，不备份/重启 `imagehub-center.service`，不做生产验收；实际部署等待独立完整统一 idle gate 前置计划完成并获批准后另行执行，记录未部署状态。

---

### Task 2: 节点心跳专用鉴权入口

**Files:**
- Modify: `app.py:63-64,6785-6826,7445` 附近
- Create: `tests/test_cluster_heartbeat.py`
- Modify: `README.md`、`NOTICE`、`docs/GPU卡池多机调度方案-2026-12-14.md`、`docs/两级调度设计-2026-12-11.md`、`docs/INDEX.md`

**Interfaces:**
- Consumes: `_node_lease_auth(request) -> server_id`、现有 `api_cluster_heartbeat(req, request)` 管理端语义。
- Produces: `_cluster_heartbeat_put(server_id: str, req: dict) -> dict`，统一校验并写内存/现有 `cluster_status` 表。
- Produces: `POST /api/cluster/lease/heartbeat`，由 `api_cluster_lease_heartbeat(req: dict, request: Request)` 处理；sid 只来自 token，忽略 body 自报 sid。

- [ ] **Step 1: 写失败测试**

覆盖旧管理员端点的有效请求兼容；节点 token 写自身 sid；伪造其它 sid 无效；错误/缺失/禁用 token 为 401；非法 domain、负数/布尔计数和错误负载为明确 4xx；数据库失败语义与旧端点一致；重启后数据库旧心跳不冒充新鲜内存状态。

- [ ] **Step 2: 验证 RED**

Run: `python3 -m pytest -q tests/test_cluster_heartbeat.py`
Expected: 节点别名不存在或尚未使用 token 绑定 sid，相关用例失败。

- [ ] **Step 3: 最小实现**

提取共用 `_cluster_heartbeat_put`，保留管理端鉴权；新增节点别名并复用 `_node_lease_auth`。不改变 acquire/release/renew，不从心跳推导 slot 控制状态，不把 DB 历史恢复为实时状态。

- [ ] **Step 4: 验证 GREEN 与回归**

Run: `python3 -m pytest -q tests/test_cluster_heartbeat.py tests/test_cluster_observability.py tests/test_cluster_leases.py tests/test_cluster_config_node.py tests/test_cluster_config_center.py`
Expected: 全部通过。

Run: `python3 -m pytest -q`
Expected: 失败集合不增加。

- [ ] **Step 5: 版本、文档、独立审查**

版本改为 0.39.61；记录两个入口的鉴权差异和 payload 契约。reviewer 重点检查 token→sid 绑定、旧管理端兼容、输入类型、错误路径不泄漏秘密和暂不部署约束。

- [ ] **Step 6: 提交、push，暂不部署**

提交 `feat: 增加节点心跳专用鉴权入口（0.39.61）` 并 push 后暂停。本任务暂不部署 50，不备份/重启服务、不做生产鉴权探测；新端点的生产可用性验证延后到独立完整统一 idle gate 前置计划完成并获批准后的部署步骤，记录未部署状态。

---

### Task 3: 节点 BFF 被动心跳生产者

**Files:**
- Modify: `app.py:63-64,8604,9024-9060,9438-9465` 附近
- Modify: `tests/test_cluster_heartbeat.py`
- Modify: `README.md`、`NOTICE`、`docs/GPU卡池多机调度方案-2026-12-14.md`、`docs/两级调度设计-2026-12-11.md`、`docs/INDEX.md`

**Interfaces:**
- Consumes: Task 2 节点端点；`_node_center_creds()`、`_center_lease_post()`；现有 IMG/VID 调度快照（不消费 TTS 网关快照）。
- Produces: `_node_domain_observation() -> list[dict]`，仅返回有可靠来源的 IMG/VID 域观测；TTS 不产生观测/不上报。
- Produces: `_cluster_heartbeat_loop() -> None`，5 秒目标节拍+单轮有界被动上报；`_cluster_heartbeat_start() -> None` 仅在 `APP_ROLE=node` 启动。

- [ ] **Step 1: 写失败测试**

用 fake 网络与快照覆盖：仅 node 启动；路径为 `/api/cluster/lease/heartbeat` 且使用既有 HTTPS/CA 客户端；IMG/VID 的 active/waiting/loaded 映射；采集异常跳过该域而非报 0；**无论本地/网关 idle 或 busy 都不读取 `_gateway_queue_snapshot`、不发送 TTS 心跳、不改本地 TTS/Qwen 行为**；ASR/OCR/PADDLEOCR 及 TTS 全部保持缺测/unknown；401、超时、中心重启不调用 acquire/release/renew/unload，不清队列或停模型。P0a 仅覆盖 IMG/VID 可靠来源域，不能宣称所有域队列或完整 P0。

- [ ] **Step 2: 验证 RED**

Run: `python3 -m pytest -q tests/test_cluster_heartbeat.py -k 'producer or observation or passive'`
Expected: 生产者函数不存在或未启动，相关用例失败。

- [ ] **Step 3: 最小实现**

实现独立被动线程，复用既有中心凭据与禁止重定向的客户端。仅上报有可靠来源的 IMG/VID 指标；TTS 与其余缺测域不产生数值/不伪造 0。线程异常仅限频日志并等待下轮，不改变租约、路由、模型或队列。

- [ ] **Step 4: 验证 GREEN 与完整回归**

Run: `python3 -m pytest -q tests/test_cluster_heartbeat.py tests/test_cluster_observability.py tests/test_cluster_leases.py tests/test_cluster_config_node.py tests/test_domain_routing.py tests/test_queue_sched.py`
Expected: 全部通过。

Run: `python3 -m pytest -q`
Expected: 失败集合不增加。

- [ ] **Step 5: 版本、文档、独立审查**

版本改为 0.39.62；文档明确本任务实际覆盖的域和仍缺测的域，不能写“全域心跳完成”或“完整 P0”。reviewer 检查线程生命周期、异常被动性、零值真实性和暂不部署约束。

- [ ] **Step 6: 提交、push，暂不部署**

提交 `feat: 增加节点被动域心跳（0.39.62）`（含 fix round）并暂停；按控制器要求不 push、暂不部署 71、70（也不部署 50），不备份/重启任何生产服务；节点部署与心跳生产验证须等待独立完整统一 idle gate 前置计划（覆盖中心活动转发、IMG/VID/TTS 同步及 synth/design/clone 异步、ASR、OCR/PADDLEOCR、队列）完成并获批准后另行执行，记录未部署状态。

**Task 3 最终裁定（fix round 2 控制器 Ruling，0.39.62）**：不再补丁式汇总 TTS（async synth/design/clone、网关 `_gw_post` 租约等待、本地 load/preload、gateway `loading_total` 均会漏算造成假 0），P0a 可靠生产者范围缩小为 **IMG/VID**；TTS 全部保持 unknown/缺测，从 P0a 生产者移除 TTS 数值上报与网关快照采集（不调用 `_gateway_queue_snapshot`、不发送 TTS 心跳），保留 Task 2 通用端点对 TTS payload 的兼容支持；完整 TTS 适配（异步、租约等待、loading、本地/网关双路径去重）归入 P0b 统一适配器。5 秒为目标节拍+单轮 deadline 有界（含采集与逐域发送）；`ensure_comfy` 冷启动未运行分支只清 `confirmed_model` 不清 `model`（避免额外 free+3s）；设计路径 `confirmed_model` 仅在 `_comfy_lock` 内且成功且有图片时确认；ComfyUI 外部 systemd 重启代际缺口仅文档标注、不做观测侧控制写。

---

### Task 4: 服务器页只读卡池看板与 P0a 阶段验收

**Files:**
- Modify: `app.py:63-64`
- Modify: `index.html:2291,2408,5664-5675` 附近
- Modify: `tests/test_cluster_observability.py`
- Create: `tests/test_cluster_pool_ui.py`
- Modify: `README.md`、`NOTICE`、`docs/GPU卡池多机调度方案-2026-12-14.md`、`docs/两级调度设计-2026-12-11.md`、`docs/INDEX.md`

**Interfaces:**
- Consumes: 既有 `/api/cluster/status` 及 Task 1 `slots/shapes`、Task 3 `domains`。
- Produces: 服务器页只读 `free/held/reserved/unknown/stale` 与逐模型形状展示；不新增写操作。

- [ ] **Step 1: 写失败 UI 测试**

沿用 Node `vm` 执行真实前端函数。覆盖四种槽位状态、stale、逐模型卡集、HTML 转义、空快照和无心跳；断言渲染不调用 acquire/release/unload/drain 或修改路由。

- [ ] **Step 2: 验证 RED**

Run: `python3 -m pytest -q tests/test_cluster_pool_ui.py`
Expected: 旧前端缺少槽位/形状渲染，相关用例失败。

- [ ] **Step 3: 最小实现**

扩展现有服务器/集群状态区域，不新增页面和控制按钮。无数据显示 unknown，旧心跳显示 stale；所有服务端字符串按现有安全转义方式处理。

- [ ] **Step 4: 验证 GREEN 与 P0a 行为基线**

Run: `python3 -m pytest -q tests/test_cluster_pool_ui.py tests/test_cluster_observability.py tests/test_cluster_heartbeat.py tests/test_cluster_leases.py tests/test_domain_routing.py tests/test_server_drain_ui.py tests/test_queue_sched.py`
Expected: 全部通过。

补充行为基线断言（对比 P0a 前保存的基线）：相同输入下 `_forward_target` 返回值、acquire/release/renew 调用序列、域内 queue_sched 顺序及模型加载/unload 调用序列必须完全一致；观测刷新不得改变任一调用。

Run: `python3 -m pytest -q`
Expected: 失败集合不增加；保存失败名称对比。

- [ ] **Step 5: 版本、文档、整分支独立审查**

版本改为 0.39.63；NOTICE/方案记录 **P0a 实际覆盖**、缺测域、测试结果与未部署说明，不得写“完整 P0 通过”或“所有域队列已覆盖”。独立 reviewer 做整分支审查，确认新增观测从未进入路由、租约、TTL、队列或模型控制路径，并确认未部署生产。

- [ ] **Step 6: 提交、push，暂不部署**

提交 `feat: 增加只读GPU卡池看板（0.39.63）` 并 push 后暂停。本任务暂不部署 50，不备份/重启生产服务、不触发 GPU 生成、不做生产验收；生产部署与验收等待独立完整统一 idle gate 前置计划完成并获批准后另行执行，记录未部署状态与未完成边界（P0b 仍待另立计划）。
