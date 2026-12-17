# Aster 多服务器模型级放置实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development。逐任务 RED→GREEN、提交和独立审查；团队不得并行修改同一文件，完整 pytest 仅主会话顺序执行。

**Goal:** 删除静态 domain_targets，完成同域多机模型级自动候选、动态分流、中心等待、不可变组预分配与节点 adopt，并为 OCR/PA 提供中心业务入口和外部实施契约。

**Architecture:** 纯函数 `placement.py` 负责有效形状/组/候选打分；`placement_runtime.py` 负责放置状态、等待、预分配和 adopt；`cluster_objects.py` 负责全局对象与节点定位；`forward_spool.py` 负责有界请求暂存。`app.py` 只编排现有租约、节点 BFF、转发和 API。OCR/PA/Agent 外部代码不修改。

**Tech Stack:** Python 3.12、FastAPI/Starlette、pytest、SQLite/openGauss、原生 JavaScript、标准库 asyncio/tempfile。

**Spec:** `docs/superpowers/specs/2026-12-17-multi-server-placement-design.md`；外部契约 `docs/OCR-PADDLEOCR中心多机接入改造要求-2026-12-17.md`。

## Global Constraints

- 版本 0.39.83–0.39.93（最终代码 HEAD `1cc9069`，已部署 50/71/70；含多服务器模型级放置、ASR 按卡分组、0.39.88 释放核验、0.39.89/0.39.90 IMG/VID 多实例并行与干完退租、0.39.91–0.39.93 健康身份修复、backend=direct 与真实节点验收；OCR/PA 外部未接入返回 503）；同域多机有效配置必须自动候选，不写死 70/71、不固定分流比例、不保留 domain_targets 偏好或 DOMAIN_URL 被管理域单机兜底。
- 组键 `(server_id,domain,group_id)`，互斥键 `(server_id,gpu)`；单卡独立组，多卡同机整组，不跨机、不扩缩容、不部分退租。
- 中心配置包含模型 enabled、gpus、workers_map、cards、并发；域/模型启用与 worker=0 分离，配 GPU 不自动启用。
- 放置 waiter 与 `_cluster_waiters` 分离；已发送超时/断连/结果不明不得换机重放，DOMAIN_OWNED 后不得重新放置。
- SSO/API Key，禁止匿名；旧无 owner 数据仅管理员可见。客户端 server_id 不可信。
- 只改 Aster 中心、节点 BFF、tests/docs；不修改外部 MinerU/PADDLEOCR/Agent。生产不得制造测试租约或测试业务数据。
- 每任务 agent 只跑聚焦测试并提交；主会话做合并复测和完整 pytest。维护窗口 drain→三次空闲→50→71→70→verify→release→清规则。
- 不把中心框架就绪冒充外部 OCR/PA 已多机运行；按域通过真实租约、数据权限和双节点验收才宣称上线。

## Review Focus

- 禁用域/模型、worker=0、reserved 或缺能力节点不得成为候选（Task 2/3 测试）。
- 多卡缺一张、不同组重叠、同组形状变化不得半组授予或自动扩容（Task 2/6 测试）。
- 上传→queue/start、voice_id、同名本地文件不得错节点或串 owner（Task 4/7/8/9 测试）。
- 同组短超时、授予后释放、placement 过期、未执行拒绝与已发送不明不得误释放/重放（Task 6/10 测试）。
- 大 body、慢上传、取消、磁盘故障、响应流与延迟签名不得泄漏或重复执行（Task 5/10 测试）。

---

### Task 1: 现行文档与机器契约纠偏

**Files:** `README.md`、`docs/INDEX.md`、`docs/调度模型总览-2026-12-11.md`、`docs/两级调度设计-2026-12-11.md`、`docs/GPU卡池多机调度方案-2026-12-14.md`、相关 OCR/PA 现行文档、已批准 spec 与外部契约；创建 `docs/contracts/ocr-paddleocr-routes.json` 与 `tests/test_ocr_route_contract.py`。

- [x] 删除当前目标中的 domain_targets、固定70/71、中心无模型知识和 OCR/PA 直连排除；历史记录明确标旧。
- [x] 保留 0.39.82 不可变组规则并纠正其实施/部署状态；新增多机设计/外部契约链接。
- [x] JSON 逐条登记 MinerU/PA 的 method/path/domain/model/kind/target_port/auth/object_kind，覆盖 work/read/aggregate/static/health/delete。
- [x] 写测试验证 JSON 可解析及字段/路径/model 映射完整；app 实际路由逐条对齐测试在 Task 10 扩展，Task 1 不保留红测试。独立文档审查后提交。

**实测证据：** 提交 `1e37d92..a970918`（`8009c06`、`72900d8`、`506b835`、`a970918`）；主会话复测 11 passed；独立审查 Spec ✅ / Task quality Approved（round2，0 open）。遗留：MinerU `DELETE /api/task/{id}` 仅在 `pending_external_contract`，非可执行；app 路由逐条对齐留 Task 10。


### Task 2: 统一模型 enabled 与有效不可变组形状

**Files:** `app.py`、`index.html`、新建 `placement.py`、`tests/test_placement_shapes.py`、相关 center/UI 测试。

**Interfaces:** `placement.effective_models(server, domain) -> list[dict]`；`placement.group_candidates(server, domain, model, free_gpus) -> list[dict]`，每组含稳定 group_id、gpus、workers、cards、mem、capacity。

- [x] RED：IMG model_enabled、OCR/PA 行 enabled、TTS/ASR 旧行迁移；域/模型禁用、worker=0、未配置不自动启用。
- [x] RED：cards=1 每卡独立组；cards=N 从同机可用配置选 N 卡；cards 不等于服务器 GPU 数；缺 N 卡无半组。
- [x] RED：相同成员卡生成稳定 group_id，不同域/模型/卡集不冲突；workers_map/capacity 不被压成固定 1。
- [x] 实现标准保存/下发/UI 与纯形状函数，保留旧配置兼容；运行相关聚焦并独立审查后提交。

**实测证据：** 提交 `a970918..aa575ad`（`f0f4b59`、`8ec174a`、`aa575ad`）；主会话复测 287 passed、134 subtests；独立审查 Spec ✅ / Approved（round2，0 open）。


### Task 3: 模型级心跳、候选过滤与动态打分

**Files:** `app.py`、`placement.py`、`tests/test_cluster_heartbeat.py`、新建 `tests/test_placement_candidates.py`。

**Interfaces:** `placement.rank_candidates(candidates, now) -> list[dict]`；心跳 models 元素使用设计 §12.4 字段。

- [x] RED：5 秒节拍、15 秒失效、未来 5 秒容差、缺字段/非法不伪造 0；冷节点显式 available=true、active/queue=0 可候选。
- [x] RED：服务器/域/模型启用、drain、Agent/token、reserved、adopt 能力、输入数据位置过滤。
- [x] RED：等待压力、容量、最老等待、热卡仅平局；A 热 B 冷有容量时持续请求可激活 B；无固定主机/比例分支。
- [x] 实现并保留域级心跳兼容；未接模型心跳的域不得标记多机就绪。审查后提交。

**实测证据：** 提交 `aa575ad..ea6f443`（`d9c4336`、`ea6f443`）；主会话复测 337 passed、393 subtests；独立审查 Spec ✅ / Approved（round1，0 open）。延期次要项：合成 2:1/ID 排序测试可再补真实多候选 P2C 分布；极深 JSON 解析阶段 RecursionError 属既有端点边界。


### Task 4: 全局对象注册、定位与权限

**Files:** 新建 `cluster_objects.py`、`app.py`、新建 `tests/test_cluster_objects.py`。

**Interfaces:** `POST /api/cluster/objects/register`、`POST /api/cluster/objects/report`；中心生成 `obj_<uuid>`，保存 `(server,domain,kind,local_id)` 与全局 ID 映射。

- [x] RED：不同节点同 local_id 不冲突；同节点重复注册幂等；全局 ID 冲突 409。
- [x] RED：register 返回全局 ID/命名空间 URL；report 使用全局 ID，不依赖长期 placement。
- [x] RED：两个普通用户+管理员，owner 隔离、错节点 404、越权不可读删；旧无 owner 仅管理员。
- [x] RED：上传/任务/voice_id 位置约束、聚合列表排序分页、同名旧文件 fail-closed。
- [x] 实现临时 SQLite/openGauss 兼容迁移和路由，不写生产库；审查后提交。

**实测证据：** 提交 `ea6f443..be3c7d5`（`79113d7`、`102e14d`、`be3c7d5`），安全回补 `77f4895`（主会话复测 29 passed、102 subtests，Approved）；主会话复测 227 passed、360 subtests，另有 Task 10 归属的接口矩阵 1 项失败（新增 8 条对象路由未登记）；独立审查 Spec ✅ / Approved（round2，0 open）。延期次要项：openGauss/SQLite 真实跨进程竞争仅保留披露，单 worker + 写锁当前可接受；query 全层拒绝 `//` 偏严格 fail-closed。


### Task 5: 有界请求暂存与流式转发

**Files:** 新建 `forward_spool.py`、`app.py`、新建 `tests/test_forward_spool.py`、相关转发测试。

**Interfaces:** 可重放 ASGI receive + 文件型请求体；`SpoolBudget` 记录内存/磁盘/域配额；身份签名在实际发送前调用。

- [x] RED：1 MiB 阈值、64 MiB+1=413、实际字节而非 Content-Length、全局/域配额 429、磁盘故障 503。
- [x] RED：multipart 内容/文件名/编码路径一致；超时、取消、异常 finally 清理；本地 call_next 可重放。
- [x] RED：响应不新增完整 `r.read()`；等待期间不生成 nonce，发送前才签名，每次允许重试重签。
- [x] 实现并记录 Agent 尚未流式化的边界；不得宣称全链路有界。审查后提交。

**实测证据：** 提交 `be3c7d5..8fdab3c`（`4fca9f3`、`ad9320f`、`8fdab3c`），安全回补 `ca4011d`、`85f8493`、`3f46386`、`bdcbb76`；主会话最终复测 310 passed、234 subtests（`bdcbb76`），另有同一 Task 10 矩阵失败；独立审查 Spec ✅ / Approved（round2，安全回补全部 ADDRESSED/Approved）。延期次要项：生产 nginx→uvicorn 可信 client IP 链需在部署验收确认，否则匿名桶折叠为更严格单桶；本地小响应名额早释、内部测试 inc 旁路/状态字段属非阻断。

**任务 5b 安全回补实测证据：** 提交 `55d69f8`（撤回 1MiB 限制：未预鉴权 JSON/无 Content-Type 请求体 apikey 恢复通用暂存后校验）、`875f85e`、`b1695a4`、`51e25a8`（中心/节点剥离客户端 `x-aster-*`；未鉴权暂存独立磁盘计量：全局/每域 50%、每来源 IP 256MiB，超限 429；apikey 提取线性扫描 + 10s 总时限；R5 判定与转发同源使用 `scope["path"]`，Host/编码 `?`/`#`/控制字符混淆 400；C0/DEL/C1 控制字符失败关闭；R2b 预检仅豁免 ≤memory_threshold 的内存型请求）。任务 5 回补与 5b fix 轮均 Spec ✅ / Approved，无开放 Critical/Important；聚焦转发四文件 183 passed、R5 波及五文件 156 passed；32MiB 含大 base64 JSON 请求体 apikey 提取 1970–2072ms → 10–12ms。


### Task 6: 放置运行时、独立等待与 adopt API

**Files:** 新建 `placement_runtime.py`、`app.py`、新建 `tests/test_placement_runtime.py`。

**Interfaces:** `PlacementManager.place(...) -> placement`；`POST /api/cluster/lease/adopt` 按外部契约；状态 `CENTER_PLACEMENT_WAITING→CENTER_DISPATCHING→DOMAIN_OWNED`。

- [x] RED：无候选中心有界等待、超时 504、配额 429、取消清理；释放后 FCFS+公平唤醒，不复用租约 waiter。
- [x] RED：create/reuse 不可变组、随机 placement、adopt 幂等、形状/owner/节点校验；过期 410，renew/release epoch 409。
- [x] RED：新组未 adopt 可撤销；复用组/已 adopt/状态不明绝不按请求释放。
- [x] RED：仅带 `error=not_admitted,executed=false,placement_id` 的 400/429/503 可换候选或重新等待；其它失败不重放。
- [x] 实现独立异步等待、放置记录和 API，保持 unknown/drain/reserved/epoch/TTS 安全回归。审查后提交。

**实测证据：** 提交 `8fdab3c..f44c9b3`（`8d42114`、`d80d1c5`、`7d9fc47`、`9060b45`、`9d4475b`、`5f2380e`、`f44c9b3`），另 `7eb45ac` 修正 `test_placement_runtime.py` 条件等待上限 5s；主会话复测 459 passed、436 subtests + 矩阵同一 9 路由失败，runtime 70 passed、35 subtests；独立审查 Spec ✅ / Approved（final security wave，无开放 Critical/Important）。延期次要项：运行时 tombstone 队列参数默认 64/2s；公开同步 API flush 失败不立即 503 但 pending 保留且同 key 409；高流量配额/保留期可调；openGauss 真实联测留部署；request/attempt 索引为内存态（1h/4096 保留上限），ensure 故障个别路径 500 而非 503，adopt/对象注册跨锁 DB 写为原子性取舍。


### Task 7: TTS 节点 adopt 与多组生命周期

**Files:** `app.py`、Aster 自有 `tts_multi/gateway.py`（如确需）、TTS 租约/网关相关测试。

- [x] RED：携带 placement 时只 adopt，不 acquire(default)；旧节点无能力不被中心选中。
- [x] RED：按 lease_id/group_id 管理并发引用，禁止单全局 `_TTS_LEASE` 串组；同组重授予保留 users。
- [x] RED：迟到 grant、短超时、同 token unblock、release 重试不回归；不按请求 release 组。
- [x] RED：voice_id 位置、worker/actual_gpus/模型心跳；组空闲+卸载核验后整组释放。
- [x] 最小实现并跑 TTS 全套聚焦，独立安全审查后提交。

**实测证据：** 提交 `b09f64d`、`5fde9e5`（Task 7 实现 + 一轮修复）、`75d6c90`（round2：拒绝信号、adapter_load 引用泄漏与 adopt 冲突孤儿回收）、`3147b62`、`6bf51be`（Task 7b：TTS 组 adopt 孤儿幂等复用与清理键贯穿，含非孤儿占用不新增孤儿存储用例）；`7eb45ac` 修正测试时序、`f475458` 显式启用 nemotron。任务 1–7 逐任务审查通过，任务 7 两轮复审及 7b 均 Spec ✅ / Approved，无开放 Critical/Important；聚焦 TTS 组三文件 75 passed；最终 HEAD `51e25a8` 完整 pytest 10 failed / 1333 passed / 570 subtests，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6），无新增。


### Task 8: IMG/VID 节点 adopt 与结果回源


**Files:** `app.py`、IMG/VID 转发/历史/文件测试。

- [x] RED：中心选择模型和组后节点 adopt，不二次 acquire；shape mismatch 未执行拒绝。
- [x] RED：现有 queue_sched 同模型插队/不抢占保持；单卡/多卡组与真实服务用卡一致。
- [x] RED：jobs、历史、图片、缩略图、编辑设计、视频任务/内容/批量操作按全局对象和 server 回源。
- [x] RED：共享 BFF 单驻留限制如实保留，不把账本并行冒充运行并行。
- [x] 实现并独立审查后提交。

**实测证据：** 提交 `e7aa03d`（组1 节点 adopt）、`24745b6`（组2 组卡与真实服务用卡一致）、`7fa8e83`（安全审查修复）、`568b9df`（组3 全局对象注册与 server 回源）、`e2ca171`（组4 模型心跳保留共享 BFF 单驻留限制）、`e03adf5`、`8686594`、`dad0898`（APP_VERSION 0.39.84）；审查 fix round 1（`d15a3af`、`df60034`）→ round 2（`f029357`）→ round 3（`11c82cb`）→ round 4（`2608c52`）全部通过，Spec ✅ / Approved，无开放 Critical/Important。首轮 Spec ❌ / Needs fixes（Critical 3、Important 6）的逐项修复与 I6 延后任务 10 的裁定见文末 Step 2 记录。`dad0898` 完整 pytest 10 failed / 1425 passed / 570 subtests；最终 HEAD `2608c52` 10 failed / 1433 passed / 570 subtests，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6），无新增；宽聚焦 18 文件 720 passed / 555 subtests；矩阵校验 228 行通过（新增登记 6 条路由）。延期 Minor 见文末。


### Task 9: ASR 节点 adopt 与历史权限


**Files:** `app.py`、ASR 转发/历史测试。

- [x] RED：adopt 后才加载/排队，禁止二次 acquire；cards=1 和 workers_map 不被误算为多卡。
- [x] RED：同步响应无需 job；历史、批量删除/清空按 owner/server 定位，普通用户不串数据。
- [x] RED：模型可用性、实际 GPU、队列与最老等待进入模型心跳；缺测不多机。
- [x] 实现并独立审查后提交。

**实测证据：** 提交 `a1c1f9c`（组1 ASR 节点 adopt、形状校验与组租约生命周期）、`d689a1b`（组2 ASR 历史 owner/server 权限隔离与同步响应无 job 映射）、`5ffefc0`（组3 ASR 模型级心跳如实上报可用性/实际 GPU/队列与最老等待）、`547510b`（history 节点身份未知 fail-closed 与真实释放核验测试）、`2b881a8`（部署就绪阻断4防御性修复）、`f8bd93c`（fix round 1：I1 server_id 持久化、I2 释放重入、I3 整池组卡限制与 Minor）、`c97a000`（APP_VERSION 0.39.85）。任务 9 首轮 Spec ❌（Important 3：I1 `server_id` 未生效、I2 释放重试 1h 后不重启/网关 idle 卸载不通知/让路不触发、I3 多卡配置 cards=1 单卡组被接受但网关整池加载跨组用卡）；fix round 1 复审 Spec ✅ / Approved，无 Critical/Important。HEAD `c97a000` 完整 pytest 10 failed / 1509 passed / 570 subtests，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6），无新增；矩阵 228 行通过。已知观察：`srv-70` 的 5 个 ASR 模型心跳 `available=false`（多卡配置 gpus[0,1] + 整池 fail-closed；任务 10 切换 ASR 路由前需改单卡配置或等外部网关支持按卡加载，否则 ASR 无候选）。


### Task 10: 替换静态路由并接入 OCR/PA 命名空间


**Files:** `app.py`、`tests/test_domain_routing.py`、`tests/test_cluster_observability.py`、`tests/test_interface_origin_matrix.py`、新建 OCR/PA 中心路由测试、`tools/interface_origin_matrix.py`、`docs/interface-origin-matrix.jsonl`。

- [x] RED：同一域两服务器自动候选；删除 domain_targets 读取和 DOMAIN_URL 被管理域回退，无配置/无能力不多机。
- [x] RED：`/ocr/mineru/*`→5555、`/paddleocr/layout-parsing`→VL/5562、`/paddleocr/ocr`→v6/5562；剥前缀且保留编码/query。
- [x] RED：MinerU 工作/轮询/下载/聚合/UI 分类与 JSON 契约一致；SSO/API Key，匿名 401，客户端伪造头剥离。
- [x] RED：Aster `/` 与 `/api/version` 不变；已发送失败不重复执行；旧直连不与 adopt 双轨。
- [x] 集成全部运行时并更新旧行为基线/矩阵；独立代码/安全审查后提交。

**实测证据：** 拣选后提交链 `36f9cae`（组1 删除 `domain_targets`/`DOMAIN_URL` 回退、受管域改中心放置候选）→ `6aded97`（组2 OCR/PA 命名空间路由/前缀剥离/放置转发）→ `7714f43`（组3 对象回源/任务聚合/鉴权/受信头测试）→ `3f79c82`（组4 失败不重放/not_admitted 重试/adopt 契约/旧直连阻断）→ `20e6569`（组5 历史共享元数据闭环/回填/矩阵更新/注册容量语义）→ `0ce00f1`（旧直连无头请求门控补齐）→ `488112a`（fix round1）→ `8f6aba9`（fix round2）→ `7937eb4`（fix round3）→ `391ab21`（fix round4）→ `1b7e225`（旧测试按 I4 更新）→ `8e34abf`（fix round5 多模型全部 distinct 模型按字典序真实受管放置 + `X-Aster-Extra-Placements` + 节点逐 placement adopt）→ `ca527c0`（帽点 breaker：extras 释放、同节点 Critical 约束、失败全量 abort、grant 绑定 2h/600s、pre-admit 标记）→ `f3dc299`（收尾 I-R6-1）→ `23078a4`（APP_VERSION 0.39.86）→ `bec7767`（根页面版本断言测试改用 `APP_VERSION`）。首轮 4 Critical（非 adopt 入口强放置挂起/租约泄漏、DOMAIN_OWNED 后 `not_admitted` 重放、ASR/OCR/PA 无候选挂 600s、TTS/视频数据亲和缺失）+ 7 Important；后续各轮 Critical/Important 均修复；最终第 8 次复审 Spec ✅ / Approved，无 Critical/Important。完整 pytest（`bec7767`）10 failed / 1621 passed / 580 subtests，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6），无新增；矩阵 244 行通过。最终延期 Minor 与上线前置见文末 0.39.86 记录。


### Task 11: 全量终审与维护窗口部署

**状态：** 三侧终审均通过；生产 0.39.87 已部署 50/71/70（2026-12-17 21:30；含 0.39.86 任务 10、Task 9b、Task 11 final fix、VID 禁用行修复与 `f3b079c` 域禁用校验；代码 HEAD `f3b079c`）；任务 10 业务路由已上线；OCR/PADDLEOCR 外部未接入（新命名空间按设计返回 503，不宣称 OCR/PA 多机上线）。部署与生产只读核验已完成；剩余：外部 OCR/PA/Agent 未接入（新命名空间 503，不宣称多机上线），71 IMG 的 moss/edit `cards=2` 是否改 1 待用户决定，及终审延期 Minor。维护窗口前置：相对 `c97a000` 的变更文件 `app.py`、`asr_multi/gateway.py`、`pgdb.py`、`placement.py`、`placement_runtime.py`、`tts_multi/gateway.py`、`tools/migrate_sqlite_pg.py`；重启 50 `imagehub-center`、71 `imagehub`+`tts-multi`、70 `imagehub`+`tts-multi`+`asr-multi`；`asr-multi` 端口按 `(model,gpu)` 固定 `per_card_max` 块（qwen GPU1 5754/5755、paraformer GPU1 5776 等）；部署前备份旧文件（`.bak-20261217-0.39.85-before-<提交短哈希>`）并保留回滚；openGauss 用只回滚探针核验 `jobs.owner`、`tts_audio.owner/server_id` 列与 `cluster_object_grants`、`cluster_legacy_grants` 等新表/索引（含 `idx_tts_audio_server_owner` 与既有 `asr_results.server_id` 等）DDL 幂等、零残留；窗口按 engage→3 次空闲→50→71→70→只读验收→verify→release。上线前置另需中心 ASR 配置（70 每卡 workers；如需 3 卡给 71 配 ASR 模型行）。

**Files:** `app.py` 版本、`README.md`、`NOTICE`、`docs/INDEX.md`、本计划及实际验收记录。

- [x] 主会话顺序合并聚焦与完整 pytest，对比 0.39.82 的 10 个既有失败，不得隐藏新增失败（`f3b079c`：10 failed / 1754 passed / 598 subtests，失败恰为既有基线）。
- [x] 独立全差异代码/安全/文档终审；所有 Critical/Important 修复并复验（代码/安全/文档三侧 Approved；文档终审、节点侧终核、中心侧复核均通过，无 Critical/Important）。
- [ ] 更新 0.39.86/0.39.87 NOTICE/README/docs，提交并 push。
- [x] 维护窗口部署 50→71→70，验证公开 version/models、三机哈希、迁移、现有配置/租约和健康（2026-12-17 21:28–21:31 已部署 0.39.87/`f3b079c`；三机 version=0.39.87，10 文件哈希一致，备份 `.bak-20261217-0.39.85-before-f3b079c`）。
- [x] 生产只读核验，不制造测试租约或业务数据；双节点功能在隔离集成测试验收，生产仅观察经批准的正常业务或自然流量，不加载无关模型（已核验心跳：70 ASR 10 组 + 71 ASR 5 组、70/71 TTS 各 12 模型全部 `available=true`；ASR 3 卡候选就绪；openGauss 列/表/索引核对通过，`cluster_legacy_grants` 懒创建属设计行为）。
- [ ] 按域记录实际上线范围；外部 OCR/PA/Agent 未交付部分明确留待外部，不冒充完成。同步三机文档。

---

## Step 1 核验记录与已知项（2026-12-17，HEAD `51e25a8`，已推送未部署）

- 独立核验确认 0.39.46 起既有问题：普通用户经 `/api/tts/gw` 可列/用他人 private 音色适配器（BFF 用网关服务 Key 转发，网关按 admin 判定）；本分支未扩大，生产现有适配器仅 fdspeech（public）；用户未指示本次修复，记为待办（报告 `.superpowers/sdd/2026-12-17-multi-server-placement/verify-p2-report.md`）。
- 本分支 Task 5 曾引入的 Host 头路径判定绕过（`Host: x/api/status` + 匿名 `GET /api/history`）已由 Task 5b R5 修复并有 10 条测试；P3 核验的路径编码差异不可利用（报告 `verify-p3-report.md`）。
- 既有文档与实现不一致（0.39.82 中心即不支持）：multipart 表单 apikey（`/v1/audio/transcriptions`、`/api/tts/voices/clone`、`/api/tts/clone`、`/api/tts/clone_job`）经中心原本就 401，而 `docs/ImageHub调用说明.md`、`index.html` 示例写成支持；本次不改实现，待后续修正文档或实现。
- 模型启用语义：标准行 `enabled` > `model_enabled` > 旧行含 gpus/workers 才启用，否则未配置不自动启用（`CLAUDE.md` 旧描述已过时，仅在此说明）。
- 尚未部署：生产仍为 0.39.82；部署待 70 OCR 心跳恢复（对方正在 70 部署 PADDLEOCR/MinerU 并保持该两域启用，用户指示不改其配置）与维护窗口。部署将一并带上 70/71 的 `index.html` 更新到 0.39.81+ 版本，以及 70/71 的 `tts_multi/workers/qwen3_tts_proxy_worker.py` 带上 0.39.70 网关回调信任边界改动。
- 已知待办：Task 10 才切换业务路由并登记/注入受信头；节点纵深（无身份无 Key 只放行只读）未做；外部 MinerU/PADDLEOCR/Agent 未接入；openGauss 新表已在 50 只回滚探针验证，生产首次建表待部署后观察日志；每来源 IP 口径沿用 ASGI client 地址（nginx XFF 信任链已核实）；网关 `main()` `--host` 默认 0.0.0.0 留待任务 10。

---

## Step 2 实测与已知项（2026-12-17，HEAD `2608c52`，已推送未部署）

- 任务 8 实现 IMG/VID 节点 adopt（只 adopt 不二次 acquire、形状不符未执行拒绝）、组卡与真实服务用卡一致（queue_sched 同模型插队/不抢占保持）、结果按全局对象注册与 server 回源、模型心跳如实保留共享 BFF 单驻留限制。
- 首轮独立审查 Spec ❌ / Needs fixes：Critical 3（C1 释放事件被复用使中心 release 从不发出、C2 孤儿条目不标 releasing、C3 `/api/edit` ComfyUI 未绑定组）；Important 6（I1 视频 placement 凭据落盘、I2 handoff 泄漏窗口、I3 Tela 池槽容器误并用、I4 重 adopt renewer/状态、I5 superseded 捷径不可达、I6 既有 `/api/history` 等未走共享元数据）。经 fix round 1（`d15a3af`、`df60034`）→ round 2（`f029357`）→ round 3（`11c82cb`）→ round 4（`2608c52`）全部通过：Spec ✅ / Approved，无开放 Critical/Important。
- I6 由主会话裁定延后到任务 10（生产在任务 10 前无 cluster_objects 历史数据，现在切换会让现有历史变空），已写入任务 10 上下文；Task 10 需一并处理历史接口与共享元数据。
- 测试证据：`dad0898` 完整 pytest 10 failed / 1425 passed / 570 subtests；最终 HEAD `2608c52` 10 failed / 1433 passed / 570 subtests，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6），无新增；宽聚焦 18 文件 720 passed / 555 subtests；矩阵校验 228 行通过（新增登记 6 条路由）。
- 延期 Minor：`ensure_comfy` restart 未递增停服代次；adopt 持释放锁做探测/中心 HTTP；bind 探测窗口外部崩溃短暂 resident（`release_ref` 兜底）；service owner pid 未核启动时间；历史接口与部分悬空对象索引等。
- 部署前状态（记录）：生产仍 0.39.82；Step 1（0.39.83）与 Step 2（0.39.84）均待维护窗口；后已由部署提交 `44edba4` 于 2026-12-17 上线，见下方部署记录。

---

## 0.39.84 生产部署记录（2026-12-17）

- 部署提交 `44edba4`（APP_VERSION 0.39.84，APP_BUILD 2026-12-17），包含整个 0.39.83（Step 1 任务 1–7 + 7b/5b 安全回补）以及 0.39.84（任务 8 IMG/VID 节点 adopt 与对象回源 + 审查 fix round 1–4 + 推送后安全审查修复 `5da4d16`/`44edba4`）。0.39.83 未单独部署，0.39.84 直接上线；任务 9 修复轮中（代码已推分支至 `f8bd93c`），未部署。
- 维护窗口（用户 14:47 确认“现在部署 0.39.84”）：14:47 `deploy_idle_gate.py engage --no-ocr-block`（drain `srv-d314847b`、`srv-70`；不阻断 OCR 直连端口，避免影响对方在 70 的 OCR/PA 测试），verify 连续 3 次空闲（active_forwards=0 active_leases=0 waiting=0）。14:47–14:50 按 50→71→70 落位：50 `/opt/Aster` 6 个文件（app.py、index.html、placement.py、placement_runtime.py、cluster_objects.py、forward_spool.py），71/70 `/opt/vLLM/imagehub` 8 个文件（上述 6 个 + `tts_multi/gateway.py` + `tts_multi/workers/qwen3_tts_proxy_worker.py`）；逐机 sha256sum 与 `44edba4` 清单一致；备份后缀 `.bak-20261217-0.39.82-before-44edba4`；重启 imagehub-center / imagehub + tts-multi，本机版本 0.39.84。一并带上 70/71 的 `index.html`（原 0.39.80 版本）与 `qwen3_tts_proxy_worker.py`（原 12-13 版本，缺 0.39.70 网关回调信任边界改动）两处既有漂移。
- 部署后只读核验：公开 `/api/version`=0.39.84、`/api/models`=200 且 7 个模型 enabled=true、ready=true；三机文件哈希复核一致；50 日志无 Traceback（70/71 各一条既有 `_node_bind_check` 的 `ss` 命令不存在警告，非本次引入）；70/71 OCR 5555 与 PADDLEOCR 5562 `/health`=200；71 config last_error 空 revision=11，70 last_error 空 revision=21。
- 部署后 verify：因对方在 70 跑 OCR 测试（queue=2）报 `heartbeat_busy:srv-70:OCR`、随后 IMG 也忙，未自动 release；14:55:52 另一个操作方从 50 本机 PATCH `/api/servers/srv-d314847b` 与 `srv-70` 清除 drain（业务恢复）；主会话停止等待脚本、复核三机哈希一致，并执行 `deploy_idle_gate.py release` 关闭状态文件（幂等；drain 已 false，无 OCR iptables 规则）。
- 最终态（只读）：闸门 reasons 仅剩 `server_not_drained:srv-d314847b`、`server_not_drained:srv-70`（正常非窗口态），active_forwards=0、active_leases=0、waiting=0、unresolved=0；71 与 70 全部域（含 OCR/PADDLEOCR）心跳 1.6–3.0s 新鲜、active/queue=0。
- 未制造测试租约/测试业务数据；未改 70/71 的启用配置；未部署任务 9 代码。部署脚本/状态目录 `/tmp/aster-deploy-step1`（临时，不入库）；窗口状态目录 `/tmp/aster-win-03984.B03cLq` 已清理。
- 边界：0.39.84 业务路由仍是 0.39.82 的静态路由（`domain_targets`），任务 10 才切换；本次上线不代表 OCR/PA/Agent 已接入多机调度。

---

## 0.39.85 生产部署记录（2026-12-17 15:02–15:04，部署提交 `c97a000`）

- 部署提交 `c97a000`（APP_VERSION 0.39.85，APP_BUILD 2026-12-17），包含任务 9（ASR 节点 adopt 与租约组生命周期、ASR 历史 owner/server 权限、ASR 模型级心跳、审查 fix round 1）与并入的“部署就绪阻断 4 防御性修复”（`_cluster_ensure` 形状 DDL 隔离、历史清理事务拆分、attempts 清理退避、release 清理限流）。
- 审查与测试：任务 9 首轮 Spec ❌（Important 3：I1 `server_id` 未生效、I2 释放重试 1h 后不重启/网关 idle 卸载不通知/让路不触发、I3 多卡配置 cards=1 单卡组被接受但网关整池加载跨组用卡）；fix round 1 复审 Spec ✅ / Approved，无 Critical/Important。HEAD `c97a000` 完整 pytest 10 failed / 1509 passed / 570 subtests，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6），无新增；矩阵 228 行通过。
- 部署文件集合 9 个：app.py、index.html、pgdb.py、placement.py、placement_runtime.py、cluster_objects.py、forward_spool.py（三机）；`tts_multi/gateway.py`、`tts_multi/workers/qwen3_tts_proxy_worker.py`（70/71）。`pgdb.py` 本次变更：`asr_results` 新列 `server_id` 与索引 `idx_asr_results_server_owner`（openGauss DDL 幂等 + SQLite `db()` 迁移同步 + `tools/migrate_sqlite_pg.py` 字段同步）。
- 维护窗口（状态目录 `/tmp/aster-win-03985.YWNVsI`，已清理）：engage `--no-ocr-block`（drain `srv-d314847b`、`srv-70`），部署前 verify 连续 3 次空闲；按 50→71→70 落位（逐机 sha256 与 `c97a000` 清单一致；备份后缀 `.bak-20261217-0.39.84-before-c97a000`；py_compile 与新模块导入检查通过；重启 imagehub-center / imagehub+tts-multi；本机版本均 0.39.85）；部署后 verify 连续 3 次空闲（active_forwards=0 active_leases=0 waiting=0）；release 恢复 drain=false 并删除状态文件。
- openGauss 迁移核验：部署前只回滚探针验证 `ADD COLUMN IF NOT EXISTS`（含重复）、`CREATE INDEX IF NOT EXISTS`（含重复）通过、临时 schema 零残留；部署前 `asr_results` 9 行无 `server_id` 列，部署后 `server_id` 列与索引存在、9 行旧行 `server_id` 为空（旧行按“仅管理员/本机管理员”旧行规则处理）。
- 部署后只读验收：公开 `/api/version`=0.39.85、`/api/models`=200 且 7 模型 enabled/ready=true；闸门 reasons 只剩正常 `server_not_drained:srv-d314847b`、`server_not_drained:srv-70`，active_forwards=0、active_leases=0、unresolved=0；71/70 全部域（含 OCR/PADDLEOCR）心跳 3.7–4.9s 新鲜、active/queue=0；70/71 日志仅有既有 `_node_bind_check` 的 `ss` 命令不存在警告，50 日志无 Traceback；节点配置 last_error 空（71 rev11、70 rev21）。
- 已知观察与待办：`srv-70` 的 5 个 ASR 模型心跳 `available=false`（因多卡配置 gpus[0,1] + 整池 fail-closed；任务 10 切换 ASR 路由前需把 ASR 模型改单卡配置或等外部网关支持按卡加载，否则 ASR 无候选）；业务路由仍是静态 `domain_targets`（任务 10 切换）；外部 OCR/PA/Agent 仍未接入中心多机调度（未宣称上线）。
- 未制造测试租约/测试业务数据；未改 70/71 启用配置。

---

## 任务 10（0.39.86）实现与审查记录（2026-12-17，HEAD `bec7767`；含于 0.39.87，已随 0.39.87 部署）

- 范围与关键行为：删除 `domain_targets` 与受管域 `DOMAIN_URL` 回退，按配置自动候选；节点对无 placement 头的旧直连在域有活跃 placement 占用时拒绝（legacy 门控）；仅节点真正支持 adopt 的提交/工作接口走中心放置 + 8 个受信头注入（注入在过滤循环后、客户端 `x-aster-*` 剥离）；多模型 TTS 全部 distinct 模型按字典序真实受管放置（同节点硬约束、`X-Aster-Extra-Placements` 中心注入、节点逐 placement adopt、失败安全撤销/释放）；确定性 pre-admit 错误保留原状态/detail，不转 `not_admitted`、不换组，中心安全撤销并释放新建组、内部头剥离；无候选/无能力快速 503（不挂 600s）；OCR/PA 命名空间 `/ocr/mineru/*`→5555、`/paddleocr/*`→VL/v6 5562，仅 work 路由 adopt，read/health/static 不建租约；历史接口共享元数据 owner 闭环与旧数据回填；在途 placement 计入组剩余容量 `remaining=ew-max(active,inflight)`。
- 提交链：`36f9cae` → `6aded97` → `7714f43` → `3f79c82` → `20e6569` → `0ce00f1` → `488112a` → `8f6aba9` → `7937eb4` → `391ab21` → `1b7e225` → `8e34abf` → `ca527c0` → `f3dc299` → `23078a4` → `bec7767`（含 7 轮修复、帽点 breaker 与收尾修复）。
- 审查与测试：首轮 4 Critical + 7 Important，后续各轮 Critical/Important 均修复，最终第 8 次复审 Spec ✅ / Approved，无 Critical/Important。完整 pytest（`bec7767`）10 failed / 1621 passed / 580 subtests，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6），无新增；矩阵 244 行通过（当时；最终 248 行见文末 final fix 记录）。
- 最终延期 Minor：剩余回归测试缺口（多入口 extras/auto_release 真实停组、双 server 分裂、base/busy 全量 abort、节点 500/门禁 401、grant disabled/drain/expiry/epoch、local grant 等）；状态字符串硬编码；schema 缓存 key 未含 PG DSN/ALTER 异常仍缓存；`_tts_release_ctx_tokens` 清理顺序；grant 未校验具体模型 enabled；保留口径（probe lora 默认 voxcpm2、历史 max_pages/5000 截断、流式 models 混合元素、`_tts_caller` 双轨、单条 job 15s）。
- 部署前状态与上线前置（后已随 0.39.87 部署）：当时生产 0.39.85，业务路由静态。任务 10 部署不得早于 Task 9b + 中心 ASR 配置（70 每卡 workers，如需 3 卡给 71 加 ASR 模型行，否则 ASR 无候选会快速 503）；OCR/PA 中心命名空间为新增接口，在外部 MinerU/PADDLEOCR/Agent 改造交付前返回明确 503，不宣称多机上线；需维护窗口按流程部署并验收（另见 `docs/ASR多卡按组运行与租约容量规则-2026-12-17.md`）。
- Task 9b（ASR 按卡分组运行）已派出实现者（基于 `bec7767`，未提交）；规则文档已登记 INDEX（提交 `3d3c895`）。

---

## Task 9b（0.39.87）实现与审查记录（2026-12-17，阶段代码 HEAD `3287009`；最终代码 HEAD `f3b079c` 含 Task 11 final fix、VID 禁用行修复与域禁用校验，已随 0.39.87 部署 50/71/70）

- 范围：0.39.87（`APP_VERSION=0.39.87`、`APP_BUILD=2026-12-17`）为 Task 9b ASR 按卡分组运行，包含 0.39.86 全部内容；后于 2026-12-17 21:30 部署 50/71/70（见文末部署记录）。
- 提交链（拣选后哈希）：`be2bcec`（组1 `asr_multi` 网关按卡分组加载/路由/卸载与并发隔离）→ `74f0732`（组2/3 BFF 单卡组绑定、组加载/组头转写、按组释放与组级心跳）→ `03b82d9`（组4 ASR 跨域让路按 GPU 冲突收敛）→ `d11870f`（组网关排队计入 `queue_limit`）→ `0925055`（fix round1：C1 配置变更旧组按托管端口卸载、历史组保留视图、`queue_idle` loading 守卫、I1–I10 及自动审查项）→ `97f3fbf`（回归修复：`_asr_has_occupancy_evidence` 无占用证据时网关不可达视为无占用，修复 `tts_arbiter` 4 用例）→ `50c3f47`（fix round2：C2 端口按 `(model,gpu)` 固定 `per_card_max` 块分配/不重叠/实际归属；I11 tri-state 卸载+正向 GPU 进程探针+deny-by-default；I12 `_KNOWN_GROUPS` 清理/缩容对账）→ `7314d4c`（版本 0.39.87）→ `3287009`（推送前安全收尾：legacy `_asr_release_for_image` 严格解析+统一 fail-closed 门控、进程探针仅进程退出可跳过/权限 fail-closed、models 严格解析、workers_map 规范化/越界重叠返回 `[]`）。
- 关键行为：ASR 单卡组按 GPU 独立组（如 GPU0 组 `workers=4` 容量 4）；前 N 并发复用同组，第 N+1 个中心才租下一张卡；不同 ASR 模型不同 GPU 可并发（按 GPU 冲突准入）；组级心跳 active/queue/oldest/loaded/actual_gpus/available 准确；跨域（图像/TTS）按目标 GPU 冲突只停冲突 ASR 组；网关固定 `(model,gpu)` 端口块导致 qwen GPU1（5754/5755）、paraformer GPU1（5776）等端口变化，部署 `asr-multi` 需维护窗口同步；legacy 无 placement 行为保持；网关不可达且无占用证据时需正向 GPU 进程探针确认无 ASR 进程才让路，否则 fail-closed。
- 审查与裁定：首轮 Spec ❌：Critical C1（配置变更旧组释放永久失败）+ Important I1–I10；fix round1 后 C2（端口按配置顺序漂移重叠）+ I11（占用证据只凭账本，网关不可达而 legacy worker 仍占卡时放行）+ I12（`_KNOWN_GROUPS` 不清理致缩容后心跳永久不可用）；fix round2 复审 Spec ✅ / Quality Approved，无 Critical/Important。推送前自动安全审查 4 项已收尾修复（`3287009`）。主会话裁定：I7——ASR 保留 `users==0` 即 stopping→卸载核验→release（用户明确“干完退租”，规则文档为验收依据；任务 7 TTS 同模式；设计 §4.3 该句对 ASR 单卡非驻留组不适用）。
- 测试证据（`3287009` 阶段）：完整 pytest 10 failed / 1678 passed / 580 subtests，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6），无新增；矩阵 244 行通过（当时；最终 248 行见文末）。
- 延期 Minor：成功分支 mark_unloaded/rearm 异常仅 log；`/proc` 扫描依赖 `PF_KTHREAD` 识别内核线程、`/proc` 不可读会 fail-closed 阻塞让路（保守）；`_group_ports_for_scope` 同卡配置变化并发越界理论多停；GPU≥2 固定块可能越界返回 `[]`；`_KNOWN_GROUPS` LRU/256；`_asr_group_queue_idle` 前缀保守误判；`models()` GET 触发 reconcile 读副作用；`/proc` environ 路径缺独立单测；端口块变更部署说明。
- 部署状态：0.39.87 已部署 50/71/70（2026-12-17 21:30）；71 ASR/TTS 已受管、71 `asr-multi` 已启用（127.0.0.1:5577），70+71 ASR 3 卡候选就绪；任务 10 路由已上线；OCR/PA 外部未接入，新命名空间返回 503，不宣称 OCR/PA 多机上线。

---

## Task 11 终审与 final fix 记录（0.39.87 内容扩展，最终代码 HEAD `f3b079c`，已随 0.39.87 部署）

- 代码提交链（拣选后）：`3287009` → 文档 `91d3bd4`/`f810513`/`e0db31e` → final fix 提交 `a2b1bc6`、`35d0991`、`f536d5e`、`3df76e7`、`ee07c66`、`ed58e0a`、`d62fb6f`、`feaa6c4`、`5148f96`、`7eb7cfe`、`1a2c9aa`、`f39a246`、`70f19d2`、`551b769`、`33274e8`、`8037eca`、`4f1abf9`、`898ef7d`（+ 测试隔离 `8dca2fa`）→ 终核 R1 `5598790` → VID 禁用行修复 `3c7e1ea`（原 `7b1e5ad`）→ 域禁用校验修复 `f3b079c`。
- VID 禁用行修复（`3c7e1ea`，原 `7b1e5ad`）：修复 VID 域取消启用 h3ray（enabled=false）后保存仍提示需要双卡——前后端（`index.html` `srvDrawerValidate`、`app.py` `_clean_img_models`/`_clean_cluster_models`）现在只在模型行 `enabled!==false` 时校验 h3ray 正好 2 卡 / h3v 1~2 / k6 1~4 及受管 GPU 范围；明确禁用的行放宽数量/范围校验但仍规范化并保留 enabled=false；启用行与旧无 enabled 行严格校验不变。经 review-task10 独立审查 Approved（无 Critical/Important）。
- 域禁用校验修复（`f3b079c`）：前端 `srvDrawerValidate` 在非 OCR/PA 域 `enabled!==true` 时直接跳过模型表/卡数校验（域整体未勾选时即使旧 dirty 模型行也不会再被「必须正好选择 2 张 GPU / 无模型表」阻断），并补充 2 个前端行为测试。独立审查（review-vid-guard）进行中；主会话复核与测试通过（`tests/test_cluster_config_ocr_ui.py` 31 passed）。版本为 0.39.87，包含 0.39.86 全部内容；已随 0.39.87 部署 50/71/70（见文末部署记录，部署提交 `f3b079c`）。
- 终审结果：**三侧终审均通过**——文档终审 Approved、节点侧终核 Approved、中心侧复核 Approved（无 Critical/Important）；VID 禁用行修复经 review-task10 独立审查 Approved（无 Critical/Important）；中心侧原剩 FC1 legacy grant 无续期已由 `5598790` 修复（新增 `/api/cluster/objects/register-legacy/renew|revoke`，节点在途 compare/design async 后台周期续期、终态 revoke、重启标记 interrupted；节点 `/api/cluster/lease/renew` 联动 placement/grant 续期；TTS 异步宽限与 6h 任务期一致）并复核通过。最终代码 HEAD `f3b079c`；文档提交 `eb15990`、`d34b0ae` 等；最终完整 pytest（`f3b079c`）10 failed / 1754 passed / 598 subtests（既有基线 10：library_perf 2、tts_bff 2、tts_history 6）、矩阵 248 行（BFF 205）、openGauss 只回滚探针通过。
- final fix 主要内容：FC1——`/api/compare` 与 `/v1/design/async` 结果注册共享对象（含 legacy 注册路径、中心签发短期 grant、队列满回滚），legacy grant 周期续期/终态清理（见上）。FN1——TTS 主组/额外组 `users==0` 即停止放置并整组释放（与 ASR I7 一致）；FN2——配置禁用/删行/移除 GPU/修改形状后旧 IMG/VID/TTS 组按停止放置→在途归零→卸载核验→整组释放退出，TTS 网关旧 scope 仍可按已记录端口卸载。FI2——非 TTS 已 adopt 长请求（edit/design/OCR/PA）placement 续期/占用保留与有界 grant 回落（不再 600s 强制过期丢结果）。FI1——ComfyUI-only flux2klein/nemotron 纳入 IMG 域受管模型与候选。FI3——节点白名单放行 `/api/edit/model`、`/api/edit/ready`；FI4——中心显式排除 local 候选/转发（防本机 Agent 回环）。FI5——TTS 批量下载流式落盘合并、明确 502/限制失败、临时目录与解压/条目/预算有界。FI6/FI7——跨域让路按目标 GPU 冲突收敛（只停/等冲突卡组或 legacy worker、不误停无关组、卸载返回值检查 fail-closed、arbiter 后复核）；legacy 本地 qwen worker 停止/核验覆盖。FI8——`tts_audio` 增加 `server_id`（pgdb ALTER + SQLite 迁移 + 回填/回退规则），共享 DB 下 TTS 历史列表/删除/批量/清空按节点/server_id 隔离。FI9——TTS batch clone `ref_audio` 目录按音色 owner/public 校验。FI10——接口矩阵更新（248 行，bff 205）与真实 placement/owner/server_id/fanout 实现一致。FI11——qwen TTS 心跳 `available` 严格校验 specs/workers/gpus 形状。其他——新表 `cluster_object_grants`、`cluster_legacy_grants`（openGauss/SQLite 兼容 DDL，只回滚探针已通过）；TTS 关键路径非归属进程探针、空 models fail-closed、arbiter 内组标记等安全收尾。
- 测试与迁移证据：主会话最终完整 pytest（`f3b079c`）10 failed / 1754 passed / 598 subtests，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6；比 `3c7e1ea` 多 2 个新前端测试）；`tests/test_cluster_config_ocr_ui.py` 31 passed；矩阵 248 行（BFF 205）通过；`py_compile` 通过；openGauss 只回滚探针（新表/新列/索引/幂等/唯一冲突回滚）全部通过零残留。数据库迁移新增：`cluster_object_grants`、`cluster_legacy_grants` 表及索引、`tts_audio.server_id` 列与 `idx_tts_audio_server_owner`（另有既有 `asr_results.server_id`、`cluster_objects`、`cluster_lease_shapes`、`cluster_placement_attempts`）。
- 终审延期 Minor：节点侧（`_img_group_release_svc` `release_reason`、TTS 网关 `_KNOWN_GROUPS` 仅内存重启丢旧 scope、`_tts_stop_local_workers_for_gpus` markers 与 legacy ASR 503 边缘、`_unload_asr` 空 models `{}`、TTS 直连 group token 与对象注册竞态、gpus 释放最终组 mark 在 arbiter 外、同 uid 空 argv fail-closed）；中心侧复核残留有界/延期 Minor：legacy grant `not_after` 默认 24h 可调、TTS FINISHED 记录仍受全局 4096 终态上限、续期网络失败日志刷 warning、schema 缓存 key 未含 DSN/ALTER 异常缓存、guard 同步 DB、`_node_gate` 未自剥 `X-Aster-*`。

---

## 0.39.87 生产部署记录（2026-12-17 21:28–21:31，部署提交 `f3b079c`）

- 部署提交/代码 HEAD `f3b079c`（`APP_VERSION=0.39.87`、`APP_BUILD=2026-12-17`），含 0.39.86 任务 10、Task 9b、Task 11 final fix、`3c7e1ea` VID 禁用行修复与 `f3b079c` 域禁用校验；0.39.86 未单独部署，已随 0.39.87 上线。
- 前置配置：71 `managed` 已在中心勾选保存（中心 rev14，21:25:35 节点 71 应用 epoch `ea794498d144` rev14）：71 ASR 5 模型 `gpus:[0]`、`workers_map {"0":2/8/8/8/3}`、`cards:1`、fallback paraformer-zh；71 TTS 12 模型 `gpus:[0]`、`tts_gpu_workers {"0":1}`、fallback moss-vg；71 IMG 6 模型（qwen `enabled=false`；zimage/h3/h3t `cards=1`；moss/edit `cards=2` 仅 `gpus[0]`，不会成为 0.39.87 组候选，待用户另决定是否改 `cards=1`）；71 VID `enabled=false`；OCR/PADDLEOCR `enabled=true`。71 `asr-multi` 21:28 复制 70 服务文件并 enable/start，监听 `127.0.0.1:5577`，21:30 随 0.39.87 重启。
- 维护窗口：`deploy_idle_gate.py engage --no-ocr-block` → verify 三次空闲 → 50→71→70 install/restart/verify → 部署后 verify 三次空闲 → release；状态目录 `/tmp/aster-win-03987.6zmSfX`。
- 部署文件/备份：50 `/opt/Aster` 6 文件落位（`forward_spool.py` 跳过）；71/70 `/opt/vLLM/imagehub` 上述 7 + `tts_multi/gateway.py` + `asr_multi/gateway.py` 落位（`qwen3_tts_proxy_worker.py` 跳过），10 文件哈希一致，各服务 active、版本 0.39.87；备份后缀 `.bak-20261217-0.39.85-before-f3b079c`（50：6 个文件；71/70：8 个文件）。
- 验收：三机 `/api/version=0.39.87`；70 ASR 10 组（GPU0/1 × 5 模型）与 71 ASR 5 组（GPU0）全部 `available=true`，70+71 TTS 各 12 模型全部 `available=true`，ASR 3 卡候选就绪；openGauss 列/表/索引核对通过，`cluster_legacy_grants` 懒创建属设计行为；50 旧 IMG 历史回填多节点保护警告非致命。
- 测试：`f3b079c` 完整 pytest 10 failed / 1754 passed / 598 subtests（既有基线）；`tests/test_cluster_config_ocr_ui.py` 31 passed；矩阵 248 行（BFF 205）。
- 边界：未动 23/34/GPU2/3/managed_gpus；未改 `agent.py`；OCR/PADDLEOCR 外部 MinerU/PADDLEOCR/Agent 未接入，新命名空间返回 503，不宣称 OCR/PA 多机上线。

---

## 0.39.88 生产部署记录（2026-12-17）

- 部署提交/代码 HEAD `7338f2f`（`APP_VERSION=0.39.88`、`APP_BUILD=2026-12-17`）：域组释放核验仅判定本域残留进程——`_asr_group_release_verified` 按 ASR worker 标记、`_tts_gpu_release_verified` 按 TTS 标记、IMG `_img_group_gpus_clear` 按 IMG/VID 服务 argv 标记判定；同卡常驻外部 MinerU/PaddleOCR/ComfyUI 不再误阻塞本域组释放；`nvidia-smi` 不可用/argv 不可读/为空/标记异常 fail-closed。
- 部署与验证：维护窗口 50→71→70 仅 `app.py` 落位（备份 `.bak-20261217-0.39.87-before-7338f2f`）→ 重启 `imagehub`/`tts-multi`/`asr-multi`；三机 `/api/version=0.39.88`；ASR 多任务实测 3 卡分配（71 GPU0 + 70 GPU0/1）、结束后 `LEASES_AFTER=[]` 干完退租恢复。
- 测试与已知项：完整 pytest（`7338f2f`）10 failed / 1755 passed / 598 subtests（既有基线）；71 `/opt/vLLM/asr/.venv` `huggingface-hub==0.32.0` 不满足 transformers `>=0.34,<1.0` 导致 qwen3-asr worker ImportError/503（待补依赖）；70 外部 ComfyUI 与 MinerU/PaddleOCR 共用 GPU，0.39.88 仅修复释放核验不误判。
- 状态：0.39.88 已部署 50/71/70；以下后续计划尚未实施/未部署新代码。

---

## Task 12 规划：IMG/VID/TTS 统一按组租卡与 71 依赖补齐（用户已确认，待实施/实施中；2026-12-17）

**Files（预计）:** `app.py`、`index.html`、`placement.py`、`placement_runtime.py`、`tts_multi/gateway.py`、相关 tests/docs；71 运维持久化依赖补齐（只读复制/venv 升级），不改 70、不改外部 MinerU/PADDLEOCR/Agent。

**规则文档:** `docs/IMG-VID-TTS按组租卡运行规则-2026-12-17.md`（已登记 `docs/INDEX.md`）。

**用户已确认口径:**

1. 所有 IMG/VID/TTS 模型按组租卡：同模型可在不同 GPU 并行不同组；一个任务只租一个组；组内容量按 `workers_map`/`concurrency`；超容量中心租下一组；干完退租（`users==0` 停止本组→卸载核验→整组 release）。
2. 多卡模型 `cards>1` 必须整组租同一服务器多卡（qwen/moss/edit/h3ray `cards=2`）；缺卡无候选；71 单卡不候选。
3. 71 不运行 ComfyUI：移除/禁用 `flux2klein`/`nemotron`（中心 71 IMG `model_enabled=false`，中心 IMG `models` 表本来也无它们）；不补 ComfyUI 依赖。
4. 71 IMG/VID 依赖补齐：从 70 只读复制 `/opt/sd.cpp`、Docker 镜像 `tela:0.5.18*`/`raylight:2x3090`；71 已有 zimage/kandinsky6/tela-models 权重与 `tools` 脚本；同时修复 71 `/opt/vLLM/asr/.venv` `huggingface-hub` 0.32.0→0.34.4。
5. 71 最终运行范围：IMG `zimage`/`h3`/`h3t`（`cards=1`）；VID `h3v`/`k6`（`cards=1`；`h3ray` `cards=2` 不候选）；TTS 12 模型（原生无 Docker）；ASR 5 模型；OCR/PADDLEOCR 保持；qwen/moss/edit 在 71 单卡不候选。

**状态：已实现并随 0.39.89–0.39.93 部署 50/71/70（2026-12-18 00:15–01:15，最终代码 HEAD `1cc9069`）；独立复审 Approved；主要真实节点验收已通过，剩余待验项见规则文档 §3.3/§8（详见下方“Task 12 实现与部署记录”及“Task 12 真实节点验收记录”）**

- [x] Task 12A（71 清理与依赖补齐）：中心 71 IMG 禁用 `flux2klein`/`nemotron`（`model_enabled=false`，rev17）；只读复制 `/opt/sd.cpp`、`tela:0.5.18*`、`raylight:2x3090`；核对 zimage/kandinsky6/tela-models/raylight-models 权重与 `tools` 脚本；71 ASR venv `huggingface-hub==0.34.4`、`numpy 2.2.6`、`soundfile 0.13.1`、`hf-xet 1.8.2`，`qwen_asr`/worker 导入通过（`asr-multi` 重启后生效）；71 IMG/VID 配置校正（zimage/h3/h3t、h3v/k6 cards=1；qwen/moss/edit、h3ray cards=2 不候选）；未安装 ComfyUI。**实测通过：71 zimage/h3/h3t、h3v/k6 与 ASR 5 模型全部真实转写 200（h3 34G 单卡 141.2s 显存风险解除；qwen3-asr 13.9s、paraformer-zh 54.5s、sensevoice-small 51.5s、whisper-large-v3-turbo 41.4s、granite-speech-4.1-2b 16.9s）。**
- [x] Task 12B（IMG/VID 按组并行与干完退租）：0.39.89 实现实例键 `svc@g1,g2`/动态端口 16000–16099/容器与 pidfile/日志/健康按实例隔离、按 GPU 驱逐与 `inst_stopping` 跨域 busy、池槽/容器隔离、`queue_sched` 组目标 `direct:<model>:<gid>`、组级心跳；`_img_group_release_ref` 按 `users==0` 停止本组→卸载核验→整组 release（不再保留 resident 组）；0.39.90 修 `direct_only` 模型被 `backend=comfy` 心跳过滤；0.39.91–0.39.93 修 Docker 28 容器身份 IP、基础键直连端口归属、容器健康身份 fail-closed；70/71 `settings.json` `backend` 改 `direct`。**实测通过：70 h3t 动态容器 2 并发（GPU0/GPU1 独立容器）、70 h3ray 双卡整组、71 zimage/h3/h3t/h3v/k6；待验：跨 70/71 同模型并行、跨域并发组合、base 真实重启接管。**
- [ ] Task 12C（TTS 同模型多组/容量验证）：验证 12 模型组容量、同模型多组隔离、网关 group scope 卸载/核验/`users==0` 释放、组级心跳；发现问题修复。**部分验收：70 TTS `qwen3-tts` 2 并发双组已通过（先完成组释放另一组继续，最终 `leases=[]`）；其余 11 模型多组/容量复用待验。**
- [x] Task 12D（审查/部署）：独立审查（干完退租与多实例均最终 Approved）、维护窗口部署 0.39.89–0.39.93 与 `backend=direct` 切换、只读心跳验收（71 IMG 3/VID 2、70 IMG 13/VID 5 全 `available=true`）与主要真实节点验收均完成；`1cc9069` 聚焦 276 passed / 16 subtests，完整 pytest `10 failed / 1873 passed / 598 subtests`（失败恰为既有基线 library_perf 2、tts_bff 2、tts_history 6；相对 `a8a1ee8` 的 1870 passed 新增 3 个通过用例）；**规则文档 §8 剩余待验项待逐项勾选。**

**与现有计划的关系：** 任务 1–11/0.39.88 历史记录保持不变；§4.3 通用“请求结束不自动 release”对 IMG/VID/TTS 按组租卡组以用户确认的“干完退租”口径与规则文档为准（与 ASR I7/TTS FN1 一致）。

---

### Task 12 实现与部署记录（2026-12-18，0.39.89/0.39.90，最终代码 HEAD `a8a1ee8`）

- **代码提交链**：干完退租 `88d0a73`（IMG/VID 组 `users==0` 停本组资源核验后整组释放）→ `3e154d2`（停止 TOCTOU/探针失败卡死/状态保留）→ `7246274`（池槽占用/快路径保护/共享端口归属）→ `6a29d39`（ComfyUI 探测/停止确认与 ALREADY pidfile 身份 fail-closed）→ `2016008`（池槽兄弟槽过度 BUSY/共享池残留/共享端口健康归属）；多实例 `0d214ff`（同模型多 GPU 组并行/实例键/动态实例/按 GPU 驱逐/队列组目标/池槽/心跳）→ `ed14bd3`（多实例测试污染与心跳/DB 竞态修复）→ `53c280e`（C1 动态端口专用段 16000–16099+监听归属、C2 同实例在途保护、自动安全 4 项、I1–I5）→ `d75b4a8`（bind 回滚/容器未知 fail-closed/全 base 接管/驱逐锁外探测、Minor）→ `813d731`（`inst_stopping` 跨域 busy、Minor 1–6）→ `9bbd24e`（版本 0.39.89）→ `a8a1ee8`（0.39.90 热修：`direct_only` 模型 h3t/h3v/h3ray/k6 不受节点 `backend=comfy` 心跳过滤影响；此前 0.39.89 部署后发现 70/71 `direct_only` 心跳被误过滤，已热修）。
- **关键实现**：实例键 `svc@g1,g2` 与实例定义注册表，动态端口 16000–16099（屏蔽 5500–6200、监听归属校验）、pidfile/日志/容器名/健康状态按实例隔离，基础键/legacy 兼容；`_adopt_dynamic_running_instances` 重启接管；`acquire_model` 按 GPU 冲突收敛、同卡跨模型等待在途归零后驱逐、多卡整组保持；`_img_group_bind_ctx`/释放/停止保护按实例键隔离；组停止只停本实例容器/进程/槽位，共享 5568 端口/ComfyUI 探测停止 fail-closed；`queue_sched` 组目标 `direct:<model>:<gid>` 并行准入与容量并发；心跳按组统计 active/queue/oldest/loaded/actual_gpus；`inst_stopping` 计入跨域 busy。
- **审查**：干完退租 `88d0a73`→`2016008` 经多轮复审最终 Approved；多实例 `0d214ff`→…→`813d731` 经 4 轮复审最终 Approved（`/tmp/re4-review-img-multigroup.md`），自动安全审查各项已处理。剩余非阻塞 Minor：release 锁长持、损坏 pidfile 需人工清理、`_stop_comfy_impl` 重复探测、动态 store 性能、queue 冲突公平性等。
- **测试证据**：完整 pytest（`813d731` 及 `a8a1ee8`）均 `10 failed / 1870 passed / 598 subtests`，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6）；聚焦 268 passed / 132 subtests；`py_compile` 通过。
- **71 依赖补齐与配置清理（已完成）**：从 70 只读复制 `/opt/sd.cpp`（1.4G，`sd-server` SHA-256 前缀 `ce7efc76…` 与 70 一致）；加载 Docker 镜像 `tela:0.5.18-ffmpeg`/`tela:0.5.18`/`raylight:2x3090`（ID 前缀 `3d162bee`/`2a2d521c`/`4e4293b5` 与 70 一致）；未复制 ComfyUI-only 依赖；71 原有 zimage/kandinsky6/tela-models/raylight-models 权重与 `tools` 脚本核对一致；71 `/opt/vLLM/asr/.venv` 修复为 `huggingface-hub 0.34.4`、`numpy 2.2.6`、`soundfile 0.13.1`（及 `hf-xet 1.8.2`），`qwen_asr`/worker 导入通过，0.39.89 部署重启 `asr-multi` 后生效；中心 71 IMG `model_enabled` `flux2klein`/`nemotron=false`（rev17），71 心跳仅 h3/h3t/zimage，VID 心跳 h3v/k6（h3ray disabled）；71 缺 `/opt/tela-cache`（首次 docker run 自动创建）。
- **维护窗口部署**：0.39.89 状态目录 `/tmp/aster-win-03989.xBqkBi`（已 release 删除状态文件）；50/71/70 落位 `app.py`、`queue_sched.py`、`tts_multi/gateway.py`（50 无 tts），备份 `.bak-20261218-0.39.88-before-9bbd24e`；重启 `imagehub-center`，71/70 重启 `imagehub`/`tts-multi`/`asr-multi`；三机 `/api/version=0.39.89`、哈希一致，日志 Traceback 仅既有 `ss` 警告。0.39.90 状态目录 `/tmp/aster-win-03990.jBqyIL`（已 release 删除状态文件）；仅 `app.py` 落位三机，备份 `.bak-20261218-0.39.89-before-a8a1ee8`；三机 `/api/version=0.39.90`，11/11/8 文件哈希一致；`imagehub-center` Traceback 0，节点 imagehub 仅既有 `ss` 警告 2 行。
- **部署后只读验收（0.39.90）**：心跳新鲜（2–3s）全部 `available=true` 无 false：71 IMG 3（h3、h3t、zimage）、VID 2（h3v、k6）、ASR 5、TTS 12；70 IMG 5（flux2klein、nemotron、qwen、h3t×2）、VID 5（h3ray/h3v/k6 等）、ASR 10、TTS 24；`leases=[]` 无租约。注：70 节点 `settings.backend=comfy`，非 `direct_only` 的 zimage/moss/edit/h3 单卡（`cards=1`）组在心跳中被过滤（设计行为；如需 70 暴露需把 `backend` 改 `direct` 或调整 cards/配置）；71 `backend=comfy` 但可见卡 `[0]` 与 zimage/h3/h3t 单卡组一致故 3 组可见。
- **边界与待实测**：真实节点动态容器（h3t/h3ray）多组启动/停止/重启接管、71 单卡 h3（约 34G 权重）/h3t（约 26G 权重）显存可行性、TTS 多组端到端、跨域释放仍待实测验收；不宣称全部业务多机上线（OCR/PADDLEOCR 外部契约未接入仍 503）。

---

### Task 12 补充：0.39.91–0.39.93 修复、backend=direct 与真实节点验收记录（2026-12-18 00:30–01:15）

- **版本/提交**：`990603b`（0.39.91）、`34c837b`（0.39.92）、`1cc9069`（0.39.93，代码 HEAD），已部署 50/71/70（`APP_VERSION=0.39.93`、`APP_BUILD=2026-12-17`）。
- **修复内容**：
  - 0.39.91 `990603b`：Docker 28 容器身份 IP 修复——`_docker_container_identity` 改用 `NetworkSettings.Networks` 枚举 IP（Docker 28 无顶层 `IPAddress`），修复 h3t/h3v/h3ray 容器服务 `start_service` 永久等待就绪超时（实测 71 h3t 曾超时 6min 卡租约，已清理）；补测试。
  - 0.39.92 `34c837b`：基础键直连服务 `svc_alive` 增加端口监听归属校验，避免 71 外部 `laya-serve` 占用 5560 被误判为 edit 存活（曾导致 71 启动时错误“接管 edit”、视频/驱逐报“停止冲突图像实例 edit 未确认”）；补测试。
  - 0.39.93 `1cc9069`：容器服务 `svc_alive` 要求 `_docker_container_identity` 成功（运行 + 端口映射），身份未知 fail-closed（自动安全审查收尾）；补测试。
- **节点配置**：70/71 本地 `settings.json` `backend` 由 `comfy` 改为 `direct`（备份 `/opt/vLLM/imagehub/settings.json.bak-20261218-before-backend-direct`，维护窗口目录 `/tmp/aster-win-backend.PYDoMR`，仅重启 71/70 `imagehub`）；目的：71 不运行 ComfyUI、direct 服务按组卡直接执行，70 的单卡（`cards=1`）组重新进入心跳/候选。变更后心跳：71 IMG 3（h3/h3t/zimage）/VID 2（h3v/k6）；70 IMG 13 组（edit×2、h3×2、h3t×2、moss×2、zimage×2、qwen、flux2klein、nemotron）/VID 5 组（h3ray、h3v×2、k6×2），全部 `available=true`。
- **维护窗口部署**（均 engage→verify 3 次空闲→部署→verify 3 次空闲→release）：0.39.91 目录 `/tmp/aster-win-03991.Zk1Hn5`（已 release 删除 state），仅 `app.py` 落位 50/71/70，备份 `.bak-20261218-0.39.90-before-990603b`，三机版本 0.39.91；0.39.92 目录 `/tmp/aster-win-03992.RqCXmo`，仅 `app.py`，备份 `.bak-20261218-0.39.91-before-34c837b`，三机版本 0.39.92；0.39.93 目录 `/tmp/aster-win-03993.muwy42`，仅 `app.py`，备份 `.bak-20261218-0.39.92-before-1cc9069`，三机版本 0.39.93。
- **真实节点验收**（均经中心 placement，测试后清理历史/视频/图片输出，最终 `lease=[]`）：
  - 71 IMG：`zimage` 512x512 HTTP 200 24.5s；`h3`（sd.cpp 单卡，约 34G 权重）512x512 200 141.2s（实际可加载/推理，显存风险解除）；`h3t`（Tela）512x512 200 7.1s（首次因 Docker 28 IP bug 卡 6min，0.39.91 修复后通过）；VID `h3v`（Tela）480x480 1s 200 16.6s；VID `k6` 480x480 1s 200 33.4s。均观测组租约（如 grp-6ceb6d/077156/6580ab/259c85/e215d4），完成后清空。
  - 71 ASR：5 模型全部真实转写 HTTP 200（drain `srv-70` 定向 71 GPU0）——`qwen3-asr-1.7b` 13.9s（grp-74ef8b，workers=2）、`paraformer-zh` 54.5s（grp-726601，workers=8）、`sensevoice-small` 51.5s（grp-f227f6，workers=8）、`whisper-large-v3-turbo` 41.4s（grp-a9b6ff，workers=8）、`granite-speech-4.1-2b` 16.9s（grp-bdad5d，workers=3）；各租约完成后清空，最终 `leases=[]`，`asr_results` 测试行清理恢复 8 行（`jobs`=15、`tts_audio`=116）。
  - 70 TTS：`qwen3-tts` 2 并发（`store=false`）同时租 GPU0/GPU1 两组（grp-93d8ba、grp-9f2510，各 `workers=1`），两请求均 200（24.6s/35.3s），先完成组释放后另一组继续，最终 `leases=[]`。
  - 70 IMG `h3t` 动态容器 2 并发：`imagehub-h3t-g0`（GPU0 端口 16037）与 `imagehub-h3t-g1`（GPU1 端口 16015）独立动态容器，两请求均 200（24.8s/25.7s），两组租约并行后清空，容器自动移除。
  - 70 VID `h3ray` 双卡整组：`raylight-h3` 容器 GPU(0,1) 整组，480x480 1s 视频 200 181.8s，完成后租约清空、容器移除。
  - 71 同卡跨域互斥：drain `srv-70` 后在 71 GPU0 并发发起 IMG `zimage` 与 ASR `qwen3-asr-1.7b`；中心先授 IMG 组 grp-6ceb6d，IMG 200（23.3s）并释放后，再授 ASR 组 grp-74ef8b，ASR 200（38.7s），最终 `leases=[]`；测试图片与 `asr_results` 行已清理（`asr_results` 恢复 8、`jobs`=15、`tts_audio`=116，无残留）。
  - 70 base 服务重启接管：unit 测试覆盖；真实 `systemctl restart imagehub` 会停止 cgroup 内子服务，重启后无运行中服务可接管，未形成真实接管场景；动态/base 实例重启接管由单元测试覆盖（如实记录）。
- **测试与剩余项**：`1cc9069` 聚焦 276 passed / 16 subtests；完整 pytest `10 failed / 1873 passed / 598 subtests`（失败恰为既有基线 library_perf 2、tts_bff 2、tts_history 6；相对 `a8a1ee8` 的 1870 passed 新增 3 个通过用例）。跨域互斥（71 同卡 IMG↔ASR）与 71 ASR 5 模型全部真实转写已通过；待验/剩余：TTS 其余 11 模型多组/容量复用、跨 70/71 同模型并行、其它域跨域组合、base 真实重启接管（未形成，动态/base 单测覆盖）；动态 store 性能/损坏 pidfile 人工清理等非阻塞 Minor 保留；OCR/PADDLEOCR 外部契约未接入仍 503。最终生产版本 0.39.93（三机）；本记录文档 HEAD 后补。
