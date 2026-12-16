# Aster 多服务器模型级放置实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development。逐任务 RED→GREEN、提交和独立审查；团队不得并行修改同一文件，完整 pytest 仅主会话顺序执行。

**Goal:** 删除静态 domain_targets，完成同域多机模型级自动候选、动态分流、中心等待、不可变组预分配与节点 adopt，并为 OCR/PA 提供中心业务入口和外部实施契约。

**Architecture:** 纯函数 `placement.py` 负责有效形状/组/候选打分；`placement_runtime.py` 负责放置状态、等待、预分配和 adopt；`cluster_objects.py` 负责全局对象与节点定位；`forward_spool.py` 负责有界请求暂存。`app.py` 只编排现有租约、节点 BFF、转发和 API。OCR/PA/Agent 外部代码不修改。

**Tech Stack:** Python 3.12、FastAPI/Starlette、pytest、SQLite/openGauss、原生 JavaScript、标准库 asyncio/tempfile。

**Spec:** `docs/superpowers/specs/2026-12-17-multi-server-placement-design.md`；外部契约 `docs/OCR-PADDLEOCR中心多机接入改造要求-2026-12-17.md`。

## Global Constraints

- 版本 0.39.83；同域多机有效配置必须自动候选，不写死 70/71、不固定分流比例、不保留 domain_targets 偏好或 DOMAIN_URL 被管理域单机兜底。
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

- [ ] 删除当前目标中的 domain_targets、固定70/71、中心无模型知识和 OCR/PA 直连排除；历史记录明确标旧。
- [ ] 保留 0.39.82 不可变组规则并纠正其实施/部署状态；新增多机设计/外部契约链接。
- [ ] JSON 逐条登记 MinerU/PA 的 method/path/domain/model/kind/target_port/auth/object_kind，覆盖 work/read/aggregate/static/health/delete。
- [ ] 写测试验证 JSON 可解析及字段/路径/model 映射完整；app 实际路由逐条对齐测试在 Task 10 扩展，Task 1 不保留红测试。独立文档审查后提交。

### Task 2: 统一模型 enabled 与有效不可变组形状

**Files:** `app.py`、`index.html`、新建 `placement.py`、`tests/test_placement_shapes.py`、相关 center/UI 测试。

**Interfaces:** `placement.effective_models(server, domain) -> list[dict]`；`placement.group_candidates(server, domain, model, free_gpus) -> list[dict]`，每组含稳定 group_id、gpus、workers、cards、mem、capacity。

- [ ] RED：IMG model_enabled、OCR/PA 行 enabled、TTS/ASR 旧行迁移；域/模型禁用、worker=0、未配置不自动启用。
- [ ] RED：cards=1 每卡独立组；cards=N 从同机可用配置选 N 卡；cards 不等于服务器 GPU 数；缺 N 卡无半组。
- [ ] RED：相同成员卡生成稳定 group_id，不同域/模型/卡集不冲突；workers_map/capacity 不被压成固定 1。
- [ ] 实现标准保存/下发/UI 与纯形状函数，保留旧配置兼容；运行相关聚焦并独立审查后提交。

### Task 3: 模型级心跳、候选过滤与动态打分

**Files:** `app.py`、`placement.py`、`tests/test_cluster_heartbeat.py`、新建 `tests/test_placement_candidates.py`。

**Interfaces:** `placement.rank_candidates(candidates, now) -> list[dict]`；心跳 models 元素使用设计 §12.4 字段。

- [ ] RED：5 秒节拍、15 秒失效、未来 5 秒容差、缺字段/非法不伪造 0；冷节点显式 available=true、active/queue=0 可候选。
- [ ] RED：服务器/域/模型启用、drain、Agent/token、reserved、adopt 能力、输入数据位置过滤。
- [ ] RED：等待压力、容量、最老等待、热卡仅平局；A 热 B 冷有容量时持续请求可激活 B；无固定主机/比例分支。
- [ ] 实现并保留域级心跳兼容；未接模型心跳的域不得标记多机就绪。审查后提交。

### Task 4: 全局对象注册、定位与权限

**Files:** 新建 `cluster_objects.py`、`app.py`、新建 `tests/test_cluster_objects.py`。

**Interfaces:** `POST /api/cluster/objects/register`、`POST /api/cluster/objects/report`；中心生成 `obj_<uuid>`，保存 `(server,domain,kind,local_id)` 与全局 ID 映射。

- [ ] RED：不同节点同 local_id 不冲突；同节点重复注册幂等；全局 ID 冲突 409。
- [ ] RED：register 返回全局 ID/命名空间 URL；report 使用全局 ID，不依赖长期 placement。
- [ ] RED：两个普通用户+管理员，owner 隔离、错节点 404、越权不可读删；旧无 owner 仅管理员。
- [ ] RED：上传/任务/voice_id 位置约束、聚合列表排序分页、同名旧文件 fail-closed。
- [ ] 实现临时 SQLite/openGauss 兼容迁移和路由，不写生产库；审查后提交。

### Task 5: 有界请求暂存与流式转发

**Files:** 新建 `forward_spool.py`、`app.py`、新建 `tests/test_forward_spool.py`、相关转发测试。

**Interfaces:** 可重放 ASGI receive + 文件型请求体；`SpoolBudget` 记录内存/磁盘/域配额；身份签名在实际发送前调用。

- [ ] RED：1 MiB 阈值、64 MiB+1=413、实际字节而非 Content-Length、全局/域配额 429、磁盘故障 503。
- [ ] RED：multipart 内容/文件名/编码路径一致；超时、取消、异常 finally 清理；本地 call_next 可重放。
- [ ] RED：响应不新增完整 `r.read()`；等待期间不生成 nonce，发送前才签名，每次允许重试重签。
- [ ] 实现并记录 Agent 尚未流式化的边界；不得宣称全链路有界。审查后提交。

### Task 6: 放置运行时、独立等待与 adopt API

**Files:** 新建 `placement_runtime.py`、`app.py`、新建 `tests/test_placement_runtime.py`。

**Interfaces:** `PlacementManager.place(...) -> placement`；`POST /api/cluster/lease/adopt` 按外部契约；状态 `CENTER_PLACEMENT_WAITING→CENTER_DISPATCHING→DOMAIN_OWNED`。

- [ ] RED：无候选中心有界等待、超时 504、配额 429、取消清理；释放后 FCFS+公平唤醒，不复用租约 waiter。
- [ ] RED：create/reuse 不可变组、随机 placement、adopt 幂等、形状/owner/节点校验；过期 410，renew/release epoch 409。
- [ ] RED：新组未 adopt 可撤销；复用组/已 adopt/状态不明绝不按请求释放。
- [ ] RED：仅带 `error=not_admitted,executed=false,placement_id` 的 400/429/503 可换候选或重新等待；其它失败不重放。
- [ ] 实现独立异步等待、放置记录和 API，保持 unknown/drain/reserved/epoch/TTS 安全回归。审查后提交。

### Task 7: TTS 节点 adopt 与多组生命周期

**Files:** `app.py`、TTS 租约/网关相关 Aster 测试。

- [ ] RED：携带 placement 时只 adopt，不 acquire(default)；旧节点无能力不被中心选中。
- [ ] RED：按 lease_id/group_id 管理并发引用，禁止单全局 `_TTS_LEASE` 串组；同组重授予保留 users。
- [ ] RED：迟到 grant、短超时、同 token unblock、release 重试不回归；不按请求 release 组。
- [ ] RED：voice_id 位置、worker/actual_gpus/模型心跳；组空闲+卸载核验后整组释放。
- [ ] 最小实现并跑 TTS 全套聚焦，独立安全审查后提交。

### Task 8: IMG/VID 节点 adopt 与结果回源

**Files:** `app.py`、IMG/VID 转发/历史/文件测试。

- [ ] RED：中心选择模型和组后节点 adopt，不二次 acquire；shape mismatch 未执行拒绝。
- [ ] RED：现有 queue_sched 同模型插队/不抢占保持；单卡/多卡组与真实服务用卡一致。
- [ ] RED：jobs、历史、图片、缩略图、编辑设计、视频任务/内容/批量操作按全局对象和 server 回源。
- [ ] RED：共享 BFF 单驻留限制如实保留，不把账本并行冒充运行并行。
- [ ] 实现并独立审查后提交。

### Task 9: ASR 节点 adopt 与历史权限

**Files:** `app.py`、ASR 转发/历史测试。

- [ ] RED：adopt 后才加载/排队，禁止二次 acquire；cards=1 和 workers_map 不被误算为多卡。
- [ ] RED：同步响应无需 job；历史、批量删除/清空按 owner/server 定位，普通用户不串数据。
- [ ] RED：模型可用性、实际 GPU、队列与最老等待进入模型心跳；缺测不多机。
- [ ] 实现并独立审查后提交。

### Task 10: 替换静态路由并接入 OCR/PA 命名空间

**Files:** `app.py`、`tests/test_domain_routing.py`、`tests/test_cluster_observability.py`、`tests/test_interface_origin_matrix.py`、新建 OCR/PA 中心路由测试、`tools/interface_origin_matrix.py`、`docs/interface-origin-matrix.jsonl`。

- [ ] RED：同一域两服务器自动候选；删除 domain_targets 读取和 DOMAIN_URL 被管理域回退，无配置/无能力不多机。
- [ ] RED：`/ocr/mineru/*`→5555、`/paddleocr/layout-parsing`→VL/5562、`/paddleocr/ocr`→v6/5562；剥前缀且保留编码/query。
- [ ] RED：MinerU 工作/轮询/下载/聚合/UI 分类与 JSON 契约一致；SSO/API Key，匿名 401，客户端伪造头剥离。
- [ ] RED：Aster `/` 与 `/api/version` 不变；已发送失败不重复执行；旧直连不与 adopt 双轨。
- [ ] 集成全部运行时并更新旧行为基线/矩阵；独立代码/安全审查后提交。

### Task 11: 全量终审与维护窗口部署

**Files:** `app.py` 版本、`README.md`、`NOTICE`、`docs/INDEX.md`、本计划及实际验收记录。

- [ ] 主会话顺序合并聚焦与完整 pytest，对比 0.39.82 的 10 个既有失败，不得隐藏新增失败。
- [ ] 独立全差异代码/安全/文档终审；所有 Critical/Important 修复并复验。
- [ ] 更新 0.39.83 NOTICE/README/docs，提交并 push。
- [ ] 维护窗口部署 50→71→70，验证公开 version/models、三机哈希、迁移、现有配置/租约和健康。
- [ ] 生产只读核验，不制造测试租约或业务数据；双节点功能在隔离集成测试验收，生产仅观察经批准的正常业务或自然流量，不加载无关模型。
- [ ] 按域记录实际上线范围；外部 OCR/PA/Agent 未交付部分明确留待外部，不冒充完成。同步三机文档。
