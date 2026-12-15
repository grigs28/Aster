# GPU 卡池 P0b 第一阶段实施计划（ASR 观测与 P0a 加固）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development（在本工作树逐任务执行）或 `superpowers:executing-plans`。步骤使用 `- [ ]` 跟踪。

**Goal:** 在不改变任何路由、租约控制、域内队列或模型生命周期行为的前提下，为 ASR 增加可靠被动队列观测，并完成 P0a 审查遗留的低风险加固和全业务位置/owner 只读矩阵。

**Architecture:** ASR 网关只新增只读 `/api/queue`（复用自身 `queue_sched.snapshot()`）；节点 BFF 在心跳采集阶段用受限 timeout 读取它并转换为通用域心跳。中心仍只接收和展示。节点心跳端点先鉴权，再流式读取并限制 JSON 大小；状态接口附带 `server_time` 供前端避免浏览器时钟偏差；生产者仅在本地形状启用对应域时上报 IMG/VID。全业务位置/owner 矩阵只写文档，不改权限或存储。

**Tech Stack:** Python 3.12、FastAPI/Starlette、requests/urllib、unittest/pytest、Node vm、systemd。

**Spec:** `docs/GPU卡池多机调度方案-2026-12-14.md` P0b；`docs/两级调度设计-2026-12-11.md`、`docs/调度模型总览-2026-12-11.md`。

## Global Constraints

- P0b 只读观测：观测值不得进入路由、租约授予/释放/TTL、域内队列、模型加载/卸载或控制决策。
- 中心只管 `(server_id,gpu)`、域 GPU 配置与租约；不解析模型、不做模型/执行/worker 调度。
- 不修改 `agent.py`，不实现 P2C/多机放置、不修 Qwen TTS 双准入、不接入 IMG/VID/ASR 新租约。
- 缺测或不可达必须保持 unknown/跳过，不能伪造 0；单域异常不影响其它域。
- 不提交无关文件；每任务 TDD RED→GREEN、独立审查、版本、push；测试基线为 P0a 后 `358 passed, 10 known failures`，失败名称不得增加。
- 所有生产部署必须使用完整、可回滚的部署窗口：备份、drain、阻断 OCR 外部 NEW 连接、连续空闲采样、50→71→70 滚动重启、验收后恢复临时控制。
- 本轮版本依次为 0.39.64（ASR 观测）、0.39.65（P0a 加固 + 矩阵与 P0b 阶段验收）。

## Review Focus

- ASR 网关队列快照不可达、非法、缺字段时跳过 ASR，绝不报 0；只读且不调用 load/unload/调度控制。
- 心跳节点端点先鉴权后读取请求体，流式计数超限返回 413，坏 JSON/非对象返回 400，且不泄漏/回显请求体。
- `server_time` 仅作展示时间基准，不改任何调度或租约；前端无 `server_time` 时兼容回退。
- shape 过滤基于本机只读形状，不把无启用配置的域上报成 0；已启用域可达空快照才报 0。
- 业务位置/owner 矩阵只陈述当前代码事实，不改变权限、存储或历史聚合。

---

### Task 1: ASR 网关队列快照与节点心跳观测

**Files:**
- Modify: `asr_multi/gateway.py`（新增只读 `/api/queue`）
- Modify: `app.py`（BFF 只读 ASR 网关快照与 `_node_domain_observation` ASR 输出）
- Modify/Create: `tests/test_asr_queue_observation.py`（或扩展 `tests/test_cluster_heartbeat.py`）
- Modify: `README.md`、`NOTICE`、`docs/GPU卡池多机调度方案-2026-12-14.md`、`docs/两级调度设计-2026-12-11.md`、`docs/INDEX.md`

**Interfaces:**
- Consumes: `asr_multi.gateway._sched.snapshot()`、`ASR_GATEWAY_URL`、`ASR_GATEWAY_KEY`、现有 `_node_domain_observation(deadline, clock)`。
- Produces: `GET /api/queue` on ASR gateway（用 `ASR_GATEWAY_KEY` 鉴权，返回与 TTS `/api/queue` 同构的只读调度快照 + `loading`/`loading_total` 可为空/0）。
- Produces: BFF `_asr_queue_snapshot(timeout)`，超时受心跳 deadline 限制，返回合法对象或 None。
- Produces: 心跳中 `domain="ASR"` 的 payload：`active_jobs` = ASR targets 的 active 总和，`queue_depth` = waiting 总和 + 加载中计数，`loaded_models` = `hot` 解析出的模型或空列表，`lease_id=""`、`epoch=0`、`gpu_usage={}`；网关不可达/快照非法时完全跳过 ASR（不伪造 0）。

- [ ] **Step 1: RED 测试**：用 fake ASR gateway/HTTP 覆盖 `/api/queue` 鉴权、空队列真实 0、活动/等待/加载计数、hot→loaded_models、非法/不可达跳过、deadline 限制、被动性（不调用 ASR load/unload 或控制函数）。
- [ ] **Step 2: 实现只读快照与转换**：ASR 网关只读 `_sched.snapshot()`，按现有 `_check_key` 解释鉴权；BFF 用 `ASR_GATEWAY_URL` + `ASR_GATEWAY_KEY` 读取，解析失败返回 None；转换时严格拒绝 bool/负数/非 int；不改 ASR 调度器状态。
- [ ] **Step 3: 回归**：运行 ASR/心跳/观测聚焦测试和完整 `pytest -q`；新增测试通过，失败名称不增加。
- [ ] **Step 4: 版本与文档**：`APP_VERSION=0.39.64`，更新 README/NOTICE/方案/两级/INDEX，明确 ASR 覆盖、缺测边界与未部署。
- [ ] **Step 5: 独立审查与提交**：审查通过后提交 `feat: 增加ASR网关只读队列观测（0.39.64）`，`push` 到功能分支；不部署。

---

### Task 2: P0a 加固、server_time、请求体上限与形状过滤

**Files:**
- Modify: `app.py`（心跳节点端点流式 64 KiB 上限、`server_time`、形状过滤）
- Modify: `index.html`（用 `server_time` 计算 stale，兼容旧响应）
- Modify: `tests/test_cluster_heartbeat.py`、`tests/test_cluster_observability.py`、`tests/test_cluster_pool_ui.py`
- Modify: `README.md`、`NOTICE`、`docs/GPU卡池多机调度方案-2026-12-14.md`、`docs/两级调度设计-2026-12-11.md`、`docs/INDEX.md`

**Interfaces:**
- Consumes: `api_cluster_lease_heartbeat`、`_cluster_observation_snapshot()`、`_node_domain_observation()`、`CLUSTER_POOL` UI 刷新。
- Produces: 心跳端点先鉴权，再用 `request.stream()` 实际字节计数 ≤ 65536；超限 413；合法 token 下坏 JSON/非对象 400；坏 token 任意 body 仍 401。
- Produces: `GET /api/cluster/status` 响应新增 `server_time`（服务端 `time.time()`）；UI stale 优先以 `server_time` 对应本地接收时间差为基准，缺失时回退现有行为。
- Produces: `_node_domain_observation()` 只对本地只读 shapes 中 `enabled` 的 IMG/VID 上报；无形状/禁用域跳过，不伪造 0。

- [ ] **Step 1: RED 测试**：覆盖大/分块 body 413、鉴权顺序、合法/非法 JSON、坏 token 401、server_time 服务端时间、UI stale 在浏览器时钟偏差下仍准确、形状禁用/缺失跳过。
- [ ] **Step 2: 实现**：按接口最小改动；不改 `_forward_target`/租约/队列/模型控制；不新增配置写操作。
- [ ] **Step 3: 回归**：聚焦与完整 pytest，失败名称不增加；`git diff --check`。
- [ ] **Step 4: 版本与文档**：`APP_VERSION=0.39.65`，更新文档和 NOTICE，记录本轮仍未完成的 P0b 项（完整 TTS 适配、OCR/PADDLEOCR 队列等）。
- [ ] **Step 5: 审查、提交、push**：独立审查通过后提交 `fix: 加固GPU卡池观测与时间基准（0.39.65）`；push；不部署。

---

### Task 3: 全业务位置与 owner 权限只读矩阵 + P0b 阶段验收记录

**Files:**
- Create: `docs/GPU卡池业务位置与权限矩阵-2026-12-15.md`（先更新 `docs/INDEX.md`）
- Modify: `NOTICE`、`docs/GPU卡池多机调度方案-2026-12-14.md`、`docs/两级调度设计-2026-12-11.md`、`README.md`
- Test/verification: Markdown link check、`git diff --check`、代码事实引用检查

**Content:**
- 按 IMG/VID/TTS/ASR/OCR/PADDLEOCR 逐域列出：入口/转发路径；任务/历史/文件的存储位置（SQLite/PG/本地目录/内存）；后续读取、删除、下载接口；当前 owner 过滤/管理员权限；多机下的亲和风险；P0b 待实现项。
- 明确不修改任何权限或存储；特别标注 TTS 历史/音色 owner 隔离缺口、`_tts_caller()` 未读取 forwarded_user、TTS 异步任务内存字典、OCR 直连 5555/5562 不纳入中心路由、PADDLEOCR 无结果库。
- 记录当前已完成与未完成的 P0b 清单：ASR 队列已覆盖、IMG/VID 已覆盖，TTS 完整统一适配器、OCR/PADDLEOCR 队列、完整 TTS/业务聚合权限仍待后续计划；不得宣称完整 P0 通过。

- [ ] **Step 1: 先改 `docs/INDEX.md` 登记新文档**
- [ ] **Step 2: 基于代码核对并写矩阵**
- [ ] **Step 3: 链接/格式检查与独立文档审查**
- [ ] **Step 4: 提交并 push 文档**

---

## 部署与验收（Task 1–2 完成后）

- 将 `main`（或合并后）代码 0.39.65 部署到 50/70/71；部署文件包括 `app.py`、50 `index.html`、70/71 `asr_multi/gateway.py`；不修改 `agent.py`。
- 先备份并校验新文件哈希；drain `srv-70`、`srv-d314847b`；临时阻断 71 的 5555/5562 外部 NEW 连接；连续三次检查中心转发/异步痕迹、70/71 IMG/VID/TTS/ASR/OCR/PADDLEOCR 队列与加载状态均空闲；按 50→71→70 重启（node BFF 重启前确认 asr-multi/tts-multi 无在途）。
- 验收：三机 `/api/version=0.39.65`；`/api/cluster/status` 返回 `server_time`，ASR 心跳新鲜且服务队列为空时报真实 0；坏 token+大 body 为 401；大合法 token body 413；前端 stale 使用服务端时间；无错误日志新增；恢复 drain 和 OCR 规则。
- 记录真实回滚文件名、哈希、测试与验收结果到 NOTICE/方案/两级设计/README。
