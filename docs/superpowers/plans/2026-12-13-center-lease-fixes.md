# 中心租约账本修复实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改变“中心是包租婆、域管任务和模型”的边界下，修复同域扩容丢卡、epoch 恢复回退和 drain 仍接新任务/新租约。

**Architecture:** 保持现有 `_forward_target` 静态入口转发、节点域申请精确 GPU 集、中心只校验 GPU 账本的两级调度。每个缺陷独立走 RED→GREEN、独立审查、独立版本、独立 push 和中心部署；TTL 的节点 draining/fencing 不在本计划中混改。

**Tech Stack:** Python 3.12、FastAPI、SQLite/openGauss 兼容层、unittest/pytest、systemd。

**Spec:** `docs/调度模型总览-2026-12-11.md`、`docs/两级调度设计-2026-12-11.md`

## Global Constraints

- 中心只管理 `(server_id, gpu)` 资源和租约，不新增模型路由、模型评分、自动选卡或中心任务队列。
- 不修改 `domain_targets` 的静态入口路由语义；drain 只阻止新任务和新租约，不能阻断已有租约 release/renew。
- 不暂存或提交已有的无关修改：`docs/PaddleOCR-*`、`tts_multi/workers/qwen3_tts_proxy_worker.py`。
- 每个任务依次提升 `APP_VERSION`：0.39.54、0.39.55、0.39.56（安全修正）、0.39.57（drain）、0.39.58（最终审查收尾）；同步更新 `NOTICE` 和 `docs/两级调度设计-2026-12-11.md` 的修复记录。
- 每个任务必须先看到新测试按预期失败，再写最小生产修复；mock 仅替代线程、外部 GPU 探测和外部网络，不断言 mock 本身。
- 每个任务完成后运行中心聚焦测试和完整 `pytest`；完整基线以当前分支实测为准（Task 4 前为 230 passed、10 failed），已知的 10 个失败不得增加。
- 每个任务由独立 Agent 审查 diff，主线程确认后才 commit/push/deploy；部署后核对版本、中心健康和租约行为，并保留回滚点。

## Review Focus

- 同域请求 GPU 集为任意超集/交集时，必须保留旧卡并只增加空闲新卡（Task 1 的并集与冲突测试）。
- 已释放、已过期租约仍必须参与历史最大 epoch 恢复（Task 2 的两类历史记录测试）。
- drain 不能影响旧租约退房和续约（Task 3 的 release/renew 回归测试）。
- 不同服务器相同 GPU 编号不得互相阻塞（Task 1 的跨服务器测试）。
- 完整测试套件已有 10 个失败，必须按名称对比，不能只报告聚焦测试（每个 Task 的验证步骤）。

---

### Task 1: 同域租约扩容保留旧 GPU

**Files:**
- Modify: `app.py:63,6352-6364`
- Create: `tests/test_cluster_leases.py`
- Modify: `NOTICE`
- Modify: `docs/两级调度设计-2026-12-11.md`
- Modify: `docs/superpowers/plans/2026-12-13-center-lease-fixes.md`

**Interfaces:**
- Consumes: 现有 `_cluster_acquire(server_id, domain, gpus, workers, mem, ttl_s, wait_s)`。
- Produces: 同域扩容后的租约 `gpus = 旧 GPU 集 ∪ 新申请 GPU 集`；接口形状和 lease_id/epoch 不变。

- [x] **Step 1: 写失败测试**

在 `tests/test_cluster_leases.py` 使用真实 `_cluster_acquire`，仅 mock `_cluster_managed` 和 `_cluster_write_lease`。覆盖：旧 `{0}` 加 `{1}` 得 `{0,1}`；旧 `{0,1}` 加 `{1,2}` 得 `{0,1,2}`；子集复用不变；其它域占用时拒绝；另一服务器相同 GPU 编号不影响。

- [x] **Step 2: 验证 RED**

Run: `python3 -m pytest -q tests/test_cluster_leases.py -k expand`
Expected: 并集用例因当前结果为 `{1}` / `{1,2}` 而失败，其它保护用例可pass。

- [x] **Step 3: 最小修复**

把同域扩容写成先计算 `expanded = l["gpus"] | gpus`，再检查 `expanded` 是否都能由“当前空闲卡 ∪ 原租约卡”满足，最后赋回并集。不能替换掉旧卡，不调整 epoch，不新增自动选卡。

- [x] **Step 4: 验证 GREEN 与回归**

Run: `python3 -m pytest -q tests/test_cluster_leases.py tests/test_cluster_config_center.py tests/test_cluster_config_node.py tests/test_domain_routing.py tests/test_queue_sched.py`
Expected: 全部通过。

Run: `python3 -m pytest -q`
Expected: 通过数增加，新测试全绿；失败仍仅为基线记录的 10 项。

- [x] **Step 5: 文档、版本、独立审查**

`APP_VERSION` 改为 0.39.54，NOTICE 与设计文档记录根因、修复和测试。独立 reviewer 检查并集、冲突和跨服边界，主线程处理审查结果。

- [x] **Step 6: Commit、push、部署与验收**

> 2026-12-13：代码 commit `e947661` 已推送 `fix/center-lease-20261213`；50 中心已部署 0.39.54，`/api/version`、服务 active、`/api/status` 无在途任务均通过，部署文件实测扩容 `{0}+{1}→{0,1}`。回滚备份：`/opt/Aster/app.py.bak-20261213-0.39.53-before-e947661`。

仅暂存本任务文件及此前已确认的“包租婆”文档/索引/计划，提交 `fix: 同域租约扩容保留旧GPU（0.39.54）`，附 Claude Code attribution。push 后按经现场只读确认的中心部署路径更新，备份旧 app.py，重启 imagehub-center，验证 `/api/version`、`/api/status` 和本地扩容回归；记录回滚文件。

---

### Task 2: 从全部历史租约恢复最大 epoch

**Files:**
- Modify: `app.py:63,6222-6244`
- Modify: `tests/test_cluster_leases.py`
- Modify: `NOTICE`
- Modify: `docs/两级调度设计-2026-12-11.md`
- Modify: `docs/superpowers/plans/2026-12-13-center-lease-fixes.md`

**Interfaces:**
- Consumes: 持久化 `cluster_leases.epoch/state/expires_at`。
- Produces: `_cluster_epoch[server_id]` 等于该服务器所有历史租约的最大 epoch；活动未过期租约仍按原逻辑恢复。

- [x] **Step 1: 写失败测试**

使用临时 SQLite 和真实 `_cluster_ensure`，仅禁止 sweeper 线程启动。分别写入 released epoch=7、active 但已过期 epoch=9 的记录，断言恢复 epoch 不丢失；再验证新授予从最大值 +1 开始，活动未过期租约仍恢复到 `_cluster_leases`。

> 已新增 `ClusterEpochRestoreTests`（5 个用例）：released 不复活、active 已过期不复活、active 未过期恢复、新授予 max+1、跨服独立最大值。真实 `db()`/`_cluster_ensure`，仅 mock `_cluster_managed` 与 sweeper 循环。

- [x] **Step 2: 验证 RED**

Run: `python3 -m pytest -q tests/test_cluster_leases.py -k epoch`
Expected: 当前代码在只有 released/expired 高 epoch 时恢复为缺失或较小值。

> RED 实测：`4 failed, 1 passed`。released/expired/跨服用例均为 `None != 7/9`，新授予为 `1 != 10`；active 未过期用例按预期通过。

- [x] **Step 3: 最小修复**

恢复查询覆盖全部租约历史；每行先累计该 server_id 的最大 epoch，再仅把 active 且未过期记录装回活动租约表。openGauss/SQLite 共用现有字段，不新增迁移。

> 已修改 `app.py::_cluster_ensure`：去掉 `WHERE state='active'`；循环内先累计 epoch，再按 `state != 'active' or 已过期` 跳过。

- [x] **Step 4: 验证 GREEN 与完整回归**

Run: `python3 -m pytest -q tests/test_cluster_leases.py tests/test_cluster_config_center.py tests/test_cluster_config_node.py tests/test_queue_sched.py`
Expected: 全部通过。

Run: `python3 -m pytest -q`
Expected: 不新增失败。

> GREEN：epoch 用例 `5 passed`；聚焦回归 `63 passed`。完整套件 `218 passed, 10 failed`（基线 `213 passed, 10 failed`），失败集合与基线逐项一致。

- [x] **Step 5: 文档、版本、独立审查**

版本改为 0.39.55，更新 NOTICE、修复记录和计划勾选。独立 reviewer 重点检查 expired active 不复活、released 不复活、每 server 独立最大值。

> 已完成 `APP_VERSION=0.39.55`（`APP_BUILD=2026-12-13`）、README badge、NOTICE、本设计文档修复记录和本计划更新。独立审查由 team lead 安排的 reviewer 执行，实现 Agent 未派发子 Agent。

- [x] **Step 6: Commit、push、部署与验收**

> 2026-12-13：commit `56b202b` 已 push 并部署 50 中心 0.39.55。版本、服务 active、健康检查通过；部署文件实测 released `epoch=7` 恢复为 7 且不复活。回滚备份：`/opt/Aster/app.py.bak-20261213-0.39.54-before-56b202b`。独立审查 Approved；后续补充安全审查发现测试隔离与全历史读取问题，进入 Task 2B。

---

### Task 2B: 租约恢复与测试隔离安全修正

**Files:**
- Modify: `app.py:63,6222-6247`
- Modify: `tests/test_cluster_leases.py`
- Modify: `README.md`、`NOTICE`、`docs/两级调度设计-2026-12-11.md`
- Modify: `docs/superpowers/plans/2026-12-13-center-lease-fixes.md`

**Interfaces:**
- Consumes: `cluster_leases` 现有字段与 `_cluster_ensure()`。
- Produces: `SELECT server_id, MAX(epoch) ... GROUP BY server_id` 恢复 epoch 下限；原始 `WHERE state='active'` 查询只装回活动记录；测试每个用例使用独立临时 SQLite。

- [x] **Step 1: 写失败测试与隔离保护**

新增恢复查询契约测试：只有包含 `MAX(epoch)`/`GROUP BY` 的聚合查询和 `WHERE state='active'` 的活动查询才允许通过，当前全历史读取应 RED。所有涉及 `cluster_leases` 的测试必须直接设置 `imagehub.DB_PATH` 到每用例临时目录、清除 PG 环境并断言未启用 PG；任何 `DELETE` 前断言 DB_PATH 位于该临时目录。扩容测试禁止启动真实 sweeper 或访问全局 DB。

> 已新增 `ClusterRestoreQueryContractTests`（真实 SQLite 连接代理记录 SQL，不替换结果）与 `ClusterDBIsolationTests`。测试基类 `_TempDBTestCase` 每用例设置独立 `TemporaryDirectory` + `imagehub.DB_PATH`，弹出 `IMAGEHUB_PG_*` 并断言 `_pg_enabled()` 为 False；DELETE 前再次断言路径隔离；tearDown 恢复 DB_PATH、`_schema_ready`、PG 环境与全局租约状态。扩容用例置 `_cluster_ready=True`，不读库/不起 sweeper。

- [x] **Step 2: 验证 RED 与隔离证据**

Run: `python3 -m pytest -q tests/test_cluster_leases.py -k "aggregate or isolated"`
Expected: 聚合查询契约测试失败；隔离断言证明后续测试不会触碰原 DB_PATH。现有 released/expired/active 行为测试继续覆盖返回值，不靠实现文本断言替代行为测试。

> RED 实测：`1 failed, 1 passed`。契约测试捕获到 `SELECT ... FROM cluster_leases`（无 MAX/GROUP BY）并失败；隔离测试通过，证明各用例 DB_PATH 位于独立临时目录且原 DB_PATH 文件状态不变。

- [x] **Step 3: 最小生产修复与测试加固**

`_cluster_ensure` 改为两条查询：聚合每 server 最大 epoch，再只取 active 行；active 过期仍在 Python 跳过，不新增归档/删除。测试在每个用例结束恢复 DB_PATH、schema 状态、环境变量和全局租约状态，临时目录自动清理。

> 已改为 `SELECT server_id, MAX(epoch) ... GROUP BY server_id` + `WHERE state='active'`；epoch 累计在活动循环之前，过期仍由 Python 跳过。未新增删除/retention。

- [x] **Step 4: 验证 GREEN 与完整回归**

Run: `python3 -m pytest -q tests/test_cluster_leases.py tests/test_cluster_config_center.py tests/test_cluster_config_node.py tests/test_domain_routing.py tests/test_queue_sched.py`
Expected: 全部通过；真实 SQLite 的 released/expired/active/max+1 测试不依赖 mock 查询结果。

Run: `python3 -m pytest -q --tb=no`
Expected: 通过数随新增测试增加，失败仍仅为基线 10 项。

> GREEN：契约 + 隔离 `2 passed`；聚焦回归 `69 passed`。完整套件 `220 passed, 10 failed`（Task 2 基线 `218 passed, 10 failed`），失败集合逐项一致；released/expired/active/max+1/跨服均走真实临时 SQLite。

- [x] **Step 5: 文档、版本、独立安全复审**

版本改为 0.39.56，README badge、NOTICE、设计文档和计划同步。独立 reviewer 对两条安全发现逐项判 ADDRESSED/NOT ADDRESSED，并检查新 diff 是否破坏 Task 1/2 行为。

> 已完成 `APP_VERSION=0.39.56`、README badge、NOTICE、设计文档 0.39.56 修复记录与本计划更新。独立安全复审 `task-2b-review.md`：两项发现均 ADDRESSED，无新增 Critical/Important。

- [x] **Step 6: Commit、push、部署与验收**

> 2026-12-13：commit `4d006e3` 已 push 并部署 50 中心 0.39.56。版本、active、健康检查通过；部署文件实测 released epoch=7 恢复且不复活、扩容 `{0}+{1}→{0,1}`。回滚备份：`/opt/Aster/app.py.bak-20261213-0.39.55-before-4d006e3`。

---

### Task 3: drain 阻止新任务和新租约但允许退房

**Files:**
- Modify: `app.py:63,1024-1057,6343-6350`
- Modify: `tests/test_domain_routing.py`
- Modify: `tests/test_cluster_leases.py`
- Modify: `NOTICE`
- Modify: `docs/两级调度设计-2026-12-11.md`
- Modify: `docs/superpowers/plans/2026-12-13-center-lease-fixes.md`

**Interfaces:**
- Consumes: `servers[].drain`。
- Produces: `_forward_target` 对 drain 返回 `("ERR", "server_draining", sid)`；`_cluster_acquire` 拒绝新租约；release/renew 保持可用。

- [x] **Step 1: 写失败测试**

构造 enabled=true、drain=true、域 enabled=true 的服务器，断言 `_forward_target` 不再返回代理 URL；真实 `_cluster_acquire` 对 drain 服务器拒绝新申请。另用活动租约验证 release 和 renew 不因 drain 被阻断。

- [x] **Step 2: 验证 RED**

Run: `python3 -m pytest -q tests/test_domain_routing.py tests/test_cluster_leases.py -k drain`
Expected: 当前仍返回代理 URL并授予新租约；release/renew 保护用例应在修复前后都通过。

- [x] **Step 3: 最小修复**

仅在 `_forward_target` 和 `_cluster_acquire` 新增 drain 拒绝。不要把 drain 加进 `_cluster_server_ok`，否则会误伤 release/renew；不改变 enabled 的既有语义。

- [x] **Step 4: 验证 GREEN 与完整回归**

Run: `python3 -m pytest -q tests/test_domain_routing.py tests/test_cluster_leases.py tests/test_cluster_config_center.py tests/test_cluster_config_node.py tests/test_queue_sched.py`
Expected: 全部通过。

Run: `python3 -m pytest -q`
Expected: 不新增失败。

- [x] **Step 5: 文档、版本、独立审查**

版本改为 0.39.57，更新 NOTICE、修复记录和计划勾选。独立 reviewer 重点检查 drain 不阻断退房、旧管理 acquire 与节点 lease/acquire 同时生效。

- [x] **Step 6: Commit、push、部署与验收**

> 2026-12-13：commits `1822d4e`、`19f0de4`、`a405f28` 已 push 并部署 50 中心 0.39.57。版本、active、健康检查通过；部署文件实测 history 拒绝、status 不受 drain、waiter 保持/解除后授予、drain 后 release 成功。回滚备份：`/opt/Aster/app.py.bak-20261213-0.39.56-before-a405f28`。

### Task 3 Fix Round 1: drain 前存量 waiter 不得获新租约

**Ruling:** 顶层验收“drain 停止新租约”优先于原“只改两个函数”的范围限制；最小必要改动扩展到 `_cluster_dispatch_waiters_locked`，不引入 drained waiter 新状态，不修改版本号。

- [x] **RED：等待期间 drain 不得授予**

构造已入队但 `lease=None` 的 waiter，先将服务器置 drain，再调用真实 `_cluster_dispatch_waiters_locked`：不得调用 `_cluster_grant`、不得产生活动租约，waiter 保留；解除 drain 后同一 waiter 可正常授予。再验证活动租约 renew/release 不受影响。

- [x] **GREEN：最小修复**

在 `_cluster_dispatch_waiters_locked` 对 `w["server_id"]` 配置为 drain 的 waiter 跳过授予并保留在 `_cluster_waiters`，由原 `wait_s` 超时自然退出；不得在 waiter 唤醒后释放共享租约，不改 `_cluster_server_ok`。同步补管理端 renew/release 保护测试（原 Minor），并在设计文档注明 drain 对只读 IMG 路由同样生效。

- [x] **DOC FIX：校正 drain 只读路由影响范围**

scoped re-review 判定 waiter 代码 ADDRESSED、文档 PASS WITH DOC FIX。真实 `_path_domain` 探针确认 `/api/status`、`/api/models`、`/api/queue`、`/api/gpu` 返回空域（走全局 `DOMAIN_URL`），不受 drain 影响；真正被拦的是 `/api/history`、`/api/jobs/`、`/image/`、`/thumb/` 等经 `_FORWARD_DOMAIN_RULES` 解析的路径。NOTICE 与设计文档已改正，并明确 drain 检查在域 `enabled` 之前、优先返回 `server_draining`。

- [x] **回归与 scoped re-review**

运行 drain 聚焦测试和完整 pytest；失败仍仅为基线 10 项。独立 reviewer 对存量 waiter 判定 ADDRESSED/NOT ADDRESSED，并检查没有共享 waiter/epoch 回退。通过后按 Task 3 同一 0.39.57 push、部署、记录结果。

> 主线程聚焦 79 passed、完整 230 passed/10 failed。Round 1 waiter ADDRESSED；Round 2 文档修正 ADDRESSED（`task-3-fix-review.md` PASS）。部署验收见 Task 3 Step 6。

---

### Task 4: 最终审查收尾（drain UI 与过期 active 查询）

**Files:**
- Modify: `index.html`（drain 文案、解除按钮、PATCH 调用）
- Modify: `app.py:63,6224-6240`（版本与 active 过期过滤）
- Modify: `tests/test_cluster_leases.py`、`tests/test_cluster_config_center.py`
- Create: `tests/test_server_drain_ui.py`
- Modify: `README.md`、`NOTICE`、`docs/两级调度设计-2026-12-11.md`
- Modify: `docs/superpowers/plans/2026-12-13-center-lease-fixes.md`

**Interfaces:**
- Consumes: 现有 `POST /api/servers/{sid}/drain`、`PATCH /api/servers/{sid}` 的 `{"drain": false}`。
- Produces: drain 确认文案准确描述停止新任务/新租约；drain 服务器显示“解除 drain”按钮并调用 PATCH；active 恢复查询只取未过期记录。

- [x] **Step 1: 最终审查问题的 RED 测试**

用 Node `vm` 提取并执行真实 `srvDrain`/解除函数，mock fetch/confirm/loadServers/showToast，断言 drain POST、解除 PATCH 和准确文案；旧代码因缺少解除函数且含“仅记录状态”而失败。恢复查询契约增加 `expires_at` 未过期过滤断言，当前 active 全取为 RED。补 `PATCH {"drain":false}` 的真实后端行为测试和测试 servers 配置隔离。

> RED 实测 `4 failed, 3 passed`：确认文案缺“租约”、`srvRender` 无解除按钮、`srvUndrain` 缺失、active 查询无 `expires_at` 过滤；`node --check` 与两个 PATCH 后端测试修复前即通过（属保护/行为覆盖）。

- [x] **Step 2: 最小实现**

UI 根据 `s.drain` 显示“drain/解除 drain”；进入仍走 POST，解除走既有 PATCH，不改 `_cluster_server_ok`。active SQL 增加 `(expires_at IS NULL OR expires_at = 0 OR expires_at > ?)`，保留 released 聚合和 active 未过期恢复语义，不删除/改状态。测试基类显式隔离 `settings.servers`，计划 Task 2 Step 5 与重复段落清理。

> 已新增 `srvUndrain`（PATCH `/api/servers/{sid}`，body `{"drain":false}`）与按钮条件渲染；`_cluster_ensure` 活动查询增加过期过滤并把 `now` 提前到查询前；`ClusterEpochRestoreTests` patch `_settings["servers"]=[]`；Task 2 Step 5 勾选、Task 2B Step 5 去重。

- [x] **Step 3: 验证与文档**

运行 UI 行为测试、中心聚焦测试和完整 pytest；Node `--check` 校验脚本，失败仍仅为基线 10 项。版本 0.39.58，README/NOTICE/设计文档同步；注明 drain 是最终生效的准入闸门，同域重新 acquire 也拒绝、节点应使用本地缓存/renew，local 不支持 drain。

> GREEN：`test_server_drain_ui.py + test_cluster_leases.py + test_cluster_config_center.py` `55 passed`；完整套件 `237 passed, 10 failed`（基线 `230 passed, 10 failed`，失败集合逐项一致）。Node `--check` 作为 UI 测试的一部分通过。`APP_VERSION=0.39.58`，README badge、NOTICE、设计文档 0.39.58 记录已同步。

- [x] **Step 4: 独立 scoped re-review**

最终 reviewer 对 UI Important 和 active 过期 Minor 逐项判 ADDRESSED/NOT ADDRESSED，检查无新前端/后端破坏、无无关文件、文档与实际一致。

> `final-fix-review.md`：四项均 ADDRESSED，无新 Critical/Important，Ready to merge=Yes；主线程完整回归 237 passed/10 failed。

- [x] **Step 5: Commit、push、部署与验收**

> 2026-12-13：commit `b713541` 已 push 并部署 50 中心 0.39.58。app.py/index.html 哈希与提交一致，服务 active、错误日志为空；解除入口与 PATCH 存在、旧文案已移除，expired active `epoch=9` 恢复但不复活。回滚：`/opt/Aster/app.py.bak-20261213-0.39.57-before-b713541`、`/opt/Aster/index.html.bak-20261213-0.39.57-before-b713541`。

---

## 后续单独审查（不属于本计划交付）

- TTL 到期后的 draining/fencing：必须先证明节点已停止并释放 GPU，不能直接改账本后重新出租；不得在本计划里用一个新定时器或隐式卸载改变域职责。
- 非 Qwen TTS 的租约释放与网关驻留一致性：属于节点 TTS 域内部生命周期，另设 TDD 任务，避免与 center 三个小版本混合。
