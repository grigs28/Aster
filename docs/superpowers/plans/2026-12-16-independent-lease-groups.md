# 独立单卡/多卡租约组实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development；按任务 RED→GREEN、独立审查、push、维护窗口部署。团队不得并行修改同一文件，完整 pytest 仅由主会话顺序执行。

**Goal:** 将同域自动扩容的共享租约改为同域多个不可变独立租约组，支持单卡逐组退租和同机多卡整组申请/退租。

**Architecture:** `group_id` 作为稳定幂等键并持久化到 `cluster_leases`；acquire 按 `(server_id,domain,group_id)` 复用同形状组或创建/等待独立组。等待队列不再跨组求并集，release/renew/TTL 始终以整组为单位；缺省 `default` 组兼容现有客户端。

**Tech Stack:** Python 3.12、FastAPI、SQLite/openGauss 兼容层、pytest、原生文档 Markdown。

**Spec:** `docs/superpowers/specs/2026-12-16-independent-lease-groups-design.md`。

## Global Constraints

- 版本升至 0.39.82；单卡一组独立退，多卡仅同机整组原子申请/续期/释放；不跨机、不扩容、不缩容。
- `group_id` 为 1～64 位 `[A-Za-z0-9._-]`，首字符字母或数字；省略时为 `default`。同组仅相同 `gpus/workers/mem_budget_mb` 幂等复用，不同形状原子 400。
- 不修改外部 OCR/PADDLEOCR 引擎或控制器、不启用 P2C、不改业务路由、模型生命周期、GPU2/3、managed_gpus，不触碰 23/34。
- 保留令牌隔离、reserved、drain、epoch、TTL→unknown 和 TTS 迟到释放安全；测试不得写生产数据库。
- team 可并行聚焦测试；完整 pytest 仅主会话顺序执行。生产部署必须 drain、三次空闲、50→71→70、verify、release、清理临时规则。
- 修改后同步 NOTICE、README、docs/INDEX 与现行调度文档；提交使用项目要求的 Claude Code attribution。

## Review Focus

- 同组重试与新建组的歧义：稳定 group_id 幂等，缺省 default 不得每次新建（Task 2/3 测试）。
- 多卡只空闲一部分或跨机总卡数足够：不得授予半组或跨机组（Task 2 测试）。
- 同域不同组等待、同组形状变化、部分退租：不得合并、扩容或误释放（Task 2/3 测试）。
- 重启/旧数据库行/default 迁移：不得丢组身份、重复授予或绕过 epoch（Task 2 测试）。
- 旧 OCR/PADDLEOCR/TTS 调用、unknown/drain/令牌及迟到释放：不得因多组支持而回归（Task 2/3 与完整回归）。

---

### Task 1: 现行文档先纠偏

**Files:**
- Modify: `docs/调度模型总览-2026-12-11.md`
- Modify: `docs/两级调度设计-2026-12-11.md`
- Modify: `docs/GPU卡池多机调度方案-2026-12-14.md`
- Modify as needed: `docs/OCR网关-2026-12-11.md`、`docs/PaddleOCR-三引擎部署方案-2026-12-11.md`
- Spec/INDEX/plan 由主会话负责，文档 agent 不得修改。

**Interfaces:** 现行规则统一引用 `docs/superpowers/specs/2026-12-16-independent-lease-groups-design.md`；组标识 `(server_id,domain,group_id)`，互斥仍为 `(server_id,gpu)`。

- [x] 在术语基准和两级设计的当前职责、数据模型、接口、不变式、流程中，将“同域 acquire 自动补租/扩容、共享单租约、lease_id/epoch amend 扩容”替换为不可变独立组规则。
- [x] 明确 ai04/ai05 的两组两卡与四组单卡示例；多卡只能同机整组申请/整组释放，单卡逐组退。
- [x] 说明 group_id/default 幂等兼容、独立等待、TTL unknown、同域 unknown 保守阻断及“中心支持≠外部控制器已多组运行”。
- [x] 搜索现行章节残留旧规则；历史实施记录可保留，但必须标明旧行为，不得与当前规则并列有效。
- [x] 独立文档审查，主会话核对后提交。

### Task 2: 中心独立组、等待与持久化

**Files:**
- Modify: `app.py` 的 `_cluster_ensure`、`_cluster_write_lease`、`_cluster_grant`、`_cluster_acquire`、`_cluster_dispatch_waiters_locked`、租约观测。
- Modify: `tests/test_cluster_leases.py`
- Modify as needed: `tests/test_cluster_observability.py`
- 本任务 agent 独占 `app.py`；不得修改 HTTP API 新测试文件或文档。

**Interfaces:**
- `_cluster_group_id(raw) -> str`：规范化/校验 group_id，缺省 `default`。
- `_cluster_acquire(server_id, domain, gpus, workers, mem, ttl_s, wait_s, group_id="default")`。
- `_cluster_grant(server_id, domain, gpus, workers, mem, ttl_s, group_id="default")`。
- 租约 dict 与观测增加 `group_id`；数据库旧行恢复为 `default`。

- [x] 写 RED：四个单卡组跨 ai04/ai05 独立 acquire/release；两个同机两卡组独立 acquire/release；同域不同组不自动并卡。
- [x] 写 RED：多卡缺一张时整组等待、释放后整组授予；跨机无拼组；单卡组独立等待/唤醒；同域 waiter 不求并集。
- [x] 写 RED：同组同形状重试返回同 lease_id/epoch；同组不同 gpus/workers/mem 原子 400；不同组可共存但同卡冲突。
- [x] 写 RED：group_id 随授予和观测返回；数据库迁移旧行 default；重启恢复同组幂等；写库失败不发布新组或修改旧组。
- [x] 保留并复验 unknown、drain、reserved、epoch、写库原子性及 TTS 迟到 grant/release 既有测试。
- [x] 最小实现迁移、独立授予/等待、整组释放和观测，运行 `python -m pytest tests/test_cluster_leases.py tests/test_cluster_observability.py -q`。
- [x] 独立代码审查后由主会话提交。

### Task 3: HTTP API group_id 与安全兼容

**Files:**
- Create: `tests/test_cluster_lease_groups_api.py`
- Modify after RED: `app.py` 的 acquire/release 路由；Task 2 已完成，由 Task 3 同一实现 agent 独占修改。

**Interfaces:** 旧 `/api/cluster/acquire` 与节点 `/api/cluster/lease/acquire` 接受可选 `group_id` 并在响应返回；release/renew 仍使用 `lease_id/domain/epoch`，release 携带 `gpus` 必须 400 且不改变组。

- [x] 写 RED：管理员和节点 API 创建独立组、响应 group_id、同组幂等、同组形状变化 400、非法 group_id 400。
- [x] 写 RED：多卡 release 带部分 gpus 返回 400 且仍 active；正常 release 整组成功，重复/错误 epoch 不释放新代次。
- [x] 覆盖节点 token 不能读取/释放其它服务器组、default 旧调用兼容、drain/禁用不授予新组。
- [x] 同一实现 agent 先观看 RED，再最小修改当前路由并运行 `python -m pytest tests/test_cluster_lease_groups_api.py tests/test_cluster_leases.py -q`；修复须先确认 RED 根因。
- [x] 独立安全/API 审查后提交。

### Task 4: 全量验证、版本与维护窗口部署

**Files:** `app.py` 版本、`README.md`、`NOTICE`、`docs/INDEX.md`、本计划与实施记录。

- [x] 主会话合并聚焦复测，顺序运行完整 pytest；逐项对比 0.39.81 的 10 个既有失败，不得隐藏新增失败。实测 967 passed、243 subtests、10 failed，失败仍为 library_perf 2、tts_bff 2、tts_history 6，集合未增加。
- [x] 独立代码、安全、文档全差异终审；Critical/Important 必须 RED→GREEN 后复验。最终文档顺序修复提交 `38326b2`，原终审 reviewer 明确“0.39.82 Approved / Ready to deploy Yes”。
- [x] 更新 0.39.82 文档/NOTICE/README，提交并 push。
- [x] 维护窗口部署 50→71→70；验证公开 version/models、三机哈希、现有租约/配置与全域健康的只读状态、default 旧行兼容所需的迁移日志。独立单卡/多卡组的 acquire/release 在隔离测试中验收，生产不制造测试租约、不写测试数据。
- [x] 不加载无关模型、不修改外部控制器；release 后清理临时规则并同步三机文档。
- [x] 如实记录：中心多组能力、现有 default 调用兼容与外部控制器实际多组支持之间的边界。

部署结果：代码 `188f279`、最终审查 `38326b2`、push 基线 `2077d88`。第一次窗口因70未安装OCR/PA却被其它配置变更启用而中止并恢复；经用户明确选择，第二次窗口仅将70两域恢复 disabled（revision=20），保留模型预配置，随后三次空闲→50→71→70→三次空闲→release 完成。生产 group_id 字段与208条 released/default 历史通过只读 SQL 核验，未制造测试租约。恢复后公开 version=0.39.82、models=200，全域 active/queue/oldest=0，OCR/PA health=200，临时规则=0。三机 app.py 哈希一致；NOTICE 记录完整哈希和回滚备份。
