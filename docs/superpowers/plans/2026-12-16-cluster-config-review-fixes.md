# 配置下拉审核修复实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: 按任务执行，RED→GREEN、独立审查、push、维护窗口部署与 docs。团队 agent 可分工，但同一文件不得并行修改。

**Goal:** 修复配置下拉审核发现的 k6 域边界、状态回报、重试持久化与 UI 安全问题，并把历史文档改成当前真实口径。

**Architecture:** 保持现有节点主动 pull、BFF 状态回报和 Agent 通用代理，不新增凭据或 Agent op。后端以域和 revision 跟踪生效状态；前端使用纯函数计算可选 GPU 与状态文本，便于 Node vm 行为测试。

**Tech Stack:** Python 3.12、FastAPI、pytest、原生 JavaScript、Node vm。

**Spec:** `docs/中心配置下拉方案-2026-12-12.md` 及 2026-12-16 独立审核结果。

## Global Constraints

- 版本升级至 0.39.78；不改 Agent、GPU2/3、managed_gpus 或无关服务。
- 所有生产部署先 drain、连续三次空闲，按 50→71→70 执行并恢复 OCR 规则。
- 不改公开接口路径；`GET /api/config/status` 仍只暴露白名单调度/状态字段。
- 不实现新的中心在线回滚功能；文档必须明确“直接恢复旧 settings 不会自动换 epoch”，不得再承诺未实现能力。
- 测试不得写生产数据库；完整 pytest 仅由主会话顺序执行。

## Review Focus

- IMG 应用不得删除未托管 VID/k6；VID `models:{}` 必须清除 k6（Task 1 测试）。
- 旧 revision 的迟到启动不得清除新 revision 的 pending；IMG/VID 不互相清除（Task 2 测试）。
- BFF 重启后 TTS busy 必须仍能按同 revision 重试，成功后才清错误（Task 2 测试）。
- 在线空 GPU、过期缓存、reserved_gpus 与未知 last_error 不得被 UI 隐藏（Task 3 测试）。
- 写前回滚点失败不得继续覆盖 settings（Task 2 测试）。

---

### Task 1: k6 的 VID 域替换边界

**Files:** `app.py`、`tests/test_cluster_config_node.py`

**Interfaces:** `_cluster_cfg_apply(data)` 保持现有返回 `applied/unchanged`；`_CLUSTER_MODEL_DOMAINS["VID"]=("h3v","h3ray","k6")` 为 VID 清理集合。

- [x] 写 RED：已有 k6+h3v+qwen 时，仅应用 IMG 不得删除 k6/h3v；仅应用 VID `models:{}` 必须删除 k6/h3v/h3ray 且保留 qwen。
- [x] 运行 `python -m pytest tests/test_cluster_config_node.py -k 'k6' -q`，确认旧实现分别误删/漏删。实测 2 failed（KeyError/k6 残留）。
- [x] 最小修改 `_cluster_cfg_apply`：IMG 只清理 `_CLUSTER_MODEL_DOMAINS["IMG"]` 中的旧键，VID 清理其完整集合；未知/其它域键不误删。
- [x] 重跑 RED 与整个 `test_cluster_config_node.py`，确认通过。实测 2 passed、整文件 18 passed；主会话复验相同。
- [x] 独立审查后提交 Task 1，不带无关改动。原审核 agent 明确 Approved。

### Task 2: 按域生效状态、重试持久化与写前回滚点

**Files:** `app.py`、`tests/test_cluster_config_node.py`

**Interfaces:**
- `_CLUSTER_CFG` 新增 `pending_revisions: dict[str,int]` 与持久化 `last_error/retry_pending/snapshot`。
- `_cluster_cfg_cache_save(snapshot=None)` 在未传 snapshot 时复用已保存快照；所有 pending/error 清理都回写 0600 缓存。
- `start_service()` 在启动前记录 revision；就绪后仅清除同服务域且同 revision 的 pending。

- [x] 写 RED：IMG 与 VID 分别标记/清除；迟到旧 revision 启动不得清新 revision；ASR 写入后不再永久 pending。
- [x] 写 RED：TTS 409→缓存保存→重新 `_cluster_cfg_cache_load()` 后同 revision 仍重试；成功后清 retry/last_error；网络错误后成功取得 unchanged 快照会清旧网络错误。
- [x] 写 RED：`.pullprev` 复制失败必须在任何设置写入前抛错；现有内存/文件均不变。
- [x] 实现 pending 域/revision 与缓存字段恢复；ASR 的“下次请求生效”不写入 pending_restart。ComfyUI/直连的就绪路径不得互相清域。
- [x] 将 `.pullprev` 复制移入 `_SETTINGS_LOCK` 且失败中止；后台 refresh 不再用 `force=True` 绕过 401 退避。
- [x] 运行 `python -m pytest tests/test_cluster_config_node.py -q`，所有新增与既有测试通过。最终 35 passed，主会话复验相同。
- [x] 独立审查后提交 Task 2。审查曾发现跨域/epoch、ComfyUI 复用、TTS 重启假成功、父子参数与健康复用问题，均 RED→GREEN；最终明确 Approved。

审查过程（均已关闭）：启动就绪绑定域级 `(epoch,pending_revision)`，不使用全局 revision；ComfyUI 健康复用确认同域同代次；TTS 重启重试对 adopted 与旧端口真实对账，不因 specs 相等清错。父子参数与 k6/非 k6 健康复用也已补 RED→GREEN，最终 reviewer Approved。

安全审查追加（均已 RED→GREEN 并 Approved）：健康复用需证明进程启动时间不早于该域 applied_at；ComfyUI 同步失败/未换代次不得 ready；TTS 扫描严格 UID+精确模块。后续补充 TTS ready 身份、未知记录消失后自愈、daemon-reload 实际状态、同 PID 拒绝、启动健康绑定新进程、VID 多实例全域就绪、managed=false 清理及严格防旧 revision/不同快照回放。安全 reviewer 明确 Approved；完整回归 870 passed、111 subtests、10 个既有失败，待部署。

### Task 3: 抽屉保留卡、缓存时效与错误回报

**Files:** `index.html`、创建 `tests/test_cluster_config_ui.py`

**Interfaces:**
- `srvGpuUnion(s)` 返回排序后的可用物理 GPU：在线只用实时 `gpus`（空即空）；离线仅用未超过 86400 秒且非未来时间的 `gpus_cached`；不再回退 managed_gpus；始终扣除 `reserved_gpus`。
- 新增纯函数 `srvDrawerStatusText(applied)`，包含 revision、pending_restart 和非空 `last_error`；`srvDrawerMergeEffective` 用其 `textContent` 展示。

- [x] 写 Node vm RED：在线空列表、过期/未来缓存、reserved=[2,3]、合法离线缓存等输入均满足上述结果。
- [x] 写 RED：applied.last_error 必须出现在状态文本，且赋值使用 textContent 而非 innerHTML。
- [x] 实现两个函数并接入现有抽屉，保持其它渲染与保存行为不变。
- [x] 运行 `python -m pytest tests/test_cluster_config_ui.py tests/test_cluster_pool_ui.py -q`，确认通过。实测 RED 3 failed→GREEN 3 passed，联合 19 passed、8 subtests；主会话复验相同。
- [x] 独立审查后提交 Task 3。原审核 agent 明确 Approved。

### Task 4: 文档、完整回归与生产验收

**Files:** `NOTICE`、`README.md`、`docs/中心配置下拉方案-2026-12-12.md`、`docs/INDEX.md`、本计划。

- [x] 文档新增简明当前流程：如何下载、如何回报、applied≠生效、实际用卡公式与物理/容器编号；修正旧状态表、401 退避、缓存、304、Tela 与 epoch 回滚口径。原审核 reviewer 复核五处修正后 Approved。
- [x] 主会话顺序运行完整 pytest，记录全部失败；既有失败集合不得增加。最终 870 passed、111 subtests、10 个既有失败。
- [x] 对整个 0.39.78 差异做独立终审，Critical/Important 修复后重跑。多轮代码与安全审查最终 Approved，无剩余阻断。
- [x] 维护窗口部署 50→71→70；验证公开 version/models、节点 config/status、无配置变更时无写入，OCR/PADDLEOCR 正常。已部署 0.39.78，公开接口、服务、全域归零与临时规则清理均通过。
- [x] 用不改生产的测试配置/状态样本验收 k6、pending、重启重试和 UI；若需真实配置写入，必须另行 drain 并恢复原值，不擅改 managed_gpus/GPU2/3。全程使用测试夹具与只读生产状态，不写生产配置。
- [x] 更新 NOTICE/README/docs/INDEX，提交 push 并同步三机文档。
