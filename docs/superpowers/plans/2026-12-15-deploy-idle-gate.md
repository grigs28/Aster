# 独立统一部署空闲闸门实施计划

**Goal:** 提供可复用的部署空闲闸门：中心侧聚合状态 API + 操作端 CLI，能在部署前停止新任务、连续确认全链路空闲并在失败时 fail-closed；不改变任何业务调度/租约/模型行为。

**Architecture:** 中心 `_center_forward` 增加只读在途转发计数；新增管理员只读 `GET /api/cluster/deploy-gate/status`，结合中心 lease/waiter/heartbeat、节点 BFF `/api/status`（经 Agent 代理）和配置域形状给出 `idle/reasons`。`tools/deploy_idle_gate.py` 提供 `engage`（通过现有 drain API + 可选 OCR 端口临时阻断）、`verify`（连续采样状态 API）、`release`（恢复 drain/防火墙）三个子命令；仅使用现有中心 API，不改变调度路径。

**Spec:** `docs/GPU卡池多机调度方案-2026-12-14.md` 部署前置；当前 `main` 3e38f5e / 0.39.67。

## Global Constraints

- 只读判定/部署辅助，不改变路由、租约、队列、模型行为；不修改 `agent.py`。
- 令牌/密码不写入代码、日志、状态文件或输出；TLS CA 校验开启。
- 指标未知/节点不可达/心跳过期必须计入 reasons 并阻塞部署；不以部分 busy 代替全链路。
- 测试基线为 `556 passed, 10 known failures`，失败名称不增加；版本 0.39.68；更新 NOTICE/docs/README/INDEX。
- 生产部署仍按已验证窗口手工流程（文件备份/哈希、drain、OCR 临时阻断、连续采样、滚动重启、恢复入口）执行，随后再用新工具复验。

---

### Task 1: 中心在途转发计数与 deploy-gate 状态 API（0.39.68）

**Files:**
- Modify: `app.py`（`_center_forward` 在途计数；新增 `GET /api/cluster/deploy-gate/status`；辅助聚合函数）
- Create/Modify: `tests/test_deploy_idle_gate.py`
- Modify: `README.md`、`NOTICE`、`docs/GPU卡池多机调度方案-2026-12-14.md`、`docs/两级调度设计-2026-12-11.md`、`docs/INDEX.md`

**Interfaces:**
- `_center_forward` 维护只读计数器：进入转发范围即 +1，所有返回/异常 `finally` -1；不改变响应、状态码、鉴权或转发顺序。
- `_deploy_gate_snapshot()`（内部）返回判定用的汇总数据。
- `GET /api/cluster/deploy-gate/status`（管理员）：返回 `{ok, idle, reasons, server_time, active_forwards, active_leases, waiting, servers, domains}`。判定规则：
  - `active_forwards == 0`（否则 reason）；
  - `waiting` 为空、无 active 租约（否则 reason）；
  - 对每个已启用非 `local` 服务器：
    * 必须 `drain=true`（否则 reason；保证新请求已停止）；
    * 经 Agent 代理查询节点 BFF `/api/status` 必须成功（不可达 reason），检查 `busy=false`、`switching=false`、`queue` targets active/waiting 为 0、`tts_queue` targets/loading_total 为 0、`tts.active/pending=0`、`pools.tela` 全 0、`domains` 不为 busy/loading；
    * 所有已有 `domains` 心跳必须新鲜（updated 距 server_time <=30s）且 active_jobs=0、queue_depth=0；心跳过期/活动均为 reason；
    * BFF `domains` 中非 stopped 的 IMG/VID/TTS/ASR 域必须有新鲜空闲心跳；OCR/PADDLEOCR 若中心配置该域 enabled 或节点已有心跳，必须有新鲜空闲心跳；缺失/未知即 reason；已 stopped 且无心跳的域不伪造 0（视为无在途，但若出现心跳仍按上面严格校验）。
  - 不写任何配置/租约/队列/模型状态；不做 side effect。

- [ ] **Step 1: RED 测试**：覆盖在途转发计数进入/退出/401/503/本地 fallback 不泄漏；gate 判定（active forward、waiter、active lease、未 drain、节点不可达、BFF busy/queue/tts/tela/domain、心跳 stale/active/queue、缺失必需域、stopped 域跳过、全部 idle 成功）；响应不含 token/hash；不调用控制函数。
- [ ] **Step 2: 最小实现** 按上述规则；节点状态读取经现有 `_agent_plain_tokens/_agent_host/_agent_port/_agent_get_json` 或等价只读路径，禁止记录 token；锁内只复制，锁外查询。
- [ ] **Step 3: 回归** 聚焦 + 完整 pytest（失败名单不增加）；`py_compile`、`git diff --check`。
- [ ] **Step 4:** 版本 0.39.68，更新文档与 NOTICE/INDEX；独立审查后提交，不 push/不部署。

---

### Task 2: 可复用 CLI `tools/deploy_idle_gate.py`

**Files:**
- Create: `tools/deploy_idle_gate.py`
- Create: `tests/test_deploy_idle_gate_cli.py`
- Modify: README/NOTICE/docs/INDEX

**Interfaces:**
- 参数：`--center-url`、`--admin-token`（或环境 `IMAGEHUB_ADMIN_TOKEN`）、`--ca`、`--state-file`（默认 `/tmp/aster-deploy-gate.json`）；`engage` 可选 `--servers`、`--ocr-ssh`（默认端口 5555,5562）；`verify` 支持 `--samples 3`、`--interval 2`、`--timeout 300`；`release`。
- `engage`: `GET /api/servers` 选择启用的非 local 服务器（或指定 `--servers`），仅 drain 原本未 drain 的服务器并记录到 0600 状态文件；若给 `--ocr-ssh`，通过 `ssh` 以独立 comment 添加 71 OCR 端口外部 NEW 连接 REJECT 规则（仅允许整数端口、使用 argv/安全 quoting，不打印 token）。
- `verify`: 轮询 `/api/cluster/deploy-gate/status`，仅当连续 `samples` 次 `idle=true` 退出 0；超时/非 200/坏响应/有 reasons 退出非 0 并打印原因；失败时保留已 engage 状态便于 release。
- `release`: 按状态文件恢复由本工具 drain 的服务器（PATCH drain=false）并移除对应 OCR 防火墙规则；成功后删除状态文件；部分失败非 0 并保留状态便于重试。
- 仅 HTTPS + CA 校验（测试可注入 transport/runner；不要以 `curl -k` 或关闭校验绕过）；不打印令牌/请求头；状态文件 0600 且只含 server id/ssh host/ports/comment。
- [ ] **Step 1: RED 测试**：使用 fake HTTP/runner 覆盖 engage 记录/已drain不误恢复、OCR ssh argv 规则、verify 连续采样/超时/非200/坏JSON、release 部分失败保留状态/全成功后清理、秘密不泄漏、不支持 HTTP 默认拒绝。
- [ ] **Step 2: 实现并回归**；完整 pytest 失败不增加；`py_compile`/`git diff --check`。
- [ ] **Step 3:** 独立审查后提交并 push/合并 `main`；更新 docs/version 记录（版本仍 0.39.68）。

---

### Task 3: 部署与验收 0.39.68

- 先用现有手工窗口备份/哈希、放置 `app.py`（50/70/71）、drain、OCR 临时阻断、连续采样、50→71→70 重启、验收、恢复；更新 NOTICE/README/方案/两级/INDEX 实际哈希与回滚。
- 再用新 CLI 做一次只读 `verify`（或对未部署状态验证失败拒绝）证明工具可用；生产验收包括 `/api/cluster/deploy-gate/status` 返回结构、无秘密泄漏、当前空闲状态 idle=false（因未 engage 或恢复后 drain=false，应正确拒绝）/ engage 测试后 release 恢复。
- 完整 pytest 失败集合不变；记录部署记录并 push。
