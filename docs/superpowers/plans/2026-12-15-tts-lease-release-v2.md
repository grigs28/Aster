# P1 TTS 安全释放 v2 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task。测试先行，逐项审查、push、维护窗口部署与 docs。

**Goal:** 在不中断已授权请求、不多条目 503、不提前放卡的前提下，实现 TTS 全域卸载确认、失败恢复与续租撤销后的安全回收。

**Architecture:** BFF 的租约 `users` 是唯一“已获执行权”引用计数；pending/父 job 状态不代表占卡。releasing 只阻止新租约授予，已持 token 的请求继续完成；put 在 releasing 时也递减 users，释放必须等 users=0。实际释放由唯一后台 single-flight 执行。网关 hard 卸载先验证所有进程/端口终态；hold 有明确 token 所有者，中心 release 后才由同一 token 解除。

**Tech Stack:** Python 3.12、FastAPI、queue_sched、pytest。

**Spec:** `docs/GPU卡池多机调度方案-2026-12-14.md` 第 9 节与 P1；本计划取代已撤回的 0.39.73/0.39.74 中间实现。

## Global Constraints

- 已 acquire 的 token 在 users 归零前始终有权完成；中心租约在此时不得 release。
- 等待租约的请求不是 active；不得以 pending、父 job running 或 queued item 推断真实执行。
- releasing 时新 acquire 可等待，但不能取得旧租约；put 必须继续递减匹配 token 的 users。
- 首次释放也在后台执行，不阻塞 async 事件循环；旧 release_token 不得卸载新代次。
- 网关 block/hold 必须有所有者；错误/其它 token 不得 unblock，软卸载不得解除他人 hold。
- 所有可能启动 worker 的入口都服从 blocked；不可达、draining、探测失败均不能视为已退出。
- 不改公开请求参数、Agent 或无关程序；GPU2/3 不由本计划调整。

**2026-12-16 独立终审：不 Approved。** 两位 reviewer 共确认六个待修复时序/终态问题：后台 reconcile 误清仍存活的 draining 裸 PID；hard 持操作锁等 active 导致与已准入请求互等；迟到 grant 回退 release 失败后遗失 token；同 id/epoch 重授予把 users 重置为 1；BFF 本地 worker 无监听但 PID 存活被误判 stopped；固定 1800s 不一定大于完整 hard 预算。所有项均须先 RED 复现再 GREEN，完成前不提交、不部署。

修复执行记录：网关与 BFF 分 agent 独占文件，六项均有 RED→GREEN；主会话另发现 probe=0 清理、新 Popen 掩盖旧 PID、`_start` 替换 exited Popen 三条旁路，以及已 ADMITTED 未启动请求场景，也已补齐 RED→GREEN。同 token 在 draining 中明确 409，不并发执行；BFF 下轮以原 token 恢复。主会话合并聚焦 71 passed、7 subtests，完整 791 passed、106 subtests、10 个既有失败。当前等待原 reviewer 复审，未提交、未部署。

**第二轮复审项已修复，待复审：** 配置应用在 stopping 未确认时 409 且保留身份；adopt 覆盖无监听/多 PID 扫描及 pidfd+cmdline/UID/starttime fencing，复用 PID 与未知不放卡；旧 PID 退出后 reconcile 只清旧记录，保留不同 PID 的新 Popen 跟踪；late pending 同一 grant 不得正式安装，retry 网络前复核所有权。均有 RED→GREEN，主会话合并聚焦 85 passed、7 subtests，完整 801 passed、106 subtests、10 个既有失败。未提交、未部署。

**第二轮剩余两项已修复，待最终复审：** 首次同步回退在网络前登记 pending，成功/404 才清，失败交 single-flight；同端口 listener 复用 adopted 旧 PID 时，端口兜底在 TERM 前与等待后 KILL 前均对照原始 starttime/身份，禁止旧代次发信号，复用进程自然消失后才可确认。两线程、静态 listener 与 TERM 后二次复用测试均 RED→GREEN；主会话合并聚焦 88 passed、7 subtests，完整 804 passed、106 subtests、10 个既有失败。未提交、未部署。

**完整终审三项已修复，待复审：** ticket 在 wait 前关联 admission context，load/train 使用 scoped admit，ADMITTED 未返回期间 hard 不再造成 503；adopted 非 ready/扫描未知未完整停止前禁止 Popen，proc 与 adopted 独立处理；身份未核验记录禁止任何直接 TERM/KILL。均有 RED→GREEN；主会话合并聚焦 93 passed、7 subtests，完整 809 passed、106 subtests、10 个既有失败。未提交、未部署。

**完整复审 Approved：** ready 快速路径通过 `_tts_ready_reuse_safe` 排除 scan-unknown；adopted 复用仅限 proc=None、唯一已核验记录、strict listener 同 PID 且 /proc starttime 相同、非 zombie。额外 adopted、proc+adopted 或身份不符均先停止确认。多 PID、scan-unknown 与安全唯一复用三组测试 RED→GREEN；完整发布 reviewer 明确 Approved、无剩余阻断。主会话合并聚焦 96 passed、7 subtests，完整 812 passed、106 subtests、10 个既有失败。待维护窗口部署。

## 必须实现的协议闭环

- **hold_token 由 BFF 在首次卸载前生成**，随请求发送；网关持久保存当前代次并幂等返回同一 token。响应丢失后，BFF 用原 token 查询/恢复，不得换 token 接管。
- 操作所有权覆盖 `drain → hard → hold → BFF 健康复核/中心 release → 同 token unblock` 整个代次；hold 期间其它 hard/soft unload 不得覆盖或解除 registry。同 token 幂等，异 token/unblock 明确 409/403。
- 所有 worker-start 使用原子 check-and-start：blocked 检查与启动登记必须和 hold/全局操作锁互斥，不能先查后启动插入 hold。
- acquire 等待必须在线程池/异步原语中执行，任何 async 端点不得直接在事件循环里 Condition.wait。
- 中心 acquire 在途时发生 releasing：迟到 grant 不得安装给旧 waiter；无业务 users 时必须按返回的新 lease_id/epoch 单独回收，旧 release_token 不得卸载它。
- BFF 卸载 HTTP timeout 大于网关 drain+hard 终止总预算；客户端超时后仍由 operation_id 与网关操作锁保证幂等，不能并发破坏当前代次。

## Review Focus

- keepalive 4xx 与 put 并发，users>0 时不得 release；users=0 后必须可继续。
- 两个以上异步/同步条目：条目之间允许回收或复用，但不得因 releasing 产生 503。
- hard 终止、端口探测、旧 draining 进程失败时不得释放中心租约。
- 客户端超时不得造成并发 unload；hold/unblock 必须校验 token。
- clone、preload、LoRA 等旁路不得绕过 blocked 启动 worker。

---

### Task 1: BFF 租约引用与后台 single-flight

**Files:** `app.py`、`tests/test_tts_lease_release.py`

- [x] 写 RED：users>0 的续租撤销不 release；releasing 下 put 递减；users=0 才启动回收；新 acquire 等待而非取得旧租约；同步 synth_group 与异步 job 各至少两条并强制条目间完成 release，不得 503；旧 release_token 不执行。
- [x] 写 RED：async api_tts_gw 等待租约时健康请求仍可处理；中心 acquire 在途撤销后的迟到 grant 不安装，并按新 lease_id/epoch 独立回收。
- [x] 最小实现：统一引用计数、条件等待与后台 single-flight；释放判定以 users + 实际执行计数为准，不看 pending/父 job 猜测。
- [x] 联合现有 TTS 回归，审查引用配对与事件循环行为，提交并 push。

### Task 2: 网关 hard 终态与持票 hold

**Files:** `tts_multi/gateway.py`、`queue_sched.py`、`tests/test_tts_gateway_release.py`

- [x] 写 RED：默认软卸载兼容；hard 退出并验证受跟踪/旧 draining 进程及 worker/aux 端口；异常不得清跟踪或报告释放。
- [x] 写 RED：hold 校验、持久保存并幂等回显 BFF 预生成 token；hold 响应丢失后用原 token resume；同 token 幂等，异 token 与第二个 hard/soft unload 不覆盖，错误 token 不得解除；中心 release 成功但 unblock 失败可按原 token 重试。
- [x] 写 RED：check-and-start 与 hold 并发时 `_start`/ensure/`Popen` 均不调用；枚举 speak/load/clone/design/preload/LoRA/adapter/Qwen proxy/后台 reconcile。
- [x] 实现全局释放操作锁、持票 hold registry、严格 terminate/kill/wait/ss 核验与 `is_blocked` 门控。
- [x] BFF 卸载 timeout 必须大于网关 drain+终止预算；超时后的重试由网关操作锁/代次保证不并发破坏。
- [x] 联合回归、独立审查、提交并 push。多轮审查的全部阻断均已 RED→GREEN；两位原 reviewer 与完整发布 reviewer 最终均 Approved。

执行记录：网关 agent 对 live draining PID + 无监听端口两项测试实测 RED（未发 SIGTERM、存活场景未抛 503），修复后补至终审及追加旁路；网关/reconcile/queue 聚焦 43 passed。BFF agent 对同代次 users、迟到 grant、本地 live PID/adopt 与动态预算分别 RED→GREEN，单文件 28 passed、7 subtests。主会话合并聚焦 71 passed、7 subtests。无 Popen 的 draining PID 必须经 pidfd、TTS cmdline/UID 身份核验、TERM/KILL 与 `/proc` 终态复核；reconcile/start 也不得以 probe=0 或 Popen 替换绕过旧 PID。

### Task 3: 生产验收与文档

**Files:** `NOTICE`、`README.md`、`docs/GPU卡池多机调度方案-2026-12-14.md`、`docs/两级调度设计-2026-12-11.md`、`docs/INDEX.md`

- [x] 完整 pytest 顺序运行，既有失败集合不得增加；记录所有抖动与单独复验。2026-12-16 主会话最终候选实测 813 passed、106 subtests passed、10 个既有失败（library_perf 2、tts_bff 2、tts_history 6），失败集合未增加；合并聚焦 97 passed、7 subtests passed。中间新增 identity-key mock AttributeError 已 fail-closed 修复并复验，未计入既有失败。
- [x] 维护窗口连续三次空闲，50→71→70 部署；70/71 tts_multi 均具备同一 hard/hold 协议。
- [x] 用受控 TTS 请求验证：获取/续租、全域卸载、端口终态、中心 release、unblock；多条目全部成功；生产恢复后 OCR/PADDLEOCR 与公开接口正常。实际两条 Qwen 均 200/WAV；71 released/generation=1、workers/端口=0、无 tts_service 进程，中心 active/unresolved/waiting=0。续租由既有自动化覆盖，生产只读核对租约终态。
- [x] 更新 NOTICE/README/方案/INDEX，三机同步文档；明确空闲宽限、其它域租约与重启凭据持久化是否仍待办。三机 NOTICE/INDEX/计划哈希一致；hold registry 重启恢复、其它域租约、空闲宽限与 P2A 均仍为待办。

部署事件：首次窗口已完成 drain/三次空闲采样、旧 TTS 卸载和 50→71→70 文件替换；50 因未部署 `tts_multi` 包而导入失败，立即回滚 50 app/queue 后公开入口恢复 0.39.76。70/71 新网关健康且含预算字段。新增无包导入测试 RED→GREEN 后，完整回归 813 passed、106 subtests、10 个既有失败。两位 reviewer 已批准兼容补丁；最终三机文件哈希一致、公开 version=0.39.77，生产验收与恢复完成。

Ruling: drain 状态下首次受控请求被中心 HTTP 400 正确拒绝，未加载模型；停止等待并恢复入口后才重新发起两条受控 Qwen 请求。这样不在维护 drain 中绕过放置门控，也不中断在途任务；若误判会在恢复后暴露并重新进入维护窗口。
