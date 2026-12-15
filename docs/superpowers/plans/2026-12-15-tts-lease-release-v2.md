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

- [ ] 写 RED：默认软卸载兼容；hard 退出并验证受跟踪/旧 draining 进程及 worker/aux 端口；异常不得清跟踪或报告释放。
- [ ] 写 RED：hold 校验、持久保存并幂等回显 BFF 预生成 token；hold 响应丢失后用原 token resume；同 token 幂等，异 token 与第二个 hard/soft unload 不覆盖，错误 token 不得解除；中心 release 成功但 unblock 失败可按原 token 重试。
- [ ] 写 RED：check-and-start 与 hold 并发时 `_start`/ensure/`Popen` 均不调用；枚举 speak/load/clone/design/preload/LoRA/adapter/Qwen proxy/后台 reconcile。
- [ ] 实现全局释放操作锁、持票 hold registry、严格 terminate/kill/wait/ss 核验与 `is_blocked` 门控。
- [ ] BFF 卸载 timeout 必须大于网关 drain+终止预算；超时后的重试由网关操作锁/代次保证不并发破坏。
- [ ] 联合回归、独立审查、提交并 push。

### Task 3: 生产验收与文档

**Files:** `NOTICE`、`README.md`、`docs/GPU卡池多机调度方案-2026-12-14.md`、`docs/两级调度设计-2026-12-11.md`、`docs/INDEX.md`

- [ ] 完整 pytest 顺序运行，既有失败集合不得增加；记录所有抖动与单独复验。
- [ ] 维护窗口连续三次空闲，50→71→70 部署；70/71 tts_multi 均具备同一 hard/hold 协议。
- [ ] 用受控 TTS 请求验证：获取/续租、全域卸载、端口终态、中心 release、unblock；多条目全部成功；生产恢复后 OCR/PADDLEOCR 与公开接口正常。
- [ ] 更新 NOTICE/README/方案/INDEX，三机同步文档；明确空闲宽限、其它域租约与重启凭据持久化是否仍待办。
