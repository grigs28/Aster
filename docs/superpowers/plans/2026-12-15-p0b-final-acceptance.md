# P0b 完整验收收尾实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans。每步 RED→GREEN、独立审查、push、维护窗口部署与 docs；不提前宣称完整 P0/P0b。

**Goal:** 关闭团队审查指出的 oldest_wait、真实业务队列、逐接口回源矩阵和生产非零对账四个硬缺口。

**Tech Stack:** Python 3.12、FastAPI、SQLite/openGauss、queue_sched、OCR/PADDLEOCR 只读健康来源、pytest。

**Spec:** `docs/GPU卡池多机调度方案-2026-12-14.md` 第十节与 P0b；`docs/GPU卡池P0b完整验收记录-2026-12-15.md` 的未通过结论在全部验收前保持不变。

## Global Constraints

- 观测只读，不参与租约、路由、模型或队列控制；来源缺失/非法必须 unknown 或跳过，不伪造 0。
- 不改 GPU2/3、managed_gpus、Agent 签名规则或其它无关程序。
- P2A 不提前实现；对应域在多机前仍须完成 owner 和对象定位。
- 测试不得写生产数据库；完整 pytest 顺序运行。

### Task 1: oldest_wait_s 全链路

- [x] RED：IMG/VID/ASR 取匹配目标最大 oldest_wait_s；TTS 合并本地/网关、租约等待与 async queued 最早时间；OCR/PADDLEOCR 从网关 health 传递。
- [x] 中心心跳支持可空 `oldest_wait_s`：缺字段/None=unknown，数值仅接受非负有限 int/float；旧节点不得伪装 0。
- [x] `cluster_status` 增加可空列，内存、SQLite/openGauss 写入与 `/api/cluster/status` 输出一致；前端缺字段显示 unknown。
- [x] 完整回归、独立审查、版本升级、维护窗口部署与生产只读验证。

### Task 2: OCR/PADDLEOCR 真实业务队列

- [ ] OCR 复用 Agent `ocr.status` 的 active/waiting/model，与网关 serving/waiting 明确去重；覆盖 upload HTTP 已结束但 MinerU 仍 active。
- [ ] PADDLEOCR 组合 gateway、controller ensure_waiters/inflight 与 08 UI pending_count，定义去重；任一必需来源 unknown 时不得报 0。
- [ ] loaded_models 区分 unknown 与真实空列表；补来源故障、非法字段和非零/归零测试。
- [ ] 审查、部署和真实来源只读对账；若外部服务缺只读字段，先记录阻断并提交给对方的最小契约，不修改对方程序。

执行记录（2026-12-16）：外部缺口文档与最小只读契约已提交到仓库；team agent 已完成对 Agent 白名单、网关来源、节点适配器、中心字段与前端的只读核对。结论：真实来源无共享任务 ID，当前不加入无生产者的去重代码；队列 unknown 沿用跳过心跳/stale，loaded unknown 可后续单独支持 null。详见 `docs/OCR-PADDLEOCR队列观测缺口-2026-12-16.md` 第五节。任务已实际开始并完成边界审查，Task 2 仍不通过。

### Task 3: 逐接口回源矩阵

- [x] 建立结构化 `method + 完整 path` 清单：入口、当前 sid、存储位置、expected-origin、owner、换目标失败行为、P2A 状态；包含实际内部回调、VID 管理员聚合、OCR 旁路。
- [x] 测试 FastAPI/tts/asr/OCR 实际路由与矩阵集合一致；中心路径逐条断言 `_forward_target`，OCR/PADDLEOCR 断言不经中心。
- [x] 更新矩阵与验收记录，不改变权限或路由行为。

### Task 4: 生产非零负载验收

- [ ] 每启用域制造 1 个阻塞 active + 1 个 queued，保存同一窗口原生来源与中心 active/queue/oldest_wait/loaded，结束后归零。
- [ ] OCR 包含 upload 返回后 MinerU active>0；PADDLEOCR 覆盖 UI pending；故障来源必须 unknown/stale。
- [ ] 全部阻断关闭并经独立审查后才把验收结论改为通过；否则保持未通过并记录下一轮工作。

执行记录（2026-12-16，0.39.77）：70 IMG/VID/TTS/ASR 与 71 TTS 已取得真实非零及归零样本；71 VID enabled=false，排除；71 IMG enabled=true 但 models={} 且无 ready 证据，保留；OCR/PADDLEOCR 的外部引擎/UI 任务集合仍阻断。五份证据已获独立 reviewer 只读 Approved，仅限证据内部一致性，不重放生产、不批准 Task 4 或完整 P0b，当前未通过结论不变。
