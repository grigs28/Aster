# GPU 卡池 P0b 第二阶段实施计划（TTS 完整观测 + OCR/PADDLEOCR 队列/状态观测）

**Goal:** 在不改变任何调度/租约/模型控制行为的前提下，为 TTS 增加完整统一的只读心跳观测（本地调度器、租约等待、异步任务、本地加载、网关队列与 loading、Qwen 双路径去重），并为 OCR/PADDLEOCR 增加只读网关 serving/waiting 状态心跳；完成 P0b 队列观测范围（不宣称完整 P0/P0b 或完整 P0 验收）。

**Architecture:** 节点 BFF 在现有 `_node_domain_observation` 只读聚合中增加 TTS/OCR/PADDLEOCR 适配器。TTS 由 BFF 内存/队列计数、轻量只读等待计数、`_tts_synth_jobs`、现有 `_gateway_queue_snapshot` 组合并按 Qwen 重叠去重；不可靠/不可达跳过不伪造 0。OCR/PADDLEOCR 由网关健康接口返回只读 `serving`/`waiting` 与现有 `controller/engines/lease` 字段，BFF 读取并转换；控制器/网关不可达或字段不完整跳过。

**Spec:** `docs/GPU卡池多机调度方案-2026-12-14.md` P0b。

## Global Constraints

- P0b 只读观测：不得改变路由、租约、队列、模型加载/卸载、TTS/OCR/PADDLE 控制行为；不修 Qwen 双重准入。
- 中心不解析模型；心跳只到现有通用 `domains` 结构。
- 缺测/不可达/非法字段跳过，不伪造 0；单域异常不影响其它域。
- 不修改 `agent.py`；不实现 P2A/P2C；不宣称完整 P0/P0b。
- 基线为当前 `412 passed, 10 known failures`，失败名称不得增加。
- 每任务 TDD RED→GREEN、独立审查、版本、提交；不部署直到完整部署窗口检查通过。

## Review Focus

- TTS：本地 `tts` 目标、租约等待（`_gw_post`/`api_tts_gw`/load/preload）、async 队列、running-between-items、gateway targets/loading_total/hot 必须覆盖；本地 Qwen 与网关 qwen3-tts 重叠去重；任何来源不可达/非法字段整域跳过，不猜数；新增观测量不得引入控制调用或死锁。
- OCR/PADDLEOCR：网关 health 字段仅新增只读 serving/waiting；controller 模式下 serving/waiting 语义准确；BFF 需要 ok/字段类型校验，controller 不可达或 engines_state unknown 跳过；不改变网关调度/租约。
- 测试需走真实函数并覆盖确定性空闲 0、活动、异常/缺字段、deadline、被动性。

---

### Task 1: TTS 完整统一观测适配器（0.39.66）

**Files:**
- Modify: `app.py`（TTS 观测计数/适配器、`_node_domain_observation` 增加 TTS；必要时在 `_tts_lease_acquire`/`_tts_begin_request` 调用点增加只读计数，不改控制语义）
- Modify: `tests/test_cluster_heartbeat.py` 或新增 `tests/test_tts_observation.py`
- Modify: 文档与 NOTICE/README/INDEX

**Implementation requirements:**
1. 只读计数：新增锁保护观测计数，覆盖：
   - `_tts_lease_acquire(observe_wait=...)` 对 `api_tts_gw`、`_gw_post`、`/api/tts/load`、`_do_preload_tts` 的等待（局部调度器已覆盖的 `_tts_generation`/batch 不重复计数），只在真正阻塞/等待时计数，快速路径不计；
   - 本地 qwen 的 load/preload 在 `_tts_begin_request` 加载期间计入 active（网关 `/api/load` 已由 gateway target active 覆盖，不重复，或明确去重）；
   - async `_tts_synth_jobs` 的 `queued` 计入 queue_depth；running 且当前没有 item 在运行（between-items）计入 active 或按精确语义处理，确保不双计数；
   - 读取 `_tts["state"] == "ready"` 映射本地 loaded `qwen3-tts`。
2. 快照组合：
   - 本地 `_sched` target（`tts`）active/waiting；
   - 网关 `_gateway_queue_snapshot(timeout)` 必须可达且结构合法（`targets`、`loading_total`、合法 int），否则整域跳过 TTS；
   - gateway `qwen3-tts` active 与本地 Qwen active 去重（不得双计数）；non-qwen gateway active/waiting 独立计数；gateway waiting 全部计入 queue；loading_total 覆盖，不能空闲假 0；
   - `loaded_models` 合并本地 qwen3-tts ready 与 gateway hot（合法字符串），不猜值；
   - `lease_id/epoch` 从 `_TTS_LEASE` 只读读取（无租约空/0）；`gpu_usage={}`。
3. 测试覆盖：本地 idle（真实0）、本地 Qwen active/waiting、async queued/running-between-items、`_gw_post`/`api_tts_gw` 租约等待、本地 load/preload、gateway non-qwen active/waiting、gateway qwen 与本地重叠去重、loading_total 非零、gateway/sched/lease 异常与非法字段跳过、deadline 约束、绝不调用控制函数（load/unload/acquire/release/stop）。
4. 版本 0.39.66，文档记录覆盖边界与未部署；聚焦/完整 pytest 失败不增加；提交不 push。

### Task 2: OCR/PADDLEOCR 只读 serving/waiting 观测（0.39.67）

**Files:**
- Modify: `ocr_gateway.py`（health 只读增加 `serving`/`waiting`；cluster 模式下精确计数 waiting，controller 模式下 serving 覆盖请求、waiting 定义明确；不改控制/租约/卸载）
- Modify: `app.py`（BFF 读取 5555/5562 health 并转换 OCR/PADDLEOCR 心跳；不可达/非法跳过）
- Modify: `tests/test_ocr_gateway_controller.py` 或新增 `tests/test_ocr_paddle_observation.py`
- Modify: 文档/NOTICE/README/INDEX

**Implementation requirements:**
1. `ocr_gateway.py`：
   - `/health` 两种模式都暴露只读 `serving`（非负 int），`waiting`（非负 int）；controller 模式沿用/新增字段不能破坏现有白名单测试与不泄漏内部 request_id；
   - cluster 模式用独立 `_waiting` 计数覆盖进入正式 serving 前的等待（租约/卸载等待），`serving` 语义保持现有监控用途不变；controller 模式用 `_serving_enter/exit` 包住请求或明确计数；只加计数器，不改 ensure/touch/forward 顺序。
2. BFF：
   - 新增配置常量或 env 默认 URL `http://127.0.0.1:5555`、`http://127.0.0.1:5562`，通过禁重定向 opener 读取 `/health`，timeout 受心跳 deadline 限制；
   - OCR payload：要求 ok True、`serving`/`waiting` 合法 non-neg int（bool 拒绝）；active=serving, queue=waiting；loaded_models 依据 lease/serving 或明确未知策略；不可达/字段缺失跳过；
   - PADDLEOCR payload：要求 ok、controller.ok、engines_state=="known"、serving/waiting 合法；active=serving, queue=waiting；loaded_models 为 engines ready 的 engine 名；控制器不可达/unknown/字段缺失跳过；
   - 单域隔离，不伪造 0；不影响 IMG/VID/ASR/TTS。
3. 测试：OCR/PADDLE 真实函数 payload 空闲真实0、serving/waiting active、loaded engines、网关不可达/非200/坏 JSON/缺字段/负/bool 跳过、controller unreachable/engines_state unknown 跳过、deadline、被动性；ocr_gateway 真实/子进程测试 health 字段与 serving/waiting 行为、无内部泄漏。
4. 版本 0.39.67，文档；完整 pytest 失败名称不增加；提交不 push。

### Task 3: P0b 阶段二文档与最终验收记录（不新增版本）

- 更新 `docs/GPU卡池多机调度方案-2026-12-14.md`、`docs/两级调度设计-2026-12-11.md`、`NOTICE`、`README.md`、`docs/INDEX.md`，明确 P0b 队列观测已覆盖 TTS/ASR/OCR/PADDLEOCR（若 Task1/2完成），并保留未完成项（完整 P0 验收、P2A 权限、P2C 等）。
- 提交、推送、合并 main 后在完整空闲窗口部署 0.39.67 到 50/70/71（app.py、50 index.html 无需若未变、71 ocr_gateway.py；重启相应服务），记录真实哈希/回滚/验收。
