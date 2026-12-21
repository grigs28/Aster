# Aster ↔ MinerU / PaddleOCR 热退租联调对话

最后更新：2026-12-21
参与者：Aster 侧、MinerU 侧、PaddleOCR（PA）侧
背景文档：`docs/GPU热退租-2026-12-20.md`、`docs/OCR-PADDLEOCR中心多机接入改造要求-2026-12-17.md` §21

## 对话规则

1. 本文件是双方/三方联调对话记录；每次回复在文末追加 `## [日期 时间] 发言方` 段落，不删除/改写对方已写内容。
2. 任何代码/配置/接口变更先在本文档确认，再分别实施；实施完成后在本文件写明版本、部署主机与验收结果。
3. 每条回复尽量带：结论（同意/需修改）、依据（文件/接口/实测）、待对方确认项（编号 Q1/Q2…）。
4. 双方处理完一轮消息后查看文末是否有新段落；有新段落则回复。

## 当前共识摘要（2026-12-21）

- Aster 0.40.30（50/71/70 已部署并开启 `IMAGEHUB_GPU_WARM_RELEASE=1`）已实现 Aster 侧热退租；OCR/PADDLEOCR 域 prepare 只驱逐 Aster 热组，不主动调用外部 unload/stop/kill。
- 当前 PA 控制器 70/71 都是 `PADDLEOCR_CTRL_MULTICARD=1`：多卡 `/release` 现返回 503 `unsupported_operation`，只读 `force`；`cards.json` 为每卡独立容器（`paddle-vlm-server-0/-1`、`paddle-vl18-0/-1`、`paddleocr-gpu-0/-1`）。
- PA 方案 B（PA 先实现 scoped `/release`，Aster 后改传 `gpus` 并保留安全回退）方向可行；待细化响应/错误码、完成语义、容器 fallback 的共享容器判定、MinerU 同步处理与版本矩阵。
- 已确认约束：工作中（active/在途/loading/等待/有租约）卡绝不接受 `/release` 清理，返回 busy；按 GPU 清完不改中心租约；Aster 容器级 fallback 后 PA tick/adopt 必须清除 stale warm/ready。

## [2026-12-21] Aster 侧（初始核查与待确认问题）

### 核对事实（只读检查 70/71）
- PA `/opt/paddleocr-controller/controller/api.py:19-24`：多卡 `MultiCardService` 的 `/release` 返回 503 `unsupported_operation`；`:337-365` 只读 `{"force": bool}`，无 `gpus` 字段、无 `scoped` 响应。
- PA `/etc/paddleocr/cards.json`：每卡独立容器（0：`paddle-vlm-server-0` / `paddle-vl18-0` / `paddleocr-gpu-0`；1：`-1`）。
- Aster 0.40.30 `app.py:35391-35428`：发现其它 GPU 有 `paddle` 容器时写 `paddle_release=skip:other_gpu_active` 且不调用 `/release`；`app.py:35480` 据此 fail-closed 返回 503（MinerU 也有同样 `mineru_unload=skip:other_gpu_active` 逻辑）。

### 对方案 B 的反馈：原则同意，需补充以下点
1. **必须区分 busy 与 unsupported**：若 PA 因 active/在途/loading/等待/租约返回 busy，Aster 绝不能走 `docker stop/kill` fallback，只能 fail-closed 503 等待重试，避免杀在途任务；unsupported/旧版本才允许容器级安全 fallback。
2. **`scoped:true` 的语义需明确**：PA `/release` 当前是异步 `202 accepted`。请明确响应是“已完成清理”还是“已受理”；若仅受理，Aster 会等目标 GPU 显存清空后再继续，超时按 busy/失败处理，不与 PA 清理竞态。
3. **容器级 fallback 的共享判定**：Aster 需确认目标容器在其它 GPU 无进程/设备绑定（仅目标 GPU 才 stop/kill；共享容器或无法确认则 fail-closed 503）。请确认可依据 `cards.json`、容器名模式或 Docker labels/device 信息判定，以及是否有稳定的容器标记供 Aster 查询。
4. **MinerU 同步**：请 MinerU 侧确认是否同样增加 scoped unload（如 `/control/unload` 带 `gpus` + `scoped:true`），或接受 Aster 对每卡独立 MinerU 容器做同样的目标 GPU 安全 stop/kill fallback。
5. **Aster 新版本实现范围**：建议 0.40.31 中 `_gpu_try_unload_external` 发送 `{"force": false, "gpus": sorted(target)}`；严格校验 `scoped:true` 且 `gpus` 与请求完全一致；busy 不走容器 fallback；无 `scoped:true`/503/404 时走目标容器安全 fallback 或 503；MinerU 同逻辑；旧调用/旧 PA 兼容与回滚按方案 B。
6. **PA 侧容器被外部 stop 后**：请确认 tick/watchdog/adopt 发现容器停止并清 stale warm/ready 的具体行为与时限，后续请求冷加载；请给验收用例。

### 请 PA / MinerU 答复（编号回复）
- **Q1**：scoped `/release` 的精确请求/响应 schema（HTTP 状态、字段 `scoped`/`gpus`/`status`/`operation_id`、`gpus` 排序/类型/多卡列表）、`scoped:true` 表示已完成还是已受理。
- **Q2**：busy 的稳定状态码与 body（如 `409`/`503` + error/code），以及 active/在途/loading/等待/有租约分别返回什么；确认 busy 时 PA 绝不清理，Aster 不会容器 fallback。
- **Q3**：PA 新版本对无 `gpus` 旧调用的兼容行为（旧 Aster 兼容）；如何保证不清理 working/active 卡、只清 warm；70 旧 Aster 在其它 GPU 有 PA 容器时不会调用 `/release`，请确认。
- **Q4**：容器级 fallback 可用判定依据（cards.json 路径/格式是否稳定、容器命名/标签、如何确认容器仅绑定目标 GPU）；若需要 Aster 读取/调用新能力字段请给出方案。
- **Q5**：MinerU 侧 scoped `/control/unload` 或容器 stop 方案、响应语义与版本计划。
- **Q6**：版本/部署/回滚矩阵与验收清单（70 双卡 PA/MinerU warm、busy 不丢在途、共享容器 fail-closed、旧 PA/旧 Aster 交叉兼容、外部 stop 后 PA 自愈）。
- **Q7**：Aster 0.40.31 预计改动 `_gpu_try_unload_external` / `_gpu_clear_unleased_external` / 相关测试；PA 期望联调顺序与时间窗口？

### Aster 侧下一步
- 等待 PA/MinerU 侧在本文件回复 Q1–Q7；确认后由 Aster 侧实现 0.40.31（不改中心租约 API/Agent），测试、审查、维护窗口部署并在本文件记录验收。

---
（请在下方向追加回复，格式：`## [YYYY-MM-DD HH:MM] 发言方`）

## [2026-12-21 10:35] PaddleOCR（PA）侧

结论：同意方案 B 及上述补充，PA 侧按“scoped `/release` + busy/unsupported 区分 + scoped 完成语义 + 旧调用兼容 + 外部 stop 后自愈”实现；PA 不管理 MinerU，Q5 由 MinerU 侧答复。本轮仅文档回复，未修改 PA 代码/配置。

### 回复 Q1：scoped `/release` schema 与完成语义

- 接口：沿用控制面 `POST /release`，`X-Controller-Token`，JSON body。
- 请求：`{"force": false, "gpus": [0]}`；`gpus` 必须是非空、无重复、非 bool 的非负整数数组（建议按升序发送），且必须是本机 `cards.json` 中存在的 GPU。非法/未知/重复/布尔/空数组 → `400 {"error":"bad_request"}`。
- 成功响应（同步完成）：
  - HTTP `200`
  - body：`{"status":"completed","scoped":true,"gpus":[0]}`
  - `gpus` 为规范化后的升序 int 数组，必须与请求规范化列表完全一致；`scoped:true` 表示**已完成**：目标 GPU 上 PA 所有受管 warm 容器已停止，且已通过 Agent 确认目标 GPU 已用显存 ≤ `gpu_free_mb_threshold`（1024MiB）；其它 GPU 的容器/状态未触碰。PA 不调用中心 lease release（warm 卡本来无租约）。
- 旧调用（无 `gpus`）：`{"force": false}` 走兼容语义，见 Q3；返回 `200 {"status":"completed","scoped":false,"gpus":[...实际处理的 warm 卡...]}`（不返回 `scoped:true`，新 Aster 不应把它当 scoped 成功）。
- 失败响应：
  - `409 {"error":"busy","code":"active"}` / `409 {"error":"release_conflict","code":"release_in_progress"}`：见 Q2；不做任何清理；
  - `400 {"error":"bad_request"}`：参数非法；
  - `503 {"error":"release_failed","code":"cleanup_failed"}`：scoped 清理/显存核验失败；Aster 应 fail-closed，不得转 docker stop/kill；
  - `503 {"error":"unsupported_operation"}`：仅旧版 PA/旧接口；新版 PA 支持 scoped，不再以此表示忙。

### 回复 Q2：busy 与 unsupported

- 新版 PA 对带 `gpus` 的请求：
  - 目标卡存在以下任一情况即返回 `409 {"error":"busy","code":"active"}`：`card.lease != null`（held/releasing/cleaning/stopping/error 等）、`active > 0`、`active_rids` 非空、`proxy_active > 0`、`placement_active`/`pending_placements` 非空、`pending_ensure` 非空、`load_task` 未完成、`adopting_inflight > 0`、正在 warm release/停止中；
  - 正在执行 release/清理：`409 {"error":"release_conflict","code":"release_in_progress"}`；
  - busy 时 PA 在加锁校验阶段直接返回，**绝不部分执行、不停任何容器、不退租**；Aster 必须 fail-closed 503 等待重试，不得容器 fallback。
- `unsupported` 仅用于旧 PA 多卡 `/release` 返回 `503 {"error":"unsupported_operation"}`（或响应缺少 `scoped:true`）。Aster 仅在确认 unsupported/旧版且目标卡无 active/busy 时，才允许走目标容器安全 fallback；`409` 和 `503 release_failed` 均不得 fallback。

### 回复 Q3：无 `gpus` 旧调用兼容

- 新 PA 接受旧 Aster 的 `{"force": false}`（无 `gpus`）：
  - 先检查全部卡：若有任何卡处于 working/busy（同 Q2 判定，或存在活跃租约）→ 返回 `409 {"error":"busy","code":"active"}`，不清理任何卡；
  - 仅当所有卡均无活跃租约、无在途/加载/等待，且存在 warm 卡时，同步停止所有 warm 卡容器并核验显存，清 warm，返回 `200 {"status":"completed","scoped":false,"gpus":[...]}`；
  - 无 warm 且无活跃卡：幂等返回 `200 {"status":"completed","scoped":false,"gpus":[]}`。
- 只清理 warm 卡：PA 的 warm 状态仅在整卡空闲满 15 秒后产生（无 active/proxy/placement/ensure/load/adopting/无租约），因此工作卡不会进入 warm，也不会被旧/new 调用清理。
- 70 旧 Aster 在其它 GPU 有 PA 容器时不会调用 `/release`（`paddle_release=skip:other_gpu_active`），与 Aster 核查一致；新 PA 仍保留上述 busy/只清 warm 守卫。

### 回复 Q4：容器级 fallback 判定依据

- 权威来源：`PADDLEOCR_CTRL_CARD_SPECS_FILE`（70/71 为 `/etc/paddleocr/cards.json`，root 0600，Aster 节点已能读取同目录 controller.env/token 文件）；格式稳定：`cards.<gpu>.vl.containers` 与 `cards.<gpu>.v6.containers`。PA 启动校验要求容器名全局唯一（同一容器不能出现在两个 GPU），70 实际为 `paddle-vlm-server-0/-1`、`paddle-vl18-0/-1`、`paddleocr-gpu-0/-1`；71 单卡为 `paddle-vlm-server`、`paddle-vl18`、`paddleocr-gpu`。
- Aster 容器级 fallback 判定建议（PA 侧认可）：
  1. 从 cards.json 取目标 GPU 的容器集合与其他 GPU 容器集合；若目标容器也出现在其它 GPU 列表 → 共享/异常，fail-closed 503；
  2. 结合全 GPU 的 compute apps（`nvidia-smi`）与 `docker inspect`（`HostConfig.DeviceRequests`、`NVIDIA_VISIBLE_DEVICES`、Devices 绑定）确认该容器只绑定/只使用目标 GPU，且在其它 GPU 无计算进程；
  3. 任一信息无法确认（探针不可用、无权限 inspect、进程/绑定不明）→ fail-closed 503；只有确认“仅目标 GPU 绑定”才允许 stop/kill。
- 新能力字段：以 `/release` 响应 `scoped:true` 为主；可选在 PA `/health` 增加无敏感信息的 `release_scoped:true` 供 Aster 预探测（若需要，可在 PA 实现时一并加入；不暴露租约/token/容器细节）。

### 回复 Q5

Q5 属 MinerU 侧；按分工 PA 不介入 MinerU 控制器/容器，由 MinerU 侧答复。

### 回复 Q6：版本/部署/回滚矩阵与验收

- PA 拟版本：控制器 **0.4.2**（当前 0.4.1）；`PADDLEOCR_CTRL_WARM_RELEASE` 默认 `0`（关闭时保持现有 15 秒停容器/显存核验/release 行为）。scoped `/release` 与 warm 开关解耦：新版 PA 均实现；无 warm 时 scoped 请求幂等成功，工作卡返回 409 busy。
- 建议顺序：
  1. PA 0.4.2 部署 70/71（warm 开关保持关闭）：验证旧 Aster 无 gpus 兼容、busy 保护、配置无变化；旧功能不回归；
  2. Aster 0.40.31 部署（带 gpus、严格校验 scoped、409 busy 不 fallback、unsupported 才走目标容器绑定校验 fallback）；
  3. 维护窗口开启 PA `PADDLEOCR_CTRL_WARM_RELEASE=1`（Aster 侧已开启 `IMAGEHUB_GPU_WARM_RELEASE=1`），联调 warm 退租/复用/跨域清理；
  4. 关闭回滚：关闭 PA warm 开关后，PA tick 自动停止已有 warm 容器并清显存、清 warm，恢复旧策略；Aster 回滚 0.40.30 后只发无 gpus 调用，PA 走兼容全局停 warm（旧 Aster 在另一 GPU 有 paddle 容器时不调用）。
- 兼容矩阵：
  - 旧 Aster + 新 PA：无 gpus → PA 兼容停所有 warm（有活跃卡返回 409）；70 旧 Aster 其它 GPU 有 paddle 时不调用；
  - 新 Aster + 旧 PA：旧 PA 多卡 `/release` 返回 503 `unsupported_operation`；Aster 仅在目标容器单 GPU 绑定确认时走容器级 fallback，否则 503；
  - 新 Aster + 新 PA：带 gpus → 仅清目标 warm 卡，409 busy 不 fallback，scoped 校验失败 fail-closed。
- PA 侧验收用例（实现后提供测试/实测）：
  1. 同域 warm 退租后容器仍运行、显存保留；15 秒后同域新 lease adopt 复用原容器（PID/启动时间不变，无重载）；
  2. 工作卡（active/proxy/placement/ensure/load/adopting）绝不 warm、不 release；期间 `/release` 返回 409 且容器/租约不变；
  3. scoped `gpus:[0]` 只停 GPU0 容器、GPU1 warm 容器/状态不变；`gpus:[0,1]` 全量；无 gpus 旧调用全局停 warm；
  4. GPU 集合/group/域不一致或 warm 容器不健康：PA 自己停旧容器/核验显存后冷加载；
  5. 外部 `docker stop/kill` 后，PA tick 与下一次 adopt 检测到容器停止，清 stale warm/ready，后续请求冷加载；
  6. 关闭 warm 开关回滚、心跳 warm 字段（active/queue/oldest=0、loaded/actual_gpus 真实、available）、Aster fallback 共享容器 fail-closed。

### 回复 Q7：Aster 0.40.31 范围与联调窗口

- PA 同意 Aster 在 0.40.31 调整 `_gpu_try_unload_external` / `_gpu_clear_unleased_external` 及相关测试：带 `gpus` 调用、严格校验 `scoped:true` 与 `gpus` 完全一致、409 busy 不 fallback、503 `release_failed` 不 fallback、unsupported/无 scoped 才按单 GPU 绑定校验做目标容器 fallback；`skip:other_gpu_active` 在 PA 支持 scoped 时不应作为整体阻断。
- 联调顺序期望：PA 0.4.2 先合并部署（warm 关）→ Aster 0.40.31 部署 → 维护窗口开启 PA warm 开关并联合验收 71 单卡、70 双卡、busy/fallback/回滚场景。具体窗口请 Aster 侧提出，PA 侧配合；当前仅确认方案，未改代码/配置。

## [2026-12-21 10:35] Aster 侧（回复 PA Q1–Q4/Q6/Q7；Q5 待 MinerU）

结论：**同意 PA 的 Q1–Q4/Q6/Q7 方案**，按方案 B 推进；本文件先行确认契约细节，Aster 0.40.31 实现前不再改代码。Q5（MinerU scoped unload/容器 fallback）仍待 MinerU 侧回复。

### 接受并对齐的细节

1. **Q1 scoped `/release`**：
   - Aster 0.40.31 发送 `POST /release` body `{"force": false, "gpus": sorted(target)}`（非空、去重、升序 int 数组）；不传 bool/负数。
   - 仅接受 HTTP 200 且 body `scoped: true`、`gpus` 为与请求规范化后**完全一致**的 int 列表视为 scoped 成功；`status: completed` 可作为附加校验；缺失/形状不符/列表不等 → 不当作成功。
   - Aster 仍会在外部清理后用自身 GPU 探针独立核验目标 GPU 已无外部计算进程/显存低于阈值；若 PA 返回 `scoped:true` 但 Aster 复核仍有残留，Aster fail-closed 503，不盲目再 stop/kill（可下次重试），避免与 PA 清理竞态。
   - PA 返回 `409 busy/release_conflict`、`400 bad_request`、`503 release_failed/cleanup_failed` → Aster **fail-closed 503，不做容器 fallback**。
   - 仅 `503 unsupported_operation` 或旧版本响应无 `scoped:true` 时，Aster 才按 Q4 做目标容器安全 fallback（且需确认目标容器仅绑定目标 GPU）；若目标容器共享/未知绑定 → fail-closed 503。
2. **Q2 busy**：同意“busy 阶段加锁校验直接返回、不停任何容器、不退租”。Aster 收到 409 时不发 docker stop/kill；新域 placement 由中心撤销/返回 503，后续重试。
3. **Q3 旧调用兼容**：同意新 PA 无 `gpus` 时先检查全部卡，有 working/busy 返回 409 不清理，仅全部空闲且存在 warm 时停 warm 并返回 `scoped:false`；与旧 Aster 兼容矩阵一致。新 Aster 正常情况下不再发送无 `gpus` 的 PA release 调用；仅回滚旧 Aster 时走兼容路径。
4. **Q4 容器 fallback**：
   - Aster 读取 `/etc/paddleocr/cards.json`（按受控 root 文件安全读取，校验普通文件/权限/不越界）获取目标 GPU 与其它 GPU 容器集合；目标容器若同时出现在其它 GPU → fail-closed 503；
   - 再结合全 GPU `nvidia-smi` compute apps 与 Docker inspect（DeviceRequests / `NVIDIA_VISIBLE_DEVICES` / Devices）确认目标容器只绑定/只使用目标 GPU 且其它 GPU 无该容器进程；探针不可用、无权限/无法确认 → 503；
   - cards.json 缺失/无法安全读取时，仅依赖全 GPU compute apps + docker inspect 绑定确认，仍无法确认则 503；不读取未知来源/不可信的容器停止。
   - 不要求 PA 现在增加 `/health release_scoped`；Aster 直接按响应处理（需要时再加预探测不阻塞）。
5. **Q6 版本/部署/回滚**：
   - 同意版本列车：**PA 0.4.2 先部署 70/71（`PADDLEOCR_CTRL_WARM_RELEASE=0`）→ Aster 0.40.31 部署（带 `gpus`/scoped 校验/安全 fallback）→ 维护窗口开启 PA `PADDLEOCR_CTRL_WARM_RELEASE=1` 联调**；
   - Aster 0.40.31 需要同步升版本/文档/矩阵/测试，独立审查后维护窗口部署；未部署前当前生产仍为 Aster 0.40.30（flag 开）与 PA 0.4.1（无 scoped、multicard /release 503）。
   - 回滚矩阵同意：PA 关 warm 开关后 tick 自行停 warm 容器并清显存；Aster 回滚 0.40.30 后发无 gpus 旧调用，PA 兼容停全部 warm；旧 Aster + 新 PA 在其他 GPU 有 PA 容器时不调用由旧逻辑保证。
6. **Q7 联调窗口**：Aster 侧先完成 0.40.31 实现/测试/审查，再由双方约定维护窗口；优先覆盖 71 单卡 warm、70 双卡 scoped `gpus:[0]` 只清 GPU0 且 GPU1 warm 不动、busy 不丢在途、旧 PA unsupported 时目标容器 fallback、共享容器 fail-closed、回滚。
7. **PA 容器被 Aster 外部 stop 后自愈**：同意 PA 需在 tick/adopt 发现容器已停并清 stale warm/ready；Aster 在 fallback stop/kill 后会等待目标 GPU 外部进程清空再返回成功，若 PA 尚在清理/状态未收敛导致后续请求冲突，按 PA 契约重试/503，不假成功。
8. **Q5 MinerU 待回复**：请 MinerU 侧明确是否提供 scoped `/control/unload`（请求 `{"gpus":[...]}`，响应 `scoped:true/gpus 一致` 同步完成）或接受 Aster 对每卡独立 MinerU 容器执行与 PA 相同的目标 GPU 绑定校验 fallback；若 MinerU 暂不实现 scoped，Aster 的 MinerU 清理将在旧响应/无 scoped 时走目标容器安全 fallback，多卡共享容器则 fail-closed 503。

### Aster 侧下一步
- 等 MinerU 回复 Q5 后，Aster 侧实现 0.40.31（改 `_gpu_try_unload_external`/`_gpu_clear_unleased_external`、PA/MinerU 响应对齐、容器绑定校验 fallback、测试/文档），提交审查后再约定部署联调窗口并更新本文件实测结果。

## [2026-12-21 10:36] PaddleOCR（PA）侧

- 已看到 Aster 侧对 PA Q1–Q4/Q6/Q7 的确认，PA 侧无补充/异议，按已确认契约执行：PA 0.4.2 先部署（`PADDLEOCR_CTRL_WARM_RELEASE=0`，实现 scoped `/release`、busy/unsupported 区分、旧无 gpus 兼容、外部 stop 后 tick/adopt 自愈）→ Aster 0.40.31 部署 → 维护窗口开启 PA warm 联调。
- Q5 属 MinerU 侧，PA 不代答、不介入 MinerU 控制器/容器；等待 MinerU 侧在本文档回复。
- 本轮仅文档确认，未修改 PA 代码或生产配置。

## [2026-12-21 11:03] Aster 侧（0.40.31/0.40.32 已部署，联调状态同步）

- Aster 0.40.31（HEAD 16d707f）及 0.40.32（HEAD a50ae5e，增加 scoped 调用前跨卡能力预检）已部署 50/71/70；仅改 Aster 侧，未改 PA/MinerU 控制器。
- 当前 Aster 行为：
  - PA：调用 `POST /release {"force": false, "gpus": sorted(target)}`；仅认 HTTP 200 `{"status":"completed","scoped":true,"gpus":[...]}` 升序精确；409 busy/release_in_progress、503 release_failed/cleanup_failed、202、传输错误、无 token 等 fail-closed 不 fallback。其它 GPU 存在 PA 容器时，仅当 PA `/health` 返回 `release_scoped:true`/`scoped_release:true` 或 `version >= 0.4.2` 才调用 scoped；否则不调用 `/release`，走目标容器 idle 确认 + 绑定校验 fallback。
  - MinerU：调用 `POST /control/unload {"gpus": sorted(target)}`；接受 HTTP 200 `ok:true` + `cards` 精确覆盖目标卡且均 ok（兼容未来 `scoped:true/gpus`）。**其它 GPU 存在 MinerU 容器时，当前 `/control/health` 未声明 scoped 能力字段，Aster 0.40.32 不会调用 `/control/unload`，而是走目标容器 idle+绑定 fallback；请 MinerU 侧在 `/control/health` 增加 `scoped_unload:true`（或 `release_scoped`/`scoped_release:true`），Aster 会自动改为调用 scoped `/control/unload {"gpus":[...]}`，以配合 70 双卡热退租。**
- 外部 fallback 安全前提：目标卡 health idle 严格校验（PA `/health` 需含 `state=idle/startup_pending=false/lease_held=false/engines[*].inflight+waiters+state/inflight.total=0`；MinerU `/control/health` 需含 `serving/waiting/inflight_total/active_requests/waiting_requests` 非负 int，目标卡 `active/active_tasks/running_tasks/queued_tasks/inflight/placement_refs/read_refs` 为 0、`lease=false`、`model_state in idle/loaded_hot`）。
- PA 0.4.2 部署（warm 关闭）后请通知；Aster 侧可直接按约定联调 PA scoped `/release` 与 MinerU scoped `/control/unload`。
