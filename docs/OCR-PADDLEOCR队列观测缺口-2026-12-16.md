# OCR/PADDLEOCR 队列观测缺口与外部只读契约（2026-12-16）

> 关联：[P0b 收尾计划](superpowers/plans/2026-12-15-p0b-final-acceptance.md) · [OCR 网关](OCR网关-2026-12-11.md) · [PaddleOCR UI 接入要求](PaddleOCR-UI接入要求-2026-12-11.md) · [多服务器模型级放置设计](superpowers/specs/2026-12-17-multi-server-placement-design.md) · [OCR/PADDLEOCR 中心多机接入改造要求](OCR-PADDLEOCR中心多机接入改造要求-2026-12-17.md)
> **状态：0.39.83 前只读观测缺口快照（历史基线）**。0.39.83 目标已把 OCR/PADDLEOCR 纳入中心命名空间、模型级心跳与外部契约：控制器/网关需在心跳 `models` 数组上报 `model/group_id/active/queue/oldest_wait_s/workers/available/loaded/actual_gpus/placement_adopt/center_placement`（5s 节拍，缺字段不可选，不伪造 0）；本文“直连 5555/5562、网关无 owner/任务库”等为旧现状；生产 0.39.85 已部署任务 1–9；0.39.86（任务 10）与 0.39.87（Task 9b）已实现审查通过并推送、待部署；生产路由仍静态 `domain_targets`，生产仍旧直连。本文只读记录，不修改 MinerU、PaddleOCR 控制器、08 UI 或 Agent。

## 一、当前可用来源

### OCR / MinerU

- Aster 网关 `/health`：`serving/waiting/oldest_wait_s`，只代表网关 HTTP 在途和租约/卸载等待。
- Agent `ocr.status` 当前只读实测：

```json
{"ok": true, "active_requests": 0, "waiting_requests": 0,
 "model": "mineru", "model_loaded": false, "state": "unloaded"}
```

这证明字段链路存在，但只是全零样本。尚不能证明 upload HTTP 返回后引擎 active 的采集，也没有 active+queued 的生产对账。

### PADDLEOCR

- 网关 `/health`：serving/waiting/oldest_wait_s、控制器可达性和引擎 ready。
- 控制器已有 ensure/touch/health 路径；08 UI 的 `pending_count` 尚未进入 Aster 网关健康视图。
- 不把网关 serving/waiting 当成 UI 待处理、控制器 ensure 等待和引擎执行的总和。

## 二、不能直接相加的原因

同一个 OCR 请求可能先出现在网关 waiting，再在 serving，同时 MinerU 已存在活动任务。只有计数而没有任务/请求 ID 时，简单相加会双计，简单取 max 又可能漏掉不同请求。

PADDLEOCR 还跨 UI、网关、控制器和引擎；`pending_count`、ensure_waiters、inflight 必须按同一任务集合对账，不能把四层数字相加。

## 三、需要外部提供的最小只读契约

### MinerU 控制健康

在不改变现有控制行为的前提下，健康信息需能安全提供：

- `active_task_ids`、`waiting_task_ids`：字符串数组，用于与网关请求对账；
- `oldest_wait_s`：非负有限数值，基于 monotonic；无等待为 0；
- 保留 `active_requests/waiting_requests/model_loaded/state/model`；
- 来源异常、字段缺失或任务集合不可用时明确 unknown，不返回伪造空数组。

Agent `ocr.status` 当前有字段白名单；若未来允许新增这些只读字段，必须走既有离线签名发布流程，不在本记录中直接修改。

### PADDLEOCR 控制器 / 08 UI

- 控制器健康需区分 `ensure_waiters/inflight` 的任务 ID 和 oldest_wait_s；
- 08 UI 需提供或经只读接口暴露 `pending_count` 及对应任务 ID；
- 网关 health 只读聚合这些字段，并说明与本地 serving/waiting 的 ID 去重规则；
- 任一必需来源 unknown 时，全域队列状态为 unknown，不能降级成 0。

## 四、Aster 侧后续验收

1. 先由 fake 来源测试 ID 去重、unknown、非零/归零，不访问生产；
2. 生产 OCR 必须取得“upload HTTP 已结束、MinerU 仍 active”的同窗口样本；
3. PADDLEOCR 必须覆盖 UI pending、controller ensure 等待和引擎 inflight；
4. 在外部契约未提供前，P0b Task 2 保持阻断，不修改外部程序，也不签收完整 P0/P0b。

## 五、Aster 适配边界只读审查（2026-12-16）

team agent 对现有实现与数据类型核对后确认：

- OCR/PADDLEOCR 网关当前只保存 serving/waiting 计数，没有可用于跨来源去重的共享任务 ID；Agent `ocr.status` 白名单也没有 active/waiting task IDs 与 oldest_wait_s。
- 节点适配器当前把网关局部 serving/waiting 写入全域 active/queue；来源不可达时已有“跳过该域心跳”的隔离路径。队列来源不完整时，后续应沿用跳过心跳，让中心/前端呈现 unknown 或旧心跳 stale，不扩大 active/queue 的可空迁移。
- 中心当前把缺失或 None 的 active/queue 规范化为 0，loaded_models 缺失/None 也变成 []。若后续需要显式表达 loaded unknown，应单独支持 JSON null；真实空列表仍用 []。该改动尚未实施，不在外部契约缺失时加入没有真实生产者的去重函数。
- 原始任务 ID 不应直接暴露到绑定 0.0.0.0 的网关 health；未来应在网关内按 ID 去重，只公开聚合计数与 oldest_wait_s。
- 当前未修改 Agent、ocr_gateway、app 或前端。真实 ID 去重、生产非零对账和 Task 2 通过仍依赖上述外部最小只读契约。
