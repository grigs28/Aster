# PaddleOCR UI 接入要求

日期：2026-12-11  
提出方：Aster（中心 50 / 节点 Agent）  
对象：PaddleOCR Web UI 维护方（08，`http://192.168.0.8:5553/`）  
关联：[调度模型总览](调度模型总览-2026-12-11.md) · [OCR-MinerU 接入改造要求](OCR-MinerU接入改造要求-2026-12-11.md)

> 结论先说：**UI 不改调用链，继续只调 `71:5555` 的三个业务接口**。
> 租约、排队、加载/卸载全部由 Aster 的 OCR 域在 5555 入口内部完成，UI 不实现租约、
> 不接 Agent、不碰控制口、不拿控制口令牌。

## 一、定位与边界

PaddleOCR UI 是 MinerU 的**调用方**，不是 Aster 的域服务。

| 项 | 要求 |
|---|---|
| 业务入口 | 继续 `http://192.168.0.71:5555`，不改地址、不加网关 |
| 调用链 | `POST /api/upload_with_progress` → 轮询 `GET /api/task/{id}` → `GET /api/download_zip` |
| 租约 | UI 不实现、不申请、不释放 |
| Agent | UI 不调用 `5578`，不需要 Agent token |
| 控制口 | UI **不调用** `127.0.0.1:5557`，**不持有** `MINERU_CONTROL_TOKEN` |
| MinerU 容器 | UI 不改容器/镜像/启动脚本 |

## 二、网络路径（三条线互不相交）

| 路径 | 用途 | 调用方 |
|---|---|---|
| 08 UI → `71:5555` | 业务提交、查询、下载 | UI |
| 5555 入口 → OCR 域队列/租约 | 排队、加载、执行、卸载 | Aster OCR 域（接入后，节点内部） |
| 50 中心 → `71:5578` Agent → `127.0.0.1:5557` | 状态/加载/卸载 | Aster Agent（仅本机控制口） |

- `5557` 只绑 `127.0.0.1`，从 08 不可达；控制口令牌只在 71 本机，不给 UI、不进 UI 的 `.env`；
- UI 侧不需要、也不允许新增任何 `127.0.0.1` 控制口。

## 三、接口契约（保持不变）

以下三个接口继续由 MinerU 提供，路径、参数、返回结构不变：

1. `POST /api/upload_with_progress`
2. `GET /api/task/{id}`
3. `GET /api/download_zip`

- 结果包内容与目录结构不变（`md` / `layout.pdf` / `origin.pdf` / `json` / `images`）；
- MinerU 3.4.5 → 4.x 的兼容由 MinerU 维护方保证；如必须变更字段，提前给出映射，
  Aster 不代理 OCR 结果，UI 仍直连下载；
- 认证维持现状：5555 不新增 Aster token，UI 现有配置不变。

## 四、调度行为（分两个阶段）

### 阶段一：OCR 域接入前（当前）

- 5555 保持现有行为（MinerU 首个请求自动加载）；
- UI **无需任何改动**，可随时回滚到当前直连方式。

### 阶段二：OCR 域接入后

```text
UI 5555 请求 → OCR 域判断租约
  ├─ 有租约（本域已驻留或拿到卡）→ 需要则 load → 处理 → 返回结果
  └─ 无租约 → 请求保持 waiting（不失败、不抢卡、不自动 load）
        → 其它域用完卡、OCR 拿到租约 → load → 继续处理
```

要求：

- **无租约不得 load 抢卡**：直连 5555 的请求在未拿到租约前只排队；
- **任务期间不卸载**：`active_requests > 0` 或排队任务未完成时，unload 返回 busy；
  空闲 TTL（默认 300s）只对真正空闲生效；
- **不中途杀**：切换/让卡等在途任务自然结束；
- UI 只需识别 `waiting / loading / processing / done`，不需要知道租约细节。

## 五、优先级与队列

- OCR 域统一按 **FCFS**（先来先服务），**不接受** UI 的 `priority`（管理员 2 / API 1 / 用户 0）
  作为调度依据；UI 的优先级只影响 UI 自己的提交顺序与展示；
- 同模型请求可插队、当前目标优先、允许饿死；不抢占、不共卡；
- UI 可以继续展示自己的三级优先级，但不要假设它在 OCR 域生效。

## 六、超时与重试

- OCR 域队列等待上限 `queue_timeout`（默认 600s，可配置）；等待期间任务保持 `waiting`；
- UI 轮询上限 1800s 足够覆盖；超过队列上限仍未拿到租约的任务按超时失败处理；
- 错误与 UI 动作：

| 情况 | 返回 | UI 动作 |
|---|---|---|
| 队列等待超时 | `504`，`error=queue_timeout` | 可重试 |
| 加载失败 | `500`，`error=load_failed` | 告警并提示重试 |
| OCR 服务/控制口不可达 | `503`，`error=ocr_unavailable` | 退避后重试 |
| MinerU 业务错误 | 维持现有错误返回 | 维持现有处理 |

- 上传（600s）、轮询间隔（3s）、单次查询（15s）保持现状。

## 七、状态展示（可选）

- 阶段一：UI 用自己的队列状态即可；
- 阶段二：中心提供**只读** OCR 状态（无需 Agent token，经 `/api/status` / `/api/servers`），
  含 `loaded / unloaded / waiting / active`；UI 可选接入，不强制；
- 等待中的任务在 `GET /api/task/{id}` 返回里应带 `waiting/queued` 标识和队列位置
  （由 MinerU/OCR 域实现，UI 只展示）。

## 八、PP-OCRv6 与 5561（暂不纳入）

- `engine=ppocrv6` 继续走 `http://192.168.0.71:5561`，路径不变；
- 5561 暂**不纳入** OCR 域、不参与租约；其约 0.5G 显存按现状保留；
- 后续是否纳入单独发要求，届时 UI 无需改动（仍按 engine 选择地址）。

## 九、HPS 与受管 GPU（仅告知，与 UI 无关）

- `70` 的 GPU0/1 是 Aster 受管池；**不得在受管卡上常驻非受管进程**；
- 计划在 `70` GPU0 恢复 HPS 的话：要么注册成 Aster 的域（有租约、可被调度/卸载），
  要么移到受管池之外；否则 Aster 的 IMG/TTS 调度会与它抢卡；
- 这条不影响 UI，UI 不参与。

## 十、验收清单（UI 侧）

- [ ] 只调用 `71:5555` 的三个业务接口，不调用 `5578` / `5557`；
- [ ] UI 的 `.env` 不含 `MINERU_CONTROL_TOKEN`；
- [ ] 等待（waiting/queued）状态能识别，不误判为失败；
- [ ] 按第六节错误码决定重试/告警，不无限重试；
- [ ] 结果包目录结构不变，下载链路不变；
- [ ] 阶段一（OCR 域未接入）行为与现在完全一致，可回滚。

## 十一、待定事项（Aster / MinerU 侧，不影响 UI 先行）

1. 阶段二上线时间点（等 OCR 域队列/租约接入）；
2. `GET /api/task/{id}` waiting 状态的具体字段由 MinerU 补充，Aster 不新增字段；
3. 5561（PP-OCRv6）去留、HPS 归属，另行决策。

---

## 十二、现状研究：模型在 71、UI 在 08（2026-12-11，只研究不改动）

> 用户要求：**不修改**。本节只记录现状、调用链和兼容性结论，未改动 08 或 71 的任何配置。

### 12.1 真实调用链（浏览器不直接连 71）

```text
浏览器 → http://192.168.0.8:5553（UI 前端 + 08 后端）
         08 后端按 engine 选择上游：
           engine=mineru   → http://192.168.0.71:5555（Aster OCR 网关）
           engine=ppocrv6  → http://192.168.0.71:5561（PaddleX，未纳入 OCR 域）

UI 自己的接口（浏览器只调这些，全部在 08）：
  GET/POST /api/v1/files?engine=mineru
  GET      /api/v1/tasks/{id}
  GET      /api/v1/files/{id}/download?format=...
  GET      /api/v1/admin/settings | /api/v1/admin/test-connection   （需登录）
```

08 的 UI 版本 1.3.0，`/api/version` 报告 `engine_version = PaddleOCR-VL-1.6-0.9B`；
实际默认引擎以 08 的 `admin/settings` 为准（需 UI 管理员登录查看，本次未改）。

### 12.2 与 OCR 网关的兼容性

08 后端调 MinerU 的三个业务接口，在网关上的门控状态：

| MinerU 接口 | 网关行为 | 兼容 |
|---|---|---|
| `POST /api/upload_with_progress` | 申请租约 → `ocr.load` → 转发 | ✅ 上传时自动加载 |
| `GET /api/task/{id}` 轮询 | 直接转发，不占卡 | ✅ |
| `GET /api/download_zip` | 直接转发，不占卡 | ✅ |
| `GET /api/version` | 直接转发，不占卡 | ✅ |

结论：**08 不需要任何改动**，`MINERU_SERVICE_URL` 保持
`http://192.168.0.71:5555` 即可；网关对 08 是透明的，区别只是“上传会先申请租约”。

### 12.3 需要注意的点（都不需要现在改）

1. **上传等待上限**：GPU 被其它域占用时，上传会等到拿到租约为止（`WAIT_S=600`）；
   08 的上传超时也是 600s，边界重合。当前 71 只有 OCR，不受影响；以后上 IMG/TTS
   时要么提高 08 上传超时，要么让网关先返回任务号再排队。
2. **UI 自己的队列/优先级**：08 的 PriorityQueue 与 Aster 的 FCFS 是两套；Aster 只看
   MinerU 的 active/waiting，不读 08 的优先级。08 的行为不受影响。
3. **PP-OCRv6（5561）**：`engine=ppocrv6` 仍直连 5561，绕开网关与租约；5561 常驻约
   0.5G。当前不纳入 OCR 域、不改动；后续要纳入再单独评估。
4. **默认引擎**：若 08 的默认引擎不是 `mineru`，任务不会经过 71:5555；需在 UI 管理页
   确认（本次不登录、不修改）。
5. **验证方式（只读）**：UI 管理页的“测试连接”会打 MinerU `/api/version`（不占卡）；
   或在 UI 提交一份测试 PDF，同时看 71 的 `/control/health`：上传后 `loaded`、空闲后
   `unloaded`，即说明走的是网关链路。

### 12.4 不改动的边界

- 08：不改代码、不改 `.env`、不改超时和队列；
- 71：不改 MinerU、不改网关配置；
- 本节仅作为现状记录，后续要动时另开变更单。
