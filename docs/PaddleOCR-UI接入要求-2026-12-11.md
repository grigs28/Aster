# PaddleOCR UI 接入要求

日期：2026-12-11（2026-12-12 修订：三引擎）  
提出方：Aster（中心 50 / 节点 Agent）  
对象：PaddleOCR Web UI 维护方（08，`http://192.168.0.8:5553/`）  
关联：[调度模型总览](调度模型总览-2026-12-11.md) · [OCR-MinerU 接入改造要求](OCR-MinerU接入改造要求-2026-12-11.md) · [PaddleOCR 三引擎部署方案](PaddleOCR-三引擎部署方案-2026-12-11.md)

> 结论先说：**UI 不改代码、不改调用链**，只改两个服务地址（管理后台配置）。
> OCR 域里有 **三个引擎**：`mineru`、`paddleocr-vl 1.6`（`vl16`）、`ppocrv6`。
> 中心只发一个 OCR 租约，三引擎的竞争由 Aster 网关内部串行；UI 不实现租约、
> 不接 Agent、不碰控制口、不拿控制口令牌。

## 一、定位与边界

PaddleOCR UI 是 OCR 引擎的**调用方**，不是 Aster 的域服务。UI 里有三个引擎选项：

| UI 引擎 | 实际后端 | 当前入口 | 目标入口 |
|---|---|---|---|
| `mineru`（默认） | MinerU 容器 | `71:5555`（Aster 网关） | 不变 `71:5555` |
| `ppocrv6` | PaddleX OCR pipeline | `71:5561`（直连） | `71:5562`（Aster 网关） |
| `vl16` | PaddleOCR-VL 1.6 | 未部署 | `71:5562`（Aster 网关） |

| 项 | 要求 |
|---|---|
| 业务入口 | `mineru_service_url`、`ocr_service_url` 在 UI 管理后台改；不改代码 |
| 租约 | UI 不实现、不申请、不释放 |
| Agent | UI 不调用 `5578`，不需要 Agent token |
| 控制口 | UI **不调用** `127.0.0.1:5557`，**不持有** `MINERU_CONTROL_TOKEN` |
| 容器/模型 | UI 不改 MinerU、PaddleX、VL 的容器/镜像/启动脚本 |

## 二、网络路径

```text
浏览器 → 08:5553（UI 前后端）
08 后端 → 71:5555（mineru_service_url，Aster 网关）→ MinerU 7860
08 后端 → 71:5562（ocr_service_url，Aster 网关）
             ├→ PP-OCRv6  7861
             └→ VL 1.6    7862
50 中心 → 71:5578 Agent → 127.0.0.1:5557（MinerU 控制口）
```

- 三个引擎只绑回环，对外只有网关；`5557` 从 08 不可达；
- UI 侧不需要、也不允许新增任何 `127.0.0.1` 控制口。

## 三、接口契约

### 3.1 MinerU（`mineru_service_url`）

路径、参数、返回结构不变：

1. `POST /api/upload_with_progress`
2. `GET /api/task/{id}`
3. `GET /api/download_zip`

结果包目录结构不变（`md` / `layout.pdf` / `origin.pdf` / `json` / `images`）。

### 3.2 PP-OCRv6 / PaddleOCR-VL（`ocr_service_url`）

- 两个引擎共用 UI 的同一个 `ocr_service_url`；PaddleX serving 的接口是
  `POST /ocr` + `GET /health`（VL 采用同样的 serving 形态）；
- **08 到底是按路径还是按 `engine` 字段区分 vl16/ppocrv6，正在抓包确认**
  （见第十一节阻塞项）；结论出来前，`ocr_service_url` 的拆分方式不最终定稿；
- UI 不需要知道引擎在哪个端口，只需要一个 `ocr_service_url`。

### 3.3 认证

维持现状：两个入口都不新增 Aster token；UI 现有配置不变。控制口令牌永远不给 UI。

## 四、调度行为

中心只发一个 `(srv-d314847b, OCR)` 租约；网关持有租约期间，**引擎互斥**：

```text
UI 请求 → 网关
  ├─ 目标引擎已驻留 → 直接转发
  ├─ 目标引擎未驻留 → 等当前引擎在途归零 → 退掉当前引擎 → 启动目标引擎
  │                      → health 通过 → 转发
  └─ 没租约（其它域占卡）→ 请求 waiting，不加载、不抢卡
```

要求：

- **无租约不得加载/启动引擎**；
- **引擎不并发**：同一时刻只有一个引擎驻留（MinerU 和 PaddleOCR 不会同时跑）；
- **任务期间不卸载/停止**：在途请求归零后才切换；
- UI 只需识别 `waiting / loading / processing / done`，不需要知道租约和引擎细节。

## 五、优先级与队列

- OCR 域统一按 **FCFS**，**不接受** UI 的 `priority`（管理员 2 / API 1 / 用户 0）作为调度依据；
- 非当前引擎的请求在**网关内排队**，等当前引擎让出后切换；
- UI 可以继续展示自己的三级优先级，但不要假设它在 Aster 生效。

## 六、超时与重试

- 网关等待上限 `queue_timeout`（默认 600s）；等待期间任务保持 `waiting`；
- **引擎切换会额外耗时**：MinerU load 约 1–20s；PaddleX 容器启动/加载数十秒；
  UI 的上传超时 600s、轮询 1800s 足够覆盖；
- 错误与 UI 动作：

| 情况 | 返回 | UI 动作 |
|---|---|---|
| 队列等待超时 | `504`，`error=queue_timeout` | 可重试 |
| 引擎启动/加载失败 | `503`，`error=engine_unavailable` / `load_failed` | 告警并提示重试 |
| 引擎不可达 | `503`，`error=ocr_unavailable` | 退避后重试 |
| 业务错误 | 维持现有错误返回 | 维持现有处理 |

## 七、状态展示（可选）

- UI 用自己的队列状态即可；
- Aster 看板会显示 OCR 域当前驻留的引擎（mineru / ppocrv6 / vl16）与状态；
- 等待中的 MinerU 任务在 `GET /api/task/{id}` 返回 `waiting/queued`（已实现），UI 只展示。

## 八、引擎地址怎么配（只改管理后台）

| UI 配置项 | 现在 | 切换后 |
|---|---|---|
| `mineru_service_url` | `http://192.168.0.71:5555` | 不变 |
| `ocr_service_url` | `http://192.168.0.71:5561` | `http://192.168.0.71:5562` |
| `acad_service_url` | 不变（DWG/DXF，与 OCR 无关） | 不变 |

- 只改配置，不改代码；
- 切换前 5561 的旧 `paddleocr-gpu` 容器保持不动，可随时回滚；
- VL 1.6 与 PP-OCRv6 都由 `ocr_service_url` 承载，UI 不需要新增配置项。

## 九、HPS 与受管 GPU（仅告知，与 UI 无关）

- `70` 的 GPU0/1 是 Aster 受管池；不得在受管卡上常驻非受管进程；
- HPS 要么注册成 Aster 的域，要么移到受管池之外；不影响 UI。

## 十、验收清单（UI 侧）

- [ ] 三个引擎（mineru / ppocrv6 / vl16）各跑一份 PDF，结果正确；
- [ ] 只改 `mineru_service_url`、`ocr_service_url` 两个配置，不改代码；
- [ ] UI 的 `.env` 不含 `MINERU_CONTROL_TOKEN`，不调用 `5578` / `5557`；
- [ ] 同时提交 MinerU 和 PaddleOCR 任务时串行执行，不并发驻留；
- [ ] 等待（waiting）状态能识别，不误判为失败；
- [ ] 按第六节错误码决定重试/告警；
- [ ] 回滚：`ocr_service_url` 改回 5561、启动旧容器，UI 无感。

## 十一、阻塞项与待定（不影响 UI 先行）

1. **`ocr_service_url` 的调用形态（阻塞部署）**：UI 只有一个 `ocr_service_url`，却要服务
   `ppocrv6` 和 `vl16`。需要确认 08 是按路径（`/ocr` vs `/vl`）还是按请求里的 `engine`
   字段区分；Aster 已在 71 做被动抓包（`/tmp/ocr_sniff.py`，端口 5560–5575），
   等 UI 各提交一次 v6/vl16 任务后回填结论；
2. **VL 1.6 的显存与启动时间**：pending 实测；
3. **旧 `paddleocr-gpu`（5561）**：切换后停用，PaddleOCR-VL/v6 用新容器；
4. **阶段二上线时间点**：等部署方案实施和抓包结论；
5. HPS 归属另行决策。

---

## 十二、现状研究：模型在 71、UI 在 08（2026-12-11，只研究不改动）

> 用户要求：**不修改**。本节记录现状与兼容性，未改动 08 或 71 的配置。

### 12.1 真实调用链（浏览器不直接连 71）

```text
浏览器 → http://192.168.0.8:5553（UI 前端 + 08 后端）
         08 后端按 engine 选择上游：
           engine=mineru   → http://192.168.0.71:5555（Aster OCR 网关）
           engine=ppocrv6  → http://192.168.0.71:5561（PaddleX，未纳入 OCR 域）
           engine=vl16     → 尚未部署
```

UI 自己的接口（浏览器只调这些，全部在 08）：`/api/v1/files`、`/api/v1/tasks/{id}`、
`/api/v1/files/{id}/download`、`/api/v1/admin/settings`（需登录）。

UI 1.3.0，`/api/version` 报告 `engine_version = PaddleOCR-VL-1.6-0.9B`。

### 12.2 与 OCR 网关的兼容性

| 接口 | 网关行为 | 兼容 |
|---|---|---|
| `POST /api/upload_with_progress` | 申请租约 → 加载 MinerU → 转发 | ✅ |
| `GET /api/task/{id}` 轮询 | 直接转发，不占卡 | ✅ |
| `GET /api/download_zip` | 直接转发，不占卡 | ✅ |
| `GET /api/version` | 直接转发，不占卡 | ✅ |

MinerU 侧 08 不需要改动；PaddleOCR 侧等 `ocr_service_url` 指向网关后同样不需要改代码。

### 12.3 已确认的现状证据

- `paddleocr-gpu` 日志：08 一直在调 `POST /ocr`（多次 200），当前 `ocr_service_url`
  指向 `71:5561`；
- 没有 vl16 的调用样本（VL 未部署）；
- 被动抓包进程已在 71 运行，等待 UI 的 v6/vl16 调用样本。

### 12.4 不改动的边界

- 08：不改代码、不改 `.env`、不改超时和队列；
- 71：不改 MinerU、不改网关配置（抓包为临时只读进程）；
- 后续要动时另开变更单。
