# PaddleOCR（VL 1.6 / PP-OCRv6）部署与调度方案

日期：2026-12-11  
状态：**方案，未实施**（模型在 71、UI 在 08；本文只做设计，不动现有服务）  
关联：[OCR 网关](OCR网关-2026-12-11.md) · [调度模型总览](调度模型总览-2026-12-11.md) · [PaddleOCR UI 接入要求](PaddleOCR-UI接入要求-2026-12-11.md)

> 前提纠正：PaddleOCR 不等于 MinerU。OCR 域里是 **三个引擎**：
> `mineru`、`paddleocr-vl 1.6`（UI 里叫 `vl16`）、`ppocrv6`。
> 目标是三个引擎都跑在 71、统一由 Aster 的 OCR 域调度；
> **中心只发一个 OCR 租约，三引擎的竞争由网关内部串行**；UI 在 08 只改服务地址配置。

## 一、现状（2026-12-11 实测）

### 08（UI，只连本机后端）

- UI 1.3.0，引擎选项：`mineru`（默认）、`vl16`（PaddleOCR-VL 1.6）、`ppocrv6`；
- 管理后台的服务地址配置只有三项：
  - `mineru_service_url`
  - `ocr_service_url`（ppocrv6 与 vl16 **共用这一个地址**）
  - `acad_service_url`（DWG/DXF 转换，与 OCR 无关）
- 浏览器只访问 `192.168.0.8:5553`；由 08 后端去调 71。

### 71（模型与服务）

| 引擎 | 现状 |
|---|---|
| MinerU | ✅ 已部署：容器 `mineru-web`，业务 `127.0.0.1:7860`，控制 `127.0.0.1:5557`，已接网关 5555 |
| PP-OCRv6 | ⚠️ 有一个旧容器 `paddleocr-gpu`（`paddleocr-v6:gpu`，host 网络，`0.0.0.0:5561`，约 480MiB，API `/ocr` + `/health`，无卸载接口），未纳入调度 |
| PaddleOCR-VL 1.6 | ❌ 未部署：`/opt/models` 无 Paddle 权重，无对应容器 |

其他：`/opt/ppocrv6` 是旧 v6 的部署目录（172K）；`/opt/DeepSeek-OCR-2` 存在但不在本次范围。

## 二、目标架构

```text
08 UI 后端
  ├─ mineru_service_url → 71:5555（网关，MinerU 入口，已存在）
  └─ ocr_service_url    → 71:5562（网关，PaddleOCR 入口）
                              │
OCR 域网关（71，一个进程，两个监听，一个中心租约）
  ├─ 5555 /api/* ─┐
  └─ 5562 /...   ─┴─ 引擎互斥锁（网关内部，同一时刻只驻留一个）
                       ├─ mineru    → 127.0.0.1:7860
                       ├─ ppocrv6   → 127.0.0.1:7861
                       └─ vl16      → 127.0.0.1:7862

Agent（71，root）
  ├─ mineru：/control/{health,load,unload}
  └─ ppocrv6 / vl16：docker start/stop + GET /health

中心 50：一个 (srv-d314847b, OCR) 租约；三引擎的竞争由网关自己内部串行
```

要点（用户 2026-12-11 定稿）：

1. **一个租约**：中心只认 `(srv-d314847b, OCR)` 一个租约，不拆 `OCR-MINERU` 等子域名；
2. **引擎由网关自己管**：网关内部有一把引擎互斥锁，同一时刻只驻留一个引擎；
   MinerU 和 PaddleOCR（VL/v6）同时到达时，先到的引擎占用，另一个在网关内排队等待，
   不会同时跑在卡上；
3. **两个监听口**：5555 对应 `mineru_service_url`，5562 对应 `ocr_service_url`，08 只改地址；
4. **后端只绑回环**：7860/7861/7862 都只在本机，对外只有网关；
5. **切换顺序**：等在途归零 → 卸载/停止当前引擎 → 启动/加载目标引擎 → 健康检查 → 转发；
6. **让卡**：任一引擎释放租约前必须把自己退掉（MinerU unload、PaddleX stop），再 release。

## 三、先确认的阻塞点（确认后才能实施）

### 3.1 一个租约 + 网关内部引擎互斥（用户 2026-12-11 定稿）

- 中心只发一个 `(srv-d314847b, OCR)` 租约，**不拆** `OCR-MINERU / OCR-PPOCRV6 / OCR-VL16` 子域；
- 三个引擎由**网关自己管**：网关内部一把引擎互斥锁，同一时刻只驻留一个引擎；
- 同时来了 MinerU 和 PaddleOCR（VL/v6）请求：
  - 网关先给第一个引擎加锁、启动它、转发；
  - 第二个请求在网关内排队（不占中心队列），等当前引擎在途归零后切换；
  - 切换 = 卸载/停止当前引擎 → 启动/加载目标引擎 → 健康检查 → 转发；
  - 等待超过 `queue_timeout` 返回 504，不并发驻留；
- 这样中心账本简单（一个域一张票），引擎级竞争在节点内部解决。

### 3.2 08 对 `ocr_service_url` 的调用形态（抓包确认中）

现有证据：

- `paddleocr-gpu` 日志里 08 一直在调 `POST /ocr`（多次 200），说明当前的
  `ocr_service_url` 指向 `71:5561` 的 PaddleX OCR pipeline（PP-OCRv6）；
- **没有 vl16 的调用证据**（VL 服务尚未部署）；UI 只有一个 `ocr_service_url`，
  却要同时服务 `ppocrv6` 和 `vl16`，分流方式未知：
  - 不同路径（`/ocr` vs `/vl`）？
  - 同一路径 + 请求里的 `engine` 字段？
  - 还是别的约定？

抓包方式（**不改任何服务**，Aster 自己抓）：

- 已在 71 启动被动抓包：`/tmp/ocr_sniff.py`，监听端口 `5560–5575` 的 TCP 负载，
  记录输出到 `/tmp/ocr_capture.log`，临时进程，1 小时后自动退出；
- 需要 UI 侧各提交一次 `ppocrv6` 和 `vl16` 任务（只是使用，不改配置）；
- 抓到的 method / path / headers / body 字段（尤其 `engine`）将回填到本节，作为 5562 的分流依据。

在拿到形态前，5562 的分流和部署都不开工。

## 四、部署步骤（71）

### 4.1 模型

- **PP-OCRv6**：PaddleX 官方模型（检测/识别/方向分类），优先 ModelScope，落到
  `/opt/models/PaddlePaddle/PP-OCRv6/`（具体目录按 PaddleX 官方布局）；
- **PaddleOCR-VL 1.6**：`PaddlePaddle/PaddleOCR-VL`（及 PP-DocLayout 版面模型），
  ModelScope 优先，落到 `/opt/models/PaddlePaddle/PaddleOCR-VL/`；
- 只放权重，不放代码；下载在校验 SHA/size 后原子改名（沿用 Agent 的模型安装流程）。

### 4.2 容器

| 容器 | 镜像 | 启动命令 | 端口 |
|---|---|---|---|
| `paddle-ppocrv6` | `paddleocr-v6:gpu`（现有） | `paddlex --serve --pipeline OCR --host 127.0.0.1 --port 7861` | `127.0.0.1:7861` |
| `paddle-vl16` | PaddleX 3.3+ 镜像（新） | `paddlex --serve --pipeline PaddleOCR-VL --host 127.0.0.1 --port 7862` | `127.0.0.1:7862` |

- 两个容器 `restart=no`，由 Agent 按需 `docker start/stop`；
- host 网络下 `--host 127.0.0.1` 即可，**不再占 5561/5562 等对外端口**；
- 启动后必须等 `GET /health` 返回 200 才算就绪（PaddleX 启动含模型加载，预计数十秒）；
- 旧 `paddleocr-gpu` 在切换前保持不动，切换后再停用/删除。

### 4.3 Agent

- 服务清单新增 `ppocrv6`、`vl16`（container 字段），Agent 已支持容器 start/stop/status；
- 就绪判断用 `GET http://127.0.0.1:<port>/health`，由网关负责轮询；
- 可选：给 Agent 加 `ocr.engine.start/stop` 两个 op，参数只接受 `ppocrv6|vl16`。

### 4.4 网关

- 新增第二个监听口（5562）和上游表：`{mineru:7860, ppocrv6:7861, vl16:7862}`；
- 5562 的分流按第三节抓到的实际形态实现（路径或 engine 字段）；
- 任一 OCR 请求到达都先 acquire 同一个 OCR 租约；
- 按需启动目标引擎（MinerU load / 容器 start + health）；
- 空闲判断要看三个引擎：MinerU `active/waiting`、v6/vl 的网关在途计数和 `/health`；
- 整域空闲 → MinerU unload + 两个容器 stop → release。

### 4.5 08 UI 配置（只改配置，不改代码）

| 配置项 | 值 |
|---|---|
| `mineru_service_url` | `http://192.168.0.71:5555`（不变） |
| `ocr_service_url` | `http://192.168.0.71:5562`（新） |
| `acad_service_url` | 不变 |

## 五、调度规则

1. **一个租约、引擎互斥**：网关持有 OCR 租约期间，内部锁保证同一时刻只有一个引擎驻留；
2. **按需启动**：首次请求某引擎时才启动/加载它；切换时先退掉当前引擎；
3. **网关内排队**：非当前引擎的请求在网关内 FIFO 等待，等当前引擎在途归零后切换；
   等待超过 `queue_timeout` 返回 504；
4. **切换顺序**：等在途归零 → 卸载/停止当前引擎 → 启动/加载目标引擎 → `/health` 通过 → 转发；
5. **失败**：引擎启动/加载超时 → `503 engine_unavailable`，不释放租约，由 idle monitor 处理；
6. **不抢占**：有在途请求时不停止/卸载；
7. **让卡**：其它域（IMG/TTS/ASR）需要整卡时，先把当前引擎退掉，再释放租约。

## 六、风险

- **VL 的显存和加载时间未知**，需实测（预计 2–3G、数十秒）；
- PaddleX 容器 stop/start 比 MinerU 的 sleep 慢，空闲回收会多花几秒到几十秒；
- `ocr_service_url` 的调用形态若不支持分流，需要 08 侧改成两个地址（这就超出“不改 08”的范围，需另议）；
- PaddleOCR-VL 1.6 与 PaddleX 版本强相关，镜像和模型版本要一起锁定。

## 七、验收清单

- [ ] 08 分别用 `mineru`、`ppocrv6`、`vl16` 各跑一份 PDF，结果正确；
- [ ] 三个引擎都只绑回环，对外只有 5555/5562；
- [ ] 中心只看到一个 `(srv-d314847b, OCR)` 租约；
- [ ] 同时提交 MinerU 和 PaddleOCR 任务：串行执行，任一时刻只有一个引擎驻留；
- [ ] 引擎切换时先退旧引擎再起新引擎，健康检查通过后才转发；
- [ ] 空闲后当前引擎释放，租约释放；
- [ ] 再发请求能按需拉起对应引擎；
- [ ] 旧 `paddleocr-gpu` 停用后 5561 不再对外；
- [ ] 回滚：`ocr_service_url` 改回旧地址、启动旧容器，UI 无感。
