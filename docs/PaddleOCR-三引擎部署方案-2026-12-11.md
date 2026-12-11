# PaddleOCR（VL 1.6 / PP-OCRv6）部署与调度方案

日期：2026-12-11  
状态：**方案，未实施**（模型在 71、UI 在 08；本文只做设计，不动现有服务）  
关联：[OCR 网关](OCR网关-2026-12-11.md) · [调度模型总览](调度模型总览-2026-12-11.md) · [PaddleOCR UI 接入要求](PaddleOCR-UI接入要求-2026-12-11.md)

> 前提纠正：PaddleOCR 不等于 MinerU。OCR 域里是 **三个引擎**：
> `mineru`、`paddleocr-vl 1.6`（UI 里叫 `vl16`）、`ppocrv6`。
> 目标是三个引擎都跑在 71、统一由 Aster 的 OCR 域调度；UI 在 08 只改服务地址配置。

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
  └─ ocr_service_url    → 71:5562（网关，OCR 统一入口）
                              │
OCR 域网关（71，一个进程，两个监听，共享一个租约）
  ├─ 5555 /api/*   → 127.0.0.1:7860  mineru
  └─ 5562 /...     → 按 08 的实际调用分流：
                       ├─ PP-OCRv6   → 127.0.0.1:7861
                       └─ VL 1.6     → 127.0.0.1:7862

Agent（71，root）
  ├─ mineru：/control/{health,load,unload}
  └─ ppocrv6 / vl16：docker start/stop + GET /health

中心 50：一个 (srv-d314847b, OCR) 租约，三个引擎共享
```

要点：

1. **一个域、一个租约**：无论请求哪个引擎，都先申请同一个 OCR 租约，不会出现两个入口各排各的；
2. **两个监听口**：5555 对应 `mineru_service_url`，5562 对应 `ocr_service_url`，08 后台只改地址、不改代码；
3. **后端只绑回环**：7860/7861/7862 都只在本机，对外只有网关；
4. **显存预算**（24G 卡）：MinerU ≈11.5G + PP-OCRv6 ≈0.5G + VL ≈2–3G（待实测），合计约 15G，**允许三个引擎同时驻留**，不做域内互斥；
5. **让卡时整域释放**：其它域要卡时，MinerU `unload` + PP-OCRv6/VL `docker stop`，然后释放租约。

## 三、必须先确认的一点（阻塞项，10 分钟内可完成）

08 的 `ocr_service_url` 同时服务 `ppocrv6` 和 `vl16`，但 PaddleX 一个进程只能 serve 一个 pipeline。
必须先抓清楚 08 后端对 `ocr_service_url` 到底发什么：

- 是不同路径（例如 `/ocr` vs `/vl`）？
- 还是同一路径 + 请求里的 `engine` 字段？
- 还是别的约定？

**确认方法（只读，不改服务）**：

1. 在 71 起一个临时监听（或给网关加 `OCR_GATEWAY_LOG_ONLY=1`），把 08 的 `ocr_service_url`
   临时指过去；
2. 分别提交一个 `ppocrv6` 任务和一个 `vl16` 任务；
3. 记录 method / path / headers / body 字段（尤其 engine），据此确定 5562 的分流表；
4. 记录完改回原值。

在这之前不部署、不改 08。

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

1. **按需启动**：首次请求某引擎时才启动它；已驻留则直接转发；
2. **共存**：三个引擎可同时在卡上（预算约 15G/24G），不互相驱逐；
3. **让卡**：其它域（IMG/TTS/ASR）需要整卡时，三个引擎全部释放后才 release 租约；
4. **失败**：引擎启动/加载超时 → 返回 `503 engine_unavailable`，不释放租约（引擎可能还在启动），
   由 idle monitor 继续处理；
5. **不抢占**：有在途请求时不做停止/卸载；PaddleX 没有 unload，只能等它空闲后 stop。

## 六、风险

- **VL 的显存和加载时间未知**，需实测（预计 2–3G、数十秒）；
- PaddleX 容器 stop/start 比 MinerU 的 sleep 慢，空闲回收会多花几秒到几十秒；
- `ocr_service_url` 的调用形态若不支持分流，需要 08 侧改成两个地址（这就超出“不改 08”的范围，需另议）；
- PaddleOCR-VL 1.6 与 PaddleX 版本强相关，镜像和模型版本要一起锁定。

## 七、验收清单

- [ ] 08 分别用 `mineru`、`ppocrv6`、`vl16` 各跑一份 PDF，结果正确；
- [ ] 三个引擎都只绑回环，对外只有 5555/5562；
- [ ] 任一引擎请求都会 acquire 同一个 OCR 租约；
- [ ] 三个引擎同时驻留时显存 < 20G，业务正常；
- [ ] 整域空闲后三引擎释放（MinerU unloaded、两个容器 stopped），租约释放；
- [ ] 再发请求能按需拉起对应引擎；
- [ ] 旧 `paddleocr-gpu` 停用后 5561 不再对外；
- [ ] 回滚：`ocr_service_url` 改回旧地址、启动旧容器，UI 无感。
