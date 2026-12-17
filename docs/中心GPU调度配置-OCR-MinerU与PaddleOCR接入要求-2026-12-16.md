# 中心 GPU 调度配置：OCR/MinerU 与 PADDLEOCR 接入要求

日期：2026-12-16  
状态：**0.39.81 中心/UI 已实现并部署；节点实际引擎消费另行接入**。**2026-12-17 目标对齐（用户已确认多服务器模型级放置设计；生产 0.39.85 已部署任务 1–9；0.39.86（任务 10）与 0.39.87（Task 9b）已实现审查通过并推送、待部署；生产路由仍静态 `domain_targets`）**：第 12 节标准 `models`/启用/worker 规则继续有效；“不改变业务路由/租约”仅属 0.39.81 当时范围；0.39.83 目标按 [多服务器模型级放置设计](superpowers/specs/2026-12-17-multi-server-placement-design.md) 使用模型行 `enabled`（缺省 false，配 GPU 不自动启用）、模型级心跳 `models`、中心放置/adopt、真实 GPU 绑定校验与 OCR/PA 中心命名空间；0.39.82 不可变租约组规则已部署 50/70/71；0.39.86/0.39.87 未部署前生产路由仍为旧直连/静态路由。外部改造见[外部契约](OCR-PADDLEOCR中心多机接入改造要求-2026-12-17.md)与[机器路由契约](contracts/ocr-paddleocr-routes.json)。
关联：[中心配置下拉方案](中心配置下拉方案-2026-12-12.md) · [GPU卡池多机调度方案](GPU卡池多机调度方案-2026-12-14.md) · [OCR网关](OCR网关-2026-12-11.md) · [PaddleOCR UI 接入要求](PaddleOCR-UI接入要求-2026-12-11.md) · [多服务器模型级放置设计](superpowers/specs/2026-12-17-multi-server-placement-design.md)

> 阅读顺序：第 1～10 节保留 0.39.79 单卡 `gpus` 方案的历史设计与审查背景，不是当前配置契约；第 11 节记录 0.39.80 标准化返工，**第 12 节是当前统一规则**。如有冲突，以第 12 节为准：使用标准 `models`、展示 Agent 实际 GPU 全量清单、模型行独立启用、多卡与每卡 worker 均可配置。

## 1. 目标

把 **OCR（MinerU）** 和 **PADDLEOCR** 两个域也纳入中心的统一 GPU 调度配置：

1. 中心编辑服务器时，`OCR` 和 `PADDLEOCR` 两个 tab 可以选择 GPU；
2. 可选 GPU 来自该服务器**当前实际 GPU**（Agent 上报/可用缓存），71 现在就能配置，70 以后也使用同一套，不按机器写死；
3. 中心通过 `GET /api/cluster/config` 下发 `gpus`；
4. 节点（PaddleOCR 控制器、MinerU 网关）拉取后，**只用它决定租约申请、GPU 校验和加载用卡**；
5. 不改变其他域、模型启停、租约 acquire/release/renew、空闲回收、队列和业务路由。

## 2. 范围

### 要做

- 中心服务器配置增加 `domains.OCR.gpus`、`domains.PADDLEOCR.gpus`；
- 中心抽屉 `OCR` / `PADDLEOCR` tab 渲染 GPU 选择，选项为该服务器当前 GPU；
- 中心保存校验并递增 `config_revision`；
- `/api/cluster/config` 对这两个域返回 `gpus`；
- MinerU 网关 `ocr_gateway.py` 拉取 `OCR.gpus` 并使用（**后续节点接入，不在 0.39.79 完成范围**）；
- PaddleOCR 控制器（我方）拉取 `PADDLEOCR.gpus` 并使用（**后续节点接入，不在 0.39.79 完成范围**）。

### 不做

- 不改两个域的模型表、worker、并发、超时、保留天数、API 入库；
- 不改租约字段、TTL、独占/等待队列、空闲回收、启动/停止顺序；
- 不改容器创建参数和物理 GPU 探测方式；
- 不引入每域多卡/多模型 GPU 调度；首版每个域一个 GPU；
- 不改 IMG/VID/TTS/ASR 的配置、节点 BFF 和 Agent。

## 3. 配置数据

在服务器对象的 `domains` 中：

```json
{
  "domains": {
    "OCR": {
      "enabled": true,
      "gpus": [0]
    },
    "PADDLEOCR": {
      "enabled": true,
      "gpus": [0]
    }
  }
}
```

约定：

- `gpus` 为物理 GPU 编号数组；**首版长度固定为 1**，元素为非负整数。
- 未提供 `gpus` 字段（或字段不存在）时，节点保持现有本地值/上次生效值，不视为“取消配置”：
  - PaddleOCR 控制器继续保持 `PADDLEOCR_CTRL_GPU` 或上次拉取值；
  - MinerU 网关继续保持 `OCR_GATEWAY_GPU` 或上次拉取值。
- `gpus: []` 表示无效配置，保存时拒绝（400）；不引入 `managed` 新开关，沿用这两个域现有配置结构。
- GPU 必须是保存时该服务器**实际 GPU 列表扣除 `reserved_gpus`** 后的成员：
  - 服务器在线：使用 Agent 实时 GPU 列表；
  - 服务器离线：仅在现有 `gpus_cached`/缓存有效期规则允许时使用缓存；无可用列表时拒绝保存并提示“待节点上报 GPU”。
- 保存只改 `gpus` 时也必须递增服务器级 `config_revision`，与其他域变更一致；`config_epoch` 语义不变。

## 4. 中心接口

### 4.1 `PATCH /api/servers/{sid}`

扩展接收：

```json
{
  "domains": {
    "OCR": {"gpus": [0]},
    "PADDLEOCR": {"gpus": [0]}
  }
}
```

校验（对两个域相同）：

1. `gpus` 必须是数组，首版长度必须为 1；
2. 每个元素必须是整数（拒绝 bool、字符串、负数）；
3. GPU 必须属于该服务器当前可选 GPU 集合（实际 GPU 减 `reserved_gpus`）；
4. 任一不合法返回 400，且整个请求不落盘、不改其他字段。

保留现有 `enabled`、`api_store`、`timeout_s`、`retention_days` 的处理不变。

### 4.2 `GET /api/cluster/config`

对 PADDLEOCR / OCR 两个域，在现有字段基础上增加 `gpus`（仅当该域配置了 `gpus` 时返回）：

```json
{
  "ok": true,
  "server_id": "srv-d314847b",
  "epoch": "...",
  "revision": 20,
  "domains": {
    "PADDLEOCR": {
      "enabled": true,
      "api_store": true,
      "timeout_s": 0,
      "retention_days": 7,
      "gpus": [0]
    },
    "OCR": {
      "enabled": true,
      "api_store": true,
      "timeout_s": 0,
      "retention_days": 7,
      "gpus": [0]
    }
  }
}
```

- 鉴权、令牌 → `server_id` 隔离、`Cache-Control: no-store`、响应大小上限保持不变；
- 只能返回本服务器配置，不返回其他服务器内容；
- 其他域响应结构不变。

### 4.3 抽屉预填

`GET /api/servers/{sid}/config`（管理员，local 直读 / 远端经 Agent 代理 5569）目前只包含 ImageHub 域的 `effective`。本次最小实现**直接复用现有服务器列表 `domains` 中已保存的 OCR/PADDLEOCR `gpus` 预填**，不修改该端点，也不新增接口。

- 前端显示中心已保存的配置值；节点尚未回报时明确它只是已保存配置，不冒充已生效；
- 后续如需从节点 `applied/effective` 展示实际运行卡，再由节点状态接口补充，不作为本次阻塞项。

## 5. 中心 UI

编辑服务器抽屉的 `OCR`、`PADDLEOCR` 两个 tab：

- 增加与其它域一致的 GPU 选择列/下拉；
- 选项来源：该服务器当前 GPU（Agent 上报或服务器列表已有缓存），显示物理 GPU 编号；`reserved_gpus` 不进入可选列表；
- 已保存的 `gpus[0]` 若仍在当前列表，自动预选；若已不存在，标注失效并要求重新选择，不能静默替换成别的卡；
- 保存只提交 `gpus`（以及用户同时改动的原有字段），不自动改写 `models` 或其他域；
- 保存成功后同现有流程刷新服务器列表和 revision；
- 未配置过 GPU 时保持“未配置/跟随节点本地值”的状态，不应自动默认选中 0 并下发。

## 6. 后续节点消费（不在 0.39.79 完成范围）

### 6.1 MinerU 网关（Aster 侧 `ocr_gateway.py`）

- 拉取 `GET /api/cluster/config`，取 `domains.OCR.gpus[0]`；
- 用它替换静态 `OCR_GATEWAY_GPU` 的用卡位置：
  - 租约 `acquire` 的 `gpus`；
  - 后续接入需明确控制口或 Agent 参数如何把卡号传到实际引擎。当前 `ocr.load` 并不接收 GPU 参数，Agent 也只向控制口发 load；**仅改租约 gpus 不会改变引擎物理卡**，不得承诺既有链路已经能完成同卡运行；
  - 需要新增的参数/控制口属于后续接入的明确授权范围，不在 0.39.79 修改 Agent 或外部程序；
- 拉取失败、401、配置缺失或 GPU 不在本机实际列表时：保留上次成功值/本地值，记录错误，不改变租约和转发行为；
- 仅 GPU 取值变化，租约、队列、超时、unload/release 逻辑不变。

### 6.2 PaddleOCR 控制器（我方 `controller/`，随本要求配合实施）

- 拉取 `GET /api/cluster/config`，取 `domains.PADDLEOCR.gpus[0]`；
- 校验后只替换 GPU 相关取值：租约 acquire 的 `gpus`、Agent GPU 校验卡号、`/status` 展示；
- **实际启动/加载引擎或容器时，必须通过既有 Agent/容器启动链路使用同一卡号**；只改租约或状态展示不算完成，需用真实进程/容器状态核对；
- 不改变 VL/v6 启停、5 秒空闲回收、租约续期/释放和 gateway 转发。

### 6.3 70 及其他服务器

- 只要在中心注册并上报自身实际 GPU，即可在中心抽屉配置 `OCR.gpus`、`PADDLEOCR.gpus`；
- 两套节点服务使用同一拉取接口和字段，不按 71/70 写死；
- 70 的节点服务部署/迁移不在本文档范围内，仅要求接口兼容。

## 7. 回报与可见性

0.39.79 最小范围只包括：

- 中心配置页显示已保存的 `gpus` 与 revision，并明确这是已保存配置，不代表节点已生效；
- 租约只表示资源申请/预留，**不能代替实际引擎用卡证明**；实际用卡必须在后续节点接入时通过真实进程/容器状态核对；
- PaddleOCR `/status`、MinerU `/health` 展示当前 GPU，以及租约 acquire 使用新卡，均为后续节点接入内容，不属于本次中心/UI完成范围；
- `applied` 与 `effective` 的完整状态回报（含 pending_restart）可在后续扩展，本次不作为硬性要求。

## 8. GPU 编号约定

- 中心、租约、Agent `gpu.list`、节点回报统一使用**宿主机物理 GPU 编号**；
- 容器内部逻辑编号只在容器内使用，不进入中心配置；
- `reserved_gpus` 仍表示“不进入可用卡池”；要分配给 OCR/PADDLEOCR 的卡不能同时放在 `reserved_gpus` 中。

## 9. 验收

1. 中心 `OCR`/`PADDLEOCR` tab 能显示当前服务器实际 GPU 并保存；
2. 非法 GPU（不在服务器、负数、空数组、多元素）、bool、未上报 GPU 的服务器保存均返回 400，原配置不变；
3. 保存合法 `gpus` 后 `revision` 递增，`/api/cluster/config` 仅向对应服务器返回该 `gpus`；
4. **后续节点接入验收**：71 配置 `[0]` 后，MinerU 网关和 PaddleOCR 控制器拉取成功，租约 acquire 与实际引擎/容器均使用 0；这不属于 0.39.79 中心/UI 完成条件；
5. 模拟 70 或另一台多卡服务器配置其他 GPU 编号时，中心显示、保存、下发均按该服务器自己的 GPU 列表工作，不串机；
6. **后续节点接入验收**：中心不可达、401、配置移除或非法时，两边节点保留上次值/本地值并记录错误，不产生租约或启停副作用；0.39.79 不执行节点侧验收；
7. 其他域（IMG/VID/TTS/ASR）配置、租约、路由回归不变。

## 10. 分工

| 内容 | 负责方 |
|---|---|
| 中心 `app.py`：保存校验、`/api/cluster/config` 返回 `gpus`、抽屉预填 | Aster |
| 中心 `index.html`：OCR/PADDLEOCR GPU 选择与保存 | Aster |
| MinerU 网关 `ocr_gateway.py`：拉取并使用 `OCR.gpus` | Aster |
| PaddleOCR 控制器：拉取并使用 `PADDLEOCR.gpus`、`/status` | PaddleOCR 侧（我方） |
| 联调验收 | 双方按第 9 节逐项确认 |

## 11. 标准化复核：取消特殊下拉（0.39.80 已部署）

用户复核指出 OCR/PADDLEOCR 不应使用与其它域不同的特殊下拉。0.39.79 的下拉实现仅作为已部署历史版本；0.39.80 改为复用同一套模型/GPU 调度表：

- `SRV_MODELS.OCR=["mineru"]`，`SRV_MODELS.PADDLEOCR=["vl","v6"]`；OCR 的 MinerU 与 PADDLEOCR 的 VL/v6 都是标准模型行。
- 每行使用与其它域一致的 GPU 数字输入、卡数与并发配置；按用户最新复核，**不固定单卡、worker 或并发为 1**，与其它域同样可编辑和校验；
- 中心使用标准 `models` 形状保存，例如 `models.mineru.gpus=[0]`、`models.vl.gpus=[1]`；不再为两个域发明另一套 UI 数据流；
- 读取 0.39.79 已保存的 `gpus` 时只用于预填默认卡，不自动写回；用户实际编辑后才保存标准 models。原 `gpus` 的读取兼容保留，未配置仍不默认 GPU0。
- 8 卡或更多服务器直接在同一表格按物理 GPU 编号配置，可多卡并使用与其它域一致的 worker/cards/并发规则；reserved、缓存时效与身份变化防护不因标准化而减弱。
- 70 也必须有配置入口；新增/未配置的 OCR/PADDLEOCR 域默认 `enabled=false`，配 GPU 不自动启用。71 已有明确 enabled 状态保持，不为默认值强制改写。
- 节点实际引擎消费仍属后续接入，中心/UI保存与真实运行换卡仍不得混为一谈。

**最终统一语义：** GPU 数是 Agent 上报的服务器实际 GPU 清单数量，不是 cards，也不是用户选中的卡数。调度表应列出该服务器全部实际 GPU；每个模型一行、每个 GPU 一个 worker 数输入，0=不用，正整数=该卡 worker 数。所有域共用该表；reserved 卡可显示为禁用/保留，但不得无提示消失，保存仍不得分配给保留卡。cards 继续保留其模型需求语义，不与 GPU 数混用。

## 12. 标准 GPU 调度表规则（必须统一）

以下规则适用于 IMG、VID、TTS、ASR、OCR、PADDLEOCR，不允许为 OCR/PA 再发明一套特殊控件或字段语义。

### 列与字段

| 列/概念 | 统一含义 |
|---|---|
| 启用（每行最前） | **是否启用当前模型**；例如 MinerU、VL、v6 各自独立。不是服务器、域或 GPU 的总开关 |
| 模型 | 当前域内实际可配置的模型/引擎名称；OCR=`mineru`，PADDLEOCR=`vl`、`v6` |
| GPU0…GPU7 | Agent 上报的**全部实际物理 GPU**；某服务器有 8 张就完整列出 8 列 |
| 每列 worker 数 | 当前模型在该物理 GPU 上运行多少个 worker；`0=不在该卡运行`，正整数=实际 worker 数 |
| 卡数 / cards | 模型需求卡数，沿用现有模型语义；不是服务器 GPU 总数，也不能用来代替 Agent 清单 |
| 并发 | 由该域现有规则根据 worker 与 cards 计算/保存；不得因为新增了某张卡就伪造实际并行能力 |

### 启用与配置必须分离

- 域 `enabled`：该服务器是否作为当前域候选；70 与新增/未配置域默认 disabled，但允许提前保存 GPU 配置。
- 模型行 `enabled`：当前模型是否启用。未明确启用的新模型行默认 false；已有显式 true/false 均保留。
- GPU 选择或 worker 修改**不会自动启用域或模型**；只有用户显式操作对应启用项才改变状态。
- 某卡 worker=0 只表示该卡不运行当前模型，不等于禁用模型；禁用模型也不等于删除其 GPU 配置。
- 若用户尝试启用一个尚无任何可用 GPU worker 的模型行，保存前必须明确指出该模型缺少可用 worker；不得自动选 GPU0，也不得静默丢弃启用状态。该校验不会把 worker=0 自动改写为模型禁用。
- 模型表采用整表保存时，如同域仍有未处理的失效/保留 GPU 配置，必须阻止可能省略或裁剪其它行的保存，并提示逐行重新选择或显式清零；不得因编辑兄弟行而静默删配置。
- 71 已有的域 enabled 状态不因新增默认值而被强制改写；70 配好 GPU 后仍保持 disabled，直到用户明确启用。

### 实际 GPU 与保留卡

- GPU 总数与编号以 Agent 上报的当前服务器清单为准；中心不得根据 cards、模型数或历史配置猜测。
- 在线时使用当前 Agent 上报；离线时只能使用满足现有时效规则的缓存，过期或身份不符不得继续使用。
- reserved 卡应显示为保留/不可分配，而不是从列表中无提示消失；中心保存仍必须拒绝分配给保留卡。
- 地址、ID、Agent 端口变化后，不得沿用旧身份的状态或缓存；需等该服务器重新上报。

### 保存与生效

- 用户实际编辑模型行才保存对应 models；未编辑不覆盖、不清空，也不夹带默认 api_store/timeout/retention。
- 同一行保存 `gpus`、每卡 `workers_map`、cards、并发与模型 enabled；非法 GPU、非法 worker 或身份冲突必须原子拒绝。
- 中心保存和 `/api/cluster/config` 下发只证明配置已接受；实际引擎是否按该卡运行，仍须由节点进程/容器状态验证。
- 本规则不改变现有租约 acquire/release/renew、生命周期、业务路由与 Agent 职责。
