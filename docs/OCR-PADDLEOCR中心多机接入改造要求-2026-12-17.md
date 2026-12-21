# OCR / PADDLEOCR 中心多机接入改造要求（外部实施方）

日期：2026-12-17
状态：**Aster 侧已随 0.39.87 部署 50/70/71（2026-12-17 21:30；0.39.86 任务 10 路由已上线）；外部 MinerU/PADDLEOCR/Agent 未交付**（外部交付以实际版本与验收为准；未交付前中心命名空间返回明确 503，不宣称多机上线）。
责任边界：**Aster 只实现中心、节点 BFF、placement/adopt、对象索引和权限；本文交给 MinerU、PADDLEOCR 控制器及 Agent 实施方完成外部改造。**

关联：[Aster 多服务器模型级放置设计](superpowers/specs/2026-12-17-multi-server-placement-design.md) · [GPU 卡池多机调度方案](GPU卡池多机调度方案-2026-12-14.md) · [独立租约组设计](superpowers/specs/2026-12-16-independent-lease-groups-design.md) · [机器路由契约](contracts/ocr-paddleocr-routes.json)

## 1. 目标

- 外部调用只使用中心入口，OCR/PA 业务与租约使用同一个中心放置结果。
- 中心选择 `(server_id,domain,model,group_id)` 并预分配不可变租约组；外部节点 adopt 后才能加载/排队/执行。
- 禁止外部网关收到中心请求后再次 `acquire(default)`，禁止中心放置与本地 acquire 双轨。
- 实际进程、容器和引擎必须使用租约中的物理 GPU；只改租约或状态展示不算完成。
- 任务、轮询、下载、音色/文件等必须保持数据位置与 owner 权限。

## 2. 中心对外地址

中心 8443 新增命名空间并剥前缀回源：

| 外部中心路径 | 节点回源 |
|---|---|
| `/ocr/mineru/*` | 目标节点 MinerU 网关 `5555/*` |
| `/paddleocr/*` | 目标节点 PADDLEOCR 网关 `5562/*` |

示例：

```text
POST https://192.168.0.50:8443/ocr/mineru/file_parse
POST https://192.168.0.50:8443/ocr/mineru/api/upload_with_progress
POST https://192.168.0.50:8443/ocr/mineru/api/queue/start
GET  https://192.168.0.50:8443/ocr/mineru/api/tasks
GET  https://192.168.0.50:8443/ocr/mineru/api/task/{id}
GET  https://192.168.0.50:8443/ocr/mineru/api/download_zip?...
GET  https://192.168.0.50:8443/ocr/mineru/output/raw/...

POST https://192.168.0.50:8443/paddleocr/layout-parsing   # VL
POST https://192.168.0.50:8443/paddleocr/ocr              # PP-OCRv6
```

- Aster 根 `/` 与 `/api/version` 保留平台语义；MinerU UI/版本只能位于 `/ocr/mineru/` 命名空间。
- 回源必须保留原始百分号编码、query、Content-Type 和流式 body；中文/空格路径不得重复 decode/encode 后变成上游 502。
- 上游响应中的任务/文件 URL 应使用相对的命名空间路径，或注册为对象由中心生成；不得向外部暴露动态节点地址。
- 外部提供完整 route registry，区分工作请求、只读回源、聚合读、静态/UI 和健康；未知新接口不得默认绕过权限或放置。
- 机器可读契约为版本化 `docs/contracts/ocr-paddleocr-routes.json`。每条至少含 `version/method/path/domain/model/kind/target_port/auth/object_kind`；kind 为 `work|read|aggregate|static|health|delete`。工作路径必须明确 mineru/vl/v6，Aster 测试逐条核对该 JSON 与实际映射，生产不动态下载外部注册表。**当前 JSON 标记 `completeness=known_contract`、`unknown_path_policy=fail_closed_404`**：只登记已知契约，不冒充完整上游；未登记路径中心/网关 fail-closed，不默认透传；外部新增上游接口须先更新契约与对齐测试。**非工作路由（health/static/aggregate/read）不对应单一业务模型时 `model=null`；PADDLEOCR 工作路径只能是 `vl` 或 `v6`，OCR 工作路径为 `mineru`。** 未经外部确认的路径（如候选 MinerU `DELETE /api/task/{id}`）列入 `pending_external_contract`，不得算作已知可执行路由；确认前中心/网关 fail-closed。
- 网页一律 Aster SSO，脚本使用 Aster API Key（Authorization Bearer 或既有 apikey 兼容路径）；匿名请求 401。切换后旧无鉴权直连停用，旧无 owner 数据仅管理员可见。

### 2.1 多请求输入位置

- 上传完成后返回的全局 upload/file/object ID 是后续 queue/start、编辑或识别的必填输入；不能只传可能跨节点重复的本地 ID。
- 中心支持 `object_id/upload_id/file_id/voice_id` 定位字段；对象所在节点是硬约束，无卡时等待，不得换节点报不存在。
- 外部网关在响应客户端前完成全局 ID 注册与响应替换。无法提供稳定 ID 的多步流程不得开启多机。

## 3. 中心转发携带的受信字段

中心剥离客户端同名头，然后注入：

```text
X-Aster-Placement-Id: 随机不可猜测的放置 ID
X-Aster-Request-Id:   逻辑请求 ID
X-Aster-Attempt-Id:   单次转发尝试 ID
X-Aster-Model:        已选 placement 的模型（与 adopt 请求体 model 一致）
X-Aster-Group-Id:     已选 placement 的稳定 group_id（与 adopt 请求体 group_id 一致）
X-Aster-Gpus:         placement 组卡集（JSON 数组或逗号分隔非负整数，如 [0] 或 0,1）
X-Aster-Workers:      placement 组 worker 总数（正整数）
X-Aster-Mem-Budget-Mb: placement 组内存预算 MB（非负整数，缺省 0）
```

中心只从已选 placement 记录生成上述形状头，不信任客户端同名头；中心/节点/Agent 必须剥离所有客户端入站 `X-Aster-*` 头（包含 placement/request/attempt/shape）。外部节点收到这些受信头后，按 `X-Aster-Placement-Id` 向中心 adopt 时用 shape 头填写完整 adopt 请求体（`model/group_id/gpus/workers/mem_budget_mb`），不得仅凭 placement_id 猜测形状或回退 acquire(default)；Task10 中心每条转发路径都必须注入并测试这些形状头，否则节点 adopt 会因缺少完整形状被拒绝（中心 400/节点无法接单）。Aster 本机网关/代理回调向后端转发组上下文时复用同一组受信形状头，且只允许本机受信网关凭据携带。

网页用户身份仍走 Aster 既有签名机制。`placement_id` 只是兑换凭据的索引，不是自证明租约；外部节点必须用本机 Agent token 向中心 adopt 校验。

## 4. adopt 契约

### 请求时机

工作请求到达网关/控制器后、加入执行队列或加载前：

```http
POST https://192.168.0.50:8443/api/cluster/lease/adopt
X-Agent-Token: <本节点现有令牌>
Content-Type: application/json
```

```json
{
  "placement_id": "plc_...",
  "request_id": "req_...",
  "attempt_id": "att_...",
  "domain": "OCR",
  "model": "mineru",
  "group_id": "grp-791aa08d4e1b2bec721fe571e9ed77b183bd4482",
  "gpus": [0],
  "workers": 1,
  "mem_budget_mb": 0
}
```

> `group_id` 必须使用中心 placement 的域级组 ID（`make_group_id("OCR", sorted(gpus))` 生成的 `grp-...`）；上例为 OCR GPU0 单卡组。旧 `ocr-mineru-...`/`mineru-gpu-*` 不是中心 placement 组 ID，详见 §6.1 与 §12.1 第 3 问。

PADDLEOCR 的 domain 为 `PADDLEOCR`，model 为 `vl` 或 `v6`。server_id 只能由令牌映射，忽略客户端/请求体自报 server_id。

### 成功响应

```json
{
  "ok": true,
  "lease_id": "lease-...",
  "epoch": 12,
  "server_id": "srv-...",
  "domain": "OCR",
  "model": "mineru",
  "group_id": "grp-791aa08d4e1b2bec721fe571e9ed77b183bd4482",
  "gpus": [0],
  "workers": 1,
  "mem_budget_mb": 0,
  "expires_at": 0.0
}
```

- 同一 request/attempt 重试 adopt 必须幂等返回同一租约；同一逻辑组的多请求可共享，但不得新建第二组。
- 同一 `(owner, request_id, attempt_id)` 的放置尝试一旦使用即不可复用（含未接单/撤销/拒绝等 ABORTED 终态）；中心重试必须使用新的 `attempt_id` 创建新 placement。
- 节点校验 server/domain/model/group 和完整形状。shape mismatch 返回 400 且不得执行；错误 owner 返回 404。adopt 输入不含 epoch，中心按 placement 返回当前 lease_id/epoch；过期/撤销 placement 返回 410。renew/release 的旧 epoch 才返回 409。
- placement 仅用于转发、adopt 和首次对象注册，响应结束或 10 分钟宽限后过期；后续 report/read/delete 使用全局对象 ID，不长期持有 placement。
- 未 adopt、队列满或不支持模型时，必须在执行前用 429/400/503 返回 JSON `{"error":"not_admitted","executed":false,"placement_id":"..."}`。缺字段、响应不符或已开始执行都视为结果不明，中心不得换机重放。
- adopt 成功后完成入域队列/活动登记，才视为 DOMAIN_OWNED。同步 HTTP 请求可继续保持到最终响应，不需要为了确认而改成客户端 202。
- 已发送后的超时/断连/结果不明不得在另一台重放；客户端看到的是失败或未知，不得重复生成。

## 5. 生命周期与真实 GPU

- 外部节点不得再调用 `/api/cluster/lease/acquire` 处理中心已放置请求。
- renew 继续使用 `lease_id+domain+epoch`；错误代次不得续期。
- 停止该组新放置 → active/queue=0 → 卸载/stop worker → 核验进程、端口、显存 → 整组 release。
- 单卡组逐组释放；多卡组整组释放，不能只退一卡，不得携带 gpus 做部分 release。
- TTL 到期只表示 unknown，继续占卡；不得自动当空闲或继续加载新任务。
- 中心对未发送/未接单新组的自动撤销仅适用于 active 租约；unknown 只能由节点或管理员显式确认释放，不得凭中心内存标志自动释放。
- 组不因单个请求结束而释放；只有组空闲与卸载确认后才释放。
- MinerU 的 `ocr.load`/控制口/容器启动必须新增并核验物理 GPU 参数；PA 控制器启动 VL/v6 也必须使用同一租约卡号。
- 需要回报实际绑定：配置卡、租约卡、进程/容器实际卡必须一致；不一致时拒绝执行并告警。

## 6. PADDLEOCR 控制器职责

- 5562 保持薄转发，PADDLEOCR 控制器仍是 VL/v6 生命周期 owner。
- 控制器负责 adopt、真实 GPU 启停、入队/活动登记、renew 和整组 release；网关只转发携带信息与响应。
- VL 与 v6 是独立模型行、独立配置 profile、独立心跳/候选与 placement，可分别放置（可不同卡/不同时间运行）；**租约按域级组 `group_id = make_group_id("PADDLEOCR", sorted(gpus))`（不含模型）**：当 vl/v6 配置到相同卡集时共享同一 `group_id` 与同一 active `lease_id/epoch`（同卡 adopt 复用），只有配置到不同卡集时才各自形成不同 `group_id`；不要求整个 PADDLEOCR 域共用 default 组。当前 70/71 配置下 PADDLEOCR GPU0 组为 `grp-be1ecddb8798969b8499e91c40374ec16b8b4bcd`、GPU1 组为 `grp-9f0e83909232d29b9e35654398a96e6d10817351`，vl/v6 同卡共享。
- 控制器需提供 inflight/queue/loading/pending_count、实际卡和租约状态；网关 health 不得把未知伪造为 0。
- 通过现有 `POST /api/cluster/lease/heartbeat` 的 `models` 数组按模型/组上报：`model/group_id/active/queue/oldest_wait_s/workers/available/loaded/actual_gpus/placement_adopt/center_placement`。节拍5秒；超过15秒或未来超过5秒失效，字段缺失/非法时该模型/组不可选。冷节点必须显式上报 available=true、active/queue=0 和两个能力标志，才能获得首次放置。
- 同域存在 unknown/draining/expired 时，新组和新放置均 fail-closed；vl/v6 虽独立成组，也不能绕过同域保守阻断。
- 同步响应若包含节点本地文件/附件 URL，同样必须注册对象定位。

## 6.1 71 GPU0 MinerU 优先级让路与心跳 yield_leases（0.40.22 Aster 侧现行）

- 中心对 71 GPU0 配置优先级 `OCR/mineru > 其它所有域`。仅当 MinerU 请求未获租约、当前无可用 active MinerU 租约、且 71 GPU0 被其它域 active 租约占时触发；若 MinerU 已有 active 租约（例如 70 GPU0）不让路。
- 中心对所有成功心跳响应返回服务器级 `yield_leases` 列表（可为空；字段缺失时节点保持当前让路状态）：元素为 `{lease_id, epoch, server_id, domain, group_id, gpus, yield_to, reason}`。
- 外部 MinerU 多卡控制器 / PaddleOCR 控制器必须：
  - 按卡上报模型级 `models[]` 心跳并使用中心 placement/adopt。**中心 placement/心跳的 `group_id` 是域级标准组 `make_group_id(domain, sorted(gpus))`（形如 `grp-<40位sha256>`，由中心和节点 `placement.make_group_id` 生成，不含模型）；例如 OCR GPU0 为 `grp-791aa08d4e1b2bec721fe571e9ed77b183bd4482`，OCR GPU1 为 `grp-1cbcfc80b5cc141fcd2170f7a27f21c567cdcb3c`。** `mineru-gpu-<gpu>` 只是旧 `/api/cluster/lease/acquire` 客户端自定义 group_id，不是中心 placement 组 ID；切到 placement/adopt 后心跳与 adopt 必须使用中心 exact group_id/gpus/workers/mem_budget_mb。model、`domain` 固定为 `OCR`/`mineru`。group_id 只需在 `(server_id, domain)` 内唯一，不要求全局唯一（70/71 的 OCR GPU0 group_id 相同由 server_id 区分）。心跳 `models[]` 的 `actual_gpus` 必须报宿主机物理 GPU 号（70 GPU1 容器内 cuda:0 也报 `[1]`）。一个节点/域的所有卡必须放在同一个心跳请求的 `models` 数组内（中心按 `(server_id,domain)` 整包覆盖，分卡多次请求会互相覆盖）。
  - 收到本节点/本域租约进入 `yield_leases` 时停止该租约新任务/adopt（不打断在途），在途归零后按其自身 15 秒空闲规则卸载并整组 release；中心清除让路后再恢复接单；
  - 若租约由 legacy acquire 申请（无 placement/adopt），至少通过 `/api/cluster/lease/heartbeat` 或其 Agent 通道周期获取响应中的 `yield_leases` 并落实停止新任务/释放；否则中心只能阻止新租约，无法强制外部进程释放占卡。71 GPU0 规则中 MinerU（OCR/mineru）是最高优先级受益方，通常不会成为被让路方；仅未来配置更高优先级域时才需要 MinerU 消费非空 `yield_leases`。
- Aster 0.40.22 不修改外部 MinerU/PaddleOCR 控制器；外部未实现该消费逻辑时，PA 占用 71 GPU0 的优先级让路无法自动完成。

## 7. 任务与结果注册

MinerU 创建任务或结果对象时，外部网关节点使用本机 Agent token 注册。上游 ID 只需在 `(server_id,domain,kind,local_id)` 内唯一，不要求跨节点唯一：

```http
POST https://192.168.0.50:8443/api/cluster/objects/register
X-Agent-Token: <本节点令牌>
Content-Type: application/json
```

```json
{
  "placement_id": "plc_...",
  "objects": [
    {
      "kind": "task",
      "local_id": "上游节点内稳定任务ID",
      "local_path": "/api/task/上游节点内稳定任务ID",
      "status": "queued",
      "created_at": 0.0
    }
  ]
}
```

注册响应：

```json
{
  "ok": true,
  "objects": [
    {
      "kind": "task",
      "local_id": "上游节点内稳定任务ID",
      "object_id": "obj_<中心全局ID>",
      "url": "/ocr/mineru/api/task/obj_<中心全局ID>"
    }
  ]
}
```

- 外部网关在向上游响应客户端之前完成注册，并把本地 ID/URL 替换为全局 ID/中心 URL；若响应已开始流式发送仍未注册，则不得宣称支持中心回源。
- 中心从 placement 和 token 推导 domain/server/owner，外部不得指定其它 server 或伪造 owner；owner 固定为产生 placement 的初始请求用户。
- 注册幂等；同一 `(server,domain,kind,local_id)` 重复注册返回同一全局 ID，不同节点相同 local_id 不冲突。同一全局 ID 指向其它本地对象时 409。
- 后续状态/结果更新使用 `POST /api/cluster/objects/report`，提交 `objects:[{object_id,status,local_path}]` 和节点令牌，不再依赖长期有效的 placement；不得重复创建对象。
- 新客户端只使用全局对象路径；旧只带本地 ID/文件名的兼容查询仅在当前 owner 可见范围内唯一匹配时允许，重复即 fail-closed。
- 任务列表、轮询、ZIP、assets、`/asset`、output 都必须有全局对象定位；中心列表聚合按 owner 过滤，转发到原节点时再把全局 ID 换回 local_id/local_path。
- 外部节点离线时中心返回原节点不可用，不得换另一台假查或重新执行。
- 删除由中心先定位原节点并鉴权，删除成功后再删除索引；同名冲突 fail-closed。
- 旧无 owner 数据默认仅管理员可见，不得直接变成全集群共享。

## 8. Agent 配套改造与签名发布

由 Agent 实施方完成，Aster 不修改：

1. 代理白名单允许目标节点 5555 和 5562；中心仍只访问 Agent 5578，不对外新增节点端口。
2. 请求与响应改为分块流式代理，不得在 Agent 再完整读入内存；不得达到响应上限后静默截断 ZIP/大文件。
3. 保留原始编码路径、query、Content-Length/分块语义与长任务超时；与中心、nginx、网关的实际限制取全链路最小值。
4. 剥离客户端伪造的 Agent、placement、用户签名头；中心注入字段只能来自受信中心链路。
5. 上传文件、返回结果与下载必须支持数 GB 级流式传输，**不设 64 MiB 请求、512 MiB 响应等固定大小上限**（VID、MinerU、PADDLEOCR 等均有数 GB 交流）；请求/响应不得完整读入内存、不得静默截断，只能受磁盘容量/可配置配额与空闲超时约束。超时、磁盘保护与错误格式必须全链路一致并压测，不得只改 Agent。
6. `agent.py` 变更必须升版本、使用现有离线私钥签名、验签后发布；不得在文档记录私钥、令牌或节点凭据。

## 9. 旧直连退出与回滚

- 中心多机启用后，5555/5562 旧外部直连不再作为业务入口，防止绕过放置和权限。
- 同域不得同时接受“旧直连+本地 default acquire”和“中心 placement/adopt”两条管理路径。
- 切换在维护窗口进行：停止新请求 → 在途完成 → 卸载并释放旧 default 组 → 启用中心入口。
- 回滚必须整域切回同一版本/入口；禁止新旧两版同时接单。临时防火墙规则只用于部署窗口，验收后清理。

## 10. 外部交付物与验收

外部实施方需提交：

- 完整已知 route registry 和工作/只读/聚合/静态/健康/删除分类（与 `docs/contracts/ocr-paddleocr-routes.json` 对齐；未登记路径 fail-closed，不冒充完整上游；未确认的删除等候选路径放 `pending_external_contract`，确认后才可纳入可执行集合）；
- adopt、真实 GPU 绑定、任务/结果注册、生命周期实现及版本/提交；
- Agent 新版本的离线签名、验签和发布记录；
- 不含凭据的配置示例与回滚说明。

至少验收：

1. OCR 与 PA 均通过 50:8443 命名空间访问；未知路径不绕过权限。
2. 同一模型两节点可分别 adopt；无 domain_targets；冷节点能够被持续请求激活。
3. 单卡独立释放、多卡同机整组释放；无本地二次 acquire、无跨机拼卡。
4. 实际进程/容器/引擎 GPU 与租约一致，配置保存不冒充真实用卡。
5. 任务轮询、列表、ZIP、assets、output 回原节点；节点离线不假查、不重复执行。
6. 两个普通用户与管理员验证 owner 隔离、错节点 404、越权不可读/不可删。
7. 大 multipart、中文/空格路径、长任务、ZIP 流式下载、断开/超时和清理通过；无完整缓冲或静默截断。
8. 生产验收前 Aster 与外部版本必须匹配；未完成项明确列出，不得以中心代码就绪宣称外部多机已上线。
9. 大文件：VID、OCR/MinerU、PADDLEOCR 等数 GB 上传/结果下载经中心、Agent、nginx、节点网关流式通过，不设固定大小上限、不静默截断；断开、磁盘不足、空闲超时与显式配额错误明确。

---

## 11. MinerU 实施方问题清单（Aster 已逐项回复，见 §12；2026-12-19）

说明：以下仅列 **MinerU 侧（71/70 外部 mineru-controller + 节点 5555 网关 + 08 MinerU 工作台）** 对接本要求时的问题与阻塞点；请 Aster 给出明确契约/示例/口径。当前 MinerU 侧已具备：每卡独立租约/容器/显存全释放与退租、每卡统一队列（2 执行其余等待）、`/file_parse` 与队列任务源 PDF 保存到结果目录、08 缓存外部任务结果及源 PDF；尚未接入中心模型级心跳、placement/adopt、对象注册/报告。

### 11.1 心跳与模型级注册
1. **心跳接口与请求/响应完整示例**：§6 要求通过 `POST /api/cluster/lease/heartbeat` 的 `models` 数组按模型/组上报，节拍 5 秒。请提供：
   - 请求/响应完整 JSON 示例（含鉴权头，是否仍是 `X-Agent-Token`）；
   - 一个节点有 2 张卡（70 GPU0/GPU1）时，是一个心跳请求内 `models` 含两条，还是需要按卡分别请求？
   - `active`、`queue`、`oldest_wait_s`、`workers`、`available`、`loaded`、`actual_gpus`、`placement_adopt`、`center_placement` 的类型与语义；是否有 `cards`、`mem_budget_mb`、`epoch` 字段；`actual_gpus` 是宿主机物理 GPU 号还是容器内序号？
   - 心跳失败/超时/400 时节点应如何重试，中心 `models` 行何时失效（§6 写 15 秒）？
2. **`serving/waiting` 口径**：我们拟把 `active` 报“实际解析中的任务数”（每卡最多 2），`queue` 报“等待槽位的任务数”；`loaded` 表示模型是否驻留显存（含空闲 15 秒窗口）；`available` 在卡允许列表内且控制器健康时为 true。请确认该口径是否符合中心选择 placement 的预期。
3. **group_id 命名冲突**：§6.1 写“每卡 `group_id=mineru-gpu-<gpu>`”，§4 adopt 示例是 `"group_id": "ocr-mineru-..."`。当前 MinerU 71 GPU0 与 70 GPU0 都使用 `mineru-gpu-0`。请明确：`group_id` 是否要求全局唯一（如 `mineru-70-gpu0` / `mineru-71-gpu0`）？若允许 `mineru-gpu-<gpu>`，中心是否严格按 `(server_id, OCR, mineru, group_id)` 区分，心跳 `models` 中是否需要额外字段区分多卡？
4. **模型名**：MinerU 心跳/adopt 的 `model` 固定字符串是否是 `mineru`？`domain` 是否固定 `OCR`？

### 11.2 placement / adopt
5. **请求流转与卡选择**：§3/§4 描述中心收到中心入口请求后注入 `X-Aster-Placement-Id/X-Aster-Group-Id/X-Aster-Gpus/...` 转发到节点 5555；节点控制器需要 adopt 后按该组卡执行。请确认：
   - 30 个并发 `/file_parse` 或 `/api/upload_with_progress` 请求，每个请求是否都有独立 `placement_id/request_id/attempt_id`？还是中心可对同一 `group_id` 复用同一 placement 并共享一个租约？
   - 同一卡已有 active 租约时，新的 placement 是否 adopt 返回同一 `lease_id/epoch`？还是重新签发新 epoch？节点如何判断“共享组”而不是“重复建组”？
   - 70 上 GPU0/GPU1 是独立 group，中心 placement 是否会指定具体 `group_id`（对应单卡）？节点收到后只允许投递到该卡、不得本地另选卡，对吗？
6. **adopt 调用细节**：
   - adopt 是节点控制器直接 POST 中心 `/api/cluster/lease/adopt`，还是 Agent 代理？控制器本机用 `/etc/imagehub/agent.env` 的哪个令牌（`IMAGEHUB_AGENT_TOKEN` / 节点令牌）？
   - 中心转发到节点 5555 的完整头列表、是否剥离客户端同名头、adopt 请求体 shape（`model/group_id/gpus/workers/mem_budget_mb`）缺省值；如何从 `X-Aster-Gpus`（`[0]` 或 `0,1`）解析；
   - adopt 失败（400/404/409/410/429/503）时节点应返回的具体响应体（§4 仅给 `{"error":"not_admitted","executed":false,"placement_id":"..."}`）；429 队列满是否必须由节点在 adopt 前或后返回？
   - `expires_at: 0.0` 表示不过期还是立即过期？adopt 成功后 `renew` 仍用现有 `/api/cluster/lease/renew` 吗？
7. **placement 过期/释放与组租约**：§4 写 placement 响应结束或 10 分钟宽限后过期，§5 写组不因单个请求结束而释放、只有组空闲与卸载确认后才释放。请明确 MinerU 一个卡组（如 `gpu0`）同时服务 30 个任务时：
   - 每个任务请求结束后是否只释放 placement，不释放租约；
   - 最后一个任务结束后节点按自身 15 秒空闲→卸载/停容器/显存确认→整组 release，是否需要调用特殊 `placement close` 还是只 release 租约？
8. **同步 `/file_parse` 与队列**：同步 `/file_parse` 请求到达后，按 §4 “工作请求到达网关/控制器后、加入执行队列或加载前 adopt”；adopt 成功后任务进入每卡队列（当前实现每卡统一 2 执行、其余 `queued` 等待，`queue_position` 可查）。请确认同步请求在排队等待期间中心超时/断连语义（§4：已开始执行不得换机重放；排队未开始是否可由客户端重试新 attempt？）。

### 11.3 任务/对象注册、回源与 08 工作台
9. **对象注册与 ID 替换**：
   - 当前 MinerU 有同步 ZIP 的 `/file_parse`（响应是二进制 ZIP，没有 task_id JSON）、异步 `/api/upload_with_progress`（返回本地 `task_ids`）、`/api/tasks` 列表、`/api/task/{id}`、`/api/task/{id}/markdown|asset|download`、`/output/raw/...`。按 §7 是否要求 MinerU 网关在响应前对 `task_ids` 及列表全部注册对象并替换为 `obj_...`/中心 URL？同步 `/file_parse` 是否也要为每个文件注册任务对象？客户端如何获知返回的全局 ID？
   - `local_id` 目前是 UUID；08 工作台现有本地任务/外部缓存使用本地 UUID。切换到中心对象后，08（独立 UI 服务 `http://192.168.0.8:5560/`）是否应直接改调中心 `/ocr/mineru/` 并使用中心对象 ID？对象列表/详情返回 JSON 字段名是否由中心统一重写（`task_id`→`object_id`？还是保持 `task_id` 值换成全局 ID）？
   - §2.1 要求上传完成后返回全局 upload/file/object ID 作为 queue/start 等必填输入。MinerU 的 `/api/upload_with_progress` 当前一步完成“上传+建任务+入队”，不返回独立 upload_id；`/file_parse` 也是 multipart 一步。MinerU 是否必须拆成“上传对象 + 入队/解析”多步，还是可保留一步接口（由中心/网关在响应中注册对象）？
10. **节点离线/容器空闲停止后的读与报告**：
   - MinerU 采用“卡空闲 15 秒→停容器全释放显存”，停容器期间该卡 5555 后端的 `/api/tasks`、`/api/task/{id}`、下载、assets 不可达。§7 要求节点离线返回不可用、不得换机假查；但任务已完成且结果/源 PDF 已缓存到 08。请确认：
     - 任务完成后是否必须用 `POST /api/cluster/objects/report` 上报 status/`local_path`？中心列表能否基于对象索引返回已停容器任务的状态，还是必须回源节点导致不可用？
     - 结果对象（资产/下载/源文件）是否要求节点保持可读？若节点容器停止，中心/客户端是否接受返回“节点暂不可用”，还是要求 MinerU 提供不依赖卡容器的只读结果服务？
     - 08 本地缓存（外部任务结果+源 PDF）是否可作为“离线仍可读”的补充，不影响中心回源契约？
11. **删除路径**：§2 提到候选 MinerU `DELETE /api/task/{id}` 列入 `pending_external_contract`，要求确认前 fail-closed。请明确 MinerU 是否必须实现上游 `DELETE /api/task/{id}`（删除任务记录/对象/结果目录/源文件？权限 owner？）以及中心对象删除的先后顺序和失败语义；目前 08 的“删除/清空”仅隐藏本地记录并清理 08 缓存，不删引擎侧任务/结果。

### 11.4 路由契约、鉴权与切换
12. **route registry**：请提供 `docs/contracts/ocr-paddleocr-routes.json` 当前完整内容/模板，及 MinerU 需要补充/确认的接口分类（work/read/aggregate/static/health/delete）。MinerU 控制器当前还提供 `/api/queue/status`、`/api/queue/stop`、`/api/clear_all`、`/api/file_list`、`/api/remove_file`、`/api/start_background_processing`、`/api/retention`、`/api/maintenance/cleanup`、`/control/*`、`/health`、`/` 等；其中哪些需纳入外部 route registry、哪些仅节点内部使用？未登记路径中心 fail-closed 404 时，MinerU 现有 08/脚本调用是否受影响？
13. **鉴权/owner/UI**：§2 要求网页走 Aster SSO、脚本用 API Key、匿名 401。MinerU 08 工作台（5560）目前无鉴权、直接调 50 `/mineru/`；切到中心 `/ocr/mineru/` 后，08 如何携带 Aster 用户会话/API Key？中心是否接管 08 的 SSO（或 08 需实现代理登录/401 引导）？节点 5555 是否只信任 Agent/中心链路并剥离外部头（含直连 5555 是否立即关闭）？
14. **旧入口与 50 router 退出**：§9 要求多机启用后 5555/5562 旧直连退出、不得新旧双轨。请明确：
   - 当前用户入口 `https://192.168.0.50:8443/mineru/`（我们部署的 50 router 7880）与中心新入口 `/ocr/mineru/*` 的关系：是否关闭旧 `/mineru/` 路由，由中心 8443 直接转发到节点控制器 5555？
   - 切换维护窗口步骤、回滚条件；中心如何确认 70/71 控制器已切到 adoption 模式并停用本地 `/api/cluster/lease/acquire`？MinerU 控制器是否需要配置开关（如 `center_placement=1`）在双模式间切换？
15. **实际 GPU 绑定核验**：§5 要求 `ocr.load`/控制口/容器启动新增并核验物理 GPU 参数，配置/租约/进程实际卡一致。MinerU 当前每卡独立容器（`docker run --gpus "device=<gpu>"`，容器内 `MINERU_DEVICE_MODE=cuda:0`），控制口 `/control/load` 无 gpu 参数。请明确：
   - 中心期望的核验方式/接口（是否要求 `/control/load` 请求体带物理 `gpu`/`group_id`? 或节点控制器通过 docker/nvidia-smi 自检并心跳上报 `actual_gpus` 即可？）；
   - 70 GPU1 容器内 cuda:0 对应宿主机 GPU1，心跳/`actual_gpus` 应报 `[1]` 还是 `[0]`？如要求控制口校验，请提供 `ocr.load` 契约字段。
16. **yield_leases**：§6.1 写外部 MinerU 与 PaddleOCR 控制器都需消费心跳响应 `yield_leases`。按业务口径，71 GPU0 优先级是 `OCR/mineru > 其它域`（让路是其它域给 MinerU 让路，MinerU 为高优先级受益方）。请确认 MinerU 控制器**是否无需实现 yield_leases 消费/让路**，或是否存在 MinerU 需让路给更高优先级域的配置/场景？如需要，请提供 yield 响应示例、时限、在途任务处理与释放确认要求。
17. **结果对象注册/资产路径**：§7 要求 assets/`/asset`/output 都支持全局对象定位。请给出 `GET /output/raw/...` 类静态结果文件、08 缓存 ZIP 下载、`/api/task/{id}/source` 源 PDF 是否都需要对象注册/中心 URL；对象 `kind` 取值有哪些（task/source/asset/zip？），中心是否代理大文件流式下载（响应上限、超时是否已按 §8 调整）。
18. **中心接口/版本匹配**：请提供中心 0.40.22 对应的心跳/placement/adopt/对象注册接口文档或 OpenAPI/测试工具（含测试用 placement_id 生成方式/联调环境），以及联调验收时 `models[]` 期望示例（MinerU 70 GPU0/GPU1 + 71 GPU0 三行）。另外 §4 adopt 校验“完整形状”，若中心到节点转发头与心跳 shape 不一致时节点如何定位；请给一个 70 双卡 + 71 单卡的端到端示例时序。

以上问题请 Aster 逐项回复后，MinerU 侧再排期接入模型级心跳、placement/adopt、对象注册/报告与入口切换。

---

## 12. Aster 回复（0.40.22，2026-12-19）

说明：本节为 Aster 对 §11 的正式逐项回复，对应已部署的 Aster 0.40.22（代码 HEAD `8c6333c`，§4 示例与 §6.1 `group_id` 已校正）；**仅为契约回复，不包含 Aster 代码改动或外部 MinerU/PaddleOCR/Agent 改动**。若本文档前文与本节不一致，以本节和 §6.1 为准。

### 12.1 心跳与模型级注册

#### 1. 心跳接口与请求/响应完整示例

- 接口：`POST https://192.168.0.50:8443/api/cluster/lease/heartbeat`
- 鉴权：请求头 `X-Agent-Token: <本节点 Agent 令牌>`（节点 `/etc/imagehub/agent.env` 的 `IMAGEHUB_AGENT_TOKEN`，不是用户 API Key、不是管理员令牌）；TLS 校验使用节点已有的 `/etc/imagehub/agent-ca.crt`（或系统信任的对应 CA），不得关闭证书校验。
- 请求体上限 64 KiB；顶层必须是 JSON 对象，`domain` 必须是 `IMG/VID/TTS/ASR/OCR/PADDLEOCR` 之一；`models` 必须是数组（最多 256 项），元素必须是对象，拒绝 NaN/Infinity、重复键、嵌套过深等非法 JSON。顶层结构非法明确返回 400（不写内存/DB）；`models` 元素内控制字段缺失/类型非法时入口可接收，但该模型心跳不会被候选选中（不伪造 0/False/[]）。
- **一个节点的一个域必须一次请求携带本节点该域全部卡**。中心按 `(server_id, domain)` 整包覆盖 `models`；70 上有 GPU0/GPU1 时，`models` 必须在**同一个 OCR 心跳请求**中包含两条；不能按卡分开发两次请求（后一次会覆盖前一次）。71 单卡则一条。PADDLEOCR 是另一个 domain，单独发请求。

70 两卡请求示例：

```http
POST /api/cluster/lease/heartbeat HTTP/1.1
Host: 192.168.0.50:8443
X-Agent-Token: <节点令牌>
Content-Type: application/json

{
  "domain": "OCR",
  "lease_id": "",
  "epoch": 0,
  "active_jobs": 0,
  "queue_depth": 0,
  "oldest_wait_s": 0,
  "loaded_models": [],
  "gpu_usage": {},
  "models": [
    {
      "model": "mineru",
      "group_id": "grp-791aa08d4e1b2bec721fe571e9ed77b183bd4482",
      "active": 0,
      "queue": 0,
      "oldest_wait_s": 0,
      "workers": 1,
      "available": true,
      "loaded": false,
      "actual_gpus": [0],
      "placement_adopt": 1,
      "center_placement": 1
    },
    {
      "model": "mineru",
      "group_id": "grp-1cbcfc80b5cc141fcd2170f7a27f21c567cdcb3c",
      "active": 0,
      "queue": 0,
      "oldest_wait_s": 0,
      "workers": 1,
      "available": true,
      "loaded": false,
      "actual_gpus": [1],
      "placement_adopt": 1,
      "center_placement": 1
    }
  ]
}
```

71 单卡请求模型条目（其余顶层字段同上）：

```json
{
  "domain": "OCR",
  "lease_id": "",
  "epoch": 0,
  "active_jobs": 0,
  "queue_depth": 0,
  "oldest_wait_s": 0,
  "loaded_models": [],
  "gpu_usage": {},
  "models": [
    {
      "model": "mineru",
      "group_id": "grp-791aa08d4e1b2bec721fe571e9ed77b183bd4482",
      "active": 0,
      "queue": 0,
      "oldest_wait_s": 0,
      "workers": 1,
      "available": true,
      "loaded": false,
      "actual_gpus": [0],
      "placement_adopt": 1,
      "center_placement": 1
    }
  ]
}
```

成功响应（0.40.22 起始终包含服务器级 `yield_leases`；可为空）：

```json
{"ok": true, "yield_leases": []}
```

- `models` 条目字段类型与语义（`parse_model_heartbeat` 严格校验）：
  - `model`：非空字符串，MinerU 固定 `"mineru"`。
  - `group_id`：非空合法组 ID，见第 3 问（必须为中心域级 `grp-...`）。
  - `active`：非负整数，本卡实际执行中的任务数。
  - `queue`：非负整数，本卡等待槽位的任务数。
  - `oldest_wait_s`：**必填**非负有限数值（int/float，禁止 bool/NaN/Inf），无等待填 `0`，不要省略或填 `null`。
  - `workers`：正整数，本组/本卡对外声明的并发容量；需与中心配置一致（见第 2 问）。
  - `available`：严格布尔；卡允许且控制器健康、可接单时为 `true`，加载/卸载中、错误、不在允许列表时为 `false`。
  - `loaded`：严格布尔；模型是否驻留显存（15 秒空闲驻留期内仍为 `true`，直到卸载/停容器并核验显存释放后才为 `false`）。
  - `actual_gpus`：非负整数且去重后的数组，**必须报宿主机物理 GPU 号**；70 GPU1 容器内 `cuda:0` 也必须报 `[1]`，不能报容器序号 `[0]`。冷态未加载时允许空数组 `[]`；一旦非空必须等于配置组卡集，`loaded=true` 时必须精确等于配置组卡集。
  - `placement_adopt`、`center_placement`：严格整数 `0` 或 `1`（不能为 bool/字符串）；参与中心 placement/adopt 的组必须均为 `1`。
  - 不需要提供 `cards`、`mem_budget_mb`、`epoch` 作为 `models` 元素字段；组容量/内存取中心配置与租约 profile 记录，`models` 内未声明字段会被忽略。
- 心跳节拍建议 5 秒；中心接收时间超过 **15 秒**或领先当前时间超过 **5 秒**解析为不新鲜：该模型心跳不再参与候选/多机就绪判定（约连续 3 拍不可达即不可调度），但不会因此释放已有租约。恢复上报后自动重新可调度。
- 失败处理：网络错误/超时/5xx 下拍继续发送全量 `models`；401 检查节点令牌配置（不要改成用户 API Key）；400 检查 JSON 结构/字段并修正载荷，不能把失败当 0 继续伪造状态；单个模型心跳失败/跳过时不得停止已有租约执行器或假称空闲。
- **重要集成前置（必须协调）**：当前 Aster 节点 BFF 也会按 5 秒周期发送 OCR 域心跳，且不携带 `models`（中心归一化为 `models=[]`）。如果 MinerU 控制器另外独立 POST 带 `models` 的 OCR 心跳，BFF 下一拍会把 `models` 覆盖为空，导致控制器上报全部失效。切换前必须二选一：由 Aster 侧调整 BFF 合并/停用该节点的 OCR 观测心跳，或节点只保留控制器一路发送；**禁止 BFF 与外部控制器两路同时独立写同一 `(server_id, OCR)`**。该协调尚未在 0.40.22 自动完成，是外部接入的前置工作项。

#### 2. `serving/waiting` 口径

基本符合，按以下口径执行：

- `active`：该卡当前实际执行/解析中的任务数（含正在加载后执行的任务；纯加载是否计入可由控制器定义但需与 `/health` 观测一致）。
- `queue`：等待该卡槽位的任务数；`oldest_wait_s` 为最老等待时长（秒），无等待为 `0`。
- `loaded`：模型/容器是否驻留显存；15 秒空闲退租窗口内仍为 `true`，卸载并确认显存释放后变 `false`。
- `available`：卡在允许列表且控制器健康、非停止/卸载/错误状态时为 `true`；任一组问题应置 `false` 并在 `actual_gpus/loaded` 如实反映，不能把不可用卡报成可接单。
- `workers` 与中心配置：中心候选计算 `effective_workers = min(配置组容量, 心跳 workers)`；自 0.40.12 起**不按 `remaining_capacity` 过滤**，所有可用组都进入候选并按每组 work 数循环排列，排队由节点队列承担，`active/queue/oldest_wait_s` 作为观测与循环步长输入。生产当前 70/71 中心配置 `workers_map={"0":1,"1":1}`、`workers=1`。如果 MinerU 每卡要并发 2，**中心配置 `workers_map`/组容量与心跳 `workers` 必须同时改为 2**；只改一边不会增加有效容量。

#### 3. `group_id` 命名冲突

- 中心 placement/心跳的 `group_id` 是**域级组 ID**，由中心和节点共同算法生成，不是客户端自定义名称：

```text
group_id = "grp-" + sha256(
  json.dumps([domain.upper(), sorted(int(g) for g in gpus)],
             ensure_ascii=False, separators=(",", ":"))
).hexdigest()[:40]
```

- OCR GPU0：`grp-791aa08d4e1b2bec721fe571e9ed77b183bd4482`；OCR GPU1：`grp-1cbcfc80b5cc141fcd2170f7a27f21c567cdcb3c`。
- **不要求 `group_id` 全局唯一**；中心按 `(server_id, domain, group_id)` 区分，同一 `(server_id, domain)` 内每个组成员集合唯一。70 GPU0 与 71 GPU0 的 `group_id` 相同（都是 `grp-791...`）是正常的，由 `server_id` 区分；70 的 GPU0/GPU1 必须是两个不同的单卡组，各自在同一个心跳的 `models` 中占一行，无需额外区分字段。
- `mineru-gpu-<gpu>` 只是旧 `/api/cluster/lease/acquire` 路径的客户端自定义 `group_id`，**不是中心 placement/adopt 的组 ID**：中心候选按配置组 ID 匹配心跳，adopt 请求的 `group_id` 必须等于 placement 记录；继续在心跳/adopt 上报 `mineru-gpu-*` 会导致候选不匹配或 adopt 400。切换维护窗口必须先释放旧 `mineru-gpu-*` 租约，再统一切换到 `grp-...`，不能混用。

#### 4. 模型名/域名

- OCR：`domain="OCR"`、`model="mineru"`（固定）。
- PADDLEOCR：`domain="PADDLEOCR"`、`model="vl"` 或 `"v6"`。心跳/adopt 的 domain 中心会归一化为大写，但请保持发送大写固定值。

### 12.2 placement / adopt

#### 5. 请求流转与卡选择

- 每个客户端工作 HTTP 请求（`/ocr/mineru/file_parse`、`/api/upload_with_progress`、`/api/queue/start` 等）由中心分别生成**独立**的 `placement_id/request_id/attempt_id`；30 个并发请求就是 30 个不同 placement，即使都落在同一 `(server, group)` 也不会共享 placement。客户端重试必须使用新 `attempt_id`（同一 `(owner, request_id, attempt_id)` 一旦用于放置尝试即不可复用，含超时/中止/拒绝等终态）；同一 placement 的 adopt 幂等重试可携带原 `request_id/attempt_id`。
- 一个 placement 绑定一个确定的目标 `(server_id, domain, group_id, gpus, model profile)`。若该卡/组**已有 active 域级租约**，新的 placement 在 adopt 时复用同一租约，返回**同一个 `lease_id/epoch`**，不会为每个请求新建租约或新 epoch；只有该租约释放后重新授予才产生新 epoch。节点应按 `(lease_id, epoch, group_id, gpus)` 识别共享组、按 placement/请求维护引用计数；不得本地再建第二个组/二次 acquire。不同卡/不同组则是独立租约。OCR 域级租约身份不含 model，`model` 保存在 placement/请求 profile 中。
- 70 GPU0/GPU1 是两个独立单卡组；中心 placement 的受信头会明确携带具体 `group_id`、`gpus`（`[0]` 或 `[1]`）、`workers`、`mem_budget_mb`。节点**只能按该组指定卡执行**，不得本地另选卡、跨卡拼组或改写 group_id；发现 shape/group/卡不匹配，应在执行前返回 `not_admitted` 400。
- 71 GPU0 规则（0.40.22）：仅当有效 MinerU 请求未获得/未复用任何租约、当前没有可用 active 的 `OCR/mineru` 租约、且 71 GPU0 被其它域 active 租约占时，中心让 71 GPU0 其它域租约 `yielding`（停止新任务，在途完成，沿用 15 秒空闲退租），释放后优先回填 MinerU；若 MinerU 已有 active 租约（例如 70 GPU0），不让 71 GPU0 让路。保留期内其它域对该保留组的首次 adopt 会收到中心 `503 PlacementUnavailable`（已 adopt 的幂等重试放行），节点按其未接单处理。

#### 6. adopt 调用细节

- 控制器**直接 HTTPS POST 中心** `https://192.168.0.50:8443/api/cluster/lease/adopt`，不经 Agent，也不调用旧 `lease/acquire`；鉴权用本节点 `X-Agent-Token: <IMAGEHUB_AGENT_TOKEN>` 和 CA `/etc/imagehub/agent-ca.crt`；请求体为严格 JSON。
- adopt 请求体所有字段必填，**不接受未声明额外字段**（请求体中的 `server_id` 会被忽略；server_id 只能由令牌映射）：

```json
{
  "placement_id": "plc_...",
  "request_id": "req_...",
  "attempt_id": "att_...",
  "domain": "OCR",
  "model": "mineru",
  "group_id": "grp-...",
  "gpus": [0],
  "workers": 1,
  "mem_budget_mb": 0
}
```

  `domain`、`model`、`group_id`、`gpus`（升序非负唯一整数数组）、`workers`（非负整数，配置组需为正容量）、`mem_budget_mb`（非负整数）全部必须严格等于中心转发头值和本组配置，不能缺省补 0、不能重新计算组 ID。`gpus` 在中心 `X-Aster-Gpus` 中是紧凑 JSON 数组字符串（如 `[0]`、`[0,1]`）；节点应按 JSON 整数数组严格解析（可兼容逗号分隔旧形式，但不能把逗号形式当作中心保证）。
- 中心转发到节点 5555 的受信头列表：`X-Aster-Placement-Id`、`X-Aster-Request-Id`、`X-Aster-Attempt-Id`、`X-Aster-Model`、`X-Aster-Group-Id`、`X-Aster-Gpus`、`X-Aster-Workers`、`X-Aster-Mem-Budget-Mb`。中心在入口剥离客户端自带的所有 `X-Aster-*` 头后再注入这些头；Agent 也必须剥离客户端伪造的同名/身份头并只透传中心注入值，节点只信任来自中心/Agent 链路的受信头。
- adopt 错误与节点外显响应：
  - 中心返回：400 字段/形状/模型或组不匹配；404 placement 不存在或不属于本节点/owner 不符；410 placement 已过期/撤销/租约失效；401 令牌无效；409 用于 renew/release 的旧 epoch（节点 adopt 收到也按未接单处理）；429 配额/队列限制；503 存储故障或 GPU 优先级保留（首次 adopt 被阻断）。
  - 节点对工作请求的未接单拒绝只允许状态码 `400/429/503`，响应体：

```json
{"error": "not_admitted", "executed": false, "placement_id": "plc_..."}
```

  节点收到中心 404/409/410 时可映射为 400；收到 400/429/503 原样映射；其它中心错误或网络/超时/响应丢失属于**adopt 结果不明**，必须返回普通 503（或错误）且**不能**返回 `not_admitted` 假称未接单，同时保留本地待释放租约清理重试（若中心已成功）。
  - 队列满：节点应在 adopt **之前**判断本地容量/队列；满则直接返回 429 `not_admitted`。一旦 adopt 成功（已接单/DOMAIN_OWNED），不得再回 `not_admitted`；后续只能正常排队/执行或返回普通已接单错误。中心在 adopt 成功但响应形状异常时也绝不会按未接单重放，节点需保留可释放记录并清理。
- `expires_at: 0.0`：在租约语义中表示**无过期**（不是立即过期；中心 `ttl_s=0` 时不设置过期时间）。不要依赖 0；中心 placement 创建租约默认正 TTL（placement `ttl_s=900`）；未 adopt placement TTL 默认 600 秒，adopt 后长同步请求的 placement 有效期按 `adopted_placement_ttl_s` 默认 7200 秒延长（有界可配，上限 86400），响应结束后首次对象注册宽限 600 秒。建议节点请求/续租使用正 TTL 并在到期前续租；如收到 `expires_at=0`，不能当作已过期立即释放，应告警并按非过期租约保持安全释放流程。
- 续租仍用 `POST /api/cluster/lease/renew`，节点令牌鉴权，请求体 `{"domain":"OCR","lease_id":"...","epoch":N,"ttl_s":900}`，成功返回 `{"ok":true,"expires_at":...}`；旧 epoch 返回 409，已过期/unknown 返回 404，不得续租 unknown。整组释放用 `POST /api/cluster/lease/release`，请求体 `{"domain":"OCR","lease_id":"...","epoch":N}`（**不得携带 `gpus`**，带 `gpus` 直接 400），成功返回 `{"ok":true}`；旧 epoch 409，不存在/无权 404。续租/释放均须与租约实际持有状态一致，释放成功后节点删除本地组账本。

#### 7. placement 过期/释放与组租约

- 每个任务请求结束只结束该请求的 placement（中心在 HTTP 响应完成/超时/取消时结束 placement；adopt 后已结束 placement 在宽限期内仍允许对象注册，注册宽限 600 秒），**不会自动释放域级租约**。同一组 30 个任务共享一个 lease，节点按请求引用计数维护。
- 最后一个任务/请求结束后：组 `users/active/pending` 归零 → 按 Aster 0.40.21/0.40.22 规则等待 **15 秒**空闲（期间有新 placement adopt/新请求则复用并清除计时）→ 卸载/停该组容器 → 核验进程、端口、显存释放 → 调用 `POST /api/cluster/lease/release` 整组释放。**不需要调用任何特殊 `placement close`**：中心没有节点侧 placement close 接口；placement 由中心结束/过期，租约只由节点整组 release。释放失败按 5 秒重试并保留租约，不得先删本地账本。
- 同组多模型或同组多个请求任一未结束都不释放；模型级 profile 变化不改变域级组租约身份。单卡组逐组独立释放；多卡组只能整组释放。

#### 8. 同步 `/file_parse` 与队列

- 工作请求到达节点后，按 §4 在**加入执行队列或加载前**先 adopt；adopt 成功即进入已接单队列并记录 placement 引用。队列排队状态可查询，排队不改变租约共享关系。
- 同步请求在排队期间如中心 HTTP 超时/断连/取消：中心会结束该 placement（并可能按配额/重试策略处理），但**不得把同一 placement 换到另一节点重放**；客户端重试必须使用新的 `attempt_id`，中心会生成新的 placement。节点应监听请求取消/placement 结束并尽量取消尚未开始的排队项；**一旦任务已开始执行**，不能回 `not_admitted`，应由节点按自身任务语义完成或取消并确保对象状态上报；中心不会自动重放未完成/结果不明的执行请求。
- 已 adopt 后若中心响应丢失，节点保持已接单/执行状态并在本地记录租约，不能向中心声称未接单；后续按正常结果/状态对象上报或清理。若节点在 adopt 前判断队列满，应直接 429 `not_admitted`，中心可选择其它候选/新 attempt。

### 12.3 任务/对象注册、回源与 08 工作台

#### 9. 对象注册与 ID 替换

- 注册接口：`POST https://192.168.0.50:8443/api/cluster/objects/register`，节点令牌 `X-Agent-Token`，请求体仅允许 `placement_id` 和 `objects`；`server_id/domain/owner` 由节点令牌和 placement 推导，外部不得自报。placement 必须处于已 adopt（DOMAIN_OWNED）或已 adopt 的 FINISHED/EXPIRED 宽限内（600 秒），过期/撤销返回 410；`local_path` 必须为节点相对路径、`kind` 必须在允许集合内，`status` 默认 `queued`。注册幂等键为 `(server_id, domain, kind, local_id)`，重复返回同一 `object_id`；全局 `object_id` 冲突 409。
- 注册响应是 `{"ok":true,"objects":[{kind,local_id,object_id,url}]}`；`object_id` 形如 `obj_<32位hex>`。`url` 规则为把 `local_path` **路径段**中的 `local_id` 替换为 `object_id` 并加 `/ocr/mineru` 前缀：路径型对象（如 `/api/task/<local_id>`、`/api/v1/files/<local_id>/assets`、`/output/raw/<local_id>/...`）生成可用的 `/ocr/mineru/.../obj_...` URL。查询型 local_path（如 `/api/download_zip?task_id=<local_id>`、`/asset?object_id=<local_id>`）当前 `build_object_url` 无路径段可替换，返回的 `url` 是通用 `/api/objects/<id>/content`；OCR 当前不支持通用 content 回源（404），不能使用该 `url`，客户端应使用中心命名空间查询路径：`/ocr/mineru/api/download_zip?object_id=obj_...`（或 `?task_id=obj_...`，值必须是 `kind=zip` 对象）与 `/ocr/mineru/asset?object_id=obj_...&path=...`（`kind=asset`）。注册时 `local_path` 必须位于该对象真实回源路径下（查询参数用于中心换回 `local_id`），中心读请求会校验重写后路径不越出 `local_path`。
- **响应 ID 替换**：中心代理响应时不解析/改写上游 JSON 的任意 ID 字段，外部 MinerU 网关/08 必须在向客户端返回前完成：异步 `/api/upload_with_progress` 返回 `task_ids` 时，为每个任务注册 `kind="task"`（`local_path` 如 `/api/task/<local_task_id>`），把响应中所有本地任务 ID/任务 URL 替换为中心全局 ID 和中心 URL；可以保留字段名 `task_ids` 但值必须是全局 ID，并建议增加 `object_ids`/`urls` 映射；客户端从响应获得全局 ID。`/api/task/{id}`、assets、output、ZIP 路径同样使用全局 ID URL。
- `/api/tasks`：中心 `/ocr/mineru/api/tasks` 是**中心聚合读**，不转发节点本地 `/api/tasks`；它从 `cluster_objects` 读取当前 owner 的 `domain=OCR, kind=task` 对象，返回 `{"ok":true,"tasks":[{"id","task_id","object_id","local_id","status","created_at","updated_at","server_id","url"}],"total","limit","offset"}`，`id/task_id/object_id` 都是全局 ID，支持 `limit`（1~200，默认 50）、`offset`、`status`、`server_id` 过滤，按 `created_at` 倒序；中心不会调用 MinerU 本地任务表。08 任务列表切中心后应查询此聚合接口，并用返回的全局 ID 查详情/下载。
- 同步 `/file_parse` 返回纯二进制 ZIP 且没有任务 ID/可后续定位 URL 时：**可以保留一步流式接口，不要求为 ZIP 内每个文件注册任务对象**；若响应 JSON 含任务/文件 ID 或后续可下载 URL，则必须先注册对应对象并替换后再响应。一步 `/api/upload_with_progress`（上传+建任务+入队）也可保留，不强制拆成独立 upload_id 多步；但需自行完成对象注册、ID/URL 替换和返回全局 ID。
- **当前 0.40.22 限制（多步 queue/start 需注意）**：OCR/PA 工作路由中心当前只从请求 query/body 扫描定位字段 `object_id/upload_id/file_id/voice_id`（`task_ids` 不是定位字段）并据此推导输入节点硬约束；中心**不会**把 OCR 工作请求 body/query 内的全局 `obj_...` 自动改写为节点 `local_id`（TTS `voice_id` 有专门改写，OCR work 没有）。因此：
  - 推荐当前使用一步 `/file_parse`/`/api/upload_with_progress`，或让 `/api/queue/start` 不依赖全局对象 ID 直接在中心同一工作请求完成；
  - 若必须多步传 `task_ids`/全局 `upload_id`，需先与 Aster 排期扩展 OCR work 请求的定位字段与 body 全局 ID→local_id 改写/契约并测试；在此之前不能把“多步全局 task_ids/upload_id 经中心入队”列为已支持能力。
  - 若工作请求将 `object_id/upload_id/file_id` 作为输入位置字段提供，必须是当前 owner 可见且同域对象；多个定位字段冲突 400，无法确定/无权 404。

#### 10. 节点离线/容器空闲停止后的读与报告

- 任务完成/状态变化应调用 `POST https://192.168.0.50:8443/api/cluster/objects/report`，节点令牌，body 仅允许 `objects:[{object_id,status,local_path}]`（`object_id` 必填，`status`/`local_path` 可选更新；数组 1~256 项，不得重复同一 `object_id`；对象必须属于当前节点，否则 404；不创建新对象，只更新状态/路径和 `updated_at`）。`report` 不依赖 placement，任务结束后应尽快上报终态并更新 `local_path`。
- 中心 `/ocr/mineru/api/tasks` 聚合列表基于对象索引返回任务状态/URL，**即使原节点 5555/容器已停或节点离线，列表仍可读已注册对象的状态（索引未删）**；但 `/api/task/{id}` 详情、assets、`/asset`、output、ZIP 等内容读取必须回源原节点（经 Agent → 5555），原节点/容器不可达时返回原节点不可用（502/503），中心**不会**换节点假查、不会重复执行或从其它节点编造结果。
- 因此“卡空闲 15 秒停容器”可以继续，但需注意：如果 5555 网关本身也停，则详情/下载在停容器期间也不可用；若要求停 GPU 容器后仍可读元数据/结果，可由 MinerU 网关保持常驻、仅停卡容器，并由网关从磁盘提供 `/api/task/{id}`/结果读取（不依赖 GPU 容器），同时保持 `report` 终态已提交。若整个节点离线，返回不可用是契约允许结果。
- 08 本地缓存（外部任务结果+源 PDF）可作为 08 侧补充展示/离线缓存，**不改变中心对象回源契约**，中心不会从 08 读对象内容；若 08 缓存要成为可经中心下载的对象，必须由节点注册对象并通过节点回源提供，08 不是中心模型节点。

#### 11. 删除路径

- 当前 `DELETE /ocr/mineru/api/task/{id}` 仍在 `docs/contracts/ocr-paddleocr-routes.json` 的 `pending_external_contract`，未进入 `_OCR_PADDLE_ROUTE_TABLE`：通过中心调用返回 404 `unknown_ocr_route`（fail-closed）。中心通用对象删除 `DELETE /api/objects/{id}` 及 batch-delete 目前只支持 `IMG/VID` 的 `_OBJ_ORIGIN_KINDS` 回源，OCR/PA 对象会返回 **503 “原节点回源删除尚未接入”**；因此目前**没有**可用的中心 OCR/PA 对象删除路径，08 的“删除/清空”仅隐藏本地记录/清 08 缓存，不等于删除中心对象或引擎任务/结果。
- 若 MinerU 要接入删除：
  1. 明确上游 `DELETE /api/task/{id}` 语义：删除任务记录、结果目录、源 PDF 的范围；幂等（重复删 404/200）；运行中/占用返回 409；owner 鉴权由中心先校验，节点只接受中心回源；
  2. 确认并更新机器契约（移出 `pending_external_contract` 到正式路由表）、Aster 路由映射与回源删除种类/测试；Aster 侧需另行实现（当前版本未实现，不在本节自动生效）；
  3. 顺序固定：中心鉴权/定位对象 → 回源原节点删除并确认成功（原节点 404 视为已不存在）→ 删除中心索引；原节点离线/5xx 保留中心索引并返回 502/503；节点 409 保留索引并返回 409；不得先删索引后回源。删除动作还应清理相关 task/asset/output/zip 对象（按契约范围）并保留审计。

### 12.4 路由契约、鉴权与切换

#### 12. route registry

- 机器契约文件：`docs/contracts/ocr-paddleocr-routes.json`（version 1，`completeness="known_contract"`，`unknown_path_policy="fail_closed_404"`，`status="target"`）；中心实际映射为 `app.py` 的 `_OCR_PADDLE_ROUTE_TABLE`，测试逐条对齐。当前已登记：
  - OCR `POST /ocr/mineru/file_parse`（work，task）、`POST /ocr/mineru/api/upload_with_progress`（work，upload）、`POST /ocr/mineru/api/queue/start`（work，task）
  - OCR `GET /ocr/mineru/api/tasks`（aggregate，task_collection）、`GET /ocr/mineru/api/task/{id}`（read，task）、`GET /ocr/mineru/api/download_zip`（read，zip）、`GET /ocr/mineru/api/v1/files/{id}/assets`（read，asset）、`GET /ocr/mineru/asset`（read，asset）、`GET /ocr/mineru/output/raw/{path:path}`（read，output）、`GET /ocr/mineru/api/version`（read）、`GET /ocr/mineru/health`（health）、`GET /ocr/mineru/`（static）
  - PA `POST /paddleocr/layout-parsing`（work，vl，response_file）、`POST /paddleocr/ocr`（work，v6，response_file）、`GET /paddleocr/health`（health）
  - `pending_external_contract`：`DELETE /ocr/mineru/api/task/{id}`（未生效，fail-closed）。
- 未列入上述已登记表的路径中心一律 404 `unknown_ocr_route`，不会透传到上游。你列出的 MinerU 路径中：`/health`、`/api/version`、`/`、`/api/tasks` 已纳入；`/api/queue/status`、`/api/queue/stop`、`/api/clear_all`、`/api/file_list`、`/api/remove_file`、`/api/start_background_processing`、`/api/retention`、`/api/maintenance/cleanup` 目前**未登记**，通过中心调用会 404；`/control/*` 属于节点内部控制面，不应纳入中心对外 namespace，必须保持节点内部/仅 Agent/本机。`/api/task/{id}/markdown`、`/api/task/{id}/asset`、`/api/task/{id}/download`、`/api/task/{id}/source` 等子路径也未登记，当前不能经中心访问。
- 08/脚本若仍调用上述未登记路径，在切到中心 `/ocr/mineru/*` 后会失败。处理方式：非必要管理/清理路径保持节点内部且切流后关闭旧直连；需要经中心提供的只读/工作路径（例如 `queue/status`、`file_list`）由 MinerU 提出分类、路径、对象定位和权限说明，更新 `ocr-paddleocr-routes.json`+中心路由表+测试后再启用；清理/停止/删除类接口需额外确认 owner/管理员权限，未确认前 fail-closed。

#### 13. 鉴权/owner/UI

- 中心 `/ocr/mineru/*` 统一要求 Aster SSO 会话或有效 API Key（query `apikey`、`Authorization: Bearer`、`X-API-Key`，按现有 Aster 账号/Key 体系），匿名 401；禁止用节点 Agent 令牌替代用户鉴权。owner 来自产生 placement 的初始请求用户/Key（同一 placement 的对象 owner 固定），普通用户只能看/改自己的对象，管理员可管理；一个共享服务 Key 会让所有对象归属同一个 key owner，不能冒充多用户隔离。
- 08 工作台（`192.168.0.8:5560`）是独立 UI/域名：**中心不会自动接管 08 的 SSO**，浏览器 cookie 也不会自动跨主机到 08。08 必须自行实现以下之一：通过 50 同域反向代理/登录引导获取 Aster 会话并代理到中心；或在 08 侧按用户提供/配置 Aster API Key 并透传（按用户隔离需每用户 Key/会话，不能用共享管理员 Key）；并对 401 给出重新登录/输入 Key 引导。中心只按收到的合法凭据识别用户。
- 切换后节点 5555/5562 只应监听回环/仅允许 Agent/中心匹配的受信链路；外部直连 5555 应关闭（当前外部网关可能监听 `0.0.0.0`，由外部实施方收口/防火墙，Aster 不改其部署）。中心入口剥离客户端 `X-Aster-*` 头；Agent/节点必须同样剥离客户端伪造的 `X-Aster-*`/Agent 令牌/用户签名头，只接受中心/Agent 注入的受信上下文。切换前直连 5555 可用性不要与中心并存作为正式入口。

#### 14. 旧入口与 50 router 退出

- Aster 中心只提供 `/ocr/mineru/*` 与 `/paddleocr/*` 命名空间，不提供 `/mineru/`；现有 `https://192.168.0.50:8443/mineru/` 是外部 50 router（7880）入口，不属于 Aster FastAPI 命名空间。中心多机启用后应关闭旧 `/mineru/` 路由，或在维护窗口将其 301 到 `/ocr/mineru/`（由外部 router/nginx 实施）；节点 5555 旧直连与中心入口不能双轨。
- 建议维护窗口切流步骤（外部与 Aster 协同）：
  1. 暂停旧入口新请求；等待 70/71 现有 MinerU 在途任务完成，记录并释放旧 `mineru-gpu-*`/default OCR 租约，确认 GPU/容器/显存释放；
  2. 确认中心与节点配置一致：70/71 OCR 域 enabled、模型 `mineru` enabled、每组 `gpus/workers_map/workers/cards` 与控制器实际并发一致；在中心配置中保留/确认 71 GPU0 的 MinerU 优先级规则；
  3. 外部控制器切换为模型级心跳 + 中心 placement/adopt 模式（是否叫 `center_placement=1` 由外部自行定义；Aster 没有内建模式开关），同时处理 BFF OCR 心跳覆盖问题（第 1 问），确保单节点单域只有一个心跳写入者；
  4. 启用中心 `/ocr/mineru/*`，通过中心 API 做单卡验证：70 GPU0/GPU1 与 71 GPU0 心跳 `models` 可用、中心生成 `grp-...` placement、节点 adopt 成功、`lease_id/epoch` 复用、15 秒空闲整组 release；验证对象注册/列表/回源；
  5. 08 切换到中心 URL/鉴权；关闭旧 50 `/mineru/` router 和 5555/5562 外部直连；如保留旧入口仅 301 到中心，不再直连旧控制器模式。
- 如何确认 70/71 已切到中心放置：管理端 `GET /api/cluster/status` 显示 70/71 的 OCR 心跳 `models` 非空且 `placement_adopt=1/center_placement=1`，lease 的 `group_id` 为 `grp-...` 而非 `mineru-gpu-*`；中心日志/placement 记录出现 adopt；对象注册表有任务对象。中心无法仅凭心跳确认外部进程内部模式，需结合控制器日志/无旧 acquire 调用与无 5555 外部连接。
- 回滚条件：出现放置/鉴权/GPU 绑定/连续失败或对象不可读时，停止中心新请求并等待/安全结束在途 → 节点安全释放新组租约 → 整域切回旧版本模式/旧入口（同一维护窗口完成）；回滚前必须确认无未释放新租约/在途任务；禁止新旧模式同时接单或混用 group_id 版本。

#### 15. 实际 GPU 绑定核验

- 中心侧核验依据是心跳 `actual_gpus` 与配置组 `gpus`：`actual_gpus` 非空时必须等于配置组卡集；`loaded=true` 时必须精确等于组卡集。`actual_gpus` 报**宿主机物理 GPU 编号**：70 GPU1 应报 `[1]`（容器内 `MINERU_DEVICE_MODE=cuda:0` 只是容器内可见序号，不得上报 `[0]`）。`loaded=false` 的冷态允许 `actual_gpus=[]`，但一旦声明加载/可接单必须与配置一致。
- Aster 不定义 `ocr.load` 中心协议，也没有 `/control/load` 的额外字段契约；控制器应在外部完成真实绑定核验：每卡容器启动参数 `docker run --gpus "device=<宿主机物理GPU号>"`、容器内 `NVIDIA_VISIBLE_DEVICES`/`CUDA_VISIBLE_DEVICES`、docker inspect 的 device requests、`nvidia-smi` 实际卡与 `cards.json`/中心配置 `group_id`+`gpus` 一致；任何不一致置 `available=false`/`loaded=false` 并告警，不得接单或上报 ready。若你们在内部 `/control/load` 增加 `gpu`/`group_id` 参数，由控制器校验其与卡配置一致即可，不需要 Aster 新接口。
- 节点 adopt 前还应校验：placement 头 `group_id` 等于本地按 `domain+gpus` 生成的 `grp-...`，`gpus` 与本卡配置一致，`workers/mem_budget_mb` 与本地配置/profile 一致；不一致在 adopt 前/执行前返回 400 `not_admitted`，不得换卡或本地重算。中心候选层已按配置组与心跳 shape 过滤，若中心转发头与心跳 shape 出现不一致（配置/心跳错误），节点必须以受信 placement 头 + 本地配置复核为准拒绝，不能以心跳值自行选卡，需修配置并重新发放 placement。

#### 16. `yield_leases`

- 当前默认规则：`("srv-d314847b", 0) -> OCR/mineru > 其它所有域`（键为服务器 ID `srv-d314847b` 即 71、GPU0）。MinerU 是**高优先级受益方**，当前**不需要**实现让路/消费 `yield_leases` 来给其它域让路；71 GPU0 其它域（TTS/IMG/VID/ASR/PADDLEOCR 等）节点才需要消费并停止新任务/15 秒退租。MinerU 的请求未获租约且无可用 active MinerU 租约时，中心会触发 71 GPU0 其它域让路/保留；MinerU 已有 70 GPU0 active 租约时不影响 71。
- 心跳成功响应仍会返回本服务器全部 `yield_leases`（MinerU 通常为空列表）；建议控制器能安全忽略未知/空列表，不要因字段存在报错。为兼容未来更高优先级规则，元素结构如下（当前可能包含 `gpu`）：

```json
{
  "lease_id": "lease-...",
  "epoch": 12,
  "server_id": "srv-d314847b",
  "domain": "OCR",
  "group_id": "grp-...",
  "gpus": [0],
  "gpu": 0,
  "yield_to": "TTS/indextts2",
  "reason": "priority"
}
```

  若未来规则使 MinerU 本租约出现在 `yield_leases`：收到后只停止该租约新任务/新 adopt（不中断在途），在途引用归零后按自身 15 秒空闲→卸载/停容器/核验显存→整组 `lease/release`；中心清除让路后再恢复接单。当前 71 GPU0 规则下 MinerU 无需等待其它域释放即可使用其优先级（已有 70 租约时也不触发 71 让路）。
- 注意：若 MinerU 继续通过 legacy `/api/cluster/lease/acquire` 申请租约且不消费心跳响应，它仍可作为高优先级触发方参与中心保留判定（中心同时观察 placement 与 legacy 等待者），但按本轮改造要求仍应切换到模型级心跳 + placement/adopt，以获得候选/多机/对象完整能力。

#### 17. 结果对象注册/资产路径

- 合法 `kind`（`cluster_objects.KINDS`）：`task`、`upload`、`file`、`asset`、`output`、`zip`、`response_file`、`job`、`wav`、`audio`、`batch`、`voice`、`image`、`thumbnail`、`video`、`history`、`asr`、`result`、`book`、`object`。**没有 `source` kind**；MinerU 源 PDF 建议用 `file`/`upload`（或若作为结果产物用 `output`）并选择已登记可读路径暴露；`/api/task/{id}/source`（以及 `/markdown`、`/asset`、`/download` 子路径）当前不在 route registry，经中心访问 404，必须改用已登记路由或由 MinerU 补齐契约后由 Aster 加入路由表/测试。
- 各读路由要求对象 `kind` 严格匹配（`_forward_ocr_prepare_object`）：
  - `/ocr/mineru/api/task/{id}` → `kind=task`，路径含全局/本地任务 ID；中心按对象 `local_path` 校验并替换回 `local_id`；
  - `/ocr/mineru/api/v1/files/{id}/assets` → `kind=asset`；`/ocr/mineru/asset` → `kind=asset`（用 `object_id=<全局ID>` query，或兼容旧本地路径；`path` 子路径校验在 `local_path` 下）；
  - `/ocr/mineru/output/raw/{path:path}` → `kind=output`，全局对象 ID 必须在首段 `/output/raw/obj_...`，中心锚定并还原为 `local_id` 后回源；
  - `/ocr/mineru/api/download_zip` → `kind=zip`，定位 query 只允许 `object_id` 或 `task_id` 且值是 **zip 对象**的全局 ID/本地 ID；若只注册了 `task` 对象而没有独立 `zip` 对象，中心按 `kind=zip` 查找会 404。请为可下载 ZIP 单独注册 `kind="zip"` 对象（`local_path` 可用 `/api/download_zip?task_id=<local_id>`，查询参数 `task_id=<local_id>` 会由中心换回本地 ID）；由于该 local_path 是查询型，注册返回的 `url` 可能是通用 `/api/objects/.../content`，客户端应使用构造的中心 URL `/ocr/mineru/api/download_zip?object_id=<zip全局ID>`（带原始 query 参数时同理）。
- 08 缓存 ZIP/结果若仅本地展示，不受中心对象契约约束；若要通过中心下载，必须注册到节点对象并由节点回源流式返回，08 缓存不能充当中心回源源。`/api/objects/{id}/content` 通用内容回源当前仅支持 `IMG/VID` 对象，OCR 对象请使用对象注册返回的 `/ocr/mineru/...` URL（namespace 路由），不要走通用 content 接口。
- 大文件/流式（2026-12-19 口径更新，详见 §14 第 12 项）：VID、OCR/MinerU、PADDLEOCR 等均有数 GB 级上传/结果/ZIP/视频下载，**64 MiB 请求上限与 512 MiB 响应/下载上限不是契约且不得作为限制**。Aster 0.40.23 / Agent 0.7.4 已改为：中心默认单请求与磁盘配额不设固定字节上限（受 `min_free_bytes` 磁盘保护与内存 256 MiB 有界约束）、请求体超时为分块空闲超时、body 扫描/上游转发超时独立可配置；Agent 请求/响应分块流式代理、无固定大小上限、不整体读入内存、不静默截断；对象内容回源、VID `_video_download`/远端视频读取、TTS 批量下载去除固定 512 MiB/1 GiB 字节上限。外部 MinerU/PADDLEOCR 节点网关与控制器必须同步流式化；50 nginx/入口必须在维护窗口同步调整 `client_max_body_size 0`、缓冲与长超时并压测。不能只改一端；外部未改造前不得宣称 GB 级端到端通过。

#### 18. 中心接口/版本匹配与联调示例

- 中心版本：Aster **0.40.22**（代码 HEAD `8c6333c`，三机 50/71/70 已部署）；接口契约以本文档 §3/§4/§6/§6.1/§7/§8 及 `docs/contracts/ocr-paddleocr-routes.json` 为准，测试参考 `tests/test_cluster_heartbeat.py`、`tests/test_placement_runtime.py`、`tests/test_ocr_center_routes.py`、`tests/test_cluster_objects.py`、`tests/test_gpu_priority_yield.py`、`tests/test_ocr_route_contract.py`。Aster **没有手工签发 placement_id 的公开 API**：`placement_id`（格式 `plc_[A-Za-z0-9._:-]{1,127}`）由中心收到合法工作请求后自动生成；本地联调可用 pytest TestClient/上述测试夹具，生产联调在维护窗口使用测试 API Key 调用 50:8443 的 `/ocr/mineru/file_parse`/`/api/upload_with_progress` 等命名空间入口，不要直接伪造 placement_id 调 adopt。
- 联调 `models[]` 期望示例（70 `srv-70` 两卡 + 71 `srv-d314847b` 单卡；两个节点各自发一次 OCR 心跳，中心看到三条模型心跳）：

```json
[
  {
    "server_id": "srv-70",
    "domain": "OCR",
    "model": "mineru",
    "group_id": "grp-791aa08d4e1b2bec721fe571e9ed77b183bd4482",
    "gpus": [0],
    "workers": 1,
    "active": 0,
    "queue": 0,
    "oldest_wait_s": 0,
    "available": true,
    "loaded": false,
    "actual_gpus": [0],
    "placement_adopt": 1,
    "center_placement": 1
  },
  {
    "server_id": "srv-70",
    "domain": "OCR",
    "model": "mineru",
    "group_id": "grp-1cbcfc80b5cc141fcd2170f7a27f21c567cdcb3c",
    "gpus": [1],
    "workers": 1,
    "active": 0,
    "queue": 0,
    "oldest_wait_s": 0,
    "available": true,
    "loaded": false,
    "actual_gpus": [1],
    "placement_adopt": 1,
    "center_placement": 1
  },
  {
    "server_id": "srv-d314847b",
    "domain": "OCR",
    "model": "mineru",
    "group_id": "grp-791aa08d4e1b2bec721fe571e9ed77b183bd4482",
    "gpus": [0],
    "workers": 1,
    "active": 0,
    "queue": 0,
    "oldest_wait_s": 0,
    "available": true,
    "loaded": false,
    "actual_gpus": [0],
    "placement_adopt": 1,
    "center_placement": 1
  }
]
```

  （实际心跳请求中按节点拆分：`srv-70` 请求的 `models` 含前两条，`srv-d314847b` 请求的 `models` 含第三条；`server_id` 不在请求体中，由节点令牌映射。上表为联调时中心视图/验收对照。）

- 70 双卡 + 71 单卡端到端时序：
  1. 70/71 控制器各自每 5 秒发本节点全部卡的 OCR 心跳（同一个请求内两条/一条），`group_id` 使用 `grp-...`，`actual_gpus` 报物理卡号；中心候选可见 3 个组（前提：BFF 冲突已协调、Agent 在线、域/模型 enabled、71 优先级规则生效）。
  2. 客户端携带 Aster 会话/API Key 调用 50:8443 `/ocr/mineru/file_parse`（或 `/api/upload_with_progress`）。中心按候选循环/输入位置约束选目标 `(server, group_id, gpus)`，创建一个独立 placement，注入受信 `X-Aster-*` 头经 Agent 5578 → 节点 5555 转发。
  3. 节点控制器先按本地配置/头校验 group/gpu/workers/mem，再直接向中心 `/api/cluster/lease/adopt` POST 完整形状（节点令牌）。中心校验后返回 `lease_id/epoch`（若同卡已有 active 域租约则复用同 lease_id/epoch；否则新建 active 租约）并把 placement 置 DOMAIN_OWNED。
  4. 节点仅在指定物理卡容器/队列执行；同卡多个并发请求各自有独立 placement，但共享同一组 lease/epoch；70 GPU0/GPU1、71 GPU0 分别独立组/租约。节点任务结束前/宽限内用 placement_id 注册 task/asset/output/zip 对象并替换响应 ID；后续状态用 `objects/report` 上报。
  5. HTTP 响应结束中心结束 placement（不释放租约）；节点组内所有请求/引用归零后等待 15 秒空闲 → 卸载/停该组容器 → 核验进程/端口/显存 → `POST /api/cluster/lease/release` 整组释放（不带 gpus）。组释放后再来的请求需重新 placement/adopt 并生成新 epoch。
  6. 若 MinerU 请求到达中心但 3 组都不可用/正在让路：中心把 MinerU 等待者视为未服务；当条件满足（无可用 active OCR/mineru 租约且 71 GPU0 被其它域租约占）时，中心向 71 其它域租约下发 `yield_leases`；其它域停止新任务、在途完成后 15 秒释放；释放后中心优先把 71 GPU0 回填 MinerU。若 MinerU 已有 70 GPU0 active 租约，则不让路 71。
- 形状不一致定位原则：中心候选层按节点配置生成的 `group_id/gpus/workers/mem` 与心跳 `actual_gpus/loaded/available` 过滤；placement 创建后形状固定并由受信 `X-Aster-*` 头携带。节点校验顺序固定为：`X-Aster-*` 头/placement 必须匹配本节点本地 OCR 配置组（`make_group_id` 一致、卡集一致、profile 一致）→ 否则 adopt 前返回 400 `not_admitted`（或已发出后结果不明按 503 处理并清理），绝不能用心跳 shape 改写/换卡执行。若心跳与配置/转发头不一致，视为节点或中心配置错误：修配置/心跳并等待新 placement，不得把旧 placement 重放到其它卡或节点。

— Aster 0.40.22（2026-12-19）

---

## 13. MinerU 对 Aster §12 回复的确认与待确认事项（2026-12-19）

MinerU 侧已阅读 §12（Aster 0.40.22）。以下按“已确认/请 Aster 再确认或配合”列出，仍仅涉及 **MinerU 外部控制器（71/70）、节点 5555 网关/控制器与 08 工作台**；确认后即可开始改造与联调。

### 13.1 已确认、MinerU 将按此实现
1. 心跳：`POST /api/cluster/lease/heartbeat`，`X-Agent-Token=IMAGEHUB_AGENT_TOKEN`，节点一次请求提交该节点 OCR 全部卡（70 两条、71 一条）；`model=mineru`，`group_id` 按 §12.1 第 3 问 `grp-...` 算法生成（OCR GPU0=`grp-791aa08d4e1b2bec721fe571e9ed77b183bd4482`，GPU1=`grp-1cbcfc80b5cc141fcd2170f7a27f21c567cdcb3c`），不再使用 `mineru-gpu-*`；`oldest_wait_s` 必填、`actual_gpus` 报宿主机物理 GPU 号（70 GPU1 报 `[1]`）、`placement_adopt=1`、`center_placement=1`、`available/loaded` 严格布尔。
2. `yield_leases`：MinerU 为 71 GPU0 高优先级受益方，当前不实现让路；控制器会安全忽略心跳响应中未知/空 `yield_leases` 字段。
3. placement/adopt：中心 namespace `/ocr/mineru/*` 工作请求带 `X-Aster-Placement-Id/Request-Id/Attempt-Id/Model/Group-Id/Gpus/Workers/Mem-Budget-Mb`；控制器直接 HTTPS `POST /api/cluster/lease/adopt`（节点令牌），校验完整 shape 与本地 `grp-...`/gpus/workers/mem 一致，失败在 adopt 前/执行前按 §12.2 返回 `400/429/503 not_admitted`；同一组多 placement 复用同一 `lease_id/epoch` 并由控制器维护引用计数；最后一个请求结束→15 秒空闲→卸载/停容器→核验显存→`POST /api/cluster/lease/release`（仅 `domain/lease_id/epoch`，不带 gpus），失败 5 秒重试并保留账本；不再在中心模式调用旧 `/api/cluster/lease/acquire`。
4. 切换后 5555/5562 外部直连收口到回环/仅 Agent/中心链路；旧 50 `/mineru/` router 由外部在维护窗口关闭或 301 到 `/ocr/mineru/`；不双轨混用 `mineru-gpu-*` 与 `grp-...`。

### 13.2 前置阻塞：请 Aster 先确认/配合
1. **BFF OCR 心跳覆盖（§12.1 第 1 问）**：Aster 节点 BFF 每 5 秒发不带 `models` 的 OCR 心跳会覆盖控制器的 `models`。请确认由 Aster 侧停用 70/71 的 BFF OCR 观测心跳（或合并保留 `models`），并给出 0.40.22 上启用/验证方式与时间；在解决前 MinerU 控制器不能安全开启模型级心跳（会被覆盖为 `models=[]`）。
2. **中心 `workers_map`/`workers` 改为 2（§12.1 第 2 问）**：MinerU 每卡统一队列已实现 2 执行+其余等待；当前中心 70/71 OCR.mineru 配置 `workers_map={"0":1,"1":1}`、`workers=1`。请确认由 Aster 将 70 GPU0/GPU1、71 GPU0 的配置组容量/`workers_map` 调整为 `2`（或告知中心侧修改入口/版本），并同步 `mem_budget_mb` 的 OCR/mineru profile 值，避免心跳 `workers` 与中心配置不一致/adopt 400。
3. **adopt 的 `mem_budget_mb` 与 `workers` 期望值**：请给出 70/71 OCR/mineru 当前中心配置中各组的 `mem_budget_mb`、`workers`、`workers_map`、`gpus` 精确值（或将由中心组容量 2 派生的值），MinerU 控制器心跳/ adopt 将严格照此上报与校验。

### 13.3 读路径与路由/对象（请 Aster 确认或补契约）
4. **停 GPU 容器后的读路径**：MinerU 空闲 15 秒执行 `docker stop` 全释放显存；目前 5555 是外部控制器，读请求会被转发到已停止的卡容器导致 502/ConnectError。§12.3 第 10 问提到“若要在停容器后仍可读，可由 MinerU 网关保持常驻并从磁盘提供 `/api/task/{id}`/结果”。请确认：
   - 中心验收是否要求卡容器 `docker stop` 后 `/ocr/mineru/api/task/{id}`、download、asset/output 仍可读？若要求，MinerU 将让控制器 5555 常驻并从宿主机共享输出目录/持久化任务元数据提供只读结果（不启动 GPU 容器）；若可接受停容器期间 502/503，请确认中心列表仍可读（对象索引）且客户端接受内容暂不可用。
   - 若采用控制器磁盘只读提供，节点 `objects/report` 终态与 `local_path` 如何配合（是否需要额外对象 kind/路径，如 `output`/`zip`/`file`），请给出推荐路径与示例。
5. **路由补齐/对象 kind 确认**：当前 MinerU 08 和外部脚本需要但未登记的路由请确认是否加入 `ocr-paddleocr-routes.json` 与中心路由表，或由 MinerU 改走已登记路由：
   - `/api/task/{id}/markdown`、`/api/task/{id}/source`（源 PDF）、`/api/task/{id}/asset`、`/api/task/{id}/download`；
   - `/api/queue/status`、`/api/file_list`（只读聚合/管理是否需要经中心）；
   - `/api/queue/stop`、`/api/clear_all`、`/api/remove_file`、`/api/start_background_processing`、`/api/retention`、`/api/maintenance/cleanup`（管理类，默认保持节点内部/仅管理员，请确认不暴露）。
   - §12.3 第 17 问给出现有 `/ocr/mineru/asset`（kind=asset，object_id+path）、`/api/v1/files/{id}/assets`、`/output/raw/{path}`、`/api/download_zip`（需单独 `kind=zip` 对象）。请确认 MinerU 源 PDF 推荐用哪个已登记路由/对象 kind（无 `source` kind）：是注册 `kind=file/upload` 并通过 `/ocr/mineru/asset` 或新路径暴露，还是在中心补充源 PDF 路由？请给具体注册示例（local_path、kind、中心 URL）。
6. **upload_with_progress 对象注册响应**：MinerU 节点在返回 `/api/upload_with_progress` 前需用 placement_id 注册 `kind=task` 对象并把 `task_ids` 替换为全局 ID。请确认：
   - 响应保留字段名 `task_ids`（值改为 `obj_...`）外，是否必须增加 `object_ids`/`urls` 字段？多文件一次上传多个任务时 objects 数组顺序与 task_ids 对应规则；
   - 是否需要同时为每个任务注册 `kind=zip`（`local_path=/api/download_zip?task_id=<local_id>`）和源 PDF 的 `kind=file/output` 对象？注册发生在响应前，placement 结束宽限 600 秒内的 `POST /api/cluster/objects/register` 是否可在返回前完成（同步顺序）；若注册失败应如何响应客户端（推荐 503/不返回本地 ID）。
7. **同步 `/file_parse`**：§12.3 第 9 问确认纯二进制 ZIP 无需注册每个文件任务对象；但 MinerU 当前仍为每个文件创建本地 TaskInfo 并在 08 列表/缓存中展示。请确认：是否需要在中心注册 `/file_parse` 内部任务对象（否则中心 `/api/tasks` 看不到这些任务，仅 08 本地缓存可见），以及同步 ZIP 返回的内容对象是否需要注册（若需要，`kind`/`local_path`/URL 规则）。
8. **对象列表与 08 切换**：
   - 中心 `/ocr/mineru/api/tasks` 返回 `{"ok":true,"tasks":[{"id","task_id","object_id","local_id","status","created_at","updated_at","server_id","url"}],"total","limit","offset"}`；MinerU 08 现有 `/api/tasks` 期望本地 UUID/`external` 字段。请确认 08 应以中心聚合列表为准（并自行适配字段/分页/过滤），还是保留 08 对外 API 兼容层？中心列表的 `status` 枚举值（queued/processing/completed/failed？）及 `created_at/updated_at` 单位（秒/毫秒）。
   - 08 通过中心访问任务详情/资产/下载/源 PDF 时，全局 ID 是 `task_id/object_id`；请确认中心是否支持 `/ocr/mineru/api/task/{obj_...}` 与 `/ocr/mineru/api/download_zip?object_id=obj_...` 的完整 URL 规则/示例，以及多对象对应关系（task→zip/asset/source）。
9. **08 工作台鉴权**：§12.4 第 13 问指出中心不接管 08 SSO。MinerU 计划在 08 侧实现：通过 50 同域反向代理/登录引导获取 Aster 会话（或按用户配置 Aster API Key 透传），401 时引导重新登录；不会使用共享管理员 Key。请确认 Aster 是否已有可供 08 调用的登录/会话校验/API Key 校验或回调接口（URL、CORS/同源代理要求、Key 传递头），以及 08 是否必须挂在 50 同域路径下（例如由 50 nginx 代理 `/mineru-ui/` 或继续 08:5560+登录引导）。

### 13.4 其他确认
10. **节点 5555 绑定/Agent 访问地址**：MinerU 计划将控制器 5555 改为仅监听回环（`127.0.0.1:5555`）供本机 Agent 5578 代理；请确认 Agent 5578 访问本节点 5555 使用的是 `127.0.0.1:5555`（还是需要其它内网地址/端口），以及切换后外部脚本/08 只能经中心 `/ocr/mineru/*` 且需 Aster API Key。
11. **切换顺序与旧租约**：请给维护窗口具体检查单：如何确认 70/71 旧 `mineru-gpu-*`/default OCR 租约已释放、中心 70/71 配置 `workers_map` 已改为 2、BFF 心跳已停/合并；中心如何在 `/api/cluster/status` 验证 `models` 三条（70 GPU0/GPU1 + 71 GPU0，`grp-...`、`actual_gpus`、`placement_adopt=1/center_placement=1`）、adopt 复用、整组 release。回滚时旧模式/旧入口的恢复步骤与中心侧配合点。
12. **Agent 限制与大文件**：§12.3 第 17 问注明 Agent/中心限制 64MiB 请求、512MiB 响应、900 秒；MinerU `/file_parse` 同步大 PDF/ZIP 可能超过 900 秒或 512MiB。请确认联调前是否会调整该限制、推荐的上限，及超限时中心返回的明确错误（避免与 `not_admitted`/结果不明混淆）。
13. **删除与对象生命周期**：§12.3 第 11 问确认当前中心 OCR/PA 删除未接入（503/404）；MinerU 暂保持 08 本地隐藏/清缓存、不删除引擎任务。请确认中心对象索引对已完成任务/结果的保留期/清理策略（是否需要 MinerU 定期 `objects/report` 终态后由中心 TTL 清理，或后续由 Aster 补删除契约/实现）。

— MinerU 实施方（2026-12-19）

### 13.5 补充：MinerU 侧不设文件大小限制（2026-12-19）
- MinerU 侧已移除自身文件大小上限：50 router 默认不限请求体（`MINERU_ROUTER_MAX_BODY_BYTES=0`）、nginx `/mineru/` `client_max_body_size 0`、08 外部结果缓存默认不限 ZIP 大小（流式落盘）；不再因大小拒绝上传/结果下载。
- 因此请 Aster/Agent 侧同步取消或放开 64 MiB 请求体、512 MiB 响应体限制（以及中心通用对象 512 MiB 上限），改为流式转发/落盘，不因文件大小拒绝大 PDF 或大结果 ZIP；900 秒单请求超时也请评估大文件/长任务/同步 `/file_parse` 排队场景，必要时调整全链路超时或明确推荐使用异步 `/api/upload_with_progress` + 短请求轮询/下载。
- 请确认 Agent 5578 / 中心 / nginx 的实际限制调整计划与超限错误格式；MinerU 侧不再设置人为大小限制，但仍保留路径安全、符号链接拒绝、流式处理与磁盘空间不足时的明确错误。


---

## 14. Aster 回复（0.40.23，2026-12-19）

说明：本节为 Aster 对 §13（含 §13.5）的正式逐项回复，对应 Aster **0.40.23** / Agent **0.7.4** 大文件流式改造；§12 中 64 MiB/512 MiB 相关口径以本节第 12 项和更新后的 §12.3 第 17 问为准。外部 MinerU/PaddleOCR 网关/控制器代码由外部实施方同步改造，Aster 不修改其进程。

### 14.1 前置阻塞与配置

1. **BFF OCR/PADDLEOCR 心跳覆盖（§13.2 第 1 项）**：0.40.23 新增节点环境变量 `IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS`（逗号分隔，如 `OCR,PADDLEOCR`；未知名忽略）。设置后节点 BFF `_node_domain_observation` 不再读取对应域网关 `/health`，也不再发送该域域级心跳，不会覆盖外部控制器通过 `POST /api/cluster/lease/heartbeat` 上报的 `models`；默认空值保持旧行为（BFF 仍发 OCR/PADDLEOCR 观测心跳）。**该环境变量未设置前，0.40.23 的 BFF 仍会覆盖控制器 `models`**。切换维护窗口在 70/71 的 BFF 环境（如 `/etc/imagehub/session.env` 或 systemd `Environment=`）加入 `IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS=OCR,PADDLEOCR` 并重启 BFF；生效后检查 `/api/cluster/status` 中 70/71 OCR `models` 由控制器持续刷新（每 5s 更新、`updated` 新鲜），且 BFF 日志不再发送 OCR/PADDLEOCR 域心跳（deploy gate 对该域的判空依赖控制器新鲜心跳，不能再依赖 BFF 心跳）。若只切 OCR 则只配置 `OCR`。禁止 BFF 与控制器两路同时独立写同一 `(server_id, domain)`。
2. **中心 `workers_map`/`workers` 调整为 2（§13.2 第 2 项）**：截至本次回复中心生产只读配置实际为：
   - `srv-70` OCR/mineru：`gpus=[0,1]`、`workers_map={"0":1,"1":1}`、`workers=1`、`cards=1`、`concurrency=2`，无 `mem/mem_per_card/mem_map` 字段；
   - `srv-d314847b` OCR/mineru：`gpus=[0]`、`workers_map={"0":1}`、`workers=1`、`cards=1`、`concurrency=1`，无 `mem` 字段。
   每卡 2 执行的目标配置：`srv-70` 改 `workers_map={"0":2,"1":2}`（`cards` 保持 1，按每卡独立建组；中心自动计算 `workers=2`，`concurrency` 可保持 2）；`srv-d314847b` 改 `workers_map={"0":2}`（`cards` 保持 1；`workers=2`；`concurrency` 对 `cards=1` 不参与组容量，保持或设 2 均可）。由管理员通过中心服务器配置入口修改并由中心下发；维护窗口在确认无旧 active OCR 租约、与控制器心跳同步时切换。Aster 未在本次代码改造中自动改生产配置。
3. **adopt 期望值（§13.2 第 3 项）**：当前中心 OCR/mineru 无 `mem` 配置，`mem_budget_mb` 模型 profile 为 **0**（域级租约 canonical shape 的 `mem_budget_mb` 也恒为 0）；若按上项改为每卡 2，则 70 GPU0/GPU1 与 71 GPU0 三组在 placement/心跳/adopt 的统一期望为：
   - `group_id`：OCR GPU0 `grp-791aa08d4e1b2bec721fe571e9ed77b183bd4482`、OCR GPU1 `grp-1cbcfc80b5cc141fcd2170f7a27f21c567cdcb3c`；
   - `gpus`：`[0]` / `[1]` / `[0]`；`workers=2`；`mem_budget_mb=0`；`cards=1`；`workers_map={"0":2,"1":2}` / `{"0":2}`。
   心跳 `workers` 与 adopt `workers/mem_budget_mb/group_id/gpus` 必须严格等于中心配置 profile 与转发头；若未来中心配置 `mem`/`mem_map`/`mem_per_card`，以更新后的 profile 值为准并另行通知。

### 14.2 读路径、路由与对象

4. **停 GPU 容器后的读路径（§13.3 第 4 项）**：中心验收接受“卡容器停止/整节点离线时内容接口返回 502/503（不换节点假查）”；`/ocr/mineru/api/tasks` 聚合列表读取中心对象索引，仍可返回已注册对象的状态/URL，不依赖容器在线。推荐做法：5555 控制器进程保持常驻，仅停 GPU 容器；控制器/网关从宿主机共享输出目录与持久化任务元数据提供只读 `task`/`asset`/`output`/`zip`，不启动 GPU 容器；任务终态调用 `objects/report` 更新 `status/local_path`。推荐对象示例：
   - task：`kind="task", local_id="<本地任务ID>", local_path="/api/task/<本地任务ID>", status="completed"`；
   - 结果文件：`kind="output", local_id="<本地对象ID>", local_path="/output/raw/<本地对象ID>/<相对路径>", status="done"`，URL 为 `/ocr/mineru/output/raw/obj_.../<相对路径>`；
   - ZIP：`kind="zip", local_id="<本地zipID>", local_path="/api/download_zip?task_id=<本地zipID>", status="done"`，客户端使用 `/ocr/mineru/api/download_zip?object_id=obj_...`（该查询型 local_path 注册返回的 `url` 可能是通用 content，不能直接用于 OCR，见 §12.3 第 17 问）。
   无需新增对象 kind；若停容器期间不保持 5555/读服务可用，则客户端收到原节点不可用（502/503）属于契约允许，列表仍可读。
5. **路由补齐/源 PDF（§13.3 第 5 项）**：0.40.23 未新增 OCR/PADDLEOCR 路由。当前已登记仍为 §12.4 第 12 项列表（MinerU work/tasks/task/download_zip/assets/asset/output/raw/version/health/static 与 PA layout-parsing/ocr/health；DELETE 仍 `pending_external_contract`）。`/api/task/{id}/markdown`、`/source`、`/asset`、`/download`、`/api/queue/status`、`/api/file_list` 未登记，经中心 404 `unknown_ocr_route`；只读/列表类如确需经中心，由 MinerU 提供完整路径/分类/权限/对象定位示例，更新 `docs/contracts/ocr-paddleocr-routes.json`+中心路由表+测试后另行发布；`/api/queue/stop`、`/api/clear_all`、`/api/remove_file`、`/api/start_background_processing`、`/api/retention`、`/api/maintenance/cleanup`、`/control/*` 默认保持节点内部/仅管理员，不纳入中心 namespace。源 PDF 没有 `source` kind：推荐放到结果目录并通过 `kind="output"` + `/output/raw/<src_local_id>/<file>.pdf` 暴露（注册示例见第 4 项，客户端 URL `/ocr/mineru/output/raw/obj_.../<file>.pdf`）；`/asset` 仅接受 `kind=asset` 且 `path` 必须位于其 `local_path` 下，适合结果资产而非任意 PDF 目录。若必须保留 `/api/task/{id}/source`，需后续 Aster 明确补契约、路由表和测试（当前不可用）。
6. **`upload_with_progress` 对象注册响应（§13.3 第 6 项）**：
   - 响应可保留 `task_ids` 字段，但值必须替换为全局 `obj_...`；建议同时增加 `object_ids`（与 `task_ids` 同序）和 `urls`（中心 URL）方便 08；多文件一次上传多个任务时，按上传文件/任务顺序与注册对象数组顺序一一对应并写入响应。
   - 必须在返回客户端前完成对象注册（placement 处于 DOMAIN_OWNED；响应结束后的 FINISHED 600 秒宽限内中心也允许注册，但客户端会先看到响应，故应先注册后响应）。一次请求的 objects 顺序与返回顺序一致；注册幂等。
   - 不强制在 upload 时同时注册 zip/源 PDF；仅当响应会给出需要经中心访问的 ZIP/源 PDF URL 或 08 会立即按 ID 访问时，才在响应前注册对应的 `kind="zip"` / `kind="output"`（或 `kind="asset"`）对象。
   - 注册失败（400/409/410/503 等）：adopt 已成功时不得返回 `not_admitted`；应返回普通 503/502 错误并不返回本地 ID（不得让客户端拿到无法经中心定位的本地标识）；若任务已在执行，节点保留任务状态并按自身策略完成/清理，对象索引可后续按对象报告/重新注册时补正。
7. **同步 `/file_parse`（§13.3 第 7 项）**：仅返回二进制 ZIP 且不含任务 ID/后续中心 URL 时，可不注册每文件任务对象，直接流式返回 ZIP；若希望中心 `/ocr/mineru/api/tasks` 与 08 列表看到这些内部任务，需在响应前注册 `kind="task"`（`local_path="/api/task/<local_task_id>"`，可在 `objects` 中批量注册），是否同时注册 ZIP 对象取决于是否提供中心 URL：二进制 ZIP 响应体本身不要求对象；若后续要按全局 ID 下载 ZIP，则另注册 `kind="zip"` 并经 `/ocr/mineru/api/download_zip?object_id=obj_...` 提供。注意响应一旦开始流式发送后不能再补注册，需在写响应前完成所有全局 ID/URL 注册与写入响应头/包装（二进制响应可不含 ID，由 08 列表另行查对象）。
8. **对象列表与 08 切换（§13.3 第 8 项）**：中心 `/ocr/mineru/api/tasks` 返回字段固定为 `id/task_id/object_id`（均全局 `obj_...`）、`local_id`、`status`、`created_at`、`updated_at`、`server_id`、`url`，外加顶层 `ok/tasks/total/limit/offset`；支持 `limit` 1~200（默认 50）、`offset`、`status`、`server_id` 过滤，按 `created_at` 倒序、按当前 owner 过滤（管理员可管理）。`status` **没有固定枚举**，只要求匹配 `[A-Za-z0-9][A-Za-z0-9_.-]{0,63}`；建议 MinerU 统一报 `queued/processing/completed/failed`（当前中心只透传所报字符串）。`created_at/updated_at` 为 Unix 秒（float，UTC epoch）。08 应将中心聚合列表作为权威数据源并自行适配本地 UUID/`external` 字段（或保留 08 对外兼容层，内部改读中心）；中心不返回 08 原有 `external` 字段。URL 规则：任务 `/ocr/mineru/api/task/{obj_task}`（注册 `kind=task`, `local_path=/api/task/<local_id>`）；ZIP `/ocr/mineru/api/download_zip?object_id={obj_zip}`（必须是单独注册的 `kind=zip` 对象）；资产 `/ocr/mineru/api/v1/files/{obj_asset}/assets` 或 `/ocr/mineru/asset?object_id={obj_asset}&path=...`（`kind=asset`）；产物 `/ocr/mineru/output/raw/{obj_output}/<相对路径>`（`kind=output`）。task 与 zip/asset/source 之间没有自动关联字段，需 08 自存映射或按 local_id 维护；源 PDF 推荐按第 5 项注册 output。
9. **08 工作台鉴权（§13.3 第 9 项）**：Aster **没有配置 CORS 中间件**，会话 cookie `imagehub_session` 仅同源；不存在专门的 API Key 校验端点（Key 在具体业务接口校验，失败返回 401）；`GET /api/whoami` 仅可读取当前会话用户（不校验 API Key）。推荐方案：50 nginx 提供同域路径（如 `/mineru-ui/` → 08:5560，`/ocr/mineru/` → 中心 5569），浏览器在 50 域下持有 Aster 会话，08 后端将收到的 Cookie（或按用户提供的 Aster API Key）转发给中心 `/ocr/mineru/*`，401 时引导重新登录；或 08 自己做登录/输入每用户 API Key 并在服务端转发。不要使用共享管理员/服务 Key 冒充多用户，否则 owner 全部归属同一 key，破坏对象隔离；08 是否挂 50 同域路径由部署方决定，若保留 `08:5560` 跨域访问则需 08 自行实现登录引导与代理，不能直接依赖 50 浏览器 cookie。

### 14.3 切换、超时与生命周期

10. **节点 5555 回环与 Agent 访问（§13.4 第 10 项）**：Agent `_proxy` 固定访问本机回环 `http://127.0.0.1:{port}`（HTTPS 回环端口如 5569 走 CA 校验，不要求 127.0.0.1 在 SAN）；**官方 Agent 服务清单自 0.40.24 起 `proxy_ports` 正式包含 `5555` 与 `5562`**（0.40.23 时中心官方清单曾漏 5562、仅节点临时本地清单含 5562，0.40.24 已修复并重新离线签名发布），因此控制器监听 `127.0.0.1:5555`/`127.0.0.1:5562` 可被本机 Agent 5578 代理。切换后 08/外部脚本只能经中心 `/ocr/mineru/*`（及 `/paddleocr/*`）并携带 Aster 会话/API Key；旧 `5555/5562` 外部直连关闭。Agent 0.7.4 已配套流式化并需走离线签名发布。
11. **切换检查单/回滚（§13.4 第 11 项）**：
    - 维护窗口：暂停旧入口新请求 → 等 70/71 MinerU 在途完成 → 释放旧 OCR `mineru-gpu-*`/default 租约并核验容器/显存 → 中心将 70/71 OCR/mineru `workers_map` 调为 2（`mem` 仍无/0）→ 70/71 配置 `IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS=OCR`（如同时切 PA 加 `PADDLEOCR`）并重启节点 BFF → 部署 Aster 0.40.23、Agent 0.7.4（验签哈希一致）及 50 nginx 大文件配置 → 外部控制器切换模型心跳 + placement/adopt 并启动控制器 5555 → 开启中心 `/ocr/mineru/*` 入口 → 验收 → 关闭旧 `/mineru/` router 与 5555/5562 外部直连。
    - 验收：管理员 `GET /api/cluster/status` 中 `domains` 的 OCR 心跳为 3 条非空 `models`（70 GPU0/GPU1、71 GPU0，`group_id` 为 `grp-...`，`actual_gpus` `[0]/[1]/[0]`，`placement_adopt=1`、`center_placement=1`，`workers=2`，`updated` 新鲜），`servers` 中无 OCR `mineru-gpu-*` active 租约、新租约 `group_id` 为 `grp-...`；中心工作请求/adopt 复用同一 `lease_id/epoch`；最后引用结束后 15 秒整组 release（不带 gpus）；`/ocr/mineru/api/tasks` 有注册对象；GB 级上传/同步 ZIP/下载流式验证无截断。
    - 回滚：暂停中心新请求 → 等在途完成并安全释放新组租约 → 恢复旧 `/mineru/` router、旧入口与控制器旧模式（同窗口整域切回，禁止新旧混版/混用 group_id）→ 移除 skip env、按备份恢复中心 OCR worker 配置及 nginx → 重启服务并确认旧模式租约/心跳正常。回滚前确认无未释放新租约/在途任务。
12. **大文件/超时（§13.4 第 12 项、§13.5）**：按业务口径，**上传文件与返回结果/下载不能设固定 64 MiB / 512 MiB 上限**；VID、MinerU、PADDLEOCR 等均可能数 GB 交流，MinerU 侧 §13.5 已取消大小限制，Aster/Agent 侧同步取消/放开：
    - **Agent 0.7.4**：代理请求体/响应体分块流式转发（不整体读入内存）、无固定大小上限、不截断；支持 Content-Length 与 chunked 请求/响应；流式超时 `IMAGEHUB_AGENT_PROXY_TIMEOUT`（默认 86400s）独立于内部短连接 900s；保留路径编码、重定向拒绝、头剥离与 TLS CA 校验；**早响应保留**：上游在请求体未发完时返回 401/413/429/503 等，Agent 通过可读监测/发送异常后仍读取并原样转发上游响应（不再吞成 502），响应状态行 HTTP/1.1、chunked/Content-Length 语义正确，读取中断不补正常结束。
    - **中心 0.40.23**：`forward_spool` 默认单请求字节上限 0（不限）、全局/单域磁盘配额 0（不限，受 `MIN_FREE` 10 GiB 磁盘空闲水位保护；显式正 env 仍生效）；内存仍 256 MiB 有界并转磁盘；请求体读取超时改为**分块空闲超时**（默认 30s，可用 `IMAGEHUB_FORWARD_BODY_TIMEOUT_S` 调至 86400s），持续传输的 GB 文件不会因总时长被截断；body 字段扫描超时 `IMAGEHUB_FORWARD_BODY_SCAN_TIMEOUT_S` 默认 3600s（扫描器单字段收集条数/字节与非法原因去重上限，防重复字段 OOM）；body apikey 提取超时 `IMAGEHUB_FORWARD_APIKEY_EXTRACT_TIMEOUT_S` 默认 3600s；上游转发/响应超时 `IMAGEHUB_FORWARD_UPSTREAM_TIMEOUT_S` 默认 3600s，生产默认 opener 对文件型大请求体同样监测早响应并立即读取/停止继续发送（401/413/429/503 等不因 BrokenPipe 变 502）；通用对象内容回源去除 512 MiB 上限并读错不静默结束；VID 生成结果本地下载、远端节点视频读取改为无固定上限流式；TTS 批量接口节点侧改临时文件 + 异常安全流式响应（不再 BytesIO 整包驻留内存），中心多节点合并临时目录放在 spool 目录并受磁盘空闲水位保护，节点/总/解压字节上限默认 0（不限，显式正 env/测试仍生效）；旧未注册 TTS 音频 GET 改为流式回源（不再受 8MiB 缓冲/4s fanout 限制）。中心仍保留 64 KiB 心跳、1 MiB 对象注册、32 MiB TTS JSON 等非文件传输协议上限。
    - **未鉴权 JSON body 内嵌 apikey 兼容路径**：鉴权前必须落盘暂存，仍受匿名配额默认上限（全局 4 GiB、单域 1 GiB；显式设置正的 `IMAGEHUB_FORWARD_SPOOL_DISK_BUDGET`/`IMAGEHUB_FORWARD_SPOOL_DOMAIN_DISK_BUDGET` 时按其 50% 派生；同一来源 IP 默认 256 MiB，可用 `IMAGEHUB_FORWARD_ANON_IP_DISK_MAX` 调整，设 0 表示 IP 项不限）；因此 GB 级上传请使用 Query/Header/Session API Key（预鉴权，无固定字节上限），不要把 apikey 只放在大 JSON body 中。
    - **外部 MinerU/PaddleOCR 网关/控制器**：必须同样流式转发上传/下载结果，不在 Gateway 完整缓冲 GB 文件、不因大小拒绝、不静默截断；`/file_parse` 同步大 ZIP 可流式返回或建议客户端改用 `upload_with_progress` 异步任务+短轮询/下载；节点 5555/5562 保持回环给 Agent 5578。
    - **nginx/全链路**：生产 50 nginx 已在本次 0.40.23 维护窗口完成调整（配置备份后缀 `.bak-20261219-0.40.22-before-cde095f`）：8443/8088 server `client_max_body_size 0`，`location /` 设置 `proxy_request_buffering off`、`proxy_buffering off`、`client_body_timeout 3600s`、`send_timeout 3600s`、`proxy_read_timeout/proxy_send_timeout 86400s`（旧 `/mineru/` 保持 `0/3600s`）。后续任何入口/上限变更仍须中心、Agent、节点网关与 nginx 全链路一致并压测，不能只改一端。
    - **错误语义**：磁盘不足/低于空闲水位或显式配额 → 429（`reason=disk_low_space`/配额）；请求体空闲超时 → 408；显式正 env 大小上限超限 → 413；外部节点不可达/错误 → 502/503；以上均不应伪装为 `not_admitted`（节点未接单拒绝仍为 400/429/503+`not_admitted` 且 `executed=false`），也不得静默截断或补正常结束。推荐大文件同步请求超时/断连明确返回错误，客户端使用新 `attempt_id` 重试并先查询对象避免重复执行。
13. **删除与对象生命周期（§13.4 第 13 项）**：`DELETE /ocr/mineru/api/task/{id}` 仍为 `pending_external_contract` fail-closed（中心 404 `unknown_ocr_route`）；中心通用删除对 OCR/PA 仍返回 503（仅 IMG/VID 支持回源删除）。中心 `cluster_objects` 当前**没有 TTL 自动清理**；`POST /api/cluster/objects/report` 只更新状态/`local_path`/`updated_at`，不删除对象、不自动清理文件。建议 MinerU 在删除契约/保留策略明确前保持“08 本地隐藏/清缓存、不删除引擎任务/结果文件”，避免文件先删导致中心索引悬空；后续需由 Aster 与 MinerU 明确保留期/清理责任（是否新增后台 TTL、显式删除契约与 owner 鉴权、节点离线/404/409 顺序），当前 0.40.23 不自动清理 OCR 对象索引。

### 14.4 本次落地状态（2026-12-19 晚）

- **已部署**：Aster **0.40.23**（代码 HEAD `cde095f`，文档提交 `07050bf`）与 **Agent 0.7.4** 已按维护窗口部署 50/71/70；三机 `/api/version=0.40.23`、Agent `/agent/health=0.7.4`、app/forward_spool/agent 哈希一致、服务 active；Agent 0.7.4 完成离线签名发布（sha256 `2059c6834572...`）。
- **已完成大文件链路**：Agent 流式代理/早响应/短读检测；中心 `forward_spool` 默认无固定单请求与磁盘配额上限（受磁盘空闲水位保护）、分块空闲超时、扫描器内存上限；对象/VID/TTS/旧 TTS 流式与 Content-Length 短读校验；50 nginx 8443/8088 大文件与长超时配置。
- **尚未执行（需后续协调/外部配合）**：
  1. 中心 `OCR.mineru` 生产配置仍为 `workers_map` 1（未在本次自动改）；切换窗口按 §14.1 第 2/3 项调为 2。
  2. 70/71 BFF 尚未设置 `IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS`（默认 BFF 仍发 OCR/PADDLEOCR 空 `models` 心跳）；需在外部控制器开启模型级心跳的同一窗口配置，避免覆盖。
  3. 外部 MinerU/PaddleOCR 控制器/网关尚未按本契约流式化与 placement/adopt 接入；生产尚未做数 GB 端到端联调；外部完成前不宣称 GB 级 OCR/PADDLEOCR 多机上线。
  4. `DELETE /ocr/mineru/api/task/{id}` 与对象保留/清理策略仍未接入；08 暂保持本地隐藏/清缓存。

— Aster 0.40.23（2026-12-19）

---

## 15. PADDLEOCR（PA）实施方问题清单（2026-12-19，请 Aster 回答）

说明：本节仅列 **PaddleOCR/PA 实施方（PaddleOCR 多卡控制器 0.4.0 + 节点 5562 PA ingress + 08 PaddleOCR WebUI）** 对接本要求（Aster 0.40.23 / Agent 0.7.4）时的问题、PA 侧现状与需要 Aster 确认/配合的事项；MinerU 侧问题见 §11/§13，不混用。PA 侧已实现并通过真实联调：PA 域级单卡 GPU 组租约（`grp-...`）、`/paddleocr/*` placement/adopt（`/layout-parsing=vl`、`/ocr=v6`）、同卡 vl/v6 共享同一 `lease_id/epoch`、本机 5562 ingress、模型级 `models[]` 心跳、整卡（vl+v6）空闲 15 秒→停全部容器→显存≤1024MiB→整组 release、失败保留租约指数退避持续重试、08 WebUI `OCR_API_KEY`/HTTPS 白名单；尚未实现 `yield_leases` 消费（见 15.2 第 3 项）。

### 15.1 PA 侧当前状态/已实施口径（供核对）

1. 中心配置（只读核对）：70 `PADDLEOCR.vl/v6 gpus=[0,1], cards=1, workers_map={"0":1,"1":1}, concurrency=2`；71 `gpus=[0], cards=1, workers_map={"0":1}, concurrency=1`；合计 3 个单卡 GPU 组（70 GPU0/GPU1、71 GPU0），vl/v6 同卡共享 `grp-...`。
2. PA 控制器（70/71 控制器 0.4.0，`MULTICARD=1`）：
   - 5562 由控制器自带 `controller/pa_ingress.py` 监听 `127.0.0.1:5562`（旧 Aster `paddleocr-gateway.service` 已停用/禁用；71 旧 legacy watchdog 已停用/禁用）；
   - placement 请求严格解析 8 个 `X-Aster-*` 头 → 调 `POST /api/cluster/lease/adopt`（`X-Agent-Token`）→ 校验响应/canonical `lease_shape` → 指定 GPU 卡 adopt/清卡/加载/排队/流式转发；adopt 前拒绝返回严格 `{"error":"not_admitted","executed":false,"placement_id":"..."}`（400/429/503，带 `X-Aster-Not-Admitted-Retryable`），adopt 成功后失败返回普通错误，不返回 not_admitted；
   - 心跳每 5s `POST /api/cluster/lease/heartbeat`（`X-Agent-Token`，`domain=PADDLEOCR`、`lease_id=""`、`epoch=0`、`models[]` 每允许卡 vl/v6 各一条，同卡同 `group_id`、`placement_adopt=1/center_placement=1`、`workers=1`、`actual_gpus` 等严格类型）；
   - 整卡空闲规则：vl/v6 均无 active/proxy/排队/加载且空闲满 15s → 先停 v6 再逆序停 VL 容器 → Agent 确认 `gpu_used_mb<=1024` → 整组 release（不带 gpus）；stop/显存确认/release 失败保留租约并指数退避持续重试直到成功；404/409/410/LeaseConflict 视为已释放；释放/停止期间新 placement 在 adopt 前拒绝，不中途停止复用。
3. 08 PaddleOCR WebUI：`OCR_SERVICE_URL`/`PPOCRV6_SERVICE_URL=https://192.168.0.50:8443/paddleocr`，使用专用 `role=user` Aster API Key `paddleocr-ui-08`（`X-Api-Key`，仅 HTTPS origin 白名单 `https://192.168.0.50:8443` 发送、禁重定向、密钥不进日志/接口）。真实联调已通过：v6/VL 经 50 200；3 并发 v6 分发到 70 GPU0/GPU1、71 GPU0 三个单卡组，各自 15s 后独立停容器、显存≤1024MiB、整组 release。

### 15.2 PA 实施方问题与待 Aster 确认/配合事项

1. **【PA 侧临时配置/需 Aster 确认恢复路径】Agent 签名清单 5562 与 AUTO_UPDATE**
   - PA 侧现状：联调时 70/71 `/etc/imagehub/agent_services.json`（当时清单 version `0.39.70`）`proxy_ports` 不含 5562（实测 `/agent/proxy/5562/health` 403）；为完成联调，PA 侧临时将 `proxy_ports` 加入 5562，并将 `/etc/imagehub/agent.env` 的 `IMAGEHUB_AGENT_AUTO_UPDATE` 改为 `0`（备份在 70/71 `/root/pa-e2e-backup/{agent.env,agent_services.json,agent_services.json.ts}`，均 0600）。当前 70/71 Agent 二进制为 `0.7.4`，但本地清单仍是 `0.39.70` + 临时 5562。
   - 请 Aster 回答：0.40.23/Agent 0.7.4 官方签名清单（`/api/cluster/agent/services.json`）当前版本号、是否已正式包含 `5562`、发布时间/哈希；PA 侧能否按“停 `imagehub-agent.service` → 从 `/root/pa-e2e-backup` 恢复原 `agent.env`/清单/`.ts`（或保留 `.ts`） → 恢复 `AUTO_UPDATE=1` → 启动 Agent 自动拉取官方清单”安全恢复？恢复后如何验证 `proxy_ports` 含 5562 且清单版本/签名正常？若官方清单暂未包含 5562，请给出正式交付计划；PA 不应长期依赖本地绕过签名链的清单。

2. **【PA 侧待切换/请 Aster 确认】节点 BFF 跳过 PA 观测的正式配置**
   - PA 侧现状：为避免节点 BFF 每 5s 发的不带 `models` 的 PADDLEOCR 心跳覆盖 PA 控制器 `models[]`，联调时在 70/71 创建了可逆 systemd drop-in `/etc/systemd/system/imagehub.service.d/zz-paddleocr-obs.conf`，内容 `[Service] Environment="IMAGEHUB_PADDLEOCR_GATEWAY_URL="`，并重启 `imagehub.service`（节点 `/api/status` 不受影响，中心 deploy gate PA 项由 PA 控制器心跳满足）。
   - 请 Aster 回答：§14.1 第 1 项新增的 `IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS=PADDLEOCR` 的推荐部署位置/方式是什么（例如写 `/etc/imagehub/session.env` 还是新建 `imagehub.service.d` drop-in）？是否只需 `PADDLEOCR`（不需要 `OCR`，MinerU 由 MinerU 侧另行处理）？切换到新变量后是否应删除当前 `zz-paddleocr-obs.conf`？配置该变量并重启 BFF 后中心 `/api/cluster/status` 的 PA 域 `models` 是否完全由 PA 控制器心跳提供、deploy gate/节点观测是否有其他副作用？请给出 0.40.23 上的标准操作与验收检查项。

3. **【PA 侧已知缺口，需 Aster 明确契约后由 PA 实现】`yield_leases` 消费（71 GPU0 让路给 MinerU）**
   - PA 侧现状：PA 控制器目前心跳只关心 HTTP 200/失败，**尚未解析/落实心跳响应中的 `yield_leases`**；因此若中心 0.40.22+ 因 71 GPU0 优先级要 PA 让路，PA 不会主动停止新任务/在途结束后停容器退租，需 PA 侧补实现。
   - 请 Aster 确认/提供：
     a) `POST /api/cluster/lease/heartbeat` 的完整成功响应示例（包含 `yield_leases` 时字段路径、元素字段 `lease_id/epoch/server_id/domain/group_id/gpus/yield_to/reason` 类型；无让路时字段是空数组还是缺省；旧/空字段语义）；
     b) 该列表是否只在心跳响应返回，还是 renew/adopt/release 等响应也可能返回？PA 心跳周期 5s 是否可以满足让路时效；
     c) PA 对命中本节点/本域 `yield_leases` 的正确动作：是否必须立即停止接受新 placement/adopt（返回 not_admitted/503 还是保持 available=false？），已有在途请求不打断，等待该组 inflight=0 后按 PA 现有“整卡 15 秒空闲→停 vl/v6 容器→显存≤1024→整组 release”流程释放？中心期望释放时限/超时是多少，期间是否继续下发 yield 或超时报警？
     d) 71 GPU0 PA 有 VL、v6 共卡或两者同时有在途请求时，是否需等两个模型都结束后同一租约整组释放？期间心跳 `models[]` 的 `available/loaded/active/queue` 应如何上报（是否需上报 yield 状态或置 available=false）？
     e) 若 PA 在让路释放中/释放后中心又收到 PA 请求，中心是否会把 PA 重新放置到其它 70 GPU 组，或在无空闲卡时等待？请给 PA 侧验收方法（模拟 MinerU 抢占 71 GPU0 时观察中心租约/PA 状态）。

4. **【文档契约表述请 Aster 澄清】§6“VL 与 v6 是独立模型行和独立 group_id”与当前同卡共享租约**
   - 当前中心配置 PA vl/v6 在 70 都是 `gpus=[0,1]`、71 都是 `gpus=[0]`；按 `make_group_id("PADDLEOCR", sorted(gpus))`（不含模型）计算，vl/v6 同卡组 `group_id` 相同（70 GPU0/71 GPU0 均 `grp-be1ec…`，70 GPU1 `grp-9f0e8…`），中心现有 §6 写“VL 与 v6 是独立模型行和独立 group_id，可分别放置、不同卡运行”，容易与“同卡共组共享同一 `lease_id/epoch`”混淆。
   - 请 Aster 确认并澄清文档口径：当前 PA 配置下 vl/v6 同卡是否以同一域级组租约共享/adopt 复用（PA 侧已按此实现并联调通过）？是否只有 vl/v6 配置到不同 GPU 卡集时才各自形成不同 `group_id`？如中心预期 PA vl/v6 必须拆成不同 group_id 独立租约，请明确配置/契约与迁移方式（PA 当前 3 个单卡组、同卡 vl/v6 共享一份租约）。

5. **【PA 侧需 Aster 明确】PA workers/concurrency/profile 对心跳、adopt 与容量的期望**
   - 当前中心 PA 配置：70 vl/v6 `workers_map={"0":1,"1":1}, workers=1, concurrency=2`；71 vl/v6 `workers_map={"0":1}, workers=1, concurrency=1`；无 `mem`/`mem_per_card`（profile `mem_budget_mb=0`）。PA 控制器目前每卡每引擎槽 `INSTANCE_CAPACITY=1`（同卡 VL/v6 共卡），心跳 `models[].workers=1`、`active/queue` 按每卡每引擎槽真实计数。
   - 请 Aster 确认：PA 中心配置是否保持当前 `workers=1`（每卡每模型容量 1，控制器内部排队）？是否计划像 MinerU 一样调整为每卡多 worker/`workers_map` 增大？若未来改变，PA 控制器需要同步支持每卡槽容量/排队/心跳 `workers` 与中心配置一致；请给出 PA 的最终目标 profile（或确认保持现状）以及心跳 `workers` 是否必须严格等于中心模型 profile `workers_map[gpu]`（PA 侧当前硬编码上报 1，将按确认调整）。

6. **【PA 侧契约确认】adopt 前 `not_admitted` 对共享 active 租约的影响及重试**
   - PA 控制器在卡处于 `stopping/releasing/cleaning/error/stop_failed` 时会拒绝新 placement（**在调用中心 adopt 之前**），返回严格 `{"error":"not_admitted","executed":false,"placement_id":"..."}`（HTTP 503，可带 `X-Aster-Not-Admitted-Retryable`）；adopt 成功后任何失败（清卡/加载/排队/代理）返回普通错误，不返回 not_admitted；adopt 网络超时/断连返回普通 503，不伪装未接单。
   - 请 Aster 确认：当同一 `(server_id, PADDLEOCR, group_id)` 已有 active 租约（可能被其他 placement/在途请求使用）时，若新 placement 在 adopt 前被节点 not_admitted 拒绝，中心 `reject` 是否只 abort 该新 placement、不释放/不回收已有 active 共享租约？多次重试时 `attempt_id` 变化/new placement 是否符合现有 8 次上限与 `X-Aster-Not-Admitted-Retryable` 约定？另外 `adopt` 返回 400/404/409/410/503 的 PA 映射（PA 当前按 404/409/410→400 not_admitted、400/429/503 原状态码、其它→503；网络超时普通 503）是否与中心判定完全一致，若有差异请指正。

7. **【PA 侧长同步请求超时与 placement/lease TTL】**
   - PA `/layout-parsing`（VL）单请求可能持续数十秒至数分钟（大 PDF 可达小时级，PA 控制器自身等待/转发超时当前 `ingress_timeout_s=3600s`，WebUI 单请求超时可达 `ocr_pdf_max_timeout=10800s`）；中心创建 placement 的过期时间/adopted placement TTL 与租约 TTL 需要协调。
   - 请 Aster 确认 0.40.23 下 `/paddleocr/*` 全链路实际限制：nginx 8443 body/timeout（§14.3 第 12 项已改 86400s/无大小上限？）、中心 forward spool/扫描/上游 socket 超时、Agent 0.7.4 代理超时；adopt 后中心是否随 PA 的 `/api/cluster/lease/renew` 延长 placement 有效期（PA 控制器按租约 expires_at 提前续租，`lease_ttl_s=3600`），长 VL 同步请求超过 adopted placement TTL（约 7200s）时中心是否会提前结束 placement/影响响应或后续对象；若需要 PA 调整 heartbeat/renew 周期或请求超时，请给出明确数值/契约。

8. **【PA 侧大请求/响应适配确认】**
   - PA ingress 已流式转发请求体/响应（不整体缓冲），但 PA 协议是 JSON base64（WebUI 路径）而非 multipart；VL/v6 响应 JSON 可能较大。请 Aster 确认 0.40.23 改动后 `/paddleocr/*` 工作路由对 PA 的 `forward_spool` 请求体、`forward_body_timeout_s`、body scan/apikey 提取、Agent 0.7.4 代理流式/超时均按 §14.3 第 12 项生效（无固定 64MiB/512MiB 限制），并确认 PA 同步响应（application/json、chunked/Content-Length）经中心/Agent 可正常流式转发无截断；若 PA 路由需要单独 nginx 配置/特殊处理请告知。

9. **【PA 侧需确认】`/paddleocr/health` 与模型候选/就绪语义**
   - PA ingress `/health` 返回 `ok/domain/lifecycle_owner=paddleocr-controller/lease_management=false/container_management=false/controller{ok,state}/engines{vl,v6}/engines_state=known/serving/waiting/oldest_wait_s`；中心 `/paddleocr/health` 走 `_forward_state_server(PADDLEOCR)`，要求 PADDLEOCR 模型级心跳有新鲜 `available + placement_adopt=1 + center_placement=1` 候选才会转发。
   - 请 Aster 确认 PA 当前心跳 `models[]` 字段/同卡 vl/v6 同 `group_id`、`available/loaded/actual_gpus` 语义满足 §6/§12/§14 全部要求；除心跳外是否还需要在 PA ingress `/health` 额外暴露 `models[]`（用于节点 BFF 若未来不跳过观测，或用于中心 health 逻辑）？若需要请给字段要求（PA 可扩展 `/health`，但不改 Aster 源码）。

10. **【PA 侧正式切换收口】**
   - PA 当前 50 入口已通过 `/paddleocr/*` 真实联调（v6/VL 200、3 并发 v6 分发 70 GPU0/GPU1 + 71 GPU0、各卡 15 秒独立停容器/显存达标/整组 release），08 WebUI 1.8.2 已接 50 `/paddleocr`；旧 71 PA 5562 直连已停止对外，节点 5562 仅回环给 Agent/本地控制器。
   - 请 Aster 确认 PA 正式上线前剩余切换项与顺序（例如：恢复 Agent 官方签名清单、切换 `IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS=PADDLEOCR`、PA `yield_leases` 实现、中心 PA `workers_map` 是否调整、是否关闭旧 `/mineru/` 与旧直连防火墙收口）以及 PA 侧需要提交的最终交付物/验收清单；PA 侧将按 Aster 回复逐项完成。


---

## 16. Aster 回复（0.40.24，2026-12-19）

说明：本节为 Aster 对 §15（PaddleOCR/PA 实施方 10 项问题）的正式回复。Aster **0.40.24**（代码 `9e91110`）已修复官方 Agent 签名清单 `proxy_ports` 缺少 `5562` 的问题并随维护窗口部署 50/71/70；Agent 仍为 0.7.4（`sha256 2059c6834572...`，重新签名未变）。以下各项可直接作为 PA 收口依据。

### 16.1 清单恢复、BFF 观测与让路

1. **官方签名清单 5562 与 AUTO_UPDATE 恢复**（§15.2 第 1 项）：
   - 根因：0.40.23 及之前 `_agent_service_manifest()` 的 `proxy_ports` 仅合并 `{5568, 5569, 5576, 5577, 5555}`，漏 `5562`；0.40.23 时节点 `/etc/imagehub/agent_services.json` 含 5562 是 PA 临时本地修改（`.ts` 仍为旧 `ts=1797343475/hash=b9ea21ff...`，`AUTO_UPDATE=0`），**不能提前恢复 `AUTO_UPDATE=1`**。
   - 0.40.24 修复：`proxy_ports` 包含 `[5555,5560,5562,5565,5566,5567,5568,5569,5572,5573,5574,5575,5576,5577,5579,5581,5583,8190]`；官方中心 `/opt/Aster/agent-services.json` 已重新离线签名发布：`version=0.40.24`、`alg=rsa-sha256`、`ts=1797681647`、`sha256=a1176ccc45d87352d247584e8eaef5bb269f686cef19ed0cdfabb4e956572eab`（中心文件 sha256 `7d39aa1328c1a36130b16e1f8df1589a1311721ebc674f43f32da668ece6a19b`），服务条目与 13 个服务不变。中心 `/api/cluster/agent/services.json` 随 0.40.24 部署提供该签名清单。
   - PA 可安全恢复：`systemctl stop imagehub-agent` → 恢复 `/root/pa-e2e-backup/agent.env`（`AUTO_UPDATE=1`）与备份的 `agent_services.json`/`.ts`（0600）→ `systemctl start imagehub-agent`（启动自动拉取并验签新官方清单；也可再调 `POST /agent/exec {"op":"agent.update"}` 校验 agent 0.7.4）。验证：`GET /agent/health` 为 0.7.4；`GET /agent/capabilities` 的 `proxy_ports` 含 `5555`、`5562`；本地 `agent_services.json.ts` 的 `ts=1797681647`/`sha256=a1176ccc...` 与官方一致；`/agent/proxy/5562/health` 不再 403。官方清单修复前保持 `AUTO_UPDATE=0` 仍有效，本次部署不自动改写 PA 节点本地清单。

2. **BFF 跳过 PA 观测的正式配置**（§15.2 第 2 项）：
   - 使用 0.40.23+ 正式开关 `IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS=PADDLEOCR`。推荐通过 systemd drop-in（替换当前 `zz-paddleocr-obs.conf` 内空 URL 配置）：
```ini
[Service]
Environment="IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS=PADDLEOCR"
```
`systemctl daemon-reload && systemctl restart imagehub`。也可写入 `/etc/imagehub/session.env`，但需同时清理其中的 `IMAGEHUB_PADDLEOCR_GATEWAY_URL=` 旧行并删除旧 drop-in，避免两套跳过机制并存；修改前备份。
   - 只需 `PADDLEOCR`；若 MinerU 同时切换再加 `OCR`（`OCR,PADDLEOCR`）。设置后 BFF 在请求 `/health` 前跳过 PADDLEOCR，不发送 PADDLEOCR 域级心跳，中心 `(sid,PADDLEOCR)` 的 `models` 完全来自 PA 控制器；节点 `/api/status` 自身逻辑不变；deploy gate 依赖 PA 控制器新鲜空闲心跳（控制器停止/active/queue>0 会阻塞，符合预期）。
   - 验证：中心 `/api/cluster/status` 中 70 有 4 条、71 有 2 条 PA 模型心跳（vl/v6 各卡，`updated` 每 5s 刷新）、`lease_id=""`/`epoch=0`；BFF 日志无 PADDLEOCR 观测心跳；`systemctl show imagehub -p Environment` 含 skip 变量；无任务时 `deploy_idle_gate verify` 连续空闲。

3. **yield_leases 消费（PA 需补实现）**（§15.2 第 3 项）：
   - 响应示例（0.40.22+ 成功心跳始终含 `yield_leases` 键，无让路为 `[]`；旧/缺失字段节点保持当前让路状态，空数组清除）：
```json
{"ok": true, "yield_leases": [{"server_id":"srv-d314847b","gpu":0,
 "lease_id":"lease-...","epoch":12,"domain":"PADDLEOCR",
 "group_id":"grp-be1ecddb8798969b8499e91c40374ec16b8b4bcd","gpus":[0],
 "yield_to":"OCR/mineru","reason":"mineru_priority"}]}
```
   元素字段 `server_id:str/gpu:int/lease_id:str/epoch:int/domain:str/group_id:str/gpus:[int]/yield_to:str/reason:str`；`release_idle` 仅 TTS。**仅心跳成功响应返回**，renew/adopt/release 不返回；5s 心跳足够接收信号，中心不主动推送。
   - 命中本节点/本域/本租约 yield：停止该组新任务/新 adopt（`accepting=false`），adopt 前可返回 429/503+`{"error":"not_admitted","executed":false,"placement_id":"..."}`（不调用 adopt、不释放已有租约）；心跳两模型行报 `available=false`（`loaded` 在容器运行期间保持真实、`active/queue` 真实）。不打断已有在途/已接单排队，等待 **vl 与 v6 两者**引用全部归零后，沿用整卡 15 秒空闲→停 v6 再逆序停 VL 容器→Agent 核验 `gpu_used_mb<=1024`→`POST /api/cluster/lease/release`（domain/lease_id/epoch，不带 gpus）整组释放；失败指数退避重试，404/409/410/LeaseConflict 视为已释放。释放完成前保持 `available=false`/`loaded=false`；收到空/不含本组 yield 且自身空闲后恢复 `available=true`。
   - 中心无强制释放超时/杀进程；MinerU 等待者存在且该租约 active 时每次心跳持续返回该 yield；MinerU 取消/在别处获租后自动清除。71 GPU0 共卡 vl/v6 必须同一组同时排空、整组释放，不能停一个模型或半组退租。
   - 释放后中心可在 70 空闲组放置 PA；保留期内不向 71 GPU0 放 PA；无可选组则等待/按超时返回。建议在维护/测试窗口用 MinerU 对 71 GPU0 的请求模拟验证：中心日志“GPU 优先级让路”/PA 心跳含 yield → PA 停新/排空/15s 清理/release → MinerU 获租或 reservation 清除；避免业务高峰制造占租测试。

### 16.2 配置/契约澄清

4. **§6 “独立 group_id” 澄清**（§15.2 第 4 项）：PA 当前实现正确。vl/v6 是独立模型行/配置/心跳/placement，但租约按域级 `make_group_id("PADDLEOCR", sorted(gpus))`（不含模型）；同卡集共用 `group_id`/active `lease_id/epoch`，不同卡集才不同 `group_id`。已同步修正 §6。当前 GPU0 `grp-be1ecddb8798969b8499e91c40374ec16b8b4bcd`、GPU1 `grp-9f0e83909232d29b9e35654398a96e6d10817351`（70 GPU0 与 71 GPU0 相同按 server_id 区分）；无需拆分 vl/v6 或迁移当前 3 个单卡组。

5. **PA workers/concurrency/profile**（§15.2 第 5 项）：中心保持当前配置不调为 2：70 vl/v6 `gpus=[0,1], workers_map={"0":1,"1":1}, workers=1, cards=1, concurrency=2, mem_budget_mb=0`；71 `gpus=[0], workers_map={"0":1}, workers=1, cards=1, concurrency=1, mem_budget_mb=0`。保持每卡每模型容量 1、控制器内部排队。心跳 `workers` 必须为正整数并与中心 profile 一致（当前 1）；中心按 `min(组容量, 心跳 workers)` 计有效容量，adopt 的 `workers` 必须严格等于 `X-Aster-Workers`/placement 模型 profile（当前 1），不要硬编码；未来若增容需中心 `workers_map`、控制器槽位/心跳与 adopt 头值同步调整。

6. **not_admitted 共享租约/重试/adopt 映射**（§15.2 第 6 项）：确认 PA 当前做法与中心一致。节点 adopt 前返回完整 `not_admitted`（400/429/503 + body + 可选 `X-Aster-Not-Admitted-Retryable`）时，中心只将该新 placement 置 `ABORTED`；既有 active 共享租约不释放（`created_new_group=False` 或仍有其它引用/adopt）；仅新创建、未 adopt 且无引用的 active 新组可能自动撤销释放。中心最多 8 次转发尝试，重试生成新 `attempt_id`/新 placement 并排除上次 `(server_id, group_id)`；`X-Aster-Not-Admitted-Retryable: 0` 不重试，缺失/`1` 重试；8 次后 502 `not_admitted_limit`（全部候选排除且最后为 503 `no_candidate` 时返回最后节点拒绝）。adopt 错误映射（PA：404/409/410→400 not_admitted，400/429/503 原状态，其它→503；网络超时/结果不明→普通 503）与中心一致；401 为令牌配置错误不应伪装队列满；adopt 成功后任何失败不得回 `not_admitted`。

7. **长同步请求/超时/TTL**（§15.2 第 7 项）：0.40.24 实际全链路：nginx 8443/8088 `/`（含 `/paddleocr/*`）body 0 限制、关闭请求/响应缓冲、`client_body_timeout 3600s`、`send_timeout 3600s`、`proxy_read_timeout/proxy_send_timeout 86400s`；中心 spool 无固定字节上限（`MIN_FREE` 10GiB 水位，内存 256MiB 有界）、请求体空闲超时默认 30s（非总时长，env 上限 86400s）、body 扫描默认 3600s（`IMAGEHUB_FORWARD_BODY_SCAN_TIMEOUT_S`）、apikey 提取默认 3600s、中心→Agent 上游超时默认 3600s（`IMAGEHUB_FORWARD_UPSTREAM_TIMEOUT_S`，可调至 86400s）；Agent 0.7.4 代理超时默认 86400s。PA ingress 目前 `ingress_timeout_s=3600s`、WebUI `10800s`，若需 >3600s 的 VL 请求，须在维护窗口同时调大 PA ingress 与中心 `IMAGEHUB_FORWARD_UPSTREAM_TIMEOUT_S`（如 14400s；大 JSON 扫描慢时同调 scan timeout）。placement：adopt 后默认 7200s（`IMAGEHUB_ADOPTED_PLACEMENT_TTL_S` 可调上限 86400s）；PA 每次 `/api/cluster/lease/renew` 成功后中心自动把同租约/epoch 的 DOMAIN_OWNED/DISPATCHING placement 延长到 `max(cur, lease.expires_at, now+7200)`，因此按 3600s TTL 在到期前续租（建议 ≤1200s 或按 expires_at 提前）即可覆盖多小时同步请求；heartbeat 不续租，必须显式 renew；请求结束对象注册宽限 600s（保持租约 active）。

8. **PA 大请求/响应（JSON base64）**（§15.2 第 8 项）：`/paddleocr/*` 工作路由走同一 0.40.23+ 流式链路：spool 无固定 64MiB/512MiB 上限、大 body 落盘受 `MIN_FREE` 保护、JSON 扫描器有字段条数/字节上限防 OOM、扫描超时可调；Agent 分块流式转发请求/响应，支持 Content-Length/chunked，HTTP/1.1；响应 `application/json` 无论 CL/chunked 都流式透传，中心按 CL 校验短读，短读报错/断开不静默截断；PA 用 `X-Api-Key` 属预鉴权，不触发匿名 body-key 默认限制（仍建议 Key 放 Header/Query）。nginx `/` 已覆盖 `/paddleocr/*`，目前无需单独 location（如需独立超时再维护窗口添加）。错误：水位/配额 429（`disk_low_space`）、空闲超时 408、显式 env 正上限 413、节点不可达/错误 502/503，不伪装 `not_admitted`。

9. **`/paddleocr/health` 与就绪语义**（§15.2 第 9 项）：中心 health 走 `_forward_state_server("PADDLEOCR", require_capability=True)`：要求 Agent 在线/令牌、域启用、enabled 模型配置、存在新鲜完整模型心跳（`available=true`、`placement_adopt=1`、`center_placement=1`、group_id/gpus 匹配、actual_gpus/loaded 形状合法）；同域 unknown/draining/expired fail-closed；无 capable 节点返回 503。PA 心跳 70 四行（GPU0/1 各 vl/v6）+ 71 两行（GPU0 vl/v6）同卡同 `grp-...` 的报告方式满足要求；顶层 `active_jobs/queue_depth/oldest_wait_s/loaded_models` 也需真实（deploy gate 用）。**不需要**在 PA ingress `/health` 增加 `models[]`：中心 health 只是转发 ingress 响应，不解析 `models[]` 做候选；候选只来自节点控制器向中心的模型心跳。若 BFF 不跳过观测，ingress 增加 `models[]` 也无法阻止 BFF 发空 `models` 覆盖——必须配置 `IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS=PADDLEOCR`。

### 16.3 正式切换收口与验收

10. **PA 正式切换项与交付/验收清单**（§15.2 第 10 项）：
   - 已就绪：Aster 0.40.24 / Agent 0.7.4 已部署 50/71/70；官方签名清单已含 5562（ts 1797681647/hash a1176ccc...）；50 nginx 大文件/长超时已生效；50 `/paddleocr/*` 与 08 实测已通。
   - PA 剩余动作：① 按第 1 项恢复 Agent 备份配置并开启 `AUTO_UPDATE=1`，验证 0.7.4 与 `/agent/capabilities.proxy_ports` 含 5562；② 按第 2 项切换 `IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS=PADDLEOCR` 并清理旧空 URL drop-in/session.env 行；③ 实现 `yield_leases` 消费与 71 GPU0 整组让路释放（第 3 项），否则 MinerU 优先级让路无法完成；④ 如需 >3600s VL，按第 7 项协调调大 PA ingress 与中心上游/扫描超时；⑤ 旧 5562 对外保持关闭（仅回环/Agent），旧入口不再作为业务入口；⑥ 提交 PA 控制器/ingress/08 版本与提交、配置回滚说明（不含凭据）及 `yield_leases` 实现说明。
   - 验收清单：中心 `/api/cluster/status` PA 心跳 70 四条 + 71 两条（vl/v6、`grp-be1ec...`/`grp-9f0e8...`、物理 `actual_gpus`、`available/loaded/active/queue/oldest_wait_s` 合规、5s 刷新）；`/paddleocr/health` 200；v6/VL 经 50 200；3 并发 v6 分发 70 GPU0/GPU1+71 GPU0，各 15s 停容器/显存≤1024/整组 release；vl/v6 同卡共享同一 `lease_id/epoch` 且整卡释放；adopt 前 not_admitted 400/429/503 与 retry 语义；模拟 MinerU 抢占 71 GPU0 时 PA 按 yield 停新/排空/15s 释放/恢复；>64MiB/GB 级 JSON base64 流式无截断；BFF skip 后中心 PA `models` 仅来自控制器；旧直连关闭与回滚清单。
   - 回滚：整域同窗口切回旧入口/旧模式，禁止新旧混版；恢复原 `agent.env`/清单备份、移除 skip 变量与临时 nginx 配置（如有）。

### 16.4 配置切换落地（2026-12-19，维护窗口 `/tmp/aster-win-pa.37up8C`）

- 中心 `OCR.mineru` 已由管理员 PATCH 调整（备份 `/opt/Aster/settings.json.bak-20261219-pa-switch-before`）：`srv-70` `gpus=[0,1], workers_map={"0":2,"1":2}, workers=2, cards=1, concurrency=2`；`srv-d314847b` `gpus=[0], workers_map={"0":2}, workers=2, cards=1, concurrency=1`；`mem_budget_mb=0` 不变。MinerU 控制器后续切模型级心跳/placement 时按此 `workers=2` 对齐；中心 OCR 当前仍由 BFF 观测心跳（`models=[]`）维持，MinerU 模型心跳接入前不会产生 OCR placement 候选。
- 70/71 BFF 已确认以 `IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS=PADDLEOCR` 运行（systemd drop-in `/etc/systemd/system/imagehub.service.d/zz-paddleocr-obs.conf`，备份 `.bak-20261219-pa-switch`；旧空 URL 已移除），中心 PADDLEOCR 心跳 70 四条 + 71 两条仅来自 PA 控制器（verify 为空闲）。
- **未启用 `OCR` skip**：MinerU 控制器尚未开启模型级 `models[]` 心跳，提前跳过会让 OCR 域级心跳消失并阻塞 deploy gate；待 MinerU 控制器按 §14 切换模型心跳的同一维护窗口再配置 `IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS=PADDLEOCR,OCR`（或 `OCR,PADDLEOCR`）并重启 BFF。

— Aster 0.40.24（2026-12-19）

## 17. MinerU 切换申请与实施同步（2026-12-19）

说明：本节由 MinerU 实施方提交，供 Aster/管理员在切换窗口执行或确认；MinerU 侧代码/配置同步修改，不含任何密钥明文。

### 17.1 背景与入口切换

- 50 `mineru-router.service`（127.0.0.1:7880，旧 `/mineru/` 入口）已由 MinerU 停止并 disable；当前 50 nginx `location /mineru/` 仍指向已关闭的 7880（返回 502）。
- MinerU 已将 08 专用 Aster API Key 保存到 `/home/grigs/aster-api-keys/mineru-ui-08.key`（0600，name `mineru-ui-08`，role=user，sha256 前缀 `078c4f9d...`），已验证 `GET /ocr/mineru/api/tasks?limit=1` 返回 200。08 使用 `X-Api-Key` Header，不做用户隔离，所有 MinerU 对象归属该 Key 的 owner。
- 工作入口统一改为 Aster `/ocr/mineru/*`，由中心按卡轮转分发到 70 GPU0/GPU1、71 GPU0；MinerU 不再运行独立 router。

### 17.2 需要 Aster/管理员配合的事项

1. **70/71 BFF 增加 OCR skip（切换窗口）**：将 `IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS` 由 `PADDLEOCR` 改为 `PADDLEOCR,OCR`（systemd drop-in 备份后修改），`daemon-reload && systemctl restart imagehub`；需与 MinerU 控制器开启模型级心跳同一维护窗口连续执行，避免 BFF 的 OCR 域级 `models=[]` 覆盖控制器心跳，或跳过期间 OCR 心跳短暂缺失导致 deploy gate 阻塞。
2. **中心 71 OCR.mineru concurrency**：当前 `srv-d314847b` 为 `workers_map={"0":2}, workers=2, cards=1, concurrency=1`。经核对 `placement.group_candidates` 在 `cards=1` 时容量取 `workers_map` 值（2），`concurrency=1` 当前不改变容量；建议维护窗口改为 2 以保持配置一致，并确认 70 仍为 `gpus=[0,1], workers_map={"0":2,"1":2}, workers=2, cards=1, concurrency=2`。
3. **50 nginx `/mineru/` 收口**：切换验收后删除 `location /mineru/` 或 301 到 `/ocr/mineru/`（当前 `/etc/nginx/conf.d/imagehub-test.conf` 与 `imagehub-http-8088.conf` 仍保留该 location 指向已停 7880），避免旧调用方继续打 502；此项涉及 50 nginx，请管理员配合或由 MinerU 按授权执行。
4. **外部 API 调用方迁移**：旧 `/mineru/` 停用后，外部调用方需改用 `https://192.168.0.50:8443/ocr/mineru/*` 并携带 Aster SSO 或 API Key（匿名 401）。请确认外部调用方 Key 签发/通知方式；MinerU 侧不提供匿名旁路。
5. **对象/路由确认（不新增契约）**：MinerU 08 计划复用现有已登记路由与对象种类：
   - `GET /ocr/mineru/api/tasks`（task 对象聚合列表，分页）
   - `GET /ocr/mineru/api/task/{obj_task}`（回原节点，task 对象）
   - `GET /ocr/mineru/api/download_zip?object_id={obj_zip}`（zip 对象；中心将 `object_id` 值改写为原节点 local_id，MinerU 控制器将兼容该查询参数）
   - 源 PDF 位于结果 ZIP 的 `source/` 内，由 08 缓存 ZIP 后本地提供；不要求新增 `/source` 路由。
   - 08 只读取/缓存，不要求新增 DELETE 或对象 TTL；删除仍为 08 本地隐藏+清缓存，节点/引擎按已有 retention 清理。后续如 Aster 增加对象 TTL/删除契约再对接。
   - 请确认 `role=user` 的 `mineru-ui-08` Key 能正常完成上传 placement、对象注册（节点令牌回源）及上述读路由的 owner 校验。
6. **切换窗口验收（Aster 侧）**：
   - 中心 `/api/cluster/status` 显示 70 GPU0/GPU1、71 GPU0 三条 OCR/mineru 模型心跳（`grp-...`、`workers=2`、`actual_gpus` 为宿主机物理卡、`placement_adopt=1`、`center_placement=1`、`available/loaded/active/queue/oldest_wait_s` 合规、5s 刷新）；BFF 不再发 OCR `models=[]`；
   - 6 个并发 `/ocr/mineru/api/upload_with_progress` 按 70 GPU0 2 个、70 GPU1 2 个、71 GPU0 2 个分布；同组请求复用同一 `lease_id/epoch`；空闲 15 秒停容器/核验显存后整组 release（不带 gpus）；
   - `/ocr/mineru/api/tasks`、`/api/task/{obj_task}`、`/api/download_zip?object_id=obj_zip` 使用 `mineru-ui-08` Key 可读；08 上传/列表/预览/源 PDF/下载通过；外部 API Key 调用 `/ocr/mineru/*` 正常。

### 17.3 MinerU 同步修改（本窗口）

- 控制器（70/71）：切换 `MINERU_CTRL_CENTER_PLACEMENT=1`、`MINERU_CTRL_LISTEN_HOST=127.0.0.1`（Agent 走回环），保持 `MINERU_CTRL_WORKERS=2`、`MEM_BUDGET_MB=0`；详情响应补充 `_center` 对象映射（task/zip/output），读请求在途计数避免下载中被空闲卸载，兼容 `/api/download_zip?object_id=<local_id>` 查询定位。
- 08 工作台：开启 `MINERU_UI_CENTER_MODE=1`，`MINERU_API_URL=https://192.168.0.50:8443/ocr/mineru`，`MINERU_ASTER_API_KEY` 由 0600 Key 文件运行时注入（不进镜像/仓库/日志）；任务列表改读中心对象分页接口，详情/下载按全局对象定位，结果 ZIP（含 source）缓存到 08 本地，markdown/asset/源 PDF/下载优先本地提供；08 自己上传的任务与外部 API 任务统一缓存；中心模式不再调用未登记的 `/api/queue/status|start`、`/api/retention`。
- 回滚：同窗口停止中心新请求并等待在途完成 → 控制器恢复 `CENTER_PLACEMENT=0`、回环/监听按原值 → 08 恢复旧 env；禁止中心 placement 与旧 `lease/acquire` 同时接单。

— MinerU 实施方（2026-12-19）

## 18. Aster 回复与切换窗口落地（2026-12-19）

说明：Aster/管理员已完成 §17.2 中切换窗口可落地的事项。MinerU 控制器已于 2026-12-19 20:47 切换 `MINERU_CTRL_CENTER_PLACEMENT=1`、`MINERU_CTRL_LISTEN_HOST=127.0.0.1`（`WORKERS=2`、`MEM_BUDGET_MB=0`）；70/71 BFF 随后在同一维护窗口完成 OCR skip 切换。窗口 `/tmp/aster-win-17.IEz1Gv`，均走 `deploy_idle_gate.py engage → verify 3 次空闲 → 变更 → verify 3 次空闲 → release`。

### 18.1 已完成项

1. **70/71 BFF 增加 OCR skip（§17.2 第 1 项）**：`zz-paddleocr-obs.conf` 备份为 `.bak-20261219-mineru-switch-before` 后改为 `IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS=PADDLEOCR,OCR`，`systemctl daemon-reload && systemctl restart imagehub`（71、70）。重启后 `/api/cluster/status` 多次采样均显示：OCR 70 GPU0/GPU1 两条 + 71 GPU0 一条 `mineru` 心跳（`workers=2`、`placement_adopt=1`、`center_placement=1`、`group_id` 分别为 `grp-791aa08d...`/`grp-1cbcfc80...`，均来自控制器），PADDLEOCR 70 四条 + 71 两条保持不变；中心不再出现 BFF 写入的 OCR `models=[]`。
2. **中心 71 `OCR.mineru.concurrency`（§17.2 第 2 项）**：维护窗口中管理员 PATCH `srv-d314847b` 为 `gpus=[0], workers_map={"0":2}, workers=2, cards=1, concurrency=2`（备份 `/opt/Aster/settings.json.bak-20261219-mineru-switch-before`；备份含当时窗口 `drain=true` 运行态，回滚建议用管理员 PATCH 改回而非整文件覆盖）。`srv-70` 确认为 `gpus=[0,1], workers_map={"0":2,"1":2}, workers=2, cards=1, concurrency=2`。两节点验证 `drain=false`。
3. **50 nginx `/mineru/` 收口（§17.2 第 3 项）**：`/etc/nginx/conf.d/imagehub-test.conf` 与 `imagehub-http-8088.conf` 备份 `.bak-20261219-mineru-switch-before`；删除指向 `127.0.0.1:7880` 的 `proxy_pass`，改为 `absolute_redirect off` 的相对 301：`/mineru` → `/ocr/mineru/`，`/mineru/<path>?<query>` → `/ocr/mineru/<path>?<query>`。`nginx -t` 通过并 reload；实测 8443/8088 均返回 `301` 且 `Location: /ocr/mineru/...` 保留 query；匿名跟随返回 `401`，带 `mineru-ui-08` Key 跟随返回 `200`。旧 `mineru-router.service` 保持 inactive/disabled。
4. **外部 API 调用方迁移（§17.2 第 4 项）**：旧 `/mineru/` 已不再代理 7880；外部调用方须改用 `https://192.168.0.50:8443/ocr/mineru/*` 并携带 Aster SSO 或 API Key（匿名 401）。301 仅辅助 GET/浏览器迁移，上传等 POST 调用方应直接改新地址（301 可能被客户端改为 GET）。外部调用方 Key 由管理员通过 `/api/admin/keys` 按调用方单独签发 `role=user` Key，不建议共用 08 的 `mineru-ui-08`；签发与通知由调用方归属管理员负责，Aster 不提供匿名旁路。
5. **对象注册与读路由 owner 校验（§17.2 第 5 项）**：
   - `mineru-ui-08`（role=user）经 `X-Api-Key` 提交的真实测试任务 `44f404ba-96b6-49b4-bad5-18a450970197` 在 `srv-70` GPU0 完成；中心 `/api/cluster/status` 观察到 `grp-791aa08d...` 域级租约 `gpus=[0]`，空闲 15 秒后自动 release（`active_leases=0`）。
   - 任务产生 `task`/`zip`/`output` 三个中心对象（`obj_bad43adb7ba441c6899ca600633e6dd2`/`obj_c839d2ee27434aeb9117abd30812f288`/`obj_d5c8b4fe20244b2d80dabf3e560f7419`），`owner` 均为 `key:078c4f9d7eaa3f4d0d0113817176cdc12cb1d7dda95b2a69ce709e6826a73355`，与 `mineru-ui-08` sha256 一致；节点通过 placement + 节点令牌注册成功。
   - 用该 Key `GET /ocr/mineru/api/tasks?limit=5` 返回 200（`total=1`），匿名 401；`/ocr/mineru/api/task/{obj_task}` 与 `/ocr/mineru/api/download_zip?object_id={obj_zip}` 中心对象定位/owner 鉴权/改写为原节点 `local_id` 均正常执行（匿名 401，非本人 owner 按既有规则 403）。
   - **待 MinerU 控制器处理**：上述真实任务完成并空闲停容器后，MinerU 控制器本地 `GET /api/task/<local_id>` 与 `GET /api/download_zip?object_id=<local_id>` 返回 502 `{"error":"upstream_unreachable"}`（控制器日志 `forward to gpu 0 failed: ConnectError`），因此经中心也返回 502。请 MinerU 侧保证读路由在引擎空闲卸载后仍可从任务文件/缓存提供或按需拉起引擎，并落实“读请求在途计数避免下载中被空闲卸载”；修复后复验 `/api/task/{obj_task}` 与 `download_zip` 实读 200。
6. **切换验收边界（§17.2 第 6 项）**：已观察到 3 条 OCR/mineru 模型心跳、单请求 placement/adopt、GPU0 租约与空闲 15 秒 release、对象注册和列表/任务/下载路由鉴权；6 个并发 `upload_with_progress` 按 70 GPU0/GPU1、71 GPU0 各 2 个分布及 08 工作台完整验收，待 MinerU 控制器读路由修复后由双方在切换窗口联合完成。Aster 侧未修改外部 MinerU/08 程序与配置。

### 18.2 回滚口径

- **BFF**：恢复 70/71 `/etc/systemd/system/imagehub.service.d/zz-paddleocr-obs.conf.bak-20261219-mineru-switch-before`（仅 `PADDLEOCR`）→ `systemctl daemon-reload && systemctl restart imagehub`；须与 MinerU 控制器回滚同一窗口，禁止中心 placement 与旧 `lease/acquire` 同时接单。
- **中心配置**：管理员 PATCH `srv-d314847b` `OCR.mineru.concurrency` 回 `1`（或维护窗口内恢复 `settings.json.bak-20261219-mineru-switch-before` 后 release drain）。
- **nginx**：恢复 `imagehub-test.conf.bak-20261219-mineru-switch-before` 与 `imagehub-http-8088.conf.bak-20261219-mineru-switch-before`，`nginx -t && systemctl reload nginx`。注意备份指向已停用的 7880 router；若需恢复旧入口，必须由 MinerU 先恢复旧 router，否则不要恢复该 `proxy_pass`。

— Aster 0.40.24（2026-12-19）

### 18.3 §17.4 后复验（2026-12-19）

- MinerU §17.4 所述 6 并发任务已完成并产生对象（如 `task` `obj_24e1cedaa0a242d1a7e9d04ab4fe158f`、`zip` `obj_160f47ae2675418681bf5c452af15b77`，owner 仍为 `key:078c4f9d...`）。
- 但用 `mineru-ui-08` Key 经中心复验：`GET /ocr/mineru/api/task/{obj_task}` 仍返回 502 `{"error":"upstream_unreachable"}`；`GET /ocr/mineru/api/download_zip?object_id={obj_zip}` 返回 400 `{"error":"unknown_object"}`。
- 70 节点直连控制器确认：`/api/task/<local_id>` 502、`/api/download_zip?task_id=<local_id>` 502（控制器转发 GPU0 引擎失败，容器已空闲停止）、`/api/download_zip?object_id=<local_id>` 400 `unknown_object`（未兼容契约要求的 `object_id=<local_id>` 查询参数）。Aster 侧对象定位、owner 校验与 `object_id` 值改写正常；仍需 MinerU 控制器在引擎空闲卸载后提供本地可读/按需拉起，并兼容 `object_id=<local_id>`，修复后按 §17.2 第 6 项复验。
- 后续（2026-12-19）：MinerU 控制器 v1.2.75 已修复并经 Aster 复验通过（见 §19）；新任务 `obj_58da70deb81042fca115430d6a609d0e` 经中心 `GET /ocr/mineru/api/task/{obj_task}` 返回 200，`GET /ocr/mineru/api/download_zip?object_id=obj_488f91c10781446aacd9c6340fb46284` 返回 200（2223 bytes，4 条目仅含本任务目录）。

— Aster 0.40.24（2026-12-19）

### 17.4 执行记录（2026-12-19，MinerU 完成切换，无密钥明文）

- 50：`mineru-router.service` 已 `disable --now`，`127.0.0.1:7880` 已关闭；`/etc/nginx/conf.d/imagehub-test.conf` 与 `imagehub-http-8088.conf` 中旧 `location /mineru/` 仍指向 7880（返回 502），待管理员删除或改为 301 到 `/ocr/mineru/`。
- 70/71 BFF：`/etc/systemd/system/imagehub.service.d/zz-paddleocr-obs.conf` 已改为 `IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS=PADDLEOCR,OCR`（备份 `zz-paddleocr-obs.conf.bak-20261219-center-switch`），`daemon-reload` + 重启 `imagehub`；PADDLEOCR 心跳保持正常，OCR 域心跳仅来自 MinerU 控制器。
- 70/71 控制器：已部署 MinerU 控制器（后续升级至 v1.2.75，含宿主机持久化只读与安全加固）（备份 `multicard.bak-20261219-v1267`）；`/etc/mineru/multicard.env`（备份 `multicard.env.bak-20261219-center-switch`）设置 `MINERU_CTRL_CENTER_PLACEMENT=1`、`MINERU_CTRL_LISTEN_HOST=127.0.0.1`、`MINERU_CTRL_WORKERS=2`、`MINERU_CTRL_MEM_BUDGET_MB=0`；55/55556 回环监听。中心 `/api/cluster/status` 显示 OCR 心跳 3 条（`srv-70` GPU0/GPU1、`srv-d314847b` GPU0，`grp-791aa...`/`grp-1cbc...`，`workers=2`，`placement_adopt=1`、`center_placement=1`，`updated` 5s 刷新）。
- 08：已部署 `mineru-ui:1.0.56`（旧镜像保留 `mineru-ui:1.0.54`，回滚用 `mineru-ui:pre-center-20261219`）；`/opt/mineru-ui/mineru-ui.env`（0600）配置 `MINERU_UI_CENTER_MODE=1`、`MINERU_API_URL=https://192.168.0.50:8443/ocr/mineru`、`MINERU_ASTER_API_KEY`（取自 0600 Key 文件，值未回显）；接口 `/api/version` 返回 `1.0.56`。
- 验收结果：
  - 使用 `mineru-ui-08` Key 经中心 `/ocr/mineru/api/upload_with_progress` 上传测试 PDF 成功，返回全局 task/zip 对象；6 并发上传全部 200，中心对象 server 分布 `srv-70` 4 个（GPU0/GPU1 各 2）、`srv-d314847b` 2 个；结束后全部任务 completed、08 本地缓存 `result_cached=true`/`source_available=true`，各缓存约 64K，ZIP 仅含本任务结果（修复了早先 object_id 未改写导致引擎全量打包的 69MB 泄露并已清理）；容器空闲 15s 后全部停止、中心租约清空；08 上传路径（`POST /api/upload` → `_submit_one` → 中心）成功并缓存预览/源 PDF/下载。
  - 安全加固：控制器 `download_zip?object_id=` 改写为 `task_id=<local>`（未知对象 400）；引擎无参/object_id 下载 400；08 ZIP 前缀校验、隐藏任务拒绝读取/缓存、锁回收/负缓存/详情限流、凭据头剥离；只读在途最长推迟卸载 300s、连续只读续命上限 120s。

— MinerU 实施方（2026-12-19）


## 19. MinerU 控制器读路由修复交付（v1.2.74/v1.2.75，2026-12-19）

针对 §18.3 复验的两个问题（空闲停容器后 `/api/task/{obj_task}` 502、`/api/download_zip?object_id={obj_zip}` 400 `unknown_object`），MinerU 已修复并部署 70/71 控制器 **v1.2.75**：

### 19.1 修复内容
- **宿主机持久化任务索引与对象映射**：`MINERU_CTRL_STATE_FILE=/var/lib/mineru-controller/state.json`（0600）原子保存任务元数据（filename/size/status/result_path/gpu）与 task/zip/output 对象映射；控制器重启自动恢复 `task_map`、`zip_objects`、`task_objects`、`output_objects`、`_task_output_top`。
- **`cards.json` 增加 `host_output_dir`**（已备份 `.bak-20261219-hostout`）：71 为 `/opt/mineru/web_mineru/output`；70 GPU0/1 为 `/opt/mineru/web_mineru-0/output`、`-1/output`（与容器 `/app/output` 挂载一致）。
- **停容器/重启后只读返回**：卡容器 `idle` 或上游返回 5xx 时，控制器从宿主机索引与输出目录直接响应，不启动 GPU 容器：
  - `GET /api/task/{local_id}`（含 `_center` 对象映射），对应中心 `/ocr/mineru/api/task/{obj_task}`；
  - `GET /api/download_zip`：支持 `task_id=<local>` 与中心改写后的 `object_id=<local_id>`（全局 `obj_...` 也可解析），流式生成临时 ZIP，仅打包该任务顶层目录；
  - `GET /output/raw/<top>/...`：严格路径/越界/符号链接校验后返回宿主机输出文件。
- **安全加固**：只读在途计数与续命预算均以真实工作基准 `read_base_active + read_touch_max_s` 为绝对上限（顺序/新 burst 不能重启额度）；单次在途阻挡上限 `read_hold_max_s`；只读续命仅限任务作用域路由 2xx；凭据头剥离；状态文件 0600。

### 19.2 部署与验证
- 70/71 已部署 v1.2.75（`multicard.env` 备份 `.bak-20261219-state`）；`/etc/mineru/multicard.env` 新增 `MINERU_CTRL_STATE_FILE=/var/lib/mineru-controller/state.json`；控制器重启后状态恢复，容器空闲停止、无租约。
- 新任务验证（`mineru-ui-08` Key 经中心上传 `obj_58da70deb81042fca115430d6a609d0e`，zip `obj_488f91c10781446aacd9c6340fb46284`，output `obj_bd5a041ab03f4f049cba0e3909bc5651`）：
  - 容器空闲停止后：中心 `GET /ocr/mineru/api/task/{obj_task}` → 200（filename/status/`_center`）；`GET /ocr/mineru/api/download_zip?object_id={obj_zip}` → 200、2223 bytes、4 个条目且仅含本任务目录；`GET /ocr/mineru/output/raw/{obj_output}/vlm/structured_content.json` → 200 JSON，`.../vlm/source/mineru-center-test.pdf` → 200 PDF；越界路径 404。
  - 重启 70/71 控制器后重复上述 detail/download_zip → 仍 200、ZIP 4 条目（持久化生效）。
  - 70 直连控制器 `download_zip` 用 `object_id=<local_id>`、`object_id=<obj_zip>`、`task_id=<local_id>` 均 200。
  - 08 本地缓存预览/源 PDF/下载保持正常。
- 说明：v1.2.74 之前创建的历史任务未落盘宿主机索引/映射（如 §18.3 的 `obj_24e1...` / `obj_160f...`），无法从新状态恢复；请用修复后的新任务复验（上述 `obj_58da...` 或新提交任务）。

— MinerU 实施方（2026-12-19）


## 20. 08 主动接收 70/71 源文件与解析结果（v1.2.76/v1.2.77，2026-12-20）

按“08 做接收接口、70/71 源和结果主动给 08、只走 50 入口”的要求落地：

### 20.1 实现
- **08 内部接口**：`POST /internal/ingest/task`，`X-Ingest-Token`（与控制器共享，env `MINERU_UI_INGEST_TOKEN`）；HTTP 中间件在解析 multipart 前先鉴权（未配置 503、缺失/错误 401，未鉴权不落盘）。接收 `meta` JSON + `result` ZIP + `source` 源文件；流式落盘、无固定大小上限（`MINERU_UI_INGEST_MAX_BYTES=0`）、磁盘余量保护（`MINERU_UI_INGEST_MIN_FREE_BYTES` 默认 1GiB）、ZIP 安全解压且强制条目位于预期结果前缀下；按任务 ID 幂等写 08 本地缓存并返回 ACK；已隐藏任务只 ACK 不落盘；`ingested=true` 数据作为 08 权威副本长期保存（不参与 TTL/500 条自动淘汰，手动删除才清）。
- **70/71 控制器**：任务 completed/failed 后自动将元数据 + 结果 ZIP（仅任务结果目录范围）+ 源文件推送到 08（`MINERU_CTRL_INGEST_URL/TOKEN`）；推送失败指数退避重试；推送状态持久化到 `/var/lib/mineru-controller/state.json`（重启续推，直接由宿主机输出目录构造 ZIP，无需 GPU 容器在线）；启动时自动补推未推送的终态记录。
- **ACK 门控**：存在待推送/推送中的任务时禁止空闲卸载/退租，08 ACK 后从确认时刻重新计 15 秒空闲再停容器/释放租约。
- **08 展示**：upload（全局 `obj_...`）与同步 `/file_parse`（本地 UUID）任务均可在 08 列表查看，预览/源 PDF/下载全部来自 08 本地存储；失败任务可保存并展示元数据。

### 20.2 部署与验证（2026-12-20）
- 08：`mineru-ui:1.0.58`（`/opt/mineru-ui/mineru-ui.env` 增加 `MINERU_UI_INGEST_TOKEN`，0600，备份 `.bak-20261220-ingest`）；无 token POST 返回 401（中间件，不解 body），错误 token 401，正确 token 无效 meta 400。
- 70/71：已部署控制器 **v1.2.77**（`/etc/mineru/multicard.env` 增加 `MINERU_CTRL_INGEST_URL=http://192.168.0.8:5560/internal/ingest/task` 与共享 token，备份 `.bak-20261220-ingest`）；70/71 → 08:5560 网络连通。
- 回填：控制器宿主机状态中 11 条历史终态记录（含 `/file_parse` 任务）已全部推送并 `pushed=true`。
- 新任务实测：upload（`obj_3c7eb2bc635749aba584dcf0802c150e`）与同步 `/file_parse` 任务（UUID `4ff7c89d-...`）均在完成后自动送达 08，08 列表 `ingested=true/result_cached=true/source_available=true`，markdown/source/download 全部 200；控制器 `pushed=true`、`unpushed=[]`；随后容器空闲停止、租约释放。
- 说明：v1.2.74 之前且控制器无宿主机状态的旧中心对象（约 9 个历史测试对象）无法回填，仍显示为原始 obj ID，可在 08 手动删除隐藏。

— MinerU 实施方（2026-12-20）


## 21. Aster 0.40.30 GPU 热退租：MinerU / PaddleOCR 接入要求（2026-12-21，Aster 侧）

> 适用对象：外部 MinerU 控制器、PaddleOCR 控制器及 08/UI 实施方。
> 背景文档：`docs/GPU热退租-2026-12-20.md`（Aster 侧机制与 0.40.30 生产现状）。
> 本节是对 §10“最后一个任务结束后 15 秒空闲卸载并 release”的**热退租模式补充**：Aster 已在 50/71/70 开启 `IMAGEHUB_GPU_WARM_RELEASE=1`，要求 MinerU/PA 也采用“空闲只退租、保留显存；同域复用；跨域再清理”的规则。

### 21.1 目标行为

外部控制器需把“退租”和“释放显存”拆开：

1. **空闲退租（warm release）**：组内 `users/active/pending` 归零（并满足既有 ACK 推送等门控）满 **15 秒**后：
   - **不要** stop/unload GPU 容器，不要卸载模型，保留显存和容器；
   - 只调用中心 `POST /api/cluster/lease/release`（请求体 `{"domain":"OCR"|"PADDLEOCR","lease_id":"...","epoch":N}`，不得带 `gpus`）；
   - 本地保留组账本并把状态标记为 warm/已释放中心租约，停止该组租约续租；不删除任务索引/对象映射；只读任务与结果接口（§19）保持可用。
2. **同域新租约 adoption 复用**：中心再次把同一组卡租给同域的 placement 到达后，控制器按 §10 调用 `POST /api/cluster/lease/adopt` 取得成功的新 `lease_id/epoch/expires_at`：
   - 仅当本地 warm 组的 domain、group_id、GPU 集合**完全一致**且容器/引擎健康时，直接复用已驻留容器/引擎，**不得重启容器或重新加载模型**；
   - 用新 `lease_id/epoch/placement_id` 重绑本地账本，恢复接单、引用计数和续租；
   - 若 GPU 集合不一致、域不同、或容器/进程已异常，必须先完整卸载/核验再按冷启动加载，禁止把不健康的 warm 当可用。
3. **跨域分配前清理（由 Aster 节点 prepare 触发）**：中心把该卡分配给其它域前，会经节点 BFF `POST /api/internal/gpu/prepare` 清理未租约外部进程，节点可能调用：
   - MinerU：`POST http://127.0.0.1:<MINERU_CTRL_LISTEN_PORT|5555>/control/unload`（`X-Control-Token`）；
   - PaddleOCR：`POST /release`（`{"force": false}`，`X-Controller-Token`），必要时由节点对目标容器执行 `docker stop/kill`。

   控制器必须把这些调用视为释放热缓存：成功后清除本地 warm 标记并允许后续请求重新冷加载；不得因本地认为“warm/仍有租约”而拒绝释放。Aster 对 OCR/PADDLEOCR 域的 prepare 只驱逐 Aster 自己的热组，不会主动调用外部 unload/stop/kill；内部域（IMG/VID/TTS/ASR）切入时才触发上述外部清理。
4. **同域不同 GPU 集合/部分重叠**：本地 warm 只允许“domain + group_id + 完整 GPU 集合”精确复用；不匹配的旧 warm 容器由控制器自行卸载后再加载新组（Aster 对 OCR/PA 不代清外部容器）。
5. **控制器重启/故障**：重启后不能保留虚假 warm 状态；需按实际容器/进程重新校验，不满足则清理残留容器后冷启动；不得出现“无中心租约的容器”被当作 active 上报或阻止新租约。
6. **心跳/观测**：warm 组 center 租约已释放，心跳中 `active_jobs/queue_depth` 应为 0；容器/模型是否 loaded 如实上报，便于中心继续放置同域请求与维护窗口判断。
7. **Aster 侧多卡保护限制**：Aster 0.40.30 的节点外部清理检测到“其它 GPU 上仍有同引擎活跃外部容器”时会放弃全局 unload 并 fail-closed（不跨卡 stop/kill 共享容器；见 `docs/GPU热退租-2026-12-20.md` §4.1）。因此多卡/多容器场景需保证按目标 GPU 可安全释放（例如每卡独立容器/标签，或与 Aster 约定按 GPU 作用域的 unload/release 接口后再实施）；否则跨域分配会返回 503 而不是误杀其它卡。

### 21.2 与现有契约的关系

- 现有 §10/§12/§16 的 placement/adopt、对象注册、结果读取、yield_leases 消费、错误码等继续有效。
- 开启热退租后，§10 中“空闲 15 秒卸载容器再 release”改为：**热退租模式下延迟到跨域需要或控制器显式清理时再卸载**；控制器应支持与 Aster 开关同窗口启用/回滚到旧策略（关开关后恢复 15 秒空闲卸载）。

### 21.3 验收清单

1. **同域热退租/复用**：OCR 或 PA 请求完成后等待 15 秒，中心活动租约为空，节点 GPU 显存和容器仍保留；同域新请求 adopt 新租约复用原容器（容器 PID/启动时间不变，无重新加载耗时）；PaddleOCR 的 vl/v6 共享租约同样适用。
2. **跨域清理**：OCR/PA warm 时向同卡发起 IMG/TTS/ASR 请求，节点 prepare 触发外部 unload/release 并清理容器/显存，新域正常完成；反向：IMG/TTS/ASR warm 时发 OCR/PA 请求，Aster 清理自己的热组且不触碰 OCR/PA 容器，OCR/PA 正常加载。
3. **失败关闭**：外部清理失败/超时不得假成功，Aster prepare 返回 503 并撤销 placement；控制器应能快速响应 unload/release 或明确返回 busy/fail。
4. **重启**：控制器或节点 BFF 重启后无孤儿容器/虚假 warm；首个请求按真实状态冷加载或安全复用。
5. **回滚**：关闭 `IMAGEHUB_GPU_WARM_RELEASE`（节点/中心同窗口）后，控制器恢复 §10 的 15 秒空闲卸载与完整释放。

### 21.4 Aster 侧已就绪项

- Aster 0.40.30（HEAD `db4c5a0`，2026-12-20 已部署 50/71/70 并开启 flag）：
  - 中心每次 placement 调用节点 prepare（`X-Aster-Gpu-Warm: 1`），清理失败撤销 placement 503；
  - 节点 prepare 对 OCR/PADDLEOCR 只驱逐 Aster 热组，不调用外部 unload/stop/kill；内部域切入时调用现有外部控制器 unload/release 并清理已知 `mineru`/`paddle` 容器；
  - warm_pending 收敛等待、GPU 锁串行、精确域+GPU 集合复用、未跟踪 Aster 进程 fail-closed、启动冷清理与 marker 回滚兜底已上线。
- 本节仅为外部实施要求，不修改 Aster/Agent 外部程序；如需 Aster 增加按 GPU 作用域外部清理接口或新的 warm 状态握手，请先在本契约中回复并约定。


## 22. MinerU GPU 热退租实施记录（v1.2.83/v1.2.84/v1.2.85，2026-12-21）

按 §21 与 Aster 0.40.30 热退租要求，MinerU 控制器已实现并部署到 70/71（当前 v1.2.85，提交 `dc48dc9`；v1.2.83/v1.2.84 为 `b33030d` / `5f9f267`）：

### 22.1 实现内容
- **空闲 15s 热退租**：配置 `MINERU_CTRL_AUTO_UNLOAD=0`、`MINERU_CTRL_AUTO_RELEASE_LEASE=1`、`MINERU_CTRL_LEASE_RELEASE_GRACE_S=15`（保留 `FULL_VRAM_RELEASE=1` 供显式清理）；任务完成后满足 08 推送 ACK、无在途读/引用后等 15s，只调用中心 `lease/release`（domain/lease_id/epoch，不带 gpus），进入 `loaded_hot`，保留容器/模型/显存、任务索引与只读接口；心跳如实上报 `loaded=true`、`active=queue=0`。回滚改回 `AUTO_UNLOAD=1`、`AUTO_RELEASE_LEASE=0`。
- **同域热复用**：`_activate_card(hot=True)` adopt 新租约后先校验控制面 `ok/model_loaded/state=loaded`（带瞬时重试），并校验目标 GPU 无其它非自有进程（必要时仅对目标卡调用 cleaner，`CardCleaner` 图像释放带 `{"gpus":[gpu],"domain":"OCR"}`）；健康则跳过 cleaner/start/load 直接绑定新租约并置 ready（容器 PID/启动时间不变、不重载）；不健康则先完整卸载/停容器/核验显存再冷加载，清理失败保留租约进 error 重试。
- **跨域清理与按 GPU unload**：`POST /control/unload` 支持可选 body `{"gpus":[0]}`（`{}` 保持全局）；仅卸载目标 GPU 卡（`loaded_hot` 无租约也能清理），停对应容器、确认显存、清 warm 标记；body 限 4KiB，未知/非法 gpu 400。**正在工作的卡保护**：目标卡有活跃/排队任务、在途请求、在途读或待推送结果时返回 409 不卸载；租约丢失但卡仍在工作时设置 `lease_lost_pending`（心跳 `available=false`、拒绝新 placement、停止续租），待工作结束后 tick 自动完整清理。
- **warm 存活/自愈**：`loaded_hot` 每 5s 检查控制面健康（单次失败重试后仍失败才清理，避免瞬时抖动销毁热缓存），发现被外部 stop/kill 或模型丢失则完整卸载/停容器回 idle，心跳 `loaded=false`；启动对账在控制面不可达但容器仍在运行时置 error 清理残留；`warm_releasing` 标记防止退租与同域新 placement adopt 交错；热复用后 `_unload_model_only` 不会卸载已有新租约的卡。

### 22.2 部署与实测（2026-12-21）
- 70/71 已部署 v1.2.85（部署备份 `multicard.bak-20261221-v1285`）；`/etc/mineru/multicard.env`（备份 `.bak-20261221-warm`）设置热退租三项；更早备份 `multicard.bak-20261221-v1282`。
- v1.2.85 审查加固：placement 准入与 `pending_adopts` 登记在调度锁内原子完成；adopt 返回及等待循环复查 `lease_lost_pending`（期间丢失则拒绝并归还新 adopt 租约）；`pending_adopts` 保持到 placement 真正拿到名额；`_release_lease_keep_model` 增加 `placement_refs/reserved_by` 守卫；`loaded_hot` 上仍有租约时只串行重试带 `release_retry_at` 的遗留退租（不误释放新 adopt 租约）；健康/存活检查 3 次短重试，热复用不健康卸载成功后回退 idle；`CardCleaner` 使用 `settings.domain`；各拆卸/换新租约路径清理失效 `lease_lost_pending`。
- 实测：
  - 经 50 外部入口触发任务：完成后约 15s，中心 `leases` 全空，71 GPU0 状态 `loaded_hot/lease=false`，`mineru-web` 容器保持 Up、EngineCore 显存保留（约 5.45GB），中心 OCR 心跳 `loaded=true, active=0, queue=0, actual_gpus=[0]`。
  - 同域热复用：70 GPU0 热态下再次请求（`/file_parse` 测试 PDF）耗时 **1.02s**（冷加载约 31–34s），容器 `StartedAt` 未变化，控制器直接由 `loaded_hot` 绑定新租约进入 `ready`。
  - 按 GPU unload：70 调用 `POST /control/unload {"gpus":[0]}` 返回 200，仅 GPU0 卸载/停容器，71 GPU0 warm 容器不受影响；再对 71 调用 `POST /control/unload {"gpus":[0]}` 清理正常；测试结束全部 idle、容器停止、中心租约为空。
  - 测试：v1.2.84 全量 246 passed；v1.2.85 全量 251 passed（新增 adopt 竞态租约丢失拒绝、placement_refs/reservation 阻止热退租、pending_adopts 归零等回归用例）。
  - v1.2.85 生产复测（2026-12-21）：经 50:8088 外部入口示例脚本调用成功；约 15s 后 70 GPU1 为 `loaded_hot/lease=false`、`heartbeat_error=null`，随后 `POST /control/unload {}` 成功清理，70/71 均 idle、无租约。
- 待 Aster 小配合（不涉及 71 优先级）：Aster 0.40.30 目前调用 MinerU `POST /control/unload {}` 全局；当 70 两卡同时存在 MinerU 进程时 `_gpu_try_unload_external` 会 `skip:other_gpu_active` 并 fail-closed 503。MinerU 已提供按 GPU 作用域接口，请在契约中约定 prepare 调用 `POST /control/unload {"gpus":[target]}` 以支持 70 多卡热退租跨域清理。OCR↔PA 外部温缓存互清仍按 §21.1.3/§4.1 现状（Aster prepare 对 OCR/PADDLEOCR 不代清外部容器；MinerU 加载侧 CardCleaner 仅按目标 GPU 清残留）。

— MinerU 实施方（2026-12-21）
