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
  "group_id": "ocr-mineru-...",
  "gpus": [0],
  "workers": 1,
  "mem_budget_mb": 0
}
```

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
  "group_id": "ocr-mineru-...",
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
- VL 与 v6 是独立模型行和独立 group_id，可分别放置、不同卡运行；不要求整个 PADDLEOCR 域共用 default 组。
- 控制器需提供 inflight/queue/loading/pending_count、实际卡和租约状态；网关 health 不得把未知伪造为 0。
- 通过现有 `POST /api/cluster/lease/heartbeat` 的 `models` 数组按模型/组上报：`model/group_id/active/queue/oldest_wait_s/workers/available/loaded/actual_gpus/placement_adopt/center_placement`。节拍5秒；超过15秒或未来超过5秒失效，字段缺失/非法时该模型/组不可选。冷节点必须显式上报 available=true、active/queue=0 和两个能力标志，才能获得首次放置。
- 同域存在 unknown/draining/expired 时，新组和新放置均 fail-closed；vl/v6 虽独立成组，也不能绕过同域保守阻断。
- 同步响应若包含节点本地文件/附件 URL，同样必须注册对象定位。

## 6.1 71 GPU0 MinerU 优先级让路与心跳 yield_leases（0.40.22 Aster 侧现行）

- 中心对 71 GPU0 配置优先级 `OCR/mineru > 其它所有域`。仅当 MinerU 请求未获租约、当前无可用 active MinerU 租约、且 71 GPU0 被其它域 active 租约占时触发；若 MinerU 已有 active 租约（例如 70 GPU0）不让路。
- 中心对所有成功心跳响应返回服务器级 `yield_leases` 列表（可为空；字段缺失时节点保持当前让路状态）：元素为 `{lease_id, epoch, server_id, domain, group_id, gpus, yield_to, reason}`。
- 外部 MinerU 多卡控制器 / PaddleOCR 控制器必须：
  - 按卡上报模型级 `models[]` 心跳（每卡 `group_id=mineru-gpu-<gpu>` 或 PA 独立组）并在工作请求走中心 placement/adopt（或对旧 `/api/cluster/lease/acquire` 请求产生的租约消费 `yield_leases`）；
  - 收到本节点/本域租约进入 `yield_leases` 时停止该租约新任务/adopt（不打断在途），在途归零后按其自身 15 秒空闲规则卸载并整组 release；中心清除让路后再恢复接单；
  - 若租约由 legacy acquire 申请（无 placement/adopt），至少通过 `/api/cluster/lease/heartbeat` 或其 Agent 通道周期获取响应中的 `yield_leases` 并落实停止新任务/释放；否则中心只能阻止新租约，无法强制外部进程释放占卡。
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
5. 当前 64 MiB 请求、512 MiB 响应、900 秒等限制若需调整，必须全链路一致并压测；不得只改 Agent。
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
