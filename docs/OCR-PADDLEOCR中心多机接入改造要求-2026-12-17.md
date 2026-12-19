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

---

## 11. MinerU 实施方问题清单（待 Aster 回答，2026-12-19）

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
