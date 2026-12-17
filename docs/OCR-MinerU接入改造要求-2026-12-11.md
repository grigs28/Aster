# OCR（MinerU / mineru-web）接入改造要求

日期：2026-12-11  
提出方：Aster（中心 50 / Agent 5578）  
执行方：MinerU 维护者（开发机构建镜像 → 传输到 71 `docker load` → 重启容器；不在 71 上改代码）  
关联：[调度模型总览](调度模型总览-2026-12-11.md) · [两级调度设计](两级调度设计-2026-12-11.md) · [多服务器模型级放置设计](superpowers/specs/2026-12-17-multi-server-placement-design.md) · [OCR/PADDLEOCR 中心多机接入改造要求](OCR-PADDLEOCR中心多机接入改造要求-2026-12-17.md) · [机器路由契约](contracts/ocr-paddleocr-routes.json)

> **2026-12-17 目标状态（用户已确认设计；生产 0.39.85 已部署任务 1–9；0.39.86（任务 10）与 0.39.87（Task 9b）已实现审查通过并推送、待部署；生产路由仍静态 `domain_targets`）**：本文中的 5555 外部直连、无中心业务路由等属于 0.39.82 及之前历史目标；**现行目标**改为中心命名空间 `/ocr/mineru/*` → 节点 MinerU 网关 `5555`，中心统一按 `(server_id,domain,model=mineru)` 放置并携带 `placement_id` 转发，MinerU/网关/Agent 需按外部契约完成 adopt、真实 GPU 绑定、对象注册、流式代理与旧直连退出。旧 5555 直连切换后退出，SSO/API Key，匿名 401，旧无 owner 数据仅管理员可见。0.39.82 不可变租约组规则已部署 50/70/71，0.39.83 起继续保留；0.39.86 已实现待部署，部署前生产仍为旧直连，不得宣称已上线。
>
> 本文是给对方改 `mineru-web` 的需求说明，**不是** Aster 的改动清单。
> Aster 侧不会直接 `docker stop/rm` 或杀掉 `mineru-web`；卸载模型必须由 MinerU 自己完成。

## 一、目标

OCR 作为 Aster 的一个域（`(server_id, OCR)`），要求：

1. **对外端口保持不变（0.39.82 及之前历史目标；0.39.83 目标改为中心命名空间 `/ocr/mineru/*` → 节点网关 5555）**：现有 `5555 → 7860` 曾继续可用，调用方式不变；
2. **新增一个只绑 `127.0.0.1` 的控制端口**，只给本机 Agent 用，不对外；
3. MinerU 提供**卸载模型 / 释放显存**的控制接口，供 OCR 域空闲时把卡让给 IMG/TTS/ASR（各域互斥、OCR 不共卡）。

## 二、网络与端口

| 用途 | 地址 | 是否对外 | 说明 |
|---|---|---|---|
| 现有 OCR 服务（0.39.82 及之前历史对外直连） | `0.0.0.0:5555 → 7860` | 历史保持现状 | 0.39.82 及之前曾不动、现有脚本继续直连；**0.39.83 目标**外部只经中心 `/ocr/mineru/*`（SSO/API Key，匿名 401），节点 5555 仅经 Agent 代理，旧直连切换后退出 |
| 新增控制口 | `127.0.0.1:5557 → 7861` | **否** | 只允许本机访问，只给 Agent 调用 |

要求：

- 控制口必须写死 `127.0.0.1` 绑定（docker 映射写 `127.0.0.1:5557:7861`），**不能** `0.0.0.0`；
- 不新增其它对外端口；
- 控制口不经过任何网关/反代，不加入 Aster 的对外代理端口列表。

docker-compose 修改示例：

```yaml
services:
  mineru-web:
    ports:
      - "5555:7860"                 # 0.39.82 及之前历史对外直连；0.39.83 目标改中心命名空间 /ocr/mineru/*
      - "127.0.0.1:5557:7861"       # 仅本机 Agent
    environment:
      - MINERU_CONTROL_TOKEN=${MINERU_CONTROL_TOKEN:?控制口令牌未设置}
```

> 控制口虽然只绑回环，仍要求带令牌校验：Agent 以 root 运行，回环端口也可能被其它本地进程访问。

## 三、控制接口（路径可按实现调整，字段名必须一致）

统一前缀 `/control`，JSON 请求/响应，令牌放 `X-Control-Token` 头（值来自环境变量 `MINERU_CONTROL_TOKEN`）。

### 1. `GET /control/health`

```json
{"ok": true, "model_loaded": true, "model": "mineru", "state": "loaded",
 "gpu_mem_mb": 16500, "active_requests": 0}
```

- `model_loaded` 必须是**真实状态**（engine/进程 + 显存核对），不能只读缓存标记；
- `state` 取值：`loaded` / `unloaded` / `loading` / `unloading` / `error`；
- 服务不可用时返回非 200 或 `ok:false`，不要假装健康。

### 2. `POST /control/unload`

```json
{"ok": true, "released": true, "gpu_mem_mb": 0}
```

要求：

- 卸载模型、释放显存，**容器本身保持运行**（不退出、不重启容器）；
- **同步语义**：返回 200 时应已完成释放，`/control/health.model_loaded=false`；
  若做不到同步，必须返回 `202 {"state":"unloading"}` 并在 `/control/health` 暴露 `state`，由 Agent 轮询到 `unloaded` 且显存释放；
- **不中途杀在途请求**：`active_requests > 0` 时等待归零或返回 `409 {"error":"busy"}`（二选一，需在文档写明），不得直接杀死；
- **幂等**：已卸载状态下再调用返回 200 `{"ok": true, "already": true}`；
- 卸载完成后 `nvidia-smi` 实测显存应低于预留阈值（建议 < 1 GiB）。

### 3. `POST /control/load`（可选，但推荐）

```json
{"ok": true, "loaded": true, "load_ms": 42000}
```

- 供 Agent 在 OCR 域拿到租约后按需加载；不实现也可以，由第一个业务请求触发加载；
- 加载失败要返回明确错误，不要挂住。

### 4. `GET /control/status`（可选）

模型、engine、显存、最近一次 load/unload 时间、错误信息。用于排障。

## 四、与 Aster 的配合方式

```text
中心（GPU 账本/租约）→ Agent（5578，root）
  → Agent 调用 http://127.0.0.1:5557/control/unload   （OCR 域空闲让卡）
  → Agent 调用 http://127.0.0.1:5557/control/load     （OCR 域拿到租约）
  → 业务请求仍走原有 5555
```

切换顺序（各域互斥）：

```text
OCR 停止接单 → 等在途 active=0 → POST /control/unload → 确认 unloaded 且显存已释放
  → 其它域加载 → 用完 → 回收 → OCR 需要时 POST /control/load（或首个请求触发）
```

Agent 只调用控制口，**不执行** `docker stop/rm mineru-web`，也不 `pkill` 容器内进程。

### 4.1 完整调用链（每一跳都写清楚）

```text
① 中心（50） → Agent（节点 5578，HTTP + X-Agent-Token）
   POST http://192.168.0.71:5578/agent/exec
   {"op": "ocr.unload"}
   注意：中心从不直接访问 5557，也不访问 5555（业务请求按域路由另走原有入口）。

② Agent（节点本机，root） → MinerU 控制口（只可能是 127.0.0.1）
   POST http://127.0.0.1:5557/control/unload
   X-Control-Token: <MINERU_CONTROL_TOKEN>
   Content-Type: application/json
   {}

③ MinerU 卸载模型、释放显存 → 返回
   200 {"ok": true, "released": true, "gpu_mem_mb": 0}

④ Agent 把结果原样回给中心
   200 {"ok": true, "released": true, "gpu_mem_mb": 0}
```

方向是单向的：**Agent 主动调 MinerU，MinerU 不需要回调 Agent、不需要注册、不需要知道
Center 地址**。MinerU 只负责在自己的回环端口上把模型状态和卸载动作暴露出来。

### 4.2 Agent 侧契约（Aster 将实现，供对方对齐字段）

| Agent op | Agent 行为 | MinerU 对应 |
|---|---|---|
| `ocr.status` | `GET /control/health`（2s 超时），返回 `model_loaded/state/gpu_mem_mb/active_requests`；连不上返回 `{"ok":false,"error":"control_unreachable"}` | `/control/health` |
| `ocr.unload` | `POST /control/unload`（连接 2s，等待最长 60s）；返回 MinerU 的 JSON；`409` 映射为 `{"ok":false,"error":"busy"}` | `/control/unload` |
| `ocr.load` | `POST /control/load`（连接 2s，等待最长 180s）；可选，未实现则返回 `unsupported` | `/control/load` |

- Agent 的地址常量：`IMAGEHUB_OCR_CONTROL_URL`，默认 `http://127.0.0.1:5557`；
  只接受**数字回环地址**（`127.0.0.1` / `::1`），`localhost`、域名、非回环一律拒绝（Agent 拒绝启动）；
- **令牌只发给已验证的对端**：Agent 先建 TCP 连接，按 (5557, 本端临时端口) 在
  `/proc/net/tcp{,6}` 找到**本次 accept 的 socket**，属主必须是 root（Docker 发布归 `docker-proxy`），
  确认后才写入 `X-Control-Token`。本机普通用户抢占/冒名监听拿不到令牌；
  查不到对端或 /proc 不可读时返回 `control_verify_unavailable`（fail-closed）；
- Agent 不跟随 3xx 重定向，响应体上限 1MB；
- 令牌：Agent 从 `/etc/imagehub/agent.env` 读 `MINERU_CONTROL_TOKEN`（0600，root），
  与容器用同一个值；令牌只在本机，不经中心、不下发；
- 5557 **不加入** Agent 的代理端口列表（`proxy_ports`），中心无法经 `/agent/proxy` 访问它；
- 状态上报：中心 `/api/servers` 轮询 Agent，Agent 调 `ocr.status` 拿 `model_loaded`，
  看板据此显示 OCR「已加载 / 已卸载 / 容器未运行」。

### 4.3 令牌与配置怎么落地

节点上一次性生成（不落库、不出节点）：

```bash
openssl rand -hex 32          # 得到 TOKEN
# Agent 侧：
echo 'MINERU_CONTROL_TOKEN=<TOKEN>' >> /etc/imagehub/agent.env
chmod 600 /etc/imagehub/agent.env
# MinerU 侧：写进 compose 的环境变量或 .env（同一值）
```

- `agent.env` 由 root 所有、0600；Agent 以 root 运行，只有它能读；
- compose 里的 `.env` 不要提交到仓库；
- 令牌轮换只需改这两处并重启 Agent 与容器，接口不变。

### 4.4 失败与超时约定

| 情况 | MinerU 行为 | Agent 回给中心 |
|---|---|---|
| 控制口没起 / 容器未运行 | 连接拒绝 | `{"ok":false,"error":"control_unreachable"}` |
| 监听者不是 root（端口被抢占） | — | `{"ok":false,"error":"control_untrusted"}`，不发送令牌 |
| 无法确认对端属主 | — | `{"ok":false,"error":"control_verify_unavailable"}`，不发送令牌 |
| 令牌不对 | `401 {"error":"unauthorized"}` | 原样透传（`ok:false`） |
| 有在途请求，按约定拒绝 | `409 {"error":"busy"}` | `{"ok":false,"error":"busy"}` |
| unload 完成但显存未降 | 不应发生；若发生返回 `ok:false` | 视为失败，OCR 域不放卡 |
| 加载失败 | `500 {"error":"..."}` | 原样透传，租约释放 |

### 4.5 MinerU 不需要做的事

- 不需要知道中心地址、不需要连 5578、不需要装 Agent；
- **历史（0.39.82 及之前直连方案）**不需要改对外 5555 的行为和路径；**0.39.83 目标**外部改走中心 `/ocr/mineru/*`，节点 5555 只经 Agent 代理，不再对外暴露；
- 不需要自己停容器来释放显存（由 `/control/unload` 完成，容器保持运行）。

## 五、验收清单（在 71 上执行；0.39.82 及之前历史直连验收）

```bash
# 1. 控制口只在本机可达
curl -s -H "X-Control-Token: $MINERU_CONTROL_TOKEN" http://127.0.0.1:5557/control/health
# 从 70 访问 71:5557 必须失败（Connection refused / timeout）
curl -s --max-time 3 http://192.168.0.71:5557/control/health ; echo "上一条必须失败"

# 2. 历史（0.39.82 及之前）对外端口不变；0.39.83 目标改验证中心 /ocr/mineru/* 入口
curl -s -o /dev/null -w '%{http_code}\n' http://192.168.0.71:5555/

# 3. 卸载前显存
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

# 4. 卸载
curl -s -X POST -H "X-Control-Token: $MINERU_CONTROL_TOKEN" http://127.0.0.1:5557/control/unload
curl -s -H "X-Control-Token: $MINERU_CONTROL_TOKEN" http://127.0.0.1:5557/control/health
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader    # 显存应已释放

# 5. 幂等
curl -s -X POST -H "X-Control-Token: $MINERU_CONTROL_TOKEN" http://127.0.0.1:5557/control/unload

# 6. 再加载（若实现了 /control/load）
curl -s -X POST -H "X-Control-Token: $MINERU_CONTROL_TOKEN" http://127.0.0.1:5557/control/load
```

验收通过标准：

- [ ] **历史（0.39.82 及之前直连验收）**5555 对外行为与改造前一致；0.39.83 目标改为中心 `/ocr/mineru/*`（SSO/API Key，匿名 401）与节点 5555 仅内部/Agent 代理；
- [ ] 5557 只在 127.0.0.1 可达，无令牌返回 401；
- [ ] unload 后 `model_loaded=false` 且显存实测已释放；
- [ ] 重复 unload 返回 200/幂等；
- [ ] 有在途请求时的行为符合第三节约定（等待或 409），不中断请求；
- [ ] 容器全程不退出（`docker ps` 仍能看到 mineru-web）。

## 六、改动边界

- 只改 MinerU 容器/镜像/启动脚本与其控制接口；
- **不要动** Aster 的 Agent、5555 之外的端口、71 上的模型目录；
- 改完后通知 Aster：控制口端口、令牌变量名、unload 是同步还是 202、忙碌时是等待还是 409；
- Aster 收到这些信息后再登记 Agent 操作（`ocr.load` / `ocr.unload`）并接入 OCR 域队列/租约。

---

## 七、MinerU 侧研究结论与待确认问题（2026-12-11）

> 本节是 MinerU 维护方的技术研究，**尚未改代码**。带 ❓ 的项请 Aster 回答后再实施。
>
> 实施方式按现有部署流程：**开发机构建镜像 → 传输到 71 `docker load` → 重启容器**，不在 71 上改代码。文档开头“在 71 上改”按此修正。

### 7.1 现状实测（71，2026-12-11）

- MinerU 3.4.5 + vLLM 0.21.0；vLLM 运行在独立子进程 `VLLM::EngineCore`。
- 71 实测 EngineCore 显存 **16492 MiB（≈16.1 GiB）**，与调度文档“约 16.5G”一致。
- `MINERU_VIRTUAL_VRAM_SIZE=6000` 在 3.4.5 中实际被当作“虚拟显存 6000GB”参与判断，最终落到 `gpu_memory_utilization=0.5`（24G×0.5+上下文≈16.5G），**不是 6GB 上限**。
- 3.4.5 已具备卸载/恢复能力：
  - `mineru.backend.vlm.vlm_analyze.ModelSingleton.shutdown()`：清空模型缓存并调用 `vllm_async_llm.shutdown()`，终止 EngineCore；
  - vLLM 0.21 `AsyncLLM` 支持 `sleep(level=1/2)` / `wake_up()`，可在不退出进程的情况下把权重/缓存移出 GPU；3090 属 CUDA，支持 sleep mode；
  - 4.x（4.4.4）同样有 `mineru.model.vlm.runtime.shutdown_cached_models()`，控制面契约可复用。
- **显存口径实测修正**：容器内 `/proc/<pid>/status` 的 `NSpid` 只显示容器 PID（如 131），而 NVML 报的是宿主 PID（如 66700），无法直接映射。改为在启动/加载完成时用 NVML 记录“最大的 GPU 进程”作为 EngineCore 指纹（OCR 整卡互斥，加载时它就是最大进程）；sleep 后同一 PID 继续读残留，shutdown 后 PID 消失归零。实测该最大进程为 16492 MiB，与 OCR 本体一致。
- 4.x 的默认显存预算与 3.4.5 不同：4.x 按“6GB 预算”计算 `gpu_memory_utilization`（24G 卡约 0.25）；若保留当前 `MINERU_VIRTUAL_VRAM_SIZE=6000`，会算成 6/6000→0.1，可能偏小。升级 4.x 时必须重新校准该变量。

### 7.2 推荐卸载方案

优先 **vLLM sleep/wake**，不可行再退回 **shutdown + 首次请求懒加载**：

| 方案 | unload 后 GPU | load 耗时 | 风险 |
|---|---|---|---|
| `sleep(level=1)` | 预计 0.5–1 GiB（CUDA 上下文） | 秒级 | 启动时需 `enable_sleep_mode=True`；需验证跨事件循环调用与残留量 |
| `shutdown()` + 重建 | 接近 0（EngineCore 退出） | 约 30–60s | 同进程重建 EngineCore 尚未在 71 验证 |

验收要求是卸载后 <1 GiB；sleep 方案若实测残留超阈值，就改用 shutdown 方案。

### 7.3 控制面实现要点（确认后实施）

- 独立 FastAPI/uvicorn 线程，容器内监听 `0.0.0.0:7861`；compose 只发布 `127.0.0.1:5557:7861`。**容器内不能绑 127.0.0.1**，否则 Docker 端口映射不通；宿主机侧仍是仅回环。
- `X-Control-Token` 校验 `MINERU_CONTROL_TOKEN`；未配置令牌时控制口拒绝启动（fail closed）。
- `active_requests` 在 `parse_pdf()` 唯一入口做全局计数（覆盖队列和同步 `/file_parse`），并额外统计 TaskManager 中 QUEUED 数量。
- `model_loaded`：引擎对象存在 + EngineCore 子进程存活 + NVML 实测显存高于阈值；sleep 状态用 `engine.is_sleeping()` 判定。
- `gpu_mem_mb`：实测容器内 `/proc/<pid>/status` 的 `NSpid` 只显示容器 PID，无法映射 NVML 的宿主 PID；改为在启动/加载完成时用 NVML 记录“最大的 GPU 进程”作为 EngineCore 指纹（OCR 整卡互斥，加载时它就是最大进程）。sleep 后同一 PID 继续读残留，shutdown 后 PID 消失归零，避免把其它域进程误认为 OCR。**不取整卡已用**。
- `unload`：置 drain 标志 → 拒绝新解析 → active/waiting 归零后 sleep 或 shutdown → 轮询显存到阈值以下再返回；幂等。**v0.10.1**：NVML 查询失败不再当成 0 MB；若 EngineCore 进程仍存在则返回失败（fail closed），不谎报 released。
- `load`：在主事件循环上 wake_up 或重新 preload，返回 `load_ms`。
- 首个业务请求若发现模型已卸载/睡眠，自动触发 load（见问题 4）。v0.10.1 提供 `MINERU_CONTROL_AUTO_LOAD`：默认 `1` 保持该兜底；设 `0` 为严格让卡，未加载期间业务请求失败，只接受带令牌的 `/control/load`。

### 7.4 Aster 答复（2026-12-11，已确认）

1. **gpu_mem_mb 口径**：按 **OCR 引擎进程自身占用**算（EngineCore PID），不取整卡已用；
   卸载验收的 <1GiB 同样只针对 OCR 进程。整卡层面由 Aster 中心/Agent 另外用
   `nvidia-smi` 核对空余显存后才把卡让给其它域（两层校验，分工明确）。
2. **忙碌策略**：接受 `409 {"error":"busy"}`。中心会先 drain（停止路由、等 `active_requests`
   和排队数归零）再调 unload；收到 409 视为“未释放”，不放卡、保留 OCR 租约并退避重试。
   不允许排队任务在 unload 后把模型重新拉起。
3. **sleep 残留**：**接受 <1GiB 残留**（用户决定）。优先 `sleep(level=1)`，唤醒秒级；
   实测若超过 1GiB，则降级用 `shutdown()`，必须 EngineCore 退出后再返回。
   `load` 要返回实际耗时（`load_ms`），中心按此设置等待上限。
4. **加载触发**：允许第一个业务请求自动 wake/load 兜底；但 Agent 在 OCR 域拿到租约后
   会先调 `/control/load` 再放行请求，自动加载只作为直连 5555 等旁路的保险。
   该请求可以等（最大不超过中心 OCR 队列超时），加载失败必须返回明确错误，不能挂死。
5. **控制口绑定**：确认。**宿主机**侧只发布 `127.0.0.1:5557:7861`；**容器内**进程监听
   `0.0.0.0:7861` 是允许且必要的（否则 Docker 映射不通）。5557 不进入 Agent 的代理端口表。
6. **令牌落地**：`MINERU_CONTROL_TOKEN` 由 **MinerU 维护方在 71 生成**并写入容器 `.env`；
   Aster 部署 OCR Agent 操作时，把**同一个值**加入 `/etc/imagehub/agent.env`（0600，root），
   该步会改 71 配置并重启 agent，部署前会单独取得用户确认。Aster 不把令牌上报中心、
   不写日志、不落库。建议 `openssl rand -hex 32`；轮换时两边同时改并各自重启。
7. **active_requests 定义**：正确——只统计正在解析的请求，不含排队；`/control/health`
   额外返回 `waiting_requests`（Agent 忽略，用于看板和 drain 判断）。
   busy 判定 = `active_requests > 0` 或 `waiting_requests > 0`。
8. **上线顺序**：**先 3.4.5 接入，4.x 后续**（用户决定）。控制面契约冻结，4.x 升级后
   按同一份验收清单复验；4.x 的 `MINERU_VIRTUAL_VRAM_SIZE` 重新校准由 MinerU 侧负责。

补充约定（实施时照做）：

- `/control/health` 必须快速返回（Agent 超时 2s），不得被模型加载/卸载阻塞；状态由
  后台事件循环维护、接口只读。
- 所有响应统一 `{"ok": false, "error": "<短码>"}`，`error` 用短码（`busy` /
  `unauthorized` / `control_unreachable` 之外的自定义码请在上线时告知）。
- `unload` 若同步完成控制在 60s 内就返回 200；否则返回 `202 {"state":"unloading"}`，
  Agent 轮询 health 到 `unloaded` 且显存低于阈值。
- `sleep` 需要引擎构造时 `enable_sleep_mode=True`，意味着改造后要重启一次容器才生效；
  这一次重启由 MinerU 维护方执行，Aster 不碰容器。
- 控制面先只做 `/control/health`、`/control/unload`、`/control/load` 三个接口即可；
  `/control/status` 可选。

### 7.5 端口冲突与实测端口（2026-12-11，已确认 5557）

- **71 的 5556 已被 `ragflow-server` 占用**（`0.0.0.0:5556->80/tcp`），MinerU 控制口无法绑定 5556。
- `5557` 当前空闲（调度文档中“UI 5557”已作废），MinerU 侧按 **宿主 `127.0.0.1:5557` → 容器 `7861`** 部署。
- ✅ **Aster 已确认**：Agent 的 `IMAGEHUB_OCR_CONTROL_URL` 默认改为 `http://127.0.0.1:5557`
  （agent 0.7.0 代码已同步：`ocr.status` / `ocr.unload` / `ocr.load` 三个 op，非回环地址拒绝启动；
  待部署）；不需要调整 `ragflow-server` 的端口映射。
- 其余契约不变：仅回环、`X-Control-Token`、health/unload/load 字段与语义均按 7.3/7.4。

### 7.6 Aster 待 MinerU 确认/实施的问题（2026-12-11）

1. **端口最终确认**：Agent 0.7.0 默认 `http://127.0.0.1:5557`；如果实测不能固定 5557，
   请在部署前告知，Agent 可用 `IMAGEHUB_OCR_CONTROL_URL` 覆盖（仍必须回环）。
2. **令牌怎么安全传递**：请生成后通过线下/安全渠道交给 Aster 运维，**不要写进本文档或聊天记录**；
   Aster 在部署时写入 71 的 `/etc/imagehub/agent.env`（0600）并重启 agent，需用户确认。
   建议 `openssl rand -hex 32`，生成后只出现在两处配置里。
3. **`/control/load` 是否实现**：不实现也可以，Agent 会返回 `unsupported`，中心退化为
   “首个业务请求自动加载”；请在上线时明确说明。
4. **`waiting_requests`**：health 是否已加？busy 判定是否为
   `active_requests > 0 或 waiting_requests > 0`？请按 7.4 第 7 条实现。
5. **unload 的同步/异步**：返回 200 还是 `202 unloading`？实测卸载耗时多少？
   若可能超过 60s 请提前说明，Agent 的等待上限需要一起调整。
6. **sleep 还是 shutdown**：最终选择哪个方案？sleep 实测残留多少 MiB（阈值 <1GiB）？
   若超阈值改用 shutdown，请同时给出重建 EngineCore 的实测加载时间。
7. **部署后请提供**（用于验收，不含令牌）：
   `ss -lntp | grep 5557` 与 `docker port mineru-web` 的输出，确认宿主侧只绑 `127.0.0.1`；
   `/control/health` 连续 10 次的响应时间（Agent 超时 2s，需稳定低于 2s）。
8. **3xx 不被接受**：Agent 不跟随重定向，控制口请直接返回 200/202/4xx/5xx，不要 301/302。
9. **时间点**：3.4.5 控制面上线时间、4.x 升级时间点，请在文档或群里给出，便于 Aster 安排
   OCR 域接入和复验。

### 7.6.1 MinerU 答复（2026-12-11）

1. **5557**：已固定，Agent 0.7.0 默认值可直接用；无需改 `ragflow-server`。
2. **令牌**：已生成在 71 的 `/opt/mineru/mineru_html/docker/.env`（0600 root）；通过线下安全渠道交给 Aster 运维，本文档和聊天不写令牌。
3. **`/control/load`**：已实现；返回 `load_ms`，实测 199–327ms。
4. **`waiting_requests`**：已实现；busy 判定 = `active_requests > 0` 或 `waiting_requests > 0`。
5. **unload 同步性**：实测 HTTP 200，约 0.82s；未出现 202。使用 sleep 方案。
6. **sleep/shutdown**：选 sleep；卸载后 732 MiB（<1 GiB）；load 约 0.2–0.3s，无需 shutdown。
7. **验收证据**：
   - `ss -lntp | grep 5557` → `LISTEN 127.0.0.1:5557`（docker-proxy）
   - `docker port mineru-web` → `7861/tcp -> 127.0.0.1:5557`；`7860/tcp -> 0.0.0.0:5555`
   - `/control/health` 连续 10 次：0.000258–0.000723s（全部 <1ms）
8. **3xx**：控制口不返回重定向；使用 200/202/401/409/500。
9. **时间点**：3.4.5 控制面 v0.10.1 于 2026-12-11 21:12 上线，21:14 升到 v0.10.2（端口/版本修正），22:10 升到 v0.10.3（waiting/queued 字段）；4.x 升级时间待定。

### 7.6.2 仍需确认/实施（MinerU 侧看到的问题）

1. **5555 入口的租约归属已由 7.8 明确**：Aster 在 71 部署 OCR 网关执行 acquire/release，MinerU 不接触中心/Agent 令牌。阶段二 MinerU 侧待办：
   - ✅ **v0.10.3 已实现** `GET /api/task/{id}` 的 `waiting/queued/queue_position`（PENDING/QUEUED → `waiting=true`；QUEUED 带 1-based FCFS 队列位置）；
   - 切换时关闭默认自动加载（`MINERU_CONTROL_AUTO_LOAD=0`）；
   - 配合把 5555 映射改为只绑回环（`127.0.0.1`），由 OCR 网关对外监听。
   历史阶段一（0.39.82 及之前）曾保持现状、无阻塞；0.39.83 目标按外部契约改为中心放置/adopt 与中心命名空间入口。
2. **5556 旧引用已清理**：控制口统一为 5557；本文档除 7.5 的端口冲突说明外，不再使用 5556。
3. **令牌交接与 Agent 部署**：令牌需线下交给 Aster 运维；Agent 0.7.0 写入 `/etc/imagehub/agent.env` 并重启，需用户确认。
4. **PP-OCRv6（5561）与 HPS（.70 GPU0）**：属于 Aster/调度归属问题，不是 MinerU 控制面阻塞项，等待 Aster 结论。

阶段二实施顺序：Aster OCR 网关 → MinerU 补 waiting 字段（✅ v0.10.3 已完成） + 关闭 auto-load + 5555 回环映射 → 联调验收。

### 7.7 Aster 实测记录（71，2026-12-11）

MinerU 控制面已在 71 上线（容器 `mineru-web`，Up healthy，宿主机 `127.0.0.1:5557->7861`）。

| 项 | 结果 |
|---|---|
| 端口绑定 | `ss -lntp`：`127.0.0.1:5557`（docker-proxy）；`docker port` 仅回环；从 19 访问 5557 拒绝（curl exit 7） |
| 业务口 5555 | 不受影响，`/` 返回 302 |
| 令牌 | 无需令牌/错误令牌均返回 401；令牌长度 64（`openssl rand -hex 32` 风格） |
| health | `{"ok":true,"model_loaded":true,"state":"loaded","gpu_mem_mb":11684,"active_requests":0,"waiting_requests":0}` |
| unload | HTTP 200，耗时 **0.82s**；`{"ok":true,"released":true,"gpu_mem_mb":732}`；`nvidia-smi` 整卡 12179→1233 MiB |
| 卸载后 health | `model_loaded=false`、`state=unloaded`、进程显存 732 MiB（**<1GiB，符合**） |
| 幂等 unload | HTTP 200 `{"ok":true,"already":true,"gpu_mem_mb":732}` |
| load | HTTP 200 `{"ok":true,"loaded":true,"load_ms":199}`，约 1s 恢复；health `model_loaded=true`，进程显存 11416 MiB；整卡 11917 MiB |
| 结论 | 7.3/7.4 的 health/unload/load 契约全部可用，sleep 方案满足 <1GiB；Agent 0.7.0 的 `ocr.*` 可直接对接（待部署 Agent 后复验） |

备注：71 实测 EngineCore 显存约 11.4–11.7 GiB，低于早期文档写的 16.5G；调度按实测值记账即可。
`gpu_mem_mb` 口径确认是 OCR 引擎进程自身（卸载后 732 MiB 为 CUDA 上下文），符合 7.4 第 1 条。

### 7.8 阶段二：5555 入口的租约由谁执行（Aster 决定，2026-12-11；0.39.82 及之前历史方案，0.39.83 目标改为中心命名空间/adopt）

**历史结论：由 Aster 在 71 上部署的「OCR 域网关」执行 acquire/release；MinerU 容器不接触中心，
也不持有 Agent/中心令牌。** 0.39.83 目标改为中心放置并携带 `placement_id`，网关向中心 adopt，不得本地 acquire(default)；外部入口改为中心 `/ocr/mineru/*`。

- **历史（0.39.82 及之前）**对外入口不变：客户端仍然只认 `192.168.0.71:5555`，三个业务接口不变；0.39.83 目标旧直连切换后退出；
- 监听归属调整：**5555 改由 OCR 网关监听**（绑定 `192.168.0.71:5555`，或网关直接绑
  `0.0.0.0:5555`）；MinerU 容器的映射从 `0.0.0.0:5555` 改为**只绑回环**
  （`127.0.0.1:5555:7860`，或改用 `127.0.0.1:7860` 由网关转发），宿主机上不再对外暴露；
- 请求流程（网关负责，MinerU 只做业务）：

```text
UI → 71:5555（OCR 网关）
  → 网关向中心申请租约（(71, OCR)）
      ├─ 拿到 → Agent /control/load → 转发到 MinerU 回环端口 → 处理 → 返回
      └─ 没拿到 → 请求保持 waiting（不失败、不 load、不返回 409/503）
  → 结束时 release；空闲 TTL 到期由中心/Agent unload（容器不退出）
```

- MinerU 需要配合的两点：
  1. `/api/task/{id}` 的 **waiting/queued 字段**（等待中任务保持可查询，含队列位置）；
  2. **关闭默认自动加载**（`MINERU_CONTROL_AUTO_LOAD=0` 或等价开关），加载改由网关在
     拿到租约后调用 `/control/load`；否则无租约的请求会把模型拉起，绕过中心调度。
- **历史阶段一（0.39.82 及之前，0.39.83 删除直连目标）**：控制面保持现状，UI 曾继续直连 5555，行为不变；阶段二等上述网关与 waiting 字段就绪后再切换，切换前 UI 不需要改。**0.39.83 目标**改为中心命名空间 `/ocr/mineru/*` 与中心 placement/adopt，旧 5555 直连在切换后退出，详见[外部契约](OCR-PADDLEOCR中心多机接入改造要求-2026-12-17.md)。
- **网关实现（Aster 侧，已完成代码）**：`ocr_gateway.py`（v0.3.2，纯标准库）
  - `OCR_GATEWAY_MODE=cluster`：请求先 `POST /api/cluster/lease/acquire`（节点令牌，
    `server_id` 由令牌决定），拿到租约后经本机 Agent `ocr.load`，再转发；
    等待超时返回 `504 queue_timeout`；空闲 `IDLE_GRACE` 后 `ocr.unload` 并释放租约；
  - `local` 模式：只转发（阶段一联调）；
  - 配置样例 `tools/ocr-gateway.env.example`，systemd 单元 `tools/ocr-gateway.service`，
    部署到 `/opt/Aster/ocr-gateway/ocr_gateway.py` + `/etc/imagehub/ocr-gateway.env`；
  - 中心新增节点租约接口 `POST /api/cluster/lease/{acquire,release,renew}`，
    用 Agent 令牌认证并按 server_id 隔离，节点不能操作别的服务器的租约。

---

## 八、PaddleOCR UI（调用方）

PaddleOCR UI（08）的接入要求已拆分为独立文档：
**[PaddleOCR UI 接入要求](PaddleOCR-UI接入要求-2026-12-11.md)**。

**历史（0.39.82 及之前）**：UI 继续只调 `71:5555` 三个业务接口，租约/排队/加载/卸载由 OCR 域内部完成；UI 不接 Agent、不碰 `127.0.0.1:5557` 控制口、不持有控制口令牌。**0.39.83 目标**：外部调用统一改走中心命名空间 `/ocr/mineru/*`（SSO/API Key），旧 5555 直连切换后退出；详见[外部契约](OCR-PADDLEOCR中心多机接入改造要求-2026-12-17.md)。

---

## 九、4.4.4 升级后的待确认项（2026-12-12）

MinerU 已切到 `mineru-web:1.0.0`（MinerU 4.4.4 + vLLM 0.30），直连 `127.0.0.1:7860`
的加载/解析/卸载/wake 均已验收通过。

待 Aster 确认：经 5555 的 `POST /file_parse` 目前不会触发租约/加载（网关进程未设置
`OCR_GATEWAY_PATHS`，默认只覆盖 `/api/upload_with_progress,/api/queue/start`）。
详细现象与请求见 [OCR 网关文档](OCR网关-2026-12-11.md) 末尾
“2026-12-12 02:00 MinerU 侧”条目。



**Aster 答复（2026-12-12 02:30）**

- `/file_parse` **是**工作路径，已在 `OCR_GATEWAY_PATHS` 里（进程环境可查），保持 gated；
- 经 5555 卡住的原因不是白名单，而是 `mineru-web` 处于 `Exited (137)`：
  `ocr.status` → `control_unreachable`，网关在读取请求体前返回 503；
- 网关 **0.3.2** 已部署：错误前 drain 请求体（≤512MB），不再让客户端半截上传卡住；
  控制面连续不可达 3 次（约 15s）自动释放僵尸租约；
- 请 MinerU 侧把 `mineru-web` 恢复并保持运行；恢复后经 5555 的 `/file_parse`
  会自动 acquire + load（AUTO_LOAD=0 不变，加载由网关调 `/control/load`）。
