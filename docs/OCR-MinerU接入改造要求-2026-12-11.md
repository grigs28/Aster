# OCR（MinerU / mineru-web）接入改造要求

日期：2026-12-11  
提出方：Aster（中心 50 / Agent 5578）  
执行方：MinerU 容器维护者（在 71 上改，改完后 Aster 再接入）  
关联：[调度模型总览](调度模型总览-2026-12-11.md) · [两级调度设计](两级调度设计-2026-12-11.md)

> 本文是给对方改 `mineru-web` 的需求说明，**不是** Aster 的改动清单。
> Aster 侧不会直接 `docker stop/rm` 或杀掉 `mineru-web`；卸载模型必须由 MinerU 自己完成。

## 一、目标

OCR 作为 Aster 的一个域（`(server_id, OCR)`），要求：

1. **对外端口保持不变**：现有 `5555 → 7860` 继续可用，调用方式不变；
2. **新增一个只绑 `127.0.0.1` 的控制端口**，只给本机 Agent 用，不对外；
3. MinerU 提供**卸载模型 / 释放显存**的控制接口，供 OCR 域空闲时把卡让给 IMG/TTS/ASR（各域互斥、OCR 不共卡）。

## 二、网络与端口

| 用途 | 地址 | 是否对外 | 说明 |
|---|---|---|---|
| 现有 OCR 服务 | `0.0.0.0:5555 → 7860` | 保持现状 | 不动，现有客户端/脚本继续可用 |
| 新增控制口 | `127.0.0.1:5556 → 7861` | **否** | 只允许本机访问，只给 Agent 调用 |

要求：

- 控制口必须写死 `127.0.0.1` 绑定（docker 映射写 `127.0.0.1:5556:7861`），**不能** `0.0.0.0`；
- 不新增其它对外端口；
- 控制口不经过任何网关/反代，不加入 Aster 的对外代理端口列表。

docker-compose 修改示例：

```yaml
services:
  mineru-web:
    ports:
      - "5555:7860"                 # 对外，保持不变
      - "127.0.0.1:5556:7861"       # 仅本机 Agent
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
  → Agent 调用 http://127.0.0.1:5556/control/unload   （OCR 域空闲让卡）
  → Agent 调用 http://127.0.0.1:5556/control/load     （OCR 域拿到租约）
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
   注意：中心从不直接访问 5556，也不访问 5555（业务请求按域路由另走原有入口）。

② Agent（节点本机，root） → MinerU 控制口（只可能是 127.0.0.1）
   POST http://127.0.0.1:5556/control/unload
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

- Agent 的地址常量：`IMAGEHUB_OCR_CONTROL_URL`，默认 `http://127.0.0.1:5556`；
  若配置成非回环地址，Agent 拒绝启动（防止控制口被误配成对外地址）；
- Agent 不跟随 3xx 重定向，响应体上限 1MB；
- 令牌：Agent 从 `/etc/imagehub/agent.env` 读 `MINERU_CONTROL_TOKEN`（0600，root），
  与容器用同一个值；令牌只在本机，不经中心、不下发；
- 5556 **不加入** Agent 的代理端口列表（`proxy_ports`），中心无法经 `/agent/proxy` 访问它；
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
| 令牌不对 | `401 {"error":"unauthorized"}` | 原样透传（`ok:false`） |
| 有在途请求，按约定拒绝 | `409 {"error":"busy"}` | `{"ok":false,"error":"busy"}` |
| unload 完成但显存未降 | 不应发生；若发生返回 `ok:false` | 视为失败，OCR 域不放卡 |
| 加载失败 | `500 {"error":"..."}` | 原样透传，租约释放 |

### 4.5 MinerU 不需要做的事

- 不需要知道中心地址、不需要连 5578、不需要装 Agent；
- 不需要改对外 5555 的行为和路径；
- 不需要自己停容器来释放显存（由 `/control/unload` 完成，容器保持运行）。

## 五、验收清单（在 71 上执行）

```bash
# 1. 控制口只在本机可达
curl -s -H "X-Control-Token: $MINERU_CONTROL_TOKEN" http://127.0.0.1:5556/control/health
# 从 70 访问 71:5556 必须失败（Connection refused / timeout）
curl -s --max-time 3 http://192.168.0.71:5556/control/health ; echo "上一条必须失败"

# 2. 对外端口不变
curl -s -o /dev/null -w '%{http_code}\n' http://192.168.0.71:5555/

# 3. 卸载前显存
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

# 4. 卸载
curl -s -X POST -H "X-Control-Token: $MINERU_CONTROL_TOKEN" http://127.0.0.1:5556/control/unload
curl -s -H "X-Control-Token: $MINERU_CONTROL_TOKEN" http://127.0.0.1:5556/control/health
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader    # 显存应已释放

# 5. 幂等
curl -s -X POST -H "X-Control-Token: $MINERU_CONTROL_TOKEN" http://127.0.0.1:5556/control/unload

# 6. 再加载（若实现了 /control/load）
curl -s -X POST -H "X-Control-Token: $MINERU_CONTROL_TOKEN" http://127.0.0.1:5556/control/load
```

验收通过标准：

- [ ] 5555 对外行为与改造前一致；
- [ ] 5556 只在 127.0.0.1 可达，无令牌返回 401；
- [ ] unload 后 `model_loaded=false` 且显存实测已释放；
- [ ] 重复 unload 返回 200/幂等；
- [ ] 有在途请求时的行为符合第三节约定（等待或 409），不中断请求；
- [ ] 容器全程不退出（`docker ps` 仍能看到 mineru-web）。

## 六、改动边界

- 只改 MinerU 容器/镜像/启动脚本与其控制接口；
- **不要动** Aster 的 Agent、5555 之外的端口、71 上的模型目录；
- 改完后通知 Aster：控制口端口、令牌变量名、unload 是同步还是 202、忙碌时是等待还是 409；
- Aster 收到这些信息后再登记 Agent 操作（`ocr.load` / `ocr.unload`）并接入 OCR 域队列/租约。
