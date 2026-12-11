# TTS 多模型调度逻辑

> 术语与层级（中心 / 服务器 / 域 / GPU）见 `docs/调度模型总览-2026-12-11.md`；
> 域内统一规则见 `docs/多域调度规则-2026-12-10.md`。
>
> TTS 模型 worker 加载最多 2 路并行（`TTS_LOAD_PARALLEL`，默认 2）；失败继续，至少一个 worker 可用即返回成功。
>
> **迁移期兜底**：TTS 加载前会调用 ASR 网关 `/api/unload` 释放 ASR；ASR 加载前也会卸载 TTS。
> 这是旧的跨域让路逻辑，最终由中心租约取代（见调度模型总览第九节）。

> 网关：`http://192.168.0.70:5576`
> 本文描述 TTS worker 的加载、切换、排队、兜底逻辑
> **v1.9.57 起：与 ImageHub 图像调度使用同一个 `queue_sched.py`（号牌队列）**

## 1. 基本模型

- 网关管理：`qwen3-tts`、`cosyvoice3`、`indextts2`、`indextts2-5`、`breeze-tts`、`fish-s2-pro`、`gpt-sovits`、`voxcpm2`、`moss`、`moss-vg`、`moss15` / `8b`
- 每个模型按 `settings.json` 的 `tts_models` 配置：勾选 GPU + 每卡 worker 数；
  **总实例 = 勾选卡数 × 每卡 worker**，按卡均分，每个实例独占一张卡
- audio.cpp 系列（moss15 各版本）每卡固定 1 个实例；Qwen3-TTS 由 BFF 托管，代理转发
- 一张 24G 卡同一时间只能驻留一个大模型，切换 = 卸载旧的 + 加载新的

## 2. 显存需求（预留值）

| 模型 | 预留显存 | 说明 |
|---|---:|---|
| cosyvoice3 | 6G | 实测 3.9G |
| indextts2 | 11G | 实测 8.1G |
| moss | 16G | 实测 13.4G，长文本峰值 22G |
| moss-vg | 17G | 实测 15.3G |
| voxcpm2 | 9G | 实测 5.4~6.0G，2 个/卡 |

加载前先无条件让图像后端让路（跨域互斥，见 §3.1），再按 `WORKER_MEM`（单 worker 实测占用）
按卡聚合计检查空闲显存，不足时最多等 120s。

## 3. 请求调度（与 ImageHub 同一 queue_sched）

`speak` / `design` / `train` / 预热 `/api/load` 统一走 `queue_sched.Scheduler`，
规则与 ImageHub 图像调度完全一致：

- **拿号牌**：每个请求 `submit(target)` 拿一张 Ticket（seq 递增），进入**按目标分开的队列**，
  阻塞等待唯一调度线程统一放行；active 由调度器 admit/release 维护
- **严格优先（可插队）**：当前已加载目标的请求优先放行，允许饿死，不设老化
- **切换条件**：当前目标 `active=0` **且 `waiting=0`** 才交出去——
  同模型还有请求排着就先做完，不会中途被切走
- **多数派选目标**：当前目标彻底空闲后，选**等待人数最多**的目标（平票取队首最早），
  同目标请求攒成一批做完再切
- **防抖可取消**：切换前等 `switch_debounce_ms`，窗口内当前目标来了请求则**取消切换**；
  防抖结束后重新统计多数派再决定
- **并发 = 总实例数**（`_target_concurrency` = `len(_pool(target))` = 勾选卡数 × 每卡 worker）
- **派活「谁空谁接」**：`_pick_worker` 读各 worker `/health` 的 `active`（含已派入、
  在 worker 锁里排队的请求），优先选空闲（active=0）的已加载 worker；全忙选 active 最少、
  平票轮询。避免新请求塞进正在跑长任务的 worker，而其它 worker 空转
- **hot 只读内存**：`hot_fn` 返回网关内存态 `_resident["model"]`，不做网络探测；
  加载成功/卸载时更新；快照为空时由后台 `_reconcile_loop` 每 2s 扫 worker 健康校正

参数直接读 ImageHub `settings.json`：

| 设置 | 默认 | 行为 |
|---|---|---|
| `queue_limit` | 500 | 全局等待票超过上限 → **429** |
| `queue_timeout` | 600s | 拿票等待超时 → **504** |
| `switch_debounce_ms` | 300ms | 切换前防抖窗口（可取消） |

### 3.1 admit 之后的资源确保（`_service_ready`）

调度器决定「何时切」，`_service_ready` 负责「确保目标已加载」：

```python
def _service_ready(model):
    if _loaded_workers(model):            # 已加载 → 直接复用（毫秒级）
        _resident["model"] = model
        return True
    with _with_switch_locks(model):       # GPU 锁（180s），同目标并发 admit 时串行加载
        if _loaded_workers(model):        # 二次检查：等锁期间别人已加载好
            _resident["model"] = model
            return True
        卸载其他模型（hard kill）          # 调度器保证此时其他目标无在途请求
        # 逐卡门控：每卡 k 个实例，需求 = k × WORKER_MEM + 2G
        checks = 按 worker 所在卡聚合
        逐卡等显存 ≥ 需求（总时限 120s）
        return _ensure_model(model)       # 启动 worker + /load
```

要点：

- 切换只发生在调度线程决策之后，**不存在多个请求各自判断空闲后抢锁互杀在途推理**（v1.9.56 及之前的缺陷）
- 同目标并发 admit（并发数 >1）时，加载靠 GPU 锁 + 二次检查保证只加载一次
- 加载/卸载期间该目标持有 active，其他目标的切换决策会等它完成

### 3.2 失败码

| 状态 | 含义 |
|---|---|
| 429 | 排队已满（`queue_limit`，QueueFull 异常处理器） |
| 504 | 拿票等待超时（`queue_timeout`，QueueTimeout 异常处理器） |
| 503 | 显存不足、worker 启动/加载失败、状态未知 |
| 501 | 模型不支持设计且未配置可用兜底 |

### 3.3 队列观测

```bash
curl -s -H "X-Api-Key: $KEY" http://192.168.0.70:5576/api/queue
```

返回 `_sched.snapshot()`：`current`（当前目标）、`hot`（已加载目标）、
`waiting`/`limit`、各目标 `active/waiting/concurrency/oldest_wait_s`、防抖剩余 ms。

## 4. 语音设计兜底：进队列之前归一化目标

设计接口 `/api/voices/design` 支持以下模型（白名单，与代码一致）：

```python
DESIGN_CAPABLE = {"cosyvoice3", "moss-vg", "qwen3-tts", "breeze-tts", "voxcpm2"}
```

**目标归一化发生在 `submit` 拿票之前**：

| 外部请求 | 归一化后的调度目标 |
|---|---|
| speak，model=X | X |
| design，model∈DESIGN_CAPABLE | 自己（失败后可兜底到另一个设计模型，重新拿票） |
| design，model∉DESIGN_CAPABLE（indextts2 / indextts2-5 / fish-s2-pro / gpt-sovits / moss 系列） | **直接 = `tts_fallback`**（不加载自身） |

效果：

- IndexTTS2 / MOSS-TTS 的设计请求**全程不触碰自己的 worker**，直接以兜底模型身份排队
- 该请求与兜底模型的 speak/design **同队攒批**：兜底已加载则插队立即服务；
  未加载则等当前目标做完后统一切换
- 兜底未配置或不是设计模型 → 直接 **501**，不做无谓切换
- 响应头 `X-Model-Used` 标注实际使用的模型，`X-Model-Requested` 标注请求的模型

## 5. 已知限制

- **串行交替调用仍会来回切换**：外部程序「一句 moss 合成、一句 moss 设计」严格串行时，
  每个请求到达时系统里只有它一张票，多数派永远是它自己，照常切换。
  队列攒批只对**并发/批量**到达有效；且 moss(13.4G)+moss-vg(15.3G)=28.7G > 24G，
  单卡物理上无法共存。调用方应把设计请求集中批量发送。
- 卸载策略仍是「切换时卸载其他所有模型」（跨 GPU 也卸），多卡常驻需另改。

## 6. 克隆与预热

| 接口 | 是否加载模型 |
|---|---|
| `/api/voices/clone` | ❌ 只保存参考音频，worker 进程存活即可（不拿票） |
| `/api/load`（网关，管理员） | ✅ 拿票排队后加载 |
| `/api/tts/preload`（ImageHub） | 管理员预热，经网关 `/api/load` |
| `/api/models/preload`（ImageHub） | 图像模型预热（ComfyUI-only 走 ensure_comfy） |

## 7. 切换锁

- 按 GPU 粒度加锁，覆盖目标模型 + 可能被卸载模型的全部 GPU
- 按 GPU 编号排序获取，避免死锁
- 锁获取超时 180s
- 已加载模型走快速路径，不拿锁

## 8. 相关文件

| 文件 | 作用 |
|---|---|
| `queue_sched.py` | **统一入队调度器**（号牌、多数派、防抖可取消），与 ImageHub 共用 |
| `tts_multi/gateway.py` | 网关：目标归一化、admit、`_service_ready`、锁、兜底 |
| `tts_multi/workers/*.py` | 各模型 worker：speak/design/clone/health（health 含 loaded/active） |
| `settings.json` | 调度参数、模型配置、兜底模型 |
