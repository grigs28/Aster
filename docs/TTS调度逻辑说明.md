# TTS 多模型调度逻辑

> 网关：`http://192.168.0.70:5576`
> 本文描述 TTS worker 的加载、切换、排队、兜底逻辑（与 ImageHub 图像调度对齐）

## 1. 基本模型

- 网关管理 4 个模型：`cosyvoice3`、`indextts2`、`moss`、`moss-vg`
- 每个模型可按 `settings.json` 的 `tts_models` 配置多个 worker（卡组 + worker 数）
- 一张 24G 卡同一时间只能驻留一个大模型，切换 = 卸载旧的 + 加载新的

## 2. 显存需求（预留值）

| 模型 | 预留显存 | 说明 |
|---|---:|---|
| cosyvoice3 | 6G | 实测 3.9G |
| indextts2 | 11G | 实测 8.1G |
| moss | 16G | 实测 13.4G，长文本峰值 22G |
| moss-vg | 17G | 实测 15.3G |

加载前按此值检查空闲显存，不足则卸载其他模型。

## 3. 请求调度（对齐 ImageHub）

参数直接读 ImageHub `settings.json`：

| 设置 | 默认 | 行为 |
|---|---|---|
| `queue_limit` | 500 | 等待中的切换请求超过上限 → **429** |
| `queue_timeout` | 600s | 等待其他模型任务结束超时 → **504** |
| `switch_debounce_ms` | 300ms | 目标空闲后等待，避免抖动 |

### 3.1 可插队（已加载优先）

```
请求模型 X
  └─ X 已加载（worker health.loaded=true）
        └─ 立即服务，不卸载、不加载
```

### 3.2 换模型：等当前跑完

```
X 未加载
  ├─ 轮询其他 worker 的 health.active，直到全部为 0
  │    └─ 不打断正在跑的合成/设计（长文本跑几分钟就等几分钟）
  ├─ 超过 queue_timeout（600s）仍未空闲 → 504
  ├─ 防抖 switch_debounce_ms
  ├─ 获取切换锁（超时 180s，覆盖模型加载时长）
  ├─ 卸载其他驻留模型（杀 worker 进程，保证显存回收）
  ├─ 查空闲显存 ≥ 预留值（120s 内轮询等待释放）
  └─ 加载 X → 服务
```

### 3.3 调度执行细节

每次 `speak` / `design` 都先调用 `_switch_model(model)`：

```python
def _switch_model(model):
    if _loaded_workers(model):        # 已加载？
        return "ok"                   # → 直接服务（毫秒级，插队）
    limit, timeout, debounce = _sched_params()
    with _waiting_lock:
        if _waiting["n"] >= limit:    # queue_limit=500
            return "full"             # → 429
        _waiting["n"] += 1
    try:
        if not _wait_idle(model, timeout):   # queue_timeout=600s
            return "timeout"                 # → 504
        if debounce > 0:                     # switch_debounce_ms=300
            time.sleep(debounce / 1000)
        with _with_switch_locks(model):      # GPU 锁，180s 超时
            if _loaded_workers(model):       # 二次检查
                return "ok"
            if _free_mem_for(gpus) is None:
                return "fail"                # 显存未知，不清 GPU
            卸载其他模型（hard kill）
            _wait_free_for(gpus, need, 120)  # 等显存 ≥ 预留值
            return "ok" if _ensure_model(model) else "fail"
    finally:
        with _waiting_lock:
            _waiting["n"] -= 1
```

要点：

- **排队只发生在“需要切换”的请求**；已加载模型的请求不排队、不等 active
- `_wait_idle` 每秒轮询其他 worker 的 `health.active`，归零才继续（不打断长文本）
- 等锁期间二次检查 `_loaded_workers`，别人已加载好就直接复用
- `_waiting` 计数受 `queue_limit` 约束，超限 429

### 3.4 失败码

| 状态 | 含义 |
|---|---|
| 429 | 排队已满（`queue_limit`） |
| 504 | 排队超时（`queue_timeout`，等其他模型任务结束） |
| 503 | 显存不足、worker 启动/加载失败、状态未知 |
| 501 | 模型不支持该操作（如设计） |

## 4. 语音设计兜底

设计接口 `/api/voices/design` 只支持 `cosyvoice3` 和 `moss-vg`（白名单）。

```python
DESIGN_CAPABLE = {"cosyvoice3", "moss-vg"}
```

请求其他模型（`indextts2`、`moss`）时：

```
设计请求 model=moss（不支持设计）
  │
  ├─ 不加载 moss
  ├─ 兜底模型（tts_fallback）已加载？→ 是 → 直接用它设计
  └─ 未加载
        ├─ 卸载当前驻留模型
        ├─ 检查显存
        └─ 加载兜底 → 设计
```

- 响应头 `X-Model-Used` 标注实际使用的模型
- 响应头 `X-Model-Requested` 标注请求的模型
- 兜底加载为单飞（Condition），并发请求等待而不是重复加载

## 5. 克隆与预热

| 接口 | 是否加载模型 |
|---|---|
| `/api/voices/clone` | ❌ 只保存参考音频，worker 进程存活即可 |
| `/api/tts/preload`（ImageHub） | 管理员预热，触发加载 |
| `/api/models/preload`（ImageHub） | 图像模型预热（ComfyUI-only 走 ensure_comfy） |

## 6. 切换锁

- 按 GPU 粒度加锁，覆盖目标模型 + 可能被卸载模型的全部 GPU
- 按 GPU 编号排序获取，避免死锁
- 锁获取超时 180s
- 已加载模型走快速路径，不拿锁

## 7. 相关文件

| 文件 | 作用 |
|---|---|
| `tts_multi/gateway.py` | 网关：调度、锁、兜底、排队 |
| `tts_multi/workers/*.py` | 各模型 worker：speak/design/clone/health（health 含 loaded/active） |
| `settings.json` | 调度参数、模型配置、兜底模型 |
