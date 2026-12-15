# P1 Qwen TTS 双重准入修复实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 消除 Qwen 经 tts_multi 代理回调 BFF 时的第二次队列准入/租约申请，同时保留 TTS 资源生命周期与鉴权。

**Architecture:** 代理 worker 使用已有节点令牌并增加 `X-TTS-Gateway-Dispatched: 1`。BFF 仅在 node 角色且节点令牌匹配时识别该标记；`_tts_generation` 对该路径跳过 `_admit("tts")` 和 `_tts_lease_acquire`，仍执行 `_tts_begin_request`/`_tts_end_request`。普通外部请求不变。

**Tech Stack:** Python 3.12、FastAPI、pytest。

**Spec:** `docs/GPU卡池多机调度方案-2026-12-14.md` P1 前专项；关联 `docs/两级调度设计-2026-12-12.md` 不存在则以 `docs/两级调度设计-2026-12-11.md` 为准。

## Global Constraints

- 只允许同一节点回环来源、有效 `X-Node-Token` + 独立 `TTS_GATEWAY_KEY` + `X-TTS-Gateway-Dispatched: 1` 使用快速路径。
- 中心和 Agent 必须剥离客户端同名伪造头；快速路径仍保留租约 acquire/put，只跳过重复 `_admit`。
- 不改变 speak/design/clone/adapter 的参数、响应或入库语义。
- 不改 Agent、不改中心路由、不动其它程序。
- 测试先行、独立审查、push、维护窗口部署、更新 NOTICE/docs。

## Review Focus

- 代理 speak/clone/design/adapter 四类回调都必须走同一判定。
- 错误令牌/缺少节点角色不能触发快速路径。
- `_tts_begin_request` 失败仍释放 pending，不泄漏 worker 状态。
- 普通 `_tts_generation` 仍保持原 `_admit` + 租约顺序。

---

### Task 1: 可信网关回调跳过二次准入

**Files:**
- Modify: `app.py`（判定函数、`_tts_generation` 参数、speak/clone/design/adapter 调用点）
- Modify: `tts_multi/workers/qwen3_tts_proxy_worker.py`（按实际回调携带独立网关凭据与 dispatch 标记）
- Modify: `agent.py`（剥离客户端节点/dispatch 头，版本 0.7.3，离线签名）
- Create: `tests/test_tts_gateway_double_admission.py`
- Modify: `NOTICE`、`README.md`、`docs/GPU卡池多机调度方案-2026-12-14.md`、`docs/两级调度设计-2026-12-11.md`、`docs/INDEX.md`

**Interfaces:**
- Produces: `_tts_gateway_dispatched(request) -> bool`。
- `_tts_generation(call, weight=1, gateway_dispatched=False)`：True 时跳过重复 `_admit`，仍调用 `_tts_lease_acquire`/`_tts_lease_put` 与 begin/end；False 保持现状。
- 代理仅在 speak/design/clone/adapter 实际回调携带 `X-TTS-Gateway-Key` 与 dispatch 标记。

- [ ] **Step 1: 写失败测试**

覆盖普通路径仍入队/申请租约；可信代理路径不重复入队/申请租约但 begin/end 各一次；伪造头/错误 token 不得快速路径；代理请求头包含标记。

- [ ] **Step 2: 运行 RED**

Run: `python3 -m pytest -q tests/test_tts_gateway_double_admission.py`
Expected: 因判定/参数/标记不存在而失败。

- [ ] **Step 3: 最小实现**

修改上述文件，所有代理回调统一使用同一判定，不改变其它业务路径。

- [ ] **Step 4: 运行 GREEN 与回归**

Run: `python3 -m pytest -q tests/test_tts_gateway_double_admission.py tests/test_tts_bff.py tests/test_tts_arbiter.py tests/test_tts_gateway_passthrough.py`
Expected: 新测试通过，完整 pytest 失败集合不增加。

- [ ] **Step 5: 审查、提交、push、部署**

独立审查安全边界与生命周期；版本 0.39.70；更新 NOTICE/README/方案/两级/INDEX；维护窗口 50→71→70 部署并验证。
