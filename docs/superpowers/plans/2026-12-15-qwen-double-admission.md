# P1 Qwen TTS 双重准入修复实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 消除 Qwen 经 tts_multi 代理回调 BFF 时的第二次队列准入，同时保留中心租约、TTS 资源生命周期与鉴权。

**Architecture:** 代理 worker 使用节点令牌、独立 `TTS_GATEWAY_KEY` 和 `X-TTS-Gateway-Dispatched: 1`。BFF 仅在 node 角色、回环来源、节点令牌、独立网关凭据和标记全部匹配时识别可信回调；`_tts_generation` 对该路径只跳过重复 `_admit`，仍执行 `_tts_lease_acquire`/`_tts_lease_put` 与 `_tts_begin_request`/`_tts_end_request`。中心和 Agent 在不可信转发边界剥离伪造头；普通外部请求不变。

**Tech Stack:** Python 3.12、FastAPI、pytest。

**Spec:** `docs/GPU卡池多机调度方案-2026-12-14.md` P1 前专项；关联 `docs/两级调度设计-2026-12-11.md`。

## Global Constraints

- 只允许同一节点回环来源、有效 `X-Node-Token` + 独立 `TTS_GATEWAY_KEY` + `X-TTS-Gateway-Dispatched: 1` 使用快速路径。
- 中心和 Agent 必须剥离客户端同名伪造头；快速路径仍保留租约 acquire/put，只跳过重复 `_admit`。
- 不改变 speak/design/clone/adapter 的参数、响应或入库语义。
- Agent 只允许本次请求头信任边界修复；版本升 0.7.3，必须离线签名、中心公钥验签后发布，不改变既有签名发布规则。
- 不改其它域路由、不动无关程序。
- 测试先行、独立审查、push、维护窗口部署、更新 NOTICE/docs。

## Review Focus

- 代理 speak/clone/design/adapter 四类回调都必须走同一判定。
- 伪造头、错误令牌、缺少独立网关凭据或缺少节点角色均不能触发快速路径。
- `_tts_begin_request` 失败仍释放 pending，不泄漏 worker 状态。
- 普通 `_tts_generation` 仍保持原 `_admit` + 租约顺序；可信路径仍配对持有和释放租约。
- 状态、注册、音色删除等非生成回调不得误带 dispatch 标记，但必须按节点鉴权要求携带节点令牌。

---

### Task 1: 可信网关回调跳过二次准入

**Files:**
- Modify: `app.py`（判定函数、`_tts_generation` 参数、speak/clone/design/adapter 调用点、中心伪造头剥离）
- Modify: `tts_multi/workers/qwen3_tts_proxy_worker.py`（按实际回调携带独立网关凭据与 dispatch 标记）
- Modify: `agent.py`（剥离客户端节点/dispatch 头，版本 0.7.3，离线签名）
- Create: `tests/test_tts_gateway_double_admission.py`
- Modify: `NOTICE`、`README.md`、`docs/GPU卡池多机调度方案-2026-12-14.md`、`docs/两级调度设计-2026-12-11.md`、`docs/INDEX.md`

**Interfaces:**
- Produces: `_tts_gateway_dispatched(request) -> bool`。
- `_tts_generation(call, weight=1, gateway_dispatched=False)`：True 时只跳过重复 `_admit`，仍调用 `_tts_lease_acquire`/`_tts_lease_put` 与 begin/end；False 保持现状。
- 代理仅在 speak/design/clone/adapter 实际回调携带 `X-TTS-Gateway-Key` 与 dispatch 标记。

- [x] **Step 1: 写失败测试**

覆盖普通路径仍入队/申请租约；可信代理路径不重复入队但仍申请并释放租约，begin/end 各一次；伪造头、错误 token、缺少独立网关凭据不得快速路径；代理仅实际生成回调包含标记。

- [x] **Step 2: 运行 RED**

Run: `python3 -m pytest -q tests/test_tts_gateway_double_admission.py`
Expected: 因判定/参数/标记不存在而失败。

- [x] **Step 3: 最小实现与审查修复**

修改上述文件，所有代理回调统一使用同一判定，不改变其它业务路径。独立审查发现的外部伪造标记、快速路径租约缺失和非生成回调请求头遗漏已分别补回归测试并修复；Agent 0.7.3 完成离线签名和验签。

- [x] **Step 4: 运行 GREEN 与回归**

Run: `python3 -m pytest -q tests/test_tts_gateway_double_admission.py tests/test_tts_bff.py tests/test_tts_arbiter.py tests/test_tts_gateway_passthrough.py`
Result: 相关 51 passed（其中既有 `test_tts_bff` 2 项失败保持）；完整 pytest 654 passed、10 个既有失败，失败集合未增加。

- [x] **Step 5: 审查、提交、push、部署**

版本 0.39.70，main 快进至 `82a68a5`；维护窗口连续三次空闲采样后按 50→71→70 部署。70/71 Agent 0.7.3 active 且文件哈希一致；release 恢复 drain 并清理临时 OCR 规则。恢复后中心公开接口正常，OCR/PADDLEOCR serving/waiting=0。详见 NOTICE；本项仅完成 Qwen 双重准入专项，不代表 P1 全部完成。
