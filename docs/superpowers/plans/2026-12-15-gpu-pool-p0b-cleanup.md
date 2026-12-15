# GPU 卡池 P0b 租约历史清理实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不影响活动租约、epoch 恢复和现有展示语义的前提下，限制 `cluster_leases` 的 released 历史行无限增长。

**Architecture:** 新增独立 `_cluster_lease_history_cleanup_once()`，按保留窗口删除旧 released 行，同时保留每台服务器最大 epoch 行作为恢复下界；由现有 sweep 每日调用。内存活动表、观测快照和租约授予/释放顺序不变。

**Tech Stack:** Python 3.12、FastAPI、SQLite/openGauss 兼容层、pytest。

**Spec:** `docs/GPU卡池多机调度方案-2026-12-14.md` 的 P0b 清理项；关联 `docs/两级调度设计-2026-12-11.md`。

## Global Constraints

- 不改变 active 租约、acquire/release/renew、`_forward_target`、域内队列或模型行为。
- 不删除 active 行；保留每服务器最大 epoch，防止中心重启后 epoch 回退。
- 只读展示与心跳不进入控制决策；不修改 `agent.py`。
- 默认历史保留 7 天；保留窗口可通过 `IMAGEHUB_CLUSTER_HISTORY_TTL_S` 覆盖，最小 3600 秒。
- 每步测试、独立审查、push、维护窗口部署、写 NOTICE/docs；不动无关程序。

## Review Focus

- 多服务器同 epoch：删除一台旧行不得影响另一台下界。
- released 最大 epoch 必须保留，不能因清理造成重启 epoch 回退。
- active 但过期行仍由现有 sweep 处理，不被历史清理提前删除。
- 清理异常不得影响 sweep 的既有 release/dispatch。
- 内存 `_cluster_leases` 与观测展示语义不变。

---

### Task 1: released 历史清理与 epoch 下界

**Files:**
- Modify: `app.py`（`_cluster_lease_history_cleanup_once`、sweep 每日调用、常量）
- Create: `tests/test_cluster_lease_history_cleanup.py`
- Modify: `NOTICE`、`README.md`、`docs/GPU卡池多机调度方案-2026-12-14.md`、`docs/两级调度设计-2026-12-11.md`、`docs/INDEX.md`

**Interfaces:**
- Produces: `_cluster_lease_history_cleanup_once(now: float | None = None) -> int`，返回删除行数。
- 删除条件：`state='released'`、`updated < now - ttl`、且该服务器存在更高 epoch 行；每服务器最大 epoch 行保留。
- sweep 每天最多执行一次历史清理，首次不早于启动 60 秒。

- [ ] **Step 1: 写失败测试**

覆盖旧 released 行删除、最大 epoch 保留、active 行保留、近期 released 保留、多服务器独立下界、空表、无 updated 行、异常不影响既有租约状态。

- [ ] **Step 2: 运行 RED**

Run: `python3 -m pytest -q tests/test_cluster_lease_history_cleanup.py`
Expected: 因清理函数不存在而失败。

- [ ] **Step 3: 最小实现**

按上述 SQL 删除规则实现；不改 `_cluster_leases` 内存表、租约授予/释放或展示函数。

- [ ] **Step 4: 运行 GREEN 与回归**

Run: `python3 -m pytest -q tests/test_cluster_lease_history_cleanup.py tests/test_cluster_leases.py tests/test_cluster_observability.py`
Expected: 全部通过；完整 pytest 失败集合不增加。

- [ ] **Step 5: 审查、提交、push、部署**

独立审查清理与 epoch/并发边界；版本 0.39.69；更新 NOTICE/README/方案/两级/INDEX；维护窗口按 50→71→70 部署并验证。
