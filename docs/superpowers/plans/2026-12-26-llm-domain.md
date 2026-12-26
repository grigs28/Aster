# LLM 域接入 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把节点上的 systemd LLM 服务纳管成 Aster 的第 7 个受管域：中心 8444/8089 入口原样转发，按请求体 `model` 选 unit，域级租约同卡组互斥，空闲只退租不卸载，别的租约要用同一卡组时才卸载。

**Architecture:** 新逻辑全部在新文件：`llm_schema.py`（模型行校验，中心和节点共用）、`llm_unit.py`（systemd/GPU/空闲信号的原语，系统调用全部可注入）、`llm_domain.py`（节点侧生命周期：心跳、退租、让路、驱逐、原样转发）、`llm_entry.py`（中心侧入口）。`app.py` 只做接线，并用搬出“3.6 压测”段抵消行数。Agent（`agent.py`）不改。

**Tech Stack:** Python 3 / FastAPI / pytest（仓库现有依赖，无新增）；systemd 255（`systemctl show/is-active/stop/kill`）；vLLM `/metrics`；nginx（50 上入口，部署阶段）。

**Spec:** `docs/LLM域接入方案研究-2026-12-26.md`（§10.1 是用户已定的设计，§4–§5 是方案）；逐行调研底稿 `docs/LLM域接入调研附录-2026-12-26.md`（行号对 0.40.36，即本分支起点 `c3931ee`）。

## Global Constraints

- **新逻辑只进新文件**：`llm_schema.py`、`llm_unit.py`、`llm_domain.py`、`llm_entry.py`、`stress36.py`、`tests/test_llm_*.py`。`app.py` 只做接线，行数尽量小（用户 2026-12-26 补充：不要求净减少，只要尽可能小）。
- 不改 `agent.py`、外部控制器（MinerU/PaddleOCR）；`placement.py`、`placement_runtime.py` 只改域集合常量。
- **未配置 LLM 模型时所有新代码必须是空操作**：`_settings["llm_models"]` 为空且没有服务器配置 LLM 域时，现有行为逐项不变，现有测试全部保持原结果（既有基线 10 项失败除外：library_perf 2、tts_bff 2、tts_history 6）。
- 不把 LLM unit 注册进 `SERVICES` 字典（会让 `python` 成为图像服务识别标记）。
- 不依赖 Host 头；不关闭 TLS 校验；日志和文档不打印密钥。
- 中心和节点同一维护窗口升级，三机同版本；中心在没有任何服务器配置 LLM 域时不下发 LLM 域块。
- 入口：HTTPS 8444、HTTP 8089；入口标识头 `X-Aster-Entry: llm`（只在值等于 `llm` 时生效）。
- 空闲宽限沿用 `_GROUP_IDLE_RELEASE_S`（生产 15 秒）；让路时在途归零即冷退租。
- 显存回基线阈值：`LLM_RELEASE_VRAM_MB = 200`，可由环境变量 `IMAGEHUB_LLM_RELEASE_VRAM_MB` 覆盖。
- unit 文件目录固定 `/etc/systemd/system`。
- 测试命令统一带 `IMAGEHUB_FORWARD_SPOOL_MIN_FREE=1073741824`（本机 `/tmp` 空间不足默认水位）。
- 版本号在最后一个代码任务里统一改为 `APP_VERSION = "0.41.0"`、`APP_BUILD = "2026-12-26"`。
- 代码注释、日志、文档用中文。Git 提交以 `Co-Authored-By: Claude Code <noreply@anthropic.com>` 结尾；只 `git add` 本任务自己的文件。
- 不修改 `NOTICE`、`README.md`、`docs/INDEX.md`（由协调者在文档任务里统一处理）。

## 共享接口（各任务之间的契约，名字和类型以此为准）

### C1 LLM 模型行（归一化后的存储形态）

```text
{
  "enabled": bool,            # 缺省 false；必须显式给出
  "unit": str,                # 形如 "name.service"
  "kind": "vllm" | "other",
  "gpus": [int, ...],         # 升序、非空、去重
  "port": int,                # 1..65535
  "concurrency": int,         # >= 1，并发上限，也就是 work 数
  "health_path": str,         # 缺省 "/health"
  "cards": len(gpus),
  "workers": ceil(concurrency / len(gpus)),          # 每卡数，供 placement
  "workers_map": {str(g): workers for g in gpus}
}
```

输入行（界面或保存请求）允许的键：`enabled`、`unit`、`kind`、`gpus`、`port`、`concurrency`、`health_path`。出现其它键判非法。模型名匹配 `^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$`。`unit` 接受带或不带 `.service` 后缀，归一化为带后缀。

### C2 `llm_schema.py`

- `DOMAIN = "LLM"`；`KINDS = ("vllm", "other")`；`UNIT_DIR = "/etc/systemd/system"`
- `normalize_unit(raw) -> str | None`
- `clean_row(model: str, raw: object, allowed_gpus) -> dict`；非法抛 `ValueError`（中文说明）
- `clean_models(raw: object, allowed_gpus) -> dict[str, dict]`；`raw` 非对象、任一行非法、同表内 unit 重复或端口重复都抛 `ValueError`
- `configured_models(servers) -> set[str]`；所有服务器 LLM 域里 `enabled` 为真的模型名
- `DENY_PATHS: frozenset[str]`；`path_denied(path: str) -> bool`（按路径精确匹配，不含查询串）

### C3 `llm_unit.py`（原语；系统调用全部走可注入的 `host`）

`host` 是一个对象，属性可替换，默认实现用 `subprocess`、`urllib`、`/proc` 和 `nvidia-smi`。测试里替换成假对象，不改模块全局。

```text
host.systemctl(*args, timeout) -> (rc: int, stdout: str, stderr: str)
host.http_get_text(url, timeout) -> str | None
host.http_status(url, timeout) -> int | None
host.gpu_apps() -> list[(pid, gpu, used_mb)] | None      # None = 探针不可用
host.proc_unit(pid) -> str                                # cgroup 对应的 unit 名，非 systemd 为 ""
host.proc_container(pid) -> str                           # docker 容器 id，非容器为 ""
host.docker_gpus(container) -> frozenset[int] | None
host.proc_start_epoch(pid) -> float | None
host.unit_dir() -> str                                    # 缺省 "/etc/systemd/system"
```

- `unit_state(host, unit) -> "active" | "inactive" | "unknown"`（三态，判不了给 `unknown`）
- `unit_pid(host, unit) -> int | None`
- `unit_declared_gpus(host, unit) -> frozenset[int] | None`（读 `Environment` 里的 `CUDA_VISIBLE_DEVICES`，或 `ExecStart` 里的 `--gpus device=a,b`；都没有返回 `None`）
- `unit_actual_gpus(host, unit) -> frozenset[int] | None`
- `idle_counts(host, kind, unit, port) -> (active: int, queue: int) | None`（`vllm` 读 `/metrics`；`other` 读 `StatusText`：`IDLE` 给 `(0, 0)`，`BUSY` 给 `(1, 0)`，其它给 `None`）
- `is_ready(host, port, health_path, timeout=2.0) -> bool`
- `start(host, unit, timeout_s) -> bool`
- `stop_and_confirm(host, unit, timeout_s) -> bool`（先 `systemctl stop`；超时再 `systemctl kill --kill-who=all --signal=SIGKILL`；docker 型再 `docker kill` 容器；直到 unit 非 active）
- `release_verified(host, unit, gpus, vram_mb) -> (ok: bool, detail: str)`（unit 非 active；`gpus` 每张卡上没有该 unit 的进程；每张卡显存合计不超过 `vram_mb`）
- `list_unit_files(host) -> list[{"name": str, "state": str}]`
- `unit_containers(host, unit) -> list[str]`（从 unit 的 `ExecStart`/`ExecStop` 里取 `docker run --name X`、`docker stop ... X`、`docker compose -f ... ` 对应的项目名规则；取不到给空列表）

### C4 `llm_domain.py`（节点侧生命周期；`app.py` 的钩子只调这些函数）

```text
bind(adapter) -> None                 # adapter 提供 settings()/release_lease()/renew_lease()/warm_enabled()/now()/lease_post() 等 app.py 回调
startup() -> None                     # 仅 node 角色调用；空调度表时不启动任何线程
config_changed() -> None              # _cluster_cfg_apply 之后调用
observe() -> dict | None              # LLM 域心跳 payload；没有调度表返回 None
idle_release_sweep(now=None) -> None  # 注册进 _group_idle_release_sweep_once
apply_yield_leases(entries) -> None   # entries 形如中心的 yield_leases 列表
active_lease_domains(gpus) -> set[str]
warm_on_gpus(gpus) -> bool
evict_for_prepare(target_gpus, dom) -> (ok: bool, detail: str)
has_active_same_domain_group(gpus) -> bool
managed_gpu_pids() -> frozenset[int]
unit_files() -> list[{"name": str, "state": str}]
status() -> dict
is_llm_request(request) -> bool       # 带 X-Aster-Model 且该模型在本机调度表里
proxy(request) -> Response            # 节点侧原样转发
```

心跳里每个模型一行，字段严格按 `placement.parse_model_heartbeat`：`model`、`group_id=make_group_id("LLM", gpus)`、`active`、`queue`、`oldest_wait_s`、`workers=concurrency`、`available`、`loaded`、`actual_gpus`、`placement_adopt=1`、`center_placement=1`。冷组也要上报（`available=true, loaded=false, actual_gpus=[]`）。`available` 的条件：unit 文件存在，且 unit 声明的卡（如果声明了）等于调度表的 `gpus`。

### C5 `llm_entry.py`（中心侧入口）

```text
ENTRY_HEADER = "x-aster-entry"; ENTRY_VALUE = "llm"
is_entry(request) -> bool
path_denied(path) -> bool             # 转发 llm_schema.path_denied
model_from_scan(body_scan) -> str     # 取请求体的 model，没有给 ""
handle_local(request) -> Response | None   # GET …/models 和 GET /health；其余返回 None
router: APIRouter                     # GET /api/servers/{sid}/llm/units（管理员）
```

### C6 节点内部路由（节点 BFF，`_internal_node_auth` + `_require_local`）

- `GET /api/internal/llm/units` → `{"ok": true, "units": [{"name": "x.service", "state": "active"}]}`
- `GET /api/internal/llm/status` → `{"ok": true, ...llm_domain.status()}`
- LLM 原样转发的兜底路由：任何方法、任何路径，请求带 `X-Aster-Model` 且该模型在本机 LLM 调度表里才处理；否则不处理（保持原来的 404）。adopt 用和 TTS 相同的受信头 `X-Aster-Placement-Id`、`X-Aster-Request-Id`、`X-Aster-Attempt-Id`。

### C7 前端与中心的接口

- `GET /api/servers/{sid}/llm/units`（管理员）→ `{"ok": true, "units": [{"name": "x.service", "state": "active"}]}`；节点未升级或不可达时返回 `{"ok": false, "units": [], "error": "..."}`，状态码 200，界面退回手输。
- 保存 payload 里 LLM 域的形状：`{"enabled": bool, "models": {<模型名>: {enabled, unit, kind, gpus, port, concurrency, health_path?}}}`。

## Review Focus

1. **没配置 LLM 时必须是空操作**：`llm_models` 为空、服务器没有 LLM 域时，心跳、空闲退租、让路、GPU prepare、转发的结果和改动前逐项相同。——Task 1、5、6 各自的空操作测试。
2. **混版窗口**：中心升级后、节点还没升级时，只要没有任何服务器配置 LLM 域，中心下发的配置里不能出现 LLM 域块（否则旧节点整表拒绝）。——Task 1 的测试 `test_payload_omits_llm_when_unconfigured`。
3. **入口头被伪造**：8443 上客户端自带 `X-Aster-Entry` 时，nginx 会清掉；应用层只认值恰好等于 `llm` 的头，且入口只在 `APP_ROLE == "center"` 生效。——Task 6 的测试 `test_entry_only_center_role`、`test_entry_header_value_must_match`。
4. **请求体没有 `model`、不是 JSON、或读取失败**：返回 400，不挂起、不占着放置槽。——Task 6 的测试 `test_entry_missing_model_400`、`test_entry_non_json_400`。
5. **unit 停不掉、kill 后显存不回基线**：判定失败，不放行，其它域的 prepare 得到明确错误。——Task 2 的 `test_release_verified_*`、Task 5 的 `test_evict_for_prepare_fail_closed`。

---

### Task 1: 模型行 schema、域集合、配置链路与搬出“3.6 压测”

**Files:**
- Create: `llm_schema.py`、`stress36.py`、`tests/test_llm_schema.py`、`tests/test_llm_config.py`、`tests/test_stress36_routes.py`
- Modify: `app.py`（`_DOMAINS` 18518、`_clean_cluster_models` 18631、`_cluster_config_payload` 18860、`api_server_patch` 19490、`_cluster_local_server_cfg` 20764、`_DEF_SETTINGS` 447、`_cluster_cfg_validate` 30988、`_cluster_cfg_apply` 31110、`_EFFECTIVE_CFG_KEYS` 31415、`_CLUSTER_DOMAINS` 19886、`_NODE_OBS_DOMAINS` 384、`_DEPLOY_GATE_EXTRA_DOMAINS` 25168、“3.6 压测”段 26297–26375）
- Modify: `placement.py:42-43`（`_DOMAINS`、`_WORKER_DEFAULT`）、`placement_runtime.py:80`（`DOMAINS`）
- Modify: `tools/interface_origin_matrix.py`、`tests/test_interface_origin_matrix.py`（路由搬家后的对账）

**Interfaces:**
- Consumes: 无（第一个任务）。
- Produces: C1、C2 的全部函数；中心 `_clean_cluster_models("LLM", ...)` 走 `llm_schema.clean_models`；`_cluster_config_payload` 对 LLM 输出 `{"enabled": bool, "models": {...}}`；节点 `_cluster_cfg_apply` 写 `_settings["llm_models"]`；`_cluster_local_server_cfg()` 含 LLM 域块。

- [ ] **Step 1: 写失败的测试 `tests/test_llm_schema.py`**，覆盖：
  - `clean_row` 对合法输入输出 C1 的形状（`gpus=[2,3]`、`concurrency=8` 时 `cards=2`、`workers=4`、`workers_map={"2":4,"3":4}`、`health_path="/health"`）。
  - `unit` 不带后缀时补成 `.service`；含 `/`、`..`、以 `-` 或 `.` 开头、超过 120 字符时抛 `ValueError`。
  - `kind` 不是 `vllm`/`other`、`port` 不在 1..65535、`gpus` 为空或含不在 `allowed_gpus` 的卡、`concurrency < 1`、`enabled` 不是布尔、出现未知键，都抛 `ValueError`。
  - `clean_models` 对同表内 unit 重复、端口重复抛 `ValueError`。
  - `configured_models` 只收 `enabled` 为真的模型名。
  - `path_denied("/load")` 为真，`path_denied("/v1/chat/completions")` 为假。
- [ ] **Step 2: 运行确认失败**：`IMAGEHUB_FORWARD_SPOOL_MIN_FREE=1073741824 python3 -m pytest -q tests/test_llm_schema.py --disable-warnings`，预期 `ModuleNotFoundError: llm_schema`。
- [ ] **Step 3: 实现 `llm_schema.py`**（C2）。拒绝名单初值：`/load`、`/unload`、`/sleep`、`/wake_up`、`/reset_prefix_cache`、`/reset_mm_cache`、`/collective_rpc`、`/scale_elastic_ep`、`/init_comm_state`、`/apply_model`、`/add_speculative_adapters`、`/register_model`、`/unregister_model`、`/save_sharded_state`、`/migrate_sharded_state`、`/reinit_distributed_env`、`/update_config`、`/start_profile`、`/stop_profile`、`/cpu_offload`。
- [ ] **Step 4: 运行确认通过**（同 Step 2 的命令）。
- [ ] **Step 5: 写失败的测试 `tests/test_llm_config.py`**（参照 `tests/test_cluster_config_center.py`、`tests/test_cluster_config_node.py` 的夹具写法），覆盖：
  - 中心 `_clean_cluster_models("LLM", {...}, allowed_gpus=[0,1,2,3])` 返回归一化行；非法输入抛 `HTTPException(400)`；`gpus` 含 `[9]` 时 400。
  - `_cluster_config_payload` 在服务器有 LLM 域时输出 `{"enabled": ..., "models": {...}}`；**没有任何服务器配置 LLM 域时输出里没有 `LLM` 键**（`test_payload_omits_llm_when_unconfigured`）。
  - `api_server_patch` 保存 LLM 域后能读回同样的模型行；`gpus` 越界时 400。
  - 节点 `_cluster_cfg_validate` 对 LLM 域块返回 `{"enabled": ..., "models": {...}}`；unit 名非法时抛 `ValueError`。
  - 节点 `_cluster_cfg_apply` 之后 `_settings["llm_models"]` 等于下发的模型行；下发 `models: {}` 时清空。
  - `_cluster_local_server_cfg()` 的 LLM 域块含 `llm_models` 里的模型；为空时不输出 LLM 键。
  - 域集合断言：`_DOMAINS`、`_CLUSTER_DOMAINS`、`placement._DOMAINS`、`placement_runtime.DOMAINS` 都含 `"LLM"`；`placement._WORKER_DEFAULT["LLM"] == 1`。
- [ ] **Step 6: 运行确认失败**（`... -m pytest -q tests/test_llm_config.py --disable-warnings`）。
- [ ] **Step 7: 接线**：`_clean_cluster_models` 在白名单检查之前加 LLM 分支（把 `ValueError` 转成 `HTTPException(400, str(e))`，`raw` 为空时返回 `{}`）；`_cluster_config_payload` 的第一个分支条件扩成 `k in ("OCR", "PADDLEOCR", "LLM")`；`api_server_patch` 给 LLM 加分支（不走 `api_store` 映射，不走兜底模型）；`_cluster_cfg_validate` 在 `未知域` 之前加 LLM 分支；`_cluster_cfg_apply` 写 `llm_models` 并在 `old` 键列表里加 `"llm_models"`；`_DEF_SETTINGS` 加 `"llm_models": {}`；`_EFFECTIVE_CFG_KEYS` 加 `"llm_models"`；`_cluster_local_server_cfg` 加 LLM 域块；各域集合加 `"LLM"`。**每一处都只加必要的行。**
- [ ] **Step 8: 运行确认通过**（Step 6 的命令）。
- [ ] **Step 9: 搬出“3.6 压测”段**：把 `app.py` 26297–26375（`VLLM_CHAT`、`VLLM_MODEL`、`_s36`、`_s36_stop`、`Stress36Req`、`_s36_worker`、`_s36_monitor` 和 `/api/stress36/start|stop|status` 三个路由）搬进 `stress36.py`，用 `build_router(require_admin, logger) -> APIRouter` 暴露；`app.py` 里只留 `from stress36 import build_router as _stress36_router` 和 `app.include_router(_stress36_router(require_admin=_require_admin, logger=logger))`。先写 `tests/test_stress36_routes.py`（三个路由存在；未鉴权返回 401/403；`start` 带合法请求体时返回 200 且响应形状不变），跑红，再搬，跑绿。同步 `tools/interface_origin_matrix.py` 和 `tests/test_interface_origin_matrix.py`，让路由搬家后对账仍然通过。
- [ ] **Step 10: 回归**：`IMAGEHUB_FORWARD_SPOOL_MIN_FREE=1073741824 python3 -m pytest -q tests/test_cluster_config_center.py tests/test_cluster_config_node.py tests/test_cluster_config_ui.py tests/test_cluster_config_ocr_ui.py tests/test_interface_origin_matrix.py tests/test_cluster_heartbeat.py tests/test_deploy_idle_gate.py tests/test_tts_observation.py tests/test_domain_routing.py --disable-warnings`，结果和基线一致（新增测试全过，原有失败不增加）。附录 A §6(i) 列的测试若因域集合变化需要同步，在本步骤里改。
- [ ] **Step 11: 核对行数**：`git diff c3931ee --stat -- app.py` 的增删相抵后为净减少（搬出约 80 行，接线约 30 行）。
- [ ] **Step 12: 提交**：`git add llm_schema.py stress36.py tests/test_llm_schema.py tests/test_llm_config.py tests/test_stress36_routes.py app.py placement.py placement_runtime.py tools/interface_origin_matrix.py tests/test_interface_origin_matrix.py`（以及本任务同步过的其它测试文件），提交信息 `feat: LLM 域模型行 schema、配置链路与域集合，搬出 3.6 压测段`。

---

### Task 2: `llm_unit.py` 原语

**Files:**
- Create: `llm_unit.py`、`tests/test_llm_unit.py`

**Interfaces:**
- Consumes: C1（行里的 `unit`、`kind`、`port`、`health_path`）、C2 的 `UNIT_DIR`。
- Produces: C3 的全部函数和默认 `host`（类名 `UnitHost`）。

- [ ] **Step 1: 写失败的测试 `tests/test_llm_unit.py`**，用假的 `host`（普通对象，属性是记录调用并返回预设结果的函数）覆盖：
  - `unit_state`：`is-active` 返回 `active`/`activating` 给 `active`；`inactive`/`failed` 给 `inactive`；`unknown`、空输出、命令抛异常给 `unknown`。
  - `unit_declared_gpus`：`Environment=CUDA_VISIBLE_DEVICES=2,3` 给 `{2,3}`；`ExecStart` 里有 `--gpus "device=2,3"` 给 `{2,3}`；两处都没有给 `None`。
  - `unit_actual_gpus`：`gpu_apps()` 返回 `[(11,2,1000),(12,3,1000)]` 且 `proc_unit(11)==proc_unit(12)=="a.service"` 时给 `{2,3}`；`gpu_apps()` 返回 `None` 时给 `None`；容器进程经 `proc_container`+`docker_gpus` 识别。
  - `idle_counts`：`vllm` 的 `/metrics` 文本里 `num_requests_running 3`、`num_requests_waiting 1` 给 `(3,1)`；都是 0 给 `(0,0)`；同一指标多行时取各行之和；取不到给 `None`。`other` 的 `StatusText` 为 `IDLE`/`BUSY`/`""`/`xx` 分别给 `(0,0)`/`(1,0)`/`None`/`None`。
  - `is_ready`：状态码 200 给真，其它给假。
  - `start`：调用 `systemctl start` 后在超时内 `is_ready` 为真返回真；超时返回假。
  - `stop_and_confirm`：先发 `systemctl stop`；unit 及时 inactive 时不再 kill；超时后先发过 stop 才发 `systemctl kill --kill-who=all --signal=SIGKILL`（测试断言调用顺序）；带容器名时对每个容器调用 `docker kill`。
  - `release_verified`：三种失败各返回 `(False, detail)`——unit 仍是 active；目标卡上有该 unit 的进程；某张卡显存 250 MB 超过阈值 200。全部满足时 `(True, "")`。`gpu_apps()` 为 `None` 时返回假。
  - `list_unit_files`：列出目录里的 `*.service`（忽略子目录、符号链接、非普通文件），带 `state`。
- [ ] **Step 2: 运行确认失败**：`IMAGEHUB_FORWARD_SPOOL_MIN_FREE=1073741824 python3 -m pytest -q tests/test_llm_unit.py --disable-warnings`，预期 `ModuleNotFoundError`。
- [ ] **Step 3: 实现 `llm_unit.py`**（C3）。默认 `UnitHost` 用 `subprocess.run(["systemctl", ...], capture_output=True, timeout=...)`，GPU 进程用 `nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader,nounits` 加 `--query-gpu=index,uuid` 换算索引；`proc_unit` 读 `/proc/<pid>/cgroup` 取 `system.slice/.../<name>.service`；读不到一律按“未知”处理，不猜。
- [ ] **Step 4: 运行确认通过**（Step 2 的命令）。
- [ ] **Step 5: 提交**：`git add llm_unit.py tests/test_llm_unit.py`，提交信息 `feat: LLM unit 控制原语（systemd、GPU 核验、空闲信号）`。

---

### Task 3: `llm_domain.py` 生命周期

**Files:**
- Create: `llm_domain.py`、`tests/test_llm_domain.py`

**Interfaces:**
- Consumes: C3（`llm_unit` 的全部函数，通过参数 `host` 和模块 `llm_unit` 调用）、C1、C2 的 `DOMAIN`。
- Produces: C4 里除 `proxy`、`is_llm_request` 之外的全部函数（这两个在 Task 5 实现，本任务只在模块里留出位置）。`bind(adapter)` 的 `adapter` 约定：

```text
adapter.settings() -> dict                     # 节点 _settings
adapter.warm_enabled() -> bool                 # _gpu_warm_release_effective()
adapter.release_lease(lease_id, epoch) -> bool # 向中心回报释放；404 视为成功
adapter.lease_post(path, body, timeout) -> dict | None
adapter.now() -> float
adapter.group_idle_grace_s() -> float          # _GROUP_IDLE_RELEASE_S
adapter.vram_release_mb() -> int
adapter.unit_host                              # 可选；缺省用 llm_unit.UnitHost()
```

- [ ] **Step 1: 写失败的测试 `tests/test_llm_domain.py`**，`bind` 一个记录调用的假 `adapter`、假 `host`，覆盖：
  - **空操作**：`llm_models` 为空时 `observe()` 返回 `None`，`idle_release_sweep()`、`apply_yield_leases([...])`、`config_changed()`、`startup()` 不调用任何系统命令，`active_lease_domains([0]) == set()`，`warm_on_gpus([0])` 为假，`evict_for_prepare([0], "IMG") == (True, "")`，`has_active_same_domain_group([0])` 为假，`managed_gpu_pids()` 为空集。
  - **心跳**：有一行 `gpus=[2,3]`、`concurrency=4` 的 vLLM 模型、unit 未运行时，`observe()["models"][0]` 等于 `{model, group_id=make_group_id("LLM",[2,3]), active:0, queue:0, oldest_wait_s:0.0, workers:4, available:True, loaded:False, actual_gpus:[], placement_adopt:1, center_placement:1}`；unit 文件不存在时 `available` 为假；unit 声明的卡是 `{2}` 而调度表是 `{2,3}` 时 `available` 为假。payload 用 `imagehub.placement.parse_model_heartbeat(entry, updated=now, now=now)` 能解析通过。
  - **空闲只退租**：组持 active 租约、`accepting=True`、在途归零、`warm_enabled()` 为真，满宽限后调用 `adapter.release_lease(lease, epoch)` 一次，组变成 `center_released=True, warm=True`，**不调用** `systemctl stop`。
  - **冷退租**：`warm_enabled()` 为假时，满宽限后调用 `stop_and_confirm` 再 `release_lease`；`release_verified` 不过时不回报释放，组保持 releasing 并记录原因。
  - **在途不退租**：在途数大于 0 时不退租、不清空闲计时。
  - **复用**：`warm=True` 的组收到同模型的 adopt 时重新变回 `accepting=True, warm=False, center_released=False`（经 `adapter.lease_post("/api/cluster/lease/adopt", ...)`）。
  - **让路**：`apply_yield_leases([{"domain":"LLM","lease_id":L,"epoch":E,...}])` 后组 `yielding=True, accepting=False`；在途归零后**不等宽限**立即走冷退租并回报释放；让路列表清空后恢复 `accepting=True`。
  - **驱逐**：目标卡与热组相交、`dom` 不是 `LLM` 时，`evict_for_prepare` 调 `stop_and_confirm` 和 `release_verified`，成功返回 `(True, "")`；`stop_and_confirm` 失败或核验不过返回 `(False, detail)`；目标卡不相交时不动任何 unit，返回 `(True, "")`；`dom == "LLM"` 时只停同卡组上**另一个** unit，不停请求模型自己的 unit。
  - `active_lease_domains([3]) == {"LLM"}`（有 active 组持有卡 3 时）；`warm_on_gpus([3])` 为真；`has_active_same_domain_group([2,3])` 为真。
  - `managed_gpu_pids()` 返回属于已登记 unit 的 GPU 进程 PID。
- [ ] **Step 2: 运行确认失败**（`... -m pytest -q tests/test_llm_domain.py --disable-warnings`）。
- [ ] **Step 3: 实现 `llm_domain.py`**。组表的字段沿用 ASR 的条目命名：`id`(lease_id)、`epoch`、`gpus`、`model`、`unit`、`users`、`active`、`accepting`、`idle_since`、`stopping`、`releasing`、`release_pending`、`release_reason`、`center_released`、`warm`、`warm_pending`、`yielding`、`yielding_to`。所有状态在 `threading.RLock`（`_LOCK`）内修改；锁内不调用可能阻塞的系统命令（先在锁内置状态，锁外执行，再回锁核对）。`startup()` 只负责启动一个 5 秒节拍的保活线程（续租、释放重试），调用方保证只在 node 角色调用它；没有调度表时不启动线程。
- [ ] **Step 4: 运行确认通过**（Step 2 的命令）。
- [ ] **Step 5: 提交**：`git add llm_domain.py tests/test_llm_domain.py`，提交信息 `feat: LLM 域节点侧生命周期（心跳、退租、让路、驱逐）`。

---

### Task 4: 前端 LLM 域页签

**Files:**
- Modify: `index.html`（`SRV_DOMAINS` 2735、`SRV_MODELS` 2736、`srvDrawerOpen` 2894–3003、`srvDrawerRenderPane` 3352、`srvDrawerBody` 3641、添加服务器对话框 1126–1130、`srvDomChips` 2544、`dbDomains` 6142、`apiMap` 3224）
- Test: `tests/test_llm_ui.py`；可能同步 `tests/test_cluster_config_ui.py`、`tests/test_cluster_config_ocr_ui.py`、`tests/test_cluster_pool_ui.py`、`tests/test_server_drain_ui.py` 的夹具

**Interfaces:**
- Consumes: C7（保存 payload 的形状、`GET /api/servers/{sid}/llm/units` 的返回）。
- Produces: 无（终端任务）。

- [ ] **Step 1: 写失败的测试 `tests/test_llm_ui.py`**（照 `tests/test_cluster_pool_ui.py` 的沙箱写法），覆盖：
  - `SRV_DOMAINS` 含 `"LLM"`。
  - 服务器配置有 `domains.LLM.models = {"m1": {enabled:true, unit:"a.service", kind:"vllm", gpus:[3], port:8001, concurrency:4}}` 时，抽屉 LLM 页签渲染出一行，unit 文本框的值是 `a.service`，GPU 复选框选中 3，端口是 8001，并发数是 4。
  - 空表时 LLM 页签有一个“添加”入口，添加后新行缺省 `kind="vllm"`、`concurrency=1`、`enabled=false`。
  - 保存时 payload 的 `domains.LLM` 等于 C7 的形状（`health_path` 没填时不出现）。
  - `kind` 选 `other` 时行内出现回报要求的说明文案，含 `NotifyAccess=main` 和 `STATUS=IDLE`；选 `vllm` 时不出现。
  - `GET /api/servers/s1/llm/units` 返回 `{"ok":true,"units":[{"name":"a.service","state":"inactive"},{"name":"b.service","state":"active"}]}` 时，下拉候选是这两个；接口失败时下拉为空且文本框仍可输入。
  - 添加服务器对话框的域复选框里有 `LLM` 和 `PADDLEOCR`。
  - `srvDomChips`、`dbDomains` 在 LLM 启用时显示 `LLM`。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 改 `index.html`**。GPU 复选框的候选项沿用现有逻辑（全部可租卡减去保留卡）；选到 GPU2/3 时显示一句提示“这两张卡上有未登记的常驻服务，选了可能被它挡住”，不阻止选择。非 vLLM 文案照研究稿 §4.4。尽量把新逻辑集中在以 `llm` 开头的新函数里，对现有函数只做必要的调用点改动。
- [ ] **Step 4: 运行确认通过**，并回归 `tests/test_cluster_pool_ui.py tests/test_cluster_config_ui.py tests/test_cluster_config_ocr_ui.py tests/test_server_drain_ui.py`。
- [ ] **Step 5: 提交**：`git add index.html tests/test_llm_ui.py`（以及同步过的 UI 测试），提交信息 `feat: 服务器抽屉增加 LLM 域页签`。

---

### Task 5: 节点接线

**Files:**
- Modify: `app.py`（顶部 `import llm_domain`；startup 钩子 27533–27540 旁；`_cluster_cfg_apply` 31110；`_node_domain_observation` 30351；`_group_idle_release_sweep_once` 30757；`_node_apply_yield_leases` 30476；`_gpu_active_lease_domains` 34953；`_gpu_prepare_allowed_gpus` 37002；`_gpu_prepare_for_lease_locked` 37219；`_gpu_evict_warm_for_target` 37121；`_gpu_any_warm_on_gpus` 37094；`_gpu_has_active_same_domain_group` 37173；`_gpu_proc_is_aster_managed` 35298；节点路由注册处）
- Modify: `llm_domain.py`（加 `is_llm_request`、`proxy`）
- Test: `tests/test_llm_node.py`

**Interfaces:**
- Consumes: C3、C4（Task 2、3）；Task 1 的 `_settings["llm_models"]`。
- Produces: C6 的三个路由；`app.py` 里的适配器 `_LlmAdapter`（实现 Task 3 约定的 `adapter` 方法，内部转调 `_center_lease_post`、`_center_release_lease_with_retry`、`_gpu_warm_release_effective`、`_GROUP_IDLE_RELEASE_S`、`llm_domain` 需要的 `app` 回调）。

- [ ] **Step 1: 写失败的测试 `tests/test_llm_node.py`**（照 `tests/test_tts_observation.py`、`tests/test_gpu_warm_prepare.py`、`tests/test_group_idle_release.py` 的夹具），覆盖：
  - **空操作**：`llm_models` 为空时 `_node_domain_observation()` 的返回序列和改动前逐项相同（`["IMG","VID","TTS","OCR","PADDLEOCR"]`，取决于夹具启用的域）；`_group_idle_release_sweep_once()`、`_node_apply_yield_leases([])`、`_gpu_prepare_for_lease_locked([0], "IMG")`、`_gpu_active_lease_domains([0])`、`_gpu_prepare_allowed_gpus()` 的结果与改动前相同（把 Task 1 之前就存在的断言原样保留并新增“没有调用 systemctl”的断言）。
  - **心跳采集**：有一行 LLM 模型时 `_node_domain_observation()` 多出一项 `domain == "LLM"`；`llm_domain.observe()` 抛异常时只跳过 LLM，不影响其它域。
  - **空闲退租注册**：`_group_idle_release_sweep_once()` 会调用 `llm_domain.idle_release_sweep`（用假对象断言被调用一次）；它抛异常时其它域的 sweep 照常执行。
  - **让路**：`_node_apply_yield_leases([{"domain":"LLM",...}])` 会把条目交给 `llm_domain.apply_yield_leases`；非 LLM 域的条目不会交给它。
  - **prepare**：`_gpu_prepare_allowed_gpus()` 在只有 `llm_models` 引用了卡 3 时包含 3；其它域 prepare 卡 3 时会先调用 LLM 驱逐（假对象记录调用），驱逐失败时接口返回 503 且响应 `detail` 含“LLM”；LLM 域自己 prepare 时传入 `dom="LLM"`；`_gpu_has_active_same_domain_group([2,3])` 在 LLM 有活跃组时为真；`_gpu_active_lease_domains([3])` 含 `"LLM"`。
  - **托管识别**：属于已登记 LLM unit 的 GPU 进程被 `_gpu_proc_is_aster_managed` 判为托管。
  - **节点内部路由**：`/api/internal/llm/units`、`/api/internal/llm/status` 缺 `X-Node-Token` 返回 401，非回环来源返回 403；正常时返回 C6 的形状。
  - **原样转发**：带 `X-Aster-Model: m1`（在本机调度表）的 `POST /anything?x=1` 被转到 `http://127.0.0.1:<port>/anything?x=1`，方法、查询串、请求头（除 `X-Aster-*` 和 `X-Node-Token`）、请求体不变；响应体和状态码原样返回；流式响应逐块透传。调度表里没有该模型时不处理（返回 404，不访问任何端口）。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 接线**，逐处只加必要的行：
  - startup：node 角色下 `llm_domain.bind(_LlmAdapter()); llm_domain.startup()`。
  - `_cluster_cfg_apply` 末尾：`llm_domain.config_changed()`（包在 `try/except` 里，异常只记日志）。
  - `_node_domain_observation` 末尾加独立的 `try/except` 分支。
  - `_group_idle_release_sweep_once` 的元组加 `("LLM", llm_domain.idle_release_sweep)`。
  - `_node_apply_yield_leases` 域集合加 `"LLM"`，并调用 `llm_domain.apply_yield_leases(valid)`。
  - `_gpu_active_lease_domains`、`_gpu_any_warm_on_gpus`、`_gpu_evict_warm_for_target`、`_gpu_has_active_same_domain_group` 纳入 LLM。
  - `_gpu_prepare_allowed_gpus` 键列表加 `"llm_models"`。
  - `_gpu_prepare_for_lease_locked` 在 `_gpu_clear_unleased_external` 之前加 LLM 驱逐钩子，失败 `raise HTTPException(503, "LLM unit 卸载失败: ...")`。
  - `_gpu_proc_is_aster_managed` 加一条：PID 属于 `llm_domain.managed_gpu_pids()` 时返回真。
  - 节点路由：三个内部/兜底路由（兜底路由最后注册；`is_llm_request` 为假时不处理）。
- [ ] **Step 4: 运行确认通过**。
- [ ] **Step 5: 回归**：`IMAGEHUB_FORWARD_SPOOL_MIN_FREE=1073741824 python3 -m pytest -q tests/test_tts_observation.py tests/test_gpu_warm_prepare.py tests/test_group_idle_release.py tests/test_gpu_external_clear.py tests/test_gpu_priority_yield.py tests/test_cluster_config_node.py tests/test_asr_cross_domain.py --disable-warnings`，失败项不多于基线。
- [ ] **Step 6: 提交**：`git add app.py llm_domain.py tests/test_llm_node.py`，提交信息 `feat: 节点接入 LLM 域（心跳、退租、让路、GPU 清理、原样转发）`。

---

### Task 6: 中心入口

**Files:**
- Create: `llm_entry.py`、`tests/test_llm_entry.py`
- Modify: `app.py`（顶部 `import llm_entry` 与 `app.include_router`；`_center_forward` 2777；`_path_domain` 1943；`_forward_target` 1966；`_forward_route_classify` 4390；`_forward_domain_allowed_models` 4434；`_forward_domain_request_meta` 4765；`_forward_build_plan` 7046；`_forward_is_read_only`）

**Interfaces:**
- Consumes: C5、C2 的 `configured_models`/`path_denied`、C7 的 `/api/servers/{sid}/llm/units`（经 Agent 代理调节点的 C6 路由）。
- Produces: 无（终端任务）。

- [ ] **Step 1: 写失败的测试 `tests/test_llm_entry.py`**（照 `tests/test_forward_spool.py`、`tests/test_ocr_center_routes.py` 的夹具；用 `TestClient` 加请求头 `X-Aster-Entry: llm`），覆盖：
  - `is_entry`：头存在且值为 `llm` 才为真；`LLM`、`llm `（带空格）、`vllm` 为假；`APP_ROLE` 不是 `center` 时入口不生效（`test_entry_only_center_role`）。
  - **旧路由不变**：没有入口头时 `/v1/images/generations`、`/v1/models`、`/api/status` 的行为和改动前相同（沿用现有测试的断言）。
  - **拒绝名单**：`POST /load`、`POST /sleep` 返回 404，不产生放置、不访问节点。
  - **无需放置**：`GET /v1/models` 返回 `{"object":"list","data":[{"id":<启用模型>,...}]}`，只含 LLM 模型；`GET /health` 返回 200；`GET /v1/whatever` 返回 400（`test_entry_get_without_models_400`）。
  - **取 model**：请求体 `{"model":"m1",...}` 时放置的域是 `LLM`、模型是 `m1`；没有 `model` 返回 400（`test_entry_missing_model_400`）；请求体不是 JSON 返回 400（`test_entry_non_json_400`）；`model` 不在任何服务器的 LLM 配置里返回 400 `unknown_model`。
  - **原样转发**：`POST /v1/messages?beta=true&x=1` 被转到节点 `http://<agent>/agent/proxy/5569/v1/messages?beta=true&x=1`，方法、查询串、请求体字节不变，`Authorization` 以外的 `X-Aster-*` 受信头由中心重新生成；响应状态码和响应体原样返回；`text/event-stream` 响应逐块透传。
  - **鉴权与闸门**：未带 API Key 的入口请求返回 401；入口请求在途时部署闸门状态为不空闲。
  - **方法**：`PUT`、`DELETE`、`PATCH` 的入口请求返回 405，响应 `detail` 说明“LLM 入口只支持 GET 和 POST”，不访问节点（Agent 代理只实现这两种方法）。
  - **单元清单**：`GET /api/servers/{sid}/llm/units` 需要管理员；节点返回 `{"ok":true,"units":[...]}` 时原样返回；节点 404 或不可达时返回 `{"ok":false,"units":[],"error":"..."}`（200）。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现 `llm_entry.py` 并接线**。入口请求在 `_center_forward` 里和其它转发请求走同一套准入、鉴权、请求体暂存、放置和流式响应（复用 `_forward_reserve_temp`、`_forward_body_fields_async`、`_forward_place_for_route`、`_ForwardStreamingResponse`），只在四个判定点加分支：范围判定（入口头命中即视为在转发范围内）、域判定（`LLM`）、路由分类（任何方法和路径都是放置型路由）、请求 meta（模型取自请求体）。转发目标端口沿用 5569。
- [ ] **Step 4: 运行确认通过**。
- [ ] **Step 5: 回归**：`IMAGEHUB_FORWARD_SPOOL_MIN_FREE=1073741824 python3 -m pytest -q tests/test_forward_spool.py tests/test_ocr_center_routes.py tests/test_domain_routing.py tests/test_interface_origin_matrix.py tests/test_cluster_observability.py tests/test_deploy_idle_gate.py tests/test_video_forward_auth.py --disable-warnings`，失败项不多于基线。
- [ ] **Step 6: 提交**：`git add llm_entry.py app.py tests/test_llm_entry.py`，提交信息 `feat: 中心 LLM 入口（8444/8089 原样转发、拒绝名单、模型清单）`。

---

### Task 7: 集成测试、版本号与回归

**Files:**
- Create: `tests/test_llm_e2e.py`
- Modify: `app.py`（仅 `APP_VERSION` 84、`APP_BUILD` 85）

**Interfaces:**
- Consumes: Task 1–6 的全部。
- Produces: 可部署的完整版本 `0.41.0`。

- [ ] **Step 1: 写 `tests/test_llm_e2e.py`**，在一个进程里同时构造中心与节点的状态（参照 `tests/test_cluster_config_center.py` 里同时驱动两端的写法；节点侧用一个假的本地 HTTP 服务当 unit），覆盖：
  - 完整链路：服务器配置 LLM 模型 → 中心入口请求（`X-Aster-Entry: llm`）→ 放置到该服务器 → 转发头带 `X-Aster-Model` → 节点兜底路由 → 到达假 unit；响应原样回到客户端。
  - 两台服务器配置同一模型时，第一次和第二次请求按状态优先级落到同一台，达到 work 数后轮到另一台。
  - 同卡组互斥：LLM 组在卡 `[0]` 上 active 时，IMG 对卡 `[0]` 的放置等待；LLM 空闲只退租后，IMG 的放置成功，并且节点的 prepare 让 LLM 停掉 unit。
  - 没有任何 LLM 配置时，入口请求返回 400 或 503，中心下发的配置里没有 `LLM` 键。
- [ ] **Step 2: 跑通**（`... -m pytest -q tests/test_llm_e2e.py --disable-warnings`）。
- [ ] **Step 3: 改版本号**：`APP_VERSION = "0.41.0"`、`APP_BUILD = "2026-12-26"`；把 `tests/` 里对版本号有精确断言的地方同步。
- [ ] **Step 4: 全量回归**：`IMAGEHUB_FORWARD_SPOOL_MIN_FREE=1073741824 python3 -m pytest -q --disable-warnings`，预期失败项恰好是既有基线 10 项，其余全过。
- [ ] **Step 5: 核对行数**：`git diff c3931ee --stat -- app.py` 为净减少。
- [ ] **Step 6: 提交**：`git add app.py tests/test_llm_e2e.py`（以及同步过的测试），提交信息 `feat: LLM 域集成测试与版本号 0.41.0`。

---

### Task 8: 部署与验收（主会话执行，不派子代理）

**Files:**
- Create: `docs/LLM域接入实施与部署-2026-12-26.md`
- Modify: `README.md`、`NOTICE`、`docs/INDEX.md`、`docs/LLM域接入方案研究-2026-12-26.md`（状态改为已实施）

- [ ] **Step 1: 文档**：新文档写实现范围、文件划分、配置方法、50 上的三步系统配置（nginx 两个 server 块、SELinux `semanage port -a -t http_port_t -p tcp 8444` 与 `8089`、firewalld 按来源网段放行）、验收步骤、回滚步骤；`NOTICE` 顶部加 v0.41.0 条目；`README` 顶部加说明；`docs/INDEX.md` 登记。
- [ ] **Step 2: 推送**分支 `feat/llm-domain-20261226`。
- [ ] **Step 3: 维护窗口**（按 `tools/deploy_idle_gate.py` 的 `engage --no-ocr-block → verify --samples 3 --interval 2`），依次部署 71、70、50 的代码文件（`app.py` 及新模块 `llm_schema.py`、`llm_unit.py`、`llm_domain.py`、`llm_entry.py`、`stress36.py`，以及改动的 `placement.py`、`placement_runtime.py`、`index.html`），备份命名沿用 `*.bak-20261226-0.40.36-before-<短SHA>`；核对三机 `version=0.41.0`、sha256 一致、四域 idle、`leases=[]`。
- [ ] **Step 4: 50 入口**：备份 nginx 配置 → 加 8444（`listen 8444 ssl`，复用 8443 的证书，`location /` 转 `https://127.0.0.1:5569` 并 `proxy_set_header X-Aster-Entry llm`）和 8089（`listen 8089`，其余相同）两个 server 块 → 在 8443 和 8088 的 `location /` 里加 `proxy_set_header X-Aster-Entry "";` → `nginx -t` 通过后 `systemctl reload nginx` → `semanage port -a -t http_port_t -p tcp 8444` 和 `8089` → firewalld public 区域按来源网段加两条 rich rule（来源范围部署前和用户确认）。
- [ ] **Step 5: 验收**：`GET https://192.168.0.50:8444/health` 200；`GET :8444/v1/models` 返回空清单；`POST :8444/load` 404；无 `model` 的 `POST :8444/v1/chat/completions` 400；未鉴权 401；`:8089` 同样；8443 上原有接口不变。然后由用户指定一个 unit 登记，做一次真实请求和一次空闲退租、一次跨域驱逐。
- [ ] **Step 6: `release`** 解除 drain，写部署记录，提交并推送。
