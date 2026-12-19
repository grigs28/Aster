# 域级租约改造实施计划（0.40.17）

**目标**：中心只把 GPU 卡租给域，租约身份/形状不再绑定模型；拿到域租约的节点可在该域内自由切换已启用模型。解决 `indextts2` 空闲租约占卡导致 `breeze-tts` 请求无候选、中心空等 600s、VoiceHub 300s 超时循环的问题。

**范围**：Aster 中心与节点（TTS/ASR/IMG/VID 及 OCR/PA 路由契约兼容）；不改外部 MinerU/PADDLEOCR/PA/Agent、不改 VoiceHub。

## 核心口径（已裁定）

1. `group_id = make_group_id(domain, sorted(gpus))`，不再含 model；所有域统一。
2. 租约形状为域级 canonical 卡形状：`gpus`、`cards=len(gpus)`、`workers=len(gpus)`、`capacity=len(gpus)`、`workers_map={g:1}`、`mem_budget_mb=0`。模型级 `workers/mem/cards/capacity/workers_map` 保留在 placement 模型 profile 和转发头中，由节点按请求模型在租约卡上推导。
3. 每请求 placement 仍带请求 `model`（安全/对象授权/节点上下文），但 lease 不绑定模型；不同模型的 placement 可 adopt 同一 `lease_id/epoch`。adopt 返回 placement 级 model 形状供节点现有校验兼容，租约校验使用域级 canonical shape。
4. 心跳仍按模型输出，但同一 GPU 组的不同模型共享同一域级 `group_id`；中心候选仍按请求模型能力过滤，但 active 租约匹配按 `(server, domain, gpus/group_id)`，可跨模型复用。
5. 多卡（`cards>1`）模型保留同机整组申请；共享域租约按同卡集/兼容卡形状复用（TTS/ASR 单卡所有模型互通；IMG/VID 同卡形状模型互通，不把多卡租约拆给单卡模型）。
6. 域内模型切换由现有 `queue_sched`/hot/加载卸载逻辑完成；不改各域“干完退租”/缓存租约策略。
7. 旧模型级 group_id/shape 的 active/unknown 租约不自动改写，安全 fail-closed；部署维护窗口前释放旧活跃租约，升级三机同窗口完成，禁止混版运行。

## 任务拆分

### Task 1：中心域级租约核心
- `placement.py`：`make_group_id(domain, gpus)`；`group_candidates` 用域级 gid；新增 canonical lease shape 辅助函数；注释/心跳语义。
- `placement_runtime.py`：新增 `normalize_lease_shape`/域级 lease shape 解析；placement 记录保存 lease shape + 模型 profile；adopt/commit/validate/release claim/orphan 使用租约 shape 校验 gpus/domain/group_id，不再要求 lease workers/mem 等于模型 profile；保留 placement.model 校验。
- `app.py` 中心：`_placement_acquire_candidate` 用 canonical lease shape 创建/复用租约；`_cluster_placement_candidates`/`_forward_capable_*` active 租约按域级 gid/gpus/shape 跨模型复用；cycle 游标按域（步长仍用请求模型 effective_workers）；心跳共享 gid；旧租约兼容 fail-closed。
- 测试：`test_placement_shapes.py`、`test_placement_runtime.py`、`test_placement_capacity.py`、`test_cluster_heartbeat.py`、`test_cluster_leases.py`、`test_placement_candidates.py` 等新增跨模型复用/lease shape/旧租约用例。

### Task 2：TTS 节点域级租约支持
- `app.py` 节点 TTS：`_tts_group_binding_plan`/`_tts_adopt_placement`/`_tts_group_install_adopt_locked`/`_tts_group_new_entry_locked` 支持同 lease 多模型、per-model specs/workers；`_tts_group_forward_headers`/网关请求按请求模型发送 `X-Aster-Model` 与模型 workers/mem；`_tts_internal_group_resolve`/`_tts_request_group_context` 不绑单模型；释放/卸载/核验/心跳/配置收敛覆盖租约上所有模型。
- `tts_multi/gateway.py`：`make_group_id` 调用同步；确认 scope 以请求模型+域级 gid/gpus 工作，跨模型切换卸载旧模型、同 gid 多模型状态/释放正确。
- 测试：`test_tts_placement_groups.py`、`test_tts_gateway_groups.py`、`test_tts_gateway_sched_groups.py`、`test_qwen_proxy_groups.py`、`test_group_ready_preflight.py` 等新增同租约切模型用例。

### Task 3：ASR/IMG/VID 节点域级租约支持
- ASR：`_asr_group_binding_plan`/entry/adopt/headers/释放核验/心跳支持同 lease 多模型；`asr_multi/gateway.py` gid/scope/unload/queue 适配。
- IMG/VID：`_img_group_binding_plan`/entry/adopt/plan 切换/释放核验/心跳支持同 lease 多模型同卡形状复用；ComfyUI/直连/实例池按请求模型重算 plan。
- 测试：`test_asr_*`、`test_img_placement_adopt.py`、`test_video_forward_auth.py`、`test_final_fix_*` 等。

### Task 4：完整测试、审查、文档、版本、部署
- 聚焦测试 + 完整 pytest（基线 10 失败）。
- 独立审查每任务；修复后复核 Approved。
- 文档：更新 `docs/superpowers/specs/2026-12-17-multi-server-placement-design.md`、`docs/GPU卡池多机调度方案-2026-12-14.md`、`docs/IMG-VID-TTS按组租卡运行规则-2026-12-17.md`、`docs/ImageHub调用说明.md`、README/NOTICE；版本 `0.40.17`。
- push → 维护窗口部署 50/71/70（先释放旧 active 租约）→ 验收 → release → 更新 NOTICE 部署记录。

## 执行结果（2026-12-19，已完成并部署 50/71/70）

- **代码与提交**：代码 HEAD `3410a16`（分支 `feat/gpu-pool-p1`），版本 `APP_VERSION=0.40.17`、`APP_BUILD=2026-12-19`；提交链：`e6e06fa` 中心域级租约核心、`85ee869` TTS、`dc13a90` ASR、`ae15697` TTS 安全修复、`5575804` 域级租约文档、`0c3f258` IMG/VID、`3410a16` release/测试隔离。
- **审查**：Task 1 中心、Task 2 TTS、Task 3A ASR、Task 3B IMG/VID、文档审查及 TTS 安全审查均经修复后 Approved；无剩余 Critical/Important。
- **测试**：完整 pytest（`3410a16`）`10 failed / 2020 passed / 631 subtests passed`，失败恰为既有基线（library_perf 2、tts_bff 2、tts_history 6）；新增聚焦测试文件 `tests/test_asr_domain_lease_multimodel.py`、`tests/test_img_domain_lease_multimodel.py`，TTS 大量新增用例；修复 IMG 测试 fixture 隔离。
- **部署**：维护窗口 `/tmp/aster-win-0417.qF3qyx`；engage drain `srv-d314847b`/`srv-70` → 释放旧模型级空闲 TTS 租约（70 `lease-00c681b8a5f8` epoch171、`lease-4c3585d0410d` epoch172；71 `lease-78a7b076a0eb` epoch193）→ 验证空闲 → 部署 50/71/70（备份后缀 `.bak-20261219-0.40.16-before-3410a16`）→ 部署后 verify idle 3 次 → release 恢复 `drain=false`。三机 `/api/version=0.40.17`、文件哈希一致、服务 active；启动日志仅既有告警（50 旧 IMG 历史回填多节点拒绝猜测；71/70 `ss` 缺失绑定自检；71 初始 TTS 网关快照不可达既有日志）。
- **生产验收**：release 后 VoiceHub 因域级租约恢复，`/api/tts/gw/api/voices/clone` 13:31:29 起连续 200（此前持续 499/503），生成 WAV/chunk 恢复；当前 active 域级 TTS 租约 3 条，`group_id` 为域级（如 `grp-772a58a7...` 在 70/71 gpu0 相同，`workers=1` canonical），旧模型级 grp 已清零；`drain=false` 已恢复。
- **遗留注意**：旧模型级租约需释放后升级，禁止新旧混版运行；生产若仍需人工确认 VoiceHub 后续 batch 完成，可作为观察项继续跟进。详见 `NOTICE`。
- **后续状态**：当前生产 0.40.24（2026-12-19，代码 HEAD `9e91110`；0.40.24 官方清单含 PA 5562 + 0.40.23 GB 级大文件流式与 Agent 0.7.4 + 0.40.17 域级租约基础 + 0.40.18/0.40.19 UI + 0.40.20 不再启动预加载 + 0.40.21 IMG/VID/ASR/TTS 统一按 GPU 组整组空闲 15 秒退租 + 0.40.22 71 GPU0 MinerU 优先级让路，详见 NOTICE 与 `docs/域级租约规则-2026-12-19.md` §5/§6）；域级租约基础规则不变。
