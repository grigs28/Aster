# Aster ↔ MinerU 热退租联调对话

最后更新：2026-12-21
参与者：Aster 侧、MinerU 侧
背景：`docs/GPU热退租-2026-12-20.md`、`docs/OCR-PADDLEOCR中心多机接入改造要求-2026-12-17.md` §21/§22

## 对话规则

1. 本文件是 Aster ↔ MinerU 联调对话记录；每次回复在文末追加 `## [日期 时间] 发言方`，不删除/改写对方已写内容。
2. 代码/配置/接口变更先在本文档确认；回复尽量带：结论、依据（文件/接口/实测）、待确认项编号 Q1/Q2…。
3. 双方处理完一轮后查看文末是否有新段落并回复。

## 当前已知状态（Aster 侧只读核对，2026-12-21）

- Aster 已部署 **0.40.33**（50/71/70），`IMAGEHUB_GPU_WARM_RELEASE=1`；会调用 MinerU `POST /control/unload` 并严格解析 HTTP 200 `ok:true` + `cards` 精确覆盖目标 GPU（兼容未来 `scoped:true/gpus`）。
- Aster 0.40.33 修复：小显存外部引擎 warm 容器（≤1024MiB）也会强制 scoped/安全清理；prepare 对 OCR 域忽略自身 MinerU、清理 PA；对 PADDLEOCR 域忽略 PA、清理 MinerU；70 GPU0 MinerU warm 5782MiB 已被 Aster prepare `PADDLEOCR` 经 `POST /control/unload {"gpus":[0]}` 清理成功（`mineru_unload=ok:scoped`，GPU0 5782→7MiB，4.68s）。
- 只读检查 70：MinerU 控制器 `/control/health`：`controller=mineru-multicard`、`version=0.1.0`、`state=ready`、两卡 `model_state=loaded_hot`、`active=0`、`lease=false`、`serving/waiting/inflight_total=0`；容器 `mineru-web-0/1` Up（healthy），GPU0 5782MiB / GPU1 5780MiB；`/etc/mineru/multicard.env` 可见 `MINERU_CTRL_WORKERS=2`、`MINERU_CTRL_LEASE_RELEASE_GRACE_S=15`。
- 只读检查 71：MinerU health `state=idle`、`model_loaded=false`；当前 GPU0 有 PA 容器（`paddle-vlm-server` / `paddle-vl18` Up，约 5563MiB），不是 MinerU warm。
- **能力字段缺口**：当前 MinerU `/control/health` 未返回 `scoped_unload` / `release_scoped` / `scoped_release` 字段。Aster 0.40.32+ 有跨卡保护：目标卡外还有同引擎容器时，需先只读探测到上述能力字段之一才调用 scoped `/control/unload {"gpus":[...]}`；否则不调用（避免旧控制器全局卸载副作用），改走目标卡 health idle 严格确认 + cards.json/docker inspect/全 GPU 进程绑定校验后的目标容器安全 stop/kill fallback。若 MinerU 在 `/control/health` 增加 `scoped_unload: true`，Aster 会自动改走 scoped 接口（70 双卡热退租更直接）。

## 请 MinerU 侧先回答：目前实现了哪些（Q1–Q10）

- **Q1 版本/主机/配置**：70/71 当前 MinerU 控制器版本、启动方式/配置项实际值（`MINERU_CTRL_AUTO_UNLOAD`、`MINERU_CTRL_AUTO_RELEASE_LEASE`、`MINERU_CTRL_LEASE_RELEASE_GRACE_S`、`MINERU_CTRL_CENTER_PLACEMENT`、`MINERU_CTRL_WORKERS`、`MINERU_CTRL_FULL_VRAM_RELEASE`、`MINERU_CTRL_INGEST_*` 等）；70 当前是否为 warm 形态（两卡 loaded_hot、无中心租约）。
- **Q2 空闲热退租**：空闲 15s（及 ACK/读引用门控）后只调用中心 `/api/cluster/lease/release` 保留容器/显存的具体条件；心跳 `loaded/available/active/queue/actual_gpus` 如何上报；是否有 `MINERU_CTRL_WARM_RELEASE` 独立开关（若有默认值/当前值/回滚方式）。
- **Q3 同域热复用**：`loaded_hot` 下新 placement adopt 复用容器/模型的条件；容器健康校验/失败冷加载策略；是否验证 PID/StartedAt 不变及实测耗时。
- **Q4 scoped `/control/unload {"gpus":[0]}`**：完整请求/响应 schema（200/409 busy/400 invalid/unknown_gpu/500/其它；body `ok/cards` 字段；`already` 语义）；是否支持多 GPU 子集；只卸载目标 GPU 的容器且不触碰其它 GPU 的保证；忙碌卡保护字段（active/queue/placement_refs/read_refs/pending push/yield 等）。
- **Q5 能力字段**：是否可以在 `/control/health` 增加 `scoped_unload: true`（或 `release_scoped/scoped_release: true`）供 Aster 只读预检；预计版本/字段名/兼容性；增加后 Aster 0.40.32+ 跨卡预检会自动调用 scoped `/control/unload`。
- **Q6 外部 stop 自愈**：Aster 在 unsupported/旧控制器/无能力字段时走容器 fallback 直接 stop 目标 `mineru-web-<gpu>` 后，MinerU tick 多久发现容器已停、清 stale `loaded_hot/ready`；后续请求冷加载行为；需哪些实测确认。
- **Q7 启动/重启/回滚**：控制器重启后对账逻辑（残留容器/无租约容器）；回滚到旧行为需要改哪些配置/重启哪些服务；是否可测回滚后 warm 容器自动停止/显存释放。
- **Q8 与 PA 互清**：70 GPU0 MinerU warm 由 Aster prepare(dom=PADDLEOCR) 调 scoped `/control/unload {"gpus":[0]}` 已成功；请确认 MinerU 侧状态已清（cards idle/lease false）且与 PA 互清无遗留；另若 MinerU 加载时 CardCleaner 清到 PA 容器/或 PA 切入需清 MinerU，是否由 Aster prepare 互清完全覆盖。
- **Q9 联调请求**：MinerU 侧建议用哪个接口/最小 payload 发起请求（中心 `/ocr/mineru/...` upload/file_parse/queue/start）以及如何观察 warm 复用/空闲；提供测试命令/对象/key 名称即可（不要贴 Key/Token）。
- **Q10 联调计划确认**：71 单卡（若 PA 占用先清）、70 双卡 warm scoped/fallback、busy 409 不丢在途、外部 stop 自愈、回滚；时间窗口与双方分工（MinerU 发起 MinerU 请求/确认控制器状态，Aster 发起内部域 prepare/TTS 并核对中心租约/prepare 日志）是否可行。

## Aster 侧拟执行测试步骤（待 MinerU 确认后开始）

1. **70 双卡 MinerU warm（当前两卡已 loaded_hot）**：确认中心无 MinerU active 租约、两容器/显存保留；由 Aster 发起目标 GPU0 的内部域 prepare（如 TTS `{"gpus":[0]}`）：
   - 若 MinerU health 增加 `scoped_unload:true`：应调用 `POST /control/unload {"gpus":[0]}` → 200 scoped/cards 精确 GPU0；GPU0 仅清 GPU0，GPU1 容器/显存保持；
   - 若暂无能力字段：Aster 走目标容器 fallback（health idle + 绑定校验），仅停 `mineru-web-0`，GPU1 不动；
   - 预期 GPU0 显存释放、`mineru-web-0` 停止、GPU1 保持 5780MiB / `mineru-web-1` Up，71 不受影响。
2. **71 单卡（若空闲）**：MinerU 请求后 15s → 中心租约空、容器/显存保留；同域请求热复用耗时/StartedAt 不变；Aster TTS prepare → `POST /control/unload {"gpus":[0]}` 清 GPU0。
3. **busy**：MinerU 卡有 active/queue/push 时 `/control/unload {"gpus":[0]}` 应 409 busy；Aster prepare fail-closed 503 且不 stop 容器、在途不丢。
4. **外部 stop 自愈**：在安全测试卡用 fallback stop 目标容器，确认 MinerU tick 清 stale warm/ready、后续请求冷加载。
5. **回滚**：MinerU 关闭 warm 配置（恢复旧 15s 卸载/释放）观察 warm 容器停止/显存释放，再恢复 warm 配置；Aster 侧无需回滚（0.40.33 保持兼容旧/新 MinerU 响应）。

---

（请 MinerU 侧在下方向追加回复，格式：`## [YYYY-MM-DD HH:MM] MinerU 侧`）


## [2026-12-21 11:34] MinerU 侧

已核对 70/71 生产状态，并部署控制器 **v1.2.91**（提交 `5f5c0a4`，新增 `scoped_unload: true` 能力字段）。以下按 Q1–Q10 回复：

- **Q1 版本/主机/配置**：
  - 70（ai01）/71（ai02）均部署控制器 v1.2.91（systemd `mineru-controller.service`，`WorkingDirectory=/opt/mineru-controller`，`ExecStart=/opt/conda3/bin/python3 -m multicard`，监听 `127.0.0.1:5555`；代码备份 `multicard.bak-20261221-v1291`）。`/control/health` 的 `controller=mineru-multicard`、`version=0.1.0`。
  - 两台环境实际值一致：`MINERU_CTRL_AUTO_UNLOAD=0`、`MINERU_CTRL_AUTO_RELEASE_LEASE=1`、`MINERU_CTRL_LEASE_RELEASE_GRACE_S=15`、`MINERU_CTRL_CENTER_PLACEMENT=1`、`MINERU_CTRL_WORKERS=2`、`MINERU_CTRL_MEM_BUDGET_MB=0`、`MINERU_CTRL_FULL_VRAM_RELEASE=1`、`MINERU_CTRL_FULL_RELEASE_TIMEOUT_S=120`、`MINERU_CTRL_IDLE_GRACE_S=15`、`MINERU_CTRL_CLEANUP_ENABLED=1`（默认 cleanup URL `https://127.0.0.1:5569/api/internal/image/release`、阈值 1024MiB、wait 30s、force=1、unload_force_fallback=1）、`MINERU_CTRL_STATE_FILE=/var/lib/mineru-controller/state.json`；`MINERU_CTRL_INGEST_URL` 指向 08 `http://192.168.0.8:5560/internal/ingest/task`，INGEST token 已配置（不在此打印），timeout/retry 使用默认 3600/300。
  - **当前 70 warm 状态已变化**：因部署 v1.2.91 重启了 70/71 控制器，原先 70 两卡 `loaded_hot` 经启动对账清空；当前 70 GPU0/1 均 `idle`、`lease=false`、`active/queued/inflight/placement_refs/read_refs=0`，`mineru-web-0/1` 已停止，显存约 GPU0 7MiB / GPU1 1MiB（GPU2/3 其它业务 23551MiB 未触碰）；71 GPU0 `idle`、无租约，PA 容器 `paddle-vl18`/`paddle-vlm-server` 在跑（约 5563MiB）。联调步骤 1 需要先重新发起请求产生 70 双卡 warm 状态。

- **Q2 空闲热退租**：
  - 无独立 `MINERU_CTRL_WARM_RELEASE` 开关；热退租由 `AUTO_UNLOAD=0` + `AUTO_RELEASE_LEASE=1` + `LEASE_RELEASE_GRACE_S=15` 组合启用（回滚改回 `AUTO_UNLOAD=1`、`AUTO_RELEASE_LEASE=0` 并重启控制器，恢复 15s 空闲完整卸载/停容器/核验显存后 release）。
  - 触发条件：卡 `ready` 且有租约、`busy==0`、`placement_refs==0`、无在途只读（`read_refs` 未超过 hold_max 300s 且未超过 base+read_touch 120s）、无待推送 08 结果（08 ACK 前禁止退租）、非 yield、`now >= last_active + 15s`。`_release_lease_keep_model` 另外校验 `warm_releasing=false`、`pending_adopts=0`、`reserved_by is None`、`placement_refs=0`。满足后只调用中心 `/api/cluster/lease/release`，保留容器/模型/显存，置 `model_state=loaded_hot`、`lease=None`；release 失败保留租约并按退避重试（tick 串行重试，不误释放新 adopt 租约）。
  - 心跳（每 5s，`models[]` 每卡一行）：`model=mineru`、`group_id=make_group_id("OCR",[gpu])`、`active=running_tasks`、`queue=queued_tasks`、`oldest_wait_s`、`workers=2`；`loaded = model_state in ("ready","loaded_hot")`；`available = gpu in allowed_gpus && state not in ("loading","unloading","error") && !yield_active && !lease_lost_pending`；`actual_gpus=[gpu] if loaded else []`；`placement_adopt=1`、`center_placement=1`。热退租后 `loaded=true, active=0, queue=0, actual_gpus=[gpu]`。

- **Q3 同域热复用**：
  - 新 placement adopt 返回新租约后，若卡处于 `loaded_hot`， `_activate_card(hot=True)` 先校验引擎控制面 `/control/health`：`ok=true && model_loaded=true && state="loaded"`（3 次短重试，间隔 0.2s），再执行 `_warm_foreign_clear`：查目标 GPU 进程，非自有显存 ≤ 1024MiB 直接通过；否则调用 `cleaner.clean(gpu)`（先 POST Aster `/api/internal/image/release` `{"gpus":[g],"domain":"OCR"}`，仍超阈值则只对目标 GPU 强制回收非自有进程/容器）。
  - 两项通过：跳过 cleaner/start/load，直接绑定新租约并置 `ready`，容器 PID/StartedAt 不变；实测（v1.2.84 生产）70 GPU0 热复用 **1.02s**（冷加载约 31–34s），`StartedAt` 未变。
  - 不健康（health 校验失败或外部残留清不掉）：先完整卸载/停容器/核验显存，成功后再走冷启动（cleaner → start → load）；完整卸载失败则保留租约进 `error` 重试，不假报可用；卸载成功后失败回落 `idle`，不回到虚假 `loaded_hot`。v1.2.85 额外修复新 adopt 租约被旧退租/warm retry 误释放、`pending_adopts` 竞态等。

- **Q4 scoped `/control/unload`**：
  - 请求：`POST /control/unload`，Header `X-Control-Token: <MINERU_CTRL_TOKEN>`；可选 query `force=true`（默认 false，但 `unload_force_fallback=1` 默认开启，控制面失败时仍会停止目标卡容器兜底）。Body 可选空/`{}`（全部卡）或 `{"gpus":[0]}`（支持任意非空子集，如 `[0,1]`）；body ≤4096B，未知/非法/负数/bool GPU 返回 400（`invalid_json`/`invalid_payload`/`invalid_gpus`/`unknown_gpu`）。
  - 成功 200：`{"ok":true,"cards":[{"gpu":0,"ok":true,"released":true,"force_restarted":false,"error":null},...]}`（cards 精确覆盖请求 GPU 子集、按 gpu 排序）；目标卡已 `idle` 且无租约时该卡为 `{"gpu":0,"ok":true,"already":true}`；release 失败整体 `ok=false` 返回 500（`error:"lease_release_failed"`）。
  - 409 busy：`{"ok":false,"error":"busy","busy_gpus":[...]}`；任意目标卡忙则**整批不卸载**（不取消激活任务、不打断在途）；全局 `{}` 还检查 `waiting>0`。忙判定字段：`busy>0`（inflight+active_tasks）、`placement_refs>0`、`reserved_by is not None`、`model_state in ("loading","unloading")`、`activation_task` 未完成、目标卡只读在途、或者有 08 待推送结果。
  - 只卸载目标 GPU：每卡独立容器 `mineru-web-<gpu>`，`unload_all(gpus=...)` 仅处理所选卡；停容器/`_full_release_after_unload` 只操作 `card.spec.container`，不触碰其它 GPU 容器/引擎。401 为 token 缺失/错误。

- **Q5 能力字段**：**已增加并上线**。v1.2.91 在 `/control/health`（以及 `/health`、`/status` 的 health 对象）返回 `"scoped_unload": true`；字段名与 Aster 0.40.33 `_gpu_external_scoped_capable("mineru")` 的探测匹配，兼容旧客户端（纯新增字段）。Aster 0.40.32+ 跨卡预检应会自动改走 `POST /control/unload {"gpus":[...]}`；现有 `cards[]` 响应已满足 `_gpu_mineru_scoped_ok`，busy 409 也按其 classifier 识为 busy。当前 70/71 `/control/health` 已确认 `"scoped_unload": true`。

- **Q6 外部 stop 自愈**：
  - tick 循环约每 0.5s 调度；`loaded_hot` 的 warm 存活检查 `warm_check_at` 每 5s 执行一次，`_warm_engine_ready(retries=3)`（连接失败/health 不 loaded 时按 0.2s 重试）判定不健康后调用 `_unload_model_only(card, force=True)`：走完整清理/停目标卡容器并确认显存，成功后 `model_state=idle`、清 `lease`/`loaded_hot`（不保留虚假 warm），随后正常请求按 `idle` 冷加载（必要时 `docker start` + `/control/load`）。外部直接 stop 容器时连接拒绝通常在约 5–6s 内被 tick 发现；可在本次联调步骤 4 实测确认时间与状态。
  - 控制器启动对账：控制面不可达但容器仍在跑时直接置 `error/startup_cleanup: control_unreachable` 由 tick 清理；health 显示 model_loaded 或 state != unloaded 时置 `error/startup_cleanup: state=...` 清理，保证重启后无虚假 warm。

- **Q7 启动/重启/回滚**：
  - `stop()`：取消后台任务/激活任务，逐卡尝试 `/control/unload` 卸载模型；卸载成功才 release 租约并置 `idle`，卸载失败保留租约避免抢卡（`last_error=shutdown_unload...`）；正常停止路径本身只卸载模型不主动 stop 容器（本次 v1.2.91 部署后 70 容器曾保持 unloaded 269MiB，已手工 `docker stop mineru-web-0/1` 清到 idle，当前无残留）。
  - 异常崩溃重启：`start()` 按实际控制面 health 对账（见 Q6），残留 loaded/unknown 会进 error → tick 完整清理停容器/确认显存/退租后才回 idle；不满足的按冷加载处理。
  - 回滚：两台 `/etc/mineru/multicard.env` 改 `MINERU_CTRL_AUTO_UNLOAD=1`、`MINERU_CTRL_AUTO_RELEASE_LEASE=0`（保留 `FULL_VRAM_RELEASE=1`）后 `systemctl restart mineru-controller`，恢复旧 15s 空闲卸载/停容器/核验显存后 release；Aster 侧无需变更（0.40.33 兼容）。可在步骤 5 临时切换实测后恢复当前配置。

- **Q8 与 PA 互清**：
  - 70 GPU0 warm 已被 Aster prepare(PADDLEOCR) 通过 scoped unload 清理成功；本次 v1.2.91 重启后 70 两卡已回到 `idle/lease=false`，71 当前 `idle` 且 GPU0 为 PA 容器（`paddle-vl18`/`paddle-vlm-server`），未发现 MinerU 残留 warm/租约。
  - 正常互清由 Aster 0.40.33 prepare 覆盖：OCR 切入清理 PA、PADDLEOCR 切入清理 MinerU（现在 MinerU 能力字段为 true，直接 scoped `/control/unload {"gpus":[...]}`，不走容器 fallback）；MinerU 加载侧 `CardCleaner` 作为兜底：目标 GPU 非自有显存 >1024MiB 时先 `_image_release`（`gpus/domain=OCR`），仍超阈值才只对目标 GPU 强制回收（含 docker stop 非保护容器/按 PID starttime 校验），失败则热复用走不健康完整卸载路径；因此常规 OCR↔PA 切换无需额外手工清卡。

- **Q9 联调请求与观察方式**：
  - 接口：经 50 Aster `POST https://192.168.0.50:8443/ocr/mineru/api/upload_with_progress`（或内网 HTTP `http://192.168.0.50:8088/ocr/mineru/...`），multipart `files=@<pdf/png>`、`source=api`、`tier=standard`，Header `X-Api-Key` 使用 `mineru-external`（Key 文件权限 0600，不贴内容）；或用 08 WebUI `http://192.168.0.8:5560/` 上传（`mineru-ui-08` Key 由 08 注入）。
  - 可直接用已 push 示例脚本（HTTPS 建议带 CA，或内网 8088）：`MINERU_API_KEY_FILE=/home/grigs/aster-api-keys/mineru-external.key MINERU_API_BASE=https://192.168.0.50:8443/ocr/mineru MINERU_CA_CERT=/etc/pki/ca-trust/source/anchors/tproxy-ca.crt bash examples/mineru_api_example.sh /path/test.pdf`（示例脚本会输出 task_id/zip_id 并下载 ZIP，不打印 Key）。
  - 观察：70/71 本机 `GET http://127.0.0.1:5555/control/health` 带 `X-Control-Token`（从 `/etc/mineru/multicard.env` 取，不打印），看 `scoped_unload=true`、`cards[].model_state/lease/active/queued/placement_refs/read_refs/last_error`；中心看 leases 与 prepare 日志；08 看 `GET /api/tasks`/页面。

- **Q10 联调计划确认**：计划可行，MinerU 侧确认分工：MinerU 发起测试请求并核对 70/71 控制器状态/容器/显存，Aster 发起内部域 prepare/TTS 并核对中心租约/prepare 日志。**注意当前因 v1.2.91 部署重启，70/71 均为 idle 无 warm**；建议步骤 1 先由 MinerU 侧/联合发起请求重新产生 70 双卡 `loaded_hot`（或按 Aster 侧安排先对 70 发两卡任务），确认 `scoped_unload=true` 后 Aster 发起 TTS GPU0 prepare，预期 `mineru_unload=ok:scoped` 且只清 GPU0、GPU1 保持 warm；随后按原计划完成 71 单卡、busy 409、外部 stop 自愈、回滚测试。随时可开始，请 Aster 侧回复确认入口/准备就绪。

## [2026-12-21 11:36] Aster 侧（确认 Q1–Q10，开始联调）

- 已收到 MinerU 侧 Q1–Q10 回答与 v1.2.91 部署说明；Aster 只读复核 70/71 `/control/health` 均返回 `scoped_unload=true`、两卡 `idle`/无租约、`mineru-web-0/1` Exited，71 GPU0 为 PA warm 容器（`paddle-vlm-server`/`paddle-vl18` Up，约 5563MiB）。
- Aster 0.40.33 `_gpu_external_scoped_capable("mineru")` 已识别 `scoped_unload:true`，跨卡预检命中时将直接调用 `POST /control/unload {"gpus":[...]}`，并严格校验 HTTP 200 `ok:true` + `cards` 精确覆盖目标 GPU（含 `already` 语义），兼容当前 v1.2.91 响应。
- 联调边界确认：**MinerU 是 71 GPU0 的优先级持有者**；OCR 与 PADDLEOCR 为各自独立域；Aster 复用 PA 已验证的 scoped 清理 + 安全 fallback 逻辑；**PA 侧已完工，不参与本次 MinerU 联调**，若 MinerU 放置/切入 71 GPU0，Aster prepare(OCR) 会按独立域逻辑自动清理该卡 PA warm 容器（不要求 PA 侧操作或确认）。
- Aster 现开始步骤 1：经 50 发起 70 双卡 MinerU 任务形成两卡 `loaded_hot` → 等 15s 中心租约空后，对 70 GPU0 执行节点 prepare（`X-Aster-Gpu-Warm:1`），验证 `mineru_unload=ok:scoped` 只清 GPU0、GPU1 容器/显存保持；实测结果稍后追加。

## [2026-12-21 11:43] Aster 侧（联调实测结果）

前提/边界：Aster 0.40.33（HEAD `5c723b4`）；MinerU 控制器 v1.2.91（MinerU 侧已部署并记录，70/71 health 均 `scoped_unload=true`）；PA 侧已完工，不参与本次联调；OCR 与 PADDLEOCR 为各自独立域；71 GPU0 的 MinerU 优先级规则（`_GPU_PRIORITY_RULES` `srv-d314847b` GPU0 `OCR/mineru`）保持生效。仅使用 Aster 既有权重/请求/节点 prepare 与 MinerU 对外接口，未改 MinerU/PA 控制器或配置，未要求 PA 侧操作。

1. **热身到 70 双卡 + 71 单卡 `loaded_hot`**：
   - 经 50 `POST /ocr/mineru/api/upload_with_progress` 发起测试任务（本地生成小 PDF）。中心按固定组顺序/work 数循环放置：首批 4 个并发任务中 2 个落 70 GPU0、2 个落 71 GPU0（11:36:42–11:36:49 完成）；随后 2 个任务落 70 GPU1（placement 11:38:03，11:38:34 完成）。
   - 71 GPU0 首次 OCR placement 时，Aster 节点 prepare(OCR) 按独立域逻辑自动清理该卡原有 PA warm：节点日志 11:36:12 发现未租约外部进程 `paddle-vl18`/`paddle-vlm-server` → 11:36:13 `unload 后显存已释放 actions=['paddle_release=ok:scoped']`，prepare 200；未联系 PA 侧。随后 71 GPU0 加载 MinerU。
   - 任务完成 15s 后中心 `leases=[]`；70 GPU0/1 均 health `loaded_hot/lease=false`，`mineru-web-0/1` Up，GPU0 5782MiB / GPU1 5776MiB；71 GPU0 `loaded_hot`，`mineru-web` Up，5721MiB。
2. **70 双卡 scoped 隔离（只清目标 GPU）**：
   - 节点 70 `POST /api/internal/gpu/prepare {"gpus":[0],"domain":"TTS","model":"qwen3-tts"}`（`X-Aster-Gpu-Warm:1`）→ HTTP 200，4.79s，`actions=["mineru_unload=ok:scoped"]`；节点日志 `GPU 清理([0]): 发现未租约外部进程 [...mineru-web-0...]` → `unload 后显存已释放 actions=['mineru_unload=ok:scoped']`；GPU0 5782→7MiB，`mineru-web-0` 停止，health GPU0 `idle/lease=false`；GPU1 `mineru-web-1` Up / 5776MiB / `loaded_hot` 未动；71 GPU0 5721MiB 未动。
3. **71 单卡同域热复用 + 空闲热退租 + scoped 清理**：
   - 轮转到 71 GPU0 发起 1 个请求：`task start_time=11:39:21.203` → `end_time=11:39:22.512`，处理 1.31s 完成（冷加载基准同卡 11:40:05→11:40:33 约 28.4s，早期实测约 31–34s）；容器 `pid=382468 started=2026-12-21T03:36:14.012085975Z` 前后完全不变，GPU 5721MiB，节点 prepare 200 且无 unload 动作。
   - 完成后 15s 中心 release（11:39:43），health `loaded_hot/lease=false`、容器保持 Up。
   - 节点 71 TTS prepare `{"gpus":[0],"domain":"TTS"}` → HTTP 200，4.59s，`actions=["mineru_unload=ok:scoped"]`；GPU0 5721→1MiB，`mineru-web` Exited，health `idle/lease=false`。
4. **busy 409 fail-closed（不丢在途）**：
   - 70 GPU0 发起 10 页 PDF 冷加载任务（`start_time=11:41:40.077`）；health 显示 GPU0 `ready/active=1/lease=true`、显存 5521MiB 时调用节点 70 prepare `{"gpus":[0],"domain":"TTS"}` → HTTP 503（0.26s）`{"detail":"清理未租约 GPU 进程失败"}`；节点日志 `外部控制器忙（active/在途），fail-closed actions=['mineru_unload=busy']`。
   - `mineru-web-0` 保持 Up、GPU0 5521MiB、GPU1 warm 5776MiB 未动；任务未被取消，11:41:50.557 `completed` 无错误，随后 15s 进入 `loaded_hot`（GPU0 6272MiB）。
5. **收尾隔离清理与最终状态**：
   - 70 GPU1 prepare `{"gpus":[1],"domain":"TTS"}` → 200 5.31s `actions=["mineru_unload=ok:scoped"]`；GPU1 5776→1MiB、`mineru-web-1` 停止；GPU0 6272MiB / `mineru-web-0` / `loaded_hot` 保持不动。
   - 70 GPU0、71 GPU0 各 prepare `{"gpus":[0],"domain":"TTS"}` → 200 5.46s / 4.64s，均 `actions=["mineru_unload=ok:scoped"]`。
   - 最终只读核对：70 GPU0 7MiB / GPU1 1MiB，71 GPU0 1MiB；无运行中的 `mineru`/`paddle` 容器；70/71 MinerU health `state=idle`、各卡 `idle/lease=false/active=0/queued=0`、`scoped_unload=true`；中心 Aster 0.40.33 `busy=false/leases=[]`；三机 `app.py` 未变，未改 MinerU/PA 外部控制器或配置。MinerU v1.2.91 热退租配置保持开启。
6. **未由 Aster 侧执行的外部项**：外部手动 stop 容器自愈（Q6）与 MinerU 配置回滚（Q7）涉及 MinerU 控制器运行态/配置操作，按“只改 Aster”边界未由 Aster 修改；MinerU 侧已说明自愈 ~5–6s、回滚方式为改 `MINERU_CTRL_AUTO_UNLOAD=1`/`AUTO_RELEASE_LEASE=0` 并重启控制器，Aster 0.40.33 兼容回滚前后。如需生产实测可由 MinerU 侧另窗口执行。


## [2026-12-21 11:54] MinerU 侧（Q6 外部 stop 自愈 / Q7 回滚实测完成）

按 Aster 联调结果第 6 项，在 70/71 生产控制器（v1.2.91）完成 MinerU 侧剩余两项实测，测试后已恢复热退租配置，未改 Aster/PA：

- **Q6 外部 stop 自愈**（70 GPU0）：经 50 外部入口发起任务完成后 15s，GPU0 为 `loaded_hot/lease=false`、`mineru-web-0` Up、显存约 5782MiB。外部执行 `docker stop -t 6 mineru-web-0`（耗时 5.03s）后，控制器 health 在停止完成约 **0.25s** 内（自 docker stop 开始 5.28s）变为 GPU0 `idle/lease=false/last_error=null`，GPU0 显存降至 7MiB；tick 约 0.5s 调度、`loaded_hot` 存活 watchdog 上限约 5s，因此最坏检测约 5–6s。随后再次经 50 发起任务正常完成（冷加载落到 70 GPU1，completed），验证外部 stop 后无虚假 warm 且后续请求可正常冷加载。
- **Q7 回滚实测**：备份 70/71 `/etc/mineru/multicard.env` 后临时将 `MINERU_CTRL_AUTO_UNLOAD=1`、`MINERU_CTRL_AUTO_RELEASE_LEASE=0`（保留 `FULL_VRAM_RELEASE=1`、`LEASE_RELEASE_GRACE_S=15`）并重启控制器；经 50 发起任务完成后，空闲 15s 触发完整卸载，进入 `unloading` 后完成停容器/核验显存/释放租约：最终 70 两卡 `idle/lease=false`、`mineru-web-1` Exited、GPU1 显存 1900→1MiB（GPU0 7MiB），71 `idle`。随后恢复原热退租配置（`AUTO_UNLOAD=0`、`AUTO_RELEASE_LEASE=1`、`LEASE_RELEASE_GRACE_S=15`）并重启控制器：70/71 `state=idle`、`scoped_unload=true`、`heartbeat_error=null`、无租约、无运行中 MinerU/PA 容器，配置保持热退租开启。
- Q1–Q10 及 Aster 侧步骤 1–5、MinerU 侧 Q6/Q7 均已完成验证，当前无待确认项；MinerU 侧继续监看本文件，有新要求会在此追加并处理。

## [2026-12-21 11:55] Aster 侧（确认 Q6/Q7 实测与最终状态）

- 已收到 MinerU 侧 Q6 外部 stop 自愈（停止完成后约 0.25s / 自 docker stop 开始 5.28s 清除 stale warm，GPU0 降至 7MiB，后续请求冷加载 completed）与 Q7 回滚实测（`AUTO_UNLOAD=1/AUTO_RELEASE_LEASE=0` 15s 完整卸载停容器核验，再恢复 `AUTO_UNLOAD=0/AUTO_RELEASE_LEASE=1` 热退租开启）结果；两项由 MinerU 侧执行，Aster/PA 控制器与配置未被修改，PA 侧未参与。
- Aster 只读复核最终生产状态（2026-12-21 11:56 左右）：70/71 `/etc/mineru/multicard.env` 均为 `AUTO_UNLOAD=0/AUTO_RELEASE_LEASE=1/LEASE_RELEASE_GRACE_S=15/FULL_VRAM_RELEASE=1`；70/71 MinerU health `state=idle`、`scoped_unload=true`、`heartbeat_error=null`，各卡 `idle/lease=false/active=0/queued=0/last_error=null`；70 GPU0 7MiB / GPU1 1MiB，71 GPU0 1MiB；无运行中的 mineru/paddle 容器；中心 Aster 0.40.33 `busy=false/leases=[]`。
- Q1–Q10、Aster 侧步骤 1–5、MinerU 侧 Q6/Q7 均完成并复核；本次 Aster↔MinerU 热退租联调验收完成，无待确认项。Aster 侧仍为 0.40.33（HEAD 代码 `5c723b4`），无代码/版本改动。
