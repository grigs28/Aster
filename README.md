# Aster（原 ImageHub）

> 2026-12-27：**0.41.5 已部署 50/71/70（代码 HEAD `1199b33`，`APP_VERSION=0.41.5`/`APP_BUILD=2026-12-26`）**：LLM 模型行新增可选 `aliases` 与“自动获取”（读取 unit `GET /v1/models`），`/v1/models` 同时列出正式名与别名，别名调用解析到正式名放置、请求体原样转发；同表/跨服务器模型/别名冲突 400 拒绝；修复 0.41.4 自动获取路由缺 `import llm_unit`。维护窗口三机上批更新 6 文件（0.41.4，备份 `*.bak-20261227-0.41.3-before-d14f67b`）+ 本批更新 `app.py`/`llm_adapter.py`（0.41.5，备份 `*.bak-20261227-0.41.4-before-1199b33`）。验收：自动获取 3 个模型；`glimmer-1.5-30b` 配别名 `muse-glimmer-1.5-30b`、`gli-1.5` 后 `/v1/models` 三者齐全，8089 匿名调用三者均 200。详见 NOTICE 与 `docs/LLM域接入实施与部署-2026-12-26.md` §7.8–§7.9。

> 2026-12-26：**0.41.3 已部署 50/71/70（代码 HEAD `fec7e35`，`APP_VERSION=0.41.3`/`APP_BUILD=2026-12-26`）**：LLM 专用入口（8444/8089）**apikey 可空**——调用方不需要 API Key（含 `/health`、`/v1/models`），仍受匿名并发/来源磁盘配额与部署闸门约束；unit 自身需要的 API Key 在模型行 `apikey` 配置（可空），节点转发与内部探测注入 `Authorization: Bearer` + `x-api-key`；UI 新增 API Key 列；8443/8088 原接口鉴权不变。三机同窗更新 `app.py`/`index.html`/`llm_schema.py`/`llm_unit.py`/`llm_domain.py`（备份 `*.bak-20261226-0.41.2-before-fec7e35`），中心 version=0.41.3、节点 online、drain=false；LLM+放置 361 passed、完整回归 `10 failed / 2555 passed`（既有基线）。详见 NOTICE 与 `docs/LLM域接入实施与部署-2026-12-26.md` §7.7。

> 2026-12-26：**0.41.2 已部署 50/71/70（代码 HEAD `83b2c8b`，`APP_VERSION=0.41.2`/`APP_BUILD=2026-12-26`）**：修正 LLM 域语义——卡数=`len(gpus)`（卡组由几张 GPU 组成）、**每卡组 worker 数固定 1**（该卡组加载 1 个模型实例）、并发数=模型最大并发 max num（调度容量/work 数）、退租与显存核验按卡数整组处理；放置新增 LLM 分支并拒绝半组/畸形行，其它域不变。三机同窗更新 `app.py`/`index.html`/`llm_schema.py`/`placement.py`/`llm_domain.py`（备份 `*.bak-20261226-0.41.1-before-83b2c8b`），中心 version=0.41.2、节点 online、drain=false；LLM 全套 335 passed、完整回归 `10 failed / 2550 passed`（既有基线）。详见 NOTICE 与 `docs/LLM域接入实施与部署-2026-12-26.md` §7.6。

> 2026-12-26：**0.41.1 已部署 50/71/70（代码 HEAD `3909d0f`，`APP_VERSION=0.41.1`/`APP_BUILD=2026-12-26`）**：LLM 服务器抽屉页签补只读“卡数”列（= 已选 GPU 张数，随 GPU 勾选实时联动；空表 colspan 同步），保存 payload 不变；LLM 全套 335 passed。维护窗口同一 `/tmp/aster-win-llm.WSpHsL`，三机仅更新 `app.py`/`index.html`（备份 `*.bak-20261226-0.41.0-before-3909d0f`），中心 version=0.41.1、节点 online、drain=false。详见 NOTICE 与 `docs/LLM域接入实施与部署-2026-12-26.md` §7.5。

> 2026-12-26：**0.41.0 LLM 域（第 7 个受管域）已部署 50/71/70（2026-12-26 21:54–22:00，代码分支 `feat/llm-domain-20261226` HEAD `f25fc4a`、文档 HEAD `205f58c`；三机同哈希、中心 version=0.41.0/2026-12-26；50 nginx 8444/8089 + SELinux + firewalld 已配置，基础验收通过；70 OCR/PA 外部控制器停摆致闸门心跳例外在文档 §7 记录；待用户指定真实 unit 验收）**（整分支终审 With fixes → 修复波复审全部 ADDRESSED；合并树完整 pytest `10 failed / 2549 passed / 700 subtests`，10 项恰为既有基线；`app.py` 49,395 行，相对 0.40.36 净减 11）：纳管节点 systemd LLM 服务。调度表 = 中心服务器配置 LLM 域模型行（一行 = 一个模型 = 一个 systemd unit，`unit/kind/gpus/port/concurrency/health_path`）；`kind=vllm` 读 `/metrics` 判空闲、`kind=other` 由 systemd 回报 `STATUS=IDLE/BUSY`（unit 需 `NotifyAccess=main`）；空闲只退租不卸载（15 秒宽限）、同卡组被别的域要用时 stop→SIGKILL/docker kill→显存回基线核验；参与 71 GPU0 MinerU 让路；入口专用 8444（HTTPS）/8089（HTTP）原样转发、拒绝名单、`GET /health` 与 `GET …/models` 本地响应，入口全部要求鉴权；支持 OpenAI 兼容/embeddings/rerank/Anthropic `/v1/messages`；未配置时全部空操作；不改 Agent/外部控制器。详见 `docs/LLM域接入实施与部署-2026-12-26.md`、NOTICE。

> 2026-12-24：**0.40.36 已部署 50/71/70（代码 HEAD `52550bd`，`APP_VERSION=0.40.36`；独立审查 Approved；完整 pytest `10 failed / 2210 passed / 637 subtests`，10 项既有基线）**：同域请求先看状态——active 租约未到 work 数（共享 cycle `used_map < effective_workers`）优先继续投放；active 已满或无 active 时，优先给已退租未卸载显存的热缓存组（`hot` 非 True、`loaded=true`、`available=true`、`active=0/queue=0`、`actual_gpus==组卡`）；其余按原固定组顺序/work 循环兜底。维护窗口 `/tmp/aster-win-7oVSBn` 三机部署，sha256 `aff51842bad5f596304f2a8ed2baefd759cbf0a391e1b080e059855671a2ce49` 一致，中心/节点 version=0.40.36/busy=false/leases=[]，release 后 drain=false。详见 NOTICE、`docs/中心租约状态优先级-2026-12-24.md`。

> 2026-12-21：**0.40.35 已部署 50/71/70（代码 HEAD `19cc857`，`APP_VERSION=0.40.35`；独立审查最终 Approved；完整 pytest `10 failed / 2204 passed / 637 subtests`，10 项既有基线）**：修复 0.40.34 sweeper 把中心 placement 标记 120s 自然过期误判为关闭热退租导致 TTS 空闲约 120s 被完整释放；改为中心心跳通过 `X-Aster-Want-Gpu-Warm: 1` 响应头显式返回 `gpu_warm_release` bool（旧响应形状不变），节点 30s TTL 优先使用、旧中心回退 marker；仅本机/中心显式关闭或 TTS switch hold 残留时清理 warm；>120s 长任务仍可进入 warm。维护窗口 `/tmp/aster-win-QMF7Ya` 部署三机，sha256 `7864ce87075c3673f5b77fd51181545e73b3003a160d42b1d10b6d3b794ff1b5` 一致，中心/节点 version=0.40.35、busy=false、leases=[]，release 后 drain=false。详见 NOTICE、`docs/四域租约审查与修复-2026-12-21.md` §5 与 `docs/GPU热退租-2026-12-20.md` §15。

> 2026-12-21：**0.40.34 已部署 50/71/70（代码 HEAD `0b7a568`，`APP_VERSION=0.40.34`；3 位独立审查代理复审 Approved；完整 pytest `10 failed / 2200 passed / 637 subtests`，10 项既有基线）**：修复四域（IMG/VID/TTS/ASR）租约代码审查缺陷——共享 warm release 响应丢失重试与 stale warm 清理、keepalive warm 保护；TTS 异步 job 重复 token 引用泄漏、网关模型路径切换/active 记账、hold token/scope/qwen 切换锁/pending yield；IMG/VID pending yield 孤儿、bind 续期补启与幂等、warm 孤儿/warm 清理；ASR renewer 幂等与 TTL 退避、跨域 mark fail-closed、配置收敛。维护窗口 `/tmp/aster-win-GADRpW` 部署 71/70/50，三机 sha256 `1305b8884660d88e31068a693f0c85e569874dc86554e7e3feac283a95663aef` 一致，中心 version=0.40.34/busy=false/leases=[]，节点 0.40.34/四域 stopped，release 后 drain=false。详见 `docs/四域租约审查与修复-2026-12-21.md`、NOTICE 与 `docs/GPU热退租-2026-12-20.md` §14。

> 2026-12-21：**MinerU v1.2.91 热退租联调通过（Aster 0.40.33，无代码改动）**：MinerU `/control/health` 增加 `scoped_unload:true` 后 Aster 跨卡预检直接走 scoped `/control/unload {"gpus":[...]}`；PA 已完工不参与，OCR/PADDLEOCR 独立域，71 GPU0 MinerU 优先级保持。实测 70 双卡/71 单卡 warm scoped 隔离（TTS prepare 4.6–5.5s `mineru_unload=ok:scoped`）、70 GPU1 单独清卡、71 同域复用 1.31s（冷 28.4s，容器 PID/StartedAt 不变）、busy 409 fail-closed 503（0.26s，在途正常 completed 不丢）、最终 GPU 空闲/health idle/中心 leases=[]；MinerU 侧另完成 Q6 外部 stop 自愈（stop 完成后 0.25s 清 stale warm）与 Q7 配置回滚实测并恢复热退租配置，Aster 只读复核最终配置/health/空闲状态正常，联调验收完成。详见 NOTICE、`docs/OCR-MinerU热退租联调对话-2026-12-21.md` 与 `docs/GPU热退租-2026-12-20.md` §13。

> 2026-12-21：**0.40.33 已部署 50/71/70（代码 HEAD `5c723b4`，`APP_VERSION=0.40.33`；独立审查 Approved；完整 pytest `10 failed / 2175 passed / 637 subtests`，10 项既有基线）**：联测修复——小显存外部引擎 warm 容器（如 PA v6 674MiB）不再因残存阈值跳过 scoped 清理；prepare 对 OCR 域清理其它外部引擎（PA）忽略 MinerU、对 PADDLEOCR 域清理 MinerU 忽略 PA，wait/stop/kill 全程过滤本域引擎。生产复测：71 TTS prepare -> PA scoped `gpus:[0]` 清 GPU0（674→1MiB）；70 PADDLEOCR prepare -> MinerU scoped `gpus:[0]` 清 GPU0（5782→7MiB），GPU1 PA warm 未受影响；70 双卡 PA warm 下 TTS prepare 仅停 `paddleocr-gpu-0`（GPU0 677→7MiB，GPU1 671MiB/容器不动）；PA 开关回滚验证通过并已恢复 =1，联调完成。详见 NOTICE 与 `docs/GPU热退租-2026-12-20.md` §11。

> 2026-12-21：**0.40.32 已部署 50/71/70（代码 HEAD `a50ae5e`，`APP_VERSION=0.40.32`；完整 pytest `10 failed / 2173 passed / 637 subtests`，10 项既有基线；安全复审 Approved）**：外部 scoped `/release`、`/control/unload` 调用前增加跨卡同引擎预检与只读能力探测；能力未确认且其它 GPU 有同引擎时不调用可能全局的接口，转目标容器 idle+绑定校验 fallback；无跨卡同引擎时直接走 scoped。详见 NOTICE 与 `docs/GPU热退租-2026-12-20.md` §8/§10。

> 2026-12-21：**0.40.31 已部署 50/71/70（代码 HEAD `16d707f`，`APP_VERSION=0.40.31`/`APP_BUILD=2026-12-21`；两位独立审查者 Approved；完整 pytest `10 failed / 2170 passed / 637 subtests`，10 项恰为既有基线失败）**：仅 Aster 侧外部控制器按 GPU scoped 清理——PA `/release` 带 `gpus` 严格校验 `scoped:true/status completed/gpus 升序精确`，MinerU `/control/unload` 带 `gpus` 校验 `ok:true/cards` 精确目标卡；busy/409/release_failed/202/传输错误/无 token 等 fail-closed 不 fallback；仅 unsupported/旧无 scoped 且目标卡 health idle 确认后，按 cards.json + docker inspect + 全 GPU 进程绑定校验只停目标容器，共享/未知 fail-closed。未改 PA/MinerU 控制器（MinerU v1.2.84 已支持 scoped；PA 0.4.2 待其侧实施）。详见 NOTICE 与 `docs/GPU热退租-2026-12-20.md` §8/§9。

> 2026-12-20：**0.40.30 已部署 50/71/70（代码 HEAD `db4c5a0`，`APP_VERSION=0.40.30`/`APP_BUILD=2026-12-20`；独立审查两位 Approved；完整 pytest `11 failed / 2146 passed / 637 subtests`，10 项既有基线 + 1 项 OCR 网关全套偶发失败单独 passed）**：新增 `IMAGEHUB_GPU_WARM_RELEASE=1` 热退租模式——IMG/VID/ASR/TTS 整组空闲 15 秒只释放中心租约、保留 worker/显存；同域新租约 adopt 重绑复用；跨域分配前中心经 Agent 5569 调用节点 `POST /api/internal/gpu/prepare` 清理旧域 warm/未租约外部进程（OCR/PA 不触碰外部控制器、未知容器/跨卡共享引擎 fail-closed、失败撤销 placement 503）；节点启动冷清理 + marker 回滚兜底、两端标记握手与受管 GPU allowlist。三机已开启 flag，生产验证 TTS 空闲退租保留显存与跨域清理释放 GPU0。详见 NOTICE 与 `docs/GPU热退租-2026-12-20.md`。

> 2026-12-19：**0.40.29 已部署 50/71/70（安全修复，代码 HEAD `cb46ca4`，`APP_VERSION=0.40.29`；完整 pytest `10 failed / 2117 passed / 637 subtests`，失败恰为既有基线）**：`/api/status` 活动租约位置明细仅对已登录会话/有效 API Key/管理员令牌返回，匿名响应不再包含 `leases`（host/label/server_id/lease_id/epoch/到期等）；登录用户顶部仍显示 `队列：... · 租约：AI.01(70) GPU0,GPU1 TTS`。详见 NOTICE。

> 2026-12-19：**0.40.28 已部署 50/71/70（代码 HEAD `77561db`，`APP_VERSION=0.40.28`；完整 pytest `10 failed / 2116 passed / 637 subtests`，失败恰为既有基线）**：顶部 `#queueChip` 追加活动租约位置——中心 `/api/status` 新增 `leases` 摘要（仅 `state=active`，含服务器标签/主机、GPU、域、group_id/workers/到期），显示如 `队列：空闲 · 租约：AI.01(70) GPU0,GPU1 TTS / AI.02(71) GPU0 TTS`，无租约显示 `租约：无`；tooltip 列明细。详见 NOTICE。

> 2026-12-19：**0.40.27 / Agent 0.7.5 已部署 50/71/70（代码 HEAD `34987b1`，`APP_VERSION=0.40.27`；Agent 0.7.5 sha256 `3688d6d8...`；完整 pytest `11 failed / 2113 passed / 637 subtests`，10 项既有基线 + 1 项 OCR 网关全套偶发失败单独 passed；独立审查后修复 keep-alive 短读）**：修复 TTS 设计音色同步 503 `voice_sync_failed`——Agent TLS 上游握手控制记录触发 `select` 伪可读，请求体未发送即等待响应导致 60s 超时。Agent 代理增加 TLS 零超时 1 字节早响应探测与首字节回放（无缓冲短读），保留真实 401/413/429/503 早响应；新增 TLS 2MB POST 与早响应 close/keep-alive 测试；生产同步验证 0.18s 返回 200。详见 NOTICE。

> 2026-12-19：**0.40.26 已部署 50/71/70（代码 HEAD `4311bf2`，含初始 `4d4d25c`；`APP_VERSION=0.40.26`/`APP_BUILD=2026-12-19`；完整 pytest `10 failed / 2111 passed / 637 subtests`，失败恰为既有基线；独立审查 Approved；Agent 仍 0.7.4）**：仅 Aster 侧在顶部 `#queueChip` 增加 MinerU/PA 运行与等待队列显示——中心 `/api/status`（本地路由与转发中间件）从新鲜模型心跳聚合 `ocr_queue`/`paddleocr_queue`，按域级 `active_jobs/queue_depth` 汇总（15s TTL/5s 容差，空/非法 models 与陈旧心跳 fail-closed，不重复累加 PA vl/v6 或同模型多组，仅非 0 显示，tooltip 列每节点明细）；不改外部 MinerU/PA 控制器或 Agent。验证见 NOTICE；外部契约 §19（MinerU v1.2.75 读路由修复，Aster 复验 task/ZIP 200）与 §20 已同步提交。

> 2026-12-19：**MinerU 中心 placement 切换窗口已完成 Aster/管理员侧配合（版本仍 0.40.24 / Agent 0.7.4）**：MinerU 控制器切 `CENTER_PLACEMENT=1`/回环监听后，70/71 BFF 配 `IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS=PADDLEOCR,OCR` 并重启，OCR 心跳 70 GPU0/GPU1+71 GPU0 三条仅来自控制器；中心 71 `OCR.mineru.concurrency=2`；50 nginx `/mineru/` 改相对 301 到 `/ocr/mineru/`（保留 query，8443/8088 实测），匿名跟随 401、`mineru-ui-08` Key 跟随 200；新任务对象 owner 与 Key 一致。MinerU 已完成 6 并发上传（70 4/71 2）；Aster 复验经中心 task 详情仍 502、ZIP 仍 400（控制器空闲停容器且未兼容 `object_id=<local_id>`），待控制器修复读路由后按 §17.2 第 6 项复验。详见外部契约 §18 与 NOTICE。

> 2026-12-19：**0.40.24 已部署 50/71/70（2026-12-19，代码 HEAD `9e91110`，版本 `APP_VERSION=0.40.24`/`APP_BUILD=2026-12-19`；完整 pytest `10 failed / 2104 passed / 637 subtests`，失败恰为既有基线；Agent 仍 0.7.4）**：修复官方 Agent 签名清单 `proxy_ports` 漏 `5562`（现包含 5555/5562，version 0.40.24、ts 1797681647、sha256 `a1176ccc...` 已重签并部署），PA 可按契约恢复 `AUTO_UPDATE=1`；外部契约 §6 修正 vl/v6 同卡共享域级租约口径并新增 §16 Aster 回复 PA 实施方 10 项问题（含 BFF skip 变量、yield_leases 消费、workers=1、not_admitted/重试、长请求/TTL、health、切换验收）。本次未改 PA 节点临时配置/外部控制器程序；详见 NOTICE 与契约 §16。

> 2026-12-19：**0.40.23 已部署 50/71/70（2026-12-19，代码 HEAD `cde095f`，版本 `APP_VERSION=0.40.23`/`APP_BUILD=2026-12-19`；完整 pytest `10 failed / 2103 passed / 637 subtests`，失败恰为既有基线；独立审查两轮后 Approved；Agent 0.7.4 已离线签名发布）**：VID、MinerU/OCR、PADDLEOCR 等数 GB 上传/结果/下载不设 64MiB/512MiB 固定上限——Agent 0.7.4 分块流式请求/响应、保留早响应与 CL 短读检测；中心 `forward_spool` 默认无固定单请求/磁盘上限（受磁盘空闲水位保护）、分块空闲超时、扫描器内存上限、对象/VID/TTS/旧 TTS 流式无固定上限与磁盘水位；新增 `IMAGEHUB_NODE_OBSERVE_SKIP_DOMAINS` 供外部控制器接管心跳（默认不启用）；50 nginx 8443/8088 已在维护窗口放开大文件与超时。外部 MinerU/PA 控制器需同步流式化；中心 OCR workers_map 暂未调整（切换窗口按契约调为 2）。详见 NOTICE 与外部契约 §14。

> 2026-12-19：**0.40.22 已部署 50/71/70（2026-12-19，代码 HEAD `8c6333c`，版本 `APP_VERSION=0.40.22`/`APP_BUILD=2026-12-19`；完整 pytest `10 failed / 2073 passed / 637 subtests`，失败恰为既有基线；独立审查两轮后 Approved）**：71 GPU0 上 MinerU（OCR/mineru）优先级高于其它所有域。仅当 MinerU 请求未获租约、当前无可用 active MinerU 租约（已有 70 GPU0 等租约时不影响 71）且 71 GPU0 被其它域占租时触发让路：中心标记非 OCR 71 GPU0 active 租约 yielding/reservation，禁止新 placement/复用/新建、adopt 首次守卫、等待回填优先 MinerU；节点通过服务器级 `yield_leases` 只停新准入、不打断在途，引用归零后沿用 15 秒整组空闲退租释放，MinerU 别处获租或等待消失即清除恢复；覆盖 TTS/IMG/VID/ASR 组与 legacy TTS，外部 MinerU/PA 控制器按外部契约消费让路。不改外部程序；0.40.17 域级租约与 0.40.21 四域 15 秒退租继续有效；详见 NOTICE。

> 2026-12-19：**0.40.21 已部署 50/71/70（2026-12-19，代码 HEAD `aa3abbf`，版本 `APP_VERSION=0.40.21`/`APP_BUILD=2026-12-19`；完整 pytest `10 failed / 2051 passed / 637 subtests`，失败恰为既有基线；独立审查两轮后 Approved）**：IMG/VID/ASR/TTS 按 GPU 组租约统一“整组空闲 15 秒退租并释放显存”——同租约所有模型 `users/active/pending/model_*` 全 0 才开始计时，15 秒内新请求/adopt 复用取消计时，到期锁内复核后复用各域既有安全释放流程（卸载本组全部曾用/已加载模型、核验进程/端口/显存、中心整组 release、失败重试 fail-closed）；TTS 不再无限期空闲缓存，IMG/VID/ASR 由立即释放改为 15 秒宽限，配置收敛/撤销/服务停止/跨域让卡等仍立即释放；IMG/VID、ASR sweeper 与 adopt 同锁序，TTS 增加组级短锁与已释放墓碑防迟到 adopt 重建；宽限期内 legacy 请求不得进入占用组。不改中心租约/放置 API，不改 OCR/PA 外部程序；0.40.17 域级租约与 0.40.18–0.40.20 继续有效；详见 NOTICE。

> 2026-12-19：**0.40.20 已部署 50/71/70（2026-12-19，代码 HEAD `f12ded6`，版本 `APP_VERSION=0.40.20`/`APP_BUILD=2026-12-19`；完整 pytest `10 failed / 2027 passed / 637 subtests`，失败恰为既有基线；独立审查 Approved）**：启动预加载默认关闭，仅 standalone 且显式 `IMAGEHUB_PRELOAD=<model>` 启用，center/node 角色即使设置也跳过；修复节点 70 重启预加载 qwen 与 TTS 域租约 GPU 冲突导致的 TTS 网关 drain/卸载超时 300s、qwen OOM 队列卡顿；重启后 71/70 日志“启动预加载”计数均为 0。不改域级租约/调度规则，0.40.17 域级租约基础与 0.40.18/0.40.19 UI 继续有效；详见 NOTICE。

> 2026-12-19：**0.40.19 已部署 50/71/70（2026-12-19，代码 HEAD `273a23e`，版本 `APP_VERSION=0.40.19`/`APP_BUILD=2026-12-19`；完整 pytest `10 failed / 2024 passed / 631 subtests`，失败恰为既有基线；独立审查 Approved）**：中心角色本机（50，无 GPU）服务器卡片改为紧凑“中心本机”卡，仅显示名称/地址/中心服务在线/角色 `center`/标签（中心调度、不执行模型、不参与 GPU 租约）/说明，隐藏域状态 chips、GPU、驻留、卡池槽位、域形状、编辑、安装/重装 Agent；`/api/servers` local 增加 `role`、`schedulable`（center=false，standalone/node=true），center 角色下 `_cluster_observation_snapshot` 跳过 local 历史配置 shapes 投影（`/api/cluster/status` `local_shapes=[]`）。不改域级租约/调度规则，0.40.17 域级租约基础与 0.40.18 UI 折叠/配色继续有效；详见 NOTICE。

> 2026-12-19：**0.40.18 已部署 50/71/70（2026-12-19，代码 HEAD `a199c5e`，版本 `APP_VERSION=0.40.18`/`APP_BUILD=2026-12-19`；完整 pytest `10 failed / 2022 passed / 631 subtests`，失败恰为既有基线；独立审查 Approved）**：服务器卡片“域形状（只读）”每个域改为原生 `<details class="pool-shape">` 默认折叠，`<summary>` 显示域标题/flags/心跳，折叠状态由 `POOL_OPEN_SHAPES` + `poolShapeToggle` 跨 `srvRender` 刷新保持；域标题 `#7dd3fc`、模型名 `#f5c451`、模型其它文字 `#cbd5e1`/箭头 muted；模型节点仍保留在 DOM，只读语义不变。本版本仅 `index.html`/`tests/test_cluster_pool_ui.py`/`app.py` 版本号改动，0.40.17 域级租约仍为现行基础；详见 NOTICE。

> 2026-12-19：**0.40.17 域级租约已部署 50/71/70（2026-12-19，代码 HEAD `3410a16`，版本 `APP_VERSION=0.40.17`/`APP_BUILD=2026-12-19`；完整 pytest `10 failed / 2020 passed / 631 subtests`，失败恰为既有基线；各任务与文档审查修复后 Approved；部署与验收事实见 NOTICE）**：中心只把卡租给域；租约身份 `(server_id, domain, group_id)`，`group_id = make_group_id(domain, sorted(gpus))` **不含模型**；租约形状为域级 canonical 卡形状（`gpus`/`cards=workers=capacity=len(gpus)`/`workers_map={g:1}`/`mem_budget_mb=0`），不再绑定模型级 workers/mem；请求 placement 仍保留请求 `model` 与模型级 profile（资格/能力/数据亲和、节点上下文、对象授权、转发头）；不同模型 placement 可 adopt 同一 active 域租约，节点在该域内按请求模型加载/切换（TTS/ASR/IMG/VID；同卡形状模型共享，多卡 `cards>1` 保持整组、不拆给单卡模型）；心跳按模型上报但同 GPU 组模型共享域级 `group_id`；中心按请求模型过滤，active 域租约按 `(server, domain, gpus/group_id)` 跨模型复用，无 active 且无空闲卡按原语义等待；cycle 游标按 `(domain, scope)` 共享位置、按模型 `used_map` 计数与当前模型 `effective_workers` 步长；节点释放覆盖曾使用/全部相关模型及 GPU/进程/端口核验 fail-closed，干完退租/缓存策略保持；旧模型级 `group_id`/shape 租约不复用，需维护窗口释放后三机同窗口升级、禁止混版。详见 `docs/域级租约规则-2026-12-19.md`、`docs/superpowers/plans/2026-12-19-domain-level-lease.md` 与 `docs/superpowers/specs/2026-12-17-multi-server-placement-design.md` §25。

> 2026-12-18：**0.39.93 / 0.39.92 / 0.39.91 已部署 50/71/70（代码 HEAD `1cc9069`；2026-12-18 00:30–01:15）**：0.39.91 修 Docker 28 容器身份 IP 获取（`NetworkSettings.Networks`）解决 h3t/h3v/h3ray `start_service` 就绪超时；0.39.92 基础键直连 `svc_alive` 增加端口监听归属校验（避免 71 外部 `laya-serve` 占 5560 被误判为 edit 存活）；0.39.93 容器 `svc_alive` 要求容器身份成功、未知 fail-closed。70/71 `settings.json` `backend` 已由 `comfy` 改为 `direct`（备份 `settings.json.bak-20261218-before-backend-direct`），71 不运行 ComfyUI，70 单卡（`cards=1`）组重新进入候选；心跳：71 IMG 3/VID 2，70 IMG 13（edit×2、h3×2、h3t×2、moss×2、zimage×2、qwen、flux2klein、nemotron）/VID 5（h3ray、h3v×2、k6×2），全部 `available=true`。真实节点验收通过：71 zimage/h3/h3t、h3v/k6 均 HTTP 200（h3 约 34G 单卡 141.2s，显存风险解除；h3t 7.1s）；71 ASR 5 模型全部真实转写 200（qwen3-asr-1.7b 13.9s、paraformer-zh 54.5s、sensevoice-small 51.5s、whisper-large-v3-turbo 41.4s、granite-speech-4.1-2b 16.9s，租约完成后清空）；70 TTS qwen3-tts 2 并发双组 200、h3t 动态容器 2 并发双组 200、h3ray 双卡整组 200，测试后租约清空、容器自动移除。71 同卡跨域互斥实测通过：drain `srv-70` 后 71 GPU0 并发 IMG zimage 与 ASR qwen3-asr，先授 IMG 组 grp-6ceb6d 200（23.3s）释放后再授 ASR 组 grp-74ef8b 200（38.7s），`leases=[]`；测试数据已清理（`asr_results`=8、`jobs`=15、`tts_audio`=116 无残留）。`1cc9069` 聚焦 276 passed / 16 subtests；完整 pytest `10 failed / 1873 passed / 598 subtests`（失败恰为既有基线 library_perf 2、tts_bff 2、tts_history 6）。最终生产版本 0.39.93（三机）。OCR/PADDLEOCR 外部契约未接入仍 503；剩余非阻塞 Minor 与待验项见 NOTICE 与 `docs/IMG-VID-TTS按组租卡运行规则-2026-12-17.md`。

> 2026-12-18：**0.39.90 / 0.39.89 已部署 50/71/70（0.39.89 代码 HEAD `9bbd24e`；0.39.90 热修 `a8a1ee8`；部署 2026-12-18 00:15–00:2x）**（后续 0.39.91–0.39.93 修复与真实节点验收见上方条目）：IMG/VID 同模型多 GPU 组并行（动态实例/专用端口 16000–16099、按 GPU 驱逐、队列组目标、池槽/容器隔离、组级心跳）、IMG/VID 干完退租（`users==0` 停本组资源核验后整组释放）已实现并部署；0.39.90 修复 `direct_only` 模型（h3t/h3v/h3ray/k6）被节点 `backend=comfy` 心跳误过滤。71 依赖补齐与清理完成：`/opt/sd.cpp`、`tela:0.5.18*`/`raylight:2x3090` 镜像从 70 只读复制，ASR venv `huggingface-hub 0.34.4`，71 `flux2klein/nemotron` 禁用（rev17）；71 心跳 IMG 3 组、VID 2 组、ASR 5 组、TTS 12 组全部 `available=true`，70 心跳 IMG 5/VID 5/ASR 10/TTS 24，`leases=[]`。完整 pytest 10 failed / 1870 passed / 598 subtests（既有基线），独立复审 Approved。真实节点动态容器多组、71 h3/h3t 显存、TTS 多组端到端、跨域释放仍待实测验收，不宣称全部业务多机上线（详见 NOTICE 与 `docs/IMG-VID-TTS按组租卡运行规则-2026-12-17.md`）。**（后已由 0.39.91–0.39.93 完成主要真实节点验收并通过，见上方条目；剩余待验项见规则文档。）**

> 2026-12-17：**0.39.88 已部署 50/71/70（修复 ASR/TTS/IMG 组释放核验被同卡常驻外部 OCR/PA 进程误阻塞；代码 HEAD `7338f2f`）**；ASR 多任务实测 3 卡分配并干完退租恢复；71 qwen3-asr 因 `/opt/vLLM/asr/.venv` huggingface-hub/transformers 版本不匹配仍 503（后已随 0.39.89 依赖补齐修复，见 NOTICE）。
>
> 2026-12-17：**IMG/VID/TTS 统一按组租卡与 71 依赖补齐已确认、实施中（未部署新代码）**：0.39.88 已部署；新规则（同模型多组并行、干完退租、多卡同机整组、71 移除 ComfyUI-only 模型并补齐 `/opt/sd.cpp`/tela/raylight 镜像与 ASR venv）尚未上线，详见 `docs/IMG-VID-TTS按组租卡运行规则-2026-12-17.md`。**（后已由 0.39.89/0.39.90 实现并部署，见上方条目；真实节点验收待办。）**

> Aster：中心调度 + 多机 Agent + IMG/VID/TTS/ASR/OCR/PADDLEOCR 各域的统一内容平台（原 ImageHub）；域数量不固定。
> 支持两条执行后端：**直连 diffusers 服务**（推荐）或 **ComfyUI**；ImageHub 负责后端切换、模型驻留调度、并发排队、历史记录与鉴权。

![version](https://img.shields.io/badge/version-0.40.36-blue)

> 2026-12-17：**0.39.87 已部署 50/71/70（2026-12-17 21:30；Task 9b ASR 按卡分组运行，含 0.39.86 任务 10、Task 11 final fix、VID 禁用行修复与 `f3b079c` 域禁用校验；代码 HEAD `f3b079c`）**：0.39.86 未单独部署、随 0.39.87 上线；任务 10 业务路由已上线（受管域按模型级候选/中心放置）；三侧终审 Approved。最终完整 pytest（`f3b079c`）10 failed / 1754 passed / 598 subtests（既有基线 10：library_perf 2、tts_bff 2、tts_history 6；`tests/test_cluster_config_ocr_ui.py` 31 passed），矩阵 248 行（BFF 205）通过；openGauss 只回滚探针通过零残留。部署后 70+71 ASR 3 卡候选就绪（70 GPU0/1 共 10 组 + 71 GPU0 5 组全部 `available=true`）、70+71 TTS 各 12 模型 `available=true`；OCR/PADDLEOCR 外部 MinerU/PADDLEOCR/Agent 未接入，新命名空间按设计返回 503，不宣称 OCR/PA 多机上线。详见 `docs/superpowers/plans/2026-12-17-multi-server-placement.md` 与 `docs/ASR多卡按组运行与租约容量规则-2026-12-17.md`。
>
> 模型启用语义（0.39.83 起）：标准行 `enabled` > `model_enabled` > 旧行含 gpus/workers 才启用，否则未配置不自动启用（`CLAUDE.md` 旧描述已过时）。

> 2026-12-16：0.39.82 独立单卡/多卡租约组已部署 50/70/71。同域允许多个不可变组：单卡逐组申请/释放，多卡仅同机整组原子申请/释放，不再自动扩容或部分退租；现有客户端缺省使用 `default` 组。详见 `docs/superpowers/specs/2026-12-16-independent-lease-groups-design.md`。
>
> 2026-12-17：**0.39.87 多服务器模型级放置：任务 1–10、Task 9b、Task 11 final fix、VID 禁用行修复与 `f3b079c` 域禁用校验已随 0.39.87 部署 50/71/70（2026-12-17 21:30；代码 HEAD `f3b079c`）；0.39.84 `44edba4` 上线任务 1–8，0.39.85 `c97a000` 上线任务 9，0.39.86 任务 10 含于 0.39.87**。目标为删除 `domain_targets` 现行机制与受管域固定节点/`DOMAIN_URL` 回退；同域多机按 `(server_id, domain, model)` 自动候选与动态分流，中心等待、预分配不可变租约组并由节点 adopt；OCR/PADDLEOCR 纳入中心命名空间 `/ocr/mineru/*`、`/paddleocr/*` 与统一对象/权限。0.39.82 不可变租约组规则继续有效。详见 `docs/superpowers/specs/2026-12-17-multi-server-placement-design.md`、外部契约 `docs/OCR-PADDLEOCR中心多机接入改造要求-2026-12-17.md` 与机器路由契约 `docs/contracts/ocr-paddleocr-routes.json`。0.39.87 已部署任务 10 路由（受管域按模型级候选/中心放置；旧 `domain_targets` 静态路由退出）；OCR/PADDLEOCR 外部未接入，新命名空间返回明确 503，不宣称 OCR/PA 多机上线。

## 访问入口（2026-12-11 起）

| 用途 | 地址 |
|---|---|
| 网页 | **https://192.168.0.50:8443**（50 nginx → 本机中心 `127.0.0.1:5569`；SSO 回调指向 50） |
| API | `https://192.168.0.50:8443`（中心）；节点域 API（各节点 5569）仅供运维/回环，不对外 |
| 每机 Agent | `http://<内网IP>:5578`（只对中心 50 放行；节点服务只经 Agent 反代，不单独开端口） |

> 50 只做 Web 入口，不跑生成服务；产出留在执行节点输出目录（例如 70 的 `/opt/vLLM/imagehub/output`）。
> 调度关系图与术语基准见 `docs/调度模型总览-2026-12-11.md`。
> 任务路径（0.39.87 已部署：任务 1–10 + Task 9b + final fix；受管域按模型级候选/中心放置，旧静态路由已退出）：客户端 → 中心（50）→ 按有效模型配置与动态候选选择 `(server_id, domain, model)` → 经 Agent 单端口转发到节点域 API / 网关；无候选时中心有界等待；中心不直调模型服务端口。**0.40.17 现行（域级租约）**：中心只把卡租给域，租约身份 `(server_id, domain, group_id)`（`group_id = make_group_id(domain, sorted(gpus))` 不含模型）+ 域级 canonical 租约形状；placement 保留请求 `model` 与模型级 profile；不同模型 placement 可 adopt 同一 active 域租约，节点在同租约内按请求模型切换（TTS/ASR/IMG/VID）；多卡 `cards>1` 保持整组不拆；详见 `docs/域级租约规则-2026-12-19.md`。
> **历史状态（0.39.82 及之前，0.39.83 删除）**：`domain_targets` 静态单目标 + 受管域 `DOMAIN_URL` 回退（当时 TTS→71，其余→70）；迁移期文档保留该描述仅作历史说明。
> “70 只有 Agent”= 该节点无中心/BFF/Web，保留 Agent + 域服务 + 模型服务（部署形态说明，不是固定路由目标）。
> 50 上 80 为投标系统专用、443 预留，ImageHub 用 8443。
> 证书：50 使用 **TProxy Root CA 签发**的证书（`/etc/nginx/ssl/imagehub.crt`，SAN=IP:192.168.0.50，2029-03 到期）；
> 装过 TProxy 根 CA 的机器（`tools` 客户端/系统信任库）访问时不再报证书错误，其它机器需导入 `tproxy-ca.crt`。
> 70 的证书 SAN 只有 `192.168.0.70/127.0.0.1`，不能直接用于 50。

### 0.39.87 维护窗口部署记录（2026-12-17 21:28–21:31，已部署 50/71/70）

> 前置配置：用户在中心将 71 `managed` 勾选并保存（中心 rev14，21:25:35 节点 71 应用 epoch `ea794498d144` rev14）：71 ASR `managed=true`，5 模型 `enabled=true, gpus:[0]`、`workers_map {"0":2/8/8/8/3}`、`cards:1`、fallback paraformer-zh；71 TTS `managed=true`，12 模型 `gpus:[0]`、`tts_gpu_workers {"0":1}`、fallback moss-vg；71 IMG `managed=true`，6 模型（qwen `enabled=false`；zimage/h3/h3t `cards=1`；moss/edit 仍 `cards=2` 且仅 `gpus[0]`，已知不会成为 0.39.87 组候选，部署未改动，需用户另决定是否改 `cards=1`）；71 VID `enabled=false` 未改；OCR/PADDLEOCR `enabled=true` 有中心模型表。71 `asr-multi`：21:28 复制 70 的 `/etc/systemd/system/asr-multi.service` 到 71，`daemon-reload` + `enable --now asr-multi`，active/enabled、监听 `127.0.0.1:5577`，21:30 随 0.39.87 重启；71 现运行 asr-multi，部署包含 `asr_multi/gateway.py`。
>
> 窗口流程：`deploy_idle_gate.py engage --no-ocr-block`（21:29 左右）→ verify 连续三次空闲 → 50→71→70 install/restart/verify → 部署后 verify 连续三次空闲 → release 恢复 drain 并删除状态文件（目录 `/tmp/aster-win-03987.6zmSfX`）。
>
> 文件与备份：50 `/opt/Aster` 落位 `app.py`、`index.html`、`pgdb.py`、`placement.py`、`placement_runtime.py`、`cluster_objects.py`（`forward_spool.py` 已一致跳过），py_compile/新模块导入通过，`/api/version=0.39.87`、`/api/models` 200。71 `/opt/vLLM/imagehub`：上述 7 + `tts_multi/gateway.py` 落位 + `tts_multi/workers/qwen3_tts_proxy_worker.py` 跳过 + `asr_multi/gateway.py` 落位，10 文件哈希一致，imagehub/tts-multi/asr-multi 全部 active、版本 0.39.87。70 同 71（10 文件哈希一致、三服务 active、版本 0.39.87）。备份后缀 `.bak-20261217-0.39.85-before-f3b079c`（50：6 个文件；71/70：8 个文件，含 `asr_multi/gateway.py` 与 `tts_multi/gateway.py`）。
>
> 日志与验收：tts-multi/asr-multi 无 Traceback；71/70 imagehub 仅既有 `ss` 不存在绑定自检警告 traceback；50 imagehub 启动有“旧 IMG 历史回填失败（保留旧数据，稍后重试）: 多个 IMG 节点且未指定 server_id，拒绝猜测旧历史归属”的既有多 IMG 保护警告（非致命）。三机 `/api/version=0.39.87`；心跳新鲜（约 3–5s）：70 ASR 5 模型 × GPU0/1 共 10 个单卡组全部 `available=true`，71 ASR 5 模型 GPU0 单卡组全部 `available=true`，70+71 TTS 各 12 模型全部 `available=true`（ASR 3 卡候选就绪：71 GPU0 + 70 GPU0/1）。openGauss 只读核对：`cluster_lease_shapes`、`cluster_object_grants`、`cluster_objects`、`cluster_placement_attempts` 存在；`tts_audio.owner`、`tts_audio.server_id`、`jobs.owner`、`asr_results.server_id` 列与 `idx_tts_audio_server_owner` 索引存在；`cluster_legacy_grants` 为懒创建（首次 IMG legacy grant 签发时建表，当前未建，属设计行为）。
>
> 边界：未动 23/34/GPU2/3/managed_gpus；未改 `agent.py`；OCR/PADDLEOCR 外部 MinerU/PADDLEOCR/Agent 未接入，新命名空间返回明确 503，不宣称 OCR/PA 多机上线。

## 鉴权（外部调用必须带 Key）

- 请求体 `"apikey": "ih-..."` 或请求头 `Authorization: Bearer ih-...`
- 无 Key 返回 401；网页登录状态可直接调用
- Key 在「管理 → API Key」生成/查看/复制（只存哈希 + 明文供管理员查看）

## GPU 归属（2026-11-21 调整）

| 服务 | GPU |
|---|---|
| Qwen3.6 vLLM（5563） | GPU2/3 |
| ComfyUI（5568）与直连图像服务 | GPU0/1 |

## 1.5.0 主要更新（设计版）

> 全功能压测记录见 [`docs/ImageHub全功能压测记录.md`](docs/ImageHub全功能压测记录.md)；
> GPU 归属调整见 [`docs/70服务器GPU归属调整.md`](docs/70服务器GPU归属调整.md)；
> 详细交付记录见 [`docs/ImageHub设计版成果报告.md`](docs/ImageHub设计版成果报告.md)，需求分析见 [`docs/ImageHub设计版需求分析.md`](docs/ImageHub设计版需求分析.md)。

- **页面拆分**：工作台 / 图库 / API / 管理（仅管理员），刷新保持当前页
- **权限体系**：yz-login 用户同步到本地库，`is_admin` 以本地为准，可提权/降权；接口按管理员保护
- **API Key**：可选（Bearer 或请求体 `apikey`），UI 可见可复制，只保留必要数量
- **ControlNet（设计类）**：Qwen-Image-2.1 Fun ControlNet Union
  - `POST /v1/design/render`（控制图 + 类型 + 强度，支持蒙版做局部重绘）
  - `POST /v1/design/clay2render`（白模 → 效果图）
  - `POST /v1/design/sketch2render`（线稿/SU 截图 → 效果图）
  - `POST /v1/design/batch`（同提示词多 seed，n ≤ 4）
  - `POST /v1/design/views`（多角度：人视/鸟瞰/立面等，最多 4 个）
  - `POST /v1/design/async`（异步排队 + 可选 webhook 回调）
  - `POST /v1/design/outpaint`（四边扩图，+expand 像素）
  - `GET /v1/design/presets`（材质/光照/风格/视角预设，含管理页自定义项）
  - `GET /thumb/{file}?w=N`（服务端缩略图，约 7KB/张）
  - `GET /api/history?limit=&offset=`（分页，响应头 X-Total-Count）
  - `POST /v1/design/preprocess`（自动深度图 / 法线图，CPU 推理约 3 秒）
  - `POST /api/admin/presets` · `DELETE /api/admin/presets/{id}`（自定义预设管理）
  - 实测：ControlNet 1024 约 25s、1536 约 39s、2048 约 69s
  - `GET /v1/jobs/{id}`（任务查询）
- **多工作流注册表**：同一模型可按功能选不同工作流（qwen: t2i / controlnet）
- **项目与审计**：项目选择器、项目内任务查询、管理页审计日志
- **稳定性**：ComfyUI 串行锁加超时（600s），避免请求永久排队

### ControlNet 模型准备

```bash
# 模型放入 ComfyUI 的 model_patches（不是 controlnet 目录）
mkdir -p /opt/ComfyUI/models/model_patches
ln -sf /opt/models/Comfy-Org/Qwen-Image-2.1/model_patches/qwen_image_2.1_fun_controlnet_union_int8_convrot.safetensors \
       /opt/ComfyUI/models/model_patches/
systemctl restart comfyui-h3
```

> int8 convrot 版（3.5G）在 RTX 3090 上实测可用；bf16 版（7G）显存更紧张。
> **设计类统一走 ComfyUI**：diffusers 无 Qwen-Image-2.1 的 ControlNet 实现，2.1 的 Fun ControlNet
> 仅以 ComfyUI model patch 形式发布；本项目**不再规划直连 ControlNet 适配**。

### 深度预处理（可选）

```bash
modelscope download --model depth-anything/Depth-Anything-V2-Small-hf \
  --local_dir /opt/models/depth-anything/Depth-Anything-V2-Small-hf
```

`POST /v1/design/preprocess {"image": "...", "type": "depth"}` 返回深度图；`type=normal` 返回法线图。
CPU 推理，不占显存。

## 1.5.1 图库性能

- 历史列表增量更新：数据未变不重渲染，新增任务只插新行，保留滚动位置
- 图库页可见时才轮询，首次点击不再重复加载
- 生成完成后后台预生成 160/480/1024 缩略图
- 灯箱先加载 1024 预览，原图按需加载；编辑仍使用原图
- 历史查询改只读连接；建表/迁移只执行一次；`jobs(created)` 加索引
- 对比任务保留首次 `created`，运行中不再跳到历史最前

## 1.9.0 请求队列调度（2026-12-01）

- **严格优先**：当前已加载的模型/后端优先服务，其请求可插队；允许低优先级饿死。
- 当前目标 `active=0` 且无等待后，选 **等待人数最多** 的目标加载（平票取最早）。
- 切换前有 **200~500ms 防抖**（设置页可调），期间当前模型来请求则取消切换。
- 排队超时返回 **504**（`queue_timeout`，默认 600s）；全局等待上限默认 **500**，满了返回 **429**。
- 设置页可调：全局上限、排队超时、防抖、每模型并发。直连/ComfyUI 实际并发固定 1。
- TTS 独立配置（v1.16.0 起）：每行勾选 GPU + 填「每卡 worker 数」；总实例 = 勾选卡数 × 每卡 worker，按卡均分，每个实例独占一张卡。卡数固定 1；audio.cpp 系列（moss15 各版本）每卡固定 1 个、不可调，其它模型上限见各行（qwen3 1 / cosyvoice3 5 / indextts2 2 / moss 1 / moss-vg 1）。并发 = 总实例数；修改时 TTS 运行中需先释放。
- 设置页新增 **模型启用** 开关：关闭后 `/v1`、对比、预热、设计、编辑均拒绝该模型；`/api/models` 返回 `enabled`，`/v1/models` 只列出启用模型。
- 新增 `GET /api/queue` 查看当前目标、各目标运行/等待人数和最久等待；`/api/status` 也带 `queue`。
- 重启时 `running/queued` 任务统一标记为 `interrupted`（页面显示“中断/已中止”）。

## 1.16.0 TTS 每卡 worker 与能力入口（2026-12-07）

- **设置页语义**：`worker 数` = 每卡 worker 数；总实例 = 勾选 GPU 数 × 每卡 worker，按卡均分（前 k 个落第一张卡，再 k 个落第二张卡）；卡数固定 1，audio.cpp 系列每卡固定 1 个、输入框不可改。
- **显存门控按卡聚合**：每卡需求 = k × `WORKER_MEM` + 2G；`/api/models` 只返回设置页启用的模型。
- **派活「谁空谁接」**：网关读 worker `/health` 的 `active`，优先选空闲 worker，全忙选最闲、平票轮询；不再把新请求塞进正在跑长任务的 worker。
- **能力入口**：`/api/models`、`/api/tts/voice_library` 增加 `capabilities {preset, clone, design}`，前端设计/克隆模型列表和「预置音色」tab 由能力驱动。

| 模型 | 预置 | 设计（造音色） | 风格/情绪 | 克隆 |
|---|---|---|---|---|
| qwen3-tts | ✅ CustomVoice 9 个 speaker | ✅ VoiceDesign | ❌ | ✅ Base |
| cosyvoice3 | ❌ | ✅ instruct 设计 | ✅ instruct2 | ✅ voice_id |
| moss-vg | ❌ | ✅ 音色描述 | ❌ | ✅ voice_id |
| indextts2 | ❌ | ❌ | ✅ emo_text + emo_alpha | ✅ voice_id |
| indextts2-5 | ❌ | ❌ | ✅ emo_text + emo_alpha | ✅ voice_id |
| breeze-tts | ❌ | ✅ instruction | ✅ instruction（direction） | ✅ voice_id + ref_text |
| fish-s2-pro | ❌ | ❌ | ✅ 行内 [tag] | ✅ voice_id + ref_text |
| gpt-sovits | ❌ | ❌ | ❌（仅语速） | ✅ voice_id + ref_text |
| voxcpm2 | ❌ | ✅ 描述生成 | ✅ 可控克隆 | ✅ voice_id（+ref_text 极致克隆） |
| moss / moss15 系列 | ❌ | ❌ | ❌ | ✅ voice_id |

- UI 模型名后的「拼」徽章表示可直接读拼音：IndexTTS-2.5 `<字|PINYIN>`、IndexTTS-2 大写 token（`HENG4ZAO1`）、MOSS15 小写带调（`heng4 zao1`）、Fish S2 Pro 音素标签、VoxCPM2 `{hang2}`；其它模型走同音字 `tts_text`；完整实测见 `docs/TTS拼音能力实测-2026-12-08.md`；
- ASR / TTS / IMG 的层级关系见 `docs/调度模型总览-2026-12-11.md`，域内调度规则见 `docs/多域调度规则-2026-12-10.md`；
- `design` = 按描述生成新音色；`style` = 给已有音色加情绪/语气，两者是不同能力；
- Breeze TTS 2 的 design/style 都由 `instruct` 表达：不传 `voice_id` 是 reference-free 设计，传 `voice_id` 是 direction（保留音色改情绪/语速）；支持 `(laugh)` / `[笑]` 等行内发声标签，设计/方向默认 `cfg_scale=4.0`；
- Qwen 的 `instruct` 属于 design，和 `voice_id` 互斥，同时传返回 400；CosyVoice3 / IndexTTS2 的 `instruct` 属于 style，可与 `voice_id` 同时使用。
- Qwen 的 CustomVoice / VoiceDesign / Base 三个子模型同时驻留，分别由 `speaker` / `instruct` / `voice_id` 选择入口；单个请求只走其中一个，多请求可在不同 worker 上并行。

- 新增「预置音色」tab：qwen3-tts 的 9 个 speaker 多选，走 `/api/tts/synth_job`，结果进语音库。
- 网关 `/api/speak` 支持 qwen3-tts 的 `voice_id` 克隆（取 BFF 音色库参考音频走本地克隆）；原有 `speaker` / `instruct` 调用不变。

## 1.8.0 VoiceHub 批量 TTS（2 worker）

- TTS 改为 **2 个 worker（GPU0/1，端口 5570/5571）**，每个 worker 加载 CustomVoice + VoiceDesign + Base 三个变体
- 新增 `POST /api/tts/batch`：一次提交多个分段，按文本长度/显存动态分 batch，2 个 worker 并行，返回 ZIP + `manifest.json`
- 新增克隆音色库：`POST /api/tts/voices/clone` 上传参考音频返回 `voice_id`；后续可用 `voice_id` 复用，不再重复上传
- 新增 `POST /api/tts/voices/design`：VoiceDesign 生成一次 → 存为 Clone 音色，避免跨 lane 音色漂移
- 单条 `POST /api/tts/speak` 增加可选 `lane`（0/1），不传则轮询
- 默认动态 token 预算 12000；3000 字长文本建议 batch=1–2，生产切块 ≤1500 字

## 1.7.3 TTS 轮播只播勾选项

- 「自动轮播」只播放当前勾选的语音，不再默认播放整页
- 未勾选时点击会飘窗提示「请先选择要轮播的语音」，不会启动

## 1.7.2 Nemotron 改用标准 W4A8

- int8dense 文件在 ComfyUI 0.46 + comfy_kitchen 0.2.41 的 fast 路径下会输出绿色噪声，已弃用
- 改用节点默认的 `nemotron_labs_image_30b_a3b_w4a8.safetensors`（22.7GB），fast 路径实测 3090 约 45s/1024²（含加载）
- `MODELS["nemotron"].needs` 和 `wf_nemotron` 均已切换到 W4A8

## 1.7.1 TTS 排队计数修正

- `/api/tts/status` 在 TTS 服务 ready 时直接使用服务端的 `active/pending`，不再把“已受理”算成排队
- BFF 本地计数只在加载三个模型、等待图像任务等切换阶段使用
- 生成中只显示“正在生成 N 个”，没有真实等待时不再出现“排队中 1 个”

## 1.7.0 生成对比新增 FLUX.2 Klein 与 Nemotron

- 新模型 `flux2klein`（FLUX.2 Klein 4B，4 步）和 `nemotron`（Nemotron-Labs-Image-30B-A3B，W4A8）
- 仅走 ComfyUI；`MODELS`/`WF_BUILDERS`/`MODEL_WORKFLOWS`/`MODEL_ALIASES` 已接入，`_run_model_impl` 强制 comfy
- 前端模型卡自动出现，可直接在「生成对比」里勾选；`/v1/images/generations` 和 `/api/compare` 均支持
- 权重路径见 §2.7；Nemotron 需要主权重 21.6GB + tokenizer 1.24GB

## 1.6.6 API 说明下载

- API 页右上角新增「下载 API 说明」，对应 `GET /api/docs`，返回完整 Markdown 文档
- 文档覆盖文生图、图片编辑、多模型对比、TTS 三类接口、语音记录、apikey/Bearer/会话鉴权、HTTPS 证书和错误码
- 文件下载名为 `ImageHub-API.md`

## 1.6.5 TTS apikey 与图像 API 一致

- `POST /v1/audio/speech`、`POST /api/tts/speak` 请求体支持 `apikey`
- `POST /api/tts/clone` 表单支持 `apikey`
- `GET /api/tts/history`、`GET /api/tts/audio/{file}`、`DELETE /api/tts/history/{id}` 支持 `?apikey=`
- 批量删除/打包下载请求体支持 `apikey`；仍支持 `Authorization: Bearer` 和网页会话

## 1.6.4 必要信息飘窗化

- 模型列表、项目、设置、功耗、Key、用户、审计等加载失败 → 右下角红色飘窗
- 预热加载、生成/对比/编辑失败、历史删除/清空、设置保存、Key/项目创建、功耗设置、TTS 加载/释放 → 成功/失败飘窗
- 破坏性操作（删除、清空、模型切换风险）仍保留 `confirm`；轮询类失败不反复刷屏

## 1.6.3 顶部模型状态与生成飘窗

- 顶部导航右侧常驻两个状态标签：`图像 …`（已加载/生成中/切换中/未加载）和 `TTS …`（已加载/生成中/加载中/排队/未加载），所有 tab 可见
- 点「生成语音」自动加载 TTS；加载三个模型、等待图像任务、排队或合成中时，右下角飘窗实时提示；完成/失败有对应提示
- `/api/tts/status` 合并 BFF 本地加载/排队状态，`loading/error/pending` 不再只依赖 TTS 子服务

## 1.6.2 TTS 记录下载与轮播

- 每条生成记录增加「下载」；选中 1 条直接下载 WAV，选中多条打包 ZIP（`POST /api/tts/history/batch-download`）
- 「自动轮播」按当前页或选中记录顺序自动播放：当前行高亮、滚动到可视区、播放结束自动下一条；离开 TTS 页自动停止
- 单文件下载仍走 `GET /api/tts/audio/{file}`，多文件 ZIP 内含按时间/变体命名的 `.wav`

## 1.6.1 TTS 语音库与 API 文档

- TTS 页新增「生成记录」列表：播放、多选、单条/批量删除、生成时间、音频时长、生成用时、大小
- 语音库独立于图像图库：单独 `tts_audio` 表 + `output/tts/` 目录，不写 `jobs`；接口 `GET/DELETE /api/tts/history`、`POST /api/tts/history/batch-delete`、`GET /api/tts/audio/{file}`
- API 调用页重做：文生图 / 图片编辑 / 多模型对比 / TTS 语音 / 语音记录 / 鉴权与证书，每块带 curl 示例和参数表
- API 页顶部显示当前访问地址（IP + 端口），示例自动替换为当前地址，换机器/端口不用改文档
- 右上角「证书」按钮：下载 `imagehub.crt` + Windows/Linux/macOS/Firefox 安装步骤

## 1.6.0 TTS 与 HTTPS

- 新增 **TTS tab**：Qwen3-TTS 1.7B 三个变体（CustomVoice / VoiceDesign / Base 克隆）同时加载
- 原生 Web UI（不使用 Gradio）：自定义音色、声音设计、声音克隆；支持文件上传和 HTTPS 下麦克风录音
- 独立 TTS 服务 `tts_service/`：`127.0.0.1:5570`，独立 conda 环境 `qwen-tts`
- **图像与 TTS 不共存**：图像请求先停整个 TTS 服务（三个模型），TTS 请求先停图像；双方忙则 FIFO 排队
- TTS 输出只在 Web UI/API 返回，不进历史、不写 SQLite、不生成缩略图
- 后端 `https://<IP>:5569`（自签证书）；Web 入口 `https://192.168.0.50:8443`（TProxy CA）；`YZ_LOGIN_URL` 仍指向 yz-login 的 HTTP 地址

## 1.4.0 主要更新

- **双后端可切换**：`直连 diffusers`（每模型一个独立 FastAPI 服务，`services/` 目录）与 `ComfyUI`，可在页面底部切换并保存到 `settings.json`
- **API 增加 `backend` 参数**：`comfyui | direct`，按请求选择后端；省略则用全局设置
- **模型卡「生成」按钮**：按当前提示词、尺寸、种子、后端直接出图，结果进入「对比结果」列表并立即写入历史
- **运行设置面板**：后端切换、vLLM 空闲门控、GPU 锁频（1410MHz）开关，一键保存
- **3.6 对话压测**：页面内开始/停止，实时显示 ok/err/耗时
- **历史记录元数据**：每条记录显示分辨率 · seed · 耗时
- **尺寸保护**：按模型校验最大分辨率（qwen 1024，其余 2048），超限直接返回明确错误
- **稳定性提示**：vLLM 满载时切换图像后端可能触发整机冻结（跨 GPU 显存分配 + P2P 同步问题），建议低峰切换或开启门控

---

## 特性

- **多模型统一入口**：H3-Image / Qwen-Image-2.1（原版 + 无限制）/ Z-Image-Turbo / MOSS-Image / Qwen-Image-Edit-2511 / FLUX.2 Klein / Nemotron-30B
- **按需加载 + 常驻复用**：请求哪个模型自动加载，加载后不卸载；同模型并行、跨模型排队，不打断进行中的生成
- **网页对比**：同一提示词多模型并排出图，支持灯箱放大（滚轮缩放/拖动）、历史缩略图、复制提示词、批量删除；刷新或切换页面不影响执行中的对比（自动续接）
- **图片编辑**：上传新图或直接选用历史图，用自然语言指令修改
- **OpenAI 兼容 API**：`POST /v1/images/generations`，可直接用 OpenAI SDK
- **单卡可跑**：除 qwen 的 ComfyUI 路径外，所有图像模型均可在单张 24G 卡上运行（GPU1 被 vLLM 占用时仍可用）
- **TTS 多模型网关（:5576）**：Qwen3-TTS / CosyVoice3 / IndexTTS2 / MOSS-TTS / MOSS-VG / MOSS-TTS v1.5（bf16/q8/q6/q4/8B），统一 `model` 参数加载与调用，与图像模型互斥排队
- **运维友好**：GPU 功耗上限控制（网页可调）、功耗/温度日志（重启溯源）、SSO 接入（yz-login）、systemd 服务化、HTTPS

---

## 架构

```
浏览器 / 程序 (HTTP)
        │
        ▼
  ImageHub BFF (FastAPI :5569, HTTPS)
  ├─ 模型驻留管理器（同模型并行 / 跨模型排队）
  ├─ 工作流模板（每个模型一套）
  ├─ 历史记录（SQLite）+ 图片代理
  ├─ OpenAI 兼容 API
  ├─ TTS 反代 + GPU 资源仲裁（图像 ↔ TTS 互斥）
  └─ SSO 回调（可选）
        │  ComfyUI HTTP API (/prompt /history /free)
        ▼
  ComfyUI (:5568)  ── MultiGPU 加载器 ──►  GPU0/1/2/3
  TTS 网关 tts_multi (:5576) ── 11 个语音模型 worker ──►  GPU0/1
     其中 qwen3-tts 由 BFF 自管（tts_service :5570/:5571）
        │
        └─ 模型权重（GGUF / safetensors）
```

---

## 支持模型

| key | 模型 | 参数 | 默认尺寸 | 实测单卡(GPU0 24G) | 说明 |
|-----|------|------|---------|----------|------|
| `h3` | MiniMax H3-Image（GGUF Q5/Q6） | 33B DiT（6 步） | 2048×2048 | ✅ 直连 25.5s / ComfyUI 27.1s（16.8G 显存 + 19.3G 内存卸载） | 画质最强，中文文字最好 |
| `qwen` | Qwen-Image-2.1-Turbo | 7B DiT（8 步） | 1024×1024 | ⚠️ 直连 51.1s（`QIMAGE_SPLIT=0`）；ComfyUI 单卡 OOM | 中文排版强 |
| `qwen_uc` | Qwen-Image-2.1-Turbo（无限制） | 同上 + abliterated 编码器 | 1024×1024 | ⚠️ 同 qwen | 同画质，限制更少 |
| `zimage` | Z-Image-Turbo | 6B DiT（8 步） | 1024×1024 | ✅ 直连 23.2s / ComfyUI 20.2s | 速度最快 |
| `moss` | MOSS-Image-SFT | 5B DiT（25 步） | 1024×1024 | ✅ 直连 52.7s / ComfyUI 34.2s（23.9G） | 布局/海报专精 |
| `flux2klein` | FLUX.2 Klein 4B | 4B（4 步） | 1024×1024 | ✅ ComfyUI 15.6s | 速度最快，英文/写实强 |
| `nemotron` | Nemotron-Labs-Image-30B-A3B | 30B/3B W4A8 | 1024×1024 | ✅ ComfyUI 29.4s（20.3G） | 自回归，写实/长提示词强 |
| — | Qwen-Image-Edit-2511 | 20B DiT（40 步） | 1024×1024 | ✅ 服务可单卡加载（需图片输入） | 图片编辑（`/api/edit`） |

> 单卡数据为 2026-12-04 在 GPU0（24G，其余卡被 vLLM 占用）实测；ComfyUI 模式按设置
> `img_models.<模型>.gpus` 自动放置 DiT/VAE 与文本编码器，单卡时两者同卡。
> 显存参考：moss ComfyUI 23.9G、h3 ComfyUI 22.4G、nemotron 20.3G、qwen 直连 20.9G。

### TTS（tts_multi 网关 :5576）

| model | 模型 | 输出 | 能力 | 说明 |
|-------|------|------|------|------|
| `qwen3-tts` | Qwen3-TTS 1.7B 三合一 | 24k | 预置 / 设计 / 克隆 | BFF 自管生命周期；CustomVoice 9 个 speaker |
| `cosyvoice3` | Fun-CosyVoice3 0.5B | 24k | 设计 / 克隆 | 最快、最省显存（3.9G），支持方言与文字设计 |
| `indextts2` | IndexTTS2 1.5B | 24k | 克隆 | 情感/时长控制强（8.1G） |
| `indextts2-5` | IndexTTS-2.5 0.8B | **22.05k** | 克隆 / 情绪 / 语速 | 中英日西阿；RTF 约 0.2，约 7~8G |
| `breeze-tts` | Breeze TTS 2 3B | 24k | 设计 / 克隆 / 方向 | 中英；实测约 8.7~8.9G/实例，流式低延迟；权重非商用 |
| `fish-s2-pro` | Fish Audio S2 Pro 4.56B | 44.1k | 克隆 / 行内 tag 情绪 | 80+ 语言；实测约 20.1G/实例、1 个/卡，RTF 1.15~1.28（3090）；权重非商用 |
| `gpt-sovits` | GPT-SoVITS V5 | 48k | 克隆 / 语速 | 5s 零样本；实测约 2.5G/实例、3 个/卡，RTF 1.32（3090）；MIT |
| `voxcpm2` | VoxCPM2 2B（OpenBMB） | **48k** | 设计 / 克隆 / 风格 / **LoRA** | 30 语言+9 方言；实测约 5.4~6.0G/实例、2 个/卡；LoRA adapter 先支持 `fdspeech`，见 `docs/VoxCPM2-LoRA试接说明-2026-12-09.md` |
| `moss` | MOSS-TTS-Local 1.7B | 24k | 克隆 | 长文本稳定（13.4G） |
| `moss-vg` | MOSS-VoiceGenerator 1.7B | 24k | 设计 / 克隆 | 文字描述生成音色（设计层） |
| `moss15` | MOSS-TTS-Local v1.5 4B GGUF bf16 | **48k 立体声** | 克隆 | 官方包；31 语言、`[pause 3.2s]`（约 20G，每卡 1 个） |
| `moss15-8b` | MOSS-TTS v1.5 8B GGUF q8_0 | 24k | 克隆 | 中英克隆（13.2G，RTF 0.32） |

TTS 的部署/调用能力见 `GET /api/models` 的 `capabilities` 字段；`/api/models` 只列出设置页启用的模型。

0.39.77 的 TTS 租约释放采用全域安全闭环：已 acquire 的请求由 `users` 配对计数，撤销只阻止新代次，已持票请求继续完成；最后 `put` 后才由后台 single-flight 执行本地停止、网关 hard+hold、队列/进程/端口/健康核验、中心 release 与同 token unblock。任何终态未知都保持 blocked 和租约，不把无监听端口直接当作旧进程已退出。hold registry 当前为进程内状态，不包含网关重启恢复；本项不改变公开 API，也不代表其它域租约或完整 P1 已完成。

历史时点状态（2026-12-16）：0.39.77 已部署 50/70/71，两条受控 Qwen 请求均成功，71 完成 released/unblock，中心租约与 unresolved 均为 0；OCR/PADDLEOCR 与公开接口恢复正常（当前生产版本见顶部说明）。

网关与图像调度共用 `queue_sched`（号牌队列、多数派切换、防抖），与图像模型互斥：
图像请求到达时先调网关 `/api/drain` 让等待中的 TTS 请求让位并全卸其模型。
接口与参数详见 `docs/TTS多模型API调用说明.md`，调度逻辑见 `docs/TTS调度逻辑说明.md`；
GPT-SoVITS V5 接入与字典实测见 `docs/GPT-SoVITS-V5接入与字典测试-2026-12-08.md`。
VoxCPM2 LoRA：`/api/lora` 列表/上传/删除，`/api/speak` 传 `adapter_id`，见 `docs/VoxCPM2-LoRA试接说明-2026-12-09.md`。

### ASR（asr_multi 网关 :5577）

| model | 模型 | 显存（实测） | 速度（3090） | 说明 |
|-------|------|------:|------:|------|
| `qwen3-asr-1.7b` | Qwen3-ASR 1.7B | 约 4.5G | RTF 0.18~0.24 | 30 语言 + 22 中文方言，Apache-2.0，默认主模型 |
| `paraformer-zh` | Paraformer-zh 220M | 约 1G | RTF 0.05~0.06 | 中文流式/长音频，FunASR |
| `sensevoice-small` | SenseVoice-Small 234M | 约 1G | RTF 0.01~0.04 | 短音频、情绪/事件检测 |
| `whisper-large-v3-turbo` | Whisper large-v3-turbo | 约 3~4G | RTF 0.10 | 99 语言，MIT |
| `granite-speech-4.1-2b` | Granite Speech 4.1 2B | 约 4.7G | RTF 0.095（25s 样例） | 英语/翻译 |

- 设置页新增「ASR 运行」分组，语义与 TTS 一致：worker 数＝每卡 worker 数，并发＝勾选卡数 × worker；
- **0.39.87 起（已部署）**：ASR 组按 GPU 冲突准入——同卡互斥，异卡不同 ASR 模型可并行；跨域（图像/TTS）按目标 GPU 冲突只让路/停止冲突的 ASR 组，不冲突组继续运行；详见 `docs/ASR多卡按组运行与租约容量规则-2026-12-17.md`。**历史（0.39.85 及之前）**：ASR / TTS / IMG 三类互斥、ASR 同类一次只驻留一个模型；模型级 legacy 行为仅在无组上下文时保持。
- ASR 空闲超过 `asr_idle_ttl_s`（默认 300 秒）自动卸载，给其它类让路；0=常驻；
- 兜底默认 `paraformer-zh`（220M，最小）；请求模型不可用时自动切换，响应带 `fallback_from`；
- 单卡 worker 上限：Qwen3 4、Paraformer 16、SenseVoice 16、Whisper 10、Granite 4（实测值见接入文档）；
- 对外接口：`POST /v1/audio/transcriptions`（OpenAI 兼容）；只读观测接口 `GET /api/queue`（使用 `ASR_GATEWAY_KEY` 鉴权，返回 `queue_sched` 快照 + `loading={}`/`loading_total=0`，不改调度）；节点心跳可只读观测 ASR 队列 active/waiting+loading_total 与 hot 已加载模型（不可达/非法快照跳过 ASR，不伪造 0；0.39.64 历史时点已 push 功能分支、当时未部署生产，后续已随生产升级上线）；
- ASR/TTS/OCR/PADDLEOCR 观测边界：ASR 只覆盖同步转写经网关 `queue_sched` 的队列与 hot；TTS 完整统一适配器（0.39.66 历史时点记录，后已随生产升级上线；本地 sched/租约等待/load-preload active/async 任务/网关 targets+loading_total/Qwen 双路径去重，任意来源不可靠跳过不伪造 0），`loading_extra`/Qwen max 去重为保守口径，网关 clone/lora 空窗等仍属已说明边界；OCR/PADDLEOCR（0.39.67）只读各自网关 `GET /health`：`ocr_gateway.py` 两种模式均暴露只读 `serving`/`waiting`，OCR 映射 active=serving、queue=waiting、loaded_models 无可靠模型名固定 `[]`（不猜测），PADDLEOCR 要求 `controller.ok=true` 且 `engines_state=="known"`，`engines` ready 名排序为 loaded_models，控制器不可达/unknown/字段缺失或非法跳过该域、不伪造 0；仅覆盖网关 health 观测视图，不代表 OCR/PADDLEOCR 业务任务队列的完整观测。完整 P0/P0b 与生产部署仍未完成；全业务位置/owner 只读矩阵与 P0b 阶段验收记录见 `docs/GPU卡池业务位置与权限矩阵-2026-12-15.md`（不代表完整 P0/P0b）；
- 安装、API 与实测见 `docs/ASR接入与实测-2026-12-09.md`；
- 调度层级与各域规则见 `docs/调度模型总览-2026-12-11.md` 与 `docs/多域调度规则-2026-12-10.md`。

---

## 环境要求

| 项目 | 要求 |
|------|------|
| 操作系统 | Linux（推荐 openEuler / Ubuntu） |
| Python | 3.10+ |
| GPU | 2× 24GB NVIDIA（3090/4090 等），CUDA 12.x/13.x |
| 内存 | ≥ 64GB（建议 128GB） |
| 磁盘 | ≥ 300GB（模型权重） |
| 引擎 | ComfyUI ≥ 0.46 + 自定义节点（GGUF / MultiGPU） |
| TTS 引擎 | `qwen-tts==0.1.1` + 独立 conda 环境 `/opt/conda3/envs/qwen-tts` |
| 音频工具 | `ffmpeg`（参考音频转 24kHz 单声道 WAV） |
| 证书 | 自签证书 `/etc/imagehub/tls/imagehub.crt|key`（HTTPS） |

> ⚠️ **3090（sm_86）对 convrot 系量化因模型/算子而异**：部分 int8_convrot / w4a8 权重加载会触发 `CUDA illegal memory access`，必须逐个实测；已知可用的有 int8 convrot 3.5G 版和 Nemotron W4A8。不确定时优先 **GGUF** 或 **bf16**。

---

## 部署步骤

### 0. 部署前空闲闸门（0.39.68）

统一使用 `tools/deploy_idle_gate.py`，不手工拼接 drain/iptables 命令。管理员令牌通过环境变量传入，不写入命令行、状态文件或日志：

```bash
export IMAGEHUB_ADMIN_TOKEN='<管理员令牌>'
python3 tools/deploy_idle_gate.py \
  --center-url https://192.168.0.50:8443 \
  --ca /path/to/tproxy-ca.crt \
  engage --ocr-ssh root@71
python3 tools/deploy_idle_gate.py \
  --center-url https://192.168.0.50:8443 \
  --ca /path/to/tproxy-ca.crt \
  verify --samples 3 --interval 2 --timeout 300
# 部署/验收结束后恢复 drain 与 OCR 规则
python3 tools/deploy_idle_gate.py \
  --center-url https://192.168.0.50:8443 \
  --ca /path/to/tproxy-ca.crt \
  release
```

- `engage` 在副作用前写入 0600 恢复状态；默认状态文件为 `/run/aster/deploy-gate.json`，父目录只新建为 0700，读取拒绝软链、非当前用户或组/其他可访问文件；所有计划 drain/防火墙对象都在清单内，响应丢失或 SSH 超时也纳入恢复；回滚完全成功才删状态文件。
- `verify` 只有连续多次 `idle=true` 才成功；请求超时受总 deadline 约束，晚于 deadline 的成功也拒绝；`--timeout 0` 只做一次立即探测。
- `release` 只恢复本工具创建的动作；OCR 检查故障不会误报为“规则不存在”，部分失败保留状态供重试。
- 全程 HTTPS + CA 校验，禁止重定向；OCR SSH 只执行固定 iptables 参数，不接受任意远程命令。

### 1. 安装 ComfyUI 与自定义节点

```bash
cd /opt
git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI
pip install -r requirements.txt

cd custom_nodes
git clone --depth 1 https://github.com/city96/ComfyUI-GGUF.git
git clone --depth 1 https://github.com/pollockjj/ComfyUI-MultiGPU.git
pip install gguf
```

### 2. 下载模型权重

ComfyUI 模型目录结构：

```
ComfyUI/models/
├── diffusion_models/
├── text_encoders/
└── vae/
```

推荐用 `hf`（HuggingFace）或 `modelscope` 下载，再用软链接放入 ComfyUI。

#### 2.1 H3-Image（GGUF）

```bash
# DiT（Q5_K_M，13.1G）
hf download Abiray/MiniMax-H3-Image-GGUF \
  --local-dir /opt/models/Abiray/MiniMax-H3-Image-GGUF \
  --include "MiniMax-H3-Image-Pruned-Q5_K_M.gguf"

# H3 专用文本编码器（Q4_K_M，13.6G）——必须用这个，通用 Qwen3-VL GGUF 不兼容
hf download Abiray/MiniMax-H3-GGUF \
  --local-dir /opt/models/Abiray/MiniMax-H3-GGUF \
  --include "text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf"

# VAE（24 通道图像 VAE，2.2G）
modelscope download --model MiniMax/MiniMax-H3-Image \
  --local_dir /opt/models/MiniMax/MiniMax-H3-Image --include "vae/*"

ln -sf /opt/models/Abiray/MiniMax-H3-Image-GGUF/MiniMax-H3-Image-Pruned-Q5_K_M.gguf \
       ComfyUI/models/diffusion_models/
ln -sf /opt/models/Abiray/MiniMax-H3-GGUF/text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf \
       ComfyUI/models/text_encoders/
ln -sf /opt/models/MiniMax/MiniMax-H3-Image/vae/diffusion_pytorch_model.safetensors \
       ComfyUI/models/vae/minimax_h3_vae.safetensors
```

#### 2.2 Qwen-Image-2.1-Turbo（+ 无限制编码器）

```bash
# DiT + 编码器 + VAE（bf16，共 30.2G）
modelscope download --model Comfy-Org/Qwen-Image-2.1 \
  --local_dir /opt/models/Comfy-Org/Qwen-Image-2.1 \
  --include "diffusion_models/qwen_image_2.1_turbo_bf16.safetensors" \
            "text_encoders/qwen3vl_8b_bf16.safetensors" \
            "vae/qwen_image_2.1_vae_bf16.safetensors"

# 无限制版编码器（abliterated，16.3G）
hf download abenzerps/Qwen-Image-2.1-Uncensored-GGUF \
  --local-dir /opt/models/Comfy-Org/Qwen-Image-2.1-UC \
  --include "text_encoders/qwen3vl_8b_bf16.safetensors"

ln -sf /opt/models/Comfy-Org/Qwen-Image-2.1/diffusion_models/qwen_image_2.1_turbo_bf16.safetensors \
       ComfyUI/models/diffusion_models/
ln -sf /opt/models/Comfy-Org/Qwen-Image-2.1/text_encoders/qwen3vl_8b_bf16.safetensors \
       ComfyUI/models/text_encoders/
ln -sf /opt/models/Comfy-Org/Qwen-Image-2.1/vae/qwen_image_2.1_vae_bf16.safetensors \
       ComfyUI/models/vae/
ln -sf /opt/models/Comfy-Org/Qwen-Image-2.1-UC/text_encoders/qwen3vl_8b_bf16.safetensors \
       ComfyUI/models/text_encoders/qwen3vl_8b_uncensored.safetensors
```

#### 2.3 Z-Image-Turbo

```bash
modelscope download --model Comfy-Org/Z-Image-Turbo \
  --local_dir /opt/models/Comfy-Org/Z-Image-Turbo \
  --include "split_files/diffusion_models/z_image_turbo_bf16.safetensors" \
            "split_files/text_encoders/qwen_3_4b.safetensors" \
            "split_files/vae/ae.safetensors"

ln -sf /opt/models/Comfy-Org/Z-Image-Turbo/split_files/diffusion_models/z_image_turbo_bf16.safetensors \
       ComfyUI/models/diffusion_models/
ln -sf /opt/models/Comfy-Org/Z-Image-Turbo/split_files/text_encoders/qwen_3_4b.safetensors \
       ComfyUI/models/text_encoders/
ln -sf /opt/models/Comfy-Org/Z-Image-Turbo/split_files/vae/ae.safetensors ComfyUI/models/vae/
```

#### 2.4 MOSS-Image-SFT

```bash
modelscope download --model Comfy-Org/MOSS-Image \
  --local_dir /opt/models/Comfy-Org/MOSS-Image \
  --include "diffusion_models/moss_image_sft_bf16.safetensors" \
            "text_encoders/qwen3.5_9b_bf16.safetensors" \
            "vae/flux2-vae.safetensors"

ln -sf /opt/models/Comfy-Org/MOSS-Image/diffusion_models/moss_image_sft_bf16.safetensors \
       ComfyUI/models/diffusion_models/
ln -sf /opt/models/Comfy-Org/MOSS-Image/text_encoders/qwen3.5_9b_bf16.safetensors \
       ComfyUI/models/text_encoders/
ln -sf /opt/models/Comfy-Org/MOSS-Image/vae/flux2-vae.safetensors ComfyUI/models/vae/
```

#### 2.5 Qwen-Image-Edit-2511（图片编辑）

```bash
# DiT（GGUF Q6_K，16.7G）——不要用 int8_convrot，3090 上会崩
hf download unsloth/Qwen-Image-Edit-2511-GGUF \
  --local-dir /opt/models/Comfy-Org/Qwen-Image-Edit-2511-gguf \
  --include "qwen-image-edit-2511-Q6_K.gguf"

# 文本编码器（Qwen2.5-VL-7B，8.7G）
modelscope download --model Comfy-Org/Qwen-Image_ComfyUI \
  --local_dir /opt/models/Comfy-Org/Qwen-Image_ComfyUI \
  --include "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"

# VAE（Wan 2.1，243M）
modelscope download --model Comfy-Org/Wan_2.1_ComfyUI_repackaged \
  --local_dir /opt/models/Comfy-Org/Wan2.1 --include "split_files/vae/wan_2.1_vae.safetensors"

ln -sf /opt/models/Comfy-Org/Qwen-Image-Edit-2511-gguf/qwen-image-edit-2511-Q6_K.gguf \
       ComfyUI/models/diffusion_models/
ln -sf /opt/models/Comfy-Org/Qwen-Image_ComfyUI/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors \
       ComfyUI/models/text_encoders/
ln -sf /opt/models/Comfy-Org/Wan2.1/split_files/vae/wan_2.1_vae.safetensors ComfyUI/models/vae/
```

#### 2.6 Qwen3-TTS 1.7B（TTS tab）

```bash
# 独立环境（官方包要求 transformers==4.57.3，与 imagegen 的版本冲突）
/usr/bin/python3 -m venv /opt/conda3/envs/qwen-tts
/opt/conda3/envs/qwen-tts/bin/pip install --upgrade pip
/opt/conda3/envs/qwen-tts/bin/pip install torch torchaudio
/opt/conda3/envs/qwen-tts/bin/pip install qwen-tts==0.1.1

# 三个 1.7B 变体（每个约 4.5GB，含自带 speech_tokenizer）
export HF_HUB_DISABLE_XET=1
HF=/opt/conda3/envs/imagegen/bin/hf
D=/opt/models/Qwen3-TTS
$HF download Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --local-dir $D/CustomVoice
$HF download Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign --local-dir $D/VoiceDesign
$HF download Qwen/Qwen3-TTS-12Hz-1.7B-Base        --local-dir $D/Base
```

> 系统需要 `ffmpeg`（openEuler：`dnf install -y sox ffmpeg`）。

#### 2.7 FLUX.2 Klein 4B / Nemotron-30B-A3B（ComfyUI）

- FLUX：`/opt/ComfyUI/models/diffusion_models/flux-2-klein-4b-fp8.safetensors`（3.8GB）；文本编码器 `qwen_3_4b`、VAE `flux2-vae` 复用现有软链
- Nemotron：主权重 `models/diffusion_models/nemotron-image/nemotron_labs_image_30b_a3b_w4a8_int8dense.safetensors`（21.6GB）+ pixel decoder `models/vae/nemotron-image/nemotron_labs_image_tokenizer_bf16.safetensors`（1.24GB）
- 节点：`ComfyUI-Nemotron-Image`（commit `8f0d8e2`）；下载后需重启 ComfyUI，decoder 才会出现在下拉框

```bash
hf download PedroMarinhoDev/Nemotron-Labs-Image-ComfyUI \
  nemotron_labs_image_30b_a3b_w4a8_int8dense.safetensors \
  --local-dir /opt/ComfyUI/models/diffusion_models/nemotron-image
hf download PedroMarinhoDev/Nemotron-Labs-Image-ComfyUI \
  nemotron_labs_image_tokenizer_bf16.safetensors \
  --local-dir /opt/ComfyUI/models/vae/nemotron-image
```

> 两个模型只走 ComfyUI，不支持直连后端；在「生成对比」里选中即可。

### 3. 部署 ImageHub

```bash
mkdir -p /opt/vLLM/imagehub
cp app.py index.html run.py tlsutil.py /opt/vLLM/imagehub/
cp -r tts_service /opt/vLLM/imagehub/
pip install -r requirements.txt

# 环境变量（可选，SSO 与数据库注册用；不配也能跑）
cp .env.example /opt/vLLM/imagehub/.env
chmod 600 /opt/vLLM/imagehub/.env
# 编辑 .env 填入 YZ_APP_ID / YZ_APP_SECRET / SESSION_SECRET

# HTTPS 自签证书（SAN 包含 192.168.0.70 和 127.0.0.1）
mkdir -p /etc/imagehub/tls && chmod 700 /etc/imagehub/tls
openssl req -x509 -newkey rsa:2048 -nodes -days 825 \
  -keyout /etc/imagehub/tls/imagehub.key \
  -out /etc/imagehub/tls/imagehub.crt \
  -subj "/CN=192.168.0.70" \
  -addext "subjectAltName=IP:192.168.0.70,IP:127.0.0.1"
chmod 600 /etc/imagehub/tls/imagehub.key
```

> 页面右上角「证书」按钮可下载 `imagehub.crt` 并查看 Windows/Linux/macOS/Firefox 安装步骤；脚本也可直接 `GET /api/tls/cert`。只分发 `.crt`，不要分发 `.key`。

手动启动测试：

```bash
cd /opt/vLLM/imagehub && python run.py
# 后端直连：https://<服务器IP>:5569（自签证书）
# Web 入口：https://192.168.0.50:8443（TProxy CA 证书，反代到 5569）
```

### 4. systemd 服务

```bash
# ComfyUI 引擎（由 ImageHub 按需拉起，因此可不设开机自启）
cp comfyui-h3.service /etc/systemd/system/   # 按需修改路径
systemctl enable --now comfyui-h3

# ImageHub
cp imagehub.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now imagehub
```

### 5. 功耗与运维（可选，推荐）

```bash
cp gpu-power-cap.sh gpu-power-logger.sh /usr/local/bin/ && chmod +x /usr/local/bin/gpu-power-*.sh
cp gpu-power-cap.service gpu-power-logger.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now gpu-power-cap gpu-power-logger
```

- `gpu-power-cap`：开机限制 GPU 功耗（默认 300/300/250/250W，可用 `GPU0_LIMIT` 等环境变量覆盖）
- `gpu-power-logger`：每 5 秒记录功耗/温度到 `/var/log/gpu-power.log`，用于异常重启溯源
- `deploy-guard.sh`：安全重启（有生成任务时等待其完成）

---

## API

### 文生图（OpenAI 兼容）

> 70 后端默认 HTTPS（自签证书），命令行用 `--cacert /etc/imagehub/tls/imagehub.crt`；
> Web 入口 50:8443 使用 TProxy CA 证书，点「证书」下载 `tproxy-ca.crt`。

```bash
curl --cacert /etc/imagehub/tls/imagehub.crt \
  -X POST https://<IP>:5569/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","prompt":"赛博朋克城市夜景","size":"1024x1024","seed":42,"backend":"direct","response_format":"url"}'
```

| 参数 | 说明 |
|------|------|
| `model` | `h3` / `qwen` / `zimage` / `moss` / **`auto`** |
| `prompt` | 提示词 |
| `size` | `宽x高`，不传用模型默认 |
| `response_format` | `url`（相对路径）或 `b64_json` |
| `only_loaded` | `true` 时只用当前已加载模型，不触发加载（未加载返回 409/503） |
| `seed` | 随机种子，默认 42 |
| `backend` | `direct`（默认，或全局设置）/ `comfyui`（ComfyUI） |

`model: "auto"`：优先用当前已加载的模型；没有则回落到 `qwen`。

**分辨率上限**（服务端校验，超限返回明确错误）：`h3`/`qwen`/`zimage`/`moss` 均为 2048（moss 2048 极慢 ~8 分钟，不建议）。

> 说明：`qwen` 的 1536/2048 依赖 **VAE tiling**（服务已默认开启 `QIMAGE_VAE_TILING=1`），否则 VAE 解码会 OOM。实测 1024 约 10s、1536 约 26s、2048 约 52s（双卡 balanced）。

Python（OpenAI SDK）：

```python
from openai import OpenAI
import base64, httpx

client = OpenAI(
    base_url="https://<IP>:5569/v1", api_key="none",
    # 自签证书：让 httpx 信任证书文件；已导入客户端信任库时可省略
    http_client=httpx.Client(verify="/etc/imagehub/tls/imagehub.crt"),
)
r = client.images.generate(model="qwen", prompt="水彩橘猫", size="1024x1024",
                           response_format="b64_json")
open("out.png","wb").write(base64.b64decode(r.data[0].b64_json))
```

### 语音合成（TTS）

```bash
curl -X POST https://<IP>:5569/v1/audio/speech \
  -H "Authorization: Bearer ih-..." \
  -H "Content-Type: application/json" \
  -d '{"input":"你好，欢迎使用 ImageHub。","voice":"Vivian","language":"Chinese","response_format":"wav"}' \
  -o out.wav
```

| 接口 | 说明 |
|------|------|
| `POST /v1/audio/speech` | OpenAI 兼容，映射 CustomVoice；`input`、`voice`、`language`、`response_format=wav` |
| `POST /v1/audio/transcriptions` | OpenAI 兼容语音转文字；`file`、`model`、`language`、`response_format=json/text` |
| `POST /api/tts/speak` | Web UI 用；`variant=custom|design`、`text`、`language`、`speaker`、`instruct` |
| `POST /api/tts/clone` | multipart：`ref_audio`、`text`、`language`、`ref_text?`、`x_vector_only_mode?` |
| `POST /api/tts/voices/clone` | 注册克隆音色：`ref_audio`、`name`、`ref_text?` → `voice_id` |
| `GET /api/tts/voice_library` | 全部音色 + 每个音色支持的模型；models 带 `capabilities {preset, clone, design}` |
| `GET /api/pronunciation/capabilities` | 网关各模型的发音控制模式（inline_annotation / mixed_pinyin / homophone_only） |
| `POST /api/tts/synth_job` | 按 `items[{model,kind,voice_id|speaker}]` 异步合成（预置/克隆/设计） |
| `GET /api/tts/status` | TTS 状态（`loading/ready/error`、active/pending、图像侧状态） |
| `GET /api/tts/voices` | 预设音色和支持语言 |
| `POST /api/tts/load` · `POST /api/tts/unload` | 手动加载/释放三个模型 |

TTS 多模型网关（`:5576`，需 `X-Api-Key`）：

```bash
# 预置音色（仅 qwen3-tts）
curl -H "X-Api-Key: ih-..." -X POST http://<IP>:5576/api/speak \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-tts","text":"你好","language":"Chinese","speaker":"Vivian"}' -o preset.wav

# 克隆：先注册 voice_id，再合成（所有 clone=true 模型）
curl -H "X-Api-Key: ih-..." -X POST http://<IP>:5576/api/voices/clone \
  -F model=cosyvoice3 -F name=旁白 -F ref_text=参考文本 -F file=@ref.wav
curl -H "X-Api-Key: ih-..." -X POST http://<IP>:5576/api/speak \
  -H "Content-Type: application/json" \
  -d '{"model":"cosyvoice3","text":"你好","language":"Chinese","voice_id":"<id>"}' -o clone.wav
```

`GET /api/models` 返回设置页启用的模型及其 `capabilities {preset, clone, design}`；先查能力再选入口。

> TTS 鉴权与图像 API 一致：POST 用请求体/表单 `apikey`，GET 用 `?apikey=`；也支持 `Authorization: Bearer` 和网页登录会话。输出只在 HTTP 响应里返回，不写历史、不进图库。首次加载三个模型约 30~120 秒。

### 其他接口

| 接口 | 说明 |
|------|------|
| `GET /v1/models` | 模型列表 |
| `POST /api/compare` | 多模型对比，返回 `job_id` |
| `GET /api/jobs/{id}` | 对比任务进度与结果 |
| `POST /api/edit` | 图片编辑（`prompt` + `image_b64`） |
| `POST /api/launch` | 预热加载 |
| `GET /api/status` | 当前驻留模型 / 并发数 / 版本；0.40.14 起中心上的 `tts_queue` 聚合全部启用 TTS 节点网关队列（target key 带 `@server_id`） |
| `GET /api/power` · `POST /api/power` | GPU 功耗查询/设置 |
| `GET /api/history` · `DELETE /api/history/{id}` · `POST /api/history/batch-delete` | 历史记录 |
| `GET /api/version` | 版本号 |
| `GET /api/cluster/status` | 管理员：中心租约/等待 + P0a 只读 `slots`/`shapes` 观测快照（0.39.60）+ 服务器页只读卡池看板数据来源（0.39.63，已push远端 feat/gpu-pool-p0-observability，未部署生产） |
| `GET /api/cluster/deploy-gate/status` | 管理员只读部署空闲闸门（0.39.68，已合并 main `691f65a` 并部署 50/70/71）：只读聚合中心在途转发/active 租约/等待/心跳与启用非 local 节点 BFF `/api/status`（经 Agent 代理），返回 `ok/idle/reasons/server_time/active_forwards/active_leases/waiting/servers/domains`；fail-closed，不写配置/租约/队列/模型 |
| `POST /api/cluster/heartbeat` · `POST /api/cluster/lease/heartbeat` | 域心跳：旧管理端（管理员鉴权，body `server_id`）与节点专用端（`X-Agent-Token` → sid，忽略 body sid）；P0a Task 2（0.39.61）+ Task 3 节点被动生产者（0.39.62 含 fix round 2，5s 目标节拍+单轮有界，仅可靠生产 IMG/VID，TTS 缺测留 P0b，已push远端 feat/gpu-pool-p0-observability，未部署生产）；P0b Task 1（0.39.64，ASR 仅只读观测覆盖：ASR 网关 `GET /api/queue` + 心跳 ASR 域，未部署）；P0b Task 2（0.39.65，P0a 加固：节点心跳 64 KiB 流式上限且先鉴权后解析、`/api/cluster/status` 新增只读 `server_time`、前端 stale 使用服务端时间校正、生产者按本机只读 shapes 过滤 IMG/VID，未部署）；P0b 第二阶段 Task 1（0.39.66，TTS 完整统一观测适配器：租约等待/加载 active/async/网关 loading_total/Qwen 去重；本地提交未 push 未部署）；P0b 第二阶段 Task 2（0.39.67，OCR/PADDLEOCR 只读 health 观测：`/health` 增加 serving/waiting，BFF 读 5555/5562 映射 OCR/PADDLEOCR 心跳，控制器不可达/unknown/非法跳过不伪造 0；仅 health 观测视图，本地提交未 push 未部署） |
| `GET /api/settings` · `POST /api/settings` | 后端/门控/锁频设置（持久化到 settings.json） |
| `POST /api/stress36/start` · `POST /api/stress36/stop` · `GET /api/stress36/status` | 3.6 对话压测 |
| `/ocr/mineru/*` · `/paddleocr/*` | **中心 OCR/PADDLEOCR 命名空间（0.39.86 任务 10 已随 0.39.87 部署 50/71/70；OCR/PA 外部未接入）**：`/ocr/mineru/*` 剥前缀回源节点 MinerU 网关 5555，`/paddleocr/layout-parsing`→VL、`/paddleocr/ocr`→v6（节点网关 5562）；Aster 根 `/` 与 `/api/version` 保留平台语义；SSO/API Key，匿名 401；路由/模型/端口/auth/object_kind 以 `docs/contracts/ocr-paddleocr-routes.json` 为准。旧直连 5555/5562 随 0.39.87 部署切换退出；外部 MinerU/PADDLEOCR/Agent 未接入前新命名空间返回明确 503，不宣称多机上线。 |

### 调度行为

> **多机与域级租约（0.40.17 现行口径）**：多服务器下由中心按 `(server_id, domain, model)` 有效配置/心跳/数据亲和过滤候选，按固定组顺序（`server_id → gpus → group_id`）与请求模型 `effective_workers` 循环投放（0.40.12 起不再用 `remaining_capacity<=0` 过滤/截留，`remaining_capacity` 仅作观测、能力检查与循环步长）；无候选/无空闲卡时中心有界等待（504/429）。中心只把卡租给域：租约身份 `(server_id, domain, group_id)`（`group_id = make_group_id(domain, sorted(gpus))` 不含模型），租约形状为域级 canonical 卡形状（`gpus`/`cards=workers=capacity=len(gpus)`/`workers_map={g:1}`/`mem_budget_mb=0`），不再绑定模型级 workers/mem；请求 placement 仍保留请求 `model` 与模型级 profile；不同模型 placement 可 adopt 同一 active 域租约，节点在同租约内按请求模型加载/切换（TTS/ASR/IMG/VID）；同卡形状模型共享，多卡 `cards>1` 保持整组不拆给单卡模型；心跳按模型上报但同 GPU 组模型共享域级 `group_id`；active 域租约按 `(server, domain, gpus/group_id)` 跨模型复用；cycle 游标按 `(domain, scope)` 共享位置、按模型 `used_map` 计数与当前模型 `effective_workers` 步长；同租约或重叠 GPU 模型互斥、切换不打断在途；释放覆盖曾使用/全部相关模型及 GPU/进程/端口核验 fail-closed；配置收敛按域级 `(gid, gpus)`：任一启用模型仍支持卡集则保留租约，仅移除禁用/删除模型（保留 `used_profiles`），无任何启用模型支持时才整组释放；IMG/VID/ASR/TTS 统一按 GPU 组整组空闲 15 秒退租（0.40.21；期间新请求复用取消计时，配置收敛/撤销/服务停止/跨域让卡等仍立即释放；TTS 不再无限期空闲缓存）；可执行范围仅限 center-adopted 且注册模型，TTS 内部回调模型授权收紧，错误分类 fail-closed；旧模型级 `group_id`/shape 租约不复用，需维护窗口释放后三机同窗口升级、禁止混版。详见 `docs/域级租约规则-2026-12-19.md` 与设计 §25。下表为单节点域内行为补充。

| 场景 | 行为 |
|------|------|
| 同模型连续请求 | 复用已加载模型（只花生成时间） |
| 请求不同模型 | 等当前生成结束 → 卸载 → 加载新模型（+20~40s）；0.40.17 起可在同一域级租约内按请求模型 profile 切换，不打断在途 |
| 同模型并发 | 并行排队 |
| 跨模型并发 | 排队，不打断进行中的任务；同租约/GPU 重叠模型互斥 |
| 图像请求时 TTS 已加载 | 停整个 TTS 服务（三个模型）后再加载图像 |
| TTS 请求时图像已加载 | 停直连服务 / ComfyUI 后再加载 TTS |
| 图像与 TTS 同时请求 | 按到达顺序 FIFO 排队，不共存（同节点按 `(server_id, gpu)` 互斥；多机可经中心放置到不同节点并行） |
| 空闲 | 0.40.21 起 IMG/VID/ASR/TTS 统一按 GPU 组租约整组空闲 15 秒退租并释放显存；0.40.22 起 71 GPU0 的 MinerU（OCR/mineru）优先级高于其它域，MinerU 未获租约时低优先级域停止新准入并按 15 秒空闲退租让路：整组所有模型引用/active/pending 归零后计时，15 秒内新请求/adopt 复用取消计时，到期复用既有安全释放流程整组卸载/核验/中心 release；TTS 不再长期缓存；配置收敛/撤销/服务停止/跨域让卡等仍立即释放 |

> **P0b 逐接口回源矩阵（2026-12-16 基线；Task 10 与 Task 11 final fix 后更新至 248 行，BFF 205）**：248 行结构化记录与 AST/真实 middleware 对账；见 `docs/接口回源矩阵-2026-12-16.md`。只记录真实路由、权限和回源缺口，不表示现状权限合理、P2A 已完成或完整 P0b 通过。

> **历史时点记录 — TTS 安全释放 v2 Task 1（2026-12-16，0.39.77；后已审查并部署 50/70/71，见 NOTICE）**：撤销后 users>0 不放卡，put 在 releasing 也递减；users=0 后由后台 single-flight 按代次回收。新 acquire 等新一代，api_tts_gw 等待走线程池；真实异步双条目无 503。完整 pytest 706 passed、10 个既有失败。网关 hard 终态和持票 hold 未完成前不部署。BFF hard/hold 接入已审查 Approved，含同 token 响应丢失恢复与中心确认后才 unblock；相关 30 passed，网关侧仍待合并。

> **P0b oldest_wait_s（2026-12-16，0.39.76，已部署 50/70/71）**：IMG/VID/ASR/TTS 与 OCR/PADDLEOCR 网关均传递最长等待；中心可空持久化，缺字段=unknown、空队列=0，前端显示 oldest 秒数或 unknown。相关 292 passed，完整 pytest 682 passed、10 个既有失败。完整 P0/P0b 仍未通过，Task 2–4 待完成。

> **P1 同域扩容原子性（2026-12-15，0.39.75，已部署 50/70/71）**：写库成功后才发布扩容后的 GPU/workers/mem/TTL；失败保持旧租约不变。相关 143 passed，完整 pytest 672 passed、10 个既有失败。0.39.73/0.39.74 未通过审查、已撤回且未部署，TTS 安全释放另做 v2。

> **P1 waiter 授予门控（2026-12-15，0.39.72，已合并 main `3b80663` 并部署 50/70/71）**：禁用/删除服务器的存量 waiter 不得获票；同域 unknown/draining/expired 未解除时，不得换另一张空卡绕过。派发前先把过期 active 转 unknown。完整 pytest 671 passed、10 个既有失败；P0b 验收审查记录见 `docs/GPU卡池P0b完整验收记录-2026-12-15.md`（**未通过**，oldest_wait、真实业务队列、逐接口矩阵和非零生产对账待补），不代表 P1/P2A 已全部完成。

> **P1 租约 TTL 修复（2026-12-15，0.39.71，已合并 main `3aa516a` 并部署 50/70/71）**：过期 active 只转 `unknown` 并持久化，重启后继续占卡，不再自动 release/回填；同域不得复用已过期租约或在旧 unknown 未解除时另发新租约。旧 `free_gpus`、卡池槽位与部署闸门同步按 unknown 阻断；显式节点 release 或管理员人工强制 release 才能解除，renew 不得复活。grant/release/到期/续期先写库再发布内存状态。生产维护窗口与恢复验收通过，完整 pytest 669 passed、10 个既有失败；本项不代表卸载确认或 P1 全部完成。

> **P1 Qwen TTS 双重准入修复（2026-12-15，0.39.70，已合并 main `82a68a5` 并部署 50/70/71）**：tts_multi 仅在实际入队回调携带节点令牌、独立 `TTS_GATEWAY_KEY` 与 dispatch 标记；BFF 要求 node 角色、回环来源并校验全部凭据，中心和 Agent 剥离伪造头；快速路径只跳重复 `_admit`，仍保留租约与 begin/end。Agent 0.7.3 已离线签名、验签并发布，70/71 实际运行版本与哈希一致。生产 CLI 三次空闲采样、滚动重启、release 与 OCR 临时规则清理均通过；恢复后公开接口正常，OCR/PADDLEOCR serving/waiting=0。完整 pytest 654 passed、10 个既有失败，未增加；本项不代表 P1 全部完成。

> **P0b 租约历史清理（2026-12-15，0.39.69，已合并 main `7a66235` 并部署 50/70/71）**：新增每日 released 历史清理，保留每服务器最大 epoch；active 与未知时间行不删；不改活动租约、内存观测或模型行为。默认保留 7 天，`IMAGEHUB_CLUSTER_HISTORY_TTL_S` 可覆盖（最小 3600s）。生产 CLI 三次空闲采样与恢复验收通过，完整 pytest 646 passed、10 个既有失败。

> **部署空闲闸门当前状态（2026-12-15，0.39.68）**：已合并 `main`（`691f65a`）并部署 50/70/71。生产使用 CLI engage/verify/release：三次连续空闲采样通过，50→71→70 滚动重启后版本一致；release 恢复 drain 并移除 OCR 临时规则，恢复后未 drain 状态的 verify 正确非零。中心+CLI 85 passed，完整 pytest 641 passed、10 个既有失败；回滚备份与哈希见 NOTICE。

> **P0b 第二阶段当前部署状态（2026-12-15）**：0.39.67 已合并 `main`（提交 `09af5c6`）并部署 50/70/71；生产实测 71 TTS/OCR/PADDLEOCR 与 70 TTS/ASR/IMG/VID 心跳新鲜，OCR/PADDLE health 返回 serving/waiting=0，公开 8443/version=0.39.67、models=200，drain 与 OCR 临时规则已恢复。完整测试 556 passed、10 个既有失败，未触发真实 GPU 生成。TTS/OCR/PADDLEOCR 观测为只读网关/适配器视图，存在已记录保守边界；完整 P0/P0b 验收与 P2A 权限修复仍未完成。
>
> **P0b 阶段一当前部署状态（2026-12-15）**：0.39.65 已合并 `main`（提交 `65d2e22`）并部署 50/70/71；生产实测 ASR 心跳与 `server_time` 正常，心跳坏 token 大请求 401、有效 token 大请求 413，公开 8443/模型转发通过，drain 与临时 OCR 防火墙均已恢复。完整测试 412 passed、10 个既有失败，未触发真实 GPU 生成。TTS 完整统一适配器、OCR/PADDLEOCR 队列、完整 P0 验收与 P2A 权限修复仍未完成（TTS 适配器后续在 0.39.66 分支补齐，OCR/PADDLEOCR 网关 health 观测在 0.39.67 分支补齐，但完整 P0/P0b 与 P2A 仍未完成）；回滚与验收见 NOTICE。
>
> **GPU 卡池 P0b 第二阶段 Task 1（0.39.66，TTS 完整统一观测适配器，只读；本地提交分支 feat/gpu-pool-p0b-stage2，未 push、未部署生产）**：`_node_obs_tts_payload` 严格只读组合本地 `_sched` TTS targets、租约等待计数（仅 `_gw_post`/`api_tts_gw`/`/api/tts/load`/`_do_preload_tts` 真正等待时计入，快速路径不计；`_tts_generation`/batch 由本地 sched 覆盖不重复）、本地 qwen load/preload 加载 active（`extra_load_active`）、async `_tts_synth_jobs` queued 与 running-between-items（running item 由下层计数不双计）、gateway targets active/waiting 与 `loading_total`（`loading_extra=max(0, loading_total - gateway_active_total)` 入 queue_depth，不双计且不空闲假 0）；Qwen active 取本地与网关 `max` 去重，non-qwen gateway active 独立累加；`loaded_models` 合并本地 ready `qwen3-tts` 与 gateway hot；`lease_id/epoch` 只读 `_TTS_LEASE`、`gpu_usage={}`。本地 sched/网关快照不可达或结构/字段非法（bool/负/字符串/浮点/缺字段/非法 hot/loading）、lease 异常均整体跳过 TTS，不伪造 0；deadline 剩余 <=0 不请求网关；单域异常不影响 IMG/VID/ASR。只读不改 `_forward_target`/租约控制/TTL/`queue_sched`/模型与 TTS 准入/`agent.py`/Qwen 双准入，不调用任何控制函数。测试新增 `tests/test_tts_observation.py`（73 passed）；完整 pytest 485 passed、10 个既有失败（失败名单相对基线不增加）。**边界**：仅完成 TTS 观测；OCR/PADDLEOCR 队列/状态观测（Task 2）未完成，完整 P0/P0b、完整 P0 验收与 P2A 权限修复未完成；未 push、未部署 50/70/71，生产仍为 0.39.65。
>
> **GPU 卡池 P0b 第二阶段 Task 2（0.39.67，OCR/PADDLEOCR 只读 serving/waiting 观测；本地提交分支 feat/gpu-pool-p0b-stage2，未 push、未部署生产）**：`ocr_gateway.py` 新增短锁保护只读 `_waiting`（与现有 `_serving` 共用 `_lease_lock`），`/health` 在 controller 模式与 cluster/local 模式均返回非负 int `serving`/`waiting`（controller 白名单聚合仅新增这两个网关本地计数，不泄漏内部 request_id/token）；cluster 模式 `_serve_cluster` 在租约 acquire/unload 等待阶段计入 waiting，`_serving_enter` 切入既有 serving（保持原监控语义），finally 配对且不改变租约/ensure/forward 顺序；controller 模式 `_serve_controller` 在 ensure/touch(start) 等待计入 waiting，接单成功后进入 serving 覆盖 forward 与 heartbeat/end worker 生命周期，finally 配对且不改变顺序/错误映射，控制器不可达时 health 仍返回 int 字段与 `controller.ok=false`。BFF 新增默认地址 `OCR_GATEWAY_URL=http://127.0.0.1:5555` / `PADDLEOCR_GATEWAY_URL=http://127.0.0.1:5562`（env `IMAGEHUB_OCR_GATEWAY_URL`/`IMAGEHUB_PADDLEOCR_GATEWAY_URL` 可覆盖）与只读 `_gateway_health_snapshot(base_url, timeout)`（复用禁重定向 `_AGENT_OPENER` GET `<base>/health`，timeout<=0 不请求，上限 2s 且受心跳 deadline 剩余预算限制，不可达/非 200/坏 JSON/非对象返回 None）；`_node_obs_ocr_payload` 严格要求 ok is True、serving/waiting 非负 int（拒绝 bool/负/字符串/浮点/缺字段），active=serving、queue=waiting、loaded_models=`[]`（网关 health 无可靠模型名，不猜测）；`_node_obs_paddle_payload` 严格要求 ok is True、controller.ok is True、engines_state=="known"、engines 为对象、serving/waiting 非负 int、每 engine 值对象且 ready 严格 bool，loaded_models=sorted(ready engine 名)，engines 为空且 known 视为真实空列表；`_node_domain_observation` 在 TTS 后增加 OCR/PADDLEOCR，各自独立 try/except 与 deadline 检查（剩余<=0 跳过不请求），不互相影响也不影响 IMG/VID/ASR/TTS，只读不调用任何控制接口。未改 `_forward_target`/租约/队列/模型控制/TTS 适配器/`agent.py`/Qwen 双准入。测试新增 `tests/test_ocr_paddle_observation.py` 并扩展 `tests/test_ocr_gateway_controller.py`，同时按域适配 `tests/test_tts_observation.py`/`tests/test_asr_queue_observation.py`/`tests/test_cluster_heartbeat.py`（保留真实默认生产者含 TTS+ASR+OCR+PADDLEOCR 集成断言）；聚焦与完整 pytest 结果见 NOTICE。**边界**：OCR/PADDLEOCR 仅只读网关 health 观测视图，OCR loaded_models 固定未知、PADDLEOCR 依赖控制器 known；TTS 的 `loading_extra`/Qwen max 去重为保守口径、网关 clone/lora 空窗等已知边界仍保留；完整 P0/P0b 验收、P2A 权限修复仍未完成，不宣称完美全域；未 push、未部署 50/70/71，生产仍为 0.39.65。
>
> **GPU 卡池部署空闲闸门 Task 1（0.39.68，只读；本地提交分支 feat/gpu-pool-idle-gate，未 push、未部署生产）**：`_center_forward` 新增短锁保护在途转发计数（`_FORWARD_ACTIVE/_FORWARD_ACTIVE_LOCK` + `_forward_active_count()`），路径命中即 `_forward_active_inc()`，body 读取、鉴权与 401 均在计数范围内；`_forward_target`/转发/本地 fallback 全过程由同一租约配对；外层 `try/finally` 与 `_do` 线程通过 `_ForwardLease` 状态机幂等配对（`worker_start`/`worker_done`/`outer_done` 锁内状态转换；覆盖 503/本地 `call_next`/上游异常/成功；匿名 401 也计入、返回时归零；工作线程已启动则取消时计数保持到线程结束，工作线程已启动则取消时计数保持到线程结束；未启动则外层释放，迟到 worker 不再重新计入或向上游派发）；覆盖所有进入转发范围的请求（含匿名 401），请求体读取超时另案；拆分不改变原响应/状态码/鉴权顺序/body 读取/转发逻辑，`/api/cluster/deploy-gate/status` 不在 `_FORWARD_PREFIXES` 不计入。新增管理员只读 `GET /api/cluster/deploy-gate/status`（`_require_admin`、`Cache-Control: no-store`），`_cluster_ensure()` + `_cluster_observation_snapshot()`，锁外经 `_agent_host/_agent_port/_agent_plain_tokens/_agent_get_json`（5s）读取节点 BFF `/api/status`。判定 fail-closed：active_forwards/active 租约（released 不计）/等待队列为 0；启用非 local 服务器 drain 严格 true；节点缺 token/不可达/非 dict 阻塞；非 dict server 配置记 `server_cfg_invalid` 不预过滤；`server_time` 在节点查询完成后采集（与心跳新鲜度同一时刻）；BFF `busy`/`switching` 严格 false，`queue` waiting 与 targets active/waiting=0，`tts_queue` waiting/loading_total/targets active/waiting=0，`tts` active/pending=0，`pools`/`pools.tela` 必须存在且为 dict、tela 值全 0（缺失/非 dict/非法/非零阻塞，tela 空 dict 视为 0），`domains` 值仅 stopped/ready；所有已有心跳须新鲜（`server_time-updated<=30s`，未来超 5s 按异常）且 active_jobs/queue_depth=0；BFF IMG/VID/TTS/ASR 非 stopped 须有新鲜空闲心跳（stopped 且无心跳允许，已有心跳仍严格校验）；OCR/PADDLEOCR 在中心配置 enabled 或已有该域心跳时须有新鲜空闲心跳；缺失/未知/非法/不可达均 `idle=false` 并列入 reasons。响应不包含 Agent/Node token、hash 或异常文本；不写配置/租约/队列/模型、不调用控制函数；未改 `agent.py`/其他控制行为/TTS/OCR 观测逻辑。中心+CLI 85 passed；完整 pytest 641 passed、10 个既有失败（失败名单不增加）。已合并 main `691f65a` 并部署 50/70/71，生产版本 0.39.68。
>
> **P0a 当前部署状态（2026-12-15）**：0.39.63 已合并 `main`（代码提交 `080c55d`）并部署 50/70/71；生产实测 5 个 slots、18 个 shapes，70/71 的 IMG/VID 心跳正常，公开 8443/version 与模型转发通过，drain 和临时 OCR 防火墙均已恢复。完整测试为 358 passed、10 个既有失败，未触发真实 GPU 生成。回滚备份与部署窗口见 NOTICE；以下各 Task 的“未部署”文字保留其实施时历史状态。
>
> **GPU 卡池 P0a 只读观测（0.39.60，已push远端 feat/gpu-pool-p0-observability，未部署生产）**：`GET /api/cluster/status` 向后兼容增加 `slots`（每槽 `server_id/gpu/state/holder/lease_id/health`，另有 `reserved`）与 `shapes`（逐域逐模型保留原始 `gpus/workers/cards`，不求并集）；离线/未知槽位显示 `unknown`，`reserved` 独立显示且不显示空闲，已释放/过期租约槽位保守显示 `unknown` 而非确定 `free`。快照只读，不调用 acquire/release/grant、不写 settings，不进入路由/租约/队列/模型控制；仅覆盖 P0a 基础观测，不代表完整 P0/P0b，缺测域与心跳仍保持 unknown。前端只读看板见 0.39.63，节点心跳生产者见 0.39.62。
>
> **GPU 卡池 P0a 心跳鉴权入口（0.39.61，已push远端 feat/gpu-pool-p0-observability，未部署生产）**：新增 `POST /api/cluster/lease/heartbeat`，复用 `_node_lease_auth`（`X-Agent-Token` 或 `Authorization: Bearer`），`server_id` 只来自 token 且忽略 body 自报 sid；缺失/错误/禁用 token 一律 401，错误响应不泄漏 token/hash。旧管理员 `POST /api/cluster/heartbeat` 保留管理员鉴权与 body `server_id`（缺省 `local`，须为 `local` 或已注册启用服务器）语义。两入口共用 `_cluster_heartbeat_put`：`domain` 必填且为合法域（归一为大写）；`lease_id` 字符串（缺省 `""`）；`epoch/active_jobs/queue_depth` 非负整数（缺省 0，拒绝负数/布尔/其它类型）；`loaded_models` 字符串数组（缺省 `[]`）；`gpu_usage` 对象且值为非负有限数值（缺省 `{}`）；非法负载明确 4xx 且不写内存/DB。仅写观测内存 `_cluster_status` 与现有 `cluster_status` 表，DB 失败语义与旧端点一致（内存更新、记录 warning、返回 `{"ok": true}`）；重启后 DB 旧心跳不恢复为实时内存状态；不改变 acquire/release/renew，不从心跳推导 slot 控制状态，不进入路由/租约/TTL/队列/模型控制。节点端点先鉴权后解析请求体：合法 token 下非法 JSON/非对象/标量/无 body 统一 400，坏 token 仍 401；旧管理员端点仍由 FastAPI 预解析，非对象请求体保持 422、字段校验 400。**发布契约变更**：两入口均严格接受 JSON 非负整数计数，字符串/浮点/布尔不再接受（400），外部脚本需传 JSON 整数。节点生产者与生产可用性验证属后续任务；当前已push远端 feat/gpu-pool-p0-observability，未部署生产。
>
> **GPU 卡池 P0a 节点被动心跳生产者（0.39.62，含 fix round 2，已push远端 feat/gpu-pool-p0-observability，未部署生产）**：节点 BFF 仅在 `IMAGEHUB_ROLE=node` 启动独立被动守护线程，复用既有中心凭据与 HTTPS/CA 禁重定向客户端向 `POST /api/cluster/lease/heartbeat` 上报。5 秒为目标节拍而非硬实时保证：每轮有独立 deadline/剩余时间预算，同时约束采集（ComfyUI 只读存活探测）与逐域发送（单次发送 timeout 取剩余预算），超过截止跳过本轮剩余发送，完成后按固定节拍 sleep 剩余时间；中心超时等故障不会串行堆积成长轮或忙循环。**可靠域仅 IMG/VID**：取自现有 `queue_sched` 快照 active/waiting；直连 `loaded_models` 需健康缓存存活确认；ComfyUI `loaded_models` 需只读 `_comfy_running` 存活探测 + 加载确认，崩溃/加载未完成/free 残留/与直连冲突时不报旧模型或重复，edit 路径未确认时缺测；k6b/c/d 归入 VID；`gpu_usage` 暂上报 `{}`。**TTS 全部保持 unknown/缺测**：P0a 不做 TTS 数值心跳、不调用/读取 `_gateway_queue_snapshot`，避免漏算 async synth/design/clone、网关 `_gw_post` 租约等待、本地 load/preload、gateway `loading_total` 与本地/网关双路径重复造成假 0；完整 TTS 统一适配留 P0b（含异步、租约等待、loading、双路径去重）。ASR/OCR/PADDLEOCR 同样缺测/unknown。调度器未就绪/快照异常或字段非法跳过对应域，单域采集异常不影响其它域；可达且为空的有效快照才上报真实 0。401、超时、中心重启等仅限频日志（60s 窗口）并在下轮重试，不调用 acquire/release/renew/unload/ensure/start/free、不改本地 TTS/Qwen、不清队列、不停模型、不改路由。已知边界：ComfyUI 若在两次心跳之间崩溃并被外部 systemd 自动拉起，旧确认可能残留至控制路径清理（观测侧不做控制写，仅文档标注）。本任务只覆盖 P0a IMG/VID 心跳（并非完美全域），不代表全域队列或完整 P0/P0b；历史初版 TTS 数值上报口径已废弃，唯一口径以 fix round 2 为准。

> **GPU 卡池 P0a 只读看板（0.39.63，已push远端 feat/gpu-pool-p0-observability，未部署生产）**：现有「服务器」页卡片与「仪表盘」集群状态区扩展只读卡池展示，不新增页面或写按钮：展示 `slots` 的 `free/held/reserved/unknown` 槽位状态、health/holder/lease（`reserved` 与防御性保留租约同时存在时仍显示 holder/lease 并标注“保留租约(非空闲)”，不显示为空闲）；逐模型展示原始 `gpus/workers/cards`，不合并卡集；域心跳绑定同一 `(server_id, domain)`：缺心跳/字段不完整显示 `unknown` 且不伪造 0，心跳超过 30 秒（5 秒目标节拍的容错阈值）显示 `stale`，仅新鲜心跳才展示真实 active/queue（可为 0）；空快照、在线但无槽位显示 `unknown`，不伪造 `free`；所有服务端字符串经现有 `esc` 转义。刷新仅 GET `/api/servers` 与 `/api/cluster/status`，渲染不调用 acquire/release/unload/drain、不修改路由。P0a 实际覆盖仅为只读观测 + IMG/VID 可靠心跳（TTS/ASR/OCR/PADDLEOCR 仍缺测 unknown），行为基线断言确认 `_forward_target`、acquire/release/renew 调用序列、域内 `queue_sched` 顺序与模型加载/unload 调用与改造前一致且观测刷新不改变调用；不代表完整 P0/P0b，未部署生产。
>
> **GPU 卡池 P0a 最终审查 fix wave（0.39.63 最终修复，版本不变）**：本机 `shapes` 补齐 `OCR`/`PADDLEOCR` 只读域（`enabled`/`managed`/`models={}`，不推导 GPU）；只读 GPU 清洗跳过负整数；`poolHeartbeatHtml` 对 `loaded` 非数组判字段不完整 `unknown`；删除未使用 `poolBoardHtml`；`loadServers` 先渲染 `/api/servers` 再异步加载 `/api/cluster/status`（4 秒 AbortController 超时、防重叠、失败/非 JSON/慢请求降级不影响原列表），仪表盘仍用只读 `poolSummaryHtml`。已知限制（只文档说明）：released 租约长期 unknown 与租约历史线性增长留 P0b 清理；浏览器/服务器时钟偏差影响 stale 阈值（本轮不加 `server_time`）；心跳请求体流式上限留 P0b（不做 Content-Length 假防护）；无 IMG/VID 形状节点可能上报 0，消费者需结合 `shapes`，P0b 再在生产者过滤。
>
> **GPU 卡池 P0b Task 1（0.39.64，已提交并 push 功能分支 feat/gpu-pool-p0b-observability，未部署生产）**：ASR 网关新增只读 `GET /api/queue`（复用现有 `_check_key`/`X-Api-Key: ASR_GATEWAY_KEY`，返回 `_sched.snapshot()` + `loading={}`/`loading_total=0`；`_sched` 缺失或异常返回 503，不改调度器）；BFF 新增只读 `_asr_queue_snapshot(timeout)`，使用 `ASR_GATEWAY_URL`/`ASR_GATEWAY_KEY` 与现有禁重定向 opener，timeout 上限 2s 且受心跳 deadline 剩余预算约束（剩余 ≤0 不请求）；心跳新增 `domain="ASR"`：`active_jobs`=ASR targets active 总和、`queue_depth`=waiting 总和+`loading_total`、`loaded_models` 由 `hot` 解析 `asr:<model>`（None/缺失为空列表）、`lease_id=""`/`epoch=0`/`gpu_usage={}`。严格校验 dict/非负 int（拒绝 bool/负/字符串/浮点/缺字段）；网关不可达、非 200、非法 JSON、结构或字段非法一律跳过 ASR 并限频日志，不伪造 0；仅合法且为空的 targets 才上报真实 0；单域异常不影响其它域，观测全程只读不调用 ASR load/unload/路由/租约控制。**边界**：TTS 完整统一适配、OCR/PADDLEOCR 队列、`server_time`、心跳请求体上限、形状过滤均未在本任务完成；不代表完整 P0b 或可部署状态。
>
> **GPU 卡池 P0b Task 2（0.39.65，P0a 加固：心跳请求体流式上限、`server_time`、按本机 shapes 过滤；已提交并 push 功能分支 feat/gpu-pool-p0b-observability，未部署生产）**：`POST /api/cluster/lease/heartbeat` 先 `_node_lease_auth`，再用 `request.stream()` 按实际分块字节累计，硬上限 65536（不依赖/不信任 `Content-Length`），超限立即 413；坏/缺失/禁用 token 任意请求体形态仍先 401；合法 token 下用 `json.loads(bytes)` 解析（不调用 `request.json()`），坏 JSON/Unicode/非对象/标量/无 body 明确 400 且不回显请求体、不写状态。`GET /api/cluster/status` 仅新增 `server_time`（服务端 `time.time()`，只读展示，不参与控制/租约/TTL/路由），旧字段结构不变；前端 `CLUSTER_POOL` 记录 `server_time` 与本地接收时刻偏差 `_POOL_SERVER_OFFSET`，`poolFreshState` 用校正后的服务端时间判断 stale，缺 `server_time`/非有限非法值时回退 `Date.now()/1000`（兼容旧响应）。`_node_domain_observation()` 用 `_cluster_local_server_cfg()` + `_cluster_domain_shapes()` 只读本机 shapes，仅上报存在且 `enabled` 的 IMG/VID（缺失/禁用跳过、不伪造 0；形状读取异常跳过 IMG/VID 并限频日志，不改配置/不控制）；启用域且快照可达为空仍报真实 0；ASR 观测保持 Task 1 口径。不改 `_forward_target`、租约授予/释放/TTL、`queue_sched`、模型/Comfy 控制、TTS/OCR/PADDLEOCR、`agent.py` 或 Qwen 双准入。**仍未完成 P0b**：TTS 完整统一适配（异步 synth/design/clone、租约等待、loading、双路径去重）、OCR/PADDLEOCR 队列观测、业务位置/owner 矩阵与 P0b 阶段验收；未部署 50/70/71。

> **GPU 卡池 P0b Task 3（0.39.65，全业务位置与 owner 权限只读矩阵 + P0b 阶段验收记录；仅文档，Task 1/2 代码已 push、Task 3 文档本地提交未 push、未部署生产）**：新增 `docs/GPU卡池业务位置与权限矩阵-2026-12-15.md`（已先登记 `docs/INDEX.md`），只读盘点 IMG/VID/TTS/ASR/OCR/PADDLEOCR 的入口/中心转发 vs 直连、任务/队列/历史/文件/音色存储、读取/下载/删除/轮询接口、owner/管理员过滤、多机亲和风险与 P0b 待实现项。关键事实：IMG `jobs` 无 owner/server_id 且历史/任务/图片处理函数自身未做 Key/owner/管理员校验（经中心转发的这些 IMG 路径不在只读白名单内，仍由中心 `_forward_auth_ok` 要求登录或有效 Key，节点有 `_node_gate` X-Node-Token；无 owner/管理员过滤，经中心认证或节点 token 请求可操作当前节点全部 IMG 历史与文件）；VID/ASR 有 owner 语义（ASR batch-delete body `apikey` 鉴权与非管理员 owner 过滤身份不一致）；TTS `tts_audio`、两套音色库与网关 `tts_jobs.db` 无 owner，`_tts_caller()` 未读取 `forwarded_user`，异步 `_tts_synth_jobs` 仅内存 owner；OCR/PADDLEOCR 直连 71:5555/5562 不纳入中心业务路由，Aster 侧无 owner/任务结果库；无通用 `object_id/file→server_id`。完成清单：IMG/VID 可靠心跳、ASR 只读队列与心跳、`server_time`、64 KiB 请求体上限、按本机 shapes 过滤、只读矩阵；未完成：完整 TTS 统一适配器、OCR/PADDLEOCR 队列与心跳、P2A 权限修复、完整 P0 验收。P0b 阶段验收行为基线仍成立（引用 Task 1/2 报告：Task 1 聚焦 116 passed/78 subtests、完整 pytest 402 passed/10 既有失败；Task 2 聚焦 158 passed/93 subtests、完整 pytest 412 passed/10 既有失败，失败名单与基线一致、不增加）；本轮未改权限、存储、业务代码或版本（仍 0.39.65），不代表完整 P0/P0b；未部署 50/70/71。

---

## 目录结构

```
imagehub/
├── app.py                  # BFF 主程序（工作流、调度、API、SSO、历史、TTS 仲裁）
├── index.html              # 前端单页
├── run.py                  # 启动包装（数据库注册 + uvicorn）
├── tlsutil.py              # uvicorn TLS 参数
├── tts_service/            # TTS 服务（FastAPI + Qwen3-TTS 三变体）
├── requirements.txt
├── .env.example            # 环境变量模板
├── imagehub.service        # systemd 单元（:5569）
├── deploy-guard.sh         # 安全重启
├── gpu-power-cap.sh/.service
└── gpu-power-logger.sh/.service
```

---

## 常见问题

| 问题 | 原因 / 处理 |
|------|------------|
| `/prompt` 返回 400 `required_input_missing: weight_dtype` | `UNETLoaderMultiGPU` 必须传 `weight_dtype: "default"` |
| 加载模型 `CUDA illegal memory access` | 3090（sm_86）不支持 convrot 量化；换 GGUF/bf16 权重 |
| 对比到一半停止 | 曾经是重启服务打断任务；现已支持逐模型落盘 + 中断标记，重启请用 `deploy-guard.sh` |
| 显存不足 | 模型互斥，确保切换前 `/free`；或降低 `max-model-len` / 使用量化权重 |
| 机器满载时重启 | 检查电源功率与 12V 分路；先 `nvidia-smi -pl 250` 降压，并查看 `/var/log/gpu-power.log` |
| 页面显示"准备中" | 对应模型权重未下载完成，接口会返回 503 |
| 浏览器提示证书不受信任 | 50 入口：导入 `tproxy-ca.crt`；70 直连：首次点「继续访问」或导入 `/etc/imagehub/tls/imagehub.crt` |
| TTS 显示"等待图像任务完成" | 图像与 TTS 不共存，等当前图像任务结束会自动切换 |
| 图像任务后 TTS 变慢 | 图像请求会释放三个 TTS 模型，回到 TTS 需要重新加载（30~120s） |
| 浏览器看到旧页面 | 服务已加 `no-store`，强制刷新 Ctrl+Shift+R |

---

## License

MIT
