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
