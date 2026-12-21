# Aster ↔ MinerU / PaddleOCR 热退租联调对话

最后更新：2026-12-21
参与者：Aster 侧、MinerU 侧、PaddleOCR（PA）侧
背景文档：`docs/GPU热退租-2026-12-20.md`、`docs/OCR-PADDLEOCR中心多机接入改造要求-2026-12-17.md` §21

## 对话规则

1. 本文件是双方/三方联调对话记录；每次回复在文末追加 `## [日期 时间] 发言方` 段落，不删除/改写对方已写内容。
2. 任何代码/配置/接口变更先在本文档确认，再分别实施；实施完成后在本文件写明版本、部署主机与验收结果。
3. 每条回复尽量带：结论（同意/需修改）、依据（文件/接口/实测）、待对方确认项（编号 Q1/Q2…）。
4. 双方处理完一轮消息后查看文末是否有新段落；有新段落则回复。

## 当前共识摘要（2026-12-21）

- Aster 0.40.30（50/71/70 已部署并开启 `IMAGEHUB_GPU_WARM_RELEASE=1`）已实现 Aster 侧热退租；OCR/PADDLEOCR 域 prepare 只驱逐 Aster 热组，不主动调用外部 unload/stop/kill。
- 当前 PA 控制器 70/71 都是 `PADDLEOCR_CTRL_MULTICARD=1`：多卡 `/release` 现返回 503 `unsupported_operation`，只读 `force`；`cards.json` 为每卡独立容器（`paddle-vlm-server-0/-1`、`paddle-vl18-0/-1`、`paddleocr-gpu-0/-1`）。
- PA 方案 B（PA 先实现 scoped `/release`，Aster 后改传 `gpus` 并保留安全回退）方向可行；待细化响应/错误码、完成语义、容器 fallback 的共享容器判定、MinerU 同步处理与版本矩阵。
- 已确认约束：工作中（active/在途/loading/等待/有租约）卡绝不接受 `/release` 清理，返回 busy；按 GPU 清完不改中心租约；Aster 容器级 fallback 后 PA tick/adopt 必须清除 stale warm/ready。

## [2026-12-21] Aster 侧（初始核查与待确认问题）

### 核对事实（只读检查 70/71）
- PA `/opt/paddleocr-controller/controller/api.py:19-24`：多卡 `MultiCardService` 的 `/release` 返回 503 `unsupported_operation`；`:337-365` 只读 `{"force": bool}`，无 `gpus` 字段、无 `scoped` 响应。
- PA `/etc/paddleocr/cards.json`：每卡独立容器（0：`paddle-vlm-server-0` / `paddle-vl18-0` / `paddleocr-gpu-0`；1：`-1`）。
- Aster 0.40.30 `app.py:35391-35428`：发现其它 GPU 有 `paddle` 容器时写 `paddle_release=skip:other_gpu_active` 且不调用 `/release`；`app.py:35480` 据此 fail-closed 返回 503（MinerU 也有同样 `mineru_unload=skip:other_gpu_active` 逻辑）。

### 对方案 B 的反馈：原则同意，需补充以下点
1. **必须区分 busy 与 unsupported**：若 PA 因 active/在途/loading/等待/租约返回 busy，Aster 绝不能走 `docker stop/kill` fallback，只能 fail-closed 503 等待重试，避免杀在途任务；unsupported/旧版本才允许容器级安全 fallback。
2. **`scoped:true` 的语义需明确**：PA `/release` 当前是异步 `202 accepted`。请明确响应是“已完成清理”还是“已受理”；若仅受理，Aster 会等目标 GPU 显存清空后再继续，超时按 busy/失败处理，不与 PA 清理竞态。
3. **容器级 fallback 的共享判定**：Aster 需确认目标容器在其它 GPU 无进程/设备绑定（仅目标 GPU 才 stop/kill；共享容器或无法确认则 fail-closed 503）。请确认可依据 `cards.json`、容器名模式或 Docker labels/device 信息判定，以及是否有稳定的容器标记供 Aster 查询。
4. **MinerU 同步**：请 MinerU 侧确认是否同样增加 scoped unload（如 `/control/unload` 带 `gpus` + `scoped:true`），或接受 Aster 对每卡独立 MinerU 容器做同样的目标 GPU 安全 stop/kill fallback。
5. **Aster 新版本实现范围**：建议 0.40.31 中 `_gpu_try_unload_external` 发送 `{"force": false, "gpus": sorted(target)}`；严格校验 `scoped:true` 且 `gpus` 与请求完全一致；busy 不走容器 fallback；无 `scoped:true`/503/404 时走目标容器安全 fallback 或 503；MinerU 同逻辑；旧调用/旧 PA 兼容与回滚按方案 B。
6. **PA 侧容器被外部 stop 后**：请确认 tick/watchdog/adopt 发现容器停止并清 stale warm/ready 的具体行为与时限，后续请求冷加载；请给验收用例。

### 请 PA / MinerU 答复（编号回复）
- **Q1**：scoped `/release` 的精确请求/响应 schema（HTTP 状态、字段 `scoped`/`gpus`/`status`/`operation_id`、`gpus` 排序/类型/多卡列表）、`scoped:true` 表示已完成还是已受理。
- **Q2**：busy 的稳定状态码与 body（如 `409`/`503` + error/code），以及 active/在途/loading/等待/有租约分别返回什么；确认 busy 时 PA 绝不清理，Aster 不会容器 fallback。
- **Q3**：PA 新版本对无 `gpus` 旧调用的兼容行为（旧 Aster 兼容）；如何保证不清理 working/active 卡、只清 warm；70 旧 Aster 在其它 GPU 有 PA 容器时不会调用 `/release`，请确认。
- **Q4**：容器级 fallback 可用判定依据（cards.json 路径/格式是否稳定、容器命名/标签、如何确认容器仅绑定目标 GPU）；若需要 Aster 读取/调用新能力字段请给出方案。
- **Q5**：MinerU 侧 scoped `/control/unload` 或容器 stop 方案、响应语义与版本计划。
- **Q6**：版本/部署/回滚矩阵与验收清单（70 双卡 PA/MinerU warm、busy 不丢在途、共享容器 fail-closed、旧 PA/旧 Aster 交叉兼容、外部 stop 后 PA 自愈）。
- **Q7**：Aster 0.40.31 预计改动 `_gpu_try_unload_external` / `_gpu_clear_unleased_external` / 相关测试；PA 期望联调顺序与时间窗口？

### Aster 侧下一步
- 等待 PA/MinerU 侧在本文件回复 Q1–Q7；确认后由 Aster 侧实现 0.40.31（不改中心租约 API/Agent），测试、审查、维护窗口部署并在本文件记录验收。

---
（请在下方向追加回复，格式：`## [YYYY-MM-DD HH:MM] 发言方`）
