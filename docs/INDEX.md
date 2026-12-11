# ImageHub 文档索引

最后更新：2026-12-11  
用途：快速定位文档，避免遗忘。**新增文档必须先修改本索引，再写文档内容。**

## 平台与部署

| 文档 | 内容 |
|---|---|
| [ImageHub调用说明](ImageHub调用说明.md) | 最完整的对外 API 参考：文生图、编辑、对比、TTS、鉴权、错误码 |
| [ImageHub文生图平台](ImageHub文生图平台.md) | 平台概览、模型对比、双后端决策与踩坑 |
| [ImageHub全功能压测记录](ImageHub全功能压测记录.md) | 16 项功能组合压测与历史问题修复 |
| [70服务器GPU归属调整](70服务器GPU归属调整.md) | vLLM 与图像服务的 GPU 重新分配 |
| [ImageHub设计版需求分析](ImageHub设计版需求分析.md) | 设计版需求、ControlNet 路径选型 |
| [ImageHub设计版成果报告](ImageHub设计版成果报告.md) | 设计版实测数据与已知限制 |
| [小说改编动态漫_平台与合规分析](小说改编动态漫_平台与合规分析.md) | 动态漫可行性研究（非软件变更） |

## 调度与资源

| 文档 | 内容 |
|---|---|
| [TTS调度逻辑说明](TTS调度逻辑说明.md) | TTS 号牌调度、每卡 worker、切换与门控 |
| [ASR-TTS-IMG统一协调规则](ASR-TTS-IMG统一协调规则-2026-12-09.md) | IMG/TTS/ASR 四类资源统一协调、租约与优先级 |
| [多域调度规则](多域调度规则-2026-12-10.md) | **四域统一规定**：hot 对账、同模型插队、拿票≠运行、等待上限、切换顺序 |
| [2026-12-10 视频调度与 Kandinsky 修复](2026-12-10-视频调度与Kandinsky修复.md) | Tela 双实例 SlotPool、k6 修复、端口地图、待办 |
| [跨机调度方案](跨机调度方案-2026-12-11.md) | **多机扩展设计（server-first）**：服务器→域→GPU 调度表、中心调度 + 每机 Agent、租约/epoch、放置打分、分阶段实施 |

## 视频（H3 / Raylight / Kandinsky）

| 文档 | 内容 |
|---|---|
| [Tela-MiniMaxH3调研](Tela-MiniMaxH3调研-2026-12-09.md) | Tela 引擎调研、3090 实测 |
| [Tela-H3-Image接入](Tela-H3-Image接入-2026-12-09.md) | Tela 文生图接入与性能 |
| [Tela-H3视频接入](Tela-H3视频接入-2026-12-09.md) | Tela 视频、Raylight、GPU 调度表、对比界面、Kandinsky 接入与修复 |
| [H3视频提示词指南](H3视频提示词指南-2026-12-09.md) | H3 多模态提示词结构、台词、镜头时间戳 |
| [H3多卡方案调研](H3多卡方案调研-2026-12-09.md) | 双 3090 多卡方案对比（Tela/Raylight/MultiStream 等） |
| [双3090视频模型调研](双3090视频模型调研-2026-12-10.md) | 2026-12 其他可选视频模型与接入成本 |
| [Raylight台词不清调研](Raylight台词不清调研-2026-12-10.md) | Raylight 音频问题原因、`<S>`/步数/VAE 排查 |

## TTS

| 文档 | 内容 |
|---|---|
| [TTS多模型API调用说明](TTS多模型API调用说明.md) | TTS 网关接口与多模型调用 |
| [ImageHub-TTS量化实测](ImageHub-TTS量化实测-2026-12-01.md) | qwentts.cpp Q4/Q8 显存、并发、RTF |
| [TTS拼音能力实测](TTS拼音能力实测-2026-12-08.md) | 各模型拼音输入支持 |
| [GPT-SoVITS-V5接入与字典测试](GPT-SoVITS-V5接入与字典测试-2026-12-08.md) | GPT-SoVITS 接入与字典 |
| [VoxCPM2接入与实测](VoxCPM2接入与实测-2026-12-08.md) | VoxCPM2 接入与实测 |
| [VoxCPM2-LoRA试接说明](VoxCPM2-LoRA试接说明-2026-12-09.md) | VoxCPM2 LoRA 试接与联调结果 |
| [Qwen3-TTS-LoRA接入与实测](Qwen3-TTS-LoRA接入与实测-2026-12-09.md) | Qwen3-TTS LoRA 接入 |
| [TTS模型LoRA支持调研](TTS模型LoRA支持调研-2026-12-09.md) | 哪些 TTS 模型支持 LoRA |

## ASR

| 文档 | 内容 |
|---|---|
| [ASR接入与实测](ASR接入与实测-2026-12-09.md) | ASR 网关接入、worker、实测 |
| [ASR模型调研](ASR模型调研-2026-12-09.md) | ASR 模型选型与显存 |

## 数据、存储与接口

| 文档 | 内容 |
|---|---|
| [API入库与临时文件](API入库与临时文件-2026-12-10.md) | API 入库开关、临时文件清理、ASR 保留策略、库批量操作 |

## 根目录

| 文件 | 内容 |
|---|---|
| `README.md` | 部署步骤、权重下载、API、调度、常见问题 |
| `NOTICE` | 版本变更记录（最新在上） |
| `CLAUDE.md` | 项目结构与修改注意事项 |

## 快速定位

```text
要调 API            → ImageHub调用说明.md
要改调度/端口       → TTS调度逻辑说明.md + ASR-TTS-IMG统一协调规则 + 2026-12-10 记录
要改视频/加引擎     → Tela-H3视频接入.md + H3多卡方案调研 + 双3090视频模型调研
要查音频不清        → Raylight台词不清调研.md
要查入库/清理       → API入库与临时文件.md
```
