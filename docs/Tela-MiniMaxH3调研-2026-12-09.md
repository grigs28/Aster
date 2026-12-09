# Tela / MiniMax-H3 调研

日期：2026-12-09  
范围：`sfumato-ai/tela`（MiniMax-H3 的 C++/CUDA 推理引擎）与 MiniMax-H3 模型族。

## 一、结论

- **Tela** 是 MiniMax-H3 模型族的原生 C++20/CUDA 推理引擎，不是新模型；
- 支持 H3 视频+音频、H3-Image 静态图、pi-H3、FastH3 Omni、Viggle Remake；
- 单 GPU，RTX 30/40/50 可用（3090 `sm_86` 在支持列表里）；
- 提供 OpenAI 兼容 HTTP 服务：`/v1/images/generations`、`/v1/videos`、`/v1/images/edits`、`/v1/models`、`/free`；
- 适合替代 ComfyUI/sd.cpp 跑 H3-Image，或新增视频生成；
- **不适合当 TTS**：H3 的音频是随视频一起生成的，没有纯音频/TTS 接口；
- 许可要单独确认：
  - Tela：BUSL-1.1，年收入/融资 < $1M 免费，托管推理 API 需商业授权；
  - MiniMax-H3 开放权重：目前仅限 EU / UK / 韩国 / 美国，其他地区需申请授权。

## 二、Tela 是什么

- 仓库：https://github.com/sfumato-ai/tela
- 纯 C++20 + CUDA，无 Python、无节点图；
- 单二进制提供：`tela render`、`tela serve`、`tela refmod`、`tela doctor`、`tela quantize`；
- 自带 4-bit 权重：
  - `MiniMax-H3-INT4`：DiT 约 11.8GB；
  - `MiniMax-H3-NVFP4`：Blackwell 专用，约 12.8GB；
  - Qwen3-VL 32B 文本编码器 4-bit：约 14.7GB；
- 支持多模态：
  - Ref2VA：参考图/视频 + 文本 → 视频 + 32kHz 立体声；
  - FL2VA：首帧/尾帧 → 视频 + 音频；
  - H3-Image：最高 16.82MP 静态图；
  - FastH3 Omni / pi-H3：少步数蒸馏；
  - Viggle Remake：视频换人/编辑。

## 三、性能与显存

官方数据（RTX 4090 / 3090）：

- 比 ComfyUI 0.45：
  - 冷启动快 2.7~4.0 倍；
  - INT8 稠密推理快 1.38~1.60 倍；
  - W4A8 快 1.33~1.51 倍，显存省 34%~43%；
- 3090：
  - 22 帧 T2V + 音频约 **9.95s**（4-bit 文本编码器）；
  - 20s 视频 5 窗口约 15.5GB 显存；
- 低显存：
  - 通过 Roofline 流式 + NVMe O_DIRECT，可把 54B 栈压到 **2.8GB 显存 + 3.6GB 内存**；
  - 代价是速度下降；
- 单 GPU：`--device <idx>`，没有多卡张量并行。

### 3090 官方实测

Tela README 里的 3090 数据（24GB，官方实测）：

| 项目 | 设置 | 3090 结果 | 4090 对比 |
|---|---|---:|---:|
| 4-bit 文本编码器 prompt encode | Qwen3-VL 32B INT4 | **0.54~0.58s** | 0.49~0.53s |
| 22 帧 T2V + 音频 | text=w4a8，未缓存 | **9.95s** | 4.19s |
| 8s Ref2VA，736×1312 | 24GB 上限，Spark | **208.1s** | 75.9s |
| 同上，12GB 上限 | 20/50 常驻 + ring | 211.2s | 77.6s |
| 同上，6GB 上限 | 3/50 + ring | 211.9s | 76.8s |
| Ref2VA 3s / 73 帧 | INT8，6-step Pika，Spark | **110.7s（默认）** | — |
| 同上 + DnA | 参考缓存 | **100.1s** | 154.8s |
| pi-H3 4-step DWD | 参考 PyTorch 56.9s | **33.1s** | — |
| pi-H3 2-step / 8-step | — | **22.1s / 58.3s** | — |
| Viggle Remake 90 帧 | 0.57MP，guide 0.28MP | **64.5~66.7s** | — |
| Viggle 480p guide | 0.57MP 输出 | 55.9~58.2s | — |

注意：

- 以上都是**视频/带音频**项目；
- 官方没有公布 **H3-Image 静图在 3090** 的实测；
- 4090 的静图是 **1.17s**（未说明分辨率），按 3090/4090 的 T2V 比例（9.95/4.19≈2.4×）粗估约 **2.5~3s**，但这是推算，不是官方数据；
- 3090 的 8s Ref2VA 约 208s，说明 24GB 单卡跑长视频明显慢于 4090，优势主要在显存占用和稳定性。

## 四、API 与集成

`tela serve`：

```bash
tela serve \
  --checkpoint minimax-h3-ref2va-int4.safetensors \
  --quant dit=w4a8 --quant vae-video-dec=int8 \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --listen 127.0.0.1:8765
```

图片：

```bash
curl -X POST http://127.0.0.1:8765/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"...","size":"736x1024","seed":42,"response_format":"b64_json"}'
```

视频+音频：

```bash
JOB_ID=$(curl -s -X POST http://127.0.0.1:8765/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"...","size":"736x1024","frames":73,"audio":"generate","seed":42}' \
  | jq -r .id)
curl -s "http://127.0.0.1:8765/v1/videos/$JOB_ID/content" -o out.mp4
```

其他：

- `POST /free`：回收显存，恢复约 473ms；
- 官方 ComfyUI 节点：仓库 `comfyui/`；
- 社区 WebUI：`panxxpan/Tela-H3-Studio`；
- 社区 ComfyUI 封装：`ComfyUI-Tela`。

## 五、对 ImageHub 的意义

当前 ImageHub 的 `h3`：

```text
/opt/sd.cpp/build/bin/sd-server :5568
  --diffusion-model h3_ud_q6k_xl.gguf
  --llm qwen3vl_32b_minimax_h3-Q4_K_M.gguf
  --backend diffusion=CUDA0,llm=CUDA1,vae=CUDA1
```

Tela 可以作为一个新的后端：

- 新增服务 `h3-tela`：`tela serve --listen 127.0.0.1:<port> --device 0`；
- BFF 用 `/v1/images/generations` 接入，返回 b64/URL；
- 可支持到 16.82MP（当前平台单边上限 2048）；
- 可新增 `/v1/videos` 能力（当前平台没有视频）；
- 需要下载：
  - `dit/minimax-h3-image-int4.safetensors`（11.79GB）；
  - `text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors`（14.73GB）；
  - VAE 可复用 `/opt/models/MiniMax/MiniMax-H3-Image/vae`（需确认 Tela 目录约定）。

主要问题：

1. **单卡**：Tela 不支持多卡；当前 sd.cpp 用 2×3090。单卡 24GB 需要流式，可能比现在的双卡慢；
2. **模型格式**：Tela 用 safetensors INT4，不直接用现有 GGUF；
3. **集成成本**：BFF 需要新增 `api: tela` 的适配（类似 sdcpp 分支），包括异步视频轮询；
4. **稳定性**：Tela 目前 beta，官方明确“上 v1.0 前不要当稳定版”。

## 六、TTS 可行性

结论：**Tela/H3 不能替代 TTS 网关**。

原因：

- H3 的音频与视频在同一个生成循环里产生，没有 `/v1/audio/speech` 这种纯音频接口；
- 官方只提供 `/v1/videos`，输出 MP4（视频 + 32kHz 立体声 AAC）；
- 要“只保留声音”，只能渲染视频后再 ffmpeg 提取音轨：

```bash
ffmpeg -i out.mp4 -vn -c:a copy out.m4a
```

- 代价：一条几秒语音也要跑完整视频 DiT，显存和耗时都远高于 TTS；
- 优点是：
  - 支持最多 16 条参考音频（`--ref voice1.wav`）做多说话人；
  - 语音与口型/画面同步；
  - 可做 20~25s 连续语音；
- 适合场景：数字人、口播视频、有声画面；
- 不适合场景：有声书批量配音、API TTS、低延迟语音。

社区所谓“MiniMaxH3-TTS 整合包”，本质也是“生成带音频的视频，再抽音轨”，不是独立 TTS 模型。

## 七、许可与合规（重点）

### Tela

- BUSL-1.1；
- 个人、学术、评估、年收入/融资 < $1M 的商业使用免费；
- 年收入/融资 ≥ $1M、对外提供托管推理 API、需要定制 CUDA/Blackwell kernel，需要商业授权。

### MiniMax-H3 开放权重

- MiniMax H3 Community License；
- 当前开放权重仅限 **EU、UK、韩国、美国**；
- 其他地区组织可申请正式授权；
- 中国区使用开放权重需要先确认授权，不能直接按 Apache/MIT 处理。

### 模型权重

- `MiniMaxAI/MiniMax-H3`：Community License；
- `Comfy-Org/MiniMax-H3-Image`：同为自定义许可；
- 现有生产使用的 Unsloth GGUF 属于衍生物，仍需遵守上游许可。

## 八、建议

| 目标 | 建议 |
|---|---|
| 提升 H3 图片速度/分辨率 | 可做小规模 PoC：单卡 3090 + INT4，对比 sd.cpp 双卡 |
| 增加视频生成 | Tela 是现成路径，但先确认 H3 许可和 Tela 商业条款 |
| 用 H3 做 TTS | 不建议；继续用 TTS 网关的专用模型 |
| 降低显存 | Tela 流式很强，但速度会下降；3090 24GB 可跑 |

PoC 最小步骤：

1. 在一张空闲 3090 上安装 Tela；
2. 下载 image INT4 DiT + 4-bit 文本编码器；
3. 跑 `tela doctor` 确认 residency；
4. 用同一 prompt/seed 对比 sd.cpp 的出图时间和显存；
5. 再决定是否接入 BFF。

## 九、参考

- https://github.com/sfumato-ai/tela
- https://huggingface.co/sfumato-ai/MiniMax-H3-INT4
- https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4
- https://github.com/MiniMax-AI/MiniMax-H3
- https://huggingface.co/MiniMaxAI/MiniMax-H3
- https://huggingface.co/Comfy-Org/MiniMax-H3-Image
- https://github.com/panxxpan/Tela-H3-Studio
