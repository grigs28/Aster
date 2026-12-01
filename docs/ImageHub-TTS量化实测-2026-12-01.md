# ImageHub TTS 量化实测（qwentts.cpp · Q4/Q8）— 2026-12-01

> 测试目的：验证 Qwen3-TTS 的 GGUF 量化版能否替代当前 PyTorch TTS worker，
> 解决“每 GPU 2 个 worker 就 OOM”的问题。本次只做独立测试，未修改 ImageHub 程序。

## 1. 结论摘要

- 原版 PyTorch TTS 每个 worker 加载 Custom/Design/Clone 三套 1.7B 模型，约 **12GB**；
  1/2/3 个 worker 实测：1 个/GPU 成功，2/3 个直接 OOM（详见第 6 节）。
- 改用 **qwentts.cpp + Q4_K_M / Q8_0 GGUF** 后，单个 `tts-server` 进程：
  - Q4：加载约 **3.4GB**，`--max-batch 4` 四路并发峰值约 **5.5GB**
  - Q8：加载约 **6.0–6.7GB**，`--max-batch 4` 四路并发峰值约 **6.5–6.9GB**
- **每 GPU 2 个并发完全可行；Q4/Q8 做到 4 并发仍有充足余量。**
- 三种模式均验证通过：CustomVoice、Base、VoiceDesign。
- 本次使用 `tts-server --no-fa`；构建关闭 FlashAttention，原生 `qwen-tts` CLI 在 FA 开启的运行时下会崩溃，服务方式正常。

## 2. 测试环境

| 项目 | 值 |
|---|---|
| 主机 | 192.168.0.70（ai01），4 × RTX 3090 24GB |
| 测试 GPU | 仅 GPU0；GPU2/3 的 vLLM 未动 |
| CUDA | 13.0.88（`/usr/local/cuda`） |
| 编译器 | 系统 GCC 12.3.1（未使用 conda 工具链） |
| CMake | 3.27.9 |
| qwentts.cpp | commit `2edb35f`（2026-11-17） |
| 测试目录 | `/opt/vLLM/qwentts-test` |
| 测试日期 | 2026-12-01 |

## 3. 模型与量化

来源：HuggingFace `Serveurperso/Qwen3-TTS-GGUF`（上游 Qwen3-TTS 12Hz 1.7B，Apache-2.0）。

| 文件 | 大小 |
|---|---:|
| `qwen-talker-1.7b-customvoice-Q4_K_M.gguf` | 1,213,502,848 B |
| `qwen-talker-1.7b-base-Q4_K_M.gguf` | 1,219,245,248 B |
| `qwen-talker-1.7b-voicedesign-Q4_K_M.gguf` | 1,182,630,816 B |
| `qwen-tokenizer-12hz-Q4_K_M.gguf` | 254,974,752 B |
| `qwen-talker-1.7b-customvoice-Q8_0.gguf` | 2,042,834,304 B |
| `qwen-talker-1.7b-base-Q8_0.gguf` | 2,079,448,256 B |
| `qwen-talker-1.7b-voicedesign-Q8_0.gguf` | 2,042,833,824 B |
| `qwen-tokenizer-12hz-Q8_0.gguf` | 291,150,624 B |

> 注意：CustomVoice Q4 文件实测大小比 HF API 标注多约 31MB，但能正常加载和生成；
> Base/Design 及 Q8 文件大小与 API 一致。正式接入前建议重新下载并校验。

## 4. 构建与运行

首次使用 conda 工具链 + CUDA 13 构建时，链接 `libcublasLt.so.12` 报
`__cxa_thread_atexit_impl@GLIBC_2.18` 未定义；改用系统 GCC + 系统 CUDA 后成功：

```bash
cd /opt/vLLM/qwentts-test/qwentts.cpp
rm -rf build && mkdir build && cd build
cmake .. -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_FA=OFF \
  -DCUDAToolkit_ROOT=/usr/local/cuda
cmake --build . --config Release -j16
```

服务启动（本次全部测试命令）：

```bash
CUDA_VISIBLE_DEVICES=0 GGML_BACKEND=CUDA0 \
./build/tts-server \
  --model models/qwen-talker-1.7b-customvoice-Q4_K_M.gguf \
  --codec models/qwen-tokenizer-12hz-Q4_K_M.gguf \
  --host 127.0.0.1 --port 5800 \
  --lang auto --max-batch 4 --no-fa
```

请求接口为 OpenAI 兼容的 `POST /v1/audio/speech`：

```json
{"input":"你好，这是量化服务测试。","voice":"vivian","language":"Chinese","response_format":"wav"}
```

VoiceDesign 使用 `instructions` 字段；Base 可省略 `voice` 使用默认音色。

## 5. 实测结果

### Q4_K_M

| 模式 | max-batch | 加载显存 | 并发结果 | 峰值显存 | RTF / TTFA |
|---|---:|---:|---|---:|---|
| CustomVoice 单条 | 2 | 3.4GB | 200 | 3.9GB（2 路后） | — |
| CustomVoice | 4 | 5.2GB | 4×200 | **5.5GB** | RTF 0.171 / TTFA 74.7ms |
| Base 单条 | 2 | 3.4GB | 200 | 3.6GB | RTF 0.133 / TTFA 55.1ms |
| VoiceDesign 单条 | 2 | 3.4GB | 200 | 3.6GB | RTF 0.148 / TTFA 56.1ms |

### Q8_0

| 模式 | max-batch | 加载显存 | 并发结果 | 峰值显存 | RTF / TTFA |
|---|---:|---:|---|---:|---|
| CustomVoice | 4 | 6.1GB | 4×200 | **6.5GB** | RTF 0.143 / TTFA 26.1ms |
| Base | 4 | 6.7GB | 4×200 | **6.9GB** | RTF 0.239 / TTFA 50.3ms |
| VoiceDesign | 4 | 6.7GB | 4×200 | **6.9GB** | RTF 0.256 / TTFA 43.1ms |

所有 WAV 均为 24kHz 单声道，HTTP 200，文件正常生成。

## 6. 原版 PyTorch TTS 基线（1/2/3 worker 实测）

### 6.1 原版结构

- 服务：`/opt/vLLM/imagehub/tts_service/`，FastAPI + `qwen_tts`（PyTorch/transformers）
- 每个 worker 同时加载三套 1.7B 模型：CustomVoice + VoiceDesign + Base
- 默认 2 个 worker：5570→GPU0、5571→GPU1
- 与图像服务严格互斥：加载/使用 TTS 会停掉 ComfyUI 和直连图像服务
- `TTS 并发 = worker 数`；每个 worker 内部 `gen_lock` 串行，没有 qwentts 那样的 `--max-batch`

### 6.2 模型路径与来源

| 变体 | 生产路径 | 大小 |
|---|---|---:|
| CustomVoice | `/opt/models/Qwen3-TTS/CustomVoice` | 6.8G |
| VoiceDesign | `/opt/models/Qwen3-TTS/VoiceDesign` | 4.3G |
| Base（Clone） | `/opt/models/Qwen3-TTS/Base` | 4.3G |

- 下载来源：**HuggingFace Hub**（三个目录均含 `.cache/huggingface` 标记）
- 对应 ModelScope 官方仓库：`Qwen/Qwen3-TTS-12Hz-1.7B-{CustomVoice,VoiceDesign,Base}`
- 已核对 Base 权重与 ModelScope/HuggingFace 一致：
  - `model.safetensors` SHA-256 `38fc7fc51c5e776e840414b6fd443962e9411b9654888fd7913e4da643cb857c`
  - `speech_tokenizer/model.safetensors` SHA-256 `836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258`

### 6.3 1/2/3 worker 实测

测试方式：设置 `tts_gpu_workers={"0":n,"1":n}`，调用 `/api/tts/load`，观察
`/api/tts/status` 和 `nvidia-smi`，成功后用 `/api/tts/speak` 合成短文本。

| 每 GPU worker | 总 worker | 加载结果 | 显存 / 说明 |
|---|---:|---|---|
| **1** | 2 | ✅ 10.1s | GPU0/1 约 12.4 / 12.6GB；合成 200，音频 6.08s |
| **2** | 4 | ❌ 13.2s，503 OOM | 一个 worker 已占 11.90GB，第二个分配失败 |
| **3** | 6 | ❌ 12.4s，503 OOM | 两个进程 8.09 / 7.92GB，第三个失败 |

补充：之前用 3+3 跑小说 3000 字（规整空白后 2763 字，切 10 段）时，
TTS 加载 11.9s 后 OOM，**并发/队列模拟没有开始**。

### 6.4 原版限制

- 24GB 卡实际可用约 23.8GB；两个全量 worker 约 24GB，必然 OOM
- 想提高并发只能增加 worker，但内存不支持，所以单卡上限就是 1 个
- 单条 `/api/tts/speak` 没有 max-batch；长文本或批量任务会长时间占用一个 worker
- TTS ↔ 图像切换是整服务级别的，切换成本高

## 7. 原版与量化版对比

| 方案 | 每 GPU 1 个 | 每 GPU 2 个 | 每 GPU 4 并发 | 显存 |
|---|---|---|---|---|
| 原版 PyTorch worker | ✅ | ❌ OOM | ❌ | 约 12GB/worker |
| qwentts Q4 | ✅ | ✅ | ✅ | 3.4–5.5GB |
| qwentts Q8 | ✅ | ✅ | ✅ | 6.1–6.9GB |

PyTorch 实测：GPU0/1 各约 12.4/12.6GB，第二个 worker 加载到 11.9GB 时 OOM；
3 个 worker 同样 OOM。量化方案是解决并发限制的直接路径。

## 8. 接入建议

1. **优先采用 qwentts.cpp 的 `tts-server`**，而不是当前 `tts_service` 的 PyTorch worker：
   - 每个 GPU 跑一个 server，`--max-batch 2~4`
   - Q8 作为默认质量档；显存紧张时用 Q4_K_M
2. 需要一层适配：ImageHub BFF 目前调用 `/api/tts/speak`、`/api/tts/batch`、
   `/api/voices`、`/api/status`；qwentts 提供的是 OpenAI `/v1/audio/speech` 与克隆音色注册。
3. 构建建议：
   - 保持 `--no-fa` 可用（本次验证）；或带 FlashAttention 重新编译后走原生 CLI/服务
   - 使用系统 GCC + 系统 CUDA，避免 conda `libcublasLt` 的 glibc 链接问题
4. 正式接入前：
   - 重新下载 CustomVoice Q4 并校验 SHA/大小
   - 做听感 A/B（Q4 vs Q8 vs 当前 PyTorch）
   - 验证 3000 字长文本切块、batch 上限和显存峰值

## 9. 测试产物

- 源码/构建：`/opt/vLLM/qwentts-test/qwentts.cpp/build/tts-server`
- 模型：`/opt/vLLM/qwentts-test/models/`
- 音频样例：
  - Q4 四路：`srv4_1.wav` ~ `srv4_4.wav`
  - Q8 CustomVoice 四路：`q8_1.wav` ~ `q8_4.wav`
  - Q8 Base 四路：`q8b_1.wav` ~ `q8b_4.wav`
  - Q8 VoiceDesign 四路：`q8d_1.wav` ~ `q8d_4.wav`
  - Base / Design 单条：`base_out.wav`、`design_out.wav`
- 日志：`log_q8_base.txt`、`log_q8_design.txt`、`log_srv_test.txt` 等
- 测试进程已停止，GPU0 已释放；ImageHub 未改动，生产 TTS 配置保持 GPU0=1、GPU1=1。
