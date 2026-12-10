# 2026-12-10 视频调度与 Kandinsky 6 修复记录

## 一、Tela 双实例并行（v1.28.0 ~ v1.29.0）

按 TTS 的「每卡 worker + 谁空谁接」模式，把 Tela 做成池：

```text
h3v  127.0.0.1:5573  TELA_GPU=1
h3v2 127.0.0.1:5575  TELA_GPU=0
外部仍只有一个模型名 tela，用户不需要知道内部端口
```

- `queue_sched` 的 `direct:h3v` 并发 = 池实例数；
- `SlotPool` 通用槽位池（v1.29.0）：`acquire` 遍历槽位、`active=0` 即标记，`release` 在 finally 归还；`/api/status` 的 `pools.tela` 可观测；
- 设置页「VID 运行」行新增「Tela 实例 1/2」，默认 1。

实测（两条 3 秒 480×864 同时提交）：

```text
A 8e5347e1c07a  B 21fb7bb873a2
两条均 running 29% → 73% → 86% → completed
总墙钟约 42 秒（单条约 41 秒）
GPU0 14,465MiB / GPU1 14,455MiB，两卡均 100%
pools.tela: {h3v: 0, h3v2: 0}
```

结论：两条真并行，吞吐接近 2×；单条延迟不变。Raylight 需要两张卡，不能与 Tela 池同时跑。

## 二、Kandinsky 6 Lite 接入与修复（v1.26.0 ~ v1.27.2）

### 接入

- 模型：`kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers`（3B，MIT，10 步，guidance 1.0）；
- 服务：`/opt/kandinsky6-service/kandinsky6_service.py`，端口 5574，GPU1，CPU offload；
- BFF 注册 `k6`，视频 worker 复用 Tela 异步 HTTP 流程；
- 限制：1~5 秒、宽高 16 的倍数、480~1024。

### 噪声根因

第一次下载中断留下两个稀疏文件（逻辑大小正确、实占约一半）：

```text
transformer/diffusion_pytorch_model.safetensors
text_encoder/model-00003-of-00005.safetensors
```

safetensors 不校验内容，静默加载成噪声。按 HF LFS SHA256 重下后 13 个文件全部匹配，画面正常。

已排除：VAE 精度（bf16/fp16/fp32 往返正常）、diffusers 0.42 vs 0.43（核心文件一致）、`is_multimodal`/MMAudioVAE 警告。

### 实测

```text
官方示例：864×480 / 121 帧 / 10 步 / seed 42 → 画面正常（石武士）
服务 API：5 秒 864×480 → 212.8s
BFF 端到端：job 3bd7df5a0f9f → 220s，773KB，音频 44.1kHz 立体声，频谱质心 1608Hz
```

### 台词标记

| 写法 | 频谱质心 | >8kHz | ASR |
|---|---:|---:|---|
| `says <S>Hello<E>` | 1641Hz | 8.3% | 只念台词 |
| 普通句子 | 940Hz | 2.7% | 把画面描述也念出来 |

结论：台词一律用 `<S>…<E>`；前端提交 k6 时会自动把 H3 提示词转换过去（v1.27.6）。

### NVFP4 说明

NVFP4 原生计算需要 Blackwell；3090 只能软件反量化。仓库说该编码器不要求 Blackwell，但性能/显存收益需实测，暂未替换生产。

## 三、Raylight 耗时

```text
15 秒 / 768×1024 / 8 步：1378s（约 23 分钟），采样 16 分 10 秒
3 秒 / 768×1024 / 6 步冷启动：222.6s
3 秒 / 768×1024 / 8 步：约 228s
```

12 秒 / 8 步按比例估算 **18~20 分钟**。容器按需启动，空闲时 GPU0/1 释放。

## 四、UI 改动

- 视频页改成图片对比布局（引擎卡片、结果网格、进度/播放器/下载）；
- 提示词预设：3 / 5 / 10 / 12 / 15 秒；时长改数字输入 1~15；
- Raylight 步数 4~20（默认 8）；
- 视频最小分辨率 480；k6 限制 1~5 秒；
- 提示词复制、视频库完整参数、顶部 IMG/VID/TTS/ASR 四状态 + VID 队列摘要；
- 对比参数持久化（视频/图像/TTS），刷新后自动接续视频任务；
- localStorage 按登录用户哈希隔离，避免换账号读到别人的提示词。

## 五、端口协调

```text
5560-5569  IMG + BFF
5570-5571  TTS worker（当前）
5572-5575  VID（h3t/h3v/k6/h3v2）
5576 TTS 网关   5577 ASR 网关
5580-5589  预留（TTS 扩容或新 VID 实例）
5750-5799  ASR worker
8190 Raylight
```

风险：TTS worker 从 5570 顺序递增，扩容会撞 5572-5577；要扩就把 TTS 端口改到 5580 起。

## 六、待办

1. ~~Tela 4 卡池（h3v3/h3v4 映射 GPU2/3，受 vLLM 门控）~~ —— **暂缓**（用户 2026-12-10 决定先不测试，继续用 GPU0/1 双实例）；
2. SeedVR2 + RIFE 后处理（480p→1080p、插帧、音频 remux）；
3. 模型下载统一 SHA256 校验（本次 22GB 坏两个文件）；
4. NVFP4 文本编码器 / W6A8 DiT 实测（Raylight 支持 nvfp4 布局，w6a8 未见支持）。
