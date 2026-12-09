# GPT-SoVITS V5 接入与字典测试

日期：2026-12-08  
范围：`192.168.0.70:5576` 网关上的 `gpt-sovits` 模型（ImageHub 托管）

## 一、安装

| 项目 | 内容 |
|---|---|
| 代码 | `/opt/vLLM/GPT-SoVITS`（main，含 V5；MIT 许可） |
| 环境 | `/opt/vLLM/GPT-SoVITS/.venv`（Python 3.10、torch 2.5.1+cu124、transformers 4.51.3、onnxruntime、opencc） |
| 权重 | `pretrained_models`（4.3G）+ `gsv-v5-pretrained/`：`s2Gv5dev.pth`、`s2Gv5turbo.pth`、`vocoder.pth` |
| 中文前端 | `GPT_SoVITS/text/G2PWModel`（562M） |
| 未装 | `pyopenjtalk`（源码构建失败）；**日语暂不可用**，中/英/韩/粤正常 |

worker：`tts_multi/workers/gpt_sovits_worker.py`，配置 `tts_infer_v5.yaml`（v5dev）。

- 对外端口 5700 / 5702；内置官方 `api_v2.py` 端口 5701 / 5703；
- 设置页：GPU0/1，每卡 1 个实例（每卡可放 3 个）；
- 能力：克隆 ✅、设计 ❌、风格 ❌（仅 `speed_factor` 语速）；
- 输出 48kHz；发音控制模式 `homophone_only`。

## 二、性能实测（3090）

| 项目 | 数值 |
|---|---|
| 单实例显存 | 约 **2.5GB** |
| 网关合成 | 200，5.92s 音频，RTF **1.318** |
| 每卡上限 | **3 个** worker |
| 首次加载 | 单实例约 10~20s |

## 三、参考音频限制

GPT-SoVITS 要求参考音频 **3~10 秒**：

- 17.76s 的 NARRATOR 参考会被 400 拒绝：「参考音频在3~10秒范围外」；
- 建议 VoiceHub 为 GPT-SoVITS 准备 3~10 秒短参考，并保证 `ref_text` 与音频完全一致；
- 长音频需要裁出 3~10 秒并配对应文字稿；
- worker 已加预检：clone 与 speak 超范围直接 400，提示当前时长；
- 预检不信任容器头：ffmpeg 先转 24k 单声道规范 WAV（最多解码 11s），按实际帧数计时长；clone 只存规范 WAV。

## 四、字典能力

### 1. 内置多音字词典（全局）

- 文件：`GPT_SoVITS/text/g2pw/polyphonic-fix.rep`，**45,026 条**；
- 格式：`银行: ['yin2', 'hang2']`、`重庆: ['chong2', 'qing4']`、`长大: ['zhang3', 'da4']`；
- `chinese2.py` 在 G2PW 多音字消歧时调用 `correct_pronunciation(word, pinyins)`；
- 限制：**全局文件、启动时加载**，不能按请求/作品传入；修改后要重启 API server。

### 2. 按请求注音

GPT-SoVITS **不支持** IndexTTS 那样的 `<字|PINYIN>` 注音，也不接受按请求拼音；
网关能力表标记为 `homophone_only`。

### 3. 网关同音字路线（可用）

VoiceHub 词典命中后生成同音字文本，通过 `tts_text` 下发：

```json
{
  "model": "gpt-sovits",
  "text": "他今天去银行取钱，行长同意了他的申请。",
  "voice_id": "v_2814c0dba3cc43db",
  "tts_text": {
    "gpt-sovits": "他今天去银航取钱，航掌同意了他的申请。"
  }
}
```

## 五、字典测试结果

使用 3.04s 参考音色，Whisper（base，ASR / 语音识别）识别：

| 组 | 实际送 TTS | 音频 | 识别结果 |
|---|---|---|---|
| 普通 | 他今天去银行取钱，行长同意了他的申请。 | 3.64s | 他今天去**银行**去前**杭张**同意了他的申请 |
| 正确同音字 | 他今天去银航取钱，航掌同意了他的申请。 | 4.24s | 他今天去**银行**取钱**行长**同意了他的身前 |
| 错误同音字 | 他今天去银形取钱，形常同意了他的申请。 | 4.24s | 他今天取**形**取钱**形成**同意了他的申请 |

结论：

- 正确同音字被识别为「银行」「行长」，错误同音字变成「形」「形成」；
- worker 日志确认 `tts_text` 已原样进入前端（如「银航航掌来了」）；
- 网关字典协议对 GPT-SoVITS 有效，但**只能走同音字替换**。

## 六、运维注意

1. 参考音频 3~10s，`ref_text` 必须匹配；
2. 日语需要另外安装 `pyopenjtalk`（建议单独环境/预编译 wheel）；
3. `polyphonic-fix.rep` 是全局词典，不要用于作品级词库；
4. 作品级发音规则放 VoiceHub，生成 `tts_text`；
5. 第三方预训练组件（BERT/HuBERT/G2PW/BigVGAN 等）商用前需逐个确认许可。
