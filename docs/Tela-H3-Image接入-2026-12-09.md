# Tela H3-Image 接入（h3t）

日期：2026-12-09  
版本：ImageHub 1.21.1  
目标：把 Tela 作为 MiniMax-H3-Image 的第二个推理引擎接入，与现有 sd.cpp `h3` 并存，用于同 prompt 对比。

## 一、结论

- 新模型 key：`h3t`
- 原模型 `h3` 保留，不改动
- 引擎：Tela v0.5.18（Docker）
- 权重：MiniMax-H3-Image INT4（W4A8）+ Qwen3-VL 32B 4-bit 文本编码器
- GPU：GPU1 单卡
- 显存：约 13GB
- 服务端口：`127.0.0.1:5572`（容器内 8765）

## 二、容器

镜像：

```text
tela:0.5.18-ffmpeg   2.45GB
基础：node:20（Debian 12）
内置：tela v0.5.18 + 静态 ffmpeg/ffprobe
```

构建原因：

- 官方只提供原生单二进制，没有 Dockerfile；
- `nvidia/cuda` 镜像拉取过慢；
- Tela 自带 `libcudart` / `libcublasLt`，基础镜像只需要 glibc；
- 视频需要 ffmpeg，图片不需要，但统一用带 ffmpeg 的镜像。

模型目录：

```text
/opt/tela-models/
  diffusion_models/minimax-h3-image-int4.safetensors
  text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors
  vae/ostris_h3_image_vae_fp16.safetensors
```

## 三、ImageHub 集成

### 服务

`app.py` 的 `SERVICES` 新增：

```python
"h3t": {
    "port": 5572,
    "cmd": ["/opt/vLLM/imagehub/tools/tela_h3.sh"],
    "health_path": "/health",
    "api": "tela",
    "needs": [...]
}
```

wrapper `tools/tela_h3.sh`：

- 启动 `tela serve` 容器；
- 端口 `127.0.0.1:5572:8765`；
- 收到 SIGTERM 时 `docker kill` + `docker rm -f`；
- 默认 `TELA_GPU=1`。

### 就绪判断

Tela `/health` 在加载期间也返回 200，但 `ready=false`。  
`svc_alive()` 对 `api=tela` 额外检查：

```json
{"ok": true, "ready": true}
```

### sd.cpp 兼容

sd.cpp 加载完成后父进程可能退出（退出码 0），但子进程继续监听 5568。  
`start_service()` 在退出码 0 时给端口 12 秒宽限，探活成功即视为就绪。

### 模型

```python
"h3t": {
    "label": "MiniMax H3-Image (Tela)",
    "size": (1024, 1024),
    "max_size": 2048,
    "warm": (1024, 1024),
    "direct_only": True,
}
```

`direct_only` 保证即使全局 backend=comfy，也强制走直连 Tela。

API 别名：

```text
h3t / h3-tela / tela / h3t-image / minimax-h3-tela
```

## 四、调用

与普通图像模型一致：

```bash
curl --cacert imagehub.crt -X POST https://192.168.0.70:5569/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "apikey":"ih-...",
    "model":"h3t",
    "prompt":"A cozy bookstore cafe in warm afternoon light, 35mm photograph",
    "size":"1024x1024",
    "backend":"direct",
    "response_format":"url"
  }'
```

对比：

```bash
curl --cacert imagehub.crt -X POST https://192.168.0.70:5569/api/compare \
  -H 'Content-Type: application/json' \
  -d '{
    "apikey":"ih-...",
    "models":["h3","h3t"],
    "prompt":"A cozy bookstore cafe in warm afternoon light, 35mm photograph",
    "width":1024,
    "height":1024,
    "seed":7,
    "backend":"direct"
  }'
```

## 五、实测

1024×1024，同 prompt：

| 模型 | 耗时 | 说明 |
|---|---:|---|
| h3t | 2.0s | Tela 暖推理 |
| h3 | 40.7s | sd.cpp 冷启动 + 加载 |
| h3 | 2.0s | sd.cpp 暖推理（此前双卡） |

对比任务结果：

```json
[
  {"model":"h3t","status":"ok","image":"hub_h3t_13063b0b.png","duration":2.0},
  {"model":"h3","status":"ok","image":"hub_h3_ca905812.png","duration":40.7}
]
```

Tela 单独测试：

```text
1024×1024：生成 4.3s，峰值 12.6GB
2048×2048：生成 9.0s，峰值 12.8GB
3552×4736（16.8MP）：生成 37.9s，峰值 13.1GB
```

## 六、限制

- UI 里 `h3t` 最大仍按 2048 展示；16.8MP 需直接调 Tela 或后续放开 UI 限制；
- `h3t` 与 `h3` 互斥（同一时间只驻留一个图像服务）；
- h3t 使用 GPU1，h3 当前按设置使用 GPU0；
- Tela 是 beta，升级 v0.5.x 需重新验证；
- Tela 许可 BUSL-1.1，MiniMax-H3 权重有地区限制，生产前确认合规；
- 视频能力尚未接入 ImageHub，只验证了 Tela 引擎本身。

## 七、文件

```text
app.py                       服务/模型/就绪/别名
index.html                   模型卡片、设置表、API 文档
tools/tela_h3.sh             Docker wrapper
NOTICE                       1.21.1 记录
```
