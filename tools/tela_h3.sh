#!/bin/bash
# ImageHub -> Tela (MiniMax-H3-Image) service wrapper.
# 由 BFF 以子进程方式启动/停止；停止时确保容器一起退出。
set -u
NAME="imagehub-h3t"
GPU="${TELA_GPU:-1}"

cleanup() {
  /usr/bin/docker kill "$NAME" >/dev/null 2>&1
  /usr/bin/docker rm -f "$NAME" >/dev/null 2>&1
}
trap 'cleanup; exit 0' TERM INT

cleanup
/usr/bin/docker run --rm --name "$NAME" --gpus "device=$GPU" \
    -p 127.0.0.1:5572:8765 \
  -v /opt/tela-models:/models \
  -v /opt/tela-cache:/cache \
  tela:0.5.18-ffmpeg serve \
    --checkpoint minimax-h3-image-int4.safetensors \
    --quant dit=w4a8 --lora none --image-vae auto \
    --listen 0.0.0.0:8765 &
child=$!
wait "$child"
rc=$?
cleanup
exit "$rc"
