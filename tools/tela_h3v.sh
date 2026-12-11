#!/bin/bash
# ImageHub -> Tela (MiniMax-H3 FL2VA video + audio) service wrapper.
set -u
NAME="imagehub-h3v"
GPU="${TELA_GPU:-${TELA_VIDEO_GPU:-1}}"

cleanup() {
  /usr/bin/docker kill "$NAME" >/dev/null 2>&1
  /usr/bin/docker rm -f "$NAME" >/dev/null 2>&1
}
trap 'cleanup; exit 0' TERM INT

cleanup
/usr/bin/docker run --rm --name "$NAME" --gpus "device=$GPU" \
    -p 127.0.0.1:5573:8765 \
  -v /opt/tela-models:/models \
  -v /opt/tela-cache:/cache \
  tela:0.5.18-ffmpeg serve \
    --checkpoint minimax-h3-fl2va-int4.safetensors \
    --quant dit=w4a8 --quant vae-video-dec=int8 --lora none \
    --listen 0.0.0.0:8765 &
child=$!
wait "$child"
rc=$?
cleanup
exit "$rc"
