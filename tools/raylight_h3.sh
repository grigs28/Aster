#!/bin/bash
# ImageHub -> Raylight (MiniMax-H3 2x3090) ComfyUI service wrapper.
set -u
NAME="raylight-h3"
GPU="${RAYLIGHT_GPUS:-0,1}"
# Docker 28 不接受 --gpus "device=0,1"（会报 Count/DeviceIDs 冲突），
# 拆成多个 --gpus device=N 才稳。
GPU_ARGS=()
IFS=',' read -ra _gpus <<< "$GPU"
for g in "${_gpus[@]}"; do
  g="${g// /}"
  [ -n "$g" ] && GPU_ARGS+=(--gpus "device=$g")
done
[ ${#GPU_ARGS[@]} -eq 0 ] && GPU_ARGS=(--gpus "device=0" --gpus "device=1")

cleanup() {
  /usr/bin/docker rm -f "$NAME" >/dev/null 2>&1
}
trap 'cleanup; exit 0' TERM INT
cleanup

/usr/bin/docker run --rm --name "$NAME" "${GPU_ARGS[@]}" \
  --shm-size=16g \
  -p 127.0.0.1:8190:8189 \
  -v /opt/raylight-models:/opt/comfy-raylight/models:ro \
  -v /opt/raylight-output:/opt/comfy-raylight/output \
  raylight:2x3090 \
  /opt/comfy-raylight/.venv/bin/python main.py \
    --listen 0.0.0.0 --port 8189 \
    --disable-auto-launch --disable-dynamic-vram --disable-pinned-memory &
child=$!
wait "$child"
rc=$?
cleanup
exit "$rc"
