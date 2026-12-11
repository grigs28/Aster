#!/usr/bin/env bash
# ImageHub 每机 Agent 安装脚本（在目标服务器上以 root 运行）。
# 用法：
#   curl -fsSL -H "X-Agent-Token: $TOKEN" $CENTER/api/cluster/agent/install.sh \
#     | sudo bash -s -- --center $CENTER --token $TOKEN --gpus 0,1
set -euo pipefail

CENTER=""
TOKEN=""
GPUS="0,1"
PORT="5578"
CURL_OPTS="-fsSL -k"     # 中心默认自签证书；可用 --ca 指定证书后改为严格校验
while [ $# -gt 0 ]; do
  case "$1" in
    --center) CENTER="$2"; shift 2;;
    --token)  TOKEN="$2"; shift 2;;
    --gpus)   GPUS="$2"; shift 2;;
    --port)   PORT="$2"; shift 2;;
    --ca)     CURL_OPTS="-fsSL --cacert $2"; shift 2;;
    *) echo "未知参数: $1"; exit 2;;
  esac
done
[ -n "$CENTER" ] || { echo "--center 必填"; exit 2; }
[ -n "$TOKEN" ] || { echo "--token 必填"; exit 2; }

DIR=/opt/vLLM/imagehub-agent
mkdir -p "$DIR"

curl $CURL_OPTS -H "X-Agent-Token: $TOKEN" "$CENTER/api/cluster/agent/agent.py" -o "$DIR/agent.py"
chmod 755 "$DIR/agent.py"

cat >/etc/systemd/system/imagehub-agent.service <<UNIT
[Unit]
Description=ImageHub node agent
After=network-online.target

[Service]
Type=simple
Environment="IMAGEHUB_AGENT_TOKEN=$TOKEN"
Environment="IMAGEHUB_AGENT_GPUS=$GPUS"
ExecStart=/usr/bin/env python3 $DIR/agent.py --port $PORT
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
UNIT

systemctl daemon-reload
systemctl enable --now imagehub-agent
sleep 1
systemctl --no-pager --full status imagehub-agent | head -5 || true
echo "Agent 已安装：http://<本机>:$PORT/agent/health"
