#!/usr/bin/env bash
# ImageHub 每机 Agent 安装脚本（root 运行）。
# 用法：
#   curl -fsSL -H "X-Agent-Token: $TOKEN" $CENTER/api/cluster/agent/install.sh \
#     | sudo bash -s -- --center $CENTER --token $TOKEN --host 192.168.0.71 --gpus 0,1
set -euo pipefail

CENTER=""
TOKEN=""
HOST=""
GPUS="0,1"
PORT="5578"
AGENT_USER="imagehub-agent"
ENV_FILE="/etc/imagehub/agent.env"
CURL_OPTS="-fsSL -k"     # 中心默认自签证书；--ca 可改为严格校验
while [ $# -gt 0 ]; do
  case "$1" in
    --center) CENTER="$2"; shift 2;;
    --token)  TOKEN="$2"; shift 2;;
    --host)   HOST="$2"; shift 2;;
    --gpus)   GPUS="$2"; shift 2;;
    --port)   PORT="$2"; shift 2;;
    --ca)     CURL_OPTS="-fsSL --cacert $2"; shift 2;;
    *) echo "未知参数: $1"; exit 2;;
  esac
done
[ -n "$CENTER" ] || { echo "--center 必填"; exit 2; }
[ -n "$TOKEN" ] || { echo "--token 必填"; exit 2; }
[ -n "$HOST" ] || { echo "--host 必填（本机内网 IP，如 192.168.0.71）"; exit 2; }
case "$CENTER" in
  https://*) ;;
  *) echo "拒绝非 HTTPS 中心：$CENTER"; exit 2;;
esac
if [ "$(id -u)" -ne 0 ]; then echo "请以 root 运行"; exit 2; fi

DIR=/opt/vLLM/imagehub-agent
mkdir -p "$DIR"
mkdir -p "$(dirname "$ENV_FILE")"

# 下载 Agent：优先使用 install.sh 中注入的 sha256 校验（防篡改/截断）
EXPECTED_SHA="__AGENT_SHA256__"
curl $CURL_OPTS -H "X-Agent-Token: $TOKEN" "$CENTER/api/cluster/agent/agent.py" -o "$DIR/agent.py"
if [ "$EXPECTED_SHA" != "__AGENT_SHA256__" ] && [ -n "$EXPECTED_SHA" ]; then
  echo "$EXPECTED_SHA  $DIR/agent.py" | sha256sum -c - >/dev/null || {
    rm -f "$DIR/agent.py"; echo "agent.py 校验失败"; exit 3; }
fi
chmod 755 "$DIR/agent.py"

# 专用非 root 用户
if ! id "$AGENT_USER" >/dev/null 2>&1; then
  useradd --system --no-create-home --shell /usr/sbin/nologin "$AGENT_USER"
fi
chown -R "$AGENT_USER":"$AGENT_USER" "$DIR"

# token 只进 root 专属 EnvironmentFile，不写 unit
umask 077
printf 'IMAGEHUB_AGENT_TOKEN=%s\nIMAGEHUB_AGENT_GPUS=%s\n' "$TOKEN" "$GPUS" >"$ENV_FILE"
chown root:root "$ENV_FILE"; chmod 600 "$ENV_FILE"

cat >/etc/systemd/system/imagehub-agent.service <<UNIT
[Unit]
Description=ImageHub node agent
After=network-online.target

[Service]
Type=simple
User=$AGENT_USER
Group=$AGENT_USER
EnvironmentFile=$ENV_FILE
ExecStart=/usr/bin/env python3 $DIR/agent.py --host $HOST --port $PORT
NoNewPrivileges=true
PrivateTmp=true
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
UNIT
chmod 644 /etc/systemd/system/imagehub-agent.service

systemctl daemon-reload
systemctl enable imagehub-agent
# 已运行的服务不会因 enable --now 重载新 unit/token，必须显式重启
systemctl restart imagehub-agent
sleep 1
systemctl --no-pager --full status imagehub-agent | head -5 || true
echo "Agent 已安装：http://$HOST:$PORT/agent/health（仅允许中心访问，建议防火墙限定来源）"
