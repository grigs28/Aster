#!/usr/bin/env bash
# ImageHub 每机 Agent 安装脚本（root 运行）。
# 安全模型：
#   1) 命令里校验本脚本 SHA-256 后再执行（由中心页面给出）；
#   2) 脚本取回中心证书并用 --pin 指纹校验（TOFU），之后所有下载走 --cacert 严格校验；
#   3) agent.py 用脚本内嵌的 SHA-256 校验；token 只在已验证 TLS 上发送。
set -euo pipefail

CENTER=""
TOKEN=""
TOKEN_STDIN=0
CA_PROVIDED=0
HOST=""
GPUS="0,1"
PORT="5578"
PIN=""
CA_ARG=""
NO_FW=0
AGENT_USER="imagehub-agent"
ENV_FILE="/etc/imagehub/agent.env"
while [ $# -gt 0 ]; do
  case "$1" in
    --center) CENTER="$2"; shift 2;;
    --token)  TOKEN="$2"; shift 2;;
    --token-stdin) TOKEN_STDIN=1; shift;;
    --host)   HOST="$2"; shift 2;;
    --gpus)   GPUS="$2"; shift 2;;
    --port)   PORT="$2"; shift 2;;
    --pin)    PIN="$2"; shift 2;;
    --ca)     CA_ARG="$2"; CA_PROVIDED=1; shift 2;;
    --no-firewall) NO_FW=1; shift;;
    *) echo "未知参数: $1"; exit 2;;
  esac
done
# token 优先走 stdin（不出现在任何进程 argv / 安装命令文本里）
if [ "$TOKEN_STDIN" -eq 1 ]; then
  IFS= read -r TOKEN || true
  TOKEN="${TOKEN%$'\r'}"
fi
[ -n "$CENTER" ] || { echo "--center 必填"; exit 2; }
[ -n "$TOKEN" ] || { echo "--token 或 --token-stdin 必填"; exit 2; }
[[ "$TOKEN" =~ ^[0-9a-f]{32,128}$ ]] || { echo "token 格式不合法"; exit 2; }
[ -n "$HOST" ] || { echo "--host 必填（本机内网 IP，如 192.168.0.71）"; exit 2; }
case "$CENTER" in https://*) ;; *) echo "拒绝非 HTTPS 中心：$CENTER"; exit 2;; esac
[[ "$CENTER" =~ ^https://[A-Za-z0-9.-]+(:[0-9]{1,5})?$ ]] || { echo "中心地址格式不合法"; exit 2; }
[[ "$HOST" =~ ^[0-9A-Za-z.:_-]+$ ]] || { echo "host 含非法字符"; exit 2; }
case "$HOST" in 0.0.0.0|::|"") echo "拒绝绑定 0.0.0.0/::，请指定内网 IP"; exit 2;; esac
[[ "$PORT" =~ ^[0-9]{1,5}$ ]] || { echo "port 格式不合法"; exit 2; }
[ "$PORT" -ge 1 ] && [ "$PORT" -le 65535 ] || { echo "port 超出范围"; exit 2; }
[[ "$GPUS" =~ ^[0-9,]+$ ]] || { echo "gpus 格式不合法"; exit 2; }
if [ "$(id -u)" -ne 0 ]; then echo "请以 root 运行"; exit 2; fi
if [ -z "$CA_ARG" ] && [[ ! "$PIN" =~ ^[0-9a-f]{64}$ ]]; then
  echo "必须提供 --pin <中心证书 SHA-256> 或 --ca <可信证书路径>"; exit 2
fi

DIR=/opt/Aster/agent

# 目录 fail-closed：必须是真实目录、root:root 0755，且 /opt/Aster 链上不可被非 root 写
check_root_dir() {
  local p="$1" st
  [ -d "$p" ] && [ ! -L "$p" ] || return 1
  st=$(stat -c '%U %G %a' "$p") || return 1
  [ "$st" = "root root 755" ]
}
opt_owner=$(stat -c '%U' /opt); opt_mode=$(stat -c '%a' /opt)
if [ "$opt_owner" != "root" ] || [ $((8#$opt_mode & 8#022)) -ne 0 ]; then
  echo "拒绝安装：/opt 必须 root 所有且不可被组/其他写（当前 $opt_owner $opt_mode）"; exit 2
fi
umask 022
if [ -e /opt/Aster ]; then
  check_root_dir /opt/Aster || { echo "拒绝安装：/opt/Aster 必须是 root:root 0755 的真实目录"; exit 2; }
else
  mkdir -m 0755 /opt/Aster && chown root:root /opt/Aster
fi
if [ -e "$DIR" ]; then
  check_root_dir "$DIR" || { echo "拒绝安装：$DIR 必须是 root:root 0755 的真实目录"; exit 2; }
else
  mkdir -m 0755 "$DIR" && chown root:root "$DIR"
fi
mkdir -p "$(dirname "$ENV_FILE")"
TMP=$(mktemp -d /tmp/imagehub-agent.XXXXXX)
trap 'rm -rf "$TMP"' EXIT

# 建立信任：显式 --ca 或 TOFU 引导（-k 只用于取证书，不带 token）
if [ -n "$CA_ARG" ]; then
  CA="$CA_ARG"
else
  curl -fsSL -k "$CENTER/api/cluster/agent/ca.crt" -o "$TMP/ca.crt"
  GOT=$(sha256sum "$TMP/ca.crt" | cut -d' ' -f1)
  if [ "$GOT" != "$PIN" ]; then
    echo "证书指纹不匹配：期望 $PIN，实际 $GOT"; exit 3
  fi
  CA="$TMP/ca.crt"
  echo "中心证书指纹校验通过"
fi
# Agent 自动更新需要根 CA 校验链。
# 只用已固定的证书去取根 CA（不允许 -k），并验证根 CA 确实签发了中心证书；
# 任何一步失败都退回已固定的证书，绝不把未验证内容装进信任库。
if [ "$CA_PROVIDED" -eq 1 ]; then
  install -m 644 -o root -g root "$CA" /etc/imagehub/agent-ca.crt
else
  ROOT_CA="$TMP/root-ca.crt"
  if curl -fsSL --cacert "$CA" "$CENTER/api/cluster/agent/root-ca.crt" -o "$ROOT_CA" 2>/dev/null \
     && openssl x509 -in "$ROOT_CA" -noout 2>/dev/null \
     && openssl verify -CAfile "$ROOT_CA" "$TMP/ca.crt" >/dev/null 2>&1; then
    install -m 644 -o root -g root "$ROOT_CA" /etc/imagehub/agent-ca.crt
    CA="$ROOT_CA"
  else
    echo "警告：根 CA 校验失败，退回已固定的证书作为信任锚"
    install -m 644 -o root -g root "$CA" /etc/imagehub/agent-ca.crt
  fi
fi

# 下载 Agent 到 root 临时目录，校验后 install 落位
EXPECTED_SHA="__AGENT_SHA256__"
EXPECTED_RPUB_SHA="__RELEASE_PUB_SHA256__"
[[ "$EXPECTED_RPUB_SHA" =~ ^[0-9a-f]{64}$ ]] || { echo "缺少发布公钥哈希（脚本未经中心下发），拒绝安装"; exit 3; }
[[ "$EXPECTED_SHA" =~ ^[0-9a-f]{64}$ ]] || { echo "缺少可信哈希（脚本未经中心下发），拒绝安装"; exit 3; }
# token 走 curl 配置文件（进程 argv 不可见）
curl -fsSL --max-redirs 0 --cacert "$CA" \
  --config <(printf 'header = "X-Agent-Token: %s"\n' "$TOKEN") \
  "$CENTER/api/cluster/agent/agent.py" -o "$TMP/agent.py"
echo "$EXPECTED_SHA  $TMP/agent.py" | sha256sum -c - >/dev/null || {
  echo "agent.py 校验失败"; exit 3; }
echo "agent.py sha256 校验通过"
check_root_dir "$DIR" || { echo "拒绝安装：$DIR 在安装过程中校验失败"; exit 2; }
rm -f "$DIR/agent.py"
install -m 0755 -o root -g root "$TMP/agent.py" "$DIR/agent.py"

install -d -m 0700 -o root -g root /etc/imagehub

# 发布公钥：Agent 自动更新与服务清单只认离线签名（缺失即 fail-closed）
curl -fsSL --max-redirs 0 --cacert "$CA" \
     "$CENTER/api/cluster/agent/release.pub" -o "$TMP/agent-sign.pub" || {
  echo "未获取发布公钥（旧中心？），Agent 无法校验更新/服务清单，拒绝安装"; exit 3; }
GOT_RPUB=$(sha256sum "$TMP/agent-sign.pub" | cut -d' ' -f1)
if [ "$GOT_RPUB" != "$EXPECTED_RPUB_SHA" ]; then
  echo "发布公钥校验失败：期望 $EXPECTED_RPUB_SHA，实际 $GOT_RPUB"; exit 3
fi
install -m 644 -o root -g root "$TMP/agent-sign.pub" /etc/imagehub/agent-sign.pub
echo "发布公钥已安装（哈希校验通过）"

# 服务清单：Agent 只按清单里的服务名执行启停（不下发任意命令）。
# 清单决定 root 执行哪些 cmd，必须与 agent.py 同等离线签名校验后才落盘；
# 同时写入 {ts, sha256} 防回滚状态，安装不得让已记录版本倒退。
if curl -fsSL --max-redirs 0 --cacert "$CA" \
     --config <(printf 'header = "X-Agent-Token: %s"\n' "$TOKEN") \
     "$CENTER/api/cluster/agent/services.json" -o "$TMP/services.json"; then
  VERIFY_OUT=$(python3 -I - "$TMP/services.json" /etc/imagehub/agent-sign.pub \
      "$TMP/services.body.json" /etc/imagehub/agent_services.json.ts <<'PY'
import base64, hashlib, json, os, re, subprocess, sys, tempfile
path, pub, body_out, state_path = sys.argv[1:5]
try:
    raw = open(path, "rb").read()
    d = json.loads(raw.decode("utf-8"))
    assert isinstance(d, dict) and isinstance(d.get("services"), dict)
    sha = str(d.get("sha256") or ""); ts = str(d.get("ts") or "")
    sig = str(d.get("sig_rsa") or "")
    assert d.get("alg") == "rsa-sha256"
    assert re.fullmatch(r"[0-9a-f]{64}", sha) and ts.isdigit() and sig
    body = {k: v for k, v in d.items() if k not in ("alg", "ts", "sha256", "sig_rsa")}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert hashlib.sha256(canon).hexdigest() == sha
    with tempfile.NamedTemporaryFile(delete=False) as c, \
         tempfile.NamedTemporaryFile(delete=False) as s:
        c.write(("services-manifest|%s|%s" % (ts, sha)).encode()); c.flush()
        s.write(base64.b64decode(sig)); s.flush()
        cp, sp = c.name, s.name
    try:
        r = subprocess.run(["/usr/bin/openssl", "dgst", "-sha256", "-verify", pub,
                            "-signature", sp, cp], capture_output=True, timeout=10)
    finally:
        for x in (cp, sp):
            try: os.unlink(x)
            except OSError: pass
    assert r.returncode == 0
    st_ts, st_sha = 0, ""
    try:
        rawst = open(state_path, encoding="utf-8").read().strip()
        if rawst:
            if rawst.isdigit():
                st_ts = int(rawst)
            else:
                sd = json.loads(rawst)
                st_ts = int(sd.get("ts") or 0)
                st_sha = str(sd.get("sha256") or "")
    except FileNotFoundError:
        pass
    except Exception:
        sys.exit(2)          # 状态文件损坏：fail-closed
    if int(ts) < st_ts or (int(ts) == st_ts and st_sha and sha != st_sha):
        sys.exit(3)          # 拒绝版本回退
    open(body_out, "wb").write(canon)
    print("%d %s" % (int(ts), sha))
except Exception:
    sys.exit(1)
PY
  ) || { echo "服务清单签名校验失败或版本回退，拒绝安装"; exit 3; }
  set -- $VERIFY_OUT
  MTS="${1:-}"; MSHA="${2:-}"
  if [ -z "$MTS" ] || [ -z "$MSHA" ]; then echo "服务清单状态解析失败"; exit 3; fi
  printf '{"ts": %s, "sha256": "%s"}\n' "$MTS" "$MSHA" > "$TMP/state.new"
  install -m 0600 -o root -g root "$TMP/state.new" /etc/imagehub/.agent_services.json.ts.new
  mv -f /etc/imagehub/.agent_services.json.ts.new /etc/imagehub/agent_services.json.ts
  install -m 0600 -o root -g root "$TMP/services.body.json" /etc/imagehub/.agent_services.json.new
  mv -f /etc/imagehub/.agent_services.json.new /etc/imagehub/agent_services.json
  echo "服务清单已安装（验签通过，ts=$MTS）"
else
  echo "警告：服务清单获取失败，Agent 仅支持只读状态"
fi

if ! id "$AGENT_USER" >/dev/null 2>&1; then
  useradd --system --no-create-home --shell /usr/sbin/nologin "$AGENT_USER"
fi

umask 077
OLD_NODE_TOKEN=""
OLD_OCR_TOKEN=""
if [ -f "$ENV_FILE" ]; then
  OLD_NODE_TOKEN=$(sed -n 's/^IMAGEHUB_NODE_TOKEN=//p' "$ENV_FILE" | head -1)
  OLD_OCR_TOKEN=$(sed -n 's/^MINERU_CONTROL_TOKEN=//p' "$ENV_FILE" | head -1)
fi
NODE_TOKEN=${OLD_NODE_TOKEN:-$(openssl rand -hex 32)}
{
  printf 'IMAGEHUB_AGENT_TOKEN=%s\nIMAGEHUB_AGENT_GPUS=%s\nIMAGEHUB_AGENT_CENTER=%s\nIMAGEHUB_AGENT_CA=/etc/imagehub/agent-ca.crt\nIMAGEHUB_AGENT_AUTO_UPDATE=1\nIMAGEHUB_NODE_TOKEN=%s\n' \
    "$TOKEN" "$GPUS" "$CENTER" "$NODE_TOKEN"
  # 重装时保留 MinerU 控制口令牌（不重新生成、不打印）
  if [ -n "$OLD_OCR_TOKEN" ]; then
    printf 'MINERU_CONTROL_TOKEN=%s\n' "$OLD_OCR_TOKEN"
  fi
} >"$ENV_FILE"
chown root:root "$ENV_FILE"; chmod 600 "$ENV_FILE"
echo "节点 BFF 需设置 IMAGEHUB_NODE_TOKEN（与 $ENV_FILE 中一致）"

cat >/etc/systemd/system/imagehub-agent.service <<UNIT
[Unit]
Description=ImageHub node agent
After=network-online.target

[Service]
Type=simple
# 执行服务启停/systemctl/docker 需要 root；只对中心 IP 放行，token 鉴权
EnvironmentFile=$ENV_FILE
Environment=PYTHONSAFEPATH=1
ExecStart=/usr/bin/env python3 -I $DIR/agent.py --host $HOST --port $PORT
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
systemctl restart imagehub-agent
sleep 1
systemctl --no-pager --full status imagehub-agent | head -5 || true

# 防火墙：只允许中心 IP 访问 Agent 端口
if [ "$NO_FW" -eq 0 ]; then
  CENTER_IP=$(echo "$CENTER" | sed -E 's#^https://##; s#:.*$##')
  if [[ "$CENTER_IP" =~ ^[0-9A-Za-z.-]+$ ]]; then
    FW_RULE="rule family=\"ipv4\" source address=\"$CENTER_IP\" port port=\"$PORT\" protocol=\"tcp\" accept"
    if command -v firewall-cmd >/dev/null 2>&1 && systemctl is-active --quiet firewalld; then
      if firewall-cmd --query-rich-rule="$FW_RULE" >/dev/null 2>&1; then
        echo "firewalld：规则已存在"
      else
        { firewall-cmd --permanent --add-rich-rule="$FW_RULE" >/dev/null \
          && firewall-cmd --reload >/dev/null \
          && echo "firewalld：已放行 $CENTER_IP -> $PORT/tcp"; } \
          || echo "firewalld 配置失败，请手动放行 $CENTER_IP -> $PORT/tcp"
      fi
    elif command -v ufw >/dev/null 2>&1 && ufw status 2>/dev/null | grep -q "Status: active"; then
      if ufw status 2>/dev/null | grep -q "$CENTER_IP.*$PORT"; then
        echo "ufw：规则已存在"
      else
        { ufw allow from "$CENTER_IP" to any port "$PORT" proto tcp >/dev/null \
          && echo "ufw：已放行 $CENTER_IP -> $PORT/tcp"; } \
          || echo "ufw 配置失败，请手动放行 $CENTER_IP -> $PORT/tcp"
      fi
    elif command -v iptables >/dev/null 2>&1; then
      if iptables -C INPUT -s "$CENTER_IP" -p tcp --dport "$PORT" -j ACCEPT 2>/dev/null; then
        echo "iptables：规则已存在"
      else
        { iptables -I INPUT 1 -s "$CENTER_IP" -p tcp --dport "$PORT" -j ACCEPT \
          && echo "iptables：已放行 $CENTER_IP -> $PORT/tcp（注意：重启后规则可能丢失；且本分支不保证默认拒绝，请自行确认其它来源无法访问）"; } \
          || echo "iptables 配置失败，请手动放行 $CENTER_IP -> $PORT/tcp"
      fi
    else
      echo "未检测到防火墙工具；请手动只允许 $CENTER_IP 访问 $PORT/tcp"
    fi
  fi
fi

echo "Agent 已安装：http://$HOST:$PORT/agent/health（防火墙仅放行中心 $CENTER_IP 访问）"
