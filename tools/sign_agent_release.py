#!/usr/bin/env python3
"""用离线私钥签 Agent 发布清单与服务清单。

用法：
  sign_agent_release.py --agent agent.py --key ~/.aster-release.key \
      --out agent-release.json --services-out agent-services.json

- agent-release.json：Agent 自动更新用（agent_version|agent_sha256|ts）。
- agent-services.json：节点服务清单（决定 Agent 以 root 执行哪些 cmd），
  签名覆盖除 alg/ts/sha256/sig_rsa 外的全部字段：
  services-manifest|ts|sha256(canonical_json(manifest))。

私钥只应保存在开发/发布机，不放到中心。
"""
import argparse, base64, hashlib, json, re, subprocess, tempfile, time, os, sys

SIG_FIELDS = ("alg", "ts", "sha256", "sig_rsa")


def canon(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def sign(key, payload):
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(payload)
        p = f.name
    sigf = p + ".sig"
    try:
        subprocess.run(["openssl", "dgst", "-sha256", "-sign", key,
                        "-out", sigf, p], check=True)
        return base64.b64encode(open(sigf, "rb").read()).decode()
    finally:
        for x in (p, sigf):
            try:
                os.unlink(x)
            except OSError:
                pass


def load_services(a):
    if a.services_from:
        man = json.load(open(a.services_from, encoding="utf-8"))
    else:
        sys.path.insert(0, os.path.dirname(os.path.abspath(a.agent)))
        import app
        man = app._agent_service_manifest()
    if not isinstance(man, dict) or not isinstance(man.get("services"), dict):
        raise SystemExit("服务清单格式不合法：缺少 services")
    return {k: v for k, v in man.items() if k not in SIG_FIELDS}


ap = argparse.ArgumentParser()
ap.add_argument("--agent", default="agent.py")
ap.add_argument("--key", required=True)
ap.add_argument("--out", default="agent-release.json")
ap.add_argument("--services-from", default="",
                help="预先导出的服务清单 JSON；缺省从 app.py 生成")
ap.add_argument("--services-out", default="agent-services.json")
a = ap.parse_args()

data = open(a.agent, "rb").read()
sha = hashlib.sha256(data).hexdigest()
m = re.search(rb'AGENT_VERSION\s*=\s*"([^"]+)"', data)
ver = m.group(1).decode() if m else ""
if not ver or len(sha) != 64:
    raise SystemExit("无法从 agent.py 读取版本号")
ts = int(time.time())
out = {"agent_version": ver, "agent_sha256": sha, "ts": ts,
       "alg": "rsa-sha256",
       "sig_rsa": sign(a.key, f"{ver}|{sha}|{ts}".encode())}
json.dump(out, open(a.out, "w"), indent=1)
print("signed agent", ver, sha[:12], "->", a.out)

body = load_services(a)
msig = sign(a.key, f"services-manifest|{ts}|{hashlib.sha256(canon(body)).hexdigest()}".encode())
man = dict(body)
man.update({"alg": "rsa-sha256", "ts": ts,
            "sha256": hashlib.sha256(canon(body)).hexdigest(),
            "sig_rsa": msig})
json.dump(man, open(a.services_out, "w"), indent=1, ensure_ascii=False)
print("signed services", len(body["services"]), "entries ->", a.services_out)
