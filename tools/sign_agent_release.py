#!/usr/bin/env python3
"""用离线私钥签 Agent 发布清单。

用法：sign_agent_release.py --agent agent.py --key ~/.aster-release.key --out agent-release.json
私钥只应保存在开发/发布机，不放到中心。
"""
import argparse, base64, hashlib, json, re, subprocess, tempfile, time, os

ap = argparse.ArgumentParser()
ap.add_argument("--agent", default="agent.py")
ap.add_argument("--key", required=True)
ap.add_argument("--out", default="agent-release.json")
a = ap.parse_args()
data = open(a.agent, "rb").read()
sha = hashlib.sha256(data).hexdigest()
m = re.search(rb'AGENT_VERSION\s*=\s*"([^"]+)"', data)
ver = m.group(1).decode() if m else ""
ts = int(time.time())
payload = f"{ver}|{sha}|{ts}".encode()
with tempfile.NamedTemporaryFile(delete=False) as f:
    f.write(payload)
    p = f.name
sigf = p + ".sig"
try:
    subprocess.run(["openssl", "dgst", "-sha256", "-sign", a.key,
                    "-out", sigf, p], check=True)
    sig = base64.b64encode(open(sigf, "rb").read()).decode()
finally:
    for x in (p, sigf):
        try: os.unlink(x)
        except OSError: pass
out = {"agent_version": ver, "agent_sha256": sha, "ts": ts,
       "alg": "rsa-sha256", "sig_rsa": sig}
json.dump(out, open(a.out, "w"), indent=1)
print("signed", ver, sha[:12], "->", a.out)
