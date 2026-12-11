#!/usr/bin/env python3
"""ImageHub 每机 Agent（最小版，阶段 B 基础）。

只读：健康、GPU 能力、实时状态；不做加载/卸载/租约执行（后续阶段）。
鉴权：X-Agent-Token 或 Authorization: Bearer，与中心下发的 token 比对。

运行：
  IMAGEHUB_AGENT_TOKEN=xxx python3 agent.py --port 5578
"""
import argparse
import hmac
import json
import os
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

AGENT_VERSION = "0.1.0"
SCHEMA_VERSION = 1
TOKEN = os.environ.get("IMAGEHUB_AGENT_TOKEN", "").strip()
MANAGED_GPUS = os.environ.get("IMAGEHUB_AGENT_GPUS", "0,1")


def _gpus():
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return []
    rows = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            rows.append({"index": int(parts[0]), "name": parts[1],
                         "total_mb": int(parts[2]), "used_mb": int(parts[3]),
                         "util": int(parts[4])})
        except ValueError:
            continue
    return rows


def _managed():
    out = []
    for x in MANAGED_GPUS.split(","):
        x = x.strip()
        if x:
            try:
                out.append(int(x))
            except ValueError:
                pass
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "ImageHubAgent/" + AGENT_VERSION

    def _json(self, code, body):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _ok(self):
        if not TOKEN:
            return False
        got = (self.headers.get("X-Agent-Token")
               or self.headers.get("Authorization", "").replace("Bearer ", "")
               or "").strip()
        return hmac.compare_digest(got, TOKEN)

    def do_GET(self):
        if not self._ok():
            self._json(401, {"ok": False, "error": "unauthorized"})
            return
        p = self.path.split("?", 1)[0]
        if p == "/agent/health":
            self._json(200, {"ok": True, "version": AGENT_VERSION,
                             "schema": SCHEMA_VERSION})
        elif p == "/agent/capabilities":
            self._json(200, {"ok": True, "schema": SCHEMA_VERSION,
                             "managed_gpus": _managed(), "gpus": _gpus()})
        elif p == "/agent/status":
            self._json(200, {"ok": True, "schema": SCHEMA_VERSION,
                             "managed_gpus": _managed(), "gpus": _gpus(),
                             "resident": {}, "loading": []})
        else:
            self._json(404, {"ok": False, "error": "not found"})

    def log_message(self, fmt, *args):
        return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")   # 默认只监听本机；跨机由安装脚本指定内网 IP
    ap.add_argument("--port", type=int, default=5578)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"agent listening on {args.host}:{args.port} "
          f"schema={SCHEMA_VERSION}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
