"""uvicorn 启动参数：有证书才启用 TLS。"""
import os


def build_uvicorn_cmd(python: str, port: int, cert: str | None,
                      key: str | None) -> list[str]:
    host = os.environ.get("IMAGEHUB_HOST", "0.0.0.0")
    if os.environ.get("IMAGEHUB_ROLE", "").strip().lower() == "node":
        host = "127.0.0.1"          # 节点角色强制回环，不信任单独的环境断言
    cmd = [python, "-m", "uvicorn", "app:app",
           "--host", host, "--port", str(port)]
    if cert and key and os.path.isfile(cert) and os.path.isfile(key):
        cmd += ["--ssl-certfile", cert, "--ssl-keyfile", key]
    return cmd
