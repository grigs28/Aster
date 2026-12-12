"""全局测试配置：把 settings.json 重定向到临时目录，避免测试写仓库/部署目录。"""
import os
import tempfile

_TMP = tempfile.mkdtemp(prefix="imagehub-tests-")
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(_TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(_TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(_TMP, "output"))
os.makedirs(os.environ["IMAGEHUB_RUN"], exist_ok=True)
os.makedirs(os.environ["IMAGEHUB_OUTPUT"], exist_ok=True)
