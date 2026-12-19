"""全局测试配置：把 settings.json 重定向到临时目录，避免测试写仓库/部署目录。"""
import os
import tempfile

_TMP = tempfile.mkdtemp(prefix="imagehub-tests-")
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(_TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(_TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(_TMP, "output"))
os.makedirs(os.environ["IMAGEHUB_RUN"], exist_ok=True)
os.makedirs(os.environ["IMAGEHUB_OUTPUT"], exist_ok=True)

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _legacy_immediate_group_release_in_tests(monkeypatch):
    """既有用例聚焦释放正确性，默认沿用即时释放（0）；新空闲退租用例显式设 15。"""
    import app as imagehub
    monkeypatch.setattr(imagehub, "_GROUP_IDLE_RELEASE_S", 0.0)
    if hasattr(imagehub, "_TTS_RELEASED_TOMBSTONES"):
        monkeypatch.setattr(imagehub, "_TTS_RELEASED_TOMBSTONES", {})
