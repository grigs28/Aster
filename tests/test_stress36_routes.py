"""3.6 压测路由搬家回归测试。"""
import logging
import os
import tempfile
import time
from unittest import mock

TMP = tempfile.mkdtemp(prefix="imagehub-stress36-")
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ["IMAGEHUB_ADMIN_TOKEN"] = "test-admin-token"

from fastapi import APIRouter  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import app as imagehub  # noqa: E402
import stress36  # noqa: E402

ADMIN = {"X-Admin-Token": "test-admin-token"}
ROUTES = {
    ("POST", "/api/stress36/start"),
    ("POST", "/api/stress36/stop"),
    ("GET", "/api/stress36/status"),
}
PATHS = {p for _, p in ROUTES}


def _route_keys(routes):
    out = set()
    for r in routes:
        path = getattr(r, "path", None)
        for method in getattr(r, "methods", ()) or ():
            if method in ("GET", "POST", "PUT", "PATCH", "DELETE"):
                out.add((method, path))
    return out


def test_build_router_exposes_three_routes():
    router = stress36.build_router(
        require_admin=lambda request: None,
        logger=logging.getLogger("test-stress36"))
    assert isinstance(router, APIRouter)
    assert ROUTES <= _route_keys(router.routes)


def test_app_routes_served_by_stress36_module():
    app_keys = _route_keys(imagehub.app.routes)
    assert ROUTES <= app_keys
    owners = {}
    for r in imagehub.app.routes:
        if getattr(r, "path", None) in PATHS:
            owners[r.path] = r.endpoint.__module__
    assert set(owners) == PATHS
    assert set(owners.values()) == {"stress36"}


def test_stress36_start_stop_require_admin():
    c = TestClient(imagehub.app)
    assert c.post("/api/stress36/start", json={}).status_code in (401, 403)
    assert c.post("/api/stress36/stop").status_code in (401, 403)
    # 状态接口沿用原行为：无需管理员
    assert c.get("/api/stress36/status").status_code == 200


def test_stress36_start_ok_and_response_shape():
    c = TestClient(imagehub.app)
    with mock.patch.object(stress36, "VLLM_CHAT", "http://127.0.0.1:1/x"), \
            mock.patch.object(stress36.urllib.request, "urlopen",
                              side_effect=OSError("mock")):
        r = c.post("/api/stress36/start", json={"conc": 1, "duration": 5},
                   headers=ADMIN)
        assert r.status_code == 200, r.text
        d = r.json()
        assert set(d) == {"ok", "running", "err", "start", "conc", "duration"}
        assert d["running"] is True
        assert d["conc"] == 1
        assert d["duration"] == 5
        assert d["start"] > 0

        st = c.get("/api/stress36/status")
        assert st.status_code == 200
        sd = st.json()
        assert set(sd) == {"ok", "running", "err", "start", "conc",
                           "duration", "elapsed"}
        assert sd["running"] is True
        assert sd["elapsed"] >= 0

        r2 = c.post("/api/stress36/stop", headers=ADMIN)
        assert r2.status_code == 200, r2.text
        d2 = r2.json()
        assert set(d2) == {"ok", "running", "err", "start", "conc", "duration"}
        assert d2["running"] is False
    for _ in range(40):
        if not c.get("/api/stress36/status").json()["running"]:
            break
        time.sleep(0.05)
