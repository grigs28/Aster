"""Task 11 FI3：节点白名单放行 /api/edit/model 与 /api/edit/ready。"""
from fastapi.testclient import TestClient

import app as imagehub


def test_node_whitelist_and_edit_state_routes(monkeypatch):
    assert imagehub._node_allowed("/api/edit/model")
    assert imagehub._node_allowed("/api/edit/ready")
    assert imagehub._forward_route_classify(
        "GET", "/api/edit/model") == {"mode": "state", "domain": "IMG"}
    assert imagehub._forward_route_classify(
        "GET", "/api/edit/ready") == {"mode": "state", "domain": "IMG"}
    old_role = imagehub.APP_ROLE
    old_tok = imagehub.NODE_TOKEN
    imagehub.APP_ROLE = "node"
    imagehub.NODE_TOKEN = "node-tok"
    try:
        c = TestClient(imagehub.app)
        # 无 token 仍 401；带 token 放行并返回状态 JSON
        assert c.get("/api/edit/model").status_code == 401
        r = c.get("/api/edit/model", headers={"X-Node-Token": "node-tok"})
        assert r.status_code == 200, r.text
        assert r.json()["key"] == "edit"
        r = c.get("/api/edit/ready", headers={"X-Node-Token": "node-tok"})
        assert r.status_code == 200 and "ready" in r.json()
    finally:
        imagehub.APP_ROLE = old_role
        imagehub.NODE_TOKEN = old_tok
