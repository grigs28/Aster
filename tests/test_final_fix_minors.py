"""Task 11 终审 Minor 修复聚焦测试。"""
import asyncio
import copy
import json
import os
import tempfile
import time

import pytest
from starlette.requests import Request

import app as imagehub
import cluster_objects


def test_multipart_rewrite_ignores_embedded_boundary_sequence():
    boundary = "bnd123"
    raw = (
        b"--bnd123\r\n"
        b'Content-Disposition: form-data; name="voice_id"\r\n\r\n'
        b"obj_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\r\n"
        b"--bnd123\r\n"
        b'Content-Disposition: form-data; name="file"; filename="x.wav"\r\n'
        b"Content-Type: audio/wav\r\n\r\n"
        b"BIN--bnd123-INSIDE-BODY\r\n"
        b"--bnd123--\r\n"
    )
    out = imagehub._forward_rewrite_multipart_voice_ids(
        raw, f"multipart/form-data; boundary={boundary}",
        {"obj_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa": "v_local"})
    assert out is not None
    assert b"\r\n\r\nv_local\r\n" in out
    assert b"BIN--bnd123-INSIDE-BODY" in out


def test_rewrite_exact_rejects_encoded_obj_id_even_when_not_required():
    old = "obj_" + "a" * 32
    encoded = "%6f" + old[1:]
    with pytest.raises(imagehub._ForwardRouteError) as ei:
        imagehub._forward_rewrite_exact(
            f"x={encoded}", old, "local", required=False)
    assert ei.value.status_code == 400


def test_viewer_accepts_x_api_key(monkeypatch):
    monkeypatch.setattr(imagehub, "_key_valid",
                        lambda k: (True, {"name": "u", "role": "user",
                                          "is_admin": False}))
    scope = {"type": "http", "method": "GET", "path": "/api/objects",
             "raw_path": b"/api/objects", "query_string": b"",
             "headers": [(b"x-api-key", b"k1")],
             "client": ("1.1.1.1", 1),
             "server": ("127.0.0.1", 5569), "session": {}}
    owner, admin = imagehub._cluster_objects_viewer(Request(scope, lambda: None))
    assert owner.startswith("key:") and admin is False


def test_trailing_slash_managed_route_explicit_400(monkeypatch):
    monkeypatch.setattr(imagehub, "APP_ROLE", "center")
    monkeypatch.setattr(imagehub, "_forward_principal",
                        lambda req, state=None: ("user:1", False))
    monkeypatch.setattr(imagehub, "_forward_single_domain_server",
                        lambda dom: "srv-a")
    scope = {"type": "http", "method": "POST", "path": "/api/compare/",
             "raw_path": b"/api/compare/", "query_string": b"",
             "headers": [], "client": ("1.1.1.1", 1),
             "server": ("127.0.0.1", 5569), "session": {}}
    req = Request(scope, lambda: None)
    with pytest.raises(imagehub._ForwardRouteError) as ei:
        asyncio.run(imagehub._forward_build_plan(
            req, "/api/compare/", "POST", None, {},
            request_id="r", attempt_id="a"))
    assert ei.value.status_code == 400
    assert ei.value.reason == "trailing_slash"


def test_asr_models_state_route_not_legacy_gated(monkeypatch):
    monkeypatch.setattr(imagehub, "APP_ROLE", "node")
    monkeypatch.setattr(imagehub, "_node_legacy_placement_blocked",
                        lambda dom: True)
    class _R:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def read(self, n=-1):
            return json.dumps({"ok": True, "models": {}}).encode()
    monkeypatch.setattr(imagehub.urllib.request, "urlopen",
                        lambda *a, **k: _R())
    scope = {"type": "http", "method": "GET", "path": "/api/asr/models",
             "raw_path": b"/api/asr/models", "query_string": b"",
             "headers": [], "client": ("1.1.1.1", 1),
             "server": ("127.0.0.1", 5569), "session": {}}
    out = imagehub.api_asr_models(Request(scope, lambda: None))
    assert out["ok"] is True


def test_resolve_input_servers_restricts_domain_and_kinds():
    tmp = tempfile.mkdtemp(prefix="minor-resolve-")
    old = imagehub.DB_PATH
    imagehub.DB_PATH = os.path.join(tmp, "x.db")
    imagehub._schema_ready = False
    imagehub._CLUSTER_OBJECTS_SCHEMA_KEY = None
    try:
        imagehub._ensure_schema()
        conn = imagehub.db()
        try:
            imagehub._cluster_objects_ensure_schema(conn)
            conn.execute(
                "INSERT INTO cluster_objects(object_id,server_id,domain,"
                "kind,local_id,local_path,owner,status,created_at,updated_at)"
                " VALUES(?,?,?,?,?,?,?,?,?,?)",
                ("obj_" + "a" * 32, "srv-a", "IMG", "image", "x.png",
                 "/image/x.png", "user:1", "done", 1.0, 1.0))
            conn.commit()
            oid = "obj_" + "a" * 32
            assert cluster_objects.resolve_input_servers(
                conn, {"object_id": oid}, viewer_owner="user:1",
                is_admin=False, domain="IMG", kinds=("image",)) == {"srv-a"}
            assert cluster_objects.resolve_input_servers(
                conn, {"object_id": oid}, viewer_owner="user:1",
                is_admin=False, domain="TTS", kinds=("image",)) == set()
            assert cluster_objects.resolve_input_servers(
                conn, {"object_id": oid}, viewer_owner="user:1",
                is_admin=False, domain="IMG", kinds=("voice",)) == set()
        finally:
            conn.close()
    finally:
        imagehub.DB_PATH = old
        imagehub._schema_ready = False
        imagehub._CLUSTER_OBJECTS_SCHEMA_KEY = None
