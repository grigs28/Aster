"""0.39.83 Task8：IMG/VID 结果按全局对象回源。

节点：placement 请求产出的 job/图片/缩略图/视频任务注册为全局对象；
      节点内部按 (domain, kind, local_id) 取内容/删除（节点令牌）。
中心：/api/objects/{id}/content、DELETE、batch-delete 按 server_id 回源原节点，
      owner 鉴权、错节点 404、非 IMG/VID 不放行。只用临时 SQLite 与假网络。
"""

import base64
import contextlib
import copy
import hashlib
import io
import json
import os
import tempfile
import time
import urllib.error
from unittest import mock

import pytest

TMP = tempfile.mkdtemp(prefix="imagehub-obj-origin-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))
os.environ.setdefault("IMAGEHUB_THUMBS", os.path.join(TMP, "thumbs"))
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))
os.makedirs(os.environ["IMAGEHUB_OUTPUT"], exist_ok=True)
os.makedirs(os.environ["IMAGEHUB_THUMBS"], exist_ok=True)

import app as imagehub  # noqa: E402
import cluster_objects  # noqa: E402
import placement  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from starlette.requests import Request  # noqa: E402

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGPgEpEDAABoAD1UCKP3AAAAAElFTkSuQmCC")


def _hash(k):
    return hashlib.sha256(k.encode()).hexdigest()


def _owner(key):
    return "key:" + _hash(key)


def _key_valid_factory(keys):
    def _key_valid(raw):
        raw = str(raw or "").strip()
        if raw in keys:
            return True, dict(keys[raw])
        return False, None
    return _key_valid


def _register_object(server_id, domain, kind, local_id, owner, local_path=None,
                     status="done"):
    def fn(conn):
        imagehub._cluster_objects_ensure_schema(conn)
        out = cluster_objects.register_objects(
            conn, server_id=server_id, domain=domain, owner=owner,
            objects=[{"kind": kind, "local_id": local_id,
                      "local_path": local_path, "status": status}],
            now=time.time())
        conn.commit()
        return out[0]
    return imagehub._cluster_objects_call(fn, write=True)


class _Upstream:
    """假的 urllib.urlopen：记录请求，返回预置响应。"""

    def __init__(self):
        self.requests = []
        self.responses = {}

    def set(self, method, path_prefix, status, body=b"", ctype=None,
            ctype_json=False):
        self.responses[(method, path_prefix)] = (status, body, ctype,
                                                 ctype_json)

    def open(self, req, timeout=None):
        return self(req, timeout)

    def __call__(self, req, timeout=None):
        method = req.get_method()
        url = req.full_url
        self.requests.append((method, url, dict(req.header_items())))
        for (m, prefix), resp in self.responses.items():
            if m == method and prefix in url:
                status, body, ctype, ctype_json = resp
                r = mock.Mock()
                r.status = status
                r.headers = {"Content-Type": "application/json" if ctype_json
                             else (ctype or "application/octet-stream")}
                rv = {"buf": body if isinstance(body, bytes) else bytes(body)}

                def _read(n=-1, _rv=rv):
                    if n is None or n < 0:
                        out, _rv["buf"] = _rv["buf"], b""
                        return out
                    out, _rv["buf"] = _rv["buf"][:n], _rv["buf"][n:]
                    return out

                r.read = _read
                r.__enter__ = lambda s: r
                r.__exit__ = lambda s, *a: False
                return r
        raise urllib.error.HTTPError(url, 404, "not found", {}, None)


@pytest.fixture(autouse=True)
def origin_env(monkeypatch):
    old_role = imagehub.APP_ROLE
    old_settings = copy.deepcopy(imagehub._settings)
    old_state = copy.deepcopy(imagehub._state)
    old_node_token = imagehub.NODE_TOKEN
    old_groups = copy.deepcopy(imagehub._IMG_GROUPS)
    old_svc_gpus = copy.deepcopy(imagehub._SERVICE_GPUS)
    old_svc_stop_gen = dict(getattr(imagehub, "_IMG_SVC_STOP_GEN", {}) or {})
    old_jobs = dict(imagehub._jobs)
    old_vjobs = dict(imagehub._VIDEO_JOBS)
    with imagehub._IMG_GROUPS_LOCK:
        events = list(imagehub._IMG_GROUP_STOP.values())
        for item in imagehub._IMG_GROUP_THREADS.values():
            if isinstance(item, dict):
                rs = item.get("release_stop")
                if rs is not None:
                    events.append(rs)
        for ev in events:
            try:
                ev.set()
            except Exception:
                pass
        imagehub._IMG_GROUP_STOP.clear()
        imagehub._IMG_GROUP_THREADS.clear()
    if hasattr(imagehub, "_IMG_SVC_STOP_GEN"):
        imagehub._IMG_SVC_STOP_GEN.clear()
    imagehub.APP_ROLE = "node"
    monkeypatch.setattr(imagehub, "_img_group_start_renewer", lambda e: None)
    monkeypatch.setattr(imagehub, "_tts_gpu_compute_apps", lambda: [])
    monkeypatch.setattr(imagehub, "_img_containers_stopped", lambda _c: True)

    def _sync_release_retry(entry):
        if isinstance(entry, dict):
            imagehub._img_group_release_current(entry["id"],
                                                int(entry.get("epoch") or 0))

    monkeypatch.setattr(imagehub, "_img_group_start_release_retry",
                        _sync_release_retry)
    imagehub._settings["servers"] = []
    monkeypatch.setattr(imagehub, "_agent_plain_tokens", lambda: {})
    yield
    imagehub.APP_ROLE = old_role
    imagehub.NODE_TOKEN = old_node_token   # 用例内 setattr 的由 monkeypatch 还原
    imagehub._settings.clear()
    imagehub._settings.update(old_settings)
    with imagehub._cond:
        imagehub._state.clear()
        imagehub._state.update(old_state)
    with imagehub._IMG_GROUPS_LOCK:
        events = list(imagehub._IMG_GROUP_STOP.values())
        for ev in events:
            try:
                ev.set()
            except Exception:
                pass
        imagehub._IMG_GROUP_STOP.clear()
        imagehub._IMG_GROUP_THREADS.clear()
        imagehub._IMG_GROUPS.clear()
        imagehub._IMG_GROUPS.update(old_groups)
    imagehub._SERVICE_GPUS.clear()
    imagehub._SERVICE_GPUS.update(old_svc_gpus)
    if hasattr(imagehub, "_IMG_SVC_STOP_GEN"):
        imagehub._IMG_SVC_STOP_GEN.clear()
        imagehub._IMG_SVC_STOP_GEN.update(old_svc_stop_gen)
    imagehub._jobs.clear()
    imagehub._jobs.update(old_jobs)
    with imagehub._VIDEO_JOBS_LOCK:
        imagehub._VIDEO_JOBS.clear()
        imagehub._VIDEO_JOBS.update(old_vjobs)
    imagehub._img_placement_tls_clear()
    # 清理本用例写入的对象/历史/文件（未触达对象路由时表可能尚未创建）
    conn = imagehub.db()
    try:
        for table in ("cluster_objects", "jobs"):
            try:
                conn.execute(f"DELETE FROM {table}")
            except Exception:
                pass
        conn.commit()
    finally:
        conn.close()
    for d in (imagehub.OUTPUT_DIR, imagehub.VIDEO_DIR, imagehub.THUMB_DIR):
        try:
            for fn in os.listdir(d):
                os.remove(os.path.join(d, fn))
        except OSError:
            pass


class _CenterObjects:
    """假中心：adopt 回显；register/report 记录并分配 obj id。"""

    def __init__(self, register_error=None):
        self.calls = []
        self.register_error = register_error
        self.seq = 0

    def __call__(self, path, payload, timeout=30):
        self.calls.append((path, copy.deepcopy(payload)))
        if path.endswith("/adopt"):
            return {"ok": True, "lease_id": "lease-img-a", "epoch": 1,
                    "server_id": "srv-img", "domain": payload["domain"],
                    "model": payload["model"], "group_id": payload["group_id"],
                    "gpus": list(payload["gpus"]), "workers": payload["workers"],
                    "mem_budget_mb": payload["mem_budget_mb"],
                    "expires_at": time.time() + 1800}
        if path.endswith("/release") or path.endswith("/renew"):
            return {"ok": True}
        if path.endswith("/objects/register"):
            if self.register_error is not None:
                raise self.register_error
            out = []
            for obj in payload.get("objects") or []:
                self.seq += 1
                oid = "obj_%032x" % self.seq
                out.append({"kind": obj["kind"], "local_id": obj["local_id"],
                            "object_id": oid,
                            "url": f"/api/objects/{oid}/content"})
            return {"ok": True, "objects": out}
        if path.endswith("/objects/report"):
            out = []
            for obj in payload.get("objects") or []:
                out.append(dict(obj))
            return {"ok": True, "objects": out}
        raise AssertionError(path)

    def registered(self):
        return [(p, b) for p, b in self.calls if p.endswith("/objects/register")]

    def reported(self):
        return [(p, b) for p, b in self.calls if p.endswith("/objects/report")]


def _headers(domain="IMG", model="zimage", gpus=(0,), placement_id="plc_o"):
    return {
        "X-Aster-Placement-Id": placement_id,
        "X-Aster-Request-Id": "req-" + placement_id,
        "X-Aster-Attempt-Id": "att-" + placement_id,
        "X-Aster-Model": model,
        "X-Aster-Group-Id": placement.make_group_id(domain, list(gpus)),
        "X-Aster-Gpus": json.dumps(list(gpus)), "X-Aster-Workers": "1",
        "X-Aster-Mem-Budget-Mb": "0",
    }


def _configure(monkeypatch, model="zimage", gpus=(0,)):
    img = dict(imagehub._settings.get("img_models") or {})
    img[model] = {"enabled": True, "gpus": list(gpus),
                  "workers_map": {str(g): 1 for g in gpus}, "workers": 1,
                  "cards": 1}
    monkeypatch.setitem(imagehub._settings, "img_models", img)
    monkeypatch.setitem(imagehub._settings, "local_domains",
                        {"IMG": True, "VID": True})
    monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)


def _placement_ctx(domain="IMG", model="zimage", gpus=(0,), center=None,
                   placement_id="plc_ctx"):
    """构造一个已 adopt 的上下文（不打中心，直接安装 entry）。"""
    meta = {"placement_id": placement_id, "model": model,
            "group_id": placement.make_group_id(domain, list(gpus)),
            "gpus": list(gpus), "workers": 1, "mem_budget_mb": 0}
    plan = {"svc": "zimage", "pool": False, "gpus": list(gpus), "slots": []}
    with imagehub._IMG_GROUPS_LOCK:
        imagehub._img_group_new_entry_locked(
            meta, domain, plan, "lease-img-a", 1, time.time() + 1800, users=1)
    return {"placement_id": placement_id, "request_id": "r", "attempt_id": "a",
            "domain": domain, "model": model, "group_id": meta["group_id"],
            "gpus": list(gpus), "workers": 1, "mem_budget_mb": 0,
            "lease_id": "lease-img-a", "epoch": 1, "expires_at": time.time() + 1800,
            "plan": plan, "handed_off": False}


# ---------------------------------------------------------------------------
# 节点：结果注册
# ---------------------------------------------------------------------------

def test_v1_generate_registers_job_image_thumbnail_and_returns_object_urls(
        monkeypatch):
    _configure(monkeypatch)
    center = _CenterObjects()
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    monkeypatch.setattr(imagehub, "_api_authed", lambda *_a, **_k: True)

    def run_model(model_key, *_a, **_k):
        name = "hub_zimage_abc.png"
        with open(os.path.join(imagehub.OUTPUT_DIR, name), "wb") as f:
            f.write(PNG)
        return {"model": model_key, "status": "ok", "image": name,
                "duration": 1.0, "size": "64x64", "seed": 1}

    monkeypatch.setattr(imagehub, "run_model", run_model)
    client = TestClient(imagehub.app)
    r = client.post("/v1/images/generations",
                    json={"prompt": "t", "model": "zimage",
                          "response_format": "url"},
                    headers=_headers())
    assert r.status_code == 200, r.text
    body = r.json()
    regs = center.registered()
    assert len(regs) == 1
    path, payload = regs[0]
    assert payload["placement_id"] == "plc_o"
    kinds = {(o["kind"], o["local_id"]) for o in payload["objects"]}
    jid = body["job_id"]
    conn = imagehub.db()
    db_ok = conn.execute("SELECT COUNT(*) FROM jobs WHERE id=?", (jid,)).fetchone()[0] > 0
    conn.close()
    assert ("job", jid) in kinds if db_ok else ("job", jid) not in kinds
    assert ("image", "hub_zimage_abc.png") in kinds
    assert ("thumbnail", "hub_zimage_abc.png") in kinds
    img_obj = next(o for o in payload["objects"] if o["kind"] == "image")
    assert img_obj["local_path"] == "/image/hub_zimage_abc.png"
    if db_ok:
        job_obj = next(o for o in payload["objects"] if o["kind"] == "job")
        assert job_obj["local_path"] == f"/api/jobs/{jid}"
    # 响应里的 URL 改为全局对象路径，并带 object_id
    assert body["data"][0]["url"] == "/api/objects/obj_%032x/content" % (
        [o["local_id"] for o in payload["objects"]].index("hub_zimage_abc.png") + 1)
    assert body["data"][0]["object_id"].startswith("obj_")
    assert body["objects"]["image"]["object_id"].startswith("obj_")
    if db_ok:
        assert body["objects"]["job"]["object_id"].startswith("obj_")


def test_legacy_generation_registers_nothing(monkeypatch):
    _configure(monkeypatch)
    center = _CenterObjects()
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    monkeypatch.setattr(imagehub, "_api_authed", lambda *_a, **_k: True)
    monkeypatch.setattr(imagehub, "run_model", lambda *_a, **_k: {
        "model": "zimage", "status": "ok", "image": "hub_zimage_legacy.png",
        "duration": 1.0, "size": "64x64", "seed": 1})
    with open(os.path.join(imagehub.OUTPUT_DIR, "hub_zimage_legacy.png"), "wb") as f:
        f.write(PNG)
    client = TestClient(imagehub.app)
    r = client.post("/v1/images/generations",
                    json={"prompt": "t", "model": "zimage",
                          "response_format": "url"})
    assert r.status_code == 200
    assert r.json()["data"][0]["url"] == "/image/hub_zimage_legacy.png"
    assert center.calls == []


def test_edit_placement_registers_job_image_thumbnail(monkeypatch):
    _configure(monkeypatch, "edit", (0,))
    monkeypatch.setitem(imagehub._settings, "backend", "direct")
    center = _CenterObjects()
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    monkeypatch.setattr(imagehub, "_api_authed", lambda *_a, **_k: True)
    monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)
    monkeypatch.setattr(imagehub, "_admit",
                        lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(imagehub, "_image_session",
                        lambda: contextlib.nullcontext())
    # 预置编辑 job 记录（真实 DB 落库才算可回源对象）
    conn = imagehub.db()
    conn.execute("DELETE FROM jobs WHERE id=?", ("jobedit00001",))
    conn.execute("INSERT INTO jobs(id,prompt,models,created,results,status) "
                 "VALUES (?,?,?,?,?,?)",
                 ("jobedit00001", "p", json.dumps(["edit"]), time.time(),
                  json.dumps([{"model": "edit", "status": "ok",
                               "image": "hub_edit_abc.png"}]), "done"))
    conn.commit()
    conn.close()
    img = "hub_edit_abc.png"
    with open(os.path.join(imagehub.OUTPUT_DIR, img), "wb") as f:
        f.write(PNG)

    seen_owner = []

    def fake_edit(req, with_job_id=False, owner=None):
        seen_owner.append(owner)
        out = {"status": "ok", "image": img, "duration": 0.5,
               "model": "Qwen-Image-Edit-2511"}
        if with_job_id:
            out["job_id"] = "jobedit00001"
        return out

    monkeypatch.setattr(imagehub, "_api_edit_impl", fake_edit)
    client = TestClient(imagehub.app)
    r = client.post("/api/edit", json={"prompt": "t", "image_b64": "eA=="},
                    headers=_headers(model="edit"))
    assert r.status_code == 200, r.text
    body = r.json()
    regs = center.registered()
    assert len(regs) == 1
    kinds = {(o["kind"], o["local_id"]) for o in regs[0][1]["objects"]}
    assert ("job", "jobedit00001") in kinds
    assert ("image", img) in kinds
    assert ("thumbnail", img) in kinds
    self_owner = seen_owner and seen_owner[0]
    assert isinstance(self_owner, str) and self_owner.startswith("user:")
    assert body["object_id"].startswith("obj_")
    assert body["url"] == body["objects"]["image"]["url"]
    assert body["url"].startswith("/api/objects/obj_")
    assert body["objects"]["job"]["object_id"].startswith("obj_")
    # legacy 无 placement 头：响应不变，不注册对象
    center.calls.clear()
    r2 = client.post("/api/edit", json={"prompt": "t", "image_b64": "eA=="})
    assert r2.status_code == 200
    assert center.calls == []
    assert "objects" not in r2.json() and "url" not in r2.json()
    assert r2.json()["image"] == img


def test_design_placement_registers_image_and_returns_object_url(monkeypatch):
    _configure(monkeypatch, "qwen", (0,))
    monkeypatch.setitem(imagehub._settings, "backend", "comfy")
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0])
    center = _CenterObjects()
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    monkeypatch.setattr(imagehub, "_api_authed", lambda *_a, **_k: True)
    monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)
    img = "hub_design_abc.png"
    monkeypatch.setattr(imagehub, "_design_generate",
                        lambda *_a, **_k: (img, 0.4))
    with open(os.path.join(imagehub.OUTPUT_DIR, img), "wb") as f:
        f.write(PNG)
    client = TestClient(imagehub.app)
    payload = {"prompt": "t", "control_image": "eA==",
               "control_type": "canny", "size": "64x64"}
    r = client.post("/v1/design/render", json=payload,
                    headers=_headers(model="qwen"))
    assert r.status_code == 200, r.text
    body = r.json()
    regs = center.registered()
    assert len(regs) == 1
    kinds = {(o["kind"], o["local_id"]) for o in regs[0][1]["objects"]}
    assert ("image", img) in kinds and ("thumbnail", img) in kinds
    assert body["url"].startswith("/api/objects/obj_")
    assert body["object_id"].startswith("obj_")
    assert body["objects"]["image"]["object_id"] == body["object_id"]
    # legacy 无 placement 头：响应不变，不注册对象
    center.calls.clear()
    r2 = client.post("/v1/design/render", json=payload)
    assert r2.status_code == 200
    assert center.calls == []
    assert r2.json()["url"] == f"/image/{img}"
    assert "objects" not in r2.json()


def test_video_submission_registers_task_before_return(monkeypatch):
    _configure(monkeypatch, "h3v")
    center = _CenterObjects()
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    monkeypatch.setattr(imagehub, "_api_authed", lambda *_a, **_k: True)
    monkeypatch.setattr(imagehub, "_api_key_user", lambda _r: None)
    monkeypatch.setattr(imagehub, "_video_worker", lambda *_a, **_k: None)
    client = TestClient(imagehub.app)
    r = client.post("/api/video/generations", json={"prompt": "t", "model": "tela"},
                    headers=_headers(domain="VID", model="h3v"))
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    regs = center.registered()
    assert len(regs) == 1
    payload = regs[0][1]
    kinds = {(o["kind"], o["local_id"], o["status"]) for o in payload["objects"]}
    assert ("task", jid, "queued") in kinds
    assert ("video", f"vid_{jid}.mp4", "queued") in kinds   # 网页调用默认入库
    assert r.json()["object_id"].startswith("obj_")
    with imagehub._VIDEO_JOBS_LOCK:
        imagehub._VIDEO_JOBS.pop(jid, None)
    imagehub._img_group_release_ref("lease-img-a")


def test_video_submission_fails_closed_when_registration_fails(monkeypatch):
    _configure(monkeypatch, "h3v")
    err = urllib.error.HTTPError("https://center/x", 410, "gone", {}, None)
    center = _CenterObjects(register_error=err)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    monkeypatch.setattr(imagehub, "_api_authed", lambda *_a, **_k: True)
    monkeypatch.setattr(imagehub, "_video_worker", lambda *_a, **_k: None)
    client = TestClient(imagehub.app, raise_server_exceptions=False)
    r = client.post("/api/video/generations", json={"prompt": "t", "model": "tela"},
                    headers=_headers(domain="VID", model="h3v"))
    # 内存 job 必须先持久化定位再返回成功：失败回滚租约引用，普通 503（非 not_admitted）
    assert r.status_code == 503
    assert r.json() != {"error": "not_admitted", "executed": False,
                        "placement_id": "plc_o"}
    assert "/api/cluster/lease/release" in [p for p, _ in center.calls]
    with imagehub._VIDEO_JOBS_LOCK:
        assert imagehub._VIDEO_JOBS == {}
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_video_completion_reports_status_without_placement(monkeypatch):
    ctx = _placement_ctx(domain="VID", model="h3v")
    jid = "abcdef123456"
    name = f"vid_{jid}.mp4"
    with open(os.path.join(imagehub.VIDEO_DIR, name), "wb") as f:
        f.write(b"MP4")
    with imagehub._VIDEO_JOBS_LOCK:
        imagehub._VIDEO_JOBS[jid] = {
            "id": jid, "model": "tela", "status": "completed", "progress": 100,
            "store": True, "prompt": "t", "size": "736x1024", "seconds": 3.0,
            "frames": None, "steps": 6, "audio": "generate", "seed": 1,
            "owner": _owner("k-u1"), "created": time.time(), "file": name,
            "url": f"/video/{name}", "duration": 1.0, "bytes": 3,
            "placement": ctx, "objects": {"task": "obj_" + "1" * 32,
                                           "video": "obj_" + "2" * 32}}
    center = _CenterObjects()
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    with imagehub._img_placement_scope(ctx):
        imagehub._video_placement_finish(jid)
    reports = center.reported()
    assert len(reports) == 1
    objs = reports[0][1]["objects"]
    by = {o["object_id"]: o for o in objs}
    assert by["obj_" + "1" * 32]["status"] == "completed"
    assert by["obj_" + "1" * 32]["local_path"] == f"/api/video/jobs/{jid}"
    assert by["obj_" + "2" * 32]["status"] == "completed"
    assert by["obj_" + "2" * 32]["local_path"] == f"/video/{name}"


# ---------------------------------------------------------------------------
# 节点：内部取内容/删除（节点令牌）
# ---------------------------------------------------------------------------

def _node_client(monkeypatch):
    monkeypatch.setattr(imagehub, "NODE_TOKEN", "node-token")
    return TestClient(imagehub.app)


def _seed_local_objects(monkeypatch):
    jid = "job000000001"
    img = "hub_zimage_local.png"
    with open(os.path.join(imagehub.OUTPUT_DIR, img), "wb") as f:
        f.write(PNG)
    conn = imagehub.db()
    conn.execute("INSERT INTO jobs(id,prompt,models,created,results,status,project) "
                 "VALUES (?,?,?,?,?,?,?)",
                 (jid, "p", json.dumps(["zimage"]), time.time(),
                  json.dumps([{"model": "zimage", "status": "ok", "image": img}]),
                  "done", None))
    conn.commit()
    conn.close()
    return jid, img


def test_node_internal_content_image_thumb_job_task_video(monkeypatch):
    jid, img = _seed_local_objects(monkeypatch)
    vid_jid = "vjob00000001"
    vid = f"vid_{vid_jid}.mp4"
    with open(os.path.join(imagehub.VIDEO_DIR, vid), "wb") as f:
        f.write(b"MP4DATA")
    with imagehub._VIDEO_JOBS_LOCK:
        imagehub._VIDEO_JOBS[vid_jid] = {
            "id": vid_jid, "model": "tela", "status": "completed",
            "progress": 100, "store": True, "prompt": "t", "size": "1x1",
            "seconds": 3, "frames": None, "steps": 6, "audio": "generate",
            "seed": 1, "owner": "key:x", "created": time.time(), "file": vid,
            "url": f"/video/{vid}", "duration": 1, "bytes": 7, "tela": {}}
    c = _node_client(monkeypatch)
    h = {"X-Node-Token": "node-token"}
    r = c.get(f"/api/internal/objects/IMG/image/{img}", headers=h)
    assert r.status_code == 200 and r.content == PNG
    r = c.get(f"/api/internal/objects/IMG/thumbnail/{img}?w=64", headers=h)
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/")
    r = c.get(f"/api/internal/objects/IMG/job/{jid}", headers=h)
    assert r.status_code == 200 and r.json()["id"] == jid
    r = c.get(f"/api/internal/objects/VID/task/{vid_jid}", headers=h)
    assert r.status_code == 200 and r.json()["id"] == vid_jid
    r = c.get(f"/api/internal/objects/VID/video/{vid}", headers=h)
    assert r.status_code == 200 and r.content == b"MP4DATA"
    # 鉴权/不存在/非法
    assert c.get(f"/api/internal/objects/IMG/image/{img}").status_code == 401
    assert c.get("/api/internal/objects/IMG/image/nope.png",
                 headers=h).status_code == 404
    assert c.get("/api/internal/objects/IMG/image/..%2Fetc%2Fpasswd",
                 headers=h).status_code in (400, 404)
    assert c.get("/api/internal/objects/IMG/voice/x", headers=h).status_code in (
        400, 404)
    assert c.get("/api/internal/objects/TTS/wav/x", headers=h).status_code in (
        400, 404)


def test_node_internal_delete_job_image_task_video(monkeypatch):
    jid, img = _seed_local_objects(monkeypatch)
    thumb = imagehub._ensure_thumb(img, 64)
    assert thumb and os.path.isfile(thumb)
    vid_jid = "vjob00000002"
    vid = f"vid_{vid_jid}.mp4"
    with open(os.path.join(imagehub.VIDEO_DIR, vid), "wb") as f:
        f.write(b"MP4")
    with imagehub._VIDEO_JOBS_LOCK:
        imagehub._VIDEO_JOBS[vid_jid] = {"id": vid_jid, "status": "completed",
                                         "file": vid, "store": True}
    imagehub._video_write_meta({"id": vid_jid, "status": "completed",
                                "file": vid, "prompt": "t"})
    c = _node_client(monkeypatch)
    h = {"X-Node-Token": "node-token"}
    # 删除 job 连带图片与缩略图
    r = c.post("/api/internal/objects/delete", headers=h,
               json={"domain": "IMG", "kind": "job", "local_id": jid})
    assert r.status_code == 200 and r.json()["ok"] is True
    assert not os.path.isfile(os.path.join(imagehub.OUTPUT_DIR, img))
    assert not os.path.isfile(thumb)
    conn = imagehub.db()
    assert conn.execute("SELECT COUNT(*) FROM jobs WHERE id=?", (jid,)).fetchone()[0] == 0
    conn.close()
    assert c.post("/api/internal/objects/delete", headers=h,
                  json={"domain": "IMG", "kind": "job", "local_id": jid}
                  ).status_code == 404
    # 运行中的任务不能删
    with imagehub._VIDEO_JOBS_LOCK:
        imagehub._VIDEO_JOBS[vid_jid]["status"] = "running"
    assert c.post("/api/internal/objects/delete", headers=h,
                  json={"domain": "VID", "kind": "task", "local_id": vid_jid}
                  ).status_code == 409
    with imagehub._VIDEO_JOBS_LOCK:
        imagehub._VIDEO_JOBS[vid_jid]["status"] = "completed"
    r = c.post("/api/internal/objects/delete", headers=h,
               json={"domain": "VID", "kind": "video", "local_id": vid})
    assert r.status_code == 200
    assert not os.path.isfile(os.path.join(imagehub.VIDEO_DIR, vid))
    assert not os.path.isfile(imagehub._video_meta_path(vid))
    assert c.post("/api/internal/objects/delete", headers=h,
                  json={"domain": "VID", "kind": "video", "local_id": vid}
                  ).status_code == 404
    assert c.post("/api/internal/objects/delete",
                  json={"domain": "IMG", "kind": "job", "local_id": jid}
                  ).status_code == 401


# ---------------------------------------------------------------------------
# 中心：按全局对象与 server 回源
# ---------------------------------------------------------------------------

def _center_env(monkeypatch, tokens=None, servers=None):
    imagehub.APP_ROLE = "center"
    keys = {
        "k-u1": {"name": "u1", "role": "user", "is_admin": False},
        "k-u2": {"name": "u2", "role": "user", "is_admin": False},
        "k-admin": {"name": "admin", "role": "admin", "is_admin": True},
    }
    monkeypatch.setattr(imagehub, "_key_valid", _key_valid_factory(keys))
    monkeypatch.setattr(imagehub, "_api_key_user", lambda _r: None)
    monkeypatch.setattr(imagehub, "_request_user", lambda _r: {})
    monkeypatch.setattr(imagehub, "_agent_plain_tokens",
                        lambda: dict(tokens or {}))
    monkeypatch.setitem(imagehub._settings, "servers", servers or [])
    up = _Upstream()
    monkeypatch.setattr(imagehub, "_AGENT_OPENER", up)
    monkeypatch.setattr(imagehub.urllib.request, "urlopen", up)
    return up


def test_center_content_proxies_origin_server_with_owner_check(monkeypatch):
    up = _center_env(
        monkeypatch, tokens={"srv-b": "tok-b"},
        servers=[{"id": "srv-b", "address": "10.0.0.2", "agent_port": 5578,
                  "enabled": True,
                  "domains": {"IMG": {"enabled": True}, "VID": {"enabled": True}}}])
    obj = _register_object("srv-b", "IMG", "image", "hub_a.png", _owner("k-u1"))
    up.set("GET", "/agent/proxy/5569/api/internal/objects/IMG/image/hub_a.png",
           200, body=PNG, ctype="image/png")
    c = TestClient(imagehub.app)
    r = c.get(f"/api/objects/{obj['object_id']}/content",
              headers={"Authorization": "Bearer k-u1"})
    assert r.status_code == 200 and r.content == PNG
    assert r.headers["content-type"].startswith("image/png")
    method, url, headers = up.requests[-1]
    assert headers.get("X-agent-token") == "tok-b"
    assert url.startswith("http://10.0.0.2:5578/agent/proxy/5569/")
    # 越权 403、管理员可读、匿名 401、不存在 404
    assert c.get(f"/api/objects/{obj['object_id']}/content",
                 headers={"Authorization": "Bearer k-u2"}).status_code == 403
    assert c.get(f"/api/objects/{obj['object_id']}/content",
                 headers={"Authorization": "Bearer k-admin"}).status_code == 200
    assert c.get(f"/api/objects/{obj['object_id']}/content").status_code == 401
    assert c.get("/api/objects/obj_" + "f" * 32 + "/content",
                 headers={"Authorization": "Bearer k-admin"}).status_code == 404
    # 原节点没有该文件 → 404 透传
    up.set("GET", "/agent/proxy/5569/api/internal/objects/IMG/image/hub_a.png",
           404, body=b"", ctype_json=True)
    assert c.get(f"/api/objects/{obj['object_id']}/content",
                 headers={"Authorization": "Bearer k-u1"}).status_code == 404
    # 原节点不可达 → 502
    def boom(*_a, **_k):
        raise OSError("refused")
    monkeypatch.setattr(imagehub, "_AGENT_OPENER",
                        mock.Mock(open=boom))
    assert c.get(f"/api/objects/{obj['object_id']}/content",
                 headers={"Authorization": "Bearer k-u1"}).status_code == 502


def test_center_content_streams_video_over_old_512mib_header(monkeypatch):
    """0.40.23：对象内容回源不因 Content-Length 超过旧 512MiB 上限而 413。"""
    _center_env(monkeypatch, tokens={"srv-b": "tok-b"},
                servers=[{"id": "srv-b", "address": "10.0.0.2",
                          "agent_port": 5578, "enabled": True,
                          "domains": {"VID": {"enabled": True}}}])
    obj = _register_object("srv-b", "VID", "video", "vid_big.mp4",
                           _owner("k-u1"))
    payload = b"VIDEO-DATA" * 1024

    class _BigResp:
        status = 200
        headers = {"Content-Type": "video/mp4",
                   "Content-Length": str(len(payload))}

        def __init__(self):
            self.buf = bytearray(payload)
            self.closed = False

        def read(self, n=-1):
            assert isinstance(n, int) and 0 < n <= 2 * 1024 * 1024
            if not self.buf:
                return b""
            out = bytes(self.buf[:n])
            del self.buf[:n]
            return out

        def close(self):
            self.closed = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    resp = _BigResp()

    class _Opener:
        def open(self, req, timeout=None):
            return resp

    monkeypatch.setattr(imagehub, "_AGENT_OPENER", _Opener())
    c = TestClient(imagehub.app)
    r = c.get(f"/api/objects/{obj['object_id']}/content",
              headers={"Authorization": "Bearer k-u1"})
    assert r.status_code == 200, r.text
    assert r.content == payload
    assert r.headers.get("content-type", "").startswith("video/mp4")
    assert resp.closed is True


def test_center_content_streams_over_512mib_without_truncation(monkeypatch):
    """对象内容回源 >512MiB 全量流式，不因旧上限截断；短读报错。"""
    import asyncio

    _center_env(monkeypatch, tokens={"srv-b": "tok-b"},
                servers=[{"id": "srv-b", "address": "10.0.0.2",
                          "agent_port": 5578, "enabled": True,
                          "domains": {"VID": {"enabled": True}}}])
    obj = dict(_register_object("srv-b", "VID", "video", "vid_huge.mp4",
                                _owner("k-u1")))
    obj.update({"domain": "VID", "server_id": "srv-b"})
    total_bytes = 513 * 1024 * 1024
    chunk = b"V" * (1024 * 1024)

    class _HugeResp:
        status = 200
        headers = {"Content-Type": "video/mp4",
                   "Content-Length": str(total_bytes)}

        def __init__(self):
            self.left = total_bytes
            self.read_calls = 0
            self.closed = False

        def read(self, n=-1):
            assert isinstance(n, int) and 0 < n <= 2 * 1024 * 1024
            self.read_calls += 1
            if self.left <= 0:
                return b""
            take = min(int(n), self.left, len(chunk))
            self.left -= take
            return chunk[:take]

        def close(self):
            self.closed = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    resp_obj = _HugeResp()

    class _Opener:
        def open(self, req, timeout=None):
            return resp_obj

    monkeypatch.setattr(imagehub, "_AGENT_OPENER", _Opener())
    response = imagehub._center_object_content(obj)
    total = 0

    async def consume():
        nonlocal total
        async for c in response.body_iterator:
            total += len(c)

    asyncio.run(consume())
    assert total == total_bytes
    assert resp_obj.closed is True


def test_center_content_thumbnail_passes_width_and_local_server_serves_directly(
        monkeypatch):
    up = _center_env(monkeypatch, tokens={},
                     servers=[{"id": "local", "address": "127.0.0.1",
                               "enabled": True}])
    img = "hub_local.png"
    with open(os.path.join(imagehub.OUTPUT_DIR, img), "wb") as f:
        f.write(PNG)
    obj = _register_object("local", "IMG", "image", img, _owner("k-u1"))
    c = TestClient(imagehub.app)
    r = c.get(f"/api/objects/{obj['object_id']}/content",
              headers={"Authorization": "Bearer k-u1"})
    assert r.status_code == 200 and r.content == PNG
    assert up.requests == []          # 本机对象不经 Agent
    th = _register_object("local", "IMG", "thumbnail", img, _owner("k-u1"),
                          local_path=f"/thumb/{img}?w=160")
    r = c.get(f"/api/objects/{th['object_id']}/content",
              headers={"Authorization": "Bearer k-u1"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/jpeg")
    # 远端缩略图：宽度参数透传
    up2 = _center_env(monkeypatch, tokens={"srv-b": "tok-b"},
                      servers=[{"id": "srv-b", "address": "10.0.0.2",
                                "enabled": True}])
    th2 = _register_object("srv-b", "IMG", "thumbnail", "hub_a.png",
                           _owner("k-u1"))
    up2.set("GET", "/agent/proxy/5569/api/internal/objects/IMG/thumbnail/hub_a.png",
            200, body=b"JPG", ctype="image/jpeg")
    r = c.get(f"/api/objects/{th2['object_id']}/content?w=320",
              headers={"Authorization": "Bearer k-u1"})
    assert r.status_code == 200 and r.content == b"JPG"
    assert up2.requests[-1][1].endswith(
        "/api/internal/objects/IMG/thumbnail/hub_a.png?w=320")


def test_center_content_rejects_non_img_vid_and_unsupported_kinds(monkeypatch):
    _center_env(monkeypatch)
    tts = _register_object("srv-b", "TTS", "wav", "a.wav", _owner("k-u1"))
    c = TestClient(imagehub.app)
    r = c.get(f"/api/objects/{tts['object_id']}/content",
              headers={"Authorization": "Bearer k-admin"})
    assert r.status_code == 404
    up = _register_object("local", "IMG", "history", "x", _owner("k-u1"))
    assert c.get(f"/api/objects/{up['object_id']}/content",
                 headers={"Authorization": "Bearer k-admin"}).status_code == 404


def test_center_delete_goes_to_origin_then_removes_index(monkeypatch):
    up = _center_env(
        monkeypatch, tokens={"srv-b": "tok-b"},
        servers=[{"id": "srv-b", "address": "10.0.0.2", "enabled": True}])
    obj = _register_object("srv-b", "IMG", "job", "j1", _owner("k-u1"))
    up.set("POST", "/agent/proxy/5569/api/internal/objects/delete", 200,
           body=b'{"ok": true}', ctype_json=True)
    c = TestClient(imagehub.app)
    assert c.delete(f"/api/objects/{obj['object_id']}",
                    headers={"Authorization": "Bearer k-u2"}).status_code == 403
    r = c.delete(f"/api/objects/{obj['object_id']}",
                 headers={"Authorization": "Bearer k-u1"})
    assert r.status_code == 200 and r.json()["ok"] is True
    method, url, headers = up.requests[-1]
    assert method == "DELETE" or method == "POST"
    assert headers.get("X-agent-token") == "tok-b"
    assert c.get(f"/api/objects/{obj['object_id']}",
                 headers={"Authorization": "Bearer k-u1"}).status_code == 404
    # 原节点已无该对象（404）：视为已删除，索引一并清理
    obj2 = _register_object("srv-b", "IMG", "image", "hub_b.png", _owner("k-u1"))
    up.set("POST", "/agent/proxy/5569/api/internal/objects/delete", 404,
           body=b'{"detail": "not found"}', ctype_json=True)
    r = c.delete(f"/api/objects/{obj2['object_id']}",
                 headers={"Authorization": "Bearer k-u1"})
    assert r.status_code == 200
    # 原节点故障：不得只删索引
    obj3 = _register_object("srv-b", "IMG", "image", "hub_c.png", _owner("k-u1"))
    up.set("POST", "/agent/proxy/5569/api/internal/objects/delete", 503,
           body=b'{"detail": "busy"}', ctype_json=True)
    r = c.delete(f"/api/objects/{obj3['object_id']}",
                 headers={"Authorization": "Bearer k-u1"})
    assert r.status_code == 502
    assert c.get(f"/api/objects/{obj3['object_id']}",
                 headers={"Authorization": "Bearer k-u1"}).status_code == 200
    # 非 IMG/VID 仍 fail-closed 503
    tts = _register_object("srv-b", "TTS", "wav", "a.wav", _owner("k-u1"))
    assert c.delete(f"/api/objects/{tts['object_id']}",
                    headers={"Authorization": "Bearer k-u1"}).status_code == 503


def test_center_batch_delete_by_object_ids_mixed_servers_and_owners(monkeypatch):
    up = _center_env(
        monkeypatch, tokens={"srv-b": "tok-b"},
        servers=[{"id": "srv-b", "address": "10.0.0.2", "enabled": True}])
    jid, img = _seed_local_objects(monkeypatch)
    o_local = _register_object("local", "IMG", "job", jid, _owner("k-u1"))
    o_remote = _register_object("srv-b", "IMG", "image", "hub_r.png",
                                _owner("k-u1"))
    o_other = _register_object("srv-b", "IMG", "image", "hub_o.png",
                               _owner("k-u2"))
    up.set("POST", "/agent/proxy/5569/api/internal/objects/delete", 200,
           body=b'{"ok": true}', ctype_json=True)
    c = TestClient(imagehub.app)
    r = c.post("/api/objects/batch-delete",
               json={"object_ids": [o_local["object_id"],
                                    o_remote["object_id"],
                                    o_other["object_id"],
                                    "obj_" + "e" * 32]},
               headers={"Authorization": "Bearer k-u1"})
    assert r.status_code == 200
    body = r.json()
    assert body["deleted"] == 2 and body["failed"] == 2
    assert not os.path.isfile(os.path.join(imagehub.OUTPUT_DIR, img))
    conn = imagehub.db()
    assert conn.execute("SELECT COUNT(*) FROM jobs WHERE id=?", (jid,)).fetchone()[0] == 0
    conn.close()
    assert c.get(f"/api/objects/{o_other['object_id']}",
                 headers={"Authorization": "Bearer k-u2"}).status_code == 200
    # 输入校验
    assert c.post("/api/objects/batch-delete", json={"object_ids": []},
                  headers={"Authorization": "Bearer k-u1"}).status_code == 400
    assert c.post("/api/objects/batch-delete",
                  json={"object_ids": ["bad"]},
                  headers={"Authorization": "Bearer k-u1"}).status_code == 400
    assert c.post("/api/objects/batch-delete",
                  json={"object_ids": ["obj_" + "a" * 32]}).status_code == 401


# ---------------------------------------------------------------------------
# 审查 fix round 1：C3 Comfy edit 绑定释放 / I1 视频凭据不落盘 / I2 handoff 泄漏窗口
# ---------------------------------------------------------------------------

def test_edit_comfy_backend_binds_and_releases_group_lease(monkeypatch):
    """C3：/api/edit ComfyUI 后端 placement 必须绑定 comfy 组租约并可随停服释放。"""
    _configure(monkeypatch, "edit", (0,))
    monkeypatch.setitem(imagehub._settings, "backend", "comfy")
    monkeypatch.setattr(imagehub, "_comfy_visible_gpus", lambda: [0])
    comfy_state = {"running": True}

    def _comfy_running(timeout=2):
        return comfy_state["running"]

    monkeypatch.setattr(imagehub, "_comfy_running", _comfy_running)
    monkeypatch.setattr(imagehub, "ensure_comfy", lambda: True)
    monkeypatch.setattr(imagehub, "comfy_free", lambda: None)
    monkeypatch.setattr(imagehub, "_apply_comfy_devices", lambda *_a: None)
    monkeypatch.setattr(
        imagehub, "_submit_wait",
        lambda *_a, **_k: (True, ["hub_edit_comfy.png"], None, 0.1))
    monkeypatch.setattr(imagehub, "EDIT_NEEDS", [__file__])
    monkeypatch.setattr(imagehub, "COMFY_INPUT", os.path.join(TMP, "comfy_in"))
    monkeypatch.setattr(imagehub, "record_job", lambda *_a, **_k: "jobcomfy0001")
    monkeypatch.setattr(imagehub, "_job_row_exists", lambda _j: True)
    monkeypatch.setattr(imagehub, "_admit",
                        lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(imagehub, "_image_session",
                        lambda: contextlib.nullcontext())
    center = _CenterObjects()
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    monkeypatch.setattr(imagehub, "_api_authed", lambda *_a, **_k: True)
    monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)
    client = TestClient(imagehub.app)
    r = client.post("/api/edit",
                    json={"prompt": "t",
                          "image_b64": base64.b64encode(PNG).decode()},
                    headers=_headers(model="edit"))
    assert r.status_code == 200, r.text
    assert r.json().get("status") == "ok"
    entry = imagehub._img_group_snapshot("lease-img-a")
    assert entry is not None
    assert entry["resident"] is True
    assert entry["svc"] == "comfy"
    assert entry["never_bound"] is False
    assert entry["svc_gpus"] == [0]
    # 请求结束：驻留组保留，不按请求释放
    assert "/api/cluster/lease/release" not in [p for p, _b in center.calls]
    # 停 ComfyUI 后整组释放
    comfy_state["running"] = False
    imagehub._stop_comfy()
    assert "/api/cluster/lease/release" in [p for p, _b in center.calls]
    assert imagehub._img_group_snapshot("lease-img-a") is None


def test_video_placement_credentials_not_persisted_and_cleared_from_memory(
        monkeypatch):
    """I1：placement 凭据不写视频 sidecar，worker 结束后清理内存 job 的 placement。"""
    os.makedirs(imagehub.VIDEO_DIR, exist_ok=True)
    ctx = _placement_ctx(domain="VID", model="h3v")
    jid = "vidmeta00001"
    name = f"vid_{jid}.mp4"
    job = {
        "id": jid, "model": "tela", "status": "completed", "progress": 100,
        "store": True, "prompt": "t", "size": "736x1024", "seconds": 3,
        "frames": None, "steps": 6, "audio": "generate", "seed": 1,
        "owner": "key:x", "created": time.time(), "file": name,
        "url": f"/video/{name}", "duration": 1.0, "bytes": 3,
        "placement": copy.deepcopy(ctx),
        "objects": {"task": "obj_" + "1" * 32, "video": "obj_" + "2" * 32},
    }
    imagehub._video_write_meta(job)
    meta = imagehub._video_read_meta(name)
    assert "placement" not in meta
    assert meta["objects"] == job["objects"]
    # worker 真实执行路径结束清理内存 placement，保留 objects
    center = _CenterObjects()
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "svc_alive", lambda _k, timeout=2: False)
    with imagehub._VIDEO_JOBS_LOCK:
        imagehub._VIDEO_JOBS[jid] = copy.deepcopy(job)
    monkeypatch.setattr(
        imagehub, "_video_worker_dispatch",
        lambda jid_, _req, _vm: imagehub._video_set(jid_, status="completed"))
    imagehub._video_worker(jid, mock.Mock())
    with imagehub._VIDEO_JOBS_LOCK:
        mem = dict(imagehub._VIDEO_JOBS.get(jid) or {})
    assert mem
    assert "placement" not in mem
    assert mem["objects"] == job["objects"]
    # 对象状态上报仍按全局 ID 发出
    assert len(center.reported()) == 1


def test_video_handoff_exception_before_the_try_does_not_leak_lease(monkeypatch):
    """I2：handoff 后、进入 try 前抛异常不得泄漏租约引用。"""
    _configure(monkeypatch, "h3v")
    center = _CenterObjects()
    monkeypatch.setattr(imagehub, "_node_center_creds",
                        lambda: ("https://center", "agent-token"))
    monkeypatch.setattr(imagehub, "_center_lease_post", center)
    monkeypatch.setattr(imagehub, "_api_authed", lambda *_a, **_k: True)
    monkeypatch.setattr(imagehub, "_model_ready", lambda _k: True)
    monkeypatch.setattr(imagehub, "_video_worker", lambda *_a, **_k: None)

    def boom(*_a, **_k):
        raise RuntimeError("db down")

    monkeypatch.setattr(imagehub, "_api_key_user", boom)
    client = TestClient(imagehub.app, raise_server_exceptions=False)
    r = client.post("/api/video/generations",
                    json={"prompt": "t", "model": "tela"},
                    headers=_headers(domain="VID", model="h3v"))
    assert r.status_code == 500
    assert center.calls == []
    assert imagehub._IMG_GROUPS == {}
    with imagehub._VIDEO_JOBS_LOCK:
        assert imagehub._VIDEO_JOBS == {}
    assert imagehub._img_placement_current() is None


# ---------------------------------------------------------------------------
# 推送后安全审查修复：no-redirect opener 与私有缓存头
# ---------------------------------------------------------------------------

class _TrackBody:
    def __init__(self):
        self.reads = 0

    def read(self, *_a):
        self.reads += 1
        return b"redirect-body"

    def close(self):
        return None


def test_center_object_origin_refuses_redirect_for_content_and_delete(monkeypatch):
    """3xx（HTTPError）不得跟随：GET/POST 回源均 502，令牌不转发到 Location。"""
    up = _center_env(
        monkeypatch, tokens={"srv-b": "tok-b"},
        servers=[{"id": "srv-b", "address": "10.0.0.2", "agent_port": 5578,
                  "enabled": True}])
    reqs = []
    body = _TrackBody()

    class RedirectOpener:
        def open(self, req, timeout=None):
            reqs.append((req.get_method(), req.full_url,
                         dict(req.header_items())))
            raise urllib.error.HTTPError(
                req.full_url, 302, "Found",
                {"Location": "http://evil.invalid/steal"}, body)

    monkeypatch.setattr(imagehub, "_AGENT_OPENER", RedirectOpener())
    obj = _register_object("srv-b", "IMG", "image", "hub_redir.png",
                           _owner("k-u1"))
    c = TestClient(imagehub.app)
    r = c.get(f"/api/objects/{obj['object_id']}/content",
              headers={"Authorization": "Bearer k-u1"})
    assert r.status_code == 502
    r = c.delete(f"/api/objects/{obj['object_id']}",
                 headers={"Authorization": "Bearer k-u1"})
    assert r.status_code == 502
    assert len(reqs) == 2
    methods = [m for m, _u, _h in reqs]
    assert methods == ["GET", "POST"]
    for _m, url, headers in reqs:
        assert url.startswith(
            "http://10.0.0.2:5578/agent/proxy/5569/api/internal/objects/")
        assert headers.get("X-agent-token") == "tok-b"
        assert "evil.invalid" not in url
    assert body.reads == 0                    # 3xx 不读出响应体
    assert up.requests == []                  # 其它地址未收到任何请求
    # 删除失败保留中心索引
    assert c.get(f"/api/objects/{obj['object_id']}",
                 headers={"Authorization": "Bearer k-u1"}).status_code == 200


def test_center_object_origin_3xx_response_status_is_502_without_reading(
        monkeypatch):
    """假 opener 直接返回 3xx 响应（未抛 HTTPError）同样按 502 且不读体。"""
    up = _center_env(
        monkeypatch, tokens={"srv-b": "tok-b"},
        servers=[{"id": "srv-b", "address": "10.0.0.2", "agent_port": 5578,
                  "enabled": True}])
    reqs = []

    class Resp:
        status = 302
        headers = {"Location": "http://evil.invalid/steal",
                   "Content-Type": "text/html"}
        closed = False

        def read(self, *_a):
            raise AssertionError("must not read 3xx response body")

        def close(self):
            self.closed = True

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            self.closed = True
            return False

    resp = Resp()

    class Opener:
        def open(self, req, timeout=None):
            reqs.append((req.get_method(), req.full_url,
                         dict(req.header_items())))
            return resp

    monkeypatch.setattr(imagehub, "_AGENT_OPENER", Opener())
    obj = _register_object("srv-b", "IMG", "image", "hub_redir2.png",
                           _owner("k-u1"))
    c = TestClient(imagehub.app)
    assert c.get(f"/api/objects/{obj['object_id']}/content",
                 headers={"Authorization": "Bearer k-u1"}).status_code == 502
    assert c.delete(f"/api/objects/{obj['object_id']}",
                    headers={"Authorization": "Bearer k-u1"}).status_code == 502
    assert [m for m, _u, _h in reqs] == ["GET", "POST"]
    for _m, url, headers in reqs:
        assert "evil.invalid" not in url
        assert headers.get("X-agent-token") == "tok-b"
    assert resp.closed is True
    assert up.requests == []


def test_center_object_delete_origin_409_conflict_keeps_index(monkeypatch):
    up = _center_env(
        monkeypatch, tokens={"srv-b": "tok-b"},
        servers=[{"id": "srv-b", "address": "10.0.0.2", "enabled": True}])
    obj = _register_object("srv-b", "VID", "task", "running1", _owner("k-u1"))
    up.set("POST", "/agent/proxy/5569/api/internal/objects/delete", 409,
           body=b'{"detail":"busy"}', ctype_json=True)
    c = TestClient(imagehub.app)
    r = c.delete(f"/api/objects/{obj['object_id']}",
                 headers={"Authorization": "Bearer k-u1"})
    assert r.status_code == 409
    assert c.get(f"/api/objects/{obj['object_id']}",
                 headers={"Authorization": "Bearer k-u1"}).status_code == 200


def test_internal_object_content_cache_control_private_no_store(monkeypatch):
    """内部对象接口图片/缩略图响应不得使用 public 缓存头。"""
    _jid, img = _seed_local_objects(monkeypatch)
    c = _node_client(monkeypatch)
    h = {"X-Node-Token": "node-token"}
    for path in (f"/api/internal/objects/IMG/image/{img}",
                 f"/api/internal/objects/IMG/thumbnail/{img}?w=64"):
        r = c.get(path, headers=h)
        assert r.status_code == 200, (path, r.text)
        cc = r.headers.get("cache-control", "").lower()
        assert "private" in cc and "no-store" in cc, (path, cc)
        assert "public" not in cc
    # 中心本机对象内容响应同样使用 private, no-store
    up = _center_env(monkeypatch, tokens={},
                     servers=[{"id": "local", "address": "127.0.0.1",
                               "enabled": True}])
    obj = _register_object("local", "IMG", "image", img, _owner("k-u1"))
    r = TestClient(imagehub.app).get(
        f"/api/objects/{obj['object_id']}/content",
        headers={"Authorization": "Bearer k-u1"})
    assert r.status_code == 200
    cc = r.headers.get("cache-control", "").lower()
    assert "private" in cc and "no-store" in cc
    assert up.requests == []


# ---------------------------------------------------------------------------
# 推送后安全审查修复 round 2：流式/JSON 缓存头与旧视频 Agent 接口 no-redirect
# ---------------------------------------------------------------------------

def test_center_object_streaming_response_forces_private_no_store(monkeypatch):
    up = _center_env(
        monkeypatch, tokens={"srv-b": "tok-b"},
        servers=[{"id": "srv-b", "address": "10.0.0.2", "agent_port": 5578,
                  "enabled": True}])
    obj = _register_object("srv-b", "IMG", "image", "hub_stream.png",
                           _owner("k-u1"))

    class Resp:
        status = 200
        headers = {"Content-Type": "image/png",
                   "Cache-Control": "public, max-age=3600",
                   "Content-Length": str(len(PNG))}
        closed = False

        def __init__(self):
            self.buf = PNG

        def read(self, n=-1):
            if n is None or n < 0:
                out, self.buf = self.buf, b""
                return out
            out, self.buf = self.buf[:n], self.buf[n:]
            return out

        def close(self):
            self.closed = True

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            self.closed = True
            return False

    resp = Resp()

    class Opener:
        def open(self, req, timeout=None):
            return resp

    monkeypatch.setattr(imagehub, "_AGENT_OPENER", Opener())
    r = TestClient(imagehub.app).get(
        f"/api/objects/{obj['object_id']}/content",
        headers={"Authorization": "Bearer k-u1"})
    assert r.status_code == 200 and r.content == PNG
    assert r.headers.get("cache-control") == "private, no-store"
    assert "public" not in r.headers.get("cache-control", "")
    assert resp.closed is True
    assert up.requests == []


def test_internal_object_json_and_video_cache_control(monkeypatch):
    jid, img = _seed_local_objects(monkeypatch)
    vid_jid = "vjobcache01"
    vid = f"vid_{vid_jid}.mp4"
    with open(os.path.join(imagehub.VIDEO_DIR, vid), "wb") as f:
        f.write(b"MP4DATA")
    with imagehub._VIDEO_JOBS_LOCK:
        imagehub._VIDEO_JOBS[vid_jid] = {
            "id": vid_jid, "model": "tela", "status": "completed",
            "progress": 100, "store": True, "prompt": "t", "size": "1x1",
            "seconds": 3, "frames": None, "steps": 6, "audio": "generate",
            "seed": 1, "owner": "key:x", "created": time.time(), "file": vid,
            "url": f"/video/{vid}", "duration": 1, "bytes": 7, "tela": {}}
    c = _node_client(monkeypatch)
    h = {"X-Node-Token": "node-token"}
    for path in (f"/api/internal/objects/IMG/job/{jid}",
                 f"/api/internal/objects/VID/task/{vid_jid}",
                 f"/api/internal/objects/VID/video/{vid}"):
        r = c.get(path, headers=h)
        assert r.status_code == 200, (path, r.text)
        assert r.headers.get("cache-control") == "private, no-store", (
            path, r.headers.get("cache-control"))


def test_legacy_video_agent_endpoints_refuse_redirect_3xx(monkeypatch):
    up = _center_env(
        monkeypatch, tokens={"srv-b": "tok-b"},
        servers=[{"id": "srv-b", "address": "10.0.0.2", "agent_port": 5578,
                  "enabled": True,
                  "domains": {"VID": {"enabled": True}}}])
    monkeypatch.setenv("IMAGEHUB_ADMIN_TOKEN", "adm-token")
    reqs = []
    body = _TrackBody()

    class RedirectOpener:
        def open(self, req, timeout=None):
            reqs.append((req.get_method(), req.full_url,
                         dict(req.header_items())))
            raise urllib.error.HTTPError(
                req.full_url, 302, "Found",
                {"Location": "http://evil.invalid/video"}, body)

    monkeypatch.setattr(imagehub, "_AGENT_OPENER", RedirectOpener())
    adm = {"X-Admin-Token": "adm-token"}
    c = TestClient(imagehub.app)
    # 1) 单节点视频删除 helper：异常返回 False
    assert imagehub._server_video_delete_one("srv-b", "abc123") is False
    # 2) 批量 clear：异常记入 errors
    r = c.post("/api/servers/videos/clear", headers=adm)
    assert r.status_code == 200
    assert any("srv-b" in str(e) for e in r.json()["errors"])
    # 3) 视频文件 GET：3xx → 502
    r = c.get("/api/servers/srv-b/video/vid_abc.mp4", headers=adm)
    assert r.status_code == 502
    # 4) 中心→节点删除 POST：3xx → 502
    r = c.delete("/api/servers/srv-b/video/abc123", headers=adm)
    assert r.status_code == 502
    assert [m for m, _u, _h in reqs] == ["POST", "POST", "GET", "POST"]
    for _m, url, headers in reqs:
        assert url.startswith(
            "http://10.0.0.2:5578/agent/proxy/5569/api/internal/video/")
        assert "evil.invalid" not in url
        lower = {str(k).lower(): v for k, v in headers.items()}
        assert lower.get("x-agent-token") == "tok-b"
    assert body.reads == 0
    assert up.requests == []


def test_legacy_video_agent_endpoints_normal_200_regression(monkeypatch):
    up = _center_env(
        monkeypatch, tokens={"srv-b": "tok-b"},
        servers=[{"id": "srv-b", "address": "10.0.0.2", "agent_port": 5578,
                  "enabled": True,
                  "domains": {"VID": {"enabled": True}}}])
    monkeypatch.setenv("IMAGEHUB_ADMIN_TOKEN", "adm-token")
    up.set("POST", "/agent/proxy/5569/api/internal/video/delete/abc123", 200,
           body=b'{"ok": true}', ctype_json=True)
    up.set("POST", "/agent/proxy/5569/api/internal/video/clear", 200,
           body=b'{"ok": true, "removed": 2}', ctype_json=True)
    up.set("GET", "/agent/proxy/5569/api/internal/video/file/vid_abc.mp4", 200,
           body=b"MP4DATA", ctype="video/mp4")
    adm = {"X-Admin-Token": "adm-token"}
    c = TestClient(imagehub.app)
    assert imagehub._server_video_delete_one("srv-b", "abc123") is True
    r = c.post("/api/servers/videos/clear", headers=adm)
    assert r.status_code == 200
    assert r.json()["removed"] >= 2
    assert r.json()["errors"] == []
    r = c.get("/api/servers/srv-b/video/vid_abc.mp4", headers=adm)
    assert r.status_code == 200 and r.content == b"MP4DATA"
    assert r.headers["content-type"].startswith("video/mp4")
    assert r.headers.get("cache-control") == "private, no-store"
    r = c.delete("/api/servers/srv-b/video/abc123", headers=adm)
    assert r.status_code == 200 and r.json()["ok"] is True
    assert len(up.requests) >= 3
