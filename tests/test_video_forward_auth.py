"""中心 → 节点：网页会话经过视频接口时的身份转发与信任边界。

问题背景（2026-12-13）：网页会话在中心提交 /api/video/generations 时，
中心鉴权通过后转发会剥掉 Cookie；节点 _node_gate 只校验 X-Node-Token，
不恢复网页 session，导致节点 _api_authed 返回 401「需要登录或 API Key」。

加固约定：
- 身份 payload（Base64URL JSON，含 exp + 一次性 nonce）必须带独立
  HMAC-SHA256 签名头，密钥是专用环境变量 IMAGEHUB_IDENTITY_KEY；
  不复用 Agent Token / NODE_TOKEN，密钥缺失时 fail-closed；
- 节点先验 X-Node-Token，再验签名/过期/nonce；身份只写
  request.scope["forwarded_user"]（仅本请求），绝不写 session、不发 Set-Cookie；
- 中心剥离客户端自带的 payload/签名两个同名头；匿名 / 仅 API Key 不注入；
- 坏输入（坏 base64/JSON/缺字段/错签名/过期/重放）一律忽略，不 500。
"""
import base64
import hashlib
import hmac
import json
import os
import tempfile
import time
import unittest
from base64 import b64encode
from unittest import mock

from itsdangerous import TimestampSigner

TMP = tempfile.mkdtemp(prefix="imagehub-video-fauth-")
DB_FILE = os.path.join(TMP, "imagehub.db")
# 必须在 import app 前直接赋值（不能用 setdefault）：避免复用真实库，
# 也避免测试 API Key / 迁移写进仓库或部署目录。
os.environ["IMAGEHUB_DB"] = DB_FILE
os.environ["IMAGEHUB_THUMBS"] = os.path.join(TMP, "thumbs")
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))

import app as imagehub  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

_ORIG_DB_PATH = imagehub.DB_PATH
_ORIG_SCHEMA_READY = imagehub._schema_ready
# 若 app 已被其它测试模块先导入，强制切到本文件的独立库并重建 schema
if imagehub.DB_PATH != DB_FILE:
    imagehub.DB_PATH = DB_FILE
    imagehub._schema_ready = False


def teardown_module(module):
    """模块结束恢复全局 DB 路径与 schema 状态，避免影响后续测试模块。"""
    imagehub.DB_PATH = _ORIG_DB_PATH
    imagehub._schema_ready = _ORIG_SCHEMA_READY

SESSION_COOKIE = "imagehub_session"
AGENT_TOKEN = "agent-tok"          # 仅用于 X-Agent-Token / 负例；不是签名密钥
IDENTITY_KEY = "identity-test-key-0123456789abcdef-2026"  # 专用测试身份密钥


def _b64(obj):
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64raw(raw_bytes):
    return base64.urlsafe_b64encode(raw_bytes).decode("ascii").rstrip("=")


def _sign(payload, key=IDENTITY_KEY):
    return hmac.new(key.encode("utf-8"), payload.encode("ascii"),
                    hashlib.sha256).hexdigest()


def _signed_headers(user, key=IDENTITY_KEY, exp=None, nonce=None,
                    sign_key=None, tamper=None):
    """构造带签名的身份头；默认有效，便于各用例局部破坏。"""
    obj = dict(user)
    obj.setdefault("is_admin", False)
    obj["exp"] = int(time.time()) + 60 if exp is None else exp
    obj["nonce"] = nonce or ("nonce-" + os.urandom(8).hex())
    payload = _b64(obj)
    sig = _sign(payload, sign_key if sign_key is not None else key)
    if tamper:
        sig = tamper(sig)
    return {"X-Imagehub-User": payload,
            "X-Imagehub-User-Signature": sig}


def _session_cookie(user):
    data = b64encode(json.dumps({"user": user}).encode("utf-8"))
    return TimestampSigner(str(imagehub.SESSION_SECRET)).sign(data).decode()


class _FakeResponse:
    status = 200
    headers = {"Content-Type": "application/json"}

    def __init__(self, body=b'{"ok": true}'):
        self._buf = body

    def read(self, n=-1):
        if not self._buf:
            return b""
        if n is None or n < 0 or n >= len(self._buf):
            out, self._buf = self._buf, b""
            return out
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeOpener:
    def __init__(self):
        self.requests = []

    def open(self, req, timeout=None):
        self.requests.append(req)
        return _FakeResponse()


def _lower_headers(req):
    return {str(k).lower(): str(v) for k, v in req.headers.items()}


VIDEO_BODY = {"model": "tela", "prompt": "测试", "size": "640x480",
              "seconds": 1}


class CenterIdentityForwardTests(unittest.TestCase):
    """中心真实中间件：签名注入 + 客户端同名头剥离。"""

    KEY = "center-real-forward-key-20261213"

    def setUp(self):
        self.client = TestClient(imagehub.app)
        self.opener = _FakeOpener()
        self._seed_key()
        self.patches = [
            mock.patch.object(imagehub, "APP_ROLE", "center"),
            mock.patch.object(imagehub, "IDENTITY_KEY", IDENTITY_KEY),
            mock.patch.object(imagehub, "_forward_target",
                              lambda path: ("http://node-fake",
                                            AGENT_TOKEN, "srv-a")),
            mock.patch.object(imagehub, "_AGENT_OPENER", self.opener),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        conn = imagehub.db()
        conn.execute("DELETE FROM api_keys WHERE key_hash=?",
                     (imagehub._hash_key(self.KEY),))
        conn.commit()
        conn.close()

    def _seed_key(self):
        conn = imagehub.db()
        conn.execute("DELETE FROM api_keys WHERE key_hash=?",
                     (imagehub._hash_key(self.KEY),))
        conn.execute(
            "INSERT INTO api_keys(name,key_hash,role,enabled,created) "
            "VALUES(?,?,?,?,?)",
            ("vfauth-center-real", imagehub._hash_key(self.KEY), "user", 1,
             time.time()))
        conn.commit()
        conn.close()

    def test_session_user_forwarded_as_signed_identity(self):
        user = {"id": "42", "username": "alice",
                "display_name": "Alice", "is_admin": False}
        r = self.client.post("/api/video/generations", json=VIDEO_BODY,
                             cookies={SESSION_COOKIE: _session_cookie(user)})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(self.opener.requests), 1)
        hdrs = _lower_headers(self.opener.requests[0])
        # Cookie 不再转发
        self.assertNotIn("cookie", hdrs)
        payload = hdrs.get("x-imagehub-user")
        sig = hdrs.get("x-imagehub-user-signature")
        self.assertIsNotNone(payload, "中心应注入身份 payload")
        self.assertIsNotNone(sig, "中心应注入独立签名")
        self.assertEqual(sig, _sign(payload, IDENTITY_KEY))
        # 签名绝不能复用随请求发送的 Agent Token
        self.assertNotEqual(sig, _sign(payload, AGENT_TOKEN))
        pad = "=" * (-len(payload) % 4)
        decoded = json.loads(base64.urlsafe_b64decode(payload + pad))
        self.assertEqual(decoded["id"], "42")
        self.assertEqual(decoded["username"], "alice")
        self.assertEqual(decoded["display_name"], "Alice")
        self.assertIs(decoded["is_admin"], False)
        self.assertGreater(decoded["exp"], int(time.time()))
        self.assertTrue(decoded["nonce"])

    def test_client_spoofed_headers_stripped_without_session(self):
        spoof = _signed_headers({"id": "evil", "username": "evil",
                                 "is_admin": True})
        r = self.client.post("/api/video/generations", json=VIDEO_BODY,
                             headers=spoof)
        # 无会话 / 无 Key：仍应被中心鉴权拒绝，且不转发
        self.assertEqual(r.status_code, 401)
        self.assertEqual(self.opener.requests, [])

    def test_spoofed_headers_overridden_by_session(self):
        user = {"id": "42", "username": "alice",
                "display_name": "Alice", "is_admin": False}
        spoof = _signed_headers({"id": "evil", "username": "evil",
                                 "is_admin": True})
        r = self.client.post(
            "/api/video/generations", json=VIDEO_BODY,
            cookies={SESSION_COOKIE: _session_cookie(user)}, headers=spoof)
        self.assertEqual(r.status_code, 200)
        hdrs = _lower_headers(self.opener.requests[0])
        payload = hdrs["x-imagehub-user"]
        pad = "=" * (-len(payload) % 4)
        decoded = json.loads(base64.urlsafe_b64decode(payload + pad))
        self.assertEqual(decoded["id"], "42")
        self.assertNotEqual(decoded["id"], "evil")
        self.assertEqual(hdrs["x-imagehub-user-signature"],
                         _sign(payload, IDENTITY_KEY))
        # 签名绝不能复用随请求发送的 Agent Token
        self.assertNotEqual(hdrs["x-imagehub-user-signature"],
                            _sign(payload, AGENT_TOKEN))

    def test_client_gateway_dispatch_header_is_stripped(self):
        user = {"id": "42", "username": "alice", "is_admin": False}
        r = self.client.post(
            "/api/video/generations", json=VIDEO_BODY,
            cookies={SESSION_COOKIE: _session_cookie(user)},
            headers={"X-TTS-Gateway-Dispatched": "1",
                     "X-Node-Token": "client-forged-node-token"})
        self.assertEqual(r.status_code, 200)
        hdrs = _lower_headers(self.opener.requests[0])
        self.assertNotIn("x-tts-gateway-dispatched", hdrs)
        self.assertNotIn("x-node-token", hdrs)

    def test_missing_identity_key_fails_closed(self):
        # 专用密钥缺失：网页身份失败关闭，不注入 payload/签名；会话鉴权仍可用
        user = {"id": "42", "username": "alice", "is_admin": False}
        with mock.patch.object(imagehub, "IDENTITY_KEY", ""):
            r = self.client.post(
                "/api/video/generations", json=VIDEO_BODY,
                cookies={SESSION_COOKIE: _session_cookie(user)})
        self.assertEqual(r.status_code, 200)
        hdrs = _lower_headers(self.opener.requests[0])
        self.assertNotIn("x-imagehub-user", hdrs)
        self.assertNotIn("x-imagehub-user-signature", hdrs)

    def test_real_body_apikey_with_forged_headers_stripped(self):
        # 真实 API Key（body apikey）端到端：中心鉴权通过，但伪造身份头被剥离
        spoof = _signed_headers({"id": "evil", "username": "evil",
                                 "is_admin": True})
        r = self.client.post(
            "/api/video/generations", json=dict(VIDEO_BODY, apikey=self.KEY),
            headers=spoof)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(self.opener.requests), 1)
        hdrs = _lower_headers(self.opener.requests[0])
        self.assertNotIn("x-imagehub-user", hdrs)
        self.assertNotIn("x-imagehub-user-signature", hdrs)

    def test_real_bearer_key_with_forged_headers_stripped(self):
        # 真实 Bearer Key 端到端：同样不注入匿名身份，伪造头被剥离
        spoof = _signed_headers({"id": "evil", "username": "evil",
                                 "is_admin": True})
        headers = dict(spoof, Authorization="Bearer " + self.KEY)
        r = self.client.post("/api/video/generations", json=VIDEO_BODY,
                             headers=headers)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(self.opener.requests), 1)
        hdrs = _lower_headers(self.opener.requests[0])
        self.assertNotIn("x-imagehub-user", hdrs)
        self.assertNotIn("x-imagehub-user-signature", hdrs)

    def test_video_library_path_forwarded_with_signed_identity(self):
        # 浏览器视频库历史 /video/<file> 也必须经中心转发并携带签名身份
        user = {"id": "42", "username": "alice",
                "display_name": "Alice", "is_admin": False}
        r = self.client.get(
            "/video/demo.mp4",
            cookies={SESSION_COOKIE: _session_cookie(user)})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(self.opener.requests), 1)
        req = self.opener.requests[0]
        self.assertTrue(req.full_url.endswith("/video/demo.mp4"),
                        req.full_url)
        hdrs = _lower_headers(req)
        payload = hdrs.get("x-imagehub-user")
        sig = hdrs.get("x-imagehub-user-signature")
        self.assertIsNotNone(payload)
        self.assertEqual(sig, _sign(payload, IDENTITY_KEY))


class VideoLibraryPathTests(unittest.TestCase):
    """视频库历史路径纳入中心/节点转发白名单。"""

    def test_paths_include_video_library(self):
        self.assertIn("/video/", imagehub._FORWARD_PREFIXES)
        self.assertIn("/video/", imagehub._NODE_ALLOW_PREFIX)
        self.assertEqual(imagehub._path_domain("/video/demo.mp4"), "VID")
        self.assertTrue(imagehub._node_allowed("/video/demo.mp4"))


class NodeVideoLibraryTests(unittest.TestCase):
    """节点真实 /video/<file>：签名身份可读，匿名 401。"""

    def setUp(self):
        self.client = TestClient(imagehub.app)
        self.dir = tempfile.mkdtemp(prefix="imagehub-video-lib-")
        self._old_dir = imagehub.VIDEO_DIR
        imagehub.VIDEO_DIR = self.dir
        with open(os.path.join(self.dir, "demo.mp4"), "wb") as f:
            f.write(b"demo-video-bytes")
        with open(os.path.join(self.dir, "demo.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"file": "demo.mp4", "owner": "user:42",
                       "status": "completed", "url": "/video/demo.mp4"}, f)
        imagehub._FORWARD_NONCES.clear()
        imagehub._FORWARD_NONCES_BY_USER.clear()
        self.patches = [
            mock.patch.object(imagehub, "APP_ROLE", "node"),
            mock.patch.object(imagehub, "NODE_TOKEN", "node-token"),
            mock.patch.object(imagehub, "IDENTITY_KEY", IDENTITY_KEY),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        imagehub.VIDEO_DIR = self._old_dir
        imagehub._FORWARD_NONCES.clear()
        imagehub._FORWARD_NONCES_BY_USER.clear()

    def test_served_with_signed_identity(self):
        headers = dict(_signed_headers({"id": "42", "username": "alice"}))
        headers["X-Node-Token"] = "node-token"
        r = self.client.get("/video/demo.mp4", headers=headers)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.content, b"demo-video-bytes")
        self.assertIsNone(r.headers.get("set-cookie"))

    def test_without_identity_401(self):
        r = self.client.get("/video/demo.mp4",
                            headers={"X-Node-Token": "node-token"})
        self.assertEqual(r.status_code, 401)


class NodeIdentityTrustTests(unittest.TestCase):
    """节点真实 /api/video/generations：令牌 + 签名 + 过期 + 重放。"""

    KEY = "node-forward-key-20261213"
    ADMIN_KEY = "node-forward-admin-key-20261213"

    def setUp(self):
        self.client = TestClient(imagehub.app)
        self._seed_keys()
        imagehub._VIDEO_JOBS.clear()
        imagehub._FORWARD_NONCES.clear()
        imagehub._FORWARD_NONCES_BY_USER.clear()
        self.patches = [
            mock.patch.object(imagehub, "APP_ROLE", "node"),
            mock.patch.object(imagehub, "NODE_TOKEN", "node-token"),
            mock.patch.object(imagehub, "IDENTITY_KEY", IDENTITY_KEY),
            mock.patch.object(imagehub, "_model_enabled", lambda k: True),
            mock.patch.object(imagehub, "_model_ready", lambda k: True),
            mock.patch.object(imagehub, "_video_worker", lambda *a, **k: None),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        imagehub._VIDEO_JOBS.clear()
        imagehub._FORWARD_NONCES.clear()
        imagehub._FORWARD_NONCES_BY_USER.clear()
        conn = imagehub.db()
        conn.execute("DELETE FROM api_keys WHERE key_hash IN (?,?)",
                     (imagehub._hash_key(self.KEY),
                      imagehub._hash_key(self.ADMIN_KEY)))
        conn.commit()
        conn.close()

    def _seed_keys(self):
        conn = imagehub.db()
        for name, raw, role in (("vfauth-user", self.KEY, "user"),
                                ("vfauth-admin", self.ADMIN_KEY, "admin")):
            conn.execute("DELETE FROM api_keys WHERE key_hash=?",
                         (imagehub._hash_key(raw),))
            conn.execute(
                "INSERT INTO api_keys(name,key_hash,role,enabled,created) "
                "VALUES(?,?,?,?,?)",
                (name, imagehub._hash_key(raw), role, 1, time.time()))
        conn.commit()
        conn.close()

    def _post(self, headers=None, body=None, **kw):
        headers = dict(headers or {})
        headers.setdefault("X-Node-Token", "node-token")
        return self.client.post("/api/video/generations",
                                json=body or VIDEO_BODY, headers=headers, **kw)

    # ---- 正常路径 ----

    def test_valid_token_and_signature_creates_job(self):
        user = {"id": "42", "username": "alice",
                "display_name": "Alice", "is_admin": False}
        r = self._post(headers=_signed_headers(user))
        self.assertEqual(r.status_code, 200, r.text)
        job_id = r.json()["id"]
        self.assertEqual(imagehub._VIDEO_JOBS[job_id]["owner"], "user:42")

    def test_no_set_cookie_on_forwarded_identity(self):
        r = self._post(headers=_signed_headers({"id": "42", "username": "alice"}))
        self.assertEqual(r.status_code, 200)
        self.assertIsNone(r.headers.get("set-cookie"),
                          "转发身份不得写 session/Set-Cookie")

    def test_username_only_identity_preserved(self):
        r = self._post(headers=_signed_headers({"username": "bob"}))
        self.assertEqual(r.status_code, 200, r.text)
        job_id = r.json()["id"]
        self.assertEqual(imagehub._VIDEO_JOBS[job_id]["owner"], "user:bob")

    def test_admin_flag_preserved_for_cross_owner_read(self):
        other = {"id": "1", "model": "tela", "status": "queued",
                 "owner": "user:someone-else", "created": time.time()}
        imagehub._VIDEO_JOBS["otherjob"] = other
        admin_headers = dict(_signed_headers(
            {"id": "2", "username": "admin", "is_admin": True}))
        admin_headers["X-Node-Token"] = "node-token"
        r = self.client.get("/api/video/jobs/otherjob", headers=admin_headers)
        self.assertEqual(r.status_code, 200, r.text)

        plain_headers = dict(_signed_headers(
            {"id": "3", "username": "plain", "is_admin": False}))
        plain_headers["X-Node-Token"] = "node-token"
        r2 = self.client.get("/api/video/jobs/otherjob", headers=plain_headers)
        self.assertEqual(r2.status_code, 401)

    # ---- 签名 / 过期 / 重放 / 密钥隔离 ----

    def test_missing_signature_401(self):
        headers = _signed_headers({"id": "42", "username": "alice"})
        headers.pop("X-Imagehub-User-Signature")
        r = self._post(headers=headers)
        self.assertEqual(r.status_code, 401)
        self.assertEqual(imagehub._VIDEO_JOBS, {})

    def test_wrong_signature_401(self):
        r = self._post(headers=_signed_headers(
            {"id": "42", "username": "alice"},
            tamper=lambda s: ("0" * 64)))
        self.assertEqual(r.status_code, 401)
        self.assertEqual(imagehub._VIDEO_JOBS, {})

    def test_expired_identity_401(self):
        r = self._post(headers=_signed_headers(
            {"id": "42", "username": "alice"},
            exp=int(time.time()) - 10))
        self.assertEqual(r.status_code, 401)
        self.assertIsNone(r.headers.get("set-cookie"))

    def test_nonce_replay_rejected(self):
        headers = _signed_headers({"id": "42", "username": "alice"},
                                  nonce="replay-nonce-20261213")
        first = self._post(headers=headers)
        self.assertEqual(first.status_code, 200, first.text)
        second = self._post(headers=headers)
        self.assertEqual(second.status_code, 401)

    def test_agent_token_and_node_token_not_interchangeable(self):
        # 用 NODE_TOKEN 当 HMAC 密钥签出的身份头必须被拒
        r = self._post(headers=_signed_headers(
            {"id": "42", "username": "alice"}, sign_key="node-token"))
        self.assertEqual(r.status_code, 401)
        self.assertEqual(imagehub._VIDEO_JOBS, {})

    def test_agent_and_node_token_same_cannot_replace_identity_key(self):
        # 即使 Agent Token 与 Node Token 取相同值，也不能替代专用身份密钥
        shared = "shared-agent-node-token"
        headers = _signed_headers({"id": "42", "username": "alice"},
                                  sign_key=shared)
        headers["X-Node-Token"] = shared
        with mock.patch.object(imagehub, "NODE_TOKEN", shared):
            r = self.client.post("/api/video/generations", json=VIDEO_BODY,
                                 headers=headers)
        self.assertEqual(r.status_code, 401)
        self.assertEqual(imagehub._VIDEO_JOBS, {})

    def test_missing_identity_key_fails_closed(self):
        # 节点缺少专用密钥：即使签名本身正确也不恢复身份
        headers = _signed_headers({"id": "42", "username": "alice"})
        with mock.patch.object(imagehub, "IDENTITY_KEY", ""):
            r = self._post(headers=headers)
        self.assertEqual(r.status_code, 401)
        self.assertEqual(imagehub._VIDEO_JOBS, {})

    def test_wrong_node_token_401_and_identity_ignored(self):
        headers = _signed_headers({"id": "42", "username": "alice",
                                   "is_admin": True})
        headers["X-Node-Token"] = "wrong-token"
        r = self.client.post("/api/video/generations", json=VIDEO_BODY,
                             headers=headers)
        self.assertEqual(r.status_code, 401)
        self.assertEqual(r.json().get("error"), "unauthorized")
        self.assertEqual(imagehub._VIDEO_JOBS, {})

    # ---- 坏输入不 500 ----

    def test_bad_inputs_not_500(self):
        cases = []
        # 坏 base64，但签名本身有效 → 解码失败
        bad_payload = "!!!not-base64!!!"
        cases.append({"X-Imagehub-User": bad_payload,
                      "X-Imagehub-User-Signature": _sign(bad_payload)})
        # 非 JSON
        p = _b64raw(b"not-json")
        cases.append({"X-Imagehub-User": p,
                      "X-Imagehub-User-Signature": _sign(p)})
        # JSON 不是 dict
        p = _b64([1, 2, 3])
        cases.append({"X-Imagehub-User": p,
                      "X-Imagehub-User-Signature": _sign(p)})
        # 缺 exp
        p = _b64({"id": "42", "username": "a", "nonce": "nonce-12345678"})
        cases.append({"X-Imagehub-User": p,
                      "X-Imagehub-User-Signature": _sign(p)})
        # nonce 过短
        p = _b64({"id": "42", "username": "a", "is_admin": False,
                  "exp": int(time.time()) + 60, "nonce": "abc"})
        cases.append({"X-Imagehub-User": p,
                      "X-Imagehub-User-Signature": _sign(p)})
        # 超长 payload
        p = "A" * 5000
        cases.append({"X-Imagehub-User": p,
                      "X-Imagehub-User-Signature": _sign(p)})
        # 签名长度异常
        cases.append({"X-Imagehub-User": _b64({"id": "42"}),
                      "X-Imagehub-User-Signature": "abc"})
        for headers in cases:
            r = self._post(headers=headers)
            self.assertEqual(r.status_code, 401, f"{headers}: {r.text}")

    # ---- 既有鉴权路径不回归 ----

    def test_no_header_no_key_still_401(self):
        r = self._post()
        self.assertEqual(r.status_code, 401)

    def test_bearer_key_path_unchanged(self):
        r = self._post(headers={"Authorization": "Bearer " + self.KEY})
        self.assertEqual(r.status_code, 200, r.text)
        job_id = r.json()["id"]
        self.assertEqual(imagehub._VIDEO_JOBS[job_id]["owner"],
                         "key:" + imagehub._hash_key(self.KEY))

    def test_body_apikey_path_unchanged(self):
        body = dict(VIDEO_BODY, apikey=self.KEY)
        r = self._post(body=body)
        self.assertEqual(r.status_code, 200, r.text)

    def test_nonce_per_user_full_only_rejects_that_user(self):
        # 单用户满只拒绝该用户，其他 principal 不受影响
        with mock.patch.object(imagehub, "_FORWARD_NONCE_USER_MAX", 2), \
                mock.patch.object(imagehub, "_FORWARD_NONCE_GLOBAL_MAX", 10):
            imagehub._FORWARD_NONCES.clear()
            imagehub._FORWARD_NONCES_BY_USER.clear()
            a = _signed_headers({"id": "42", "username": "alice"},
                                nonce="peruser-a1")
            self.assertEqual(self._post(headers=a).status_code, 200)
            # 第二个不同 nonce（同用户）仍可
            a2 = _signed_headers({"id": "42", "username": "alice"},
                                 nonce="peruser-a2")
            self.assertEqual(self._post(headers=a2).status_code, 200)
            # 第三个（同用户）被拒
            a3 = _signed_headers({"id": "42", "username": "alice"},
                                 nonce="peruser-a3")
            self.assertEqual(self._post(headers=a3).status_code, 401)
            # 其他用户不受影响
            b = _signed_headers({"id": "43", "username": "bob"},
                                nonce="peruser-b1")
            self.assertEqual(self._post(headers=b).status_code, 200)

    def test_nonce_global_full_fail_closed_without_eviction(self):
        # 全局满：拒绝新请求，但绝不淘汰仍存活的 nonce
        with mock.patch.object(imagehub, "_FORWARD_NONCE_USER_MAX", 10), \
                mock.patch.object(imagehub, "_FORWARD_NONCE_GLOBAL_MAX", 2):
            imagehub._FORWARD_NONCES.clear()
            imagehub._FORWARD_NONCES_BY_USER.clear()
            a = _signed_headers({"id": "42", "username": "alice"},
                                nonce="global-a1")
            self.assertEqual(self._post(headers=a).status_code, 200)
            b = _signed_headers({"id": "43", "username": "bob"},
                                nonce="global-b1")
            self.assertEqual(self._post(headers=b).status_code, 200)
            c = _signed_headers({"id": "44", "username": "carol"},
                                nonce="global-c1")
            self.assertEqual(self._post(headers=c).status_code, 401)
            self.assertIn("global-a1", imagehub._FORWARD_NONCES)
            self.assertIn("global-b1", imagehub._FORWARD_NONCES)
            self.assertEqual(len(imagehub._FORWARD_NONCES), 2)


class NonceCapacityTests(unittest.TestCase):
    """nonce 按 principal 分桶 + 全局硬上限；绝不淘汰存活 nonce。"""

    def setUp(self):
        self._old = dict(imagehub._FORWARD_NONCES)
        self._old_user = {k: dict(v)
                          for k, v in imagehub._FORWARD_NONCES_BY_USER.items()}
        imagehub._FORWARD_NONCES.clear()
        imagehub._FORWARD_NONCES_BY_USER.clear()

    def tearDown(self):
        imagehub._FORWARD_NONCES.clear()
        imagehub._FORWARD_NONCES.update(self._old)
        imagehub._FORWARD_NONCES_BY_USER.clear()
        imagehub._FORWARD_NONCES_BY_USER.update(self._old_user)

    def test_per_user_limit_isolated(self):
        exp = int(time.time()) + 60
        with mock.patch.object(imagehub, "_FORWARD_NONCE_USER_MAX", 2), \
                mock.patch.object(imagehub, "_FORWARD_NONCE_GLOBAL_MAX", 10):
            self.assertTrue(imagehub._forward_nonce_accept("a1", exp, "id:1"))
            self.assertTrue(imagehub._forward_nonce_accept("a2", exp, "id:1"))
            self.assertFalse(imagehub._forward_nonce_accept("a3", exp, "id:1"))
            self.assertTrue(imagehub._forward_nonce_accept("b1", exp, "id:2"))
        self.assertEqual(set(imagehub._FORWARD_NONCES),
                         {"a1", "a2", "b1"})

    def test_global_limit_rejects_without_eviction(self):
        exp = int(time.time()) + 60
        with mock.patch.object(imagehub, "_FORWARD_NONCE_USER_MAX", 10), \
                mock.patch.object(imagehub, "_FORWARD_NONCE_GLOBAL_MAX", 2):
            self.assertTrue(imagehub._forward_nonce_accept("g1", exp, "id:1"))
            self.assertTrue(imagehub._forward_nonce_accept("g2", exp, "id:2"))
            self.assertFalse(imagehub._forward_nonce_accept("g3", exp, "id:3"))
        # 存活 nonce 不得被淘汰
        self.assertEqual(set(imagehub._FORWARD_NONCES), {"g1", "g2"})

    def test_prunes_expired_before_limit(self):
        now = int(time.time())
        with mock.patch.object(imagehub, "_FORWARD_NONCE_USER_MAX", 1), \
                mock.patch.object(imagehub, "_FORWARD_NONCE_GLOBAL_MAX", 10):
            imagehub._FORWARD_NONCES["old"] = now - 60
            imagehub._FORWARD_NONCES_BY_USER["id:1"] = {"old": now - 60}
            self.assertTrue(imagehub._forward_nonce_accept(
                "fresh", now + 60, "id:1"))
        self.assertNotIn("old", imagehub._FORWARD_NONCES)
        self.assertEqual(set(imagehub._FORWARD_NONCES), {"fresh"})

    def test_duplicate_still_rejected(self):
        exp = int(time.time()) + 60
        still_ok = imagehub._forward_nonce_accept("dup", exp, "id:1")
        self.assertTrue(still_ok)
        self.assertFalse(imagehub._forward_nonce_accept("dup", exp, "id:1"))
        self.assertFalse(imagehub._forward_nonce_accept("dup", exp, "id:2"))


class IdentityKeyConfigTests(unittest.TestCase):
    """专用身份密钥缺失时必须 fail-closed。"""

    def test_encode_requires_identity_key(self):
        self.assertEqual(imagehub._encode_forward_user({"id": "42"}, ""),
                         ("", ""))

    def test_decode_rejects_without_identity_key(self):
        headers = _signed_headers({"id": "42", "username": "alice"})
        self.assertIsNone(imagehub._decode_forward_user(
            headers["X-Imagehub-User"],
            headers["X-Imagehub-User-Signature"], ""))

    def test_encode_is_admin_requires_boolean_true(self):
        for value in ("true", 1, "1", None, [1]):
            payload, _sig = imagehub._encode_forward_user(
                {"id": "42", "is_admin": value}, IDENTITY_KEY)
            pad = "=" * (-len(payload) % 4)
            obj = json.loads(base64.urlsafe_b64decode(payload + pad))
            self.assertIs(obj["is_admin"], False, f"value={value!r}")

    def test_encode_skips_dict_and_list_fields(self):
        payload, _sig = imagehub._encode_forward_user(
            {"id": "42", "username": {"x": 1}, "display_name": ["x"],
             "is_admin": True}, IDENTITY_KEY)
        pad = "=" * (-len(payload) % 4)
        obj = json.loads(base64.urlsafe_b64decode(payload + pad))
        self.assertEqual(obj["id"], "42")
        self.assertNotIn("username", obj)
        self.assertNotIn("display_name", obj)
        self.assertIs(obj["is_admin"], True)

    def test_decode_rejects_non_base64_charset_even_with_valid_hmac(self):
        bad = "abc$def"
        self.assertIsNone(imagehub._decode_forward_user(
            bad, _sign(bad), IDENTITY_KEY))
        # 大写 hex 签名也不接受（中心固定输出小写）
        headers = _signed_headers({"id": "42", "username": "alice"})
        upper = headers["X-Imagehub-User-Signature"].upper()
        self.assertIsNone(imagehub._decode_forward_user(
            headers["X-Imagehub-User"], upper, IDENTITY_KEY))

    def _decode_custom(self, obj):
        payload = _b64(obj)
        return imagehub._decode_forward_user(
            payload, _sign(payload), IDENTITY_KEY)

    def test_exp_rejects_bad_types_and_out_of_range(self):
        now = int(time.time())
        for i, exp in enumerate(("9999999999", True, now + 120, now - 10)):
            obj = {"id": "42", "username": "alice", "is_admin": False,
                   "exp": exp,
                   "nonce": f"exp-bad-{i}-{os.urandom(6).hex()}"}
            self.assertIsNone(self._decode_custom(obj), f"exp={exp!r}")

    def test_exp_recent_past_within_skew_accepted(self):
        obj = {"id": "42", "username": "alice", "is_admin": False,
               "exp": int(time.time()) - 2,
               "nonce": "exp-ok-" + os.urandom(6).hex()}
        self.assertIsNotNone(self._decode_custom(obj))

    def test_gw_caller_uses_forwarded_user(self):
        from starlette.requests import Request
        req = Request({"type": "http", "method": "POST",
                       "path": "/api/tts/speak", "headers": [],
                       "query_string": b"", "session": {}})
        req.scope["forwarded_user"] = {
            "id": "42", "username": "alice", "display_name": "Alice",
            "is_admin": True}
        ident = imagehub._gw_caller(req)
        self.assertEqual(ident["name"], "alice")
        self.assertEqual(ident["role"], "admin")

    def test_db_isolated_from_real_library(self):
        self.assertEqual(os.path.abspath(imagehub.DB_PATH),
                         os.path.abspath(DB_FILE))

    def test_identity_key_is_dedicated_env_var(self):
        # 只读取专用变量；不依赖 Agent Token / Node Token
        src = open(imagehub.__file__, encoding="utf-8").read()
        self.assertIn('os.environ.get("IMAGEHUB_IDENTITY_KEY"', src)


if __name__ == "__main__":
    unittest.main()
