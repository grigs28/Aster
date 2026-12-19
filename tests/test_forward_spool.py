"""0.39.83 Task 5：有界请求暂存、可重放请求体与流式转发测试。

覆盖：
- 1 MiB 内存阈值、默认不设固定请求大小上限（显式正上限按实际字节 413）；
- 全局/域磁盘配额 429、磁盘故障 503 且不回退无界内存；
- 暂存目录 0700 / 文件 0600、清理、multipart/中文路径逐字节一致；
- 超时、取消、异常 finally 清理；可重放 ASGI receive 与文件型请求体；
- 本地 call_next 可重放；响应流式（不新增完整 r.read()）；
- 等待/接收期间不生成 nonce，实际发送前才签名，多次发送重新签名；
- 预鉴权在占用暂存资源之前完成；
- Task 5b：客户端 x-aster-* 受信头剥离、未鉴权暂存独立磁盘计量（全局/每域
  50%、每来源 IP 256MiB、校验成功后转已鉴权）、落盘 apikey 提取的线性扫描
  行为基准与总时限、32MiB 大 base64 JSON 的端到端性能回归。
"""
import asyncio
import base64
import contextlib
import hashlib
import hmac
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from types import SimpleNamespace
from unittest import mock

from itsdangerous import TimestampSigner

TMP = tempfile.mkdtemp(prefix="imagehub-forward-spool-")
DB_FILE = os.path.join(TMP, "imagehub.db")
os.environ["IMAGEHUB_DB"] = DB_FILE
os.environ["IMAGEHUB_THUMBS"] = os.path.join(TMP, "thumbs")
os.environ["IMAGEHUB_RUN"] = os.path.join(TMP, "run")
os.environ["IMAGEHUB_OUTPUT"] = os.path.join(TMP, "output")
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_ADMIN_TOKEN", "spool-admin-token")

import app as imagehub  # noqa: E402
from fastapi import Request  # noqa: E402
from fastapi.responses import Response, StreamingResponse  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

SESSION_COOKIE = "imagehub_session"
IDENTITY_KEY = "identity-test-key-0123456789abcdef-2026"


def _fs():
    import forward_spool
    return forward_spool


def _session_cookie(user):
    data = base64.b64encode(json.dumps({"user": user}).encode("utf-8"))
    return TimestampSigner(str(imagehub.SESSION_SECRET)).sign(data).decode()


def _make_request(path, method="POST", chunks=(), headers=None, session=None,
                  query_string=b"", client=None, raw_headers=None):
    """构造真实 Starlette Request；receive 每次返回一个分块并记录调用次数。

    ``raw_headers`` 给出 [(原始名字节, 值字节)] 时按原样放入 scope（保留头名
    大小写，模拟 ASGI 服务器透传）；否则沿用 ``headers`` 的小写化逻辑。
    """
    state = {"calls": 0}
    chunk_list = list(chunks)

    async def receive():
        if state["calls"] > len(chunk_list):
            return {"type": "http.disconnect"}
        idx = state["calls"]
        state["calls"] += 1
        if idx >= len(chunk_list):
            return {"type": "http.request", "body": b"", "more_body": False}
        return {
            "type": "http.request",
            "body": chunk_list[idx],
            "more_body": idx < len(chunk_list) - 1,
        }

    raw_path = path.encode("utf-8")
    if raw_headers is None:
        raw_headers = [(k.lower().encode("latin-1"),
                        str(v).encode("latin-1"))
                       for k, v in (headers or {}).items()]
    scope = {
        "type": "http", "asgi": {"version": "3.0"},
        "http_version": "1.1", "method": method,
        "scheme": "http", "path": path, "raw_path": raw_path,
        "query_string": query_string,
        "headers": list(raw_headers),
        "client": client or ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 5569),
        "session": session if session is not None else {},
    }
    return Request(scope, receive), state


def _make_slow_request(path, ip, started, release, first_chunk,
                       rest=b"", method="POST", headers=None, session=None,
                       after_release=None):
    """构造真实 Request：先产出 ``first_chunk`` 落盘/暂存，再阻塞到 release。

    ``after_release`` 可选：release 后先产出它，再产出 ``rest``。
    """
    async def receive():
        await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    scope = {
        "type": "http", "asgi": {"version": "3.0"},
        "http_version": "1.1", "method": method,
        "scheme": "http", "path": path, "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(k.lower().encode("latin-1"),
                     str(v).encode("latin-1"))
                    for k, v in (headers or {}).items()],
        "client": (ip, 50000),
        "server": ("127.0.0.1", 5569),
        "session": session if session is not None else {},
    }

    class _SlowRequest(Request):
        async def stream(self):
            if first_chunk:
                yield first_chunk
            started.set()
            await release.wait()
            if after_release is not None:
                yield after_release
            if rest:
                yield rest

    return _SlowRequest(scope, receive)


def _no_call_next(request):
    return (_ for _ in ()).throw(AssertionError("call_next should not run"))


# R4 性能回归上界：32MiB 大 base64 JSON + 合法 body apikey 经中心暂存、
# 提取并转发的端到端耗时。重构前（0fc66c1）实测约 2.0–2.4s（Xeon
# E5-2667 v4 / tmpfs），重构后实测约 0.05s；上界取重构后的约 20 倍以容忍
# 机器负载抖动，且远低于重构前。
_EXTRACT_32MIB_UPPER_S = 1.0


# ---- 落盘后流式 apikey 扫描器的行为基准语料（body 必须 >1MiB 才走流式路径） ----
_SCANNER_B64 = (b"iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAQAAAAAYl6AAAA"
                b"NUlEQVR42u3BMQEAAADCoPVPbQwf6AAAAAAAAAAAAAAAA")
_SCANNER_PAD_LEN = 1200 * 1024
_SCANNER_ESCAPES = (b'\\"', b"\\\\", b"\\n", b"\\u0041", b"\\/", b"\\t",
                    b"\\u00e9")


def _scan_pad(n=_SCANNER_PAD_LEN, esc_every=0):
    """确定性 base64 风格填充；esc_every>0 时每隔 esc_every 字节插入转义序列。"""
    out = bytearray()
    k = 0
    while len(out) < n:
        if esc_every and out and len(out) % esc_every == 0:
            out += _SCANNER_ESCAPES[k % len(_SCANNER_ESCAPES)]
            k += 1
        take = min(len(_SCANNER_B64), n - len(out))
        out += _SCANNER_B64[:take]
    return bytes(out)


def _scanner_corpus():
    """返回 [(名称, body, 是否合法 JSON)]，覆盖重复键、转义、嵌套、畸形 JSON
    与转义序列相对 64KiB 分块边界的相位。合法用例由 Python 对象经 json.dumps
    生成（PAD 占位符原样替换为大写填充），源码级转义序列只经 ``U`` 拼接，
    避免手写转义出错；标注合法的用例由测试用 json.loads 自检。body 均
    >1MiB（empty_body 除外）以走流式扫描路径。"""
    P = _scan_pad()
    E = _scan_pad(esc_every=97)
    E2 = _scan_pad(esc_every=1013)
    dense = _scan_pad(64 * 1024 * 17 + 7, esc_every=89)
    U = b"\\"            # JSON 源码里的单个反斜杠
    PAD = "__SCANNER_PAD__"

    def doc(obj, ascii_only=True):
        text = json.dumps(obj, ensure_ascii=ascii_only,
                          separators=(",", ":"))
        return text.encode("utf-8").replace(PAD.encode("ascii"), P)

    def big(**kv):
        obj = {"image": PAD}
        obj.update(kv)
        return doc(obj)

    big_open = b'{"image":"' + P + b'"'
    cases = [
        # ---- 合法 JSON ----
        ("key_after_big", big(model="qwen", apikey="k-end"), True),
        ("key_before_big", doc({"apikey": "k-first", "image": PAD}), True),
        ("dup_key_last_wins",
         b'{"apikey":"a","image":"' + P + b'","apikey":"b"}', True),
        ("dup_key_last_null",
         b'{"apikey":"a","image":"' + P + b'","apikey":null}', True),
        ("dup_key_last_number",
         b'{"apikey":"a","image":"' + P + b'","apikey":123}', True),
        ("dup_key_last_object",
         b'{"apikey":"a","image":"' + P + b'","apikey":{"k":"v"}}', True),
        ("dup_key_last_array",
         b'{"apikey":"a","image":"' + P + b'","apikey":["v"]}', True),
        ("dup_key_last_true",
         b'{"apikey":"a","image":"' + P + b'","apikey":true}', True),
        ("dup_key_last_empty",
         b'{"apikey":"a","image":"' + P + b'","apikey":""}', True),
        ("dup_after_overlong_value",
         b'{"apikey":"' + b"x" * 4200 + b'","image":"' + P + b'","apikey":"k"}',
         True),
        ("nested_key_ignored",
         big(meta={"apikey": "inner", "x": [1, {"apikey": "deep"}],
                   "y": '}","[{'}, apikey="top"), True),
        ("nested_only_no_top",
         big(a={"apikey": "deep"}, b=[[{"c": 1}]]), True),
        ("escaped_key_name",
         big_open + b',"' + U + b'u0061pikey":"escaped-key"}', True),
        ("key_with_escaped_quote",
         big(**{"api\"key": "x", "apikey": "k"}), True),
        ("key_with_backslash",
         big(**{"api\\key": "x", "apikey": "k"}), True),
        ("value_escapes",
         doc({"image": PAD, "apikey": 'escA"q\\b\n\t/é'}, ascii_only=False),
         True),
        ("value_unicode_escape", big(apikey="😀"), True),
        ("value_literal_backslash_u_text", big(apikey="\\u0041"), True),
        ("value_with_unicode_escape_brackets",
         big_open + b',"tags":["x","' + U + b'u007d","' + U + b'u005d'
         + b'{"],"apikey":"after-uesc"}', True),
        ("value_utf8_raw",
         doc({"image": PAD, "apikey": "密钥-ключ"}, ascii_only=False), True),
        ("utf8_key_before_apikey",
         doc({"image": PAD, "图片": "测试", "apikey": "k-utf8"},
             ascii_only=False), True),
        ("value_over_4096", big(apikey="x" * 4200), True),
        ("key_over_256",
         doc({"image": PAD, "k" * 300: "x", "apikey": "k"}), True),
        ("whitespace",
         b'  \n\t {\r\n"image" \t:"' + P + b'" ,\n"apikey" : "spaced" }\n ',
         True),
        ("ws_only_after_object", big(apikey="k") + b"   \n", True),
        ("many_small_pairs_before_apikey",
         b'{"image":"' + P + b'",'
         + b",".join(b'"k%d":%d' % (i, i) for i in range(2000))
         + b',"apikey":"after-many"}', True),
        ("value_array_with_escapes",
         big(tags=['a"b', '}]{', {"x": '["'}, "\\", ["]", "["], [], {},
                     1, True, None, -1.5e3], apikey="after-array"), True),
        ("value_object_with_strings",
         big(o={"s": '}",', "t": ["]"], "u": '{[\\"'}, apikey="after-object"),
         True),
        ("value_scalars",
         big(a=-1.5e10, b=False, c=None, d=0, e="}", apikey="after-scalars"),
         True),
        ("big_string_with_escapes_97",
         b'{"image":"' + E + b'","apikey":"esc97"}', True),
        ("big_string_with_escapes_1013",
         b'{"image":"' + E2 + b'","apikey":"esc1013"}', True),
        ("apikey_inside_escape_of_big_value",
         doc({"image": PAD + U.decode() + '"apikey' + U.decode() + '":'
              + U.decode() + '"fake' + U.decode() + '",',
              "apikey": "real"}), True),
        ("apikey_substring_keys",
         big(**{"xapikey": "a", "apikey2": "b", "APIKEY": "c",
                "apikey ": "d", "apikey": "real"}), True),
        ("empty_object", b'{"image":"' + P + b'"}', True),
        # ---- 畸形 JSON（既有语义：一律返回空串）或流式宽松语义 ----
        ("value_bad_unicode_escape",
         big_open + b',"apikey":"bad' + U + b'u00ZZ"}', False),
        ("value_unicode_escape_cut",
         big_open + b',"apikey":"k' + U + b'u12"}', False),
        ("value_backslash_cut", big_open + b',"apikey":"k' + U, False),
        ("truncated_after_value", big_open + b',"apikey":"k"', False),
        ("truncated_after_colon", big_open + b',"apikey":', False),
        ("truncated_in_value", big_open + b',"apikey":"unterminated', False),
        ("truncated_in_big_string", b'{"image":"' + P, False),
        ("truncated_in_escape", b'{"image":"' + P + U, False),
        ("truncated_in_nested_value", big_open + b',"o":{"s":"}","t":["',
         False),
        ("trailing_garbage_after_object",
         big_open + b',"apikey":"k"}extra', False),
        ("array_root", b'[{"image":"' + P + b'","apikey":"in-array"}]', False),
        ("string_root", b'"' + P + b'"', False),
        ("number_root", b"12" + P, False),
        ("bom_prefix", b"\xef\xbb\xbf" + big(apikey="k"), False),
        ("empty_body", b"", False),
        ("bare_key", big_open + b",apikey:\"bare\"}", False),
        ("missing_colon", big_open + b' "apikey":"nocolon"}', False),
        ("double_comma", big_open + b",,\"apikey\":\"k\"}", False),
        ("value_object_unbalanced", big_open + b',"o":{"s":"}","t":["}"],"apikey":"k"}', False),
        ("value_object_unclosed", big_open + b',"o":{"s":"}","apikey":"k"}', False),
        ("value_number_unterminated",
         big_open + b',"n":12' + b"3" * 70000, False),
        ("value_literal_spaces",
         big_open + b',"a":true false,"apikey":"k"}', False),
    ]
    # 转义序列相对 64KiB 分块边界的相位覆盖（前缀长度逐字节变化）
    for shift in range(0, 13):
        cases.append((
            "escape_phase_%02d" % shift,
            b'{"p":"' + b" " * shift + b'","image":"' + dense
            + b'","apikey":"phase-%d"}' % shift, True))
    return cases


# 流式扫描器行为基准：期望值由重构前实现（基线 0fc66c1）对上述语料实跑得出；
# R3 重写只允许改变扫描代价，不得改变任何一条结果。控制字符/反斜杠以 chr() 书写。
_SCANNER_BASELINE = {
    "apikey_inside_escape_of_big_value": 'real',
    "apikey_substring_keys": 'real',
    "array_root": '',
    "bare_key": '',
    "big_string_with_escapes_1013": 'esc1013',
    "big_string_with_escapes_97": 'esc97',
    "bom_prefix": '',
    "double_comma": 'k',
    "dup_after_overlong_value": 'k',
    "dup_key_last_array": '',
    "dup_key_last_empty": '',
    "dup_key_last_null": '',
    "dup_key_last_number": '',
    "dup_key_last_object": '',
    "dup_key_last_true": '',
    "dup_key_last_wins": 'b',
    "empty_body": '',
    "empty_object": '',
    "escape_phase_00": 'phase-0',
    "escape_phase_01": 'phase-1',
    "escape_phase_02": 'phase-2',
    "escape_phase_03": 'phase-3',
    "escape_phase_04": 'phase-4',
    "escape_phase_05": 'phase-5',
    "escape_phase_06": 'phase-6',
    "escape_phase_07": 'phase-7',
    "escape_phase_08": 'phase-8',
    "escape_phase_09": 'phase-9',
    "escape_phase_10": 'phase-10',
    "escape_phase_11": 'phase-11',
    "escape_phase_12": 'phase-12',
    "escaped_key_name": 'escaped-key',
    "key_after_big": 'k-end',
    "key_before_big": 'k-first',
    "key_over_256": '',
    "key_with_backslash": 'k',
    "key_with_escaped_quote": 'k',
    "many_small_pairs_before_apikey": 'after-many',
    "missing_colon": '',
    "nested_key_ignored": 'top',
    "nested_only_no_top": '',
    "number_root": '',
    "string_root": '',
    "trailing_garbage_after_object": 'k',
    "truncated_after_colon": '',
    "truncated_after_value": '',
    "truncated_in_big_string": '',
    "truncated_in_escape": '',
    "truncated_in_nested_value": '',
    "truncated_in_value": '',
    "utf8_key_before_apikey": 'k-utf8',
    "value_array_with_escapes": 'after-array',
    "value_backslash_cut": '',
    "value_bad_unicode_escape": '',
    "value_escapes": 'escA"q' + chr(92) + 'b' + chr(10) + chr(9) + '/é',
    "value_literal_backslash_u_text": chr(92) + 'u0041',
    "value_literal_spaces": '',
    "value_number_unterminated": '',
    "value_object_unbalanced": '',
    "value_object_unclosed": '',
    "value_object_with_strings": 'after-object',
    "value_over_4096": '',
    "value_scalars": 'after-scalars',
    "value_unicode_escape": '😀',
    "value_unicode_escape_cut": '',
    "value_utf8_raw": '密钥-ключ',
    "value_with_unicode_escape_brackets": 'after-uesc',
    "whitespace": 'spaced',
    "ws_only_after_object": 'k',
}


class _StreamResp:
    """兼容 urllib 响应的流式 fake：拒绝无参 read()（即完整缓冲）。"""

    def __init__(self, chunks=(), status=200, headers=None):
        self._chunks = [c for c in chunks]
        self.status = status
        self.headers = headers or {"Content-Type": "application/json"}
        self.read_calls = []
        self.closed = False

    def read(self, n=-1):
        assert isinstance(n, int) and n > 0, (
            "响应必须使用有界 read(size)，不能 r.read() 整体缓冲")
        self.read_calls.append(n)
        if not self._chunks:
            return b""
        raw = self._chunks.pop(0)
        if len(raw) <= n:
            return raw
        self._chunks.insert(0, raw[n:])
        return raw[:n]

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _Opener:
    def __init__(self, response=None, exc=None, on_open=None):
        self.response = response
        self.exc = exc
        self.on_open = on_open
        self.requests = []

    def open(self, req, timeout=None):
        self.requests.append(req)
        if self.on_open:
            self.on_open(req, timeout)
        if self.exc is not None:
            raise self.exc
        return self.response


class _CaptureOpener:
    """open 时即读出上游请求体：中心转发返回后 spool 已关闭，事后读为空。"""

    def __init__(self, chunks=(b'{"ok":true}',)):
        self.chunks = list(chunks)
        self.requests = []
        self.bodies = []

    def open(self, req, timeout=None):
        self.requests.append(req)
        self.bodies.append(_read_req_data(req))
        # 每个上游请求各自一份响应，避免前一个请求读空后被复用
        return _StreamResp(list(self.chunks))


def _read_req_data(req):
    data = req.data
    if data is None:
        return b""
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    if hasattr(data, "read"):
        out = bytearray()
        while True:
            b = data.read(65536)
            if not b:
                break
            out.extend(b)
        return bytes(out)
    return bytes(data)


async def _collect_response(resp):
    chunks = []
    if isinstance(resp, StreamingResponse):
        async for c in resp.body_iterator:
            chunks.append(c)
    else:
        chunks.append(getattr(resp, "body", b""))
    return b"".join(chunks)


def _make_slow_anon_request(path, ip, started, release, method="POST",
                            headers=None, session=None):
    """构造真实 Request，body 首个分块后阻塞在 asyncio.Event（慢 body）。"""
    async def receive():
        await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    scope = {
        "type": "http", "asgi": {"version": "3.0"},
        "http_version": "1.1", "method": method,
        "scheme": "http", "path": path, "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(k.lower().encode("latin-1"),
                     str(v).encode("latin-1"))
                    for k, v in (headers or {}).items()],
        "client": (ip, 50000),
        "server": ("127.0.0.1", 5569),
        "session": session if session is not None else {},
    }

    class _SlowRequest(Request):
        async def stream(self):
            started.set()
            yield b'{"prompt":"x"}'
            await release.wait()

    return _SlowRequest(scope, receive)


async def _wait_until(predicate, timeout=1.0, interval=0.005):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(interval)
    return bool(predicate())


class _SeedKeyMixin:
    KEY = "spool-test-api-key-20261217"

    def _seed_key(self):
        conn = imagehub.db()
        conn.execute("DELETE FROM api_keys WHERE key_hash=?",
                     (imagehub._hash_key(self.KEY),))
        conn.execute(
            "INSERT INTO api_keys(name,key_hash,role,enabled,created) "
            "VALUES(?,?,?,?,?)",
            ("spool-key", imagehub._hash_key(self.KEY), "user", 1,
             time.time()))
        conn.commit()
        conn.close()

    def _drop_key(self):
        conn = imagehub.db()
        conn.execute("DELETE FROM api_keys WHERE key_hash=?",
                     (imagehub._hash_key(self.KEY),))
        conn.commit()
        conn.close()


class SpoolUnitTests(unittest.TestCase):
    """forward_spool 纯单元行为。"""

    def setUp(self):
        self.fs = _fs()
        self.dir = tempfile.mkdtemp(prefix="imagehub-spool-unit-")

    def _budget(self, **kw):
        fs = self.fs
        defaults = dict(
            memory_budget=4 * fs.MIB,
            disk_budget=8 * fs.MIB,
            domain_disk_budget=4 * fs.MIB,
            min_free_bytes=0,
            spool_dir=self.dir,
        )
        defaults.update(kw)
        return fs.SpoolBudget(**defaults)

    @staticmethod
    async def _chunks_to_spool(fs, chunks, budget, domain="IMG", **kw):
        async def gen():
            for c in chunks:
                yield c
        return await fs.spool_stream(gen(), budget=budget, domain=domain, **kw)

    def test_constants_defaults(self):
        fs = self.fs
        self.assertEqual(fs.DEFAULT_MEMORY_THRESHOLD, 1 * fs.MIB)
        # 0.40.23：GB 级传输不设固定单请求/磁盘配额上限，由 min_free 约束
        self.assertEqual(fs.DEFAULT_MAX_BYTES, 0)
        self.assertEqual(fs.DEFAULT_MEMORY_BUDGET, 256 * fs.MIB)
        self.assertEqual(fs.DEFAULT_DISK_BUDGET, 0)
        self.assertEqual(fs.DEFAULT_DOMAIN_DISK_BUDGET, 0)
        self.assertEqual(fs.DEFAULT_ANON_DISK_BUDGET, 4 * 1024 * fs.MIB)
        self.assertEqual(fs.DEFAULT_ANON_DOMAIN_DISK_BUDGET, 1024 * fs.MIB)
        budget = fs.SpoolBudget(spool_dir=self.dir, min_free_bytes=0)
        self.assertEqual(budget.max_request_bytes, 0)
        self.assertEqual(budget.anon_disk_budget, 4 * 1024 * fs.MIB)
        self.assertEqual(budget.anon_domain_disk_budget, 1024 * fs.MIB)

    def test_default_unlimited_accepts_over_64mib_and_disk_budget_zero(self):
        fs = self.fs
        budget = self._budget(
            memory_threshold=fs.MIB, max_request_bytes=0,
            disk_budget=0, domain_disk_budget=0,
            memory_budget=4 * fs.MIB, min_free_bytes=0)
        chunk = b"z" * fs.MIB

        async def gen():
            for _ in range(65):
                yield chunk

        async def run():
            sp = await fs.spool_stream(gen(), budget=budget, domain="OCR",
                                       content_length=str(65 * fs.MIB))
            try:
                self.assertTrue(sp.on_disk)
                self.assertEqual(sp.size, 65 * fs.MIB)
            finally:
                sp.close()
            self.assertEqual(budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

        asyncio.run(run())

    def test_body_timeout_is_per_chunk_idle_not_total_duration(self):
        fs = self.fs
        budget = self._budget(memory_threshold=fs.MIB,
                              max_request_bytes=0, disk_budget=0,
                              domain_disk_budget=0, min_free_bytes=0)

        async def slow_chunks():
            for i in range(6):
                await asyncio.sleep(0.01)
                yield bytes([65 + i]) * 1024

        async def run():
            sp = await fs.spool_stream(slow_chunks(), budget=budget,
                                       domain="IMG", timeout=0.03)
            try:
                self.assertEqual(sp.size, 6 * 1024)
                self.assertEqual(sp.read_all(), b"".join(
                    bytes([65 + i]) * 1024 for i in range(6)))
            finally:
                sp.close()
            self.assertEqual(os.listdir(self.dir), [])

        asyncio.run(run())

    def test_memory_threshold_1mib_and_disk_rollover(self):
        fs = self.fs
        budget = self._budget()

        async def run():
            exact = await self._chunks_to_spool(
                fs, [b"a" * (512 * 1024), b"b" * (512 * 1024)], budget)
            try:
                self.assertTrue(exact.in_memory)
                self.assertFalse(exact.on_disk)
                self.assertEqual(exact.size, fs.MIB)
                self.assertEqual(budget.memory_used, fs.MIB)
                self.assertEqual(budget.disk_used, 0)
            finally:
                exact.close()
            self.assertEqual(budget.memory_used, 0)

            over = await self._chunks_to_spool(
                fs, [b"a" * (512 * 1024), b"b" * (512 * 1024), b"c"], budget)
            try:
                self.assertTrue(over.on_disk)
                self.assertFalse(over.in_memory)
                self.assertEqual(over.size, fs.MIB + 1)
                self.assertEqual(budget.memory_used, 0)
                self.assertEqual(budget.disk_used, fs.MIB + 1)
                # 安全权限：目录 0700，文件 0600
                self.assertEqual(stat.S_IMODE(os.stat(self.dir).st_mode),
                                 0o700)
                names = os.listdir(self.dir)
                self.assertEqual(len(names), 1)
                fpath = os.path.join(self.dir, names[0])
                self.assertEqual(stat.S_IMODE(os.stat(fpath).st_mode),
                                 0o600)
                self.assertEqual(over.read_all(),
                                 b"a" * (512 * 1024)
                                 + b"b" * (512 * 1024) + b"c")
            finally:
                over.close()
            self.assertEqual(budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

        asyncio.run(run())

    def test_max_request_64mib_plus_one_is_413_actual_bytes(self):
        fs = self.fs
        budget = self._budget(memory_threshold=fs.DEFAULT_MEMORY_THRESHOLD,
                              max_request_bytes=64 * fs.MIB,
                              disk_budget=128 * fs.MIB,
                              domain_disk_budget=128 * fs.MIB)
        chunk = b"x" * fs.MIB

        async def gen():
            for _ in range(64):
                yield chunk
            yield b"y"

        async def run():
            with self.assertRaises(fs.SpoolTooLarge) as ei:
                sp = await fs.spool_stream(gen(), budget=budget, domain="IMG")
                sp.close()
            self.assertEqual(ei.exception.status_code, 413)
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

        asyncio.run(run())

    def test_content_length_precheck_and_actual_byte_count(self):
        fs = self.fs
        budget = self._budget(max_request_bytes=1024, memory_threshold=512)

        async def run():
            async def gen():
                yield b"abc"
            # 声明超过硬上限：读取前 413
            with self.assertRaises(fs.SpoolTooLarge) as ei:
                await fs.spool_stream(gen(), budget=budget, domain="IMG",
                                      content_length=1025)
            self.assertEqual(ei.exception.status_code, 413)
            self.assertEqual(budget.memory_used, 0)

            # 声明很小但实际超限：按实际字节 413
            async def gen2():
                yield b"a" * 600
                yield b"b" * 600
            with self.assertRaises(fs.SpoolTooLarge) as ei2:
                await fs.spool_stream(gen2(), budget=budget, domain="IMG",
                                      content_length=10)
            self.assertEqual(ei2.exception.status_code, 413)
            self.assertEqual(ei2.exception.received, 1200)
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)

            # 声明 1000 但实际 3：成功且 size 按实际
            sp = await fs.spool_stream(gen(), budget=budget, domain="IMG",
                                       content_length=1000)
            try:
                self.assertEqual(sp.size, 3)
                self.assertEqual(sp.read_all(), b"abc")
            finally:
                sp.close()

        asyncio.run(run())

    def test_global_and_domain_disk_quota_429(self):
        fs = self.fs
        budget = self._budget(memory_budget=0, memory_threshold=0,
                              disk_budget=100, domain_disk_budget=60)

        async def run():
            a = await self._chunks_to_spool(fs, [b"a" * 50], budget,
                                            domain="IMG")
            self.assertEqual(budget.disk_used, 50)
            with self.assertRaises(fs.SpoolQuotaExceeded) as ei:
                await self._chunks_to_spool(fs, [b"b" * 20], budget,
                                            domain="IMG")
            self.assertEqual(ei.exception.status_code, 429)
            self.assertEqual(budget.disk_used, 50)
            self.assertEqual(budget.domain_used("IMG"), 50)
            a.close()
            self.assertEqual(budget.disk_used, 0)

            b = await self._chunks_to_spool(fs, [b"b" * 40], budget,
                                            domain="VID")
            self.assertEqual(budget.disk_used, 40)
            with self.assertRaises(fs.SpoolQuotaExceeded) as ei2:
                await self._chunks_to_spool(fs, [b"c" * 70], budget,
                                            domain="TTS")
            self.assertEqual(ei2.exception.status_code, 429)
            b.close()
            self.assertEqual(budget.disk_used, 0)
            self.assertTrue(os.listdir(self.dir) == [])

        asyncio.run(run())

    def test_memory_budget_full_spills_to_disk_not_fail(self):
        fs = self.fs
        budget = self._budget(memory_budget=10, memory_threshold=1024,
                              disk_budget=fs.MIB)

        async def run():
            first = await self._chunks_to_spool(fs, [b"12345"], budget)
            self.assertTrue(first.in_memory)
            self.assertEqual(budget.memory_used, 5)
            second = await self._chunks_to_spool(fs, [b"abcdef"], budget)
            try:
                self.assertTrue(second.on_disk)
                self.assertEqual(budget.memory_used, 5)
                self.assertEqual(budget.disk_used, 6)
                self.assertEqual(second.read_all(), b"abcdef")
            finally:
                second.close()
                first.close()
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)

        asyncio.run(run())

    def test_disk_failure_503_no_memory_fallback(self):
        fs = self.fs
        # 目录路径其实是普通文件：无法创建目录/文件
        bad = os.path.join(self.dir, "not-a-dir")
        with open(bad, "w", encoding="utf-8") as f:
            f.write("x")
        budget = self._budget(spool_dir=bad, memory_threshold=4)

        async def run():
            with self.assertRaises(fs.SpoolStorageError) as ei:
                await self._chunks_to_spool(fs, [b"a" * 32], budget)
            self.assertEqual(ei.exception.status_code, 503)
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)

        asyncio.run(run())

        # 写文件 I/O 故障：503，且预留配额释放
        budget2 = self._budget(memory_threshold=4)
        with mock.patch.object(fs.tempfile, "mkstemp",
                               side_effect=OSError("disk io down")):
            async def run2():
                with self.assertRaises(fs.SpoolStorageError) as ei:
                    await self._chunks_to_spool(fs, [b"a" * 32], budget2)
                self.assertEqual(ei.exception.status_code, 503)
            asyncio.run(run2())
        self.assertEqual(budget2.memory_used, 0)
        self.assertEqual(budget2.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), ["not-a-dir"])

    def test_timeout_cancel_and_exception_finally_cleanup(self):
        fs = self.fs
        budget = self._budget(memory_threshold=4)

        async def slow_gen():
            yield b"12345678"
            await asyncio.Event().wait()

        async def run():
            with self.assertRaises(fs.SpoolTimeout) as ei:
                await fs.spool_stream(slow_gen(), budget=budget, domain="IMG",
                                      timeout=0.02)
            self.assertEqual(ei.exception.status_code, 408)
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

            # 取消
            async def cancel_gen():
                yield b"12345678"
                await asyncio.Event().wait()
            task = asyncio.create_task(
                fs.spool_stream(cancel_gen(), budget=budget, domain="IMG"))
            await asyncio.sleep(0.02)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

            # 流异常
            async def boom_gen():
                yield b"12345678"
                raise RuntimeError("upstream read failed")
            with self.assertRaises(RuntimeError):
                await fs.spool_stream(boom_gen(), budget=budget, domain="IMG")
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

        asyncio.run(run())

    def test_replay_asgi_receive_and_filelike_body_multipart_bytes(self):
        fs = self.fs
        budget = self._budget(memory_threshold=32)
        body = (b"--boundary\r\n"
                b'Content-Disposition: form-data; name="file"; '
                + 'filename="\xe4\xb8\xad\xe6\x96\x87.png"'.encode("latin-1")
                + b'\r\nContent-Type: image/png\r\n\r\n'
                + bytes(range(256)) * 4
                + b"\r\n--boundary--\r\n")

        async def run():
            sp = await self._chunks_to_spool(
                fs, [body[:17], body[17:901], body[901:]], budget)
            try:
                self.assertTrue(sp.on_disk)
                for _ in range(2):
                    receive = sp.make_receive(chunk_size=64)
                    got = bytearray()
                    while True:
                        msg = await receive()
                        if msg["type"] != "http.request":
                            break
                        got.extend(msg.get("body") or b"")
                        if not msg.get("more_body", False):
                            break
                    self.assertEqual(bytes(got), body)
                    self.assertEqual((await receive())["type"],
                                     "http.disconnect")

                data, closer = sp.make_request_data()
                try:
                    self.assertTrue(hasattr(data, "read"))
                    out = bytearray()
                    while True:
                        b = data.read(77)
                        if not b:
                            break
                        out.extend(b)
                    self.assertEqual(bytes(out), body)
                finally:
                    if closer:
                        closer()
                self.assertEqual(sp.read_all(), body)
            finally:
                sp.close()
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

        asyncio.run(run())

    def test_spool_request_uses_stream_and_content_length(self):
        fs = self.fs
        budget = self._budget(max_request_bytes=64, memory_threshold=32)
        req, state = _make_request(
            "/v1/images/generations", chunks=[b"a" * 30, b"b" * 30],
            headers={"Content-Length": "20"})

        async def run():
            sp = await fs.spool_request(req, budget=budget, domain="IMG")
            try:
                self.assertEqual(sp.size, 60)
                self.assertEqual(sp.read_all(), b"a" * 30 + b"b" * 30)
            finally:
                sp.close()
            self.assertEqual(state["calls"], 2)

            req2, state2 = _make_request(
                "/v1/images/generations", chunks=[b"x" * 10],
                headers={"Content-Length": "999"})
            with self.assertRaises(fs.SpoolTooLarge) as ei:
                await fs.spool_request(req2, budget=budget, domain="IMG")
            self.assertEqual(ei.exception.status_code, 413)
            self.assertEqual(state2["calls"], 0)
            self.assertEqual(budget.memory_used, 0)

        asyncio.run(run())

    def test_known_content_length_over_threshold_spills_from_first_chunk(self):
        fs = self.fs
        budget = self._budget(memory_threshold=64, disk_budget=fs.MIB)

        async def run():
            async def gen():
                yield b"abc"
            sp = await fs.spool_stream(gen(), budget=budget, domain="IMG",
                                       content_length=1024)
            try:
                self.assertTrue(sp.on_disk)
                self.assertEqual(budget.memory_used, 0)
                self.assertEqual(budget.disk_used, 3)
                self.assertEqual(sp.read_all(), b"abc")
            finally:
                sp.close()
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)

        asyncio.run(run())

    def test_existing_permissive_spool_dir_is_tightened_to_0700(self):
        fs = self.fs
        os.chmod(self.dir, 0o755)
        budget = self._budget(memory_threshold=4)
        self.assertEqual(stat.S_IMODE(os.stat(self.dir).st_mode), 0o755)

        async def run():
            sp = await self._chunks_to_spool(fs, [b"abcdefgh"], budget)
            try:
                self.assertEqual(stat.S_IMODE(os.stat(self.dir).st_mode),
                                 0o700)
            finally:
                sp.close()

        asyncio.run(run())

    def test_unwritable_existing_dir_fails_503(self):
        fs = self.fs
        os.chmod(self.dir, 0o500)
        budget = self._budget(memory_threshold=4)
        try:
            async def run():
                with self.assertRaises(fs.SpoolStorageError) as ei:
                    await self._chunks_to_spool(fs, [b"abcdefgh"], budget)
                self.assertEqual(ei.exception.status_code, 503)
                self.assertEqual(budget.memory_used, 0)
                self.assertEqual(budget.disk_used, 0)
            asyncio.run(run())
        finally:
            os.chmod(self.dir, 0o700)

    def test_budget_rejects_memory_threshold_above_max(self):
        fs = self.fs
        with self.assertRaises(ValueError):
            self._budget(memory_threshold=2048, max_request_bytes=1024)

    def test_all_memory_write_paths_enforce_max_bytes(self):
        fs = self.fs
        budget = self._budget(memory_threshold=fs.MIB,
                              max_request_bytes=fs.MIB)

        async def run():
            # 直接 RequestSpool 覆盖 memory_threshold > max_bytes 的旧漏口
            sp = fs.RequestSpool(budget, "IMG",
                                 memory_threshold=4096, max_bytes=1024)
            with self.assertRaises(fs.SpoolTooLarge) as ei:
                await sp.write(b"x" * 1025)
            self.assertEqual(ei.exception.status_code, 413)
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(sp.size, 0)
            sp.close()

            # spool_stream 同样先检查 max 再进内存快路径
            async def gen():
                yield b"y" * 1025
            with self.assertRaises(fs.SpoolTooLarge):
                await fs.spool_stream(gen(), budget=budget, domain="IMG",
                                      memory_threshold=4096,
                                      max_bytes=1024)
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)

        asyncio.run(run())

    def test_plain_dict_request_content_length_case_fallback(self):
        fs = self.fs
        budget = self._budget(max_request_bytes=50, memory_threshold=50)

        class _PlainReq:
            headers = {"Content-Length": "100"}

            async def stream(self):
                yield b"abc"

        async def run():
            with self.assertRaises(fs.SpoolTooLarge) as ei:
                await fs.spool_request(_PlainReq(), budget=budget,
                                       domain="IMG")
            self.assertEqual(ei.exception.status_code, 413)
            self.assertEqual(budget.memory_used, 0)

        asyncio.run(run())

    def test_close_does_not_block_on_slow_disk_write_lock(self):
        fs = self.fs
        budget = self._budget(memory_threshold=4, disk_budget=fs.MIB)

        class _SlowFile:
            def __init__(self, inner, started, release):
                self.inner = inner
                self.started = started
                self.release = release

            def write(self, data):
                self.started.set()
                self.release.wait(5)
                return self.inner.write(data)

            def flush(self):
                return self.inner.flush()

            def close(self):
                return self.inner.close()

        async def run():
            sp = await self._chunks_to_spool(fs, [b"12345678"], budget)
            started = threading.Event()
            release = threading.Event()
            sp._disk_fp = _SlowFile(sp._disk_fp, started, release)

            task = asyncio.create_task(sp.write(b"more"))
            for _ in range(200):
                if started.is_set():
                    break
                await asyncio.sleep(0.005)
            self.assertTrue(started.is_set())
            close_result = {}

            def do_close():
                t0 = time.monotonic()
                sp.close()
                close_result["elapsed"] = time.monotonic() - t0

            t = threading.Thread(target=do_close, daemon=True)
            t.start()
            t.join(0.3)
            blocked = t.is_alive()
            if blocked:
                release.set()
                t.join(2)
            self.assertFalse(blocked,
                             "spool.close 不得等待慢盘 I/O 锁")
            release.set()
            try:
                await asyncio.wait_for(task, 1.0)
            except fs.SpoolStorageError:
                pass
            for _ in range(200):
                if budget.memory_used == 0 and budget.disk_used == 0:
                    break
                await asyncio.sleep(0.005)
            self.assertEqual(budget.memory_used, 0)
            self.assertEqual(budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

        asyncio.run(run())

    def test_install_replay_receive_for_local_request(self):
        fs = self.fs
        budget = self._budget(memory_threshold=4)
        req, _ = _make_request("/api/compare", chunks=[b"abcd", b"efgh"])

        async def run():
            sp = await fs.spool_request(req, budget=budget, domain="IMG")
            try:
                fs.install_replay_receive(req, sp)
                self.assertEqual(await req.body(), b"abcdefgh")
            finally:
                sp.close()

        asyncio.run(run())

    # ================= Task 5b：未鉴权暂存独立计量（R2） =================
    def test_anon_disk_metering_defaults_half_and_per_ip_256mib(self):
        """R2a/R2b：未鉴权磁盘上限默认为对应预算的 50%，每 IP 默认 256MiB。"""
        fs = self.fs
        self.assertEqual(fs.ANON_DISK_RATIO, 0.5)
        self.assertEqual(fs.DEFAULT_ANON_IP_DISK_BUDGET, 256 * fs.MIB)
        budget = self._budget(disk_budget=8 * 1024 * fs.MIB,
                              domain_disk_budget=2 * 1024 * fs.MIB)
        self.assertEqual(budget.anon_disk_budget, 4 * 1024 * fs.MIB)
        self.assertEqual(budget.anon_domain_disk_budget, 1024 * fs.MIB)
        self.assertEqual(budget.anon_ip_disk_budget, 256 * fs.MIB)
        # 运维/测试常直接改 budget 属性：未鉴权上限随对应预算派生，不固化
        budget.disk_budget = 32 * fs.MIB
        budget.domain_disk_budget = 16 * fs.MIB
        self.assertEqual(budget.anon_disk_budget, 16 * fs.MIB)
        self.assertEqual(budget.anon_domain_disk_budget, 8 * fs.MIB)
        self.assertEqual(budget.anon_disk_used, 0)
        self.assertEqual(budget.anon_domain_used("IMG"), 0)
        self.assertEqual(budget.anon_ip_disk_used("10.0.0.1"), 0)
        snap = budget.snapshot()
        self.assertEqual(snap["anon_disk_used"], 0)
        self.assertEqual(snap["anon_disk_budget"], 16 * fs.MIB)
        self.assertEqual(snap["anon_ip_disk_budget"], 256 * fs.MIB)
        self.assertEqual(snap["anon_domain_disk"], {})

    def test_anon_spool_metered_separately_and_promotes_to_authed(self):
        """未鉴权暂存同时计入总量/域/未鉴权/每 IP；超未鉴权上限 429 且不留
        计量；升级为已鉴权后总量不变、未鉴权与每 IP 归零；释放归零。"""
        fs = self.fs
        M = fs.MIB
        budget = self._budget(memory_budget=0, memory_threshold=0,
                              disk_budget=16 * M, domain_disk_budget=16 * M)
        budget.anon_disk_budget = 4 * M
        budget.anon_domain_disk_budget = 8 * M
        budget.anon_ip_disk_budget = 6 * M

        async def run():
            anon = await self._chunks_to_spool(
                fs, [b"a" * (2 * M)], budget, domain="IMG", anon=True,
                source="10.0.0.1")
            try:
                self.assertEqual(budget.disk_used, 2 * M)
                self.assertEqual(budget.anon_disk_used, 2 * M)
                self.assertEqual(budget.anon_domain_used("IMG"), 2 * M)
                self.assertEqual(budget.anon_ip_disk_used("10.0.0.1"), 2 * M)
                self.assertEqual(budget.anon_ip_disk_used("10.0.0.2"), 0)
                # 未鉴权额度（4MiB）已占 2MiB：再入 3MiB 超限 429，计量不变
                with self.assertRaises(fs.SpoolQuotaExceeded) as ei:
                    await self._chunks_to_spool(
                        fs, [b"b" * (3 * M)], budget, domain="IMG",
                        anon=True, source="10.0.0.1")
                self.assertEqual(ei.exception.status_code, 429)
                self.assertEqual(ei.exception.reason, "anon_disk_quota")
                self.assertEqual(budget.disk_used, 2 * M)
                self.assertEqual(budget.anon_disk_used, 2 * M)
                # 已鉴权暂存只受总量/域上限约束
                auth = await self._chunks_to_spool(
                    fs, [b"c" * (5 * M)], budget, domain="IMG")
                try:
                    self.assertEqual(budget.disk_used, 7 * M)
                    self.assertEqual(budget.anon_disk_used, 2 * M)
                    # 升级：总量不变，未鉴权（全局/域/每 IP）转出
                    self.assertTrue(anon.promote_to_authenticated())
                    self.assertFalse(anon.anon)
                    self.assertFalse(anon.promote_to_authenticated())
                    self.assertEqual(budget.disk_used, 7 * M)
                    self.assertEqual(budget.domain_used("IMG"), 7 * M)
                    self.assertEqual(budget.anon_disk_used, 0)
                    self.assertEqual(budget.anon_domain_used("IMG"), 0)
                    self.assertEqual(budget.anon_ip_disk_used("10.0.0.1"), 0)
                    anon.close()
                    self.assertEqual(budget.disk_used, 5 * M)
                    self.assertEqual(budget.anon_disk_used, 0)
                finally:
                    auth.close()
                self.assertEqual(budget.disk_used, 0)
                self.assertEqual(budget.anon_disk_used, 0)
                self.assertEqual(os.listdir(self.dir), [])
            finally:
                anon.close()
            self.assertEqual(budget.disk_used, 0)
            self.assertEqual(budget.anon_disk_used, 0)
            self.assertEqual(budget.anon_domain_disk, {})
            self.assertEqual(budget.anon_ip_disk, {})
        asyncio.run(run())

    def test_anon_domain_and_per_ip_caps_429_other_ip_unaffected(self):
        """每域未鉴权上限与每 IP 未鉴权字节上限独立生效；另一 IP 不受影响。"""
        fs = self.fs
        M = fs.MIB
        budget = self._budget(memory_budget=0, memory_threshold=0,
                              disk_budget=32 * M, domain_disk_budget=32 * M)
        budget.anon_domain_disk_budget = 3 * M
        budget.anon_ip_disk_budget = 3 * M

        async def run():
            a = await self._chunks_to_spool(
                fs, [b"a" * (2 * M)], budget, domain="IMG", anon=True,
                source="10.0.0.1")
            try:
                with self.assertRaises(fs.SpoolQuotaExceeded) as ei:
                    await self._chunks_to_spool(
                        fs, [b"b" * (2 * M)], budget, domain="IMG",
                        anon=True, source="10.0.0.2")
                self.assertEqual(ei.exception.reason, "anon_domain_disk_quota")
                # 读体前预检：声明长度 + 已占用 > 上限
                self.assertTrue(budget.anon_ip_would_exceed("10.0.0.1", 2 * M))
                self.assertTrue(budget.anon_ip_would_exceed("10.0.0.9", 4 * M))
                self.assertFalse(budget.anon_ip_would_exceed("10.0.0.1", 1 * M))
                self.assertFalse(budget.anon_ip_would_exceed("10.0.0.2", 1 * M))
                with self.assertRaises(fs.SpoolQuotaExceeded) as ei2:
                    await self._chunks_to_spool(
                        fs, [b"b" * (2 * M)], budget, domain="VID",
                        anon=True, source="10.0.0.1")
                self.assertEqual(ei2.exception.reason, "anon_ip_disk_quota")
                self.assertEqual(ei2.exception.status_code, 429)
                self.assertEqual(ei2.exception.limit, 3 * M)
                self.assertEqual(budget.disk_used, 2 * M)
                b = await self._chunks_to_spool(
                    fs, [b"b" * (2 * M)], budget, domain="VID", anon=True,
                    source="10.0.0.2")
                try:
                    self.assertEqual(budget.anon_ip_disk_used("10.0.0.2"), 2 * M)
                    self.assertEqual(budget.anon_disk_used, 4 * M)
                finally:
                    b.close()
            finally:
                a.close()
            self.assertEqual(budget.disk_used, 0)
            self.assertEqual(budget.anon_disk_used, 0)
            self.assertEqual(budget.anon_domain_disk, {})
            self.assertEqual(budget.anon_ip_disk, {})
            self.assertEqual(os.listdir(self.dir), [])
        asyncio.run(run())

    def test_anon_spool_failure_paths_release_every_meter(self):
        """未鉴权暂存在 413/超时/取消/磁盘故障路径全部计量归零。"""
        fs = self.fs
        M = fs.MIB
        for mode in ("too_large", "timeout", "cancel", "disk_error"):
            budget = self._budget(memory_budget=0, memory_threshold=0,
                                  disk_budget=64 * M, domain_disk_budget=64 * M)
            budget.max_request_bytes = 3 * M
            budget.anon_ip_disk_budget = 8 * M

            async def run():
                async def gen():
                    if mode == "disk_error":
                        # 首块落盘前目录即不可用：创建暂存文件失败 503
                        budget.spool_dir = os.path.join(self.dir, "x")
                        with open(budget.spool_dir, "w",
                                  encoding="utf-8") as f:
                            f.write("x")
                    yield b"a" * M
                    if mode == "timeout":
                        await asyncio.Event().wait()
                    elif mode == "cancel":
                        started.set()
                        await asyncio.Event().wait()
                    elif mode == "too_large":
                        yield b"b" * (3 * M)
                    elif mode == "disk_error":
                        yield b"b" * M
                started = asyncio.Event()
                coro = fs.spool_stream(gen(), budget=budget, domain="IMG",
                                       anon=True, source="10.0.0.1",
                                       timeout=None if mode != "timeout" else 0.05)
                if mode == "cancel":
                    task = asyncio.create_task(coro)
                    await started.wait()
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                else:
                    with self.assertRaises(fs.SpoolError) as ei:
                        await coro
                    self.assertEqual(ei.exception.status_code,
                                     413 if mode == "too_large" else
                                     408 if mode == "timeout" else 503, mode)
                self.assertEqual(budget.disk_used, 0, mode)
                self.assertEqual(budget.anon_disk_used, 0, mode)
                self.assertEqual(budget.anon_domain_disk, {}, mode)
                self.assertEqual(budget.anon_ip_disk, {}, mode)
            asyncio.run(run())


class CenterForwardSpoolTests(_SeedKeyMixin, unittest.TestCase):
    """中心真实中间件：预鉴权、有界 spool、延迟签名与流式响应。"""

    def setUp(self):
        self.client = TestClient(imagehub.app)
        self._seed_key()
        self.dir = tempfile.mkdtemp(prefix="imagehub-spool-app-")
        fs = _fs()
        self.budget = fs.SpoolBudget(
            memory_budget=4 * fs.MIB, disk_budget=8 * fs.MIB,
            domain_disk_budget=4 * fs.MIB, min_free_bytes=0,
            spool_dir=self.dir)
        self.budget_patch = mock.patch.object(
            imagehub, "_FORWARD_SPOOL_BUDGET", self.budget)
        self.role_patch = mock.patch.object(imagehub, "APP_ROLE", "center")
        self.target_patch = mock.patch.object(
            imagehub, "_forward_target",
            lambda path: ("http://node-fake/agent/proxy/5569", "tok-a",
                          "srv-a"))
        self.identity_patch = mock.patch.object(
            imagehub, "IDENTITY_KEY", IDENTITY_KEY)
        self.domain_patch = mock.patch.object(imagehub, "DOMAIN_URL", "")
        for p in (self.budget_patch, self.role_patch, self.target_patch,
                  self.identity_patch, self.domain_patch):
            p.start()

    def tearDown(self):
        for p in reversed((self.budget_patch, self.role_patch,
                           self.target_patch, self.identity_patch,
                           self.domain_patch)):
            p.stop()
        self._drop_key()

    def test_center_status_overrides_tts_queue_with_cluster_aggregate(self):
        node_status = {
            "loaded": "qwen", "queue": {"waiting": 1},
            "domains": {"IMG": "ready", "TTS": "stopped"},
            "tts_queue": {"hot": None, "targets": {}},
        }
        agg = {"current": "indextts2", "hot": "indextts2",
               "waiting": 4, "limit": 1000,
               "targets": {"indextts2@group:g@srv-70": {
                   "active": 2, "waiting": 4, "concurrency": 2,
                   "oldest_wait_s": 1.0}},
               "loading": {}, "loading_total": 0}
        control = {
            "ocr_queue": {
                "active": 1, "waiting": 2, "oldest_wait_s": 0.0,
                "servers": {"srv-70": {"active": 1, "waiting": 2,
                                       "oldest_wait_s": 0.0}}},
            "paddleocr_queue": {
                "active": 0, "waiting": 1, "oldest_wait_s": 0.0,
                "servers": {"srv-70": {"active": 0, "waiting": 1,
                                       "oldest_wait_s": 0.0}}},
        }
        leases = [{
            "lease_id": "lease-a", "server_id": "srv-70",
            "label": "AI.01", "host": "192.168.0.70", "domain": "TTS",
            "gpus": [0, 1], "workers": 2, "group_id": "grp-" + "a" * 40,
            "epoch": 3, "expires_at": 0.0}]
        resp = _StreamResp([json.dumps(node_status).encode()])
        opener = _Opener(resp)
        req, _ = _make_request(
            "/api/status", method="GET", chunks=[],
            session={"user": {"id": "1", "username": "alice",
                              "is_admin": False}})

        async def go():
            with mock.patch.object(imagehub, "_cluster_tts_queue_snapshot",
                                   return_value=agg), \
                    mock.patch.object(
                        imagehub, "_cluster_ocr_paddle_queue_snapshot",
                        return_value=control), \
                    mock.patch.object(
                        imagehub, "_cluster_active_lease_snapshot",
                        return_value=leases):
                r = await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
                return r, await _collect_response(r)

        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r, body = asyncio.run(go())
        self.assertEqual(r.status_code, 200)
        data = json.loads(body)
        self.assertEqual(data["loaded"], "qwen")
        self.assertEqual(data["queue"], {"waiting": 1})
        self.assertEqual(data["tts_queue"], agg)
        self.assertEqual(data["ocr_queue"], control["ocr_queue"])
        self.assertEqual(data["paddleocr_queue"], control["paddleocr_queue"])
        self.assertEqual(data["leases"], leases)
        self.assertEqual(data["domains"], {"IMG": "ready", "TTS": "busy"})
        self.assertEqual(r.headers.get("cache-control"), "no-store")

    def test_center_status_hides_lease_topology_for_anonymous(self):
        node_status = {
            "loaded": "qwen", "queue": {"waiting": 0},
            "domains": {"IMG": "ready", "TTS": "stopped"},
            "tts_queue": {"hot": None, "targets": {}},
        }
        leases = [{
            "lease_id": "lease-a", "server_id": "srv-70",
            "label": "AI.01", "host": "192.168.0.70", "domain": "TTS",
            "gpus": [0, 1], "workers": 2, "group_id": "grp-" + "a" * 40,
            "epoch": 3, "expires_at": 0.0}]
        resp = _StreamResp([json.dumps(node_status).encode()])
        opener = _Opener(resp)
        req, _ = _make_request("/api/status", method="GET", chunks=[])

        async def go():
            with mock.patch.object(imagehub, "_cluster_tts_queue_snapshot",
                                   return_value=None), \
                    mock.patch.object(
                        imagehub, "_cluster_ocr_paddle_queue_snapshot",
                        return_value={"ocr_queue": None,
                                      "paddleocr_queue": None}), \
                    mock.patch.object(
                        imagehub, "_cluster_active_lease_snapshot",
                        return_value=leases) as lsnap:
                r = await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
                return r, await _collect_response(r), lsnap

        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r, body, lsnap = asyncio.run(go())
        self.assertEqual(r.status_code, 200)
        data = json.loads(body)
        self.assertNotIn("leases", data)
        self.assertNotIn("host", body.decode("utf-8"))
        self.assertNotIn("lease_id", body.decode("utf-8"))
        lsnap.assert_not_called()

    def test_pre_auth_before_any_spool_or_body_consumption(self):
        # 无可预验身份 + multipart 大请求：必须在读取/暂存前 401
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        req, state = _make_request(
            "/v1/images/generations", method="POST",
            chunks=[b"x" * 4096, b"y" * 4096],
            headers={"Content-Type": "multipart/form-data; boundary=b",
                     "Content-Length": "8192"})
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go():
                return await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            r = asyncio.run(go())
        self.assertEqual(r.status_code, 401)
        self.assertEqual(state["calls"], 0)
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_body_apikey_small_json_still_works(self):
        resp = _StreamResp([b'{"ok":true}'])
        opener = _Opener(resp)

        async def go():
            req, _ = _make_request(
                "/v1/images/generations", method="POST",
                chunks=[json.dumps({"apikey": self.KEY, "prompt": "x"}).encode()],
                headers={"Content-Type": "application/json"})
            r = await imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(
                    AssertionError("call_next should not run")))
            return r, await _collect_response(r)

        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r, body = asyncio.run(go())
        self.assertEqual(r.status_code, 200)
        self.assertEqual(body, b'{"ok":true}')
        self.assertEqual(len(opener.requests), 1)
        sent = json.loads(_read_req_data(opener.requests[0]).decode())
        self.assertEqual(sent["apikey"], self.KEY)

    def test_body_key_large_json_2mib_and_10mib_forwarded_byte_identical(self):
        fs = _fs()
        self.budget.memory_threshold = fs.MIB
        self.budget.disk_budget = 32 * fs.MIB
        self.budget.domain_disk_budget = 32 * fs.MIB
        before = imagehub._forward_active_count()

        class _CaptureOpener:
            def __init__(self):
                self.requests = []
                self.bodies = []

            def open(self, req, timeout=None):
                self.bodies.append(_read_req_data(req))
                self.requests.append(req)
                return _StreamResp([b'{"ok":true}'],
                                   headers={"Content-Type": "application/json"})

        for mebibytes in (2, 10):
            obj = {"image": "A" * (mebibytes * fs.MIB), "apikey": self.KEY}
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.assertGreater(len(body), mebibytes * fs.MIB)
            chunks = [body[i:i + 262144]
                      for i in range(0, len(body), 262144)]
            opener = _CaptureOpener()

            async def go():
                req, _ = _make_request(
                    "/v1/images/generations", method="POST", chunks=chunks,
                    headers={"Content-Type": "application/json"})
                r = await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
                out = await _collect_response(r)
                self.assertTrue(await _wait_until(
                    lambda: imagehub._forward_active_count() == before))
                return r, out

            with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
                r, out = asyncio.run(go())
            self.assertEqual(r.status_code, 200)
            self.assertEqual(out, b'{"ok":true}')
            self.assertEqual(len(opener.bodies), 1)
            self.assertEqual(opener.bodies[0], body)
            headers = {k.lower(): v for k, v in
                       opener.requests[0].header_items()}
            self.assertEqual(headers.get("content-length"), str(len(body)))
            self.assertEqual(self.budget.memory_used, 0)
            self.assertEqual(self.budget.disk_used, 0)
            self.assertEqual(self.budget.domain_used("IMG"), 0)
            self.assertEqual(os.listdir(self.dir), [])
            self.assertEqual(imagehub._forward_anon_active_count(), 0)
            self.assertEqual(imagehub._forward_ip_active_total(), 0)

    def test_body_key_large_json_missing_or_wrong_key_401_quota_zero(self):
        fs = _fs()
        self.budget.memory_threshold = fs.MIB
        self.budget.disk_budget = 16 * fs.MIB
        self.budget.domain_disk_budget = 16 * fs.MIB
        before = imagehub._forward_active_count()
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        for obj in (
            {"image": "A" * (2 * fs.MIB)},
            {"image": "A" * (2 * fs.MIB), "apikey": "wrong-key"},
        ):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            chunks = [body[i:i + 262144]
                      for i in range(0, len(body), 262144)]

            async def go():
                req, _ = _make_request(
                    "/v1/images/generations", method="POST", chunks=chunks,
                    headers={"Content-Type": "application/json"})
                r = await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
                self.assertTrue(await _wait_until(
                    lambda: imagehub._forward_active_count() == before))
                return r

            with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
                r = asyncio.run(go())
            self.assertEqual(r.status_code, 401)
            self.assertEqual(opener.requests, [])
            self.assertEqual(self.budget.memory_used, 0)
            self.assertEqual(self.budget.disk_used, 0)
            self.assertEqual(self.budget.domain_used("IMG"), 0)
            self.assertEqual(os.listdir(self.dir), [])
            self.assertEqual(imagehub._forward_anon_active_count(), 0)
            self.assertEqual(imagehub._forward_ip_active_total(), 0)

    def test_body_key_large_json_over_64mib_returns_413(self):
        fs = _fs()
        # 显式设置正上限时仍按实际上限 413；默认 0 为不设固定单请求上限
        self.budget.max_request_bytes = 64 * fs.MIB
        self.budget.disk_budget = 128 * fs.MIB
        self.budget.domain_disk_budget = 128 * fs.MIB
        before = imagehub._forward_active_count()
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        # 声明超限：读取前 413
        req, state = _make_request(
            "/v1/images/generations", method="POST",
            chunks=[b"x" * 1024],
            headers={"Content-Type": "application/json",
                     "Content-Length": str(64 * fs.MIB + 1)})
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go_declared():
                return await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            r = asyncio.run(go_declared())
        self.assertEqual(r.status_code, 413)
        self.assertEqual(state["calls"], 0)
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(imagehub._forward_active_count(), before)

        # 实际流超 64MiB：按实际字节 413 并清理
        chunk = b"x" * fs.MIB
        req2, _ = _make_request(
            "/v1/images/generations", method="POST",
            chunks=[chunk] * 64 + [b"y"],
            headers={"Content-Type": "application/json"})
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go_actual():
                return await imagehub._center_forward(
                    req2, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            r2 = asyncio.run(go_actual())
        self.assertEqual(r2.status_code, 413)
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(self.budget.domain_used("IMG"), 0)
        self.assertEqual(os.listdir(self.dir), [])
        self.assertEqual(imagehub._forward_active_count(), before)

    def test_body_key_large_json_respects_disk_quota_429(self):
        fs = _fs()
        self.budget.memory_budget = 4 * fs.MIB
        self.budget.disk_budget = 512
        self.budget.domain_disk_budget = 512
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        chunks = [b"a" * fs.MIB, b"b" * 100]
        req, _ = _make_request(
            "/v1/images/generations", method="POST", chunks=chunks,
            headers={"Content-Type": "application/json"})
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go():
                return await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            r = asyncio.run(go())
        self.assertEqual(r.status_code, 429)
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(self.budget.domain_used("IMG"), 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_anonymous_invalid_small_body_key_releases_all_quota(self):
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        bad = json.dumps({"apikey": "wrong-key"}).encode()
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            for _ in range(3):
                async def go():
                    req, _ = _make_request(
                        "/v1/images/generations", method="POST",
                        chunks=[bad],
                        headers={"Content-Type": "application/json"})
                    return await imagehub._center_forward(
                        req, lambda r: (_ for _ in ()).throw(
                            AssertionError("call_next should not run")))
                r = asyncio.run(go())
                self.assertEqual(r.status_code, 401)
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(self.budget.domain_used("IMG"), 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_local_call_next_replays_disk_spooled_large_body(self):
        fs = _fs()
        self.budget.memory_threshold = fs.MIB
        cookie = _session_cookie({"id": "1", "username": "alice"})
        with mock.patch.object(imagehub, "_forward_target",
                               lambda path: (None, None, "")), \
                mock.patch.object(imagehub, "DOMAIN_URL", ""):
            r = self.client.post(
                "/api/compare",
                json={"prompt": "y" * (fs.MIB + 50), "models": []},
                cookies={SESSION_COOKIE: cookie})
        self.assertEqual(r.status_code, 403, r.text)
        self.assertIn("未选择启用中的模型", r.text)
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_oversize_body_returns_413_and_cleans_quota(self):
        fs = _fs()
        self.budget.max_request_bytes = 64 * fs.MIB
        self.budget.disk_budget = 128 * fs.MIB
        self.budget.domain_disk_budget = 128 * fs.MIB
        chunk = b"x" * fs.MIB
        req, state = _make_request(
            "/v1/images/generations", method="POST",
            chunks=[chunk] * 64 + [b"y"],
            headers={"Content-Type": "application/json"},
            session={"user": {"id": "1", "username": "alice"}})
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go():
                return await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            r = asyncio.run(go())
        self.assertEqual(r.status_code, 413)
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])
        self.assertLessEqual(state["calls"], 66)

    def test_anon_ip_zero_app_precheck_not_rejected(self):
        fs = _fs()
        self.budget.anon_disk_budget = 0
        self.budget.anon_domain_disk_budget = 0
        self.budget.anon_ip_disk_budget = 0
        self.budget.max_request_bytes = 0
        body = self._anon_json(2, self.KEY)
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        before = imagehub._forward_active_count()
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go():
                req, _ = _make_request(
                    "/v1/images/generations", method="POST",
                    chunks=self._chunks(body),
                    headers={"Content-Type": "application/json",
                             "Content-Length": str(len(body))})
                r = await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
                out = await _collect_response(r)
                return r, out
            r, out = asyncio.run(go())
        self.assertEqual(r.status_code, 200, out[:200])
        self.assertEqual(out, b'{"ok":true}')
        self.assertTrue(asyncio.run(_wait_until(
            lambda: imagehub._forward_active_count() == before)))
        self.assertEqual(len(opener.requests), 1)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_disk_quota_429_global_and_domain(self):
        fs = _fs()
        self.budget.memory_budget = 0
        self.budget.disk_budget = 1024
        self.budget.domain_disk_budget = 512
        body = b"a" * (fs.MIB + 1)
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go():
                req, _ = _make_request(
                    "/v1/images/generations", method="POST",
                    chunks=[body[:fs.MIB], body[fs.MIB:]],
                    headers={"Content-Type": "application/json"},
                    session={"user": {"id": "1", "username": "alice"}})
                return await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            r = asyncio.run(go())
        self.assertEqual(r.status_code, 429)
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_disk_failure_503_no_unbounded_memory_fallback(self):
        fs = _fs()
        bad = os.path.join(self.dir, "blocked-file")
        with open(bad, "w", encoding="utf-8") as f:
            f.write("x")
        self.budget.spool_dir = bad
        body = b"a" * (fs.MIB + 1)
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go():
                req, _ = _make_request(
                    "/v1/images/generations", method="POST",
                    chunks=[body[:fs.MIB], body[fs.MIB:]],
                    headers={"Content-Type": "application/json"},
                    session={"user": {"id": "1", "username": "alice"}})
                return await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            r = asyncio.run(go())
        self.assertEqual(r.status_code, 503)
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        # 不会回退成把 >1MiB 留在内存
        self.assertEqual(self.budget.memory_used, 0)

    def test_timeout_408_cleanup(self):
        self.budget.memory_threshold = 4

        async def slow_receive():
            yield b"12345678"
            await asyncio.Event().wait()

        # 直接构造带 headers/session 的请求，stream 使用慢 receive
        async def receive():
            return {"type": "http.request", "body": b"12345678",
                    "more_body": True}
        scope = {
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": "POST",
            "scheme": "http", "path": "/v1/images/generations",
            "raw_path": b"/v1/images/generations", "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 5569),
            "session": {"user": {"id": "1", "username": "alice"}},
        }

        class SlowRequest(Request):
            async def stream(self):
                async for c in slow_receive():
                    yield c

        req = SlowRequest(scope, receive)
        with mock.patch.object(imagehub, "_FORWARD_BODY_TIMEOUT_S", 0.02):
            async def go():
                return await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            r = asyncio.run(go())
        self.assertEqual(r.status_code, 408)
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_cancel_during_slow_body_cleans_quota_and_count(self):
        self.budget.memory_threshold = 4
        before = imagehub._forward_active_count()
        started = asyncio.Event()

        class SlowRequest(Request):
            async def stream(self):
                yield b"12345678"
                started.set()
                await asyncio.Event().wait()

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}
        scope = {
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": "POST",
            "scheme": "http", "path": "/v1/images/generations",
            "raw_path": b"/v1/images/generations", "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 5569),
            "session": {"user": {"id": "1", "username": "alice"}},
        }
        req = SlowRequest(scope, receive)

        async def run():
            task = asyncio.create_task(imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(
                    AssertionError("call_next should not run"))))
            await started.wait()
            await asyncio.sleep(0.02)
            self.assertEqual(imagehub._forward_active_count(), before + 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(imagehub._forward_active_count(), before)
            self.assertEqual(self.budget.memory_used, 0)
            self.assertEqual(self.budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

        asyncio.run(run())

    def test_response_early_close_releases_lease_and_closes_upstream(self):
        chunks = [b"a" * 1000, b"b" * 1000, b"c" * 1000]
        resp = _StreamResp(chunks, headers={"Content-Type": "application/zip"})
        opener = _Opener(resp)
        before = imagehub._forward_active_count()

        async def run():
            req, _ = _make_request(
                "/v1/images/generations", method="POST",
                chunks=[b'{"prompt":"x"}'],
                headers={"Content-Type": "application/json"},
                session={"user": {"id": "1", "username": "alice"}})
            r = await imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(
                    AssertionError("call_next should not run")))
            self.assertIsInstance(r, StreamingResponse)
            it = r.body_iterator
            first = await it.__anext__()
            self.assertTrue(first)
            await it.aclose()
            self.assertTrue(await _wait_until(lambda: resp.closed))
            self.assertTrue(await _wait_until(
                lambda: imagehub._forward_active_count() == before))
            return r

        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r = asyncio.run(run())
        self.assertTrue(resp.closed)
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_response_streamed_in_bounded_chunks(self):
        big = b"PK\x03\x04" + os.urandom(200000)
        chunks = [big[i:i + 4096] for i in range(0, len(big), 4096)] + [b"end"]
        resp = _StreamResp(chunks, headers={"Content-Type": "application/zip"})
        opener = _Opener(resp)

        async def go():
            req, _ = _make_request(
                "/v1/images/generations", method="POST",
                chunks=[b'{"prompt":"x"}'],
                headers={"Content-Type": "application/json"},
                session={"user": {"id": "1", "username": "alice"}})
            r = await imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(
                    AssertionError("call_next should not run")))
            body = await _collect_response(r)
            self.assertTrue(await _wait_until(lambda: resp.closed))
            return r, body

        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r, body = asyncio.run(go())
        self.assertEqual(r.status_code, 200)
        self.assertEqual(body, big + b"end")
        self.assertTrue(resp.read_calls)
        self.assertTrue(all(isinstance(n, int) and n > 0
                            for n in resp.read_calls))
        self.assertTrue(resp.closed)

    def test_deferred_signing_and_resign_per_attempt(self):
        calls = []

        def fake_encode(user, key):
            calls.append(time.time())
            out = {"id": user.get("id"), "username": user.get("username"),
                   "is_admin": False, "exp": int(time.time()) + 60,
                   "nonce": "nonce-%d" % len(calls)}
            raw = json.dumps(out, separators=(",", ":")).encode()
            payload = base64.urlsafe_b64encode(raw).decode().rstrip("=")
            sig = hmac.new(key.encode(), payload.encode(),
                           hashlib.sha256).hexdigest()
            return payload, sig

        opener = _Opener(_StreamResp([b"ok"]))
        runner_entries = []

        async def fake_run_in_threadpool(func, *args, **kwargs):
            runner_entries.append(len(calls))
            return func(*args, **kwargs)

        self.budget.memory_threshold = 4
        with mock.patch.object(imagehub, "_encode_forward_user",
                               side_effect=fake_encode), \
                mock.patch.object(imagehub, "run_in_threadpool",
                                  side_effect=fake_run_in_threadpool), \
                mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go():
                req, _ = _make_request(
                    "/v1/images/generations", method="POST",
                    chunks=[b"12345678"],
                    headers={"Content-Type": "application/json"},
                    session={"user": {"id": "42", "username": "alice"}})
                r = await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
                body = await _collect_response(r)
                return r, body

            r1, b1 = asyncio.run(go())
            r2, b2 = asyncio.run(go())
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(b1, b"ok")
        self.assertEqual(r2.status_code, 200)
        # 进入 run_in_threadpool 前尚未签名（不是请求一到就签）
        self.assertTrue(runner_entries)
        self.assertEqual(runner_entries[0], 0)
        # 两次实际发送均签名，且 nonce 不同（每次重签）
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(opener.requests), 2)
        h1 = {k.lower(): v for k, v in opener.requests[0].header_items()}
        h2 = {k.lower(): v for k, v in opener.requests[1].header_items()}
        self.assertIn("x-imagehub-user", h1)
        self.assertIn("x-imagehub-user", h2)
        self.assertNotEqual(h1["x-imagehub-user"], h2["x-imagehub-user"])

    def test_disk_spool_uses_filelike_body_with_actual_content_length(self):
        self.budget.memory_threshold = 8
        body = b"x" * 4096 + b"end"
        seen = {}

        def on_open(req, timeout):
            seen["has_read"] = hasattr(req.data, "read")
            seen["data"] = _read_req_data(req)
            seen["headers"] = {k.lower(): v for k, v in req.header_items()}
            seen["files"] = os.listdir(self.dir)

        opener = _Opener(_StreamResp([b'{"ok":true}']), on_open=on_open)

        async def go():
            req, _ = _make_request(
                "/v1/images/generations", method="POST",
                chunks=[body[:1000], body[1000:]],
                headers={"Content-Type": "application/octet-stream",
                         "Content-Length": "999999"},
                session={"user": {"id": "1", "username": "alice"}})
            r = await imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(
                    AssertionError("call_next should not run")))
            return r, await _collect_response(r)

        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r, out = asyncio.run(go())
        self.assertEqual(r.status_code, 200)
        self.assertEqual(out, b'{"ok":true}')
        self.assertTrue(seen["has_read"])
        self.assertEqual(seen["data"], body)
        self.assertEqual(seen["headers"]["content-length"], str(len(body)))
        self.assertEqual(len(seen["files"]), 1)
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_multipart_and_chinese_encoded_path_preserved(self):
        boundary = "----AsterBoundary7"
        body = (f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file"; '
                'filename="中文图.png"\r\n'
                "Content-Type: image/png\r\n\r\n").encode("utf-8") \
            + bytes(range(256)) * 8 + \
            f"\r\n--{boundary}--\r\n".encode("utf-8")
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        # 真实 TestClient 请求：中文百分号编码路径 + 查询串 + multipart
        path = "/v1/images/%E4%B8%AD%E6%96%87?q=%E6%B5%8B%E8%AF%95&x=1"
        cookie = _session_cookie({"id": "1", "username": "alice"})
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r = self.client.post(
                path, content=body,
                headers={"Content-Type":
                         f"multipart/form-data; boundary={boundary}"},
                cookies={SESSION_COOKIE: cookie})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(opener.requests), 1)
        req = opener.requests[0]
        self.assertTrue(
            req.full_url.endswith(
                "/v1/images/%E4%B8%AD%E6%96%87?q=%E6%B5%8B%E8%AF%95&x=1"),
            req.full_url)
        self.assertEqual(_read_req_data(req), body)
        headers = {k.lower(): v for k, v in req.header_items()}
        self.assertEqual(headers["content-type"],
                         f"multipart/form-data; boundary={boundary}")
        self.assertEqual(headers["content-length"], str(len(body)))

    def test_local_call_next_can_read_replayed_body(self):
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        cookie = _session_cookie({"id": "1", "username": "alice"})
        with mock.patch.object(imagehub, "_forward_target",
                               lambda path: (None, None, "")), \
                mock.patch.object(imagehub, "DOMAIN_URL", ""), \
                mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r = self.client.post(
                "/api/compare",
                json={"prompt": "replay body", "models": []},
                cookies={SESSION_COOKIE: cookie})
        self.assertEqual(r.status_code, 403, r.text)
        self.assertIn("未选择启用中的模型", r.text)
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_asgi_disconnect_before_first_chunk_cleans_up(self):
        resp_obj = _StreamResp([b"hello"], headers={"Content-Type": "text/plain"})
        opener = _Opener(resp_obj)
        before = imagehub._forward_active_count()

        async def run():
            with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
                req, _ = _make_request(
                    "/v1/images/generations", method="POST",
                    chunks=[b'{"prompt":"x"}'],
                    headers={"Content-Type": "application/json"},
                    session={"user": {"id": "1", "username": "alice"}})
                response = await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
                self.assertEqual(imagehub._forward_active_count(), before + 1)
                disconnect = asyncio.Event()

                async def receive():
                    await disconnect.wait()
                    return {"type": "http.disconnect"}

                async def send(msg):
                    if msg["type"] == "http.response.start":
                        disconnect.set()
                        # 背压：response.start 尚未发完，首 chunk 未生成
                        await asyncio.Event().wait()

                scope = {
                    "type": "http", "asgi": {"version": "3.0",
                                             "spec_version": "2.3"},
                    "http_version": "1.1", "method": "GET",
                    "scheme": "http", "path": "/", "raw_path": b"/",
                    "query_string": b"", "headers": [],
                    "client": ("127.0.0.1", 1),
                    "server": ("127.0.0.1", 5569),
                }
                await asyncio.wait_for(
                    response(scope, receive, send), timeout=1.0)
                self.assertTrue(await _wait_until(
                    lambda: resp_obj.closed))
                self.assertTrue(await _wait_until(
                    lambda: imagehub._forward_active_count() == before))
                self.assertEqual(self.budget.memory_used, 0)
                self.assertEqual(self.budget.disk_used, 0)
                self.assertEqual(os.listdir(self.dir), [])
                self.assertEqual(opener.requests[0].data, b'{"prompt":"x"}')

        asyncio.run(run())

    def test_full_app_asgi_disconnect_before_first_chunk_cleans_up(self):
        resp_obj = _StreamResp([b"hello"], headers={"Content-Type": "text/plain"})
        opener = _Opener(resp_obj)
        before = imagehub._forward_active_count()
        cookie = _session_cookie({"id": "1", "username": "alice"})
        body = b'{"prompt":"x"}'

        async def run():
            disconnect = asyncio.Event()
            body_sent = {"done": False}
            sent_types = []

            async def receive():
                if not body_sent["done"]:
                    body_sent["done"] = True
                    return {"type": "http.request", "body": body,
                            "more_body": False}
                await disconnect.wait()
                return {"type": "http.disconnect"}

            async def send(msg):
                sent_types.append(msg["type"])
                if msg["type"] == "http.response.start":
                    disconnect.set()
                    await asyncio.Event().wait()

            scope = {
                "type": "http", "asgi": {"version": "3.0",
                                         "spec_version": "2.3"},
                "http_version": "1.1", "method": "POST",
                "scheme": "http", "path": "/v1/images/generations",
                "raw_path": b"/v1/images/generations",
                "query_string": b"",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"cookie",
                     f"{SESSION_COOKIE}={cookie}".encode()),
                ],
                "client": ("127.0.0.1", 1),
                "server": ("127.0.0.1", 5569),
            }
            with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
                await asyncio.wait_for(
                    imagehub.app(scope, receive, send), timeout=2.0)
            self.assertIn("http.response.start", sent_types)
            self.assertTrue(await _wait_until(lambda: resp_obj.closed))
            self.assertTrue(await _wait_until(
                lambda: imagehub._forward_active_count() == before))
            self.assertEqual(self.budget.memory_used, 0)
            self.assertEqual(self.budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])

        asyncio.run(run())

    def test_asgi_backpressure_after_first_chunk_cleans_up(self):
        resp_obj = _StreamResp([b"first-chunk", b"second-chunk"],
                               headers={"Content-Type": "text/plain"})
        opener = _Opener(resp_obj)
        before = imagehub._forward_active_count()

        async def run():
            with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
                req, _ = _make_request(
                    "/v1/images/generations", method="POST",
                    chunks=[b'{"prompt":"x"}'],
                    headers={"Content-Type": "application/json"},
                    session={"user": {"id": "1", "username": "alice"}})
                response = await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
                first_blocked = asyncio.Event()
                disconnect = asyncio.Event()

                async def receive():
                    await disconnect.wait()
                    return {"type": "http.disconnect"}

                async def send(msg):
                    if msg["type"] == "http.response.body" and \
                            msg.get("body"):
                        first_blocked.set()
                        # 首 chunk 下游背压阻塞
                        await asyncio.Event().wait()

                scope = {
                    "type": "http", "asgi": {"version": "3.0",
                                             "spec_version": "2.3"},
                    "http_version": "1.1", "method": "GET",
                    "scheme": "http", "path": "/", "raw_path": b"/",
                    "query_string": b"", "headers": [],
                    "client": ("127.0.0.1", 1),
                    "server": ("127.0.0.1", 5569),
                }
                task = asyncio.create_task(response(scope, receive, send))
                await asyncio.wait_for(first_blocked.wait(), timeout=1.0)
                disconnect.set()
                await asyncio.wait_for(task, timeout=1.0)
                self.assertTrue(await _wait_until(
                    lambda: resp_obj.closed))
                self.assertTrue(await _wait_until(
                    lambda: imagehub._forward_active_count() == before))
                self.assertEqual(self.budget.memory_used, 0)
                self.assertEqual(self.budget.disk_used, 0)

        asyncio.run(run())

    def test_asgi_blocking_read_cancel_is_prompt_and_cleans_up(self):
        before = imagehub._forward_active_count()

        class BlockingReadResp:
            status = 200
            headers = {"Content-Type": "application/json"}

            def __init__(self):
                self.started = threading.Event()
                self.release = threading.Event()
                self.closed = False
                self.read_calls = []

            def read(self, n=-1):
                assert isinstance(n, int) and n > 0
                self.read_calls.append(n)
                self.started.set()
                self.release.wait(5)
                return b""

            def close(self):
                self.closed = True

        resp_obj = BlockingReadResp()
        opener = _Opener(resp_obj)

        async def run():
            with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
                req, _ = _make_request(
                    "/v1/images/generations", method="POST",
                    chunks=[b'{"prompt":"x"}'],
                    headers={"Content-Type": "application/json"},
                    session={"user": {"id": "1", "username": "alice"}})
                response = await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))

                async def receive():
                    await asyncio.Event().wait()
                    return {"type": "http.disconnect"}

                async def send(msg):
                    return None

                scope = {
                    "type": "http", "asgi": {"version": "3.0",
                                             "spec_version": "2.3"},
                    "http_version": "1.1", "method": "GET",
                    "scheme": "http", "path": "/", "raw_path": b"/",
                    "query_string": b"", "headers": [],
                    "client": ("127.0.0.1", 1),
                    "server": ("127.0.0.1", 5569),
                }
                task = asyncio.create_task(response(scope, receive, send))
                for _ in range(200):
                    if resp_obj.started.is_set():
                        break
                    await asyncio.sleep(0.005)
                self.assertTrue(resp_obj.started.is_set())
                task.cancel()
                timed_out = False
                try:
                    await asyncio.wait_for(task, timeout=0.5)
                except asyncio.CancelledError:
                    pass
                except asyncio.TimeoutError:
                    timed_out = True
                finally:
                    resp_obj.release.set()
                    try:
                        await asyncio.wait_for(
                            asyncio.gather(task, return_exceptions=True), 1.0)
                    except Exception:
                        pass
                self.assertFalse(timed_out,
                                 "取消不得等待阻塞 read 到超时")
                self.assertTrue(await _wait_until(
                    lambda: resp_obj.closed))
                self.assertTrue(await _wait_until(
                    lambda: imagehub._forward_active_count() == before))
                self.assertEqual(self.budget.memory_used, 0)
                self.assertEqual(self.budget.disk_used, 0)

        asyncio.run(run())

    def test_upstream_http_error_is_streamed_and_closed(self):
        class _ErrStream(urllib.error.HTTPError):
            def __init__(self, chunks):
                super().__init__("http://node-fake/x", 502, "bad gateway",
                                 {"Content-Type": "application/json",
                                  "X-Upstream": "yes"}, None)
                self._chunks = list(chunks)
                self.read_calls = []
                self.close_called = False

            def read(self, n=-1):
                assert isinstance(n, int) and n > 0, "must use bounded read"
                self.read_calls.append(n)
                if not self._chunks:
                    return b""
                raw = self._chunks.pop(0)
                if len(raw) <= n:
                    return raw
                self._chunks.insert(0, raw[n:])
                return raw[:n]

            def close(self):
                self.close_called = True

        err = _ErrStream([b'{"error":"bad"}', b"tail"])
        opener = _Opener(exc=err)
        before = imagehub._forward_active_count()

        async def go():
            req, _ = _make_request(
                "/v1/images/generations", method="POST",
                chunks=[b'{"prompt":"x"}'],
                headers={"Content-Type": "application/json"},
                session={"user": {"id": "1", "username": "alice"}})
            r = await imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(
                    AssertionError("call_next should not run")))
            body = await _collect_response(r)
            self.assertTrue(await _wait_until(lambda: err.close_called))
            self.assertTrue(await _wait_until(
                lambda: imagehub._forward_active_count() == before))
            return r, body

        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r, body = asyncio.run(go())
        self.assertEqual(r.status_code, 502)
        self.assertEqual(body, b'{"error":"bad"}tail')
        self.assertTrue(err.read_calls)
        self.assertTrue(all(n > 0 for n in err.read_calls))
        self.assertTrue(err.close_called)
        self.assertEqual(imagehub._forward_active_count(), before)

    def test_local_call_next_spool_closed_only_after_response_completion(self):
        fs = _fs()
        self.budget.memory_threshold = 4
        self.budget.memory_budget = fs.MIB
        self.budget.disk_budget = fs.MIB
        self.budget.domain_disk_budget = fs.MIB
        before = imagehub._forward_active_count()

        async def go():
            with mock.patch.object(imagehub, "_forward_target",
                                   lambda path: (None, None, "")), \
                    mock.patch.object(imagehub, "DOMAIN_URL", ""):
                req, _ = _make_request(
                    "/api/compare", method="POST",
                    chunks=[b"abcdefgh"],
                    headers={"Content-Type": "application/json"},
                    session={"user": {"id": "1", "username": "alice"}})

                async def call_next(r):
                    return Response(content=b"local-ok", status_code=200,
                                    media_type="text/plain")

                response = await imagehub._center_forward(req, call_next)
                # 响应头返回时请求暂存仍保留，等待响应真正完成
                self.assertGreater(self.budget.disk_used, 0)
                self.assertTrue(os.listdir(self.dir))
                sent = []

                async def send(msg):
                    sent.append(msg)

                async def receive():
                    return {"type": "http.request", "body": b"",
                            "more_body": False}

                scope = {
                    "type": "http", "asgi": {"version": "3.0",
                                             "spec_version": "2.3"},
                    "http_version": "1.1", "method": "POST",
                    "scheme": "http", "path": "/api/compare",
                    "raw_path": b"/api/compare", "query_string": b"",
                    "headers": [], "client": ("127.0.0.1", 1),
                    "server": ("127.0.0.1", 5569),
                }
                await response(scope, receive, send)
                self.assertEqual(self.budget.memory_used, 0)
                self.assertEqual(self.budget.disk_used, 0)
                self.assertEqual(os.listdir(self.dir), [])
                self.assertEqual(imagehub._forward_active_count(), before)
                body = b"".join(m.get("body", b"") for m in sent
                                if m["type"] == "http.response.body")
                self.assertEqual(body, b"local-ok")

        asyncio.run(go())

    def test_local_multipart_replay_disk_spooled(self):
        fs = _fs()
        self.budget.memory_threshold = fs.MIB
        payload = b"RIFF" + bytes(range(256)) * 5000  # > 1 MiB
        captured = {}

        def fake_transcribe(model, language, prompt, response_format,
                            filename, data, content_type):
            captured.update(model=model, language=language,
                            filename=filename, data=data,
                            content_type=content_type)
            return b'{"text":"ok"}', "application/json"

        with mock.patch.object(imagehub, "_forward_target",
                               lambda path: (None, None, "")), \
                mock.patch.object(imagehub, "DOMAIN_URL", ""), \
                mock.patch.object(imagehub, "_api_store", lambda kind: False), \
                mock.patch.object(imagehub, "_asr_transcribe_blocking",
                                  side_effect=fake_transcribe):
            r = self.client.post(
                "/v1/audio/transcriptions",
                files={"file": ("\u4e2d\u6587.wav", payload, "audio/wav")},
                data={"model": "qwen3-asr-1.7b", "language": "Chinese",
                      "response_format": "json"},
                cookies={SESSION_COOKIE: _session_cookie(
                    {"id": "1", "username": "alice"})})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(captured.get("filename"), "中文.wav")
        self.assertEqual(captured.get("content_type"), "audio/wav")
        self.assertEqual(captured.get("data"), payload)
        self.assertEqual(captured.get("model"), "qwen3-asr-1.7b")
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_hop_by_hop_headers_not_forwarded(self):
        resp = _StreamResp([b'{"ok":true}'], headers={
            "Content-Type": "application/json",
            "Connection": "X-Resp-Hop",
            "X-Resp-Hop": "secret",
            "Keep-Alive": "timeout=5",
            "X-Keep-Resp": "yes",
        })
        opener = _Opener(resp)

        async def go():
            req, _ = _make_request(
                "/v1/images/generations", method="POST",
                chunks=[b'{"prompt":"x"}'],
                headers={
                    "Content-Type": "application/json",
                    "Connection": "X-Hop-Secret, keep-alive",
                    "X-Hop-Secret": "secret",
                    "Keep-Alive": "timeout=5",
                    "Proxy-Authenticate": "Basic",
                    "Proxy-Authorization": "Basic abc",
                    "Te": "trailers",
                    "Trailer": "X-Trailer",
                    "Upgrade": "websocket",
                    "X-Keep": "yes",
                },
                session={"user": {"id": "1", "username": "alice"}})
            r = await imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(
                    AssertionError("call_next should not run")))
            body = await _collect_response(r)
            return r, body

        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            r, body = asyncio.run(go())
        self.assertEqual(r.status_code, 200)
        self.assertEqual(body, b'{"ok":true}')
        headers = {k.lower(): v for k, v in
                   opener.requests[0].header_items()}
        for h in ("connection", "keep-alive", "proxy-authenticate",
                  "proxy-authorization", "te", "trailer", "upgrade",
                  "x-hop-secret"):
            self.assertNotIn(h, headers)
        self.assertEqual(headers.get("x-keep"), "yes")
        self.assertNotIn("keep-alive", r.headers)
        self.assertNotIn("x-resp-hop", r.headers)
        self.assertEqual(r.headers.get("x-keep-resp"), "yes")

    def test_plain_dict_header_case_fallback(self):
        req = SimpleNamespace(headers={
            "Content-Type": "application/json",
            "Content-Length": "5",
            "X-Api-Key": "abc",
        })
        self.assertEqual(imagehub._forward_header(req, "content-type"),
                         "application/json")
        self.assertEqual(imagehub._forward_header(req, "x-api-key"), "abc")
        self.assertTrue(imagehub._forward_body_auth_supported(req))
        # 普通 dict 的 Content-Length 也应按实际大小写无关匹配
        self.assertEqual(
            imagehub._forward_header(req, "CONTENT-LENGTH"), "5")

    def test_decoded_path_fallback_percent_is_reencoded(self):
        from starlette.requests import Request as StarletteRequest

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        path = "/v1/images/100% 中文"
        req = StarletteRequest({
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": "GET", "scheme": "http",
            "path": path, "query_string": b"",
            "headers": [], "client": ("127.0.0.1", 1),
            "server": ("127.0.0.1", 5569),
        }, receive)
        got = imagehub._forward_raw_path(req, path)
        self.assertEqual(got, "/v1/images/100%25%20%E4%B8%AD%E6%96%87")
        self.assertNotIn("% ", got)

    def test_body_key_scanner_disk_read_failure_raises_503_error(self):
        fs = _fs()

        class _BrokenSpool:
            size = 2 * fs.MIB

            def iter_chunks_sync(self, chunk_size=None):
                raise fs.SpoolStorageError("disk read failed",
                                           reason="spool_read_failed")

        with self.assertRaises(fs.SpoolStorageError):
            imagehub._forward_spool_apikey(_BrokenSpool())

    def test_blocking_read_and_close_do_not_freeze_event_loop(self):
        before = imagehub._forward_active_count()

        class BlockingReadCloseResp:
            status = 200
            headers = {"Content-Type": "application/json"}

            def __init__(self):
                self.read_started = threading.Event()
                self.read_release = threading.Event()
                self.close_started = threading.Event()
                self.close_release = threading.Event()
                self.close_calls = 0

            def read(self, n=-1):
                assert isinstance(n, int) and n > 0
                self.read_started.set()
                self.read_release.wait(5)
                return b""

            def close(self):
                self.close_calls += 1
                self.close_started.set()
                self.close_release.wait(5)

        resp_obj = BlockingReadCloseResp()
        opener = _Opener(resp_obj)

        # 旧实现会在事件循环同步 close；看门狗避免 RED 运行时永久卡死
        def watchdog():
            time.sleep(1.5)
            resp_obj.read_release.set()
            resp_obj.close_release.set()

        threading.Thread(target=watchdog, daemon=True).start()

        async def run():
            try:
                with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
                    req, _ = _make_request(
                        "/v1/images/generations", method="POST",
                        chunks=[b'{"prompt":"x"}'],
                        headers={"Content-Type": "application/json"},
                        session={"user": {"id": "1", "username": "alice"}})
                    response = await imagehub._center_forward(
                        req, lambda r: (_ for _ in ()).throw(
                            AssertionError("call_next should not run")))

                    async def receive():
                        await asyncio.Event().wait()
                        return {"type": "http.disconnect"}

                    async def send(msg):
                        return None

                    scope = {
                        "type": "http", "asgi": {"version": "3.0",
                                                 "spec_version": "2.3"},
                        "http_version": "1.1", "method": "GET",
                        "scheme": "http", "path": "/", "raw_path": b"/",
                        "query_string": b"", "headers": [],
                        "client": ("127.0.0.1", 1),
                        "server": ("127.0.0.1", 5569),
                    }
                    task = asyncio.create_task(
                        response(scope, receive, send))
                    for _ in range(200):
                        if resp_obj.read_started.is_set():
                            break
                        await asyncio.sleep(0.005)
                    self.assertTrue(resp_obj.read_started.is_set())

                    ticks = {"n": 0}
                    stop_tick = asyncio.Event()

                    async def ticker():
                        while not stop_tick.is_set():
                            ticks["n"] += 1
                            await asyncio.sleep(0.01)

                    tick_task = asyncio.create_task(ticker())
                    t0 = time.monotonic()
                    task.cancel()
                    timed_out = False
                    try:
                        await asyncio.wait_for(task, timeout=0.5)
                    except asyncio.CancelledError:
                        pass
                    except asyncio.TimeoutError:
                        timed_out = True
                    elapsed = time.monotonic() - t0
                    self.assertFalse(timed_out,
                                     "取消不得等待 read/close 阻塞")
                    self.assertLess(elapsed, 0.5)
                    self.assertTrue(task.done())
                    self.assertTrue(await _wait_until(
                        lambda: resp_obj.close_started.is_set(),
                        timeout=0.5))
                    # close 仍阻塞：deploy gate 不能假空闲，计数保持非0 且 ticker 不停
                    self.assertFalse(resp_obj.close_release.is_set())
                    self.assertEqual(imagehub._forward_active_count(),
                                     before + 1)
                    start_ticks = ticks["n"]
                    await asyncio.sleep(0.15)
                    self.assertGreater(ticks["n"], start_ticks + 2)
                    self.assertEqual(imagehub._forward_active_count(),
                                     before + 1)
                    resp_obj.close_release.set()
                    self.assertTrue(await _wait_until(
                        lambda: imagehub._forward_active_count() == before,
                        timeout=1.0))
                    stop_tick.set()
                    await tick_task
            finally:
                resp_obj.read_release.set()
                resp_obj.close_release.set()
                await asyncio.sleep(0.05)

        asyncio.run(run())
        self.assertGreaterEqual(resp_obj.close_calls, 1)
        self.assertEqual(imagehub._forward_active_count(), before)

    def test_aclose_returns_promptly_when_close_blocks(self):
        class BlockingCloseResp(_StreamResp):
            def __init__(self):
                super().__init__([b"chunk1", b"chunk2"],
                                 headers={"Content-Type": "text/plain"})
                self.close_started = threading.Event()
                self.close_release = threading.Event()

            def close(self):
                self.close_started.set()
                self.close_release.wait(5)

        resp_obj = BlockingCloseResp()
        opener = _Opener(resp_obj)
        before = imagehub._forward_active_count()

        def watchdog():
            time.sleep(1.5)
            resp_obj.close_release.set()

        threading.Thread(target=watchdog, daemon=True).start()

        async def run():
            try:
                with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
                    req, _ = _make_request(
                        "/v1/images/generations", method="POST",
                        chunks=[b'{"prompt":"x"}'],
                        headers={"Content-Type": "application/json"},
                        session={"user": {"id": "1", "username": "alice"}})
                    response = await imagehub._center_forward(
                        req, lambda r: (_ for _ in ()).throw(
                            AssertionError("call_next should not run")))
                    t0 = time.monotonic()
                    await response.body_iterator.aclose()
                    self.assertLess(time.monotonic() - t0, 0.2)
                    self.assertTrue(await _wait_until(
                        lambda: resp_obj.close_started.is_set(),
                        timeout=0.5))
                    # close 阻塞期间计数不得提前归零
                    self.assertEqual(imagehub._forward_active_count(),
                                     before + 1)
                    resp_obj.close_release.set()
                    self.assertTrue(await _wait_until(
                        lambda: imagehub._forward_active_count() == before,
                        timeout=1.0))
            finally:
                resp_obj.close_release.set()
                await asyncio.sleep(0.05)

        asyncio.run(run())

    def test_forward_close_pool_is_bounded(self):
        start = threading.Event()
        release = threading.Event()

        class _SlowClose:
            def close(self):
                start.set()
                release.wait(5)

        try:
            objs = [_SlowClose() for _ in range(12)]
            for o in objs:
                self.assertTrue(imagehub._forward_schedule_close(o))
            self.assertTrue(start.wait(1.0))
            close_threads = [
                t for t in threading.enumerate()
                if t.name.startswith("aster-fwd-close-")
            ]
            self.assertGreater(len(close_threads), 0)
            self.assertLessEqual(len(close_threads),
                                 imagehub._FORWARD_CLOSE_WORKERS)
        finally:
            release.set()
            time.sleep(0.05)

    def test_env_lowering_max_without_threshold_auto_converges(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        tmp = tempfile.mkdtemp(prefix="imagehub-spool-env-")
        env = dict(os.environ)
        env.pop("IMAGEHUB_FORWARD_SPOOL_MEMORY_THRESHOLD", None)
        env.update({
            "IMAGEHUB_DB": os.path.join(tmp, "db.sqlite"),
            "IMAGEHUB_THUMBS": os.path.join(tmp, "thumbs"),
            "IMAGEHUB_RUN": os.path.join(tmp, "run"),
            "IMAGEHUB_OUTPUT": os.path.join(tmp, "output"),
            "IMAGEHUB_SETTINGS": os.path.join(tmp, "settings.json"),
            "IMAGEHUB_FORWARD_SPOOL_MAX_BYTES": "1024",
        })
        code = ("import app; b=app._FORWARD_SPOOL_BUDGET; "
                "print(b.memory_threshold, b.max_request_bytes)")
        p = subprocess.run([sys.executable, "-c", code], cwd=root,
                           env=env, capture_output=True, text=True,
                           timeout=30)
        self.assertEqual(p.returncode, 0, p.stderr)
        vals = p.stdout.strip().splitlines()[-1].split()
        self.assertEqual(vals, ["1024", "1024"])
        # 显式设置非法 threshold > max 仍必须失败
        env["IMAGEHUB_FORWARD_SPOOL_MEMORY_THRESHOLD"] = "2048"
        p2 = subprocess.run([sys.executable, "-c", "import app"], cwd=root,
                            env=env, capture_output=True, text=True,
                            timeout=30)
        self.assertNotEqual(p2.returncode, 0)
        self.assertIn("memory_threshold", p2.stderr)

    def test_forward_inflight_hard_cap_503_bounded_pending_and_all_closed(self):
        before = imagehub._forward_active_count()
        limit = before + 8
        release = threading.Event()
        lock = threading.Lock()
        close_calls = {"n": 0}
        opened = {"n": 0}

        class _BlockingCloseResp:
            status = 200
            headers = {"Content-Type": "application/json"}

            def __init__(self):
                self._chunks = [b'{"ok":true}']

            def read(self, n=-1):
                assert isinstance(n, int) and n > 0
                if self._chunks:
                    return self._chunks.pop(0)
                return b""

            def close(self):
                with lock:
                    close_calls["n"] += 1
                release.wait(5)

        class _PerReqOpener:
            def open(self, req, timeout=None):
                with lock:
                    opened["n"] += 1
                return _BlockingCloseResp()

        async def run():
            ticks = {"n": 0}
            stop_tick = asyncio.Event()

            async def ticker():
                while not stop_tick.is_set():
                    ticks["n"] += 1
                    await asyncio.sleep(0.005)

            tick_task = asyncio.create_task(ticker())
            try:
                with mock.patch.object(
                        imagehub, "_FORWARD_INFLIGHT_MAX", limit), \
                        mock.patch.object(imagehub, "_AGENT_OPENER",
                                          _PerReqOpener()):
                    for _ in range(limit - before):
                        req, _ = _make_request(
                            "/v1/images/generations", method="POST",
                            chunks=[b'{"prompt":"x"}'],
                            headers={"Content-Type": "application/json"},
                            session={"user": {"id": "1",
                                              "username": "alice"}})
                        r = await imagehub._center_forward(
                            req, lambda r: (_ for _ in ()).throw(
                                AssertionError("call_next should not run")))
                        body = await _collect_response(r)
                        self.assertEqual(r.status_code, 200)
                        self.assertEqual(body, b'{"ok":true}')
                        self.assertLessEqual(
                            imagehub._forward_active_count(), limit)
                    self.assertEqual(opened["n"], limit - before)
                    self.assertEqual(imagehub._forward_active_count(), limit)
                    # 等待 worker 进入阻塞 close
                    await _wait_until(
                        lambda: close_calls["n"] >= imagehub._FORWARD_CLOSE_WORKERS,
                        timeout=3.0)
                    self.assertGreaterEqual(
                        close_calls["n"], imagehub._FORWARD_CLOSE_WORKERS)
                    status = imagehub._forward_close_status()
                    self.assertEqual(status["inflight_limit"], limit)
                    self.assertLessEqual(status["pending_close"],
                                         limit - before)
                    self.assertGreaterEqual(status["pending_close"], 1)
                    self.assertEqual(imagehub._forward_close_pending_count(),
                                     status["pending_close"])
                    # 达到硬上限后新转发受控 503，不再产生新上游响应
                    for _ in range(5):
                        req, _ = _make_request(
                            "/v1/images/generations", method="POST",
                            chunks=[b'{"prompt":"x"}'],
                            headers={"Content-Type": "application/json"},
                            session={"user": {"id": "1",
                                              "username": "alice"}})
                        r = await imagehub._center_forward(
                            req, lambda r: (_ for _ in ()).throw(
                                AssertionError("call_next should not run")))
                        self.assertEqual(r.status_code, 503)
                    self.assertEqual(opened["n"], limit - before)
                    self.assertEqual(imagehub._forward_active_count(), limit)
                    # close 阻塞期间 active/pending 不提前归零，事件循环不冻结
                    start_ticks = ticks["n"]
                    await asyncio.sleep(0.06)
                    self.assertGreater(ticks["n"], start_ticks)
                    self.assertEqual(imagehub._forward_active_count(), limit)
                    self.assertGreaterEqual(
                        imagehub._forward_close_pending_count(), 1)
                    release.set()
                    self.assertTrue(await _wait_until(
                        lambda: (imagehub._forward_active_count() == before
                                 and close_calls["n"] >= limit - before),
                        timeout=3.0))
                    self.assertGreaterEqual(close_calls["n"], limit - before)
                    self.assertEqual(imagehub._forward_active_count(), before)
                    self.assertEqual(
                        imagehub._forward_close_pending_count(), 0)
            finally:
                release.set()
                stop_tick.set()
                await tick_task

        asyncio.run(run())

    def test_forward_admission_is_atomic_reservation(self):
        before = imagehub._forward_active_count()
        limit = before + 5
        results = []
        rlock = threading.Lock()
        barrier = threading.Barrier(20)

        def worker():
            barrier.wait(2)
            ok = imagehub._forward_try_admit()
            with rlock:
                results.append(ok)

        with mock.patch.object(imagehub, "_FORWARD_INFLIGHT_MAX", limit):
            try:
                threads = [threading.Thread(target=worker, daemon=True)
                           for _ in range(20)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(2)
                self.assertEqual(sum(1 for r in results if r), 5)
                self.assertEqual(imagehub._forward_active_count(), limit)
            finally:
                for _ in range(imagehub._forward_active_count() - before):
                    imagehub._forward_active_dec()
        self.assertEqual(imagehub._forward_active_count(), before)

    def test_fallback_close_pool_bounded_under_admission(self):
        before = imagehub._forward_active_count()
        limit = before + 4
        release = threading.Event()
        lock = threading.Lock()
        close_calls = {"n": 0}
        close_started = threading.Event()
        opened = {"n": 0}

        class _BlockingCloseResp:
            status = 200
            headers = {"Content-Type": "application/json"}

            def __init__(self):
                self._chunks = [b'{"ok":true}']

            def read(self, n=-1):
                assert isinstance(n, int) and n > 0
                if self._chunks:
                    return self._chunks.pop(0)
                return b""

            def close(self):
                with lock:
                    close_calls["n"] += 1
                close_started.set()
                release.wait(5)

        class _PerReqOpener:
            def open(self, req, timeout=None):
                with lock:
                    opened["n"] += 1
                return _BlockingCloseResp()

        async def run():
            ticks = {"n": 0}
            stop_tick = asyncio.Event()

            async def ticker():
                while not stop_tick.is_set():
                    ticks["n"] += 1
                    await asyncio.sleep(0.005)

            tick_task = asyncio.create_task(ticker())
            try:
                with mock.patch.object(
                        imagehub, "_FORWARD_INFLIGHT_MAX", limit), \
                        mock.patch.object(
                            imagehub._FORWARD_CLOSE_POOL, "submit",
                            side_effect=RuntimeError("main pool down")), \
                        mock.patch.object(imagehub, "_AGENT_OPENER",
                                          _PerReqOpener()):
                    for _ in range(limit - before):
                        req, _ = _make_request(
                            "/v1/images/generations", method="POST",
                            chunks=[b'{"prompt":"x"}'],
                            headers={"Content-Type": "application/json"},
                            session={"user": {"id": "1",
                                              "username": "alice"}})
                        r = await imagehub._center_forward(
                            req, lambda r: (_ for _ in ()).throw(
                                AssertionError("call_next should not run")))
                        body = await _collect_response(r)
                        self.assertEqual(r.status_code, 200)
                        self.assertEqual(body, b'{"ok":true}')
                    self.assertEqual(opened["n"], limit - before)
                    self.assertEqual(imagehub._forward_active_count(), limit)
                    self.assertTrue(await _wait_until(
                        lambda: close_started.is_set(), timeout=0.5))
                    self.assertLessEqual(
                        imagehub._forward_close_pending_count(),
                        limit - before)
                    start_ticks = ticks["n"]
                    await asyncio.sleep(0.06)
                    self.assertGreater(ticks["n"], start_ticks)
                    self.assertEqual(imagehub._forward_active_count(), limit)
                    req, _ = _make_request(
                        "/v1/images/generations", method="POST",
                        chunks=[b'{"prompt":"x"}'],
                        headers={"Content-Type": "application/json"},
                        session={"user": {"id": "1", "username": "alice"}})
                    r = await imagehub._center_forward(
                        req, lambda r: (_ for _ in ()).throw(
                            AssertionError("call_next should not run")))
                    self.assertEqual(r.status_code, 503)
                    self.assertEqual(opened["n"], limit - before)
                    release.set()
                    self.assertTrue(await _wait_until(
                        lambda: (imagehub._forward_active_count() == before
                                 and close_calls["n"] >= limit - before),
                        timeout=3.0))
                    self.assertGreaterEqual(close_calls["n"], limit - before)
                    self.assertEqual(imagehub._forward_active_count(), before)
                    self.assertEqual(
                        imagehub._forward_close_pending_count(), 0)
            finally:
                release.set()
                stop_tick.set()
                await tick_task

        asyncio.run(run())
        self.assertEqual(imagehub._forward_active_count(), before)

    def test_thread_creation_failure_close_not_run_on_event_loop(self):
        before = imagehub._forward_active_count()
        release = threading.Event()
        close_started = threading.Event()
        close_calls = {"n": 0}

        class _BlockingCloseResp:
            status = 200
            headers = {"Content-Type": "application/json"}

            def __init__(self):
                self._chunks = [b'{"ok":true}']

            def read(self, n=-1):
                assert isinstance(n, int) and n > 0
                if self._chunks:
                    return self._chunks.pop(0)
                return b""

            def close(self):
                close_calls["n"] += 1
                close_started.set()
                release.wait(5)

        resp_obj = _BlockingCloseResp()

        def watchdog():
            time.sleep(1.5)
            release.set()

        threading.Thread(target=watchdog, daemon=True).start()

        async def run():
            with mock.patch.object(
                    imagehub, "_AGENT_OPENER", _Opener(resp_obj)):
                req, _ = _make_request(
                    "/v1/images/generations", method="POST",
                    chunks=[b'{"prompt":"x"}'],
                    headers={"Content-Type": "application/json"},
                    session={"user": {"id": "1", "username": "alice"}})
                response = await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            self.assertEqual(imagehub._forward_active_count(), before + 1)
            ticks = {"n": 0}
            stop_tick = asyncio.Event()

            async def ticker():
                while not stop_tick.is_set():
                    ticks["n"] += 1
                    await asyncio.sleep(0.005)

            tick_task = asyncio.create_task(ticker())
            try:
                with mock.patch.object(
                        imagehub._FORWARD_CLOSE_POOL, "_ensure_started",
                        side_effect=RuntimeError("thread start failed")), \
                        mock.patch.object(
                            imagehub._FORWARD_CLOSE_FALLBACK_POOL,
                            "_ensure_started",
                            side_effect=RuntimeError("thread start failed")), \
                        mock.patch.object(
                            imagehub.threading, "Thread",
                            side_effect=RuntimeError("thread start failed")):
                    t0 = time.monotonic()
                    await response.body_iterator.aclose()
                    self.assertLess(time.monotonic() - t0, 0.2)
                    self.assertTrue(await _wait_until(
                        lambda: close_started.is_set(), timeout=0.5))
                    start_ticks = ticks["n"]
                    await asyncio.sleep(0.06)
                    self.assertGreater(ticks["n"], start_ticks)
                    self.assertEqual(imagehub._forward_active_count(),
                                     before + 1)
                    release.set()
                    self.assertTrue(await _wait_until(
                        lambda: imagehub._forward_active_count() == before,
                        timeout=2.0))
            finally:
                release.set()
                stop_tick.set()
                await tick_task

        asyncio.run(run())
        self.assertGreaterEqual(close_calls["n"], 1)
        self.assertEqual(imagehub._forward_active_count(), before)

    def test_close_pool_startup_failure_falls_back_and_keeps_count(self):
        class BlockingCloseResp(_StreamResp):
            def __init__(self):
                super().__init__([b"ok"],
                                 headers={"Content-Type": "text/plain"})
                self.close_started = threading.Event()
                self.close_release = threading.Event()
                self.close_calls = 0

            def close(self):
                self.close_calls += 1
                self.close_started.set()
                self.close_release.wait(5)

        resp_obj = BlockingCloseResp()
        opener = _Opener(resp_obj)
        before = imagehub._forward_active_count()

        def watchdog():
            time.sleep(1.5)
            resp_obj.close_release.set()

        threading.Thread(target=watchdog, daemon=True).start()

        async def run():
            try:
                with mock.patch.object(
                        imagehub._FORWARD_CLOSE_POOL, "_ensure_started",
                        side_effect=RuntimeError("thread start failed")), \
                        mock.patch.object(imagehub, "_AGENT_OPENER", opener):
                    req, _ = _make_request(
                        "/v1/images/generations", method="POST",
                        chunks=[b'{"prompt":"x"}'],
                        headers={"Content-Type": "application/json"},
                        session={"user": {"id": "1", "username": "alice"}})
                    r = await imagehub._center_forward(
                        req, lambda r: (_ for _ in ()).throw(
                            AssertionError("call_next should not run")))
                    body = await _collect_response(r)
                    self.assertEqual(body, b"ok")
                    # 启动故障也要保底后台 close；close 阻塞时计数不得归零
                    self.assertTrue(await _wait_until(
                        lambda: resp_obj.close_started.is_set(),
                        timeout=1.0))
                    self.assertEqual(imagehub._forward_active_count(),
                                     before + 1)
                    resp_obj.close_release.set()
                    self.assertTrue(await _wait_until(
                        lambda: imagehub._forward_active_count() == before,
                        timeout=1.0))
            finally:
                resp_obj.close_release.set()
                await asyncio.sleep(0.05)

        asyncio.run(run())
        self.assertEqual(resp_obj.close_calls, 1)
        self.assertEqual(imagehub._forward_active_count(), before)

    def test_anonymous_readonly_declared_body_rejected_before_read(self):
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        req, state = _make_request(
            "/api/status", method="GET", chunks=[b"x" * 1024],
            headers={"Content-Type": "application/json",
                     "Content-Length": str(2 * 1024 * 1024)})
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go():
                return await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            r = asyncio.run(go())
        self.assertIn(r.status_code, (401, 413))
        self.assertEqual(state["calls"], 0)
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_anonymous_readonly_actual_body_rejected_without_disk(self):
        fs = _fs()
        self.budget.disk_budget = 4 * fs.MIB
        self.budget.domain_disk_budget = 4 * fs.MIB
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        req, _ = _make_request(
            "/api/status", method="GET",
            chunks=[b"a" * fs.MIB, b"b" * 100],
            headers={"Content-Type": "application/json"})
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go():
                return await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            r = asyncio.run(go())
        self.assertIn(r.status_code, (401, 413))
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

        # 小实际 body 也不得匿名转发
        req2, _ = _make_request(
            "/api/status", method="GET", chunks=[b"abc"],
            headers={"Content-Type": "application/json"})
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            async def go2():
                return await imagehub._center_forward(
                    req2, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
            r2 = asyncio.run(go2())
        self.assertIn(r2.status_code, (401, 413))
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)

    def test_anonymous_readonly_no_body_still_allowed(self):
        opened = []
        before = imagehub._forward_active_count()

        async def go(method, path, chunks, headers=None):
            resp = _StreamResp([b'{"ok":true}'],
                               headers={"Content-Type": "application/json"})
            opener = _Opener(resp)
            req, _ = _make_request(path, method=method, chunks=chunks,
                                   headers=headers or {})
            with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
                r = await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
                body = await _collect_response(r)
                self.assertTrue(await _wait_until(
                    lambda: imagehub._forward_active_count() == before))
                self.assertEqual(openers_count := len(opener.requests), 1)
                opened.append(openers_count)
                return r, body

        r, body = asyncio.run(go("GET", "/api/status", []))
        self.assertEqual(r.status_code, 200)
        self.assertEqual(body, b'{"ok":true}')
        r2, body2 = asyncio.run(go(
            "GET", "/api/status", [],
            headers={"Content-Length": "0"}))
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(body2, b'{"ok":true}')
        r3, body3 = asyncio.run(go("HEAD", "/api/models", []))
        self.assertEqual(r3.status_code, 200)
        self.assertEqual(body3, b'{"ok":true}')
        self.assertEqual(opened, [1, 1, 1])
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_anonymous_slow_body_per_ip_cap_not_global_and_auth_admitted(self):
        before = imagehub._forward_active_count()
        ip1 = "10.9.8.7"
        ip2 = "10.9.8.8"
        per_ip = 3
        release = asyncio.Event()
        started = []

        class _OpenerAuth:
            def __init__(self):
                self.calls = 0

            def open(self, req, timeout=None):
                self.calls += 1
                return _StreamResp([b'{"ok":true}'],
                                   headers={"Content-Type": "application/json"})

        opener = _OpenerAuth()

        async def run():
            tasks = []
            try:
                with mock.patch.object(
                        imagehub, "_FORWARD_INFLIGHT_MAX", before + 10), \
                        mock.patch.object(
                            imagehub, "_FORWARD_ANON_PER_IP_MAX", per_ip), \
                        mock.patch.object(imagehub, "_AGENT_OPENER", opener):
                    for _ in range(per_ip):
                        ev = asyncio.Event()
                        started.append(ev)
                        req = _make_slow_anon_request(
                            "/v1/images/generations", ip1, ev, release,
                            headers={"Content-Type": "application/json"})
                        tasks.append(asyncio.create_task(
                            imagehub._center_forward(
                                req, lambda r: (_ for _ in ()).throw(
                                    AssertionError("call_next should not run")))))
                        self.assertTrue(await _wait_until(ev.is_set))
                    self.assertEqual(imagehub._forward_active_count(),
                                     before + per_ip)
                    self.assertEqual(imagehub._forward_anon_active_count(),
                                     per_ip)
                    self.assertEqual(
                        imagehub._forward_per_ip_active(ip1), per_ip)
                    # 同一 IP 超出匿名/body-key 来源上限：503/429，且不读体、不建上游
                    req_over, state_over = _make_request(
                        "/v1/images/generations", method="POST",
                        chunks=[b'{"prompt":"x"}'],
                        headers={"Content-Type": "application/json"},
                        client=(ip1, 50001))
                    r_over = await imagehub._center_forward(
                        req_over, lambda r: (_ for _ in ()).throw(
                            AssertionError("call_next should not run")))
                    self.assertIn(r_over.status_code, (429, 503))
                    self.assertEqual(state_over["calls"], 0)
                    self.assertEqual(imagehub._forward_active_count(),
                                     before + per_ip)
                    self.assertEqual(
                        imagehub._forward_per_ip_active(ip1), per_ip)
                    # 另一 IP 独立桶仍可准入
                    ev2 = asyncio.Event()
                    started.append(ev2)
                    req_ip2 = _make_slow_anon_request(
                        "/v1/images/generations", ip2, ev2, release,
                        headers={"Content-Type": "application/json"})
                    tasks.append(asyncio.create_task(
                        imagehub._center_forward(
                            req_ip2, lambda r: (_ for _ in ()).throw(
                                AssertionError("call_next should not run")))))
                    self.assertTrue(await _wait_until(ev2.is_set))
                    self.assertEqual(imagehub._forward_per_ip_active(ip2), 1)
                    self.assertEqual(imagehub._forward_active_count(),
                                     before + per_ip + 1)
                    # 认证请求即使来自同一满额 IP 仍按全局512准入
                    req_auth, _ = _make_request(
                        "/v1/images/generations", method="POST",
                        chunks=[b'{"prompt":"x"}'],
                        headers={"Content-Type": "application/json"},
                        client=(ip1, 50002),
                        session={"user": {"id": "1", "username": "alice"}})
                    r_auth = await imagehub._center_forward(
                        req_auth, lambda r: (_ for _ in ()).throw(
                            AssertionError("call_next should not run")))
                    body_auth = await _collect_response(r_auth)
                    self.assertEqual(r_auth.status_code, 200)
                    self.assertEqual(body_auth, b'{"ok":true}')
                    self.assertTrue(await _wait_until(
                        lambda: imagehub._forward_active_count()
                        == before + per_ip + 1))
                    self.assertEqual(opener.calls, 1)
            finally:
                release.set()
                if tasks:
                    results = await asyncio.gather(*tasks,
                                                   return_exceptions=True)
                    for r in results:
                        self.assertIsNotNone(r)
            self.assertTrue(await _wait_until(
                lambda: imagehub._forward_active_count() == before))
            self.assertEqual(imagehub._forward_anon_active_count(), 0)
            self.assertEqual(imagehub._forward_per_ip_active(ip1), 0)
            self.assertEqual(imagehub._forward_per_ip_active(ip2), 0)
            self.assertEqual(imagehub._forward_ip_active_total(), 0)

        asyncio.run(run())

    def test_anonymous_readonly_no_body_per_ip_release_after_close(self):
        before = imagehub._forward_active_count()
        ip = "10.9.8.9"
        release = threading.Event()
        close_started = threading.Event()
        close_calls = {"n": 0}

        class _BlockingCloseResp:
            status = 200
            headers = {"Content-Type": "application/json"}

            def __init__(self):
                self._chunks = [b'{"ok":true}']

            def read(self, n=-1):
                assert isinstance(n, int) and n > 0
                if self._chunks:
                    return self._chunks.pop(0)
                return b""

            def close(self):
                close_calls["n"] += 1
                close_started.set()
                release.wait(5)

        resp_obj = _BlockingCloseResp()
        opener = _Opener(resp_obj)

        async def run():
            try:
                with mock.patch.object(
                        imagehub, "_FORWARD_ANON_PER_IP_MAX", 2), \
                        mock.patch.object(imagehub, "_AGENT_OPENER", opener):
                    req, _ = _make_request(
                        "/api/status", method="GET", chunks=[],
                        client=(ip, 50003))
                    r = await imagehub._center_forward(
                        req, lambda r: (_ for _ in ()).throw(
                            AssertionError("call_next should not run")))
                    body = await _collect_response(r)
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(body, b'{"ok":true}')
                    self.assertTrue(await _wait_until(
                        lambda: close_started.is_set(), timeout=0.5))
                    # close 完成前 per-IP 与 global 计数都不释放
                    self.assertEqual(imagehub._forward_per_ip_active(ip), 1)
                    self.assertEqual(imagehub._forward_anon_active_count(), 1)
                    self.assertEqual(imagehub._forward_active_count(),
                                     before + 1)
                    release.set()
                    self.assertTrue(await _wait_until(
                        lambda: (imagehub._forward_active_count() == before
                                 and close_calls["n"] >= 1), timeout=2.0))
                    self.assertEqual(imagehub._forward_per_ip_active(ip), 0)
                    self.assertEqual(imagehub._forward_anon_active_count(), 0)
                    self.assertEqual(imagehub._forward_ip_active_total(), 0)
            finally:
                release.set()
                await asyncio.sleep(0.05)

        asyncio.run(run())

    def test_per_ip_atomic_race_and_release_cleanup(self):
        before = imagehub._forward_active_count()
        ip = "10.9.8.10"
        results = []
        rlock = threading.Lock()
        barrier = threading.Barrier(20)

        def worker():
            barrier.wait(2)
            ok = imagehub._forward_try_admit(
                authenticated=False, client_ip=ip)
            with rlock:
                results.append(ok)

        with mock.patch.object(imagehub, "_FORWARD_ANON_PER_IP_MAX", 5):
            try:
                threads = [threading.Thread(target=worker, daemon=True)
                           for _ in range(20)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(2)
                self.assertEqual(sum(1 for r in results if r), 5)
                self.assertEqual(imagehub._forward_active_count(), before + 5)
                self.assertEqual(imagehub._forward_anon_active_count(), 5)
                self.assertEqual(imagehub._forward_per_ip_active(ip), 5)
            finally:
                for _ in range(imagehub._forward_anon_active_count()):
                    imagehub._forward_release_admit(
                        authenticated=False, client_ip=ip)
        self.assertEqual(imagehub._forward_active_count(), before)
        self.assertEqual(imagehub._forward_anon_active_count(), 0)
        self.assertEqual(imagehub._forward_per_ip_active(ip), 0)
        self.assertEqual(imagehub._forward_ip_active_total(), 0)

    def test_anonymous_many_ips_reserve_global_for_authenticated(self):
        before = imagehub._forward_active_count()
        limit = before + 8
        release = asyncio.Event()
        started = []

        async def run():
            tasks = []
            try:
                with mock.patch.object(
                        imagehub, "_FORWARD_INFLIGHT_MAX", limit), \
                        mock.patch.object(
                            imagehub, "_FORWARD_ANON_PER_IP_MAX", 32), \
                        mock.patch.object(
                            imagehub, "_FORWARD_AUTH_RESERVE", 2), \
                        mock.patch.object(
                            imagehub, "_AGENT_OPENER",
                            _Opener(_StreamResp([b'{"ok":true}']))):
                    for i in range(6):
                        ip = f"10.20.0.{i + 1}"
                        ev = asyncio.Event()
                        started.append(ev)
                        req = _make_slow_anon_request(
                            "/v1/images/generations", ip, ev, release,
                            headers={"Content-Type": "application/json"})
                        tasks.append(asyncio.create_task(
                            imagehub._center_forward(
                                req, lambda r: (_ for _ in ()).throw(
                                    AssertionError("call_next should not run")))))
                        self.assertTrue(await _wait_until(ev.is_set))
                    self.assertEqual(imagehub._forward_active_count(), limit - 2)
                    self.assertEqual(imagehub._forward_anon_active_count(), 6)
                    # 第 7 个不同来源匿名请求被保留额度拒绝
                    req7, state7 = _make_request(
                        "/v1/images/generations", method="POST",
                        chunks=[b'{"prompt":"x"}'],
                        headers={"Content-Type": "application/json"},
                        client=("10.20.0.99", 50000))
                    r7 = await imagehub._center_forward(
                        req7, lambda r: (_ for _ in ()).throw(
                            AssertionError("call_next should not run")))
                    self.assertIn(r7.status_code, (429, 503))
                    self.assertEqual(state7["calls"], 0)
                    # 认证请求仍可使用保留名额，且全局 8 上限仍生效
                    auth_resp = _Opener(_StreamResp([b'{"ok":true}']))
                    with mock.patch.object(imagehub, "_AGENT_OPENER",
                                           auth_resp):
                        req_a, _ = _make_request(
                            "/v1/images/generations", method="POST",
                            chunks=[b'{"prompt":"x"}'],
                            headers={"Content-Type": "application/json"},
                            session={"user": {"id": "1",
                                              "username": "alice"}})
                        ra = await imagehub._center_forward(
                            req_a, lambda r: (_ for _ in ()).throw(
                                AssertionError("call_next should not run")))
                        body_a = await _collect_response(ra)
                        self.assertEqual(ra.status_code, 200)
                        self.assertEqual(body_a, b'{"ok":true}')
                        self.assertEqual(len(auth_resp.requests), 1)
                    self.assertTrue(await _wait_until(
                        lambda: imagehub._forward_active_count()
                        == before + 6))
            finally:
                release.set()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
            self.assertTrue(await _wait_until(
                lambda: imagehub._forward_active_count() == before))
            self.assertEqual(imagehub._forward_anon_active_count(), 0)
            self.assertEqual(imagehub._forward_ip_active_total(), 0)

        asyncio.run(run())

    def test_global_inflight_default_512_still_configured(self):
        self.assertEqual(imagehub._FORWARD_INFLIGHT_MAX, 512)

    def test_slow_auth_holds_temp_slot_bounded_by_global_limit(self):
        before = imagehub._forward_active_count()
        limit = before + 2
        gate = threading.Event()
        entered = threading.Event()
        lock = threading.Lock()
        auth_calls = {"n": 0}
        opened = {"n": 0}

        class _FakeOpener:
            def open(self, req, timeout=None):
                with lock:
                    opened["n"] += 1
                return _StreamResp([b'{"ok":true}'],
                                   headers={"Content-Type": "application/json"})

        def slow_auth(req, body=None):
            with lock:
                auth_calls["n"] += 1
                if auth_calls["n"] >= 2:
                    entered.set()
            gate.wait(5)
            return True

        results = {}

        def run_one(idx):
            async def go():
                req, _ = _make_request(
                    "/v1/images/generations", method="POST",
                    chunks=[b'{"prompt":"x"}'],
                    headers={"Content-Type": "application/json"},
                    client=(f"10.30.0.{idx}", 50000))
                r = await imagehub._center_forward(
                    req, lambda r: (_ for _ in ()).throw(
                        AssertionError("call_next should not run")))
                if isinstance(r, StreamingResponse):
                    body = await _collect_response(r)
                    return r.status_code, body
                return r.status_code, None
            try:
                results[idx] = asyncio.run(go())
            except Exception as e:
                results[idx] = ("err", repr(e))

        with mock.patch.object(imagehub, "_FORWARD_INFLIGHT_MAX", limit), \
                mock.patch.object(imagehub, "_forward_auth_ok",
                                  side_effect=slow_auth), \
                mock.patch.object(imagehub, "_AGENT_OPENER", _FakeOpener()):
            try:
                threads = [threading.Thread(target=run_one, args=(i,),
                                            daemon=True)
                           for i in range(2)]
                for t in threads:
                    t.start()
                self.assertTrue(entered.wait(2.0))
                # 临时全局槽在鉴权期间计入 active，deploy gate 不空闲
                self.assertEqual(imagehub._forward_active_count(), limit)
                # 已达到临时全局上限：新请求不进入鉴权、不读体、不建上游
                req3, state3 = _make_request(
                    "/v1/images/generations", method="POST",
                    chunks=[b'{"prompt":"x"}'],
                    headers={"Content-Type": "application/json"},
                    client=("10.30.0.99", 50000))

                async def go3():
                    return await imagehub._center_forward(
                        req3, lambda r: (_ for _ in ()).throw(
                            AssertionError("call_next should not run")))
                r3 = asyncio.run(go3())
                self.assertEqual(r3.status_code, 503)
                self.assertEqual(state3["calls"], 0)
                self.assertEqual(auth_calls["n"], 2)
                self.assertEqual(opened["n"], 0)
                self.assertEqual(imagehub._forward_active_count(), limit)
            finally:
                gate.set()
            for t in threads:
                t.join(3)
            deadline = time.monotonic() + 2.0
            while (imagehub._forward_active_count() != before
                   and time.monotonic() < deadline):
                time.sleep(0.005)
        self.assertEqual(imagehub._forward_active_count(), before)
        self.assertEqual(results[0][0], 200)
        self.assertEqual(results[1][0], 200)
        self.assertEqual(opened["n"], 2)
        self.assertEqual(imagehub._forward_anon_active_count(), 0)
        self.assertEqual(imagehub._forward_ip_active_total(), 0)

    def test_classification_failure_releases_temp_slot_once(self):
        imagehub._forward_active_inc()
        baseline = imagehub._forward_active_count()
        try:
            with mock.patch.object(
                    imagehub, "_forward_auth_ok",
                    side_effect=RuntimeError("auth db down")):
                req, state = _make_request(
                    "/v1/images/generations", method="POST",
                    chunks=[b'{"prompt":"x"}'],
                    headers={"Content-Type": "application/json"},
                    client=("10.31.0.1", 50000))
                with self.assertRaises(RuntimeError):
                    asyncio.run(imagehub._center_forward(
                        req, lambda r: (_ for _ in ()).throw(
                            AssertionError("call_next should not run"))))
                self.assertEqual(state["calls"], 0)
            self.assertEqual(imagehub._forward_active_count(), baseline)
            self.assertEqual(imagehub._forward_anon_active_count(), 0)
            self.assertEqual(imagehub._forward_ip_active_total(), 0)
        finally:
            imagehub._forward_active_dec()
        self.assertEqual(imagehub._forward_active_count(), baseline - 1)

    def test_conversion_failure_releases_temp_slot_once_no_leak(self):
        before = imagehub._forward_active_count()
        ip = "10.31.0.2"
        release = asyncio.Event()
        started = asyncio.Event()

        async def run():
            ev = asyncio.Event()
            req = _make_slow_anon_request(
                "/v1/images/generations", ip, ev, release,
                headers={"Content-Type": "application/json"})
            task = asyncio.create_task(imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(
                    AssertionError("call_next should not run"))))
            try:
                with mock.patch.object(
                        imagehub, "_FORWARD_ANON_PER_IP_MAX", 1):
                    self.assertTrue(await _wait_until(ev.is_set))
                    self.assertEqual(imagehub._forward_per_ip_active(ip), 1)
                    self.assertEqual(imagehub._forward_active_count(),
                                     before + 1)
                    req2, state2 = _make_request(
                        "/v1/images/generations", method="POST",
                        chunks=[b'{"prompt":"x"}'],
                        headers={"Content-Type": "application/json"},
                        client=(ip, 50001))
                    r2 = await imagehub._center_forward(
                        req2, lambda r: (_ for _ in ()).throw(
                            AssertionError("call_next should not run")))
                    self.assertEqual(r2.status_code, 429)
                    self.assertEqual(state2["calls"], 0)
                    # 转换失败释放临时全局槽，仅剩第一个匿名请求
                    self.assertEqual(imagehub._forward_active_count(),
                                     before + 1)
                    self.assertEqual(imagehub._forward_anon_active_count(), 1)
                    self.assertEqual(imagehub._forward_per_ip_active(ip), 1)
            finally:
                release.set()
                await asyncio.gather(task, return_exceptions=True)
            self.assertTrue(await _wait_until(
                lambda: imagehub._forward_active_count() == before))
            self.assertEqual(imagehub._forward_anon_active_count(), 0)
            self.assertEqual(imagehub._forward_per_ip_active(ip), 0)
            self.assertEqual(imagehub._forward_ip_active_total(), 0)

        asyncio.run(run())

    def test_body_key_success_converts_anon_to_auth_and_frees_per_ip(self):
        before = imagehub._forward_active_count()
        ip = "10.32.0.5"
        release_close = threading.Event()
        close_started = threading.Event()
        opened = {"n": 0}

        class _BlockingCloseResp:
            status = 200
            headers = {"Content-Type": "application/json"}

            def __init__(self):
                self._chunks = [b'{"ok":true}']

            def read(self, n=-1):
                assert isinstance(n, int) and n > 0
                if self._chunks:
                    return self._chunks.pop(0)
                return b""

            def close(self):
                close_started.set()
                release_close.wait(5)

        class _Opener:
            def open(self, req, timeout=None):
                opened["n"] += 1
                return _BlockingCloseResp()

        body = json.dumps({"prompt": "x", "apikey": self.KEY}).encode()
        release_slow = asyncio.Event()

        async def run():
            slow_ev = asyncio.Event()
            slow_task = None
            try:
                with mock.patch.object(
                        imagehub, "_FORWARD_ANON_PER_IP_MAX", 1), \
                        mock.patch.object(imagehub, "_AGENT_OPENER",
                                          _Opener()):
                    req, _ = _make_request(
                        "/v1/images/generations", method="POST",
                        chunks=[body],
                        headers={"Content-Type": "application/json"},
                        client=(ip, 50000))
                    r = await imagehub._center_forward(
                        req, lambda r: (_ for _ in ()).throw(
                            AssertionError("call_next should not run")))
                    rb = await _collect_response(r)
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(rb, b'{"ok":true}')
                    self.assertTrue(await _wait_until(
                        lambda: close_started.is_set(), timeout=0.5))
                    # body key 验证成功后已转认证全局槽：anon/IP 归零但 active 保持1
                    self.assertEqual(imagehub._forward_active_count(),
                                     before + 1)
                    self.assertEqual(imagehub._forward_anon_active_count(), 0)
                    self.assertEqual(imagehub._forward_per_ip_active(ip), 0)
                    self.assertEqual(imagehub._forward_ip_active_total(), 0)
                    # per-IP 槽已释放：同 IP 新匿名慢请求现在可以准入
                    slow_req = _make_slow_anon_request(
                        "/v1/images/generations", ip, slow_ev, release_slow,
                        headers={"Content-Type": "application/json"})
                    slow_task = asyncio.create_task(
                        imagehub._center_forward(
                            slow_req,
                            lambda r: (_ for _ in ()).throw(
                                AssertionError("call_next should not run"))))
                    self.assertTrue(await _wait_until(slow_ev.is_set))
                    self.assertTrue(await _wait_until(
                        lambda: imagehub._forward_per_ip_active(ip) == 1))
                    self.assertEqual(imagehub._forward_active_count(),
                                     before + 2)
                    self.assertEqual(imagehub._forward_anon_active_count(), 1)
                    release_close.set()
                    release_slow.set()
                    await asyncio.gather(slow_task, return_exceptions=True)
                    self.assertTrue(await _wait_until(
                        lambda: imagehub._forward_active_count() == before
                        and close_started.is_set()))
                    self.assertEqual(imagehub._forward_anon_active_count(), 0)
                    self.assertEqual(imagehub._forward_per_ip_active(ip), 0)
                    self.assertEqual(imagehub._forward_ip_active_total(), 0)
            finally:
                release_close.set()
                release_slow.set()
                if slow_task is not None:
                    await asyncio.gather(slow_task, return_exceptions=True)
                await asyncio.sleep(0.05)

        asyncio.run(run())
        self.assertEqual(opened["n"], 1)
        self.assertEqual(imagehub._forward_active_count(), before)

    def test_anonymous_cancel_during_slow_body_cleans_per_ip(self):
        before = imagehub._forward_active_count()
        ip = "10.33.0.1"

        async def run():
            release = asyncio.Event()
            started = asyncio.Event()
            req = _make_slow_anon_request(
                "/v1/images/generations", ip, started, release,
                headers={"Content-Type": "application/json"})
            task = asyncio.create_task(imagehub._center_forward(
                req, lambda r: (_ for _ in ()).throw(
                    AssertionError("call_next should not run"))))
            try:
                self.assertTrue(await _wait_until(started.is_set))
                self.assertEqual(imagehub._forward_active_count(), before + 1)
                self.assertEqual(imagehub._forward_anon_active_count(), 1)
                self.assertEqual(imagehub._forward_per_ip_active(ip), 1)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            finally:
                release.set()
                await asyncio.sleep(0.02)
            self.assertEqual(imagehub._forward_active_count(), before)
            self.assertEqual(imagehub._forward_anon_active_count(), 0)
            self.assertEqual(imagehub._forward_per_ip_active(ip), 0)
            self.assertEqual(imagehub._forward_ip_active_total(), 0)

        asyncio.run(run())

    def test_body_key_large_json_anon_until_validated_then_auth_counts(self):
        fs = _fs()
        self.budget.memory_threshold = fs.MIB
        self.budget.disk_budget = 16 * fs.MIB
        self.budget.domain_disk_budget = 16 * fs.MIB
        before = imagehub._forward_active_count()
        ip = "10.41.0.1"
        release_close = threading.Event()
        close_started = threading.Event()
        opened = {}

        class _BlockingCloseResp:
            status = 200
            headers = {"Content-Type": "application/json"}

            def __init__(self):
                self._chunks = [b'{"ok":true}']

            def read(self, n=-1):
                assert isinstance(n, int) and n > 0
                if self._chunks:
                    return self._chunks.pop(0)
                return b""

            def close(self):
                close_started.set()
                release_close.wait(5)

        class _CaptureOpener:
            def open(self, req, timeout=None):
                opened["body"] = _read_req_data(req)
                return _BlockingCloseResp()

        first = b'{"image":"' + b"A" * (1500 * 1024)
        second = b'","apikey":"' + self.KEY.encode() + b'"}'
        full_body = first + second
        started = asyncio.Event()
        release_body = asyncio.Event()

        async def receive():
            await asyncio.Event().wait()
            return {"type": "http.disconnect"}

        scope = {
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": "POST",
            "scheme": "http", "path": "/v1/images/generations",
            "raw_path": b"/v1/images/generations",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": (ip, 50000), "server": ("127.0.0.1", 5569),
            "session": {},
        }

        class _SlowLargeRequest(Request):
            async def stream(self):
                started.set()
                yield first
                await release_body.wait()
                yield second

        async def run():
            try:
                with mock.patch.object(imagehub, "_AGENT_OPENER",
                                       _CaptureOpener()):
                    req = _SlowLargeRequest(scope, receive)
                    task = asyncio.create_task(imagehub._center_forward(
                        req, lambda r: (_ for _ in ()).throw(
                            AssertionError("call_next should not run"))))
                    self.assertTrue(await _wait_until(started.is_set))
                    # 校验前按匿名/IP 计数
                    self.assertEqual(imagehub._forward_active_count(),
                                     before + 1)
                    self.assertEqual(imagehub._forward_anon_active_count(), 1)
                    self.assertEqual(imagehub._forward_per_ip_active(ip), 1)
                    release_body.set()
                    r = await task
                    self.assertEqual(r.status_code, 200)
                    rb = await _collect_response(r)
                    self.assertEqual(rb, b'{"ok":true}')
                    self.assertTrue(await _wait_until(
                        lambda: close_started.is_set(), timeout=1.0))
                    # 验证成功后转认证：anon/IP 归零但 active 保持1
                    self.assertEqual(imagehub._forward_active_count(),
                                     before + 1)
                    self.assertEqual(imagehub._forward_anon_active_count(), 0)
                    self.assertEqual(imagehub._forward_per_ip_active(ip), 0)
                    self.assertEqual(imagehub._forward_ip_active_total(), 0)
                    self.assertEqual(opened.get("body"), full_body)
                    release_close.set()
                    self.assertTrue(await _wait_until(
                        lambda: imagehub._forward_active_count() == before,
                        timeout=2.0))
            finally:
                release_body.set()
                release_close.set()
                await asyncio.sleep(0.05)

        asyncio.run(run())
        self.assertEqual(imagehub._forward_active_count(), before)
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(self.budget.domain_used("IMG"), 0)
        self.assertEqual(os.listdir(self.dir), [])

    # ================= Task 5b：安全审查回补（R1–R4） =================
    def _big_json(self, mib, key=None, fill="A"):
        """约 mib MiB 的 JSON：大 base64 风格字符串在前，apikey 在后。"""
        fs = _fs()
        obj = {"model": "qwen", "image": fill * (mib * fs.MIB - 4096)}
        if key is not None:
            obj["apikey"] = key
        return json.dumps(obj, ensure_ascii=False).encode("utf-8")

    def _anon_json(self, mib, key, fill=b"B"):
        """约 mib MiB 的原始 JSON 字节（不经 json.dumps），apikey 在末尾。"""
        fs = _fs()
        return (b'{"image":"' + fill * (mib * fs.MIB - 128)
                + b'","apikey":"' + key.encode() + b'"}')

    @staticmethod
    def _chunks(body, size=262144):
        return [body[i:i + size] for i in range(0, len(body), size)]

    def test_client_x_aster_trusted_headers_stripped_on_all_forward_paths(self):
        """R1/T1：客户端自带的 8 个 x-aster-* 受信头（大小写混合）经中心转发
        一律剥离，其它普通头照常透传；与域/路径/鉴权方式无关。"""
        trusted = ["X-Aster-Model", "x-aster-group-id", "X-ASTER-GPUS",
                   "X-Aster-Workers", "x-Aster-Mem-Budget-Mb",
                   "X-Aster-Placement-Id", "X-Aster-Request-Id",
                   "x-Aster-Attempt-Id"]
        self.assertEqual(len(trusted), 8)
        session = {"user": {"id": "1", "username": "alice"}}
        before = imagehub._forward_active_count()
        cases = [(("/v1/images/generations", "POST"), session, None),
                 (("/api/video/generations", "POST"), session, None),
                 (("/api/tts/speak", "POST"), session, None),
                 (("/v1/audio/transcriptions", "POST"), session, None),
                 (("/api/tts/voices", "GET"), session, None),
                 (("/video/a.mp4", "GET"), session, None),
                 (("/api/video/generations", "POST"), None, self.KEY)]
        for (path, method), sess, body_key in cases:
            opener = _Opener(_StreamResp([b'{"ok":true}']))

            async def go():
                raw = [(h.encode("latin-1"), b"spoofed") for h in trusted]
                raw += [(b"Content-Type", b"application/json"),
                        (b"X-Request-Trace", b"trace-1"),
                        (b"Accept", b"application/json")]
                payload = {"prompt": "x"}
                if body_key:
                    payload["apikey"] = body_key
                req, _ = _make_request(
                    path, method=method,
                    chunks=[json.dumps(payload).encode()],
                    raw_headers=raw, session=sess)
                r = await imagehub._center_forward(req, _no_call_next)
                body = await _collect_response(r)
                # 上游响应由后台关闭池 close，计数在 close 完成后才释放
                self.assertTrue(await _wait_until(
                    lambda: imagehub._forward_active_count() == before))
                return r.status_code, body

            with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
                status, body = asyncio.run(go())
            self.assertEqual(status, 200, (path, method, body))
            self.assertEqual(body, b'{"ok":true}')
            self.assertEqual(len(opener.requests), 1, path)
            hdrs = {k.lower(): v for k, v in
                    opener.requests[0].header_items()}
            leaked = sorted(h for h in hdrs if h.startswith("x-aster-"))
            self.assertEqual(leaked, [], (path, leaked))
            self.assertEqual(hdrs.get("x-request-trace"), "trace-1", path)
            self.assertEqual(hdrs.get("accept"), "application/json", path)
            self.assertEqual(hdrs.get("content-type"),
                             "application/json", path)

    def test_unauth_spool_anon_quota_does_not_starve_authed_large_body(self):
        """R2a/T2：未鉴权暂存占满自身额度时，预鉴权（会话）大请求体仍能暂存
        并转发成功；未鉴权再入 429；释放后额度恢复。"""
        fs = _fs()
        M = fs.MIB
        self.budget.memory_threshold = M
        self.budget.disk_budget = 32 * M
        self.budget.domain_disk_budget = 32 * M
        # 未鉴权上限 = 对应预算的 50%（16MiB 全局 / 16MiB 每域）
        self.assertEqual(self.budget.anon_disk_budget, 16 * M)
        self.assertEqual(self.budget.anon_domain_disk_budget, 16 * M)
        before = imagehub._forward_active_count()
        ip = "10.60.0.1"
        first = b'{"image":"' + b"A" * (16 * M - 64)
        hold = len(first)
        small = self._anon_json(2, self.KEY)
        authed = self._big_json(10)
        started = asyncio.Event()
        release = asyncio.Event()
        slow = _make_slow_request(
            "/v1/images/generations", ip, started, release,
            first_chunk=first, rest=b'","apikey":"wrong"}',
            headers={"Content-Type": "application/json"})
        opener = _CaptureOpener()

        async def go(req, **kw):
            r = await imagehub._center_forward(req, _no_call_next)
            return r, await _collect_response(r)

        async def run():
            task = asyncio.create_task(go(slow))
            try:
                self.assertTrue(await _wait_until(started.is_set))
                # 未鉴权暂存：总量/域/未鉴权/每 IP 同步计量
                self.assertEqual(self.budget.disk_used, hold)
                self.assertEqual(self.budget.anon_disk_used, hold)
                self.assertEqual(self.budget.anon_domain_used("IMG"), hold)
                self.assertEqual(self.budget.anon_ip_disk_used(ip), hold)
                # 未鉴权再入：429，不落盘、不转发、计量不变
                req, _ = _make_request(
                    "/v1/images/generations", chunks=self._chunks(small),
                    headers={"Content-Type": "application/json"},
                    client=(ip, 50001))
                r, _ = await go(req)
                self.assertEqual(r.status_code, 429)
                self.assertEqual(json.loads(r.body), {
                    "error": "暂存配额已满", "reason": "anon_domain_disk_quota",
                    "limit": 16 * M})
                self.assertEqual(len(os.listdir(self.dir)), 1)
                self.assertEqual(self.budget.anon_disk_used, hold)
                self.assertEqual(self.budget.disk_used, hold)
                self.assertEqual(opener.requests, [])
                # 预鉴权（会话）大请求体：不受未鉴权占用影响，照常转发
                req2, _ = _make_request(
                    "/v1/images/generations", chunks=self._chunks(authed),
                    headers={"Content-Type": "application/json"},
                    session={"user": {"id": "1", "username": "alice"}})
                r2, out2 = await go(req2)
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(out2, b'{"ok":true}')
                self.assertEqual(len(opener.requests), 1)
                self.assertEqual(opener.bodies[0], authed)
                self.assertEqual(self.budget.disk_used, hold)
                self.assertEqual(self.budget.anon_disk_used, hold)
            finally:
                release.set()
                await asyncio.gather(task, return_exceptions=True)
            # 占用释放（错误 key → 401）：未鉴权额度恢复，再入成功
            r_slow, _ = await task
            self.assertEqual(r_slow.status_code, 401)
            self.assertEqual(self.budget.anon_disk_used, 0)
            self.assertEqual(self.budget.anon_ip_disk_used(ip), 0)
            self.assertEqual(self.budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])
            req3, _ = _make_request(
                "/v1/images/generations", chunks=self._chunks(small),
                headers={"Content-Type": "application/json"},
                client=(ip, 50002))
            r3, out3 = await go(req3)
            self.assertEqual(r3.status_code, 200)
            self.assertEqual(out3, b'{"ok":true}')
            self.assertEqual(len(opener.requests), 2)
            self.assertEqual(opener.bodies[1], small)
            # 上游响应由后台关闭池 close，计数在 close 完成后才释放
            self.assertTrue(await _wait_until(
                lambda: imagehub._forward_active_count() == before))
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            asyncio.run(run())
        self.assertEqual(imagehub._forward_active_count(), before)
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_unauth_per_ip_disk_cap_rejected_before_read_other_ip_unaffected(self):
        """R2b/T3：同一来源 IP 的未鉴权暂存磁盘字节之和超上限：声明长度可
        判定时读体前拒绝且不落盘；分块累计超限时中断；均按配额不足 429；
        另一 IP 不受影响。"""
        fs = _fs()
        M = fs.MIB
        self.budget.memory_threshold = M
        self.budget.disk_budget = 64 * M
        self.budget.domain_disk_budget = 64 * M
        self.assertEqual(fs.DEFAULT_ANON_IP_DISK_BUDGET, 256 * M)
        self.assertEqual(self.budget.anon_ip_disk_budget, 256 * M)
        self.assertEqual(imagehub._FORWARD_ANON_IP_DISK_MAX, 256 * M)
        # 默认 256MiB 过大，缩小上限验证同一机制
        self.budget.anon_ip_disk_budget = 4 * M
        ip_a, ip_b = "10.61.0.1", "10.61.0.2"
        path = "/v1/images/generations"
        first = b'{"image":"' + b"A" * (3 * M - 64)
        hold = len(first)
        started = asyncio.Event()
        release = asyncio.Event()
        slow = _make_slow_request(
            path, ip_a, started, release, first_chunk=first,
            rest=b'","apikey":"wrong"}',
            headers={"Content-Type": "application/json"})
        declared_a = self._anon_json(2, "wrong", b"C")
        declared_b = self._anon_json(2, self.KEY, b"D")

        async def go(req, **kw):
            r = await imagehub._center_forward(req, _no_call_next)
            return r, await _collect_response(r)

        async def run():
            task = asyncio.create_task(go(slow))
            try:
                self.assertTrue(await _wait_until(started.is_set))
                self.assertEqual(self.budget.anon_ip_disk_used(ip_a), hold)
                self.assertEqual(self.budget.anon_disk_used, hold)
                files = set(os.listdir(self.dir))
                # (1) 同 IP 声明 2MiB：读体前拒绝（receive 未被调用）、不落盘
                req, state = _make_request(
                    path, chunks=self._chunks(declared_a),
                    raw_headers=[(b"Content-Type", b"application/json"),
                                 (b"Content-Length",
                                  str(len(declared_a)).encode())],
                    client=(ip_a, 50001))
                r, _ = await go(req)
                self.assertEqual(r.status_code, 429)
                self.assertEqual(state["calls"], 0)
                self.assertEqual(json.loads(r.body), {
                    "error": "暂存配额已满", "reason": "anon_ip_disk_quota",
                    "limit": 4 * M})
                self.assertEqual(set(os.listdir(self.dir)), files)
                self.assertEqual(self.budget.anon_ip_disk_used(ip_a), hold)
                self.assertEqual(self.budget.disk_used, hold)
                # (2) 同 IP 无 Content-Length：分块累计超限时中断读取，429，
                #     计量回到原占用、不留新文件
                chunked = [b'{"image":"' + b"C" * (M - 10), b"C" * M,
                           b"C" * M, b'","apikey":"wrong"}']
                req2, state2 = _make_request(
                    path, chunks=chunked,
                    raw_headers=[(b"Content-Type", b"application/json")],
                    client=(ip_a, 50002))
                r2, _ = await go(req2)
                self.assertEqual(r2.status_code, 429)
                self.assertEqual(json.loads(r2.body)["reason"],
                                 "anon_ip_disk_quota")
                self.assertLessEqual(state2["calls"], 2)
                self.assertEqual(set(os.listdir(self.dir)), files)
                self.assertEqual(self.budget.anon_ip_disk_used(ip_a), hold)
                self.assertEqual(self.budget.disk_used, hold)
                self.assertEqual(opener.requests, [])
                # (3) 另一 IP 声明 2MiB：不受影响，读取并转发成功
                req3, state3 = _make_request(
                    path, chunks=self._chunks(declared_b),
                    raw_headers=[(b"Content-Type", b"application/json"),
                                 (b"Content-Length",
                                  str(len(declared_b)).encode())],
                    client=(ip_b, 50003))
                r3, out3 = await go(req3)
                self.assertEqual(r3.status_code, 200)
                self.assertEqual(out3, b'{"ok":true}')
                self.assertGreater(state3["calls"], 0)
                self.assertEqual(len(opener.requests), 1)
                self.assertEqual(opener.bodies[0], declared_b)
                self.assertEqual(self.budget.anon_ip_disk_used(ip_b), 0)
                self.assertEqual(self.budget.anon_ip_disk_used(ip_a), hold)
            finally:
                release.set()
                await asyncio.gather(task, return_exceptions=True)
            r_slow, _ = await task
            self.assertEqual(r_slow.status_code, 401)
            self.assertEqual(self.budget.anon_ip_disk_used(ip_a), 0)
            self.assertEqual(self.budget.anon_disk_used, 0)
            self.assertEqual(self.budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])
        opener = _CaptureOpener()
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            asyncio.run(run())

    def test_unauth_per_ip_precheck_exempts_memory_only_bodies(self):
        """R2b：声明长度预检只针对会落盘（声明 > 内存阈值）的请求。来源 IP 的
        未鉴权磁盘额度将满时，本不会落盘的小 body-key 请求仍能成功；声明超过
        阈值的仍 429；声明很小但实际落盘的由累计判定拦下。"""
        fs = _fs()
        M = fs.MIB
        self.budget.memory_threshold = M
        self.budget.disk_budget = 64 * M
        self.budget.domain_disk_budget = 64 * M
        self.budget.anon_ip_disk_budget = 4 * M
        ip = "10.66.0.1"
        path = "/v1/images/generations"
        first = b'{"image":"' + b"A" * (7 * M // 2 - 64)
        hold = len(first)
        started = asyncio.Event()
        slow = _make_slow_request(
            path, ip, started, asyncio.Event(), first_chunk=first,
            rest=b'","apikey":"wrong"}',
            headers={"Content-Type": "application/json"})
        small = json.dumps({"prompt": "x", "apikey": self.KEY}).encode()
        opener = _CaptureOpener()

        async def go(req):
            r = await imagehub._center_forward(req, _no_call_next)
            return r, await _collect_response(r)

        async def run():
            task = asyncio.create_task(go(slow))
            try:
                self.assertTrue(await _wait_until(started.is_set))
                self.assertEqual(self.budget.anon_ip_disk_used(ip), hold)
                self.assertGreater(hold + M, 4 * M)      # 声明 1MiB 若预检必超
                files = set(os.listdir(self.dir))

                def req_with(declared, chunks, port):
                    return _make_request(
                        path, chunks=chunks,
                        raw_headers=[(b"Content-Type", b"application/json"),
                                     (b"Content-Length",
                                      str(declared).encode())],
                        client=(ip, port))[0]
                # 声明 <= 内存阈值：不预检，小 body 留在内存并转发成功
                r, out = await go(req_with(M, [small], 50001))
                self.assertEqual(r.status_code, 200)
                self.assertEqual(out, b'{"ok":true}')
                self.assertEqual(opener.bodies[-1], small)
                self.assertEqual(self.budget.anon_ip_disk_used(ip), hold)
                self.assertEqual(set(os.listdir(self.dir)), files)
                # 声明 > 内存阈值且超出来源额度：读体前 429，不落盘
                req, state = _make_request(
                    path, chunks=[small],
                    raw_headers=[(b"Content-Type", b"application/json"),
                                 (b"Content-Length", str(2 * M).encode())],
                    client=(ip, 50002))
                r2, _ = await go(req)
                self.assertEqual(r2.status_code, 429)
                self.assertEqual(json.loads(r2.body)["reason"],
                                 "anon_ip_disk_quota")
                self.assertEqual(state["calls"], 0)
                self.assertEqual(set(os.listdir(self.dir)), files)
                # 声明很小但实际会落盘：累计判定同样 429，计量不变
                r3, _ = await go(req_with(1024, [b"x" * M, b"y" * M], 50003))
                self.assertEqual(r3.status_code, 429)
                self.assertEqual(self.budget.anon_ip_disk_used(ip), hold)
                self.assertEqual(self.budget.disk_used, hold)
                self.assertEqual(set(os.listdir(self.dir)), files)
                self.assertEqual(len(opener.requests), 1)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                await asyncio.sleep(0.05)
            self.assertEqual(self.budget.anon_ip_disk_used(ip), 0)
            self.assertEqual(self.budget.anon_disk_used, 0)
            self.assertEqual(self.budget.disk_used, 0)
            self.assertEqual(os.listdir(self.dir), [])
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            asyncio.run(run())

    def test_body_key_success_moves_disk_metering_from_anon_to_authed(self):
        """R2c/T4：body key 校验成功并升级后，磁盘占用从未鉴权（全局/域/每
        IP）转入已鉴权：总量保持、未鉴权归零（上游发送期间可观测）；上游
        失败或响应结束后总量归零。"""
        fs = _fs()
        M = fs.MIB
        self.budget.memory_threshold = M
        self.budget.disk_budget = 16 * M
        self.budget.domain_disk_budget = 16 * M
        before = imagehub._forward_active_count()
        ip = "10.62.0.1"
        full_body = self._anon_json(2, self.KEY)
        cut = 2 * M - 256
        upstream_opened = threading.Event()
        release_open = threading.Event()
        bodies = []

        def on_open(req, timeout=None):
            bodies.append(_read_req_data(req))
            # 上游发送期间阻塞：此时 spool 仍打开，计量可观测
            upstream_opened.set()
            release_open.wait(5)

        opener = _Opener(_StreamResp([b'{"ok":true}']), on_open=on_open)
        started = asyncio.Event()
        release_body = asyncio.Event()
        slow = _make_slow_request(
            "/v1/images/generations", ip, started, release_body,
            first_chunk=full_body[:cut], rest=full_body[cut:],
            headers={"Content-Type": "application/json"})

        async def run():
            task = asyncio.create_task(imagehub._center_forward(
                slow, _no_call_next))
            try:
                self.assertTrue(await _wait_until(started.is_set))
                # 校验前：全部计入未鉴权
                self.assertEqual(self.budget.disk_used, cut)
                self.assertEqual(self.budget.anon_disk_used, cut)
                self.assertEqual(self.budget.anon_domain_used("IMG"), cut)
                self.assertEqual(self.budget.anon_ip_disk_used(ip), cut)
                self.assertEqual(imagehub._forward_anon_active_count(), 1)
                self.assertEqual(imagehub._forward_per_ip_active(ip), 1)
                release_body.set()
                # 校验成功 → 升级 → 上游 open 期间：总量保持，未鉴权转出
                self.assertTrue(await _wait_until(
                    upstream_opened.is_set, timeout=2.0))
                self.assertEqual(self.budget.disk_used, len(full_body))
                self.assertEqual(self.budget.domain_used("IMG"),
                                 len(full_body))
                self.assertEqual(self.budget.anon_disk_used, 0)
                self.assertEqual(self.budget.anon_domain_used("IMG"), 0)
                self.assertEqual(self.budget.anon_ip_disk_used(ip), 0)
                self.assertEqual(imagehub._forward_anon_active_count(), 0)
                self.assertEqual(imagehub._forward_per_ip_active(ip), 0)
                release_open.set()
                r = await task
                self.assertEqual(r.status_code, 200)
                self.assertEqual(await _collect_response(r), b'{"ok":true}')
            finally:
                release_body.set()
                release_open.set()
                await asyncio.gather(task, return_exceptions=True)
                await asyncio.sleep(0.05)
            self.assertTrue(await _wait_until(
                lambda: imagehub._forward_active_count() == before))
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            asyncio.run(run())
        self.assertEqual(bodies, [full_body])
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(self.budget.anon_disk_used, 0)
        self.assertEqual(self.budget.anon_domain_disk, {})
        self.assertEqual(self.budget.anon_ip_disk, {})
        self.assertEqual(os.listdir(self.dir), [])

    def test_unauth_disk_metering_zeroed_on_401_413_and_cancel(self):
        """R2c/T4：401 / 413 / 客户端中断后，已鉴权与未鉴权两类计量及每 IP
        计量均归零。"""
        fs = _fs()
        M = fs.MIB
        self.budget.memory_threshold = M
        self.budget.disk_budget = 16 * M
        self.budget.domain_disk_budget = 16 * M
        before = imagehub._forward_active_count()
        ip = "10.63.0.1"
        path = "/v1/images/generations"

        def assert_zero(tag):
            self.assertEqual(self.budget.memory_used, 0, tag)
            self.assertEqual(self.budget.disk_used, 0, tag)
            self.assertEqual(self.budget.anon_disk_used, 0, tag)
            self.assertEqual(self.budget.anon_domain_disk, {}, tag)
            self.assertEqual(self.budget.anon_ip_disk, {}, tag)
            self.assertEqual(self.budget.domain_disk, {}, tag)
            self.assertEqual(os.listdir(self.dir), [], tag)
            self.assertEqual(imagehub._forward_active_count(), before, tag)
            self.assertEqual(imagehub._forward_anon_active_count(), 0, tag)
            self.assertEqual(imagehub._forward_ip_active_total(), 0, tag)

        # 401：完整落盘后 key 错误
        opener = _Opener(_StreamResp([b'{"ok":true}']))
        bad = self._anon_json(2, "wrong")

        async def go(req):
            r = await imagehub._center_forward(req, _no_call_next)
            return r, await _collect_response(r)

        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            req, _ = _make_request(path, chunks=self._chunks(bad),
                                   headers={"Content-Type": "application/json"},
                                   client=(ip, 50001))
            r, _ = asyncio.run(go(req))
            self.assertEqual(r.status_code, 401)
            assert_zero("401")

            # 413：实际字节超过单请求上限（缩小上限缩短测试，仍是 413 路径）
            self.budget.max_request_bytes = 3 * M
            oversize = self._anon_json(4, "wrong")
            req2, _ = _make_request(
                path, chunks=self._chunks(oversize, M),
                headers={"Content-Type": "application/json"},
                client=(ip, 50002))
            r2, _ = asyncio.run(go(req2))
            self.assertEqual(r2.status_code, 413)
            assert_zero("413")

            # 客户端中断：落盘后取消
            started = asyncio.Event()
            slow = _make_slow_request(
                path, ip, started, asyncio.Event(),
                first_chunk=self._anon_json(2, self.KEY)[:2 * M - 256],
                rest=b'x","apikey":"' + self.KEY.encode() + b'"}',
                headers={"Content-Type": "application/json"})

            async def run_cancel():
                task = asyncio.create_task(imagehub._center_forward(
                    slow, _no_call_next))
                await _wait_until(started.is_set)
                self.assertGreater(self.budget.anon_disk_used, 0)
                self.assertEqual(self.budget.anon_ip_disk_used(ip),
                                 self.budget.anon_disk_used)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            asyncio.run(run_cancel())
            assert_zero("cancel")
        self.assertEqual(opener.requests, [])

    def test_unauth_disk_metering_zeroed_on_timeout_and_upstream_failure(self):
        """R2c：请求体读取超时（408）与上游失败（503）后两类计量与每 IP 归零。"""
        fs = _fs()
        M = fs.MIB
        self.budget.memory_threshold = M
        self.budget.disk_budget = 16 * M
        self.budget.domain_disk_budget = 16 * M
        before = imagehub._forward_active_count()
        ip = "10.64.0.1"
        path = "/v1/images/generations"
        body = self._anon_json(2, self.KEY)

        def assert_zero(tag):
            self.assertEqual(self.budget.disk_used, 0, tag)
            self.assertEqual(self.budget.anon_disk_used, 0, tag)
            self.assertEqual(self.budget.anon_ip_disk, {}, tag)
            self.assertEqual(os.listdir(self.dir), [], tag)
            self.assertEqual(imagehub._forward_active_count(), before, tag)

        # 超时：落盘后客户端停发
        started = asyncio.Event()
        slow = _make_slow_request(
            path, ip, started, asyncio.Event(), first_chunk=body[:2 * M - 256],
            rest=body[2 * M - 256:],
            headers={"Content-Type": "application/json"})
        with mock.patch.object(imagehub, "_AGENT_OPENER", _Opener()):
            with mock.patch.object(imagehub, "_FORWARD_BODY_TIMEOUT_S",
                                   0.05):
                r = asyncio.run(imagehub._center_forward(slow, _no_call_next))
        self.assertEqual(r.status_code, 408)
        self.assertTrue(started.is_set())
        assert_zero("408")

        # 上游失败：合法 key，落盘并升级后上游不可达
        opener = _Opener(exc=OSError("connection refused"))
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            req, _ = _make_request(path, chunks=self._chunks(body),
                                   headers={"Content-Type": "application/json"},
                                   client=(ip, 50002))

            async def go():
                r = await imagehub._center_forward(req, _no_call_next)
                return r, await _collect_response(r)
            r2, _ = asyncio.run(go())
        self.assertEqual(r2.status_code, 503)
        self.assertEqual(len(opener.requests), 1)
        assert_zero("503")

    def test_apikey_extract_timeout_fails_closed_and_zeroes_metering(self):
        """R3b/T5：落盘后的 apikey 提取超过总时限：失败关闭（503，不转发、
        不升级准入）、释放全部计量；时限后后台线程的结果被丢弃。"""
        fs = _fs()
        M = fs.MIB
        self.budget.memory_threshold = M
        self.budget.disk_budget = 16 * M
        self.budget.domain_disk_budget = 16 * M
        before = imagehub._forward_active_count()
        ip = "10.65.0.1"
        body = self._anon_json(2, self.KEY)
        release = threading.Event()
        started = threading.Event()
        finished = threading.Event()
        calls = []

        def slow_extract(spool, *args, **kwargs):
            calls.append(spool.size)
            started.set()
            # 即使最终返回合法 key，也不得改变超时后的结果
            try:
                release.wait(5)
                return self.KEY
            finally:
                finished.set()

        opener = _Opener(_StreamResp([b'{"ok":true}']))
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(
                imagehub, "_forward_spool_apikey", slow_extract))
            stack.enter_context(mock.patch.object(
                imagehub, "_FORWARD_APIKEY_EXTRACT_TIMEOUT_S", 0.05))
            stack.enter_context(mock.patch.object(
                imagehub, "_AGENT_OPENER", opener))
            try:
                req, _ = _make_request(
                    "/v1/images/generations", chunks=self._chunks(body),
                    headers={"Content-Type": "application/json"},
                    client=(ip, 50001))

                async def go():
                    r = await imagehub._center_forward(req, _no_call_next)
                    return r, await _collect_response(r)
                r, out = asyncio.run(go())
                self.assertTrue(started.is_set())
                self.assertEqual(calls, [len(body)])
                self.assertEqual(r.status_code, 503)
                self.assertEqual(json.loads(out)["error"], "请求体校验超时")
                self.assertEqual(opener.requests, [])
                self.assertEqual(self.budget.memory_used, 0)
                self.assertEqual(self.budget.disk_used, 0)
                self.assertEqual(self.budget.anon_disk_used, 0)
                self.assertEqual(self.budget.anon_ip_disk, {})
                self.assertEqual(os.listdir(self.dir), [])
                self.assertEqual(imagehub._forward_active_count(), before)
                self.assertEqual(imagehub._forward_anon_active_count(), 0)
                self.assertEqual(imagehub._forward_ip_active_total(), 0)
                # 后台线程结束后不改动任何共享状态
                release.set()
                self.assertTrue(finished.wait(2.0))
                time.sleep(0.1)
                self.assertEqual(imagehub._forward_active_count(), before)
                self.assertEqual(imagehub._forward_anon_active_count(), 0)
                self.assertEqual(self.budget.disk_used, 0)
                self.assertEqual(self.budget.anon_disk_used, 0)
                self.assertEqual(os.listdir(self.dir), [])
            finally:
                release.set()

    def test_stream_scanner_matches_baseline(self):
        """R3a：流式 apikey 扫描器对基准语料的结果必须与重构前完全一致。"""
        fs = _fs()
        corpus = _scanner_corpus()
        self.assertEqual(sorted(n for n, _, _ in corpus),
                         sorted(_SCANNER_BASELINE))
        budget = fs.SpoolBudget(memory_budget=4 * fs.MIB,
                                disk_budget=512 * fs.MIB,
                                domain_disk_budget=512 * fs.MIB,
                                min_free_bytes=0, spool_dir=self.dir)
        budget.memory_threshold = fs.MIB
        for name, body, well_formed in corpus:
            if well_formed:
                # 语料自检：标注合法的必须能被 json.loads 解析为对象
                self.assertIsInstance(json.loads(body), dict, name)
            if body:
                self.assertGreater(len(body), fs.MIB, name)

            async def spool_it():
                return await fs.spool_stream(
                    iter([body]), budget=budget, domain="SCAN")
            spool = asyncio.run(spool_it())
            try:
                if body:
                    self.assertTrue(spool.on_disk, name)
                got = imagehub._forward_extract_json_string_stream(spool)
            finally:
                spool.close()
            self.assertEqual(got, _SCANNER_BASELINE[name], name)
            self.assertEqual(budget.disk_used, 0, name)
        self.assertEqual(os.listdir(self.dir), [])

    def test_stream_scanner_stops_promptly_when_cancel_event_set(self):
        """R3b：提取线程协作式停止——取消事件已置位时不再读盘、立即返回。"""
        fs = _fs()
        budget = fs.SpoolBudget(memory_budget=4 * fs.MIB,
                                disk_budget=64 * fs.MIB,
                                domain_disk_budget=64 * fs.MIB,
                                min_free_bytes=0, spool_dir=self.dir)
        budget.memory_threshold = fs.MIB
        body = self._anon_json(2, self.KEY)
        read_calls = []
        orig_open = fs._FileReader.read

        def counting_read(self, n=-1):
            read_calls.append(n)
            return orig_open(self, n)
        stop = threading.Event()
        stop.set()

        async def spool_it():
            return await fs.spool_stream(iter([body]), budget=budget,
                                         domain="SCAN")
        spool = asyncio.run(spool_it())
        try:
            with mock.patch.object(fs._FileReader, "read", counting_read):
                t0 = time.perf_counter()
                got = imagehub._forward_spool_apikey(spool, stop=stop)
                self.assertLess(time.perf_counter() - t0, 0.5)
                self.assertEqual(got, "")
                self.assertEqual(read_calls, [])
                # 未置位时正常提取（仍在 read 计数的 patch 内）
                self.assertEqual(imagehub._forward_spool_apikey(spool),
                                 self.KEY)
                self.assertGreater(len(read_calls), 0)
        finally:
            spool.close()
        self.assertEqual(os.listdir(self.dir), [])

    def test_extract_32mib_base64_json_forwarded_within_time_bound(self):
        """R4/T6：32MiB 含大 base64 字符串的 JSON + 合法 body apikey：提取并
        转发成功、逐字节一致、计量归零；端到端耗时有上界。"""
        fs = _fs()
        M = fs.MIB
        self.budget.memory_threshold = M
        self.budget.memory_budget = 8 * M
        self.budget.disk_budget = 128 * M
        self.budget.domain_disk_budget = 128 * M
        body = self._big_json(32, key=self.KEY)
        self.assertGreater(len(body), 32 * M - 8192)
        opener = _CaptureOpener()
        before = imagehub._forward_active_count()

        async def go():
            req, _ = _make_request(
                "/v1/images/generations", chunks=self._chunks(body),
                headers={"Content-Type": "application/json"})
            t0 = time.perf_counter()
            r = await imagehub._center_forward(req, _no_call_next)
            out = await _collect_response(r)
            elapsed = time.perf_counter() - t0
            # 上游响应由后台关闭池 close，计数在 close 完成后才释放
            self.assertTrue(await _wait_until(
                lambda: imagehub._forward_active_count() == before))
            return r.status_code, out, elapsed
        with mock.patch.object(imagehub, "_AGENT_OPENER", opener):
            status, out, elapsed = asyncio.run(go())
        self.assertEqual(status, 200)
        self.assertEqual(out, b'{"ok":true}')
        self.assertEqual(len(opener.requests), 1)
        self.assertEqual(opener.bodies[0], body)
        # 耗时上界见 _EXTRACT_32MIB_UPPER_S：重构前实测约 2.0s（必然超限）
        self.assertLess(elapsed, _EXTRACT_32MIB_UPPER_S,
                        "32MiB 提取+转发端到端耗时 %.3fs 超过上界 %.1fs"
                        % (elapsed, _EXTRACT_32MIB_UPPER_S))
        self.assertEqual(self.budget.memory_used, 0)
        self.assertEqual(self.budget.disk_used, 0)
        self.assertEqual(self.budget.anon_disk_used, 0)
        self.assertEqual(os.listdir(self.dir), [])
        self.assertEqual(imagehub._forward_active_count(), before)


if __name__ == "__main__":
    unittest.main()


class SpoolAnonZeroUnlimitedTests(unittest.TestCase):
    def test_anon_ip_would_exceed_zero_is_unlimited(self):
        fs = _fs()
        budget = fs.SpoolBudget(
            memory_budget=0, disk_budget=0, domain_disk_budget=0,
            min_free_bytes=0, spool_dir=tempfile.gettempdir())
        budget.anon_ip_disk_budget = 0
        self.assertFalse(budget.anon_ip_would_exceed(
            "127.0.0.1", 10 * fs.MIB))

    def test_anon_zero_means_unlimited(self):
        fs = _fs()
        d = tempfile.mkdtemp(prefix="imagehub-spool-anon-zero-")
        budget = fs.SpoolBudget(
            memory_budget=0, memory_threshold=0, disk_budget=0,
            domain_disk_budget=0, min_free_bytes=0, spool_dir=d)
        budget.anon_disk_budget = 0
        budget.anon_domain_disk_budget = 0
        budget.anon_ip_disk_budget = 0

        async def gen():
            yield b"a" * 70000
            yield b"b" * 70000

        async def run():
            sp = await fs.spool_stream(
                gen(), budget=budget, domain="OCR", anon=True,
                source="127.0.0.1")
            try:
                self.assertEqual(sp.size, 140000)
            finally:
                sp.close()
            self.assertEqual(budget.anon_disk_used, 0)
            self.assertEqual(os.listdir(d), [])

        asyncio.run(run())
