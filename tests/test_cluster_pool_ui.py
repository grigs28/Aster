"""GPU 卡池只读看板 UI 行为测试（0.39.63）。

用 Node ``vm`` 执行 ``index.html`` 中的真实函数（``esc`` / 卡池渲染 /
``srvRender`` / ``loadServers``），只 mock 外部副作用（DOM / fetch / 控制
动作与路由），断言：

- 四种槽位状态 free/held/reserved/unknown 与保留租约防御展示；
- 旧心跳显示 stale，缺心跳保持 unknown 且不伪造 0；
- 逐模型形状按原始卡集展示（不合并并集）；
- 所有服务端字符串经过现有 ``esc`` 安全转义；
- 空快照与在线但无槽位时不伪造 free；
- 渲染与刷新只读：不调用 acquire/release/unload/drain，不改路由。

旧前端（0.39.62）预期 RED：缺少卡池槽位/形状渲染函数。
"""
import json
import os
import re
import shutil
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_HTML = os.path.join(ROOT, "index.html")
POOL_FUNCS = (
    "esc",
    "poolSlotState",
    "poolFreshState",
    "poolSlotHtml",
    "poolHeartbeatHtml",
    "poolShapeHtml",
    "poolServerHtml",
    "poolBoardHtml",
    "poolSummaryHtml",
    "srvRender",
    "loadServers",
)


def _extract_function(html, name):
    """从 index.html 提取 ``function name(...) { ... }`` 源码。

    支持字符串、模板字符串、注释与正则字面量；找不到返回 None。
    """
    marker = "function " + name + "("
    i = html.find(marker)
    if i < 0:
        return None
    start = i
    if html[i - 6:i] == "async ":
        start = i - 6
    j = html.index("{", i)
    depth = 0
    k = j
    state = None
    regex_class = False
    prev_sig = ""

    def _can_start_regex(ch):
        return ch in "(,=:[!&|?{};"

    while k < len(html):
        ch = html[k]
        nxt = html[k + 1] if k + 1 < len(html) else ""
        if state is None:
            if ch in ('"', "'", "`"):
                state = ch
            elif ch == "/" and nxt == "/":
                state = "line"
                k += 1
            elif ch == "/" and nxt == "*":
                state = "block"
                k += 1
            elif ch == "/" and (not prev_sig or _can_start_regex(prev_sig)):
                state = "regex"
                regex_class = False
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return html[start:k + 1]
            if not ch.isspace() and state is None:
                prev_sig = ch
        elif state in ('"', "'", "`"):
            if ch == "\\":
                k += 1
            elif ch == state:
                state = None
                prev_sig = '"'
        elif state == "line":
            if ch == "\n":
                state = None
        elif state == "block":
            if ch == "*" and nxt == "/":
                state = None
                k += 1
        elif state == "regex":
            if ch == "\\":
                k += 1
            elif ch == "[":
                regex_class = True
            elif ch == "]":
                regex_class = False
            elif ch == "/" and not regex_class:
                state = None
                prev_sig = ")"
                while k + 1 < len(html) and html[k + 1].isalpha():
                    k += 1
        k += 1
    return None


def _sandbox_script(sources, snapshot, body, servers=None, now=1000):
    """生成 Node 脚本：加载真实前端函数到 vm，执行 body 后输出 calls。"""
    calls = {
        "fetch": [],
        "route": [],
        "actions": [],
        "html": {},
        "text": {},
        "result": None,
    }
    return """'use strict';
const vm = require('vm');
const calls = %(calls)s;
const snapshot = %(snapshot)s;
const serversPayload = %(servers)s;
const now = %(now)s;
const routeProxy = new Proxy({}, {
  set(target, prop, value) { calls.route.push('location.' + String(prop)); target[prop] = value; return true; },
  defineProperty(target, prop, desc) { calls.route.push('location.' + String(prop)); return true; },
});
const sandbox = {
  console, JSON, Math, Date, Number, String, Array, Object, Boolean, Promise, Set, Map,
  encodeURIComponent,
  CLUSTER_POOL: null,
  SRV_CACHE: [],
  CURRENT_PAGE: 'servers',
  IS_ADMIN: true,
  confirm: (msg) => { calls.actions.push(['confirm', String(msg)]); return true; },
  showToast: (...args) => { calls.actions.push(['toast'].concat(args.map(String))); },
  acquire: (...args) => { calls.actions.push(['acquire'].concat(args.map(String))); },
  release: (...args) => { calls.actions.push(['release'].concat(args.map(String))); },
  unload: (...args) => { calls.actions.push(['unload'].concat(args.map(String))); },
  drain: (...args) => { calls.actions.push(['drain'].concat(args.map(String))); },
  srvAcquire: (...args) => { calls.actions.push(['srvAcquire'].concat(args.map(String))); },
  srvRelease: (...args) => { calls.actions.push(['srvRelease'].concat(args.map(String))); },
  srvUnload: (...args) => { calls.actions.push(['srvUnload'].concat(args.map(String))); },
  srvDrain: (...args) => { calls.actions.push(['srvDrain'].concat(args.map(String))); },
  history: {
    pushState: (...args) => { calls.route.push('pushState'); },
    replaceState: (...args) => { calls.route.push('replaceState'); },
  },
  location: routeProxy,
  window: {
    IS_ADMIN: true, scrollTo: () => {},
    location: routeProxy,
    history: {
      pushState: (...args) => { calls.route.push('window.pushState'); },
      replaceState: (...args) => { calls.route.push('window.replaceState'); },
    },
  },
  miFillTargets: () => {},
  srvDomChips: () => '',
  fetch: async (url, opts) => {
    calls.fetch.push({url: String(url), opts: opts || null});
    const u = String(url);
    if (u === '/api/servers') {
      return {ok: true, status: 200, json: async () => ({servers: serversPayload})};
    }
    if (u === '/api/cluster/status') {
      return {ok: true, status: 200, json: async () => snapshot};
    }
    return {ok: true, status: 200, json: async () => ({})};
  },
  document: {
    getElementById: (id) => ({
      id,
      set innerHTML(v) { calls.html[id] = String(v); },
      get innerHTML() { return calls.html[id] || ''; },
      set textContent(v) { calls.text[id] = String(v); },
      get textContent() { return calls.text[id] || ''; },
      style: {},
    }),
    querySelectorAll: () => [],
  },
};
vm.createContext(sandbox);
%(sources)s
(async () => {
  sandbox.__now = now;
%(body)s
  process.stdout.write(JSON.stringify(calls));
})().catch((e) => {
  console.error(e && e.stack || e);
  process.exit(1);
});
""" % {
        "calls": json.dumps(calls),
        "snapshot": json.dumps(snapshot, ensure_ascii=False),
        "servers": json.dumps(servers or [], ensure_ascii=False),
        "now": json.dumps(now),
        "sources": "\n".join(
            "vm.runInContext(%s, sandbox, {filename: 'index-functions.js'});"
            % json.dumps(src) for src in sources),
        "body": body,
    }


class ClusterPoolUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(INDEX_HTML, encoding="utf-8") as f:
            cls.html = f.read()
        cls.sources = {}
        for name in POOL_FUNCS:
            cls.sources[name] = _extract_function(cls.html, name)
        cls.node = shutil.which("node")

    def _require_node(self):
        if not self.node:
            self.skipTest("未找到 node，跳过前端行为测试")

    def _run_js(self, script):
        self._require_node()
        proc = subprocess.run(
            [self.node, "-"], input=script, text=True,
            capture_output=True, timeout=60)
        self.assertEqual(
            proc.returncode, 0,
            "Node 执行失败:\nSTDOUT:\n%s\nSTDERR:\n%s" % (
                proc.stdout, proc.stderr))
        return json.loads(proc.stdout)

    def _require_funcs(self, names):
        for name in names:
            self.assertIsNotNone(
                self.sources.get(name),
                "index.html 缺少只读卡池渲染函数 %s" % name)

    def _sources(self, names):
        return [self.sources[n] for n in names]

    def _assert_read_only(self, out):
        self.assertEqual(out["actions"], [], "渲染调用了控制动作")
        self.assertEqual(out["route"], [], "渲染修改了路由")
        self.assertEqual(out["fetch"], [], "纯渲染不应发起请求")

    def test_slot_states_and_reserved_holder_defensive(self):
        names = ("esc", "poolSlotState", "poolFreshState",
                 "poolHeartbeatHtml", "poolSlotHtml", "poolShapeHtml",
                 "poolServerHtml", "poolBoardHtml")
        self._require_funcs(names)
        snapshot = {
            "slots": [
                {"server_id": "srv-a", "gpu": 0, "state": "free",
                 "holder": None, "lease_id": None, "health": "ok",
                 "reserved": False},
                {"server_id": "srv-a", "gpu": 1, "state": "held",
                 "holder": "IMG", "lease_id": "lease-1", "health": "ok",
                 "reserved": False},
                {"server_id": "srv-a", "gpu": 2, "state": "reserved",
                 "holder": None, "lease_id": None, "health": "ok",
                 "reserved": True},
                {"server_id": "srv-a", "gpu": 3, "state": "unknown",
                 "holder": None, "lease_id": None, "health": "offline",
                 "reserved": False},
                # 防御组合：reserved 保留 active 租约 holder，不能显示为空闲
                {"server_id": "srv-a", "gpu": 4, "state": "reserved",
                 "holder": "VID", "lease_id": "lease-def", "health": "ok",
                 "reserved": True},
                # 未知状态归一为 unknown，不原样展示
                {"server_id": "srv-a", "gpu": 5, "state": "weird",
                 "holder": None, "lease_id": None, "health": "ok",
                 "reserved": False},
            ],
            "shapes": [],
            "domains": [],
        }
        body = """  calls.result = sandbox.poolBoardHtml(snapshot, now, 30);"""
        out = self._run_js(_sandbox_script(
            self._sources(names), snapshot, body))
        html = out["result"] or ""
        for st in ("free", "held", "reserved", "unknown"):
            self.assertIn('data-pool-state="%s"' % st, html)
        self.assertIn("GPU1 held", html)
        self.assertIn("holder=IMG", html)
        self.assertIn("lease=lease-1", html)
        self.assertIn("GPU2 reserved", html)
        self.assertIn("GPU4 reserved", html)
        self.assertIn("holder=VID", html)
        self.assertIn("lease=lease-def", html)
        self.assertIn("保留租约", html)
        self.assertNotIn("GPU4 free", html)
        self.assertNotIn("weird", html)
        self._assert_read_only(out)

    def test_stale_fresh_and_missing_heartbeat_are_distinct(self):
        names = ("esc", "poolFreshState", "poolHeartbeatHtml")
        self._require_funcs(names)
        snapshot = {
            "fresh": {"server_id": "srv-a", "domain": "IMG",
                      "active_jobs": 0, "queue_depth": 0,
                      "loaded": ["qwen"], "lease_id": "lease-1",
                      "updated": 995},
            "stale": {"server_id": "srv-a", "domain": "VID",
                      "active_jobs": 3, "queue_depth": 4,
                      "loaded": ["tela"], "lease_id": "lease-2",
                      "updated": 800},
            "missing_fields": {"server_id": "srv-a", "domain": "ASR",
                               "updated": 999},
        }
        body = """  calls.result = {
    fresh: sandbox.poolHeartbeatHtml(snapshot.fresh, now, 30),
    stale: sandbox.poolHeartbeatHtml(snapshot.stale, now, 30),
    missing: sandbox.poolHeartbeatHtml(null, now, 30),
    missing_fields: sandbox.poolHeartbeatHtml(snapshot.missing_fields, now, 30),
    freshness: [
      sandbox.poolFreshState(snapshot.fresh, now, 30),
      sandbox.poolFreshState(snapshot.stale, now, 30),
      sandbox.poolFreshState(null, now, 30),
    ],
  };"""
        out = self._run_js(_sandbox_script(
            self._sources(names), snapshot, body))
        res = out["result"]
        self.assertEqual(res["freshness"], ["ok", "stale", "unknown"])
        self.assertIn('data-pool-hb="ok"', res["fresh"])
        self.assertIn("active=0", res["fresh"])
        self.assertIn("queue=0", res["fresh"])
        self.assertIn("loaded=qwen", res["fresh"])
        self.assertIn('data-pool-hb="stale"', res["stale"])
        self.assertIn("stale", res["stale"])
        self.assertNotIn("active=3", res["stale"])
        self.assertNotIn("queue=4", res["stale"])
        for key in ("missing", "missing_fields"):
            self.assertIn('data-pool-hb="unknown"', res[key])
            self.assertIn("unknown", res[key])
            self.assertNotIn("active=0", res[key])
            self.assertNotIn("queue=0", res[key])
            self.assertNotIn("loaded=", res[key])
        self._assert_read_only(out)

    def test_multimodel_shapes_preserve_per_model_cards(self):
        names = ("esc", "poolSlotState", "poolFreshState", "poolHeartbeatHtml",
                 "poolSlotHtml", "poolShapeHtml", "poolServerHtml",
                 "poolBoardHtml")
        self._require_funcs(names)
        snapshot = {
            "slots": [],
            "shapes": [
                {"server_id": "srv-a", "domain": "IMG",
                 "enabled": True, "managed": True, "source": "server",
                 "models": {
                     "qwen": {"gpus": [0], "workers": 1, "cards": 1},
                     "zimage": {"gpus": [1, 2], "workers": 2, "cards": 2},
                 }},
                {"server_id": "local", "domain": "VID",
                 "enabled": False, "managed": False, "source": "local",
                 "models": {"tela": {"gpus": [3], "workers": 1,
                                     "cards": 1}}},
            ],
            "domains": [
                {"server_id": "srv-a", "domain": "IMG",
                 "active_jobs": 0, "queue_depth": 0, "loaded": [],
                 "updated": 999},
            ],
        }
        body = """  calls.result = sandbox.poolBoardHtml(snapshot, now, 30);"""
        out = self._run_js(_sandbox_script(
            self._sources(names), snapshot, body))
        html = out["result"] or ""
        self.assertIn('data-pool-model="qwen"', html)
        self.assertIn("gpus=[0]", html)
        self.assertIn("workers=1", html)
        self.assertIn("cards=1", html)
        self.assertIn('data-pool-model="zimage"', html)
        self.assertIn("gpus=[1,2]", html)
        self.assertIn("workers=2", html)
        self.assertIn("cards=2", html)
        self.assertNotIn("gpus=[0,1,2]", html)
        self.assertIn('data-pool-model="tela"', html)
        self.assertIn("gpus=[3]", html)
        self.assertIn("source=local", html)
        self.assertIn("source=server", html)
        self.assertIn("disabled", html)
        self.assertIn("unmanaged", html)
        self._assert_read_only(out)

    def test_server_strings_are_html_escaped(self):
        names = ("esc", "poolSlotState", "poolFreshState", "poolHeartbeatHtml",
                 "poolSlotHtml", "poolShapeHtml", "poolServerHtml",
                 "poolBoardHtml")
        self._require_funcs(names)
        evil_sid = 'srv<script>alert(1)</script>'
        evil_holder = '<img src=x onerror=alert(1)>'
        evil_lease = 'l"><svg onload=alert(2)>'
        evil_model = 'm"><img src=x onerror=alert(3)>'
        snapshot = {
            "slots": [
                {"server_id": evil_sid, "gpu": {"x": "</span><b>"},
                 "state": "held", "holder": evil_holder,
                 "lease_id": evil_lease, "health": '<i onclick="x">',
                 "reserved": False},
            ],
            "shapes": [
                {"server_id": evil_sid, "domain": "IMG<b>",
                 "enabled": True, "managed": True,
                 "source": '<em src=x onerror=alert(4)>',
                 "models": {evil_model: {"gpus": [0],
                                         "workers": '<u onmouseover="x">',
                                         "cards": 1}}},
            ],
            "domains": [
                {"server_id": evil_sid, "domain": "IMG<b>",
                 "active_jobs": 0, "queue_depth": 0,
                 "loaded": ['<script>alert(5)</script>'],
                 "lease_id": evil_lease, "updated": 999},
            ],
        }
        body = """  calls.result = sandbox.poolBoardHtml(snapshot, now, 30);"""
        out = self._run_js(_sandbox_script(
            self._sources(names), snapshot, body))
        html = out["result"] or ""
        for raw in ("<script>", "<img ", "<svg", "<i onclick", "<em ",
                    '<u onmouseover', "</span><b>"):
            self.assertNotIn(raw, html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", html)
        self.assertIn("&lt;script&gt;alert(5)&lt;/script&gt;", html)
        self.assertIsNone(re.search(r"\son(?:click|mouseover)\s*=\s*[\"']", html))
        self._assert_read_only(out)

    def test_empty_snapshot_and_online_without_slots_never_free(self):
        names = ("esc", "poolSlotState", "poolFreshState", "poolHeartbeatHtml",
                 "poolSlotHtml", "poolShapeHtml", "poolServerHtml",
                 "poolBoardHtml", "poolSummaryHtml")
        self._require_funcs(names)
        snapshot = {}
        body = """  calls.result = {
    none: sandbox.poolBoardHtml(null, now, 30),
    empty: sandbox.poolBoardHtml(snapshot, now, 30),
    emptyArr: sandbox.poolBoardHtml({slots: [], shapes: [], domains: []}, now, 30),
    onlineNoSlots: sandbox.poolServerHtml('srv-on',
      {slots: [], shapes: [{server_id: 'srv-on', domain: 'IMG',
        enabled: true, managed: true, source: 'server', models: {}}],
       domains: []}, now, 30),
    summaryNone: sandbox.poolSummaryHtml(null, now, 30),
    summaryEmpty: sandbox.poolSummaryHtml({slots: []}, now, 30),
  };"""
        out = self._run_js(_sandbox_script(
            self._sources(names), snapshot, body))
        res = out["result"]
        for key in ("none", "empty", "emptyArr", "summaryNone", "summaryEmpty"):
            self.assertIn("unknown", res[key], key)
            self.assertNotIn("free", res[key], key)
        self.assertIn("无槽位数据 unknown", res["onlineNoSlots"])
        self.assertNotIn('data-pool-state="free"', res["onlineNoSlots"])
        # 在线但无槽位时不伪造 free；仍保留形状中的模型/域信息
        self.assertIn("IMG", res["onlineNoSlots"])
        self._assert_read_only(out)

    def test_render_never_controls_or_changes_route(self):
        names = ("esc", "poolSlotState", "poolFreshState", "poolHeartbeatHtml",
                 "poolSlotHtml", "poolShapeHtml", "poolServerHtml",
                 "poolBoardHtml", "poolSummaryHtml")
        self._require_funcs(names)
        snapshot = {
            "slots": [
                {"server_id": "srv-a", "gpu": 0, "state": "held",
                 "holder": "IMG", "lease_id": "lease-1", "health": "ok",
                 "reserved": False},
                {"server_id": "srv-a", "gpu": 1, "state": "free",
                 "holder": None, "lease_id": None, "health": "ok",
                 "reserved": False},
            ],
            "shapes": [
                {"server_id": "srv-a", "domain": "IMG",
                 "enabled": True, "managed": True, "source": "server",
                 "models": {"qwen": {"gpus": [0, 1], "workers": 1,
                                     "cards": 2}}},
            ],
            "domains": [
                {"server_id": "srv-a", "domain": "IMG",
                 "active_jobs": 1, "queue_depth": 0, "loaded": ["qwen"],
                 "updated": 999},
            ],
        }
        body = """  calls.result = {
    board: sandbox.poolBoardHtml(snapshot, now, 30),
    server: sandbox.poolServerHtml('srv-a', snapshot, now, 30),
    summary: sandbox.poolSummaryHtml(snapshot, now, 30),
  };"""
        out = self._run_js(_sandbox_script(
            self._sources(names), snapshot, body))
        for html in out["result"].values():
            self.assertNotIn("<button", html)
            self.assertNotIn("onclick", html)
            self.assertNotIn("acquire(", html)
            self.assertNotIn("release(", html)
            self.assertNotIn("unload(", html)
            self.assertNotIn("drain(", html)
        self._assert_read_only(out)

    def test_load_servers_and_srv_render_show_readonly_pool(self):
        names = ("esc", "poolSlotState", "poolFreshState", "poolHeartbeatHtml",
                 "poolSlotHtml", "poolShapeHtml", "poolServerHtml",
                 "poolBoardHtml", "poolSummaryHtml", "srvRender",
                 "loadServers")
        self._require_funcs(names)
        snapshot = {
            "slots": [
                {"server_id": "srv-a", "gpu": 0, "state": "held",
                 "holder": "IMG", "lease_id": "lease-1", "health": "ok",
                 "reserved": False},
                {"server_id": "srv-a", "gpu": 1, "state": "free",
                 "holder": None, "lease_id": None, "health": "ok",
                 "reserved": False},
            ],
            "shapes": [
                {"server_id": "srv-a", "domain": "IMG",
                 "enabled": True, "managed": True, "source": "server",
                 "models": {"zimage": {"gpus": [1, 2], "workers": 1,
                                       "cards": 2}}},
            ],
            "domains": [],
        }
        servers = [
            {"id": "local", "label": "本机", "local": True,
             "online": True, "gpus": [], "domains": {}},
            {"id": "srv-a", "label": "节点A", "address": "10.0.0.10",
             "online": True, "drain": False, "gpus": [],
             "domains": {"IMG": {"enabled": True}}},
        ]
        body = """  await sandbox.loadServers();
  calls.result = calls.html['srvList'];"""
        # 需要现在时间与 heartbeat updated 一致；无心跳时仍应显示 unknown
        out = self._run_js(_sandbox_script(
            self._sources(names), snapshot, body, servers=servers, now=1000))
        self.assertEqual(
            [c["url"] for c in out["fetch"]],
            ["/api/servers", "/api/cluster/status"])
        for call in out["fetch"]:
            method = (call["opts"] or {}).get("method") or "GET"
            self.assertEqual(method.upper(), "GET")
        html = out["result"] or ""
        self.assertIn('data-pool-state="held"', html)
        self.assertIn("holder=IMG", html)
        self.assertIn("zimage", html)
        self.assertIn("gpus=[1,2]", html)
        self.assertIn("无心跳 unknown", html)
        self.assertEqual(out["actions"], [])
        self.assertEqual(out["route"], [])
        # 保留既有 drain/编辑等运维按钮（不是卡池看板新增）
        self.assertIn("srvDrain('srv-a')", html)


if __name__ == "__main__":
    unittest.main()
