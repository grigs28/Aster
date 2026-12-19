"""GPU 卡池只读看板与 server_time stale 校正 UI 行为测试（0.39.63/0.39.65）。

用 Node ``vm`` 执行 ``index.html`` 中的真实函数（``esc`` / 卡池渲染 /
``srvRender`` / ``loadServers`` / ``loadDashboard``），只 mock 外部副作用
（DOM / fetch / 控制动作与路由），断言：

- 四种槽位状态 free/held/reserved/unknown 与保留租约防御展示；
- 旧心跳显示 stale，缺心跳/字段不完整（含 loaded 非数组）保持 unknown 且不伪造 0；
- 逐模型形状按原始卡集展示（不合并并集）；
- 所有服务端字符串经过现有 ``esc`` 安全转义；
- 空快照与在线但无槽位时不伪造 free；
- 渲染与刷新只读：不调用 acquire/release/unload/drain，不改路由；
- loadServers 先渲染服务器列表再异步更新卡池，卡池失败/非 JSON/超时/重叠不影响列表；
- 仪表盘集成使用只读卡池汇总。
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
    "poolShapeToggle",
    "poolServerHtml",
    "poolSummaryHtml",
    "srvRender",
    "loadClusterPool",
    "loadServers",
    "dbColor",
    "dbLbl",
    "dbGpuCard",
    "dbDomText",
    "dbRenderGpuByServers",
    "loadDashboard",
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


def _sandbox_script(sources, snapshot, body, servers=None, now=1000,
                    cluster_js=None, servers_js=None, extra_sandbox_js="",
                    status_snapshot=None):
    """生成 Node 脚本：加载真实前端函数到 vm，执行 body 后输出 calls。"""
    calls = {
        "fetch": [],
        "route": [],
        "actions": [],
        "html": {},
        "text": {},
        "title": {},
        "result": None,
    }
    if cluster_js is None:
        cluster_js = (
            "return {ok: true, status: 200, "
            "json: async () => snapshot};")
    if servers_js is None:
        servers_js = (
            "return {ok: true, status: 200, "
            "json: async () => ({servers: serversPayload})};")
    status_js = (
        "return {ok: true, status: 200, json: async () => statusPayload};")
    return """'use strict';
const vm = require('vm');
const calls = %(calls)s;
const snapshot = %(snapshot)s;
const serversPayload = %(servers)s;
const now = %(now)s;
const statusPayload = %(status)s;
const routeProxy = new Proxy({}, {
  set(target, prop, value) { calls.route.push('location.' + String(prop)); target[prop] = value; return true; },
  defineProperty(target, prop, desc) { calls.route.push('location.' + String(prop)); return true; },
});
const sandbox = {
  console, JSON, Math, Date, Number, String, Array, Object, Boolean, Promise, Set, Map,
  encodeURIComponent,
  setTimeout: global.setTimeout.bind(global),
  clearTimeout: global.clearTimeout.bind(global),
  AbortController: global.AbortController,
  CLUSTER_POOL: null,
  _POOL_SERVER_OFFSET: null,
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
  %(extra_sandbox_js)s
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
    calls.fetch.push({
      url: String(url),
      opts: opts ? {
        method: opts.method || 'GET',
        cache: opts.cache || null,
        hasSignal: !!opts.signal,
      } : null,
    });
    const u = String(url);
    if (u === '/api/servers') {
      %(servers_js)s
    }
    if (u === '/api/cluster/status') {
      %(cluster_js)s
    }
    if (u === '/api/gpu') {
      return {ok: true, status: 200, json: async () => []};
    }
    if (u === '/api/status') {
      %(status_js)s
    }
    if (u === '/api/asr/models') {
      return {ok: true, status: 200, json: async () => ({models: {}})};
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
      set title(v) { calls.title[id] = String(v); },
      get title() { return calls.title[id] || ''; },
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
        "status": json.dumps(status_snapshot or {}, ensure_ascii=False),
        "status_js": status_js,
        "cluster_js": cluster_js,
        "servers_js": servers_js,
        "extra_sandbox_js": extra_sandbox_js,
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

    def test_pool_board_helper_removed(self):
        self.assertNotIn("poolBoardHtml", self.html)

    def test_slot_states_and_reserved_holder_defensive(self):
        names = ("esc", "poolSlotState", "poolFreshState",
                 "poolHeartbeatHtml", "poolSlotHtml", "poolShapeHtml",
                 "poolServerHtml", "srvRender")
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
        body = """  sandbox.CLUSTER_POOL = snapshot;
  sandbox.srvRender([{id: "srv-a", label: "A", online: true,
                      gpus: [], domains: {}}]);
  calls.result = calls.html['srvList'];"""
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
                      "oldest_wait_s": 2.5, "updated": 995},
            "stale": {"server_id": "srv-a", "domain": "VID",
                      "active_jobs": 3, "queue_depth": 4,
                      "loaded": ["tela"], "lease_id": "lease-2",
                      "updated": 800},
            "missing_fields": {"server_id": "srv-a", "domain": "ASR",
                               "updated": 999},
            "bad_loaded_str": {"server_id": "srv-a", "domain": "IMG",
                               "active_jobs": 0, "queue_depth": 0,
                               "loaded": "qwen", "updated": 999},
            "bad_loaded_obj": {"server_id": "srv-a", "domain": "VID",
                               "active_jobs": 1, "queue_depth": 2,
                               "loaded": {"qwen": True}, "updated": 999},
            "missing_loaded": {"server_id": "srv-a", "domain": "OCR",
                               "active_jobs": 0, "queue_depth": 0,
                               "updated": 999},
            "missing_oldest": {"server_id": "srv-a", "domain": "IMG",
                               "active_jobs": 0, "queue_depth": 0,
                               "loaded": [], "updated": 995},
        }
        body = """  calls.result = {
    fresh: sandbox.poolHeartbeatHtml(snapshot.fresh, now, 30),
    stale: sandbox.poolHeartbeatHtml(snapshot.stale, now, 30),
    missing: sandbox.poolHeartbeatHtml(null, now, 30),
    missing_fields: sandbox.poolHeartbeatHtml(snapshot.missing_fields, now, 30),
    bad_loaded_str: sandbox.poolHeartbeatHtml(snapshot.bad_loaded_str, now, 30),
    bad_loaded_obj: sandbox.poolHeartbeatHtml(snapshot.bad_loaded_obj, now, 30),
    missing_loaded: sandbox.poolHeartbeatHtml(snapshot.missing_loaded, now, 30),
    missing_oldest: sandbox.poolHeartbeatHtml(snapshot.missing_oldest, now, 30),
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
        self.assertIn("oldest=2.5s", res["fresh"])
        self.assertIn('data-pool-hb="ok"', res["missing_oldest"])
        self.assertIn("oldest=unknown", res["missing_oldest"])
        self.assertIn("active=0", res["missing_oldest"])
        self.assertIn('data-pool-hb="stale"', res["stale"])
        self.assertIn("stale", res["stale"])
        self.assertNotIn("active=3", res["stale"])
        self.assertNotIn("queue=4", res["stale"])
        for key in ("missing", "missing_fields", "bad_loaded_str",
                    "bad_loaded_obj", "missing_loaded"):
            self.assertIn('data-pool-hb="unknown"', res[key], key)
            self.assertIn("unknown", res[key], key)
            self.assertNotIn("active=0", res[key], key)
            self.assertNotIn("queue=0", res[key], key)
            self.assertNotIn("active=1", res[key], key)
            self.assertNotIn("loaded=", res[key], key)
        self.assertIn("字段不完整 unknown", res["bad_loaded_str"])
        self.assertIn("字段不完整 unknown", res["bad_loaded_obj"])
        self.assertIn("字段不完整 unknown", res["missing_loaded"])
        self._assert_read_only(out)

    def test_domain_shapes_collapsed_and_domain_model_colors_distinct(self):
        """域形状按域默认折叠，展开后域标题与模型名使用不同颜色。"""
        names = ("esc", "poolFreshState", "poolHeartbeatHtml",
                 "poolShapeHtml")
        self._require_funcs(names)
        snapshot = {
            "shapes": [{
                "server_id": "srv-a", "domain": "TTS", "enabled": True,
                "managed": True, "source": "server",
                "models": {
                    "indextts2": {"gpus": [0], "workers": 2, "cards": 1},
                    "breeze-tts": {"gpus": [1], "workers": 2, "cards": 1},
                },
            }],
            "domains": [{
                "server_id": "srv-a", "domain": "TTS", "active_jobs": 1,
                "queue_depth": 0, "loaded": ["indextts2"], "updated": 995,
            }],
        }
        body = """  calls.result = sandbox.poolShapeHtml(
    snapshot.shapes[0], snapshot.domains, 1000, 30);"""
        out = self._run_js(_sandbox_script(
            self._sources(names), snapshot, body))
        html = out["result"] or ""
        self.assertIn('<details class="pool-shape"', html)
        self.assertNotIn(" open", html)
        self.assertIn('<summary>', html)
        self.assertIn('class="pool-shape-domain"', html)
        self.assertIn('class="pool-shape-flags"', html)
        self.assertIn('class="pool-models"', html)
        self.assertIn('data-pool-model="indextts2"', html)
        self.assertIn('data-pool-model="breeze-tts"', html)
        self.assertIn("</details>", html)
        self.assertLess(html.index("<summary"), html.index("pool-models"))
        dom_m = re.search(
            r"\.pool-shape-domain\{[^}]*color:\s*(#[0-9a-fA-F]{6})",
            self.html)
        model_m = re.search(
            r"\.pool-model b\{[^}]*color:\s*(#[0-9a-fA-F]{6})",
            self.html)
        self.assertIsNotNone(dom_m)
        self.assertIsNotNone(model_m)
        self.assertNotEqual(dom_m.group(1).lower(), model_m.group(1).lower())
        self._assert_read_only(out)

    def test_domain_shape_toggle_state_persists_across_rerender(self):
        """展开/收起状态通过 POOL_OPEN_SHAPES 跨 srvRender 重绘保持。"""
        names = ("esc", "poolFreshState", "poolHeartbeatHtml",
                 "poolShapeHtml", "poolShapeToggle")
        self._require_funcs(names)
        snapshot = {
            "shapes": [{
                "server_id": "srv-a", "domain": "TTS", "enabled": True,
                "managed": True, "source": "server",
                "models": {"indextts2": {"gpus": [0], "workers": 2,
                                         "cards": 1}},
            }],
            "domains": [],
        }
        body = """  const shape = snapshot.shapes[0];
  const closed = sandbox.poolShapeHtml(shape, snapshot.domains, 1000, 30);
  sandbox.poolShapeToggle({dataset: {server: "srv-a", domain: "TTS"},
                           open: true});
  const opened = sandbox.poolShapeHtml(shape, snapshot.domains, 1000, 30);
  sandbox.poolShapeToggle({dataset: {server: "srv-a", domain: "TTS"},
                           open: false});
  const closedAgain = sandbox.poolShapeHtml(
    shape, snapshot.domains, 1000, 30);
  calls.result = {closed, opened, closedAgain};"""
        out = self._run_js(_sandbox_script(
            self._sources(names), snapshot, body,
            extra_sandbox_js="POOL_OPEN_SHAPES: new Set(),"))
        res = out["result"]
        self.assertNotIn(" open", res["closed"])
        self.assertIn('data-domain="TTS" open', res["opened"])
        self.assertNotIn(" open", res["closedAgain"])
        self._assert_read_only(out)

    def test_center_local_card_is_compact_and_hides_gpu_panels(self):
        """中心角色本机卡片只显示中心信息，不展示域形状/槽位/GPU/驻留/Agent 操作。"""
        names = ("esc", "poolSlotState", "poolFreshState", "poolHeartbeatHtml",
                 "poolSlotHtml", "poolShapeHtml", "poolShapeToggle",
                 "poolServerHtml", "srvRender")
        self._require_funcs(names)
        snapshot = {
            "slots": [],
            "shapes": [{
                "server_id": "local", "domain": "IMG", "enabled": True,
                "managed": True, "source": "local", "models": {},
            }],
            "domains": [],
        }
        servers = [{
            "id": "local", "label": "本机（当前服务器）",
            "address": "192.168.0.50", "local": True, "online": True,
            "role": "center", "schedulable": False, "gpus": [],
            "domains": {
                "IMG": {"enabled": True, "state": "stopped"},
                "TTS": {"enabled": True, "state": "stopped"},
            },
            "resident": {"tts": "stopped", "tela": {"h3v": 0}},
        }]
        body = """  sandbox.CLUSTER_POOL = snapshot;
  sandbox.srvRender(serversPayload);
  calls.result = calls.html['srvList'];"""
        out = self._run_js(_sandbox_script(
            self._sources(names), snapshot, body, servers=servers))
        html = out["result"] or ""
        self.assertIn('data-center-local="1"', html)
        self.assertIn("本机（当前服务器）", html)
        self.assertIn("192.168.0.50", html)
        self.assertIn("中心服务在线", html)
        self.assertIn("角色：center", html)
        self.assertIn("中心本机", html)
        self.assertIn("中心调度", html)
        self.assertIn("不执行模型", html)
        self.assertIn("不参与 GPU 租约", html)
        self.assertIn("无 GPU", html)
        for hidden in ("data-pool-server", "data-domain=", "data-pool-model",
                       "无槽位数据", "无心跳", "驻留：", "重装 Agent",
                       "安装 Agent", "编辑", "域形状（只读）"):
            self.assertNotIn(hidden, html)
        self._assert_read_only(out)

    def test_stale_uses_server_time_under_browser_clock_skew(self):
        """浏览器时钟快偏/慢偏时，使用 server_time 偏差校正后判断 fresh/stale。"""
        names = ("esc", "poolFreshState", "poolHeartbeatHtml",
                 "poolShapeHtml", "poolServerHtml", "srvRender",
                 "loadClusterPool", "loadServers")
        self._require_funcs(names)
        snapshot = {
            "slots": [],
            "shapes": [
                {"server_id": "srv-a", "domain": "IMG", "enabled": True,
                 "managed": True, "source": "server", "models": {}},
                {"server_id": "srv-a", "domain": "VID", "enabled": True,
                 "managed": True, "source": "server", "models": {}},
            ],
            "domains": [
                {"server_id": "srv-a", "domain": "IMG",
                 "active_jobs": 0, "queue_depth": 2, "loaded": [],
                 "updated": 995},
                {"server_id": "srv-a", "domain": "VID",
                 "active_jobs": 1, "queue_depth": 1,
                 "loaded": ["tela"], "updated": 900},
            ],
            "server_time": 1000,
        }
        servers = [{"id": "srv-a", "label": "节点A", "online": True,
                    "gpus": [], "domains": {}}]
        body = """  await sandbox.loadServers();
  calls.result = {
    html: calls.html['srvList'],
    offset: sandbox._POOL_SERVER_OFFSET,
    img: sandbox.poolFreshState(snapshot.domains[0],
                                sandbox.Date.now() / 1000, 30),
    vid: sandbox.poolFreshState(snapshot.domains[1],
                                sandbox.Date.now() / 1000, 30),
  };"""
        # 快偏 +3600s / 慢偏 -2000s（相对于服务端 1000s）
        for label, browser_sec, want_offset in (
                ("fast", 4600, -3600), ("slow", -1000, 2000)):
            with self.subTest(clock=label):
                out = self._run_js(_sandbox_script(
                    self._sources(names), snapshot, body, servers=servers,
                    extra_sandbox_js="Date: { now: () => %d }," % (
                        browser_sec * 1000)))
                res = out["result"]
                self.assertEqual(res["offset"], want_offset)
                self.assertEqual(res["img"], "ok")
                self.assertEqual(res["vid"], "stale")
                html = res["html"]
                ib = html.index('data-domain="IMG"')
                vb = html.index('data-domain="VID"')
                self.assertIn('data-pool-hb="ok"', html[ib:vb])
                self.assertIn("active=0", html[ib:vb])
                self.assertIn("queue=2", html[ib:vb])
                self.assertIn('data-pool-hb="stale"', html[vb:])
                self.assertNotIn("active=1", html[vb:])
                self.assertEqual(out["actions"], [])
                self.assertEqual(out["route"], [])

    def test_stale_falls_back_to_local_clock_when_server_time_missing_or_invalid(self):
        """缺 server_time/非有限数时回退 Date.now()/1000（兼容旧响应）。"""
        names = ("esc", "poolFreshState", "poolHeartbeatHtml",
                 "poolShapeHtml", "poolServerHtml", "srvRender",
                 "loadClusterPool", "loadServers")
        self._require_funcs(names)
        base_snapshot = {
            "slots": [],
            "shapes": [
                {"server_id": "srv-a", "domain": "IMG", "enabled": True,
                 "managed": True, "source": "server", "models": {}},
                {"server_id": "srv-a", "domain": "VID", "enabled": True,
                 "managed": True, "source": "server", "models": {}},
            ],
            "domains": [
                {"server_id": "srv-a", "domain": "IMG",
                 "active_jobs": 0, "queue_depth": 0, "loaded": [],
                 "updated": 4595},
                {"server_id": "srv-a", "domain": "VID",
                 "active_jobs": 1, "queue_depth": 2,
                 "loaded": ["tela"], "updated": 4300},
            ],
        }
        servers = [{"id": "srv-a", "label": "节点A", "online": True,
                    "gpus": [], "domains": {}}]
        body = """  await sandbox.loadServers();
  calls.result = {
    html: calls.html['srvList'],
    offset: sandbox._POOL_SERVER_OFFSET,
    img: sandbox.poolFreshState(snapshot.domains[0],
                                sandbox.Date.now() / 1000, 30),
    vid: sandbox.poolFreshState(snapshot.domains[1],
                                sandbox.Date.now() / 1000, 30),
  };"""
        # 浏览器时钟固定快偏到 4600
        fake_date = "Date: { now: () => 4600000 },"
        cases = {
            "missing": None,
            "nonfinite": (
                "return {ok: true, status: 200, json: async () => "
                "({...snapshot, server_time: Infinity})};"),
            "string": (
                "return {ok: true, status: 200, json: async () => "
                "({...snapshot, server_time: 'not-a-number'})};"),
        }
        for name, cluster_js in cases.items():
            with self.subTest(case=name):
                out = self._run_js(_sandbox_script(
                    self._sources(names), base_snapshot, body,
                    servers=servers, cluster_js=cluster_js,
                    extra_sandbox_js=fake_date))
                res = out["result"]
                self.assertIsNone(res["offset"])
                # 回退本地时钟 4600：IMG 4595 仍 fresh，VID 4300 stale
                self.assertEqual(res["img"], "ok")
                self.assertEqual(res["vid"], "stale")
                html = res["html"]
                self.assertIn('data-pool-hb="stale"', html)
                self.assertEqual(out["actions"], [])
                self.assertEqual(out["route"], [])

        # 先收到带 server_time 的响应设置偏差，再收到旧响应（无 server_time）
        # 必须清掉旧偏差，回退本地时钟。
        dynamic_js = """
      const first = !calls.poolCalls;
      calls.poolCalls = (calls.poolCalls || 0) + 1;
      return {ok: true, status: 200, json: async () => {
        return first
          ? {...snapshot, server_time: 1000}
          : snapshot;
      }};
        """
        body2 = """  await sandbox.loadClusterPool();
  const firstOffset = sandbox._POOL_SERVER_OFFSET;
  await sandbox.loadClusterPool();
  calls.result = {
    firstOffset: firstOffset,
    secondOffset: sandbox._POOL_SERVER_OFFSET,
    img: sandbox.poolFreshState(snapshot.domains[0],
                                sandbox.Date.now() / 1000, 30),
    vid: sandbox.poolFreshState(snapshot.domains[1],
                                sandbox.Date.now() / 1000, 30),
  };"""
        out = self._run_js(_sandbox_script(
            self._sources(names), base_snapshot, body2, servers=servers,
            cluster_js=dynamic_js, extra_sandbox_js=fake_date))
        res = out["result"]
        self.assertEqual(res["firstOffset"], -3600)
        self.assertIsNone(res["secondOffset"])
        self.assertEqual(res["img"], "ok")
        self.assertEqual(res["vid"], "stale")

    def test_multimodel_shapes_preserve_per_model_cards(self):
        names = ("esc", "poolSlotState", "poolFreshState", "poolHeartbeatHtml",
                 "poolSlotHtml", "poolShapeHtml", "poolServerHtml",
                 "srvRender")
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
        body = """  sandbox.CLUSTER_POOL = snapshot;
  sandbox.srvRender([
    {id: "srv-a", label: "A", online: true, gpus: [], domains: {}},
    {id: "local", label: "L", local: true, online: true,
     gpus: [], domains: {}}
  ]);
  calls.result = calls.html['srvList'];"""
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
                 "poolSlotHtml", "poolShapeHtml", "poolServerHtml")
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
        body = """  calls.result = sandbox.poolServerHtml(
    snapshot.slots[0].server_id, snapshot, now, 30);"""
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
                 "srvRender", "poolSummaryHtml")
        self._require_funcs(names)
        snapshot = {}
        body = """  const srv = [{id: "srv-on", label: "On", online: true,
                gpus: [], domains: {}}];
  sandbox.CLUSTER_POOL = null;
  sandbox.srvRender(srv);
  const none = calls.html['srvList'];
  sandbox.CLUSTER_POOL = snapshot;
  sandbox.srvRender(srv);
  const empty = calls.html['srvList'];
  sandbox.CLUSTER_POOL = {slots: [], shapes: [], domains: []};
  sandbox.srvRender(srv);
  const emptyArr = calls.html['srvList'];
  calls.result = {
    none: none,
    empty: empty,
    emptyArr: emptyArr,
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
        self.assertIn("无槽位数据 unknown", res["empty"])
        self.assertIn("无资源形状数据 unknown", res["empty"])
        self.assertIn("无槽位数据 unknown", res["onlineNoSlots"])
        self.assertNotIn('data-pool-state="free"', res["onlineNoSlots"])
        # 在线但无槽位时不伪造 free；仍保留形状中的模型/域信息
        self.assertIn("IMG", res["onlineNoSlots"])
        self._assert_read_only(out)

    def test_render_never_controls_or_changes_route(self):
        names = ("esc", "poolSlotState", "poolFreshState", "poolHeartbeatHtml",
                 "poolSlotHtml", "poolShapeHtml", "poolServerHtml",
                 "poolSummaryHtml", "srvRender")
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
        body = """  sandbox.CLUSTER_POOL = snapshot;
  sandbox.srvRender([{id: "srv-a", label: "A", online: true,
                      gpus: [], domains: {}}]);
  calls.result = {
    board: calls.html['srvList'],
    server: sandbox.poolServerHtml('srv-a', snapshot, now, 30),
    summary: sandbox.poolSummaryHtml(snapshot, now, 30),
  };"""
        out = self._run_js(_sandbox_script(
            self._sources(names), snapshot, body))
        for key in ("server", "summary"):
            html = out["result"][key]
            self.assertNotIn("<button", html)
            self.assertNotIn("onclick", html)
        board = out["result"]["board"]
        self.assertIn('data-pool-state="held"', board)
        self.assertIn('data-pool-state="free"', board)
        self.assertIn('data-pool-model="qwen"', board)
        for html in out["result"].values():
            self.assertNotIn("acquire(", html)
            self.assertNotIn("release(", html)
            self.assertNotIn("unload(", html)
            self.assertNotIn("drain(", html)
        self._assert_read_only(out)

    def test_load_servers_and_srv_render_show_readonly_pool(self):
        names = ("esc", "poolSlotState", "poolFreshState", "poolHeartbeatHtml",
                 "poolSlotHtml", "poolShapeHtml", "poolServerHtml",
                 "poolSummaryHtml", "srvRender", "loadClusterPool",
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
            self.assertEqual(
                (call["opts"] or {}).get("method") or "GET", "GET")
        self.assertTrue(out["fetch"][1]["opts"]["hasSignal"])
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

    def test_load_servers_pool_failure_nonjson_preserve_legacy_list(self):
        names = ("esc", "poolSlotState", "poolFreshState", "poolHeartbeatHtml",
                 "poolSlotHtml", "poolShapeHtml", "poolServerHtml",
                 "srvRender", "loadClusterPool", "loadServers")
        self._require_funcs(names)
        servers = [
            {"id": "srv-a", "label": "节点A", "address": "10.0.0.10",
             "online": True, "drain": False, "gpus": [],
             "domains": {"IMG": {"enabled": True}}},
        ]
        cases = {
            "network": 'throw new Error("network down");',
            "http": ('return {ok: false, status: 500, '
                     'json: async () => ({detail: "bad"})};'),
            "nonjson": ('return {ok: true, status: 200, '
                        'json: async () => { '
                        'throw new SyntaxError("non-json"); }};'),
        }
        body = """  await sandbox.loadServers();
  calls.result = {html: calls.html['srvList'],
                  pool: sandbox.CLUSTER_POOL};"""
        for mode, js in cases.items():
            with self.subTest(mode=mode):
                out = self._run_js(_sandbox_script(
                    self._sources(names),
                    {"slots": [{"server_id": "srv-a", "gpu": 0,
                                "state": "free"}],
                     "shapes": [], "domains": []},
                    body, servers=servers, cluster_js=js))
                res = out["result"]
                self.assertIn("节点A", res["html"])
                self.assertIn("卡池观测不可用 unknown", res["html"])
                self.assertNotIn('data-pool-state="free"', res["html"])
                self.assertIsNone(res["pool"])
                self.assertEqual(out["actions"], [])
                self.assertEqual(out["route"], [])
                self.assertEqual(
                    [c["url"] for c in out["fetch"]],
                    ["/api/servers", "/api/cluster/status"])
                for call in out["fetch"]:
                    self.assertEqual(
                        (call["opts"] or {}).get("method") or "GET", "GET")

    def test_load_servers_nonjson_servers_payload_shows_error(self):
        names = ("esc", "poolSlotState", "poolFreshState", "poolHeartbeatHtml",
                 "poolSlotHtml", "poolShapeHtml", "poolServerHtml",
                 "srvRender", "loadClusterPool", "loadServers")
        self._require_funcs(names)
        servers_js = ('return {ok: true, status: 200, '
                      'json: async () => { throw new SyntaxError("bad"); }};')
        body = """  await sandbox.loadServers();
  calls.result = calls.html['srvList'];"""
        out = self._run_js(_sandbox_script(
            self._sources(names), {}, body, servers_js=servers_js))
        self.assertIn("加载失败", out["result"])
        self.assertEqual(
            [c["url"] for c in out["fetch"]], ["/api/servers"])
        self.assertEqual(out["actions"], [])
        self.assertEqual(out["route"], [])

    def test_load_servers_slow_pool_times_out_and_keeps_list(self):
        names = ("esc", "poolSlotState", "poolFreshState", "poolHeartbeatHtml",
                 "poolSlotHtml", "poolShapeHtml", "poolServerHtml",
                 "srvRender", "loadClusterPool", "loadServers")
        self._require_funcs(names)
        servers = [
            {"id": "srv-a", "label": "节点A", "address": "10.0.0.10",
             "online": True, "gpus": [], "domains": {}},
        ]
        cluster_js = """
      return new Promise((resolve, reject) => {
        calls.poolAborted = false;
        if (opts && opts.signal) {
          opts.signal.addEventListener('abort', () => {
            calls.poolAborted = true;
            reject(new Error('aborted'));
          });
        }
      });
        """
        extra = ('setTimeout: (fn, ms, ...args) => '
                 'global.setTimeout(fn, ms >= 1000 ? 30 : ms, ...args),')
        body = """  const p = sandbox.loadServers();
  await new Promise(r => setTimeout(r, 10));
  const mid = calls.html['srvList'];
  await p;
  calls.result = {mid: mid, final: calls.html['srvList'],
                  pool: sandbox.CLUSTER_POOL,
                  aborted: calls.poolAborted};"""
        out = self._run_js(_sandbox_script(
            self._sources(names), {}, body, servers=servers,
            cluster_js=cluster_js, extra_sandbox_js=extra))
        res = out["result"]
        self.assertIn("节点A", res["mid"])
        self.assertIn("卡池观测不可用 unknown", res["mid"])
        self.assertIn("节点A", res["final"])
        self.assertIsNone(res["pool"])
        self.assertTrue(res["aborted"])
        self.assertTrue(out["fetch"][1]["opts"]["hasSignal"])
        self.assertEqual(out["actions"], [])
        self.assertEqual(out["route"], [])

    def test_load_servers_renders_servers_before_pool_update(self):
        names = ("esc", "poolSlotState", "poolFreshState", "poolHeartbeatHtml",
                 "poolSlotHtml", "poolShapeHtml", "poolServerHtml",
                 "srvRender", "loadClusterPool", "loadServers")
        self._require_funcs(names)
        snapshot = {
            "slots": [
                {"server_id": "srv-a", "gpu": 0, "state": "held",
                 "holder": "IMG", "lease_id": "lease-1",
                 "health": "ok", "reserved": False},
            ],
            "shapes": [
                {"server_id": "srv-a", "domain": "IMG",
                 "enabled": True, "managed": True, "source": "server",
                 "models": {"zimage": {"gpus": [1], "workers": 1,
                                       "cards": 1}}},
            ],
            "domains": [],
        }
        servers = [
            {"id": "srv-a", "label": "节点A", "address": "10.0.0.10",
             "online": True, "gpus": [], "domains": {}},
        ]
        cluster_js = """
      return new Promise((resolve) => {
        sandbox.__resolveCluster = () => resolve({
          ok: true, status: 200, json: async () => snapshot});
      });
        """
        body = """  const p = sandbox.loadServers();
  await new Promise(r => setTimeout(r, 20));
  const before = calls.html['srvList'];
  const poolBefore = sandbox.CLUSTER_POOL;
  sandbox.__resolveCluster();
  await p;
  calls.result = {before: before, after: calls.html['srvList'],
                  poolBefore: poolBefore,
                  poolAfter: sandbox.CLUSTER_POOL};"""
        out = self._run_js(_sandbox_script(
            self._sources(names), snapshot, body, servers=servers,
            cluster_js=cluster_js))
        res = out["result"]
        self.assertIn("节点A", res["before"])
        self.assertNotIn('data-pool-state="held"', res["before"])
        self.assertIn("卡池观测不可用 unknown", res["before"])
        self.assertIsNone(res["poolBefore"])
        self.assertIn('data-pool-state="held"', res["after"])
        self.assertIn('data-pool-model="zimage"', res["after"])
        self.assertIsInstance(res["poolAfter"], dict)
        self.assertEqual(
            [c["url"] for c in out["fetch"]],
            ["/api/servers", "/api/cluster/status"])
        self.assertEqual(out["actions"], [])
        self.assertEqual(out["route"], [])

    def test_load_servers_and_pool_refresh_do_not_overlap(self):
        names = ("esc", "poolSlotState", "poolFreshState", "poolHeartbeatHtml",
                 "poolSlotHtml", "poolShapeHtml", "poolServerHtml",
                 "srvRender", "loadClusterPool", "loadServers")
        self._require_funcs(names)
        servers = [
            {"id": "srv-a", "label": "节点A", "online": True,
             "gpus": [], "domains": {}},
        ]
        cluster_js = """
      return new Promise((resolve) => {
        sandbox.__resolveCluster = () => resolve({
          ok: true, status: 200, json: async () => snapshot});
      });
        """
        body = """  const p1 = sandbox.loadServers();
  const p2 = sandbox.loadServers();
  await new Promise(r => setTimeout(r, 10));
  const servers1 = calls.fetch.filter(
    c => c.url === '/api/servers').length;
  const p3 = sandbox.loadServers();
  await new Promise(r => setTimeout(r, 10));
  const servers2 = calls.fetch.filter(
    c => c.url === '/api/servers').length;
  const cluster1 = calls.fetch.filter(
    c => c.url === '/api/cluster/status').length;
  sandbox.__resolveCluster();
  await Promise.all([p1, p3]);
  calls.result = {servers1: servers1, servers2: servers2,
                  cluster1: cluster1, final: calls.html['srvList']};"""
        out = self._run_js(_sandbox_script(
            self._sources(names),
            {"slots": [{"server_id": "srv-a", "gpu": 0,
                        "state": "free", "holder": None,
                        "lease_id": None, "health": "ok",
                        "reserved": False}],
             "shapes": [], "domains": []},
            body, servers=servers, cluster_js=cluster_js))
        res = out["result"]
        self.assertEqual(res["servers1"], 1)
        self.assertEqual(res["servers2"], 2)
        self.assertEqual(res["cluster1"], 1)
        self.assertIn("节点A", res["final"])
        self.assertIn('data-pool-state="free"', res["final"])
        self.assertEqual(out["actions"], [])
        self.assertEqual(out["route"], [])

    def test_dashboard_integration_renders_readonly_pool_summary(self):
        names = ("esc", "dbColor", "dbLbl", "dbGpuCard", "dbDomText",
                 "dbRenderGpuByServers", "poolSlotState", "poolSummaryHtml",
                 "loadDashboard")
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
            ],
            "shapes": [],
            "domains": [],
            "servers": {},
        }
        servers = [
            {"id": "local", "label": "本机", "local": True,
             "online": True, "gpus": [], "domains": {}},
        ]
        body = """  await sandbox.loadDashboard();
  calls.result = {queue: calls.html['dbQueueBox'],
                  servers: calls.html['dbServersBox'],
                  gpu: calls.html['dbGpu']};"""
        out = self._run_js(_sandbox_script(
            self._sources(names), snapshot, body, servers=servers))
        res = out["result"]
        self.assertIn("池（只读）", res["queue"])
        self.assertIn("free 1 · held 1 · reserved 1 · unknown 1",
                      res["queue"])
        self.assertIn("中心租约", res["queue"])
        self.assertIn("本机", res["servers"])
        self.assertEqual(out["actions"], [])
        self.assertEqual(out["route"], [])
        urls = [c["url"] for c in out["fetch"]]
        self.assertIn("/api/cluster/status", urls)
        self.assertIn("/api/servers", urls)
        for call in out["fetch"]:
            self.assertEqual(
                (call["opts"] or {}).get("method") or "GET", "GET")


    def test_tts_queue_chip_label_separates_running_and_waiting(self):
        html = open(INDEX_HTML, encoding="utf-8").read()
        self.assertIn("TTS 运行 ${tAct} · 等待 ${tWait}", html)
        self.assertNotIn("TTS 运行 ${pair}", html)
        # 仪表盘 TTS 运行/等待使用聚合 targets 总数，不再按 current key 取单个 target
        self.assertIn("const ttAct = ttv.reduce", html)
        # 聚合 key `model@group:gid@sid` 仍按模型前缀识别驻留，不误标“等图像”
        self.assertIn("const tHotModels = new Set", html)
        self.assertIn("tHotModels.has(tModel)", html)
        self.assertIn("TTS 等待图像 ${tAct}", html)


    def test_ocr_paddle_queue_chip_renders_running_waiting_and_tooltip(self):
        self._require_node()
        src = _extract_function(self.html, "refreshStatus")
        self.assertIsNotNone(src, "index.html 缺少 refreshStatus")
        status = {
            "queue": {"current": None, "waiting": 0, "targets": {}},
            "tts_queue": {"hot": "indextts2", "targets": {
                "indextts2@group:g@srv-70": {
                    "active": 2, "waiting": 3, "concurrency": 2,
                    "oldest_wait_s": 1.0}}},
            "ocr_queue": {
                "active": 3, "waiting": 7, "oldest_wait_s": 2.0,
                "servers": {
                    "srv-70": {"active": 2, "waiting": 3,
                               "oldest_wait_s": 1.5},
                    "srv-d314847b": {"active": 1, "waiting": 4,
                                     "oldest_wait_s": 2.0}}},
            "paddleocr_queue": {
                "active": 5, "waiting": 8, "oldest_wait_s": 0.5,
                "servers": {
                    "srv-70": {"active": 5, "waiting": 6,
                               "oldest_wait_s": 0.5},
                    "srv-d314847b": {"active": 0, "waiting": 2,
                                     "oldest_wait_s": None}}},
        }
        out = self._run_js(_sandbox_script(
            [src], {"slots": [], "shapes": [], "domains": []},
            "  await sandbox.refreshStatus();\n"
            "  calls.result = calls.text['queueChip'];",
            status_snapshot=status,
            extra_sandbox_js="loadedModel: null,"))
        text = out["result"]
        self.assertIn("TTS 运行 2 · 等待 3", text)
        self.assertIn("MinerU 运行 3 · 等待 7", text)
        self.assertIn("PA 运行 5 · 等待 8", text)
        tip = out["title"].get("queueChip", "")
        self.assertIn("TTS indextts2@group:g@srv-70", tip)
        self.assertIn("MinerU srv-70：运行 2 · 等待 3", tip)
        self.assertIn("PA srv-70：运行 5 · 等待 6", tip)
        # 0 队列不增加噪音，仍显示空闲
        out0 = self._run_js(_sandbox_script(
            [src], {"slots": [], "shapes": [], "domains": []},
            "  await sandbox.refreshStatus();\n"
            "  calls.result = calls.text['queueChip'];",
            status_snapshot={
                "queue": {"current": None, "waiting": 0, "targets": {}},
                "tts_queue": {"hot": None, "targets": {}},
                "ocr_queue": {"active": 0, "waiting": 0,
                              "oldest_wait_s": None, "servers": {}},
                "paddleocr_queue": None},
            extra_sandbox_js="loadedModel: null,"))
        self.assertEqual(out0["result"], "队列：空闲")

    def test_ocr_paddle_queue_chip_appends_to_running_and_prep_states(self):
        self._require_node()
        src = _extract_function(self.html, "refreshStatus")
        self.assertIsNotNone(src)
        base = {
            "queue": {
                "current": "direct:qwen", "waiting": 3,
                "targets": {"direct:qwen": {"active": 1, "waiting": 3}}},
            "loaded": "qwen", "img_running": True,
            "tts_queue": {"hot": None, "targets": {}},
            "ocr_queue": {
                "active": 1, "waiting": 2, "oldest_wait_s": 5.0,
                "servers": {
                    "srv-70": {"active": 1, "waiting": 2,
                               "oldest_wait_s": 5.0},
                    "srv-idle": {"active": 0, "waiting": 0,
                                 "oldest_wait_s": 0.0}}},
            "paddleocr_queue": {
                "active": 0, "waiting": 1, "oldest_wait_s": 0.0,
                "servers": {
                    "srv-71": {"active": 0, "waiting": 1,
                               "oldest_wait_s": 0.0},
                    "srv-idle": {"active": 0, "waiting": 0,
                                 "oldest_wait_s": 0.0}}},
        }
        out = self._run_js(_sandbox_script(
            [src], {"slots": [], "shapes": [], "domains": []},
            "  await sandbox.refreshStatus();\n"
            "  calls.result = calls.text['queueChip'];",
            status_snapshot=base,
            extra_sandbox_js="loadedModel: null,"))
        self.assertEqual(
            out["result"],
            "队列：direct:qwen 运行中 1/3 · MinerU 运行 1 · 等待 2"
            " · PA 运行 0 · 等待 1")
        tip = out["title"].get("queueChip", "")
        self.assertIn("MinerU srv-70：运行 1 · 等待 2", tip)
        self.assertIn("PA srv-71：运行 0 · 等待 1", tip)
        self.assertNotIn("srv-idle", tip)
        # prep 分支：目标未就绪时也应保留 OCR/PA 队列摘要
        prep = dict(base)
        prep["loaded"] = "h3"
        prep["queue"] = {
            "current": "direct:qwen", "waiting": 1,
            "targets": {"direct:qwen": {"active": 1, "waiting": 1}}}
        out_prep = self._run_js(_sandbox_script(
            [src], {"slots": [], "shapes": [], "domains": []},
            "  await sandbox.refreshStatus();\n"
            "  calls.result = calls.text['queueChip'];",
            status_snapshot=prep,
            extra_sandbox_js="loadedModel: null,"))
        self.assertEqual(
            out_prep["result"],
            "队列：direct:qwen 准备中 1 · MinerU 运行 1 · 等待 2"
            " · PA 运行 0 · 等待 1")


    def test_lease_location_chip_and_tooltip(self):
        self._require_node()
        src = _extract_function(self.html, "refreshStatus")
        self.assertIsNotNone(src)
        status = {
            "queue": {"current": None, "waiting": 0, "targets": {}},
            "tts_queue": {"hot": None, "targets": {}},
            "leases": [
                {"lease_id": "lease-a", "server_id": "srv-70",
                 "label": "AI.01", "host": "192.168.0.70",
                 "domain": "TTS", "gpus": [0, 1], "workers": 4,
                 "group_id": "grp-1", "epoch": 1, "expires_at": 123.0},
                {"lease_id": "lease-b", "server_id": "srv-d314847b",
                 "label": "AI.02", "host": "192.168.0.71",
                 "domain": "TTS", "gpus": [0], "workers": 2,
                 "group_id": "grp-2", "epoch": 2, "expires_at": 0},
            ],
        }
        out = self._run_js(_sandbox_script(
            [src], {"slots": [], "shapes": [], "domains": []},
            "  await sandbox.refreshStatus();\n"
            "  calls.result = calls.text['queueChip'];",
            status_snapshot=status,
            extra_sandbox_js="loadedModel: null,"))
        self.assertEqual(
            out["result"],
            "队列：空闲 · 租约：AI.01(70) GPU0,GPU1 TTS"
            " / AI.02(71) GPU0 TTS")
        tip = out["title"].get("queueChip", "")
        self.assertIn("租约 AI.01(70) GPU0,GPU1 TTS · grp-1"
                      " · workers 4 · 到期 123", tip)
        self.assertIn("租约 AI.02(71) GPU0 TTS · grp-2 · workers 2", tip)
        # 无活动租约时明确显示租约：无
        out0 = self._run_js(_sandbox_script(
            [src], {"slots": [], "shapes": [], "domains": []},
            "  await sandbox.refreshStatus();\n"
            "  calls.result = calls.text['queueChip'];",
            status_snapshot={
                "queue": {"current": None, "waiting": 0, "targets": {}},
                "tts_queue": {"hot": None, "targets": {}},
                "leases": []},
            extra_sandbox_js="loadedModel: null,"))
        self.assertEqual(out0["result"], "队列：空闲 · 租约：无")
        self.assertIn("租约：无", out0["title"].get("queueChip", ""))


    def test_render_model_table_me_map_scope_across_img_vid_tts(self):
        names = ("esc", "modelCfgPositiveWorker", "pronBadge",
                 "renderModelTable")
        sources = [_extract_function(self.html, n) for n in names]
        for n, src in zip(names, sources):
            self.assertIsNotNone(src, "index.html 缺少函数 %s" % n)
        script = """'use strict';
const vm = require('vm');
const tb = {innerHTML: ''};
const cg = {textContent: ''};
const document = {
  querySelector: (sel) => sel === '#modelTable tbody' ? tb : null,
  getElementById: (id) => id === 'comfyGpus' ? cg : null,
};
const sandbox = {console, JSON, Math, Number, String, Array, Object,
  Boolean, Set, Map, encodeURIComponent, parseInt, document};
vm.createContext(sandbox);
const TTS_PRON = {};
%s
renderModelTable({
  gpu_indices: [0, 1],
  img_models: {qwen: {gpus: [0, 1], workers: 2, cards: 2}},
  model_enabled: {qwen: true, h3v: true},
  tts_models: {indextts2: {gpus: [0], workers: 2,
                           workers_map: {'0': 2}}},
  asr_models: {},
  tts_gpu_workers: {},
  model_concurrency: {},
  api_store: {},
});
process.stdout.write(JSON.stringify({html: tb.innerHTML, cg: cg.textContent}));
""" % "\n".join(sources)
        out = self._run_js(script)
        self.assertIn("VID 运行", out["html"])
        self.assertIn('data-domain="TTS" data-grp="tts" data-model="indextts2"',
                      out["html"])
        self.assertIn("ASR 运行", out["html"])
        self.assertIn("ComfyUI 托管 GPU", out["cg"])


if __name__ == "__main__":
    unittest.main()
