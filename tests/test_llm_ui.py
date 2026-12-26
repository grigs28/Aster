"""LLM 域页签的 Node vm 行为测试。

用 Node ``vm`` 执行 ``index.html`` 中的真实函数，只 mock 外部副作用
（DOM / fetch / 确认框 / 提示），断言服务器抽屉 LLM 页签的渲染、交互与
保存 payload 形状，以及添加服务器对话框、服务器卡片域标记与看板域卡片。
"""
import json
import os
import re
import shutil
import subprocess
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_HTML = os.path.join(ROOT, "index.html")

BASE_FUNCS = (
    "esc",
    "srvGpuUnion",
    "srvGpuInventory",
    "srvModelMax",
    "srvDrawerStatusText",
    "srvDrawerOpen",
    "srvDrawerAnyDirty",
    "srvDrawerTabs",
    "srvDrawerTab",
    "srvDrawerRenderPane",
    "srvDrawerDom",
    "srvDrawerManaged",
    "srvDrawerMarkManaged",
    "srvDrawerGpuNum",
    "srvDrawerCards",
    "srvDrawerConc",
    "srvDrawerTimeout",
    "srvDrawerRetention",
    "srvDrawerApiStore",
    "srvDrawerFallback",
    "srvDrawerEnabled",
    "srvDrawerBody",
    "srvDrawerValidate",
    "srvDrawerSyncInputs",
    "srvDrawerSave",
    "srvDomChips",
)
DASH_FUNCS = (
    "dbColor",
    "dbLbl",
    "dbGpuCard",
    "dbDomText",
    "dbRenderGpuByServers",
    "loadDashboard",
)

SRV_MODELS_FIXTURE = {
    "IMG": ["qwen", "zimage", "moss", "edit", "h3", "h3t",
            "flux2klein", "nemotron"],
    "VID": ["h3v", "h3ray", "k6"],
    "TTS": ["qwen3-tts", "cosyvoice3", "indextts2", "indextts2-5",
            "breeze-tts", "fish-s2-pro", "gpt-sovits", "moss", "moss-vg",
            "moss15", "moss15-8b", "voxcpm2"],
    "ASR": ["qwen3-asr-1.7b", "paraformer-zh", "sensevoice-small",
            "whisper-large-v3-turbo", "granite-speech-4.1-2b"],
    "OCR": ["mineru"],
    "PADDLEOCR": ["vl", "v6"],
}


def _extract_function(html, name):
    """从 index.html 提取 ``function name(...) { ... }`` 源码。"""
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

    def can_start_regex(ch):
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
            elif ch == "/" and (not prev_sig or can_start_regex(prev_sig)):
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


def _extract_const_array(html, name):
    match = re.search(
        r"const\s+%s\s*=\s*(\[[^\]]*\])\s*;" % re.escape(name), html)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except ValueError:
        return None


def _sandbox_script(sources, body, srv_domains, srv_models=None,
                    units_js=None, servers=None, status=None):
    calls = {
        "fetch": [],
        "confirm": [],
        "toast": [],
        "html": {},
        "text": {},
        "result": None,
    }
    if srv_models is None:
        srv_models = SRV_MODELS_FIXTURE
    if servers is None:
        servers = []
    if status is None:
        status = {}
    if units_js is None:
        units_js = (
            'return {ok: true, status: 200, json: async () => '
            '({ok: true, units: [{name: "a.service", state: "inactive"}, '
            '{name: "b.service", state: "active"}]})};')
    return """'use strict';
const vm = require('vm');
const calls = %(calls)s;
const serversPayload = %(servers)s;
const statusPayload = %(status)s;
const elements = {};
function mkEl(id){
  const el = {
    id, value: '', checked: false, disabled: false, style: {},
    focus: () => {},
    set innerHTML(v){ calls.html[id] = String(v); },
    get innerHTML(){ return calls.html[id] || ''; },
    set textContent(v){ calls.text[id] = String(v); },
    get textContent(){ return calls.text[id] || ''; },
  };
  return el;
}
const sandbox = {
  console, JSON, Math, Number, String, Array, Object, Boolean, Promise,
  Set, Map, RegExp, Error, encodeURIComponent, parseInt, isNaN,
  Date: global.Date,
  setTimeout: global.setTimeout.bind(global),
  clearTimeout: global.clearTimeout.bind(global),
  SRV_DRW: null,
  SRV_CACHE: [],
  CURRENT_PAGE: 'servers',
  IS_ADMIN: true,
  CLUSTER_POOL: null,
  SRV_DOMAINS: %(srv_domains)s,
  SRV_MODELS: %(srv_models)s,
  SRV_FALLBACK_KEY: {IMG: 'img_fallback', TTS: 'tts_fallback', ASR: 'asr_fallback'},
  SRV_NEED: {qwen: 2, zimage: 1, moss: 2, edit: 2, h3: 1, h3t: 1,
             h3v: 1, h3ray: 2, k6: 1},
  SRV_FIXED: new Set(),
  SRV_PER_CARD_MAX: {},
  SRV_COMFY_ONLY: new Set(),
  SRV_DESIGN: new Set(),
  SRV_PRON: new Set(),
  SRV_HIST: {},
  SRV_TIPS: {},
  SRV_SR: {},
  srvDrawerPrefill: async () => {},
  srvDrawerAvail: async () => {},
  srvDrawerPreload: () => {},
  loadServers: async () => {},
  showToast: (...args) => { calls.toast.push(args.map(String)); },
  confirm: (msg) => { calls.confirm.push(String(msg)); return true; },
  fetch: async (url, opts) => {
    const method = (opts && opts.method) || 'GET';
    calls.fetch.push({
      url: String(url), method: method,
      opts: opts ? {method: method, cache: opts.cache || null,
                    body: opts.body || null} : null,
    });
    const u = String(url);
    if (u.indexOf('/api/servers/') === 0 && u.endsWith('/llm/units')) {
      %(units_js)s
    }
    if (u === '/api/servers') {
      return {ok: true, status: 200, json: async () => ({servers: serversPayload})};
    }
    if (u === '/api/status') {
      return {ok: true, status: 200, json: async () => statusPayload};
    }
    if (u === '/api/gpu') {
      return {ok: true, status: 200, json: async () => []};
    }
    if (u === '/api/asr/models') {
      return {ok: true, status: 200, json: async () => ({models: {}})};
    }
    if (u === '/api/cluster/status') {
      return {ok: true, status: 200, json: async () =>
        ({slots: [], shapes: [], domains: []})};
    }
    return {ok: true, status: 200, json: async () => ({ok: true})};
  },
  document: {
    activeElement: {focus: () => {}},
    body: {style: {}},
    getElementById: (id) => {
      if (!elements[id]) elements[id] = mkEl(id);
      return elements[id];
    },
    querySelectorAll: () => [],
    addEventListener: () => {},
  },
  window: {IS_ADMIN: true, scrollTo: () => {}, location: {}, history: {}},
};
vm.createContext(sandbox);
%(sources)s
(async () => {
%(body)s
  process.stdout.write(JSON.stringify(calls));
})().catch((error) => {
  console.error(error && error.stack || error);
  process.exit(1);
});
""" % {
        "calls": json.dumps(calls, ensure_ascii=False),
        "servers": json.dumps(servers, ensure_ascii=False),
        "status": json.dumps(status, ensure_ascii=False),
        "srv_domains": json.dumps(srv_domains, ensure_ascii=False),
        "srv_models": json.dumps(srv_models, ensure_ascii=False),
        "units_js": units_js,
        "sources": "\n".join(
            "vm.runInContext(%s, sandbox, {filename: 'index-functions.js'});"
            % json.dumps(source, ensure_ascii=False)
            for source in sources),
        "body": body,
    }


def _attr_value(tag, attr):
    match = re.search(r'\b%s="([^"]*)"' % re.escape(attr), tag)
    return match.group(1) if match else None


def _has_checked(tag):
    return bool(re.search(r"\schecked(?:\s|=|>|/)", tag))


class LlmUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(INDEX_HTML, encoding="utf-8") as handle:
            cls.html = handle.read()
        cls.node = shutil.which("node")
        cls.srv_domains = _extract_const_array(cls.html, "SRV_DOMAINS")
        cls.sources = {}
        cls.llm_names = re.findall(
            r"\bfunction\s+(llm[A-Za-z0-9_]*)\s*\(", cls.html)
        for name in list(BASE_FUNCS) + list(DASH_FUNCS) + cls.llm_names:
            cls.sources[name] = _extract_function(cls.html, name)

    def setUp(self):
        if not self.node:
            self.skipTest("未找到 node，跳过前端行为测试")

    def _require_names(self, names):
        sources = []
        for name in names:
            source = self.sources.get(name)
            self.assertIsNotNone(
                source, "index.html 缺少函数 %s" % name)
            sources.append(source)
        return sources

    def _run(self, names, body, **kwargs):
        sources = self._require_names(names)
        if "srv_domains" not in kwargs:
            kwargs["srv_domains"] = self.srv_domains
        script = _sandbox_script(sources, body, **kwargs)
        proc = subprocess.run(
            [self.node, "-"], input=script, text=True,
            capture_output=True, timeout=60)
        self.assertEqual(
            proc.returncode, 0,
            "Node 执行失败:\nSTDOUT:\n%s\nSTDERR:\n%s" % (
                proc.stdout, proc.stderr))
        return json.loads(proc.stdout)

    def _server(self, llm=None, gpus=4, reserved=None):
        server = {
            "id": "s1", "label": "节点1", "online": True,
            "gpus": [{"index": g} for g in range(gpus)],
            "domains": {},
        }
        if llm is not None:
            server["domains"]["LLM"] = llm
        if reserved is not None:
            server["reserved_gpus"] = reserved
        return server

    def _llm_server(self, kind="vllm", health_path=None):
        row = {
            "enabled": True, "unit": "a.service", "kind": kind,
            "gpus": [3], "port": 8001, "concurrency": 4,
        }
        if health_path is not None:
            row["health_path"] = health_path
        return self._server(llm={"enabled": True, "models": {"m1": row}})

    def _row(self, html, idx=0):
        match = re.search(
            r'<tr\b[^>]*\bdata-llmrow="%d"[^>]*>(.*?)</tr>' % idx,
            html, re.S)
        self.assertIsNotNone(match, "缺少 LLM 模型行 %d" % idx)
        return match.group(0)

    def _open_body(self, server, after=""):
        return (
            "  sandbox.srvDrawerOpen(%s);\n"
            "  await new Promise(r => setTimeout(r, 20));\n"
            "  const pane = calls.html['srvDrvPane'] || '';\n"
            "%s\n" % (
                json.dumps(server, ensure_ascii=False), after))

    def test_srv_domains_and_add_server_dialog_include_llm(self):
        self.assertIsNotNone(self.srv_domains, "无法解析 SRV_DOMAINS")
        self.assertIn("LLM", self.srv_domains)
        self.assertIn("PADDLEOCR", self.srv_domains)
        add_block = self.html[self.html.index('id="srvAdd"'):]
        add_block = add_block[:add_block.index('id="srvAgentBox"')]
        self.assertIn('data-srvdom="LLM"', add_block)
        self.assertIn('data-srvdom="PADDLEOCR"', add_block)

    def test_llm_tab_renders_configured_row(self):
        server = self._llm_server()
        body = self._open_body(server, """
  calls.result = {
    pane: pane,
    tab: sandbox.SRV_DRW.tab,
  };""")
        out = self._run(BASE_FUNCS + tuple(self.llm_names), body)
        self.assertEqual(out["result"]["tab"], "LLM")
        html = out["result"]["pane"]
        row = self._row(html, 0)
        unit = re.search(
            r'<input\b[^>]*\bdata-llmunit="0"[^>]*>', row)
        self.assertIsNotNone(unit, "缺少 unit 文本框")
        unit_tag = unit.group(0)
        self.assertEqual(_attr_value(unit_tag, "value"), "a.service")
        self.assertNotIn("disabled", unit_tag)
        self.assertNotIn("readonly", unit_tag)
        self.assertIn("<th>卡数</th>", html)
        self.assertIn("每卡组 worker 数固定 1", html)
        self.assertIn("max num", html)
        key_inp = re.search(
            r'<input\b[^>]*\bdata-llmkey="0"[^>]*>', row)
        self.assertIsNotNone(key_inp, "缺少 API Key 输入框")
        self.assertEqual(_attr_value(key_inp.group(0), "value"), "")
        aliases_inp = re.search(
            r'<input\b[^>]*\bdata-llmaliases="0"[^>]*>', row)
        self.assertIsNotNone(aliases_inp, "缺少别名输入框")
        self.assertIn("<th>别名</th>", html)
        cards = re.search(
            r'data-llmcards="0"[^>]*>\s*(\d+)\s*<', row)
        self.assertIsNotNone(cards, "缺少卡数列")
        self.assertEqual(cards.group(1), "1")
        gpu3 = re.search(
            r'<input\b[^>]*\bdata-llmgpu="0\|3"[^>]*>', row)
        self.assertIsNotNone(gpu3, "缺少 GPU3 复选框")
        self.assertTrue(_has_checked(gpu3.group(0)))
        gpu0 = re.search(
            r'<input\b[^>]*\bdata-llmgpu="0\|0"[^>]*>', row)
        self.assertIsNotNone(gpu0)
        self.assertFalse(_has_checked(gpu0.group(0)))
        port = re.search(
            r'<input\b[^>]*\bdata-llmport="0"[^>]*>', row)
        self.assertIsNotNone(port)
        self.assertEqual(_attr_value(port.group(0), "value"), "8001")
        conc = re.search(
            r'<input\b[^>]*\bdata-llmconc="0"[^>]*>', row)
        self.assertIsNotNone(conc)
        self.assertEqual(_attr_value(conc.group(0), "value"), "4")
        enabled = re.search(
            r'<input\b[^>]*\bdata-llmen="0"[^>]*>', row)
        self.assertIsNotNone(enabled)
        self.assertTrue(_has_checked(enabled.group(0)))
        self.assertIn('<option value="vllm" selected', row)
        self.assertNotIn("NotifyAccess=main", row)
        self.assertIn(
            "这两张卡上有未登记的常驻服务，选了可能被它挡住", row)

    def test_llm_empty_table_has_add_and_defaults(self):
        server = self._server(llm={"enabled": True, "models": {}})
        body = self._open_body(server, """
  const before = pane;
  sandbox.llmDrawerAdd();
  calls.result = {
    before: before,
    after: calls.html['srvDrvPane'] || '',
  };""")
        out = self._run(BASE_FUNCS + tuple(self.llm_names), body)
        before = out["result"]["before"]
        self.assertIn("添加", before)
        self.assertIn('colspan="12"', before)
        after = out["result"]["after"]
        row = self._row(after, 0)
        kind = re.search(
            r'<select\b[^>]*\bdata-llmkind="0"[^>]*>(.*?)</select>',
            row, re.S)
        self.assertIsNotNone(kind, "缺少服务类型下拉")
        self.assertIn('<option value="vllm" selected', kind.group(0))
        self.assertNotIn('<option value="other" selected', kind.group(0))
        conc = re.search(
            r'<input\b[^>]*\bdata-llmconc="0"[^>]*>', row)
        self.assertIsNotNone(conc)
        self.assertEqual(_attr_value(conc.group(0), "value"), "1")
        enabled = re.search(
            r'<input\b[^>]*\bdata-llmen="0"[^>]*>', row)
        self.assertIsNotNone(enabled)
        self.assertFalse(_has_checked(enabled.group(0)))

    def test_llm_apikey_read_and_clear(self):
        row = {
            "enabled": True, "unit": "a.service", "kind": "vllm",
            "gpus": [3], "port": 8001, "concurrency": 4,
            "apikey": "sk-existing",
        }
        server = self._server(llm={"enabled": True, "models": {"m1": row}})
        body = self._open_body(server, """
  calls.result = {pane: pane};
""")
        out = self._run(BASE_FUNCS + tuple(self.llm_names), body)
        row_html = self._row(out["result"]["pane"], 0)
        key_inp = re.search(
            r'<input\b[^>]*\bdata-llmkey="0"[^>]*>', row_html)
        self.assertIsNotNone(key_inp)
        self.assertEqual(_attr_value(key_inp.group(0), "value"),
                         "sk-existing")
        body2 = self._open_body(server, """
  sandbox.llmDrawerKey({dataset: {llmkey: '0'}, value: ''});
  calls.result = {body: sandbox.srvDrawerBody()};
""")
        out2 = self._run(BASE_FUNCS + tuple(self.llm_names), body2)
        self.assertNotIn(
            "apikey", out2["result"]["body"]["domains"]["LLM"]["models"]["m1"])

    def test_llm_aliases_parse_and_payload(self):
        server = self._llm_server()
        body = self._open_body(server, """
  sandbox.llmDrawerAliases({dataset: {llmaliases: '0'},
                           value: 'alias-a, alias-b  alias-a'});
  calls.result = {body: sandbox.srvDrawerBody()};
""")
        out = self._run(BASE_FUNCS + tuple(self.llm_names), body)
        self.assertEqual(
            out["result"]["body"]["domains"]["LLM"]["models"]["m1"]["aliases"],
            ["alias-a", "alias-b"])

    def test_llm_save_payload_matches_c7_shape(self):
        server = self._llm_server()
        expected = {
            "enabled": True,
            "models": {"m1": {
                "enabled": True, "unit": "a.service", "kind": "vllm",
                "gpus": [3], "port": 8001, "concurrency": 4,
            }},
        }
        body = self._open_body(server, """
  const body1 = sandbox.srvDrawerBody();
  sandbox.llmDrawerHealth({dataset: {llmhealth: '0'}, value: '/ready'});
  const body2 = sandbox.srvDrawerBody();
  sandbox.llmDrawerKey({dataset: {llmkey: '0'}, value: ' sk-unit-1 '});
  const body3 = sandbox.srvDrawerBody();
  sandbox.srvDrawerOpen(%s);
  await new Promise(r => setTimeout(r, 20));
  await sandbox.srvDrawerSave();
  const patch = calls.fetch.find(c => c.method === 'PATCH');
  calls.result = {
    body1: body1.domains.LLM,
    body2: body2.domains.LLM,
    body3: body3.domains.LLM,
    patch: patch ? JSON.parse(patch.opts.body).domains.LLM : null,
    confirms: calls.confirm,
    toasts: calls.toast,
    errors: calls.text['srvDrvStatus'] || '',
  };""" % json.dumps(server, ensure_ascii=False))
        out = self._run(
            BASE_FUNCS + tuple(self.llm_names), body)
        res = out["result"]
        self.assertEqual(res["body1"], expected)
        self.assertNotIn("health_path", res["body1"]["models"]["m1"])
        self.assertEqual(
            res["body2"]["models"]["m1"]["health_path"], "/ready")
        self.assertEqual(res["body2"]["models"]["m1"]["port"], 8001)
        self.assertEqual(res["body2"]["models"]["m1"].get("apikey"), None)
        self.assertEqual(
            res["body3"]["models"]["m1"]["apikey"], "sk-unit-1")
        self.assertEqual(res["patch"], expected)
        self.assertNotIn("health_path", res["patch"]["models"]["m1"])
        self.assertEqual(res["confirms"], [])
        self.assertNotIn("失败", res["errors"])
        self.assertFalse(any(t and t[0] == "err" for t in res["toasts"]))

    def test_llm_non_vllm_notice_only_for_other(self):
        other_server = self._llm_server(kind="other")
        vllm_server = self._llm_server(kind="vllm")
        body = """
  sandbox.srvDrawerOpen(%s);
  await new Promise(r => setTimeout(r, 20));
  const otherRow = calls.html['srvDrvPane'] || '';
  sandbox.llmDrawerKind({dataset: {llmkind: '0'}, value: 'vllm'});
  const switchedVllm = calls.html['srvDrvPane'] || '';
  sandbox.srvDrawerOpen(%s);
  await new Promise(r => setTimeout(r, 20));
  const vllmRow = calls.html['srvDrvPane'] || '';
  sandbox.llmDrawerKind({dataset: {llmkind: '0'}, value: 'other'});
  const switchedOther = calls.html['srvDrvPane'] || '';
  calls.result = {otherRow, switchedVllm, vllmRow, switchedOther};
""" % (json.dumps(other_server, ensure_ascii=False),
       json.dumps(vllm_server, ensure_ascii=False))
        out = self._run(BASE_FUNCS + tuple(self.llm_names), body)
        res = out["result"]
        self.assertIn("NotifyAccess=main", res["otherRow"])
        self.assertIn("STATUS=IDLE", res["otherRow"])
        self.assertIn("非 vLLM 的 unit", res["otherRow"])
        self.assertNotIn("NotifyAccess=main", res["switchedVllm"])
        self.assertNotIn("STATUS=IDLE", res["switchedVllm"])
        self.assertNotIn("NotifyAccess=main", res["vllmRow"])
        self.assertIn("NotifyAccess=main", res["switchedOther"])
        self.assertIn("STATUS=IDLE", res["switchedOther"])

    def test_llm_units_dropdown_lists_candidates(self):
        server = self._llm_server()
        body = self._open_body(server, """
  const dl = pane.match(/<datalist[^>]*id="llmUnits"[^>]*>([\\s\\S]*?)<\\/datalist>/);
  const opts = dl ? Array.from(dl[1].matchAll(/<option value="([^"]*)"/g)).map(m => m[1]) : [];
  const unit = pane.match(/<input\\b[^>]*\\bdata-llmunit="0"[^>]*>/);
  calls.result = {
    opts: opts,
    unit: unit ? unit[0] : '',
    fetches: calls.fetch.filter(c => c.url.indexOf('/llm/units') >= 0),
    missingHint: pane.indexOf('该节点未找到此 unit') >= 0,
  };""")
        out = self._run(BASE_FUNCS + tuple(self.llm_names), body)
        res = out["result"]
        self.assertEqual(res["opts"], ["a.service", "b.service"])
        self.assertIsNotNone(res["unit"])
        self.assertEqual(_attr_value(res["unit"], "value"), "a.service")
        self.assertTrue(res["fetches"])
        self.assertEqual(
            res["fetches"][0]["url"], "/api/servers/s1/llm/units")
        self.assertEqual(res["fetches"][0]["method"], "GET")
        self.assertFalse(res["missingHint"])

    def test_llm_missing_unit_hint_and_save_prompt(self):
        server = self._llm_server()
        server["domains"]["LLM"]["models"]["m1"]["unit"] = "c.service"
        body = self._open_body(server, """
  await sandbox.srvDrawerSave();
  const patch = calls.fetch.find(c => c.method === 'PATCH');
  calls.result = {
    pane: pane,
    confirms: calls.confirm,
    patch: patch ? JSON.parse(patch.opts.body).domains.LLM : null,
  };""")
        out = self._run(BASE_FUNCS + tuple(self.llm_names), body)
        res = out["result"]
        self.assertIn("该节点未找到此 unit", res["pane"])
        self.assertEqual(len(res["confirms"]), 1)
        self.assertIn("该节点未找到此 unit", res["confirms"][0])
        self.assertIsNotNone(res["patch"])
        self.assertEqual(
            res["patch"]["models"]["m1"]["unit"], "c.service")

    def test_llm_units_dropdown_empty_on_failure_text_still_editable(self):
        cases = {
            "ok_false": (
                'return {ok: true, status: 200, json: async () => '
                '({ok: false, units: [], error: "节点不可达"})};'),
            "http_error": (
                'return {ok: false, status: 500, json: async () => '
                '({detail: "bad"})};'),
            "network": 'throw new Error("network down");',
        }
        server = self._llm_server()
        body = self._open_body(server, """
  const dl = pane.match(/<datalist[^>]*id="llmUnits"[^>]*>([\\s\\S]*?)<\\/datalist>/);
  const unit = pane.match(/<input\\b[^>]*\\bdata-llmunit="0"[^>]*>/);
  calls.result = {
    hasDatalist: !!dl,
    opts: dl ? Array.from(dl[1].matchAll(/<option\\b/g)).length : -1,
    unit: unit ? unit[0] : '',
  };""")
        for name, units_js in cases.items():
            with self.subTest(case=name):
                out = self._run(
                    BASE_FUNCS + tuple(self.llm_names), body,
                    units_js=units_js)
                res = out["result"]
                self.assertTrue(res["hasDatalist"], name)
                self.assertEqual(res["opts"], 0, name)
                self.assertIsNotNone(res["unit"], name)
                self.assertNotIn("disabled", res["unit"], name)
                self.assertNotIn("readonly", res["unit"], name)

    def test_llm_gpu_candidates_exclude_reserved_and_show_hint(self):
        server = self._server(
            llm={"enabled": True, "models": {"m1": {
                "enabled": True, "unit": "a.service", "kind": "vllm",
                "gpus": [0], "port": 8001, "concurrency": 1}}},
            reserved=[2],
        )
        body = self._open_body(server, """
  const before = pane;
  sandbox.llmDrawerGpu({dataset: {llmgpu: '0|2'}, checked: true});
  const afterBlocked = calls.html['srvDrvPane'] || '';
  sandbox.llmDrawerGpu({dataset: {llmgpu: '0|3'}, checked: true});
  const afterPick = calls.html['srvDrvPane'] || '';
  sandbox.llmDrawerGpu({dataset: {llmgpu: '0|3'}, checked: false});
  const afterUnpick = calls.html['srvDrvPane'] || '';
  calls.result = {before, afterBlocked, afterPick, afterUnpick};
""")
        out = self._run(BASE_FUNCS + tuple(self.llm_names), body)
        res = out["result"]
        before_row = self._row(res["before"], 0)
        cards_re = re.compile(r'data-llmcards="0"[^>]*>\s*(\d+)\s*<')
        self.assertEqual(cards_re.search(before_row).group(1), "1")
        self.assertIsNotNone(re.search(
            r'<input\b[^>]*\bdata-llmgpu="0\|0"', before_row))
        self.assertIsNotNone(re.search(
            r'<input\b[^>]*\bdata-llmgpu="0\|1"', before_row))
        self.assertIsNotNone(re.search(
            r'<input\b[^>]*\bdata-llmgpu="0\|3"', before_row))
        self.assertIsNone(re.search(
            r'<input\b[^>]*\bdata-llmgpu="0\|2"', before_row))
        self.assertNotIn("选了可能被它挡住", before_row)
        # 保留卡 GPU2 不能被勾选
        self.assertNotIn("选了可能被它挡住", res["afterBlocked"])
        picked_row = self._row(res["afterPick"], 0)
        self.assertEqual(cards_re.search(picked_row).group(1), "2")
        gpu3 = re.search(
            r'<input\b[^>]*\bdata-llmgpu="0\|3"[^>]*>', picked_row)
        self.assertTrue(_has_checked(gpu3.group(0)))
        self.assertNotIn("disabled", gpu3.group(0))
        self.assertIn(
            "这两张卡上有未登记的常驻服务，选了可能被它挡住", picked_row)
        unpick_row = self._row(res["afterUnpick"], 0)
        self.assertEqual(cards_re.search(unpick_row).group(1), "1")
        self.assertNotIn("选了可能被它挡住", unpick_row)

    def test_dom_chips_and_dashboard_show_llm_when_enabled(self):
        chip_body = """
  calls.result = {
    on: sandbox.srvDomChips({id: 's1', domains: {
      IMG: {enabled: true, state: 'ready'},
      LLM: {enabled: true, state: 'ready'}}}),
    off: sandbox.srvDomChips({id: 's1', domains: {
      IMG: {enabled: true, state: 'ready'}}}),
  };"""
        out = self._run(("srvDomChips",), chip_body)
        self.assertIn("LLM", out["result"]["on"])
        self.assertIn("srvOpenDomain('s1','LLM')", out["result"]["on"])
        self.assertNotIn("LLM", out["result"]["off"])
        self.assertIn("IMG", out["result"]["off"])

        names = ("esc",) + DASH_FUNCS + tuple(self.llm_names)
        dash_body = """
  await sandbox.loadDashboard();
  calls.result = {
    domains: calls.html['dbDomains'] || '',
    servers: calls.html['dbServersBox'] || '',
  };"""
        cases = {
            "status_only": {
                "status": {"domains": {"IMG": "ready", "LLM": "ready"}},
                "servers": [],
                "want": False,
            },
            "servers_enabled": {
                "status": {"domains": {"IMG": "ready"}},
                "servers": [{
                    "id": "srv-a", "label": "节点A", "online": True,
                    "gpus": [], "domains": {"LLM": {"enabled": True}},
                }],
                "want": True,
            },
            "servers_disabled": {
                "status": {"domains": {"IMG": "ready", "LLM": "stopped"}},
                "servers": [{
                    "id": "srv-a", "label": "节点A", "online": True,
                    "gpus": [], "domains": {"LLM": {"enabled": False}},
                }],
                "want": False,
            },
            "servers_missing": {
                "status": {"domains": {"IMG": "ready"}},
                "servers": [{
                    "id": "srv-a", "label": "节点A", "online": True,
                    "gpus": [], "domains": {"IMG": {"enabled": True}},
                }],
                "want": False,
            },
        }
        for name, case in cases.items():
            with self.subTest(case=name):
                out = self._run(
                    names, dash_body, status=case["status"],
                    servers=case["servers"])
                html = out["result"]["domains"]
                self.assertIn("<b>IMG</b>", html)
                if case["want"]:
                    self.assertIn("<b>LLM</b>", html)
                else:
                    self.assertNotIn("LLM", html)

    def test_llm_no_available_gpu_can_save_label_and_disable(self):
        row = {
            "enabled": True, "unit": "a.service", "kind": "vllm",
            "gpus": [0], "port": 8001, "concurrency": 4,
        }
        llm = {"enabled": True, "models": {"m1": row}}
        cases = {
            "offline_no_cache": {
                "id": "s1", "label": "节点1", "online": False,
                "gpus": [], "domains": {"LLM": llm},
            },
            "all_reserved": {
                "id": "s1", "label": "节点1", "online": True,
                "gpus": [{"index": 0}, {"index": 1}],
                "reserved_gpus": [0, 1],
                "domains": {"LLM": llm},
            },
        }
        body = """
  sandbox.document.getElementById('srvDrvLabel').value = '改名后';
  const b1 = sandbox.srvDrawerBody();
  const e1 = sandbox.srvDrawerValidate(b1);
  await sandbox.srvDrawerSave();
  sandbox.srvDrawerDom({dataset: {drvdom: 'LLM'}, checked: false});
  const b2 = sandbox.srvDrawerBody();
  const e2 = sandbox.srvDrawerValidate(b2);
  await sandbox.srvDrawerSave();
  const patches = calls.fetch.filter(c => c.method === 'PATCH')
    .map(c => JSON.parse(c.opts.body));
  calls.result = {
    pane: pane, b1: b1.domains.LLM, e1: e1, b2: b2.domains.LLM, e2: e2,
    patches: patches, confirms: calls.confirm,
  };"""
        for name, server in cases.items():
            with self.subTest(case=name):
                out = self._run(
                    BASE_FUNCS + tuple(self.llm_names),
                    self._open_body(server, body))
                res = out["result"]
                self.assertIn("暂无可用 GPU 信息", res["pane"], name)
                self.assertNotIn("data-llmgpu", res["pane"], name)
                self.assertEqual(res["e1"], "", name)
                self.assertEqual(res["b1"], {"enabled": True}, name)
                self.assertEqual(res["e2"], "", name)
                self.assertEqual(res["b2"], {"enabled": False}, name)
                self.assertEqual(res["confirms"], [], name)
                self.assertEqual(len(res["patches"]), 2, name)
                self.assertEqual(
                    [p.get("label") for p in res["patches"]],
                    ["改名后", "改名后"], name)
                self.assertEqual(
                    res["patches"][0]["domains"]["LLM"],
                    {"enabled": True}, name)
                self.assertEqual(
                    res["patches"][1]["domains"]["LLM"],
                    {"enabled": False}, name)

    def test_llm_disabled_domain_skips_validation_and_omits_models(self):
        cases = {
            "uncheck_existing": (True, """
  sandbox.srvDrawerOpen(%s);
  await new Promise(r => setTimeout(r, 20));
  sandbox.srvDrawerDom({dataset: {drvdom: 'LLM'}, checked: false});
  const body = sandbox.srvDrawerBody();
  const err = sandbox.srvDrawerValidate(body);
  await sandbox.srvDrawerSave();
  const patch = calls.fetch.find(c => c.method === 'PATCH');
  calls.result = {llm: body.domains.LLM, err: err,
                  patch: patch ? JSON.parse(patch.opts.body).domains.LLM : null,
                  confirms: calls.confirm};
"""),
            "already_disabled": (False, """
  sandbox.srvDrawerOpen(%s);
  await new Promise(r => setTimeout(r, 20));
  sandbox.srvDrawerTab('LLM');
  const body = sandbox.srvDrawerBody();
  const err = sandbox.srvDrawerValidate(body);
  await sandbox.srvDrawerSave();
  const patch = calls.fetch.find(c => c.method === 'PATCH');
  calls.result = {llm: body.domains.LLM, err: err,
                  patch: patch ? JSON.parse(patch.opts.body).domains.LLM : null,
                  confirms: calls.confirm};
"""),
        }
        for name, (enabled, body_tpl) in cases.items():
            with self.subTest(case=name):
                server = self._server(llm={
                    "enabled": enabled, "models": {"m1": {}}})
                out = self._run(
                    BASE_FUNCS + tuple(self.llm_names),
                    body_tpl % json.dumps(server, ensure_ascii=False))
                res = out["result"]
                self.assertEqual(res["err"], "", name)
                self.assertEqual(res["llm"], {"enabled": False}, name)
                self.assertEqual(res["patch"], {"enabled": False}, name)
                self.assertEqual(res["confirms"], [], name)

    def test_no_llm_config_keeps_other_domains_unchanged(self):
        server = self._server()
        server["domains"]["IMG"] = {"enabled": True, "managed": True}
        body = self._open_body(server, """
  const body = sandbox.srvDrawerBody();
  calls.result = {
    tab: sandbox.SRV_DRW.tab,
    pane: pane,
    domains: body.domains,
    unitFetches: calls.fetch.filter(
      c => c.url.indexOf('/llm/units') >= 0).length,
  };""")
        out = self._run(BASE_FUNCS + tuple(self.llm_names), body)
        res = out["result"]
        self.assertEqual(res["tab"], "IMG")
        self.assertNotIn("LLM", res["domains"])
        self.assertEqual(res["unitFetches"], 0)
        self.assertNotIn("data-llmrow", res["pane"])


if __name__ == "__main__":
    unittest.main()
