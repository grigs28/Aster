"""OCR/PADDLEOCR 标准模型 GPU 表的 Node vm 行为测试。"""
import json
import os
import re
import shutil
import subprocess
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_HTML = os.path.join(ROOT, "index.html")
NOW_S = 1_700_000_000


def _extract_function(html, name):
    """提取原生 function 声明，跳过字符串、注释和正则中的括号。"""
    marker = "function " + name + "("
    i = html.find(marker)
    if i < 0:
        return None
    start = i - 6 if html[i - 6:i] == "async " else i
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


def _sandbox_script(sources, body):
    return """'use strict';
const vm = require('vm');
const calls = {text: {}, html: {}, fetch: [], result: null};
const elements = {};
const sandbox = {
  console, JSON, Math, Number, String, Array, Object, Boolean, Set, Map,
  Date: {now: () => %(now_ms)s},
  encodeURIComponent,
  SRV_DRW: null,
  SRV_DOMAINS: ['IMG', 'VID', 'TTS', 'ASR', 'OCR', 'PADDLEOCR'],
  SRV_MODELS: {
    IMG: ['qwen'], VID: ['h3v'],
    TTS: ['qwen3-tts', 'cosyvoice3', 'indextts2', 'moss-vg'], ASR: ['paraformer-zh', 'sensevoice-small'],
    OCR: ['mineru'], PADDLEOCR: ['vl', 'v6'],
  },
  SRV_FALLBACK_KEY: {IMG: 'img_fallback', TTS: 'tts_fallback', ASR: 'asr_fallback'},
  SRV_NEED: {qwen: 2}, SRV_FIXED: new Set(), SRV_PER_CARD_MAX: {},
  SRV_COMFY_ONLY: new Set(), SRV_DESIGN: new Set(), SRV_PRON: new Set(),
  SRV_HIST: {}, SRV_TIPS: {}, SRV_SR: {},
  srvDrawerPrefill: () => {},
  srvDrawerAvail: () => {},
  srvDrawerPreload: () => {},
  loadServers: async () => {},
  showToast: () => {},
  fetch: async (url, opts) => {
    calls.fetch.push({url: String(url), opts});
    return {ok: true, status: 200, json: async () => ({})};
  },
  setTimeout: () => {},
  document: {
    activeElement: {focus: () => {}},
    body: {style: {}},
    querySelectorAll: (selector) => {
      return (calls.inputsBySelector && calls.inputsBySelector[selector]) || [];
    },
    getElementById: (id) => {
      if (!elements[id]) {
        elements[id] = {
          id, value: '', checked: false, disabled: false, style: {},
          focus: () => {},
          set textContent(value) { calls.text[id] = String(value); },
          get textContent() { return calls.text[id] || ''; },
          set innerHTML(value) { calls.html[id] = String(value); },
          get innerHTML() { return calls.html[id] || ''; },
        };
      }
      return elements[id];
    },
  },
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
        "now_ms": NOW_S * 1000,
        "sources": "\n".join(
            "vm.runInContext(%s, sandbox, {filename: 'index-functions.js'});"
            % json.dumps(source)
            for source in sources
        ),
        "body": body,
    }


class ClusterConfigOcrUITests(unittest.TestCase):
    OPEN_FUNCS = (
        "esc", "srvGpuUnion", "srvGpuInventory", "srvModelMax", "srvDrawerOpen", "srvDrawerTabs",
        "srvDrawerTab", "srvDrawerRenderPane",
    )
    BODY_FUNCS = OPEN_FUNCS + (
        "srvDrawerMarkManaged", "srvDrawerGpuNum", "srvDrawerCards",
        "srvDrawerConc", "srvDrawerBody", "srvDrawerValidate",
        "srvDrawerEnabled", "srvDrawerManaged", "srvDrawerTimeout", "srvDrawerRetention", "srvDrawerApiStore",
    )
    SAVE_FUNCS = BODY_FUNCS + ("srvDrawerSyncInputs", "srvDrawerSave")

    @classmethod
    def setUpClass(cls):
        with open(INDEX_HTML, encoding="utf-8") as handle:
            cls.html = handle.read()
        cls.node = shutil.which("node")

    def _run_functions(self, names, body):
        if not self.node:
            self.skipTest("未找到 node，跳过前端行为测试")
        sources = []
        for name in names:
            source = _extract_function(self.html, name)
            self.assertIsNotNone(source, "index.html 缺少函数 %s" % name)
            sources.append(source)
        proc = subprocess.run(
            [self.node, "-"],
            input=_sandbox_script(sources, body),
            text=True,
            capture_output=True,
            timeout=60,
        )
        self.assertEqual(
            proc.returncode,
            0,
            "Node 执行失败:\nSTDOUT:\n%s\nSTDERR:\n%s"
            % (proc.stdout, proc.stderr),
        )
        return json.loads(proc.stdout)

    def _server(self, ocr=None, paddle=None, gpu_count=4):
        if ocr is None:
            ocr = {"enabled": True}
        if paddle is None:
            paddle = {"enabled": True}
        return {
            "id": "srv-ocr",
            "label": "OCR 节点",
            "online": True,
            "gpus": [{"index": g} for g in range(gpu_count)],
            "domains": {"OCR": ocr, "PADDLEOCR": paddle},
        }

    def _row(self, html, domain, model):
        match = re.search(
            r'<tr\b[^>]*\bdata-drvrow="%s\|%s"[^>]*>(.*?)</tr>'
            % (re.escape(domain), re.escape(model)), html, re.S)
        self.assertIsNotNone(match, "缺少标准模型行 %s|%s" % (domain, model))
        return match.group(0)

    def _gpu_input(self, row, domain, model, gpu):
        match = re.search(
            r'<input\b[^>]*\bdata-drvgpu="%s\|%s\|%s"[^>]*>'
            % (re.escape(domain), re.escape(model), gpu), row)
        self.assertIsNotNone(
            match, "缺少 GPU 输入 %s|%s|GPU%s" % (domain, model, gpu))
        return match.group(0)

    def _model_enable_input(self, row, domain, model):
        match = re.search(
            r'<input\b[^>]*\bdata-drven="%s\|%s"[^>]*>'
            % (re.escape(domain), re.escape(model)), row)
        self.assertIsNotNone(match, "缺少模型行启用框 %s|%s" % (domain, model))
        return match.group(0)

    def test_standard_model_tables_cover_eight_gpus_without_special_select(self):
        self.assertRegex(self.html, r'OCR:\s*\["mineru"\]')
        self.assertRegex(self.html, r'PADDLEOCR:\s*\["vl",\s*"v6"\]')
        self.assertNotIn("srvDrawerDomainGpu", self.html)
        self.assertNotIn("data-drvdomgpu", self.html)
        server = self._server(
            ocr={"enabled": True, "managed": True, "models": {
                "mineru": {"gpus": [1], "workers": 1, "concurrency": 1}}},
            paddle={"enabled": True, "managed": True, "models": {
                "vl": {"gpus": [3], "workers": 1, "concurrency": 1}}},
            gpu_count=8,
        )
        server["reserved_gpus"] = [2, 6]
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  const ocrHtml = calls.html.srvDrvPane;
  const before = sandbox.srvDrawerBody();
  const beforeError = sandbox.srvDrawerValidate(before);
  sandbox.srvDrawerTab('PADDLEOCR');
  calls.result = {ocrHtml, paddleHtml: calls.html.srvDrvPane,
                  inventory: sandbox.SRV_DRW.gpuInventory,
                  allocatable: sandbox.SRV_DRW.gpus,
                  before: before.domains, beforeError};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        self.assertEqual(result["inventory"], list(range(8)))
        self.assertEqual(result["allocatable"], [0, 1, 3, 4, 5, 7])
        self.assertIn('<table class="srv-sched">', result["ocrHtml"])
        self.assertIn('<table class="srv-sched">', result["paddleHtml"])
        self.assertNotIn("<select", result["ocrHtml"] + result["paddleHtml"])
        ocr = self._row(result["ocrHtml"], "OCR", "mineru")
        vl = self._row(result["paddleHtml"], "PADDLEOCR", "vl")
        v6 = self._row(result["paddleHtml"], "PADDLEOCR", "v6")
        for gpu in range(8):
            ocr_input = self._gpu_input(ocr, "OCR", "mineru", gpu)
            self._gpu_input(vl, "PADDLEOCR", "vl", gpu)
            self._gpu_input(v6, "PADDLEOCR", "v6", gpu)
            self.assertIn('max="16"', ocr_input)
            self.assertIn('value="%d"' % (1 if gpu == 1 else 0), ocr_input)
            if gpu in (2, 6):
                self.assertIn("disabled", ocr_input)
                self.assertIn("reserved", ocr_input)
            else:
                self.assertNotIn("disabled", ocr_input)
        self.assertIn("保留", result["ocrHtml"])
        self.assertIn('value="1"', self._gpu_input(vl, "PADDLEOCR", "vl", 3))
        for gpu in (0, 1, 2, 4, 5, 6, 7):
            self.assertIn('value="0"', self._gpu_input(vl, "PADDLEOCR", "vl", gpu))
        for gpu in range(8):
            self.assertIn('value="0"', self._gpu_input(v6, "PADDLEOCR", "v6", gpu))
        cards = re.search(r'<input\b[^>]*\bdata-drvcards="OCR\|mineru"[^>]*>', ocr)
        self.assertIsNotNone(cards)
        self.assertIn('value="1"', cards.group(0))
        self.assertNotIn("disabled", cards.group(0))
        self.assertNotIn("models", result["before"]["OCR"])
        self.assertNotIn("models", result["before"]["PADDLEOCR"])
        self.assertNotIn("gpus", result["before"]["OCR"])
        self.assertEqual(result["beforeError"], "")

    def test_reserved_gpus_visible_disabled_and_never_saved(self):
        server = self._server(gpu_count=4)
        server["reserved_gpus"] = [2]
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  const before = sandbox.srvDrawerBody();
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'OCR|mineru|2'}, value: '9'});
  const after = sandbox.srvDrawerBody();
  calls.result = {html: calls.html.srvDrvPane, before: before.domains.OCR,
                  after: after.domains.OCR, afterError: sandbox.srvDrawerValidate(after),
                  dirty: !!sandbox.SRV_DRW.dirty.OCR,
                  managedDirty: !!sandbox.SRV_DRW.managedDirty.OCR,
                  paddle: before.domains.PADDLEOCR};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        row = self._row(result["html"], "OCR", "mineru")
        for gpu in (0, 1, 2, 3):
            inp = self._gpu_input(row, "OCR", "mineru", gpu)
            self.assertIn('value="0"', inp)
            if gpu == 2:
                self.assertIn("disabled", inp)
                self.assertIn("reserved", inp)
            else:
                self.assertNotIn("disabled", inp)
        self.assertIn("保留", result["html"])
        self.assertNotIn("models", result["before"])
        self.assertNotIn("models", result["after"])
        self.assertNotIn("managed", result["after"])
        self.assertNotIn("gpus", result["after"])
        self.assertNotIn("models", result["paddle"])
        self.assertEqual(result["afterError"], "")
        self.assertFalse(result["dirty"])
        self.assertFalse(result["managedDirty"])

    def test_reserved_columns_use_same_rule_for_img_standard_rows(self):
        server = self._server(gpu_count=3)
        server["reserved_gpus"] = [2]
        server["domains"]["IMG"] = {"enabled": True, "managed": True, "models": {
            "qwen": {"gpus": [0], "workers": 2, "cards": 1, "concurrency": 2}}}
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  calls.result = {tab: sandbox.SRV_DRW.tab, html: calls.html.srvDrvPane};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.OPEN_FUNCS, body)
        self.assertEqual(out["result"]["tab"], "IMG")
        row = self._row(out["result"]["html"], "IMG", "qwen")
        self.assertNotIn("disabled", self._gpu_input(row, "IMG", "qwen", 0))
        self.assertNotIn("disabled", self._gpu_input(row, "IMG", "qwen", 1))
        reserved = self._gpu_input(row, "IMG", "qwen", 2)
        self.assertIn("disabled", reserved)
        self.assertIn("reserved", reserved)

    def test_gpu_inventory_keeps_reserved_and_cache_rules(self):
        body = """
  const online = {online: true, gpus: [{index: 2}, {index: 0}, {index: 1}],
                  reserved_gpus: [2]};
  const offline = {online: false, gpus_cached: [3, 2, 1],
                   gpus_cached_at: %(now)s, reserved_gpus: [2]};
  const expired = {online: false, gpus_cached: [0, 1],
                   gpus_cached_at: %(now)s - 86400.001};
  calls.result = {
    online: [sandbox.srvGpuInventory(online), sandbox.srvGpuUnion(online)],
    offline: [sandbox.srvGpuInventory(offline), sandbox.srvGpuUnion(offline)],
    expired: [sandbox.srvGpuInventory(expired), sandbox.srvGpuUnion(expired)],
  };
""" % {"now": NOW_S}
        out = self._run_functions(("srvGpuInventory", "srvGpuUnion"), body)
        self.assertEqual(out["result"], {
            "online": [[0, 1, 2], [0, 1]],
            "offline": [[1, 2, 3], [1, 3]],
            "expired": [[], []],
        })

    def test_model_row_enabled_is_independent_from_domain_and_gpu(self):
        server = self._server(
            ocr={"enabled": False, "managed": True, "models": {
                "mineru": {"gpus": [0, 1], "workers": 2,
                           "workers_map": {"0": 2, "1": 2}, "cards": 1,
                           "concurrency": 4, "enabled": True}}},
            paddle={"enabled": True, "managed": True, "models": {
                "vl": {"gpus": [0], "workers": 1, "cards": 1,
                       "concurrency": 1, "enabled": False},
                "v6": {"gpus": [1], "workers": 1, "cards": 1,
                       "concurrency": 1}}},
        )
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.SRV_DRW.tab = 'OCR';
  sandbox.srvDrawerRenderPane();
  const ocrBefore = calls.html.srvDrvPane;
  const domainBefore = sandbox.SRV_DRW.doms.OCR;
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'OCR|mineru|1'}, value: '0'});
  const afterZero = sandbox.SRV_DRW.models.OCR.mineru.enabled;
  const zeroBody = sandbox.srvDrawerBody();
  sandbox.srvDrawerEnabled({dataset: {drven: 'OCR|mineru'}, checked: false});
  const disabledBody = sandbox.srvDrawerBody();
  const domainAfter = sandbox.SRV_DRW.doms.OCR;
  sandbox.srvDrawerTab('PADDLEOCR');
  const paddleHtml = calls.html.srvDrvPane;
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'PADDLEOCR|vl|1'}, value: '2'});
  const vlAfterGpu = sandbox.SRV_DRW.models.PADDLEOCR.vl.enabled;
  const vlBody = sandbox.srvDrawerBody();
  sandbox.srvDrawerEnabled({dataset: {drven: 'PADDLEOCR|vl'}, checked: true});
  const vlEnabledBody = sandbox.srvDrawerBody();
  calls.result = {ocrBefore, paddleHtml, domainBefore, domainAfter, afterZero,
                  zero: zeroBody.domains.OCR, disabled: disabledBody.domains.OCR,
                  vlAfterGpu, vl: vlBody.domains.PADDLEOCR,
                  vlEnabled: vlEnabledBody.domains.PADDLEOCR,
                  paddleDomain: sandbox.SRV_DRW.doms.PADDLEOCR};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        ocr = self._row(result["ocrBefore"], "OCR", "mineru")
        self.assertIn("checked", self._model_enable_input(ocr, "OCR", "mineru"))
        vl = self._row(result["paddleHtml"], "PADDLEOCR", "vl")
        v6 = self._row(result["paddleHtml"], "PADDLEOCR", "v6")
        self.assertNotIn("checked", self._model_enable_input(vl, "PADDLEOCR", "vl"))
        self.assertNotIn("checked", self._model_enable_input(v6, "PADDLEOCR", "v6"))
        self.assertFalse(result["domainBefore"])
        self.assertFalse(result["domainAfter"])
        self.assertTrue(result["afterZero"])
        self.assertEqual(result["zero"]["models"]["mineru"]["gpus"], [0])
        self.assertTrue(result["zero"]["models"]["mineru"]["enabled"])
        self.assertFalse(result["zero"]["enabled"])
        self.assertFalse(result["disabled"]["models"]["mineru"]["enabled"])
        self.assertEqual(result["disabled"]["models"]["mineru"]["gpus"], [0])
        self.assertEqual(result["disabled"]["models"]["mineru"]["workers_map"], {"0": 2})
        self.assertFalse(result["disabled"]["enabled"])
        self.assertFalse(result["vlAfterGpu"])
        self.assertFalse(result["vl"]["models"]["vl"]["enabled"])
        self.assertEqual(result["vl"]["models"]["vl"]["gpus"], [0, 1])
        self.assertTrue(result["vlEnabled"]["models"]["vl"]["enabled"])
        self.assertEqual(result["vlEnabled"]["models"]["vl"]["gpus"], [0, 1])
        self.assertTrue(result["paddleDomain"])

    def test_invalid_sibling_mixed_or_reserved_gpu_blocks_whole_domain_save(self):
        sibling = self._server(paddle={"enabled": True, "managed": True, "models": {
            "vl": {"gpus": [0], "workers": 1, "enabled": False},
            "v6": {"gpus": [7], "workers": 1, "enabled": False},
        }})
        mixed = self._server(paddle={"enabled": True, "managed": True, "models": {
            "vl": {"gpus": [0], "workers": 1, "enabled": False},
            "v6": {"gpus": [0, 7], "workers": 1, "enabled": False},
        }})
        reserved = self._server(paddle={"enabled": True, "managed": True, "models": {
            "vl": {"gpus": [0], "workers": 1, "enabled": False},
            "v6": {"gpus": [1], "workers": 1, "enabled": False},
        }})
        reserved["reserved_gpus"] = [1]
        body = """
  sandbox.srvDrawerOpen(%(sibling)s);
  sandbox.srvDrawerTab('PADDLEOCR');
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'PADDLEOCR|vl|1'}, value: '1'});
  const siblingBody = sandbox.srvDrawerBody();
  const siblingError = sandbox.srvDrawerValidate(siblingBody);
  sandbox.srvDrawerManaged({dataset: {drvmanaged: 'PADDLEOCR'}, checked: true});
  const managedError = sandbox.srvDrawerValidate(sandbox.srvDrawerBody());
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'PADDLEOCR|v6|2'}, value: '1'});
  const handledBody = sandbox.srvDrawerBody();
  const handledError = sandbox.srvDrawerValidate(handledBody);
  sandbox.srvDrawerOpen(%(mixed)s);
  sandbox.srvDrawerTab('PADDLEOCR');
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'PADDLEOCR|vl|1'}, value: '1'});
  const mixedBody = sandbox.srvDrawerBody();
  const mixedError = sandbox.srvDrawerValidate(mixedBody);
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'PADDLEOCR|v6|2'}, value: '0'});
  const mixedHandledError = sandbox.srvDrawerValidate(sandbox.srvDrawerBody());
  sandbox.srvDrawerOpen(%(reserved)s);
  sandbox.srvDrawerTab('PADDLEOCR');
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'PADDLEOCR|vl|0'}, value: '2'});
  const reservedBody = sandbox.srvDrawerBody();
  const reservedError = sandbox.srvDrawerValidate(reservedBody);
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'PADDLEOCR|v6|2'}, value: '0'});
  const reservedHandledBody = sandbox.srvDrawerBody();
  const reservedHandledError = sandbox.srvDrawerValidate(reservedHandledBody);
  calls.result = {siblingError, managedError, handledError,
                  handled: handledBody.domains.PADDLEOCR,
                  mixedError, mixedHandledError,
                  reservedError, reservedHandledError,
                  reservedHandled: reservedHandledBody.domains.PADDLEOCR};
""" % {"sibling": json.dumps(sibling, ensure_ascii=False),
       "mixed": json.dumps(mixed, ensure_ascii=False),
       "reserved": json.dumps(reserved, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        for key in ("siblingError", "managedError", "mixedError", "reservedError"):
            self.assertIn("存在未处理失效/保留GPU", result[key], key)
            self.assertIn("逐行重新选择或清零", result[key], key)
        self.assertIn("v6", result["siblingError"])
        self.assertEqual(result["handledError"], "")
        self.assertEqual(result["handled"]["models"]["v6"]["gpus"], [2])
        self.assertEqual(result["mixedHandledError"], "")
        self.assertEqual(result["reservedHandledError"], "")
        self.assertIn("vl", result["reservedHandled"]["models"])
        self.assertNotIn("v6", result["reservedHandled"]["models"])

    def test_enabled_row_without_allocatable_worker_fails_before_empty_table(self):
        configured = self._server(ocr={"enabled": True, "managed": True, "models": {
            "mineru": {"gpus": [0], "workers": 1, "enabled": True}}})
        body = """
  sandbox.srvDrawerOpen(%(fresh)s);
  sandbox.srvDrawerEnabled({dataset: {drven: 'OCR|mineru'}, checked: true});
  const singleError = sandbox.srvDrawerValidate(sandbox.srvDrawerBody());
  sandbox.srvDrawerEnabled({dataset: {drven: 'OCR|mineru'}, checked: false});
  const closedError = sandbox.srvDrawerValidate(sandbox.srvDrawerBody());
  sandbox.srvDrawerTab('PADDLEOCR');
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'PADDLEOCR|vl|0'}, value: '1'});
  const otherBody = sandbox.srvDrawerBody();
  const otherError = sandbox.srvDrawerValidate(otherBody);
  await sandbox.srvDrawerSave();
  const otherSaved = calls.fetch.length
    ? JSON.parse(calls.fetch[calls.fetch.length - 1].opts.body).domains.PADDLEOCR : null;
  sandbox.srvDrawerOpen(%(fresh)s);
  sandbox.srvDrawerTab('PADDLEOCR');
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'PADDLEOCR|v6|1'}, value: '1'});
  sandbox.srvDrawerEnabled({dataset: {drven: 'PADDLEOCR|vl'}, checked: true});
  const multiError = sandbox.srvDrawerValidate(sandbox.srvDrawerBody());
  sandbox.srvDrawerOpen(%(fresh)s);
  sandbox.srvDrawerTab('PADDLEOCR');
  sandbox.srvDrawerEnabled({dataset: {drven: 'PADDLEOCR|v6'}, checked: true});
  const v6Error = sandbox.srvDrawerValidate(sandbox.srvDrawerBody());
  sandbox.srvDrawerOpen(%(configured)s);
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'OCR|mineru|0'}, value: '0'});
  const zeroEnabled = sandbox.SRV_DRW.models.OCR.mineru.enabled;
  const zeroError = sandbox.srvDrawerValidate(sandbox.srvDrawerBody());
  calls.result = {singleError, closedError, otherError, otherSaved,
                  multiError, v6Error, zeroEnabled, zeroError};
""" % {"fresh": json.dumps(self._server(), ensure_ascii=False),
       "configured": json.dumps(configured, ensure_ascii=False)}
        out = self._run_functions(self.SAVE_FUNCS, body)
        result = out["result"]
        self.assertIn("OCR.mineru：启用前请至少配置一个可用GPU worker", result["singleError"])
        self.assertEqual(result["closedError"], "")
        self.assertEqual(result["otherError"], "")
        self.assertIsNotNone(result["otherSaved"])
        self.assertEqual(result["otherSaved"]["models"]["vl"]["gpus"], [0])
        self.assertIn("PADDLEOCR.vl：启用前请至少配置一个可用GPU worker", result["multiError"])
        self.assertIn("PADDLEOCR.v6：启用前请至少配置一个可用GPU worker", result["v6Error"])
        self.assertTrue(result["zeroEnabled"])
        self.assertIn("OCR.mineru：启用前请至少配置一个可用GPU worker", result["zeroError"])

    def test_sync_inputs_skips_reserved_disabled_and_fixed_without_pollution(self):
        server = self._server(ocr={"enabled": True, "managed": True}, gpu_count=4)
        server["reserved_gpus"] = [2]
        body = """
  sandbox.SRV_FIXED.add('mineru');
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.SRV_DRW.dirty.OCR = true;
  sandbox.SRV_DRW.managedDirty.OCR = true;
  calls.inputsBySelector = {'input[data-drvgpu]': [
    {dataset: {drvgpu: 'OCR|mineru|2'}, value: '9', disabled: false},
    {dataset: {drvgpu: 'OCR|mineru|0'}, value: '9', disabled: true},
    {dataset: {drvgpu: 'OCR|mineru|1'}, value: '9', disabled: false},
  ]};
  sandbox.srvDrawerSyncInputs();
  const cfg = sandbox.SRV_DRW.models.OCR.mineru;
  const state = {per: Object.assign({}, cfg.per), gpus: cfg.gpus.slice(),
                 synthetic: cfg.synthetic};
  sandbox.srvDrawerRenderPane();
  const saved = sandbox.srvDrawerBody();
  calls.result = {state, html: calls.html.srvDrvPane, ocr: saved.domains.OCR};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.SAVE_FUNCS, body)
        result = out["result"]
        self.assertEqual(result["state"], {"per": {}, "gpus": [], "synthetic": True})
        self.assertNotIn("models", result["ocr"])
        row = self._row(result["html"], "OCR", "mineru")
        for gpu in (0, 1, 2, 3):
            self.assertIn('value="0"', self._gpu_input(row, "OCR", "mineru", gpu))

    def test_sync_cards_skips_disabled_and_fixed_without_pollution(self):
        server = self._server(ocr={"enabled": True, "managed": True, "models": {
            "mineru": {"gpus": [0], "workers": 1, "cards": 2, "enabled": False}}})
        server["domains"]["TTS"] = {"enabled": True, "managed": True}
        body = """
  sandbox.SRV_FIXED.add('mineru');
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.SRV_DRW.dirty.TTS = true;
  sandbox.SRV_DRW.managedDirty.TTS = true;
  sandbox.SRV_DRW.dirty.OCR = true;
  sandbox.SRV_DRW.managedDirty.OCR = true;
  calls.inputsBySelector = {
    'input[data-drvgpu]': [],
    'input[data-drvcards]': [
      {dataset: {drvcards: 'TTS|qwen3-tts'}, value: '9', disabled: true},
      {dataset: {drvcards: 'OCR|mineru'}, value: '9', disabled: false},
    ],
  };
  sandbox.srvDrawerSyncInputs();
  const tts = sandbox.SRV_DRW.models.TTS['qwen3-tts'];
  const ocr = sandbox.SRV_DRW.models.OCR.mineru;
  const state = {ttsCards: tts.cards, ttsSynthetic: tts.synthetic,
                 ocrCards: ocr.cards, ocrSynthetic: ocr.synthetic};
  const saved = sandbox.srvDrawerBody();
  sandbox.SRV_DRW.tab = 'OCR';
  sandbox.srvDrawerRenderPane();
  calls.result = {state, tts: saved.domains.TTS, ocr: saved.domains.OCR,
                  html: calls.html.srvDrvPane};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.SAVE_FUNCS, body)
        result = out["result"]
        self.assertEqual(result["state"], {
            "ttsCards": 1, "ttsSynthetic": True,
            "ocrCards": 2, "ocrSynthetic": True,
        })
        self.assertNotIn("models", result["tts"])
        self.assertNotIn("models", result["ocr"])
        row = self._row(result["html"], "OCR", "mineru")
        cards = re.search(r'<input\b[^>]*\bdata-drvcards="OCR\|mineru"[^>]*>', row)
        self.assertIsNotNone(cards)
        self.assertIn('value="2"', cards.group(0))
        self.assertIn("disabled", cards.group(0))

    def test_gpu_edits_never_auto_enable_new_or_existing_domains(self):
        fresh = self._server(ocr={}, paddle={})
        existing = self._server(ocr={"enabled": True}, paddle={"enabled": False})
        body = """
  sandbox.srvDrawerOpen(%(fresh)s);
  const freshBefore = Object.assign({}, sandbox.SRV_DRW.doms);
  sandbox.srvDrawerTab('OCR');
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'OCR|mineru|0'}, value: '2'});
  const freshBody = sandbox.srvDrawerBody();
  const freshAfter = Object.assign({}, sandbox.SRV_DRW.doms);
  sandbox.srvDrawerOpen(%(existing)s);
  const existingBefore = Object.assign({}, sandbox.SRV_DRW.doms);
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'OCR|mineru|1'}, value: '1'});
  const existingBody = sandbox.srvDrawerBody();
  const existingAfter = Object.assign({}, sandbox.SRV_DRW.doms);
  calls.result = {freshBefore, freshAfter, fresh: freshBody.domains,
                  existingBefore, existingAfter, existing: existingBody.domains};
""" % {"fresh": json.dumps(fresh, ensure_ascii=False),
       "existing": json.dumps(existing, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        for key in ("freshBefore", "freshAfter"):
            self.assertFalse(result[key]["OCR"])
            self.assertFalse(result[key]["PADDLEOCR"])
        self.assertFalse(result["fresh"]["OCR"]["enabled"])
        self.assertFalse(result["fresh"]["PADDLEOCR"]["enabled"])
        self.assertEqual(result["fresh"]["OCR"]["models"]["mineru"], {
            "gpus": [0], "workers": 2, "workers_map": {"0": 2},
            "cards": 1, "concurrency": 2, "enabled": False,
        })
        self.assertEqual(result["existingBefore"]["OCR"], True)
        self.assertEqual(result["existingBefore"]["PADDLEOCR"], False)
        self.assertEqual(result["existingAfter"], result["existingBefore"])
        self.assertTrue(result["existing"]["OCR"]["enabled"])
        self.assertFalse(result["existing"]["PADDLEOCR"]["enabled"])
        self.assertIn("models", result["existing"]["OCR"])

    def test_legacy_domain_gpus_only_prefill_standard_rows(self):
        server = self._server(ocr={"enabled": True, "gpus": [1]},
                              paddle={"enabled": True, "gpus": [0]})
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  const ocrHtml = calls.html.srvDrvPane;
  const before = sandbox.srvDrawerBody();
  sandbox.srvDrawerTab('PADDLEOCR');
  calls.result = {ocrHtml, paddleHtml: calls.html.srvDrvPane,
                  ocr: before.domains.OCR, paddle: before.domains.PADDLEOCR};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        ocr = self._row(result["ocrHtml"], "OCR", "mineru")
        vl = self._row(result["paddleHtml"], "PADDLEOCR", "vl")
        v6 = self._row(result["paddleHtml"], "PADDLEOCR", "v6")
        self.assertIn('value="1"', self._gpu_input(ocr, "OCR", "mineru", 1))
        self.assertIn('value="0"', self._gpu_input(ocr, "OCR", "mineru", 0))
        for row, model in ((vl, "vl"), (v6, "v6")):
            self.assertIn('value="1"', self._gpu_input(row, "PADDLEOCR", model, 0))
            self.assertIn('value="0"', self._gpu_input(row, "PADDLEOCR", model, 1))
        self.assertNotIn("models", result["ocr"])
        self.assertNotIn("models", result["paddle"])
        self.assertNotIn("gpus", result["ocr"])
        self.assertNotIn("gpus", result["paddle"])

    def test_stale_saved_gpu_is_marked_without_silent_replacement(self):
        server = self._server(ocr={"enabled": True, "managed": True, "models": {
            "mineru": {"gpus": [7], "workers": 1, "concurrency": 1}}}, gpu_count=2)
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  const before = sandbox.srvDrawerBody();
  const beforeError = sandbox.srvDrawerValidate(before);
  const beforeHtml = calls.html.srvDrvPane;
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'OCR|mineru|0'}, value: '1'});
  const after = sandbox.srvDrawerBody();
  calls.result = {beforeHtml, afterHtml: calls.html.srvDrvPane,
                  before: before.domains.OCR, beforeError,
                  after: after.domains.OCR};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        self.assertIn("GPU7", result["beforeHtml"])
        self.assertIn("已失效", result["beforeHtml"])
        self.assertIn("请重新选择", result["beforeHtml"])
        row = self._row(result["beforeHtml"], "OCR", "mineru")
        self.assertIn('value="0"', self._gpu_input(row, "OCR", "mineru", 0))
        self.assertIn('value="0"', self._gpu_input(row, "OCR", "mineru", 1))
        self.assertNotIn("models", result["before"])
        self.assertEqual(result["beforeError"], "")
        self.assertEqual(result["after"]["models"]["mineru"], {
            "gpus": [0], "workers": 1, "workers_map": {"0": 1},
            "cards": 1, "concurrency": 1, "enabled": False,
        })
        self.assertNotIn("已失效", result["afterHtml"])

    def test_stale_or_zeroed_models_never_silently_clear(self):
        stale = self._server(ocr={"enabled": True, "managed": True, "models": {
            "mineru": {"gpus": [7], "workers": 1, "concurrency": 1}}}, gpu_count=2)
        valid = self._server(ocr={"enabled": True, "managed": True, "models": {
            "mineru": {"gpus": [0], "workers": 1, "concurrency": 1}}}, gpu_count=2)
        body = """
  sandbox.srvDrawerOpen(%(stale)s);
  sandbox.srvDrawerTimeout({dataset: {drvtimeout: 'OCR'}, value: '30'});
  const staleBody = sandbox.srvDrawerBody();
  const staleError = sandbox.srvDrawerValidate(staleBody);
  sandbox.srvDrawerOpen(%(valid)s);
  sandbox.srvDrawerTimeout({dataset: {drvtimeout: 'OCR'}, value: '60'});
  const validNonGpu = sandbox.srvDrawerBody();
  const validNonGpuError = sandbox.srvDrawerValidate(validNonGpu);
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'OCR|mineru|0'}, value: '0'});
  const zeroBody = sandbox.srvDrawerBody();
  const zeroError = sandbox.srvDrawerValidate(zeroBody);
  calls.result = {stale: staleBody.domains.OCR, staleError,
                  validNonGpu: validNonGpu.domains.OCR, validNonGpuError,
                  zero: zeroBody.domains.OCR, zeroError};
""" % {"stale": json.dumps(stale, ensure_ascii=False),
       "valid": json.dumps(valid, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        self.assertNotIn("models", result["stale"])
        self.assertEqual(result["staleError"], "")
        self.assertNotIn("models", result["validNonGpu"])
        self.assertEqual(result["validNonGpuError"], "")
        self.assertNotIn("models", result["zero"])
        self.assertIn("OCR", result["zeroError"])
        self.assertIn("模型", result["zeroError"])

    def test_standard_gpu_inputs_keep_domains_and_models_independent(self):
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'OCR|mineru|1'}, value: '2'});
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'OCR|mineru|2'}, value: '1'});
  sandbox.srvDrawerCards({dataset: {drvcards: 'OCR|mineru'}, value: '2'});
  const afterOcr = sandbox.srvDrawerBody();
  sandbox.srvDrawerTab('PADDLEOCR');
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'PADDLEOCR|vl|0'}, value: '2'});
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'PADDLEOCR|vl|1'}, value: '1'});
  sandbox.srvDrawerCards({dataset: {drvcards: 'PADDLEOCR|vl'}, value: '2'});
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'PADDLEOCR|v6|3'}, value: '4'});
  sandbox.srvDrawerCards({dataset: {drvcards: 'PADDLEOCR|v6'}, value: '1'});
  const afterBoth = sandbox.srvDrawerBody();
  calls.result = {afterOcr: afterOcr.domains, afterBoth: afterBoth.domains};
""" % {"server": json.dumps(self._server(), ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        self.assertEqual(result["afterOcr"]["OCR"]["models"]["mineru"]["gpus"], [1, 2])
        self.assertNotIn("models", result["afterOcr"]["PADDLEOCR"])
        self.assertEqual(result["afterBoth"]["OCR"]["models"]["mineru"], {
            "gpus": [1, 2], "workers": 2, "workers_map": {"1": 2, "2": 1},
            "cards": 2, "concurrency": 1, "enabled": False,
        })
        self.assertEqual(result["afterBoth"]["PADDLEOCR"]["models"], {
            "vl": {"gpus": [0, 1], "workers": 2,
                   "workers_map": {"0": 2, "1": 1},
                   "cards": 2, "concurrency": 1, "enabled": False},
            "v6": {"gpus": [3], "workers": 4, "workers_map": {"3": 4},
                   "cards": 1, "concurrency": 4, "enabled": False},
        })
        self.assertTrue(result["afterBoth"]["OCR"]["managed"])
        self.assertTrue(result["afterBoth"]["PADDLEOCR"]["managed"])

    def test_multi_card_workers_cards_and_concurrency_match_standard_rules(self):
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'OCR|mineru|0'}, value: '3'});
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'OCR|mineru|1'}, value: '2'});
  sandbox.srvDrawerCards({dataset: {drvcards: 'OCR|mineru'}, value: '2'});
  const multi = sandbox.srvDrawerBody();
  const multiError = sandbox.srvDrawerValidate(multi);
  sandbox.srvDrawerCards({dataset: {drvcards: 'OCR|mineru'}, value: '1'});
  const oneCard = sandbox.srvDrawerBody();
  const oneCardError = sandbox.srvDrawerValidate(oneCard);
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'OCR|mineru|1'}, value: '0'});
  const single = sandbox.srvDrawerBody();
  const singleError = sandbox.srvDrawerValidate(single);
  calls.result = {multi: multi.domains.OCR, multiError,
                  oneCard: oneCard.domains.OCR, oneCardError,
                  single: single.domains.OCR, singleError};
""" % {"server": json.dumps(self._server(), ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        self.assertEqual(result["multi"]["models"]["mineru"], {
            "gpus": [0, 1], "workers": 3,
            "workers_map": {"0": 3, "1": 2},
            "cards": 2, "concurrency": 2, "enabled": False,
        })
        self.assertEqual(result["multiError"], "")
        self.assertEqual(result["oneCard"]["models"]["mineru"]["cards"], 1)
        self.assertEqual(result["oneCard"]["models"]["mineru"]["concurrency"], 5)
        self.assertEqual(result["oneCardError"], "")
        self.assertEqual(result["single"]["models"]["mineru"], {
            "gpus": [0], "workers": 3, "workers_map": {"0": 3},
            "cards": 1, "concurrency": 3, "enabled": False,
        })
        self.assertEqual(result["singleError"], "")

    def test_cards_edit_on_existing_managed_row_is_saved(self):
        server = self._server(ocr={"enabled": True, "managed": True, "models": {
            "mineru": {"gpus": [0, 1], "workers": 3,
                       "workers_map": {"0": 3, "1": 2},
                       "cards": 2, "concurrency": 2},
        }})
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.srvDrawerCards({dataset: {drvcards: 'OCR|mineru'}, value: '1'});
  const result = sandbox.srvDrawerBody();
  calls.result = {ocr: result.domains.OCR,
                  error: sandbox.srvDrawerValidate(result)};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        self.assertEqual(out["result"]["ocr"]["models"]["mineru"], {
            "gpus": [0, 1], "workers": 3,
            "workers_map": {"0": 3, "1": 2},
            "cards": 1, "concurrency": 5, "enabled": False,
        })
        self.assertEqual(out["result"]["error"], "")

    def test_zeroing_one_paddle_row_follows_standard_model_omission(self):
        server = self._server(paddle={"enabled": True, "managed": True, "models": {
            "vl": {"gpus": [0], "workers": 1, "concurrency": 1},
            "v6": {"gpus": [1], "workers": 1, "concurrency": 1},
        }})
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.srvDrawerTab('PADDLEOCR');
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'PADDLEOCR|v6|1'}, value: '0'});
  const result = sandbox.srvDrawerBody();
  calls.result = {paddle: result.domains.PADDLEOCR,
                  error: sandbox.srvDrawerValidate(result)};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        self.assertIn("vl", out["result"]["paddle"]["models"])
        self.assertNotIn("v6", out["result"]["paddle"]["models"])
        self.assertEqual(out["result"]["error"], "")

    def test_gpu_only_edit_does_not_invent_legacy_fields(self):
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'OCR|mineru|0'}, value: '1'});
  sandbox.srvDrawerTab('PADDLEOCR');
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'PADDLEOCR|vl|1'}, value: '1'});
  const result = sandbox.srvDrawerBody();
  calls.result = result.domains;
""" % {"server": json.dumps(self._server(), ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        self.assertEqual(out["result"]["OCR"], {
            "enabled": True, "models": {"mineru": {
                "gpus": [0], "workers": 1, "workers_map": {"0": 1},
                "cards": 1, "concurrency": 1, "enabled": False}}, "managed": True,
        })
        self.assertEqual(out["result"]["PADDLEOCR"], {
            "enabled": True, "models": {"vl": {
                "gpus": [1], "workers": 1, "workers_map": {"1": 1},
                "cards": 1, "concurrency": 1, "enabled": False}}, "managed": True,
        })

    def test_existing_domain_fields_survive_gpu_and_non_gpu_edits(self):
        server = self._server(
            ocr={"enabled": True, "api_store": False, "timeout_s": 120,
                 "retention_days": 30},
            paddle={"enabled": False, "api_store": True, "timeout_s": 60,
                    "retention_days": 14},
        )
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  const original = sandbox.srvDrawerBody();
  sandbox.srvDrawerTimeout({dataset: {drvtimeout: 'OCR'}, value: '180'});
  sandbox.srvDrawerRetention({dataset: {drvretention: 'OCR'}, value: '45'});
  sandbox.srvDrawerApiStore({dataset: {drvapi: 'OCR'}, checked: true});
  const nonGpu = sandbox.srvDrawerBody();
  const nonGpuError = sandbox.srvDrawerValidate(nonGpu);
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'OCR|mineru|0'}, value: '1'});
  const withGpu = sandbox.srvDrawerBody();
  calls.result = {original: original.domains, nonGpu: nonGpu.domains,
                  nonGpuError, withGpu: withGpu.domains};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        self.assertEqual(result["original"]["OCR"], {
            "enabled": True, "api_store": False, "timeout_s": 120,
            "retention_days": 30,
        })
        self.assertEqual(result["original"]["PADDLEOCR"], {
            "enabled": False, "api_store": True, "timeout_s": 60,
            "retention_days": 14,
        })
        self.assertNotIn("models", result["nonGpu"]["OCR"])
        self.assertEqual(result["nonGpu"]["OCR"], {
            "enabled": True, "api_store": True, "timeout_s": 180,
            "retention_days": 45,
        })
        self.assertEqual(result["nonGpuError"], "")
        self.assertEqual(result["withGpu"]["OCR"]["api_store"], True)
        self.assertEqual(result["withGpu"]["OCR"]["timeout_s"], 180)
        self.assertEqual(result["withGpu"]["OCR"]["retention_days"], 45)
        self.assertEqual(result["withGpu"]["OCR"]["models"]["mineru"]["gpus"], [0])
        self.assertNotIn("models", result["withGpu"]["PADDLEOCR"])
        self.assertFalse(result["withGpu"]["PADDLEOCR"]["enabled"])

    def test_successful_save_clears_dirty_without_repeating_models(self):
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'OCR|mineru|0'}, value: '1'});
  await sandbox.srvDrawerSave();
  const after = sandbox.srvDrawerBody();
  calls.result = {patch: JSON.parse(calls.fetch[0].opts.body).domains.OCR,
                  after: after.domains.OCR,
                  dirty: sandbox.SRV_DRW.dirty.OCR,
                  managedDirty: sandbox.SRV_DRW.managedDirty.OCR};
""" % {"server": json.dumps(self._server(), ensure_ascii=False)}
        out = self._run_functions(self.SAVE_FUNCS, body)
        result = out["result"]
        self.assertEqual(result["patch"]["models"]["mineru"]["gpus"], [0])
        self.assertNotIn("models", result["after"])
        self.assertFalse(result["dirty"])
        self.assertFalse(result["managedDirty"])

    def test_standard_first_column_enabled_all_domains_and_preserves_gpu_config(self):
        server = {
            "id": "srv-all", "label": "全部域", "online": True,
            "gpus": [{"index": g} for g in range(4)], "reserved_gpus": [],
            "domains": {
                "IMG": {"enabled": True, "managed": True, "models": {
                    "qwen": {"gpus": [0], "workers": 1, "cards": 1,
                             "concurrency": 1}}},
                "VID": {"enabled": True, "managed": True, "models": {
                    "h3v": {"gpus": [1], "workers": 1, "cards": 1,
                            "concurrency": 1}}},
                "TTS": {"enabled": True, "managed": True,
                        "tts_gpu_workers": {"2": 1}, "models": {
                    "qwen3-tts": {"gpus": [2], "workers": 1, "cards": 1,
                                  "concurrency": 1},
                    "cosyvoice3": {"gpus": [1], "workers": 0, "cards": 1,
                                   "concurrency": 0,
                                   "workers_map": {"1": 0}}}},
                "ASR": {"enabled": True, "managed": True, "models": {
                    "paraformer-zh": {"gpus": [3], "workers": 2,
                                      "cards": 1, "concurrency": 2},
                    "sensevoice-small": {"gpus": [1], "workers": 0,
                                         "cards": 1, "concurrency": 0,
                                         "workers_map": {"1": 0}}}},
                "OCR": {"enabled": True, "managed": True, "models": {
                    "mineru": {"enabled": True, "gpus": [0], "workers": 1,
                               "cards": 1, "concurrency": 1}}},
                "PADDLEOCR": {"enabled": True, "managed": True,
                              "models": {}},
            },
        }
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  const imgHtml = calls.html.srvDrvPane;
  sandbox.srvDrawerTab('VID');
  const vidHtml = calls.html.srvDrvPane;
  sandbox.srvDrawerTab('TTS');
  const ttsHtml = calls.html.srvDrvPane;
  sandbox.srvDrawerTab('ASR');
  const asrHtml = calls.html.srvDrvPane;
  sandbox.srvDrawerEnabled({dataset: {drven: 'IMG|qwen'}, checked: false});
  sandbox.srvDrawerEnabled({dataset: {drven: 'VID|h3v'}, checked: false});
  sandbox.srvDrawerEnabled({dataset: {drven: 'TTS|qwen3-tts'}, checked: false});
  sandbox.srvDrawerEnabled({dataset: {drven: 'ASR|paraformer-zh'}, checked: false});
  const saved = sandbox.srvDrawerBody();
  calls.result = {imgHtml, vidHtml, ttsHtml, asrHtml,
                  img: saved.domains.IMG, vid: saved.domains.VID,
                  tts: saved.domains.TTS, asr: saved.domains.ASR};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        img_row = self._row(result["imgHtml"], "IMG", "qwen")
        self.assertIn("checked", self._model_enable_input(img_row, "IMG", "qwen"))
        vid_row = self._row(result["vidHtml"], "VID", "h3v")
        self.assertIn("checked", self._model_enable_input(vid_row, "VID", "h3v"))
        tts_row = self._row(result["ttsHtml"], "TTS", "qwen3-tts")
        self.assertIn("checked", self._model_enable_input(tts_row, "TTS", "qwen3-tts"))
        tts_zero = self._row(result["ttsHtml"], "TTS", "cosyvoice3")
        self.assertNotIn("checked",
                         self._model_enable_input(tts_zero, "TTS", "cosyvoice3"))
        asr_row = self._row(result["asrHtml"], "ASR", "paraformer-zh")
        self.assertIn("checked",
                      self._model_enable_input(asr_row, "ASR", "paraformer-zh"))
        asr_zero = self._row(result["asrHtml"], "ASR", "sensevoice-small")
        self.assertNotIn("checked",
                         self._model_enable_input(asr_zero, "ASR", "sensevoice-small"))
        self.assertIs(result["img"]["models"]["qwen"]["enabled"], False)
        self.assertIn(0, result["img"]["models"]["qwen"]["gpus"])
        self.assertIs(result["vid"]["models"]["h3v"]["enabled"], False)
        self.assertEqual(result["vid"]["models"]["h3v"]["gpus"], [1])
        self.assertIs(result["tts"]["models"]["qwen3-tts"]["enabled"], False)
        self.assertEqual(result["tts"]["models"]["qwen3-tts"]["gpus"], [2])
        self.assertEqual(result["tts"]["models"]["qwen3-tts"]["workers_map"],
                         {"2": 1})
        self.assertIs(result["asr"]["models"]["paraformer-zh"]["enabled"], False)
        self.assertEqual(result["asr"]["models"]["paraformer-zh"]["gpus"], [3])

    def test_unconfigured_models_not_auto_enabled_and_gpu_edit_keeps_disabled(self):
        fresh = {
            "id": "srv-fresh", "label": "全新", "online": True,
            "gpus": [{"index": g} for g in range(2)], "reserved_gpus": [],
            "domains": {k: {"enabled": True, "managed": True}
                        for k in ("IMG", "VID", "TTS", "ASR", "OCR",
                                  "PADDLEOCR")},
        }
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  const imgHtml = calls.html.srvDrvPane;
  sandbox.srvDrawerTab('VID');
  const vidHtml = calls.html.srvDrvPane;
  sandbox.srvDrawerTab('TTS');
  const ttsHtml = calls.html.srvDrvPane;
  sandbox.srvDrawerTab('IMG');
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'IMG|qwen|0'}, value: '1'});
  sandbox.srvDrawerTab('VID');
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'VID|h3v|1'}, value: '1'});
  sandbox.srvDrawerTab('TTS');
  sandbox.srvDrawerGpuNum({dataset: {drvgpu: 'TTS|qwen3-tts|0'}, value: '1'});
  const saved = sandbox.srvDrawerBody();
  calls.result = {imgHtml, vidHtml, ttsHtml,
                  img: saved.domains.IMG, vid: saved.domains.VID,
                  tts: saved.domains.TTS};
""" % {"server": json.dumps(fresh, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        for html, domain, model in (
                (result["imgHtml"], "IMG", "qwen"),
                (result["vidHtml"], "VID", "h3v"),
                (result["ttsHtml"], "TTS", "qwen3-tts")):
            row = self._row(html, domain, model)
            self.assertNotIn(
                "checked", self._model_enable_input(row, domain, model))
        self.assertIs(result["img"]["models"]["qwen"]["enabled"], False)
        self.assertIn(0, result["img"]["models"]["qwen"]["gpus"])
        self.assertIs(result["vid"]["models"]["h3v"]["enabled"], False)
        self.assertEqual(result["vid"]["models"]["h3v"]["gpus"], [1])
        self.assertIs(result["tts"]["models"]["qwen3-tts"]["enabled"], False)
        self.assertEqual(result["tts"]["models"]["qwen3-tts"]["gpus"], [0])

    def test_i6_remote_positive_worker_rule_flat_and_qwen_zero(self):
        server = {
            "id": "srv-pos", "label": "正值", "online": True,
            "gpus": [{"index": 0}, {"index": 1}], "reserved_gpus": [],
            "domains": {"TTS": {
                "enabled": True, "managed": True,
                "models": {
                    "qwen3-tts": {"gpus": [0], "workers": 0, "cards": 1,
                                  "concurrency": 0},
                    "cosyvoice3": {"0": 1},
                    "indextts2": {"0": 1, "enabled": True},
                    "moss-vg": {"gpus": [1], "workers": 1,
                                "workers_map": {"1": 0}, "cards": 1,
                                "concurrency": 0},
                }}},
        }
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  const html = calls.html.srvDrvPane;
  sandbox.srvDrawerTab('ASR');
  calls.result = {html};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.OPEN_FUNCS, body)
        html = out["result"]["html"]
        for model in ("qwen3-tts", "moss-vg"):
            row = self._row(html, "TTS", model)
            self.assertNotIn(
                "checked", self._model_enable_input(row, "TTS", model))
        for model in ("cosyvoice3", "indextts2"):
            row = self._row(html, "TTS", model)
            self.assertIn(
                "checked", self._model_enable_input(row, "TTS", model))

    def test_i6_model_cfg_positive_worker_unified_helper(self):
        body = """
  calls.result = {
    zeroGpus: sandbox.modelCfgPositiveWorker(
      {gpus: [0], workers: 0, cards: 1, concurrency: 0}),
    zeroMap: sandbox.modelCfgPositiveWorker(
      {gpus: [0], workers: 1, workers_map: {0: 0}, cards: 1}),
    posStd: sandbox.modelCfgPositiveWorker(
      {gpus: [0], workers: 1, cards: 1}),
    posMap: sandbox.modelCfgPositiveWorker(
      {gpus: [0], workers: 0, workers_map: {0: 2}, cards: 1}),
    flatPos: sandbox.modelCfgPositiveWorker({0: 1}),
    flatZero: sandbox.modelCfgPositiveWorker({0: 0}),
    flatEnabled: sandbox.modelCfgPositiveWorker({0: 1, enabled: true}),
    fallbackMap: sandbox.modelCfgPositiveWorker(
      {}, {0: 1}),
    fallbackZero: sandbox.modelCfgPositiveWorker(
      {}, {0: 0}),
    emptyGpuPos: sandbox.modelCfgPositiveWorker(
      {gpus: [], workers: 2, cards: 1, concurrency: 2}),
    emptyGpuZero: sandbox.modelCfgPositiveWorker(
      {gpus: [], workers: 0, cards: 1, concurrency: 0}),
    empty: sandbox.modelCfgPositiveWorker({}),
  };
"""
        out = self._run_functions(("modelCfgPositiveWorker",), body)
        self.assertEqual(out["result"], {
            "zeroGpus": False, "zeroMap": False, "posStd": True,
            "posMap": True, "flatPos": True, "flatZero": False,
            "flatEnabled": True, "fallbackMap": True,
            "fallbackZero": False, "emptyGpuPos": True,
            "emptyGpuZero": False, "empty": False,
        })

    def test_i7_remote_empty_gpu_enabled_rows_preserved_on_save(self):
        server = {
            "id": "srv-empty", "label": "空卡", "online": True,
            "gpus": [{"index": 0}, {"index": 1}], "reserved_gpus": [],
            "domains": {
                "TTS": {"enabled": True, "managed": True,
                        "tts_gpu_workers": {"0": 1},
                        "models": {"cosyvoice3": {
                            "enabled": True, "gpus": [], "workers": 0,
                            "cards": 1, "concurrency": 0}}},
                "ASR": {"enabled": True, "managed": True,
                        "models": {"paraformer-zh": {
                            "enabled": True, "gpus": [], "workers": 0,
                            "cards": 1, "concurrency": 0}}},
            },
        }
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.srvDrawerTimeout({dataset: {drvtimeout: 'TTS'}, value: '30'});
  sandbox.srvDrawerTimeout({dataset: {drvtimeout: 'ASR'}, value: '30'});
  const saved = sandbox.srvDrawerBody();
  calls.result = {tts: saved.domains.TTS, asr: saved.domains.ASR};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        self.assertEqual(result["tts"]["models"]["cosyvoice3"], {
            "enabled": True, "gpus": [], "workers": 0, "cards": 1,
            "concurrency": 0,
        })
        self.assertEqual(result["asr"]["models"]["paraformer-zh"], {
            "enabled": True, "gpus": [], "workers": 0, "cards": 1,
            "concurrency": 0,
        })

    def test_minor2_remote_empty_gpu_positive_worker_row_enabled(self):
        server = {
            "id": "srv-oldempty", "label": "极旧行", "online": True,
            "gpus": [{"index": 0}], "reserved_gpus": [],
            "domains": {"TTS": {
                "enabled": True, "managed": True,
                "tts_gpu_workers": {"0": 1},
                "models": {"cosyvoice3": {
                    "gpus": [], "workers": 2, "cards": 1,
                    "concurrency": 2}}}},
        }
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  const html = calls.html.srvDrvPane;
  calls.result = {html};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.OPEN_FUNCS, body)
        row = self._row(out["result"]["html"], "TTS", "cosyvoice3")
        self.assertIn(
            "checked", self._model_enable_input(row, "TTS", "cosyvoice3"))

    def test_minor4_fresh_tts_asr_enabled_empty_gpu_rows_save(self):
        fresh = {
            "id": "srv-fresh-empty", "label": "新建空行", "online": True,
            "gpus": [{"index": 0}, {"index": 1}], "reserved_gpus": [],
            "domains": {
                "TTS": {"enabled": True, "managed": True,
                        "tts_gpu_workers": {"0": 1}},
                "ASR": {"enabled": True, "managed": True},
            },
        }
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.srvDrawerTab('TTS');
  sandbox.srvDrawerEnabled({dataset: {drven: 'TTS|cosyvoice3'},
                            checked: true});
  sandbox.srvDrawerTab('ASR');
  sandbox.srvDrawerEnabled({dataset: {drven: 'ASR|paraformer-zh'},
                            checked: true});
  const saved = sandbox.srvDrawerBody();
  calls.result = {tts: saved.domains.TTS, asr: saved.domains.ASR};
""" % {"server": json.dumps(fresh, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        self.assertEqual(result["tts"]["models"]["cosyvoice3"], {
            "enabled": True, "gpus": [], "workers": 0, "cards": 1,
            "concurrency": 0,
        })
        self.assertEqual(result["asr"]["models"]["paraformer-zh"], {
            "enabled": True, "gpus": [], "workers": 0, "cards": 1,
            "concurrency": 0,
        })

    def test_vid_disabled_model_rows_skip_gpu_count_validation(self):
        body = """
  sandbox.SRV_DRW = {isLocal: false, managedDirty: {}, managed: {}};
  const validate = (models) => sandbox.srvDrawerValidate(
    {domains: {VID: {enabled: true, models: models}}});
  calls.result = {
    h3rayDisabledOne: validate({h3ray: {enabled: false, gpus: [0]}}),
    h3rayDisabledEmpty: validate({h3ray: {enabled: false, gpus: []}}),
    h3rayDisabledThree: validate(
      {h3ray: {enabled: false, gpus: [0, 1, 2]}}),
    h3rayEnabledOne: validate({h3ray: {enabled: true, gpus: [0]}}),
    h3rayEnabledTwo: validate({h3ray: {enabled: true, gpus: [0, 1]}}),
    h3rayLegacyOne: validate({h3ray: {gpus: [0]}}),
    h3vDisabledThree: validate({h3v: {enabled: false, gpus: [0, 1, 2]}}),
    h3vDisabledEmpty: validate({h3v: {enabled: false, gpus: []}}),
    h3vEnabledThree: validate({h3v: {enabled: true, gpus: [0, 1, 2]}}),
    k6DisabledFive: validate(
      {k6: {enabled: false, gpus: [0, 1, 2, 3, 4]}}),
    k6DisabledEmpty: validate({k6: {enabled: false, gpus: []}}),
    k6EnabledFive: validate({k6: {enabled: true, gpus: [0, 1, 2, 3, 4]}}),
  };
"""
        out = self._run_functions(("srvDrawerValidate",), body)
        r = out["result"]
        self.assertEqual(r["h3rayDisabledOne"], "")
        self.assertEqual(r["h3rayDisabledEmpty"], "")
        self.assertEqual(r["h3rayDisabledThree"], "")
        self.assertIn("h3ray（Raylight）必须正好选择 2 张 GPU",
                      r["h3rayEnabledOne"])
        self.assertEqual(r["h3rayEnabledTwo"], "")
        self.assertIn("h3ray（Raylight）必须正好选择 2 张 GPU",
                      r["h3rayLegacyOne"])
        self.assertEqual(r["h3vDisabledThree"], "")
        self.assertEqual(r["h3vDisabledEmpty"], "")
        self.assertIn("Tela", r["h3vEnabledThree"])
        self.assertEqual(r["k6DisabledFive"], "")
        self.assertEqual(r["k6DisabledEmpty"], "")
        self.assertIn("k6", r["k6EnabledFive"])

    def test_vid_disabled_domain_skips_model_table_validation(self):
        body = """
  sandbox.SRV_DRW = {isLocal: false,
                     managedDirty: {VID: true, TTS: true},
                     managed: {VID: true, TTS: true}};
  calls.result = {
    vidDisabledWithModels: sandbox.srvDrawerValidate(
      {domains: {VID: {enabled: false, managed: true,
                       models: {h3ray: {enabled: true, gpus: [0]}}}}}),
    vidDisabledNoModels: sandbox.srvDrawerValidate(
      {domains: {VID: {enabled: false, managed: true}}}),
    vidEnabledNoModels: sandbox.srvDrawerValidate(
      {domains: {VID: {enabled: true, managed: true}}}),
    ttsDisabled: sandbox.srvDrawerValidate(
      {domains: {TTS: {enabled: false, managed: true, models: {},
                       tts_gpu_workers: {}}}}),
  };
"""
        out = self._run_functions(("srvDrawerValidate",), body)
        r = out["result"]
        self.assertEqual(r["vidDisabledWithModels"], "")
        self.assertEqual(r["vidDisabledNoModels"], "")
        self.assertIn("中心管理", r["vidEnabledNoModels"])
        self.assertEqual(r["ttsDisabled"], "")

    def test_vid_disabled_row_save_payload_keeps_disabled_rows(self):
        server = {
            "id": "srv-vid-disabled", "label": "VID 禁用行", "online": True,
            "gpus": [{"index": 0}, {"index": 1}], "reserved_gpus": [],
            "domains": {"VID": {
                "enabled": True, "managed": True,
                "models": {"h3ray": {
                    "gpus": [0, 1], "workers": 1, "cards": 2,
                    "concurrency": 1,
                    "workers_map": {"0": 1, "1": 1}}}}},
        }
        body = """
  sandbox.SRV_MODELS.VID = ['h3v', 'h3ray', 'k6'];
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.srvDrawerTab('VID');
  sandbox.srvDrawerEnabled({dataset: {drven: 'VID|h3ray'},
                            checked: false});
  const saved = sandbox.srvDrawerBody();
  const bad = sandbox.srvDrawerValidate(saved);
  calls.result = {row: saved.domains.VID.models.h3ray, bad};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        self.assertEqual(result["bad"], "")
        self.assertEqual(result["row"]["enabled"], False)

    def test_local_drawer_hint_stays_unchanged(self):
        server = self._server()
        server["local"] = True
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  calls.result = {pane: calls.html.srvDrvPane, note: calls.text.srvDrvNote};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.OPEN_FUNCS, body)
        self.assertEqual(
            out["result"]["pane"],
            '<div class="sub" style="line-height:1.8">本机 GPU 调度请在页面下方「本机 · 域与 GPU 调度」面板编辑；此处保存标签、地址与域开关。</div>',
        )
        self.assertEqual(
            out["result"]["note"], "本机 GPU 调度在页面下方「本机 · 域与 GPU 调度」面板编辑。")
        self.assertNotIn("<select", out["result"]["pane"])


if __name__ == "__main__":
    unittest.main()
