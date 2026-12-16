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
    IMG: [], VID: [], TTS: [], ASR: [],
    OCR: ['mineru'], PADDLEOCR: ['vl', 'v6'],
  },
  SRV_FALLBACK_KEY: {IMG: 'img_fallback', TTS: 'tts_fallback', ASR: 'asr_fallback'},
  SRV_NEED: {}, SRV_FIXED: new Set(), SRV_PER_CARD_MAX: {},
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
    querySelectorAll: () => [],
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
        "esc", "srvGpuUnion", "srvModelMax", "srvDrawerOpen", "srvDrawerTabs",
        "srvDrawerTab", "srvDrawerRenderPane",
    )
    BODY_FUNCS = OPEN_FUNCS + (
        "srvDrawerMarkManaged", "srvDrawerGpuNum", "srvDrawerCards",
        "srvDrawerConc", "srvDrawerBody", "srvDrawerValidate",
        "srvDrawerTimeout", "srvDrawerRetention", "srvDrawerApiStore",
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
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  const ocrHtml = calls.html.srvDrvPane;
  const before = sandbox.srvDrawerBody();
  const beforeError = sandbox.srvDrawerValidate(before);
  sandbox.srvDrawerTab('PADDLEOCR');
  calls.result = {ocrHtml, paddleHtml: calls.html.srvDrvPane,
                  before: before.domains, beforeError};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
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

    def test_reserved_gpus_absent_and_unconfigured_rows_do_not_default_gpu0(self):
        server = self._server(gpu_count=4)
        server["reserved_gpus"] = [2]
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  const before = sandbox.srvDrawerBody();
  calls.result = {html: calls.html.srvDrvPane, ocr: before.domains.OCR,
                  paddle: before.domains.PADDLEOCR};
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        row = self._row(result["html"], "OCR", "mineru")
        for gpu in (0, 1, 3):
            self.assertIn('value="0"', self._gpu_input(row, "OCR", "mineru", gpu))
        self.assertNotIn('data-drvgpu="OCR|mineru|2"', row)
        self.assertNotIn("models", result["ocr"])
        self.assertNotIn("models", result["paddle"])
        self.assertNotIn("gpus", result["ocr"])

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
            "cards": 1, "concurrency": 2,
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
            "cards": 1, "concurrency": 1,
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
            "cards": 2, "concurrency": 1,
        })
        self.assertEqual(result["afterBoth"]["PADDLEOCR"]["models"], {
            "vl": {"gpus": [0, 1], "workers": 2,
                   "workers_map": {"0": 2, "1": 1},
                   "cards": 2, "concurrency": 1},
            "v6": {"gpus": [3], "workers": 4, "workers_map": {"3": 4},
                   "cards": 1, "concurrency": 4},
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
            "cards": 2, "concurrency": 2,
        })
        self.assertEqual(result["multiError"], "")
        self.assertEqual(result["oneCard"]["models"]["mineru"]["cards"], 1)
        self.assertEqual(result["oneCard"]["models"]["mineru"]["concurrency"], 5)
        self.assertEqual(result["oneCardError"], "")
        self.assertEqual(result["single"]["models"]["mineru"], {
            "gpus": [0], "workers": 3, "workers_map": {"0": 3},
            "cards": 1, "concurrency": 3,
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
            "cards": 1, "concurrency": 5,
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
                "cards": 1, "concurrency": 1}}, "managed": True,
        })
        self.assertEqual(out["result"]["PADDLEOCR"], {
            "enabled": True, "models": {"vl": {
                "gpus": [1], "workers": 1, "workers_map": {"1": 1},
                "cards": 1, "concurrency": 1}}, "managed": True,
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
