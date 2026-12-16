"""OCR/PADDLEOCR 抽屉单卡 GPU 配置的 Node vm 行为测试。"""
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
const calls = {text: {}, html: {}, renders: 0, fetch: [], result: null};
const elements = {};
const sandbox = {
  console, JSON, Math, Number, String, Array, Object, Boolean, Set, Map,
  Date: {now: () => %(now_ms)s},
  encodeURIComponent,
  SRV_DRW: null,
  SRV_DOMAINS: ['IMG', 'VID', 'TTS', 'ASR', 'OCR', 'PADDLEOCR'],
  SRV_MODELS: {IMG: [], VID: [], TTS: [], ASR: []},
  SRV_FALLBACK_KEY: {IMG: 'img_fallback', TTS: 'tts_fallback', ASR: 'asr_fallback'},
  SRV_NEED: {}, SRV_FIXED: new Set(),
  srvDrawerPrefill: () => {},
  srvDrawerAvail: () => {},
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
        "esc", "srvGpuUnion", "srvDrawerOpen", "srvDrawerTabs",
        "srvDrawerTab", "srvDrawerRenderPane",
    )
    BODY_FUNCS = OPEN_FUNCS + (
        "srvDrawerDomainGpu", "srvDrawerBody", "srvDrawerValidate",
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

    def _server(self, ocr=None, paddle=None):
        if ocr is None:
            ocr = {"enabled": True}
        if paddle is None:
            paddle = {"enabled": True}
        return {
            "id": "srv-ocr",
            "label": "OCR 节点",
            "online": True,
            "gpus": [{"index": 2}, {"index": 0}, {"index": 1}],
            "reserved_gpus": [2],
            "domains": {"OCR": ocr, "PADDLEOCR": paddle},
        }

    def _options(self, html, domain):
        match = re.search(
            r'<select\b[^>]*\bdata-drvdomgpu="%s"[^>]*>(.*?)</select>'
            % re.escape(domain), html, re.S)
        self.assertIsNotNone(match, "%s 缺少单卡下拉" % domain)
        return [
            (value, attrs, re.sub(r"<[^>]+>", "", label))
            for value, attrs, label in re.findall(
                r'<option\s+value="([^"]*)"([^>]*)>(.*?)</option>',
                match.group(1), re.S)
        ]

    def test_tabs_use_live_unreserved_gpus_and_preserve_unconfigured_null(self):
        body = """
  const server = %(server)s;
  sandbox.srvDrawerOpen(server);
  const ocrHtml = calls.html.srvDrvPane;
  const initial = {
    gpus: sandbox.SRV_DRW.gpus,
    domainGpus: Object.assign({}, sandbox.SRV_DRW.domainGpus),
  };
  sandbox.srvDrawerTab('PADDLEOCR');
  calls.result = {initial, ocrHtml, paddleHtml: calls.html.srvDrvPane};
""" % {"server": json.dumps(self._server(ocr={"enabled": True, "gpus": [1]}),
                               ensure_ascii=False)}
        out = self._run_functions(self.OPEN_FUNCS, body)
        result = out["result"]
        self.assertEqual(result["initial"]["gpus"], [0, 1])
        self.assertEqual(
            result["initial"]["domainGpus"], {"OCR": 1, "PADDLEOCR": None})
        self.assertEqual(result["ocrHtml"].count("data-drvdomgpu="), 1)
        self.assertEqual(result["paddleHtml"].count("data-drvdomgpu="), 1)
        self.assertIn("srvDrawerDomainGpu(this)", result["ocrHtml"])
        self.assertIn("srvDrawerDomainGpu(this)", result["paddleHtml"])

        ocr = self._options(result["ocrHtml"], "OCR")
        paddle = self._options(result["paddleHtml"], "PADDLEOCR")
        self.assertEqual([value for value, _attrs, _label in ocr], ["", "0", "1"])
        self.assertEqual([value for value, _attrs, _label in paddle], ["", "0", "1"])
        self.assertNotIn("2", [value for value, _attrs, _label in ocr + paddle])
        self.assertIn("selected", ocr[2][1], "已保存 OCR GPU1 未预选")
        self.assertNotIn("selected", ocr[1][1], "不得额外默认选择 GPU0")
        self.assertIn("selected", paddle[0][1], "未配置应选择跟随节点本地值")
        self.assertNotIn("selected", paddle[1][1], "未配置不得默认 GPU0")
        self.assertIn("未配置", paddle[0][2])
        self.assertIn("跟随节点本地值", paddle[0][2])

    def test_stale_saved_gpu_is_explicit_and_unedited_save_omits_gpus(self):
        server = self._server(ocr={"enabled": True, "gpus": [7]},
                              paddle={"enabled": True, "gpus": [0]})
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  const before = sandbox.srvDrawerBody();
  const validation = sandbox.srvDrawerValidate(before);
  calls.result = {
    html: calls.html.srvDrvPane,
    selected: sandbox.SRV_DRW.domainGpus.OCR,
    ocr: before.domains.OCR,
    paddle: before.domains.PADDLEOCR,
    validation,
  };
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        self.assertEqual(result["selected"], 7)
        options = self._options(result["html"], "OCR")
        self.assertEqual([value for value, _attrs, _label in options],
                         ["", "0", "1", "7"])
        self.assertIn("selected", options[-1][1])
        self.assertIn("已失效", options[-1][2])
        self.assertIn("请重新选择", result["html"])
        self.assertNotIn("gpus", result["ocr"])
        self.assertNotIn("gpus", result["paddle"])
        self.assertEqual(result["validation"], "")

    def test_gpu_edits_are_independent_and_only_dirty_domain_sends_gpus(self):
        server = self._server(ocr={"enabled": True, "gpus": [0]},
                              paddle={"enabled": True, "gpus": [1]})
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.srvDrawerDomainGpu({dataset: {drvdomgpu: 'OCR'}, value: '1'});
  const afterOcr = sandbox.srvDrawerBody();
  const paddleBefore = sandbox.SRV_DRW.domainGpus.PADDLEOCR;
  sandbox.srvDrawerTab('PADDLEOCR');
  sandbox.srvDrawerDomainGpu({dataset: {drvdomgpu: 'PADDLEOCR'}, value: '0'});
  const afterBoth = sandbox.srvDrawerBody();
  calls.result = {
    afterOcr: afterOcr.domains,
    afterBoth: afterBoth.domains,
    paddleBefore,
    selected: Object.assign({}, sandbox.SRV_DRW.domainGpus),
    dirty: Object.assign({}, sandbox.SRV_DRW.dirty),
  };
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        self.assertEqual(result["afterOcr"]["OCR"]["gpus"], [1])
        self.assertNotIn("gpus", result["afterOcr"]["PADDLEOCR"])
        self.assertEqual(result["paddleBefore"], 1)
        self.assertEqual(result["afterBoth"]["OCR"]["gpus"], [1])
        self.assertEqual(result["afterBoth"]["PADDLEOCR"]["gpus"], [0])
        self.assertEqual(result["selected"], {"OCR": 1, "PADDLEOCR": 0})
        self.assertTrue(result["dirty"]["OCR"])
        self.assertTrue(result["dirty"]["PADDLEOCR"])
        self.assertNotIn("models", result["afterBoth"]["OCR"])
        self.assertNotIn("models", result["afterBoth"]["PADDLEOCR"])

    def test_dirty_blank_or_stale_gpu_fails_validation(self):
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.srvDrawerDomainGpu({dataset: {drvdomgpu: 'OCR'}, value: ''});
  const blankBody = sandbox.srvDrawerBody();
  const blankError = sandbox.srvDrawerValidate(blankBody);
  sandbox.srvDrawerDomainGpu({dataset: {drvdomgpu: 'OCR'}, value: '7'});
  const staleBody = sandbox.srvDrawerBody();
  const staleError = sandbox.srvDrawerValidate(staleBody);
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.srvDrawerTab('PADDLEOCR');
  sandbox.srvDrawerDomainGpu({dataset: {drvdomgpu: 'PADDLEOCR'}, value: '2'});
  const reservedBody = sandbox.srvDrawerBody();
  const reservedError = sandbox.srvDrawerValidate(reservedBody);
  calls.result = {blankBody: blankBody.domains.OCR, blankError,
                  staleBody: staleBody.domains.OCR, staleError,
                  reservedBody: reservedBody.domains.PADDLEOCR, reservedError};
""" % {"server": json.dumps(self._server(), ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        result = out["result"]
        self.assertNotIn("gpus", result["blankBody"])
        self.assertIn("OCR", result["blankError"])
        self.assertIn("GPU", result["blankError"])
        self.assertEqual(result["staleBody"]["gpus"], [7])
        self.assertIn("OCR", result["staleError"])
        self.assertTrue("失效" in result["staleError"] or "可用" in result["staleError"])
        self.assertEqual(result["reservedBody"]["gpus"], [2])
        self.assertIn("PADDLEOCR", result["reservedError"])

    def test_existing_domain_fields_survive_gpu_and_non_gpu_edits(self):
        server = self._server(
            ocr={"enabled": True, "api_store": False, "timeout_s": 120,
                 "retention_days": 30, "gpus": [1]},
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
  sandbox.srvDrawerDomainGpu({dataset: {drvdomgpu: 'OCR'}, value: '0'});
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
        self.assertNotIn("gpus", result["nonGpu"]["OCR"])
        self.assertEqual(result["nonGpu"]["OCR"], {
            "enabled": True, "api_store": True, "timeout_s": 180,
            "retention_days": 45,
        })
        self.assertEqual(result["nonGpuError"], "")
        self.assertEqual(result["withGpu"]["OCR"], {
            "enabled": True, "gpus": [0], "api_store": True,
            "timeout_s": 180, "retention_days": 45,
        })
        self.assertNotIn("gpus", result["withGpu"]["PADDLEOCR"])
        self.assertFalse(result["withGpu"]["PADDLEOCR"]["enabled"])

    def test_gpu_only_edit_does_not_invent_legacy_fields(self):
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.srvDrawerDomainGpu({dataset: {drvdomgpu: 'OCR'}, value: '0'});
  sandbox.srvDrawerTab('PADDLEOCR');
  sandbox.srvDrawerDomainGpu({dataset: {drvdomgpu: 'PADDLEOCR'}, value: '1'});
  const result = sandbox.srvDrawerBody();
  calls.result = result.domains;
""" % {"server": json.dumps(self._server(), ensure_ascii=False)}
        out = self._run_functions(self.BODY_FUNCS, body)
        self.assertEqual(out["result"]["OCR"], {"enabled": True, "gpus": [0]})
        self.assertEqual(out["result"]["PADDLEOCR"], {"enabled": True, "gpus": [1]})

    def test_successful_save_clears_gpu_edit_without_repeating_gpus(self):
        server = self._server(ocr={"enabled": True, "gpus": [1]})
        body = """
  sandbox.srvDrawerOpen(%(server)s);
  sandbox.srvDrawerDomainGpu({dataset: {drvdomgpu: 'OCR'}, value: '0'});
  await sandbox.srvDrawerSave();
  const after = sandbox.srvDrawerBody();
  calls.result = {
    patch: JSON.parse(calls.fetch[0].opts.body).domains.OCR,
    after: after.domains.OCR,
    dirty: sandbox.SRV_DRW.dirty.OCR,
    gpuDirty: sandbox.SRV_DRW.domainGpuDirty.OCR,
  };
""" % {"server": json.dumps(server, ensure_ascii=False)}
        out = self._run_functions(self.SAVE_FUNCS, body)
        result = out["result"]
        self.assertEqual(result["patch"]["gpus"], [0])
        self.assertNotIn("gpus", result["after"])
        self.assertFalse(result["dirty"])
        self.assertFalse(result["gpuDirty"])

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
        self.assertNotIn("data-drvdomgpu", out["result"]["pane"])


if __name__ == "__main__":
    unittest.main()
