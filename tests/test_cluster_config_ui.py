"""服务器配置抽屉的 GPU 来源、缓存时效与状态安全展示测试。"""
import json
import os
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
const calls = {text: {}, html: {}, renders: 0, result: null};
const elements = {};
const sandbox = {
  console, JSON, Math, Number, String, Array, Object, Boolean, Set, Map,
  Date: {now: () => %(now_ms)s},
  SRV_DRW: null,
  SRV_DOMAINS: ['IMG', 'VID', 'TTS', 'ASR', 'OCR', 'PADDLEOCR'],
  SRV_MODELS: {IMG: [], VID: [], TTS: [], ASR: []},
  SRV_FALLBACK_KEY: {IMG: 'img_fallback', TTS: 'tts_fallback', ASR: 'asr_fallback'},
  SRV_NEED: {},
  srvDrawerTabs: () => { calls.renders++; },
  srvDrawerRenderPane: () => { calls.renders++; },
  document: {
    getElementById: (id) => {
      if (!elements[id]) {
        elements[id] = {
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


class ClusterConfigUITests(unittest.TestCase):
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

    def test_gpu_union_uses_live_or_fresh_cache_and_excludes_reserved(self):
        """防止旧缓存/managed_gpus 翻盘，以及在线或离线误选保留卡。"""
        body = """
  const cases = {
    onlineEmpty: {online: true, gpus: [], gpus_cached: [0, 1],
      gpus_cached_at: %(now)s, managed_gpus: [4, 5], managed_gpus_cached: [6]},
    onlineLive: {online: true,
      gpus: [{index: 3}, {index: 1}, {index: 2}, {index: 0}],
      gpus_cached: [7], gpus_cached_at: %(now)s, managed_gpus: [4],
      reserved_gpus: [2, 3]},
    offlineNow: {online: false, gpus: [], gpus_cached: [3, 2, 1, 0, 2],
      gpus_cached_at: %(now)s, managed_gpus: [4], reserved_gpus: [2, 3]},
    offlineOldest: {online: false, gpus_cached: [0, 1, 2, 3],
      gpus_cached_at: %(now)s - 86400, reserved_gpus: [2, 3]},
    offlineExpired: {online: false, gpus_cached: [0, 1],
      gpus_cached_at: %(now)s - 86400.001, managed_gpus: [4]},
    offlineFuture: {online: false, gpus_cached: [0, 1],
      gpus_cached_at: %(now)s + 1, managed_gpus: [4]},
    offlineMissingTime: {online: false, gpus_cached: [0, 1],
      managed_gpus: [4]},
    offlineWithoutCache: {online: false, gpus_cached: [],
      gpus_cached_at: %(now)s, managed_gpus: [0, 1], managed_gpus_cached: [2]},
  };
  calls.result = Object.fromEntries(Object.entries(cases).map(
    ([name, value]) => [name, sandbox.srvGpuUnion(value)]));
""" % {"now": NOW_S}
        out = self._run_functions(("srvGpuUnion",), body)
        self.assertEqual(
            out["result"],
            {
                "onlineEmpty": [],
                "onlineLive": [0, 1],
                "offlineNow": [0, 1],
                "offlineOldest": [0, 1],
                "offlineExpired": [],
                "offlineFuture": [],
                "offlineMissingTime": [],
                "offlineWithoutCache": [],
            },
        )

    def test_status_text_includes_revision_pending_and_nonempty_error(self):
        """防止节点拒绝原因或待重启信息被状态栏吞掉。"""
        evil = '<img src=x onerror="alert(1)">'
        body = """
  calls.result = {
    full: sandbox.srvDrawerStatusText({revision: 12,
      pending_restart: ['IMG', 'TTS'], last_error: %(evil)s}),
    blankError: sandbox.srvDrawerStatusText({revision: 0,
      pending_restart: [], last_error: '   '}),
    empty: sandbox.srvDrawerStatusText({}),
  };
""" % {"evil": json.dumps(evil)}
        out = self._run_functions(("srvDrawerStatusText",), body)
        full = out["result"]["full"]
        self.assertIn("r12", full)
        self.assertIn("IMG / TTS", full)
        self.assertIn(evil, full)
        self.assertIn("r0", out["result"]["blankError"])
        self.assertNotIn("错误", out["result"]["blankError"])
        self.assertEqual(out["result"]["empty"], "")

    def test_merge_effective_writes_status_as_text_not_html(self):
        """防止 applied.last_error 作为 HTML 注入，且确保合并后真实展示。"""
        evil = '<svg onload="alert(2)">'
        body = """
  sandbox.SRV_DRW = {
    gpus: [0, 1], dirty: {},
    models: {IMG: {}, VID: {}, TTS: {}, ASR: {}},
    fallback: {}, ttsWorkers: {},
    modelEnabled: {IMG: {}}, modelEnabledFromCenter: {IMG: false},
    apiStore: {}, apiStoreFromCenter: {},
    timeouts: {}, timeoutsFromCenter: {},
    retentions: {}, retentionsFromCenter: {},
  };
  sandbox.srvDrawerMergeEffective({
    effective: {img_models: {}},
    applied: {revision: 9, pending_restart: ['VID'], last_error: %(evil)s},
  });
  calls.result = {text: calls.text.srvDrvStatus || '',
                  html: calls.html.srvDrvStatus};
""" % {"evil": json.dumps(evil)}
        out = self._run_functions(
            ("srvDrawerStatusText", "srvDrawerAnyDirty", "srvDrawerMergeEffective"),
            body,
        )
        self.assertIn("r9", out["result"]["text"])
        self.assertIn("VID", out["result"]["text"])
        self.assertIn(evil, out["result"]["text"])
        self.assertNotIn("html", out["result"])

    def test_merge_effective_img_reads_model_enabled_before_gs_fallback(self):
        """I5：旧 effective.img_models 无 enabled 时先读 eff.model_enabled 显式值。"""
        body = """
  sandbox.SRV_MODELS.IMG = ['qwen'];
  sandbox.SRV_DRW = {
    gpus: [0, 1], dirty: {},
    models: {IMG: {qwen: {gpus: [0], per: {0: 1}, workers: 1,
                           concurrency: 1, synthetic: true,
                           fromCenter: false, enabled: true}},
             VID: {}, TTS: {}, ASR: {}, OCR: {}, PADDLEOCR: {}},
    fallback: {}, ttsWorkers: {},
    modelEnabled: {IMG: {qwen: true}}, modelEnabledFromCenter: {IMG: false},
    apiStore: {}, apiStoreFromCenter: {},
    timeouts: {}, timeoutsFromCenter: {},
    retentions: {}, retentionsFromCenter: {},
  };
  sandbox.srvDrawerMergeEffective({
    effective: {img_models: {qwen: {gpus: [0], workers: 1, cards: 1,
                                      concurrency: 1}},
                model_enabled: {qwen: false}},
    applied: {revision: 3, pending_restart: [], last_error: ''},
  });
  calls.result = {enabled: sandbox.SRV_DRW.models.IMG.qwen.enabled,
                  modelEnabled: sandbox.SRV_DRW.modelEnabled.IMG.qwen};
"""
        out = self._run_functions(
            ("srvDrawerStatusText", "srvDrawerAnyDirty", "srvModelMax",
             "srvDrawerCfgGpus", "srvDrawerMergeEffective"),
            body,
        )
        self.assertIs(out["result"]["enabled"], False)
        self.assertIs(out["result"]["modelEnabled"], False)


if __name__ == "__main__":
    unittest.main()
