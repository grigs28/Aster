"""drain 运维入口的 UI 行为测试（0.39.58）。

用 Node ``vm`` 提取 ``index.html`` 中的真实函数执行，只 mock 外部副作用
（``fetch`` / ``confirm`` / ``loadServers`` / ``showToast`` / DOM），断言真实
调用参数与渲染结果；不复制前端实现，也不断言实现文本。

旧代码（0.39.57）预期 RED：
- 确认文案仍写「阶段 0 仅记录状态」，与真实拦截行为相反；
- 没有解除 drain 的函数，drain 服务器卡片也没有解除入口。
"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_HTML = os.path.join(ROOT, "index.html")


def _extract_function(html, name):
    """从单文件前端中提取 ``function name(...) { ... }`` 源码。

    用字符串/注释状态机跳过花括号，支持模板字符串；找不到返回 None。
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
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return html[start:k + 1]
        elif state in ('"', "'", "`"):
            if ch == "\\":
                k += 1
            elif ch == state:
                state = None
        elif state == "line":
            if ch == "\n":
                state = None
        elif state == "block":
            if ch == "*" and nxt == "/":
                state = None
                k += 1
        k += 1
    return None


def _sandbox_js(function_src, body):
    """生成一段 Node 脚本：加载真实函数到 vm，执行 body 后输出 calls JSON。"""
    calls = {
        "fetch": [],
        "confirm": [],
        "toast": [],
        "loads": 0,
        "html": None,
    }
    return """'use strict';
const vm = require('vm');
const calls = %(calls)s;
const sandbox = {
  console,
  JSON,
  Math,
  Date,
  encodeURIComponent,
  confirm: (msg) => { calls.confirm.push(String(msg)); return true; },
  showToast: (...args) => { calls.toast.push(args.map(String)); },
  loadServers: () => { calls.loads += 1; },
  fetch: async (url, opts) => {
    calls.fetch.push({url: String(url), opts: opts || null});
    return {ok: true, status: 200, json: async () => ({ok: true})};
  },
  document: {
    getElementById: () => ({ set innerHTML(v) { calls.html = v; } }),
  },
  miFillTargets: () => {},
  esc: (v) => String(v == null ? "" : v),
  srvDomChips: () => "",
};
vm.createContext(sandbox);
vm.runInContext(%(src)s, sandbox, {filename: "index-functions.js"});
(async () => {
%(body)s
  process.stdout.write(JSON.stringify(calls));
})().catch((e) => {
  console.error(e && e.stack || e);
  process.exit(1);
});
""" % {
        "calls": json.dumps(calls),
        "src": json.dumps(function_src),
        "body": body,
    }


class ServerDrainUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(INDEX_HTML, encoding="utf-8") as f:
            cls.html = f.read()
        cls.drain_src = _extract_function(cls.html, "srvDrain")
        cls.undrain_src = _extract_function(cls.html, "srvUndrain")
        cls.render_src = _extract_function(cls.html, "srvRender")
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

    def test_harness_passes_node_check(self):
        """生成的测试脚本必须是合法 JS（node --check）。"""
        self._require_node()
        script = _sandbox_js(self.drain_src or "function srvDrain(){}", "")
        fd, path = tempfile.mkstemp(suffix=".js", prefix="drain-ui-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(script)
            proc = subprocess.run([self.node, "--check", path],
                                  text=True, capture_output=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stderr)
        finally:
            os.unlink(path)

    def test_srv_drain_confirms_new_tasks_and_new_leases(self):
        self.assertIsNotNone(self.drain_src, "index.html 缺少 srvDrain")
        out = self._run_js(_sandbox_js(
            self.drain_src, "  await sandbox.srvDrain('srv-a');"))
        self.assertEqual(len(out["confirm"]), 1)
        msg = out["confirm"][0]
        self.assertIn("新任务", msg)
        self.assertIn("租约", msg)
        self.assertNotIn("仅记录状态", msg)
        self.assertNotIn("阶段 0", msg)
        self.assertEqual(len(out["fetch"]), 1)
        call = out["fetch"][0]
        self.assertEqual(call["url"], "/api/servers/srv-a/drain")
        self.assertEqual(call["opts"]["method"], "POST")
        self.assertEqual(out["loads"], 1)
        self.assertEqual(out["toast"], [])

    def test_srv_undrain_uses_patch_drain_false(self):
        self.assertIsNotNone(
            self.undrain_src,
            "index.html 缺少解除 drain 函数 srvUndrain（UI 无解除入口）")
        out = self._run_js(_sandbox_js(
            self.undrain_src, "  await sandbox.srvUndrain('srv-a');"))
        self.assertEqual(len(out["confirm"]), 1)
        self.assertIn("解除", out["confirm"][0])
        self.assertEqual(len(out["fetch"]), 1)
        call = out["fetch"][0]
        self.assertEqual(call["url"], "/api/servers/srv-a")
        self.assertEqual(call["opts"]["method"], "PATCH")
        self.assertEqual(
            (call["opts"].get("headers") or {}).get("Content-Type"),
            "application/json")
        self.assertEqual(json.loads(call["opts"]["body"]), {"drain": False})
        self.assertEqual(out["loads"], 1)
        self.assertEqual(out["toast"], [])

    def test_srv_render_switches_drain_and_undrain_buttons(self):
        self.assertIsNotNone(self.render_src, "index.html 缺少 srvRender")
        body = """  sandbox.srvRender([
    {id: 'srv-drained', drain: true, online: true, gpus: []},
    {id: 'srv-live', drain: false, online: true, gpus: []},
  ]);
"""
        out = self._run_js(_sandbox_js(self.render_src, body))
        html = out["html"] or ""
        self.assertIn("onclick=\"srvUndrain('srv-drained')\"", html)
        self.assertNotIn("onclick=\"srvDrain('srv-drained')\"", html)
        self.assertIn("onclick=\"srvDrain('srv-live')\"", html)
        self.assertNotIn("onclick=\"srvUndrain('srv-live')\"", html)


if __name__ == "__main__":
    unittest.main()
