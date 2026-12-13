"""视频播放/下载行为测试（0.39.59）。

用 Node ``vm`` 执行 ``index.html`` 中真实的 ``vidWatch``，只 mock fetch/DOM/
定时器。断言：任务完成后播放器与下载链接始终使用已转发且鉴权的
``/api/video/jobs/<id>/content``，不再优先使用节点本地 ``j.url``
（中心本地可能没有节点文件，会 401/404）。
"""
import json
import os
import shutil
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_HTML = os.path.join(ROOT, "index.html")


def _extract_function(html, name):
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


def _script(function_src, job):
    return """'use strict';
const vm = require('vm');
const calls = {fetch: [], badges: [], foot: [], video: {}, dl: {}};
const dom = {};
function el(id) {
  if (!dom[id]) dom[id] = {style: {}};
  return dom[id];
}
const sandbox = {
  console, JSON, Math, Date, Promise,
  setInterval: (fn) => { setImmediate(fn); return 1; },
  clearInterval: () => {},
  fetch: async (url) => {
    calls.fetch.push(String(url));
    return {ok: true, status: 200,
            text: async () => JSON.stringify(%(job)s)};
  },
  document: {getElementById: el},
  showToast: () => {},
  vidSet: () => {},
  vidBadge: (m, b) => calls.badges.push([m, b]),
  vidFoot: (m, h) => calls.foot.push([m, h]),
  esc: (v) => String(v == null ? "" : v),
  fmtElapsed: (s) => String(s),
};
vm.createContext(sandbox);
vm.runInContext(%(src)s, sandbox, {filename: "index-functions.js"});
(async () => {
  const ok = await sandbox.vidWatch("tela", "job1");
  const play = dom["vidplay-tela"] || {};
  const dl = dom["viddl-tela"] || {};
  process.stdout.write(JSON.stringify({
    ok, calls,
    play_src: play.src || "",
    play_display: (play.style || {}).display || "",
    dl_href: dl.href || "",
    wait_display: ((dom["vidwait-tela"] || {}).style || {}).display || "",
  }));
})().catch((e) => { console.error(e && e.stack || e); process.exit(1); });
""" % {"job": json.dumps(job), "src": json.dumps(function_src)}


class VideoPlaybackUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(INDEX_HTML, encoding="utf-8") as f:
            cls.html = f.read()
        cls.watch_src = _extract_function(cls.html, "vidWatch")
        cls.node = shutil.which("node")

    def _run(self, job):
        if not self.node:
            self.skipTest("未找到 node，跳过前端行为测试")
        proc = subprocess.run([self.node, "-"],
                              input=_script(self.watch_src, job),
                              text=True, capture_output=True, timeout=60)
        self.assertEqual(proc.returncode, 0,
                         "Node 执行失败:\n%s\n%s" % (proc.stdout, proc.stderr))
        return json.loads(proc.stdout)

    def test_completed_job_uses_forwarded_content_url(self):
        self.assertIsNotNone(self.watch_src, "index.html 缺少 vidWatch")
        job = {"id": "job1", "status": "completed", "progress": 100,
               # 节点本地 URL：中心可能没有该文件，绝不能优先使用
               "url": "/video/node-local-only.mp4",
               "size": "640x480", "seconds": 1, "audio": "none",
               "bytes": 1024, "duration": 3}
        out = self._run(job)
        self.assertTrue(out["ok"])
        self.assertEqual(out["calls"]["fetch"],
                         ["/api/video/jobs/job1"])
        src = out["play_src"]
        self.assertTrue(src.startswith("/api/video/jobs/job1/content?t="),
                        src)
        self.assertNotIn("node-local-only", src)
        self.assertEqual(out["dl_href"], src,
                         "下载链接必须与播放地址一致")
        self.assertEqual(out["play_display"], "block")
        self.assertEqual(out["wait_display"], "none")
        self.assertEqual(out["calls"]["badges"], [["tela", "ok"]])

    def test_download_link_uses_content_url_without_job_url(self):
        job = {"id": "job1", "status": "completed", "progress": 100,
               "size": "640x480", "seconds": 1, "audio": "none"}
        out = self._run(job)
        self.assertTrue(out["ok"])
        self.assertTrue(out["dl_href"].startswith(
            "/api/video/jobs/job1/content?t="), out["dl_href"])


if __name__ == "__main__":
    unittest.main()
