"""身份签名密钥不得传入模型子进程（0.39.59）。

`IMAGEHUB_IDENTITY_KEY` 只供 BFF 中心/节点做网页身份 HMAC，模型子进程
（直连服务、TTS worker、TTS/ASR 网关 worker）不需要也不应持有。

用 fake Popen 捕获真实启动路径的 env，不启动模型、不占 GPU。
覆盖 4 处启动点：
- `app.py::_tts_start`
- `app.py::start_service`
- `tts_multi/gateway.py::_start`
- `asr_multi/gateway.py::_start`
"""
import os
import tempfile
import unittest
from unittest import mock

import app as imagehub
import tts_multi.gateway as tg
import asr_multi.gateway as ag

IDENT_KEY = "identity-key-must-not-leak-20261213"


class FakeProc:
    pid = 4242
    returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


class IdentityKeyIsolationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="identity-key-iso-")
        self.captured = []

    def _fake_popen(self, cmd, **kwargs):
        self.captured.append(kwargs.get("env") or {})
        return FakeProc()

    # ── app.py ────────────────────────────────────────────────────

    def test_app_tts_start_strips_identity_key(self):
        old_workers = imagehub.TTS_WORKERS
        with mock.patch.dict(os.environ, {
                "IMAGEHUB_IDENTITY_KEY": IDENT_KEY,
                "KEEP_ME_TTS": "1"}, clear=False), \
                mock.patch.object(imagehub, "TTS_WORKERS",
                                  [{"port": 5599, "gpu": 0}]), \
                mock.patch.object(imagehub, "TTS_PY", "/bin/true"), \
                mock.patch.object(imagehub, "TTS_MODELS", {
                    "custom": self.tmp, "design": self.tmp,
                    "clone": self.tmp}), \
                mock.patch.object(imagehub, "_tts_json",
                                  lambda *a, **k: None), \
                mock.patch.object(imagehub, "_asr_gateway_unload",
                                  lambda: True), \
                mock.patch.object(imagehub, "_pid_on_port", lambda p: None), \
                mock.patch.object(imagehub.subprocess, "Popen",
                                  self._fake_popen), \
                mock.patch("builtins.open", mock.mock_open()):
            imagehub._tts["workers"].clear()
            try:
                imagehub._tts_start(timeout=0)
            finally:
                imagehub._tts["workers"].clear()
                imagehub.TTS_WORKERS = old_workers

        self.assertTrue(self.captured, "未走到 TTS Popen")
        env = self.captured[0]
        self.assertNotIn("IMAGEHUB_IDENTITY_KEY", env)
        self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), "0")
        self.assertEqual(env.get("KEEP_ME_TTS"), "1")

    def test_app_start_service_strips_identity_key(self):
        with mock.patch.dict(os.environ, {
                "IMAGEHUB_IDENTITY_KEY": IDENT_KEY,
                "KEEP_ME_IMG": "1"}, clear=False), \
                mock.patch.object(imagehub, "svc_alive", lambda k: False), \
                mock.patch.object(imagehub, "_svc_health_set",
                                  lambda *a, **k: None), \
                mock.patch.object(imagehub.subprocess, "Popen",
                                  self._fake_popen), \
                mock.patch("builtins.open", mock.mock_open()):
            with self.assertRaises(RuntimeError):
                imagehub.start_service("zimage", timeout=0)

        self.assertTrue(self.captured, "未走到 start_service Popen")
        env = self.captured[0]
        self.assertNotIn("IMAGEHUB_IDENTITY_KEY", env)
        self.assertIn("CUDA_VISIBLE_DEVICES", env)
        self.assertEqual(env.get("KEEP_ME_IMG"), "1")

    # ── TTS 网关 ──────────────────────────────────────────────────

    def test_tts_gateway_start_strips_identity_key(self):
        old = (dict(tg._procs), dict(tg._proc_gpus), dict(tg._draining))
        tg._procs.clear()
        tg._proc_gpus.clear()
        tg._draining.clear()
        try:
            with mock.patch.dict(os.environ, {
                    "IMAGEHUB_IDENTITY_KEY": IDENT_KEY,
                    "KEEP_ME_TTS_GW": "1"}, clear=False), \
                    mock.patch.object(tg, "_alive_port",
                                      lambda p, m=None: True), \
                    mock.patch.object(tg.subprocess, "Popen",
                                      self._fake_popen), \
                    mock.patch("builtins.open", mock.mock_open()):
                ok = tg._start("moss", {"port": 5920, "gpus": [0, 1]})
        finally:
            tg._procs.clear()
            tg._procs.update(old[0])
            tg._proc_gpus.clear()
            tg._proc_gpus.update(old[1])
            tg._draining.clear()
            tg._draining.update(old[2])

        self.assertTrue(ok)
        self.assertTrue(self.captured, "未走到 TTS 网关 Popen")
        env = self.captured[0]
        self.assertNotIn("IMAGEHUB_IDENTITY_KEY", env)
        self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), "0,1")
        self.assertEqual(env.get("KEEP_ME_TTS_GW"), "1")

    # ── ASR 网关 ──────────────────────────────────────────────────

    def test_asr_gateway_start_strips_identity_key(self):
        old = (dict(ag._procs), dict(ag._proc_gpus), dict(ag._draining))
        ag._procs.clear()
        ag._proc_gpus.clear()
        ag._draining.clear()
        try:
            with mock.patch.dict(os.environ, {
                    "IMAGEHUB_IDENTITY_KEY": IDENT_KEY,
                    "KEEP_ME_ASR_GW": "1"}, clear=False), \
                    mock.patch.object(ag, "_free_mem", lambda gpu: 1 << 30), \
                    mock.patch.object(ag, "_health",
                                      lambda port, m=None: {"ok": True}), \
                    mock.patch.object(ag.subprocess, "Popen",
                                      self._fake_popen), \
                    mock.patch("builtins.open", mock.mock_open()):
                ok = ag._start("paraformer-zh",
                               {"port": 5960, "gpus": [0]})
        finally:
            ag._procs.clear()
            ag._procs.update(old[0])
            ag._proc_gpus.clear()
            ag._proc_gpus.update(old[1])
            ag._draining.clear()
            ag._draining.update(old[2])

        self.assertTrue(ok)
        self.assertTrue(self.captured, "未走到 ASR 网关 Popen")
        env = self.captured[0]
        self.assertNotIn("IMAGEHUB_IDENTITY_KEY", env)
        self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), "0")
        self.assertEqual(env.get("KEEP_ME_ASR_GW"), "1")


if __name__ == "__main__":
    unittest.main()
