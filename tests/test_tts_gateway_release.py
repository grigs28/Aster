"""P1：tts_multi 全域释放的 hard/hold/unblock 契约。"""

import unittest
from unittest import mock

from tts_multi import gateway


class TTSGatewayReleaseTests(unittest.TestCase):
    def _run_unload(self, req):
        with mock.patch.dict(gateway.WORKERS, {"m": {}}, clear=True), \
                mock.patch.object(gateway, "_sched") as sched, \
                mock.patch.object(gateway, "_wait_idle", return_value=[]), \
                mock.patch.object(gateway, "_unload_model") as unload:
            result = gateway.unload(req)
        return result, sched, unload

    def test_default_unload_remains_soft_and_unblocks(self):
        result, sched, unload = self._run_unload({})
        self.assertTrue(result["ok"])
        unload.assert_called_once_with("m")
        sched.block.assert_called_once_with("m")
        sched.unblock.assert_called_once_with("m")

    def test_hard_hold_stops_workers_and_keeps_gate_blocked(self):
        result, sched, unload = self._run_unload({"hard": True, "hold": True})
        self.assertTrue(result["ok"])
        self.assertTrue(result["held"])
        unload.assert_called_once_with("m", hard=True)
        sched.block.assert_called_once_with("m")
        sched.unblock.assert_not_called()

    def test_explicit_unblock_releases_held_gate(self):
        with mock.patch.dict(gateway.WORKERS, {"m": {}}, clear=True), \
                mock.patch.object(gateway, "_sched") as sched:
            result = gateway.unblock_models()
        self.assertTrue(result["ok"])
        sched.unblock.assert_called_once_with("m")


if __name__ == "__main__":
    unittest.main()
