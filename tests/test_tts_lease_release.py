"""P1：TTS 共享租约的全域卸载确认与失败恢复。"""

import os
import tempfile
import unittest
from unittest import mock
import urllib.error

TMP = tempfile.mkdtemp(prefix="imagehub-tts-release-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))

import app as imagehub  # noqa: E402


class TTSLeaseReleaseTests(unittest.TestCase):
    def setUp(self):
        self._role = mock.patch.object(imagehub, "APP_ROLE", "node")
        self._lease = mock.patch.dict(
            imagehub._TTS_LEASE,
            {"id": "lease-t1", "epoch": 7, "expires": 4102444800.0,
             "users": 1, "acquiring": False, "releasing": False,
             "release_token": ""}, clear=True)
        self._threads = mock.patch.dict(
            imagehub._TTS_LEASE_THREAD, {"t": None, "release": None}, clear=True)
        self._role.start()
        self._lease.start()
        self._threads.start()

    def tearDown(self):
        self._threads.stop()
        self._lease.stop()
        self._role.stop()

    def test_last_user_releases_only_after_domain_confirmation(self):
        with mock.patch.object(imagehub, "_tts_release_domain_once") as release:
            imagehub._tts_lease_put("lease-t1:7")
        release.assert_called_once_with("lease-t1", 7)
        self.assertEqual(imagehub._TTS_LEASE["id"], "")
        self.assertFalse(imagehub._TTS_LEASE["releasing"])
        self.assertEqual(imagehub._TTS_LEASE["release_token"], "")

    def test_failed_release_retains_credentials_and_schedules_retry(self):
        with mock.patch.object(
                imagehub, "_tts_release_domain_once",
                side_effect=RuntimeError("still busy")) as release, \
                mock.patch.object(
                    imagehub, "_tts_lease_start_release_retry") as retry:
            imagehub._tts_lease_put("lease-t1:7")
        release.assert_called_once_with("lease-t1", 7)
        retry.assert_called_once_with("lease-t1", 7)
        self.assertEqual(imagehub._TTS_LEASE["id"], "lease-t1")
        self.assertEqual(imagehub._TTS_LEASE["epoch"], 7)
        self.assertTrue(imagehub._TTS_LEASE["releasing"])
        self.assertEqual(imagehub._TTS_LEASE["release_token"], "lease-t1:7")

    def test_keepalive_404_uses_safe_release_without_forgetting_lease(self):
        error = urllib.error.HTTPError(
            "https://center", 404, "unknown", {}, None)
        with mock.patch.object(imagehub.time, "sleep", return_value=None), \
                mock.patch.object(imagehub, "_center_lease_post",
                                  side_effect=error), \
                mock.patch.object(imagehub, "_tts_release_domain_once",
                                  side_effect=RuntimeError("unload unknown")), \
                mock.patch.object(imagehub,
                                  "_tts_lease_start_release_retry") as retry:
            imagehub._tts_lease_keepalive()
        retry.assert_called_once_with("lease-t1", 7)
        self.assertEqual(imagehub._TTS_LEASE["id"], "lease-t1")
        self.assertTrue(imagehub._TTS_LEASE["releasing"])

    def test_retry_rechecks_and_clears_after_confirmed_release(self):
        imagehub._TTS_LEASE.update(
            users=0, releasing=True, release_token="lease-t1:7")
        with mock.patch.object(
                imagehub, "_tts_release_domain_once",
                side_effect=[RuntimeError("busy"), None]) as release, \
                mock.patch.object(imagehub.time, "sleep", return_value=None):
            imagehub._tts_lease_release_retry("lease-t1", 7)
        self.assertEqual(release.call_count, 2)
        self.assertEqual(imagehub._TTS_LEASE["id"], "")
        self.assertFalse(imagehub._TTS_LEASE["releasing"])

    def test_async_job_blocks_even_when_local_scheduler_is_idle(self):
        with mock.patch.dict(imagehub._tts,
                             {"active": 0, "pending": 0, "state": "ready"},
                             clear=False), \
                mock.patch.object(imagehub, "_sched") as sched, \
                mock.patch.dict(imagehub._tts_synth_jobs,
                                {"job-r": {"status": "running", "items": []}},
                                clear=True):
            sched.snapshot.return_value = {"targets": {"tts": {"active": 0,
                                                                "waiting": 0}}}
            self.assertFalse(imagehub._tts_domain_idle_for_release())

    def test_gateway_waiting_loading_and_invalid_counts_block(self):
        cases = [
            {"targets": {"m": {"active": 0, "waiting": 1}},
             "loading_total": 0},
            {"targets": {}, "loading_total": 1},
            {"targets": {}, "loading_total": "0"},
            {"targets": {"m": {"active": False, "waiting": 0}},
             "loading_total": 0},
            {"targets": {"m": {"active": 0.0, "waiting": 0}},
             "loading_total": 0},
        ]
        for queue in cases:
            with self.subTest(queue=queue), \
                    mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                                      return_value=True), \
                    mock.patch.object(imagehub, "_tts_gateway_json",
                                      return_value=queue) as gateway, \
                    mock.patch.object(imagehub, "_tts_stop") as stop, \
                    mock.patch.object(imagehub, "_center_lease_post") as center:
                with self.assertRaises(RuntimeError):
                    imagehub._tts_release_domain_once("lease-t1", 7)
                gateway.assert_called_once_with("/api/queue", timeout=5)
                stop.assert_not_called()
                center.assert_not_called()

    def test_busy_gateway_queue_never_unloads_or_releases(self):
        queue = {"targets": {"cosyvoice3": {"active": 1, "waiting": 0}},
                 "loading_total": 0}
        with mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                               return_value=True), \
                mock.patch.object(imagehub, "_tts_gateway_json",
                                  return_value=queue), \
                mock.patch.object(imagehub, "_tts_stop") as stop, \
                mock.patch.object(imagehub, "_center_lease_post") as center:
            with self.assertRaises(RuntimeError):
                imagehub._tts_release_domain_once("lease-t1", 7)
        stop.assert_not_called()
        center.assert_not_called()

    def test_unload_must_confirm_gateway_and_local_workers_stopped(self):
        responses = [
            {"targets": {}, "loading_total": 0},
            {"ok": True, "skipped": []},
            {"ok": True, "resident": None, "workers": {"cosyvoice3": 0},
             "loading_total": 0},
        ]
        with mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                               return_value=True), \
                mock.patch.object(imagehub, "_tts_gateway_json",
                                  side_effect=responses) as gateway, \
                mock.patch.object(imagehub, "_tts_stop") as stop, \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=True), \
                mock.patch.object(imagehub, "_center_lease_post") as center:
            imagehub._tts_release_domain_once("lease-t1", 7)
        self.assertEqual(gateway.call_count, 3)
        stop.assert_called_once_with()
        center.assert_called_once_with(
            "/api/cluster/lease/release",
            {"lease_id": "lease-t1", "epoch": 7, "domain": "TTS"},
            timeout=15)

    def test_already_released_404_is_safe_after_local_confirmation(self):
        responses = [
            {"targets": {}, "loading_total": 0},
            {"ok": True, "skipped": []},
            {"ok": True, "resident": None, "workers": {"cosyvoice3": 0},
             "loading_total": 0},
        ]
        error = urllib.error.HTTPError(
            "https://center", 404, "released", {}, None)
        with mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                               return_value=True), \
                mock.patch.object(imagehub, "_tts_gateway_json",
                                  side_effect=responses), \
                mock.patch.object(imagehub, "_tts_stop"), \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=True), \
                mock.patch.object(imagehub, "_center_lease_post",
                                  side_effect=error):
            imagehub._tts_release_domain_once("lease-t1", 7)

    def test_resident_after_unload_blocks_center_release(self):
        responses = [
            {"targets": {}, "loading_total": 0},
            {"ok": True, "skipped": []},
            {"ok": True, "resident": "indextts2",
             "workers": {"indextts2": 1}, "loading_total": 0},
        ]
        with mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                               return_value=True), \
                mock.patch.object(imagehub, "_tts_gateway_json",
                                  side_effect=responses), \
                mock.patch.object(imagehub, "_tts_stop"), \
                mock.patch.object(imagehub, "_center_lease_post") as center:
            with self.assertRaises(RuntimeError):
                imagehub._tts_release_domain_once("lease-t1", 7)
        center.assert_not_called()


if __name__ == "__main__":
    unittest.main()
