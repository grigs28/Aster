"""P1：TTS 共享租约的全域卸载确认与失败恢复。"""

import os
import tempfile
import threading
import time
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

    def test_last_user_schedules_single_background_release(self):
        with mock.patch.object(imagehub, "_tts_lease_start_release_retry") as start:
            imagehub._tts_lease_put("lease-t1:7")
        start.assert_called_once_with("lease-t1", 7)
        self.assertEqual(imagehub._TTS_LEASE["id"], "lease-t1")
        self.assertTrue(imagehub._TTS_LEASE["releasing"])
        self.assertEqual(imagehub._TTS_LEASE["release_token"], "lease-t1:7")

    def test_failed_attempt_retains_credentials(self):
        imagehub._TTS_LEASE.update(
            users=0, releasing=True, release_token="lease-t1:7")
        with mock.patch.object(
                imagehub, "_tts_release_domain_once",
                side_effect=RuntimeError("still busy")) as release:
            done = imagehub._tts_lease_release_current("lease-t1", 7)
        self.assertFalse(done)
        release.assert_called_once_with("lease-t1", 7)
        self.assertEqual(imagehub._TTS_LEASE["id"], "lease-t1")
        self.assertEqual(imagehub._TTS_LEASE["epoch"], 7)
        self.assertTrue(imagehub._TTS_LEASE["releasing"])
        self.assertEqual(imagehub._TTS_LEASE["release_token"], "lease-t1:7")

    def test_releasing_acquire_fails_fast_without_waiting(self):
        imagehub._TTS_LEASE.update(releasing=True, release_token="lease-t1:7")

        def unexpected_wait(*args, **kwargs):
            raise AssertionError("releasing 时不应等待租约")

        with mock.patch.object(imagehub, "_node_center_creds",
                               return_value=("https://center", "token")), \
                mock.patch.object(imagehub._TTS_LEASE_CV, "wait",
                                  side_effect=unexpected_wait):
            self.assertEqual(imagehub._tts_lease_acquire(wait_s=30), "")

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
                    mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                      return_value=True), \
                    mock.patch.object(imagehub, "_center_lease_post") as center:
                with self.assertRaises(RuntimeError):
                    imagehub._tts_release_domain_once("lease-t1", 7)
                gateway.assert_called_once_with("/api/queue", timeout=5)
                stop.assert_called_once_with()
                center.assert_not_called()

    def test_async_parent_between_items_allows_safe_release(self):
        with mock.patch.dict(imagehub._tts,
                             {"active": 0, "pending": 0, "state": "ready"},
                             clear=False), \
                mock.patch.object(imagehub, "_sched") as sched, \
                mock.patch.dict(imagehub._tts_synth_jobs,
                                {"job-r": {"status": "running", "items": [
                                    {"status": "ok"}, {"status": "queued"}]}},
                                clear=True):
            sched.snapshot.return_value = {"targets": {"tts": {"active": 0,
                                                                "waiting": 0}}}
            self.assertTrue(imagehub._tts_domain_idle_for_release())

    def test_async_running_item_blocks_release(self):
        with mock.patch.dict(imagehub._tts,
                             {"active": 0, "pending": 0, "state": "ready"},
                             clear=False), \
                mock.patch.object(imagehub, "_sched") as sched, \
                mock.patch.dict(imagehub._tts_synth_jobs,
                                {"job-r": {"status": "running", "items": [
                                    {"status": "running"}]}}, clear=True):
            sched.snapshot.return_value = {"targets": {"tts": {"active": 0,
                                                                "waiting": 0}}}
            self.assertFalse(imagehub._tts_domain_idle_for_release())

    def test_concurrent_release_attempts_unload_only_once(self):
        imagehub._TTS_LEASE.update(
            users=0, releasing=True, release_token="lease-t1:7")
        barrier = threading.Barrier(2)

        def release_once(*args):
            time.sleep(0.05)

        def run_release():
            barrier.wait(timeout=2)
            imagehub._tts_lease_release_current("lease-t1", 7)

        with mock.patch.object(imagehub, "_tts_release_domain_once",
                               side_effect=release_once) as release:
            threads = [threading.Thread(target=run_release) for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=2)
        self.assertTrue(all(not t.is_alive() for t in threads))
        release.assert_called_once_with("lease-t1", 7)
        self.assertEqual(imagehub._TTS_LEASE["id"], "")

    def test_stale_release_attempt_does_not_unload_new_lease(self):
        imagehub._TTS_LEASE.update(
            id="lease-new", epoch=8, releasing=False, release_token="")
        with mock.patch.object(imagehub.threading, "Thread") as thread:
            imagehub._tts_lease_start_release_retry("lease-t1", 7)
        thread.assert_not_called()
        self.assertEqual(imagehub._TTS_LEASE["id"], "lease-new")

    def test_port_probe_failure_is_not_confirmed_stopped(self):
        with mock.patch.dict(imagehub._tts, {"state": "stopped"}, clear=False), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  side_effect=OSError("ss unavailable")):
            self.assertFalse(imagehub._tts_local_workers_stopped())

    def test_busy_gateway_queue_never_unloads_or_releases(self):
        queue = {"targets": {"cosyvoice3": {"active": 1, "waiting": 0}},
                 "loading_total": 0}
        with mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                               return_value=True), \
                mock.patch.object(imagehub, "_tts_gateway_json",
                                  return_value=queue), \
                mock.patch.object(imagehub, "_tts_stop") as stop, \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=True), \
                mock.patch.object(imagehub, "_center_lease_post") as center:
            with self.assertRaises(RuntimeError):
                imagehub._tts_release_domain_once("lease-t1", 7)
        stop.assert_called_once_with()
        center.assert_not_called()

    def test_unload_must_confirm_gateway_and_local_workers_stopped(self):
        responses = [
            {"targets": {}, "loading_total": 0},
            {"ok": True, "skipped": [], "held": True},
            {"ok": True, "resident": None, "workers": {"cosyvoice3": 0},
             "loading_total": 0},
            {"ok": True},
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
        self.assertEqual(gateway.call_count, 4)
        gateway.assert_any_call(
            "/api/unload", method="POST", timeout=150,
            payload={"hard": True, "hold": True})
        gateway.assert_any_call("/api/unblock", method="POST", timeout=5)
        stop.assert_called_once_with()
        center.assert_called_once_with(
            "/api/cluster/lease/release",
            {"lease_id": "lease-t1", "epoch": 7, "domain": "TTS"},
            timeout=15)

    def test_already_released_404_is_safe_after_local_confirmation(self):
        responses = [
            {"targets": {}, "loading_total": 0},
            {"ok": True, "skipped": [], "held": True},
            {"ok": True, "resident": None, "workers": {"cosyvoice3": 0},
             "loading_total": 0},
            {"ok": True},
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
            {"ok": True, "skipped": [], "held": True},
            {"ok": True, "resident": "indextts2",
             "workers": {"indextts2": 1}, "loading_total": 0},
            {"ok": True},
        ]
        with mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                               return_value=True), \
                mock.patch.object(imagehub, "_tts_gateway_json",
                                  side_effect=responses), \
                mock.patch.object(imagehub, "_tts_stop"), \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=True), \
                mock.patch.object(imagehub, "_center_lease_post") as center:
            with self.assertRaises(RuntimeError):
                imagehub._tts_release_domain_once("lease-t1", 7)
        center.assert_not_called()


if __name__ == "__main__":
    unittest.main()
