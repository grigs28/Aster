"""P1 TTS 安全释放 v2：租约 users、撤销与后台 single-flight。"""

import os
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error

TMP = tempfile.mkdtemp(prefix="imagehub-tts-lease-v2-")
os.environ.setdefault("IMAGEHUB_DB", os.path.join(TMP, "imagehub.db"))
os.environ.setdefault("IMAGEHUB_OUTPUT", os.path.join(TMP, "output"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))

import app as imagehub  # noqa: E402


def _gateway_release_ok(path, **kwargs):
    if path == "/api/queue":
        return {"targets": {}, "loading_total": 0}
    if path == "/api/unload":
        token = kwargs["payload"]["hold_token"]
        return {"ok": True, "hold": True, "blocked": True,
                "hold_token": token, "skipped": []}
    if path == "/health":
        return {"ok": True, "resident": None,
                "workers": {"qwen3-tts": 0}, "loading_total": 0}
    if path == "/api/unblock":
        return {"ok": True}
    raise AssertionError(path)


class TTSLeaseV2Tests(unittest.TestCase):
    def setUp(self):
        self._role = mock.patch.object(imagehub, "APP_ROLE", "node")
        self._lease = mock.patch.dict(
            imagehub._TTS_LEASE,
            {"id": "lease-old", "epoch": 7, "expires": 4102444800.0,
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

    def test_revocation_with_users_does_not_stop_or_release(self):
        error = urllib.error.HTTPError(
            "https://center", 404, "unknown", {}, None)
        with mock.patch.object(imagehub.time, "sleep", return_value=None), \
                mock.patch.object(imagehub, "_center_lease_post",
                                  side_effect=error), \
                mock.patch.object(imagehub, "_tts_stop") as stop, \
                mock.patch.object(imagehub,
                                  "_tts_lease_start_release_retry") as start:
            imagehub._tts_lease_keepalive()
        self.assertEqual(imagehub._TTS_LEASE["users"], 1)
        self.assertEqual(imagehub._TTS_LEASE["id"], "lease-old")
        self.assertTrue(imagehub._TTS_LEASE["releasing"])
        stop.assert_not_called()
        start.assert_not_called()

    def test_put_decrements_users_even_while_releasing(self):
        imagehub._TTS_LEASE.update(
            users=2, releasing=True, release_token="lease-old:7")
        with mock.patch.object(imagehub,
                               "_tts_lease_start_release_retry") as start:
            imagehub._tts_lease_put("lease-old:7")
            self.assertEqual(imagehub._TTS_LEASE["users"], 1)
            start.assert_not_called()
            imagehub._tts_lease_put("lease-old:7")
        self.assertEqual(imagehub._TTS_LEASE["users"], 0)
        start.assert_called_once_with("lease-old", 7)

    def test_last_put_only_schedules_background_release(self):
        with mock.patch.object(imagehub, "_tts_stop") as stop, \
                mock.patch.object(imagehub,
                                  "_tts_lease_start_release_retry") as start:
            imagehub._tts_lease_put("lease-old:7")
        self.assertTrue(imagehub._TTS_LEASE["releasing"])
        self.assertEqual(imagehub._TTS_LEASE["release_token"], "lease-old:7")
        start.assert_called_once_with("lease-old", 7)
        stop.assert_not_called()

    def test_releasing_acquire_waits_then_uses_new_generation(self):
        imagehub._TTS_LEASE.update(releasing=True, release_token="lease-old:7")

        def install_new(*_args):
            imagehub._TTS_LEASE.update(
                id="lease-new", epoch=8, expires=4102444800.0,
                users=0, releasing=False, release_token="")

        with mock.patch.object(imagehub, "_node_center_creds",
                               return_value=("https://center", "token")), \
                mock.patch.object(imagehub._TTS_LEASE_CV, "wait",
                                  side_effect=install_new):
            token = imagehub._tts_lease_acquire(wait_s=30)
        self.assertEqual(token, "lease-new:8")
        self.assertEqual(imagehub._TTS_LEASE["users"], 1)
    def test_failed_release_retries_and_clears_only_after_success(self):
        imagehub._TTS_LEASE.update(
            users=0, releasing=True, release_token="lease-old:7")
        with mock.patch.object(
                imagehub, "_tts_release_domain_once",
                side_effect=[RuntimeError("busy"), None]) as release, \
                mock.patch.object(imagehub.time, "sleep", return_value=None):
            imagehub._tts_lease_release_retry("lease-old", 7)
        self.assertEqual(release.call_count, 2)
        self.assertEqual(imagehub._TTS_LEASE["id"], "")
        self.assertFalse(imagehub._TTS_LEASE["releasing"])

    def test_concurrent_release_current_unloads_only_once(self):
        imagehub._TTS_LEASE.update(
            users=0, releasing=True, release_token="lease-old:7")
        barrier = threading.Barrier(2)

        def run_release():
            barrier.wait(timeout=2)
            imagehub._tts_lease_release_current("lease-old", 7)

        with mock.patch.object(imagehub, "_tts_release_domain_once",
                               side_effect=lambda *a: time.sleep(0.05)) as release:
            threads = [threading.Thread(target=run_release) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=2)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        release.assert_called_once_with("lease-old", 7)

    def test_async_worker_two_items_can_release_between_items(self):
        imagehub._TTS_LEASE.update(
            id="", epoch=0, expires=0.0, users=0,
            releasing=False, release_token="")
        job = {"id": "job-two", "status": "queued", "created": time.time(),
               "created_mono": time.monotonic(), "owner": "u:test",
               "kind": "compare", "grp": "g1", "text": "hello",
               "language": "Chinese",
               "items": [{"model": "qwen3-tts", "status": "queued"},
                         {"model": "qwen3-tts", "status": "queued"}]}
        tokens = []
        released = []
        sequence = iter((1, 2))

        def center_post(path, payload, timeout=15):
            if path.endswith("/acquire"):
                epoch = next(sequence)
                return {"lease_id": f"lease-{epoch}", "epoch": epoch,
                        "expires_at": time.time() + 1800}
            if path.endswith("/release"):
                released.append(payload["lease_id"])
                return {"ok": True}
            raise AssertionError(path)

        def generate_item(_kind, _job, _item):
            token = imagehub._tts_lease_acquire(wait_s=30)
            self.assertTrue(token)
            tokens.append(token)
            try:
                return b"RIFFwav", "custom", "speaker", "label"
            finally:
                imagehub._tts_lease_put(token)

        with mock.patch.dict(imagehub._tts_synth_jobs, {"job-two": job},
                             clear=True), \
                mock.patch.object(imagehub, "_node_center_creds",
                                  return_value=("https://center", "token")), \
                mock.patch.object(imagehub, "_tts_model_enabled",
                                  return_value=True), \
                mock.patch.object(imagehub, "_center_lease_post",
                                  side_effect=center_post), \
                mock.patch.object(imagehub, "_tts_stop", return_value=None), \
                mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                                  return_value=True), \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=True), \
                mock.patch.object(imagehub, "_tts_gateway_json",
                                  side_effect=_gateway_release_ok), \
                mock.patch.object(imagehub, "_tts_job_item",
                                  side_effect=generate_item), \
                mock.patch.object(imagehub, "_tts_save_result",
                                  return_value=("audio-id", "file.wav")), \
                mock.patch.object(imagehub, "_wav_duration_bytes",
                                  return_value=0.0):
            imagehub._tts_synth_worker("job-two")
            deadline = time.monotonic() + 2
            while len(released) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertEqual([item["status"] for item in job["items"]],
                         ["ok", "ok"])
        self.assertEqual(tokens, ["lease-1:1", "lease-2:2"])
        self.assertEqual(released, ["lease-1", "lease-2"])
    def test_release_404_is_idempotent_after_local_stop(self):
        error = urllib.error.HTTPError(
            "https://center", 404, "released", {}, None)
        with mock.patch.object(imagehub, "_tts_stop") as stop, \
                mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                                  return_value=True), \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=True), \
                mock.patch.object(imagehub, "_tts_gateway_json",
                                  side_effect=_gateway_release_ok), \
                mock.patch.object(imagehub, "_center_lease_post",
                                  side_effect=error):
            imagehub._tts_release_domain_once("lease-old", 7)
        stop.assert_called_once_with()

    def test_lost_release_response_then_404_finishes(self):
        imagehub._TTS_LEASE.update(
            users=0, releasing=True, release_token="lease-old:7")
        lost = ConnectionError("response lost")
        gone = urllib.error.HTTPError(
            "https://center", 404, "released", {}, None)
        with mock.patch.object(imagehub, "_tts_stop"), \
                mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                                  return_value=True), \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=True), \
                mock.patch.object(imagehub, "_tts_gateway_json",
                                  side_effect=_gateway_release_ok), \
                mock.patch.object(imagehub, "_center_lease_post",
                                  side_effect=[lost, gone]) as center, \
                mock.patch.object(imagehub.time, "sleep", return_value=None):
            imagehub._tts_lease_release_retry("lease-old", 7)
        self.assertEqual(center.call_count, 2)
        self.assertEqual(imagehub._TTS_LEASE["id"], "")
        self.assertFalse(imagehub._TTS_LEASE["releasing"])
    def test_late_grant_after_revocation_is_released_not_installed(self):
        imagehub._TTS_LEASE.update(
            id="", epoch=0, expires=0.0, users=0,
            releasing=False, release_token="")
        released = []
        revoked = []
        real_time = time.time

        def fake_time():
            return 4102444800.0 if revoked else real_time()

        def center_post(path, payload, timeout=15):
            if path.endswith("/acquire"):
                with imagehub._TTS_LEASE_CV:
                    imagehub._TTS_LEASE.update(
                        releasing=True, release_token="lease-old:7")
                revoked.append(True)
                return {"lease_id": "lease-late", "epoch": 9,
                        "expires_at": time.time() + 1800}
            if path.endswith("/release"):
                released.append(payload["lease_id"])
                return {"ok": True}
            raise AssertionError(path)

        with mock.patch.object(imagehub, "_node_center_creds",
                               return_value=("https://center", "token")), \
                mock.patch.object(imagehub, "_center_lease_post",
                                  side_effect=center_post), \
                mock.patch.object(imagehub.time, "time", side_effect=fake_time):
            token = imagehub._tts_lease_acquire(wait_s=30)
        self.assertEqual(token, "")
        self.assertEqual(released, ["lease-late"])
        self.assertEqual(imagehub._TTS_LEASE["id"], "")

    def test_sync_group_two_items_can_release_between_items(self):
        imagehub._TTS_LEASE.update(
            id="", epoch=0, expires=0.0, users=0,
            releasing=False, release_token="")
        req = imagehub.TTSSynthReq(
            text="hello", language="Chinese",
            items=[imagehub.TTSSynthItem(model="qwen3-tts"),
                   imagehub.TTSSynthItem(model="qwen3-tts")])
        tokens = []
        released = []
        sequence = iter((1, 2))

        def center_post(path, payload, timeout=15):
            if path.endswith("/acquire"):
                epoch = next(sequence)
                return {"lease_id": f"lease-{epoch}", "epoch": epoch,
                        "expires_at": time.time() + 1800}
            if path.endswith("/release"):
                released.append(payload["lease_id"])
                return {"ok": True}
            raise AssertionError(path)

        def synth_item(item, _text, _language):
            token = imagehub._tts_lease_acquire(wait_s=30)
            self.assertTrue(token)
            tokens.append(token)
            try:
                return b"RIFFwav", "custom", "speaker", "label"
            finally:
                imagehub._tts_lease_put(token)

        request = mock.Mock()
        request.session = {"user": {"username": "test"}}
        with mock.patch.object(imagehub, "_tts_model_enabled",
                               return_value=True), \
                mock.patch.object(imagehub, "_node_center_creds",
                               return_value=("https://center", "token")), \
                mock.patch.object(imagehub, "_center_lease_post",
                                  side_effect=center_post), \
                mock.patch.object(imagehub, "_tts_stop", return_value=None), \
                mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                                  return_value=True), \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=True), \
                mock.patch.object(imagehub, "_tts_gateway_json",
                                  side_effect=_gateway_release_ok), \
                mock.patch.object(imagehub, "_tts_synth_item",
                                  side_effect=synth_item), \
                mock.patch.object(imagehub, "_tts_save_result",
                                  return_value=("audio-id", "file.wav")), \
                mock.patch.object(imagehub, "_wav_duration_bytes",
                                  return_value=0.0):
            out = imagehub.api_tts_synth_group(req, request)
            deadline = time.monotonic() + 2
            while len(released) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertEqual(tokens, ["lease-1:1", "lease-2:2"])
        self.assertEqual(released, ["lease-1", "lease-2"])
        self.assertTrue(all("error" not in item for item in out["items"]))
    def test_hard_hold_release_uses_same_token_and_unblocks(self):
        imagehub._TTS_LEASE.update(
            users=0, releasing=True, release_token="lease-old:7")
        responses = [
            {"targets": {}, "loading_total": 0},
            {"ok": True, "resident": None, "workers": {"qwen3-tts": 0},
             "loading_total": 0},
            {"ok": True},
        ]
        seen = []

        def gateway(path, **kwargs):
            seen.append((path, kwargs))
            if path == "/api/unload":
                payload = kwargs["payload"]
                return {"ok": True, "hold": True, "blocked": True,
                        "hold_token": payload["hold_token"], "skipped": []}
            return responses.pop(0)

        with mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                               return_value=True), \
                mock.patch.object(imagehub, "_tts_gateway_json",
                                  side_effect=gateway), \
                mock.patch.object(imagehub, "_tts_stop"), \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=True), \
                mock.patch.object(imagehub, "_center_lease_post") as center:
            imagehub._tts_release_domain_once("lease-old", 7)
        unload = next(kwargs for path, kwargs in seen if path == "/api/unload")
        unblock = next(kwargs for path, kwargs in seen if path == "/api/unblock")
        self.assertTrue(unload["payload"]["hard"])
        self.assertEqual(unload["timeout"], 1800)
        self.assertTrue(unload["payload"]["hold_token"])
        self.assertEqual(unload["payload"]["operation_id"],
                         unload["payload"]["hold_token"])
        self.assertEqual(unblock["payload"]["hold_token"],
                         unload["payload"]["hold_token"])
        center.assert_called_once()

    def test_lost_hold_response_retries_with_same_token(self):
        imagehub._TTS_LEASE.update(
            users=0, releasing=True, release_token="lease-old:7")
        hold_tokens = []
        unload_calls = 0

        def gateway(path, **kwargs):
            nonlocal unload_calls
            if path == "/api/queue":
                return {"targets": {}, "loading_total": 0}
            if path == "/health":
                return {"ok": True, "resident": None,
                        "workers": {"qwen3-tts": 0}, "loading_total": 0}
            if path == "/api/unblock":
                return {"ok": True}
            if path == "/api/unload":
                unload_calls += 1
                token = kwargs["payload"]["hold_token"]
                hold_tokens.append(token)
                if unload_calls == 1:
                    raise ConnectionError("hold response lost")
                return {"ok": True, "hold": True, "blocked": True,
                        "hold_token": token, "skipped": []}
            raise AssertionError(path)

        with mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                               return_value=True), \
                mock.patch.object(imagehub, "_tts_gateway_json",
                                  side_effect=gateway), \
                mock.patch.object(imagehub, "_tts_stop"), \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=True), \
                mock.patch.object(imagehub, "_center_lease_post",
                                  return_value={"ok": True}), \
                mock.patch.object(imagehub.time, "sleep", return_value=None):
            imagehub._tts_lease_release_retry("lease-old", 7)
        self.assertEqual(len(hold_tokens), 2)
        self.assertEqual(hold_tokens[0], hold_tokens[1])
        self.assertEqual(imagehub._TTS_LEASE["id"], "")

    def test_gateway_health_failure_never_releases_center(self):
        imagehub._TTS_LEASE.update(
            users=0, releasing=True, release_token="lease-old:7")
        responses = iter([
            {"targets": {}, "loading_total": 0},
            {"ok": True, "resident": "cosyvoice3",
             "workers": {"cosyvoice3": 1}, "loading_total": 0},
            {"ok": True},
        ])

        seen = []

        def gateway(path, **kwargs):
            seen.append(path)
            if path == "/api/unload":
                return {"ok": True, "hold": True, "blocked": True,
                        "hold_token": kwargs["payload"]["hold_token"],
                        "skipped": []}
            return next(responses)

        with mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                               return_value=True), \
                mock.patch.object(imagehub, "_tts_gateway_json",
                                  side_effect=gateway), \
                mock.patch.object(imagehub, "_tts_stop"), \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=True), \
                mock.patch.object(imagehub, "_center_lease_post") as center:
            with self.assertRaises(RuntimeError):
                imagehub._tts_release_domain_once("lease-old", 7)
        center.assert_not_called()
        self.assertNotIn("/api/unblock", seen)

    def test_port_probe_failure_is_not_confirmed_stopped(self):
        with mock.patch.dict(imagehub._tts, {"state": "stopped"}, clear=False), \
                mock.patch.object(imagehub, "_tts_worker",
                                  return_value={"state": "stopped",
                                                "proc": None}), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  side_effect=OSError("ss unavailable")):
            self.assertFalse(imagehub._tts_local_workers_stopped())
    def test_lost_unblock_response_retries_only_unblock(self):
        imagehub._TTS_LEASE.update(
            users=0, releasing=True, release_token="lease-old:7")
        paths = []
        unblock_calls = 0

        def gateway(path, **kwargs):
            nonlocal unblock_calls
            paths.append(path)
            if path == "/api/unblock":
                unblock_calls += 1
                if unblock_calls == 1:
                    raise ConnectionError("unblock response lost")
                return {"ok": True}
            return _gateway_release_ok(path, **kwargs)

        with mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                               return_value=True), \
                mock.patch.object(imagehub, "_tts_gateway_json",
                                  side_effect=gateway), \
                mock.patch.object(imagehub, "_tts_stop"), \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=True), \
                mock.patch.object(imagehub, "_center_lease_post",
                                  return_value={"ok": True}) as center, \
                mock.patch.object(imagehub.time, "sleep", return_value=None):
            imagehub._tts_lease_release_retry("lease-old", 7)
        self.assertEqual(center.call_count, 1)
        self.assertEqual(paths, ["/api/queue", "/api/unload", "/health",
                                 "/api/unblock", "/api/unblock"])
        self.assertEqual(imagehub._TTS_LEASE["id"], "")


if __name__ == "__main__":
    unittest.main()
