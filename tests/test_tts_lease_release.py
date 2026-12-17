"""P1 TTS 安全释放 v2：租约 users、撤销与后台 single-flight。"""

import os
import sys
import tempfile
import threading
import time
import unittest
import subprocess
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
                "hold_token": token, "generation": 1, "skipped": []}
    if path == "/health":
        return {"ok": True, "resident": None,
                "workers": {"qwen3-tts": 0}, "loading_total": 0,
                "hard_release_budget_s": 120,
                "hold_state": "held", "hold_generation": 1,
                "blocked": {"qwen3-tts": True}}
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

    def test_center_import_without_tts_multi_package(self):
        """50 不部署节点 TTS 包，中心仍必须可导入；节点安全工具只能可空降级。"""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        code = r'''
import builtins
import sys
real_import = builtins.__import__
def block_tts(name, *args, **kwargs):
    if isinstance(name, str) and (name == "tts_multi" or name.startswith("tts_multi.")):
        raise ModuleNotFoundError("tts_multi intentionally unavailable")
    return real_import(name, *args, **kwargs)
builtins.__import__ = block_tts
sys.path.insert(0, sys.argv[1])
import app
assert app.safe_kill is None
'''
        env = dict(os.environ, IMAGEHUB_DB=os.path.join(TMP, "center-import.db"))
        result = subprocess.run([sys.executable, "-c", code, root], cwd=root,
                                env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0,
                         msg=(result.stdout + result.stderr)[-2000:])

    def test_same_generation_regrant_accumulates_users_and_pairs_puts(self):
        imagehub._TTS_LEASE.update(users=2, expires=1.0)

        def center_post(path, payload, timeout=15):
            self.assertTrue(path.endswith("/acquire"))
            return {"lease_id": "lease-old", "epoch": 7,
                    "expires_at": 4102444900.0}

        with mock.patch.object(imagehub, "_node_center_creds",
                               return_value=("https://center", "token")), \
                mock.patch.object(imagehub, "_center_lease_post",
                                  side_effect=center_post), \
                mock.patch.object(imagehub,
                                  "_tts_lease_start_renewer_locked"):
            token = imagehub._tts_lease_acquire(wait_s=30)
        self.assertEqual(token, "lease-old:7")
        self.assertEqual(imagehub._TTS_LEASE["users"], 3)
        self.assertEqual(imagehub._TTS_LEASE["expires"], 4102444900.0)

        with mock.patch.object(imagehub,
                               "_tts_lease_start_release_retry") as start:
            imagehub._tts_lease_put("lease-old:7")
            self.assertEqual(imagehub._TTS_LEASE["users"], 2)
            start.assert_not_called()
            imagehub._tts_lease_put("lease-old:7")
            self.assertEqual(imagehub._TTS_LEASE["users"], 1)
            start.assert_not_called()
            imagehub._tts_lease_put("lease-old:7")
        self.assertEqual(imagehub._TTS_LEASE["users"], 0)
        start.assert_called_once_with("lease-old", 7)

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
    def _check_late_grant_retry_finishes(self, retry_result):
        imagehub._TTS_LEASE.update(
            id="", epoch=0, expires=0.0, users=0,
            releasing=False, release_token="lease-old:7")
        released = []
        revoked = []
        real_time = time.time
        retry_thread = mock.Mock()
        retry_thread.is_alive.return_value = False

        def fake_time():
            return 4102444800.0 if revoked else real_time()

        def center_post(path, payload, timeout=15):
            if path.endswith("/acquire"):
                revoked.append(True)
                with imagehub._TTS_LEASE_CV:
                    imagehub._TTS_LEASE.update(
                        releasing=True, release_token="lease-old:7")
                return {"lease_id": "lease-late", "epoch": 9,
                        "expires_at": real_time() + 1800}
            if path.endswith("/release"):
                released.append((payload["lease_id"], payload["epoch"]))
                if len(released) == 1:
                    raise ConnectionError("response lost")
                if isinstance(retry_result, Exception):
                    raise retry_result
                return retry_result
            raise AssertionError(path)

        with mock.patch.object(imagehub, "_node_center_creds",
                               return_value=("https://center", "token")), \
                mock.patch.object(imagehub, "_center_lease_post",
                                  side_effect=center_post), \
                mock.patch.object(imagehub,
                                  "_tts_lease_start_renewer_locked"), \
                mock.patch.object(imagehub.threading, "Thread",
                                  return_value=retry_thread) as thread_cls, \
                mock.patch.object(imagehub.time, "time", side_effect=fake_time):
            token = imagehub._tts_lease_acquire(wait_s=30)
            self.assertEqual(token, "")
            self.assertEqual(released, [("lease-late", 9)])
            self.assertEqual(imagehub._TTS_LEASE["release_token"],
                             "lease-old:7")
            self.assertEqual(imagehub._TTS_LEASE.get("late_releases"),
                             {"lease-late:9": ("lease-late", 9)})
            retry_thread.start.assert_called_once_with()
            retry_target = thread_cls.call_args.kwargs["target"]
            with mock.patch.object(imagehub.time, "sleep", return_value=None):
                retry_target()

        self.assertEqual(released, [("lease-late", 9), ("lease-late", 9)])
        self.assertEqual(imagehub._TTS_LEASE.get("late_releases"), {})
        self.assertEqual(imagehub._TTS_LEASE["release_token"], "lease-old:7")

    def test_late_grant_connection_error_retries_after_acquire_timeout(self):
        self._check_late_grant_retry_finishes({"ok": True})

    def test_late_grant_retry_treats_404_as_success(self):
        self._check_late_grant_retry_finishes(urllib.error.HTTPError(
            "https://center", 404, "released", {}, None))

    def test_pending_late_grant_is_never_reinstalled_before_release(self):
        imagehub._TTS_LEASE.update(
            id="", epoch=0, expires=0.0, users=0,
            releasing=False, release_token="",
            late_releases={"lease-late:9": ("lease-late", 9)})
        grants = iter([
            {"lease_id": "lease-late", "epoch": 9,
             "expires_at": 4102444900.0},
            {"lease_id": "lease-new", "epoch": 10,
             "expires_at": 4102444900.0},
        ])
        released = []
        retry_thread = mock.Mock()
        retry_thread.is_alive.return_value = False

        def center_post(path, payload, timeout=15):
            if path.endswith("/acquire"):
                return next(grants)
            if path.endswith("/release"):
                released.append((payload["lease_id"], payload["epoch"]))
                return {"ok": True}
            raise AssertionError(path)

        def run_pending_retry(_seconds):
            self.assertNotEqual(imagehub._TTS_LEASE["id"], "lease-late")
            self.assertEqual(imagehub._TTS_LEASE["users"], 0)
            retry_thread.start.assert_called_once_with()
            thread_cls.call_args.kwargs["target"]()

        with mock.patch.object(imagehub, "_node_center_creds",
                               return_value=("https://center", "token")), \
                mock.patch.object(imagehub, "_center_lease_post",
                                  side_effect=center_post), \
                mock.patch.object(imagehub,
                                  "_tts_lease_start_renewer_locked"), \
                mock.patch.object(imagehub.threading, "Thread",
                                  return_value=retry_thread) as thread_cls, \
                mock.patch.object(imagehub.time, "sleep",
                                  side_effect=run_pending_retry):
            token = imagehub._tts_lease_acquire(wait_s=30)
        self.assertEqual(token, "lease-new:10")
        self.assertEqual(released, [("lease-late", 9)])
        self.assertEqual(imagehub._TTS_LEASE["users"], 1)
        self.assertEqual(imagehub._TTS_LEASE.get("late_releases"), {})

    def test_late_retry_rechecks_installed_generation_before_network(self):
        imagehub._TTS_LEASE.update(
            id="lease-late", epoch=9, expires=4102444900.0, users=1,
            releasing=False, release_token="",
            late_releases={"lease-late:9": ("lease-late", 9)})
        release_snapshots = []

        def center_post(path, payload, timeout=15):
            self.assertTrue(path.endswith("/release"))
            release_snapshots.append((imagehub._TTS_LEASE["id"],
                                      imagehub._TTS_LEASE["users"]))
            return {"ok": True}

        def retire_current(_seconds):
            imagehub._TTS_LEASE.update(
                id="", epoch=0, expires=0.0, users=0,
                releasing=False, release_token="")

        with mock.patch.object(imagehub, "_center_lease_post",
                               side_effect=center_post), \
                mock.patch.object(imagehub.time, "sleep",
                                  side_effect=retire_current):
            imagehub._tts_late_release_retry()
        self.assertEqual(release_snapshots, [("", 0)])
        self.assertEqual(imagehub._TTS_LEASE.get("late_releases"), {})

    def test_first_sync_release_marks_pending_before_network_race(self):
        imagehub._TTS_LEASE.update(
            id="", epoch=0, expires=0.0, users=0,
            releasing=False, release_token="", late_releases={})
        release_entered = threading.Event()
        allow_release = threading.Event()
        second_grant = threading.Event()
        third_acquire = threading.Event()
        release_done = threading.Event()
        a_done = threading.Event()
        b_done = threading.Event()
        real_time = time.time
        acquire_count = 0
        count_lock = threading.Lock()
        release_calls = []
        tokens = {}

        def fake_time():
            if (threading.current_thread().name == "lease-a"
                    and release_entered.is_set()):
                return 4102444800.0
            return real_time()

        def center_post(path, payload, timeout=15):
            nonlocal acquire_count
            if path.endswith("/acquire"):
                with count_lock:
                    acquire_count += 1
                    current = acquire_count
                if current == 1:
                    with imagehub._TTS_LEASE_CV:
                        imagehub._TTS_LEASE.update(
                            releasing=True, release_token="lease-old:7")
                    return {"lease_id": "lease-late", "epoch": 9,
                            "expires_at": 4102444900.0}
                if current == 2:
                    second_grant.set()
                    return {"lease_id": "lease-late", "epoch": 9,
                            "expires_at": 4102444900.0}
                third_acquire.set()
                release_done.wait(timeout=2)
                return {"lease_id": "lease-new", "epoch": 10,
                        "expires_at": 4102444900.0}
            if path.endswith("/release"):
                release_calls.append((payload["lease_id"], payload["epoch"]))
                release_entered.set()
                allow_release.wait(timeout=2)
                return {"ok": True}
            raise AssertionError(path)

        def run_acquire(name):
            try:
                tokens[name] = imagehub._tts_lease_acquire(wait_s=30)
            finally:
                (a_done if name == "a" else b_done).set()

        with mock.patch.object(imagehub, "_node_center_creds",
                               return_value=("https://center", "token")), \
                mock.patch.object(imagehub, "_center_lease_post",
                                  side_effect=center_post), \
                mock.patch.object(imagehub,
                                  "_tts_lease_start_renewer_locked"), \
                mock.patch.object(imagehub,
                                  "_tts_late_release_start_retry"), \
                mock.patch.object(imagehub.time, "time", side_effect=fake_time), \
                mock.patch.object(imagehub.time, "sleep", return_value=None):
            thread_a = threading.Thread(target=run_acquire, args=("a",),
                                        name="lease-a")
            thread_b = threading.Thread(target=run_acquire, args=("b",),
                                        name="lease-b")
            try:
                thread_a.start()
                self.assertTrue(release_entered.wait(timeout=2))
                with imagehub._TTS_LEASE_CV:
                    imagehub._TTS_LEASE.update(
                        releasing=False, release_token="")
                    imagehub._TTS_LEASE_CV.notify_all()
                thread_b.start()
                self.assertTrue(second_grant.wait(timeout=2))
                third_acquire.wait(timeout=0.2)
                self.assertIn(
                    "lease-late:9",
                    imagehub._TTS_LEASE.get("late_releases", {}))
                self.assertNotEqual(imagehub._TTS_LEASE["id"], "lease-late")
                self.assertEqual(imagehub._TTS_LEASE["users"], 0)
            finally:
                allow_release.set()
                release_done.set()
                thread_a.join(timeout=2)
                thread_b.join(timeout=2)
        self.assertFalse(thread_a.is_alive())
        self.assertFalse(thread_b.is_alive())
        self.assertEqual(tokens, {"a": "", "b": "lease-new:10"})
        self.assertEqual(release_calls, [("lease-late", 9)])
        self.assertEqual(imagehub._TTS_LEASE.get("late_releases"), {})
        self.assertEqual(imagehub._TTS_LEASE["users"], 1)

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

        def synth_item(item, _text, _language, **kwargs):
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
    def test_hard_unload_timeout_covers_gateway_budget(self):
        imagehub._TTS_LEASE.update(
            users=0, releasing=True, release_token="lease-old:7")
        seen = []
        unloaded = []

        def gateway(path, **kwargs):
            seen.append(path)
            if path == "/health" and not unloaded:
                return {"hard_release_budget_s": 2400}
            if path == "/api/unload":
                unloaded.append(kwargs)
            return _gateway_release_ok(path, **kwargs)

        with mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                               return_value=True), \
                mock.patch.object(imagehub, "_tts_gateway_json",
                                  side_effect=gateway), \
                mock.patch.object(imagehub, "_tts_stop"), \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=True), \
                mock.patch.object(imagehub, "_center_lease_post",
                                  return_value={"ok": True}):
            imagehub._tts_release_domain_once("lease-old", 7)
        self.assertEqual(seen[:3], ["/api/queue", "/health", "/api/unload"])
        self.assertEqual(unloaded[0]["timeout"], 2460)

    def test_missing_or_invalid_hard_budget_blocks_unload(self):
        cases = [None, True, 1.5, "2400", 0, -1, 86341]
        for budget in cases:
            with self.subTest(budget=budget):
                imagehub._TTS_LEASE.update(
                    users=0, releasing=True, release_token="lease-old:7")
                seen = []
                health = {} if budget is None else {
                    "hard_release_budget_s": budget}

                def gateway(path, **kwargs):
                    seen.append(path)
                    if path == "/api/queue":
                        return {"targets": {}, "loading_total": 0}
                    if path == "/health":
                        return health
                    if path == "/api/unload":
                        return {"ok": True, "hold": True, "blocked": True,
                                "hold_token": kwargs["payload"]["hold_token"],
                                "generation": 1, "skipped": []}
                    raise AssertionError(path)

                with mock.patch.object(imagehub, "_tts_domain_idle_for_release",
                                       return_value=True), \
                        mock.patch.object(imagehub, "_tts_gateway_json",
                                          side_effect=gateway), \
                        mock.patch.object(imagehub, "_tts_stop"), \
                        mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                          return_value=True), \
                        mock.patch.object(imagehub,
                                          "_center_lease_post") as center:
                    with self.assertRaises(RuntimeError):
                        imagehub._tts_release_domain_once("lease-old", 7)
                self.assertEqual(seen, ["/api/queue", "/health"])
                center.assert_not_called()

    def test_hard_hold_release_uses_same_token_and_unblocks(self):
        imagehub._TTS_LEASE.update(
            users=0, releasing=True, release_token="lease-old:7")
        responses = [
            {"targets": {}, "loading_total": 0},
            {"ok": True, "resident": None, "workers": {"qwen3-tts": 0},
             "loading_total": 0, "hard_release_budget_s": 120,
             "hold_state": "held",
             "hold_generation": 11, "blocked": {"qwen3-tts": True}},
            {"ok": True, "resident": None, "workers": {"qwen3-tts": 0},
             "loading_total": 0, "hard_release_budget_s": 120,
             "hold_state": "held",
             "hold_generation": 11, "blocked": {"qwen3-tts": True}},
            {"ok": True},
        ]
        seen = []

        def gateway(path, **kwargs):
            seen.append((path, kwargs))
            if path == "/api/unload":
                payload = kwargs["payload"]
                return {"ok": True, "hold": True, "blocked": True,
                        "hold_token": payload["hold_token"], "generation": 11,
                        "skipped": []}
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
                        "workers": {"qwen3-tts": 0}, "loading_total": 0,
                "hard_release_budget_s": 120,
                        "hold_state": "held", "hold_generation": 1,
                        "blocked": {"qwen3-tts": True}}
            if path == "/api/unblock":
                return {"ok": True}
            if path == "/api/unload":
                unload_calls += 1
                token = kwargs["payload"]["hold_token"]
                hold_tokens.append(token)
                if unload_calls == 1:
                    raise ConnectionError("hold response lost")
                return {"ok": True, "hold": True, "blocked": True,
                        "hold_token": token, "generation": 1, "skipped": []}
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
             "workers": {"cosyvoice3": 1}, "loading_total": 0,
             "hard_release_budget_s": 120,
             "hold_state": "held", "hold_generation": 1,
             "blocked": {"cosyvoice3": True}},
            {"ok": True, "resident": "cosyvoice3",
             "workers": {"cosyvoice3": 1}, "loading_total": 0,
             "hard_release_budget_s": 120,
             "hold_state": "held", "hold_generation": 1,
             "blocked": {"cosyvoice3": True}},
            {"ok": True},
        ])

        seen = []

        def gateway(path, **kwargs):
            seen.append(path)
            if path == "/api/unload":
                return {"ok": True, "hold": True, "blocked": True,
                        "hold_token": kwargs["payload"]["hold_token"],
                        "generation": 1, "skipped": []}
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

    def test_stopping_is_busy_and_failed_stop_blocks_worker_spec_replacement(self):
        original_specs = [{"port": 5570, "gpu": 0}]
        new_specs = [{"port": 5572, "gpu": 1}]
        proc = mock.Mock()
        proc.pid = 4321
        worker = {"state": "ready", "proc": proc, "pid": proc.pid,
                  "error": None}
        workers = {5570: worker}

        def failed_stop():
            worker["state"] = "stopping"
            imagehub._tts["state"] = "stopping"

        with mock.patch.object(imagehub, "TTS_WORKERS", original_specs), \
                mock.patch.dict(imagehub._tts,
                                {"state": "ready", "proc": proc,
                                 "workers": workers, "active": 0, "pending": 0},
                                clear=False), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_tts_stop",
                                  side_effect=failed_stop), \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=False), \
                mock.patch.object(imagehub, "_sched", None):
            with self.assertRaises(imagehub.HTTPException) as raised:
                imagehub._apply_tts_worker_specs(new_specs)
            self.assertEqual(raised.exception.status_code, 409)
            self.assertTrue(imagehub._tts_config_busy())
            self.assertIs(imagehub.TTS_WORKERS, original_specs)
            self.assertEqual(imagehub.TTS_WORKERS,
                             [{"port": 5570, "gpu": 0}])
            self.assertIs(imagehub._tts["workers"], workers)
            self.assertIs(imagehub._tts["workers"][5570], worker)
            self.assertIs(worker["proc"], proc)
            self.assertEqual(worker["pid"], 4321)
            self.assertEqual(worker["state"], "stopping")
            self.assertIs(imagehub._tts["proc"], proc)
            self.assertEqual(imagehub._tts["state"], "stopping")

    def test_ready_with_extra_adopted_worker_cannot_reuse(self):
        records = [
            {"pid": 4321, "pidfd": None, "starttime": "A"},
            {"pid": 4322, "pidfd": None, "starttime": "B"},
        ]
        worker = {"state": "stopped", "proc": None, "pid": 4321,
                  "adopted": records, "adopt_scan_unknown": False,
                  "error": None}

        def failed_stop(reset_error=True):
            worker["state"] = "stopping"
            imagehub._tts["state"] = "stopping"

        with mock.patch.dict(imagehub._tts,
                             {"state": "stopped", "proc": None}, clear=False), \
                mock.patch.object(imagehub, "TTS_WORKERS",
                                  [{"port": 5570, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_tts_json",
                                  return_value={"state": "ready", "ok": True}), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  return_value=4321), \
                mock.patch.object(imagehub, "_tts_stop",
                                  side_effect=failed_stop) as stop, \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=False), \
                mock.patch.object(imagehub.subprocess, "Popen") as popen:
            self.assertFalse(imagehub._tts_start(timeout=0))
        stop.assert_called()
        popen.assert_not_called()
        self.assertEqual(worker["adopted"], records)
        self.assertEqual(worker["state"], "stopping")

    def test_ready_with_unknown_proc_scan_cannot_reuse(self):
        worker = {"state": "stopped", "proc": None, "pid": None,
                  "adopted": [], "adopt_scan_unknown": True,
                  "error": None}

        def failed_stop(reset_error=True):
            worker["state"] = "stopping"
            imagehub._tts["state"] = "stopping"

        with mock.patch.dict(imagehub._tts,
                             {"state": "stopped", "proc": None}, clear=False), \
                mock.patch.object(imagehub, "TTS_WORKERS",
                                  [{"port": 5570, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_tts_json",
                                  return_value={"state": "ready", "ok": True}), \
                mock.patch.object(imagehub, "_tts_stop",
                                  side_effect=failed_stop) as stop, \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=False), \
                mock.patch.object(imagehub.subprocess, "Popen") as popen:
            self.assertFalse(imagehub._tts_start(timeout=0))
        stop.assert_called()
        popen.assert_not_called()
        self.assertEqual(worker["state"], "stopping")

    def test_ready_single_verified_adopted_listener_is_reused(self):
        record = {"pid": 4321, "pidfd": None, "starttime": "A"}
        worker = {"state": "stopped", "proc": None, "pid": 4321,
                  "adopted": [record], "adopt_scan_unknown": False,
                  "error": None}
        with mock.patch.dict(imagehub._tts,
                             {"state": "stopped", "proc": None}, clear=False), \
                mock.patch.object(imagehub, "TTS_WORKERS",
                                  [{"port": 5570, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_tts_json",
                                  return_value={"state": "ready", "ok": True}), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  return_value=4321), \
                mock.patch.object(imagehub, "_proc_state_starttime",
                                  return_value=("S", "A")), \
                mock.patch.object(imagehub, "_tts_stop") as stop, \
                mock.patch.object(imagehub.subprocess, "Popen") as popen:
            self.assertTrue(imagehub._tts_start(timeout=0))
        stop.assert_not_called()
        popen.assert_not_called()
        self.assertEqual(worker["state"], "ready")
        self.assertEqual(worker["adopted"], [record])

    def test_start_with_live_adopted_worker_never_spawns_before_confirmed_stop(self):
        record = {"pid": 4321, "pidfd": None, "starttime": "A"}
        worker = {"state": "error", "proc": None, "pid": 4321,
                  "adopted": [record], "adopt_scan_unknown": False,
                  "error": "not listening"}

        def failed_stop(reset_error=True):
            worker["state"] = "stopping"
            imagehub._tts["state"] = "stopping"

        with mock.patch.dict(imagehub._tts,
                             {"state": "error", "proc": None}, clear=False), \
                mock.patch.object(imagehub, "TTS_WORKERS",
                                  [{"port": 5570, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_tts_json", return_value=None), \
                mock.patch.object(imagehub, "_tts_stop",
                                  side_effect=failed_stop) as stop, \
                mock.patch.object(imagehub, "_tts_local_workers_stopped",
                                  return_value=False), \
                mock.patch.object(imagehub, "_asr_gateway_unload"), \
                mock.patch.object(imagehub.os.path, "exists", return_value=True), \
                mock.patch.object(imagehub.os.path, "isdir", return_value=True), \
                mock.patch.object(imagehub.subprocess, "Popen") as popen:
            self.assertFalse(imagehub._tts_start(timeout=0))
        stop.assert_called()
        popen.assert_not_called()
        self.assertIsNone(worker["proc"])
        self.assertEqual(worker["adopted"], [record])
        self.assertEqual(worker["state"], "stopping")

    def test_stop_handles_proc_and_adopted_independently(self):
        proc = mock.Mock()
        proc.pid = 1111
        proc.poll.return_value = None
        proc.wait.return_value = 0
        record = {"pid": 2222, "pidfd": None, "starttime": "A"}
        worker = {"state": "ready", "proc": proc, "pid": proc.pid,
                  "adopted": [record], "error": None}
        with mock.patch.dict(imagehub._tts,
                             {"state": "ready", "proc": proc}, clear=False), \
                mock.patch.object(imagehub, "TTS_WORKERS",
                                  [{"port": 5570, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_pid_exited", return_value=False), \
                mock.patch.object(imagehub, "_tts_adopted_record_exited",
                                  return_value=False), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  return_value=None), \
                mock.patch.object(imagehub, "safe_kill", return_value=True) as kill:
            imagehub._tts_stop(timeout=0)
        proc.terminate.assert_called_once_with()
        proc.wait.assert_called_once_with(0)
        adopted_signals = [call for call in kill.call_args_list
                           if call.args[0] == 2222]
        self.assertEqual([call.args[1] for call in adopted_signals],
                         [imagehub.signal.SIGTERM, imagehub.signal.SIGKILL])

    def test_unknown_adopted_starttime_gets_zero_signals(self):
        record = {"pid": 4321, "pidfd": None, "starttime": None}
        worker = {"state": "error", "proc": None, "pid": 4321,
                  "adopted": [record], "error": "identity unknown"}
        with mock.patch.dict(imagehub._tts,
                             {"state": "error", "proc": None}, clear=False), \
                mock.patch.object(imagehub, "TTS_WORKERS",
                                  [{"port": 5570, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_pid_exited", return_value=False), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  return_value=None), \
                mock.patch.object(imagehub, "safe_kill", return_value=True) as kill:
            imagehub._tts_stop(timeout=0)
            self.assertFalse(imagehub._tts_local_workers_stopped())
        kill.assert_not_called()
        self.assertEqual(worker["state"], "stopping")
        self.assertEqual(worker["adopted"], [record])

    def test_two_unconfirmed_stops_preserve_worker_identity(self):
        proc = mock.Mock()
        proc.pid = os.getpid()
        proc.poll.return_value = None
        proc.wait.side_effect = [
            imagehub.subprocess.TimeoutExpired("tts", 1),
            imagehub.subprocess.TimeoutExpired("tts", 10),
            imagehub.subprocess.TimeoutExpired("tts", 1),
            imagehub.subprocess.TimeoutExpired("tts", 10),
        ]
        worker = {"state": "ready", "proc": proc, "pid": proc.pid,
                  "error": None}
        with mock.patch.dict(imagehub._tts,
                             {"state": "ready", "proc": proc}, clear=False), \
                mock.patch.object(imagehub, "TTS_WORKERS",
                                  [{"port": 5570, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  return_value=None):
            imagehub._tts_stop(timeout=1)
            imagehub._tts_stop(timeout=1)
            self.assertFalse(imagehub._tts_local_workers_stopped())
        self.assertEqual(proc.wait.call_count, 4)
        self.assertEqual(proc.kill.call_count, 2)
        self.assertIs(worker["proc"], proc)
        self.assertEqual(worker["pid"], proc.pid)
        self.assertEqual(worker["state"], "stopping")

    def test_reused_adopted_pid_is_not_killed_or_released(self):
        proc = imagehub.subprocess.Popen([
            sys.executable, "-c", "import time; time.sleep(30)"])
        pidfd = (os.pidfd_open(proc.pid)
                 if hasattr(os, "pidfd_open") else None)
        record = {"pid": proc.pid, "pidfd": pidfd, "starttime": "1"}
        worker = {"state": "ready", "proc": None, "pid": proc.pid,
                  "adopted": [record], "error": None}
        try:
            with mock.patch.dict(imagehub._tts,
                                 {"state": "ready", "proc": None}, clear=False), \
                    mock.patch.object(imagehub, "TTS_WORKERS",
                                      [{"port": 5570, "gpu": 0}]), \
                    mock.patch.object(imagehub, "_tts_worker",
                                      return_value=worker), \
                    mock.patch.object(imagehub, "_pid_on_port_strict",
                                      return_value=None), \
                    mock.patch.object(imagehub.os, "kill") as kill:
                imagehub._tts_stop(timeout=0)
                self.assertFalse(imagehub._tts_local_workers_stopped())
            kill.assert_not_called()
            self.assertIsNone(proc.poll())
            self.assertEqual(worker["state"], "stopping")
            self.assertEqual(worker["adopted"], [record])
        finally:
            if pidfd is not None:
                os.close(pidfd)
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)

    def test_reused_pid_with_same_port_tts_listener_is_not_killed(self):
        record = {"pid": 4321, "pidfd": None, "starttime": "A"}
        worker = {"state": "ready", "proc": None, "pid": 4321,
                  "adopted": [record], "error": None}
        current = {"starttime": "B", "listening": True}

        def proc_state(_pid):
            if current["starttime"] is None:
                raise FileNotFoundError(4321)
            return "S", current["starttime"]

        def pid_exited(_pid, starttime=None):
            return (current["starttime"] is None
                    or (starttime is not None
                        and current["starttime"] != starttime))

        def port_pid(_port):
            return 4321 if current["listening"] else None

        with mock.patch.dict(imagehub._tts,
                             {"state": "ready", "proc": None}, clear=False), \
                mock.patch.object(imagehub, "TTS_WORKERS",
                                  [{"port": 5570, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_proc_state_starttime",
                                  side_effect=proc_state), \
                mock.patch.object(imagehub, "_pid_exited",
                                  side_effect=pid_exited), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  side_effect=port_pid), \
                mock.patch.object(imagehub, "safe_kill", return_value=True) as kill:
            imagehub._tts_stop(timeout=0)
            kill.assert_not_called()
            self.assertEqual(worker["state"], "stopping")
            self.assertFalse(imagehub._tts_local_workers_stopped())

            current.update(starttime=None, listening=False)
            imagehub._tts_stop(timeout=0)
            kill.assert_not_called()
            self.assertEqual(worker["state"], "stopped")
            self.assertEqual(worker["adopted"], [])
            self.assertTrue(imagehub._tts_local_workers_stopped())

    def test_second_listener_pid_recheck_blocks_kill_after_reuse(self):
        record = {"pid": 4321, "pidfd": None, "starttime": "A"}
        worker = {"state": "ready", "proc": None, "pid": 4321,
                  "adopted": [record], "error": None}
        current = {"state": "Z", "starttime": "A"}
        signals = []

        def proc_state(_pid):
            return current["state"], current["starttime"]

        def fake_safe_kill(_pid, sig, **_kwargs):
            signals.append(sig)
            if sig == imagehub.signal.SIGTERM:
                current.update(state="S", starttime="B")
            return True

        with mock.patch.dict(imagehub._tts,
                             {"state": "ready", "proc": None}, clear=False), \
                mock.patch.object(imagehub, "TTS_WORKERS",
                                  [{"port": 5570, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_proc_state_starttime",
                                  side_effect=proc_state), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  return_value=4321), \
                mock.patch.object(imagehub, "safe_kill",
                                  side_effect=fake_safe_kill):
            imagehub._tts_stop(timeout=0)
        self.assertEqual(signals, [imagehub.signal.SIGTERM])
        self.assertEqual(worker["state"], "stopping")
        self.assertEqual(worker["adopted"], [record])

    def test_unverified_adopted_identity_is_never_cleared_as_stopped(self):
        worker = {"state": "stopped", "proc": None, "error": None}
        with mock.patch.dict(imagehub._tts,
                             {"state": "stopped", "proc": None}, clear=False), \
                mock.patch.object(imagehub, "TTS_WORKERS",
                                  [{"port": 5570, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_tts_json", return_value=None), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  return_value=None), \
                mock.patch.object(imagehub, "_tts_scan_worker_pids",
                                  return_value=[4321]), \
                mock.patch.object(imagehub, "_tts_track_adopted_pid",
                                  return_value=None), \
                mock.patch.object(imagehub.os, "stat",
                                  return_value=mock.Mock(st_uid=os.getuid())):
            imagehub._tts_adopt()
            self.assertNotEqual(worker["state"], "stopped")
            imagehub._tts_stop(timeout=0)
            self.assertNotEqual(worker["state"], "stopped")
            self.assertTrue(worker.get("adopted"))
            self.assertFalse(imagehub._tts_local_workers_stopped())

    def test_unknown_proc_scan_cannot_be_stopped_and_released(self):
        worker = {"state": "stopped", "proc": None, "error": None}
        with mock.patch.dict(imagehub._tts,
                             {"state": "stopped", "proc": None}, clear=False), \
                mock.patch.object(imagehub, "TTS_WORKERS",
                                  [{"port": 5570, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_tts_json", return_value=None), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  return_value=None), \
                mock.patch.object(imagehub, "_tts_scan_worker_pids",
                                  return_value=None):
            imagehub._tts_adopt()
            self.assertNotEqual(worker["state"], "stopped")
            imagehub._tts_stop(timeout=0)
            self.assertNotEqual(worker["state"], "stopped")
            self.assertFalse(imagehub._tts_local_workers_stopped())

    def test_adopt_scans_all_live_workers_without_listeners_and_stops_them(self):
        children = [imagehub.subprocess.Popen([
            sys.executable, "-c", "import time; time.sleep(30)",
            "tts_service.app", "--port", "5570"]) for _ in range(2)]
        bystander = imagehub.subprocess.Popen([
            sys.executable, "-c", "import time; time.sleep(30)"])
        worker = {"state": "stopped", "proc": None, "error": None}
        real_listdir = os.listdir

        def proc_listdir(path):
            if path == "/proc":
                return ([str(p.pid) for p in children]
                        + [str(bystander.pid), str(os.getpid())])
            return real_listdir(path)

        try:
            with mock.patch.dict(imagehub._tts,
                                 {"state": "stopped", "proc": None}, clear=False), \
                    mock.patch.object(imagehub, "TTS_WORKERS",
                                      [{"port": 5570, "gpu": 0}]), \
                    mock.patch.object(imagehub, "_tts_worker",
                                      return_value=worker), \
                    mock.patch.object(imagehub, "_tts_json", return_value=None), \
                    mock.patch.object(imagehub, "_pid_on_port_strict",
                                      return_value=None), \
                    mock.patch.object(imagehub.os, "listdir",
                                      side_effect=proc_listdir):
                imagehub._tts_adopt()
                self.assertNotEqual(worker["state"], "stopped")
                self.assertEqual(len(worker.get("adopted") or []), 2)
                self.assertFalse(imagehub._tts_local_workers_stopped())
                imagehub._tts_stop(timeout=1)
                self.assertTrue(all(p.poll() is not None for p in children))
                self.assertIsNone(bystander.poll())
                self.assertTrue(imagehub._tts_local_workers_stopped())
        finally:
            for proc in children + [bystander]:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=5)

    def test_live_tracked_pid_without_listener_is_not_stopped(self):
        worker = {"state": "stopped", "proc": None, "pid": os.getpid(),
                  "error": None}
        with mock.patch.dict(imagehub._tts, {"state": "stopped"}, clear=False), \
                mock.patch.object(imagehub, "TTS_WORKERS",
                                  [{"port": 5570, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  return_value=None):
            self.assertFalse(imagehub._tts_local_workers_stopped())

    def test_sigkill_wait_timeout_preserves_worker_identity_and_fails_closed(self):
        proc = mock.Mock()
        proc.pid = os.getpid()
        proc.poll.return_value = None
        proc.wait.side_effect = [
            imagehub.subprocess.TimeoutExpired("tts", 1),
            imagehub.subprocess.TimeoutExpired("tts", 10),
        ]
        worker = {"state": "ready", "proc": proc, "pid": proc.pid,
                  "error": None}
        with mock.patch.dict(imagehub._tts,
                             {"state": "ready", "proc": proc}, clear=False), \
                mock.patch.object(imagehub, "TTS_WORKERS",
                                  [{"port": 5570, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  return_value=None):
            imagehub._tts_stop(timeout=1)
            self.assertNotEqual(imagehub._tts["state"], "stopped")
            self.assertFalse(imagehub._tts_local_workers_stopped())
        self.assertEqual(proc.wait.call_count, 2)
        proc.kill.assert_called_once_with()
        self.assertIs(worker["proc"], proc)
        self.assertEqual(worker["pid"], proc.pid)
        self.assertNotEqual(worker["state"], "stopped")

    def test_adopt_healthy_worker_records_verified_port_pid(self):
        worker = {"state": "stopped", "proc": None, "error": None}
        record = {"pid": 4321, "pidfd": 123, "starttime": "1"}
        with mock.patch.object(imagehub, "TTS_WORKERS",
                               [{"port": 5570, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_tts_json",
                                  return_value={"ok": True, "state": "ready"}), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  return_value=4321), \
                mock.patch.object(imagehub, "_tts_scan_worker_pids",
                                  return_value=[]), \
                mock.patch.object(imagehub, "_tts_track_adopted_pid",
                                  return_value=record), \
                mock.patch.object(imagehub.os, "stat",
                                  return_value=mock.Mock(st_uid=os.getuid())):
            imagehub._tts_adopt()
        self.assertEqual(worker["pid"], 4321)
        self.assertEqual(worker["state"], "ready")

    def test_adopt_health_without_verified_pid_is_not_ready(self):
        worker = {"state": "stopped", "proc": None, "error": None}
        with mock.patch.object(imagehub, "TTS_WORKERS",
                               [{"port": 5570, "gpu": 0}]), \
                mock.patch.object(imagehub, "_tts_worker", return_value=worker), \
                mock.patch.object(imagehub, "_tts_json",
                                  return_value={"ok": True, "state": "ready"}), \
                mock.patch.object(imagehub, "_pid_on_port_strict",
                                  side_effect=OSError("probe unavailable")), \
                mock.patch.object(imagehub, "_tts_scan_worker_pids",
                                  return_value=[]):
            imagehub._tts_adopt()
        self.assertNotEqual(worker["state"], "ready")
        self.assertNotEqual(imagehub._tts["state"], "ready")
        self.assertTrue(worker["error"])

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
        self.assertEqual(paths, ["/api/queue", "/health", "/api/unload",
                                 "/health", "/api/unblock", "/api/unblock"])
        self.assertEqual(imagehub._TTS_LEASE["id"], "")
    def test_hold_generation_mismatch_blocks_center_release(self):
        imagehub._TTS_LEASE.update(
            users=0, releasing=True, release_token="lease-old:7")
        responses = iter([
            {"targets": {}, "loading_total": 0},
            {"ok": True, "resident": None, "workers": {"qwen3-tts": 0},
             "loading_total": 0, "hard_release_budget_s": 120,
             "hold_state": "held",
             "hold_generation": 100, "blocked": {"qwen3-tts": True}},
            {"ok": True, "resident": None, "workers": {"qwen3-tts": 0},
             "loading_total": 0, "hard_release_budget_s": 120,
             "hold_state": "held",
             "hold_generation": 100, "blocked": {"qwen3-tts": True}},
            {"ok": True},
        ])

        def gateway(path, **kwargs):
            if path == "/api/unload":
                return {"ok": True, "hold": True, "blocked": True,
                        "hold_token": kwargs["payload"]["hold_token"],
                        "generation": 99, "skipped": []}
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

    def test_unblock_non_ok_response_is_retried(self):
        imagehub._TTS_LEASE.update(
            users=0, releasing=True, release_token="lease-old:7")
        paths = []
        unblock_calls = 0

        def gateway(path, **kwargs):
            nonlocal unblock_calls
            paths.append(path)
            if path == "/api/unblock":
                unblock_calls += 1
                return {"ok": unblock_calls > 1}
            return _gateway_release_ok(path, **kwargs)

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
        self.assertEqual(paths.count("/api/unblock"), 2)
        self.assertEqual(imagehub._TTS_LEASE["id"], "")

    def test_socket_without_pid_is_not_confirmed_free(self):
        result = mock.Mock(returncode=0,
                           stdout="LISTEN 0 128 *:5570 *:*\n")
        with mock.patch.object(imagehub.subprocess, "run", return_value=result):
            with self.assertRaises(RuntimeError):
                imagehub._pid_on_port_strict(5570)


if __name__ == "__main__":
    unittest.main()
