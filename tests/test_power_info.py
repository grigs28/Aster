import os
import tempfile
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="imagehub-power-")
os.environ.setdefault("IMAGEHUB_SETTINGS", os.path.join(TMP, "settings.json"))
os.environ.setdefault("IMAGEHUB_RUN", os.path.join(TMP, "run"))

import app as imagehub  # noqa: E402


class PowerInfoTests(unittest.TestCase):
    def test_no_nvidia_smi_returns_empty(self):
        with mock.patch.object(imagehub.subprocess, "run",
                               side_effect=FileNotFoundError("nvidia-smi")):
            self.assertEqual(imagehub._power_info(), [])

    def test_nonzero_returns_empty(self):
        r = mock.Mock(returncode=1, stdout="")
        with mock.patch.object(imagehub.subprocess, "run", return_value=r):
            self.assertEqual(imagehub._power_info(), [])

    def test_parses_rows(self):
        r = mock.Mock(returncode=0, stdout=(
            "0, 350, 350, 100, 370\n1, 300, 350, 100, 370\n"))
        with mock.patch.object(imagehub.subprocess, "run", return_value=r):
            rows = imagehub._power_info()
        self.assertEqual(rows[0]["index"], 0)
        self.assertEqual(rows[1]["limit"], 300)


if __name__ == "__main__":
    unittest.main()
