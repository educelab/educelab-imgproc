import os
import subprocess
import sys

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("PySide6QtAds")

SCRIPT = """
from PySide6.QtWidgets import QApplication
from educelab.imgproc.editor.main_window import MainWindow
app = QApplication([])
w = MainWindow()
w.show()
w.close()
"""


def test_main_window_closes_without_errors(tmp_path):
    # Runs out of process: the bug only shows at interpreter shutdown
    env = {"QT_QPA_PLATFORM": "offscreen", "HOME": str(tmp_path)}
    res = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        timeout=60,
    )
    assert res.returncode == 0
    assert "Traceback" not in res.stderr
