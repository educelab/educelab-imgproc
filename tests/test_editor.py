import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("PySide6QtAds")

# Uses the app's own settings namespace, redirected to an INI file under the
# temporary HOME so tests never touch the real preferences
PREAMBLE = """
import os
from PySide6.QtCore import QSettings
from educelab.imgproc.editor.main import set_app_info
set_app_info()
QSettings.setDefaultFormat(QSettings.IniFormat)
QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, os.environ["HOME"])
"""

SCRIPT = """
from PySide6.QtWidgets import QApplication
from educelab.imgproc.editor.main_window import MainWindow
app = QApplication([])
w = MainWindow()
w.show()
w.close()
"""

# Closes the window while a pipeline job is still running
BUSY_SCRIPT = """
import time
import numpy as np
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QApplication
from educelab.imgproc.editor.main_window import MainWindow
from educelab.imgproc.editor.workers import ProcessImageRunnable

def slow(img):
    time.sleep(0.5)
    return img

app = QApplication([])
w = MainWindow()
w.show()
r = ProcessImageRunnable(np.zeros((4, 4), np.uint8), slow, 0)
r.signals.pipelineComplete.connect(w._on_pipeline_complete)
QThreadPool.globalInstance().start(r)
w.close()
"""


def _run(script, tmp_path):
    env = {"QT_QPA_PLATFORM": "offscreen", "HOME": str(tmp_path)}
    return subprocess.run(
        [sys.executable, "-c", PREAMBLE + script],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        timeout=60,
    )


@pytest.mark.parametrize("script", [SCRIPT, BUSY_SCRIPT], ids=["idle", "busy"])
def test_main_window_closes_without_errors(script, tmp_path):
    # Runs out of process: the bugs only show at interpreter shutdown
    res = _run(script, tmp_path)
    assert res.returncode == 0
    assert "Traceback" not in res.stderr
    assert (tmp_path / "EduceLab" / "ImgProc.ini").is_file()


RGBA_DTYPES = [np.uint8, np.uint16, np.float32, np.float64]


def _to_qimage(image):
    # Imported lazily so the importorskip guards above run first
    from educelab.imgproc.editor.util import ndarray_to_qimage

    return ndarray_to_qimage(image)


def _rgba_image(dtype, px):
    # Synthetic 2x3 (height x width) straight-alpha image, built without the
    # library's own converters: uint16 is 8-bit * 257, floats are 8-bit / 255
    base = np.tile(np.array(px, dtype=np.uint8), (2, 3, 1))
    if np.issubdtype(dtype, np.floating):
        return (base / 255).astype(dtype)
    if dtype == np.uint16:
        return base.astype(np.uint16) * 257
    return base


def _assert_pixels(qimg, expected, tol=0):
    # Compares every pixel as straight (r, g, b, a), independent of Qt's format
    for y in range(qimg.height()):
        for x in range(qimg.width()):
            got = qimg.pixelColor(x, y).getRgb()
            diff = max(abs(g - e) for g, e in zip(got, expected, strict=True))
            assert diff <= tol, f"pixel ({x}, {y}): got {got}, expected {expected}"


@pytest.mark.parametrize("dtype", RGBA_DTYPES)
def test_rgba_preview_opaque_keeps_colors(dtype):
    # Distinct R, G, B catch both the row/channel indexing bug and a red/blue
    # swap. A tolerance of 1 covers rounding when narrowing to 8 bits.
    image = _rgba_image(dtype, (10, 100, 200, 255))
    before = image.copy()
    qimg = _to_qimage(image)
    assert (qimg.width(), qimg.height()) == (3, 2)
    np.testing.assert_array_equal(image, before)
    _assert_pixels(qimg, (10, 100, 200, 255), tol=1)


@pytest.mark.parametrize("dtype", RGBA_DTYPES)
def test_rgba_preview_treats_alpha_as_straight(dtype):
    # Alpha must be carried through, not divided into the colour channels
    image = _rgba_image(dtype, (200, 100, 50, 128))
    before = image.copy()
    qimg = _to_qimage(image)
    assert (qimg.width(), qimg.height()) == (3, 2)
    np.testing.assert_array_equal(image, before)
    _assert_pixels(qimg, (200, 100, 50, 128), tol=1)


def test_rgb_and_gray_previews_unchanged():
    rgb = np.tile(np.array((10, 100, 200), dtype=np.uint8), (2, 4, 1))
    qimg = _to_qimage(rgb)
    assert (qimg.width(), qimg.height()) == (4, 2)
    _assert_pixels(qimg, (10, 100, 200, 255))

    gray = np.full((2, 4), 77, dtype=np.uint8)
    qimg = _to_qimage(gray)
    assert (qimg.width(), qimg.height()) == (4, 2)
    _assert_pixels(qimg, (77, 77, 77, 255))


@pytest.mark.parametrize("shape", [(1, 2, 3, 4), (2, 3, 5)])
def test_preview_rejects_unsupported_shapes(shape):
    with pytest.raises(ValueError):
        _to_qimage(np.zeros(shape, dtype=np.uint8))
