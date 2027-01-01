import numpy as np
import pytest

pytest.importorskip("PySide6")

from educelab.imgproc.editor.util import ndarray_to_qimage


def test_gray_alpha_rounds_each_pixel_independently():
    image = np.array([[[201, 128], [100, 128], [23, 255]]], dtype=np.uint8)
    preview = ndarray_to_qimage(image)

    assert (preview.width(), preview.height()) == (3, 1)
    assert preview.pixelColor(0, 0).getRgb() == (101, 101, 101, 128)
    assert preview.pixelColor(1, 0).getRgb() == (50, 50, 50, 128)
    assert preview.pixelColor(2, 0).getRgb() == (23, 23, 23, 255)
