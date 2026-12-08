import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("PySide6QtAds")

from PySide6.QtWidgets import QApplication

from educelab.imgproc import dstretch
from educelab.imgproc.editor.cards import _adjustments_menu


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_dstretch_card_applies_selected_mode(app):
    card = _adjustments_menu["Enhance"]["Decorrelation Stretch"]()
    changed = []
    card.settingsChanged.connect(lambda: changed.append(True))
    image = np.random.default_rng(0).random((16, 16, 3)).astype(np.float32)

    np.testing.assert_allclose(card.apply_function(image), dstretch(image))
    card._mode.setCurrentIndex(1)
    assert changed
    np.testing.assert_allclose(
        card.apply_function(image), dstretch(image, mode="covariance")
    )
