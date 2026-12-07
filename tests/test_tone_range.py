import numpy as np
import pytest

from educelab.imgproc import auto_tone_range, tone
from educelab.imgproc.adjust import tone_curve
from educelab.imgproc.pipeline import parse_and_build

CONTROLS = ["blacks", "shadows", "highlights", "whites"]


def ramp(n=4096):
    return np.linspace(0.0, 1.0, n, dtype=np.float64)[None, :]


def test_default_range_is_the_full_range():
    for name in CONTROLS:
        _, y = tone_curve(**{name: 0.7})
        _, y_full = tone_curve(**{name: 0.7}, tone_range=(0.0, 1.0))
        np.testing.assert_array_equal(y, y_full)


@pytest.mark.parametrize("name", CONTROLS)
@pytest.mark.parametrize("val", [-1.0, 1.0])
def test_adjustment_follows_the_range(name, val):
    # A low-contrast copy of a full-range ramp gets the same adjustment,
    # relative to its range, as the full-range ramp does
    lo, hi = 0.2, 0.7
    full = tone(ramp(), **{name: val}, tone_range="full")
    narrow = tone(lo + (hi - lo) * ramp(), **{name: val}, tone_range=(lo, hi))
    # Full range clips at 0 and 1; with a range, those tones go past the points
    unclipped = (full > 0) & (full < 1)
    np.testing.assert_allclose(
        narrow[unclipped], (lo + (hi - lo) * full)[unclipped], atol=2e-4
    )


def test_crushing_and_blowing_go_past_the_points():
    lo, hi = 0.2, 0.7
    image = lo + (hi - lo) * ramp()
    assert tone(image, blacks=-1.0, tone_range=(lo, hi)).min() < lo - 0.05
    assert tone(image, whites=1.0, tone_range=(lo, hi)).max() > hi + 0.05


@pytest.mark.parametrize("name", CONTROLS)
@pytest.mark.parametrize("val", [-2.0, -1.0, 1.0, 2.0])
def test_curve_is_monotone_and_continuous_around_the_range(name, val):
    _, y = tone_curve(**{name: val}, levels=8193, tone_range=(0.2, 0.7))
    step = np.diff(y)
    assert (step >= 0).all()
    # Slope never exceeds what the bumps can produce: no jump at the points
    assert step.max() < 3 * (1 / 8192)


def test_tones_beyond_the_points_move_with_their_neighbors():
    lo, hi = 0.2, 0.7
    x, y = tone_curve(blacks=0.5, whites=-0.5, tone_range=(lo, hi))
    below, above = x < lo, x > hi
    np.testing.assert_allclose(np.diff(y[below]), np.diff(x[below]), atol=1e-12)
    np.testing.assert_allclose(np.diff(y[above]), np.diff(x[above]), atol=1e-12)


def test_whites_acts_on_a_low_contrast_image():
    rng = np.random.default_rng(0)
    image = (0.15 + 0.55 * rng.random((128, 128))).astype(np.float32)
    fixed = np.abs(tone(image, whites=1.0, tone_range="full") - image).mean()
    auto = np.abs(tone(image, whites=1.0) - image).mean()
    assert fixed < 0.002
    assert auto > 10 * fixed


def test_explicit_range_gives_every_image_the_same_curve():
    rng = np.random.default_rng(1)
    a = (0.1 + 0.5 * rng.random((64, 64))).astype(np.float32)
    b = (0.3 + 0.6 * rng.random((64, 64))).astype(np.float32)
    rng_ab = auto_tone_range(a)
    both = np.concatenate([a, b], axis=1)
    np.testing.assert_array_equal(
        tone(both, shadows=0.8, tone_range=rng_ab)[:, 64:],
        tone(b, shadows=0.8, tone_range=rng_ab),
    )


def test_auto_tone_range_percentiles():
    lo, hi = auto_tone_range(ramp())
    assert lo == pytest.approx(0.001, abs=1e-4)
    assert hi == pytest.approx(0.999, abs=1e-4)


def test_auto_tone_range_integer_input():
    image = np.tile(np.arange(64, 192, dtype=np.uint8), (16, 1))
    lo, hi = auto_tone_range(image)
    assert lo == pytest.approx(64 / 255, abs=0.005)
    assert hi == pytest.approx(191 / 255, abs=0.005)


def test_auto_tone_range_luma_vs_rgb_and_alpha():
    image = np.zeros((32, 32, 4), dtype=np.float32)
    image[..., 0] = np.linspace(0.2, 0.8, 32)  # red ramp, so luma spans less
    image[..., 3] = 1.0
    lo, hi = auto_tone_range(image, channels="luma")
    assert hi == pytest.approx(0.2126 * 0.8, abs=0.01)
    lo, hi = auto_tone_range(image, channels="rgb")
    assert (lo, hi) == pytest.approx((0.0, 0.8), abs=0.01)


def test_flat_image_falls_back_to_full_range():
    image = np.full((32, 32), 0.5, dtype=np.float32)
    image[0, 0] = 0.52
    assert auto_tone_range(image) == (0.0, 1.0)


@pytest.mark.parametrize("bad", [(0.5, 0.5), (0.7, 0.2), (-0.1, 0.5), (0.2, 1.1)])
def test_invalid_range_raises(bad):
    with pytest.raises(ValueError, match="tone_range"):
        tone(ramp(), shadows=0.5, tone_range=bad)


def test_unknown_range_mode_raises():
    with pytest.raises(ValueError, match="tone_range"):
        tone(ramp(), shadows=0.5, tone_range="image")


def test_pipeline_range_arguments():
    _, cmds = parse_and_build(["-tone=0,0.5"])
    assert "tone_range" not in cmds[0][1]
    _, cmds = parse_and_build(["-tone=0,0.5,0,0,0.1,0.9"])
    assert cmds[0][1]["tone_range"] == (0.1, 0.9)
    with pytest.raises(ValueError, match="LO and HI"):
        parse_and_build(["-tone=0,0.5,0,0,0.1"])
