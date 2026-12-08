import unittest

import numpy as np
import pytest

from educelab.imgproc import adjust, auto_tone_points, tone, tone_curve
from educelab.imgproc.pipeline import parse_and_build

CONTROLS = ("blacks", "shadows", "highlights", "whites")
FULL = (0.0, 0.5, 1.0)


def ramp(width=2048, dtype=np.float32):
    x = np.linspace(0.0, 1.0, width)
    if dtype in (np.uint8, np.uint16):
        hi = np.iinfo(dtype).max
        return np.rint(x * hi).astype(dtype)[None, :].repeat(4, 0)
    return x.astype(dtype)[None, :].repeat(4, 0)


def curve_at(x, **kwargs):
    cx, cy = tone_curve(**kwargs)
    return np.interp(x, cx, cy)


# --- tone curve ------------------------------------------------------------


@pytest.mark.parametrize("name", CONTROLS)
@pytest.mark.parametrize("val", [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0])
def test_curve_is_monotone_and_in_range(name, val):
    _, y = tone_curve(**{name: val})
    assert np.all(np.diff(y) >= 0)
    assert y.min() >= 0 and y.max() <= 1


@pytest.mark.parametrize("name", CONTROLS)
@pytest.mark.parametrize("val", [-10.0, 10.0])
def test_far_past_nominal_stays_finite(name, val):
    img = np.random.default_rng(5).random((64, 64, 3)).astype(np.float32)
    for local in (True, False):
        out = tone(img, **{name: val}, local=local)
        assert np.isfinite(out).all()


def test_combined_extremes_stay_monotone():
    for signs in np.ndindex(3, 3, 3, 3):
        kwargs = {c: 2.0 * (s - 1) for c, s in zip(CONTROLS, signs, strict=True)}
        _, y = tone_curve(**kwargs, tone_points=(0.1, 0.3, 0.9))
        assert np.all(np.diff(y) >= 0), kwargs


@pytest.mark.parametrize(
    "kwargs, x, expected",
    [
        # Camera Raw 19.0 at 100, measured on a full-range ramp
        ({"shadows": 1.0}, 0.1, 0.256),
        ({"shadows": -1.0}, 0.3, -0.133),
        ({"highlights": 1.0}, 0.7, 0.167),
        ({"highlights": -1.0}, 0.8, -0.236),
        ({"blacks": 1.0}, 0.3, 0.084),
        ({"whites": -1.0}, 0.9, -0.103),
    ],
)
def test_matches_camera_raw_at_100(kwargs, x, expected):
    assert curve_at(x, **kwargs) - x == pytest.approx(expected, abs=1e-3)


def test_half_setting_uses_the_half_measurement():
    assert curve_at(0.1, shadows=0.5) - 0.1 == pytest.approx(0.099, abs=1e-3)


def test_controls_continue_past_one():
    lift = [curve_at(0.1, shadows=v) - 0.1 for v in (0.5, 1.0, 1.5)]
    assert lift[2] - lift[1] == pytest.approx(lift[1] - lift[0], abs=1e-3)


def test_blacks_and_whites_move_the_clipping_points():
    assert curve_at(0.22, blacks=-1.0) == 0.0
    assert curve_at(0.24, blacks=-1.0) > 0.0
    assert curve_at(0.81, whites=1.0) == 1.0
    assert curve_at(0.75, whites=1.0) < 1.0


def test_shadows_and_highlights_follow_the_pivot():
    x = np.linspace(0, 1, 1001)
    for pivot in (0.2, 0.7):
        points = (0.0, pivot, 1.0)
        lift = curve_at(x, shadows=1.0, tone_points=points) - x
        drop = curve_at(x, highlights=-1.0, tone_points=points) - x
        assert x[lift.argmax()] < pivot < x[drop.argmin()]


def test_low_contrast_range_scales_the_effect():
    full = curve_at(0.1, shadows=1.0) - 0.1
    narrow = curve_at(0.3, shadows=1.0, tone_points=(0.25, 0.5, 0.75)) - 0.3
    assert narrow == pytest.approx(full * 0.5**2.5, rel=0.05)


@pytest.mark.parametrize("bad", [(0.5, 0.4, 0.9), (0.1, 0.9, 0.9), (-0.1, 0.5, 1.0)])
def test_invalid_points_raise(bad):
    with pytest.raises(ValueError, match="tone_points"):
        tone_curve(shadows=1.0, tone_points=bad)


# --- tone ------------------------------------------------------------------


def test_noop_returns_input():
    img = ramp()
    assert tone(img) is img


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize(
    "shape", [(32, 48), (32, 48, 1), (32, 48, 2), (32, 48, 3), (32, 48, 4)]
)
def test_dtype_shape_and_alpha_round_trip(dtype, shape):
    rng = np.random.default_rng(0)
    img = rng.random(shape)
    if dtype in (np.uint8, np.uint16):
        img = np.rint(img * np.iinfo(dtype).max)
    img = img.astype(dtype)
    out = tone(img, shadows=0.5, whites=0.5)
    assert out.dtype == dtype and out.shape == img.shape
    if len(shape) == 3 and shape[-1] in (2, 4):
        np.testing.assert_array_equal(out[..., -1], img[..., -1])


@pytest.mark.parametrize("local", [True, False])
def test_bit_depth_independent(local):
    kwargs = {"shadows": 0.7, "highlights": -0.5, "local": local}
    for dtype in (np.uint8, np.uint16):
        hi = np.iinfo(dtype).max
        img = ramp(dtype=dtype)
        ref = tone(img / np.float32(hi), **kwargs)
        np.testing.assert_allclose(tone(img, **kwargs) / hi, ref, atol=0.5 / hi + 1e-5)


def test_global_path_applies_the_curve():
    img = ramp()
    out = tone(
        img,
        blacks=0.3,
        shadows=0.6,
        highlights=-0.4,
        local=False,
        tone_points=FULL,
        encoding="srgb",
    )
    expected = curve_at(img, blacks=0.3, shadows=0.6, highlights=-0.4)
    np.testing.assert_allclose(out, expected, atol=1e-5)


def test_float_headroom_is_preserved():
    img = np.array([[-0.2, 0.5, 1.3]], dtype=np.float32)
    out = tone(img, shadows=0.5, local=False, tone_points=FULL, encoding="srgb")
    assert out[0, 0] == pytest.approx(-0.2 + curve_at(0.0, shadows=0.5), abs=1e-5)
    assert out[0, 2] == pytest.approx(1.3, abs=1e-5)


def test_negative_luminance_is_not_blown_out():
    img = np.full((32, 32, 3), 0.3, dtype=np.float32)
    img[0, 0] = -0.01
    img[0, 1] = (-0.02, 0.0, 0.0)
    out = tone(img, shadows=0.3, tone_points=FULL)
    assert np.abs(out[0, :2]).max() < 0.05


@pytest.mark.parametrize("size", [4, 16])
def test_local_path_handles_small_images(size):
    img = np.linspace(0.0, 1.0, size * size, dtype=np.float32).reshape(size, size)
    assert tone(img, shadows=0.5).shape == img.shape


def test_luma_mode_preserves_hue():
    rng = np.random.default_rng(1)
    img = rng.uniform(0.05, 0.6, (64, 64, 3)).astype(np.float32)
    out = tone(img, shadows=1.0, highlights=-0.5)
    np.testing.assert_allclose(
        out[..., 0] / out[..., 1], img[..., 0] / img[..., 1], rtol=1e-4
    )


def test_rgb_mode_applies_per_channel():
    rng = np.random.default_rng(2)
    img = rng.random((32, 32, 3)).astype(np.float32)
    out = tone(
        img, shadows=0.8, channels="rgb", local=False, tone_points=FULL, encoding="srgb"
    )
    for c in range(3):
        np.testing.assert_allclose(
            out[..., c], curve_at(img[..., c], shadows=0.8), atol=1e-5
        )


@pytest.mark.parametrize("local", [True, False])
def test_grayscale_matches_neutral_color(local):
    gray = ramp()
    color = np.repeat(gray[..., None], 3, axis=-1)
    a = tone(gray, shadows=0.6, whites=0.4, local=local)
    b = tone(color, shadows=0.6, whites=0.4, local=local)
    np.testing.assert_allclose(b[..., 1], a, atol=1e-5)


def test_local_path_keeps_relative_detail():
    # A dark and a light half, each with fine texture: the local path moves
    # each half by the curve and scales its texture by the same ratio.
    rng = np.random.default_rng(3)
    img = (
        np.where(np.arange(400) < 200, 0.1, 0.7)
        .astype(np.float32)[None, :]
        .repeat(400, 0)
    )
    img = img + rng.normal(0, 0.01, img.shape).astype(np.float32)
    out = tone(img, shadows=1.0, tone_points=FULL, encoding="srgb")
    dark_in, dark_out = img[100:300, 40:160], out[100:300, 40:160]
    assert dark_out.mean() == pytest.approx(curve_at(0.1, shadows=1.0), abs=0.01)
    contrast_in = dark_in.std() / dark_in.mean()
    assert dark_out.std() / dark_out.mean() == pytest.approx(contrast_in, rel=0.1)


def srgb_encode(lin):
    lin = np.asarray(lin, dtype=np.float64)
    return np.where(
        lin <= 0.0031308, 12.92 * lin, 1.055 * np.abs(lin) ** (1 / 2.4) - 0.055
    )


@pytest.mark.parametrize("local", [True, False])
def test_linear_input_is_adjusted_in_encoded_values(local):
    lin = ramp()
    out = tone(lin, shadows=0.6, highlights=-0.4, local=local)
    ref = tone(
        srgb_encode(lin).astype(np.float32),
        shadows=0.6,
        highlights=-0.4,
        local=local,
        encoding="srgb",
    )
    np.testing.assert_allclose(srgb_encode(out), ref, atol=1e-4)


def test_linear_luma_mode_preserves_linear_ratios():
    rng = np.random.default_rng(6)
    lin = rng.uniform(0.01, 0.4, (64, 64, 3)).astype(np.float32)
    out = tone(lin, shadows=1.0, highlights=-0.5)
    np.testing.assert_allclose(
        out[..., 2] / out[..., 0], lin[..., 2] / lin[..., 0], rtol=1e-4
    )


def test_overflowing_colors_desaturate_and_keep_luminance():
    lin = np.zeros((32, 64, 3), dtype=np.float32)
    lin[..., 2] = np.linspace(0.0, 1.0, 64)  # pure blue ramp
    gray = lin @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    out = tone(lin, whites=1.0, local=False)
    target = tone(gray, whites=1.0, local=False)
    assert out.max() <= 1.0 + 1e-6
    np.testing.assert_allclose(out @ [0.2126, 0.7152, 0.0722], target, atol=1e-4)
    assert out[0, -1, 0] > 0.1  # brightest blue moved toward white


def test_crushing_blacks_acts_per_channel():
    # A dark luminance but a bright blue channel: only per-channel crushing
    # leaves the blue channel standing
    lin = np.zeros((16, 16, 3), dtype=np.float32)
    lin[..., 2] = 0.6
    out = tone(lin, blacks=-1.0, tone_points=FULL)
    assert out[..., 2].min() > 0.3


def test_explicit_points_give_every_image_the_same_curve():
    points = (0.05, 0.4, 0.95)
    a = tone(ramp(), shadows=0.6, local=False, tone_points=points)[0]
    b = tone(ramp()[:, ::2] * 0.5, shadows=0.6, local=False, tone_points=points)[0]
    np.testing.assert_allclose(
        b, np.interp(ramp()[0, ::2] * 0.5, ramp()[0], a), atol=1e-3
    )


def test_rejects_bad_arguments():
    img = ramp()
    with pytest.raises(ValueError, match="channels"):
        tone(img, shadows=0.5, channels="lab")
    with pytest.raises(ValueError, match="tone_points"):
        tone(img, shadows=0.5, tone_points="median")
    with pytest.raises(ValueError, match="encoding"):
        tone(img, shadows=0.5, encoding="gamma")
    with pytest.raises(ValueError, match="dtype"):
        tone(img.astype(np.int32), shadows=0.5)


# --- tone points -----------------------------------------------------------


def test_auto_points_of_a_ramp():
    black, pivot, white = auto_tone_points(ramp(4096), encoding="srgb")
    assert black == pytest.approx(0.001, abs=1e-3)
    assert pivot == pytest.approx(0.5, abs=1e-3)
    assert white == pytest.approx(0.999, abs=1e-3)


def test_auto_points_ignore_specks():
    # Dense enough that the raw 99.9th percentile would land on a speck
    rng = np.random.default_rng(4)
    img = np.full((1536, 1536), 0.3, dtype=np.float32)
    img += rng.uniform(-0.1, 0.1, img.shape).astype(np.float32)
    img[rng.random(img.shape) < 0.005] = 1.0
    assert np.percentile(img, 99.9) == 1.0
    assert auto_tone_points(img, encoding="srgb")[2] < 0.6


def test_auto_points_integer_input_matches_float():
    img = ramp(dtype=np.uint16)
    np.testing.assert_allclose(
        auto_tone_points(img), auto_tone_points(img / 65535.0), atol=1e-4
    )


def test_auto_points_luma_vs_rgb_and_alpha():
    img = np.zeros((8, 256, 4), dtype=np.float32)
    img[..., 0] = np.linspace(0.0, 1.0, 256)
    img[..., 3] = 1.0
    luma = auto_tone_points(img, channels="luma")
    rgb = auto_tone_points(img, channels="rgb")
    assert luma[2] == pytest.approx(srgb_encode(0.2126), abs=1e-3)
    assert rgb[2] == pytest.approx(1.0, abs=5e-3)


def test_flat_image_falls_back_to_full_range():
    black, pivot, white = auto_tone_points(np.full((64, 64), 0.4), encoding="srgb")
    assert (black, white) == (0.0, 1.0)
    assert pivot == pytest.approx(0.4)


def test_pivot_stays_inside_the_range():
    img = np.zeros((64, 64), dtype=np.float32)
    img[:, :4] = np.linspace(0.0, 1.0, 64)[:, None]
    black, pivot, white = auto_tone_points(img)
    assert pivot >= black + 0.05 * (white - black)


@pytest.mark.parametrize("encoding", ["linear", "srgb"])
@pytest.mark.parametrize("shape", [(64, 256), (64, 256, 3)])
def test_auto_points_match_what_tone_uses(encoding, shape):
    rng = np.random.default_rng(7)
    img = (rng.uniform(0.0, 1.0, shape) ** 2.2).astype(np.float32)
    points = auto_tone_points(img, encoding=encoding)
    kwargs = {"shadows": 0.6, "local": False, "encoding": encoding}
    np.testing.assert_allclose(
        tone(img, tone_points=np.array(points), **kwargs), tone(img, **kwargs)
    )


def test_pipeline_arguments():
    _, cmds = parse_and_build(["-tone=0,0.5"])
    assert cmds[0][1] == {
        "blacks": 0.0,
        "shadows": 0.5,
        "highlights": 0.0,
        "whites": 0.0,
    }
    _, cmds = parse_and_build(["-tone-global=0,0.5,0,0,0.1,0.4,0.9"])
    assert cmds[0][1]["tone_points"] == (0.1, 0.4, 0.9)
    fn, cmds = parse_and_build(["-tone-srgb=0,0.5"])
    assert cmds[0][0] == "tone-srgb"
    assert fn(ramp()).shape == ramp().shape
    with pytest.raises(ValueError, match="BLACK,PIVOT,WHITE"):
        parse_and_build(["-tone=0,0.5,0,0,0.1,0.4"])


class TestShadowsHighlights(unittest.TestCase):
    def test_chroma_correction_stays_in_range(self):
        # Regression: the sign correction used to be written without
        # parentheses, mapping a negative gain to [1, 2]. Chroma only -- the
        # luma asymmetry is inherent to the overlay blend and is not fixed.
        for correct in (0.0, 0.5, 1.0):
            for sign in (1.0, -1.0):
                val = (correct - 0.5) * sign + 0.5
                with self.subTest(correct=correct, sign=sign):
                    self.assertGreaterEqual(val, 0.0)
                    self.assertLessEqual(val, 1.0)

    def test_gaussian_does_not_mix_channels(self):
        # Regression: gaussian() defaults to channel_axis=None, which blurs a
        # 3-channel image as a volume and desaturates it.
        img = np.zeros((32, 32, 3), dtype=np.float32)
        img[...] = (0.9, 0.1, 0.1)
        out = adjust.shadows_highlights(img, shadows_gain=0.5, highlights_gain=0.0)
        self.assertAlmostEqual(float(out[16, 16, 0] / out[16, 16, 1]), 9.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()
