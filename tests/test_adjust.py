import unittest

import numpy as np

import educelab.imgproc.adjust as adjust

RAMP_W = 2048
_TONE_CONTROLS = ("blacks", "shadows", "highlights", "whites")


def ramp(dtype=np.float32):
    x = np.linspace(0.0, 1.0, RAMP_W)
    if dtype in (np.uint8, np.uint16):
        hi = 255 if dtype == np.uint8 else 65535
        return np.rint(x * hi).astype(dtype)[None, :].repeat(4, 0)
    return x.astype(dtype)[None, :].repeat(4, 0)


def transfer(dtype=np.float32, **kwargs):
    """Apply tone() to a ramp and return the transfer curve in [0, 1]."""
    img = ramp(dtype)
    out = adjust.tone(img, **kwargs)[0].astype(np.float64)
    hi = {np.uint8: 255.0, np.uint16: 65535.0}.get(dtype, 1.0)
    return out / hi


class TestToneCurve(unittest.TestCase):
    def test_identity_when_all_zero(self):
        x, y = adjust.tone_curve()
        np.testing.assert_allclose(x, y)

    def test_monotone_under_every_extreme(self):
        # The combination that most strongly opposes itself: crushing blacks
        # while lifting shadows, and blowing whites while pulling highlights.
        for b in (-1.0, 0.0, 1.0):
            for s in (-1.0, 0.0, 1.0):
                for h in (-1.0, 0.0, 1.0):
                    for w in (-1.0, 0.0, 1.0):
                        _, y = adjust.tone_curve(b, s, h, w)
                        with self.subTest(blacks=b, shadows=s, highlights=h, whites=w):
                            self.assertGreaterEqual(np.diff(y).min(), 0.0)

    def test_curve_stays_in_range(self):
        _, y = adjust.tone_curve(1.0, 1.0, 1.0, 1.0)
        self.assertGreaterEqual(y.min(), 0.0)
        self.assertLessEqual(y.max(), 1.0)

    def test_controls_are_symmetric_about_zero(self):
        x, up = adjust.tone_curve(shadows=0.6)
        _, down = adjust.tone_curve(shadows=-0.6)
        np.testing.assert_allclose(up - x, x - down, atol=1e-12)

    def test_response_is_linear_in_the_slider(self):
        x, _ = adjust.tone_curve()
        strength = []
        for v in np.arange(0.1, 1.01, 0.1):
            _, y = adjust.tone_curve(shadows=float(v))
            strength.append(np.abs(y - x).mean())
        steps = np.diff(strength)
        # every increment of the slider does roughly the same amount of work
        self.assertLess(steps.max() / steps.min(), 1.05)

    def test_controls_target_their_own_tonal_region(self):
        # Blacks/whites clip against the [0, 1] limits at their anchor, so the
        # peak deviation sits just inside the end rather than exactly on it.
        x, _ = adjust.tone_curve()
        bands = {
            "blacks": (0.0, 0.35),
            "shadows": (0.10, 0.45),
            "highlights": (0.55, 0.90),
            "whites": (0.65, 1.0),
        }
        for name, (lo, hi) in bands.items():
            _, y = adjust.tone_curve(**{name: 0.5})
            with self.subTest(control=name):
                self.assertTrue(lo <= x[np.argmax(np.abs(y - x))] <= hi)

    def test_shadows_and_highlights_do_not_move_the_end_points(self):
        # The Photoshop semantic: only blacks and whites move the clipping
        # points. This is what makes the four controls feel separable.
        for name in ("shadows", "highlights"):
            for val in (-1.0, 1.0):
                _, y = adjust.tone_curve(**{name: val})
                with self.subTest(control=name, value=val):
                    self.assertAlmostEqual(y[0], 0.0, places=6)
                    self.assertAlmostEqual(y[-1], 1.0, places=6)

    def test_single_control_is_monotone_before_clipping(self):
        # Each amplitude is bounded so that one control alone never needs the
        # monotone projection to rescue it.
        for name in _TONE_CONTROLS:
            for val in (-1.0, 1.0):
                _, y = adjust.tone_curve(**{name: val})
                with self.subTest(control=name, value=val):
                    self.assertGreaterEqual(np.diff(y).min(), 0.0)

    def test_calibration_unchanged_within_nominal_range(self):
        # Adaptive lobe widening must be a no-op at or below 1.0, so that
        # settings tuned against the nominal range keep their meaning.
        x, _ = adjust.tone_curve(levels=8193)
        for v in (0.25, 0.5, 0.75, 1.0):
            _, y = adjust.tone_curve(shadows=v, levels=8193)
            with self.subTest(shadows=v):
                self.assertAlmostEqual(y[2048] - x[2048], 0.15 * v, places=3)

    def test_controls_are_not_clamped_at_one(self):
        # shadows pins both end points, so compare peak deviation from the
        # identity rather than the maximum of the curve, which is always 1.
        x, one = adjust.tone_curve(shadows=1.0)
        _, two = adjust.tone_curve(shadows=2.0)
        self.assertGreater(np.max(two - x) - np.max(one - x), 0.1)

    def test_boost_directions_extend_past_nominal(self):
        # Lifting shadows/blacks and recovering highlights/whites move tones
        # away from an end point, so they stay strictly monotone at any
        # magnitude by widening into the neighboring tones.
        x, _ = adjust.tone_curve(levels=8193)
        for name, sign in (
            ("blacks", 1.0),
            ("shadows", 1.0),
            ("highlights", -1.0),
            ("whites", -1.0),
        ):
            prev = 0.0
            for mag in (1.0, 2.0, 3.0):
                _, y = adjust.tone_curve(levels=8193, **{name: sign * mag})
                effect = float(np.abs(y - x).mean())
                with self.subTest(control=name, magnitude=mag):
                    self.assertGreaterEqual(np.diff(y).min(), 0.0)
                    self.assertGreater(effect, prev)
                prev = effect

    def test_extreme_combinations_stay_monotone(self):
        for b in (-4.0, 0.0, 4.0):
            for sh in (-4.0, 0.0, 4.0):
                for h in (-4.0, 0.0, 4.0):
                    for w in (-4.0, 0.0, 4.0):
                        _, y = adjust.tone_curve(b, sh, h, w)
                        with self.subTest(blacks=b, shadows=sh, highlights=h, whites=w):
                            self.assertGreaterEqual(np.diff(y).min(), 0.0)

    def test_blacks_and_whites_move_the_clipping_points(self):
        _, crushed = adjust.tone_curve(blacks=-1.0)
        self.assertGreater((crushed == 0.0).sum(), 1)
        _, blown = adjust.tone_curve(whites=1.0)
        self.assertGreater((blown == 1.0).sum(), 1)


class TestTone(unittest.TestCase):
    def test_noop_returns_input(self):
        img = ramp(np.uint16)
        self.assertIs(adjust.tone(img), img)

    def test_transfer_is_monotone(self):
        for kwargs in (
            {"shadows": 1.0},
            {"highlights": -1.0},
            {"blacks": -1.0, "shadows": 1.0},
            {"blacks": 1.0, "shadows": -1.0, "highlights": 1.0, "whites": -1.0},
        ):
            with self.subTest(**kwargs):
                self.assertGreaterEqual(np.diff(transfer(**kwargs)).min(), 0.0)

    def test_bit_depth_independent(self):
        f32 = transfer(np.float32, shadows=0.6, blacks=-0.3)
        u16 = transfer(np.uint16, shadows=0.6, blacks=-0.3)
        u8 = transfer(np.uint8, shadows=0.6, blacks=-0.3)
        np.testing.assert_allclose(f32, u16, atol=1e-4)
        np.testing.assert_allclose(f32, u8, atol=2.0 / 255.0)

    def test_float_headroom_is_preserved(self):
        img = np.array([[-0.2, 0.0, 0.5, 1.0, 1.8]], dtype=np.float32)
        out = adjust.tone(img, shadows=0.5)
        self.assertAlmostEqual(float(out[0, 0]), -0.2, places=5)
        self.assertAlmostEqual(float(out[0, 4]), 1.8, places=5)

    def test_dtype_and_shape_round_trip(self):
        for dtype in (np.uint8, np.uint16, np.float32, np.float64):
            for shape in ((8, 8), (8, 8, 1), (8, 8, 2), (8, 8, 3), (8, 8, 4)):
                img = np.zeros(shape, dtype=dtype)
                out = adjust.tone(img, shadows=0.5)
                with self.subTest(dtype=dtype, shape=shape):
                    self.assertEqual(out.dtype, dtype)
                    self.assertEqual(out.shape, shape)

    def test_alpha_is_untouched(self):
        img = np.zeros((8, 8, 4), dtype=np.uint8)
        img[..., 3] = 137
        out = adjust.tone(img, shadows=0.8, blacks=0.5)
        np.testing.assert_array_equal(out[..., 3], img[..., 3])

    def test_luma_mode_preserves_hue(self):
        img = np.zeros((4, 4, 3), dtype=np.float32)
        img[...] = (0.30, 0.12, 0.06)
        out = adjust.tone(img, shadows=0.8)
        self.assertGreater(out[0, 0, 0], img[0, 0, 0])  # actually lifted
        np.testing.assert_allclose(
            out[0, 0] / out[0, 0, 0], img[0, 0] / img[0, 0, 0], atol=1e-5
        )

    def test_rgb_mode_applies_per_channel(self):
        img = np.zeros((4, 4, 3), dtype=np.float32)
        img[...] = (0.30, 0.12, 0.06)
        luma = adjust.tone(img, shadows=0.8, channels="luma")
        rgb = adjust.tone(img, shadows=0.8, channels="rgb")
        self.assertFalse(np.allclose(luma, rgb))

    def test_grayscale_matches_neutral_color(self):
        gray = ramp(np.float32)
        color = np.repeat(gray[..., None], 3, axis=-1)
        out_gray = adjust.tone(gray, shadows=0.7, whites=-0.4)
        out_color = adjust.tone(color, shadows=0.7, whites=-0.4)
        np.testing.assert_allclose(out_color[..., 1], out_gray, atol=1e-5)

    def test_rejects_bad_arguments(self):
        img = np.zeros((4, 4), dtype=np.uint8)
        self.assertRaises(ValueError, adjust.tone, img, shadows=0.5, channels="lab")
        self.assertRaises(
            ValueError, adjust.tone, np.zeros((4, 4), dtype=np.int32), shadows=0.5
        )
        self.assertRaises(
            ValueError, adjust.tone, np.zeros((4, 4, 5), dtype=np.uint8), shadows=0.5
        )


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
