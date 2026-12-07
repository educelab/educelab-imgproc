import numpy as np
from skimage import color
from skimage.filters import gaussian
from skimage.restoration import denoise_bilateral

from educelab.imgproc.conversion import as_dtype
from educelab.imgproc.properties import dynamic_range


def brightness(image, val):
    """Adjust image brightness.

    :param image: Input image.
    :param val: Brightness adjustment factor in units of the image's
           dynamic range (+/-).
    :return: Brightness-adjusted image.
    """
    return image + val


def contrast(image, val: float):
    """Adjust image contrast.

    Note that this is a simple contrast adjustment that corresponds to the
    Legacy method in Photoshop.

    :param image: Input image.
    :param val: Contrast adjustment factor (+/-). Positive values increase
           contrast while negative values decrease contrast. Values below -1
           will invert the image.
    :return: Contrast-adjusted image.
    """
    val = val + 1.0
    return val * image + 0.5 * (1.0 - val)


def brightness_contrast(image: np.ndarray, b: float, c):
    """Apply a brightness-contrast adjustment.

    :param image: Input image.
    :param b: Brightness adjustment factor in units of the image's dynamic
           range (+/-).
    :param c: Contrast adjustment factor (+/-). Positives values increase
           contrast while negative values decrease contrast.
    :return: Brightness/contrast-adjusted image.
    """
    return contrast(brightness(image, b), c)


def exposure(image, val):
    """Increase image exposure.

    :param image: Input image.
    :param val: Exposure adjustment factor (+/-).
    :return: Exposure-adjusted image.
    """
    return image * 2**val


def shadows(image, val):
    """Image shadow adjustment.

    Adapted from an implementation by
    `HViktorTsoi <https://gist.github.com/HViktorTsoi/8e8b0468a9fb07842669aa368382a7df>`_.

    :param image: Input image.
    :param val: Shadow adjustment factor (+/-).
    :return: Exposure-adjusted image.
    """
    shadow_val = 1.0 + val / 100.0 * 2
    shadow_mid = 3.0 / 10.0
    shadow_region = np.clip(1.0 - image / shadow_mid, 0, 1)
    shadow_region[np.where(image >= shadow_mid)] = 0.0
    return (1.0 - shadow_region) * image + shadow_region * (
        1 - np.power(1.0 - np.clip(image, 0.0, 1.0), shadow_val)
    )


def shadows_highlights(
    img,
    shadows_gain,
    highlights_gain,
    blur_method="gaussian",
    whitepoint=0,
    compress=0.5,
    shadows_correct=1.0,
    highlights_correct=0.5,
    bilateral_radius: int | None = None,
    sigma: float = 25,
):
    """Image shadows and highlights correct. Ported from
    `darktable <https://docs.darktable.org/usermanual/3.8/en/module-reference/processing-modules/shadows-and-highlights/>`_.

    :param img: Input image
    :param shadows_gain: [-1, 1] Shadow adjustment. Note that the strength is
           quadratic in this value and the number of overlay passes is
           discrete, so the response is uneven across the range and the curve
           can invert near the extremes. See :py:func:`tone` for a monotone
           control with a linear response.
    :param highlights_gain: [-1, 1] Highlight adjustment. Quadratic, as
           :code:`shadows_gain`.

    .. note::
       The response is not symmetric about zero: the overlay blend at the heart
       of this operator can brighten a shadow by up to 2x but can only darken it
       toward 0, so a positive gain moves considerably more than the equivalent
       negative one. This is inherent to the algorithm, not a tuning choice.
       :py:func:`tone` is symmetric by construction.
    :param blur_method: 'bilateral' or 'gaussian'.
    :param whitepoint: [-1, 1] White point adjustment.
    :param compress: [0, 1] Controls effect on midtones. High values limit the
           effect to only the darkest and brightest values.
    :param shadows_correct: [0, 1] Controls saturation effect on adjusted shadows.
    :param highlights_correct: [0, 1] Controls saturation effect on adjusted highlights.
    :param sigma: (0, inf) Std. dev. for Gaussian blur filter. This is a
           *local* operator and the blur is what makes it local: small values
           make the blurred image approach the input, degenerating the effect
           into a global curve. Values on the order of tens of pixels are
           where it behaves as intended.
    :param bilateral_radius: [5, inf) Radius of Bilateral filter kernel.
    """
    # This function is a port of the shadows/highlights function from darktable:
    # https://github.com/darktable-org/darktable/blob/d2c11c4f54066afab21de1cbeb981275c53f0dfb/src/iop/shadhi.c#L343
    # This port is functionally identical to the darktable version, though we
    # rely on alternative methods for blurring the intensity map.

    if shadows_gain == 0.0 and highlights_gain == 0.0:
        return img

    out_dtype = img.dtype
    in_2d = False
    if img.ndim == 2:
        in_2d = True
        img = img[..., None]
    cns = img.shape[-1]
    img = as_dtype(img, np.float32)

    # split channels
    img_in, a = None, None
    if cns == 1:
        img_in = img
    elif cns == 2:
        img_in, a = img[..., 0:1], img[..., 1:2]
    elif cns == 3:
        img_in = img
    elif cns == 4:
        img_in, a = img[..., :3], img[..., 3:4]
    else:
        raise ValueError(f"unsupported number of channels: {cns}")

    # Gray to RGB
    if img_in.shape[2] == 1:
        img_in = np.concatenate((img_in,) * 3, axis=-1)

    # blur in Gray/RGB (out)
    if blur_method == "bilateral":
        win_size = None
        if bilateral_radius is not None:
            win_size = 2 * bilateral_radius
        img_out = denoise_bilateral(
            img_in, win_size=win_size, sigma_spatial=1, channel_axis=-1
        )
    elif blur_method == "gaussian":
        img_out = gaussian(img_in, sigma=sigma, channel_axis=-1)
    else:
        raise ValueError(f"unsupported blur method: {blur_method}")

    # convert to LAB
    img_in = color.rgb2lab(img_in)
    img_out = color.rgb2lab(img_out)

    # adjust params
    shadows_gain = 2.0 * shadows_gain
    highlights_gain = 2.0 * highlights_gain
    whitepoint = max(1.0 - whitepoint / 10.0, 0.01)
    compress = np.clip(compress, 0, 0.99)
    # NB: the parenthesization matters. darktable computes
    # (ccorrect - 0.5) * sign(gain) + 0.5, which keeps the result in [0, 1] for
    # either sign of the gain. Dropping the parentheses maps a negative gain to
    # [1, 2], pushing the chroma blend out of range. This affects chroma only;
    # the luma response is untouched by these parameters.
    shadows_correct = (shadows_correct - 0.5) * np.sign(shadows_gain) + 0.5
    highlights_correct = (highlights_correct - 0.5) * np.sign(-highlights_gain) + 0.5
    low_approx = 0.000001

    # useful constants
    min_l, max_l = 0.0, 1.0
    min_ab, max_ab = -1.0, 1.0
    halfmax = 0.5
    doublemax = 2.0

    # invert and desaturate the blurred image
    img_out[..., 0] = 100.0 - img_out[..., 0]
    img_out[..., 1:3] = 0.0

    # normalize LAB values
    ta = img_in / np.array([100.0, 128.0, 128.0], np.float32)
    tb = img_out / np.array([100.0, 128.0, 128.0], np.float32)

    # scale w.r.t. whitepoint adjustment
    ta[..., 0] = np.where(ta[..., 0] > 0, ta[..., 0] / whitepoint, ta[..., 0])
    tb[..., 0] = np.where(tb[..., 0] > 0, tb[..., 0] / whitepoint, tb[..., 0])

    # overlay highlights
    highlights2 = highlights_gain * highlights_gain
    highlights_xform = np.clip(1.0 - tb[..., 0] / (1.0 - compress), 0.0, 1.0)
    iters = 0
    while highlights2 > 0.0:
        la = ta[..., 0]
        lb = (tb[..., 0] - halfmax) * np.sign(-highlights_gain) * np.sign(
            max_l - la
        ) + halfmax

        abs_la = np.abs(la)
        abs_la[abs_la == 0] = np.finfo(np.float32).eps
        lref = np.where(abs_la > low_approx, 1.0 / abs_la, 1.0 / low_approx)
        lref = np.copysign(lref, la)
        abs_la = np.abs(1 - la)
        abs_la[abs_la == 0] = np.finfo(np.float32).eps
        href = np.where(abs_la > low_approx, 1.0 / abs_la, 1.0 / low_approx)
        href = np.copysign(href, 1.0 - la)

        chunk = min(highlights2, 1.0)
        optrans = chunk * highlights_xform
        highlights2 -= 1.0

        # luma
        ta_cond = np.where(
            la > halfmax,
            max_l - (max_l - doublemax * (la - halfmax)) * (max_l - lb),
            doublemax * la * lb,
        )
        ta[..., 0] = la * (1.0 - optrans) + ta_cond * optrans
        ta[..., 0] = np.clip(ta[..., 0], min_l, max_l)

        # chroma
        chroma_factor = (
            ta[..., 0] * lref * (1.0 - highlights_correct)
            + (1.0 - ta[..., 0]) * href * highlights_correct
        )
        ta[..., 1:3] = (
            ta[..., 1:3] * (1.0 - optrans[..., None])
            + (ta[..., 1:3] + tb[..., 1:3])
            * chroma_factor[..., None]
            * optrans[..., None]
        )
        ta[..., 1:3] = np.clip(ta[..., 1:3], min_ab, max_ab)
        iters += 1

    # overlay shadows
    shadows2 = shadows_gain * shadows_gain
    shadows_xform = np.clip(
        tb[..., 0] / (1.0 - compress) - compress / (1.0 - compress), 0.0, 1.0
    )
    iters = 0
    while shadows2 > 0.0:
        la = ta[..., 0]
        lb = (tb[..., 0] - halfmax) * np.sign(shadows_gain) * np.sign(
            max_l - la
        ) + halfmax

        abs_la = np.abs(la)
        abs_la[abs_la == 0] = np.finfo(np.float32).eps
        lref = np.where(abs_la > low_approx, 1.0 / abs_la, 1.0 / low_approx)
        lref = np.copysign(lref, la)
        abs_la = np.abs(1 - la)
        abs_la[abs_la == 0] = np.finfo(np.float32).eps
        href = np.where(abs_la > low_approx, 1 / abs_la, 1.0 / low_approx)
        href = np.copysign(href, 1.0 - la)

        chunk = min(shadows2, 1.0)
        optrans = chunk * shadows_xform
        shadows2 -= 1.0

        # luma
        ta_cond = np.where(
            la > halfmax,
            max_l - (max_l - doublemax * (la - halfmax)) * (max_l - lb),
            doublemax * la * lb,
        )
        ta[..., 0] = la * (1.0 - optrans) + ta_cond * optrans
        ta[..., 0] = np.clip(ta[..., 0], min_l, max_l)

        # chroma
        chroma_factor = ta[..., 0] * lref * shadows_correct + (
            1.0 - ta[..., 0]
        ) * href * (1.0 - shadows_correct)
        ta[..., 1:3] = (
            ta[..., 1:3] * (1.0 - optrans[..., None])
            + (ta[..., 1:3] + tb[..., 1:3])
            * chroma_factor[..., None]
            * optrans[..., None]
        )
        ta[..., 1:3] = np.clip(ta[..., 1:3], min_ab, max_ab)
        iters += 1

    output = ta * [100.0, 128.0, 128.0]
    output = color.lab2rgb(output)

    # convert back to output
    if cns == 1:
        idx = 0 if in_2d else slice(0, 1)
        output = output[..., idx]
    elif cns == 2:
        output = np.concatenate([output[..., 0:1], a], axis=-1)
    elif cns == 3:
        # nothing to do
        pass
    elif cns == 4:
        output = np.concatenate([output, a], axis=-1)
    else:
        raise ValueError(f"unsupported number of channels: {cns}")

    # convert to output dtype
    output = as_dtype(output, dtype=out_dtype)
    return output


#: Rec. 709 luma coefficients, used to derive the tone channel for color input.
_LUMA_REC709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

#: Below this luma the ratio :code:`out / in` is undefined and the tone
#: adjustment is applied as a neutral offset instead.
_LUMA_EPS = 1e-6

#: Percentiles that set the black and white points for :code:`tone_range="auto"`.
_TONE_AUTO_PERCENTILES = (0.1, 99.9)

#: Below this span, an automatic tone range falls back to the full range so a
#: nearly flat image doesn't get an extreme curve.
_TONE_MIN_SPAN = 0.05

#: Raised-cosine basis for the tone controls, as
#: :code:`name: (center, width_low, width_high, amplitude, free_lobe)`. The
#: lobes are mirrored about 0.5 so that blacks/whites and shadows/highlights are
#: reflections of one another, and the amplitude is how far a slider of 1.0
#: moves the curve at its center.
#:
#: Shadows and highlights fall to zero exactly at 0 and 1, so they never move
#: the end points -- that is what blacks and whites are for, and it is what
#: makes the four controls feel separable.
#:
#: :code:`free_lobe` names the side facing the interior of the range, away from
#: the end point the control is anchored to. Only the *falling* side of a bump
#: can cancel the identity slope, and which side that is depends on the sign of
#: the control, so the free lobe is the one that may be widened to buy range.
#: See :py:func:`_tone_lobes`.
_TONE_BASIS = {
    "blacks": (0.00, 0.35, 0.35, 0.20, "high"),
    "shadows": (0.25, 0.25, 0.50, 0.15, "high"),
    "highlights": (0.75, 0.50, 0.25, 0.15, "low"),
    "whites": (1.00, 0.35, 0.35, 0.20, "low"),
}


def _tone_lobes(val, width_low, width_high, amplitude, free_lobe):
    """Widen a bump's free lobe just enough to keep the control monotone at
    :code:`val`, and return the lobe widths to use.

    A raised-cosine lobe of width :code:`w` and height :code:`h` has a peak
    slope of :code:`h * (pi / 2) / w`, so it cancels the identity once that
    exceeds 1. Rather than cap the control there, widen the lobe to the smallest
    width that keeps the peak slope at 1. Within the range where the control was
    already monotone this is a no-op, so the calibration at moderate settings is
    untouched; past it, pushing harder spreads the effect further into the
    neighboring tones instead of flattening them.

    Only the falling side can cancel the slope: for a positive control that is
    the high lobe, for a negative one the low lobe. Widening is possible only
    when that side is also the free one. When it is not, the control is pushing
    tones toward the end point it is anchored to, and the flattening that
    eventually results is the black crush or highlight blowout being asked for.
    """
    needed = abs(val) * amplitude * np.pi / 2.0
    if val > 0.0 and free_lobe == "high":
        width_high = max(width_high, needed)
    elif val < 0.0 and free_lobe == "low":
        width_low = max(width_low, needed)
    return width_low, width_high


def _tone_bump(x, center, width_low, width_high):
    """Raised-cosine bump. Peaks at 1 at :code:`center` and falls to 0 at
    :code:`center - width_low` and :code:`center + width_high`, with a
    continuous first derivative at both joins."""
    width = np.where(x < center, width_low, width_high)
    u = np.clip((x - center) / width, -1.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * u))


def tone_curve(
    blacks=0.0,
    shadows=0.0,
    highlights=0.0,
    whites=0.0,
    levels=4096,
    tone_range=(0.0, 1.0),
):
    """Build the intensity transfer function applied by :py:func:`tone`.

    The curve is the identity plus one raised-cosine bump per control, then
    projected onto the monotone non-decreasing functions. Useful on its own for
    plotting or for feeding :py:func:`educelab.imgproc.curves`.

    The bumps are laid out over :code:`tone_range`, the image's black and white
    points, and scaled to its span, so each control acts on the same part of
    the image's own tonal range whatever that range is. Outside it the curve
    continues with slope 1 from its end values, so tones beyond the points move
    with their neighbors rather than jumping.

    :param blacks: Black point adjustment. Negative crushes blacks, positive
           lifts them.
    :param shadows: Shadow adjustment.
    :param highlights: Highlight adjustment.
    :param whites: White point adjustment. Positive blows out whites, negative
           pulls them in.
    :param levels: Number of samples used to represent the curve.
    :param tone_range: :code:`(black_point, white_point)` in [0, 1].
    :return: :code:`(x, y)`, each of shape :code:`(levels,)`, sampling the
             curve over the normalized intensity domain [0, 1].

    The controls are nominally [-1, 1] but are not clamped, and 1.0 is a
    calibration point rather than a limit. Pushing past it keeps working: the
    directions that move tones away from an end point (lifting shadows,
    recovering highlights, lifting blacks, pulling in whites) stay strictly
    monotone at any magnitude, spreading further into the neighboring tones as
    they go. The directions that push tones *into* an end point eventually
    flatten against it, which is the black crush or highlight blowout being
    asked for.
    """
    lo, hi = _check_tone_range(tone_range)
    span = hi - lo
    x = np.linspace(0.0, 1.0, levels, dtype=np.float64)
    u = np.clip((x - lo) / span, 0.0, 1.0)
    y = x.copy()
    for name, val in (
        ("blacks", blacks),
        ("shadows", shadows),
        ("highlights", highlights),
        ("whites", whites),
    ):
        if val == 0.0:
            continue
        center, width_low, width_high, amplitude, free = _TONE_BASIS[name]
        width_low, width_high = _tone_lobes(val, width_low, width_high, amplitude, free)
        y += span * val * amplitude * _tone_bump(u, center, width_low, width_high)

    # Project onto the monotone non-decreasing functions so that no combination
    # of controls can invert the tone ordering. Flat runs are exactly the
    # clipped regions produced by strong blacks/whites settings. Unlike
    # re-integrating a clamped derivative, a running maximum leaves the curve
    # untouched wherever it was already monotone.
    np.maximum.accumulate(y, out=y)
    np.clip(y, 0.0, 1.0, out=y)
    return x, y


def _check_tone_range(tone_range):
    lo, hi = (float(v) for v in tone_range)
    if not 0.0 <= lo < hi <= 1.0:
        raise ValueError(f"tone_range must satisfy 0 <= lo < hi <= 1: {tone_range}")
    return lo, hi


def auto_tone_range(image, channels="luma"):
    """Black and white points for :py:func:`tone`, from the image's 0.1st and
    99.9th percentiles.

    :py:func:`tone` calls this when :code:`tone_range="auto"`. Call it directly
    to compute the points once, for example on a reference capture, and pass
    them to every image in a set so they all get the same curve.

    :param image: Input image, as accepted by :py:func:`tone`.
    :param channels: As for :py:func:`tone`. In :code:`'luma'` mode the points
           come from the luma of color input; otherwise from all channel values.
    :return: :code:`(black_point, white_point)` in [0, 1]. A span under 0.05
             returns :code:`(0.0, 1.0)`.
    """
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[-1] in (2, 4):
        image = image[..., :-1]

    # Percentiles are stable on a subsample; keep it near a million values
    step = max(1, int(np.sqrt(image.shape[0] * image.shape[1] / 1e6)))
    sample = image[::step, ::step]

    if channels == "luma" and sample.ndim == 3 and sample.shape[-1] == 3:
        values = _to_unit(sample) @ _LUMA_REC709
    else:
        values = _to_unit(sample)
    lo, hi = np.percentile(values, _TONE_AUTO_PERCENTILES)
    lo, hi = float(np.clip(lo, 0.0, 1.0)), float(np.clip(hi, 0.0, 1.0))
    if hi - lo < _TONE_MIN_SPAN:
        return 0.0, 1.0
    return lo, hi


def _eval_tone_curve(values, curve_x, curve_y):
    """Evaluate a tone curve for normalized float values. Values outside
    [0, 1] are carried through by the curve's endpoint offset rather than
    clipped, so float images keep their headroom."""
    inside = np.clip(values, 0.0, 1.0)
    return np.interp(inside, curve_x, curve_y) + (values - inside)


def _tone_lut(dtype, curve_x, curve_y):
    """Sample a tone curve at every level an integer dtype can represent."""
    hi = float(dynamic_range(dtype)[1])
    levels = np.arange(hi + 1.0, dtype=np.float64) / hi
    lut = np.rint(np.interp(levels, curve_x, curve_y) * hi)
    return lut.astype(dtype)


def _to_unit(image):
    """Normalize an image to float32 over a [0, 1] reference range. Unlike
    :py:func:`educelab.imgproc.as_dtype`, float input is not clipped."""
    hi = float(dynamic_range(image)[1])
    work = image.astype(np.float64 if image.dtype == np.float64 else np.float32)
    if hi != 1.0:
        work /= hi
    return work


def _from_unit(work, dtype):
    """Convert a [0, 1]-referred float image back to :code:`dtype`."""
    hi = float(dynamic_range(dtype)[1])
    if hi == 1.0:
        return work.astype(dtype, copy=False)
    return np.rint(np.clip(work, 0.0, 1.0) * hi).astype(dtype)


def _tone_levels(values, dtype, curve_x, curve_y):
    """Apply a tone curve to every channel independently."""
    if dtype in (np.uint8, np.uint16):
        return _tone_lut(dtype, curve_x, curve_y)[values]
    return _eval_tone_curve(values, curve_x, curve_y).astype(dtype)


def _tone_luma(rgb, dtype, curve_x, curve_y):
    """Apply a tone curve to the luma of an RGB image, scaling the triplet by
    the resulting ratio so that hue and saturation are preserved."""
    work = _to_unit(rgb)
    luma = work @ _LUMA_REC709
    mapped = _eval_tone_curve(luma, curve_x, curve_y)

    # Where luma is ~0 the ratio is undefined and the pixel carries no hue, so
    # apply the adjustment as a neutral offset instead.
    scalable = np.abs(luma) > _LUMA_EPS
    scale = np.where(scalable, mapped / np.where(scalable, luma, 1.0), 1.0)
    offset = np.where(scalable, 0.0, mapped)
    out = work * scale[..., None].astype(work.dtype) + offset[..., None].astype(
        work.dtype
    )
    return _from_unit(out, dtype)


def tone(
    image,
    blacks=0.0,
    shadows=0.0,
    highlights=0.0,
    whites=0.0,
    channels="luma",
    levels=4096,
    tone_range="auto",
):
    """Blacks/shadows/highlights/whites tone adjustment, in the manner of the
    Photoshop Camera Raw basic panel.

    Each control adds a smooth bump to the intensity transfer function, centered
    on the tonal region it names. Unlike :py:func:`shadows_highlights`, this is
    a global operator: the curve is monotone by construction, so no combination
    of settings can invert the tone ordering or solarize the image, and it
    produces no halos. The controls respond linearly and symmetrically, their
    meaning does not depend on the input bit depth, and they are not clamped to
    [-1, 1] -- see :py:func:`tone_curve`.

    Blacks and whites move the clipping points. Pushed hard, they flatten the
    curve against 0 or 1, which crushes or blows the corresponding end.

    By default the controls are laid out over the image's own tonal range (see
    :py:func:`auto_tone_range`), as in Camera Raw, so they act the same on a
    low-contrast capture as on a full-range one. That makes the curve depend on
    the image: to give a set of images the same curve, compute the range once
    and pass it explicitly.

    Color input is handled by applying the curve to Rec. 709 luma and scaling
    each pixel's triplet by the resulting ratio, which preserves hue and
    saturation. No color space conversion is performed and no transfer function
    is assumed, so linear-light data is adjusted in linear light. Grayscale
    input is adjusted directly. An alpha channel is passed through untouched.

    :param image: Input image. uint8, uint16, float32, or float64, with 1, 2, 3,
           or 4 channels.
    :param blacks: Black point adjustment. Negative crushes blacks, positive
           lifts them. Nominally [-1, 1], but not clamped -- see
           :py:func:`tone_curve` for the behavior past 1.0.
    :param shadows: Shadow adjustment. Nominally [-1, 1], not clamped.
    :param highlights: Highlight adjustment. Nominally [-1, 1], not clamped.
    :param whites: White point adjustment. Positive blows out whites, negative
           pulls them in. Nominally [-1, 1], not clamped.
    :param channels: How color input is handled. :code:`'luma'` applies the
           curve to luma and preserves hue and saturation. :code:`'rgb'` applies
           it to each channel independently, in the manner of Photoshop Levels,
           which increases saturation as contrast increases and can shift hue.
           Ignored for grayscale input.
    :param levels: Number of samples used to represent the curve. Integer input
           is mapped through an exact lookup table regardless of this value.
    :param tone_range: Black and white points the controls are laid out over.
           :code:`'auto'` (default) uses :py:func:`auto_tone_range`,
           :code:`'full'` uses (0, 1), or pass :code:`(black, white)` in [0, 1].
    :return: Tone-adjusted image, in the input dtype.
    """
    if channels not in ("luma", "rgb"):
        raise ValueError(f"unsupported channels mode: {channels}")
    if isinstance(tone_range, str) and tone_range not in ("auto", "full"):
        raise ValueError(f"unsupported tone_range: {tone_range}")

    if blacks == 0.0 and shadows == 0.0 and highlights == 0.0 and whites == 0.0:
        return image

    image = np.asarray(image)
    dtype = image.dtype
    if dtype not in (np.uint8, np.uint16, np.float32, np.float64):
        raise ValueError(f"unsupported dtype: {dtype}")

    in_2d = image.ndim == 2
    cns = 1 if in_2d else image.shape[-1]

    # split off alpha
    alpha = None
    if in_2d or cns in (1, 3):
        img_in = image
    elif cns == 2:
        img_in, alpha = image[..., 0:1], image[..., 1:2]
    elif cns == 4:
        img_in, alpha = image[..., :3], image[..., 3:4]
    else:
        raise ValueError(f"unsupported number of channels: {cns}")

    if tone_range == "auto":
        tone_range = auto_tone_range(image, channels)
    elif tone_range == "full":
        tone_range = (0.0, 1.0)
    curve_x, curve_y = tone_curve(
        blacks, shadows, highlights, whites, levels, tone_range
    )

    if channels == "luma" and img_in.ndim == 3 and img_in.shape[-1] == 3:
        output = _tone_luma(img_in, dtype, curve_x, curve_y)
    else:
        output = _tone_levels(img_in, dtype, curve_x, curve_y)

    if alpha is not None:
        output = np.concatenate([output, alpha], axis=-1)
    return output
