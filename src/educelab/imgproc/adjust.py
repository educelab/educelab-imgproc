import numpy as np
from skimage import color
from skimage.filters import gaussian
from skimage.restoration import denoise_bilateral

from educelab.imgproc.conversion import as_dtype
from educelab.imgproc.filters import guided_filter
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

    .. note::
       The response is not symmetric about zero: the overlay blend at the heart
       of this operator can brighten a shadow by up to 2x but can only darken it
       toward 0, so a positive gain moves considerably more than the equivalent
       negative one. This is inherent to the algorithm, not a tuning choice.
       :py:func:`tone` is symmetric by construction.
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
    # As in darktable, (ccorrect - 0.5) * sign(gain) + 0.5 keeps the chroma
    # blend in [0, 1] for either sign; without the parentheses a negative gain
    # maps it to [1, 2].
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


# Blacks/shadows/highlights/whites tone controls. The response curves were
# measured from Camera Raw 19.0 on synthetic ramps and real scans; see
# docs/research/camera-raw-tone.md for how and what was found.
_LUMA_REC709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_LUMA_EPS = 1e-6

#: Long side of the block-averaged copy used for statistics and the base layer.
_STATS_SIDE = 768
_AUTO_PERCENTILES = (0.1, 99.9)
_MIN_SPAN = 0.05
_LEVELS = 4096

#: Base layer for the local path: guided filter radius as a fraction of the
#: long side, and its regularization.
_BASE_RADIUS = 0.05
_BASE_EPS = 0.2**2
_MAX_GAIN = 8.0

# Shadows and highlights: measured change at slider 0.5 and 1.0, on a tone axis
# that puts the black point at 0, the pivot at 0.5 and the white point at 1.
_V = np.array(
    [0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 1]
)
# fmt: off
_SHADOWS = {
    1: ([.003, .040, .069, .099, .105, .104, .088, .067, .037, .030, .023, .015, .007, .003, .001, 0],
        [.010, .130, .213, .256, .252, .242, .194, .141, .073, .059, .045, .029, .014, .006, .002, 0]),
    -1: ([-.001, -.017, -.035, -.052, -.067, -.076, -.073, -.059, -.036, -.030, -.023, -.015, -.007, -.003, -.001, 0],
         [-.001, -.019, -.046, -.081, -.105, -.126, -.133, -.112, -.070, -.061, -.047, -.031, -.014, -.007, -.002, 0]),
}
_HIGHLIGHTS = {
    1: ([0, .001, .002, .006, .010, .014, .021, .029, .037, .069, .089, .097, .075, .043, .018, .001],
        [0, .001, .005, .012, .021, .029, .044, .060, .073, .135, .167, .155, .088, .046, .019, .001]),
    -1: ([0, -.001, -.002, -.006, -.010, -.013, -.020, -.028, -.036, -.071, -.096, -.112, -.101, -.079, -.053, -.029],
         [0, -.001, -.004, -.011, -.019, -.026, -.040, -.054, -.070, -.141, -.196, -.236, -.225, -.180, -.127, -.075]),
}
# fmt: on
#: The effect shrinks with the tonal span as :code:`span ** k`.
_SPAN_EXPONENT = {("s", 1): 2.5, ("s", -1): 2.5, ("h", 1): 1.25, ("h", -1): 1.0}

# Lifting blacks and pulling in whites are fixed curves on absolute intensity.
_X = np.array(
    [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 1]
)
# fmt: off
_BLACKS_UP = ([0, .007, .014, .026, .038, .042, .041, .038, .028, .019, .010, .003, .001, 0, 0],
              [.001, .017, .031, .057, .079, .084, .081, .071, .052, .033, .017, .005, .002, 0, 0])
_WHITES_DOWN = ([0, 0, 0, -.001, -.004, -.009, -.016, -.027, -.036, -.044, -.050, -.047, -.033, -.016, -.001],
                [0, 0, 0, -.001, -.004, -.010, -.019, -.033, -.048, -.065, -.086, -.103, -.089, -.050, -.003])
# fmt: on

# Crushing blacks and pushing whites move the clipping points: how far, by
# slider magnitude. The black point is absolute; the white point scales with
# the image's range.
_CLIP_T = [0, 0.25, 0.5, 0.75, 1]
_BLACK_POINT = [0, 0.032, 0.067, 0.127, 0.229]
_WHITE_POINT = [0, 0.016, 0.053, 0.116, 0.208]
_WHITE_HEADROOM = 0.8


def _amount(t, tables, grid, at):
    """Interpolate a measured change at slider magnitude :code:`t` through 0,
    0.5 and 1.0, continuing the 0.5-to-1.0 slope past 1."""
    t50, t100 = (np.interp(at, grid, np.asarray(tab)) for tab in tables)
    if t <= 0.5:
        return t50 * (t / 0.5)
    return t50 + (t100 - t50) * ((t - 0.5) / 0.5)


def _extrapolate(t, xs, ys):
    if t <= xs[-1]:
        return float(np.interp(t, xs, ys))
    slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    return ys[-1] + slope * (t - xs[-1])


def _check_points(tone_points):
    black, pivot, white = (float(v) for v in tone_points)
    if not 0.0 <= black < pivot < white <= 1.0:
        raise ValueError(
            f"tone_points must satisfy 0 <= black < pivot < white <= 1: {tone_points}"
        )
    return black, pivot, white


def _shadows_highlights_curve(x, shadows, highlights, points):
    """Shadows and highlights as a monotone curve over :code:`x`."""
    black, pivot, white = points
    span = white - black
    u = np.clip((x - black) / span, 0.0, 1.0)
    p = (pivot - black) / span
    v = np.where(u < p, 0.5 * u / p, 0.5 + 0.5 * (u - p) / (1.0 - p))
    y = x.copy()
    for key, val, tables in (("s", shadows, _SHADOWS), ("h", highlights, _HIGHLIGHTS)):
        if val:
            sign = 1 if val > 0 else -1
            k = _SPAN_EXPONENT[(key, sign)]
            y += span**k * _amount(abs(val), tables[sign], _V, v)
    return np.maximum.accumulate(y)


def _blacks_whites_curve(x, blacks, whites, points):
    """Blacks and whites as a monotone curve over :code:`x` in [0, 1]."""
    black, _, white = points
    span = white - black
    y = x.copy()
    if blacks > 0:
        y += _amount(blacks, _BLACKS_UP, _X, x)
    if whites < 0:
        y += _amount(-whites, _WHITES_DOWN, _X, x)
    if blacks < 0:
        b = min(_extrapolate(-blacks, _CLIP_T, _BLACK_POINT), 0.999)
        gamma = 1.0 + 0.1 * min(-blacks, 1.0)
        y = np.clip((y - b) / (1.0 - b), 0.0, None) ** gamma
    if whites > 0:
        reach = span + _WHITE_HEADROOM * (1.0 - white)
        w = max(white - reach * _extrapolate(whites, _CLIP_T, _WHITE_POINT), 1e-3)
        gamma = 1.0 + 0.15 * min(whites, 1.0) ** 2
        y = 1.0 - np.clip(1.0 - y / w, 0.0, None) ** gamma
    return np.clip(np.maximum.accumulate(y), 0.0, 1.0)


def tone_curve(
    blacks=0.0,
    shadows=0.0,
    highlights=0.0,
    whites=0.0,
    tone_points=(0.0, 0.5, 1.0),
    levels=4096,
):
    """The transfer function :py:func:`tone` applies with :code:`local=False`
    to sRGB-encoded grayscale input. Linear and color input go through extra
    steps (see :py:func:`tone`), so for those it is only the core curve.

    Useful for plotting, or for feeding :py:func:`educelab.imgproc.curves`.
    The curve is monotone non-decreasing for any settings.

    :param blacks: As for :py:func:`tone`.
    :param shadows: As for :py:func:`tone`.
    :param highlights: As for :py:func:`tone`.
    :param whites: As for :py:func:`tone`.
    :param tone_points: :code:`(black, pivot, white)` in [0, 1], as returned by
           :py:func:`auto_tone_points`.
    :param levels: Number of samples.
    :return: :code:`(x, y)`, each of shape :code:`(levels,)`, over [0, 1].
    """
    points = _check_points(tone_points)
    x = np.linspace(0.0, 1.0, levels)
    y = _shadows_highlights_curve(x, shadows, highlights, points)
    y = np.interp(
        np.clip(y, 0.0, 1.0), x, _blacks_whites_curve(x, blacks, whites, points)
    )
    return x, y


def _lookup(values, lut):
    """Linear interpolation into a curve sampled uniformly over [0, 1]. Much
    faster than :code:`np.interp` on large images."""
    n = lut.size - 1
    pos = np.clip(values, 0.0, 1.0) * n
    i = np.minimum(pos.astype(np.int32), n - 1)
    pos -= i
    lo = lut[i]
    return lo + pos * (lut[i + 1] - lo)


def _block_mean(x, s):
    if s == 1:
        return x
    hh, ww = x.shape[0] // s, x.shape[1] // s
    return x[: hh * s, : ww * s].reshape(hh, s, ww, s, *x.shape[2:]).mean(axis=(1, 3))


def _stats_factor(shape):
    s = int(np.ceil(max(shape[0], shape[1]) / _STATS_SIDE))
    return max(1, min(s, shape[0], shape[1]))


def _to_unit(image):
    """Normalize to float32 over a [0, 1] reference range. Float input is not
    clipped."""
    hi = float(dynamic_range(image)[1])
    work = image.astype(np.float64 if image.dtype == np.float64 else np.float32)
    if hi != 1.0:
        work /= hi
    return work


def _from_unit(work, dtype):
    hi = float(dynamic_range(dtype)[1])
    if hi == 1.0:
        return work.astype(dtype, copy=False)
    return np.rint(np.clip(work, 0.0, 1.0) * hi).astype(dtype)


def _split_alpha(image):
    if image.ndim == 2 or image.shape[-1] in (1, 3):
        return image, None
    if image.shape[-1] == 2:
        return image[..., 0:1], image[..., 1:2]
    if image.shape[-1] == 4:
        return image[..., :3], image[..., 3:4]
    raise ValueError(f"unsupported number of channels: {image.shape[-1]}")


def auto_tone_points(image, channels="luma", encoding="linear"):
    """Black point, pivot and white point for :py:func:`tone`.

    The black and white points are the 0.1st and 99.9th percentiles, and the
    pivot is the median, all measured on a block-averaged copy of the image no
    larger than 768 pixels on a side, so isolated specks don't set them. The
    pivot is kept at least 5% of the range from either end. Like the curves,
    they are measured on sRGB-encoded values.

    :py:func:`tone` calls this with :code:`tone_points="auto"`. Call it
    directly to compute the points once, for example on a reference capture,
    and pass them to every image in a set so they all get the same response.

    :param image: Input image, as accepted by :py:func:`tone`.
    :param channels: As for :py:func:`tone`. In :code:`'luma'` mode the points
           come from the luminance of color input; otherwise from all channel
           values.
    :param encoding: As for :py:func:`tone`. Use the same value you pass there.
    :return: :code:`(black, pivot, white)` in [0, 1]. If the black and white
             points are closer than 0.05, they fall back to 0 and 1.
    """
    if encoding not in ("linear", "srgb"):
        raise ValueError(f"unsupported encoding: {encoding}")
    image, _ = _split_alpha(np.asarray(image))
    values, _, _ = _tone_values(_to_unit(image), channels, encoding == "linear")
    return _points_from(values)


def _tone_values(work, channels, linear):
    """The sRGB-encoded values the curves act on: luminance for color input in
    :code:`'luma'` mode, otherwise the channels. Also returns the linear image
    and its luminance in :code:`'luma'` mode, else None."""
    if channels == "luma" and work.ndim == 3 and work.shape[-1] == 3:
        lin = work if linear else _srgb_decode(work)
        luminance = lin @ _LUMA_REC709.astype(work.dtype)
        return _srgb_encode(luminance), lin, luminance
    return (_srgb_encode(work) if linear else work), None, None


def _points_from(work):
    small = np.clip(_block_mean(work, _stats_factor(work.shape)), 0.0, 1.0)
    black, white = (float(v) for v in np.percentile(small, _AUTO_PERCENTILES))
    if white - black < _MIN_SPAN:
        black, white = 0.0, 1.0
    margin = 0.05 * (white - black)
    pivot = min(max(float(np.median(small)), black + margin), white - margin)
    return black, pivot, white


def _srgb_encode(lin):
    """sRGB transfer function, extended linearly below 0 and by the power law
    above 1."""
    power = 1.055 * np.maximum(lin, 0.0031308) ** (1 / 2.4) - 0.055
    return np.where(lin <= 0.0031308, 12.92 * lin, power).astype(lin.dtype, copy=False)


def _srgb_decode(enc):
    power = ((np.maximum(enc, 0.04045) + 0.055) / 1.055) ** 2.4
    return np.where(enc <= 0.04045, enc / 12.92, power).astype(enc.dtype, copy=False)


def _fit_gamut(rgb, luminance):
    """Pull channels toward gray, keeping luminance, until none exceeds 1.
    Pixels whose luminance is itself above 1 (float headroom) are left alone."""
    # Elementwise maximum is much faster than reducing a length-3 axis
    peak = np.maximum(np.maximum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
    over = (peak > 1.0) & (luminance <= 1.0)
    if not over.any():
        return rgb
    sub, y = rgb[over], luminance[over][:, None]
    s = np.clip((1.0 - y) / np.maximum(peak[over][:, None] - y, 1e-6), 0.0, 1.0)
    rgb[over] = y + s * (sub - y)
    return rgb


def _crush_blacks(lin, blacks, points):
    """Move the black point on each linear channel independently. The curve
    is defined on encoded values, so it's composed into one linear-domain
    table."""
    x = np.linspace(0.0, 1.0, _LEVELS)
    enc = _blacks_whites_curve(_srgb_encode(x), blacks, 0.0, points)
    lut = _srgb_decode(enc).astype(lin.dtype)
    inside = np.clip(lin, 0.0, 1.0)
    return _lookup(inside, lut) + (lin - inside)


def _tone_plane(plane, settings, points, local):
    """Apply the controls to one [0, 1]-referred channel. Values outside
    [0, 1] keep their excess, so float headroom survives."""
    blacks, shadows, highlights, whites = settings
    inside = np.clip(plane, 0.0, 1.0)
    x = np.linspace(0.0, 1.0, _LEVELS)
    sh = _shadows_highlights_curve(x, shadows, highlights, points)
    bw = _blacks_whites_curve(x, blacks, whites, points)
    lut_dtype = np.float64 if plane.dtype == np.float64 else np.float32

    if local and (shadows or highlights):
        # Move the smooth base layer along the curve and scale the detail by
        # the same ratio, so texture keeps its contrast relative to its base.
        h, w = inside.shape
        s = _stats_factor(inside.shape)
        radius = max(1.0, _BASE_RADIUS * max(h, w))
        base = guided_filter(inside, radius, _BASE_EPS, subsample=s)
        moved = _lookup(base, sh.astype(np.float32))
        gain = np.clip((moved + 1e-3) / (base + 1e-3), 0.0, _MAX_GAIN)
        out = np.clip(moved + (inside - base) * gain, 0.0, 1.0)
        out = _lookup(out, bw.astype(lut_dtype))
    else:
        curve = np.interp(np.clip(sh, 0.0, 1.0), x, bw)
        out = _lookup(inside, curve.astype(lut_dtype))
    return (out + (plane - inside)).astype(plane.dtype, copy=False)


def tone(
    image,
    blacks=0.0,
    shadows=0.0,
    highlights=0.0,
    whites=0.0,
    channels="luma",
    local=True,
    tone_points="auto",
    encoding="linear",
):
    """Blacks/shadows/highlights/whites tone adjustment, calibrated to match
    the Photoshop Camera Raw basic panel.

    A slider value of 1.0 corresponds to Camera Raw's 100. The controls are not
    clamped: past 1.0 they continue at the slope between 0.5 and 1.0.

    - **Shadows** and **highlights** lift or lower tones on either side of a
      pivot, the image's median tone by default. With :code:`local=True` they
      act on a smooth, edge-preserving base layer and scale the detail on top
      by the same ratio, so lifting shadows brightens dark regions without
      flattening their texture. With :code:`local=False` the same response is
      applied as a single global curve, which is faster and the same for every
      pixel of a given value.
    - **Blacks** and **whites** pushed outward move the clipping points,
      crushing blacks or blowing out whites. Pulled inward they apply fixed,
      broad curves that lift the darks or compress the lights.

    The shadows/highlights response is laid out over the image's own black
    point, pivot and white point (see :py:func:`auto_tone_points`), so it acts
    similarly on a low-contrast capture and a full-range one. That makes the
    result depend on the image: to treat a set of images alike, compute the
    points once and pass them explicitly.

    The curves act on sRGB-encoded values, where they were measured, so linear
    input is encoded first and decoded afterward. Color input is adjusted
    through its Rec. 709 luminance, and each pixel is scaled by the luminance
    ratio in linear light, which preserves hue and saturation. As in Camera
    Raw, a color pushed past full scale is desaturated toward white rather
    than clipped, and crushing blacks acts on each channel. No other color
    space conversion is performed. An alpha channel is passed through
    untouched.

    :param image: Input image. uint8, uint16, float32, or float64, with 1, 2, 3,
           or 4 channels. Float values outside [0, 1] keep their excess.
    :param blacks: Negative crushes blacks, positive lifts them.
    :param shadows: Positive lifts shadows, negative deepens them.
    :param highlights: Negative recovers highlights, positive brightens them.
    :param whites: Positive blows out whites, negative pulls them in.
    :param channels: :code:`'luma'` preserves hue and saturation.
           :code:`'rgb'` adjusts each channel independently, which increases
           saturation as contrast increases and can shift hue. Ignored for
           grayscale input.
    :param local: Apply shadows and highlights through a base layer (default)
           rather than a global curve. Blacks and whites are always global.
    :param encoding: :code:`'linear'` (default) for linear-light input such as
           flatfielded captures, or :code:`'srgb'` for gamma-encoded images.
           Other gamma-encoded spaces (Adobe RGB, gamma 2.2) are close enough
           to treat as :code:`'srgb'`.
    :param tone_points: :code:`'auto'` (default) uses
           :py:func:`auto_tone_points`; :code:`'full'` uses (0, 0.5, 1); or pass
           :code:`(black, pivot, white)` in [0, 1].
    :return: Tone-adjusted image, in the input dtype.
    """
    if channels not in ("luma", "rgb"):
        raise ValueError(f"unsupported channels mode: {channels}")
    if isinstance(tone_points, str) and tone_points not in ("auto", "full"):
        raise ValueError(f"unsupported tone_points: {tone_points}")
    if encoding not in ("linear", "srgb"):
        raise ValueError(f"unsupported encoding: {encoding}")
    settings = (blacks, shadows, highlights, whites)
    if not any(settings):
        return image

    image = np.asarray(image)
    dtype = image.dtype
    if dtype not in (np.uint8, np.uint16, np.float32, np.float64):
        raise ValueError(f"unsupported dtype: {dtype}")
    img_in, alpha = _split_alpha(image)

    work = _to_unit(img_in)
    linear = encoding == "linear"
    values, lin, luminance = _tone_values(work, channels, linear)
    use_luma = lin is not None

    if not isinstance(tone_points, str):
        points = _check_points(tone_points)
    elif tone_points == "full":
        points = (0.0, 0.5, 1.0)
    else:
        points = _points_from(values)

    if use_luma:
        # Camera Raw crushes blacks per channel; everything else follows
        # luminance, with out-of-range colors desaturated rather than clipped.
        luma_settings = (max(blacks, 0.0), shadows, highlights, whites)
        mapped = _tone_plane(values, luma_settings, points, local)
        target = _srgb_decode(mapped)
        # Where luminance is ~0 or negative there is no hue to keep; use gray
        dark = luminance <= _LUMA_EPS
        out = lin * (target / np.where(dark, 1.0, luminance))[..., None]
        if dark.any():
            out[dark] = target[dark][:, None]
        out = _fit_gamut(out, target)
        if blacks < 0:
            out = _crush_blacks(out, blacks, points)
        out = out if linear else _srgb_encode(out)
    else:
        if values.ndim == 2:
            mapped = _tone_plane(values, settings, points, local)
        else:
            mapped = np.stack(
                [
                    _tone_plane(values[..., c], settings, points, local)
                    for c in range(values.shape[-1])
                ],
                axis=-1,
            )
        out = _srgb_decode(mapped) if linear else mapped
    out = _from_unit(out.astype(work.dtype, copy=False), dtype)

    if alpha is not None:
        out = np.concatenate([out, alpha], axis=-1)
    return out
