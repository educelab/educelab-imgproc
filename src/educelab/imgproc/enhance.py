from collections.abc import Sequence

import numpy as np
from scipy.interpolate import CubicSpline
from skimage import exposure

from educelab.imgproc.conversion import as_dtype

List2F = Sequence[float, float, ...]

clahe = exposure.equalize_adapthist
"""Contrast limited adaptive histogram equalization (CLAHE).

See: `skimage.exposure.equalize_adapthist() <https://scikit-image.org/docs/stable/api/skimage.exposure.html#skimage.exposure.equalize_adapthist>`_
"""

clip = np.clip
"""Clip image values to a range."""


def curves(image, x, y=None, **kwargs):
    """Cubic spline curves enhancement, aka Photoshop Curves.

    Constructs and applies a cubic spline intensity transfer function to the
    input image.

    :param image: Input image
    :param x: If shape (n,), the spline knot positions in the input intensity
           domain (a.k.a. the independent variables). If shape (n, 2), then
           a list of pairs defining the spline knot positions in both the input
           and output domains.
    :param y: If provided, an array_like of shape (n,) corresponding to spline
           knot positions in the output intensity range (a.k.a. the dependent
           variables). Required if x has shape (n,).
    :param kwargs: Extra kwargs passed to
           `scipy.interpolate.CubicSpline() <https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html>`_.
    :return: The enhanced image.
    """
    if not isinstance(x, np.ndarray):
        x = np.array(x)

    if x.ndim == 0 or x.ndim > 2:
        raise ValueError("x must be of shape (n,) or (n, 2)")

    if y is None:
        if x.shape[-1] != 2:
            raise ValueError("missing y of shape (n,) or x of shape (n, 2)")
        y = x[..., 1]
        x = x[..., 0]
    else:
        y = np.array(y)
        if x.ndim != 1 or y.ndim != 1:
            raise ValueError("x and y must be of shape (n,)")
        elif x.shape != y.shape:
            raise ValueError("x and y do not have the same length n")

    # default kwargs
    defaults = {"bc_type": "natural"}
    kwargs = defaults | kwargs

    return CubicSpline(x, y, **kwargs)(image)


def stretch(image, a_min, a_max, **kwargs):
    """Linearly rescale the provided min/max range to the dynamic range of the
    image.
    """
    return exposure.rescale_intensity(image, in_range=(a_min, a_max), **kwargs)


def stretch_percentile(image, min_perc, max_perc, **kwargs):
    """Linearly rescale the provided percentile range to the dynamic range of
    the image.
    """
    min_val = np.percentile(image, min_perc)
    max_val = np.percentile(image, max_perc)
    return exposure.rescale_intensity(image, in_range=(min_val, max_val), **kwargs)


def stretch_binned_percentile(
    image, percent: float | List2F | None = None, bins=256, **kwargs
):
    """Alternative version of
    :func:`~educelab.imgproc.enhance.stretch_percentile` that uses percentiles
    calculated from intensity binning.
    """
    if percent is None:
        percent = (0.35, 0.35)
    elif isinstance(percent, float):
        percent = (percent, percent)
    elif isinstance(percent, tuple):
        pass
    else:
        raise ValueError(
            f"unsupported type {type(percent)}, must be "
            f"[float, Sequence[float, float], None]"
        )

    # calculate histogram
    hist, edges = np.histogram(image, bins=bins)

    # find the lower and upper bins which saturate clip_% pixels low and high
    threshold = int(image.size * percent[0] / 200.0)
    c = (np.cumsum(hist) < threshold).argmin()
    threshold = int(image.size * percent[1] / 200.0)
    d = bins - 1 - (np.cumsum(hist[::-1]) < threshold).argmin()

    # convert the bin to a low and high pixel value
    c = edges[0] + c * (edges[1] - edges[0])
    d = edges[0] + d * (edges[1] - edges[0])

    # rescale and return
    return exposure.rescale_intensity(image, in_range=(c, d), **kwargs)


def dstretch(
    image,
    mode: str = "correlation",
    target_mean: float | Sequence[float] | None = None,
    target_sigma: float | Sequence[float] | None = None,
) -> np.ndarray:
    """Decorrelation stretch, as described by Gillespie, Kahle & Walker
    (`1986 <https://doi.org/10.1016/0034-4257(86)90044-1>`_).

    Removes the correlation between channels, then gives each channel the
    target mean and standard deviation. This exaggerates subtle color
    differences while keeping hues close to the original. The modes and
    defaults match MATLAB's
    `decorrstretch <https://www.mathworks.com/help/images/ref/decorrstretch.html>`_,
    so results are comparable.

    The result is not clipped and often falls outside [0, 1]. Follow it with
    :py:func:`clip` or a contrast stretch such as :py:func:`stretch_percentile`.

    :param image: Image with channels on the last axis (at least two color
        channels). As elsewhere in the library, the last of 2 or 4 channels is
        alpha: it is passed through unchanged, so gray+alpha is rejected.
        Integer images are converted to float first.
    :param mode: ``"correlation"`` (default) standardizes the channels before
        decorrelating, so channels with large variance don't dominate.
        ``"covariance"`` decorrelates the raw channels.
    :param target_mean: Output mean, per channel or one value for all.
        Defaults to the input's channel means.
    :param target_sigma: Output standard deviation, per channel or one value
        for all. Defaults to the input's channel standard deviations.
    :return: Float image with the same shape as the input.
    """
    if mode not in ("correlation", "covariance"):
        raise ValueError(f"Unsupported dstretch mode: {mode}")
    alpha = None
    if image.ndim == 3 and image.shape[-1] in (2, 4):
        image, alpha = image[..., :-1], image[..., -1:]
    if image.ndim < 3 or image.shape[-1] < 2:
        raise ValueError("dstretch requires at least two color channels")

    if np.issubdtype(image.dtype, np.floating):
        out_dtype = image.dtype
    else:
        image = as_dtype(image, np.float64)
        alpha = None if alpha is None else as_dtype(alpha, np.float64)
        out_dtype = np.float64

    channels = image.shape[-1]
    a = image.reshape(-1, channels).astype(np.float64)
    if a.shape[0] < 2:
        raise ValueError("dstretch requires at least two pixels")
    if not np.isfinite(a).all():
        raise ValueError("dstretch requires finite pixel values")
    mean = a.mean(axis=0)
    cov = np.cov(a, rowvar=False)
    sigma = np.sqrt(np.diag(cov))
    if np.any(sigma == 0):
        raise ValueError("dstretch requires every channel to vary")

    mat = cov / np.outer(sigma, sigma) if mode == "correlation" else cov

    # Symmetric whitening along the principal axes; a floor on the
    # eigenvalues keeps perfectly correlated channels finite.
    eigval, eigvec = np.linalg.eigh(mat)
    eigval = np.maximum(eigval, np.finfo(np.float64).eps * eigval.max())
    t = eigvec @ np.diag(1 / np.sqrt(eigval)) @ eigvec.T
    if mode == "correlation":
        t = t / sigma

    tgt_mean = mean if target_mean is None else target_mean
    tgt_sigma = sigma if target_sigma is None else target_sigma
    tgt_mean = np.broadcast_to(np.asarray(tgt_mean, dtype=np.float64), (channels,))
    tgt_sigma = np.broadcast_to(np.asarray(tgt_sigma, dtype=np.float64), (channels,))
    t = tgt_sigma[:, None] * t

    b = tgt_mean + (a - mean) @ t.T
    out = b.reshape(image.shape).astype(out_dtype)
    if alpha is not None:
        out = np.concatenate([out, alpha.astype(out_dtype)], axis=-1)
    return out
