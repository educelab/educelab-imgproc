import numpy as np
from scipy import ndimage, sparse
from skimage.filters import unsharp_mask

sharpen = unsharp_mask
"""Image sharpen using unsharp masking.

See: `skimage.filters.unsharp_mask() <https://scikit-image.org/docs/stable/api/skimage.filters.html#skimage.filters.unsharp_mask>`_
"""


def guided_filter(image, radius, eps, guide=None, subsample=1):
    """Edge-preserving smoothing with the guided filter (He, Sun and Tang,
    2013).

    Each output pixel is a local linear function of the guide,
    :code:`a * guide + b`, fitted over a box of the given radius. Where the
    guide's local variance is well above :code:`eps` the output follows its
    edges; where it is well below, the output is the local mean. With no guide,
    the image guides itself.

    :code:`subsample` enables the fast guided filter (He and Sun, 2015): the
    coefficients are fitted on a block-averaged copy and bilinearly upsampled,
    so the cost is roughly that of reading the image once. Edges still come
    from the full-resolution guide. At a factor of 8 on a 45 MP image this is
    about 50 ms; the result differs from the exact filter only in how sharply
    the smoothing follows very fine edges.

    :param image: Float image, 2-D or :code:`(H, W, C)`. Channels are filtered
           independently.
    :param radius: Box radius in full-resolution pixels.
    :param eps: Regularization, in squared intensity units. Edges with a local
           variance much smaller than this are smoothed over.
    :param guide: 2-D float guide image, the same height and width as
           :code:`image`. Defaults to the image (each channel guides itself).
    :param subsample: Integer block size for the fast approximation. 1 computes
           the exact filter.
    :return: Filtered image, float32, the same shape as :code:`image`.
    """
    image = np.asarray(image, dtype=np.float32)
    if image.ndim == 3:
        return np.stack(
            [
                guided_filter(image[..., c], radius, eps, guide, subsample)
                for c in range(image.shape[-1])
            ],
            axis=-1,
        )
    if image.ndim != 2:
        raise ValueError(f"unsupported image shape: {image.shape}")
    self_guided = guide is None
    guide = image if self_guided else np.asarray(guide, dtype=np.float32)
    if guide.shape != image.shape:
        raise ValueError(f"guide shape {guide.shape} != image shape {image.shape}")
    if radius < 1 or eps <= 0:
        raise ValueError("radius must be >= 1 and eps > 0")

    h, w = image.shape
    s = max(1, min(int(subsample), h, w))
    g_lo = _block_mean(guide, s)
    p_lo = g_lo if self_guided else _block_mean(image, s)
    r = max(1, round(radius / s))

    mean_g, mean_p = _box(g_lo, r), _box(p_lo, r)
    cov = _box(g_lo * p_lo, r) - mean_g * mean_p
    var = _box(g_lo * g_lo, r) - mean_g * mean_g
    a = cov / (var + eps)
    b = mean_p - a * mean_g
    a, b = _box(a, r), _box(b, r)
    if s > 1:
        a, b = _upsample(a, h, w, s), _upsample(b, h, w, s)
    return a * guide + b


def _box(x, r):
    return ndimage.uniform_filter(x, 2 * r + 1, mode="reflect")


def _block_mean(x, s):
    if s == 1:
        return x
    hh, ww = x.shape[0] // s, x.shape[1] // s
    return x[: hh * s, : ww * s].reshape(hh, s, ww, s).mean(axis=(1, 3))


def _interp_matrix(n_out, n_in, s):
    """Sparse bilinear weights from block centers back to full-resolution
    pixels. Rows past the last whole block reuse its edge value."""
    pos = (np.arange(n_out) + 0.5) / s - 0.5
    pos = np.clip(pos, 0, n_in - 1)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_in - 1)
    f = (pos - i0).astype(np.float32)
    rows = np.repeat(np.arange(n_out), 2)
    cols = np.stack([i0, i1], axis=1).ravel()
    vals = np.stack([1 - f, f], axis=1).ravel()
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n_out, n_in))


def _upsample(x, h, w, s):
    # Separable: interpolate columns, then rows
    cols = _interp_matrix(w, x.shape[1], s) @ x.T
    return np.asarray(_interp_matrix(h, x.shape[0], s) @ cols.T, dtype=np.float32)
