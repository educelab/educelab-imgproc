import numpy as np
import pytest

from educelab.imgproc import guided_filter


def reference_guided_filter(p, guide, r, eps):
    """Direct per-window least squares, for small images."""
    h, w = p.shape
    a = np.zeros_like(p)
    b = np.zeros_like(p)
    pi = np.pad(guide, r, mode="symmetric")
    pp = np.pad(p, r, mode="symmetric")
    for y in range(h):
        for x in range(w):
            gw = pi[y : y + 2 * r + 1, x : x + 2 * r + 1]
            pw = pp[y : y + 2 * r + 1, x : x + 2 * r + 1]
            cov = (gw * pw).mean() - gw.mean() * pw.mean()
            a[y, x] = cov / (gw.var() + eps)
            b[y, x] = pw.mean() - a[y, x] * gw.mean()
    a = np.pad(a, r, mode="symmetric")
    b = np.pad(b, r, mode="symmetric")
    k = 2 * r + 1
    mean = np.lib.stride_tricks.sliding_window_view
    return mean(a, (k, k)).mean((-1, -2)) * guide + mean(b, (k, k)).mean((-1, -2))


def test_exact_filter_matches_reference():
    rng = np.random.default_rng(0)
    p = rng.random((24, 30)).astype(np.float32)
    g = rng.random((24, 30)).astype(np.float32)
    out = guided_filter(p, 2, 0.01, guide=g)
    np.testing.assert_allclose(out, reference_guided_filter(p, g, 2, 0.01), atol=1e-4)


def test_constant_image_is_unchanged():
    img = np.full((64, 80), 0.37, dtype=np.float32)
    for s in (1, 4):
        np.testing.assert_allclose(
            guided_filter(img, 8, 0.01, subsample=s), 0.37, atol=1e-6
        )


def test_preserves_strong_edges_and_smooths_texture():
    rng = np.random.default_rng(1)
    step = (
        np.where(np.arange(256) < 128, 0.2, 0.8)
        .astype(np.float32)[None, :]
        .repeat(128, 0)
    )
    img = step + rng.normal(0, 0.01, step.shape).astype(np.float32)
    out = guided_filter(img, 8, 0.01)
    assert np.abs(out[:, 124] - 0.2).max() < 0.05
    assert np.abs(out[:, 132] - 0.8).max() < 0.05
    assert out[:, 20:100].std() < img[:, 20:100].std() / 3


@pytest.mark.parametrize("shape", [(200, 300), (203, 301)])
def test_subsampled_filter_approximates_exact(shape):
    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    img = (0.5 + 0.3 * np.sin(xx / 25.0) * np.cos(yy / 30.0)).astype(np.float32)
    img += rng.normal(0, 0.02, shape).astype(np.float32)
    exact = guided_filter(img, 16, 0.01)
    fast = guided_filter(img, 16, 0.01, subsample=4)
    assert fast.shape == img.shape
    assert np.abs(fast - exact).mean() < 0.005


def test_channels_are_filtered_independently():
    rng = np.random.default_rng(3)
    img = rng.random((40, 50, 3)).astype(np.float32)
    out = guided_filter(img, 3, 0.02)
    for c in range(3):
        np.testing.assert_allclose(
            out[..., c], guided_filter(img[..., c], 3, 0.02), atol=1e-6
        )


def test_rejects_bad_arguments():
    img = np.zeros((16, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="guide shape"):
        guided_filter(img, 2, 0.01, guide=np.zeros((8, 8)))
    with pytest.raises(ValueError, match="radius"):
        guided_filter(img, 0, 0.01)
