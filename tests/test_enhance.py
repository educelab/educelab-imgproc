import numpy as np
import pytest

from educelab.imgproc import as_dtype, dstretch
from educelab.imgproc.pipeline import parse_and_build


def correlated_image(shape=(64, 64), seed=0):
    """RGB image whose channels are strongly correlated, as in a faded scan."""
    rng = np.random.default_rng(seed)
    base = rng.random(shape)
    noise = rng.normal(scale=0.05, size=(*shape, 3))
    weights = np.array([0.9, 0.6, 0.3])
    offsets = np.array([0.05, 0.2, 0.35])
    return (base[..., None] * weights + offsets + noise).astype(np.float32)


def channel_stats(image):
    a = image.reshape(-1, image.shape[-1]).astype(np.float64)
    return a.mean(axis=0), a.std(axis=0, ddof=1), np.corrcoef(a, rowvar=False)


@pytest.mark.parametrize("mode", ["correlation", "covariance"])
def test_output_is_decorrelated_and_keeps_channel_stats(mode):
    image = correlated_image()
    mean, sigma, corr = channel_stats(image)
    assert corr[0, 1] > 0.9

    out_mean, out_sigma, out_corr = channel_stats(dstretch(image, mode=mode))
    np.testing.assert_allclose(out_mean, mean, atol=1e-5)
    np.testing.assert_allclose(out_sigma, sigma, rtol=1e-4)
    np.testing.assert_allclose(out_corr, np.eye(3), atol=1e-4)


def test_targets_scalar_and_per_channel():
    image = correlated_image()
    out = dstretch(image, target_mean=0.5, target_sigma=[0.1, 0.2, 0.3])
    out_mean, out_sigma, _ = channel_stats(out)
    np.testing.assert_allclose(out_mean, 0.5, atol=1e-5)
    np.testing.assert_allclose(out_sigma, [0.1, 0.2, 0.3], rtol=1e-4)


def test_uncorrelated_input_is_unchanged():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(4096, 3))
    a -= a.mean(axis=0)
    # Whiten exactly, then give each channel its own scale and offset
    u, _, vt = np.linalg.svd(a, full_matrices=False)
    a = (u @ vt) * [0.1, 0.2, 0.05] + [0.3, 0.5, 0.7]
    image = a.reshape(64, 64, 3)
    np.testing.assert_allclose(dstretch(image), image, atol=1e-10)


def test_dtype_and_shape():
    image = correlated_image()
    out = dstretch(image)
    assert out.shape == image.shape
    assert out.dtype == np.float32

    u8 = (np.clip(image, 0, 1) * 255).round().astype(np.uint8)
    out = dstretch(u8)
    assert out.dtype == np.float64
    assert out.mean() < 1.0  # converted to float scale first


@pytest.mark.parametrize(
    "image",
    [np.zeros((8, 8)), np.zeros((8, 8, 1)), np.zeros((8, 8, 2))],
    ids=["2d", "one-channel", "gray-alpha"],
)
def test_needs_multiple_channels(image):
    with pytest.raises(ValueError, match="two color channels"):
        dstretch(image)


@pytest.mark.parametrize("dtype", [np.float32, np.uint8])
def test_alpha_passes_through(dtype):
    rgb = correlated_image()
    alpha = np.linspace(0, 1, rgb[..., 0].size).reshape(*rgb.shape[:2], 1)
    rgba = np.concatenate([rgb, alpha.astype(np.float32)], axis=-1)
    if dtype == np.uint8:
        rgba = (np.clip(rgba, 0, 1) * 255).round().astype(np.uint8)
    out = dstretch(rgba)
    assert out.shape == rgba.shape
    np.testing.assert_allclose(out[..., :3], dstretch(rgba[..., :3]))
    np.testing.assert_allclose(out[..., 3:], as_dtype(rgba[..., 3:], out.dtype))


def test_constant_channel_raises():
    image = correlated_image()
    image[..., 1] = 0.5
    with pytest.raises(ValueError, match="vary"):
        dstretch(image)


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="mode"):
        dstretch(correlated_image(), mode="pca")


def test_perfectly_correlated_channels_stay_finite():
    image = correlated_image()
    image[..., 2] = image[..., 0] * 0.5 + 0.1
    assert np.isfinite(dstretch(image)).all()


@pytest.mark.parametrize(
    ("cmd", "mode"),
    [("-dstretch", "correlation"), ("-dstretch=covariance", "covariance")],
)
def test_pipeline_command(cmd, mode):
    image = correlated_image()
    fn, cmds = parse_and_build([cmd])
    assert cmds == [("dstretch", {"mode": mode})]
    np.testing.assert_allclose(fn(image), dstretch(image, mode=mode))


def test_pipeline_rejects_unknown_mode():
    with pytest.raises(ValueError, match="mode"):
        parse_and_build(["-dstretch=pca"])


@pytest.mark.parametrize(
    ("image", "match"),
    [
        (np.array([[[0.1, 0.2, 0.3]]]), "two pixels"),
        (np.where(np.eye(8)[..., None], np.nan, correlated_image((8, 8))), "finite"),
    ],
    ids=["one-pixel", "nan"],
)
def test_degenerate_input_raises(image, match):
    with pytest.raises(ValueError, match=match):
        dstretch(image)
