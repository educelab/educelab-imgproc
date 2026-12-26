import numpy as np
import pytest

from educelab.imgproc.conversion import as_dtype, uint_to_dtype


@pytest.mark.parametrize(
    ("value", "dtype", "expected"),
    [
        (0.5, np.float32, 128),  # 127.5 rounds half to even
        (0.502, np.float32, 128),
        (0.498, np.float32, 127),
        (32768, np.uint16, 128),  # 127.502
        (32767, np.uint16, 127),  # 127.498
        (0.0, np.float64, 0),
        (1.0, np.float64, 255),
    ],
)
def test_narrowing_to_uint8_rounds(value, dtype, expected):
    image = np.array([value], dtype=dtype)
    assert as_dtype(image, np.uint8)[0] == expected


def test_narrowing_has_no_mean_bias():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 65536, size=100_000, dtype=np.uint16)
    out = as_dtype(image, np.uint8).astype(np.float64)
    exact = image.astype(np.float64) / 257
    assert abs((out - exact).mean()) < 0.01


def test_float_to_uint16_rounds():
    image = np.array([0.5], dtype=np.float32)
    assert as_dtype(image, np.uint16)[0] == 32768  # 32767.5


@pytest.mark.parametrize("source", [np.float32, np.float64])
@pytest.mark.parametrize("target", [np.uint8, np.uint16])
def test_nan_becomes_zero_only_for_integer_output(source, target):
    image = np.array([np.nan, -np.inf, 0.5, np.inf], dtype=source)
    maximum = np.iinfo(target).max
    with np.errstate(invalid="raise"):
        converted = as_dtype(image, target)
    np.testing.assert_array_equal(converted, [0, 0, (maximum + 1) // 2, maximum])
    assert np.isnan(image[0])
    other_float = np.float32 if source == np.float64 else np.float64
    assert np.isnan(as_dtype(image, other_float)[0])


def test_float_out_of_range_is_clipped():
    image = np.array([-0.5, 1.5], dtype=np.float32)
    np.testing.assert_array_equal(as_dtype(image, np.uint8), [0, 255])


def test_uint8_round_trips_through_float():
    image = np.arange(256, dtype=np.uint8)
    for dtype in (np.float32, np.float64):
        np.testing.assert_array_equal(as_dtype(as_dtype(image, dtype), np.uint8), image)


def test_uint16_round_trips_through_float32():
    image = np.arange(65536, dtype=np.uint16)
    np.testing.assert_array_equal(
        as_dtype(as_dtype(image, np.float32), np.uint16), image
    )


def test_widening_uint8_to_uint16_is_exact():
    image = np.arange(256, dtype=np.uint8)
    np.testing.assert_array_equal(
        as_dtype(image, np.uint16), image.astype(np.uint16) * 257
    )


def test_float_output_is_not_rounded():
    image = np.array([127], dtype=np.uint8)
    assert as_dtype(image, np.float64)[0] == pytest.approx(127 / 255)


def test_uint_to_dtype_rounds_12_bit_to_uint8():
    image = np.array([2048], dtype=np.uint16)  # 127.53 in 8 bits
    assert uint_to_dtype(image, 12, np.uint8)[0] == 128


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_uint_to_dtype_clips_above_effective_range(dtype):
    image = np.array([4095, 5000], dtype=np.uint16)
    np.testing.assert_array_equal(uint_to_dtype(image, 12, dtype), [1.0, 1.0])
