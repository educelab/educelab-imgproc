from importlib.metadata import PackageNotFoundError, version

from .adjust import (
    auto_tone_points,
    brightness,
    brightness_contrast,
    contrast,
    exposure,
    shadows,
    shadows_highlights,
    tone,
    tone_curve,
)
from .conversion import as_dtype, uint_to_dtype
from .correction import flatfield_correction, gamma_correction, normalize
from .enhance import (
    clahe,
    clip,
    curves,
    dstretch,
    stretch,
    stretch_binned_percentile,
    stretch_percentile,
)
from .filters import guided_filter, sharpen
from .properties import dynamic_range

__all__ = [
    "as_dtype",
    "auto_tone_points",
    "brightness",
    "brightness_contrast",
    "clahe",
    "clip",
    "contrast",
    "curves",
    "dstretch",
    "dynamic_range",
    "exposure",
    "flatfield_correction",
    "gamma_correction",
    "guided_filter",
    "normalize",
    "shadows",
    "shadows_highlights",
    "sharpen",
    "stretch",
    "stretch_binned_percentile",
    "stretch_percentile",
    "tone",
    "tone_curve",
    "uint_to_dtype",
]

try:
    __version__ = version("educelab-imgproc")
except PackageNotFoundError:
    __version__ = "0.0.0"
