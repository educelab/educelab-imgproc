from __future__ import annotations

import argparse
import textwrap
from collections.abc import Callable
from functools import partial

from educelab.cmdparse import parse, parse_parameter_list
from numpy.typing import ArrayLike

from .adjust import brightness_contrast, exposure, shadows, shadows_highlights, tone
from .correction import gamma_correction, normalize
from .enhance import clahe, clip, curves, dstretch, stretch, stretch_percentile
from .filters import sharpen

CommandStrList = list[str]
Command = tuple[str, dict]
CommandList = list[Command]
Pipeline = Callable[[ArrayLike], ArrayLike]

_fn_map = {
    "brightness-contrast": brightness_contrast,
    "clahe": clahe,
    "clip": clip,
    "curves": curves,
    "dstretch": dstretch,
    "exposure": exposure,
    "gamma": gamma_correction,
    "normalize": normalize,
    "shadows": shadows,
    "shadows-highlights": shadows_highlights,
    "sharpen": sharpen,
    "tone": tone,
    "tone-global": partial(tone, local=False),
    "tone-srgb": partial(tone, encoding="srgb"),
    "stretch": stretch,
    "pstretch": stretch_percentile,
}


def commands_description() -> str:
    return textwrap.dedent("""\
    -brightness-contrast=BRIGHTNESS{,CONTRAST}
    \t\t\tBrightness/contrast adjustment
    -clahe{=KERNEL{,BINS}}
    \t\t\tContrast Limited Adaptive Histogram Equalization
    -clip{=MIN{,MAX}}
    \t\t\tClip values to range
    -curves{=X0,Y0:X1,Y1:...:Xn,Yn}
    \t\t\tCurves enhancement. Provide a series of semicolon separated XY pairs.
    -dstretch{=MODE}
    \t\t\tDecorrelation stretch. MODE is correlation (default) or covariance.
    -exposure{=VAL}
    \t\t\tAdjust image exposure
    -gamma{=GAMMA{,GAIN}}
    \t\t\tGamma correction
    -normalize
    \t\t\tLinear contrast stretch to data min/max
    -shadows=VAL
    \t\t\tAdjust shadow brightness
    -shadows-highlights=SHADOWS,HIGHLIGHTS{,COMPRESS}
    \t\t\tAdjust shadows and highlights
    -sharpen{=RADIUS{,AMOUNT}}
    \t\t\tUnsharp masking filter
    -tone=BLACKS{,SHADOWS{,HIGHLIGHTS{,WHITES{,BLACK,PIVOT,WHITE}}}}
    \t\t\tCamera Raw-style tone controls for linear-light input; 1.0
    \t\t\tmatches Camera Raw's 100. BLACK,PIVOT,WHITE fix the tone points
    \t\t\t(default: from the image).
    -tone-global=BLACKS{,SHADOWS{,HIGHLIGHTS{,WHITES{,BLACK,PIVOT,WHITE}}}}
    \t\t\tAs -tone, with shadows/highlights as a global curve (faster)
    -tone-srgb=BLACKS{,SHADOWS{,HIGHLIGHTS{,WHITES{,BLACK,PIVOT,WHITE}}}}
    \t\t\tAs -tone, for sRGB-encoded input
    -stretch=MIN,MAX
    \t\t\tLinear contrast stretch to absolute values
    -pstretch=MIN,MAX
    \t\t\tLinear contrast stretch to data percentiles
    """)


class Parsers:
    """cmdparse namespace for parsing enhancement command arguments."""

    @staticmethod
    def brightness_contrast(sep, val):
        defaults = {"b": 0.0, "c": 0.0}
        parsed = parse_parameter_list(
            val, ["b", "c"], [float, float], num_required=1, mode="+"
        )
        return defaults | parsed

    @staticmethod
    def clahe(sep, val):
        defaults = {"kernel_size": None, "nbins": 256}
        parsed = parse_parameter_list(val, ["kernel_size", "nbins"], [int, int])
        return defaults | parsed

    @staticmethod
    def clip(sep, val):
        defaults = {"a_min": 0.0, "a_max": 1.0}
        parsed = parse_parameter_list(val, ["a_min", "a_max"], [float, float])
        return defaults | parsed

    @staticmethod
    def curves(sep, val):
        if val == "":
            return {"x": [[0.0, 0.0], [0.207, 0.118], [0.513, 0.473], [1.0, 1.0]]}

        node_list = val.split(":")
        node_list = [n.split(",") for n in node_list]
        for _idx, n in enumerate(node_list):
            if len(n) != 2:
                raise ValueError(f"Unsupported curves parameter: {','.join(n)}")
        node_list = [[float(n[0]), float(n[1])] for n in node_list]

        return {"x": node_list}

    @staticmethod
    def dstretch(sep, val):
        defaults = {"mode": "correlation"}
        parsed = parse_parameter_list(val, ["mode"], [str])
        if parsed.get("mode", "correlation") not in ("correlation", "covariance"):
            raise ValueError(f"Unsupported dstretch mode: {parsed['mode']}")
        return defaults | parsed

    @staticmethod
    def exposure(sep, val):
        defaults = {"val": 1.0}
        parsed = parse_parameter_list(val, ["val"], [float])
        return defaults | parsed

    @staticmethod
    def gamma(sep, val):
        defaults = {"gamma": 1.0, "gain": 1.0}
        parsed = parse_parameter_list(val, ["gamma", "gain"], [float, float])
        return defaults | parsed

    @staticmethod
    def normalize(sep, val):
        if sep != "" or val != "":
            raise ValueError("-normalize does not take parameters")
        return {}

    @staticmethod
    def shadows(sep, val):
        return parse_parameter_list(val, ["val"], [float], num_required=1, mode="+")

    @staticmethod
    def shadows_highlights(sep, val):
        return parse_parameter_list(
            val,
            ["shadows_gain", "highlights_gain", "compress"],
            [float, float, float],
            num_required=2,
            mode="+",
        )

    @staticmethod
    def sharpen(sep, val):
        defaults = {"radius": 1.0, "amount": 1.0}
        parsed = parse_parameter_list(val, ["radius", "amount"], [float, float])
        return defaults | parsed

    @staticmethod
    def tone(sep, val):
        defaults = {"blacks": 0.0, "shadows": 0.0, "highlights": 0.0, "whites": 0.0}
        parsed = parse_parameter_list(
            val,
            ["blacks", "shadows", "highlights", "whites", "black", "pivot", "white"],
            [float] * 7,
            num_required=1,
            mode="+",
        )
        points = [parsed.pop(k) for k in ("black", "pivot", "white") if k in parsed]
        if points and len(points) != 3:
            raise ValueError("-tone needs all of BLACK,PIVOT,WHITE to set tone points")
        if points:
            parsed["tone_points"] = tuple(points)
        return defaults | parsed

    tone_global = tone
    tone_srgb = tone

    @staticmethod
    def stretch(sep, val):
        return parse_parameter_list(
            val, ["a_min", "a_max"], [float, float], num_required=2, mode="+"
        )

    @staticmethod
    def pstretch(sep, val):
        return parse_parameter_list(
            val, ["min_perc", "max_perc"], [float, float], num_required=2, mode="+"
        )


def build_pipeline(cmd_list: CommandList) -> Pipeline:
    """Convert parsed commands into an enhancement pipeline function.

    :param cmd_list: Parsed command list.
    :return: Pipeline callable function.
    """
    pipeline = []
    for cmd, kwargs in cmd_list:
        fn = partial(_fn_map[cmd], **kwargs)
        pipeline.append(fn)

    def pipeline_fn(img):
        for p in pipeline:
            img = p(img)
        return img

    return pipeline_fn


def parse_and_build(cmd_strs: CommandStrList) -> tuple[Pipeline, CommandList]:
    """Parse command arguments and build the pipeline function.

    :param cmd_strs: List of commands returned by argparse.
    :return: Pipeline callable function, parsed command list.
    """
    cmds = parse(cmd_strs, Parsers)
    apply_fn = build_pipeline(cmds)
    return apply_fn, cmds


def add_parser_enhancement_group(parser):
    """Adds the enhancement commands group and positional arguments to the
    given parser."""
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    opts = parser.add_argument_group("enhancement commands")
    opts.add_argument("commands", metavar="CMD", nargs="*")
    opts.description = commands_description()
    return opts
