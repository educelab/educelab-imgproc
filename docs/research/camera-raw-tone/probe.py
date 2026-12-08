"""Probe Camera Raw's basic-panel tone sliders and score imgproc.tone against it.

Needs numpy, scipy and tifffile (Pillow for --scan), Photoshop with Camera Raw, and
macOS for the ICC profiles and osascript. See ../camera-raw-tone.md.

    python probe.py inputs IN [--scan SCAN.tif]
    python probe.py batch IN OUT batch.jsx
    osascript -e 'with timeout of 3600 seconds
      tell application id "com.adobe.Photoshop" to do javascript file (POSIX file "/abs/batch.jsx")
    end timeout'
    python probe.py curves OUT ramp_curves.npz
    python probe.py score IN OUT
"""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

CONTROLS = ("blacks", "shadows", "highlights", "whites")
PROFILES = {
    "srgb": "sRGB Profile.icc",
    "adobergb": "AdobeRGB1998.icc",
    "prophoto": "ROMM RGB.icc",
    "p3": "Display P3.icc",
    "acescg": "ACESCG Linear.icc",
    "gray22": "Generic Gray Gamma 2.2 Profile.icc",
}
PROFILE_DIR = Path("/System/Library/ColorSync/Profiles")


# --- inputs ------------------------------------------------------------------


def save(path, img, profile="srgb", bits=16):
    """Save a [0, 1] float image, HxW (neutral) or HxWx3, with an ICC profile."""
    icc = (PROFILE_DIR / PROFILES[profile]).read_bytes()
    if profile.startswith("gray"):
        img, photometric = (img if img.ndim == 2 else img[..., 0]), "minisblack"
    else:
        img = img if img.ndim == 3 else np.repeat(img[..., None], 3, axis=-1)
        photometric = "rgb"
    if bits in (8, 16):
        hi = 255 if bits == 8 else 65535
        img = np.rint(np.clip(img, 0, 1) * hi).astype(
            np.uint8 if bits == 8 else np.uint16
        )
    else:
        img = img.astype(np.float32)
    tifffile.imwrite(
        path, img, photometric=photometric, extratags=[(34675, 7, len(icc), icc, True)]
    )


def ramp(lo=0.0, hi=1.0, w=4096, h=256):
    return np.tile(np.linspace(lo, hi, w), (h, 1))


def with_extremes(img, frac, rng):
    img = img.copy()
    n = int(frac * img.size / 2)
    idx = rng.choice(img.size, 2 * n, replace=False)
    img.flat[idx[:n]], img.flat[idx[n:]] = 0.0, 1.0
    return img


def make_inputs(out, scan=None):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    save(out / "ramp_full.tif", ramp())
    save(out / "ramp_low.tif", ramp(0.15, 0.70))

    # Flat patches, large enough that their centers are far from edges
    p, grid = 320, np.zeros((6 * 320, 6 * 320))
    for i, v in enumerate(np.linspace(0, 1, 33)):
        r, c = divmod(i, 6)
        grid[r * p : (r + 1) * p, c * p : (c + 1) * p] = v
    grid[5 * p :, 3 * p :] = 1.0
    save(out / "patches.tif", grid)

    # The same flat and textured 0.30 patches on dark and bright surrounds
    img = np.empty((1200, 2400))
    img[:, :1200], img[:, 1200:] = 0.10, 0.80
    tex = 0.30 + 0.03 * np.sign(rng.standard_normal((300, 300)))
    for x0 in (0, 1200):
        img[150:450, x0 + 450 : x0 + 750] = 0.30
        img[750:1050, x0 + 450 : x0 + 750] = tex
    save(out / "surround.tif", img)

    # Encoding, bit depth and document type, all on the same ramp
    save(out / "enc_srgb16.tif", ramp())
    save(out / "enc_srgb8.tif", ramp(), bits=8)
    save(out / "enc_srgbf32.tif", ramp(), bits=32)
    for name in ("adobergb", "prophoto", "p3", "acescg"):
        save(out / f"enc_{name}16.tif", ramp(), name)
    save(out / "enc_gray16.tif", ramp(), "gray22")
    save(out / "enc_gray8.tif", ramp(), "gray22", bits=8)

    # Content range
    save(out / "rng_dark.tif", ramp(0.0, 0.4))
    save(out / "rng_bright.tif", ramp(0.6, 1.0))
    rng = np.random.default_rng(0)  # reseeded so the files match the original set
    save(out / "rng_low_specks.tif", with_extremes(ramp(0.15, 0.70), 0.001, rng))
    save(out / "rng_low_5pct.tif", with_extremes(ramp(0.15, 0.70), 0.05, rng))
    bim = ramp()
    bim[:, :2048] = np.linspace(0.05, 0.25, 2048)
    bim[:, 2048:] = np.linspace(0.65, 0.95, 2048)
    save(out / "rng_bimodal.tif", bim)
    save(out / "rng_small.tif", ramp(w=1024, h=64))

    # Color: rows of ramps along fixed RGB directions
    t = np.linspace(0, 1, 4096)[:, None]
    dirs = [
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (0.95, 0.7, 0.55),
        (0.2, 0.8, 0.9),
        (1, 1, 1),
    ]
    rows = [np.tile((t * np.array(d))[None], (128, 1, 1)) for d in dirs]
    save(out / "color_ramps.tif", np.concatenate(rows, axis=0))

    make_distribution_inputs(out)
    make_color_inputs(out)

    if scan:
        from PIL import Image

        im = Image.open(scan).convert("RGB").reduce(4)
        save(out / "real_scan.tif", np.asarray(im).astype(np.float64) / 255)


def make_distribution_inputs(out):
    """Gray ramps whose columns follow a designed tone distribution, for
    finding the pivot. Each is still a smooth 1-D ramp, so the rendered
    columns read off as a transfer curve."""
    from scipy import stats

    q = (np.arange(4096) + 0.5) / 4096

    def profile(ppf):
        return np.tile(ppf(q), (256, 1))

    ranges = [(0, 0.5), (0, 0.7), (0, 0.25), (0.1, 0.9), (0.2, 1), (0.3, 0.8)]
    ranges += [(0.4, 1), (0.5, 1), (0.05, 0.35), (0.25, 0.6)]
    for lo, hi in ranges:
        save(
            out / f"p_u_{lo}_{hi}.tif",
            profile(lambda p, lo=lo, hi=hi: lo + (hi - lo) * p),
        )
    for a, b in [(2, 5), (5, 2), (0.5, 0.5), (1, 3), (3, 1), (2, 2), (1, 6), (6, 1)]:
        save(out / f"p_beta_{a}_{b}.tif", profile(stats.beta(a, b).ppf))
    for w in (0.2, 0.5, 0.8):  # weight of the dark mode
        lift = lambda p, w=w: np.where(
            p < w, 0.05 + 0.2 * p / w, 0.65 + 0.3 * (p - w) / (1 - w)
        )
        save(out / f"p_bimodal_{w}.tif", profile(lift))
    save(
        out / "p_dark_beta_2_5_on_0_5.tif",
        profile(lambda p: 0.5 * stats.beta(2, 5).ppf(p)),
    )
    save(
        out / "p_dark_mostly_black.tif",
        profile(
            lambda p: np.where(
                p < 0.7, 0.02 + 0.06 * p / 0.7, 0.08 + 0.82 * (p - 0.7) / 0.3
            )
        ),
    )
    save(
        out / "p_bright_mostly_white.tif",
        profile(
            lambda p: np.where(
                p < 0.3, 0.1 + 0.75 * p / 0.3, 0.85 + 0.1 * (p - 0.3) / 0.7
            )
        ),
    )


COLORS = {
    "red": (1, 0, 0),
    "green": (0, 1, 0),
    "blue": (0, 0, 1),
    "yellow": (1, 1, 0),
    "cyan": (0, 1, 1),
    "magenta": (1, 0, 1),
    "red50": (1, 0.5, 0.5),
    "red25": (1, 0.75, 0.75),
    "skin": (0.95, 0.7, 0.55),
    "gray": (1, 1, 1),
}


def make_color_inputs(out):
    """One color direction per image, black to full color, so neighboring
    colors can't influence a local operator."""
    t = np.linspace(0, 1, 4096)[:, None]
    for name, d in COLORS.items():
        save(out / f"c_{name}.tif", np.tile((t * np.array(d))[None], (256, 1, 1)))


# --- Photoshop batch ---------------------------------------------------------

_DESCRIPTOR_KEYS = {
    "exposure": ("Ex12", "putDouble"),
    "contrast": ("Cr12", "putInteger"),
    "highlights": ("Hi12", "putInteger"),
    "shadows": ("Sh12", "putInteger"),
    "whites": ("Wh12", "putInteger"),
    "blacks": ("Bk12", "putInteger"),
    "clarity": ("Cl12", "putInteger"),
    "vibrance": ("Vibr", "putInteger"),
    "saturation": ("Strt", "putInteger"),
    "sharpness": ("Shrp", "putInteger"),
    "luminance_nr": ("LNR ", "putInteger"),
    "color_nr": ("CNR ", "putInteger"),
}

_JSX_HEADER = r"""
app.displayDialogs = DialogModes.NO;
var log = [];
function acr(s) {
  var d = new ActionDescriptor();
  d.putString(charIDToTypeID("CMod"), "Filter");
  d.putEnumerated(charIDToTypeID("Sett"), charIDToTypeID("Sett"), charIDToTypeID("Cst "));
%s
  executeAction(stringIDToTypeID("Adobe Camera Raw Filter"), d, DialogModes.NO);
}
function run(inp, out, s) {
  var doc = app.open(new File(inp));
  try { acr(s); } catch (e) { log.push("ERR " + out + ": " + e); }
  var o = new TiffSaveOptions();
  o.embedColorProfile = true; o.imageCompression = TIFFEncoding.NONE; o.layers = false;
  doc.saveAs(new File(out), o, true);
  doc.close(SaveOptions.DONOTSAVECHANGES);
  log.push("ok " + out);
}
"""


def jobs(inp, out):
    """Every input at zero (the baseline) and at each control setting. Ramps
    get the finer sweep; the surround image only the extremes."""
    for path in sorted(inp.glob("*.tif")):
        name = path.stem
        controls = CONTROLS
        if name.startswith("ramp_"):
            vals = (-100, -75, -50, -25, 25, 50, 75, 100)
        elif name == "surround" or name.startswith("c_"):
            vals = (-100, 100)
        elif name.startswith("p_"):
            vals, controls = (-100, 100), ("shadows", "highlights")
        else:
            vals = (-100, -50, 50, 100)
        yield path, out / f"{name}__base_0.tif", {}
        for c in controls:
            for v in vals:
                yield path, out / f"{name}__{c}_{v}.tif", {c: v}


def write_batch(inp, out, jsx):
    out.mkdir(parents=True, exist_ok=True)
    puts = [
        f'  d.{fn}(charIDToTypeID("{cid}"), s.{k});'
        for k, (cid, fn) in _DESCRIPTOR_KEYS.items()
    ]
    lines = [_JSX_HEADER % "\n".join(puts)]
    for src, dst, settings in jobs(inp.resolve(), out.resolve()):
        s = dict.fromkeys(_DESCRIPTOR_KEYS, 0) | settings
        lines.append(
            f"run({json.dumps(str(src))}, {json.dumps(str(dst))}, {json.dumps(s)});"
        )
    lines.append('log.join("\\n");')
    jsx.write_text("\n".join(lines))


# --- measurement -------------------------------------------------------------


def read(path):
    a = tifffile.imread(path)
    hi = {np.dtype("uint8"): 255, np.dtype("uint16"): 65535}.get(a.dtype, 1.0)
    return a.astype(np.float32) / np.float32(hi)


def srgb_to_linear(e):
    return np.where(e <= 0.04045, e / 12.92, ((e + 0.055) / 1.055) ** 2.4)


def lstar(rgb):
    lin = srgb_to_linear(rgb)
    y = lin @ np.array([0.2126, 0.7152, 0.0722]) if lin.ndim == 3 else lin
    f = np.where(
        y > (6 / 29) ** 3,
        np.cbrt(np.clip(y, 0, None)),
        y / (3 * (6 / 29) ** 2) + 4 / 29,
    )
    return 116 * f - 16


def extract_curves(out, npz):
    """Transfer curves on the full-range ramp: mean over the middle rows."""
    curves = {"x": np.linspace(0, 1, 4096, dtype=np.float32)}
    for c in CONTROLS:
        for v in (-100, -75, -50, -25, 25, 50, 75, 100):
            curves[f"{c}_{v}"] = read(out / f"ramp_full__{c}_{v}.tif")[
                64:192, :, 0
            ].mean(0)
    np.savez_compressed(npz, **curves)


CORE_SET = [
    "ramp_full", "ramp_low", "patches", "surround",
    "rng_dark", "rng_bright", "rng_bimodal", "real_scan",
]  # fmt: skip


def score(inp, out, names=CORE_SET):
    """Median and 95th-percentile |ΔL*| between imgproc.tone and Camera Raw,
    for both paths. Camera Raw's own no-op rendering is subtracted first."""
    from educelab.imgproc import tone

    totals = {"identity": [], "global": [], "local": []}
    for name in names:
        if not (inp / f"{name}.tif").exists():
            continue
        x = read(inp / f"{name}.tif")
        base = lstar(read(out / f"{name}__base_0.tif"))
        for c in CONTROLS:
            for v in (-100, -50, 50, 100):
                path = out / f"{name}__{c}_{v}.tif"
                if not path.exists():
                    continue
                ref = lstar(read(path)) - base + lstar(x)
                for label, y in (
                    ("identity", x),
                    ("global", tone(x, **{c: v / 100}, local=False, encoding="srgb")),
                    ("local", tone(x, **{c: v / 100}, encoding="srgb")),
                ):
                    err = np.abs(lstar(y) - ref)
                    totals[label].append((np.median(err), np.percentile(err, 95)))
    for label, rows in totals.items():
        a = np.array(rows)
        print(f"{label:9} median |ΔL*| {a[:, 0].mean():.2f}   p95 {a[:, 1].mean():.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inputs")
    p.add_argument("inp", type=Path)
    p.add_argument("--scan", type=Path)
    p = sub.add_parser("batch")
    p.add_argument("inp", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("jsx", type=Path)
    p = sub.add_parser("curves")
    p.add_argument("out", type=Path)
    p.add_argument("npz", type=Path)
    p = sub.add_parser("score")
    p.add_argument("inp", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--set", choices=["core", "distribution", "color"], default="core")
    a = ap.parse_args()
    if a.cmd == "inputs":
        make_inputs(a.inp, a.scan)
    elif a.cmd == "batch":
        write_batch(a.inp, a.out, a.jsx)
    elif a.cmd == "curves":
        extract_curves(a.out, a.npz)
    else:
        prefix = {"distribution": "p_", "color": "c_"}.get(a.set)
        names = (
            sorted(p.stem for p in a.inp.glob(f"{prefix}*.tif")) if prefix else CORE_SET
        )
        score(a.inp, a.out, names)


if __name__ == "__main__":
    main()
