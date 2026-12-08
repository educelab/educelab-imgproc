# Camera Raw tone controls: measurements and model

How `imgproc.tone` was calibrated against the Blacks, Shadows, Highlights and
Whites sliders in the Photoshop Camera Raw basic panel. The data and probe
script are in [`camera-raw-tone/`](camera-raw-tone/).

Measured December 2026 with Photoshop 2027 and Camera Raw 19.0 on macOS. Adobe
doesn't document these sliders beyond a sentence each, so everything here is
inferred from outputs. A later Camera Raw may differ.

## Method

`probe.py inputs` writes three sets of 16-bit TIFFs, each tagged with an ICC
profile.

The **core set** (20 images):
- gray ramps, full range (0 to 1) and low contrast (0.15 to 0.70);
- flat patches at 33 levels;
- a 0.30 patch, flat and textured, on dark and bright surrounds;
- the full ramp re-encoded as 8 bit, 16 bit, 32-bit float, sRGB, Adobe RGB,
  ProPhoto, Display P3, ACEScg and gray gamma 2.2;
- ramps covering only the darks (0 to 0.4) or the lights (0.6 to 1), a bimodal
  ramp, and the low ramp with 0.1% and 5% of pixels forced to 0 and 1;
- RGB ramps along six color directions, stacked in one image;
- optionally a downsampled scan (`--scan`). Our scan isn't committed.

The **distribution set** (24 images, `p_*`): gray ramps whose columns follow a
designed tone distribution. These include uniform distributions over 10
ranges, 8 beta distributions, bimodal distributions with 20/50/80% in the dark
mode, and mostly-black and mostly-white images. Each is still a smooth 1-D
ramp, so the rendered columns read off as a transfer curve.

The **color set** (10 images, `c_*`): a ramp from black to one color per image.
The colors are red, green, blue, yellow, cyan, magenta, two desaturated reds,
skin and gray. One color per image keeps neighboring colors from influencing a
local operator.

`probe.py batch` writes an ExtendScript file. It opens each input, runs the
Camera Raw Filter through `executeAction` with one slider set and the rest at
0, and saves a TIFF. The descriptor keys are `Bk12`, `Sh12`, `Hi12` and
`Wh12`.
- Core ramps get a sweep of ±25, ±50, ±75 and ±100, and the other core inputs
  ±50 and ±100.
- The distribution set gets Shadows and Highlights at ±100.
- The color set gets all four controls at ±100.

Each input is also saved at all zeros. That baseline is subtracted before
comparing, because Camera Raw's rendering at zero isn't quite the identity.
All 574 renders take a few minutes.

`probe.py curves` reduces the full-ramp outputs to transfer curves
(`ramp_curves.npz`, keys like `shadows_-50`, all over the same `x`).
`tone_curves.png` plots them for both ramps:

![Measured transfer curves](camera-raw-tone/tone_curves.png)

`probe.py score [--set core|distribution|color]` compares `imgproc.tone` with
the Camera Raw outputs in CIE L*.

## Findings

**Not image dependent:**
- Bit depth (8 or 16 bit), image size, and the choice between sRGB and P3 don't
  change the curves.
- Across Adobe RGB, ProPhoto and ACEScg, Blacks and Whites match in L* rather
  than in encoded values. Camera Raw converts to an internal space first, so
  the curves are perceptual, and they're defined on gamma-encoded values.
- Gray documents land within about 3 L* of RGB.
- 32-bit float documents go through Camera Raw's HDR pipeline and behave
  differently. They were excluded.

**Blacks and Whites are two mechanisms each, depending on direction:**
- **Lifting blacks and pulling in whites** apply fixed, broad curves on
  absolute intensity. They're the same on every ramp.
  - Blacks +100 peaks at +0.084 around input 0.30 and still acts at 0.65.
  - Whites −100 peaks at −0.103 around 0.9.
- **Crushing blacks and pushing whites** move the clipping points.
  - The black point is close to absolute: at −100 it is 0.229 on both the full
    and the dark ramp. The bright ramp's 0.73 is the one outlier.
  - The white point adapts to the image's own range.
  - A few extreme pixels don't move either point: the 0.1% specks change
    nothing.

**Shadows and Highlights:**
- They split the tones at a shared, image-dependent **pivot**. Fitting it on
  the distribution set gives a value near the median for uniform and mildly
  skewed distributions, for example 0.27 against a median of 0.25, and 0.32
  against 0.26. Strongly skewed or bimodal content pulls it toward the middle:
  the mostly-black image, median 0.06, fits a pivot near 0.30.
- They're **local**. The textured patch keeps its texture under Shadows +100
  while its base lifts. The same patch responds differently to Highlights on a
  dark and a bright surround.
- Their curves are anchored at absolute 0 and 1, not at the image's own black
  and white points. With that form and a free pivot and amplitude per render,
  the distribution set fits to about 0.015 RMS in encoded values. The fitted
  amplitude, though, ranges from 0.1× to 2× between images. That's consistent
  with a multi-scale local operator, whose response on a ramp depends on its
  gradient. On these ramps the gradient and the tone distribution are the same
  thing, so they can't be separated.
- The response is nonlinear in the slider and asymmetric between + and −.

**Color** (from the color set, one color per image):
- The tone variable is **luminance**. Max(R, G, B), the channel mean and
  blends of max and luminance all fit worse. There's no extra damping for
  saturated colors. The core set's stacked color ramps made it look that way,
  because there neighboring rows influence each other.
- A color pushed past full scale is **desaturated toward white with its
  luminance kept**, not clipped. Whites +100 takes pure blue nearly to white
  (+70 L*), which no per-channel or clip-based rule can produce.
- **Crushing blacks acts per channel**, like Levels: Blacks −100 barely darkens
  pure blue (−3 L*). Lifting blacks and both directions of Whites follow
  luminance. On neutral ramps the two can't be told apart.

## Model

`imgproc.tone` reproduces this as follows:

- **Encoding.**
  - The curves act on sRGB-encoded values.
  - Linear input (`encoding="linear"`, the default) is encoded first and
    decoded afterward. `encoding="srgb"` takes encoded values directly.
  - Color is adjusted through Rec. 709 luminance computed in linear light, and
    the luminance ratio is applied to linear RGB.
- **Tone points.**
  - The 0.1st and 99.9th percentiles give the black and white points, and the
    median gives the pivot.
  - All three are taken from a copy block-averaged to 768 px on the long side,
    which is what makes specks drop out.
- **Shadows and Highlights.**
  - The measured change at 50 and at 100 is tabulated on a tone axis that puts
    the black point at 0, the pivot at 0.5 and the white point at 1. Settings
    are interpolated between 0, 50 and 100 and extrapolated linearly past 100.
  - The effect is scaled by `span ** k`, with k fitted per control and sign.
    This stands in for the amplitude variation above.
  - The result is projected to a monotone curve.
  - Local mode applies that curve to an edge-preserving base layer and scales
    the detail by the base's change ratio. The base is a guided filter:
    radius 5% of the long side, eps 0.2².
- **Blacks and Whites.**
  - Lifting blacks and pulling in whites add the tabulated fixed curves.
  - Crushing blacks maps the tabulated absolute black point to 0 on each
    channel, then applies a mild gamma.
  - Pushing whites maps a white point that scales with the image's range
    (`white − (span + 0.8·(1 − white))·t`) to 1.
- **Out-of-range colors.** Any channel pushed past 1 is pulled toward gray at
  the same luminance until it fits.

The slider scale is 1.0 = Camera Raw 100.

Absolute 0-to-1 anchoring was tried as a replacement for the image's points.
On its own it scored worse: shadows/highlights median 3.6 against 1.9 on the
core set, and 5.1 against 2.2 on the distribution set. It only wins with an
amplitude model, which these measurements can't pin down. Pulling the pivot
from the median toward 0.5 also made things worse.

### Accuracy

Mean of the per-setting median and 95th-percentile |ΔL*| against Camera Raw:

| | core median | core p95 | distribution median | distribution p95 | color median | color p95 |
|---|---|---|---|---|---|---|
| no adjustment | 6.00 | 12.6 | 2.48 | 11.8 | 9.11 | 17.8 |
| previous raised-cosine model | 4.84 | 11.1 | | | | |
| calibrated, luma ratio with clipping | 2.12 | 4.6 | | | 2.91 | |
| calibrated, global | 2.13 | 4.7 | 2.21 | 6.6 | 1.60 | 4.4 |
| calibrated, local | 2.12 | 4.6 | 2.21 | 6.6 | 1.57 | 4.4 |

On the distribution set the median gain over doing nothing is small. Most of
these renders change only part of the ramp; the gain is in the worst cases
(p95).

The largest remaining errors:
- Whites +50 and +100 on the dark and low ramps, where the white point model
  is simplest. Whites +100 on pure red is part of the same problem: Camera Raw
  desaturates it to (1, 0.72, 0.72), but our white point sends it to white.
- Blacks −100 on the bright ramp, the outlier noted above.
- Highlights on the surround image and on strongly skewed distributions, where
  the amplitude depends on content.

On the scan, local mode keeps fine detail as Camera Raw does: Blacks ± and
Whites − match its detail contrast. The previous model's Blacks +100 dropped
dark-region detail contrast to 0.61 of the original (Camera Raw: 0.97).

### Speed

The base layer uses the fast guided filter (He and Sun, 2015): the fit runs on
the 768 px copy and the coefficients are bilinearly upsampled. On a 45.7 MP
float RGB image on an Apple silicon Mac:

| step | time |
|---|---|
| guided filter (base layer) | 0.07 s |
| `tone`, linear input, global | 0.70 s |
| `tone`, linear input, local | 0.92 s |
| `tone`, sRGB input | +0.8 s (decode and re-encode three channels) |
| crushing blacks | +0.3 s (a per-channel pass) |

## Not modeled

- What sets the shadows/highlights amplitude beyond the tonal span. It needs
  test images that separate the tone distribution from the spatial gradient,
  such as flat patches in proportion to a target distribution.
- The pivot's pull toward the middle on strongly skewed content.
- Camera Raw's white point for saturated colors.
