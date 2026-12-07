# Camera Raw tone controls: measurements and model

How `imgproc.tone` was calibrated against the Blacks, Shadows, Highlights and
Whites sliders in the Photoshop Camera Raw basic panel. The data and probe
script are in [`camera-raw-tone/`](camera-raw-tone/).

Measured December 2026 with Photoshop 2027 and Camera Raw 19.0 on macOS. Adobe
doesn't document these sliders beyond a sentence each, so everything here is
inferred from outputs. A later Camera Raw may differ.

## Method

`probe.py inputs` writes 20 TIFFs, each tagged with an ICC profile:

- gray ramps, full range (0 to 1) and low contrast (0.15 to 0.70);
- flat patches at 33 levels;
- a 0.30 patch, flat and textured, on dark and bright surrounds;
- the full ramp re-encoded as 8 bit, 16 bit, 32-bit float, sRGB, Adobe RGB,
  ProPhoto, Display P3, ACEScg and gray gamma 2.2;
- ramps covering only the darks (0 to 0.4) or the lights (0.6 to 1), a bimodal
  ramp, and the low ramp with 0.1% and 5% of pixels forced to 0 and 1;
- RGB ramps along six fixed color directions;
- optionally a downsampled scan (`--scan`). Our scan isn't committed.

`probe.py batch` writes an ExtendScript file. It opens each input, runs the
Camera Raw Filter through `executeAction` with one slider set and the rest at
0, and saves a TIFF. The descriptor keys are `Bk12`, `Sh12`, `Hi12` and
`Wh12`. Ramps get a sweep of ±25, ±50, ±75 and ±100; the other inputs get ±50
and ±100. Each input is also saved at all zeros. That baseline is subtracted
before comparing, because Camera Raw's rendering at zero isn't quite the
identity.

`probe.py curves` reduces the full-ramp outputs to transfer curves
(`ramp_curves.npz`, keys like `shadows_-50`, all over the same `x`).
`tone_curves.png` plots them for both ramps:

![Measured transfer curves](camera-raw-tone/tone_curves.png)

`probe.py score` compares `imgproc.tone` with the Camera Raw outputs in CIE
L*.

## Findings

**Not image dependent:**
- Bit depth (8 or 16 bit), image size, and the choice between sRGB and P3 don't
  change the curves.
- Across Adobe RGB, ProPhoto and ACEScg, Blacks and Whites match in L* rather
  than in encoded values. Camera Raw converts to an internal space first, so
  the curves are perceptual.
- Gray documents land within about 3 L* of RGB.
- 32-bit float documents go through Camera Raw's HDR pipeline and behave
  differently. They were excluded.

**Blacks and Whites are two mechanisms each, depending on direction:**
- **Lifting blacks and pulling in whites** apply fixed, broad curves on
  absolute intensity. They're the same on every ramp.
  - Blacks +100 peaks at +0.084 around input 0.30 and still acts at 0.65.
  - Whites −100 peaks at −0.103 around 0.9.
  - Both act per channel, like Levels.
- **Crushing blacks and pushing whites** move the clipping points.
  - The black point is close to absolute: at −100 it is 0.229 on both the full
    and the dark ramp. The bright ramp's 0.73 is the one outlier.
  - The white point adapts to the image's own range.
  - A few extreme pixels don't move either point: the 0.1% specks change
    nothing.

**Shadows and Highlights:**
- They split the tones at a shared, image-dependent **pivot**: 0.51 on the full
  ramp, 0.375 on the low ramp, 0.80 on the bright ramp and 0.07 on the dark
  ramp. That's not the median or any other simple statistic we tried.
- They're **local**. The textured patch keeps its texture under Shadows +100
  while its base lifts. The same patch responds differently to Highlights on a
  dark and a bright surround.
- They're **hue preserving**, and saturated colors get less of the effect.
- The response is nonlinear in the slider and asymmetric between + and −. It
  shrinks as the image's tonal span narrows.

## Model

`imgproc.tone` reproduces this as follows:

- **Tone points.**
  - The 0.1st and 99.9th percentiles give the black and white points, and the
    median gives the pivot.
  - All three are taken from a copy block-averaged to 768 px on the long side,
    which is what makes specks drop out.
  - The pivot is the weakest part of the model: Camera Raw's own choice isn't
    the median (see above).
- **Shadows and Highlights.**
  - The measured change at 50 and at 100 is tabulated on a tone axis that puts
    the black point at 0, the pivot at 0.5 and the white point at 1. Settings
    are interpolated between 0, 50 and 100 and extrapolated linearly past 100.
  - The effect is scaled by `span ** k`, with k fitted per control and sign.
  - The result is projected to a monotone curve.
  - Local mode applies that curve to an edge-preserving base layer and scales
    the detail by the base's change ratio. The base is a guided filter:
    radius 5% of the long side, eps 0.2².
- **Blacks and Whites.**
  - Lifting blacks and pulling in whites add the tabulated fixed curves.
  - Crushing blacks maps the tabulated absolute black point to 0, then applies
    a mild gamma.
  - Pushing whites maps a white point that scales with the image's range
    (`white − (span + 0.8·(1 − white))·t`) to 1.
- **Color.** The controls act on Rec. 709 luma, and the luma ratio is applied
  to RGB.

The slider scale is 1.0 = Camera Raw 100.

### Accuracy

Mean over the inputs scored by `probe.py score` (ramps, patches, surround,
range variants, scan) of the per-setting median and 95th-percentile |ΔL*|
against Camera Raw:

| | median | p95 |
|---|---|---|
| no adjustment | 6.00 | 12.6 |
| previous raised-cosine model | 4.84 | 11.1 |
| calibrated model, global | 2.13 | 4.7 |
| calibrated model, local | 2.12 | 4.6 |

The largest remaining errors:
- Whites +50 and +100 on the dark and low ramps, where the white point model
  is simplest.
- Blacks −100 on the bright ramp, the outlier noted above.
- Highlights on the surround image, where Camera Raw's neighborhood is larger
  than a 5% radius captures.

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
| `tone`, global | 0.46 s |
| `tone`, local | 0.69 s |

Most of the time is spent on the per-pixel table lookups and the luma ratio,
not the filter.

## Not modeled

- Camera Raw's actual pivot rule.
- The reduced effect on saturated colors.
- The internal color space: the controls act on whatever values they're given.
  Linear-light data gets the same curves and won't match Camera Raw.
