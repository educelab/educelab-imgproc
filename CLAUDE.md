# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

`educelab-imgproc` is a Python 3.11+ library of thin wrappers around numpy, scipy, scikit-image and scikit-learn, meant to give EduceLab projects consistent image processing behavior. It is not meant to replace those toolkits. It ships an optional PySide6 GUI editor (`el-imgproc`, also installed as `el_imgproc`) for testing the processing functions interactively.

## Commands

Both pip (25.1+ for `--group`) and uv are supported. Don't introduce anything that requires uv.

```shell
# Install (editable). Tests import the installed package, so install first.
pip install -e . --group dev           # + pytest, ruff
pip install -e ".[gui]"                # + PySide6 editor
pip install -e . --group docs          # + sphinx

pytest
pytest tests/test_properties.py::TestDynamicRange::test_u8_dtype   # single test
ruff check . && ruff format .

# Docs
sphinx-build -b html docs/source/ public/

# GUI
el-imgproc
```

CI is GitHub Actions (`.github/workflows/tests.yml`): Ruff, then pytest on Linux, macOS and Windows for Python 3.11–3.14. When you change supported Python versions, update the matrix, `requires-python` and the classifiers together. Docs are hosted on Read the Docs (`.readthedocs.yaml`, pinned deps in `docs/source/requirements.txt`). The version is set statically in `pyproject.toml` and read back into `__version__`.

## Architecture

**Package layout.** `src/educelab/imgproc/` is a namespace package under `educelab`: `src/educelab/` must stay empty, with no `__init__.py`, so several `educelab.*` distributions can share it. All packaging metadata is in `pyproject.toml` (PEP 621); runtime deps go in `[project] dependencies`, dev tools in `[dependency-groups]`. Tests live in `tests/` and run under pytest with `--import-mode=importlib`. `educelab.cmdparse` is a separate EduceLab package and a runtime dependency.

**Dtype and dynamic range convention.** This is the most important cross-cutting rule:
- `properties.dynamic_range()` defines the only supported dtypes: `uint8` → (0, 255), `uint16` → (0, 65535), `float32`/`float64` → (0., 1.). Any other dtype raises `ValueError`.
- `conversion.as_dtype()` converts between these by rescaling dynamic range (floats are clipped to [0, 1] first). `uint_to_dtype()` handles 10/12/14-bit data stored in `uint16`.
- Most adjustment and enhancement functions (`brightness`, `contrast`, `exposure`, `shadows`, `curves`, ...) assume a float image in [0, 1] and do **not** convert or clip. Some (`shadows_highlights`, `flatfield_correction`) convert to float32 internally. Callers are responsible for converting to float, applying the operations, clipping and converting back. The GUI's `MainWindow._on_settings_changed` is the reference example of this pattern.

**Module roles.**
- `adjust`, `correction`, `enhance`, `filters`: the processing functions. Several are aliases of library functions (`clahe = skimage.exposure.equalize_adapthist`, `clip = np.clip`, `gamma_correction`, `normalize`), documented with a docstring placed after the assignment.
- `__init__.py` re-exports the main functions; add new public functions there and to `__all__`.
- `pca`, `roi`, `exiftool` (shells out to the `exiftool` binary) are standalone utilities that are not re-exported.

**Two registries to update when adding a processing function:**
1. `pipeline.py`: the CLI pipeline. Adding a command means updating `_fn_map` (command name → function), adding a static method on `Parsers` whose name matches the command with `-` replaced by `_` (it takes `(sep, val)` and returns kwargs for the function), and updating the help text in `commands_description()`. `parse_and_build()` turns argparse leftovers such as `-gamma=0.45 -pstretch=0,99` into one composed callable.
2. `editor/cards.py`: the GUI. `_adjustments_menu` maps menu paths to card factories (usually `partial(DoubleSliderCard, label, fn, min, max, step)`; the slider value is passed as `val=`). Each card exposes `apply_function`.

**GUI editor (`editor/`).** PySide6 is imported lazily: `main.py` checks for it, then imports the rest. Pipelines run on `QThreadPool` through `ProcessImageRunnable` (`workers.py`), and results are tagged with a `time.time_ns()` timestamp so stale results get dropped. Image loading uses PIL (LAB images are converted to RGB).

**Docs.** One `.rst` per module in `docs/source/modules/` using `automodule`, listed in `docs/source/api.rst`. Add a new page for each new module. Docstrings use Sphinx `:param:` / `:return:` fields.
