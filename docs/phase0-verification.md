# Phase 0 verification

Verified on 2026-10-31 with CPython 3.10.10, Windows x86-64, the base dependency
lock and optional PyTorch 2.5.1+cpu dependencies.

- Full suite after the procedural refactor: **26 passed in 91.54 seconds** with
  warnings treated as errors.
- Syntax inspection: no class definitions or comprehensions; all 60 project
  functions have docstrings. The official reference scorer remains unchanged.
- Configuration dictionaries are independent, so edits to one experiment do
  not mutate defaults or another experiment's settings.
- `python -m pip check`: no broken requirements found.
- CLI exercised in a subprocess against a synthetic frozen patient manifest.
- Official utility checked against the pinned upstream file-based evaluator,
  its documented example, inaction and optimal policies, and file checksums.
- PNG resolution, SVG output, figure closure and style restoration verified.

All test inputs were synthetic and generated in memory or temporary directories.
This task downloaded or analyzed no real data. No model was trained or saved.
Separately appearing local `data/raw/` contents were left untouched.
CUDA determinism and other operating systems have not been verified.

See `README.md` for exact installation/test commands and pending research decisions.
