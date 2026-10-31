# Data quality assessment verification

Verified on 2026-10-31 using CPython 3.10.10 on Windows and the pinned notebook
environment in `requirements-notebooks.lock.txt`.

- Primary deliverable: `notebooks/02_data_quality.ipynb`.
- Full cohort executed: **40,336 patients, 1,552,210 hourly rows, 41 columns**.
- All 18 code cells executed in order, with no error outputs or notebook warnings.
- Final execution time: **194.27 seconds**; runtime depends on disk/cache state.
- Rendered report: **14 main sections, 30 tables and 20 figures**.
- All 20 latest figure exports have valid 300-DPI PNG and matching SVG files.
- Source integrity: **40,505 original files unchanged**, including nonpatient assets.
- Before/after raw-folder SHA-256 fingerprint:
  `cd53c913bd8b6cb697830240610860f1a789e7c1e76922655258627601a04565`.
- Repeated full execution produced byte-identical aggregate column statistics.
- Test suite: **32 passed in 9.30 seconds**, using synthetic test inputs only.
- Dependency check: no broken requirements found.
- Notebook code uses functions and explicit loops, with documented functions and
  no custom classes or comprehensions.

Self-review refined clock diagnostics: later initial ICU hours are distinct from
gaps. All records have one-hour steps; 8,793 begin after hour 1. No clocks were
reset. The restricted retrospective onset-proxy analysis includes 2,506 eligible
positive records and excludes 426 first-row-positive records with censored
transitions. Source labels are never shifted.

The complete feature report and final academic report are inside the notebook.
Aggregate CSVs, PNG/SVG figures, verification JSON and a rendered HTML report are
available locally under `artifacts/data_quality/` and are ignored by Git. Original
data were not cleaned, imputed or overwritten; no preprocessing pipeline or
model was trained. See README.md for installation and execution commands.
