# DSAI5101: early sepsis prediction

Phase 0 provides reproducibility, leakage boundaries and evaluation interfaces.
The data quality notebook now diagnoses the locally supplied PhysioNet 2019
patient files without modifying them. This work downloads no patient data and
implements no fitted preprocessing, graph construction or model training.
Other analysis notebooks and model/training entrypoints remain placeholders.

## Installation and verification

Reference environment: CPython **3.10.10**, Windows x86-64. Use a fresh environment;
do not install into a shared scientific Python environment. From the repository
root in PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install pip==24.3.1
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
$env:PYTHONHASHSEED = "42"
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$env:MPLBACKEND = "Agg"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
```

On POSIX use `python3.10 -m venv .venv`, `.venv/bin/python` and
`export PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8 MPLBACKEND=Agg`.
`requirements.txt` pins direct dependencies; `requirements.lock.txt` pins the
complete resolved Phase 0 environment, including test and plotting dependencies.
The lock targets Python 3.10 and includes Windows-only colorama via a marker.
Other platforms must validate their own environment before reporting results.
No notebooks or graph frameworks are required for Phase 0.

Optional PyTorch CPU backend (no training is performed):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-torch.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Record the resulting full package metadata. CUDA experiments require a separately
pinned, hardware-specific environment. Seed Python, NumPy and installed PyTorch
using `seed_everything`; pass explicit `random_state` to sklearn (or use
`seed_estimator`, which handles nested pipelines). New NumPy generators require
`np.random.default_rng(seed)`; independent library/worker RNGs must also receive
the configured seed. Set hash and CUDA workspace variables **before** Python and
CUDA initialization. Deterministic PyTorch algorithms fail if unsupported rather
than silently relaxing determinism. Bitwise equality across devices, drivers,
BLAS threading, Python/package versions or backends is not guaranteed.

## Structure

### Data quality notebook

`notebooks/02_data_quality.ipynb` contains a self-contained, read-only assessment
of every locally discovered patient PSV file. It documents all columns, temporal
recording patterns, labels, source differences and feature-specific future
recommendations. A display-only heatmap sample uses the configured seed; the
numeric summaries use the full cohort. Raw file hashes are verified before and
after execution. No imputation, model training or source-data correction occurs.

Install the optional pinned notebook environment and run from the repository
root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-notebooks.lock.txt
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name python3 --display-name "Python (project .venv)"
$env:PYTHONHASHSEED = "42"
.\.venv\Scripts\jupyter-execute.exe --inplace --timeout=2400 notebooks/02_data_quality.ipynb
```

Alternatively select the project's `.venv` kernel in your notebook editor and
run all cells. All calculations and interpretation are in the notebook itself.
Execution reads tens of thousands of source files, uses memory for the full
numeric cohort, and can take several minutes depending on local disk speed.
Aggregate CSVs, PNG/SVG figures and verification metadata are written under
`artifacts/data_quality/`, which is excluded from Git. All original files stay
unchanged. These cohort-wide diagnostic findings are not held-out model results.

| Path | Purpose |
|---|---|
| `configs/default.json` | Central, validated Phase 0 defaults |
| `src/utils/` | Config, RNG, plotting, environment/run artifacts |
| `src/data/split_data.py` | Patient partition creation and frozen manifests |
| `src/preprocessing/` | Train-only transformation and causal input interfaces |
| `src/graphs/policy.py` | Graph partition and timestamp guards |
| `src/evaluation/` | Binary, operational and official utility metrics |
| `scripts/init_experiment.py` | Metadata-only run initialization |
| `scripts/{prepare_data,run_training,run_evaluation}.py` | Existing future entrypoint placeholders |
| `notebooks/` | Executable data quality report and remaining analysis placeholders |
| `tests/` | Synthetic-only verification, temporary artifacts |
| `docs/evaluation.md` | Versioned metric definitions and edge cases |
| `data/` | Local raw/processed data and frozen splits; never committed |

## Configuration and splits

Load with `load_config("configs/default.json")`. Configurations, splits and runs
are plain dictionaries; access values with `config["seed"]`, `split["train"]`
and `run["path"]`. Use functions rather than custom classes. For example:

```python
from src.utils.config import load_config, split_config
from src.utils.artifacts import create_run, save_metrics

config = load_config()
other_split_settings = split_config(seed=123)
# run = create_run("artifacts", config, split, "pending-v1")
# save_metrics(run, metrics, partition="validation", purpose="selection", model_id="model-v1")
```

Keep course code straightforward: named functions, explicit loops and detailed
docstrings explaining inputs, outputs and methodological choices. Do not define
custom classes or use comprehensions. Library objects such as sklearn estimators
and Matplotlib axes remain useful inputs and outputs. Unknown keys fail rather than
being ignored. Default experiment seed is 42; predefined repeated experiment
seeds are 42, 123, 2026. Select an active experiment seed in a copied config.
The split seed is independent: normally keep it fixed across model seeds for
fair paired comparison. Record each repeated run separately. The 24-hour causal
window and 0.5 threshold are provisional infrastructure defaults, not clinical
or data-derived decisions.

`split_patients` takes **one row per patient**, with nonempty string patient IDs.
Use hospital-prefixed identifiers if IDs are not globally unique; group all
admissions of the same known patient if repeated stays exist. Hourly rows must
never be split. Default split is unstratified 70/20/10. Within each optional joint
stratum, training and validation sizes are floored and test gets the remainder;
small strata raise rather than silently falling back. Exact fractions can differ
for small cohorts. Input order does not affect the split.

Optional `stratify_by=["hospital", "ever_septic"]` requires reviewed patient-level
metadata; using outcomes for stratification does not authorize outcome features.
For cross-system evaluation, `held_out_hospitals=["B"]` assigns those systems
entirely to test and divides remaining patients by the train:validation ratio.
This deliberately overrides the nominal test fraction. Document this protocol
change. Never choose held-out systems after inspecting model performance.

```python
from src.data.split_data import split_patients, save_split, load_split, assert_cohort
from src.utils.config import load_config

config = load_config("configs/default.json")
# patient_table is a reviewed one-row-per-patient registry, once data are available.
# split = split_patients(patient_table, config["split"])
# save_split(split, "data/splits/cohort-v1.json")  # parent directory must exist
# split = load_split("data/splits/cohort-v1.json")
```

Manifests store exact patient IDs, split rules, a cohort-metadata fingerprint and
a content hash. Save is write-once; reload detects corruption. Reuse the frozen
manifest and call `assert_cohort(split, patient_ids)` before applying it to a loaded patient universe.
Changed cohort metadata requires regenerating/reviewing a new manifest; do not
overwrite one. Identifier manifests are sensitive local data and are ignored.

## Temporal and leakage rules

Predict at whole elapsed hours from admission. Features must be measured **and
available** by that prediction hour; record delayed availability explicitly.
`causal_window` exposes only a single patient's `(t-window,t]` observations and
explicit feature allowlist, sorted chronologically. No backward fills, centered
windows, full-admission statistics or future interpolation are allowed.
All aggregations must consume this causal window; labels are never predictors.
Common label/metadata names are rejected, but investigators must review the
allowlist for aliases and indirect outcome proxies too.

`fit_preprocessor(transformer, X, patient_ids, split)` clones and fits a
caller-selected sklearn transformer using exactly the training patient universe.
It returns a dictionary containing the fitted transformer and split ID.
`transform_data(preprocessor, X, patient_ids, split)` applies it without refitting
and rejects a mismatched split.
The same rule applies to imputation, scaling, encoders, feature selection,
dimensionality reduction and any learned graph parameters. In cross-validation,
create fold-local splits and fit fresh transformations in each fold. These functions
do not establish temporal availability; use the causal input contract first.
Missingness policies and preprocessing methods remain undecided.

Original PhysioNet labels are preserved. An early-warning horizon is a separate
target decision, not an implicit shift. Unsupported alternate targets/horizons
raise until their versioned definition and tests are implemented.

Inductive graphs are the default. `graph_observations` rejects cross-partition
patient inputs and consumes causal windows. Fit feature relations, similarity
metrics and neighbor indexes on training only. No labels, future observations,
held-out-derived edges, scaling or topology may enter training graph construction.
Validation/test inference uses frozen training rules; any reference-to-training
attachment must receive its own reviewed interface before implementation.
Transductive graphs would expose held-out covariates/topology and are a different
research protocol; config can name that assumption, but the guard rejects it
until an explicit implementation and review exist. No graph builder is created.

## Visualization conventions

Use `plot_style("exploratory")` for investigation and `"presentation"` for reports;
styles are scoped and restore global Matplotlib settings. Seaborn palettes use
accessible categorical colors, with redundant markers/dashes and bar hatches.
Grayscale mode is available. Sequential magnitudes use perceptually uniform
viridis; diverging scales require a meaningful midpoint. When using the returned
diverging colormap, apply `matplotlib.colors.TwoSlopeNorm(vcenter=midpoint)`;
the palette alone does not center data. Never use jet/rainbow as a default.

Following the requested Lecture 05 principles, prefer position/length for precise
comparisons: bars for category magnitudes and lines for ordered time trends.
Use question-driven titles, explicit units and denominators, distinguish counts
from rates/proportions, and add a legend for multiple series. `labeled_plot`
requires titles/labels, orders line x values and starts nonnegative bars at zero.
Time coordinates must be numeric elapsed hours or datetime values, never unsorted
calendar strings. Line limits depend on the question; disclose any truncation.
Avoid dual axes, area/bubble distortions, misleading aspect ratios and selective
data ranges. Inspect ticks, spacing and annotations before reporting. Titles,
labels and annotations can be overridden; figures/axes remain accessible.
No lecture file was supplied, so defaults implement the principles stated in the
task rather than claiming a page-by-page review of course materials.

`export_figure` writes 300-DPI PNG and vector SVG with descriptive UTC/UUID names
and closes by default, including on export failure. Use `close=False` only when
explicitly retaining a figure, and close it yourself afterwards. Fonts, line
widths and moderate dimensions prioritize readability over decoration.

## Evaluation and artifacts

See [the evaluation specification](docs/evaluation.md) for PR-AUC/AP, AUROC,
precision, recall, F1, FPR, Brier, official utility, episode rates and lead time.
The utility uses the [official PhysioNet reference scorer](https://github.com/physionetchallenges/evaluation-2019)
at a pinned commit and is checked against its file-based implementation.

Once a real split is reviewed, initialize a run without training:

```powershell
.\.venv\Scripts\python.exe -m scripts.init_experiment --config configs/default.json --split data/splits/cohort-v1.json --preprocessing-version pending-v1
```

Every run has a UTC/UUID directory containing `config.json`, `split.json`,
`metadata.json` and `metrics/`, `predictions/`, `models/`, `preprocessing/`,
`plots/`, `reports/`. Initialization creates no fake model. Metadata records
Python, OS, packages, device/backend, Git commit/dirty state and source fingerprint.
Commit source before reportable experiments; a dirty flag/fingerprint identifies
changes but does not archive them. Preserve a source snapshot for dirty runs.

Save probability predictions as CSV with patient ID, prediction hour, partition,
original label, probability, thresholded alarm and model ID. Save model and
fitted preprocessing only after actual training, using joblib for sklearn and
state dicts plus architecture config for PyTorch. Never load untrusted pickle
files. Register each existing artifact with `register_artifact(run, relative_path, kind=...,
model_id=..., hyperparameters=...)`. Metadata links its checksum to model ID,
hyperparameters, preprocessing version, split, seed and code revision. Use a
shared model ID for model, pipeline, prediction and metric artifacts; register
the hyperparameter JSON too. Model/pipeline saving is left to future training
entrypoints rather than choosing a model framework now.

`save_metrics(run, metrics, ...)` writes strict human-readable JSON, rejects test selection and
requires an explicit frozen final protocol. The guard is per run; team procedure
must prevent repeated test tuning across runs. Prefer JSON configs and metrics,
CSV predictions, and PNG/SVG plots. Outputs and data stay out of Git.

## Decisions pending actual data and protocol review

Confirm unique patient/admission IDs, hospital mapping, cohort eligibility,
patient-level prevalence and feasible strata; then freeze the split. Confirm
clock origin, hour coverage, measurement availability, missingness and censoring.
Choose preprocessing, causal features/window lengths and graph representations
on training/validation. Define any alternate early-warning target, true onset,
lead window, false-alert exposure/matching and refractory policy explicitly.
Select thresholds, calibration, repeated-seed reporting and uncertainty protocols
before the single final test evaluation. Choose hardware and pin its backend.

All tests use clearly labeled synthetic fixtures and temporary output folders.
No real patient data are downloaded, analyzed or used for tests.
