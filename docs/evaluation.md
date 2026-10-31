# Evaluation contract, version 1

All fixtures and verification outputs are synthetic. No experimental results exist.

## Binary hourly evaluation

Positive class is unmodified `SepsisLabel == 1`. Each row represents one hourly
prediction. Probabilities must be finite in [0,1]; prediction is `p >= threshold`.
The provisional threshold is 0.5. Choose thresholds on training/validation only,
then freeze them before final test evaluation. Rows are pooled (micro evaluation),
so longer admissions contribute more observations. Patient-balanced metrics and
patient-bootstrap uncertainty estimates are separate future analyses.

| Output | Definition |
|---|---|
| `pr_auc_ap` | sklearn average precision, step-wise recall-weighted precision; not trapezoidal PR integration |
| `auroc` | sklearn ROC area, ties receive half credit |
| `precision` | TP/(TP+FP) |
| `recall` | TP/(TP+FN) |
| `f1` | 2TP/(2TP+FP+FN) |
| `false_positive_rate` | FP/(FP+TN), hourly negative observations |
| `brier_score` | mean squared probability error |

Precision, recall and F1 use zero when their denominator is zero. AUROC is
undefined for a single class; AP is undefined with no positives; FPR is undefined
with no negatives. Undefined values are Python `None`, JSON `null`, never zero
or nonstandard JSON NaN. Empty, nonbinary or misaligned inputs are errors.
These conventions differ from some challenge binary metric edge cases; only the
utility is claimed to match the official implementation.

## Official PhysioNet utility

The complete reference scorer is vendored unchanged, with its BSD license,
immutable commit and SHA-256 checksums in `src/evaluation/_official/`.
Source: https://github.com/physionetchallenges/evaluation-2019

`sepsis_utility` calls its per-patient utility and reproduces its cohort
normalization: `(sum(observed)-sum(inaction))/(sum(best)-sum(inaction))`.
Tests compare the wrapper with the official file-based scorer on a synthetic
mixed cohort, plus the upstream documented numerical example and checksum tests.
Timing parameters are -12, -6, +3 hours; TP maximum 1, FN minimum -2,
FP -0.05, TN 0. Utility scores every hourly alarm, without episode suppression.
It requires complete equally spaced hourly sequences in patient order. Do not
drop missing hours or pass episode starts as predictions. Supplied labels remain
unchanged; the scorer's internal onset convention is not a new target definition.
The undefined zero-denominator case returns `None` instead of upstream NaN/Inf.

## Operational metrics (provisional, explicit)

`alert_episodes`: a run of positive hourly alarms counts once. A negative hour or
a gap greater than one hour ends a run. Optional refractory suppression ignores
new starts at or within the configured number of hours after the last accepted
start. Suppressed runs do not generate a delayed alarm while still positive.
Hours must be strictly increasing and expressed as elapsed hours from admission.

`false_alerts_per_patient_day`: false episode starts in never-septic patients
divided by the sum of their explicitly supplied observed exposure hours / 24.
This is an aggregate rate, not a mean of per-patient rates. It excludes septic
patients entirely; it does not silently classify early alarms in septic patients
as false. The return includes numerator and denominator. No qualifying exposure
returns `None`. Confirm censoring and exposure definitions with actual data.

`detection_lead_time`: onset hour minus the first episode start in the inclusive
window `[onset - lead_window_hours, onset]`. Onset must come from a separately
reviewed definition; it is never inferred by this function from the first label.
The lead window must be configured explicitly. No eligible alarm returns `None`.
Report detected/eligible septic patient counts alongside any conditional median
lead time; missed cases must remain visible. Post-onset detections are not early
detections. Alternative matching, repeat-alert policies and onset definitions
require a versioned specification and tests before implementation.

## Test isolation

Model/hyperparameter selection, feature selection, calibration, graph tuning and
threshold tuning use training/validation only. Freeze model, preprocessing,
threshold and evaluation protocol before opening the held-out test partition.
`save_metrics(run, metrics, ...)` rejects test selection and requires `frozen=True`
for final test recording. It allows only one test record per run. This is an
accidental-misuse guard, not access control: no library can prevent a researcher
from reading local test data or repeatedly creating new runs. Keep the test
manifest under protocol control and document any later test reuse.
