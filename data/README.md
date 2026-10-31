# Local data only

`raw/` contains locally supplied source material, including patient PSV files in
the discovered training partitions and documentation/assets. The data quality
notebook (`notebooks/02_data_quality.ipynb`) reads these files for diagnosis only
and verifies their content hashes before and after execution. It downloads no
patient data and performs no source-data correction, imputation or model training.
Future `interim/`, `processed/` and `splits/` contents are ignored by Git.
Do not commit patient records or identifier manifests. Tests generate synthetic
data in memory and temporary directories only. Diagnostic CSVs and figures go
under `artifacts/data_quality/`, not into this directory. Source partitions must
not be mistaken for a future model's train/validation/test split.
