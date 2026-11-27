# Early Sepsis Prediction Using Vital-Sign Relationships

This project predicts sepsis risk at each ICU hour using PhysioNet/CinC Challenge 2019 data. It compares tabular, recurrent, and vital-sign graph models, then evaluates the trade-off between false alarms and early detection. Hospital A validation guides model and threshold selection, and Hospital B provides an external test.

## Setup

```bash
git clone https://github.com/Sarra-Chouk/early-sepsis-prediction.git
cd early-sepsis-prediction
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On macOS, run `brew install libomp` if XGBoost reports a missing OpenMP runtime. [Homebrew libomp](https://formulae.brew.sh/formula/libomp)

Download training sets A and B. Put the extracted `.psv` files directly in `data/raw/hospital_A/` and `data/raw/hospital_B/`, respectively. [PhysioNet data download](https://physionet.org/content/challenge-2019/1.0.0/#accessing-the-data)

## Run the pipeline

Run from the repository root. Use a fresh run ID for each full rerun. Training can take several hours.

```bash
python -m src.data.split_data
python -m src.preprocessing.preprocess

RUN_ID=sepsis-001
python -m src.experiments.baselines --run-id "$RUN_ID"
python -m src.experiments.vital_graphs --run-id "$RUN_ID"
python -m src.experiments.hourly_dynamics --run-id "$RUN_ID"
python -m src.experiments.false_alarm_reduction --run-id "$RUN_ID"
python -m src.experiments.results_analysis --run-id "$RUN_ID"
python -m src.experiments.explainability --run-id "$RUN_ID"
```
Explainability needs the B2 random forest saved by `false_alarm_reduction --historical`; with `--replay` it uses the random forest saved by notebook 07.

Each run saves tables, figures, and models under `results/python_runs/`, `figures/python_runs/`, and `models/python_runs/`. To browse the original experiments, launch `python -m notebook` and open [`notebooks/`](notebooks/).

## Results

- In the V4 topology comparison, k=2 led validation (0.117 AUPRC) and Hospital A test (0.118). On Hospital B, the random graph scored 0.077 and k=2 scored 0.076. [Topology comparison](figures/results/validation_locked/selected_topology_vs_controls.png)
- Three-hour silencing reduced V4’s false notifications per patient-day by about 70% on both test sets, with lower hourly sensitivity. [Alarm trade-offs](figures/results/validation_locked/locked_alarm_tradeoffs.png)
- SHAP on the random forest shows that breathing rate, temperature, heart rate and ICU type drive the risk. Hours in the ICU is the strongest input for both models: shuffling it removes more than half of V4's validation AUPRC. [SHAP summary](figures/explainability/shap_rf_summary.png)

To regenerate the archived results figures directly, run `python -m src.experiments.results_analysis --replay --run-id archive-figures`.
