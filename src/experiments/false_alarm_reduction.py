"""Run notebook 07 alarm evaluation with policies locked on validation."""

import hashlib
import json

import pandas as pd

from src.evaluation.false_positive_optimization import (
    ICU_TARGETS,
    POLICY_NAMES,
    grid,
    icu_from_units,
    icu_thresholds_for,
    icu_types,
    score_alarm_policy,
    select_icu_candidate,
    threshold_for_sensitivity,
)
from src.experiments import output_dirs, parser, read_table, require, run_id
from src.utils.config import PROJECT_ROOT, RESULTS_DIR


def evaluate_locked_policies(hourly_dir, result):
    """Lock alarm policies on validation and score them on all evaluation splits.

    Args:
        hourly_dir (Path): Directory containing aligned hourly risk predictions and
            model score tables.
        result (Path): Directory for the policy lock, candidate table, and evaluation
            results.

    Returns:
        pd.DataFrame: DataFrame with scores for all risk series and policy families
            across validation and both test splits.

    Raises:
        ValueError: If required risk series or evaluation splits are missing, risks are
            missing, or labels are invalid.
        AssertionError: If recorded ICU hours, model metadata, or policy row counts fail
            consistency checks.
    """
    source = require(hourly_dir / "hourly_predictions.csv.gz")
    archive = pd.read_csv(source)
    archive = archive.sort_values(["Split", "Patient_ID", "ICULOS"])
    risk_columns = [col for col in archive if col.startswith("Risk_")]
    expected = {
        f"Risk_{model}_{variant}"
        for model in ("RF", "XGB", "V4")
        for variant in ("Without", "With")
    }
    if (
        set(risk_columns) != expected
        or set(archive["Split"]) != {"Validation", "Internal", "External"}
        or archive[risk_columns].isna().any().any()
        or not archive["SepsisLabel"].isin([0, 1]).all()
    ):
        raise ValueError(
            "Alarm scoring requires all six risk series and all three evaluation splits."
        )
    assert archive.groupby(["Split", "Patient_ID"])["ICULOS"].diff().dropna().eq(1).all()
    model_names = {"RF": "Random Forest", "XGB": "XGBoost", "V4": "V4 LSTM-GAT"}
    ap_choices = read_table(hourly_dir, "validation_selected_hourly")
    ap_variants = ap_choices[["Model", "Variant"]].drop_duplicates().set_index("Model")["Variant"]

    alarm_patient_groups = {}
    for split, frame in archive.groupby("Split"):
        alarm_patient_groups[split] = [
            {
                "y": rows["SepsisLabel"].to_numpy(),
                "icu": icu_from_units(rows.iloc[0]),
                "risks": rows[risk_columns].to_numpy(),
            }
            for _, rows in frame.groupby("Patient_ID", sort=False)
        ]

    locked_policies = {}
    validation_alarm_rows = []
    icu_tuning_rows = []
    for column_index, column in enumerate(risk_columns):
        val_patients = alarm_patient_groups["Validation"]
        for patient in val_patients:
            patient["risk"] = patient["risks"][:, column_index]
        start = float(threshold_for_sensitivity(val_patients, 0.80, "risk"))
        original_thresholds = dict.fromkeys(icu_types, start)
        original = score_alarm_policy(val_patients, original_thresholds)
        silenced = score_alarm_policy(val_patients, original_thresholds, 3)

        candidates = []
        for target in ICU_TARGETS:
            thresholds = icu_thresholds_for(val_patients, target, risk_key="risk")
            candidates.append(
                {
                    "ICU Target": target,
                    "Thresholds": thresholds,
                    **score_alarm_policy(val_patients, thresholds, 3),
                }
            )
        min_detected = original["Detected Patients"]
        icu_tuning_rows.extend(
            {
                "Risk Series": column,
                "Minimum Detections": min_detected,
                **row,
            }
            for row in candidates
        )
        icu = select_icu_candidate(candidates, min_detected)
        scores = [original, silenced, icu]
        eligible = [i for i, row in enumerate(scores) if row["Detected Patients"] >= min_detected]
        chosen = min(
            eligible,
            key=lambda i: (-scores[i]["PhysioNet Utility"], scores[i]["False Notifications"], i),
        )
        locked_policies[column] = {
            "selected_policy": POLICY_NAMES[chosen],
            "minimum_validation_detections": min_detected,
            "icu_target": icu["ICU Target"],
            "thresholds": dict(
                zip(POLICY_NAMES, [original_thresholds, original_thresholds, icu["Thresholds"]])
            ),
        }
        validation_alarm_rows.extend(
            {
                "Risk Series": column,
                "Dataset": "Validation",
                "Policy": policy,
                **{
                    key: value
                    for key, value in row.items()
                    if key not in {"Thresholds", "ICU Target"}
                },
            }
            for policy, row in zip(POLICY_NAMES, scores)
        )

    alarm_lock = {
        "source": source.relative_to(PROJECT_ROOT).as_posix(),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "graph_probability_seed": 42,
        "original_threshold": "Highest threshold reaching >= 80% hourly sensitivity on Hospital A validation",
        "icu_threshold_grid": grid.tolist(),
        "icu_targets": ICU_TARGETS,
        "selection": "Maximize validation utility subject to detections >= original. Tie: fewer false notifications, then policy order.",
        "policy_order": POLICY_NAMES,
        "series": locked_policies,
    }
    (result / "locked_alarm_policies.json").write_text(json.dumps(alarm_lock, indent=2))
    pd.DataFrame(icu_tuning_rows).to_csv(
        result / "locked_icu_validation_candidates.csv", index=False
    )

    alarm_rows = list(validation_alarm_rows)
    for column_index, column in enumerate(risk_columns):
        lock = locked_policies[column]
        for split in ["Internal", "External"]:
            patients = alarm_patient_groups[split]
            for patient in patients:
                patient["risk"] = patient["risks"][:, column_index]
            for index, policy in enumerate(POLICY_NAMES):
                alarm_rows.append(
                    {
                        "Risk Series": column,
                        "Dataset": split,
                        "Policy": policy,
                        **score_alarm_policy(
                            patients, lock["thresholds"][policy], 3 if index else 0
                        ),
                    }
                )

    locked_alarm_results = pd.DataFrame(alarm_rows)
    labels = locked_alarm_results["Risk Series"].str.split("_", expand=True)
    locked_alarm_results.insert(0, "Model", labels[1].map(model_names))
    locked_alarm_results.insert(1, "Hourly Features", labels[2])
    locked_alarm_results.insert(2, "Seed", 42)
    source_runs = read_table(hourly_dir, "with_vs_without").rename(
        columns={"Variant": "Hourly Features", "Approach": "Features"}
    )
    run_keys = ["Model", "Hourly Features"]
    run_metadata = source_runs[run_keys + ["Features", "Balancing"]].drop_duplicates()
    locked_alarm_results = locked_alarm_results.merge(
        run_metadata, on=run_keys, how="left", validate="many_to_one"
    )
    assert locked_alarm_results[["Features", "Balancing"]].notna().all().all()
    locked_alarm_results["Validation-AP Selected Variant"] = (
        locked_alarm_results["Model"].map(ap_variants).eq(locked_alarm_results["Hourly Features"])
    )
    locked_alarm_results["Validation-Selected Policy"] = [
        policy == locked_policies[column]["selected_policy"]
        for column, policy in zip(
            locked_alarm_results["Risk Series"], locked_alarm_results["Policy"]
        )
    ]
    assert len(locked_alarm_results) == 54
    assert not locked_alarm_results.duplicated(["Risk Series", "Dataset", "Policy"]).any()
    counts_at_start = locked_alarm_results.loc[
        locked_alarm_results["Policy"].eq("Original")
    ].set_index(["Risk Series", "Dataset"])["False Notifications"]
    locked_alarm_results["False Notification Reduction (%)"] = [
        100 * (1 - row["False Notifications"] / counts_at_start[row["Risk Series"], row["Dataset"]])
        for _, row in locked_alarm_results.iterrows()
    ]
    locked_alarm_results.to_csv(result / "locked_alarm_policy_results.csv", index=False)

    return locked_alarm_results


def main():
    """Evaluate locked alarm policies and optional historical comparisons."""
    p = parser(__doc__)
    p.add_argument(
        "--historical",
        action="store_true",
        help="Also reconstruct the earlier exploratory V4/RF comparisons.",
    )
    args = p.parse_args()
    name = run_id(args)
    hourly_dir = (
        RESULTS_DIR / "hourly_dynamics"
        if args.replay
        else RESULTS_DIR / "python_runs" / name / "hourly_dynamics"
    )
    require(hourly_dir / "hourly_predictions.csv.gz")
    result, _, _ = output_dirs(name, "false_alarm_reduction")
    table = evaluate_locked_policies(hourly_dir, result)
    print(f"Scored {len(table)} policies across validation and both test splits.", flush=True)
    if args.historical:
        from src.experiments.historical_alarms import historical_runs

        graph_results = (
            RESULTS_DIR / "vital_sign_graphs"
            if args.replay
            else RESULTS_DIR / "python_runs" / name / "vital_graphs"
        )
        historical_runs(graph_results, name, hourly_dir, result, archived=args.replay)


if __name__ == "__main__":
    main()
