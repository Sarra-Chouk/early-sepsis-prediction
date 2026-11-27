"""Exploratory notebook 07 comparisons evaluated under their original rules."""

import json

import joblib
import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

from src.data.load_data import processed_files, read_processed_patient
from src.evaluation.error_analysis import group_report, icu_time_report, patient_groups
from src.evaluation.false_positive_optimization import (
    alert_summary,
    apply_group_thresholds,
    apply_persistence,
    apply_rising,
    apply_silencing,
    apply_silencing_escalation,
    apply_threshold,
    apply_time_thresholds,
    caught_pct,
    count_summary,
    distance,
    evaluate,
    grid,
    icu_from_units,
    icu_thresholds_for,
    icu_types,
    make_reference,
    onset_bin,
    sanity,
    silence_one,
    smooth_risk,
    threshold_for_sensitivity,
    to_rank,
    tune_for_sensitivity,
)
from src.experiments import read_table, require, split_directories, split_hashes
from src.features.model_inputs import (
    TARGET,
    VITAL_SIGNS,
    feature_sets,
    graph_schema,
    history_features_fast,
    load_table,
)
from src.models.vital_graph import VitalGraphModel, load_graph_state
from src.training.train_neural import BATCH_SIZE
from src.training.train_tabular import fit_tabular
from src.utils.config import MODELS_DIR, SEED

T80 = 0.31


def load_graph(graph_results, model_dir, schema, balancing, archived):
    """Load the historical V4 model for a specified balancing method.

    Args:
        graph_results (Path): Directory containing the selected graph and adjacency
            tables.
        model_dir (Path): Directory containing graph checkpoint files.
        schema (tuple): Tuple of ordered features, vital-node indices, and context
            indices.
        balancing (str): Balancing method used to fit V4.
        archived (bool): Whether the input uses the archived notebook checkpoint format.

    Returns:
        VitalGraphModel: V4 model with validated weights in evaluation mode.

    Raises:
        ValueError: If checkpoint metadata or graph buffers differ from the expected
            schema.
    """
    stem = f"V4_{balancing.lower().replace(' ', '_')}_model"
    chosen = (
        read_table(graph_results, "selected_graphs")
        .set_index("Balancing")
        .at[balancing, "Selected Graph"]
    )
    if chosen == "V2":
        adjacency = torch.ones((len(VITAL_SIGNS), len(VITAL_SIGNS)), dtype=torch.bool)
    else:
        frame = pd.read_csv(require(graph_results / "vital_graph_adjacency.csv"), index_col=0)
        adjacency = torch.tensor(frame.loc[VITAL_SIGNS, VITAL_SIGNS].to_numpy(), dtype=torch.bool)
    features, nodes, other = schema
    path = require(model_dir / f"{stem}.pt")
    if not archived:
        config = json.loads(require(path.with_suffix(".json")).read_text())
        if (
            config["features"] != features
            or config["balancing"] != balancing
            or config["split_manifest_sha256"] != split_hashes()
        ):
            raise ValueError(f"Incompatible historical alarm model {path}.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    return load_graph_state(VitalGraphModel(nodes, other, adjacency, use_other=True), state).eval()


@torch.no_grad()
def predict_graph(model, patients, preprocessor, key, *, embeddings=False):
    """Store V4 risks or classifier-input embeddings for each patient.

    Args:
        model (VitalGraphModel): Graph model used for CPU inference.
        patients (list[dict]): Patient dictionaries with "X" features and "y" labels,
            updated in place.
        preprocessor (Pipeline): Fitted transformer for the graph inputs.
        key (str): Patient dictionary key for the output array.
        embeddings (bool): Whether to capture classifier inputs instead of hourly
            probabilities.
    """
    captured = []
    hook = None
    if embeddings:
        hook = model.classifier.register_forward_hook(
            lambda module, args, output: captured.append(args[0].detach().cpu().numpy())
        )
    try:
        for start in range(0, len(patients), BATCH_SIZE):
            batch = patients[start : start + BATCH_SIZE]
            inputs = [
                torch.as_tensor(preprocessor.transform(patient["X"]), dtype=torch.float32)
                for patient in batch
            ]
            risk = torch.sigmoid(model(pad_sequence(inputs, batch_first=True))).numpy()
            values = captured.pop() if embeddings else risk
            for patient, row in zip(batch, values):
                patient[key] = row[: len(patient["y"])]
    finally:
        if hook is not None:
            hook.remove()


def read_patients(directory, features, files=None):
    """Load chronological feature and label arrays for historical alarm analysis.

    Args:
        directory (Path): Processed split directory used when files is None.
        features (list[str]): Ordered feature columns including the ICU and demographic
            fields.
        files (Iterable[Path] | None): Optional ordered collection of specific patient
            files to read.

    Returns:
        list[dict]: List of patient dictionaries with file IDs, inputs, labels, hours,
            and ICU groups.
    """
    patients = []
    indices = {name: i for i, name in enumerate(features)}
    for path in processed_files(directory) if files is None else files:
        frame = read_processed_patient(path, columns=[*features, TARGET])
        patient = {
            "id": path.name.removesuffix(".csv.gz"),
            "X": frame[features].to_numpy(),
            "y": frame[TARGET].to_numpy(),
            "hours": frame["ICULOS"].to_numpy(),
        }
        patient["icu"] = patient_groups(patient, indices)["ICU type"]
        patients.append(patient)
    return patients


def raw_distance(X, train_mean, train_cov_inv):
    """Compute distances from the training reference in input feature space.

    Args:
        X (np.ndarray): Matrix with one transformed feature vector per hour.
        train_mean (np.ndarray): Mean training feature vector.
        train_cov_inv (np.ndarray): Inverse or pseudoinverse of the training covariance
            matrix.

    Returns:
        np.ndarray: Mahalanobis distance for each input row.
    """
    d = X - train_mean
    return np.sqrt(np.einsum("ij,jk,ik->i", d, train_cov_inv, d))


def threshold_experiments(val, result):
    """Run and save the historical V4 validation alarm sweeps.

    Args:
        val (list[dict]): Validation patients with labels and V4 risks. Alarm arrays are
            updated during the sweeps.
        result (Path): Directory for the threshold, silencing, persistence, and related
            comparison CSVs.

    Returns:
        dict[str, int]: Patient and alert counts at the original validation threshold.
    """
    exact_t80 = threshold_for_sensitivity(val, 0.80)
    print(f"80% sensitivity threshold on validation: {exact_t80:.4f}, used: {T80}")

    apply_threshold(val, T80)
    start_val = count_summary(val)

    sweep = []
    for t in np.linspace(0.05, 0.95, 60):
        apply_threshold(val, t)
        sweep.append({"Threshold": t, **evaluate(val)})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(result / "v4_threshold_sweep_validation.csv", index=False)

    candidates = {
        "Start (80% sens)": T80,
        "Max utility": sweep.loc[sweep["Utility"].idxmax(), "Threshold"],
        "70% sens": threshold_for_sensitivity(val, 0.70),
        "60% sens": threshold_for_sensitivity(val, 0.60),
    }
    higher = []
    for method, t in candidates.items():
        apply_threshold(val, t)
        higher.append(
            {
                "Method": method,
                "Threshold": round(float(t), 3),
                **count_summary(val),
                **evaluate(val),
            }
        )

    higher_df = pd.DataFrame(higher)
    higher_df.to_csv(result / "v4_higher_thresholds.csv", index=False)

    fair = [tune_for_sensitivity(val, "Baseline", lambda ps, t: apply_threshold(ps, t))]
    for w in [3, 6]:
        key = smooth_risk(val, w)
        fair.append(
            tune_for_sensitivity(
                val, f"Smoothing {w}h", lambda ps, t, key=key: apply_threshold(ps, t, risk_key=key)
            )
        )
    for k in [2, 3]:
        fair.append(
            tune_for_sensitivity(
                val, f"Persistence {k}h", lambda ps, t, k=k: apply_persistence(ps, t, k)
            )
        )

    fair_df = pd.DataFrame(fair)
    fair_df.to_csv(result / "v4_fp_methods_80sens.csv", index=False)

    length_rows = []
    for s in [0, 1, 2, 3, 4, 6, 8, 12, 24]:
        if s == 0:
            apply_threshold(val, T80)
        else:
            apply_silencing(val, T80, silence_hours=s)
        length_rows.append(
            {
                "Silence (h)": s,
                "Split": "Validation",
                **count_summary(val),
                **alert_summary(val),
                **sanity(val),
            }
        )

    length_df = pd.DataFrame(length_rows)
    length_df.to_csv(result / "v4_silence_lengths.csv", index=False)

    apply_silencing(val, T80, silence_hours=3)
    esc = [{"Method": "3h silence", **count_summary(val)}]
    for high in [0.45, 0.55, 0.65, 0.75]:
        apply_silencing_escalation(val, T80, 3, high)
        esc.append({"Method": f"3h silence + escalation >{high}", **count_summary(val)})

    esc_df = pd.DataFrame(esc)
    esc_df.to_csv(result / "v4_escalation.csv", index=False)

    low = []
    for t in [0.31, 0.28, 0.25, 0.22, 0.20, 0.18, 0.15, 0.12, 0.10]:
        apply_silencing(val, t, silence_hours=3)
        low.append({"Threshold": t, **count_summary(val), **sanity(val)})

    low_df = pd.DataFrame(low)
    low_df.to_csv(result / "v4_lower_threshold_3h.csv", index=False)

    rising = []
    for delta in [0.0, 0.05, 0.10, 0.15, 0.20]:
        apply_rising(val, T80, delta)
        rising.append({"Delta (rise needed)": delta, **count_summary(val), **sanity(val)})

    rising_df = pd.DataFrame(rising)
    rising_df.to_csv(result / "v4_rising_trigger.csv", index=False)
    return start_val


def raw_filter(val, train_directory, features, preprocessor, result):
    """Evaluate V4 silencing with input-space outlier filters on validation.

    Args:
        val (list[dict]): Validation patients with raw inputs, labels, and V4 risks.
            Filtered risks and alarms are stored in place.
        train_directory (Path): Processed training directory used to fit the distance
            reference.
        features (list[str]): Ordered input columns used by V4.
        preprocessor (Pipeline): Fitted transformer for the graph inputs.
        result (Path): Directory for the filter comparison CSV.
    """
    rng = np.random.default_rng(SEED)
    train_files = processed_files(train_directory)
    sample_files = rng.choice(train_files, size=3000, replace=False)
    train_hours = np.concatenate(
        [
            preprocessor.transform(read_processed_patient(f)[features].to_numpy())
            for f in sample_files
        ]
    )
    train_mean = train_hours.mean(axis=0)
    train_cov_inv = np.linalg.pinv(np.cov(train_hours, rowvar=False))

    for p in val:
        p["raw_dist"] = raw_distance(preprocessor.transform(p["X"]), train_mean, train_cov_inv)
    val_raw = np.concatenate([p["raw_dist"] for p in val])

    apply_silencing(val, T80, silence_hours=3)
    unknown_rows = [{"Method": "3h silence", **count_summary(val)}]
    for pct in [1, 5, 10]:
        cut = np.percentile(val_raw, 100 - pct)
        for p in val:
            p["unknown"] = p["raw_dist"] > cut
            p["risk_filtered"] = np.where(p["unknown"], 0.0, p["risk_v4"])
        apply_silencing(val, T80, silence_hours=3, risk_key="risk_filtered")
        sep = np.mean(np.concatenate([p["unknown"] for p in val if p["y"].any()]))
        cln = np.mean(np.concatenate([p["unknown"] for p in val if not p["y"].any()]))
        unknown_rows.append(
            {
                "Method": f"3h silence + Unknown top {pct}%",
                **count_summary(val),
                "% hours unknown (septic)": round(100 * sep, 1),
                "% hours unknown (non-septic)": round(100 * cln, 1),
            }
        )

    unknown_df = pd.DataFrame(unknown_rows)
    unknown_df.to_csv(result / "v4_unknown_filter.csv", index=False)


def rf_experiments(val, result):
    """Compare random forest silencing and the historical rank ensemble.

    Args:
        val (list[dict]): Validation patients with V4 and random forest risks and
            labels.
        result (Path): Directory for the silencing and ensemble comparison CSVs.

    Returns:
        float: Random forest threshold selected at the validation sensitivity target.
    """
    t80_rf = threshold_for_sensitivity(val, 0.80, risk_key="risk_rf")
    print(f"RF threshold (80% sensitivity on validation): {t80_rf:.4f}")

    rf_rows = []
    for s in [0, 1, 2, 3, 4, 6, 8, 12, 24]:
        if s == 0:
            apply_threshold(val, t80_rf, risk_key="risk_rf")
        else:
            apply_silencing(val, t80_rf, silence_hours=s, risk_key="risk_rf")
        rf_rows.append(
            {"Silence (h)": s, "Split": "Validation", **count_summary(val), **sanity(val)}
        )

    rf_df = pd.DataFrame(rf_rows)
    rf_df.to_csv(result / "rf_silence_lengths.csv", index=False)

    ref_v4 = np.sort(np.concatenate([p["risk_v4"] for p in val]))
    ref_rf = np.sort(np.concatenate([p["risk_rf"] for p in val]))

    for p in val:
        p["risk_ens"] = (to_rank(p["risk_v4"], ref_v4) + to_rank(p["risk_rf"], ref_rf)) / 2
    t80_ens = threshold_for_sensitivity(val, 0.80, risk_key="risk_ens")

    ens = []
    for model_name, key, t in [
        ("V4 (graph)", "risk_v4", T80),
        ("RF (baseline)", "risk_rf", t80_rf),
        ("Combined RF + V4", "risk_ens", t80_ens),
    ]:
        apply_silencing(val, t, silence_hours=3, risk_key=key)
        ens.append({"Model": model_name, **count_summary(val), **sanity(val)})

    ens_df = pd.DataFrame(ens)
    ens_df.to_csv(result / "ensemble_3h.csv", index=False)
    return t80_rf


def weight_and_errors(val, features_idx, result):
    """Report V4 class-weight comparisons and subgroup errors on validation.

    Args:
        val (list[dict]): Validation patients with weighted and unweighted V4 risks,
            features, and labels.
        features_idx (dict[str, int]): Mapping from feature names to indices for patient
            subgrouping.
        result (Path): Directory for the balancing and error analysis CSVs.
    """
    t80_nb = threshold_for_sensitivity(val, 0.80, risk_key="risk_v4_nb")

    weight = []
    for model_name, key, t in [
        ("V4 weighted (45x)", "risk_v4", T80),
        ("V4 no weight (1x)", "risk_v4_nb", t80_nb),
    ]:
        apply_silencing(val, t, silence_hours=3, risk_key=key)
        weight.append({"Model": model_name, **count_summary(val), **sanity(val)})

    weight_df = pd.DataFrame(weight)
    weight_df.to_csv(result / "v4_class_weight_3h.csv", index=False)

    apply_silencing(val, T80, silence_hours=3)
    error_tables = []
    for group_name in ["ICU type", "Age", "Sex"]:
        t = group_report(val, group_name, features_idx)
        t.insert(0, "Split", "Validation")
        t.insert(1, "Grouped by", group_name)
        error_tables.append(t)
    t = icu_time_report(val)
    t.insert(0, "Split", "Validation")
    t.insert(1, "Grouped by", "Time in ICU")
    error_tables.append(t)

    error_df = pd.concat(error_tables, ignore_index=True)
    error_df.to_csv(result / "v4_error_analysis_groups.csv", index=False)


def historical_icu(val, start_val, result):
    """Choose a historical ICU target using validation notification counts.

    Args:
        val (list[dict]): Validation patients with ICU groups, V4 risks, and labels.
        start_val (dict[str, int]): Counts from the original alarm stream, including
            patients caught.
        result (Path): Directory in which to save validation ICU candidates.

    Returns:
        tuple[int, dict[str, float]]: Tuple of the selected detection target and its
            per-ICU thresholds.

    Raises:
        ValueError: If no candidate retains the original validation detection count.
    """
    apply_silencing(val, T80, silence_hours=3)
    icu_rows = [
        {
            "Method": "One threshold (0.31) + 3h",
            "Target": np.nan,
            **count_summary(val),
            **sanity(val),
        }
    ]
    group_thresholds = {}
    for target_pct in [85, 90, 95]:
        group_thresholds[target_pct] = icu_thresholds_for(val, target_pct)
        apply_group_thresholds(val, group_thresholds[target_pct])
        icu_rows.append(
            {
                "Method": f"ICU thresholds (target {target_pct}%) + 3h",
                "Target": target_pct,
                **count_summary(val),
                **sanity(val),
            }
        )

    icu_df = pd.DataFrame(icu_rows)
    icu_df.to_csv(result / "v4_icu_thresholds.csv", index=False)

    keep = icu_df[icu_df["Target"].notna() & (icu_df["Caught"] >= start_val["Caught"])]
    if keep.empty:
        raise ValueError(
            "No historical ICU candidate preserves validation detection at the fixed 0.31 threshold."
        )
    chosen_target = int(keep.sort_values("False alerts").iloc[0]["Target"])
    best_thr = group_thresholds[chosen_target]
    print("Caught at start:", start_val["Caught"])
    print("Chosen target:", chosen_target, "| thresholds:", best_thr)
    return chosen_target, best_thr


def timing_experiments(val, chosen_target, best_thr, result):
    """Evaluate time-specific and stricter early-stay alarm rules.

    Args:
        val (list[dict]): Validation patients with ICU groups, ICU hours, labels, and V4
            risks.
        chosen_target (int): Target septic patient detection percentage from validation.
        best_thr (dict[str, float]): Selected per-ICU risk thresholds.
        result (Path): Directory for the two time-based policy comparison CSVs.
    """
    def early_map(boost):
        """Build ICU thresholds with an increase in the first time band.

        Args:
            boost (float): Amount to add to the first 12 hours' thresholds.

        Returns:
            dict[tuple[str, int], float]: Mapping from (ICU group, time band) to risk
                threshold.
        """
        return {(g, b): best_thr[g] + (boost if b == 0 else 0) for g in icu_types for b in range(4)}

    time_map = {}
    for g in icu_types:
        for b in range(4):
            group = [p for p in val if p["icu"] == g and p["y"].any() and onset_bin(p) == b]
            ok = [t for t in grid if caught_pct(group, t) >= chosen_target] if group else []
            time_map[(g, b)] = max(ok) if ok else best_thr[g]

    apply_group_thresholds(val, best_thr)
    time_rows = [{"Method": "ICU thresholds + 3h", **count_summary(val), **sanity(val)}]
    apply_time_thresholds(val, time_map)
    time_rows.append({"Method": "ICU + time thresholds + 3h", **count_summary(val), **sanity(val)})

    time_df = pd.DataFrame(time_rows)
    time_df.to_csv(result / "v4_time_thresholds.csv", index=False)

    apply_group_thresholds(val, best_thr)
    best_caught = count_summary(val)["Caught"]
    chosen_boost = 0.0
    for boost in np.round(np.arange(0.0, 0.52, 0.02), 2):
        apply_time_thresholds(val, early_map(boost))
        if count_summary(val)["Caught"] >= best_caught:
            chosen_boost = boost
    print(f"Biggest boost that keeps every caught patient (validation): +{chosen_boost}")

    apply_group_thresholds(val, best_thr)
    early_rows = [{"Method": "ICU thresholds + 3h", **count_summary(val), **sanity(val)}]
    apply_time_thresholds(val, early_map(chosen_boost))
    early_rows.append(
        {"Method": f"+ stricter first 12h (+{chosen_boost})", **count_summary(val), **sanity(val)}
    )

    early_df = pd.DataFrame(early_rows)
    early_df.to_csv(result / "v4_stricter_first12h.csv", index=False)


def composer_experiment(val, model, train_directory, features, preprocessor, best_thr, result):
    """Evaluate embedding-distance filtering for the historical ICU alarm rule.

    Args:
        val (list[dict]): Validation patients with features, ICU groups, labels, and V4
            risks.
        model (VitalGraphModel): Fitted V4 model supplying classifier-input embeddings.
        train_directory (Path): Processed training directory used to sample reference
            embeddings.
        features (list[str]): Ordered V4 input columns.
        preprocessor (Pipeline): Fitted transformer for the graph inputs.
        best_thr (dict[str, float]): Historical per-ICU validation thresholds.
        result (Path): Directory for the COMPOSER-style filter comparison CSV.
    """
    files = processed_files(train_directory)
    indices = np.random.default_rng(SEED).choice(len(files), 3000, replace=False)
    train_sample = read_patients(train_directory, features, [files[i] for i in indices])
    predict_graph(model, train_sample, preprocessor, "emb", embeddings=True)
    predict_graph(model, val, preprocessor, "emb", embeddings=True)
    train_emb = np.concatenate([patient["emb"] for patient in train_sample])
    train_lab = np.concatenate([patient["y"] for patient in train_sample]).astype(int)
    ref_clean = make_reference(train_emb[train_lab == 0])
    ref_septic = make_reference(train_emb[train_lab == 1])
    for patient in val:
        patient["emb_dist"] = np.minimum(
            distance(patient["emb"], ref_clean), distance(patient["emb"], ref_septic)
        )
    val_d = np.concatenate([patient["emb_dist"] for patient in val])

    apply_group_thresholds(val, best_thr)
    composer_rows = [{"Method": "ICU thresholds + 3h (no filter)", **count_summary(val)}]
    for pct in [1, 5, 10]:
        cut = np.percentile(val_d, 100 - pct)
        for p in val:
            p["unknown"] = p["emb_dist"] > cut
            p["risk_filtered"] = np.where(p["unknown"], 0.0, p["risk_v4"])
        apply_group_thresholds(val, best_thr, risk_key="risk_filtered")
        sep = np.mean(np.concatenate([p["unknown"] for p in val if p["y"].any()]))
        cln = np.mean(np.concatenate([p["unknown"] for p in val if not p["y"].any()]))
        composer_rows.append(
            {
                "Method": f"+ unknown filter top {pct}%",
                **count_summary(val),
                "% hours unknown (septic)": round(100 * sep, 1),
                "% hours unknown (non-septic)": round(100 * cln, 1),
            }
        )

    composer_df = pd.DataFrame(composer_rows)
    composer_df.to_csv(result / "v4_composer_style_filter.csv", index=False)


def historical_final(splits, t80_rf, chosen_target, best_thr, hourly_dir, result):
    """Save historical V4 and random forest comparisons across evaluation splits.

    Args:
        splits (dict[str, list[dict]]): Mapping from split names to patients with risks,
            labels, and ICU groups.
        t80_rf (float): Random forest alarm threshold selected on validation.
        chosen_target (int): Historical validation detection target for ICU thresholds.
        best_thr (dict[str, float]): Selected V4 thresholds by ICU group.
        hourly_dir (Path): Directory containing the with- and without-hourly-features
            prediction archive.
        result (Path): Directory for the final counts, threshold curves, and hourly
            feature comparisons.
    """
    val = splits["Validation"]

    rf_best_thr = icu_thresholds_for(val, chosen_target, risk_key="risk_rf")
    print("RF thresholds per ICU type:", rf_best_thr)

    apply_threshold(val, t80_rf, risk_key="risk_rf")
    rf_icu_rows = [{"Method": "RF start (no silence)", **count_summary(val), **sanity(val)}]
    apply_silencing(val, t80_rf, silence_hours=3, risk_key="risk_rf")
    rf_icu_rows.append({"Method": "RF + 3h silence", **count_summary(val), **sanity(val)})
    apply_group_thresholds(val, rf_best_thr, risk_key="risk_rf")
    rf_icu_rows.append(
        {
            "Method": f"RF + ICU thresholds ({chosen_target}%) + 3h",
            **count_summary(val),
            **sanity(val),
        }
    )

    rf_icu_df = pd.DataFrame(rf_icu_rows)
    rf_icu_df.to_csv(result / "rf_icu_thresholds.csv", index=False)

    final_rows = []
    setups = [
        ("V4 (graph)", "risk_v4", T80, best_thr),
        ("RF (baseline)", "risk_rf", t80_rf, rf_best_thr),
    ]
    for model, key, t, thr in setups:
        for name, patients in splits.items():
            stages = [
                ("Start (alarm every hour)", lambda: apply_threshold(patients, t, risk_key=key)),
                (
                    "+ 3h silencing",
                    lambda: apply_silencing(patients, t, silence_hours=3, risk_key=key),
                ),
                (
                    f"+ ICU thresholds ({chosen_target}%) + 3h",
                    lambda: apply_group_thresholds(patients, thr, risk_key=key),
                ),
            ]
            for stage, run in stages:
                run()
                final_rows.append(
                    {
                        "Model": model,
                        "Split": name,
                        "Stage": stage,
                        **count_summary(patients),
                        **alert_summary(patients),
                        **sanity(patients),
                    }
                )

    final_df = pd.DataFrame(final_rows)
    final_df.to_csv(result / "final_fp_results.csv", index=False)

    curve_rows = []
    for model, key in [("V4 (graph)", "risk_v4"), ("RF (baseline)", "risk_rf")]:
        ref = np.concatenate([p[key] for p in val])
        for t in np.quantile(ref, np.linspace(0.30, 0.995, 40)):
            for name, patients in splits.items():
                apply_silencing(patients, t, silence_hours=3, risk_key=key)
                curve_rows.append(
                    {"Model": model, "Threshold": t, "Split": name, **alert_summary(patients)}
                )

    curves_df = pd.DataFrame(curve_rows)
    curves_df.to_csv(result / "v4_vs_rf_curves.csv", index=False)
    print("Saved", len(curves_df), "rows")

    hourly = pd.read_csv(require(hourly_dir / "hourly_predictions.csv.gz")).sort_values(
        ["Split", "Patient_ID", "ICULOS"]
    )
    model_cols = [c for c in hourly.columns if c.startswith("Risk_")]

    hourly_data = {
        split: [
            {
                "y": g["SepsisLabel"].to_numpy(),
                "icu": icu_from_units(g.iloc[0]),
                **{c: g[c].to_numpy() for c in model_cols},
            }
            for _, g in d.groupby("Patient_ID", sort=False)
        ]
        for split, d in hourly.groupby("Split")
    }
    h_val = hourly_data["Validation"]

    rows = []
    for col in model_cols:
        _, model, variant = col.split("_")
        t = threshold_for_sensitivity(h_val, 0.80, risk_key=col)
        thr = icu_thresholds_for(h_val, chosen_target, risk_key=col)
        print(col, "| start threshold:", round(float(t), 3), "| ICU thresholds:", thr)
        for split in ["Validation", "Internal", "External"]:
            pts = hourly_data[split]
            stages = [
                ("Start (alarm every hour)", lambda p: (p[col] >= t).astype(int)),
                ("+ 3h silencing", lambda p: silence_one(p[col], t)),
                (
                    f"+ ICU thresholds ({chosen_target}%) + 3h",
                    lambda p: silence_one(p[col], thr[p["icu"]]),
                ),
            ]
            for stage, make in stages:
                for p in pts:
                    p["alarm"] = make(p)
                rows.append(
                    {
                        "Model": model,
                        "Hourly features": variant,
                        "Split": split,
                        "Stage": stage,
                        **count_summary(pts),
                        **sanity(pts),
                    }
                )

    hourly_fp = pd.DataFrame(rows)
    hourly_fp.to_csv(result / "hourly_models_fp.csv", index=False)


def historical_runs(graph_results, name, hourly_dir, result, *, archived):
    """Reproduce the exploratory notebook 07 graph and random forest alarm analysis.

    Args:
        graph_results (Path): Directory with historical graph selection results and
            adjacency.
        name (str): Run ID used to locate or save the fitted models.
        hourly_dir (Path): Directory containing the hourly risk predictions used in the
            comparisons.
        result (Path): Directory for exported risk series and exploratory alarm tables.
        archived (bool): Whether to load graph weights from the notebook archive.
    """
    print("Running the historical V4/RF alarm comparisons.", flush=True)
    directories = split_directories()
    first = processed_files(directories["Train"])[0]
    schema = graph_schema(pd.read_csv(first, nrows=0).columns)
    features = schema[0]
    feature_indices = {name: i for i, name in enumerate(features)}
    model_dir = graph_results if archived else MODELS_DIR / "python_runs" / name / "vital_graphs"
    preprocessor = joblib.load(require(model_dir / "preprocessor.joblib"))
    v4 = load_graph(graph_results, model_dir, schema, "Weighted Loss", archived)
    v4_unweighted = load_graph(graph_results, model_dir, schema, "No Balancing", archived)
    splits = {
        split: read_patients(directories[split], features)
        for split in ("Validation", "Internal", "External")
    }
    val = splits["Validation"]

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    for patients in splits.values():
        predict_graph(v4, patients, preprocessor, "risk_v4")
    predict_graph(v4_unweighted, val, preprocessor, "risk_v4_nb")

    train = load_table(directories["Train"])
    columns = feature_sets(train)
    train = pd.concat([train, history_features_fast(train, columns["A1"][:-6])], axis=1)
    rf = fit_tabular(train, columns["B2"], "Random Forest", "Random Oversampling", SEED)
    del train
    model_output = MODELS_DIR / "python_runs" / name / "false_alarm_reduction"
    model_output.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf, model_output / "rf_b2_oversampling.joblib")
    for split, patients in splits.items():
        frame = load_table(directories[split])
        frame = pd.concat([frame, history_features_fast(frame, columns["A1"][:-6])], axis=1)
        probabilities = rf.predict_proba(frame[columns["B2"]])[:, 1]
        offsets = np.cumsum([len(patient["y"]) for patient in patients])[:-1]
        for patient, risk in zip(patients, np.split(probabilities, offsets)):
            patient["risk_rf"] = risk

    for risk_key, label in (("risk_v4", "V4"), ("risk_rf", "RF")):
        frames = [
            pd.DataFrame(
                {
                    "Split": split,
                    "Patient_ID": patient["id"],
                    "ICULOS": patient["hours"],
                    TARGET: patient["y"],
                    f"Risk_{label}": patient[risk_key],
                }
            )
            for split, patients in splits.items()
            for patient in patients
        ]
        pd.concat(frames, ignore_index=True).to_csv(
            result / f"{label.lower()}_predictions.csv.gz", index=False
        )

    start_val = threshold_experiments(val, result)
    raw_filter(val, directories["Train"], features, preprocessor, result)
    t80_rf = rf_experiments(val, result)
    weight_and_errors(val, feature_indices, result)
    chosen_target, best_thr = historical_icu(val, start_val, result)
    timing_experiments(val, chosen_target, best_thr, result)
    composer_experiment(val, v4, directories["Train"], features, preprocessor, best_thr, result)
    historical_final(splits, t80_rf, chosen_target, best_thr, hourly_dir, result)
