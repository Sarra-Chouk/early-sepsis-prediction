"""Explain the random forest and V4 sepsis risk scores on Hospital A validation."""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn.utils.rnn import pad_sequence

from src.data.load_data import processed_files
from src.evaluation.false_positive_optimization import silence_one, threshold_for_sensitivity
from src.experiments import output_dirs, parser, require, run_id, split_directories, write_json
from src.experiments.historical_alarms import load_graph
from src.features.model_inputs import TARGET, VITAL_SIGNS, add_history, feature_sets, graph_schema
from src.utils.config import MODELS_DIR, RESULTS_DIR, SEED
from src.utils.plotting import BLUE_PALETTE, CATEGORICAL_PALETTE, format_plot, set_plot_style

SHAP_SAMPLE = 2000
FALSE_ALARM_SAMPLE = 1000
CHECK_SEED = 7
PERMUTATION_REPEATS = 5
BATCH_SIZE = 64


def validation_table(files):
    """Build the hourly validation table with the B2 history features.

    Args:
        files (list[Path]): Processed validation patient files in modelling order.

    Returns:
        pd.DataFrame: DataFrame with the A2 inputs, history features, labels and a
            patient index, in patient file and ICU-hour order.
    """
    features = feature_sets(pd.read_csv(files[0], nrows=1).columns)["A2"]
    frames = []
    for patient_id, path in enumerate(files):
        df = pd.read_csv(path, dtype="float32").sort_values("ICULOS").reset_index(drop=True)
        table = add_history(df[features])
        table["PatientID"] = patient_id
        table[TARGET] = df[TARGET].to_numpy()
        frames.append(table)
    return pd.concat(frames, ignore_index=True)


def label_alarms(val, threshold):
    """Label each validation hour by its alarm outcome under 3h silencing.

    Args:
        val (pd.DataFrame): Validation table with "risk", labels and "PatientID".
        threshold (float): Alarm threshold on the risk score.

    Returns:
        np.ndarray: Array with "No alarm", "True alarm", "False alarm" or "After onset"
            for every hour, using the 12h early-warning window.
    """
    kinds = []
    for _, group in val.groupby("PatientID", sort=False):
        labels = group[TARGET].to_numpy()
        alarms = silence_one(group["risk"].to_numpy(), threshold)
        kind = np.full(len(alarms), "No alarm", dtype=object)
        hours = np.arange(len(alarms))
        if labels.any():
            first = np.argmax(labels)
            start = max(0, first - 6)
            kind[(alarms == 1) & (hours >= start) & (hours <= first + 6)] = "True alarm"
            kind[(alarms == 1) & (hours < start)] = "False alarm"
            kind[(alarms == 1) & (hours > first + 6)] = "After onset"
        else:
            kind[alarms == 1] = "False alarm"
        kinds.append(kind)
    return np.concatenate(kinds)


def feature_group(column):
    """Map a feature to its vital sign, or keep context features as they are.

    Args:
        column (str): Model feature name.

    Returns:
        str: Vital-sign name for vital features, otherwise the feature name.
    """
    base = column.split("_")[0]
    return base if base in VITAL_SIGNS else column


def sample_rows(val, seed):
    """Draw the random hours and false alarms explained with SHAP.

    Args:
        val (pd.DataFrame): Validation table with the "Alarm" column.
        seed (int): Seed for the random sample.

    Returns:
        tuple[np.ndarray, np.ndarray]: Row indices of random hours and of false alarms.
    """
    rng = np.random.default_rng(seed)
    random_hours = rng.choice(len(val), SHAP_SAMPLE, replace=False)
    false_alarms = rng.choice(
        np.flatnonzero(val["Alarm"] == "False alarm"), FALSE_ALARM_SAMPLE, replace=False
    )
    return random_hours, false_alarms


def tree_shap(explainer, imputer, columns, frame):
    """Compute SHAP values for the positive class of the random forest.

    Args:
        explainer (shap.TreeExplainer): Explainer built on the fitted forest.
        imputer (SimpleImputer): Fitted imputer from the random forest pipeline.
        columns (list[str]): Ordered model input columns.
        frame (pd.DataFrame): Hours to explain.

    Returns:
        tuple[pd.DataFrame, np.ndarray]: Imputed inputs and their SHAP values.
    """
    inputs = pd.DataFrame(imputer.transform(frame[columns]), columns=columns)
    values = explainer.shap_values(inputs, check_additivity=False)
    return inputs, values[1] if isinstance(values, list) else values[..., 1]


def rf_explanations(val, rf, result, figure):
    """Explain the random forest overall, for alarms, and for two typical alarms.

    Args:
        val (pd.DataFrame): Validation table with "risk" and "Alarm" columns.
        rf (Pipeline): Fitted B2 random forest pipeline.
        result (Path): Directory for the SHAP tables.
        figure (Path): Directory for the SHAP figures.
    """
    columns = list(rf.named_steps["simpleimputer"].feature_names_in_)
    imputer = rf.named_steps["simpleimputer"]
    explainer = shap.TreeExplainer(rf.named_steps["randomforestclassifier"])
    groups_of = [feature_group(column) for column in columns]

    random_hours, false_alarms = sample_rows(val, SEED)
    true_alarms = np.flatnonzero(val["Alarm"] == "True alarm")
    rows = np.concatenate([random_hours, false_alarms, true_alarms])
    groups = np.array(
        ["Random hours"] * len(random_hours)
        + ["False alarm"] * len(false_alarms)
        + ["True alarm"] * len(true_alarms)
    )
    inputs, values = tree_shap(explainer, imputer, columns, val.iloc[rows])
    np.save(result / "rf_shap_values.npy", values)
    pd.DataFrame({"Row": rows, "Group": groups}).to_csv(result / "rf_shap_rows.csv", index=False)
    write_json(
        result / "rf_shap_base.json",
        {"base_value": float(explainer.expected_value[1]), "rows": int(len(rows))},
    )
    print(f"SHAP values: {values.shape}", flush=True)

    n_random = len(random_hours)
    shap.summary_plot(
        values[:n_random], inputs.iloc[:n_random], max_display=15, show=False, plot_size=(9, 7)
    )
    plt.title(
        f"What drives the RF sepsis risk (validation, {n_random:,} random hours)",
        fontsize=12,
        loc="left",
    )
    plt.tight_layout()
    plt.savefig(figure / "shap_rf_summary.png", dpi=200, bbox_inches="tight")
    plt.close("all")

    grouped = pd.DataFrame(values, columns=columns).T.groupby(groups_of).sum().T
    grouped["Group"] = groups
    mean_shap = grouped[grouped["Group"] != "Random hours"].groupby("Group").mean().T
    order = mean_shap.abs().max(axis=1).sort_values().index[-12:]
    mean_shap = mean_shap.loc[order]
    mean_shap.to_csv(result / "rf_shap_false_vs_true_alarms.csv")

    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(order))
    ax.barh(y + 0.2, mean_shap["True alarm"], 0.4, color=BLUE_PALETTE[0],
            label=f"True alarms ({len(true_alarms)})")
    ax.barh(y - 0.2, mean_shap["False alarm"], 0.4, color=CATEGORICAL_PALETTE[1],
            label=f"False alarms ({len(false_alarms)})")
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    format_plot(ax, title="What pushes the risk up in true vs false alarms (validation)",
                xlabel="Mean SHAP value (push towards an alarm)", ylabel="", legend=False)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(figure / "shap_rf_false_vs_true_alarms.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    check_random, check_false = sample_rows(val, CHECK_SEED)
    _, check_values = tree_shap(
        explainer, imputer, columns, val.iloc[np.concatenate([check_random, check_false])]
    )
    top_main = pd.Series(np.abs(values[:n_random]).mean(axis=0), index=columns)
    top_check = pd.Series(np.abs(check_values[: len(check_random)]).mean(axis=0), index=columns)
    top_main = top_main.sort_values(ascending=False).index[:10]
    top_check = top_check.sort_values(ascending=False).index[:10]
    false_main = grouped.loc[grouped["Group"] == "False alarm", order].mean()
    false_check = (
        pd.DataFrame(check_values[len(check_random):], columns=columns)
        .T.groupby(groups_of).sum().T[order].mean()
    )
    pd.DataFrame({f"Seed {SEED}": top_main, f"Seed {CHECK_SEED}": top_check}).to_csv(
        result / "rf_shap_seed_check_top10.csv", index=False
    )
    pd.DataFrame({f"False alarms, seed {SEED}": false_main,
                  f"False alarms, seed {CHECK_SEED}": false_check}).to_csv(
        result / "rf_shap_seed_check_false_alarms.csv"
    )
    print(f"Seed check: {len(set(top_main) & set(top_check))} of 10 top features shared", flush=True)

    risk = val["risk"].to_numpy()
    for group_name, file_name in [("False alarm", "shap_waterfall_false_alarm.png"),
                                  ("True alarm", "shap_waterfall_true_alarm.png")]:
        positions = np.flatnonzero(groups == group_name)
        typical = positions[np.argsort(risk[rows[positions]])[len(positions) // 2]]
        explanation = shap.Explanation(
            values=values[typical], base_values=explainer.expected_value[1],
            data=inputs.iloc[typical].to_numpy(), feature_names=columns,
        )
        shap.plots.waterfall(explanation, max_display=10, show=False)
        hour = val.iloc[rows[typical]]
        plt.title(
            f"Typical {group_name.lower()} (risk {hour['risk']:.3f}, ICU hour {hour['ICULOS']:.0f})",
            fontsize=12, loc="left",
        )
        plt.savefig(figure / file_name, dpi=200, bbox_inches="tight")
        plt.close("all")


def v4_permutation(val, files, graph_results, model_dir, archived, result, figure):
    """Measure the drop in V4 validation AUPRC when each input group is shuffled.

    Args:
        val (pd.DataFrame): Validation table with the A2 inputs, labels and patient index.
        files (list[Path]): Processed validation patient files.
        graph_results (Path): Directory with the selected graph and adjacency tables.
        model_dir (Path): Directory with the V4 checkpoint and preprocessor.
        archived (bool): Whether the checkpoint comes from the notebook archive.
        result (Path): Directory for the permutation table.
        figure (Path): Directory for the permutation figure.
    """
    schema = graph_schema(pd.read_csv(files[0], nrows=1).columns)
    features = schema[0]
    model = load_graph(graph_results, model_dir, schema, "Weighted Loss", archived)
    preprocessor = joblib.load(require(model_dir / "preprocessor.joblib"))
    lengths = val.groupby("PatientID", sort=False).size().tolist()
    labels = val[TARGET].to_numpy()

    @torch.no_grad()
    def risk(table):
        inputs = torch.tensor(preprocessor.transform(table[features].to_numpy()), dtype=torch.float32)
        sequences = torch.split(inputs, lengths)
        out = []
        for start in range(0, len(sequences), BATCH_SIZE):
            batch = sequences[start:start + BATCH_SIZE]
            probabilities = torch.sigmoid(model(pad_sequence(batch, batch_first=True))).numpy()
            out += [row[:len(seq)] for row, seq in zip(probabilities, batch)]
        return np.concatenate(out)

    base_risk = risk(val)
    base_auprc = average_precision_score(labels, base_risk)
    print(f"V4 validation AUROC {roc_auc_score(labels, base_risk):.3f} | AUPRC {base_auprc:.3f}",
          flush=True)

    groups = {v: [v, f"{v}_ffill", f"{v}_observed", f"{v}_age_h"] for v in VITAL_SIGNS}
    groups.update({"ICU type": ["Unit1", "Unit2"], "ICULOS": ["ICULOS"],
                   "Age, sex, admission time": ["Age", "Gender", "HospAdmTime"]})
    rng = np.random.default_rng(SEED)
    rows = []
    for name, columns in groups.items():
        for repeat in range(PERMUTATION_REPEATS):
            shuffled = val[features].copy()
            shuffled[columns] = shuffled[columns].to_numpy()[rng.permutation(len(shuffled))]
            auprc = average_precision_score(labels, risk(shuffled))
            rows.append({"Feature group": name, "Repeat": repeat, "AUPRC": auprc,
                         "Drop": base_auprc - auprc})
    table = pd.DataFrame(rows)
    table.to_csv(result / "v4_permutation_importance.csv", index=False)
    summary = table.groupby("Feature group")["Drop"].agg(["mean", "std"]).sort_values("mean")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(summary.index, summary["mean"], xerr=summary["std"], color=BLUE_PALETTE[0], capsize=3)
    for i, (mean, std) in enumerate(zip(summary["mean"], summary["std"])):
        ax.text(max(mean, 0) + std + 0.0015, i, f"{mean:.3f}", va="center", fontsize=9)
    ax.axvline(0, color="black", lw=1)
    ax.set_xlim(right=(summary["mean"] + summary["std"]).max() * 1.15)
    format_plot(ax, title=f"V4: AUPRC drop when each input is shuffled (validation, base {base_auprc:.3f})",
                xlabel="Drop in AUPRC (bigger = model relies on it more)", ylabel="", legend=False)
    fig.tight_layout()
    fig.savefig(figure / "v4_permutation_importance.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    """Run the random forest SHAP analysis and the V4 permutation importance."""
    p = parser(__doc__)
    args = p.parse_args()
    name = run_id(args)
    if args.replay:
        rf_path = RESULTS_DIR / "fp_reduction" / "rf_b2_oversampling.joblib"
        graph_results = RESULTS_DIR / "vital_sign_graphs"
        model_dir = graph_results
    else:
        rf_path = MODELS_DIR / "python_runs" / name / "false_alarm_reduction" / "rf_b2_oversampling.joblib"
        graph_results = RESULTS_DIR / "python_runs" / name / "vital_graphs"
        model_dir = MODELS_DIR / "python_runs" / name / "vital_graphs"
    rf = joblib.load(require(rf_path))
    result, figure, _ = output_dirs(name, "explainability")
    set_plot_style()

    files = processed_files(split_directories()["Validation"])
    val = validation_table(files)
    rf_columns = list(rf.named_steps["simpleimputer"].feature_names_in_)
    val["risk"] = rf.predict_proba(val[rf_columns])[:, 1]
    print(f"RF validation AUROC {roc_auc_score(val[TARGET], val['risk']):.3f} | "
          f"AUPRC {average_precision_score(val[TARGET], val['risk']):.3f}", flush=True)

    patients = [{"y": g[TARGET].to_numpy(), "risk_rf": g["risk"].to_numpy()}
                for _, g in val.groupby("PatientID", sort=False)]
    threshold = float(threshold_for_sensitivity(patients, 0.80, risk_key="risk_rf"))
    val["Alarm"] = label_alarms(val, threshold)
    print(f"RF threshold {threshold:.4f} | " + ", ".join(
        f"{k}: {v}" for k, v in val["Alarm"].value_counts().items()), flush=True)

    rf_explanations(val, rf, result, figure)
    v4_permutation(val, files, graph_results, model_dir, args.replay, result, figure)


if __name__ == "__main__":
    main()