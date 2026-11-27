"""Rebuild notebook 08 validation-selected tables and integrated figures."""

import hashlib
import json
from shutil import copy2

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.evaluation.metrics import validation_selected_results
from src.experiments import output_dirs, parser, read_table, require, run_id
from src.utils.config import FIGURES_DIR, RESULTS_DIR, SEED
from src.utils.plotting import (
    BLUE_PALETTE,
    CATEGORICAL_PALETTE,
    format_plot,
    save_plot,
    set_plot_style,
)


def plot_vitals(corr, adj, directory):
    """Plot training correlations alongside the historical vital-sign graph.

    Args:
        corr (pd.DataFrame): Labelled Pearson correlation matrix for the seven vital
            signs.
        adj (pd.DataFrame): Labelled adjacency matrix for the k=2 graph.
        directory (Path): Directory for the vital-sign graph figure.
    """
    vitals = list(corr.index)
    bp = ["SBP", "MAP", "DBP"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    ax = axes[0]
    ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(vitals)):
        for j in range(len(vitals)):
            ax.text(
                j,
                i,
                f"{corr.values[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(corr.values[i, j]) > 0.6 else "black",
            )
    ax.set_xticks(range(len(vitals)))
    ax.set_xticklabels(vitals)
    ax.set_yticks(range(len(vitals)))
    ax.set_yticklabels(vitals)
    ax.grid(False)
    ax.set_title("Correlation between vital signs (training data)", fontsize=12, fontweight="bold")

    ax = axes[1]
    angles = np.linspace(0, 2 * np.pi, len(vitals), endpoint=False) + np.pi / 2
    pos = {v: (np.cos(a), np.sin(a)) for v, a in zip(vitals, angles)}
    for i, a in enumerate(vitals):
        for b in vitals[i + 1 :]:
            if adj.loc[a, b] == 1:
                color = CATEGORICAL_PALETTE[1] if a in bp else CATEGORICAL_PALETTE[0]
                ax.plot(
                    [pos[a][0], pos[b][0]],
                    [pos[a][1], pos[b][1]],
                    color=color,
                    lw=1 + 8 * abs(corr.loc[a, b]),
                    alpha=0.7,
                    zorder=1,
                )
    for v, (px, py) in pos.items():
        color = CATEGORICAL_PALETTE[1] if v in bp else CATEGORICAL_PALETTE[0]
        ax.scatter(px, py, s=1600, color="white", edgecolor=color, linewidth=2.5, zorder=2)
        ax.text(px, py, v, ha="center", va="center", fontsize=10, fontweight="bold", zorder=3)
    ax.plot([], [], color=CATEGORICAL_PALETTE[1], lw=4, label="Blood pressure group")
    ax.plot([], [], color=CATEGORICAL_PALETTE[0], lw=4, label="Other vitals group")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=9)
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.4, 1.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        "Graph used by V3/V4: each vital linked to its 2 most correlated vitals",
        fontsize=12,
        fontweight="bold",
    )

    plt.tight_layout()
    plt.savefig(directory / "fig_vital_sign_graph.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def historical_comparison(baseline_results, graph_results, result, figures, archived, seed):
    """Compare validation-selected historical models across hospitals.

    Args:
        baseline_results (pd.DataFrame): Baseline scores on validation and both test
            splits.
        graph_results (pd.DataFrame): Historical V1–V5 scores on the same splits.
        result (Path): Directory for the validation-selected comparison table.
        figures (Path): Directory for the internal-versus-external figure.
        archived (bool): Whether to use the title describing the archived notebook
            findings.
        seed (int): Seed used for the baseline fits.

    Returns:
        pd.DataFrame: DataFrame of selected configurations and their split-specific
            results.
    """
    all_res = pd.concat([baseline_results, graph_results], ignore_index=True)
    all_res = all_res[all_res["Model"] != "Always Negative"]

    historical_selected = validation_selected_results(all_res, ["Model"], ["Approach", "Balancing"])
    historical_selected["Source"] = "Historical 04/05"
    historical_selected["Features"] = historical_selected["Approach"].map(
        {
            "A1": "Current hour (13)",
            "A2": "Current hour and availability (34)",
            "B1": "History and current hour (76)",
            "B2": "History and availability (97)",
            "C1": "Sequential A2 (34)",
            "C2": "Sequential A2 (34)",
            "V1": "Vital channels (28)",
            "V2": "Vital channels (28)",
            "V3": "Vital channels (28)",
            "V4": "Vital channels + context (34)",
            "V5": "Current-hour vital channels (28)",
        }
    )
    historical_selected["Run"] = (
        "Single run (seed 42)"
        if seed == 42
        else np.where(
            historical_selected["Approach"].str.startswith("V"),
            "Single run (seed 42)",
            f"Single run (seed {seed})",
        )
    )
    historical_selected["Selection Metric"] = "Hospital A validation AUPRC per model family"
    historical_selected.to_csv(result / "validation_selected_historical.csv", index=False)
    summary = historical_selected[historical_selected["Dataset"].isin(["Internal", "External"])]

    table = summary.pivot_table(
        index="Model", columns="Dataset", values=["AUROC", "AUPRC", "PhysioNet Utility"]
    ).round(3)

    names = {
        "V1": "V1: LSTM (no graph)",
        "V2": "V2: LSTM-GAT (full graph)",
        "V3": "V3: LSTM-GAT (corr. graph)",
        "V4": "V4: LSTM-GAT + context",
        "V5": "V5: GAT (no time)",
    }
    table = table.rename(index=names)

    # Plot: Internal vs External for AUROC and AUPRC
    models_order = table.sort_values(("AUPRC", "Internal"), ascending=False).index
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.25))
    for ax, metric in zip(axes, ["AUROC", "AUPRC"]):
        x = np.arange(len(models_order))
        internal_bars = ax.bar(
            x - 0.24,
            table.loc[models_order, (metric, "Internal")],
            0.4,
            label="Hospital A (internal)",
            color=BLUE_PALETTE[0],
        )
        external_bars = ax.bar(
            x + 0.24,
            table.loc[models_order, (metric, "External")],
            0.4,
            label="Hospital B (external)",
            color=BLUE_PALETTE[2],
        )
        for bars in (internal_bars, external_bars):
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=7)
        ax.margins(y=0.12)
        ax.set_xticks(x)
        ax.set_xticklabels(models_order, rotation=30, ha="right")
        format_plot(ax, title=metric, xlabel="", ylabel=metric, legend=False)

    if archived:
        title = "Hospital B Scores Are Typically 8% Lower for AUROC and 40% Lower for AUPRC"
    else:
        title = "Validation-Selected Models Across Hospital A and Hospital B"
    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.98)

    # One shared legend above both charts
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.92), frameon=False
    )

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    plt.savefig(figures / "fig_internal_vs_external.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return historical_selected


def plot_historical_graph(graph_df, figures):
    """Plot each historical graph configuration's AUPRC change relative to V1.

    Args:
        graph_df (pd.DataFrame): Historical graph scores across validation and both test
            splits.
        figures (Path): Directory for the historical graph comparison figure.
    """
    best_df = validation_selected_results(graph_df, ["Model"], ["Balancing"])
    auprc = best_df.pivot(index="Model", columns="Dataset", values="AUPRC")

    change = (auprc.drop("V1") / auprc.loc["V1"] - 1) * 100
    labels = {
        "V2": "+ full graph (all vitals linked)",
        "V3": "+ correlation graph",
        "V4": "+ correlation graph + patient context",
        "V5": "graph only, no time (no LSTM)",
    }
    change = change.loc[["V5", "V2", "V3", "V4"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(change))
    h = 0.38
    for offset, split, name, color in [
        (h / 2, "Internal", "Hospital A (internal test)", CATEGORICAL_PALETTE[0]),
        (-h / 2, "External", "Hospital B (external test)", CATEGORICAL_PALETTE[1]),
    ]:
        bars = ax.barh(y + offset, change[split], height=h, color=color, label=name)
        for bar, value in zip(bars, change[split]):
            ax.text(
                value + (1 if value >= 0 else -1),
                bar.get_y() + bar.get_height() / 2,
                f"{value:+.0f}%",
                va="center",
                ha="left" if value >= 0 else "right",
                fontsize=9,
            )

    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[m] for m in change.index])
    ax.set_xlim(-60, 35)
    format_plot(
        ax,
        title="Historical Graph Configurations Relative to V1",
        xlabel="Change in AUPRC vs V1 (%)",
        ylabel="",
        legend=False,
    )
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(figures / "historical_graph_configurations.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_curves(archive, figures):
    """Plot ROC and precision-recall curves for two prespecified models.

    Args:
        archive (pd.DataFrame): Aligned hourly risk and label table for the oversampled
            B2 random forest and seed-42 V4 without hourly features.
        figures (Path): Directory for the cross-hospital ROC and precision-recall
            figure.
    """
    keys = ["Split", "Patient_ID", "ICULOS", "SepsisLabel"]
    v4_pred = archive[keys + ["Risk_V4_Without"]].rename(columns={"Risk_V4_Without": "Risk_V4"})
    rf_pred = archive[keys + ["Risk_RF_Without"]].rename(columns={"Risk_RF_Without": "Risk_RF"})

    curves = {
        "V4 weighted (seed 42)": (v4_pred, "Risk_V4", CATEGORICAL_PALETTE[0]),
        "RF B2 oversampled": (rf_pred, "Risk_RF", CATEGORICAL_PALETTE[1]),
    }
    splits_to_plot = {
        "Internal": "Hospital A (internal test)",
        "External": "Hospital B (external test)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))

    for col, (split, title) in enumerate(splits_to_plot.items()):
        ax_roc, ax_pr = axes[0, col], axes[1, col]
        for model_name, (df, risk_col, color) in curves.items():
            d = df[df["Split"] == split]
            y, r = d["SepsisLabel"].to_numpy(), d[risk_col].to_numpy()

            fpr, tpr, _ = roc_curve(y, r)
            ax_roc.plot(
                fpr, tpr, color=color, lw=2, label=f"{model_name} (AUROC {roc_auc_score(y, r):.3f})"
            )

            prec, rec, _ = precision_recall_curve(y, r)
            ax_pr.plot(
                rec,
                prec,
                color=color,
                lw=2,
                label=f"{model_name} (AUPRC {average_precision_score(y, r):.3f})",
            )

        prevalence = d["SepsisLabel"].mean()
        ax_roc.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="Random guess")
        ax_pr.axhline(
            prevalence, ls="--", color="grey", lw=1, label=f"Random guess ({prevalence:.3f})"
        )

        format_plot(
            ax_roc,
            title=f"ROC curve: {title}",
            xlabel="False positive rate",
            ylabel="True positive rate (sensitivity)",
        )
        format_plot(
            ax_pr,
            title=f"Precision-recall curve: {title}",
            xlabel="Recall (sensitivity)",
            ylabel="Precision",
        )
        ax_pr.set_ylim(0, 0.4)

    plt.tight_layout()
    plt.savefig(figures / "hourly_archive_roc_pr.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_balancing(graph_results, baseline_results, result, figures):
    """Plot validation AUPRC by model and balancing method.

    Args:
        graph_results (pd.DataFrame): Historical V1–V5 score table with balancing
            labels.
        baseline_results (pd.DataFrame): Baseline score table containing B2 variants.
        result (Path): Directory for the heatmap source table.
        figures (Path): Directory for the heatmap figure.
    """
    import seaborn as sns

    graph_balancing = graph_results[graph_results["Dataset"].eq("Validation")]
    tree_balancing = baseline_results[
        baseline_results["Dataset"].eq("Validation") & baseline_results["Approach"].eq("B2")
    ]
    balancing_rows = pd.concat([tree_balancing, graph_balancing], ignore_index=True)
    mask = balancing_rows["Balancing"].replace(
        {
            "No Balancing": "None",
            "Class Weight": "Weighting",
            "Weighted Loss": "Weighting",
            "Random Oversampling": "Oversampling",
            "Patient Oversampling": "Oversampling",
            "SMOTENC": "SMOTE",
        }
    )
    validation_balancing = (
        balancing_rows.assign(Balance=mask)
        .pivot(index="Model", columns="Balance", values="AUPRC")
        .reindex(columns=["None", "Weighting", "Oversampling", "SMOTE"])
    )
    validation_balancing.to_csv(result / "balancing_validation_auprc.csv")

    fig, ax = plt.subplots(figsize=(11, 7.5), layout="constrained")
    sns.heatmap(
        validation_balancing,
        annot=True,
        fmt=".3f",
        cmap=sns.blend_palette(BLUE_PALETTE[::-1], as_cmap=True),
        linewidths=0.75,
        linecolor="white",
        annot_kws={"fontsize": 12},
        cbar_kws={"format": "%.3f", "shrink": 0.85, "pad": 0.03},
        ax=ax,
    )
    mesh = ax.collections[0]
    cell_colors = mesh.cmap(mesh.norm(validation_balancing.to_numpy().ravel()))
    for annotation, luminance in zip(ax.texts, sns.utils.relative_luminance(cell_colors)):
        annotation.set_color("black" if luminance > 0.18 else "white")
    mesh.colorbar.set_label("AUPRC", labelpad=12)
    ax.tick_params(axis="both", labelsize=11)
    ax.tick_params(axis="y", labelrotation=0)
    format_plot(
        ax,
        "The Best Balancing Method Varies by Model on Validation",
        "",
        "",
        legend=False,
        grid=False,
    )
    save_plot(fig, figures / "balancing_validation_auprc.png")
    plt.close(fig)


def plot_selected_topology(graph_results_table, winner, destination, archived=False):
    """Compare the validation-selected V4 topology with its controls on test sets.

    Args:
        graph_results_table (pd.DataFrame): Per-topology means and seed standard
            deviations by dataset.
        winner (str): Topology name selected on Hospital A validation.
        destination (Path): Path for the saved comparison figure.
        archived (bool): Whether the table is from the archive described by the notebook
            title.
    """
    graph_test = graph_results_table[graph_results_table["Dataset"].isin(["Internal", "External"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True, layout="constrained")
    fig.get_layout_engine().set(h_pad=0.12)
    names = graph_test["Topology"].drop_duplicates().tolist()
    colors = [CATEGORICAL_PALETTE[1] if name == winner else BLUE_PALETTE[0] for name in names]
    for ax, split, title in zip(
        axes, ["Internal", "External"], ["Hospital A Test", "Hospital B Test"]
    ):
        rows = graph_test[graph_test["Dataset"].eq(split)].set_index("Topology").loc[names]
        bars = ax.bar(
            rows["Graph"],
            rows["AUPRC mean"],
            yerr=rows["AUPRC std"].fillna(0),
            capsize=4,
            color=colors,
        )
        ax.bar_label(bars, fmt="%.3f", padding=5, fontsize=11)
        format_plot(ax, title, "", "", legend=False)
    upper = (graph_test["AUPRC mean"] + graph_test["AUPRC std"].fillna(0)).max()
    axes[0].set_ylim(0, upper * 1.17)
    fig.supylabel("AUPRC (mean ± seed SD)")
    title = (
        "The AUPRC Lead Shifts from k=2 to the Random Graph on Hospital B"
        if archived
        else "Validation-Selected V4 Topology and Controls Across Both Hospitals"
    )
    fig.suptitle(title, fontsize=16, fontweight="bold")
    save_plot(fig, destination)
    plt.close(fig)


def plot_alarms(alarm_comp, result, figures):
    """Plot the outcomes of three locked alarm policies on both hospitals.

    Args:
        alarm_comp (pd.DataFrame): Alarm scores for validation-selected hourly feature
            variants.
        result (Path): Directory for the plotted test data table.
        figures (Path): Directory for the alarm trade-off figure.
    """
    alarm_metrics = [
        ("False Notifications per Patient-Day", "False notifications / patient-day"),
        ("Detected Patients (%)", "Septic patients detected (%)"),
        ("Median Warning (h)", "Median qualifying warning (h)"),
        ("Non-Septic Patients Alerted (%)", "Non-septic patients alerted (%)"),
        ("PhysioNet Utility", "PhysioNet utility"),
        ("Hourly Sensitivity", "Hourly sensitivity"),
    ]
    policies = ["Original", "3h silencing", "ICU thresholds + 3h"]
    plot_data = alarm_comp[alarm_comp["Dataset"].isin(["Internal", "External"])].copy()
    plot_data.to_csv(result / "alarm_tradeoff_figure_data.csv", index=False)
    plot_models = ["Random Forest", "XGBoost", "V4 LSTM-GAT"]
    x = np.arange(len(plot_models) * 2)
    keys = pd.MultiIndex.from_product(
        [["Internal", "External"], plot_models], names=["Dataset", "Model"]
    )
    colors = [BLUE_PALETTE[0], BLUE_PALETTE[2], CATEGORICAL_PALETTE[1]]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (metric, title) in zip(axes.flat, alarm_metrics):
        for i, (policy, color) in enumerate(zip(policies, colors)):
            series = plot_data[plot_data["Policy"].eq(policy)].set_index(["Dataset", "Model"])
            ax.bar(x + (i - 1) * 0.24, series.loc[keys, metric], 0.23, label=policy, color=color)
        ax.axvline(2.5, color="grey", lw=0.8)
        ax.set_xticks(x, ["RF", "XGB", "V4"] * 2)
        format_plot(
            ax, title, "Hospital A test                         Hospital B test", "", legend=False
        )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3)
    fig.suptitle(
        "Three-Hour Silencing Reduces Notifications and Hourly Sensitivity",
        fontsize=16,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    save_plot(fig, figures / "locked_alarm_tradeoffs.png")
    plt.close(fig)


def report_hourly(hourly_dir, result):
    """Save mean and variability summaries for selected hourly feature variants.

    Args:
        hourly_dir (Path): Directory containing the validation-selected hourly results.
        result (Path): Directory for the aggregated report CSV.
    """
    hourly_selected = read_table(hourly_dir, "validation_selected_hourly")
    hourly_summary = (
        hourly_selected.groupby(
            ["Dataset", "Model", "Features", "Balancing", "Selection Metric"], sort=False
        )
        .agg(
            **{
                "Seeds": ("Seed", "nunique"),
                "AUPRC": ("AUPRC", "mean"),
                "AUPRC SD": ("AUPRC", "std"),
                "PhysioNet Utility": ("PhysioNet Utility", "mean"),
                "AUROC": ("AUROC", "mean"),
                "Sensitivity": ("Sensitivity", "mean"),
                "Precision": ("Precision", "mean"),
                "F1": ("F1", "mean"),
            }
        )
        .reset_index()
    )
    hourly_summary.to_csv(result / "validation_selected_hourly_summary.csv", index=False)


def plot_hourly_comparison(wvw, figures, archived):
    """Compare AUPRC and utility with and without hourly features.

    Args:
        wvw (pd.DataFrame): With-versus-without score table with both test splits and
            all graph seeds.
        figures (Path): Directory for the hourly feature comparison figure.
        archived (bool): Whether to use the title describing the archived notebook
            findings.
    """
    graph_seeds = wvw.loc[wvw["Model"].eq("V4 LSTM-GAT"), "Seed"].nunique()
    wvw = wvw[wvw["Dataset"].isin(["Internal", "External"])]
    summary = wvw.groupby(["Dataset", "Model", "Variant"])[["AUPRC", "PhysioNet Utility"]].agg(
        ["mean", "min", "max"]
    )

    model_order = ["Random Forest", "XGBoost", "V4 LSTM-GAT"]
    variant_colors = {"Without": CATEGORICAL_PALETTE[0], "With": CATEGORICAL_PALETTE[1]}
    panels = [
        ("AUPRC", "Internal", "Hospital A (internal test)"),
        ("AUPRC", "External", "Hospital B (external test)"),
        ("PhysioNet Utility", "Internal", "Hospital A (internal test)"),
        ("PhysioNet Utility", "External", "Hospital B (external test)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    x = np.arange(len(model_order))
    w = 0.36
    for ax, (metric, dataset, title) in zip(axes.flat, panels):
        span = summary[metric]["max"].max() - min(summary[metric]["min"].min(), 0)
        for i, (variant, color) in enumerate(variant_colors.items()):
            for j, m in enumerate(model_order):
                s = summary.loc[(dataset, m, variant), metric]
                xpos = x[j] + (i - 0.5) * w
                ax.bar(
                    xpos,
                    s["mean"],
                    w - 0.02,
                    color=color,
                    label=f"{variant} hourly-change features" if j == 0 else None,
                )
                if m == "V4 LSTM-GAT":
                    ax.errorbar(
                        xpos,
                        s["mean"],
                        yerr=[[s["mean"] - s["min"]], [s["max"] - s["mean"]]],
                        fmt="none",
                        ecolor="black",
                        capsize=4,
                        lw=1.2,
                        label=f"V4 range over {graph_seeds} seeds" if i == 0 else None,
                    )
                if s["mean"] >= 0:
                    ax.text(
                        xpos,
                        s["max"] + 0.02 * span,
                        f"{s['mean']:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                    )
                else:
                    ax.text(
                        xpos,
                        s["min"] - 0.02 * span,
                        f"{s['mean']:.3f}",
                        ha="center",
                        va="top",
                        fontsize=9,
                    )
        ax.axhline(0, color="grey", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(
            ["Random Forest", "XGBoost", f"V4 LSTM-GAT\n(mean of {graph_seeds} seeds)"]
        )
        ax.margins(y=0.15)
        format_plot(
            ax, title=title, xlabel="", ylabel=metric.replace("PhysioNet ", ""), legend=False
        )

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=3, frameon=False
    )
    title = (
        "Hourly-change features: no change in Hospital A, a small AUPRC gain for V4 in Hospital B"
        if archived
        else "Hourly-Change Feature Comparisons Across Hospitals"
    )
    fig.suptitle(title, fontsize=15, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(figures / "fig_hourly_features_main.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_silence_length(alarm_dir, figures):
    """Plot the historical validation comparison across silence lengths.

    Args:
        alarm_dir (Path): Directory containing the V4 silence-length results.
        figures (Path): Directory for the silence-length figure.
    """
    lengths = read_table(alarm_dir, "v4_silence_lengths")
    hours = [0, 1, 2, 3, 4, 6, 8, 12, 24]
    d = lengths.set_index("Silence (h)").loc[hours]
    pos = np.arange(len(hours))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(pos, d["False alerts per patient-day"], marker="o", color=BLUE_PALETTE[0], lw=2)
    axes[1].plot(pos, d["Caught"], marker="o", color=BLUE_PALETTE[0], lw=2)
    for p, v in zip(pos, d["Caught"]):
        axes[1].text(p, v + 2, str(v), ha="center", fontsize=9)
    for ax in axes:
        ax.axvline(hours.index(3), ls="--", color="black", lw=1)
        ax.set_xticks(pos)
        ax.set_xticklabels(hours)
    axes[0].text(hours.index(3) + 0.1, axes[0].get_ylim()[1] * 0.9, "Chosen: 3h", fontsize=10)
    format_plot(
        axes[0],
        title="Validation: false alarms drop quickly",
        xlabel="Silence after an alarm (hours)",
        ylabel="False alarms per patient-day",
        legend=False,
    )
    format_plot(
        axes[1],
        title="Validation: patients caught stay the same up to 3h",
        xlabel="Silence after an alarm (hours)",
        ylabel=f"Septic patients caught (of {d['Septic patients'].iloc[0]})",
        legend=False,
    )
    plt.tight_layout()
    plt.savefig(figures / "fig_silence_length.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_icu_errors(alarm_dir, figures):
    """Plot historical V4 detection and false-alert rates by ICU group.

    Args:
        alarm_dir (Path): Directory containing the validation subgroup report.
        figures (Path): Directory for the ICU error figure.
    """
    groups = read_table(alarm_dir, "v4_error_analysis_groups")
    icu_order = ["Medical", "Surgical", "Unknown"]
    icu = groups[groups["Grouped by"] == "ICU type"].set_index("Group").loc[icu_order]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    metrics = [
        ("Caught %", "Septic patients caught (%)"),
        ("False alarms per patient-day", "False alarms per patient-day"),
    ]
    x = np.arange(len(icu_order))
    for ax, (metric, label) in zip(axes, metrics):
        bars = ax.bar(x, icu[metric], 0.55, color=BLUE_PALETTE[0])
        for b, v in zip(bars, icu[metric]):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height(),
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"{g} ICU" for g in icu_order])
        format_plot(ax, title=label, xlabel="", ylabel=label, legend=False)

    fig.suptitle("Where V4 + 3h silencing fails (validation)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures / "fig_error_by_icu.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_exploratory_tradeoffs(alarm_dir, figures):
    """Plot exploratory V4 and random forest test curves.

    Args:
        alarm_dir (Path): Directory containing historical V4 and random forest threshold
            curves.
        figures (Path): Directory for the exploratory trade-off figure.
    """
    curves = read_table(alarm_dir, "v4_vs_rf_curves")
    colors = {"V4 (graph)": CATEGORICAL_PALETTE[0], "RF (baseline)": CATEGORICAL_PALETTE[1]}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, split, title in zip(
        axes, ["Internal", "External"], ["Hospital A (internal test)", "Hospital B (external test)"]
    ):
        for model, color in colors.items():
            d = curves[(curves["Model"] == model) & (curves["Split"] == split)].sort_values(
                "False alerts per patient-day"
            )
            ax.plot(
                d["False alerts per patient-day"],
                d["Septic patients caught %"],
                color=color,
                lw=2.5,
                label=model,
            )
        format_plot(
            ax,
            title=title,
            xlabel="False alerts per patient-day",
            ylabel="Septic patients caught (%)",
            legend=False,
        )
        ax.text(
            0.6,
            0.05,
            "Better: up and to the left",
            transform=ax.transAxes,
            fontsize=9,
            color="grey",
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03)
    )
    fig.suptitle("Exploratory Test Trade-Offs With 3h Silencing", fontsize=12, y=1.09)
    plt.tight_layout()
    plt.savefig(figures / "exploratory_alarm_tradeoff_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    """Load compatible experiment artifacts and rebuild the integrated reports."""
    args = parser(__doc__).parse_args()
    name = run_id(args)
    run = RESULTS_DIR / "python_runs" / name
    baseline_dir = RESULTS_DIR / "baselines" if args.replay else run / "baselines"
    graph_dir = RESULTS_DIR / "vital_sign_graphs" if args.replay else run / "vital_graphs"
    topology_dir = (
        RESULTS_DIR / "graph_topology_experiments" if args.replay else graph_dir / "topologies"
    )
    hourly_dir = RESULTS_DIR / "hourly_dynamics" if args.replay else run / "hourly_dynamics"
    alarm_dir = RESULTS_DIR / "fp_reduction" if args.replay else run / "false_alarm_reduction"

    baseline = read_table(baseline_dir, "baseline_results")
    if args.replay:
        seed, archived = SEED, True
    else:
        baseline_config = json.loads(require(baseline_dir / "run_config.json").read_text())
        graph_config = json.loads(require(graph_dir / "source.json").read_text())
        hourly_config = json.loads(require(hourly_dir / "run_config.json").read_text())
        sources = {config["source"] for config in (baseline_config, graph_config, hourly_config)}
        if len(sources) != 1:
            raise ValueError(
                "Integrated analysis requires stages from one source, Python or notebook replay."
            )
        seed, archived = baseline_config["seed"], sources == {"notebook"}
    graph = read_table(graph_dir, "vital_graph_results")
    topology = read_table(topology_dir, "topology_results_summary")
    graph_choice = json.loads(require(topology_dir / "locked_selection.json").read_text())
    alarm = read_table(alarm_dir, "locked_alarm_policy_results")
    alarm_lock = json.loads(require(alarm_dir / "locked_alarm_policies.json").read_text())
    hourly_predictions = require(hourly_dir / "hourly_predictions.csv.gz")
    from src.utils.config import PROJECT_ROOT

    if PROJECT_ROOT / alarm_lock["source"] != hourly_predictions:
        raise ValueError("Alarm results and hourly predictions must come from the same run.")
    if (
        "source_sha256" in alarm_lock
        and alarm_lock["source_sha256"]
        != hashlib.sha256(hourly_predictions.read_bytes()).hexdigest()
    ):
        raise ValueError("Hourly predictions changed after alarm policies were locked.")
    archive = pd.read_csv(hourly_predictions)
    result, figures, _ = output_dirs(name, "results_analysis")
    set_plot_style()

    corr = pd.read_csv(require(graph_dir / "vital_correlation_matrix.csv"), index_col=0)
    adj = pd.read_csv(require(graph_dir / "vital_graph_adjacency.csv"), index_col=0)
    plot_vitals(corr, adj, figures)
    historical_comparison(baseline, graph, result, figures, archived, seed)
    plot_historical_graph(graph, figures)
    plot_curves(archive, figures)
    plot_balancing(graph, baseline, result, figures)

    winner = graph_choice["selected_topology"]
    graph_table = topology.loc[topology["Topology"].isin(graph_choice["test_topologies"])].copy()
    graph_table["Model"] = "V4 hybrid LSTM-GAT"
    graph_table["Features"] = "Original V4 (34 features)"
    graph_table["Balancing"] = "Weighted Loss"
    graph_table["Selection Metric"] = "Mean validation AUPRC"
    seeds = sorted({row["Seed"] for row in graph_choice["locked_runs"]})
    graph_table["Run"] = f"Mean ± SD (seeds {', '.join(map(str, seeds))})"
    graph_table["Role"] = np.where(
        graph_table["Topology"].eq(winner), "Validation selected", "Prespecified control"
    )
    graph_table.to_csv(result / "controlled_topology_comparison.csv", index=False)
    plot_selected_topology(
        graph_table, winner, figures / "selected_topology_vs_controls.png", archived
    )

    alarm_comp = alarm.loc[alarm["Validation-AP Selected Variant"]].copy()
    alarm_comp.to_csv(result / "validation_selected_alarm_comparison.csv", index=False)
    plot_alarms(alarm_comp, result, figures)
    report_hourly(hourly_dir, result)
    plot_hourly_comparison(read_table(hourly_dir, "with_vs_without"), figures, archived)

    if (alarm_dir / "v4_silence_lengths.csv").is_file():
        plot_silence_length(alarm_dir, figures)
        plot_icu_errors(alarm_dir, figures)
        plot_exploratory_tradeoffs(alarm_dir, figures)
    if args.replay:
        for filename in ("fig_roc_pr_curves.png", "fig_patient_timelines.png"):
            copy2(require(FIGURES_DIR / "results" / filename), figures)
    print("Figures saved to", figures, flush=True)


if __name__ == "__main__":
    main()
