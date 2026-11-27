"""Notebook 06 figures from training features and saved scores."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

from src.features.hourly_dynamics import hourly_feature_groups, hourly_features
from src.features.model_inputs import TARGET
from src.utils.config import SEED
from src.utils.plotting import (
    BLUE_PALETTE,
    CATEGORICAL_PALETTE,
    format_plot,
    save_plot,
    set_plot_style,
)


REFERENCE_COLORS = {"Non-Sepsis": CATEGORICAL_PALETTE[0], "Sepsis": CATEGORICAL_PALETTE[1]}


def plot_before_reference(aligned, directory, features, titles, ylabel, suptitle, file_name):
    """Plot hourly feature means and confidence intervals around the reference hour.

    Args:
        aligned (pd.DataFrame): Matched training windows with patient groups and
            reference-relative hours.
        directory (Path): Directory in which to save the figure.
        features (list[str]): Feature column for each panel.
        titles (list[str]): Panel titles aligned with features.
        ylabel (str): Shared y-axis description.
        suptitle (str): Figure title.
        file_name (str): Output image filename.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)

    for ax, feature, title in zip(axes.flat, features, titles):

        for group, color in REFERENCE_COLORS.items():

            # Mean and 95% confidence interval at each relative hour.
            stats = (
                aligned.loc[aligned["Group"] == group]
                .groupby("Relative_Hour")[feature]
                .agg(["mean", "sem"])
            )

            ax.plot(stats.index, stats["mean"], color=color, label=group)

            ax.fill_between(
                stats.index,
                stats["mean"] - 1.96 * stats["sem"],
                stats["mean"] + 1.96 * stats["sem"],
                color=color,
                alpha=0.2,
            )

        # Mark the reference hour.
        ax.axvline(0, color="grey", linestyle="--", linewidth=1)

        format_plot(ax, title=title, xlabel="", ylabel=ylabel, legend=False)

    # Use a finding-based title.
    fig.suptitle(suptitle, fontsize=16, fontweight="bold")

    # Shared legend below the main title.
    handles, labels = axes.flat[0].get_legend_handles_labels()

    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=2, frameon=False
    )

    # Shared X-axis label beneath the subplot grid.
    fig.supxlabel("Hours Relative to Reference Hour", fontsize=12)

    plt.tight_layout(rect=[0, 0, 1, 0.93])

    save_plot(fig, directory / file_name)
    plt.close(fig)


def descriptive_figures(train, directory):
    """Plot hourly dynamics around matched training reference hours.

    Args:
        train (pd.DataFrame): Training table with patient IDs, sepsis labels, ICU hours,
            and hourly features.
        directory (Path): Directory for the trend, instability, and relationship
            figures.
    """
    set_plot_style()

    # Number of hours shown before the reference hour.
    HOURS_BEFORE = 24

    # Minimum ICU history required before the reference hour.
    MIN_HISTORY_HOURS = 6

    # Number of non-sepsis comparison windows per sepsis patient.
    MATCHES_PER_SEPSIS = 5

    # Identify each training patient's sepsis status and ICU stay length.
    has_sepsis = train.groupby("PatientID")[TARGET].max().astype(bool)
    last_hour = train.groupby("PatientID")["ICULOS"].max()

    # Sepsis patients: the first positive label hour, with enough earlier history.
    first_label_hour = train.loc[train[TARGET] == 1].groupby("PatientID")["ICULOS"].min()

    eligible_sepsis = first_label_hour[first_label_hour > MIN_HISTORY_HOURS]

    # Match each sepsis patient to non-sepsis patients still in the ICU at the same hour.
    # Few non-sepsis stays are long, so a non-sepsis patient may serve as a match
    # for several sepsis patients (matching with replacement).
    rng = np.random.default_rng(SEED)
    non_sepsis_stays = last_hour[~has_sepsis]
    matches = []

    for patient_id, reference_hour in eligible_sepsis.items():

        candidates = non_sepsis_stays.index[non_sepsis_stays >= reference_hour]

        # Keep only sepsis patients that can be fully matched.
        if len(candidates) < MATCHES_PER_SEPSIS:
            continue

        chosen = rng.choice(candidates, size=MATCHES_PER_SEPSIS, replace=False)

        matches.append(
            {"PatientID": patient_id, "Group": "Sepsis", "Reference_Hour": reference_hour}
        )

        for match_id in chosen:
            matches.append(
                {"PatientID": match_id, "Group": "Non-Sepsis", "Reference_Hour": reference_hour}
            )

    matches = pd.DataFrame(matches)

    # Align each matched patient's hours to the reference hour.
    aligned = matches.merge(
        train[["PatientID", "ICULOS", *hourly_features]], on="PatientID", how="left"
    )
    aligned["Relative_Hour"] = aligned["ICULOS"] - aligned["Reference_Hour"]
    aligned = aligned.loc[aligned["Relative_Hour"].between(-HOURS_BEFORE, 0)]

    # Plot the 6-hour trend of four key vital signs.
    plot_before_reference(
        aligned,
        directory,
        features=["HR_rate_mean_6h", "Resp_rate_mean_6h", "Temp_rate_mean_6h", "MAP_rate_mean_6h"],
        titles=["Heart Rate", "Respiratory Rate", "Temperature", "Mean Arterial Pressure"],
        ylabel="Mean Hourly Change (6 h)",
        suptitle="Six-Hour Trends Largely Overlap, With Late Rises in Heart Rate and Temperature Before Sepsis",
        file_name="trend_before_reference.png",
    )

    # Plot the 6-hour instability of four key vital signs.
    plot_before_reference(
        aligned,
        directory,
        features=["HR_rate_std_6h", "Resp_rate_std_6h", "Temp_rate_std_6h", "MAP_rate_std_6h"],
        titles=["Heart Rate", "Respiratory Rate", "Temperature", "Mean Arterial Pressure"],
        ylabel="SD of Hourly Changes (6 h)",
        suptitle="Blood Pressure and Temperature Are More Unstable in Sepsis Patients Before the First Sepsis Label",
        file_name="instability_before_reference.png",
    )

    # Plot the share of patients showing each direction pattern, and HR–Resp agreement.
    plot_before_reference(
        aligned,
        directory,
        features=["HR_up_SBP_down", "HR_up_Resp_up", "Temp_up_HR_up", "HR_Resp_agree_6h"],
        titles=[
            "HR Rising, SBP Falling",
            "HR and Resp Rising",
            "Temp and HR Rising",
            "HR–Resp Agreement (6 h)",
        ],
        ylabel="Proportion",
        suptitle="Vital-Sign Trajectory Patterns Differ Little Between Sepsis and Non-Sepsis Patients",
        file_name="relationships_before_reference.png",
    )


def plot_hourly_deltas(scores, directory):
    """Plot with-minus-without feature differences in AUPRC and utility.

    Args:
        scores (pd.DataFrame): Per-split model scores for both hourly feature variants,
            including graph seed rows.
        directory (Path): Directory for the delta comparison figure.
    """
    set_plot_style()
    summary = (
        scores.assign(
            Dataset=scores["Dataset"].replace(
                {"Internal": "Internal Test", "External": "External Test"}
            )
        )
        .groupby(["Dataset", "Model", "Variant"], sort=False)[["AUPRC", "PhysioNet Utility"]]
        .mean()
    )

    # Change from without to with, averaged over seeds for the graph model.
    mean_results = summary.reset_index()

    delta_table = mean_results.pivot_table(
        index=["Dataset", "Model"],
        columns="Variant",
        values=["AUPRC", "PhysioNet Utility"],
        sort=False,
    )

    delta_table = pd.DataFrame(
        {
            "ΔAUPRC": delta_table[("AUPRC", "With")] - delta_table[("AUPRC", "Without")],
            "ΔUtility": (
                delta_table[("PhysioNet Utility", "With")]
                - delta_table[("PhysioNet Utility", "Without")]
            ),
        }
    ).reset_index()

    # Grouped bars: one group per dataset, one bar per model.
    dataset_order = ["Validation", "Internal Test", "External Test"]
    model_order = ["Random Forest", "XGBoost", "V4 LSTM-GAT"]
    model_colors = dict(
        zip(model_order, [BLUE_PALETTE[0], BLUE_PALETTE[2], CATEGORICAL_PALETTE[1]])
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(dataset_order))
    bar_width = 0.25

    for ax, metric in zip(axes, ["ΔAUPRC", "ΔUtility"]):

        for i, model_name in enumerate(model_order):

            values = (
                delta_table.query("Model == @model_name")
                .set_index("Dataset")
                .reindex(dataset_order)[metric]
            )

            ax.bar(
                x + (i - 1) * bar_width,
                values,
                width=bar_width,
                color=model_colors[model_name],
                label=model_name,
            )

        ax.axhline(0, color="grey", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(dataset_order)

        format_plot(ax, title=metric, xlabel="", ylabel="With − Without", legend=False)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=3,
        frameon=False,
    )

    fig.suptitle(
        "Hourly-Change Features Do Not Help Within Hospital A but Slightly Raise External AUPRC",
        fontsize=16,
        fontweight="bold",
    )

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    save_plot(fig, directory / "delta_with_vs_without.png")
    plt.close(fig)


def plot_importance(tabular_models, best_tabular, columns, directory):
    """Plot the selected tabular model's most important hourly features.

    Args:
        tabular_models (dict[tuple[str, str], Pipeline]): Fitted pipelines keyed by
            model name and feature variant.
        best_tabular (str): Tabular model name selected on validation.
        columns (dict[str, list[str]]): Mapping containing the ordered B2 feature
            columns.
        directory (Path): Directory for the feature importance figure.
    """
    set_plot_style()

    # Built-in importance of the best tabular "with" model.
    importance_model = tabular_models[(best_tabular, "With")][-1]

    importance = pd.Series(
        importance_model.feature_importances_, index=columns["B2"] + hourly_features
    ).sort_values(ascending=False)

    # Label each feature with its group.
    feature_group = {col: "B2 (existing)" for col in columns["B2"]}
    for group, group_columns in hourly_feature_groups.items():
        for col in group_columns:
            feature_group[col] = f"Group {group}"

    top_hourly = importance[hourly_features].head(15)

    # Top 15 hourly-change features, colored by group.
    group_colors = {
        "Group A": BLUE_PALETTE[0],
        "Group B": CATEGORICAL_PALETTE[1],
        "Group C": BLUE_PALETTE[2],
    }

    fig, ax = plt.subplots(figsize=(10, 7))

    plot_values = top_hourly[::-1]

    ax.barh(
        plot_values.index,
        plot_values.values,
        color=[group_colors[feature_group[col]] for col in plot_values.index],
    )

    format_plot(
        ax,
        title=f"Hourly-Change Features Add About 10% of {best_tabular} Importance",
        xlabel="Importance",
        ylabel="",
        legend=False,
    )

    # Legend for the feature groups.
    ax.legend(
        handles=[Patch(color=color, label=group) for group, color in group_colors.items()],
        frameon=False,
        loc="lower right",
    )

    plt.tight_layout()
    save_plot(fig, directory / "feature_importance.png")
    plt.close(fig)
