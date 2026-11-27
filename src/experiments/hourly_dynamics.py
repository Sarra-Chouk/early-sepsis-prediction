"""Run notebook 06 hourly feature comparisons, ablations and prediction export."""

from shutil import copy2

import numpy as np
import pandas as pd
import torch

from src.data.load_data import processed_files
from src.evaluation.metrics import evaluate, get_threshold, validation_selected_results
from src.evaluation.physionet_utility import paired_bootstrap
from src.experiments import (
    output_dirs,
    parser,
    read_table,
    require,
    run_id,
    split_directories,
    split_hashes,
    write_json,
)
from src.features.hourly_dynamics import (
    build_hourly_features,
    hourly_feature_groups,
    hourly_features,
)
from src.features.model_inputs import (
    TARGET,
    feature_sets,
    graph_schema,
    history_features_fast,
    load_table,
    table_sequences,
)
from src.graphs.vital_sign_graph import correlation_adjacency, training_correlations
from src.models.vital_graph import HEADS, HIDDEN_SIZE, VitalGraphModel, load_graph_state
from src.training.train_neural import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    PATIENCE,
    cpu_state,
    device_for_run,
    fit_preprocessor,
    positive_weight,
    predict,
    sequence_loader,
    train_model,
    transform_sequences,
)
from src.training.train_tabular import fit_tabular
from src.utils.artifacts import save_ml_model
from src.utils.config import FIGURES_DIR, GRAPH_TRAINING_SEEDS, MODELS_DIR, RESULTS_DIR, SEED
from src.utils.seed import set_seed

VARIANTS = ("Without", "With")
TABULAR = {"Random Forest": ("E1", "RF"), "XGBoost": ("E2", "XGB")}
GRAPH_NAME = "V4 LSTM-GAT"
ARCHIVE = RESULTS_DIR / "hourly_dynamics"
TABULAR_BALANCE = "Random Oversampling"
GRAPH_BALANCE = "Weighted Loss"


def selected_hourly(scores):
    """Select each model's hourly feature variant by mean validation AUPRC.

    Args:
        scores (pd.DataFrame): Score table with model, variant, approach, split, and
            seed columns.

    Returns:
        pd.DataFrame: DataFrame of selected variants on all available splits and seeds,
            with reporting labels.
    """
    selected = validation_selected_results(scores, ["Model"], ["Variant"])
    graph_seeds = scores.loc[scores["Model"].eq(GRAPH_NAME), "Seed"].nunique()
    selected["Features"] = selected["Approach"]
    selected["Selection Metric"] = np.where(
        selected["Model"].eq(GRAPH_NAME),
        f"Mean Hospital A validation AUPRC ({graph_seeds} seeds)",
        "Hospital A validation AUPRC",
    )
    return selected


def labels_and_lengths(frame):
    """Extract aligned hourly labels and patient lengths.

    Args:
        frame (pd.DataFrame): Hourly table with contiguous patient rows and
            "SepsisLabel" and "PatientID" columns.

    Returns:
        tuple[np.ndarray, np.ndarray]: Tuple of integer hourly labels and lengths in
            patient encounter order.
    """
    return (
        frame[TARGET].to_numpy(dtype=int),
        frame.groupby("PatientID", sort=False).size().to_numpy(),
    )


def score_probabilities(probabilities, labels, lengths, header, rows):
    """Apply one validation-derived threshold to all supplied splits.

    Args:
        probabilities (dict[str, np.ndarray]): Mapping from split names to hourly risk
            arrays.
        labels (dict[str, np.ndarray]): Mapping from split names to aligned hourly
            labels, including validation.
        lengths (dict[str, np.ndarray]): Mapping from split names to patient stay
            lengths.
        header (dict): Common model metadata to include in each score row.
        rows (list[dict]): List that receives evaluation records in place.

    Returns:
        float: Threshold selected on Hospital A validation.
    """
    threshold = get_threshold(labels["Validation"], probabilities["Validation"])
    for split in labels:
        rows.append(
            {
                "Dataset": split,
                **header,
                "Threshold": threshold,
                **evaluate(labels[split], probabilities[split], threshold, lengths[split]),
            }
        )
    return threshold


def run_ablation(datasets, columns, scores, risks, result):
    """Run validation feature-group ablations and A2 positive controls.

    Args:
        datasets (dict[str, pd.DataFrame]): Mapping containing the training and
            validation hourly tables.
        columns (dict[str, list[str]]): Mapping containing the ordered A2 and B2 feature
            sets.
        scores (pd.DataFrame): Full-feature tabular scores used to choose the reference
            model and record comparison rows.
        risks (dict[str, dict[str, np.ndarray]]): Validation risk arrays for each
            tabular model with and without hourly features.
        result (Path): Directory for ablation, positive control, and paired bootstrap
            outputs.

    Returns:
        str: Name of the highest-validation-AUPRC tabular model with hourly features.
    """
    val = datasets["Validation"]
    y, lengths = labels_and_lengths(val)
    eligible = scores.loc[
        scores["Dataset"].eq("Validation")
        & scores["Variant"].eq("With")
        & scores["Model"].isin(TABULAR)
    ]
    name = eligible.sort_values("AUPRC", ascending=False, kind="stable")["Model"].iat[0]
    all_features = columns["B2"] + hourly_features
    metrics = ["Threshold", "AUROC", "AUPRC", "Precision", "False Positives", "PhysioNet Utility"]
    rows = []
    for variant, label in zip(VARIANTS, ("B2 only", "B2 + all groups")):
        source = scores.loc[
            scores["Dataset"].eq("Validation")
            & scores["Model"].eq(name)
            & scores["Variant"].eq(variant)
        ].iloc[0]
        rows.append(
            {
                "Variant": label,
                "Features": len(columns["B2"] if variant == "Without" else all_features),
                **source[metrics].to_dict(),
            }
        )
    positive_control = []
    controls = {
        **{
            f"Without Group {group}": [col for col in all_features if col not in group_cols]
            for group, group_cols in hourly_feature_groups.items()
        },
        "A2 only": columns["A2"],
        "A2 + hourly": columns["A2"] + hourly_features,
    }
    control_risks = {}
    thresholds = {}
    for label, features in controls.items():
        model = fit_tabular(datasets["Train"], features, name, TABULAR_BALANCE, SEED)
        probabilities = model.predict_proba(val[features])[:, 1]
        threshold = get_threshold(y, probabilities)
        record = {
            "Variant": label,
            "Features": len(features),
            "Threshold": threshold,
            **evaluate(y, probabilities, threshold, lengths),
        }
        if label.startswith("A2"):
            positive_control.append(record)
            control_risks[label] = probabilities
            thresholds[label] = threshold
        else:
            rows.append({key: record[key] for key in ["Variant", "Features", *metrics]})
    frame = pd.DataFrame(rows)
    for metric, label in (("AUPRC", "ΔAUPRC vs All"), ("PhysioNet Utility", "ΔUtility vs All")):
        frame[label] = frame[metric] - frame[metric].iat[1]
    frame.to_csv(result / "ablation.csv", index=False)
    pd.DataFrame(positive_control).to_csv(result / "positive_control_a2.csv", index=False)
    delta_rows = [
        {
            "Comparison": "A2 + hourly vs A2",
            **paired_bootstrap(
                y,
                control_risks["A2 only"],
                control_risks["A2 + hourly"],
                thresholds["A2 only"],
                thresholds["A2 + hourly"],
                lengths,
            ),
        }
    ]
    for model, (_, abbreviation) in TABULAR.items():
        split_scores = scores.loc[
            scores["Dataset"].eq("Validation") & scores["Model"].eq(model)
        ].set_index("Variant")
        delta_rows.append(
            {
                "Comparison": f"{model} With vs Without",
                **paired_bootstrap(
                    y,
                    risks["Validation"][f"Risk_{abbreviation}_Without"],
                    risks["Validation"][f"Risk_{abbreviation}_With"],
                    split_scores.at["Without", "Threshold"],
                    split_scores.at["With", "Threshold"],
                    lengths,
                ),
            }
        )
    write_json(result / "validation_bootstrap.json", delta_rows)
    return name


def table_inputs(directories):
    """Load each split and add hourly dynamics and baseline history features.

    Args:
        directories (dict[str, Path]): Mapping from split names to processed patient
            directories.

    Returns:
        dict[str, pd.DataFrame]: Mapping from split names to feature tables in patient
            and ICU-hour order.
    """
    datasets = {}
    for split, directory in directories.items():
        print(f"Building hourly features for {split}", flush=True)
        base = load_table(directory)
        history = history_features_fast(base, feature_sets(base)["A1"][:-6])
        datasets[split] = pd.concat([base, build_hourly_features(base), history], axis=1)
    return datasets


def train_runs(directories, args, result, figures, models):
    """Fit the hourly dynamics experiments and export scores and predictions.

    Args:
        directories (dict[str, Path]): Processed patient directories by split.
        args (argparse.Namespace): Parsed graph seed and device options.
        result (Path): Directory for run metadata, metrics, and the aligned hourly
            predictions.
        figures (Path): Directory for the descriptive and comparison plots.
        models (Path): Directory for model and preprocessing artifacts.
    """
    from src.experiments.hourly_figures import (
        descriptive_figures,
        plot_hourly_deltas,
        plot_importance,
    )

    datasets = table_inputs(directories)
    columns = feature_sets(datasets["Train"])
    y, lengths = {}, {}
    parts = {}
    for split in ("Validation", "Internal", "External"):
        df = datasets[split]
        y[split], lengths[split] = labels_and_lengths(df)
        patient_names = [
            file.name.removesuffix(".csv.gz") for file in processed_files(directories[split])
        ]
        parts[split] = pd.DataFrame(
            {
                "Split": split,
                "Patient_ID": df["PatientID"].map(dict(enumerate(patient_names))),
                "ICULOS": df["ICULOS"],
                "SepsisLabel": y[split],
                "Unit1": df["Unit1"],
                "Unit2": df["Unit2"],
            }
        )
    risks = {split: {} for split in parts}
    rows, thresholds = [], []
    tabular_fits = {}
    for name, (experiment, short) in TABULAR.items():
        for variant in VARIANTS:
            features = columns["B2"] + (hourly_features if variant == "With" else [])
            model = fit_tabular(datasets["Train"], features, name, TABULAR_BALANCE, SEED)
            stem = f"{short}_{variant.lower()}"
            save_ml_model(model, models / f"{stem}.joblib")
            tabular_fits[name, variant] = model
            probabilities = {
                split: model.predict_proba(datasets[split][features])[:, 1] for split in parts
            }
            header = {
                "Experiment": experiment,
                "Model": name,
                "Variant": variant,
                "Seed": SEED,
                "Approach": "B2 + Hourly" if variant == "With" else "B2",
                "Balancing": TABULAR_BALANCE,
            }
            threshold = score_probabilities(probabilities, y, lengths, header, rows)
            thresholds.append({"Model": short, "Variant": variant, "Threshold": threshold})
            for split in parts:
                risks[split][f"Risk_{short}_{variant}"] = probabilities[split]

    best_tabular = run_ablation(datasets, columns, pd.DataFrame(rows), risks, result)
    plot_importance(tabular_fits, best_tabular, columns, figures)
    descriptive_figures(datasets["Train"], figures)

    raw_train = table_sequences(datasets["Train"], columns["A2"])
    mask = correlation_adjacency(training_correlations(raw_train, columns["A2"]), 2)
    del raw_train
    device = device_for_run(args.device)
    seeds = tuple(dict.fromkeys([SEED, *(args.seed or GRAPH_TRAINING_SEEDS)]))
    schemas = {variant: graph_schema(datasets["Train"], variant) for variant in VARIANTS}
    config = {
        "source": "python",
        "split_manifest_sha256": split_hashes(),
        "training_seeds": list(seeds),
        "exported_graph_seed": SEED,
        "adjacency": mask.int().tolist(),
        "variants": {
            name: {"features": features, "node_indices": nodes, "context_indices": other}
            for name, (features, nodes, other) in schemas.items()
        },
        "balancing": GRAPH_BALANCE,
        "hidden_size": HIDDEN_SIZE,
        "attention_heads": HEADS,
        "batch_size": BATCH_SIZE,
        "max_epochs": EPOCHS,
        "patience": PATIENCE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "gradient_clip": 1.0,
        "device": str(device),
        "torch_version": str(torch.__version__),
    }
    write_json(result / "run_config.json", config)

    for variant, (features, node_indices, context_indices) in schemas.items():
        raw = {split: table_sequences(df, features) for split, df in datasets.items()}
        preprocessor = fit_preprocessor(raw["Train"])
        save_ml_model(preprocessor, models / f"V4_{variant.lower()}_preprocessor.joblib")
        patients = {
            split: transform_sequences(data, preprocessor, stacked=True)
            for split, data in raw.items()
        }
        del raw
        config["positive_weight"] = positive_weight(patients["Train"])
        write_json(result / "run_config.json", config)
        loaders = {split: sequence_loader(patients[split]) for split in parts}

        def factory():
            """Build a V4 model for the current graph input variant.

            Returns:
                VitalGraphModel: Untrained graph model with the current node and context
                    indices and the k=2 mask.
            """
            return VitalGraphModel(node_indices, context_indices, mask, use_other=True)

        for seed in seeds:
            set_seed(seed)
            stem = f"V4_{variant.lower()}_seed{seed}"
            model, history = train_model(
                factory,
                patients["Train"],
                loaders["Validation"],
                GRAPH_BALANCE,
                seed,
                device,
                label=stem,
            )
            torch.save(cpu_state(model), models / f"{stem}.pt")
            history.to_csv(result / f"{stem}_history.csv", index=False)
            probabilities = {}
            for split, loader in loaders.items():
                observed_y, probabilities[split] = predict(model, loader, device)
                np.testing.assert_array_equal(observed_y, y[split])
            header = {
                "Experiment": "E3",
                "Model": GRAPH_NAME,
                "Variant": variant,
                "Seed": seed,
                "Approach": "V4 + Hourly" if variant == "With" else "V4",
                "Balancing": GRAPH_BALANCE,
            }
            threshold = score_probabilities(probabilities, y, lengths, header, rows)
            if seed == SEED:
                thresholds.append({"Model": "V4", "Variant": variant, "Threshold": threshold})
                for split in parts:
                    risks[split][f"Risk_V4_{variant}"] = probabilities[split]
    scores = pd.DataFrame(rows)
    scores.to_csv(result / "with_vs_without.csv", index=False)
    selected_hourly(scores).to_csv(result / "validation_selected_hourly.csv", index=False)
    pd.DataFrame(thresholds).to_csv(result / "prediction_thresholds.csv", index=False)
    for split, frame in parts.items():
        for column, probabilities in risks[split].items():
            frame[column] = probabilities
    pd.concat(parts.values(), ignore_index=True).round(5).to_csv(
        result / "hourly_predictions.csv.gz", index=False
    )
    plot_hourly_deltas(scores, figures)


def replay(directories, device, result, figures):
    """Check hourly model checkpoints and reproduce archived comparisons.

    Args:
        directories (dict[str, Path]): Processed directories used to reconstruct
            training and validation inputs.
        device (torch.device): PyTorch device for checkpoint inference.
        result (Path): Directory for replay measurements and archived prediction and
            score tables.
        figures (Path): Directory for the replayed and archived plots.

    Raises:
        ValueError: If a checkpoint's validation AUPRC differs from its archived result
            beyond the replay tolerance.
        AssertionError: If labels, seed-42 probabilities, or selected result rows differ
            from their archived references.
    """
    from src.experiments.hourly_figures import plot_hourly_deltas

    scores = read_table(ARCHIVE, "with_vs_without")
    predictions = pd.read_csv(require(ARCHIVE / "hourly_predictions.csv.gz"))
    validation = load_table(directories["Validation"])
    training = load_table(directories["Train"])
    columns = feature_sets(training)
    mask = correlation_adjacency(
        training_correlations(table_sequences(training, columns["A2"]), columns["A2"]), 2
    )
    train_and_val = [
        pd.concat([df, build_hourly_features(df)], axis=1) for df in (training, validation)
    ]
    validation_archive = predictions.loc[predictions["Split"].eq("Validation")]
    y, lengths = labels_and_lengths(validation)
    np.testing.assert_array_equal(y, validation_archive[TARGET].to_numpy())
    checks = []
    for variant in VARIANTS:
        features, nodes, other = graph_schema(training, variant)
        raw_train, raw_validation = (table_sequences(frame, features) for frame in train_and_val)
        preprocessor = fit_preprocessor(raw_train)
        loader = sequence_loader(transform_sequences(raw_validation, preprocessor, stacked=True))
        for seed in GRAPH_TRAINING_SEEDS:
            stem = f"V4_{variant.lower()}_seed{seed}"
            checkpoint = require(MODELS_DIR / "hourly_dynamics" / f"{stem}.pt")
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model = load_graph_state(VitalGraphModel(nodes, other, mask, use_other=True), state).to(
                device
            )
            observed_y, probabilities = predict(model, loader, device)
            np.testing.assert_array_equal(observed_y, y)
            archived = scores.loc[
                scores["Dataset"].eq("Validation")
                & scores["Model"].eq(GRAPH_NAME)
                & scores["Variant"].eq(variant)
                & scores["Seed"].eq(seed)
            ].iloc[0]
            metrics = evaluate(y, probabilities, archived["Threshold"], lengths)
            if abs(metrics["AUPRC"] - archived["AUPRC"]) > 0.0001:
                raise ValueError(f"{stem} validation AUPRC differs from the saved result.")
            checks.append(
                {"Variant": variant, "Seed": seed, **metrics, "Archived AUPRC": archived["AUPRC"]}
            )
            if seed == SEED:
                np.testing.assert_allclose(
                    probabilities, validation_archive[f"Risk_V4_{variant}"], rtol=0, atol=0.00002
                )
    pd.DataFrame(checks).to_csv(result / "checkpoint_replay.csv", index=False)
    for name in (
        "with_vs_without.csv",
        "ablation.csv",
        "positive_control_a2.csv",
        "prediction_thresholds.csv",
        "hourly_predictions.csv.gz",
    ):
        copy2(require(ARCHIVE / name), result)
    selected = validation_selected_results(scores, ["Model"], ["Variant"])
    archived_selected = read_table(ARCHIVE, "validation_selected_hourly")
    pd.testing.assert_frame_equal(selected, archived_selected[selected.columns], check_exact=False)
    archived_selected.to_csv(result / "validation_selected_hourly.csv", index=False)
    plot_hourly_deltas(scores, figures)
    for name in (
        "feature_importance.png",
        "trend_before_reference.png",
        "instability_before_reference.png",
        "relationships_before_reference.png",
    ):
        copy2(require(FIGURES_DIR / "hourly_dynamics" / name), figures)
    write_json(
        result / "run_config.json",
        {
            "source": "notebook",
            "split_manifest_sha256": split_hashes(),
            "training_seeds": list(GRAPH_TRAINING_SEEDS),
            "exported_graph_seed": SEED,
        },
    )
    print(
        f"Checked six V4 checkpoints and saved {len(predictions):,} archived hourly predictions.",
        flush=True,
    )


def main():
    """Train or replay the hourly dynamics experiments from command-line options."""
    p = parser(__doc__, training=True)
    p.add_argument(
        "--seed",
        type=int,
        action="append",
        help="V4 training seed. Seed 42 is also used for alarm export.",
    )
    args = p.parse_args()
    if args.replay and args.seed:
        p.error("--replay uses the saved seed set.")
    directories = split_directories()
    result, figures, models = output_dirs(run_id(args), "hourly_dynamics", models=not args.replay)
    if args.replay:
        replay(directories, device_for_run(args.device), result, figures)
    else:
        train_runs(directories, args, result, figures, models)


if __name__ == "__main__":
    main()
