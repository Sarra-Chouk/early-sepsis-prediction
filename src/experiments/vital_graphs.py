"""Run notebook 05 V1–V5 and the controlled V4 topology comparison."""

import json
from itertools import combinations
from shutil import copy2

import joblib
import numpy as np
import pandas as pd
import torch

from src.evaluation.metrics import evaluate, get_threshold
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
from src.features.model_inputs import VITAL_SIGNS, graph_schema, load_sequences
from src.graphs.vital_sign_graph import (
    GRAPH_SEED,
    TOPOLOGY_LABELS,
    build_topologies,
    edge_count,
    training_correlations,
)
from src.models.vital_graph import HEADS, HIDDEN_SIZE, VitalGraphModel, load_graph_state
from src.training.train_neural import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    NEURAL_BALANCING,
    PATIENCE,
    cpu_state,
    device_for_run,
    fit_preprocessor,
    make_smote_samples,
    positive_weight,
    predict,
    sequence_loader,
    train_model,
    transform_sequences,
)
from src.utils.artifacts import save_ml_model
from src.utils.config import GRAPH_TRAINING_SEEDS, RESULTS_DIR, SEED
from src.utils.plotting import (
    BLUE_PALETTE,
    CATEGORICAL_PALETTE,
    format_plot,
    save_plot,
    set_plot_style,
)

HISTORICAL_BALANCING = (*NEURAL_BALANCING, "SMOTE")
TOPOLOGY_BALANCING = "Weighted Loss"
METRICS = [
    "AUROC",
    "AUPRC",
    "PhysioNet Utility",
    "Sensitivity",
    "Specificity",
    "Precision",
    "F1",
    "False Positives",
    "False Negatives",
]
SELECTION_RULE = {
    "checkpoint": "First epoch with maximum Hospital A validation AUPRC",
    "topology": "Highest mean Hospital A validation AUPRC over the requested seeds",
    "exact_tie": "Prespecified order in graph_inventory.csv",
    "threshold": "Per seed, lowest validation FPR at >=80% hourly sensitivity",
    "test_topologies": "Selected topology and the k2, random and self_loop controls",
}
HISTORICAL = RESULTS_DIR / "vital_sign_graphs"
CONTROLLED = RESULTS_DIR / "graph_topology_experiments"


def graph_model(schema, adjacency, *, context, history=True):
    """Construct a vital-sign model from the selected graph and feature schema.

    Args:
        schema (tuple): Tuple of ordered features, vital-node indices, and context
            indices.
        adjacency (torch.Tensor | None): Boolean graph mask, or None to bypass graph
            attention.
        context (bool): Whether to enable the patient-context LSTM.
        history (bool): Whether to use an LSTM for vital histories instead of a per-hour
            projection.

    Returns:
        VitalGraphModel: Untrained VitalGraphModel configured for the requested
            architecture.
    """
    _, vital, other = schema
    return VitalGraphModel(vital, other, adjacency, use_other=context, use_history=history)


def score(model, loader, device, threshold=None):
    """Score graph predictions at a fixed or validation-derived threshold.

    Args:
        model (VitalGraphModel): Fitted vital-sign model.
        loader (DataLoader): Ordered patient sequence loader for the scored split.
        device (torch.device): PyTorch device used for inference.
        threshold (float | None): Fixed risk threshold. Pass None only for validation to
            select it from the supplied split.

    Returns:
        dict: Mapping with the threshold used and the hourly and clinical metrics.
    """
    y, probabilities = predict(model, loader, device)
    if threshold is None:
        threshold = float(get_threshold(y, probabilities))
    return {
        "Threshold": threshold,
        **evaluate(y, probabilities, threshold, [len(y) for _, y in loader.dataset]),
    }


def graph_inventory(topologies):
    """Describe the masks and edge counts used in a topology run.

    Args:
        topologies (dict[str, torch.Tensor]): Mapping from topology names to Boolean
            adjacency matrices.

    Returns:
        pd.DataFrame: DataFrame with graph labels, undirected edge counts, self-loop
            counts, and the random graph seed.
    """
    return pd.DataFrame(
        [
            {
                "Topology": name,
                "Graph": TOPOLOGY_LABELS[name],
                "Undirected Edges": edge_count(mask),
                "Self-Loops": int(mask.diag().sum()),
                "Graph Seed": GRAPH_SEED if name == "random" else "",
            }
            for name, mask in topologies.items()
        ]
    )


def summarize_topologies(rows, inventory):
    """Aggregate topology scores across seeds for each dataset.

    Args:
        rows (pd.DataFrame): Per-seed score table with dataset and topology columns.
        inventory (pd.DataFrame): Graph metadata with one row per topology.

    Returns:
        pd.DataFrame: DataFrame of metric means and sample standard deviations joined to
            graph metadata.
    """
    summary = rows.groupby(["Dataset", "Topology"], sort=False)[METRICS].agg(["mean", "std"])
    summary.columns = [" ".join(col) for col in summary.columns]
    return summary.reset_index().merge(inventory, on="Topology", validate="many_to_one")


def lock_topologies(validation, inventory, seeds):
    """Fix the selected V4 graph and operating thresholds before test evaluation.

    Exact mean-AUPRC ties follow the predefined topology order.

    Args:
        validation (pd.DataFrame): Per-seed validation scores, thresholds, and best
            epochs for every topology.
        inventory (pd.DataFrame): Metadata table describing each graph.
        seeds (Sequence[int]): Training seeds that must appear for every topology.

    Returns:
        tuple[pd.DataFrame, dict]: Tuple of the ranked validation summary and a lock
            record with the selected topology, controls, and per-seed thresholds and
            epochs.

    Raises:
        ValueError: If validation scores are missing or duplicated for any required
            topology and seed, or include missing AUPRC values.
    """
    expected = {(topology, seed) for topology in TOPOLOGY_LABELS for seed in seeds}
    keys = list(zip(validation["Topology"], validation["Seed"]))
    if set(keys) != expected or len(keys) != len(expected) or validation["AUPRC"].isna().any():
        raise ValueError("Each topology needs a validation score for every requested seed.")
    summary = summarize_topologies(validation, inventory)
    order = {name: i for i, name in enumerate(TOPOLOGY_LABELS)}
    summary = (
        summary.assign(order=summary["Topology"].map(order))
        .sort_values(["AUPRC mean", "order"], ascending=[False, True])
        .drop(columns="order")
    )
    winner = summary["Topology"].iat[0]
    names = [name for name in TOPOLOGY_LABELS if name in {winner, "k2", "random", "self_loop"}]
    rows = validation.loc[
        validation["Topology"].isin(names), ["Topology", "Seed", "Threshold", "Best Epoch"]
    ]
    return summary, {
        "selected_topology": winner,
        "test_topologies": names,
        "selection_rule": SELECTION_RULE,
        "locked_runs": rows.to_dict("records"),
    }


def plot_topologies(validation, summary, winner, directory, *, archived=False):
    """Plot validation topology performance and optional control test comparisons.

    Args:
        validation (pd.DataFrame): Validation summary with per-topology AUPRC means and
            seed standard deviations.
        summary (pd.DataFrame | None): All-split topology summary, or None to skip the
            test comparison.
        winner (str): Name of the topology selected on validation.
        directory (Path): Directory in which to save the topology figures.
        archived (bool): Whether the test figure uses the notebook title for archived
            scores.
    """
    from matplotlib import pyplot as plt

    set_plot_style()
    ordered = validation.set_index("Topology").loc[list(TOPOLOGY_LABELS)]
    fig, ax = plt.subplots(figsize=(11, 5.5), layout="constrained")
    bars = ax.bar(
        ordered["Graph"],
        ordered["AUPRC mean"],
        yerr=ordered["AUPRC std"].fillna(0),
        capsize=4,
        color=[
            CATEGORICAL_PALETTE[1] if key == winner else BLUE_PALETTE[0] for key in ordered.index
        ],
    )
    ax.bar_label(bars, fmt="%.5f", padding=5, fontsize=11)
    ax.margins(y=0.15)
    format_plot(
        ax,
        f"{TOPOLOGY_LABELS[winner]} Has the Highest Mean Validation AUPRC",
        "",
        "AUPRC (mean ± seed SD)",
        legend=False,
    )
    save_plot(fig, directory / "validation_auprc_by_topology.png")
    plt.close(fig)

    if summary is not None:
        from src.experiments.results_analysis import plot_selected_topology

        plot_selected_topology(
            summary, winner, directory / "selected_topology_vs_controls.png", archived
        )


def plot_graph_control(topologies, directory):
    """Draw the k=2 correlation graph and matched-edge random control.

    Args:
        topologies (dict[str, torch.Tensor]): Mapping containing the "k2" and "random"
            adjacency masks.
        directory (Path): Directory for the side-by-side graph figure.
    """
    from matplotlib import pyplot as plt

    set_plot_style()
    angles = np.linspace(0, 2 * np.pi, len(VITAL_SIGNS), endpoint=False)
    positions = np.column_stack([np.cos(angles), np.sin(angles)])
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, name in zip(axes, ("k2", "random")):
        for i, j in combinations(range(len(VITAL_SIGNS)), 2):
            if topologies[name][i, j]:
                ax.plot(positions[[i, j], 0], positions[[i, j], 1], color=BLUE_PALETTE[2], zorder=1)
        ax.scatter(*positions.T, s=1050, color=BLUE_PALETTE[0], zorder=2)
        for (x, y), vital in zip(positions, VITAL_SIGNS):
            ax.text(x, y, vital, color="white", ha="center", va="center", fontsize=10, zorder=3)
        ax.set_title(TOPOLOGY_LABELS[name], loc="center")
        ax.set(xlim=(-1.25, 1.25), ylim=(-1.25, 1.25), aspect="equal")
        ax.axis("off")
    fig.suptitle(
        "Correlation and random graphs each have eight links", fontsize=16, fontweight="bold"
    )
    save_plot(fig, directory / "correlation_vs_random_graph.png")
    plt.close(fig)


def historical_runs(
    schema, topologies, patients, loaders, preprocessor, device, result, models, balances
):
    """Train and score historical V1–V5 configurations.

    Args:
        schema (tuple): Tuple of ordered features, vital-node indices, and context
            indices.
        topologies (dict[str, torch.Tensor]): Graph masks supplying the full and k=2
            historical topologies.
        patients (dict): Mapping from split names to transformed patient sequences.
        loaders (dict[str, DataLoader]): Ordered validation and test loaders.
        preprocessor (Pipeline): Fitted input transformer used to construct synthetic
            training windows for SMOTE.
        device (torch.device): PyTorch device for training and inference.
        result (Path): Directory for histories, selected graphs, and score tables.
        models (Path): Directory for checkpoints and metadata.
        balances (Sequence[str]): Historical balancing methods to run.
    """
    rows, chosen = [], []
    synthetic = (
        make_smote_samples(patients["Train"], schema[0], preprocessor)
        if "SMOTE" in balances
        else ()
    )
    for balance in balances:
        validation_ap = {}
        for approach in ("V1", "V2", "V3", "V4", "V5"):
            topology = {"V1": None, "V2": "full", "V3": "k2"}.get(approach)
            if approach in ("V4", "V5"):
                topology = "full" if validation_ap["V2"] >= validation_ap["V3"] else "k2"
                if approach == "V4":
                    chosen.append(
                        {
                            "Balancing": balance,
                            "Selected Graph": "V2" if topology == "full" else "V3",
                        }
                    )
            mask = topologies[topology] if topology else None

            def factory():
                """Build the current historical graph architecture.

                Returns:
                    VitalGraphModel: Untrained model with the selected graph, history
                        encoder, and context branch.
                """
                return graph_model(schema, mask, context=approach == "V4", history=approach != "V5")

            model, history = train_model(
                factory,
                patients["Train"],
                loaders["Validation"],
                balance,
                SEED,
                device,
                label=f"{approach} | {balance}",
                synthetic=synthetic,
            )
            validation_ap[approach] = history["Validation AUPRC"].max()
            stem = f"{approach}_{balance.lower().replace(' ', '_')}"
            history.to_csv(result / f"{stem}_training_history.csv", index=False)
            path = models / f"{stem}_model.pt"
            torch.save(cpu_state(model), path)
            write_json(
                path.with_suffix(".json"),
                {
                    "features": schema[0],
                    "node_indices": schema[1],
                    "context_indices": schema[2],
                    "approach": approach,
                    "balancing": balance,
                    "topology": topology,
                    "seed": SEED,
                    "split_manifest_sha256": split_hashes(),
                },
            )
            threshold = None
            for split, loader in loaders.items():
                metrics = score(model, loader, device, threshold)
                if split == "Validation":
                    threshold = metrics["Threshold"]
                rows.append(
                    {
                        "Dataset": split,
                        "Approach": approach,
                        "Model": approach,
                        "Balancing": balance,
                        **metrics,
                    }
                )
    pd.DataFrame(chosen).to_csv(result / "selected_graphs.csv", index=False)
    pd.DataFrame(rows).to_csv(result / "vital_graph_results.csv", index=False)


def controlled_runs(
    schema,
    topologies,
    patients,
    loaders,
    preprocessor,
    seeds,
    device,
    result,
    models,
    figures,
    only=None,
):
    """Train weighted V4 models while varying the adjacency mask.

    For a complete run, select the topology and lock thresholds on validation before
    scoring the selected graph and prespecified controls on test data.

    Args:
        schema (tuple): Tuple of ordered features, vital-node indices, and context
            indices.
        topologies (dict[str, torch.Tensor]): Mapping from topology names to adjacency
            masks.
        patients (dict): Mapping from split names to transformed patient sequences.
        loaders (dict[str, DataLoader]): Ordered evaluation loaders for the splits
            required by this run.
        preprocessor (Pipeline): Fitted transformer for the model inputs.
        seeds (Sequence[int]): Training seeds to run for each topology.
        device (torch.device): PyTorch device for training and inference.
        result (Path): New directory for topology configuration, scores, and validation
            locks.
        models (Path): New directory for checkpoints and the preprocessor.
        figures (Path): Directory for topology comparison figures.
        only (str | None): Optional topology name for a validation-only run.
    """
    result.mkdir()
    models.mkdir()
    inventory = graph_inventory(topologies)
    inventory.to_csv(result / "graph_inventory.csv", index=False)
    savable_masks = {name: mask.int().tolist() for name, mask in topologies.items()}
    for name, mask in savable_masks.items():
        pd.DataFrame(mask, index=VITAL_SIGNS, columns=VITAL_SIGNS).to_csv(
            result / f"{name}_adjacency.csv"
        )
    write_json(
        result / "run_config.json",
        {
            "model": "V4 hybrid LSTM-GAT",
            "balancing": TOPOLOGY_BALANCING,
            "features": schema[0],
            "vitals": VITAL_SIGNS,
            "context": [schema[0][index] for index in schema[2]],
            "split_manifest_sha256": split_hashes(),
            "training_seeds": seeds,
            "random_graph_seed": GRAPH_SEED,
            "adjacency": savable_masks,
            "validation_only_topology": only,
            "batch_size": BATCH_SIZE,
            "hidden_size": HIDDEN_SIZE,
            "attention_heads": HEADS,
            "max_epochs": EPOCHS,
            "patience": PATIENCE,
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "gradient_clip": 1.0,
            "positive_weight": positive_weight(patients["Train"]),
            "preprocessing": "Median imputation and StandardScaler fit on Hospital A training",
            "device": str(device),
            "torch_version": str(torch.__version__),
            "selection": SELECTION_RULE,
        },
    )
    save_ml_model(preprocessor, models / "preprocessor.joblib")
    rows = []
    for topology, mask in topologies.items():
        if only and topology != only:
            continue
        for seed in seeds:

            def factory():
                """Build V4 with the current topology mask.

                Returns:
                    VitalGraphModel: Untrained graph model with vital history and
                        patient context enabled.
                """
                return graph_model(schema, mask, context=True)

            stem = f"{topology}_seed{seed}"
            model, history = train_model(
                factory,
                patients["Train"],
                loaders["Validation"],
                TOPOLOGY_BALANCING,
                seed,
                device,
                label=stem,
            )
            torch.save(cpu_state(model), models / f"{stem}.pt")
            history.to_csv(result / f"{stem}_history.csv", index=False)
            row = {
                "Model": "V4",
                "Topology": topology,
                "Graph": TOPOLOGY_LABELS[topology],
                "Balancing": TOPOLOGY_BALANCING,
                "Features": "V4 original (34 features)",
                "Dataset": "Validation",
                "Seed": seed,
                "Best Epoch": int(history["Validation AUPRC"].idxmax()) + 1,
                **score(model, loaders["Validation"], device),
            }
            pd.DataFrame([row]).to_csv(result / f"{stem}_validation.csv", index=False)
            rows.append(row)

    validation = pd.DataFrame(rows)
    validation.to_csv(result / "validation_per_seed.csv", index=False)
    if only:
        print("Single-topology run completed on Hospital A validation.", flush=True)
        return
    summary, lock = lock_topologies(validation, inventory, seeds)
    write_json(result / "locked_selection.json", lock)
    summary.to_csv(result / "validation_summary.csv", index=False)
    by_seed = validation.pivot(index="Seed", columns="Topology", values="AUPRC")
    pd.DataFrame(
        {
            "k2 minus random": by_seed["k2"] - by_seed["random"],
            "k2 minus self-loops": by_seed["k2"] - by_seed["self_loop"],
        }
    ).to_csv(result / "paired_validation_deltas.csv")
    for run in lock["locked_runs"]:
        topology, seed = run["Topology"], run["Seed"]
        state = torch.load(
            models / f"{topology}_seed{seed}.pt", map_location="cpu", weights_only=True
        )
        model = load_graph_state(graph_model(schema, topologies[topology], context=True), state).to(
            device
        )
        for split in ("Internal", "External"):
            rows.append(
                {
                    "Model": "V4",
                    "Balancing": TOPOLOGY_BALANCING,
                    "Features": "V4 original (34 features)",
                    "Graph": TOPOLOGY_LABELS[topology],
                    "Dataset": split,
                    **run,
                    **score(model, loaders[split], device, run["Threshold"]),
                }
            )
    table = pd.DataFrame(rows)
    winner = lock["selected_topology"]
    table["Selection Metric"] = f"Mean validation AUPRC ({len(seeds)} seeds)"
    table["Role"] = np.where(
        table["Topology"].eq(winner), "Validation-selected", "Prespecified comparison"
    )
    table.to_csv(result / "topology_results_per_seed.csv", index=False)
    aggregate = summarize_topologies(table, inventory)
    aggregate.to_csv(result / "topology_results_summary.csv", index=False)
    plot_topologies(summary, aggregate, winner, figures)


def replay(result, figures, schema, topologies, directories, device, experiment):
    """Verify historical and controlled graph artifacts against the local inputs.

    Args:
        result (Path): Directory for archived tables and any checkpoint replay
            measurements.
        figures (Path): Directory for regenerated topology comparison figures.
        schema (tuple): Tuple of ordered features, vital-node indices, and context
            indices.
        topologies (dict[str, torch.Tensor]): Locally reconstructed adjacency masks.
        directories (dict[str, Path]): Processed patient directories by split.
        device (torch.device): PyTorch device for controlled checkpoint inference.
        experiment (str): Which archived study to replay, either "all", "historical", or
            "topology".

    Raises:
        ValueError: If the local schema, graph masks, split hashes, validation
            selection, or replay scores differ from their required references.
    """
    if experiment != "topology":
        for name in (
            "vital_graph_results",
            "selected_graphs",
            "vital_correlation_matrix",
            "vital_graph_adjacency",
        ):
            copy2(require(HISTORICAL / f"{name}.csv"), result)
        selected = read_table(HISTORICAL, "selected_graphs").set_index("Balancing")[
            "Selected Graph"
        ]
        for balance, graph in selected.items():
            for approach in ("V1", "V2", "V3", "V4", "V5"):
                topology = {
                    "V1": None,
                    "V2": "full",
                    "V3": "k2",
                    "V4": "full" if graph == "V2" else "k2",
                    "V5": "full" if graph == "V2" else "k2",
                }[approach]
                model = graph_model(
                    schema,
                    topologies.get(topology),
                    context=approach == "V4",
                    history=approach != "V5",
                )
                stem = f"{approach}_{balance.lower().replace(' ', '_')}"
                state = torch.load(
                    require(HISTORICAL / f"{stem}_model.pt"), map_location="cpu", weights_only=True
                )
                load_graph_state(model, state)
        print("Verified all 20 balancing-specific V1–V5 checkpoint schemas.", flush=True)
    if experiment == "historical":
        return
    archived_config = json.loads(require(CONTROLLED / "run_config.json").read_text())
    if (
        archived_config["features"] != schema[0]
        or archived_config["vitals"] != VITAL_SIGNS
        or archived_config["split_manifest_sha256"] != split_hashes()
        or archived_config["adjacency"]
        != {name: mask.int().tolist() for name, mask in topologies.items()}
    ):
        raise ValueError("Local features, patient splits or graph masks differ from the archive.")
    validation = read_table(CONTROLLED, "validation_per_seed")
    inventory = read_table(CONTROLLED, "graph_inventory")
    summary, lock = lock_topologies(validation, inventory, GRAPH_TRAINING_SEEDS)
    archived = json.loads(require(CONTROLLED / "locked_selection.json").read_text())
    if (lock["selected_topology"], lock["test_topologies"]) != (
        archived["selected_topology"],
        archived["test_topologies"],
    ):
        raise ValueError("Validation topology selection differs from the notebook.")
    ref_lock = pd.DataFrame(archived["locked_runs"])
    pd.testing.assert_frame_equal(pd.DataFrame(lock["locked_runs"]), ref_lock, check_exact=False)
    for name, mask in topologies.items():
        for seed in GRAPH_TRAINING_SEEDS:
            state = torch.load(
                require(CONTROLLED / f"{name}_seed{seed}.pt"), map_location="cpu", weights_only=True
            )
            load_graph_state(graph_model(schema, mask, context=True), state)

    output = result / "topologies"
    output.mkdir()
    for path in CONTROLLED.glob("*.csv"):
        copy2(path, output)
    for name in ("locked_selection.json", "run_config.json"):
        copy2(CONTROLLED / name, output)
    winner = lock["selected_topology"]
    seed = GRAPH_TRAINING_SEEDS[0]
    state = torch.load(
        CONTROLLED / f"{winner}_seed{seed}.pt", map_location="cpu", weights_only=True
    )
    model = load_graph_state(graph_model(schema, topologies[winner], context=True), state).to(
        device
    )
    archived_preprocessor = joblib.load(require(CONTROLLED / "preprocessor.joblib"))
    scores = []
    all_scores = read_table(CONTROLLED, "topology_results_per_seed")
    for split in ("Validation", "Internal", "External"):
        patients = load_sequences(directories[split], schema[0])
        loader = sequence_loader(transform_sequences(patients, archived_preprocessor))
        ref = all_scores.loc[
            (all_scores["Topology"] == winner)
            & (all_scores["Seed"] == seed)
            & (all_scores["Dataset"] == split)
        ].iloc[0]
        fresh = score(model, loader, device, ref["Threshold"])
        if abs(fresh["AUPRC"] - ref["AUPRC"]) > 0.0001:
            raise ValueError(f"{split} replay AUPRC differs from the saved checkpoint result.")
        scores.append(
            {
                "Dataset": split,
                "Topology": winner,
                "Seed": seed,
                **fresh,
                "Archived AUPRC": ref["AUPRC"],
            }
        )
    pd.DataFrame(scores).to_csv(output / "checkpoint_replay.csv", index=False)
    plot_topologies(
        summary, read_table(CONTROLLED, "topology_results_summary"), winner, figures, archived=True
    )


def main():
    """Train or replay the historical graph models and controlled topology study."""
    p = parser(__doc__, training=True)
    p.add_argument("--experiment", choices=("all", "historical", "topology"), default="all")
    p.add_argument(
        "--seed",
        action="append",
        type=int,
        help="Topology training seed, repeat to select several.",
    )
    p.add_argument(
        "--balancing",
        action="append",
        choices=HISTORICAL_BALANCING,
        help="Limit the historical V1–V5 runs.",
    )
    p.add_argument(
        "--topology",
        choices=tuple(TOPOLOGY_LABELS),
        help="Train one controlled mask and report Hospital A validation only.",
    )
    args = p.parse_args()
    if args.topology and args.experiment != "topology":
        p.error("--topology requires --experiment topology.")
    if args.balancing and args.experiment == "topology":
        p.error("--balancing applies to historical V1–V5 only.")
    if args.seed and args.experiment == "historical":
        p.error("--seed applies to the controlled topology study only.")
    if args.replay and (args.seed or args.balancing or args.topology):
        p.error("--replay uses the saved notebook configurations.")
    seeds = tuple(dict.fromkeys(args.seed or GRAPH_TRAINING_SEEDS))
    directories = split_directories()
    first = next(iter(sorted(directories["Train"].glob("*.csv.gz"))))
    schema = graph_schema(pd.read_csv(first, nrows=0).columns)
    raw_train = load_sequences(directories["Train"], schema[0])
    correlations = training_correlations(raw_train, schema[0])
    masks = build_topologies(correlations)
    device = device_for_run(args.device)
    topology_device = device_for_run(args.device, allow_mps=True)
    result, figures, models = output_dirs(run_id(args), "vital_graphs", models=not args.replay)
    if args.experiment != "historical":
        plot_graph_control(masks, figures)
    write_json(
        result / "source.json",
        {
            "source": "notebook" if args.replay else "python",
            "split_manifest_sha256": split_hashes(),
        },
    )
    if args.replay:
        del raw_train
        replay(result, figures, schema, masks, directories, topology_device, args.experiment)
        return
    correlations.to_csv(result / "vital_correlation_matrix.csv")
    pd.DataFrame(masks["k2"].int().numpy(), index=VITAL_SIGNS, columns=VITAL_SIGNS).to_csv(
        result / "vital_graph_adjacency.csv"
    )
    preprocessor = fit_preprocessor(raw_train)
    save_ml_model(preprocessor, models / "preprocessor.joblib")
    patients = {"Train": transform_sequences(raw_train, preprocessor)}
    del raw_train
    for name, directory in directories.items():
        if name == "Validation" or (name != "Train" and not args.topology):
            patients[name] = transform_sequences(load_sequences(directory, schema[0]), preprocessor)
    loaders = {name: sequence_loader(data) for name, data in patients.items() if name != "Train"}
    if args.experiment in ("all", "historical"):
        historical_runs(
            schema,
            masks,
            patients,
            loaders,
            preprocessor,
            device,
            result,
            models,
            args.balancing or HISTORICAL_BALANCING,
        )
    if args.experiment in ("all", "topology"):
        controlled_runs(
            schema,
            masks,
            patients,
            loaders,
            preprocessor,
            seeds,
            topology_device,
            result / "topologies",
            models / "topologies",
            figures,
            only=args.topology,
        )


if __name__ == "__main__":
    main()
