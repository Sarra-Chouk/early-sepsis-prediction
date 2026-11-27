"""Run notebook 04 tabular and recurrent baselines."""

import pandas as pd

from src.evaluation.metrics import evaluate, get_threshold, validation_selected_results
from src.experiments import (
    output_dirs,
    parser,
    read_table,
    run_id,
    split_directories,
    split_hashes,
    write_json,
)
from src.features.model_inputs import (
    TARGET,
    feature_sets,
    history_features_fast,
    load_table,
    table_sequences,
)
from src.models.tabular import TABULAR_BALANCING, TABULAR_MODELS
from src.training.train_tabular import fit_tabular
from src.utils.artifacts import save_ml_model
from src.utils.config import RESULTS_DIR, SEED

RECURRENT_MODELS = {"GRU": "C1", "LSTM": "C2"}
BASELINE_DIR = RESULTS_DIR / "baselines"


def selected_baselines(scores, seed):
    """Report each baseline's validation-selected configuration on all splits.

    Args:
        scores (pd.DataFrame): Per-split scores for baseline models, approaches, and
            balancing methods.
        seed (int): Training seed recorded in the run label.

    Returns:
        pd.DataFrame: DataFrame with one selected configuration per model and its
            available split rows.
    """
    selected = validation_selected_results(scores, ["Model"], ["Approach", "Balancing"])
    selected["Run"] = f"Single run (seed {seed})"
    selected["Selection Metric"] = "Hospital A validation AUPRC"
    return selected.rename(columns={"Approach": "Features"})


def tabular_runs(args, datasets, columns, models):
    """Fit and evaluate the requested tabular baseline configurations.

    Args:
        args (argparse.Namespace): Parsed model, feature-set, balancing, and seed
            options.
        datasets (dict[str, pd.DataFrame]): Mapping from split names to hourly tables
            with labels and patient IDs.
        columns (dict[str, list[str]]): Mapping from feature-set names to ordered input
            columns.
        models (Path): Directory in which to save fitted model artifacts.

    Returns:
        list[dict]: Evaluation records for the requested configurations on validation
            and both test splits.
    """
    rows = []
    lengths = {
        name: frame.groupby("PatientID", sort=False).size().to_numpy()
        for name, frame in datasets.items()
    }
    names = args.model or (*TABULAR_MODELS, "Always Negative")
    for approach in ("A1", "A2", "B1", "B2", "Baseline"):
        if args.approach and approach not in args.approach:
            continue
        features = columns["A1" if approach == "Baseline" else approach]
        for name in names:
            if (approach == "Baseline") != (name == "Always Negative") or name in RECURRENT_MODELS:
                continue
            balances = ("No Balancing",) if name == "Always Negative" else TABULAR_BALANCING
            for balancing in balances:
                if args.balancing and balancing not in args.balancing:
                    continue
                model = fit_tabular(datasets["Train"], features, name, balancing, args.seed)
                stem = f"{approach}_{name}_{balancing}".replace(" ", "_").lower()
                save_ml_model(model, models / f"{stem}.joblib")
                threshold = 0.5
                for split in ("Validation", "Internal", "External"):
                    df = datasets[split]
                    y = df[TARGET].to_numpy()
                    probabilities = model.predict_proba(df[features])[:, 1]
                    if split == "Validation" and name != "Always Negative":
                        threshold = get_threshold(y, probabilities)
                    rows.append(
                        {
                            "Dataset": split,
                            "Approach": approach,
                            "Model": name,
                            "Balancing": balancing,
                            "Threshold": threshold,
                            **evaluate(y, probabilities, threshold, lengths[split]),
                        }
                    )
    return rows


def recurrent_runs(args, datasets, columns, result, models):
    """Train and score the requested GRU and LSTM configurations.

    Args:
        args (argparse.Namespace): Parsed model, approach, balancing, device, and seed
            options.
        datasets (dict[str, pd.DataFrame]): Mapping from split names to patient-ordered
            hourly tables.
        columns (dict[str, list[str]]): Feature-set mapping containing the ordered A2
            columns.
        result (Path): Directory for training-history CSVs.
        models (Path): Directory for the train-fitted preprocessor and model
            checkpoints.

    Returns:
        list[dict]: Evaluation records for the requested configurations, or an empty
            list if none match.
    """
    import torch

    from src.models.recurrent import SepsisModel
    from src.training.train_neural import (
        NEURAL_BALANCING,
        device_for_run,
        fit_preprocessor,
        predict,
        sequence_loader,
        train_model,
        transform_sequences,
    )

    combinations = [
        (name, approach, balance)
        for name, approach in RECURRENT_MODELS.items()
        for balance in NEURAL_BALANCING
        if (not args.model or name in args.model)
        and (not args.approach or approach in args.approach)
        and (not args.balancing or balance in args.balancing)
    ]
    if not combinations:
        return []
    features = columns["A2"]
    raw = {name: table_sequences(frame, features) for name, frame in datasets.items()}
    preprocessor = fit_preprocessor(raw["Train"])
    save_ml_model(preprocessor, models / "recurrent_preprocessor.joblib")
    patients = {name: transform_sequences(data, preprocessor) for name, data in raw.items()}
    loaders = {name: sequence_loader(data) for name, data in patients.items() if name != "Train"}
    device = device_for_run(args.device)
    rows = []
    for name, approach, balance in combinations:
        model, history = train_model(
            lambda: SepsisModel(name, len(features)),
            patients["Train"],
            loaders["Validation"],
            balance,
            args.seed,
            device,
            label=f"{name} | {balance}",
        )
        stem = f"{name}_{balance}".replace(" ", "_").lower()
        history.to_csv(result / f"{stem}_training_history.csv", index=False)
        torch.save(
            {
                "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
                "features": features,
                "model": name,
                "seed": args.seed,
                "balancing": balance,
                "hidden_size": 64,
                "split_manifest_sha256": split_hashes(),
            },
            models / f"{stem}.pt",
        )
        for split, loader in loaders.items():
            y, probabilities = predict(model, loader, device)
            if split == "Validation":
                threshold = get_threshold(y, probabilities)
            rows.append(
                {
                    "Dataset": split,
                    "Approach": approach,
                    "Model": name,
                    "Balancing": balance,
                    "Threshold": threshold,
                    **evaluate(y, probabilities, threshold, [len(y) for _, y in loader.dataset]),
                }
            )
    return rows


def main():
    """Run or replay the baseline experiments from command-line options."""
    p = parser(__doc__, training=True)
    p.add_argument(
        "--model", choices=(*TABULAR_MODELS, "Always Negative", *RECURRENT_MODELS), action="append"
    )
    p.add_argument(
        "--approach", choices=("A1", "A2", "B1", "B2", "C1", "C2", "Baseline"), action="append"
    )
    p.add_argument(
        "--balancing",
        choices=(*TABULAR_BALANCING, "Weighted Loss", "Patient Oversampling"),
        action="append",
    )
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    if args.replay and (args.model or args.approach or args.balancing or args.seed != SEED):
        p.error("--replay uses the full archived run at seed 42.")
    if args.replay:
        scores = read_table(BASELINE_DIR, "baseline_results")
        result, _, _ = output_dirs(run_id(args), "baselines")
        write_json(result / "run_config.json", {"source": "notebook", "seed": SEED})
    else:
        datasets = {}
        for name, directory in split_directories().items():
            print(f"Loading {name}", flush=True)
            datasets[name] = load_table(directory)
        columns = feature_sets(datasets["Train"])
        if (not args.model or any(name in TABULAR_MODELS for name in args.model)) and (
            not args.approach or {"B1", "B2"}.intersection(args.approach)
        ):
            for name, frame in datasets.items():
                datasets[name] = pd.concat(
                    [frame, history_features_fast(frame, columns["A1"][:-6])], axis=1
                )
        result, _, models = output_dirs(run_id(args), "baselines", models=True)
        write_json(
            result / "run_config.json",
            {
                "source": "python",
                "seed": args.seed,
                "feature_sets": columns,
                "models": args.model,
                "approaches": args.approach,
                "balancing": args.balancing,
                "split_manifest_sha256": split_hashes(),
            },
        )
        rows = tabular_runs(args, datasets, columns, models)
        rows.extend(recurrent_runs(args, datasets, columns, result, models))
        if not rows:
            p.error("No notebook baseline matches those options.")
        scores = pd.DataFrame(rows)
    scores.to_csv(result / "baseline_results.csv", index=False)
    selected_baselines(scores, args.seed).to_csv(
        result / "validation_selected_baselines.csv", index=False
    )
    print(f"Scored {len(scores)} rows.", flush=True)


if __name__ == "__main__":
    main()
