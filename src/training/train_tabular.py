"""Fit tabular preprocessing, balancing, and classification on training hours."""

from src.features.model_inputs import TARGET
from src.models.tabular import tabular_model


def fit_tabular(training, columns, model_name, balancing, seed):
    """Fit the requested tabular baseline using training hours only.

    Args:
        training (pd.DataFrame): Hourly training table containing the feature and sepsis
            label columns.
        columns (list[str]): Ordered feature names to pass to the estimator.
        model_name (str): Baseline estimator name.
        balancing (str): Training balancing method.
        seed (int): Random seed for the estimator and any resampling.

    Returns:
        Pipeline | DummyClassifier: Fitted estimator with its training preprocessing and
            balancing steps.
    """
    labels = training[TARGET].astype(int)
    class_ratio = (labels == 0).sum() / max((labels == 1).sum(), 1)
    model = tabular_model(model_name, columns, balancing, seed, class_ratio)
    print(f"Fitting {model_name} | {balancing} | {len(columns)} features | seed {seed}", flush=True)
    return model.fit(training[columns], labels)
