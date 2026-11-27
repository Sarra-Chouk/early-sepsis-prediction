"""Notebook 04 model specifications, also used by notebook 06."""

from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.pipeline import make_pipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

TABULAR_MODELS = ("Logistic Regression", "Random Forest", "XGBoost")
TABULAR_BALANCING = ("No Balancing", "Class Weight", "Random Oversampling", "SMOTENC")


def tabular_model(name, features, balancing, seed, class_ratio):
    """Construct a notebook baseline with its preprocessing and balancing.

    Args:
        name (str): Baseline estimator name, including "Always Negative" for the dummy
            baseline.
        features (list[str]): Ordered input names used to identify categorical columns
            for SMOTENC.
        balancing (str): Requested balancing method from TABULAR_BALANCING.
        seed (int): Random seed for supported estimators and resamplers.
        class_ratio (float): Negative-to-positive training label ratio used for weighted
            XGBoost.

    Returns:
        Pipeline | DummyClassifier: Unfitted imbalanced-learn pipeline, or the dummy
            classifier for "Always Negative".

    Raises:
        ValueError: If the estimator name is unknown.
    """
    steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
    if balancing == "Random Oversampling":
        steps.append(RandomOverSampler(sampling_strategy=0.25, random_state=seed))
    elif balancing == "SMOTENC":
        categorical = [
            i
            for i, col in enumerate(features)
            if col in ("Gender", "Unit1", "Unit2") or col.endswith("_observed")
        ]
        steps.append(
            SMOTENC(
                categorical_features=categorical,
                sampling_strategy=0.25,
                k_neighbors=3,
                random_state=seed,
            )
        )

    weighted = balancing == "Class Weight"
    class_weight = "balanced" if weighted else None
    if name == "Logistic Regression":
        steps.append(StandardScaler())
        model = LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=seed)
    elif name == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=100, max_depth=12, class_weight=class_weight, random_state=seed, n_jobs=-1
        )
    elif name == "XGBoost":
        from xgboost import XGBClassifier

        model = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            scale_pos_weight=class_ratio if weighted else 1,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        )
    elif name == "Always Negative":
        return DummyClassifier(strategy="constant", constant=0)
    else:
        raise ValueError(f"Unknown tabular model {name!r}.")
    return make_pipeline(*steps, model)
