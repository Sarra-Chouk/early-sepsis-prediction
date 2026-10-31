"""Fit caller-selected preprocessing on training patients only."""
from sklearn.base import clone


def fit_preprocessor(transformer, X, patient_ids, split, y=None):
    """Clone and fit a sklearn transformation using exactly the training patients.

    X may contain multiple hourly rows per patient. Validation and test patients
    are forbidden during fitting because their statistics would leak into the
    experiment. The returned dictionary contains the fitted transformation and
    the split it belongs to. The original transformer is left untouched.
    """
    if len(X) != len(patient_ids) or not len(X):
        raise ValueError("Supply matching nonempty rows and patient IDs")
    if set(patient_ids) != set(split["train"]):
        raise ValueError("Fit requires exactly the training patient universe")
    fitted = clone(transformer)
    fitted.fit(X, y)
    return {"transformer": fitted, "split_id": split["split_id"]}


def transform_data(preprocessor, X, patient_ids, split):
    """Apply frozen training transformations without learning from held-out data.

    The supplied split must match the fit-time split. Unknown patients or
    inconsistent row counts are rejected. This function never calls fit.
    """
    if preprocessor is None:
        raise RuntimeError("Fit on training data first")
    if preprocessor["split_id"] != split["split_id"]:
        raise ValueError("Preprocessing belongs to a different split")
    known = set(split["train"] + split["validation"] + split["test"])
    if len(X) != len(patient_ids) or not set(patient_ids) <= known:
        raise ValueError("Unknown patients or inconsistent row count")
    return preprocessor["transformer"].transform(X)
