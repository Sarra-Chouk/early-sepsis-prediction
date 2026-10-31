"""Official reference utility, with a validated in-memory cohort interface."""
import numpy as np
from src.evaluation._official.evaluate_sepsis_score import compute_prediction_utility
from src.evaluation.metrics import validate_binary


def sepsis_utility(cohort_labels, cohort_predictions):
    """Unshifted official hourly labels, one full chronological vector per patient.

    Uses official default parameters and cohort normalization (not patient means).
    A zero normalization denominator is undefined and represented by None.
    """
    if len(cohort_labels) != len(cohort_predictions) or not len(cohort_labels):
        raise ValueError("Supply matching nonempty patient cohorts")
    observed = best = inaction = 0.0
    for labels, predictions in zip(cohort_labels, cohort_predictions):
        y, p = validate_binary(labels), validate_binary(predictions)
        if y.shape != p.shape:
            raise ValueError("Hourly predictions must match labels")
        optimum = np.zeros(len(y), dtype=int)
        if y.any():
            onset = np.argmax(y) + 6
            optimum[max(0, onset - 12):min(onset + 4, len(y))] = 1
        observed += float(compute_prediction_utility(y, p))
        best += float(compute_prediction_utility(y, optimum))
        inaction += float(compute_prediction_utility(y, np.zeros(len(y))))
    return {"utility_observed": observed, "utility_best": best, "utility_inaction": inaction,
            "physionet_utility": (observed - inaction) / (best - inaction) if best != inaction else None}
