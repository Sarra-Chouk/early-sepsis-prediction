"""Binary hourly metrics and explicitly defined operational endpoints."""
import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
                             recall_score, f1_score, brier_score_loss)
from src.utils.config import evaluation_config


def validate_binary(values):
    """Convert a nonempty one-dimensional vector of 0/1 labels to integer values.

    Invalid labels and empty arrays raise ValueError instead of silently
    producing misleading scores. The same validation applies to binary alarms.
    """
    result = np.asarray(values)
    if result.ndim != 1 or not len(result) or not np.isin(result, [0, 1]).all():
        raise ValueError("Expected a nonempty binary vector")
    return result.astype(int)


def binary_metrics(labels, probabilities, config=None):
    """Calculate pooled hourly binary metrics from original labels and probabilities.

    Class 1 means sepsis. A probability at or above the configured threshold is
    positive. PR-AUC uses average precision, not trapezoidal PR integration.
    Undefined AUROC, AP and FPR return None; zero-division precision, recall and
    F1 return zero. Results include positive counts and the applied threshold.
    """
    if config is None:
        config = evaluation_config()
    else:
        config = evaluation_config(**config)
    y = validate_binary(labels)
    p = np.asarray(probabilities, dtype=float)
    if p.shape != y.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must align and lie in [0, 1]")
    predicted = p >= config["threshold"]
    negative = y == 0
    return {
        "pr_auc_ap": float(average_precision_score(y, p)) if y.any() else None,
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "false_positive_rate": float(predicted[negative].mean()) if negative.any() else None,
        "brier_score": float(brier_score_loss(y, p)),
        "n_observations": len(y), "n_positive": int(y.sum()), "threshold": config["threshold"],
    }


def alert_episodes(hours, alarms, refractory_hours=0):
    """Find the start hour of each positive-alarm episode in chronological order.

    Consecutive positive hourly alarms count once. A negative observation or
    gap greater than one hour ends an episode. A new start at or within the
    refractory period after an accepted start is suppressed, not delayed.
    """
    a = validate_binary(alarms)
    t = np.asarray(hours, dtype=float)
    if t.shape != a.shape or not np.isfinite(t).all() or (t < 0).any() or (np.diff(t) <= 0).any():
        raise ValueError("Hours must be finite, nonnegative and strictly increasing")
    if not np.isfinite(refractory_hours) or refractory_hours < 0:
        raise ValueError("Invalid refractory period")
    starts, previous, previous_hour = [], False, -np.inf
    for hour, alarm in zip(t, a):
        rising = alarm and (not previous or hour - previous_hour > 1)
        if rising and (not starts or hour - starts[-1] > refractory_hours):
            starts.append(float(hour))
        previous, previous_hour = bool(alarm), hour
    return starts


def false_alerts_per_patient_day(records, config=None):
    """records: one dict per patient with explicit exposure_hours and ever_septic.

    Rate = episodes in never-septic patients / their total observed patient-days.
    Exposure is supplied explicitly; missing hourly rows never imply exposure.
    """
    if config is None:
        config = evaluation_config()
    else:
        config = evaluation_config(**config)
    episodes, exposure = 0, 0.0
    seen = set()
    for record in records:
        pid = record["patient_id"]
        if pid in seen:
            raise ValueError("Duplicate patient record")
        seen.add(pid)
        if type(record["ever_septic"]) is not bool:
            raise ValueError("ever_septic must be an explicit boolean")
        hours = float(record["exposure_hours"])
        if not np.isfinite(hours) or hours <= 0:
            raise ValueError("Exposure must be positive hours")
        starts = alert_episodes(record["hours"], record["alarms"], config["refractory_hours"])
        if not record["ever_septic"]:
            exposure += hours
            episodes += len(starts)
    return {"false_alert_episodes": episodes, "negative_patient_days": exposure / 24,
            "false_alerts_per_patient_day": episodes / (exposure / 24) if exposure else None}


def detection_lead_time(hours, alarms, onset_hour, config=None):
    """First episode within [onset-window, onset]; onset must be supplied explicitly.

    Returns hours of warning, or None for a missed case. Nonseptic patients are
    excluded by the caller; this function does not infer onset from shifted labels.
    """
    if config is None:
        config = evaluation_config()
    else:
        config = evaluation_config(**config)
    if config["lead_window_hours"] is None:
        raise ValueError("Choose a clinical lead window explicitly")
    if not np.isfinite(onset_hour) or onset_hour < 0:
        raise ValueError("Onset must be a nonnegative elapsed hour")
    starts = alert_episodes(hours, alarms, config["refractory_hours"])
    for start in starts:
        if onset_hour - config["lead_window_hours"] <= start <= onset_hour:
            return float(onset_hour - start)
    return None
