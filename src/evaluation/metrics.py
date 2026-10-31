"""Binary hourly metrics and explicitly defined operational endpoints."""
import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
                             recall_score, f1_score, brier_score_loss)
from src.utils.config import EvaluationConfig


def validate_binary(values):
    result = np.asarray(values)
    if result.ndim != 1 or not len(result) or not np.isin(result, [0, 1]).all():
        raise ValueError("Expected a nonempty binary vector")
    return result.astype(int)


def binary_metrics(labels, probabilities, config=EvaluationConfig()):
    y = validate_binary(labels)
    p = np.asarray(probabilities, dtype=float)
    if p.shape != y.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must align and lie in [0, 1]")
    predicted = p >= config.threshold
    negative = y == 0
    return {
        "pr_auc_ap": float(average_precision_score(y, p)) if y.any() else None,
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "false_positive_rate": float(predicted[negative].mean()) if negative.any() else None,
        "brier_score": float(brier_score_loss(y, p)),
        "n_observations": len(y), "n_positive": int(y.sum()), "threshold": config.threshold,
    }


def alert_episodes(hours, alarms, refractory_hours=0):
    """Rising-edge episodes; a gap >1 hour ends an episode; optional suppression."""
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


def false_alerts_per_patient_day(records, config=EvaluationConfig()):
    """records: one dict per patient with explicit exposure_hours and ever_septic.

    Rate = episodes in never-septic patients / their total observed patient-days.
    Exposure is supplied explicitly; missing hourly rows never imply exposure.
    """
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
        starts = alert_episodes(record["hours"], record["alarms"], config.refractory_hours)
        if not record["ever_septic"]:
            exposure += hours
            episodes += len(starts)
    return {"false_alert_episodes": episodes, "negative_patient_days": exposure / 24,
            "false_alerts_per_patient_day": episodes / (exposure / 24) if exposure else None}


def detection_lead_time(hours, alarms, onset_hour, config=EvaluationConfig()):
    """First episode within [onset-window, onset]; onset must be supplied explicitly.

    Returns hours of warning, or None for a missed case. Nonseptic patients are
    excluded by the caller; this function does not infer onset from shifted labels.
    """
    if config.lead_window_hours is None:
        raise ValueError("Choose a clinical lead window explicitly")
    if not np.isfinite(onset_hour) or onset_hour < 0:
        raise ValueError("Onset must be a nonnegative elapsed hour")
    starts = alert_episodes(hours, alarms, config.refractory_hours)
    eligible = [t for t in starts if onset_hour - config.lead_window_hours <= t <= onset_hour]
    return float(onset_hour - min(eligible)) if eligible else None
