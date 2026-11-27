"""Hourly alarm policies and patient-level notification scoring."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve

from src.evaluation.physionet_utility import clinical_utility as timeline_utility


def clinical_utility(patients, alarm_key):
    """Calculate normalized clinical utility for emitted alarms.

    Args:
        patients (list[dict]): Patient dictionaries containing hourly "y" labels and
            alarms.
        alarm_key (str): Key for each patient's binary alarm array.

    Returns:
        float: PhysioNet utility over the combined timelines, or NaN when the ideal and
            inaction scores coincide.
    """
    y = np.concatenate([p["y"] for p in patients])
    alarms = np.concatenate([p[alarm_key] for p in patients])
    return timeline_utility(y, alarms, [len(p["y"]) for p in patients])


def threshold_for_sensitivity(patients, target=0.80, risk_key="risk_v4"):
    """Find the highest ROC threshold meeting the hourly sensitivity target.

    Args:
        patients (list[dict]): Patient dictionaries containing hourly labels and risk
            scores.
        target (float): Minimum sensitivity as a fraction.
        risk_key (str): Key for each patient's hourly risk array.

    Returns:
        float: Score threshold on the validation ROC curve.
    """
    y = np.concatenate([p["y"] for p in patients])
    r = np.concatenate([p[risk_key] for p in patients])
    fpr, tpr, thr = roc_curve(y, r)
    return thr[np.flatnonzero(tpr >= target)[0]]


def apply_threshold(patients, threshold, risk_key="risk_v4", alarm_key="alarm"):
    """Write a binary alarm flag for each hour meeting the threshold.

    Args:
        patients (list[dict]): Patient dictionaries updated in place at alarm_key.
        threshold (float): Inclusive minimum risk for an alarm.
        risk_key (str): Key for the hourly risk array.
        alarm_key (str): Key under which to store the binary alarm array.
    """
    for p in patients:
        p[alarm_key] = (p[risk_key] >= threshold).astype(int)


def silence_one(risk, threshold, silence_hours=3):
    """Generate threshold alarms with a quiet period after each alert.

    Args:
        risk (np.ndarray): Hourly risk scores in chronological order.
        threshold (float): Inclusive minimum risk for an alert.
        silence_hours (int): Number of following hourly positions to suppress.

    Returns:
        np.ndarray: Integer array with a 1 at each emitted alert and a 0 elsewhere.
    """
    alerts = np.zeros(len(risk), dtype=int)
    quiet_until = -1
    for i in np.flatnonzero(risk >= threshold):
        if i > quiet_until:
            alerts[i] = 1
            quiet_until = i + silence_hours
    return alerts


def apply_silencing(patients, threshold, silence_hours=3, risk_key="risk_v4", alarm_key="alarm"):
    """Apply thresholding and silencing to each patient in place.

    Args:
        patients (list[dict]): Patient dictionaries holding risk scores.
        threshold (float): Inclusive minimum risk for an alert.
        silence_hours (int): Number of following hours to suppress after an alert.
        risk_key (str): Key for the hourly risk array.
        alarm_key (str): Key under which to store the emitted alerts.
    """
    for p in patients:
        p[alarm_key] = silence_one(p[risk_key], threshold, silence_hours)


def count_summary(patients, alarm_key="alarm"):
    """Count sepsis detections and qualifying or false alerts.

    For septic stays, the qualifying window spans six hours on either side of the first
    positive label. Earlier alerts are false. For non-septic stays, all alerts are
    false.

    Args:
        patients (list[dict]): Patient dictionaries containing hourly labels and alarms.
        alarm_key (str): Key for each patient's binary alarm array.

    Returns:
        dict[str, int]: Counts of septic, detected, and missed patients and of
            qualifying and false alerts.
    """
    septic = caught = true_alerts = false_alerts = 0
    for p in patients:
        labels, alerts = p["y"].astype(int), p[alarm_key]
        if labels.any():
            septic += 1
            first = np.argmax(labels)
            window = alerts[max(0, first - 6) : first + 7]
            true_alerts += window.sum()
            caught += int(window.any())
            false_alerts += alerts[: max(0, first - 6)].sum()
        else:
            false_alerts += alerts.sum()
    return {
        "Septic patients": septic,
        "Caught": caught,
        "Missed": septic - caught,
        "True alerts": int(true_alerts),
        "False alerts": int(false_alerts),
    }


def alert_summary(patients, alarm_key="alarm"):
    """Calculate the detection percentage and daily false-alert rate.

    Args:
        patients (list[dict]): Patient dictionaries containing hourly labels and alarms.
        alarm_key (str): Key for each patient's binary alarm array.

    Returns:
        dict[str, float]: Percentage of septic patients detected and false alerts per
            patient-day.
    """
    c = count_summary(patients, alarm_key)
    hours = sum(len(p["y"]) for p in patients)
    return {
        "Septic patients caught %": 100 * c["Caught"] / max(c["Septic patients"], 1),
        "False alerts per patient-day": c["False alerts"] / (hours / 24),
    }


def sanity(patients, alarm_key="alarm"):
    """Summarize first qualifying warning times and non-septic alarm exposure.

    Args:
        patients (list[dict]): Patient dictionaries containing hourly labels and alarms,
            including at least one non-septic stay.
        alarm_key (str): Key for each patient's binary alarm array.

    Returns:
        dict[str, float]: Percentage of non-septic stays with any alert and the median
            hours from the first qualifying alert to onset among detected stays.
    """
    clean = clean_alarmed = 0
    lead_times = []
    for p in patients:
        labels, alerts = p["y"].astype(int), p[alarm_key]
        if labels.any():
            first = np.argmax(labels)
            onset = first + 6
            window_start = max(0, first - 6)
            hits = np.flatnonzero(alerts[window_start : onset + 1])
            if len(hits):
                lead_times.append(onset - (window_start + hits[0]))
        else:
            clean += 1
            clean_alarmed += int(alerts.any())
    return {
        "Non-septic patients with any false alarm %": round(100 * clean_alarmed / clean, 1),
        "Median warning before onset (h)": float(np.median(lead_times)),
    }


def evaluate(patients, alarm_key="alarm"):
    """Score an alarm stream against hourly labels and patient timelines.

    Args:
        patients (list[dict]): Patient dictionaries containing hourly "y" labels and
            alarms.
        alarm_key (str): Key for each patient's binary alarm array.

    Returns:
        dict[str, float]: Normalized utility, hourly sensitivity, precision, and hourly
            false positives per patient-day.
    """
    y = np.concatenate([p["y"] for p in patients]).astype(int)
    a = np.concatenate([p[alarm_key] for p in patients]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, a, labels=[0, 1]).ravel()
    return {
        "Utility": clinical_utility(patients, alarm_key),
        "Sensitivity (hourly)": tp / max(tp + fn, 1),
        "Precision": tp / max(tp + fp, 1),
        "FP per patient-day": fp / (len(y) / 24),
    }


def caught_pct(patients, threshold, risk_key="risk_v4"):
    """Calculate septic patient detection with three-hour silencing.

    Args:
        patients (list[dict]): Patient dictionaries containing hourly labels and risk
            scores.
        threshold (float): Inclusive minimum risk for an alert.
        risk_key (str): Key for each patient's hourly risk array.

    Returns:
        float: Percentage of septic patients with an alert in the qualifying window.
    """
    septic = [p for p in patients if p["y"].any()]
    hit = 0
    for p in septic:
        a = silence_one(p[risk_key], threshold)
        first = np.argmax(p["y"])
        hit += int(a[max(0, first - 6) : first + 7].any())
    return 100 * hit / max(len(septic), 1)


def icu_thresholds_for(patients, target, risk_key="risk_v4"):
    """Find the highest qualifying threshold in each ICU group.

    Args:
        patients (list[dict]): Validation patient dictionaries containing ICU groups,
            hourly labels, and risks.
        target (float): Minimum septic patient detection, expressed as a percentage.
        risk_key (str): Key for each patient's hourly risk array.

    Returns:
        dict[str, float]: Mapping from ICU group to threshold. Groups without a
            qualifying threshold use the lowest grid value.
    """
    thr = {}
    for g in icu_types:
        group = [p for p in patients if p["icu"] == g]
        ok = [t for t in grid if caught_pct(group, t, risk_key) >= target]
        thr[g] = max(ok) if ok else grid[0]
    return thr


def apply_group_thresholds(patients, thr_by_icu, risk_key="risk_v4", alarm_key="alarm"):
    """Apply ICU-specific thresholds with three-hour silencing in place.

    Args:
        patients (list[dict]): Patient dictionaries containing ICU group names and risk
            scores.
        thr_by_icu (dict[str, float]): Mapping from ICU group to inclusive alarm
            threshold.
        risk_key (str): Key for each patient's hourly risk array.
        alarm_key (str): Key under which to store the emitted alerts.
    """
    for p in patients:
        p[alarm_key] = silence_one(p[risk_key], thr_by_icu[p["icu"]])


def icu_from_units(row):
    """Derive an ICU group from two unit indicators.

    Args:
        row (Mapping | pd.Series): Mapping or Series with "Unit1" and "Unit2" values.

    Returns:
        str: "Medical" if Unit1 is active, "Surgical" if only Unit2 is active, or
            "Unknown" otherwise.
    """
    if row["Unit1"] == 1:
        return "Medical"
    if row["Unit2"] == 1:
        return "Surgical"
    return "Unknown"


def smooth_risk(patients, window, risk_key="risk_v4"):
    """Store a trailing moving average of each patient's risk scores.

    Args:
        patients (list[dict]): Patient dictionaries that receive a new smoothed risk
            array.
        window (int): Maximum number of hourly values in the moving average.
        risk_key (str): Key for the original hourly risk array.

    Returns:
        str: Key under which the smoothed scores were stored.
    """
    new_key = f"{risk_key}_smooth{window}"
    for p in patients:
        p[new_key] = pd.Series(p[risk_key]).rolling(window, min_periods=1).mean().to_numpy()
    return new_key


def apply_persistence(patients, threshold, k, risk_key="risk_v4", alarm_key="alarm"):
    """Write alarms once risk reaches the threshold for consecutive hours.

    Args:
        patients (list[dict]): Patient dictionaries updated in place at alarm_key.
        threshold (float): Inclusive risk cutoff for each hour in the run.
        k (int): Minimum number of consecutive qualifying hours.
        risk_key (str): Key for each patient's hourly risk array.
        alarm_key (str): Key under which to store the binary alarm array.
    """
    for p in patients:
        above = (p[risk_key] >= threshold).astype(int)
        run = pd.Series(above).groupby((above == 0).cumsum()).cumsum().to_numpy()
        p[alarm_key] = (run >= k).astype(int)


def tune_for_sensitivity(val, method, alarm_fn, target=0.80):
    """Score a policy at the highest tested threshold meeting the sensitivity target.

    Args:
        val (list[dict]): Validation patient dictionaries with positive labels, updated
            in place with the chosen alarms.
        method (str): Label to include in the result.
        alarm_fn (Callable): Callable that writes "alarm" flags to the patients given a
            threshold.
        target (float): Minimum hourly sensitivity as a fraction that the grid must
            attain.

    Returns:
        dict: Method name, selected threshold, patient and alert counts, and alarm
            metrics.
    """
    best_t = None
    for t in np.linspace(0.01, 0.95, 95):
        alarm_fn(val, t)
        y = np.concatenate([p["y"] for p in val]).astype(int)
        a = np.concatenate([p["alarm"] for p in val]).astype(int)
        if a[y == 1].mean() >= target:
            best_t = t
    alarm_fn(val, best_t)
    return {
        "Method": method,
        "Threshold": round(float(best_t), 3),
        **count_summary(val),
        **evaluate(val),
    }


def apply_silencing_escalation(
    patients, threshold, silence_hours, high_threshold, risk_key="risk_v4", alarm_key="alarm"
):
    """Apply a quiet period that high-risk scores can override.

    Args:
        patients (list[dict]): Patient dictionaries updated in place at alarm_key.
        threshold (float): Inclusive risk cutoff outside a quiet period.
        silence_hours (int): Number of hours silenced after any emitted alert.
        high_threshold (float): Inclusive risk cutoff that permits an alert during
            silence.
        risk_key (str): Key for each patient's hourly risk array.
        alarm_key (str): Key under which to store the emitted alerts.
    """
    for p in patients:
        risk = p[risk_key]
        alerts = np.zeros(len(risk), dtype=int)
        quiet_until = -1
        for i, r in enumerate(risk):
            normal_alarm = i > quiet_until and r >= threshold
            escalation = i <= quiet_until and r >= high_threshold
            if normal_alarm or escalation:
                alerts[i] = 1
                quiet_until = i + silence_hours
        p[alarm_key] = alerts


def apply_rising(
    patients, threshold, delta, lookback=12, silence_hours=3, risk_key="risk_v4", alarm_key="alarm"
):
    """Emit alerts when risk meets a threshold and rises from its recent minimum.

    Args:
        patients (list[dict]): Patient dictionaries updated in place at alarm_key.
        threshold (float): Inclusive minimum current risk.
        delta (float): Minimum increase from the recent minimum risk.
        lookback (int): Number of prior hours considered for the minimum.
        silence_hours (int): Number of following hours to suppress after an alert.
        risk_key (str): Key for each patient's hourly risk array.
        alarm_key (str): Key under which to store the emitted alerts.
    """
    for p in patients:
        risk = p[risk_key]
        past_min = pd.Series(risk).shift(1).rolling(lookback, min_periods=1).min().to_numpy()
        past_min = np.where(np.isnan(past_min), risk, past_min)
        trigger = (risk >= threshold) & (risk - past_min >= delta)
        alerts = np.zeros(len(risk), dtype=int)
        quiet_until = -1
        for i in np.flatnonzero(trigger):
            if i > quiet_until:
                alerts[i] = 1
                quiet_until = i + silence_hours
        p[alarm_key] = alerts


def to_rank(values, ref):
    """Convert scores to empirical ranks relative to a reference.

    Args:
        values (np.ndarray): Scores to rank.
        ref (np.ndarray): Nonempty reference scores sorted in ascending order.

    Returns:
        np.ndarray: Fraction of reference scores less than or equal to each input score.
    """
    return np.searchsorted(ref, values, side="right") / len(ref)


def time_bin(hours):
    """Assign ICU hours to the four modelled time bands.

    Args:
        hours (np.ndarray): Hour values since ICU admission.

    Returns:
        np.ndarray: Integer bin indices for hours up to 12, 24, 48, and beyond 48.
    """
    return np.select([hours <= 12, hours <= 24, hours <= 48], [0, 1, 2], 3)


def apply_time_thresholds(
    patients, thr_map, risk_key="risk_v4", alarm_key="alarm", silence_hours=3
):
    """Apply ICU- and time-specific thresholds with silencing.

    Args:
        patients (list[dict]): Patient dictionaries with "icu", "hours", and risk
            arrays, updated in place at alarm_key.
        thr_map (dict[tuple[str, int], float]): Mapping from (ICU group, time bin) to
            inclusive threshold.
        risk_key (str): Key for each patient's hourly risk array.
        alarm_key (str): Key under which to store the emitted alerts.
        silence_hours (int): Number of following hours to suppress after an alert.
    """
    for p in patients:
        thr = np.array([thr_map[(p["icu"], b)] for b in time_bin(p["hours"])])
        risk = p[risk_key]
        alerts = np.zeros(len(risk), dtype=int)
        quiet_until = -1
        for i in np.flatnonzero(risk >= thr):
            if i > quiet_until:
                alerts[i] = 1
                quiet_until = i + silence_hours
        p[alarm_key] = alerts


def onset_bin(p):
    """Find the ICU time band containing estimated sepsis onset.

    Args:
        p (dict): Septic patient with aligned "hours" and "y" arrays.

    Returns:
        int: Integer time bin for the hour six hours after the first positive label.
    """
    onset_hour = p["hours"][np.argmax(p["y"])] + 6
    return int(time_bin(np.array([onset_hour]))[0])


def make_reference(emb):
    """Fit a mean and regularized covariance for an embedding reference.

    Args:
        emb (np.ndarray): Two-dimensional array with one embedding per row.

    Returns:
        tuple[np.ndarray, np.ndarray]: Tuple of the feature mean and the inverse of the
            regularized covariance matrix.
    """
    cov = np.cov(emb, rowvar=False) + 1e-3 * np.eye(emb.shape[1])
    return emb.mean(axis=0), np.linalg.inv(cov)


def distance(emb, ref):
    """Calculate Mahalanobis distances from an embedding reference.

    Args:
        emb (np.ndarray): Two-dimensional array with one embedding per row.
        ref (tuple[np.ndarray, np.ndarray]): Tuple of the reference mean and inverse
            covariance.

    Returns:
        np.ndarray: One distance per embedding row.
    """
    mean, inv = ref
    d = emb - mean
    return np.sqrt(np.einsum("ij,jk,ik->i", d, inv, d))


POLICY_NAMES = ["Original", "3h silencing", "ICU thresholds + 3h"]


ICU_TARGETS = [85, 90, 95]


icu_types = ["Medical", "Surgical", "Unknown"]


grid = np.round(np.linspace(0.02, 0.90, 89), 3)


def score_alarm_policy(patients, thresholds, silence_hours=0):
    """Evaluate all outcomes against the same emitted alarm stream.

    Args:
        patients (list[dict]): Patient dictionaries containing "icu", "risk", and "y".
            Emitted alarms are stored at "locked_alarm".
        thresholds (dict[str, float]): Mapping from ICU group to inclusive risk
            threshold.
        silence_hours (int): Number of following hours to suppress after an alert.

    Returns:
        dict: Patient detection, notification burden, warning time, hourly performance,
            and normalized clinical utility.
    """
    hourly_fp = hourly_tp = positive_hours = total_hours = 0
    for patient in patients:
        threshold = thresholds[patient["icu"]]
        risk = patient["risk"]
        alarm = silence_one(risk, threshold, silence_hours)
        patient["locked_alarm"] = alarm
        y = patient["y"]
        hourly_fp += int(alarm[y == 0].sum())
        hourly_tp += int(alarm[y == 1].sum())
        positive_hours += int(y.sum())
        total_hours += len(y)

    counts = count_summary(patients, "locked_alarm")
    timing = sanity(patients, "locked_alarm")
    return {
        "Septic Patients": counts["Septic patients"],
        "Detected Patients": counts["Caught"],
        "Detected Patients (%)": 100 * counts["Caught"] / max(1, counts["Septic patients"]),
        "Qualifying Notifications": counts["True alerts"],
        "False Notifications": counts["False alerts"],
        "Patient-Days": total_hours / 24,
        "False Notifications per Patient-Day": counts["False alerts"] / (total_hours / 24),
        "Non-Septic Patients Alerted (%)": timing["Non-septic patients with any false alarm %"],
        "Median Warning (h)": timing["Median warning before onset (h)"],
        "Hourly False Positives": hourly_fp,
        "Hourly Sensitivity": hourly_tp / max(1, positive_hours),
        "PhysioNet Utility": (
            clinical_utility(patients, "locked_alarm") if counts["Septic patients"] else np.nan
        ),
    }


def select_icu_candidate(candidates, min_detected):
    """Choose the strongest ICU policy that preserves the required detections.

    Rank eligible candidates by higher utility, fewer false notifications, and lower ICU
    target. If none qualify, prioritize detection count before applying those
    tie-breakers.

    Args:
        candidates (list[dict]): Nonempty sequence of scored ICU policies.
        min_detected (int): Minimum number of septic patients the chosen policy should
            detect.

    Returns:
        dict: The selected policy record.
    """
    viable = [r for r in candidates if r["Detected Patients"] >= min_detected]
    rank = lambda r: (-r["PhysioNet Utility"], r["False Notifications"], r["ICU Target"])
    return (
        min(viable, key=rank)
        if viable
        else min(candidates, key=lambda r: (-r["Detected Patients"], *rank(r)))
    )
