"""Patient-timeline scoring used in notebooks 04–06."""

import numpy as np
from sklearn.metrics import average_precision_score

from src.utils.config import SEED


def patient_utility(labels, predictions):
    """Score one patient's binary predictions with the PhysioNet utility function.

    Args:
        labels (ArrayLike): Chronological binary sepsis labels for the patient.
        predictions (ArrayLike): Chronological binary predictions aligned with the
            labels.

    Returns:
        float: Unnormalized utility for the stay.
    """
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)

    if not labels.any():
        return -0.05 * predictions.sum()

    onset = np.argmax(labels) + 6  # SepsisLabel first turns 1 at onset - 6h
    hours = np.arange(len(labels))

    reward = np.where(
        hours <= onset - 6, np.maximum((hours - onset + 12) / 6, -0.05), (onset + 3 - hours) / 9
    )
    penalty = np.where(hours <= onset - 6, 0, -2 * (hours - onset + 6) / 9)
    utility = np.where(predictions == 1, reward, penalty)
    return utility[hours <= onset + 3].sum()


def clinical_utility(y_true, predictions, patient_lengths):
    """Normalize aggregate PhysioNet utility against ideal alerting and inaction.

    Args:
        y_true (ArrayLike): Binary hourly labels concatenated by patient.
        predictions (ArrayLike): Binary hourly predictions aligned with the labels.
        patient_lengths (Iterable[int]): Hours per patient in concatenation order.

    Returns:
        float: Normalized utility, or NaN if ideal alerting has no advantage over
            inaction.

    Raises:
        AssertionError: If the patient lengths do not account for all label rows.
    """
    observed = best = inaction = 0.0
    start = 0

    for length in patient_lengths:
        end = start + length
        labels = np.asarray(y_true[start:end], dtype=int)
        predicted = np.asarray(predictions[start:end], dtype=int)
        ideal = np.zeros(length, dtype=int)

        if labels.any():
            onset = np.argmax(labels) + 6
            ideal[max(0, onset - 12) : min(length, onset + 4)] = 1

        observed += patient_utility(labels, predicted)
        best += patient_utility(labels, ideal)
        inaction += patient_utility(labels, np.zeros(length, dtype=int))
        start = end

    assert start == len(y_true), "Patient lengths do not match the predictions."
    return (observed - inaction) / (best - inaction) if best > inaction else np.nan


N_BOOTSTRAP = 200


def utility_parts(y_true, predictions, patient_lengths):
    """Calculate observed, ideal, and inaction utility for each patient.

    Args:
        y_true (ArrayLike): Binary hourly labels concatenated by patient.
        predictions (ArrayLike): Binary hourly predictions aligned with the labels.
        patient_lengths (Iterable[int]): Hours per patient in concatenation order.

    Returns:
        np.ndarray: Array with one row per patient and columns ordered as observed,
            ideal, and inaction.
    """
    parts = []
    start = 0

    for length in patient_lengths:
        end = start + length
        patient_labels = np.asarray(y_true[start:end], dtype=int)
        ideal = np.zeros(length, dtype=int)

        if patient_labels.any():
            onset = np.argmax(patient_labels) + 6
            ideal[max(0, onset - 12) : min(length, onset + 4)] = 1

        parts.append(
            (
                patient_utility(patient_labels, predictions[start:end]),
                patient_utility(patient_labels, ideal),
                patient_utility(patient_labels, np.zeros(length, dtype=int)),
            )
        )
        start = end

    return np.array(parts)


def paired_bootstrap(
    y_true, prob_without, prob_with, threshold_without, threshold_with, patient_lengths
):
    """Estimate paired 95% intervals for changes in AUPRC and utility.

    Resample complete patient stays with replacement and evaluate both variants on each
    draw.

    Args:
        y_true (np.ndarray): Binary hourly labels concatenated by patient.
        prob_without (np.ndarray): Risk scores from the model without hourly-change
            features.
        prob_with (np.ndarray): Risk scores from the model with hourly-change features.
        threshold_without (float): Fixed validation threshold for the model without
            hourly-change features.
        threshold_with (float): Fixed validation threshold for the model with
            hourly-change features.
        patient_lengths (np.ndarray): Array of hours per patient in concatenation order.

    Returns:
        dict[str, tuple[float, float]]: Dictionary of percentile intervals for
            with-minus-without AUPRC and utility.
    """
    rng = np.random.default_rng(SEED)
    starts = np.r_[0, np.cumsum(patient_lengths)[:-1]]

    parts_without = utility_parts(
        y_true, (prob_without >= threshold_without).astype(int), patient_lengths
    )
    parts_with = utility_parts(y_true, (prob_with >= threshold_with).astype(int), patient_lengths)

    def utility_from(parts):
        """Normalize utility for a resampled set of patient stays.

        Args:
            parts (np.ndarray): Rows of observed, ideal, and inaction utility for the
                sampled stays.

        Returns:
            float: Normalized utility after summing each component across the sample.
        """
        observed, best, inaction = parts.sum(axis=0)
        return (observed - inaction) / (best - inaction)

    delta_auprc, delta_utility = [], []

    for _ in range(N_BOOTSTRAP):

        sample = rng.integers(0, len(patient_lengths), len(patient_lengths))
        rows = np.concatenate(
            [np.arange(starts[i], starts[i] + patient_lengths[i]) for i in sample]
        )

        if y_true[rows].sum() == 0:
            continue

        delta_auprc.append(
            average_precision_score(y_true[rows], prob_with[rows])
            - average_precision_score(y_true[rows], prob_without[rows])
        )
        delta_utility.append(utility_from(parts_with[sample]) - utility_from(parts_without[sample]))

    return {
        "ΔAUPRC 95% CI": tuple(np.percentile(delta_auprc, [2.5, 97.5]).round(4)),
        "ΔUtility 95% CI": tuple(np.percentile(delta_utility, [2.5, 97.5]).round(4)),
    }
