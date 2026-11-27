"""Selection and reporting for validation-scored configurations."""

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve

from src.evaluation.physionet_utility import clinical_utility


def validation_selected_results(results, model_columns, configuration_columns):
    """Select one configuration per model family by mean validation AUPRC.

    Resolve exact ties by sorting the configuration columns in ascending order.

    Args:
        results (pd.DataFrame): Score table with "Dataset", "AUPRC", and the supplied
            model and configuration columns.
        model_columns (list[str]): Columns that identify a model family.
        configuration_columns (list[str]): Columns that identify a configuration within
            a model family.

    Returns:
        pd.DataFrame: DataFrame with all matching split and seed rows and their mean
            validation AUPRC.

    Raises:
        ValueError: If validation scores are absent or contain missing AUPRC values.
    """
    keys = model_columns + configuration_columns
    validation = results.loc[results['Dataset'].eq('Validation')]
    if validation.empty or validation['AUPRC'].isna().any():
        raise ValueError('Model selection requires valid Hospital A validation AUPRC.')

    ranked = (
        validation.groupby(keys, as_index=False, dropna=False)
        .agg(**{'Validation AUPRC': ('AUPRC', 'mean')})
        .sort_values(model_columns + ['Validation AUPRC'] + configuration_columns,
                     ascending=[True] * len(model_columns) + [False]
                     + [True] * len(configuration_columns))
    )
    selected = ranked.drop_duplicates(model_columns)
    return results.merge(selected, on=keys, how='inner', validate='many_to_one')


def evaluate(y_true, probabilities, threshold, patient_lengths):
    """Score hourly risk predictions and their thresholded alerts.

    Args:
        y_true (np.ndarray): Binary hourly labels concatenated in patient order.
        probabilities (np.ndarray): Aligned hourly risk scores.
        threshold (float): Inclusive threshold for positive predictions.
        patient_lengths (Iterable[int]): Number of hours for each patient in
            concatenation order.

    Returns:
        dict: AUROC, average precision, sensitivity, specificity, precision, F1, error
            counts, and normalized PhysioNet utility.
    """
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()

    return {
        'AUROC': roc_auc_score(y_true, probabilities) if len(np.unique(y_true)) == 2 else np.nan,
        'AUPRC': average_precision_score(y_true, probabilities),
        'Sensitivity': tp / max(tp + fn, 1),
        'Specificity': tn / max(tn + fp, 1),
        'Precision': tp / max(tp + fp, 1),
        'F1': 2 * tp / max(2 * tp + fp + fn, 1),
        'False Positives': fp,
        'False Negatives': fn,
        'PhysioNet Utility': clinical_utility(y_true, predictions, patient_lengths)
    }


def get_threshold(y_true, probabilities, target_sensitivity=0.80):
    """Choose the most specific ROC threshold meeting validation sensitivity.

    Args:
        y_true (np.ndarray): Binary validation labels.
        probabilities (np.ndarray): Hourly validation scores aligned with the labels.
        target_sensitivity (float): Minimum sensitivity as a fraction.

    Returns:
        float: The selected threshold, or 0.5 if validation has fewer than two classes.
    """
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, probabilities)
    eligible = np.flatnonzero(tpr >= target_sensitivity)
    return thresholds[eligible[0]]
