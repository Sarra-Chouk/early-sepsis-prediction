import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
from src.evaluation.metrics import (binary_metrics, alert_episodes, false_alerts_per_patient_day,
                                    detection_lead_time)
from src.evaluation.physionet_utility import sepsis_utility, compute_prediction_utility
from src.evaluation._official.evaluate_sepsis_score import evaluate_sepsis_score
from src.utils.config import EvaluationConfig


def test_binary_metrics_and_constant_predictions():
    m = binary_metrics([0, 0, 1, 1], [0.1, 0.8, 0.4, 0.9])
    assert m["precision"] == m["recall"] == m["f1"] == m["false_positive_rate"] == 0.5
    assert m["brier_score"] == pytest.approx(0.255)
    assert binary_metrics([0, 1], [0.5, 0.5])["auroc"] == 0.5
    assert binary_metrics([0, 1], [0.5, 0.5])["pr_auc_ap"] == 0.5


def test_no_positives_and_no_negatives():
    m = binary_metrics([0, 0], [0, 0])
    assert m["auroc"] is m["pr_auc_ap"] is None
    assert m["precision"] == m["recall"] == m["f1"] == 0
    assert binary_metrics([1, 1], [1, 1])["false_positive_rate"] is None


@pytest.mark.parametrize("y,p", [([], []), ([0], [np.nan]), ([2], [0.1]), ([0], [1.1]), ([0], [[0.2]])])
def test_invalid_metrics(y, p):
    with pytest.raises(ValueError):
        binary_metrics(y, p)


def test_repeat_alarms_and_operational_definitions():
    assert alert_episodes([0, 1, 2, 3, 4], [1, 1, 0, 1, 1]) == [0, 3]
    assert alert_episodes([0, 1, 2, 3, 4], [1, 1, 0, 1, 1], 4) == [0]
    assert alert_episodes([0, 3], [1, 1]) == [0, 3]
    records = [{"patient_id": "synthetic", "ever_septic": False, "exposure_hours": 12,
                "hours": [0, 1, 2, 3], "alarms": [1, 1, 0, 1]}]
    assert false_alerts_per_patient_day(records)["false_alerts_per_patient_day"] == 4
    assert false_alerts_per_patient_day([])["false_alerts_per_patient_day"] is None
    cfg = EvaluationConfig(lead_window_hours=6)
    assert detection_lead_time([0, 1, 2, 3], [0, 1, 0, 1], 4, cfg) == 3
    assert detection_lead_time([0, 1], [0, 0], 4, cfg) is None
    with pytest.raises(ValueError):
        detection_lead_time([0], [1], 4)
    with pytest.raises(ValueError):
        alert_episodes([1, 0], [1, 0])


def test_official_utility_reference_and_provenance(tmp_path):
    official = Path(__file__).resolve().parents[1] / "src/evaluation/_official"
    provenance = json.loads((official / "provenance.json").read_text())
    for filename, digest in provenance["files"].items():
        assert hashlib.sha256((official / filename).read_bytes()).hexdigest() == digest
    assert compute_prediction_utility([0, 0, 0, 0, 1, 1], [0, 0, 1, 1, 1, 1]) == pytest.approx(3.388888888888889)
    # Compare full file-based upstream normalization on a synthetic mixed cohort.
    labels, predictions = [], []
    rng = np.random.default_rng(42)
    for i in range(20):
        y = np.zeros(30, dtype=int)
        if i % 2:
            y[int(rng.integers(0, 25)):] = 1
        p = rng.integers(0, 2, len(y))
        labels.append(y); predictions.append(p)
        for folder in ("labels", "predictions"):
            (tmp_path / folder).mkdir(exist_ok=True)
        (tmp_path / "labels" / f"{i:03}.psv").write_text("SepsisLabel\n" + "\n".join(map(str, y)))
        (tmp_path / "predictions" / f"{i:03}.psv").write_text(
            "PredictedProbability|PredictedLabel\n" + "\n".join(f"{v}|{v}" for v in p))
    expected = evaluate_sepsis_score(str(tmp_path / "labels"), str(tmp_path / "predictions"))[-1]
    assert sepsis_utility(labels, predictions)["physionet_utility"] == pytest.approx(expected)
    assert sepsis_utility(labels, [np.zeros(len(y)) for y in labels])["physionet_utility"] == 0
    assert sepsis_utility([[0, 0]], [[1, 1]])["physionet_utility"] is None
    y = np.array([0] * 15 + [1] * 15)
    optimal = np.zeros(30)
    optimal[9:25] = 1
    assert sepsis_utility([y], [optimal])["physionet_utility"] == 1
