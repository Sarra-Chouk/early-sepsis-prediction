"""Synthetic-only tests for preprocessing behavior."""
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler
from src.preprocessing.cleaning import fit_preprocessor, transform_data
from src.preprocessing.feature_engineering import causal_window
from src.utils.config import temporal_config


def test_train_only_fit(synthetic_split):
    """Check that only training patients determine preprocessing statistics."""
    s = synthetic_split
    preprocessor = None
    with pytest.raises(RuntimeError):
        transform_data(preprocessor, [[0]], [s["train"][0]], s)
    with pytest.raises(ValueError):
        fit_preprocessor(StandardScaler(), [[1000]], [s["validation"][0]], s)
    preprocessor = fit_preprocessor(StandardScaler(), np.arange(70).reshape(-1, 1), s["train"], s)
    assert preprocessor["transformer"].mean_[0] == 34.5
    with pytest.raises(ValueError):
        transform_data(preprocessor, [[0]], ["unknown-patient"], s)
    assert transform_data(preprocessor, [[1000]], [s["test"][0]], s)[0, 0] > 40
    assert preprocessor["transformer"].mean_[0] == 34.5
    other_split = s.copy()
    other_split["split_id"] = "different-split"
    with pytest.raises(ValueError):
        transform_data(preprocessor, [[0]], [s["test"][0]], other_split)


def test_causal_cutoff_and_delayed_availability():
    """Exclude future and delayed measurements from a synthetic prediction window."""
    synthetic = pd.DataFrame({"patient_id": ["A"] * 5 + ["B"],
                              "observation_hour": [0, 1, 2, 3, 4, 2],
                              "available_hour": [0, 1, 4, 3, 4, 2],
                              "HR": [10, 20, 30, 40, 50, 99], "SepsisLabel": [0] * 6})
    window = causal_window(synthetic, "A", 3, ["HR"], temporal_config(window_hours=3))
    assert window.HR.tolist() == [20, 40]
    assert causal_window(synthetic, "A", 0, ["HR"]).HR.tolist() == [10]
    with pytest.raises(ValueError):
        causal_window(synthetic, "A", 3, ["SepsisLabel"])
    with pytest.raises(ValueError):
        causal_window(synthetic, "A", 3.5, ["HR"])
    synthetic.loc[0, "available_hour"] = -1
    with pytest.raises(ValueError):
        causal_window(synthetic, "A", 3, ["HR"])
