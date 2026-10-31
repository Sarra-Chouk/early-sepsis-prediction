import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler
from src.preprocessing.cleaning import TrainOnlyTransformer
from src.preprocessing.feature_engineering import causal_window
from src.utils.config import TemporalConfig


def test_train_only_fit(synthetic_split):
    s = synthetic_split
    wrapper = TrainOnlyTransformer(StandardScaler(), s)
    with pytest.raises(RuntimeError):
        wrapper.transform([[0]], [s.train[0]])
    with pytest.raises(ValueError):
        wrapper.fit([[1000]], [s.validation[0]])
    wrapper.fit(np.arange(70).reshape(-1, 1), s.train)
    assert wrapper.transformer.mean_[0] == 34.5
    with pytest.raises(ValueError):
        wrapper.transform([[0]], ["unknown-patient"])
    assert wrapper.transform([[1000]], [s.test[0]])[0, 0] > 40
    assert wrapper.transformer.mean_[0] == 34.5
    with pytest.raises(RuntimeError):
        wrapper.fit(np.ones((70, 1)), s.train)


def test_causal_cutoff_and_delayed_availability():
    synthetic = pd.DataFrame({"patient_id": ["A"] * 5 + ["B"],
                              "observation_hour": [0, 1, 2, 3, 4, 2],
                              "available_hour": [0, 1, 4, 3, 4, 2],
                              "HR": [10, 20, 30, 40, 50, 99], "SepsisLabel": [0] * 6})
    window = causal_window(synthetic, "A", 3, ["HR"], TemporalConfig(window_hours=3))
    assert window.HR.tolist() == [20, 40]
    assert causal_window(synthetic, "A", 0, ["HR"]).HR.tolist() == [10]
    with pytest.raises(ValueError):
        causal_window(synthetic, "A", 3, ["SepsisLabel"])
    with pytest.raises(ValueError):
        causal_window(synthetic, "A", 3.5, ["HR"])
    synthetic.loc[0, "available_hour"] = -1
    with pytest.raises(ValueError):
        causal_window(synthetic, "A", 3, ["HR"])
