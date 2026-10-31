"""Causal window interface; no imputation or clinical feature choices yet."""
import numpy as np
from src.utils.config import temporal_config


def causal_window(observations, patient_id, prediction_hour, features, config=None):
    """Return (t-window, t] observations measured AND available by hour t.

    Both hour columns are elapsed hours from admission. Delayed measurements
    must carry their actual availability time, never their collection time alone.
    observations is a patient-hour DataFrame; features is the reviewed predictor
    list. Return a new DataFrame containing observation_hour and those features,
    sorted by time. No imputation or learned transformation occurs here.
    """
    if config is None:
        config = temporal_config()
    else:
        config = temporal_config(**config)
    if not np.isfinite(prediction_hour) or prediction_hour < 0 or prediction_hour % config["step_hours"]:
        raise ValueError("Prediction timestamps must be nonnegative whole elapsed hours")
    forbidden = {"SepsisLabel", "label", "target", "outcome", "patient_id", "observation_hour", "available_hour"}
    if not features or forbidden.intersection(features):
        raise ValueError("Declare predictors explicitly; labels and metadata are forbidden")
    rows = observations.loc[observations.patient_id == patient_id]
    times = rows[["observation_hour", "available_hour"]].to_numpy(dtype=float)
    if not np.isfinite(times).all() or (times[:, 0] < 0).any() or (times[:, 1] < times[:, 0]).any():
        raise ValueError("Invalid observation/availability timestamps")
    mask = ((rows.observation_hour > prediction_hour - config["window_hours"])
            & (rows.observation_hour <= prediction_hour) & (rows.available_hour <= prediction_hour))
    return rows.loc[mask, ["observation_hour", *features]].sort_values("observation_hour").copy()
