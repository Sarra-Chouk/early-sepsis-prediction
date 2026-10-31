"""Validate graph inputs before future graph builders consume them."""
from src.preprocessing.feature_engineering import causal_window


def graph_observations(observations, patient_ids, split, partition, prediction_hour, features, config):
    """Return causal observations for patients from a single inductive partition.

    Neither outcomes nor future observations are returned. Training cannot use
    held-out patient covariates or topology. Transductive experiments require
    a separately defined research protocol and are rejected here.
    """
    if config["graph_mode"] != "inductive":
        raise ValueError("Transductive experiments require a separately reviewed protocol")
    if partition not in ("train", "validation", "test"):
        raise ValueError("Unknown partition")
    if not set(patient_ids) <= set(split[partition]):
        raise ValueError("Cross-partition graph information is prohibited")
    windows = {}
    for patient_id in patient_ids:
        windows[patient_id] = causal_window(observations, patient_id, prediction_hour, features, config)
    return windows
