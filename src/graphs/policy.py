"""Validate graph inputs before future graph builders consume them."""
from src.preprocessing.feature_engineering import causal_window


def graph_observations(observations, patient_ids, split, partition, prediction_hour, features, config):
    if config.graph_mode != "inductive":
        raise ValueError("Transductive experiments require a separately reviewed protocol")
    if partition not in ("train", "validation", "test"):
        raise ValueError("Unknown partition")
    if not set(patient_ids) <= set(getattr(split, partition)):
        raise ValueError("Cross-partition graph information is prohibited")
    return {p: causal_window(observations, p, prediction_hour, features, config) for p in patient_ids}
