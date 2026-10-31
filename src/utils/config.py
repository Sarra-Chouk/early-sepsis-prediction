"""Read experiment settings as ordinary dictionaries and validate their meaning.

The JSON file is the central source of defaults. Each function returns a new
dictionary, so changing one experiment does not change another experiment.
"""
import json
import math
from pathlib import Path

DEFAULT_SEED = 42
PREDEFINED_SEEDS = (42, 123, 2026)
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/default.json"


def read_defaults():
    """Read a fresh copy of the central defaults, independent of working directory."""
    return json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))


def update_settings(defaults, changes):
    """Copy settings and apply overrides, rejecting misspelled setting names.

    This check avoids silently running an experiment with a default when a
    researcher intended to change a parameter. Inputs remain unchanged.
    """
    settings = defaults.copy()
    for key, value in changes.items():
        if key not in defaults:
            raise TypeError("Unknown configuration setting: " + key)
        settings[key] = value
    return settings


def split_config(**changes):
    """Return patient-split settings, optionally overriding named defaults.

    Fractions must be positive and sum to one. Stratification and hospital
    holdouts are explicit lists; no stratification is selected automatically.
    Example: split_config(seed=123, stratify_by=["hospital"]).
    """
    settings = update_settings(read_defaults()["split"], changes)
    fractions = [settings["train"], settings["validation"], settings["test"]]
    for fraction in fractions:
        if not math.isfinite(fraction) or fraction <= 0:
            raise ValueError("Split fractions must be positive and finite")
    if not math.isclose(sum(fractions), 1):
        raise ValueError("Split fractions must sum to one")
    for key in ("stratify_by", "held_out_hospitals"):
        settings[key] = list(settings[key])
    return settings


def temporal_config(**changes):
    """Return causal hourly prediction settings without shifting sepsis labels.

    The rolling window is measured in hours. Alternate warning targets need
    their own reviewed definition before they can be enabled.
    """
    settings = update_settings(read_defaults()["temporal"], changes)
    if settings["step_hours"] != 1:
        raise ValueError("Predictions must be hourly")
    if not math.isfinite(settings["window_hours"]) or settings["window_hours"] <= 0:
        raise ValueError("The causal window must be positive and finite")
    if settings["target"] != "original_physionet_label":
        raise ValueError("Alternative targets require a separately reviewed implementation")
    if settings["warning_horizon_hours"] is not None:
        raise ValueError("Horizon targets are pending; original labels must not be shifted")
    if settings["graph_mode"] not in ("inductive", "transductive"):
        raise ValueError("Unknown graph mode")
    return settings


def evaluation_config(**changes):
    """Return metric settings with explicit threshold and alert definitions.

    Only the documented negative-patient false-alert definition is implemented.
    A lead-time window must be chosen explicitly when that metric is requested.
    """
    settings = update_settings(read_defaults()["evaluation"], changes)
    if not 0 <= settings["threshold"] <= 1:
        raise ValueError("Threshold must lie in [0, 1]")
    refractory = settings["refractory_hours"]
    if not math.isfinite(refractory) or refractory < 0:
        raise ValueError("Refractory hours must be finite and nonnegative")
    if settings["alert_matching"] != "negative_patients":
        raise ValueError("Only negative-patient false alerts are supported")
    window = settings["lead_window_hours"]
    if window is not None and (not math.isfinite(window) or window <= 0):
        raise ValueError("Lead window must be positive")
    return settings


def experiment_config(**changes):
    """Build a complete experiment dictionary and check all nested settings.

    The experiment seed controls model randomness. The independent split seed
    can stay fixed across repeated model seeds to support fair comparisons.
    """
    settings = update_settings(read_defaults(), changes)
    settings["split"] = split_config(**settings["split"])
    settings["temporal"] = temporal_config(**settings["temporal"])
    settings["evaluation"] = evaluation_config(**settings["evaluation"])
    seeds = list(settings["seeds"])
    if not seeds:
        raise ValueError("Choose at least one experiment seed")
    seeds_to_check = seeds + [settings["seed"], settings["split"]["seed"]]
    for seed in seeds_to_check:
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Seeds must be unsigned 32-bit integers")
    if settings["seed"] not in seeds:
        raise ValueError("Active seed must be in the predefined seeds")
    settings["seeds"] = seeds
    return settings


def load_config(path=None):
    """Load and validate a JSON configuration, filling omitted settings from defaults.

    With no path, return the central defaults. Unknown keys raise TypeError;
    scientifically unsupported settings raise ValueError.
    """
    if path is None:
        return experiment_config()
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return experiment_config(**raw)
