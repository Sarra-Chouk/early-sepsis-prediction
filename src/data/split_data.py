"""Create and save patient-level partitions using simple JSON-ready dictionaries."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.utils.config import split_config


def _digest(payload):
    """Hash JSON with stable key ordering so input formatting cannot change the ID."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def split_identifier(split):
    """Calculate a split checksum from patient lists, rules and cohort fingerprint.

    The stored split_id is excluded from its own checksum. JSON lists make
    saving and reloading lossless without custom Python objects.
    """
    payload = split.copy()
    payload.pop("split_id", None)
    return _digest(payload)


def validate_split(split):
    """Reject empty partitions, duplicate patient IDs and overlap across partitions."""
    patients = []
    for partition in ("train", "validation", "test"):
        if not split[partition]:
            raise ValueError("Partitions must be nonempty")
        for patient_id in split[partition]:
            if not isinstance(patient_id, str) or not patient_id:
                raise ValueError("Patient IDs must be nonempty strings")
            patients.append(patient_id)
    if len(set(patients)) != len(patients):
        raise ValueError("Partitions must be unique and disjoint")


def save_split(split, path):
    """Save a checked patient manifest without overwriting an existing split.

    Freeze this file once the cohort is approved. Reusing exact identifiers
    prevents models from being compared on accidentally different test sets.
    """
    validate_split(split)
    if split["split_id"] != split_identifier(split):
        raise ValueError("Split manifest checksum mismatch")
    with Path(path).open("x", encoding="utf-8") as file:
        json.dump(split, file, indent=2)


def load_split(path):
    """Reload a saved manifest and check its patient isolation and checksum."""
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_split(split)
    if split["split_id"] != split_identifier(split):
        raise ValueError("Split manifest checksum mismatch")
    return split


def assert_cohort(split, patients):
    """Ensure the loaded patient universe matches the frozen split exactly."""
    expected = split["train"] + split["validation"] + split["test"]
    if set(patients) != set(expected):
        raise ValueError("Patient universe differs from frozen split")


def split_patients(patients: pd.DataFrame, config=None):
    """Assign a one-row-per-patient registry to train, validation and test lists.

    patients must contain nonempty, unique string patient_id values and any
    configured stratification or hospital columns. config is an optional split
    settings dictionary. The result contains sorted patient lists, settings,
    a cohort fingerprint and a split_id checksum that can be saved as JSON.

    Each stratum uses floor(n*train), floor(n*validation), remainder test.
    Hospital holdout takes precedence over test fraction; the remaining patients
    use the configured train:validation ratio. No silent stratification fallback.
    """
    if config is None:
        config = split_config()
    else:
        config = split_config(**config)
    cols = ["patient_id"]
    cols.extend(config["stratify_by"])
    if config["held_out_hospitals"]:
        cols.append(config["hospital_column"])
    frame = patients[list(dict.fromkeys(cols))].copy()
    if frame.isna().any().any() or frame.patient_id.duplicated().any():
        raise ValueError("Supply one complete row per patient")
    for patient_id in frame.patient_id:
        if not isinstance(patient_id, str) or not patient_id:
            raise ValueError("Patient IDs must be nonempty namespaced strings")
    frame = frame.sort_values("patient_id").reset_index(drop=True)
    cohort_hash = _digest(frame.to_dict(orient="records"))
    test = []
    if config["held_out_hospitals"]:
        if not set(config["held_out_hospitals"]) <= set(frame[config["hospital_column"]]):
            raise ValueError("Requested held-out hospital is absent")
        mask = frame[config["hospital_column"]].isin(config["held_out_hospitals"])
        test = frame.loc[mask, "patient_id"].tolist()
        frame = frame.loc[~mask]
    if config["stratify_by"]:
        groups = frame.groupby(config["stratify_by"], sort=True, dropna=False)
    else:
        groups = [(None, frame)]
    rng = np.random.default_rng(config["seed"])
    train, validation = [], []
    for _, group in groups:
        ids = rng.permutation(group.patient_id.to_numpy()).tolist()
        if config["held_out_hospitals"]:
            n_train = int(len(ids) * config["train"] / (config["train"] + config["validation"]))
            n_val = len(ids) - n_train
        else:
            n_train, n_val = int(len(ids) * config["train"]), int(len(ids) * config["validation"])
            if len(ids) - n_train - n_val < 1:
                raise ValueError("Stratum too small for test partition")
            test.extend(ids[n_train + n_val:])
        if min(n_train, n_val) < 1:
            raise ValueError("Stratum too small; revise explicit stratification rules")
        train.extend(ids[:n_train])
        validation.extend(ids[n_train:n_train + n_val])
    split = {"train": sorted(train), "validation": sorted(validation),
             "test": sorted(test), "config": config, "cohort_hash": cohort_hash}
    validate_split(split)
    split["split_id"] = split_identifier(split)
    return split
