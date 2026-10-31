"""Immutable patient partitions with a content-addressed JSON manifest."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.utils.config import SplitConfig


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class PatientSplit:
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]
    config: dict
    cohort_hash: str

    def __post_init__(self):
        groups = (self.train, self.validation, self.test)
        flat = sum(groups, ())
        if any(not g for g in groups) or len(set(flat)) != len(flat):
            raise ValueError("Partitions must be nonempty, unique and disjoint")
        if any(not isinstance(p, str) or not p for p in flat):
            raise ValueError("Use nonempty string patient IDs (namespace by hospital if necessary)")

    @property
    def split_id(self):
        return _digest(asdict(self))

    def save(self, path):
        with Path(path).open("x", encoding="utf-8") as f:
            json.dump({**asdict(self), "split_id": self.split_id}, f, indent=2)

    @classmethod
    def load(cls, path):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        expected = raw.pop("split_id")
        for key in ("train", "validation", "test"):
            raw[key] = tuple(raw[key])
        raw["config"] = asdict(SplitConfig.from_dict(raw["config"]))
        result = cls(**raw)
        if result.split_id != expected:
            raise ValueError("Split manifest checksum mismatch")
        return result

    def assert_cohort(self, patients):
        if set(patients) != set(self.train + self.validation + self.test):
            raise ValueError("Patient universe differs from frozen split")


def split_patients(patients: pd.DataFrame, config=SplitConfig()):
    """One row per patient, explicit optional joint strata; fail on tiny strata.

    Each stratum uses floor(n*train), floor(n*validation), remainder test.
    Hospital holdout takes precedence over test fraction; the remaining patients
    use the configured train:validation ratio. No silent stratification fallback.
    """
    cols = ["patient_id", *config.stratify_by]
    if config.held_out_hospitals:
        cols.append(config.hospital_column)
    frame = patients[list(dict.fromkeys(cols))].copy()
    if frame.isna().any().any() or frame.patient_id.duplicated().any():
        raise ValueError("Supply one complete row per patient")
    if any(not isinstance(p, str) or not p for p in frame.patient_id):
        raise ValueError("Patient IDs must be nonempty namespaced strings")
    frame = frame.sort_values("patient_id").reset_index(drop=True)
    cohort_hash = _digest(frame.to_dict(orient="records"))
    test = []
    if config.held_out_hospitals:
        if not set(config.held_out_hospitals) <= set(frame[config.hospital_column]):
            raise ValueError("Requested held-out hospital is absent")
        mask = frame[config.hospital_column].isin(config.held_out_hospitals)
        test = frame.loc[mask, "patient_id"].tolist()
        frame = frame.loc[~mask]
    groups = frame.groupby(list(config.stratify_by), sort=True, dropna=False) if config.stratify_by else [(None, frame)]
    rng = np.random.default_rng(config.seed)
    train, validation = [], []
    for _, group in groups:
        ids = rng.permutation(group.patient_id.to_numpy()).tolist()
        if config.held_out_hospitals:
            n_train = int(len(ids) * config.train / (config.train + config.validation))
            n_val = len(ids) - n_train
        else:
            n_train, n_val = int(len(ids) * config.train), int(len(ids) * config.validation)
            if len(ids) - n_train - n_val < 1:
                raise ValueError("Stratum too small for test partition")
            test.extend(ids[n_train + n_val:])
        if min(n_train, n_val) < 1:
            raise ValueError("Stratum too small; revise explicit stratification rules")
        train.extend(ids[:n_train])
        validation.extend(ids[n_train:n_train + n_val])
    return PatientSplit(tuple(sorted(train)), tuple(sorted(validation)), tuple(sorted(test)), asdict(config), cohort_hash)
