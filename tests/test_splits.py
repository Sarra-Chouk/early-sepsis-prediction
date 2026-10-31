"""Synthetic-only tests for splits behavior."""
import json
from copy import deepcopy
import pytest
from src.data.split_data import split_patients, save_split, load_split, validate_split, assert_cohort
from src.utils.config import split_config


def test_isolation_and_determinism(synthetic_patients, synthetic_split):
    """Check patient isolation, default proportions and input-order-independent splitting."""
    s = synthetic_split
    assert len(s["train"]) == 70
    assert len(s["validation"]) == 20
    assert len(s["test"]) == 10
    assert not set(s["train"]) & set(s["validation"] + s["test"])
    assert not set(s["validation"]) & set(s["test"])
    assert_cohort(s, synthetic_patients.patient_id)
    assert split_patients(synthetic_patients.sample(frac=1, random_state=7)) == s
    assert split_patients(synthetic_patients, split_config(seed=123)) != s


def test_manifest_roundtrip_and_corruption(tmp_path, synthetic_split):
    """Check frozen manifest reloads, write-once saving and corruption detection."""
    path = tmp_path / "split.json"
    save_split(synthetic_split, path)
    assert load_split(path) == synthetic_split
    with pytest.raises(FileExistsError):
        save_split(synthetic_split, path)
    raw = json.loads(path.read_text())
    raw["config"]["seed"] = 1
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="checksum"):
        load_split(path)
    with pytest.raises(ValueError):
        corrupt = deepcopy(synthetic_split)
        corrupt["test"] = corrupt["train"]
        validate_split(corrupt)


def test_explicit_strata_and_hospital_holdout(synthetic_patients):
    """Check joint patient strata and an entire synthetic hospital held out for testing."""
    stratified = split_patients(synthetic_patients, split_config(stratify_by=("hospital", "ever_septic")))
    for partition in (stratified["train"], stratified["validation"], stratified["test"]):
        rows = synthetic_patients.set_index("patient_id").loc[list(partition)]
        assert len(rows.groupby(["hospital", "ever_septic"])) == 4
    cfg = split_config(held_out_hospitals=("B",))
    held = split_patients(synthetic_patients, cfg)
    assert set(held["test"]) == set(synthetic_patients.loc[synthetic_patients.hospital == "B", "patient_id"])
    assert len(held["train"]) + len(held["validation"]) == 50


def test_reject_invalid_inputs(synthetic_patients, synthetic_split):
    """Reject small strata, repeated patients and inconsistent cohort definitions."""
    with pytest.raises(ValueError):
        split_patients(synthetic_patients.iloc[:3])
    with pytest.raises(ValueError):
        split_patients(synthetic_patients.iloc[[0, 0]])
    with pytest.raises(ValueError):
        split_patients(synthetic_patients, split_config(held_out_hospitals=("missing",)))
    with pytest.raises(ValueError):
        assert_cohort(synthetic_split, ["unknown"])
