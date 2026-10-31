import json
from dataclasses import replace
import pytest
from src.data.split_data import PatientSplit, split_patients
from src.utils.config import SplitConfig


def test_isolation_and_determinism(synthetic_patients, synthetic_split):
    s = synthetic_split
    assert tuple(map(len, (s.train, s.validation, s.test))) == (70, 20, 10)
    assert not set(s.train) & set(s.validation + s.test)
    assert not set(s.validation) & set(s.test)
    s.assert_cohort(synthetic_patients.patient_id)
    assert split_patients(synthetic_patients.sample(frac=1, random_state=7)) == s
    assert split_patients(synthetic_patients, SplitConfig(seed=123)) != s


def test_manifest_roundtrip_and_corruption(tmp_path, synthetic_split):
    path = tmp_path / "split.json"
    synthetic_split.save(path)
    assert PatientSplit.load(path) == synthetic_split
    with pytest.raises(FileExistsError):
        synthetic_split.save(path)
    raw = json.loads(path.read_text())
    raw["config"]["seed"] = 1
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="checksum"):
        PatientSplit.load(path)
    with pytest.raises(ValueError):
        replace(synthetic_split, test=synthetic_split.train)


def test_explicit_strata_and_hospital_holdout(synthetic_patients):
    stratified = split_patients(synthetic_patients, SplitConfig(stratify_by=("hospital", "ever_septic")))
    for partition in (stratified.train, stratified.validation, stratified.test):
        rows = synthetic_patients.set_index("patient_id").loc[list(partition)]
        assert len(rows.groupby(["hospital", "ever_septic"])) == 4
    cfg = SplitConfig(held_out_hospitals=("B",))
    held = split_patients(synthetic_patients, cfg)
    assert set(held.test) == set(synthetic_patients.loc[synthetic_patients.hospital == "B", "patient_id"])
    assert len(held.train) + len(held.validation) == 50


def test_reject_invalid_inputs(synthetic_patients, synthetic_split):
    with pytest.raises(ValueError):
        split_patients(synthetic_patients.iloc[:3])
    with pytest.raises(ValueError):
        split_patients(synthetic_patients.iloc[[0, 0]])
    with pytest.raises(ValueError):
        split_patients(synthetic_patients, SplitConfig(held_out_hospitals=("missing",)))
    with pytest.raises(ValueError):
        synthetic_split.assert_cohort(["unknown"])
