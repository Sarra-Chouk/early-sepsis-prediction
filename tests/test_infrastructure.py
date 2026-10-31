import json
import random
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from src.utils.config import ExperimentConfig, SplitConfig, TemporalConfig, load_config
from src.utils.seed import seed_everything, seed_estimator
from src.utils.artifacts import ExperimentRun, environment_metadata


def test_rng_and_estimator_seeds():
    seed_everything()
    expected = (random.random(), np.random.random())
    seed_everything()
    assert expected == (random.random(), np.random.random())
    assert seed_estimator(RandomForestClassifier()).random_state == 42
    pipeline = Pipeline([("model", RandomForestClassifier())])
    assert seed_estimator(pipeline, 123).get_params()["model__random_state"] == 123
    with pytest.warns(UserWarning, match="PYTHONHASHSEED"):
        seed_everything(123)
    assert expected != (random.random(), np.random.random())
    try:
        import torch
    except ImportError:
        return
    seed_everything()
    expected = torch.rand(3)
    seed_everything()
    assert torch.equal(expected, torch.rand(3))
    assert torch.are_deterministic_algorithms_enabled()


def test_config_validation_and_roundtrip(tmp_path):
    cfg = ExperimentConfig()
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg.to_dict()))
    assert load_config(path) == cfg
    with pytest.raises(ValueError):
        SplitConfig(train=0.9)
    with pytest.raises(ValueError):
        TemporalConfig(warning_horizon_hours=6)
    with pytest.raises(ValueError):
        ExperimentConfig(seed=-1)
    path.write_text('{"typo": 1}')
    with pytest.raises(TypeError):
        load_config(path)


def test_artifact_metadata_and_test_protection(tmp_path, synthetic_split):
    run = ExperimentRun(tmp_path, ExperimentConfig(), synthetic_split, "pending-v1")
    assert (run.path / "models").is_dir()
    assert not list((run.path / "models").iterdir())
    run.save_metrics({"auroc": None}, partition="validation", purpose="selection", model_id="synthetic-test-only")
    with pytest.raises(ValueError):
        run.save_metrics({}, partition="test", purpose="selection", model_id="x")
    run.save_metrics({}, partition="test", purpose="final", model_id="x", frozen=True)
    with pytest.raises(ValueError):
        run.save_metrics({}, partition="test", purpose="final", model_id="x", frozen=True)
    metadata = json.loads((run.path / "metadata.json").read_text())
    item = metadata["artifacts"]["metrics/validation-selection.json"]
    assert item["split_id"] == synthetic_split.split_id
    assert item["seed"] == 42 and item["preprocessing_version"] == "pending-v1"
    assert len(item["sha256"]) == 64
    assert metadata["environment"]["packages"]["numpy"]
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    with pytest.raises(ValueError):
        run.register(outside, kind="metrics", model_id="x")
    with pytest.raises(ValueError):
        ExperimentRun(tmp_path, ExperimentConfig(split=SplitConfig(seed=123)), synthetic_split, "v1")


def test_environment_fields():
    env = environment_metadata()
    assert {"python", "os", "packages", "device", "git_commit", "git_dirty"} <= env.keys()


def test_default_config_and_cli(tmp_path, synthetic_split):
    import os
    from pathlib import Path
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    assert load_config(root / "configs/default.json") == ExperimentConfig()
    manifest = tmp_path / "synthetic-split.json"
    synthetic_split.save(manifest)
    env = {**os.environ, "PYTHONHASHSEED": "42", "MPLBACKEND": "Agg"}
    result = subprocess.run([sys.executable, "-m", "scripts.init_experiment", "--split", str(manifest),
                             "--output", str(tmp_path / "runs"), "--preprocessing-version", "synthetic-v1"],
                            cwd=root, env=env, check=True, capture_output=True, text=True)
    path = Path(result.stdout.strip())
    assert json.loads((path / "metadata.json").read_text())["split_id"] == synthetic_split.split_id
