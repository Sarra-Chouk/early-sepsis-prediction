"""Synthetic-only tests for infrastructure behavior."""
import json
import random
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from src.utils.config import experiment_config, split_config, temporal_config, load_config
from src.utils.seed import seed_everything, seed_estimator
from src.utils.artifacts import create_run, save_metrics, register_artifact, environment_metadata
from src.data.split_data import save_split


def test_rng_and_estimator_seeds():
    """Check repeated RNG draws and explicit sklearn and PyTorch seed settings."""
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
    """Check JSON round trips and reject invalid fractions, targets, seeds and typos."""
    cfg = experiment_config()
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    assert load_config(path) == cfg
    with pytest.raises(ValueError):
        split_config(train=0.9)
    with pytest.raises(ValueError):
        temporal_config(warning_horizon_hours=6)
    with pytest.raises(ValueError):
        experiment_config(seed=-1)
    path.write_text('{"typo": 1}')
    with pytest.raises(TypeError):
        load_config(path)


def test_config_dictionaries_are_independent():
    """Check that editing one experiment cannot change another experiment's defaults.

    Dictionaries are mutable, so every configuration must own fresh nested lists
    and dictionaries. Otherwise one notebook could silently alter a later run.
    """
    first = experiment_config()
    second = experiment_config()
    first["split"]["stratify_by"].append("hospital")
    first["seeds"].append(999)
    assert second["split"]["stratify_by"] == []
    assert second["seeds"] == [42, 123, 2026]


def test_artifact_metadata_and_test_protection(tmp_path, synthetic_split):
    """Check result traceability and prevent test metrics from being used for selection."""
    run = create_run(tmp_path, experiment_config(), synthetic_split, "pending-v1")
    assert (run["path"] / "models").is_dir()
    assert not list((run["path"] / "models").iterdir())
    save_metrics(run, {"auroc": None}, partition="validation", purpose="selection", model_id="synthetic-test-only")
    with pytest.raises(ValueError):
        save_metrics(run, {}, partition="test", purpose="selection", model_id="x")
    save_metrics(run, {}, partition="test", purpose="final", model_id="x", frozen=True)
    with pytest.raises(ValueError):
        save_metrics(run, {}, partition="test", purpose="final", model_id="x", frozen=True)
    metadata = json.loads((run["path"] / "metadata.json").read_text())
    item = metadata["artifacts"]["metrics/validation-selection.json"]
    assert item["split_id"] == synthetic_split["split_id"]
    assert item["seed"] == 42 and item["preprocessing_version"] == "pending-v1"
    assert len(item["sha256"]) == 64
    assert metadata["environment"]["packages"]["numpy"]
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    with pytest.raises(ValueError):
        register_artifact(run, outside, kind="metrics", model_id="x")
    with pytest.raises(ValueError):
        create_run(tmp_path, experiment_config(split=split_config(seed=123)), synthetic_split, "v1")


def test_environment_fields():
    """Check that environment records contain the information needed to reproduce a run."""
    env = environment_metadata()
    assert {"python", "os", "packages", "device", "git_commit", "git_dirty"} <= env.keys()


def test_default_config_and_cli(tmp_path, synthetic_split):
    """Exercise metadata-only initialization with a synthetic split in a new process."""
    import os
    from pathlib import Path
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    assert load_config(root / "configs/default.json") == experiment_config()
    manifest = tmp_path / "synthetic-split.json"
    save_split(synthetic_split, manifest)
    env = {**os.environ, "PYTHONHASHSEED": "42", "MPLBACKEND": "Agg"}
    result = subprocess.run([sys.executable, "-m", "scripts.init_experiment", "--split", str(manifest),
                             "--output", str(tmp_path / "runs"), "--preprocessing-version", "synthetic-v1"],
                            cwd=root, env=env, check=True, capture_output=True, text=True)
    path = Path(result.stdout.strip())
    assert json.loads((path / "metadata.json").read_text())["split_id"] == synthetic_split["split_id"]
