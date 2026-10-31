"""Traceable run directories without creating pretend model artifacts."""
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
from pathlib import Path
import platform
import subprocess
import sys
from uuid import uuid4
from src.data.split_data import save_split


def write_json(path, payload):
    """Write readable JSON once, representing undefined metrics as null.

    Existing files are not overwritten. NaN and infinity are rejected because
    they are not valid JSON and can hide undefined evaluation results.
    """
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def git_metadata(*arguments):
    """Read repository metadata, returning None if Git information is unavailable.

    Run Git from the project root so results do not depend on the notebook or
    terminal's current working directory. This function changes no Git state.
    """
    root = Path(__file__).resolve().parents[2]
    try:
        return subprocess.check_output(
            ["git", *arguments], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment_metadata():
    """Describe the software, hardware and source used for an experiment.

    Record all installed package versions, Git revision and working-tree state.
    The source fingerprint distinguishes uncommitted implementations. Device
    information is collected without training a model or reading patient data.
    """
    root = Path(__file__).resolve().parents[2]
    device = {"type": "cpu", "processor": platform.processor()}
    try:
        import torch
        gpus = []
        for index in range(torch.cuda.device_count()):
            gpus.append(torch.cuda.get_device_name(index))
        device.update(torch_version=torch.__version__, cuda_available=torch.cuda.is_available(),
                      cuda_version=torch.version.cuda, cudnn_version=torch.backends.cudnn.version(),
                      deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                      gpus=gpus)
    except ImportError:
        device["torch_version"] = None
    source_hash = hashlib.sha256()
    for folder in ("src", "scripts", "configs"):
        for path in sorted((root / folder).rglob("*")):
            if path.is_file() and path.suffix in (".py", ".json"):
                source_hash.update(path.relative_to(root).as_posix().encode())
                source_hash.update(path.read_bytes())
    packages = {}
    for distribution in distributions():
        name = distribution.metadata["Name"]
        if name:
            packages[name] = distribution.version
    return {"python": sys.version, "executable": sys.executable, "os": platform.platform(),
            "machine": platform.machine(), "device": device,
            "packages": dict(sorted(packages.items())),
            "git_commit": git_metadata("rev-parse", "HEAD"),
            "git_dirty": bool(git_metadata("status", "--porcelain")),
            "source_sha256": source_hash.hexdigest()}


def create_run(root, config, split, preprocessing_version):
    """Create a run directory and return its path and metadata in a dictionary.

    Save the exact configuration and patient split alongside environment details.
    Empty subdirectories reserve space for future real artifacts; no model or
    prediction is fabricated. Each UTC/UUID run name is collision resistant.
    """
    if config["split"] != split["config"]:
        raise ValueError("Run configuration differs from split manifest")
    if not preprocessing_version:
        raise ValueError("Declare a preprocessing specification version, even if pending")
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:12]}"
    path = Path(root) / run_id
    path.mkdir(parents=True, exist_ok=False)
    for folder in ("metrics", "predictions", "models", "preprocessing", "plots", "reports"):
        (path / folder).mkdir()
    metadata = {"schema_version": 1, "run_id": run_id, "created_utc": now.isoformat(),
                "seed": config["seed"], "split_id": split["split_id"],
                "preprocessing_version": preprocessing_version,
                "environment": environment_metadata(), "artifacts": {}, "evaluation": {}}
    run = {"path": path, "metadata": metadata}
    write_json(path / "config.json", config)
    save_split(split, path / "split.json")
    save_run_metadata(run)
    return run


def save_run_metadata(run):
    """Replace this run's metadata atomically after registering a new output.

    A temporary file prevents a partially written metadata file from replacing
    the previous version if writing fails. Result artifacts remain write-once.
    """
    temporary = run["path"] / "metadata.tmp"
    write_json(temporary, run["metadata"])
    temporary.replace(run["path"] / "metadata.json")


def register_artifact(run, relative_path, *, kind, model_id, hyperparameters=None):
    """Link an existing run artifact to its model, settings, seed and source.

    relative_path must name a file inside the run directory. Its SHA-256 digest
    detects later changes. The model_id connects metrics and predictions to the
    corresponding fitted model and preprocessing artifacts.
    """
    root = run["path"].resolve()
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Register an existing file inside this run")
    key = path.relative_to(root).as_posix()
    metadata = run["metadata"]
    if key in metadata["artifacts"]:
        raise ValueError("Artifact already registered")
    if hyperparameters is None:
        hyperparameters = {}
    metadata["artifacts"][key] = {
        "kind": kind, "model_id": model_id, "hyperparameters": hyperparameters,
        "seed": metadata["seed"], "split_id": metadata["split_id"],
        "preprocessing_version": metadata["preprocessing_version"],
        "code_revision": metadata["environment"]["git_commit"],
        "source_sha256": metadata["environment"]["source_sha256"],
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    save_run_metadata(run)


def save_metrics(run, metrics, *, partition, purpose, model_id, frozen=False):
    """Save metrics while guarding the held-out test set from model selection.

    Validation can support selection. Test metrics require purpose='final' and
    frozen=True, meaning model, preprocessing and threshold are already fixed.
    Only one final test record is allowed per run. This is a procedural guard,
    not access control over local patient data.
    """
    if partition not in ("train", "validation", "test") or purpose not in ("selection", "final"):
        raise ValueError("Declare partition and evaluation purpose")
    if partition == "test" and (purpose != "final" or not frozen):
        raise ValueError("Test evaluation requires frozen model, preprocessing and threshold")
    if partition == "test" and "test" in run["metadata"]["evaluation"]:
        raise ValueError("Held-out test evaluation already recorded in this run")
    path = run["path"] / "metrics" / f"{partition}-{purpose}.json"
    write_json(path, metrics)
    run["metadata"]["evaluation"][partition] = {
        "purpose": purpose, "frozen": frozen, "model_id": model_id}
    register_artifact(run, path.relative_to(run["path"]), kind="metrics", model_id=model_id)
