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


def write_json(path, payload):
    # Undefined metrics are None -> JSON null; NaN/Infinity are always rejected.
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def environment_metadata():
    root = Path(__file__).resolve().parents[2]
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    device = {"type": "cpu", "processor": platform.processor()}
    try:
        import torch
        device.update(torch_version=torch.__version__, cuda_available=torch.cuda.is_available(),
                      cuda_version=torch.version.cuda, cudnn_version=torch.backends.cudnn.version(),
                      deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                      gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    except ImportError:
        device["torch_version"] = None
    source_hash = hashlib.sha256()
    for folder in ("src", "scripts", "configs"):
        for path in sorted((root / folder).rglob("*")):
            if path.is_file() and path.suffix in (".py", ".json"):
                source_hash.update(path.relative_to(root).as_posix().encode())
                source_hash.update(path.read_bytes())
    return {"python": sys.version, "executable": sys.executable, "os": platform.platform(),
            "machine": platform.machine(), "device": device,
            "packages": dict(sorted((d.metadata["Name"], d.version) for d in distributions() if d.metadata["Name"])),
            "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "source_sha256": source_hash.hexdigest()}


class ExperimentRun:
    def __init__(self, root, config, split, preprocessing_version):
        if config.split != type(config.split).from_dict(split.config):
            raise ValueError("Run configuration differs from split manifest")
        if not preprocessing_version:
            raise ValueError("Declare a preprocessing specification version, even if pending")
        now = datetime.now(timezone.utc)
        self.run_id = f"{now:%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:12]}"
        self.path = Path(root) / self.run_id
        self.path.mkdir(parents=True, exist_ok=False)
        for folder in ("metrics", "predictions", "models", "preprocessing", "plots", "reports"):
            (self.path / folder).mkdir()
        self.metadata = {"schema_version": 1, "run_id": self.run_id, "created_utc": now.isoformat(), "seed": config.seed,
                         "split_id": split.split_id, "preprocessing_version": preprocessing_version,
                         "environment": environment_metadata(), "artifacts": {}, "evaluation": {}}
        write_json(self.path / "config.json", config.to_dict())
        split.save(self.path / "split.json")
        self._save_metadata()

    def _save_metadata(self):
        # Replace only our own mutable manifest; artifacts themselves are write-once.
        temp = self.path / "metadata.tmp"
        write_json(temp, self.metadata)
        temp.replace(self.path / "metadata.json")

    def register(self, relative_path, *, kind, model_id, hyperparameters=None):
        path = (self.path / relative_path).resolve()
        if not path.is_relative_to(self.path.resolve()) or not path.is_file():
            raise ValueError("Register an existing file inside this run")
        key = path.relative_to(self.path.resolve()).as_posix()
        if key in self.metadata["artifacts"]:
            raise ValueError("Artifact already registered")
        self.metadata["artifacts"][key] = {
            "kind": kind, "model_id": model_id, "hyperparameters": hyperparameters or {},
            "seed": self.metadata["seed"], "split_id": self.metadata["split_id"],
            "preprocessing_version": self.metadata["preprocessing_version"],
            "code_revision": self.metadata["environment"]["git_commit"],
            "source_sha256": self.metadata["environment"]["source_sha256"],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        self._save_metadata()

    def save_metrics(self, metrics, *, partition, purpose, model_id, frozen=False):
        if partition not in ("train", "validation", "test") or purpose not in ("selection", "final"):
            raise ValueError("Declare partition and evaluation purpose")
        if partition == "test" and (purpose != "final" or not frozen):
            raise ValueError("Test evaluation requires frozen model, preprocessing and threshold")
        if partition == "test" and "test" in self.metadata["evaluation"]:
            raise ValueError("Held-out test evaluation already recorded in this run")
        path = self.path / "metrics" / f"{partition}-{purpose}.json"
        write_json(path, metrics)
        self.metadata["evaluation"][partition] = {"purpose": purpose, "frozen": frozen, "model_id": model_id}
        self.register(path.relative_to(self.path), kind="metrics", model_id=model_id)
