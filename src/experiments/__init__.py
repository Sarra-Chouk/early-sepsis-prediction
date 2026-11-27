"""Shared paths and output handling for independently runnable research stages."""

import hashlib
import json
import re
from argparse import ArgumentParser

import pandas as pd

from src.data.load_data import SPLITS_DIR, load_split_manifest, processed_files
from src.data.validate_data import SPLIT_NAMES
from src.utils.config import FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, RESULTS_DIR


def parser(description, *, training=False, replay=True):
    """Build the shared command-line argument parser for an experiment.

    Args:
        description (str): Description displayed in command help.
        training (bool): Whether to offer a PyTorch device override.
        replay (bool): Whether to offer archived notebook replay.

    Returns:
        argparse.ArgumentParser: ArgumentParser with the common run options.
    """
    p = ArgumentParser(description=description)
    p.add_argument("--run-id", default="default", help="Name of the output run (default: default).")
    if training:
        p.add_argument("--device", choices=("cpu", "cuda", "mps"), help="Override PyTorch device.")
    if replay:
        p.add_argument("--replay", action="store_true", help="Use the archived notebook artifacts.")
    return p


def run_id(args):
    """Validate and return the selected run ID.

    Args:
        args (argparse.Namespace): Parsed arguments containing run_id.

    Returns:
        str: Run ID accepted as an output directory name.

    Raises:
        ValueError: If the name does not start with an alphanumeric character or
            contains unsupported characters.
    """
    name = args.run_id
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Run ID must use letters, digits, periods, underscores or hyphens.")
    return name


def output_dirs(name, stage, *, models=False):
    """Create the result and figure directories for a run stage.

    Args:
        name (str): Run ID shared by the experiment stages.
        stage (str): Directory name for this stage.
        models (bool): Whether to create the model directory as well.

    Returns:
        tuple[Path, Path, Path]: Tuple of result, figure, and model paths. The model
            path is returned even if it was not created.

    Raises:
        FileExistsError: If the result directory or a requested model directory already
            exists.
    """
    result = RESULTS_DIR / "python_runs" / name / stage
    result.mkdir(parents=True, exist_ok=False)
    figure = FIGURES_DIR / "python_runs" / name / stage
    figure.mkdir(parents=True, exist_ok=True)
    model = MODELS_DIR / "python_runs" / name / stage
    if models:
        model.mkdir(parents=True, exist_ok=False)
    print(f"{stage} results: {result}", flush=True)
    return result, figure, model


def require(path):
    """Verify that an upstream artifact exists.

    Args:
        path (Path): Expected path to the artifact file.

    Returns:
        Path: The same path, ready to read.

    Raises:
        FileNotFoundError: If the path does not refer to a file.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Missing required artifact {path}. Run its upstream stage first.")
    return path


def read_table(directory, name):
    """Read a named CSV artifact from an experiment directory.

    Args:
        directory (Path): Directory containing the artifact.
        name (str): CSV filename stem.

    Returns:
        pd.DataFrame: DataFrame with the saved table.

    Raises:
        FileNotFoundError: If the named CSV is missing.
    """
    return pd.read_csv(require(directory / f"{name}.csv"))


def write_json(path, data):
    """Write an indented JSON artifact.

    Args:
        path (Path): Destination path with an existing parent directory.
        data (object): JSON-serializable value to write.
    """
    path.write_text(json.dumps(data, indent=2) + "\n")


def split_directories():
    """Locate and verify the four processed dataset directories.

    Returns:
        dict[str, Path]: Mapping from split display names to processed patient
            directories.

    Raises:
        ValueError: If patient filenames do not match the fixed split manifest.
        FileNotFoundError: If a required manifest or set of patient files is missing.
    """
    out = {name: PROCESSED_DIR / directory for name, directory in SPLIT_NAMES.items()}
    for name, directory in out.items():
        expected = load_split_manifest(SPLIT_NAMES[name])["Patient_ID"]
        actual = {p.name.removesuffix(".csv.gz") for p in processed_files(directory)}
        if len(expected) != len(actual) or set(expected) != actual:
            raise ValueError(f"Processed patients in {directory} differ from the fixed split.")
    return out


def split_hashes():
    """Compute checksums of the available hospital split manifests.

    Returns:
        dict[str, str]: Mapping from manifest filenames to hexadecimal SHA-256 digests.
    """
    return {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(SPLITS_DIR.glob("hospital_*.csv"))
    }
