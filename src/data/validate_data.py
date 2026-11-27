"""Validate fixed patient membership and processed patient timelines."""

import numpy as np
import pandas as pd

from src.data.load_data import DATA_DIR, load_split_manifest, processed_files
from src.features.model_inputs import CONTEXT, TARGET, VITAL_SIGNS, feature_sets

SPLIT_NAMES = {
    "Train": "train",
    "Validation": "validation",
    "Internal": "internal_test",
    "External": "external_test",
}


def check_partitions(stage="processed", *, check_rows=False):
    """Verify split membership and validate exported patient records.

    Args:
        stage (str): Export directory under the data root, typically "processed" or
            "engineered".
        check_rows (bool): Whether to inspect every record file. Otherwise, inspect the
            first file in each split after checking all patient IDs.

    Raises:
        ValueError: If assignments overlap or differ from the manifests, or a checked
            file has an invalid schema, hour sequence, measurement, or label.
        FileNotFoundError: If a required manifest or set of patient files is missing.
    """
    root = DATA_DIR / stage
    seen = set()
    for split in SPLIT_NAMES.values():
        manifest = load_split_manifest(split)
        ids = set(manifest["Patient_ID"])
        if manifest["Patient_ID"].isna().any() or len(ids) != len(manifest) or seen & ids:
            raise ValueError(f"Invalid patient IDs or overlap in {split}.")
        seen.update(ids)
        files = processed_files(root / split)
        exported = pd.read_csv(root / "manifests" / f"{split}.csv")
        if (
            {p.name.removesuffix(".csv.gz") for p in files} != ids
            or exported["Patient_ID"].isna().any()
            or len(exported) != len(ids)
            or set(exported["Patient_ID"]) != ids
        ):
            raise ValueError(f"{stage}/{split} does not match the fixed patient manifest.")

        required = {TARGET, *VITAL_SIGNS, *CONTEXT}
        if stage == "processed":
            required.update(feature_sets([f"{v}_ffill" for v in VITAL_SIGNS])["A2"])
        expected_labels = manifest.set_index("Patient_ID").get("Has_Sepsis")
        for path in files if check_rows else files[:1]:
            frame = pd.read_csv(path)
            missing = required - set(frame)
            if missing:
                raise ValueError(f"{path} is missing required columns {sorted(missing)}.")
            hours = frame["ICULOS"]
            labels = frame[TARGET]
            patient_id = path.name.removesuffix(".csv.gz")
            if frame.empty or hours.isna().any() or not hours.diff().iloc[1:].eq(1).all():
                raise ValueError(f"Invalid ICU hour order in {path}.")
            if np.isinf(frame.select_dtypes(include="number").to_numpy()).any():
                raise ValueError(f"Nonfinite measurements in {path}.")
            if (
                not labels.isin([0, 1]).all()
                or labels.diff().eq(-1).any()
                or (expected_labels is not None and labels.max() != expected_labels[patient_id])
            ):
                raise ValueError(f"Invalid sepsis label in {path}.")
        print(f"{stage}/{split}: {len(files):,} patients verified", flush=True)
