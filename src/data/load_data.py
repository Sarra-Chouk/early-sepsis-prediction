"""
Utilities for loading the PhysioNet 2019 sepsis dataset.

This module handles data access only.
It does not clean, transform, or split the data.
"""

from pathlib import Path
import pandas as pd

from src.utils.config import (
    HOSPITAL_A_DIR,
    HOSPITAL_B_DIR
)


# Identify the common data directory.
DATA_DIR = Path(HOSPITAL_A_DIR).resolve().parent.parent

SPLITS_DIR = DATA_DIR / "splits"


# --------------------------------------------------
# 1. List patient files.
# --------------------------------------------------

def list_patient_files(hospital):
    """List raw patient files for a hospital.

    Args:
        hospital (str): Hospital code, either "A" or "B".

    Returns:
        list[Path]: List of patient PSV paths in filename order.

    Raises:
        ValueError: If the hospital code is unknown.
        FileNotFoundError: If the hospital directory contains no patient files.
    """
    if hospital == "A":
        hospital_dir = HOSPITAL_A_DIR

    elif hospital == "B":
        hospital_dir = HOSPITAL_B_DIR

    else:
        raise ValueError("Hospital must be 'A' or 'B'.")

    patient_files = sorted(
        Path(hospital_dir).glob("*.psv")
    )

    if not patient_files:
        raise FileNotFoundError(
            f"No patient files found for Hospital {hospital}."
        )

    return patient_files


# --------------------------------------------------
# 2. Load an individual patient.
# --------------------------------------------------

def load_patient(file_path, columns=None, nrows=None):
    """Read hourly observations from a raw patient file.

    Args:
        file_path (str | Path): Path to the patient's pipe-delimited file.
        columns (list[str] | None): Columns to load, or None to read all columns.
        nrows (int | None): Maximum number of rows to load, or None to read the full
            stay.

    Returns:
        pd.DataFrame: DataFrame of hourly observations in file order.
    """
    patient = pd.read_csv(
        file_path,
        sep="|",
        usecols=columns,
        nrows=nrows
    )

    return patient


# --------------------------------------------------
# 3. Create a patient-level manifest.
# --------------------------------------------------

def get_patient_manifest(hospital, include_labels=True):
    """Build a patient-level manifest for one hospital.

    Args:
        hospital (str): Hospital code, either "A" or "B".
        include_labels (bool): Whether to compute sepsis status from each patient's
            hourly labels.

    Returns:
        pd.DataFrame: DataFrame with patient IDs, hospital codes, paths relative to the
            data directory, and optional sepsis status.

    Raises:
        ValueError: If the hospital code is unknown or a requested label series is empty
            or nonbinary.
        FileNotFoundError: If the hospital has no raw patient files.
    """
    patient_files = list_patient_files(hospital)

    records = []

    for file_path in patient_files:

        record = {
            "Patient_ID": file_path.stem,
            "Hospital": hospital,
            "File_Path": file_path.resolve().relative_to(
                DATA_DIR
            ).as_posix()
        }

        if include_labels:

            patient = load_patient(
                file_path,
                columns=["SepsisLabel"]
            )

            labels = patient["SepsisLabel"]

            if labels.empty or not labels.isin([0, 1]).all():
                raise ValueError(
                    f"Invalid sepsis labels: {file_path.name}"
                )

            record["Has_Sepsis"] = int(
                labels.eq(1).any()
            )

        records.append(record)

    return pd.DataFrame(records)


# --------------------------------------------------
# 4. Load saved split assignments.
# --------------------------------------------------

def load_split_manifest(split_name):
    """Load a saved patient-level split manifest.

    Args:
        split_name (str): One of "train", "validation", "internal_test", or
            "external_test".

    Returns:
        pd.DataFrame: DataFrame of patient assignments with patient IDs read as strings.

    Raises:
        ValueError: If the split name is unknown.
        FileNotFoundError: If the manifest has not been created.
    """
    split_files = {
        "train": "hospital_a_train.csv",
        "validation": "hospital_a_validation.csv",
        "internal_test": "hospital_a_internal_test.csv",
        "external_test": "hospital_b_external_test.csv"
    }

    if split_name not in split_files:
        raise ValueError(
            f"Invalid split name: {split_name}"
        )

    file_path = SPLITS_DIR / split_files[split_name]

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Split file not found: {file_path}"
        )

    return pd.read_csv(
        file_path,
        dtype={"Patient_ID": str}
    )

def processed_files(directory):
    """List processed patient files in the order used for modelling.

    Args:
        directory (str | Path): Directory containing one split's compressed patient CSV
            files.

    Returns:
        list[Path]: Patient file paths sorted by filename.

    Raises:
        FileNotFoundError: If the directory contains no matching files.
    """
    files = sorted(Path(directory).glob("*.csv.gz"))
    if not files:
        raise FileNotFoundError(f"No processed patient files in {directory}. Run preprocessing first.")
    return files


def read_processed_patient(path, columns=None):
    """Read one processed stay in ICU-hour order.

    Args:
        path (str | Path): Path to the patient's processed CSV file.
        columns (list[str] | None): Columns to read. The selection must include "ICULOS"
            when provided.

    Returns:
        pd.DataFrame: DataFrame sorted by "ICULOS", with values read as float32.
    """
    return pd.read_csv(path, dtype="float32", usecols=columns).sort_values("ICULOS")
