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
    """
    Return patient files for the selected hospital.

    Args:
        hospital (str): 'A' or 'B'.

    Returns:
        list: Sorted patient file paths.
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
    """
    Load hourly observations for one patient.

    Args:
        file_path (str or Path): Path to the patient's PSV file.
        columns (list, optional): Columns to load.
        nrows (int, optional): Number of rows to load.

    Returns:
        pd.DataFrame: Patient's hourly observations.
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
    """
    Create a manifest containing patient information.

    Args:
        hospital (str): 'A' or 'B'.
        include_labels (bool): Whether to extract sepsis status.

    Returns:
        pd.DataFrame: Patient IDs, hospitals, file paths,
            and optionally sepsis status.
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
    """
    Load an existing patient-level split manifest.

    Args:
        split_name (str): train, validation, internal_test,
            or external_test.

    Returns:
        pd.DataFrame: Patient assignments and file paths.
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