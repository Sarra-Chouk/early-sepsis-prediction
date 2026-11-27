"""
Create reproducible patient-level splits for early sepsis prediction.

Hospital A:
    70% Training
    15% Validation
    15% Internal Test

Hospital B:
    External Test (all patients)

Patient-level sepsis status is used for stratification.
No cleaning or feature engineering is performed here.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.config import SEED
from src.data.load_data import (
    get_patient_manifest,
    SPLITS_DIR
)


# --------------------------------------------------
# 1. Define split settings.
# --------------------------------------------------

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

OUTPUT_FILES = {
    "train": SPLITS_DIR / "hospital_a_train.csv",
    "validation": SPLITS_DIR / "hospital_a_validation.csv",
    "internal_test": SPLITS_DIR / "hospital_a_internal_test.csv",
    "external_test": SPLITS_DIR / "hospital_b_external_test.csv"
}


# --------------------------------------------------
# 2. Create Hospital A patient-level splits.
# --------------------------------------------------

def split_hospital_a(hospital_a):
    """Stratify Hospital A into training, validation, and internal test splits.

    Args:
        hospital_a (pd.DataFrame): Patient manifest containing "Patient_ID" and binary
            "Has_Sepsis" columns.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: Tuple of training, validation,
            and internal test DataFrames, each with a reset index.
    """
    # Sort patients to ensure reproducible input ordering.
    hospital_a = hospital_a.sort_values(
        "Patient_ID"
    ).reset_index(drop=True)

    # First split: 70% training and 30% remaining.
    train_data, remaining_data = train_test_split(
        hospital_a,
        test_size=1 - TRAIN_RATIO,
        random_state=SEED,
        stratify=hospital_a["Has_Sepsis"]
    )

    # Second split: divide the remaining patients equally.
    test_fraction = TEST_RATIO / (
        VALIDATION_RATIO + TEST_RATIO
    )

    val_data, test_data = train_test_split(
        remaining_data,
        test_size=test_fraction,
        random_state=SEED,
        stratify=remaining_data["Has_Sepsis"]
    )

    # Reset indices and return partitions.
    return (
        train_data.reset_index(drop=True),
        val_data.reset_index(drop=True),
        test_data.reset_index(drop=True)
    )


# --------------------------------------------------
# 3. Validate split integrity.
# --------------------------------------------------

def validate_splits(partitions, hospital_a, hospital_b):
    """Verify that patient assignments match the source cohorts.

    Args:
        partitions (dict[str, pd.DataFrame]): Mapping from split names to patient
            manifest DataFrames.
        hospital_a (pd.DataFrame): Complete source manifest for Hospital A, including
            sepsis status.
        hospital_b (pd.DataFrame): Complete source manifest for Hospital B.

    Raises:
        ValueError: If a partition is empty, IDs overlap, or coverage, hospital codes,
            or source records differ from the manifests.
    """
    train_data = partitions["train"]
    val_data = partitions["validation"]
    test_data = partitions["internal_test"]
    external_data = partitions["external_test"]

    # Verify no partition is empty.
    for name, partition in partitions.items():

        if partition.empty:
            raise ValueError(
                f"Partition '{name}' is empty."
            )

        if partition["Patient_ID"].duplicated().any():
            raise ValueError(
                f"Duplicate patient IDs in '{name}'."
            )

    # Combine Hospital A's internal partitions.
    internal_data = pd.concat(
        [train_data, val_data, test_data],
        ignore_index=True
    )

    # A patient must appear in only one internal partition.
    if internal_data["Patient_ID"].duplicated().any():
        raise ValueError(
            "Patient overlap detected between Hospital A splits."
        )

    # All Hospital A patients must be assigned exactly once.
    actual_ids = set(internal_data["Patient_ID"])
    expected_ids = set(hospital_a["Patient_ID"])

    if actual_ids != expected_ids:
        raise ValueError(
            "Hospital A splits do not cover all patients correctly."
        )

    # Confirm Hospital A data matches its original manifest.
    expected_a = hospital_a.set_index("Patient_ID")
    actual_a = internal_data.set_index("Patient_ID")

    for column in ["Hospital", "File_Path", "Has_Sepsis"]:

        expected_values = expected_a.loc[
            actual_a.index,
            column
        ]

        if not actual_a[column].equals(expected_values):
            raise ValueError(
                f"Hospital A split mismatch in '{column}'."
            )

    # Verify all internal patients belong to Hospital A.
    if not internal_data["Hospital"].eq("A").all():
        raise ValueError(
            "A non-Hospital A patient was found in an internal split."
        )

    # Hospital B must remain fully reserved for external testing.
    if not external_data["Hospital"].eq("B").all():
        raise ValueError(
            "External test includes non-Hospital B patients."
        )

    actual_b_ids = set(external_data["Patient_ID"])
    expected_b_ids = set(hospital_b["Patient_ID"])

    if actual_b_ids != expected_b_ids:
        raise ValueError(
            "External test does not contain all Hospital B patients."
        )

    # Verify Hospital B patient records match the source manifest.
    expected_b = hospital_b.set_index("Patient_ID")
    actual_b = external_data.set_index("Patient_ID")

    for column in ["Hospital", "File_Path"]:

        expected_values = expected_b.loc[
            actual_b.index,
            column
        ]

        if not actual_b[column].equals(expected_values):
            raise ValueError(
                f"Hospital B split mismatch in '{column}'."
            )

    print("All split validation checks passed.")


# --------------------------------------------------
# 4. Summarize the partitions.
# --------------------------------------------------

def summarize_splits(partitions):
    """Summarize patient counts and available sepsis prevalence.

    Args:
        partitions (dict[str, pd.DataFrame]): Mapping from split names to patient
            manifest DataFrames.

    Returns:
        pd.DataFrame: DataFrame with one row per split. External sepsis prevalence is
            NaN.
    """
    records = []

    partition_names = {
        "train": "Training",
        "validation": "Validation",
        "internal_test": "Internal Test",
        "external_test": "External Test"
    }

    for key, name in partition_names.items():

        partition = partitions[key]

        # Do not inspect Hospital B outcome labels.
        if key == "external_test":
            sepsis_percentage = float("nan")
        else:
            sepsis_percentage = (
                partition["Has_Sepsis"].mean() * 100
            )

        records.append({
            "Partition": name,
            "Hospital": "B" if key == "external_test" else "A",
            "Patients": len(partition),
            "Sepsis (%)": sepsis_percentage
        })

    return pd.DataFrame(records)


# --------------------------------------------------
# 5. Save new partitions.
# --------------------------------------------------

def save_splits(partitions):
    """Write patient-level split manifests to their configured CSV paths.

    Args:
        partitions (dict[str, pd.DataFrame]): Mapping from split names to patient
            manifest DataFrames.
    """
    SPLITS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, partition in partitions.items():

        output_path = OUTPUT_FILES[name]

        partition.to_csv(
            output_path,
            index=False
        )

        print(f"Saved: {output_path.name}")


# --------------------------------------------------
# 6. Load existing partitions.
# --------------------------------------------------

def load_existing_splits():
    """Load all previously saved patient assignments.

    Returns:
        dict[str, pd.DataFrame]: Mapping from split names to manifest DataFrames with
            patient IDs read as strings.
    """
    partitions = {}

    for name, file_path in OUTPUT_FILES.items():

        partitions[name] = pd.read_csv(
            file_path,
            dtype={"Patient_ID": str}
        )

    return partitions


# --------------------------------------------------
# 7. Main splitting pipeline.
# --------------------------------------------------

def main(check=False):
    """Create or reuse patient partitions and print their summary.

    Args:
        check (bool): Whether to require saved splits and validate them without writing
            outputs.

    Raises:
        FileExistsError: If only some of the expected split manifests exist.
        FileNotFoundError: If check mode is requested and all split manifests are
            absent.
    """
    print("Loading patient manifests...")

    # Hospital A labels are used for stratification.
    hospital_a = get_patient_manifest(
        "A",
        include_labels=True
    )

    # Do not inspect Hospital B labels during splitting.
    hospital_b = get_patient_manifest(
        "B",
        include_labels=False
    )

    print(f"Hospital A: {len(hospital_a):,} patients")
    print(f"Hospital B: {len(hospital_b):,} patients")

    # Check whether partitions already exist.
    existing_files = []

    for file_path in OUTPUT_FILES.values():

        if Path(file_path).exists():
            existing_files.append(file_path)

    if existing_files:

        # Avoid loading partially created partitions.
        if len(existing_files) != len(OUTPUT_FILES):
            raise FileExistsError(
                "Only some split files exist. "
                "Resolve the incomplete split directory before proceeding."
            )

        print("\nLoading previously saved partitions...")

        partitions = load_existing_splits()

        new_splits = False

    else:

        if check:
            raise FileNotFoundError("Existing patient split files are required for --check.")
        print("\nCreating new patient-level partitions...")

        train_data, val_data, test_data = split_hospital_a(
            hospital_a
        )

        partitions = {
            "train": train_data,
            "validation": val_data,
            "internal_test": test_data,
            "external_test": hospital_b.copy()
        }

        new_splits = True

    # Validate before saving or using the partitions.
    validate_splits(
        partitions,
        hospital_a,
        hospital_b
    )

    # Save only newly generated partitions.
    if new_splits:

        save_splits(partitions)

    else:

        print("Existing patient assignments were preserved.")

    # Generate the summary table.
    summary = summarize_splits(partitions)

    if not check:
        summary.to_csv(SPLITS_DIR / "split_summary.csv", index=False)

    print("\nFinal split summary:")
    print(summary.round(2).to_string(index=False))

    print(f"\nSplit directory: {SPLITS_DIR}")


if __name__ == "__main__":
    main()