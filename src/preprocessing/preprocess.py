
"""Shared, time-safe preprocessing for PhysioNet/CinC 2019 ICU data.

Run from project root:
    python -m src.preprocessing.preprocess

Reads fixed split manifests created by split.py and saves patient-level CSV.gz
files plus new processed-file manifests. Never changes raw data or split IDs.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load_data import DATA_DIR, load_patient, load_split_manifest


# --------------------------------------------------
# 1. Preprocessing settings.
# --------------------------------------------------

VITAL_EXPIRY_HOURS = 4
LAB_EXPIRY_HOURS = 24

VITALS = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"
]

LABS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2",
    "AST", "BUN", "Alkalinephos", "Calcium", "Chloride",
    "Creatinine", "Bilirubin_direct", "Glucose", "Lactate",
    "Magnesium", "Phosphate", "Potassium", "Bilirubin_total",
    "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen",
    "Platelets"
]

STATIC_FEATURES = [
    "Age", "Gender", "Unit1", "Unit2", "HospAdmTime"
]

ALL_FEATURES = VITALS + LABS + STATIC_FEATURES
REQUIRED_COLUMNS = ["ICULOS", "SepsisLabel"]

OUTPUT_DIR = Path(DATA_DIR) / "processed"

SPLIT_NAMES = [
    "train", "validation", "internal_test", "external_test"
]


# --------------------------------------------------
# 2. Resolve patient file paths.
# --------------------------------------------------

def source_path(file_path):
    """Resolve a patient file path relative to DATA_DIR."""
    base = Path(DATA_DIR).resolve()
    path = (base / str(file_path)).resolve()

    if not path.is_relative_to(base):
        raise ValueError(f"Path is outside DATA_DIR: {file_path}")

    if not path.is_file():
        raise FileNotFoundError(path)

    return path


# --------------------------------------------------
# 3. Validate the original schema.
# --------------------------------------------------

def check_columns(patient, path):
    """Verify that all expected PhysioNet columns exist."""
    expected = ALL_FEATURES + REQUIRED_COLUMNS

    missing = []

    for column in expected:
        if column not in patient.columns:
            missing.append(column)

    if missing:
        raise ValueError(
            f"Missing columns in {path}: {missing}"
        )


# --------------------------------------------------
# 4. Identify completely missing columns.
# --------------------------------------------------

def select_training_features(train_manifest):
    """
    Retain features observed at least once in Hospital A training.

    Args:
        train_manifest (pd.DataFrame): Training patient manifest.

    Returns:
        tuple: Retained features, dropped features, and
            feature availability summary.
    """
    observed_counts = {}

    for feature in ALL_FEATURES:
        observed_counts[feature] = 0

    total_rows = 0

    for _, record in train_manifest.iterrows():

        path = source_path(record["File_Path"])

        patient = load_patient(path)
        check_columns(patient, path)

        total_rows += len(patient)

        for feature in ALL_FEATURES:

            values = pd.to_numeric(
                patient[feature],
                errors="coerce"
            )

            values = values.replace(
                [np.inf, -np.inf],
                np.nan
            )

            observed_counts[feature] += int(
                values.notna().sum()
            )

    if total_rows == 0:
        raise ValueError(
            "The training partition contains no patient-hours."
        )

    retained = []
    dropped = []
    counts = []

    for feature in ALL_FEATURES:

        count = observed_counts[feature]

        counts.append({
            "Feature": feature,
            "Training_Patient_Hours": total_rows,
            "Observed_Training_Rows": count,
            "Missing_Training_Percent": (
                100 * (1 - count / total_rows)
            ),
            "Retained": count > 0
        })

        if count > 0:
            retained.append(feature)
        else:
            dropped.append(feature)

    return retained, dropped, pd.DataFrame(counts)


# --------------------------------------------------
# 5. Time-aware bounded forward filling.
# --------------------------------------------------

def bounded_fill(patient, feature, expiry_hours):
    """
    Forward-fill using only previous observations within expiry.

    Handles nonidentical rows with the same ICU hour without
    arbitrarily choosing between conflicting measurements.

    Args:
        patient (pd.DataFrame): One patient's hourly records.
        feature (str): Clinical measurement.
        expiry_hours (int): Maximum allowed age of carried value.

    Returns:
        tuple: Observed indicator, measurement age, filled values.
    """
    times = patient["ICULOS"]
    values = patient[feature]

    observed = values.notna()

    # Standard case: exactly one record per ICU hour.
    if not times.duplicated().any():

        last_observed_time = times.where(
            observed
        ).ffill()

        age_hours = times - last_observed_time

        filled = values.ffill().where(
            age_hours <= expiry_hours
        )

        return observed.astype("int8"), age_hours, filled

    # Special case: multiple nonidentical records at the same hour.
    by_hour = patient.groupby(
        "ICULOS",
        sort=True
    )[feature]

    unique_counts = by_hour.nunique(dropna=True)
    first_value = by_hour.first()

    hours = unique_counts.index

    recorded_hour = pd.Series(
        hours.to_numpy(dtype=float),
        index=hours
    ).where(unique_counts > 0)

    latest_recorded_hour = recorded_hour.ffill()

    # Multiple different values in the same hour are ambiguous.
    conflicting_hour = unique_counts > 1

    unambiguous_value = first_value.where(
        unique_counts == 1
    )

    # A conflict stops previous values being carried forward
    # until a new unambiguous measurement is recorded.
    conflict_segment = conflicting_hour.cumsum()

    latest_usable_value = unambiguous_value.groupby(
        conflict_segment
    ).ffill()

    # Shift by one distinct ICU hour, not one record.
    previous_hour = latest_recorded_hour.shift(1)
    previous_value = latest_usable_value.shift(1)

    age_hours = times - times.map(previous_hour)

    # A measurement recorded in the current row has age zero.
    age_hours = age_hours.where(~observed, 0.0)

    carried_value = times.map(previous_value)

    filled = values.where(
        observed,
        carried_value.where(age_hours <= expiry_hours)
    )

    return observed.astype("int8"), age_hours, filled


# --------------------------------------------------
# 6. Preprocess an individual patient.
# --------------------------------------------------

def preprocess_patient(file_path, retained_features):
    """
    Preprocess a patient's records without future information.

    Args:
        file_path (Path): Original patient file.
        retained_features (list): Training-selected columns.

    Returns:
        tuple: Processed patient DataFrame and quality statistics.
    """
    patient = load_patient(file_path)

    check_columns(patient, file_path)

    original_rows = len(patient)

    # Remove ONLY completely identical rows.
    patient = patient.drop_duplicates(
        keep="first"
    ).copy()

    exact_duplicates_removed = (
        original_rows - len(patient)
    )

    # Remove training-defined 100%-missing columns.
    kept = retained_features + REQUIRED_COLUMNS

    patient = patient[kept].copy()

    # Convert to numeric types and handle nonfinite values.
    # No unverified clinical thresholds or unit conversions.
    invalid_numeric_values = 0

    for feature in kept:

        original_values = patient[feature]

        converted = pd.to_numeric(
            original_values,
            errors="coerce"
        )

        converted = converted.replace(
            [np.inf, -np.inf],
            np.nan
        )

        invalid_numeric_values += int(
            (
                original_values.notna()
                & converted.isna()
            ).sum()
        )

        patient[feature] = converted

    # Validate mandatory columns.
    if patient["ICULOS"].isna().any():
        raise ValueError(
            f"Invalid ICU time in {file_path}"
        )

    if patient["SepsisLabel"].isna().any():
        raise ValueError(
            f"Missing sepsis label in {file_path}"
        )

    if not patient["SepsisLabel"].isin([0, 1]).all():
        raise ValueError(
            f"Non-binary sepsis label in {file_path}"
        )

    # Sort chronologically while preserving tied records.
    patient = patient.sort_values(
        "ICULOS",
        kind="stable"
    ).reset_index(drop=True)

    # Report same-hour records without dropping them.
    repeated_hours = patient["ICULOS"].duplicated(
        keep=False
    )

    same_hour_rows = int(
        repeated_hours.sum()
    )

    same_hour_groups = int(
        patient.loc[
            repeated_hours,
            "ICULOS"
        ].nunique()
    )

    # Retain only clinical measurements selected from training.
    clinical_features = []

    for feature in VITALS + LABS:
        if feature in retained_features:
            clinical_features.append(feature)

    # Create derived measurement-availability columns.
    derived_features = {}

    for feature in clinical_features:

        if feature in VITALS:
            expiry = VITAL_EXPIRY_HOURS
        else:
            expiry = LAB_EXPIRY_HOURS

        observed, age_hours, filled = bounded_fill(
            patient,
            feature,
            expiry
        )

        derived_features[f"{feature}_observed"] = observed
        derived_features[f"{feature}_age_h"] = age_hours
        derived_features[f"{feature}_ffill"] = filled

    if derived_features:

        patient = pd.concat(
            [
                patient,
                pd.DataFrame(
                    derived_features,
                    index=patient.index
                )
            ],
            axis=1
        )

    stats = {
        "Rows_Original": original_rows,
        "Rows_Processed": len(patient),
        "Exact_Duplicates_Removed": exact_duplicates_removed,
        "Invalid_Numeric_Values_Set_To_NaN": invalid_numeric_values,
        "Same_Hour_Rows_Retained": same_hour_rows,
        "Same_Hour_Groups": same_hour_groups
    }

    return patient, stats


# --------------------------------------------------
# 7. Process one entire partition.
# --------------------------------------------------

def process_split(split_name, manifest, retained_features):
    """
    Save processed patient files and their manifest.

    Args:
        split_name (str): Name of the data partition.
        manifest (pd.DataFrame): Original split manifest.
        retained_features (list): Training-selected columns.

    Returns:
        list: Per-patient quality statistics.
    """
    split_dir = OUTPUT_DIR / split_name

    split_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []
    quality = []

    for count, (_, record) in enumerate(
        manifest.iterrows(),
        start=1
    ):

        patient_id = str(record["Patient_ID"])

        patient, stats = preprocess_patient(
            source_path(record["File_Path"]),
            retained_features
        )

        # Preserve patient-level files for temporal modelling.
        output_path = (
            split_dir / f"{patient_id}.csv.gz"
        )

        patient.to_csv(
            output_path,
            index=False,
            compression="gzip"
        )

        # Update the manifest to point to the processed file.
        updated_record = record.to_dict()

        updated_record["File_Path"] = (
            output_path.relative_to(DATA_DIR).as_posix()
        )

        records.append(updated_record)

        stats["Patient_ID"] = patient_id
        stats["Split"] = split_name

        quality.append(stats)

        if count % 1000 == 0:
            print(
                f"  {split_name}: processed {count:,} patients"
            )

    # Save a separate manifest for the processed patient files.
    manifest_dir = OUTPUT_DIR / "manifests"

    manifest_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(records).to_csv(
        manifest_dir / f"{split_name}.csv",
        index=False
    )

    return quality


# --------------------------------------------------
# 8. Run the complete preprocessing pipeline.
# --------------------------------------------------

def main():
    """
    Preprocess all fixed partitions using training-only
    feature selection.
    """
    # Load the existing patient assignments.
    manifests = {}

    for split_name in SPLIT_NAMES:

        manifests[split_name] = load_split_manifest(
            split_name
        )

    # Determine which original features should be retained.
    print(
        "Checking feature availability in "
        "Hospital A training only..."
    )

    retained, dropped, availability = (
        select_training_features(
            manifests["train"]
        )
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the feature availability report.
    availability.to_csv(
        OUTPUT_DIR / "training_feature_availability.csv",
        index=False
    )

    print(
        "Dropped 100%-missing training features:",
        dropped
    )

    print(
        "Retained original features:",
        len(retained)
    )

    # Apply the same retained columns to all partitions.
    quality_records = []

    for split_name in SPLIT_NAMES:

        print(f"Processing {split_name}...")

        split_quality = process_split(
            split_name,
            manifests[split_name],
            retained
        )

        quality_records.extend(split_quality)

    # Save the preprocessing quality report.
    pd.DataFrame(quality_records).to_csv(
        OUTPUT_DIR / "preprocessing_quality_report.csv",
        index=False
    )

    print(
        "Done. Outputs saved under:",
        OUTPUT_DIR
    )

    print(
        "Original raw files and split assignments "
        "were not changed."
    )


if __name__ == "__main__":
    main()