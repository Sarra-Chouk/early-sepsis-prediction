
"""Shared vital-sign-only preprocessing for PhysioNet/CinC 2019 ICU data.

Run from project root:
    python -m src.preprocessing.preprocess

Reads fixed split manifests created by split.py and saves patient-level CSV.gz
files plus new processed-file manifests. Never changes raw data or split IDs.
All laboratory columns are intentionally excluded from processed model inputs.
Exact duplicates are identified across the complete RAW row before dropping labs.
Literature-based vital-sign plausibility screening is applied before forward filling.
No population median imputation or scaling is performed in this shared stage.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load_data import DATA_DIR, load_patient, load_split_manifest


# --------------------------------------------------
# 1. Preprocessing settings.
# --------------------------------------------------

VITAL_EXPIRY_HOURS = 4

# Firoozabadi & Babaeizadeh (2019), Table 1.
# DOI: 10.22489/CinC.2019.023
# Published plausibility screening bounds, not absolute physiological limits.
# Values strictly outside the bounds are converted to NaN before forward filling.
VITAL_PLAUSIBILITY_RANGES = {
    "HR": (10, 300),
    "O2Sat": (60, 100),
    "Temp": (32, 42.2),
    "SBP": (40, 280),
    "MAP": (0, 300),
    "DBP": (20, 130),
    "Resp": (5, 60),
    "EtCO2": (0, 150),
}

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

ALL_FEATURES = VITALS + STATIC_FEATURES
# LABS is defined solely to document/exclude these input columns.
# None of them are retained or used for derived features.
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
    """Verify that all required vital, demographic, and label columns exist."""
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
# 4. Flag and remove out-of-range vital-sign measurements.
# --------------------------------------------------

def filter_implausible_vitals(patient, patient_id=None):
    """Replace out-of-range vital values with NaN and preserve an audit log.

    Args:
        patient (pd.DataFrame): Numeric patient data, before forward filling.
        patient_id (str, optional): Patient identifier for the audit log.

    Returns:
        tuple: Filtered DataFrame and list of flagged-value records.
    """
    patient = patient.copy()
    flags = []

    for vital in VITALS:
        if vital not in patient.columns:
            continue

        lower, upper = VITAL_PLAUSIBILITY_RANGES[vital]
        values = pd.to_numeric(patient[vital], errors="coerce")
        invalid = values.notna() & ((values < lower) | (values > upper))

        # Record original values before replacement for reproducibility.
        invalid_rows = patient.loc[invalid, ["ICULOS", vital]]
        for _, item in invalid_rows.iterrows():
            flags.append({
                "Patient_ID": patient_id,
                "ICULOS": item["ICULOS"],
                "Vital": vital,
                "Original_Value": item[vital],
                "Lower_Limit": lower,
                "Upper_Limit": upper,
            })

        patient.loc[invalid, vital] = np.nan

    return patient, flags


# --------------------------------------------------
# 5. Identify completely missing columns.
# --------------------------------------------------

def select_training_features(train_manifest):
    """
    Retain features observed after plausibility filtering in Hospital A training.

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

        # Apply exactly the same plausibility rules before determining
        # whether a feature is 100% missing in the training partition.
        patient, _ = filter_implausible_vitals(patient)

        for feature in ALL_FEATURES:
            values = pd.to_numeric(patient[feature], errors="coerce")
            values = values.replace([np.inf, -np.inf], np.nan)
            observed_counts[feature] += int(values.notna().sum())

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
# 6. Time-aware bounded forward filling.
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
# 7. Preprocess an individual patient.
# --------------------------------------------------

def preprocess_patient(file_path, retained_features):
    """
    Preprocess a patient's records without future information.

    Args:
        file_path (Path): Original patient file.
        retained_features (list): Training-selected columns.

    Returns:
        tuple: Processed patient DataFrame, quality statistics, and flags.
    """
    patient = load_patient(file_path)

    check_columns(patient, file_path)

    original_rows = len(patient)

    # Remove ONLY completely identical RAW rows, before dropping labs.
    # Two rows different only in a lab value must NOT be deduplicated.
    patient = patient.drop_duplicates(
        keep="first"
    ).copy()

    exact_duplicates_removed = (
        original_rows - len(patient)
    )

    # Exclude all lab columns, and training-defined 100%-missing features.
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

    # Replace implausible vital measurements with NaN BEFORE calculating
    # observed flags, measurement ages, or bounded forward-filled values.
    patient, plausibility_flags = filter_implausible_vitals(
        patient,
        patient_id=file_path.stem
    )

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

    # Retain only vital signs selected from training; never process labs.
    clinical_features = []

    for feature in VITALS:
        if feature in retained_features:
            clinical_features.append(feature)

    # Create derived measurement-availability columns.
    derived_features = {}

    for feature in clinical_features:

        observed, age_hours, filled = bounded_fill(
            patient,
            feature,
            VITAL_EXPIRY_HOURS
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

    # Safety check: no laboratory values or lab-derived features remain.
    for lab in LABS:
        if lab in patient.columns:
            raise AssertionError(f"Laboratory column was retained: {lab}")
        for column in patient.columns:
            if column.startswith(f"{lab}_"):
                raise AssertionError(f"Lab-derived column was retained: {column}")

    stats = {
        "Rows_Original": original_rows,
        "Rows_Processed": len(patient),
        "Exact_Duplicates_Removed": exact_duplicates_removed,
        "Invalid_Numeric_Values_Set_To_NaN": invalid_numeric_values,
        "Out_Of_Range_Vital_Values_Set_To_NaN": len(plausibility_flags),
        "Same_Hour_Rows_Retained": same_hour_rows,
        "Same_Hour_Groups": same_hour_groups
    }

    return patient, stats, plausibility_flags


# --------------------------------------------------
# 8. Process one entire partition.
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
    all_flags = []

    for count, (_, record) in enumerate(
        manifest.iterrows(),
        start=1
    ):

        patient_id = str(record["Patient_ID"])

        patient, stats, flags = preprocess_patient(
            source_path(record["File_Path"]),
            retained_features
        )

        for flag in flags:
            flag["Split"] = split_name
            all_flags.append(flag)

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

    return quality, all_flags


# --------------------------------------------------
# 9. Run the complete preprocessing pipeline.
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
        "Laboratory features excluded by design:",
        len(LABS)
    )

    print(
        "Dropped 100%-missing vital/demographic features:",
        dropped
    )

    print(
        "Retained vital/demographic features:",
        len(retained)
    )

    # Apply the same retained columns and plausibility bounds to all splits.
    quality_records = []
    flagged_records = []

    for split_name in SPLIT_NAMES:

        print(f"Processing {split_name}...")

        split_quality, split_flags = process_split(
            split_name,
            manifests[split_name],
            retained
        )

        quality_records.extend(split_quality)
        flagged_records.extend(split_flags)

    # Save the preprocessing quality report.
    pd.DataFrame(quality_records).to_csv(
        OUTPUT_DIR / "preprocessing_quality_report.csv",
        index=False
    )

    # Save rejected measurements separately, never as model features.
    flag_columns = [
        "Split", "Patient_ID", "ICULOS", "Vital",
        "Original_Value", "Lower_Limit", "Upper_Limit"
    ]
    pd.DataFrame(flagged_records, columns=flag_columns).to_csv(
        OUTPUT_DIR / "vital_plausibility_flags.csv", index=False
    )

    ranges = []
    for vital in VITALS:
        lower, upper = VITAL_PLAUSIBILITY_RANGES[vital]
        ranges.append({
            "Vital": vital,
            "Lower_Limit": lower,
            "Upper_Limit": upper,
            "Reference": "Firoozabadi & Babaeizadeh (2019), Table 1",
            "DOI": "10.22489/CinC.2019.023"
        })
    pd.DataFrame(ranges).to_csv(
        OUTPUT_DIR / "vital_plausibility_limits.csv", index=False
    )

    print(f"Flagged out-of-range vital measurements: {len(flagged_records):,}")
    print("Remaining NaNs preserved for training-only model-input imputation.")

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