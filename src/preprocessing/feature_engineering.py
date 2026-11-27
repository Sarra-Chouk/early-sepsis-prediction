"""Create time-safe, vital-sign-only features for PhysioNet/CinC 2019.

Run from the project root:
    python -m src.preprocessing.feature_engineering

Input:  data/processed/manifests/{split}.csv and processed patient .csv.gz
Output: data/engineered/{split}/{Patient_ID}.csv.gz
        data/engineered/manifests/{split}.csv
        data/engineered/feature_catalog.csv
        data/engineered/feature_availability_train.csv

Each original processed row is preserved, including nonidentical same-hour rows.
The same ICU-hour features are attached to all rows with that ICU hour. Only
current/past observations are used; SepsisLabel is carried through unchanged.
No GCN/GAT graph, median imputation, scaling, target transformation, or
resampling is performed. Implausible raw vital values were set to NaN during
preprocess.py before historical/relationship features are computed.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load_data import DATA_DIR
from src.preprocessing.preprocess import LABS, VITALS  # LABS only for exclusion checks


# -------------------------------------------------------------------
# 1. Shared, model-independent feature settings.
# -------------------------------------------------------------------

WINDOWS_HOURS = (6, 12)
SPLITS = ("train", "validation", "internal_test", "external_test")
PROCESSED_DIR = Path(DATA_DIR) / "processed"
ENGINEERED_DIR = Path(DATA_DIR) / "engineered"

# Pairwise time-varying correlations from actual observations, NOT filled
# values. The small set of pairs follows the vital-sign EDA focus.
CORRELATION_PAIRS = (
    ("SBP", "DBP"),
    ("SBP", "MAP"),
    ("MAP", "DBP"),
    ("HR", "Resp"),
)
MIN_CORRELATION_PAIRS = 3


# -------------------------------------------------------------------
# 2. Read processed patient files (not original PSV files).
# -------------------------------------------------------------------

def read_processed_manifest(split):
    """Load the processed patient manifest for a dataset split.

    Args:
        split (str): One of "train", "validation", "internal_test", or "external_test".

    Returns:
        pd.DataFrame: DataFrame containing patient metadata and processed file paths.

    Raises:
        ValueError: If the split is unknown or the manifest has invalid IDs or lacks
            required metadata.
        FileNotFoundError: If the processed manifest is missing.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")

    path = PROCESSED_DIR / "manifests" / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing processed manifest: {path}. Run preprocess.py first."
        )

    manifest = pd.read_csv(path, dtype={"Patient_ID": str})

    if manifest.empty or manifest["Patient_ID"].duplicated().any():
        raise ValueError(f"Empty or duplicated patient IDs in {path}")

    for required in ("Patient_ID", "File_Path", "Hospital"):
        if required not in manifest.columns:
            raise ValueError(f"Missing {required} in {path}")

    return manifest


def resolve_processed_path(file_path):
    """Resolve a patient export path within the processed data directory.

    Args:
        file_path (str | Path): Processed patient path from the manifest, relative to
            the data root.

    Returns:
        Path: Verified absolute path to the processed file.

    Raises:
        FileNotFoundError: If the path does not identify a file inside the processed
            directory.
    """
    base = Path(DATA_DIR).resolve()
    allowed = PROCESSED_DIR.resolve()
    path = (base / str(file_path)).resolve()

    if not path.is_relative_to(allowed) or not path.is_file():
        raise FileNotFoundError(f"Invalid processed patient file: {file_path}")

    return path


# -------------------------------------------------------------------
# 3. Build one unambiguous clinical snapshot per distinct ICU hour.
# -------------------------------------------------------------------

def hourly_measurements(patient, clinical_features):
    """Derive one observed and available measurement per distinct ICU hour.

    A unique observed value takes precedence. With no observation, use an unambiguous
    bounded forward fill. Conflicting observations are represented by NaN, and the
    original rows are preserved.

    Args:
        patient (pd.DataFrame): Processed rows for one patient.
        clinical_features (list[str]): Names of retained vital signs with matching
            "_ffill" columns.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Tuple of raw observed and available value
            DataFrames indexed by distinct ICU hours.
    """
    grouped = patient.groupby("ICULOS", sort=True)
    raw_first = grouped[clinical_features].first()
    raw_unique = grouped[clinical_features].nunique(dropna=True)

    filled_columns = []
    for feature in clinical_features:
        filled_columns.append(f"{feature}_ffill")

    fill_first = grouped[filled_columns].first()
    fill_unique = grouped[filled_columns].nunique(dropna=True)

    hourly_raw = pd.DataFrame(index=raw_first.index)
    hourly_available = pd.DataFrame(index=raw_first.index)

    for feature in clinical_features:
        raw_value = raw_first[feature]
        raw_count = raw_unique[feature]
        fill_name = f"{feature}_ffill"

        # Multiple different measurements at one time are ambiguous.
        unambiguous_raw = raw_value.where(raw_count == 1)
        unambiguous_fill = fill_first[fill_name].where(
            fill_unique[fill_name] == 1
        )

        available = unambiguous_raw.copy()
        no_observation = raw_count == 0
        available.loc[no_observation] = unambiguous_fill.loc[no_observation]

        hourly_raw[feature] = unambiguous_raw
        hourly_available[feature] = available

    return hourly_raw, hourly_available


# -------------------------------------------------------------------
# 4. Compute historical summaries and trends.
# -------------------------------------------------------------------

def create_hourly_features(hourly_raw, hourly_available, vital_features):
    """Compute causal history and relationship features at each unique ICU hour.

    Each window includes the current hour and excludes its left boundary. Rolling means,
    minima, maxima, and standard deviations use available values. Counts, changes,
    correlations, and expanding means use raw observations.

    Args:
        hourly_raw (pd.DataFrame): DataFrame of truly observed measurements indexed by
            distinct ICU hours.
        hourly_available (pd.DataFrame): Aligned DataFrame of observed or bounded
            forward-filled values.
        vital_features (list[str]): Retained vital-sign columns to summarize.

    Returns:
        pd.DataFrame: DataFrame of history and relationship features indexed by ICU
            hour.

    Raises:
        ValueError: If the ICU hours are nonfinite or not strictly increasing.
    """
    times = hourly_raw.index.to_numpy(dtype=float)
    if not np.isfinite(times).all():
        raise ValueError("ICULOS must contain only finite hours.")
    if np.any(np.diff(times) <= 0):
        raise ValueError("Hourly view must be strictly chronological.")

    n_hours = len(times)
    results = pd.DataFrame(index=hourly_raw.index)
    new_columns = {}

    # History-wide mean of actual observations, up to the current hour.
    # This provides a causal vital-sign history representation for GNN users.
    cumulative_means = hourly_raw.expanding(min_periods=1).mean()
    for feature in hourly_raw.columns:
        new_columns[f"{feature}_history_mean"] = (
            cumulative_means[feature].to_numpy(dtype=float)
        )

    observed_arrays = {}
    available_arrays = {}
    for vital in vital_features:
        observed_arrays[vital] = hourly_raw[vital].to_numpy(dtype=float)
        available_arrays[vital] = hourly_available[vital].to_numpy(dtype=float)

    # Each window includes (t - window, t], not the entire patient stay.
    for window in WINDOWS_HOURS:
        start_positions = np.searchsorted(
            times, times - window, side="right"
        )

        for vital in vital_features:
            prefix = f"{vital}"
            mean = np.full(n_hours, np.nan)
            minimum = np.full(n_hours, np.nan)
            maximum = np.full(n_hours, np.nan)
            standard_deviation = np.full(n_hours, np.nan)
            change_per_hour = np.full(n_hours, np.nan)
            observation_count = np.zeros(n_hours, dtype=np.int16)

            available = available_arrays[vital]
            raw = observed_arrays[vital]

            for i in range(n_hours):
                first = start_positions[i]

                # Available readings: can include bounded forward-fills.
                current_values = available[first:i + 1]
                valid_values = current_values[np.isfinite(current_values)]

                if valid_values.size > 0:
                    mean[i] = valid_values.mean()
                    minimum[i] = valid_values.min()
                    maximum[i] = valid_values.max()

                if valid_values.size >= 2:
                    standard_deviation[i] = valid_values.std(ddof=1)

                # Only truly observed values define a change/trend.
                raw_values = raw[first:i + 1]
                local_positions = np.flatnonzero(np.isfinite(raw_values))
                observation_count[i] = len(local_positions)

                if len(local_positions) >= 2:
                    initial_position = first + local_positions[0]
                    final_position = first + local_positions[-1]
                    elapsed = times[final_position] - times[initial_position]

                    if elapsed > 0:
                        change_per_hour[i] = (
                            raw[final_position] - raw[initial_position]
                        ) / elapsed

            suffix = f"_{window}h"
            new_columns[f"{prefix}_mean{suffix}"] = mean
            new_columns[f"{prefix}_min{suffix}"] = minimum
            new_columns[f"{prefix}_max{suffix}"] = maximum
            new_columns[f"{prefix}_std{suffix}"] = standard_deviation
            new_columns[f"{prefix}_change_per_hour{suffix}"] = change_per_hour
            new_columns[f"{prefix}_obs_count{suffix}"] = observation_count

        # Optional descriptive feature: observed within-patient correlation.
        # No correlations are calculated from imputed/forward-filled values.
        for left, right in CORRELATION_PAIRS:
            if left not in vital_features or right not in vital_features:
                continue

            correlations = np.full(n_hours, np.nan)
            x = observed_arrays[left]
            y = observed_arrays[right]

            for i in range(n_hours):
                first = start_positions[i]
                x_window = x[first:i + 1]
                y_window = y[first:i + 1]
                paired = np.isfinite(x_window) & np.isfinite(y_window)

                if paired.sum() < MIN_CORRELATION_PAIRS:
                    continue

                xx = x_window[paired]
                yy = y_window[paired]

                if np.std(xx) == 0 or np.std(yy) == 0:
                    continue

                correlations[i] = np.corrcoef(xx, yy)[0, 1]

            new_columns[f"{left}_{right}_corr_{window}h"] = correlations

    # Same-time physiological relationships use *available* values, not
    # labels. Invalid denominators produce NaN instead of infinite values.
    if "SBP" in vital_features and "DBP" in vital_features:
        new_columns["pulse_pressure"] = (
            hourly_available["SBP"].to_numpy(dtype=float)
            - hourly_available["DBP"].to_numpy(dtype=float)
        )

    if "HR" in vital_features and "SBP" in vital_features:
        sbp = hourly_available["SBP"].to_numpy(dtype=float)
        hr = hourly_available["HR"].to_numpy(dtype=float)
        shock_index = np.full(n_hours, np.nan)
        valid = np.isfinite(hr) & np.isfinite(sbp) & (sbp > 0)
        shock_index[valid] = hr[valid] / sbp[valid]
        new_columns["shock_index"] = shock_index

    results = pd.DataFrame(new_columns, index=hourly_raw.index)
    return results


# -------------------------------------------------------------------
# 5. Engineer one patient, preserving all existing rows and labels.
# -------------------------------------------------------------------

def engineer_patient(patient):
    """Add chronological features while preserving patient rows and labels.

    Args:
        patient (pd.DataFrame): Processed hourly table for one patient.

    Returns:
        tuple[pd.DataFrame, list[str]]: Tuple of the augmented patient table and the
            ordered list of new columns.

    Raises:
        ValueError: If the patient table is empty or has missing or invalid required
            data.
        AssertionError: If the transformation changes the row count or sepsis labels.
    """
    if patient.empty:
        raise ValueError("Cannot engineer features for an empty patient.")

    for required in ("ICULOS", "SepsisLabel"):
        if required not in patient.columns:
            raise ValueError(f"Missing required column: {required}")

    original_n = len(patient)

    patient = patient.copy()
    patient["ICULOS"] = pd.to_numeric(
        patient["ICULOS"], errors="raise"
    )
    if not np.isfinite(patient["ICULOS"]).all():
        raise ValueError("ICULOS contains invalid timestamps.")

    # Preserve nonidentical same-hour rows without picking a 'last' one.
    patient = patient.sort_values("ICULOS", kind="stable").reset_index(drop=True)

    # Reject stale inputs from the old lab-inclusive preprocessing run.
    for lab in LABS:
        if lab in patient.columns:
            raise ValueError(
                f"Found laboratory column {lab}. Rerun preprocess.py before "
                "feature_engineering.py to remove laboratory measurements."
            )
        for column in patient.columns:
            if column.startswith(f"{lab}_"):
                raise ValueError(
                    f"Found lab-derived column {column}. Rerun preprocess.py first."
                )

    vital_features = []
    for feature in VITALS:
        if feature in patient.columns:
            vital_features.append(feature)

    if not vital_features:
        raise ValueError("No retained vital-sign measurements found.")

    for feature in vital_features:
        if f"{feature}_ffill" not in patient.columns:
            raise ValueError(f"Missing {feature}_ffill; run preprocess.py first.")

    hourly_raw, hourly_available = hourly_measurements(
        patient, vital_features
    )
    hourly_features = create_hourly_features(
        hourly_raw, hourly_available, vital_features
    )

    # Join only newly created columns. Patient original rows remain intact.
    engineered = patient.join(hourly_features, on="ICULOS", validate="m:1")
    new_feature_names = list(hourly_features.columns)

    # Teammate's proposed demographic/administrative features. No future
    # measurements or labels are involved; keep base columns unchanged.
    if "Age" in engineered.columns:
        engineered["Age_topcoded"] = (
            engineered["Age"] == 100
        ).astype("int8")
        new_feature_names.append("Age_topcoded")

    if "HospAdmTime" in engineered.columns:
        engineered["hospital_elapsed_hours"] = (
            engineered["ICULOS"] - engineered["HospAdmTime"]
        )
        new_feature_names.append("hospital_elapsed_hours")

    if len(engineered) != original_n:
        raise AssertionError("Feature engineering changed the row count.")

    # Labels are copied, not transformed, shifted or used for features.
    if not engineered["SepsisLabel"].equals(
        patient["SepsisLabel"]
    ):
        raise AssertionError("Feature engineering changed sepsis labels.")

    return engineered, new_feature_names


# -------------------------------------------------------------------
# 6. Save all patient files and produce reusable manifests.
# -------------------------------------------------------------------

def feature_group(name):
    """Classify an engineered column for the feature catalog.

    Args:
        name (str): Name of the engineered feature.

    Returns:
        str: Human-readable feature group.
    """
    if name.endswith("_history_mean"):
        return "Patient history"
    if "_corr_" in name or name in ("shock_index", "pulse_pressure"):
        return "Physiological relationship"
    if "_obs_count_" in name:
        return "Measurement frequency"
    if "_change_per_hour_" in name:
        return "Temporal trend"
    if name.endswith("_6h") or name.endswith("_12h"):
        return "Historical vital statistics"
    return "Demographic or administrative"


def process_split(split, manifest, reference_columns=None):
    """Engineer one dataset split and write patient files and an export manifest.

    Args:
        split (str): Dataset split name.
        manifest (pd.DataFrame): Patient manifest containing processed input paths.
        reference_columns (list[str] | None): Expected output column order, or None to
            infer it from the first patient.

    Returns:
        tuple[list[str], list[str], dict[str, int], int]: Tuple of the output schema,
            list of new features, training nonmissing counts, and number of training
            rows counted.

    Raises:
        ValueError: If feature names or output columns differ between patients or from
            the reference schema.
    """
    out_dir = ENGINEERED_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_records = []
    available_counts = {}
    total_rows = 0
    feature_names = None

    for count, (_, record) in enumerate(manifest.iterrows(), start=1):
        path = resolve_processed_path(record["File_Path"])
        patient = pd.read_csv(path)
        engineered, new_features = engineer_patient(patient)

        if feature_names is None:
            feature_names = new_features
        elif new_features != feature_names:
            raise ValueError(
                f"Inconsistent engineered features for patient {record['Patient_ID']}"
            )

        if reference_columns is not None:
            if list(engineered.columns) != reference_columns:
                raise ValueError(
                    f"Schema mismatch in {split}, patient {record['Patient_ID']}"
                )

        patient_id = str(record["Patient_ID"])
        out_path = out_dir / f"{patient_id}.csv.gz"
        engineered.to_csv(out_path, index=False, compression="gzip")

        new_record = record.to_dict()
        new_record["File_Path"] = (
            out_path.relative_to(DATA_DIR).as_posix()
        )
        manifest_records.append(new_record)

        if split == "train":
            total_rows += len(engineered)
            for name in new_features:
                nonmissing = int(engineered[name].notna().sum())
                if name not in available_counts:
                    available_counts[name] = 0
                available_counts[name] += nonmissing

        if count % 1000 == 0:
            print(f"  {split}: engineered {count:,} patients")

        if reference_columns is None:
            reference_columns = list(engineered.columns)

    manifest_dir = ENGINEERED_DIR / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifest_records).to_csv(
        manifest_dir / f"{split}.csv", index=False
    )

    print(f"  {split}: completed {len(manifest_records):,} patients")
    return reference_columns, feature_names, available_counts, total_rows


def main():
    """Export engineered features and training availability for the fixed splits."""
    manifests = {}
    for split in SPLITS:
        manifests[split] = read_processed_manifest(split)

    ENGINEERED_DIR.mkdir(parents=True, exist_ok=True)

    print("Creating time-safe vital-sign features...")
    expected_columns = None
    train_features = None
    training_counts = {}
    training_total_rows = 0

    for split in SPLITS:
        print(f"Processing {split}...")
        columns, names, counts, rows = process_split(
            split, manifests[split], expected_columns
        )
        if expected_columns is None:
            expected_columns = columns
            train_features = names
            training_counts = counts
            training_total_rows = rows

    if train_features is None:
        raise ValueError("No engineered features were created.")

    catalog = []
    for feature in train_features:
        catalog.append({
            "Feature": feature,
            "Group": feature_group(feature),
        })
    pd.DataFrame(catalog).to_csv(
        ENGINEERED_DIR / "feature_catalog.csv", index=False
    )

    availability = []
    for feature in train_features:
        observed = training_counts[feature]
        availability.append({
            "Feature": feature,
            "Group": feature_group(feature),
            "Observed_Training_Rows": observed,
            "Training_Rows": training_total_rows,
            "Available_Percent": (
                100 * observed / training_total_rows
            ),
        })
    pd.DataFrame(availability).to_csv(
        ENGINEERED_DIR / "feature_availability_train.csv", index=False
    )

    print(f"Engineered features per patient-hour: {len(train_features)}")
    print(f"Saved outputs under: {ENGINEERED_DIR}")
    print("Raw/processed files, fixed splits, and labels were preserved.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing outputs without writing.")
    args = parser.parse_args()
    if args.check:
        from src.data.validate_data import check_partitions

        check_partitions("engineered", check_rows=True)
    else:
        main()
