"""Ordered model features and patient-level input representations."""

import numpy as np
import pandas as pd

from src.data.load_data import processed_files, read_processed_patient

VITAL_SIGNS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
CONTEXT = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
TARGET = "SepsisLabel"
HISTORY_SUFFIXES = [
    "mean_6h",
    "min_6h",
    "max_6h",
    "mean_24h",
    "min_24h",
    "max_24h",
    "mean_since_admission",
    "change_from_first",
    "count_24h",
]


def feature_sets(columns):
    """Define the ordered A1, A2, B1, and B2 model inputs.

    Args:
        columns (Iterable[str]): Available processed columns, with vital-sign order
            inferred from the "_ffill" names.

    Returns:
        dict[str, list[str]]: Mapping from model approach to its ordered feature names.
    """
    clinical = [col.removesuffix("_ffill") for col in columns if col.endswith("_ffill")]
    a1 = clinical + CONTEXT
    a2 = a1 + [f"{v}_{suffix}" for suffix in ("ffill", "observed", "age_h") for v in clinical]
    history = [f"{v}_{suffix}" for suffix in HISTORY_SUFFIXES for v in clinical]
    return {"A1": a1, "A2": a2, "B1": a1 + history, "B2": a2 + history}


def graph_schema(columns, hourly_variant=None):
    """Define the feature layout and index groups for a vital-sign graph.

    Args:
        columns (Iterable[str]): Processed column names used to derive the original A2
            layout when hourly_variant is None.
        hourly_variant (str | None): None for the original layout, "Without" for
            node-first base features, or "With" to include hourly dynamics.

    Returns:
        tuple[list[str], list[list[int]], list[int]]: Tuple of ordered feature names,
            per-vital feature indices, and context feature indices.
    """
    suffixes = ("ffill", "observed", "age_h")
    other = CONTEXT
    if hourly_variant == "With":
        from src.features.hourly_dynamics import hourly_feature_groups

        suffixes += (
            "delta",
            "rate_h",
            "direction",
            "abs_rate_h",
            "rate_mean_6h",
            "rate_std_6h",
            "dir_flips_6h",
        )
        other = CONTEXT + hourly_feature_groups["C"]
    nodes = [[v] + [f"{v}_{suffix}" for suffix in suffixes] for v in VITAL_SIGNS]
    node_columns = [col for group in nodes for col in group]
    if hourly_variant is not None:
        features = node_columns + other
    else:
        features = feature_sets(columns)["A2"]
        other = [col for col in features if col not in node_columns]
    return (
        features,
        [[features.index(col) for col in group] for group in nodes],
        [features.index(col) for col in other],
    )


def load_table(directory):
    """Combine a split's processed patients into one hourly table.

    Args:
        directory (str | Path): Directory containing the processed patient CSV files.

    Returns:
        pd.DataFrame: DataFrame in patient file and ICU-hour order, with integer
            "PatientID" values based on file order.
    """
    patients = []
    for patient_id, path in enumerate(processed_files(directory)):
        frame = read_processed_patient(path)
        frame["PatientID"] = patient_id
        patients.append(frame)
    return pd.concat(patients, ignore_index=True)


def load_sequences(directory, columns):
    """Load processed patient inputs and labels as arrays.

    Args:
        directory (str | Path): Directory containing the processed patient CSV files.
        columns (list[str]): Ordered list of model input feature names.

    Returns:
        list[tuple[np.ndarray, np.ndarray]]: List of (features, labels) NumPy array
            pairs, one per patient in filename order.
    """
    patients = []
    for path in processed_files(directory):
        df = read_processed_patient(path, columns=columns + [TARGET, "ICULOS"])
        patients.append((df[columns].to_numpy(), df[TARGET].to_numpy()))
    return patients


def table_sequences(frame, columns):
    """Convert a patient-ordered table to per-patient arrays.

    Args:
        frame (pd.DataFrame): Hourly records with contiguous rows per "PatientID" and a
            sepsis label column.
        columns (list[str]): Ordered model feature columns.

    Returns:
        list[tuple[np.ndarray, np.ndarray]]: List of float32 (features, labels) arrays
            in patient encounter order.
    """
    lengths = frame.groupby("PatientID", sort=False).size().to_numpy()
    offsets = np.cumsum(lengths)[:-1]
    return list(
        zip(
            np.split(frame[columns].to_numpy(dtype="float32"), offsets),
            np.split(frame[TARGET].to_numpy(dtype="float32"), offsets),
        )
    )


def add_history(df, clinical_vars=VITAL_SIGNS):
    """Append causal baseline history features for one patient.

    Args:
        df (pd.DataFrame): Hourly patient table with "ICULOS" and the requested vital
            signs.
        clinical_vars (list[str]): Ordered names of raw vital measurements to summarize.

    Returns:
        pd.DataFrame: DataFrame in ICU-hour order containing the original columns and
            float32 6h, 24h, and admission-to-date history features.
    """
    df = df.sort_values("ICULOS").reset_index(drop=True)

    raw = df[clinical_vars].copy()
    raw.index = pd.to_timedelta(df["ICULOS"], unit="h")

    history = []

    # Recent history: 6h and 24h
    for hours in [6, 24]:

        window = raw.rolling(f"{hours}h", min_periods=1)

        history.append(window.mean().add_suffix(f"_mean_{hours}h"))
        history.append(window.min().add_suffix(f"_min_{hours}h"))
        history.append(window.max().add_suffix(f"_max_{hours}h"))

    # Entire available history
    history.append(raw.expanding().mean().add_suffix("_mean_since_admission"))

    first = raw.where(raw.notna().cumsum().eq(1)).ffill()

    history.append((raw.ffill() - first).add_suffix("_change_from_first"))

    # Measurement frequency
    history.append(raw.rolling("24h", min_periods=1).count().add_suffix("_count_24h"))

    history = pd.concat(history, axis=1)
    history = history.reset_index(drop=True).astype("float32")

    return pd.concat([df, history], axis=1)


def history_features_fast(df, clinical_vars=VITAL_SIGNS):
    """Compute the B2 history features for all patients together.

    Uses the same feature definitions as add_history, with windows reset for each
    patient.

    Args:
        df (pd.DataFrame): Hourly table in patient ID and ICU-hour order.
        clinical_vars (list[str]): Ordered names of raw vital measurements to summarize.

    Returns:
        pd.DataFrame: Float32 DataFrame of history columns aligned to the input rows.

    Raises:
        AssertionError: If the patient IDs are not in increasing order.
    """
    assert df["PatientID"].is_monotonic_increasing, "Rows must be sorted by patient."

    patient_ids = df["PatientID"].to_numpy()

    raw = df[clinical_vars].copy()
    raw.index = pd.to_timedelta(df["ICULOS"], unit="h")

    by_patient = raw.groupby(patient_ids, sort=False)

    history = []

    # Recent history: 6h and 24h
    for hours in [6, 24]:

        window = by_patient.rolling(f"{hours}h", min_periods=1)

        history.append(window.mean().add_suffix(f"_mean_{hours}h"))
        history.append(window.min().add_suffix(f"_min_{hours}h"))
        history.append(window.max().add_suffix(f"_max_{hours}h"))

    # Entire available history
    history.append(by_patient.expanding().mean().add_suffix("_mean_since_admission"))

    seen = raw.notna().groupby(patient_ids, sort=False).cumsum()
    first = raw.where(seen.eq(1)).groupby(patient_ids, sort=False).ffill()
    last = by_patient.ffill()

    history.append((last - first).add_suffix("_change_from_first"))

    # Measurement frequency
    history.append(by_patient.rolling("24h", min_periods=1).count().add_suffix("_count_24h"))

    # Align every block with df's rows by position.
    history = pd.concat([block.reset_index(drop=True) for block in history], axis=1)
    history.index = df.index

    return history.astype("float32")
