"""Causal measurement changes and trajectory features from notebook 06."""

import numpy as np
import pandas as pd

from src.features.model_inputs import VITAL_SIGNS as vital_vars


def get_real_changes(df):
    """Compute changes between consecutive observed measurements within each patient.

    Args:
        df (pd.DataFrame): Hourly records sorted by patient and ICU hour, with raw
            vital-sign columns.

    Returns:
        pd.DataFrame: Float32 DataFrame of deltas and per-hour rates at observed rows,
            with NaN where a change or rate is unavailable.
    """
    real_changes = {}

    for vital in vital_vars:

        # Keep real measurements only; forward-filled hours are excluded.
        measured = df[vital].notna()
        real = df.loc[measured, ["PatientID", "ICULOS", vital]]

        by_patient = real.groupby("PatientID", sort=False)

        delta = by_patient[vital].diff()

        # Hours between the two measurements; repeated ICU hours give no rate.
        gap = by_patient["ICULOS"].diff().replace(0, np.nan)

        real_changes[f"{vital}_delta"] = delta
        real_changes[f"{vital}_rate_h"] = delta / gap

    return pd.DataFrame(real_changes).reindex(df.index).astype("float32")


def add_change_features(df, real_changes):
    """Carry forward the latest observed changes and derive direction and speed.

    Args:
        df (pd.DataFrame): Hourly records sorted by patient and ICU hour.
        real_changes (pd.DataFrame): Measurement deltas and rates aligned to df.

    Returns:
        pd.DataFrame: DataFrame of Group A features, including carried deltas and rates,
            rate signs, and absolute rates.
    """
    # Unmeasured hours keep the last real change instead of appearing stable.
    changes = real_changes.groupby(df["PatientID"], sort=False).ffill()

    for vital in vital_vars:
        changes[f"{vital}_direction"] = np.sign(changes[f"{vital}_rate_h"])
        changes[f"{vital}_abs_rate_h"] = changes[f"{vital}_rate_h"].abs()

    return changes


WINDOW_HOURS = 6


def rolling_within_patient(frame, patient_ids, statistic):
    """Apply a six-row trailing statistic independently to each patient.

    Args:
        frame (pd.DataFrame): Values in chronological order within each patient.
        patient_ids (pd.Series): Patient identifier for every row in frame.
        statistic (str): Name of a pandas rolling aggregation such as "mean", "std", or
            "sum".

    Returns:
        pd.DataFrame: Rolled values sorted by the original row index.
    """
    rolled = frame.groupby(patient_ids, sort=False).rolling(WINDOW_HOURS, min_periods=1)

    rolled = getattr(rolled, statistic)()

    return rolled.reset_index(level=0, drop=True).sort_index()


def add_fluctuation_features(df, real_changes):
    """Summarize recent vital-sign rates and direction reversals.

    Args:
        df (pd.DataFrame): Hourly records sorted by patient and ICU hour.
        real_changes (pd.DataFrame): Observed deltas and rates aligned to df.

    Returns:
        pd.DataFrame: DataFrame of Group B features with six-row rolling mean rates,
            standard deviations, and direction flip counts.
    """
    patient_ids = df["PatientID"]

    rates = real_changes[[f"{vital}_rate_h" for vital in vital_vars]]
    rates.columns = vital_vars

    # A flip is a rise followed by a fall, or the reverse; flat changes are skipped.
    direction = np.sign(rates).replace(0, np.nan)

    previous = direction.groupby(patient_ids, sort=False).shift()
    previous = previous.groupby(patient_ids, sort=False).ffill()

    flips = (direction.notna() & previous.notna() & (direction != previous)).astype("float32")

    # Flips stay missing until a patient's first real change.
    has_rate = rates.notna().astype("int8").groupby(patient_ids, sort=False).cummax().astype(bool)

    return pd.concat(
        [
            rolling_within_patient(rates, patient_ids, "mean").add_suffix("_rate_mean_6h"),
            rolling_within_patient(rates, patient_ids, "std").add_suffix("_rate_std_6h"),
            rolling_within_patient(flips, patient_ids, "sum")
            .where(has_rate.to_numpy())
            .add_suffix("_dir_flips_6h"),
        ],
        axis=1,
    )


trajectory_patterns = {
    "HR_up_SBP_down": ("HR", 1, "SBP", -1),
    "HR_up_Resp_up": ("HR", 1, "Resp", 1),
    "Temp_up_HR_up": ("Temp", 1, "HR", 1),
}


agreement_pairs = [("HR", "Resp"), ("HR", "SBP"), ("MAP", "SBP")]


def carried_rate(df, values):
    """Compute and carry forward the latest per-hour rate for a derived measurement.

    Args:
        df (pd.DataFrame): Hourly records sorted by patient and ICU hour.
        values (pd.Series): Derived measurement series aligned to df, with NaN where
            unavailable.

    Returns:
        pd.Series: Per-hour rates aligned to all rows, forward-filled within each
            patient.
    """
    real = df.loc[values.notna(), ["PatientID", "ICULOS"]].assign(Value=values)

    by_patient = real.groupby("PatientID", sort=False)

    rate = by_patient["Value"].diff() / by_patient["ICULOS"].diff().replace(0, np.nan)

    return rate.reindex(df.index).groupby(df["PatientID"], sort=False).ffill()


def add_relationship_features(df, real_changes, changes):
    """Describe co-movement between measured vital signs.

    Args:
        df (pd.DataFrame): Hourly records sorted by patient and ICU hour with the raw
            vital signs.
        real_changes (pd.DataFrame): Measurement changes and rates aligned to df.
        changes (pd.DataFrame): Group A features supplying carried directions.

    Returns:
        pd.DataFrame: DataFrame of Group C features with trajectory patterns, shock
            index and pulse pressure rates, and pairwise agreement.
    """
    patient_ids = df["PatientID"]
    relationships = pd.DataFrame(index=df.index)

    # Flag hours where both vital signs follow the pattern's directions.
    for name, (vital_a, sign_a, vital_b, sign_b) in trajectory_patterns.items():

        direction_a = changes[f"{vital_a}_direction"]
        direction_b = changes[f"{vital_b}_direction"]

        pattern = ((direction_a == sign_a) & (direction_b == sign_b)).astype("float32")

        relationships[name] = pattern.where(direction_a.notna() & direction_b.notna())

    # Shock index (HR / SBP) uses hours where both are measured.
    shock_index = (df["HR"] / df["SBP"]).replace([np.inf, -np.inf], np.nan)
    relationships["ShockIndex_rate_h"] = carried_rate(df, shock_index)

    # Pulse pressure (SBP − DBP) uses hours where both are measured.
    pulse_pressure = df["SBP"] - df["DBP"]
    relationships["PulsePressure_rate_h"] = carried_rate(df, pulse_pressure)

    # Share of recent hours in which both vital signs changed in the same direction.
    agreement = {}

    for vital_a, vital_b in agreement_pairs:

        rate_a = real_changes[f"{vital_a}_rate_h"]
        rate_b = real_changes[f"{vital_b}_rate_h"]

        same_direction = (np.sign(rate_a) == np.sign(rate_b)).astype("float32")

        agreement[f"{vital_a}_{vital_b}_agree_6h"] = same_direction.where(
            rate_a.notna() & rate_b.notna()
        )

    agreement = rolling_within_patient(pd.DataFrame(agreement), patient_ids, "mean")

    return pd.concat([relationships, agreement], axis=1)


def build_hourly_features(df):
    """Assemble the three hourly dynamics feature groups.

    Args:
        df (pd.DataFrame): Hourly records sorted by patient and ICU hour, including raw
            vital signs.

    Returns:
        pd.DataFrame: Float32 DataFrame of change, fluctuation, and relationship
            features aligned to df.
    """
    real_changes = get_real_changes(df)
    changes = add_change_features(df, real_changes)
    fluctuation = add_fluctuation_features(df, real_changes)
    relationships = add_relationship_features(df, real_changes, changes)

    return pd.concat([changes, fluctuation, relationships], axis=1).astype("float32")


hourly_feature_groups = {
    "A": [
        f"{vital}_{suffix}"
        for vital in vital_vars
        for suffix in ["delta", "rate_h", "direction", "abs_rate_h"]
    ],
    "B": [
        f"{vital}_{suffix}"
        for vital in vital_vars
        for suffix in ["rate_mean_6h", "rate_std_6h", "dir_flips_6h"]
    ],
    "C": (
        list(trajectory_patterns)
        + ["ShockIndex_rate_h", "PulsePressure_rate_h"]
        + [f"{a}_{b}_agree_6h" for a, b in agreement_pairs]
    ),
}


hourly_features = [col for group in hourly_feature_groups.values() for col in group]
