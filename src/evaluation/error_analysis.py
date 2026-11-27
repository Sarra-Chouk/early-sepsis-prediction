"""Notebook 07 alarm breakdowns by patient and stay characteristics."""

import numpy as np
import pandas as pd


def patient_groups(p, features_idx):
    """Assign a patient to ICU, age, and sex categories.

    Args:
        p (dict): Patient dictionary with an "X" matrix whose first row supplies the
            grouping features.
        features_idx (dict[str, int]): Mapping from feature names to columns in the
            matrix.

    Returns:
        dict[str, str]: Mapping with the patient's "ICU type", "Age", and "Sex" groups.
    """
    first = p["X"][0]
    unit1, unit2 = first[features_idx["Unit1"]], first[features_idx["Unit2"]]
    age, gender = first[features_idx["Age"]], first[features_idx["Gender"]]
    icu = "Medical" if unit1 == 1 else "Surgical" if unit2 == 1 else "Unknown"
    age_group = "<50" if age < 50 else "50-64" if age < 65 else "65-79" if age < 80 else "80+"
    return {"ICU type": icu, "Age": age_group, "Sex": "Male" if gender == 1 else "Female"}


def group_report(patients, group_name, features_idx):
    """Summarize patient detection and false alerts by subgroup.

    Args:
        patients (list[dict]): Patient dictionaries containing "X" features, "y" labels,
            and "alarm" flags.
        group_name (str): Grouping key from patient_groups.
        features_idx (dict[str, int]): Mapping from feature names to matrix columns.

    Returns:
        pd.DataFrame: DataFrame sorted by group, with patient counts, detection rates,
            and false-alert rates.
    """
    rows = {}
    for p in patients:
        g = patient_groups(p, features_idx)[group_name]
        r = rows.setdefault(
            g,
            {
                "Patients": 0,
                "Septic": 0,
                "Caught": 0,
                "False alerts": 0,
                "Hours": 0,
                "Clean": 0,
                "Clean alarmed": 0,
            },
        )
        labels, alerts = p["y"].astype(int), p["alarm"]
        r["Patients"] += 1
        r["Hours"] += len(labels)
        if labels.any():
            r["Septic"] += 1
            first = np.argmax(labels)
            r["Caught"] += int(alerts[max(0, first - 6) : first + 7].any())
            r["False alerts"] += alerts[: max(0, first - 6)].sum()
        else:
            r["Clean"] += 1
            r["False alerts"] += alerts.sum()
            r["Clean alarmed"] += int(alerts.any())
    return pd.DataFrame(
        [
            {
                "Group": g,
                "Patients": r["Patients"],
                "Septic": r["Septic"],
                "Caught %": round(100 * r["Caught"] / max(r["Septic"], 1), 1),
                "False alarms per patient-day": round(r["False alerts"] / (r["Hours"] / 24), 2),
                "Non-septic falsely alarmed %": round(
                    100 * r["Clean alarmed"] / max(r["Clean"], 1), 1
                ),
            }
            for g, r in rows.items()
        ]
    ).sort_values("Group")


def icu_time_report(patients):
    """Summarize false-alert rates by time since ICU admission.

    Args:
        patients (list[dict]): Patient dictionaries containing "hours", "y" labels, and
            "alarm" flags.

    Returns:
        pd.DataFrame: DataFrame with false alarms per patient-day for the four ICU-hour
            bands.
    """
    bins = [
        (1, 12, "ICU hours 1-12"),
        (13, 24, "ICU hours 13-24"),
        (25, 48, "ICU hours 25-48"),
        (49, 10_000, "ICU hours 49+"),
    ]
    out = []
    for lo, hi, label in bins:
        fa = hrs = 0
        for p in patients:
            labels, alerts, hours = p["y"].astype(int), p["alarm"], p["hours"]
            in_bin = (hours >= lo) & (hours <= hi)
            if labels.any():
                first = np.argmax(labels)
                too_early = np.arange(len(labels)) < max(0, first - 6)
                fa += (alerts.astype(bool) & too_early & in_bin).sum()
            else:
                fa += (alerts.astype(bool) & in_bin).sum()
            hrs += in_bin.sum()
        out.append({"Group": label, "False alarms per patient-day": round(fa / (hrs / 24), 2)})
    return pd.DataFrame(out)
