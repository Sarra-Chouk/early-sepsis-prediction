"""All fixtures in this suite are synthetic; no patient data are read."""
import os
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTHONHASHSEED"] = "42"
import pandas as pd
import pytest
from src.data.split_data import split_patients


@pytest.fixture
def synthetic_patients():
    """Create a synthetic patient registry with two hospitals and balanced labels."""
    patient_ids = []
    labels = []
    for index in range(100):
        patient_ids.append(f"A:p{index:03}")
        labels.append(index % 2)
    return pd.DataFrame({"patient_id": patient_ids,
                         "hospital": ["A"] * 50 + ["B"] * 50,
                         "ever_septic": labels})


@pytest.fixture
def synthetic_split(synthetic_patients):
    """Partition only the synthetic registry using the default patient-level rules."""
    return split_patients(synthetic_patients)
