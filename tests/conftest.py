"""All fixtures in this suite are synthetic; no patient data are read."""
import os
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTHONHASHSEED"] = "42"
import pandas as pd
import pytest
from src.data.split_data import split_patients


@pytest.fixture
def synthetic_patients():
    return pd.DataFrame({"patient_id": [f"A:p{i:03}" for i in range(100)],
                         "hospital": ["A"] * 50 + ["B"] * 50,
                         "ever_septic": [i % 2 for i in range(100)]})


@pytest.fixture
def synthetic_split(synthetic_patients):
    return split_patients(synthetic_patients)
