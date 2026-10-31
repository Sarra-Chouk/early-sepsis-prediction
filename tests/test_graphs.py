import pandas as pd
import pytest
from src.graphs.policy import graph_observations
from src.utils.config import TemporalConfig


def test_graph_partition_and_outcome_guards(synthetic_split):
    s = synthetic_split
    pid = s.train[0]
    synthetic = pd.DataFrame({"patient_id": [pid, pid], "observation_hour": [1, 2],
                              "available_hour": [1, 2], "HR": [80, 90], "SepsisLabel": [0, 1]})
    kwargs = dict(observations=synthetic, split=s, partition="train", prediction_hour=1,
                  features=["HR"], config=TemporalConfig())
    assert graph_observations(patient_ids=[pid], **kwargs)[pid].HR.tolist() == [80]
    with pytest.raises(ValueError):
        graph_observations(patient_ids=[s.test[0]], **kwargs)
    kwargs["config"] = TemporalConfig(graph_mode="transductive")
    with pytest.raises(ValueError):
        graph_observations(patient_ids=[pid], **kwargs)
