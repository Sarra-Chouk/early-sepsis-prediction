"""Small, strict, JSON-serializable experiment contracts."""
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path

DEFAULT_SEED = 42
PREDEFINED_SEEDS = (42, 123, 2026)


@dataclass(frozen=True)
class SplitConfig:
    train: float = 0.7
    validation: float = 0.2
    test: float = 0.1
    seed: int = DEFAULT_SEED
    stratify_by: tuple[str, ...] = ()
    hospital_column: str = "hospital"
    held_out_hospitals: tuple[str, ...] = ()

    def __post_init__(self):
        fractions = (self.train, self.validation, self.test)
        if any(not math.isfinite(x) or x <= 0 for x in fractions) or not math.isclose(sum(fractions), 1):
            raise ValueError("Positive split fractions must sum to one")

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        for key in ("stratify_by", "held_out_hospitals"):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)


@dataclass(frozen=True)
class TemporalConfig:
    step_hours: int = 1
    window_hours: float = 24
    target: str = "original_physionet_label"
    warning_horizon_hours: float | None = None
    graph_mode: str = "inductive"

    def __post_init__(self):
        if self.step_hours != 1 or not math.isfinite(self.window_hours) or self.window_hours <= 0:
            raise ValueError("Hourly predictions and a positive causal window are required")
        if self.target != "original_physionet_label":
            raise ValueError("Alternative targets require a separately reviewed implementation")
        if self.warning_horizon_hours is not None:
            raise ValueError("Horizon targets are pending; original labels must not be shifted")
        if self.graph_mode not in ("inductive", "transductive"):
            raise ValueError("Unknown graph mode")


@dataclass(frozen=True)
class EvaluationConfig:
    threshold: float = 0.5
    refractory_hours: float = 0
    alert_matching: str = "negative_patients"
    lead_window_hours: float | None = None

    def __post_init__(self):
        if not 0 <= self.threshold <= 1 or not math.isfinite(self.refractory_hours) or self.refractory_hours < 0:
            raise ValueError("Invalid threshold or refractory period")
        if self.alert_matching != "negative_patients":
            raise ValueError("Only explicitly defined negative-patient false alerts are supported")
        if self.lead_window_hours is not None and (not math.isfinite(self.lead_window_hours) or self.lead_window_hours <= 0):
            raise ValueError("Lead window must be positive")


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "phase0"
    seed: int = DEFAULT_SEED
    seeds: tuple[int, ...] = PREDEFINED_SEEDS
    deterministic: bool = True
    split: SplitConfig = field(default_factory=SplitConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def __post_init__(self):
        if not self.seeds or any(type(s) is not int or not 0 <= s < 2**32 for s in (*self.seeds, self.seed, self.split.seed)):
            raise ValueError("Seeds must be unsigned 32-bit integers")
        if self.seed not in self.seeds:
            raise ValueError("Active seed must be in the predefined seeds")

    def to_dict(self):
        return asdict(self)


def load_config(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    for key, cls in (("split", SplitConfig), ("temporal", TemporalConfig), ("evaluation", EvaluationConfig)):
        if key in raw:
            raw[key] = cls.from_dict(raw[key]) if key == "split" else cls(**raw[key])
    if "seeds" in raw:
        raw["seeds"] = tuple(raw["seeds"])
    return ExperimentConfig(**raw)
