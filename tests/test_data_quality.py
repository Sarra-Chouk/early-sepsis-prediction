"""Synthetic checks for diagnostic functions defined in the quality notebook.

Only function definitions are loaded. Dataset-loading cells are never executed
by these tests, so the normal test suite needs no real patient files or kernel.
"""
import ast
import csv
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd


def notebook_function(name):
    """Load one documented function without running any notebook analysis cells."""
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "notebooks/02_data_quality.ipynb").read_text(encoding="utf-8"))
    namespace = {"np": np, "pd": pd, "csv": csv, "io": io, "MISSING_TOKENS": {"", "nan"}}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                module = ast.Module(body=[node], type_ignores=[])
                exec(compile(module, "quality_notebook", "exec"), namespace)
                return namespace[name]
    raise LookupError(name)


def test_missing_runs_include_boundaries():
    """Count whole-record and boundary missing runs without filling the values."""
    missing_runs = notebook_function("missing_runs")
    assert missing_runs(np.array([True, True, False, True])).tolist() == [2, 1]
    assert missing_runs(np.array([True, True])).tolist() == [2]
    assert missing_runs(np.array([False, False])).tolist() == []


def test_parsing_separates_invalid_recorded_tokens():
    """A malformed numeric string must not become an ordinary missing measurement."""
    parse_patient = notebook_function("parse_patient")
    synthetic = b"HR|ICULOS\n80|1\ninvalid|2\nNaN|3\n"
    values, missing, issues = parse_patient(synthetic, ["HR", "ICULOS"], ["HR", "ICULOS"], "synthetic.psv")
    assert values.shape == (3, 2)
    assert missing[:, 0].tolist() == [False, False, True]
    assert issues[0]["kind"] == "nonnumeric"
    assert issues[0]["row"] == 2
    assert np.isnan(values[1, 0])


def test_schema_alignment_and_infinite_values():
    """Keep absent-schema columns distinct in structure and count infinity separately."""
    parse_patient = notebook_function("parse_patient")
    synthetic = b"ICULOS|HR\n1|inf\n2|80\n"
    values, missing, issues = parse_patient(synthetic, ["ICULOS", "HR"], ["HR", "ICULOS", "Extra"], "synthetic.psv")
    assert np.isinf(values[0, 0]) and not missing[0, 0]
    assert values[:, 1].tolist() == [1, 2]
    assert missing[:, 2].all()
    assert issues == []


def test_blank_and_comment_like_rows_are_not_silently_dropped():
    """Keep malformed source rows visible instead of skipping them as comments/blanks."""
    parse_patient = notebook_function("parse_patient")
    synthetic = b"HR|ICULOS\n#invalid|1\n\n80|3\n"
    values, missing, issues = parse_patient(synthetic, ["HR", "ICULOS"], ["HR", "ICULOS"], "synthetic.psv")
    assert len(values) == 3
    assert missing[1].all()
    kinds = []
    for issue in issues:
        kinds.append(issue["kind"])
    assert "nonnumeric" in kinds
    assert "wrong_width" in kinds


def test_gap_quantiles_use_all_interval_frequencies():
    """Use interval counts rather than treating each unique gap as equally common."""
    gap_quantile = notebook_function("gap_quantile")
    assert gap_quantile({1: 3, 24: 1}, .5) == 1
    assert gap_quantile({1: 3, 24: 1}, .95) == 24
    assert np.isnan(gap_quantile({}, .5))


def test_clock_origin_is_not_confused_with_missing_hours():
    """A later initial ICU hour is compatible with a regular observed sequence."""
    diagnose = notebook_function("clock_diagnostics")
    later_start = diagnose([2, 3, 4])
    assert later_start["unit_steps"]
    assert later_start["monotonic"]
    assert not later_start["starts_one"]
    assert not later_start["exact_one_to_n"]
    assert not diagnose([1, 3])["unit_steps"]
    assert not diagnose([1, 1])["monotonic"]
    assert not diagnose([0, 1])["valid"]
    assert not diagnose([1, np.nan])["valid"]
