"""
Tests for src/features.py.

These check that build_features() produces the exact columns and values
the notebook's pipeline produced, using hand-verified known inputs.
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from features import build_features, FEATURE_COLUMNS


@pytest.fixture
def sample_raw_row():
    """One raw input row, in the format a new, unseen machine reading would arrive as."""
    return pd.DataFrame({
        "Type": ["M"],
        "Air temperature [K]": [298.1],
        "Process temperature [K]": [308.6],
        "Rotational speed [rpm]": [1551],
        "Torque [Nm]": [42.8],
        "Tool wear [min]": [108],
    })


def test_output_has_exact_expected_columns(sample_raw_row):
    """The output must have exactly the 11 columns the model was trained on, in order."""
    result = build_features(sample_raw_row)
    assert list(result.columns) == FEATURE_COLUMNS


def test_power_calculation_is_correct(sample_raw_row):
    """Power = torque * speed * 2*pi/60 (converting rpm to rad/s)."""
    result = build_features(sample_raw_row)
    expected_power = 42.8 * 1551 * 2 * np.pi / 60
    assert result["power_W"].iloc[0] == pytest.approx(expected_power, rel=1e-6)


def test_torque_x_wear_is_correct(sample_raw_row):
    result = build_features(sample_raw_row)
    assert result["torque_x_wear"].iloc[0] == pytest.approx(42.8 * 108, rel=1e-6)


def test_temp_diff_is_correct(sample_raw_row):
    result = build_features(sample_raw_row)
    assert result["temp_diff_K"].iloc[0] == pytest.approx(308.6 - 298.1, rel=1e-6)


def test_type_encoding_fires_correct_column(sample_raw_row):
    """Type='M' should set Type_M=1 and the other two Type columns to 0."""
    result = build_features(sample_raw_row)
    assert result["Type_M"].iloc[0] == 1
    assert result["Type_L"].iloc[0] == 0
    assert result["Type_H"].iloc[0] == 0


def test_every_row_has_exactly_one_type_flag(sample_raw_row):
    """Regardless of which Type, exactly one of L/M/H should be 1, matching the
    sanity check already done in the notebook (sum across Type_L/M/H == 1)."""
    result = build_features(sample_raw_row)
    type_sum = result[["Type_L", "Type_M", "Type_H"]].sum(axis=1).iloc[0]
    assert type_sum == 1


def test_missing_product_id_and_flags_do_not_break_it(sample_raw_row):
    """A single new reading won't have Product ID or failure flags.
    The pipeline must not require them."""
    assert "Product ID" not in sample_raw_row.columns
    result = build_features(sample_raw_row)
    assert result.shape[1] == len(FEATURE_COLUMNS)


def test_handles_multiple_rows_and_all_three_types():
    """Confirms batch input (like a CSV upload) works, and all three Type
    categories produce correctly distinct one-hot columns."""
    df = pd.DataFrame({
        "Type": ["L", "M", "H"],
        "Air temperature [K]": [298.0, 298.5, 299.0],
        "Process temperature [K]": [308.0, 309.0, 310.0],
        "Rotational speed [rpm]": [1400, 1500, 1600],
        "Torque [Nm]": [40.0, 42.0, 44.0],
        "Tool wear [min]": [50, 100, 150],
    })
    result = build_features(df)
    assert len(result) == 3
    assert result.loc[0, "Type_L"] == 1 and result.loc[0, "Type_M"] == 0
    assert result.loc[1, "Type_M"] == 1 and result.loc[1, "Type_L"] == 0
    assert result.loc[2, "Type_H"] == 1 and result.loc[2, "Type_M"] == 0

def test_matches_notebook_pipeline_on_real_rows():
    """
    Confirms build_features() reproduces the actual output the notebook's
    three-step pipeline produced on real training data, row-for-row.
    Raw inputs and expected outputs below were pulled directly from the
    notebook (train_raw_snapshot and X, rows 0-4).
    """
    raw = pd.DataFrame({
        "Type": ["L", "M", "L", "L", "M"],
        "Air temperature [K]": [300.6, 302.6, 299.3, 301.0, 298.0],
        "Process temperature [K]": [309.6, 312.1, 308.5, 310.9, 309.0],
        "Rotational speed [rpm]": [1596, 1759, 1805, 1524, 1641],
        "Torque [Nm]": [36.1, 29.1, 26.5, 44.3, 35.4],
        "Tool wear [min]": [140, 200, 25, 197, 34],
    })

    expected = pd.DataFrame({
        "air_temp_K": [300.6, 302.6, 299.3, 301.0, 298.0],
        "process_temp_K": [309.6, 312.1, 308.5, 310.9, 309.0],
        "rot_speed_rpm": [1596, 1759, 1805, 1524, 1641],
        "torque_Nm": [36.1, 29.1, 26.5, 44.3, 35.4],
        "tool_wear_min": [140, 200, 25, 197, 34],
        "power_W": [6033.491523, 5360.279633, 5009.007687, 7069.965771, 6083.317183],
        "torque_x_wear": [5054.0, 5820.0, 662.5, 8727.1, 1203.6],
        "temp_diff_K": [9.0, 9.5, 9.2, 9.9, 11.0],
        "Type_L": [1, 0, 1, 1, 0],
        "Type_M": [0, 1, 0, 0, 1],
        "Type_H": [0, 0, 0, 0, 0],
    })

    result = build_features(raw)
    pd.testing.assert_frame_equal(
        result.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
        atol=1e-4,
    )