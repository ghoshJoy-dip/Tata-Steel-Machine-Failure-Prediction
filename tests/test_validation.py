"""
Tests for src/validation.py.
"""

import sys
import os
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from validation import validate_csv, EXPECTED_COLUMNS


def _good_df():
    """A clean, valid upload, used as the baseline for most tests."""
    return pd.DataFrame({
        "Type": ["L", "M", "H"],
        "Air temperature [K]": [298.0, 298.5, 299.0],
        "Process temperature [K]": [308.0, 309.0, 310.0],
        "Rotational speed [rpm]": [1400, 1500, 1600],
        "Torque [Nm]": [40.0, 42.0, 44.0],
        "Tool wear [min]": [50, 100, 150],
    })


def test_valid_csv_passes():
    result = validate_csv(_good_df())
    assert result["valid"] is True


def test_valid_csv_returns_correctly_shaped_data():
    """The success path must return the expected columns, in the expected order."""
    result = validate_csv(_good_df())
    assert list(result["data"].columns) == EXPECTED_COLUMNS
    assert len(result["data"]) == 3


def test_extra_columns_allowed_and_dropped():
    """Extra columns (e.g. Product ID) should not cause failure, and should
    not appear in the returned data."""
    df = _good_df()
    df["Product ID"] = ["X1", "X2", "X3"]
    result = validate_csv(df)
    assert result["valid"] is True
    assert "Product ID" not in result["data"].columns


def test_duplicate_column_names_rejected():
    df = _good_df()
    df.insert(0, "Type", df["Type"])  # add a second "Type" column, nothing else changes
    result = validate_csv(df)
    assert result["valid"] is False
    assert any("Duplicate" in e for e in result["errors"])


def test_missing_required_column_rejected():
    df = _good_df().drop(columns=["Torque [Nm]"])
    result = validate_csv(df)
    assert result["valid"] is False
    assert any("Missing required column" in e and "Torque [Nm]" in e for e in result["errors"])


def test_empty_dataframe_rejected():
    df = pd.DataFrame(columns=EXPECTED_COLUMNS)
    result = validate_csv(df)
    assert result["valid"] is False
    assert any("no data rows" in e for e in result["errors"])


def test_blank_value_reported_with_correct_row_number():
    """Row 1 (index) in the DataFrame should be reported as row 3 (1-indexed + header)."""
    df = _good_df()
    df.loc[1, "Torque [Nm]"] = None
    result = validate_csv(df)
    assert result["valid"] is False
    assert any("Torque [Nm]" in e and "[3]" in e for e in result["errors"])


def test_non_numeric_value_rejected():
    df = _good_df()
    df["Rotational speed [rpm]"] = df["Rotational speed [rpm]"].astype(object)
    df.loc[0, "Rotational speed [rpm]"] = "fast"
    result = validate_csv(df)
    assert result["valid"] is False
    assert any("Rotational speed [rpm]" in e and "non-numeric" in e for e in result["errors"])


def test_invalid_type_value_rejected():
    df = _good_df()
    df.loc[2, "Type"] = "X"
    result = validate_csv(df)
    assert result["valid"] is False
    # NOTE: "['X']" matches validate_csv's exact list-formatting of bad_values
    # (via .unique().tolist()). If that formatting ever changes, this
    # assertion breaking is a cosmetic mismatch, not necessarily a logic bug.
    assert any("outside L/M/H" in e and "['X']" in e for e in result["errors"])


def test_multiple_errors_all_reported_together():
    """When several problems exist at once, all should surface, not just the first."""
    df = _good_df()
    df.loc[0, "Type"] = "Z"
    df.loc[1, "Torque [Nm]"] = None
    result = validate_csv(df)
    assert result["valid"] is False
    assert len(result["errors"]) >= 2