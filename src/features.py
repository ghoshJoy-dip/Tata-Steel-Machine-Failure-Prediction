"""
Feature engineering pipeline for the Tata Steel machine failure model.

Transforms raw sensor readings into the 11-column feature matrix the model expects.
This is the single source of truth for feature logic, the notebook and any
deployment code (predict.py, the Streamlit app) must both import from here,
never duplicate this logic inline, to guarantee identical behavior.
"""

import numpy as np
import pandas as pd

# NOTE: validation.py's EXPECTED_COLUMNS lists the raw input names for these
# same six fields, before renaming/derivation. Not automatically kept in sync
# with this list — if a raw name changes in _RENAME_MAP below, update both.

FEATURE_COLUMNS = [
    "air_temp_K", "process_temp_K", "rot_speed_rpm", "torque_Nm",
    "tool_wear_min", "power_W", "torque_x_wear", "temp_diff_K",
    "Type_L", "Type_M", "Type_H",
]

_RENAME_MAP = {
    "Air temperature [K]": "air_temp_K",
    "Process temperature [K]": "process_temp_K",
    "Rotational speed [rpm]": "rot_speed_rpm",
    "Torque [Nm]": "torque_Nm",
    "Tool wear [min]": "tool_wear_min",
}


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add Power, Torque x Tool wear, and Temp diff from the raw readings."""
    df = df.copy()
    df["Power [W]"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * np.pi / 60
    df["Torque x Tool wear"] = df["Torque [Nm]"] * df["Tool wear [min]"]
    df["Temp diff [K]"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    return df


def encode_type(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode Type with fixed categories (L, M, H), so output columns
    are always the same regardless of which categories appear in this batch."""
    if "Type" not in df.columns:
        return df
    df = df.copy()
    df["Type"] = pd.Categorical(df["Type"], categories=["L", "M", "H"])
    return pd.get_dummies(df, columns=["Type"], prefix="Type", dtype=int)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full pipeline: raw readings in, model-ready feature matrix out.
    
    Expects a DataFrame with columns: Type, Air temperature [K],
    Process temperature [K], Rotational speed [rpm], Torque [Nm],
    Tool wear [min]. Extra columns (Product ID, flags, etc.) are ignored,
    not dropped by name, so this works whether or not they're present.
    
    Returns a DataFrame with exactly FEATURE_COLUMNS, in that order.
    """
    df = add_derived_features(df)      # adds Power [W], Torque x Tool wear, Temp diff [K]
                                         # — reads raw bracket-named columns, writes new bracket-named ones
    df = encode_type(df)               # consumes "Type", produces Type_L/M/H
                                         # — raw column untouched otherwise

    df = df.rename(columns={
        "Power [W]": "power_W",
        "Torque x Tool wear": "torque_x_wear",
        "Temp diff [K]": "temp_diff_K",
        **_RENAME_MAP,                  # maps "Air temperature [K]" -> "air_temp_K", etc.
    })

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(...)

    return df[FEATURE_COLUMNS]          # FEATURE_COLUMNS = the 11 snake_case names