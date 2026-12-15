"""
Observed feature ranges from the training data, used to softly warn users
in the Streamlit app when a single-entry input falls outside what the model
was ever trained on.

This is NOT a hard block. The real, extreme tail (e.g. torque near 76.6,
rotational speed near 2886) was deliberately kept in training (see the
notebook's outlier handling section) — these are genuine, meaningful
values, not errors to be rejected. A value outside this range is unusual,
not necessarily wrong, so the app should warn, not refuse.

Source: train.describe() on the cleaned, deduplicated training data
(135,295 rows), run after duplicate removal and before feature engineering.
"""

FEATURE_RANGES = {
    "Air temperature [K]": (295.3, 304.4),
    "Process temperature [K]": (305.8, 313.8),
    "Rotational speed [rpm]": (1181, 2886),
    "Torque [Nm]": (3.8, 76.6),
    "Tool wear [min]": (0, 253),
}


def check_ranges(values: dict) -> list:
    """
    values: dict of {column_name: numeric value}, using the same raw column
            names as FEATURE_RANGES (e.g. "Torque [Nm]").

    Returns a list of warning strings, one per out-of-range field.
    Empty list means everything is within the observed training range.
    """
    warnings = []
    for col, value in values.items():
        if col not in FEATURE_RANGES:
            continue
        lo, hi = FEATURE_RANGES[col]
        if value < lo or value > hi:
            warnings.append(
                f"{col} = {value} is outside the range seen in training ({lo}–{hi})."
            )
    return warnings