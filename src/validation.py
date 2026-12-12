"""
Validation for CSV uploads before they reach build_features().

Checks structural correctness (right columns, right types, no blanks) so a
malformed upload fails with a clear, row-level message here, rather than
crashing inside build_features() or silently producing wrong predictions.
"""

import pandas as pd

# NOTE: these are the raw column names. features.py renames/derives these into
# a different set of column names (FEATURE_COLUMNS). The two lists correspond
# to the same six underlying fields but are not automatically kept in sync —
# if a raw name changes here or in features.py's _RENAME_MAP, update both.

EXPECTED_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

NUMERIC_COLUMNS = [c for c in EXPECTED_COLUMNS if c != "Type"]
VALID_TYPES = {"L", "M", "H"}


def validate_csv(df: pd.DataFrame) -> dict:
    """
    Checks an uploaded DataFrame against what build_features() expects.

    Returns a dict:
        {"valid": True, "data": df[EXPECTED_COLUMNS]}  if the file is clean, or
        {"valid": False, "errors": [...]}  with human-readable problems.

    Extra columns (e.g. Product ID) are allowed and ignored, not flagged.
    Does not modify df. Does not call build_features(). Callers should pass
    result["data"] into build_features() when result["valid"] is True.
    """
    errors = []

    # Duplicate column names break simple df["col"] indexing later, so this
    # is checked before anything else assumes each name is unique.
    dupes = df.columns[df.columns.duplicated()].unique().tolist()
    if dupes:
        errors.append(f"Duplicate column name(s) found: {dupes}")
        return {"valid": False, "errors": errors}

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"Missing required column(s): {missing}")
        # Can't check dtypes or blanks in columns that don't exist.
        return {"valid": False, "errors": errors}

    if df.empty:
        errors.append("The uploaded file has no data rows.")
        return {"valid": False, "errors": errors}

    subset = df[EXPECTED_COLUMNS]

    # Blank values, reported with spreadsheet-style row numbers
    # (header = row 1, so the first data row is row 2).
    na_mask = subset.isna()
    if na_mask.any().any():
        for col in EXPECTED_COLUMNS:
            bad_rows = subset.index[na_mask[col]].tolist()
            if bad_rows:
                display_rows = [r + 2 for r in bad_rows]
                errors.append(f"Column '{col}' has blank value(s) at row(s): {display_rows}")

    # Non-numeric values in the five numeric columns. pd.to_numeric with
    # errors="coerce" turns anything unparseable into NaN, so comparing
    # against the original (non-blank) values finds exactly the bad cells.
    for col in NUMERIC_COLUMNS:
        coerced = pd.to_numeric(subset[col], errors="coerce")
        bad_mask = coerced.isna() & subset[col].notna()
        if bad_mask.any():
            bad_rows = [r + 2 for r in subset.index[bad_mask].tolist()]
            errors.append(f"Column '{col}' has non-numeric value(s) at row(s): {bad_rows}")

    # Type values outside L/M/H. Caught explicitly because an unrecognized
    # Type silently produces an all-zero one-hot encoding downstream,
    # rather than an error.
    type_mask = subset["Type"].notna() & ~subset["Type"].isin(VALID_TYPES)
    if type_mask.any():
        bad_rows = [r + 2 for r in subset.index[type_mask].tolist()]
        bad_values = subset.loc[type_mask, "Type"].unique().tolist()
        errors.append(
            f"Column 'Type' has value(s) outside L/M/H {bad_values} at row(s): {bad_rows}"
        )

    if errors:
        return {"valid": False, "errors": errors}

    return {"valid": True, "data": subset}