"""
Drift monitoring: compares a new batch of feature values against the
training distribution using Population Stability Index (PSI), per feature.

PSI thresholds (standard rule of thumb):
  < 0.1  -> OK, no meaningful shift
  0.1-0.25 -> MODERATE, worth watching
  > 0.25 -> SIGNIFICANT, distribution has meaningfully changed

Run standalone (not wired into the Streamlit app) against a new batch of
data to check whether it still resembles what the model was trained on.
Ties to the grouped-CV finding: new/unseen product types showed a measurable
performance drop, this is the cheap, ongoing check for that same risk.
"""

import os
import csv
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional

LOG_PATH = "monitoring/drift_log.csv"

FEATURES_TO_CHECK = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def calculate_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """
    PSI between two distributions of the same feature.
    Bin edges are defined from `expected` (training data), then both
    `expected` and `actual` are measured against those same edges.
    """
    bin_edges = np.percentile(expected, np.linspace(0, 100, bins + 1))
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    bin_edges = np.unique(bin_edges).tolist()  # guards against duplicate edges from skewed data

    expected_counts = pd.cut(expected, bins=bin_edges).value_counts(sort=False)
    actual_counts = pd.cut(actual, bins=bin_edges).value_counts(sort=False)

    expected_pct = (expected_counts / len(expected)).replace(0, 1e-6)
    actual_pct = (actual_counts / len(actual)).replace(0, 1e-6)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


def check_drift(train_df: pd.DataFrame, new_df: pd.DataFrame, features: Optional[list] = None) -> list:
    """
    Computes PSI for each feature, prints a warning for anything above the
    OK threshold, and appends every result (including OK ones) to a
    timestamped log file for later review.
    """
    features = features or FEATURES_TO_CHECK
    timestamp = datetime.now().isoformat()
    results = []

    for feature in features:
        psi = calculate_psi(train_df[feature], new_df[feature])
        flag = "SIGNIFICANT" if psi > 0.25 else "MODERATE" if psi > 0.1 else "OK"
        results.append({"timestamp": timestamp, "feature": feature, "psi": round(psi, 4), "flag": flag})
        if flag != "OK":
            print(f"⚠ {flag}: {feature} PSI = {psi:.3f}")

    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    write_header = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "feature", "psi", "flag"])
        if write_header:
            writer.writeheader()
        writer.writerows(results)

    return results


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python drift.py <training_csv_path> <new_data_csv_path>")
        sys.exit(1)

    train_data = pd.read_csv(sys.argv[1])
    new_data = pd.read_csv(sys.argv[2])
    results = check_drift(train_data, new_data)

    print(f"\nLogged {len(results)} feature checks to {LOG_PATH}")