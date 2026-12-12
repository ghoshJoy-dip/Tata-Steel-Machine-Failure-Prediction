"""
Loads the final trained model and runs predictions on new, raw sensor readings.
"""

import sys
import os
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from features import build_features

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "final_lightgbm_model.pkl")
THRESHOLD = 0.407

_model = None


def _load_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def predict(raw_df):
    """
    raw_df: DataFrame with columns Type, Air temperature [K], Process temperature [K],
            Rotational speed [rpm], Torque [Nm], Tool wear [min]
    Returns: DataFrame with failure_probability and prediction (0/1 at F2 threshold)
    """
    model = _load_model()
    X = build_features(raw_df)
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)

    result = raw_df.copy()
    result["failure_probability"] = proba
    result["prediction"] = pred
    return result