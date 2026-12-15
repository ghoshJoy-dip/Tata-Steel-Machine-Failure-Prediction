"""
Tata Steel Machine Failure Prediction — Streamlit app.
Single-entry prediction with SHAP explainability.
"""

import sys
import os
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from features import FEATURE_COLUMNS, build_features
from predict import THRESHOLD, MODEL_PATH, predict
from ranges import check_ranges

st.set_page_config(page_title="Tata Steel Machine Failure Prediction", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def get_explainer(_model):
    return shap.TreeExplainer(_model)


# Startup check: confirm the loaded model's feature count matches the pipeline.
_model = load_model()
if _model.n_features_in_ != len(FEATURE_COLUMNS):
    st.error(
        f"Model/pipeline mismatch: model expects {_model.n_features_in_} features, "
        f"but features.py produces {len(FEATURE_COLUMNS)}. The app cannot run safely."
    )
    st.stop()

st.title("Tata Steel Machine Failure Prediction")

# ---- Sidebar ----
with st.sidebar:
    st.header("Settings")

    threshold = st.slider(
        "Alert threshold",
        min_value=0.0,
        max_value=1.0,
        value=float(THRESHOLD),
        step=0.001,
        format="%.3f",
    )
    st.caption(
        f"Default ({THRESHOLD}) is the F2-optimal threshold from validation, "
        "favoring catching failures over avoiding false alarms."
    )

    st.divider()

    st.subheader("Model limitations")
    st.markdown(
        "- Catches **62% of failures** overall, but this varies sharply by cause: "
        "~85% for heat-dissipation and power failures, only **~32%** for tool-wear "
        "failures and failures with no recorded cause.\n"
        "- Performance drops ~0.02–0.03 (PR-AUC) on product types unseen during training.\n"
        "- Do not treat 'no alert' as 'safe' — especially for tool-wear-related risk."
    )

# ---- Main area: single-entry prediction ----
st.header("Enter Machine Readings")

with st.form("single_entry_form"):
    col1, col2 = st.columns(2)

    with col1:
        type_val = st.selectbox("Type", ["L", "M", "H"])
        air_temp = st.number_input("Air temperature [K]", value=300.0, step=0.1)
        process_temp = st.number_input("Process temperature [K]", value=310.0, step=0.1)

    with col2:
        rot_speed = st.number_input("Rotational speed [rpm]", value=1500, step=1)
        torque = st.number_input("Torque [Nm]", value=40.0, step=0.1)
        tool_wear = st.number_input("Tool wear [min]", value=100, step=1)

    submitted = st.form_submit_button("Predict")

if submitted:
    raw_input = {
        "Type": type_val,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rot_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
    }

    range_warnings = check_ranges({k: v for k, v in raw_input.items() if k != "Type"})

    try:
        raw_df = pd.DataFrame([raw_input])
        result_df = predict(raw_df)
        st.session_state["single_result"] = {
            "probability": result_df["failure_probability"].iloc[0],
            "raw_df": raw_df,
        }
        st.session_state["single_warnings"] = range_warnings
        st.session_state.pop("single_shap", None)  # clear stale SHAP from a prior row
        st.session_state.pop("single_error", None)
    except Exception:
        st.session_state["single_result"] = None
        st.session_state["single_error"] = True

# ---- Display ----
if st.session_state.get("single_error"):
    st.error("Something went wrong. Prediction unavailable.")

elif st.session_state.get("single_result") is not None:
    for w in st.session_state.get("single_warnings", []):
        st.warning(w)

    proba = st.session_state["single_result"]["probability"]
    is_alert = proba >= threshold

    st.metric(
        "Failure probability",
        f"{proba:.1%}",
        delta=f"Threshold: {threshold:.3f}",
        delta_color="off",
    )

    if is_alert:
        st.error("⚠️ ALERT — flagged for inspection")
    else:
        st.success("✅ No alert")

    st.subheader("Why this prediction?")

    if "single_shap" not in st.session_state:
        explainer = get_explainer(_model)
        X_row = build_features(st.session_state["single_result"]["raw_df"])
        shap_values = explainer.shap_values(X_row)
        st.session_state["single_shap"] = (shap_values, X_row, explainer.expected_value)

    shap_values, X_row, expected_value = st.session_state["single_shap"]

    shap.plots.bar(
        shap.Explanation(
            values=shap_values[0],
            base_values=expected_value,
            data=X_row.iloc[0].to_numpy(),
            feature_names=X_row.columns.tolist(),
        ),
        show=False,
    )
    fig = plt.gcf()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "Note: torque/power and tool_wear/torque×wear are correlated pairs. "
        "SHAP splits credit unevenly between them — their bars should be read "
        "together, not as independent signals."
    )

else:
    st.info("Fill in the form above and click Predict.")