# Tata Steel Machine Failure Prediction

A predictive maintenance model that flags likely machine failures in advance, using operating readings (temperature, rotational speed, torque, tool wear, and product type), so maintenance teams can prioritize inspections before a breakdown halts production.

## Problem

Unplanned machine failures in steel production halt output and force costly emergency repairs. This project builds a binary classification model trained on a synthetically generated dataset (based on real-world operating scenarios) to predict whether a given set of operating conditions is likely to precede a failure.

Failures are rare (1.57% of observed runs) and driven by specific, non-linear combinations of conditions, most notably low rotational speed combined with high torque, and a narrow gap between process and air temperature.

## Project Structure

```
├── app.py                      # Streamlit app — single-entry prediction with SHAP explainability
├── requirements.txt            # Core runtime dependencies
├── requirements-dev.txt        # Additional dependencies for development (includes requirements.txt)
├── requirements-lock.txt       # Fully pinned environment, for exact reproducibility
├── .github/workflows/tests.yml # CI — runs the test suite on every push
├── notebook/
│   └── Tata_Steel_Machine_Failure_Prediction.ipynb # Full analysis: EDA, hypothesis testing, feature engineering,
│                                #   model tuning, evaluation, explainability
├── src/
│   ├── features.py             # Raw readings → model-ready feature matrix (single source of truth)
│   ├── predict.py              # Loads the final model, applies the decision threshold
│   ├── ranges.py                # Training-data feature ranges, used for soft input-plausibility warnings
│   ├── validation.py            # CSV upload validation logic (not currently wired into the app — see note below)
│   └── drift.py                 # Standalone PSI-based drift check between training and new data
├── models/
│   ├── final_lightgbm_model.pkl # Final trained model
│   ├── stage1_best_params.json  # Best hyperparameters from the first tuning stage
│   └── stage2_best_params.json  # Best hyperparameters from the second, narrower tuning stage
├── monitoring/
│   ├── sample_data/              # Small synthetic sample CSVs demonstrating the drift check
│   └── drift_log.csv             # Output log from drift checks (gitignored, generated on run)
├── outputs/
│   └── submission.csv            # Predictions on the provided unlabeled test set
└── tests/
    ├── test_features.py          # Verifies the feature pipeline matches the notebook's actual output
    └── test_validation.py        # Verifies CSV validation logic
```

**Note on `src/validation.py`:** this module is fully built and tested, but the current app only supports single-entry prediction, so it isn't wired into `app.py` at the moment. It's kept in the repo as complete, working logic for validating batch CSV uploads, ready to use if batch prediction is added later.


## Setup

Clone the repo and set up a virtual environment:

```bash
git clone https://github.com/ghoshJoy-dip/Tata-Steel-Machine-Failure-Prediction.git
cd Tata-Steel-Machine-Failure-Prediction
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

Install dependencies:

```bash
pip install -r requirements-dev.txt
```

`requirements-dev.txt` includes everything in `requirements.txt` plus `streamlit` (for the app) and `pytest` (for the tests), so this single install covers running the app, running the tests, and developing further. Use `requirements.txt` alone only if you're integrating `src/predict.py` into another project and don't need the app or test suite. `requirements-lock.txt` gives an exact, fully pinned snapshot of the original environment, for reproducing results precisely.

## Running the app

```bash
streamlit run app.py
```

Opens a local Streamlit app for single-entry failure prediction, with SHAP-based explanation for each prediction.

## Running the tests

```bash
pytest tests/ -v
```

(Also runs automatically via GitHub Actions on every push — see the badge/workflow status.)

## Running the drift check

```bash
python src/drift.py monitoring/sample_data/training_sample.csv monitoring/sample_data/new_batch_sample.csv
```

Compares feature distributions between the two files using PSI (Population Stability Index) and flags any feature that has shifted meaningfully. The sample files are small, illustrative CSVs (not real production data) — see `src/drift.py` for details on how to run this against real new data.

## Exploring the analysis

The full analysis — EDA, hypothesis testing, feature engineering, model tuning, evaluation, and explainability — is in `notebook/`. It was developed and run in Google Colab.

## Model Summary

**Model:** LightGBM, chosen over XGBoost and Random Forest through a two-stage hyperparameter tuning process. LightGBM had the higher cross-validated PR-AUC at every stage, though the margin over XGBoost was within normal fold-to-fold noise throughout — the choice reflects a pre-declared selection rule, not a demonstrated difference between the two.

**Why PR-AUC, not accuracy:** failures make up only 1.57% of observed runs, so accuracy is not a meaningful metric here (a model that never predicts failure would still be "98% accurate"). PR-AUC and recall/precision at a chosen threshold were used instead.

**Decision threshold:** the threshold was set to favor recall over precision (the problem statement identifies a missed failure as the costlier error). An F1-optimal threshold was checked on validation first; the F2 threshold (favoring recall ~2x as heavily) was then adopted as the operating point, this sequence is detailed in the notebook (Section 7.3).

**Performance:**
- Catches **~62%** of real failures.
- **~6 in 10** alerts are false positives.
- This makes it a useful **screening tool** for prioritizing inspections — not a standalone safeguard, since close to 4 in 10 failures still go undetected.

**Recall varies sharply by failure cause** — this is the most important limitation to understand before relying on this model:

| Failure cause | Recall |
|---|---|
| Heat-dissipation, power, multi-cause failures | ~80–95% |
| Tool-wear failures and failures with no recorded cause | **~32%** |

Tool-wear and unexplained failures make up nearly a third of all failures, and the model is weakest on exactly these — "no alert" should not be read as "safe," particularly for tool-wear-related risk.

**A validity caveat worth stating plainly:** two of the engineered features (Power, and the temperature gap) closely mirror the logic behind the dataset's own failure-type definitions. Part of what the model has learned may reflect those underlying rules rather than patterns that would necessarily hold on a different plant's real operating data.

## Engineering Practices

**Testing.** Two test suites (`tests/test_features.py`, `tests/test_validation.py`) verify the feature pipeline and CSV validation logic. Notably, the feature pipeline is tested against *real rows pulled from the notebook's own output* (not just synthetic cases), confirming that `src/features.py` genuinely reproduces what the notebook's analysis actually produced, not just that its arithmetic looks plausible in isolation.

**Continuous Integration.** A GitHub Actions workflow (`.github/workflows/tests.yml`) runs the full test suite automatically on every push, catching regressions before they reach `main`.

**Experiment tracking.** Hyperparameter search results from both tuning stages were logged with MLflow (`mlflow.db`, SQLite-backed). This tracking was added *after* the main tuning runs had already completed in Colab, it records the results actually obtained, logged after the fact rather than during the search itself. This is stated plainly rather than implied otherwise.

**Drift monitoring.** `src/drift.py` is a standalone script that compares feature distributions between the training data and a new batch using PSI (Population Stability Index), flagging any feature that has shifted meaningfully. This directly addresses a finding from the modeling work: performance measurably drops (~0.02–0.03 PR-AUC) when the model is evaluated on product types it didn't see during training, so checking for distributional drift in new data addresses a problem already observed in this project, not a speculative one. Small sample CSVs are included in `monitoring/sample_data/` to demonstrate the check; these are synthetic and illustrative, not real production data.

**Reproducibility.** The feature pipeline (`src/features.py`), the saved model, and its hyperparameters (`models/*.json`) are kept as a single, versioned source of truth, used identically by the notebook, the app, and the test suite, rather than logic being duplicated or re-derived in multiple places.

## Known Limitations

- **Class imbalance.** Only 1.57% of observed runs are failures. Accuracy is not a meaningful metric here; PR-AUC and threshold-based recall/precision were used instead.
- **Uneven recall across failure causes.** The model catches 80–95% of heat-dissipation, power, and multi-cause failures, but only ~32% of tool-wear failures and failures with no recorded cause — despite these two groups making up nearly a third of all failures. "No alert" should not be read as "safe," particularly for tool-wear-related risk.
- **Drops in performance on unseen product types.** A grouped cross-validation check (holding entire product types out of training) showed a measurable performance drop (~0.02–0.03 PR-AUC) compared to standard cross-validation, meaning results may be optimistic for genuinely new product types not represented in training.
- **Correlated features split credit unevenly in SHAP explanations.** Torque/Power and tool_wear/torque×wear are correlated pairs. SHAP can split the same underlying signal across both features in a pair, so their individual values should be read together, not as two independent confirming signals. The app's explanation view repeats this caveat next to the SHAP chart itself.
- **Engineered features partially mirror the dataset's own failure-definition logic.** Power and the temperature-gap feature closely resemble the rules used to define failure types in the underlying data. Part of what the model has learned may reflect those rules rather than patterns guaranteed to generalize to a different plant's real operating conditions.
- **The decision threshold reflects a judgment call, not a precise cost figure.** The problem statement identifies a missed failure as costlier than a false alarm, but gives no exact ratio. The F2 threshold (favoring recall ~2x as heavily as precision) was adopted as a reasonable operating point under that stated priority — see Future Work for how this could be sharpened.

## Future Work

- **Replace the judgment-call threshold with a real cost ratio**, once actual figures for the cost of a missed failure vs. an unnecessary inspection are available.
- **Investigate the tool-wear/unexplained-failure blind spot** — the model's weakest area by a wide margin, and the most actionable gap to close.
- **Re-evaluate periodically on new product types**, given the measured performance drop on unseen products; `src/drift.py` supports checking whether incoming data still resembles the training distribution.
- **Containerize the app** (Docker) for consistent deployment — not done in this iteration, by choice, to prioritize the modeling and engineering practices above.