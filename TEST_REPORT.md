# Validation report

## Executed locally

- Python 3.12.16; NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, joblib 1.5.3.
- Synthetic training: `python train.py --demo --sample 3000 --trials 1 --output outputs`.
- Training completed; 1,816 training, 191 tuning, 192 calibration, 192 policy and 609 held-out test rows.
- Created model bundle and all demo reports.
- Tested root, health, model-info, single prediction and two-row batch endpoints via FastAPI TestClient.
- `python -m unittest discover -s tests -v`: 17 tests passed.
- Python compilation completed for all source files.

## Not executed locally

- Full historical training (no authorized accepted/rejected loan dataset; LightGBM/XGBoost/SHAP not installed here).
- Streamlit browser rendering (Streamlit not installed here).
- Docker build/run and remote GitHub Actions CI (not executed here).

The included model is synthetic, and the metrics do not represent real credit-risk performance. No external validity, fairness, legal compliance or production readiness has been established.
