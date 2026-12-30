# Changes in 2.0

- Added deterministic fictional demo data and a pre-trained model/report bundle for offline evaluation.
- Preserved the full Lending Club classifier, regression, clustering, SHAP and optional rejected-data benchmark.
- Explicit temporal split; stratified disjoint tuning/calibration/policy subsets; model selection on validation average precision.
- Improved preprocessing, outcome handling, PSI missingness, robust file resolution, model artifact metadata and compatibility checks.
- Matched no-segment/no-pricing ablations; calibrated held-out evaluation charts.
- Local model sensitivity now explains the selected classifier rather than silently attributing the prediction to LightGBM.
- Validated single and batch prediction API, health/readiness and model metadata endpoints.
- Dashboard with application, portfolio, evaluation and limitations tabs.
- Added documented dependency files, Docker demo build, GitHub CI, example JSON and automated tests.

The delivered artifact and local checks used synthetic data only. Full historical training requires the authorized dataset and optional training dependencies. Streamlit rendering and Docker builds are not verified in the supplied execution environment.
