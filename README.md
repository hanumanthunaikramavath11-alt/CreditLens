# CreditLens 2.1

[![CreditLens CI](https://github.com/hanumanthunaikramavath11-alt/CreditLens/actions/workflows/ci.yml/badge.svg)](https://github.com/hanumanthunaikramavath11-alt/CreditLens/actions/workflows/ci.yml)

**Credit risk research lab — probability of default, loss given default, expected loss, and historical policy simulation.**

CreditLens combines supervised ML, calibration, unsupervised borrower profiling, a FastAPI service and a Streamlit dashboard. It is a portfolio/research project, **not a production lending, underwriting, pricing or adverse-action system**.

## 2.1 update: scope safeguards and relative score bands

The dashboard calculates fixed-rate installments from amount and interest rate, checks input against observed training ranges and categories, and withholds scores outside that scope. The API uses the same safeguards. Scored applications receive a descriptive relative score band based on the 80th and 95th percentiles of the independent 2014 policy-subset calibrated probabilities. The original experimental historical policy remains available for comparison, not real lending decisions. Percentile ties go to the higher band; counts are not forced proportions. Marginal scope checks cannot detect all unusual feature combinations or certify safe use.

**Already trained with v2.0?** Preserve the model; reconstruct its matching support profile using the exact original accepted CSV and `build_support_profile.py`. See [UPDATE_2_1.md](UPDATE_2_1.md). Future training creates this profile automatically. For an existing synthetic artifact, run `python build_support_profile.py --model outputs/model.joblib --demo`.

## Quick start (Windows WSL, Linux, macOS)

Use Python 3.11 or 3.12. From the extracted project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py --demo --sample 3000 --trials 1
streamlit run app.py
```

Open http://localhost:8501. In the application simulator, edit the fictional borrower fields and click **Run simulation**.

The delivered ZIP includes a small, pre-trained **synthetic** model and reports in `outputs/`. The training command above regenerates them. On a GitHub clone (where generated files are ignored), run that command before launching the app. The fictional data generator requires no dataset or API key. For API/training only, install `requirements-core.txt` instead of `requirements.txt`.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py --demo --sample 3000 --trials 1
streamlit run app.py
```

## Dashboard

- **Application simulation:** validated input with estimated installment, training-scope abstention, calibrated probability of default (PD), loss given default (LGD), expected loss, relative score band, segment and unusual-profile flag.
- **Batch simulator:** up to 100 fictional applications, a downloadable input template and downloadable results.
- **Model evaluation:** temporal holdout metrics, classifier/loss comparisons, calibration/ROC/PR curves, descriptive group diagnostics and drift.
- **Method & limitations:** experiment details, data source, model metadata and scope.

The local sensitivity chart shows how the **selected classifier's raw probability score** changes if one group of fields is replaced with training medians/modes. It is not causal, additive, calibrated PD, SHAP or an adverse-action reason. In full training, a separate SHAP plot describes the LightGBM benchmark only.

## FastAPI

Start in a second terminal with the same virtual environment:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

Interactive documentation: http://127.0.0.1:8000/docs

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/model-info
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d @examples/application.json
```

| Endpoint | Function |
|---|---|
| GET /health | Reports model availability; 503 if an artifact is missing |
| GET /model-info | Source, model family, splits, metrics, versions |
| POST /predict | Single validated application, scope status, relative band and local sensitivity when scored |
| POST /batch | JSON body: {"applications": [application1, application2]}, max 100; unsupported rows are not scored |
| GET /docs | OpenAPI interactive docs |

Installment is calculated if omitted; materially inconsistent installments are rejected. Validation rejects unsupported terms, inconsistent dates/grades/FICO bounds, negative amounts, nonfinite input and unknown fields. Optional credit-history numerics can be null and are imputed by the trained preprocessing pipeline; some documented categorical inputs have example defaults. Supply all fields for realistic research scenarios. The API is intended for localhost; it has no authentication or production privacy/security controls.

## Full historical training (Lending Club)

The original full benchmark is retained, with improvements to data loading, splits, model selection, calibration, uncertainty and scoring. **No historical dataset is bundled.** Obtain an authorized copy of the Lending Club accepted-loan CSV (and optionally the rejected-application CSV) from your own dataset provider.

```bash
pip install -r requirements-train.txt
python train.py --accepted data/accepted_2007_to_2018Q4.csv.gz \
  --sample 30000 --trials 2 --output outputs_real
# Larger benchmark:
python train.py --accepted data/accepted_2007_to_2018Q4.csv.gz \
  --rejected data/rejected_2007_to_2018Q4.csv.gz \
  --sample 120000 --jobs 2 --output outputs_real
```

Use actual dataset filenames. If there are multiple files matching a glob, specify exactly one. On Kaggle, attach your Lending Club dataset and use the default accepted glob or explicit paths under `/kaggle/input/`. Install the requirements and copy the Python files into your working directory. The optional rejected file provides descriptive comparisons only; no outcome labels exist for rejected applications.

To point the app/API to locally generated historical artifacts:

```bash
export CREDITLENS_MODEL="$PWD/outputs_real/model.joblib"
streamlit run app.py
# Or: uvicorn api:app --host 127.0.0.1 --port 8000
```

Only load joblib model artifacts you generated or trust. Use the same library versions listed in `model_metadata.json`; pickle-based model artifacts are not portable across arbitrary package versions. The loader rejects the old artifact schema; train again when upgrading from CreditLens 1.

### Methodology

```text
Accepted loans / fictional data
       │
       ├── application & lender-pricing feature whitelist
       │
       ├── train  ≤2013 ── preprocessing + PCA/K-means/GMM/Isolation Forest
       ├── 2014 tune ───── model + LGD selection
       ├── 2014 calibrate ─ isotonic calibration
       ├── 2014 policy ─── historic cash-flow threshold
       └── 2015 test ────── final evaluation only
                   │
          trained artifact + reports
                   │
           FastAPI / Streamlit
```

- Only 36-month loans through 2015 with Fully Paid, Charged Off or Default outcomes are included. Selection on resolved outcomes and historical approval limits generalization.
- No repayment/outcome columns enter the feature matrix. Lender grade, rate and installment are available to the historical approved-loan model, **not** to a pre-pricing application-only model.
- Full: logistic variants, decision tree, sampled SVM, random forest, XGBoost, LightGBM and stacking. Demo: logistic variants, decision tree, random forest, histogram gradient boosting and segmented logistic.
- Tune candidate ensemble hyperparameters and choose model by validation PR-AUC. All reported classifier metrics are held-out test metrics. Demo and full do not use the same estimator suite.
- Calibration: independent 2014 subset. Isotonic may create score ties and need not improve every metric.
- LGD: clipped predictions on defaults with complete financial outcomes; ridge, lasso, gradient boosting and train mean baseline. Selection is by tuning MAE.
- Expected loss = calibrated PD × bounded conditional loss share × requested amount. Historical realized loss uses funded principal, repayment, recoveries and collection fees.
- Simulated reject threshold maximizes historical cash-flow sums on the policy subset (including an all-reject and no-PD-rejection option); review band = 75% of threshold or anomaly. Threshold above 1 means no PD-based rejections. Anomaly flags are not fraud findings.
- Comparison uses realized total payments minus funded amount minus collection recovery fees; ignores funding costs, timing, discounting and operational expenses. It is not a deployable pricing model.
- PSI uses training quantiles, out-of-range bins and a missing-value bin; it is a historical train/test drift diagnostic. A value above 0.25 is a commonly used investigation heuristic, not a universal cutoff.

## Bundled demo evaluation

The delivered artifact was trained on **3,000 fictional loans** generated with seed 42 and evaluated on **609 fictional held-out 2015 loans**. Results describe the generator and pipeline only, not lending performance.

| Held-out metric | Demo result |
|---|---:|
| Selected classifier | Segmented logistic regression |
| ROC-AUC | 0.754 |
| PR-AUC (average precision) | 0.497 |
| Brier score | 0.161 |
| Default prevalence | 25.3% |
| Conditional LGD MAE | 0.182 |

For exact numbers and individual benchmark results see `outputs/model_metadata.json` and the CSV reports. Re-running with other sample sizes, package versions, or search trials changes metrics.

## Output files

| Artifact | Description |
|---|---|
| model.joblib, model_metadata.json | Versioned estimator bundle and source/split/metric metadata |
| support_profile.json | Model-matched training scope, validation score cutoffs and held-out descriptive band report |
| missing_values.csv, eda_*.png | Raw feature missingness / exploratory cohort charts |
| borrower_profiles.csv, unsupervised.json | Training-only cluster profiles, PCA, silhouette score, test anomaly count |
| classification_results.csv | Held-out ROC-AUC, average precision, Brier; matched ablations |
| loss_results.csv | Tuning and test LGD MAE, including train mean baseline |
| decisions.json | Historical policy, cash-flow and comparable-row loss simulation |
| roc_curve.png, precision_recall.png, calibration.png | Held-out evaluation graphics |
| test_predictions.csv | Row-level evaluation outputs without direct identifiers; keep historical results private |
| group_performance.csv | Descriptive home, income, state and segment checks |
| drift.csv | Numeric PSI and train/test missingness |
| shap_summary.png | Full training only: LightGBM SHAP benchmark |
| accepted_vs_rejected.csv | Optional rejected CSV comparison; no rejected outcomes |

## Docker

```bash
docker build -t creditlens .
docker run --rm -p 127.0.0.1:8501:8501 creditlens
# API instead:
docker run --rm -p 127.0.0.1:8000:8000 creditlens \
  uvicorn api:app --host 0.0.0.0 --port 8000
```

The image builds a fresh synthetic artifact automatically. To use real artifacts, build with `--build-arg FULL_TRAINING=true` and mount a trusted output directory at `/app/outputs`.

## Tests and GitHub

```bash
pip install -r requirements-dev.txt
python train.py --demo --sample 3000 --trials 1
python -m unittest discover -s tests -v
```

The GitHub Actions workflow regenerates a demo artifact and tests request validation, feature leakage, parsing, temporal split, drift, deterministic data, model inference and API requests. Generated output folders, datasets, virtual environments and model binaries are excluded from Git by default. Do not commit personal borrower data or large real loan files.

## Scope and limitations

Synthetic data do not establish external validity. Historical records contain observed outcomes from approved, selected loans only; they do not establish outcomes for rejected or contemporary applicants. The models and group diagnostics have not been externally validated or audited for discrimination, privacy, legal compliance or operational robustness. Geography, housing and lender-assigned attributes may encode disparities; no protected-attribute fairness certification is claimed. Do not use this software to decide whether a real person receives a loan, its price, or its terms.


## Historical Model Benchmark

Trained and evaluated on 120,000 historical Lending Club loans.

| Metric | Result |
|---|---:|
| Selected model | Stacking Ensemble |
| Held-out loans | 54,919 |
| ROC-AUC | 0.6826 |
| PR-AUC | 0.2491 |
| Brier Score | 0.1197 |
| LGD MAE | 0.1877 |

Evaluation reports are available in [docs/results](docs/results/).

## Screenshots

### Application Dashboard
![Dashboard](docs/screenshots/01-dashboard.png)

### Risk Prediction
![Prediction](docs/screenshots/02-prediction.png)

### Out-of-Scope Validation
![Validation](docs/screenshots/03-validation.png)

### Model Evaluation
![Evaluation](docs/screenshots/04-evaluation.png)

### FastAPI
![API](docs/screenshots/05-api.png)

