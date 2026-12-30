# CreditLens 2.1 — validity and score-band update

This update preserves existing model artifacts. It does not retrain or change the trained estimator, calibration or original cash-flow policy.

## Install existing-project update in WSL

Stop Streamlit and API processes (Ctrl+C in their respective terminals). Extract this update into the existing project directory (not a new folder). Back up the files to be overwritten beforehand.

In the existing Python 3.12 environment:

```bash
cd ~/creditlens
source .venv312/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python -X faulthandler -u build_support_profile.py \
  --model outputs_real_120k/model.joblib \
  --accepted "/mnt/c/Users/hanum/Downloads/data/accepted_2007_to_2018Q4.csv"

export CREDITLENS_MODEL="$PWD/outputs_real_120k/model.joblib"
streamlit run app.py --server.port 8502
```

No model retraining is necessary. The support-profile builder reconstructs the original sample and checks the original split sizes, held-out labels, and 128 held-out probability values. These checks are not a cryptographic source-data verification. Use exactly the same accepted CSV as training. The rejected dataset is not needed for this step.

For the bundled synthetic model, if desired:

```bash
python build_support_profile.py --model outputs/model.joblib --demo
```

Future training automatically produces the matching support profile. A profile must match the model metadata before the API or dashboard serves scores.

## Changes

- Monthly installment calculated from amount, rate and 36-month term under fixed-rate amortization (separate fees not included). In the API, installment is optional; if supplied, a materially inconsistent amount is rejected.
- Inputs outside observed training ranges/categories yield `outside_training_scope`, without PD, LGD, loss or simulated decision. This is abstention, not loan rejection. Min/max and category checks only detect obvious marginal extrapolation; they cannot validate joint feature ranges or guarantee model reliability.
- Relative score bands use the 80th and 95th percentiles of the calibrated score on the distinct 2014 policy subset. These fixed illustrative percentile cutoffs do not optimize approval, fairness, loss or profit. They are not eligibility or underwriting rules. Ties go into the higher band.
- Held-out counts, mean predicted PD and observed default rate are shown for each band. Test outcomes are not used to choose the cutoffs.
- Existing research-only historical cash-flow policy remains available as an explicitly labelled comparison. Its thresholds and previously reported outcomes are unchanged.
- API /predict and /batch return row status, a descriptive score band when scored, and scope warnings for unsupported rows. Malformed/inconsistent requests receive validation errors.
- Ignore all local real-output variants and .venv variants in Git.

Do not use this educational project to decide real loan terms or eligibility. Keep historical loan data and artifacts private.
