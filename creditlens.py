"""Feature engineering, inference, and local explanations for CreditLens."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SCHEMA_VERSION = 2
ROOT = Path(__file__).resolve().parent
RAW = [
    "loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade",
    "emp_length", "home_ownership", "annual_inc", "verification_status",
    "purpose", "addr_state", "dti", "delinq_2yrs", "earliest_cr_line",
    "fico_range_low", "fico_range_high", "inq_last_6mths", "open_acc",
    "pub_rec", "revol_bal", "revol_util", "total_acc", "mort_acc",
    "pub_rec_bankruptcies", "issue_d",
]
CAT = ["home_ownership", "verification_status", "purpose", "addr_state"]
NUM_RAW = [
    "loan_amnt", "term", "int_rate", "installment", "annual_inc", "dti",
    "delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec", "revol_bal",
    "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies",
    "fico_range_low", "fico_range_high",
]
PRICING_FEATURES = ["grade_num", "subgrade_num", "int_rate", "installment", "payment_to_income"]
# Group related input fields so local comparisons do not change one side of a pair.
EXPLANATION_GROUPS = {
    "Loan amount": ["loan_amnt"], "Lender grade": ["grade", "sub_grade"],
    "Lender pricing": ["int_rate", "installment"],
    "Annual income": ["annual_inc"], "Debt-to-income": ["dti"],
    "Credit score": ["fico_range_low", "fico_range_high"],
    "Credit history": ["earliest_cr_line"], "Employment": ["emp_length"],
    "Housing": ["home_ownership"], "Verification": ["verification_status"],
    "Loan purpose": ["purpose"], "State": ["addr_state"],
    "Credit utilization": ["revol_util", "revol_bal"],
    "Accounts": ["open_acc", "total_acc", "mort_acc"],
    "Inquiries": ["inq_last_6mths"], "Derogatory records": ["delinq_2yrs", "pub_rec", "pub_rec_bankruptcies"],
}


def num(series: pd.Series) -> pd.Series:
    """Parse numeric values, percentages and Lending Club term/tenure strings."""
    cleaned = series.astype("string").str.replace(",", "", regex=False)
    direct = pd.to_numeric(cleaned, errors="coerce")
    fallback = pd.to_numeric(cleaned.str.extract(r"(-?\d+(?:\.\d+)?)")[0], errors="coerce")
    return direct.fillna(fallback).astype(float).replace([np.inf, -np.inf], np.nan)


def features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.reindex(columns=RAW).copy()
    issue = pd.to_datetime(d.issue_d, format="%b-%Y", errors="coerce")
    first = pd.to_datetime(d.earliest_cr_line, format="%b-%Y", errors="coerce")
    emp = d.emp_length.astype("string")
    x = pd.DataFrame(index=d.index)
    for col in NUM_RAW:
        if col not in ("fico_range_low", "fico_range_high"):
            x[col] = num(d[col])
    x["emp_years"] = num(emp).mask(emp.str.startswith("<", na=False), 0)
    x["fico"] = (num(d.fico_range_low) + num(d.fico_range_high)) / 2
    x["credit_years"] = ((issue - first).dt.days / 365.25).clip(lower=0)
    income = x.annual_inc.where(x.annual_inc > 0)
    x["loan_to_income"] = x.loan_amnt / income
    x["payment_to_income"] = 12 * x.installment / income
    x["grade_num"] = d.grade.map({g: i for i, g in enumerate("ABCDEFG")}).astype(float)
    x["subgrade_num"] = x.grade_num * 5 + num(d.sub_grade)
    for col in CAT:
        x[col] = d[col].astype("string").fillna("missing").astype(object)
    return x.replace([np.inf, -np.inf], np.nan)


def matrix(bundle, x):
    """All preprocessing, clustering and anomaly estimators were fitted on training only."""
    z = bundle["prep"].transform(x)
    p = bundle["pca"].transform(z)
    seg = bundle["kmeans"].predict(p)
    iso = bundle["iso"]
    extra = np.column_stack([
        np.eye(bundle["kmeans"].n_clusters)[seg],
        bundle["gmm"].predict_proba(p),
        -iso.score_samples(z),
    ])
    return z, np.hstack([z, extra]), seg, iso.predict(z) == -1


def score(bundle, df):
    x = features(df)
    _, z, seg, odd = matrix(bundle, x)
    pd_ = np.clip(bundle["iso_cal"].predict(bundle["clf"].predict_proba(z)[:, 1]), 0, 1)
    lgd = np.clip(bundle["lgd"].predict(z), 0, 1)
    decision = np.where(
        pd_ >= bundle["t_high"], "reject",
        np.where((pd_ >= bundle["t_low"]) | odd, "review", "approve"),
    )
    return pd.DataFrame({
        "default_prob": pd_, "loss_share": lgd,
        "expected_loss": pd_ * lgd * x.loan_amnt,
        "segment": seg, "anomaly": odd, "decision": decision,
    }, index=df.index)


def explain(bundle, df, top=6):
    """One-at-a-time sensitivity: raw selected classifier score minus reference score.

    Reference fields are training medians/modes. We use the raw score to avoid
    hiding effects on flat regions of an isotonic calibrator. This is not SHAP, a causal
    explanation, an additive decomposition, or an adverse-action reason.
    """
    if len(df) != 1:
        raise ValueError("explain expects exactly one application")
    original = df.reindex(columns=RAW).iloc[0].to_dict()
    reference = bundle["reference"]
    rows, labels = [original], []
    for label, fields in EXPLANATION_GROUPS.items():
        candidate = original.copy()
        for field in fields:
            if reference.get(field) is not None:
                candidate[field] = reference[field]
        rows.append(candidate)
        labels.append(label)
    _, z, _, _ = matrix(bundle, features(pd.DataFrame(rows)))
    p = bundle["clf"].predict_proba(z)[:, 1]
    impacts = sorted(zip(labels, p[0] - p[1:]), key=lambda item: abs(item[1]), reverse=True)
    return {label: float(value) for label, value in impacts[:top]}


def model_path() -> Path:
    return Path(os.getenv("CREDITLENS_MODEL", str(ROOT / "outputs" / "model.joblib"))).expanduser().resolve()


@lru_cache(maxsize=2)
def _load(path: str, modified: int, size: int):
    # Never load uploaded/untrusted pickle/joblib files.
    bundle = joblib.load(path)
    required = {"metadata", "prep", "pca", "kmeans", "gmm", "iso", "clf", "iso_cal",
                "lgd", "t_high", "t_low", "reference", "names"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError("Incompatible model artifact; retrain with train.py")
    if bundle["metadata"].get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported model schema; retrain with this project version")
    return bundle


def load_model(path: Path | None = None):
    path = Path(path or model_path()).resolve()
    stat = path.stat()
    return _load(str(path), stat.st_mtime_ns, stat.st_size)
