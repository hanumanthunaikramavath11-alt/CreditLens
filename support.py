"""Model-specific guardrails and descriptive research risk bands."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from creditlens import CAT, features, score, model_path

PROFILE_FILENAME = "support_profile.json"
BAND_LABELS = ["Lower score", "Elevated score", "Higher score"]


def band_labels(probabilities, thresholds):
    """Reference bands (not approval, eligibility or pricing criteria)."""
    p = np.asarray(probabilities, dtype=float)
    low, high = thresholds["p80"], thresholds["p95"]
    return np.where(p >= high, BAND_LABELS[2], np.where(p >= low, BAND_LABELS[1], BAND_LABELS[0]))


def build_profile(bundle, train_x, policy_prob, test_prob, test_y):
    """Use training feature support and independent 2014 policy scores only."""
    numeric = {}
    categorical = {}
    unobserved_numeric = []
    for col in train_x:
        if col in CAT:
            categorical[col] = sorted(map(str, train_x[col].dropna().unique()))
        else:
            values = train_x[col].replace([np.inf, -np.inf], np.nan).dropna()
            if not values.empty:
                numeric[col] = {"min": float(values.min()), "max": float(values.max())}
            else:
                unobserved_numeric.append(col)
    policy_prob = np.asarray(policy_prob, dtype=float)
    if not len(policy_prob) or not np.isfinite(policy_prob).all():
        raise ValueError("Reference subset must have finite probabilities")
    thresholds = dict(zip(("p80", "p95"), map(float, np.quantile(policy_prob, [.8, .95]))))
    y = np.asarray(test_y)
    p = np.asarray(test_prob, dtype=float)
    if len(y) != len(p):
        raise ValueError("Test predictions and labels differ in length")
    labels = band_labels(p, thresholds)
    summary = []
    for label in BAND_LABELS:
        mask = labels == label
        summary.append({
            "band": label,
            "count": int(mask.sum()),
            "mean_predicted_pd": float(p[mask].mean()) if mask.any() else None,
            "observed_default_rate": float(y[mask].mean()) if mask.any() else None,
        })
    return {
        "profile_version": 1, "model_created_utc": bundle["metadata"]["created_utc"],
        "source": bundle["metadata"]["source"], "sample_size": bundle["metadata"]["sample_size"],
        "train_rows": len(train_x), "reference_rows": len(policy_prob),
        "numeric": numeric, "categorical": categorical, "unobserved_numeric": unobserved_numeric,
        "risk_band_thresholds": thresholds, "test_band_summary": summary,
        "method": "Observed training min/max and category support; calibrated PD percentiles of disjoint 2014 policy subset. Ties assigned to the higher band.",
        "warning": "Univariate support checks cannot detect all distribution shifts. Bands describe relative model scores only, not lending eligibility.",
    }


def write_profile(profile, folder):
    path = Path(folder) / PROFILE_FILENAME
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(profile, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def load_profile(bundle, path=None):
    path = Path(path or model_path()).parent / PROFILE_FILENAME
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError("Model scope profile missing. Run build_support_profile.py for this model first.") from exc
    meta = bundle["metadata"]
    if (profile.get("profile_version") != 1 or profile.get("model_created_utc") != meta["created_utc"]
            or profile.get("source") != meta["source"] or profile.get("sample_size") != meta["sample_size"]):
        raise ValueError("Scope profile does not match this model. Rebuild it with build_support_profile.py.")
    return profile


def scope_issues(profile, df):
    """Return a list of warnings per row; no scoring for out-of-support rows."""
    x = features(df)
    result = [[] for _ in range(len(x))]
    for col, bounds in profile["numeric"].items():
        if col not in x:
            continue
        lo, hi = bounds["min"], bounds["max"]
        values = x[col].to_numpy(dtype=float)
        # Small tolerance for the installment rounding used by the data source.
        tol = max(1e-8, abs(lo)*1e-8, abs(hi)*1e-8)
        if col == "installment":
            tol = max(tol, .05)
        outside = np.isfinite(values) & ((values < lo-tol) | (values > hi+tol))
        for i in np.flatnonzero(outside):
            fmt = lambda v: f"{v:,.4f}".rstrip("0").rstrip(".")
            result[i].append(f"{col}: {fmt(values[i])} outside observed training range [{fmt(lo)}, {fmt(hi)}]")
    for col in profile.get("unobserved_numeric", []):
        if col in x:
            for i in np.flatnonzero(np.isfinite(x[col].to_numpy(dtype=float))):
                result[i].append(f"{col}: no finite values observed in training")
    for col, categories in profile["categorical"].items():
        if col not in x:
            continue
        for i, value in enumerate(x[col]):
            if str(value) not in categories:
                result[i].append(f"{col}: category {value!r} not observed in the training sample")
    return result


def simulate(bundle, profile, df):
    """Return record per row. Unsupported rows get no prediction or decision."""
    issues = scope_issues(profile, df)
    valid = [i for i, issue in enumerate(issues) if not issue]
    rows = [{"status": "outside_training_scope", "scope_issues": issue} for issue in issues]
    if valid:
        valid_frame = df.iloc[valid]
        scored = score(bundle, valid_frame)
        bands = band_labels(scored.default_prob, profile["risk_band_thresholds"])
        for j, (i, record) in enumerate(zip(valid, scored.to_dict(orient="records"))):
            rows[i] = {"status": "scored", "scope_issues": [], **record, "risk_band": str(bands[j])}
    return rows
