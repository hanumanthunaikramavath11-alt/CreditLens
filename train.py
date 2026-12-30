"""Train a reproducible temporal risk model and write evaluation artifacts."""
from __future__ import annotations

import argparse
import glob
import importlib.metadata
import json
from pathlib import Path
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    IsolationForest, RandomForestClassifier, StackingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score, brier_score_loss, mean_absolute_error,
    roc_auc_score, roc_curve, precision_recall_curve,
    silhouette_score,
)
from sklearn.calibration import calibration_curve
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import ParameterSampler, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from creditlens import RAW, CAT, NUM_RAW, PRICING_FEATURES, SCHEMA_VERSION, features, matrix, num, score

OUTCOME = ["loan_status", "funded_amnt", "total_rec_prncp", "recoveries", "collection_recovery_fee", "total_pymnt"]
SEED = 42


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def resolve_file(pattern):
    matches = [Path(p) for p in sorted(glob.glob(str(pattern), recursive=True)) if Path(p).is_file()]
    if not matches:
        raise FileNotFoundError(f"No matching dataset: {pattern}")
    if len(matches) != 1:
        raise ValueError(f"Multiple matches for {pattern}; specify one explicit CSV path")
    return matches[0]


def load_accepted(path, sample):
    required = set(OUTCOME + ["loan_amnt", "term", "issue_d", "annual_inc"])
    columns = set(pd.read_csv(path, nrows=0).columns)
    missing = required - columns
    if missing:
        raise ValueError(f"Accepted dataset missing required columns: {sorted(missing)}")
    parts = []
    for chunk in pd.read_csv(path, usecols=lambda c: c in RAW + OUTCOME, chunksize=200_000, low_memory=False):
        year = pd.to_datetime(chunk.issue_d, format="%b-%Y", errors="coerce").dt.year
        keep = chunk.loan_status.isin(["Fully Paid", "Charged Off", "Default"]) & (num(chunk.term) == 36) & (year <= 2015)
        parts.append(chunk.loc[keep].copy())
    if not parts:
        raise ValueError("Accepted file contains no rows")
    df = pd.concat(parts, ignore_index=True)
    if df.empty:
        raise ValueError("No eligible 36-month loans dated through 2015")
    return df.sample(min(sample, len(df)), random_state=SEED).reset_index(drop=True)


def make_prep(cols):
    nums = [c for c in cols if c not in CAT]
    cats = [c for c in cols if c in CAT]
    return ColumnTransformer([
        ("n", make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler()), nums),
        ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=.01, sparse_output=False), cats),
    ])


def split_data(year, y):
    train = np.flatnonzero(year <= 2013)
    val = np.flatnonzero(year == 2014)
    test = np.flatnonzero(year == 2015)
    for name, ix in [("train", train), ("validation", val), ("test", test)]:
        if len(ix) < 60 or y.iloc[ix].value_counts().min() < 6 or y.iloc[ix].nunique() < 2:
            raise ValueError(f"{name} split needs at least 60 rows and 6 examples of each outcome; use a larger dataset/sample")
    tune, remainder = train_test_split(val, test_size=2/3, stratify=y.iloc[val], random_state=SEED)
    cal, pol = train_test_split(remainder, test_size=.5, stratify=y.iloc[remainder], random_state=SEED)
    for name, ix in [("tune", tune), ("calibration", cal), ("policy", pol)]:
        if y.iloc[ix].nunique() != 2:
            raise ValueError(f"{name} split needs both outcomes; increase sample")
    return train, tune, cal, pol, test


def metric(y, p):
    return {"ROC_AUC": float(roc_auc_score(y, p)),
            "PR_AUC": float(average_precision_score(y, p)),
            "Brier": float(brier_score_loss(y, p))}


def psi(expected, observed):
    """PSI with train-derived quantiles, overflow bins and a missing-value bin."""
    e = np.asarray(expected, dtype=float)
    o = np.asarray(observed, dtype=float)
    e_valid = e[np.isfinite(e)]
    o_valid = o[np.isfinite(o)]
    if e_valid.size == 0:
        return None
    q = np.unique(np.quantile(e_valid, np.linspace(0, 1, 11)))
    edges = np.r_[-np.inf, q, np.inf]
    ec = np.r_[np.histogram(e_valid, edges)[0], len(e)-len(e_valid)] + .5
    oc = np.r_[np.histogram(o_valid, edges)[0], len(o)-len(o_valid)] + .5
    a, b = ec/ec.sum(), oc/oc.sum()
    return float(np.sum((b-a)*np.log(b/a)))


def training_reference(df):
    result = {}
    for name in RAW:
        if name not in df:
            continue
        s = df[name].dropna()
        if s.empty:
            continue
        if name in NUM_RAW and name != "term":
            value = num(s).median()
            if np.isfinite(value):
                result[name] = float(value)
        else:
            result[name] = str(s.mode().iloc[0])
    if "sub_grade" in result:
        result["grade"] = result["sub_grade"][0]
    return result


def quantile_groups(values, bins):
    if values.dropna().nunique() < 2:
        return pd.Series("unavailable", index=values.index)
    return pd.qcut(values, bins, duplicates="drop")


def save_plot(path, title, xlabel=None, ylabel=None):
    plt.title(title)
    if xlabel:
        plt.xlabel(xlabel)
    if ylabel:
        plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def compare_rejected(path, x, output):
    cols = ["Application Date", "Amount Requested", "Debt-To-Income Ratio", "Employment Length"]
    missing = set(cols) - set(pd.read_csv(path, nrows=0).columns)
    if missing:
        raise ValueError(f"Rejected CSV missing columns: {sorted(missing)}")
    parts = []
    for i, c in enumerate(pd.read_csv(path, usecols=cols, chunksize=200_000, low_memory=False)):
        c = c.loc[pd.to_datetime(c["Application Date"], errors="coerce").dt.year <= 2015]
        parts.append(c.sample(frac=.02, random_state=SEED+i))
    r = pd.concat(parts, ignore_index=True)
    if r.empty:
        raise ValueError("No eligible rejected applications in sample")
    emp = r["Employment Length"].astype("string")
    pairs = {"loan_amount": (x.loan_amnt, num(r["Amount Requested"])),
             "dti": (x.dti, num(r["Debt-To-Income Ratio"])),
             "emp_years": (x.emp_years, num(emp).mask(emp.str.startswith("<", na=False), 0))}
    pd.DataFrame({k: {"accepted_median": a.median(), "rejected_median": b.median()}
                  for k, (a, b) in pairs.items()}).T.to_csv(output/"accepted_vs_rejected.csv", index_label="feature")


def train(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    expected_source = "synthetic_demo" if args.demo else "historical_lending_club"
    existing = output/"model_metadata.json"
    if existing.is_file() and json.loads(existing.read_text()).get("source") != expected_source:
        raise ValueError("Output directory contains a different data source; choose another --output directory")
    if args.demo:
        from demo_data import generate_demo
        df = generate_demo(args.sample, SEED)
        source = "synthetic_demo"
    else:
        # Heavy optional libraries are needed only for the original full benchmark.
        try:
            from lightgbm import LGBMClassifier
            from xgboost import XGBClassifier
            import shap
        except ImportError as exc:
            raise RuntimeError("Full training requires pip install -r requirements-train.txt") from exc
        df = load_accepted(resolve_file(args.accepted), args.sample)
        source = "historical_lending_club"

    df = df.reindex(columns=RAW+OUTCOME).reset_index(drop=True)
    for col in OUTCOME[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["year"] = pd.to_datetime(df.issue_d, format="%b-%Y", errors="coerce").dt.year
    x = features(df)
    y = (df.loan_status != "Fully Paid").astype(int)
    tr, tune, cal, pol, te = split_data(df.year, y)
    print(f"{source}: train={len(tr)}, tune={len(tune)}, calibration={len(cal)}, policy={len(pol)}, test={len(te)}", flush=True)

    missing = df.loc[:, RAW].isna().mean().sort_values(ascending=False)
    missing.rename("missing_share").to_csv(output/"missing_values.csv", index_label="field")
    for name, grouping in [("year", df.year), ("grade", df.grade), ("purpose", df.purpose),
                            ("income", quantile_groups(x.annual_inc, 5)),
                            ("fico", quantile_groups(x.fico, 5))]:
        rates = y.groupby(grouping, observed=True).mean()
        if not rates.empty:
            rates.plot.bar(color="#3578a5", figsize=(8, 4))
            save_plot(output/f"eda_{name}.png", f"Observed default rate by {name}", ylabel="Default fraction")

    prep = make_prep(x.columns)
    z = prep.fit(x.iloc[tr]).transform(x)
    pca = PCA(n_components=min(10, z.shape[1], len(tr)), random_state=SEED).fit(z[tr])
    p = pca.transform(z)
    sub = rng.choice(tr, min(2000, len(tr)), replace=False)
    sil = {}
    for k in range(3, 7):
        labels = KMeans(n_clusters=k, n_init=5, random_state=SEED).fit(p[tr]).predict(p[sub])
        if 1 < len(np.unique(labels)) < len(sub):
            sil[k] = float(silhouette_score(p[sub], labels))
    k = max(sil, key=sil.get) if sil else 3
    b = {"prep": prep, "pca": pca,
         "kmeans": KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(p[tr]),
         "gmm": GaussianMixture(n_components=k, covariance_type="diag", random_state=SEED).fit(p[tr]),
         "iso": IsolationForest(contamination=.02, random_state=SEED, n_jobs=args.jobs).fit(z[tr])}
    _, zx, seg, odd = matrix(b, x)
    nums = [c for c in x if c not in CAT]
    prof = x.iloc[tr][nums].groupby(seg[tr]).median()
    prof["default_rate"] = y.iloc[tr].groupby(seg[tr]).mean()
    prof["count"] = pd.Series(seg[tr]).value_counts()
    prof.to_csv(output/"borrower_profiles.csv", index_label="segment")
    write_json(output/"unsupervised.json", {"silhouette": sil, "pca_variance": float(pca.explained_variance_ratio_.sum()),
                   "segments": int(k), "test_anomaly_count": int(odd[te].sum())})

    models, results = {}, {}
    for name, model in [
        ("logistic_unweighted", LogisticRegression(max_iter=2000)),
        ("logistic_balanced", LogisticRegression(class_weight="balanced", max_iter=2000)),
        ("decision_tree", DecisionTreeClassifier(max_depth=6, min_samples_leaf=20 if args.demo else 100,
                                                  class_weight="balanced", random_state=SEED)),
    ]:
        model.fit(z[tr], y.iloc[tr])
        results[name] = metric(y.iloc[te], model.predict_proba(z[te])[:, 1])

    if not args.demo:
        svm_i = rng.choice(tr, min(8000, len(tr)), replace=False)
        if y.iloc[svm_i].nunique() == 2:
            svm = SVC(C=.5, class_weight="balanced").fit(z[svm_i], y.iloc[svm_i])
            svc_cal = LogisticRegression().fit(svm.decision_function(z[cal])[:, None], y.iloc[cal])
            results["svm_sample"] = metric(y.iloc[te], svc_cal.predict_proba(svm.decision_function(z[te])[:, None])[:, 1])

    spw = float((y.iloc[tr] == 0).sum() / y.iloc[tr].sum())
    def tune_model(cls, grid, **fixed):
        best = (-1, None)
        for params in ParameterSampler(grid, n_iter=min(args.trials, np.prod([len(v) for v in grid.values()])), random_state=SEED):
            model = cls(**params, **fixed).fit(zx[tr], y.iloc[tr])
            ap = average_precision_score(y.iloc[tune], model.predict_proba(zx[tune])[:, 1])
            if ap > best[0]:
                best = (ap, model)
        return best[1]

    models["random_forest"] = tune_model(RandomForestClassifier,
        {"max_depth": [8, 12, 16], "min_samples_leaf": [10, 20, 50]},
        n_estimators=80 if args.demo else 200, class_weight="balanced_subsample",
        n_jobs=args.jobs, random_state=SEED)
    if args.demo:
        models["hist_gradient_boosting"] = tune_model(HistGradientBoostingClassifier,
            {"max_depth": [3, 5], "learning_rate": [.05, .1]},
            max_iter=100, random_state=SEED)
        models["logistic_segments"] = LogisticRegression(max_iter=2000).fit(zx[tr], y.iloc[tr])
        ablation_base = "hist_gradient_boosting"
    else:
        models["xgboost"] = tune_model(XGBClassifier,
            {"max_depth": [3, 4, 6], "learning_rate": [.02, .05], "n_estimators": [200, 400]},
            scale_pos_weight=spw, subsample=.8, n_jobs=args.jobs, random_state=SEED)
        models["lightgbm"] = tune_model(LGBMClassifier,
            {"num_leaves": [15, 31, 63], "learning_rate": [.02, .05], "n_estimators": [200, 400]},
            scale_pos_weight=spw, min_child_samples=100, verbosity=-1, n_jobs=args.jobs, random_state=SEED)
        models["stacking"] = StackingClassifier(list(models.items()), final_estimator=LogisticRegression(),
            cv=3, stack_method="predict_proba", n_jobs=1).fit(zx[tr], y.iloc[tr])
        ablation_base = "lightgbm"
    for name, model in models.items():
        results[name] = metric(y.iloc[te], model.predict_proba(zx[te])[:, 1])
    tune_scores = {name: float(average_precision_score(y.iloc[tune], model.predict_proba(zx[tune])[:, 1]))
                   for name, model in models.items()}
    best_name = max(tune_scores, key=tune_scores.get)
    clf = models[best_name]
    from sklearn.base import clone
    # Matched ablations: both use the same model settings; pricing removal also excludes
    # all cluster/anomaly features so pricing cannot enter indirectly through them.
    no_segments = clone(models[ablation_base]).fit(z[tr], y.iloc[tr])
    results["ablation_no_segments"] = metric(y.iloc[te], no_segments.predict_proba(z[te])[:, 1])
    clean = x.drop(columns=PRICING_FEATURES)
    clean_z = make_prep(clean.columns).fit(clean.iloc[tr]).transform(clean)
    no_pricing = clone(models[ablation_base]).fit(clean_z[tr], y.iloc[tr])
    results["ablation_no_lender_pricing"] = metric(y.iloc[te], no_pricing.predict_proba(clean_z[te])[:, 1])

    # LGD uses defaults with complete financial outcomes and positive funded amount.
    lgd = ((df.funded_amnt - df.total_rec_prncp - df.recoveries + df.collection_recovery_fee)
           / df.funded_amnt.where(df.funded_amnt > 0)).clip(0, 1)
    lgd_valid = (y == 1) & lgd.notna() & np.isfinite(lgd)
    def valid(ix):
        return ix[lgd_valid.iloc[ix].to_numpy()]
    tr_d, tune_d, te_d = valid(tr), valid(tune), valid(te)
    if min(map(len, [tr_d, tune_d, te_d])) < 3:
        raise ValueError("Insufficient defaulted loans with valid loss outcomes")
    reg = {"ridge": Ridge(1), "lasso": Lasso(.001, max_iter=5000),
           "gradient_boosting": HistGradientBoostingRegressor(max_depth=3, learning_rate=.05, random_state=SEED)}
    losses = {}
    for name, model in reg.items():
        model.fit(zx[tr_d], lgd.iloc[tr_d])
        losses[name] = {"val_MAE": float(mean_absolute_error(lgd.iloc[tune_d], np.clip(model.predict(zx[tune_d]), 0, 1))),
                        "test_MAE": float(mean_absolute_error(lgd.iloc[te_d], np.clip(model.predict(zx[te_d]), 0, 1)))}
    best_reg = min(losses, key=lambda n: losses[n]["val_MAE"])
    baseline = float(lgd.iloc[tr_d].mean())
    losses["mean_baseline"] = {"val_MAE": float(mean_absolute_error(lgd.iloc[tune_d], np.full(len(tune_d), baseline))),
                              "test_MAE": float(mean_absolute_error(lgd.iloc[te_d], np.full(len(te_d), baseline)))}
    # Isotonic calibration uses its own validation subset, distinct from tuning and policy.
    iso_cal = IsotonicRegression(out_of_bounds="clip").fit(clf.predict_proba(zx[cal])[:, 1], y.iloc[cal])
    prob = iso_cal.predict(clf.predict_proba(zx)[:, 1])
    results["final_calibrated_" + best_name] = metric(y.iloc[te], prob[te])

    profit = (df.total_pymnt - df.funded_amnt - df.collection_recovery_fee).to_numpy()
    pol_valid = pol[np.isfinite(profit[pol])]
    test_valid = te[np.isfinite(profit[te])]
    if len(pol_valid) < 30 or not len(test_valid):
        raise ValueError("Insufficient complete cash-flow outcomes for policy evaluation")
    thresholds = np.r_[0.0, np.linspace(.02, .98, 97), 1.000001]
    objective = [float(profit[pol_valid][prob[pol_valid] < t].sum()) for t in thresholds]
    t_high = float(thresholds[np.argmax(objective)])
    t_low = .75 * t_high
    names = list(prep.get_feature_names_out()) + [f"segment_{i}" for i in range(k)] + [f"gmm_{i}" for i in range(k)] + ["anomaly_score"]
    versions = {pkg: importlib.metadata.version(pkg) for pkg in ["numpy", "pandas", "scikit-learn", "joblib"]}
    if not args.demo:
        versions.update({pkg: importlib.metadata.version(pkg) for pkg in ["lightgbm", "xgboost", "shap"]})
    metadata = {
        "schema_version": SCHEMA_VERSION, "source": source, "model": best_name, "loss_model": best_reg,
        "created_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED, "sample_size": len(df),
        "split_sizes": {name: len(idx) for name, idx in [("train", tr), ("tune", tune), ("calibration", cal), ("policy", pol), ("test", te)]},
        "test_metrics": results["final_calibrated_" + best_name], "test_default_rate": float(y.iloc[te].mean()),
        "test_loss_mae": losses[best_reg]["test_MAE"], "tuning_pr_auc": tune_scores,
        "t_low": t_low, "t_high": t_high, "versions": versions,
        "warning": "Educational research only; not suitable for real lending decisions or pricing.",
    }
    b.update(clf=clf, iso_cal=iso_cal, lgd=reg[best_reg], t_high=t_high, t_low=t_low,
             names=names, reference=training_reference(df.iloc[tr]), metadata=metadata)
    out = score(b, df.iloc[te])
    approved = out.decision.reindex(test_valid).eq("approve").to_numpy()
    money = {"approve_all": float(profit[test_valid].sum()),
             "model_below_reject_threshold": float(profit[test_valid][prob[test_valid] < t_high].sum()),
             "auto_approve_only": float(profit[test_valid][approved].sum())}
    actual_valid = te[(y.iloc[te].eq(0) | lgd_valid.iloc[te]).to_numpy() & df.funded_amnt.iloc[te].notna().to_numpy()]
    realized = np.where(y.iloc[actual_valid] == 1, lgd.iloc[actual_valid]*df.funded_amnt.iloc[actual_valid], 0)
    write_json(output/"decisions.json", {"source": source, "t_low": t_low, "t_high": t_high, "test_profit": money,
        "test_profit_complete_rows": len(test_valid), "decisions": {k: int(v) for k, v in out.decision.value_counts().items()},
        "loss_comparison_rows": len(actual_valid),
        "expected_loss_total": float(out.expected_loss.reindex(actual_valid).sum()),
        "actual_loss_total": float(realized.sum())})
    pd.DataFrame(results).T.to_csv(output/"classification_results.csv", index_label="model")
    pd.DataFrame(losses).T.to_csv(output/"loss_results.csv", index_label="model")
    write_json(output/"model_metadata.json", metadata)

    # Evaluation graphics are held-out test only.
    raw_p = clf.predict_proba(zx[te])[:, 1]
    fpr, tpr, _ = roc_curve(y.iloc[te], prob[te])
    plt.plot(fpr, tpr, label=f"AUC {metadata['test_metrics']['ROC_AUC']:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray"); plt.legend()
    save_plot(output/"roc_curve.png", "Held-out ROC", "False positive rate", "True positive rate")
    precision, recall, _ = precision_recall_curve(y.iloc[te], prob[te])
    plt.plot(recall, precision); plt.axhline(y.iloc[te].mean(), ls="--", color="gray")
    save_plot(output/"precision_recall.png", "Held-out precision–recall", "Recall", "Precision")
    for label, pp in [("Raw model", raw_p), ("Calibrated", prob[te])]:
        observed, predicted = calibration_curve(y.iloc[te], pp, n_bins=10, strategy="quantile")
        plt.plot(predicted, observed, marker="o", label=label)
    plt.plot([0,1], [0,1], "--", color="gray"); plt.legend()
    save_plot(output/"calibration.png", "Held-out reliability", "Mean predicted probability", "Observed fraction")
    pd.DataFrame({"default": y.iloc[te], "probability": prob[te], "decision": out.decision,
                  "expected_loss": out.expected_loss}).to_csv(output/"test_predictions.csv", index=False)

    if not args.demo:
        si = rng.choice(te, min(2000, len(te)), replace=False)
        sv = shap.TreeExplainer(models["lightgbm"]).shap_values(zx[si])
        if isinstance(sv, list):
            sv = sv[1]
        elif np.asarray(sv).ndim == 3:
            sv = np.asarray(sv)[:, :, 1]
        shap.summary_plot(sv, zx[si], feature_names=names, show=False)
        save_plot(output/"shap_summary.png", "LightGBM benchmark only (not necessarily final model)")

    # Group comparisons are descriptive, not a demonstration of fairness.
    income_bins = np.unique(x.annual_inc.iloc[tr].dropna().quantile([.25, .5, .75]).dropna())
    income_group = pd.cut(x.annual_inc, bins=np.r_[-np.inf, income_bins, np.inf], duplicates="drop")
    groups = {"home": df.home_ownership, "income": income_group, "state": df.addr_state, "segment": pd.Series(seg)}
    rows = []
    for group, key in groups.items():
        for val, idx in key.iloc[te].groupby(key.iloc[te], observed=True).groups.items():
            if len(idx) < (30 if args.demo else 200):
                continue
            rows.append({"group": group, "value": str(val), "n": len(idx),
                         "default_rate": y.loc[idx].mean(), "mean_pred": prob[idx].mean(),
                         "ROC_AUC": roc_auc_score(y.loc[idx], prob[idx]) if y.loc[idx].nunique() == 2 else np.nan,
                         "approval_rate": out.decision.loc[idx].eq("approve").mean()})
    pd.DataFrame(rows, columns=["group","value","n","default_rate","mean_pred","ROC_AUC","approval_rate"]).to_csv(output/"group_performance.csv", index=False)
    if args.rejected:
        if args.demo:
            raise ValueError("Do not combine a real rejected CSV with synthetic data")
        compare_rejected(resolve_file(args.rejected), x, output)
    drift = pd.DataFrame({"feature": nums, "PSI": [psi(x[c].iloc[tr], x[c].iloc[te]) for c in nums],
                          "train_missing": [x[c].iloc[tr].isna().mean() for c in nums],
                          "test_missing": [x[c].iloc[te].isna().mean() for c in nums]})
    drift.sort_values("PSI", ascending=False).to_csv(output/"drift.csv", index=False)
    tmp = output/"model.joblib.tmp"
    joblib.dump(b, tmp, compress=3)
    tmp.replace(output/"model.joblib")
    from support import build_profile, write_profile
    write_profile(build_profile(b, x.iloc[tr], prob[pol], prob[te], y.iloc[te]), output)
    if not args.rejected:
        (output/"accepted_vs_rejected.csv").unlink(missing_ok=True)
    print(f"Selected: {best_name}; held-out metrics: {metadata['test_metrics']}; artifacts: {output}", flush=True)
    return metadata


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true", help="use only generated fictional data; no external dataset needed")
    ap.add_argument("--accepted", default="/kaggle/input/**/accepted*.csv*")
    ap.add_argument("--rejected", default=None, help="optional explicit rejected CSV or glob")
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--output", default="outputs")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--trials", type=int, default=None)
    args = ap.parse_args()
    args.sample = args.sample if args.sample is not None else (6000 if args.demo else 120000)
    args.trials = args.trials if args.trials is not None else (2 if args.demo else 6)
    if args.sample < 500 or args.jobs < 1 or args.trials < 1:
        ap.error("sample must be >=500; jobs and trials must be positive")
    try:
        with threadpool_limits(limits=args.jobs):
            train(args)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        ap.exit(2, f"Training failed: {exc}\n")


if __name__ == "__main__":
    main()
