"""Reconstruct model-specific support from the ORIGINAL dataset; no retraining."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from creditlens import features, load_model, score
from support import build_profile, write_profile
from train import load_accepted, resolve_file, split_data, OUTCOME, RAW


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--accepted", help="Same accepted CSV used for the original training")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    path = Path(a.model).expanduser().resolve()
    b = load_model(path)
    meta = b["metadata"]
    if meta["source"] == "synthetic_demo":
        if not a.demo or a.accepted:
            ap.error("Use --demo for a synthetic model")
        from demo_data import generate_demo
        df = generate_demo(meta["sample_size"], meta["seed"])
    else:
        if not a.accepted or a.demo:
            ap.error("Provide the exact original accepted CSV with --accepted")
        print("Reconstructing original sample (no training) ...", flush=True)
        df = load_accepted(resolve_file(a.accepted), meta["sample_size"])
    df = df.reindex(columns=RAW+OUTCOME).reset_index(drop=True)
    year = pd.to_datetime(df.issue_d, format="%b-%Y", errors="coerce").dt.year
    y = (df.loan_status != "Fully Paid").astype(int)
    tr, tune, cal, pol, te = split_data(year, y)
    sizes = dict(zip(["train", "tune", "calibration", "policy", "test"], map(len, (tr, tune, cal, pol, te))))
    if sizes != meta["split_sizes"]:
        raise ValueError("Split counts differ: use exact original dataset and training version")
    # Verify held-out labels and spot-check probabilities against previously saved outputs.
    # This is a consistency check, not a cryptographic dataset fingerprint.
    pred = pd.read_csv(path.parent/"test_predictions.csv")
    if len(pred) != len(te) or not np.array_equal(pred["default"].to_numpy(), y.iloc[te].to_numpy()):
        raise ValueError("Held-out rows do not match; original CSV or ordering differs")
    check = np.linspace(0, len(te)-1, min(128, len(te)), dtype=int)
    with threadpool_limits(limits=1):
        reconstructed = score(b, df.iloc[te[check]]).default_prob.to_numpy()
        if not np.allclose(reconstructed, pred.probability.to_numpy()[check], atol=1e-7, rtol=1e-6):
            raise ValueError("Holdout probability check failed: original dataset/model is inconsistent")
        print("Verified holdout labels and 128 score checks; computing reference bands ...", flush=True)
        policy = score(b, df.iloc[pol]).default_prob.to_numpy()
        profile = build_profile(b, features(df.iloc[tr]), policy, pred.probability, pred["default"])
    write_profile(profile, path.parent)
    print(f"Saved: {path.parent/'support_profile.json'}")
    print("Research score bands:", profile["risk_band_thresholds"])
    print(pd.DataFrame(profile["test_band_summary"]).to_string(index=False))


if __name__ == "__main__":
    main()
