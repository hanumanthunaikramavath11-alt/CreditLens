"""CreditLens educational API, with support checks and relative-score bands."""
from fastapi import FastAPI, HTTPException
import pandas as pd

from creditlens import explain, load_model
from schemas import BatchRequest, LoanApplication
from support import load_profile, simulate

app = FastAPI(title="CreditLens API", version="2.1.0",
              description="Educational research; not a lending eligibility or pricing system.")


def model_or_503():
    try:
        b = load_model()
        return b, load_profile(b)
    except (FileNotFoundError, ValueError, ImportError, OSError, EOFError) as exc:
        raise HTTPException(503, "Model or matching support profile unavailable. Run build_support_profile.py or train.py.") from exc


@app.get("/")
def root():
    return {"service": "CreditLens", "version": "2.1.0", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    b, _ = model_or_503()
    return {"status": "ready", "source": b["metadata"]["source"], "model": b["metadata"]["model"]}


@app.get("/model-info")
def model_info():
    b, profile = model_or_503()
    return {**b["metadata"], "risk_band_thresholds": profile["risk_band_thresholds"]}


@app.post("/predict")
def predict(loan: LoanApplication):
    b, profile = model_or_503()
    df = pd.DataFrame([loan.model_dump()])
    result = simulate(b, profile, df)[0]
    if result["status"] == "scored":
        result["explanation"] = explain(b, df)
        result["explanation_method"] = "Raw classifier sensitivity against training reference; uncalibrated, not causal."
    return {**result, "monthly_installment": loan.installment,
            "source": b["metadata"]["source"], "warning": b["metadata"]["warning"]}


@app.post("/batch")
def batch(body: BatchRequest):
    b, profile = model_or_503()
    df = pd.DataFrame([loan.model_dump() for loan in body.applications])
    return {"count": len(df), "predictions": simulate(b, profile, df), "source": b["metadata"]["source"],
            "warning": b["metadata"]["warning"]}
