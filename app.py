"""Interactive dashboard for the educational CreditLens model."""
import json

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from creditlens import explain, load_model, model_path
from support import load_profile, simulate
from schemas import EMPLOYMENTS, HOMES, PURPOSES, STATES, SUBGRADES, VERIFICATIONS, LoanApplication

st.set_page_config(page_title="CreditLens · Risk lab", page_icon="🔎", layout="wide")

st.title("CreditLens")
st.caption("Credit risk research lab  /  Probability · Loss severity · Portfolio analysis")

try:
    b = load_model()
except Exception:
    st.error("No compatible model found. Train a local educational demo to get started.")
    st.code("python train.py --demo")
    st.stop()

try:
    profile = load_profile(b)
except (ValueError, OSError) as exc:
    st.error(str(exc))
    st.info("Build the matching support profile using the original dataset. See the 2.1 update instructions.")
    st.stop()

meta = b["metadata"]
src = meta["source"]
if src == "synthetic_demo":
    st.warning("SYNTHETIC DEMO — fictional training loans and outcomes. Metrics and simulated decisions do not represent real-world credit performance.")
else:
    st.warning("HISTORICAL RESEARCH — model trained on selected approved loans. Not suitable for real lending or pricing decisions.")

with st.sidebar:
    st.header("Model")
    st.write(meta["model"].replace("_", " ").title())
    st.caption(f"Source: {src.replace('_', ' ')}")
    st.metric("Training & evaluation rows", f"{meta['sample_size']:,}")
    st.metric("Held-out PR-AUC", f"{meta['test_metrics']['PR_AUC']:.3f}")
    st.metric("Held-out ROC-AUC", f"{meta['test_metrics']['ROC_AUC']:.3f}")
    st.caption("Historical 36-month cohort · 2015 held-out test")
    st.divider()
    bands = profile["risk_band_thresholds"]
    st.caption("Reference score bands (2014 policy subset)")
    st.write(f"Elevated: ≥ {bands['p80']:.1%} · Higher: ≥ {bands['p95']:.1%}")
    st.caption("These are descriptive percentile-derived score bands, not approval criteria.")
    st.write("Educational use only")
    st.caption("No real borrower data should be entered. The simulated policy is not a lending recommendation.")

assess, batch, evaluation, method = st.tabs(["Application simulation", "Batch simulator", "Model evaluation", "Method & limitations"])
with assess:
    st.subheader("Applicant profile")
    with st.form("application"):
        a, c, d = st.columns(3)
        f = {"term": "36 months", "issue_d": "Dec-2015"}
        with a:
            st.markdown("**Loan & income**")
            amount_bounds = profile["numeric"]["loan_amnt"]
            st.caption(f"Observed training loan amounts: ${amount_bounds['min']:,.0f}–${amount_bounds['max']:,.0f}. Outside these ranges, scoring is withheld.")
            f["loan_amnt"] = st.number_input("Loan amount ($)", 100.0, 1000000.0, 10000.0, step=500.0)
            f["int_rate"] = st.number_input("Annual interest rate (%)", 0.0, 100.0, 12.0)
            st.caption("36-month installment is calculated from amount and rate at submission.")
            f["annual_inc"] = st.number_input("Annual income ($)", 1.0, 100000000.0, 60000.0, step=1000.0)
            f["dti"] = st.number_input("Debt-to-income (%)", 0.0, 1000.0, 18.0)
            f["sub_grade"] = st.selectbox("Lender sub-grade", SUBGRADES, index=7)
            f["purpose"] = st.selectbox("Loan purpose", PURPOSES)
        with c:
            st.markdown("**Credit history**")
            f["fico_range_low"] = st.number_input("FICO lower bound", 300, 850, 690)
            f["revol_util"] = st.number_input("Credit utilization (%)", 0.0, 1000.0, 50.0)
            f["revol_bal"] = st.number_input("Revolving balance ($)", 0.0, 10000000.0, 12000.0)
            f["open_acc"] = st.number_input("Open accounts", 0, 1000, 10)
            f["total_acc"] = st.number_input("Total accounts", 0, 1000, 22)
            f["inq_last_6mths"] = st.number_input("Inquiries (6 months)", 0, 1000, 1)
            f["earliest_cr_line"] = st.text_input("First credit line (Mon-YYYY)", "Jan-2002")
        with d:
            st.markdown("**Profile & records**")
            f["home_ownership"] = st.selectbox("Home ownership", HOMES)
            f["emp_length"] = st.selectbox("Employment length", EMPLOYMENTS, index=5)
            f["verification_status"] = st.selectbox("Income verification", VERIFICATIONS)
            f["addr_state"] = st.selectbox("State", STATES, index=STATES.index("CA"))
            f["delinq_2yrs"] = st.number_input("Delinquencies (2 years)", 0, 1000, 0)
            f["pub_rec"] = st.number_input("Public records", 0, 1000, 0)
            f["mort_acc"] = st.number_input("Mortgage accounts", 0, 1000, 1)
            f["pub_rec_bankruptcies"] = st.number_input("Bankruptcies", 0, 1000, 0)
        clicked = st.form_submit_button("Run simulation", type="primary", use_container_width=True)
    result_key = "result_v21_" + meta["created_utc"]
    if clicked:
        st.session_state.pop(result_key, None)
        try:
            loan = LoanApplication.model_validate(f)
            df = pd.DataFrame([loan.model_dump()])
            r = simulate(b, profile, df)[0]
            if r["status"] != "scored":
                st.error("Outside observed training scope — no risk score or decision produced.")
                st.caption(f"Calculated monthly installment: ${loan.installment:,.2f}")
                for issue in r["scope_issues"]:
                    st.write("• " + issue)
            else:
                st.session_state[result_key] = (r, explain(b, df), loan.installment)
        except ValidationError as exc:
            st.error(str(exc))
    if result_key in st.session_state:
        r, explanation, installment = st.session_state[result_key]
        st.divider()
        st.subheader("Simulation results")
        st.caption(f"Calculated monthly installment: ${installment:,.2f} · Research only")
        cols = st.columns(4)
        cols[0].metric("Default probability (PD)", f"{r['default_prob']:.1%}")
        cols[1].metric("Loss given default (LGD)", f"{r['loss_share']:.1%}")
        cols[2].metric("Expected loss", f"${r['expected_loss']:,.2f}")
        cols[3].metric("Relative score band", r["risk_band"])
        st.progress(float(r["default_prob"]), text="Estimated default probability")
        st.caption(f"Profile cluster {r['segment']} · Anomaly flag: {'Yes' if r['anomaly'] else 'No'}")
        st.caption("A lower score means lower relative model score, not a safe or eligible loan.")
        with st.expander("Original historical cash-flow policy (experimental)"):
            st.write(f"Simulated label: **{r['decision'].upper()}**")
            st.write(f"Review threshold: {b['t_low']:.2%} · Reject threshold: {b['t_high']:.2%}")
            st.caption("The original policy is unchanged for comparison. It is not an underwriting decision and does not incorporate funding costs.")
        st.markdown("**Model sensitivity**")
        st.bar_chart(pd.DataFrame({"Raw score difference (percentage points)": pd.Series(explanation)*100}))
        st.caption("Positive means the original input produces a higher uncalibrated classifier score than replacing that group with the training reference. Effects overlap, are not additive or causal, and are not adverse-action reasons.")

with batch:
    st.subheader("Simulate a portfolio")
    st.write("Upload up to 100 fictional applications as CSV. Column names match the API request schema.")
    example = LoanApplication(loan_amnt=10000, int_rate=12, installment=332, annual_inc=60000, dti=18,
                              fico_range_low=690, sub_grade="B3").model_dump()
    st.download_button("Download example CSV", pd.DataFrame([example]).to_csv(index=False), "example_applications.csv", "text/csv")
    uploaded = st.file_uploader("Fictional applications", type="csv")
    if uploaded is not None and st.button("Run batch simulation", type="primary"):
        try:
            raw = pd.read_csv(uploaded)
            if not 1 <= len(raw) <= 100:
                raise ValueError("CSV must contain 1–100 applications")
            if raw.columns.duplicated().any():
                raise ValueError("Duplicate column names")
            loans = []
            for i, row in raw.iterrows():
                try:
                    loans.append(LoanApplication.model_validate(row.dropna().to_dict()).model_dump())
                except ValidationError as exc:
                    raise ValueError(f"CSV row {i+2}: {exc}") from exc
            rows = simulate(b, profile, pd.DataFrame(loans))
            results = pd.DataFrame(rows)
            scored = results[results.status == "scored"]
            cols = st.columns(3)
            cols[0].metric("Scored loans", len(scored))
            cols[1].metric("Outside scope", len(results)-len(scored))
            cols[2].metric("Mean PD (scored only)", f"{scored.default_prob.mean():.1%}" if len(scored) else "—")
            if len(scored):
                st.caption(f"Expected loss over scored rows only: ${scored.expected_loss.sum():,.2f}")
            st.dataframe(results, use_container_width=True)
            st.download_button("Download results", results.to_csv(index=False), "creditlens_results.csv", "text/csv")
        except (ValueError, pd.errors.ParserError) as exc:
            st.error(str(exc))

with evaluation:
    st.subheader("Held-out evaluation · 2015")
    cols = st.columns(4)
    for col, label, key in zip(cols, ["ROC-AUC", "PR-AUC", "Brier score"], ["ROC_AUC", "PR_AUC", "Brier"]):
        col.metric(label, f"{meta['test_metrics'][key]:.3f}")
    cols[3].metric("Default prevalence", f"{meta['test_default_rate']:.1%}")
    st.caption("Higher ROC-AUC / PR-AUC is better; lower Brier score is better. PR-AUC baseline is prevalence.")
    st.markdown("**Relative score bands — held-out descriptive evaluation**")
    st.dataframe(pd.DataFrame(profile["test_band_summary"]), use_container_width=True, hide_index=True)
    st.caption("Cutoffs at the 80th and 95th percentile of calibrated PD on the separate 2014 policy subset. Tied scores go to the higher band; test counts are not forced percentages. Bands are not approval criteria.")
    folder = model_path().parent
    for label, filename in [("Classifier comparison", "classification_results.csv"),
                            ("Loss estimation", "loss_results.csv"), ("Group diagnostics", "group_performance.csv"),
                            ("Drift diagnostics", "drift.csv")]:
        path = folder/filename
        if path.is_file():
            st.markdown(f"**{label}**")
            st.dataframe(pd.read_csv(path), use_container_width=True, hide_index=True)
    cards = st.columns(3)
    for col, fname in zip(cards, ["roc_curve.png", "precision_recall.png", "calibration.png"]):
        if (folder/fname).is_file():
            col.image(str(folder/fname), use_container_width=True)
    if (folder/"decisions.json").is_file():
        with st.expander("Historical cash-flow policy simulation"):
            st.json(json.loads((folder/"decisions.json").read_text()))
            st.caption("Simple historical cash flows; no discounting, funding costs, operational costs, or counterfactual default estimates.")
    st.caption("Group metrics and PSI are exploratory diagnostics, not fairness certification or production drift monitoring.")

with method:
    st.markdown("""
### Experiment design
- Training: through 2013; tuning, calibration and policy selection: separate 2014 subsets; held-out test: 2015.
- Preprocessing, PCA, K-means, GMM and anomaly detection fit only on training data.
- Model selection uses validation PR-AUC; calibrated PD and bounded LGD produce expected loss = PD × LGD × requested loan amount.
- Application inputs outside observed training feature ranges or categories are withheld; these simple support checks do not detect all distribution shifts.
- Relative bands use 2014 policy-subset score percentiles, not lending decisions.
- Local sensitivity uses the selected classifier’s raw (uncalibrated) probability score, replacing one group of fields with a training reference.

### Important limitations
- Synthetic data are fictional. Even the historical path uses only selected approved loans with observed outcomes.
- Grade, installment and interest rate reflect the lender's existing assessment; they are not pre-pricing applicant-only information.
- Region and other attributes may reflect unequal access to credit. Descriptive group comparisons do not establish fairness or compliance.
- This is a research demonstrator, not a production loan approval, pricing, or adverse-action system.
""")
    st.json(meta)
