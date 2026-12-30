"""Deterministic fictional loans for offline engineering demonstrations only."""
import numpy as np
import pandas as pd


def generate_demo(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    year = rng.choice([2011, 2012, 2013, 2014, 2015], n, p=[.15, .18, .27, .20, .20])
    income = np.round(np.clip(rng.lognormal(11.0, .55, n), 18000, 250000), -2)
    amount = np.round(rng.uniform(2000, 26000, n), -2)
    fico = np.clip(np.round(rng.normal(690, 40, n)), 580, 815).astype(int)
    dti = np.round(rng.uniform(4, 39, n), 1)
    utilization = np.round(rng.uniform(5, 95, n), 1)
    grade_idx = np.clip(((760 - fico) / 25 + rng.normal(0, .8, n)).astype(int), 0, 6)
    grade = np.array(list("ABCDEFG"))[grade_idx]
    rate = np.round(6 + 2.5 * grade_idx + rng.uniform(0, 3, n), 2)
    monthly = rate / 1200
    payment = np.round(amount * monthly / (1 - (1 + monthly) ** -36), 2)
    # Invented signal, not modeled on any real borrower or credit bureau data.
    logit = -1.65 + .045*(dti-20) - .022*(fico-690) + .7*(amount/income-.2) + .018*(utilization-50) + .12*(year-2013)
    default = rng.random(n) < 1/(1+np.exp(-logit))
    severity = np.where(default, np.clip(rng.beta(3, 2, n), .05, .98), 0)
    recovery = np.where(default, amount * .025, 0)
    principal_paid = amount * (1-severity) - recovery
    collection_fee = np.where(default, recovery * .1, 0)
    total = np.where(default, principal_paid + recovery + amount*.04, payment*36)
    months = np.array(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    opens = rng.integers(3, 22, n)
    return pd.DataFrame({
        "loan_amnt": amount, "term": "36 months", "int_rate": rate, "installment": payment,
        "grade": grade, "sub_grade": [g + str(i) for g, i in zip(grade, rng.integers(1, 6, n))],
        "emp_length": rng.choice(["< 1 year", "1 year", "3 years", "5 years", "10+ years", None], n),
        "home_ownership": rng.choice(["RENT", "MORTGAGE", "OWN"], n),
        "annual_inc": income, "verification_status": rng.choice(["Verified", "Source Verified", "Not Verified"], n),
        "purpose": rng.choice(["debt_consolidation", "credit_card", "home_improvement", "other"], n),
        "addr_state": rng.choice(["CA", "TX", "NY", "FL", "IL", "WA"], n),
        "dti": dti, "delinq_2yrs": rng.poisson(.25, n),
        "earliest_cr_line": [f"Jan-{y}" for y in rng.integers(1985, 2008, n)],
        "fico_range_low": fico, "fico_range_high": fico+4, "inq_last_6mths": rng.poisson(1, n),
        "open_acc": opens, "pub_rec": rng.poisson(.1, n), "revol_bal": np.round(rng.uniform(500, 25000, n)),
        "revol_util": utilization, "total_acc": opens+rng.integers(1, 25, n),
        "mort_acc": rng.integers(0, 4, n), "pub_rec_bankruptcies": rng.binomial(1, .04, n),
        "issue_d": [f"{m}-{y}" for m, y in zip(rng.choice(months, n), year)],
        "loan_status": np.where(default, "Charged Off", "Fully Paid"),
        "funded_amnt": amount, "total_rec_prncp": principal_paid, "recoveries": recovery,
        "collection_recovery_fee": collection_fee, "total_pymnt": total,
    })
