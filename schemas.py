"""Shared request validation for API and Streamlit."""
from datetime import datetime
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

STATES = "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split()
PURPOSES = "debt_consolidation credit_card home_improvement major_purchase small_business car medical moving vacation house wedding renewable_energy educational other".split()
HOMES = ["RENT", "MORTGAGE", "OWN", "OTHER", "NONE", "ANY"]
VERIFICATIONS = ["Verified", "Source Verified", "Not Verified"]
EMPLOYMENTS = ["< 1 year", "1 year"] + [f"{i} years" for i in range(2, 10)] + ["10+ years"]
SUBGRADES = [f"{g}{i}" for g in "ABCDEFG" for i in range(1, 6)]

def monthly_installment(amount: float, annual_rate: float, months: int = 36) -> float:
    """Standard fixed-rate amortization (excludes separate fees)."""
    r = annual_rate / 1200
    if r == 0:
        return round(amount / months, 2)
    return round(amount * r / (-math.expm1(-months * math.log1p(r))), 2)


class LoanApplication(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    loan_amnt: float = Field(gt=0, le=1_000_000)
    term: Literal["36 months", " 36 months"] = "36 months"
    int_rate: float = Field(ge=0, le=100)
    installment: float | None = Field(default=None, gt=0, le=100_000)
    annual_inc: float = Field(gt=0, le=100_000_000)
    dti: float = Field(ge=0, le=1000)
    fico_range_low: int = Field(ge=300, le=850)
    fico_range_high: int | None = Field(default=None, ge=300, le=850)
    sub_grade: str
    grade: str | None = None
    home_ownership: str = "RENT"
    purpose: str = "debt_consolidation"
    verification_status: str = "Verified"
    addr_state: str = "CA"
    emp_length: str = "5 years"
    earliest_cr_line: str = "Jan-2002"
    issue_d: str = "Dec-2015"
    revol_util: float | None = Field(default=None, ge=0, le=1000)
    revol_bal: float | None = Field(default=None, ge=0)
    open_acc: int | None = Field(default=None, ge=0, le=1000)
    total_acc: int | None = Field(default=None, ge=0, le=1000)
    inq_last_6mths: int | None = Field(default=None, ge=0, le=1000)
    delinq_2yrs: int | None = Field(default=None, ge=0, le=1000)
    pub_rec: int | None = Field(default=None, ge=0, le=1000)
    mort_acc: int | None = Field(default=None, ge=0, le=1000)
    pub_rec_bankruptcies: int | None = Field(default=None, ge=0, le=1000)

    @model_validator(mode="after")
    def check_consistency(self):
        self.term = self.term.strip()
        expected = monthly_installment(self.loan_amnt, self.int_rate)
        if expected <= 0:
            raise ValueError("Monthly installment must be positive after rounding")
        if self.installment is not None and abs(self.installment - expected) > max(1.0, .01 * expected):
            raise ValueError(f"Monthly installment is inconsistent with a 36-month fixed-rate scenario; expected about ${expected:,.2f}")
        self.installment = expected
        if self.sub_grade not in SUBGRADES:
            raise ValueError("sub_grade must be A1–G5")
        if self.grade is not None and self.grade != self.sub_grade[0]:
            raise ValueError("grade must match sub_grade")
        self.grade = self.sub_grade[0]
        if self.fico_range_high is None:
            self.fico_range_high = min(850, self.fico_range_low + 4)
        if self.fico_range_high < self.fico_range_low:
            raise ValueError("fico_range_high must be at least fico_range_low")
        for field, options in [
            ("home_ownership", HOMES), ("purpose", PURPOSES),
            ("verification_status", VERIFICATIONS), ("addr_state", STATES),
            ("emp_length", EMPLOYMENTS),
        ]:
            if getattr(self, field) not in options:
                raise ValueError(f"Invalid {field}: choose a documented value")
        try:
            first = datetime.strptime(self.earliest_cr_line, "%b-%Y")
            issue = datetime.strptime(self.issue_d, "%b-%Y")
        except ValueError as exc:
            raise ValueError("Dates must use Mon-YYYY (e.g. Jan-2002)") from exc
        if first > issue:
            raise ValueError("earliest_cr_line cannot be after issue_d")
        if self.open_acc is not None and self.total_acc is not None and self.open_acc > self.total_acc:
            raise ValueError("open_acc cannot exceed total_acc")
        return self


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    applications: list[LoanApplication] = Field(min_length=1, max_length=100)
