"""Offline unit and integration checks against locally generated artifacts."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from pydantic import ValidationError
from threadpoolctl import threadpool_limits

from api import app
from creditlens import features, num, score, explain, load_model, ROOT
from demo_data import generate_demo
from schemas import LoanApplication, BatchRequest
from train import psi, split_data, load_accepted


def example():
    return json.loads((ROOT/"examples"/"application.json").read_text())


class FeaturesTests(unittest.TestCase):
    def test_parser(self):
        values = num(pd.Series([" 36 months", "15.5%", "10+ years", "1,000", -2.5, None]))
        np.testing.assert_allclose(values.iloc[:5], [36, 15.5, 10, 1000, -2.5])
        self.assertTrue(pd.isna(values.iloc[5]))

    def test_feature_values_and_leakage(self):
        payload = example()
        payload.update(loan_status="Charged Off", total_pymnt=1000, recoveries=100, emp_length="< 1 year")
        x = features(pd.DataFrame([payload]))
        self.assertNotIn("loan_status", x)
        self.assertNotIn("total_pymnt", x)
        self.assertAlmostEqual(x.emp_years.iloc[0], 0)
        self.assertAlmostEqual(x.loan_to_income.iloc[0], 10000/60000)
        self.assertAlmostEqual(x.credit_years.iloc[0], 13.9, places=1)

    def test_zero_income_no_infinity(self):
        d = example()
        d["annual_inc"] = 0
        x = features(pd.DataFrame([d]))
        self.assertTrue(pd.isna(x.loan_to_income.iloc[0]))

    def test_psi_missing_and_shift(self):
        self.assertAlmostEqual(psi([1, 2, 3, np.nan], [1, 2, 3, np.nan]), 0)
        self.assertGreater(psi(np.arange(100), np.arange(100)+200), .25)
        self.assertIsNone(psi([np.nan], [1]))

    def test_demo_is_deterministic(self):
        pd.testing.assert_frame_equal(generate_demo(500), generate_demo(500))

    def test_split_exclusive_and_temporal(self):
        d = generate_demo(3000)
        years = pd.to_datetime(d.issue_d, format="%b-%Y").dt.year
        y = (d.loan_status != "Fully Paid").astype(int)
        splits = split_data(years, y)
        self.assertEqual(len(np.unique(np.concatenate(splits))), len(d))
        tr, tune, cal, pol, test = splits
        self.assertTrue((years.iloc[tr] <= 2013).all())
        for val in (tune, cal, pol):
            self.assertTrue((years.iloc[val] == 2014).all())
        self.assertTrue((years.iloc[test] == 2015).all())

    def test_accepted_csv_load(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"accepted.csv"
            generate_demo(600).to_csv(path, index=False)
            out = load_accepted(path, 500)
            self.assertEqual(len(out), 500)


class ValidationTests(unittest.TestCase):
    def test_defaults(self):
        d = LoanApplication.model_validate(example())
        self.assertEqual(d.grade, "B")
        self.assertEqual(d.fico_range_high, 694)

    def test_invalid_inputs(self):
        for change in [
            {"loan_amnt": -1}, {"annual_inc": 0}, {"dti": float("inf")}, {"term": "60 months"},
            {"sub_grade": "X1"}, {"grade": "A"}, {"fico_range_high": 600},
            {"earliest_cr_line": "Jan-2020"}, {"addr_state": "XX"}, {"open_acc": 30},
            {"loan_status": "Fully Paid"},
        ]:
            with self.subTest(change=change), self.assertRaises(ValidationError):
                LoanApplication.model_validate({**example(), **change})

    def test_batch_size(self):
        with self.assertRaises(ValidationError):
            BatchRequest(applications=[])


class ModelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=2)
        cls.b = load_model()
        cls.loan = LoanApplication.model_validate(example())
        cls.df = pd.DataFrame([cls.loan.model_dump()])
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_model_metadata(self):
        self.assertEqual(self.b["metadata"]["schema_version"], 2)
        self.assertEqual(self.b["metadata"]["source"], "synthetic_demo")

    def test_scoring_contract(self):
        r = score(self.b, self.df).iloc[0]
        self.assertTrue(0 <= r.default_prob <= 1)
        self.assertTrue(0 <= r.loss_share <= 1)
        self.assertAlmostEqual(r.expected_loss, r.default_prob*r.loss_share*self.loan.loan_amnt)
        self.assertIn(r.decision, {"approve", "review", "reject"})

    def test_explanation(self):
        effects = explain(self.b, self.df)
        self.assertEqual(len(effects), 6)
        self.assertTrue(all(np.isfinite(v) and abs(v) <= 1 for v in effects.values()))

    def test_api_health_and_metadata(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.get("/model-info").json()["source"], "synthetic_demo")

    def test_api_single_batch_parity(self):
        r = self.client.post("/predict", json=example())
        self.assertEqual(r.status_code, 200, r.text)
        bulk = self.client.post("/batch", json={"applications": [example(), example()]})
        self.assertEqual(bulk.status_code, 200, bulk.text)
        self.assertEqual(bulk.json()["count"], 2)
        self.assertAlmostEqual(r.json()["default_prob"], bulk.json()["predictions"][0]["default_prob"])
        self.assertEqual(r.json()["source"], "synthetic_demo")

    def test_api_invalid_payload(self):
        self.assertEqual(self.client.post("/predict", json={**example(), "loan_amnt": -1}).status_code, 422)

    def test_api_missing_artifact(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"CREDITLENS_MODEL": td+"/missing.joblib"}):
            self.assertEqual(self.client.get("/health").status_code, 503)


if __name__ == "__main__":
    unittest.main()
