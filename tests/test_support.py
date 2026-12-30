"""Regression tests for the 2.1 guardrails (run after generating demo artifacts)."""
import json
import unittest

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from threadpoolctl import threadpool_limits

from api import app
from creditlens import ROOT, load_model
from schemas import LoanApplication, monthly_installment
from support import band_labels, load_profile, simulate


class ScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=1)
        cls.b = load_model()
        cls.p = load_profile(cls.b)
        cls.f = json.loads((ROOT/"examples/application.json").read_text())
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_installment(self):
        self.assertAlmostEqual(monthly_installment(10000, 12), 332.14, places=2)
        self.assertAlmostEqual(monthly_installment(3600, 0), 100)
        f = {**self.f, "loan_amnt": 1000000, "installment": 3}
        self.assertEqual(self.client.post("/predict", json=f).status_code, 422)

    def test_scope_abstention(self):
        f = {**self.f, "loan_amnt": 1000000}
        f.pop("installment")
        result = self.client.post("/predict", json=f)
        self.assertEqual(result.status_code, 200)
        r = result.json()
        self.assertEqual(r["status"], "outside_training_scope")
        self.assertNotIn("decision", r)
        self.assertNotIn("default_prob", r)
        self.assertTrue(any("loan_amnt" in s for s in r["scope_issues"]))

    def test_batch_scope(self):
        f = {**self.f, "loan_amnt": 1000000}
        f.pop("installment")
        r = self.client.post("/batch", json={"applications": [self.f, f]}).json()
        self.assertEqual(r["predictions"][0]["status"], "scored")
        self.assertIn("risk_band", r["predictions"][0])
        self.assertEqual(r["predictions"][1]["status"], "outside_training_scope")

    def test_reference_bands(self):
        np.testing.assert_array_equal(
            band_labels([.05, .2, .3], {"p80": .2, "p95": .3}),
            ["Lower score", "Elevated score", "Higher score"],
        )

    def test_original_policy_preserved(self):
        loan = LoanApplication.model_validate(self.f)
        r = simulate(self.b, self.p, pd.DataFrame([loan.model_dump()]))[0]
        self.assertIn(r["decision"], {"approve", "review", "reject"})
        self.assertIn(r["risk_band"], {"Lower score", "Elevated score", "Higher score"})


if __name__ == "__main__":
    unittest.main()
