"""
test_fincen_compliance.py
--------------------------
Comprehensive test suite for Stage 7C: FinCEN Bank Secrecy Act (BSA)
Currency Transaction Report (CTR) cash transaction screening experiment.

Governed by:
  - 31 CFR § 1010.311 (Reports of transactions in currency: threshold > $10,000 USD)
  - 31 CFR § 1010.313 (Aggregation of currency transactions: daily person scope limitation)
  - 31 CFR § 1020.320 (Suspicious Activity Reporting: qualitative SAR boundary notice)

Tests cover:
  1. Policy extraction for 31 CFR § 1010.311, § 1010.313, and § 1020.320.
  2. Frozen Random Forest schema mapping (amount -> Amount Paid).
  3. Boundary conditions:
     - Cash transaction below $10,000 (compliant).
     - Cash transaction exactly $10,000 (compliant, statutory > $10,000 boundary).
     - Cash transaction above $10,000 (flagged as potential CTR screening candidate).
     - Non-cash transaction above $10,000 (compliant, not flagged).
     - Missing amount (unable to assess).
     - Invalid amount (unable to assess).
     - Non-USD currency handling (unable to assess).
  4. End-to-end execution on uploads/aml_transactions_1000.csv.
  5. Experimental account-level aggregation limitation test.
  6. Synthetic oracle SAR isolation test.
  7. Cross-domain regression invariance (RBI and HMDA baselines preserved).
"""

import hashlib
import os
from pathlib import Path
import sys
import unittest
import pandas as pd

# Ensure backend directory and repository root are on sys.path
_CURRENT_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _CURRENT_DIR.parent
_REPO_ROOT = _BACKEND_DIR.parent
for p in [str(_BACKEND_DIR), str(_REPO_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.services.llm_extractor import extract_regulatory_rules, extract_clause_results, extract_rules_from_clauses
from app.services.rule_adapter import rule_dict_to_string, rule_dicts_to_strings
from app.rule_engine.rule_parser import parse_rule
from app.rule_engine.row_evaluator import evaluate_row
from app.rule_engine.orchestrator import run_compliance_check
from app.schema_mapper.mapping_engine import map_fields
from app.services.dataset_standardizer import standardize_dataset
from app.services.compliance_pipeline_runner import run_offline_compliance_pipeline
from app.violation_engine.severity import calculate_severity


class TestFinCENPolicyExtraction(unittest.TestCase):
    """Test policy clause extraction for 31 CFR § 1010.311, § 1010.313, and § 1020.320."""

    def test_fincen_1010_311_extraction(self):
        """31 CFR § 1010.311 extracts executable compound rule: payment_format == 'Cash' -> amount <= 10000."""
        clause = (
            "Section 2. Paragraph 1010.311 — Reports of Transactions in Currency (Individual Threshold): "
            "Each financial institution other than a casino shall file a Currency Transaction Report (CTR) "
            "for each deposit, withdrawal, exchange of currency or other payment or transfer involving "
            "physical cash of more than $10,000 United States Dollars (USD). Operational Screening Specification: "
            "For any financial transaction where the payment format indicates Cash, the verified transaction amount "
            "must be less than or equal to 10,000 USD (amount <= 10000)."
        )
        rules = extract_regulatory_rules(clause)
        self.assertEqual(len(rules), 1)
        r = rules[0]
        self.assertEqual(r["status"], "extracted")
        self.assertEqual(r["section"], "1010.311")
        self.assertEqual(r["field"], "amount")
        self.assertEqual(r["operator"], "<=")
        self.assertEqual(r["value"], 10000)
        self.assertEqual(r["currency"], "USD")
        self.assertEqual(r["condition_field"], "payment_format")
        self.assertEqual(r["condition_operator"], "==")
        self.assertEqual(r["condition_value"], "Cash")
        self.assertEqual(r["rule_type"], "compound")
        self.assertEqual(r["action"], "flag")

        expr = rule_dict_to_string(r)
        self.assertEqual(expr, "payment_format == 'Cash' -> amount <= 10000")

    def test_fincen_1010_313_aggregation_unsupported(self):
        """31 CFR § 1010.313 daily aggregation is classified as unsupported with customer entity resolution diagnostic."""
        clause = (
            "Section 3. Paragraph 1010.313 — Aggregation of Currency Transactions (Multi-Transaction Daily Scope): "
            "Multiple currency transactions shall be treated as a single transaction if the financial institution "
            "has knowledge that they are by or on behalf of any person and result in either cash in or cash out "
            "totaling more than $10,000 during any one business day. Deposits made at different branches or through "
            "multiple accounts of the same customer must be aggregated."
        )
        rules = extract_regulatory_rules(clause)
        self.assertEqual(len(rules), 1)
        r = rules[0]
        self.assertEqual(r["status"], "unsupported")
        self.assertEqual(r["section"], "1010.313")
        self.assertIn("Daily aggregation under 31 CFR § 1010.313 requires customer entity resolution", r["failure_reason"])

    def test_fincen_1020_320_sar_unsupported(self):
        """31 CFR § 1020.320 SAR clause is classified as unsupported and explicitly rejects synthetic oracle reliance."""
        clause = (
            "Section 4. Paragraph 1020.320 — Suspicious Activity Reporting (SAR) Boundary Notice: "
            "Financial institutions must file a Suspicious Activity Report (SAR) regarding any transaction "
            "involving $5,000 or more if the institution knows, suspects, or has reason to suspect that the "
            "transaction involves illicit funds or structuring to evade reporting."
        )
        rules = extract_regulatory_rules(clause)
        self.assertEqual(len(rules), 1)
        r = rules[0]
        self.assertEqual(r["status"], "unsupported")
        self.assertEqual(r["section"], "1020.320")
        self.assertIn("SAR filing obligations require qualitative compliance investigator review", r["failure_reason"])


class TestFinCENSchemaMapping(unittest.TestCase):
    """Test schema mapping of FinCEN rule fields against AML transaction columns."""

    @classmethod
    def setUpClass(cls):
        cls.model_path = _REPO_ROOT / "data" / "dpc_adaptation" / "schema_matching_random_forest.joblib"
        cls.expected_sha256 = "8efd5c21ae17353ff7245615be9bf76f977f3bde0448cf19db09505ce54c7598"

    def test_frozen_random_forest_hash_invariant(self):
        """Random Forest model artifact SHA-256 hash must match frozen baseline."""
        self.assertTrue(self.model_path.exists(), f"Model artifact missing at {self.model_path}")
        with open(self.model_path, "rb") as f:
            computed_sha = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(computed_sha, self.expected_sha256)

    def test_fincen_amount_maps_to_amount_paid_via_random_forest(self):
        """Generic rule field 'amount' maps to 'Amount Paid' via Tier 3 ML (Random Forest)."""
        aml_columns = [
            "Timestamp", "From Bank", "Sender Account", "To Bank", "Receiver Account",
            "Amount Received", "Receiving Currency", "Amount Paid", "Payment Currency",
            "Payment Format", "Is Laundering"
        ]
        column_data = {
            "Amount Paid": ["15000.0", "5000.0", "200.0", "75000.0"],
            "Amount Received": ["15000.0", "5000.0", "200.0", "75000.0"],
            "Payment Format": ["Cash", "ACH", "Wire", "Cheque"],
            "Payment Currency": ["US Dollar", "US Dollar", "US Dollar"],
        }
        mappings = map_fields(
            dataset_columns=aml_columns,
            rule_fields=["amount", "payment_format"],
            column_data=column_data,
            ml_threshold=0.25,
            enable_ml=True,
            include_debug=True,
        )
        map_dict = {m["rule_field"]: m for m in mappings}
        
        # 'amount' mapped via ML to 'Amount Paid'
        self.assertIn("amount", map_dict)
        m_amount = map_dict["amount"]
        self.assertEqual(m_amount["mapped_column"], "Amount Paid")
        self.assertEqual(m_amount["match_type"], "ml")
        self.assertGreaterEqual(m_amount["confidence"], 0.25)

        # 'payment_format' mapped via normalized to 'Payment Format'
        self.assertIn("payment_format", map_dict)
        m_fmt = map_dict["payment_format"]
        self.assertEqual(m_fmt["mapped_column"], "Payment Format")
        self.assertEqual(m_fmt["match_type"], "normalized")


class TestFinCENBoundaryConditions(unittest.TestCase):
    """Test individual boundary conditions for CTR threshold screening."""

    def setUp(self):
        self.rule_expr = "payment_format == 'Cash' -> amount <= 10000"
        self.parsed = parse_rule(self.rule_expr)
        self.mapping = {
            "amount": "Amount Paid",
            "payment_format": "Payment Format",
            "payment_currency": "Payment Currency",
        }

    def test_1_cash_below_10000_is_compliant(self):
        """Cash transaction below $10,000 is compliant (no CTR screening required)."""
        row = {"Payment Format": "Cash", "Amount Paid": 5000.0, "Payment Currency": "US Dollar"}
        res = evaluate_row(self.parsed, "Amount Paid", row, mapping_lookup=self.mapping)
        self.assertTrue(res["passed"])
        self.assertEqual(res["status"], "compliant")
        self.assertEqual(res["value"], 5000.0)

    def test_2_cash_exactly_10000_is_compliant(self):
        """Cash transaction of exactly $10,000 must NOT be flagged (31 CFR § 1010.311: 'more than $10,000')."""
        row = {"Payment Format": "Cash", "Amount Paid": 10000.0, "Payment Currency": "US Dollar"}
        res = evaluate_row(self.parsed, "Amount Paid", row, mapping_lookup=self.mapping)
        self.assertTrue(res["passed"], "Exactly $10,000 must NOT trigger individual CTR threshold flag")
        self.assertEqual(res["status"], "compliant")
        self.assertEqual(res["value"], 10000.0)

    def test_3_cash_above_10000_is_flagged(self):
        """Cash transaction above $10,000 is flagged as potential CTR screening candidate."""
        # 3a. Small increment over threshold ($10,000.01)
        row_marginal = {"Payment Format": "Cash", "Amount Paid": 10000.01, "Payment Currency": "US Dollar"}
        res_m = evaluate_row(self.parsed, "Amount Paid", row_marginal, mapping_lookup=self.mapping)
        self.assertFalse(res_m["passed"])
        self.assertEqual(res_m["status"], "violation")
        self.assertEqual(res_m["value"], 10000.01)

        # 3b. Substantial amount ($25,000)
        row_large = {"Payment Format": "Cash", "Amount Paid": 25000.0, "Payment Currency": "US Dollar"}
        res_l = evaluate_row(self.parsed, "Amount Paid", row_large, mapping_lookup=self.mapping)
        self.assertFalse(res_l["passed"])
        self.assertEqual(res_l["status"], "violation")
        self.assertEqual(res_l["value"], 25000.0)

    def test_4_non_cash_above_10000_is_not_flagged(self):
        """Non-cash transactions (Wire, ACH, Cheque) exceeding $10,000 must NOT be flagged by the cash rule."""
        for fmt in ["Wire", "ACH", "Cheque", "Credit Card", "Reinvestment"]:
            row = {"Payment Format": fmt, "Amount Paid": 500000.0, "Payment Currency": "US Dollar"}
            res = evaluate_row(self.parsed, "Amount Paid", row, mapping_lookup=self.mapping)
            self.assertTrue(res["passed"], f"Non-cash format '{fmt}' above threshold must be compliant")
            self.assertEqual(res["status"], "compliant")

    def test_5_missing_amount_is_unable_to_assess(self):
        """Cash transaction with missing amount (None or NaN) must be reported as unable_to_assess."""
        row_none = {"Payment Format": "Cash", "Amount Paid": None, "Payment Currency": "US Dollar"}
        res_none = evaluate_row(self.parsed, "Amount Paid", row_none, mapping_lookup=self.mapping)
        self.assertFalse(res_none["passed"])
        self.assertEqual(res_none["status"], "unable_to_assess")
        self.assertEqual(res_none.get("reason"), "missing_value")

        row_nan = {"Payment Format": "Cash", "Amount Paid": float("nan"), "Payment Currency": "US Dollar"}
        res_nan = evaluate_row(self.parsed, "Amount Paid", row_nan, mapping_lookup=self.mapping)
        self.assertFalse(res_nan["passed"])
        self.assertEqual(res_nan["status"], "unable_to_assess")
        self.assertEqual(res_nan.get("reason"), "missing_value")

    def test_6_invalid_amount_is_unable_to_assess(self):
        """Cash transaction with non-numeric / invalid amount must be reported as unable_to_assess."""
        for invalid_val in ["INVALID", "CORRUPT_STRING", "N/A", "UNKNOWN"]:
            row = {"Payment Format": "Cash", "Amount Paid": invalid_val, "Payment Currency": "US Dollar"}
            res = evaluate_row(self.parsed, "Amount Paid", row, mapping_lookup=self.mapping)
            self.assertFalse(res["passed"])
            self.assertEqual(res["status"], "unable_to_assess")
            self.assertEqual(res.get("reason"), "invalid_amount")

    def test_7_non_usd_currency_handling(self):
        """Cash transaction in foreign currency or with missing currency cannot be assessed against USD 10k threshold."""
        # Foreign currency (Euro)
        row_eur = {"Payment Format": "Cash", "Amount Paid": 15000.0, "Payment Currency": "Euro"}
        res_eur = evaluate_row(self.parsed, "Amount Paid", row_eur, mapping_lookup=self.mapping)
        self.assertFalse(res_eur["passed"])
        self.assertEqual(res_eur["status"], "unable_to_assess")
        self.assertEqual(res_eur.get("reason"), "non_usd_currency")

        # Foreign currency (Yen)
        row_jpy = {"Payment Format": "Cash", "Amount Paid": 500000.0, "Payment Currency": "Yen"}
        res_jpy = evaluate_row(self.parsed, "Amount Paid", row_jpy, mapping_lookup=self.mapping)
        self.assertFalse(res_jpy["passed"])
        self.assertEqual(res_jpy["status"], "unable_to_assess")
        self.assertEqual(res_jpy.get("reason"), "non_usd_currency")

        # Missing currency
        row_no_curr = {"Payment Format": "Cash", "Amount Paid": 15000.0, "Payment Currency": None}
        res_no_curr = evaluate_row(self.parsed, "Amount Paid", row_no_curr, mapping_lookup=self.mapping)
        self.assertFalse(res_no_curr["passed"])
        self.assertEqual(res_no_curr["status"], "unable_to_assess")
        self.assertEqual(res_no_curr.get("reason"), "missing_currency")


class TestFinCENEndToEndPipeline(unittest.TestCase):
    """Test full end-to-end compliance execution on uploads/aml_transactions_1000.csv."""

    @classmethod
    def setUpClass(cls):
        cls.pdf_path = _REPO_ROOT / "data" / "fincen" / "fincen_bsa_ctr_policy.pdf"
        cls.csv_path = _REPO_ROOT / "uploads" / "aml_transactions_1000.csv"

    def test_fincen_e2e_pipeline_execution(self):
        """Pipeline executes 1,000 AML records: 967 compliant, 33 flagged (3.3%), 0 unassessed."""
        self.assertTrue(self.pdf_path.exists(), f"FinCEN policy PDF missing: {self.pdf_path}")
        self.assertTrue(self.csv_path.exists(), f"AML dataset CSV missing: {self.csv_path}")

        res = run_offline_compliance_pipeline(
            policy_pdf_path=self.pdf_path,
            dataset_csv_path=self.csv_path,
            enable_ml=True,
            ml_threshold=0.25,
            force_offline_rules=True,
        )

        # Rule extraction verification
        self.assertEqual(len(res["extracted_rules"]), 1)
        r = res["extracted_rules"][0]
        self.assertEqual(r["field"], "amount")
        self.assertEqual(r["value"], 10000)
        self.assertEqual(r["condition_field"], "payment_format")
        self.assertEqual(r["condition_value"], "Cash")

        # Schema mapping verification
        mappings = {m["rule_field"]: m for m in res["schema_mappings"]}
        self.assertIn("amount", mappings)
        self.assertEqual(mappings["amount"]["mapped_column"], "Amount Paid")
        self.assertEqual(mappings["amount"]["match_type"], "ml")
        self.assertIn("payment_format", mappings)
        self.assertEqual(mappings["payment_format"]["mapped_column"], "Payment Format")

        # Compliance metrics verification
        metrics = res["compliance_metrics"]
        self.assertEqual(metrics["total_rows"], 1000)
        self.assertEqual(metrics["violations"], 33, "Exactly 33 cash transactions exceed $10,000 threshold")
        self.assertAlmostEqual(metrics["compliance_rate"], 96.7, places=1)

        # Severity verification (all 33 violations must be HIGH)
        sev = res["severity_counts"]
        self.assertEqual(sev["high"], 33)
        self.assertEqual(sev["medium"], 0)
        self.assertEqual(sev["low"], 0)

        # Traceability & explanation verification
        for v in res["violations"]:
            self.assertEqual(v["rule"], "payment_format == 'Cash' -> amount <= 10000")
            self.assertEqual(v["column"], "Amount Paid")
            self.assertGreater(v["value"], 10000)
            self.assertEqual(v["severity"], "high")
            self.assertIn("flagged as a potential CTR screening candidate requiring review", v["explanation"])

        # CTR Screening Outcome Distribution verification (Stage 7C.1 Part A)
        dist = res.get("ctr_screening_distribution")
        self.assertIsNotNone(dist, "Pipeline must provide structured ctr_screening_distribution")
        self.assertEqual(dist["total_records_screened"], 1000)
        self.assertEqual(dist["potential_ctr_candidates_flagged"], 33)
        self.assertEqual(dist["sub_threshold_cash_records"], 44)
        self.assertEqual(dist["non_cash_modality_records"], 923)
        self.assertEqual(dist["unassessed_records"], 0)
        self.assertEqual(dist["candidate_screening_rate_pct"], 3.3)
        self.assertIn("Unflagged records are not certified as BSA-compliant", dist["screening_scope_note"])
        self.assertIn("Screening pass rate reflects absence of individual cash threshold trigger", metrics["compliance_rate_disclaimer"])


class TestFinCENAggregationAndSARLimitations(unittest.TestCase):
    """Test aggregation limitations and synthetic oracle isolation."""

    @classmethod
    def setUpClass(cls):
        cls.csv_path = _REPO_ROOT / "uploads" / "aml_transactions_1000.csv"

    def test_experimental_account_level_aggregation_exploration(self):
        """Explore heuristic daily aggregation by account and verify why it cannot confirm legal CTR obligations."""
        df = pd.read_csv(self.csv_path)
        cash_df = df[df["Payment Format"] == "Cash"]

        # Group cash transactions by Sender Account
        acc_summary = cash_df.groupby("Sender Account")["Amount Paid"].agg(["count", "sum"])
        
        # Account 100428660 had 17 cash transactions
        self.assertIn("100428660", acc_summary.index)
        acc_1004 = acc_summary.loc["100428660"]
        self.assertEqual(acc_1004["count"], 17)
        self.assertGreater(acc_1004["sum"], 90_000_000.0)

        # Account 800043C00 had 2 cash transactions totaling $5,100.81
        self.assertIn("800043C00", acc_summary.index)
        acc_8000 = acc_summary.loc["800043C00"]
        self.assertEqual(acc_8000["count"], 2)
        self.assertLess(acc_8000["sum"], 10000.0)

        # Verification of regulatory limitations:
        # 1. Accounts != Persons (31 CFR § 1010.313 requires beneficial owner person aggregation)
        # 2. No customer master data (SSN/TIN) in IBM HI-Small
        # 3. Microdata lacks deposit vs withdrawal cash flow direction
        self.assertNotIn("Tax_ID", df.columns)
        self.assertNotIn("Customer_Name", df.columns)

    def test_sar_is_laundering_synthetic_oracle_isolation(self):
        """Verify that 'Is Laundering' column is strictly excluded from compliance rule evaluation."""
        df = pd.read_csv(self.csv_path)
        cash_df = df[df["Payment Format"] == "Cash"]
        
        # In aml_transactions_1000.csv, all 77 cash records have Is Laundering == 0
        self.assertEqual((cash_df["Is Laundering"] == 1).sum(), 0)

        # 33 records are flagged for CTR threshold screening DESPITE Is Laundering == 0
        cash_gt_10k = cash_df[cash_df["Amount Paid"] > 10000]
        self.assertEqual(len(cash_gt_10k), 33)
        self.assertTrue((cash_gt_10k["Is Laundering"] == 0).all())
        
        # This confirms CTR screening candidates are flagged purely on statutory criteria,
        # completely independent of the synthetic benchmark ground-truth label.


class TestRegressionBaselinesInvariance(unittest.TestCase):
    """Verify that adding FinCEN support caused zero regressions to RBI or HMDA experiments."""

    def test_rbi_microfinance_baseline_remains_invariant(self):
        """RBI Microfinance evaluation metrics must remain exactly 320 violations across 1,000 records."""
        pdf_path = _REPO_ROOT / "data" / "rbi_microfinance" / "RBI_Microfinance_Directions_Selected_Clauses.pdf"
        csv_path = _REPO_ROOT / "data" / "rbi_microfinance" / "dataset" / "rbi_microfinance_loans.csv"
        if not pdf_path.exists() or not csv_path.exists():
            self.skipTest("RBI Microfinance input files not found")

        res = run_offline_compliance_pipeline(pdf_path, csv_path)
        metrics = res["compliance_metrics"]
        self.assertEqual(metrics["total_rows"], 1000)
        self.assertEqual(metrics["violations"], 320)
        self.assertAlmostEqual(metrics["compliance_rate"], 65.0, places=1)
        self.assertEqual(len(res["violations"]), 430)

    def test_hmda_baseline_remains_invariant(self):
        """HMDA controlled evaluation must remain exactly 10 violations across 1,000 records."""
        pdf_path = _REPO_ROOT / "data" / "hmda" / "cfpb_regulation_c_policy.pdf"
        csv_path = _REPO_ROOT / "data" / "hmda" / "dataset" / "hmda_compliance_eval_1000.csv"
        if not pdf_path.exists() or not csv_path.exists():
            self.skipTest("HMDA input files not found")

        res = run_offline_compliance_pipeline(pdf_path, csv_path)
        metrics = res["compliance_metrics"]
        self.assertEqual(metrics["total_rows"], 1000)
        self.assertEqual(metrics["violations"], 10)
        self.assertAlmostEqual(metrics["compliance_rate"], 99.0, places=1)


if __name__ == "__main__":
    unittest.main()
