"""
test_rbi_ground_truth_alignment.py
-----------------------------------
Automated integration test for Stage 6.2: Align DPC Runtime with RBI Ground Truth.

Verifies:
  1. Full offline pipeline execution on RBI Microfinance policy PDF and synthetic dataset.
  2. 100% concordance with independent ground-truth counts (320 violations, 30 unassessed, 650 compliant).
  3. Exact violation instance counts per rule (Para 3.3: 150, Para 6.6 Prepay: 135, Para 6.6 Delayed: 145 -> Total: 430).
  4. Exact unassessed instance counts per rule (10 each -> Total: 30).
  5. Three-valued row evaluation semantics (compliant, violation, unable_to_assess).
  6. Zero regression against existing AML benchmark (708 flagged, 2,221 violations, 29.2% compliance).
"""

import os
from pathlib import Path
import unittest

from app.services.compliance_pipeline_runner import run_offline_compliance_pipeline
from app.rule_engine.row_evaluator import evaluate_row
from app.rule_engine.rule_parser import parse_rule


class TestRBIGroundTruthAlignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_root = Path(__file__).resolve().parent.parent.parent
        cls.rbi_pdf_path = cls.repo_root / "data" / "rbi_microfinance" / "RBI_Microfinance_Directions_Selected_Clauses.pdf"
        cls.rbi_csv_path = cls.repo_root / "data" / "rbi_microfinance" / "dataset" / "rbi_microfinance_loans.csv"
        aml_direct = cls.repo_root / "uploads" / "AML_Transaction_Compliance_Policy_2025.pdf"
        aml_subdir = cls.repo_root / "uploads" / "AML" / "AML_Transaction_Compliance_Policy_2025.pdf"
        cls.aml_pdf_path = aml_direct if aml_direct.exists() else aml_subdir
        cls.aml_csv_path = cls.repo_root / "uploads" / "aml_transactions_1000.csv"

    def test_rbi_pipeline_ground_truth_alignment(self):
        """Verifies full RBI compliance pipeline against 1,000 synthetic records and independent ground truth."""
        self.assertTrue(self.rbi_pdf_path.exists(), f"RBI PDF missing: {self.rbi_pdf_path}")
        self.assertTrue(self.rbi_csv_path.exists(), f"RBI CSV missing: {self.rbi_csv_path}")

        res = run_offline_compliance_pipeline(
            policy_pdf_path=self.rbi_pdf_path,
            dataset_csv_path=self.rbi_csv_path,
            enable_ml=True,
            force_offline_rules=True,
        )

        # 1. Rules extraction and adaptation
        self.assertEqual(len(res["extracted_rules"]), 3)
        self.assertEqual(len(res["executable_rules"]), 3)
        expected_rules = [
            "deposit_lien == False",
            "prepayment_penalty == 0",
            "delayed_penalty_charged == True -> delayed_penalty_basis == 'overdue_amount'",
        ]
        self.assertEqual(res["executable_rules"], expected_rules)

        # 2. Summary metrics
        summary = res["final_report"]["summary"]
        self.assertEqual(summary["total_rows"], 1000)
        self.assertEqual(summary["violations"], 320)
        self.assertEqual(summary["flagged_records"], 320)
        self.assertEqual(summary["compliance_rate"], 65.0)
        self.assertEqual(summary["unable_to_assess"], 30)
        self.assertEqual(summary["unable_to_assess_records"], 30)
        self.assertEqual(summary["compliant_rows"], 650)
        self.assertEqual(summary["compliant_records"], 650)
        self.assertEqual(summary["total_violation_instances"], 430)

        # 3. Rule results breakdown
        rule_results = res.get("rule_results", [])
        self.assertEqual(len(rule_results), 3)

        p33_res = next(r for r in rule_results if "deposit_lien" in r["rule"])
        prepay_res = next(r for r in rule_results if "prepayment_penalty" in r["rule"])
        delayed_res = next(r for r in rule_results if "delayed_penalty_basis" in r["rule"])

        self.assertEqual(len(p33_res["violations"]), 150)
        self.assertEqual(len(p33_res["unassessed"]), 10)

        self.assertEqual(len(prepay_res["violations"]), 135)
        self.assertEqual(len(prepay_res["unassessed"]), 10)

        self.assertEqual(len(delayed_res["violations"]), 145)
        self.assertEqual(len(delayed_res["unassessed"]), 10)

    def test_three_valued_row_evaluator_semantics(self):
        """Unit test confirming compliant, violation, and unable_to_assess distinctions."""
        # 1. Single rule with missing value
        rule_single = parse_rule("deposit_lien == False")
        res_missing = evaluate_row(rule_single, "deposit_lien", {"deposit_lien": None})
        self.assertFalse(res_missing["passed"])
        self.assertEqual(res_missing["status"], "unable_to_assess")

        res_pass = evaluate_row(rule_single, "deposit_lien", {"deposit_lien": False})
        self.assertTrue(res_pass["passed"])
        self.assertEqual(res_pass["status"], "compliant")

        res_fail = evaluate_row(rule_single, "deposit_lien", {"deposit_lien": True})
        self.assertFalse(res_fail["passed"])
        self.assertEqual(res_fail["status"], "violation")

        # 2. Compound rule with false condition -> compliant
        rule_compound = parse_rule("delayed_penalty_charged == True -> delayed_penalty_basis == 'overdue_amount'")
        res_uncharged = evaluate_row(rule_compound, "delayed_penalty_basis", {
            "delayed_penalty_charged": False,
            "delayed_penalty_basis": None
        })
        self.assertTrue(res_uncharged["passed"])
        self.assertEqual(res_uncharged["status"], "compliant")

        # 3. Compound rule with true condition and missing consequent -> unable_to_assess
        res_unassessed = evaluate_row(rule_compound, "delayed_penalty_basis", {
            "delayed_penalty_charged": True,
            "delayed_penalty_basis": None
        })
        self.assertFalse(res_unassessed["passed"])
        self.assertEqual(res_unassessed["status"], "unable_to_assess")

        # 4. Compound rule with true condition and invalid consequent -> violation
        res_violation = evaluate_row(rule_compound, "delayed_penalty_basis", {
            "delayed_penalty_charged": True,
            "delayed_penalty_basis": "entire_loan_amount"
        })
        self.assertFalse(res_violation["passed"])
        self.assertEqual(res_violation["status"], "violation")

    def test_aml_benchmark_invariance(self):
        """Verifies that the AML baseline figures are strictly preserved."""
        res_aml = run_offline_compliance_pipeline(
            policy_pdf_path=self.aml_pdf_path,
            dataset_csv_path=self.aml_csv_path,
            enable_ml=True,
            force_offline_rules=True,
        )
        summary = res_aml["final_report"]["summary"]
        metrics = res_aml["final_report"]["metrics"]

        self.assertEqual(summary["total_rows"], 1000)
        self.assertEqual(summary["flagged_records"], 708)
        self.assertEqual(summary["total_violation_instances"], 2221)
        self.assertEqual(summary["compliance_rate"], 29.2)

        self.assertEqual(metrics["high"], 235)
        self.assertEqual(metrics["medium"], 1398)
        self.assertEqual(metrics["low"], 588)


if __name__ == "__main__":
    unittest.main()
