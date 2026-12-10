"""
test_aml_rule_extraction.py
----------------------------
Comprehensive test suite verifying AML policy rule extraction, adaptation, parsing,
cross-column evaluation, compound rule handling, and ground-truth classification.
"""

from pathlib import Path
import sys
import unittest

# Ensure backend directory and repository root are on sys.path
_CURRENT_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _CURRENT_DIR.parent
_REPO_ROOT = _BACKEND_DIR.parent
for p in [str(_BACKEND_DIR), str(_REPO_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.services.llm_extractor import extract_rule_deterministic_fallback, extract_rules_from_clauses
from app.services.rule_adapter import rule_dict_to_string, rule_dicts_to_strings
from app.rule_engine.rule_parser import parse_rule
from app.rule_engine.row_evaluator import evaluate_row
from app.rule_engine.orchestrator import run_compliance_check
from app.explainability_engine.explainer import generate_explanation
from app.violation_engine.severity import calculate_severity, calculate_aml_severity, get_highest_severity
from app.reporting_engine.report_builder import calculate_record_severities, build_report
from app.violation_engine.models import EnrichedViolation
from app.services.compliance_pipeline_runner import run_offline_compliance_pipeline


class TestAMLRuleExtractionAndSemantics(unittest.TestCase):
    """Tests verify extraction, compliance-direction boundaries, and stopword prevention."""

    def test_upper_threshold_compliance_direction(self):
        """Rule 2.2: Clause stating Amount > 50000 must adapt to compliance boundary amount <= 50000."""
        clause = "Transactions with an Amount greater than 50000 require immediate escalation."
        rule = extract_rule_deterministic_fallback(clause)
        self.assertEqual(rule["field"], "amount")
        self.assertEqual(rule["operator"], "<=")
        self.assertEqual(rule["value"], 50000)
        self.assertEqual(rule["trigger_operator"], ">")
        self.assertEqual(rule["trigger_value"], 50000)
        self.assertEqual(rule_dict_to_string(rule), "amount <= 50000")

    def test_lower_threshold_compliance_direction(self):
        """Rule 2.4: Clause stating Amount < 100 must adapt to compliance boundary amount >= 100."""
        clause = "Transactions where the Amount is less than 100 shall be treated as micro-transactions."
        rule = extract_rule_deterministic_fallback(clause)
        self.assertEqual(rule["field"], "amount")
        self.assertEqual(rule["operator"], ">=")
        self.assertEqual(rule["value"], 100)
        self.assertEqual(rule["trigger_operator"], "<")
        self.assertEqual(rule["trigger_value"], 100)
        self.assertEqual(rule_dict_to_string(rule), "amount >= 100")

    def test_no_stopword_field_artifacts(self):
        """Ensure auxiliary words like 'is', 'cannot', 'shall' are never extracted as fields."""
        clauses = [
            "This transaction is not allowed under any circumstances.",
            "Users cannot perform unverified actions.",
            "All transfers shall be reviewed by the compliance department."
        ]
        for c in clauses:
            rule = extract_rule_deterministic_fallback(c)
            self.assertNotIn(rule["field"], {"is", "cannot", "shall", "will", "to", "the", "a", "an"})

    def test_no_preposition_value_artifacts(self):
        """Phrases like 'equal to' must not extract 'to' as a field value."""
        clause = "Transactions with status equal to Inactive must be flagged."
        rule = extract_rule_deterministic_fallback(clause)
        if rule.get("value") is not None:
            self.assertNotEqual(rule["value"], "to")

    def test_cash_compound_threshold(self):
        """Rule 4.2: Cash Deposit > 7500 -> payment_format == 'Cash' -> amount <= 7500."""
        clause = "Cash Deposit and Cash Withdrawal transactions with an Amount greater than 7500 must be escalated."
        rule = extract_rule_deterministic_fallback(clause)
        self.assertEqual(rule["rule_id"], "4.2")
        self.assertEqual(rule["field"], "amount")
        self.assertEqual(rule["operator"], "<=")
        self.assertEqual(rule["value"], 7500)
        self.assertEqual(rule["condition_field"], "payment_format")
        self.assertEqual(rule["condition_value"], "Cash")
        
        expr = rule_dict_to_string(rule)
        self.assertEqual(expr, "payment_format == 'Cash' -> amount <= 7500")
        
        parsed = parse_rule(expr)
        self.assertEqual(parsed["rule_type"], "compound")
        self.assertEqual(parsed["field"], "amount")
        self.assertEqual(parsed["operator"], "<=")
        self.assertEqual(parsed["value"], 7500)
        self.assertEqual(parsed["condition_field"], "payment_format")
        self.assertEqual(parsed["condition_value"], "Cash")

    def test_cheque_compound_threshold(self):
        """Rule 4.3: Cheque > 25000 -> payment_format == 'Cheque' -> amount <= 25000."""
        clause = "Cheque transactions with an Amount greater than 25000 must be verified."
        rule = extract_rule_deterministic_fallback(clause)
        self.assertEqual(rule["rule_id"], "4.3")
        self.assertEqual(rule["field"], "amount")
        self.assertEqual(rule["value"], 25000)
        expr = rule_dict_to_string(rule)
        self.assertEqual(expr, "payment_format == 'Cheque' -> amount <= 25000")

    def test_ach_compound_threshold(self):
        """Rule 4.4: ACH > 15000 -> payment_format == 'ACH' -> amount <= 15000."""
        clause = "ACH transactions with an Amount greater than 15000 must include verified originator."
        rule = extract_rule_deterministic_fallback(clause)
        self.assertEqual(rule["rule_id"], "4.4")
        self.assertEqual(rule["field"], "amount")
        self.assertEqual(rule["value"], 15000)
        expr = rule_dict_to_string(rule)
        self.assertEqual(expr, "payment_format == 'ACH' -> amount <= 15000")

    def test_self_transaction_cross_column(self):
        """Rule 3.3: Self transactions prohibited -> sender_account != receiver_account."""
        clause = "Sender_account and Receiver_account must not be identical within the same transaction."
        rule = extract_rule_deterministic_fallback(clause)
        self.assertEqual(rule["rule_id"], "3.3")
        self.assertEqual(rule["field"], "sender_account")
        self.assertEqual(rule["operator"], "!=")
        self.assertEqual(rule["target_field"], "receiver_account")
        
        expr = rule_dict_to_string(rule)
        self.assertEqual(expr, "sender_account != receiver_account")
        
        parsed = parse_rule(expr)
        self.assertEqual(parsed["rule_type"], "cross_column")
        self.assertEqual(parsed["field"], "sender_account")
        self.assertEqual(parsed["operator"], "!=")
        self.assertEqual(parsed["target_field"], "receiver_account")

    def test_currency_conversion_cross_column(self):
        """Rule 5.1 & 5.2: Currency comparison rules."""
        # Rule 5.1
        clause_51 = "Any transaction where the Payment_currency is not equal to the Received_currency constitutes FX review."
        rule_51 = extract_rule_deterministic_fallback(clause_51)
        self.assertEqual(rule_51["rule_id"], "5.1")
        self.assertEqual(rule_dict_to_string(rule_51), "payment_currency == received_currency")
        
        # Rule 5.2
        clause_52 = "Currency conversion transactions with an Amount greater than 5000 require justification."
        rule_52 = extract_rule_deterministic_fallback(clause_52)
        self.assertEqual(rule_52["rule_id"], "5.2")
        self.assertEqual(rule_dict_to_string(rule_52), "payment_currency != received_currency -> amount <= 5000")

    def test_off_hours_temporal_compound(self):
        """Rule 8.3: Off-hours + amount > 20000 -> time outside '06:00'..'22:00' -> amount <= 20000."""
        clause = "Transactions processed outside standard business hours (before 06:00 or after 22:00) with an Amount greater than 20000 must be flagged."
        rule = extract_rule_deterministic_fallback(clause)
        self.assertEqual(rule["rule_id"], "8.3")
        self.assertEqual(rule["rule_type"], "temporal_compound")
        expr = rule_dict_to_string(rule)
        self.assertIn("time outside '06:00'..'22:00'", expr)
        self.assertIn("amount <= 20000", expr)

    def test_ground_truth_classification(self):
        """Rule 7.1: is_laundering == 1 trigger classified as ground-truth oracle with boundary == 0."""
        clause = "Any transaction where Is_laundering is equal to 1 must be immediately blocked."
        rule = extract_rule_deterministic_fallback(clause)
        self.assertEqual(rule["rule_id"], "7.1")
        self.assertEqual(rule["field"], "is_laundering")
        self.assertEqual(rule["operator"], "==")
        self.assertEqual(rule["value"], 0)
        self.assertTrue(rule.get("is_ground_truth"))
        self.assertEqual(rule.get("category"), "evaluation_only")
        self.assertEqual(rule_dict_to_string(rule), "is_laundering == 0")


class TestAMLEvaluationEngine(unittest.TestCase):
    """Tests verify exact evaluation behavior of new rule constructs."""

    def test_compound_rule_evaluation(self):
        """Row evaluator correctly enforces implication A => B."""
        parsed = parse_rule("payment_format == 'Cash' -> amount <= 7500")
        mapping = {"amount": "Amount Paid", "payment_format": "Payment Format"}
        
        # Format is ACH (Condition False) -> Compliant regardless of amount
        row_ach_high = {"Amount Paid": 50000, "Payment Format": "ACH"}
        res = evaluate_row(parsed, "Amount Paid", row_ach_high, mapping_lookup=mapping)
        self.assertTrue(res["passed"])

        # Format is Cash, Amount <= 7500 -> Compliant
        row_cash_ok = {"Amount Paid": 5000, "Payment Format": "Cash"}
        res = evaluate_row(parsed, "Amount Paid", row_cash_ok, mapping_lookup=mapping)
        self.assertTrue(res["passed"])

        # Format is Cash, Amount > 7500 -> Violation
        row_cash_violation = {"Amount Paid": 8000, "Payment Format": "Cash"}
        res = evaluate_row(parsed, "Amount Paid", row_cash_violation, mapping_lookup=mapping)
        self.assertFalse(res["passed"])
        self.assertEqual(res["value"], 8000)

    def test_cross_column_evaluation(self):
        """Row evaluator correctly evaluates column vs column comparison."""
        parsed = parse_rule("sender_account != receiver_account")
        mapping = {"sender_account": "Sender Account", "receiver_account": "Receiver Account"}
        
        # Different accounts -> Compliant
        row_diff = {"Sender Account": "ACC123", "Receiver Account": "ACC456"}
        res = evaluate_row(parsed, "Sender Account", row_diff, mapping_lookup=mapping)
        self.assertTrue(res["passed"])

        # Identical accounts -> Violation
        row_same = {"Sender Account": "ACC123", "Receiver Account": "ACC123"}
        res = evaluate_row(parsed, "Sender Account", row_same, mapping_lookup=mapping)
        self.assertFalse(res["passed"])

    def test_temporal_off_hours_evaluation(self):
        """Row evaluator correctly flags off-hours transactions exceeding threshold."""
        parsed = parse_rule("time outside '06:00'..'22:00' -> amount <= 20000")
        mapping = {"amount": "Amount Paid", "time": "Timestamp"}
        
        # Business hours (14:30) with high amount -> Compliant
        row_day = {"Timestamp": "2024/01/01 14:30", "Amount Paid": 50000}
        res = evaluate_row(parsed, "Amount Paid", row_day, mapping_lookup=mapping)
        self.assertTrue(res["passed"])

        # Off hours (02:15) with low amount -> Compliant
        row_night_low = {"Timestamp": "2024/01/01 02:15", "Amount Paid": 5000}
        res = evaluate_row(parsed, "Amount Paid", row_night_low, mapping_lookup=mapping)
        self.assertTrue(res["passed"])

        # Off hours (23:45) with high amount -> Violation
        row_night_high = {"Timestamp": "2024/01/01 23:45", "Amount Paid": 25000}
        res = evaluate_row(parsed, "Amount Paid", row_night_high, mapping_lookup=mapping)
        self.assertFalse(res["passed"])


class TestAMLExplainability(unittest.TestCase):
    """Tests verify human-readable explanations for compound and cross-column rules."""

    def test_compound_explanation(self):
        exp = generate_explanation(
            rule="payment_format == 'Cash' -> amount <= 7500",
            column="Amount Paid",
            value=12000,
            expected="<= 7500",
        )
        self.assertIn("Amount Paid", exp)
        self.assertIn("12000", exp)
        self.assertIn("payment_format == 'Cash'", exp)

    def test_self_transaction_explanation(self):
        exp = generate_explanation(
            rule="sender_account != receiver_account",
            column="Sender Account",
            value="ACC999",
            expected="!= receiver_account",
        )
        self.assertIn("Self-transaction detected", exp)
        self.assertIn("ACC999", exp)



class TestAMLComplianceSemanticsAndSeverity(unittest.TestCase):
    """
    Tests covering STEP 4 objectives:
    1. Rule 7.1 does not reduce operational compliance percentage.
    2. 29.20% operational compliance is returned on aml_transactions_1000.csv.
    3. 150 laundering ground-truth records are reported.
    4. Rule 2.3 (amount <= 100000) is HIGH under AML policy.
    5. Rule 4.2 (Cash > 7500) is HIGH under AML policy.
    6. Rule 2.1 (amount <= 10000) is MEDIUM under AML policy.
    7. Rule 3.3 (sender_account != receiver_account) is MEDIUM under AML policy.
    8. Rule 2.4 (amount >= 100) is LOW under AML policy.
    9. Rule 8.3 (time outside '06:00'..'22:00' -> amount <= 20000) is LOW under AML policy.
    10. Multi-rule record receives highest applicable operational severity (HIGH > MEDIUM > LOW).
    11. Existing generic/demo severity behavior remains unchanged outside AML-specific policy handling.
    """

    def test_rule_7_1_oracle_does_not_reduce_operational_compliance(self):
        """Rule 7.1 (is_laundering == 0) must not inflate operational violations or reduce operational compliance rate."""
        dataset = {
            "dataset_id": "test_ds",
            "columns": ["amount", "is_laundering"],
            "rows": [
                {"amount": 5000, "is_laundering": 0},   # compliant on amount, clean
                {"amount": 5000, "is_laundering": 1},   # compliant on amount, laundering oracle
                {"amount": 15000, "is_laundering": 0},  # operational violation (amount > 10000), clean
                {"amount": 20000, "is_laundering": 1},  # operational violation and laundering oracle
            ]
        }
        rules = ["amount <= 10000", "is_laundering == 0"]
        mappings = [
            {"rule_field": "amount", "mapped_column": "amount"},
            {"rule_field": "is_laundering", "mapped_column": "is_laundering"}
        ]
        res = run_compliance_check(dataset, rules, mappings)
        summary = res["summary"]

        # Total rows = 4. Operational violations = 2 (rows 2 and 3).
        # Row 1 is a laundering record (is_laundering=1), but NOT an operational policy violation!
        self.assertEqual(summary["total_rows"], 4)
        self.assertEqual(summary["violations"], 2)
        self.assertEqual(summary["compliance_rate"], 50.0)

        # Ground truth oracle captures 2 laundering records (rows 1 and 3)
        gt = summary.get("ground_truth", {})
        self.assertEqual(gt.get("total_laundering_records"), 2)
        self.assertEqual(gt.get("laundering_caught_by_policy"), 1)
        self.assertEqual(gt.get("laundering_evaded_policy"), 1)

    def test_aml_1000_operational_compliance_and_ground_truth(self):
        """Full end-to-end evaluation on aml_transactions_1000.csv verifies exact 29.20% compliance and 150 laundering records."""
        pdf_path = _REPO_ROOT / "uploads" / "AML_Transaction_Compliance_Policy_2025.pdf"
        csv_path = _REPO_ROOT / "uploads" / "aml_transactions_1000.csv"
        if not pdf_path.exists() or not csv_path.exists():
            self.skipTest("AML input files not found in uploads directory")

        res = run_offline_compliance_pipeline(pdf_path, csv_path)
        metrics = res["compliance_metrics"]

        # Operational compliance: 708 flagged, 292 compliant, 29.20% compliance
        self.assertEqual(metrics["total_rows"], 1000)
        self.assertEqual(metrics["violations"], 708)
        self.assertAlmostEqual(metrics["compliance_rate"], 29.2, places=1)

        # Ground truth oracle: 150 laundering records
        gt = metrics.get("ground_truth", {})
        self.assertEqual(gt.get("total_laundering_records"), 150)
        self.assertEqual(gt.get("laundering_caught_by_policy"), 67)
        self.assertEqual(gt.get("laundering_evaded_policy"), 83)
        self.assertEqual(gt.get("clean_records_flagged"), 641)
        self.assertEqual(gt.get("clean_records_compliant"), 209)

        # Severity instance counts: High: 235, Medium: 1398, Low: 588 (sum = 2221)
        sev = res["severity_counts"]
        self.assertEqual(sev["high"], 235)
        self.assertEqual(sev["medium"], 1398)
        self.assertEqual(sev["low"], 588)
        self.assertEqual(len(res["violations"]), 2221)

        # Record-level severity counts: High: 218, Medium: 446, Low: 44 (sum = 708)
        rec_sev = res["record_severity_counts"]
        self.assertEqual(rec_sev["high"], 218)
        self.assertEqual(rec_sev["medium"], 446)
        self.assertEqual(rec_sev["low"], 44)

    def test_rule_2_3_large_value_is_high_severity(self):
        """Rule 2.3: amount <= 100000 violation is classified as HIGH under AML policy Section 9.1."""
        sev = calculate_severity(105000, "<=", 100000, rule_str="amount <= 100000", policy_type="aml")
        self.assertEqual(sev, "high")

    def test_rule_4_2_cash_threshold_is_high_severity(self):
        """Rule 4.2: Cash Deposit/Withdrawal > 7500 is classified as HIGH under AML policy Section 9.1."""
        sev = calculate_severity(8000, "<=", 7500, rule_str="payment_format == 'Cash' -> amount <= 7500", policy_type="aml")
        self.assertEqual(sev, "high")

    def test_rule_2_1_mandatory_review_is_medium_severity(self):
        """Rule 2.1: amount <= 10000 violation is classified as MEDIUM under AML policy Section 9.2."""
        sev = calculate_severity(25000, "<=", 10000, rule_str="amount <= 10000", policy_type="aml")
        self.assertEqual(sev, "medium")

    def test_rule_3_3_self_transaction_is_medium_severity(self):
        """Rule 3.3: sender_account != receiver_account violation is classified as MEDIUM under Section 9.2."""
        sev = calculate_severity("ACC101", "!=", "ACC101", rule_str="sender_account != receiver_account", policy_type="aml")
        self.assertEqual(sev, "medium")

    def test_rule_2_4_micro_transaction_is_low_severity(self):
        """Rule 2.4: amount >= 100 violation is classified as LOW under AML policy Section 9.3."""
        sev = calculate_severity(12.50, ">=", 100, rule_str="amount >= 100", policy_type="aml")
        self.assertEqual(sev, "low")

    def test_rule_8_3_off_hours_is_low_severity(self):
        """Rule 8.3: Off-hours transaction > 20000 is classified as LOW under AML policy Section 9.3."""
        sev = calculate_severity(35000, "<=", 20000, rule_str="time outside '06:00'..'22:00' -> amount <= 20000", policy_type="aml")
        self.assertEqual(sev, "low")

    def test_multi_rule_record_receives_highest_severity(self):
        """Multi-rule record severity aggregation strictly follows HIGH > MEDIUM > LOW."""
        self.assertEqual(get_highest_severity(["low", "medium"]), "medium")
        self.assertEqual(get_highest_severity(["low", "high", "medium"]), "high")
        self.assertEqual(get_highest_severity(["low", "low"]), "low")
        self.assertEqual(get_highest_severity(["medium", "low"]), "medium")

        # Test record severity aggregation using EnrichedViolation list
        v_low = EnrichedViolation(
            violation_id="v1", row_index=1, column="Amount", value=50,
            rule="amount >= 100", expected=">= 100", message="low violation", severity="low"
        )
        v_med = EnrichedViolation(
            violation_id="v2", row_index=1, column="Amount", value=15000,
            rule="amount <= 10000", expected="<= 10000", message="med violation", severity="medium"
        )
        v_high = EnrichedViolation(
            violation_id="v3", row_index=2, column="Amount", value=150000,
            rule="amount <= 100000", expected="<= 100000", message="high violation", severity="high"
        )
        v_med2 = EnrichedViolation(
            violation_id="v4", row_index=2, column="Amount", value=150000,
            rule="amount <= 10000", expected="<= 10000", message="med violation", severity="medium"
        )

        rec_counts = calculate_record_severities([v_low, v_med, v_high, v_med2])
        # Row 1 has low + medium -> resolved to medium
        # Row 2 has high + medium -> resolved to high
        self.assertEqual(rec_counts["high"], 1)
        self.assertEqual(rec_counts["medium"], 1)
        self.assertEqual(rec_counts["low"], 0)

    def test_generic_demo_severity_remains_unchanged(self):
        """Outside AML policy handling, generic relative-deviation severity is preserved."""
        # Relative deviation > 20% -> high
        sev_high = calculate_severity(value=130, operator="<=", threshold=100, rule_str="amount <= 100")
        self.assertEqual(sev_high, "high")

        # Relative deviation between 5% and 20% -> medium
        sev_med = calculate_severity(value=110, operator="<=", threshold=100, rule_str="amount <= 100")
        self.assertEqual(sev_med, "medium")

        # Relative deviation <= 5% -> low
        sev_low = calculate_severity(value=102, operator="<=", threshold=100, rule_str="amount <= 100")
        self.assertEqual(sev_low, "low")

        # Non-numeric binary violation in generic mode -> high
        sev_str = calculate_severity(value="FAILED", operator="==", threshold="SUCCESS", rule_str="status == 'SUCCESS'")
        self.assertEqual(sev_str, "high")

    def test_laundering_oracle_explicit_isolation(self):
        """Rule 7.1 is flagged with is_ground_truth=True and separated in report building."""
        v_op = EnrichedViolation(
            violation_id="v_op", row_index=0, column="Amount Paid", value=60000,
            rule="amount <= 50000", expected="<= 50000", message="amount violation", severity="medium"
        )
        v_gt = EnrichedViolation(
            violation_id="v_gt", row_index=0, column="Is Laundering", value=1,
            rule="is_laundering == 0", expected="== 0", message="laundering violation", severity="high", is_ground_truth=True
        )

        summary = {"total_rows": 1, "violations": 1, "compliance_rate": 0.0, "ground_truth": {"total_laundering_records": 1}}
        report = build_report(summary, [v_op, v_gt])

        # Operational violations list contains only v_op
        self.assertEqual(len(report["violations"]), 1)
        self.assertEqual(report["violations"][0]["rule"], "amount <= 50000")

        # Ground truth violations list contains only v_gt
        self.assertEqual(len(report["ground_truth_violations"]), 1)
        self.assertEqual(report["ground_truth_violations"][0]["rule"], "is_laundering == 0")

        # Metrics count operational violations only
        self.assertEqual(report["metrics"]["high"], 0)
        self.assertEqual(report["metrics"]["medium"], 1)


if __name__ == "__main__":
    unittest.main()
