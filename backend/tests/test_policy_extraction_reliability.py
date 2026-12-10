"""
test_policy_extraction_reliability.py
---------------------------------------
Unit and integration tests for Stage 2: Policy Extraction Reliability Improvements.

Verifies:
1. Robust field extraction without auxiliary verbs (fixing 'be' bug).
2. Reliable extraction of numeric thresholds, min/max limits, equality, inequality, cross-column, and implications.
3. Negative and positive numeric thresholds, currency symbols, and units.
4. Unsupported clauses are explicitly reported with status and failure reasons (no silent rule loss).
5. Unsupported clauses are never converted into executable rules.
6. Traceability from policy clauses to structured rules and violations.
"""

from pathlib import Path
import sys
import unittest

_CURRENT_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _CURRENT_DIR.parent
_REPO_ROOT = _BACKEND_DIR.parent
for p in [str(_BACKEND_DIR), str(_REPO_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.services.llm_extractor import (
    extract_rule_deterministic_fallback,
    extract_rule_from_clause,
    extract_clause_results,
    extract_rules_from_clauses,
)
from app.services.clause_segmenter import segment_clauses
from app.services.rule_adapter import rule_dict_to_string, rule_dicts_to_strings
from app.rule_engine.rule_parser import parse_rule
from app.rule_engine.row_evaluator import evaluate_row
from app.violation_engine.enricher import enrich_violations
from app.violation_engine.models import EnrichedViolation


class TestPolicyExtractionReliability(unittest.TestCase):
    """Verifies field extraction accuracy and elimination of auxiliary verb artifacts."""

    def test_generic_field_extraction_no_auxiliary_verbs(self):
        """Clauses with modal verbs ('must be', 'cannot be') extract real subject fields, not 'be'."""
        # Case 1: Transaction amount
        r1 = extract_rule_deterministic_fallback("The transaction amount must be less than 10000.")
        self.assertEqual(r1["status"], "extracted")
        self.assertEqual(r1["field"], "amount")
        self.assertEqual(r1["operator"], "<")
        self.assertEqual(r1["value"], 10000)
        self.assertNotEqual(r1["field"], "be")
        self.assertEqual(rule_dict_to_string(r1), "amount < 10000")

        # Case 2: Customer age
        r2 = extract_rule_deterministic_fallback("The customer age must be greater than or equal to 18.")
        self.assertEqual(r2["status"], "extracted")
        self.assertEqual(r2["field"], "age")
        self.assertEqual(r2["operator"], ">=")
        self.assertEqual(r2["value"], 18)
        self.assertNotEqual(r2["field"], "be")
        self.assertEqual(rule_dict_to_string(r2), "age >= 18")

        # Case 3: Account balance prohibition
        r3 = extract_rule_deterministic_fallback("Account balance cannot be less than 500.")
        self.assertEqual(r3["status"], "extracted")
        self.assertEqual(r3["field"], "balance")
        self.assertEqual(r3["operator"], ">=")
        self.assertEqual(r3["value"], 500)
        self.assertNotEqual(r3["field"], "be")
        self.assertEqual(rule_dict_to_string(r3), "balance >= 500")

    def test_supported_lending_and_generic_patterns(self):
        """Reliable extraction of credit_score, monthly_income, debt_to_income_ratio, loan_amount."""
        # 1. credit_score >= 650
        r_cred_nl = extract_rule_deterministic_fallback("Credit score must be at least 650.")
        self.assertEqual(r_cred_nl["field"], "credit_score")
        self.assertEqual(r_cred_nl["operator"], ">=")
        self.assertEqual(r_cred_nl["value"], 650)
        self.assertEqual(rule_dict_to_string(r_cred_nl), "credit_score >= 650")

        r_cred_sym = extract_rule_deterministic_fallback("credit_score >= 650")
        self.assertEqual(r_cred_sym["field"], "credit_score")
        self.assertEqual(r_cred_sym["operator"], ">=")
        self.assertEqual(r_cred_sym["value"], 650)

        # 2. monthly_income >= 30000
        r_inc_nl = extract_rule_deterministic_fallback("Monthly income must be greater than or equal to 30000.")
        self.assertEqual(r_inc_nl["field"], "monthly_income")
        self.assertEqual(r_inc_nl["operator"], ">=")
        self.assertEqual(r_inc_nl["value"], 30000)
        self.assertEqual(rule_dict_to_string(r_inc_nl), "monthly_income >= 30000")

        r_inc_sym = extract_rule_deterministic_fallback("monthly_income >= 30000")
        self.assertEqual(r_inc_sym["field"], "monthly_income")
        self.assertEqual(r_inc_sym["value"], 30000)

        # 3. debt_to_income_ratio <= 43
        r_dti_nl = extract_rule_deterministic_fallback("Debt to income ratio cannot exceed 43.")
        self.assertEqual(r_dti_nl["field"], "debt_to_income_ratio")
        self.assertEqual(r_dti_nl["operator"], "<=")
        self.assertEqual(r_dti_nl["value"], 43)
        self.assertEqual(rule_dict_to_string(r_dti_nl), "debt_to_income_ratio <= 43")

        r_dti_sym = extract_rule_deterministic_fallback("debt_to_income_ratio <= 43")
        self.assertEqual(r_dti_sym["field"], "debt_to_income_ratio")
        self.assertEqual(r_dti_sym["value"], 43)

        # 4. Cross-column comparison: loan_amount <= collateral_value
        r_cross_nl = extract_rule_deterministic_fallback("Loan amount must be less than or equal to collateral value.")
        self.assertEqual(r_cross_nl["field"], "loan_amount")
        self.assertEqual(r_cross_nl["operator"], "<=")
        self.assertEqual(r_cross_nl["target_field"], "collateral_value")
        self.assertEqual(r_cross_nl.get("rule_type"), "cross_column")
        self.assertEqual(rule_dict_to_string(r_cross_nl), "loan_amount <= collateral_value")

        r_cross_sym = extract_rule_deterministic_fallback("loan_amount <= collateral_value")
        self.assertEqual(r_cross_sym["field"], "loan_amount")
        self.assertEqual(r_cross_sym["target_field"], "collateral_value")

        # 5. Equality: employment_status == 'EMPLOYED'
        r_emp_nl = extract_rule_deterministic_fallback("Employment status must be equal to 'EMPLOYED'.")
        self.assertEqual(r_emp_nl["field"], "employment_status")
        self.assertEqual(r_emp_nl["operator"], "==")
        self.assertEqual(r_emp_nl["value"], "EMPLOYED")
        self.assertEqual(rule_dict_to_string(r_emp_nl), "employment_status == 'EMPLOYED'")

        # 6. Inequality: payment_type != 'CASH'
        r_neq = extract_rule_deterministic_fallback("Payment type cannot be CASH.")
        self.assertEqual(r_neq["field"], "payment_type")
        self.assertEqual(r_neq["operator"], "!=")
        self.assertEqual(r_neq["value"], "CASH")
        self.assertEqual(rule_dict_to_string(r_neq), "payment_type != 'CASH'")

    def test_conditional_implication_extraction(self):
        """Extracts conditional implications into compound rule dictionaries."""
        clause = "If loan_type is 'MORTGAGE', credit_score must be at least 680."
        r = extract_rule_deterministic_fallback(clause)
        self.assertEqual(r["status"], "extracted")
        self.assertEqual(r["rule_type"], "compound")
        self.assertEqual(r["condition_field"], "loan_type")
        self.assertEqual(r["condition_operator"], "==")
        self.assertEqual(r["condition_value"], "MORTGAGE")
        self.assertEqual(r["field"], "credit_score")
        self.assertEqual(r["operator"], ">=")
        self.assertEqual(r["value"], 680)

        expr = rule_dict_to_string(r)
        self.assertEqual(expr, "loan_type == 'MORTGAGE' -> credit_score >= 680")

    def test_negative_and_positive_thresholds(self):
        """Handles negative numbers, currency formatting, commas, and percentages."""
        # Negative numeric threshold
        r_neg = extract_rule_deterministic_fallback("Account balance must be greater than -500.")
        self.assertEqual(r_neg["field"], "balance")
        self.assertEqual(r_neg["operator"], ">")
        self.assertEqual(r_neg["value"], -500)

        # Currency and comma stripping
        r_curr = extract_rule_deterministic_fallback("Monthly income must be at least $30,000.")
        self.assertEqual(r_curr["field"], "monthly_income")
        self.assertEqual(r_curr["operator"], ">=")
        self.assertEqual(r_curr["value"], 30000)

        # Percentage stripping
        r_pct = extract_rule_deterministic_fallback("Debt to income ratio cannot exceed 43%.")
        self.assertEqual(r_pct["field"], "debt_to_income_ratio")
        self.assertEqual(r_pct["operator"], "<=")
        self.assertEqual(r_pct["value"], 43)

    def test_unsupported_clauses_explicit_reporting_no_silent_loss(self):
        """Unsupported clauses return explicit status='unsupported' with a descriptive failure_reason."""
        # 1. Advisory text
        r_advisory = extract_rule_deterministic_fallback("Employees are advised to maintain a clean desk environment.")
        self.assertEqual(r_advisory["status"], "unsupported")
        self.assertIsNotNone(r_advisory["failure_reason"])
        self.assertIsNone(r_advisory["field"])
        self.assertIsNone(r_advisory["operator"])
        self.assertIsNone(r_advisory["value"])
        self.assertIn("No supported comparison pattern", r_advisory["failure_reason"])

        # 2. Multi-condition logical expressions
        r_multi = extract_rule_deterministic_fallback("Borrowers with age >= 18 and credit_score >= 700 are preferred.")
        self.assertEqual(r_multi["status"], "unsupported")
        self.assertIn("Multi-condition", r_multi["failure_reason"])

        # 3. Set membership (IN)
        r_in = extract_rule_deterministic_fallback("Allowed jurisdictions are limited to US, CA, and UK.")
        self.assertEqual(r_in["status"], "unsupported")
        self.assertTrue(
            "Set membership" in r_in["failure_reason"] or "Multi-condition" in r_in["failure_reason"]
        )

        # 4. Null checks
        r_null = extract_rule_deterministic_fallback("National identifier must not be empty or null.")
        self.assertEqual(r_null["status"], "unsupported")
        self.assertIn("null or empty", r_null["failure_reason"].lower())

    def test_missing_fields_and_ambiguous_clauses(self):
        """Malformed or incomplete phrases are classified as unsupported without crashing."""
        malformed_clauses = [
            "",
            "   ",
            "The amount of.",
            "Must be at least 100.",
            "Shall be greater than.",
        ]
        for c in malformed_clauses:
            res = extract_rule_deterministic_fallback(c)
            self.assertEqual(res["status"], "unsupported")
            self.assertIsNotNone(res["failure_reason"])
            self.assertIsNone(res["field"])

    def test_multi_clause_document_traceability(self):
        """extract_clause_results guarantees 1:1 coverage and section traceability across all clauses."""
        document_clauses = [
            "Section 1.1: Credit score must be at least 650.",
            "Section 1.2: Monthly income must be greater than or equal to 30000.",
            "Section 2.1: Allowed jurisdictions are limited to US, CA, and UK.",
            "Section 2.2: Debt to income ratio cannot exceed 43.",
            "General Notice: Please retain copies of all documentation.",
        ]

        all_results = extract_clause_results(document_clauses)
        self.assertEqual(len(all_results), 5)

        # Section 1.1
        self.assertEqual(all_results[0]["status"], "extracted")
        self.assertEqual(all_results[0]["field"], "credit_score")
        self.assertEqual(all_results[0]["section"], "1.1")
        self.assertEqual(all_results[0]["clause_index"], 0)

        # Section 1.2
        self.assertEqual(all_results[1]["status"], "extracted")
        self.assertEqual(all_results[1]["field"], "monthly_income")
        self.assertEqual(all_results[1]["section"], "1.2")
        self.assertEqual(all_results[1]["clause_index"], 1)

        # Section 2.1 (Unsupported)
        self.assertEqual(all_results[2]["status"], "unsupported")
        self.assertIsNotNone(all_results[2]["failure_reason"])
        self.assertEqual(all_results[2]["clause_index"], 2)

        # Section 2.2
        self.assertEqual(all_results[3]["status"], "extracted")
        self.assertEqual(all_results[3]["field"], "debt_to_income_ratio")
        self.assertEqual(all_results[3]["clause_index"], 3)

        # General Notice (Unsupported)
        self.assertEqual(all_results[4]["status"], "unsupported")
        self.assertEqual(all_results[4]["clause_index"], 4)

        # Default extract_rules_from_clauses returns only actionable extracted rules
        actionable = extract_rules_from_clauses(document_clauses)
        self.assertEqual(len(actionable), 3)
        self.assertEqual({r["field"] for r in actionable}, {"credit_score", "monthly_income", "debt_to_income_ratio"})

    def test_rule_adapter_safety_against_unsupported_rules(self):
        """Unsupported rules must never be adapted into executable rule expressions."""
        unsupported_dict = {
            "entity": None,
            "field": None,
            "operator": None,
            "value": None,
            "source_clause": "Employees are advised to maintain a clean desk environment.",
            "status": "unsupported",
            "failure_reason": "No supported comparison pattern found in clause",
        }
        with self.assertRaises(ValueError):
            rule_dict_to_string(unsupported_dict)

        valid_dict = {
            "entity": "borrower",
            "field": "credit_score",
            "operator": ">=",
            "value": 650,
            "status": "extracted",
            "source_clause": "Credit score must be at least 650.",
        }

        # rule_dicts_to_strings skips unsupported without raising
        adapted = rule_dicts_to_strings([unsupported_dict, valid_dict])
        self.assertEqual(len(adapted), 1)
        self.assertEqual(adapted[0], "credit_score >= 650")

    def test_violation_policy_clause_traceability(self):
        """Enriched violations retain their source policy clause for user explainability."""
        rule_clause_map = {
            "credit_score >= 650": "Section 1.1: Credit score must be at least 650."
        }
        rule_results = [
            {
                "rule": "credit_score >= 650",
                "mapped_column": "CreditScore",
                "violations": [{"row_index": 5, "value": 580}],
                "status": "executed",
            }
        ]

        enriched = enrich_violations(rule_results, rule_clause_map=rule_clause_map)
        self.assertEqual(len(enriched), 1)
        self.assertEqual(enriched[0].rule, "credit_score >= 650")
        self.assertEqual(enriched[0].policy_clause, "Section 1.1: Credit score must be at least 650.")

    def test_false_positive_unsupported_prevention(self):
        """Verifies ordinary English conjunctions and prepositions are never misdiagnosed as unsupported operators."""
        # Descriptive conjunctions must NOT trigger Multi-condition AND/OR
        clauses_with_and = [
            "For this purpose, the household shall mean an individual family unit, i.e., husband, wife and their unmarried children.",
            "Pre-payment and delayed-payment penalties are governed under this section.",
            "Consult the official RBI source for the complete direction, amendments, applicability and legal interpretation.",
            "The outflows shall include repayments including both principal as well as interest component towards existing loans.",
        ]
        for c in clauses_with_and:
            res = extract_rule_deterministic_fallback(c)
            self.assertEqual(res["status"], "unsupported")
            self.assertNotEqual(
                res["failure_reason"],
                "Multi-condition logical expressions (AND/OR) are currently unsupported",
                f"Clause falsely triggered multi-condition: {c}"
            )

        # Prepositions 'in' and verb 'allowed' must NOT trigger Set membership
        clauses_with_in_or_allowed = [
            "Existing loans exceeding the limit shall be allowed to mature.",
            "However, in such cases, no new loans shall be provided to these households.",
            "The entity shall approach the Reserve Bank with a remediation plan for taking a view in the matter.",
            "These require suitable dataset grain and, in some cases, aggregation logic.",
        ]
        for c in clauses_with_in_or_allowed:
            res = extract_rule_deterministic_fallback(c)
            self.assertEqual(res["status"], "unsupported")
            self.assertNotEqual(
                res["failure_reason"],
                "Set membership (IN / allowed values list) is currently unsupported",
                f"Clause falsely triggered set membership: {c}"
            )

    def test_genuine_unsupported_detection(self):
        """Verifies genuine multi-condition, set membership, and null checks are correctly detected and flagged."""
        # Genuine multi-condition conjunctions
        multicond_clauses = [
            "Monthly debt must be less than 500 and income must exceed 2000.",
            "The transaction amount must be greater than 100 and less than 10000.",
            "credit_score < 600 or debt_to_income > 0.45",
        ]
        for c in multicond_clauses:
            res = extract_rule_deterministic_fallback(c)
            self.assertEqual(res["status"], "unsupported")
            self.assertEqual(
                res["failure_reason"],
                "Multi-condition logical expressions (AND/OR) are currently unsupported",
                f"Failed to detect genuine multi-condition: {c}"
            )

        # Genuine set membership
        set_membership_clauses = [
            "currency must be in ('USD', 'EUR', 'GBP')",
            "status must be in ['ACTIVE', 'PENDING']",
            "country in ['US', 'CA', 'GB']",
        ]
        for c in set_membership_clauses:
            res = extract_rule_deterministic_fallback(c)
            self.assertEqual(res["status"], "unsupported")
            self.assertEqual(
                res["failure_reason"],
                "Set membership (IN / allowed values list) is currently unsupported",
                f"Failed to detect genuine set membership: {c}"
            )

        # Genuine null checks
        null_clauses = [
            "National identifier must not be empty or null.",
            "Customer tax_id cannot be null.",
            "Transaction account number is null.",
        ]
        for c in null_clauses:
            res = extract_rule_deterministic_fallback(c)
            self.assertEqual(res["status"], "unsupported")
            self.assertEqual(
                res["failure_reason"],
                "Explicit null or empty checks are currently unsupported",
                f"Failed to detect genuine null check: {c}"
            )

    def test_paragraph_segmentation_preservation(self):
        """Verifies paragraph identifiers and headings are preserved and multi-sentence provisions are kept associated."""
        sample_doc = (
            "Paragraph 5.1 — Limit on Loan Repayment Obligations\n"
            "Each RE shall have a board-approved policy regarding the limit on the outflows on account of repayment "
            "of monthly loan obligations of a household as a percentage of the monthly household income. "
            "This shall be subject to a limit of maximum 50 per cent of the monthly household income.\n\n"
            "Paragraph 5.2 — Repayment obligation computation\n"
            "The computation of loan repayment obligations shall take into account all outstanding loans of the household. "
            "The outflows capped at 50 per cent shall include repayments towards all existing loans."
        )
        clauses = segment_clauses(sample_doc)
        self.assertEqual(len(clauses), 2, "Separate numbered paragraphs should produce exactly 2 unified clauses")
        
        # Verify Paragraph 5.1 heading and pronoun 'This' continuity
        self.assertTrue(clauses[0].startswith("Paragraph 5.1 — Limit on Loan Repayment Obligations"))
        self.assertIn("50 per cent of the monthly household income", clauses[0])
        self.assertIn("This shall be subject to a limit", clauses[0])

        # Verify Paragraph 5.2 heading and continuity
        self.assertTrue(clauses[1].startswith("Paragraph 5.2 — Repayment obligation computation"))
        self.assertIn("The computation of loan repayment obligations", clauses[1])
        self.assertIn("The outflows capped at 50 per cent", clauses[1])


if __name__ == "__main__":
    unittest.main()
