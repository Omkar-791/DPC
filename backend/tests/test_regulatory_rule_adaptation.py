"""
test_regulatory_rule_adaptation.py
----------------------------------
Unit tests for Stage 5: Controlled Regulatory Rule Adaptation.
Covers:
  - RBI Paragraph 3.3 extraction (deposit_lien == False)
  - RBI Paragraph 6.6 dual requirement extraction (prepayment_penalty == 0, delayed_penalty_basis == 'overdue_amount')
  - Isolated single-sentence regulatory extraction
  - Rejection of household-level and portfolio-level rules with explicit diagnostics
  - Rejection of ambiguous and informational clauses
  - Full end-to-end extraction from RBI microfinance PDF
  - Schema validation of all regulatory rules against ExtractedRule
  - Zero regression in AML rule extraction
"""

import os
import unittest
from typing import Dict, Any

from app.services.pdf_extractor import extract_text_from_pdf
from app.services.clause_segmenter import segment_clauses
from app.services.llm_extractor import (
    extract_regulatory_rules,
    extract_rule_deterministic_fallback,
    extract_rules_from_single_clause,
    extract_clause_results,
    extract_rules_from_clauses,
)
from app.services.rule_adapter import rule_dict_to_string, rule_dicts_to_strings
from app.rule_engine.rule_parser import parse_rule
from app.rule_engine.operator_engine import evaluate
from app.schemas.rule import ExtractedRule


class TestRegulatoryRuleAdaptation(unittest.TestCase):

    def setUp(self):
        self.para_3_3_clause = (
            "Paragraph 3.3 — Collateral-free nature To ensure collateral-free nature of the microfinance loan, "
            "the loan shall not be linked with a lien on the deposit account of the borrower."
        )
        self.para_6_6_clause = (
            "Paragraph 6.6 — Pre-payment and delayed-payment penalties "
            "There shall be no pre-payment penalty on microfinance loans. "
            "Penalty, if any, for delayed payment shall be applied on the overdue amount and not on the entire loan amount."
        )
        self.para_3_1_clause = (
            "Paragraph 3.1 — Definition of Microfinance Loan A microfinance loan is defined as a collateral-free "
            "loan given to a household having annual household income up to ₹3,00,000."
        )
        self.para_5_1_clause = (
            "Paragraph 5.1 — Limit on Loan Repayment Obligations: Each RE shall have a board-approved policy "
            "regarding the limit on the outflows on account of repayment of monthly loan obligations of a household "
            "as a percentage of the monthly household income, subject to a limit of maximum 50 per cent of the monthly household income."
        )
        self.para_5_2_clause = (
            "Paragraph 5.2 — Repayment obligation computation The computation of loan repayment obligations shall "
            "take into account all outstanding loans of the household."
        )
        self.para_5_3_clause = (
            "Paragraph 5.3 — Existing loans above the limit Existing loans, for which outflows on account of "
            "repayment of monthly loan obligations exceed 50 per cent, shall be allowed to mature."
        )
        self.para_8_1_clause = (
            "Paragraph 8.1 — Qualifying assets criteria (updated): The definition of ‘qualifying assets’ of NBFC-MFIs "
            "has been aligned with the definition of ‘microfinance loans’... minimum requirement is 60 per cent of the total assets."
        )
        self.rbi_pdf_path = os.path.join("data", "rbi_microfinance", "RBI_Microfinance_Directions_Selected_Clauses.pdf")

    def test_rbi_paragraph_3_3_deposit_lien_extraction(self):
        """RBI Paragraph 3.3 must extract deposit_lien == False with entity 'loan', action 'block', and paragraph ID preserved."""
        rules = extract_regulatory_rules(self.para_3_3_clause)
        self.assertEqual(len(rules), 1)
        r = rules[0]

        self.assertEqual(r["status"], "extracted")
        self.assertEqual(r["field"], "deposit_lien")
        self.assertEqual(r["operator"], "==")
        self.assertIs(r["value"], False)
        self.assertEqual(r["entity"], "loan")
        self.assertEqual(r["action"], "block")
        self.assertEqual(r["extractor"], "regulatory_pattern")
        self.assertEqual(r["rule_id"], "Paragraph 3.3")
        self.assertEqual(r["section"], "3.3")
        self.assertEqual(r["source_clause"], self.para_3_3_clause)

        # Validate with ExtractedRule schema
        schema_obj = ExtractedRule(
            entity=r["entity"],
            field=r["field"],
            operator=r["operator"],
            value=r["value"],
            action=r["action"],
            source_clause=r["source_clause"],
        )
        self.assertIs(schema_obj.value, False)

        # Adapt to executable string expression
        expr = rule_dict_to_string(r)
        self.assertEqual(expr, "deposit_lien == False")

        # Parse rule
        parsed = parse_rule(expr)
        self.assertEqual(parsed["field"], "deposit_lien")
        self.assertEqual(parsed["operator"], "==")
        self.assertIs(parsed["value"], False)
        self.assertFalse(parsed.get("is_cross_column", False))

        # Row evaluation
        self.assertTrue(evaluate(parsed["operator"], False, parsed["value"]))
        self.assertFalse(evaluate(parsed["operator"], True, parsed["value"]))

    def test_rbi_paragraph_6_6_both_requirements_extraction(self):
        """RBI Paragraph 6.6 clause must extract BOTH prepayment penalty and delayed payment penalty rules."""
        rules = extract_regulatory_rules(self.para_6_6_clause)
        self.assertEqual(len(rules), 2, "Paragraph 6.6 contains 2 distinct requirements and must yield 2 rules")

        # Requirement 1: Prepayment Penalty
        r_prepay = rules[0]
        self.assertEqual(r_prepay["status"], "extracted")
        self.assertEqual(r_prepay["field"], "prepayment_penalty")
        self.assertEqual(r_prepay["operator"], "==")
        self.assertEqual(r_prepay["value"], 0)
        self.assertIsInstance(r_prepay["value"], int)
        self.assertEqual(r_prepay["entity"], "loan")
        self.assertEqual(r_prepay["action"], "flag")
        self.assertEqual(r_prepay["extractor"], "regulatory_pattern")
        self.assertIn("6.6", r_prepay["rule_id"])
        self.assertEqual(r_prepay["source_clause"], self.para_6_6_clause)

        expr_prepay = rule_dict_to_string(r_prepay)
        self.assertEqual(expr_prepay, "prepayment_penalty == 0")
        parsed_prepay = parse_rule(expr_prepay)
        self.assertEqual(parsed_prepay["field"], "prepayment_penalty")
        self.assertEqual(parsed_prepay["operator"], "==")
        self.assertEqual(parsed_prepay["value"], 0)
        self.assertTrue(evaluate(parsed_prepay["operator"], 0, parsed_prepay["value"]))
        self.assertFalse(evaluate(parsed_prepay["operator"], 250, parsed_prepay["value"]))

        # Requirement 2: Delayed Payment Penalty Basis (Conditional on penalty charged)
        r_delayed = rules[1]
        self.assertEqual(r_delayed["status"], "extracted")
        self.assertEqual(r_delayed["field"], "delayed_penalty_basis")
        self.assertEqual(r_delayed["operator"], "==")
        self.assertEqual(r_delayed["value"], "overdue_amount")
        self.assertEqual(r_delayed["condition_field"], "delayed_penalty_charged")
        self.assertEqual(r_delayed["condition_operator"], "==")
        self.assertIs(r_delayed["condition_value"], True)
        self.assertEqual(r_delayed["rule_type"], "compound")
        self.assertEqual(r_delayed["entity"], "loan")
        self.assertEqual(r_delayed["action"], "flag")
        self.assertEqual(r_delayed["extractor"], "regulatory_pattern")
        self.assertIn("6.6", r_delayed["rule_id"])
        self.assertEqual(r_delayed["source_clause"], self.para_6_6_clause)

        expr_delayed = rule_dict_to_string(r_delayed)
        self.assertEqual(expr_delayed, "delayed_penalty_charged == True -> delayed_penalty_basis == 'overdue_amount'")
        parsed_delayed = parse_rule(expr_delayed)
        self.assertEqual(parsed_delayed["field"], "delayed_penalty_basis")
        self.assertEqual(parsed_delayed["operator"], "==")
        self.assertEqual(parsed_delayed["value"], "overdue_amount")
        self.assertEqual(parsed_delayed["condition_field"], "delayed_penalty_charged")
        self.assertIs(parsed_delayed["condition_value"], True)
        self.assertEqual(parsed_delayed["rule_type"], "compound")

        # Three-valued row evaluation tests for conditional delayed penalty
        from app.rule_engine.row_evaluator import evaluate_row

        # Case 1: No delayed penalty charged -> Compliant even with empty basis
        res_uncharged = evaluate_row(parsed_delayed, "delayed_penalty_basis", {
            "delayed_penalty_charged": False,
            "delayed_penalty_basis": None,
        })
        self.assertTrue(res_uncharged["passed"])
        self.assertEqual(res_uncharged["status"], "compliant")

        # Case 2: Penalty charged on overdue amount -> Compliant
        res_overdue = evaluate_row(parsed_delayed, "delayed_penalty_basis", {
            "delayed_penalty_charged": True,
            "delayed_penalty_basis": "overdue_amount",
        })
        self.assertTrue(res_overdue["passed"])
        self.assertEqual(res_overdue["status"], "compliant")

        # Case 3: Penalty charged on total loan amount -> Violation
        res_entire = evaluate_row(parsed_delayed, "delayed_penalty_basis", {
            "delayed_penalty_charged": True,
            "delayed_penalty_basis": "entire_loan_amount",
        })
        self.assertFalse(res_entire["passed"])
        self.assertEqual(res_entire["status"], "violation")

        # Case 4: Penalty charged but basis missing -> Unable to assess
        res_missing = evaluate_row(parsed_delayed, "delayed_penalty_basis", {
            "delayed_penalty_charged": True,
            "delayed_penalty_basis": None,
        })
        self.assertFalse(res_missing["passed"])
        self.assertEqual(res_missing["status"], "unable_to_assess")

    def test_rbi_isolated_single_requirement_sentences(self):
        """Direct extraction on individual sentences of Paragraph 6.6 extracts each respective rule."""
        sent_prepay = "There shall be no pre-payment penalty on microfinance loans."
        r1 = extract_rule_deterministic_fallback(sent_prepay)
        self.assertEqual(r1["status"], "extracted")
        self.assertEqual(r1["field"], "prepayment_penalty")
        self.assertEqual(r1["operator"], "==")
        self.assertEqual(r1["value"], 0)

        sent_delayed = "Penalty, if any, for delayed payment shall be applied on the overdue amount and not on the entire loan amount."
        r2 = extract_rule_deterministic_fallback(sent_delayed)
        self.assertEqual(r2["status"], "extracted")
        self.assertEqual(r2["field"], "delayed_penalty_basis")
        self.assertEqual(r2["operator"], "==")
        self.assertEqual(r2["value"], "overdue_amount")
        self.assertEqual(r2["condition_field"], "delayed_penalty_charged")
        self.assertIs(r2["condition_value"], True)

    def test_rbi_household_and_portfolio_rules_remain_unsupported(self):
        """Household-level and portfolio-level clauses must be rejected with explicit diagnostic reasons."""
        # Paragraph 3.1: Household income
        r_3_1 = extract_rule_deterministic_fallback(self.para_3_1_clause)
        self.assertEqual(r_3_1["status"], "unsupported")
        self.assertIsNone(r_3_1["field"])
        self.assertEqual(r_3_1["failure_reason"], "Household-level income eligibility requires household demographic/aggregation logic")
        self.assertEqual(r_3_1["rule_id"], "Paragraph 3.1")

        # Paragraphs 5.1–5.3: Cross-loan debt aggregation
        for clause in [self.para_5_1_clause, self.para_5_2_clause, self.para_5_3_clause]:
            r_5 = extract_rule_deterministic_fallback(clause)
            self.assertEqual(r_5["status"], "unsupported")
            self.assertIsNone(r_5["field"])
            self.assertEqual(
                r_5["failure_reason"],
                "Household-level debt aggregation across all existing and proposed loans required"
            )

        # Paragraph 8.1: Portfolio asset ratio
        r_8_1 = extract_rule_deterministic_fallback(self.para_8_1_clause)
        self.assertEqual(r_8_1["status"], "unsupported")
        self.assertIsNone(r_8_1["field"])
        self.assertEqual(
            r_8_1["failure_reason"],
            "Institution-level portfolio qualifying asset ratio requires balance sheet evaluation"
        )

    def test_rbi_rejection_of_ambiguous_and_informational_clauses(self):
        """Ambiguous legal guidance and informational text must not produce spurious rules."""
        ambiguous = "Lenders should exercise reasonable discretion and observe ethical practices during customer onboarding."
        r_amb = extract_rule_deterministic_fallback(ambiguous)
        self.assertEqual(r_amb["status"], "unsupported")
        self.assertIsNone(r_amb["field"])

        info = "Official source: https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12256"
        r_info = extract_rule_deterministic_fallback(info)
        self.assertEqual(r_info["status"], "unsupported")
        self.assertEqual(r_info["failure_reason"], "Informational or non-prescriptive text containing no actionable compliance rules")

    def test_rbi_full_document_extraction_pipeline(self):
        """PDF extraction + segmentation + rule extraction extracts exactly 3 actionable rules from the RBI policy pack."""
        self.assertTrue(os.path.exists(self.rbi_pdf_path), f"RBI PDF missing at {self.rbi_pdf_path}")
        text = extract_text_from_pdf(self.rbi_pdf_path)
        clauses = segment_clauses(text)
        self.assertGreaterEqual(len(clauses), 12)

        # Clause results must not drop any clause
        clause_results = extract_clause_results(clauses, force_offline=True)
        self.assertGreaterEqual(len(clause_results), len(clauses))

        # Actionable extracted rules must be exactly 3
        extracted = extract_rules_from_clauses(clauses, force_offline=True)
        self.assertEqual(len(extracted), 3, "Only the 3 supported loan-level requirements should be extracted")

        fields = {r["field"] for r in extracted}
        self.assertEqual(fields, {"deposit_lien", "prepayment_penalty", "delayed_penalty_basis"})

        # Verify executable expressions conversion
        exec_rules = rule_dicts_to_strings(extracted)
        self.assertEqual(len(exec_rules), 3)
        self.assertIn("deposit_lien == False", exec_rules)
        self.assertIn("prepayment_penalty == 0", exec_rules)
        self.assertIn("delayed_penalty_charged == True -> delayed_penalty_basis == 'overdue_amount'", exec_rules)

    def test_schema_validation_of_regulatory_rules(self):
        """Extracted regulatory rules must satisfy Pydantic ExtractedRule schema validation."""
        r_lien = {
            "entity": "loan",
            "field": "deposit_lien",
            "operator": "==",
            "value": False,
            "action": "block",
            "source_clause": self.para_3_3_clause,
        }
        obj1 = ExtractedRule(**r_lien)
        self.assertIs(obj1.value, False)

        r_prep = {
            "entity": "loan",
            "field": "prepayment_penalty",
            "operator": "==",
            "value": 0,
            "action": "flag",
            "source_clause": self.para_6_6_clause,
        }
        obj2 = ExtractedRule(**r_prep)
        self.assertEqual(obj2.value, 0)

        r_del = {
            "entity": "loan",
            "field": "delayed_penalty_basis",
            "operator": "==",
            "value": "overdue_amount",
            "action": "flag",
            "source_clause": self.para_6_6_clause,
        }
        obj3 = ExtractedRule(**r_del)
        self.assertEqual(obj3.value, "overdue_amount")

    def test_zero_aml_regression(self):
        """Existing AML policy rule extraction must continue to extract identical rules without degradation."""
        # AML Rule 3.3: Self-transactions (must NOT be confused with RBI Paragraph 3.3)
        clause_aml_33 = "Any transaction where Sender_account is identical to Receiver_account is strictly prohibited."
        r_aml_33 = extract_rule_deterministic_fallback(clause_aml_33)
        self.assertEqual(r_aml_33["rule_id"], "3.3")
        self.assertEqual(r_aml_33["field"], "sender_account")
        self.assertEqual(r_aml_33["target_field"], "receiver_account")

        # AML Rule 5.1: Payment Currency != Received Currency (must NOT be confused with RBI Paragraph 5.1)
        clause_aml_51 = "Any transaction where the Payment_currency is not equal to the Received_currency constitutes FX review."
        r_aml_51 = extract_rule_deterministic_fallback(clause_aml_51)
        self.assertEqual(r_aml_51["rule_id"], "5.1")
        self.assertEqual(r_aml_51["field"], "payment_currency")
        self.assertEqual(r_aml_51["target_field"], "received_currency")

        # AML Rule 2.1: Amount > 10000
        clause_aml_21 = "Transactions where Amount exceeds 10000 must be flagged."
        r_aml_21 = extract_rule_deterministic_fallback(clause_aml_21)
        self.assertEqual(r_aml_21["field"], "amount")
        self.assertEqual(r_aml_21["operator"], "<=")
        self.assertEqual(r_aml_21["value"], 10000)

        # AML Rule 4.2: Cash > 7500
        clause_aml_42 = "Cash deposits greater than 7500 must be escalated."
        r_aml_42 = extract_rule_deterministic_fallback(clause_aml_42)
        self.assertEqual(r_aml_42["field"], "amount")
        self.assertEqual(r_aml_42["condition_value"], "Cash")


if __name__ == "__main__":
    unittest.main()
