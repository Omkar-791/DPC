"""
test_hmda_compliance.py
-----------------------
Integration and validation test suite for CFPB HMDA Regulation C compliance pipeline.

Verifies:
  1. Policy extraction and clause segmentation on CFPB Regulation C policy PDF.
  2. Extraction of Rule A (Paragraph 4.16) and Rule B (Paragraph 4.4).
  3. Explicit classification of HOEPA (Paragraph 4.13) as unsupported with diagnostic rationale.
  4. Frozen Random Forest schema mapping of HMDA rule fields to LAR dataset columns.
  5. Positive and negative test cases for reporting consistency rules.
  6. End-to-end pipeline execution on 1,000-row controlled evaluation dataset and authentic 18,900-row dataset.
  7. Strict invariance of existing RBI microfinance compliance metrics.
"""

import os
from pathlib import Path
import pytest
import pandas as pd

from app.services.pdf_extractor import extract_text_from_pdf
from app.services.clause_segmenter import segment_clauses
from app.services.llm_extractor import extract_rules_from_clauses, extract_clause_results
from app.services.rule_adapter import rule_dicts_to_strings, rule_dict_to_string
from app.schema_mapper.mapping_engine import map_fields
from app.rule_engine.rule_parser import parse_rule
from app.rule_engine.row_evaluator import evaluate_row
from app.services.compliance_pipeline_runner import run_offline_compliance_pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
HMDA_PDF = REPO_ROOT / "data" / "hmda" / "cfpb_regulation_c_policy.pdf"
HMDA_EVAL_CSV = REPO_ROOT / "data" / "hmda" / "dataset" / "hmda_compliance_eval_1000.csv"
HMDA_GT_CSV = REPO_ROOT / "data" / "hmda" / "dataset" / "hmda_compliance_eval_1000_ground_truth.csv"
HMDA_FULL_CSV = REPO_ROOT / "data" / "hmda" / "dataset" / "hmda_2023_vt_lar.csv"
RBI_PDF = REPO_ROOT / "data" / "rbi_microfinance" / "RBI_Microfinance_Directions_Selected_Clauses.pdf"
RBI_CSV = REPO_ROOT / "data" / "rbi_microfinance" / "dataset" / "rbi_microfinance_loans.csv"


class TestHMDAPolicyExtraction:
    """Verifies text extraction, clause segmentation, and regulatory rule extraction for HMDA."""

    def test_hmda_pdf_extraction_and_segmentation(self):
        assert HMDA_PDF.exists(), f"HMDA policy PDF missing at {HMDA_PDF}"
        text = extract_text_from_pdf(HMDA_PDF)
        assert len(text) > 1000
        assert "12 CFR Part 1003" in text
        assert "Regulation C" in text

        clauses = segment_clauses(text)
        assert len(clauses) >= 10

    def test_hmda_rule_extraction_accuracy(self):
        text = extract_text_from_pdf(HMDA_PDF)
        clauses = segment_clauses(text)
        rules = extract_rules_from_clauses(clauses, force_offline=True)

        # Must extract exactly Rule A (Paragraph 4.16) and Rule B (Paragraph 4.4)
        assert len(rules) == 2
        rule_ids = [r["rule_id"] for r in rules]
        assert "Paragraph 4.16" in rule_ids
        assert "Paragraph 4.4" in rule_ids

        # Verify Rule A structure
        rule_a = next(r for r in rules if r["rule_id"] == "Paragraph 4.16")
        assert rule_a["field"] == "denial_reason"
        assert rule_a["operator"] == ">="
        assert rule_a["value"] == 10
        assert rule_a["condition_field"] == "action_taken"
        assert rule_a["condition_operator"] == "not in"
        assert rule_a["condition_value"] == [3, 7]
        assert rule_a["status"] == "extracted"

        # Verify Rule B structure
        rule_b = next(r for r in rules if r["rule_id"] == "Paragraph 4.4")
        assert rule_b["field"] == "action_taken"
        assert rule_b["operator"] == "in"
        assert rule_b["value"] == [1, 2, 7, 8]
        assert rule_b["condition_field"] == "preapproval"
        assert rule_b["condition_operator"] == "=="
        assert rule_b["condition_value"] == 1
        assert rule_b["status"] == "extracted"

    def test_hoepa_diagnostics_unsupported_reporting(self):
        text = extract_text_from_pdf(HMDA_PDF)
        clauses = segment_clauses(text)
        results = extract_clause_results(clauses, force_offline=True)

        hoepa_results = [r for r in results if r.get("rule_id") == "Paragraph 4.13" or (r.get("section") == "1003.4(a)(13)")]
        assert len(hoepa_results) >= 1
        for hr in hoepa_results:
            assert hr["status"] == "unsupported"
            assert "HOEPA" in hr["failure_reason"] or "APR/APOR" in hr["failure_reason"]


class TestHMDASchemaMapping:
    """Verifies frozen Random Forest schema matcher behavior on HMDA columns."""

    def test_hmda_columns_mapping(self):
        dataset_cols = [
            'activity_year', 'lei', 'action_taken', 'preapproval',
            'denial_reason-1', 'denial_reason-2', 'loan_amount', 'loan_purpose'
        ]
        rule_fields = ['action_taken', 'preapproval', 'denial_reason']

        mappings = map_fields(
            dataset_columns=dataset_cols,
            rule_fields=rule_fields,
            ml_threshold=0.25,
            enable_ml=True,
            include_debug=True
        )

        mapping_dict = {m["rule_field"]: m for m in mappings}

        # action_taken -> exact match (Tier 1)
        assert mapping_dict["action_taken"]["mapped_column"] == "action_taken"
        assert mapping_dict["action_taken"]["match_type"] == "exact"
        assert mapping_dict["action_taken"]["confidence"] == 1.0

        # preapproval -> exact match (Tier 1)
        assert mapping_dict["preapproval"]["mapped_column"] == "preapproval"
        assert mapping_dict["preapproval"]["match_type"] == "exact"
        assert mapping_dict["preapproval"]["confidence"] == 1.0

        # denial_reason -> ML match (Tier 3) via frozen Random Forest
        assert mapping_dict["denial_reason"]["mapped_column"] in ["denial_reason-1", "denial_reason-2"]
        assert mapping_dict["denial_reason"]["match_type"] == "ml"
        assert mapping_dict["denial_reason"]["confidence"] >= 0.25


class TestHMDARuleExecutionSemantics:
    """Tests positive and negative test cases for Rule A and Rule B."""

    def setup_method(self):
        self.lookup = {
            "denial_reason": "denial_reason-1",
            "action_taken": "action_taken",
            "preapproval": "preapproval"
        }
        self.rule_a_parsed = parse_rule("action_taken not in [3, 7] -> denial_reason >= 10")
        self.rule_b_parsed = parse_rule("preapproval == 1 -> action_taken in [1, 2, 7, 8]")

    def test_rule_a_positive_originated_compliant(self):
        # Originated loan with denial reason 10 (Not applicable)
        row = {"action_taken": 1, "denial_reason-1": 10, "preapproval": 2}
        res = evaluate_row(self.rule_a_parsed, "denial_reason-1", row, self.lookup)
        assert res["passed"] is True
        assert res["status"] == "compliant"

    def test_rule_a_positive_exempt_compliant(self):
        # Originated loan with code 1111 (Exempt under EGRRCPA)
        row = {"action_taken": 1, "denial_reason-1": 1111, "preapproval": 2}
        res = evaluate_row(self.rule_a_parsed, "denial_reason-1", row, self.lookup)
        assert res["passed"] is True
        assert res["status"] == "compliant"

    def test_rule_a_positive_denied_application_compliant(self):
        # Denied application with substantive reason 1 (Debt-to-income) - condition not met -> compliant
        row = {"action_taken": 3, "denial_reason-1": 1, "preapproval": 2}
        res = evaluate_row(self.rule_a_parsed, "denial_reason-1", row, self.lookup)
        assert res["passed"] is True
        assert res["status"] == "compliant"

    def test_rule_a_negative_originated_with_substantive_denial_reason(self):
        # Originated loan with substantive denial reason 1 (Inconsistent!)
        row = {"action_taken": 1, "denial_reason-1": 1, "preapproval": 2}
        res = evaluate_row(self.rule_a_parsed, "denial_reason-1", row, self.lookup)
        assert res["passed"] is False
        assert res["status"] == "violation"

    def test_rule_b_positive_preapproval_originated(self):
        # Preapproval request resulting in origination (action 1)
        row = {"action_taken": 1, "denial_reason-1": 10, "preapproval": 1}
        res = evaluate_row(self.rule_b_parsed, "action_taken", row, self.lookup)
        assert res["passed"] is True
        assert res["status"] == "compliant"

    def test_rule_b_positive_preapproval_denied(self):
        # Preapproval request denied (action 7)
        row = {"action_taken": 7, "denial_reason-1": 3, "preapproval": 1}
        res = evaluate_row(self.rule_b_parsed, "action_taken", row, self.lookup)
        assert res["passed"] is True
        assert res["status"] == "compliant"

    def test_rule_b_positive_non_preapproval(self):
        # Application where preapproval was not requested (preapproval == 2) - condition not met -> compliant
        row = {"action_taken": 4, "denial_reason-1": 10, "preapproval": 2}
        res = evaluate_row(self.rule_b_parsed, "action_taken", row, self.lookup)
        assert res["passed"] is True
        assert res["status"] == "compliant"

    def test_rule_b_negative_preapproval_withdrawn(self):
        # Preapproval request reported as withdrawn (action 4) - impermissible!
        row = {"action_taken": 4, "denial_reason-1": 10, "preapproval": 1}
        res = evaluate_row(self.rule_b_parsed, "action_taken", row, self.lookup)
        assert res["passed"] is False
        assert res["status"] == "violation"

    def test_rule_b_negative_preapproval_closed_incomplete(self):
        # Preapproval request reported as closed for incompleteness (action 5) - impermissible!
        row = {"action_taken": 5, "denial_reason-1": 10, "preapproval": 1}
        res = evaluate_row(self.rule_b_parsed, "action_taken", row, self.lookup)
        assert res["passed"] is False
        assert res["status"] == "violation"


class TestHMDAEndToEndPipeline:
    """Verifies full vertical slice pipeline on evaluation and authentic datasets."""

    def test_hmda_pipeline_controlled_1000_sample(self):
        res = run_offline_compliance_pipeline(
            policy_pdf_path=HMDA_PDF,
            dataset_csv_path=HMDA_EVAL_CSV,
            ml_threshold=0.25,
            enable_ml=True,
            force_offline_rules=True
        )

        metrics = res["compliance_metrics"]
        assert metrics["total_rows"] == 1000
        assert metrics["violations"] == 10
        assert metrics["compliance_rate"] == 99.0

        # Verify ground truth concordance
        gt_df = pd.read_csv(HMDA_GT_CSV)
        expected_inconsistent_indices = set(gt_df[gt_df["has_inconsistency"]]["row_index"])

        actual_violation_indices = set()
        for r_res in res["rule_results"]:
            for v in r_res.get("violations", []):
                actual_violation_indices.add(v["row_index"])

        assert actual_violation_indices == expected_inconsistent_indices
        assert len(actual_violation_indices) == 10

    def test_hmda_pipeline_authentic_dataset_zero_violations(self):
        assert HMDA_FULL_CSV.exists()
        res = run_offline_compliance_pipeline(
            policy_pdf_path=HMDA_PDF,
            dataset_csv_path=HMDA_FULL_CSV,
            ml_threshold=0.25,
            enable_ml=True,
            force_offline_rules=True
        )

        metrics = res["compliance_metrics"]
        assert metrics["total_rows"] == 18900
        # In the authentic dataset, there are zero reporting inconsistencies
        assert metrics["violations"] == 0


class TestRBIInvariance:
    """Verifies that HMDA integration causes ZERO regression on the RBI baseline."""

    def test_rbi_microfinance_pipeline_invariance(self):
        res = run_offline_compliance_pipeline(
            policy_pdf_path=RBI_PDF,
            dataset_csv_path=RBI_CSV,
            ml_threshold=0.25,
            enable_ml=True,
            force_offline_rules=True
        )

        metrics = res["compliance_metrics"]
        assert metrics["total_rows"] == 1000
        assert metrics["violations"] == 320
        assert metrics["compliance_rate"] == 65.0
        assert len(res["violations"]) == 430
