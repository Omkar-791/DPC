"""
test_fdic_compliance.py
-------------------------
Comprehensive test suite for Stage 7D: FDIC Capital Adequacy Compliance under 12 CFR Part 324.

Verifies:
  1. Authentic FDIC Call Report dataset integrity and MDRM dictionary.
  2. Frozen Random Forest schema-matching behavior:
     - 100% abstention on raw alphanumeric MDRM codes.
     - Successful mapping on descriptive regulatory headers.
  3. Policy parsing and rule extraction from FDIC 12 CFR Part 324 policy documents.
  4. Framework branching between Standard Basel III (cblr_election_flag == 0) and
     Community Bank Leverage Ratio (CBLR) framework (cblr_election_flag == 1).
  5. Supervisory agency isolation (FDIC vs OCC / Federal Reserve).
  6. Unestablished framework handling (unable_to_assess for missing CBLR election).
  7. End-to-end compliance pipeline execution matching ground-truth outcomes.
  8. Model freeze invariant on schema_matching_random_forest.joblib.
"""

import hashlib
import json
from pathlib import Path
import pytest
import pandas as pd

from app.services.compliance_pipeline_runner import run_offline_compliance_pipeline
from app.services.pdf_extractor import extract_text_from_pdf
from app.services.clause_segmenter import segment_clauses
from app.services.llm_extractor import extract_clause_results, extract_rules_from_clauses
from app.services.rule_adapter import rule_dicts_to_strings
from app.schema_mapper.mapping_engine import map_fields
from app.rule_engine.row_evaluator import evaluate_row
from app.rule_engine.rule_parser import parse_rule


FROZEN_RF_PATH = Path("data/dpc_adaptation/schema_matching_random_forest.joblib")
EXPECTED_RF_SHA256 = "8efd5c21ae17353ff7245615be9bf76f977f3bde0448cf19db09505ce54c7598"

DATA_DIR = Path("data/fdic")
ORIGINAL_DATA_DIR = DATA_DIR / "original"
DATASET_DIR = DATA_DIR / "dataset"
MDRM_DICT_PATH = DATA_DIR / "mdrm_dictionary.json"

POLICY_PDF = DATA_DIR / "fdic_part_324_capital_policy.pdf"
POLICY_TXT = DATA_DIR / "fdic_part_324_capital_policy.txt"
EVAL_CSV = DATASET_DIR / "fdic_capital_eval_1000.csv"
GROUND_TRUTH_CSV = DATASET_DIR / "fdic_capital_eval_1000_ground_truth.csv"


class TestFDICDatasetAndMDRM:
    """Verifies Call Report dataset files, MDRM dictionary, and ground-truth balance."""

    def test_raw_fdic_call_report_data_exists(self):
        """Verifies raw Q3 2024 Call Report JSON and CSV files exist and are populated."""
        raw_json = ORIGINAL_DATA_DIR / "fdic_call_report_q3_2024_raw.json"
        raw_csv = ORIGINAL_DATA_DIR / "fdic_call_report_q3_2024_raw.csv"

        assert raw_json.exists(), f"Missing {raw_json}"
        assert raw_csv.exists(), f"Missing {raw_csv}"
        assert raw_json.stat().st_size > 1_000_000, "Raw JSON unexpectedly small"
        assert raw_csv.stat().st_size > 500_000, "Raw CSV unexpectedly small"

        df_raw = pd.read_csv(raw_csv)
        assert len(df_raw) == 4589, f"Expected 4,589 institutions in Q3 2024 Call Report, got {len(df_raw)}"

    def test_mdrm_dictionary_structure_and_completeness(self):
        """Verifies MDRM dictionary defines all 6 critical Schedule RC-R capital items."""
        assert MDRM_DICT_PATH.exists(), f"Missing {MDRM_DICT_PATH}"
        with open(MDRM_DICT_PATH, "r", encoding="utf-8") as f:
            mdrm_dict = json.load(f)

        required_codes = ["RCON7204", "RCONP793", "RCON7206", "RCON7205", "RCONP858", "REGAGNT"]
        for code in required_codes:
            assert code in mdrm_dict, f"MDRM dictionary missing critical code {code}"
            entry = mdrm_dict[code]
            assert "descriptive_name" in entry, f"Missing descriptive_name in {code}"
            assert "definition" in entry, f"Missing definition in {code}"

        assert mdrm_dict["RCON7204"]["statutory_minimum_pct"] == 4.0
        assert mdrm_dict["RCONP793"]["statutory_minimum_pct"] == 4.5
        assert mdrm_dict["RCON7206"]["statutory_minimum_pct"] == 6.0
        assert mdrm_dict["RCON7205"]["statutory_minimum_pct"] == 8.0
        assert mdrm_dict["RCONP858"]["statutory_minimum_pct"] == 9.0
        assert mdrm_dict["RCONP858"]["grace_period_minimum_pct"] == 8.0

    def test_eval_1000_composition_and_ground_truth(self):
        """Verifies 1000-institution evaluation dataset and verified ground-truth distribution."""
        assert EVAL_CSV.exists(), f"Missing {EVAL_CSV}"
        assert GROUND_TRUTH_CSV.exists(), f"Missing {GROUND_TRUTH_CSV}"

        df = pd.read_csv(EVAL_CSV)
        gt = pd.read_csv(GROUND_TRUTH_CSV)

        assert len(df) == 1000, f"Expected 1000 institutions, got {len(df)}"
        assert len(gt) == 1000, f"Expected 1000 ground truth rows, got {len(gt)}"

        gt_counts = gt["ground_truth_status"].value_counts().to_dict()
        assert gt_counts.get("compliant", 0) == 895, f"Expected 895 compliant, got {gt_counts}"
        assert gt_counts.get("out_of_supervisory_scope", 0) == 94, f"Expected 94 out of scope, got {gt_counts}"
        assert gt_counts.get("unable_to_assess", 0) == 6, f"Expected 6 unable to assess, got {gt_counts}"
        assert gt_counts.get("potential_shortfall_candidate", 0) == 5, f"Expected 5 potential shortfall candidates, got {gt_counts}"
        assert gt_counts.get("confirmed_violation", 0) == 0, f"Expected 0 confirmed violations, got {gt_counts}"


class TestFDICSchemaMatchingAndAbstention:
    """Verifies frozen Random Forest abstention on raw MDRM codes vs successful mapping on descriptive headers."""

    def test_raw_mdrm_codes_100pct_abstention(self):
        """Verifies frozen RF model abstains (conf < 0.25) when presented with raw MDRM codes."""
        mdrm_columns = [
            "IDRSSD", "CERT", "NAME", "REGAGNT",
            "RCONP858", "RCON7204", "RCONP793", "RCON7206", "RCON7205", "RCON2170"
        ]
        rule_fields = [
            "common_equity_tier_1_capital_ratio",
            "tier_1_capital_ratio",
            "total_capital_ratio",
            "tier_1_leverage_ratio",
            "cblr_election_flag",
            "primary_regulator",
        ]

        mappings = map_fields(
            dataset_columns=mdrm_columns,
            rule_fields=rule_fields,
            ml_threshold=0.25,
            enable_ml=True,
            include_debug=True,
        )

        for m in mappings:
            # All regulatory fields must be unmapped because raw alphanumeric codes have zero semantic match
            assert m["mapped_column"] is None or m["confidence"] < 0.25, (
                f"Expected abstention on raw MDRM for '{m['rule_field']}', but got mapped '{m['mapped_column']}' "
                f"with confidence {m['confidence']}"
            )

    def test_descriptive_headers_successful_mapping(self):
        """Verifies standard descriptive column headers map with high confidence."""
        descriptive_columns = [
            "institution_rssd_id", "fdic_certificate_number", "institution_name",
            "primary_regulator", "cblr_election_flag", "tier_1_leverage_ratio",
            "common_equity_tier_1_capital_ratio", "tier_1_capital_ratio",
            "total_capital_ratio", "total_assets"
        ]
        rule_fields = [
            "common_equity_tier_1_capital_ratio",
            "tier_1_capital_ratio",
            "total_capital_ratio",
            "tier_1_leverage_ratio",
            "cblr_election_flag",
            "primary_regulator",
        ]

        mappings = map_fields(
            dataset_columns=descriptive_columns,
            rule_fields=rule_fields,
            ml_threshold=0.25,
            enable_ml=True,
            include_debug=True,
        )

        for m in mappings:
            assert m["mapped_column"] == m["rule_field"], f"Expected exact match for {m['rule_field']}"
            assert m["confidence"] == 1.0, f"Expected confidence 1.0 for exact match of {m['rule_field']}"


class TestFDICPolicyExtraction:
    """Verifies clause segmentation and rule extraction from 12 CFR Part 324 documents."""

    def test_fdic_policy_pdf_extraction(self):
        """Verifies PDF extraction and clause segmentation on FDIC policy PDF."""
        assert POLICY_PDF.exists(), f"Missing {POLICY_PDF}"
        raw_text = extract_text_from_pdf(str(POLICY_PDF))
        assert len(raw_text) > 1000, "Extracted PDF text is too short"
        assert "12 CFR PART 324" in raw_text

        clauses = segment_clauses(raw_text)
        assert len(clauses) >= 15, f"Expected >= 15 clauses, got {len(clauses)}"

    def test_fdic_rule_extraction_counts_and_structure(self):
        """Verifies 5 actionable rules are extracted and Capital Conservation Buffer is unsupported."""
        raw_text = extract_text_from_pdf(str(POLICY_PDF))
        clauses = segment_clauses(raw_text)

        clause_results = extract_clause_results(clauses, force_offline=True)
        extracted_rules = extract_rules_from_clauses(clauses, force_offline=True)

        assert len(extracted_rules) == 5, f"Expected exactly 5 extracted rules, got {len(extracted_rules)}"

        rule_sections = [r.get("section") for r in extracted_rules]
        assert "324.10(a)(1)" in rule_sections
        assert "324.10(a)(2)" in rule_sections
        assert "324.10(a)(3)" in rule_sections
        assert "324.10(a)(4)" in rule_sections
        assert "324.12" in rule_sections

        # Verify 324.11 Capital Conservation Buffer is marked unsupported
        buffer_results = [r for r in clause_results if "324.11" in str(r.get("rule_id", "")) or "buffer" in str(r.get("source_clause", "")).lower()]
        assert len(buffer_results) > 0, "Expected 324.11 in clause results"
        assert buffer_results[0]["status"] == "unsupported"
        assert "Capital Conservation Buffer" in buffer_results[0]["failure_reason"]

        executable_rules = rule_dicts_to_strings(extracted_rules)
        assert len(executable_rules) == 5
        assert "cblr_election_flag == 1 -> tier_1_leverage_ratio >= 9.0" in executable_rules


class TestFDICRowEvaluationAndBranching:
    """Verifies row evaluation across Standard Basel III, CBLR, supervisory scope, and unassessed records."""

    def test_standard_basel_iii_compliant_evaluation(self):
        """Verifies FDIC bank electing Standard framework meeting all minimums is compliant."""
        row = {
            "primary_regulator": "FDIC",
            "cblr_election_flag": 0,
            "common_equity_tier_1_capital_ratio": 12.5,
            "tier_1_capital_ratio": 12.5,
            "total_capital_ratio": 14.0,
            "tier_1_leverage_ratio": 10.5,
        }
        rule_cblr = parse_rule("cblr_election_flag == 1 -> tier_1_leverage_ratio >= 9.0")
        rule_cet1 = parse_rule("cblr_election_flag == 0 -> common_equity_tier_1_capital_ratio >= 4.5")
        rule_lev = parse_rule("cblr_election_flag == 0 -> tier_1_leverage_ratio >= 4.0")

        # CBLR rule should not trigger for standard bank
        res_cblr = evaluate_row(rule_cblr, "tier_1_leverage_ratio", row)
        assert res_cblr["status"] == "compliant"

        # Standard rules should trigger and pass
        res_cet1 = evaluate_row(rule_cet1, "common_equity_tier_1_capital_ratio", row)
        assert res_cet1["status"] == "compliant"

        res_lev = evaluate_row(rule_lev, "tier_1_leverage_ratio", row)
        assert res_lev["status"] == "compliant"

    def test_standard_basel_iii_violation_evaluation(self):
        """Verifies FDIC standard bank failing CET1 minimum is flagged as violation."""
        row = {
            "primary_regulator": "FDIC",
            "cblr_election_flag": 0,
            "common_equity_tier_1_capital_ratio": 3.8,  # Below 4.5%
            "tier_1_capital_ratio": 6.5,
            "total_capital_ratio": 8.5,
            "tier_1_leverage_ratio": 4.5,
        }
        rule_cet1 = parse_rule("cblr_election_flag == 0 -> common_equity_tier_1_capital_ratio >= 4.5")
        res = evaluate_row(rule_cet1, "common_equity_tier_1_capital_ratio", row)
        assert res["status"] == "violation"
        assert res["passed"] is False

    def test_cblr_compliant_evaluation(self):
        """Verifies CBLR bank (>= 9.0%) is compliant and risk-weighted ratios are not flagged."""
        row = {
            "primary_regulator": "FDIC",
            "cblr_election_flag": 1,
            "tier_1_leverage_ratio": 11.2,
            "common_equity_tier_1_capital_ratio": None,  # Not calculated by law
            "tier_1_capital_ratio": 0.0,
            "total_capital_ratio": None,
        }
        rule_cblr = parse_rule("cblr_election_flag == 1 -> tier_1_leverage_ratio >= 9.0")
        rule_cet1 = parse_rule("cblr_election_flag == 0 -> common_equity_tier_1_capital_ratio >= 4.5")

        res_cblr = evaluate_row(rule_cblr, "tier_1_leverage_ratio", row)
        assert res_cblr["status"] == "compliant"

        # Standard rule condition (cblr_election_flag == 0) is not met, so CBLR bank is NOT flagged
        res_cet1 = evaluate_row(rule_cet1, "common_equity_tier_1_capital_ratio", row)
        assert res_cet1["status"] == "compliant"

    def test_cblr_shortfall_violation_evaluation(self):
        """Verifies CBLR bank (< 9.0%) is flagged as violation."""
        row = {
            "primary_regulator": "FDIC",
            "cblr_election_flag": 1,
            "tier_1_leverage_ratio": 8.81,  # Shortfall under 12 CFR § 324.12
        }
        rule_cblr = parse_rule("cblr_election_flag == 1 -> tier_1_leverage_ratio >= 9.0")
        res = evaluate_row(rule_cblr, "tier_1_leverage_ratio", row)
        assert res["status"] == "violation"
        assert res["passed"] is False

    def test_supervisory_scope_filtering(self):
        """Verifies OCC-supervised and Fed-supervised banks are recognized as out of scope."""
        row_occ = {
            "primary_regulator": "OCC",
            "cblr_election_flag": 0,
            "common_equity_tier_1_capital_ratio": 0.0,  # Trust bank with 0 CET1
            "tier_1_leverage_ratio": 18.2,
        }
        rule_cet1 = parse_rule("cblr_election_flag == 0 -> common_equity_tier_1_capital_ratio >= 4.5")
        res = evaluate_row(rule_cet1, "common_equity_tier_1_capital_ratio", row_occ)
        assert res["status"] == "compliant"
        assert res["scope"] == "out_of_supervisory_scope"

    def test_framework_unestablished_unable_to_assess(self):
        """Verifies records with NaN cblr_election_flag return unable_to_assess."""
        row_nan = {
            "primary_regulator": "FDIC",
            "cblr_election_flag": None,
            "tier_1_leverage_ratio": 10.5,
        }
        rule_cblr = parse_rule("cblr_election_flag == 1 -> tier_1_leverage_ratio >= 9.0")
        res = evaluate_row(rule_cblr, "tier_1_leverage_ratio", row_nan)
        assert res["status"] == "unable_to_assess"
        assert res["passed"] is False


class TestFDICEndToEndPipeline:
    """Verifies end-to-end execution of the compliance pipeline against the evaluation slice."""

    def test_fdic_e2e_pipeline_execution(self):
        """Executes complete pipeline on 1000-institution dataset and validates metrics."""
        result = run_offline_compliance_pipeline(
            policy_pdf_path=str(POLICY_PDF),
            dataset_csv_path=str(EVAL_CSV),
            ml_threshold=0.25,
        )

        assert result["policy_type"] == "fdic_capital"
        assert result["clause_count"] >= 15
        assert len(result["extracted_rules"]) == 5

        metrics = result["compliance_metrics"]
        assert metrics["total_rows"] == 1000
        assert metrics["confirmed_violations"] == 0
        assert metrics["potential_shortfall_candidates"] == 5
        assert metrics["unable_to_assess"] == 6
        assert metrics["fully_compliant_rows"] == 895

        # Verify FDIC capital distribution breakdown
        fdic_dist = result.get("fdic_capital_distribution")
        assert fdic_dist is not None
        assert fdic_dist["total_institutions_screened"] == 1000
        assert fdic_dist["fdic_supervised_institutions"] == 906
        assert fdic_dist["fully_compliant_institutions"] == 895
        assert fdic_dist["standard_basel_iii_compliant"] == 550
        assert fdic_dist["cblr_framework_compliant"] == 345
        assert fdic_dist["confirmed_rule_violations"] == 0
        assert fdic_dist["potential_cblr_shortfall_candidates"] == 5
        assert fdic_dist["verified_grace_period_institutions"] == 0
        assert fdic_dist["unassessed_framework_institutions"] == 6
        assert fdic_dist["out_of_supervisory_scope_institutions"] == 94
        assert fdic_dist["historical_data_available"] is False

        # Verify explanations reference 12 CFR § 324.12 and explicit non-violation classification
        violations = result["violations"]
        assert len(violations) == 5
        for v in violations:
            explanation = v.get("explanation", "")
            assert "12 CFR § 324.12" in explanation
            assert "potential capital shortfall candidate" in explanation
            assert "not a confirmed violation" in explanation
            assert v.get("classification") == "potential_shortfall_candidate"
            assert v.get("is_confirmed_violation") is False


class TestFDICGracePeriodAndShortfallInvestigation:
    """Investigates each of the five CBLR shortfall institutions under 12 CFR § 324.12."""

    def test_five_shortfall_institutions_election_and_ratio_bounds(self):
        """Verifies that all 5 institutions elected CBLR and report leverage between 8% and 9%."""
        df_raw = pd.read_csv(ORIGINAL_DATA_DIR / "fdic_call_report_q3_2024_raw.csv")
        shortfall_certs = [10872, 11734, 13195, 13819, 15270]
        sub = df_raw[df_raw["CERT"].isin(shortfall_certs)]
        assert len(sub) == 5, f"Expected 5 shortfall institutions, found {len(sub)}"

        for _, row in sub.iterrows():
            cert = row["CERT"]
            name = row["NAME"]
            cblr_ind = row["CBLRIND"]
            lev = row["RBC1AAJ"]
            reg = row["REGAGNT"]

            # 1. Verify actual CBLR election
            assert cblr_ind == 1.0, f"Institution {name} (Cert {cert}) did not elect CBLR: CBLRIND={cblr_ind}"
            # 2. Verify FDIC primary regulatory supervision
            assert reg == "FDIC", f"Institution {name} (Cert {cert}) is not supervised by FDIC: REGAGNT={reg}"
            # 3. Verify leverage ratio is strictly between 8.0% and 9.0% (historical grace-period zone)
            assert 8.0 < lev < 9.0, f"Institution {name} (Cert {cert}) leverage {lev}% outside 8.0%-9.0% range"
            # 4. Verify risk-weighted ratios are omitted/zero as permitted under § 324.12(b)
            assert row["IDT1CER"] == 0.0 or pd.isna(row["IDT1CER"])
            assert row["IDT1RWAJR"] == 0.0 or pd.isna(row["IDT1RWAJR"])
            assert row["RBCRWAJ"] == 0.0 or pd.isna(row["RBCRWAJ"])

    def test_historical_quarterly_data_absent_in_single_quarter_slice(self):
        """Verifies that prior-quarter data is unavailable in the single-quarter dataset."""
        df_eval = pd.read_csv(EVAL_CSV)
        # Verify columns do not include prior-quarter filing history
        assert "prior_quarter_cblr_status" not in df_eval.columns
        assert "q2_2024_leverage_ratio" not in df_eval.columns
        # Proves single-quarter cross-sectional evaluation cannot confirm grace-period compliance


class TestFDICHistoricalRegulatoryRegime:
    """Verifies that the experiment applies Q3 2024 rules and documents 2026 amendments."""

    def test_q3_2024_historical_cblr_parameters(self):
        """Verifies evaluation parameters correspond strictly to Q3 2024 regulations."""
        with open(MDRM_DICT_PATH, "r", encoding="utf-8") as f:
            mdrm_dict = json.load(f)

        assert mdrm_dict["RCONP858"]["statutory_minimum_pct"] == 9.0
        assert mdrm_dict["RCONP858"]["grace_period_minimum_pct"] == 8.0

    def test_july_2026_amendment_documented_and_non_retroactive(self):
        """Verifies pipeline output includes note on July 1, 2026 amendment and non-retroactivity."""
        result = run_offline_compliance_pipeline(
            policy_pdf_path=str(POLICY_PDF),
            dataset_csv_path=str(EVAL_CSV),
            ml_threshold=0.25,
        )
        fdic_dist = result.get("fdic_capital_distribution", {})
        note = fdic_dist.get("subsequent_2026_amendment_note", "")
        assert "July 1, 2026" in note
        assert "8.0%" in note
        assert "four quarters" in note
        assert "not apply retroactively" in note


class TestFDICDatasetProvenance:
    """Verifies dataset origin from FDIC BankFind API and nature of ground truth."""

    def test_dataset_provenance_and_non_synthetic_records(self):
        """Verifies evaluation records are authentic bank filings derived from FDIC BankFind API."""
        df_raw = pd.read_csv(ORIGINAL_DATA_DIR / "fdic_call_report_q3_2024_raw.csv")
        df_eval = pd.read_csv(EVAL_CSV)

        # 1,000 evaluation rows must be authentic records matching raw Call Report records by CERT
        eval_certs = set(df_eval["fdic_certificate_number"].dropna().astype(int))
        raw_certs = set(df_raw["CERT"].dropna().astype(int))
        assert eval_certs.issubset(raw_certs), "Evaluation certificates not found in raw Call Report download"

        # Verify ground truth was generated as a deterministic rule oracle, not independent enforcement actions
        gt = pd.read_csv(GROUND_TRUTH_CSV)
        assert len(gt) == 1000
        assert set(gt["ground_truth_status"].unique()).issubset({
            "compliant", "out_of_supervisory_scope", "unable_to_assess", "potential_shortfall_candidate"
        })


class TestFDICFrozenModelInvariant:
    """Verifies the Random Forest artifact was not modified or retrained."""

    def test_frozen_rf_hash_preserved(self):
        """Asserts SHA-256 of schema_matching_random_forest.joblib matches the frozen hash."""
        assert FROZEN_RF_PATH.exists(), f"Missing {FROZEN_RF_PATH}"
        data = FROZEN_RF_PATH.read_bytes()
        actual_hash = hashlib.sha256(data).hexdigest()
        assert actual_hash == EXPECTED_RF_SHA256, (
            f"Frozen model artifact modified! Expected {EXPECTED_RF_SHA256}, got {actual_hash}"
        )
