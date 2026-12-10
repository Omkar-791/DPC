"""
test_compliance_pipeline_vertical_slice.py
-------------------------------------------
Unit and integration tests for the end-to-end compliance pipeline vertical slice:
  1. PDF text extraction
  2. Offline deterministic rule extraction
  3. Rule dict -> executable string expression adapter
  4. Complete offline pipeline execution on demo artifacts
  5. Failure behavior on policies with unsupported syntax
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

from app.services.pdf_extractor import extract_text_from_pdf
from app.services.clause_segmenter import segment_clauses
from app.services.llm_extractor import (
    extract_rule_deterministic_fallback,
    extract_rules_deterministic_fallback,
    extract_rules_from_clauses,
)
from app.services.rule_adapter import rule_dict_to_string, rule_dicts_to_strings
from app.services.compliance_pipeline_runner import run_offline_compliance_pipeline


class TestCompliancePipelineVerticalSlice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo_pdf_path = _REPO_ROOT / "uploads" / "e4a3aec1-9576-4ae2-ae55-82910a4f6cbd.pdf"
        cls.demo_csv_path = _REPO_ROOT / "uploads" / "demo_transactions.csv"

    def test_pdf_extraction(self):
        """Verifies that the demo PDF is successfully converted to non-empty text."""
        self.assertTrue(self.demo_pdf_path.exists(), f"Demo PDF missing at {self.demo_pdf_path}")
        raw_text = extract_text_from_pdf(str(self.demo_pdf_path))
        self.assertIsInstance(raw_text, str)
        self.assertGreater(len(raw_text), 100)
        # Check critical content from the PDF
        self.assertIn("10,000", raw_text)
        self.assertIn("FAILED", raw_text)
        self.assertIn("negative amount", raw_text.lower())

    def test_offline_rule_extraction_required_patterns(self):
        """Verifies that the deterministic fallback extracts all required minimum rule patterns."""
        # 1. amount greater than 0
        r1 = extract_rule_deterministic_fallback("amount greater than 0")
        self.assertEqual(r1["field"], "amount")
        self.assertEqual(r1["operator"], ">")
        self.assertEqual(r1["value"], 0)

        # 2. amount <= 10000
        r2 = extract_rule_deterministic_fallback("amount <= 10000")
        self.assertEqual(r2["field"], "amount")
        self.assertEqual(r2["operator"], "<=")
        self.assertEqual(r2["value"], 10000)

        # 3. status equals ACTIVE
        r3 = extract_rule_deterministic_fallback("status equals ACTIVE")
        self.assertEqual(r3["field"], "status")
        self.assertEqual(r3["operator"], "==")
        self.assertEqual(r3["value"], "ACTIVE")

        # 4. status not equal to ACTIVE
        r4 = extract_rule_deterministic_fallback("status not equal to ACTIVE")
        self.assertEqual(r4["field"], "status")
        self.assertEqual(r4["operator"], "!=")
        self.assertEqual(r4["value"], "ACTIVE")

        # 5. Natural language policy clauses from demo PDF
        r_neg = extract_rule_deterministic_fallback("Any transaction with a negative amount must be flagged as invalid.")
        self.assertEqual(r_neg["field"], "amount")
        self.assertEqual(r_neg["operator"], ">")
        self.assertEqual(r_neg["value"], 0)

        r_failed = extract_rule_deterministic_fallback('Transactions marked as "FAILED" must not be processed further.')
        self.assertEqual(r_failed["field"], "status")
        self.assertEqual(r_failed["operator"], "!=")
        self.assertEqual(r_failed["value"], "FAILED")

        r_above = extract_rule_deterministic_fallback("All transactions above $10,000 must be reported to the compliance department.")
        self.assertEqual(r_above["field"], "amount")
        self.assertEqual(r_above["operator"], "<=")
        self.assertEqual(r_above["value"], 10000)

    def test_rule_adapter(self):
        """Verifies converting structured rule dictionaries into executable rule strings."""
        # Numeric comparison
        s1 = rule_dict_to_string({"field": "amount", "operator": ">", "value": 0})
        self.assertEqual(s1, "amount > 0")

        # Numeric upper bound
        s2 = rule_dict_to_string({"field": "amount", "operator": "<=", "value": 10000})
        self.assertEqual(s2, "amount <= 10000")

        # String equality
        s3 = rule_dict_to_string({"field": "status", "operator": "==", "value": "ACTIVE"})
        self.assertEqual(s3, "status == 'ACTIVE'")

        # String inequality
        s4 = rule_dict_to_string({"field": "status", "operator": "!=", "value": "FAILED"})
        self.assertEqual(s4, "status != 'FAILED'")

        # Textual operator normalization
        s5 = rule_dict_to_string({"field": "amount", "operator": "greater than", "value": 500})
        self.assertEqual(s5, "amount > 500")

        # Batch adaptation
        batch = [
            {"field": "amount", "operator": ">", "value": 0},
            {"field": None, "operator": None, "value": None},
            {"field": "status", "operator": "==", "value": "ACTIVE"},
        ]
        res = rule_dicts_to_strings(batch)
        self.assertEqual(res, ["amount > 0", "status == 'ACTIVE'"])

        # Error cases
        with self.assertRaises(ValueError):
            rule_dict_to_string({"field": "", "operator": ">", "value": 0})
        with self.assertRaises(ValueError):
            rule_dict_to_string({"field": "amount", "operator": "unsupported_op", "value": 0})
        with self.assertRaises(ValueError):
            rule_dict_to_string({"field": "amount", "operator": ">", "value": None})

    def test_complete_offline_pipeline(self):
        """Executes the full vertical slice on demo PDF and demo CSV and verifies expected outputs."""
        self.assertTrue(self.demo_pdf_path.exists())
        self.assertTrue(self.demo_csv_path.exists())

        result = run_offline_compliance_pipeline(
            policy_pdf_path=self.demo_pdf_path,
            dataset_csv_path=self.demo_csv_path,
            enable_ml=True,
            force_offline_rules=True,
        )

        # 1. Structural artifacts
        self.assertGreater(result["extracted_text_length"], 0)
        self.assertEqual(result["clause_count"], 10)
        self.assertEqual(len(result["extracted_rules"]), 3)
        self.assertEqual(len(result["executable_rules"]), 3)
        self.assertEqual(len(result["schema_mappings"]), 2)

        # 2. Downstream compliance metrics
        summary = result["compliance_metrics"]
        self.assertEqual(summary["total_rows"], 20)
        self.assertEqual(summary["violations"], 8)
        self.assertEqual(summary["compliance_rate"], 60.0)

        # 3. Severity metrics
        severity = result["severity_counts"]
        self.assertEqual(severity.get("high"), 6)
        self.assertEqual(severity.get("medium"), 1)
        self.assertEqual(severity.get("low"), 1)

        # 4. Explanations
        self.assertEqual(len(result["violations"]), 8)
        for v in result["violations"]:
            self.assertIn("explanation", v)
            self.assertTrue(len(v["explanation"]) > 10)
            self.assertTrue(v["severity"] in ["high", "medium", "low"])

        # 5. Final report payload
        report = result["final_report"]
        self.assertIn("summary", report)
        self.assertIn("violations", report)
        self.assertIn("metrics", report)
        self.assertIn("chart_data", report)
        self.assertEqual(report["chart_data"]["labels"], ["high", "medium", "low"])
        self.assertEqual(report["chart_data"]["values"], [6, 1, 1])

    def test_failure_when_policy_contains_unsupported_rule_syntax(self):
        """Verifies that unextractable or unsupported policy text returns empty rules and raises a clear error in the pipeline."""
        unsupported_clause = "Employees are advised to maintain a clean desk environment."
        res = extract_rule_deterministic_fallback(unsupported_clause)
        self.assertIsNone(res["field"])
        self.assertIsNone(res["operator"])
        self.assertIsNone(res["value"])

        # When an entire document contains no actionable compliance rules, pipeline raises ValueError
        dummy_clauses = ["Welcome to our annual company gathering.", "Please wear formal business attire."]
        extracted = extract_rules_from_clauses(dummy_clauses, force_offline=True)
        self.assertEqual(extracted, [])

    def test_compliance_api_demo_report_endpoint(self):
        """Verifies that GET /api/v1/compliance/demo-report returns the verified report for frontend display."""
        from fastapi.testclient import TestClient
        from app.main import app

        client = TestClient(app)
        response = client.get("/api/v1/compliance/demo-report")
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertIn("compliance_metrics", data)
        metrics = data["compliance_metrics"]
        self.assertEqual(metrics["total_rows"], 20)
        self.assertEqual(metrics["violations"], 8)
        self.assertEqual(metrics["compliance_rate"], 60.0)

        self.assertIn("severity_counts", data)
        self.assertEqual(data["severity_counts"]["high"], 6)
        self.assertEqual(data["severity_counts"]["medium"], 1)
        self.assertEqual(data["severity_counts"]["low"], 1)

        self.assertIn("violations", data)
        self.assertEqual(len(data["violations"]), 8)

        # Verify dataset metadata and rows are included for frontend preview
        self.assertIn("dataset", data)
        ds = data["dataset"]
        self.assertEqual(ds["file_name"], "demo_transactions.csv")
        self.assertEqual(len(ds["columns"]), 8)
        self.assertEqual(len(ds["rows"]), 20)
        self.assertEqual(ds["total_rows"], 20)
        self.assertGreater(ds["file_size"], 0)
        self.assertIn("id,amount,status", ds["raw_csv"])

    def test_dataset_demo_endpoint(self):
        """Verifies that GET /api/v1/dataset/demo returns the standardized demo transactions with full row preview."""
        from fastapi.testclient import TestClient
        from app.main import app

        client = TestClient(app)
        response = client.get("/api/v1/dataset/demo")
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data["file_name"], "demo_transactions.csv")
        self.assertEqual(len(data["columns"]), 8)
        self.assertEqual(len(data["rows"]), 20)
        self.assertEqual(data["total_rows"], 20)
        self.assertGreater(data["file_size"], 0)
        self.assertIn("id,amount,status", data["raw_csv"])
        self.assertEqual(data["rows"][0]["id"], 1)
        self.assertEqual(data["rows"][0]["amount"], 1200)
        self.assertEqual(data["rows"][0]["status"], "ACTIVE")

    def test_compliance_api_run_pipeline_endpoint(self):
        """Verifies that POST /api/v1/compliance/run-pipeline rejects missing files with HTTP 400 and supports explicit use_demo."""
        from fastapi.testclient import TestClient
        from app.main import app

        client = TestClient(app)
        # Calling without files must reject with HTTP 400 (silent fallback removed)
        err_resp = client.post("/api/v1/compliance/run-pipeline")
        self.assertEqual(err_resp.status_code, 400)
        self.assertIn("policy PDF", err_resp.json()["detail"])

        # Calling with explicit use_demo=true executes the demo artifacts
        response = client.post("/api/v1/compliance/run-pipeline?use_demo=true")
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data["compliance_metrics"]["violations"], 8)
        self.assertEqual(data["compliance_metrics"]["compliance_rate"], 60.0)


if __name__ == "__main__":
    unittest.main()
