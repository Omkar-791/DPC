"""
test_compliance_json_serialization.py
-------------------------------------
Regression test suite for compliance API JSON serialization and data normalization.

Verifies:
  1. Normal RBI compliance pipeline response normalization.
  2. Dataset with missing values correctly converts to JSON null.
  3. NumPy scalar values (int, float, bool, ndarray) correctly convert to native Python types.
  4. Positive and negative infinity are converted to None (JSON null).
  5. Preservation of zero (0, 0.0) and boolean False values.
  6. Successful strict RFC 8259 JSON serialization (allow_nan=False).
  7. Live FastAPI TestClient invocation of POST /api/v1/compliance/run-pipeline with RBI files.
"""

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure backend directory is on sys.path
_CURRENT_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _CURRENT_DIR.parent
_REPO_ROOT = _BACKEND_DIR.parent
for p in [str(_BACKEND_DIR), str(_REPO_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.utils.json_utils import normalize_for_json
from app.services.compliance_pipeline_runner import run_offline_compliance_pipeline
from fastapi.testclient import TestClient
from app.main import app


class TestComplianceJsonSerialization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.rbi_pdf_path = _REPO_ROOT / "data" / "rbi_microfinance" / "RBI_Microfinance_Directions_Selected_Clauses.pdf"
        cls.rbi_csv_path = _REPO_ROOT / "data" / "rbi_microfinance" / "dataset" / "rbi_microfinance_loans.csv"

    def test_01_numpy_scalar_normalization(self):
        """Verifies that NumPy scalars are converted to standard Python types."""
        payload = {
            "np_int32": np.int32(42),
            "np_int64": np.int64(100),
            "np_float32": np.float32(3.14),
            "np_float64": np.float64(2.718),
            "np_bool_true": np.bool_(True),
            "np_bool_false": np.bool_(False),
            "np_array": np.array([1, 2, 3]),
        }
        res = normalize_for_json(payload)
        
        self.assertIsInstance(res["np_int32"], int)
        self.assertNotIsInstance(res["np_int32"], np.integer)
        self.assertEqual(res["np_int32"], 42)

        self.assertIsInstance(res["np_int64"], int)
        self.assertEqual(res["np_int64"], 100)

        self.assertIsInstance(res["np_float32"], float)
        self.assertAlmostEqual(res["np_float32"], 3.14, places=2)

        self.assertIsInstance(res["np_bool_true"], bool)
        self.assertIs(res["np_bool_true"], True)

        self.assertIsInstance(res["np_bool_false"], bool)
        self.assertIs(res["np_bool_false"], False)

        self.assertIsInstance(res["np_array"], list)
        self.assertEqual(res["np_array"], [1, 2, 3])

    def test_02_preservation_of_zero_and_false(self):
        """Verifies that 0, 0.0, and False are preserved and NOT converted to None."""
        payload = {
            "int_zero": 0,
            "float_zero": 0.0,
            "np_int_zero": np.int64(0),
            "np_float_zero": np.float64(0.0),
            "py_false": False,
            "np_false": np.bool_(False),
        }
        res = normalize_for_json(payload)

        self.assertIs(res["int_zero"], 0)
        self.assertEqual(res["float_zero"], 0.0)
        self.assertIs(res["np_int_zero"], 0)
        self.assertEqual(res["np_float_zero"], 0.0)
        
        self.assertIs(res["py_false"], False)
        self.assertIsInstance(res["py_false"], bool)

        self.assertIs(res["np_false"], False)
        self.assertIsInstance(res["np_false"], bool)

    def test_03_missing_values_convert_to_null(self):
        """Verifies that missing numerical values, NaN, and pd.NA convert to None."""
        payload = {
            "py_nan": float("nan"),
            "np_nan": np.nan,
            "pd_na": pd.NA,
            "none_val": None,
            "nested": [float("nan"), np.nan, None, pd.NA],
        }
        res = normalize_for_json(payload)

        self.assertIsNone(res["py_nan"])
        self.assertIsNone(res["np_nan"])
        self.assertIsNone(res["pd_na"])
        self.assertIsNone(res["none_val"])
        self.assertEqual(res["nested"], [None, None, None, None])

    def test_04_infinity_normalization(self):
        """Verifies that positive and negative infinity do not reach JSON serialization."""
        payload = {
            "pos_inf": float("inf"),
            "neg_inf": float("-inf"),
            "np_pos_inf": np.inf,
            "np_neg_inf": -np.inf,
        }
        res = normalize_for_json(payload)

        self.assertIsNone(res["pos_inf"])
        self.assertIsNone(res["neg_inf"])
        self.assertIsNone(res["np_pos_inf"])
        self.assertIsNone(res["np_neg_inf"])

        # Strict JSON serialization must succeed
        dumped = json.dumps(res, allow_nan=False)
        self.assertIn('"pos_inf":null', dumped.replace(" ", ""))

    def test_05_strict_rfc8259_serialization(self):
        """Verifies strict allow_nan=False serialization on mixed structure."""
        mixed = {
            "status": "ok",
            "count": 0,
            "rate": 0.0,
            "is_valid": False,
            "missing": float("nan"),
            "overflow": float("inf"),
            "underflow": float("-inf"),
            "records": [
                {"id": 1, "val": np.int64(10), "flag": np.bool_(True)},
                {"id": 2, "val": np.nan, "flag": np.bool_(False)},
            ],
        }
        normalized = normalize_for_json(mixed)

        # Must NOT raise ValueError with allow_nan=False
        dumped = json.dumps(normalized, ensure_ascii=False, allow_nan=False)
        self.assertIsInstance(dumped, str)

        parsed = json.loads(dumped)
        self.assertEqual(parsed["count"], 0)
        self.assertEqual(parsed["rate"], 0.0)
        self.assertIs(parsed["is_valid"], False)
        self.assertIsNone(parsed["missing"])
        self.assertIsNone(parsed["overflow"])
        self.assertIsNone(parsed["underflow"])
        self.assertEqual(parsed["records"][1]["val"], None)
        self.assertIs(parsed["records"][1]["flag"], False)

    def test_06_rbi_compliance_pipeline_runner_output(self):
        """Verifies that run_offline_compliance_pipeline produces strict JSON-compliant output."""
        res = run_offline_compliance_pipeline(
            policy_pdf_path=self.rbi_pdf_path,
            dataset_csv_path=self.rbi_csv_path,
            enable_ml=True,
            force_offline_rules=True,
        )

        # Must strictly serialize with allow_nan=False
        dumped = json.dumps(res, ensure_ascii=False, allow_nan=False)
        self.assertIsInstance(dumped, str)

        # Verify exact compliance counts
        summary = res["compliance_metrics"]
        final_summary = res["final_report"]["summary"]
        self.assertEqual(summary["total_rows"], 1000)
        self.assertEqual(summary["compliant_rows"], 650)
        self.assertEqual(summary["violations"], 320)
        self.assertEqual(summary["unable_to_assess"], 30)
        self.assertEqual(summary["compliance_rate"], 65.0)

        self.assertEqual(final_summary["compliant_records"], 650)
        self.assertEqual(final_summary["flagged_records"], 320)
        self.assertEqual(final_summary["unable_to_assess_records"], 30)
        self.assertEqual(final_summary["total_violation_instances"], 430)

        # Verify missing dataset row values are None, not nan
        for r_idx in [186, 399, 404, 420, 655]:
            self.assertIsNone(res["dataset"]["rows"][r_idx]["penalty_on_prepayment"])

    def test_07_http_endpoint_run_pipeline(self):
        """Verifies live HTTP POST /api/v1/compliance/run-pipeline with actual RBI files."""
        with open(self.rbi_pdf_path, "rb") as f_pdf:
            pdf_bytes = f_pdf.read()
        with open(self.rbi_csv_path, "rb") as f_csv:
            csv_bytes = f_csv.read()

        response = self.client.post(
            "/api/v1/compliance/run-pipeline",
            files={
                "policy_pdf": ("RBI_Microfinance_Directions_Selected_Clauses.pdf", pdf_bytes, "application/pdf"),
                "dataset_csv": ("rbi_microfinance_loans.csv", csv_bytes, "text/csv"),
            },
        )

        self.assertEqual(response.status_code, 200, f"Endpoint failed: {response.text}")
        data = response.json()

        # Verify top-level structure
        self.assertIn("compliance_metrics", data)
        self.assertIn("violations", data)
        self.assertIn("dataset", data)
        self.assertIn("schema_mappings", data)

        summary = data["compliance_metrics"]
        final_summary = data["final_report"]["summary"]
        self.assertEqual(summary["total_rows"], 1000)
        self.assertEqual(summary["compliant_rows"], 650)
        self.assertEqual(summary["violations"], 320)
        self.assertEqual(summary["unable_to_assess"], 30)
        self.assertEqual(summary["compliance_rate"], 65.0)

        self.assertEqual(final_summary["compliant_records"], 650)
        self.assertEqual(final_summary["flagged_records"], 320)
        self.assertEqual(final_summary["unable_to_assess_records"], 30)
        self.assertEqual(final_summary["total_violation_instances"], 430)

        # Verify severity breakdown
        metrics = data["severity_counts"]
        self.assertEqual(metrics["high"], 430)
        self.assertEqual(metrics["medium"], 0)
        self.assertEqual(metrics["low"], 0)

        # Verify dataset rows contain null for missing fields
        row_186 = data["dataset"]["rows"][186]
        self.assertIsNone(row_186["penalty_on_prepayment"])

    def test_08_violation_dataset_values_integrity(self):
        """Verifies that all violations retain their exact dataset values across boolean, numeric, and string types."""
        res = run_offline_compliance_pipeline(
            policy_pdf_path=self.rbi_pdf_path,
            dataset_csv_path=self.rbi_csv_path,
            enable_ml=True,
            force_offline_rules=True,
        )
        violations = res["final_report"]["violations"]
        self.assertEqual(len(violations), 430)

        # 1. Verify Transaction #2 (row_index = 2) violations
        tx2_violations = [v for v in violations if v["row_index"] == 2]
        self.assertEqual(len(tx2_violations), 2)

        v_lien = next(v for v in tx2_violations if "deposit_lien" in v["rule"])
        self.assertEqual(v_lien["column"], "security_deposit_lien")
        self.assertIs(v_lien["value"], True)
        self.assertIsInstance(v_lien["value"], bool)

        v_prepay = next(v for v in tx2_violations if "prepayment_penalty" in v["rule"])
        self.assertEqual(v_prepay["column"], "penalty_on_prepayment")
        self.assertEqual(v_prepay["value"], 1500.0)
        self.assertIsInstance(v_prepay["value"], float)

        # 2. Verify all 430 violations have non-None values matching original CSV
        df = pd.read_csv(self.rbi_csv_path)
        for v in violations:
            r_idx = v["row_index"]
            col = v["column"]
            val = v["value"]
            self.assertIsNotNone(val, f"Violation value is None for row {r_idx}, col {col}")
            csv_val = df.iloc[r_idx][col]
            if isinstance(val, bool):
                self.assertEqual(bool(csv_val), val)
            elif isinstance(val, (int, float)):
                self.assertAlmostEqual(float(csv_val), float(val), places=4)
            else:
                self.assertEqual(str(csv_val), str(val))

    def test_09_run_pipeline_rejects_missing_policy(self):
        """Verifies that POST /api/v1/compliance/run-pipeline returns HTTP 400 when policy PDF is omitted."""
        with open(self.rbi_csv_path, "rb") as f_csv:
            csv_bytes = f_csv.read()

        response = self.client.post(
            "/api/v1/compliance/run-pipeline",
            files={
                "dataset_csv": ("rbi_microfinance_loans.csv", csv_bytes, "text/csv"),
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("policy PDF", response.json()["detail"])

    def test_10_run_pipeline_rejects_dummy_4byte_file(self):
        """Verifies that POST /api/v1/compliance/run-pipeline rejects 4-byte dummy/invalid PDF with HTTP 400."""
        with open(self.rbi_csv_path, "rb") as f_csv:
            csv_bytes = f_csv.read()

        dummy_bytes = b"demo"  # Exactly the 4-byte dummy file created by previous frontend hydration
        response = self.client.post(
            "/api/v1/compliance/run-pipeline",
            files={
                "policy_pdf": ("RBI_Microfinance_Directions_Selected_Clauses.pdf", dummy_bytes, "application/pdf"),
                "dataset_csv": ("rbi_microfinance_loans.csv", csv_bytes, "text/csv"),
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("not a valid PDF", response.json()["detail"])

    def test_11_run_pipeline_rejects_empty_csv(self):
        """Verifies that POST /api/v1/compliance/run-pipeline returns HTTP 400 when dataset CSV is empty."""
        with open(self.rbi_pdf_path, "rb") as f_pdf:
            pdf_bytes = f_pdf.read()

        response = self.client.post(
            "/api/v1/compliance/run-pipeline",
            files={
                "policy_pdf": ("RBI_Microfinance_Directions_Selected_Clauses.pdf", pdf_bytes, "application/pdf"),
                "dataset_csv": ("empty.csv", b"", "text/csv"),
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("empty", response.json()["detail"])

    def test_12_run_pipeline_explicit_demo_flag(self):
        """Verifies that POST /api/v1/compliance/run-pipeline with ?use_demo=true executes demo artifacts."""
        response = self.client.post("/api/v1/compliance/run-pipeline?use_demo=true")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["compliance_metrics"]["total_rows"], 20)
        self.assertEqual(data["compliance_metrics"]["violations"], 8)
        self.assertEqual(data["compliance_metrics"]["compliance_rate"], 60.0)

    def test_13_extract_policy_standalone_success(self):
        """Verifies POST /api/v1/compliance/extract-policy succeeds with RBI PDF alone, returning 3 executable rules."""
        with open(self.rbi_pdf_path, "rb") as f_pdf:
            pdf_bytes = f_pdf.read()

        response = self.client.post(
            "/api/v1/compliance/extract-policy",
            files={"policy_pdf": ("RBI_Microfinance_Directions_Selected_Clauses.pdf", pdf_bytes, "application/pdf")},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertIn("clauses", data)
        self.assertIn("extracted_rules", data)
        self.assertIn("executable_rules", data)
        self.assertIn("rule_fields", data)

        self.assertEqual(len(data["extracted_rules"]), 3)
        self.assertEqual(len(data["executable_rules"]), 3)
        self.assertIn("deposit_lien == False", data["executable_rules"])
        self.assertIn("prepayment_penalty == 0", data["executable_rules"])
        self.assertIn("delayed_penalty_charged == True -> delayed_penalty_basis == 'overdue_amount'", data["executable_rules"])
        self.assertNotIn("amount > 0", data["executable_rules"])

    def test_14_extract_policy_rejects_missing_file(self):
        """Verifies POST /api/v1/compliance/extract-policy returns 422 or 400 when file is missing."""
        response = self.client.post("/api/v1/compliance/extract-policy")
        self.assertIn(response.status_code, [400, 422])

    def test_15_extract_policy_rejects_dummy_file(self):
        """Verifies POST /api/v1/compliance/extract-policy rejects 4-byte dummy/invalid PDF with HTTP 400."""
        dummy_bytes = b"demo"
        response = self.client.post(
            "/api/v1/compliance/extract-policy",
            files={"policy_pdf": ("dummy.pdf", dummy_bytes, "application/pdf")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("not a valid PDF", response.json()["detail"])

    def test_16_extract_policy_hmda_fincen_fdic(self):
        """Verifies standalone extraction works across HMDA, FinCEN, and FDIC policies without datasets."""
        policies = [
            ("HMDA", Path(__file__).resolve().parents[2] / "data" / "hmda" / "cfpb_regulation_c_policy.pdf"),
            ("FinCEN", Path(__file__).resolve().parents[2] / "data" / "fincen" / "fincen_bsa_ctr_policy.pdf"),
            ("FDIC", Path(__file__).resolve().parents[2] / "data" / "fdic" / "fdic_part_324_capital_policy.pdf"),
        ]
        for name, path in policies:
            if not path.exists():
                continue
            with open(path, "rb") as f:
                content = f.read()
            resp = self.client.post(
                "/api/v1/compliance/extract-policy",
                files={"policy_pdf": (path.name, content, "application/pdf")},
            )
            self.assertEqual(resp.status_code, 200, f"Extraction failed for {name}: {resp.text}")
            data = resp.json()
            self.assertGreater(len(data["clauses"]), 0, f"No clauses extracted for {name}")
            self.assertGreater(len(data["executable_rules"]), 0, f"No rules extracted for {name}")


if __name__ == "__main__":
    unittest.main()
