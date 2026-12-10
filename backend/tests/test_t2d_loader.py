"""
Unit tests for T2D-SM-WH dataset loader and integrity validation.

Tests:
- Valid correspondence loading and attribute resolution
- Out-of-bounds column index detection
- Non-binary label detection
- Missing table file detection
- Column header mismatch detection
- Integration smoke tests on real benchmark splits
"""

import os
from pathlib import Path
import shutil
import tempfile
import unittest

from backend.app.ml.schema_matching.loader import (
    CorrespondenceRecord,
    T2DLoader,
    T2DSplit,
    T2DValidationError,
    ValidationErrorItem,
)


class TestT2DLoader(unittest.TestCase):
    """Test suite for T2D dataset loader and validation logic."""

    def setUp(self):
        # Create a temporary sandbox directory for synthetic dataset tests
        self.test_dir = tempfile.mkdtemp()
        self.train_dir = Path(self.test_dir) / "train"
        self.web_dir = self.train_dir / "webtables"
        self.db_dir = self.train_dir / "dbpedia_tables"

        self.web_dir.mkdir(parents=True, exist_ok=True)
        self.db_dir.mkdir(parents=True, exist_ok=True)

        # Create valid dummy tables
        # Source table: columns = ['id', 'company_name', 'founded_year']
        self.src_csv = self.web_dir / "table_001.csv"
        with open(self.src_csv, "w", encoding="utf-8") as f:
            f.write("id,company_name,founded_year\n")
            f.write("1,Acme Corp,1995\n")
            f.write("2,Beta LLC,2010\n")

        # Target DBpedia table: columns = ['rdf-schema#label', 'foundationYear', 'industry']
        self.tgt_csv = self.db_dir / "table_001.csv"
        with open(self.tgt_csv, "w", encoding="utf-8") as f:
            f.write("rdf-schema#label,foundationYear,industry\n")
            f.write("Acme Corp,1995,Technology\n")
            f.write("Beta LLC,2010,Finance\n")

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _write_correspondences(self, rows_csv: str):
        corr_path = self.train_dir / "train_correspondences.csv"
        with open(corr_path, "w", encoding="utf-8") as f:
            f.write(",table_name,column_name_left,column_index_left,column_name_right,column_index_right,label\n")
            f.write(rows_csv)

    def test_valid_correspondence_loads(self):
        """Test that a valid correspondence loads cleanly with correct field resolution."""
        self._write_correspondences(
            "0,table_001,company_name,1,rdf-schema#label,0,1\n"
            "1,table_001,founded_year,2,industry,2,0\n"
        )

        loader = T2DLoader(base_dir=self.test_dir)
        split_data = loader.load_split("train", validate=True, strict=True)

        self.assertEqual(len(split_data.records), 2)
        self.assertEqual(len(split_data.validation_errors), 0)
        self.assertEqual(split_data.positive_count, 1)
        self.assertEqual(split_data.negative_count, 1)

        # Inspect first record
        rec0 = split_data.records[0]
        self.assertEqual(rec0.table_name, "table_001")
        self.assertEqual(rec0.source_column_name, "company_name")
        self.assertEqual(rec0.source_column_index, 1)
        self.assertEqual(rec0.target_column_name, "rdf-schema#label")
        self.assertEqual(rec0.target_column_index, 0)
        self.assertEqual(rec0.label, 1)
        self.assertTrue(rec0.is_positive)

        # Test non-null sample retrieval
        samples_src = loader.get_column_samples(self.src_csv, rec0.source_column_index, max_samples=2)
        self.assertEqual(samples_src, ["Acme Corp", "Beta LLC"])

    def test_invalid_column_index_detected(self):
        """Test that out-of-bounds column index is detected and logged."""
        # Index 10 does not exist (table has 3 columns: 0, 1, 2)
        self._write_correspondences(
            "0,table_001,company_name,10,rdf-schema#label,0,1\n"
        )

        loader = T2DLoader(base_dir=self.test_dir)
        split_data = loader.load_split("train", validate=True, strict=False)

        self.assertEqual(len(split_data.validation_errors), 1)
        err = split_data.validation_errors[0]
        self.assertEqual(err.error_type, "INVALID_INDEX")
        self.assertIn(">= column count", err.message)

        # Strict mode should raise T2DValidationError
        with self.assertRaises(T2DValidationError):
            loader.load_split("train", validate=True, strict=True)

    def test_invalid_label_detected(self):
        """Test that non-binary label (e.g., 2) is flagged as INVALID_LABEL."""
        self._write_correspondences(
            "0,table_001,company_name,1,rdf-schema#label,0,2\n"
        )

        loader = T2DLoader(base_dir=self.test_dir)
        split_data = loader.load_split("train", validate=True, strict=False)

        self.assertEqual(len(split_data.validation_errors), 1)
        err = split_data.validation_errors[0]
        self.assertEqual(err.error_type, "INVALID_LABEL")
        self.assertIn("Label must be 0 or 1", err.message)

    def test_missing_table_file_detected(self):
        """Test that non-existent table referenced in correspondence is detected."""
        self._write_correspondences(
            "0,non_existent_table,company_name,1,rdf-schema#label,0,1\n"
        )

        loader = T2DLoader(base_dir=self.test_dir)
        split_data = loader.load_split("train", validate=True, strict=False)

        # Both web and dbpedia table files are missing
        self.assertTrue(len(split_data.validation_errors) >= 1)
        error_types = [e.error_type for e in split_data.validation_errors]
        self.assertIn("MISSING_TABLE", error_types)

    def test_header_mismatch_detected(self):
        """Test that column name not matching actual header at that index is detected."""
        # Index 1 is actually 'company_name', but correspondence claims it is 'wrong_column'
        self._write_correspondences(
            "0,table_001,wrong_column,1,rdf-schema#label,0,1\n"
        )

        loader = T2DLoader(base_dir=self.test_dir)
        split_data = loader.load_split("train", validate=True, strict=False)

        self.assertEqual(len(split_data.validation_errors), 1)
        err = split_data.validation_errors[0]
        self.assertEqual(err.error_type, "HEADER_MISMATCH")
        self.assertIn("expected 'wrong_column'", err.message)

    def test_real_benchmark_integrity(self):
        """Integration test on actual repository T2D benchmark data."""
        repo_benchmark = Path(r"D:\VIT\TY\SEM1\ML_CP\CP\DPC\data\ml\schema_matching\t2d_sm_wh")
        if not repo_benchmark.exists():
            self.skipTest("Real benchmark not found at default path.")

        loader = T2DLoader(base_dir=repo_benchmark)

        # Train split
        train_split = loader.load_split("train", validate=True, strict=True)
        self.assertEqual(train_split.total_pairs, 1055)
        self.assertEqual(train_split.positive_count, 177)
        self.assertEqual(train_split.negative_count, 878)
        self.assertEqual(len(train_split.unique_tables), 71)
        self.assertEqual(len(train_split.validation_errors), 0)

        # Valid split
        valid_split = loader.load_split("valid", validate=True, strict=True)
        self.assertEqual(valid_split.total_pairs, 322)
        self.assertEqual(valid_split.positive_count, 59)
        self.assertEqual(valid_split.negative_count, 263)
        self.assertEqual(len(valid_split.unique_tables), 18)
        self.assertEqual(len(valid_split.validation_errors), 0)

        # Test split
        test_split = loader.load_split("test", validate=True, strict=True)
        self.assertEqual(test_split.total_pairs, 1265)
        self.assertEqual(test_split.positive_count, 209)
        self.assertEqual(test_split.negative_count, 1056)
        self.assertEqual(len(test_split.unique_tables), 89)
        self.assertEqual(len(test_split.validation_errors), 0)


if __name__ == "__main__":
    unittest.main()
