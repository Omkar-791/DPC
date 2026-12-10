"""
Unit tests for T2D-SM-WH feature engineering pipeline.

Verifies:
- Identical headers
- Case-only differences
- snake_case / camelCase equivalents
- Clearly different headers
- Numeric vs text compatibility
- Missing-value handling
- Constant columns
- Empty/null column names
- Unicode/accented headers
- Stable feature ordering
- Train/valid/test feature dimensionality consistency
- Zero NaN guarantees
"""

from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from backend.app.ml.schema_matching.feature_engineering import (
    CompositeFeatureExtractor,
    FeatureMatrix,
    compute_column_profile,
    extract_all_splits,
    infer_column_type,
    levenshtein_distance,
    normalize_header,
    tokenize_header,
)
from backend.app.ml.schema_matching.loader import CorrespondenceRecord, T2DLoader


class TestFeatureEngineering(unittest.TestCase):
    """Test suite for feature engineering lexical, type, and profile extractors."""

    def setUp(self):
        self.extractor = CompositeFeatureExtractor()

    def test_identical_headers(self):
        """Test identical headers produce 1.0 on all lexical similarity metrics."""
        rec = CorrespondenceRecord(
            table_name="t1",
            source_column_name="company_name",
            source_column_index=0,
            target_column_name="company_name",
            target_column_index=0,
            label=1,
            split="train",
        )
        feats = self.extractor.extract_features_for_pair(rec)
        self.assertEqual(feats["exact_equality"], 1.0)
        self.assertEqual(feats["case_insensitive_equality"], 1.0)
        self.assertEqual(feats["normalized_string_equality"], 1.0)
        self.assertEqual(feats["normalized_levenshtein_similarity"], 1.0)
        self.assertEqual(feats["char_3gram_jaccard"], 1.0)
        self.assertEqual(feats["token_jaccard"], 1.0)
        self.assertEqual(feats["token_overlap_coefficient"], 1.0)
        self.assertEqual(feats["normalized_length_diff"], 0.0)
        self.assertEqual(feats["length_ratio"], 1.0)

    def test_case_only_differences(self):
        """Test case differences are captured by case-insensitive but not exact equality."""
        rec = CorrespondenceRecord(
            table_name="t1",
            source_column_name="Company_Name",
            source_column_index=0,
            target_column_name="company_name",
            target_column_index=0,
            label=1,
            split="train",
        )
        feats = self.extractor.extract_features_for_pair(rec)
        self.assertEqual(feats["exact_equality"], 0.0)
        self.assertEqual(feats["case_insensitive_equality"], 1.0)
        self.assertEqual(feats["normalized_string_equality"], 1.0)
        self.assertEqual(feats["token_jaccard"], 1.0)

    def test_snake_case_camel_case_equivalents(self):
        """Test snake_case and camelCase equivalents resolve to the same normalized tokens."""
        rec = CorrespondenceRecord(
            table_name="t1",
            source_column_name="founded_year",
            source_column_index=0,
            target_column_name="foundedYear",
            target_column_index=0,
            label=1,
            split="train",
        )
        feats = self.extractor.extract_features_for_pair(rec)
        self.assertEqual(feats["exact_equality"], 0.0)
        self.assertEqual(feats["case_insensitive_equality"], 0.0)
        self.assertEqual(feats["normalized_string_equality"], 1.0)
        self.assertEqual(feats["token_jaccard"], 1.0)
        self.assertEqual(feats["token_overlap_coefficient"], 1.0)

    def test_clearly_different_headers(self):
        """Test completely unrelated headers produce zero token overlap and low similarities."""
        rec = CorrespondenceRecord(
            table_name="t1",
            source_column_name="hospital_name",
            source_column_index=0,
            target_column_name="annual_revenue_usd",
            target_column_index=0,
            label=0,
            split="train",
        )
        feats = self.extractor.extract_features_for_pair(rec)
        self.assertEqual(feats["exact_equality"], 0.0)
        self.assertEqual(feats["case_insensitive_equality"], 0.0)
        self.assertEqual(feats["normalized_string_equality"], 0.0)
        self.assertEqual(feats["token_jaccard"], 0.0)
        self.assertEqual(feats["token_overlap_coefficient"], 0.0)
        self.assertLess(feats["char_3gram_jaccard"], 0.1)

    def test_unicode_accented_headers(self):
        """Test Unicode and accented characters are normalized gracefully."""
        rec = CorrespondenceRecord(
            table_name="t1",
            source_column_name="Hôpital",
            source_column_index=0,
            target_column_name="hopital",
            target_column_index=0,
            label=1,
            split="train",
        )
        feats = self.extractor.extract_features_for_pair(rec)
        self.assertEqual(feats["normalized_string_equality"], 1.0)
        self.assertEqual(feats["token_jaccard"], 1.0)

    def test_empty_or_null_column_names(self):
        """Test empty string and None column names do not raise exceptions."""
        rec_empty = CorrespondenceRecord(
            table_name="t1",
            source_column_name="",
            source_column_index=0,
            target_column_name="valid_col",
            target_column_index=0,
            label=0,
            split="train",
        )
        feats = self.extractor.extract_features_for_pair(rec_empty)
        self.assertEqual(feats["exact_equality"], 0.0)
        self.assertEqual(feats["source_token_count"], 0.0)
        self.assertEqual(feats["token_jaccard"], 0.0)

        # Both empty
        rec_both_empty = CorrespondenceRecord(
            table_name="t1",
            source_column_name="",
            source_column_index=0,
            target_column_name="",
            target_column_index=0,
            label=0,
            split="train",
        )
        feats_both = self.extractor.extract_features_for_pair(rec_both_empty)
        self.assertEqual(feats_both["source_token_count"], 0.0)
        self.assertEqual(feats_both["target_token_count"], 0.0)

    def test_numeric_vs_text_compatibility(self):
        """Test data-type inference and compatibility between numeric and text columns."""
        num_vals = ["12.5", "45.0", "1,200.50", "99"]
        cat_vals = ["United States", "Canada", "Germany", "Japan"]
        text_vals = [f"Unique text description record number {i}" for i in range(35)]

        type_num = infer_column_type(num_vals)
        type_cat = infer_column_type(cat_vals)
        type_text = infer_column_type(text_vals)

        self.assertEqual(type_num, "numeric")
        self.assertEqual(type_cat, "categorical-like")
        self.assertEqual(type_text, "string/text")

        prof_num = compute_column_profile(num_vals, total_rows=4)
        prof_text = compute_column_profile(text_vals, total_rows=35)

        self.assertEqual(prof_num.is_numeric, 1.0)
        self.assertEqual(prof_text.is_numeric, 0.0)
        self.assertAlmostEqual(prof_num.numeric_min, 12.5)
        self.assertAlmostEqual(prof_num.numeric_max, 1200.5)

    def test_constant_and_missing_value_handling(self):
        """Test constant column and missing value profile calculations."""
        const_vals = ["active", "active", "active", "active"]
        prof_const = compute_column_profile(const_vals, total_rows=4)
        self.assertEqual(prof_const.distinct_count, 1.0)
        self.assertEqual(prof_const.uniqueness_ratio, 0.25)
        self.assertEqual(prof_const.missing_ratio, 0.0)

        missing_vals = ["data", "", None, "  "]
        prof_miss = compute_column_profile(missing_vals, total_rows=4)
        self.assertEqual(prof_miss.distinct_count, 1.0)
        self.assertEqual(prof_miss.non_null_ratio, 0.25)
        self.assertEqual(prof_miss.missing_ratio, 0.75)

    def test_stable_feature_ordering(self):
        """Test that the feature extractor produces an identical, immutable feature column order."""
        ext1 = CompositeFeatureExtractor()
        ext2 = CompositeFeatureExtractor()
        self.assertEqual(ext1.feature_names, ext2.feature_names)
        self.assertEqual(len(ext1.feature_names), 41)

    def test_train_valid_test_feature_dimensionality_consistency(self):
        """Integration test verifying train, valid, and test matrices have identical shapes and 0 NaNs."""
        loader = T2DLoader()
        matrices = extract_all_splits(loader=loader, extractor=self.extractor)

        self.assertIn("train", matrices)
        self.assertIn("valid", matrices)
        self.assertIn("test", matrices)

        # Dimension checks
        self.assertEqual(matrices["train"].shape, (1055, 41))
        self.assertEqual(matrices["valid"].shape, (322, 41))
        self.assertEqual(matrices["test"].shape, (1265, 41))

        # Column order checks
        train_cols = list(matrices["train"].X.columns)
        valid_cols = list(matrices["valid"].X.columns)
        test_cols = list(matrices["test"].X.columns)
        self.assertEqual(train_cols, valid_cols)
        self.assertEqual(train_cols, test_cols)

        # Zero NaN checks
        self.assertEqual(matrices["train"].X.isna().sum().sum(), 0)
        self.assertEqual(matrices["valid"].X.isna().sum().sum(), 0)
        self.assertEqual(matrices["test"].X.isna().sum().sum(), 0)

        # Label consistency
        self.assertEqual(len(matrices["train"].y), 1055)
        self.assertEqual(int(np.sum(matrices["train"].y == 1)), 177)
        self.assertEqual(int(np.sum(matrices["valid"].y == 1)), 59)
        self.assertEqual(int(np.sum(matrices["test"].y == 1)), 209)


if __name__ == "__main__":
    unittest.main()
