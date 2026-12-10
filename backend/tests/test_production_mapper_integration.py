"""
Integration tests for production schema mapping with Tier-3 Random Forest ML fallback.

Verifies:
1. Exact matching (Tier 1) operates with Confidence 1.0.
2. Normalized matching (Tier 2) operates with Confidence 0.9.
3. ML fallback (Tier 3) is invoked when deterministic matchers fail.
4. ML positive prediction produces match_type='ml'.
5. Decision threshold operates at tau = 0.25.
6. Below-threshold prediction produces match_type='none'.
7. Feature ordering strictly matches the 41 training features.
8. Serialized joblib artifact loads cleanly.
9. Mapper output format conforms to MappedColumnResponse contract.
10. Batch mapping handles mixed combinations of exact, normalized, ML, and rejected fields.
"""

from pathlib import Path
import sys
import unittest

# Ensure backend directory is in sys.path
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schema_mapper.mapping_engine import map_fields, map_single_field
from app.schema_mapper.contracts import MappedColumnResponse
from app.ml.schema_matching.predict import get_schema_predictor, predict_schema_match
from app.ml.schema_matching.feature_engineering import CompositeFeatureExtractor


class TestProductionMapperIntegration(unittest.TestCase):
    """Test suite for production schema mapper with Random Forest ML integration."""

    @classmethod
    def setUpClass(cls):
        cls.predictor = get_schema_predictor()
        cls.extractor = CompositeFeatureExtractor()

    def test_saved_model_loads_successfully(self):
        """Test that the serialized joblib artifact loads with correct metadata."""
        self.assertIsNotNone(self.predictor.model)
        self.assertEqual(len(self.predictor.feature_names), 41)
        self.assertEqual(self.predictor.threshold, 0.25)
        self.assertEqual(self.predictor.model_family, "Random Forest")

    def test_feature_ordering_matches_training(self):
        """Test feature names in predictor match training feature names exactly in identical order."""
        expected_features = self.extractor.feature_names
        self.assertEqual(self.predictor.feature_names, expected_features)

    def test_exact_match_priority(self):
        """Test Tier-1 exact match returns confidence 1.0 and match_type='exact'."""
        cols = ["Amount", "txn_id", "date"]
        res = map_single_field("Amount", cols, enable_ml=True)
        self.assertEqual(res["mapped_column"], "Amount")
        self.assertEqual(res["confidence"], 1.0)
        self.assertEqual(res["match_type"], "exact")

    def test_normalized_match_priority(self):
        """Test Tier-2 normalized match returns confidence 0.9 and match_type='normalized'."""
        cols = ["txn_id", "date", "status"]
        res = map_single_field("txnid", cols, enable_ml=True)
        self.assertEqual(res["mapped_column"], "txn_id")
        self.assertEqual(res["confidence"], 0.9)
        self.assertEqual(res["match_type"], "normalized")

    def test_ml_fallback_invoked_when_deterministic_fails(self):
        """Test Tier-3 ML fallback is invoked when exact and normalized matchers fail."""
        cols = ["computingPlatform", "unrelated_col"]
        # 'Platform' does not exact-match or normalized-match 'computingPlatform'
        res = map_single_field("Platform", cols, enable_ml=True, ml_threshold=0.25)
        self.assertEqual(res["mapped_column"], "computingPlatform")
        self.assertEqual(res["match_type"], "ml")
        self.assertGreaterEqual(res["confidence"], 0.25)

    def test_ml_positive_produces_ml_match_type(self):
        """Test ML match produces match_type='ml' and valid confidence."""
        pred = predict_schema_match("Platform", "computingPlatform", threshold=0.25)
        self.assertTrue(pred["is_match"])
        self.assertEqual(pred["match_type"], "ml")
        self.assertGreaterEqual(pred["confidence"], 0.25)

    def test_probability_threshold_behavior_at_0_25(self):
        """Test that threshold 0.25 admits the match, but a stricter threshold rejects it."""
        # Score for Platform <-> computingPlatform is ~0.66 - 0.75
        pred_low = predict_schema_match("Platform", "computingPlatform", threshold=0.25)
        self.assertTrue(pred_low["is_match"])

        # High threshold (0.99) should reject
        pred_high = predict_schema_match("Platform", "computingPlatform", threshold=0.99)
        self.assertFalse(pred_high["is_match"])
        self.assertEqual(pred_high["match_type"], "none")

    def test_below_threshold_produces_no_match(self):
        """Test unrelated pair below threshold returns None and match_type='none'."""
        cols = ["Amount", "Transaction_Status"]
        res = map_single_field("weather", cols, enable_ml=True, ml_threshold=0.25)
        self.assertIsNone(res["mapped_column"])
        self.assertEqual(res["confidence"], 0.0)
        self.assertEqual(res["match_type"], "none")

    def test_negative_pair_rejection(self):
        """Test that known negative correspondence from T2D (Year vs rdf-schema#label) is rejected."""
        res = map_single_field("Year", ["rdf-schema#label"], enable_ml=True, ml_threshold=0.25)
        self.assertIsNone(res["mapped_column"])
        self.assertEqual(res["match_type"], "none")

    def test_output_format_backward_compatibility(self):
        """Test mapping result conforms strictly to MappedColumnResponse schema contract."""
        cols = ["txn_id", "Amount", "computingPlatform"]
        res = map_single_field("Platform", cols, include_debug=True)

        # Must parse through Pydantic contract without error
        contract_obj = MappedColumnResponse(**res)
        self.assertEqual(contract_obj.rule_field, "Platform")
        self.assertEqual(contract_obj.mapped_column, "computingPlatform")
        self.assertEqual(contract_obj.match_type, "ml")
        self.assertIsNotNone(contract_obj.debug)
        self.assertEqual(contract_obj.debug.strategy_used, "ml")

    def test_batch_mapping_all_tiers(self):
        """Test batch map_fields successfully resolves mixed queries across all tiers."""
        columns = ["txn_id", "Amount", "computingPlatform", "status"]
        rule_fields = ["Amount", "txnid", "Platform", "weather"]

        results = map_fields(dataset_columns=columns, rule_fields=rule_fields)
        self.assertEqual(len(results), 4)

        # 1. Exact
        self.assertEqual(results[0]["rule_field"], "Amount")
        self.assertEqual(results[0]["mapped_column"], "Amount")
        self.assertEqual(results[0]["match_type"], "exact")

        # 2. Normalized
        self.assertEqual(results[1]["rule_field"], "txnid")
        self.assertEqual(results[1]["mapped_column"], "txn_id")
        self.assertEqual(results[1]["match_type"], "normalized")

        # 3. ML
        self.assertEqual(results[2]["rule_field"], "Platform")
        self.assertEqual(results[2]["mapped_column"], "computingPlatform")
        self.assertEqual(results[2]["match_type"], "ml")

        # 4. None
        self.assertEqual(results[3]["rule_field"], "weather")
        self.assertIsNone(results[3]["mapped_column"])
        self.assertEqual(results[3]["match_type"], "none")


if __name__ == "__main__":
    unittest.main()
