"""
Unit and integration tests for schema-matching model training, selection, and evaluation.

Verifies:
- Loading feature matrices from CSV
- Correct X and y separation
- Zero NaNs across all splits
- Consistent 41-feature ordering
- Train-only scaler fitting (no data leakage)
- Model training across Logistic Regression, Random Forest, Linear SVM
- Threshold selection on validation
- Final test evaluation with frozen threshold
- Reproducibility across multiple runs with identical random seed
"""

from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.app.ml.schema_matching.feature_engineering import CompositeFeatureExtractor
from backend.app.ml.schema_matching.model_selection import (
    build_candidate_models,
    evaluate_final_on_test,
    find_best_threshold,
    load_feature_datasets,
    train_and_evaluate_candidates,
)


class TestModelTraining(unittest.TestCase):
    """Test suite for schema matching model training and evaluation pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.train_csv = "data/dpc_adaptation/t2d_features_train.csv"
        cls.valid_csv = "data/dpc_adaptation/t2d_features_valid.csv"
        cls.test_csv = "data/dpc_adaptation/t2d_features_test.csv"

        cls.datasets = load_feature_datasets(
            train_path=cls.train_csv,
            valid_path=cls.valid_csv,
            test_path=cls.test_csv,
        )

    def test_datasets_loading_and_separation(self):
        """Test feature matrices load cleanly with correct (X, y, metadata) separation."""
        self.assertIn("train", self.datasets)
        self.assertIn("valid", self.datasets)
        self.assertIn("test", self.datasets)

        X_tr, y_tr, meta_tr = self.datasets["train"]
        X_va, y_va, meta_va = self.datasets["valid"]
        X_te, y_te, meta_te = self.datasets["test"]

        # Sample count assertions
        self.assertEqual(len(X_tr), 1055)
        self.assertEqual(len(y_tr), 1055)
        self.assertEqual(len(meta_tr), 1055)

        self.assertEqual(len(X_va), 322)
        self.assertEqual(len(y_va), 322)

        self.assertEqual(len(X_te), 1265)
        self.assertEqual(len(y_te), 1265)

    def test_no_nans_and_consistent_41_features(self):
        """Test that X has exactly 41 columns, zero NaNs, and identical column names in identical order."""
        expected_features = CompositeFeatureExtractor().feature_names
        self.assertEqual(len(expected_features), 41)

        for split_name, (X, y, meta) in self.datasets.items():
            self.assertEqual(list(X.columns), expected_features)
            self.assertEqual(X.shape[1], 41)
            self.assertEqual(X.isna().sum().sum(), 0)
            # Labels strictly 0 or 1
            self.assertTrue(set(np.unique(y)).issubset({0, 1}))

    def test_train_only_scaler_fitting(self):
        """Test that scaler is fit ONLY on training data, preventing validation leakage."""
        X_tr, y_tr, _ = self.datasets["train"]
        X_va, y_va, _ = self.datasets["valid"]

        scaler = StandardScaler()
        scaler.fit(X_tr.values)

        # Scaler mean should match training mean, NOT validation mean
        tr_mean = np.mean(X_tr.values, axis=0)
        va_mean = np.mean(X_va.values, axis=0)

        np.testing.assert_allclose(scaler.mean_, tr_mean, rtol=1e-5)
        # Train and valid distributions are different; scaler should NOT match validation mean
        self.assertFalse(np.allclose(scaler.mean_, va_mean, atol=1e-3))

    def test_threshold_selection_on_validation(self):
        """Test threshold grid search correctly selects threshold optimizing F1."""
        y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0])
        # Probabilities where 0.6 separates cleanly
        y_prob = np.array([0.9, 0.8, 0.65, 0.55, 0.4, 0.3, 0.2, 0.1])

        best_th, metrics = find_best_threshold(y_true, y_prob, thresholds=[0.3, 0.5, 0.6, 0.7])
        self.assertEqual(best_th, 0.6)
        self.assertEqual(metrics["f1_score"], 1.0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)

    def test_candidate_models_build(self):
        """Test candidate model builder returns non-empty list covering all three model families."""
        candidates = build_candidate_models(random_state=42)
        self.assertGreater(len(candidates), 10)

        families = {c["family"] for c in candidates}
        self.assertIn("Logistic Regression", families)
        self.assertIn("Random Forest", families)
        self.assertIn("Linear SVM", families)

    def test_model_training_and_evaluation_pipeline(self):
        """Test training on train and evaluating on valid produces non-trivial validation F1."""
        X_tr, y_tr, _ = self.datasets["train"]
        X_va, y_va, _ = self.datasets["valid"]

        # Test small subset of candidates for rapid testing
        candidates = [
            {
                "name": "Test_LogisticRegression",
                "family": "Logistic Regression",
                "pipeline": Pipeline([
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=0.1, penalty="l1", solver="liblinear", class_weight="balanced", random_state=42)),
                ]),
                "hyperparameters": {"C": 0.1},
            },
            {
                "name": "Test_RandomForest",
                "family": "Random Forest",
                "pipeline": RandomForestClassifier(n_estimators=50, max_depth=10, class_weight="balanced", random_state=42),
                "hyperparameters": {"n_estimators": 50},
            },
        ]

        results, winner = train_and_evaluate_candidates(
            X_train=X_tr,
            y_train=y_tr,
            X_valid=X_va,
            y_valid=y_va,
            candidates=candidates,
        )

        self.assertEqual(len(results), 2)
        self.assertGreater(results[0].val_f1, 0.50)
        self.assertGreater(results[0].val_roc_auc, 0.80)
        self.assertIn("fitted_model", winner)
        self.assertIn("selected_threshold", winner)

    def test_final_test_evaluation(self):
        """Test evaluating a frozen candidate on test produces complete test metrics and confusion matrix."""
        X_tr, y_tr, _ = self.datasets["train"]
        X_va, y_va, _ = self.datasets["valid"]
        X_te, y_te, _ = self.datasets["test"]

        candidate = {
            "name": "RF_Eval",
            "family": "Random Forest",
            "pipeline": RandomForestClassifier(n_estimators=50, max_depth=10, class_weight="balanced", random_state=42),
            "hyperparameters": {},
        }

        results, winner = train_and_evaluate_candidates(
            X_train=X_tr,
            y_train=y_tr,
            X_valid=X_va,
            y_valid=y_va,
            candidates=[candidate],
        )

        test_metrics = evaluate_final_on_test(
            candidate=winner,
            X_test=X_te,
            y_test=y_te,
        )

        self.assertIn("test_f1", test_metrics)
        self.assertIn("test_accuracy", test_metrics)
        self.assertIn("test_precision", test_metrics)
        self.assertIn("test_recall", test_metrics)
        self.assertIn("confusion_matrix", test_metrics)
        self.assertEqual(test_metrics["confusion_matrix"].shape, (2, 2))
        self.assertEqual(
            test_metrics["test_tp"] + test_metrics["test_tn"] + test_metrics["test_fp"] + test_metrics["test_fn"],
            1265,
        )

    def test_reproducibility(self):
        """Test that training with identical random seed yields identical predictions."""
        X_tr, y_tr, _ = self.datasets["train"]
        X_va, y_va, _ = self.datasets["valid"]

        rf1 = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
        rf2 = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)

        rf1.fit(X_tr.values, y_tr)
        rf2.fit(X_tr.values, y_tr)

        probs1 = rf1.predict_proba(X_va.values)[:, 1]
        probs2 = rf2.predict_proba(X_va.values)[:, 1]

        np.testing.assert_array_equal(probs1, probs2)


if __name__ == "__main__":
    unittest.main()
