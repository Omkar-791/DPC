"""
Production ML Inference Module for Schema Correspondence Matching.

Exposes clean prediction interfaces for the frozen Random Forest model:
  - Generates the exact 41 features engineered during training.
  - Preserves fixed feature column ordering.
  - Applies the validated decision threshold (tau = 0.25).
  - Returns structured prediction results with confidence intervals and match_type='ml'.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import joblib
import numpy as np

from .feature_engineering import CompositeFeatureExtractor


class SchemaMatchPredictor:
    """
    Production-ready inference wrapper for the trained Random Forest schema matcher.
    
    Loads the serialized model artifact from `data/dpc_adaptation/schema_matching_random_forest.joblib`
    and provides single-pair prediction and batch candidate ranking.
    """

    DEFAULT_ARTIFACT_PATH = Path("data/dpc_adaptation/schema_matching_random_forest.joblib")

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        """
        Initializes the predictor by loading the joblib artifact.
        
        Args:
            model_path: Optional explicit path to the saved .joblib artifact.
        """
        self.model_path = self._resolve_model_path(model_path)
        artifact = joblib.load(self.model_path)

        self.model = artifact["model"]
        self.feature_names: List[str] = list(artifact["feature_names"])
        self.threshold: float = float(artifact.get("threshold", 0.25))
        self.model_name: str = str(artifact.get("model_name", "RandomForest"))
        self.model_family: str = str(artifact.get("model_family", "Random Forest"))
        self.version: str = str(artifact.get("version", "1.0.0"))
        self.extractor = CompositeFeatureExtractor()

    def _resolve_model_path(self, custom_path: Optional[Union[str, Path]]) -> Path:
        """Resolves the artifact location across project and backend working directories."""
        if custom_path:
            p = Path(custom_path)
            if p.exists():
                return p.resolve()
            raise FileNotFoundError(f"Model artifact not found at: {custom_path}")

        candidates = [
            Path.cwd() / "data" / "dpc_adaptation" / "schema_matching_random_forest.joblib",
            Path(__file__).resolve().parents[4] / "data" / "dpc_adaptation" / "schema_matching_random_forest.joblib",
        ]
        for c in candidates:
            if c.exists():
                return c.resolve()

        raise FileNotFoundError(
            "Could not locate 'schema_matching_random_forest.joblib'. "
            "Please run the training script first or provide an explicit model_path."
        )

    def predict_pair(
        self,
        source_column: str,
        target_column: str,
        source_values: Optional[Sequence[str]] = None,
        target_values: Optional[Sequence[str]] = None,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Predicts whether a source column and target column correspond semantically.
        
        Args:
            source_column: Abstract rule field or source dataset column name.
            target_column: Candidate target column name.
            source_values: Optional sample cell values for the source column.
            target_values: Optional sample cell values for the target column.
            threshold: Optional custom threshold override (defaults to validated 0.25).
            
        Returns:
            Dict containing is_match, confidence, threshold, model_name, and match_type ('ml' or 'none').
        """
        th = self.threshold if threshold is None else float(threshold)

        # 1. Extract 41 features
        feat_dict = self.extractor.extract_features_from_values(
            source_column=source_column,
            target_column=target_column,
            source_values=source_values,
            target_values=target_values,
        )

        # 2. Assemble vector in exact feature order
        feature_vector = [float(feat_dict.get(fname, 0.0)) for fname in self.feature_names]

        # 3. Predict class 1 probability
        prob = float(self.model.predict_proba([feature_vector])[0, 1])
        is_match = bool(prob >= th)

        return {
            "source_column": source_column,
            "target_column": target_column,
            "is_match": is_match,
            "confidence": round(prob, 4),
            "threshold": round(th, 2),
            "model_name": self.model_name,
            "match_type": "ml" if is_match else "none",
        }

    def rank_candidates(
        self,
        rule_field: str,
        dataset_columns: List[str],
        column_data: Optional[Dict[str, Sequence[str]]] = None,
        threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Ranks all candidate dataset columns against a rule field using the Random Forest model.
        
        Args:
            rule_field: Abstract policy rule field to match.
            dataset_columns: List of candidate columns available in the dataset.
            column_data: Optional dictionary mapping column names to observed cell values.
            threshold: Optional decision threshold override.
            
        Returns:
            List of candidate dictionaries sorted by confidence descending.
        """
        if not rule_field or not dataset_columns:
            return []

        th = self.threshold if threshold is None else float(threshold)
        candidates = []

        # Get rule field values if provided
        src_vals = column_data.get(rule_field) if column_data else None

        for col in dataset_columns:
            tgt_vals = column_data.get(col) if column_data else None
            res = self.predict_pair(
                source_column=rule_field,
                target_column=col,
                source_values=src_vals,
                target_values=tgt_vals,
                threshold=th,
            )
            candidates.append({
                "column": col,
                "confidence": res["confidence"],
                "is_match": res["is_match"],
                "match_type": res["match_type"],
            })

        # Sort descending by confidence score
        candidates.sort(key=lambda x: x["confidence"], reverse=True)
        return candidates


# Singleton cache to avoid re-reading joblib file on every request
_GLOBAL_PREDICTOR: Optional[SchemaMatchPredictor] = None


def get_schema_predictor(model_path: Optional[Union[str, Path]] = None) -> SchemaMatchPredictor:
    """Returns the globally cached SchemaMatchPredictor instance."""
    global _GLOBAL_PREDICTOR
    if _GLOBAL_PREDICTOR is None or model_path is not None:
        _GLOBAL_PREDICTOR = SchemaMatchPredictor(model_path=model_path)
    return _GLOBAL_PREDICTOR


def predict_schema_match(
    source_column: str,
    target_column: str,
    source_values: Optional[Sequence[str]] = None,
    target_values: Optional[Sequence[str]] = None,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Convenience functional interface for single-pair schema correspondence inference.
    """
    predictor = get_schema_predictor()
    return predictor.predict_pair(
        source_column=source_column,
        target_column=target_column,
        source_values=source_values,
        target_values=target_values,
        threshold=threshold,
    )
