"""
mapping_engine.py
-----------------
Core orchestration engine for schema mapping.
Executes a hybrid matching architecture:
  - Deterministic Matching:
      1. Exact string matching (casing/whitespace normalization, Confidence: 1.0, match_type='exact')
      2. Normalized alphanumeric matching (stripping separators/accents, Confidence: 0.9, match_type='normalized')
  - ML Fallback:
      3. Supervised Classical ML (Random Forest on 41 benchmark features, Threshold: 0.25, match_type='ml')
  - Optional Legacy Semantic Fallback:
      4. Legacy Semantic Similarity (Sentence-Transformers MiniLM, disabled by default, match_type='semantic')
  - Outcome:
      5. No Match (Confidence: 0.0, match_type='none')
"""

from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from app.schema_mapper.matchers.exact_matcher import exact_match
from app.schema_mapper.matchers.normalized_matcher import normalized_match
from app.ml.schema_matching.predict import get_schema_predictor


def map_single_field(
    rule_field: str,
    dataset_columns: List[str],
    column_data: Optional[Dict[str, Sequence[str]]] = None,
    ml_threshold: float = 0.25,
    enable_ml: bool = True,
    enable_legacy_semantic: bool = False,
    semantic_threshold: float = 0.5,
    column_embeddings: Optional[List[List[float]]] = None,
    include_debug: bool = False,
) -> Dict[str, Any]:
    """
    Orchestrates the hybrid matching strategy for a single rule field.
    
    Order of execution:
      1. Deterministic Tier 1 - Exact Match: 1:1 casing/whitespace (Confidence 1.0, match_type='exact')
      2. Deterministic Tier 2 - Normalized Match: Ignores punctuation, snake/camel case (Confidence 0.9, match_type='normalized')
      3. Primary ML Fallback: Random Forest on 41 engineered features (Threshold 0.25, match_type='ml')
      4. Optional Legacy Semantic Fallback: MiniLM cosine similarity (disabled by default, match_type='semantic')
      5. Default Outcome - No Match: (Confidence 0.0, match_type='none')
      
    Args:
        rule_field: The abstract field name from policy rules.
        dataset_columns: List of columns available in the uploaded dataset.
        column_data: Optional mapping of column names to observed cell values.
        ml_threshold: Decision threshold for ML matching (default 0.25 from validation).
        enable_ml: Whether to run primary Random Forest ML matching (default True).
        enable_legacy_semantic: Whether to run optional legacy MiniLM fallback (default False).
        semantic_threshold: Confidence floor for legacy semantic matches (default 0.5).
        column_embeddings: Optional precomputed embeddings if legacy semantic matching is enabled.
        include_debug: Whether to inject extra candidate rankings and threshold metadata.
        
    Returns:
        Dict: Final mapping result containing rule_field, mapped_column, confidence, and match_type.
    """
    result: Dict[str, Any] = {
        "rule_field": rule_field,
        "mapped_column": None,
        "confidence": 0.0,
        "match_type": "none",
    }

    if not rule_field or not dataset_columns:
        return result

    # -------------------------------------------------------------
    # Tier 1: Exact Match (Confidence: 1.0)
    # -------------------------------------------------------------
    exact_match_col = exact_match(rule_field, dataset_columns)
    if exact_match_col:
        result.update({
            "mapped_column": exact_match_col,
            "confidence": 1.0,
            "match_type": "exact",
        })
        if include_debug:
            result["debug"] = {
                "strategy_used": "exact",
                "threshold": 1.0,
                "top_candidates": [{"column": exact_match_col, "score": 1.0}],
                "rejected_reason": None,
            }
        return result

    # -------------------------------------------------------------
    # Tier 2: Normalized Alphanumeric Match (Confidence: 0.9)
    # -------------------------------------------------------------
    normalized_match_col = normalized_match(rule_field, dataset_columns)
    if normalized_match_col:
        result.update({
            "mapped_column": normalized_match_col,
            "confidence": 0.9,
            "match_type": "normalized",
        })
        if include_debug:
            result["debug"] = {
                "strategy_used": "normalized",
                "threshold": 0.9,
                "top_candidates": [{"column": normalized_match_col, "score": 0.9}],
                "rejected_reason": None,
            }
        return result

    # -------------------------------------------------------------
    # Tier 3: Classical ML Match (Random Forest, Threshold: 0.25)
    # -------------------------------------------------------------
    ml_candidates: List[Dict[str, Any]] = []
    if enable_ml:
        try:
            predictor = get_schema_predictor()
            ml_candidates = predictor.rank_candidates(
                rule_field=rule_field,
                dataset_columns=dataset_columns,
                column_data=column_data,
                threshold=ml_threshold,
            )
            if ml_candidates:
                top_ml = ml_candidates[0]
                if top_ml["is_match"] and top_ml["confidence"] >= ml_threshold:
                    result.update({
                        "mapped_column": top_ml["column"],
                        "confidence": top_ml["confidence"],
                        "match_type": "ml",
                    })
                    if include_debug:
                        result["debug"] = {
                            "strategy_used": "ml",
                            "threshold": ml_threshold,
                            "top_candidates": [
                                {"column": c["column"], "score": c["confidence"]}
                                for c in ml_candidates[:5]
                            ],
                            "rejected_reason": None,
                        }
                    return result
        except Exception:
            ml_candidates = []

    # -------------------------------------------------------------
    # Tier 4: Optional Legacy Semantic Fallback (MiniLM)
    # -------------------------------------------------------------
    semantic_rankings: List[Dict[str, Any]] = []
    if enable_legacy_semantic:
        try:
            from app.ai.similarity_service import get_similarity_scores
            semantic_rankings = get_similarity_scores(
                rule_field, dataset_columns, column_embeddings=column_embeddings
            )
            if semantic_rankings and semantic_rankings[0]["score"] >= semantic_threshold:
                top_sem = semantic_rankings[0]
                result.update({
                    "mapped_column": top_sem["column"],
                    "confidence": float(round(top_sem["score"], 4)),
                    "match_type": "semantic",
                })
                if include_debug:
                    result["debug"] = {
                        "strategy_used": "semantic",
                        "threshold": semantic_threshold,
                        "top_candidates": [
                            {"column": r["column"], "score": r["score"]}
                            for r in semantic_rankings[:5]
                        ],
                        "rejected_reason": None,
                    }
                return result
        except Exception:
            semantic_rankings = []

    # -------------------------------------------------------------
    # Tier 5: No Match
    # -------------------------------------------------------------
    if include_debug:
        top_candidates = []
        if ml_candidates:
            top_candidates = [{"column": c["column"], "score": c["confidence"]} for c in ml_candidates[:5]]
        elif semantic_rankings:
            top_candidates = [{"column": r["column"], "score": r["score"]} for r in semantic_rankings[:5]]

        result["debug"] = {
            "strategy_used": "none",
            "threshold": ml_threshold if enable_ml else semantic_threshold,
            "top_candidates": top_candidates,
            "rejected_reason": "below_threshold" if top_candidates else "no_columns_available",
        }

    return result


def map_fields(
    dataset_columns: List[str],
    rule_fields: List[str],
    column_data: Optional[Dict[str, Sequence[str]]] = None,
    ml_threshold: float = 0.25,
    enable_ml: bool = True,
    enable_legacy_semantic: bool = False,
    semantic_threshold: float = 0.5,
    include_debug: bool = False,
) -> List[Dict[str, Any]]:
    """
    Maps multiple rule fields to dataset columns using the hybrid matching pipeline.
    
    Args:
        dataset_columns: List of available dataset columns.
        rule_fields: List of abstract fields from policy rules.
        column_data: Optional mapping of column names to observed cell values.
        ml_threshold: Decision threshold for Random Forest matching (default 0.25).
        enable_ml: Whether to invoke primary Random Forest matcher (default True).
        enable_legacy_semantic: Whether to enable legacy MiniLM fallback (default False).
        semantic_threshold: Confidence floor for legacy semantic fallback (default 0.5).
        include_debug: Boolean flag to include debugging candidates and metrics.
        
    Returns:
        List[Dict]: List of mapping result dictionaries for each rule field.
    """
    if not dataset_columns or not rule_fields:
        return []

    # Precompute embeddings only if legacy semantic matching is explicitly requested
    cached_embeddings = None
    if enable_legacy_semantic:
        try:
            from app.ai.embedding_service import get_batch_embeddings
            cached_embeddings = get_batch_embeddings(dataset_columns)
        except Exception:
            cached_embeddings = None

    results = []
    for field in rule_fields:
        mapping = map_single_field(
            rule_field=field,
            dataset_columns=dataset_columns,
            column_data=column_data,
            ml_threshold=ml_threshold,
            enable_ml=enable_ml,
            enable_legacy_semantic=enable_legacy_semantic,
            semantic_threshold=semantic_threshold,
            column_embeddings=cached_embeddings,
            include_debug=include_debug,
        )
        results.append(mapping)

    return results
