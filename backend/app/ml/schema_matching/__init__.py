"""
T2D-SM-WH Schema Matching Dataset & Pipeline Module.

This package provides:
- T2DLoader: Memory-conscious, validated loader for the T2D-SM-WH benchmark.
- CorrespondenceRecord: Structured dataclass representing a labeled column pair.
- T2DSplit: Container for a benchmark split (train, valid, test).
- ValidationErrorItem: Structured error record for invalid correspondences.
- eda: Exploratory data analysis utilities and reports.
- feature_engineering: Reusable classical ML feature extractor and transformers.
- evaluation: Classification metrics and tabular report generators.
- model_selection: Hyperparameter tuning, candidate selection, threshold tuning.
- train: End-to-end model training and final evaluation pipeline.
"""

from .loader import (
    CorrespondenceRecord,
    TableMetadata,
    T2DLoader,
    T2DSplit,
    T2DValidationError,
    ValidationErrorItem,
)
from .evaluation import compute_classification_metrics, format_metrics_table
from .feature_engineering import (
    BaseFeatureExtractor,
    CompositeFeatureExtractor,
    FeatureMatrix,
    extract_all_splits,
    normalize_header,
    tokenize_header,
    levenshtein_distance,
    infer_column_type,
    compute_column_profile,
)
from .model_selection import (
    ModelEvaluationResult,
    build_candidate_models,
    evaluate_final_on_test,
    find_best_threshold,
    load_feature_datasets,
    train_and_evaluate_candidates,
)
from .train import run_training_pipeline

__all__ = [
    "CorrespondenceRecord",
    "TableMetadata",
    "T2DLoader",
    "T2DSplit",
    "T2DValidationError",
    "ValidationErrorItem",
    "compute_classification_metrics",
    "format_metrics_table",
    "BaseFeatureExtractor",
    "CompositeFeatureExtractor",
    "FeatureMatrix",
    "extract_all_splits",
    "normalize_header",
    "tokenize_header",
    "levenshtein_distance",
    "infer_column_type",
    "compute_column_profile",
    "ModelEvaluationResult",
    "build_candidate_models",
    "evaluate_final_on_test",
    "find_best_threshold",
    "load_feature_datasets",
    "train_and_evaluate_candidates",
    "run_training_pipeline",
]
