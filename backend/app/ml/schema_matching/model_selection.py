"""
Model Selection, Hyperparameter Evaluation, and Threshold Tuning for Schema Matching.

Implements strict benchmark-preserving training and evaluation:
  - Models fit ONLY on the training split.
  - StandardScaler fits ONLY on the training split (for Logistic Regression & Linear SVM).
  - Classification thresholds are tuned strictly on the VALIDATION split to maximize F1.
  - The final selected model and threshold are frozen and evaluated once on the TEST split.
"""

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .evaluation import compute_classification_metrics
from .feature_engineering import CompositeFeatureExtractor


@dataclass
class ModelEvaluationResult:
    """Holds evaluation metrics for a specific model configuration."""
    model_name: str
    model_family: str  # 'Logistic Regression', 'Random Forest', 'Linear SVM'
    hyperparameters: Dict[str, Any]
    selected_threshold: float
    val_accuracy: float
    val_precision: float
    val_recall: float
    val_f1: float
    val_roc_auc: float
    val_tp: int
    val_tn: int
    val_fp: int
    val_fn: int
    test_accuracy: Optional[float] = None
    test_precision: Optional[float] = None
    test_recall: Optional[float] = None
    test_f1: Optional[float] = None
    test_roc_auc: Optional[float] = None
    test_tp: Optional[int] = None
    test_tn: Optional[int] = None
    test_fp: Optional[int] = None
    test_fn: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["hyperparameters"] = json.dumps(self.hyperparameters)
        return d


def load_feature_datasets(
    train_path: Union[str, Path] = "data/dpc_adaptation/t2d_features_train.csv",
    valid_path: Union[str, Path] = "data/dpc_adaptation/t2d_features_valid.csv",
    test_path: Union[str, Path] = "data/dpc_adaptation/t2d_features_test.csv",
) -> Dict[str, Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]]:
    """
    Loads serialized feature matrices and separates feature matrix X, target y, and metadata.
    
    Returns:
        Dictionary mapping split name ('train', 'valid', 'test') to (X, y, metadata).
    """
    extractor = CompositeFeatureExtractor()
    feature_names = extractor.feature_names

    datasets = {}
    for name, p in [("train", train_path), ("valid", valid_path), ("test", test_path)]:
        file_path = Path(p)
        if not file_path.exists():
            raise FileNotFoundError(f"Feature dataset not found: {file_path}")

        df = pd.read_csv(file_path)

        # Validate feature columns exist in exact expected order
        missing_cols = [c for c in feature_names if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing expected features in {file_path}: {missing_cols}")

        X = df[feature_names].copy()
        if X.isna().sum().sum() > 0:
            raise ValueError(f"Feature matrix {file_path} contains NaNs.")

        if "label" not in df.columns:
            raise ValueError(f"Missing 'label' column in {file_path}")
        y = df["label"].values.astype(int)

        meta_cols = [c for c in ("split", "table_name", "source_column", "source_index", "target_column", "target_index", "label") if c in df.columns]
        metadata = df[meta_cols].copy()

        datasets[name] = (X, y, metadata)

    return datasets


def find_best_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Optional[Sequence[float]] = None,
) -> Tuple[float, Dict[str, Any]]:
    """
    Finds the probability decision threshold that maximizes validation F1 score.
    
    Args:
        y_true: True binary targets (0 or 1).
        y_prob: Predicted probabilities for the positive class (label=1).
        thresholds: Search grid of thresholds. Defaults to 0.10 to 0.90 in steps of 0.05.
        
    Returns:
        Tuple of (best_threshold, metrics_dict_at_best_threshold).
    """
    if thresholds is None:
        thresholds = [round(t, 2) for t in np.arange(0.10, 0.95, 0.05)]

    best_th = 0.50
    best_f1 = -1.0
    best_metrics: Dict[str, Any] = {}

    for th in thresholds:
        y_pred = (y_prob >= th).astype(int)
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        acc = float(accuracy_score(y_true, y_pred))

        # Tie-breaker: prioritize threshold closest to 0.5 or with higher precision
        is_better = (f1 > best_f1) or (math.isclose(f1, best_f1, abs_tol=1e-5) and abs(th - 0.5) < abs(best_th - 0.5))
        if is_better:
            best_f1 = f1
            best_th = th
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
            tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
            try:
                auc = float(roc_auc_score(y_true, y_prob))
            except Exception:
                auc = 0.0

            best_metrics = {
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(auc, 4),
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
            }

    return best_th, best_metrics


def build_candidate_models(random_state: int = 42) -> List[Dict[str, Any]]:
    """
    Builds the model configurations to evaluate across the three algorithms:
      1. Logistic Regression (L2, L1 with liblinear, varying C, class_weight='balanced')
      2. Random Forest (varying n_estimators, max_depth, min_samples_leaf, class_weight)
      3. Linear SVM (LinearSVC with CalibratedClassifierCV cv=3 on train, varying C)
    """
    candidates = []

    # 1. Logistic Regression Candidates
    for penalty, solver in [("l2", "lbfgs"), ("l1", "liblinear")]:
        for c_val in [0.01, 0.1, 1.0, 10.0]:
            name = f"LogisticRegression(penalty={penalty}, C={c_val})"
            # Use Pipeline so StandardScaler is fit ONLY on train during pipe.fit(X_train)
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    penalty=penalty,
                    C=c_val,
                    solver=solver,
                    class_weight="balanced",
                    random_state=random_state,
                    max_iter=3000,
                )),
            ])
            candidates.append({
                "name": name,
                "family": "Logistic Regression",
                "pipeline": pipe,
                "hyperparameters": {
                    "penalty": penalty,
                    "C": c_val,
                    "solver": solver,
                    "class_weight": "balanced",
                    "scaler": "StandardScaler",
                    "random_state": random_state,
                },
            })

    # 2. Random Forest Candidates
    for n_est in [200, 400]:
        for depth in [None, 10, 20]:
            for leaf in [1, 2, 5]:
                for cw in ["balanced", "balanced_subsample"]:
                    d_str = "None" if depth is None else str(depth)
                    name = f"RandomForest(n={n_est}, depth={d_str}, leaf={leaf}, cw={cw})"
                    rf = RandomForestClassifier(
                        n_estimators=n_est,
                        max_depth=depth,
                        min_samples_leaf=leaf,
                        class_weight=cw,
                        random_state=random_state,
                        n_jobs=-1,
                    )
                    candidates.append({
                        "name": name,
                        "family": "Random Forest",
                        "pipeline": rf,
                        "hyperparameters": {
                            "n_estimators": n_est,
                            "max_depth": depth,
                            "min_samples_leaf": leaf,
                            "class_weight": cw,
                            "random_state": random_state,
                        },
                    })

    # 3. Linear SVM Candidates (LinearSVC + CalibratedClassifierCV)
    for c_val in [0.01, 0.1, 1.0, 10.0]:
        name = f"LinearSVM(C={c_val}, calib=sigmoid)"
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", CalibratedClassifierCV(
                estimator=LinearSVC(
                    C=c_val,
                    class_weight="balanced",
                    random_state=random_state,
                    max_iter=5000,
                ),
                method="sigmoid",
                cv=3,
            )),
        ])
        candidates.append({
            "name": name,
            "family": "Linear SVM",
            "pipeline": pipe,
            "hyperparameters": {
                "C": c_val,
                "class_weight": "balanced",
                "calibration": "sigmoid (cv=3)",
                "scaler": "StandardScaler",
                "random_state": random_state,
            },
        })

    return candidates


def train_and_evaluate_candidates(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame,
    y_valid: np.ndarray,
    candidates: List[Dict[str, Any]],
) -> Tuple[List[ModelEvaluationResult], Dict[str, Any]]:
    """
    Trains each candidate model on TRAIN ONLY, tunes the decision threshold on VALID ONLY,
    and returns ranked evaluation results.
    """
    results: List[ModelEvaluationResult] = []

    for c in candidates:
        name = c["name"]
        family = c["family"]
        model = c["pipeline"]
        params = c["hyperparameters"]

        # FIT ONLY ON TRAIN
        model.fit(X_train.values, y_train)

        # PREDICT PROBABILITIES ON VALIDATION
        if hasattr(model, "predict_proba"):
            probs_val = model.predict_proba(X_valid.values)[:, 1]
        else:
            # Fallback for models with decision_function
            scores = model.decision_function(X_valid.values)
            probs_val = 1.0 / (1.0 + np.exp(-scores))

        # TUNE THRESHOLD STRICTLY ON VALIDATION F1
        best_th, val_metrics = find_best_threshold(y_valid, probs_val)

        res = ModelEvaluationResult(
            model_name=name,
            model_family=family,
            hyperparameters=params,
            selected_threshold=best_th,
            val_accuracy=val_metrics["accuracy"],
            val_precision=val_metrics["precision"],
            val_recall=val_metrics["recall"],
            val_f1=val_metrics["f1_score"],
            val_roc_auc=val_metrics["roc_auc"],
            val_tp=val_metrics["tp"],
            val_tn=val_metrics["tn"],
            val_fp=val_metrics["fp"],
            val_fn=val_metrics["fn"],
        )
        results.append(res)
        # Store fitted model and selected threshold on candidate dict
        c["fitted_model"] = model
        c["selected_threshold"] = best_th

    # Rank results by Validation F1 descending
    results.sort(key=lambda r: r.val_f1, reverse=True)

    # Find the winning candidate
    best_res = results[0]
    best_candidate = next(c for c in candidates if c["name"] == best_res.model_name)

    return results, best_candidate


def evaluate_final_on_test(
    candidate: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """
    Evaluates the frozen winning model exactly once on the unseen TEST set
    using the threshold selected during validation.
    """
    model = candidate["fitted_model"]
    th = candidate["selected_threshold"]

    if hasattr(model, "predict_proba"):
        probs_test = model.predict_proba(X_test.values)[:, 1]
    else:
        scores = model.decision_function(X_test.values)
        probs_test = 1.0 / (1.0 + np.exp(-scores))

    preds_test = (probs_test >= th).astype(int)

    acc = float(accuracy_score(y_test, preds_test))
    p = float(precision_score(y_test, preds_test, zero_division=0))
    r = float(recall_score(y_test, preds_test, zero_division=0))
    f1 = float(f1_score(y_test, preds_test, zero_division=0))
    try:
        auc = float(roc_auc_score(y_test, probs_test))
    except Exception:
        auc = 0.0

    cm = confusion_matrix(y_test, preds_test, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    return {
        "test_accuracy": round(acc, 4),
        "test_precision": round(p, 4),
        "test_recall": round(r, 4),
        "test_f1": round(f1, 4),
        "test_roc_auc": round(auc, 4),
        "test_tp": tp,
        "test_tn": tn,
        "test_fp": fp,
        "test_fn": fn,
        "confusion_matrix": cm,
    }
