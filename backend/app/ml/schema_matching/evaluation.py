"""
Evaluation utilities for schema-matching classification.

Provides standard binary classification metrics (Precision, Recall, F1, Accuracy)
and per-table match evaluation suited for the T2D-SM-WH benchmark.
"""

from typing import Any, Dict, List, Optional, Sequence
import numpy as np


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Computes standard evaluation metrics for binary schema correspondence classification.
    
    Args:
        y_true: Ground truth binary labels (0 or 1).
        y_pred: Predicted binary labels (0 or 1).
        y_prob: Optional predicted probabilities for positive class (label=1).
        
    Returns:
        Dictionary of metrics including precision, recall, f1, accuracy, and confusion counts.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)

    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    tn = int(np.sum((y_t == 0) & (y_p == 0)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))

    total = len(y_t)
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    metrics: Dict[str, Any] = {
        "total_samples": total,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "specificity": round(specificity, 4),
    }

    if y_prob is not None:
        try:
            from sklearn.metrics import roc_auc_score, average_precision_score
            y_scores = np.asarray(y_prob, dtype=float)
            if len(np.unique(y_t)) > 1:
                metrics["roc_auc"] = round(float(roc_auc_score(y_t, y_scores)), 4)
                metrics["pr_auc"] = round(float(average_precision_score(y_t, y_scores)), 4)
        except Exception:
            pass

    return metrics


def format_metrics_table(metrics: Dict[str, Any], title: str = "Evaluation Metrics") -> str:
    """
    Formats classification metrics into a clean markdown table.
    """
    lines = [
        f"### {title}",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| **Total Samples** | {metrics.get('total_samples', 0)} |",
        f"| **True Positives (TP)** | {metrics.get('true_positives', 0)} |",
        f"| **False Positives (FP)** | {metrics.get('false_positives', 0)} |",
        f"| **True Negatives (TN)** | {metrics.get('true_negatives', 0)} |",
        f"| **False Negatives (FN)** | {metrics.get('false_negatives', 0)} |",
        f"| **Accuracy** | {metrics.get('accuracy', 0.0):.4f} |",
        f"| **Precision** | {metrics.get('precision', 0.0):.4f} |",
        f"| **Recall** | {metrics.get('recall', 0.0):.4f} |",
        f"| **F1 Score** | {metrics.get('f1_score', 0.0):.4f} |",
        f"| **Specificity** | {metrics.get('specificity', 0.0):.4f} |",
    ]
    if "roc_auc" in metrics:
        lines.append(f"| **ROC-AUC** | {metrics['roc_auc']:.4f} |")
    if "pr_auc" in metrics:
        lines.append(f"| **PR-AUC** | {metrics['pr_auc']:.4f} |")

    lines.append("")
    return "\n".join(lines)
