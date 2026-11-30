"""Canonical binary classification metric contract (STEP-024).

Conventions (aligned with docs/evaluation_protocol_v1.md and OS Appendix D):
- Negative class: 0 = Benign (B)
- Positive class: 1 = Malignant (M)
- Confusion matrix layout (labels=[0, 1]):
      [[TN, FP],
       [FN, TP]]
- Undefined ratios (zero denominator) return float('nan') rather than silent 0.0.
- ROC-AUC is computed strictly from continuous scores (predict_proba or
  decision_function), never from hard predicted labels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return float("nan")
    return float(numerator / denominator)


def extract_positive_scores(estimator: Any, X: Any) -> tuple[np.ndarray, str, float]:
    """Return continuous positive-class (label=1) score, score type, and default threshold.

    Explicitly inspects estimator.classes_ so positive class column mapping is
    never silently assumed.
    """
    classes = list(estimator.classes_)
    if 1 not in classes or 0 not in classes:
        raise ValueError(f"Expected binary classes {{0, 1}}, got {classes}.")
    pos_idx = classes.index(1)

    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        scores = np.asarray(proba[:, pos_idx], dtype="float64")
        return scores, "predict_proba (uncalibrated)", 0.50

    if hasattr(estimator, "decision_function"):
        raw_margin = np.asarray(estimator.decision_function(X), dtype="float64")
        # In sklearn binary classifiers, decision_function > 0 corresponds to classes_[1]
        scores = raw_margin if pos_idx == 1 else -raw_margin
        return scores, "decision_function (uncalibrated margin)", 0.0

    raise TypeError(
        f"Estimator {type(estimator).__name__} provides neither predict_proba nor decision_function."
    )


def predictions_from_scores(y_score: np.ndarray, threshold: float) -> np.ndarray:
    """Convert continuous scores to binary predictions using >= threshold."""
    arr = np.asarray(y_score, dtype="float64")
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values detected in continuous prediction scores.")
    return (arr >= threshold).astype("int64")


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.50,
    score_type: str = "predict_proba (uncalibrated)",
) -> dict[str, Any]:
    """Compute all six required CSE431 metrics plus exact confusion counts and denominators."""
    yt = np.asarray(y_true, dtype="int64")
    yp = np.asarray(y_pred, dtype="int64")
    ys = np.asarray(y_score, dtype="float64")

    if not (len(yt) == len(yp) == len(ys)):
        raise ValueError("y_true, y_pred, and y_score must have identical lengths.")
    if not set(np.unique(yt)).issubset({0, 1}):
        raise ValueError(f"y_true contains invalid labels: {set(np.unique(yt))}")
    if not set(np.unique(yp)).issubset({0, 1}):
        raise ValueError(f"y_pred contains invalid labels: {set(np.unique(yp))}")
    if not np.isfinite(ys).all():
        raise ValueError("y_score contains non-finite values.")

    cm = confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    n_total = tn + fp + fn + tp
    n_malignant = tp + fn
    n_benign = tn + fp

    accuracy = _safe_divide(tp + tn, n_total)
    precision_m = _safe_divide(tp, tp + fp)
    recall_m = _safe_divide(tp, tp + fn)
    specificity = _safe_divide(tn, tn + fp)
    if np.isnan(precision_m) or np.isnan(recall_m) or (precision_m + recall_m) == 0.0:
        f1_m = float("nan")
    else:
        f1_m = float(2.0 * precision_m * recall_m / (precision_m + recall_m))

    if len(np.unique(yt)) < 2:
        roc_auc = float("nan")
    else:
        roc_auc = float(roc_auc_score(yt, ys))

    return {
        "positive_class": "M (1)",
        "threshold": float(threshold),
        "score_type": score_type,
        "n_total": n_total,
        "n_malignant": n_malignant,
        "n_benign": n_benign,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": accuracy,
        "malignant_precision": precision_m,
        "malignant_recall_sensitivity": recall_m,
        "specificity": specificity,
        "malignant_f1": f1_m,
        "roc_auc": roc_auc,
    }
