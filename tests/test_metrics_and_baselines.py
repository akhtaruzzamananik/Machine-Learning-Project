"""Unit and integration verification tests for S04 metrics and 8-model baselines."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.load_wdbc import load_wdbc_raw
from src.evaluation.metrics import (
    compute_binary_metrics,
    extract_positive_scores,
    predictions_from_scores,
)
from src.models.baselines import BASELINE_SPECS, build_baseline_pipeline, compute_config_sha256
from src.preprocessing.split import create_locked_split


class _MockReversedClassesEstimator:
    """Mock classifier whose classes_ order is reversed ([1, 0]) to verify index mapping."""

    def __init__(self) -> None:
        self.classes_ = np.array([1, 0])

    def predict_proba(self, X):
        # Column 0 corresponds to class 1 (positive), Column 1 corresponds to class 0
        pos = np.linspace(0.1, 0.9, len(X))
        return np.column_stack([pos, 1.0 - pos])


class TestMetricsAndBaselines(unittest.TestCase):
    def test_hand_calculated_confusion_matrix_and_metrics(self) -> None:
        """Verify exact metric values against a hand-computed 20-sample example.

        Constructed counts (positive = 1):
            TP = 8, FN = 2  (10 true positives)
            TN = 7, FP = 3  (10 true negatives)
        Hand calculations:
            Accuracy    = (8 + 7) / 20 = 0.75
            Precision   = 8 / (8 + 3)  = 8 / 11
            Recall      = 8 / (8 + 2)  = 0.80
            Specificity = 7 / (7 + 3)  = 0.70
            F1          = 2 * (8/11) * 0.8 / (8/11 + 0.8) = 16 / 21
        """
        y_true = np.array([1] * 10 + [0] * 10, dtype="int64")
        y_score = np.array(
            # 8 TP (scores >= 0.5), 2 FN (scores < 0.5)
            [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.40, 0.35]
            # 3 FP (scores >= 0.5), 7 TN (scores < 0.5)
            + [0.58, 0.55, 0.52, 0.45, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05],
            dtype="float64",
        )
        y_pred = predictions_from_scores(y_score, threshold=0.50)
        m = compute_binary_metrics(y_true, y_pred, y_score, threshold=0.50)

        self.assertEqual((m["tp"], m["fn"], m["tn"], m["fp"]), (8, 2, 7, 3))
        self.assertAlmostEqual(m["accuracy"], 15.0 / 20.0, places=12)
        self.assertAlmostEqual(m["malignant_precision"], 8.0 / 11.0, places=12)
        self.assertAlmostEqual(m["malignant_recall_sensitivity"], 8.0 / 10.0, places=12)
        self.assertAlmostEqual(m["specificity"], 7.0 / 10.0, places=12)
        self.assertAlmostEqual(m["malignant_f1"], 16.0 / 21.0, places=12)
        # Hand-calculated ROC-AUC: among 10*10=100 (pos, neg) pairs:
        # 8 high positives beat all 10 negatives = 80
        # 0.40 beats 6 negatives (0.30..0.05) = 6
        # 0.35 beats 6 negatives (0.30..0.05) = 6 -> total 92 / 100 = 0.92
        self.assertAlmostEqual(m["roc_auc"], 0.92, places=12)

    def test_zero_denominator_returns_nan_not_zero(self) -> None:
        # All predicted negative (TP=0, FP=0 -> precision denominator is 0)
        y_true = np.array([1, 1, 0, 0], dtype="int64")
        y_pred = np.array([0, 0, 0, 0], dtype="int64")
        y_score = np.array([0.4, 0.3, 0.2, 0.1], dtype="float64")
        m = compute_binary_metrics(y_true, y_pred, y_score, threshold=0.50)
        self.assertTrue(math.isnan(m["malignant_precision"]))
        self.assertTrue(math.isnan(m["malignant_f1"]))
        self.assertAlmostEqual(m["roc_auc"], 1.0, places=12)

    def test_reversed_classes_order_maps_positive_class_correctly(self) -> None:
        est = _MockReversedClassesEstimator()
        scores, stype, thresh = extract_positive_scores(est, np.zeros((5, 2)))
        self.assertEqual(stype, "predict_proba (uncalibrated)")
        self.assertEqual(thresh, 0.50)
        self.assertTrue(np.allclose(scores, np.linspace(0.1, 0.9, 5)))

    def test_eight_baseline_catalog_coverage_and_pipeline_smoke(self) -> None:
        self.assertEqual(len(BASELINE_SPECS), 8)
        families = {s.family for s in BASELINE_SPECS}
        self.assertGreaterEqual(len(families), 5)
        hashes = {compute_config_sha256(s) for s in BASELINE_SPECS}
        self.assertEqual(len(hashes), 8)

        raw_file = REPO_ROOT / "data" / "raw" / "extracted" / "wdbc.data"
        df, meta = load_wdbc_raw(raw_file, verify_hash=True)
        bundle = create_locked_split(df, source_sha256=meta.source_sha256)

        # Quick fit/score check on small training subset only (never touching X_test)
        X_sub = bundle.X_train.iloc[:60]
        y_sub = bundle.y_train[:60]
        for spec in BASELINE_SPECS:
            pipe = build_baseline_pipeline(spec.model_key)
            pipe.fit(X_sub, y_sub)
            scores, _, thresh = extract_positive_scores(pipe, X_sub)
            preds = predictions_from_scores(scores, thresh)
            self.assertEqual(len(preds), len(y_sub))


if __name__ == "__main__":
    unittest.main()
