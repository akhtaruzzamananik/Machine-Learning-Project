"""Automated verification tests for S05 tuning, XAI feature alignment, and G06 freeze parity."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.load_wdbc import PREDICTOR_COLUMNS, load_wdbc_raw
from src.models.freeze import select_candidate_from_cv, verify_pipeline_reload_parity
from src.models.tuning import TUNING_SPECS, compute_search_space_sha256
from src.preprocessing.split import create_locked_split


class TestS05TuningXAIFreeze(unittest.TestCase):
    def test_three_distinct_families_preregistered(self) -> None:
        self.assertGreaterEqual(len(TUNING_SPECS), 3)
        families = {s.family for s in TUNING_SPECS}
        keys = {s.model_key for s in TUNING_SPECS}
        self.assertGreaterEqual(len(families), 3)
        self.assertEqual(len(keys), 3)
        hashes = {compute_search_space_sha256(s) for s in TUNING_SPECS}
        self.assertEqual(len(hashes), 3)

    def test_selection_tie_breaker_prefers_malignant_recall_in_band(self) -> None:
        mock_candidates = [
            {
                "model_id": "M_HIGH_AUC_LOW_REC",
                "display_name": "Model A",
                "family": "Fam A",
                "score_type": "predict_proba (uncalibrated)",
                "warning_count": 0,
                "cv_summary": {
                    "roc_auc_mean": 0.9960,
                    "roc_auc_sd": 0.004,
                    "malignant_recall_sensitivity_mean": 0.9400,
                    "malignant_f1_mean": 0.9550,
                },
                "oof_metrics": {"tp": 160, "fn": 10, "tn": 281, "fp": 4},
            },
            {
                "model_id": "M_IN_BAND_HIGH_REC",
                "display_name": "Model B",
                "family": "Fam B",
                "score_type": "predict_proba (uncalibrated)",
                "warning_count": 0,
                "cv_summary": {
                    "roc_auc_mean": 0.9950,
                    "roc_auc_sd": 0.005,
                    "malignant_recall_sensitivity_mean": 0.9650,
                    "malignant_f1_mean": 0.9700,
                },
                "oof_metrics": {"tp": 164, "fn": 6, "tn": 281, "fp": 4},
            },
        ]
        winner, rationale = select_candidate_from_cv(mock_candidates)
        self.assertEqual(winner["model_id"], "M_IN_BAND_HIGH_REC")
        self.assertFalse(rationale["held_out_test_used"])

    def test_frozen_artifact_exists_and_hash_parity_holds(self) -> None:
        frozen_dir = REPO_ROOT / "models" / "frozen"
        manifest_path = frozen_dir / "freeze_manifest.json"
        artifact_path = frozen_dir / "breastwise_selected_pipeline.joblib"
        if not manifest_path.exists():
            self.skipTest("Frozen artifact not generated yet; run src/models/run_s05_tuning_and_xai.py first.")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertFalse(manifest["selection_rationale"]["held_out_test_used"])
        if manifest["held_out_test_opened"]:
            eval_meta = manifest.get("final_evaluation", {})
            self.assertEqual(eval_meta.get("evaluation_id"), "EVAL_FINAL_TEST_S07")
            eval_path = REPO_ROOT / eval_meta["eval_report_path"]
            self.assertTrue(eval_path.is_file())
        self.assertEqual(manifest["predictor_columns"], list(PREDICTOR_COLUMNS))
        self.assertEqual(manifest["positive_class_label"], "M")
        self.assertEqual(manifest["classes_order"], [0, 1])

        import joblib

        loaded = joblib.load(artifact_path)
        raw_file = REPO_ROOT / "data" / "raw" / "extracted" / "wdbc.data"
        df, meta = load_wdbc_raw(raw_file, verify_hash=True)
        bundle = create_locked_split(df, source_sha256=meta.source_sha256)
        parity = verify_pipeline_reload_parity(
            loaded,
            artifact_path,
            manifest["artifact_sha256"],
            bundle.X_train.iloc[:15],
        )
        self.assertTrue(parity["parity_passed"])
        self.assertEqual(parity["max_score_abs_diff"], 0.0)
        self.assertEqual(manifest["operating_threshold"], parity["threshold"])


if __name__ == "__main__":
    unittest.main()
