"""Automated verification tests for Stage S07 final confirmatory held-out test evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.load_wdbc import ID_COLUMN, load_wdbc_raw

EVAL_JSON = REPO_ROOT / "reports" / "evaluation" / "EVAL_FINAL_TEST_S07.json"
TAB12_CSV = REPO_ROOT / "reports" / "tables" / "TAB12_final_heldout_test_metrics.csv"
TAB13_CSV = REPO_ROOT / "reports" / "tables" / "TAB13_final_test_error_summary.csv"
FIG13_PNG = REPO_ROOT / "reports" / "figures" / "FIG13_final_test_confusion_and_roc.png"
FIG14_PNG = REPO_ROOT / "reports" / "figures" / "FIG14_cv_vs_final_test_comparison.png"
NB05_PATH = REPO_ROOT / "notebooks" / "05_final_heldout_evaluation.ipynb"
MANIFEST_PATH = REPO_ROOT / "models" / "frozen" / "freeze_manifest.json"
ARTIFACT_PATH = REPO_ROOT / "models" / "frozen" / "breastwise_selected_pipeline.joblib"
RAW_WDBC_FILE = REPO_ROOT / "data" / "raw" / "extracted" / "wdbc.data"

EXPECTED_FROZEN_SHA256 = "230A42D47A0F5BBAE0224B9A2B0E4251D3B2BF9A9C2FA490DC4344D2A4CFB4AC"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


class TestFinalEvaluationS07(unittest.TestCase):
    def test_01_all_public_s07_artifacts_exist_and_nonempty(self) -> None:
        for path in (EVAL_JSON, TAB12_CSV, TAB13_CSV, FIG13_PNG, FIG14_PNG, NB05_PATH):
            self.assertTrue(path.is_file(), msg=f"Missing S07 artifact: {path}")
            self.assertGreater(path.stat().st_size, 0, msg=f"Empty S07 artifact: {path}")

    def test_02_freeze_integrity_and_no_post_test_modification(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        report = json.loads(EVAL_JSON.read_text(encoding="utf-8"))

        # Frozen pipeline artifact SHA-256 MUST never change after opening X_test
        self.assertEqual(_sha256(ARTIFACT_PATH), EXPECTED_FROZEN_SHA256)
        self.assertEqual(manifest["artifact_sha256"], EXPECTED_FROZEN_SHA256)
        self.assertEqual(report["hashes_verified_pre_test"]["artifact_sha256"], EXPECTED_FROZEN_SHA256)

        # Selection rationale must remain strictly training-only
        self.assertFalse(manifest["selection_rationale"]["held_out_test_used"])
        self.assertTrue(manifest["held_out_test_opened"])
        self.assertTrue(report["single_confirmatory_run"])
        self.assertFalse(report["model_modified_after_test"])
        self.assertFalse(report["threshold_modified_after_test"])

        # Manifest final_evaluation matches saved EVAL_FINAL_TEST_S07.json hash
        fe = manifest["final_evaluation"]
        self.assertEqual(fe["evaluation_id"], "EVAL_FINAL_TEST_S07")
        self.assertEqual(fe["eval_report_sha256"], _sha256(EVAL_JSON))
        self.assertTrue(report["direct_vs_wrapper_parity"]["preds_identical"])
        self.assertEqual(report["direct_vs_wrapper_parity"]["max_score_abs_diff"], 0.0)

    def test_03_confusion_counts_metrics_and_cis_reconcile_mathematically(self) -> None:
        report = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
        tm = report["test_metrics"]

        tp, fn, tn, fp = int(tm["tp"]), int(tm["fn"]), int(tm["tn"]), int(tm["fp"])
        self.assertEqual(tp + fn, 42)
        self.assertEqual(tn + fp, 72)
        self.assertEqual(tp + fn + tn + fp, 114)
        self.assertEqual(tm["n_total"], 114)
        self.assertEqual(tm["n_malignant"], 42)
        self.assertEqual(tm["n_benign"], 72)

        acc = (tp + tn) / 114.0
        prec = tp / (tp + fp)
        rec = tp / 42.0
        spec = tn / 72.0
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn)

        self.assertAlmostEqual(tm["accuracy"], acc, places=5)
        self.assertAlmostEqual(tm["malignant_precision"], prec, places=5)
        self.assertAlmostEqual(tm["malignant_recall_sensitivity"], rec, places=5)
        self.assertAlmostEqual(tm["specificity"], spec, places=5)
        self.assertAlmostEqual(tm["malignant_f1"], f1, places=5)
        self.assertGreater(tm["roc_auc"], 0.95)
        self.assertLessEqual(tm["roc_auc"], 1.0)

        # Verify Wilson 95% CIs bracket point estimates cleanly
        for k, (lo, hi) in report["wilson_95ci"].items():
            val = float(tm[k])
            self.assertGreaterEqual(lo, 0.0)
            self.assertLessEqual(hi, 1.0)
            self.assertLessEqual(lo, val + 1e-6)
            self.assertGreaterEqual(hi, val - 1e-6)

        # Verify TAB12 & TAB13 consistency
        tab12 = pd.read_csv(TAB12_CSV)
        self.assertEqual(len(tab12), 6)
        tab13 = pd.read_csv(TAB13_CSV)
        self.assertEqual(len(tab13), fn + fp)

    def test_04_zero_raw_wdbc_ids_in_public_s07_outputs(self) -> None:
        if not RAW_WDBC_FILE.is_file():
            self.skipTest("Local git-ignored raw WDBC file not present.")
        raw_df, _ = load_wdbc_raw(RAW_WDBC_FILE, verify_hash=True)
        # Check long (>=6-digit) WDBC record IDs to avoid spurious hits on small numbers/hashes
        long_ids = [str(int(v)) for v in raw_df[ID_COLUMN].tolist() if len(str(int(v))) >= 6]
        public_texts = {
            EVAL_JSON.name: EVAL_JSON.read_text(encoding="utf-8"),
            TAB12_CSV.name: TAB12_CSV.read_text(encoding="utf-8"),
            TAB13_CSV.name: TAB13_CSV.read_text(encoding="utf-8"),
        }
        for fname, content in public_texts.items():
            for rid in long_ids:
                self.assertNotIn(rid, content, msg=f"Raw WDBC ID {rid} leaked in {fname}!")

    def test_05_executed_final_notebook_has_zero_errors_and_embedded_figures(self) -> None:
        nb = json.loads(NB05_PATH.read_text(encoding="utf-8"))
        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 10)
        errors = [
            out
            for c in cells
            for out in c.get("outputs", [])
            if out.get("output_type") == "error"
        ]
        stderrs = [
            out
            for c in cells
            for out in c.get("outputs", [])
            if out.get("name") == "stderr"
        ]
        images = [
            out
            for c in cells
            for out in c.get("outputs", [])
            if "image/png" in out.get("data", {})
        ]
        self.assertEqual(len(errors), 0, msg=f"Notebook contains errors: {errors}")
        self.assertEqual(len(stderrs), 0, msg=f"Notebook contains stderr output: {stderrs}")
        self.assertGreaterEqual(len(images), 2)


if __name__ == "__main__":
    unittest.main()
