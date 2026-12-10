"""Automated tests for Stage S06 inference wrapper, validation, and Streamlit app (STEP-041).

Covers all OS Section 8.4 and 8.5 verification requirements:
- Hash-verified loading and fail-closed behavior on missing or corrupted artifacts
- Direct frozen-pipeline vs wrapper parity (0.0 tolerance on synthetic & train-only probes)
- Strict rejection of missing/extra/reordered/id/diagnosis/duplicate/non-numeric/NaN/Inf/malformed CSV inputs
- End-to-end Streamlit AppTest rendering across all 5 views (Home, Predict, Result, Performance, Dataset / About)
- Exact approved non-clinical disclaimer presence and held-out test lock preservation
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.data.load_wdbc import PREDICTOR_COLUMNS, load_wdbc_raw
from src.evaluation.metrics import extract_positive_scores, predictions_from_scores
from src.inference.predictor import (
    APPROVED_DISCLAIMER,
    DEFAULT_ARTIFACT_PATH,
    DEFAULT_MANIFEST_PATH,
    SYNTHETIC_DEMO_PROFILES,
    ArtifactIntegrityError,
    InputValidationError,
    build_synthetic_sample_csv,
    load_frozen_predictor,
)
from src.preprocessing.split import create_locked_split

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_FILE = REPO_ROOT / "app" / "app.py"
RAW_WDBC_FILE = REPO_ROOT / "data" / "raw" / "extracted" / "wdbc.data"


def _synthetic_df(profile_key: str = "synthetic_benign_median") -> pd.DataFrame:
    return pd.DataFrame(
        [SYNTHETIC_DEMO_PROFILES[profile_key]["values"]],
        columns=list(PREDICTOR_COLUMNS),
    )


class TestFrozenInferenceAndValidation(unittest.TestCase):
    """Verify STEP-037 integrity checks, STEP-039 validation, and STEP-041 parity."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = load_frozen_predictor()
        cls.direct_pipeline = joblib.load(DEFAULT_ARTIFACT_PATH)

    def test_01_valid_synthetic_profiles_and_direct_parity(self) -> None:
        rows = [
            SYNTHETIC_DEMO_PROFILES["synthetic_benign_median"]["values"],
            SYNTHETIC_DEMO_PROFILES["synthetic_malignant_median"]["values"],
            SYNTHETIC_DEMO_PROFILES["synthetic_intermediate_midpoint"]["values"],
        ]
        df = pd.DataFrame(rows, columns=list(PREDICTOR_COLUMNS))
        wrapped = self.predictor.predict_dataframe(df)

        direct_scores, direct_type, direct_threshold = extract_positive_scores(
            self.direct_pipeline, df
        )
        direct_preds = predictions_from_scores(direct_scores, direct_threshold)

        self.assertEqual(wrapped[0]["predicted_label"], "B")
        self.assertEqual(wrapped[1]["predicted_label"], "M")
        self.assertEqual(direct_type, self.predictor.metadata.score_type)
        self.assertEqual(direct_threshold, self.predictor.metadata.operating_threshold)

        max_diff = max(
            abs(w["score"] - float(ds)) for w, ds in zip(wrapped, direct_scores)
        )
        self.assertEqual(max_diff, 0.0)
        self.assertEqual(
            [w["predicted_class_int"] for w in wrapped],
            [int(p) for p in direct_preds],
        )

    def test_02_training_only_probe_parity(self) -> None:
        if not RAW_WDBC_FILE.is_file():
            self.skipTest("Local raw WDBC file not present in this checkout.")

        raw_df, meta = load_wdbc_raw(RAW_WDBC_FILE, verify_hash=True)
        bundle = create_locked_split(raw_df, source_sha256=meta.source_sha256)
        # Strictly training rows only; never touch held-out test rows before STEP-042.
        X_probe = bundle.X_train.iloc[:10].reset_index(drop=True)

        wrapped = self.predictor.predict_dataframe(X_probe)
        direct_scores, _, threshold = extract_positive_scores(self.direct_pipeline, X_probe)
        direct_preds = predictions_from_scores(direct_scores, threshold)

        max_diff = max(
            abs(w["score"] - float(ds)) for w, ds in zip(wrapped, direct_scores)
        )
        self.assertEqual(max_diff, 0.0)
        self.assertEqual(
            [w["predicted_class_int"] for w in wrapped],
            [int(p) for p in direct_preds],
        )

    def test_03_valid_in_memory_csv_upload_parity(self) -> None:
        csv_bytes = build_synthetic_sample_csv(include_midpoint=True).encode("utf-8")
        parsed_df = self.predictor.parse_csv_bytes(csv_bytes, allow_column_reorder=False)
        preds = self.predictor.predict_dataframe(parsed_df)
        self.assertEqual(len(preds), 3)
        self.assertEqual(preds[0]["predicted_label"], "B")
        self.assertEqual(preds[1]["predicted_label"], "M")

        direct_scores, _, _ = extract_positive_scores(self.direct_pipeline, parsed_df)
        max_diff = max(abs(p["score"] - float(ds)) for p, ds in zip(preds, direct_scores))
        self.assertEqual(max_diff, 0.0)

    def test_04_missing_and_extra_columns_rejected(self) -> None:
        df_missing = _synthetic_df().drop(columns=["radius_mean"])
        with self.assertRaises(InputValidationError):
            self.predictor.predict_dataframe(df_missing)

        df_extra = _synthetic_df().assign(extra_col=1.23)
        with self.assertRaises(InputValidationError):
            self.predictor.predict_dataframe(df_extra)

    def test_05_reordered_columns_rejected_by_default_and_exact_when_opted_in(self) -> None:
        df = _synthetic_df("synthetic_malignant_median")
        reordered_cols = list(reversed(PREDICTOR_COLUMNS))
        df_reordered = df[reordered_cols]

        with self.assertRaises(InputValidationError):
            self.predictor.predict_dataframe(df_reordered, allow_column_reorder=False)

        ref = self.predictor.predict_dataframe(df, allow_column_reorder=False)[0]
        aligned = self.predictor.predict_dataframe(df_reordered, allow_column_reorder=True)[0]
        self.assertEqual(aligned["predicted_class_int"], ref["predicted_class_int"])
        self.assertEqual(abs(aligned["score"] - ref["score"]), 0.0)

    def test_06_id_diagnosis_duplicate_and_empty_rejected(self) -> None:
        with self.assertRaises(InputValidationError):
            self.predictor.predict_dataframe(_synthetic_df().assign(id=99999))

        with self.assertRaises(InputValidationError):
            self.predictor.predict_dataframe(_synthetic_df().assign(diagnosis="M"))

        df_dup = pd.concat([_synthetic_df(), _synthetic_df()[["radius_mean"]]], axis=1)
        with self.assertRaises(InputValidationError):
            self.predictor.predict_dataframe(df_dup)

        empty_df = pd.DataFrame(columns=list(PREDICTOR_COLUMNS))
        with self.assertRaises(InputValidationError):
            self.predictor.predict_dataframe(empty_df)

    def test_07_nonnumeric_bool_nan_and_inf_rejected(self) -> None:
        df_str = _synthetic_df().astype({"texture_mean": object})
        df_str.loc[0, "texture_mean"] = "not-a-number"
        with self.assertRaises(InputValidationError):
            self.predictor.predict_dataframe(df_str)

        df_bool = _synthetic_df()
        df_bool["radius_mean"] = True
        with self.assertRaises(InputValidationError):
            self.predictor.predict_dataframe(df_bool)

        df_nan = _synthetic_df()
        df_nan.loc[0, "area_worst"] = np.nan
        with self.assertRaises(InputValidationError):
            self.predictor.predict_dataframe(df_nan)

        for inf_val in (np.inf, -np.inf):
            df_inf = _synthetic_df()
            df_inf.loc[0, "concavity_mean"] = inf_val
            with self.assertRaises(InputValidationError):
                self.predictor.predict_dataframe(df_inf)

    def test_08_malformed_and_empty_csv_rejected(self) -> None:
        for bad_bytes in (
            b"",
            b"   \n  ",
            b"\xff\xfe\x00\x01",
            b'col1,col2\n"unterminated,123\n',
            b"radius_mean,texture_mean\n12.0,17.0\n",
        ):
            with self.assertRaises(InputValidationError):
                self.predictor.parse_csv_bytes(bad_bytes)

    def test_09_missing_and_corrupted_artifact_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            missing_artifact = tmp / "does_not_exist.joblib"
            with self.assertRaises(ArtifactIntegrityError):
                load_frozen_predictor(
                    manifest_path=DEFAULT_MANIFEST_PATH,
                    artifact_path=missing_artifact,
                )

            missing_manifest = tmp / "missing_manifest.json"
            with self.assertRaises(ArtifactIntegrityError):
                load_frozen_predictor(manifest_path=missing_manifest)

            tampered = tmp / "tampered_pipeline.joblib"
            tampered.write_bytes(DEFAULT_ARTIFACT_PATH.read_bytes() + b"TAMPERED")
            with self.assertRaises(ArtifactIntegrityError):
                load_frozen_predictor(
                    manifest_path=DEFAULT_MANIFEST_PATH,
                    artifact_path=tampered,
                )

    def test_10_local_perturbation_explanation_integrity(self) -> None:
        exp = self.predictor.explain_single_perturbation(
            SYNTHETIC_DEMO_PROFILES["synthetic_malignant_median"]["values"]
        )
        self.assertEqual(len(exp["contributions"]), 30)
        abs_deltas = [c["abs_delta_margin"] for c in exp["contributions"]]
        self.assertEqual(abs_deltas, sorted(abs_deltas, reverse=True))
        self.assertTrue(all(np.isfinite(c["delta_margin"]) for c in exp["contributions"]))


class TestStreamlitAppEndToEnd(unittest.TestCase):
    """Run headless Streamlit AppTest across all 5 views and fail-closed states."""

    def test_11_all_five_views_render_cleanly_and_match_direct_parity(self) -> None:
        at = AppTest.from_file(str(APP_FILE), default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, msg=f"Home view exception: {at.exception}")

        home_markdown = "\n".join(m.value for m in at.markdown)
        self.assertIn(APPROVED_DISCLAIMER, home_markdown)
        self.assertIn("BreastWise AI", home_markdown)

        # Navigate to Predict view
        at.sidebar.radio[0].set_value("Predict").run()
        self.assertEqual(len(at.exception), 0, msg=f"Predict view exception: {at.exception}")
        predict_markdown = "\n".join(m.value for m in at.markdown)
        self.assertIn(APPROVED_DISCLAIMER, predict_markdown)

        # Load Synthetic Malignant-Like Demo and submit prediction form
        malignant_btn = next(
            b for b in at.button if "Malignant-Like" in b.label
        )
        malignant_btn.click().run()
        self.assertEqual(len(at.exception), 0)

        submit_btn = next(
            b for b in at.button if "Run Frozen Pipeline Prediction" in b.label
        )
        submit_btn.click().run()
        self.assertEqual(len(at.exception), 0, msg=f"Prediction submit exception: {at.exception}")

        # Verify UI prediction matches direct frozen pipeline with 0.0 score diff
        predictor = load_frozen_predictor()
        expected = predictor.predict_single(
            SYNTHETIC_DEMO_PROFILES["synthetic_malignant_median"]["values"]
        )
        bundle = at.session_state["last_prediction_bundle"]
        app_pred = bundle["predictions"][0]
        self.assertEqual(app_pred["predicted_label"], expected["predicted_label"])
        self.assertEqual(app_pred["model_id"], expected["model_id"])
        self.assertEqual(abs(app_pred["score"] - expected["score"]), 0.0)

        # Navigate to Result view
        at.sidebar.radio[0].set_value("Result").run()
        self.assertEqual(len(at.exception), 0, msg=f"Result view exception: {at.exception}")
        result_markdown = "\n".join(m.value for m in at.markdown)
        self.assertIn(APPROVED_DISCLAIMER, result_markdown)
        self.assertIn("Malignant (M)", result_markdown)

        # Navigate to Performance view — verify partition separation notice
        at.sidebar.radio[0].set_value("Performance").run()
        self.assertEqual(len(at.exception), 0, msg=f"Performance view exception: {at.exception}")
        if predictor.metadata.held_out_test_opened:
            perf_success = "\n".join(s.value for s in at.success)
            self.assertIn("Final Confirmatory Held-Out Test Complete", perf_success)
            self.assertIn("EVAL_FINAL_TEST_S07", perf_success)
            self.assertIn("n_test = 114", perf_success)
            self.assertIn("Training-Only 5-Fold Stratified Cross-Validation", perf_success)
        else:
            perf_infos = "\n".join(i.value for i in at.info)
            self.assertIn("Held-Out Test Pending", perf_infos)
            self.assertIn("Training-Only 5-Fold Stratified Cross-Validation", perf_infos)

        # Navigate to Dataset / About view — verify provenance and team members
        at.sidebar.radio[0].set_value("Dataset / About").run()
        self.assertEqual(len(at.exception), 0, msg=f"Dataset/About view exception: {at.exception}")
        about_markdown = "\n".join(m.value for m in at.markdown)
        self.assertIn("10.24432/C5DW2B", about_markdown)
        self.assertIn(APPROVED_DISCLAIMER, about_markdown)

    def test_12_app_fails_closed_cleanly_on_corrupted_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tampered = Path(tmpdir) / "bad.joblib"
            tampered.write_bytes(b"corrupted-model-bytes")
            old_env = os.environ.get("BREASTWISE_ARTIFACT_PATH")
            os.environ["BREASTWISE_ARTIFACT_PATH"] = str(tampered)
            try:
                at = AppTest.from_file(str(APP_FILE), default_timeout=30)
                at.run()
                self.assertEqual(len(at.exception), 0, msg=f"Fail-closed raised uncaught exception: {at.exception}")
                errors = "\n".join(e.value for e in at.error)
                self.assertIn("SHA-256 verification failed", errors)
                self.assertIn("fails closed", errors)
            finally:
                if old_env is None:
                    os.environ.pop("BREASTWISE_ARTIFACT_PATH", None)
                else:
                    os.environ["BREASTWISE_ARTIFACT_PATH"] = old_env

    def test_13_dark_mode_toggle_renders_all_views_cleanly(self) -> None:
        at = AppTest.from_file(str(APP_FILE), default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0)
        at.sidebar.toggle[0].set_value(True).run()
        self.assertTrue(at.session_state["ui_dark_mode"])
        for view in ("Home", "Predict", "Result", "Performance", "Dataset / About"):
            at.sidebar.radio[0].set_value(view).run()
            self.assertEqual(len(at.exception), 0, msg=f"Dark mode exception on {view}: {at.exception}")


if __name__ == "__main__":
    unittest.main()
