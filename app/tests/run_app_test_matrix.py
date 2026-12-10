"""Generate Stage S06 machine-readable App Test Matrix and Readiness Report (STEP-041).

Executes every required OS Section 8.4 / 8.5 verification case (valid synthetic inputs,
training-only probe parity, CSV upload parity, all negative validation cases, missing/
corrupted artifact fail-closed checks, and headless Streamlit AppTest across all 5 views)
and writes:
- reports/app_tests/app_test_matrix.csv
- reports/app_tests/s06_app_readiness_report.json
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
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

OUTPUT_DIR = REPO_ROOT / "reports" / "app_tests"
APP_FILE = REPO_ROOT / "app" / "app.py"
RAW_WDBC_FILE = REPO_ROOT / "data" / "raw" / "extracted" / "wdbc.data"


def _git_head_short() -> str:
    try:
        out = subprocess.check_output(
            [
                "git",
                "-c",
                f"safe.directory={REPO_ROOT.as_posix()}",
                "rev-parse",
                "--short",
                "HEAD",
            ],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _run_case(
    case_id: str,
    category: str,
    description: str,
    expected_behavior: str,
    fn: Callable[[], str],
) -> dict[str, Any]:
    try:
        observed = fn()
        return {
            "case_id": case_id,
            "category": category,
            "description": description,
            "expected_behavior": expected_behavior,
            "observed_outcome": observed,
            "status": "PASS",
        }
    except Exception as exc:
        return {
            "case_id": case_id,
            "category": category,
            "description": description,
            "expected_behavior": expected_behavior,
            "observed_outcome": f"{type(exc).__name__}: {exc}",
            "status": "FAIL",
        }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictor = load_frozen_predictor()
    direct_pipeline = joblib.load(DEFAULT_ARTIFACT_PATH)
    parity_records: list[dict[str, Any]] = []

    def _base_df(key: str = "synthetic_benign_median") -> pd.DataFrame:
        return pd.DataFrame(
            [SYNTHETIC_DEMO_PROFILES[key]["values"]],
            columns=list(PREDICTOR_COLUMNS),
        )

    cases: list[dict[str, Any]] = []

    # 1. Valid synthetic profiles + direct pipeline parity
    def case_valid_synthetic() -> str:
        keys = [
            "synthetic_benign_median",
            "synthetic_malignant_median",
            "synthetic_intermediate_midpoint",
        ]
        df = pd.DataFrame(
            [SYNTHETIC_DEMO_PROFILES[k]["values"] for k in keys],
            columns=list(PREDICTOR_COLUMNS),
        )
        wrapped = predictor.predict_dataframe(df)
        d_scores, _, threshold = extract_positive_scores(direct_pipeline, df)
        d_preds = predictions_from_scores(d_scores, threshold)
        diffs: list[float] = []
        for key, w, ds, dp in zip(keys, wrapped, d_scores, d_preds):
            diff = abs(w["score"] - float(ds))
            diffs.append(diff)
            parity_records.append(
                {
                    "probe_id": key,
                    "direct_class_int": int(dp),
                    "wrapper_class_int": w["predicted_class_int"],
                    "direct_score": float(ds),
                    "wrapper_score": w["score"],
                    "abs_diff": diff,
                    "match": (w["predicted_class_int"] == int(dp)) and (diff == 0.0),
                }
            )
        assert wrapped[0]["predicted_label"] == "B"
        assert wrapped[1]["predicted_label"] == "M"
        assert max(diffs) == 0.0
        return (
            f"3 synthetic profiles matched direct pipeline exactly "
            f"(B={wrapped[0]['score_rounded']}, M={wrapped[1]['score_rounded']}, "
            f"Mid={wrapped[2]['score_rounded']}; max_abs_diff=0.0)"
        )

    cases.append(
        _run_case(
            "APP-T01",
            "Parity & Valid Input",
            "Three synthetic TAB03 aggregate-median profiles (Benign, Malignant, Midpoint)",
            "Exact class and score match (tolerance 0.0) vs direct frozen pipeline",
            case_valid_synthetic,
        )
    )

    # 2. Training-only 10-row parity
    def case_train_probe_parity() -> str:
        raw_df, meta = load_wdbc_raw(RAW_WDBC_FILE, verify_hash=True)
        bundle = create_locked_split(raw_df, source_sha256=meta.source_sha256)
        X_probe = bundle.X_train.iloc[:10].reset_index(drop=True)
        wrapped = predictor.predict_dataframe(X_probe)
        d_scores, _, threshold = extract_positive_scores(direct_pipeline, X_probe)
        d_preds = predictions_from_scores(d_scores, threshold)
        max_diff = max(abs(w["score"] - float(ds)) for w, ds in zip(wrapped, d_scores))
        assert [w["predicted_class_int"] for w in wrapped] == [int(p) for p in d_preds]
        assert max_diff == 0.0
        return f"10 training-only rows matched direct pipeline (max_abs_diff={max_diff})"

    cases.append(
        _run_case(
            "APP-T02",
            "Parity & Valid Input",
            "10 training-only WDBC probe rows (held-out test untouched)",
            "Identical predictions and 0.0 max score difference vs direct frozen pipeline",
            case_train_probe_parity,
        )
    )

    # 3. Valid in-memory CSV upload
    def case_valid_csv() -> str:
        raw_bytes = build_synthetic_sample_csv(include_midpoint=True).encode("utf-8")
        df = predictor.parse_csv_bytes(raw_bytes, allow_column_reorder=False)
        preds = predictor.predict_dataframe(df)
        d_scores, _, _ = extract_positive_scores(direct_pipeline, df)
        max_diff = max(abs(p["score"] - float(ds)) for p, ds in zip(preds, d_scores))
        assert len(preds) == 3 and max_diff == 0.0
        return f"3-row in-memory CSV scored with max_abs_diff={max_diff}"

    cases.append(
        _run_case(
            "APP-T03",
            "CSV Upload",
            "Valid 3-row 30-feature synthetic CSV parsed strictly in memory",
            "Clean parse and 0.0 parity match with direct frozen pipeline",
            case_valid_csv,
        )
    )

    # 4. Missing feature column
    def case_missing_col() -> str:
        try:
            predictor.predict_dataframe(_base_df().drop(columns=["radius_mean"]))
        except InputValidationError as exc:
            return f"Rejected cleanly: {exc}"
        raise AssertionError("Expected InputValidationError")

    cases.append(
        _run_case(
            "APP-T04",
            "Input Validation",
            "Missing required feature column (radius_mean dropped)",
            "Raise InputValidationError with clear user-safe message",
            case_missing_col,
        )
    )

    # 5. Extra feature column
    def case_extra_col() -> str:
        try:
            predictor.predict_dataframe(_base_df().assign(unexpected_col=1.0))
        except InputValidationError as exc:
            return f"Rejected cleanly: {exc}"
        raise AssertionError("Expected InputValidationError")

    cases.append(
        _run_case(
            "APP-T05",
            "Input Validation",
            "Unexpected extra column appended",
            "Raise InputValidationError with clear user-safe message",
            case_extra_col,
        )
    )

    # 6. Reordered columns rejected by default
    def case_reordered_col() -> str:
        df_rev = _base_df()[list(reversed(PREDICTOR_COLUMNS))]
        try:
            predictor.predict_dataframe(df_rev, allow_column_reorder=False)
        except InputValidationError as exc:
            return f"Rejected cleanly in strict mode: {exc}"
        raise AssertionError("Expected InputValidationError")

    cases.append(
        _run_case(
            "APP-T06",
            "Input Validation",
            "Reordered 30 columns under default strict canonical-order mode",
            "Raise InputValidationError without silent reordering",
            case_reordered_col,
        )
    )

    # 7. Identifier / Target columns rejected
    def case_id_and_diagnosis() -> str:
        msgs = []
        for col, val in (("id", 1001), ("diagnosis", "M")):
            try:
                predictor.predict_dataframe(_base_df().assign(**{col: val}))
            except InputValidationError as exc:
                msgs.append(f"{col}: rejected")
            else:
                raise AssertionError(f"Expected rejection for {col}")
        return "; ".join(msgs)

    cases.append(
        _run_case(
            "APP-T07",
            "Input Validation",
            "Identifier (id) or target (diagnosis) column present",
            "Raise InputValidationError for both forbidden columns",
            case_id_and_diagnosis,
        )
    )

    # 8. Non-numeric string value
    def case_nonnumeric() -> str:
        df_str = _base_df().astype({"texture_mean": object})
        df_str.loc[0, "texture_mean"] = "abc"
        try:
            predictor.predict_dataframe(df_str)
        except InputValidationError as exc:
            return f"Rejected cleanly: {exc}"
        raise AssertionError("Expected InputValidationError")

    cases.append(
        _run_case(
            "APP-T08",
            "Input Validation",
            "Non-numeric string value in predictor column",
            "Raise InputValidationError without silent string coercion",
            case_nonnumeric,
        )
    )

    # 9. NaN / +Inf / -Inf
    def case_nan_inf() -> str:
        for label, bad_val in (("NaN", np.nan), ("+Inf", np.inf), ("-Inf", -np.inf)):
            df_bad = _base_df()
            df_bad.loc[0, "area_worst"] = bad_val
            try:
                predictor.predict_dataframe(df_bad)
            except InputValidationError:
                continue
            raise AssertionError(f"Expected rejection for {label}")
        return "NaN, +Inf, and -Inf all rejected cleanly without silent imputation"

    cases.append(
        _run_case(
            "APP-T09",
            "Input Validation",
            "Missing (NaN) and infinite (+Inf / -Inf) numeric values",
            "Raise InputValidationError without silent imputation",
            case_nan_inf,
        )
    )

    # 10. Malformed CSV
    def case_malformed_csv() -> str:
        samples = [b"", b"\xff\xfe", b'a,b\n"broken,1\n']
        for raw in samples:
            try:
                predictor.parse_csv_bytes(raw)
            except InputValidationError:
                continue
            raise AssertionError("Expected rejection for malformed CSV")
        return "Empty, non-UTF8, and malformed-quote CSV payloads all rejected cleanly"

    cases.append(
        _run_case(
            "APP-T10",
            "CSV Upload",
            "Empty, invalid UTF-8, and malformed CSV payloads",
            "Raise InputValidationError safely in memory",
            case_malformed_csv,
        )
    )

    # 11. Missing model artifact fails closed
    def case_missing_artifact() -> str:
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                load_frozen_predictor(
                    manifest_path=DEFAULT_MANIFEST_PATH,
                    artifact_path=Path(tmpdir) / "missing.joblib",
                )
            except ArtifactIntegrityError as exc:
                return f"Failed closed cleanly: {exc}"
        raise AssertionError("Expected ArtifactIntegrityError")

    cases.append(
        _run_case(
            "APP-T11",
            "Artifact Integrity",
            "Missing serialized pipeline file",
            "Fail closed with ArtifactIntegrityError; never train on startup",
            case_missing_artifact,
        )
    )

    # 12. Hash mismatch fails closed
    def case_hash_mismatch() -> str:
        with tempfile.TemporaryDirectory() as tmpdir:
            tampered = Path(tmpdir) / "tampered.joblib"
            tampered.write_bytes(DEFAULT_ARTIFACT_PATH.read_bytes() + b"TAMPER")
            try:
                load_frozen_predictor(
                    manifest_path=DEFAULT_MANIFEST_PATH,
                    artifact_path=tampered,
                )
            except ArtifactIntegrityError as exc:
                return f"Failed closed cleanly: {exc}"
        raise AssertionError("Expected ArtifactIntegrityError")

    cases.append(
        _run_case(
            "APP-T12",
            "Artifact Integrity",
            "Corrupted pipeline bytes (SHA-256 mismatch)",
            "Fail closed with ArtifactIntegrityError on hash mismatch",
            case_hash_mismatch,
        )
    )

    # 13. End-to-end Streamlit UI AppTest + UI-to-direct parity + disclaimer check
    ui_parity_diff: float | None = None

    def case_streamlit_ui_e2e() -> str:
        nonlocal ui_parity_diff
        at = AppTest.from_file(str(APP_FILE), default_timeout=30)
        at.run()
        assert len(at.exception) == 0, f"Home exception: {at.exception}"
        assert APPROVED_DISCLAIMER in "\n".join(m.value for m in at.markdown)

        at.sidebar.radio[0].set_value("Predict").run()
        assert len(at.exception) == 0, f"Predict exception: {at.exception}"
        next(b for b in at.button if "Malignant-Like" in b.label).click().run()
        next(b for b in at.button if "Run Frozen Pipeline Prediction" in b.label).click().run()
        assert len(at.exception) == 0, f"Submit exception: {at.exception}"

        app_pred = at.session_state["last_prediction_bundle"]["predictions"][0]
        direct_ref = predictor.predict_single(
            SYNTHETIC_DEMO_PROFILES["synthetic_malignant_median"]["values"]
        )
        ui_parity_diff = abs(app_pred["score"] - direct_ref["score"])
        assert app_pred["predicted_label"] == direct_ref["predicted_label"] == "M"
        assert ui_parity_diff == 0.0

        at.sidebar.radio[0].set_value("Result").run()
        assert len(at.exception) == 0, f"Result exception: {at.exception}"
        assert APPROVED_DISCLAIMER in "\n".join(m.value for m in at.markdown)

        at.sidebar.radio[0].set_value("Performance").run()
        assert len(at.exception) == 0, f"Performance exception: {at.exception}"
        if predictor.metadata.held_out_test_opened:
            perf_banner = "\n".join(s.value for s in at.success)
            assert "Final Confirmatory Held-Out Test Complete" in perf_banner
            assert "EVAL_FINAL_TEST_S07" in perf_banner
        else:
            assert "Held-Out Test Pending" in "\n".join(i.value for i in at.info)

        at.sidebar.radio[0].set_value("Dataset / About").run()
        assert len(at.exception) == 0, f"Dataset/About exception: {at.exception}"
        assert "10.24432/C5DW2B" in "\n".join(m.value for m in at.markdown)
        return (
            f"All 5 views rendered with 0 exceptions; disclaimer verified; "
            f"UI vs direct score diff={ui_parity_diff}"
        )

    cases.append(
        _run_case(
            "APP-T13",
            "Streamlit UI E2E",
            "Render all 5 views (Home, Predict, Result, Performance, Dataset/About) and run prediction via AppTest",
            "0 exceptions, exact disclaimer, strict CV/Held-Out partition notice, and 0.0 UI-to-pipeline score parity",
            case_streamlit_ui_e2e,
        )
    )

    # 14. Fail-closed UI check
    def case_streamlit_fail_closed() -> str:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = Path(tmpdir) / "bad.joblib"
            bad_path.write_bytes(b"corrupted")
            old = os.environ.get("BREASTWISE_ARTIFACT_PATH")
            os.environ["BREASTWISE_ARTIFACT_PATH"] = str(bad_path)
            try:
                at = AppTest.from_file(str(APP_FILE), default_timeout=30)
                at.run()
                assert len(at.exception) == 0
                err_text = "\n".join(e.value for e in at.error)
                assert "SHA-256 verification failed" in err_text
                return "AppTest displayed fail-closed SHA-256 error with 0 uncaught exceptions"
            finally:
                if old is None:
                    os.environ.pop("BREASTWISE_ARTIFACT_PATH", None)
                else:
                    os.environ["BREASTWISE_ARTIFACT_PATH"] = old

    cases.append(
        _run_case(
            "APP-T14",
            "Streamlit UI Fail-Closed",
            "Launch Streamlit app against tampered model artifact",
            "Clean st.error integrity message with 0 uncaught exceptions and no retraining",
            case_streamlit_fail_closed,
        )
    )

    matrix_df = pd.DataFrame(cases)
    matrix_path = OUTPUT_DIR / "app_test_matrix.csv"
    matrix_df.to_csv(matrix_path, index=False)

    n_pass = int((matrix_df["status"] == "PASS").sum())
    n_total = len(matrix_df)

    report = {
        "report_id": "APP_READINESS_S06",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_head_short": _git_head_short(),
        "model_id": predictor.metadata.model_id,
        "artifact_filename": predictor.metadata.artifact_filename,
        "artifact_sha256": predictor.metadata.artifact_sha256,
        "feature_contract_version": predictor.metadata.feature_contract_version,
        "feature_contract_sha256": predictor.metadata.feature_contract_sha256,
        "score_type": predictor.metadata.score_type,
        "operating_threshold": predictor.metadata.operating_threshold,
        "held_out_test_opened": predictor.metadata.held_out_test_opened,
        "parity_tolerance": 0.0,
        "ui_parity_abs_diff": ui_parity_diff,
        "environment": {
            "python_version": platform.python_version(),
            "streamlit_version": st.__version__,
            "scikit_learn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "joblib_version": joblib.__version__,
        },
        "summary": {
            "cases_total": n_total,
            "cases_passed": n_pass,
            "cases_failed": n_total - n_pass,
            "all_passed": n_pass == n_total,
        },
        "synthetic_parity_probes": parity_records,
        "cases": cases,
    }
    report_path = OUTPUT_DIR / "s06_app_readiness_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"APP_TEST_MATRIX_SAVED: {matrix_path}")
    print(f"APP_READINESS_REPORT_SAVED: {report_path}")
    print(f"SUMMARY: {n_pass}/{n_total} PASSED (all_passed={n_pass == n_total})")
    if n_pass != n_total:
        for c in cases:
            if c["status"] != "PASS":
                print(f"FAILED {c['case_id']}: {c['observed_outcome']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
