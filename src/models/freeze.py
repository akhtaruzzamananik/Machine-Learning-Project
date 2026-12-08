"""Candidate selection review, pre-test freeze (G06), and pipeline packaging (STEP-034 / STEP-035).

Applies the preregistered development-only selection criterion across baseline
and tuned candidates (held-out X_test / y_test NEVER accessed), fits the chosen
complete Pipeline once on X_train (n = 455), serializes it with joblib, verifies
exact reload parity and SHA-256 integrity, and writes freeze_manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from src.data.load_wdbc import PREDICTOR_COLUMNS, compute_sha256
from src.evaluation.metrics import extract_positive_scores, predictions_from_scores
from src.preprocessing.contract import (
    CLASS_DISPLAY_NAMES,
    CONTRACT_VERSION,
    FEATURE_CONTRACT_SHA256,
    POSITIVE_CLASS_INT,
    POSITIVE_CLASS_LABEL,
    TARGET_MAPPING,
)
from src.preprocessing.split import DEFAULT_THRESHOLD, PROTOCOL_ID, SPLIT_ID

FREEZE_ID = "FREEZE001"
ROC_AUC_TIE_BAND = 0.002


def select_candidate_from_cv(
    candidates: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select the frozen candidate deterministically using training-only CV results.

    Predeclared selection rule (STEP-027 / STEP-034):
    1. Identify the highest mean 5-fold CV ROC-AUC across all candidates.
    2. Form a near-tie band of candidates within 0.002 ROC-AUC of the maximum.
    3. Within that band, rank by:
       (a) highest mean CV Malignant Recall / Sensitivity (minimize missed malignant records)
       (b) highest mean CV Malignant F1
       (c) probability output availability (predict_proba preferred over uncalibrated margin)
       (d) zero warnings & lowest CV ROC-AUC SD
    """
    if not candidates:
        raise ValueError("Candidate list is empty.")

    max_auc = max(float(c["cv_summary"]["roc_auc_mean"]) for c in candidates)
    shortlist = [
        c
        for c in candidates
        if float(c["cv_summary"]["roc_auc_mean"]) >= (max_auc - ROC_AUC_TIE_BAND)
    ]

    def _rank_key(c: dict[str, Any]) -> tuple:
        cs = c["cv_summary"]
        has_proba = 1 if "predict_proba" in c["score_type"] else 0
        no_warn = 1 if c["warning_count"] == 0 else 0
        return (
            round(float(cs["malignant_recall_sensitivity_mean"]), 6),
            round(float(cs["malignant_f1_mean"]), 6),
            has_proba,
            no_warn,
            -round(float(cs["roc_auc_sd"]), 6),
            round(float(cs["roc_auc_mean"]), 6),
        )

    winner = max(shortlist, key=_rank_key)
    rationale = {
        "selection_rule": (
            "Training-only 5-fold CV selection: within 0.002 of peak CV ROC-AUC, "
            "prioritize highest Malignant Recall / Sensitivity, then Malignant F1, "
            "native predict_proba interface, zero warnings, and lowest ROC-AUC SD."
        ),
        "held_out_test_used": False,
        "peak_cv_roc_auc": round(max_auc, 6),
        "tie_band_threshold": round(max_auc - ROC_AUC_TIE_BAND, 6),
        "shortlist_model_ids": [c["model_id"] for c in shortlist],
        "selected_model_id": winner["model_id"],
        "selected_display_name": winner["display_name"],
        "selected_family": winner["family"],
        "selected_cv_metrics": {
            k: round(float(v), 6) for k, v in winner["cv_summary"].items()
        },
        "selected_oof_confusion": {
            "tp": winner["oof_metrics"]["tp"],
            "fn": winner["oof_metrics"]["fn"],
            "tn": winner["oof_metrics"]["tn"],
            "fp": winner["oof_metrics"]["fp"],
        },
    }
    return winner, rationale


def verify_pipeline_reload_parity(
    in_memory_pipeline: Pipeline,
    artifact_path: Path,
    expected_sha256: str,
    X_probe: pd.DataFrame,
) -> dict[str, Any]:
    """Reload serialized pipeline from disk and verify exact prediction & score parity."""
    actual_sha = compute_sha256(artifact_path)
    if actual_sha != expected_sha256:
        raise ValueError(
            f"Frozen artifact SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}"
        )

    loaded: Pipeline = joblib.load(artifact_path)

    # Verify contract and class order
    contract_step = loaded.named_steps.get("contract")
    if contract_step is None:
        raise ValueError("Loaded pipeline missing 'contract' step.")
    if list(contract_step.get_feature_names_out()) != list(PREDICTOR_COLUMNS):
        raise ValueError("Loaded pipeline feature names/order mismatch.")
    if list(loaded.classes_) != [0, 1]:
        raise ValueError(f"Loaded pipeline classes_ mismatch: {loaded.classes_}")

    scores_mem, stype_mem, thresh_mem = extract_positive_scores(in_memory_pipeline, X_probe)
    preds_mem = predictions_from_scores(scores_mem, thresh_mem)

    scores_disk, stype_disk, thresh_disk = extract_positive_scores(loaded, X_probe)
    preds_disk = predictions_from_scores(scores_disk, thresh_disk)

    max_score_diff = float(np.max(np.abs(scores_mem - scores_disk)))
    preds_exact = bool(np.array_equal(preds_mem, preds_disk))
    if not preds_exact or max_score_diff > 1e-12:
        raise AssertionError(
            f"Reload parity failed: preds_exact={preds_exact}, max_score_diff={max_score_diff}"
        )

    return {
        "parity_passed": True,
        "n_probe_rows": int(len(X_probe)),
        "artifact_sha256_verified": actual_sha,
        "classes_order": [int(c) for c in loaded.classes_],
        "score_type": stype_disk,
        "threshold": float(thresh_disk),
        "preds_identical": preds_exact,
        "max_score_abs_diff": max_score_diff,
    }


def freeze_and_package_pipeline(
    fitted_pipeline: Pipeline,
    winner_meta: dict[str, Any],
    selection_rationale: dict[str, Any],
    source_sha256: str,
    split_manifest_sha256: str,
    X_train: pd.DataFrame,
    frozen_dir: Path,
) -> dict[str, Any]:
    """Serialize frozen pipeline, compute SHA-256, run parity check, and write manifest."""
    frozen_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = frozen_dir / "breastwise_selected_pipeline.joblib"
    manifest_path = frozen_dir / "freeze_manifest.json"

    joblib.dump(fitted_pipeline, artifact_path, compress=3)
    artifact_sha = compute_sha256(artifact_path)
    artifact_size = int(artifact_path.stat().st_size)

    # Probe 10 deterministic training rows for parity verification (never touches X_test)
    probe_idx = np.linspace(0, len(X_train) - 1, num=min(10, len(X_train)), dtype=int)
    X_probe = X_train.iloc[probe_idx]
    parity = verify_pipeline_reload_parity(
        fitted_pipeline,
        artifact_path,
        artifact_sha,
        X_probe,
    )

    config_sha = hashlib.sha256(
        json.dumps(winner_meta["estimator_params"], sort_keys=True, default=str).encode("utf-8")
    ).hexdigest().upper()

    manifest = {
        "freeze_id": FREEZE_ID,
        "protocol_id": PROTOCOL_ID,
        "split_id": SPLIT_ID,
        "held_out_test_opened": False,
        "model_id": winner_meta["model_id"],
        "display_name": winner_meta["display_name"],
        "family": winner_meta["family"],
        "preprocessing_branch": winner_meta["preprocessing_branch"],
        "estimator_class": winner_meta["estimator_class_name"],
        "estimator_params": winner_meta["estimator_params"],
        "config_sha256": config_sha,
        "source_sha256": source_sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "feature_contract_version": CONTRACT_VERSION,
        "feature_contract_sha256": FEATURE_CONTRACT_SHA256,
        "predictor_columns": list(PREDICTOR_COLUMNS),
        "target_mapping": TARGET_MAPPING,
        "class_display_names": {str(k): v for k, v in CLASS_DISPLAY_NAMES.items()},
        "positive_class_label": POSITIVE_CLASS_LABEL,
        "positive_class_int": POSITIVE_CLASS_INT,
        "classes_order": [int(c) for c in fitted_pipeline.classes_],
        "score_type": parity["score_type"],
        "operating_threshold": float(parity["threshold"]),
        "artifact_filename": artifact_path.name,
        "artifact_sha256": artifact_sha,
        "artifact_size_bytes": artifact_size,
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "joblib_version": joblib.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "selection_rationale": selection_rationale,
        "reload_parity_check": parity,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
