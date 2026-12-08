"""Global and local explainability protocol implementation (STEP-032 / STEP-033).

Computes strictly from training-only data (X_train, y_train; n = 455) and
training-only out-of-fold predictions — NEVER touching held-out X_test/y_test:
1. Permutation importance on the complete fitted pipeline (model-agnostic, ROC-AUC).
2. SHAP PermutationExplainer using a deterministic training-only background sample
   (shap.sample(X_train, 50, random_state=42)), yielding exact Shapley values aligned
   to the 30 canonical predictor names.
3. Transparent pre-registered local case selection from training OOF predictions:
   - Canonical Benign (B) case closest to the median benign OOF score
   - Canonical Malignant (M) case closest to the median malignant OOF score
   - Borderline / error OOF case closest to the operating threshold (or first FN/FP)

Public outputs never include raw WDBC record IDs; rows are referenced by
non-identifying split position (train_pos) only.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.data.load_wdbc import PREDICTOR_COLUMNS
from src.evaluation.metrics import extract_positive_scores

XAI_SEED = 42


def _verify_pipeline_feature_alignment(pipeline: Pipeline) -> list[str]:
    """Assert that the pipeline preserves exact 30-predictor names and order."""
    contract = pipeline.named_steps.get("contract")
    if contract is None:
        raise ValueError("Pipeline is missing 'contract' step.")
    out_names = list(contract.get_feature_names_out())
    if out_names != list(PREDICTOR_COLUMNS):
        raise ValueError("Pipeline feature contract alignment mismatch.")
    if "scaler" in pipeline.named_steps:
        scaler_names = list(pipeline.named_steps["scaler"].get_feature_names_out())
        if scaler_names != list(PREDICTOR_COLUMNS):
            raise ValueError("Scaler feature order mismatch.")
    return out_names


def _make_positive_score_callable(pipeline: Pipeline):
    """Wrap pipeline so SHAP always receives a clean DataFrame and scalar positive score."""
    feature_names = list(PREDICTOR_COLUMNS)

    def _predict_pos(X_array: np.ndarray) -> np.ndarray:
        df_in = pd.DataFrame(X_array, columns=feature_names)
        scores, _, _ = extract_positive_scores(pipeline, df_in)
        return scores

    return _predict_pos


def select_local_cases_from_oof(
    y_train: np.ndarray,
    oof_scores: np.ndarray,
    oof_preds: np.ndarray,
    threshold: float,
) -> list[dict[str, Any]]:
    """Select local cases deterministically from training OOF predictions (never from test).

    Rules:
    - 'canonical_benign': correctly predicted B (y=0, pred=0) closest to median B score
    - 'canonical_malignant': correctly predicted M (y=1, pred=1) closest to median M score
    - 'borderline_or_error': any misclassified training OOF case closest to threshold
      (or overall closest-to-threshold case if 0 OOF errors).
    """
    cases: list[dict[str, Any]] = []

    # 1. Canonical Benign (TP=0, TN=1)
    b_mask = (y_train == 0) & (oof_preds == 0)
    b_indices = np.where(b_mask)[0]
    b_med = float(np.median(oof_scores[b_indices]))
    b_pick = int(b_indices[np.argmin(np.abs(oof_scores[b_indices] - b_med))])
    cases.append(
        {
            "case_role": "canonical_benign",
            "case_label": "Canonical Benign (B) Training Case",
            "train_pos": b_pick,
            "true_label": "B",
            "oof_pred_label": "B",
            "oof_score": float(oof_scores[b_pick]),
            "selection_rule": "Correctly predicted Benign training record closest to median Benign OOF score",
        }
    )

    # 2. Canonical Malignant
    m_mask = (y_train == 1) & (oof_preds == 1)
    m_indices = np.where(m_mask)[0]
    m_med = float(np.median(oof_scores[m_indices]))
    m_pick = int(m_indices[np.argmin(np.abs(oof_scores[m_indices] - m_med))])
    cases.append(
        {
            "case_role": "canonical_malignant",
            "case_label": "Canonical Malignant (M) Training Case",
            "train_pos": m_pick,
            "true_label": "M",
            "oof_pred_label": "M",
            "oof_score": float(oof_scores[m_pick]),
            "selection_rule": "Correctly predicted Malignant training record closest to median Malignant OOF score",
        }
    )

    # 3. Borderline / Error inspection case (prefer missed FN or FP closest to threshold)
    err_indices = np.where(y_train != oof_preds)[0]
    if len(err_indices) > 0:
        err_pick = int(err_indices[np.argmin(np.abs(oof_scores[err_indices] - threshold))])
        true_lbl = "M" if y_train[err_pick] == 1 else "B"
        pred_lbl = "M" if oof_preds[err_pick] == 1 else "B"
        err_type = "False Negative (missed M)" if (y_train[err_pick] == 1 and oof_preds[err_pick] == 0) else "False Positive (B predicted M)"
        cases.append(
            {
                "case_role": "borderline_error",
                "case_label": f"Training OOF Error Case ({err_type})",
                "train_pos": err_pick,
                "true_label": true_lbl,
                "oof_pred_label": pred_lbl,
                "oof_score": float(oof_scores[err_pick]),
                "selection_rule": "Misclassified training OOF record closest to operating threshold",
            }
        )
    else:
        near_pick = int(np.argmin(np.abs(oof_scores - threshold)))
        cases.append(
            {
                "case_role": "borderline_nearest_threshold",
                "case_label": "Closest-to-Threshold Training Case",
                "train_pos": near_pick,
                "true_label": "M" if y_train[near_pick] == 1 else "B",
                "oof_pred_label": "M" if oof_preds[near_pick] == 1 else "B",
                "oof_score": float(oof_scores[near_pick]),
                "selection_rule": "Training OOF record closest to operating threshold",
            }
        )

    return cases


def compute_xai_evidence(
    fitted_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    oof_scores: np.ndarray,
    oof_preds: np.ndarray,
    threshold: float,
    n_background: int = 50,
    n_global_shap: int = 120,
    n_perm_repeats: int = 20,
) -> dict[str, Any]:
    """Run Global Permutation Importance + Global/Local SHAP on training data only."""
    feature_names = _verify_pipeline_feature_alignment(fitted_pipeline)

    # 1. Permutation importance (training-only, ROC-AUC scoring)
    perm_res = permutation_importance(
        fitted_pipeline,
        X_train,
        y_train,
        scoring="roc_auc",
        n_repeats=n_perm_repeats,
        random_state=XAI_SEED,
        n_jobs=1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": feature_names,
            "perm_importance_mean": perm_res.importances_mean,
            "perm_importance_std": perm_res.importances_std,
        }
    )

    # 2. Deterministic stratified training subset for SHAP global summary & background
    rng = np.random.default_rng(XAI_SEED)
    bg_indices = np.sort(
        rng.choice(len(X_train), size=min(n_background, len(X_train)), replace=False)
    )
    X_bg = X_train.iloc[bg_indices]

    # Stratified sample from X_train for global SHAP summary
    b_idx = np.where(y_train == 0)[0]
    m_idx = np.where(y_train == 1)[0]
    n_m_sample = min(len(m_idx), int(round(n_global_shap * (len(m_idx) / len(y_train)))))
    n_b_sample = min(len(b_idx), n_global_shap - n_m_sample)
    global_idx = np.sort(
        np.concatenate(
            [
                rng.choice(b_idx, size=n_b_sample, replace=False),
                rng.choice(m_idx, size=n_m_sample, replace=False),
            ]
        )
    )
    X_global = X_train.iloc[global_idx]

    score_fn = _make_positive_score_callable(fitted_pipeline)
    n_evals = max(500, 10 * len(feature_names) + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explainer = shap.PermutationExplainer(
            score_fn,
            X_bg.to_numpy(),
            seed=XAI_SEED,
        )
        global_exp = explainer(X_global.to_numpy(), max_evals=n_evals, silent=True)

    shap_values_global = np.asarray(global_exp.values, dtype="float64")
    base_value = float(np.mean(global_exp.base_values))
    mean_abs_shap = np.mean(np.abs(shap_values_global), axis=0)
    mean_signed_shap = np.mean(shap_values_global, axis=0)

    global_df = (
        perm_df.assign(
            mean_abs_shap=mean_abs_shap,
            mean_signed_shap=mean_signed_shap,
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # 3. Local SHAP explanations for pre-registered training OOF cases
    selected_cases = select_local_cases_from_oof(y_train, oof_scores, oof_preds, threshold)
    local_indices = [c["train_pos"] for c in selected_cases]
    X_local = X_train.iloc[local_indices]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        local_exp = explainer(X_local.to_numpy(), max_evals=n_evals, silent=True)

    local_shap_vals = np.asarray(local_exp.values, dtype="float64")
    local_base_vals = np.asarray(local_exp.base_values, dtype="float64")
    full_model_scores, score_type, _ = extract_positive_scores(fitted_pipeline, X_local)

    local_records: list[dict[str, Any]] = []
    for idx, case in enumerate(selected_cases):
        sv = local_shap_vals[idx]
        bv = float(local_base_vals[idx])
        order = np.argsort(np.abs(sv))[::-1]
        top_contributors = [
            {
                "feature": feature_names[j],
                "feature_value": float(X_local.iloc[idx, j]),
                "shap_value": float(sv[j]),
                "abs_shap": float(abs(sv[j])),
                "direction_toward": "Malignant (M)" if sv[j] > 0 else "Benign (B)",
            }
            for j in order
        ]
        additivity_err = float(abs((bv + float(np.sum(sv))) - float(full_model_scores[idx])))
        local_records.append(
            {
                **case,
                "score_type": score_type,
                "fitted_full_train_score": float(full_model_scores[idx]),
                "shap_base_value": bv,
                "shap_sum_plus_base": float(bv + np.sum(sv)),
                "additivity_abs_error": additivity_err,
                "contributions_sorted": top_contributors,
            }
        )

    return {
        "xai_id": "XAI001",
        "shap_version": shap.__version__,
        "explainer_method": "shap.PermutationExplainer + sklearn.inspection.permutation_importance",
        "background_partition": "training_only_random_sample",
        "n_background": int(len(X_bg)),
        "n_global_eval": int(len(X_global)),
        "n_perm_repeats": n_perm_repeats,
        "feature_names_aligned": True,
        "n_features": len(feature_names),
        "shap_base_value": base_value,
        "global_importance_df": global_df,
        "shap_values_global": shap_values_global,
        "X_global": X_global,
        "local_cases": local_records,
    }
