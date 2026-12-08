"""Preregistered training-only CV hyperparameter tuning (STEP-027 to STEP-031).

Tunes at least three distinct model families strictly on locked training data
(X_train, y_train; n = 455) using 5-fold StratifiedKFold CV (random_state = 42):
- EXP001: Support Vector Machine (Kernel-based)
- EXP002: Random Forest (Ensemble, bagging)
- EXP003: MLP Classifier (Neural network)

Preserves EVERY candidate trial from GridSearchCV (including warnings and
convergence flags), checks parameter-boundary hits, and evaluates the tuned
winner per model on the exact 6-metric contract in src/evaluation/metrics.py.
Held-out test records (X_test, y_test; n = 114) remain strictly unopened.
"""

from __future__ import annotations

import hashlib
import json
import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.evaluation.metrics import (
    compute_binary_metrics,
    extract_positive_scores,
    predictions_from_scores,
)
from src.preprocessing.pipelines import (
    MODEL_PREPROCESSING_CATALOG,
    build_preprocessing_pipeline,
)
from src.preprocessing.split import make_cv_splitter

TUNING_SEED = 42


@dataclass(frozen=True)
class TuningExperimentSpec:
    exp_id: str
    tuned_model_id: str
    baseline_run_id: str
    model_key: str
    display_name: str
    family: str
    owner: str
    estimator_class: type
    fixed_params: dict[str, Any]
    param_grid: list[dict[str, list[Any]]] | dict[str, list[Any]]
    n_candidates: int
    rationale: str


TUNING_SPECS: tuple[TuningExperimentSpec, ...] = (
    TuningExperimentSpec(
        exp_id="EXP001",
        tuned_model_id="MOD-SVM-TUNE-01",
        baseline_run_id="RUN003",
        model_key="svm",
        display_name="Support Vector Machine",
        family="Kernel-based",
        owner="M4 / M2",
        estimator_class=SVC,
        fixed_params={
            "random_state": TUNING_SEED,
        },
        param_grid=[
            {
                "estimator__kernel": ["rbf"],
                "estimator__C": [0.1, 1.0, 5.0, 10.0, 50.0],
                "estimator__gamma": ["scale", 0.1, 0.01, 0.001],
                "estimator__class_weight": [None, "balanced"],
            },
            {
                "estimator__kernel": ["linear"],
                "estimator__C": [0.05, 0.1, 1.0, 5.0, 10.0],
                "estimator__class_weight": [None, "balanced"],
            },
        ],
        n_candidates=50,
        rationale=(
            "Explore RBF margin/bandwidth (C, gamma) and linear decision boundaries "
            "plus balanced class weighting inside fold-local StandardScaler."
        ),
    ),
    TuningExperimentSpec(
        exp_id="EXP002",
        tuned_model_id="MOD-RF-TUNE-01",
        baseline_run_id="RUN005",
        model_key="random_forest",
        display_name="Random Forest",
        family="Ensemble (bagging)",
        owner="M4 / M3",
        estimator_class=RandomForestClassifier,
        fixed_params={
            "criterion": "gini",
            "random_state": TUNING_SEED,
            "n_jobs": 1,
        },
        param_grid={
            "estimator__n_estimators": [100, 300],
            "estimator__max_depth": [None, 5, 10],
            "estimator__min_samples_leaf": [1, 2, 4],
            "estimator__max_features": ["sqrt", 0.3],
            "estimator__class_weight": [None, "balanced"],
        },
        n_candidates=72,
        rationale=(
            "Test whether tree-count, depth regularization, leaf constraints, feature "
            "subsampling, and class weighting improve ensemble recall and calibration."
        ),
    ),
    TuningExperimentSpec(
        exp_id="EXP003",
        tuned_model_id="MOD-MLP-TUNE-01",
        baseline_run_id="RUN008",
        model_key="mlp",
        display_name="MLP Classifier",
        family="Neural network",
        owner="M4 / M5",
        estimator_class=MLPClassifier,
        fixed_params={
            "solver": "adam",
            "max_iter": 1000,
            "early_stopping": False,
            "random_state": TUNING_SEED,
        },
        param_grid={
            "estimator__hidden_layer_sizes": [(32,), (64,), (64, 32)],
            "estimator__alpha": [0.0001, 0.001, 0.01, 0.1],
            "estimator__learning_rate_init": [0.001, 0.005],
            "estimator__activation": ["relu", "tanh"],
        },
        n_candidates=48,
        rationale=(
            "Explore network capacity, L2 weight decay (alpha), learning rate, and "
            "activation function inside fold-local scaling with max_iter=1000 convergence budget."
        ),
    ),
)

TUNING_BY_KEY: dict[str, TuningExperimentSpec] = {s.model_key: s for s in TUNING_SPECS}


def compute_search_space_sha256(spec: TuningExperimentSpec) -> str:
    """Return deterministic SHA-256 digest of a preregistered tuning search space."""
    payload = json.dumps(
        {
            "exp_id": spec.exp_id,
            "tuned_model_id": spec.tuned_model_id,
            "model_key": spec.model_key,
            "estimator_class": spec.estimator_class.__name__,
            "fixed_params": spec.fixed_params,
            "param_grid": spec.param_grid,
            "primary_score": "roc_auc",
            "cv_splits": 5,
            "seed": TUNING_SEED,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def _detect_boundary_hits(
    best_params: dict[str, Any],
    param_grid: list[dict[str, list[Any]]] | dict[str, list[Any]],
) -> list[str]:
    """Identify any numeric hyperparameter in best_params sitting at a grid extreme."""
    grids = param_grid if isinstance(param_grid, list) else [param_grid]
    # Find the sub-grid matching best_params
    matched_grid = grids[0]
    for g in grids:
        if all((k not in best_params) or (best_params[k] in vals) for k, vals in g.items()):
            matched_grid = g
            break

    hits: list[str] = []
    for key, val in best_params.items():
        candidates = matched_grid.get(key, [])
        numeric_vals = [v for v in candidates if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(numeric_vals) >= 2 and val in numeric_vals:
            lo, hi = min(numeric_vals), max(numeric_vals)
            if val == lo:
                hits.append(f"{key}={val} (lower bound of {numeric_vals})")
            elif val == hi:
                hits.append(f"{key}={val} (upper bound of {numeric_vals})")
    return hits


def evaluate_pipeline_cv(
    model_key: str,
    estimator_class: type,
    estimator_params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
) -> dict[str, Any]:
    """Evaluate a complete pipeline config across the locked 5-fold CV on X_train only."""
    cv = make_cv_splitter()
    n_train = len(X_train)
    oof_scores = np.empty(n_train, dtype="float64")
    oof_preds = np.empty(n_train, dtype="int64")
    oof_filled = np.zeros(n_train, dtype=bool)

    fold_metrics: list[dict[str, Any]] = []
    captured_warnings: list[str] = []
    fold_iterations: list[int] = []
    score_type_seen = ""
    threshold_seen = 0.50

    t0 = time.perf_counter()
    for fold_num, (tr_idx, va_idx) in enumerate(cv.split(X_train, y_train), start=1):
        pipe = build_preprocessing_pipeline(model_key, estimator=estimator_class(**estimator_params))
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            y_score, score_type, threshold = extract_positive_scores(pipe, X_train.iloc[va_idx])
            y_pred = predictions_from_scores(y_score, threshold)

        for w in w_list:
            captured_warnings.append(f"Fold {fold_num} [{w.category.__name__}]: {w.message}")
        score_type_seen = score_type
        threshold_seen = threshold

        est = pipe.named_steps["estimator"]
        if hasattr(est, "n_iter_"):
            ni = est.n_iter_
            fold_iterations.append(int(np.max(ni)) if isinstance(ni, np.ndarray) else int(ni))

        oof_scores[va_idx] = y_score
        oof_preds[va_idx] = y_pred
        oof_filled[va_idx] = True

        fm = compute_binary_metrics(
            y_train[va_idx],
            y_pred,
            y_score,
            threshold=threshold,
            score_type=score_type,
        )
        fm["fold"] = fold_num
        fold_metrics.append(fm)

    elapsed_sec = round(time.perf_counter() - t0, 4)
    assert oof_filled.all()

    oof_metrics = compute_binary_metrics(
        y_train,
        oof_preds,
        oof_scores,
        threshold=threshold_seen,
        score_type=score_type_seen,
    )

    metric_keys = (
        "accuracy",
        "malignant_precision",
        "malignant_recall_sensitivity",
        "specificity",
        "malignant_f1",
        "roc_auc",
    )
    cv_summary = {}
    for mk in metric_keys:
        vals = np.array([fm[mk] for fm in fold_metrics], dtype="float64")
        cv_summary[f"{mk}_mean"] = float(np.nanmean(vals))
        cv_summary[f"{mk}_sd"] = float(np.nanstd(vals, ddof=1))

    return {
        "score_type": score_type_seen,
        "threshold": threshold_seen,
        "runtime_seconds": elapsed_sec,
        "warning_count": len(captured_warnings),
        "warnings": captured_warnings,
        "fold_iterations": fold_iterations,
        "cv_summary": cv_summary,
        "oof_metrics": oof_metrics,
        "fold_metrics": fold_metrics,
        "oof_scores": oof_scores,
        "oof_preds": oof_preds,
    }


def run_tuning_experiment(
    spec: TuningExperimentSpec,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
) -> dict[str, Any]:
    """Execute one preregistered GridSearchCV on X_train only and preserve all trials."""
    cv = make_cv_splitter()
    base_pipe = build_preprocessing_pipeline(
        spec.model_key,
        estimator=spec.estimator_class(**spec.fixed_params),
    )

    search = GridSearchCV(
        estimator=base_pipe,
        param_grid=spec.param_grid,
        scoring={
            "roc_auc": "roc_auc",
            "recall_m": "recall",
            "f1_m": "f1",
            "accuracy": "accuracy",
        },
        refit="roc_auc",
        cv=cv,
        n_jobs=-1,
        error_score=np.nan,
        return_train_score=True,
    )

    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always")
        search.fit(X_train, y_train)
    search_elapsed = round(time.perf_counter() - t0, 4)

    search_warnings = [f"[{w.category.__name__}]: {w.message}" for w in w_list]
    cv_df = pd.DataFrame(search.cv_results_).sort_values("rank_test_roc_auc").reset_index(drop=True)
    assert len(cv_df) == spec.n_candidates, f"Expected {spec.n_candidates} trials, got {len(cv_df)}"

    # Extract clean estimator parameters for best candidate
    best_est_params = {
        k.replace("estimator__", "", 1): v for k, v in search.best_params_.items()
    }
    full_best_params = {**spec.fixed_params, **best_est_params}

    # Evaluate the winning tuned parameter set across the unified 6-metric contract
    eval_res = evaluate_pipeline_cv(
        model_key=spec.model_key,
        estimator_class=spec.estimator_class,
        estimator_params=full_best_params,
        X_train=X_train,
        y_train=y_train,
    )

    boundary_hits = _detect_boundary_hits(search.best_params_, spec.param_grid)
    branch_spec = MODEL_PREPROCESSING_CATALOG[spec.model_key]

    return {
        "exp_id": spec.exp_id,
        "tuned_model_id": spec.tuned_model_id,
        "baseline_run_id": spec.baseline_run_id,
        "model_key": spec.model_key,
        "display_name": spec.display_name,
        "family": spec.family,
        "owner": spec.owner,
        "preprocessing_branch": branch_spec.preprocessing_branch,
        "search_space_sha256": compute_search_space_sha256(spec),
        "n_candidates": spec.n_candidates,
        "n_folds": 5,
        "total_fits": spec.n_candidates * 5,
        "search_runtime_seconds": search_elapsed,
        "search_warning_count": len(search_warnings),
        "search_warnings_sample": search_warnings[:10],
        "n_failed_trials": int(cv_df["mean_test_roc_auc"].isna().sum()),
        "best_params_pipeline": search.best_params_,
        "best_params_estimator": full_best_params,
        "gridsearch_best_roc_auc": float(search.best_score_),
        "boundary_hits": boundary_hits,
        "trials_df": cv_df,
        **eval_res,
    }


def build_tuned_pipeline(spec: TuningExperimentSpec, best_estimator_params: dict[str, Any]) -> Pipeline:
    """Return a fresh, unfitted Pipeline configured with the tuned hyperparameters."""
    estimator = spec.estimator_class(**best_estimator_params)
    return build_preprocessing_pipeline(spec.model_key, estimator=estimator)
