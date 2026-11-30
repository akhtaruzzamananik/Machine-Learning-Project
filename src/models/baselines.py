"""Explicit baseline estimator catalog and unified training-only CV runner (STEP-018–023).

All eight required CSE431 estimators across six algorithm families share:
- The locked SPLIT001 training partition (X_train, y_train; n = 455)
- Training-only 5-fold StratifiedKFold CV (shuffle=True, random_state=42)
- Leakage-safe Scikit-learn Pipelines (StandardScaler fold-local for LR/KNN/SVM/MLP;
  unscaled native inputs for Decision Tree/Random Forest/Extra Trees/Gradient Boosting)
- Explicit recorded baseline configurations and deterministic config SHA-256 digests
- Full warning and convergence tracking (warnings are captured, never silently hidden)

Held-out test records (X_test, y_test; n = 114) are NEVER passed to this module.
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
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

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

BASELINE_SEED = 42


@dataclass(frozen=True)
class BaselineModelSpec:
    run_id: str
    model_id: str
    model_key: str
    display_name: str
    family: str
    provisional_owner: str
    estimator_class: type
    init_params: dict[str, Any]
    documented_defaults_note: str


BASELINE_SPECS: tuple[BaselineModelSpec, ...] = (
    BaselineModelSpec(
        run_id="RUN001",
        model_id="MOD-LR-BASE-01",
        model_key="logistic_regression",
        display_name="Logistic Regression",
        family="Linear / statistical",
        provisional_owner="M2",
        estimator_class=LogisticRegression,
        init_params={
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 1000,
            "class_weight": None,
            "random_state": BASELINE_SEED,
        },
        documented_defaults_note="L2 regularization (C=1.0), lbfgs solver, max_iter=1000, uniform class weight",
    ),
    BaselineModelSpec(
        run_id="RUN002",
        model_id="MOD-KNN-BASE-01",
        model_key="knn",
        display_name="K-Nearest Neighbours",
        family="Distance-based",
        provisional_owner="M2",
        estimator_class=KNeighborsClassifier,
        init_params={
            "n_neighbors": 5,
            "weights": "uniform",
            "metric": "minkowski",
            "p": 2,
        },
        documented_defaults_note="k=5 neighbors, uniform weights, Euclidean (Minkowski p=2) distance",
    ),
    BaselineModelSpec(
        run_id="RUN003",
        model_id="MOD-SVM-BASE-01",
        model_key="svm",
        display_name="Support Vector Machine",
        family="Kernel-based",
        provisional_owner="M2",
        estimator_class=SVC,
        init_params={
            "C": 1.0,
            "kernel": "rbf",
            "gamma": "scale",
            "class_weight": None,
            "random_state": BASELINE_SEED,
        },
        documented_defaults_note="RBF kernel, C=1.0, gamma='scale', raw decision_function margin (no silent Platt scaling)",
    ),
    BaselineModelSpec(
        run_id="RUN004",
        model_id="MOD-DT-BASE-01",
        model_key="decision_tree",
        display_name="Decision Tree",
        family="Tree-based",
        provisional_owner="M3",
        estimator_class=DecisionTreeClassifier,
        init_params={
            "criterion": "gini",
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "class_weight": None,
            "random_state": BASELINE_SEED,
        },
        documented_defaults_note="Gini impurity, unpruned depth baseline (max_depth=None), seed=42",
    ),
    BaselineModelSpec(
        run_id="RUN005",
        model_id="MOD-RF-BASE-01",
        model_key="random_forest",
        display_name="Random Forest",
        family="Ensemble (bagging)",
        provisional_owner="M3",
        estimator_class=RandomForestClassifier,
        init_params={
            "n_estimators": 100,
            "criterion": "gini",
            "max_depth": None,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "class_weight": None,
            "random_state": BASELINE_SEED,
            "n_jobs": 1,
        },
        documented_defaults_note="100 bagged trees, gini, max_features='sqrt', deterministic n_jobs=1, seed=42",
    ),
    BaselineModelSpec(
        run_id="RUN006",
        model_id="MOD-ET-BASE-01",
        model_key="extra_trees",
        display_name="Extra Trees",
        family="Ensemble (randomized trees)",
        provisional_owner="M3",
        estimator_class=ExtraTreesClassifier,
        init_params={
            "n_estimators": 100,
            "criterion": "gini",
            "max_depth": None,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "class_weight": None,
            "random_state": BASELINE_SEED,
            "n_jobs": 1,
        },
        documented_defaults_note="100 extremely randomized trees, gini, max_features='sqrt', bootstrap=False, seed=42",
    ),
    BaselineModelSpec(
        run_id="RUN007",
        model_id="MOD-GB-BASE-01",
        model_key="gradient_boosting",
        display_name="Gradient Boosting",
        family="Ensemble (boosting)",
        provisional_owner="M3",
        estimator_class=GradientBoostingClassifier,
        init_params={
            "loss": "log_loss",
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 3,
            "subsample": 1.0,
            "random_state": BASELINE_SEED,
        },
        documented_defaults_note="100 boosted trees, log_loss, learning_rate=0.1, max_depth=3, seed=42",
    ),
    BaselineModelSpec(
        run_id="RUN008",
        model_id="MOD-MLP-BASE-01",
        model_key="mlp",
        display_name="MLP Classifier",
        family="Neural network",
        provisional_owner="M5",
        estimator_class=MLPClassifier,
        init_params={
            "hidden_layer_sizes": (64, 32),
            "activation": "relu",
            "solver": "adam",
            "alpha": 0.0001,
            "learning_rate_init": 0.001,
            "max_iter": 500,
            "early_stopping": False,
            "random_state": BASELINE_SEED,
        },
        documented_defaults_note="2 hidden layers (64, 32), ReLU, Adam (lr=0.001, alpha=1e-4), max_iter=500, seed=42",
    ),
)

BASELINE_BY_KEY: dict[str, BaselineModelSpec] = {s.model_key: s for s in BASELINE_SPECS}


def compute_config_sha256(spec: BaselineModelSpec) -> str:
    """Return deterministic SHA-256 hash of a baseline estimator configuration."""
    branch = MODEL_PREPROCESSING_CATALOG[spec.model_key].preprocessing_branch
    payload = json.dumps(
        {
            "run_id": spec.run_id,
            "model_id": spec.model_id,
            "model_key": spec.model_key,
            "estimator_class": spec.estimator_class.__name__,
            "preprocessing_branch": branch,
            "init_params": spec.init_params,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def build_baseline_pipeline(model_key: str) -> Pipeline:
    """Return a fresh, unfitted leakage-safe Pipeline for the named baseline model."""
    if model_key not in BASELINE_BY_KEY:
        raise ValueError(f"Unknown baseline model_key: {model_key}")
    spec = BASELINE_BY_KEY[model_key]
    estimator = spec.estimator_class(**spec.init_params)
    return build_preprocessing_pipeline(model_key, estimator=estimator)


def evaluate_baseline_cv(
    spec: BaselineModelSpec,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
) -> dict[str, Any]:
    """Run one baseline estimator across the locked training-only 5-fold StratifiedKFold CV.

    Captures all runtime warnings and per-fold convergence details without suppressing them.
    """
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
        X_tr = X_train.iloc[tr_idx]
        y_tr = y_train[tr_idx]
        X_va = X_train.iloc[va_idx]
        y_va = y_train[va_idx]

        pipe = build_baseline_pipeline(spec.model_key)
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            pipe.fit(X_tr, y_tr)
            y_score, score_type, threshold = extract_positive_scores(pipe, X_va)
            y_pred = predictions_from_scores(y_score, threshold)

        for w in w_list:
            captured_warnings.append(f"Fold {fold_num} [{w.category.__name__}]: {w.message}")

        score_type_seen = score_type
        threshold_seen = threshold

        est = pipe.named_steps["estimator"]
        if hasattr(est, "n_iter_"):
            n_iter_val = est.n_iter_
            if isinstance(n_iter_val, np.ndarray):
                fold_iterations.append(int(np.max(n_iter_val)))
            else:
                fold_iterations.append(int(n_iter_val))

        oof_scores[va_idx] = y_score
        oof_preds[va_idx] = y_pred
        oof_filled[va_idx] = True

        fm = compute_binary_metrics(
            y_va,
            y_pred,
            y_score,
            threshold=threshold,
            score_type=score_type,
        )
        fm["fold"] = fold_num
        fold_metrics.append(fm)

    elapsed_sec = round(time.perf_counter() - t0, 4)
    assert oof_filled.all(), "Out-of-fold array not completely populated!"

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

    branch_spec = MODEL_PREPROCESSING_CATALOG[spec.model_key]
    return {
        "run_id": spec.run_id,
        "model_id": spec.model_id,
        "model_key": spec.model_key,
        "display_name": spec.display_name,
        "family": spec.family,
        "provisional_owner": spec.provisional_owner,
        "preprocessing_branch": branch_spec.preprocessing_branch,
        "requires_scaling": branch_spec.requires_scaling,
        "config_sha256": compute_config_sha256(spec),
        "init_params": spec.init_params,
        "documented_defaults_note": spec.documented_defaults_note,
        "partition": "training_5fold_cv_only (held-out test unopened)",
        "score_type": score_type_seen,
        "threshold": threshold_seen,
        "runtime_seconds": elapsed_sec,
        "warning_count": len(captured_warnings),
        "warnings": captured_warnings,
        "fold_iterations": fold_iterations,
        "status": "SUCCESS" if len(captured_warnings) == 0 else "SUCCESS_WITH_WARNINGS",
        "cv_summary": cv_summary,
        "oof_metrics": oof_metrics,
        "fold_metrics": fold_metrics,
        "oof_scores": oof_scores,
        "oof_preds": oof_preds,
    }
