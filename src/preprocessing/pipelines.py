"""Model-specific leakage-safe Scikit-learn Pipeline factory (STEP-016).

Every pipeline wraps:
1. FeatureContractValidator (strict 30-feature schema, order, numeric & finite checks)
2. StandardScaler (ONLY for scale-sensitive branches: LR, KNN, SVM, MLP), fitted
   strictly inside each training fold when run inside cross-validation or on X_train.
3. Optional estimator step named 'estimator' so hyperparameter grids expose
   clean 'estimator__<param>' parameter paths and preserve exact feature names for XAI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing.contract import FeatureContractValidator


@dataclass(frozen=True)
class ModelBranchSpec:
    model_key: str
    display_name: str
    family: str
    requires_scaling: bool
    preprocessing_branch: str
    rationale: str


MODEL_PREPROCESSING_CATALOG: dict[str, ModelBranchSpec] = {
    "logistic_regression": ModelBranchSpec(
        model_key="logistic_regression",
        display_name="Logistic Regression",
        family="Linear / statistical",
        requires_scaling=True,
        preprocessing_branch="scaled_standard",
        rationale="Regularized linear weights and L-BFGS convergence are sensitive to feature scale.",
    ),
    "knn": ModelBranchSpec(
        model_key="knn",
        display_name="K-Nearest Neighbours",
        family="Distance-based",
        requires_scaling=True,
        preprocessing_branch="scaled_standard",
        rationale="Euclidean/Minkowski neighbor distances are dominated by large-magnitude features without scaling.",
    ),
    "svm": ModelBranchSpec(
        model_key="svm",
        display_name="Support Vector Machine",
        family="Kernel-based",
        requires_scaling=True,
        preprocessing_branch="scaled_standard",
        rationale="RBF/linear kernel margins and C regularization depend directly on predictor variance.",
    ),
    "mlp": ModelBranchSpec(
        model_key="mlp",
        display_name="MLP Classifier",
        family="Neural network",
        requires_scaling=True,
        preprocessing_branch="scaled_standard",
        rationale="Gradient-based neural-network optimization converges poorly on unscaled multi-order features.",
    ),
    "decision_tree": ModelBranchSpec(
        model_key="decision_tree",
        display_name="Decision Tree",
        family="Tree-based",
        requires_scaling=False,
        preprocessing_branch="unscaled_native",
        rationale="Axis-aligned threshold splits are invariant to monotonic feature scaling.",
    ),
    "random_forest": ModelBranchSpec(
        model_key="random_forest",
        display_name="Random Forest",
        family="Ensemble (bagging)",
        requires_scaling=False,
        preprocessing_branch="unscaled_native",
        rationale="Bagged decision trees split on raw feature order statistics without requiring scaling.",
    ),
    "extra_trees": ModelBranchSpec(
        model_key="extra_trees",
        display_name="Extra Trees",
        family="Ensemble (randomized trees)",
        requires_scaling=False,
        preprocessing_branch="unscaled_native",
        rationale="Randomized split thresholds operate cleanly on raw numeric feature scales.",
    ),
    "gradient_boosting": ModelBranchSpec(
        model_key="gradient_boosting",
        display_name="Gradient Boosting",
        family="Ensemble (boosting)",
        requires_scaling=False,
        preprocessing_branch="unscaled_native",
        rationale="Boosted regression-tree base learners are invariant to linear feature scaling.",
    ),
}


def build_preprocessing_pipeline(
    model_key: str,
    estimator: BaseEstimator | None = None,
    strict_order: bool = True,
) -> Pipeline:
    """Build a fresh, unfitted leakage-safe Pipeline for one of the 8 required models.

    Parameters
    ----------
    model_key:
        One of the 8 canonical keys in MODEL_PREPROCESSING_CATALOG.
    estimator:
        Optional unfitted Scikit-learn estimator appended as the final 'estimator' step.
        If None, returns the preprocessing-only Pipeline.
    strict_order:
        Passed to FeatureContractValidator; defaults to True to prevent silent reordering.
    """
    if model_key not in MODEL_PREPROCESSING_CATALOG:
        raise ValueError(
            f"Unknown model_key '{model_key}'. Valid keys: {sorted(MODEL_PREPROCESSING_CATALOG.keys())}"
        )

    spec = MODEL_PREPROCESSING_CATALOG[model_key]
    steps: list[tuple[str, Any]] = [
        ("contract", FeatureContractValidator(strict_order=strict_order)),
    ]

    if spec.requires_scaling:
        scaler = StandardScaler()
        scaler.set_output(transform="pandas")
        steps.append(("scaler", scaler))

    if estimator is not None:
        steps.append(("estimator", estimator))

    return Pipeline(steps=steps)


def list_catalog_records() -> list[dict[str, Any]]:
    """Return serializable rows describing all 8 required model preprocessing branches."""
    return [
        {
            "model_key": s.model_key,
            "display_name": s.display_name,
            "family": s.family,
            "requires_scaling": s.requires_scaling,
            "preprocessing_branch": s.preprocessing_branch,
            "fit_boundary": "Fit inside each training fold only"
            if s.requires_scaling
            else "Stateless schema validation only (no learned scaling)",
            "rationale": s.rationale,
        }
        for s in MODEL_PREPROCESSING_CATALOG.values()
    ]
