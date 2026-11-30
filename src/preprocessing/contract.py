"""Canonical prediction target and 30-predictor feature contract (STEP-012).

Enforces exact feature names, exact column order, exclusion of identifier/target
columns, finite float64 numeric values, and deterministic target encoding
(B -> 0 Benign, M -> 1 Malignant [positive class]) identically across training,
cross-validation, evaluation, and application inference.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.data.load_wdbc import (
    ID_COLUMN,
    PREDICTOR_COLUMNS,
    TARGET_COLUMN,
)

CONTRACT_VERSION = "1.0.0"
TARGET_MAPPING: dict[str, int] = {"B": 0, "M": 1}
INVERSE_TARGET_MAPPING: dict[int, str] = {0: "B", 1: "M"}
CLASS_DISPLAY_NAMES: dict[int, str] = {0: "Benign (B)", 1: "Malignant (M)"}
POSITIVE_CLASS_LABEL = "M"
POSITIVE_CLASS_INT = 1


def compute_feature_contract_sha256(columns: tuple[str, ...] = PREDICTOR_COLUMNS) -> str:
    """Return deterministic SHA-256 digest of the ordered feature contract."""
    payload = json.dumps(
        {
            "contract_version": CONTRACT_VERSION,
            "excluded_id_column": ID_COLUMN,
            "target_column": TARGET_COLUMN,
            "target_mapping": TARGET_MAPPING,
            "positive_class_label": POSITIVE_CLASS_LABEL,
            "positive_class_int": POSITIVE_CLASS_INT,
            "predictor_columns": list(columns),
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


FEATURE_CONTRACT_SHA256 = compute_feature_contract_sha256()


def encode_target(y_raw: pd.Series | np.ndarray | list[str]) -> np.ndarray:
    """Map raw string diagnosis labels ('B'/'M') to binary int array (0/1).

    Raises ValueError loudly on any unknown, missing, or non-string label.
    """
    series = pd.Series(y_raw, copy=False)
    if series.isna().any():
        raise ValueError("Missing values detected in target labels.")
    cleaned = series.astype(str).str.strip()
    unknown = sorted(set(cleaned.unique()) - set(TARGET_MAPPING.keys()))
    if unknown:
        raise ValueError(
            f"Unexpected target label(s): {unknown}. Allowed: {sorted(TARGET_MAPPING.keys())}."
        )
    return cleaned.map(TARGET_MAPPING).astype("int64").to_numpy()


def validate_feature_frame(
    X: pd.DataFrame,
    expected_columns: tuple[str, ...] = PREDICTOR_COLUMNS,
    strict_order: bool = True,
) -> pd.DataFrame:
    """Strictly validate a predictor DataFrame against the 30-feature contract.

    Fails loudly if:
    - X is not a pandas DataFrame
    - ID or target column is present among predictors
    - Any required column is missing or any extra column is present
    - Column order differs when strict_order=True
    - Any value is non-numeric, NaN, or infinite
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            f"Expected pandas.DataFrame with named feature columns, got {type(X).__name__}."
        )

    cols = list(X.columns)
    expected = list(expected_columns)

    if ID_COLUMN in cols:
        raise ValueError(f"Identifier column '{ID_COLUMN}' must be excluded from predictors.")
    if TARGET_COLUMN in cols:
        raise ValueError(f"Target column '{TARGET_COLUMN}' must not appear in predictors.")

    missing = [c for c in expected if c not in cols]
    extra = [c for c in cols if c not in expected]
    if missing or extra:
        raise ValueError(
            f"Feature schema mismatch. Missing: {missing}; Extra: {extra}."
        )

    if strict_order and cols != expected:
        raise ValueError(
            "Feature column order does not match canonical contract. "
            "Align columns explicitly before inference."
        )

    ordered = X[expected].copy()
    for col in expected:
        if not pd.api.types.is_numeric_dtype(ordered[col]):
            raise ValueError(f"Predictor '{col}' must be numeric, got dtype '{ordered[col].dtype}'.")
        ordered[col] = ordered[col].astype("float64")
        arr = ordered[col].to_numpy()
        if not np.isfinite(arr).all():
            n_bad = int((~np.isfinite(arr)).sum())
            raise ValueError(f"Predictor '{col}' contains {n_bad} missing or non-finite value(s).")

    return ordered


def extract_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Split a verified raw WDBC DataFrame into validated (X, y) with ID excluded."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column '{TARGET_COLUMN}'.")
    X_raw = df[list(PREDICTOR_COLUMNS)]
    X = validate_feature_frame(X_raw, strict_order=True)
    y = encode_target(df[TARGET_COLUMN])
    return X, y


class FeatureContractValidator(BaseEstimator, TransformerMixin):
    """Stateless Scikit-learn transformer enforcing the canonical 30-feature contract.

    Placed as the first step of every model pipeline so feature names, order,
    numeric types, finite checks, and get_feature_names_out() are guaranteed
    identically during CV, final evaluation, and application inference.
    """

    def __init__(self, strict_order: bool = True) -> None:
        self.strict_order = strict_order

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeatureContractValidator":
        validated = validate_feature_frame(X, strict_order=self.strict_order)
        self.feature_names_in_ = np.asarray(validated.columns, dtype=object)
        self.n_features_in_ = len(PREDICTOR_COLUMNS)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return validate_feature_frame(X, strict_order=self.strict_order)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(PREDICTOR_COLUMNS, dtype=object)
