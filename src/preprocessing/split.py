"""Locked stratified train/test split and training-only CV protocol (STEP-013 / STEP-014).

Protocol parameters (preregistered before modeling):
- Split design: single fixed stratified holdout (80% train / 20% held-out test)
- Split random seed: 42
- Development CV: 5-fold StratifiedKFold (shuffle=True, random_state=42) on training rows only
- Operating threshold default: 0.50 (positive class = Malignant [M = 1])
- Held-out test rows remain untouched for tuning, feature selection, and model choice.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data.load_wdbc import ID_COLUMN, TARGET_COLUMN
from src.preprocessing.contract import (
    CONTRACT_VERSION,
    FEATURE_CONTRACT_SHA256,
    POSITIVE_CLASS_INT,
    POSITIVE_CLASS_LABEL,
    extract_features_and_target,
)

SPLIT_ID = "SPLIT001"
PROTOCOL_ID = "EVAL_PROTO_V1"
TEST_SIZE = 0.20
SPLIT_RANDOM_STATE = 42
CV_N_SPLITS = 5
CV_SHUFFLE = True
CV_RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.50


@dataclass(frozen=True)
class LockedSplitBundle:
    split_id: str
    protocol_id: str
    source_sha256: str
    feature_contract_sha256: str
    train_indices: np.ndarray
    test_indices: np.ndarray
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    manifest_df: pd.DataFrame
    manifest_sha256: str
    summary: dict[str, Any]


def _hash_row_key(row_index: int, record_id: int) -> str:
    """Return salted-free deterministic SHA-256 pseudonym of (row_index, record_id)."""
    raw = f"WDBC:{row_index}:{record_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest().upper()[:16]


def make_cv_splitter() -> StratifiedKFold:
    """Return the canonical training-only StratifiedKFold splitter."""
    return StratifiedKFold(
        n_splits=CV_N_SPLITS,
        shuffle=CV_SHUFFLE,
        random_state=CV_RANDOM_STATE,
    )


def create_locked_split(
    df: pd.DataFrame,
    source_sha256: str,
) -> LockedSplitBundle:
    """Create and strictly verify the locked 80/20 stratified train/test split."""
    X, y = extract_features_and_target(df)
    all_indices = np.arange(len(df), dtype="int64")

    train_idx, test_idx = train_test_split(
        all_indices,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=SPLIT_RANDOM_STATE,
    )
    train_idx = np.sort(train_idx)
    test_idx = np.sort(test_idx)

    # Strict disjointness & coverage invariants
    train_set = set(train_idx.tolist())
    test_set = set(test_idx.tolist())
    assert train_set.isdisjoint(test_set), "Train and test indices overlap!"
    assert len(train_set) + len(test_set) == len(df), "Split does not cover all rows!"

    train_ids = set(df.iloc[train_idx][ID_COLUMN].tolist())
    test_ids = set(df.iloc[test_idx][ID_COLUMN].tolist())
    assert train_ids.isdisjoint(test_ids), "Train and test record IDs overlap!"

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_train = y[train_idx]
    y_test = y[test_idx]

    # Build privacy-safe row-level split manifest (uses hashed row key, not direct ID)
    partition_labels = np.empty(len(df), dtype=object)
    partition_labels[train_idx] = "train"
    partition_labels[test_idx] = "test"

    manifest_df = pd.DataFrame(
        {
            "row_index": all_indices,
            "row_key_sha256_16": [
                _hash_row_key(int(i), int(df.iloc[i][ID_COLUMN])) for i in all_indices
            ],
            "partition": partition_labels,
            "target_label": df[TARGET_COLUMN].astype(str).to_numpy(),
            "target_int": y,
        }
    )
    manifest_csv_bytes = manifest_df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    manifest_sha256 = hashlib.sha256(manifest_csv_bytes).hexdigest().upper()

    # Verify training-only CV folds
    cv = make_cv_splitter()
    cv_folds_summary = []
    seen_val_indices: list[int] = []
    for fold_num, (f_train, f_val) in enumerate(cv.split(X_train, y_train), start=1):
        assert set(f_train.tolist()).isdisjoint(set(f_val.tolist())), f"Fold {fold_num} overlap!"
        seen_val_indices.extend(f_val.tolist())
        y_f_tr = y_train[f_train]
        y_f_va = y_train[f_val]
        cv_folds_summary.append(
            {
                "fold": fold_num,
                "train_n": int(len(f_train)),
                "train_B": int((y_f_tr == 0).sum()),
                "train_M": int((y_f_tr == 1).sum()),
                "train_M_pct": round(100.0 * float((y_f_tr == 1).mean()), 2),
                "val_n": int(len(f_val)),
                "val_B": int((y_f_va == 0).sum()),
                "val_M": int((y_f_va == 1).sum()),
                "val_M_pct": round(100.0 * float((y_f_va == 1).mean()), 2),
            }
        )
    assert sorted(seen_val_indices) == list(range(len(X_train))), "CV folds do not partition X_train cleanly!"

    def _counts(y_vec: np.ndarray) -> dict[str, Any]:
        n = int(len(y_vec))
        n_b = int((y_vec == 0).sum())
        n_m = int((y_vec == 1).sum())
        return {
            "total": n,
            "B": n_b,
            "M": n_m,
            "B_pct": round(100.0 * n_b / n, 2),
            "M_pct": round(100.0 * n_m / n, 2),
        }

    summary = {
        "split_id": SPLIT_ID,
        "protocol_id": PROTOCOL_ID,
        "contract_version": CONTRACT_VERSION,
        "source_sha256": source_sha256,
        "feature_contract_sha256": FEATURE_CONTRACT_SHA256,
        "manifest_sha256": manifest_sha256,
        "positive_class_label": POSITIVE_CLASS_LABEL,
        "positive_class_int": POSITIVE_CLASS_INT,
        "test_size": TEST_SIZE,
        "split_random_state": SPLIT_RANDOM_STATE,
        "cv_n_splits": CV_N_SPLITS,
        "cv_shuffle": CV_SHUFFLE,
        "cv_random_state": CV_RANDOM_STATE,
        "default_threshold": DEFAULT_THRESHOLD,
        "sklearn_version": sklearn.__version__,
        "invariants": {
            "train_test_index_disjoint": True,
            "train_test_id_disjoint": True,
            "full_row_coverage": True,
            "cv_exact_partition_of_train": True,
            "test_rows_excluded_from_cv": True,
        },
        "counts": {
            "full": _counts(y),
            "train": _counts(y_train),
            "test": _counts(y_test),
        },
        "cv_folds": cv_folds_summary,
    }

    return LockedSplitBundle(
        split_id=SPLIT_ID,
        protocol_id=PROTOCOL_ID,
        source_sha256=source_sha256,
        feature_contract_sha256=FEATURE_CONTRACT_SHA256,
        train_indices=train_idx,
        test_indices=test_idx,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        manifest_df=manifest_df,
        manifest_sha256=manifest_sha256,
        summary=summary,
    )


def save_split_artifacts(
    bundle: LockedSplitBundle,
    private_manifest_path: Path,
    public_summary_path: Path,
) -> None:
    """Persist row-level manifest locally (git-ignored) and aggregate summary publicly."""
    private_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    public_summary_path.parent.mkdir(parents=True, exist_ok=True)

    bundle.manifest_df.to_csv(private_manifest_path, index=False, lineterminator="\n")
    public_summary_path.write_text(
        json.dumps(bundle.summary, indent=2),
        encoding="utf-8",
    )
