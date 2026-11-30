"""Deterministic read-only intake and validation for UCI WDBC (STEP-006 / STEP-007 / STEP-008).

Official source:
    https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
    Archive URL:
    https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip

This module never modifies raw data files in place. It validates exact schema,
delimiter, encoding, target domain, numeric dtypes, and SHA-256 provenance
before returning an analysis DataFrame.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve
import zipfile

import numpy as np
import pandas as pd

UCI_PAGE_URL = "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip"
UCI_DOI = "10.24432/C5DW2B"

# Verified SHA-256 hashes from official UCI download on 2026-11-21
EXPECTED_ZIP_SHA256 = "BC154869EF13F753F9E2B5A17E248CFE1BA4B6721DB7C4DA9F4880E40B05D3AF"
EXPECTED_WDBC_DATA_SHA256 = "D606AF411F3E5BE8A317A5A8B652B425AAF0FF38CA683D5327FFFF94C3695F4A"
EXPECTED_WDBC_NAMES_SHA256 = "840E04E3F20F8A5B326892F3B9CBC01C4CD6F7E6C597630B701EF6C0AC79F5EF"

BASE_FEATURES: tuple[str, ...] = (
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
    "fractal_dimension",
)

FEATURE_GROUPS: tuple[str, ...] = ("mean", "se", "worst")

ID_COLUMN = "id"
TARGET_COLUMN = "diagnosis"
ALLOWED_TARGETS = frozenset({"B", "M"})
POSITIVE_CLASS = "M"

PREDICTOR_COLUMNS: tuple[str, ...] = tuple(
    f"{feat}_{group}" for group in FEATURE_GROUPS for feat in BASE_FEATURES
)

# Mapping from canonical descriptive names (derived from wdbc.names) to UCI data.csv column names
UCI_CSV_COLUMN_MAP: dict[str, str] = {
    ID_COLUMN: "ID",
    TARGET_COLUMN: "Diagnosis",
    **{
        f"{feat}_{group}": f"{feat}{idx}"
        for idx, group in enumerate(FEATURE_GROUPS, start=1)
        for feat in BASE_FEATURES
    },
}

ALL_COLUMNS: tuple[str, ...] = (ID_COLUMN, TARGET_COLUMN, *PREDICTOR_COLUMNS)

MISSING_SENTINELS = frozenset({"", "?", "NA", "N/A", "NaN", "nan", "NULL", "null", "None", "none", "-"})


@dataclass(frozen=True)
class WDBCLoadMetadata:
    dataset_id: str
    source_path: str
    source_sha256: str
    hash_matches_verified_uci: bool
    encoding: str
    delimiter: str
    n_rows: int
    n_columns: int
    n_predictors: int
    id_column: str
    target_column: str
    positive_class: str
    class_counts: dict[str, int]


def compute_sha256(path: Path) -> str:
    """Return uppercase SHA-256 hex digest of a file without modifying it."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def fetch_official_wdbc(raw_dir: Path, verify_hash: bool = True) -> Path:
    """Download and extract official UCI WDBC zip into raw_dir if not already present."""
    raw_dir = Path(raw_dir)
    extracted_dir = raw_dir / "extracted"
    data_path = extracted_dir / "wdbc.data"
    zip_path = raw_dir / "breast+cancer+wisconsin+diagnostic.zip"

    raw_dir.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        urlretrieve(UCI_ZIP_URL, zip_path)

    zip_sha = compute_sha256(zip_path)
    if verify_hash and zip_sha != EXPECTED_ZIP_SHA256:
        raise ValueError(
            f"UCI zip SHA-256 mismatch: expected {EXPECTED_ZIP_SHA256}, got {zip_sha}"
        )

    if not data_path.exists():
        extracted_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extracted_dir)

    return data_path


def load_wdbc_raw(
    data_path: Path | str,
    verify_hash: bool = True,
) -> tuple[pd.DataFrame, WDBCLoadMetadata]:
    """Read raw headerless UCI wdbc.data in read-only mode with strict schema assertions.

    Raises ValueError loudly on any unexpected column count, encoding error,
    sentinel string, missing value, non-finite numeric entry, or unexpected target label.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw WDBC file not found: {path}")

    source_sha = compute_sha256(path)
    hash_match = source_sha == EXPECTED_WDBC_DATA_SHA256
    if verify_hash and not hash_match:
        raise ValueError(
            f"Raw wdbc.data SHA-256 mismatch: expected {EXPECTED_WDBC_DATA_SHA256}, got {source_sha}"
        )

    # First read raw text lines to inspect field count & sentinel strings explicitly
    raw_text = path.read_text(encoding="ascii")
    non_empty_lines = [line for line in raw_text.splitlines() if line.strip() != ""]
    if not non_empty_lines:
        raise ValueError("Raw WDBC file is empty.")

    bad_widths = [
        (idx + 1, len(line.split(",")))
        for idx, line in enumerate(non_empty_lines)
        if len(line.split(",")) != len(ALL_COLUMNS)
    ]
    if bad_widths:
        raise ValueError(
            f"Unexpected column count on line(s) {bad_widths[:5]} (expected {len(ALL_COLUMNS)})."
        )

    # Read strictly as strings first so sentinel tokens are never silently coerced
    df_str = pd.read_csv(
        path,
        header=None,
        names=list(ALL_COLUMNS),
        sep=",",
        dtype=str,
        keep_default_na=False,
        encoding="ascii",
    )

    sentinel_hits: dict[str, int] = {}
    for col in ALL_COLUMNS:
        stripped = df_str[col].str.strip()
        hits = int(stripped.isin(MISSING_SENTINELS).sum())
        if hits > 0:
            sentinel_hits[col] = hits
    if sentinel_hits:
        raise ValueError(f"Missing or sentinel tokens detected: {sentinel_hits}")

    # Parse ID as integer and verify no non-integer characters
    if not df_str[ID_COLUMN].str.fullmatch(r"\d+").all():
        raise ValueError("Non-integer ID values detected in id column.")
    df = pd.DataFrame()
    df[ID_COLUMN] = df_str[ID_COLUMN].astype("int64")

    # Validate target labels strictly
    targets = df_str[TARGET_COLUMN].str.strip()
    observed_targets = set(targets.unique())
    if not observed_targets.issubset(ALLOWED_TARGETS):
        raise ValueError(
            f"Unexpected target labels: {sorted(observed_targets - ALLOWED_TARGETS)}"
        )
    if observed_targets != ALLOWED_TARGETS:
        raise ValueError(
            f"Expected both target labels {sorted(ALLOWED_TARGETS)}, found {sorted(observed_targets)}"
        )
    df[TARGET_COLUMN] = targets.astype("string")

    # Parse all 30 numeric predictors strictly
    for col in PREDICTOR_COLUMNS:
        numeric_series = pd.to_numeric(df_str[col], errors="raise").astype("float64")
        if not np.isfinite(numeric_series.to_numpy()).all():
            raise ValueError(f"Non-finite values detected in predictor '{col}'.")
        df[col] = numeric_series

    assert list(df.columns) == list(ALL_COLUMNS), "Column order mismatch."
    assert len(df.columns) == 32, f"Expected 32 columns, got {len(df.columns)}"

    class_counts = {
        str(k): int(v) for k, v in df[TARGET_COLUMN].value_counts().sort_index().items()
    }

    metadata = WDBCLoadMetadata(
        dataset_id="DS001",
        source_path=str(path),
        source_sha256=source_sha,
        hash_matches_verified_uci=hash_match,
        encoding="ascii",
        delimiter=",",
        n_rows=int(len(df)),
        n_columns=int(df.shape[1]),
        n_predictors=len(PREDICTOR_COLUMNS),
        id_column=ID_COLUMN,
        target_column=TARGET_COLUMN,
        positive_class=POSITIVE_CLASS,
        class_counts=class_counts,
    )
    return df, metadata


def audit_wdbc_quality(df: pd.DataFrame, metadata: WDBCLoadMetadata) -> dict[str, Any]:
    """Run non-destructive STEP-007 schema and STEP-008 quality checks.

    Does not modify df in any way.
    """
    predictors = list(PREDICTOR_COLUMNS)
    X = df[predictors]

    missing_per_col = {col: int(df[col].isna().sum()) for col in df.columns}
    nonfinite_per_col = {
        col: int((~np.isfinite(X[col].to_numpy())).sum()) for col in predictors
    }
    negative_per_col = {col: int((X[col] < 0).sum()) for col in predictors}
    zero_per_col = {col: int((X[col] == 0).sum()) for col in predictors}

    n_unique_ids = int(df[ID_COLUMN].nunique())
    n_duplicate_ids = int(df[ID_COLUMN].duplicated().sum())
    n_exact_duplicate_rows = int(df.duplicated().sum())
    n_duplicate_feature_vectors = int(df.duplicated(subset=predictors).sum())

    # IQR-based descriptive outlier counts (for inspection only — never automatic deletion)
    iqr_outliers: dict[str, dict[str, Any]] = {}
    for col in predictors:
        s = X[col]
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_low = int((s < lower).sum())
        n_high = int((s > upper).sum())
        iqr_outliers[col] = {
            "min": float(s.min()),
            "q1": q1,
            "median": float(s.median()),
            "q3": q3,
            "max": float(s.max()),
            "iqr": iqr,
            "n_below_1_5_iqr": n_low,
            "n_above_1_5_iqr": n_high,
            "n_total_iqr_flagged": n_low + n_high,
            "pct_iqr_flagged": round(100.0 * (n_low + n_high) / len(df), 2),
        }

    total_rows = len(df)
    class_proportions = {
        k: round(100.0 * v / total_rows, 2) for k, v in metadata.class_counts.items()
    }

    return {
        "metadata": asdict(metadata),
        "schema_verification": {
            "matches_wdbc_names_row_count_569": total_rows == 569,
            "matches_wdbc_names_total_cols_32": df.shape[1] == 32,
            "matches_wdbc_names_predictors_30": len(predictors) == 30,
            "matches_wdbc_names_class_counts_B357_M212": (
                metadata.class_counts.get("B") == 357
                and metadata.class_counts.get("M") == 212
            ),
            "class_proportions_pct": class_proportions,
            "id_excluded_from_predictors": ID_COLUMN not in predictors,
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        },
        "quality_audit": {
            "total_missing_values": sum(missing_per_col.values()),
            "missing_per_column": missing_per_col,
            "total_nonfinite_values": sum(nonfinite_per_col.values()),
            "total_negative_predictor_values": sum(negative_per_col.values()),
            "zero_value_columns": {k: v for k, v in zero_per_col.items() if v > 0},
            "unique_ids": n_unique_ids,
            "duplicate_ids": n_duplicate_ids,
            "exact_duplicate_rows": n_exact_duplicate_rows,
            "duplicate_predictor_vectors": n_duplicate_feature_vectors,
            "iqr_outlier_summary": iqr_outliers,
        },
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    raw_file = repo_root / "data" / "raw" / "extracted" / "wdbc.data"
    df, meta = load_wdbc_raw(raw_file, verify_hash=True)
    report = audit_wdbc_quality(df, meta)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
