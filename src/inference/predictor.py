"""Hash-verified inference wrapper and strict input validation for BreastWise AI.

Implements STEP-037 (frozen pipeline loader with integrity checks) and STEP-039
(strict schema, numeric, finite, and in-memory CSV validation) without ever
training on startup, duplicating preprocessing logic, or logging user inputs.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from src.data.load_wdbc import ID_COLUMN, PREDICTOR_COLUMNS, TARGET_COLUMN
from src.evaluation.metrics import extract_positive_scores, predictions_from_scores
from src.preprocessing.contract import (
    CLASS_DISPLAY_NAMES,
    CONTRACT_VERSION,
    FEATURE_CONTRACT_SHA256,
    INVERSE_TARGET_MAPPING,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_PATH = REPO_ROOT / "models" / "frozen" / "freeze_manifest.json"
DEFAULT_ARTIFACT_PATH = (
    REPO_ROOT / "models" / "frozen" / "breastwise_selected_pipeline.joblib"
)

MAX_CSV_BYTES = 2 * 1024 * 1024  # 2 MiB upper bound for in-memory classroom uploads
MAX_BATCH_ROWS = 500

APPROVED_DISCLAIMER = (
    "BreastWise AI is an educational machine-learning prototype built using a public "
    "research dataset. It is not a medical device and must not be used to diagnose, "
    "screen, or guide treatment. Any health concern should be discussed with a "
    "qualified healthcare professional."
)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "Mean Nuclear Features (10)": PREDICTOR_COLUMNS[0:10],
    "Standard Error Features (10)": PREDICTOR_COLUMNS[10:20],
    "Worst / Largest Nuclear Features (10)": PREDICTOR_COLUMNS[20:30],
}

# Synthetic educational demo presets constructed strictly from aggregate class medians
# reported in reports/tables/TAB03_feature_summary_by_class.csv.
# These are NOT real patient records and contain zero WDBC sample IDs or raw rows.
_SYNTHETIC_BENIGN_MEDIAN: dict[str, float] = {
    "radius_mean": 12.20,
    "texture_mean": 17.39,
    "perimeter_mean": 78.18,
    "area_mean": 458.40,
    "smoothness_mean": 0.09076,
    "compactness_mean": 0.07529,
    "concavity_mean": 0.03709,
    "concave_points_mean": 0.02344,
    "symmetry_mean": 0.17140,
    "fractal_dimension_mean": 0.06154,
    "radius_se": 0.25750,
    "texture_se": 1.10800,
    "perimeter_se": 1.85100,
    "area_se": 19.63000,
    "smoothness_se": 0.00653,
    "compactness_se": 0.01631,
    "concavity_se": 0.01840,
    "concave_points_se": 0.009061,
    "symmetry_se": 0.01909,
    "fractal_dimension_se": 0.002808,
    "radius_worst": 13.35,
    "texture_worst": 22.82,
    "perimeter_worst": 86.92,
    "area_worst": 547.40,
    "smoothness_worst": 0.12540,
    "compactness_worst": 0.16980,
    "concavity_worst": 0.14120,
    "concave_points_worst": 0.07431,
    "symmetry_worst": 0.26870,
    "fractal_dimension_worst": 0.07712,
}

_SYNTHETIC_MALIGNANT_MEDIAN: dict[str, float] = {
    "radius_mean": 17.325,
    "texture_mean": 21.46,
    "perimeter_mean": 114.20,
    "area_mean": 932.00,
    "smoothness_mean": 0.10220,
    "compactness_mean": 0.13235,
    "concavity_mean": 0.15135,
    "concave_points_mean": 0.08628,
    "symmetry_mean": 0.18990,
    "fractal_dimension_mean": 0.061575,
    "radius_se": 0.54720,
    "texture_se": 1.10250,
    "perimeter_se": 3.67950,
    "area_se": 58.45500,
    "smoothness_se": 0.006209,
    "compactness_se": 0.02859,
    "concavity_se": 0.037125,
    "concave_points_se": 0.014205,
    "symmetry_se": 0.01770,
    "fractal_dimension_se": 0.003739,
    "radius_worst": 20.59,
    "texture_worst": 28.945,
    "perimeter_worst": 138.00,
    "area_worst": 1303.00,
    "smoothness_worst": 0.14345,
    "compactness_worst": 0.35635,
    "concavity_worst": 0.40490,
    "concave_points_worst": 0.18200,
    "symmetry_worst": 0.31030,
    "fractal_dimension_worst": 0.08760,
}

_SYNTHETIC_INTERMEDIATE_MIDPOINT: dict[str, float] = {
    col: round((_SYNTHETIC_BENIGN_MEDIAN[col] + _SYNTHETIC_MALIGNANT_MEDIAN[col]) / 2.0, 6)
    for col in PREDICTOR_COLUMNS
}

SYNTHETIC_DEMO_PROFILES: dict[str, dict[str, Any]] = {
    "synthetic_benign_median": {
        "title": "Synthetic Benign-Like Profile (Aggregate Class Medians)",
        "description": (
            "Synthetic educational profile composed from the 30 Benign-class feature "
            "medians in TAB03. Not a real patient record."
        ),
        "values": _SYNTHETIC_BENIGN_MEDIAN,
    },
    "synthetic_malignant_median": {
        "title": "Synthetic Malignant-Like Profile (Aggregate Class Medians)",
        "description": (
            "Synthetic educational profile composed from the 30 Malignant-class feature "
            "medians in TAB03. Not a real patient record."
        ),
        "values": _SYNTHETIC_MALIGNANT_MEDIAN,
    },
    "synthetic_intermediate_midpoint": {
        "title": "Synthetic Intermediate Profile (Class-Median Midpoint)",
        "description": (
            "Synthetic educational profile set halfway between Benign and Malignant "
            "aggregate feature medians in TAB03 to illustrate near-boundary behavior. "
            "Not a real patient record."
        ),
        "values": _SYNTHETIC_INTERMEDIATE_MIDPOINT,
    },
}


class ArtifactIntegrityError(RuntimeError):
    """Raised when the frozen model manifest or serialized pipeline fails integrity checks."""


class InputValidationError(ValueError):
    """Raised when user-supplied manual or CSV inputs violate the 30-feature contract."""


def compute_file_sha256(file_path: Path) -> str:
    """Return uppercase hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest().upper()


def build_synthetic_sample_csv(include_midpoint: bool = False) -> str:
    """Return an in-memory CSV string containing synthetic aggregate-median demo rows."""
    profile_keys = ["synthetic_benign_median", "synthetic_malignant_median"]
    if include_midpoint:
        profile_keys.append("synthetic_intermediate_midpoint")
    rows = [SYNTHETIC_DEMO_PROFILES[k]["values"] for k in profile_keys]
    frame = pd.DataFrame(rows, columns=list(PREDICTOR_COLUMNS))
    return frame.to_csv(index=False)


def _format_column_preview(columns: list[str], limit: int = 6) -> str:
    if len(columns) <= limit:
        return ", ".join(columns)
    shown = ", ".join(columns[:limit])
    return f"{shown}, ... (+{len(columns) - limit} more)"


@dataclass(frozen=True)
class PredictorMetadata:
    """Immutable identity and verification metadata for the loaded frozen pipeline."""

    freeze_id: str
    model_id: str
    display_name: str
    family: str
    preprocessing_branch: str
    estimator_class: str
    estimator_params: dict[str, Any]
    score_type: str
    operating_threshold: float
    classes_order: tuple[int, ...]
    artifact_filename: str
    artifact_sha256: str
    artifact_size_bytes: int
    feature_contract_version: str
    feature_contract_sha256: str
    held_out_test_opened: bool
    environment: dict[str, str]

    @property
    def artifact_sha256_short(self) -> str:
        return self.artifact_sha256[:12]


class BreastWisePredictor:
    """Hash-verified inference wrapper around the frozen BreastWise Scikit-learn Pipeline."""

    def __init__(self, pipeline: Any, metadata: PredictorMetadata) -> None:
        self._pipeline = pipeline
        self.metadata = metadata

    @property
    def pipeline(self) -> Any:
        return self._pipeline

    @property
    def predictor_columns(self) -> tuple[str, ...]:
        return PREDICTOR_COLUMNS

    def validate_dataframe(
        self,
        df: pd.DataFrame,
        allow_column_reorder: bool = False,
    ) -> pd.DataFrame:
        """Validate a predictor DataFrame strictly against the canonical 30-feature contract.

        Rejects empty frames, duplicate columns, identifier/target columns, missing or
        extra columns, mismatched column order (unless allow_column_reorder=True),
        non-numeric or boolean values, NaN, and +/-Inf without silent imputation or coercion.
        """
        if not isinstance(df, pd.DataFrame):
            raise InputValidationError(
                "Input must be provided as a table with named feature columns."
            )

        if len(df) == 0:
            raise InputValidationError(
                "Input table contains 0 rows. Provide at least one complete 30-feature record."
            )

        if len(df) > MAX_BATCH_ROWS:
            raise InputValidationError(
                f"Input table has {len(df)} rows, exceeding the interactive prototype limit "
                f"of {MAX_BATCH_ROWS} rows per batch."
            )

        cols = [str(c) for c in df.columns]
        if len(cols) != len(set(cols)):
            seen: set[str] = set()
            dups = sorted({c for c in cols if c in seen or seen.add(c)})
            raise InputValidationError(
                f"Duplicate column name(s) detected: {_format_column_preview(dups)}."
            )

        if ID_COLUMN in cols:
            raise InputValidationError(
                f"Identifier column '{ID_COLUMN}' is not permitted in model inputs. "
                "Remove identifier columns before submitting."
            )
        if TARGET_COLUMN in cols:
            raise InputValidationError(
                f"Target column '{TARGET_COLUMN}' must not be included in prediction inputs."
            )

        expected = list(PREDICTOR_COLUMNS)
        missing = [c for c in expected if c not in cols]
        extra = [c for c in cols if c not in expected]
        if missing or extra:
            parts: list[str] = []
            if missing:
                parts.append(
                    f"Missing {len(missing)} required feature(s): "
                    f"{_format_column_preview(missing)}"
                )
            if extra:
                parts.append(
                    f"Unexpected extra column(s): {_format_column_preview(extra)}"
                )
            raise InputValidationError(
                "Feature schema mismatch against the 30-feature WDBC contract. "
                + "; ".join(parts)
                + "."
            )

        if not allow_column_reorder and cols != expected:
            first_mismatch = next(
                (
                    f"position {idx + 1}: expected '{exp}', received '{got}'"
                    for idx, (exp, got) in enumerate(zip(expected, cols))
                    if exp != got
                ),
                "column order mismatch",
            )
            raise InputValidationError(
                "Feature column order does not match the canonical 30-feature contract "
                f"({first_mismatch}). Align columns in canonical order or explicitly enable "
                "named column alignment."
            )

        ordered = df.loc[:, expected].copy()
        ordered.columns = expected

        for col in expected:
            series = ordered[col]
            if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
                raise InputValidationError(
                    f"Feature '{col}' must contain strictly numeric values (received non-numeric "
                    f"values / dtype '{series.dtype}'). Values are never silently coerced."
                )

            arr = series.to_numpy(dtype="float64", copy=True)
            if np.isnan(arr).any():
                n_nan = int(np.isnan(arr).sum())
                raise InputValidationError(
                    f"Feature '{col}' contains {n_nan} missing (NaN) value(s). "
                    "All 30 features are required; missing values are never silently imputed."
                )
            if np.isinf(arr).any():
                n_inf = int(np.isinf(arr).sum())
                raise InputValidationError(
                    f"Feature '{col}' contains {n_inf} infinite (+/-Inf) value(s). "
                    "Provide finite numeric values only."
                )
            ordered[col] = arr

        ordered = ordered.reset_index(drop=True)
        return ordered

    def parse_csv_bytes(
        self,
        raw_bytes: bytes,
        allow_column_reorder: bool = False,
    ) -> pd.DataFrame:
        """Parse and validate CSV bytes strictly in memory without writing to disk."""
        if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
            raise InputValidationError(
                "Uploaded CSV file is empty. Provide a valid UTF-8 CSV with 30 feature columns."
            )

        if len(raw_bytes) > MAX_CSV_BYTES:
            raise InputValidationError(
                f"Uploaded file exceeds the {MAX_CSV_BYTES // (1024 * 1024)} MB interactive limit."
            )

        try:
            text = bytes(raw_bytes).decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise InputValidationError(
                "Uploaded file could not be decoded as valid UTF-8 text CSV."
            ) from exc

        if not text.strip():
            raise InputValidationError("Uploaded CSV contains no data.")

        try:
            frame = pd.read_csv(io.StringIO(text), keep_default_na=True)
        except pd.errors.EmptyDataError as exc:
            raise InputValidationError(
                "Uploaded CSV file has no header or data rows."
            ) from exc
        except pd.errors.ParserError as exc:
            raise InputValidationError(
                "Malformed CSV structure. Verify comma delimiters, quoting, and equal column counts per row."
            ) from exc
        except Exception as exc:  # pragma: no cover - defensive guard
            raise InputValidationError(
                "Unable to parse uploaded CSV file. Verify standard comma-separated CSV formatting."
            ) from exc

        return self.validate_dataframe(frame, allow_column_reorder=allow_column_reorder)

    def predict_dataframe(
        self,
        df: pd.DataFrame,
        allow_column_reorder: bool = False,
    ) -> list[dict[str, Any]]:
        """Run strict validation and frozen-pipeline inference on a DataFrame."""
        validated = self.validate_dataframe(df, allow_column_reorder=allow_column_reorder)
        scores, score_type, default_threshold = extract_positive_scores(
            self._pipeline, validated
        )
        if score_type != self.metadata.score_type:
            raise ArtifactIntegrityError(
                f"Runtime score type '{score_type}' does not match manifest "
                f"'{self.metadata.score_type}'."
            )
        if not np.isclose(default_threshold, self.metadata.operating_threshold, atol=1e-12):
            raise ArtifactIntegrityError(
                f"Runtime threshold {default_threshold} does not match manifest "
                f"{self.metadata.operating_threshold}."
            )

        preds = predictions_from_scores(scores, self.metadata.operating_threshold)
        results: list[dict[str, Any]] = []
        for idx, (pred_int, raw_score) in enumerate(zip(preds, scores)):
            pred_val = int(pred_int)
            score_val = float(raw_score)
            results.append(
                {
                    "row_index": idx,
                    "predicted_class_int": pred_val,
                    "predicted_label": INVERSE_TARGET_MAPPING[pred_val],
                    "display_label": CLASS_DISPLAY_NAMES[pred_val],
                    "score": score_val,
                    "score_rounded": round(score_val, 6),
                    "threshold": self.metadata.operating_threshold,
                    "distance_from_threshold": round(
                        abs(score_val - self.metadata.operating_threshold), 6
                    ),
                    "score_type": self.metadata.score_type,
                    "model_id": self.metadata.model_id,
                    "display_name": self.metadata.display_name,
                    "artifact_sha256": self.metadata.artifact_sha256,
                    "artifact_sha256_short": self.metadata.artifact_sha256_short,
                }
            )
        return results

    def predict_single(
        self,
        feature_values: Mapping[str, Any],
        allow_column_reorder: bool = False,
    ) -> dict[str, Any]:
        """Validate and predict a single 30-feature mapping."""
        if not isinstance(feature_values, Mapping):
            raise InputValidationError(
                "Single-record input must be a mapping of feature names to numeric values."
            )
        frame = pd.DataFrame([dict(feature_values)])
        return self.predict_dataframe(frame, allow_column_reorder=allow_column_reorder)[0]

    def check_training_range_advisories(
        self,
        df: pd.DataFrame,
    ) -> list[str]:
        """Return non-blocking advisories for negative or extreme standardized inputs.

        Uses only aggregate training means/scales stored inside the frozen StandardScaler
        (no raw dataset rows required).
        """
        validated = self.validate_dataframe(df, allow_column_reorder=True)
        advisories: list[str] = []

        neg_cols = [
            col for col in PREDICTOR_COLUMNS if float(validated[col].min()) < 0.0
        ]
        if neg_cols:
            advisories.append(
                "Negative value(s) detected in physical nuclear measurement feature(s): "
                f"{_format_column_preview(neg_cols)}. All WDBC reference features are >= 0."
            )

        scaler = self._pipeline.named_steps.get("scaler")
        if scaler is not None and hasattr(scaler, "mean_") and hasattr(scaler, "scale_"):
            z_scores = (
                validated.to_numpy(dtype="float64") - np.asarray(scaler.mean_, dtype="float64")
            ) / np.asarray(scaler.scale_, dtype="float64")
            max_abs_z = np.max(np.abs(z_scores), axis=0)
            extreme_cols = [
                f"{col} ({z:.1f} SD)"
                for col, z in zip(PREDICTOR_COLUMNS, max_abs_z)
                if z > 6.0
            ]
            if extreme_cols:
                advisories.append(
                    "Value(s) lie more than 6 training standard deviations from the training mean: "
                    f"{_format_column_preview(extreme_cols)}. Extrapolated SVM margins may be unreliable."
                )

        return advisories

    def explain_single_perturbation(
        self,
        feature_values: Mapping[str, Any],
        allow_column_reorder: bool = False,
    ) -> dict[str, Any]:
        """Compute deterministic local single-feature perturbation sensitivity.

        Replaces each feature one at a time with the frozen StandardScaler's training
        mean and records delta_margin = score(input) - score(input with feature j at training mean).
        Positive delta_margin indicates that the feature's value pushes the uncalibrated
        decision margin toward Malignant (M); negative pushes toward Benign (B).
        """
        validated = self.validate_dataframe(
            pd.DataFrame([dict(feature_values)]),
            allow_column_reorder=allow_column_reorder,
        )
        scaler = self._pipeline.named_steps.get("scaler")
        if scaler is None or not hasattr(scaler, "mean_") or not hasattr(scaler, "scale_"):
            raise ArtifactIntegrityError(
                "Frozen pipeline does not expose a fitted 'scaler' step with training mean/scale."
            )

        base_row = validated.iloc[0].to_numpy(dtype="float64")
        train_means = np.asarray(scaler.mean_, dtype="float64")
        train_scales = np.asarray(scaler.scale_, dtype="float64")

        # Build 31-row batch: row 0 = original input, rows 1..30 = single-feature replacements,
        # plus row 31 = all-training-mean reference vector.
        batch = np.tile(base_row, (len(PREDICTOR_COLUMNS) + 2, 1))
        for j in range(len(PREDICTOR_COLUMNS)):
            batch[j + 1, j] = train_means[j]
        batch[-1, :] = train_means

        batch_df = pd.DataFrame(batch, columns=list(PREDICTOR_COLUMNS))
        scores, _, _ = extract_positive_scores(self._pipeline, batch_df)

        input_score = float(scores[0])
        reference_score = float(scores[-1])
        contributions: list[dict[str, Any]] = []
        for j, col in enumerate(PREDICTOR_COLUMNS):
            perturbed_score = float(scores[j + 1])
            delta = float(input_score - perturbed_score)
            z_val = float((base_row[j] - train_means[j]) / train_scales[j])
            contributions.append(
                {
                    "feature": col,
                    "input_value": float(base_row[j]),
                    "training_mean": float(train_means[j]),
                    "z_score": round(z_val, 4),
                    "delta_margin": delta,
                    "abs_delta_margin": abs(delta),
                    "direction_toward": (
                        "Malignant (M)" if delta >= 0.0 else "Benign (B)"
                    ),
                }
            )

        contributions.sort(key=lambda item: item["abs_delta_margin"], reverse=True)
        return {
            "method": (
                "Single-feature perturbation relative to frozen StandardScaler training mean "
                "(non-causal; correlated features share influence; differs from multi-background SHAP)"
            ),
            "input_score": input_score,
            "training_mean_reference_score": reference_score,
            "threshold": self.metadata.operating_threshold,
            "contributions": contributions,
        }


def load_frozen_predictor(
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    artifact_path: Path | str | None = None,
) -> BreastWisePredictor:
    """Load and cryptographically verify the frozen BreastWise pipeline artifact.

    Fails closed with ArtifactIntegrityError if the manifest is missing/malformed,
    the pipeline artifact is missing, the SHA-256 digest does not match, or the
    loaded pipeline violates the expected 30-feature contract or class ordering.
    """
    m_path = Path(manifest_path)
    if not m_path.is_file():
        raise ArtifactIntegrityError(
            "Frozen model manifest file is missing. Cannot initialize verified inference."
        )

    try:
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ArtifactIntegrityError(
            "Frozen model manifest could not be parsed as valid JSON."
        ) from exc

    required_keys = (
        "freeze_id",
        "model_id",
        "display_name",
        "family",
        "preprocessing_branch",
        "estimator_class",
        "estimator_params",
        "predictor_columns",
        "classes_order",
        "score_type",
        "operating_threshold",
        "artifact_filename",
        "artifact_sha256",
        "artifact_size_bytes",
        "feature_contract_version",
        "feature_contract_sha256",
    )
    missing_keys = [k for k in required_keys if k not in manifest]
    if missing_keys:
        raise ArtifactIntegrityError(
            f"Frozen model manifest is incomplete (missing keys: {', '.join(missing_keys)})."
        )

    if list(manifest["predictor_columns"]) != list(PREDICTOR_COLUMNS):
        raise ArtifactIntegrityError(
            "Frozen manifest predictor_columns do not match canonical 30-feature contract."
        )
    if str(manifest["feature_contract_sha256"]).upper() != FEATURE_CONTRACT_SHA256:
        raise ArtifactIntegrityError(
            "Frozen manifest feature_contract_sha256 does not match code feature contract."
        )
    if str(manifest["feature_contract_version"]) != CONTRACT_VERSION:
        raise ArtifactIntegrityError(
            "Frozen manifest feature_contract_version does not match code contract version."
        )

    a_path = (
        Path(artifact_path)
        if artifact_path is not None
        else m_path.parent / str(manifest["artifact_filename"])
    )
    if not a_path.is_file():
        raise ArtifactIntegrityError(
            "Frozen model pipeline artifact file is missing. Application will not train on startup."
        )

    expected_sha256 = str(manifest["artifact_sha256"]).strip().upper()
    actual_sha256 = compute_file_sha256(a_path)
    if actual_sha256 != expected_sha256:
        raise ArtifactIntegrityError(
            "Frozen model artifact SHA-256 verification failed "
            f"(expected {expected_sha256[:12]}..., observed {actual_sha256[:12]}...). "
            "Refusing to run inference on an unverified artifact."
        )

    try:
        pipeline = joblib.load(a_path)
    except Exception as exc:
        raise ArtifactIntegrityError(
            "Verified model artifact could not be deserialized cleanly in the current Python / "
            "scikit-learn environment."
        ) from exc

    if not hasattr(pipeline, "named_steps") or "contract" not in pipeline.named_steps:
        raise ArtifactIntegrityError(
            "Deserialized model object does not contain the required 'contract' pipeline step."
        )

    contract_cols = [str(c) for c in pipeline.named_steps["contract"].get_feature_names_out()]
    if contract_cols != list(PREDICTOR_COLUMNS):
        raise ArtifactIntegrityError(
            "Loaded pipeline feature contract does not match canonical 30 predictor columns."
        )

    if not hasattr(pipeline, "classes_"):
        raise ArtifactIntegrityError("Loaded pipeline is missing fitted classes_ metadata.")

    classes_order = tuple(int(c) for c in pipeline.classes_)
    manifest_classes = tuple(int(c) for c in manifest["classes_order"])
    if classes_order != (0, 1) or classes_order != manifest_classes:
        raise ArtifactIntegrityError(
            f"Loaded pipeline class ordering {classes_order} does not match expected {manifest_classes}."
        )

    metadata = PredictorMetadata(
        freeze_id=str(manifest["freeze_id"]),
        model_id=str(manifest["model_id"]),
        display_name=str(manifest["display_name"]),
        family=str(manifest["family"]),
        preprocessing_branch=str(manifest["preprocessing_branch"]),
        estimator_class=str(manifest["estimator_class"]),
        estimator_params=dict(manifest["estimator_params"]),
        score_type=str(manifest["score_type"]),
        operating_threshold=float(manifest["operating_threshold"]),
        classes_order=classes_order,
        artifact_filename=str(manifest["artifact_filename"]),
        artifact_sha256=actual_sha256,
        artifact_size_bytes=int(a_path.stat().st_size),
        feature_contract_version=str(manifest["feature_contract_version"]),
        feature_contract_sha256=str(manifest["feature_contract_sha256"]).upper(),
        held_out_test_opened=bool(manifest.get("held_out_test_opened", False)),
        environment={str(k): str(v) for k, v in manifest.get("environment", {}).items()},
    )
    return BreastWisePredictor(pipeline=pipeline, metadata=metadata)
