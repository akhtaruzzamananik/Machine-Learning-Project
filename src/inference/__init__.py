"""BreastWise AI inference package (STEP-037 / STEP-039).

Provides hash-verified loading of the frozen Scikit-learn pipeline, strict
30-feature input validation, in-memory CSV parsing, and deterministic local
perturbation sensitivity relative to the frozen training scaler mean.
"""

from src.inference.predictor import (
    APPROVED_DISCLAIMER,
    DEFAULT_ARTIFACT_PATH,
    DEFAULT_MANIFEST_PATH,
    SYNTHETIC_DEMO_PROFILES,
    ArtifactIntegrityError,
    BreastWisePredictor,
    InputValidationError,
    build_synthetic_sample_csv,
    compute_file_sha256,
    load_frozen_predictor,
)

__all__ = [
    "APPROVED_DISCLAIMER",
    "ArtifactIntegrityError",
    "BreastWisePredictor",
    "DEFAULT_ARTIFACT_PATH",
    "DEFAULT_MANIFEST_PATH",
    "InputValidationError",
    "SYNTHETIC_DEMO_PROFILES",
    "build_synthetic_sample_csv",
    "compute_file_sha256",
    "load_frozen_predictor",
]
