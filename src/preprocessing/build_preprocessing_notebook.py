"""Build the clean, Kaggle-ready and locally reproducible Preprocessing notebook (notebooks/02_preprocessing.ipynb).

Self-contained so it executes identically on Kaggle (with Internet ON) and inside
the local project repository, with zero internal planning jargon.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NB_PATH = REPO_ROOT / "notebooks" / "02_preprocessing.ipynb"


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


CELLS = [
    md_cell(
        """
# BreastWise AI — Target Contract, Stratified Split & Leakage-Safe Preprocessing

**Project:** BreastWise: An Explainable Machine Learning-Based Breast Cancer Classification and Decision Support System  
**Course:** CSE431 Machine Learning · Fall 2026 · Group 05  
**Team Members:** Al-Javin Nishu (232-15-226), Akhtaruzzaman Anik (232-15-252), Alzubair Ahmed (232-15-591), Rayan Ahmed (232-15-847), Nafis Sadiq (232-15-895)  
**Official Dataset:** [UCI Wisconsin Diagnostic Breast Cancer (WDBC)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) · DOI: `10.24432/C5DW2B` · License: `CC BY 4.0`

> **Educational Use Notice:** BreastWise AI is an educational machine-learning prototype built using a public research dataset. It is **not a medical device** and must **not** be used to diagnose, screen, or guide treatment. Any health concern should be discussed with a qualified healthcare professional.
"""
    ),
    md_cell("## 1. Environment & Setup"),
    code_cell(
        """
import hashlib
import json
import platform
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from IPython.display import display
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "grid.alpha": 0.25,
})

IS_KAGGLE = Path("/kaggle/working").exists()
if IS_KAGGLE:
    WORK_DIR = Path("/kaggle/working/wdbc_data")
    FIG_DIR = Path("/kaggle/working/figures")
else:
    cwd = Path.cwd()
    repo_root = cwd.parent if cwd.name == "notebooks" else cwd
    WORK_DIR = repo_root / "data" / "raw"
    FIG_DIR = repo_root / "reports" / "figures"

WORK_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

print("Runtime environment:", "Kaggle" if IS_KAGGLE else "Local workspace")
print(f"Python:       {platform.python_version()}")
print(f"pandas:       {pd.__version__}")
print(f"numpy:        {np.__version__}")
print(f"scikit-learn: {sklearn.__version__}")
print(f"matplotlib:   {matplotlib.__version__}")
"""
    ),
    md_cell(
        """
## 2. Official UCI WDBC Loading & SHA-256 Integrity Check

We load the official UCI WDBC archive directly from `archive.ics.uci.edu` (or the verified local raw file) and assert exact SHA-256 integrity before defining any split or transformation.
"""
    ),
    code_cell(
        """
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip"
EXPECTED_ZIP_SHA256 = "BC154869EF13F753F9E2B5A17E248CFE1BA4B6721DB7C4DA9F4880E40B05D3AF"
EXPECTED_WDBC_DATA_SHA256 = "D606AF411F3E5BE8A317A5A8B652B425AAF0FF38CA683D5327FFFF94C3695F4A"

BASE_FEATURES = (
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
FEATURE_GROUPS = ("mean", "se", "worst")
ID_COLUMN = "id"
TARGET_COLUMN = "diagnosis"
PREDICTOR_COLUMNS = tuple(f"{f}_{g}" for g in FEATURE_GROUPS for f in BASE_FEATURES)
ALL_COLUMNS = (ID_COLUMN, TARGET_COLUMN, *PREDICTOR_COLUMNS)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


zip_path = WORK_DIR / "breast+cancer+wisconsin+diagnostic.zip"
extracted_dir = WORK_DIR / "extracted"
raw_data_path = extracted_dir / "wdbc.data"

if not raw_data_path.exists():
    if not zip_path.exists():
        try:
            urllib.request.urlretrieve(UCI_ZIP_URL, zip_path)
        except urllib.error.URLError as exc:
            raise RuntimeError(
                "Could not reach archive.ics.uci.edu. On Kaggle, enable 'Internet: ON' "
                "in Notebook options and re-run."
            ) from exc
    assert compute_sha256(zip_path) == EXPECTED_ZIP_SHA256
    extracted_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extracted_dir)

sha_data = compute_sha256(raw_data_path)
assert sha_data == EXPECTED_WDBC_DATA_SHA256, f"wdbc.data SHA-256 mismatch: {sha_data}"

df = pd.read_csv(
    raw_data_path,
    header=None,
    names=list(ALL_COLUMNS),
    sep=",",
    encoding="ascii",
)
assert df.shape == (569, 32)
print(f"Loaded verified official WDBC: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"wdbc.data SHA-256: {sha_data}")
"""
    ),
    md_cell(
        """
## 3. Prediction Target & 30-Feature Contract

To keep scripts, cross-validation, evaluation metrics, explainability, and the final educational app 100% aligned:
- **Prediction unit:** One digitized FNA breast-mass record from WDBC (not a clinical patient diagnosis).
- **Excluded identifier:** `id` is strictly removed from predictors (`0` identifier leakage).
- **Target encoding:** `B` (Benign) → `0`, `M` (Malignant) → `1`. **Malignant (`M = 1`)** is the designated positive class for precision, recall/sensitivity, F1, and ROC-AUC.
- **Input contract:** Exact ordered tuple of 30 `float64` predictors with strict missing/non-finite/reordering rejection via a stateless Scikit-learn `FeatureContractValidator`.
"""
    ),
    code_cell(
        """
TARGET_MAPPING = {"B": 0, "M": 1}
POSITIVE_CLASS_LABEL = "M"
POSITIVE_CLASS_INT = 1

CONTRACT_PAYLOAD = json.dumps({
    "contract_version": "1.0.0",
    "excluded_id_column": ID_COLUMN,
    "target_column": TARGET_COLUMN,
    "target_mapping": TARGET_MAPPING,
    "positive_class_label": POSITIVE_CLASS_LABEL,
    "positive_class_int": POSITIVE_CLASS_INT,
    "predictor_columns": list(PREDICTOR_COLUMNS),
}, sort_keys=True).encode("utf-8")
FEATURE_CONTRACT_SHA256 = hashlib.sha256(CONTRACT_PAYLOAD).hexdigest().upper()


def encode_target(y_raw) -> np.ndarray:
    s = pd.Series(y_raw, copy=False)
    if s.isna().any():
        raise ValueError("Missing values in target labels.")
    cleaned = s.astype(str).str.strip()
    unknown = sorted(set(cleaned.unique()) - set(TARGET_MAPPING.keys()))
    if unknown:
        raise ValueError(f"Unexpected target labels: {unknown}")
    return cleaned.map(TARGET_MAPPING).astype("int64").to_numpy()


def validate_feature_frame(X: pd.DataFrame, strict_order: bool = True) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"Expected pandas.DataFrame, got {type(X).__name__}.")
    cols = list(X.columns)
    expected = list(PREDICTOR_COLUMNS)
    if ID_COLUMN in cols:
        raise ValueError("Identifier column 'id' must be excluded from predictors.")
    if TARGET_COLUMN in cols:
        raise ValueError("Target column 'diagnosis' must not appear in predictors.")
    missing = [c for c in expected if c not in cols]
    extra = [c for c in cols if c not in expected]
    if missing or extra:
        raise ValueError(f"Schema mismatch. Missing={missing}, Extra={extra}")
    if strict_order and cols != expected:
        raise ValueError("Feature order does not match canonical 30-feature contract.")
    out = X[expected].copy()
    for col in expected:
        if not pd.api.types.is_numeric_dtype(out[col]):
            raise ValueError(f"Non-numeric dtype in {col}")
        out[col] = out[col].astype("float64")
        if not np.isfinite(out[col].to_numpy()).all():
            raise ValueError(f"Missing or non-finite values detected in {col}")
    return out


class FeatureContractValidator(BaseEstimator, TransformerMixin):
    def __init__(self, strict_order: bool = True):
        self.strict_order = strict_order

    def fit(self, X: pd.DataFrame, y=None):
        validated = validate_feature_frame(X, strict_order=self.strict_order)
        self.feature_names_in_ = np.asarray(validated.columns, dtype=object)
        self.n_features_in_ = len(PREDICTOR_COLUMNS)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return validate_feature_frame(X, strict_order=self.strict_order)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(PREDICTOR_COLUMNS, dtype=object)


X = validate_feature_frame(df[list(PREDICTOR_COLUMNS)], strict_order=True)
y = encode_target(df[TARGET_COLUMN])

contract_table = pd.DataFrame([
    {"Contract Field": "Prediction unit", "Specification": "Single WDBC tabular record (569 total)"},
    {"Contract Field": "Excluded identifier", "Specification": f"{ID_COLUMN} (explicitly rejected if passed to pipeline)"},
    {"Contract Field": "Target mapping", "Specification": "B (Benign) -> 0 | M (Malignant, Positive Class) -> 1"},
    {"Contract Field": "Predictor count & dtype", "Specification": f"{X.shape[1]} numeric float64 features (10 mean, 10 se, 10 worst)"},
    {"Contract Field": "Feature contract SHA-256", "Specification": FEATURE_CONTRACT_SHA256},
])
display(contract_table)
"""
    ),
    md_cell(
        """
## 4. Preregistered Split, CV & Evaluation Protocol

All modeling decisions below are locked **before** fitting any baseline model:
- **Holdout Split:** Single fixed **80% Train (`455`) / 20% Held-Out Test (`114`)** stratified split with `random_state = 42`.
- **Cross-Validation (Training Only):** **5-fold `StratifiedKFold`** (`shuffle=True`, `random_state=42`) run exclusively on `X_train` (`455` rows).
- **Held-Out Test Isolation:** `X_test` and `y_test` are never used for scaling, feature selection, hyperparameter tuning, threshold tuning, or model selection.
- **Operating Threshold:** Default `0.50` on predicted malignant probability (any threshold study must occur strictly inside training CV).
- **Required Metrics:** Accuracy, Malignant Precision, Malignant Recall / Sensitivity, Specificity, Malignant F1-score, and ROC-AUC (from continuous scores/probabilities), reported with confusion counts and denominators.
"""
    ),
    code_cell(
        """
TEST_SIZE = 0.20
SPLIT_RANDOM_STATE = 42
CV_N_SPLITS = 5
CV_RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.50

all_idx = np.arange(len(df), dtype="int64")
train_idx, test_idx = train_test_split(
    all_idx,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=SPLIT_RANDOM_STATE,
)
train_idx = np.sort(train_idx)
test_idx = np.sort(test_idx)

# Verify disjoint indices and disjoint record IDs
assert set(train_idx.tolist()).isdisjoint(set(test_idx.tolist()))
assert set(df.iloc[train_idx][ID_COLUMN].tolist()).isdisjoint(set(df.iloc[test_idx][ID_COLUMN].tolist()))

X_train = X.iloc[train_idx].reset_index(drop=True)
X_test = X.iloc[test_idx].reset_index(drop=True)
y_train = y[train_idx]
y_test = y[test_idx]

cv = StratifiedKFold(n_splits=CV_N_SPLITS, shuffle=True, random_state=CV_RANDOM_STATE)

def summarize_slice(name, y_vec):
    n = int(len(y_vec))
    n_b = int((y_vec == 0).sum())
    n_m = int((y_vec == 1).sum())
    return {
        "Partition": name,
        "Total": n,
        "Benign (0)": n_b,
        "Malignant (1)": n_m,
        "Benign %": round(100.0 * n_b / n, 2),
        "Malignant %": round(100.0 * n_m / n, 2),
    }

partition_rows = [
    summarize_slice("Full Dataset", y),
    summarize_slice("Locked Train (80%)", y_train),
    summarize_slice("Locked Held-Out Test (20%)", y_test),
]
cv_fold_summaries = []
seen_val = []
for fold_num, (f_tr, f_va) in enumerate(cv.split(X_train, y_train), start=1):
    assert set(f_tr.tolist()).isdisjoint(set(f_va.tolist()))
    seen_val.extend(f_va.tolist())
    row = summarize_slice(f"Train CV Fold {fold_num} (Val Slice)", y_train[f_va])
    partition_rows.append(row)
    cv_fold_summaries.append(row)

assert sorted(seen_val) == list(range(len(X_train)))
partition_df = pd.DataFrame(partition_rows)
display(partition_df)
"""
    ),
    md_cell("### 4.1 Figure 1 — Stratification Balance Across Full, Train, Test & 5 CV Folds"),
    code_cell(
        """
CLASS_PALETTE = {"B": "#2B6CB0", "M": "#C53030"}

labels = [
    f"Full\\n(N={len(y)})",
    f"Train\\n(n={len(y_train)})",
    f"Test\\n(n={len(y_test)})",
] + [f"CV Fold {i}\\n(val n={r['Total']})" for i, r in enumerate(cv_fold_summaries, start=1)]

b_pcts = list(partition_df["Benign %"])
m_pcts = list(partition_df["Malignant %"])

x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(11.2, 4.9))
ax.bar(x, b_pcts, width=0.58, color=CLASS_PALETTE["B"], label="Benign (B = 0)", edgecolor="#1A202C", linewidth=0.7)
ax.bar(x, m_pcts, bottom=b_pcts, width=0.58, color=CLASS_PALETTE["M"], label="Malignant (M = 1, Positive)", edgecolor="#1A202C", linewidth=0.7)
ax.axhline(b_pcts[0], color="#1A202C", linestyle="--", linewidth=1.1, alpha=0.85, label=f"Full-dataset B share ({b_pcts[0]:.2f}%)")

for i, (bp, mp) in enumerate(zip(b_pcts, m_pcts)):
    ax.text(i, bp / 2, f"{bp:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax.text(i, bp + mp / 2, f"{mp:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0, 108)
ax.set_ylabel("Class proportion (%)")
ax.set_title("Figure 1: Stratified Split (80/20, Seed 42) & 5-Fold Training-Only CV Balance", fontweight="bold", pad=10)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=True)
ax.grid(axis="y", linestyle="--", alpha=0.25)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.text(
    0.5, 0.005,
    "Held-out Test (n=114) is locked and excluded from CV folds, scaling fits, and model selection.",
    ha="center", fontsize=8.2, color="#4A5568",
)
fig.tight_layout(rect=[0, 0.04, 1, 1])
fig.savefig(FIG_DIR / "FIG05_split_and_cv_stratification.png")
plt.show()
"""
    ),
    md_cell(
        """
## 5. Data Cleaning & Class-Imbalance Decisions

Based on our verified data-quality audit (569 rows, 0 missing/sentinel values, 0 non-finite entries, 0 duplicate IDs/rows/vectors):
1. **Missingness:** `0` missing values in WDBC; no global imputation is applied, while `FeatureContractValidator` strictly rejects missing or non-finite inputs at runtime.
2. **Duplicates & Zero-Concavity Rows:** `0` duplicate records; the `13` Benign rows with `0.0` concavity/concave-points are geometrically valid and **retained unmodified** (`569` before → `569` after).
3. **Outliers:** Right-skewed tail points (e.g., `area_se`, `area_worst`) are **retained without clipping or deletion** because statistical extremeness is not evidence of data error on a small `N = 569` dataset.
4. **Class Imbalance (`62.74% B` vs `37.26% M`):** Moderate imbalance (`1.68 : 1`) does not justify distorting the dataset with pre-split resampling. **Held-out test prevalence is never rebalanced.** If `class_weight="balanced"` is explored for linear/tree/SVM models, it will be compared cleanly inside training-only CV folds.
"""
    ),
    md_cell(
        """
## 6. Model-Specific Leakage-Safe Scikit-learn Pipelines

Because predictor magnitudes span more than six orders of magnitude (`fractal_dimension_se` min `0.000895` vs `area_worst` max `4,254.0`), we define two explicit preprocessing branches covering all **8 required classifiers across 6 families**:
- **Scaled branch (`FeatureContractValidator` → `StandardScaler` → `estimator`):** Logistic Regression, KNN, SVM, MLP Classifier. `StandardScaler` is fitted **exclusively inside each training fold**.
- **Unscaled branch (`FeatureContractValidator` → `estimator`):** Decision Tree, Random Forest, Extra Trees, Gradient Boosting (tree splits are invariant to monotonic linear scaling).
"""
    ),
    code_cell(
        """
MODEL_PREPROCESSING_CATALOG = [
    ("logistic_regression", "Logistic Regression", "Linear / statistical", True, "scaled_standard", "Regularized linear weights & L-BFGS convergence are scale-sensitive"),
    ("knn", "K-Nearest Neighbours", "Distance-based", True, "scaled_standard", "Neighbor distances are dominated by large-magnitude predictors without scaling"),
    ("svm", "Support Vector Machine", "Kernel-based", True, "scaled_standard", "Kernel margins and C regularization depend on predictor scale"),
    ("mlp", "MLP Classifier", "Neural network", True, "scaled_standard", "Gradient-based neural optimization requires standardized inputs"),
    ("decision_tree", "Decision Tree", "Tree-based", False, "unscaled_native", "Axis-aligned splits are invariant to monotonic linear scaling"),
    ("random_forest", "Random Forest", "Ensemble (bagging)", False, "unscaled_native", "Bagged trees operate on raw feature order statistics"),
    ("extra_trees", "Extra Trees", "Ensemble (randomized trees)", False, "unscaled_native", "Randomized tree splits operate cleanly on raw scales"),
    ("gradient_boosting", "Gradient Boosting", "Ensemble (boosting)", False, "unscaled_native", "Boosted tree base learners are invariant to linear scaling"),
]

CATALOG_BY_KEY = {row[0]: row for row in MODEL_PREPROCESSING_CATALOG}


def build_preprocessing_pipeline(model_key: str, estimator=None, strict_order: bool = True) -> Pipeline:
    if model_key not in CATALOG_BY_KEY:
        raise ValueError(f"Unknown model key: {model_key}")
    requires_scaling = CATALOG_BY_KEY[model_key][3]
    steps = [("contract", FeatureContractValidator(strict_order=strict_order))]
    if requires_scaling:
        scaler = StandardScaler()
        scaler.set_output(transform="pandas")
        steps.append(("scaler", scaler))
    if estimator is not None:
        steps.append(("estimator", estimator))
    return Pipeline(steps=steps)


catalog_df = pd.DataFrame(
    [
        {
            "Model": r[1],
            "Family": r[2],
            "Branch": r[4],
            "Fit Boundary": "Fit inside each training fold only" if r[3] else "Stateless validation only (no scaling)",
            "Rationale": r[5],
        }
        for r in MODEL_PREPROCESSING_CATALOG
    ]
)
display(catalog_df)
"""
    ),
    md_cell("### 6.1 Figure 2 — Effect of Train-Only Standardization on Multi-Scale Predictors"),
    code_cell(
        """
sample_cols = [
    "fractal_dimension_se",
    "smoothness_mean",
    "concavity_mean",
    "radius_mean",
    "area_mean",
    "area_worst",
]

scaled_pipe = build_preprocessing_pipeline("logistic_regression")
scaled_pipe.fit(X_train, y_train)
X_train_scaled = scaled_pipe.transform(X_train)

fig, (ax_raw, ax_scaled) = plt.subplots(1, 2, figsize=(13.2, 5.2))
y_pos = np.arange(len(sample_cols))

raw_medians = [float(X_train[c].median()) for c in sample_cols]
raw_mins = [float(X_train[c].min()) for c in sample_cols]
raw_maxs = [float(X_train[c].max()) for c in sample_cols]

ax_raw.hlines(y_pos, raw_mins, raw_maxs, color="#2B6CB0", linewidth=2.6, alpha=0.8, label="Min–Max range (X_train)")
ax_raw.scatter(raw_medians, y_pos, color="#C53030", s=45, zorder=4, label="Median (X_train)")
ax_raw.set_xscale("log")
ax_raw.set_yticks(y_pos)
ax_raw.set_yticklabels(sample_cols, fontsize=9)
ax_raw.set_xlabel("Raw source scale (log10 axis)")
ax_raw.set_title("Before Scaling (Raw X_train: >6 Orders of Magnitude)", fontweight="bold")
ax_raw.grid(axis="x", linestyle="--", alpha=0.35)
ax_raw.legend(loc="lower right", fontsize=8.5)
ax_raw.spines["top"].set_visible(False)
ax_raw.spines["right"].set_visible(False)

import inspect
scaled_data = [X_train_scaled[c].to_numpy() for c in sample_cols]
orient_kw = (
    {"orientation": "horizontal"}
    if "orientation" in inspect.signature(ax_scaled.boxplot).parameters
    else {"vert": False}
)
bp = ax_scaled.boxplot(
    scaled_data,
    **orient_kw,
    positions=y_pos,
    widths=0.52,
    patch_artist=True,
    flierprops={"marker": "o", "markersize": 2.8, "alpha": 0.45, "markeredgecolor": "#4A5568"},
    medianprops={"color": "#1A202C", "linewidth": 1.6},
)
for patch in bp["boxes"]:
    patch.set_facecolor("#3182CE")
    patch.set_alpha(0.68)
    patch.set_edgecolor("#1A202C")
ax_scaled.axvline(0.0, color="#C53030", linestyle="--", linewidth=1.2, label="Train mean = 0.0")
ax_scaled.set_yticks(y_pos)
ax_scaled.set_yticklabels(sample_cols, fontsize=9)
ax_scaled.set_xlabel("Standardized z-score (StandardScaler fit on X_train only)")
ax_scaled.set_title("After Train-Only StandardScaler (LR / KNN / SVM / MLP)", fontweight="bold")
ax_scaled.grid(axis="x", linestyle="--", alpha=0.35)
ax_scaled.legend(loc="lower right", fontsize=8.5)
ax_scaled.spines["top"].set_visible(False)
ax_scaled.spines["right"].set_visible(False)

fig.suptitle("Figure 2: Effect of Train-Only Standardization Inside Leakage-Safe Pipeline (n_train = 455)", fontsize=12.5, fontweight="bold", y=0.98)
fig.text(
    0.5, 0.01,
    "StandardScaler parameters are learned strictly on training folds; held-out test rows are never inspected during fitting.",
    ha="center", fontsize=8.3, color="#4A5568",
)
fig.tight_layout(rect=[0, 0.035, 1, 0.93])
fig.savefig(FIG_DIR / "FIG06_train_only_scaling_effect.png")
plt.show()
"""
    ),
    md_cell(
        """
## 7. Automated Leakage-Prevention & Fit-Boundary Verification Suite

Before proceeding to baseline model training, we verify seven concrete invariants directly in code:
1. Train and held-out test indices and IDs are strictly disjoint, and `id` is excluded from predictors.
2. `StandardScaler` inside the scaled pipeline matches `X_train` mean/std to `< 1e-12` and strictly differs from full-dataset statistics.
3. Perturbing `X_test` to extreme values (`1e9`) produces **zero change** (`0.0`) in any fitted pipeline parameter.
4. Across all 5 `StratifiedKFold` folds, each fold's scaler fits **only** on its inner training slice (never seeing validation-fold or held-out test rows).
5. Unscaled tree pipelines pass raw values through untouched and preserve exact feature names (`get_feature_names_out()`).
6. `FeatureContractValidator` fails loudly on reordered columns, missing columns, injected `id`, `NaN` values, and unexpected target labels.
7. Raw `wdbc.data` SHA-256 hash remains completely unchanged after all operations.
"""
    ),
    code_cell(
        """
# 1. Disjointness & ID exclusion
assert set(train_idx.tolist()).isdisjoint(set(test_idx.tolist()))
assert ID_COLUMN not in X_train.columns and ID_COLUMN not in X_test.columns

# 2. Train-only fit boundary vs full dataset
scaler = scaled_pipe.named_steps["scaler"]
train_means = X_train.mean(axis=0).to_numpy()
train_stds = X_train.std(axis=0, ddof=0).to_numpy()
full_means = X.mean(axis=0).to_numpy()
assert np.max(np.abs(scaler.mean_ - train_means)) < 1e-12
assert np.max(np.abs(scaler.scale_ - train_stds)) < 1e-12
assert np.max(np.abs(scaler.mean_ - full_means)) > 1e-6

# 3. Synthetic test-perturbation invariance
p_clean = build_preprocessing_pipeline("svm", estimator=DummyClassifier(strategy="most_frequent"))
p_pert = clone(p_clean)
p_clean.fit(X_train, y_train)
p_pert.fit(X_train, y_train)
_ = p_pert.named_steps["scaler"].transform(X_test.copy() * 0.0 + 1e9)
assert np.array_equal(p_clean.named_steps["scaler"].mean_, p_pert.named_steps["scaler"].mean_)
assert np.array_equal(p_clean.named_steps["scaler"].scale_, p_pert.named_steps["scaler"].scale_)

# 4. Per-fold CV isolation
fold_audit_rows = []
for fold_num, (tr_i, va_i) in enumerate(cv.split(X_train, y_train), start=1):
    fp = build_preprocessing_pipeline("knn")
    fp.fit(X_train.iloc[tr_i], y_train[tr_i])
    f_mean = fp.named_steps["scaler"].mean_
    diff_inner = float(np.max(np.abs(f_mean - X_train.iloc[tr_i].mean(axis=0).to_numpy())))
    diff_outer = float(np.max(np.abs(f_mean - train_means)))
    assert diff_inner < 1e-12 and diff_outer > 1e-6
    assert list(fp.transform(X_train.iloc[va_i]).columns) == list(PREDICTOR_COLUMNS)
    fold_audit_rows.append({
        "Fold": fold_num,
        "Inner Train n": len(tr_i),
        "Val n": len(va_i),
        "Max |Mean Diff vs Inner Train|": f"{diff_inner:.2e}",
        "Max |Mean Diff vs Full X_train|": round(diff_outer, 4),
        "Isolated": "PASS",
    })

# 5. Unscaled identity & feature-name preservation
tree_pipe = build_preprocessing_pipeline("random_forest")
tree_pipe.fit(X_train, y_train)
assert np.array_equal(tree_pipe.transform(X_train).to_numpy(), X_train.to_numpy())
assert list(tree_pipe.get_feature_names_out()) == list(PREDICTOR_COLUMNS)
assert list(scaled_pipe.get_feature_names_out()) == list(PREDICTOR_COLUMNS)

# 6. Contract rejection checks
def _assert_raises(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return True
    raise AssertionError(f"Expected ValueError from {fn.__name__}")

assert _assert_raises(validate_feature_frame, X_train[list(reversed(PREDICTOR_COLUMNS))], True)
assert _assert_raises(validate_feature_frame, X_train.drop(columns=["radius_mean"]), True)
bad_id_df = X_train.copy(); bad_id_df[ID_COLUMN] = np.arange(len(bad_id_df))
assert _assert_raises(validate_feature_frame, bad_id_df, True)
bad_nan_df = X_train.copy(); bad_nan_df.iloc[0, 0] = np.nan
assert _assert_raises(validate_feature_frame, bad_nan_df, True)
assert _assert_raises(encode_target, ["B", "M", "INVALID"])

# 7. Raw file immutability
assert compute_sha256(raw_data_path) == EXPECTED_WDBC_DATA_SHA256

display(pd.DataFrame(fold_audit_rows))
print("ALL 7 LEAKAGE-PREVENTION & CONTRACT INVARIANTS PASSED.")
"""
    ),
    md_cell(
        """
## 8. Summary & Handoff to Baseline Modeling

- **Verified Feature & Target Contract:** 30 ordered `float64` predictors (`id` excluded), target `B → 0`, `M → 1` (Malignant positive class), contract hash locked.
- **Locked Split & CV:** Fixed 80/20 stratified holdout (`455` train / `114` held-out test, `random_state = 42`) + training-only 5-fold `StratifiedKFold` (`random_state = 42`).
- **Leakage-Safe Pipelines:** Ready for all 8 required classifiers across 6 families (`LR`, `KNN`, `SVM`, `MLP` with fold-local `StandardScaler`; `Decision Tree`, `Random Forest`, `Extra Trees`, `Gradient Boosting` unscaled).
- **Held-Out Test Policy:** `X_test` (`n = 114`) remains unopened and untouched until all 8 baseline runs, training-only hyperparameter tuning, and final candidate selection are frozen.

---
*BreastWise AI is an educational machine-learning prototype built using a public research dataset. It is not a medical device and must not be used to diagnose, screen, or guide treatment. Any health concern should be discussed with a qualified healthcare professional.*
"""
    ),
]


def main() -> None:
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    cells_with_ids = []
    for idx, cell in enumerate(CELLS, start=1):
        c = dict(cell)
        c["id"] = f"breastwise-prep-{idx:02d}"
        cells_with_ids.append(c)
    notebook = {
        "cells": cells_with_ids,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.14",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_PATH.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"Wrote clean preprocessing notebook: {NB_PATH} ({len(cells_with_ids)} cells)")


if __name__ == "__main__":
    main()
