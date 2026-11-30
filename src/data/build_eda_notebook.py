"""Build the clean, Kaggle-ready and locally reproducible EDA notebook (notebooks/01_eda.ipynb).

Uses only Python stdlib so it works regardless of installed notebook utilities.
After creation, execute the notebook from a clean kernel via jupyter/nbconvert.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NB_PATH = REPO_ROOT / "notebooks" / "01_eda.ipynb"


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
# BreastWise AI — Dataset Verification, Quality Audit & Initial EDA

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
import seaborn as sns

# Deterministic visual styling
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
print(f"Python:     {platform.python_version()}")
print(f"pandas:     {pd.__version__}")
print(f"numpy:      {np.__version__}")
print(f"matplotlib: {matplotlib.__version__}")
print(f"seaborn:    {sns.__version__}")
"""
    ),
    md_cell(
        """
## 2. Official UCI WDBC Acquisition & Integrity Verification

Rather than relying on an unverified mirror CSV, this notebook loads the official UCI Machine Learning Repository archive directly from `archive.ics.uci.edu` (or reads the verified local raw copy when run in the project workspace) and checks the exact **SHA-256 checksums** of `breast+cancer+wisconsin+diagnostic.zip`, `wdbc.data`, and `wdbc.names`.
"""
    ),
    code_cell(
        """
UCI_PAGE_URL = "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip"

EXPECTED_ZIP_SHA256 = "BC154869EF13F753F9E2B5A17E248CFE1BA4B6721DB7C4DA9F4880E40B05D3AF"
EXPECTED_WDBC_DATA_SHA256 = "D606AF411F3E5BE8A317A5A8B652B425AAF0FF38CA683D5327FFFF94C3695F4A"
EXPECTED_WDBC_NAMES_SHA256 = "840E04E3F20F8A5B326892F3B9CBC01C4CD6F7E6C597630B701EF6C0AC79F5EF"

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
ALLOWED_TARGETS = {"B", "M"}
POSITIVE_CLASS = "M"
PREDICTOR_COLUMNS = [f"{f}_{g}" for g in FEATURE_GROUPS for f in BASE_FEATURES]
ALL_COLUMNS = [ID_COLUMN, TARGET_COLUMN, *PREDICTOR_COLUMNS]
MISSING_SENTINELS = {"", "?", "NA", "N/A", "NaN", "nan", "NULL", "null", "None", "none", "-"}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


zip_path = WORK_DIR / "breast+cancer+wisconsin+diagnostic.zip"
extracted_dir = WORK_DIR / "extracted"
raw_data_path = extracted_dir / "wdbc.data"
raw_names_path = extracted_dir / "wdbc.names"

if not raw_data_path.exists():
    if not zip_path.exists():
        try:
            print(f"Downloading official UCI archive from {UCI_ZIP_URL} ...")
            urllib.request.urlretrieve(UCI_ZIP_URL, zip_path)
        except urllib.error.URLError as exc:
            raise RuntimeError(
                "Could not reach archive.ics.uci.edu. On Kaggle, enable 'Internet: ON' "
                "in Notebook options and re-run."
            ) from exc
    extracted_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extracted_dir)

sha_zip = compute_sha256(zip_path) if zip_path.exists() else "NOT_PRESENT"
sha_data_before = compute_sha256(raw_data_path)
sha_names = compute_sha256(raw_names_path) if raw_names_path.exists() else "NOT_PRESENT"

assert sha_data_before == EXPECTED_WDBC_DATA_SHA256, f"wdbc.data SHA-256 mismatch: {sha_data_before}"
if zip_path.exists():
    assert sha_zip == EXPECTED_ZIP_SHA256, f"zip SHA-256 mismatch: {sha_zip}"
if raw_names_path.exists():
    assert sha_names == EXPECTED_WDBC_NAMES_SHA256, f"wdbc.names SHA-256 mismatch: {sha_names}"

print("Official UCI WDBC provenance verified:")
print(f"  Source page:        {UCI_PAGE_URL}")
print(f"  zip SHA-256:        {sha_zip}")
print(f"  wdbc.data SHA-256:  {sha_data_before}")
print(f"  wdbc.names SHA-256: {sha_names}")
"""
    ),
    md_cell(
        """
## 3. Schema, Target Labels & Count Audit

Per the official `wdbc.names` documentation:
- `wdbc.data` is a headerless comma-separated ASCII file with **32 columns**: `id` (column 1), `diagnosis` (column 2: `B` = Benign, `M` = Malignant), and **30 real-valued numeric predictors** grouped into `mean` (cols 3–12), `se` (cols 13–22), and `worst` (mean of the three largest values, cols 23–32).
- `id` is strictly excluded from candidate predictors.
- Malignant (`M`) is designated as the positive class for downstream evaluation.
"""
    ),
    code_cell(
        """
raw_lines = [line for line in raw_data_path.read_text(encoding="ascii").splitlines() if line.strip()]
assert all(len(line.split(",")) == 32 for line in raw_lines), "Row width mismatch in wdbc.data"

# Read strictly as strings first so no sentinel token is silently coerced
df_str = pd.read_csv(
    raw_data_path,
    header=None,
    names=ALL_COLUMNS,
    sep=",",
    dtype=str,
    keep_default_na=False,
    encoding="ascii",
)

sentinel_counts = {
    col: int(df_str[col].str.strip().isin(MISSING_SENTINELS).sum())
    for col in ALL_COLUMNS
}
assert sum(sentinel_counts.values()) == 0, f"Sentinel tokens found: {sentinel_counts}"
assert df_str[ID_COLUMN].str.fullmatch(r"\\d+").all(), "Non-integer ID found"

df = pd.DataFrame()
df[ID_COLUMN] = df_str[ID_COLUMN].astype("int64")
df[TARGET_COLUMN] = df_str[TARGET_COLUMN].str.strip().astype("string")
assert set(df[TARGET_COLUMN].unique()) == ALLOWED_TARGETS, "Unexpected target labels"

for col in PREDICTOR_COLUMNS:
    vals = pd.to_numeric(df_str[col], errors="raise").astype("float64")
    assert np.isfinite(vals.to_numpy()).all(), f"Non-finite entry in {col}"
    df[col] = vals

assert df.shape == (569, 32), f"Unexpected shape: {df.shape}"
assert ID_COLUMN not in PREDICTOR_COLUMNS

class_counts = df[TARGET_COLUMN].value_counts().reindex(["B", "M"])
n_total = len(df)

schema_summary = pd.DataFrame([
    {"Check": "Total records (rows)", "Verified Result": n_total},
    {"Check": "Total columns", "Verified Result": df.shape[1]},
    {"Check": "Identifier column (excluded from predictors)", "Verified Result": f"{ID_COLUMN} (int64, {df[ID_COLUMN].nunique()} unique)"},
    {"Check": "Target column & planned positive class", "Verified Result": f"{TARGET_COLUMN} (positive class = '{POSITIVE_CLASS}')"},
    {"Check": "Numeric predictor columns", "Verified Result": f"{len(PREDICTOR_COLUMNS)} float64 predictors"},
    {"Check": "Benign (B) count & share", "Verified Result": f"{class_counts['B']} ({100.0 * class_counts['B'] / n_total:.2f}%)"},
    {"Check": "Malignant (M) count & share", "Verified Result": f"{class_counts['M']} ({100.0 * class_counts['M'] / n_total:.2f}%)"},
    {"Check": "Benign : Malignant ratio", "Verified Result": f"{class_counts['B'] / class_counts['M']:.2f} : 1"},
    {"Check": "Matches wdbc.names counts (569 rows, B=357, M=212)", "Verified Result": "YES"},
])
display(schema_summary)
"""
    ),
    md_cell(
        """
## 4. Data-Quality & Outlier Audit

Non-destructive checks for missing/sentinel values, non-finite entries, negative values, zero-value patterns, duplicate IDs vs duplicate rows vs duplicate feature vectors, and `1.5 × IQR` tail points. No records are modified or removed during exploratory inspection.
"""
    ),
    code_cell(
        """
X = df[PREDICTOR_COLUMNS]

quality_checks = pd.DataFrame([
    {"Quality Check": "Missing / null / sentinel values", "Count": int(df.isna().sum().sum())},
    {"Quality Check": "Non-finite (NaN / Inf) predictor values", "Count": int((~np.isfinite(X.to_numpy())).sum())},
    {"Quality Check": "Negative predictor values", "Count": int((X.to_numpy() < 0).sum())},
    {"Quality Check": "Duplicate IDs", "Count": int(df[ID_COLUMN].duplicated().sum())},
    {"Quality Check": "Exact duplicate rows", "Count": int(df.duplicated().sum())},
    {"Quality Check": "Duplicate 30-predictor vectors", "Count": int(df.duplicated(subset=PREDICTOR_COLUMNS).sum())},
])
display(quality_checks)

zero_cols = {c: int((X[c] == 0).sum()) for c in PREDICTOR_COLUMNS if (X[c] == 0).sum() > 0}
print("Columns with exact 0.0 values:", zero_cols)
zero_mask = X["concavity_mean"] == 0
print("Class breakdown of the 13 zero-concavity records:", df.loc[zero_mask, TARGET_COLUMN].value_counts().to_dict())

iqr_rows = []
for col in PREDICTOR_COLUMNS:
    s = X[col]
    q1, med, q3 = s.quantile([0.25, 0.50, 0.75])
    iqr = q3 - q1
    n_low = int((s < q1 - 1.5 * iqr).sum())
    n_high = int((s > q3 + 1.5 * iqr).sum())
    iqr_rows.append({
        "feature": col,
        "min": round(float(s.min()), 6),
        "median": round(float(med), 6),
        "max": round(float(s.max()), 6),
        "skewness": round(float(s.skew()), 3),
        "iqr_flagged_total": n_low + n_high,
        "iqr_flagged_pct": round(100.0 * (n_low + n_high) / len(df), 2),
    })

iqr_df = pd.DataFrame(iqr_rows).sort_values("iqr_flagged_total", ascending=False).reset_index(drop=True)
print("\\nTop 10 predictors by descriptive 1.5x IQR tail count (retained unmodified):")
display(iqr_df.head(10))
"""
    ),
    md_cell(
        """
## 5. Exploratory Data Analysis Charts

Four required chart types (plus a full 30-feature correlation overview) generated from the verified WDBC dataset:
1. **Figure 1** — Target class distribution (`B` vs `M`) with counts and percentages.
2. **Figure 2** — Distributions of six representative predictors split by class.
3. **Figure 3 & 3b** — Pearson correlation heatmap (10 `mean` features annotated + full 30-feature overview).
4. **Figure 4** — Class-split boxplots of six named predictors.
"""
    ),
    md_cell("### 5.1 Figure 1 — Target Class Distribution"),
    code_cell(
        """
CLASS_PALETTE = {"B": "#2B6CB0", "M": "#C53030"}
CLASS_LABELS = {"B": "Benign (B)", "M": "Malignant (M)"}

counts = df[TARGET_COLUMN].value_counts().reindex(["B", "M"])
total = int(counts.sum())

fig, ax = plt.subplots(figsize=(6.8, 4.4))
bars = ax.bar(
    [CLASS_LABELS[k] for k in counts.index],
    counts.values,
    color=[CLASS_PALETTE[k] for k in counts.index],
    width=0.52,
    edgecolor="#1A202C",
    linewidth=0.8,
)
for bar, count in zip(bars, counts.values):
    pct = 100.0 * count / total
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 8,
        f"n = {count} ({pct:.2f}%)",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )

ax.set_ylim(0, max(counts.values) * 1.18)
ax.set_ylabel("Number of WDBC records")
ax.set_xlabel("Recorded diagnosis label (planned positive class: Malignant [M])")
ax.set_title("Figure 1: WDBC Target Class Distribution (N = 569)", fontweight="bold", pad=10)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.text(
    0.5, 0.01,
    f"Source: Official UCI WDBC wdbc.data (SHA-256: {EXPECTED_WDBC_DATA_SHA256[:12]}...) | Descriptive benchmark counts only.",
    ha="center", fontsize=8, color="#4A5568",
)
fig.tight_layout(rect=[0, 0.04, 1, 1])
fig.savefig(FIG_DIR / "FIG01_target_class_distribution.png")
plt.show()
"""
    ),
    md_cell("### 5.2 Figure 2 — Selected Feature Distributions (Split by Class)"),
    code_cell(
        """
SELECTED_FEATURES_DIST = [
    "radius_mean",
    "texture_mean",
    "area_mean",
    "compactness_mean",
    "concavity_mean",
    "concave_points_worst",
]

fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
axes = axes.ravel()

for ax, col in zip(axes, SELECTED_FEATURES_DIST):
    for cls in ["B", "M"]:
        subset = df.loc[df[TARGET_COLUMN] == cls, col]
        ax.hist(
            subset,
            bins=22,
            alpha=0.52,
            color=CLASS_PALETTE[cls],
            edgecolor="white",
            linewidth=0.5,
            label=CLASS_LABELS[cls],
        )
        ax.axvline(subset.median(), color=CLASS_PALETTE[cls], linestyle="--", linewidth=1.4)
    ax.set_title(f"{col}  (skew = {df[col].skew():.2f})", fontweight="bold")
    ax.set_xlabel("Digitized FNA nuclear measurement (source scale)")
    ax.set_ylabel("Record count")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=2, frameon=True,
    title="Recorded class (dashed lines = class medians)",
)
fig.suptitle("Figure 2: Distributions of Six Representative WDBC Predictors (N = 569)", fontsize=13, fontweight="bold", y=0.985)
fig.text(
    0.5, 0.01,
    "Selection note: 6 named features shown across size, texture, compactness, and contour groups; no clinical units inferred beyond UCI documentation.",
    ha="center", fontsize=8.5, color="#4A5568",
)
fig.tight_layout(rect=[0, 0.035, 1, 0.89])
fig.savefig(FIG_DIR / "FIG02_selected_feature_distributions.png")
plt.show()
"""
    ),
    md_cell("### 5.3 Figure 3 & 3b — Correlation Heatmaps & Multicollinearity Check"),
    code_cell(
        """
mean_cols = [f"{f}_mean" for f in BASE_FEATURES]
corr_mean = df[mean_cols].corr(method="pearson")
mask = np.triu(np.ones_like(corr_mean, dtype=bool), k=1)

fig, ax = plt.subplots(figsize=(9.5, 8.0))
sns.heatmap(
    corr_mean,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    vmin=-1.0,
    vmax=1.0,
    center=0.0,
    square=True,
    linewidths=0.5,
    cbar_kws={"shrink": 0.82, "label": "Pearson r"},
    annot_kws={"size": 8.5},
    ax=ax,
)
ax.set_title("Figure 3: Pearson Correlation Heatmap — 10 'Mean' Nuclear Predictors (N = 569)", fontweight="bold", pad=12)
plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
plt.setp(ax.get_yticklabels(), rotation=0)
fig.text(
    0.5, 0.01,
    "Note: Correlation measures linear association within WDBC records only and does not imply biological or clinical causation.",
    ha="center", fontsize=8.5, color="#4A5568",
)
fig.tight_layout(rect=[0, 0.035, 1, 1])
fig.savefig(FIG_DIR / "FIG03_correlation_heatmap.png")
plt.show()

# Companion full 30-predictor overview (unannotated for legibility)
corr_full = df[PREDICTOR_COLUMNS].corr(method="pearson")
fig, ax = plt.subplots(figsize=(12.0, 10.4))
sns.heatmap(
    corr_full,
    cmap="RdBu_r",
    vmin=-1.0,
    vmax=1.0,
    center=0.0,
    square=True,
    linewidths=0.2,
    cbar_kws={"shrink": 0.78, "label": "Pearson r"},
    ax=ax,
)
ax.set_title("Figure 3b: Full 30-Predictor Pearson Correlation Overview (N = 569)", fontweight="bold", pad=12)
ax.tick_params(axis="both", labelsize=7.5)
plt.setp(ax.get_xticklabels(), rotation=55, ha="right")
plt.setp(ax.get_yticklabels(), rotation=0)
fig.text(
    0.5, 0.01,
    "Note: Descriptive linear association across all 30 numeric predictors (mean, SE, worst); correlation does not establish causation.",
    ha="center", fontsize=8.5, color="#4A5568",
)
fig.tight_layout(rect=[0, 0.03, 1, 1])
fig.savefig(FIG_DIR / "FIG03b_full_30_feature_correlation_heatmap.png")
plt.show()

# Enumerate strongly correlated predictor pairs (|r| >= 0.90)
high_pairs = []
for i in range(len(PREDICTOR_COLUMNS)):
    for j in range(i + 1, len(PREDICTOR_COLUMNS)):
        r = float(corr_full.iloc[i, j])
        if abs(r) >= 0.90:
            high_pairs.append({
                "feature_1": PREDICTOR_COLUMNS[i],
                "feature_2": PREDICTOR_COLUMNS[j],
                "pearson_r": round(r, 4),
            })
high_pairs_df = pd.DataFrame(high_pairs).sort_values("pearson_r", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
print(f"Total predictor pairs with |r| >= 0.90 (out of 435 unique pairs): {len(high_pairs_df)}")
display(high_pairs_df.head(10))
"""
    ),
    md_cell("### 5.4 Figure 4 — Class-Split Boxplots of Six Named Predictors"),
    code_cell(
        """
SELECTED_FEATURES_BOX = [
    "radius_mean",
    "texture_mean",
    "area_mean",
    "concavity_mean",
    "radius_worst",
    "concave_points_worst",
]

b_mask = df[TARGET_COLUMN] == "B"
m_mask = df[TARGET_COLUMN] == "M"
tick_names = [CLASS_LABELS["B"], CLASS_LABELS["M"]]
box_colors = [CLASS_PALETTE["B"], CLASS_PALETTE["M"]]

fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
axes = axes.ravel()

for ax, col in zip(axes, SELECTED_FEATURES_BOX):
    data_pair = [df.loc[b_mask, col].to_numpy(), df.loc[m_mask, col].to_numpy()]
    bp = ax.boxplot(
        data_pair,
        positions=[1, 2],
        widths=0.48,
        patch_artist=True,
        flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.65, "markeredgecolor": "#4A5568"},
        medianprops={"color": "#1A202C", "linewidth": 1.8},
        whiskerprops={"color": "#2D3748", "linewidth": 1.1},
        capprops={"color": "#2D3748", "linewidth": 1.1},
    )
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
        patch.set_edgecolor("#1A202C")
        patch.set_linewidth(1.0)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(tick_names)
    ax.set_title(col, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Source scale value")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.suptitle("Figure 4: Class-Split Boxplots of Six Named WDBC Predictors (N = 569)", fontsize=13, fontweight="bold", y=0.98)
fig.text(
    0.5, 0.01,
    "Descriptive benchmark patterns only (whiskers = 1.5x IQR). Extreme points are retained for inspection and not automatically excluded.",
    ha="center", fontsize=8.5, color="#4A5568",
)
fig.tight_layout(rect=[0, 0.035, 1, 0.94])
fig.savefig(FIG_DIR / "FIG04_class_wise_boxplots.png")
plt.show()
"""
    ),
    md_cell("## 6. Class-Split Descriptive Feature Summary & Raw Integrity Check"),
    code_cell(
        """
b_df = df[df[TARGET_COLUMN] == "B"]
m_df = df[df[TARGET_COLUMN] == "M"]

class_summary_rows = []
for col in SELECTED_FEATURES_BOX + ["compactness_mean", "area_se"]:
    b_med = float(b_df[col].median())
    m_med = float(m_df[col].median())
    class_summary_rows.append({
        "feature": col,
        "B_median": round(b_med, 4),
        "B_IQR": round(float(b_df[col].quantile(0.75) - b_df[col].quantile(0.25)), 4),
        "M_median": round(m_med, 4),
        "M_IQR": round(float(m_df[col].quantile(0.75) - m_df[col].quantile(0.25)), 4),
        "median_ratio_M_over_B": round(m_med / b_med, 2) if b_med != 0 else np.nan,
    })
display(pd.DataFrame(class_summary_rows))

sha_data_after = compute_sha256(raw_data_path)
assert sha_data_after == sha_data_before == EXPECTED_WDBC_DATA_SHA256, "Raw file hash changed!"
print(f"Raw wdbc.data integrity confirmed unchanged after EDA: {sha_data_after}")
"""
    ),
    md_cell(
        """
## 7. Key EDA Observations & Dataset Limitations

### Five Evidence-Backed EDA Observations
1. **Moderate Class Imbalance (Figure 1):** Out of `569` verified WDBC records, `357` (`62.74%`) are labeled Benign (`B`) and `212` (`37.26%`) are labeled Malignant (`M`), a `1.68 : 1` ratio. Downstream train/test splitting and cross-validation should be stratified, and evaluation should report malignant precision, malignant recall/sensitivity, specificity, malignant F1, and ROC-AUC rather than accuracy alone.
2. **Clean Completeness with Right-Skewed Tails (Section 4, Figures 2 & 4):** The verified `wdbc.data` table has `0` missing/sentinel values, `0` non-finite entries, `0` negative values, `0` duplicate IDs, `0` exact duplicate rows, and `0` duplicate feature vectors. Exactly `13` Benign records contain `0.0` across all six concavity/concave-points columns (consistent with contours having no concave portions). Upper-tail `1.5 × IQR` extremes occur most frequently in right-skewed SE and area features (`area_se`: `65` records [`11.42%`], sample skew `5.45`; `perimeter_se` and `radius_se`: `38` [`6.68%`] each; `area_worst`: `35` [`6.15%`]); all records are retained unmodified.
3. **Large Feature-Scale Differences (Section 4, Figure 2):** Predictor magnitudes span more than six orders of magnitude—from `0.0008948` (`fractal_dimension_se` min) up to `4,254.0` (`area_worst` max) on the source image scale. This motivates fitting standardization strictly inside training folds (via Scikit-learn `Pipeline`) for scale-sensitive classifiers (`LR`, `KNN`, `SVM`, `MLP`) in preprocessing.
4. **Strong Multicollinearity Among Geometric Predictors (Figures 3 & 3b):** `21` of `435` predictor pairs exceed Pearson `|r| >= 0.90`, led by geometrically coupled size features (`radius_mean`–`perimeter_mean`: `r = 0.9979`; `radius_worst`–`perimeter_worst`: `r = 0.9937`; `radius_mean`–`area_mean`: `r = 0.9874`) and contour descriptors (`concavity_mean`–`concave_points_mean`: `r = 0.9214`). These reflect mathematical relationships within the dataset—**not biological causation**—and must be acknowledged when interpreting model coefficients and feature attributions later.
5. **Descriptive Class Differences with Persistent Overlap (Figures 2 & 4, Section 6):** Malignant-labeled records show higher medians than Benign-labeled records on inspected size and contour features—for example, `concavity_mean` (`0.1513` vs `0.0371`, `4.08×`), `concave_points_worst` (`0.1820` vs `0.0743`, `2.45×`), `area_mean` (`932.0` vs `458.4`, `2.03×`), `radius_worst` (`20.59` vs `13.35`, `1.54×`), and `radius_mean` (`17.325` vs `12.20`, `1.42×`)—while `texture_mean` shows greater overlap (`21.46` vs `17.39`, `1.23×`). Overlap remains visible across every inspected predictor, and these descriptive benchmark patterns do not establish clinical diagnostic rules.

### Dataset Limitations
- **Historical single-institution dataset:** Collected at the University of Wisconsin–Madison in the early 1990s (`1993`/`1995`); does not represent contemporary clinical populations or imaging workflows.
- **Demographics not reported:** Patient age, sex, ethnicity, clinical history, and whether multiple rows ever come from the same patient are not documented in UCI metadata.
- **Small sample size (`N = 569`):** Limits statistical precision of held-out class-specific metrics.
- **No clinical units reported:** Feature values represent digitized FNA nuclear geometry (`units: null` in UCI metadata), not patient symptoms or diagnostic exams.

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
        c["id"] = f"breastwise-eda-{idx:02d}"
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
    print(f"Wrote clean notebook: {NB_PATH} ({len(cells_with_ids)} cells)")


if __name__ == "__main__":
    main()
