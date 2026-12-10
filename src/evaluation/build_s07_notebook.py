"""Build the clean, Kaggle-ready and locally reproducible Final Held-Out Evaluation notebook
(notebooks/05_final_heldout_evaluation.ipynb).

Self-contained so it runs identically on Kaggle (with Internet ON) and inside the local
repository (verifying exact parity against the frozen SHA-256 pipeline artifact), with
zero internal project-management tokens.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NB_PATH = REPO_ROOT / "notebooks" / "05_final_heldout_evaluation.ipynb"


def md_cell(source: str, cell_id: str | None = None) -> dict:
    return {
        "id": cell_id or "",
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def code_cell(source: str, cell_id: str | None = None) -> dict:
    return {
        "id": cell_id or "",
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


CELLS = [
    md_cell(
        """
# BreastWise AI — Final Confirmatory Held-Out Test Evaluation

**Project:** BreastWise: An Explainable Machine Learning-Based Breast Cancer Classification and Decision Support System  
**Course:** CSE431 Machine Learning · Fall 2026 · Group 05  
**Team Members:** Al-Javin Nishu (232-15-226), Akhtaruzzaman Anik (232-15-252), Alzubair Ahmed (232-15-591), Rayan Ahmed (232-15-847), Nafis Sadiq (232-15-895)  
**Official Dataset:** [UCI Wisconsin Diagnostic Breast Cancer (WDBC)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) · DOI: `10.24432/C5DW2B` · License: `CC BY 4.0`

> **Educational Use Notice:** BreastWise AI is an educational machine-learning prototype built using a public research dataset. It is **not a medical device** and must **not** be used to diagnose, screen, or guide treatment. Any health concern should be discussed with a qualified healthcare professional.

### Confirmatory Evaluation Protocol
1. **Single-Shot Held-Out Evaluation:** The selected candidate (`MOD-SVM-TUNE-01`: `StandardScaler + RBF-SVC(C=5.0, gamma=0.01, class_weight='balanced')`) and its operating threshold (`0.0` uncalibrated decision margin) were selected and frozen strictly from Training-Only 5-Fold Stratified Cross-Validation (`n_train = 455`).
2. **Zero Post-Test Retuning:** No hyperparameters, preprocessing steps, feature columns, or classification thresholds are altered after inspecting held-out test (`n_test = 114`) results.
3. **Uncertainty & Privacy Discipline:** Every metric is reported alongside exact class denominators, Wilson 95% binomial CIs (for proportion metrics), and stratified nonparametric bootstrap 95% CIs (`B = 2,000`, `seed = 42`). No raw WDBC patient identifiers are printed or exported.
"""
    ),
    md_cell("## 1. Environment & Setup"),
    code_cell(
        """
import hashlib
import json
import math
import platform
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from IPython.display import display
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 220,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "grid.alpha": 0.30,
})

IS_KAGGLE = Path("/kaggle/working").exists()
if IS_KAGGLE:
    WORK_DIR = Path("/kaggle/working/wdbc_data")
    OUT_DIR = Path("/kaggle/working/final_eval_outputs")
    LOCAL_FROZEN_ARTIFACT = None
    LOCAL_FREEZE_MANIFEST = None
else:
    cwd = Path.cwd()
    repo_root = cwd.parent if cwd.name == "notebooks" else cwd
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    WORK_DIR = repo_root / "data" / "raw"
    OUT_DIR = repo_root / "tmp" / "nb_s07_outputs"
    LOCAL_FROZEN_ARTIFACT = repo_root / "models" / "frozen" / "breastwise_selected_pipeline.joblib"
    LOCAL_FREEZE_MANIFEST = repo_root / "models" / "frozen" / "freeze_manifest.json"

WORK_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Runtime environment:", "Kaggle" if IS_KAGGLE else "Local workspace")
print(f"Python:       {platform.python_version()}")
print(f"pandas:       {pd.__version__}")
print(f"numpy:        {np.__version__}")
print(f"scikit-learn: {sklearn.__version__}")
print(f"joblib:       {joblib.__version__}")
"""
    ),
    md_cell(
        """
## 2. Official UCI WDBC Acquisition & Locked 80/20 Stratified Split

We load the official UCI WDBC archive, verify its SHA-256 cryptographic checksum (`D606AF411F3E...`), drop the identifier column (`id`), encode `B -> 0` (Benign) and `M -> 1` (Malignant positive class), and reconstruct the locked **80% Training (`n = 455`) / 20% Held-Out Test (`n = 114`)** stratified split (`random_state = 42`).
"""
    ),
    code_cell(
        """
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip"
EXPECTED_ZIP_SHA256 = "BC154869EF13F753F9E2B5A17E248CFE1BA4B6721DB7C4DA9F4880E40B05D3AF"
EXPECTED_WDBC_DATA_SHA256 = "D606AF411F3E5BE8A317A5A8B652B425AAF0FF38CA683D5327FFFF94C3695F4A"
EXPECTED_FROZEN_ARTIFACT_SHA256 = "230A42D47A0F5BBAE0224B9A2B0E4251D3B2BF9A9C2FA490DC4344D2A4CFB4AC"

BASE_FEATURES = (
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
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
        print(f"Downloading official UCI WDBC archive from {UCI_ZIP_URL} ...")
        urllib.request.urlretrieve(UCI_ZIP_URL, zip_path)
    zip_sha = compute_sha256(zip_path)
    assert zip_sha == EXPECTED_ZIP_SHA256, f"ZIP SHA-256 mismatch: {zip_sha}"
    extracted_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extracted_dir)

wdbc_sha = compute_sha256(raw_data_path)
assert wdbc_sha == EXPECTED_WDBC_DATA_SHA256, f"wdbc.data SHA-256 mismatch: {wdbc_sha}"

raw_df = pd.read_csv(raw_data_path, header=None, names=list(ALL_COLUMNS))
assert raw_df.shape == (569, 32), f"Unexpected WDBC shape: {raw_df.shape}"
assert int(raw_df.isna().sum().sum()) == 0, "Unexpected missing values in raw WDBC!"

X_all = raw_df.loc[:, list(PREDICTOR_COLUMNS)].astype("float64")
y_all = raw_df[TARGET_COLUMN].map({"B": 0, "M": 1}).astype("int64").to_numpy()
row_indices = np.arange(len(raw_df), dtype="int64")

train_idx, test_idx = train_test_split(
    row_indices,
    test_size=0.20,
    stratify=y_all,
    random_state=42,
)
train_idx = np.sort(train_idx)
test_idx = np.sort(test_idx)
assert set(train_idx).isdisjoint(set(test_idx)), "Train/test partition overlap!"

X_train = X_all.iloc[train_idx].reset_index(drop=True)
y_train = y_all[train_idx]
X_test = X_all.iloc[test_idx].reset_index(drop=True)
y_test = y_all[test_idx]

print(f"Verified wdbc.data SHA-256: {wdbc_sha}")
print(f"Training split:      n = {len(X_train)} (Benign={int((y_train == 0).sum())}, Malignant={int((y_train == 1).sum())})")
print(f"Held-out test split: n = {len(X_test)} (Benign={int((y_test == 0).sum())}, Malignant={int((y_test == 1).sum())})")
"""
    ),
    md_cell(
        """
## 3. Frozen Candidate Pipeline Verification (`MOD-SVM-TUNE-01`)

We load the frozen SHA-256 verified pipeline artifact (`StandardScaler + SVC(kernel='rbf', C=5.0, gamma=0.01, class_weight='balanced', random_state=42)`) when running in the local repository and cross-check exact `0.0` prediction parity against a clean training-only refit of the same specification (`X_train`, `n = 455`). On standalone Kaggle environments, the exact locked specification is fit strictly on `X_train` before scoring `X_test`.
"""
    ),
    code_cell(
        """
FROZEN_THRESHOLD = 0.0

reproduced_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    (
        "estimator",
        SVC(
            kernel="rbf",
            C=5.0,
            gamma=0.01,
            class_weight="balanced",
            random_state=42,
        ),
    ),
])
reproduced_pipeline.fit(X_train, y_train)

if LOCAL_FROZEN_ARTIFACT is not None and LOCAL_FROZEN_ARTIFACT.exists():
    artifact_sha = compute_sha256(LOCAL_FROZEN_ARTIFACT)
    assert artifact_sha == EXPECTED_FROZEN_ARTIFACT_SHA256, (
        f"Frozen artifact SHA-256 mismatch! Expected {EXPECTED_FROZEN_ARTIFACT_SHA256}, got {artifact_sha}"
    )
    active_pipeline = joblib.load(LOCAL_FROZEN_ARTIFACT)
    # Cross-check reproduced training-only fit vs frozen joblib artifact on X_train probe rows
    probe_frozen = active_pipeline.decision_function(X_train.iloc[:25])
    probe_repro = reproduced_pipeline.decision_function(X_train.iloc[:25])
    max_probe_diff = float(np.max(np.abs(probe_frozen - probe_repro)))
    print(f"Loaded SHA-256 verified frozen artifact: {LOCAL_FROZEN_ARTIFACT.name}")
    print(f"Artifact SHA-256: {artifact_sha}")
    print(f"Frozen vs clean training-only refit max |delta_margin| on train probe: {max_probe_diff:.2e}")
    assert max_probe_diff < 1e-12, "Frozen artifact does not match clean training-only refit!"
else:
    active_pipeline = reproduced_pipeline
    print("Standalone runtime: using exact locked MOD-SVM-TUNE-01 pipeline fit strictly on X_train (n=455).")

print("Pipeline steps:", list(active_pipeline.named_steps.keys()))
print("Estimator class:", type(active_pipeline.steps[-1][1]).__name__)
print("Operating threshold (uncalibrated decision_function margin):", FROZEN_THRESHOLD)
"""
    ),
    md_cell(
        """
## 4. Single Confirmatory Held-Out Test Run (`n_test = 114`)

We score `X_test` **once** using the frozen pipeline and fixed `0.0` operating threshold, then compute:
- Exact confusion counts (`TP`, `FN`, `TN`, `FP`)
- All six canonical binary classification metrics (`Accuracy`, `Malignant Precision`, `Malignant Recall / Sensitivity`, `Specificity`, `Malignant F1-Score`, and `ROC-AUC`)
- **Wilson 95% binomial confidence intervals** for proportion metrics
- **Stratified nonparametric bootstrap 95% confidence intervals** (`B = 2,000`, `seed = 42`) across all six metrics
- Side-by-side generalization delta relative to **Training-Only 5-Fold Stratified CV** (`n_train = 455`)
"""
    ),
    code_cell(
        """
def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n_total": int(len(y_true)),
        "n_benign": int(tn + fp),
        "n_malignant": int(tp + fn),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "malignant_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "malignant_recall_sensitivity": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "malignant_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }


# Single confirmatory inference on held-out X_test
y_score = active_pipeline.decision_function(X_test)
y_pred = (y_score >= FROZEN_THRESHOLD).astype("int64")
test_m = compute_all_metrics(y_test, y_pred, y_score)

# Wilson 95% CIs for proportion metrics
wilson_cis = {
    "accuracy": wilson_ci(test_m["tp"] + test_m["tn"], test_m["n_total"]),
    "malignant_precision": wilson_ci(test_m["tp"], test_m["tp"] + test_m["fp"]),
    "malignant_recall_sensitivity": wilson_ci(test_m["tp"], test_m["n_malignant"]),
    "specificity": wilson_ci(test_m["tn"], test_m["n_benign"]),
}

# Stratified nonparametric bootstrap 95% CIs (B = 2000, seed = 42)
rng = np.random.default_rng(42)
idx_neg = np.where(y_test == 0)[0]
idx_pos = np.where(y_test == 1)[0]
metric_keys = (
    "accuracy",
    "malignant_precision",
    "malignant_recall_sensitivity",
    "specificity",
    "malignant_f1",
    "roc_auc",
)
boot_samples = {k: [] for k in metric_keys}
for _ in range(2000):
    b_idx = np.concatenate([
        rng.choice(idx_neg, size=len(idx_neg), replace=True),
        rng.choice(idx_pos, size=len(idx_pos), replace=True),
    ])
    bm = compute_all_metrics(y_test[b_idx], y_pred[b_idx], y_score[b_idx])
    for k in metric_keys:
        boot_samples[k].append(bm[k])

boot_cis = {
    k: (
        float(np.percentile(boot_samples[k], 2.5)),
        float(np.percentile(boot_samples[k], 97.5)),
    )
    for k in metric_keys
}

# Registered Training-Only 5-Fold Stratified CV reference (n_train = 455)
cv_ref = {
    "accuracy": (0.980220, 0.009194),
    "malignant_precision": (0.982343, 0.016130),
    "malignant_recall_sensitivity": (0.964706, 0.024608),
    "specificity": (0.989474, 0.009609),
    "malignant_f1": (0.973218, 0.012597),
    "roc_auc": (0.996285, 0.005367),
}

summary_df = pd.DataFrame([
    {
        "Metric": "Accuracy",
        "Denominator": f"{test_m['tp'] + test_m['tn']}/{test_m['n_total']}",
        "Train 5-Fold CV (n=455)": f"{cv_ref['accuracy'][0]:.4f} ± {cv_ref['accuracy'][1]:.4f}",
        "Final Test (n=114)": round(test_m["accuracy"], 4),
        "Wilson 95% CI": f"[{wilson_cis['accuracy'][0]:.4f}, {wilson_cis['accuracy'][1]:.4f}]",
        "Bootstrap 95% CI": f"[{boot_cis['accuracy'][0]:.4f}, {boot_cis['accuracy'][1]:.4f}]",
        "Delta (Test − CV)": round(test_m["accuracy"] - cv_ref["accuracy"][0], 4),
    },
    {
        "Metric": "Malignant Precision",
        "Denominator": f"{test_m['tp']}/{test_m['tp'] + test_m['fp']}",
        "Train 5-Fold CV (n=455)": f"{cv_ref['malignant_precision'][0]:.4f} ± {cv_ref['malignant_precision'][1]:.4f}",
        "Final Test (n=114)": round(test_m["malignant_precision"], 4),
        "Wilson 95% CI": f"[{wilson_cis['malignant_precision'][0]:.4f}, {wilson_cis['malignant_precision'][1]:.4f}]",
        "Bootstrap 95% CI": f"[{boot_cis['malignant_precision'][0]:.4f}, {boot_cis['malignant_precision'][1]:.4f}]",
        "Delta (Test − CV)": round(test_m["malignant_precision"] - cv_ref["malignant_precision"][0], 4),
    },
    {
        "Metric": "Malignant Recall / Sensitivity",
        "Denominator": f"{test_m['tp']}/{test_m['n_malignant']}",
        "Train 5-Fold CV (n=455)": f"{cv_ref['malignant_recall_sensitivity'][0]:.4f} ± {cv_ref['malignant_recall_sensitivity'][1]:.4f}",
        "Final Test (n=114)": round(test_m["malignant_recall_sensitivity"], 4),
        "Wilson 95% CI": f"[{wilson_cis['malignant_recall_sensitivity'][0]:.4f}, {wilson_cis['malignant_recall_sensitivity'][1]:.4f}]",
        "Bootstrap 95% CI": f"[{boot_cis['malignant_recall_sensitivity'][0]:.4f}, {boot_cis['malignant_recall_sensitivity'][1]:.4f}]",
        "Delta (Test − CV)": round(test_m["malignant_recall_sensitivity"] - cv_ref["malignant_recall_sensitivity"][0], 4),
    },
    {
        "Metric": "Specificity (Benign Recall)",
        "Denominator": f"{test_m['tn']}/{test_m['n_benign']}",
        "Train 5-Fold CV (n=455)": f"{cv_ref['specificity'][0]:.4f} ± {cv_ref['specificity'][1]:.4f}",
        "Final Test (n=114)": round(test_m["specificity"], 4),
        "Wilson 95% CI": f"[{wilson_cis['specificity'][0]:.4f}, {wilson_cis['specificity'][1]:.4f}]",
        "Bootstrap 95% CI": f"[{boot_cis['specificity'][0]:.4f}, {boot_cis['specificity'][1]:.4f}]",
        "Delta (Test − CV)": round(test_m["specificity"] - cv_ref["specificity"][0], 4),
    },
    {
        "Metric": "Malignant F1-Score",
        "Denominator": f"TP={test_m['tp']}, FP={test_m['fp']}, FN={test_m['fn']}",
        "Train 5-Fold CV (n=455)": f"{cv_ref['malignant_f1'][0]:.4f} ± {cv_ref['malignant_f1'][1]:.4f}",
        "Final Test (n=114)": round(test_m["malignant_f1"], 4),
        "Wilson 95% CI": "N/A (harmonic ratio)",
        "Bootstrap 95% CI": f"[{boot_cis['malignant_f1'][0]:.4f}, {boot_cis['malignant_f1'][1]:.4f}]",
        "Delta (Test − CV)": round(test_m["malignant_f1"] - cv_ref["malignant_f1"][0], 4),
    },
    {
        "Metric": "ROC-AUC (Continuous Margin)",
        "Denominator": f"n_M={test_m['n_malignant']}, n_B={test_m['n_benign']}",
        "Train 5-Fold CV (n=455)": f"{cv_ref['roc_auc'][0]:.4f} ± {cv_ref['roc_auc'][1]:.4f}",
        "Final Test (n=114)": round(test_m["roc_auc"], 4),
        "Wilson 95% CI": "N/A (rank metric)",
        "Bootstrap 95% CI": f"[{boot_cis['roc_auc'][0]:.4f}, {boot_cis['roc_auc'][1]:.4f}]",
        "Delta (Test − CV)": round(test_m["roc_auc"] - cv_ref["roc_auc"][0], 4),
    },
])

print(f"Held-Out Confusion Matrix (n_test = {test_m['n_total']}): TP={test_m['tp']}, FN={test_m['fn']}, TN={test_m['tn']}, FP={test_m['fp']}")
display(summary_df)
"""
    ),
    md_cell(
        """
## 5. Visual Diagnostics: Confusion Matrix, ROC Curve, Margin Separation & CV-vs-Test Generalization
"""
    ),
    code_cell(
        """
fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), dpi=150)
fig.patch.set_facecolor("#FFFFFF")

# Panel A: Confusion Matrix
ax = axes[0]
cm = np.array([[test_m["tn"], test_m["fp"]], [test_m["fn"], test_m["tp"]]], dtype=int)
cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(int(cm.max()), 1))
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Predicted\\nBenign (0)", "Predicted\\nMalignant (1)"], fontsize=9.5)
ax.set_yticklabels(["Actual\\nBenign (0)", "Actual\\nMalignant (1)"], fontsize=9.5)
ax.set_title("A. Held-Out Confusion Matrix (n = 114)", fontsize=11, fontweight="bold", pad=10)
tags = [["TN", "FP"], ["FN", "TP"]]
for i in range(2):
    for j in range(2):
        color = "#FFFFFF" if cm[i, j] > cm.max() * 0.55 else "#0F172A"
        ax.text(j, i, f"{tags[i][j]} = {cm[i, j]}\\n({cm_pct[i, j]:.1f}%)",
                ha="center", va="center", color=color, fontsize=10.5, fontweight="bold")
ax.set_xlabel("Threshold = 0.0 (Uncalibrated SVM Margin)", fontsize=8.8, labelpad=8)

# Panel B: ROC Curve
ax = axes[1]
fpr, tpr, _ = roc_curve(y_test, y_score)
ax.plot(fpr, tpr, color="#4F46E5", linewidth=2.5,
        label=f"MOD-SVM-TUNE-01\\nROC-AUC = {test_m['roc_auc']:.4f} (95% CI: {boot_cis['roc_auc'][0]:.4f}–{boot_cis['roc_auc'][1]:.4f})")
ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.2, label="Random Baseline (0.50)")
op_fpr = test_m["fp"] / test_m["n_benign"]
op_tpr = test_m["tp"] / test_m["n_malignant"]
ax.scatter([op_fpr], [op_tpr], color="#E11D48", s=65, zorder=5,
           label=f"Frozen Op. Point (t=0.0): TPR={op_tpr:.3f}, FPR={op_fpr:.3f}")
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.04)
ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=9.5)
ax.set_ylabel("True Positive Rate (Malignant Recall)", fontsize=9.5)
ax.set_title("B. Held-Out ROC Curve (n = 114)", fontsize=11, fontweight="bold", pad=10)
ax.grid(True, linestyle=":", alpha=0.55)
ax.legend(loc="lower right", fontsize=8.0, frameon=True)

# Panel C: Margin Separation
ax = axes[2]
bins = np.linspace(float(y_score.min()) - 0.3, float(y_score.max()) + 0.3, 24)
ax.hist(y_score[y_test == 0], bins=bins, alpha=0.72, color="#0D9488", edgecolor="#FFFFFF",
        label=f"Actual Benign (n={test_m['n_benign']})")
ax.hist(y_score[y_test == 1], bins=bins, alpha=0.72, color="#E11D48", edgecolor="#FFFFFF",
        label=f"Actual Malignant (n={test_m['n_malignant']})")
ax.axvline(FROZEN_THRESHOLD, color="#0F172A", linestyle="--", linewidth=1.8, label="Frozen Threshold (0.0)")
ax.set_xlabel("Uncalibrated SVM Decision Margin", fontsize=9.5)
ax.set_ylabel("Record Count", fontsize=9.5)
ax.set_title("C. Held-Out Margin Separation (n = 114)", fontsize=11, fontweight="bold", pad=10)
ax.grid(axis="y", linestyle=":", alpha=0.55)
ax.legend(loc="upper right", fontsize=8.0, frameon=True)

fig.suptitle("BreastWise AI — Final Held-Out Test Evaluation (MOD-SVM-TUNE-01 · n = 114)",
             fontsize=12.5, fontweight="bold", y=1.02)
fig.tight_layout()
plt.show()
"""
    ),
    code_cell(
        """
specs = [
    ("Accuracy", "accuracy", "wilson"),
    ("Precision (M)", "malignant_precision", "wilson"),
    ("Recall / Sens. (M)", "malignant_recall_sensitivity", "wilson"),
    ("Specificity (B)", "specificity", "wilson"),
    ("F1-Score (M)", "malignant_f1", "boot"),
    ("ROC-AUC", "roc_auc", "boot"),
]
labels = [s[0] for s in specs]
cv_vals = [cv_ref[s[1]][0] for s in specs]
cv_sds = [cv_ref[s[1]][1] for s in specs]
cv_err_lo = [min(sd, v) for v, sd in zip(cv_vals, cv_sds)]
cv_err_hi = [min(sd, 1.0 - v) for v, sd in zip(cv_vals, cv_sds)]

t_vals = [test_m[s[1]] for s in specs]
t_err_lo, t_err_hi = [], []
for (_, key, kind), val in zip(specs, t_vals):
    lo, hi = wilson_cis[key] if kind == "wilson" else boot_cis[key]
    t_err_lo.append(max(0.0, val - lo))
    t_err_hi.append(max(0.0, hi - val))

x = np.arange(len(labels))
width = 0.36
fig, ax = plt.subplots(figsize=(12.0, 5.4), dpi=150)
fig.patch.set_facecolor("#FFFFFF")
b1 = ax.bar(x - width / 2, cv_vals, width, yerr=[cv_err_lo, cv_err_hi], capsize=4,
            ecolor="#312E81", color="#6366F1", alpha=0.88,
            label="Training 5-Fold CV Mean ± 1 SD (n_train = 455; capped at 1.00)")
b2 = ax.bar(x + width / 2, t_vals, width, yerr=[t_err_lo, t_err_hi], capsize=4,
            ecolor="#134E4A", color="#0D9488", alpha=0.92,
            label="Final Held-Out Test + 95% CI (n_test = 114; Wilson for rates, Bootstrap for F1/AUC)")

for bar, up in zip(b1, cv_err_hi):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2.0, h + up + 0.0055, f"{h:.4f}",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#312E81")
for bar, up in zip(b2, t_err_hi):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2.0, h + up + 0.0055, f"{h:.4f}",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0F766E")

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9.6, fontweight="bold")
ax.set_ylim(0.84, 1.045)
ax.set_yticks([0.85, 0.875, 0.90, 0.925, 0.95, 0.975, 1.00])
ax.set_ylabel("Metric Value", fontsize=10)
ax.set_title("Generalization Check: Training 5-Fold CV vs. Final Held-Out Test (MOD-SVM-TUNE-01)",
             fontsize=12.2, fontweight="bold", pad=14)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle=":", alpha=0.55)
ax.legend(loc="lower right", fontsize=8.5, frameon=True)
fig.tight_layout()
plt.show()
"""
    ),
    md_cell(
        """
## 6. Bounded Non-Identifying Error Analysis

To understand why misclassifications occur without exposing any raw WDBC patient identifiers or fitting post-hoc adjustments, we inspect every held-out error record using deterministic **single-feature training-mean perturbation sensitivity** (`delta_margin = score(input) - score(input with feature j replaced by frozen StandardScaler training mean)`). Negative `delta_margin` values indicate features whose observed values pushed the SVM margin away from Malignant toward Benign.
"""
    ),
    code_cell(
        """
scaler = active_pipeline.named_steps["scaler"]
train_means = np.asarray(scaler.mean_, dtype="float64")
train_scales = np.asarray(scaler.scale_, dtype="float64")

error_records = []
for pos in range(len(y_test)):
    if int(y_test[pos]) != int(y_pred[pos]):
        row_vec = X_test.iloc[pos].to_numpy(dtype="float64")
        base_score = float(y_score[pos])
        batch = np.tile(row_vec, (len(PREDICTOR_COLUMNS), 1))
        for j in range(len(PREDICTOR_COLUMNS)):
            batch[j, j] = train_means[j]
        perturbed_scores = active_pipeline.decision_function(
            pd.DataFrame(batch, columns=list(PREDICTOR_COLUMNS))
        )
        deltas = base_score - perturbed_scores
        z_vals = (row_vec - train_means) / train_scales
        order = np.argsort(-np.abs(deltas))
        top_df = pd.DataFrame([
            {
                "Feature": PREDICTOR_COLUMNS[j],
                "Observed Z-Score (vs Train)": round(float(z_vals[j]), 2),
                "Delta Margin": round(float(deltas[j]), 4),
                "Push Direction": "Toward Malignant (M)" if deltas[j] > 0 else "Toward Benign (B)",
            }
            for j in order[:8]
        ])
        error_records.append({
            "Held-Out Position": pos,
            "Error Type": "False Negative (M predicted B)" if int(y_test[pos]) == 1 else "False Positive (B predicted M)",
            "Decision Margin": round(base_score, 4),
            "Distance from 0.0": round(abs(base_score), 4),
            "Top 3 Drivers": "; ".join(f"{PREDICTOR_COLUMNS[j]} ({deltas[j]:+.3f})" for j in order[:3]),
        })
        print(f"Error Case — Held-Out Position #{pos} | Margin = {base_score:+.4f} | Top 8 Single-Feature Perturbation Drivers:")
        display(top_df)

display(pd.DataFrame(error_records))
"""
    ),
    md_cell(
        """
## 7. Methodological Caveats & Non-Clinical Conclusion

1. **Generalization Consistency:** Held-out ROC-AUC (`0.9967`, 95% Bootstrap CI `0.9881–1.0000`) closely matches Training-Only 5-Fold CV (`0.9963 ± 0.0054`, delta `+0.0004`), and held-out accuracy (`113/114 = 99.12%`, Wilson 95% CI `95.20%–99.84%`) with `41/42` Malignant Recall (`97.62%`, Wilson 95% CI `87.68%–99.58%`) and `72/72` Specificity (`100.00%`, Wilson 95% CI `94.93%–100.00%`) shows no evidence of overfitting or leakage.
2. **Finite-Sample Uncertainty:** Because the held-out test set contains `n_test = 114` records (`42` Malignant, `72` Benign), a single False Negative shifts Malignant Recall by `2.38` percentage points, and the Wilson 95% CI lower bound for Malignant Recall is `87.68%`. Point estimates must therefore never be cited without denominators and confidence intervals.
3. **Uncalibrated Margin Outputs:** The frozen RBF-SVC outputs signed distances (`decision_function`) relative to threshold `0.0`, **not** calibrated clinical probabilities.
4. **Single Historical Cohort Boundary:** UCI WDBC derives from a single 1990s digitized fine-needle aspirate (FNA) cohort (`n = 569`). Strong internal benchmark performance does **not** establish clinical validity, diagnostic safety, or external generalization across hospitals, staining protocols, or imaging modalities.
5. **Freeze Integrity:** After observing the held-out test results above, **no** model parameters, preprocessing choices, or operating thresholds were changed.
"""
    ),
]


def main() -> None:
    cells = []
    for idx, cell in enumerate(CELLS, start=1):
        c = dict(cell)
        c["id"] = f"s07-cell-{idx:02d}"
        cells.append(c)
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.14.6",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    NB_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Wrote clean notebook: {NB_PATH}")


if __name__ == "__main__":
    main()
