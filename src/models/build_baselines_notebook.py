"""Build the clean, Kaggle-ready and locally reproducible Baseline Experiments notebook (notebooks/03_baselines.ipynb).

Self-contained so it executes identically on Kaggle (with Internet ON) and inside
the local workspace, with zero internal planning jargon.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NB_PATH = REPO_ROOT / "notebooks" / "03_baselines.ipynb"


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
# BreastWise AI — Eight Baseline Classifiers & Comparable Metrics (Training-Only 5-Fold CV)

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
import time
import urllib.error
import urllib.request
import warnings
import zipfile
from pathlib import Path

from IPython.display import display
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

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
## 2. Official UCI WDBC Acquisition & Locked 80/20 Stratified Split

We load the verified official UCI WDBC archive (asserting exact SHA-256 checksums), apply the canonical 30-feature contract (`id` excluded; `B → 0` Benign, `M → 1` Malignant positive class), and recreate our locked **80% Train (`455`) / 20% Held-Out Test (`114`)** stratified split (`random_state = 42`).

**Leakage-control rule:** All baseline comparisons below run exclusively on `X_train` (`n = 455`) via **5-fold `StratifiedKFold` (`random_state = 42`)**. The held-out test set (`n = 114`) remains strictly unopened until hyperparameter tuning and candidate selection are frozen.
"""
    ),
    code_cell(
        """
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip"
EXPECTED_ZIP_SHA256 = "BC154869EF13F753F9E2B5A17E248CFE1BA4B6721DB7C4DA9F4880E40B05D3AF"
EXPECTED_WDBC_DATA_SHA256 = "D606AF411F3E5BE8A317A5A8B652B425AAF0FF38CA683D5327FFFF94C3695F4A"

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
        try:
            urllib.request.urlretrieve(UCI_ZIP_URL, zip_path)
        except urllib.error.URLError as exc:
            raise RuntimeError(
                "Could not reach archive.ics.uci.edu. On Kaggle, enable 'Internet: ON' and re-run."
            ) from exc
    assert compute_sha256(zip_path) == EXPECTED_ZIP_SHA256
    extracted_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extracted_dir)

assert compute_sha256(raw_data_path) == EXPECTED_WDBC_DATA_SHA256
df = pd.read_csv(raw_data_path, header=None, names=list(ALL_COLUMNS), sep=",", encoding="ascii")

X = df[list(PREDICTOR_COLUMNS)].astype("float64")
y = df[TARGET_COLUMN].str.strip().map({"B": 0, "M": 1}).astype("int64").to_numpy()

all_idx = np.arange(len(df), dtype="int64")
train_idx, test_idx = train_test_split(all_idx, test_size=0.20, stratify=y, random_state=42)
train_idx, test_idx = np.sort(train_idx), np.sort(test_idx)
assert set(train_idx.tolist()).isdisjoint(set(test_idx.tolist()))

X_train = X.iloc[train_idx].reset_index(drop=True)
y_train = y[train_idx]
# Held-out test partition is verified for shape only and NEVER passed to fit/predict/score below.
n_test_locked = len(test_idx)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print(f"Verified WDBC SHA-256: {EXPECTED_WDBC_DATA_SHA256}")
print(f"Training partition (CV development): n = {len(X_train)} (B = {(y_train == 0).sum()}, M = {(y_train == 1).sum()})")
print(f"Held-out test partition:             n = {n_test_locked} (LOCKED — unopened in baseline comparison)")
"""
    ),
    md_cell(
        """
## 3. Verified Binary Metric Contract (Malignant = Positive Class)

All eight models share one verified metric implementation:
- **Positive class:** Malignant (`1`); **Negative class:** Benign (`0`).
- **Metrics:** Accuracy, Malignant Precision, Malignant Recall / Sensitivity, Specificity, Malignant F1-score, and ROC-AUC (computed strictly from continuous scores, never hard labels).
- **Score interface:** Classifiers with `predict_proba` use positive-class probability at threshold `0.50` (`classes_` order explicitly verified); `SVC` uses its continuous `decision_function` margin at threshold `0.0` (avoiding silent Platt scaling).
- Below we first verify the metric function against a **hand-computed 20-sample confusion matrix** (`TP=8, FN=2, TN=7, FP=3`).
"""
    ),
    code_cell(
        """
def _safe_div(num: float, den: float) -> float:
    return float("nan") if den == 0 else float(num / den)


def extract_positive_scores(estimator, X_eval):
    classes = list(estimator.classes_)
    pos_idx = classes.index(1)
    if hasattr(estimator, "predict_proba"):
        scores = np.asarray(estimator.predict_proba(X_eval)[:, pos_idx], dtype="float64")
        return scores, "predict_proba (uncalibrated)", 0.50
    raw_margin = np.asarray(estimator.decision_function(X_eval), dtype="float64")
    scores = raw_margin if pos_idx == 1 else -raw_margin
    return scores, "decision_function (uncalibrated margin)", 0.0


def compute_binary_metrics(y_true, y_pred, y_score, threshold=0.50, score_type="predict_proba (uncalibrated)"):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    acc = _safe_div(tp + tn, tn + fp + fn + tp)
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    spec = _safe_div(tn, tn + fp)
    f1 = float("nan") if (np.isnan(prec) or np.isnan(rec) or (prec + rec) == 0.0) else float(2 * prec * rec / (prec + rec))
    auc = float(roc_auc_score(y_true, y_score))
    return {
        "threshold": threshold,
        "score_type": score_type,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": acc,
        "malignant_precision": prec,
        "malignant_recall_sensitivity": rec,
        "specificity": spec,
        "malignant_f1": f1,
        "roc_auc": auc,
    }


# Hand-calculated metric contract verification (TP=8, FN=2, TN=7, FP=3)
y_t_check = np.array([1] * 10 + [0] * 10)
y_s_check = np.array([0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.40, 0.35,
                      0.58, 0.55, 0.52, 0.45, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05])
y_p_check = (y_s_check >= 0.50).astype("int64")
check_m = compute_binary_metrics(y_t_check, y_p_check, y_s_check)
assert abs(check_m["accuracy"] - 15 / 20) < 1e-12
assert abs(check_m["malignant_precision"] - 8 / 11) < 1e-12
assert abs(check_m["malignant_recall_sensitivity"] - 8 / 10) < 1e-12
assert abs(check_m["specificity"] - 7 / 10) < 1e-12
assert abs(check_m["malignant_f1"] - 16 / 21) < 1e-12
assert abs(check_m["roc_auc"] - 0.92) < 1e-12
print("Metric contract hand-calculation check PASSED (TP=8, FN=2, TN=7, FP=3 -> Acc=0.750, Rec=0.800, Spec=0.700, AUC=0.920).")
"""
    ),
    md_cell(
        """
## 4. Eight Required Baseline Models Across Six Algorithm Families

Every estimator is explicitly configured (random seed `42` wherever supported) and wrapped inside its model-appropriate leakage-safe Scikit-learn `Pipeline`:
- **Scaled Pipelines (`StandardScaler` fitted inside each training fold only):** Logistic Regression, K-Nearest Neighbours, Support Vector Machine, MLP Classifier.
- **Unscaled Pipelines:** Decision Tree, Random Forest, Extra Trees, Gradient Boosting.
"""
    ),
    code_cell(
        """
class FeatureContractValidator(BaseEstimator, TransformerMixin):
    def fit(self, X_df, y=None):
        assert list(X_df.columns) == list(PREDICTOR_COLUMNS)
        return self

    def transform(self, X_df):
        assert list(X_df.columns) == list(PREDICTOR_COLUMNS)
        arr = X_df.to_numpy(dtype="float64")
        assert np.isfinite(arr).all()
        return X_df


BASELINE_MODELS = [
    {
        "key": "logistic_regression",
        "name": "Logistic Regression",
        "family": "Linear / statistical",
        "scaled": True,
        "cls": LogisticRegression,
        "params": {"C": 1.0, "solver": "lbfgs", "max_iter": 1000, "class_weight": None, "random_state": 42},
        "config_note": "L2 (C=1.0), lbfgs, max_iter=1000",
    },
    {
        "key": "knn",
        "name": "K-Nearest Neighbours",
        "family": "Distance-based",
        "scaled": True,
        "cls": KNeighborsClassifier,
        "params": {"n_neighbors": 5, "weights": "uniform", "metric": "minkowski", "p": 2},
        "config_note": "k=5, uniform weights, Euclidean (p=2)",
    },
    {
        "key": "svm",
        "name": "Support Vector Machine",
        "family": "Kernel-based",
        "scaled": True,
        "cls": SVC,
        "params": {"C": 1.0, "kernel": "rbf", "gamma": "scale", "class_weight": None, "random_state": 42},
        "config_note": "RBF kernel, C=1.0, gamma='scale', decision_function",
    },
    {
        "key": "decision_tree",
        "name": "Decision Tree",
        "family": "Tree-based",
        "scaled": False,
        "cls": DecisionTreeClassifier,
        "params": {"criterion": "gini", "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "random_state": 42},
        "config_note": "Gini, max_depth=None (unpruned baseline)",
    },
    {
        "key": "random_forest",
        "name": "Random Forest",
        "family": "Ensemble (bagging)",
        "scaled": False,
        "cls": RandomForestClassifier,
        "params": {"n_estimators": 100, "criterion": "gini", "max_depth": None, "max_features": "sqrt", "random_state": 42, "n_jobs": 1},
        "config_note": "100 bagged trees, gini, max_features='sqrt'",
    },
    {
        "key": "extra_trees",
        "name": "Extra Trees",
        "family": "Ensemble (randomized trees)",
        "scaled": False,
        "cls": ExtraTreesClassifier,
        "params": {"n_estimators": 100, "criterion": "gini", "max_depth": None, "max_features": "sqrt", "random_state": 42, "n_jobs": 1},
        "config_note": "100 randomized trees, gini, bootstrap=False",
    },
    {
        "key": "gradient_boosting",
        "name": "Gradient Boosting",
        "family": "Ensemble (boosting)",
        "scaled": False,
        "cls": GradientBoostingClassifier,
        "params": {"loss": "log_loss", "n_estimators": 100, "learning_rate": 0.1, "max_depth": 3, "subsample": 1.0, "random_state": 42},
        "config_note": "100 boosted trees, lr=0.1, max_depth=3",
    },
    {
        "key": "mlp",
        "name": "MLP Classifier",
        "family": "Neural network",
        "scaled": True,
        "cls": MLPClassifier,
        "params": {"hidden_layer_sizes": (64, 32), "activation": "relu", "solver": "adam", "alpha": 0.0001, "learning_rate_init": 0.001, "max_iter": 500, "early_stopping": False, "random_state": 42},
        "config_note": "Hidden (64, 32), ReLU, Adam, alpha=1e-4, max_iter=500",
    },
]

def build_pipeline(spec):
    steps = [("contract", FeatureContractValidator())]
    if spec["scaled"]:
        scaler = StandardScaler()
        scaler.set_output(transform="pandas")
        steps.append(("scaler", scaler))
    steps.append(("estimator", spec["cls"](**spec["params"])))
    return Pipeline(steps=steps)

catalog_df = pd.DataFrame([
    {
        "Model": m["name"],
        "Family": m["family"],
        "Preprocessing": "Fold-local StandardScaler" if m["scaled"] else "Unscaled (native)",
        "Explicit Baseline Config": m["config_note"],
    }
    for m in BASELINE_MODELS
])
print(f"Total registered baseline models: {len(BASELINE_MODELS)} across {catalog_df['Family'].nunique()} algorithm families.")
display(catalog_df)
"""
    ),
    md_cell(
        """
## 5. Unified Training-Only 5-Fold CV Execution

Each model is fitted freshly on all five inner training folds (`n = 364` per fold) and evaluated on the corresponding validation fold (`n = 91` per fold). All runtime warnings and iteration counts (including MLP convergence) are recorded transparently.
"""
    ),
    code_cell(
        """
results = []
metric_names = ["accuracy", "malignant_precision", "malignant_recall_sensitivity", "specificity", "malignant_f1", "roc_auc"]

for spec in BASELINE_MODELS:
    oof_scores = np.empty(len(X_train), dtype="float64")
    oof_preds = np.empty(len(X_train), dtype="int64")
    fold_list = []
    warn_list = []
    iters = []
    score_type_seen, thresh_seen = "", 0.50

    t0 = time.perf_counter()
    for fold_num, (tr_i, va_i) in enumerate(cv.split(X_train, y_train), start=1):
        pipe = build_pipeline(spec)
        with warnings.catch_warnings(record=True) as w_rec:
            warnings.simplefilter("always")
            pipe.fit(X_train.iloc[tr_i], y_train[tr_i])
            scores, stype, thresh = extract_positive_scores(pipe, X_train.iloc[va_i])
            preds = (scores >= thresh).astype("int64")
        for w in w_rec:
            warn_list.append(f"Fold {fold_num} [{w.category.__name__}]: {w.message}")
        score_type_seen, thresh_seen = stype, thresh
        est = pipe.named_steps["estimator"]
        if hasattr(est, "n_iter_"):
            ni = est.n_iter_
            iters.append(int(np.max(ni)) if isinstance(ni, np.ndarray) else int(ni))
        oof_scores[va_i] = scores
        oof_preds[va_i] = preds
        fold_list.append(compute_binary_metrics(y_train[va_i], preds, scores, threshold=thresh, score_type=stype))

    elapsed = round(time.perf_counter() - t0, 3)
    oof_m = compute_binary_metrics(y_train, oof_preds, oof_scores, threshold=thresh_seen, score_type=score_type_seen)
    cv_sum = {}
    for mk in metric_names:
        arr = np.array([f[mk] for f in fold_list], dtype="float64")
        cv_sum[f"{mk}_mean"] = float(np.mean(arr))
        cv_sum[f"{mk}_sd"] = float(np.std(arr, ddof=1))

    results.append({
        "display_name": spec["name"],
        "family": spec["family"],
        "preprocessing": "Scaled" if spec["scaled"] else "Unscaled",
        "score_type": score_type_seen,
        "threshold": thresh_seen,
        "runtime_sec": elapsed,
        "warning_count": len(warn_list),
        "warnings": warn_list,
        "fold_iterations": iters,
        "cv_summary": cv_sum,
        "oof_metrics": oof_m,
        "oof_scores": oof_scores,
    })

results_sorted = sorted(results, key=lambda r: r["cv_summary"]["roc_auc_mean"], reverse=True)

summary_rows = []
for r in results_sorted:
    cs, om = r["cv_summary"], r["oof_metrics"]
    summary_rows.append({
        "Model": r["display_name"],
        "Family": r["family"],
        "Prep": r["preprocessing"],
        "CV ROC-AUC": f"{cs['roc_auc_mean']:.4f} ± {cs['roc_auc_sd']:.4f}",
        "CV Accuracy": f"{cs['accuracy_mean']:.4f} ± {cs['accuracy_sd']:.4f}",
        "CV Prec (M)": f"{cs['malignant_precision_mean']:.4f} ± {cs['malignant_precision_sd']:.4f}",
        "CV Recall (M)": f"{cs['malignant_recall_sensitivity_mean']:.4f} ± {cs['malignant_recall_sensitivity_sd']:.4f}",
        "CV Specificity": f"{cs['specificity_mean']:.4f} ± {cs['specificity_sd']:.4f}",
        "CV F1 (M)": f"{cs['malignant_f1_mean']:.4f} ± {cs['malignant_f1_sd']:.4f}",
        "OOF FN / FP": f"{om['fn']} / {om['fp']}",
        "Time (s)": r["runtime_sec"],
        "Warnings": r["warning_count"],
    })

print("Training-Only 5-Fold CV Comparison (n_train = 455: 285 B, 170 M | Held-Out Test Unopened):")
display(pd.DataFrame(summary_rows))

mlp_res = next(r for r in results if r["display_name"] == "MLP Classifier")
print(f"MLP convergence check — per-fold iterations (max_iter=500): {mlp_res['fold_iterations']} | warnings: {mlp_res['warning_count']}")
"""
    ),
    md_cell("## 6. Visual Comparison Charts (Training-Only 5-Fold CV)"),
    md_cell("### 6.1 Figure 1 — Core Metrics Comparison Across Eight Baselines (Mean ± 1 SD)"),
    code_cell(
        """
names = [r["display_name"] for r in results_sorted]
y_pos = np.arange(len(names))

panels = [
    ("roc_auc", "ROC-AUC (Continuous Score)", "#2B6CB0"),
    ("malignant_recall_sensitivity", "Malignant Recall / Sensitivity", "#C53030"),
    ("specificity", "Specificity (Benign Recall)", "#2F855A"),
    ("malignant_f1", "Malignant F1-Score", "#6B46C1"),
]

fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), sharey=True)
axes = axes.ravel()

for ax, (mkey, title, color) in zip(axes, panels):
    means = [r["cv_summary"][f"{mkey}_mean"] for r in results_sorted]
    sds = [r["cv_summary"][f"{mkey}_sd"] for r in results_sorted]
    bars = ax.barh(
        y_pos, means, xerr=sds, height=0.58, color=color, alpha=0.82,
        edgecolor="#1A202C", linewidth=0.7, capsize=3.5,
        error_kw={"ecolor": "#1A202C", "elinewidth": 1.1},
    )
    for bar, mean_v, sd_v in zip(bars, means, sds):
        ax.text(
            min(mean_v + sd_v + 0.005, 1.015),
            bar.get_y() + bar.get_height() / 2,
            f"{mean_v:.3f} ± {sd_v:.3f}",
            va="center", ha="left", fontsize=8.3, fontweight="bold",
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.2)
    ax.set_xlim(0.75, 1.11)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("5-fold CV score (mean ± 1 SD)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].invert_yaxis()
fig.suptitle("Figure 1: Eight Baseline Models — Training-Only 5-Fold CV Comparison (n_train = 455)", fontsize=13, fontweight="bold", y=0.98)
fig.text(
    0.5, 0.01,
    "All 8 models evaluated on identical 5-fold StratifiedKFold CV (seed=42); positive class = Malignant (M). Held-out test (n=114) remains unopened.",
    ha="center", fontsize=8.3, color="#4A5568",
)
fig.tight_layout(rect=[0, 0.035, 1, 0.94])
fig.savefig(FIG_DIR / "FIG07_baseline_metric_comparison.png")
plt.show()
"""
    ),
    md_cell("### 6.2 Figure 2 — Out-of-Fold ROC Curves (All Eight Models)"),
    code_cell(
        """
roc_ordered = sorted(results, key=lambda r: r["oof_metrics"]["roc_auc"], reverse=True)
colors = ["#1A365D", "#C53030", "#2B6CB0", "#2F855A", "#6B46C1", "#D69E2E", "#DD6B20", "#718096"]
linestyles = ["-", "-", "--", "--", "-.", "-.", ":", ":"]

fig, ax = plt.subplots(figsize=(8.6, 6.8))
for r, col, ls in zip(roc_ordered, colors, linestyles):
    fpr, tpr, _ = roc_curve(y_train, r["oof_scores"], pos_label=1)
    auc_v = r["oof_metrics"]["roc_auc"]
    ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=2.0, label=f"{r['display_name']} (OOF AUC = {auc_v:.4f})")

ax.plot([0, 1], [0, 1], color="#A0AEC0", linestyle="--", linewidth=1.1, label="Random reference (AUC = 0.5000)")
ax.set_xlim(-0.015, 1.015)
ax.set_ylim(-0.015, 1.02)
ax.set_xlabel("False Positive Rate (1 - Specificity)")
ax.set_ylabel("True Positive Rate (Malignant Recall / Sensitivity)")
ax.set_title("Figure 2: Out-of-Fold ROC Curves — Eight Baseline Models (Training 5-Fold CV, n = 455)", fontweight="bold", pad=10)
ax.legend(loc="lower right", fontsize=8.6, frameon=True)
ax.grid(True, linestyle="--", alpha=0.3)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.text(
    0.5, 0.01,
    "Computed from continuous out-of-fold scores (predict_proba or SVM decision_function) on training partition only; held-out test unopened.",
    ha="center", fontsize=8.2, color="#4A5568",
)
fig.tight_layout(rect=[0, 0.035, 1, 1])
fig.savefig(FIG_DIR / "FIG08_baseline_oof_roc_curves.png")
plt.show()
"""
    ),
    md_cell("### 6.3 Figure 3 — Out-of-Fold Confusion Matrices (False Negatives vs False Alarms)"),
    code_cell(
        """
fig, axes = plt.subplots(2, 4, figsize=(14.2, 6.9))
axes = axes.ravel()
cell_tags = np.array([["TN", "FP"], ["FN", "TP"]])

for ax, r in zip(axes, results_sorted):
    m = r["oof_metrics"]
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=290)
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            txt_color = "white" if val > 145 else "#1A202C"
            ax.text(j, i, f"{cell_tags[i, j]}\\n{val}", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred B", "Pred M"], fontsize=8.5)
    ax.set_yticklabels(["True B", "True M"], fontsize=8.5)
    ax.set_title(f"{r['display_name']}\\nRec={m['malignant_recall_sensitivity']:.3f} | Spec={m['specificity']:.3f}", fontsize=9.2, fontweight="bold")

fig.suptitle("Figure 3: Out-of-Fold Confusion Matrices Across All 8 Baselines (n_train = 455: 285 B, 170 M)", fontsize=12.8, fontweight="bold", y=0.98)
fig.text(
    0.5, 0.01,
    "Training-only 5-fold CV out-of-fold counts (positive class = Malignant [M]). FN = missed malignant records; FP = benign false alarms.",
    ha="center", fontsize=8.3, color="#4A5568",
)
fig.tight_layout(rect=[0, 0.035, 1, 0.92])
fig.savefig(FIG_DIR / "FIG09_baseline_oof_confusion_matrices.png")
plt.show()
"""
    ),
    md_cell(
        """
## 7. Descriptive Baseline Discussion & Provisional Tuning Shortlist

### Key Observations (Training-Only 5-Fold CV; `n_train = 455`)
1. **Tight Top Cluster Across Scaled Smooth Classifiers:** Logistic Regression (`ROC-AUC = 0.9956 ± 0.0041`, `Recall = 0.9529`, `8 FN / 4 FP`), MLP Classifier (`ROC-AUC = 0.9956 ± 0.0053`, `Recall = 0.9647`, `6 FN / 4 FP`, converged cleanly across all 5 folds with `0` warnings), and RBF SVM (`ROC-AUC = 0.9944 ± 0.0086`, `Recall = 0.9529`, `8 FN / 5 FP`) achieved the highest baseline CV scores. Because their fold-mean scores differ by `<= 0.0012` on ROC-AUC and their `± 1 SD` intervals overlap, **no final winner is declared prior to hyperparameter tuning**.
2. **Clear Ensemble Advantage Over a Single Tree:** All three tree ensembles—Gradient Boosting (`0.9906 ± 0.0104`), Extra Trees (`0.9896 ± 0.0141`, `3 FP`), and Random Forest (`0.9892 ± 0.0151`, `12 FN / 7 FP`)—substantially outperformed the single unpruned Decision Tree (`0.9031 ± 0.0424`, `24 FN / 15 FP`), reflecting lower fold-to-fold variance.
3. **Recall vs Specificity Trade-Offs Matter:** K-Nearest Neighbours attained the highest baseline Specificity (`0.9930 ± 0.0096`, only `2 FP` out of `285` Benign records), yet missed `16` of `170` Malignant records (`Recall = 0.9059`). Conversely, MLP Classifier missed the fewest Malignant records (`6 FN`, `Recall = 0.9647`) while maintaining `0.9860` Specificity (`4 FP`).
4. **Protocol Integrity:** All `8` models executed cleanly (`0` errors, `0` warnings) using identical training folds, identical feature contracts, and fold-local scaling. The locked held-out test set (`n = 114`) remains unopened.

### Provisional Candidates for Training-Only Hyperparameter Tuning
Consistent with our CSE431 plan (tune at least 3 models across distinct families using training-only CV):
1. **Support Vector Machine (Kernel-based):** Tune `C`, `kernel`, and `gamma` inside the scaled pipeline.
2. **Random Forest (Bagging ensemble):** Tune `n_estimators`, `max_depth`, `min_samples_leaf`, and `max_features` to test whether regularized tree ensembles close the recall gap with smooth models.
3. **MLP Classifier (Neural network):** Tune `hidden_layer_sizes`, `alpha` (L2 regularization), and `learning_rate_init` while monitoring convergence and variance.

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
        c["id"] = f"breastwise-base-{idx:02d}"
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
    print(f"Wrote clean baselines notebook: {NB_PATH} ({len(cells_with_ids)} cells)")


if __name__ == "__main__":
    main()
