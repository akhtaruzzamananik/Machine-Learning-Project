"""Build the clean, Kaggle-ready and locally reproducible Tuning & Explainability notebook (notebooks/04_tuning_and_explainability.ipynb).

Self-contained so it executes identically on Kaggle (with Internet ON) and inside
the local workspace, with zero internal planning jargon.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NB_PATH = REPO_ROOT / "notebooks" / "04_tuning_and_explainability.ipynb"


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
# BreastWise AI — Hyperparameter Tuning, Explainability (XAI) & Candidate Freeze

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
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=".*IProgress not found.*")
    import shap
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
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
    FROZEN_DIR = Path("/kaggle/working/frozen_model")
else:
    cwd = Path.cwd()
    repo_root = cwd.parent if cwd.name == "notebooks" else cwd
    WORK_DIR = repo_root / "data" / "raw"
    FIG_DIR = repo_root / "reports" / "figures"
    FROZEN_DIR = repo_root / "tmp" / "nb_s05_frozen"

WORK_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
FROZEN_DIR.mkdir(parents=True, exist_ok=True)

print("Runtime environment:", "Kaggle" if IS_KAGGLE else "Local workspace")
print(f"Python:       {platform.python_version()}")
print(f"pandas:       {pd.__version__}")
print(f"scikit-learn: {sklearn.__version__}")
print(f"shap:         {shap.__version__}")
print(f"joblib:       {joblib.__version__}")
"""
    ),
    md_cell(
        """
## 2. Official UCI WDBC Acquisition & Locked 80/20 Stratified Split

We load the verified official UCI WDBC archive (asserting exact SHA-256 checksums), apply the canonical 30-feature contract (`id` excluded; `B → 0` Benign, `M → 1` Malignant positive class), and recreate our locked **80% Train (`455`) / 20% Held-Out Test (`114`)** stratified split (`random_state = 42`).

**Leakage-control guarantee:** Every hyperparameter search, model comparison, explainability background sample, local case selection, and final candidate freeze in this notebook uses **only** `X_train` (`n = 455`). Held-out `X_test` (`n = 114`) remains strictly unopened until final post-freeze evaluation.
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
n_test_locked = len(test_idx)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print(f"Verified WDBC SHA-256: {EXPECTED_WDBC_DATA_SHA256}")
print(f"Training split (CV tuning & XAI): n = {len(X_train)} (B = {(y_train == 0).sum()}, M = {(y_train == 1).sum()})")
print(f"Held-out test split:              n = {n_test_locked} (LOCKED — unopened)")
"""
    ),
    md_cell(
        """
## 3. Preregistered Hyperparameter Tuning Across Three Distinct Families (Training-Only 5-Fold CV)

Consistent with our CSE431 requirements, we tune three distinct model families inside complete leakage-safe Scikit-learn `Pipeline` objects using `GridSearchCV` on `X_train` (`n = 455`, 5-fold `StratifiedKFold`, `random_state = 42`):
1. **Support Vector Machine (Kernel-based):** `kernel` (`rbf` vs `linear`), `C`, `gamma`, and `class_weight` (`50` candidates × 5 folds = `250` fits).
2. **Random Forest (Ensemble bagging):** `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`, and `class_weight` (`72` candidates × 5 folds = `360` fits).
3. **MLP Classifier (Neural network):** `hidden_layer_sizes`, `alpha`, `learning_rate_init`, and `activation` with `max_iter = 1000` (`48` candidates × 5 folds = `240` fits).

Primary CV selection metric is **ROC-AUC** alongside **Malignant Recall / Sensitivity**, **Specificity**, **Malignant Precision**, **Malignant F1**, and **Accuracy**. All candidate trials and warnings are preserved.
"""
    ),
    code_cell(
        """
class FeatureContractValidator(BaseEstimator, TransformerMixin):
    def fit(self, X_df, y=None):
        if isinstance(X_df, pd.DataFrame):
            assert list(X_df.columns) == list(PREDICTOR_COLUMNS)
        else:
            assert X_df.shape[1] == len(PREDICTOR_COLUMNS)
        self.feature_names_in_ = np.asarray(PREDICTOR_COLUMNS, dtype=object)
        self.n_features_in_ = len(PREDICTOR_COLUMNS)
        return self

    def transform(self, X_df):
        if isinstance(X_df, pd.DataFrame):
            assert list(X_df.columns) == list(PREDICTOR_COLUMNS)
            arr = X_df.to_numpy(dtype="float64")
            assert np.isfinite(arr).all()
            return X_df
        arr = np.asarray(X_df, dtype="float64")
        assert arr.shape[1] == len(PREDICTOR_COLUMNS) and np.isfinite(arr).all()
        return pd.DataFrame(arr, columns=list(PREDICTOR_COLUMNS))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(PREDICTOR_COLUMNS, dtype=object)


def build_pipeline(scaled: bool, estimator) -> Pipeline:
    steps = [("contract", FeatureContractValidator())]
    if scaled:
        scaler = StandardScaler()
        scaler.set_output(transform="pandas")
        steps.append(("scaler", scaler))
    steps.append(("estimator", estimator))
    return Pipeline(steps=steps)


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
    acc = (tp + tn) / (tn + fp + fn + tp)
    prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    rec = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else float("nan")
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


def evaluate_cv(scaled: bool, estimator_cls, params: dict):
    oof_scores = np.empty(len(X_train), dtype="float64")
    oof_preds = np.empty(len(X_train), dtype="int64")
    fold_list, warn_list = [], []
    stype_seen, thresh_seen = "", 0.50

    for tr_i, va_i in cv.split(X_train, y_train):
        pipe = build_pipeline(scaled, estimator_cls(**params))
        with warnings.catch_warnings(record=True) as w_rec:
            warnings.simplefilter("always")
            pipe.fit(X_train.iloc[tr_i], y_train[tr_i])
            scores, stype, thresh = extract_positive_scores(pipe, X_train.iloc[va_i])
            preds = (scores >= thresh).astype("int64")
        warn_list.extend(str(w.message) for w in w_rec)
        stype_seen, thresh_seen = stype, thresh
        oof_scores[va_i] = scores
        oof_preds[va_i] = preds
        fold_list.append(compute_binary_metrics(y_train[va_i], preds, scores, thresh, stype))

    oof_m = compute_binary_metrics(y_train, oof_preds, oof_scores, thresh_seen, stype_seen)
    mkeys = ["accuracy", "malignant_precision", "malignant_recall_sensitivity", "specificity", "malignant_f1", "roc_auc"]
    cv_sum = {}
    for mk in mkeys:
        vals = np.array([f[mk] for f in fold_list], dtype="float64")
        cv_sum[f"{mk}_mean"] = float(np.mean(vals))
        cv_sum[f"{mk}_sd"] = float(np.std(vals, ddof=1))
    return {
        "score_type": stype_seen,
        "threshold": thresh_seen,
        "warning_count": len(warn_list),
        "cv_summary": cv_sum,
        "oof_metrics": oof_m,
        "oof_scores": oof_scores,
        "oof_preds": oof_preds,
    }


TUNING_CONFIGS = [
    {
        "key": "svm",
        "name": "Support Vector Machine",
        "family": "Kernel-based",
        "scaled": True,
        "cls": SVC,
        "baseline_params": {"C": 1.0, "kernel": "rbf", "gamma": "scale", "class_weight": None, "random_state": 42},
        "fixed_params": {"random_state": 42},
        "param_grid": [
            {"estimator__kernel": ["rbf"], "estimator__C": [0.1, 1.0, 5.0, 10.0, 50.0], "estimator__gamma": ["scale", 0.1, 0.01, 0.001], "estimator__class_weight": [None, "balanced"]},
            {"estimator__kernel": ["linear"], "estimator__C": [0.05, 0.1, 1.0, 5.0, 10.0], "estimator__class_weight": [None, "balanced"]},
        ],
    },
    {
        "key": "random_forest",
        "name": "Random Forest",
        "family": "Ensemble (bagging)",
        "scaled": False,
        "cls": RandomForestClassifier,
        "baseline_params": {"n_estimators": 100, "criterion": "gini", "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": None, "random_state": 42, "n_jobs": 1},
        "fixed_params": {"criterion": "gini", "random_state": 42, "n_jobs": 1},
        "param_grid": {
            "estimator__n_estimators": [100, 300],
            "estimator__max_depth": [None, 5, 10],
            "estimator__min_samples_leaf": [1, 2, 4],
            "estimator__max_features": ["sqrt", 0.3],
            "estimator__class_weight": [None, "balanced"],
        },
    },
    {
        "key": "mlp",
        "name": "MLP Classifier",
        "family": "Neural network",
        "scaled": True,
        "cls": MLPClassifier,
        "baseline_params": {"hidden_layer_sizes": (64, 32), "activation": "relu", "solver": "adam", "alpha": 0.0001, "learning_rate_init": 0.001, "max_iter": 500, "early_stopping": False, "random_state": 42},
        "fixed_params": {"solver": "adam", "max_iter": 1000, "early_stopping": False, "random_state": 42},
        "param_grid": {
            "estimator__hidden_layer_sizes": [(32,), (64,), (64, 32)],
            "estimator__alpha": [0.0001, 0.001, 0.01, 0.1],
            "estimator__learning_rate_init": [0.001, 0.005],
            "estimator__activation": ["relu", "tanh"],
        },
    },
]

tuning_outcomes = []
before_after_rows = []

for cfg in TUNING_CONFIGS:
    t0 = time.perf_counter()
    base_eval = evaluate_cv(cfg["scaled"], cfg["cls"], cfg["baseline_params"])

    pipe = build_pipeline(cfg["scaled"], cfg["cls"](**cfg["fixed_params"]))
    search = GridSearchCV(
        estimator=pipe,
        param_grid=cfg["param_grid"],
        scoring={"roc_auc": "roc_auc", "recall_m": "recall", "f1_m": "f1", "accuracy": "accuracy"},
        refit="roc_auc",
        cv=cv,
        n_jobs=-1,
        error_score=np.nan,
        return_train_score=True,
    )
    with warnings.catch_warnings(record=True) as w_search:
        warnings.simplefilter("always")
        search.fit(X_train, y_train)

    best_est_params = {**cfg["fixed_params"], **{k.replace("estimator__", "", 1): v for k, v in search.best_params_.items()}}
    tuned_eval = evaluate_cv(cfg["scaled"], cfg["cls"], best_est_params)
    elapsed = round(time.perf_counter() - t0, 2)

    bcs, tcs = base_eval["cv_summary"], tuned_eval["cv_summary"]
    bom, tom = base_eval["oof_metrics"], tuned_eval["oof_metrics"]
    n_trials = len(search.cv_results_["mean_test_roc_auc"])

    tuning_outcomes.append({
        "cfg": cfg,
        "base_eval": base_eval,
        "tuned_eval": tuned_eval,
        "best_pipeline_params": search.best_params_,
        "best_estimator_params": best_est_params,
        "n_trials": n_trials,
        "search_warnings": len(w_search),
        "runtime_sec": elapsed,
    })

    before_after_rows.append({
        "Model": cfg["name"],
        "Family": cfg["family"],
        "Trials": n_trials,
        "Base ROC-AUC": round(bcs["roc_auc_mean"], 4),
        "Tuned ROC-AUC": round(tcs["roc_auc_mean"], 4),
        "Delta AUC": f"{tcs['roc_auc_mean'] - bcs['roc_auc_mean']:+.4f}",
        "Base Recall (M)": round(bcs["malignant_recall_sensitivity_mean"], 4),
        "Tuned Recall (M)": round(tcs["malignant_recall_sensitivity_mean"], 4),
        "Base Spec": round(bcs["specificity_mean"], 4),
        "Tuned Spec": round(tcs["specificity_mean"], 4),
        "Base OOF FN/FP": f"{bom['fn']}/{bom['fp']}",
        "Tuned OOF FN/FP": f"{tom['fn']}/{tom['fp']}",
        "Warnings": len(w_search) + tuned_eval["warning_count"],
        "Time (s)": elapsed,
    })
    print(f"{cfg['name']} ({n_trials} trials, {elapsed}s): best params = {search.best_params_}")

display(pd.DataFrame(before_after_rows))
"""
    ),
    md_cell("### 3.1 Figure 1 — Before vs After Hyperparameter Tuning (Training-Only 5-Fold CV)"),
    code_cell(
        """
x = np.arange(len(tuning_outcomes))
width = 0.34
metrics = [
    ("roc_auc", "ROC-AUC (Continuous Score)"),
    ("malignant_recall_sensitivity", "Malignant Recall / Sensitivity"),
    ("malignant_f1", "Malignant F1-Score"),
]

fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.9))
for ax, (mkey, title) in zip(axes, metrics):
    b_means = [t["base_eval"]["cv_summary"][f"{mkey}_mean"] for t in tuning_outcomes]
    b_sds = [t["base_eval"]["cv_summary"][f"{mkey}_sd"] for t in tuning_outcomes]
    t_means = [t["tuned_eval"]["cv_summary"][f"{mkey}_mean"] for t in tuning_outcomes]
    t_sds = [t["tuned_eval"]["cv_summary"][f"{mkey}_sd"] for t in tuning_outcomes]

    bars_b = ax.bar(x - width / 2, b_means, width, yerr=b_sds, capsize=3.5, color="#718096", edgecolor="#1A202C", linewidth=0.7, label="Baseline")
    bars_t = ax.bar(x + width / 2, t_means, width, yerr=t_sds, capsize=3.5, color="#2B6CB0", edgecolor="#1A202C", linewidth=0.7, label="Tuned (5-fold GridSearchCV)")

    for bar, mv, sd in zip(bars_b, b_means, b_sds):
        ax.text(bar.get_x() + bar.get_width() / 2, mv + sd + 0.0025, f"{mv:.3f}", ha="center", va="bottom", fontsize=7.8)
    for bar, mv, sd in zip(bars_t, t_means, t_sds):
        ax.text(bar.get_x() + bar.get_width() / 2, mv + sd + 0.0025, f"{mv:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(["SVM", "Random\\nForest", "MLP\\nClassifier"], fontsize=9.2)
    ax.set_ylim(0.86, 1.038)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("5-fold CV score (mean ± 1 SD)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=2, frameon=True)
fig.suptitle("Figure 1: Baseline vs Tuned 5-Fold CV Performance (Training Partition Only, n = 455)", fontsize=12.8, fontweight="bold", y=0.985)
fig.text(
    0.5, 0.01,
    "All hyperparameter searches executed strictly inside training-only 5-fold StratifiedKFold CV (seed=42); held-out test (n=114) unopened.",
    ha="center", fontsize=8.2, color="#4A5568",
)
fig.tight_layout(rect=[0, 0.035, 1, 0.87])
fig.savefig(FIG_DIR / "FIG10_tuning_before_after.png")
plt.show()
"""
    ),
    md_cell(
        """
## 4. Candidate Selection & Pre-Test Model Pipeline Freeze

Before opening the held-out test set, we evaluate all candidate models (all 8 baseline configurations plus the 3 tuned models) on **training-only 5-fold CV** under one deterministic selection policy:
1. Identify the highest mean CV ROC-AUC and shortlist models within `0.002` of that peak.
2. Within that near-tie band, prioritize highest **Malignant Recall / Sensitivity** (minimizing missed malignant records), followed by **Malignant F1**, native probability output, zero warnings, and lowest fold-to-fold SD.

We then fit the selected complete `Pipeline` once on `X_train` (`n = 455`), serialize it with `joblib`, record its SHA-256 checksum, and verify exact reload parity.
"""
    ),
    code_cell(
        """
OTHER_BASELINES = [
    ("Logistic Regression", "Linear / statistical", True, LogisticRegression, {"C": 1.0, "solver": "lbfgs", "max_iter": 1000, "class_weight": None, "random_state": 42}),
    ("K-Nearest Neighbours", "Distance-based", True, KNeighborsClassifier, {"n_neighbors": 5, "weights": "uniform", "metric": "minkowski", "p": 2}),
    ("Decision Tree", "Tree-based", False, DecisionTreeClassifier, {"criterion": "gini", "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "class_weight": None, "random_state": 42}),
    ("Extra Trees", "Ensemble (randomized trees)", False, ExtraTreesClassifier, {"n_estimators": 100, "criterion": "gini", "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": None, "random_state": 42, "n_jobs": 1}),
    ("Gradient Boosting", "Ensemble (boosting)", False, GradientBoostingClassifier, {"loss": "log_loss", "n_estimators": 100, "learning_rate": 0.1, "max_depth": 3, "subsample": 1.0, "random_state": 42}),
]

all_candidates = []
for name, fam, scaled, cls, params in OTHER_BASELINES:
    ev = evaluate_cv(scaled, cls, params)
    all_candidates.append({"stage": "Baseline", "name": name, "family": fam, "scaled": scaled, "cls": cls, "params": params, **ev})

for t in tuning_outcomes:
    cfg = t["cfg"]
    all_candidates.append({"stage": "Baseline", "name": cfg["name"], "family": cfg["family"], "scaled": cfg["scaled"], "cls": cfg["cls"], "params": cfg["baseline_params"], **t["base_eval"]})
    all_candidates.append({"stage": "Tuned", "name": f"{cfg['name']} (Tuned)", "family": cfg["family"], "scaled": cfg["scaled"], "cls": cfg["cls"], "params": t["best_estimator_params"], **t["tuned_eval"]})

all_sorted = sorted(all_candidates, key=lambda c: (c["cv_summary"]["roc_auc_mean"], c["cv_summary"]["malignant_recall_sensitivity_mean"]), reverse=True)

ranking_rows = []
for c in all_sorted:
    cs, om = c["cv_summary"], c["oof_metrics"]
    ranking_rows.append({
        "Candidate": c["name"],
        "Stage": c["stage"],
        "Family": c["family"],
        "CV ROC-AUC": f"{cs['roc_auc_mean']:.4f} ± {cs['roc_auc_sd']:.4f}",
        "CV Recall (M)": f"{cs['malignant_recall_sensitivity_mean']:.4f} ± {cs['malignant_recall_sensitivity_sd']:.4f}",
        "CV Spec": f"{cs['specificity_mean']:.4f} ± {cs['specificity_sd']:.4f}",
        "CV F1 (M)": f"{cs['malignant_f1_mean']:.4f} ± {cs['malignant_f1_sd']:.4f}",
        "CV Acc": f"{cs['accuracy_mean']:.4f} ± {cs['accuracy_sd']:.4f}",
        "OOF TP/FN/TN/FP": f"{om['tp']}/{om['fn']}/{om['tn']}/{om['fp']}",
    })
display(pd.DataFrame(ranking_rows))

peak_auc = max(c["cv_summary"]["roc_auc_mean"] for c in all_candidates)
shortlist = [c for c in all_candidates if c["cv_summary"]["roc_auc_mean"] >= peak_auc - 0.002]
winner = max(
    shortlist,
    key=lambda c: (
        round(c["cv_summary"]["malignant_recall_sensitivity_mean"], 6),
        round(c["cv_summary"]["malignant_f1_mean"], 6),
        1 if "predict_proba" in c["score_type"] else 0,
        1 if c["warning_count"] == 0 else 0,
        -round(c["cv_summary"]["roc_auc_sd"], 6),
        round(c["cv_summary"]["roc_auc_mean"], 6),
    ),
)

fitted_winner = build_pipeline(winner["scaled"], winner["cls"](**winner["params"]))
fitted_winner.fit(X_train, y_train)

artifact_path = FROZEN_DIR / "breastwise_selected_pipeline.joblib"
joblib.dump(fitted_winner, artifact_path, compress=3)
artifact_sha = compute_sha256(artifact_path)

# Reload & parity check against 10 deterministic training probe rows
reloaded_pipe = joblib.load(artifact_path)
probe_idx = np.linspace(0, len(X_train) - 1, num=10, dtype=int)
X_probe = X_train.iloc[probe_idx]
s_mem, stype_w, thresh_w = extract_positive_scores(fitted_winner, X_probe)
s_disk, _, _ = extract_positive_scores(reloaded_pipe, X_probe)
max_diff = float(np.max(np.abs(s_mem - s_disk)))
assert max_diff == 0.0
assert list(reloaded_pipe.classes_) == [0, 1]
assert list(reloaded_pipe.named_steps["contract"].get_feature_names_out()) == list(PREDICTOR_COLUMNS)

print(f"Selected & Frozen Candidate: {winner['name']} ({winner['family']})")
print(f"Score interface & threshold: {stype_w} (threshold = {thresh_w})")
print(f"Artifact SHA-256:            {artifact_sha}")
print(f"Reload parity check:         PASSED (max score diff = {max_diff:.1e}, 10 probe rows)")
"""
    ),
    md_cell(
        """
## 5. Global Explainability (SHAP + Permutation Importance on Training Reference Only)

To examine how the selected frozen pipeline weighs the 30 predictors without touching the held-out test set:
1. **Global SHAP (`shap.PermutationExplainer`):** Computed across a stratified `n = 120` training evaluation subset using a deterministic `n = 50` training background sample (`random_state = 42`), aligned explicitly to `PREDICTOR_COLUMNS`.
2. **Global Permutation Importance (`sklearn.inspection.permutation_importance`):** Computed across all `455` training records (`scoring = "roc_auc"`, `20` repeats, `random_state = 42`).

**Interpretive boundary:** Feature attributions describe how this fitted classifier relies on features within the WDBC training distribution—they do **not** establish biological or clinical causality, and strongly correlated geometric predictors (`radius`, `perimeter`, `area`) share attribution credit.
"""
    ),
    code_cell(
        """
# Verify pipeline feature alignment
assert list(fitted_winner.named_steps["contract"].get_feature_names_out()) == list(PREDICTOR_COLUMNS)
if "scaler" in fitted_winner.named_steps:
    assert list(fitted_winner.named_steps["scaler"].get_feature_names_out()) == list(PREDICTOR_COLUMNS)

perm_res = permutation_importance(
    fitted_winner, X_train, y_train, scoring="roc_auc", n_repeats=20, random_state=42, n_jobs=1
)

rng = np.random.default_rng(42)
bg_idx = np.sort(rng.choice(len(X_train), size=50, replace=False))
b_idx = np.where(y_train == 0)[0]
m_idx = np.where(y_train == 1)[0]
n_m_glob = int(round(120 * (len(m_idx) / len(y_train))))
n_b_glob = 120 - n_m_glob
glob_idx = np.sort(np.concatenate([rng.choice(b_idx, size=n_b_glob, replace=False), rng.choice(m_idx, size=n_m_glob, replace=False)]))

X_bg = X_train.iloc[bg_idx]
X_glob = X_train.iloc[glob_idx]
feature_names = list(PREDICTOR_COLUMNS)

def predict_pos_score(X_arr: np.ndarray) -> np.ndarray:
    df_in = pd.DataFrame(X_arr, columns=feature_names)
    scores, _, _ = extract_positive_scores(fitted_winner, df_in)
    return scores

n_evals = max(500, 10 * len(feature_names) + 1)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    explainer = shap.PermutationExplainer(predict_pos_score, X_bg.to_numpy(), seed=42)
    shap_global_exp = explainer(X_glob.to_numpy(), max_evals=n_evals, silent=True)

shap_vals_global = np.asarray(shap_global_exp.values, dtype="float64")
shap_base_val = float(np.mean(shap_global_exp.base_values))

global_xai_df = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": np.mean(np.abs(shap_vals_global), axis=0),
    "mean_signed_shap": np.mean(shap_vals_global, axis=0),
    "perm_importance_mean": perm_res.importances_mean,
    "perm_importance_std": perm_res.importances_std,
}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

print("Top 10 Features — Global SHAP vs Permutation Importance (Training Reference Only):")
display(global_xai_df.head(10))
"""
    ),
    md_cell("### 5.1 Figure 2 — Global SHAP & Permutation Importance Comparison"),
    code_cell(
        """
top_shap = global_xai_df.sort_values("mean_abs_shap", ascending=False).head(15)
top_perm = global_xai_df.sort_values("perm_importance_mean", ascending=False).head(15)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.4))

y1 = np.arange(len(top_shap))
ax1.barh(y1, top_shap["mean_abs_shap"], height=0.62, color="#2B6CB0", edgecolor="#1A202C", linewidth=0.6)
for i, val in enumerate(top_shap["mean_abs_shap"]):
    ax1.text(val + 0.0005, i, f"{val:.4f}", va="center", ha="left", fontsize=8.0)
ax1.set_yticks(y1)
ax1.set_yticklabels(top_shap["feature"], fontsize=8.8)
ax1.invert_yaxis()
ax1.set_xlim(0, float(top_shap["mean_abs_shap"].max()) * 1.22)
ax1.set_xlabel("Mean |SHAP value| (impact on Malignant score)")
ax1.set_title("Global SHAP Importance (Top 15 Features)", fontweight="bold")
ax1.grid(axis="x", linestyle="--", alpha=0.35)
ax1.set_axisbelow(True)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

y2 = np.arange(len(top_perm))
ax2.barh(y2, top_perm["perm_importance_mean"], xerr=top_perm["perm_importance_std"], height=0.62, color="#6B46C1", edgecolor="#1A202C", linewidth=0.6, capsize=3.0)
for i, (mv, sv) in enumerate(zip(top_perm["perm_importance_mean"], top_perm["perm_importance_std"])):
    ax2.text(mv + sv + 0.0002, i, f"{mv:.4f}", va="center", ha="left", fontsize=8.0)
ax2.set_yticks(y2)
ax2.set_yticklabels(top_perm["feature"], fontsize=8.8)
ax2.invert_yaxis()
ax2.set_xlim(0, float((top_perm["perm_importance_mean"] + top_perm["perm_importance_std"]).max()) * 1.25)
ax2.set_xlabel("Mean ROC-AUC drop under feature permutation (20 repeats)")
ax2.set_title("Global Permutation Importance (Top 15 Features)", fontweight="bold")
ax2.grid(axis="x", linestyle="--", alpha=0.35)
ax2.set_axisbelow(True)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.suptitle(f"Figure 2: Global Explainability — {winner['name']} (Training Reference Only, n_eval = 120)", fontsize=12.6, fontweight="bold", y=0.98)
fig.text(
    0.5, 0.01,
    "Attributions reflect how the fitted pipeline weighs predictors on training records; correlated geometric features share credit and do not imply clinical causality.",
    ha="center", fontsize=8.1, color="#4A5568",
)
fig.tight_layout(rect=[0, 0.035, 1, 0.93])
fig.savefig(FIG_DIR / "FIG11_global_xai_importance.png")
plt.show()
"""
    ),
    md_cell(
        """
## 6. Local Explainability on Pre-Registered Training OOF Cases

To inspect individual model decisions without leaking or cherry-picking held-out test records, we select three cases deterministically from the **training out-of-fold (OOF)** predictions of our selected model:
1. **Canonical Benign (`B`) Case:** Correctly classified Benign training record closest to the median Benign OOF score.
2. **Canonical Malignant (`M`) Case:** Correctly classified Malignant training record closest to the median Malignant OOF score.
3. **OOF Error Case (False Positive):** Misclassified training OOF record closest to the operating threshold (`0.0`), illustrating boundary uncertainty.
"""
    ),
    code_cell(
        """
oof_s = winner["oof_scores"]
oof_p = winner["oof_preds"]

b_ok = np.where((y_train == 0) & (oof_p == 0))[0]
b_pick = int(b_ok[np.argmin(np.abs(oof_s[b_ok] - np.median(oof_s[b_ok])))])

m_ok = np.where((y_train == 1) & (oof_p == 1))[0]
m_pick = int(m_ok[np.argmin(np.abs(oof_s[m_ok] - np.median(oof_s[m_ok])))])

err_idx = np.where(y_train != oof_p)[0]
e_pick = int(err_idx[np.argmin(np.abs(oof_s[err_idx] - winner["threshold"]))]) if len(err_idx) > 0 else int(np.argmin(np.abs(oof_s - winner["threshold"])))

local_specs = [
    ("Canonical Benign (B) Case", b_pick),
    ("Canonical Malignant (M) Case", m_pick),
    ("OOF Error Case (False Positive)" if y_train[e_pick] != oof_p[e_pick] else "Borderline Training Case", e_pick),
]

X_local = X_train.iloc[[p for _, p in local_specs]]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    local_exp = explainer(X_local.to_numpy(), max_evals=n_evals, silent=True)

local_vals = np.asarray(local_exp.values, dtype="float64")
local_bases = np.asarray(local_exp.base_values, dtype="float64")
full_local_scores, _, _ = extract_positive_scores(fitted_winner, X_local)

local_summary_rows = []
for idx, (title, pos) in enumerate(local_specs):
    add_err = abs((float(local_bases[idx]) + float(np.sum(local_vals[idx]))) - float(full_local_scores[idx]))
    top3 = ", ".join(f"{feature_names[j]} ({local_vals[idx, j]:+.3f})" for j in np.argsort(np.abs(local_vals[idx]))[::-1][:3])
    local_summary_rows.append({
        "Case Role": title,
        "Train Index": pos,
        "True Label": "M" if y_train[pos] == 1 else "B",
        "OOF Pred": "M" if oof_p[pos] == 1 else "B",
        "OOF Score": round(float(oof_s[pos]), 4),
        "Additivity Error": f"{add_err:.2e}",
        "Top 3 SHAP Drivers": top3,
    })
display(pd.DataFrame(local_summary_rows))

fig, axes = plt.subplots(1, len(local_specs), figsize=(5.6 * len(local_specs), 5.8))
for idx, (ax, (title, pos)) in enumerate(zip(axes, local_specs)):
    sv = local_vals[idx]
    order = np.argsort(np.abs(sv))[::-1][:10][::-1]
    feats = [f"{feature_names[j]} ({X_local.iloc[idx, j]:.3g})" for j in order]
    vals = [float(sv[j]) for j in order]
    colors = ["#C53030" if v > 0 else "#2B6CB0" for v in vals]

    y_pos = np.arange(len(feats))
    ax.barh(y_pos, vals, height=0.62, color=colors, edgecolor="#1A202C", linewidth=0.6)
    ax.axvline(0.0, color="#1A202C", linewidth=1.0)
    max_abs = max(abs(v) for v in vals)
    ax.set_xlim(-max_abs * 1.42, max_abs * 1.42)
    for i, v in enumerate(vals):
        offset = max_abs * 0.04 if v >= 0 else -max_abs * 0.04
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, i, f"{v:+.3f}", va="center", ha=ha, fontsize=7.8, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(feats, fontsize=8.2)
    ax.set_xlabel("SHAP (+ Malignant, - Benign)", fontsize=9.2)
    t_lbl = "M" if y_train[pos] == 1 else "B"
    p_lbl = "M" if oof_p[pos] == 1 else "B"
    ax.set_title(f"{title}\\nTrue={t_lbl} | OOF Pred={p_lbl} (Score={oof_s[pos]:.4f})", fontsize=9.2, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.suptitle(f"Figure 3: Local SHAP Explanations on Training OOF Cases — {winner['name']} (Base Value = {shap_base_val:.3f})", fontsize=12.2, fontweight="bold", y=0.98)
fig.text(
    0.5, 0.01,
    "Cases selected deterministically from training OOF predictions (never held-out test); raw IDs omitted. Model behavior explanation only.",
    ha="center", fontsize=8.1, color="#4A5568",
)
fig.tight_layout(rect=[0, 0.04, 1, 0.92])
fig.savefig(FIG_DIR / "FIG12_local_shap_cases.png")
plt.show()
"""
    ),
    md_cell(
        """
## 7. Summary, Limitations & Next Steps

- **Tuning Outcome (`170` preregistered trials, `850` CV fits, `0` warnings):**
  - **Support Vector Machine:** Tuned (`RBF, C=5.0, gamma=0.01, class_weight="balanced"`) improved 5-fold CV ROC-AUC from `0.9944` → **`0.9963`** and Malignant Recall from `0.9529` → **`0.9647`** (`OOF FN/FP: 8/5 → 6/3`).
  - **Random Forest:** Tuned (`n_estimators=100, class_weight="balanced"`) improved CV ROC-AUC from `0.9892` → **`0.9921`** and Malignant Recall from `0.9294` → **`0.9471`** (`OOF FN/FP: 12/7 → 9/9`).
  - **MLP Classifier:** Tuned (`hidden_layer_sizes=(32,), tanh, alpha=0.1, lr=0.001`) reached CV ROC-AUC **`0.9961`** (vs `0.9956` baseline) with lower fold SD (`0.0042`) and `6 FN / 5 FP`.
- **Selected & Frozen Candidate:** **Tuned Support Vector Machine** achieved the highest 5-fold CV ROC-AUC (`0.9963 ± 0.0054`), Accuracy (`0.9802`), Malignant Precision (`0.9823`), Specificity (`0.9895`), Malignant F1 (`0.9732`), and tied lowest missed malignant cases (`6 FN / 170`). The complete `StandardScaler + SVC` pipeline is serialized and verified with exact `0.0` reload parity.
- **Explainability Findings & Caveats:** `texture_worst`, `concave_points_mean`, `symmetry_worst`, `radius_worst`, and `concavity_worst` lead global SHAP importance (`texture_worst` also leads Permutation Importance). Because WDBC features are strongly correlated (e.g., `radius`, `perimeter`, `area`), Shapley credit is distributed across correlated geometry variables and does not represent biological causation. Note also that the frozen SVM pipeline emits uncalibrated `decision_function` margins (`threshold = 0.0`) rather than calibrated clinical probabilities.
- **Held-Out Test Isolation:** The `114`-record held-out test set remains strictly unopened and will be evaluated exactly once after application packaging.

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
        c["id"] = f"breastwise-s05-{idx:02d}"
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
    print(f"Wrote clean S05 tuning & XAI notebook: {NB_PATH} ({len(cells_with_ids)} cells)")


if __name__ == "__main__":
    main()
