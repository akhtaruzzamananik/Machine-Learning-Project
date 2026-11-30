"""Reproducible S04 (STEP-025 / STEP-026) baseline runner, registry writer & chart generator.

Usage:
    python src/models/run_s04_baselines.py

Evaluates all 8 required CSE431 estimators across 6 families under one unified
training-only 5-fold StratifiedKFold CV protocol on SPLIT001 X_train (n = 455).
Held-out test records (X_test, y_test; n = 114) remain strictly unopened.
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_curve

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.load_wdbc import EXPECTED_WDBC_DATA_SHA256, compute_sha256, load_wdbc_raw
from src.models.baselines import BASELINE_SPECS, evaluate_baseline_cv
from src.preprocessing.contract import FEATURE_CONTRACT_SHA256
from src.preprocessing.split import PROTOCOL_ID, SPLIT_ID, create_locked_split

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "grid.alpha": 0.25,
    }
)


def plot_fig07_metric_comparison(results: list[dict], out_path: Path) -> None:
    """FIG07: 5-fold CV Mean +/- SD across all 8 models for 4 core metrics."""
    ordered = sorted(results, key=lambda r: r["cv_summary"]["roc_auc_mean"], reverse=True)
    names = [r["display_name"] for r in ordered]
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
        means = [r["cv_summary"][f"{mkey}_mean"] for r in ordered]
        sds = [r["cv_summary"][f"{mkey}_sd"] for r in ordered]
        bars = ax.barh(
            y_pos,
            means,
            xerr=sds,
            height=0.58,
            color=color,
            alpha=0.82,
            edgecolor="#1A202C",
            linewidth=0.7,
            capsize=3.5,
            error_kw={"ecolor": "#1A202C", "elinewidth": 1.1},
        )
        for bar, mean_v, sd_v in zip(bars, means, sds):
            ax.text(
                min(mean_v + sd_v + 0.005, 1.015),
                bar.get_y() + bar.get_height() / 2,
                f"{mean_v:.3f} ± {sd_v:.3f}",
                va="center",
                ha="left",
                fontsize=8.3,
                fontweight="bold",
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

    fig.suptitle(
        "Figure 1: Eight Baseline Models — Training-Only 5-Fold CV Comparison (n_train = 455)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "All 8 models evaluated on identical 5-fold StratifiedKFold CV (seed=42); positive class = Malignant (M). Held-out test (n=114) remains unopened.",
        ha="center",
        fontsize=8.3,
        color="#4A5568",
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig08_oof_roc_curves(results: list[dict], y_train: np.ndarray, out_path: Path) -> None:
    """FIG08: Out-of-fold ROC curves for all 8 baseline models."""
    ordered = sorted(results, key=lambda r: r["oof_metrics"]["roc_auc"], reverse=True)
    colors = ["#1A365D", "#C53030", "#2B6CB0", "#2F855A", "#6B46C1", "#D69E2E", "#DD6B20", "#718096"]
    linestyles = ["-", "-", "--", "--", "-.", "-.", ":", ":"]

    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    for r, col, ls in zip(ordered, colors, linestyles):
        fpr, tpr, _ = roc_curve(y_train, r["oof_scores"], pos_label=1)
        auc_v = r["oof_metrics"]["roc_auc"]
        ax.plot(
            fpr,
            tpr,
            color=col,
            linestyle=ls,
            linewidth=2.0,
            label=f"{r['display_name']} (OOF AUC = {auc_v:.4f})",
        )

    ax.plot([0, 1], [0, 1], color="#A0AEC0", linestyle="--", linewidth=1.1, label="Random reference (AUC = 0.5000)")
    ax.set_xlim(-0.015, 1.015)
    ax.set_ylim(-0.015, 1.02)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Malignant Recall / Sensitivity)")
    ax.set_title(
        "Figure 2: Out-of-Fold ROC Curves — Eight Baseline Models (Training 5-Fold CV, n = 455)",
        fontweight="bold",
        pad=10,
    )
    ax.legend(loc="lower right", fontsize=8.6, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(
        0.5,
        0.01,
        "Computed from continuous out-of-fold scores (predict_proba or SVM decision_function) on training partition only; held-out test unopened.",
        ha="center",
        fontsize=8.2,
        color="#4A5568",
    )
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig09_oof_confusion_matrices(results: list[dict], out_path: Path) -> None:
    """FIG09: 2x4 grid of Out-of-Fold Confusion Matrices for all 8 baseline models."""
    ordered = sorted(results, key=lambda r: r["cv_summary"]["roc_auc_mean"], reverse=True)
    fig, axes = plt.subplots(2, 4, figsize=(14.2, 6.9))
    axes = axes.ravel()

    cell_tags = np.array([["TN", "FP"], ["FN", "TP"]])
    for ax, r in zip(axes, ordered):
        m = r["oof_metrics"]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=290)
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                txt_color = "white" if val > 145 else "#1A202C"
                ax.text(
                    j,
                    i,
                    f"{cell_tags[i, j]}\n{val}",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=9.5,
                    fontweight="bold",
                )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred B", "Pred M"], fontsize=8.5)
        ax.set_yticklabels(["True B", "True M"], fontsize=8.5)
        ax.set_title(
            f"{r['display_name']}\nRec={m['malignant_recall_sensitivity']:.3f} | Spec={m['specificity']:.3f}",
            fontsize=9.2,
            fontweight="bold",
        )

    fig.suptitle(
        "Figure 3: Out-of-Fold Confusion Matrices Across All 8 Baselines (n_train = 455: 285 B, 170 M)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Training-only 5-fold CV out-of-fold counts (positive class = Malignant [M]). FN = missed malignant records; FP = benign false alarms.",
        ha="center",
        fontsize=8.3,
        color="#4A5568",
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.92])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    raw_file = REPO_ROOT / "data" / "raw" / "extracted" / "wdbc.data"
    exp_dir = REPO_ROOT / "reports" / "experiments"
    tables_dir = REPO_ROOT / "reports" / "tables"
    figures_dir = REPO_ROOT / "reports" / "figures"
    registry_dir = REPO_ROOT / "models" / "registry"
    for d in (exp_dir, tables_dir, figures_dir, registry_dir):
        d.mkdir(parents=True, exist_ok=True)

    sha_before = compute_sha256(raw_file)
    df, meta = load_wdbc_raw(raw_file, verify_hash=True)
    bundle = create_locked_split(df, source_sha256=meta.source_sha256)

    # IMPORTANT: Only bundle.X_train and bundle.y_train are passed to CV!
    # bundle.X_test and bundle.y_test remain strictly unopened.
    results = []
    for spec in BASELINE_SPECS:
        res = evaluate_baseline_cv(spec, bundle.X_train, bundle.y_train)
        results.append(res)

    # Save TAB07: Comparable baseline summary table
    tab07_rows = []
    for r in sorted(results, key=lambda x: x["cv_summary"]["roc_auc_mean"], reverse=True):
        cs = r["cv_summary"]
        om = r["oof_metrics"]
        tab07_rows.append(
            {
                "run_id": r["run_id"],
                "model_id": r["model_id"],
                "model": r["display_name"],
                "family": r["family"],
                "preprocessing": r["preprocessing_branch"],
                "score_type": r["score_type"],
                "threshold": r["threshold"],
                "partition": "train_5fold_cv_only",
                "n_train": om["n_total"],
                "cv_accuracy_mean": round(cs["accuracy_mean"], 4),
                "cv_accuracy_sd": round(cs["accuracy_sd"], 4),
                "cv_precision_M_mean": round(cs["malignant_precision_mean"], 4),
                "cv_precision_M_sd": round(cs["malignant_precision_sd"], 4),
                "cv_recall_M_mean": round(cs["malignant_recall_sensitivity_mean"], 4),
                "cv_recall_M_sd": round(cs["malignant_recall_sensitivity_sd"], 4),
                "cv_specificity_mean": round(cs["specificity_mean"], 4),
                "cv_specificity_sd": round(cs["specificity_sd"], 4),
                "cv_f1_M_mean": round(cs["malignant_f1_mean"], 4),
                "cv_f1_M_sd": round(cs["malignant_f1_sd"], 4),
                "cv_roc_auc_mean": round(cs["roc_auc_mean"], 4),
                "cv_roc_auc_sd": round(cs["roc_auc_sd"], 4),
                "oof_roc_auc": round(om["roc_auc"], 4),
                "oof_tp": om["tp"],
                "oof_fn": om["fn"],
                "oof_tn": om["tn"],
                "oof_fp": om["fp"],
                "runtime_sec": r["runtime_seconds"],
                "warning_count": r["warning_count"],
                "status": r["status"],
            }
        )
    tab07 = pd.DataFrame(tab07_rows)
    tab07.to_csv(tables_dir / "TAB07_baseline_cv_comparison.csv", index=False)

    # Save TAB08: Per-fold detailed metrics (8 models x 5 folds = 40 rows)
    tab08_rows = []
    for r in results:
        for fm in r["fold_metrics"]:
            tab08_rows.append(
                {
                    "run_id": r["run_id"],
                    "model": r["display_name"],
                    "family": r["family"],
                    "fold": fm["fold"],
                    "n_val": fm["n_total"],
                    "tp": fm["tp"],
                    "fn": fm["fn"],
                    "tn": fm["tn"],
                    "fp": fm["fp"],
                    "accuracy": round(fm["accuracy"], 4),
                    "malignant_precision": round(fm["malignant_precision"], 4),
                    "malignant_recall_sensitivity": round(fm["malignant_recall_sensitivity"], 4),
                    "specificity": round(fm["specificity"], 4),
                    "malignant_f1": round(fm["malignant_f1"], 4),
                    "roc_auc": round(fm["roc_auc"], 4),
                }
            )
    pd.DataFrame(tab08_rows).to_csv(tables_dir / "TAB08_baseline_fold_metrics.csv", index=False)

    # Save models/registry/model_registry.csv (baseline development registry; no final persisted weights yet)
    reg_rows = []
    for r in results:
        reg_rows.append(
            {
                "ModelID": r["model_id"],
                "RunID": r["run_id"],
                "ModelName": r["display_name"],
                "Family": r["family"],
                "ProvisionalOwner": r["provisional_owner"],
                "PreprocessingBranch": r["preprocessing_branch"],
                "ConfigSHA256": r["config_sha256"],
                "SplitID": SPLIT_ID,
                "ProtocolID": PROTOCOL_ID,
                "Status": "baseline_cv_evaluated_only",
                "PersistedArtifactHash": "NOT_APPLICABLE_UNTIL_FREEZE",
                "IntendedUse": "CSE431 baseline CV comparison only (non-clinical)",
            }
        )
    pd.DataFrame(reg_rows).to_csv(registry_dir / "model_registry.csv", index=False)

    # Save JSON experiment ledger (aggregate metrics & metadata only — zero row-level predictions/IDs)
    serializable_runs = []
    for r in results:
        r_copy = {k: v for k, v in r.items() if k not in ("oof_scores", "oof_preds")}
        serializable_runs.append(r_copy)

    exp_payload = {
        "stage": "S04_BASELINES",
        "protocol_id": PROTOCOL_ID,
        "split_id": SPLIT_ID,
        "source_sha256": meta.source_sha256,
        "feature_contract_sha256": FEATURE_CONTRACT_SHA256,
        "split_manifest_sha256": bundle.manifest_sha256,
        "held_out_test_opened": False,
        "n_models": len(results),
        "n_families": len({r["family"] for r in results}),
        "environment": {
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
        "runs": serializable_runs,
    }
    (exp_dir / "s04_baseline_runs.json").write_text(
        json.dumps(exp_payload, indent=2), encoding="utf-8"
    )

    # Generate S04 comparison figures
    plot_fig07_metric_comparison(results, figures_dir / "FIG07_baseline_metric_comparison.png")
    plot_fig08_oof_roc_curves(results, bundle.y_train, figures_dir / "FIG08_baseline_oof_roc_curves.png")
    plot_fig09_oof_confusion_matrices(results, figures_dir / "FIG09_baseline_oof_confusion_matrices.png")

    sha_after = compute_sha256(raw_file)
    assert sha_before == sha_after == EXPECTED_WDBC_DATA_SHA256, "Raw file hash changed!"

    print("S04 Eight-Model Baseline Evaluation PASSED (Training-Only 5-Fold CV; Test Unopened).")
    print(tab07[["run_id", "model", "family", "cv_roc_auc_mean", "cv_recall_M_mean", "cv_specificity_mean", "cv_f1_M_mean", "oof_fn", "oof_fp", "warning_count"]].to_string(index=False))


if __name__ == "__main__":
    main()
