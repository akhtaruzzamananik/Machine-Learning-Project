"""Stage S07 Single Confirmatory Held-Out Test Evaluation (STEP-042 / STEP-043 / STEP-044).

Strict protocol guarantees:
- Reconfirms all cryptographic hashes (raw WDBC, SPLIT001 manifest, feature contract,
  and frozen pipeline joblib) before touching X_test.
- Runs inference ONLY on the locked held-out test partition (n_test = 114: 72 B, 42 M)
  using the exact frozen MOD-SVM-TUNE-01 pipeline at operating threshold 0.0.
- Verifies 0.0 exact score parity between direct joblib pipeline and BreastWisePredictor.
- Computes all six required CSE431 metrics, exact confusion counts, Wilson 95% CIs,
  and stratified bootstrap 95% CIs (B = 2000, seed = 42).
- Writes aggregate public reports/tables/figures (zero raw WDBC IDs) and keeps
  row-level predictions strictly inside Git-ignored data/processed/.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_curve

from src.data.load_wdbc import PREDICTOR_COLUMNS, load_wdbc_raw
from src.evaluation.metrics import (
    compute_binary_metrics,
    extract_positive_scores,
    predictions_from_scores,
)
from src.inference.predictor import (
    DEFAULT_ARTIFACT_PATH,
    DEFAULT_MANIFEST_PATH,
    load_frozen_predictor,
)
from src.preprocessing.contract import (
    CLASS_DISPLAY_NAMES,
    FEATURE_CONTRACT_SHA256,
    INVERSE_TARGET_MAPPING,
)
from src.preprocessing.split import create_locked_split

matplotlib.use("Agg")

RAW_WDBC_FILE = REPO_ROOT / "data" / "raw" / "extracted" / "wdbc.data"
SPLIT_MANIFEST_FILE = REPO_ROOT / "data" / "processed" / "split_SPLIT001_manifest.csv"
PRIVATE_PRED_PATH = REPO_ROOT / "data" / "processed" / "s07_final_test_predictions_private.csv"

EVAL_DIR = REPO_ROOT / "reports" / "evaluation"
TABLES_DIR = REPO_ROOT / "reports" / "tables"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"

EVAL_JSON_PATH = EVAL_DIR / "EVAL_FINAL_TEST_S07.json"
TAB12_PATH = TABLES_DIR / "TAB12_final_heldout_test_metrics.csv"
TAB13_PATH = TABLES_DIR / "TAB13_final_test_error_summary.csv"
FIG13_PATH = FIGURES_DIR / "FIG13_final_test_confusion_and_roc.png"
FIG14_PATH = FIGURES_DIR / "FIG14_cv_vs_final_test_comparison.png"

BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 42


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _git_head_short() -> str:
    try:
        out = subprocess.check_output(
            [
                "git",
                "-c",
                f"safe.directory={REPO_ROOT.as_posix()}",
                "rev-parse",
                "--short",
                "HEAD",
            ],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute exact 95% Wilson score binomial confidence interval."""
    if total <= 0:
        return (float("nan"), float("nan"))
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def stratified_bootstrap_cis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    score_type: str,
    n_boot: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, float]]:
    """Compute stratified nonparametric percentile 95% CIs across all 6 metrics."""
    rng = np.random.default_rng(seed)
    idx_neg = np.where(y_true == 0)[0]
    idx_pos = np.where(y_true == 1)[0]

    metric_keys = (
        "accuracy",
        "malignant_precision",
        "malignant_recall_sensitivity",
        "specificity",
        "malignant_f1",
        "roc_auc",
    )
    samples: dict[str, list[float]] = {k: [] for k in metric_keys}

    for _ in range(n_boot):
        b_neg = rng.choice(idx_neg, size=len(idx_neg), replace=True)
        b_pos = rng.choice(idx_pos, size=len(idx_pos), replace=True)
        b_idx = np.concatenate([b_neg, b_pos])
        m = compute_binary_metrics(
            y_true[b_idx],
            y_pred[b_idx],
            y_score[b_idx],
            threshold=threshold,
            score_type=score_type,
        )
        for k in metric_keys:
            val = float(m[k])
            if np.isfinite(val):
                samples[k].append(val)

    out: dict[str, dict[str, float]] = {}
    for k in metric_keys:
        arr = np.asarray(samples[k], dtype="float64")
        out[k] = {
            "ci95_low": round(float(np.percentile(arr, 2.5)), 6),
            "ci95_high": round(float(np.percentile(arr, 97.5)), 6),
            "boot_mean": round(float(np.mean(arr)), 6),
            "boot_sd": round(float(np.std(arr, ddof=1)), 6),
            "n_valid_resamples": int(len(arr)),
        }
    return out


def _plot_fig13_confusion_roc_margins(
    metrics: dict[str, Any],
    boot_cis: dict[str, dict[str, float]],
    y_test: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    model_id: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Confusion Matrix
    ax = axes[0]
    cm = np.array(
        [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]],
        dtype=int,
    )
    row_totals = cm.sum(axis=1, keepdims=True)
    cm_pct = cm / row_totals * 100.0
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(int(cm.max()), 1))
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted\nBenign (0)", "Predicted\nMalignant (1)"], fontsize=9.5)
    ax.set_yticklabels(["Actual\nBenign (0)", "Actual\nMalignant (1)"], fontsize=9.5)
    ax.set_title("A. Held-Out Confusion Matrix (n = 114)", fontsize=11, fontweight="bold", pad=10)
    cell_tags = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            txt_color = "#FFFFFF" if cm[i, j] > cm.max() * 0.55 else "#0F172A"
            ax.text(
                j,
                i,
                f"{cell_tags[i][j]} = {cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=10.5,
                fontweight="bold",
            )
    ax.set_xlabel(f"Threshold = {threshold:.1f} (Uncalibrated SVM Margin)", fontsize=8.8, labelpad=8)

    # Panel B: ROC Curve
    ax = axes[1]
    fpr, tpr, _ = roc_curve(y_test, y_score)
    auc_val = metrics["roc_auc"]
    auc_lo = boot_cis["roc_auc"]["ci95_low"]
    auc_hi = boot_cis["roc_auc"]["ci95_high"]
    ax.plot(
        fpr,
        tpr,
        color="#4F46E5",
        linewidth=2.5,
        label=f"{model_id}\nROC-AUC = {auc_val:.4f} (95% CI: {auc_lo:.4f}–{auc_hi:.4f})",
    )
    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.2, label="Random Baseline (0.50)")
    # Mark operating point
    op_fpr = metrics["fp"] / metrics["n_benign"]
    op_tpr = metrics["tp"] / metrics["n_malignant"]
    ax.scatter(
        [op_fpr],
        [op_tpr],
        color="#E11D48",
        s=65,
        zorder=5,
        label=f"Frozen Op. Point (t=0.0): TPR={op_tpr:.3f}, FPR={op_fpr:.3f}",
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=9.5)
    ax.set_ylabel("True Positive Rate (Malignant Recall)", fontsize=9.5)
    ax.set_title("B. Held-Out ROC Curve (n = 114)", fontsize=11, fontweight="bold", pad=10)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Panel C: Decision Margin Distribution
    ax = axes[2]
    benign_scores = y_score[y_test == 0]
    malignant_scores = y_score[y_test == 1]
    bins = np.linspace(float(y_score.min()) - 0.3, float(y_score.max()) + 0.3, 24)
    ax.hist(
        benign_scores,
        bins=bins,
        alpha=0.72,
        color="#0D9488",
        edgecolor="#FFFFFF",
        label=f"Actual Benign (n={len(benign_scores)})",
    )
    ax.hist(
        malignant_scores,
        bins=bins,
        alpha=0.72,
        color="#E11D48",
        edgecolor="#FFFFFF",
        label=f"Actual Malignant (n={len(malignant_scores)})",
    )
    ax.axvline(
        threshold,
        color="#0F172A",
        linestyle="--",
        linewidth=1.8,
        label=f"Frozen Threshold ({threshold:.1f})",
    )
    ax.set_xlabel("Uncalibrated SVM Decision Margin", fontsize=9.5)
    ax.set_ylabel("Record Count", fontsize=9.5)
    ax.set_title("C. Held-Out Margin Separation (n = 114)", fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.suptitle(
        f"BreastWise AI — Final Held-Out Test Evaluation ({model_id} · SPLIT001 Test Partition, n = 114)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG13_PATH, dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _plot_fig14_cv_vs_test(
    cv_metrics: dict[str, float],
    test_metrics: dict[str, Any],
    wilson_cis: dict[str, tuple[float, float] | list[float]],
    boot_cis: dict[str, dict[str, float]],
    model_id: str,
) -> None:
    specs = [
        ("Accuracy", "accuracy_mean", "accuracy_sd", "accuracy", "wilson"),
        ("Precision (M)", "malignant_precision_mean", "malignant_precision_sd", "malignant_precision", "wilson"),
        ("Recall / Sens. (M)", "malignant_recall_sensitivity_mean", "malignant_recall_sensitivity_sd", "malignant_recall_sensitivity", "wilson"),
        ("Specificity (B)", "specificity_mean", "specificity_sd", "specificity", "wilson"),
        ("F1-Score (M)", "malignant_f1_mean", "malignant_f1_sd", "malignant_f1", "boot"),
        ("ROC-AUC", "roc_auc_mean", "roc_auc_sd", "roc_auc", "boot"),
    ]
    labels = [s[0] for s in specs]
    cv_vals = [float(cv_metrics[s[1]]) for s in specs]
    cv_sds = [float(cv_metrics[s[2]]) for s in specs]
    # Cap upper CV SD visual bar at 1.000 since metrics are bounded in [0, 1]
    cv_err_lo = [min(sd, val) for val, sd in zip(cv_vals, cv_sds)]
    cv_err_hi = [min(sd, 1.0 - val) for val, sd in zip(cv_vals, cv_sds)]

    test_vals = [float(test_metrics[s[3]]) for s in specs]
    test_err_lo: list[float] = []
    test_err_hi: list[float] = []
    for s, val in zip(specs, test_vals):
        if s[4] == "wilson":
            lo, hi = float(wilson_cis[s[3]][0]), float(wilson_cis[s[3]][1])
        else:
            lo, hi = float(boot_cis[s[3]]["ci95_low"]), float(boot_cis[s[3]]["ci95_high"])
        test_err_lo.append(max(0.0, val - lo))
        test_err_hi.append(max(0.0, hi - val))

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(12.0, 5.6), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    b1 = ax.bar(
        x - width / 2,
        cv_vals,
        width,
        yerr=[cv_err_lo, cv_err_hi],
        capsize=4,
        ecolor="#312E81",
        color="#6366F1",
        alpha=0.88,
        edgecolor="none",
        label="Training 5-Fold CV Mean ± 1 SD (n_train = 455; capped at 1.00)",
    )
    b2 = ax.bar(
        x + width / 2,
        test_vals,
        width,
        yerr=[test_err_lo, test_err_hi],
        capsize=4,
        ecolor="#134E4A",
        color="#0D9488",
        alpha=0.92,
        edgecolor="none",
        label="Final Held-Out Test + 95% CI (n_test = 114; Wilson for rates, Bootstrap for F1/AUC)",
    )

    for bar, up_err in zip(b1, cv_err_hi):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + up_err + 0.0055,
            f"{h:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#312E81",
        )
    for bar, up_err in zip(b2, test_err_hi):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + up_err + 0.0055,
            f"{h:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#0F766E",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.6, fontweight="bold")
    ax.set_ylim(0.84, 1.045)
    ax.set_yticks([0.85, 0.875, 0.90, 0.925, 0.95, 0.975, 1.00])
    ax.set_ylabel("Metric Value", fontsize=10)
    ax.set_title(
        f"Generalization Check: Training 5-Fold CV vs. Final Held-Out Test ({model_id})",
        fontsize=12.2,
        fontweight="bold",
        pad=14,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG14_PATH, dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Strict STEP-042 freeze hash reconfirmation before opening X_test
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("model_id") != "MOD-SVM-TUNE-01":
        raise RuntimeError(f"Unexpected frozen model_id: {manifest.get('model_id')}")

    wdbc_sha = _sha256_file(RAW_WDBC_FILE)
    split_sha = _sha256_file(SPLIT_MANIFEST_FILE)
    artifact_sha = _sha256_file(DEFAULT_ARTIFACT_PATH)

    assert wdbc_sha == manifest["source_sha256"], "Raw WDBC SHA-256 mismatch!"
    assert split_sha == manifest["split_manifest_sha256"], "SPLIT001 manifest SHA-256 mismatch!"
    assert FEATURE_CONTRACT_SHA256 == manifest["feature_contract_sha256"], "Feature contract SHA-256 mismatch!"
    assert artifact_sha == manifest["artifact_sha256"], "Frozen pipeline SHA-256 mismatch!"

    # 2. Load raw verified WDBC and locked SPLIT001 (verify exact disjointness & counts)
    raw_df, raw_meta = load_wdbc_raw(RAW_WDBC_FILE, verify_hash=True)
    bundle = create_locked_split(raw_df, source_sha256=raw_meta.source_sha256)
    manifest_df = pd.read_csv(SPLIT_MANIFEST_FILE)

    test_manifest_rows = manifest_df.loc[manifest_df["partition"] == "test"].reset_index(drop=True)
    assert len(bundle.X_test) == 114, f"Expected 114 test rows, got {len(bundle.X_test)}"
    assert len(test_manifest_rows) == 114, "Manifest test row count mismatch."
    assert set(bundle.train_indices).isdisjoint(set(bundle.test_indices)), "Train/test index overlap!"
    assert np.array_equal(np.sort(bundle.test_indices), np.sort(test_manifest_rows["row_index"].to_numpy())), (
        "Reconstructed test indices do not match locked SPLIT001 manifest!"
    )

    X_test = bundle.X_test.reset_index(drop=True)
    y_test = np.asarray(bundle.y_test, dtype="int64")
    assert int((y_test == 0).sum()) == 72 and int((y_test == 1).sum()) == 42

    # 3. Load frozen pipeline via BOTH direct joblib and BreastWisePredictor (verify 0.0 parity)
    predictor = load_frozen_predictor()
    direct_pipeline = joblib.load(DEFAULT_ARTIFACT_PATH)

    threshold = float(manifest["operating_threshold"])
    y_score, score_type, default_threshold = extract_positive_scores(direct_pipeline, X_test)
    assert score_type == manifest["score_type"]
    assert math.isclose(default_threshold, threshold, abs_tol=1e-12)
    y_pred = predictions_from_scores(y_score, threshold)

    wrapped_preds = predictor.predict_dataframe(X_test, allow_column_reorder=False)
    parity_max_diff = max(abs(w["score"] - float(s)) for w, s in zip(wrapped_preds, y_score))
    parity_preds_exact = [w["predicted_class_int"] for w in wrapped_preds] == [int(p) for p in y_pred]
    assert parity_preds_exact and parity_max_diff == 0.0, (
        f"Direct vs wrapper test parity failed! diff={parity_max_diff}"
    )

    # 4. Compute canonical metrics + Wilson 95% CIs + Stratified Bootstrap 95% CIs
    metrics = compute_binary_metrics(
        y_true=y_test,
        y_pred=y_pred,
        y_score=y_score,
        threshold=threshold,
        score_type=score_type,
    )
    wilson_cis = {
        "accuracy": wilson_ci(metrics["tp"] + metrics["tn"], metrics["n_total"]),
        "malignant_precision": wilson_ci(metrics["tp"], metrics["tp"] + metrics["fp"]),
        "malignant_recall_sensitivity": wilson_ci(metrics["tp"], metrics["n_malignant"]),
        "specificity": wilson_ci(metrics["tn"], metrics["n_benign"]),
    }
    boot_cis = stratified_bootstrap_cis(
        y_true=y_test,
        y_pred=y_pred,
        y_score=y_score,
        threshold=threshold,
        score_type=score_type,
    )

    # 5. Non-identifying error analysis (NO raw WDBC patient IDs in public outputs!)
    error_rows: list[dict[str, Any]] = []
    for test_pos in range(len(y_test)):
        yt = int(y_test[test_pos])
        yp = int(y_pred[test_pos])
        if yt != yp:
            err_type = "False Negative (M predicted B)" if yt == 1 else "False Positive (B predicted M)"
            exp = predictor.explain_single_perturbation(X_test.iloc[test_pos].to_dict())
            top3 = "; ".join(
                f"{c['feature']} ({c['delta_margin']:+.3f})"
                for c in exp["contributions"][:3]
            )
            error_rows.append(
                {
                    "test_pos": test_pos,
                    "error_type": err_type,
                    "true_label": INVERSE_TARGET_MAPPING[yt],
                    "predicted_label": INVERSE_TARGET_MAPPING[yp],
                    "decision_margin": round(float(y_score[test_pos]), 6),
                    "distance_from_threshold": round(abs(float(y_score[test_pos]) - threshold), 6),
                    "top_3_perturbation_drivers": top3,
                }
            )

    # Save private row-level test predictions strictly inside Git-ignored data/processed/
    private_df = pd.DataFrame(
        {
            "test_pos": np.arange(len(y_test), dtype="int64"),
            "orig_row_index": bundle.test_indices,
            "true_int": y_test,
            "true_label": [INVERSE_TARGET_MAPPING[int(v)] for v in y_test],
            "pred_int": y_pred,
            "pred_label": [INVERSE_TARGET_MAPPING[int(v)] for v in y_pred],
            "decision_margin": y_score,
            "correct": (y_test == y_pred),
        }
    )
    private_df.to_csv(PRIVATE_PRED_PATH, index=False)

    # 6. Build public TAB12 (Final Test Metrics vs CV) & TAB13 (Non-identifying Error Summary)
    cv_m = manifest["selection_rationale"]["selected_cv_metrics"]
    tab12_rows = [
        {
            "metric": "Accuracy",
            "denominator": f"{metrics['tp'] + metrics['tn']}/{metrics['n_total']}",
            "train_5fold_cv": f"{cv_m['accuracy_mean']:.4f} ± {cv_m['accuracy_sd']:.4f}",
            "final_test_value": round(metrics["accuracy"], 6),
            "wilson_95ci": f"[{wilson_cis['accuracy'][0]:.4f}, {wilson_cis['accuracy'][1]:.4f}]",
            "bootstrap_95ci": f"[{boot_cis['accuracy']['ci95_low']:.4f}, {boot_cis['accuracy']['ci95_high']:.4f}]",
            "delta_test_minus_cv": round(metrics["accuracy"] - cv_m["accuracy_mean"], 6),
        },
        {
            "metric": "Malignant Precision",
            "denominator": f"{metrics['tp']}/{metrics['tp'] + metrics['fp']}",
            "train_5fold_cv": f"{cv_m['malignant_precision_mean']:.4f} ± {cv_m['malignant_precision_sd']:.4f}",
            "final_test_value": round(metrics["malignant_precision"], 6),
            "wilson_95ci": f"[{wilson_cis['malignant_precision'][0]:.4f}, {wilson_cis['malignant_precision'][1]:.4f}]",
            "bootstrap_95ci": f"[{boot_cis['malignant_precision']['ci95_low']:.4f}, {boot_cis['malignant_precision']['ci95_high']:.4f}]",
            "delta_test_minus_cv": round(metrics["malignant_precision"] - cv_m["malignant_precision_mean"], 6),
        },
        {
            "metric": "Malignant Recall / Sensitivity",
            "denominator": f"{metrics['tp']}/{metrics['n_malignant']}",
            "train_5fold_cv": f"{cv_m['malignant_recall_sensitivity_mean']:.4f} ± {cv_m['malignant_recall_sensitivity_sd']:.4f}",
            "final_test_value": round(metrics["malignant_recall_sensitivity"], 6),
            "wilson_95ci": f"[{wilson_cis['malignant_recall_sensitivity'][0]:.4f}, {wilson_cis['malignant_recall_sensitivity'][1]:.4f}]",
            "bootstrap_95ci": f"[{boot_cis['malignant_recall_sensitivity']['ci95_low']:.4f}, {boot_cis['malignant_recall_sensitivity']['ci95_high']:.4f}]",
            "delta_test_minus_cv": round(metrics["malignant_recall_sensitivity"] - cv_m["malignant_recall_sensitivity_mean"], 6),
        },
        {
            "metric": "Specificity (Benign Recall)",
            "denominator": f"{metrics['tn']}/{metrics['n_benign']}",
            "train_5fold_cv": f"{cv_m['specificity_mean']:.4f} ± {cv_m['specificity_sd']:.4f}",
            "final_test_value": round(metrics["specificity"], 6),
            "wilson_95ci": f"[{wilson_cis['specificity'][0]:.4f}, {wilson_cis['specificity'][1]:.4f}]",
            "bootstrap_95ci": f"[{boot_cis['specificity']['ci95_low']:.4f}, {boot_cis['specificity']['ci95_high']:.4f}]",
            "delta_test_minus_cv": round(metrics["specificity"] - cv_m["specificity_mean"], 6),
        },
        {
            "metric": "Malignant F1-Score",
            "denominator": f"TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']}",
            "train_5fold_cv": f"{cv_m['malignant_f1_mean']:.4f} ± {cv_m['malignant_f1_sd']:.4f}",
            "final_test_value": round(metrics["malignant_f1"], 6),
            "wilson_95ci": "N/A (harmonic ratio)",
            "bootstrap_95ci": f"[{boot_cis['malignant_f1']['ci95_low']:.4f}, {boot_cis['malignant_f1']['ci95_high']:.4f}]",
            "delta_test_minus_cv": round(metrics["malignant_f1"] - cv_m["malignant_f1_mean"], 6),
        },
        {
            "metric": "ROC-AUC (Continuous Margin)",
            "denominator": f"n_M={metrics['n_malignant']}, n_B={metrics['n_benign']}",
            "train_5fold_cv": f"{cv_m['roc_auc_mean']:.4f} ± {cv_m['roc_auc_sd']:.4f}",
            "final_test_value": round(metrics["roc_auc"], 6),
            "wilson_95ci": "N/A (rank metric)",
            "bootstrap_95ci": f"[{boot_cis['roc_auc']['ci95_low']:.4f}, {boot_cis['roc_auc']['ci95_high']:.4f}]",
            "delta_test_minus_cv": round(metrics["roc_auc"] - cv_m["roc_auc_mean"], 6),
        },
    ]
    pd.DataFrame(tab12_rows).to_csv(TAB12_PATH, index=False)

    if error_rows:
        pd.DataFrame(error_rows).to_csv(TAB13_PATH, index=False)
    else:
        pd.DataFrame(
            columns=[
                "test_pos",
                "error_type",
                "true_label",
                "predicted_label",
                "decision_margin",
                "distance_from_threshold",
                "top_3_perturbation_drivers",
            ]
        ).to_csv(TAB13_PATH, index=False)

    # 7. Generate publication figures FIG13 & FIG14
    _plot_fig13_confusion_roc_margins(
        metrics=metrics,
        boot_cis=boot_cis,
        y_test=y_test,
        y_score=y_score,
        threshold=threshold,
        model_id=manifest["model_id"],
    )
    _plot_fig14_cv_vs_test(
        cv_metrics=cv_m,
        test_metrics=metrics,
        wilson_cis=wilson_cis,
        boot_cis=boot_cis,
        model_id=manifest["model_id"],
    )

    # 8. Save canonical JSON report
    fpr_arr, tpr_arr, _ = roc_curve(y_test, y_score)
    eval_utc = datetime.now(timezone.utc).isoformat()
    report = {
        "evaluation_id": "EVAL_FINAL_TEST_S07",
        "generated_utc": eval_utc,
        "git_head_short": _git_head_short(),
        "protocol_id": manifest["protocol_id"],
        "freeze_id": manifest["freeze_id"],
        "split_id": manifest["split_id"],
        "partition": "held_out_test_only",
        "single_confirmatory_run": True,
        "model_modified_after_test": False,
        "threshold_modified_after_test": False,
        "model_id": manifest["model_id"],
        "display_name": manifest["display_name"],
        "family": manifest["family"],
        "preprocessing_branch": manifest["preprocessing_branch"],
        "estimator_params": manifest["estimator_params"],
        "hashes_verified_pre_test": {
            "source_sha256": wdbc_sha,
            "split_manifest_sha256": split_sha,
            "feature_contract_sha256": FEATURE_CONTRACT_SHA256,
            "artifact_sha256": artifact_sha,
        },
        "direct_vs_wrapper_parity": {
            "preds_identical": parity_preds_exact,
            "max_score_abs_diff": parity_max_diff,
        },
        "test_metrics": {
            **metrics,
            "accuracy": round(metrics["accuracy"], 6),
            "malignant_precision": round(metrics["malignant_precision"], 6),
            "malignant_recall_sensitivity": round(metrics["malignant_recall_sensitivity"], 6),
            "specificity": round(metrics["specificity"], 6),
            "malignant_f1": round(metrics["malignant_f1"], 6),
            "roc_auc": round(metrics["roc_auc"], 6),
        },
        "wilson_95ci": {
            k: [round(v[0], 6), round(v[1], 6)] for k, v in wilson_cis.items()
        },
        "bootstrap_95ci": {
            "method": "stratified_nonparametric_percentile",
            "n_resamples": BOOTSTRAP_REPS,
            "random_seed": BOOTSTRAP_SEED,
            "intervals": boot_cis,
        },
        "margin_summary": {
            "benign_min": round(float(y_score[y_test == 0].min()), 6),
            "benign_median": round(float(np.median(y_score[y_test == 0])), 6),
            "benign_max": round(float(y_score[y_test == 0].max()), 6),
            "malignant_min": round(float(y_score[y_test == 1].min()), 6),
            "malignant_median": round(float(np.median(y_score[y_test == 1])), 6),
            "malignant_max": round(float(y_score[y_test == 1].max()), 6),
        },
        "roc_curve_points": {
            "fpr": [round(float(x), 6) for x in fpr_arr],
            "tpr": [round(float(y), 6) for y in tpr_arr],
        },
        "error_cases_non_identifying": error_rows,
        "training_5fold_cv_reference": cv_m,
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "joblib_version": joblib.__version__,
        },
        "caveats": [
            "Held-out evaluation covers n_test = 114 records (72 Benign, 42 Malignant) from a single historical 1990s FNA cohort; wide binomial confidence intervals reflect finite sample uncertainty.",
            "Outputs are uncalibrated RBF-SVM decision_function margins around 0.0, not calibrated clinical cancer probabilities.",
            "This evaluation does not establish clinical validity, diagnostic safety, or external generalization across institutions or imaging modalities.",
        ],
    }
    EVAL_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    eval_json_sha = _sha256_file(EVAL_JSON_PATH)

    # 9. Update freeze_manifest.json to record that the single held-out test run is now complete
    #    (frozen pipeline .joblib file itself is NEVER altered)
    manifest["held_out_test_opened"] = True
    manifest["final_evaluation"] = {
        "evaluation_id": "EVAL_FINAL_TEST_S07",
        "evaluated_utc": eval_utc,
        "eval_report_path": "reports/evaluation/EVAL_FINAL_TEST_S07.json",
        "eval_report_sha256": eval_json_sha,
        "n_test": metrics["n_total"],
        "tp": metrics["tp"],
        "fn": metrics["fn"],
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "accuracy": round(metrics["accuracy"], 6),
        "malignant_precision": round(metrics["malignant_precision"], 6),
        "malignant_recall_sensitivity": round(metrics["malignant_recall_sensitivity"], 6),
        "specificity": round(metrics["specificity"], 6),
        "malignant_f1": round(metrics["malignant_f1"], 6),
        "roc_auc": round(metrics["roc_auc"], 6),
    }
    DEFAULT_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Verify frozen pipeline file hash remained completely untouched
    assert _sha256_file(DEFAULT_ARTIFACT_PATH) == artifact_sha

    print("FINAL_TEST_COMPLETE: EVAL_FINAL_TEST_S07")
    print(f"MODEL: {manifest['model_id']} | ARTIFACT_SHA256: {artifact_sha[:12]}...")
    print(
        f"CONFUSION (n={metrics['n_total']}): "
        f"TP={metrics['tp']}, FN={metrics['fn']}, TN={metrics['tn']}, FP={metrics['fp']}"
    )
    print(f"Accuracy:    {metrics['accuracy']:.4f} (Wilson 95% CI: {wilson_cis['accuracy'][0]:.4f}–{wilson_cis['accuracy'][1]:.4f})")
    print(f"Precision M: {metrics['malignant_precision']:.4f} (Wilson 95% CI: {wilson_cis['malignant_precision'][0]:.4f}–{wilson_cis['malignant_precision'][1]:.4f})")
    print(f"Recall M:    {metrics['malignant_recall_sensitivity']:.4f} (Wilson 95% CI: {wilson_cis['malignant_recall_sensitivity'][0]:.4f}–{wilson_cis['malignant_recall_sensitivity'][1]:.4f})")
    print(f"Specificity: {metrics['specificity']:.4f} (Wilson 95% CI: {wilson_cis['specificity'][0]:.4f}–{wilson_cis['specificity'][1]:.4f})")
    print(f"F1 (M):      {metrics['malignant_f1']:.4f} (Boot 95% CI: {boot_cis['malignant_f1']['ci95_low']:.4f}–{boot_cis['malignant_f1']['ci95_high']:.4f})")
    print(f"ROC-AUC:     {metrics['roc_auc']:.4f} (Boot 95% CI: {boot_cis['roc_auc']['ci95_low']:.4f}–{boot_cis['roc_auc']['ci95_high']:.4f})")
    print(f"ERROR_CASES: {len(error_rows)}")
    for er in error_rows:
        print("  ", er)


if __name__ == "__main__":
    main()
