"""Reproducible S05 runner: 3-model CV tuning, XAI (SHAP + Permutation), and G06 freeze.

Usage:
    python src/models/run_s05_tuning_and_xai.py

Steps executed strictly on locked training data (X_train, y_train; n = 455):
1. STEP-027–031: Tune SVM, Random Forest, and MLP via GridSearchCV (5-fold CV),
   preserve every trial in CSV, check boundary hits, and consolidate Before/After.
2. STEP-034: Select candidate deterministically across all 11 development candidates
   (8 baselines + 3 tuned) without opening held-out test records (n = 114).
3. STEP-035: Fit selected pipeline on X_train, package to joblib, verify SHA-256 &
   reload parity, and write G06 freeze manifest.
4. STEP-032–033: Run Global (Permutation Importance + SHAP) and Local (Benign,
   Malignant, Borderline/Error OOF cases) XAI on the selected pipeline.
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.base import clone

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.load_wdbc import EXPECTED_WDBC_DATA_SHA256, compute_sha256, load_wdbc_raw
from src.explainability.xai import compute_xai_evidence
from src.models.baselines import BASELINE_BY_KEY, BASELINE_SPECS, evaluate_baseline_cv
from src.models.freeze import (
    compute_sha256 as _unused_sha,
    freeze_and_package_pipeline,
    select_candidate_from_cv,
)
from src.models.tuning import (
    TUNING_SPECS,
    build_tuned_pipeline,
    run_tuning_experiment,
)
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


def plot_fig10_tuning_before_after(
    baseline_map: dict[str, dict[str, Any]],
    tuned_results: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """FIG10: Before vs After CV tuning comparison across ROC-AUC, Malignant Recall, and F1."""
    models = [t["display_name"] for t in tuned_results]
    x = np.arange(len(models))
    width = 0.34

    metrics = [
        ("roc_auc", "ROC-AUC (Continuous Score)"),
        ("malignant_recall_sensitivity", "Malignant Recall / Sensitivity"),
        ("malignant_f1", "Malignant F1-Score"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.9))
    for ax, (mkey, title) in zip(axes, metrics):
        b_means = [baseline_map[t["model_key"]]["cv_summary"][f"{mkey}_mean"] for t in tuned_results]
        b_sds = [baseline_map[t["model_key"]]["cv_summary"][f"{mkey}_sd"] for t in tuned_results]
        t_means = [t["cv_summary"][f"{mkey}_mean"] for t in tuned_results]
        t_sds = [t["cv_summary"][f"{mkey}_sd"] for t in tuned_results]

        bars_b = ax.bar(
            x - width / 2, b_means, width, yerr=b_sds, capsize=3.5,
            color="#718096", edgecolor="#1A202C", linewidth=0.7, label="Baseline (S04)",
        )
        bars_t = ax.bar(
            x + width / 2, t_means, width, yerr=t_sds, capsize=3.5,
            color="#2B6CB0", edgecolor="#1A202C", linewidth=0.7, label="Tuned (5-fold GridSearchCV)",
        )
        for bar, mv, sd in zip(bars_b, b_means, b_sds):
            ax.text(bar.get_x() + bar.get_width() / 2, mv + sd + 0.0025, f"{mv:.3f}", ha="center", va="bottom", fontsize=7.8)
        for bar, mv, sd in zip(bars_t, t_means, t_sds):
            ax.text(bar.get_x() + bar.get_width() / 2, mv + sd + 0.0025, f"{mv:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(["SVM", "Random\nForest", "MLP\nClassifier"], fontsize=9.2)
        ax.set_ylim(0.86, 1.038)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("5-fold CV score (mean ± 1 SD)")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=2, frameon=True)
    fig.suptitle(
        "Figure 1: Baseline vs Tuned 5-Fold CV Performance (Training Partition Only, n = 455)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.01,
        "All hyperparameter searches executed strictly inside training-only 5-fold StratifiedKFold CV (seed=42); held-out test (n=114) unopened.",
        ha="center",
        fontsize=8.2,
        color="#4A5568",
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.87])
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig11_global_xai(
    xai_res: dict[str, Any],
    model_display_name: str,
    out_path: Path,
) -> None:
    """FIG11: Global XAI comparison — Top 15 features by Mean |SHAP| and Permutation Importance."""
    gdf = xai_res["global_importance_df"]
    top_shap = gdf.sort_values("mean_abs_shap", ascending=False).head(15)
    top_perm = gdf.sort_values("perm_importance_mean", ascending=False).head(15)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.4))

    y1 = np.arange(len(top_shap))
    ax1.barh(
        y1,
        top_shap["mean_abs_shap"],
        height=0.62,
        color="#2B6CB0",
        edgecolor="#1A202C",
        linewidth=0.6,
    )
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
    ax2.barh(
        y2,
        top_perm["perm_importance_mean"],
        xerr=top_perm["perm_importance_std"],
        height=0.62,
        color="#6B46C1",
        edgecolor="#1A202C",
        linewidth=0.6,
        capsize=3.0,
    )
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

    fig.suptitle(
        f"Figure 2: Global Explainability — {model_display_name} (Training Reference Only, n_eval = {xai_res['n_global_eval']})",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Attributions reflect how the fitted pipeline weighs predictors on training records; correlated geometric features share credit and do not imply clinical causality.",
        ha="center",
        fontsize=8.1,
        color="#4A5568",
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.93])
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig12_local_xai(
    xai_res: dict[str, Any],
    model_display_name: str,
    out_path: Path,
) -> None:
    """FIG12: Local SHAP contribution plots for Benign, Malignant, and Borderline/Error cases."""
    cases = xai_res["local_cases"]
    n_cases = len(cases)
    fig, axes = plt.subplots(1, n_cases, figsize=(5.6 * n_cases, 5.8))
    if n_cases == 1:
        axes = [axes]

    short_titles = {
        "canonical_benign": "Canonical Benign (B) Case",
        "canonical_malignant": "Canonical Malignant (M) Case",
        "borderline_error": "OOF Error Case (False Positive)",
        "borderline_nearest_threshold": "Borderline Training Case",
    }

    for ax, case in zip(axes, cases):
        top10 = case["contributions_sorted"][:10][::-1]
        feats = [f"{r['feature']} ({r['feature_value']:.3g})" for r in top10]
        vals = [r["shap_value"] for r in top10]
        colors = ["#C53030" if v > 0 else "#2B6CB0" for v in vals]

        y = np.arange(len(feats))
        ax.barh(y, vals, height=0.62, color=colors, edgecolor="#1A202C", linewidth=0.6)
        ax.axvline(0.0, color="#1A202C", linewidth=1.0)
        max_abs = max(abs(v) for v in vals) if vals else 0.1
        ax.set_xlim(-max_abs * 1.42, max_abs * 1.42)
        for i, v in enumerate(vals):
            offset = max_abs * 0.04 if v >= 0 else -max_abs * 0.04
            ha = "left" if v >= 0 else "right"
            ax.text(v + offset, i, f"{v:+.3f}", va="center", ha=ha, fontsize=7.8, fontweight="bold")

        ax.set_yticks(y)
        ax.set_yticklabels(feats, fontsize=8.2)
        ax.set_xlabel("SHAP (+ Malignant, - Benign)", fontsize=9.2)
        title_head = short_titles.get(case["case_role"], case["case_label"])
        ax.set_title(
            f"{title_head}\nTrue={case['true_label']} | OOF Pred={case['oof_pred_label']} (Score={case['oof_score']:.4f})",
            fontsize=9.2,
            fontweight="bold",
        )
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"Figure 3: Local SHAP Explanations on Training OOF Cases — {model_display_name} (Base Value = {xai_res['shap_base_value']:.3f})",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Cases selected deterministically from training OOF predictions (never held-out test); raw IDs omitted. Model behavior explanation only.",
        ha="center",
        fontsize=8.1,
        color="#4A5568",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    raw_file = REPO_ROOT / "data" / "raw" / "extracted" / "wdbc.data"
    exp_dir = REPO_ROOT / "reports" / "experiments"
    xai_dir = REPO_ROOT / "reports" / "explainability"
    tables_dir = REPO_ROOT / "reports" / "tables"
    figures_dir = REPO_ROOT / "reports" / "figures"
    registry_dir = REPO_ROOT / "models" / "registry"
    frozen_dir = REPO_ROOT / "models" / "frozen"
    for d in (exp_dir, xai_dir, tables_dir, figures_dir, registry_dir, frozen_dir):
        d.mkdir(parents=True, exist_ok=True)

    sha_before = compute_sha256(raw_file)
    df, meta = load_wdbc_raw(raw_file, verify_hash=True)
    bundle = create_locked_split(df, source_sha256=meta.source_sha256)

    # 1. Baseline reference on X_train only
    baseline_results = []
    baseline_map: dict[str, dict[str, Any]] = {}
    for spec in BASELINE_SPECS:
        bres = evaluate_baseline_cv(spec, bundle.X_train, bundle.y_train)
        bres["estimator_class_name"] = spec.estimator_class.__name__
        bres["estimator_params"] = spec.init_params
        baseline_results.append(bres)
        baseline_map[spec.model_key] = bres

    # 2. Tune 3 distinct models on X_train only (STEP-027 to STEP-030)
    tuned_results = []
    for tspec in TUNING_SPECS:
        tres = run_tuning_experiment(tspec, bundle.X_train, bundle.y_train)
        tres["model_id"] = tres["tuned_model_id"]
        tres["estimator_class_name"] = tspec.estimator_class.__name__
        tres["estimator_params"] = tres["best_params_estimator"]
        tuned_results.append(tres)

        # Preserve EVERY candidate trial in CSV
        trials_out = exp_dir / f"s05_tuning_trials_{tspec.model_key}.csv"
        tres["trials_df"].to_csv(trials_out, index=False)

    # 3. Consolidate Before vs After comparison (TAB09) & All 11 Candidates (TAB10)
    tab09_rows = []
    for t in tuned_results:
        b = baseline_map[t["model_key"]]
        bcs, tcs = b["cv_summary"], t["cv_summary"]
        bom, tom = b["oof_metrics"], t["oof_metrics"]
        tab09_rows.append(
            {
                "exp_id": t["exp_id"],
                "model": t["display_name"],
                "family": t["family"],
                "n_candidates": t["n_candidates"],
                "baseline_roc_auc": round(bcs["roc_auc_mean"], 4),
                "tuned_roc_auc": round(tcs["roc_auc_mean"], 4),
                "delta_roc_auc": round(tcs["roc_auc_mean"] - bcs["roc_auc_mean"], 4),
                "baseline_recall_M": round(bcs["malignant_recall_sensitivity_mean"], 4),
                "tuned_recall_M": round(tcs["malignant_recall_sensitivity_mean"], 4),
                "delta_recall_M": round(tcs["malignant_recall_sensitivity_mean"] - bcs["malignant_recall_sensitivity_mean"], 4),
                "baseline_specificity": round(bcs["specificity_mean"], 4),
                "tuned_specificity": round(tcs["specificity_mean"], 4),
                "baseline_f1_M": round(bcs["malignant_f1_mean"], 4),
                "tuned_f1_M": round(tcs["malignant_f1_mean"], 4),
                "baseline_oof_fn_fp": f"{bom['fn']} / {bom['fp']}",
                "tuned_oof_fn_fp": f"{tom['fn']} / {tom['fp']}",
                "best_params": json.dumps(t["best_params_pipeline"], sort_keys=True),
                "boundary_hits": "; ".join(t["boundary_hits"]) if t["boundary_hits"] else "None",
                "search_warnings": t["search_warning_count"],
                "eval_warnings": t["warning_count"],
            }
        )
    tab09 = pd.DataFrame(tab09_rows)
    tab09.to_csv(tables_dir / "TAB09_tuning_before_after_comparison.csv", index=False)

    all_candidates = baseline_results + tuned_results
    tab10_rows = []
    for c in sorted(all_candidates, key=lambda r: (r["cv_summary"]["roc_auc_mean"], r["cv_summary"]["malignant_recall_sensitivity_mean"]), reverse=True):
        cs, om = c["cv_summary"], c["oof_metrics"]
        tab10_rows.append(
            {
                "model_id": c["model_id"],
                "stage": "Tuned (S05)" if "TUNE" in c["model_id"] else "Baseline (S04)",
                "model": c["display_name"],
                "family": c["family"],
                "score_type": c["score_type"],
                "cv_roc_auc": f"{cs['roc_auc_mean']:.4f} ± {cs['roc_auc_sd']:.4f}",
                "cv_accuracy": f"{cs['accuracy_mean']:.4f} ± {cs['accuracy_sd']:.4f}",
                "cv_precision_M": f"{cs['malignant_precision_mean']:.4f} ± {cs['malignant_precision_sd']:.4f}",
                "cv_recall_M": f"{cs['malignant_recall_sensitivity_mean']:.4f} ± {cs['malignant_recall_sensitivity_sd']:.4f}",
                "cv_specificity": f"{cs['specificity_mean']:.4f} ± {cs['specificity_sd']:.4f}",
                "cv_f1_M": f"{cs['malignant_f1_mean']:.4f} ± {cs['malignant_f1_sd']:.4f}",
                "oof_tp_fn_tn_fp": f"{om['tp']}/{om['fn']}/{om['tn']}/{om['fp']}",
                "warnings": c["warning_count"],
            }
        )
    pd.DataFrame(tab10_rows).to_csv(tables_dir / "TAB10_all_candidates_cv_ranking.csv", index=False)

    # 4. Candidate Selection & Pre-Test Freeze (STEP-034 / STEP-035)
    winner, rationale = select_candidate_from_cv(all_candidates)
    if "TUNE" in winner["model_id"]:
        tspec = next(s for s in TUNING_SPECS if s.tuned_model_id == winner["model_id"])
        unfitted_winner = build_tuned_pipeline(tspec, winner["estimator_params"])
    else:
        bspec = BASELINE_BY_KEY[winner["model_key"]]
        from src.models.baselines import build_baseline_pipeline
        unfitted_winner = build_baseline_pipeline(bspec.model_key)

    fitted_winner = clone(unfitted_winner)
    fitted_winner.fit(bundle.X_train, bundle.y_train)

    freeze_manifest = freeze_and_package_pipeline(
        fitted_pipeline=fitted_winner,
        winner_meta=winner,
        selection_rationale=rationale,
        source_sha256=meta.source_sha256,
        split_manifest_sha256=bundle.manifest_sha256,
        X_train=bundle.X_train,
        frozen_dir=frozen_dir,
    )

    # Update models/registry/model_registry.csv with baselines + tuned + frozen selection flag
    reg_rows = []
    for c in all_candidates:
        is_selected = c["model_id"] == winner["model_id"]
        reg_rows.append(
            {
                "ModelID": c["model_id"],
                "RunOrExpID": c.get("exp_id", c.get("run_id")),
                "ModelName": c["display_name"],
                "Family": c["family"],
                "PreprocessingBranch": c["preprocessing_branch"],
                "SplitID": SPLIT_ID,
                "ProtocolID": PROTOCOL_ID,
                "Status": "SELECTED_FROZEN_PRE_TEST" if is_selected else (
                    "tuned_cv_evaluated" if "TUNE" in c["model_id"] else "baseline_cv_evaluated"
                ),
                "PersistedArtifactHash": freeze_manifest["artifact_sha256"] if is_selected else "NOT_PERSISTED",
                "IntendedUse": "Frozen course candidate awaiting final test (STEP-042) & app (S06)" if is_selected else "CV benchmark comparison only",
            }
        )
    pd.DataFrame(reg_rows).to_csv(registry_dir / "model_registry.csv", index=False)

    # 5. Global & Local Explainability on the Frozen Candidate (STEP-032 / STEP-033)
    xai_res = compute_xai_evidence(
        fitted_pipeline=fitted_winner,
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        oof_scores=winner["oof_scores"],
        oof_preds=winner["oof_preds"],
        threshold=winner["threshold"],
        n_background=50,
        n_global_shap=120,
        n_perm_repeats=20,
    )

    xai_res["global_importance_df"].to_csv(tables_dir / "TAB11_global_xai_importance.csv", index=False)

    # Save JSON XAI summary (without raw patient records/IDs)
    local_summary = []
    for lc in xai_res["local_cases"]:
        local_summary.append(
            {
                "case_role": lc["case_role"],
                "case_label": lc["case_label"],
                "train_pos": lc["train_pos"],
                "true_label": lc["true_label"],
                "oof_pred_label": lc["oof_pred_label"],
                "oof_score": round(lc["oof_score"], 6),
                "fitted_full_train_score": round(lc["fitted_full_train_score"], 6),
                "shap_base_value": round(lc["shap_base_value"], 6),
                "additivity_abs_error": lc["additivity_abs_error"],
                "selection_rule": lc["selection_rule"],
                "top_10_contributors": lc["contributions_sorted"][:10],
            }
        )

    xai_payload = {
        "xai_id": xai_res["xai_id"],
        "model_id": winner["model_id"],
        "artifact_sha256": freeze_manifest["artifact_sha256"],
        "shap_version": xai_res["shap_version"],
        "explainer_method": xai_res["explainer_method"],
        "background_partition": xai_res["background_partition"],
        "n_background": xai_res["n_background"],
        "n_global_eval": xai_res["n_global_eval"],
        "n_perm_repeats": xai_res["n_perm_repeats"],
        "feature_names_aligned": xai_res["feature_names_aligned"],
        "shap_base_value": round(xai_res["shap_base_value"], 6),
        "top_10_global_shap": xai_res["global_importance_df"].head(10).to_dict(orient="records"),
        "local_cases": local_summary,
        "caveats": [
            "Feature attributions describe how this fitted model behaves on WDBC training records and do not establish biological or clinical causation.",
            "Geometric predictors (radius, perimeter, area) and contour predictors (concavity, concave_points) are strongly correlated; Shapley credit is distributed across correlated features.",
            "Local cases were selected from training out-of-fold predictions; held-out test records were never inspected.",
        ],
    }
    (xai_dir / "XAI001_report.json").write_text(json.dumps(xai_payload, indent=2), encoding="utf-8")

    # Save tuning ledger JSON
    tuning_ledger = {
        "stage": "S05_TUNING_AND_FREEZE",
        "protocol_id": PROTOCOL_ID,
        "split_id": SPLIT_ID,
        "source_sha256": meta.source_sha256,
        "feature_contract_sha256": FEATURE_CONTRACT_SHA256,
        "split_manifest_sha256": bundle.manifest_sha256,
        "held_out_test_opened": False,
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "shap_version": shap.__version__,
        },
        "tuning_experiments": [
            {
                k: v
                for k, v in t.items()
                if k not in ("trials_df", "oof_scores", "oof_preds")
            }
            for t in tuned_results
        ],
        "selected_candidate": rationale,
        "freeze_artifact_sha256": freeze_manifest["artifact_sha256"],
    }
    (exp_dir / "s05_tuning_ledger.json").write_text(json.dumps(tuning_ledger, indent=2), encoding="utf-8")

    # 6. Generate S05 Figures (FIG10, FIG11, FIG12)
    plot_fig10_tuning_before_after(baseline_map, tuned_results, figures_dir / "FIG10_tuning_before_after.png")
    plot_fig11_global_xai(xai_res, winner["display_name"], figures_dir / "FIG11_global_xai_importance.png")
    plot_fig12_local_xai(xai_res, winner["display_name"], figures_dir / "FIG12_local_shap_cases.png")

    sha_after = compute_sha256(raw_file)
    assert sha_before == sha_after == EXPECTED_WDBC_DATA_SHA256

    print("S05 Tuning, XAI & Candidate Freeze PASSED (Held-Out Test Remains Unopened).")
    print("\n--- BEFORE VS AFTER TUNING (5-FOLD CV) ---")
    print(tab09[["exp_id", "model", "baseline_roc_auc", "tuned_roc_auc", "baseline_recall_M", "tuned_recall_M", "baseline_oof_fn_fp", "tuned_oof_fn_fp", "search_warnings", "eval_warnings"]].to_string(index=False))
    print("\n--- FROZEN CANDIDATE ---")
    print(f"Selected: {winner['model_id']} ({winner['display_name']})")
    print(f"Artifact SHA-256: {freeze_manifest['artifact_sha256']}")
    print(f"Reload Parity: {freeze_manifest['reload_parity_check']}")
    print("\n--- TOP 5 GLOBAL SHAP FEATURES ---")
    print(xai_res["global_importance_df"].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
