"""Reproducible S03 (STEP-014 / STEP-016 / STEP-017) split, pipeline & leakage audit runner.

Usage:
    python src/preprocessing/run_s03_preprocessing_audit.py

Outputs:
- Local private row-level split manifest (Git-ignored): data/processed/split_SPLIT001_manifest.csv
- Public aggregate split summary (no row IDs):         reports/splits/SPLIT001_summary.json
- Public aggregate S03 tables:                         reports/tables/TAB05_*.csv, TAB06_*.csv, s03_leakage_audit_report.json
- Public S03 verification figures:                     reports/figures/FIG05_*.png, FIG06_*.png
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
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.load_wdbc import (
    EXPECTED_WDBC_DATA_SHA256,
    ID_COLUMN,
    PREDICTOR_COLUMNS,
    compute_sha256,
    load_wdbc_raw,
)
from src.preprocessing.contract import (
    CONTRACT_VERSION,
    FEATURE_CONTRACT_SHA256,
    FeatureContractValidator,
    encode_target,
    validate_feature_frame,
)
from src.preprocessing.pipelines import (
    MODEL_PREPROCESSING_CATALOG,
    build_preprocessing_pipeline,
    list_catalog_records,
)
from src.preprocessing.split import (
    SPLIT_ID,
    create_locked_split,
    make_cv_splitter,
    save_split_artifacts,
)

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

CLASS_PALETTE = {"B": "#2B6CB0", "M": "#C53030"}


def run_leakage_invariants(bundle) -> dict[str, Any]:
    """Execute 7 deterministic leakage-prevention and fit-boundary proofs (STEP-017)."""
    X_train = bundle.X_train
    X_test = bundle.X_test
    y_train = bundle.y_train
    X_full = pd.concat([X_train, X_test], axis=0, ignore_index=True)

    # Proof 1: Exact disjointness and ID absence
    assert set(bundle.train_indices.tolist()).isdisjoint(set(bundle.test_indices.tolist()))
    assert ID_COLUMN not in X_train.columns and ID_COLUMN not in X_test.columns
    assert list(X_train.columns) == list(PREDICTOR_COLUMNS)
    assert list(X_test.columns) == list(PREDICTOR_COLUMNS)

    # Proof 2: Scaler fits strictly on X_train, never on full dataset
    scaled_pipe = build_preprocessing_pipeline("logistic_regression")
    scaled_pipe.fit(X_train, y_train)
    scaler = scaled_pipe.named_steps["scaler"]

    train_means = X_train.mean(axis=0).to_numpy()
    train_stds = X_train.std(axis=0, ddof=0).to_numpy()
    full_means = X_full.mean(axis=0).to_numpy()

    max_mean_diff_vs_train = float(np.max(np.abs(scaler.mean_ - train_means)))
    max_std_diff_vs_train = float(np.max(np.abs(scaler.scale_ - train_stds)))
    max_mean_diff_vs_full = float(np.max(np.abs(scaler.mean_ - full_means)))
    assert max_mean_diff_vs_train < 1e-12, "Scaler mean does not match X_train!"
    assert max_std_diff_vs_train < 1e-12, "Scaler scale does not match X_train!"
    assert max_mean_diff_vs_full > 1e-6, "Scaler mean unexpectedly matches full dataset!"

    # Proof 3: Synthetic extreme test-set perturbation cannot alter any fitted pipeline stat
    X_test_perturbed = X_test.copy() * 0.0 + 1e9
    pipe_a = build_preprocessing_pipeline("svm", estimator=DummyClassifier(strategy="most_frequent"))
    pipe_b = clone(pipe_a)
    pipe_a.fit(X_train, y_train)
    pipe_b.fit(X_train, y_train)
    _ = pipe_b.named_steps["scaler"].transform(X_test_perturbed)
    perturbation_mean_delta = float(
        np.max(np.abs(pipe_a.named_steps["scaler"].mean_ - pipe_b.named_steps["scaler"].mean_))
    )
    perturbation_scale_delta = float(
        np.max(np.abs(pipe_a.named_steps["scaler"].scale_ - pipe_b.named_steps["scaler"].scale_))
    )
    assert perturbation_mean_delta == 0.0 and perturbation_scale_delta == 0.0

    # Proof 4: Per-fold CV isolation — each fold fits scaler only on its inner training split
    cv = make_cv_splitter()
    fold_checks = []
    for fold_idx, (tr_i, va_i) in enumerate(cv.split(X_train, y_train), start=1):
        X_f_tr = X_train.iloc[tr_i]
        X_f_va = X_train.iloc[va_i]
        y_f_tr = y_train[tr_i]

        fp = build_preprocessing_pipeline("knn")
        fp.fit(X_f_tr, y_f_tr)
        f_scaler = fp.named_steps["scaler"]

        diff_inner = float(np.max(np.abs(f_scaler.mean_ - X_f_tr.mean(axis=0).to_numpy())))
        diff_outer_train = float(np.max(np.abs(f_scaler.mean_ - train_means)))
        assert diff_inner < 1e-12, f"Fold {fold_idx} scaler mismatch vs inner training fold!"
        assert diff_outer_train > 1e-6, f"Fold {fold_idx} scaler unexpectedly equals full X_train!"

        # Transform validation fold without refitting; check feature names preserved
        X_va_trans = fp.transform(X_f_va)
        assert list(X_va_trans.columns) == list(PREDICTOR_COLUMNS)
        fold_checks.append(
            {
                "fold": fold_idx,
                "inner_train_n": int(len(tr_i)),
                "val_n": int(len(va_i)),
                "max_scaler_mean_diff_vs_inner_train": diff_inner,
                "max_scaler_mean_diff_vs_full_X_train": round(diff_outer_train, 6),
                "isolated": True,
            }
        )

    # Proof 5: Unscaled tree branches pass values through untouched & preserve names
    unscaled_pipe = build_preprocessing_pipeline("random_forest")
    unscaled_pipe.fit(X_train, y_train)
    X_unscaled_out = unscaled_pipe.transform(X_train)
    assert "scaler" not in unscaled_pipe.named_steps
    assert np.allclose(X_unscaled_out.to_numpy(), X_train.to_numpy(), rtol=0.0, atol=0.0)
    assert list(unscaled_pipe.get_feature_names_out()) == list(PREDICTOR_COLUMNS)
    assert list(scaled_pipe.get_feature_names_out()) == list(PREDICTOR_COLUMNS)

    # Proof 6: Strict contract rejection of invalid inputs (ID leak, wrong order, missing col, NaN)
    contract_rejections = {}
    # 6a. Reordered columns
    try:
        validate_feature_frame(X_train[list(reversed(PREDICTOR_COLUMNS))], strict_order=True)
        contract_rejections["reordered_rejected"] = False
    except ValueError:
        contract_rejections["reordered_rejected"] = True

    # 6b. Missing column
    try:
        validate_feature_frame(X_train.drop(columns=["radius_mean"]), strict_order=True)
        contract_rejections["missing_col_rejected"] = False
    except ValueError:
        contract_rejections["missing_col_rejected"] = True

    # 6c. ID column injected
    bad_id = X_train.copy()
    bad_id[ID_COLUMN] = np.arange(len(bad_id))
    try:
        validate_feature_frame(bad_id, strict_order=True)
        contract_rejections["id_injection_rejected"] = False
    except ValueError:
        contract_rejections["id_injection_rejected"] = True

    # 6d. NaN value injected
    bad_nan = X_train.copy()
    bad_nan.iloc[0, 0] = np.nan
    try:
        validate_feature_frame(bad_nan, strict_order=True)
        contract_rejections["nan_rejected"] = False
    except ValueError:
        contract_rejections["nan_rejected"] = True

    # 6e. Invalid target label
    try:
        encode_target(["B", "M", "UNKNOWN"])
        contract_rejections["invalid_target_rejected"] = False
    except ValueError:
        contract_rejections["invalid_target_rejected"] = True

    assert all(contract_rejections.values()), f"Contract test failed: {contract_rejections}"

    # Proof 7: All 8 required models across >= 5 families build cleanly
    families = sorted({spec.family for spec in MODEL_PREPROCESSING_CATALOG.values()})
    assert len(MODEL_PREPROCESSING_CATALOG) == 8
    assert len(families) >= 5
    for key in MODEL_PREPROCESSING_CATALOG:
        p = build_preprocessing_pipeline(key)
        p.fit(X_train, y_train)
        assert list(p.get_feature_names_out()) == list(PREDICTOR_COLUMNS)

    return {
        "all_invariants_passed": True,
        "proof_1_disjoint_and_id_excluded": True,
        "proof_2_train_only_scaler_fit": {
            "max_mean_diff_vs_X_train": max_mean_diff_vs_train,
            "max_std_diff_vs_X_train": max_std_diff_vs_train,
            "max_mean_diff_vs_full_dataset": round(max_mean_diff_vs_full, 6),
        },
        "proof_3_test_perturbation_invariance": {
            "mean_delta": perturbation_mean_delta,
            "scale_delta": perturbation_scale_delta,
        },
        "proof_4_cv_fold_isolation": fold_checks,
        "proof_5_unscaled_identity_and_feature_names_preserved": True,
        "proof_6_contract_rejections": contract_rejections,
        "proof_7_catalog_coverage": {
            "n_models": len(MODEL_PREPROCESSING_CATALOG),
            "n_families": len(families),
            "families": families,
            "scaled_models": [k for k, v in MODEL_PREPROCESSING_CATALOG.items() if v.requires_scaling],
            "unscaled_models": [k for k, v in MODEL_PREPROCESSING_CATALOG.items() if not v.requires_scaling],
        },
    }


def plot_fig05_stratification(bundle, out_path: Path) -> None:
    """FIG05: Class proportions across Full, Train, Test, and all 5 Training-Only CV folds."""
    counts = bundle.summary["counts"]
    labels = ["Full\n(N=569)", "Train\n(n=455)", "Test\n(n=114)"]
    b_pcts = [counts["full"]["B_pct"], counts["train"]["B_pct"], counts["test"]["B_pct"]]
    m_pcts = [counts["full"]["M_pct"], counts["train"]["M_pct"], counts["test"]["M_pct"]]

    for fold in bundle.summary["cv_folds"]:
        labels.append(f"CV Fold {fold['fold']}\n(val n={fold['val_n']})")
        val_b_pct = round(100.0 - fold["val_M_pct"], 2)
        b_pcts.append(val_b_pct)
        m_pcts.append(fold["val_M_pct"])

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11.2, 4.9))
    ax.bar(x, b_pcts, width=0.58, color=CLASS_PALETTE["B"], label="Benign (B = 0)", edgecolor="#1A202C", linewidth=0.7)
    ax.bar(x, m_pcts, bottom=b_pcts, width=0.58, color=CLASS_PALETTE["M"], label="Malignant (M = 1, Positive)", edgecolor="#1A202C", linewidth=0.7)

    ax.axhline(counts["full"]["B_pct"], color="#1A202C", linestyle="--", linewidth=1.1, alpha=0.85, label=f"Full-dataset B share ({counts['full']['B_pct']:.2f}%)")

    for i, (bp, mp) in enumerate(zip(b_pcts, m_pcts)):
        ax.text(i, bp / 2, f"{bp:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        ax.text(i, bp + mp / 2, f"{mp:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Class proportion (%)")
    ax.set_title(
        "Figure 1: Stratified Split (80/20, Seed 42) & 5-Fold Training-Only CV Balance",
        fontweight="bold",
        pad=10,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(
        0.5,
        0.005,
        "Held-out Test (n=114) is locked and excluded from CV folds, scaling fits, and model selection.",
        ha="center",
        fontsize=8.2,
        color="#4A5568",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig06_scaling_effect(bundle, out_path: Path) -> None:
    """FIG06: Raw vs Train-Only Standardized scales across 6 multi-order predictors."""
    sample_cols = [
        "fractal_dimension_se",
        "smoothness_mean",
        "concavity_mean",
        "radius_mean",
        "area_mean",
        "area_worst",
    ]
    scaled_pipe = build_preprocessing_pipeline("logistic_regression")
    scaled_pipe.fit(bundle.X_train, bundle.y_train)
    X_train_scaled = scaled_pipe.transform(bundle.X_train)

    fig, (ax_raw, ax_scaled) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left: Raw training magnitudes (log y-scale to display 6+ orders of magnitude cleanly)
    raw_medians = [float(bundle.X_train[c].median()) for c in sample_cols]
    raw_mins = [float(bundle.X_train[c].min()) for c in sample_cols]
    raw_maxs = [float(bundle.X_train[c].max()) for c in sample_cols]
    y_pos = np.arange(len(sample_cols))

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

    # Right: Standardized X_train boxplots (fitted strictly on X_train only)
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

    fig.suptitle(
        "Figure 2: Effect of Train-Only Standardization Inside Leakage-Safe Pipeline (n_train = 455)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "StandardScaler parameters are learned strictly on training folds; held-out test rows are never inspected during fitting.",
        ha="center",
        fontsize=8.3,
        color="#4A5568",
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.93])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    raw_file = REPO_ROOT / "data" / "raw" / "extracted" / "wdbc.data"
    private_manifest = REPO_ROOT / "data" / "processed" / f"split_{SPLIT_ID}_manifest.csv"
    public_summary = REPO_ROOT / "reports" / "splits" / f"{SPLIT_ID}_summary.json"
    tables_dir = REPO_ROOT / "reports" / "tables"
    figures_dir = REPO_ROOT / "reports" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    sha_before = compute_sha256(raw_file)
    df, meta = load_wdbc_raw(raw_file, verify_hash=True)
    bundle = create_locked_split(df, source_sha256=meta.source_sha256)
    save_split_artifacts(bundle, private_manifest, public_summary)

    invariants = run_leakage_invariants(bundle)

    # Save TAB05: split & CV partition counts
    tab05_rows = [
        {"Partition": "Full Dataset", **bundle.summary["counts"]["full"]},
        {"Partition": "Locked Train (80%)", **bundle.summary["counts"]["train"]},
        {"Partition": "Locked Held-Out Test (20%)", **bundle.summary["counts"]["test"]},
    ]
    for f in bundle.summary["cv_folds"]:
        tab05_rows.append(
            {
                "Partition": f"Train CV Fold {f['fold']} (Validation Slice)",
                "total": f["val_n"],
                "B": f["val_B"],
                "M": f["val_M"],
                "B_pct": round(100.0 - f["val_M_pct"], 2),
                "M_pct": f["val_M_pct"],
            }
        )
    pd.DataFrame(tab05_rows).to_csv(tables_dir / "TAB05_split_and_cv_counts.csv", index=False)

    # Save TAB06: 8-model pipeline branch catalog
    pd.DataFrame(list_catalog_records()).to_csv(
        tables_dir / "TAB06_pipeline_branch_catalog.csv", index=False
    )

    # Save JSON audit report
    audit_payload = {
        "environment": {
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
        "contract_version": CONTRACT_VERSION,
        "feature_contract_sha256": FEATURE_CONTRACT_SHA256,
        "split_summary": bundle.summary,
        "leakage_invariants": invariants,
    }
    (tables_dir / "s03_leakage_audit_report.json").write_text(
        json.dumps(audit_payload, indent=2), encoding="utf-8"
    )

    # Generate verification charts
    plot_fig05_stratification(bundle, figures_dir / "FIG05_split_and_cv_stratification.png")
    plot_fig06_scaling_effect(bundle, figures_dir / "FIG06_train_only_scaling_effect.png")

    sha_after = compute_sha256(raw_file)
    assert sha_before == sha_after == EXPECTED_WDBC_DATA_SHA256, "Raw file hash changed!"

    print("S03 Preprocessing & Leakage Audit PASSED.")
    print(f"Feature contract SHA-256: {FEATURE_CONTRACT_SHA256}")
    print(f"Split {SPLIT_ID} manifest SHA-256: {bundle.manifest_sha256}")
    print(f"Train: {bundle.summary['counts']['train']} | Test: {bundle.summary['counts']['test']}")
    print("All 7 leakage-prevention & fit-boundary invariants PASSED.")


if __name__ == "__main__":
    main()
