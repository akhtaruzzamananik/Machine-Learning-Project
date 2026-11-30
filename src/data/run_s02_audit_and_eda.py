"""Reproducible S02 (STEP-007 / STEP-008 / STEP-009) audit and EDA figure generator.

Usage:
    python src/data/run_s02_audit_and_eda.py

Reads immutable raw data from data/raw/extracted/wdbc.data, verifies SHA-256 before
and after execution, cross-checks against UCI's official data.csv if present,
writes aggregate tables (zero row-level data or IDs) to reports/tables/, and
writes deterministic EDA figures (FIG01-FIG04) to reports/figures/.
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
import seaborn as sns

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.load_wdbc import (
    ALL_COLUMNS,
    BASE_FEATURES,
    EXPECTED_WDBC_DATA_SHA256,
    ID_COLUMN,
    PREDICTOR_COLUMNS,
    TARGET_COLUMN,
    UCI_CSV_COLUMN_MAP,
    audit_wdbc_quality,
    compute_sha256,
    load_wdbc_raw,
)

# Deterministic visual styling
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
CLASS_LABELS = {"B": "Benign (B)", "M": "Malignant (M)"}

SELECTED_FEATURES_DIST = [
    "radius_mean",
    "texture_mean",
    "area_mean",
    "compactness_mean",
    "concavity_mean",
    "concave_points_worst",
]

SELECTED_FEATURES_BOX = [
    "radius_mean",
    "texture_mean",
    "area_mean",
    "concavity_mean",
    "radius_worst",
    "concave_points_worst",
]


def cross_check_uci_csv(df_wdbc: pd.DataFrame, uci_csv_path: Path) -> dict[str, object]:
    """Compare headerless wdbc.data against UCI's official data.csv representation."""
    if not uci_csv_path.exists():
        return {"checked": False, "reason": "uci_data.csv not present locally"}

    df_csv = pd.read_csv(uci_csv_path)
    csv_cols = list(df_csv.columns)
    inverse_map = {v: k for k, v in UCI_CSV_COLUMN_MAP.items()}
    df_csv_aligned = df_csv.rename(columns=inverse_map)[list(ALL_COLUMNS)]

    ids_equal = bool((df_wdbc[ID_COLUMN].to_numpy() == df_csv_aligned[ID_COLUMN].to_numpy()).all())
    targets_equal = bool((df_wdbc[TARGET_COLUMN].to_numpy() == df_csv_aligned[TARGET_COLUMN].to_numpy()).all())
    predictors_close = bool(
        np.allclose(
            df_wdbc[list(PREDICTOR_COLUMNS)].to_numpy(),
            df_csv_aligned[list(PREDICTOR_COLUMNS)].to_numpy(),
            rtol=0.0,
            atol=1e-12,
        )
    )
    return {
        "checked": True,
        "uci_csv_sha256": compute_sha256(uci_csv_path),
        "uci_csv_column_order_differs": csv_cols != list(UCI_CSV_COLUMN_MAP.values()),
        "uci_csv_diagnosis_position": csv_cols.index("Diagnosis") + 1,
        "wdbc_data_diagnosis_position": list(ALL_COLUMNS).index(TARGET_COLUMN) + 1,
        "row_count_match": len(df_wdbc) == len(df_csv_aligned),
        "ids_identical": ids_equal,
        "targets_identical": targets_equal,
        "predictors_identical": predictors_close,
    }


def save_tables(df: pd.DataFrame, audit: dict, csv_check: dict, tables_dir: Path) -> dict[str, str]:
    """Save aggregate-only audit and EDA summary tables (no row-level records or IDs)."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    # TAB01: Schema and class distribution summary
    meta = audit["metadata"]
    class_counts = meta["class_counts"]
    n_rows = meta["n_rows"]
    tab01 = pd.DataFrame(
        [
            {"Item": "Dataset ID", "Value": meta["dataset_id"]},
            {"Item": "Source file", "Value": "wdbc.data (UCI ID 17)"},
            {"Item": "Source SHA-256", "Value": meta["source_sha256"]},
            {"Item": "Total records (rows)", "Value": n_rows},
            {"Item": "Total columns", "Value": meta["n_columns"]},
            {"Item": "Identifier columns (excluded from predictors)", "Value": 1},
            {"Item": "Target columns", "Value": 1},
            {"Item": "Numeric predictor columns", "Value": meta["n_predictors"]},
            {"Item": "Benign (B) records", "Value": f"{class_counts['B']} ({100.0 * class_counts['B'] / n_rows:.2f}%)"},
            {"Item": "Malignant (M, planned positive class) records", "Value": f"{class_counts['M']} ({100.0 * class_counts['M'] / n_rows:.2f}%)"},
            {"Item": "Missing / sentinel values", "Value": audit["quality_audit"]["total_missing_values"]},
            {"Item": "Non-finite numeric values", "Value": audit["quality_audit"]["total_nonfinite_values"]},
            {"Item": "Duplicate IDs", "Value": audit["quality_audit"]["duplicate_ids"]},
            {"Item": "Exact duplicate rows", "Value": audit["quality_audit"]["exact_duplicate_rows"]},
            {"Item": "Duplicate predictor vectors", "Value": audit["quality_audit"]["duplicate_predictor_vectors"]},
        ]
    )
    p1 = tables_dir / "TAB01_schema_and_class_summary.csv"
    tab01.to_csv(p1, index=False)
    saved["TAB01"] = str(p1)

    # TAB02: Per-predictor quality and IQR outlier summary
    qa = audit["quality_audit"]
    rows_tab02 = []
    for col in PREDICTOR_COLUMNS:
        iqr_info = qa["iqr_outlier_summary"][col]
        rows_tab02.append(
            {
                "feature": col,
                "dtype": audit["schema_verification"]["dtypes"][col],
                "missing_count": qa["missing_per_column"][col],
                "zero_count": qa["zero_value_columns"].get(col, 0),
                "min": round(iqr_info["min"], 6),
                "q1": round(iqr_info["q1"], 6),
                "median": round(iqr_info["median"], 6),
                "q3": round(iqr_info["q3"], 6),
                "max": round(iqr_info["max"], 6),
                "skewness": round(float(df[col].skew()), 4),
                "iqr_flagged_low": iqr_info["n_below_1_5_iqr"],
                "iqr_flagged_high": iqr_info["n_above_1_5_iqr"],
                "iqr_flagged_total": iqr_info["n_total_iqr_flagged"],
                "iqr_flagged_pct": iqr_info["pct_iqr_flagged"],
            }
        )
    tab02 = pd.DataFrame(rows_tab02)
    p2 = tables_dir / "TAB02_quality_and_outlier_summary.csv"
    tab02.to_csv(p2, index=False)
    saved["TAB02"] = str(p2)

    # TAB03: Descriptive summary split by class (B vs M)
    rows_tab03 = []
    b_df = df[df[TARGET_COLUMN] == "B"]
    m_df = df[df[TARGET_COLUMN] == "M"]
    for col in PREDICTOR_COLUMNS:
        b_med = float(b_df[col].median())
        m_med = float(m_df[col].median())
        rows_tab03.append(
            {
                "feature": col,
                "benign_mean": round(float(b_df[col].mean()), 6),
                "benign_sd": round(float(b_df[col].std(ddof=1)), 6),
                "benign_median": round(b_med, 6),
                "benign_iqr": round(float(b_df[col].quantile(0.75) - b_df[col].quantile(0.25)), 6),
                "malignant_mean": round(float(m_df[col].mean()), 6),
                "malignant_sd": round(float(m_df[col].std(ddof=1)), 6),
                "malignant_median": round(m_med, 6),
                "malignant_iqr": round(float(m_df[col].quantile(0.75) - m_df[col].quantile(0.25)), 6),
                "median_ratio_M_over_B": round(m_med / b_med, 3) if b_med != 0 else np.nan,
            }
        )
    tab03 = pd.DataFrame(rows_tab03)
    p3 = tables_dir / "TAB03_feature_summary_by_class.csv"
    tab03.to_csv(p3, index=False)
    saved["TAB03"] = str(p3)

    # High-correlation pairs summary (|r| >= 0.90) across all 30 predictors
    corr = df[list(PREDICTOR_COLUMNS)].corr(method="pearson")
    high_pairs = []
    cols = list(PREDICTOR_COLUMNS)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = float(corr.iloc[i, j])
            if abs(r) >= 0.90:
                high_pairs.append(
                    {
                        "feature_1": cols[i],
                        "feature_2": cols[j],
                        "pearson_r": round(r, 4),
                    }
                )
    high_pairs.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)
    p4 = tables_dir / "TAB04_high_correlation_pairs.csv"
    pd.DataFrame(high_pairs).to_csv(p4, index=False)
    saved["TAB04"] = str(p4)

    # Full JSON audit report (aggregate only)
    full_report = {
        "environment": {
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "matplotlib_version": matplotlib.__version__,
            "seaborn_version": sns.__version__,
        },
        "audit": audit,
        "uci_csv_cross_check": csv_check,
        "high_correlation_pairs_ge_0_90_count": len(high_pairs),
        "top_10_correlation_pairs": high_pairs[:10],
    }
    p_json = tables_dir / "s02_audit_report.json"
    p_json.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    saved["audit_json"] = str(p_json)

    return saved


def plot_fig01_target_distribution(df: pd.DataFrame, out_path: Path) -> None:
    """FIG01: Target class distribution with exact counts and percentages."""
    counts = df[TARGET_COLUMN].value_counts().reindex(["B", "M"])
    total = int(counts.sum())

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    labels = [CLASS_LABELS[k] for k in counts.index]
    colors = [CLASS_PALETTE[k] for k in counts.index]
    bars = ax.bar(labels, counts.values, color=colors, width=0.52, edgecolor="#1A202C", linewidth=0.8)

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
    ax.set_title(
        "FIG01: WDBC Target Class Distribution (DS001, N = 569)",
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(
        0.5,
        0.01,
        f"Source: Official UCI WDBC wdbc.data (SHA-256: {EXPECTED_WDBC_DATA_SHA256[:12]}...) | Descriptive benchmark counts only.",
        ha="center",
        fontsize=8,
        color="#4A5568",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig02_selected_distributions(df: pd.DataFrame, out_path: Path) -> None:
    """FIG02: Selected predictor distributions split by recorded label."""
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
            ax.axvline(
                subset.median(),
                color=CLASS_PALETTE[cls],
                linestyle="--",
                linewidth=1.4,
            )
        skew = df[col].skew()
        ax.set_title(f"{col}  (skew = {skew:.2f})", fontweight="bold")
        ax.set_xlabel("Digitized FNA nuclear measurement (source scale)")
        ax.set_ylabel("Record count")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=2,
        frameon=True,
        title="Recorded class (dashed lines = class medians)",
    )
    fig.suptitle(
        "FIG02: Distributions of Six Representative WDBC Predictors (DS001, N = 569)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.01,
        "Selection note: 6 named features shown across size, texture, compactness, and contour groups; no clinical units inferred beyond UCI documentation.",
        ha="center",
        fontsize=8.5,
        color="#4A5568",
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.89])
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig03_correlation_heatmap(df: pd.DataFrame, out_path_mean: Path, out_path_full: Path) -> None:
    """FIG03: Readable annotated heatmap of the 10 'mean' predictors + companion 30-feature overview."""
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
    ax.set_title(
        "FIG03: Pearson Correlation Heatmap — 10 'Mean' Nuclear Predictors (DS001, N = 569)",
        fontweight="bold",
        pad=12,
    )
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.text(
        0.5,
        0.01,
        "Note: Correlation measures linear association within WDBC records only and does not imply biological or clinical causation.",
        ha="center",
        fontsize=8.5,
        color="#4A5568",
    )
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    fig.savefig(out_path_mean)
    plt.close(fig)

    # Companion full 30-feature correlation overview (unannotated to avoid dense overlap)
    corr_full = df[list(PREDICTOR_COLUMNS)].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(12.2, 10.6))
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
    ax.set_title(
        "FIG03b: Full 30-Predictor Pearson Correlation Overview (DS001, N = 569)",
        fontweight="bold",
        pad=12,
    )
    ax.tick_params(axis="both", labelsize=7.5)
    plt.setp(ax.get_xticklabels(), rotation=55, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.text(
        0.5,
        0.01,
        "Note: Descriptive linear association across all 30 numeric predictors (mean, SE, worst); correlation does not establish causation.",
        ha="center",
        fontsize=8.5,
        color="#4A5568",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path_full)
    plt.close(fig)


def plot_fig04_class_boxplots(df: pd.DataFrame, out_path: Path) -> None:
    """FIG04: Descriptive boxplots split by recorded class for six named predictors."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    axes = axes.ravel()

    b_mask = df[TARGET_COLUMN] == "B"
    m_mask = df[TARGET_COLUMN] == "M"
    tick_names = [CLASS_LABELS["B"], CLASS_LABELS["M"]]
    box_colors = [CLASS_PALETTE["B"], CLASS_PALETTE["M"]]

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

    fig.suptitle(
        "FIG04: Class-Split Boxplots of Six Named WDBC Predictors (DS001, N = 569)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Descriptive benchmark patterns only (whiskers = 1.5x IQR). Extreme points are retained for inspection and not automatically excluded.",
        ha="center",
        fontsize=8.5,
        color="#4A5568",
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    raw_file = REPO_ROOT / "data" / "raw" / "extracted" / "wdbc.data"
    uci_csv = REPO_ROOT / "data" / "raw" / "uci_data.csv"
    figures_dir = REPO_ROOT / "reports" / "figures"
    tables_dir = REPO_ROOT / "reports" / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    sha_before = compute_sha256(raw_file)
    df, meta = load_wdbc_raw(raw_file, verify_hash=True)
    audit = audit_wdbc_quality(df, meta)
    csv_check = cross_check_uci_csv(df, uci_csv)

    saved_tables = save_tables(df, audit, csv_check, tables_dir)

    plot_fig01_target_distribution(df, figures_dir / "FIG01_target_class_distribution.png")
    plot_fig02_selected_distributions(df, figures_dir / "FIG02_selected_feature_distributions.png")
    plot_fig03_correlation_heatmap(
        df,
        figures_dir / "FIG03_correlation_heatmap.png",
        figures_dir / "FIG03b_full_30_feature_correlation_heatmap.png",
    )
    plot_fig04_class_boxplots(df, figures_dir / "FIG04_class_wise_boxplots.png")

    sha_after = compute_sha256(raw_file)
    assert sha_before == sha_after == EXPECTED_WDBC_DATA_SHA256, "Raw file hash changed!"

    print("S02 Audit & EDA completed successfully.")
    print(f"Raw wdbc.data SHA-256 unchanged: {sha_after}")
    print(f"Shape: {df.shape} | Classes: {meta.class_counts}")
    print(f"UCI data.csv cross-check: {json.dumps(csv_check)}")
    print(f"Saved tables: {saved_tables}")


if __name__ == "__main__":
    main()
