"""BreastWise AI — Educational Machine Learning Prototype (Streamlit App).

Serves verified inference exclusively through the frozen Scikit-learn Pipeline
(models/frozen/breastwise_selected_pipeline.joblib) validated against its
registered SHA-256 digest in models/frozen/freeze_manifest.json.

Run locally from repository root:
    streamlit run app/app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

# Ensure repository root is importable regardless of current working directory
# so joblib deserialization resolves src.preprocessing.contract.FeatureContractValidator.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.data.load_wdbc import PREDICTOR_COLUMNS
from src.inference.predictor import (
    APPROVED_DISCLAIMER,
    DEFAULT_ARTIFACT_PATH,
    DEFAULT_MANIFEST_PATH,
    FEATURE_GROUPS,
    SYNTHETIC_DEMO_PROFILES,
    ArtifactIntegrityError,
    BreastWisePredictor,
    InputValidationError,
    build_synthetic_sample_csv,
    load_frozen_predictor,
)

TABLES_DIR = REPO_ROOT / "reports" / "tables"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
SPLITS_DIR = REPO_ROOT / "reports" / "splits"
XAI_REPORT_PATH = REPO_ROOT / "reports" / "explainability" / "XAI001_report.json"
DISCLAIMER_ASSET_PATH = REPO_ROOT / "app" / "assets" / "disclaimer.txt"

TEAM_MEMBERS: list[dict[str, str]] = [
    {"name": "Al-Javin Nishu", "student_id": "232-15-226", "role": "Team Lead, Scope & Integration"},
    {"name": "Akhtaruzzaman Anik", "student_id": "232-15-252", "role": "Data, Preprocessing, Modeling & App Engineering"},
    {"name": "Alzubair Ahmed", "student_id": "232-15-591", "role": "Model Tuning & Evaluation Review"},
    {"name": "Rayan Ahmed", "student_id": "232-15-847", "role": "Explainability (XAI) & Validation"},
    {"name": "Nafis Sadiq", "student_id": "232-15-895", "role": "Reporting, Visualization & Presentation"},
]

NAV_PAGES: tuple[str, ...] = (
    "Home",
    "Predict",
    "Result",
    "Performance",
    "Dataset / About",
)


def _read_disclaimer_text() -> str:
    if DISCLAIMER_ASSET_PATH.is_file():
        content = DISCLAIMER_ASSET_PATH.read_text(encoding="utf-8").strip()
        if content:
            return content
    return APPROVED_DISCLAIMER


@st.cache_resource(show_spinner="Verifying frozen pipeline integrity...")
def _get_verified_predictor(
    manifest_path_str: str,
    artifact_path_str: str | None,
) -> BreastWisePredictor:
    return load_frozen_predictor(
        manifest_path=Path(manifest_path_str),
        artifact_path=Path(artifact_path_str) if artifact_path_str else None,
    )


@st.cache_data(show_spinner=False)
def _load_json_file(path_str: str) -> dict[str, Any] | None:
    path = Path(path_str)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _load_csv_file(path_str: str) -> pd.DataFrame | None:
    path = Path(path_str)
    if not path.is_file():
        return None
    return pd.read_csv(path)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .bw-hero {
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            border: 1px solid rgba(14, 116, 144, 0.35);
            background: linear-gradient(135deg, rgba(14, 116, 144, 0.12), rgba(30, 64, 175, 0.08));
            margin-bottom: 1rem;
        }
        .bw-hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.85rem;
            line-height: 1.25;
        }
        .bw-hero p {
            margin: 0;
            opacity: 0.92;
            font-size: 0.98rem;
        }
        .bw-disclaimer {
            padding: 0.95rem 1.15rem;
            border-radius: 10px;
            border-left: 5px solid #d97706;
            background: rgba(217, 119, 6, 0.12);
            margin-bottom: 1.1rem;
            font-size: 0.94rem;
            line-height: 1.5;
        }
        .bw-card {
            padding: 1rem 1.15rem;
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.35);
            background: rgba(148, 163, 184, 0.07);
            margin-bottom: 0.85rem;
        }
        .bw-badge-benign {
            display: inline-block;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-weight: 700;
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid rgba(16, 185, 129, 0.55);
        }
        .bw-badge-malignant {
            display: inline-block;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-weight: 700;
            background: rgba(239, 68, 68, 0.18);
            border: 1px solid rgba(239, 68, 68, 0.55);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_disclaimer_banner() -> None:
    disclaimer = _read_disclaimer_text()
    st.markdown(
        f'<div class="bw-disclaimer"><strong>Educational &amp; Non-Clinical Notice:</strong> '
        f"{disclaimer}</div>",
        unsafe_allow_html=True,
    )


def _init_manual_form_state() -> None:
    if "manual_preset_name" not in st.session_state:
        default_key = "synthetic_benign_median"
        st.session_state["manual_preset_name"] = SYNTHETIC_DEMO_PROFILES[default_key]["title"]
        for col, val in SYNTHETIC_DEMO_PROFILES[default_key]["values"].items():
            st.session_state[f"feat_{col}"] = float(val)


def _apply_synthetic_preset(profile_key: str) -> None:
    profile = SYNTHETIC_DEMO_PROFILES[profile_key]
    st.session_state["manual_preset_name"] = profile["title"]
    for col, val in profile["values"].items():
        st.session_state[f"feat_{col}"] = float(val)


def _run_and_store_single_prediction(
    predictor: BreastWisePredictor,
    feature_values: dict[str, float],
    source_label: str,
) -> dict[str, Any]:
    pred = predictor.predict_single(feature_values, allow_column_reorder=False)
    frame = pd.DataFrame([feature_values], columns=list(PREDICTOR_COLUMNS))
    advisories = predictor.check_training_range_advisories(frame)
    explanation = predictor.explain_single_perturbation(
        feature_values, allow_column_reorder=False
    )
    bundle = {
        "mode": "single",
        "source_label": source_label,
        "predictions": [pred],
        "advisories": advisories,
        "explanations": [explanation],
        "input_records": [dict(feature_values)],
    }
    st.session_state["last_prediction_bundle"] = bundle
    return bundle


def _render_perturbation_chart(explanation: dict[str, Any], top_k: int = 10) -> None:
    top_items = explanation["contributions"][:top_k]
    features = [item["feature"] for item in reversed(top_items)]
    deltas = [item["delta_margin"] for item in reversed(top_items)]
    colors = ["#dc2626" if d >= 0.0 else "#0d9488" for d in deltas]

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bars = ax.barh(features, deltas, color=colors, edgecolor="none", alpha=0.90)
    ax.axvline(0.0, color="#475569", linewidth=1.0, linestyle="--")
    ax.set_xlabel("Margin Change When Feature Moves From Training Mean to Input Value")
    ax.set_title(f"Top {top_k} Local Single-Feature Perturbation Influences")
    ax.grid(axis="x", linestyle=":", alpha=0.4)

    for bar, val in zip(bars, deltas):
        offset = 0.012 if val >= 0 else -0.012
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:+.4f}",
            va="center",
            ha=ha,
            fontsize=8.5,
        )

    xlim = ax.get_xlim()
    pad = max(abs(xlim[0]), abs(xlim[1]), 0.15) * 0.24
    ax.set_xlim(xlim[0] - pad, xlim[1] + pad)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def _render_single_result_card(
    pred: dict[str, Any],
    advisories: list[str],
    explanation: dict[str, Any] | None = None,
    show_full_explanation: bool = False,
) -> None:
    is_malignant = pred["predicted_label"] == "M"
    badge_cls = "bw-badge-malignant" if is_malignant else "bw-badge-benign"
    st.markdown(
        f'<div class="bw-card">'
        f'<div><strong>Model Classification Output:</strong> '
        f'<span class="{badge_cls}">{pred["display_label"]}</span></div>'
        f'<div style="margin-top:0.55rem;font-size:0.9rem;opacity:0.9;">'
        f'Model: <code>{pred["model_id"]}</code> ({pred["display_name"]}) &nbsp;|&nbsp; '
        f'Verified Artifact SHA-256: <code>{pred["artifact_sha256_short"]}</code></div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted Class", pred["display_label"])
    c2.metric("Uncalibrated SVM Margin", f"{pred['score']:+.6f}")
    c3.metric("Operating Threshold", f"{pred['threshold']:.1f}")
    c4.metric("Distance From Boundary", f"{pred['distance_from_threshold']:.6f}")

    st.caption(
        f"Score type: `{pred['score_type']}`. Scores >= {pred['threshold']:.1f} map to "
        "Malignant (M) and scores < 0.0 map to Benign (B). This SVM margin is NOT a calibrated "
        "probability and does not represent clinical cancer risk or rule out disease."
    )

    for note in advisories:
        st.warning(f"Input range advisory: {note}")

    if show_full_explanation and explanation is not None:
        st.markdown("#### Local Single-Feature Perturbation Sensitivity")
        st.info(
            "Each bar shows how the frozen SVM decision margin changes when one feature is moved "
            "from the training-set mean (from the frozen StandardScaler) to the submitted input "
            "value while holding the other 29 features fixed at the input. Red bars push the "
            "margin toward Malignant (M); teal bars push toward Benign (B). This is a local model "
            "sensitivity view—not causal biology and not equivalent to multi-background Shapley "
            "values (see Performance -> Explainability for registered 50-background SHAP)."
        )
        _render_perturbation_chart(explanation, top_k=10)
        top_df = pd.DataFrame(explanation["contributions"][:10])[
            [
                "feature",
                "input_value",
                "training_mean",
                "z_score",
                "delta_margin",
                "direction_toward",
            ]
        ].rename(
            columns={
                "feature": "Feature",
                "input_value": "Submitted Value",
                "training_mean": "Training Mean",
                "z_score": "Std. Z-Score",
                "delta_margin": "Margin Delta",
                "direction_toward": "Pushes Toward",
            }
        )
        st.dataframe(top_df, width="stretch", hide_index=True)


def _render_home_page(
    predictor: BreastWisePredictor,
    manifest_data: dict[str, Any] | None,
    split_summary: dict[str, Any] | None,
) -> None:
    st.markdown(
        """
        <div class="bw-hero">
            <h1>BreastWise AI</h1>
            <p><strong>An Explainable Machine Learning-Based Breast Cancer Classification and Decision Support Prototype</strong><br/>
            CSE431 Machine Learning &middot; Fall 2026 &middot; Group 05</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_disclaimer_banner()

    cv_metrics = (manifest_data or {}).get("selection_rationale", {}).get("selected_cv_metrics", {})
    roc_auc_mean = cv_metrics.get("roc_auc_mean")
    roc_auc_sd = cv_metrics.get("roc_auc_sd")
    rec_mean = cv_metrics.get("malignant_recall_sensitivity_mean")
    rec_sd = cv_metrics.get("malignant_recall_sensitivity_sd")
    train_n = (split_summary or {}).get("counts", {}).get("train", {}).get("total", 455)
    test_n = (split_summary or {}).get("counts", {}).get("test", {}).get("total", 114)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Frozen Selected Model", predictor.metadata.model_id)
    k2.metric(
        "5-Fold CV ROC-AUC (Train)",
        f"{roc_auc_mean:.4f} ± {roc_auc_sd:.4f}" if roc_auc_mean is not None else "N/A",
    )
    k3.metric(
        "5-Fold CV Recall M (Train)",
        f"{rec_mean:.4f} ± {rec_sd:.4f}" if rec_mean is not None else "N/A",
    )
    k4.metric(
        f"Held-Out Test (n={test_n})",
        "Evaluated" if predictor.metadata.held_out_test_opened else "Locked / Pending",
    )
    st.caption(
        f"Training metrics source: `models/frozen/freeze_manifest.json` & `TAB10` "
        f"(Training-Only 5-Fold Stratified CV, n_train = {train_n}). "
        f"Held-out test partition (n_test = {test_n}) remains unopened until final evaluation."
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("What This Prototype Demonstrates")
        st.markdown(
            """
            - **Leakage-Safe Frozen Pipeline:** Runs the exact serialized
              `FeatureContractValidator -> StandardScaler -> RBF-SVC` artifact verified by SHA-256
              on startup—zero retraining at runtime and zero duplicated scaling logic.
            - **Strict 30-Feature Validation:** Checks exact WDBC feature names, canonical column
              order, numeric types, and finite values without silent imputation or coercion.
            - **Transparent Model Comparison & Explainability:** Displays registered training-only
              5-fold cross-validation metrics across eight models in six families alongside
              global/local SHAP attributions and methodological caveats.
            """
        )

    with col_right:
        st.subheader("Prototype Scope & Safety Boundaries")
        st.markdown(
            """
            - **Educational Use Only:** Built exclusively on the public UCI Breast Cancer Wisconsin
              (Diagnostic) dataset (`569` historical digitized FNA cell-nucleus records).
            - **No Clinical Diagnosis:** A **Benign (B)** output does *not* confirm that a person
              is healthy or rule out disease, and a **Malignant (M)** output is *not* a clinical
              diagnosis.
            - **Privacy & In-Memory Handling:** Do **not** enter or upload real patient records or
              identifiers. Uploaded CSV files are processed strictly in memory and discarded
              immediately without logging or disk persistence.
            """
        )

    st.subheader("Quick Start")
    st.markdown(
        """
        1. Open **Predict** in the left sidebar to load one of the synthetic educational profiles
           (derived strictly from aggregate class medians in `TAB03`) or upload a 30-column CSV.
        2. Review the classification output, uncalibrated SVM decision margin, and local
           perturbation chart in **Result**.
        3. Explore training-only cross-validation tables, tuning comparisons, and SHAP figures in
           **Performance**, or inspect provenance and limitations in **Dataset / About**.
        """
    )


def _render_predict_page(predictor: BreastWisePredictor) -> None:
    st.title("Predict (30-Feature WDBC Contract)")
    _render_disclaimer_banner()
    _init_manual_form_state()

    input_mode = st.radio(
        "Select Input Mode",
        options=["Manual 30-Feature Form", "In-Memory CSV Upload"],
        horizontal=True,
        key="predict_input_mode",
    )

    if input_mode == "Manual 30-Feature Form":
        st.subheader("Synthetic Educational Presets (Aggregate Class Medians Only)")
        st.caption(
            "Presets are constructed strictly from class medians reported in `TAB03`. "
            "They are synthetic educational examples—not real patient records."
        )
        b1, b2, b3 = st.columns(3)
        if b1.button("Load Synthetic Benign-Like Demo", width="stretch"):
            _apply_synthetic_preset("synthetic_benign_median")
        if b2.button("Load Synthetic Malignant-Like Demo", width="stretch"):
            _apply_synthetic_preset("synthetic_malignant_median")
        if b3.button("Load Synthetic Intermediate Demo", width="stretch"):
            _apply_synthetic_preset("synthetic_intermediate_midpoint")

        st.caption(f"Currently loaded values: **{st.session_state['manual_preset_name']}**")

        with st.form("manual_prediction_form"):
            group_tabs = st.tabs(list(FEATURE_GROUPS.keys()))
            for tab, (_, cols) in zip(group_tabs, FEATURE_GROUPS.items()):
                with tab:
                    left_col, right_col = st.columns(2)
                    for idx, col_name in enumerate(cols):
                        target_col = left_col if idx % 2 == 0 else right_col
                        target_col.number_input(
                            label=col_name,
                            min_value=0.0,
                            step=0.01 if "mean" in col_name or "worst" in col_name else 0.001,
                            format="%.6f",
                            key=f"feat_{col_name}",
                        )

            submitted = st.form_submit_button(
                "Run Frozen Pipeline Prediction",
                type="primary",
                width="stretch",
            )

        if submitted:
            feature_values = {
                col: float(st.session_state[f"feat_{col}"]) for col in PREDICTOR_COLUMNS
            }
            try:
                bundle = _run_and_store_single_prediction(
                    predictor=predictor,
                    feature_values=feature_values,
                    source_label=f"Manual 30-Feature Input ({st.session_state['manual_preset_name']})",
                )
                st.success(
                    "Prediction completed via the verified frozen pipeline. "
                    "Open the Result view in the sidebar for the full local perturbation breakdown."
                )
                _render_single_result_card(
                    pred=bundle["predictions"][0],
                    advisories=bundle["advisories"],
                    explanation=bundle["explanations"][0],
                    show_full_explanation=False,
                )
            except InputValidationError as exc:
                st.error(f"Input validation failed: {exc}")
            except ArtifactIntegrityError as exc:
                st.error(f"Model verification failed: {exc}")

    else:
        st.subheader("In-Memory CSV Batch Prediction")
        st.info(
            "CSV files are validated and scored strictly in memory and discarded after processing. "
            "No uploaded feature values are stored or logged. Never upload real patient records "
            "or identifier/diagnosis columns (`id`, `diagnosis`)."
        )

        st.download_button(
            label="Download Synthetic 30-Feature Sample CSV (3 Demo Rows)",
            data=build_synthetic_sample_csv(include_midpoint=True),
            file_name="breastwise_synthetic_sample_30features.csv",
            mime="text/csv",
        )

        allow_reorder = st.checkbox(
            "Allow explicit column alignment by exact WDBC feature name (off = strict canonical order)",
            value=False,
            key="csv_allow_reorder",
        )

        uploaded = st.file_uploader(
            "Upload CSV with the exact 30 WDBC feature columns",
            type=["csv"],
            key="csv_uploader",
        )

        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            try:
                validated_df = predictor.parse_csv_bytes(
                    raw_bytes, allow_column_reorder=allow_reorder
                )
                preds = predictor.predict_dataframe(
                    validated_df, allow_column_reorder=False
                )
                advisories = predictor.check_training_range_advisories(validated_df)
                records = validated_df.to_dict(orient="records")
                explanations = [
                    predictor.explain_single_perturbation(rec, allow_column_reorder=False)
                    for rec in records[: min(len(records), 25)]
                ]
                st.session_state["last_prediction_bundle"] = {
                    "mode": "batch",
                    "source_label": f"In-Memory CSV Upload ({len(preds)} row(s))",
                    "predictions": preds,
                    "advisories": advisories,
                    "explanations": explanations,
                    "input_records": records,
                }
                st.success(
                    f"Validated and scored {len(preds)} row(s) in memory using "
                    f"{predictor.metadata.model_id}."
                )
                for note in advisories:
                    st.warning(f"Input range advisory: {note}")
                summary_df = pd.DataFrame(preds)[
                    [
                        "row_index",
                        "display_label",
                        "score_rounded",
                        "threshold",
                        "distance_from_threshold",
                        "model_id",
                    ]
                ].rename(
                    columns={
                        "row_index": "Row Index",
                        "display_label": "Predicted Class",
                        "score_rounded": "Uncalibrated SVM Margin",
                        "threshold": "Threshold",
                        "distance_from_threshold": "Distance From Boundary",
                        "model_id": "Model ID",
                    }
                )
                st.dataframe(summary_df, width="stretch", hide_index=True)
                st.caption(
                    "Open **Result** in the sidebar to inspect row-level local perturbation details."
                )
            except InputValidationError as exc:
                st.error(f"CSV validation failed: {exc}")
            except ArtifactIntegrityError as exc:
                st.error(f"Model verification failed: {exc}")


def _render_result_page(predictor: BreastWisePredictor) -> None:
    st.title("Result & Local Feature Influence")
    _render_disclaimer_banner()

    bundle = st.session_state.get("last_prediction_bundle")
    if bundle is None:
        st.info(
            "No prediction has been run in this session yet. Use **Predict** in the sidebar "
            "or run a synthetic educational demo directly below."
        )
        c1, c2 = st.columns(2)
        if c1.button("Run Synthetic Benign-Like Demo Now", type="primary", width="stretch"):
            _apply_synthetic_preset("synthetic_benign_median")
            bundle = _run_and_store_single_prediction(
                predictor=predictor,
                feature_values=SYNTHETIC_DEMO_PROFILES["synthetic_benign_median"]["values"],
                source_label=SYNTHETIC_DEMO_PROFILES["synthetic_benign_median"]["title"],
            )
        elif c2.button("Run Synthetic Malignant-Like Demo Now", width="stretch"):
            _apply_synthetic_preset("synthetic_malignant_median")
            bundle = _run_and_store_single_prediction(
                predictor=predictor,
                feature_values=SYNTHETIC_DEMO_PROFILES["synthetic_malignant_median"]["values"],
                source_label=SYNTHETIC_DEMO_PROFILES["synthetic_malignant_median"]["title"],
            )

    if bundle is None:
        return

    st.caption(f"Input Source: **{bundle['source_label']}**")
    preds: list[dict[str, Any]] = bundle["predictions"]

    if bundle["mode"] == "single" or len(preds) == 1:
        _render_single_result_card(
            pred=preds[0],
            advisories=bundle["advisories"],
            explanation=bundle["explanations"][0] if bundle["explanations"] else None,
            show_full_explanation=True,
        )
    else:
        n_m = sum(1 for p in preds if p["predicted_label"] == "M")
        n_b = len(preds) - n_m
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Scored Rows", len(preds))
        m2.metric("Predicted Benign (B)", n_b)
        m3.metric("Predicted Malignant (M)", n_m)

        summary_df = pd.DataFrame(preds)[
            [
                "row_index",
                "display_label",
                "score_rounded",
                "threshold",
                "distance_from_threshold",
                "model_id",
            ]
        ].rename(
            columns={
                "row_index": "Row Index",
                "display_label": "Predicted Class",
                "score_rounded": "Uncalibrated SVM Margin",
                "threshold": "Threshold",
                "distance_from_threshold": "Distance From Boundary",
                "model_id": "Model ID",
            }
        )
        st.dataframe(summary_df, width="stretch", hide_index=True)

        st.markdown("#### Inspect Individual Row Breakdown")
        max_explained = len(bundle["explanations"])
        row_idx = st.selectbox(
            "Select Row Index to Inspect",
            options=list(range(max_explained)),
            format_func=lambda i: (
                f"Row {i} — {preds[i]['display_label']} (margin {preds[i]['score']:+.4f})"
            ),
        )
        _render_single_result_card(
            pred=preds[row_idx],
            advisories=bundle["advisories"],
            explanation=bundle["explanations"][row_idx],
            show_full_explanation=True,
        )

    with st.expander("Verified Frozen Model & Contract Metadata", expanded=False):
        meta = predictor.metadata
        st.json(
            {
                "freeze_id": meta.freeze_id,
                "model_id": meta.model_id,
                "display_name": meta.display_name,
                "family": meta.family,
                "preprocessing_branch": meta.preprocessing_branch,
                "estimator_class": meta.estimator_class,
                "estimator_params": meta.estimator_params,
                "score_type": meta.score_type,
                "operating_threshold": meta.operating_threshold,
                "classes_order": list(meta.classes_order),
                "artifact_sha256": meta.artifact_sha256,
                "feature_contract_version": meta.feature_contract_version,
                "feature_contract_sha256": meta.feature_contract_sha256,
            }
        )


def _render_performance_page(
    predictor: BreastWisePredictor,
    split_summary: dict[str, Any] | None,
) -> None:
    st.title("Model Performance & Registered Explainability")

    train_n = (split_summary or {}).get("counts", {}).get("train", {}).get("total", 455)
    train_b = (split_summary or {}).get("counts", {}).get("train", {}).get("B", 285)
    train_m = (split_summary or {}).get("counts", {}).get("train", {}).get("M", 170)
    test_n = (split_summary or {}).get("counts", {}).get("test", {}).get("total", 114)

    if not predictor.metadata.held_out_test_opened:
        st.info(
            f"**Evaluation Partition Notice (Held-Out Test Pending):** All metrics, confusion "
            f"counts, ROC curves, and explainability artifacts displayed below come strictly from "
            f"**Training-Only 5-Fold Stratified Cross-Validation** (`n_train = {train_n}`: "
            f"{train_b} Benign, {train_m} Malignant). The **Held-Out Test Set** "
            f"(`n_test = {test_n}`) remains locked and unopened until final single-run evaluation."
        )

    tab_sel, tab_base, tab_xai = st.tabs(
        [
            "Candidate Ranking & Tuning (TAB09–TAB10)",
            "Eight Baselines Across Six Families (TAB07)",
            "Global & Local SHAP Explainability (TAB11 / XAI001)",
        ]
    )

    with tab_sel:
        st.subheader("All 11 Registered Candidates — Training-Only 5-Fold CV")
        tab10 = _load_csv_file(str(TABLES_DIR / "TAB10_all_candidates_cv_ranking.csv"))
        if tab10 is not None:
            st.dataframe(tab10, width="stretch", hide_index=True)
            st.caption(
                "Source: `reports/tables/TAB10_all_candidates_cv_ranking.csv` "
                "(Partition: Training-Only 5-Fold CV, n_train = 455; Positive Class = Malignant [1])."
            )
        else:
            st.warning("Registered table TAB10 was not found.")

        st.subheader("Preregistered Hyperparameter Tuning: Before vs. After")
        tab09 = _load_csv_file(str(TABLES_DIR / "TAB09_tuning_before_after_comparison.csv"))
        if tab09 is not None:
            st.dataframe(tab09, width="stretch", hide_index=True)
            st.caption(
                "Source: `reports/tables/TAB09_tuning_before_after_comparison.csv` "
                "(170 grid candidates across 3 families, 850 total training-only CV fits, 0 warnings)."
            )

        fig10 = FIGURES_DIR / "FIG10_tuning_before_after.png"
        if fig10.is_file():
            st.image(
                str(fig10),
                caption="FIG10 — Before vs. After Preregistered Tuning (Training-Only 5-Fold CV, n_train = 455).",
                width="stretch",
            )

    with tab_base:
        st.subheader("Eight Leakage-Safe Baseline Models — Training-Only 5-Fold CV")
        tab07 = _load_csv_file(str(TABLES_DIR / "TAB07_baseline_cv_comparison.csv"))
        if tab07 is not None:
            st.dataframe(tab07, width="stretch", hide_index=True)
            st.caption(
                "Source: `reports/tables/TAB07_baseline_cv_comparison.csv` "
                "(Partition: Training-Only 5-Fold CV, n_train = 455)."
            )
        else:
            st.warning("Registered table TAB07 was not found.")

        for fig_name, caption in (
            (
                "FIG07_baseline_metric_comparison.png",
                "FIG07 — Baseline 5-Fold CV Metric Comparison Across Eight Models (Training-Only).",
            ),
            (
                "FIG08_baseline_oof_roc_curves.png",
                "FIG08 — Out-of-Fold ROC Curves for Eight Baselines (Training-Only, n_train = 455).",
            ),
            (
                "FIG09_baseline_oof_confusion_matrices.png",
                "FIG09 — Out-of-Fold Confusion Matrices (Training-Only, Positive Class = Malignant [1]).",
            ),
        ):
            fig_path = FIGURES_DIR / fig_name
            if fig_path.is_file():
                st.image(str(fig_path), caption=caption, width="stretch")

    with tab_xai:
        st.subheader("Registered Global & Local Explainability (XAI001)")
        xai_report = _load_json_file(str(XAI_REPORT_PATH))
        if xai_report:
            st.markdown(
                f"**Explained Artifact:** `{xai_report['model_id']}` "
                f"(SHA-256 `{xai_report['artifact_sha256'][:12]}...`)  \n"
                f"**Methods:** `{xai_report['explainer_method']}` "
                f"(SHAP `{xai_report['shap_version']}`, `n_background = {xai_report['n_background']}`, "
                f"`n_global_eval = {xai_report['n_global_eval']}`, "
                f"`n_perm_repeats = {xai_report['n_perm_repeats']}`, training partition only)."
            )
            for caveat in xai_report.get("caveats", []):
                st.warning(caveat)

        tab11 = _load_csv_file(str(TABLES_DIR / "TAB11_global_xai_importance.csv"))
        if tab11 is not None:
            st.dataframe(tab11.head(15), width="stretch", hide_index=True)
            st.caption(
                "Source: `reports/tables/TAB11_global_xai_importance.csv` "
                "(Top 15 of 30 features ranked by mean |SHAP| on training-only evaluation subset)."
            )

        fig11 = FIGURES_DIR / "FIG11_global_xai_importance.png"
        if fig11.is_file():
            st.image(
                str(fig11),
                caption="FIG11 — Global Feature Importance (Mean |SHAP| and Permutation ROC-AUC Drop, Training-Only).",
                width="stretch",
            )

        fig12 = FIGURES_DIR / "FIG12_local_shap_cases.png"
        if fig12.is_file():
            st.image(
                str(fig12),
                caption="FIG12 — Local SHAP Explanations for Three Training OOF Reference Cases (Canonical Benign, Canonical Malignant, Borderline OOF Error).",
                width="stretch",
            )


def _render_about_page(
    predictor: BreastWisePredictor,
    split_summary: dict[str, Any] | None,
) -> None:
    st.title("Dataset Provenance, Limitations & Project Team")
    _render_disclaimer_banner()

    st.subheader("Official Dataset Provenance")
    st.markdown(
        """
        - **Dataset:** Breast Cancer Wisconsin (Diagnostic) — WDBC
        - **Repository:** UCI Machine Learning Repository (Dataset ID `17`)
        - **DOI:** `10.24432/C5DW2B` &nbsp;|&nbsp; **License:** `CC BY 4.0`
        - **Original Authors:** William H. Wolberg, W. Nick Street, Olvi L. Mangasarian (University of Wisconsin)
        - **Feature Structure:** 30 continuous numeric predictors describing 10 cell-nucleus properties
          (`radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`,
          `concave_points`, `symmetry`, `fractal_dimension`) summarized as **Mean**, **Standard Error (SE)**,
          and **Worst (largest)** values per digitized fine-needle aspirate (FNA) image.
        - **Target Encoding:** `B -> 0` (Benign) and `M -> 1` (Malignant, positive class). Sample identifier
          (`id`) is strictly excluded from model features.
        """
    )

    tab01 = _load_csv_file(str(TABLES_DIR / "TAB01_schema_and_class_summary.csv"))
    if tab01 is not None:
        with st.expander("Verified Dataset Audit Summary (TAB01)", expanded=True):
            st.dataframe(tab01, width="stretch", hide_index=True)

    if split_summary:
        counts = split_summary.get("counts", {})
        split_rows = [
            {
                "Partition": "Full WDBC Dataset",
                "Total Rows": counts.get("full", {}).get("total"),
                "Benign (B = 0)": f"{counts.get('full', {}).get('B')} ({counts.get('full', {}).get('B_pct')}%)",
                "Malignant (M = 1)": f"{counts.get('full', {}).get('M')} ({counts.get('full', {}).get('M_pct')}%)",
            },
            {
                "Partition": "Training / 5-Fold CV Pool (80%)",
                "Total Rows": counts.get("train", {}).get("total"),
                "Benign (B = 0)": f"{counts.get('train', {}).get('B')} ({counts.get('train', {}).get('B_pct')}%)",
                "Malignant (M = 1)": f"{counts.get('train', {}).get('M')} ({counts.get('train', {}).get('M_pct')}%)",
            },
            {
                "Partition": "Locked Held-Out Test Split (20%)",
                "Total Rows": counts.get("test", {}).get("total"),
                "Benign (B = 0)": f"{counts.get('test', {}).get('B')} ({counts.get('test', {}).get('B_pct')}%)",
                "Malignant (M = 1)": f"{counts.get('test', {}).get('M')} ({counts.get('test', {}).get('M_pct')}%)",
            },
        ]
        st.subheader("Locked Partition Summary (SPLIT001)")
        st.dataframe(pd.DataFrame(split_rows), width="stretch", hide_index=True)

    st.subheader("Key Limitations & Responsible-Use Boundaries")
    st.markdown(
        """
        1. **Historical Single-Center Cohort:** WDBC contains 569 records collected from one clinical
           setting in the 1990s using digitized FNA microscopy; performance does not generalize
           to modern imaging workflows, mammography, or diverse clinical populations.
        2. **Feature Collinearity:** Geometric features (`radius`, `perimeter`, `area`) and contour
           features (`concavity`, `concave_points`) are strongly correlated, which spreads local
           and global attribution credit across correlated predictors.
        3. **Uncalibrated SVM Margin:** The frozen RBF-SVM exposes `decision_function` margins
           around `0.0`, not calibrated clinical probabilities.
        4. **Non-Clinical Prototype:** This application is built solely for coursework demonstration
           (`CSE431 Machine Learning`) and must never be used for patient diagnosis, screening,
           triage, or treatment decisions.
        """
    )

    st.subheader("Project Team — CSE431 Machine Learning (Fall 2026 · Group 05)")
    team_df = pd.DataFrame(TEAM_MEMBERS).rename(
        columns={"name": "Member Name", "student_id": "Student ID", "role": "Primary Contribution Area"}
    )
    st.dataframe(team_df, width="stretch", hide_index=True)

    with st.expander("Frozen Artifact & Runtime Environment Details", expanded=False):
        meta = predictor.metadata
        st.json(
            {
                "model_id": meta.model_id,
                "artifact_filename": meta.artifact_filename,
                "artifact_sha256": meta.artifact_sha256,
                "artifact_size_bytes": meta.artifact_size_bytes,
                "feature_contract_version": meta.feature_contract_version,
                "feature_contract_sha256": meta.feature_contract_sha256,
                "held_out_test_opened": meta.held_out_test_opened,
                "frozen_training_environment": meta.environment,
            }
        )


def main() -> None:
    st.set_page_config(
        page_title="BreastWise AI — Educational ML Prototype",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    manifest_path_str = os.environ.get(
        "BREASTWISE_MANIFEST_PATH", str(DEFAULT_MANIFEST_PATH)
    )
    artifact_path_override = os.environ.get("BREASTWISE_ARTIFACT_PATH")

    try:
        predictor = _get_verified_predictor(manifest_path_str, artifact_path_override)
    except ArtifactIntegrityError as exc:
        st.title("BreastWise AI — Artifact Verification Halted")
        _render_disclaimer_banner()
        st.error(
            f"Verified frozen model pipeline could not be loaded: {exc}\n\n"
            "Per project safety policy, this application fails closed and never retrains "
            "models on startup."
        )
        st.stop()
        return

    manifest_data = _load_json_file(manifest_path_str)
    split_summary = _load_json_file(str(SPLITS_DIR / "SPLIT001_summary.json"))

    with st.sidebar:
        st.markdown("## BreastWise AI")
        st.caption("CSE431 Machine Learning · Fall 2026 · Group 05")
        selected_page = st.radio(
            "Navigation",
            options=list(NAV_PAGES),
            key="nav_page",
        )
        st.divider()
        st.markdown("**Verified Frozen Pipeline**")
        st.markdown(
            f"- Model: `{predictor.metadata.model_id}`  \n"
            f"- Type: `{predictor.metadata.display_name}`  \n"
            f"- SHA-256: `{predictor.metadata.artifact_sha256_short}`  \n"
            f"- Score: Uncalibrated SVM margin (`t = {predictor.metadata.operating_threshold:.1f}`)  \n"
            f"- Held-Out Test: `{'Evaluated' if predictor.metadata.held_out_test_opened else 'Locked / Pending'}`"
        )
        st.divider()
        st.caption(
            "Educational research prototype only — not a medical device. "
            "Do not submit real patient records."
        )

    if selected_page == "Home":
        _render_home_page(predictor, manifest_data, split_summary)
    elif selected_page == "Predict":
        _render_predict_page(predictor)
    elif selected_page == "Result":
        _render_result_page(predictor)
    elif selected_page == "Performance":
        _render_performance_page(predictor, split_summary)
    else:
        _render_about_page(predictor, split_summary)


if __name__ == "__main__":
    main()
