"""BreastWise AI — Explainable Machine Learning Prototype (Streamlit App).

Serves verified inference exclusively through the frozen Scikit-learn Pipeline
(models/frozen/breastwise_selected_pipeline.joblib) validated against its
registered SHA-256 digest in models/frozen/freeze_manifest.json.

Run locally from repository root:
    streamlit run app/app.py
"""

from __future__ import annotations

import html
import json
import os
import sys
import urllib.parse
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
FINAL_EVAL_PATH = REPO_ROOT / "reports" / "evaluation" / "EVAL_FINAL_TEST_S07.json"
DISCLAIMER_ASSET_PATH = REPO_ROOT / "app" / "assets" / "disclaimer.txt"

TEAM_MEMBERS: list[dict[str, str]] = [
    {
        "initials": "AN",
        "name": "Al-Javin Nishu",
        "student_id": "232-15-226",
        "role": "Scope, Dataset Provenance & Integration",
    },
    {
        "initials": "AA",
        "name": "Akhtaruzzaman Anik",
        "student_id": "232-15-252",
        "role": "Team Lead, Data, Preprocessing, Modeling & App Engineering",
    },
    {
        "initials": "ZA",
        "name": "Alzubair Ahmed",
        "student_id": "232-15-591",
        "role": "Model Tuning & Evaluation Review",
    },
    {
        "initials": "RA",
        "name": "Rayan Ahmed",
        "student_id": "232-15-847",
        "role": "Explainability (XAI) & Validation",
    },
    {
        "initials": "NS",
        "name": "Nafis Sadiq",
        "student_id": "232-15-895",
        "role": "Reporting, Visualization & Presentation",
    },
]

NAV_PAGES: tuple[str, ...] = (
    "Home",
    "Predict",
    "Result",
    "Performance",
    "Dataset / About",
)

NAV_DISPLAY_LABELS: dict[str, str] = {
    "Home": "Overview",
    "Predict": "Predict",
    "Result": "Result & XAI",
    "Performance": "Benchmarks",
    "Dataset / About": "Dataset & Team",
}

# Crisp vector SVG icons (Lucide-inspired, zero emojis anywhere)
_SVG_PATHS: dict[str, str] = {
    "home": '<path d="M3 10.5L12 3l9 7.5"/><path d="M5 9.5V20a1 1 0 0 0 1 1h4v-6h4v6h4a1 1 0 0 0 1-1V9.5"/>',
    "predict": '<path d="M9 3h6"/><path d="M10 3v5.5L4.8 18.2A2 2 0 0 0 6.5 21h11a2 2 0 0 0 1.7-2.8L14 8.5V3"/><path d="M8.5 14h7"/>',
    "result": '<path d="M3 3v18h18"/><rect x="7" y="10" width="3" height="7" rx="1"/><rect x="12" y="6" width="3" height="11" rx="1"/><rect x="17" y="13" width="3" height="4" rx="1"/>',
    "performance": '<path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/>',
    "about": '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M9 12l2 2 4-4"/>',
    "alert": '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "lock": '<rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5"/>',
    "check": '<polyline points="20 6 9 17 4 12"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>',
    "arrow": '<line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/>',
    "menu": '<line x1="4" y1="7" x2="20" y2="7"/><line x1="4" y1="12" x2="20" y2="12"/><line x1="4" y1="17" x2="20" y2="17"/>',
    "close_drawer": '<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>',
}


def _svg_icon(name: str, color: str = "currentColor", size: int = 16) -> str:
    paths = _SVG_PATHS.get(name, _SVG_PATHS["activity"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.9" '
        f'stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">'
        f"{paths}</svg>"
    )


def _svg_data_uri(name: str, color: str) -> str:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        f"{_SVG_PATHS[name]}</svg>"
    )
    return "data:image/svg+xml;utf8," + urllib.parse.quote(svg)


def _brand_logo_svg(size: int = 20) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        'fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9" opacity="0.92"/>'
        '<circle cx="12" cy="12" r="3.4" fill="#FFFFFF" stroke="none"/>'
        '<path d="M12 3v3.8M12 17.2V21M3 12h3.8M17.2 12H21" opacity="0.88"/>'
        "</svg>"
    )


def _set_nav_page(page_name: str) -> None:
    st.session_state["nav_page"] = page_name


def _toggle_theme() -> None:
    st.session_state["ui_dark_mode"] = not bool(st.session_state.get("ui_dark_mode", False))


def _render_html(markup: str) -> None:
    """Render HTML safely without CommonMark 4-space indented code-block artifacts."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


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


def _theme_tokens(dark_mode: bool) -> dict[str, str]:
    if dark_mode:
        return {
            "bg": "#080D1C",
            "bg_mesh": (
                "radial-gradient(ellipse 70% 42% at 50% -6%, rgba(99, 102, 241, 0.22), transparent 65%), "
                "radial-gradient(circle at 88% 12%, rgba(20, 184, 166, 0.11), transparent 36%)"
            ),
            "sidebar_bg": "#0C1326",
            "surface": "#111A31",
            "surface_alt": "#172342",
            "surface_glass": "rgba(17, 26, 49, 0.92)",
            "border": "#223156",
            "border_strong": "#334778",
            "text": "#F8FAFC",
            "text_sec": "#CBD5E1",
            "text_muted": "#94A3B8",
            "accent": "#818CF8",
            "accent_strong": "#4F46E5",
            "accent_grad": "linear-gradient(135deg, #4F46E5 0%, #6366F1 60%, #4338CA 100%)",
            "btn_primary_bg": "linear-gradient(135deg, #4F46E5 0%, #6366F1 60%, #4338CA 100%)",
            "btn_primary_fg": "#FFFFFF",
            "btn_primary_border": "#4F46E5",
            "accent_soft": "rgba(99, 102, 241, 0.18)",
            "accent_border": "rgba(129, 140, 248, 0.45)",
            "pill_track_bg": "#0C1326",
            "pill_inactive_bg": "rgba(99, 102, 241, 0.16)",
            "pill_inactive_hover": "rgba(99, 102, 241, 0.28)",
            "pill_inactive_text": "#C7D2FE",
            "pill_active_bg": "linear-gradient(135deg, #4F46E5 0%, #6366F1 100%)",
            "pill_active_text": "#FFFFFF",
            "nav_hover": "rgba(148, 163, 184, 0.12)",
            "nav_icon": "#94A3B8",
            "nav_icon_active": "#818CF8",
            "nav_text": "#CBD5E1",
            "nav_active_text": "#EEF2FF",
            "logo_bg": "linear-gradient(135deg, #4F46E5 0%, #6366F1 60%, #4338CA 100%)",
            "logo_border": "transparent",
            "disclaimer_bg": "rgba(217, 119, 6, 0.12)",
            "disclaimer_border": "rgba(245, 158, 11, 0.34)",
            "disclaimer_accent": "#F59E0B",
            "disclaimer_text": "#FDE68A",
            "disclaimer_strong": "#FBBF24",
            "status_bg": "rgba(16, 185, 129, 0.15)",
            "status_border": "rgba(52, 211, 153, 0.35)",
            "status_text": "#6EE7B7",
            "status_dot": "#34D399",
            "lock_bg": "rgba(245, 158, 11, 0.13)",
            "lock_border": "rgba(251, 191, 36, 0.30)",
            "lock_text": "#FCD34D",
            "meta_bg": "#172342",
            "meta_text": "#CBD5E1",
            "benign_hero": "linear-gradient(135deg, rgba(13, 148, 136, 0.22) 0%, #111A31 68%)",
            "benign_border": "rgba(45, 212, 191, 0.42)",
            "benign_badge_bg": "rgba(20, 184, 166, 0.22)",
            "benign_badge_text": "#99F6E4",
            "malignant_hero": "linear-gradient(135deg, rgba(225, 29, 72, 0.22) 0%, #111A31 68%)",
            "malignant_border": "rgba(251, 113, 133, 0.42)",
            "malignant_badge_bg": "rgba(225, 29, 72, 0.22)",
            "malignant_badge_text": "#FECDD3",
            "shadow": "0 1px 2px rgba(2, 6, 23, 0.45), 0 12px 30px -14px rgba(2, 6, 23, 0.72)",
            "input_bg": "#0A1124",
            "gauge_mid": "#F8FAFC",
            "flow_num_bg": "rgba(99, 102, 241, 0.18)",
            "flow_num_text": "#A5B4FC",
            "avatar_bg": "rgba(99, 102, 241, 0.18)",
            "avatar_border": "rgba(129, 140, 248, 0.40)",
            "avatar_text": "#C7D2FE",
            "code_bg": "#1B284B",
            "code_text": "#A5B4FC",
            "tile_sky_bg": "rgba(99, 102, 241, 0.18)",
            "tile_sky_fg": "#818CF8",
            "tile_teal_bg": "rgba(20, 184, 166, 0.16)",
            "tile_teal_fg": "#2DD4BF",
            "tile_emerald_bg": "rgba(16, 185, 129, 0.16)",
            "tile_emerald_fg": "#34D399",
            "tile_amber_bg": "rgba(245, 158, 11, 0.16)",
            "tile_amber_fg": "#FBBF24",
            "tile_rose_bg": "rgba(244, 63, 94, 0.16)",
            "tile_rose_fg": "#FB7185",
            "hero_surface": "linear-gradient(135deg, #0D132B 0%, #1E1B4B 54%, #312E81 100%)",
            "hero_border": "rgba(129, 140, 248, 0.28)",
            "hero_shadow": "0 24px 48px -20px rgba(2, 6, 23, 0.65)",
            "hero_title": "#FFFFFF",
            "hero_sub_accent": "#93C5FD",
            "hero_sub": "rgba(241, 245, 249, 0.90)",
            "hero_eyebrow_bg": "rgba(129, 140, 248, 0.16)",
            "hero_eyebrow_border": "rgba(129, 140, 248, 0.34)",
            "hero_eyebrow_fg": "#C7D2FE",
            "hero_tag_bg": "rgba(15, 23, 42, 0.44)",
            "hero_tag_border": "rgba(255, 255, 255, 0.16)",
            "hero_tag_fg": "#E2E8F0",
            "hero_tag_icon": "#A5B4FC",
            "hero_panel_bg": "rgba(10, 18, 36, 0.56)",
            "hero_panel_border": "rgba(148, 163, 184, 0.20)",
            "hero_panel_divider": "rgba(255, 255, 255, 0.12)",
            "hero_panel_title": "#A5B4FC",
            "hero_panel_model": "#E2E8F0",
            "hero_panel_text": "#FFFFFF",
            "hero_panel_sub": "rgba(241, 245, 249, 0.86)",
            "hero_ring_track": "rgba(255, 255, 255, 0.14)",
            "hero_ring_stroke": "#38BDF8",
            "hero_mini_bg": "rgba(255, 255, 255, 0.06)",
            "hero_mini_border": "rgba(255, 255, 255, 0.10)",
            "hero_mini_lbl": "rgba(226, 232, 240, 0.72)",
        }

    return {
        "bg": "#F8FAFC",
        "bg_mesh": (
            "radial-gradient(ellipse 75% 42% at 50% -8%, rgba(79, 70, 229, 0.08), transparent 64%), "
            "radial-gradient(circle at 90% 8%, rgba(14, 165, 233, 0.06), transparent 36%)"
        ),
        "sidebar_bg": "#FFFFFF",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "surface_glass": "rgba(255, 255, 255, 0.96)",
        "border": "#E2E8F0",
        "border_strong": "#CBD5E1",
        "text": "#0F172A",
        "text_sec": "#334155",
        "text_muted": "#64748B",
        "accent": "#4F46E5",
        "accent_strong": "#4338CA",
        "accent_grad": "linear-gradient(135deg, #4F46E5 0%, #5B50F6 55%, #4338CA 100%)",
        "btn_primary_bg": "linear-gradient(135deg, #4F46E5 0%, #5B50F6 55%, #4338CA 100%)",
        "btn_primary_fg": "#FFFFFF",
        "btn_primary_border": "#4338CA",
        "accent_soft": "#EEF2FF",
        "accent_border": "#C7D2FE",
        "pill_track_bg": "#FFFFFF",
        "pill_inactive_bg": "#EEF2FF",
        "pill_inactive_hover": "#E0E7FF",
        "pill_inactive_text": "#4338CA",
        "pill_active_bg": "linear-gradient(135deg, #4F46E5 0%, #4338CA 100%)",
        "pill_active_text": "#FFFFFF",
        "nav_hover": "#F1F5F9",
        "nav_icon": "#64748B",
        "nav_icon_active": "#4F46E5",
        "nav_text": "#334155",
        "nav_active_text": "#4338CA",
        "logo_bg": "linear-gradient(135deg, #4F46E5 0%, #5B50F6 55%, #4338CA 100%)",
        "logo_border": "transparent",
        "disclaimer_bg": "#FFFBEB",
        "disclaimer_border": "#FDE68A",
        "disclaimer_accent": "#D97706",
        "disclaimer_text": "#78350F",
        "disclaimer_strong": "#92400E",
        "status_bg": "#ECFDF5",
        "status_border": "#A7F3D0",
        "status_text": "#065F46",
        "status_dot": "#10B981",
        "lock_bg": "#FFFBEB",
        "lock_border": "#FDE68A",
        "lock_text": "#92400E",
        "meta_bg": "#F1F5F9",
        "meta_text": "#475569",
        "benign_hero": "linear-gradient(135deg, #F0FDFA 0%, #FFFFFF 68%)",
        "benign_border": "#99F6E4",
        "benign_badge_bg": "#CCFBF1",
        "benign_badge_text": "#115E59",
        "malignant_hero": "linear-gradient(135deg, #FFF1F2 0%, #FFFFFF 68%)",
        "malignant_border": "#FECDD3",
        "malignant_badge_bg": "#FFE4E6",
        "malignant_badge_text": "#9F1239",
        "shadow": "0 1px 2px rgba(15, 23, 42, 0.04), 0 10px 26px -14px rgba(15, 23, 42, 0.12)",
        "input_bg": "#FFFFFF",
        "gauge_mid": "#0F172A",
        "flow_num_bg": "#EEF2FF",
        "flow_num_text": "#4338CA",
        "avatar_bg": "#EEF2FF",
        "avatar_border": "#C7D2FE",
        "avatar_text": "#4F46E5",
        "code_bg": "#EEF2FF",
        "code_text": "#4338CA",
        "tile_sky_bg": "#EEF2FF",
        "tile_sky_fg": "#4F46E5",
        "tile_teal_bg": "#CCFBF1",
        "tile_teal_fg": "#0F766E",
        "tile_emerald_bg": "#ECFDF5",
        "tile_emerald_fg": "#059669",
        "tile_amber_bg": "#FFFBEB",
        "tile_amber_fg": "#D97706",
        "tile_rose_bg": "#FFF1F2",
        "tile_rose_fg": "#E11D48",
        "hero_surface": "linear-gradient(135deg, #FFFFFF 0%, #F5F7FF 56%, #EEF2FF 100%)",
        "hero_border": "#DCE3FA",
        "hero_shadow": "0 16px 38px -20px rgba(79, 70, 229, 0.24)",
        "hero_title": "#0F172A",
        "hero_sub_accent": "#4F46E5",
        "hero_sub": "#475569",
        "hero_eyebrow_bg": "#EEF2FF",
        "hero_eyebrow_border": "#C7D2FE",
        "hero_eyebrow_fg": "#4338CA",
        "hero_tag_bg": "#FFFFFF",
        "hero_tag_border": "#E2E8F0",
        "hero_tag_fg": "#334155",
        "hero_tag_icon": "#4F46E5",
        "hero_panel_bg": "#FFFFFF",
        "hero_panel_border": "#E2E8F0",
        "hero_panel_divider": "#E2E8F0",
        "hero_panel_title": "#4F46E5",
        "hero_panel_model": "#334155",
        "hero_panel_text": "#0F172A",
        "hero_panel_sub": "#475569",
        "hero_ring_track": "#E2E8F0",
        "hero_ring_stroke": "#4F46E5",
        "hero_mini_bg": "#F8FAFC",
        "hero_mini_border": "#E2E8F0",
        "hero_mini_lbl": "#64748B",
    }


def _inject_styles(dark_mode: bool) -> None:
    t = _theme_tokens(dark_mode)
    icon_names = ("home", "predict", "result", "performance", "about")
    nav_icon_css = "\n".join(
        f"""
        section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child({idx}) [data-testid="stRadioOption"] p::before {{
            content: "";
            display: inline-block;
            width: 17px;
            height: 17px;
            margin-right: 0.68rem;
            vertical-align: -3px;
            background-image: url("{_svg_data_uri(icon_name, t['nav_icon'])}");
            background-size: 17px 17px;
            background-repeat: no-repeat;
            opacity: 0.92;
            flex-shrink: 0;
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child({idx}) [data-testid="stRadioOption"]:has(input:checked) p::before,
        section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child({idx}) [data-testid="stRadioOption"][data-selected="true"] p::before {{
            background-image: url("{_svg_data_uri(icon_name, t['nav_icon_active'])}");
            opacity: 1;
        }}
        """
        for idx, icon_name in enumerate(icon_names, start=1)
    )

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Poppins:wght@600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

        html, body, .stApp {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: {t["text"]};
            -webkit-font-smoothing: antialiased;
        }}
        .stMarkdown, .stButton, .stRadio, .stCheckbox, .stToggle, .stSelectbox,
        .stNumberInput, .stDataFrame, .stAlert, .stTabs, input, button, textarea {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }}
        /* Strictly preserve Streamlit Material Symbols icons (hamburger, expand/collapse, chevrons) */
        [data-testid="stIconMaterial"],
        span[data-testid="stIconMaterial"],
        .material-symbols-rounded,
        .material-icons {{
            font-family: 'Material Symbols Rounded', 'Material Icons' !important;
            font-style: normal !important;
            font-weight: 400 !important;
            line-height: 1 !important;
        }}
        h1, h2, h3, .bw-display {{
            font-family: 'Poppins', 'Inter', sans-serif !important;
        }}
        .stApp {{
            background-color: {t["bg"]} !important;
            background-image: {t["bg_mesh"]} !important;
            color: {t["text"]} !important;
        }}
        code, pre, .bw-mono {{
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
        }}
        .bw-tabular {{
            font-variant-numeric: tabular-nums !important;
        }}
        .stMarkdown code {{
            background: {t["code_bg"]} !important;
            color: {t["code_text"]} !important;
            padding: 0.12rem 0.38rem !important;
            border-radius: 6px !important;
            font-size: 0.84em !important;
            border: 1px solid {t["border"]};
        }}
        .stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4,
        label, .stCaption, [data-testid="stCaptionContainer"] p {{
            color: {t["text"]};
        }}
        [data-testid="stCaptionContainer"] p {{
            color: {t["text_muted"]} !important;
            font-size: 0.82rem !important;
        }}

        /* Hide ONLY Deploy & 3-dot menu — NEVER hide stToolbar (it holds stExpandSidebarButton!) */
        [data-testid="stAppDeployButton"],
        .stDeployButton,
        [data-testid="stMainMenu"],
        [data-testid="stToolbarActions"],
        #MainMenu {{
            display: none !important;
        }}
        [data-testid="stToolbar"] {{
            visibility: visible !important;
            display: flex !important;
        }}
        header[data-testid="stHeader"],
        header[data-testid="stAppHeader"] {{
            background: transparent !important;
            border-bottom: none !important;
            height: 3.1rem !important;
        }}

        /* CampusRepo-Style Single-Row Glass Top Navbar + Center Pill Track */
        .st-key-bw_top_navbar {{
            background: {t["surface_glass"]} !important;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid {t["border"]} !important;
            border-radius: 18px !important;
            padding: 0.45rem 0.95rem !important;
            box-shadow: 0 4px 20px -8px rgba(15, 23, 42, 0.14) !important;
            margin-bottom: 1.35rem !important;
        }}
        .st-key-bw_top_navbar [data-testid="stHorizontalBlock"] {{
            align-items: center !important;
        }}
        .st-key-bw_top_navbar [data-testid="stElementContainer"],
        .st-key-bw_top_navbar [data-testid="stMarkdownContainer"],
        .st-key-bw_top_navbar [data-testid="stMarkdownContainer"] p {{
            margin: 0 !important;
            padding: 0 !important;
            display: flex !important;
            align-items: center !important;
        }}
        .st-key-bw_pill_track {{
            background: {t["pill_track_bg"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 999px !important;
            padding: 0.24rem 0.34rem !important;
        }}
        .st-key-bw_pill_track .stButton > button {{
            border-radius: 999px !important;
            font-size: 0.83rem !important;
            font-weight: 600 !important;
            padding: 0.42rem 0.72rem !important;
            min-height: 36px !important;
            line-height: 1.1 !important;
        }}
        .st-key-bw_pill_track .stButton > button[kind="secondary"] {{
            background: {t["pill_inactive_bg"]} !important;
            border: 1px solid transparent !important;
            color: {t["pill_inactive_text"]} !important;
            box-shadow: none !important;
        }}
        .st-key-bw_pill_track .stButton > button[kind="secondary"]:hover {{
            background: {t["pill_inactive_hover"]} !important;
            color: {t["pill_inactive_text"]} !important;
            transform: none !important;
        }}
        .st-key-bw_pill_track .stButton > button[kind="primary"] {{
            background: {t["pill_active_bg"]} !important;
            border: 1px solid {t["pill_active_bg"]} !important;
            color: {t["pill_active_text"]} !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.14) !important;
        }}
        .st-key-bw_pill_track .stButton > button[kind="primary"] p {{
            color: {t["pill_active_text"]} !important;
        }}
        .st-key-nav_theme_pill {{
            display: flex !important;
            justify-content: flex-end !important;
        }}
        .st-key-nav_theme_pill button {{
            width: 44px !important;
            height: 38px !important;
            min-width: 44px !important;
            min-height: 38px !important;
            padding: 0 !important;
            border-radius: 999px !important;
            background: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
            color: {t["accent"]} !important;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06) !important;
        }}
        .st-key-nav_theme_pill button:hover {{
            border-color: {t["accent"]} !important;
            background: {t["accent_soft"]} !important;
        }}
        .st-key-nav_theme_pill [data-testid="stIconMaterial"] {{
            font-size: 19px !important;
            color: {t["accent"]} !important;
            margin: 0 !important;
        }}
        /* Hide desktop top navbar on mobile phones; keep hamburger sidebar drawer only */
        @media (max-width: 768px) {{
            .st-key-bw_top_navbar {{
                display: none !important;
            }}
            [data-testid="stMainBlockContainer"],
            .block-container {{
                padding-top: 3.6rem !important;
                padding-left: 0.85rem !important;
                padding-right: 0.85rem !important;
            }}
            .bw-hero h1 {{
                font-size: 1.75rem !important;
            }}
        }}

        /* Push-Aside Sidebar: opens cleanly at 280px and collapses to true 0px so content centers */
        section[data-testid="stSidebar"],
        [data-testid="stSidebar"],
        [data-testid="stSidebar"] > div,
        [data-testid="stSidebarContent"] {{
            background-color: {t["sidebar_bg"]} !important;
            color: {t["text"]} !important;
        }}
        section[data-testid="stSidebar"][data-collapsed="false"],
        [data-testid="stSidebar"][data-collapsed="false"] {{
            border-right: 1px solid {t["border"]} !important;
            width: 280px !important;
            min-width: 280px !important;
            max-width: 280px !important;
        }}
        section[data-testid="stSidebar"][data-collapsed="true"],
        [data-testid="stSidebar"][data-collapsed="true"] {{
            width: 0px !important;
            min-width: 0px !important;
            max-width: 0px !important;
            flex: 0 0 0px !important;
            margin: 0 !important;
            padding: 0 !important;
            border-right: none !important;
            overflow: hidden !important;
        }}
        section[data-testid="stMain"],
        [data-testid="stAppViewContainer"] > section.main {{
            flex: 1 1 auto !important;
            width: 100% !important;
            min-width: 0 !important;
        }}
        [data-testid="stMainBlockContainer"],
        .block-container {{
            max-width: 1180px !important;
            width: 100% !important;
            margin-left: auto !important;
            margin-right: auto !important;
            padding-top: 2.85rem !important;
            padding-bottom: 3.5rem !important;
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
        }}

        /* Sidebar collapse & expand buttons always visible with unmistakable contrast */
        [data-testid="stSidebarHeader"] {{
            padding: 0.7rem 0.9rem 0.25rem 0.9rem !important;
            min-height: 3.1rem !important;
            display: flex !important;
            align-items: center !important;
            justify-content: flex-end !important;
        }}
        [data-testid="stSidebarCollapseButton"] {{
            display: inline-flex !important;
            opacity: 1 !important;
            visibility: visible !important;
            pointer-events: auto !important;
        }}
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stExpandSidebarButton"],
        button[data-testid="stExpandSidebarButton"],
        [data-testid="stSidebarCollapsedControl"] button {{
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            opacity: 1 !important;
            visibility: visible !important;
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border_strong"]} !important;
            border-radius: 10px !important;
            color: {t["text"]} !important;
            width: 38px !important;
            height: 38px !important;
            min-width: 38px !important;
            min-height: 38px !important;
            padding: 0 !important;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.14) !important;
            transition: all 0.16s ease !important;
            cursor: pointer !important;
            background-repeat: no-repeat !important;
            background-position: center !important;
            background-size: 20px 20px !important;
        }}
        [data-testid="stExpandSidebarButton"],
        button[data-testid="stExpandSidebarButton"] {{
            background-image: url("{_svg_data_uri("menu", t["text"])}") !important;
        }}
        [data-testid="stExpandSidebarButton"]:hover,
        button[data-testid="stExpandSidebarButton"]:hover {{
            background-image: url("{_svg_data_uri("menu", t["accent"])}") !important;
            border-color: {t["accent"]} !important;
            background-color: {t["accent_soft"]} !important;
            transform: translateY(-1px);
        }}
        [data-testid="stSidebarCollapseButton"] button {{
            background-image: url("{_svg_data_uri("close_drawer", t["text"])}") !important;
        }}
        [data-testid="stSidebarCollapseButton"] button:hover {{
            background-image: url("{_svg_data_uri("close_drawer", t["accent"])}") !important;
            border-color: {t["accent"]} !important;
            background-color: {t["accent_soft"]} !important;
            transform: translateY(-1px);
        }}
        [data-testid="stSidebarCollapseButton"] button > *,
        [data-testid="stExpandSidebarButton"] > *,
        button[data-testid="stExpandSidebarButton"] > * {{
            opacity: 0 !important;
            width: 0 !important;
            height: 0 !important;
            overflow: hidden !important;
        }}

        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
            padding-top: 0.2rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }}

        /* Sidebar brand + vector-icon nav */
        .bw-brand {{
            display: flex;
            align-items: center;
            gap: 0.78rem;
            padding: 0.15rem 0.2rem 0.95rem 0.2rem;
            border-bottom: 1px solid {t["border"]};
            margin-bottom: 0.8rem;
        }}
        .bw-brand-logo {{
            width: 38px;
            height: 38px;
            border-radius: 10px;
            background: {t["logo_bg"]};
            border: 1px solid {t["logo_border"]};
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .bw-brand-title {{
            font-family: 'Poppins', sans-serif;
            font-weight: 700;
            font-size: 1.05rem;
            color: {t["text"]};
            letter-spacing: -0.02em;
            line-height: 1.15;
        }}
        .bw-brand-sub {{
            font-size: 0.71rem;
            color: {t["text_muted"]};
            font-weight: 600;
            margin-top: 0.12rem;
        }}
        .bw-nav-section-label {{
            font-size: 0.66rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.10em;
            color: {t["text_muted"]};
            margin: 0.85rem 0 0.42rem 0.28rem;
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioGroup"] {{
            gap: 0.28rem !important;
            width: 100% !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > * {{
            width: 100% !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioOption"] {{
            background: transparent !important;
            border: 1px solid transparent !important;
            border-radius: 10px !important;
            padding: 0.6rem 0.85rem !important;
            margin: 0 !important;
            width: 100% !important;
            transition: all 0.15s ease !important;
            cursor: pointer !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {{
            background: {t["nav_hover"]} !important;
            transform: translateX(2px);
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked),
        section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{
            background: {t["accent_soft"]} !important;
            border: 1px solid {t["accent_border"]} !important;
            box-shadow: inset 3px 0 0 {t["accent"]} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child,
        section[data-testid="stSidebar"] [data-testid="stRadioOption"] input[type="radio"] {{
            display: none !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioOption"] p {{
            font-size: 0.87rem !important;
            font-weight: 600 !important;
            color: {t["nav_text"]} !important;
            display: flex !important;
            align-items: center !important;
            margin: 0 !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) p,
        section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {{
            color: {t["nav_active_text"]} !important;
            font-weight: 700 !important;
        }}
        {nav_icon_css}

        .st-key-ui_dark_mode {{
            background: {t["surface_alt"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 11px !important;
            padding: 0.55rem 0.85rem !important;
            margin: 0 !important;
        }}
        .st-key-ui_dark_mode [data-testid="stCheckbox"],
        .st-key-ui_dark_mode label {{
            background: transparent !important;
            margin: 0 !important;
            padding: 0 !important;
        }}
        .st-key-ui_dark_mode label,
        .st-key-ui_dark_mode p,
        .st-key-ui_dark_mode span {{
            font-size: 0.85rem !important;
            font-weight: 600 !important;
            color: {t["text"]} !important;
        }}

        /* Sidebar Integrity Card */
        .bw-side-card {{
            margin-top: 0.25rem;
            padding: 0.88rem 0.92rem;
            border-radius: 12px;
            background: {t["surface_alt"]};
            border: 1px solid {t["border"]};
        }}
        .bw-side-card-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.58rem;
        }}
        .bw-side-card-title {{
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {t["text_muted"]};
        }}
        .bw-status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.34rem;
            font-size: 0.68rem;
            font-weight: 700;
            padding: 0.16rem 0.54rem;
            border-radius: 999px;
            background: {t["status_bg"]};
            border: 1px solid {t["status_border"]};
            color: {t["status_text"]};
        }}
        .bw-dot {{
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: {t["status_dot"]};
            display: inline-block;
            box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.22);
        }}
        .bw-kv-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.75rem;
            padding: 0.28rem 0;
            border-bottom: 1px solid {t["border"]};
            gap: 0.4rem;
        }}
        .bw-kv-row:last-child {{
            border-bottom: none;
            padding-bottom: 0;
        }}
        .bw-kv-label {{
            color: {t["text_muted"]};
            font-weight: 500;
        }}
        .bw-kv-val {{
            color: {t["text"]};
            font-weight: 600;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.71rem;
            text-align: right;
        }}
        .bw-side-foot {{
            margin-top: 0.85rem;
            padding: 0.72rem 0.84rem;
            border-radius: 11px;
            background: {t["disclaimer_bg"]};
            border: 1px solid {t["disclaimer_border"]};
            font-size: 0.73rem;
            line-height: 1.48;
            color: {t["disclaimer_text"]};
        }}
        .bw-side-foot strong {{
            color: {t["disclaimer_strong"]};
        }}

        /* Sleek Centered Glassmorphic SaaS Top Navbar (CampusRepo / AI-Forensic style) */
        .bw-navbar-shell {{
            background: {t["surface_glass"]};
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid {t["border"]};
            border-radius: 16px;
            padding: 0.55rem 0.85rem;
            box-shadow: {t["shadow"]};
            margin-bottom: 1.35rem;
        }}
        .bw-nav-brand-inline {{
            display: inline-flex;
            align-items: center;
            gap: 0.68rem;
            height: 44px;
            margin: 0;
            padding: 0;
        }}
        .bw-nav-logo-sm {{
            width: 34px;
            height: 34px;
            border-radius: 9px;
            background: {t["logo_bg"]};
            border: 1px solid {t["logo_border"]};
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .bw-nav-wordmark {{
            font-family: 'Poppins', sans-serif;
            font-weight: 700;
            font-size: 0.98rem;
            color: {t["text"]};
            letter-spacing: -0.02em;
            line-height: 1.1;
        }}
        .bw-nav-subtag {{
            font-size: 0.67rem;
            font-weight: 600;
            color: {t["text_muted"]};
            display: block;
            line-height: 1.1;
        }}
        .bw-pill-lock {{
            display: inline-flex;
            align-items: center;
            gap: 0.34rem;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.24rem 0.65rem;
            border-radius: 999px;
            background: {t["lock_bg"]};
            border: 1px solid {t["lock_border"]};
            color: {t["lock_text"]};
        }}

        /* Flagship Bento Hero (Light-aware in Light Mode, Midnight Glass in Dark Mode) */
        .bw-hero {{
            display: grid;
            grid-template-columns: 1.48fr 1fr;
            gap: 1.6rem;
            align-items: center;
            padding: 2.15rem 2.3rem;
            border-radius: 22px;
            background: {t["hero_surface"]};
            border: 1px solid {t["hero_border"]};
            color: {t["hero_title"]};
            box-shadow: {t["hero_shadow"]};
            margin-bottom: 1.15rem;
        }}
        @media (max-width: 960px) {{
            .bw-hero {{
                grid-template-columns: 1fr;
                padding: 1.55rem;
            }}
        }}
        .bw-hero-eyebrow {{
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            font-size: 0.71rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            background: {t["hero_eyebrow_bg"]};
            border: 1px solid {t["hero_eyebrow_border"]};
            color: {t["hero_eyebrow_fg"]};
            margin-bottom: 0.9rem;
        }}
        .bw-hero h1 {{
            margin: 0 0 0.55rem 0;
            font-size: 2.25rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            color: {t["hero_title"]} !important;
            line-height: 1.15;
        }}
        .bw-hero-accent {{
            color: {t["hero_sub_accent"]};
            font-weight: 600;
            font-size: 1.45rem;
            letter-spacing: -0.02em;
        }}
        .stMarkdown .bw-hero p,
        .bw-hero p,
        .bw-hero-sub {{
            margin: 0 0 1.2rem 0 !important;
            font-size: 0.96rem !important;
            color: {t["hero_sub"]} !important;
            line-height: 1.6 !important;
            max-width: 600px;
        }}
        .bw-hero-tags {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.48rem;
        }}
        .bw-hero-tag {{
            display: inline-flex;
            align-items: center;
            gap: 0.36rem;
            font-size: 0.74rem;
            font-weight: 600;
            padding: 0.3rem 0.72rem;
            border-radius: 9px;
            background: {t["hero_tag_bg"]};
            border: 1px solid {t["hero_tag_border"]};
            color: {t["hero_tag_fg"]};
        }}
        .bw-hero-panel {{
            background: {t["hero_panel_bg"]};
            border: 1px solid {t["hero_panel_border"]};
            backdrop-filter: blur(14px);
            border-radius: 17px;
            padding: 1.25rem 1.3rem;
            box-shadow: {t["shadow"]};
        }}
        .bw-hero-panel-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.9rem;
            padding-bottom: 0.65rem;
            border-bottom: 1px solid {t["hero_panel_divider"]};
        }}
        .bw-hero-panel-title {{
            font-size: 0.71rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {t["hero_panel_title"]};
        }}
        .bw-hero-ring-row {{
            display: flex;
            align-items: center;
            gap: 1rem;
            margin-bottom: 0.9rem;
        }}
        .bw-hero-mini-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.55rem;
        }}
        .bw-hero-mini {{
            background: {t["hero_mini_bg"]};
            border: 1px solid {t["hero_mini_border"]};
            border-radius: 10px;
            padding: 0.56rem 0.62rem;
        }}
        .bw-hero-mini-lbl {{
            font-size: 0.65rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {t["hero_mini_lbl"]};
            font-weight: 600;
        }}
        .bw-hero-mini-val {{
            font-size: 0.94rem;
            font-weight: 800;
            color: {t["hero_panel_text"]};
            margin-top: 0.18rem;
            font-variant-numeric: tabular-nums;
        }}

        /* Subpage header */
        .bw-page-head {{
            margin-bottom: 0.95rem;
        }}
        .bw-page-kicker {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: {t["accent"]};
            margin-bottom: 0.22rem;
        }}
        .bw-page-title {{
            font-size: 1.82rem;
            font-weight: 800;
            color: {t["text"]} !important;
            letter-spacing: -0.025em;
            margin: 0 0 0.28rem 0;
            line-height: 1.18;
        }}
        .stMarkdown .bw-page-desc,
        .bw-page-desc {{
            font-size: 0.93rem !important;
            color: {t["text_muted"]} !important;
            margin: 0 !important;
            line-height: 1.52 !important;
        }}

        /* Disclaimer callout */
        .bw-disclaimer {{
            display: flex;
            align-items: flex-start;
            gap: 0.85rem;
            padding: 0.92rem 1.15rem;
            border-radius: 13px;
            background: {t["disclaimer_bg"]};
            border: 1px solid {t["disclaimer_border"]};
            border-left: 4px solid {t["disclaimer_accent"]};
            color: {t["disclaimer_text"]};
            font-size: 0.87rem;
            line-height: 1.55;
            margin-bottom: 1.25rem;
        }}
        .bw-disclaimer strong {{
            color: {t["disclaimer_strong"]};
        }}

        /* Bento KPI cards */
        .bw-kpi-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.95rem;
            margin-bottom: 0.75rem;
        }}
        @media (max-width: 960px) {{
            .bw-kpi-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        .bw-kpi-card {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 15px;
            padding: 1.05rem 1.15rem;
            box-shadow: {t["shadow"]};
            transition: transform 0.16s ease, border-color 0.16s ease;
        }}
        .bw-kpi-card:hover {{
            transform: translateY(-2px);
            border-color: {t["accent_border"]};
        }}
        .bw-kpi-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.65rem;
        }}
        .bw-kpi-label {{
            font-size: 0.71rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {t["text_muted"]};
        }}
        .bw-icon-tile {{
            width: 31px;
            height: 31px;
            border-radius: 9px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
        }}
        .bw-kpi-value {{
            font-family: 'Poppins', 'Inter', sans-serif;
            font-size: 1.4rem;
            font-weight: 800;
            color: {t["text"]};
            letter-spacing: -0.02em;
            line-height: 1.2;
            margin-bottom: 0.28rem;
            font-variant-numeric: tabular-nums;
            word-break: break-word;
        }}
        .bw-kpi-sub {{
            font-size: 0.77rem;
            color: {t["text_muted"]};
            font-weight: 500;
        }}

        /* Surface cards */
        .bw-surface {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 16px;
            padding: 1.25rem 1.4rem;
            box-shadow: {t["shadow"]};
            margin-bottom: 1rem;
            height: 100%;
        }}
        .bw-surface-head {{
            display: flex;
            align-items: center;
            gap: 0.62rem;
            margin-bottom: 0.8rem;
        }}
        .bw-surface h3 {{
            margin: 0;
            font-size: 1.02rem;
            font-weight: 700;
            color: {t["text"]} !important;
        }}
        .bw-list {{
            margin: 0;
            padding-left: 1.15rem;
            color: {t["text_sec"]};
            font-size: 0.89rem;
            line-height: 1.62;
        }}
        .bw-list li {{
            margin-bottom: 0.5rem;
            color: {t["text_sec"]};
        }}
        .bw-list strong {{
            color: {t["text"]};
        }}

        /* Pipeline flow */
        .bw-flow-grid {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.7rem;
            margin: 0.75rem 0 1.3rem 0;
        }}
        @media (max-width: 960px) {{
            .bw-flow-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        .bw-flow-step {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 14px;
            padding: 0.95rem 1rem;
            box-shadow: {t["shadow"]};
        }}
        .bw-flow-num {{
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.66rem;
            font-weight: 700;
            color: {t["flow_num_text"]};
            background: {t["flow_num_bg"]};
            border-radius: 6px;
            padding: 0.14rem 0.48rem;
            margin-bottom: 0.45rem;
        }}
        .bw-flow-title {{
            font-size: 0.87rem;
            font-weight: 700;
            color: {t["text"]};
            margin-bottom: 0.24rem;
        }}
        .bw-flow-desc {{
            font-size: 0.76rem;
            color: {t["text_muted"]};
            line-height: 1.45;
        }}

        /* Preset visual headers */
        .bw-preset-card {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 13px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.5rem;
            box-shadow: {t["shadow"]};
        }}
        .bw-preset-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.3rem;
        }}
        .bw-preset-title {{
            font-size: 0.85rem;
            font-weight: 700;
            color: {t["text"]};
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
        }}
        .bw-preset-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }}
        .bw-preset-desc {{
            font-size: 0.75rem;
            color: {t["text_muted"]};
            line-height: 1.4;
        }}

        /* Result hero + Precision Decision Gauge */
        .bw-result-hero {{
            border-radius: 18px;
            padding: 1.45rem 1.6rem;
            margin-bottom: 1.15rem;
            border: 1px solid {t["border"]};
            box-shadow: {t["shadow"]};
        }}
        .bw-result-hero.benign {{
            background: {t["benign_hero"]};
            border-color: {t["benign_border"]};
            border-left: 5px solid #0D9488;
        }}
        .bw-result-hero.malignant {{
            background: {t["malignant_hero"]};
            border-color: {t["malignant_border"]};
            border-left: 5px solid #E11D48;
        }}
        .bw-result-top {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            margin-bottom: 1rem;
        }}
        .bw-badge-benign {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.45rem 1.05rem;
            border-radius: 999px;
            font-family: 'Poppins', sans-serif;
            font-weight: 700;
            font-size: 1.06rem;
            background: {t["benign_badge_bg"]};
            color: {t["benign_badge_text"]};
            border: 1px solid {t["benign_border"]};
        }}
        .bw-badge-malignant {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.45rem 1.05rem;
            border-radius: 999px;
            font-family: 'Poppins', sans-serif;
            font-weight: 700;
            font-size: 1.06rem;
            background: {t["malignant_badge_bg"]};
            color: {t["malignant_badge_text"]};
            border: 1px solid {t["malignant_border"]};
        }}
        .bw-meta-pill {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            font-weight: 600;
            color: {t["meta_text"]};
            background: {t["meta_bg"]};
            border: 1px solid {t["border"]};
            padding: 0.32rem 0.68rem;
            border-radius: 8px;
        }}
        .bw-gauge-wrap {{
            margin-top: 0.8rem;
            padding: 0.95rem 1.1rem;
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 13px;
        }}
        .bw-gauge-labels {{
            display: flex;
            justify-content: space-between;
            font-size: 0.74rem;
            font-weight: 700;
            color: {t["text_muted"]};
            margin-bottom: 0.5rem;
        }}
        .bw-gauge-bar {{
            position: relative;
            height: 14px;
            border-radius: 999px;
            background: linear-gradient(90deg, #0D9488 0%, #5EEAD4 42%, #94A3B8 50%, #FDA4AF 58%, #E11D48 100%);
        }}
        .bw-gauge-mid {{
            position: absolute;
            left: 50%;
            top: -5px;
            bottom: -5px;
            width: 2px;
            background: {t["gauge_mid"]};
            transform: translateX(-50%);
        }}
        .bw-gauge-marker {{
            position: absolute;
            top: 50%;
            width: 20px;
            height: 20px;
            border-radius: 50%;
            background: {t["gauge_mid"]};
            border: 3px solid {t["surface"]};
            box-shadow: 0 3px 10px rgba(0, 0, 0, 0.38);
            transform: translate(-50%, -50%);
        }}
        .bw-gauge-ticks {{
            display: flex;
            justify-content: space-between;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.69rem;
            color: {t["text_muted"]};
            margin-top: 0.45rem;
        }}

        /* Cohort bars & SHAP bars */
        .bw-bar-track {{
            width: 100%;
            height: 11px;
            border-radius: 999px;
            background: {t["surface_alt"]};
            border: 1px solid {t["border"]};
            overflow: hidden;
            display: flex;
            margin: 0.45rem 0 0.35rem 0;
        }}
        .bw-shap-row {{
            margin-bottom: 0.65rem;
        }}
        .bw-shap-head {{
            display: flex;
            justify-content: space-between;
            font-size: 0.8rem;
            font-weight: 600;
            color: {t["text_sec"]};
            margin-bottom: 0.25rem;
        }}
        .bw-shap-track {{
            width: 100%;
            height: 8px;
            border-radius: 999px;
            background: {t["surface_alt"]};
            overflow: hidden;
        }}
        .bw-shap-fill {{
            height: 100%;
            border-radius: 999px;
            background: {t["accent_grad"]};
        }}

        /* Team grid */
        .bw-team-grid {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.8rem;
            margin: 0.75rem 0 1.25rem 0;
        }}
        @media (max-width: 1050px) {{
            .bw-team-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        .bw-member-card {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 15px;
            padding: 1.05rem 0.95rem;
            box-shadow: {t["shadow"]};
            transition: transform 0.16s ease, border-color 0.16s ease;
        }}
        .bw-member-card:hover {{
            transform: translateY(-2px);
            border-color: {t["accent_border"]};
        }}
        .bw-avatar {{
            width: 40px;
            height: 40px;
            border-radius: 11px;
            background: {t["avatar_bg"]};
            border: 1px solid {t["avatar_border"]};
            color: {t["avatar_text"]};
            font-family: 'Poppins', sans-serif;
            font-weight: 700;
            font-size: 0.86rem;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 0.65rem;
        }}
        .bw-member-name {{
            font-size: 0.9rem;
            font-weight: 700;
            color: {t["text"]};
            line-height: 1.25;
        }}
        .bw-member-id {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            color: {t["accent"]};
            font-weight: 600;
            margin: 0.22rem 0 0.48rem 0;
        }}
        .bw-member-role {{
            font-size: 0.76rem;
            color: {t["text_muted"]};
            line-height: 1.42;
        }}

        /* Native Streamlit controls themed uniformly in Light & Dark */
        .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 0.84rem !important;
            padding: 0.48rem 0.9rem !important;
            transition: all 0.15s ease !important;
            white-space: nowrap !important;
        }}
        .stButton > button:not([kind="primary"]),
        .stDownloadButton > button {{
            background: {t["surface"]} !important;
            border: 1px solid {t["border_strong"]} !important;
            color: {t["text"]} !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
        }}
        .stButton > button:not([kind="primary"]):hover,
        .stDownloadButton > button:hover {{
            border-color: {t["accent"]} !important;
            color: {t["accent"]} !important;
            background: {t["accent_soft"]} !important;
            transform: translateY(-1px);
        }}
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {{
            background: {t["btn_primary_bg"]} !important;
            border: 1px solid {t["btn_primary_border"]} !important;
            color: {t["btn_primary_fg"]} !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.12) !important;
        }}
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover {{
            opacity: 0.90;
            transform: translateY(-1px);
        }}
        .stButton > button[kind="primary"] p,
        .stFormSubmitButton > button[kind="primary"] p {{
            color: {t["btn_primary_fg"]} !important;
        }}
        div[data-testid="stForm"] {{
            background: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 16px !important;
            padding: 1.25rem 1.35rem !important;
            box-shadow: {t["shadow"]};
        }}
        div[data-baseweb="input"],
        div[data-baseweb="base-input"],
        div[data-baseweb="select"] > div {{
            background-color: {t["input_bg"]} !important;
            border-color: {t["border_strong"]} !important;
            color: {t["text"]} !important;
            border-radius: 10px !important;
        }}
        div[data-baseweb="input"] input,
        div[data-baseweb="base-input"] input {{
            color: {t["text"]} !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.85rem !important;
        }}
        [data-testid="stNumberInputStepDown"],
        [data-testid="stNumberInputStepUp"] {{
            background-color: {t["surface_alt"]} !important;
            color: {t["text"]} !important;
            border-color: {t["border"]} !important;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background: {t["surface"]} !important;
            border: 1.5px dashed {t["border_strong"]} !important;
            border-radius: 15px !important;
            color: {t["text"]} !important;
            padding: 1.2rem !important;
        }}
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] span {{
            color: {t["text_muted"]} !important;
        }}
        [data-testid="stExpander"] {{
            background: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 13px !important;
            box-shadow: {t["shadow"]};
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p {{
            color: {t["text"]} !important;
            font-weight: 600 !important;
        }}
        button[data-baseweb="tab"] {{
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            color: {t["text_muted"]} !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {t["accent"]} !important;
        }}
        div[data-testid="stMetric"] {{
            background: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 14px !important;
            padding: 0.9rem 1.05rem !important;
            box-shadow: {t["shadow"]};
        }}
        div[data-testid="stMetricLabel"] p {{
            color: {t["text_muted"]} !important;
            font-size: 0.78rem !important;
            font-weight: 600 !important;
        }}
        div[data-testid="stMetricValue"] {{
            font-size: 1.35rem !important;
            color: {t["text"]} !important;
            overflow: visible !important;
            text-overflow: unset !important;
            white-space: normal !important;
        }}
        div[data-testid="stAlert"] {{
            border-radius: 13px !important;
        }}
        div[data-testid="stImage"] img {{
            border-radius: 14px;
            border: 1px solid {t["border"]};
            box-shadow: {t["shadow"]};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_top_navbar(
    selected_page: str,
    predictor: BreastWisePredictor,
    dark_mode: bool,
) -> None:
    """Render CampusRepo-style single-row navbar: Brand | Center Pill Track | Moon/Sun Pill."""
    _ = predictor
    with st.container(key="bw_top_navbar"):
        c_brand, c_track, c_theme = st.columns(
            [2.15, 5.25, 0.6],
            vertical_alignment="center",
            gap="small",
        )
        with c_brand:
            _render_html(
                f"""
                <div class="bw-nav-brand-inline">
                    <span class="bw-nav-logo-sm" style="width:38px;height:38px;border-radius:12px;">
                        {_brand_logo_svg(19)}
                    </span>
                    <span style="display:flex;flex-direction:column;justify-content:center;">
                        <span class="bw-nav-wordmark" style="font-size:1.05rem;">BreastWise</span>
                        <span class="bw-nav-subtag">CSE431 &middot; WDBC Decision Support</span>
                    </span>
                </div>
                """
            )

        with c_track:
            with st.container(key="bw_pill_track"):
                nav_cols = st.columns([0.92, 0.92, 0.95, 1.15, 0.92], gap="small")
                nav_items = (
                    ("Home", "Home"),
                    ("Predict", "Predict"),
                    ("Result", "Result"),
                    ("Performance", "Benchmarks"),
                    ("Dataset / About", "About"),
                )
                for col_slot, (page_key, label_txt) in zip(nav_cols, nav_items):
                    with col_slot:
                        st.button(
                            label_txt,
                            key=f"topnav_{page_key}",
                            type="primary" if selected_page == page_key else "secondary",
                            width="stretch",
                            on_click=_set_nav_page,
                            args=(page_key,),
                        )

        with c_theme:
            st.button(
                "",
                icon=":material/light_mode:" if dark_mode else ":material/dark_mode:",
                key="nav_theme_pill",
                type="secondary",
                on_click=_toggle_theme,
            )


def _render_disclaimer_banner(dark_mode: bool) -> None:
    t = _theme_tokens(dark_mode)
    disclaimer = html.escape(_read_disclaimer_text())
    st.markdown(
        f"""
        <div class="bw-disclaimer">
            <div style="margin-top:0.12rem;">{_svg_icon("alert", t["disclaimer_accent"], 18)}</div>
            <div><strong>Educational &amp; Non-Clinical Notice:</strong> {disclaimer}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_page_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="bw-page-head">
            <div class="bw-page-kicker">{html.escape(kicker)}</div>
            <h1 class="bw-page-title">{html.escape(title)}</h1>
            <p class="bw-page-desc">{html.escape(subtitle)}</p>
        </div>
        """,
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


def _render_perturbation_chart(
    explanation: dict[str, Any],
    dark_mode: bool,
    top_k: int = 10,
) -> None:
    top_items = explanation["contributions"][:top_k]
    features = [item["feature"] for item in reversed(top_items)]
    deltas = [item["delta_margin"] for item in reversed(top_items)]
    colors = [
        ("#E11D48" if dark_mode else "#BE123C") if d >= 0.0 else ("#14B8A6" if dark_mode else "#0F766E")
        for d in deltas
    ]

    bg = "#151B24" if dark_mode else "#FFFFFF"
    fg = "#F3F4F6" if dark_mode else "#111827"
    sub = "#CBD5E1" if dark_mode else "#4B5563"
    grid_c = "#252E3D" if dark_mode else "#E5E7EB"

    fig, ax = plt.subplots(figsize=(7.8, 4.4), dpi=140, facecolor=bg)
    ax.set_facecolor(bg)
    bars = ax.barh(features, deltas, color=colors, height=0.62, edgecolor="none", alpha=0.94)
    ax.axvline(0.0, color=sub, linewidth=1.1, linestyle="--")
    ax.set_xlabel(
        "Decision Margin Shift (Submitted Value vs. Frozen Training Mean)",
        fontsize=9,
        color=sub,
        labelpad=8,
    )
    ax.set_title(
        f"Top {top_k} Local Single-Feature Perturbation Influences",
        fontsize=10.8,
        fontweight="bold",
        color=fg,
        pad=11,
    )
    ax.tick_params(colors=sub, labelsize=8.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(grid_c)
    ax.spines["bottom"].set_color(grid_c)
    ax.grid(axis="x", linestyle=":", color=grid_c, alpha=0.85)

    for bar, val in zip(bars, deltas):
        offset = 0.014 if val >= 0 else -0.014
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:+.4f}",
            va="center",
            ha=ha,
            fontsize=8.3,
            fontweight="bold",
            color=fg,
        )

    xlim = ax.get_xlim()
    pad = max(abs(xlim[0]), abs(xlim[1]), 0.18) * 0.28
    ax.set_xlim(xlim[0] - pad, xlim[1] + pad)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def _render_single_result_card(
    pred: dict[str, Any],
    advisories: list[str],
    dark_mode: bool,
    explanation: dict[str, Any] | None = None,
    show_full_explanation: bool = False,
) -> None:
    is_malignant = pred["predicted_label"] == "M"
    hero_cls = "malignant" if is_malignant else "benign"
    badge_cls = "bw-badge-malignant" if is_malignant else "bw-badge-benign"

    clamped = max(-4.0, min(4.0, float(pred["score"])))
    marker_pct = round(((clamped + 4.0) / 8.0) * 100.0, 2)
    t = _theme_tokens(dark_mode)

    st.markdown(
        f"""
        <div class="bw-result-hero {hero_cls}">
            <div class="bw-result-top">
                <div>
                    <div style="font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:{t['text_muted']};margin-bottom:0.38rem;">
                        Frozen Pipeline Classification Output
                    </div>
                    <span class="{badge_cls}">
                        {_svg_icon("activity", t["malignant_badge_text"] if is_malignant else t["benign_badge_text"], 16)}
                        {html.escape(pred["display_label"])}
                    </span>
                </div>
                <div style="display:flex;flex-wrap:wrap;gap:0.45rem;">
                    <span class="bw-meta-pill">Model: {html.escape(pred["model_id"])}</span>
                    <span class="bw-meta-pill">SHA-256: {html.escape(pred["artifact_sha256_short"])}</span>
                </div>
            </div>
            <div class="bw-kpi-grid" style="margin-bottom:0.4rem;">
                <div class="bw-kpi-card">
                    <div class="bw-kpi-head">
                        <span class="bw-kpi-label">Predicted Class</span>
                        <span class="bw-icon-tile" style="background:{t['tile_rose_bg'] if is_malignant else t['tile_emerald_bg']};">
                            {_svg_icon("target", t['tile_rose_fg'] if is_malignant else t['tile_emerald_fg'], 15)}
                        </span>
                    </div>
                    <div class="bw-kpi-value">{html.escape(pred["display_label"])}</div>
                    <div class="bw-kpi-sub">Positive class: Malignant (1)</div>
                </div>
                <div class="bw-kpi-card">
                    <div class="bw-kpi-head">
                        <span class="bw-kpi-label">Uncalibrated Margin</span>
                        <span class="bw-icon-tile" style="background:{t['tile_sky_bg']};">
                            {_svg_icon("activity", t['tile_sky_fg'], 15)}
                        </span>
                    </div>
                    <div class="bw-kpi-value bw-mono">{pred["score"]:+.6f}</div>
                    <div class="bw-kpi-sub">SVM decision_function</div>
                </div>
                <div class="bw-kpi-card">
                    <div class="bw-kpi-head">
                        <span class="bw-kpi-label">Operating Threshold</span>
                        <span class="bw-icon-tile" style="background:{t['tile_teal_bg']};">
                            {_svg_icon("shield", t['tile_teal_fg'], 15)}
                        </span>
                    </div>
                    <div class="bw-kpi-value bw-mono">{pred["threshold"]:.1f}</div>
                    <div class="bw-kpi-sub">&ge; 0.0 &rarr; M &nbsp;|&nbsp; &lt; 0.0 &rarr; B</div>
                </div>
                <div class="bw-kpi-card">
                    <div class="bw-kpi-head">
                        <span class="bw-kpi-label">Boundary Distance</span>
                        <span class="bw-icon-tile" style="background:{t['tile_amber_bg']};">
                            {_svg_icon("performance", t['tile_amber_fg'], 15)}
                        </span>
                    </div>
                    <div class="bw-kpi-value bw-mono">{pred["distance_from_threshold"]:.6f}</div>
                    <div class="bw-kpi-sub">|margin &minus; threshold|</div>
                </div>
            </div>
            <div class="bw-gauge-wrap">
                <div class="bw-gauge-labels">
                    <span style="color:{'#5EEAD4' if dark_mode else '#0F766E'};">Benign Region</span>
                    <span style="color:{t['text']};">Decision Boundary (0.0)</span>
                    <span style="color:{'#FDA4AF' if dark_mode else '#BE123C'};">Malignant Region</span>
                </div>
                <div class="bw-gauge-bar">
                    <div class="bw-gauge-mid"></div>
                    <div class="bw-gauge-marker" style="left:{marker_pct}%;"></div>
                </div>
                <div class="bw-gauge-ticks">
                    <span>&minus;4.0</span>
                    <span>&minus;2.0</span>
                    <span>0.0</span>
                    <span>+2.0</span>
                    <span>+4.0</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        f"Score type: `{pred['score_type']}`. Scores >= {pred['threshold']:.1f} map to "
        "Malignant (M) and scores < 0.0 map to Benign (B). This SVM margin is NOT a calibrated "
        "probability and does not represent clinical cancer risk or rule out disease."
    )

    for note in advisories:
        st.warning(f"Input range advisory: {note}")

    if show_full_explanation and explanation is not None:
        st.markdown("### Local Single-Feature Perturbation Sensitivity")
        st.info(
            "Each bar measures how the frozen RBF-SVM decision margin shifts when one feature moves "
            "from the training-set mean (stored in the frozen StandardScaler) to the submitted input "
            "while the other 29 features remain at the input value. Crimson bars push toward Malignant (M); "
            "teal bars push toward Benign (B). This is a local model-behavior view—not biological "
            "causation and not equivalent to multi-background Shapley values (see Benchmarks for "
            "registered 50-background SHAP)."
        )
        col_chart, col_tbl = st.columns([1.22, 1.0], gap="medium")
        with col_chart:
            _render_perturbation_chart(explanation, dark_mode=dark_mode, top_k=10)
        with col_tbl:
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
                    "input_value": "Input",
                    "training_mean": "Train Mean",
                    "z_score": "Z-Score",
                    "delta_margin": "Margin Delta",
                    "direction_toward": "Direction",
                }
            )
            st.dataframe(top_df, width="stretch", hide_index=True, height=388)


def _render_home_page(
    predictor: BreastWisePredictor,
    manifest_data: dict[str, Any] | None,
    split_summary: dict[str, Any] | None,
    final_eval: dict[str, Any] | None,
    dark_mode: bool,
) -> None:
    t = _theme_tokens(dark_mode)
    cv_metrics = (manifest_data or {}).get("selection_rationale", {}).get("selected_cv_metrics", {})
    oof_cm = (manifest_data or {}).get("selection_rationale", {}).get("selected_oof_confusion", {})
    roc_auc_mean = cv_metrics.get("roc_auc_mean", 0.996285)
    roc_auc_sd = cv_metrics.get("roc_auc_sd", 0.005367)
    rec_mean = cv_metrics.get("malignant_recall_sensitivity_mean", 0.964706)
    rec_sd = cv_metrics.get("malignant_recall_sensitivity_sd", 0.024608)
    spec_mean = cv_metrics.get("specificity_mean", 0.989474)
    f1_mean = cv_metrics.get("malignant_f1_mean", 0.973218)
    train_n = (split_summary or {}).get("counts", {}).get("train", {}).get("total", 455)
    test_n = (split_summary or {}).get("counts", {}).get("test", {}).get("total", 114)
    fn_cnt = oof_cm.get("fn", 6)
    fp_cnt = oof_cm.get("fp", 3)

    circumference = 2.0 * 3.14159 * 26.0
    dash_offset = circumference * (1.0 - max(0.0, min(1.0, float(roc_auc_mean))))

    _render_html(
        f"""
        <div class="bw-hero">
            <div>
                <div class="bw-hero-eyebrow">
                    {_svg_icon("shield", t["hero_eyebrow_fg"], 13)}
                    CSE431 Machine Learning &middot; Fall 2026 &middot; Group 05
                </div>
                <h1>BreastWise AI<br/><span class="bw-hero-accent">Breast Cancer Classification &amp; Decision Support</span></h1>
                <p class="bw-hero-sub">
                    An educational machine-learning research prototype running a SHA-256 verified,
                    leakage-safe Scikit-learn pipeline trained on the official UCI Wisconsin Diagnostic
                    Breast Cancer (WDBC) benchmark.
                </p>
                <div class="bw-hero-tags">
                    <span class="bw-hero-tag">{_svg_icon("database", t["hero_tag_icon"], 13)} UCI WDBC &middot; 30 Features</span>
                    <span class="bw-hero-tag">{_svg_icon("cpu", t["hero_tag_icon"], 13)} Frozen RBF-SVM Pipeline</span>
                    <span class="bw-hero-tag">{_svg_icon("shield", t["hero_tag_icon"], 13)} Fail-Closed SHA-256</span>
                    <span class="bw-hero-tag">{_svg_icon("activity", t["hero_tag_icon"], 13)} SHAP + Permutation XAI</span>
                </div>
            </div>
            <div class="bw-hero-panel">
                <div class="bw-hero-panel-head">
                    <span class="bw-hero-panel-title">Selected Model Summary</span>
                    <span class="bw-mono" style="font-size:0.72rem;color:{t['hero_panel_model']};font-weight:600;">
                        {html.escape(predictor.metadata.model_id)}
                    </span>
                </div>
                <div class="bw-hero-ring-row">
                    <svg width="68" height="68" viewBox="0 0 68 68" style="flex-shrink:0;">
                        <circle cx="34" cy="34" r="26" fill="none" stroke="{t['hero_ring_track']}" stroke-width="6"/>
                        <circle cx="34" cy="34" r="26" fill="none" stroke="{t['hero_ring_stroke']}" stroke-width="6"
                                stroke-linecap="round"
                                stroke-dasharray="{circumference:.2f}"
                                stroke-dashoffset="{dash_offset:.2f}"
                                transform="rotate(-90 34 34)"/>
                        <text x="34" y="38" text-anchor="middle" fill="{t['hero_panel_text']}" font-size="12.5" font-weight="800"
                              font-family="Poppins, Inter, sans-serif">{roc_auc_mean:.4f}</text>
                    </svg>
                    <div>
                        <div style="font-size:0.71rem;text-transform:uppercase;letter-spacing:0.06em;color:{t['hero_panel_title']};font-weight:700;">
                            5-Fold CV ROC-AUC (Train Only)
                        </div>
                        <div style="font-size:0.84rem;color:{t['hero_panel_sub']};margin-top:0.2rem;line-height:1.42;">
                            Selected from 11 candidates (8 baselines + 3 tuned families) with 0 warnings.
                        </div>
                    </div>
                </div>
                <div class="bw-hero-mini-grid">
                    <div class="bw-hero-mini">
                        <div class="bw-hero-mini-lbl">Recall (M)</div>
                        <div class="bw-hero-mini-val">{rec_mean * 100:.2f}%</div>
                    </div>
                    <div class="bw-hero-mini">
                        <div class="bw-hero-mini-lbl">Specificity</div>
                        <div class="bw-hero-mini-val">{spec_mean * 100:.2f}%</div>
                    </div>
                    <div class="bw-hero-mini">
                        <div class="bw-hero-mini-lbl">OOF Errors</div>
                        <div class="bw-hero-mini-val">{fn_cnt} FN / {fp_cnt} FP</div>
                    </div>
                </div>
            </div>
        </div>
        """
    )

    cta1, cta2, cta_sp = st.columns([1.25, 1.25, 2.5], gap="small")
    with cta1:
        st.button(
            "Launch Interactive Predictor",
            icon=":material/science:",
            type="primary",
            width="stretch",
            key="hero_cta_predict",
            on_click=_set_nav_page,
            args=("Predict",),
        )
    with cta2:
        st.button(
            "Explore CV Benchmarks & XAI",
            icon=":material/monitoring:",
            type="secondary",
            width="stretch",
            key="hero_cta_perf",
            on_click=_set_nav_page,
            args=("Performance",),
        )

    st.markdown('<div style="height:0.55rem;"></div>', unsafe_allow_html=True)
    _render_disclaimer_banner(dark_mode)

    has_final_eval = bool(
        predictor.metadata.held_out_test_opened
        and final_eval is not None
        and isinstance(final_eval.get("test_metrics"), dict)
    )
    if has_final_eval:
        ftm = final_eval["test_metrics"]
        test_card_label = f"Held-Out Test (n={ftm['n_total']})"
        test_card_icon = "check"
        test_card_bg = t["tile_emerald_bg"]
        test_card_fg = t["tile_emerald_fg"]
        test_status = f"AUC {float(ftm['roc_auc']):.4f}"
        test_sub = (
            f"Acc {float(ftm['accuracy']) * 100:.2f}% "
            f"({int(ftm['tp']) + int(ftm['tn'])}/{int(ftm['n_total'])}) &middot; "
            f"{int(ftm['fn'])} FN / {int(ftm['fp'])} FP"
        )
    else:
        test_card_label = "Held-Out Test Split"
        test_card_icon = "lock"
        test_card_bg = t["tile_amber_bg"]
        test_card_fg = t["tile_amber_fg"]
        test_status = "Locked"
        test_sub = f"n_test = {test_n} &middot; Pending Final Eval"

    _render_html(
        f"""
        <div class="bw-kpi-grid">
            <div class="bw-kpi-card">
                <div class="bw-kpi-head">
                    <span class="bw-kpi-label">Frozen Pipeline</span>
                    <span class="bw-icon-tile" style="background:{t['tile_sky_bg']};">
                        {_svg_icon("cpu", t['tile_sky_fg'], 15)}
                    </span>
                </div>
                <div class="bw-kpi-value bw-mono">{html.escape(predictor.metadata.model_id)}</div>
                <div class="bw-kpi-sub">StandardScaler + RBF-SVC</div>
            </div>
            <div class="bw-kpi-card">
                <div class="bw-kpi-head">
                    <span class="bw-kpi-label">5-Fold CV ROC-AUC</span>
                    <span class="bw-icon-tile" style="background:{t['tile_teal_bg']};">
                        {_svg_icon("performance", t['tile_teal_fg'], 15)}
                    </span>
                </div>
                <div class="bw-kpi-value">{roc_auc_mean:.4f}</div>
                <div class="bw-kpi-sub">&plusmn; {roc_auc_sd:.4f} SD &middot; n_train = {train_n}</div>
            </div>
            <div class="bw-kpi-card">
                <div class="bw-kpi-head">
                    <span class="bw-kpi-label">CV Malignant Recall</span>
                    <span class="bw-icon-tile" style="background:{t['tile_emerald_bg']};">
                        {_svg_icon("target", t['tile_emerald_fg'], 15)}
                    </span>
                </div>
                <div class="bw-kpi-value">{rec_mean * 100:.2f}%</div>
                <div class="bw-kpi-sub">&plusmn; {rec_sd * 100:.2f}% SD &middot; F1 {f1_mean:.4f}</div>
            </div>
            <div class="bw-kpi-card">
                <div class="bw-kpi-head">
                    <span class="bw-kpi-label">{test_card_label}</span>
                    <span class="bw-icon-tile" style="background:{test_card_bg};">
                        {_svg_icon(test_card_icon, test_card_fg, 15)}
                    </span>
                </div>
                <div class="bw-kpi-value">{test_status}</div>
                <div class="bw-kpi-sub">{test_sub}</div>
            </div>
        </div>
        """
    )
    if has_final_eval:
        st.caption(
            f"Source: `models/frozen/freeze_manifest.json`, `TAB10` (Training-Only 5-Fold CV, n_train = {train_n}), "
            f"and `EVAL_FINAL_TEST_S07` / `TAB12` (Single Confirmatory Held-Out Test, n_test = {test_n}; "
            "zero post-test model or threshold changes). Partitions remain strictly separated."
        )
    else:
        st.caption(
            f"Source: `models/frozen/freeze_manifest.json` & `TAB10` "
            f"(Training-Only 5-Fold Stratified CV, n_train = {train_n}). "
            f"Held-out test records (n_test = {test_n}) remain unopened until final evaluation."
        )

    st.markdown("### End-to-End Leakage-Safe Pipeline Architecture")
    st.markdown(
        """
        <div class="bw-flow-grid">
            <div class="bw-flow-step">
                <span class="bw-flow-num">01 · CONTRACT</span>
                <div class="bw-flow-title">30-Feature Guard</div>
                <div class="bw-flow-desc">Exact WDBC names, order, numeric &amp; finite checks; excludes ID and target.</div>
            </div>
            <div class="bw-flow-step">
                <span class="bw-flow-num">02 · PREPROCESS</span>
                <div class="bw-flow-title">Fold-Local Scaler</div>
                <div class="bw-flow-desc">StandardScaler fitted strictly inside each training fold—zero leakage.</div>
            </div>
            <div class="bw-flow-step">
                <span class="bw-flow-num">03 · CLASSIFIER</span>
                <div class="bw-flow-title">Tuned RBF-SVM</div>
                <div class="bw-flow-desc">C=5.0, gamma=0.01, balanced weights; uncalibrated margin at threshold 0.0.</div>
            </div>
            <div class="bw-flow-step">
                <span class="bw-flow-num">04 · EXPLAIN</span>
                <div class="bw-flow-title">SHAP &amp; Sensitivity</div>
                <div class="bw-flow-desc">Registered 50-bg SHAP + Permutation Importance + live feature perturbation.</div>
            </div>
            <div class="bw-flow-step">
                <span class="bw-flow-num">05 · SERVE</span>
                <div class="bw-flow-title">Fail-Closed App</div>
                <div class="bw-flow-desc">SHA-256 verified artifact; zero runtime training; in-memory CSV handling.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        st.markdown(
            f"""
            <div class="bw-surface">
                <div class="bw-surface-head">
                    <span class="bw-icon-tile" style="background:{t['tile_sky_bg']};">
                        {_svg_icon("check", t['tile_sky_fg'], 16)}
                    </span>
                    <h3>What This Prototype Demonstrates</h3>
                </div>
                <ul class="bw-list">
                    <li><strong>Identical Frozen Artifact:</strong> Executes the exact serialized
                    <code>FeatureContractValidator &rarr; StandardScaler &rarr; RBF-SVC</code>
                    pipeline verified by SHA-256 on startup with <code>0.0</code> parity drift.</li>
                    <li><strong>Strict Input Guardrails:</strong> Rejects missing/extra/reordered
                    columns, non-numeric strings, <code>NaN</code>, and <code>&plusmn;Inf</code>
                    without silent imputation or coercion.</li>
                    <li><strong>Registered Research Evidence:</strong> Loads training-only
                    5-fold CV tables, ROC curves, confusion matrices, and SHAP plots directly from
                    saved project artifacts.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown(
            f"""
            <div class="bw-surface">
                <div class="bw-surface-head">
                    <span class="bw-icon-tile" style="background:{t['tile_amber_bg']};">
                        {_svg_icon("shield", t['tile_amber_fg'], 16)}
                    </span>
                    <h3>Safety, Clinical &amp; Privacy Boundaries</h3>
                </div>
                <ul class="bw-list">
                    <li><strong>Educational Benchmark Only:</strong> Trained strictly on the public
                    UCI Breast Cancer Wisconsin (Diagnostic) dataset (569 historical digitized FNA
                    cell-nucleus records).</li>
                    <li><strong>Not Clinical Diagnosis:</strong> A <strong>Benign (B)</strong> output
                    does <em>not</em> confirm health or rule out disease; a <strong>Malignant (M)</strong>
                    output is <em>not</em> a medical diagnosis.</li>
                    <li><strong>Zero Patient Data Retention:</strong> Never submit real patient
                    records or personal identifiers. Uploaded CSVs are processed strictly in memory
                    and discarded immediately.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_predict_page(predictor: BreastWisePredictor, dark_mode: bool) -> None:
    _render_page_header(
        kicker="Interactive Inference Workbench · 30-Feature WDBC Contract",
        title="Predict With Frozen Pipeline",
        subtitle=(
            "Load synthetic educational profiles constructed from aggregate TAB03 class medians "
            "or upload a schema-validated 30-column CSV directly against MOD-SVM-TUNE-01."
        ),
    )
    _render_disclaimer_banner(dark_mode)
    _init_manual_form_state()
    t = _theme_tokens(dark_mode)

    input_mode = st.radio(
        "Select Input Mode",
        options=["Manual 30-Feature Form", "In-Memory CSV Upload"],
        horizontal=True,
        key="predict_input_mode",
    )

    if input_mode == "Manual 30-Feature Form":
        st.markdown("#### Synthetic Educational Demo Profiles")
        st.caption(
            "Derived strictly from aggregate class medians reported in `TAB03` — "
            "synthetic educational inputs only (zero real patient records or WDBC sample IDs)."
        )

        p_cols = st.columns(3, gap="medium")
        presets_ui = (
            (
                "synthetic_benign_median",
                "Benign-Like Median",
                "#10B981",
                "Margin -2.49",
                "30 Benign aggregate class medians from TAB03.",
                "Load Synthetic Benign-Like Demo",
            ),
            (
                "synthetic_malignant_median",
                "Malignant-Like Median",
                "#F43F5E",
                "Margin +3.03",
                "30 Malignant aggregate class medians from TAB03.",
                "Load Synthetic Malignant-Like Demo",
            ),
            (
                "synthetic_intermediate_midpoint",
                "Borderline Midpoint",
                "#F59E0B",
                "Margin +0.24",
                "Halfway point between Benign & Malignant medians.",
                "Load Synthetic Intermediate Demo",
            ),
        )
        for col_box, (p_key, p_title, dot_c, badge_txt, desc, btn_label) in zip(p_cols, presets_ui):
            with col_box:
                st.markdown(
                    f"""
                    <div class="bw-preset-card">
                        <div class="bw-preset-head">
                            <span class="bw-preset-title">
                                <span class="bw-preset-dot" style="background:{dot_c};"></span>
                                {html.escape(p_title)}
                            </span>
                            <span class="bw-mono" style="font-size:0.71rem;color:{t['text_muted']};font-weight:600;">
                                {badge_txt}
                            </span>
                        </div>
                        <div class="bw-preset-desc">{html.escape(desc)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(btn_label, width="stretch", key=f"btn_{p_key}"):
                    _apply_synthetic_preset(p_key)

        st.markdown(
            f'<div style="margin:0.55rem 0 0.9rem 0;font-size:0.83rem;color:{t["text_muted"]};">'
            f'Loaded values: <strong style="color:{t["accent"]};">'
            f'{html.escape(str(st.session_state["manual_preset_name"]))}</strong> &nbsp;&middot;&nbsp; '
            f'<span class="bw-mono">30 / 30</span> numeric predictors ready</div>',
            unsafe_allow_html=True,
        )

        with st.form("manual_prediction_form"):
            group_tabs = st.tabs(list(FEATURE_GROUPS.keys()))
            for tab, (_, cols) in zip(group_tabs, FEATURE_GROUPS.items()):
                with tab:
                    c_grid = st.columns(3)
                    for idx, col_name in enumerate(cols):
                        c_grid[idx % 3].number_input(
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
                    "Open Result in the top navigation bar for the full perturbation breakdown."
                )
                _render_single_result_card(
                    pred=bundle["predictions"][0],
                    advisories=bundle["advisories"],
                    dark_mode=dark_mode,
                    explanation=bundle["explanations"][0],
                    show_full_explanation=False,
                )
            except InputValidationError as exc:
                st.error(f"Input validation failed: {exc}")
            except ArtifactIntegrityError as exc:
                st.error(f"Model verification failed: {exc}")

    else:
        st.markdown("#### Zero-Persistence In-Memory CSV Batch Scoring")
        st.info(
            "Uploaded CSV files are parsed and validated strictly in memory and discarded after "
            "scoring. No uploaded values are written to disk or logged. Never upload real patient "
            "records or forbidden columns (`id`, `diagnosis`)."
        )

        col_dl, col_opt = st.columns([1.15, 1.85], gap="medium")
        with col_dl:
            st.download_button(
                label="Download 3-Row Synthetic Sample CSV",
                data=build_synthetic_sample_csv(include_midpoint=True),
                file_name="breastwise_synthetic_sample_30features.csv",
                mime="text/csv",
                width="stretch",
            )
        with col_opt:
            allow_reorder = st.checkbox(
                "Allow explicit column alignment by exact WDBC feature name (off = strict canonical order)",
                value=False,
                key="csv_allow_reorder",
            )

        uploaded = st.file_uploader(
            "Upload UTF-8 CSV containing the exact 30 WDBC feature columns",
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
                    f"Validated and scored {len(preds)} row(s) strictly in memory using "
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
                    "Open **Result** in the top navigation bar to inspect row-level perturbation charts."
                )
            except InputValidationError as exc:
                st.error(f"CSV validation failed: {exc}")
            except ArtifactIntegrityError as exc:
                st.error(f"Model verification failed: {exc}")


def _render_result_page(predictor: BreastWisePredictor, dark_mode: bool) -> None:
    _render_page_header(
        kicker="Prediction Output & Local Model Sensitivity Studio",
        title="Result & Feature Influence",
        subtitle=(
            "Inspect the verified pipeline classification, uncalibrated SVM decision margin, "
            "decision-boundary position, and single-feature perturbation influences."
        ),
    )
    _render_disclaimer_banner(dark_mode)
    t = _theme_tokens(dark_mode)

    bundle = st.session_state.get("last_prediction_bundle")
    if bundle is None:
        st.info(
            "No prediction has been run in this session yet. Open **Predict** or run "
            "a synthetic educational demo directly below."
        )
        c1, c2, c3 = st.columns(3)
        if c1.button("Run Synthetic Benign-Like Demo", type="primary", width="stretch"):
            _apply_synthetic_preset("synthetic_benign_median")
            bundle = _run_and_store_single_prediction(
                predictor=predictor,
                feature_values=SYNTHETIC_DEMO_PROFILES["synthetic_benign_median"]["values"],
                source_label=SYNTHETIC_DEMO_PROFILES["synthetic_benign_median"]["title"],
            )
        elif c2.button("Run Synthetic Malignant-Like Demo", width="stretch"):
            _apply_synthetic_preset("synthetic_malignant_median")
            bundle = _run_and_store_single_prediction(
                predictor=predictor,
                feature_values=SYNTHETIC_DEMO_PROFILES["synthetic_malignant_median"]["values"],
                source_label=SYNTHETIC_DEMO_PROFILES["synthetic_malignant_median"]["title"],
            )
        elif c3.button("Run Synthetic Intermediate Demo", width="stretch"):
            _apply_synthetic_preset("synthetic_intermediate_midpoint")
            bundle = _run_and_store_single_prediction(
                predictor=predictor,
                feature_values=SYNTHETIC_DEMO_PROFILES["synthetic_intermediate_midpoint"]["values"],
                source_label=SYNTHETIC_DEMO_PROFILES["synthetic_intermediate_midpoint"]["title"],
            )

    if bundle is None:
        return

    st.markdown(
        f'<div style="font-size:0.84rem;color:{t["text_muted"]};margin-bottom:0.75rem;">'
        f'Input Source: <strong style="color:{t["text"]};">{html.escape(str(bundle["source_label"]))}</strong></div>',
        unsafe_allow_html=True,
    )
    preds: list[dict[str, Any]] = bundle["predictions"]

    if bundle["mode"] == "single" or len(preds) == 1:
        _render_single_result_card(
            pred=preds[0],
            advisories=bundle["advisories"],
            dark_mode=dark_mode,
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
            dark_mode=dark_mode,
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
    final_eval: dict[str, Any] | None,
    dark_mode: bool,
) -> None:
    _render_page_header(
        kicker="Registered Machine-Readable Evaluation Artifacts",
        title="Model Benchmarks, Final Test & XAI",
        subtitle=(
            "Single confirmatory held-out test results (n_test = 114) kept strictly separate from "
            "Training-Only 5-Fold CV comparisons across eight baselines, three tuned families, and SHAP XAI."
        ),
    )
    t = _theme_tokens(dark_mode)

    train_n = (split_summary or {}).get("counts", {}).get("train", {}).get("total", 455)
    train_b = (split_summary or {}).get("counts", {}).get("train", {}).get("B", 285)
    train_m = (split_summary or {}).get("counts", {}).get("train", {}).get("M", 170)
    test_n = (split_summary or {}).get("counts", {}).get("test", {}).get("total", 114)
    test_b = (split_summary or {}).get("counts", {}).get("test", {}).get("B", 72)
    test_m_cnt = (split_summary or {}).get("counts", {}).get("test", {}).get("M", 42)

    has_final_eval = bool(
        predictor.metadata.held_out_test_opened
        and final_eval is not None
        and isinstance(final_eval.get("test_metrics"), dict)
    )

    if has_final_eval:
        st.success(
            f"**Final Confirmatory Held-Out Test Complete (`{final_eval.get('evaluation_id', 'EVAL_FINAL_TEST_S07')}`):** "
            f"The frozen `{predictor.metadata.model_id}` pipeline was evaluated once on the locked held-out test partition "
            f"(`n_test = {test_n}`: {test_b} Benign, {test_m_cnt} Malignant) at operating threshold `0.0` with "
            f"**zero post-test model or threshold changes**. Final Held-Out Test (`n_test = {test_n}`) and "
            f"Training-Only 5-Fold Stratified Cross-Validation (`n_train = {train_n}`) partitions remain strictly separated below."
        )
        tab_final, tab_sel, tab_base, tab_xai = st.tabs(
            [
                "Final Held-Out Test (TAB12–TAB13)",
                "Candidate Ranking & Tuning (TAB09–TAB10)",
                "Eight Baselines Across Six Families (TAB07)",
                "Global & Local SHAP Explainability (TAB11 / XAI001)",
            ]
        )
        with tab_final:
            ftm = final_eval["test_metrics"]
            wci = final_eval.get("wilson_95ci", {})
            bci = final_eval.get("bootstrap_95ci", {}).get("intervals", {})
            acc_ci = wci.get("accuracy", [0.0, 0.0])
            rec_ci = wci.get("malignant_recall_sensitivity", [0.0, 0.0])
            spec_ci = wci.get("specificity", [0.0, 0.0])
            auc_b = bci.get("roc_auc", {})

            _render_html(
                f"""
                <div class="bw-kpi-grid" style="margin-top:0.35rem;">
                    <div class="bw-kpi-card">
                        <div class="bw-kpi-head">
                            <span class="bw-kpi-label">Held-Out Accuracy</span>
                            <span class="bw-icon-tile" style="background:{t['tile_sky_bg']};">
                                {_svg_icon("check", t['tile_sky_fg'], 15)}
                            </span>
                        </div>
                        <div class="bw-kpi-value">{float(ftm['accuracy']) * 100:.2f}%</div>
                        <div class="bw-kpi-sub">{int(ftm['tp']) + int(ftm['tn'])}/{int(ftm['n_total'])} &middot; Wilson CI [{float(acc_ci[0]):.4f}, {float(acc_ci[1]):.4f}]</div>
                    </div>
                    <div class="bw-kpi-card">
                        <div class="bw-kpi-head">
                            <span class="bw-kpi-label">Malignant Recall (Sens.)</span>
                            <span class="bw-icon-tile" style="background:{t['tile_rose_bg']};">
                                {_svg_icon("target", t['tile_rose_fg'], 15)}
                            </span>
                        </div>
                        <div class="bw-kpi-value">{float(ftm['malignant_recall_sensitivity']) * 100:.2f}%</div>
                        <div class="bw-kpi-sub">{int(ftm['tp'])}/{int(ftm['n_malignant'])} &middot; Wilson CI [{float(rec_ci[0]):.4f}, {float(rec_ci[1]):.4f}]</div>
                    </div>
                    <div class="bw-kpi-card">
                        <div class="bw-kpi-head">
                            <span class="bw-kpi-label">Specificity (Benign)</span>
                            <span class="bw-icon-tile" style="background:{t['tile_emerald_bg']};">
                                {_svg_icon("shield", t['tile_emerald_fg'], 15)}
                            </span>
                        </div>
                        <div class="bw-kpi-value">{float(ftm['specificity']) * 100:.2f}%</div>
                        <div class="bw-kpi-sub">{int(ftm['tn'])}/{int(ftm['n_benign'])} &middot; Wilson CI [{float(spec_ci[0]):.4f}, {float(spec_ci[1]):.4f}]</div>
                    </div>
                    <div class="bw-kpi-card">
                        <div class="bw-kpi-head">
                            <span class="bw-kpi-label">Held-Out ROC-AUC</span>
                            <span class="bw-icon-tile" style="background:{t['tile_teal_bg']};">
                                {_svg_icon("performance", t['tile_teal_fg'], 15)}
                            </span>
                        </div>
                        <div class="bw-kpi-value">{float(ftm['roc_auc']):.4f}</div>
                        <div class="bw-kpi-sub">Boot CI [{float(auc_b.get('ci95_low', 0.0)):.4f}, {float(auc_b.get('ci95_high', 0.0)):.4f}] &middot; {int(ftm['fn'])} FN / {int(ftm['fp'])} FP</div>
                    </div>
                </div>
                """
            )

            st.subheader("Final Held-Out Test vs. Training 5-Fold CV (TAB12)")
            tab12 = _load_csv_file(str(TABLES_DIR / "TAB12_final_heldout_test_metrics.csv"))
            if tab12 is not None:
                st.dataframe(tab12, width="stretch", hide_index=True)
                st.caption(
                    f"Source: `reports/tables/TAB12_final_heldout_test_metrics.csv` & `EVAL_FINAL_TEST_S07` "
                    f"(Partition: Held-Out Test, n_test = {int(ftm['n_total'])}; TP={int(ftm['tp'])}, FN={int(ftm['fn'])}, "
                    f"TN={int(ftm['tn'])}, FP={int(ftm['fp'])}; Direct-vs-Wrapper Parity Diff = 0.0)."
                )
            else:
                st.warning("Registered table TAB12 was not found.")

            for fig_name, caption in (
                (
                    "FIG13_final_test_confusion_and_roc.png",
                    "FIG13 — Final Held-Out Confusion Matrix, ROC Curve, and Uncalibrated SVM Margin Separation (n_test = 114).",
                ),
                (
                    "FIG14_cv_vs_final_test_comparison.png",
                    "FIG14 — Generalization Check: Training-Only 5-Fold CV Mean ± 1 SD (n_train = 455) vs. Final Held-Out Test + 95% CI (n_test = 114).",
                ),
            ):
                fig_path = FIGURES_DIR / fig_name
                if fig_path.is_file():
                    st.image(str(fig_path), caption=caption, width="stretch")

            st.subheader("Bounded Non-Identifying Error Summary (TAB13)")
            tab13 = _load_csv_file(str(TABLES_DIR / "TAB13_final_test_error_summary.csv"))
            if tab13 is not None and len(tab13) > 0:
                st.dataframe(tab13, width="stretch", hide_index=True)
                st.caption(
                    "Source: `reports/tables/TAB13_final_test_error_summary.csv` (Zero raw WDBC patient IDs exposed; "
                    "top 3 perturbation drivers computed against frozen StandardScaler training means)."
                )
            for caveat in final_eval.get("caveats", []):
                st.warning(caveat)
    else:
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
        tab09 = _load_csv_file(str(TABLES_DIR / "TAB09_tuning_before_after_comparison.csv"))
        if tab09 is not None and len(tab09) >= 3:
            t_cols = st.columns(3, gap="medium")
            for col_card, (_, row) in zip(t_cols, tab09.head(3).iterrows()):
                is_selected = str(row["model"]) == predictor.metadata.display_name
                pill_text = "SELECTED & FROZEN" if is_selected else str(row["family"]).upper()
                pill_style = (
                    f"background:{t['status_bg']};color:{t['status_text']};border:1px solid {t['status_border']};"
                    if is_selected
                    else f"background:{t['surface_alt']};color:{t['text_muted']};border:1px solid {t['border']};"
                )
                with col_card:
                    st.markdown(
                        f"""
                        <div class="bw-kpi-card" style="margin-bottom:0.85rem;">
                            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;">
                                <span style="font-size:0.88rem;font-weight:700;color:{t['text']};">{html.escape(str(row['model']))}</span>
                                <span style="font-size:0.65rem;font-weight:700;padding:0.15rem 0.5rem;border-radius:999px;{pill_style}">{html.escape(pill_text)}</span>
                            </div>
                            <div class="bw-kpi-value bw-tabular">{float(row['tuned_roc_auc']):.4f} <span style="font-size:0.78rem;color:{t['accent']};font-weight:700;">({float(row['delta_roc_auc']):+.4f})</span></div>
                            <div class="bw-kpi-sub">CV ROC-AUC &middot; Recall M {float(row['tuned_recall_M']):.4f} &middot; OOF {html.escape(str(row['tuned_oof_fn_fp']))} FN/FP</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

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
        if tab11 is not None and len(tab11) > 0:
            col_top5, col_table = st.columns([1.0, 1.35], gap="medium")
            with col_top5:
                top5 = tab11.head(5)
                max_val = float(top5["mean_abs_shap"].max()) or 1.0
                rows_html = "".join(
                    (
                        '<div class="bw-shap-row">'
                        '<div class="bw-shap-head">'
                        f'<span class="bw-mono">{html.escape(str(r["feature"]))}</span>'
                        f'<span class="bw-mono" style="color:{t["accent"]};">{float(r["mean_abs_shap"]):.4f}</span>'
                        "</div>"
                        '<div class="bw-shap-track">'
                        f'<div class="bw-shap-fill" style="width:{(float(r["mean_abs_shap"]) / max_val) * 100:.1f}%;"></div>'
                        "</div>"
                        "</div>"
                    )
                    for _, r in top5.iterrows()
                )
                _render_html(
                    f"""
                    <div class="bw-surface">
                        <div class="bw-surface-head">
                            <span class="bw-icon-tile" style="background:{t['tile_sky_bg']};">
                                {_svg_icon("activity", t['tile_sky_fg'], 15)}
                            </span>
                            <h3>Top-5 Global SHAP Drivers</h3>
                        </div>
                        {rows_html}
                        <div style="font-size:0.75rem;color:{t['text_muted']};margin-top:0.6rem;">
                            Mean |SHAP| magnitude on stratified training evaluation subset (TAB11).
                        </div>
                    </div>
                    """
                )
            with col_table:
                st.dataframe(tab11.head(15), width="stretch", hide_index=True, height=340)
                st.caption(
                    "Source: `reports/tables/TAB11_global_xai_importance.csv` (Top 15 of 30 features)."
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
    dark_mode: bool,
) -> None:
    _render_page_header(
        kicker="Data Provenance, Limitations & Group 05 Roster",
        title="Dataset & About BreastWise AI",
        subtitle=(
            "Official UCI WDBC dataset provenance, locked partition counts, methodological limits, "
            "and CSE431 Machine Learning Group 05 team details."
        ),
    )
    _render_disclaimer_banner(dark_mode)
    t = _theme_tokens(dark_mode)

    c_prov, c_lim = st.columns(2, gap="medium")
    with c_prov:
        st.markdown(
            f"""
            <div class="bw-surface">
                <div class="bw-surface-head">
                    <span class="bw-icon-tile" style="background:{t['tile_sky_bg']};">
                        {_svg_icon("database", t['tile_sky_fg'], 15)}
                    </span>
                    <h3>Official Dataset Provenance</h3>
                </div>
                <ul class="bw-list">
                    <li><strong>Dataset:</strong> Breast Cancer Wisconsin (Diagnostic) — WDBC</li>
                    <li><strong>Repository:</strong> UCI Machine Learning Repository (ID <code>17</code>)</li>
                    <li><strong>DOI:</strong> <code>10.24432/C5DW2B</code> &nbsp;|&nbsp; <strong>License:</strong> <code>CC BY 4.0</code></li>
                    <li><strong>Creators:</strong> Wolberg, Street &amp; Mangasarian (University of Wisconsin)</li>
                    <li><strong>Predictors:</strong> 30 continuous features covering 10 nuclear properties
                    (Mean, SE, and Worst) computed from digitized FNA microscopy images.</li>
                    <li><strong>Target Contract:</strong> <code>B &rarr; 0</code> (Benign),
                    <code>M &rarr; 1</code> (Malignant, positive class); identifier <code>id</code> excluded.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_lim:
        st.markdown(
            f"""
            <div class="bw-surface">
                <div class="bw-surface-head">
                    <span class="bw-icon-tile" style="background:{t['tile_amber_bg']};">
                        {_svg_icon("alert", t['tile_amber_fg'], 15)}
                    </span>
                    <h3>Key Limitations &amp; Responsible-Use Boundaries</h3>
                </div>
                <ul class="bw-list">
                    <li><strong>Historical Single-Center Cohort:</strong> 569 FNA cases from a 1990s clinical
                    setting; performance does not generalize to mammography or modern clinical cohorts.</li>
                    <li><strong>Strong Feature Collinearity:</strong> Geometric features (radius, perimeter,
                    area) and contour features (concavity, concave_points) share attribution credit.</li>
                    <li><strong>Uncalibrated Margin:</strong> Outputs are RBF-SVM <code>decision_function</code>
                    margins around <code>0.0</code>, not calibrated clinical risk probabilities.</li>
                    <li><strong>Non-Clinical Prototype:</strong> Built strictly for CSE431 coursework; never
                    for diagnosis, screening, triage, or treatment decisions.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if split_summary:
        counts = split_summary.get("counts", {})
        full_b_pct = counts.get("full", {}).get("B_pct", 62.74)
        full_m_pct = counts.get("full", {}).get("M_pct", 37.26)
        train_n = counts.get("train", {}).get("total", 455)
        test_n = counts.get("test", {}).get("total", 114)
        full_n = counts.get("full", {}).get("total", 569)

        b_left, b_right = st.columns(2, gap="medium")
        with b_left:
            st.markdown(
                f"""
                <div class="bw-surface">
                    <div class="bw-kpi-label">Class Distribution (Full Cohort · N = {full_n})</div>
                    <div class="bw-bar-track">
                        <div style="width:{full_b_pct}%;background:#0D9488;"></div>
                        <div style="width:{full_m_pct}%;background:#E11D48;"></div>
                    </div>
                    <div style="display:flex;justify-content:space-between;font-size:0.78rem;color:{t['text_sec']};font-weight:600;">
                        <span>Benign (B = 0): {counts.get('full', {}).get('B')} ({full_b_pct}%)</span>
                        <span>Malignant (M = 1): {counts.get('full', {}).get('M')} ({full_m_pct}%)</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with b_right:
            st.markdown(
                f"""
                <div class="bw-surface">
                    <div class="bw-kpi-label">Stratified Holdout Partition (SPLIT001 · Seed 42)</div>
                    <div class="bw-bar-track">
                        <div style="width:80%;background:#0284C7;"></div>
                        <div style="width:20%;background:#F59E0B;"></div>
                    </div>
                    <div style="display:flex;justify-content:space-between;font-size:0.78rem;color:{t['text_sec']};font-weight:600;">
                        <span>Train / 5-Fold CV (80%): {train_n} rows</span>
                        <span>Locked Test (20%): {test_n} rows</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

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
        st.dataframe(pd.DataFrame(split_rows), width="stretch", hide_index=True)

    tab01 = _load_csv_file(str(TABLES_DIR / "TAB01_schema_and_class_summary.csv"))
    if tab01 is not None:
        with st.expander("Verified Dataset Audit Summary (TAB01)", expanded=False):
            st.dataframe(tab01, width="stretch", hide_index=True)

    st.subheader("Project Team — CSE431 Machine Learning (Fall 2026 · Group 05)")
    cards_html = "".join(
        (
            '<div class="bw-member-card">'
            f'<div class="bw-avatar">{html.escape(m["initials"])}</div>'
            f'<div class="bw-member-name">{html.escape(m["name"])}</div>'
            f'<div class="bw-member-id">{html.escape(m["student_id"])}</div>'
            f'<div class="bw-member-role">{html.escape(m["role"])}</div>'
            "</div>"
        )
        for m in TEAM_MEMBERS
    )
    _render_html(f'<div class="bw-team-grid">{cards_html}</div>')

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
        page_title="BreastWise AI — Explainable ML Prototype",
        page_icon=":material/biotech:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    if "ui_dark_mode" not in st.session_state:
        st.session_state["ui_dark_mode"] = False
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Home"

    manifest_path_str = os.environ.get(
        "BREASTWISE_MANIFEST_PATH", str(DEFAULT_MANIFEST_PATH)
    )
    artifact_path_override = os.environ.get("BREASTWISE_ARTIFACT_PATH")

    try:
        predictor = _get_verified_predictor(manifest_path_str, artifact_path_override)
    except ArtifactIntegrityError as exc:
        dark_now = bool(st.session_state.get("ui_dark_mode", False))
        _inject_styles(dark_now)
        _render_page_header(
            kicker="Artifact Integrity Verification",
            title="BreastWise AI — Startup Halted",
            subtitle="Verified inference cannot initialize without a matching frozen model artifact.",
        )
        _render_disclaimer_banner(dark_now)
        st.error(
            f"Verified frozen model pipeline could not be loaded: {exc}\n\n"
            "Per project safety policy, this application fails closed and never retrains "
            "models on startup."
        )
        st.stop()
        return

    manifest_data = _load_json_file(manifest_path_str)
    split_summary = _load_json_file(str(SPLITS_DIR / "SPLIT001_summary.json"))
    final_eval = _load_json_file(str(FINAL_EVAL_PATH))

    with st.sidebar:
        st.markdown(
            f"""
            <div class="bw-brand">
                <div class="bw-brand-logo">{_brand_logo_svg(20)}</div>
                <div>
                    <div class="bw-brand-title">BreastWise AI</div>
                    <div class="bw-brand-sub">CSE431 &middot; Fall 2026 &middot; Group 05</div>
                </div>
            </div>
            <div class="bw-nav-section-label">Workspace</div>
            """,
            unsafe_allow_html=True,
        )
        selected_page = st.radio(
            "Navigation",
            options=list(NAV_PAGES),
            format_func=lambda p: NAV_DISPLAY_LABELS.get(p, p),
            key="nav_page",
            label_visibility="collapsed",
        )

        st.markdown('<div class="bw-nav-section-label">Appearance</div>', unsafe_allow_html=True)
        dark_mode = st.toggle(
            "Dark Mode",
            key="ui_dark_mode",
        )

        test_badge = "Evaluated" if predictor.metadata.held_out_test_opened else "Locked"
        st.markdown(
            f"""
            <div class="bw-nav-section-label">Artifact Integrity</div>
            <div class="bw-side-card">
                <div class="bw-side-card-head">
                    <span class="bw-side-card-title">Frozen Pipeline</span>
                    <span class="bw-status-pill"><span class="bw-dot"></span>SHA-256 OK</span>
                </div>
                <div class="bw-kv-row">
                    <span class="bw-kv-label">Model ID</span>
                    <span class="bw-kv-val">{html.escape(predictor.metadata.model_id)}</span>
                </div>
                <div class="bw-kv-row">
                    <span class="bw-kv-label">Estimator</span>
                    <span class="bw-kv-val">RBF-SVC</span>
                </div>
                <div class="bw-kv-row">
                    <span class="bw-kv-label">Digest</span>
                    <span class="bw-kv-val">{html.escape(predictor.metadata.artifact_sha256_short)}</span>
                </div>
                <div class="bw-kv-row">
                    <span class="bw-kv-label">Threshold</span>
                    <span class="bw-kv-val">{predictor.metadata.operating_threshold:.1f} (margin)</span>
                </div>
                <div class="bw-kv-row">
                    <span class="bw-kv-label">Test Set</span>
                    <span class="bw-kv-val">{test_badge}</span>
                </div>
            </div>
            <div class="bw-side-foot">
                <strong>Non-Clinical Prototype:</strong> Educational coursework demo only.
                Do not enter or upload real patient records.
            </div>
            """,
            unsafe_allow_html=True,
        )

    _inject_styles(dark_mode)
    _render_top_navbar(selected_page, predictor, dark_mode)

    if selected_page == "Home":
        _render_home_page(predictor, manifest_data, split_summary, final_eval, dark_mode)
    elif selected_page == "Predict":
        _render_predict_page(predictor, dark_mode)
    elif selected_page == "Result":
        _render_result_page(predictor, dark_mode)
    elif selected_page == "Performance":
        _render_performance_page(predictor, split_summary, final_eval, dark_mode)
    else:
        _render_about_page(predictor, split_summary, dark_mode)


if __name__ == "__main__":
    main()
