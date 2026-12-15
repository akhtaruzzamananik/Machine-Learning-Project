"""Build the 13-slide CSE431 Machine Learning Presentation (.pptx) for BreastWise AI (Group 05).

Designed for a 5-presenter, 12-minute academic defense aligned to DIU's rubric:
- Defining Problem Statement (1 mark)
- Use of Appropriate Method / Formula (2 marks)
- Findings / Solution (1 mark)
- Individual Relevant Knowledge (1 mark per member)

All numeric tables, metrics, hashes, and error-analysis plots are loaded directly
from verified repository artifacts under reports/ and models/.

Output:
    reports/presentation/BreastWise_CSE431_Presentation_Group05.pptx
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
APP_SHOTS_DIR = REPO_ROOT / "reports" / "app_screenshots"
TABLES_DIR = REPO_ROOT / "reports" / "tables"
EVAL_JSON_PATH = REPO_ROOT / "reports" / "evaluation" / "EVAL_FINAL_TEST_S07.json"
MANIFEST_PATH = REPO_ROOT / "models" / "frozen" / "freeze_manifest.json"
XAI_JSON_PATH = REPO_ROOT / "reports" / "explainability" / "XAI001_report.json"
LEAKAGE_JSON_PATH = TABLES_DIR / "s03_leakage_audit_report.json"
OUT_DIR = REPO_ROOT / "reports" / "presentation"
TMP_DIR = REPO_ROOT / "tmp" / "slide_assets"
PPTX_PATH = OUT_DIR / "BreastWise_CSE431_Presentation_Group05.pptx"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.500)

# Clean Clinical Academic Palette (Crisp light canvas matching white-bg figures)
C_BG = RGBColor(0xF8, 0xFA, 0xFC)         # #F8FAFC Off-white canvas
C_CARD = RGBColor(0xFF, 0xFF, 0xFF)       # #FFFFFF White card
C_NAVY = RGBColor(0x0F, 0x29, 0x42)       # #0F2942 Deep academic navy
C_NAVY_MID = RGBColor(0x1E, 0x3A, 0x5F)   # #1E3A5F Secondary navy
C_TEAL = RGBColor(0x0F, 0x76, 0x6E)       # #0F766E Clinical teal
C_TEAL_LIGHT = RGBColor(0xF0, 0xFD, 0xFA) # #F0FDFA Teal tint
C_BLUE = RGBColor(0x1D, 0x4E, 0xD8)       # #1D4ED8 Accent link blue
C_BLUE_LIGHT = RGBColor(0xEF, 0xF6, 0xFF) # #EFF6FF Subtle blue tint
C_INK = RGBColor(0x0F, 0x17, 0x2A)        # #0F172A Primary body text
C_MUTED = RGBColor(0x47, 0x55, 0x69)      # #475569 Muted text
C_SUBTLE = RGBColor(0x64, 0x74, 0x8B)     # #64748B Footer text
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)     # #CBD5E1 Card border
C_ROW_ALT = RGBColor(0xF1, 0xF5, 0xF9)    # #F1F5F9 Zebra table row
C_GREEN = RGBColor(0x04, 0x78, 0x57)      # #047857 Positive / pass green
C_GREEN_BG = RGBColor(0xEC, 0xFD, 0xF5)   # #ECFDF5 Pass card fill
C_GREEN_BD = RGBColor(0x6E, 0xE7, 0xB7)   # #6EE7B7 Pass border
C_RED = RGBColor(0xB9, 0x1C, 0x1C)        # #B91C1C Alert crimson
C_RED_BG = RGBColor(0xFE, 0xF2, 0xF2)     # #FEF2F2 Alert fill
C_RED_BD = RGBColor(0xFC, 0xA5, 0xA5)     # #FCA5A5 Alert border
C_AMBER = RGBColor(0xB4, 0x53, 0x09)      # #B45309 Amber highlight
C_AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)   # #FFFBEB Amber tint
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT_UI = "Segoe UI"
FONT_MONO = "Consolas"

TEAM_MEMBERS = [
    ("1", "232-15-226", "Al-Javin Nishu", "Scope, Dataset Audit, Report Integration", "Slides 1-3 (2:00)"),
    ("2", "232-15-252", "Akhtaruzzaman Anik", "Team Lead, Preprocessing, Modeling & App", "Slides 4-6 (2:30)"),
    ("3", "232-15-591", "Alzubair Ahmed", "Tree/Ensemble Models & Tuning Review", "Slides 7-8 (2:00)"),
    ("4", "232-15-847", "Rayan Ahmed", "Metrics, Leakage Audit & Final Test", "Slides 9-10 (2:30)"),
    ("5", "232-15-895", "Nafis Sadiq", "MLP, XAI (SHAP), App & Live Demo", "Slides 11-13 (2:30)"),
]


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _set_slide_bg(slide: Any, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor,
    line_color: RGBColor | None = None,
    line_pt: float = 1.0,
    rounded: bool = False,
) -> Any:
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        try:
            shp.adjustments[0] = 0.04
        except Exception:
            pass
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if line_color is not None:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def _add_textbox(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    font_size: float = 12.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = C_INK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    font_name: str = FONT_UI,
    margin_lr: float = 0.06,
    margin_tb: float = 0.04,
) -> Any:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)
    p = tf.paragraphs[0]
    p.alignment = align
    if text:
        run = p.add_run()
        run.text = text
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return tb


def _add_rich_lines(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    items: list[tuple[str, str]],
    font_size: float = 11.0,
    space_after_pt: float = 5.0,
    line_spacing: float = 1.15,
    lead_color: RGBColor = C_NAVY,
    body_color: RGBColor = C_INK,
    bullet_prefix: str = "• ",
) -> Any:
    """Add paragraphs where each tuple is (bold_lead, normal_body)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(space_after_pt)
        p.line_spacing = line_spacing
        if bullet_prefix:
            r0 = p.add_run()
            r0.text = bullet_prefix
            r0.font.name = FONT_UI
            r0.font.size = Pt(font_size)
            r0.font.bold = True
            r0.font.color.rgb = C_TEAL
        if lead:
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = FONT_UI
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = lead_color
        if body:
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_UI
            r2.font.size = Pt(font_size)
            r2.font.bold = False
            r2.font.color.rgb = body_color
    return tb


def _add_image_fit(
    slide: Any,
    img_path: Path,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
    border: bool = True,
) -> tuple[float, float, float, float]:
    """Place an image inside (box_x, box_y, box_w, box_h) preserving exact aspect ratio."""
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    img_ratio = iw / ih
    box_ratio = box_w / box_h
    if img_ratio > box_ratio:
        draw_w = box_w
        draw_h = box_w / img_ratio
    else:
        draw_h = box_h
        draw_w = box_h * img_ratio
    draw_x = box_x + (box_w - draw_w) / 2.0
    draw_y = box_y + (box_h - draw_h) / 2.0
    if border:
        _add_rect(
            slide,
            draw_x - 0.02,
            draw_y - 0.02,
            draw_w + 0.04,
            draw_h + 0.04,
            C_WHITE,
            C_BORDER,
            0.75,
            rounded=False,
        )
    slide.shapes.add_picture(
        str(img_path),
        Inches(draw_x),
        Inches(draw_y),
        width=Inches(draw_w),
        height=Inches(draw_h),
    )
    return draw_x, draw_y, draw_w, draw_h


def _set_cell_borders(cell: Any, border_hex: str = "CBD5E1", width_emu: str = "6350") -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("lnL", "lnR", "lnT", "lnB"):
        existing = tcPr.find(f"{{http://schemas.openxmlformats.org/drawingml/2006/main}}{tag}")
        if existing is not None:
            tcPr.remove(existing)
        ln = parse_xml(
            f'<a:{tag} {nsdecls("a")} w="{width_emu}" cap="flat" cmpd="sng" algn="ctr">'
            f'<a:solidFill><a:srgbClr val="{border_hex}"/></a:solidFill>'
            f'</a:{tag}>'
        )
        tcPr.append(ln)


def _format_cell(
    cell: Any,
    text: str,
    font_size: float = 9.5,
    bold: bool = False,
    color: RGBColor = C_INK,
    fill: RGBColor | None = None,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    font_name: str = FONT_UI,
) -> None:
    if fill is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.06)
    cell.margin_right = Inches(0.06)
    cell.margin_top = Inches(0.03)
    cell.margin_bottom = Inches(0.03)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    _set_cell_borders(cell)


def _add_chrome(
    slide: Any,
    slide_num: int,
    section_tag: str,
    title: str,
    speaker_badge: str,
    notes_text: str,
) -> None:
    """Apply consistent header, speaker badge, footer bar, and speaker notes."""
    _set_slide_bg(slide, C_BG)
    # Top accent bar (navy + teal left accent)
    _add_rect(slide, 0.0, 0.0, 13.333, 0.07, C_NAVY)
    _add_rect(slide, 0.0, 0.0, 3.10, 0.07, C_TEAL)

    # Section tag
    _add_textbox(
        slide,
        0.50,
        0.16,
        7.80,
        0.24,
        section_tag.upper(),
        font_size=9.5,
        bold=True,
        color=C_TEAL,
        margin_lr=0.0,
        margin_tb=0.0,
    )
    # Slide title — keep crisp single line well clear of divider at y=0.97"
    _add_textbox(
        slide,
        0.50,
        0.41,
        8.92,
        0.48,
        title,
        font_size=20.5,
        bold=True,
        color=C_NAVY,
        margin_lr=0.0,
        margin_tb=0.0,
    )
    # Speaker & timing pill top-right
    _add_rect(slide, 9.48, 0.23, 3.35, 0.42, C_TEAL_LIGHT, C_TEAL, 0.9, rounded=True)
    _add_textbox(
        slide,
        9.52,
        0.25,
        3.27,
        0.38,
        speaker_badge,
        font_size=9.5,
        bold=True,
        color=C_NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.02,
        margin_tb=0.0,
    )
    # Header divider
    _add_rect(slide, 0.50, 0.97, 12.33, 0.015, C_BORDER)

    # Footer divider & text
    _add_rect(slide, 0.50, 7.06, 12.33, 0.012, C_BORDER)
    _add_textbox(
        slide,
        0.50,
        7.11,
        10.50,
        0.28,
        "BreastWise AI  |  CSE431: Machine Learning  |  Group 05 · Section 65_G  |  Daffodil International University",
        font_size=8.5,
        color=C_SUBTLE,
        margin_lr=0.0,
        margin_tb=0.0,
    )
    _add_textbox(
        slide,
        11.33,
        7.11,
        1.50,
        0.28,
        f"Slide {slide_num} / 13",
        font_size=9.0,
        bold=True,
        color=C_NAVY,
        align=PP_ALIGN.RIGHT,
        margin_lr=0.0,
        margin_tb=0.0,
    )

    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = notes_text.strip()


def _generate_slide10_error_asset(eval_json: dict[str, Any]) -> Path:
    """Create crisp publication chart for Slide 10 from verified EVAL_FINAL_TEST_S07.json."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TMP_DIR / "slide10_error_and_threshold.png"

    roc = eval_json["roc_curve_points"]
    fpr = np.array(roc["fpr"], dtype=float)
    tpr = np.array(roc["tpr"], dtype=float)
    ms = eval_json["margin_summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 3.05), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Held-Out Test ROC Step Curve highlighting threshold shift cost
    ax1.set_facecolor("#F8FAFC")
    ax1.step(fpr, tpr, where="post", color="#0F2942", lw=2.3, label=f"Frozen SVM ROC (AUC = {eval_json['test_metrics']['roc_auc']:.4f})")
    ax1.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.0, label="Chance (AUC = 0.50)")
    ax1.scatter([0.0], [0.97619], color="#047857", s=70, zorder=5)
    ax1.annotate(
        "Prespecified Threshold = 0.0\nTPR = 97.62% (41/42), FPR = 0% (0 FP)",
        xy=(0.0, 0.97619),
        xytext=(0.04, 0.36),
        fontsize=7.9,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#6EE7B7", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.2),
    )
    ax1.scatter([0.138889], [1.0], color="#B91C1C", s=70, zorder=5)
    ax1.annotate(
        "Cutoff < -1.016 to catch test_pos=12:\n+10 Benign become FP (13.89% FPR)",
        xy=(0.138889, 1.0),
        xytext=(0.34, 0.68),
        fontsize=7.9,
        fontweight="bold",
        color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#FCA5A5", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.2),
    )
    ax1.set_title("A. Test ROC Threshold Tradeoff (n = 114)", fontsize=10, fontweight="bold", color="#0F2942", pad=8)
    ax1.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=8.8, color="#1E293B")
    ax1.set_ylabel("True Positive Rate (Recall)", fontsize=8.8, color="#1E293B")
    ax1.set_xlim(-0.04, 1.02)
    ax1.set_ylim(0.0, 1.06)
    ax1.grid(True, linestyle=":", alpha=0.55, color="#CBD5E1")
    ax1.tick_params(labelsize=8)
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    # Panel B: Class Margin Ranges + Top 3 Perturbation Drivers of test_pos=12
    ax2.set_facecolor("#F8FAFC")
    # Draw margin range bars for Benign and Malignant classes
    y_ben, y_mal = 1.65, 1.10
    ax2.hlines(y_ben, ms["benign_min"], ms["benign_max"], color="#0F766E", lw=6, alpha=0.85, label="Benign Range [-4.00, -0.18]")
    ax2.scatter([ms["benign_median"]], [y_ben], color="#0F2942", s=55, zorder=5)
    ax2.text(ms["benign_median"], y_ben + 0.14, f"B Med: {ms['benign_median']:.2f}", ha="center", fontsize=7.8, fontweight="bold", color="#0F2942")

    ax2.hlines(y_mal, ms["malignant_min"], ms["malignant_max"], color="#B91C1C", lw=6, alpha=0.85, label="Malignant Range [-1.02, +5.06]")
    ax2.scatter([ms["malignant_median"]], [y_mal], color="#7F1D1D", s=55, zorder=5)
    ax2.text(ms["malignant_median"], y_mal + 0.14, f"M Med: +{ms['malignant_median']:.2f}", ha="center", fontsize=7.8, fontweight="bold", color="#7F1D1D")

    ax2.axvline(0.0, color="#0F172A", ls="--", lw=1.4)
    ax2.text(0.12, 1.92, "Threshold = 0.0", fontsize=8.0, fontweight="bold", color="#0F172A")

    # Highlight single FN case
    ax2.scatter([-1.015967], [y_mal], color="#DC2626", marker="X", s=110, zorder=6)
    ax2.annotate(
        "Single FN (test_pos=12)\nMargin = -1.016",
        xy=(-1.015967, y_mal),
        xytext=(-4.05, 0.56),
        fontsize=7.9,
        fontweight="bold",
        color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#FCA5A5", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.1),
    )

    # Annotate top 3 perturbation drivers right inside lower right panel space
    drivers_txt = (
        "Top Perturbation Drivers (TAB13):\n"
        "1. texture_worst:   -0.453\n"
        "2. texture_mean:    -0.219\n"
        "3. symmetry_worst:  -0.164"
    )
    ax2.text(
        0.55,
        0.34,
        drivers_txt,
        fontsize=7.6,
        family="monospace",
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFFFFF", ec="#CBD5E1", lw=0.9),
    )
    ax2.set_title("B. Signed Margin Span & Single Error Drivers", fontsize=10, fontweight="bold", color="#0F2942", pad=8)
    ax2.set_xlabel("SVM decision_function Margin (Threshold = 0.0)", fontsize=8.8, color="#1E293B")
    ax2.set_xlim(-4.4, 5.4)
    ax2.set_ylim(0.18, 2.08)
    ax2.set_yticks([y_mal, y_ben])
    ax2.set_yticklabels(["Malignant (n=42)", "Benign (n=72)"], fontsize=8.4, fontweight="bold")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.55, color="#CBD5E1")
    ax2.tick_params(axis="x", labelsize=8)

    plt.tight_layout(pad=1.2)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_presentation() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eval_json = _load_json(EVAL_JSON_PATH)
    manifest = _load_json(MANIFEST_PATH)
    xai_json = _load_json(XAI_JSON_PATH)
    leakage_json = _load_json(LEAKAGE_JSON_PATH)
    tab07 = _load_csv(TABLES_DIR / "TAB07_baseline_cv_comparison.csv")
    tab09 = _load_csv(TABLES_DIR / "TAB09_tuning_before_after_comparison.csv")
    tab12 = _load_csv(TABLES_DIR / "TAB12_final_heldout_test_metrics.csv")
    tab13 = _load_csv(TABLES_DIR / "TAB13_final_test_error_summary.csv")

    slide10_fig = _generate_slide10_error_asset(eval_json)

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank_layout = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: TITLE SLIDE (Speaker 1: Al-Javin Nishu · ~20s)
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    _set_slide_bg(s1, C_BG)
    # Hero deep-navy top canvas
    _add_rect(s1, 0.0, 0.0, 13.333, 4.18, C_NAVY)
    _add_rect(s1, 0.0, 4.18, 13.333, 0.08, C_TEAL)

    # Top pill badges
    _add_rect(s1, 0.65, 0.42, 4.95, 0.34, C_NAVY_MID, C_TEAL, 0.9, rounded=True)
    _add_textbox(
        s1, 0.72, 0.43, 4.80, 0.32,
        "CSE431: MACHINE LEARNING  |  FALL 2026  |  GROUP 05 (65_G)",
        font_size=9.5, bold=True, color=RGBColor(0x99, 0xF6, 0xE4),
        valign=MSO_ANCHOR.MIDDLE, margin_lr=0.04, margin_tb=0.0,
    )
    _add_rect(s1, 9.75, 0.42, 2.93, 0.34, C_TEAL, None, 0.0, rounded=True)
    _add_textbox(
        s1, 9.75, 0.43, 2.93, 0.32,
        "12-MIN PRESENTATION  ·  13 SLIDES",
        font_size=9.5, bold=True, color=C_WHITE,
        align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0, margin_tb=0.0,
    )

    # Project Main Title & Subtitle
    _add_textbox(
        s1, 0.65, 1.00, 12.0, 0.78,
        "BreastWise AI",
        font_size=42.0, bold=True, color=C_WHITE, margin_lr=0.0, margin_tb=0.0,
    )
    _add_textbox(
        s1, 0.65, 1.82, 11.8, 0.72,
        "An Explainable, Leakage-Safe Machine Learning Pipeline for Breast Mass Classification",
        font_size=18.5, bold=False, color=RGBColor(0xE2, 0xE8, 0xF0), margin_lr=0.0, margin_tb=0.0,
    )

    # Key Metric Highlight Pills inside Hero
    hero_pills = [
        ("Dataset", "UCI WDBC (n = 569, 30 Features)"),
        ("Selected Model", "RBF SVM · MOD-SVM-TUNE-01"),
        ("Held-Out Test", "99.12% Acc · 0.9967 AUC · 0 FP"),
        ("Live App", "breastwise-ai.streamlit.app"),
    ]
    px = 0.65
    for lbl, val in hero_pills:
        _add_rect(s1, px, 2.86, 2.86, 0.90, C_NAVY_MID, RGBColor(0x33, 0x5C, 0x81), 0.9, rounded=True)
        _add_textbox(s1, px + 0.14, 2.94, 2.58, 0.24, lbl.upper(), font_size=8.5, bold=True, color=RGBColor(0x5E, 0xEA, 0xD4), margin_lr=0.0, margin_tb=0.0)
        _add_textbox(s1, px + 0.14, 3.22, 2.58, 0.44, val, font_size=10.5, bold=True, color=C_WHITE, margin_lr=0.0, margin_tb=0.0)
        px += 3.04

    # Instructor & Institution strip
    _add_rect(s1, 0.65, 4.46, 12.03, 0.54, C_WHITE, C_BORDER, 0.9, rounded=True)
    _add_textbox(
        s1, 0.82, 4.50, 11.70, 0.46,
        "Submitted to:  Md. Shahriar Shakil, Lecturer, Dept. of Computer Science & Engineering, Daffodil International University (DIU)",
        font_size=11.0, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0, margin_tb=0.0,
    )

    # 5 Team Member Cards
    mx = 0.65
    mw = 2.29
    for idx, sid, name, role, spk in TEAM_MEMBERS:
        _add_rect(s1, mx, 5.18, mw, 1.82, C_WHITE, C_BORDER, 1.0, rounded=True)
        _add_rect(s1, mx, 5.18, mw, 0.08, C_TEAL if idx == "2" else C_NAVY)
        _add_textbox(s1, mx + 0.12, 5.32, mw - 0.24, 0.24, f"MEMBER {idx}  ·  {sid}", font_size=8.5, bold=True, color=C_TEAL, margin_lr=0.0, margin_tb=0.0)
        _add_textbox(s1, mx + 0.12, 5.56, mw - 0.24, 0.34, name, font_size=11.5, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
        _add_textbox(s1, mx + 0.12, 5.92, mw - 0.24, 0.62, role, font_size=9.0, color=C_MUTED, margin_lr=0.0, margin_tb=0.0)
        _add_rect(s1, mx + 0.12, 6.60, mw - 0.24, 0.28, C_ROW_ALT, None, 0.0, rounded=True)
        _add_textbox(s1, mx + 0.12, 6.61, mw - 0.24, 0.26, spk, font_size=8.5, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0, margin_tb=0.0)
        mx += mw + 0.145

    s1.notes_slide.notes_text_frame.text = (
        "[0:00 - 0:20 | 20 sec] Speaker 1: Al-Javin Nishu (232-15-226)\n"
        "English: 'Assalamu Alaikum Sir. We are Group 05 from Section 65_G presenting our CSE431 Machine Learning project: BreastWise AI — an explainable, leakage-safe machine learning pipeline for benign vs malignant breast mass classification built on the official UCI WDBC dataset.'\n"
        "Bangla Cue: নিজের ও টিমের পরিচয় দিয়ে মূল লক্ষ্য বলুন এবং Slide 2-তে যান।"
    )

    # =========================================================================
    # SLIDE 2: PROBLEM STATEMENT, OBJECTIVES & SCOPE (Speaker 1 · ~50s)
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    _add_chrome(
        s2, 2, "Section 01  ·  Defining Problem Statement (Rubric: 1 Mark)",
        "Problem Statement, Objectives & Non-Clinical Scope",
        "Speaker 1 · Al-Javin Nishu · 50s",
        "[0:20 - 1:10 | 50 sec] Speaker 1: Al-Javin Nishu\n"
        "- State why FNA nuclear morphology classification matters: missed malignancies (False Negatives) carry serious diagnostic risk.\n"
        "- Highlight our 4 core objectives: strict leakage prevention, 8-model comparison, Recall + ROC-AUC priority, and explainable inference.\n"
        "- Clearly state the Non-Clinical Scope: BreastWise AI is an educational research prototype trained on 569 historical 1993 WDBC samples — not a medical device.\n"
        "- Briefly sweep across the 7-stage S01->S07 workflow diagram on the right before moving to Slide 3.",
    )

    # Left column cards
    _add_rect(s2, 0.50, 1.15, 6.00, 1.56, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_rect(s2, 0.50, 1.15, 0.08, 1.56, C_NAVY)
    _add_textbox(s2, 0.72, 1.24, 5.65, 0.30, "1. Clinical & Analytical Challenge", font_size=13.0, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_rich_lines(s2, 0.72, 1.56, 5.65, 1.08, [
        ("Complex Morphology: ", "Fine Needle Aspiration (FNA) slides yield 30 numeric nuclear descriptors across 10 cell traits."),
        ("Asymmetric Error Cost: ", "False Negatives miss malignant cases; high Recall and threshold-free ROC-AUC are essential."),
    ], font_size=10.5, space_after_pt=4.0)

    _add_rect(s2, 0.50, 2.86, 6.00, 2.38, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_rect(s2, 0.50, 2.86, 0.08, 2.38, C_TEAL)
    _add_textbox(s2, 0.72, 2.95, 5.65, 0.30, "2. Core Engineering Objectives", font_size=13.0, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_rich_lines(s2, 0.72, 3.28, 5.65, 1.88, [
        ("Leakage-Free Design: ", "Strict 80/20 stratified lock; fit scalers and selectors inside CV folds only."),
        ("Fair Benchmarking: ", "Compare 8 classifiers across 6 model families with unified binary metric contracts."),
        ("Pre-Test Discipline: ", "Tune on training folds, freeze winning pipeline via SHA-256, and test once."),
        ("Transparent XAI & App: ", "Deliver global/local SHAP plus a fail-closed Streamlit prototype."),
    ], font_size=10.2, space_after_pt=4.5)

    _add_rect(s2, 0.50, 5.40, 6.00, 1.44, C_RED_BG, C_RED_BD, 1.0, rounded=True)
    _add_rect(s2, 0.50, 5.40, 0.08, 1.44, C_RED)
    _add_textbox(s2, 0.72, 5.49, 5.65, 0.28, "3. Mandatory Non-Clinical Scope Boundary", font_size=12.0, bold=True, color=C_RED, margin_lr=0.0, margin_tb=0.0)
    _add_rich_lines(s2, 0.72, 5.79, 5.65, 0.98, [
        ("Educational Prototype Only: ", "Trained on public 1993 UCI WDBC (n = 569); lacks external hospital validation."),
        ("Not a Medical Device: ", "Must not be used for clinical diagnosis, screening, or treatment guidance."),
    ], font_size=10.0, lead_color=C_RED, space_after_pt=3.0)

    # Right column: Visual 7-Stage Pipeline Diagram
    _add_rect(s2, 6.72, 1.15, 6.11, 5.69, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_textbox(s2, 6.92, 1.25, 5.70, 0.32, "End-to-End 7-Stage Research Pipeline (S01 -> S07)", font_size=13.0, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    stages = [
        ("S01", "Scope & Preregistered Protocol", "EVAL_PROTO_V1 rules before touching data", C_NAVY),
        ("S02", "Dataset Intake & EDA Audit", "Official UCI wdbc.data SHA-256 + 569x32 audit", C_NAVY),
        ("S03", "Contract, 80/20 Split & Pipelines", "SPLIT001 (455/114), Scaled vs Unscaled, 0 Leakage", C_TEAL),
        ("S04", "8-Classifier Baseline CV", "5-fold CV benchmark across 6 distinct ML families", C_NAVY),
        ("S05", "Grid Tuning (170 Trials) + XAI + Freeze", "MOD-SVM-TUNE-01 frozen via SHA-256 + SHAP", C_TEAL),
        ("S06", "Fail-Closed Streamlit Web App", "Strict schema validation + live feature perturbation", C_NAVY),
        ("S07", "Single Confirmatory Held-Out Test", "Locked 114 test rows scored once (no post-tuning)", C_GREEN),
    ]
    sy = 1.66
    for code, stitle, sdesc, badge_col in stages:
        _add_rect(s2, 6.94, sy, 5.67, 0.56, C_ROW_ALT, C_BORDER, 0.75, rounded=True)
        _add_rect(s2, 7.02, sy + 0.09, 0.58, 0.38, badge_col, None, 0.0, rounded=True)
        _add_textbox(s2, 7.02, sy + 0.10, 0.58, 0.36, code, font_size=9.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0, margin_tb=0.0)
        _add_textbox(s2, 7.72, sy + 0.05, 4.78, 0.24, stitle, font_size=10.2, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
        _add_textbox(s2, 7.72, sy + 0.28, 4.78, 0.24, sdesc, font_size=8.8, color=C_MUTED, margin_lr=0.0, margin_tb=0.0)
        sy += 0.65

    # Bottom KPI bar inside Right card
    kpi_s2 = [("569", "UCI Samples"), ("30", "FNA Predictors"), ("8", "ML Classifiers"), ("1", "Held-Out Test Run")]
    kx = 6.94
    for kv, kl in kpi_s2:
        _add_rect(s2, kx, 6.24, 1.33, 0.48, C_TEAL_LIGHT, C_TEAL, 0.75, rounded=True)
        _add_textbox(s2, kx, 6.26, 1.33, 0.24, kv, font_size=12.0, bold=True, color=C_TEAL, align=PP_ALIGN.CENTER, margin_lr=0.0, margin_tb=0.0)
        _add_textbox(s2, kx, 6.49, 1.33, 0.20, kl, font_size=8.0, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER, margin_lr=0.0, margin_tb=0.0)
        kx += 1.445

    # =========================================================================
    # SLIDE 3: DATASET INTAKE & EDA FINDINGS (Speaker 1 · ~50s)
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    _add_chrome(
        s3, 3, "Section 02  ·  Dataset Intake & Exploratory Audit",
        "Official UCI WDBC Dataset & Key EDA Findings",
        "Speaker 1 · Al-Javin Nishu · 50s",
        "[1:10 - 2:00 | 50 sec] Speaker 1: Al-Javin Nishu\n"
        "- Dataset: UCI WDBC (DS001, UCI ID 17, DOI 10.24432/C5DW2B), verified via SHA-256 checksum on wdbc.data.\n"
        "- We reconciled wdbc.data (headerless, diagnosis at col 2) against static data.csv (headered, Diagnosis at col 32) to verify zero discrepancies.\n"
        "- Zero missing values or duplicates. Class balance: 357 Benign (62.74%) vs 212 Malignant (37.26%, positive class = 1) -> ratio 1.68:1.\n"
        "- Two critical ML findings visible in our plots: (1) features span >6 orders of magnitude (0.0008948 to 4254.0), requiring scaling; (2) 21/435 pairs have |r| >= 0.90 collinearity, and right-tail outliers like area_se (11.42%) are biological signals kept intact.\n"
        "- Hand off to Team Lead Anik for Split & Pipelines.",
    )

    # Left column: Integrity & EDA insights
    _add_rect(s3, 0.50, 1.15, 5.15, 2.55, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_textbox(s3, 0.68, 1.24, 4.80, 0.28, "Dataset Integrity & Schema (DS001 / TAB01)", font_size=12.0, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_rich_lines(s3, 0.68, 1.56, 4.80, 2.08, [
        ("Official Provenance: ", "UCI ID 17 (DOI: 10.24432/C5DW2B), wdbc.data SHA-256 verified."),
        ("Format Cross-Check: ", "Reconciled wdbc.data (col 2 label) vs data.csv (col 32 label)."),
        ("Dimensions: ", "569 rows x 30 float64 predictors (10 traits x mean, se, worst); id excluded."),
        ("Zero Data Defects: ", "0 missing/sentinel values, 0 NaN/Inf, 0 negative values, 0 duplicate rows."),
    ], font_size=9.8, space_after_pt=4.0)

    _add_rect(s3, 0.50, 3.84, 5.15, 3.00, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_rect(s3, 0.50, 3.84, 5.15, 0.06, C_TEAL)
    _add_textbox(s3, 0.68, 3.98, 4.80, 0.28, "Critical EDA Discoveries Guiding Modeling", font_size=12.0, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_rich_lines(s3, 0.68, 4.30, 4.80, 2.46, [
        ("Mild Class Imbalance: ", "357 Benign (62.74%) vs 212 Malignant (37.26%), 1.68 : 1 ratio."),
        (">6-Order Scale Span: ", "fractal_dimension_se min 0.0008948 vs area_worst max 4254.0 -> StandardScaler needed for linear/kernel/neural models."),
        ("Severe Collinearity (TAB04): ", "21/435 pairs have |r| >= 0.90 (radius_mean & perimeter_mean r = 0.9979)."),
        ("Outliers Retained (TAB02): ", "area_se has 65 (11.42%) right-tail extremes > 1.5*IQR; kept as genuine tumor growth signals."),
    ], font_size=9.7, space_after_pt=4.5)

    # Right top: FIG01
    _add_rect(s3, 5.82, 1.15, 7.01, 2.48, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_textbox(s3, 5.98, 1.22, 6.70, 0.24, "FIG01: Target Class Distribution (B = 357 vs M = 212)", font_size=10.5, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_image_fit(s3, FIGURES_DIR / "FIG01_target_class_distribution.png", 6.00, 1.48, 6.65, 2.08, border=False)

    # Right bottom: FIG03 Correlation Heatmap
    _add_rect(s3, 5.82, 3.76, 7.01, 3.08, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_textbox(s3, 5.98, 3.83, 6.70, 0.24, "FIG03: Key Predictor Collinearity Heatmap (|r| up to 0.9979)", font_size=10.5, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_image_fit(s3, FIGURES_DIR / "FIG03_correlation_heatmap.png", 6.00, 4.10, 6.65, 2.68, border=False)

    # =========================================================================
    # SLIDE 4: SPLIT, CONTRACT & DUAL PIPELINES (Speaker 2: Anik · ~50s)
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    _add_chrome(
        s4, 4, "Section 03  ·  Leakage-Safe Preprocessing Architecture",
        "Feature Contract, Split & Dual Preprocessing Branches",
        "Speaker 2 · Akhtaruzzaman Anik · 50s",
        "[2:00 - 2:50 | 50 sec] Speaker 2: Akhtaruzzaman Anik (Team Lead)\n"
        "- Explain SPLIT001: 80/20 stratified split (random_state=42, sorted indices) -> 455 Train (285 B / 170 M) and 114 Locked Held-Out Test (72 B / 42 M).\n"
        "- On the 455 training rows only, we run 5-fold StratifiedKFold (364 inner train / 91 val per fold).\n"
        "- FeatureContractValidator strictly blocks id/diagnosis, wrong column ordering, non-numeric types, and NaN/Inf. No SMOTE (D06) to avoid synthetic bias on 1.68:1 data.\n"
        "- Dual branches: StandardScaler runs strictly INSIDE each CV fold for LR, KNN, SVM, MLP; tree models (DT, RF, ET, GB) use raw unscaled features.",
    )

    # Top Left Card: Split & Contract
    _add_rect(s4, 0.50, 1.15, 6.05, 2.38, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_rect(s4, 0.50, 1.15, 0.08, 2.38, C_NAVY)
    _add_textbox(s4, 0.70, 1.24, 5.75, 0.28, "SPLIT001 & FeatureContractValidator (contract.py, split.py)", font_size=11.8, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_rich_lines(s4, 0.70, 1.56, 5.75, 1.90, [
        ("Locked 80/20 Split: ", "455 Train (285 B, 170 M · 37.36% M) | 114 Test (72 B, 42 M · 36.84% M)."),
        ("Sorted Indices & CV: ", "5-fold StratifiedKFold(random_state=42) -> 364 inner train / 91 val per fold."),
        ("Strict Schema Guard: ", "Rejects id/diagnosis leakage, reordered/missing columns, non-numeric or NaN/Inf."),
        ("No Resampling (D06): ", "Avoids SMOTE artifacts on 1.68:1 ratio; uses class_weight='balanced' instead."),
    ], font_size=9.7, space_after_pt=4.0)

    # Top Right Card: Dual Pipeline Branches
    _add_rect(s4, 6.75, 1.15, 6.08, 2.38, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_rect(s4, 6.75, 1.15, 0.08, 2.38, C_TEAL)
    _add_textbox(s4, 6.95, 1.24, 5.78, 0.28, "Dual Leakage-Safe Preprocessing Branches (pipelines.py)", font_size=11.8, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)

    _add_rect(s4, 6.95, 1.62, 5.68, 0.85, C_TEAL_LIGHT, C_TEAL, 0.75, rounded=True)
    _add_textbox(s4, 7.08, 1.66, 5.42, 0.24, "Branch A: scaled_standard (LR, KNN, SVM, MLP)", font_size=10.2, bold=True, color=C_TEAL, margin_lr=0.0, margin_tb=0.0)
    _add_textbox(s4, 7.08, 1.91, 5.42, 0.50, "sklearn Pipeline fits StandardScaler on 364 inner-train rows only -> prevents test/val mean & SD leakage across 6-order feature spans.", font_size=9.3, color=C_INK, margin_lr=0.0, margin_tb=0.0)

    _add_rect(s4, 6.95, 2.57, 5.68, 0.82, C_ROW_ALT, C_BORDER, 0.75, rounded=True)
    _add_textbox(s4, 7.08, 2.61, 5.42, 0.24, "Branch B: unscaled_native (DT, RF, ET, GB)", font_size=10.2, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_textbox(s4, 7.08, 2.86, 5.42, 0.48, "Stateless FeatureContractValidator only -> axis-aligned tree splits are invariant to monotonic scaling and preserve clinical units.", font_size=9.3, color=C_INK, margin_lr=0.0, margin_tb=0.0)

    # Bottom Figure Row: FIG05 & FIG06
    _add_rect(s4, 0.50, 3.68, 6.05, 3.18, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_textbox(s4, 0.66, 3.74, 5.75, 0.24, "FIG05: Split & 5-Fold CV Stratification Integrity", font_size=10.0, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_image_fit(s4, FIGURES_DIR / "FIG05_split_and_cv_stratification.png", 0.62, 4.00, 5.81, 2.78, border=False)

    _add_rect(s4, 6.75, 3.68, 6.08, 3.18, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_textbox(s4, 6.91, 3.74, 5.75, 0.24, "FIG06: Train-Only StandardScaler Effect (Zero Test Influence)", font_size=10.0, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_image_fit(s4, FIGURES_DIR / "FIG06_train_only_scaling_effect.png", 6.87, 4.00, 5.84, 2.78, border=False)

    # =========================================================================
    # SLIDE 5: EVALUATION PROTOCOL & FORMULAS (Speaker 2: Anik · ~45s)
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    _add_chrome(
        s5, 5, "Section 04  ·  Use of Appropriate Method / Formula (Rubric: 2 Marks)",
        "Evaluation Protocol & Core Mathematical Formulas",
        "Speaker 2 · Akhtaruzzaman Anik · 45s",
        "[2:50 - 3:35 | 45 sec] Speaker 2: Akhtaruzzaman Anik\n"
        "- Present the exact mathematical foundations required by the rubric:\n"
        "  1) Train-only z-score scaling; 2) RBF Kernel & SVM decision_function margin around operating threshold 0.0 (not 0.50, since SVC gives uncalibrated margin distances).\n"
        "  3) Binary metric definitions with Malignant M=1 as positive class (Recall/Sensitivity, Precision, Specificity, F1, ROC-AUC).\n"
        "- Highlight our preregistered EVAL_PROTO_V1 selection rule (0.002 ROC-AUC tie-band favoring Recall, F1, stability) and Wilson + 2,000-resample Stratified Bootstrap 95% CIs.",
    )

    # Left Card: Preprocessing & SVM Mathematical Formulation
    _add_rect(s5, 0.50, 1.15, 6.00, 3.45, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_rect(s5, 0.50, 1.15, 6.00, 0.42, C_NAVY)
    _add_textbox(s5, 0.68, 1.20, 5.65, 0.32, "Scaling & Selected RBF-SVM Formulation", font_size=12.0, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0, margin_tb=0.0)

    f_blocks = [
        ("1. Train-Only Standardization (StandardScaler)", "z  =  (x − μ_train) / σ_train", "Condition: μ_train and σ_train computed strictly inside CV/train rows"),
        ("2. Radial Basis Function (RBF) Kernel", "K(x_i, x)  =  exp( −γ ||x_i − x||² )", "Tuned Hyperparameters: γ = 0.01, regularization penalty C = 5.0"),
        ("3. SVM Signed Decision Margin (metrics.py)", "f(x)  =  Σ α_i y_i K(x_i, x) + b", "Decision Rule: Predict Malignant (1) if f(x) ≥ 0.0, else Benign (0)"),
    ]
    fy = 1.66
    for flabel, fmath, fcond in f_blocks:
        _add_rect(s5, 0.70, fy, 5.60, 0.90, C_ROW_ALT, C_BORDER, 0.75, rounded=True)
        _add_textbox(s5, 0.84, fy + 0.05, 5.32, 0.24, flabel, font_size=9.8, bold=True, color=C_TEAL, margin_lr=0.0, margin_tb=0.0)
        _add_textbox(s5, 0.84, fy + 0.30, 5.32, 0.30, fmath, font_size=11.2, bold=True, color=C_NAVY, font_name=FONT_MONO, margin_lr=0.0, margin_tb=0.0)
        _add_textbox(s5, 0.84, fy + 0.61, 5.32, 0.24, fcond, font_size=8.6, italic=True, color=C_MUTED, margin_lr=0.0, margin_tb=0.0)
        fy += 0.97

    # Right Card: Classification Metric Formulas
    _add_rect(s5, 6.72, 1.15, 6.11, 3.45, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_rect(s5, 6.72, 1.15, 6.11, 0.42, C_TEAL)
    _add_textbox(s5, 6.90, 1.20, 5.75, 0.32, "Canonical Binary Metric Formulas (Positive Class = M / 1)", font_size=12.0, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0, margin_tb=0.0)

    metric_rows = [
        ("Accuracy", "(TP + TN) / (TP + TN + FP + FN)", "Overall correctness (113/114 test)"),
        ("Precision (M)", "TP / (TP + FP)", "Reliability of Malignant alerts"),
        ("Recall / Sensitivity", "TP / (TP + FN)", "Critical: avoids missed malignancies"),
        ("Specificity (B)", "TN / (TN + FP)", "Avoids false benign alarms"),
        ("F1-Score (M)", "2 · (P · R) / (P + R)", "Harmonic balance of P & R"),
        ("ROC-AUC", "∫ TPR(FPR⁻¹(t)) dt", "Threshold-free separation score"),
    ]
    tbl_shape = s5.shapes.add_table(len(metric_rows) + 1, 3, Inches(6.88), Inches(1.68), Inches(5.79), Inches(2.76))
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(1.52)
    tbl.columns[1].width = Inches(2.30)
    tbl.columns[2].width = Inches(1.97)
    headers = ["Metric", "Exact Formula", "Clinical Role"]
    for c, htxt in enumerate(headers):
        _format_cell(tbl.cell(0, c), htxt, font_size=9.5, bold=True, color=C_WHITE, fill=C_NAVY)
    for r, (mname, mform, mrole) in enumerate(metric_rows, start=1):
        bg = C_WHITE if r % 2 == 1 else C_ROW_ALT
        _format_cell(tbl.cell(r, 0), mname, font_size=9.0, bold=True, color=C_NAVY, fill=bg)
        _format_cell(tbl.cell(r, 1), mform, font_size=8.8, bold=True, color=C_BLUE, fill=bg, font_name=FONT_MONO)
        _format_cell(tbl.cell(r, 2), mrole, font_size=8.8, color=C_MUTED, fill=bg)

    # Bottom Strip: Preregistered EVAL_PROTO_V1 Pillars
    proto_cards = [
        ("Preregistered Tie-Band Rule (FREEZE001)", "Compare CV ROC-AUC within 0.002 band of peak -> prioritize highest Malignant Recall, F1, stability & fewest OOF errors.", C_NAVY),
        ("Finite-Sample 95% Uncertainty Intervals", "Report Wilson 95% CIs for proportions (n=114) and Stratified Bootstrap 95% CIs (B = 2,000, seed=42) across all metrics.", C_TEAL),
        ("Single-Shot Confirmatory Test Guard", "Held-out X_test remains sealed throughout S02-S06 and is scored strictly once after SHA-256 artifact freeze.", C_GREEN),
    ]
    px = 0.50
    for ptitle, pdesc, pcol in proto_cards:
        _add_rect(s5, px, 4.78, 3.98, 2.06, C_WHITE, C_BORDER, 1.0, rounded=True)
        _add_rect(s5, px, 4.78, 3.98, 0.08, pcol)
        _add_textbox(s5, px + 0.16, 4.94, 3.66, 0.42, ptitle, font_size=11.0, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
        _add_textbox(s5, px + 0.16, 5.38, 3.66, 1.32, pdesc, font_size=9.8, color=C_INK, margin_lr=0.0, margin_tb=0.0)
        px += 4.175

    # =========================================================================
    # SLIDE 6: 8-BASELINE BENCHMARK (Speaker 2: Anik · ~55s)
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    _add_chrome(
        s6, 6, "Section 05  ·  Baseline Comparison (5-Fold CV, n_train = 455)",
        "8-Classifier Baseline Benchmark Across 6 Model Families",
        "Speaker 2 · Akhtaruzzaman Anik · 55s",
        "[3:35 - 4:30 | 55 sec] Speaker 2: Akhtaruzzaman Anik\n"
        "- Walk through TAB07: All 8 baseline models ran with 0 warnings on the 455-row 5-fold CV benchmark.\n"
        "- Top performers: MLP (0.9956 AUC, 0.9647 Recall), Logistic Regression (0.9956 AUC, lowest SD 0.0041), and SVM (0.9944 AUC).\n"
        "- Point out why KNN is unsafe despite 0.9930 Specificity & 0.9871 Precision: it missed 16 Malignant cases (Recall 0.9059)!\n"
        "- Single Decision Tree suffered highest variance (0.9031 AUC ± 0.0424, 24 FN / 15 FP).\n"
        "- Hand off to Alzubair to explain Tree/Ensemble behavior and our 170-trial tuning.",
    )

    # Left Table from TAB07
    _add_rect(s6, 0.50, 1.15, 6.72, 5.70, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_textbox(s6, 0.68, 1.24, 6.40, 0.28, "TAB07: Training-Only 5-Fold CV Results (Sorted by ROC-AUC)", font_size=11.5, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)

    t6_shape = s6.shapes.add_table(len(tab07) + 1, 7, Inches(0.64), Inches(1.60), Inches(6.44), Inches(3.85))
    t6 = t6_shape.table
    col_ws6 = [1.74, 1.02, 0.68, 0.72, 0.72, 0.68, 0.88]
    for idx_c, w_val in enumerate(col_ws6):
        t6.columns[idx_c].width = Inches(w_val)
    hdrs6 = ["Model (Branch)", "ROC-AUC", "Acc", "Rec (M)", "Spec", "F1 (M)", "FN / FP"]
    for c, htxt in enumerate(hdrs6):
        _format_cell(t6.cell(0, c), htxt, font_size=8.6, bold=True, color=C_WHITE, fill=C_NAVY, align=PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT)

    short_branch = {"scaled_standard": "Scaled", "unscaled_native": "Unscaled"}
    for r, row in enumerate(tab07, start=1):
        bg = C_GREEN_BG if r <= 3 else (C_RED_BG if row["run_id"] in ("RUN002", "RUN004") else C_WHITE)
        m_txt = f"{row['model']} ({short_branch[row['preprocessing']]})"
        auc_txt = f"{float(row['cv_roc_auc_mean']):.4f} ± {float(row['cv_roc_auc_sd']):.3f}"
        fn_fp = f"{row['oof_fn']} / {row['oof_fp']}"
        vals = [
            m_txt, auc_txt,
            f"{float(row['cv_accuracy_mean']):.4f}",
            f"{float(row['cv_recall_M_mean']):.4f}",
            f"{float(row['cv_specificity_mean']):.4f}",
            f"{float(row['cv_f1_M_mean']):.4f}",
            fn_fp,
        ]
        for c, v in enumerate(vals):
            _format_cell(
                t6.cell(r, c), v, font_size=8.2, bold=(c in (0, 1) and r <= 3),
                color=C_INK, fill=bg, align=PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT,
            )

    # Bottom takeaway under table
    _add_rect(s6, 0.64, 5.58, 6.44, 1.12, C_BLUE_LIGHT, C_BORDER, 0.75, rounded=True)
    _add_rich_lines(s6, 0.78, 5.64, 6.18, 1.00, [
        ("Top 3 Scaled Margin/Neural Leaders: ", "LR (0.9956), MLP (0.9956), and SVM (0.9944) lead Recall (>=0.9529) & ROC-AUC with zero warnings."),
        ("Why High Precision Alone Fails: ", "KNN hits 0.9871 Precision & 0.9930 Specificity yet misses 16 malignant tumors (0.9059 Recall)."),
    ], font_size=9.3, lead_color=C_NAVY, space_after_pt=3.0)

    # Right Plot: FIG07
    _add_rect(s6, 7.40, 1.15, 5.43, 5.70, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_textbox(s6, 7.56, 1.24, 5.10, 0.28, "FIG07: Cross-Validated Metric Comparison", font_size=11.5, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_image_fit(s6, FIGURES_DIR / "FIG07_baseline_metric_comparison.png", 7.50, 1.62, 5.23, 3.65, border=False)
    _add_rect(s6, 7.56, 5.42, 5.11, 1.28, C_TEAL_LIGHT, C_TEAL, 0.75, rounded=True)
    _add_textbox(s6, 7.70, 5.49, 4.83, 0.24, "Tuning Shortlist Decision (Pre-S05)", font_size=10.0, bold=True, color=C_TEAL, margin_lr=0.0, margin_tb=0.0)
    _add_textbox(s6, 7.70, 5.76, 4.83, 0.86, "Selected 3 distinct model families for systematic 5-fold GridSearchCV: SVM (kernel), MLP (neural), and Random Forest (best interpretable bagging ensemble benchmark).", font_size=9.2, color=C_INK, margin_lr=0.0, margin_tb=0.0)

    # =========================================================================
    # SLIDE 7: TREE & ENSEMBLE MODELS (Speaker 3: Alzubair Ahmed · ~55s)
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    _add_chrome(
        s7, 7, "Section 06  ·  Tree & Ensemble Model Analysis",
        "Tree & Ensemble Families vs Margin/Neural Boundaries",
        "Speaker 3 · Alzubair Ahmed · 55s",
        "[4:30 - 5:25 | 55 sec] Speaker 3: Alzubair Ahmed\n"
        "- Explain why DT, RF, ET, and GB run on unscaled native units: axis-aligned threshold cuts depend only on feature rank order.\n"
        "- Single Decision Tree had 0.9031 ROC-AUC and 24 FN/15 FP due to high variance. Ensembles (RF 0.9892, ET 0.9896, GB 0.9906) drastically reduced variance.\n"
        "- In EXP002 (72 RF grid candidates), class_weight='balanced' lifted RF Recall from 0.9294 to 0.9471 and ROC-AUC to 0.9921, yet 18 OOF errors (9 FN / 9 FP) remained because orthogonal rectangular splits struggle to match smooth diagonal tumor boundaries.",
    )

    _add_rect(s7, 0.50, 1.15, 6.05, 5.70, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_rect(s7, 0.50, 1.15, 0.08, 5.70, C_NAVY)
    _add_textbox(s7, 0.72, 1.26, 5.70, 0.30, "Why Ensembles Stabilize Trees — Yet Trail Smooth Kernels", font_size=12.5, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_rich_lines(s7, 0.72, 1.66, 5.70, 2.58, [
        ("Scale Invariance: ", "DT, RF, ET, and GB evaluate single-feature inequalities (x_j <= t), making monotonic scaling unnecessary."),
        ("Single Tree Weakness (RUN004): ", "Decision Tree drops to 0.9031 ± 0.0424 ROC-AUC with 24 FN and 15 FP due to split instability."),
        ("Bagging & Boosting Gains: ", "RF (0.9892), Extra Trees (0.9896), and Gradient Boosting (0.9906) suppress variance across folds."),
        ("Axis-Aligned Limitation: ", "Diagnostic nuclei exhibit collinear diagonal combinations (r = 0.99), where smooth RBF hyperplanes separate classes better than staircase splits."),
    ], font_size=10.0, space_after_pt=5.5)

    # RF EXP002 Tuning Box inside Left Card
    _add_rect(s7, 0.72, 4.38, 5.63, 2.28, C_AMBER_BG, C_BORDER, 0.9, rounded=True)
    _add_textbox(s7, 0.88, 4.46, 5.32, 0.28, "EXP002: Random Forest Grid Tuning Summary (72 Candidates)", font_size=10.8, bold=True, color=C_AMBER, margin_lr=0.0, margin_tb=0.0)
    _add_rich_lines(s7, 0.88, 4.78, 5.32, 1.80, [
        ("Best Params: ", "n_estimators=100, max_depth=None, min_samples_leaf=1, max_features='sqrt', class_weight='balanced'."),
        ("Gains Achieved: ", "ROC-AUC 0.9892 -> 0.9921 (+0.0029); Recall 0.9294 -> 0.9471 (+0.0176)."),
        ("Why Not Selected: ", "Still produced 18 OOF errors (9 FN / 9 FP) vs SVM's 9 errors, and hit 2 grid lower bounds (100, 1)."),
    ], font_size=9.5, lead_color=C_NAVY, space_after_pt=4.0)

    # Right Card: FIG08 OOF ROC Curves
    _add_rect(s7, 6.75, 1.15, 6.08, 5.70, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_textbox(s7, 6.94, 1.24, 5.72, 0.28, "FIG08: Baseline Out-of-Fold ROC Curves Across 8 Models", font_size=11.5, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_image_fit(s7, FIGURES_DIR / "FIG08_baseline_oof_roc_curves.png", 6.95, 1.56, 5.68, 4.42, border=False)
    _add_rect(s7, 6.95, 6.06, 5.68, 0.64, C_ROW_ALT, C_BORDER, 0.75, rounded=True)
    _add_textbox(
        s7, 7.08, 6.10, 5.42, 0.56,
        "OOF ROC visually separates Decision Tree (0.9031) and KNN (0.9776) from top ensemble (~0.989) and smooth margin/neural models (>=0.993).",
        font_size=9.0, color=C_INK, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0, margin_tb=0.0,
    )

    # =========================================================================
    # SLIDE 8: TUNING (170 TRIALS) & MODEL FREEZE (Speaker 3: Alzubair · ~65s)
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    _add_chrome(
        s8, 8, "Section 07  ·  Hyperparameter Tuning & Model Freeze (FREEZE001)",
        "5-Fold Grid Tuning (170 Trials) & Artifact Freeze",
        "Speaker 3 · Alzubair Ahmed · 65s",
        "[5:25 - 6:30 | 65 sec] Speaker 3: Alzubair Ahmed\n"
        "- Present TAB09: We ran 170 total GridSearchCV candidates (850 CV fits, 0 warnings) across SVM (50), RF (72), and MLP (48).\n"
        "- Winner: MOD-SVM-TUNE-01 (kernel='rbf', C=5.0, gamma=0.01, class_weight='balanced') improved CV ROC-AUC to 0.9963, F1 to 0.9732, Accuracy to 0.9802, and cut total OOF errors to just 9 (6 FN / 3 FP).\n"
        "- Crucially, SVM had ZERO boundary hits, whereas MLP and RF both hit grid bounds.\n"
        "- Before touching X_test, we froze the serialized joblib pipeline (18,127 bytes, SHA-256 checksum) and verified 0.00e+00 reload parity on 10 probe rows.\n"
        "- Hand off to Rayan for Leakage Proofs & Held-Out Test.",
    )

    # Top Left: TAB09 table
    _add_rect(s8, 0.50, 1.15, 7.55, 2.38, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_textbox(s8, 0.68, 1.22, 7.20, 0.26, "TAB09: Before vs After Tuning (170 Trials / 850 Fits / 0 Warnings)", font_size=11.0, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    t8_shape = s8.shapes.add_table(4, 7, Inches(0.64), Inches(1.54), Inches(7.27), Inches(1.84))
    t8 = t8_shape.table
    for idx_c, wv in enumerate([1.68, 0.60, 1.24, 1.14, 0.85, 0.88, 0.88]):
        t8.columns[idx_c].width = Inches(wv)
    hdrs8 = ["Experiment / Family", "Trials", "AUC (B → T)", "Rec (B → T)", "Tuned F1", "OOF FN/FP", "Bounds"]
    for c, ht in enumerate(hdrs8):
        _format_cell(t8.cell(0, c), ht, font_size=8.4, bold=True, color=C_WHITE, fill=C_NAVY, align=PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT)
    for r, row in enumerate(tab09, start=1):
        is_win = row["exp_id"] == "EXP001"
        bg = C_GREEN_BG if is_win else C_WHITE
        b_flag = "0 Hits" if row["boundary_hits"] == "None" else "2 Hits"
        vals8 = [
            f"{row['exp_id']}: {row['model'].replace(' Classifier', '')}",
            row["n_candidates"],
            f"{float(row['baseline_roc_auc']):.4f} -> {float(row['tuned_roc_auc']):.4f}",
            f"{float(row['baseline_recall_M']):.4f} -> {float(row['tuned_recall_M']):.4f}",
            f"{float(row['tuned_f1_M']):.4f}",
            row["tuned_oof_fn_fp"].replace(" ", ""),
            b_flag,
        ]
        for c, v in enumerate(vals8):
            _format_cell(t8.cell(r, c), v, font_size=8.2, bold=is_win and c in (0, 2, 6), color=C_GREEN if is_win and c == 6 else C_INK, fill=bg, align=PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT)

    # Top Right: FREEZE001 Winner Box
    _add_rect(s8, 8.22, 1.15, 4.61, 2.38, C_GREEN_BG, C_GREEN_BD, 1.1, rounded=True)
    _add_rect(s8, 8.22, 1.15, 4.61, 0.36, C_GREEN)
    _add_textbox(s8, 8.36, 1.18, 4.33, 0.30, "SELECTED & FROZEN: MOD-SVM-TUNE-01", font_size=10.5, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0, margin_tb=0.0)
    _add_rich_lines(s8, 8.34, 1.56, 4.38, 1.90, [
        ("Params: ", "kernel='rbf', C=5.0, gamma=0.01, class_weight='balanced' (0 bounds)."),
        ("CV Peak: ", "0.9963 ROC-AUC, 0.9802 Acc, 0.9732 F1, 6 FN / 3 FP (tie-band >= 0.9943)."),
        ("SHA-256 Lock: ", "18,127 B joblib (230A42D4...CFB4AC); reload parity = 0.00e+00."),
    ], font_size=9.2, lead_color=C_NAVY, space_after_pt=3.5)

    # Bottom Wide: FIG10 Tuning Before vs After
    _add_rect(s8, 0.50, 3.66, 12.33, 3.22, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_textbox(s8, 0.68, 3.72, 11.95, 0.24, "FIG10: Before vs After Grid Tuning Across SVM (EXP001), Random Forest (EXP002) & MLP (EXP003)", font_size=10.5, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_image_fit(s8, FIGURES_DIR / "FIG10_tuning_before_after.png", 0.65, 3.98, 12.03, 2.84, border=False)

    # =========================================================================
    # SLIDE 9: LEAKAGE PROOFS & FINAL HELD-OUT TEST (Speaker 4: Rayan · ~80s)
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    _add_chrome(
        s9, 9, "Section 08  ·  Findings / Solution (Rubric: 1 Mark)",
        "Zero-Leakage Audit & Held-Out Test Evaluation (n = 114)",
        "Speaker 4 · Rayan Ahmed · 80s",
        "[6:30 - 7:50 | 80 sec] Speaker 4: Rayan Ahmed\n"
        "- First, prove zero leakage from s03_leakage_audit_report.json: scaler fit diff vs train rows is 0.0, and mutating X_test by 1e9 yields 0.0 mean/scale delta.\n"
        "- Present our single-shot held-out evaluation (n_test = 114: 72 B, 42 M): 113/114 correct -> Accuracy 99.12%, Malignant Precision 100% (41/41), Recall 97.62% (41/42), Specificity 100% (72/72), F1 98.80%, and ROC-AUC 0.9967.\n"
        "- Highlight our 95% Wilson & 2,000-resample Stratified Bootstrap confidence intervals and note that Delta ROC-AUC (Test - CV) is only +0.0004, confirming tight generalization.\n"
        "- Transition to Slide 10 to inspect the single False Negative case.",
    )

    # Top KPI Strip (6 badges)
    kpis9 = [
        ("99.12%", "Accuracy (113/114)", C_NAVY),
        ("100.0%", "Precision (41/41)", C_GREEN),
        ("97.62%", "Recall (41/42)", C_TEAL),
        ("100.0%", "Specificity (72/72)", C_GREEN),
        ("98.80%", "F1-Score (M)", C_NAVY),
        ("0.9967", "ROC-AUC (Margin)", C_BLUE),
    ]
    kx = 0.50
    kw = 1.94
    for kval, klbl, kcol in kpis9:
        _add_rect(s9, kx, 1.12, kw, 0.84, C_WHITE, C_BORDER, 0.9, rounded=True)
        _add_rect(s9, kx, 1.12, kw, 0.06, kcol)
        _add_textbox(s9, kx + 0.06, 1.22, kw - 0.12, 0.36, kval, font_size=17.5, bold=True, color=kcol, align=PP_ALIGN.CENTER, margin_lr=0.0, margin_tb=0.0)
        _add_textbox(s9, kx + 0.06, 1.60, kw - 0.12, 0.28, klbl, font_size=8.6, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER, margin_lr=0.0, margin_tb=0.0)
        kx += kw + 0.138

    # Left Top: TAB12 Table
    _add_rect(s9, 0.50, 2.08, 6.10, 2.86, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_textbox(s9, 0.66, 2.14, 5.80, 0.24, "TAB12: Final Test Metrics, 95% CIs & Generalization Gap", font_size=10.5, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    t9_shape = s9.shapes.add_table(7, 6, Inches(0.62), Inches(2.42), Inches(5.86), Inches(2.40))
    t9 = t9_shape.table
    for ic, wv in enumerate([1.46, 0.96, 0.72, 1.00, 1.00, 0.72]):
        t9.columns[ic].width = Inches(wv)
    for c, ht in enumerate(["Metric", "5-Fold CV", "Test", "Wilson 95% CI", "Boot 95% CI", "Delta"]):
        _format_cell(t9.cell(0, c), ht, font_size=8.0, bold=True, color=C_WHITE, fill=C_NAVY, align=PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT)

    short_m = {
        "Accuracy": "Accuracy",
        "Malignant Precision": "Precision (M)",
        "Malignant Recall / Sensitivity": "Recall (M)",
        "Specificity (Benign Recall)": "Specificity",
        "Malignant F1-Score": "F1-Score (M)",
        "ROC-AUC (Continuous Margin)": "ROC-AUC",
    }
    for r, row in enumerate(tab12, start=1):
        bg = C_WHITE if r % 2 == 1 else C_ROW_ALT
        w_ci = "—" if row["wilson_95ci"].startswith("N/A") else row["wilson_95ci"]
        delta_val = float(row["delta_test_minus_cv"])
        vals9 = [
            short_m.get(row["metric"], row["metric"]),
            row["train_5fold_cv"],
            f"{float(row['final_test_value']):.4f}",
            w_ci,
            row["bootstrap_95ci"],
            f"+{delta_val:.4f}" if delta_val >= 0 else f"{delta_val:.4f}",
        ]
        for c, v in enumerate(vals9):
            _format_cell(t9.cell(r, c), v, font_size=7.6, bold=(c == 2), color=C_GREEN if c == 5 else C_INK, fill=bg, align=PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT)

    # Left Bottom: 4-Point Leakage Audit Proof Card
    p3 = leakage_json["leakage_invariants"]["proof_3_test_perturbation_invariance"]
    p2 = leakage_json["leakage_invariants"]["proof_2_train_only_scaler_fit"]
    _add_rect(s9, 0.50, 5.06, 6.10, 1.82, C_GREEN_BG, C_GREEN_BD, 1.0, rounded=True)
    _add_textbox(s9, 0.68, 5.14, 5.75, 0.26, "Verified Zero-Leakage & Reproducibility Proofs (S03 & S07)", font_size=10.8, bold=True, color=C_GREEN, margin_lr=0.0, margin_tb=0.0)
    _add_rich_lines(s9, 0.68, 5.42, 5.75, 1.38, [
        ("Test Perturbation Invariance: ", f"Mutating X_test to 1e9 yields mean_delta = {p3['mean_delta']} & scale_delta = {p3['scale_delta']}."),
        ("Train-Only Fit Audit: ", f"Scaler max diff vs X_train = {p2['max_mean_diff_vs_X_train']} (vs full data: {p2['max_mean_diff_vs_full_dataset']})."),
        ("Notebook Bit-Exact Parity: ", "Sorted train_idx prevents LibSVM SMO 8.96e-4 drift -> 0.00e+00 parity."),
        ("Single Confirmatory Run: ", "model_modified_after_test = false; threshold_modified_after_test = false."),
    ], font_size=9.1, lead_color=C_NAVY, space_after_pt=3.0)

    # Right Column: FIG13 + FIG14 stacked
    _add_rect(s9, 6.76, 2.08, 6.07, 4.80, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_textbox(s9, 6.92, 2.14, 5.75, 0.22, "FIG13: Held-Out Confusion Matrix (TP=41, TN=72, FP=0, FN=1) & ROC", font_size=9.5, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_image_fit(s9, FIGURES_DIR / "FIG13_final_test_confusion_and_roc.png", 6.86, 2.38, 5.87, 2.04, border=False)
    _add_textbox(s9, 6.92, 4.46, 5.75, 0.22, "FIG14: 5-Fold CV vs Held-Out Test Stability (Delta AUC = +0.0004)", font_size=9.5, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_image_fit(s9, FIGURES_DIR / "FIG14_cv_vs_final_test_comparison.png", 7.12, 4.70, 5.35, 2.12, border=False)

    # =========================================================================
    # SLIDE 10: SINGLE ERROR ANALYSIS & MARGIN TRADEOFF (Speaker 4 · ~70s)
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    _add_chrome(
        s10, 10, "Section 09  ·  Post-Freeze Error & Margin Audit",
        "Single Held-Out Error Case Analysis & Threshold Tradeoff",
        "Speaker 4 · Rayan Ahmed · 70s",
        "[7:50 - 9:00 | 70 sec] Speaker 4: Rayan Ahmed\n"
        "- Out of 114 test samples, only 1 case failed (test_pos=12, False Negative: true M predicted B).\n"
        "- Inspect its signed decision margin: -1.015967 (while Malignant median was +1.9100 and Benign ranged from -4.0049 to -0.1782).\n"
        "- Why? Perturbation drivers (TAB13) show benign-like texture_worst (-0.453), texture_mean (-0.219), and symmetry_worst (-0.164).\n"
        "- Point to Panel A: lowering the threshold past -1.016 to recover this single FN would flip 10 Benign cases into False Positives (13.89% FPR) — proving why freezing 0.0 protects specificity.\n"
        "- Hand off to Nafis for XAI & App Demo.",
    )

    # Top Left: Single Error Case Card (TAB13)
    err0 = tab13[0]
    _add_rect(s10, 0.50, 1.15, 5.95, 2.65, C_RED_BG, C_RED_BD, 1.0, rounded=True)
    _add_rect(s10, 0.50, 1.15, 0.08, 2.65, C_RED)
    _add_textbox(s10, 0.72, 1.24, 5.60, 0.28, f"Single Error Inspection: test_pos = {err0['test_pos']} (False Negative)", font_size=12.0, bold=True, color=C_RED, margin_lr=0.0, margin_tb=0.0)
    _add_rich_lines(s10, 0.72, 1.56, 5.60, 2.16, [
        ("Prediction Outcome: ", "True Malignant (M = 1), Predicted Benign (B = 0) -> only 1 miss out of 42 M."),
        ("Signed Margin Score: ", f"{err0['decision_margin']}  (1.0160 units below hyperplane cutoff 0.0)."),
        ("Class Margin Context: ", "Benign spanned [-4.005, -0.178] (med -2.150); Malignant [-1.016, +5.056] (med +1.910)."),
        ("Top 3 Drivers (TAB13): ", "texture_worst (-0.453), texture_mean (-0.219), symmetry_worst (-0.164)."),
    ], font_size=9.9, lead_color=C_NAVY, space_after_pt=4.5)

    # Top Right: Threshold Sensitivity & Why No Post-Hoc Tuning
    _add_rect(s10, 6.63, 1.15, 6.20, 2.65, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_rect(s10, 6.63, 1.15, 0.08, 2.65, C_TEAL)
    _add_textbox(s10, 6.85, 1.24, 5.85, 0.28, "Why We Retained the Frozen 0.0 Threshold (No Post-Test Tweaks)", font_size=11.8, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_rich_lines(s10, 6.85, 1.56, 5.85, 2.16, [
        ("10-Benign Overlap Penalty: ", "Lowering cutoff below -1.016 captures test_pos=12 (100% Recall) but creates 10 False Positives out of 72 Benign cases (13.89% FPR)."),
        ("Methodological Integrity: ", "Adjusting operating cutoffs after inspecting X_test would invalidate confirmatory generalizability (EVAL_PROTO_V1)."),
        ("Atypical Morphology: ", "Low-texture malignant lesions overlap benign distributions, highlighting the need for calibrated probability risk bands in clinical studies."),
    ], font_size=9.8, lead_color=C_TEAL, space_after_pt=4.5)

    # Bottom Wide Custom Plot
    _add_rect(s10, 0.50, 3.92, 12.33, 2.98, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_image_fit(s10, slide10_fig, 0.62, 3.96, 12.09, 2.90, border=False)

    # =========================================================================
    # SLIDE 11: EXPLAINABLE AI — SHAP & PERMUTATION (Speaker 5: Nafis · ~65s)
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    _add_chrome(
        s11, 11, "Section 10  ·  Explainable AI (Training-Only SHAP & Permutation)",
        "Global SHAP, Permutation Importance & Collinearity Insights",
        "Speaker 5 · Nafis Sadiq · 65s",
        "[9:00 - 10:05 | 65 sec] Speaker 5: Nafis Sadiq\n"
        "- Present XAI001 computed strictly on training data (50 bg rows, 120 stratified rows, local additivity error <= 1.78e-15).\n"
        "- Both SHAP and 20-repeat ROC-AUC Permutation Importance rank texture_worst #1 (|SHAP| = 0.3138).\n"
        "- Explain the crucial collinearity effect: radius_worst, perimeter_worst, and area_worst share r = 0.98-0.994; shuffling one column leaves signal in the others, suppressing permutation drop, whereas SHAP accurately recovers ~0.19 impact.\n"
        "- Distinguish offline SHAP from our fast 32-row live app perturbation (StandardScaler.mean_ only — zero raw training rows shipped).",
    )

    # Left Column: Insights + Top Features Mini Table
    _add_rect(s11, 0.50, 1.15, 4.95, 5.72, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_rect(s11, 0.50, 1.15, 0.08, 5.72, C_TEAL)
    _add_textbox(s11, 0.72, 1.24, 4.60, 0.28, "XAI001 Top Predictors & Insights (Train-Only)", font_size=11.8, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)

    # Mini Top-6 Table from XAI001_report.json
    top6 = xai_json["top_10_global_shap"][:6]
    t11_shape = s11.shapes.add_table(7, 3, Inches(0.70), Inches(1.60), Inches(4.58), Inches(2.15))
    t11 = t11_shape.table
    t11.columns[0].width = Inches(2.08)
    t11.columns[1].width = Inches(1.22)
    t11.columns[2].width = Inches(1.28)
    for c, ht in enumerate(["Top Feature (SHAP)", "Mean |SHAP|", "Perm Drop"]):
        _format_cell(t11.cell(0, c), ht, font_size=8.3, bold=True, color=C_WHITE, fill=C_NAVY, align=PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT)
    for r, item in enumerate(top6, start=1):
        bg = C_TEAL_LIGHT if r == 1 else (C_WHITE if r % 2 == 0 else C_ROW_ALT)
        _format_cell(t11.cell(r, 0), f"{r}. {item['feature']}", font_size=8.1, bold=(r == 1), color=C_NAVY, fill=bg)
        _format_cell(t11.cell(r, 1), f"{item['mean_abs_shap']:.4f}", font_size=8.1, bold=(r == 1), color=C_TEAL if r == 1 else C_INK, fill=bg, align=PP_ALIGN.CENTER)
        _format_cell(t11.cell(r, 2), f"{item['perm_importance_mean']:.4f}", font_size=8.1, color=C_INK, fill=bg, align=PP_ALIGN.CENTER)

    _add_rich_lines(s11, 0.70, 3.92, 4.60, 2.86, [
        ("Additivity Verified: ", f"Base = {xai_json['shap_base_value']:.4f}; local SHAP reconstruction error <= 1.78e-15."),
        ("Collinearity Compensation: ", "r = 0.98-0.994 across radius/perimeter/area_worst lowers single-column permutation drop while SHAP preserves coalition credit."),
        ("OOF Local Transparency: ", "Correctly separates Canonical B (-2.0011), Canonical M (+2.3735) & diagnoses train OOF FP (+0.0291)."),
        ("Offline vs App Runtime: ", "Live app runs 32-row perturbation via frozen scaler means (no raw X_train in RAM)."),
    ], font_size=9.2, space_after_pt=4.0)

    # Right Column: FIG11 + FIG12
    _add_rect(s11, 5.62, 1.15, 7.21, 2.82, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_textbox(s11, 5.78, 1.20, 6.85, 0.22, "FIG11: Global Permutation Importance vs Mean |SHAP| (n = 120 Train Rows)", font_size=9.8, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_image_fit(s11, FIGURES_DIR / "FIG11_global_xai_importance.png", 5.76, 1.44, 6.93, 2.48, border=False)

    _add_rect(s11, 5.62, 4.08, 7.21, 2.79, C_WHITE, C_BORDER, 1.0, rounded=True)
    _add_textbox(s11, 5.78, 4.13, 6.85, 0.22, "FIG12: Local SHAP Attribution (Canonical Benign, Canonical Malignant & Borderline FP)", font_size=9.8, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
    _add_image_fit(s11, FIGURES_DIR / "FIG12_local_shap_cases.png", 5.76, 4.37, 6.93, 2.45, border=False)

    # =========================================================================
    # SLIDE 12: DEPLOYED APPLICATION & LIVE DEMO (Speaker 5: Nafis · ~65s)
    # =========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    _add_chrome(
        s12, 12, "Section 11  ·  Production Prototype & App Verification",
        "BreastWise AI Streamlit App (Fail-Closed & Live Demo)",
        "Speaker 5 · Nafis Sadiq · 65s",
        "[10:05 - 11:10 | 65 sec] Speaker 5: Nafis Sadiq\n"
        "- Briefly describe our safety engineering in predictor.py & app.py (verified by 14/14 app readiness checks and 13/13 app unit tests).\n"
        "- Startup verifies the frozen SHA-256 hash (fail-closed ArtifactIntegrityError if altered); strict input validation blocks bad schemas, >2 MiB or >500-row batches, and flags <0 / >6 SD advisories.\n"
        "- Switch to the live browser tab at https://breastwise-ai.streamlit.app/ (30-40 sec demo): load a TAB03 synthetic profile on Predict, run inference, show the margin gauge & perturbation drivers on Result, and return for Slide 13.",
    )

    # Top Feature / Guardrail Banner
    _add_rect(s12, 0.50, 1.10, 12.33, 0.88, C_NAVY, None, 0.0, rounded=True)
    guards = [
        ("Fail-Closed SHA-256", "Halts on tampered artifact"),
        ("Strict 30-Col Guards", "Blocks NaN, <=2 MiB, <=500 rows"),
        ("Range Advisories", "Flags < 0 or > 6 SD inputs"),
        ("Demo Profiles", "SYNTHETIC_DEMO_PROFILES (TAB03)"),
        ("14/14 Checks PASS", "Live at breastwise-ai.streamlit.app"),
    ]
    gx = 0.65
    for gt, gd in guards:
        _add_rect(s12, gx, 1.19, 2.28, 0.70, C_NAVY_MID, C_TEAL, 0.75, rounded=True)
        _add_textbox(s12, gx + 0.08, 1.24, 2.12, 0.24, gt, font_size=9.5, bold=True, color=RGBColor(0x5E, 0xEA, 0xD4), align=PP_ALIGN.CENTER, margin_lr=0.0, margin_tb=0.0)
        _add_textbox(s12, gx + 0.08, 1.50, 2.12, 0.34, gd, font_size=8.4, color=C_WHITE, align=PP_ALIGN.CENTER, margin_lr=0.0, margin_tb=0.0)
        gx += 2.435

    # 2x2 Grid of App Screenshots (APP01..APP04) with crisp side caption + large flush-right screenshot
    shots = [
        (
            0.50, 2.10, "View 1: Overview & Scope",
            [("Hero Summary: ", "Shows MOD-SVM-TUNE-01 CV AUC 0.9963 & Held-out Test metrics."), ("Safety Banner: ", "Displays mandatory non-clinical educational notice.")],
            APP_SHOTS_DIR / "APP01_overview_light.png",
        ),
        (
            6.75, 2.10, "View 2: Predict Workbench",
            [("Demo Profiles: ", "1-click TAB03 median benign, malignant & midpoint inputs."), ("Strict Guards: ", "Manual 30-col sliders or <=2 MiB / <=500-row CSV.")],
            APP_SHOTS_DIR / "APP02_predict_form.png",
        ),
        (
            0.50, 4.54, "View 3: Result Margin Gauge",
            [("Signed Margin: ", "Plots decision_function distance relative to 0.0 cutoff."), ("Range Check: ", "Flags <0 or >6 SD out-of-distribution inputs.")],
            APP_SHOTS_DIR / "APP03_result_gauge.png",
        ),
        (
            6.75, 4.54, "View 4: Live Perturbation XAI",
            [("Fast Perturbation: ", "32-row sensitivity using frozen scaler means only."), ("Zero Raw Train: ", "Explains local drivers without exposing X_train.")],
            APP_SHOTS_DIR / "APP04_result_perturbation.png",
        ),
    ]
    for sx_pos, sy_pos, stitle, sbulls, spath in shots:
        _add_rect(s12, sx_pos, sy_pos, 6.08, 2.34, C_WHITE, C_BORDER, 1.0, rounded=True)
        _add_rect(s12, sx_pos, sy_pos, 0.07, 2.34, C_TEAL)
        _add_textbox(s12, sx_pos + 0.16, sy_pos + 0.12, 2.22, 0.42, stitle, font_size=10.2, bold=True, color=C_NAVY, margin_lr=0.0, margin_tb=0.0)
        _add_rich_lines(s12, sx_pos + 0.14, sy_pos + 0.56, 2.24, 1.66, sbulls, font_size=8.6, lead_color=C_TEAL, space_after_pt=4.0)
        _add_image_fit(s12, spath, sx_pos + 2.42, sy_pos + 0.08, 3.56, 2.18, border=True)

    # =========================================================================
    # SLIDE 13: CONCLUSION, LIMITATIONS & Q&A (Speaker 5: Nafis · ~20s)
    # =========================================================================
    s13 = prs.slides.add_slide(blank_layout)
    _add_chrome(
        s13, 13, "Section 12  ·  Summary, Limitations & Future Roadmap",
        "Key Takeaways, Honest Limitations & Live Links",
        "Speaker 5 · Nafis Sadiq · 20s",
        "[11:10 - 11:30 | 20 sec] Speaker 5: Nafis Sadiq (Closing)\n"
        "- Recap: Verified end-to-end pipeline achieving 99.12% Test Accuracy, 0.9967 ROC-AUC, and 0 False Positives with full SHA-256 integrity.\n"
        "- Acknowledge limitations: historical n=569 single-cohort dataset and uncalibrated margin outputs.\n"
        "- Close cleanly and invite Sir for questions!",
    )

    cols13 = [
        (
            "1. Key Engineering Achievements",
            C_GREEN,
            C_GREEN_BG,
            C_GREEN_BD,
            [
                ("Zero Data Leakage: ", "Train-only scaling, contract validation, and 0.00e+00 parity."),
                ("Strong Held-Out Results: ", "99.12% Accuracy, 100% Specificity (0 FP), 97.62% Recall, 0.9967 AUC."),
                ("Verified Engineering: ", "5 executed Kaggle notebooks, 35 unit tests + 14 app checks passing."),
            ],
        ),
        (
            "2. Honest Scope Limitations",
            C_AMBER,
            C_AMBER_BG,
            C_BORDER,
            [
                ("Historical Small Cohort: ", "569 samples from a single 1990s clinic; needs multi-center diversity."),
                ("Uncalibrated Margins: ", "RBF decision_function measures distance, not calibrated probabilities."),
                ("Edge Overlap: ", "Low-texture atypical malignant cases (test_pos=12) can mimic benign norms."),
            ],
        ),
        (
            "3. Future Research Roadmap",
            C_TEAL,
            C_TEAL_LIGHT,
            C_TEAL,
            [
                ("External Validation: ", "Benchmark frozen pipeline across independent hospital cohorts."),
                ("Probability Calibration: ", "Apply Platt Scaling or Isotonic Regression on CV OOF predictions."),
                ("Clinician-in-the-Loop: ", "Prospective human-factors trials prior to any clinical translation."),
            ],
        ),
    ]
    cx = 0.50
    for ctitle, hcol, cfill, cbd, citems in cols13:
        _add_rect(s13, cx, 1.18, 3.96, 3.04, cfill, cbd, 1.0, rounded=True)
        _add_rect(s13, cx, 1.18, 3.96, 0.42, hcol)
        _add_textbox(s13, cx + 0.14, 1.22, 3.68, 0.34, ctitle, font_size=11.4, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0, margin_tb=0.0)
        _add_rich_lines(s13, cx + 0.12, 1.70, 3.72, 2.40, citems, font_size=10.2, lead_color=C_NAVY, space_after_pt=7.0)
        cx += 4.185

    # Bottom Dark Navy Closing & Links Panel
    _add_rect(s13, 0.50, 4.42, 12.33, 2.46, C_NAVY, None, 0.0, rounded=True)
    _add_rect(s13, 0.50, 4.42, 12.33, 0.07, C_TEAL)
    _add_textbox(s13, 0.80, 4.62, 11.73, 0.48, "Thank You!  We Welcome Your Questions.", font_size=24.0, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, margin_lr=0.0, margin_tb=0.0)
    _add_textbox(
        s13, 0.80, 5.14, 11.73, 0.34,
        "Group 05  ·  Section 65_G  ·  CSE431: Machine Learning  ·  Daffodil International University",
        font_size=11.0, color=RGBColor(0xCB, 0xD5, 0xE1), align=PP_ALIGN.CENTER, margin_lr=0.0, margin_tb=0.0,
    )

    links13 = [
        ("Live App", "https://breastwise-ai.streamlit.app/"),
        ("GitHub Repository", "github.com/akhtaruzzamananik/\nMachine-Learning-Project"),
        ("Final Report PDF", "33-Page DIU IEEE Report + Appendix Checksums"),
    ]
    lx = 0.82
    for lt, lv in links13:
        _add_rect(s13, lx, 5.66, 3.74, 0.98, C_NAVY_MID, C_TEAL, 0.85, rounded=True)
        _add_textbox(s13, lx + 0.12, 5.73, 3.50, 0.24, lt.upper(), font_size=8.5, bold=True, color=RGBColor(0x5E, 0xEA, 0xD4), align=PP_ALIGN.CENTER, margin_lr=0.0, margin_tb=0.0)
        _add_textbox(s13, lx + 0.12, 6.00, 3.50, 0.56, lv, font_size=9.4, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin_lr=0.0, margin_tb=0.0)
        lx += 3.97

    prs.save(str(PPTX_PATH))
    return PPTX_PATH


if __name__ == "__main__":
    out = build_presentation()
    print(f"Saved presentation: {out}")
