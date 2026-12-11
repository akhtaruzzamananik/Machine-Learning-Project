"""Generate the CSE431 Machine Learning Final Project Report PDF for BreastWise AI (Group 05).

Design and structure:
- Page 1: Exact overlay onto DIU's official '2. Assignment Top Sheet, Rubric-wise.pdf'
  (preserving the vector DIU crest, watermark, borders, and rubric evaluation table).
- Pages 2..N: Academic DIU CSE layout modeled after 'DIU_FYDP_Phase1_Overleaf_Ready__2_.pdf'
  with Times serif typography, DIU navy (#0B3D6B) chapter headings and rules, running
  headers/footers, verified two-pass Contents, List of Figures, List of Tables, List of
  Abbreviations, booktabs tables read directly from verified project artifacts, embedded
  high-DPI figures (FIG01 through FIG14), IEEE references, and Appendix A checksums.
- All prose follows blader/humanizer v4.0.0 rules (zero em/en dashes in prose, zero
  curly quotes, zero stock AI words, zero bold-colon list spam, direct academic voice).

Output:
    reports/final_report/BreastWise_CSE431_Final_Report_Group05.pdf
    (Local deliverable; not staged or pushed to Git until course PDF rules are confirmed.)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

REPO_ROOT = Path(__file__).resolve().parents[2]
TOP_SHEET_PDF = REPO_ROOT / "2. Assignment Top Sheet, Rubric-wise.pdf"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
APP_SHOTS_DIR = REPO_ROOT / "reports" / "app_screenshots"
TABLES_DIR = REPO_ROOT / "reports" / "tables"
EVAL_JSON_PATH = REPO_ROOT / "reports" / "evaluation" / "EVAL_FINAL_TEST_S07.json"
APP_MATRIX_PATH = REPO_ROOT / "reports" / "app_tests" / "app_test_matrix.csv"
MANIFEST_PATH = REPO_ROOT / "models" / "frozen" / "freeze_manifest.json"
OUT_DIR = REPO_ROOT / "reports" / "final_report"
BODY_PDF_PATH = OUT_DIR / "_body_tmp.pdf"
FINAL_PDF_PATH = OUT_DIR / "BreastWise_CSE431_Final_Report_Group05.pdf"

# Exact A4 page dimensions matching DIU reference PDFs (595.44 x 841.68 pt)
PAGE_W, PAGE_H = 595.44, 841.68
MARGIN_L = 56.0
MARGIN_R = 56.0
MARGIN_T = 62.0
MARGIN_B = 56.0
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R

# Strict classic monochrome black-and-white academic palette (zero blue/yellow tints)
INK_BLACK = colors.black
TEXT_DARK = colors.black
TEXT_MUTED = colors.HexColor("#333333")
BORDER_BLACK = colors.black
HEADER_BG = colors.HexColor("#F2F2F2")
CODE_BG = colors.HexColor("#F7F7F7")

TEAM_MEMBERS = [
    ("1", "232-15-226", "Al-Javin Nishu", "Scope, Dataset Audit, Report Integration"),
    ("2", "232-15-252", "Akhtaruzzaman Anik", "Team Lead, Preprocessing, Pipelines, Modeling, App & Test Verification"),
    ("3", "232-15-591", "Alzubair Ahmed", "Tree & Ensemble Models, Tuning Review"),
    ("4", "232-15-847", "Rayan Ahmed", "Evaluation Metrics, Leakage Audit, Final Test Review"),
    ("5", "232-15-895", "Nafis Sadiq", "MLP, Explainability (XAI), Application & Presentation"),
]


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _sanitize_ascii_prose(text: str) -> str:
    """Enforce straight quotes and no prose em/en dashes when loading external CSV strings."""
    return (
        text.replace("\u2014", ", ")
        .replace("\u2013", " to ")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )


class BreastWiseReportDoc(BaseDocTemplate):
    """Two-pass Platypus document capturing exact TOC, Figure, and Table page numbers (+1 for Cover)."""

    def __init__(self, filename: str, **kwargs: Any) -> None:
        super().__init__(filename, pagesize=(PAGE_W, PAGE_H), **kwargs)
        self.figure_pages: dict[str, int] = {}
        self.table_pages: dict[str, int] = {}

        frame = Frame(
            MARGIN_L,
            MARGIN_B,
            CONTENT_W,
            PAGE_H - MARGIN_T - MARGIN_B,
            id="main_frame",
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        )
        self.addPageTemplates(
            [
                PageTemplate(
                    id="body",
                    frames=[frame],
                    onPage=self._draw_header_footer,
                )
            ]
        )

    def _draw_header_footer(self, canvas: Any, doc: Any) -> None:
        # Final PDF page number = body page + 1 (because Page 1 is the official DIU Top Sheet)
        actual_page = doc.page + 1
        canvas.saveState()

        # Header
        canvas.setFont("Times-Roman", 8.5)
        canvas.setFillColor(TEXT_MUTED)
        canvas.drawString(
            MARGIN_L,
            PAGE_H - 38,
            "CSE431 Machine Learning Project Report: BreastWise AI (Section 65_G, Group 05)",
        )
        canvas.setStrokeColor(INK_BLACK)
        canvas.setLineWidth(0.45)
        canvas.line(MARGIN_L, PAGE_H - 43, PAGE_W - MARGIN_R, PAGE_H - 43)

        # Footer (matches DIU_FYDP_Phase1_Overleaf_Ready__2_.pdf)
        canvas.setStrokeColor(INK_BLACK)
        canvas.setLineWidth(0.45)
        canvas.line(MARGIN_L, 42, PAGE_W - MARGIN_R, 42)
        canvas.setFont("Times-Roman", 8.2)
        canvas.setFillColor(TEXT_MUTED)
        canvas.drawString(
            MARGIN_L,
            30,
            "\u00a9 Copyright 2026 Department of Computer Science and Engineering, Daffodil International University",
        )
        canvas.setFont("Times-Bold", 8.8)
        canvas.setFillColor(INK_BLACK)
        canvas.drawRightString(PAGE_W - MARGIN_R, 30, str(actual_page))
        canvas.restoreState()

    def afterFlowable(self, flowable: Any) -> None:
        actual_page = self.page + 1
        if isinstance(flowable, Paragraph):
            style_name = flowable.style.name
            raw_text = flowable.getPlainText().strip()
            if style_name == "ChapterHeading":
                self.notify("TOCEntry", (0, raw_text, actual_page))
            elif style_name == "SectionHeading":
                self.notify("TOCEntry", (1, raw_text, actual_page))
            elif style_name == "SubSectionHeading":
                self.notify("TOCEntry", (2, raw_text, actual_page))
            elif style_name == "FrontHeading" and raw_text in (
                "List of Figures",
                "List of Tables",
                "List of Abbreviations",
            ):
                self.notify("TOCEntry", (0, raw_text, actual_page))
            elif style_name == "FigureCaption":
                self.figure_pages[raw_text] = actual_page
            elif style_name == "TableCaption":
                self.table_pages[raw_text] = actual_page


def _href(url: str, label: str | None = None) -> str:
    txt = label or url
    return f'<font color="#0563C1"><link href="{url}"><u>{txt}</u></link></font>'


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    s: dict[str, ParagraphStyle] = {}

    s["FrontHeading"] = ParagraphStyle(
        "FrontHeading",
        parent=base["Heading1"],
        fontName="Times-Bold",
        fontSize=14.0,
        leading=18.0,
        textColor=INK_BLACK,
        spaceBefore=6,
        spaceAfter=10,
        keepWithNext=True,
    )
    s["ChapterHeading"] = ParagraphStyle(
        "ChapterHeading",
        parent=base["Heading1"],
        fontName="Times-Bold",
        fontSize=13.8,
        leading=18.0,
        textColor=INK_BLACK,
        spaceBefore=14,
        spaceAfter=8,
        keepWithNext=True,
    )
    s["SectionHeading"] = ParagraphStyle(
        "SectionHeading",
        parent=base["Heading2"],
        fontName="Times-Bold",
        fontSize=11.4,
        leading=15.2,
        textColor=INK_BLACK,
        spaceBefore=11,
        spaceAfter=5,
        keepWithNext=True,
    )
    s["SubSectionHeading"] = ParagraphStyle(
        "SubSectionHeading",
        parent=base["Heading3"],
        fontName="Times-Bold",
        fontSize=10.3,
        leading=14.0,
        textColor=INK_BLACK,
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True,
    )
    s["Body"] = ParagraphStyle(
        "Body",
        parent=base["Normal"],
        fontName="Times-Roman",
        fontSize=10.0,
        leading=14.0,
        textColor=TEXT_DARK,
        alignment=TA_JUSTIFY,
        spaceBefore=0,
        spaceAfter=6.5,
    )
    s["BodyLeft"] = ParagraphStyle(
        "BodyLeft",
        parent=s["Body"],
        alignment=TA_LEFT,
    )
    s["Bullet"] = ParagraphStyle(
        "Bullet",
        parent=s["Body"],
        leftIndent=14,
        firstLineIndent=-9,
        spaceAfter=4.0,
    )
    s["Callout"] = ParagraphStyle(
        "Callout",
        parent=s["Body"],
        fontName="Times-Roman",
        fontSize=9.4,
        leading=13.2,
        textColor=TEXT_DARK,
        spaceAfter=0,
    )
    s["TableCaption"] = ParagraphStyle(
        "TableCaption",
        parent=base["Normal"],
        fontName="Times-Roman",
        fontSize=9.2,
        leading=12.6,
        textColor=TEXT_DARK,
        alignment=TA_LEFT,
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True,
    )
    s["FigureCaption"] = ParagraphStyle(
        "FigureCaption",
        parent=base["Normal"],
        fontName="Times-Roman",
        fontSize=9.0,
        leading=12.2,
        textColor=TEXT_DARK,
        alignment=TA_LEFT,
        spaceBefore=4,
        spaceAfter=9,
    )
    s["Footnote"] = ParagraphStyle(
        "Footnote",
        parent=base["Normal"],
        fontName="Times-Italic",
        fontSize=8.3,
        leading=11.0,
        textColor=TEXT_MUTED,
        spaceBefore=2,
        spaceAfter=7,
    )
    s["TblHeader"] = ParagraphStyle(
        "TblHeader",
        parent=base["Normal"],
        fontName="Times-Bold",
        fontSize=8.2,
        leading=10.2,
        textColor=TEXT_DARK,
        alignment=TA_LEFT,
    )
    s["TblHeaderC"] = ParagraphStyle("TblHeaderC", parent=s["TblHeader"], alignment=TA_CENTER)
    s["TblHeaderR"] = ParagraphStyle("TblHeaderR", parent=s["TblHeader"], alignment=TA_RIGHT)
    s["TblCell"] = ParagraphStyle(
        "TblCell",
        parent=base["Normal"],
        fontName="Times-Roman",
        fontSize=8.0,
        leading=10.2,
        textColor=TEXT_DARK,
        alignment=TA_LEFT,
    )
    s["TblCellC"] = ParagraphStyle("TblCellC", parent=s["TblCell"], alignment=TA_CENTER)
    s["TblCellR"] = ParagraphStyle("TblCellR", parent=s["TblCell"], alignment=TA_RIGHT)
    s["TblCode"] = ParagraphStyle(
        "TblCode",
        parent=s["TblCell"],
        fontName="Courier",
        fontSize=7.4,
        leading=9.6,
    )
    s["RefNum"] = ParagraphStyle(
        "RefNum",
        parent=base["Normal"],
        fontName="Times-Roman",
        fontSize=9.6,
        leading=13.4,
        textColor=INK_BLACK,
        alignment=TA_RIGHT,
    )
    s["Ref"] = ParagraphStyle(
        "Ref",
        parent=base["Normal"],
        fontName="Times-Roman",
        fontSize=9.6,
        leading=13.4,
        textColor=INK_BLACK,
        alignment=TA_JUSTIFY,
    )
    s["CodeBlock"] = ParagraphStyle(
        "CodeBlock",
        parent=base["Normal"],
        fontName="Courier",
        fontSize=8.0,
        leading=11.0,
        textColor=TEXT_DARK,
        spaceAfter=0,
    )
    return s


def _chapter_header(title: str, styles: dict[str, ParagraphStyle], new_page: bool = False) -> list[Any]:
    items: list[Any] = []
    if new_page:
        items.append(PageBreak())
    items.append(Paragraph(title, styles["ChapterHeading"]))
    return items


def _front_header(title: str, styles: dict[str, ParagraphStyle], new_page: bool = False) -> list[Any]:
    items: list[Any] = []
    if new_page:
        items.append(PageBreak())
    items.append(Paragraph(title, styles["FrontHeading"]))
    return items


def _callout_box(text: str, styles: dict[str, ParagraphStyle], warning: bool = False) -> Table:
    tbl = Table([[Paragraph(text, styles["Callout"])]], colWidths=[CONTENT_W])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER_BLACK),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    return tbl


def _booktabs_table(
    headers: list[str],
    rows: list[list[Any]],
    col_widths: list[float],
    styles: dict[str, ParagraphStyle],
    alignments: list[str] | None = None,
    highlight_row_idx: int | None = None,
) -> Table:
    if alignments is None:
        alignments = ["L"] * len(headers)

    def _hdr_style(a: str) -> ParagraphStyle:
        return {"L": styles["TblHeader"], "C": styles["TblHeaderC"], "R": styles["TblHeaderR"]}[a]

    def _cell_style(a: str) -> ParagraphStyle:
        return {"L": styles["TblCell"], "C": styles["TblCellC"], "R": styles["TblCellR"]}[a]

    data = [[Paragraph(str(h), _hdr_style(a)) for h, a in zip(headers, alignments)]]
    for row_idx, r in enumerate(rows):
        is_bold_row = highlight_row_idx is not None and row_idx == highlight_row_idx
        row_cells = []
        for val, a in zip(r, alignments):
            if isinstance(val, Paragraph):
                row_cells.append(val)
            else:
                txt = str(val)
                if is_bold_row and "<b>" not in txt:
                    txt = f"<b>{txt}</b>"
                row_cells.append(Paragraph(txt, _cell_style(a)))
        data.append(row_cells)

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    ts: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), HEADER_BG),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
        ("BOX", (0, 0), (-1, -1), 0.85, BORDER_BLACK),
        ("GRID", (0, 0), (-1, -1), 0.50, BORDER_BLACK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.85, BORDER_BLACK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
    ]
    tbl.setStyle(TableStyle(ts))
    return tbl


def _figure_block(
    img_path: Path,
    fig_num: int,
    caption_text: str,
    styles: dict[str, ParagraphStyle],
    max_w: float = CONTENT_W,
    max_h: float = 250.0,
) -> KeepTogether:
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / float(ih)
    w = min(max_w, max_h * aspect)
    h = w / aspect
    if h > max_h:
        h = max_h
        w = h * aspect

    img = Image(str(img_path), width=w, height=h)
    img.hAlign = "CENTER"

    frame_tbl = Table([[img]], colWidths=[CONTENT_W])
    frame_tbl.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER_BLACK),
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    cap = Paragraph(f"<b>Figure {fig_num}:</b> {caption_text}", styles["FigureCaption"])
    return KeepTogether([Spacer(1, 5), frame_tbl, cap])


def _table_caption(tbl_num: int, text: str, styles: dict[str, ParagraphStyle]) -> Paragraph:
    return Paragraph(f"<b>Table {tbl_num}:</b> {text}", styles["TableCaption"])


def _build_list_entries_table(
    entries: list[tuple[str, int]],
    styles: dict[str, ParagraphStyle],
) -> Table:
    rows = []
    for cap, pno in entries:
        rows.append(
            [
                Paragraph(cap, styles["TblCell"]),
                Paragraph(f"<b>{pno}</b>", styles["TblCellR"]),
            ]
        )
    if not rows:
        rows.append([Paragraph("Populated on second pass.", styles["TblCell"]), Paragraph("", styles["TblCellR"])])
    tbl = Table(rows, colWidths=[CONTENT_W - 36, 36])
    tbl.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#BFBFBF")),
                ("TOPPADDING", (0, 0), (-1, -1), 3.0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    return tbl


def _build_story(
    styles: dict[str, ParagraphStyle],
    fig_list_cache: list[tuple[str, int]],
    tbl_list_cache: list[tuple[str, int]],
) -> list[Any]:
    eval_data = json.loads(EVAL_JSON_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    tab01 = _load_csv_rows(TABLES_DIR / "TAB01_schema_and_class_summary.csv")
    tab04 = _load_csv_rows(TABLES_DIR / "TAB04_high_correlation_pairs.csv")
    tab05 = _load_csv_rows(TABLES_DIR / "TAB05_split_and_cv_counts.csv")
    tab06 = _load_csv_rows(TABLES_DIR / "TAB06_pipeline_branch_catalog.csv")
    tab07 = _load_csv_rows(TABLES_DIR / "TAB07_baseline_cv_comparison.csv")
    tab09 = _load_csv_rows(TABLES_DIR / "TAB09_tuning_before_after_comparison.csv")
    tab10 = _load_csv_rows(TABLES_DIR / "TAB10_all_candidates_cv_ranking.csv")
    tab11 = _load_csv_rows(TABLES_DIR / "TAB11_global_xai_importance.csv")
    tab12 = _load_csv_rows(TABLES_DIR / "TAB12_final_heldout_test_metrics.csv")
    app_matrix = _load_csv_rows(APP_MATRIX_PATH)

    story: list[Any] = []

    # =========================================================================
    # PAGE 2: PROJECT INSIGHTS & EXECUTIVE SUMMARY (matches DIU FYDP Page 2)
    # =========================================================================
    story.extend(_front_header("Project Insights and Technical Profile", styles, new_page=False))

    thematic_rows = [
        ["Artificial Intelligence and Machine Learning", "Yes", "Health Informatics (Tabular Benchmark)", "Yes"],
        ["Explainable AI (SHAP and Permutation)", "Yes", "Software Engineering and Web App", "Yes"],
        ["Data Governance and Leakage Control", "Yes", "Deep Learning / Computer Vision", "No"],
        ["Cloud Deployment (Streamlit Community Cloud)", "Yes", "Clinical or Medical-Device Trial", "No"],
    ]
    story.append(
        _booktabs_table(
            ["Thematic Area", "Covered", "Thematic Area", "Covered"],
            thematic_rows,
            [CONTENT_W * 0.39, CONTENT_W * 0.11, CONTENT_W * 0.39, CONTENT_W * 0.11],
            styles,
            ["L", "C", "L", "C"],
        )
    )
    story.append(Spacer(1, 8))

    stack_rows = [
        ["Programming Languages", "Python 3.14.6, JSON, CSV, HTML/CSS (Streamlit UI theming), Markdown"],
        ["Machine Learning and XAI", "scikit-learn 1.9.1, shap 0.54.1, numpy 2.5.5, pandas 3.1.1, joblib 1.6.0"],
        ["Visualization and Reporting", "matplotlib 3.11.2, seaborn, ReportLab, PyMuPDF, Jupyter nbconvert"],
        ["Web Application and Testing", "Streamlit 1.68.0 (AppTest headless UI harness), Python unittest (35 tests)"],
        [
            "Platforms and Links",
            f"GitHub Repository: {_href('https://github.com/akhtaruzzamananik/Machine-Learning-Project')}<br/>"
            f"Live Web Application: {_href('https://breastwise-ai.streamlit.app/')}<br/>"
            f"Kaggle Notebooks: {_href('https://github.com/akhtaruzzamananik/Machine-Learning-Project/tree/main/notebooks', '01_eda through 05_final_heldout_evaluation')}",
        ],
        [
            "Official Dataset",
            f"UCI Wisconsin Diagnostic Breast Cancer (WDBC), UCI ID 17, DOI: {_href('https://doi.org/10.24432/C5DW2B', '10.24432/C5DW2B')}, License: CC BY 4.0",
        ],
        ["Submission Details", "Course: CSE431 Machine Learning | Semester: Fall 2026 | Section: 65_G | Group: 05<br/>Instructor: Md. Shahriar Shakil, Lecturer, Dept. of CSE, Daffodil International University"],
    ]
    story.append(
        _booktabs_table(
            ["Project Component", "Verified Specification"],
            stack_rows,
            [CONTENT_W * 0.27, CONTENT_W * 0.73],
            styles,
            ["L", "L"],
        )
    )
    story.append(Spacer(1, 10))

    story.append(Paragraph("Executive Summary", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "We built BreastWise for CSE431 Machine Learning (Fall 2026, Section 65_G, Group 05) at Daffodil International University. "
            "The project compares eight supervised classifiers from six model families on the official UCI Wisconsin Diagnostic Breast Cancer (WDBC) dataset, which contains 569 tabular records, 30 continuous cell-nucleus measurements, 357 benign labels, and 212 malignant labels. "
            "Every experiment uses one locked protocol: an 80/20 stratified holdout split (455 training rows and 114 held-out test rows, random seed 42), fold-local standardization inside Scikit-learn pipelines to prevent data leakage, training-only 5-fold stratified cross-validation for model selection and tuning, and a SHA-256 pre-test freeze before opening the test split.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "Out of 11 candidates (8 baselines and 3 tuned models across 170 GridSearchCV trials and 850 fits with zero warnings), a tuned Radial Basis Function Support Vector Machine (MOD-SVM-TUNE-01: StandardScaler plus SVC with C = 5.0, gamma = 0.01, balanced class weights) placed first on training cross-validation with 0.9963 ROC-AUC, 96.47% malignant recall, and 98.95% specificity. "
            "SHAP and permutation runs on training data showed that nuclear texture, contour concavity, symmetry, and worst-case radius moved the SVM margin the most. "
            "In our single confirmatory run on the 114 held-out test rows (72 benign, 42 malignant) at threshold 0.0, the frozen pipeline reached 99.12% accuracy (113/114, Wilson 95% CI 0.9520 to 0.9984), 100.00% malignant precision (41/41), 97.62% malignant recall (41/42, Wilson 95% CI 0.8768 to 0.9958), 100.00% specificity (72/72), 98.80% malignant F1, and 0.9967 ROC-AUC (Bootstrap 95% CI 0.9881 to 1.0000), with one false negative and zero false positives. "
            "We left every model parameter and the 0.0 threshold untouched after seeing the test outputs. "
            f"The frozen artifact runs inside a five-view Streamlit web app at {_href('https://breastwise-ai.streamlit.app/')} "
            f"(code at {_href('https://github.com/akhtaruzzamananik/Machine-Learning-Project')}) "
            "with startup SHA-256 verification, strict 30-feature validation, and 35 passing automated tests.",
            styles["Body"],
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        _callout_box(
            "<b>Educational Use Notice:</b> BreastWise AI is an educational machine-learning prototype built using a public research dataset. "
            "It is not a medical device and must not be used to diagnose, screen, or guide treatment. "
            "Any health concern should be discussed with a qualified healthcare professional.",
            styles,
            warning=True,
        )
    )

    # =========================================================================
    # PAGE 3: TABLE OF CONTENTS
    # =========================================================================
    story.extend(_front_header("Contents", styles, new_page=True))
    toc = TableOfContents()
    toc.dotsMinLevel = 0
    toc.levelStyles = [
        ParagraphStyle(
            "TOC0",
            fontName="Times-Bold",
            fontSize=10.2,
            leading=15.0,
            leftIndent=0,
            firstLineIndent=0,
            spaceBefore=4,
            textColor=TEXT_DARK,
        ),
        ParagraphStyle(
            "TOC1",
            fontName="Times-Roman",
            fontSize=9.4,
            leading=13.2,
            leftIndent=16,
            firstLineIndent=0,
            spaceBefore=1,
            textColor=TEXT_DARK,
        ),
        ParagraphStyle(
            "TOC2",
            fontName="Times-Roman",
            fontSize=8.8,
            leading=12.0,
            leftIndent=30,
            firstLineIndent=0,
            textColor=TEXT_MUTED,
        ),
    ]
    story.append(toc)

    # =========================================================================
    # PAGE 4: LIST OF FIGURES, LIST OF TABLES, LIST OF ABBREVIATIONS
    # =========================================================================
    story.extend(_front_header("List of Figures", styles, new_page=True))
    story.append(_build_list_entries_table(fig_list_cache, styles))

    story.extend(_front_header("List of Tables", styles, new_page=True))
    story.append(_build_list_entries_table(tbl_list_cache, styles))

    story.extend(_front_header("List of Abbreviations", styles, new_page=True))
    abbr_rows = [
        ["AUC / ROC-AUC", "Area Under the Receiver Operating Characteristic Curve"],
        ["B / M", "Benign (encoded 0, negative class) / Malignant (encoded 1, positive class)"],
        ["CC BY 4.0", "Creative Commons Attribution 4.0 International License"],
        ["CI", "Confidence Interval (Wilson binomial 95% CI or Stratified Bootstrap 95% CI)"],
        ["CSV", "Comma-Separated Values tabular file format"],
        ["CV", "Cross-Validation (specifically 5-fold Stratified CV on training rows only)"],
        ["DIU", "Daffodil International University, Department of Computer Science and Engineering"],
        ["EDA", "Exploratory Data Analysis"],
        ["FNA", "Fine Needle Aspirate (digitized breast-mass cell-nucleus microscopy)"],
        ["FP / FN / TP / TN", "False Positive / False Negative / True Positive / True Negative"],
        ["IQR", "Interquartile Range (Q3 minus Q1; used descriptively for 1.5 x IQR outlier checks)"],
        ["KNN", "K-Nearest Neighbours classifier"],
        ["LR", "Logistic Regression classifier"],
        ["MLP", "Multi-Layer Perceptron neural network classifier"],
        ["OOF", "Out-of-Fold prediction produced during training-only cross-validation"],
        ["RBF-SVM / SVC", "Radial Basis Function Support Vector Machine / Support Vector Classifier"],
        ["RF / ET / GB / DT", "Random Forest / Extra Trees / Gradient Boosting / Decision Tree"],
        ["SD", "Standard Deviation across the 5 stratified cross-validation folds"],
        ["SHA-256", "Secure Hash Algorithm 256-bit cryptographic file integrity digest"],
        ["SHAP", "SHapley Additive exPlanations (PermutationExplainer, shap 0.54.1)"],
        ["UCI WDBC", "University of California Irvine Wisconsin Diagnostic Breast Cancer dataset (ID 17)"],
        ["XAI", "Explainable Artificial Intelligence"],
    ]
    story.append(
        _booktabs_table(
            ["Abbreviation", "Full Form and Project Meaning"],
            abbr_rows,
            [CONTENT_W * 0.25, CONTENT_W * 0.75],
            styles,
            ["L", "L"],
        )
    )

    # =========================================================================
    # CHAPTER 1: PROJECT OVERVIEW
    # =========================================================================
    story.extend(_chapter_header("1. Project Overview", styles, new_page=True))

    story.append(Paragraph("1.1 Introduction", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Breast mass evaluation from digitized fine needle aspirate (FNA) slides is a classic tabular classification problem in machine learning. "
            "When cell nuclei are traced on a digitized FNA smear, image-processing software computes numerical descriptors of size, boundary irregularity, gray-scale texture, and shape symmetry [1, 2]. "
            "The Wisconsin Diagnostic Breast Cancer (WDBC) dataset packages 30 of these numeric measurements for 569 cases collected at the University of Wisconsin, labeled as benign (B) or malignant (M) [2].",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "High benchmark scores on WDBC are widely reported in student notebooks and published surveys, yet many informal implementations suffer from two methodological flaws. "
            "First, they fit feature scalers or select features on the full 569-row table before splitting train and test sets, which leaks test distribution statistics into training. "
            "Second, they tune hyperparameters repeatedly against the test split or report accuracy without class denominators, confidence intervals, or error breakdowns. "
            "BreastWise addresses these pitfalls directly by implementing a leakage-controlled, stage-verified pipeline from raw file checksum verification through an interactive educational web application.",
            styles["Body"],
        )
    )

    story.append(Paragraph("1.2 Problem Statement and Motivation", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "We test how well standard supervised classifiers separate the benign and malignant labels in the official UCI WDBC dataset under one leakage-safe protocol, inspect which nuclear features drive the selected model's decisions, and verify the fitted pipeline inside a schema-checked educational web app. "
            "Every prediction applies to the recorded label of a historical benchmark row, never to a patient.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "For coursework, WDBC lets our five-member group practice raw-data checksum verification, strict pipeline encapsulation, multi-family comparison across eight required estimators, training-only grid search, post-hoc explainability, single-shot held-out testing, and fail-closed web deployment without handling private hospital records.",
            styles["Body"],
        )
    )

    story.append(Paragraph("1.3 Related Work and Benchmark Context", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Street, Wolberg, and Mangasarian introduced the WDBC nuclear feature extraction pipeline in 1993 using interactive active-contour ("
            '"snake") boundaries on digitized FNA images to extract ten nuclear descriptors per cell nucleus, summarized across each slide by mean, standard error, and mean of the three largest values [1]. '
            "Mangasarian, Street, and Wolberg subsequently applied linear-programming multisurface separation to the same Wisconsin cohort and reported cross-validation accuracy near 97% on early subsets [3].",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "Subsequent machine-learning benchmarks on WDBC routinely compare linear classifiers, k-nearest neighbours, kernel support vector machines [4], tree ensembles such as Random Forests [5] and Gradient Boosting [6], and shallow neural networks using the Scikit-learn estimator API [7]. "
            "Because WDBC has 30 continuous predictors with strong geometric collinearity and smooth class boundaries, regularized linear models, RBF-kernel SVMs, and small MLPs commonly cluster around 96% to 99% accuracy when features are properly standardized. "
            "For post-hoc model interpretation, Lundberg and Lee unified additive attribution methods under SHapley Additive exPlanations (SHAP) [8], while Breiman introduced permutation feature importance to measure predictive reliance directly on held-out or out-of-bag metrics [5]. "
            "Statistical reporting on small binary test sets (around 100 to 150 samples) also requires binomial interval estimation such as Wilson score intervals [9] and nonparametric bootstrap resampling [10] so finite-sample uncertainty remains visible alongside point estimates.",
            styles["Body"],
        )
    )

    story.append(Paragraph("1.4 Scope Boundaries and Non-Clinical Notice", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "This study is bounded to tabular classification of the 569 public UCI WDBC rows. "
            "It excludes raw microscopy image analysis, mammography or ultrasound data, real patient records, clinical triage rules, and external multi-hospital generalization claims. "
            "Model scores emitted by the frozen RBF-SVM are uncalibrated decision-function margins centered at 0.0 and must not be read as clinical cancer probabilities. "
            "A benign output does not rule out disease, and a malignant output is not a medical diagnosis.",
            styles["Body"],
        )
    )

    # =========================================================================
    # CHAPTER 2: OBJECTIVES AND EVALUATION PROTOCOL
    # =========================================================================
    story.extend(_chapter_header("2. Objectives and Evaluation Protocol", styles, new_page=False))

    story.append(Paragraph("2.1 Project Objectives", styles["SectionHeading"]))
    obj_items = [
        "1. Acquire the official UCI WDBC archive, verify cryptographic SHA-256 digests and CC BY 4.0 terms, audit data quality non-destructively, and document descriptive exploratory findings.",
        "2. Lock a canonical 30-feature schema contract (excluding the identifier column) and a single 80/20 stratified train/test split with fold-local Scikit-learn pipelines verified against data leakage.",
        "3. Compare all eight CSE431 classifiers across six families (Logistic Regression, KNN, SVM, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, and MLP Classifier) under identical training-only 5-fold stratified cross-validation.",
        "4. Tune at least three distinct model families using training-only GridSearchCV, inspect global and local explanations with SHAP and permutation importance on training data only, and freeze one selected pipeline with cryptographic verification.",
        "5. Execute one confirmatory evaluation on the unopened held-out test set (n = 114), perform bounded non-identifying error analysis, and deploy a verified five-view Streamlit educational application backed by the frozen pipeline.",
    ]
    for item in obj_items:
        story.append(Paragraph(item, styles["Bullet"]))

    story.append(Paragraph("2.2 Preregistered Evaluation Protocol (EVAL_PROTO_V1)", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Before fitting any classifier, the team locked evaluation protocol EVAL_PROTO_V1 in docs/evaluation_protocol_v1.md. "
            "Malignant (M = 1) is the designated positive class across every table, confusion matrix, ROC curve, and application display, while Benign (B = 0) is the negative class. "
            "All models are scored with six canonical metrics computed by one shared, hand-verified module (src/evaluation/metrics.py): Accuracy, Malignant Precision, Malignant Recall (Sensitivity), Specificity (Benign Recall), Malignant F1-Score, and ROC-AUC.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "The split ratio is fixed at 80% training (455 rows) and 20% held-out test (114 rows) using stratified sampling with random_state = 42 (SPLIT001). "
            "All baseline comparisons, hyperparameter searches, SHAP background sampling, local reference case selection, and final model selection run strictly inside 5-fold StratifiedKFold (shuffle = True, random_state = 42) over the 455 training rows. "
            "The 114 held-out test rows remain locked until a single selected pipeline is serialized, SHA-256 hashed, and reload-verified (FREEZE001). "
            "Once opened for confirmatory testing, neither the model weights nor the operating threshold may be changed.",
            styles["Body"],
        )
    )

    # =========================================================================
    # CHAPTER 3: DATASET VERIFICATION AND EXPLORATORY DATA ANALYSIS
    # =========================================================================
    story.extend(_chapter_header("3. Dataset Verification and Exploratory Data Analysis", styles, new_page=True))

    story.append(Paragraph("3.1 Official UCI WDBC Provenance and Integrity Checksums", styles["SectionHeading"]))
    story.append(
        Paragraph(
            f"We downloaded the raw files directly from the official {_href('https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic', 'UCI Machine Learning Repository')} "
            f"(ID 17, DOI {_href('https://doi.org/10.24432/C5DW2B', '10.24432/C5DW2B')}, CC BY 4.0) on 21 November 2026 and kept them read-only inside the Git-ignored data/raw/ folder (Table 1). "
            "UCI distributes two files: the headerless archive file wdbc.data (124,103 bytes, SHA-256 D606AF411F3E5BE8A317A5A8B652B425AAF0FF38CA683D5327FFFF94C3695F4A) and the static uci_data.csv endpoint (125,031 bytes). "
            "Comparing both downloads showed a column layout difference: wdbc.data puts diagnosis in column 2 followed by mean, se, and worst groups, while uci_data.csv uses numeric suffixes (radius1 to fractal_dimension3) and moves Diagnosis to column 32. "
            "Once we aligned column names and order, all 569 IDs, labels, and 30 feature values matched identically.",
            styles["Body"],
        )
    )

    t1_rows = [[_sanitize_ascii_prose(r["Item"]), _sanitize_ascii_prose(r["Value"])] for r in tab01]
    story.append(
        _table_caption(
            1,
            "Verified schema, integrity checksum, and class summary for official UCI WDBC (DS001, source TAB01).",
            styles,
        )
    )
    story.append(
        _booktabs_table(
            ["Audit Item", "Verified Value"],
            t1_rows,
            [CONTENT_W * 0.38, CONTENT_W * 0.62],
            styles,
            ["L", "L"],
        )
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("3.2 Data Quality Audit and Outlier Inspection", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Our loader (src/data/load_wdbc.py) found zero missing entries, zero sentinel tokens (such as ? or NA), zero non-finite floats, zero negative values, zero duplicate IDs, zero duplicate rows, and zero duplicate 30-feature vectors across all 569 records. "
            "Thirteen benign rows contain exact 0.0 values in all six concavity and concave-points columns, matching cell contours with no measured concave segments, so we kept them unchanged.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "Under the 1.5 x IQR check, right skewness and upper-tail counts clustered in standard-error and area columns: area_se flagged 65 rows (11.42%, skewness 5.45), perimeter_se and radius_se flagged 38 rows each (6.68%), and area_worst flagged 35 rows (6.15%). "
            "Large physical measurements are genuine cases in this dataset, so we did not clip, impute, or drop any rows. "
            "Raw values also span six orders of magnitude, from 0.0008948 (fractal_dimension_se minimum) to 4,254.0 (area_worst maximum) on the digitized-image scale, which makes fold-local scaling necessary for distance, linear, kernel, and neural models.",
            styles["Body"],
        )
    )

    story.append(Paragraph("3.3 Exploratory Analysis and Feature Correlations", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "The target classes are moderately imbalanced at 357 Benign rows (62.74%) and 212 Malignant rows (37.26%), a 1.68:1 ratio (Figure 1). "
            "Because the classes are unbalanced, we use stratified splits and report Malignant Recall, Specificity, F1, and ROC-AUC alongside accuracy.",
            styles["Body"],
        )
    )
    story.append(
        _figure_block(
            FIGURES_DIR / "FIG01_target_class_distribution.png",
            1,
            "Target class distribution across the 569 verified UCI WDBC records (357 Benign, 62.74%; 212 Malignant, 37.26%).",
            styles,
            max_h=205.0,
        )
    )
    story.append(
        _figure_block(
            FIGURES_DIR / "FIG02_selected_feature_distributions.png",
            2,
            "Class-conditional distributions for representative mean and worst nuclear predictors showing right skewness and partial class overlap.",
            styles,
            max_h=225.0,
        )
    )
    story.append(
        Paragraph(
            "Out of 435 unique predictor pairs, 21 exceed Pearson |r| = 0.90 (Figure 3 and Table 2). "
            "The tightest pairs link geometric size measurements: radius_mean with perimeter_mean (r = 0.9979), radius_worst with perimeter_worst (r = 0.9937), radius_mean with area_mean (r = 0.9874), perimeter_mean with area_mean (r = 0.9865), and concavity_mean with concave_points_mean (r = 0.9214). "
            "These high correlations come directly from geometry (perimeter and area grow together with radius), so SHAP splits credit across linked size columns instead of isolating independent biological effects.",
            styles["Body"],
        )
    )
    story.append(
        _figure_block(
            FIGURES_DIR / "FIG03_correlation_heatmap.png",
            3,
            "Pearson correlation heatmap of selected WDBC mean and worst features showing strong geometric collinearity among radius, perimeter, area, and concavity descriptors.",
            styles,
            max_h=235.0,
        )
    )

    top_corr = tab04[:10]
    t2_rows = [[r["feature_1"], r["feature_2"], f"{float(r['pearson_r']):.4f}"] for r in top_corr]
    story.append(
        _table_caption(
            2,
            "Top ten strongest linear feature correlations in UCI WDBC (21 total pairs have |r| >= 0.90; source TAB04).",
            styles,
        )
    )
    story.append(
        _booktabs_table(
            ["Feature 1", "Feature 2", "Pearson r"],
            t2_rows,
            [CONTENT_W * 0.42, CONTENT_W * 0.42, CONTENT_W * 0.16],
            styles,
            ["L", "L", "R"],
        )
    )
    story.append(Spacer(1, 6))

    story.append(
        Paragraph(
            "Descriptive class-median comparisons (Figure 4) show higher medians in malignant rows for size and contour features: concavity_mean is 4.08x higher (0.1513 vs. 0.0371), concave_points_worst is 2.45x higher (0.1820 vs. 0.0743), area_mean is 2.03x higher (932.0 vs. 458.4), and radius_worst is 1.54x higher (20.59 vs. 13.35). "
            "Texture_mean separates less cleanly (21.46 vs. 17.39, 1.23x), and every single predictor retains visible benign-malignant overlap.",
            styles["Body"],
        )
    )
    story.append(
        _figure_block(
            FIGURES_DIR / "FIG04_class_wise_boxplots.png",
            4,
            "Class-wise boxplots comparing Benign (B) and Malignant (M) distributions across representative size, contour, and texture predictors.",
            styles,
            max_h=225.0,
        )
    )

    # =========================================================================
    # CHAPTER 4: FEATURE CONTRACT AND LEAKAGE-SAFE PREPROCESSING
    # =========================================================================
    story.extend(_chapter_header("4. Feature Contract and Leakage-Safe Preprocessing", styles, new_page=True))

    story.append(Paragraph("4.1 Target Mapping and 30-Feature Schema Contract", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "A stateless Scikit-learn transformer (FeatureContractValidator in src/preprocessing/contract.py, version 1.0.0, SHA-256 4948443F4B407B38D05111BD7C475FFDB29D651B0E67CC1AA3852C98865F8A09) sits as the first step of every training and inference pipeline. "
            "It enforces exact column names, strict canonical column order (Table 3), numeric non-boolean dtypes, and finite values. "
            "Passing id or diagnosis inside a feature matrix, omitting a column, adding an extra column, or supplying NaN or infinity raises ValueError immediately without silent imputation.",
            styles["Body"],
        )
    )

    base_feats = [
        "radius",
        "texture",
        "perimeter",
        "area",
        "smoothness",
        "compactness",
        "concavity",
        "concave_points",
        "symmetry",
        "fractal_dimension",
    ]
    t3_rows = [[str(i + 1), f"{f}_mean", f"{f}_se", f"{f}_worst"] for i, f in enumerate(base_feats)]
    story.append(
        _table_caption(
            3,
            "Canonical 30-feature predictor schema enforced by FeatureContractValidator (v1.0.0); id is excluded and diagnosis maps B to 0, M to 1.",
            styles,
        )
    )
    story.append(
        _booktabs_table(
            ["#", "Mean Group (Cols 1 to 10)", "Standard Error Group (Cols 11 to 20)", "Worst Group (Cols 21 to 30)"],
            t3_rows,
            [CONTENT_W * 0.08, CONTENT_W * 0.30, CONTENT_W * 0.31, CONTENT_W * 0.31],
            styles,
            ["C", "L", "L", "L"],
        )
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("4.2 Locked Stratified Holdout Split and 5-Fold CV Structure", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "The split generator (src/preprocessing/split.py) creates deterministic sorted row indices via train_test_split(test_size = 0.20, stratify = y, random_state = 42), yielding 455 training rows and 114 held-out test rows (Table 4 and Figure 5). "
            "The private row-level manifest (data/processed/split_SPLIT001_manifest.csv, SHA-256 DEE752B21F22A83F1F4C175A84568C7AD87F8BFFE0419EFD2D247BC117A44706) stays Git-ignored, while aggregate class proportions are stored publicly in reports/splits/SPLIT001_summary.json. "
            "Each of the five inner CV validation folds contains exactly 91 training rows (57 Benign, 34 Malignant, 37.36% malignant prevalence).",
            styles["Body"],
        )
    )

    t4_rows = [
        [r["Partition"], r["total"], r["B"], r["M"], f"{float(r['B_pct']):.2f}%", f"{float(r['M_pct']):.2f}%"]
        for r in tab05
    ]
    story.append(
        _table_caption(
            4,
            "Locked SPLIT001 holdout and 5-fold stratified training cross-validation class counts (seed = 42, source TAB05).",
            styles,
        )
    )
    story.append(
        _booktabs_table(
            ["Partition", "Total Rows", "Benign (0)", "Malignant (1)", "Benign %", "Malignant %"],
            t4_rows,
            [CONTENT_W * 0.36, CONTENT_W * 0.13, CONTENT_W * 0.13, CONTENT_W * 0.14, CONTENT_W * 0.12, CONTENT_W * 0.12],
            styles,
            ["L", "R", "R", "R", "R", "R"],
        )
    )
    story.append(
        _figure_block(
            FIGURES_DIR / "FIG05_split_and_cv_stratification.png",
            5,
            "Class balance preservation across the full dataset, 80/20 SPLIT001 holdout, and all five training-only cross-validation folds.",
            styles,
            max_h=205.0,
        )
    )

    story.append(Paragraph("4.3 Model-Specific Pipelines and Leakage Audit Proofs", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Because scale sensitivity differs by algorithm family, src/preprocessing/pipelines.py assigns each estimator to one of two leakage-safe branches (Table 5). "
            "Scale-sensitive models (Logistic Regression, KNN, SVM, and MLP) wrap FeatureContractValidator, StandardScaler, and the estimator inside one Scikit-learn Pipeline so scaling parameters are learned exclusively inside each training fold (Figure 6). "
            "Tree-based classifiers (Decision Tree, Random Forest, Extra Trees, and Gradient Boosting) omit scaling because monotonic feature transforms leave axis-aligned split thresholds unchanged. "
            "No oversampling or SMOTE is applied, keeping the held-out prevalence untouched.",
            styles["Body"],
        )
    )

    t5_rows = [
        [r["display_name"], r["family"], r["preprocessing_branch"], r["fit_boundary"]]
        for r in tab06
    ]
    story.append(
        _table_caption(
            5,
            "Leakage-safe Scikit-learn pipeline branches assigned to all eight CSE431 classifiers (source TAB06).",
            styles,
        )
    )
    story.append(
        _booktabs_table(
            ["Classifier", "Model Family", "Pipeline Branch", "Scaler Fit Boundary"],
            t5_rows,
            [CONTENT_W * 0.23, CONTENT_W * 0.22, CONTENT_W * 0.19, CONTENT_W * 0.36],
            styles,
            ["L", "L", "L", "L"],
        )
    )
    story.append(
        _figure_block(
            FIGURES_DIR / "FIG06_train_only_scaling_effect.png",
            6,
            "Comparison of raw multi-order feature ranges versus fold-local StandardScaler outputs fitted exclusively on X_train.",
            styles,
            max_h=200.0,
        )
    )
    story.append(
        Paragraph(
            "Seven automated proofs in tests/test_preprocessing.py confirm leakage control: train and test row indices and IDs are strictly disjoint; fitted StandardScaler means and scales match X_train to within 1e-12 and differ from full-table statistics; perturbing X_test by 1e9 produces 0.0 change in any fitted pipeline parameter; all five CV folds refit independent scalers on their 364-row inner training slices; and unscaled tree branches preserve raw values and column names.",
            styles["Body"],
        )
    )

    # =========================================================================
    # CHAPTER 5: EXPERIMENTAL RESULTS
    # =========================================================================
    story.extend(
        _chapter_header(
            "5. Experimental Results: Baselines, Tuning, Explainability, and Final Test",
            styles,
            new_page=True,
        )
    )

    story.append(Paragraph("5.1 Eight Baseline Classifiers Across Six Families (Training-Only CV)", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "We trained and evaluated all eight required classifiers under identical 5-fold stratified cross-validation on X_train (n = 455) with random_state = 42 and zero convergence or runtime warnings (Table 6, Figures 7 to 9). "
            "To avoid silent Platt scaling inside SVC, Support Vector Machine uses native decision_function margins at threshold 0.0, while the other seven models use predict_proba at threshold 0.50.",
            styles["Body"],
        )
    )

    t6_rows = []
    for r in tab07:
        t6_rows.append(
            [
                r["model"],
                r["family"],
                "Scaled" if r["preprocessing"] == "scaled_standard" else "Unscaled",
                f"{float(r['cv_roc_auc_mean']):.4f} +/- {float(r['cv_roc_auc_sd']):.4f}",
                f"{float(r['cv_accuracy_mean']):.4f} +/- {float(r['cv_accuracy_sd']):.4f}",
                f"{float(r['cv_recall_M_mean']):.4f}",
                f"{float(r['cv_specificity_mean']):.4f}",
                f"{float(r['cv_f1_M_mean']):.4f}",
                f"{r['oof_tp']}/{r['oof_fn']}/{r['oof_tn']}/{r['oof_fp']}",
            ]
        )
    story.append(
        _table_caption(
            6,
            "Training-only 5-fold CV baseline comparison across all eight required models (n_train = 455, 0 warnings, held-out test unopened; source TAB07).",
            styles,
        )
    )
    story.append(
        _booktabs_table(
            ["Model", "Family", "Prep", "ROC-AUC", "Accuracy", "Recall (M)", "Spec. (B)", "F1 (M)", "OOF TP/FN/TN/FP"],
            t6_rows,
            [
                CONTENT_W * 0.145,
                CONTENT_W * 0.130,
                CONTENT_W * 0.095,
                CONTENT_W * 0.110,
                CONTENT_W * 0.110,
                CONTENT_W * 0.095,
                CONTENT_W * 0.090,
                CONTENT_W * 0.085,
                CONTENT_W * 0.140,
            ],
            styles,
            ["L", "L", "C", "R", "R", "R", "R", "R", "C"],
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "Three scaled smooth-boundary models led baseline CV ROC-AUC within 0.0012 of each other: Logistic Regression (0.9956 +/- 0.0041), MLP Classifier (0.9956 +/- 0.0053), and RBF-SVM (0.9944 +/- 0.0086). "
            "MLP recorded the fewest missed malignant cases at baseline (6 FN, Recall 96.47%) alongside 4 FP. "
            "KNN achieved the highest specificity (99.30%, only 2 FP) at the cost of 16 missed malignant rows (Recall 90.59%), whereas a single Decision Tree had the highest variance and lowest ROC-AUC (0.9031 +/- 0.0424, 24 FN, 15 FP). "
            "Ensemble trees (Gradient Boosting, Extra Trees, Random Forest) clustered around 0.9892 to 0.9906 ROC-AUC.",
            styles["Body"],
        )
    )
    story.append(
        _figure_block(
            FIGURES_DIR / "FIG07_baseline_metric_comparison.png",
            7,
            "Training-only 5-fold CV comparison of Accuracy, Malignant Recall, Specificity, F1-Score, and ROC-AUC across all eight baselines.",
            styles,
            max_h=220.0,
        )
    )
    story.append(
        _figure_block(
            FIGURES_DIR / "FIG08_baseline_oof_roc_curves.png",
            8,
            "Out-of-fold ROC curves for all eight baseline classifiers on the 455-row training partition.",
            styles,
            max_h=215.0,
        )
    )
    story.append(
        _figure_block(
            FIGURES_DIR / "FIG09_baseline_oof_confusion_matrices.png",
            9,
            "Out-of-fold confusion matrices for all eight baseline classifiers (n_train = 455: 285 Benign, 170 Malignant).",
            styles,
            max_h=225.0,
        )
    )

    story.append(Paragraph("5.2 Preregistered Three-Family Hyperparameter Tuning", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "We tuned three model families via GridSearchCV strictly on X_train (n = 455) using the same 5-fold stratified splits and refit = 'roc_auc': Support Vector Machine (EXP001, 50 grid points), Random Forest (EXP002, 72 grid points), and MLP Classifier (EXP003, 48 grid points). "
            "All 170 configurations (850 cross-validation fits) finished with zero failures and zero warnings (Table 7 and Figure 10).",
            styles["Body"],
        )
    )

    t7_rows = [
        [
            r["exp_id"],
            r["model"],
            r["n_candidates"],
            f"{float(r['baseline_roc_auc']):.4f} to {float(r['tuned_roc_auc']):.4f} ({float(r['delta_roc_auc']):+.4f})",
            f"{float(r['baseline_recall_M']):.4f} to {float(r['tuned_recall_M']):.4f}",
            f"{float(r['baseline_specificity']):.4f} to {float(r['tuned_specificity']):.4f}",
            f"{r['baseline_oof_fn_fp']} to {r['tuned_oof_fn_fp']}",
        ]
        for r in tab09
    ]
    story.append(
        _table_caption(
            7,
            "Before-versus-after training-only 5-fold CV hyperparameter tuning across three model families (170 candidates, 850 fits, 0 warnings; source TAB09).",
            styles,
        )
    )
    story.append(
        _booktabs_table(
            ["ExpID", "Model", "Trials", "CV ROC-AUC (Delta)", "Recall (M)", "Specificity (B)", "OOF FN / FP"],
            t7_rows,
            [
                CONTENT_W * 0.09,
                CONTENT_W * 0.19,
                CONTENT_W * 0.07,
                CONTENT_W * 0.24,
                CONTENT_W * 0.14,
                CONTENT_W * 0.14,
                CONTENT_W * 0.13,
            ],
            styles,
            ["C", "L", "R", "R", "R", "R", "C"],
            highlight_row_idx=0,
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "Tuning improved SVM on every metric: CV ROC-AUC rose from 0.9944 to 0.9963 (+0.0019), Malignant Recall rose from 95.29% to 96.47% (+1.18 points), Specificity rose from 98.25% to 98.95%, Malignant F1 rose from 0.9614 to 0.9732, and out-of-fold errors dropped from 8 FN / 5 FP to 6 FN / 3 FP, with zero grid boundary hits (kernel = 'rbf', C = 5.0, gamma = 0.01, class_weight = 'balanced'). "
            "Random Forest gained +0.0029 in ROC-AUC and +1.76 points in Recall (cutting FN from 12 to 9), though FP increased from 7 to 9 under balanced weights. "
            "MLP gained +0.0005 in ROC-AUC (0.9961) with a simpler single hidden layer (32 tanh units, alpha = 0.1) while keeping 6 FN and adding 1 FP (5 FP vs. 4 FP).",
            styles["Body"],
        )
    )
    story.append(
        _figure_block(
            FIGURES_DIR / "FIG10_tuning_before_after.png",
            10,
            "Before-versus-after training-only 5-fold CV tuning comparison across SVM, Random Forest, and MLP Classifier.",
            styles,
            max_h=205.0,
        )
    )

    story.append(Paragraph("5.3 Pre-Test Candidate Selection and Cryptographic Freeze (FREEZE001)", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Ranking all 11 candidates (8 baselines plus 3 tuned pipelines, Table 8) under the preregistered tie-break rule (candidates within 0.002 of peak CV ROC-AUC, then highest Malignant Recall, F1, zero warnings, and lowest variance) placed five models in the top band (>= 0.9943 ROC-AUC): MOD-SVM-TUNE-01 (0.9963), MOD-MLP-TUNE-01 (0.9961), MOD-MLP-BASE-01 (0.9956), MOD-LR-BASE-01 (0.9956), and MOD-SVM-BASE-01 (0.9944). "
            "MOD-SVM-TUNE-01 finished first on CV ROC-AUC (0.9963), Accuracy (98.02%), Precision (98.23%), Specificity (98.95%), and F1 (97.32%), tied first on Malignant Recall (96.47%), and had zero boundary hits.",
            styles["Body"],
        )
    )

    t8_rows = [
        [
            r["model_id"],
            r["stage"].replace("Baseline (S04)", "Base (S04)").replace("Tuned (S05)", "Tuned (S05)"),
            r["model"],
            r["cv_roc_auc"].replace("\u00b1", "+/-"),
            r["cv_accuracy"].split()[0],
            r["cv_recall_M"].split()[0],
            r["cv_specificity"].split()[0],
            r["cv_f1_M"].split()[0],
            r["oof_tp_fn_tn_fp"],
        ]
        for r in tab10
    ]
    story.append(
        _table_caption(
            8,
            "Complete 11-candidate ranking on Training-Only 5-Fold CV (n_train = 455; selected and frozen winner in bold; source TAB10).",
            styles,
        )
    )
    story.append(
        _booktabs_table(
            ["Model ID", "Stage", "Model", "ROC-AUC (Mean +/- SD)", "Acc.", "Rec. (M)", "Spec.", "F1 (M)", "OOF TP/FN/TN/FP"],
            t8_rows,
            [
                CONTENT_W * 0.180,
                CONTENT_W * 0.100,
                CONTENT_W * 0.155,
                CONTENT_W * 0.155,
                CONTENT_W * 0.068,
                CONTENT_W * 0.072,
                CONTENT_W * 0.065,
                CONTENT_W * 0.065,
                CONTENT_W * 0.140,
            ],
            styles,
            ["L", "C", "L", "R", "R", "R", "R", "R", "C"],
            highlight_row_idx=0,
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "We refitted MOD-SVM-TUNE-01 once on all 455 training rows and saved it with joblib 1.6.0 to models/frozen/breastwise_selected_pipeline.joblib (18,127 bytes, SHA-256 prefix 230A42D47A0F, full digest in Table 16). "
            "Reload checks on 10 training probe rows confirmed 0.0 maximum score difference and class order [0, 1].",
            styles["Body"],
        )
    )

    story.append(Paragraph("5.4 Global and Local Explainability (Training Reference Only)", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "We computed global and local explanations (XAI001) strictly on training data so no held-out rows entered interpretability analysis. "
            "We paired shap.PermutationExplainer (shap 0.54.1, 50 training background rows, 120 stratified training evaluation rows, max_evals = 500, seed = 42) with sklearn.inspection.permutation_importance (20 repeats on X_train, scoring = 'roc_auc'). "
            "Both methods ranked texture_worst first (Table 9 and Figure 11).",
            styles["Body"],
        )
    )

    t9_rows = [
        [
            str(i + 1),
            r["feature"],
            f"{float(r['mean_abs_shap']):.4f}",
            f"{float(r['mean_signed_shap']):+.4f}",
            f"{float(r['perm_importance_mean']):.4f} +/- {float(r['perm_importance_std']):.4f}",
        ]
        for i, r in enumerate(tab11[:10])
    ]
    story.append(
        _table_caption(
            9,
            "Top ten global feature importance scores for frozen MOD-SVM-TUNE-01 on training data only (source TAB11 / XAI001).",
            styles,
        )
    )
    story.append(
        _booktabs_table(
            ["Rank", "Predictor Name", "Mean |SHAP| Margin", "Mean Signed SHAP", "Perm. ROC-AUC Drop (Mean +/- SD)"],
            t9_rows,
            [CONTENT_W * 0.08, CONTENT_W * 0.28, CONTENT_W * 0.20, CONTENT_W * 0.18, CONTENT_W * 0.26],
            styles,
            ["C", "L", "R", "R", "R"],
        )
    )
    story.append(
        _figure_block(
            FIGURES_DIR / "FIG11_global_xai_importance.png",
            11,
            "Global feature importance for MOD-SVM-TUNE-01 comparing Mean |SHAP| margin magnitude and Permutation ROC-AUC drop (training data only).",
            styles,
            max_h=215.0,
        )
    )
    story.append(
        Paragraph(
            "Both methods ranked texture_worst first (Mean |SHAP| 0.3138; Permutation ROC-AUC drop 0.0049 +/- 0.0015). "
            "Because radius_worst, perimeter_worst, and area_worst correlate above r = 0.97, permuting any single size feature produces a smaller ROC-AUC drop than its SHAP magnitude because the remaining correlated features preserve much of the geometric signal. "
            "Figure 12 displays local SHAP explanations (additivity error <= 1.8e-15) for three preregistered training out-of-fold cases: a canonical benign row (margin -2.0011), a canonical malignant row (margin +2.3735), and a borderline training OOF false positive (margin +0.0291) pushed narrowly above zero by elevated concavity_mean (0.4108) and concavity_worst (0.8216). "
            "These attributions describe fitted RBF-SVM geometry only and do not imply biological causation.",
            styles["Body"],
        )
    )
    story.append(
        _figure_block(
            FIGURES_DIR / "FIG12_local_shap_cases.png",
            12,
            "Local SHAP attributions for three training out-of-fold cases: canonical Benign, canonical Malignant, and borderline OOF False Positive (no raw patient IDs exposed).",
            styles,
            max_h=225.0,
        )
    )

    story.append(Paragraph("5.5 Single Confirmatory Held-Out Test Evaluation (n_test = 114)", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "On 10 December 2026, we reconfirmed all four pre-test cryptographic hashes (raw wdbc.data, SPLIT001 manifest, 30-feature contract v1.0.0, and frozen joblib artifact) along with held_out_test_opened = false (docs/final_test_authorization_s07.md). "
            "We then scored the 114 held-out test rows (72 Benign, 42 Malignant) once with MOD-SVM-TUNE-01 at threshold 0.0 using src/evaluation/run_s07_final_test.py and notebooks/05_final_heldout_evaluation.ipynb. "
            "Direct joblib inference and BreastWisePredictor wrapper inference gave identical predictions (114/114) with 0.0 maximum score difference (Table 10, Figures 13 and 14).",
            styles["Body"],
        )
    )

    t10_rows = [
        [
            _sanitize_ascii_prose(r["metric"]),
            r["denominator"],
            r["train_5fold_cv"].replace("\u00b1", "+/-"),
            f"<b>{float(r['final_test_value']):.4f}</b>",
            r["wilson_95ci"],
            r["bootstrap_95ci"],
            f"{float(r['delta_test_minus_cv']):+.4f}",
        ]
        for r in tab12
    ]
    story.append(
        _table_caption(
            10,
            "Single confirmatory held-out test metrics (n_test = 114: TP = 41, FN = 1, TN = 72, FP = 0) versus Training-Only 5-Fold CV (n_train = 455), with Wilson and Stratified Bootstrap (B = 2,000, seed = 42) 95% CIs (source TAB12 / EVAL_FINAL_TEST_S07).",
            styles,
        )
    )
    story.append(
        _booktabs_table(
            ["Metric", "Denominator", "Train 5-Fold CV", "Final Test", "Wilson 95% CI", "Bootstrap 95% CI", "Delta"],
            t10_rows,
            [
                CONTENT_W * 0.21,
                CONTENT_W * 0.13,
                CONTENT_W * 0.15,
                CONTENT_W * 0.09,
                CONTENT_W * 0.17,
                CONTENT_W * 0.17,
                CONTENT_W * 0.08,
            ],
            styles,
            ["L", "C", "R", "R", "C", "C", "R"],
        )
    )
    story.append(
        Paragraph(
            "Note: Because FP = 0 in n_test = 114, nonparametric bootstrap resamples of (TN = 72, FP = 0) collapse to [1.0000, 1.0000] for Precision and Specificity. Wilson 95% binomial intervals ([0.9143, 1.0000] for Precision and [0.9493, 1.0000] for Specificity) reflect the true finite-sample uncertainty and are plotted in Figure 14.",
            styles["Footnote"],
        )
    )
    story.append(
        Paragraph(
            "Held-out ROC-AUC (0.9967, Bootstrap 95% CI 0.9881 to 1.0000) stayed within +0.0004 of Training-Only 5-Fold CV (0.9963 +/- 0.0054). "
            "All 72 benign test margins fell below 0.0 (range -4.0049 to -0.1782, median -2.1501), giving 100.00% specificity (72/72). "
            "Forty-one of 42 malignant test margins fell above 0.0 (median +1.9100, maximum +5.0563), reaching 97.62% malignant recall (41/42) and 99.12% accuracy (113/114). "
            "We left every hyperparameter, feature column, and threshold untouched after opening the test split, and the frozen joblib SHA-256 stayed byte-identical before and after evaluation.",
            styles["Body"],
        )
    )
    story.append(
        _figure_block(
            FIGURES_DIR / "FIG13_final_test_confusion_and_roc.png",
            13,
            "Final confirmatory held-out test diagnostics (n = 114): confusion matrix (Panel A), ROC curve with frozen operating point (Panel B), and uncalibrated SVM decision-margin separation (Panel C).",
            styles,
            max_h=200.0,
        )
    )
    story.append(
        _figure_block(
            FIGURES_DIR / "FIG14_cv_vs_final_test_comparison.png",
            14,
            "Generalization check comparing Training-Only 5-Fold CV Mean +/- 1 SD (n = 455) against Final Held-Out Test point estimates with 95% CIs (n = 114; Wilson CI for rates, Bootstrap CI for F1 and ROC-AUC).",
            styles,
            max_h=215.0,
        )
    )

    # =========================================================================
    # CHAPTER 6: WORKING EDUCATIONAL APPLICATION (BREASTWISE AI)
    # =========================================================================
    story.extend(_chapter_header("6. Working Educational Application (BreastWise AI)", styles, new_page=True))

    story.append(Paragraph("6.1 Fail-Closed Architecture, Deployment Links, and Inference Verification", styles["SectionHeading"]))
    story.append(
        Paragraph(
            f"The educational prototype (app/app.py) is built with Streamlit 1.68.0 and deployed publicly on Streamlit Community Cloud at {_href('https://breastwise-ai.streamlit.app/')}, "
            f"backed by the public GitHub repository at {_href('https://github.com/akhtaruzzamananik/Machine-Learning-Project')}. "
            "All inference routes through BreastWisePredictor (src/inference/predictor.py), which loads models/frozen/breastwise_selected_pipeline.joblib once via @st.cache_resource and verifies four checks before accepting any input: manifest schema validity, feature contract SHA-256, artifact file existence and exact SHA-256 match (230A42D47A0F...), and fitted class order [0, 1]. "
            "If the artifact is missing or modified by even a single byte, the application halts cleanly with an integrity error and never retrains a fallback model on startup.",
            styles["Body"],
        )
    )
    app_links_rows = [
        ["Live Web Application (Streamlit Cloud)", _href("https://breastwise-ai.streamlit.app/")],
        ["Public GitHub Repository", _href("https://github.com/akhtaruzzamananik/Machine-Learning-Project")],
        ["Git Clone URL", _href("https://github.com/akhtaruzzamananik/Machine-Learning-Project.git")],
        [
            "Executed Final Evaluation Notebook",
            _href(
                "https://github.com/akhtaruzzamananik/Machine-Learning-Project/blob/main/notebooks/05_final_heldout_evaluation.ipynb",
                "github.com/.../notebooks/05_final_heldout_evaluation.ipynb",
            ),
        ],
        [
            "Final Held-Out Evaluation Report",
            _href(
                "https://github.com/akhtaruzzamananik/Machine-Learning-Project/blob/main/docs/final_test_evaluation_s07.md",
                "github.com/.../docs/final_test_evaluation_s07.md",
            ),
        ],
    ]
    story.append(
        _booktabs_table(
            ["Project Resource", "Accessible Public URL"],
            app_links_rows,
            [CONTENT_W * 0.34, CONTENT_W * 0.66],
            styles,
            ["L", "L"],
        )
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("6.2 Interactive Views, Synthetic Presets, and Readiness Matrix", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "The app has five views reachable from a top navigation bar and collapsible sidebar, with Light and Dark themes: Overview (model telemetry, KPI cards, pipeline flow, and non-clinical notice), Predict (a 30-feature tabbed form with three synthetic presets built from TAB03 class medians plus an in-memory CSV batch uploader), Result and XAI (predicted class, uncalibrated SVM decision margin gauge around 0.0, range advisories, and a live top-10 single-feature perturbation chart relative to frozen StandardScaler means), Benchmarks (Final Held-Out Test TAB12 to TAB13 and FIG13 to FIG14 kept separate from Training-Only 5-Fold CV and SHAP tabs), and Dataset and Team (UCI provenance, SPLIT001 counts, limitations, and Group 05 roster).",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "Uploaded CSVs are parsed exclusively in memory via io.StringIO and discarded after scoring; no inputs are written to disk or logged. "
            "Every automated check in app/tests/run_app_test_matrix.py (14/14 cases, Table 11) and the full repository unittest suite (35/35 tests across S02 through S07) passes with 0.0 direct-versus-UI score parity.",
            styles["Body"],
        )
    )

    t11_rows = [
        [
            r["case_id"],
            r["category"],
            _sanitize_ascii_prose(r["description"]),
            r["status"],
        ]
        for r in app_matrix
    ]
    story.append(
        _table_caption(
            11,
            "Automated application verification matrix (14/14 PASS, 0.0 UI-to-pipeline score parity; source reports/app_tests/app_test_matrix.csv).",
            styles,
        )
    )
    story.append(
        _booktabs_table(
            ["Case ID", "Category", "Verified Behavior", "Status"],
            t11_rows,
            [CONTENT_W * 0.12, CONTENT_W * 0.22, CONTENT_W * 0.56, CONTENT_W * 0.10],
            styles,
            ["C", "L", "L", "C"],
        )
    )

    story.append(Paragraph("6.3 Live Application Interface Screenshots", styles["SectionHeading"]))
    story.append(
        Paragraph(
            f"Figures 15 through 21 document the live production deployment at {_href('https://breastwise-ai.streamlit.app/')} "
            "across all five interactive views, showing Light Mode and Dark Mode rendering, synthetic demo inference, live local feature perturbation plots, and the Final Held-Out Test benchmarks tab.",
            styles["Body"],
        )
    )
    app_shot_specs = [
        (
            "APP01_overview_light.png",
            15,
            "Live BreastWise AI Overview page (Light Mode) displaying the navigation bar, selected model summary (MOD-SVM-TUNE-01, CV ROC-AUC 0.9963), non-clinical notice, and KPI cards including Final Held-Out Test AUC 0.9967 (113/114 accuracy).",
        ),
        (
            "APP02_predict_form.png",
            16,
            "Interactive Predict workbench showing the three synthetic TAB03 median demo profiles, CSV upload mode switch, and tabbed 30-feature numeric input form.",
        ),
        (
            "APP03_result_gauge.png",
            17,
            "Result view executed on the Synthetic Malignant-Like Demo profile, displaying the verified SHA-256 digest (230A42D47A0F), uncalibrated SVM decision margin (+3.029702), and visual boundary gauge around threshold 0.0.",
        ),
        (
            "APP04_result_perturbation.png",
            18,
            "Live Top-10 local single-feature perturbation sensitivity bar chart and tabular margin-delta breakdown computed relative to the frozen StandardScaler training means.",
        ),
        (
            "APP05_benchmarks_final_test.png",
            19,
            "Benchmarks view showing the Final Held-Out Test tab (EVAL_FINAL_TEST_S07, n = 114: 99.12% accuracy, 97.62% malignant recall, 100.00% specificity, 0.9967 ROC-AUC) separated from Training-Only 5-Fold CV tabs.",
        ),
        (
            "APP06_about_provenance.png",
            20,
            f"Dataset and About view documenting official UCI WDBC provenance (DOI {_href('https://doi.org/10.24432/C5DW2B', '10.24432/C5DW2B')}, CC BY 4.0), methodological limits, and SPLIT001 class balance.",
        ),
        (
            "APP07_overview_dark.png",
            21,
            "Live BreastWise AI Overview page toggled to Dark Mode via the top navigation theme button.",
        ),
    ]
    for fname, fnum, fcap in app_shot_specs:
        shot_path = APP_SHOTS_DIR / fname
        if shot_path.is_file():
            story.append(_figure_block(shot_path, fnum, fcap, styles, max_h=255.0))

    # =========================================================================
    # CHAPTER 7: ERROR ANALYSIS, CHALLENGES, LIMITATIONS & RESPONSIBLE USE
    # =========================================================================
    story.extend(
        _chapter_header(
            "7. Error Analysis, Technical Challenges, and Limitations",
            styles,
            new_page=True,
        )
    )

    story.append(Paragraph("7.1 Held-Out Misclassification Analysis (TAB13)", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Across the 114 held-out test records, the frozen pipeline made exactly one error: a single False Negative at held-out position 12 (true label M, predicted label B, uncalibrated decision margin -1.0160, distance 1.0160 below the 0.0 boundary). "
            "Zero False Positives occurred among the 72 benign test records. "
            "To inspect model behavior without exposing raw WDBC patient identifiers (row-level logs stay private in Git-ignored data/processed/), we ran deterministic single-feature training-mean perturbation sensitivity on position 12. "
            "Three benign-typical measurements pushed its margin most strongly toward Benign: texture_worst (-0.453), texture_mean (-0.219), and symmetry_worst (-0.164). "
            "Lowering the operating threshold below -1.02 after seeing the test split would break protocol EVAL_PROTO_V1 and turn 10 benign test rows (margins between -1.016 and -0.178) into false positives (FPR = 13.9%). "
            "We kept the 0.0 threshold locked.",
            styles["Body"],
        )
    )

    story.append(Paragraph("7.2 Technical Challenges and Implemented Solutions", styles["SectionHeading"]))
    t12_rows = [
        [
            "UCI file format mismatch",
            "Official wdbc.data (headerless, diagnosis in col 2) differed from UCI data.csv (numbered suffixes, Diagnosis in col 32).",
            "Standardized intake on SHA-256 verified wdbc.data and cross-checked all 569 rows and 30 columns identically against data.csv.",
        ],
        [
            "Six-order feature scale gap",
            "Raw predictors span 0.00089 (fractal_dimension_se) to 4,254.0 (area_worst), distorting distance and kernel margins.",
            "Encapsulated StandardScaler inside Scikit-learn Pipelines for LR, KNN, SVM, and MLP; verified fold-local fitting via 7 leakage proofs.",
        ],
        [
            "SVC score calibration hazard",
            "SVC(probability=True) runs silent nested Platt scaling and triggers deprecation/variance issues on small folds.",
            "Used native SVC decision_function margins at threshold 0.0 and labeled outputs transparently as uncalibrated model scores.",
        ],
        [
            "SMO row-order sensitivity",
            "Unsorted train_test_split indices in the standalone notebook caused an 8.96e-4 SVM margin drift against the frozen joblib artifact.",
            "Sorted train and test indices identically to src/preprocessing/split.py, achieving 0.00e+00 bit-exact score parity in notebook 05.",
        ],
        [
            "Cloud environment alignment",
            "Streamlit Cloud requires Linux wheels matching local joblib serialization versions (scikit-learn 1.9.1, numpy 2.5.5) with no data/ directory.",
            "Added app/requirements.txt with 6 pinned wheel packages and restricted app views strictly to committed public reports and synthetic presets.",
        ],
    ]
    story.append(
        _table_caption(
            12,
            "Technical and methodological challenges encountered across stages S02 through S07 and implemented solutions.",
            styles,
        )
    )
    story.append(
        _booktabs_table(
            ["Challenge", "Observed Impact", "Implemented Engineering Solution"],
            t12_rows,
            [CONTENT_W * 0.22, CONTENT_W * 0.36, CONTENT_W * 0.42],
            styles,
            ["L", "L", "L"],
        )
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("7.3 Methodological Limitations and Responsible-Use Boundaries", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "The held-out test set has only 114 records (42 malignant, 72 benign), so one missed malignant row shifts Recall by 2.38 percentage points and leaves a wide Wilson 95% confidence interval (87.68% to 99.58%). "
            "UCI WDBC also comes from a single 1990s FNA cohort at the University of Wisconsin with no reported age, ethnicity, sex, clinical presentation, or multi-biopsy patient linkage, so we cannot test subgroup fairness or external hospital generalization. "
            "Because 21 feature pairs correlate above |r| = 0.90, SHAP and permutation scores describe how the SVM uses correlated columns, never independent biological causes. "
            "Finally, the frozen SVM returns uncalibrated decision margins instead of calibrated probabilities, keeping the software strictly an educational classroom prototype.",
            styles["Body"],
        )
    )

    # =========================================================================
    # CHAPTER 8: TIMELINE, TEAM CONTRIBUTIONS, AND AI-USE DISCLOSURE
    # =========================================================================
    story.extend(
        _chapter_header(
            "8. Project Timeline, Team Contributions, and AI-Use Disclosure",
            styles,
            new_page=True,
        )
    )

    story.append(Paragraph("8.1 Milestone Execution Timeline", styles["SectionHeading"]))
    t13_rows = [
        ["S01", "17 Nov 2026", "Topic and problem scope", "docs/scope.md, responsibility matrix, course register", "Done (G01 open)"],
        ["S02", "21 Nov 2026", "Dataset intake and EDA", "load_wdbc.py, 01_eda.ipynb (Kaggle), TAB01 to TAB04, FIG01 to FIG04", "Done (G02 open)"],
        ["S03", "25 Nov 2026", "Preprocessing and split", "Feature contract, SPLIT001, Pipelines, 02_preprocessing.ipynb, 7 leakage proofs", "Done (G03 open)"],
        ["S04", "30 Nov 2026", "Eight models (6 families)", "metrics.py, 8 baseline CV runs (0 warnings), 03_baselines.ipynb, FIG07 to FIG09", "Done (G04 open)"],
        ["S05", "04 Dec 2026", "Tuning, XAI, and freeze", "170 GridSearchCV trials, SHAP/Perm XAI, MOD-SVM-TUNE-01 frozen, 04 notebook", "Done (G05/G06 open)"],
        ["S06", "08 Dec 2026", "Working application", f"5-view Streamlit app live at {_href('https://breastwise-ai.streamlit.app/', 'breastwise-ai.streamlit.app')}, 14/14 app tests", "Done (G07 open)"],
        ["S07", "10 Dec 2026", "Final held-out testing", "Single confirmatory test (n=114), 05 notebook, FIG13 to FIG14, 35/35 tests", "Done (G08 open)"],
    ]
    story.append(
        _table_caption(
            13,
            "Stage-by-stage CSE431 project execution schedule and verified deliverables (technical stages complete; formal team gate sign-offs remain open).",
            styles,
        )
    )
    story.append(
        _booktabs_table(
            ["Stage", "Due Date", "Milestone", "Delivered Artifacts", "Tracker / Gate Status"],
            t13_rows,
            [CONTENT_W * 0.08, CONTENT_W * 0.14, CONTENT_W * 0.20, CONTENT_W * 0.40, CONTENT_W * 0.18],
            styles,
            ["C", "C", "L", "L", "C"],
        )
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("8.2 Individual Team Contributions and Role Governance", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Group 05 assigned lead and review responsibilities across all five members (docs/responsibility_matrix.csv), while local script execution, automated testing, Kaggle publication, and Streamlit deployment across S01 through S07 were consolidated in the shared GitHub repository by Akhtaruzzaman Anik (M2) as logged in docs/contributions.csv (Table 14). "
            "Formal member confirmations on the role matrix (D02) and technical gate reviews (G01 to G08) remain openly documented for team sign-off.",
            styles["Body"],
        )
    )
    t14_rows = [
        ["M1", "232-15-226", "Al-Javin Nishu", "Scope brief coordination, dataset provenance & report integration review"],
        ["M2", "232-15-252", "Akhtaruzzaman Anik", "Team Lead; executed S01 to S07 code: WDBC loader, SPLIT001/pipelines, 8 baselines, tuning, SHAP XAI, frozen inference wrapper, Streamlit live app, final held-out run, 35 unit tests"],
        ["M3", "232-15-591", "Alzubair Ahmed", "Assigned tree & ensemble families (DT, RF, ET, GB) and baseline/tuning comparison review"],
        ["M4", "232-15-847", "Rayan Ahmed", "Assigned evaluation metrics, leakage audit sign-off, tuning consolidation, and final test review"],
        ["M5", "232-15-895", "Nafis Sadiq", "Assigned MLP baseline, explainability (XAI), application UX review, and presentation design"],
    ]
    story.append(
        _table_caption(
            14,
            "Group 05 member roster, assigned responsibilities, and logged repository contributions (source docs/responsibility_matrix.csv and docs/contributions.csv).",
            styles,
        )
    )
    story.append(
        _booktabs_table(
            ["Code", "Student ID", "Member Name", "Assigned Scope and Verified Contribution Record"],
            t14_rows,
            [CONTENT_W * 0.08, CONTENT_W * 0.16, CONTENT_W * 0.22, CONTENT_W * 0.54],
            styles,
            ["C", "C", "L", "L"],
        )
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("8.3 Transparent AI-Use Disclosure", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "We logged every use of AI coding and writing tools by date, task, affected files, and verification check in docs/ai_use.md (entries AI-001 through AI-009, Table 15). "
            "We ran all generated code, experiment runners, notebooks, and UI layouts locally against official UCI WDBC bytes, verified them with 35 automated unit tests and 14 app readiness checks, and checked every SHA-256 hash. "
            f"We also ran the final report prose through the {_href('https://github.com/blader/humanizer', 'blader/humanizer')} v4.0.0 checklist to strip stiff phrasing while keeping every number, caveat, and AI-use record intact.",
            styles["Body"],
        )
    )
    t15_rows = [
        ["AI-001 to AI-002", "17 to 18 Nov 2026", "Scope planning, operating docs, and decision registers", "Reviewed by team; scope marked Done in tracker"],
        ["AI-003 to AI-004", "21 to 25 Nov 2026", "WDBC loader, EDA notebook, SPLIT001, pipelines, 7 leakage proofs", "Verified locally on official UCI bytes and published on Kaggle"],
        ["AI-005 to AI-006", "30 Nov to 04 Dec 2026", "Metric contract, 8 baselines, 170-trial tuning, SHAP XAI, freeze", "17/17 tests pass, 0 warnings, 0.0 reload parity"],
        ["AI-007", "08 Dec 2026", "Fail-closed inference wrapper, 5-view Streamlit UI, AppTest suite", "14/14 app matrix pass, 30/30 tests pass, live cloud deployment"],
        ["AI-008 to AI-009", "10 to 11 Dec 2026", "Final held-out runner, 05 notebook, S07 tests, report PDF & prose copyedit", "35/35 unit tests pass, 0.0 parity, hash-verified artifacts"],
    ]
    story.append(
        _table_caption(
            15,
            "Summary of logged AI assistance and human/automated verification across all stages (full ledger in docs/ai_use.md).",
            styles,
        )
    )
    story.append(
        _booktabs_table(
            ["Entry IDs", "Date Range", "Assisted Tasks and Artifacts", "Verification Performed"],
            t15_rows,
            [CONTENT_W * 0.16, CONTENT_W * 0.18, CONTENT_W * 0.36, CONTENT_W * 0.30],
            styles,
            ["C", "C", "L", "L"],
        )
    )

    # =========================================================================
    # CHAPTER 9: CONCLUSION AND FUTURE WORK
    # =========================================================================
    story.extend(_chapter_header("9. Conclusion and Future Work", styles, new_page=False))
    story.append(
        Paragraph(
            "We completed a leakage-controlled tabular classification study on official UCI WDBC data from raw file verification through a live web prototype. "
            "Fold-local standardization inside Scikit-learn pipelines and Training-Only 5-Fold CV selection produced a tuned RBF-SVM pipeline (MOD-SVM-TUNE-01) whose single confirmatory held-out test ROC-AUC (0.9967) stayed within +0.0004 of its cross-validation ROC-AUC (0.9963 +/- 0.0054). "
            "On the 114 unseen test rows, the frozen pipeline classified 113 records correctly (99.12% accuracy, 41/42 malignant recall, 72/72 specificity, 1 FN, 0 FP) with zero post-test tuning. "
            "Serving the exact SHA-256 verified joblib artifact inside a fail-closed Streamlit app keeps inference reproducible while stating clinical and privacy limits clearly.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "Future work beyond a single-cohort course benchmark would add nested cross-validation probability calibration (isotonic or sigmoid calibration evaluated with Brier scores and reliability curves), test trained pipelines on independent multi-center pathology cohorts that include demographic metadata, and check subgroup error rates before making external generalization claims.",
            styles["Body"],
        )
    )

    # =========================================================================
    # REFERENCES (Exact IEEE numbered layout matching DIU_FYDP_Phase1_Overleaf_Ready__2_.pdf)
    # =========================================================================
    story.extend(_chapter_header("References", styles, new_page=True))
    refs = [
        ("[1]", f'W. N. Street, W. H. Wolberg, and O. L. Mangasarian, "Nuclear feature extraction for breast tumor diagnosis," <i>IS&amp;T/SPIE International Symposium on Electronic Imaging: Science and Technology</i>, vol. 1905, pp. 861-870, Jul. 1993. doi: {_href("https://doi.org/10.1117/12.148698", "10.1117/12.148698")}.'),
        ("[2]", f'W. H. Wolberg, O. L. Mangasarian, N. Street, and W. N. Street, "Breast Cancer Wisconsin (Diagnostic) [Dataset]," <i>UCI Machine Learning Repository</i>, Nov. 1995. doi: {_href("https://doi.org/10.24432/C5DW2B", "10.24432/C5DW2B")}.'),
        ("[3]", 'O. L. Mangasarian, W. N. Street, and W. H. Wolberg, "Breast cancer diagnosis and prognosis via linear programming," <i>Operations Research</i>, vol. 43, no. 4, pp. 570-577, Aug. 1995.'),
        ("[4]", 'C. Cortes and V. Vapnik, "Support-vector networks," <i>Machine Learning</i>, vol. 20, no. 3, pp. 273-297, Sep. 1995.'),
        ("[5]", 'L. Breiman, "Random forests," <i>Machine Learning</i>, vol. 45, no. 1, pp. 5-32, Oct. 2001.'),
        ("[6]", 'J. H. Friedman, "Greedy function approximation: A gradient boosting machine," <i>Annals of Statistics</i>, vol. 29, no. 5, pp. 1189-1232, Oct. 2001.'),
        ("[7]", 'F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O. Grisel, M. Blondel, P. Prettenhofer, R. Weiss, V. Dubourg, J. Vanderplas, A. Passos, D. Cournapeau, M. Brucher, M. Perrot, and E. Duchesnay, "Scikit-learn: Machine learning in Python," <i>Journal of Machine Learning Research</i>, vol. 12, pp. 2825-2830, Oct. 2011.'),
        ("[8]", 'S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, vol. 30, pp. 4765-4774, Dec. 2017.'),
        ("[9]", 'E. B. Wilson, "Probable inference, the law of succession, and statistical inference," <i>Journal of the American Statistical Association</i>, vol. 22, no. 158, pp. 209-212, Jun. 1927.'),
        ("[10]", 'B. Efron and R. J. Tibshirani, <i>An Introduction to the Bootstrap</i>. Boca Raton, FL: Chapman &amp; Hall/CRC, May 1993.'),
        ("[11]", 'P. Geurts, D. Ernst, and L. Wehenkel, "Extremely randomized trees," <i>Machine Learning</i>, vol. 63, no. 1, pp. 3-42, Apr. 2006.'),
        ("[12]", 'R. Kohavi, "A study of cross-validation and bootstrap for accuracy estimation and model selection," in <i>Proc. 14th International Joint Conference on Artificial Intelligence (IJCAI)</i>, vol. 2, pp. 1137-1143, Aug. 1995.'),
    ]
    ref_rows = [
        [Paragraph(num, styles["RefNum"]), Paragraph(body, styles["Ref"])]
        for num, body in refs
    ]
    ref_tbl = Table(ref_rows, colWidths=[24.0, CONTENT_W - 24.0])
    ref_tbl.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 0.0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7.5),
                ("LEFTPADDING", (0, 0), (0, -1), 0.0),
                ("RIGHTPADDING", (0, 0), (0, -1), 7.0),
                ("LEFTPADDING", (1, 0), (1, -1), 0.0),
                ("RIGHTPADDING", (1, 0), (1, -1), 0.0),
            ]
        )
    )
    story.append(ref_tbl)

    # =========================================================================
    # APPENDIX A: REPRODUCIBILITY CHECKSUMS & VERIFICATION COMMANDS
    # =========================================================================
    story.extend(_chapter_header("Appendix A: Reproducibility Checksums and Verification Commands", styles, new_page=True))
    story.append(
        Paragraph(
            "Every experimental figure, table, and application check in this report can be reproduced from the committed repository scripts using the cryptographic digests listed in Table 16. "
            "Raw UCI WDBC files and private split/test prediction logs remain outside Git inside data/.",
            styles["Body"],
        )
    )

    h_pre = eval_data["hashes_verified_pre_test"]
    fe = manifest["final_evaluation"]
    t16_rows = [
        ["Official UCI WDBC (wdbc.data)", Paragraph(h_pre["source_sha256"], styles["TblCode"]), "Git-ignored (data/raw/extracted/)"],
        ["Locked Split Manifest (SPLIT001)", Paragraph(h_pre["split_manifest_sha256"], styles["TblCode"]), "Git-ignored (data/processed/)"],
        ["Feature Contract (v1.0.0)", Paragraph(h_pre["feature_contract_sha256"], styles["TblCode"]), "Tracked (src/preprocessing/contract.py)"],
        ["Frozen Pipeline (MOD-SVM-TUNE-01)", Paragraph(h_pre["artifact_sha256"], styles["TblCode"]), "Tracked (models/frozen/*.joblib, 18,127 B)"],
        ["Final Test JSON (EVAL_FINAL_TEST_S07)", Paragraph(fe["eval_report_sha256"], styles["TblCode"]), "Tracked (reports/evaluation/)"],
    ]
    story.append(
        _table_caption(
            16,
            "Cryptographic SHA-256 verification ledger confirming artifact immutability across stages S02 through S07.",
            styles,
        )
    )
    story.append(
        _booktabs_table(
            ["Registered Artifact", "Verified SHA-256 Digest", "Storage Policy"],
            t16_rows,
            [CONTENT_W * 0.28, CONTENT_W * 0.48, CONTENT_W * 0.24],
            styles,
            ["L", "L", "L"],
        )
    )
    story.append(Spacer(1, 8))

    cmd_text = (
        "# 0. Clone the public repository<br/>"
        f"git clone {_href('https://github.com/akhtaruzzamananik/Machine-Learning-Project.git')}<br/><br/>"
        "# 1. Launch the live-identical Streamlit app locally<br/>"
        ".\\.venv\\Scripts\\streamlit.exe run app\\app.py<br/><br/>"
        "# 2. Execute the 14-case app parity, validation, fail-closed, and UI matrix<br/>"
        ".\\.venv\\Scripts\\python.exe app\\tests\\run_app_test_matrix.py<br/><br/>"
        "# 3. Run the complete 35-test automated verification suite (S02 through S07)<br/>"
        ".\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v"
    )
    cmd_box = Table([[Paragraph(cmd_text, styles["CodeBlock"])]], colWidths=[CONTENT_W])
    cmd_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), CODE_BG),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER_BLACK),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(cmd_box)

    return story


def _build_body_pdf() -> None:
    styles = _build_styles()
    # Iteratively stabilize Contents, List of Figures, and List of Tables until every page number converges
    fig_entries: list[tuple[str, int]] = []
    tbl_entries: list[tuple[str, int]] = []
    for _ in range(4):
        doc = BreastWiseReportDoc(str(BODY_PDF_PATH))
        story = _build_story(styles, fig_entries, tbl_entries)
        doc.multiBuild(story)
        new_figs = list(doc.figure_pages.items())
        new_tbls = list(doc.table_pages.items())
        if new_figs == fig_entries and new_tbls == tbl_entries:
            break
        fig_entries = new_figs
        tbl_entries = new_tbls


def _draw_centered_text(
    page: pymupdf.Page,
    x_left: float,
    x_right: float,
    y_baseline: float,
    text: str,
    fontname: str,
    fontsize: float,
    color: tuple[float, float, float],
) -> None:
    w = pymupdf.get_text_length(text, fontname=fontname, fontsize=fontsize)
    x = x_left + max(0.0, (x_right - x_left - w) / 2.0)
    page.insert_text((x, y_baseline), text, fontname=fontname, fontsize=fontsize, color=color)


def _build_filled_top_sheet() -> pymupdf.Document:
    """Overlay CSE431 Group 05 metadata cleanly onto DIU's official vector Assignment Top Sheet PDF."""
    doc = pymupdf.open(str(TOP_SHEET_PDF))
    p = doc[0]
    ink = (0.05, 0.08, 0.14)

    # Course info table (measured exact cell geometry from 2. Assignment Top Sheet, Rubric-wise.pdf)
    p.insert_text((140.0, 232.2), "CSE431", fontname="tibo", fontsize=11.0, color=ink)
    p.insert_text((374.0, 232.2), "Machine Learning", fontname="tibo", fontsize=11.0, color=ink)
    p.insert_text((122.0, 254.5), "Fall 2026", fontname="tibo", fontsize=11.0, color=ink)
    p.insert_text((354.0, 254.5), "65_G", fontname="tibo", fontsize=11.0, color=ink)

    # Topic/Title cell (x=127..533, y=262.4..284.2) — clean crisp 2-line placement
    p.insert_text(
        (128.0, 271.3),
        "BreastWise: An Explainable Machine Learning-Based Breast Cancer",
        fontname="tibo",
        fontsize=9.2,
        color=ink,
    )
    p.insert_text(
        (128.0, 281.5),
        "Classification and Decision Support System",
        fontname="tibo",
        fontsize=9.2,
        color=ink,
    )

    # Submitted To table (right column x=231.7..494.4)
    p.insert_text((238.0, 336.0), "Md. Shahriar Shakil", fontname="tibo", fontsize=10.5, color=ink)
    p.insert_text(
        (238.0, 352.6),
        "Lecturer, Dept. of CSE, Daffodil International University",
        fontname="tiro",
        fontsize=9.8,
        color=ink,
    )

    # Submitted By table (SL 1..5): ID centered in [130.4, 259.5], Name left-aligned at x=268.0
    sub_y_baselines = [417.6, 433.9, 450.3, 466.7, 483.1]
    for (_, sid, name, _), yb in zip(TEAM_MEMBERS, sub_y_baselines):
        _draw_centered_text(p, 130.4, 259.5, yb, sid, fontname="tiro", fontsize=10.2, color=ink)
        p.insert_text((268.0, yb), name, fontname="tiro", fontsize=10.2, color=ink)

    # Group Members Rubric-wise Marks table — Student ID column ONLY (centered in [85.9, 181.5])
    rubric_y_baselines = [619.8, 641.2, 662.6, 684.0, 705.4]
    for (_, sid, _, _), yb in zip(TEAM_MEMBERS, rubric_y_baselines):
        _draw_centered_text(p, 85.9, 181.5, yb, sid, fontname="tiro", fontsize=10.0, color=ink)

    return doc


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _build_body_pdf()

    cover_doc = _build_filled_top_sheet()
    body_doc = pymupdf.open(str(BODY_PDF_PATH))
    cover_doc.insert_pdf(body_doc)
    cover_doc.set_metadata(
        {
            "title": "BreastWise: An Explainable Machine Learning-Based Breast Cancer Classification and Decision Support System",
            "author": "CSE431 Fall 2026 Section 65_G Group 05 (Daffodil International University)",
            "subject": "CSE431 Machine Learning Final Project Report",
            "creator": "BreastWise Report Builder (ReportLab + PyMuPDF)",
        }
    )
    cover_doc.save(str(FINAL_PDF_PATH), deflate=True, garbage=4)
    total_pages = len(cover_doc)
    cover_doc.close()
    body_doc.close()
    if BODY_PDF_PATH.exists():
        BODY_PDF_PATH.unlink()

    print(f"REPORT_PDF_GENERATED: {FINAL_PDF_PATH}")
    print(f"TOTAL_PAGES: {total_pages} | SIZE_BYTES: {FINAL_PDF_PATH.stat().st_size}")


if __name__ == "__main__":
    main()
