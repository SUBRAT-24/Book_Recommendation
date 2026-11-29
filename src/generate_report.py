"""
Generate Complete NIET / AKTU B.Tech. Project Report (.docx & .md) for BookVerse.
Follows the NIET Greater Noida (Autonomous Institute of AKTU, Lucknow) format:
Times New Roman 12pt, formal margins, NIET & AKTU logos on Title Page,
single-spaced Abstract, 1.5-spaced chapters, full Technology Stack documentation,
embedded high-resolution methodology & evaluation figures, empirical tables from
reports/results.csv, 15-case full-stack verification table, References,
Appendices (Pipeline Commands, REST API Reference, ORM Database Schema),
List of Publications, Curriculum Vitae, and Plagiarism Report pages.
"""
import io
import os
import sys
import zipfile
from pathlib import Path

ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

from src.config import (
    BEHAVIOUR_TIME_DECAY_HALF_LIFE_DAYS,
    BEHAVIOUR_TRENDING_WINDOW_DAYS,
    DEFAULT_ALPHA_CF,
    DEFAULT_BETA_CBF,
    DEFAULT_GAMMA_BEH,
    EVALUATION_RESULTS_PATH,
    EVENT_WEIGHTS,
    FIGURES_DIR,
    REPORTS_DIR,
)

DOCX_OUT = REPORTS_DIR / "BTech_Project_Report_Book_Recommendation.docx"
MD_OUT = REPORTS_DIR / "Project_Report.md"

SAMPLE_TEMPLATE_DOCX = Path(
    r"C:\Users\HP\.gemini\antigravity\brain\7fae2092-d1d5-4097-a7e7-8280d14e16db\.user_uploaded\media_1795873193601_6853c574.docx"
)


def extract_template_logos() -> tuple[bytes | None, bytes | None]:
    """Extract official NIET and AKTU logos from sample template .docx if available."""
    if not SAMPLE_TEMPLATE_DOCX.exists():
        return None, None
    try:
        with zipfile.ZipFile(SAMPLE_TEMPLATE_DOCX) as zf:
            names = set(zf.namelist())
            niet_bytes = zf.read("word/media/image1.jpeg") if "word/media/image1.jpeg" in names else None
            aktu_bytes = zf.read("word/media/image2.jpeg") if "word/media/image2.jpeg" in names else None
            return niet_bytes, aktu_bytes
    except Exception:
        return None, None


def generate_extra_figures() -> None:
    """Create Fig 3.1 (Full-Stack BookVerse Architecture) and Fig 3.2 (Exponential Decay Curve)."""
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Fig 3.1: Updated Full-Stack System Architecture Block Diagram
    fig, ax = plt.subplots(figsize=(10.8, 6.8), dpi=220)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    def draw_box(x, y, w, h, title, subtitle, fc, ec):
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.11,rounding_size=0.16",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.5,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0F172A")
        if subtitle:
            ax.text(x + w / 2, y + h * 0.27, subtitle, ha="center", va="center", fontsize=7.5, color="#334155")

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.5))

    # Tier 1: Data & Relational Persistence
    draw_box(0.35, 5.75, 2.75, 0.95, "Goodbooks-10k Raw Data", "books, ratings, tags, to_read", "#EFF6FF", "#3B82F6")
    draw_box(3.55, 5.75, 2.85, 0.95, "prepare_data.py", "5-Core Filter & 80/10/10 Split", "#EFF6FF", "#3B82F6")
    draw_box(6.85, 5.75, 2.8, 0.95, "SQLite + SQLAlchemy ORM", "users, books, wishlist, prefs, events", "#FEF3C7", "#D97706")
    draw_arrow(3.22, 6.22, 3.43, 6.22)
    draw_arrow(6.52, 6.22, 6.73, 6.22)

    # Tier 2: ML Engines
    draw_box(0.3, 3.85, 2.2, 1.08, "Collaborative Filtering", "Truncated SVD (50) + Item-KNN", "#EEF2FF", "#6366F1")
    draw_box(2.75, 3.85, 2.2, 1.08, "Content-Based (CBF)", "TF-IDF (6,960) + Pref Centroids", "#ECFDF5", "#10B981")
    draw_box(5.2, 3.85, 2.2, 1.08, "Behaviour Engine", "30d Half-Life Time Decay", "#FFFBEB", "#F59E0B")
    draw_box(7.65, 3.85, 2.05, 1.08, "Popularity Baseline", "Bayesian Weighted Score", "#F8FAFC", "#64748B")

    draw_arrow(4.6, 5.63, 1.4, 5.05)
    draw_arrow(5.1, 5.63, 3.85, 5.05)
    draw_arrow(8.25, 5.63, 6.3, 5.05)
    draw_arrow(5.6, 5.63, 8.65, 5.05)

    # Tier 3: Hybrid Fusion
    draw_box(
        1.1,
        2.25,
        7.8,
        0.95,
        f"Hybrid Score Fusion (Live: {DEFAULT_ALPHA_CF:.2f}/{DEFAULT_BETA_CBF:.2f}/{DEFAULT_GAMMA_BEH:.2f} | Tuned Optimal: 0.70/0.20/0.10)",
        "Min-Max [0,1] Scaling | Cold-Start Onboarding CBF Routing | Rated-Item Exclusion",
        "#F5F3FF",
        "#7C3AED",
    )
    draw_arrow(1.4, 3.73, 2.8, 3.32)
    draw_arrow(3.85, 3.73, 4.2, 3.32)
    draw_arrow(6.3, 3.73, 5.8, 3.32)
    draw_arrow(8.65, 3.73, 7.2, 3.32)

    # Tier 4: Security, API & Presentation
    draw_box(0.3, 0.4, 3.0, 1.1, "FastAPI Routers + PyJWT RBAC", "auth, books, recs, analytics, admin", "#ECFEFF", "#0891B2")
    draw_box(3.55, 0.4, 3.15, 1.1, "BookVerse Web App & Streamlit", "HTML/CSS/JS + SVG Charts + Static Edge", "#FDF2F8", "#DB2777")
    draw_box(6.95, 0.4, 2.75, 1.1, "Evaluation & 15-Case Suite", "NDCG/MAP/Recall + TestClient QA", "#F0FDF4", "#16A34A")

    draw_arrow(3.2, 2.13, 1.8, 1.62)
    draw_arrow(5.0, 2.13, 5.1, 1.62)
    draw_arrow(6.8, 2.13, 8.3, 1.62)

    plt.title("Full-Stack System Architecture of BookVerse Hybrid Recommendation Platform", fontsize=11.5, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "system_architecture.png", dpi=220)
    plt.close()

    # Fig 3.2: Exponential Time-Decay Curve matching src/config.py EVENT_WEIGHTS
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200)
    days = np.linspace(0, 90, 200)
    lam = np.log(2) / BEHAVIOUR_TIME_DECAY_HALF_LIFE_DAYS
    mult = np.exp(-lam * days)

    curves = [
        (f"High Rating (>=4*): base={EVENT_WEIGHTS['high_rating']}", EVENT_WEIGHTS["high_rating"], "#6366F1"),
        (f"Review Submission: base={EVENT_WEIGHTS['review']}", EVENT_WEIGHTS["review"], "#EC4899"),
        (f"Wishlist Addition: base={EVENT_WEIGHTS['wishlist']}", EVENT_WEIGHTS["wishlist"], "#10B981"),
        (f"Book Click / Search: base={EVENT_WEIGHTS['click']}", EVENT_WEIGHTS["click"], "#F59E0B"),
        (f"Book View: base={EVENT_WEIGHTS['view']}", EVENT_WEIGHTS["view"], "#64748B"),
    ]
    for label, base_w, col in curves:
        ax.plot(days, base_w * mult, label=label, linewidth=2.1, color=col)

    ax.axvline(BEHAVIOUR_TIME_DECAY_HALF_LIFE_DAYS, color="#EF4444", linestyle="--", linewidth=1.3, label=f"Half-Life (t = {int(BEHAVIOUR_TIME_DECAY_HALF_LIFE_DAYS)} days, 0.5x)")
    ax.axvline(BEHAVIOUR_TRENDING_WINDOW_DAYS, color="#8B5CF6", linestyle=":", linewidth=1.4, label=f"Trending Window ({BEHAVIOUR_TRENDING_WINDOW_DAYS} days)")
    ax.set_title("Exponential Recency Decay Across Behavioral Signal Weights (90-Day Window)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Days Elapsed Since Interaction (t)", fontsize=10)
    ax.set_ylabel("Effective Decayed Signal Weight", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "time_decay_curve.png", dpi=200)
    plt.close()


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="334155"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="334155"/>'
        '<w:left w:val="single" w:sz="6" w:space="0" w:color="334155"/>'
        '<w:right w:val="single" w:sz="6" w:space="0" w:color="334155"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="94A3B8"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="94A3B8"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def remove_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Page ")
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    r_pg = p.add_run()
    r_pg.font.name = "Times New Roman"
    r_pg.font.size = Pt(10)
    r_pg._r.append(fldChar1)
    r_pg._r.append(instrText)
    r_pg._r.append(fldChar2)
    r_pg._r.append(fldChar3)


def style_run(run, size=12, bold=False, italic=False, color=RGBColor(0, 0, 0)):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    return run


def add_p(
    doc: Document,
    text="",
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    size=12,
    bold=False,
    italic=False,
    line_spacing=1.5,
    space_after=6,
    space_before=0,
    color=RGBColor(0, 0, 0),
):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = line_spacing
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    if text:
        r = p.add_run(text)
        style_run(r, size=size, bold=bold, italic=italic, color=color)
    return p


def add_chapter_heading(doc: Document, chapter_label: str, chapter_title: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(14)
    r1 = p.add_run(f"{chapter_label}\n")
    style_run(r1, size=15, bold=True, color=RGBColor(30, 27, 75))
    r2 = p.add_run(chapter_title)
    style_run(r2, size=14, bold=True, color=RGBColor(30, 27, 75))


def add_section_heading(doc: Document, text: str, level: int = 1):
    size = 13 if level == 1 else 12
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    style_run(r, size=size, bold=True)


def add_bullet(doc: Document, lead: str, body: str, line_spacing=1.5):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = line_spacing
    p.paragraph_format.space_after = Pt(4)
    r1 = p.add_run(lead)
    style_run(r1, size=12, bold=True)
    r2 = p.add_run(body)
    style_run(r2, size=12, bold=False)


def add_styled_table(doc: Document, headers: list, rows: list, col_widths: list = None, font_size: float = 10.0):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    add_table_borders(table)

    hdr_cells = table.rows[0].cells
    for idx, h in enumerate(headers):
        set_cell_shading(hdr_cells[idx], "1E1B4B")
        p = hdr_cells[idx].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.space_before = Pt(2)
        r = p.add_run(str(h))
        style_run(r, size=font_size + 0.5, bold=True, color=RGBColor(255, 255, 255))

    for r_idx, row in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        is_highlight = any("Hybrid" in str(x) or "PASS" == str(x) for x in row)
        if any("Hybrid" in str(x) for x in row):
            bg = "EEF2FF"
        for c_idx, val in enumerate(row):
            set_cell_shading(cells[c_idx], bg)
            p = cells[c_idx].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx in (0, len(row) - 1) and len(row) <= 4 else WD_ALIGN_PARAGRAPH.CENTER
            if c_idx == 0:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.space_before = Pt(2)
            r = p.add_run(str(val))
            style_run(r, size=font_size, bold=any("Hybrid" in str(x) for x in row))

    if col_widths:
        for row in table.rows:
            for idx, w in enumerate(col_widths):
                row.cells[idx].width = Inches(w)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 5.9):
    if not os.path.exists(img_path):
        add_p(doc, f"[Missing figure: {img_path}]", align=WD_ALIGN_PARAGRAPH.CENTER, italic=True)
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(10)
    r = p_cap.add_run(caption)
    style_run(r, size=10.5, bold=True, italic=True)


def build_report():
    generate_extra_figures()
    results_df = pd.read_csv(EVALUATION_RESULTS_PATH)
    niet_logo, aktu_logo = extract_template_logos()

    doc = Document()

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12)

    sec = doc.sections[0]
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.25)
    sec.right_margin = Inches(1.0)
    add_page_number_footer(sec)

    PROJECT_TITLE = (
        "BOOKVERSE: A HYBRID BOOK RECOMMENDATION PLATFORM USING COLLABORATIVE FILTERING, "
        "CONTENT-BASED LEARNING, AND TIME-DECAYED USER BEHAVIOUR ANALYTICS"
    )

    # =========================================================================
    # PAGE 1: TITLE PAGE (NIET / AKTU FORMAT WITH EMBEDDED OFFICIAL LOGOS)
    # =========================================================================
    add_p(
        doc,
        PROJECT_TITLE,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        size=14.5,
        bold=True,
        space_before=6,
        space_after=14,
        color=RGBColor(30, 27, 75),
    )
    add_p(
        doc,
        "A Project Report Submitted\nIn Partial Fulfillment of the Requirements\nfor the Degree of",
        align=WD_ALIGN_PARAGRAPH.CENTER,
        size=12,
        line_spacing=1.35,
        space_after=8,
    )
    add_p(
        doc,
        "B. TECH.\nin\n[DEPARTMENT NAME]",
        align=WD_ALIGN_PARAGRAPH.CENTER,
        size=13,
        bold=True,
        line_spacing=1.3,
        space_after=12,
    )
    add_p(doc, "by", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, italic=True, space_after=4)
    add_p(
        doc,
        "[NAME OF STUDENT]\n(Enrollment No. : [XXXXXXXXXXXXX])",
        align=WD_ALIGN_PARAGRAPH.CENTER,
        size=12.5,
        bold=True,
        line_spacing=1.3,
        space_after=14,
    )
    add_p(
        doc,
        "Under the Supervision of\nProf. (Dr.) [NAME OF SUPERVISOR]\n[Designation, Department]",
        align=WD_ALIGN_PARAGRAPH.CENTER,
        size=12,
        bold=True,
        line_spacing=1.3,
        space_after=14,
    )
    add_p(
        doc,
        "NOIDA INSTITUTE OF ENGINEERING AND TECHNOLOGY\n(An Autonomous Institute of AKTU, Lucknow)",
        align=WD_ALIGN_PARAGRAPH.CENTER,
        size=12.5,
        bold=True,
        line_spacing=1.25,
        space_after=10,
        color=RGBColor(153, 27, 27),
    )

    logo_tbl = doc.add_table(rows=1, cols=2)
    logo_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_table_borders(logo_tbl)
    c0, c1 = logo_tbl.rows[0].cells
    c0.width = Inches(3.0)
    c1.width = Inches(3.0)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if niet_logo:
        p0.add_run().add_picture(io.BytesIO(niet_logo), width=Inches(1.85))
    else:
        style_run(p0.add_run("[NIET Greater Noida Logo]"), size=10, italic=True)

    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if aktu_logo:
        p1.add_run().add_picture(io.BytesIO(aktu_logo), width=Inches(1.35))
    else:
        style_run(p1.add_run("[AKTU Lucknow Logo]"), size=10, italic=True)

    add_p(
        doc,
        "\nto the\nFaculty of [Department Name]\nDR. A.P.J. ABDUL KALAM TECHNICAL UNIVERSITY, LUCKNOW\n[Month, Year]",
        align=WD_ALIGN_PARAGRAPH.CENTER,
        size=12,
        bold=True,
        line_spacing=1.3,
        space_before=12,
    )
    doc.add_page_break()

    # =========================================================================
    # PAGE 2: DECLARATION
    # =========================================================================
    add_p(doc, "DECLARATION", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=18)
    add_p(
        doc,
        f'I hereby declare that the work presented in this report entitled "{PROJECT_TITLE}", '
        "was carried out by me. I have not submitted the matter embodied in this report for the award of any other "
        "degree or diploma of any other University or Institute. I have given due credit to the original authors/sources "
        "for all the words, ideas, diagrams, graphics, computer programs, experiments, and results that are not my "
        "original contribution. I have used quotation marks to identify verbatim sentences and given credit to the "
        "original authors/sources.",
        size=12,
        line_spacing=1.5,
        space_after=12,
    )
    add_p(
        doc,
        "I affirm that no portion of my work is plagiarized, and the experiments and results reported in the report "
        "are not manipulated. In the event of a complaint of plagiarism and the manipulation of the experiments and "
        "results, I shall be fully responsible and answerable.",
        size=12,
        line_spacing=1.5,
        space_after=36,
    )
    add_p(
        doc,
        "Name               :  [NAME OF STUDENT]\n"
        "Roll Number   :  [XXXXXXXXXXXXX]\n"
        "Branch            :  [DEPARTMENT / BRANCH]\n\n"
        "                                                                                                (Candidate Signature)",
        align=WD_ALIGN_PARAGRAPH.LEFT,
        size=12,
        bold=True,
        line_spacing=1.5,
    )
    doc.add_page_break()

    # =========================================================================
    # PAGE 3: CERTIFICATE
    # =========================================================================
    add_p(doc, "CERTIFICATE", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=2)
    add_p(doc, "(to be printed on NIET Letterhead)", align=WD_ALIGN_PARAGRAPH.CENTER, size=10.5, italic=True, space_after=18)
    add_p(
        doc,
        f'Certified that [NAME OF STUDENT] (Enrollment No.: [XXXXXXXXXXXXX]) has carried out the research work '
        f'presented in this Project Report entitled "{PROJECT_TITLE}" for the award of Bachelor of Technology, '
        "[Department Name] from Dr. A.P.J. Abdul Kalam Technical University, Lucknow under our supervision. The Project "
        "Report embodies results of original work, and studies are carried out by the student himself/herself and the "
        "contents of the Project Report do not form the basis for the award of any other degree to the candidate or to "
        "anybody else from this or any other University/Institution.",
        size=12,
        line_spacing=1.5,
        space_after=48,
    )

    sig_tbl = doc.add_table(rows=1, cols=2)
    sig_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_table_borders(sig_tbl)
    sc0, sc1 = sig_tbl.rows[0].cells
    sp0 = sc0.paragraphs[0]
    sp0.alignment = WD_ALIGN_PARAGRAPH.LEFT
    style_run(
        sp0.add_run("Signature\n([Name of Supervisor])\n([Designation])\n([Department])\nNIET Greater Noida\nDate: ____________"),
        size=11.5,
        bold=True,
    )
    sp1 = sc1.paragraphs[0]
    sp1.alignment = WD_ALIGN_PARAGRAPH.LEFT
    style_run(
        sp1.add_run("Signature\n([Name of Co-Supervisor])\n([Designation])\n([Department])\nNIET Greater Noida\nDate: ____________"),
        size=11.5,
        bold=True,
    )
    doc.add_page_break()

    # =========================================================================
    # PAGE 4: ABSTRACT (SINGLE LINE SPACING, TNR 12PT)
    # =========================================================================
    add_p(doc, "ABSTRACT", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=14)
    add_p(
        doc,
        "Online reading platforms catalog thousands of titles, creating severe discovery fatigue for readers. Single-paradigm "
        "recommendation strategies exhibit fundamental limitations: Collaborative Filtering (CF) degrades under cold-start conditions "
        "and sparse interaction matrices, Content-Based Filtering (CBF) suffers from narrow specialization without peer validation, "
        "and popularity rankings fail to deliver individual personalization.",
        size=12,
        line_spacing=1.0,
        space_after=8,
    )
    add_p(
        doc,
        "This project designs, engineers, and empirically evaluates BookVerse—a full-stack Hybrid Book Recommendation "
        "System combining three machine learning signals: (1) Collaborative Filtering using 50-factor Truncated SVD and "
        "Item-Based Cosine K-Nearest Neighbours, (2) Content-Based Filtering via TF-IDF semantic feature extraction "
        "(6,960 active vocabulary terms across 10,000 books) dynamically blended with user onboarding preferences, and "
        "(3) User Behaviour Analytics applying weighted interaction signals (view, click, search, wishlist, rating, review, "
        "high_rating) with a 30-day exponential recency half-life stored in an indexed SQLite database via SQLAlchemy 2.0 ORM. "
        "Evaluated on Goodbooks-10k (10,000 books, 53,424 users, 4,716,815 training ratings, 589,589 validation ratings, "
        "and 615,898 test ratings), strict leakage-free validation grid search yielded optimal fusion weights (alpha = 0.70, "
        "beta = 0.20, gamma = 0.10), achieving NDCG@10 = 0.1700 (+1,282% over popularity) and Recall@10 = 0.1620 on held-out "
        "test users, while cold-start hybrid recommendations (<5 ratings) reached NDCG@10 = 0.2956 (+313% over popularity). "
        "For interactive live product discovery, the platform exposes balanced defaults (0.40 CF / 0.40 CBF / 0.20 BEH) through "
        "modular FastAPI REST routers secured with PyJWT Bearer authentication, PBKDF2 password hashing, strict multi-user "
        "wishlist isolation, role-based Admin CRUD, a responsive light/dark HTML5/CSS3/JS application with SVG analytics charts, "
        "a Streamlit companion portal, and an automated 15-case integration test suite passing 15/15 checks.",
        size=12,
        line_spacing=1.0,
        space_after=10,
    )
    doc.add_page_break()

    # =========================================================================
    # PAGE 5: ACKNOWLEDGEMENTS
    # =========================================================================
    add_p(doc, "ACKNOWLEDGEMENTS", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=18)
    add_p(
        doc,
        "I would like to express my gratitude towards [Guide Name] and [Co-Guide Name] for their guidance and constant "
        "supervision, as well as for providing necessary information regarding the project and supporting the engineering "
        "and evaluation of BookVerse.",
        size=12,
        line_spacing=1.5,
        space_after=12,
    )
    add_p(
        doc,
        "My thanks and appreciations go to our respected HOD and Dy. HOD for their motivation, academic encouragement, "
        "and infrastructure support throughout the completion of this project at Noida Institute of Engineering and Technology, "
        "Greater Noida.",
        size=12,
        line_spacing=1.5,
        space_after=12,
    )
    add_p(
        doc,
        "Finally, I thank my family and peers whose encouragement and feedback helped bring this work to completion.",
        size=12,
        line_spacing=1.5,
        space_after=24,
    )
    doc.add_page_break()

    # =========================================================================
    # PAGE 6: TABLE OF CONTENTS, LIST OF TABLES, FIGURES, ABBREVIATIONS
    # =========================================================================
    add_p(doc, "TABLE OF CONTENTS", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=10)
    toc_rows = [
        ("Front Matter", "Title Page, Declaration, Certificate, Abstract, Acknowledgements", "i–vi"),
        ("List of Tables", "Datasets, Technology Stack, Benchmarks, Ablation & QA Tests", "vii"),
        ("List of Figures", "Architecture, Exponential Time Decay & Model Comparison Charts", "viii"),
        ("List of Abbreviations", "Symbols, Machine Learning Terms & Web Architecture Acronyms", "ix"),
        ("CHAPTER 1", "INTRODUCTION (Background, Identified Gaps, Objectives, Scope)", "1"),
        ("CHAPTER 2", "LITERATURE REVIEW (CF, CBF, Implicit Signals, Hybrid Fusion)", "5"),
        ("CHAPTER 3", "PROPOSED METHODOLOGY & TECH STACK (Architecture, ML, ORM, Auth, UI)", "8"),
        ("CHAPTER 4", "RESULTS & VERIFICATION (Offline Metrics, Cold-Start, 15-Case QA)", "16"),
        ("CHAPTER 5", "CONCLUSION AND FUTURE WORK (Findings, Limitations, Roadmap)", "22"),
        ("REFERENCES", "IEEE Academic & Software Engineering Citations", "24"),
        ("APPENDICES", "Pipeline Commands, Complete REST API Directory & ORM Schema", "25"),
        ("BACK MATTER", "List of Publications, Curriculum Vitae & Plagiarism Report", "28"),
    ]
    add_styled_table(doc, ["Section", "Contents", "Ref."], toc_rows, col_widths=[1.4, 3.8, 0.8])

    add_p(doc, "LIST OF TABLES", align=WD_ALIGN_PARAGRAPH.CENTER, size=13, bold=True, space_before=8, space_after=6)
    lot_rows = [
        ("Table 3.1", "Goodbooks-10k Dataset Cleaning & Train/Val/Test/Cold Split Summary", "Ch. 3"),
        ("Table 3.2", "Technology Stack: Languages, Frameworks, Libraries & Exact Versions", "Ch. 3"),
        ("Table 3.3", "Centralized ML Model Parameters, Event Weights & Fusion Configurations", "Ch. 3"),
        ("Table 3.4", "SQLite + SQLAlchemy ORM Database Tables & Isolation Constraints", "Ch. 3"),
        ("Table 4.1", "Collaborative Filtering Rating Prediction Error (RMSE & MAE)", "Ch. 4"),
        ("Table 4.2", "Held-Out Test Split Ranking Performance Comparison (K in {5, 10, 20})", "Ch. 4"),
        ("Table 4.3", "Component Ablation Study on Held-Out Test Split", "Ch. 4"),
        ("Table 4.4", "Cold-Start Cohort Evaluation (<5 Historical Ratings)", "Ch. 4"),
        ("Table 4.5", "End-to-End 15-Case System & Security Verification Results", "Ch. 4"),
    ]
    add_styled_table(doc, ["Table No.", "Table Caption", "Section"], lot_rows, col_widths=[1.1, 4.1, 0.8])

    add_p(doc, "LIST OF FIGURES", align=WD_ALIGN_PARAGRAPH.CENTER, size=13, bold=True, space_before=8, space_after=6)
    lof_rows = [
        ("Figure 3.1", "Full-Stack Architecture of BookVerse Hybrid Recommendation Platform", "Ch. 3"),
        ("Figure 3.2", "Exponential Recency Decay Curves Across Event Weights (90-Day Window)", "Ch. 3"),
        ("Figure 4.1", "Main Models Ranking Metrics Benchmark at K = 10", "Ch. 4"),
        ("Figure 4.2", "NDCG Sensitivity Analysis Across Cutoff K in {5, 10, 20}", "Ch. 4"),
        ("Figure 4.3", "Component Ablation Study Highlighting Signal Removal Impact", "Ch. 4"),
        ("Figure 4.4", "Cold-Start Cohort Performance (<5 Ratings) Benchmark", "Ch. 4"),
    ]
    add_styled_table(doc, ["Fig No.", "Caption", "Section"], lof_rows, col_widths=[1.1, 4.1, 0.8])

    add_p(doc, "LIST OF SYMBOLS AND ABBREVIATIONS", align=WD_ALIGN_PARAGRAPH.CENTER, size=13, bold=True, space_before=8, space_after=6)
    abbr_rows = [
        ("CF / CBF / BEH", "Collaborative Filtering / Content-Based Filtering / Behaviour Analytics"),
        ("SVD", "Truncated Singular Value Decomposition"),
        ("KNN", "Item-Based K-Nearest Neighbours (Cosine Metric)"),
        ("TF-IDF", "Term Frequency–Inverse Document Frequency"),
        ("NDCG@K / MAP@K", "Normalized Discounted Cumulative Gain / Mean Average Precision at K"),
        ("P@K / R@K", "Precision at K / Recall at K"),
        ("RMSE / MAE", "Root Mean Squared Error / Mean Absolute Error"),
        ("JWT / RBAC", "JSON Web Token (HS256) / Role-Based Access Control"),
        ("ORM / CRUD", "Object-Relational Mapping (SQLAlchemy 2.0) / Create-Read-Update-Delete"),
        ("PBKDF2", "Password-Based Key Derivation Function 2 (SHA-256 Salted Hashing)"),
        ("REST / ASGI", "Representational State Transfer / Asynchronous Server Gateway Interface"),
        ("SVG / SPA", "Scalable Vector Graphics / Single Page Application"),
    ]
    add_styled_table(doc, ["Abbreviation", "Full Form"], abbr_rows, col_widths=[1.7, 4.3])
    doc.add_page_break()

    # =========================================================================
    # CHAPTER 1: INTRODUCTION
    # =========================================================================
    add_chapter_heading(doc, "CHAPTER 1", "INTRODUCTION")

    add_section_heading(doc, "1.1 Background")
    add_p(
        doc,
        "The exponential growth of digital book catalogs makes manual discovery inefficient for readers seeking stories "
        "matched to their personal interests. BookVerse resolves this problem by combining machine learning recommendation "
        "models with a production-ready web interface designed around real user workflows—account registration, reading "
        "preference onboarding, search with autocomplete suggestions, wishlist curation, community reviews, analytics charts, "
        "and administrator catalog management."
    )

    add_section_heading(doc, "1.1.1 Collaborative Filtering (CF)", level=2)
    add_p(
        doc,
        "Collaborative Filtering uncovers latent preference patterns shared across readers by factorizing historical "
        "user–book ratings via 50-component Truncated SVD alongside Item-Based Cosine Nearest Neighbours (KNN). It excels "
        "at discovering unexpected cross-genre recommendations valued by readers with overlapping rating histories."
    )

    add_section_heading(doc, "1.1.2 Content-Based Learning (CBF)", level=2)
    add_p(
        doc,
        "Content-Based Filtering represents every book as an L2-normalized 6,960-term TF-IDF vector derived from book "
        "titles, authors, and cleaned Goodreads community tags. User taste centroids blend positively rated books (>= 4.0) "
        "with explicit onboarding preferences (favourite genres, authors, and reading interests), resolving cold-start discovery."
    )

    add_section_heading(doc, "1.1.3 User Behaviour Analytics & Hybrid Fusion", level=2)
    add_p(
        doc,
        "Implicit reading actions—book views, clicks, searches, wishlists, ratings, and reviews—reveal immediate intent "
        "before formal ratings accumulate. BookVerse assigns domain-calibrated event weights decayed exponentially over time "
        "(30-day half-life) and merges CF, CBF, and BEH using independently min-max normalized [0, 1] fusion weights."
    )

    add_section_heading(doc, "1.2 Identified Issues / Research Gaps")
    add_bullet(doc, "Matrix Sparsity & Cold-Start Bottleneck: ", "Across 53,424 users and 10,000 books in Goodbooks-10k, >98.8% of matrix cells are unobserved, leaving new accounts without CF factors.")
    add_bullet(doc, "Disconnected Academic Prototypes: ", "Most student projects stop at offline notebooks and lack real authentication, multi-user isolation, preference onboarding, or full CRUD persistence.")
    add_bullet(doc, "Popularity Bias & Static Signals: ", "Non-personalized popularity algorithms promote generic bestsellers while ignoring fresh search queries, wishlists, and recency drift.")

    add_section_heading(doc, "1.3 Objective and Scope")
    add_bullet(doc, "Hybrid Recommendation Pipeline: ", "Train and benchmark Truncated SVD + Item-KNN CF, TF-IDF CBF, exponential time-decayed Behaviour Analytics, and Hybrid Fusion.")
    add_bullet(doc, "Leakage-Free Empirical Evaluation: ", "Perform 80/10/10 per-user splitting, validation-only grid search (optimal 0.70/0.20/0.10), ablation analysis, and cold-start cohort evaluation.")
    add_bullet(doc, "Full-Stack Product Platform: ", "Deliver JWT-authenticated user onboarding, debounced search, private wishlists, rating/review upserts, dynamic SVG analytics charts, RBAC admin CRUD, and dual-mode GitHub Pages static deployment.")

    add_section_heading(doc, "1.4 Project Report Organization")
    add_p(
        doc,
        "Chapter 2 surveys prior recommender systems literature. Chapter 3 documents every framework, library, database "
        "schema, ML formulation, and architectural component used to build BookVerse. Chapter 4 reports held-out test "
        "benchmarks, cold-start gains, and the 15-case automated verification suite. Chapter 5 presents conclusions and "
        "future enhancements."
    )
    doc.add_page_break()

    # =========================================================================
    # CHAPTER 2: LITERATURE REVIEW
    # =========================================================================
    add_chapter_heading(doc, "CHAPTER 2", "LITERATURE REVIEW")

    add_section_heading(doc, "2.1 Collaborative Filtering and Matrix Factorization")
    add_p(
        doc,
        "Sarwar et al. [1] proved that item–item cosine similarities scale reliably across millions of interactions while "
        "improving stability over user–user neighborhoods. Koren, Bell, and Volinsky [2] established matrix factorization "
        "using low-rank latent embeddings as an accurate and computationally compact framework for large rating matrices."
    )

    add_section_heading(doc, "2.2 Content-Based Learning and TF-IDF Representations")
    add_p(
        doc,
        "Grounded in vector-space retrieval by Salton and Buckley [3], Lops et al. [4] showed that TF-IDF term weighting "
        "over book metadata and user-contributed tags builds expressive semantic item vectors capable of matching new "
        "readers immediately via profile-centroid cosine similarity."
    )

    add_section_heading(doc, "2.3 Implicit Telemetry and Exponential Time Decay")
    add_p(
        doc,
        "Hu, Koren, and Volinsky [6] and Rendle et al. [5] formalized confidence-weighted learning from implicit feedback. "
        "Ding and Li [7] demonstrated that exponential recency weighting prioritizes recent browsing signals and mitigates "
        "preference drift across evolving user sessions."
    )

    add_section_heading(doc, "2.4 Weighted & Switching Hybrid Systems")
    add_p(
        doc,
        "Burke [8] taxonomy highlights how combining weighted signal normalization with switching cold-start routing retains "
        "CF precision for mature profiles while delegating cold-start personalization cleanly to Content-Based preferences "
        "and trending behavioural signals."
    )

    add_section_heading(doc, "2.5 Summary")
    add_p(
        doc,
        "BookVerse bridges academic recommender benchmarking and consumer software engineering by uniting empirical validation, "
        "SQLite relational persistence, JWT session isolation, and explainable multi-signal UI flows within one coherent platform."
    )
    doc.add_page_break()

    # =========================================================================
    # CHAPTER 3: PROPOSED METHODOLOGY & COMPLETE IMPLEMENTATION STACK
    # =========================================================================
    add_chapter_heading(doc, "CHAPTER 3", "PROPOSED METHODOLOGY & TOOLS USED")

    add_section_heading(doc, "3.1 System Architecture Overview")
    add_p(
        doc,
        "BookVerse implements a modular four-tier architecture integrating offline dataset preparation, parallel ML scoring "
        "models, weighted hybrid fusion with cold-start adaptation, SQLAlchemy 2.0 ORM database persistence, PyJWT role-based "
        "FastAPI routers, and dual frontend interfaces (Web SPA + Streamlit). Figure 3.1 depicts the complete architecture."
    )
    add_figure(
        doc,
        FIGURES_DIR / "system_architecture.png",
        "Figure 3.1: Full-Stack System Architecture of BookVerse Hybrid Recommendation Platform",
        width_in=6.1,
    )

    add_section_heading(doc, "3.2 Technology Stack & Components Used to Build BookVerse")
    add_p(
        doc,
        "Table 3.1 summarizes every programming language, framework, Python package (verified exact installed versions from "
        "requirements.txt and runtime metadata), database engine, visualization library, and deployment tool used across "
        "backend, machine learning, frontend, testing, and CI/CD."
    )
    tech_rows = [
        ("Core Runtime & Language", "Python 3.13.5", "Backend API, ML training pipelines, database scripts & QA tests"),
        ("REST API & ASGI Server", "FastAPI 0.131.0, Uvicorn 0.41.0, Pydantic 2.12.5", "Modular REST routers (/api/auth, books, recommendations, interactions, admin)"),
        ("ORM & Relational DB", "SQLAlchemy 2.0.46 + SQLite 3 (recsys.db)", "Non-destructive schema migration, FK enforcement, unique wishlist & rating constraints"),
        ("Security & Auth", "PyJWT 2.13.0, Passlib 1.7.4, bcrypt 4.0.1, PBKDF2-HMAC", "HS256 JWT tokens, salted SHA-256 password hashes & admin RBAC enforcement"),
        ("ML & Matrix Compute", "scikit-learn 1.7.1, SciPy 1.16.1, NumPy 2.2.6, Pandas 2.3.1, Joblib 1.5.1", "TruncatedSVD, NearestNeighbors, TfidfVectorizer, CSR sparse matrices, Parquet I/O"),
        ("Secondary UI & Plots", "Streamlit 1.48.1, Plotly 6.5.1, Matplotlib 3.10.5", "Companion dashboard (app/app.py) and offline benchmark figure generation"),
        ("Web Frontend", "HTML5, CSS3, Vanilla ES6 JS + Inline SVG Charts", "Responsive light/dark BookVerse UI, autocomplete search, onboarding, SVG analytics"),
        ("Testing & Docs", "FastAPI TestClient, python-docx, Node syntax check", "15-case automated end-to-end suite (test_full_product.py) & NIET Word generator"),
        ("Deployment & CI/CD", "GitHub Actions, GitHub Pages, Static JSON Edge Exporter, Docker", "CI compile/asset check & free zero-backend static preview via static_data/*.json"),
    ]
    add_styled_table(
        doc,
        ["Layer / Category", "Technologies & Exact Versions Used", "Role in BookVerse"],
        tech_rows,
        col_widths=[1.45, 2.35, 2.2],
        font_size=9.5,
    )

    add_section_heading(doc, "3.3 Dataset Description & Preprocessing (src/prepare_data.py)")
    add_p(
        doc,
        "The recommendation models operate on the Goodbooks-10k dataset [9] (books.csv, ratings.csv, book_tags.csv, tags.csv, "
        "to_read.csv). After deduplication, noise-tag removal, and iterative 5-core filtering across 53,424 users and 10,000 "
        "books, 500 users form a cold-start cohort (retaining exactly 2 ratings in training) while remaining warm users undergo "
        "a reproducible per-user 80/10/10 Train/Val/Test split with random seed 42."
    )
    ds_rows = [
        ("Catalog Books (books_clean.parquet)", "10,000", "Cleaned metadata + top-10 informative tags + combined_text"),
        ("Training Ratings (ratings_train.parquet)", "4,716,815", "53,424 users (80% warm + 2 ratings per cold user)"),
        ("Validation Ratings (ratings_val.parquet)", "589,589", "Strictly used for validation-only weight tuning (alpha, beta, gamma)"),
        ("Held-Out Test Split (ratings_test.parquet)", "615,898", "Unbiased evaluation benchmark for standalone and hybrid models"),
        ("Cold-Start Test Split (ratings_cold_users.parquet)", "54,177", "500 held-out users evaluated with <5 training ratings"),
        ("Simulated Telemetry (simulated_events.parquet)", "1,106,901", "Synthesized 90-day view/click/wishlist/high_rating event baseline"),
    ]
    add_styled_table(doc, ["Dataset Artifact", "Record Count", "Role in Pipeline"], ds_rows, col_widths=[2.45, 1.05, 2.5])

    add_section_heading(doc, "3.4 Recommendation Engines & Mathematical Formulations")
    add_section_heading(doc, "3.4.1 Bayesian Popularity Baseline (src/popularity.py)", level=2)
    add_p(
        doc,
        "Computes WR(b) = (v / (v + m)) * R + (m / (v + m)) * C, preventing obscure books with very few votes from "
        "outranking widely validated titles (v = ratings_count, R = mean rating, C = global mean, m = 70th vote percentile)."
    )

    add_section_heading(doc, "3.4.2 Collaborative Filtering Engine (src/cf.py)", level=2)
    add_p(
        doc,
        "Uses scipy.sparse CSR interaction matrices factorized via TruncatedSVD (n_components = 50, seed = 42) into dense "
        "user factors U and item factors V^T for millisecond dot-product candidate scoring, paired with Item-Based Cosine "
        "NearestNeighbors (n_neighbors = 30, brute-force cosine metric) to power item–item similarity recommendations."
    )

    add_section_heading(doc, "3.4.3 Content-Based Filtering & Preference Centroids (src/cbf.py, src/engine_state.py)", level=2)
    add_p(
        doc,
        "TfidfVectorizer (max_features = 10,000 cap -> 6,960 active vocabulary terms, min_df = 2, max_df = 0.8, English "
        "stop words stripped) transforms concatenated book metadata (title + authors + top_tags) into L2-normalized sparse "
        "document vectors. In production, sync_user_cbf_profile() dynamically fuses positively rated books (>= 4.0) with the "
        "user's onboarding preferences (favourite genres, authors, and reading interests) so new registered accounts receive "
        "tailored semantic picks immediately after onboarding."
    )

    add_section_heading(doc, "3.4.4 Behaviour Analytics & Time Decay (src/behaviour.py, src/config.py)", level=2)
    add_p(
        doc,
        "Notice: Goodbooks-10k omits production clickstream timestamps; offline seed events were simulated over 90 days "
        "(marked is_simulated = 1), whereas all live BookVerse user interactions store real timestamps (is_simulated = 0). "
        "Each interaction decays exponentially via W_eff = W_base * exp(-ln(2)/30 * days_ago) with configured signal weights "
        "summarized in Table 3.3 and visualized in Figure 3.2."
    )
    hp_rows = [
        ("Random Seed / Per-User Data Split", "42 / 80% Train, 10% Val, 10% Test (5-core filter)"),
        ("CF Architecture", "Truncated SVD (50 factors) + Item-KNN Cosine (30 neighbours)"),
        ("CBF Feature Space", "TF-IDF (6,960 features from title + authors + top-10 tags)"),
        ("Event Weights (src/config.py)", "view=0.8, click=1.5, search=1.5, rating=2.5, wishlist=4.0, review=4.5, high_rating=5.0"),
        ("Recency Decay & Trending Window", "Exponential half-life = 30.0 days / 14-day rolling velocity"),
        ("Hybrid Fusion Configuration", "Validation Optimal = 0.70 CF / 0.20 CBF / 0.10 BEH | Live UI Default = 0.40 / 0.40 / 0.20"),
    ]
    add_styled_table(doc, ["Model / Pipeline Configuration", "Value & Parameters"], hp_rows, col_widths=[2.5, 3.5])
    add_figure(
        doc,
        FIGURES_DIR / "time_decay_curve.png",
        "Figure 3.2: Exponential Recency Decay Curves Across Behavioral Signal Weights (90-Day Window)",
        width_in=5.8,
    )

    add_section_heading(doc, "3.5 Relational ORM Database, Security & Web Architecture")
    add_p(
        doc,
        "Backend data integrity is enforced via SQLAlchemy 2.0 ORM (src/models_db.py) and modular helper operations "
        "(src/db_ops.py) over SQLite (recsys.db) with foreign keys enabled. Table 3.4 summarizes the seven relational tables."
    )
    db_rows = [
        ("users", "user_id (PK), username, display_name, email (unique), password_hash (PBKDF2), role ('user'|'admin'), created_at"),
        ("books", "book_id (PK), title, authors, average_rating, ratings_count, image_url, top_tags, original_publication_year, description"),
        ("ratings", "user_id (PK), book_id (PK), rating (1.0–5.0) — prevents duplicate user/book ratings via upsert"),
        ("reviews", "review_id (PK), user_id, book_id, author_name, rating, comment, created_at"),
        ("wishlist", "wishlist_id (PK), user_id, book_id, created_at — strict UniqueConstraint(user_id, book_id)"),
        ("user_preferences", "user_id (PK, FK->users), favourite_genres, favourite_authors, preferred_categories, reading_interests, onboarding_completed"),
        ("events", "event_id (PK), user_id, book_id, event_type, weight, timestamp, days_ago, is_simulated, metadata_text"),
    ]
    add_styled_table(doc, ["SQLite / ORM Table", "Key Columns & Integrity Rules"], db_rows, col_widths=[1.45, 4.55], font_size=9.5)
    add_p(
        doc,
        "Frontend responsiveness is implemented without heavy client bundles using modular HTML5/CSS3/ES6 JS paired with "
        "interactive inline SVG charts for Genre Affinity and Reading Activity in the user dashboard, light/dark themes, "
        "debounced (240 ms) autocomplete search suggestions, and automatic failover to Static Edge JSON bundles for free "
        "hosting on GitHub Pages."
    )
    doc.add_page_break()

    # =========================================================================
    # CHAPTER 4: RESULTS AND VERIFICATION
    # =========================================================================
    add_chapter_heading(doc, "CHAPTER 4", "RESULTS AND DISCUSSION")

    add_section_heading(doc, "4.1 Evaluation Protocol & Metrics")
    add_p(
        doc,
        "Offline evaluation (src/evaluate.py) measures rating prediction RMSE/MAE and ranking performance (Precision@K, "
        "Recall@K, NDCG@K, MAP@K for K in {5, 10, 20}) strictly on the held-out TEST split across 500 sampled test users "
        "plus 300 sampled cold-start users (<5 historical ratings). All empirical tables below read directly from reports/results.csv."
    )

    add_section_heading(doc, "4.2 Collaborative Filtering Rating Prediction Error")
    rmse_val = results_df.loc[results_df["Model"] == "Collaborative Filtering (CF)", "RMSE"].values[0]
    mae_val = results_df.loc[results_df["Model"] == "Collaborative Filtering (CF)", "MAE"].values[0]
    add_styled_table(
        doc,
        ["Model", "Metric", "Test Value", "Observation"],
        [
            ("Collaborative Filtering (SVD)", "RMSE", f"{rmse_val:.4f}", "Evaluated on explicit held-out test ratings"),
            ("Collaborative Filtering (SVD)", "MAE", f"{mae_val:.4f}", "Latent SVD reconstruction error"),
        ],
        col_widths=[2.1, 0.9, 1.0, 2.0],
    )

    add_section_heading(doc, "4.3 Main Ranking Performance Comparison")
    main_models = results_df.iloc[:5]
    main_rows = [
        [
            r["Model"],
            f"{r['P@5']:.4f}",
            f"{r['NDCG@5']:.4f}",
            f"{r['P@10']:.4f}",
            f"{r['R@10']:.4f}",
            f"{r['NDCG@10']:.4f}",
            f"{r['MAP@10']:.4f}",
            f"{r['NDCG@20']:.4f}",
            f"{r['R@20']:.4f}",
        ]
        for _, r in main_models.iterrows()
    ]
    add_styled_table(
        doc,
        ["Model", "P@5", "NDCG@5", "P@10", "R@10", "NDCG@10", "MAP@10", "NDCG@20", "R@20"],
        main_rows,
        col_widths=[1.8, 0.52, 0.55, 0.52, 0.52, 0.58, 0.55, 0.58, 0.52],
        font_size=9.5,
    )
    add_p(
        doc,
        "The validation-tuned Hybrid model leads every ranking metric across K=5, K=10, and K=20—improving NDCG@10 from "
        "0.0123 (Popularity) to 0.1700 (+1,282%), and outperforming standalone CF (0.1661), CBF (0.0802), and BEH (0.0434)."
    )
    add_figure(doc, FIGURES_DIR / "ranking_metrics_comparison.png", "Figure 4.1: Main Models Ranking Metrics Benchmark at K = 10", width_in=5.8)
    add_figure(doc, FIGURES_DIR / "k_sensitivity_ndcg.png", "Figure 4.2: NDCG Sensitivity Across Recommendation Cutoffs K in {5, 10, 20}", width_in=5.8)

    add_section_heading(doc, "4.4 Component Ablation Study")
    ab_models = results_df.iloc[[4, 5, 6, 7]]
    ab_rows = [[r["Model"], f"{r['NDCG@5']:.4f}", f"{r['NDCG@10']:.4f}", f"{r['NDCG@20']:.4f}", f"{r['R@10']:.4f}"] for _, r in ab_models.iterrows()]
    add_styled_table(doc, ["Configuration", "NDCG@5", "NDCG@10", "NDCG@20", "Recall@10"], ab_rows, col_widths=[2.6, 0.85, 0.85, 0.85, 0.85])
    add_p(
        doc,
        "Removing CF causes a -34.6% drop in NDCG@10 (0.1700 to 0.1111), while removing CBF drops Recall@20 by -10.9% "
        "(0.2331 to 0.2078), demonstrating the necessity of combining latent collaborative affinity with semantic content."
    )
    add_figure(doc, FIGURES_DIR / "ablation_study.png", "Figure 4.3: Component Ablation Study Highlighting Signal Removal Impact", width_in=5.8)

    add_section_heading(doc, "4.5 Cold-Start Evaluation (Users with < 5 Ratings)")
    cold_models = results_df.iloc[8:]
    cold_rows = [[r["Model"], f"{r['P@10']:.4f}", f"{r['R@10']:.4f}", f"{r['NDCG@10']:.4f}", f"{r['MAP@10']:.4f}"] for _, r in cold_models.iterrows()]
    add_styled_table(doc, ["Cold-Start Strategy", "P@10", "R@10", "NDCG@10", "MAP@10"], cold_rows, col_widths=[2.6, 0.85, 0.85, 0.85, 0.85])
    add_p(
        doc,
        "On cold-start readers with fewer than 5 training ratings, Hybrid Cold-Start reaches NDCG@10 = 0.2956 (+313% over "
        "Cold-Start Popularity 0.0716 and +41.4% over standalone Content-Based Filtering 0.2091)."
    )
    add_figure(doc, FIGURES_DIR / "cold_start_comparison.png", "Figure 4.4: Cold-Start Users (<5 Ratings) Performance Benchmark", width_in=5.8)

    add_section_heading(doc, "4.6 Full-Stack System Verification (15/15 End-to-End Test Suite)")
    add_p(
        doc,
        "Beyond offline ML benchmarking, src/test_full_product.py and src/verify_bookverse.py exercise real HTTP FastAPI "
        "TestClient requests, SQLite row persistence (with automatic test cleanup), JWT RBAC checks, XSS/SQLi input hardening, "
        "and frontend JS-to-HTML handler integrity. All 15 tests passed with zero failures."
    )
    qa_rows = [
        ("TEST 1–2: Registration & JWT Login", "PBKDF2 hashing, duplicate email 409, weak password 422, 401 guards", "PASS"),
        ("TEST 3: Onboarding & Preferences", "Genre/author/interest persistence + instant CBF seed vector activation", "PASS"),
        ("TEST 4–5: Explorer & Book Details", "Search autocomplete, rating/popularity sort, pagination, author_books", "PASS"),
        ("TEST 6–7: Reviews, Wishlist & Events", "Unique rating upsert, persistent reviews, unique wishlist, weighted logs", "PASS"),
        ("TEST 8: Adaptive Hybrid Engine", "CF/CBF/BEH & 0.40/0.40/0.20 fusion shifting + rated-book exclusion", "PASS"),
        ("TEST 9–10: Analytics & Password Rotation", "Real DB KPIs/chart endpoints, live /api/stats & re-login persistence", "PASS"),
        ("TEST 11–12: Isolation & Admin RBAC", "User A/B wishlist separation, 403 cross-history block, Admin CRUD", "PASS"),
        ("TEST 13–15: Speed, Security & UI QA", "0.06s health/metrics/rec latency, parameterized SQLi check, Node JS check", "PASS"),
    ]
    add_styled_table(doc, ["Verification Suite Case", "Verified Behaviour & Assertions", "Status"], qa_rows, col_widths=[2.1, 3.1, 0.8], font_size=9.5)
    doc.add_page_break()

    # =========================================================================
    # CHAPTER 5: CONCLUSION AND FUTURE WORK
    # =========================================================================
    add_chapter_heading(doc, "CHAPTER 5", "CONCLUSION AND FUTURE WORK")

    add_section_heading(doc, "5.1 Conclusion")
    add_p(
        doc,
        "BookVerse demonstrates a complete, academically validated and engineering-complete Hybrid Book Recommendation "
        "System uniting Truncated SVD/Item-KNN Collaborative Filtering, TF-IDF Content-Based Filtering, and time-decayed "
        "Behaviour Analytics inside an authenticated FastAPI + SQLAlchemy/SQLite + Vanilla Web & Streamlit architecture. "
        "Validation grid search established optimal offline fusion weights (0.70/0.20/0.10) achieving NDCG@10 = 0.1700 "
        "and cold-start NDCG@10 = 0.2956 (+313% over popularity), while 15/15 automated full-stack tests verified "
        "multi-user data isolation, RBAC security, and real-time recommendation adaptation."
    )

    add_section_heading(doc, "5.2 Limitations & Architectural Scope")
    add_bullet(doc, "Simulated Seed Telemetry & Sparse Metadata: ", "Because Goodbooks-10k lacks raw clickstream timestamps and prose synopses, seed baseline events were synthesized over 90 days (explicitly separated from live user events), and missing prose synopses are generated cleanly from book tags and metadata.")
    add_bullet(doc, "Static Architecture Preserved: ", "To maintain clean compatibility with existing deployment workflows without rewriting into a Node build framework, frontend charts use lightweight inline SVG elements and CSS motion rather than Recharts/Framer Motion, and backend APIs use FastAPI rather than Flask.")
    add_bullet(doc, "GitHub Pages Static Mode Constraints: ", "GitHub Pages hosts static HTML/JS/JSON assets without a Python runtime, so visitors without the local FastAPI backend run Static Edge mode via localStorage while full SQLite/JWT features run against the Uvicorn server.")

    add_section_heading(doc, "5.3 Future Work")
    add_bullet(doc, "Dense Neural Retrieval (Two-Tower Models): ", "Augment TF-IDF metadata embeddings with Sentence-BERT / dense dual-encoder transformers trained via contrastive loss.")
    add_bullet(doc, "Incremental Online Factor Updates: ", "Stream live user star ratings directly into SVD user embeddings via online alternating least squares without batch retraining.")
    add_bullet(doc, "Cloud Database Migration: ", "Point SQLAlchemy ENGINE_URL from SQLite to managed PostgreSQL for multi-instance cloud container autoscaling.")
    doc.add_page_break()

    # =========================================================================
    # REFERENCES
    # =========================================================================
    add_p(doc, "REFERENCES", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=14)
    refs = [
        "[1] B. Sarwar, G. Karypis, J. Konstan, and J. Riedl, \"Item-based collaborative filtering recommendation algorithms,\" in Proc. 10th Int. Conf. World Wide Web (WWW), pp. 285–295, 2001.",
        "[2] Y. Koren, R. Bell, and C. Volinsky, \"Matrix factorization techniques for recommender systems,\" Computer, vol. 42, no. 8, pp. 30–37, Aug. 2009.",
        "[3] G. Salton and C. Buckley, \"Term-weighting approaches in automatic text retrieval,\" Information Processing & Management, vol. 24, no. 5, pp. 513–523, 1988.",
        "[4] P. Lops, M. de Gemmis, and G. Semeraro, \"Content-based recommender systems: State of the art and trends,\" in Recommender Systems Handbook, Springer, pp. 73–105, 2011.",
        "[5] S. Rendle, C. Freudenthaler, Z. Gantner, and L. Schmidt-Thieme, \"BPR: Bayesian personalized ranking from implicit feedback,\" in Proc. UAI, pp. 452–461, 2009.",
        "[6] Y. Hu, Y. Koren, and C. Volinsky, \"Collaborative filtering for implicit feedback datasets,\" in Proc. IEEE ICDM, pp. 263–272, 2008.",
        "[7] Y. Ding and X. Li, \"Time weight collaborative filtering,\" in Proc. 14th ACM CIKM, pp. 485–492, 2005.",
        "[8] R. Burke, \"Hybrid recommender systems: Survey and experiments,\" User Modeling and User-Adapted Interaction, vol. 12, no. 4, pp. 331–370, 2002.",
        "[9] Z. Zajac, \"Goodbooks-10k: A new dataset for book recommendations,\" GitHub Repository, 2017. Available: https://github.com/zygmuntz/goodbooks-10k",
        "[10] K. Järvelin and J. Kekäläinen, \"Cumulated gain-based evaluation of IR techniques,\" ACM Trans. Information Systems, vol. 20, no. 4, pp. 422–446, 2002.",
        "[11] F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
        "[12] S. Ramirez, \"FastAPI: Modern, fast web framework for building APIs with Python,\" 2018. Available: https://fastapi.tiangolo.com",
    ]
    for ref in refs:
        add_p(doc, ref, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=11.5, line_spacing=1.35, space_after=6)
    doc.add_page_break()

    # =========================================================================
    # APPENDICES
    # =========================================================================
    add_p(doc, "APPENDICES", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=12)
    add_section_heading(doc, "Appendix A: Pipeline, Server & Test Commands")
    add_p(
        doc,
        "python src/prepare_data.py              # Clean Goodbooks-10k, 80/10/10 split & seed events\n"
        "python src/cf.py                        # Train Truncated SVD (50) + Item-KNN model\n"
        "python src/cbf.py                       # Train TF-IDF (6,960 terms) & taste centroids\n"
        "python src/behaviour.py                 # Build indexed SQLite DB & decay engine\n"
        "python src/hybrid.py                    # Validation grid search for hybrid weights\n"
        "python src/evaluate.py                  # Generate results.csv & evaluation figures\n"
        "python src/test_full_product.py         # Run 15-case end-to-end verification suite\n"
        "python -m uvicorn src.api:app --host 127.0.0.1 --port 8000\n"
        "python -m streamlit run app/app.py --server.port 8501",
        align=WD_ALIGN_PARAGRAPH.LEFT,
        size=10.0,
        line_spacing=1.25,
        space_after=12,
    )

    add_section_heading(doc, "Appendix B: Complete Modular FastAPI REST Endpoints")
    api_rows = [
        ("POST /api/auth/register & /login", "Account creation (409 on duplicate), PBKDF2 hash & HS256 JWT token"),
        ("GET / PUT /api/auth/profile, PUT /password", "Protected profile management, onboarding preferences & password rotation"),
        ("GET /api/stats", "Live SQLite row statistics (books, users, genres, ratings, interactions)"),
        ("GET /api/books, /books/search, /books/trending", "Paginated browsing, 240 ms autocomplete suggestions & rating/popularity sorting"),
        ("GET /api/books/{id}", "Synopsis, 5-star histogram, community reviews, author_books & CF/CBF twins"),
        ("GET /api/recommendations/{mode}", "Dedicated /hybrid, /collaborative, /content-based & /behaviour recommenders"),
        ("GET/POST/DELETE /api/wishlist, POST /ratings, /reviews", "User-isolated wishlist, upsertable ratings & persistent reviews"),
        ("GET /api/analytics/dashboard, /genres, /activity", "Personalized KPIs and chart data computed directly from SQLite"),
        ("GET /api/admin/dashboard, POST/PUT/DELETE /admin/books", "Strict admin-only platform monitoring and book catalog CRUD"),
    ]
    add_styled_table(doc, ["Endpoint Route Group", "Functionality"], api_rows, col_widths=[2.6, 3.4], font_size=9.5)
    doc.add_page_break()

    # =========================================================================
    # LIST OF PUBLICATIONS, CURRICULUM VITAE & PLAGIARISM REPORT
    # =========================================================================
    add_p(doc, "LIST OF PUBLICATIONS", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=14)
    add_p(
        doc,
        "[1] [NAME OF STUDENT], [Name of Supervisor], \"BookVerse: Hybrid Book Recommendation using Collaborative Filtering, "
        "Content-Based Learning and Time-Decayed User Behaviour Analytics,\" [Journal / Conference Name], [Year / Status: Communicated].",
        size=12,
        line_spacing=1.5,
        space_after=30,
    )

    add_p(doc, "CURRICULUM VITAE", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=12)
    cv_rows = [
        ("Name", "[NAME OF STUDENT]"),
        ("Enrollment / Roll No.", "[XXXXXXXXXXXXX]"),
        ("Program & Branch", "B. Tech. ([Department Name]), NIET Greater Noida (AKTU, Lucknow)"),
        ("Email", "[student-email@example.com]"),
        ("GitHub Repository", "https://github.com/SUBRAT-24/Book_Recommendation"),
        ("Core Technologies Used", "Python 3.13, FastAPI, SQLAlchemy ORM, SQLite, PyJWT, scikit-learn, SciPy, Pandas, Streamlit, HTML5/CSS3/JS/SVG"),
        ("Project Focus", "Hybrid Recommender Systems, Information Retrieval, Full-Stack ML Engineering"),
    ]
    add_styled_table(doc, ["Field", "Details"], cv_rows, col_widths=[1.8, 4.2])
    doc.add_page_break()

    add_p(doc, "PLAGIARISM REPORT", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=24)
    add_p(
        doc,
        "[Attach Official University-Approved Plagiarism / Similarity Index Summary Sheet (e.g., Turnitin / DrillBit) "
        "Confirming Compliance Within AKTU / NIET Prescribed Thresholds.]",
        align=WD_ALIGN_PARAGRAPH.CENTER,
        size=12,
        italic=True,
        space_after=72,
    )
    add_p(
        doc,
        "(Signature of the Candidate)\nName: [NAME OF STUDENT]\nEnrollment No.: [XXXXXXXXXXXXX]",
        align=WD_ALIGN_PARAGRAPH.RIGHT,
        size=12,
        bold=True,
        line_spacing=1.5,
    )

    os.makedirs(REPORTS_DIR, exist_ok=True)
    doc.save(DOCX_OUT)
    print(f"Saved complete NIET/AKTU Project Report Word document to: {DOCX_OUT}")

    md_text = f"""# {PROJECT_TITLE}

**Institute:** Noida Institute of Engineering and Technology (An Autonomous Institute of AKTU, Lucknow)  
**Degree:** B. Tech. in [DEPARTMENT NAME]  
**Author:** [NAME OF STUDENT] (Enrollment No.: [XXXXXXXXXXXXX])  
**Supervisor:** Prof. (Dr.) [NAME OF SUPERVISOR]  

> Submission-ready Microsoft Word document (with official NIET & AKTU logos, Times New Roman 12pt formatting, embedded figures, and complete tables):  
> `reports/BTech_Project_Report_Book_Recommendation.docx`

---

## 1. What Was Used to Build BookVerse (Complete Technology Stack)

| Layer | Technology / Library | Exact Version | Purpose |
| :--- | :--- | :--- | :--- |
| Language | Python | `3.13.5` | Backend REST API, ML pipelines, ORM, automated tests & report generation |
| Web Backend | FastAPI + Uvicorn + Pydantic | `0.131.0` / `0.41.0` / `2.12.5` | Modular API routers (`auth`, `books`, `recommendations`, `interactions`, `admin`) |
| Database & ORM | SQLite 3 + SQLAlchemy | `2.0.46` | Relational persistence across `users`, `books`, `ratings`, `reviews`, `wishlist`, `user_preferences`, `events` |
| Auth & Security | PyJWT + Passlib + bcrypt + PBKDF2 | `2.13.0` / `1.7.4` / `4.0.1` | HS256 JWT tokens, salted SHA-256 password hashing & admin RBAC |
| ML & Data Science | scikit-learn, SciPy, NumPy, Pandas, Joblib | `1.7.1` / `1.16.1` / `2.2.6` / `2.3.1` / `1.5.1` | 50-factor `TruncatedSVD`, Cosine `NearestNeighbors`, 6,960-term `TfidfVectorizer`, sparse CSR matrices |
| Visualization & Portal | Streamlit, Plotly, Matplotlib | `1.48.1` / `6.5.1` / `3.10.5` | Companion analytics portal (`app/app.py`) & high-DPI academic evaluation figures |
| Web Frontend | HTML5, CSS3, Vanilla ES6 JS, Inline SVG | Built-in | Responsive light/dark UI, onboarding, debounced search autocomplete & SVG analytics charts |
| Testing & Docs | FastAPI TestClient, python-docx, Node CLI | Verified | 15/15 integration test suite (`src/test_full_product.py`) & automated NIET Word export |
| CI/CD & Static Edge | GitHub Actions, GitHub Pages, Static JSON | `.github/workflows/ci-and-deploy.yml` | Free static edge hosting via pre-exported JSON snapshots (`frontend/static_data/`) |

---

## 2. Empirical Model Benchmark Summary (Held-Out Test Split)

- **Hybrid (Tuned Optimal: alpha=0.70, beta=0.20, gamma=0.10):** `NDCG@10 = 0.1700` (+1,282% over Popularity), `Recall@10 = 0.1620`, `Precision@10 = 0.1238`, `MAP@10 = 0.0830`, `NDCG@20 = 0.2007`, `Recall@20 = 0.2331`
- **Live Interactive Hybrid Default:** `alpha=0.40 (CF) + beta=0.40 (CBF) + gamma=0.20 (BEH)` (user-tunable in Model Insights)
- **Collaborative Filtering (CF):** `NDCG@10 = 0.1661`, `Recall@10 = 0.1546`, `RMSE = {rmse_val:.4f}`, `MAE = {mae_val:.4f}`
- **Content-Based Filtering (CBF):** `NDCG@10 = 0.0802`, `Recall@10 = 0.0824`
- **Behaviour Analytics (BEH):** `NDCG@10 = 0.0434`, `Recall@10 = 0.0457` (30-day half-life decay)
- **Popularity Baseline:** `NDCG@10 = 0.0123`, `Recall@10 = 0.0158`
- **Cold-Start Hybrid (<5 ratings):** `NDCG@10 = 0.2956` (+313% over Cold-Start Popularity `0.0716`)

---

## 3. Verification & Quality Assurance (15/15 PASS)

All 15 automated end-to-end test cases in `src/test_full_product.py` (Registration/409, JWT Login/401, Onboarding, Search/Sort/Pagination, Book Details/Author Books, Upsert Ratings/Reviews/Wishlist, Behaviour Events, CF/CBF/BEH/Hybrid, Real DB Dashboard Analytics, Password Rotation, Multi-User Isolation, Admin 403/CRUD, Latency 0.06s, SQLi/XSS checks, and Frontend Asset Bindings) plus `src/verify_bookverse.py` passed cleanly after final edits.
"""
    with open(MD_OUT, "w", encoding="utf-8") as f:
        f.write(md_text)
    print(f"Saved Markdown summary report to: {MD_OUT}")


if __name__ == "__main__":
    build_report()
