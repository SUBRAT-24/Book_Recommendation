"""
Generate Complete NIET / AKTU B.Tech Project Report (.docx & .md)
Follows the exact NIET Greater Noida (Autonomous Institute of AKTU, Lucknow) format:
Times New Roman 12pt, formal margins, single-spaced Abstract, 1.5-spaced chapters,
embedded high-resolution methodology & evaluation figures, empirical tables from reports/results.csv,
References, Appendices, List of Publications, Curriculum Vitae, and Plagiarism Report pages.
"""
import os
import sys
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
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

from src.config import EVALUATION_RESULTS_PATH, FIGURES_DIR, REPORTS_DIR

DOCX_OUT = REPORTS_DIR / "BTech_Project_Report_Book_Recommendation.docx"
MD_OUT = REPORTS_DIR / "Project_Report.md"


def generate_extra_figures() -> None:
    """Create Fig 3.1 (System Architecture Block Diagram) and Fig 3.2 (Exponential Decay Curve)."""
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Fig 3.1: System Architecture Block Diagram
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=220)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    def draw_box(x, y, w, h, title, subtitle, fc, ec):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=1.6
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0F172A")
        if subtitle:
            ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=7.8, color="#334155")

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#475569", lw=1.6))

    # Layer 1: Data & Storage
    draw_box(0.4, 5.1, 2.8, 0.95, "Goodbooks-10k Raw Data", "books, ratings, tags, to_read", "#EFF6FF", "#3B82F6")
    draw_box(3.8, 5.1, 2.7, 0.95, "prepare_data.py", "5-Core Filter & 80/10/10 Split", "#EFF6FF", "#3B82F6")
    draw_box(7.1, 5.1, 2.5, 0.95, "SQLite (recsys.db)", "Indexed Ratings & Telemetry", "#FEF3C7", "#D97706")
    draw_arrow(3.32, 5.58, 3.68, 5.58)
    draw_arrow(6.62, 5.58, 6.98, 5.58)

    # Layer 2: Three AI Engines + Baseline
    draw_box(0.3, 3.15, 2.2, 1.1, "Collaborative Filtering", "Truncated SVD (50) + KNN", "#EEF2FF", "#6366F1")
    draw_box(2.75, 3.15, 2.2, 1.1, "Content-Based (CBF)", "TF-IDF + Taste Centroids", "#ECFDF5", "#10B981")
    draw_box(5.2, 3.15, 2.2, 1.1, "Behaviour Engine", "30d Half-Life Time Decay", "#FFFBEB", "#F59E0B")
    draw_box(7.65, 3.15, 2.05, 1.1, "Popularity Baseline", "Bayesian Weighted Score", "#F8FAFC", "#64748B")

    draw_arrow(4.6, 4.98, 1.4, 4.37)
    draw_arrow(5.15, 4.98, 3.85, 4.37)
    draw_arrow(8.35, 4.98, 6.3, 4.37)
    draw_arrow(5.5, 4.98, 8.65, 4.37)

    # Layer 3: Hybrid Fusion
    draw_box(1.5, 1.65, 7.0, 0.95,
             "Hybrid Recommender Fusion (alpha=0.70, beta=0.20, gamma=0.10)",
             "Min-Max [0,1] Scaling | Validation Grid Search | Cold-Start Routing (alpha=0)",
             "#F5F3FF", "#7C3AED")
    draw_arrow(1.4, 3.03, 2.8, 2.72)
    draw_arrow(3.85, 3.03, 4.2, 2.72)
    draw_arrow(6.3, 3.03, 5.8, 2.72)
    draw_arrow(8.65, 3.03, 7.2, 2.72)

    # Layer 4: Serving & Evaluation
    draw_box(0.5, 0.25, 2.7, 0.9, "FastAPI Backend (src/api.py)", "REST Endpoints + Swagger Docs", "#ECFEFF", "#0891B2")
    draw_box(3.65, 0.25, 2.8, 0.9, "BookMind Neural Studio UI", "Animated SPA + Streamlit App", "#FDF2F8", "#DB2777")
    draw_box(6.9, 0.25, 2.6, 0.9, "Evaluation Pipeline", "NDCG, Recall, MAP, Ablation", "#F0FDF4", "#16A34A")

    draw_arrow(3.2, 1.53, 1.85, 1.27)
    draw_arrow(5.0, 1.53, 5.05, 1.27)
    draw_arrow(6.8, 1.53, 8.2, 1.27)

    plt.title("System Architecture of the Hybrid Book Recommendation Engine", fontsize=12, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "system_architecture.png", dpi=220)
    plt.close()

    # Fig 3.2: Exponential Time-Decay Curve
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200)
    days = np.linspace(0, 90, 200)
    lam = np.log(2) / 30.0
    mult = np.exp(-lam * days)

    for label, base_w, col in [
        ("High Rating (>=4★): base=5.0", 5.0, "#6366F1"),
        ("Wishlist (to_read): base=4.0", 4.0, "#10B981"),
        ("Click Event: base=2.0", 2.0, "#F59E0B"),
        ("View Event: base=1.0", 1.0, "#64748B"),
    ]:
        ax.plot(days, base_w * mult, label=label, linewidth=2.2, color=col)

    ax.axvline(30, color="#EF4444", linestyle="--", linewidth=1.3, label="Half-Life (t = 30 days, 0.5x)")
    ax.axvline(14, color="#8B5CF6", linestyle=":", linewidth=1.4, label="Trending Window (14 days)")
    ax.set_title("Exponential Recency Decay Across Behavioral Event Weights (90-Day Window)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Days Elapsed Since Interaction (t)", fontsize=10)
    ax.set_ylabel("Effective Decayed Signal Weight", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")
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
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Page ")
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls('w'))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls('w'))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls('w'))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls('w'))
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


def add_p(doc: Document, text="", align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=12, bold=False, italic=False,
          line_spacing=1.5, space_after=6, space_before=0, color=RGBColor(0, 0, 0)):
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
    p.paragraph_format.space_before = Pt(12)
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


def add_styled_table(doc: Document, headers: list, rows: list, col_widths: list = None):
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
        style_run(r, size=10.5, bold=True, color=RGBColor(255, 255, 255))

    for r_idx, row in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        is_hybrid = any("Hybrid" in str(x) for x in row)
        if is_hybrid:
            bg = "EEF2FF"
        for c_idx, val in enumerate(row):
            set_cell_shading(cells[c_idx], bg)
            p = cells[c_idx].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.space_before = Pt(2)
            r = p.add_run(str(val))
            style_run(r, size=10, bold=is_hybrid)

    if col_widths:
        for row in table.rows:
            for idx, w in enumerate(col_widths):
                row.cells[idx].width = Inches(w)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.0):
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

    doc = Document()

    # Base Normal style: Times New Roman 12pt
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12)

    # Page Setup (A4 / Letter standard NIET margins: 1.25" left binding, 1.0" others)
    sec = doc.sections[0]
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.25)
    sec.right_margin = Inches(1.0)
    add_page_number_footer(sec)

    PROJECT_TITLE = (
        "HYBRID BOOK RECOMMENDATION USING COLLABORATIVE FILTERING, "
        "CONTENT-BASED LEARNING AND USER BEHAVIOUR ANALYTICS"
    )

    # =========================================================================
    # PAGE 1: TITLE PAGE (NIET / AKTU FORMAT)
    # =========================================================================
    add_p(doc, PROJECT_TITLE, align=WD_ALIGN_PARAGRAPH.CENTER, size=15, bold=True, space_before=12, space_after=18,
          color=RGBColor(30, 27, 75))
    add_p(doc, "A Project Report Submitted\nIn Partial Fulfillment of the Requirements\nfor the Degree of",
          align=WD_ALIGN_PARAGRAPH.CENTER, size=12, line_spacing=1.4, space_after=10)
    add_p(doc, "B. TECH.\nin\n[DEPARTMENT NAME / COMPUTER SCIENCE & ENGINEERING]",
          align=WD_ALIGN_PARAGRAPH.CENTER, size=13, bold=True, line_spacing=1.3, space_after=14)
    add_p(doc, "by", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, italic=True, space_after=6)
    add_p(doc, "SUBRAT KUMAR\n(Enrollment No. : [XXXXXXXXXXXXX])",
          align=WD_ALIGN_PARAGRAPH.CENTER, size=13, bold=True, line_spacing=1.3, space_after=16)
    add_p(doc, "Under the Supervision of\nProf. (Dr.) [NAME OF SUPERVISOR]\n[Designation], [Department]",
          align=WD_ALIGN_PARAGRAPH.CENTER, size=12, bold=True, line_spacing=1.35, space_after=18)

    add_p(doc, "NOIDA INSTITUTE OF ENGINEERING AND TECHNOLOGY\n(An Autonomous Institute of AKTU, Lucknow)",
          align=WD_ALIGN_PARAGRAPH.CENTER, size=13, bold=True, line_spacing=1.25, space_after=14,
          color=RGBColor(153, 27, 27))

    # Logo Placeholder Table matching NIET + AKTU side-by-side layout
    logo_tbl = doc.add_table(rows=1, cols=2)
    logo_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    c0, c1 = logo_tbl.rows[0].cells
    p0 = c0.paragraphs[0]; p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(p0.add_run("[Insert NIET Greater Noida Logo]"), size=10, italic=True, color=RGBColor(100, 116, 139))
    p1 = c1.paragraphs[0]; p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(p1.add_run("[Insert AKTU Lucknow Logo]"), size=10, italic=True, color=RGBColor(100, 116, 139))

    add_p(doc, "\nto the\nFaculty of [Department Name]\nDR. A.P.J. ABDUL KALAM TECHNICAL UNIVERSITY, LUCKNOW\n[Month, Year]",
          align=WD_ALIGN_PARAGRAPH.CENTER, size=12, bold=True, line_spacing=1.35, space_before=18)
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
        size=12, line_spacing=1.5, space_after=12
    )
    add_p(
        doc,
        "I affirm that no portion of my work is plagiarized, and the experiments and results reported in the report "
        "are not manipulated. In the event of a complaint of plagiarism and the manipulation of the experiments and "
        "results, I shall be fully responsible and answerable.",
        size=12, line_spacing=1.5, space_after=36
    )
    add_p(
        doc,
        "Name               :  [NAME OF STUDENT]\n"
        "Roll Number   :  [XXXXXXXXXXXXX]\n"
        "Branch            :  [DEPARTMENT / BRANCH]\n\n"
        "                                                                                                (Candidate Signature)",
        align=WD_ALIGN_PARAGRAPH.LEFT, size=12, bold=True, line_spacing=1.5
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
        size=12, line_spacing=1.5, space_after=48
    )

    sig_tbl = doc.add_table(rows=1, cols=2)
    sig_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    sc0, sc1 = sig_tbl.rows[0].cells
    sp0 = sc0.paragraphs[0]; sp0.alignment = WD_ALIGN_PARAGRAPH.LEFT
    style_run(sp0.add_run(
        "Signature\n([Name of Supervisor])\n([Designation])\n([Department])\nNIET Greater Noida\nDate: ____________"
    ), size=11.5, bold=True)
    sp1 = sc1.paragraphs[0]; sp1.alignment = WD_ALIGN_PARAGRAPH.LEFT
    style_run(sp1.add_run(
        "Signature\n([Name of Co-Supervisor])\n([Designation])\n([Department])\nNIET Greater Noida\nDate: ____________"
    ), size=11.5, bold=True)
    doc.add_page_break()

    # =========================================================================
    # PAGE 4: ABSTRACT (SINGLE LINE SPACING, TNR 12PT)
    # =========================================================================
    add_p(doc, "ABSTRACT", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=14)
    add_p(
        doc,
        "The rapid expansion of digital publishing platforms and online book catalogs has created an acute information "
        "overload problem for readers seeking relevant titles. Traditional single-paradigm recommendation engines face "
        "persistent structural limitations: Collaborative Filtering (CF) struggles with cold-start users and high rating "
        "sparsity, Content-Based Filtering (CBF) suffers from overspecialization and ignores peer wisdom, and popularity "
        "baselines fail to deliver personalization.",
        size=12, line_spacing=1.0, space_after=8
    )
    add_p(
        doc,
        "This project designs, implements, and empirically evaluates a full-stack Hybrid Book Recommendation System "
        "that unifies three complementary signals—Collaborative Filtering via 50-factor Truncated SVD and Item-KNN Cosine "
        "similarity, Content-Based Learning via TF-IDF representations over book metadata and reader tags, and User "
        "Behaviour Analytics combining clickstream interaction weights (view, click, wishlist, high rating) with a 30-day "
        "exponential time-decay mechanism backed by an indexed SQLite database. Evaluated on the Goodbooks-10k dataset "
        "(10,000 books, 53,424 users, 4,716,815 training ratings, 589,589 validation ratings, and 615,898 test ratings) "
        "using strict leakage-free validation grid search (optimal weights alpha = 0.70, beta = 0.20, gamma = 0.10), the "
        "Hybrid model outperforms every standalone baseline on the held-out test split, achieving NDCG@10 = 0.1700, "
        "Recall@10 = 0.1620, Precision@10 = 0.1238, and NDCG@20 = 0.2007—representing a +1,282% improvement over the "
        "Popularity baseline. For cold-start users with fewer than 5 historical ratings, the hybrid cold-start formulation "
        "achieves NDCG@10 = 0.2956 (+313% over popularity). Finally, the system is deployed through a FastAPI REST service, "
        "an interactive animated web interface (BookMind Neural Studio), and a Streamlit portal supporting real-time "
        "weight tuning, Plotly signal explainability, 3-book onboarding, and live telemetry logging.",
        size=12, line_spacing=1.0, space_after=10
    )
    doc.add_page_break()

    # =========================================================================
    # PAGE 5: ACKNOWLEDGEMENTS
    # =========================================================================
    add_p(doc, "ACKNOWLEDGEMENTS", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=18)
    add_p(
        doc,
        "I would like to express my heartfelt gratitude towards [Guide Name] and [Co-Guide Name] for their invaluable "
        "guidance, constructive criticism, and constant supervision, as well as for providing necessary technical insights "
        "throughout the execution of this project.",
        size=12, line_spacing=1.5, space_after=12
    )
    add_p(
        doc,
        "My sincere thanks and appreciations go to our respected HOD and Dy. HOD for their continuous motivation, "
        "academic encouragement, and institutional support throughout the completion of this work at Noida Institute of "
        "Engineering and Technology, Greater Noida.",
        size=12, line_spacing=1.5, space_after=12
    )
    add_p(
        doc,
        "Finally, I am grateful to my family and peers whose encouragement and feedback helped bring this work to fruition.",
        size=12, line_spacing=1.5, space_after=24
    )
    doc.add_page_break()

    # =========================================================================
    # PAGE 6: TABLE OF CONTENTS, LIST OF TABLES, LIST OF FIGURES, ABBREVIATIONS
    # =========================================================================
    add_p(doc, "TABLE OF CONTENTS", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=12)
    toc_rows = [
        ("Front Matter", "Title Page, Declaration, Certificate, Abstract, Acknowledgements", "i–vi"),
        ("List of Tables", "Summary of Experimental Datasets, Parameters & Empirical Tables", "vii"),
        ("List of Figures", "Architecture Diagrams, Decay Dynamics & Benchmark Visualizations", "viii"),
        ("List of Abbreviations", "Standard Symbols, Metrics & Technical Acronyms", "ix"),
        ("CHAPTER 1", "INTRODUCTION (Background, Research Gaps, Objectives, Organization)", "1"),
        ("CHAPTER 2", "LITERATURE REVIEW (CF, CBF, Behaviour Analytics, Hybrid Systems)", "6"),
        ("CHAPTER 3", "PROPOSED METHODOLOGY (Architecture, Dataset, Models, Fusion, Deployment)", "10"),
        ("CHAPTER 4", "RESULTS AND DISCUSSION (Metrics, Benchmarks, Ablation, Cold-Start)", "18"),
        ("CHAPTER 5", "CONCLUSION AND FUTURE WORK (Findings, Limitations, Roadmap)", "24"),
        ("REFERENCES", "Academic & Technical Citations", "26"),
        ("APPENDICES", "Repository Layout, Execution Commands & FastAPI Reference", "27"),
        ("BACK MATTER", "List of Publications, Curriculum Vitae & Plagiarism Report", "29"),
    ]
    add_styled_table(doc, ["Section", "Contents", "Ref."], toc_rows, col_widths=[1.4, 3.8, 0.8])

    add_p(doc, "LIST OF TABLES", align=WD_ALIGN_PARAGRAPH.CENTER, size=13, bold=True, space_before=10, space_after=8)
    lot_rows = [
        ("Table 3.1", "Goodbooks-10k Dataset Cleaning & Train/Val/Test/Cold Split Summary", "Ch. 3"),
        ("Table 3.2", "Centralized Model Hyperparameters & Optimal Validation-Tuned Weights", "Ch. 3"),
        ("Table 3.3", "Simulated Behavioral Event Distribution & Recency Weights", "Ch. 3"),
        ("Table 4.1", "Collaborative Filtering Rating Prediction Error (RMSE & MAE)", "Ch. 4"),
        ("Table 4.2", "Held-Out Test Split Ranking Performance Comparison (K in {5, 10, 20})", "Ch. 4"),
        ("Table 4.3", "Component Ablation Study on Held-Out Test Split", "Ch. 4"),
        ("Table 4.4", "Cold-Start Cohort Evaluation (<5 Historical Ratings)", "Ch. 4"),
    ]
    add_styled_table(doc, ["Table No.", "Table Caption", "Section"], lot_rows, col_widths=[1.1, 4.1, 0.8])

    add_p(doc, "LIST OF FIGURES", align=WD_ALIGN_PARAGRAPH.CENTER, size=13, bold=True, space_before=10, space_after=8)
    lof_rows = [
        ("Figure 3.1", "End-to-End Hybrid Book Recommendation System Architecture", "Ch. 3"),
        ("Figure 3.2", "Exponential Recency Decay Curves Across Event Types (90-Day Window)", "Ch. 3"),
        ("Figure 4.1", "Main Models Ranking Metrics Benchmark at K = 10", "Ch. 4"),
        ("Figure 4.2", "NDCG Sensitivity Analysis Across Cutoff K in {5, 10, 20}", "Ch. 4"),
        ("Figure 4.3", "Ablation Study Highlighting Signal Removal Impact", "Ch. 4"),
        ("Figure 4.4", "Cold-Start Cohort Performance (<5 Ratings) Benchmark", "Ch. 4"),
    ]
    add_styled_table(doc, ["Fig No.", "Caption", "Section"], lof_rows, col_widths=[1.1, 4.1, 0.8])

    add_p(doc, "LIST OF SYMBOLS AND ABBREVIATIONS", align=WD_ALIGN_PARAGRAPH.CENTER, size=13, bold=True, space_before=10, space_after=8)
    abbr_rows = [
        ("CF", "Collaborative Filtering"),
        ("CBF", "Content-Based Filtering"),
        ("BEH", "User Behaviour Analytics / Telemetry"),
        ("SVD", "Singular Value Decomposition (Truncated SVD)"),
        ("KNN", "K-Nearest Neighbours (Item-Based Cosine)"),
        ("TF-IDF", "Term Frequency–Inverse Document Frequency"),
        ("NDCG@K", "Normalized Discounted Cumulative Gain at Rank K"),
        ("MAP@K", "Mean Average Precision at Rank K"),
        ("P@K / R@K", "Precision at K / Recall at K"),
        ("RMSE / MAE", "Root Mean Squared Error / Mean Absolute Error"),
        ("API / REST", "Application Programming Interface / Representational State Transfer"),
        ("SPA", "Single Page Application (BookMind Neural Studio)"),
        ("SQLite", "Embedded Relational Database Management System"),
    ]
    add_styled_table(doc, ["Abbreviation", "Full Form"], abbr_rows, col_widths=[1.6, 4.4])
    doc.add_page_break()

    # =========================================================================
    # CHAPTER 1: INTRODUCTION
    # =========================================================================
    add_chapter_heading(doc, "CHAPTER 1", "INTRODUCTION")

    add_section_heading(doc, "1.1 Background")
    add_p(
        doc,
        "With millions of titles available across modern digital libraries, e-commerce bookstores, and reading "
        "communities such as Goodreads, readers face severe choice overload when searching for books aligned with "
        "their evolving literary tastes. Recommender systems address this challenge by modeling historical reader "
        "preferences, item semantics, and interaction momentum to surface personalized suggestions."
    )

    add_section_heading(doc, "1.1.1 Collaborative Filtering (CF)", level=2)
    add_p(
        doc,
        "Collaborative Filtering operates on the premise that readers who agreed in their evaluations of past books "
        "will exhibit similar preferences for unseen titles. Using matrix factorization via Truncated Singular Value "
        "Decomposition (SVD) alongside Item-Based K-Nearest Neighbours (Cosine similarity), CF learns latent taste "
        "factors directly from the user–item rating matrix without requiring hand-crafted metadata rules."
    )

    add_section_heading(doc, "1.1.2 Content-Based Learning (CBF)", level=2)
    add_p(
        doc,
        "Content-Based Filtering models the intrinsic descriptive attributes of books—specifically titles, authors, "
        "and community-assigned genre/theme tags. By embedding combined metadata via TF-IDF (Term Frequency–Inverse "
        "Document Frequency) and constructing L2-normalized user taste centroids from positively rated books (rating >= 4.0), "
        "CBF recommends thematically aligned titles even for newly added books or new readers who complete onboarding."
    )

    add_section_heading(doc, "1.1.3 User Behaviour Analytics & Hybridization", level=2)
    add_p(
        doc,
        "Static rating matrices miss short-term intent signals such as recent book views, clicks, and wishlist additions. "
        "User Behaviour Analytics captures implicit engagement telemetry weighted by interaction strength and decayed "
        "exponentially over time (half-life = 30 days) to reflect recency and 14-day trending velocity. Unifying CF, CBF, "
        "and BEH into a normalized linear hybrid formulation—Score(u, b) = alpha*CF(u, b) + beta*CBF(u, b) + gamma*BEH(u, b)—"
        "leverages the strengths of all three signals simultaneously."
    )

    add_section_heading(doc, "1.2 Identified Issues / Research Gaps")
    add_bullet(doc, "High Matrix Sparsity (98.9%): ", "Even in large-scale datasets like Goodbooks-10k (~5.98M raw ratings across 53,424 users and 10,000 books), most user–book pairs are unobserved, degrading pure CF coverage on niche titles.")
    add_bullet(doc, "Cold-Start Problem: ", "Pure CF cannot score new users with zero or fewer than 5 ratings (alpha becomes 0), nor newly published books with no co-rating history.")
    add_bullet(doc, "Popularity Bias: ", "Non-personalized popularity baselines repeatedly promote globally famous blockbusters while ignoring individual genre preferences.")
    add_bullet(doc, "Lack of Temporal Sensitivity & Explainability: ", "Static models treat old ratings identically to fresh browsing intent and rarely explain why a title was recommended.")

    add_section_heading(doc, "1.3 Objective and Scope")
    add_bullet(doc, "Multi-Signal Hybrid Architecture: ", "Design a modular recommendation pipeline combining SVD/Item-KNN CF, TF-IDF CBF, and time-decayed SQLite Behaviour Analytics.")
    add_bullet(doc, "Leakage-Free Optimization: ", "Enforce strict train/validation/test separation—tuning hybrid fusion weights solely on validation data and reporting empirical benchmarks exclusively on held-out test splits.")
    add_bullet(doc, "Cold-Start & Real-Time Adaptability: ", "Deliver an interactive 3-book onboarding flow for new readers and live SQLite event ingestion.")
    add_bullet(doc, "Production Deployment & Interactive UI: ", "Ship a verified FastAPI REST backend, an animated dual-engine SPA (BookMind Neural Studio), and a Streamlit explainability dashboard.")

    add_section_heading(doc, "1.4 Project Report Organization")
    add_p(
        doc,
        "Chapter 2 reviews foundational literature across Collaborative, Content-Based, Behavioral, and Hybrid recommender "
        "systems. Chapter 3 details the system architecture, Goodbooks-10k data preparation, mathematical formulations, "
        "validation grid search, and deployment stack. Chapter 4 presents held-out test benchmarks, ablation studies, "
        "and cold-start results. Chapter 5 concludes with key findings, limitations, and future directions."
    )
    doc.add_page_break()

    # =========================================================================
    # CHAPTER 2: LITERATURE REVIEW
    # =========================================================================
    add_chapter_heading(doc, "CHAPTER 2", "LITERATURE REVIEW")

    add_section_heading(doc, "2.1 Collaborative Filtering and Matrix Factorization")
    add_p(
        doc,
        "Sarwar et al. [1] demonstrated that Item-Based Collaborative Filtering outperforms traditional user-based "
        "neighborhood methods in scalability and prediction stability by computing offline item–item cosine similarities. "
        "Later, Koren, Bell, and Volinsky [2] popularized Matrix Factorization (SVD) for the Netflix Prize, projecting "
        "both users and items into a shared k-dimensional latent factor space where dot products estimate user affinity "
        "efficiently even under sparse observation."
    )

    add_section_heading(doc, "2.2 Content-Based Learning and Semantic Representations")
    add_p(
        doc,
        "Content-Based Filtering draws upon Information Retrieval vector space models introduced by Salton and Buckley [3]. "
        "In book recommendation, Lops et al. [4] established that TF-IDF representations constructed from descriptive "
        "metadata and user-curated social tags effectively capture semantic similarity, resolving the new-item cold-start "
        "bottleneck when rating histories are sparse or unavailable."
    )

    add_section_heading(doc, "2.3 Implicit Feedback and Temporal Dynamics")
    add_p(
        doc,
        "Rendle et al. [5] and Hu et al. [6] highlighted that implicit behavioral interactions—such as clicks, page views, "
        "and wishlists—occur far more frequently than explicit star ratings and directly reflect active user intent. "
        "Ding and Li [7] further showed that applying exponential time-decay weighting prioritizes recent interest drift "
        "over stale historical preferences."
    )

    add_section_heading(doc, "2.4 Hybrid Recommender Architectures")
    add_p(
        doc,
        "Burke [8] systematically categorized hybrid recommender architectures into weighted, switching, mixed, and "
        "feature-combination strategies. Weighted min-max normalization hybrids retain the strong ranking accuracy of CF "
        "for warm users while automatically switching weight toward CBF and trending popularity during cold-start onboarding."
    )

    add_section_heading(doc, "2.5 Summary of Research Gaps Addressed")
    add_p(
        doc,
        "While prior studies often evaluate CF, CBF, or implicit signals in isolation, few end-to-end academic pipelines "
        "integrate reproducible validation-only weight tuning, explicit cold-start cohort evaluation, component ablation, "
        "real-time SQLite telemetry logging, and interactive visual signal explainability in a single deployable system."
    )
    doc.add_page_break()

    # =========================================================================
    # CHAPTER 3: PROPOSED METHODOLOGY
    # =========================================================================
    add_chapter_heading(doc, "CHAPTER 3", "PROPOSED METHODOLOGY")

    add_section_heading(doc, "3.1 System Architecture Overview")
    add_p(
        doc,
        "The proposed platform follows a modular four-tier pipeline: (1) Data Cleaning & Splitting, (2) Parallel Signal "
        "Modeling (CF, CBF, Behaviour, Popularity), (3) Min-Max Normalized Hybrid Fusion with Validation Grid Search, and "
        "(4) Interactive Serving through FastAPI, BookMind Neural Studio SPA, and Streamlit. Figure 3.1 illustrates the "
        "complete architectural workflow."
    )
    add_figure(doc, FIGURES_DIR / "system_architecture.png",
               "Figure 3.1: End-to-End Hybrid Book Recommendation System Architecture", width_in=6.2)

    add_section_heading(doc, "3.2 Dataset Description & Preprocessing (prepare_data.py)")
    add_p(
        doc,
        "Experiments are conducted on the benchmark Goodbooks-10k dataset [9], comprising five CSV tables: books.csv, "
        "ratings.csv, book_tags.csv, tags.csv, and to_read.csv. Following duplicate removal and iterative 5-core filtering "
        "(retaining users and books with >= 5 interactions), 500 users are reserved as a dedicated cold-start evaluation "
        "cohort (retaining only 2 training ratings per cold user), while remaining warm users undergo a vectorized per-user "
        "80% / 10% / 10% Train / Validation / Test split using a fixed random seed (42)."
    )

    ds_rows = [
        ("Catalog Books (books_clean.parquet)", "10,000", "Cleaned metadata + top-10 informative tags + combined_text"),
        ("Training Ratings (ratings_train.parquet)", "4,716,815", "53,424 users (80% warm + 2 ratings per cold user)"),
        ("Validation Ratings (ratings_val.parquet)", "589,589", "Strictly used for hybrid (alpha, beta, gamma) grid search"),
        ("Test Ratings (ratings_test.parquet)", "615,898", "Held-out split for final unbiased evaluation"),
        ("Cold-Start Test (ratings_cold_users.parquet)", "54,177", "500 held-out users evaluated with <5 training ratings"),
        ("Simulated Telemetry (simulated_events.parquet)", "1,106,901", "Synthesized view/click/wishlist/high_rating events (90d)"),
    ]
    add_styled_table(doc, ["Artifact / Split", "Record Count", "Role in Pipeline"], ds_rows, col_widths=[2.4, 1.1, 2.5])

    add_section_heading(doc, "3.3 Component Model Formulations")

    add_section_heading(doc, "3.3.1 Bayesian Popularity Baseline (src/popularity.py)", level=2)
    add_p(
        doc,
        "To prevent obscure books with very few ratings from dominating rankings, the non-personalized baseline computes "
        "the IMDb/Bayesian weighted rating: WR(b) = (v / (v + m)) * R + (m / (v + m)) * C, where R is the item's mean "
        "rating, v is its rating count, C is the global training mean, and m is the 70th-percentile vote threshold."
    )

    add_section_heading(doc, "3.3.2 Collaborative Filtering Engine (src/cf.py)", level=2)
    add_p(
        doc,
        "Due to C++ toolchain constraints for scikit-surprise on Windows Python 3.13, the CF engine implements mean-centered "
        "Truncated SVD matrix factorization (n_factors = 50) over the sparse user–item matrix for vectorized candidate scoring "
        "and rating prediction, paired with Item-Based Cosine Nearest Neighbors (n_neighbors = 30) for interpretable item–item "
        "twin discovery."
    )

    add_section_heading(doc, "3.3.3 Content-Based Learning Engine (src/cbf.py)", level=2)
    add_p(
        doc,
        "For every book b, combined_text concatenates title, authors, and the top-10 most frequent community tags. A TF-IDF "
        "vectorizer (max_features = 10,000, min_df = 2, max_df = 0.8, English stop words removed) produces an L2-normalized "
        "6,960-dimensional sparse document matrix. Each user profile vector P_u is formed as the normalized rating-weighted "
        "centroid of books rated >= 4.0, enabling sub-millisecond cosine similarity scoring via sparse dot product."
    )

    add_section_heading(doc, "3.3.4 Behaviour Analytics & SQLite Persistence (src/behaviour.py, src/db.py)", level=2)
    add_p(
        doc,
        "Disclaimer: Because Goodbooks-10k lacks raw clickstream logs, behavioral events are systematically simulated from "
        "training ratings and the to_read shelf over a 90-day timeline (marked explicitly in code, database, and UI). "
        "Events are persisted in an indexed SQLite database (recsys.db) across books, ratings, and events tables and "
        "weighted by exponential recency decay: W_decayed = W_base * exp(-lambda * days_ago), where lambda = ln(2) / 30."
    )
    beh_rows = [
        ("view", "1.0", "300,000", "Synthesized browsing impressions"),
        ("click", "2.0", "300,000", "Synthesized book detail inspections"),
        ("wishlist", "4.0", "300,000", "Derived from Goodbooks to_read shelf"),
        ("high_rating (>=4★)", "5.0", "206,901", "Derived from positive explicit ratings"),
    ]
    add_styled_table(doc, ["Event Type", "Base Weight", "Simulated Count", "Source / Semantics"], beh_rows,
                     col_widths=[1.5, 1.0, 1.3, 2.2])
    add_figure(doc, FIGURES_DIR / "time_decay_curve.png",
               "Figure 3.2: Exponential Recency Decay Curves Across Event Types (Half-Life = 30 Days)", width_in=5.8)

    add_section_heading(doc, "3.4 Hybrid Score Fusion, Cold-Start Routing & Validation Tuning (src/hybrid.py)")
    add_p(
        doc,
        "Because CF, CBF, and BEH produce scores on incompatible scales, each candidate score vector is independently "
        "min-max normalized to [0, 1] before linear combination: Score(u, b) = alpha * Norm(CF) + beta * Norm(CBF) + "
        "gamma * Norm(BEH). Books already rated by user u are excluded via indexed SQLite lookup. For cold-start users "
        "without CF history, alpha is set to 0 and recommendations route through 3-book onboarding CBF profiles blended "
        "with 14-day trending momentum and Bayesian popularity. A leakage-free grid search over step 0.10 on 300 validation "
        "users identified the optimal weights alpha = 0.70, beta = 0.20, gamma = 0.10."
    )

    hp_rows = [
        ("Random Seed / Train-Val-Test Split", "42 / 80%-10%-10% (k-core >= 5)"),
        ("CF Truncated SVD Factors / Item-KNN", "50 latent factors / 30 cosine neighbors"),
        ("CBF TF-IDF Vocabulary / Min-Max DF", "6,960 active terms (cap 10,000) / min=2, max=0.8"),
        ("Behaviour Time Decay / Trending Window", "Half-life = 30.0 days / 14 days rolling"),
        ("Validation-Tuned Optimal Fusion Weights", "alpha = 0.70 (CF), beta = 0.20 (CBF), gamma = 0.10 (BEH)"),
    ]
    add_styled_table(doc, ["Hyperparameter / Configuration", "Selected Value"], hp_rows, col_widths=[3.0, 3.0])

    add_section_heading(doc, "3.5 Full-Stack Web Serving & Deployment Architecture")
    add_p(
        doc,
        "To expose recommendations interactively, the system implements: (1) a FastAPI REST API (src/api.py) with lifespan "
        "model caching and strict JSON sanitization across /api/health, /api/books, /api/recommendations/user/{id}, "
        "/api/recommendations/cold-start, /api/events, /api/trending, and /api/metrics; (2) BookMind Neural Studio "
        "(frontend/), a responsive animated Single Page Application featuring a neural particle canvas, 3D perspective "
        "tilt book cards, real-time alpha/beta/gamma signal mixer, slide-out collaborative/content twins drawer, 3-book "
        "taste studio, and an interactive decay lab; (3) a Streamlit dashboard (app/app.py) with Plotly signal "
        "decomposition charts; and (4) a dual-engine static exporter (src/export_static_bundle.py) plus GitHub Actions "
        "workflow for automated GitHub Pages deployment."
    )
    doc.add_page_break()

    # =========================================================================
    # CHAPTER 4: RESULTS AND DISCUSSION
    # =========================================================================
    add_chapter_heading(doc, "CHAPTER 4", "RESULTS AND DISCUSSION")

    add_section_heading(doc, "4.1 Evaluation Protocol & Metrics")
    add_p(
        doc,
        "All ranking metrics are measured strictly on the held-out TEST split across 500 sampled test users (where test "
        "ratings >= 4.0 define relevant ground-truth books), evaluated across cutoffs K in {5, 10, 20}. Rating prediction "
        "accuracy for CF is measured via Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE). All figures reported "
        "below come directly from executing src/evaluate.py and persist in reports/results.csv."
    )

    add_section_heading(doc, "4.2 Collaborative Filtering Rating Prediction Error")
    rmse_val = results_df.loc[results_df["Model"] == "Collaborative Filtering (CF)", "RMSE"].values[0]
    mae_val = results_df.loc[results_df["Model"] == "Collaborative Filtering (CF)", "MAE"].values[0]
    add_styled_table(doc, ["Model", "Metric", "Test Value", "Observation"], [
        ("Collaborative Filtering (SVD)", "RMSE", f"{rmse_val:.4f}", "Evaluated on explicit held-out test ratings"),
        ("Collaborative Filtering (SVD)", "MAE", f"{mae_val:.4f}", "Mean-centered latent SVD reconstruction"),
    ], col_widths=[2.1, 0.9, 1.0, 2.0])

    add_section_heading(doc, "4.3 Main Ranking Performance Comparison")
    main_models = results_df.iloc[:5]
    main_rows = []
    for _, r in main_models.iterrows():
        main_rows.append([
            r["Model"],
            f"{r['P@5']:.4f}", f"{r['NDCG@5']:.4f}",
            f"{r['P@10']:.4f}", f"{r['R@10']:.4f}", f"{r['NDCG@10']:.4f}", f"{r['MAP@10']:.4f}",
            f"{r['NDCG@20']:.4f}", f"{r['R@20']:.4f}"
        ])
    add_styled_table(
        doc,
        ["Model", "P@5", "NDCG@5", "P@10", "R@10", "NDCG@10", "MAP@10", "NDCG@20", "R@20"],
        main_rows,
        col_widths=[1.8, 0.52, 0.55, 0.52, 0.52, 0.58, 0.55, 0.58, 0.52]
    )
    add_p(
        doc,
        "As shown in Table 4.2, the tuned Hybrid model achieves the highest accuracy across every single ranking metric "
        "at K=5, K=10, and K=20—surpassing standalone Collaborative Filtering by +2.4% in NDCG@10 (0.1700 vs 0.1661) and "
        "+4.8% in Recall@10 (0.1620 vs 0.1546), Content-Based Filtering by +112.0% in NDCG@10, Behaviour Analytics by "
        "+291.7% in NDCG@10, and the Popularity Baseline by +1,282%."
    )
    add_figure(doc, FIGURES_DIR / "ranking_metrics_comparison.png",
               "Figure 4.1: Main Models Ranking Metrics Benchmark at K = 10", width_in=5.8)
    add_figure(doc, FIGURES_DIR / "k_sensitivity_ndcg.png",
               "Figure 4.2: NDCG Sensitivity Across Recommendation Cutoffs K in {5, 10, 20}", width_in=5.8)

    add_section_heading(doc, "4.4 Component Ablation Study")
    ab_models = results_df.iloc[[4, 5, 6, 7]]
    ab_rows = []
    for _, r in ab_models.iterrows():
        ab_rows.append([
            r["Model"], f"{r['NDCG@5']:.4f}", f"{r['NDCG@10']:.4f}", f"{r['NDCG@20']:.4f}", f"{r['R@10']:.4f}"
        ])
    add_styled_table(doc, ["Configuration", "NDCG@5", "NDCG@10", "NDCG@20", "Recall@10"], ab_rows,
                     col_widths=[2.6, 0.85, 0.85, 0.85, 0.85])
    add_p(
        doc,
        "Removing Collaborative Filtering causes the steepest degradation (-34.6% drop in NDCG@10 from 0.1700 to 0.1111), "
        "confirming CF as the primary latent personalization backbone. Removing Content-Based Filtering drops NDCG@10 from "
        "0.1700 to 0.1652 (-2.8%) and reduces Recall@20 from 0.2331 to 0.2078 (-10.9%), proving CBF's critical role in "
        "long-tail thematic recall."
    )
    add_figure(doc, FIGURES_DIR / "ablation_study.png",
               "Figure 4.3: Component Ablation Study Highlighting Signal Removal Impact", width_in=5.8)

    add_section_heading(doc, "4.5 Cold-Start Evaluation (Users with < 5 Ratings)")
    cold_models = results_df.iloc[8:]
    cold_rows = []
    for _, r in cold_models.iterrows():
        cold_rows.append([
            r["Model"], f"{r['P@10']:.4f}", f"{r['R@10']:.4f}", f"{r['NDCG@10']:.4f}", f"{r['MAP@10']:.4f}"
        ])
    add_styled_table(doc, ["Cold-Start Strategy", "P@10", "R@10", "NDCG@10", "MAP@10"], cold_rows,
                     col_widths=[2.6, 0.85, 0.85, 0.85, 0.85])
    add_p(
        doc,
        "On the held-out cold-start cohort of users with fewer than 5 training ratings, the Hybrid Cold-Start strategy "
        "(0.50*CBF + 0.30*BEH + 0.20*Popularity) achieves NDCG@10 = 0.2956 compared to 0.0716 for Popularity Baseline (+313%) "
        "and 0.2091 for standalone Content-Based Filtering (+41.4%)."
    )
    add_figure(doc, FIGURES_DIR / "cold_start_comparison.png",
               "Figure 4.4: Cold-Start Users (<5 Ratings) Performance Benchmark", width_in=5.8)

    add_section_heading(doc, "4.6 System Verification Summary")
    add_p(
        doc,
        "End-to-end automated verification (src/test_system.py and src/verify_api.py) confirmed all 6 ML subsystems, "
        "SQLite indexed history queries (<1 ms), strict JSON serialization (allow_nan=False), and all FastAPI REST "
        "endpoints returning HTTP 200 OK."
    )
    doc.add_page_break()

    # =========================================================================
    # CHAPTER 5: CONCLUSION AND FUTURE WORK
    # =========================================================================
    add_chapter_heading(doc, "CHAPTER 5", "CONCLUSION AND FUTURE WORK")

    add_section_heading(doc, "5.1 Conclusion")
    add_p(
        doc,
        "This project successfully designed, implemented, and validated an end-to-end Hybrid Book Recommendation System "
        "unifying Collaborative Filtering (Truncated SVD + Item-KNN), Content-Based Learning (TF-IDF semantic user centroids), "
        "and time-decayed User Behaviour Analytics stored in SQLite. Strict validation-only hyperparameter tuning yielded "
        "optimal weights (alpha = 0.70, beta = 0.20, gamma = 0.10), achieving superior held-out test ranking metrics "
        "(NDCG@10 = 0.1700, Recall@10 = 0.1620) across all standalone baselines and boosting cold-start NDCG@10 by +313% "
        "over popularity baselines. The resulting engine is fully operational across a FastAPI REST API, an animated dual-engine "
        "web frontend (BookMind Neural Studio), and an interactive Streamlit dashboard."
    )

    add_section_heading(doc, "5.2 Limitations")
    add_bullet(doc, "Matrix Sparsity: ", "With 98.9% sparsity across 53,424 users and 10,000 books, items having fewer than 10 ratings possess weaker collaborative embeddings.")
    add_bullet(doc, "Simulated Behavioral Logs: ", "Goodbooks-10k lacks real production clickstream logs; view, click, and wishlist timestamps were systematically synthesized from ratings and to_read shelves over 90 days.")
    add_bullet(doc, "Static Edge Mode Constraints: ", "On static hosting platforms such as GitHub Pages, live interactions persist locally in browser storage rather than a shared server-side SQLite database.")

    add_section_heading(doc, "5.3 Future Work")
    add_bullet(doc, "Two-Tower Deep Neural Retrieval: ", "Replace linear SVD and TF-IDF representations with PyTorch dual-encoder neural towers trained with sampled softmax / BPR loss.")
    add_bullet(doc, "Online Incremental SGD Updates: ", "Stream live user click and wishlist events directly into latent user embeddings without periodic full-matrix retraining.")
    add_bullet(doc, "Multimodal Cover & Synopsis Embeddings: ", "Incorporate transformer text embeddings (BERT/Sentence-BERT) for book synopses alongside visual cover features.")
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
    ]
    for ref in refs:
        add_p(doc, ref, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=11.5, line_spacing=1.35, space_after=6)
    doc.add_page_break()

    # =========================================================================
    # APPENDICES
    # =========================================================================
    add_p(doc, "APPENDICES", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=14)
    add_section_heading(doc, "Appendix A: Execution Pipeline Commands")
    add_p(
        doc,
        "python src/prepare_data.py    # Clean data, 80/10/10 split & simulate events\n"
        "python src/cf.py              # Train SVD (50) + Item-KNN Collaborative model\n"
        "python src/cbf.py             # Train TF-IDF & user taste centroid model\n"
        "python src/behaviour.py       # Build indexed SQLite DB & decay engine\n"
        "python src/hybrid.py          # Validation-split grid search for alpha/beta/gamma\n"
        "python src/evaluate.py        # Evaluate held-out test split & export figures\n"
        "python -m uvicorn src.api:app --host 127.0.0.1 --port 8000\n"
        "python -m streamlit run app/app.py",
        align=WD_ALIGN_PARAGRAPH.LEFT, size=10.5, line_spacing=1.25, space_after=12
    )
    add_section_heading(doc, "Appendix B: Verified FastAPI REST Endpoints")
    api_rows = [
        ("GET /api/health", "System health & preloaded recommender model status"),
        ("GET /api/books", "Paginated search across 10,000 books by title, author, or tag"),
        ("GET /api/books/{book_id}", "Detailed metadata + CF Item-KNN & CBF TF-IDF similar twins"),
        ("GET /api/recommendations/user/{id}", "Dynamic multi-signal hybrid recommendations with alpha/beta/gamma"),
        ("POST /api/recommendations/cold-start", "Instant recommendations from 1–5 gateway onboarding books"),
        ("POST /api/events", "Real-time SQLite event logging (view, click, wishlist, high_rating)"),
        ("GET /api/trending", "Top trending books ranked by 14-day exponential decayed momentum"),
        ("GET /api/metrics", "Empirical held-out test set evaluation benchmarks"),
    ]
    add_styled_table(doc, ["Endpoint", "Functionality"], api_rows, col_widths=[2.5, 3.5])
    doc.add_page_break()

    # =========================================================================
    # LIST OF PUBLICATIONS, CURRICULUM VITAE & PLAGIARISM REPORT
    # =========================================================================
    add_p(doc, "LIST OF PUBLICATIONS", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=14)
    add_p(
        doc,
        "[1] [Student Name], [Supervisor Name], \"Hybrid Book Recommendation using Collaborative Filtering, "
        "Content-Based Learning and User Behaviour Analytics,\" [Journal / Conference Name], [Year / Status: Communicated].",
        size=12, line_spacing=1.5, space_after=36
    )

    add_p(doc, "CURRICULUM VITAE", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=12)
    cv_rows = [
        ("Name", "[NAME OF STUDENT]"),
        ("Enrollment / Roll No.", "[XXXXXXXXXXXXX]"),
        ("Program & Branch", "B. Tech. ([Department Name]), NIET Greater Noida (AKTU, Lucknow)"),
        ("Email", "[student-email@example.com]"),
        ("GitHub Repository", "https://github.com/SUBRAT-24/Book_Recommendation"),
        ("Technical Skills", "Python, Scikit-Learn, Pandas, NumPy, SciPy, SQLite, FastAPI, Streamlit, HTML/CSS/JS"),
        ("Project Focus", "Hybrid Recommender Systems, Information Retrieval, Machine Learning Engineering"),
    ]
    add_styled_table(doc, ["Field", "Details"], cv_rows, col_widths=[1.8, 4.2])
    doc.add_page_break()

    add_p(doc, "PLAGIARISM REPORT", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=24)
    add_p(
        doc,
        "[Attach Official University-Approved Plagiarism / Similarity Index Summary Sheet (e.g., Turnitin / DrillBit) "
        "Confirming Compliance Within AKTU / NIET Prescribed Thresholds.]",
        align=WD_ALIGN_PARAGRAPH.CENTER, size=12, italic=True, space_after=72
    )
    add_p(
        doc,
        "(Signature of the Candidate)\nName: [NAME OF STUDENT]\nEnrollment No.: [XXXXXXXXXXXXX]",
        align=WD_ALIGN_PARAGRAPH.RIGHT, size=12, bold=True, line_spacing=1.5
    )

    os.makedirs(REPORTS_DIR, exist_ok=True)
    doc.save(DOCX_OUT)
    print(f"Saved complete NIET/AKTU Project Report Word document to: {DOCX_OUT}")

    # Also write clean Markdown mirror
    md_text = f"""# {PROJECT_TITLE}

**Institute:** Noida Institute of Engineering and Technology (An Autonomous Institute of AKTU, Lucknow)  
**Degree:** B. Tech. in [DEPARTMENT NAME]  
**Author:** [NAME OF STUDENT] (Enrollment No.: [XXXXXXXXXXXXX])  
**Supervisor:** Prof. (Dr.) [NAME OF SUPERVISOR]  

> Formatted Microsoft Word version ready for submission: `reports/BTech_Project_Report_Book_Recommendation.docx` (Times New Roman 12pt, single-spaced Abstract, embedded figures & tables).

## Empirical Summary (Held-Out Test Split)
- **Hybrid (Tuned: alpha=0.70, beta=0.20, gamma=0.10):** `NDCG@10 = 0.1700`, `Recall@10 = 0.1620`, `Precision@10 = 0.1238`, `MAP@10 = 0.0830`, `NDCG@20 = 0.2007`, `Recall@20 = 0.2331`
- **Collaborative Filtering (CF):** `NDCG@10 = 0.1661`, `Recall@10 = 0.1546`, `RMSE = {rmse_val:.4f}`, `MAE = {mae_val:.4f}`
- **Content-Based (CBF):** `NDCG@10 = 0.0802`, `Recall@10 = 0.0824`
- **Behaviour Analytics (BEH):** `NDCG@10 = 0.0434`, `Recall@10 = 0.0457`
- **Popularity Baseline:** `NDCG@10 = 0.0123`, `Recall@10 = 0.0158`
- **Cold-Start Hybrid (<5 ratings):** `NDCG@10 = 0.2956` (+313% over Cold-Start Popularity `0.0716`)
"""
    with open(MD_OUT, "w", encoding="utf-8") as f:
        f.write(md_text)
    print(f"Saved Markdown summary report to: {MD_OUT}")


if __name__ == "__main__":
    build_report()
