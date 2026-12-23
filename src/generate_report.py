"""Generate comprehensive Bahria University Final Semester Project Word Report (.docx)."""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from .config import (
    CLASS_SECTION,
    CLO,
    COURSE,
    DATE_LABEL,
    DEPARTMENT,
    ENROLLMENT_ID,
    FIGURES_DIR,
    PROJECT_TITLE,
    REPORTS_DIR,
    RESULTS_JSON_PATH,
    SCREENSHOTS_DIR,
    STUDENT_NAME,
    UNIVERSITY,
)

NAVY_HEX = "0F2B46"
TEAL_HEX = "0E9AA7"
LIGHT_BG_HEX = "F1F5F9"
NAVY_RGB = RGBColor(0x0F, 0x2B, 0x46)
TEAL_RGB = RGBColor(0x0E, 0x9A, 0xA7)
SLATE_RGB = RGBColor(0x47, 0x55, 0x69)
DARK_RGB = RGBColor(0x1E, 0x29, 0x3B)


def _set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_margins(cell, top=60, bottom=60, left=100, right=100) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _add_styled_table(
    doc: Document, headers: list[str], rows: list[list[str]], col_widths: list[float] | None = None
) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    # Header row
    hdr = table.rows[0]
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(str(h))
        r.bold = True
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        _set_cell_shading(cell, NAVY_HEX)
        _set_cell_margins(cell, top=70, bottom=70, left=75, right=75)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    # Data rows
    for r_idx, row_vals in enumerate(rows):
        row = table.rows[r_idx + 1]
        bg = LIGHT_BG_HEX if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            r.font.size = Pt(8.2)
            r.font.color.rgb = DARK_RGB
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=55, bottom=55, left=75, right=75)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    if col_widths:
        for row in table.rows:
            for idx, w in enumerate(col_widths):
                row.cells[idx].width = Inches(w)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def _h1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(5)
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="3" w:color="{TEAL_HEX}"/></w:pBdr>'
    )
    pPr.append(pBdr)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(14.5)
    r.font.color.rgb = NAVY_RGB


def _h2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(11.5)
    r.font.color.rgb = TEAL_RGB


def _body(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.15
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.size = Pt(9.8)
        rb.font.color.rgb = NAVY_RGB
    r = p.add_run(text)
    r.font.size = Pt(9.8)
    r.font.color.rgb = DARK_RGB


def _bullet(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2.5)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.size = Pt(9.5)
        rb.font.color.rgb = NAVY_RGB
    r = p.add_run(text)
    r.font.size = Pt(9.5)
    r.font.color.rgb = DARK_RGB


def _figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.35) -> None:
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.italic = True
    rc.font.size = Pt(8.5)
    rc.font.color.rgb = SLATE_RGB


def _add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run(f"{UNIVERSITY}  |  {COURSE} ({CLASS_SECTION}) — Final Semester Project  |  Page ")
    r1.font.size = Pt(8)
    r1.font.color.rgb = SLATE_RGB
    fld = parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr="PAGE"/>')
    p._p.append(fld)


def generate_report() -> Path:
    with open(RESULTS_JSON_PATH, "r", encoding="utf-8") as f:
        res = json.load(f)

    prep = res["data_prep"]
    clf = res["classification"]
    cl = res["clustering"]
    assoc = res["association_rules"]
    reg = res["regression"]
    out = res["outlier_detection"]
    sim = res["similarity"]

    doc = Document()

    # Normal style font
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(9.8)

    # Page margins
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.78)
    section.right_margin = Inches(0.78)
    section.different_first_page_header_footer = True
    _add_page_number_footer(section)

    # ------------------------------------------------------------ COVER PAGE
    for _ in range(3):
        doc.add_paragraph()

    p_uni = doc.add_paragraph()
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ru = p_uni.add_run(UNIVERSITY.upper())
    ru.bold = True
    ru.font.size = Pt(22)
    ru.font.color.rgb = NAVY_RGB

    p_dept = doc.add_paragraph()
    p_dept.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rd = p_dept.add_run(f"{DEPARTMENT}\n{COURSE}  •  {CLASS_SECTION}  •  Evaluation of {CLO}")
    rd.font.size = Pt(12)
    rd.font.color.rgb = TEAL_RGB
    rd.bold = True

    doc.add_paragraph().paragraph_format.space_after = Pt(26)

    # Accent banner box via single-cell table
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = banner.rows[0].cells[0]
    c.width = Inches(6.6)
    _set_cell_shading(c, NAVY_HEX)
    _set_cell_margins(c, top=220, bottom=220, left=180, right=180)
    bp = c.paragraphs[0]
    bp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt1 = bp.add_run("FINAL SEMESTER PROJECT REPORT\n\n")
    rt1.font.size = Pt(11)
    rt1.font.color.rgb = RGBColor(0x94, 0xD2, 0xBD)
    rt1.bold = True
    rt2 = bp.add_run(PROJECT_TITLE)
    rt2.font.size = Pt(19)
    rt2.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    rt2.bold = True
    rt3 = bp.add_run("\n\nComprehensive End-to-End Implementation Covering 100% of Core Data Mining Techniques,\nLeak-Free Predictive Modeling, Interactive Dashboard, REST API & SQLite Deployment")
    rt3.font.size = Pt(9.8)
    rt3.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    for _ in range(4):
        doc.add_paragraph()

    _add_styled_table(
        doc,
        ["Submission Field", "Details"],
        [
            ["Course & Section", f"{COURSE} — {CLASS_SECTION}"],
            ["Evaluation Outcome", f"{CLO} (Comprehensive Practical Implementation)"],
            ["Dataset", "UCI Online Retail Real-World Dataset (541,909 raw transactions)"],
            ["Submitted To", "Course Instructor — Department of Computer Science"],
            ["Submitted By", f"{STUDENT_NAME} ({ENROLLMENT_ID})"],
            ["Submission Date", DATE_LABEL],
        ],
        col_widths=[2.4, 4.2],
    )

    doc.add_page_break()

    # ------------------------------------------------------------ 1. EXECUTIVE SUMMARY
    _h1(doc, "1. Executive Summary")
    _body(
        doc,
        f"This report presents {PROJECT_TITLE}, a comprehensive real-world Data Mining system built for the "
        f"{COURSE} ({CLASS_SECTION}) Final Semester Project at {UNIVERSITY}. Using the authentic UCI Online Retail "
        f"dataset ({prep['raw_rows']:,} raw transaction records spanning {prep['date_min']} to {prep['date_max']}), "
        "the system implements a complete, reproducible, and production-style knowledge discovery pipeline covering "
        "all six major Data Mining syllabus paradigms—exceeding the minimum 80% syllabus coverage requirement with "
        "100% coverage plus extensive bonus engineering features.",
    )
    _add_styled_table(
        doc,
        ["Dimension", "Key Quantitative Highlight"],
        [
            ["Data Preparation", f"{prep['raw_rows']:,} raw -> {prep['clean_rows']:,} clean rows ({prep['retention_rate_pct']}% retained); £{prep['total_revenue']:,.2f} total revenue"],
            ["Classification (Churn)", f"Best: {clf['best_model']} | ROC-AUC = {clf['best_metrics']['roc_auc']:.4f} | F1 = {clf['best_metrics']['f1']:.4f}"],
            ["Clustering (RFM)", f"Best: {cl['best_algorithm']} | Silhouette = {cl['best_silhouette']:.4f} | 4 actionable segments"],
            ["Association Rules", f"Apriori & FP-Growth (exact match): {assoc['comparison'][1]['rules_found']} rules | Max Lift = {assoc['comparison'][1]['max_lift']}x"],
            ["Regression (Spend)", f"Best: {reg['best_model']} | R² (log1p) = {reg['best_metrics']['r2_log']:.4f} | MAE = £{reg['best_metrics']['mae_gbp']:,.2f}"],
            ["Outlier Detection", f"{out['customer_level']['consensus_outliers']} consensus outlier customers ({out['customer_level']['consensus_pct']}%) across 4 methods"],
            ["Similarity Measures", "Euclidean, Manhattan, Minkowski (p=3), Cosine & Jaccard + live recommender"],
            ["Bonus Deployment", "Interactive Streamlit Dashboard, FastAPI REST API, SQLite Audit DB, CSV Upload"],
        ],
        col_widths=[2.1, 4.5],
    )

    # ------------------------------------------------------------ 2. INTRO & OBJECTIVES
    _h1(doc, "2. Introduction, Problem Statement & Objectives")
    _h2(doc, "2.1 Background & Problem Statement")
    _body(
        doc,
        "Modern e-commerce retailers generate massive transactional logs every day, yet raw point-of-sale data "
        "is routinely corrupted by missing customer identifiers, exact duplicate entries, product cancellations, "
        "pricing errors, and extreme wholesale outliers. Without structured data mining, retailers cannot accurately "
        "identify which customers are about to churn, forecast next-quarter customer spend, uncover high-lift "
        "cross-sell bundles, distinguish loyal VIPs from hibernating accounts, or flag anomalous transactions.",
    )
    _h2(doc, "2.2 Project Objectives")
    _bullet(doc, "Audit, clean, deduplicate, impute, and standardize a large real-world retail dataset.", "Data Quality & Prep: ")
    _bullet(doc, "Produce clear visual diagnostics (histograms, boxplots, heatmaps, correlation matrices) with actionable interpretations.", "Exploratory Visual Analytics: ")
    _bullet(doc, "Implement and benchmark all six major syllabus techniques—Classification, Clustering, Association Rules, Regression, Outlier Detection, and Similarity/Dissimilarity Measures.", "100% Syllabus Coverage: ")
    _bullet(doc, "Eliminate target leakage using a strict temporal train/target window split (Dec 2010–Aug 2011 features predicting Sep–Dec 2011 outcomes).", "Rigorous Evaluation: ")
    _bullet(doc, "Deploy trained models behind an interactive Streamlit dashboard, a FastAPI REST service, and a SQLite persistence layer supporting live scoring and real-time CSV dataset profiling.", "Bonus Deployment Features: ")

    _h2(doc, "2.3 Syllabus Coverage Matrix")
    _add_styled_table(
        doc,
        ["Assignment Requirement", "ShopPulse DM Implementation", "Coverage"],
        [
            ["1. Data Collection & Preparation", "UCI Online Retail (541,909 rows), dedup, modal impute, cancel/invalid filter, RFM", "100%"],
            ["2. Data Visualization", "13 high-res matplotlib figures + interactive Altair charts in Streamlit", "100%"],
            ["3a. Classification", "LogReg, Decision Tree, Random Forest, KNN, Naive Bayes, XGBoost (5-fold CV)", "100%"],
            ["3b. Clustering", "K-Means, Agglomerative Ward, DBSCAN + Elbow, Silhouette, PCA 2D/3D", "100%"],
            ["3c. Association Rule Mining", "Pure-Python Bitmask Apriori AND FP-Tree FP-Growth with Lift/Leverage/Conviction", "100%"],
            ["3d. Prediction / Regression", "Linear, Ridge, Decision Tree, Random Forest, XGBoost (log1p & GBP)", "100%"],
            ["3e. Outlier Detection", "Z-Score, IQR Tukey Fences, Isolation Forest, Local Outlier Factor (Consensus)", "100%"],
            ["3f. Similarity / Dissimilarity", "Euclidean, Manhattan, Minkowski (p=3), Cosine, Jaccard + live recommender", "100%"],
            ["4. Performance Evaluation", "Multi-metric comparison tables, ROC curves, confusion matrices, runtime logs", "100%"],
            ["5. Report & Presentation", "Structured Word Report (.docx) + 15-slide PowerPoint Deck (.pptx)", "100%"],
            ["Bonus Features", "Web GUI, Real-time CSV Upload, Joblib Deployment, FastAPI REST, SQLite DB", "All Met"],
        ],
        col_widths=[2.1, 3.7, 0.8],
    )

    # ------------------------------------------------------------ 3. METHODOLOGY
    _h1(doc, "3. Methodology & System Architecture")
    _body(
        doc,
        "ShopPulse DM follows an adapted CRISP-DM (Cross-Industry Standard Process for Data Mining) workflow "
        "implemented as modular Python packages under src/. All steps are executed reproducibly via "
        "`python -m src.run_pipeline`, which persists cleaned datasets to data/, trained models to models/, "
        "high-resolution figures to reports/figures/, comprehensive metrics to reports/results.json, and execution "
        "history to SQLite (data/shoppulse.db).",
    )
    _bullet(doc, "src/data_prep.py — Automated ingestion, auditing, cleaning, modal imputation, RFM engineering, and temporal splitting.")
    _bullet(doc, "src/classification.py & src/regression.py — Leak-free supervised benchmarks with stratified/standard 5-fold cross-validation.")
    _bullet(doc, "src/clustering.py — Unsupervised segmentation comparing centroid, hierarchical, and density-based clustering.")
    _bullet(doc, "src/association_rules.py — Dual pure-Python Bitmask Apriori and FP-Growth market basket miners.")
    _bullet(doc, "src/outlier_detection.py & src/similarity.py — Statistical/ML anomaly consensus and 5-metric proximity engine.")
    _bullet(doc, "app.py & api.py — Interactive Streamlit analytics portal and FastAPI REST inference service backed by SQLite.")

    # ------------------------------------------------------------ 4. DATA PREP
    _h1(doc, "4. Data Collection, Cleaning & Preprocessing")
    _body(
        doc,
        "The project uses the real-world UCI Online Retail dataset (Chen, Sain & Guo, 2012), capturing UK-based "
        "online gift-ware transactions between December 2010 and December 2011. Raw data contains 541,909 line items "
        "across 8 attributes (InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country).",
    )
    _add_styled_table(
        doc,
        ["Audit Check / Cleaning Step", "Affected Rows", "Action Taken"],
        [
            ["Raw Input Records", f"{prep['raw_rows']:,}", "Loaded with latin-1 encoding"],
            ["Exact Duplicate Rows", f"{prep['removed_duplicates']:,}", "Removed via drop_duplicates()"],
            ["Missing CustomerID", f"{prep['missing_before']['CustomerID']:,}", "Dropped (cannot assign to customer)"],
            ["Missing Description", f"{prep['missing_before']['Description']:,}", f"Imputed {prep['descriptions_imputed_by_stockcode']:,} via modal StockCode lookup"],
            ["Cancelled Invoices ('C' prefix)", f"{prep['cancelled_invoices_rows']:,}", "Filtered out to avoid negative revenue distortion"],
            ["Non-Positive Qty / UnitPrice", f"{prep['negative_or_zero_qty_rows']:,} / {prep['non_positive_price_rows']:,}", "Removed invalid returns / zero-price adjustments"],
            ["Non-Product Admin Codes", f"{prep['removed_admin_codes']:,}", "Removed POST, M, D, BANK CHARGES, DOT, etc."],
            ["Final Cleaned Dataset", f"{prep['clean_rows']:,}", f"{prep['retention_rate_pct']}% retained | {prep['unique_customers']:,} customers | {prep['unique_products']:,} SKUs"],
        ],
        col_widths=[2.3, 1.5, 2.8],
    )
    _figure(doc, FIGURES_DIR / "01_data_cleaning_funnel.png", "Figure 1: Data cleaning funnel showing row retention and raw data quality anomalies identified.")
    _body(
        doc,
        f"In addition to cleaning, 21 customer-level behavioral features were engineered—including Recency, Frequency, "
        f"Monetary, TotalQuantity, UniqueProducts, AvgOrderValue, Tenure, ActiveSpan, inter-purchase gap statistics, "
        f"WeekendRatio, AvgHour, and rolling 30/60-day spend momentum. To prevent target leakage in supervised models, "
        f"features were computed strictly before {prep['temporal_split_date']} ({prep['temporal_customers']:,} customers), "
        f"while churn ({prep['churn_rate_pct']}% churn rate) and future spend were observed on or after {prep['temporal_split_date']}.",
        bold_prefix="Feature Engineering & Temporal Split: ",
    )

    # ------------------------------------------------------------ 5. EDA & VISUALIZATIONS
    _h1(doc, "5. Exploratory Data Analysis & Visual Interpretations")
    _figure(doc, FIGURES_DIR / "02_eda_revenue_trends.png", "Figure 2: Monthly revenue trajectory and top 10 international markets (excluding UK).")
    _body(
        doc,
        "Revenue displays strong Q4 seasonality, accelerating sharply from September 2011 and peaking in November 2011 "
        "ahead of the holiday season (December 2011 reflects partial-month data through Dec 9). Geographically, the "
        "United Kingdom dominates total revenue, while Netherlands, Ireland, Germany, France, and Australia lead "
        "international sales—highlighting clear regional expansion and wholesale hub patterns.",
        bold_prefix="Interpretation (Figure 2): ",
    )

    _figure(doc, FIGURES_DIR / "03_eda_distributions_boxplots.png", "Figure 3: RFM distributions, log-transformed feature boxplots, and shopping activity heatmap.")
    _body(
        doc,
        "Customer Recency is right-skewed with a recent buyer cluster alongside a long tail of dormant customers. "
        "Monetary spend spans multiple orders of magnitude (necessitating log1p transformation before distance-based "
        "clustering and regression). Boxplots confirm heavy upper-end outliers (wholesale accounts), while the temporal "
        "heatmap reveals peak order activity Tuesday through Thursday between 10:00 and 15:00, with virtually no Saturday orders.",
        bold_prefix="Interpretation (Figure 3): ",
    )

    _figure(doc, FIGURES_DIR / "04_correlation_matrix.png", "Figure 4: Pearson correlation heatmap of customer behavioral features.")
    _body(
        doc,
        "Frequency, Monetary, TotalQuantity, and UniqueProducts exhibit strong positive collinearity (reflecting engaged "
        "repeat/wholesale buyers), while Recency correlates negatively with Frequency and Tenure. Shopping hour and weekend "
        "ratio are largely orthogonal to spend, providing independent behavioral signal for supervised models.",
        bold_prefix="Interpretation (Figure 4): ",
    )

    # ------------------------------------------------------------ 6. DATA MINING TECHNIQUES
    _h1(doc, "6. Implementation of Data Mining Techniques")

    # 6.1 Classification
    _h2(doc, "6.1 Classification — Leak-Free Customer Churn Prediction")
    _body(
        doc,
        f"Six diverse classification algorithms were trained on {clf['train_size']:,} customers and evaluated on "
        f"{clf['test_size']:,} held-out customers with 5-fold stratified cross-validation. Target Is_Churn = 1 indicates "
        f"a customer active prior to {prep['temporal_split_date']} who made zero purchases during the subsequent Q4 window "
        f"(overall churn rate: {clf['class_balance_churn_pct']}%).",
    )
    _add_styled_table(
        doc,
        ["Algorithm", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV AUC", "Time (ms)"],
        [
            [r["model"], f"{r['accuracy']:.4f}", f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1']:.4f}", f"{r['roc_auc']:.4f}", f"{r['cv_auc_mean']:.4f}", f"{r['train_ms']:.1f}"]
            for r in clf["comparison"]
        ],
        col_widths=[1.75, 0.72, 0.72, 0.65, 0.65, 0.72, 0.68, 0.71],
    )
    _figure(doc, FIGURES_DIR / "05_classification_comparison.png", "Figure 5: Classification metrics benchmark and ROC curves across 6 algorithms.")
    _figure(doc, FIGURES_DIR / "06_classification_cm_importance.png", f"Figure 6: Confusion matrix and top 12 predictors for best classifier ({clf['best_model']}).")
    _body(
        doc,
        f"{clf['best_model']} achieved the highest test ROC-AUC ({clf['best_metrics']['roc_auc']:.4f}, "
        f"accuracy = {clf['best_metrics']['accuracy']:.4f}, F1 = {clf['best_metrics']['f1']:.4f}), "
        "demonstrating that well-regularized linear boundaries generalize strongly on standardized RFM + momentum features. "
        "Meanwhile, Random Forest led 5-fold CV AUC (0.7492) and XGBoost achieved 0.7481 CV AUC, showing strong ensemble ranking power. "
        "Gaussian Naive Bayes achieved the highest Recall (0.8509) and F1 (0.6539), making it useful when catching potential churners "
        "matters more than minimizing false alarms. Notably, the strict temporal split prevents the artificial 95%+ accuracy typical "
        "of leaky random splits.",
        bold_prefix="Key Insight: ",
    )

    # 6.2 Clustering
    _h2(doc, "6.2 Clustering — RFM Customer Segmentation")
    _body(
        doc,
        "Customer segmentation was evaluated across three fundamentally different clustering paradigms—centroid-based "
        "(K-Means), hierarchical (Agglomerative Ward), and density-based (DBSCAN)—using log1p-transformed standardized "
        "Recency, Frequency, Monetary, UniqueProducts, and AvgOrderValue features.",
    )
    _add_styled_table(
        doc,
        ["Algorithm", "Clusters", "Noise Points", "Silhouette ↑", "Davies-Bouldin ↓", "Calinski-Harabasz ↑", "Time (ms)"],
        [
            [r["algorithm"], str(r["n_clusters"]), f"{r['noise_points']} ({r['noise_pct']}%)", f"{r['silhouette']:.4f}", str(r["davies_bouldin"]), f"{r['calinski_harabasz']:.1f}", f"{r['runtime_ms']:.1f}"]
            for r in cl["comparison"]
        ],
        col_widths=[1.85, 0.65, 0.95, 0.82, 0.95, 0.95, 0.65],
    )
    _figure(doc, FIGURES_DIR / "07_clustering_elbow_pca.png", "Figure 7: K-Means Elbow method, Silhouette sweep, and 2D PCA projection of customer segments.")
    _add_styled_table(
        doc,
        ["Segment Name", "Customers", "Cust %", "Rev %", "Avg Recency", "Avg Freq", "Avg Monetary (£)"],
        [
            [p["Segment"], f"{p['Customers']:,}", f"{p['Customer_Share_Pct']:.1f}%", f"{p['Revenue_Share_Pct']:.1f}%", f"{p['Avg_Recency']:.1f} d", f"{p['Avg_Frequency']:.1f}", f"£{p['Avg_Monetary']:,.2f}"]
            for p in cl["profiles"]
        ],
        col_widths=[1.65, 0.78, 0.65, 0.65, 0.92, 0.72, 1.23],
    )
    _figure(doc, FIGURES_DIR / "08_cluster_profiles.png", "Figure 8: Customer share vs. revenue share and actual RFM means heatmap across segments.")
    top_seg = cl["profiles"][0]
    _body(
        doc,
        f"The '{top_seg['Segment']}' tier represents just {top_seg['Customer_Share_Pct']:.1f}% of customers ({top_seg['Customers']:,} buyers) "
        f"yet generates {top_seg['Revenue_Share_Pct']:.1f}% of total revenue (£{top_seg['Total_Revenue']:,.2f})—a textbook Pareto concentration. "
        "Although DBSCAN reported a slightly higher Silhouette score (0.2576 vs. 0.2376 for K-Means), it discarded 350 customers (8.08%) as noise "
        "and collapsed the remainder into only 2 broad groups. K-Means (k=4) achieved the highest Calinski-Harabasz index (2,021.5), assigned 100% of "
        "customers, and produced four clear, actionable marketing tiers.",
        bold_prefix="Pareto Insight: ",
    )

    # 6.3 Association Rules
    _h2(doc, "6.3 Association Rule Mining — Apriori vs. FP-Growth")
    meta = assoc["meta"]
    _body(
        doc,
        f"Two classic frequent itemset algorithms were implemented from scratch in pure Python—Bitmask Apriori and "
        f"FP-Tree FP-Growth—and evaluated on {meta['num_transactions']:,} real UK transaction baskets across the top "
        f"{meta['top_items_pool']} products (min_support={assoc['parameters']['min_support']}, "
        f"min_confidence={assoc['parameters']['min_confidence']}, min_lift={assoc['parameters']['min_lift']}). "
        f"Both algorithms discovered the exact same frequent itemsets (match = {assoc['exact_match_itemsets']}).",
    )
    _add_styled_table(
        doc,
        ["Algorithm", "Frequent Itemsets", "Rules Found", "Avg Lift", "Max Lift", "Runtime (ms)"],
        [
            [r["algorithm"], str(r["frequent_itemsets"]), str(r["rules_found"]), f"{r['avg_lift']:.3f}", f"{r['max_lift']:.3f}", f"{r['runtime_ms']:.1f}"]
            for r in assoc["comparison"]
        ],
        col_widths=[1.7, 1.15, 0.9, 0.85, 0.85, 1.15],
    )
    _add_styled_table(
        doc,
        ["Antecedent(s)", "Consequent(s)", "Support", "Confidence", "Lift"],
        [
            [r["antecedents"][:36], r["consequents"][:36], f"{r['support']:.4f}", f"{r['confidence']:.4f}", f"{r['lift']:.2f}x"]
            for r in assoc["top_rules"][:8]
        ],
        col_widths=[2.15, 2.15, 0.78, 0.82, 0.7],
    )
    _figure(doc, FIGURES_DIR / "09_association_rules.png", "Figure 9: Support vs. confidence scatter (colored by lift) and top 10 co-purchase rules.")

    # 6.4 Regression
    _h2(doc, "6.4 Prediction / Regression — Future Customer Spend")
    _body(
        doc,
        "Five regression algorithms predicted log(1 + Future_Spend) for the Sep–Dec 2011 holdout window. Evaluating "
        "in log1p scale stabilizes extreme wholesale spend variance, while inverse-transformed GBP metrics convey "
        "direct business accuracy.",
    )
    _add_styled_table(
        doc,
        ["Algorithm", "R² (log1p)", "RMSE (log)", "MAE (log)", "CV R²", "MAE (£)", "RMSE (£)", "Time (ms)"],
        [
            [r["model"], f"{r['r2_log']:.4f}", f"{r['rmse_log']:.4f}", f"{r['mae_log']:.4f}", f"{r['cv_r2_mean']:.4f}", f"£{r['mae_gbp']:,.0f}", f"£{r['rmse_gbp']:,.0f}", f"{r['train_ms']:.1f}"]
            for r in reg["comparison"]
        ],
        col_widths=[1.55, 0.74, 0.74, 0.72, 0.68, 0.72, 0.78, 0.67],
    )
    _figure(doc, FIGURES_DIR / "10_regression_comparison.png", "Figure 10: Regression R² comparison and actual vs. predicted scatter for the best model.")
    _body(
        doc,
        "Random Forest achieved the best log-scale accuracy (R² = 0.2358, RMSE_log = 2.8562, CV R² = 0.2713) and the strongest "
        "original-scale reliability (R²_GBP = 0.1396, MAE = £793.13). Critically, unbounded Linear and Ridge regressions performed "
        "poorly after inverse expm1 back-transformation (R²_GBP ≈ -64.5, RMSE ≈ £57,014) because even minor log-space over-predictions "
        "for extreme wholesale accounts explode exponentially in pounds. Tree ensembles naturally bound predictions within training leaves, "
        "demonstrating why model selection must consider inverse-transform stability.",
        bold_prefix="Key Technical Finding: ",
    )

    # 6.5 Outlier Detection
    _h2(doc, "6.5 Outlier & Anomaly Detection")
    _body(
        doc,
        "Four complementary anomaly detection algorithms—statistical (Z-Score, Tukey IQR Fences) and machine learning "
        "(Isolation Forest, Local Outlier Factor)—were executed at both the customer level and the invoice level. "
        "Customers flagged by at least 2 of 4 methods are labeled consensus outliers.",
    )
    _add_styled_table(
        doc,
        ["Method (Customer Level)", "Outliers Flagged", "Outlier %", "Runtime (ms)"],
        [
            [r["method"], str(r["outliers_flagged"]), f"{r['outlier_pct']:.2f}%", f"{r['runtime_ms']:.2f}"]
            for r in out["customer_level"]["comparison"]
        ],
        col_widths=[2.4, 1.4, 1.2, 1.6],
    )
    _figure(doc, FIGURES_DIR / "11_outlier_detection.png", "Figure 11: Comparison of outlier detection methods and consensus anomalies in log(Frequency) vs. log(Monetary).")
    _add_styled_table(
        doc,
        ["Customer Group", "Count", "Avg Monetary (£)", "Avg Frequency", "Avg Recency (d)", "Revenue Share"],
        [
            [p["group"], f"{p['count']:,}", f"£{p['avg_monetary']:,.2f}", f"{p['avg_frequency']:.1f}", f"{p['avg_recency']:.1f}", f"{p['revenue_share_pct']:.1f}%"]
            for p in out["profile_compare"]
        ],
        col_widths=[1.65, 0.75, 1.2, 0.95, 1.05, 1.0],
    )

    # 6.6 Similarity Measures
    _h2(doc, "6.6 Similarity & Dissimilarity Measures")
    _body(
        doc,
        "Five classic proximity metrics were computed across standardized behavioral profiles (Euclidean, Manhattan, "
        "Minkowski p=3, Cosine) and binary product-basket purchase sets (Jaccard), powering both a live nearest-neighbor "
        "customer lookup and an item-to-item product co-purchase recommender.",
    )
    _add_styled_table(
        doc,
        ["Measure", "Interpretation", "Mean", "Std", "Min", "Max"],
        [
            [k, v["type"], f"{v['mean']:.4f}", f"{v['std']:.4f}", f"{v['min']:.4f}", f"{v['max']:.4f}"]
            for k, v in sim["summary_stats"].items()
        ],
        col_widths=[1.55, 2.05, 0.75, 0.75, 0.75, 0.75],
    )
    _figure(doc, FIGURES_DIR / "12_similarity_heatmaps.png", "Figure 12: Pairwise Euclidean distance, Cosine similarity, and Jaccard basket similarity heatmaps.")

    # ------------------------------------------------------------ 7. EFFICIENCY & COMPARISON
    _h1(doc, "7. Comparative Performance & Efficiency Analysis")
    _figure(doc, FIGURES_DIR / "13_algorithm_efficiency.png", "Figure 13: Computational runtime comparison across all implemented data mining algorithms (log scale).")
    _body(
        doc,
        "Linear/statistical estimators (Z-Score, IQR, Linear/Ridge Regression, Logistic Regression, Gaussian NB) train "
        "in under 60 ms, making them ideal for real-time edge inference. Ensemble tree methods (Random Forest, XGBoost) "
        "require higher training time (~1.0–2.5 s) but capture non-linear interactions and avoid catastrophic extrapolation. "
        "Interestingly, while FP-Growth theoretically eliminates candidate generation, our pure-Python Bitmask Apriori ran "
        "~12.9× faster (74.1 ms vs. 957.9 ms) because Python arbitrary-precision integer bitwise AND and .bit_count() execute "
        "in compiled C, whereas recursive FP-Tree node traversal incurs Python object overhead—both yielded identical sets of "
        "148 frequent itemsets and 116 rules.",
    )

    # ------------------------------------------------------------ 8. BONUS & DEPLOYMENT
    _h1(doc, "8. Bonus Features & Deployment Architecture")
    _bullet(doc, "Multi-page interactive web app (app.py) built with Streamlit + Altair covering all 6 techniques, interactive rule sliders, PCA cluster filtering, and live recommendations.", "Interactive Web GUI & Dashboard: ")
    _bullet(doc, "Users can upload any CSV dataset directly in the browser for automated missing/duplicate profiling and SQLite logging.", "Real-Time Dataset Integration: ")
    _bullet(doc, "Four trained artifacts persisted with joblib (churn_classifier.joblib, spend_regressor.joblib, customer_clusterer.joblib, outlier_detector.joblib) power instant scoring in both UI and REST API.", "ML Model Deployment: ")
    _bullet(doc, "FastAPI service (api.py) exposes /health, /metrics, /predict, and /recommend/{product_name} with automatic OpenAPI/Swagger documentation.", "REST API Service: ")
    _bullet(doc, "Relational audit store (data/shoppulse.db) logs pipeline runs, live predictions, and uploaded dataset summaries.", "SQLite Database Integration: ")

    # Embed dashboard screenshots if captured
    shots = sorted(SCREENSHOTS_DIR.glob("*.png"))
    if shots:
        _h2(doc, "8.1 Dashboard Screenshots")
        for idx, shot in enumerate(shots[:4], 1):
            label = shot.stem.replace("_", " ").title()
            _figure(doc, shot, f"Screenshot {idx}: ShopPulse DM Interactive Dashboard — {label}.", width_in=6.2)

    # ------------------------------------------------------------ 9. FINDINGS & CONCLUSION
    _h1(doc, "9. Key Findings, Recommendations & Conclusion")
    _h2(doc, "9.1 Actionable Business Recommendations")
    _bullet(doc, "Prioritize VIP account protection for the Champions segment—small cohort generating a disproportionately large share of revenue.", "Protect Top Revenue Tier: ")
    _bullet(doc, "Deploy the trained churn classifier weekly to trigger automated retention offers for accounts with churn probability > 0.60 and declining 60-day spend momentum.", "Proactive Churn Intervention: ")
    _bullet(doc, "Bundle high-lift co-purchased products (e.g., matching teacup sets and complementary decor discovered by FP-Growth) at checkout.", "Cross-Sell Bundling: ")
    _bullet(doc, "Route consensus outlier accounts to a dedicated B2B wholesale channel rather than letting bulk swings distort retail KPIs.", "Separate Wholesale Accounts: ")

    _h2(doc, "9.2 Conclusion & Future Work")
    _body(
        doc,
        "ShopPulse DM successfully demonstrates end-to-end mastery of Data Mining concepts across 100% of the core "
        "BSIT-7-A syllabus—transforming 541,909 noisy real-world transactions into verified, deployed intelligence. "
        "Future enhancements include deep sequence modeling (GRU/Transformer) for next-basket prediction, SHAP "
        "explainability per customer prediction, and cloud container deployment with live PostgreSQL streaming.",
    )

    # ------------------------------------------------------------ 10. REFERENCES
    _h1(doc, "10. References")
    refs = [
        "[1] D. Chen, S. L. Sain, and K. Guo, 'Data mining for the online retail industry: A case study of RFM model-based customer segmentation using data mining,' J. Database Mark. Cust. Strategy Manag., vol. 19, no. 3, pp. 197–208, 2012. (UCI Machine Learning Repository).",
        "[2] J. Han, M. Kamber, and J. Pei, Data Mining: Concepts and Techniques, 3rd ed. Morgan Kaufmann, 2011.",
        "[3] R. Agrawal and R. Srikant, 'Fast algorithms for mining association rules in large databases,' Proc. 20th VLDB Conf., pp. 487–499, 1994.",
        "[4] J. Han, J. Pei, and Y. Yin, 'Mining frequent patterns without candidate generation,' Proc. ACM SIGMOD, pp. 1–12, 2000.",
        "[5] T. Chen and C. Guestrin, 'XGBoost: A scalable tree boosting system,' Proc. 22nd ACM SIGKDD, pp. 785–794, 2016.",
        "[6] F. T. Liu, K. M. Ting, and Z.-H. Zhou, 'Isolation Forest,' Proc. 8th IEEE ICDM, pp. 413–422, 2008.",
        "[7] M. M. Breunig, H.-P. Kriegel, R. T. Ng, and J. Sander, 'LOF: Identifying density-based local outliers,' Proc. ACM SIGMOD, pp. 93–104, 2000.",
        "[8] F. Pedregosa et al., 'Scikit-learn: Machine Learning in Python,' J. Mach. Learn. Res., vol. 12, pp. 2825–2830, 2011.",
    ]
    for rtxt in refs:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.left_indent = Inches(0.28)
        p.paragraph_format.first_line_indent = Inches(-0.28)
        rr = p.add_run(rtxt)
        rr.font.size = Pt(8.6)
        rr.font.color.rgb = SLATE_RGB

    out_path = REPORTS_DIR / "ShopPulse_DM_Final_Report.docx"
    doc.save(out_path)
    return out_path


if __name__ == "__main__":
    p = generate_report()
    print(f"Report saved to: {p}")
