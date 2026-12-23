"""Generate polished 15-slide widescreen PowerPoint Presentation (.pptx)."""
from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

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

NAVY = RGBColor(0x0F, 0x2B, 0x46)
BLUE = RGBColor(0x1D, 0x5B, 0x8F)
TEAL = RGBColor(0x0E, 0x9A, 0xA7)
CORAL = RGBColor(0xD9, 0x5D, 0x39)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xF1, 0xF5, 0xF9)
SLATE = RGBColor(0x47, 0x55, 0x69)
DARK = RGBColor(0x1E, 0x29, 0x3B)


def _add_rect(slide, left, top, width, height, fill_rgb, line_rgb=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_rgb
    if line_rgb is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_rgb
    return shp


def _add_run(p, text: str):
    r = p.add_run()
    r.text = str(text)
    return r


def _header(slide, title: str, subtitle: str = "", page_num: int = 1) -> None:
    _add_rect(slide, Inches(0), Inches(0), Inches(13.333), Inches(0.95), NAVY)
    _add_rect(slide, Inches(0), Inches(0.95), Inches(13.333), Inches(0.06), TEAL)

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.16), Inches(11.6), Inches(0.45))
    tf = tb.text_frame
    tf.margin_left = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = _add_run(p, title)
    r.font.size = Pt(22)
    r.font.bold = True
    r.font.color.rgb = WHITE

    if subtitle:
        sb = slide.shapes.add_textbox(Inches(0.55), Inches(0.58), Inches(11.5), Inches(0.3))
        stf = sb.text_frame
        stf.margin_left = stf.margin_top = 0
        sp = stf.paragraphs[0]
        sr = _add_run(sp, subtitle)
        sr.font.size = Pt(10.5)
        sr.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # Footer
    _add_rect(slide, Inches(0), Inches(7.16), Inches(13.333), Inches(0.34), LIGHT)
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.2), Inches(10.0), Inches(0.25))
    fp = ft.text_frame.paragraphs[0]
    fr = _add_run(fp, f"{UNIVERSITY}  |  {COURSE} ({CLASS_SECTION})  •  {CLO} Final Semester Project  |  {DATE_LABEL}")
    fr.font.size = Pt(8.5)
    fr.font.color.rgb = SLATE

    pg = slide.shapes.add_textbox(Inches(12.2), Inches(7.2), Inches(0.65), Inches(0.25))
    pp = pg.text_frame.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pr = _add_run(pp, str(page_num))
    pr.font.size = Pt(8.5)
    pr.font.bold = True
    pr.font.color.rgb = NAVY


def _kpi_card(slide, left, top, w, h, label: str, val: str, sub: str, accent=TEAL) -> None:
    _add_rect(slide, left, top, w, h, WHITE, RGBColor(0xE2, 0xE8, 0xF0))
    _add_rect(slide, left, top, w, Inches(0.08), accent)
    tb = slide.shapes.add_textbox(left + Inches(0.16), top + Inches(0.18), w - Inches(0.32), h - Inches(0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    r1 = _add_run(p1, label.upper())
    r1.font.size = Pt(8.5)
    r1.font.bold = True
    r1.font.color.rgb = SLATE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(4)
    r2 = _add_run(p2, val)
    r2.font.size = Pt(22)
    r2.font.bold = True
    r2.font.color.rgb = NAVY

    p3 = tf.add_paragraph()
    p3.space_before = Pt(2)
    r3 = _add_run(p3, sub)
    r3.font.size = Pt(8.8)
    r3.font.color.rgb = SLATE


def _bullets(slide, left, top, w, h, items: list[tuple[str, str]], font_size: int = 12.5) -> None:
    tb = slide.shapes.add_textbox(left, top, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for idx, (head, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        r0 = _add_run(p, "▪  ")
        r0.font.color.rgb = TEAL
        r0.font.bold = True
        r0.font.size = Pt(font_size)
        if head:
            rh = _add_run(p, head)
            rh.font.bold = True
            rh.font.color.rgb = NAVY
            rh.font.size = Pt(font_size)
        rb = _add_run(p, body)
        rb.font.color.rgb = DARK
        rb.font.size = Pt(font_size)


def _pic(slide, path: Path, left, top, width=None, height=None) -> None:
    if not path.exists():
        return
    if width and height:
        slide.shapes.add_picture(str(path), left, top, width=width, height=height)
    elif width:
        slide.shapes.add_picture(str(path), left, top, width=width)
    elif height:
        slide.shapes.add_picture(str(path), left, top, height=height)


def _notes(slide, text: str) -> None:
    ns = slide.notes_slide
    ns.notes_text_frame.text = text


def generate_presentation() -> Path:
    with open(RESULTS_JSON_PATH, "r", encoding="utf-8") as f:
        res = json.load(f)

    prep = res["data_prep"]
    clf = res["classification"]
    cl = res["clustering"]
    assoc = res["association_rules"]
    reg = res["regression"]
    out = res["outlier_detection"]
    sim = res["similarity"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # SLIDE 1: Title Slide
    s1 = prs.slides.add_slide(blank)
    _add_rect(s1, Inches(0), Inches(0), Inches(13.333), Inches(7.5), NAVY)
    _add_rect(s1, Inches(0), Inches(0), Inches(0.32), Inches(7.5), TEAL)
    _add_rect(s1, Inches(0.32), Inches(0), Inches(0.08), Inches(7.5), CORAL)

    tb = s1.shapes.add_textbox(Inches(1.05), Inches(1.45), Inches(11.3), Inches(4.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    r0 = _add_run(p0, f"{UNIVERSITY.upper()}  •  {DEPARTMENT}")
    r0.font.size = Pt(13)
    r0.font.bold = True
    r0.font.color.rgb = TEAL

    p1 = tf.add_paragraph()
    p1.space_before = Pt(22)
    r1 = _add_run(p1, "ShopPulse DM")
    r1.font.size = Pt(48)
    r1.font.bold = True
    r1.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(6)
    r2 = _add_run(p2, "E-Commerce Customer Intelligence & Revenue Mining Suite")
    r2.font.size = Pt(22)
    r2.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    p3 = tf.add_paragraph()
    p3.space_before = Pt(28)
    r3 = _add_run(p3, f"{COURSE} ({CLASS_SECTION})  •  Final Semester Project  •  {CLO} Evaluation\nReal-World Dataset • 6 Core Techniques (100% Syllabus) • Live Dashboard & REST API\n{DATE_LABEL}  |  Presented by: {STUDENT_NAME} ({ENROLLMENT_ID})")
    r3.font.size = Pt(13)
    r3.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    _notes(s1, "Welcome judges/instructor. Present ShopPulse DM as a 100% syllabus-covering Data Mining system with live deployment.")

    # SLIDE 2: Executive KPIs & Objectives
    s2 = prs.slides.add_slide(blank)
    _header(s2, "Executive Summary & Key Highlights", "Comprehensive real-world Data Mining on UCI Online Retail (Dec 2010 – Dec 2011)", 2)
    _kpi_card(s2, Inches(0.55), Inches(1.3), Inches(2.3), Inches(1.45), "Clean Rows", f"{prep['clean_rows']:,}", f"{prep['retention_rate_pct']}% of {prep['raw_rows']:,} raw", NAVY)
    _kpi_card(s2, Inches(3.03), Inches(1.3), Inches(2.3), Inches(1.45), "Total Revenue", f"£{prep['total_revenue']/1e6:.2f}M", f"{prep['unique_customers']:,} customers", TEAL)
    _kpi_card(s2, Inches(5.51), Inches(1.3), Inches(2.3), Inches(1.45), "Best Churn AUC", f"{clf['best_metrics']['roc_auc']:.4f}", clf["best_model"], CORAL)
    _kpi_card(s2, Inches(7.99), Inches(1.3), Inches(2.3), Inches(1.45), "Best Spend R²", f"{reg['best_metrics']['r2_log']:.4f}", f"{reg['best_model']} (log1p)", BLUE)
    _kpi_card(s2, Inches(10.47), Inches(1.3), Inches(2.3), Inches(1.45), "Basket Rules", f"{assoc['comparison'][1]['rules_found']}", f"Max Lift {assoc['comparison'][1]['max_lift']}x", TEAL)

    _bullets(
        s2, Inches(0.65), Inches(3.15), Inches(12.0), Inches(3.6),
        [
            ("Problem: ", "Raw e-commerce transactions are noisy (missing IDs, duplicates, cancellations, wholesale skew), preventing proactive retention, accurate forecasting, and cross-sell discovery."),
            ("100% Syllabus Coverage: ", "Implements all 6 core techniques — Classification, Clustering, Association Rules, Regression, Outlier Detection, and Similarity/Dissimilarity Measures (requirement: ≥80%)."),
            ("Leak-Free Evaluation: ", f"Supervised models use a strict temporal split ({prep['temporal_split_date']}): prior behavior predicts future Q4 churn & spend with zero target leakage."),
            ("Bonus Engineering: ", "Interactive Streamlit dashboard, FastAPI REST API, SQLite audit database, joblib model deployment, and real-time CSV upload profiling."),
        ],
        font_size=13.5,
    )

    # SLIDE 3: Syllabus Coverage & Architecture
    s3 = prs.slides.add_slide(blank)
    _header(s3, "System Architecture & 100% Syllabus Coverage", "Modular CRISP-DM Python pipeline powering analytics, API, and web dashboard", 3)
    stages = [
        ("1. Data Prep", "Audit, dedup,\nimpute, RFM,\ntemporal split", NAVY),
        ("2. EDA & Viz", "13 PNG figures\n+ Altair charts\n& heatmaps", BLUE),
        ("3. Supervised", "6 Classifiers\n5 Regressors\n5-Fold CV", TEAL),
        ("4. Pattern Mining", "3 Clusterers\nApriori & FP-\nGrowth rules", CORAL),
        ("5. Anomaly & Sim", "4 Outlier algos\n5 Similarity\nmetrics", NAVY),
        ("6. Deployment", "Streamlit UI\nFastAPI + SQLite\nJoblib models", TEAL),
    ]
    for i, (ttl, desc, col) in enumerate(stages):
        left = Inches(0.55 + i * 2.06)
        _add_rect(s3, left, Inches(1.45), Inches(1.86), Inches(1.65), col)
        tb = s3.shapes.add_textbox(left + Inches(0.1), Inches(1.6), Inches(1.66), Inches(1.38))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = _add_run(p, ttl + "\n\n")
        r.font.bold = True
        r.font.size = Pt(12.5)
        r.font.color.rgb = WHITE
        rb = _add_run(p, desc)
        rb.font.size = Pt(10)
        rb.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    _bullets(
        s3, Inches(0.65), Inches(3.55), Inches(12.0), Inches(3.3),
        [
            ("Reproducible Pipeline: ", "`python -m src.run_pipeline` runs every stage end-to-end and logs execution summaries into SQLite."),
            ("Persisted Artifacts: ", "All cleaned datasets (data/), trained joblib models (models/), results JSON, and 220-DPI figures are saved automatically."),
            ("Interactive Demo Ready: ", "Streamlit web app (`app.py`) lets evaluators adjust rule thresholds, filter clusters, upload CSVs, and score new customers live."),
            ("REST API Ready: ", "FastAPI service (`api.py`) exposes /predict, /metrics, /recommend, and /health endpoints."),
        ],
        font_size=13,
    )

    # SLIDE 4: Data Cleaning
    s4 = prs.slides.add_slide(blank)
    _header(s4, "Data Collection, Audit & Preprocessing", "Systematic cleaning transformed noisy UCI Online Retail logs into modeling-ready data", 4)
    _pic(s4, FIGURES_DIR / "01_data_cleaning_funnel.png", Inches(0.45), Inches(1.3), width=Inches(12.4))
    _bullets(
        s4, Inches(0.65), Inches(5.95), Inches(12.0), Inches(1.1),
        [
            ("Key Fixes: ", f"Removed {prep['removed_duplicates']:,} exact duplicates, {prep['cancelled_invoices_rows']:,} cancelled rows, imputed {prep['descriptions_imputed_by_stockcode']:,} descriptions via modal StockCode lookup, and engineered 21 RFM/behavioral features."),
        ],
        font_size=11.5,
    )

    # SLIDE 5: EDA Trends
    s5 = prs.slides.add_slide(blank)
    _header(s5, "EDA — Revenue Seasonality & Geographic Reach", "Strong Q4 peak and concentrated UK/European demand profile", 5)
    _pic(s5, FIGURES_DIR / "02_eda_revenue_trends.png", Inches(0.45), Inches(1.32), width=Inches(12.4))
    _bullets(
        s5, Inches(0.65), Inches(6.02), Inches(12.0), Inches(1.0),
        [
            ("Insight: ", "Monthly sales surge sharply from September to November 2011; UK accounts for the largest share, followed by Netherlands, Ireland, Germany, and France."),
        ],
        font_size=11.5,
    )

    # SLIDE 6: EDA Distributions
    s6 = prs.slides.add_slide(blank)
    _header(s6, "EDA — Feature Distributions, Boxplots & Activity Heatmap", "Skewed spend necessitates log1p transforms; peak activity occurs Tue–Thu midday", 6)
    _pic(s6, FIGURES_DIR / "03_eda_distributions_boxplots.png", Inches(0.55), Inches(1.18), width=Inches(8.2))
    _pic(s6, FIGURES_DIR / "04_correlation_matrix.png", Inches(8.85), Inches(1.42), width=Inches(4.05))

    # SLIDE 7: Classification
    s7 = prs.slides.add_slide(blank)
    _header(s7, "1. Classification — Leak-Free Churn Prediction", f"6 algorithms benchmarked with 5-fold stratified CV | Best: {clf['best_model']} (AUC={clf['best_metrics']['roc_auc']:.4f})", 7)
    _pic(s7, FIGURES_DIR / "05_classification_comparison.png", Inches(0.45), Inches(1.32), width=Inches(12.4))
    _bullets(
        s7, Inches(0.65), Inches(6.02), Inches(12.0), Inches(1.0),
        [
            ("Takeaway: ", f"Best model {clf['best_model']} achieves F1={clf['best_metrics']['f1']:.4f}, Accuracy={clf['best_metrics']['accuracy']:.4f}, ROC-AUC={clf['best_metrics']['roc_auc']:.4f} on unseen Q4 holdout customers."),
        ],
        font_size=11.5,
    )

    # SLIDE 8: Classification CM & Features
    s8 = prs.slides.add_slide(blank)
    _header(s8, "Classification Diagnostics — Error Profile & Top Predictors", "Frequency, Recency, Tenure & recent spend momentum drive churn risk", 8)
    _pic(s8, FIGURES_DIR / "06_classification_cm_importance.png", Inches(0.65), Inches(1.38), width=Inches(12.0))

    # SLIDE 9: Clustering
    s9 = prs.slides.add_slide(blank)
    _header(s9, "2. Clustering — RFM Customer Segmentation", f"K-Means, Agglomerative Ward & DBSCAN | Best: {cl['best_algorithm']} (Silhouette={cl['best_silhouette']:.4f})", 9)
    _pic(s9, FIGURES_DIR / "07_clustering_elbow_pca.png", Inches(0.4), Inches(1.45), width=Inches(12.5))
    _bullets(
        s9, Inches(0.65), Inches(5.65), Inches(12.0), Inches(1.2),
        [
            ("Model Choice: ", f"K-Means (k={cl['optimal_k']}) delivers balanced, business-ready segments; PCA 2D retains {cl['pca_total_variance_2d']*100:.1f}% of variance across log-scaled RFM features."),
        ],
        font_size=12,
    )

    # SLIDE 10: Cluster Profiles
    s10 = prs.slides.add_slide(blank)
    _header(s10, "Customer Segment Business Profiles", "Clear Pareto concentration — small VIP tier drives disproportionate share of revenue", 10)
    _pic(s10, FIGURES_DIR / "08_cluster_profiles.png", Inches(0.55), Inches(1.38), width=Inches(12.2))

    # SLIDE 11: Association Rules
    s11 = prs.slides.add_slide(blank)
    _header(s11, "3. Association Rule Mining — Apriori vs. FP-Growth", f"Exact match verified across {assoc['meta']['num_transactions']:,} real UK transaction baskets", 11)
    _pic(s11, FIGURES_DIR / "09_association_rules.png", Inches(0.45), Inches(1.32), width=Inches(12.4))
    _bullets(
        s11, Inches(0.65), Inches(6.0), Inches(12.0), Inches(1.0),
        [
            ("Highlights: ", f"Discovered {assoc['comparison'][1]['rules_found']} strong rules (max lift {assoc['comparison'][1]['max_lift']}x). Bitmask Apriori: {assoc['comparison'][0]['runtime_ms']:.1f} ms | FP-Growth: {assoc['comparison'][1]['runtime_ms']:.1f} ms."),
        ],
        font_size=11.5,
    )

    # SLIDE 12: Regression
    s12 = prs.slides.add_slide(blank)
    _header(s12, "4. Prediction & Regression — Future Customer Spend", f"5 regressors on leak-free Q4 spend | Best: {reg['best_model']} (R²={reg['best_metrics']['r2_log']:.4f})", 12)
    _pic(s12, FIGURES_DIR / "10_regression_comparison.png", Inches(0.45), Inches(1.35), width=Inches(12.4))
    _bullets(
        s12, Inches(0.65), Inches(6.0), Inches(12.0), Inches(1.0),
        [
            ("Evaluation: ", f"{reg['best_model']} achieves R²(log1p) = {reg['best_metrics']['r2_log']:.4f}, RMSE(log) = {reg['best_metrics']['rmse_log']:.4f}, and MAE(GBP) = £{reg['best_metrics']['mae_gbp']:,.2f}."),
        ],
        font_size=11.5,
    )

    # SLIDE 13: Outliers & Similarity
    s13 = prs.slides.add_slide(blank)
    _header(s13, "5. Outlier Detection  &  6. Similarity / Dissimilarity Measures", "Consensus statistical/ML anomaly detection + 5-metric proximity heatmaps & recommender", 13)
    _pic(s13, FIGURES_DIR / "11_outlier_detection.png", Inches(0.4), Inches(1.38), width=Inches(6.25))
    _pic(s13, FIGURES_DIR / "12_similarity_heatmaps.png", Inches(6.72), Inches(1.52), width=Inches(6.22))
    _bullets(
        s13, Inches(0.55), Inches(5.35), Inches(12.2), Inches(1.6),
        [
            ("Outlier Consensus: ", f"{out['customer_level']['consensus_outliers']} customers flagged by ≥2 of 4 methods (Z-Score, IQR, IsoForest, LOF) — chiefly bulk wholesale accounts generating outsized revenue."),
            ("Similarity Engine: ", "Euclidean, Manhattan, Minkowski (p=3), Cosine, and Jaccard power live customer lookalike lookup & top-50 product recommendations."),
        ],
        font_size=12,
    )

    # SLIDE 14: Efficiency & Bonus Dashboard
    s14 = prs.slides.add_slide(blank)
    _header(s14, "Computational Efficiency & Live Deployed Dashboard", "Runtime trade-offs (log scale) plus interactive Streamlit + FastAPI + SQLite bonus features", 14)
    _pic(s14, FIGURES_DIR / "13_algorithm_efficiency.png", Inches(0.45), Inches(1.35), width=Inches(6.6))
    shots = sorted(SCREENSHOTS_DIR.glob("*.png"))
    if shots:
        _pic(s14, shots[0], Inches(7.2), Inches(1.55), width=Inches(5.65))
    else:
        _bullets(
            s14, Inches(7.35), Inches(1.6), Inches(5.4), Inches(4.5),
            [
                ("Web Dashboard: ", "8-page Streamlit portal with Altair charts & interactive sliders."),
                ("Model Deployment: ", "Persisted joblib models serve live churn, spend, segment & anomaly predictions."),
                ("REST API: ", "FastAPI endpoints (/predict, /metrics, /recommend)."),
                ("Database: ", "SQLite audit log for runs, predictions & CSV uploads."),
            ],
            font_size=13,
        )

    # SLIDE 15: Conclusions & Recommendations
    s15 = prs.slides.add_slide(blank)
    _header(s15, "Key Findings, Recommendations & Conclusion", "Turning mined patterns into measurable retail business impact", 15)
    _bullets(
        s15, Inches(0.75), Inches(1.45), Inches(11.8), Inches(4.5),
        [
            ("1. Protect Champions: ", "Prioritize loyalty retention for high-frequency VIP customers who drive the majority of revenue."),
            ("2. Proactive Churn Alerts: ", f"Score customers weekly with {clf['best_model']} (AUC {clf['best_metrics']['roc_auc']:.4f}) and trigger win-back offers before 60-day momentum drops."),
            ("3. Cross-Sell Bundles: ", "Deploy high-lift FP-Growth product pairs at checkout to increase average order value."),
            ("4. Separate Wholesale Outliers: ", "Manage consensus outlier buyers via dedicated B2B pricing and inventory planning."),
            ("5. Future Work: ", "Sequential deep learning (next-basket Transformers), SHAP local explanations, and containerized cloud deployment."),
        ],
        font_size=14,
    )
    _add_rect(s15, Inches(0.75), Inches(5.65), Inches(11.8), Inches(1.05), NAVY)
    tq = s15.shapes.add_textbox(Inches(0.95), Inches(5.85), Inches(11.4), Inches(0.7))
    qp = tq.text_frame.paragraphs[0]
    qp.alignment = PP_ALIGN.CENTER
    qr = _add_run(qp, "Thank You!  •  Ready for Live Dashboard & API Demo  •  Questions?")
    qr.font.size = Pt(20)
    qr.font.bold = True
    qr.font.color.rgb = WHITE

    out_path = REPORTS_DIR / "ShopPulse_DM_Presentation.pptx"
    prs.save(out_path)
    return out_path


if __name__ == "__main__":
    p = generate_presentation()
    print(f"Presentation saved to: {p}")
