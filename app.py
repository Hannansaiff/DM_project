"""ShopPulse DM — Interactive Streamlit Dashboard & Live ML Deployment Suite."""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    CLEAN_DATA_PATH,
    CLASS_SECTION,
    CLO,
    COURSE,
    CUSTOMER_FEATURES_PATH,
    DATA_DIR,
    DATE_LABEL,
    DEPARTMENT,
    FIGURES_DIR,
    MODELS_DIR,
    OUTLIER_CUST_PATH,
    OUTLIER_TX_PATH,
    PROJECT_TITLE,
    RESULTS_JSON_PATH,
    RULES_FPGROWTH_PATH,
    UNIVERSITY,
)
from src.database import fetch_table, log_prediction, log_upload
from src.similarity import find_similar_customers

st.set_page_config(
    page_title="ShopPulse DM | Data Mining Suite",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Polished custom styling
st.markdown(
    """
    <style>
        .main .block-container { padding-top: 1.4rem; padding-bottom: 2.2rem; max-width: 1380px; }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F2B46 0%, #163E63 100%);
            color: #F1F5F9;
        }
        section[data-testid="stSidebar"] * { color: #F1F5F9 !important; }
        section[data-testid="stSidebar"] .stRadio label { padding: 4px 0; font-size: 0.94rem; }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #0E9AA7;
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 2px 6px rgba(15, 43, 70, 0.05);
            margin-bottom: 0.6rem;
        }
        .kpi-card.navy { border-top-color: #0F2B46; }
        .kpi-card.coral { border-top-color: #D95D39; }
        .kpi-card.emerald { border-top-color: #1F9D6B; }
        .kpi-card.amber { border-top-color: #E09F3E; }
        .kpi-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: #64748B; font-weight: 600; }
        .kpi-val { font-size: 1.55rem; font-weight: 800; color: #0F2B46; margin: 2px 0; }
        .kpi-sub { font-size: 0.78rem; color: #64748B; }
        .hero-banner {
            background: linear-gradient(135deg, #0F2B46 0%, #1D5B8F 60%, #0E9AA7 100%);
            color: #FFFFFF;
            padding: 20px 26px;
            border-radius: 12px;
            margin-bottom: 1.2rem;
            box-shadow: 0 6px 18px rgba(15, 43, 70, 0.14);
        }
        .hero-banner h1 { color: #FFFFFF; margin: 0 0 4px 0; font-size: 1.75rem; font-weight: 800; }
        .hero-banner p { color: #E2E8F0; margin: 0; font-size: 0.94rem; }
        .badge-ok {
            display: inline-block; padding: 2px 9px; border-radius: 99px;
            background: #DCFCE7; color: #166534; font-size: 0.75rem; font-weight: 700;
        }
        .insight-box {
            background: #F0F9FF; border-left: 4px solid #0E9AA7;
            padding: 11px 15px; border-radius: 0 8px 8px 0; font-size: 0.9rem;
            color: #0F2B46; margin: 0.6rem 0 1rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_html(label: str, value: str, sub: str = "", accent: str = "") -> str:
    return (
        f'<div class="kpi-card {accent}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-val">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


@st.cache_data(show_spinner=False)
def load_results() -> dict:
    with open(RESULTS_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_customers() -> pd.DataFrame:
    return pd.read_csv(CUSTOMER_FEATURES_PATH)


@st.cache_data(show_spinner=False)
def load_rules() -> pd.DataFrame:
    return pd.read_csv(RULES_FPGROWTH_PATH)


@st.cache_data(show_spinner=False)
def load_outliers() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(OUTLIER_CUST_PATH), pd.read_csv(OUTLIER_TX_PATH)


@st.cache_data(show_spinner=False)
def load_prod_sim() -> pd.DataFrame:
    p = DATA_DIR / "product_similarity_matrix.csv"
    return pd.read_csv(p, index_col=0)


@st.cache_resource(show_spinner=False)
def load_models() -> dict:
    return {
        "clf": joblib.load(MODELS_DIR / "churn_classifier.joblib"),
        "reg": joblib.load(MODELS_DIR / "spend_regressor.joblib"),
        "cluster": joblib.load(MODELS_DIR / "customer_clusterer.joblib"),
        "outlier": joblib.load(MODELS_DIR / "outlier_detector.joblib"),
    }


def _check_artifacts() -> bool:
    return RESULTS_JSON_PATH.exists() and CUSTOMER_FEATURES_PATH.exists()


if not _check_artifacts():
    st.error("Pipeline artifacts not found. Run `python -m src.run_pipeline` first.")
    st.stop()

results = load_results()
cust_df = load_customers()
rules_df = load_rules()
cust_out_df, tx_out_df = load_outliers()
prod_sim_df = load_prod_sim()
models_bundle = load_models()

# Sidebar navigation
with st.sidebar:
    st.markdown(f"### 📊 ShopPulse DM")
    st.caption(f"{UNIVERSITY}\n{DEPARTMENT}\n**{COURSE} ({CLASS_SECTION})** • {CLO}")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        [
            "Executive Overview",
            "Data Quality & EDA",
            "Classification (Churn)",
            "Clustering (Segmentation)",
            "Association Rules",
            "Regression (Spend)",
            "Outliers & Similarity",
            "Live Deployment & DB Log",
        ],
    )
    st.markdown("---")
    prep = results["data_prep"]
    st.markdown("**Dataset Snapshot**")
    st.caption(
        f"• Raw Rows: **{prep['raw_rows']:,}**\n"
        f"• Clean Rows: **{prep['clean_rows']:,}**\n"
        f"• Customers: **{prep['unique_customers']:,}**\n"
        f"• Period: **{prep['date_min']}** → **{prep['date_max']}**\n"
        f"• Pipeline Time: **{results['total_runtime_sec']}s**"
    )

# ------------------------------------------------------------------ PAGE 1
if page == "Executive Overview":
    st.markdown(
        f'<div class="hero-banner">'
        f"<h1>{PROJECT_TITLE}</h1>"
        f"<p>{UNIVERSITY} • {COURSE} ({CLASS_SECTION}) • {CLO} Final Semester Project • {DATE_LABEL} — "
        f"End-to-end real-world analytics covering 100% of core Data Mining syllabus techniques.</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(kpi_html("Clean Transactions", f"{prep['clean_rows']:,}", f"of {prep['raw_rows']:,} raw ({prep['retention_rate_pct']}%)", "navy"), unsafe_allow_html=True)
    c2.markdown(kpi_html("Total Revenue", f"£{prep['total_revenue']/1e6:.2f}M", f"{prep['unique_invoices']:,} unique invoices", "emerald"), unsafe_allow_html=True)
    c3.markdown(kpi_html("Best Churn AUC", f"{results['classification']['best_metrics']['roc_auc']:.4f}", results["classification"]["best_model"], ""), unsafe_allow_html=True)
    c4.markdown(kpi_html("Best Spend R²", f"{results['regression']['best_metrics']['r2_log']:.4f}", f"{results['regression']['best_model']} (log1p)", "amber"), unsafe_allow_html=True)
    c5.markdown(kpi_html("Basket Rules", f"{results['association_rules']['comparison'][1]['rules_found']}", f"Max Lift: {results['association_rules']['comparison'][1]['max_lift']}x", "coral"), unsafe_allow_html=True)

    col_l, col_r = st.columns([1.35, 1.0])
    with col_l:
        st.subheader("Monthly Revenue & Order Volume")
        mdf = pd.DataFrame(results["eda"]["monthly_summary"])
        bars = (
            alt.Chart(mdf)
            .mark_bar(color="#0E9AA7", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("YearMonth:N", title="Month", axis=alt.Axis(labelAngle=-35)),
                y=alt.Y("Revenue:Q", title="Revenue (£)"),
                tooltip=["YearMonth", alt.Tooltip("Revenue:Q", format=",.2f"), "Orders", "Customers"],
            )
            .properties(height=300)
        )
        st.altair_chart(bars, width="stretch")

    with col_r:
        st.subheader("Top 10 Products by Revenue")
        p_items = [{"Product": k[:32], "Revenue": v} for k, v in results["eda"]["top_products_revenue"].items()]
        pdf = pd.DataFrame(p_items)
        pchart = (
            alt.Chart(pdf)
            .mark_bar(color="#0F2B46", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("Revenue:Q", title="Revenue (£)"),
                y=alt.Y("Product:N", sort="-x", title=""),
                tooltip=["Product", alt.Tooltip("Revenue:Q", format=",.2f")],
            )
            .properties(height=300)
        )
        st.altair_chart(pchart, width="stretch")

    st.subheader("Course Syllabus Coverage Matrix (100% Covered)")
    cov_df = pd.DataFrame(
        [
            {"Technique / Requirement": "Data Collection, Cleaning & Preprocessing", "Algorithms / Methods": "Dedup, StockCode Modal Impute, Cancel/Invalid Filter, RFM, Temporal Split", "Best / Key Result": f"{prep['retention_rate_pct']}% retention ({prep['clean_rows']:,} rows)", "Status": "Implemented"},
            {"Technique / Requirement": "Data Visualization & EDA", "Algorithms / Methods": "Histograms, Boxplots, Heatmaps, Correlation Matrix, Interactive Altair", "Best / Key Result": "13 High-Res Figures + Interactive UI", "Status": "Implemented"},
            {"Technique / Requirement": "1. Classification", "Algorithms / Methods": "LogReg, Decision Tree, Random Forest, KNN, Naive Bayes, XGBoost", "Best / Key Result": f"{results['classification']['best_model']} (AUC={results['classification']['best_metrics']['roc_auc']:.4f})", "Status": "Implemented"},
            {"Technique / Requirement": "2. Clustering", "Algorithms / Methods": "K-Means, Agglomerative (Ward), DBSCAN + Elbow/Silhouette/PCA", "Best / Key Result": f"{results['clustering']['best_algorithm']} (Sil={results['clustering']['best_silhouette']:.4f})", "Status": "Implemented"},
            {"Technique / Requirement": "3. Association Rule Mining", "Algorithms / Methods": "Bitmask Apriori & FP-Tree FP-Growth", "Best / Key Result": f"{results['association_rules']['comparison'][1]['rules_found']} rules (Max Lift {results['association_rules']['comparison'][1]['max_lift']}x)", "Status": "Implemented"},
            {"Technique / Requirement": "4. Prediction / Regression", "Algorithms / Methods": "Linear, Ridge, Decision Tree, Random Forest, XGBoost", "Best / Key Result": f"{results['regression']['best_model']} (R²={results['regression']['best_metrics']['r2_log']:.4f})", "Status": "Implemented"},
            {"Technique / Requirement": "5. Outlier Detection", "Algorithms / Methods": "Z-Score, IQR Fences, Isolation Forest, Local Outlier Factor", "Best / Key Result": f"{results['outlier_detection']['customer_level']['consensus_outliers']} consensus anomalies", "Status": "Implemented"},
            {"Technique / Requirement": "6. Similarity / Dissimilarity Measures", "Algorithms / Methods": "Euclidean, Manhattan, Minkowski (p=3), Cosine, Jaccard", "Best / Key Result": "Pairwise Heatmaps + Live Recommender", "Status": "Implemented"},
            {"Technique / Requirement": "Bonus: GUI, Deployment, DB & API", "Algorithms / Methods": "Streamlit Dashboard, Joblib Models, SQLite DB, FastAPI REST, CSV Upload", "Best / Key Result": "Full Production-Style Demo", "Status": "Bonus Complete"},
        ]
    )
    st.dataframe(cov_df, width="stretch", hide_index=True)

# ------------------------------------------------------------------ PAGE 2
elif page == "Data Quality & EDA":
    st.title("Data Quality Audit, Preprocessing & EDA")
    st.markdown(
        '<div class="insight-box">Real-world UCI Online Retail transactions contained missing CustomerIDs, exact duplicates, cancelled invoices (prefix <code>C</code>), non-positive prices/quantities, and administrative stock codes. Every cleaning step is quantified below.</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi_html("Exact Duplicates Removed", f"{prep['removed_duplicates']:,}", "before dropping nulls", "coral"), unsafe_allow_html=True)
    c2.markdown(kpi_html("Missing CustomerID", f"{prep['missing_before']['CustomerID']:,}", f"{100*prep['missing_before']['CustomerID']/prep['raw_rows']:.1f}% of raw rows", "navy"), unsafe_allow_html=True)
    c3.markdown(kpi_html("Cancelled Rows", f"{prep['cancelled_invoices_rows']:,}", "InvoiceNo starting with 'C'", "amber"), unsafe_allow_html=True)
    c4.markdown(kpi_html("Imputed Descriptions", f"{prep['descriptions_imputed_by_stockcode']:,}", "modal StockCode lookup", "emerald"), unsafe_allow_html=True)

    st.image(str(FIGURES_DIR / "01_data_cleaning_funnel.png"), width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        st.image(str(FIGURES_DIR / "03_eda_distributions_boxplots.png"), width="stretch")
    with col2:
        st.image(str(FIGURES_DIR / "04_correlation_matrix.png"), width="stretch")

    st.markdown("---")
    st.subheader("Real-Time Dataset Integration (Upload Any CSV)")
    st.caption("Bonus Feature: Upload a fresh CSV file to run an instant automated data-quality profile and log it to SQLite.")
    uploaded = st.file_uploader("Upload CSV Dataset", type=["csv"])
    if uploaded is not None:
        up_df = pd.read_csv(uploaded, encoding="latin-1")
        st.success(f"Loaded **{uploaded.name}**: {len(up_df):,} rows × {up_df.shape[1]} columns.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Missing Cells", f"{int(up_df.isna().sum().sum()):,}")
        m2.metric("Duplicate Rows", f"{int(up_df.duplicated().sum()):,}")
        m3.metric("Numeric Columns", f"{len(up_df.select_dtypes(include=[np.number]).columns)}")
        st.dataframe(up_df.head(15), width="stretch")
        if st.button("Log Uploaded Dataset Profile to SQLite"):
            log_upload(uploaded.name, up_df, notes="Uploaded via Streamlit dashboard")
            st.toast("Dataset audit logged to SQLite!")

# ------------------------------------------------------------------ PAGE 3
elif page == "Classification (Churn)":
    clf = results["classification"]
    st.title("Classification — Leak-Free Customer Churn Prediction")
    st.markdown(
        f'<div class="insight-box"><b>Zero Target Leakage Design:</b> Features come strictly from Dec 2010 – Aug 2011; churn target (<b>{clf["class_balance_churn_pct"]}%</b> churn rate) is observed in Sep 2011 – Dec 2011. Trained on <b>{clf["train_size"]:,}</b> customers, tested on <b>{clf["test_size"]:,}</b> customers with 5-fold stratified CV.</div>',
        unsafe_allow_html=True,
    )

    comp_df = pd.DataFrame(clf["comparison"])
    st.subheader("6-Algorithm Comparative Benchmark")
    st.dataframe(
        comp_df.style.highlight_max(subset=["accuracy", "precision", "recall", "f1", "roc_auc", "cv_auc_mean"], color="#DCFCE7"),
        width="stretch",
        hide_index=True,
    )

    col1, col2 = st.columns([1.15, 1.0])
    with col1:
        st.image(str(FIGURES_DIR / "05_classification_comparison.png"), width="stretch")
    with col2:
        st.image(str(FIGURES_DIR / "06_classification_cm_importance.png"), width="stretch")

    st.subheader("Inspect Individual Model Confusion Matrix & Predictors")
    selected_m = st.selectbox("Select Classifier", comp_df["model"].tolist())
    cm = np.array(clf["confusion_matrices"][selected_m])
    c1, c2 = st.columns([1, 1.4])
    with c1:
        cm_df = pd.DataFrame(
            cm,
            index=["Actual Retained (0)", "Actual Churned (1)"],
            columns=["Pred Retained (0)", "Pred Churned (1)"],
        )
        st.dataframe(cm_df, width="stretch")
    with c2:
        if selected_m in clf["feature_importances"]:
            imp = pd.DataFrame(
                list(clf["feature_importances"][selected_m].items())[:10],
                columns=["Feature", "Importance"],
            )
            chart = (
                alt.Chart(imp)
                .mark_bar(color="#0E9AA7", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(x="Importance:Q", y=alt.Y("Feature:N", sort="-x"), tooltip=["Feature", "Importance"])
                .properties(height=250)
            )
            st.altair_chart(chart, width="stretch")
        else:
            st.info("Distance-based / probabilistic model does not expose direct feature importances.")

# ------------------------------------------------------------------ PAGE 4
elif page == "Clustering (Segmentation)":
    cl = results["clustering"]
    st.title("Clustering — RFM Customer Segmentation")
    st.markdown(
        f'<div class="insight-box">Comparing <b>K-Means</b>, <b>Agglomerative Hierarchical (Ward)</b>, and <b>DBSCAN</b> on log-transformed standardized RFM &amp; basket diversity features. 2D PCA retains <b>{cl["pca_total_variance_2d"]*100:.1f}%</b> of total variance.</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Algorithm Comparison")
    st.dataframe(pd.DataFrame(cl["comparison"]), width="stretch", hide_index=True)

    st.image(str(FIGURES_DIR / "07_clustering_elbow_pca.png"), width="stretch")

    col1, col2 = st.columns([1.2, 1.0])
    with col1:
        st.subheader("Interactive 2D PCA Cluster Explorer")
        seg_filter = st.multiselect(
            "Filter Segments",
            options=sorted(cust_df["Segment"].unique()),
            default=sorted(cust_df["Segment"].unique()),
        )
        plot_df = cust_df[cust_df["Segment"].isin(seg_filter)]
        if len(plot_df) > 2500:
            plot_df = plot_df.sample(2500, random_state=42)
        scatter = (
            alt.Chart(plot_df)
            .mark_circle(size=42, opacity=0.68)
            .encode(
                x=alt.X("PCA1:Q", title=f"PCA 1 ({cl['pca_explained_variance'][0]*100:.1f}% var)"),
                y=alt.Y("PCA2:Q", title=f"PCA 2 ({cl['pca_explained_variance'][1]*100:.1f}% var)"),
                color=alt.Color("Segment:N", scale=alt.Scale(range=["#0F2B46", "#0E9AA7", "#D95D39", "#E09F3E"])),
                tooltip=["CustomerID", "Country", "Segment", "Recency", "Frequency", alt.Tooltip("Monetary:Q", format=",.2f")],
            )
            .properties(height=360)
            .interactive()
        )
        st.altair_chart(scatter, width="stretch")
    with col2:
        st.subheader("Segment Business Profiles")
        st.dataframe(pd.DataFrame(cl["profiles"]), width="stretch", hide_index=True)
        st.image(str(FIGURES_DIR / "08_cluster_profiles.png"), width="stretch")

# ------------------------------------------------------------------ PAGE 5
elif page == "Association Rules":
    assoc = results["association_rules"]
    st.title("Association Rule Mining — Market Basket Analysis")
    meta = assoc["meta"]
    st.markdown(
        f'<div class="insight-box">Dual implementation of <b>Bitmask Apriori</b> and <b>FP-Tree FP-Growth</b> on <b>{meta["num_transactions"]:,}</b> real UK invoices (avg basket size: {meta["avg_basket_size"]} top SKUs). Both algorithms produced <b>identical</b> frequent itemsets: <code>{assoc["exact_match_itemsets"]}</code>.</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Apriori vs. FP-Growth Benchmark")
    st.dataframe(pd.DataFrame(assoc["comparison"]), width="stretch", hide_index=True)

    f1, f2, f3 = st.columns(3)
    min_sup = f1.slider("Minimum Support", 0.02, 0.08, 0.02, 0.005)
    min_conf = f2.slider("Minimum Confidence", 0.30, 0.90, 0.35, 0.05)
    min_lift = f3.slider("Minimum Lift", 1.2, 20.0, 2.0, 0.5)

    filtered = rules_df[
        (rules_df["support"] >= min_sup)
        & (rules_df["confidence"] >= min_conf)
        & (rules_df["lift"] >= min_lift)
    ]
    st.write(f"Showing **{len(filtered)}** rules matching thresholds (of {len(rules_df)} total mined rules).")

    col1, col2 = st.columns([1.05, 1.15])
    with col1:
        if len(filtered) > 0:
            sc = (
                alt.Chart(filtered)
                .mark_circle(opacity=0.82)
                .encode(
                    x=alt.X("support:Q", title="Support"),
                    y=alt.Y("confidence:Q", title="Confidence"),
                    color=alt.Color("lift:Q", scale=alt.Scale(scheme="viridis"), title="Lift"),
                    size=alt.Size("lift:Q", legend=None),
                    tooltip=["antecedents", "consequents", "support", "confidence", "lift", "conviction"],
                )
                .properties(height=340)
                .interactive()
            )
            st.altair_chart(sc, width="stretch")
        else:
            st.warning("No rules match the current thresholds — lower sliders to view rules.")
    with col2:
        st.image(str(FIGURES_DIR / "09_association_rules.png"), width="stretch")

    st.dataframe(filtered.head(50), width="stretch", hide_index=True)
    st.download_button(
        "Download Filtered Rules CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="shoppulse_association_rules.csv",
        mime="text/csv",
    )

# ------------------------------------------------------------------ PAGE 6
elif page == "Regression (Spend)":
    reg = results["regression"]
    st.title("Prediction & Regression — Future Customer Spend")
    st.markdown(
        f'<div class="insight-box">Predicting <b>log(1 + Future Spend £)</b> during Sep–Dec 2011 from prior behavioral history (leak-free temporal split). Metrics reported in both <b>log1p scale</b> (stabilizes extreme wholesale skew) and <b>original GBP (£) scale</b>.</div>',
        unsafe_allow_html=True,
    )

    comp = pd.DataFrame(reg["comparison"])
    st.dataframe(
        comp.style.highlight_max(subset=["r2_log", "cv_r2_mean", "r2_gbp"], color="#DCFCE7").highlight_min(subset=["rmse_log", "mae_log", "rmse_gbp", "mae_gbp"], color="#DCFCE7"),
        width="stretch",
        hide_index=True,
    )
    st.image(str(FIGURES_DIR / "10_regression_comparison.png"), width="stretch")

    best_r = reg["best_model"]
    st.subheader(f"Top Drivers of Future Customer Spend ({best_r})")
    imp_dict = reg["feature_importances"].get(best_r) or next(iter(reg["feature_importances"].values()))
    imp_df = pd.DataFrame(list(imp_dict.items())[:12], columns=["Feature", "Importance"])
    bar = (
        alt.Chart(imp_df)
        .mark_bar(color="#1D5B8F", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(x="Importance:Q", y=alt.Y("Feature:N", sort="-x"), tooltip=["Feature", "Importance"])
        .properties(height=300)
    )
    st.altair_chart(bar, width="stretch")

# ------------------------------------------------------------------ PAGE 7
elif page == "Outliers & Similarity":
    st.title("Outlier Detection & Similarity / Dissimilarity Measures")
    tab1, tab2 = st.tabs(["Outlier & Anomaly Detection", "Similarity & Recommender"])

    with tab1:
        out_meta = results["outlier_detection"]
        st.subheader("Customer-Level Anomaly Detection (4 Methods)")
        st.dataframe(pd.DataFrame(out_meta["customer_level"]["comparison"]), width="stretch", hide_index=True)
        st.image(str(FIGURES_DIR / "11_outlier_detection.png"), width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Normal vs. Outlier Profile")
            st.dataframe(pd.DataFrame(out_meta["profile_compare"]), width="stretch", hide_index=True)
        with c2:
            st.subheader("Invoice-Level Comparison")
            st.dataframe(pd.DataFrame(out_meta["invoice_level"]["comparison"]), width="stretch", hide_index=True)

        st.subheader("Top Flagged Customer Accounts (Potential Wholesale / Anomalies)")
        st.dataframe(pd.DataFrame(out_meta["top_customer_anomalies"]), width="stretch", hide_index=True)

    with tab2:
        sim = results["similarity"]
        st.subheader("Summary Statistics Across 5 Measures")
        st.dataframe(
            pd.DataFrame([{"Measure": k, **v} for k, v in sim["summary_stats"].items()]),
            width="stretch",
            hide_index=True,
        )
        st.image(str(FIGURES_DIR / "12_similarity_heatmaps.png"), width="stretch")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Live Customer Similarity Lookup")
            cid = st.selectbox("Reference Customer ID", sorted(cust_df["CustomerID"].astype(str).tolist())[:150])
            metric = st.selectbox("Distance / Similarity Measure", ["cosine", "euclidean", "manhattan", "minkowski"])
            nn_df = find_similar_customers(cust_df, cid, metric=metric, top_n=8)
            st.dataframe(nn_df, width="stretch", hide_index=True)

        with col2:
            st.subheader("Live Product Co-Purchase Recommender")
            prod_choice = st.selectbox("Choose Product", prod_sim_df.index.tolist())
            scores = prod_sim_df.loc[prod_choice].drop(prod_choice, errors="ignore").sort_values(ascending=False).head(8)
            rec_df = pd.DataFrame({"Recommended Product": scores.index, "Cosine Similarity": scores.values.round(4)})
            st.dataframe(rec_df, width="stretch", hide_index=True)

# ------------------------------------------------------------------ PAGE 8
elif page == "Live Deployment & DB Log":
    st.title("Live ML Model Deployment & SQLite Audit Log")
    st.markdown(
        '<div class="insight-box">Bonus Features: Real-time scoring via persisted <code>joblib</code> models (<b>Churn Classifier</b>, <b>Spend Regressor</b>, <b>K-Means Segmenter</b>, <b>Isolation Forest Anomaly Detector</b>) + full <b>SQLite</b> audit history. FastAPI REST endpoint is also included in <code>api.py</code>.</div>',
        unsafe_allow_html=True,
    )

    with st.form("live_predict_form"):
        c1, c2, c3 = st.columns(3)
        recency = c1.number_input("Recency (days since last order)", min_value=0, max_value=400, value=28)
        frequency = c2.number_input("Frequency (total orders)", min_value=1, max_value=250, value=6)
        monetary = c3.number_input("Monetary (total spend £)", min_value=10.0, max_value=300000.0, value=2450.0, step=50.0)

        c4, c5, c6 = st.columns(3)
        unique_products = c4.number_input("Unique Products (SKUs)", min_value=1, max_value=2000, value=48)
        tenure = c5.number_input("Tenure (days since 1st order)", min_value=1, max_value=400, value=190)
        is_uk = c6.selectbox("Market Region", [("United Kingdom", 1), ("International", 0)], format_func=lambda x: x[0])[1]

        submitted = st.form_submit_button("Run Live Prediction Suite", type="primary")

    if submitted:
        aov = monetary / max(frequency, 1)
        active_span = max(tenure - recency, 0)
        avg_gap = active_span / max(frequency - 1, 1) if frequency > 1 else tenure
        purchase_rate = frequency / max(tenure / 30.0, 1.0)
        last30 = monetary * (0.25 if recency <= 30 else 0.0)
        last60 = monetary * (0.45 if recency <= 60 else 0.0)

        row_clf = pd.DataFrame(
            [{
                "Recency": recency,
                "Frequency": frequency,
                "Monetary": monetary,
                "TotalQuantity": monetary / 2.2,
                "UniqueProducts": unique_products,
                "AvgOrderValue": aov,
                "AvgItemsPerOrder": (monetary / 2.2) / max(frequency, 1),
                "AvgSKUsPerOrder": unique_products / max(frequency, 1),
                "PurchaseRate": purchase_rate,
                "Tenure": tenure,
                "ActiveSpan": active_span,
                "AvgGapDays": avg_gap,
                "MaxGapDays": avg_gap * 1.4,
                "StdOrderValue": aov * 0.35,
                "AvgUnitPrice": 2.8,
                "WeekendRatio": 0.14,
                "AvgHour": 12.6,
                "IsUK": is_uk,
                "Monetary_Last30": last30,
                "Monetary_Last60": last60,
                "RecentSpendRatio": last60 / max(monetary, 1e-6),
            }]
        )

        clf_art = models_bundle["clf"]
        reg_art = models_bundle["reg"]
        cl_art = models_bundle["cluster"]
        out_art = models_bundle["outlier"]

        churn_prob = float(clf_art["model"].predict_proba(row_clf[clf_art["features"]])[0, 1])
        churn_label = "High Churn Risk" if churn_prob >= 0.5 else "Likely Retained"

        pred_log = float(np.clip(reg_art["model"].predict(row_clf[reg_art["features"]])[0], 0.0, 14.0))
        pred_spend = float(np.expm1(pred_log))

        cl_vec = pd.DataFrame(
            np.log1p(np.maximum(row_clf[cl_art["features"]].to_numpy(), 0.0)),
            columns=cl_art["features"],
        )
        cl_scaled = cl_art["scaler"].transform(cl_vec)
        cid = int(cl_art["kmeans"].predict(cl_scaled)[0])
        segment = cl_art["segment_names"][cid]

        out_vec = pd.DataFrame(
            np.log1p(np.maximum(row_clf[out_art["features"]].to_numpy(), 0.0)),
            columns=out_art["features"],
        )
        out_scaled = out_art["scaler"].transform(out_vec)
        is_anomaly = int(out_art["iso_model"].predict(out_scaled)[0] == -1)

        r1, r2, r3, r4 = st.columns(4)
        r1.markdown(kpi_html("Churn Probability", f"{churn_prob*100:.1f}%", churn_label, "coral" if churn_prob >= 0.5 else "emerald"), unsafe_allow_html=True)
        r2.markdown(kpi_html("Predicted Q4 Spend", f"£{pred_spend:,.2f}", reg_art["model_name"], "navy"), unsafe_allow_html=True)
        r3.markdown(kpi_html("Assigned Segment", segment, f"K-Means Cluster #{cid}", ""), unsafe_allow_html=True)
        r4.markdown(kpi_html("Anomaly Check", "OUTLIER" if is_anomaly else "Normal", "Isolation Forest", "amber" if is_anomaly else "emerald"), unsafe_allow_html=True)

        log_prediction(
            {
                "source": "streamlit_dashboard",
                "recency": recency,
                "frequency": frequency,
                "monetary": monetary,
                "avg_order_value": round(aov, 2),
                "unique_products": unique_products,
                "tenure_days": tenure,
                "churn_probability": round(churn_prob, 4),
                "churn_prediction": churn_label,
                "predicted_future_spend": round(pred_spend, 2),
                "assigned_segment": segment,
                "anomaly_flag": is_anomaly,
            }
        )
        st.success("Prediction logged to SQLite (`data/shoppulse.db`).")

    st.markdown("---")
    t1, t2, t3 = st.tabs(["Prediction Logs", "Pipeline Runs", "Uploaded Datasets"])
    with t1:
        st.dataframe(fetch_table("prediction_logs", 50), width="stretch", hide_index=True)
    with t2:
        st.dataframe(fetch_table("pipeline_runs", 20), width="stretch", hide_index=True)
    with t3:
        st.dataframe(fetch_table("uploaded_datasets", 20), width="stretch", hide_index=True)
