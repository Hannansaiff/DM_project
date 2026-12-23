# ShopPulse DM — E-Commerce Customer Intelligence & Revenue Mining Suite

**Bahria University, Lahore Campus** — Department of Computer Science  
**Course:** Data Mining (`BSIT-7-A`) | **Evaluation:** `CLO4` — Final Semester Project | **Date:** December 2026

## Overview
ShopPulse DM is an end-to-end Data Mining project built on the real-world **UCI Online Retail** dataset (`541,909` raw transactions, Dec 2010 – Dec 2011). It implements **100% of core Data Mining syllabus techniques** plus bonus production-style deployment features:

- **Data Collection & Preprocessing:** Deduplication, missing-value modal imputation, cancellation/invalid-row filtering, non-product code removal, RFM & behavioral feature engineering, and leak-free temporal splitting (`2011-09-01`).
- **Classification (6 algorithms):** Logistic Regression, Decision Tree, Random Forest, KNN, Gaussian Naive Bayes, XGBoost (5-fold stratified CV).
- **Clustering (3 algorithms):** K-Means (Elbow & Silhouette sweep), Agglomerative Hierarchical (Ward), DBSCAN + PCA 2D/3D projection.
- **Association Rule Mining (2 algorithms):** Pure-Python **Bitmask Apriori** and **FP-Tree FP-Growth** with exact-match verification, Support, Confidence, Lift, Leverage, and Conviction.
- **Prediction / Regression (5 algorithms):** Linear Regression, Ridge, Decision Tree, Random Forest, XGBoost (evaluated on both `log1p` and `GBP £` scales).
- **Outlier Detection (4 methods):** Z-Score, IQR (Tukey fences), Isolation Forest, Local Outlier Factor (customer- & invoice-level consensus).
- **Similarity / Dissimilarity (5 measures):** Euclidean, Manhattan, Minkowski (`p=3`), Cosine, and Jaccard + live nearest-neighbor customer lookup and product co-purchase recommender.
- **Bonus Features:** Interactive Streamlit Dashboard (`app.py`), FastAPI REST API (`api.py`), SQLite Audit Database (`data/shoppulse.db`), Joblib ML Model Deployment (`models/`), Real-time CSV Dataset Upload Profiling.

## Quick Start

```bash
# 1. Install dependencies (already present in standard environment)
pip install -r requirements.txt

# 2. Run the full end-to-end data mining pipeline & generate figures
python -m src.run_pipeline

# 3. Launch the interactive Streamlit Dashboard
streamlit run app.py

# 4. Launch the FastAPI REST API (optional, separate terminal)
uvicorn api:app --reload --port 8000

# 5. Regenerate Word report (.docx) and PowerPoint deck (.pptx)
python -m src.generate_report
python -m src.generate_presentation
```

## Project Structure

```text
shoppulse-dm/
├── data/                   # Raw/cleaned CSVs, engineered features, SQLite DB
├── models/                 # Persisted joblib model bundles
├── reports/
│   ├── figures/            # 13 publication-quality 220-DPI PNG charts
│   ├── screenshots/        # Live Streamlit dashboard screenshots
│   ├── results.json        # Complete quantitative metrics & comparisons
│   ├── ShopPulse_DM_Final_Report.docx
│   └── ShopPulse_DM_Presentation.pptx
├── src/
│   ├── config.py
│   ├── database.py
│   ├── data_prep.py
│   ├── classification.py
│   ├── clustering.py
│   ├── association_rules.py
│   ├── regression.py
│   ├── outlier_detection.py
│   ├── similarity.py
│   ├── visualizations.py
│   ├── run_pipeline.py
│   ├── generate_report.py
│   └── generate_presentation.py
├── app.py                  # Interactive Streamlit Web Dashboard
├── api.py                  # FastAPI REST Deployment Service
├── requirements.txt
└── README.md
```
