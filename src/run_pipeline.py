"""End-to-end orchestrator for ShopPulse DM."""
from __future__ import annotations

import json
import time
from typing import Any

from .association_rules import run_association_rules
from .classification import run_classification
from .clustering import run_clustering
from .config import CUSTOMER_FEATURES_PATH, RESULTS_JSON_PATH
from .data_prep import prepare_and_save_all
from .database import init_db, log_pipeline_run
from .outlier_detection import run_outlier_detection
from .regression import run_regression
from .similarity import run_similarity_analysis
from .visualizations import generate_all_figures


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 72)
    print("  ShopPulse DM — Comprehensive Data Mining Pipeline")
    print("=" * 72)

    init_db()

    print("\n[1/7] Cleaning & preprocessing raw UCI Online Retail dataset...")
    df_clean, cust_full, temporal, prep_stats = prepare_and_save_all()
    print(
        f"      Raw: {prep_stats['raw_rows']:,} -> Clean: {prep_stats['clean_rows']:,} "
        f"({prep_stats['retention_rate_pct']}% retained) | "
        f"Customers: {prep_stats['unique_customers']:,} | Revenue: £{prep_stats['total_revenue']:,.2f}"
    )

    print("\n[2/7] Running Classification (6 algorithms, leak-free churn prediction)...")
    clf_res = run_classification(temporal)
    print(
        f"      Best Classifier: {clf_res['best_model']} | "
        f"F1={clf_res['best_metrics']['f1']:.4f} | ROC-AUC={clf_res['best_metrics']['roc_auc']:.4f}"
    )

    print("\n[3/7] Running Clustering (K-Means, Agglomerative Ward, DBSCAN)...")
    cust_clustered, cl_res = run_clustering(cust_full, optimal_k=4)
    # Update customer_features.csv with cluster & PCA columns for dashboard
    cust_clustered.to_csv(CUSTOMER_FEATURES_PATH, index=False)
    print(
        f"      Best Clustering: {cl_res['best_algorithm']} | "
        f"Silhouette={cl_res['best_silhouette']:.4f}"
    )

    print("\n[4/7] Running Association Rule Mining (Apriori vs FP-Growth)...")
    _, fp_rules, assoc_res = run_association_rules(
        df_clean, min_support=0.02, min_confidence=0.30, min_lift=1.2, max_len=3, top_items=80
    )
    print(
        f"      Apriori rules: {assoc_res['comparison'][0]['rules_found']} "
        f"({assoc_res['comparison'][0]['runtime_ms']:.1f} ms) | "
        f"FP-Growth rules: {assoc_res['comparison'][1]['rules_found']} "
        f"({assoc_res['comparison'][1]['runtime_ms']:.1f} ms)"
    )

    print("\n[5/7] Running Regression (5 algorithms, future spend prediction)...")
    reg_res = run_regression(temporal)
    print(
        f"      Best Regressor: {reg_res['best_model']} | "
        f"R2_log={reg_res['best_metrics']['r2_log']:.4f} | "
        f"RMSE_log={reg_res['best_metrics']['rmse_log']:.4f} | "
        f"MAE_GBP=£{reg_res['best_metrics']['mae_gbp']:.2f}"
    )

    print("\n[6/7] Running Outlier Detection (Z-Score, IQR, IsoForest, LOF)...")
    cust_out, out_res = run_outlier_detection(df_clean, cust_clustered)
    print(
        f"      Consensus Customer Outliers: {out_res['customer_level']['consensus_outliers']} "
        f"({out_res['customer_level']['consensus_pct']}%)"
    )

    print("\n[7/7] Computing Similarity & Dissimilarity Measures (5 metrics)...")
    sim_res = run_similarity_analysis(df_clean, cust_clustered, sample_n=20)
    print("      Computed Euclidean, Manhattan, Minkowski (p=3), Cosine, and Jaccard matrices.")

    total_sec = round(time.perf_counter() - t_start, 2)

    # Extra EDA summary stats for report & dashboard
    top_products = (
        df_clean.groupby("Description")["TotalPrice"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .round(2)
        .to_dict()
    )
    top_countries = (
        df_clean.groupby("Country")["TotalPrice"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .round(2)
        .to_dict()
    )
    monthly_summary = (
        df_clean.groupby("YearMonth", as_index=False)
        .agg(Revenue=("TotalPrice", "sum"), Orders=("InvoiceNo", "nunique"), Customers=("CustomerID", "nunique"))
        .assign(Revenue=lambda d: d["Revenue"].round(2))
        .to_dict(orient="records")
    )

    results: dict[str, Any] = {
        "total_runtime_sec": total_sec,
        "data_prep": prep_stats,
        "eda": {
            "top_products_revenue": top_products,
            "top_countries_revenue": top_countries,
            "monthly_summary": monthly_summary,
        },
        "classification": clf_res,
        "clustering": cl_res,
        "association_rules": assoc_res,
        "regression": reg_res,
        "outlier_detection": out_res,
        "similarity": sim_res,
    }

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n[+] Generating 13 publication-quality figures...")
    fig_paths = generate_all_figures(df_clean, cust_clustered, cust_out, fp_rules, results)
    print(f"    Saved {len(fig_paths)} figures to reports/figures/")

    # Log run summary to SQLite
    log_pipeline_run(
        {
            "raw_rows": prep_stats["raw_rows"],
            "clean_rows": prep_stats["clean_rows"],
            "num_customers": prep_stats["unique_customers"],
            "best_classifier": clf_res["best_model"],
            "best_clf_f1": clf_res["best_metrics"]["f1"],
            "best_clf_auc": clf_res["best_metrics"]["roc_auc"],
            "best_regressor": reg_res["best_model"],
            "best_reg_r2": reg_res["best_metrics"]["r2_log"],
            "best_reg_rmse": reg_res["best_metrics"]["rmse_log"],
            "best_cluster_algo": cl_res["best_algorithm"],
            "best_silhouette": cl_res["best_silhouette"],
            "apriori_rules": assoc_res["comparison"][0]["rules_found"],
            "fpgrowth_rules": assoc_res["comparison"][1]["rules_found"],
            "outliers_flagged": out_res["customer_level"]["consensus_outliers"],
            "total_runtime_sec": total_sec,
        }
    )

    print(f"\n[DONE] Complete pipeline finished in {total_sec:.2f}s!")
    print(f"       Results saved to: {RESULTS_JSON_PATH}")


if __name__ == "__main__":
    main()
