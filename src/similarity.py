"""Similarity & Dissimilarity Measures: Euclidean, Manhattan, Minkowski, Cosine, Jaccard."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from .config import DATA_DIR

SIM_FEATURES = ["Recency", "Frequency", "Monetary", "UniqueProducts", "AvgOrderValue", "AvgHour"]


def run_similarity_analysis(
    df_clean: pd.DataFrame, cust_df: pd.DataFrame, sample_n: int = 20
) -> dict[str, Any]:
    """
    Compute and compare 5 classic similarity/dissimilarity measures:
      - Euclidean distance (L2)
      - Manhattan distance (L1)
      - Minkowski distance (L3, p=3)
      - Cosine similarity (continuous behavioral profiles)
      - Jaccard similarity (binary product purchase sets)
    Also save customer-by-top-products matrix for live Streamlit recommendations.
    """
    # Select representative diverse high-activity customers for heatmap visualization
    top_cust = (
        cust_df.sort_values("Monetary", ascending=False)
        .head(sample_n)
        .copy()
        .reset_index(drop=True)
    )
    cust_ids = top_cust["CustomerID"].tolist()

    raw_mat = top_cust[SIM_FEATURES].copy()
    for col in ["Recency", "Frequency", "Monetary", "UniqueProducts", "AvgOrderValue"]:
        raw_mat[col] = np.log1p(np.maximum(raw_mat[col], 0.0))
    scaler = StandardScaler()
    X_sample = scaler.fit_transform(raw_mat)

    euclid = squareform(pdist(X_sample, metric="euclidean"))
    manhattan = squareform(pdist(X_sample, metric="cityblock"))
    minkowski3 = squareform(pdist(X_sample, metric="minkowski", p=3))
    cos_sim = cosine_similarity(X_sample)

    # Binary product purchase matrix across top 150 SKUs for Jaccard similarity
    top_skus = df_clean["StockCode"].value_counts().head(150).index.tolist()
    sub = df_clean[
        (df_clean["CustomerID"].isin(cust_ids)) & (df_clean["StockCode"].isin(top_skus))
    ]
    basket_mat = (
        sub.pivot_table(
            index="CustomerID", columns="StockCode", values="Quantity", aggfunc="sum", fill_value=0
        )
        .reindex(cust_ids, fill_value=0)
    )
    binary_mat = (basket_mat.to_numpy() > 0).astype(float)
    jaccard_dist = cdist(binary_mat, binary_mat, metric="jaccard")
    jaccard_sim = 1.0 - np.nan_to_num(jaccard_dist, nan=1.0)
    np.fill_diagonal(jaccard_sim, 1.0)

    def _upper_stats(mat: np.ndarray, kind: str) -> dict[str, Any]:
        iu = np.triu_indices_from(mat, k=1)
        vals = mat[iu]
        return {
            "type": kind,
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
        }

    # Build top-50 product co-purchase cosine similarity for recommender demo
    top50_skus = df_clean["Description"].value_counts().head(50).index.tolist()
    prod_df = df_clean[df_clean["Description"].isin(top50_skus)]
    inv_prod = prod_df.pivot_table(
        index="Description", columns="InvoiceNo", values="Quantity", aggfunc="sum", fill_value=0
    )
    prod_bin = (inv_prod.to_numpy() > 0).astype(float)
    prod_cos = cosine_similarity(prod_bin)
    prod_sim_df = pd.DataFrame(prod_cos, index=inv_prod.index, columns=inv_prod.index)
    prod_sim_df.to_csv(DATA_DIR / "product_similarity_matrix.csv")

    # Find top-5 closest pairs (Cosine & Jaccard) among sample customers
    def _top_pairs(mat: np.ndarray, higher_is_better: bool = True, limit: int = 6) -> list[dict[str, Any]]:
        pairs = []
        n = len(cust_ids)
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append(
                    {
                        "customer_a": cust_ids[i],
                        "customer_b": cust_ids[j],
                        "score": round(float(mat[i, j]), 4),
                    }
                )
        pairs.sort(key=lambda x: x["score"], reverse=higher_is_better)
        return pairs[:limit]

    # Save heatmaps data compactly
    return {
        "features": SIM_FEATURES,
        "sample_customer_ids": cust_ids,
        "summary_stats": {
            "Euclidean Distance": _upper_stats(euclid, "Dissimilarity (lower = closer)"),
            "Manhattan Distance": _upper_stats(manhattan, "Dissimilarity (lower = closer)"),
            "Minkowski (p=3)": _upper_stats(minkowski3, "Dissimilarity (lower = closer)"),
            "Cosine Similarity": _upper_stats(cos_sim, "Similarity (higher = closer)"),
            "Jaccard Similarity": _upper_stats(jaccard_sim, "Similarity (higher = closer)"),
        },
        "matrices": {
            "euclidean": np.round(euclid, 3).tolist(),
            "manhattan": np.round(manhattan, 3).tolist(),
            "minkowski3": np.round(minkowski3, 3).tolist(),
            "cosine": np.round(cos_sim, 3).tolist(),
            "jaccard": np.round(jaccard_sim, 3).tolist(),
        },
        "top_cosine_pairs": _top_pairs(cos_sim, True),
        "top_jaccard_pairs": _top_pairs(jaccard_sim, True),
        "closest_euclidean_pairs": _top_pairs(euclid, False),
    }


def find_similar_customers(
    cust_df: pd.DataFrame, target_id: str, metric: str = "cosine", top_n: int = 8
) -> pd.DataFrame:
    """Live helper: return top_n most similar customers using chosen measure."""
    work = cust_df.copy().reset_index(drop=True)
    raw_mat = work[SIM_FEATURES].copy()
    for col in ["Recency", "Frequency", "Monetary", "UniqueProducts", "AvgOrderValue"]:
        raw_mat[col] = np.log1p(np.maximum(raw_mat[col], 0.0))
    scaler = StandardScaler()
    X = scaler.fit_transform(raw_mat)

    matches = work.index[work["CustomerID"].astype(str) == str(target_id)].tolist()
    if not matches:
        return pd.DataFrame()
    idx = matches[0]
    vec = X[idx : idx + 1]

    if metric == "cosine":
        scores = cosine_similarity(vec, X)[0]
        work["Score"] = np.round(scores, 4)
        work = work.drop(index=idx).sort_values("Score", ascending=False)
    elif metric == "euclidean":
        dists = cdist(vec, X, metric="euclidean")[0]
        work["Score"] = np.round(dists, 4)
        work = work.drop(index=idx).sort_values("Score", ascending=True)
    elif metric == "manhattan":
        dists = cdist(vec, X, metric="cityblock")[0]
        work["Score"] = np.round(dists, 4)
        work = work.drop(index=idx).sort_values("Score", ascending=True)
    elif metric == "minkowski":
        dists = cdist(vec, X, metric="minkowski", p=3)[0]
        work["Score"] = np.round(dists, 4)
        work = work.drop(index=idx).sort_values("Score", ascending=True)
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    cols = ["CustomerID", "Country", "Segment", "Recency", "Frequency", "Monetary", "Score"]
    avail = [c for c in cols if c in work.columns]
    return work[avail].head(top_n).reset_index(drop=True)
