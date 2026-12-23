"""Clustering module: K-Means, Agglomerative Hierarchical, and DBSCAN on RFM."""
from __future__ import annotations

import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from .config import MODELS_DIR, RANDOM_STATE

CLUSTER_FEATURES = [
    "Recency",
    "Frequency",
    "Monetary",
    "UniqueProducts",
    "AvgOrderValue",
]


def _prepare_matrix(cust_df: pd.DataFrame) -> tuple[np.ndarray, StandardScaler, pd.DataFrame]:
    raw = cust_df[CLUSTER_FEATURES].copy()
    # Log-transform heavily skewed positive spend/count metrics before scaling
    transformed = raw.copy()
    for col in ["Recency", "Frequency", "Monetary", "UniqueProducts", "AvgOrderValue"]:
        transformed[col] = np.log1p(np.maximum(transformed[col], 0.0))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(transformed)
    return X_scaled, scaler, transformed


def _label_clusters_business(df_labeled: pd.DataFrame, cluster_col: str) -> dict[int, str]:
    """Assign intuitive business segment names based on RFM rank score."""
    prof = df_labeled.groupby(cluster_col)[["Recency", "Frequency", "Monetary"]].mean()
    # Higher score = lower recency, higher frequency, higher monetary
    r_rank = prof["Recency"].rank(ascending=False)
    f_rank = prof["Frequency"].rank(ascending=True)
    m_rank = prof["Monetary"].rank(ascending=True)
    score = (r_rank + f_rank + m_rank).sort_values(ascending=False)

    k = len(score)
    if k == 4:
        names = ["Champions", "Loyal Customers", "Potential / Regular", "At-Risk / Hibernating"]
    elif k == 3:
        names = ["High-Value Champions", "Core Regulars", "At-Risk / Dormant"]
    elif k == 5:
        names = [
            "VIP Champions",
            "Loyal Spenders",
            "Active Regulars",
            "Needs Attention",
            "Hibernating",
        ]
    else:
        names = [f"Tier {i + 1}" for i in range(k)]

    mapping: dict[int, str] = {}
    for cid, name in zip(score.index.tolist(), names):
        mapping[int(cid)] = name
    return mapping


def run_clustering(cust_df: pd.DataFrame, optimal_k: int = 4) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate K-Means (k=2..8), Agglomerative, and DBSCAN; return enriched dataframe + metrics."""
    X_scaled, scaler, _ = _prepare_matrix(cust_df)

    # 1. Elbow & Silhouette sweep for K-Means
    k_sweep: list[dict[str, Any]] = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        dbi = davies_bouldin_score(X_scaled, labels)
        ch = calinski_harabasz_score(X_scaled, labels)
        k_sweep.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(float(sil), 4),
                "davies_bouldin": round(float(dbi), 4),
                "calinski_harabasz": round(float(ch), 2),
            }
        )

    # 2. Final K-Means (k=4 gives rich business interpretability with strong silhouette)
    t0 = time.perf_counter()
    kmeans = KMeans(n_clusters=optimal_k, n_init=20, random_state=RANDOM_STATE)
    km_labels = kmeans.fit_predict(X_scaled)
    km_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Agglomerative Hierarchical (Ward)
    t0 = time.perf_counter()
    agg = AgglomerativeClustering(n_clusters=optimal_k, linkage="ward", metric="euclidean")
    agg_labels = agg.fit_predict(X_scaled)
    agg_ms = (time.perf_counter() - t0) * 1000.0

    # 4. DBSCAN (density-based; isolates core clusters & noise=-1)
    t0 = time.perf_counter()
    dbscan = DBSCAN(eps=0.72, min_samples=15)
    db_labels = dbscan.fit_predict(X_scaled)
    db_ms = (time.perf_counter() - t0) * 1000.0

    def _eval(name: str, labels: np.ndarray, runtime_ms: float) -> dict[str, Any]:
        non_noise_mask = labels != -1
        unique_clusters = sorted(set(labels[non_noise_mask].tolist()))
        n_clusters = len(unique_clusters)
        noise_count = int((labels == -1).sum())
        if n_clusters >= 2 and non_noise_mask.sum() > n_clusters:
            sil = silhouette_score(X_scaled[non_noise_mask], labels[non_noise_mask])
            dbi = davies_bouldin_score(X_scaled[non_noise_mask], labels[non_noise_mask])
            ch = calinski_harabasz_score(X_scaled[non_noise_mask], labels[non_noise_mask])
        else:
            sil, dbi, ch = -1.0, float("nan"), 0.0
        return {
            "algorithm": name,
            "n_clusters": int(n_clusters),
            "noise_points": noise_count,
            "noise_pct": round(100.0 * noise_count / len(labels), 2),
            "silhouette": round(float(sil), 4),
            "davies_bouldin": None if np.isnan(dbi) else round(float(dbi), 4),
            "calinski_harabasz": round(float(ch), 2),
            "runtime_ms": round(float(runtime_ms), 2),
        }

    comparison = [
        _eval(f"K-Means (k={optimal_k})", km_labels, km_ms),
        _eval(f"Agglomerative Ward (k={optimal_k})", agg_labels, agg_ms),
        _eval("DBSCAN (eps=0.72, min=15)", db_labels, db_ms),
    ]

    # PCA 2D & 3D projection for visualization
    pca = PCA(n_components=3, random_state=RANDOM_STATE)
    pcs = pca.fit_transform(X_scaled)

    out_df = cust_df.copy()
    out_df["Cluster_KMeans"] = km_labels
    out_df["Cluster_Agglom"] = agg_labels
    out_df["Cluster_DBSCAN"] = db_labels
    out_df["Silhouette_KMeans"] = silhouette_samples(X_scaled, km_labels).round(4)
    out_df["PCA1"] = pcs[:, 0].round(4)
    out_df["PCA2"] = pcs[:, 1].round(4)
    out_df["PCA3"] = pcs[:, 2].round(4)

    seg_names = _label_clusters_business(out_df, "Cluster_KMeans")
    out_df["Segment"] = out_df["Cluster_KMeans"].map(seg_names)

    # Cluster profile summary
    profiles = (
        out_df.groupby(["Cluster_KMeans", "Segment"], as_index=False)
        .agg(
            Customers=("CustomerID", "count"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Monetary=("Monetary", "mean"),
            Total_Revenue=("Monetary", "sum"),
            Avg_UniqueProducts=("UniqueProducts", "mean"),
            Avg_OrderValue=("AvgOrderValue", "mean"),
            Avg_Silhouette=("Silhouette_KMeans", "mean"),
        )
    )
    profiles["Customer_Share_Pct"] = (
        100.0 * profiles["Customers"] / profiles["Customers"].sum()
    ).round(2)
    profiles["Revenue_Share_Pct"] = (
        100.0 * profiles["Total_Revenue"] / profiles["Total_Revenue"].sum()
    ).round(2)
    for col in ["Avg_Recency", "Avg_Frequency", "Avg_Monetary", "Total_Revenue", "Avg_UniqueProducts", "Avg_OrderValue", "Avg_Silhouette"]:
        profiles[col] = profiles[col].round(2)
    profiles = profiles.sort_values("Avg_Monetary", ascending=False)

    # Persist clustering model for live deployment
    joblib.dump(
        {
            "kmeans": kmeans,
            "scaler": scaler,
            "features": CLUSTER_FEATURES,
            "segment_names": seg_names,
            "pca": pca,
        },
        MODELS_DIR / "customer_clusterer.joblib",
    )

    best_row = max(comparison, key=lambda r: r["silhouette"])

    return out_df, {
        "features": CLUSTER_FEATURES,
        "optimal_k": optimal_k,
        "k_sweep": k_sweep,
        "comparison": comparison,
        "best_algorithm": best_row["algorithm"],
        "best_silhouette": best_row["silhouette"],
        "pca_explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "pca_total_variance_2d": round(float(pca.explained_variance_ratio_[:2].sum()), 4),
        "segment_names": {str(k): v for k, v in seg_names.items()},
        "profiles": profiles.to_dict(orient="records"),
    }
