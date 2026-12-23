"""Outlier & Anomaly Detection: Z-Score, IQR, Isolation Forest, and LOF."""
from __future__ import annotations

import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from .config import MODELS_DIR, OUTLIER_CUST_PATH, OUTLIER_TX_PATH, RANDOM_STATE

CUST_OUTLIER_FEATURES = ["Recency", "Frequency", "Monetary", "TotalQuantity", "AvgOrderValue", "UniqueProducts"]


def _detect_on_matrix(
    df: pd.DataFrame, features: list[str], contamination: float = 0.04
) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = df[features].replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()
    log_df = raw.copy()
    for col in features:
        log_df[col] = np.log1p(np.maximum(log_df[col], 0.0))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(log_df)

    res = pd.DataFrame(index=df.index)
    timings: dict[str, float] = {}

    # 1. Z-Score (|z| > 3 on any feature)
    t0 = time.perf_counter()
    z_mat = np.abs(stats.zscore(X_scaled, nan_policy="omit"))
    res["Flag_ZScore"] = (z_mat > 3.0).any(axis=1).astype(int)
    res["Score_ZScore"] = z_mat.max(axis=1).round(4)
    timings["Z-Score (|z|>3)"] = (time.perf_counter() - t0) * 1000.0

    # 2. IQR (outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR] on 2+ features OR extreme 3*IQR on 1)
    t0 = time.perf_counter()
    q1 = log_df.quantile(0.25)
    q3 = log_df.quantile(0.75)
    iqr = q3 - q1
    mild = ((log_df < (q1 - 1.5 * iqr)) | (log_df > (q3 + 1.5 * iqr))).sum(axis=1)
    extreme = ((log_df < (q1 - 3.0 * iqr)) | (log_df > (q3 + 3.0 * iqr))).any(axis=1)
    res["Flag_IQR"] = ((mild >= 2) | extreme).astype(int)
    res["Score_IQR_Violations"] = mild.astype(int)
    timings["IQR (Tukey Fences)"] = (time.perf_counter() - t0) * 1000.0

    # 3. Isolation Forest
    t0 = time.perf_counter()
    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    iso_pred = iso.fit_predict(X_scaled)
    res["Flag_IsoForest"] = (iso_pred == -1).astype(int)
    res["Score_IsoForest"] = (-iso.decision_function(X_scaled)).round(4)
    timings["Isolation Forest"] = (time.perf_counter() - t0) * 1000.0

    # 4. Local Outlier Factor
    t0 = time.perf_counter()
    lof = LocalOutlierFactor(n_neighbors=25, contamination=contamination, n_jobs=-1)
    lof_pred = lof.fit_predict(X_scaled)
    res["Flag_LOF"] = (lof_pred == -1).astype(int)
    res["Score_LOF"] = (-lof.negative_outlier_factor_).round(4)
    timings["Local Outlier Factor"] = (time.perf_counter() - t0) * 1000.0

    res["Consensus_Votes"] = (
        res["Flag_ZScore"] + res["Flag_IQR"] + res["Flag_IsoForest"] + res["Flag_LOF"]
    )
    res["Is_Consensus_Outlier"] = (res["Consensus_Votes"] >= 2).astype(int)

    methods = [
        ("Z-Score (|z|>3)", "Flag_ZScore"),
        ("IQR (Tukey Fences)", "Flag_IQR"),
        ("Isolation Forest", "Flag_IsoForest"),
        ("Local Outlier Factor", "Flag_LOF"),
    ]
    comparison = []
    for label, col in methods:
        cnt = int(res[col].sum())
        comparison.append(
            {
                "method": label,
                "outliers_flagged": cnt,
                "outlier_pct": round(100.0 * cnt / len(res), 2),
                "runtime_ms": round(float(timings[label]), 2),
            }
        )

    # Pairwise overlap matrix (Jaccard similarity of flagged sets)
    overlap: dict[str, dict[str, float]] = {}
    for l1, c1 in methods:
        s1 = set(res.index[res[c1] == 1])
        overlap[l1] = {}
        for l2, c2 in methods:
            s2 = set(res.index[res[c2] == 1])
            jacc = len(s1 & s2) / max(len(s1 | s2), 1)
            overlap[l1][l2] = round(float(jacc), 3)

    return res, {
        "comparison": comparison,
        "consensus_outliers": int(res["Is_Consensus_Outlier"].sum()),
        "consensus_pct": round(100.0 * float(res["Is_Consensus_Outlier"].mean()), 2),
        "vote_distribution": {
            str(k): int(v)
            for k, v in res["Consensus_Votes"].value_counts().sort_index().items()
        },
        "overlap_jaccard": overlap,
        "iso_model": iso,
        "scaler": scaler,
    }


def run_outlier_detection(
    df_clean: pd.DataFrame, cust_df: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run anomaly detection at both Customer level and Invoice/Transaction level."""
    # Customer-level anomalies (wholesale / extreme VIPs / suspicious patterns)
    cust_flags, cust_meta = _detect_on_matrix(
        cust_df, CUST_OUTLIER_FEATURES, contamination=0.04
    )
    cust_out = pd.concat([cust_df.reset_index(drop=True), cust_flags.reset_index(drop=True)], axis=1)
    cust_out.to_csv(OUTLIER_CUST_PATH, index=False)

    # Save Isolation Forest + scaler for live scoring
    joblib.dump(
        {
            "iso_model": cust_meta.pop("iso_model"),
            "scaler": cust_meta.pop("scaler"),
            "features": CUST_OUTLIER_FEATURES,
        },
        MODELS_DIR / "outlier_detector.joblib",
    )

    # Invoice-level anomalies
    inv_df = (
        df_clean.groupby("InvoiceNo", as_index=False)
        .agg(
            CustomerID=("CustomerID", "first"),
            Country=("Country", "first"),
            InvoiceDate=("InvoiceDate", "max"),
            TotalPrice=("TotalPrice", "sum"),
            TotalQuantity=("Quantity", "sum"),
            UniqueItems=("StockCode", "nunique"),
            AvgUnitPrice=("UnitPrice", "mean"),
        )
    )
    inv_flags, inv_meta = _detect_on_matrix(
        inv_df,
        ["TotalPrice", "TotalQuantity", "UniqueItems", "AvgUnitPrice"],
        contamination=0.02,
    )
    inv_meta.pop("iso_model", None)
    inv_meta.pop("scaler", None)

    inv_out = pd.concat([inv_df, inv_flags], axis=1)
    top_inv_anomalies = (
        inv_out[inv_out["Is_Consensus_Outlier"] == 1]
        .sort_values("Score_IsoForest", ascending=False)
        .head(200)
    )
    top_inv_anomalies.to_csv(OUTLIER_TX_PATH, index=False)

    # Summary stats of consensus customer outliers vs normal
    norm = cust_out[cust_out["Is_Consensus_Outlier"] == 0]
    anom = cust_out[cust_out["Is_Consensus_Outlier"] == 1]
    profile_compare = [
        {
            "group": "Normal Customers",
            "count": int(len(norm)),
            "avg_monetary": round(float(norm["Monetary"].mean()), 2),
            "avg_frequency": round(float(norm["Frequency"].mean()), 2),
            "avg_recency": round(float(norm["Recency"].mean()), 2),
            "revenue_share_pct": round(100.0 * float(norm["Monetary"].sum() / cust_out["Monetary"].sum()), 2),
        },
        {
            "group": "Anomalous / Outliers",
            "count": int(len(anom)),
            "avg_monetary": round(float(anom["Monetary"].mean()), 2),
            "avg_frequency": round(float(anom["Frequency"].mean()), 2),
            "avg_recency": round(float(anom["Recency"].mean()), 2),
            "revenue_share_pct": round(100.0 * float(anom["Monetary"].sum() / cust_out["Monetary"].sum()), 2),
        },
    ]

    return cust_out, {
        "customer_level": cust_meta,
        "invoice_level": inv_meta,
        "profile_compare": profile_compare,
        "top_customer_anomalies": (
            cust_out.sort_values("Score_IsoForest", ascending=False)
            .head(15)[
                [
                    "CustomerID",
                    "Country",
                    "Recency",
                    "Frequency",
                    "Monetary",
                    "TotalQuantity",
                    "Consensus_Votes",
                    "Score_IsoForest",
                ]
            ]
            .to_dict(orient="records")
        ),
    }
