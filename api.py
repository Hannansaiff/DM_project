"""FastAPI REST API for live ShopPulse DM model deployment (Bonus Feature)."""
from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import DATA_DIR, MODELS_DIR, RESULTS_JSON_PATH
from src.database import init_db, log_prediction

app = FastAPI(
    title="ShopPulse DM API",
    description="REST API serving trained Classification, Regression, Clustering, Anomaly Detection, and Recommendation models.",
    version="1.0.0",
)

_MODELS: dict[str, Any] = {}


def _get_models() -> dict[str, Any]:
    if not _MODELS:
        _MODELS["clf"] = joblib.load(MODELS_DIR / "churn_classifier.joblib")
        _MODELS["reg"] = joblib.load(MODELS_DIR / "spend_regressor.joblib")
        _MODELS["cluster"] = joblib.load(MODELS_DIR / "customer_clusterer.joblib")
        _MODELS["outlier"] = joblib.load(MODELS_DIR / "outlier_detector.joblib")
    return _MODELS


class CustomerInput(BaseModel):
    recency: float = Field(..., ge=0, description="Days since last purchase")
    frequency: int = Field(..., ge=1, description="Total unique invoices")
    monetary: float = Field(..., gt=0, description="Total historical spend (GBP)")
    unique_products: int = Field(..., ge=1, description="Unique SKU count")
    tenure_days: float = Field(..., ge=1, description="Days since first purchase")
    is_uk: int = Field(1, ge=0, le=1, description="1 if United Kingdom else 0")


@app.get("/health")
def health() -> dict[str, str]:
    init_db()
    return {"status": "ok", "service": "ShopPulse DM API"}


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    if not RESULTS_JSON_PATH.exists():
        raise HTTPException(status_code=404, detail="Pipeline results not found.")
    with open(RESULTS_JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        "data_prep": data["data_prep"],
        "best_classifier": data["classification"]["best_metrics"],
        "best_regressor": data["regression"]["best_metrics"],
        "best_clustering": data["clustering"]["comparison"],
        "association_rules": data["association_rules"]["comparison"],
    }


@app.post("/predict")
def predict(payload: CustomerInput) -> dict[str, Any]:
    models = _get_models()
    aov = payload.monetary / max(payload.frequency, 1)
    active_span = max(payload.tenure_days - payload.recency, 0)
    avg_gap = active_span / max(payload.frequency - 1, 1) if payload.frequency > 1 else payload.tenure_days
    purchase_rate = payload.frequency / max(payload.tenure_days / 30.0, 1.0)
    last30 = payload.monetary * (0.25 if payload.recency <= 30 else 0.0)
    last60 = payload.monetary * (0.45 if payload.recency <= 60 else 0.0)

    row = pd.DataFrame(
        [{
            "Recency": payload.recency,
            "Frequency": payload.frequency,
            "Monetary": payload.monetary,
            "TotalQuantity": payload.monetary / 2.2,
            "UniqueProducts": payload.unique_products,
            "AvgOrderValue": aov,
            "AvgItemsPerOrder": (payload.monetary / 2.2) / max(payload.frequency, 1),
            "AvgSKUsPerOrder": payload.unique_products / max(payload.frequency, 1),
            "PurchaseRate": purchase_rate,
            "Tenure": payload.tenure_days,
            "ActiveSpan": active_span,
            "AvgGapDays": avg_gap,
            "MaxGapDays": avg_gap * 1.4,
            "StdOrderValue": aov * 0.35,
            "AvgUnitPrice": 2.8,
            "WeekendRatio": 0.14,
            "AvgHour": 12.6,
            "IsUK": payload.is_uk,
            "Monetary_Last30": last30,
            "Monetary_Last60": last60,
            "RecentSpendRatio": last60 / max(payload.monetary, 1e-6),
        }]
    )

    clf_art = models["clf"]
    reg_art = models["reg"]
    cl_art = models["cluster"]
    out_art = models["outlier"]

    churn_prob = float(clf_art["model"].predict_proba(row[clf_art["features"]])[0, 1])
    churn_label = "High Churn Risk" if churn_prob >= 0.5 else "Likely Retained"
    pred_spend = float(np.expm1(np.clip(reg_art["model"].predict(row[reg_art["features"]])[0], 0.0, 14.0)))

    cl_log = pd.DataFrame(
        np.log1p(np.maximum(row[cl_art["features"]].to_numpy(), 0.0)),
        columns=cl_art["features"],
    )
    cl_scaled = cl_art["scaler"].transform(cl_log)
    cid = int(cl_art["kmeans"].predict(cl_scaled)[0])
    segment = cl_art["segment_names"][cid]

    out_log = pd.DataFrame(
        np.log1p(np.maximum(row[out_art["features"]].to_numpy(), 0.0)),
        columns=out_art["features"],
    )
    out_scaled = out_art["scaler"].transform(out_log)
    is_anomaly = bool(out_art["iso_model"].predict(out_scaled)[0] == -1)

    log_prediction(
        {
            "source": "fastapi_rest",
            "recency": payload.recency,
            "frequency": payload.frequency,
            "monetary": payload.monetary,
            "avg_order_value": round(aov, 2),
            "unique_products": payload.unique_products,
            "tenure_days": payload.tenure_days,
            "churn_probability": round(churn_prob, 4),
            "churn_prediction": churn_label,
            "predicted_future_spend": round(pred_spend, 2),
            "assigned_segment": segment,
            "anomaly_flag": is_anomaly,
        }
    )

    return {
        "churn_model": clf_art["model_name"],
        "churn_probability": round(churn_prob, 4),
        "churn_prediction": churn_label,
        "regression_model": reg_art["model_name"],
        "predicted_future_spend_gbp": round(pred_spend, 2),
        "cluster_id": cid,
        "segment": segment,
        "is_anomaly": is_anomaly,
    }


@app.get("/recommend/{product_name}")
def recommend(product_name: str, top_n: int = 5) -> dict[str, Any]:
    sim_path = DATA_DIR / "product_similarity_matrix.csv"
    if not sim_path.exists():
        raise HTTPException(status_code=404, detail="Product similarity matrix not built.")
    df_sim = pd.read_csv(sim_path, index_col=0)
    query = product_name.strip().upper()
    if query not in df_sim.index:
        matches = [p for p in df_sim.index if query in p]
        if not matches:
            raise HTTPException(status_code=404, detail=f"Product '{product_name}' not found in top-50 matrix.")
        query = matches[0]
    top = df_sim.loc[query].drop(query, errors="ignore").sort_values(ascending=False).head(top_n)
    return {
        "query": query,
        "recommendations": [{"product": k, "cosine_similarity": round(float(v), 4)} for k, v in top.items()],
    }
