"""SQLite persistence layer for ShopPulse DM (runs, predictions, uploads)."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from .config import DB_PATH


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS pipeline_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_timestamp TEXT NOT NULL,
                raw_rows INTEGER,
                clean_rows INTEGER,
                num_customers INTEGER,
                best_classifier TEXT,
                best_clf_f1 REAL,
                best_clf_auc REAL,
                best_regressor TEXT,
                best_reg_r2 REAL,
                best_reg_rmse REAL,
                best_cluster_algo TEXT,
                best_silhouette REAL,
                apriori_rules INTEGER,
                fpgrowth_rules INTEGER,
                outliers_flagged INTEGER,
                total_runtime_sec REAL,
                summary_json TEXT
            );

            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                recency REAL,
                frequency REAL,
                monetary REAL,
                avg_order_value REAL,
                unique_products REAL,
                tenure_days REAL,
                churn_probability REAL,
                churn_prediction TEXT,
                predicted_future_spend REAL,
                assigned_segment TEXT,
                anomaly_flag INTEGER
            );

            CREATE TABLE IF NOT EXISTS uploaded_datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                filename TEXT NOT NULL,
                row_count INTEGER,
                col_count INTEGER,
                missing_cells INTEGER,
                duplicate_rows INTEGER,
                notes TEXT
            );
            """
        )


def log_pipeline_run(metrics: dict[str, Any]) -> None:
    init_db()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO pipeline_runs (
                run_timestamp, raw_rows, clean_rows, num_customers,
                best_classifier, best_clf_f1, best_clf_auc,
                best_regressor, best_reg_r2, best_reg_rmse,
                best_cluster_algo, best_silhouette,
                apriori_rules, fpgrowth_rules, outliers_flagged,
                total_runtime_sec, summary_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                metrics.get("raw_rows"),
                metrics.get("clean_rows"),
                metrics.get("num_customers"),
                metrics.get("best_classifier"),
                metrics.get("best_clf_f1"),
                metrics.get("best_clf_auc"),
                metrics.get("best_regressor"),
                metrics.get("best_reg_r2"),
                metrics.get("best_reg_rmse"),
                metrics.get("best_cluster_algo"),
                metrics.get("best_silhouette"),
                metrics.get("apriori_rules"),
                metrics.get("fpgrowth_rules"),
                metrics.get("outliers_flagged"),
                metrics.get("total_runtime_sec"),
                json.dumps(metrics),
            ),
        )


def log_prediction(record: dict[str, Any]) -> None:
    init_db()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs (
                timestamp, source, recency, frequency, monetary,
                avg_order_value, unique_products, tenure_days,
                churn_probability, churn_prediction,
                predicted_future_spend, assigned_segment, anomaly_flag
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                record.get("source", "dashboard"),
                record.get("recency"),
                record.get("frequency"),
                record.get("monetary"),
                record.get("avg_order_value"),
                record.get("unique_products"),
                record.get("tenure_days"),
                record.get("churn_probability"),
                record.get("churn_prediction"),
                record.get("predicted_future_spend"),
                record.get("assigned_segment"),
                int(bool(record.get("anomaly_flag", False))),
            ),
        )


def log_upload(filename: str, df: pd.DataFrame, notes: str = "") -> None:
    init_db()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO uploaded_datasets (
                timestamp, filename, row_count, col_count,
                missing_cells, duplicate_rows, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                filename,
                int(len(df)),
                int(df.shape[1]),
                int(df.isna().sum().sum()),
                int(df.duplicated().sum()),
                notes,
            ),
        )


def fetch_table(table_name: str, limit: int = 50) -> pd.DataFrame:
    allowed = {"pipeline_runs", "prediction_logs", "uploaded_datasets"}
    if table_name not in allowed:
        raise ValueError(f"Table {table_name!r} not allowed")
    init_db()
    with get_conn() as conn:
        return pd.read_sql_query(
            f"SELECT * FROM {table_name} ORDER BY id DESC LIMIT ?",
            conn,
            params=(limit,),
        )
