"""Data collection, cleaning, preprocessing, and feature engineering."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    CLEAN_DATA_PATH,
    CUSTOMER_FEATURES_PATH,
    RAW_DATA_PATH,
    SPLIT_DATE,
    TEMPORAL_FEATURES_PATH,
)

# Non-product administrative stock codes found in UCI Online Retail
NON_PRODUCT_CODES = {
    "POST",
    "D",
    "M",
    "BANK CHARGES",
    "PADS",
    "DOT",
    "CRUK",
    "C2",
    "S",
    "B",
}


def load_raw_data(path=RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw UCI Online Retail CSV safely."""
    return pd.read_csv(path, encoding="latin-1", low_memory=False)


def _clean_description(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip().str.upper()
    cleaned = cleaned.apply(lambda s: re.sub(r"\s+", " ", s))
    return cleaned


def clean_retail_data(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Execute systematic data cleaning:
      1. Audit missing values, exact duplicates, cancellations, invalid prices/quantities.
      2. Remove exact duplicates.
      3. Standardize text casing/whitespace for Description, StockCode, Country.
      4. Drop missing CustomerID and Description rows (cannot attribute to customers/baskets).
      5. Filter cancelled invoices (InvoiceNo starting with 'C').
      6. Filter non-positive Quantity and UnitPrice.
      7. Remove non-product administrative stock codes (POST, M, BANK CHARGES, etc.).
      8. Parse InvoiceDate and engineer TotalPrice & temporal attributes.
    """
    stats: dict[str, Any] = {}
    stats["raw_rows"] = int(len(df_raw))
    stats["raw_cols"] = int(df_raw.shape[1])
    stats["missing_before"] = {
        col: int(df_raw[col].isna().sum()) for col in df_raw.columns
    }
    stats["exact_duplicates"] = int(df_raw.duplicated().sum())
    stats["raw_unique_countries"] = int(df_raw["Country"].nunique(dropna=True))

    df = df_raw.copy()

    # Track raw anomalies before dropping
    inv_str = df["InvoiceNo"].astype(str).str.strip()
    stats["cancelled_invoices_rows"] = int(inv_str.str.startswith("C").sum())
    stats["negative_or_zero_qty_rows"] = int((df["Quantity"] <= 0).sum())
    stats["non_positive_price_rows"] = int((df["UnitPrice"] <= 0).sum())

    # Step 1: Remove exact duplicates
    after_dedup = df.drop_duplicates()
    stats["rows_after_dedup"] = int(len(after_dedup))
    stats["removed_duplicates"] = stats["raw_rows"] - stats["rows_after_dedup"]
    df = after_dedup

    # Step 2: Standardize identifiers & text inconsistencies
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip().str.upper()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["Country"] = (
        df["Country"]
        .astype(str)
        .str.strip()
        .replace({"EIRE": "Ireland", "RSA": "South Africa", "Channel Islands": "Channel Islands"})
    )
    df["Description"] = df["Description"].where(df["Description"].notna(), np.nan)

    # Step 3: Impute missing Descriptions where StockCode has a known modal description
    desc_map = (
        df.dropna(subset=["Description"])
        .assign(_d=lambda x: _clean_description(x["Description"]))
        .groupby("StockCode")["_d"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
    )
    missing_desc_mask = df["Description"].isna()
    df.loc[missing_desc_mask, "Description"] = df.loc[missing_desc_mask, "StockCode"].map(desc_map)
    stats["descriptions_imputed_by_stockcode"] = int(
        missing_desc_mask.sum() - df["Description"].isna().sum()
    )

    # Drop remaining rows without Description or CustomerID
    before_null_drop = len(df)
    df = df.dropna(subset=["CustomerID", "Description"])
    stats["removed_missing_customer_or_desc"] = int(before_null_drop - len(df))

    # Clean Description text
    df["Description"] = _clean_description(df["Description"])
    df["CustomerID"] = df["CustomerID"].astype(int).astype(str)

    # Step 4: Remove cancelled transactions
    before_cancel = len(df)
    df = df[~df["InvoiceNo"].str.startswith("C")]
    stats["removed_cancelled_rows"] = int(before_cancel - len(df))

    # Step 5: Remove non-positive quantities and prices
    before_invalid = len(df)
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    stats["removed_invalid_qty_price"] = int(before_invalid - len(df))

    # Step 6: Remove administrative/non-product codes
    before_admin = len(df)
    df = df[~df["StockCode"].isin(NON_PRODUCT_CODES)]
    stats["removed_admin_codes"] = int(before_admin - len(df))

    # Step 7: Parse timestamps & engineer derived transaction attributes
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])
    df["TotalPrice"] = (df["Quantity"] * df["UnitPrice"]).round(4)
    df["Year"] = df["InvoiceDate"].dt.year
    df["Month"] = df["InvoiceDate"].dt.month
    df["YearMonth"] = df["InvoiceDate"].dt.strftime("%Y-%m")
    df["DayOfWeek"] = df["InvoiceDate"].dt.day_name()
    df["DayOfWeekNum"] = df["InvoiceDate"].dt.dayofweek
    df["Hour"] = df["InvoiceDate"].dt.hour
    df["IsWeekend"] = (df["DayOfWeekNum"] >= 5).astype(int)
    df["IsUK"] = (df["Country"] == "United Kingdom").astype(int)

    df = df.sort_values("InvoiceDate").reset_index(drop=True)

    stats["clean_rows"] = int(len(df))
    stats["retention_rate_pct"] = round(100.0 * stats["clean_rows"] / max(stats["raw_rows"], 1), 2)
    stats["missing_after"] = {col: int(df[col].isna().sum()) for col in ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country", "TotalPrice"]}
    stats["date_min"] = str(df["InvoiceDate"].min().date())
    stats["date_max"] = str(df["InvoiceDate"].max().date())
    stats["unique_invoices"] = int(df["InvoiceNo"].nunique())
    stats["unique_customers"] = int(df["CustomerID"].nunique())
    stats["unique_products"] = int(df["StockCode"].nunique())
    stats["unique_countries"] = int(df["Country"].nunique())
    stats["total_revenue"] = round(float(df["TotalPrice"].sum()), 2)
    stats["avg_invoice_value"] = round(float(df.groupby("InvoiceNo")["TotalPrice"].sum().mean()), 2)
    stats["total_units_sold"] = int(df["Quantity"].sum())

    # Summary funnel for chart
    stats["cleaning_funnel"] = [
        {"stage": "Raw Records", "rows": stats["raw_rows"]},
        {"stage": "After Deduplication", "rows": stats["rows_after_dedup"]},
        {"stage": "After Missing Drop", "rows": stats["rows_after_dedup"] - stats["removed_missing_customer_or_desc"]},
        {"stage": "After Cancellations", "rows": stats["rows_after_dedup"] - stats["removed_missing_customer_or_desc"] - stats["removed_cancelled_rows"]},
        {"stage": "Final Clean Data", "rows": stats["clean_rows"]},
    ]
    return df, stats


def build_customer_features(
    df: pd.DataFrame, snapshot_date: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Build rich RFM + behavioral customer features from a transaction dataframe."""
    if snapshot_date is None:
        snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    invoice_agg = (
        df.groupby(["CustomerID", "InvoiceNo"], as_index=False)
        .agg(
            InvoiceDate=("InvoiceDate", "max"),
            InvoiceTotal=("TotalPrice", "sum"),
            InvoiceItems=("Quantity", "sum"),
            InvoiceSKUs=("StockCode", "nunique"),
        )
    )

    cust = df.groupby("CustomerID").agg(
        FirstPurchase=("InvoiceDate", "min"),
        LastPurchase=("InvoiceDate", "max"),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum"),
        TotalQuantity=("Quantity", "sum"),
        UniqueProducts=("StockCode", "nunique"),
        TotalLineItems=("InvoiceNo", "count"),
        AvgUnitPrice=("UnitPrice", "mean"),
        StdUnitPrice=("UnitPrice", "std"),
        WeekendRatio=("IsWeekend", "mean"),
        AvgHour=("Hour", "mean"),
        Country=("Country", lambda s: s.mode().iloc[0]),
        IsUK=("IsUK", "max"),
    )

    cust["Recency"] = (snapshot_date - cust["LastPurchase"]).dt.days.astype(int)
    cust["Tenure"] = (snapshot_date - cust["FirstPurchase"]).dt.days.astype(int)
    cust["ActiveSpan"] = (cust["LastPurchase"] - cust["FirstPurchase"]).dt.days.astype(int)
    cust["AvgOrderValue"] = cust["Monetary"] / cust["Frequency"]
    cust["AvgItemsPerOrder"] = cust["TotalQuantity"] / cust["Frequency"]
    cust["AvgSKUsPerOrder"] = cust["UniqueProducts"] / cust["Frequency"]
    cust["PurchaseRate"] = cust["Frequency"] / np.maximum(cust["Tenure"] / 30.0, 1.0)
    cust["StdUnitPrice"] = cust["StdUnitPrice"].fillna(0.0)

    # Inter-purchase gap statistics
    invoice_agg = invoice_agg.sort_values(["CustomerID", "InvoiceDate"])
    invoice_agg["GapDays"] = invoice_agg.groupby("CustomerID")["InvoiceDate"].diff().dt.days
    gap_stats = invoice_agg.groupby("CustomerID")["GapDays"].agg(
        AvgGapDays="mean",
        MaxGapDays="max",
    )
    cust = cust.join(gap_stats)
    cust["AvgGapDays"] = cust["AvgGapDays"].fillna(cust["Tenure"].astype(float))
    cust["MaxGapDays"] = cust["MaxGapDays"].fillna(cust["Tenure"].astype(float))

    # Order value dispersion
    ord_std = invoice_agg.groupby("CustomerID")["InvoiceTotal"].agg(
        StdOrderValue="std",
        MaxOrderValue="max",
        MinOrderValue="min",
    )
    cust = cust.join(ord_std)
    cust["StdOrderValue"] = cust["StdOrderValue"].fillna(0.0)

    # Revenue in last 30 / 60 days relative to snapshot
    cut_30 = snapshot_date - pd.Timedelta(days=30)
    cut_60 = snapshot_date - pd.Timedelta(days=60)
    m30 = df[df["InvoiceDate"] >= cut_30].groupby("CustomerID")["TotalPrice"].sum()
    m60 = df[df["InvoiceDate"] >= cut_60].groupby("CustomerID")["TotalPrice"].sum()
    cust["Monetary_Last30"] = cust.index.map(m30).fillna(0.0)
    cust["Monetary_Last60"] = cust.index.map(m60).fillna(0.0)
    cust["RecentSpendRatio"] = cust["Monetary_Last60"] / np.maximum(cust["Monetary"], 1e-6)

    # Round numeric columns cleanly
    float_cols = cust.select_dtypes(include=[np.number]).columns
    cust[float_cols] = cust[float_cols].round(4)

    return cust.reset_index()


def build_temporal_dataset(df: pd.DataFrame, split_date: str = SPLIT_DATE) -> pd.DataFrame:
    """
    Create a leak-free temporal dataset for supervised learning:
      - Feature window: InvoiceDate < split_date
      - Target window : InvoiceDate >= split_date
      - Is_Churn (Classification): 1 if customer did NOT purchase in target window, else 0.
      - Future_Spend (Regression): total Monetary spend in target window (0 if churned).
      - Future_Orders: number of invoices in target window.
    """
    split_ts = pd.Timestamp(split_date)
    obs_df = df[df["InvoiceDate"] < split_ts].copy()
    fut_df = df[df["InvoiceDate"] >= split_ts].copy()

    features = build_customer_features(obs_df, snapshot_date=split_ts)

    fut_agg = (
        fut_df.groupby("CustomerID")
        .agg(
            Future_Spend=("TotalPrice", "sum"),
            Future_Orders=("InvoiceNo", "nunique"),
        )
        .reset_index()
    )

    temporal = features.merge(fut_agg, on="CustomerID", how="left")
    temporal["Future_Spend"] = temporal["Future_Spend"].fillna(0.0).round(4)
    temporal["Future_Orders"] = temporal["Future_Orders"].fillna(0).astype(int)
    temporal["Is_Churn"] = (temporal["Future_Orders"] == 0).astype(int)
    temporal["Log_Future_Spend"] = np.log1p(temporal["Future_Spend"]).round(4)

    return temporal


def prepare_and_save_all() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run full data prep, save CSV outputs, and return dataframes + stats."""
    df_raw = load_raw_data()
    df_clean, stats = clean_retail_data(df_raw)
    cust_full = build_customer_features(df_clean)
    temporal = build_temporal_dataset(df_clean, split_date=SPLIT_DATE)

    stats["temporal_split_date"] = SPLIT_DATE
    stats["temporal_customers"] = int(len(temporal))
    stats["churn_rate_pct"] = round(100.0 * float(temporal["Is_Churn"].mean()), 2)
    stats["active_returners"] = int((temporal["Is_Churn"] == 0).sum())
    stats["churners"] = int((temporal["Is_Churn"] == 1).sum())
    stats["avg_future_spend_all"] = round(float(temporal["Future_Spend"].mean()), 2)
    stats["avg_future_spend_returners"] = round(
        float(temporal.loc[temporal["Future_Spend"] > 0, "Future_Spend"].mean()), 2
    )

    df_clean.to_csv(CLEAN_DATA_PATH, index=False)
    cust_full.to_csv(CUSTOMER_FEATURES_PATH, index=False)
    temporal.to_csv(TEMPORAL_FEATURES_PATH, index=False)

    return df_clean, cust_full, temporal, stats
