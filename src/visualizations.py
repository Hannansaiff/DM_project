"""Publication-quality chart generator (300 DPI PNG) for reports & slides."""
from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from .config import COLOR_LIST, FIGURES_DIR, PALETTE

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#E2E8F0",
    }
)


def _save(fig: plt.Figure, filename: str) -> str:
    out = FIGURES_DIR / filename
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return str(out)


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.75, zorder=0)
    ax.set_axisbelow(True)


def fig_01_cleaning_funnel(prep_stats: dict[str, Any]) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    funnel = prep_stats["cleaning_funnel"]
    stages = [d["stage"] for d in funnel]
    rows = [d["rows"] for d in funnel]
    colors = [PALETTE["navy"], PALETTE["blue"], PALETTE["teal"], PALETTE["amber"], PALETTE["emerald"]]
    y = np.arange(len(stages))[::-1]
    bars = ax1.barh(y, rows, color=colors, height=0.6, zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(stages, fontsize=9.5)
    ax1.set_xlabel("Number of Records")
    ax1.set_title("Data Cleaning Funnel (Row Retention)")
    ax1.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", alpha=0.6, zorder=0)
    for bar, r in zip(bars, rows):
        pct = 100.0 * r / rows[0]
        ax1.text(
            bar.get_width() + rows[0] * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{r:,} ({pct:.1f}%)",
            va="center",
            fontsize=8.7,
            fontweight="bold",
            color=PALETTE["navy"],
        )
    ax1.set_xlim(0, rows[0] * 1.28)

    issues = {
        "Missing CustomerID": prep_stats["missing_before"]["CustomerID"],
        "Exact Duplicates": prep_stats["removed_duplicates"],
        "Cancelled Invoices": prep_stats["cancelled_invoices_rows"],
        "Qty <= 0 Rows": prep_stats["negative_or_zero_qty_rows"],
        "Price <= 0 Rows": prep_stats["non_positive_price_rows"],
        "Missing Description": prep_stats["missing_before"]["Description"],
    }
    labels = list(issues.keys())
    vals = list(issues.values())
    b2 = ax2.bar(range(len(labels)), vals, color=[PALETTE["crimson"], PALETTE["coral"], PALETTE["amber"], PALETTE["purple"], PALETTE["blue"], PALETTE["slate"]], width=0.62, zorder=3)
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.8)
    ax2.set_ylabel("Affected Rows (Raw Audit)")
    ax2.set_title("Data Quality Issues Identified in Raw Dataset")
    ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    _style_ax(ax2)
    for bar, v in zip(b2, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(vals) * 0.015, f"{v:,}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=PALETTE["navy"])

    fig.suptitle("Data Preparation & Quality Audit — UCI Online Retail Dataset", fontsize=13.5, fontweight="bold", y=1.02, color=PALETTE["navy"])
    fig.tight_layout()
    return _save(fig, "01_data_cleaning_funnel.png")


def fig_02_eda_revenue_trends(df_clean: pd.DataFrame) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))

    monthly = df_clean.groupby("YearMonth").agg(
        Revenue=("TotalPrice", "sum"),
        Orders=("InvoiceNo", "nunique"),
    ).reset_index()

    x = np.arange(len(monthly))
    ax1.bar(x, monthly["Revenue"] / 1000.0, color=PALETTE["teal"], alpha=0.88, width=0.68, label="Revenue (£K)", zorder=3)
    ax1.plot(x, monthly["Revenue"] / 1000.0, color=PALETTE["navy"], marker="o", linewidth=1.8, markersize=5, zorder=4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(monthly["YearMonth"], rotation=38, ha="right", fontsize=8.5)
    ax1.set_ylabel("Monthly Revenue (£ Thousands)")
    ax1.set_title("Monthly Revenue Trajectory (Dec 2010 – Dec 2011)")
    _style_ax(ax1)

    ax1_r = ax1.twinx()
    ax1_r.plot(x, monthly["Orders"], color=PALETTE["coral"], marker="s", linestyle="--", linewidth=1.6, markersize=4.5, label="Orders")
    ax1_r.set_ylabel("Unique Invoices / Orders", color=PALETTE["coral"])
    ax1_r.tick_params(axis="y", labelcolor=PALETTE["coral"])
    ax1_r.spines["top"].set_visible(False)

    # Top 10 countries excluding UK + show UK share note
    country_rev = df_clean.groupby("Country")["TotalPrice"].sum().sort_values(ascending=False)
    uk_share = 100.0 * country_rev.get("United Kingdom", 0.0) / country_rev.sum()
    top_non_uk = country_rev.drop("United Kingdom", errors="ignore").head(10)[::-1]
    bars = ax2.barh(top_non_uk.index, top_non_uk.values / 1000.0, color=PALETTE["blue"], height=0.65, zorder=3)
    ax2.set_xlabel("Revenue (£ Thousands)")
    ax2.set_title(f"Top 10 International Markets (UK = {uk_share:.1f}% of Total)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", alpha=0.6, zorder=0)
    for bar, v in zip(bars, top_non_uk.values / 1000.0):
        ax2.text(bar.get_width() + 3, bar.get_y() + bar.get_height() / 2, f"£{v:,.1f}K", va="center", fontsize=8.3, color=PALETTE["navy"])

    fig.tight_layout()
    return _save(fig, "02_eda_revenue_trends.png")


def fig_03_eda_distributions_boxplots(cust_df: pd.DataFrame, df_clean: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))

    # Histograms (log1p transformed RFM)
    ax = axes[0, 0]
    ax.hist(cust_df["Recency"], bins=32, color=PALETTE["teal"], edgecolor="white", alpha=0.9, zorder=3)
    ax.axvline(cust_df["Recency"].median(), color=PALETTE["coral"], linestyle="--", linewidth=1.8, label=f"Median: {cust_df['Recency'].median():.0f} days")
    ax.set_title("Customer Recency Distribution")
    ax.set_xlabel("Days Since Last Purchase")
    ax.set_ylabel("Customer Count")
    ax.legend()
    _style_ax(ax)

    ax = axes[0, 1]
    ax.hist(np.log1p(cust_df["Monetary"]), bins=32, color=PALETTE["navy"], edgecolor="white", alpha=0.88, zorder=3)
    ax.axvline(np.log1p(cust_df["Monetary"]).median(), color=PALETTE["amber"], linestyle="--", linewidth=1.8, label=f"Median: £{cust_df['Monetary'].median():,.0f}")
    ax.set_title("Log(1 + Monetary Spend) Distribution")
    ax.set_xlabel("log(1 + Total Spend £)")
    ax.set_ylabel("Customer Count")
    ax.legend()
    _style_ax(ax)

    # Boxplots of log-scaled RFM features
    ax = axes[1, 0]
    cols = ["Recency", "Frequency", "Monetary", "UniqueProducts", "AvgOrderValue"]
    data_box = [np.log1p(np.maximum(cust_df[c], 0.0)) for c in cols]
    bp = ax.boxplot(data_box, tick_labels=["Recency", "Frequency", "Monetary", "Unique SKUs", "Avg Order"], patch_artist=True, medianprops={"color": PALETTE["coral"], "linewidth": 1.8})
    for patch, color in zip(bp["boxes"], COLOR_LIST[:5]):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)
    ax.set_title("Boxplots of Log-Transformed Customer Features")
    ax.set_ylabel("log(1 + Value)")
    _style_ax(ax)

    # Day of week x Hour order heatmap
    ax = axes[1, 1]
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Sunday"]
    piv = (
        df_clean[df_clean["DayOfWeek"].isin(day_order)]
        .pivot_table(index="DayOfWeek", columns="Hour", values="InvoiceNo", aggfunc="nunique", fill_value=0)
        .reindex(day_order)
    )
    im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="YlGnBu")
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([d[:3] for d in piv.index])
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns, fontsize=8.2)
    ax.set_xlabel("Hour of Day")
    ax.set_title("Shopping Activity Heatmap (Unique Orders)")
    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label("Orders")

    fig.suptitle("Exploratory Data Analysis — Distributions, Boxplots & Temporal Heatmap", fontsize=13.5, fontweight="bold", y=1.01, color=PALETTE["navy"])
    fig.tight_layout()
    return _save(fig, "03_eda_distributions_boxplots.png")


def fig_04_correlation_matrix(cust_df: pd.DataFrame) -> str:
    cols = ["Recency", "Frequency", "Monetary", "TotalQuantity", "UniqueProducts", "AvgOrderValue", "Tenure", "AvgGapDays", "WeekendRatio", "AvgHour"]
    corr = cust_df[cols].corr()
    fig, ax = plt.subplots(figsize=(9.6, 7.6))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=32, ha="right", fontsize=9)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols, fontsize=9)
    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr.iloc[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(val) > 0.55 else PALETTE["navy"], fontweight="bold" if abs(val) > 0.5 else "normal")
    cbar = fig.colorbar(im, ax=ax, shrink=0.86)
    cbar.set_label("Pearson Correlation (r)")
    ax.set_title("Feature Correlation Matrix — Customer Behavioral Attributes", fontsize=13, fontweight="bold", color=PALETTE["navy"], pad=12)
    fig.tight_layout()
    return _save(fig, "04_correlation_matrix.png")


def fig_05_classification_comparison(clf_res: dict[str, Any]) -> str:
    df = pd.DataFrame(clf_res["comparison"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))

    models = df["model"].tolist()
    x = np.arange(len(models))
    w = 0.21
    ax1.bar(x - 1.5 * w, df["accuracy"], w, label="Accuracy", color=PALETTE["navy"], zorder=3)
    ax1.bar(x - 0.5 * w, df["precision"], w, label="Precision", color=PALETTE["blue"], zorder=3)
    ax1.bar(x + 0.5 * w, df["recall"], w, label="Recall", color=PALETTE["teal"], zorder=3)
    ax1.bar(x + 1.5 * w, df["f1"], w, label="F1-Score", color=PALETTE["coral"], zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=22, ha="right", fontsize=8.8)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("Score")
    ax1.set_title("Classification Metrics Comparison (Test Set)")
    ax1.legend(ncol=2, fontsize=8.5, loc="lower right")
    _style_ax(ax1)

    for idx, (m, curve) in enumerate(clf_res["roc_curves"].items()):
        lw = 2.6 if m == clf_res["best_model"] else 1.5
        ax2.plot(curve["fpr"], curve["tpr"], color=COLOR_LIST[idx % len(COLOR_LIST)], linewidth=lw, label=f"{m} (AUC={curve['auc']:.3f})")
    ax2.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.2, label="Random Baseline")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.set_title("ROC Curves — Leak-Free Churn Prediction")
    ax2.legend(fontsize=7.9, loc="lower right")
    _style_ax(ax2)

    fig.suptitle(f"Classification Results — Best Model: {clf_res['best_model']} (ROC-AUC = {clf_res['best_metrics']['roc_auc']:.4f})", fontsize=13, fontweight="bold", y=1.02, color=PALETTE["navy"])
    fig.tight_layout()
    return _save(fig, "05_classification_comparison.png")


def fig_06_classification_cm_importance(clf_res: dict[str, Any]) -> str:
    best = clf_res["best_model"]
    cm = np.array(clf_res["confusion_matrices"][best])
    imp_dict = clf_res["feature_importances"].get(best) or next(iter(clf_res["feature_importances"].values()))
    top_imp = list(imp_dict.items())[:12][::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    im = ax1.imshow(cm, cmap="Blues")
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Retained (0)", "Churned (1)"])
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["Retained (0)", "Churned (1)"])
    ax1.set_xlabel("Predicted Label")
    ax1.set_ylabel("Actual Label")
    ax1.set_title(f"Confusion Matrix — {best}")
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            ax1.text(j, i, f"{v:,}\n({100.0 * v / total:.1f}%)", ha="center", va="center", fontsize=11, fontweight="bold", color="white" if v > cm.max() * 0.55 else PALETTE["navy"])
    fig.colorbar(im, ax=ax1, shrink=0.82)

    names = [k for k, _ in top_imp]
    vals = [v for _, v in top_imp]
    bars = ax2.barh(names, vals, color=PALETTE["teal"], height=0.65, zorder=3)
    ax2.set_xlabel("Normalized Importance Score")
    ax2.set_title(f"Top 12 Churn Predictors — {best}")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", alpha=0.6, zorder=0)
    for bar, v in zip(bars, vals):
        ax2.text(bar.get_width() + max(vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.3, color=PALETTE["navy"])
    ax2.set_xlim(0, max(vals) * 1.18)

    fig.tight_layout()
    return _save(fig, "06_classification_cm_importance.png")


def fig_07_clustering_elbow_pca(cust_clustered: pd.DataFrame, cl_res: dict[str, Any]) -> str:
    sweep = pd.DataFrame(cl_res["k_sweep"])
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.5))

    ax1.plot(sweep["k"], sweep["inertia"], marker="o", color=PALETTE["navy"], linewidth=2.2, markersize=6.5)
    ax1.axvline(cl_res["optimal_k"], color=PALETTE["coral"], linestyle="--", linewidth=1.6, label=f"Selected k={cl_res['optimal_k']}")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Within-Cluster Sum of Squares (Inertia)")
    ax1.set_title("Elbow Method")
    ax1.legend()
    _style_ax(ax1)

    ax2.plot(sweep["k"], sweep["silhouette"], marker="s", color=PALETTE["teal"], linewidth=2.2, markersize=6.5, label="Silhouette ↑")
    ax2.axvline(cl_res["optimal_k"], color=PALETTE["coral"], linestyle="--", linewidth=1.6, label=f"Selected k={cl_res['optimal_k']}")
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_title("Silhouette Score vs k")
    ax2.legend()
    _style_ax(ax2)

    segs = sorted(cust_clustered["Segment"].unique())
    for idx, seg in enumerate(segs):
        sub = cust_clustered[cust_clustered["Segment"] == seg]
        ax3.scatter(sub["PCA1"], sub["PCA2"], s=14, alpha=0.62, label=f"{seg} (n={len(sub):,})", color=COLOR_LIST[idx % len(COLOR_LIST)], edgecolors="none")
    var = cl_res["pca_explained_variance"]
    ax3.set_xlabel(f"PCA 1 ({var[0]*100:.1f}% var)")
    ax3.set_ylabel(f"PCA 2 ({var[1]*100:.1f}% var)")
    ax3.set_title("Customer Segments (PCA 2D Projection)")
    ax3.legend(fontsize=7.8, markerscale=1.6, loc="best")
    _style_ax(ax3)

    fig.suptitle("Customer Segmentation — K-Means Diagnostics & PCA Projection", fontsize=13.5, fontweight="bold", y=1.02, color=PALETTE["navy"])
    fig.tight_layout()
    return _save(fig, "07_clustering_elbow_pca.png")


def fig_08_cluster_profiles(cl_res: dict[str, Any]) -> str:
    prof = pd.DataFrame(cl_res["profiles"]).sort_values("Avg_Monetary", ascending=False)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    x = np.arange(len(prof))
    w = 0.35
    b1 = ax1.bar(x - w / 2, prof["Customer_Share_Pct"], w, label="Customer Share (%)", color=PALETTE["blue"], zorder=3)
    b2 = ax1.bar(x + w / 2, prof["Revenue_Share_Pct"], w, label="Revenue Share (%)", color=PALETTE["coral"], zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(prof["Segment"], rotation=16, ha="right", fontsize=9)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Customer Share vs. Revenue Share by Segment")
    ax1.legend()
    _style_ax(ax1)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=PALETTE["navy"])

    # Normalized RFM comparison bars
    metrics = ["Avg_Recency", "Avg_Frequency", "Avg_Monetary", "Avg_UniqueProducts"]
    norm = prof[metrics].copy()
    for m in metrics:
        norm[m] = norm[m] / max(norm[m].max(), 1e-6)
    im = ax2.imshow(norm.to_numpy(), cmap="YlGnBu", aspect="auto", vmin=0, vmax=1)
    ax2.set_yticks(range(len(prof)))
    ax2.set_yticklabels(prof["Segment"], fontsize=9)
    ax2.set_xticks(range(len(metrics)))
    ax2.set_xticklabels(["Recency\n(days)", "Frequency\n(orders)", "Monetary\n(£)", "Unique\nSKUs"], fontsize=9)
    ax2.set_title("Segment RFM Profile Heatmap (Actual Means)")
    for i in range(len(prof)):
        for j, m in enumerate(metrics):
            val = prof.iloc[i][m]
            txt = f"£{val:,.0f}" if m == "Avg_Monetary" else f"{val:,.1f}"
            ax2.text(j, i, txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color="white" if norm.iloc[i, j] > 0.58 else PALETTE["navy"])
    fig.colorbar(im, ax=ax2, shrink=0.82, label="Relative Intensity")

    fig.tight_layout()
    return _save(fig, "08_cluster_profiles.png")


def fig_09_association_rules(fp_rules: pd.DataFrame, assoc_res: dict[str, Any]) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))

    if len(fp_rules) > 0:
        sc = ax1.scatter(
            fp_rules["support"],
            fp_rules["confidence"],
            c=fp_rules["lift"],
            s=np.clip(fp_rules["lift"] * 22, 25, 220),
            cmap="viridis",
            alpha=0.82,
            edgecolors="white",
            linewidth=0.5,
            zorder=3,
        )
        cbar = fig.colorbar(sc, ax=ax1, shrink=0.88)
        cbar.set_label("Lift")
        ax1.set_xlabel("Support")
        ax1.set_ylabel("Confidence")
        ax1.set_title(f"Association Rules: Support vs Confidence ({len(fp_rules)} rules)")
        _style_ax(ax1)

        top = fp_rules.head(10).iloc[::-1]
        labels = [
            f"{(a[:22] + '..' if len(a) > 24 else a)}  →  {(c[:20] + '..' if len(c) > 22 else c)}"
            for a, c in zip(top["antecedents"], top["consequents"])
        ]
        y_pos = np.arange(len(labels))
        bars = ax2.barh(y_pos, top["lift"].to_numpy(), color=PALETTE["teal"], height=0.66, zorder=3)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(labels, fontsize=7.6)
        ax2.set_xlabel("Lift (Higher = Stronger Co-Purchase)")
        ax2.set_title("Top 10 Market Basket Rules by Lift")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.grid(axis="x", alpha=0.6, zorder=0)
        for bar, v in zip(bars, top["lift"]):
            ax2.text(bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2, f"{v:.2f}x", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["navy"])
        ax2.set_xlim(0, top["lift"].max() * 1.18)

    comp = assoc_res["comparison"]
    note = f"Runtime — {comp[0]['algorithm']}: {comp[0]['runtime_ms']:.1f} ms | {comp[1]['algorithm']}: {comp[1]['runtime_ms']:.1f} ms"
    fig.suptitle(f"Association Rule Mining — Market Basket Analysis\n{note}", fontsize=12.4, fontweight="bold", y=1.04, color=PALETTE["navy"])
    fig.tight_layout()
    return _save(fig, "09_association_rules.png")


def fig_10_regression_comparison(reg_res: dict[str, Any]) -> str:
    df = pd.DataFrame(reg_res["comparison"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8))

    models = df["model"].tolist()
    x = np.arange(len(models))
    b1 = ax1.bar(x - 0.18, df["r2_log"], 0.35, label="Test R² (log1p)", color=PALETTE["teal"], zorder=3)
    b2 = ax1.bar(x + 0.18, df["cv_r2_mean"], 0.35, label="5-Fold CV R²", color=PALETTE["navy"], zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=22, ha="right", fontsize=8.8)
    ax1.set_ylabel("R² Score")
    ax1.set_title("Regression Model Comparison (Log Future Spend)")
    ax1.legend()
    _style_ax(ax1)
    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, max(h, 0) + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=PALETTE["navy"])

    best = reg_res["best_model"]
    y_true = np.array(reg_res["y_test_log_sample"])
    y_pred = np.array(reg_res["predictions_sample"][best])
    ax2.scatter(y_true, y_pred, s=16, alpha=0.52, color=PALETTE["blue"], edgecolors="none", zorder=3)
    lo, hi = 0.0, max(y_true.max(), y_pred.max()) * 1.02
    ax2.plot([lo, hi], [lo, hi], linestyle="--", color=PALETTE["coral"], linewidth=1.8, label="Ideal Prediction (y = x)")
    ax2.set_xlabel("Actual log(1 + Future Spend £)")
    ax2.set_ylabel("Predicted log(1 + Future Spend £)")
    ax2.set_title(f"Actual vs. Predicted — {best}")
    ax2.legend()
    _style_ax(ax2)

    fig.suptitle(f"Regression Results — Best Model: {best} (R² = {reg_res['best_metrics']['r2_log']:.4f}, RMSE_log = {reg_res['best_metrics']['rmse_log']:.4f})", fontsize=12.8, fontweight="bold", y=1.02, color=PALETTE["navy"])
    fig.tight_layout()
    return _save(fig, "10_regression_comparison.png")


def fig_11_outlier_detection(cust_out: pd.DataFrame, out_res: dict[str, Any]) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8))

    comp = pd.DataFrame(out_res["customer_level"]["comparison"])
    bars = ax1.bar(comp["method"], comp["outliers_flagged"], color=[PALETTE["blue"], PALETTE["teal"], PALETTE["coral"], PALETTE["purple"]], width=0.58, zorder=3)
    ax1.set_ylabel("Customers Flagged as Outliers")
    ax1.set_title("Customer Outlier Detection — Method Comparison")
    ax1.tick_params(axis="x", rotation=16, labelsize=9)
    _style_ax(ax1)
    for bar, (_, row) in zip(bars, comp.iterrows()):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3, f"{int(row['outliers_flagged'])}\n({row['outlier_pct']:.1f}%)", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PALETTE["navy"])
    ax1.set_ylim(0, comp["outliers_flagged"].max() * 1.26)

    norm = cust_out[cust_out["Is_Consensus_Outlier"] == 0]
    anom = cust_out[cust_out["Is_Consensus_Outlier"] == 1]
    ax2.scatter(np.log1p(norm["Frequency"]), np.log1p(norm["Monetary"]), s=12, alpha=0.45, color=PALETTE["slate"], label=f"Normal (n={len(norm):,})", edgecolors="none", zorder=2)
    ax2.scatter(np.log1p(anom["Frequency"]), np.log1p(anom["Monetary"]), s=34, alpha=0.88, color=PALETTE["crimson"], marker="X", label=f"Consensus Outlier (n={len(anom):,})", zorder=4)
    ax2.set_xlabel("log(1 + Purchase Frequency)")
    ax2.set_ylabel("log(1 + Total Monetary Spend £)")
    ax2.set_title("Consensus Anomalies (≥2 of 4 Methods Agree)")
    ax2.legend(fontsize=8.8)
    _style_ax(ax2)

    fig.suptitle("Outlier & Anomaly Detection — Statistical vs. ML Methods", fontsize=13.2, fontweight="bold", y=1.02, color=PALETTE["navy"])
    fig.tight_layout()
    return _save(fig, "11_outlier_detection.png")


def fig_12_similarity_heatmaps(sim_res: dict[str, Any]) -> str:
    ids = [f"C{cid[-4:]}" for cid in sim_res["sample_customer_ids"][:14]]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7))

    specs = [
        ("euclidean", "Euclidean Distance (L2)", "YlOrRd", False),
        ("cosine", "Cosine Similarity", "YlGnBu", True),
        ("jaccard", "Jaccard Basket Similarity", "PuBuGn", True),
    ]
    for ax, (key, title, cmap, is_sim) in zip(axes, specs):
        mat = np.array(sim_res["matrices"][key])[:14, :14]
        im = ax.imshow(mat, cmap=cmap, vmin=0 if is_sim else None, vmax=1 if is_sim else None)
        ax.set_xticks(range(len(ids)))
        ax.set_xticklabels(ids, rotation=48, ha="right", fontsize=7.6)
        ax.set_yticks(range(len(ids)))
        ax.set_yticklabels(ids, fontsize=7.6)
        ax.set_title(title, fontsize=11.5)
        fig.colorbar(im, ax=ax, shrink=0.78)

    fig.suptitle("Similarity & Dissimilarity Heatmaps — Top 14 High-Value Customers", fontsize=13.5, fontweight="bold", y=1.02, color=PALETTE["navy"])
    fig.tight_layout()
    return _save(fig, "12_similarity_heatmaps.png")


def fig_13_algorithm_runtime(results: dict[str, Any]) -> str:
    rows = []
    for r in results["classification"]["comparison"]:
        rows.append(("Classification: " + r["model"], r["train_ms"], PALETTE["navy"]))
    for r in results["regression"]["comparison"]:
        rows.append(("Regression: " + r["model"], r["train_ms"], PALETTE["teal"]))
    for r in results["clustering"]["comparison"]:
        rows.append(("Clustering: " + r["algorithm"].split(" (")[0], r["runtime_ms"], PALETTE["amber"]))
    for r in results["association_rules"]["comparison"]:
        rows.append(("Assoc Rules: " + r["algorithm"].split(" (")[0], r["runtime_ms"], PALETTE["coral"]))

    rows.sort(key=lambda x: x[1])
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    bars = ax.barh(labels, vals, color=colors, height=0.66, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Execution / Training Time (ms, log scale)")
    ax.set_title("Computational Efficiency Across All Data Mining Algorithms", fontsize=13, fontweight="bold", color=PALETTE["navy"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.6, which="both", zorder=0)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_width() * 1.12, bar.get_y() + bar.get_height() / 2, f"{v:,.1f} ms", va="center", fontsize=8.0, color=PALETTE["navy"])
    ax.set_xlim(right=max(vals) * 3.0)
    fig.tight_layout()
    return _save(fig, "13_algorithm_efficiency.png")


def generate_all_figures(
    df_clean: pd.DataFrame,
    cust_clustered: pd.DataFrame,
    cust_out: pd.DataFrame,
    fp_rules: pd.DataFrame,
    results: dict[str, Any],
) -> list[str]:
    paths = [
        fig_01_cleaning_funnel(results["data_prep"]),
        fig_02_eda_revenue_trends(df_clean),
        fig_03_eda_distributions_boxplots(cust_clustered, df_clean),
        fig_04_correlation_matrix(cust_clustered),
        fig_05_classification_comparison(results["classification"]),
        fig_06_classification_cm_importance(results["classification"]),
        fig_07_clustering_elbow_pca(cust_clustered, results["clustering"]),
        fig_08_cluster_profiles(results["clustering"]),
        fig_09_association_rules(fp_rules, results["association_rules"]),
        fig_10_regression_comparison(results["regression"]),
        fig_11_outlier_detection(cust_out, results["outlier_detection"]),
        fig_12_similarity_heatmaps(results["similarity"]),
        fig_13_algorithm_runtime(results),
    ]
    return paths
