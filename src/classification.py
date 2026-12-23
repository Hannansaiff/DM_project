"""Classification module: 6 algorithms predicting customer churn (leak-free)."""
from __future__ import annotations

import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import MODELS_DIR, RANDOM_STATE

CLF_FEATURES = [
    "Recency",
    "Frequency",
    "Monetary",
    "TotalQuantity",
    "UniqueProducts",
    "AvgOrderValue",
    "AvgItemsPerOrder",
    "AvgSKUsPerOrder",
    "PurchaseRate",
    "Tenure",
    "ActiveSpan",
    "AvgGapDays",
    "MaxGapDays",
    "StdOrderValue",
    "AvgUnitPrice",
    "WeekendRatio",
    "AvgHour",
    "IsUK",
    "Monetary_Last30",
    "Monetary_Last60",
    "RecentSpendRatio",
]


def _get_classifiers() -> dict[str, Any]:
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=15, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=6,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "KNN (k=11)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=11, weights="distance")),
            ]
        ),
        "Gaussian Naive Bayes": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", GaussianNB()),
            ]
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def run_classification(temporal_df: pd.DataFrame) -> dict[str, Any]:
    """Train, cross-validate, compare, and persist 6 churn classifiers."""
    X = temporal_df[CLF_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = temporal_df["Is_Churn"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = _get_classifiers()

    results_table: list[dict[str, Any]] = []
    roc_data: dict[str, dict[str, list[float]]] = {}
    confusion_matrices: dict[str, list[list[int]]] = {}
    trained_models: dict[str, Any] = {}
    feature_importances: dict[str, dict[str, float]] = {}

    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        pred_ms = (time.perf_counter() - t1) * 1000.0

        cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
        cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        # Downsample ROC curve cleanly for JSON compactness
        step = max(1, len(fpr) // 120)
        roc_data[name] = {
            "fpr": [round(float(v), 4) for v in fpr[::step]] + ([1.0] if fpr[-1] != 1.0 else []),
            "tpr": [round(float(v), 4) for v in tpr[::step]] + ([1.0] if tpr[-1] != 1.0 else []),
            "auc": round(float(auc), 4),
        }

        cm = confusion_matrix(y_test, y_pred).tolist()
        confusion_matrices[name] = cm

        results_table.append(
            {
                "model": name,
                "accuracy": round(float(acc), 4),
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1": round(float(f1), 4),
                "roc_auc": round(float(auc), 4),
                "cv_f1_mean": round(float(cv_f1.mean()), 4),
                "cv_f1_std": round(float(cv_f1.std()), 4),
                "cv_auc_mean": round(float(cv_auc.mean()), 4),
                "train_ms": round(float(fit_ms), 2),
                "predict_ms": round(float(pred_ms), 2),
            }
        )

        trained_models[name] = model

        # Extract feature importances where available
        raw_est = model.named_steps["clf"] if isinstance(model, Pipeline) else model
        if hasattr(raw_est, "feature_importances_"):
            imp = raw_est.feature_importances_
            feature_importances[name] = {
                f: round(float(v), 4)
                for f, v in sorted(zip(CLF_FEATURES, imp), key=lambda kv: -kv[1])
            }
        elif hasattr(raw_est, "coef_"):
            coef = np.abs(raw_est.coef_[0])
            coef = coef / np.maximum(coef.sum(), 1e-9)
            feature_importances[name] = {
                f: round(float(v), 4)
                for f, v in sorted(zip(CLF_FEATURES, coef), key=lambda kv: -kv[1])
            }

    results_table.sort(key=lambda r: (r["roc_auc"], r["f1"]), reverse=True)
    best_row = results_table[0]
    best_name = best_row["model"]
    best_model = trained_models[best_name]

    # Save best classifier + metadata artifact for live deployment
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "features": CLF_FEATURES,
            "metrics": best_row,
            "all_models": trained_models,
        },
        MODELS_DIR / "churn_classifier.joblib",
    )

    return {
        "features": CLF_FEATURES,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "class_balance_churn_pct": round(100.0 * float(y.mean()), 2),
        "comparison": results_table,
        "best_model": best_name,
        "best_metrics": best_row,
        "roc_curves": roc_data,
        "confusion_matrices": confusion_matrices,
        "feature_importances": feature_importances,
    }
