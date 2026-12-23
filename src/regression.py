"""Regression module: 5 algorithms predicting customer future spend (leak-free)."""
from __future__ import annotations

import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from .classification import CLF_FEATURES
from .config import MODELS_DIR, RANDOM_STATE

REG_FEATURES = list(CLF_FEATURES)


def _get_regressors() -> dict[str, Any]:
    return {
        "Linear Regression": Pipeline(
            [("scaler", StandardScaler()), ("reg", LinearRegression())]
        ),
        "Ridge Regression": Pipeline(
            [("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0))]
        ),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=6, min_samples_leaf=15, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=6,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def run_regression(temporal_df: pd.DataFrame) -> dict[str, Any]:
    """
    Predict log(1 + Future_Spend) for all observation-window customers using a
    leak-free temporal split, and evaluate on both log-scale and GBP scale.
    """
    X = temporal_df[REG_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_log = temporal_df["Log_Future_Spend"].astype(float)
    y_gbp = temporal_df["Future_Spend"].astype(float)

    X_train, X_test, y_train_log, y_test_log, _, y_test_gbp = train_test_split(
        X, y_log, y_gbp, test_size=0.25, random_state=RANDOM_STATE
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = _get_regressors()

    results_table: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}
    predictions_sample: dict[str, list[float]] = {}
    feature_importances: dict[str, dict[str, float]] = {}

    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train_log)
        fit_ms = (time.perf_counter() - t0) * 1000.0

        y_pred_log = np.clip(model.predict(X_test), 0.0, 14.0)
        y_pred_gbp = np.expm1(y_pred_log)

        r2_log = r2_score(y_test_log, y_pred_log)
        rmse_log = float(np.sqrt(mean_squared_error(y_test_log, y_pred_log)))
        mae_log = float(mean_absolute_error(y_test_log, y_pred_log))

        rmse_gbp = float(np.sqrt(mean_squared_error(y_test_gbp, y_pred_gbp)))
        mae_gbp = float(mean_absolute_error(y_test_gbp, y_pred_gbp))
        r2_gbp = r2_score(y_test_gbp, y_pred_gbp)

        cv_r2 = cross_val_score(model, X_train, y_train_log, cv=cv, scoring="r2", n_jobs=-1)

        results_table.append(
            {
                "model": name,
                "r2_log": round(float(r2_log), 4),
                "rmse_log": round(rmse_log, 4),
                "mae_log": round(mae_log, 4),
                "cv_r2_mean": round(float(cv_r2.mean()), 4),
                "cv_r2_std": round(float(cv_r2.std()), 4),
                "r2_gbp": round(float(r2_gbp), 4),
                "rmse_gbp": round(rmse_gbp, 2),
                "mae_gbp": round(mae_gbp, 2),
                "train_ms": round(float(fit_ms), 2),
            }
        )

        trained_models[name] = model
        predictions_sample[name] = [round(float(v), 4) for v in y_pred_log[:400]]

        raw_est = model.named_steps["reg"] if isinstance(model, Pipeline) else model
        if hasattr(raw_est, "feature_importances_"):
            imp = raw_est.feature_importances_
            feature_importances[name] = {
                f: round(float(v), 4)
                for f, v in sorted(zip(REG_FEATURES, imp), key=lambda kv: -kv[1])
            }
        elif hasattr(raw_est, "coef_"):
            coef = np.abs(raw_est.coef_)
            coef = coef / np.maximum(coef.sum(), 1e-9)
            feature_importances[name] = {
                f: round(float(v), 4)
                for f, v in sorted(zip(REG_FEATURES, coef), key=lambda kv: -kv[1])
            }

    results_table.sort(key=lambda r: (r["r2_log"], -r["rmse_log"]), reverse=True)
    best_row = results_table[0]
    best_name = best_row["model"]
    best_model = trained_models[best_name]

    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "features": REG_FEATURES,
            "metrics": best_row,
            "target_transform": "log1p",
            "all_models": trained_models,
        },
        MODELS_DIR / "spend_regressor.joblib",
    )

    return {
        "features": REG_FEATURES,
        "target": "Log_Future_Spend (evaluated in both log1p and GBP scales)",
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "comparison": results_table,
        "best_model": best_name,
        "best_metrics": best_row,
        "y_test_log_sample": [round(float(v), 4) for v in y_test_log.iloc[:400].tolist()],
        "predictions_sample": predictions_sample,
        "feature_importances": feature_importances,
    }
