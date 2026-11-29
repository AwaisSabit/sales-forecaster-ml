"""Trainable forecasters: one model per category, recursive forecasting.

A model predicts one day ahead from lag and calendar features. To
forecast several days ahead, each prediction is fed back into the
history as if it were real — recursive multi-step forecasting.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from .data import CATEGORIES
from .features import FEATURE_COLUMNS, make_features, season_for_month

MODEL_KINDS = ["linear", "random_forest", "gradient_boosting"]

MODEL_PATH = "models/saleforecast.joblib"


def make_model(kind: str):
    if kind == "linear":
        return LinearRegression()
    if kind == "random_forest":
        return RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1)
    if kind == "gradient_boosting":
        return HistGradientBoostingRegressor(random_state=42)
    raise ValueError(f"Unknown model kind: {kind}")


def train_category_model(df: pd.DataFrame, kind: str):
    """Train one model on one category's daily rows. Returns (model, resid_std)."""
    X, y, _ = make_features(df)
    model = make_model(kind)
    model.fit(X, y)
    residuals = y - model.predict(X)
    return model, float(residuals.std())


def train_all_categories(df: pd.DataFrame, kind: str) -> dict:
    """Train one model per category. Returns the saved-model bundle."""
    models, resid_std, history = {}, {}, {}
    for category in CATEGORIES:
        sub = df[df["category"] == category].sort_values("date")
        model, std = train_category_model(sub, kind)
        models[category] = model
        resid_std[category] = std
        history[category] = sub.tail(60).reset_index(drop=True)
    return {
        "kind": kind,
        "models": models,
        "residual_std": resid_std,
        "feature_columns": FEATURE_COLUMNS,
        "last_date": df["date"].max(),
        "history": history,
    }


def save_bundle(bundle: dict, path: str = MODEL_PATH) -> None:
    joblib.dump(bundle, path)


def load_bundle(path: str = MODEL_PATH) -> dict:
    return joblib.load(path)


def forecast_recursive(model, history: pd.DataFrame, days: int,
                       promotion: bool = False) -> pd.DataFrame:
    """Forecast ``days`` ahead from one category's history, recursively.

    Future calendar values come from the date itself; temperature is the
    historical mean for that month; a promotion week sets is_promotion
    on every forecast day. Returns a frame with date and predicted units.
    """
    if len(history) < 29:
        raise ValueError("Need at least 29 days of history to forecast")
    if days < 1:
        raise ValueError("Forecast horizon must be at least 1 day")
    work = history.sort_values("date").copy()
    month_temp = work.groupby(work["date"].dt.month)["temperature_c"].mean()
    last_date = work["date"].max()
    rows = []
    for i in range(1, days + 1):
        date = last_date + pd.Timedelta(days=i)
        row = {
            "date": date,
            "units_sold": np.nan,
            "is_weekend": 1 if date.weekday() in (4, 5, 6) else 0,
            "is_promotion": 1 if promotion else 0,
            "temperature_c": float(month_temp.get(date.month, work["temperature_c"].mean())),
            "season": season_for_month(date.month),
        }
        work = pd.concat([work, pd.DataFrame([row])], ignore_index=True)
        X, _, _ = make_features(work)
        prediction = float(model.predict(X.tail(1))[0])
        work.loc[work.index[-1], "units_sold"] = max(0.0, prediction)
        rows.append({"date": date, "units": max(0.0, prediction)})
    return pd.DataFrame(rows)


def forecast_all_categories(bundle: dict, days: int = 7,
                            promotion: bool = False) -> dict:
    """Forecast every category. Returns {category: forecast DataFrame}."""
    out = {}
    for category, model in bundle["models"].items():
        out[category] = forecast_recursive(
            model, bundle["history"][category], days, promotion=promotion)
    return out
