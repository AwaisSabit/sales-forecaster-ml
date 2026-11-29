"""Evaluate forecasters on a held-out period, week by week.

The test set is walked one week at a time: each week's forecast is
made from actuals only, then that week's actuals join the history for
the next week. That is the same protocol for models and baselines, so
the numbers are comparable — and no future value ever leaks into a
forecast.
"""

import numpy as np
import pandas as pd

from .baselines import baseline_predictions
from .data import CATEGORIES
from .model import forecast_recursive


def mae(actual, predicted) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def rmse(actual, predicted) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def mape(actual, predicted) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return float(np.mean(np.abs((actual - predicted) / np.maximum(actual, 1))) * 100)


def score(actual, predicted) -> dict:
    return {
        "mae": round(mae(actual, predicted), 2),
        "rmse": round(rmse(actual, predicted), 2),
        "mape": round(mape(actual, predicted), 2),
    }


def week_by_week(train: pd.DataFrame, test: pd.DataFrame, forecast_fn):
    """Forecast a test period week by week from actuals.

    ``forecast_fn(history, dates)`` returns predicted units for the
    given dates. After each week, that week's actuals join the history.
    Returns predictions indexed by date.
    """
    history = train.sort_values("date").reset_index(drop=True)
    test = test.sort_values("date")
    predictions = {}
    dates = list(test["date"])
    for start in range(0, len(dates), 7):
        chunk = dates[start:start + 7]
        values = forecast_fn(history, chunk)
        for date, value in zip(chunk, values):
            predictions[date] = float(value)
        history = pd.concat(
            [history, test[test["date"].isin(chunk)]]).sort_values("date")
    return pd.Series(predictions).sort_index()


def evaluate_bundle(bundle: dict, train: pd.DataFrame,
                    test: pd.DataFrame) -> pd.DataFrame:
    """Forecast the test set with a trained bundle, per category.

    Returns rows of date, category, actual, predicted.
    """
    rows = []
    for category in CATEGORIES:
        sub_train = train[train["category"] == category]
        sub_test = test[test["category"] == category]
        model = bundle["models"][category]
        preds = week_by_week(
            sub_train, sub_test,
            lambda hist, dates: forecast_recursive(
                model, hist, len(dates))["units"].tolist())
        actual = sub_test.set_index("date")["units_sold"]
        for date in preds.index:
            rows.append({
                "date": date,
                "category": category,
                "actual": float(actual.loc[date]),
                "predicted": float(preds.loc[date]),
            })
    return pd.DataFrame(rows).sort_values(["date", "category"])


def evaluate_baseline(train: pd.DataFrame, test: pd.DataFrame,
                      kind: str) -> pd.DataFrame:
    """Forecast the test set with a baseline, per category."""
    rows = []
    for category in CATEGORIES:
        sub_train = train[train["category"] == category]
        sub_test = test[test["category"] == category]
        preds = baseline_predictions(sub_train, sub_test, kind)
        actual = sub_test.set_index("date")["units_sold"]
        for date in preds.index:
            rows.append({
                "date": date,
                "category": category,
                "actual": float(actual.loc[date]),
                "predicted": float(preds.loc[date]),
            })
    return pd.DataFrame(rows).sort_values(["date", "category"])


def summarise(results: pd.DataFrame) -> dict:
    """Overall and per-category MAE, RMSE and MAPE from result rows."""
    overall = score(results["actual"], results["predicted"])
    per_category = {}
    for category, sub in results.groupby("category"):
        per_category[category] = score(sub["actual"], sub["predicted"])
    return {"overall": overall, "per_category": per_category}


def render_evaluation(summary: dict, model_name: str, test_days: int) -> str:
    lines = [
        f"# Evaluation — {model_name}",
        "",
        f"Held-out test set of {test_days} days, walked week by week "
        "(each week's forecast uses actuals only).",
        "",
        "| Metric | Score |",
        "| --- | --- |",
        f"| MAE (units/day) | {summary['overall']['mae']} |",
        f"| RMSE (units/day) | {summary['overall']['rmse']} |",
        f"| MAPE (%) | {summary['overall']['mape']} |",
        "",
        "| Category | MAE | RMSE | MAPE (%) |",
        "| --- | --- | --- | --- |",
    ]
    for category, scores in summary["per_category"].items():
        lines.append(
            f"| {category} | {scores['mae']} | {scores['rmse']} | "
            f"{scores['mape']} |")
    return "\n".join(lines) + "\n"
