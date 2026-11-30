"""Walk-forward backtest: retrain every week, forecast one week ahead.

The last 12 weeks are replayed as if they had not happened yet. Each
week the model is retrained on everything before that week, forecasts
the week, and is scored against what actually happened. The average
across weeks is the honest out-of-sample error — no future value is
ever used to forecast its own week.
"""

import pandas as pd

from .evaluate import evaluate_baseline, evaluate_bundle, summarise
from .model import train_all_categories

BACKTEST_KINDS = [
    "linear", "random_forest", "gradient_boosting",
    "naive", "seasonal_naive",
]


def walk_forward_backtest(df: pd.DataFrame, kind: str, weeks: int = 12,
                          horizon: int = 7):
    """Backtest ``kind`` over the last ``weeks`` weeks.

    ``kind`` is a model ("linear", "random_forest",
    "gradient_boosting") or a baseline ("naive", "seasonal_naive").
    Returns (weekly, overall): weekly has one row per week with its
    MAE, RMSE and MAPE; overall is the mean of the weekly scores.
    """
    if weeks < 1:
        raise ValueError("Backtest needs at least 1 week")
    if horizon < 1:
        raise ValueError("Backtest horizon must be at least 1 day")
    df = df.sort_values("date")
    last_date = df["date"].max()
    rows = []
    for w in range(weeks):
        week_end = last_date - pd.Timedelta(days=(weeks - 1 - w) * horizon)
        week_start = week_end - pd.Timedelta(days=horizon - 1)
        train = df[df["date"] < week_start]
        test = df[(df["date"] >= week_start) & (df["date"] <= week_end)]
        if test.empty or train.empty:
            raise ValueError("Not enough history for this backtest")
        if kind in ("naive", "seasonal_naive"):
            results = evaluate_baseline(train, test, kind)
        else:
            bundle = train_all_categories(train, kind)
            results = evaluate_bundle(bundle, train, test)
        summary = summarise(results)["overall"]
        rows.append({"week_start": week_start, **summary})
    weekly = pd.DataFrame(rows)
    overall = {
        "mae": round(float(weekly["mae"].mean()), 2),
        "rmse": round(float(weekly["rmse"].mean()), 2),
        "mape": round(float(weekly["mape"].mean()), 2),
    }
    return weekly, overall


def render_backtest(weekly: pd.DataFrame, overall: dict, kind: str,
                    weeks: int) -> str:
    lines = [
        f"# Backtest — {kind}",
        "",
        f"Walk-forward over the last {weeks} weeks: retrained each week, "
        "one week forecast ahead.",
        "",
        "| Week starting | MAE | RMSE | MAPE (%) |",
        "| --- | --- | --- | --- |",
    ]
    for row in weekly.itertuples(index=False):
        start = pd.Timestamp(row.week_start).strftime("%Y-%m-%d")
        lines.append(f"| {start} | {row.mae} | {row.rmse} | {row.mape} |")
    lines += [
        "",
        f"Average error: MAE {overall['mae']} units/day, "
        f"RMSE {overall['rmse']}, MAPE {overall['mape']}%.",
    ]
    return "\n".join(lines) + "\n"
