"""Honest baselines every forecaster must beat.

- naive: tomorrow sells what today sold.
- seasonal naive: tomorrow sells what the same weekday sold last week.

Both are computed week by week from actuals only — the same protocol
the real models are judged by — so the comparison is fair.
"""

import pandas as pd


def naive_forecast(history: pd.Series, days: int) -> list:
    """Repeat the last observed value for ``days`` days."""
    if history.empty:
        raise ValueError("No history to forecast from")
    return [float(history.iloc[-1])] * days


def seasonal_naive_forecast(history: pd.Series, days: int) -> list:
    """Forecast each day from the same weekday one week earlier."""
    if len(history) < 7:
        raise ValueError("Seasonal naive needs at least 7 days of history")
    out = []
    extended = list(history)
    for _ in range(days):
        out.append(float(extended[-7]))
        extended.append(float(extended[-7]))
    return out


def baseline_predictions(train: pd.DataFrame, test: pd.DataFrame,
                         kind: str) -> pd.Series:
    """Forecast the test period week by week, feeding in actuals.

    ``train`` and ``test`` are one category's daily rows (date,
    units_sold). Each 7-day chunk of the test set is forecast from all
    actuals up to the day before it, then the actuals of that chunk join
    the history for the next chunk. Returns predictions indexed by date.
    """
    if kind not in ("naive", "seasonal_naive"):
        raise ValueError(f"Unknown baseline: {kind}")
    history = train.set_index("date")["units_sold"].sort_index()
    test = test.sort_values("date")
    predictions = {}
    dates = list(test["date"])
    for start in range(0, len(dates), 7):
        chunk = dates[start:start + 7]
        if kind == "naive":
            values = naive_forecast(history, len(chunk))
        else:
            values = seasonal_naive_forecast(history, len(chunk))
        for date, value in zip(chunk, values):
            predictions[date] = value
        chunk_actuals = test[test["date"].isin(chunk)].set_index("date")["units_sold"]
        history = pd.concat([history, chunk_actuals]).sort_index()
    return pd.Series(predictions).sort_index()
