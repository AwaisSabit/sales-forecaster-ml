"""Forecast the next few days from a trained bundle.

Each category gets its own model and its own 80% prediction interval
from that model's residual spread. The result is one row per day per
category — the same shape the batch command and the demo reuse.
"""

import pandas as pd

from .intervals import add_intervals
from .model import forecast_all_categories


def promotion_uplift(plain: pd.DataFrame, promo: pd.DataFrame) -> dict:
    """How much a promotion week adds over a plain forecast.

    Both frames cover the same days and categories. "total" rows are
    ignored so the uplift is not counted twice. Returns the added
    units and the percentage rise.
    """
    plain_total = plain[plain["category"] != "total"]["units"].sum()
    promo_total = promo[promo["category"] != "total"]["units"].sum()
    added = float(promo_total - plain_total)
    return {
        "units": added,
        "percent": float(added / plain_total * 100) if plain_total else 0.0,
    }


def add_daily_totals(forecast: pd.DataFrame) -> pd.DataFrame:
    """Append one "total" row per day: the sum across categories.

    The total's interval is the sum of the category interval bounds.
    That treats category errors as moving together, so the total
    interval is a conservative (wide) bound, not a statistically
    exact joint interval — the README says so.
    """
    totals = forecast.groupby("date", as_index=False).agg(
        units=("units", "sum"),
        low=("low", "sum"),
        high=("high", "sum"),
    )
    totals["category"] = "total"
    out = pd.concat([forecast, totals], ignore_index=True)
    return out.sort_values(["date", "category"]).reset_index(drop=True)


def forecast_with_intervals(bundle: dict, days: int = 7,
                            promotion: bool = False,
                            totals: bool = False) -> pd.DataFrame:
    """Forecast ``days`` ahead for every category, with intervals.

    Returns rows of date, category, units, low, high. Units are the
    point forecast; low/high are the 80% interval bounds. With
    ``totals=True`` a "total" row is appended for each day.
    """
    if days < 1:
        raise ValueError("Forecast horizon must be at least 1 day")
    frames = []
    forecasts = forecast_all_categories(bundle, days, promotion=promotion)
    for category, frame in forecasts.items():
        with_intervals = add_intervals(
            frame, bundle["residual_std"][category])
        with_intervals["category"] = category
        frames.append(with_intervals)
    out = pd.concat(frames, ignore_index=True)
    out = out[["date", "category", "units", "low", "high"]].sort_values(
        ["date", "category"]).reset_index(drop=True)
    if totals:
        out = add_daily_totals(out)
    return out


def render_forecast_table(forecast: pd.DataFrame) -> str:
    """Render a forecast frame as a readable plain-text table."""
    lines = [
        "Date       | Category | Units | 80% interval",
        "-----------+----------+-------+--------------",
    ]
    for row in forecast.itertuples(index=False):
        date = pd.Timestamp(row.date).strftime("%Y-%m-%d")
        label = "TOTAL" if row.category == "total" else row.category
        lines.append(
            f"{date} | {label:<8} | {row.units:5.1f} | "
            f"{row.low:.1f} - {row.high:.1f}")
    return "\n".join(lines)
