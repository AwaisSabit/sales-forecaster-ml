"""Forecast the next few days from a trained bundle.

Each category gets its own model and its own 80% prediction interval
from that model's residual spread. The result is one row per day per
category — the same shape the batch command and the demo reuse.
"""

import pandas as pd

from .intervals import add_intervals
from .model import forecast_all_categories


def forecast_with_intervals(bundle: dict, days: int = 7,
                            promotion: bool = False) -> pd.DataFrame:
    """Forecast ``days`` ahead for every category, with intervals.

    Returns rows of date, category, units, low, high. Units are the
    point forecast; low/high are the 80% interval bounds.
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
    return out[["date", "category", "units", "low", "high"]].sort_values(
        ["date", "category"]).reset_index(drop=True)


def render_forecast_table(forecast: pd.DataFrame) -> str:
    """Render a forecast frame as a readable plain-text table."""
    lines = [
        "Date       | Category | Units | 80% interval",
        "-----------+----------+-------+--------------",
    ]
    for row in forecast.itertuples(index=False):
        date = pd.Timestamp(row.date).strftime("%Y-%m-%d")
        lines.append(
            f"{date} | {row.category:<8} | {row.units:5.1f} | "
            f"{row.low:.1f} - {row.high:.1f}")
    return "\n".join(lines)
