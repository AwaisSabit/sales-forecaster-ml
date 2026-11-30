"""Batch forecasts: one category or all of them, saved as CSV and JSON.

The batch command is for planning — run it once a week, take the CSV
to the kitchen or the JSON to another tool. The files carry the same
point forecast and 80% interval the predict command prints.
"""

import json
from pathlib import Path

import pandas as pd

from .data import CATEGORIES
from .predict import forecast_with_intervals

DEFAULT_OUT_DIR = Path("forecasts")


def batch_forecast(bundle: dict, days: int = 7, category: str | None = None,
                   promotion: bool = False) -> pd.DataFrame:
    """Forecast ``days`` ahead for one category, or all of them.

    ``category`` is one of the six categories, or None for all.
    Returns rows of date, category, units, low, high. Forecasting all
    categories also appends one "total" row per day.
    """
    if category is not None and category not in CATEGORIES:
        raise ValueError(f"Unknown category: {category}")
    forecast = forecast_with_intervals(
        bundle, days=days, promotion=promotion,
        totals=category is None)
    if category is not None:
        forecast = forecast[forecast["category"] == category]
    return forecast.reset_index(drop=True)


def write_batch_outputs(forecast: pd.DataFrame,
                        out_dir: str | Path = DEFAULT_OUT_DIR):
    """Write a forecast frame to forecast.csv and forecast.json.

    Returns (csv_path, json_path). Dates are written as ISO strings so
    the JSON loads cleanly anywhere.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "forecast.csv"
    json_path = out_dir / "forecast.json"
    frame = forecast.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    frame.to_csv(csv_path, index=False)
    records = frame.to_dict(orient="records")
    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return csv_path, json_path
