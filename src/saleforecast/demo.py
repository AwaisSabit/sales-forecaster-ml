"""The demo forecast: one friendly table, no setup needed.

The demo uses the saved model when one exists, and otherwise trains a
quick linear model on the built-in history so the command always works
straight after install. It shows the next 7 days, the expected weekly
total, the busiest day and the week's top category.
"""

import pandas as pd

from .model import train_all_categories
from .predict import forecast_with_intervals, render_forecast_table


def build_demo_forecast(df: pd.DataFrame, bundle=None, days: int = 7,
                        promotion: bool = False):
    """Forecast the next ``days`` days for the demo.

    Returns (forecast, model_name): the forecast frame and the name of
    the model that made it. Trains a linear model when no bundle is
    given.
    """
    if bundle is None:
        bundle = train_all_categories(df, "linear")
    forecast = forecast_with_intervals(
        bundle, days=days, totals=True, promotion=promotion)
    return forecast, bundle["kind"]


def demo_highlights(forecast: pd.DataFrame) -> dict:
    """Busiest day and top category of a forecast frame.

    "total" rows are ignored — they are sums of the category rows,
    not sales of their own.
    """
    categories = forecast[forecast["category"] != "total"]
    daily = categories.groupby("date")["units"].sum()
    by_category = categories.groupby("category")["units"].sum()
    return {
        "busiest_day": daily.idxmax(),
        "busiest_day_units": float(daily.max()),
        "top_category": by_category.idxmax(),
        "top_category_units": float(by_category.max()),
        "total_units": float(categories["units"].sum()),
    }


def render_demo(forecast: pd.DataFrame, model_name: str,
                days: int = 7) -> str:
    highlights = demo_highlights(forecast)
    lines = [
        f"Demo forecast — the next {days} days at Mugazi Kitchen "
        f"({model_name} model).",
        "",
        render_forecast_table(forecast),
        "",
        f"Expected total: {highlights['total_units']:.0f} units.",
        f"Busiest day: {pd.Timestamp(highlights['busiest_day']).date()} "
        f"({highlights['busiest_day_units']:.0f} units).",
        f"Top category: {highlights['top_category']} "
        f"({highlights['top_category_units']:.0f} units for the week).",
    ]
    return "\n".join(lines)
