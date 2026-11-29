"""Prediction intervals: forecast ± 1.28 x residual standard deviation.

For a roughly normal error, ±1.28 standard deviations covers about
80% of outcomes — an honest 80% interval, not a guarantee. The
residual standard deviation comes from the training errors of the
model that made the forecast.
"""

import pandas as pd

Z_80 = 1.28


def add_intervals(forecast: pd.DataFrame, residual_std: float,
                  z: float = Z_80) -> pd.DataFrame:
    """Add ``low`` and ``high`` interval columns to a forecast frame.

    ``forecast`` needs a ``units`` column. The lower bound is floored
    at zero — a shop cannot sell negative food.
    """
    out = forecast.copy()
    width = z * residual_std
    out["low"] = (out["units"] - width).clip(lower=0).round(1)
    out["high"] = (out["units"] + width).round(1)
    return out


def interval_coverage(actual, low, high) -> float:
    """Fraction of actual values that fell inside their interval."""
    actual = pd.Series(actual)
    low = pd.Series(low)
    high = pd.Series(high)
    return float(((actual >= low) & (actual <= high)).mean())
