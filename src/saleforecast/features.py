"""Lag, rolling and calendar features for one category's daily sales.

The target is tomorrow's units, so every feature is built only from the
past — a feature that peeked at today would leak the answer.
"""

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "lag_1", "lag_7", "lag_14",
    "roll_mean_7", "roll_mean_28",
    "dow_sin", "dow_cos", "month_sin", "month_cos",
    "is_weekend", "is_promotion", "temperature_c", "trend",
]


def season_for_month(month: int) -> str:
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4):
        return "spring"
    if month in (5, 6):
        return "summer"
    if month in (7, 8):
        return "monsoon"
    return "autumn"


def make_features(df: pd.DataFrame):
    """Build features and target for one category's daily sales.

    ``df`` needs date, units_sold, is_weekend, is_promotion and
    temperature_c, sorted by date. Returns (X, y, dates): X holds the
    feature columns, y holds units_sold, dates holds the date of each
    row. The first 28 days are dropped — they have no 14-day lag or
    28-day rolling mean yet.
    """
    df = df.sort_values("date").copy()
    df["lag_1"] = df["units_sold"].shift(1)
    df["lag_7"] = df["units_sold"].shift(7)
    df["lag_14"] = df["units_sold"].shift(14)
    df["roll_mean_7"] = df["units_sold"].shift(1).rolling(7).mean()
    df["roll_mean_28"] = df["units_sold"].shift(1).rolling(28).mean()
    df["dow_sin"] = np.sin(2 * np.pi * df["date"].dt.weekday / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["date"].dt.weekday / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["date"].dt.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["date"].dt.month / 12)
    df["trend"] = np.arange(len(df), dtype=float)
    df = df.dropna(subset=FEATURE_COLUMNS)
    X = df[FEATURE_COLUMNS].copy()
    y = df["units_sold"].astype(float).copy()
    return X, y, df["date"].reset_index(drop=True)
