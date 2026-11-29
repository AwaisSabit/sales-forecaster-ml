"""Load and validate the Mugazi Kitchen daily sales history."""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "sales.csv"

CATEGORIES = ["pizza", "burgers", "shawarma", "fries", "drinks", "deals"]

REQUIRED_COLUMNS = {
    "date", "category", "units_sold", "revenue_pkr",
    "is_weekend", "is_promotion", "season", "temperature_c",
}


def load_sales(path=DATA_PATH) -> pd.DataFrame:
    """Load sales.csv with dates parsed and rows sorted by date."""
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values(["date", "category"]).reset_index(drop=True)
    return df


def validate_sales(df: pd.DataFrame) -> None:
    """Check a sales frame is complete and sane; raise ValueError if not.

    Checks: required columns, no missing values, no negative units or
    revenue, only known categories, and every category present on every
    date (no gaps in the daily history).
    """
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.isna().any().any():
        raise ValueError("Sales data has missing values")
    if (df["units_sold"] < 0).any() or (df["revenue_pkr"] < 0).any():
        raise ValueError("Sales data has negative units or revenue")
    unknown = set(df["category"].unique()) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"Unknown categories: {sorted(unknown)}")
    dates = sorted(df["date"].unique())
    expected = pd.date_range(dates[0], dates[-1], freq="D")
    if len(dates) != len(expected):
        raise ValueError("Sales history has missing dates")
    per_day = df.groupby("date")["category"].nunique()
    if (per_day != len(CATEGORIES)).any():
        raise ValueError("Some dates are missing a category")


def time_split(df: pd.DataFrame, test_days: int = 56):
    """Split by time: the last ``test_days`` days are the test set.

    A random split would leak the future into the past — next week's
    sales are predicted from last week's, so the test set must come
    strictly after the training set.
    """
    df = df.sort_values("date")
    cutoff = df["date"].max() - pd.Timedelta(days=test_days - 1)
    train = df[df["date"] < cutoff].copy()
    test = df[df["date"] >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError("Not enough history for a time-based split")
    return train, test
