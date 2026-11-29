"""Load and validate the Mugazi Kitchen daily sales history."""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "sales.csv"

CATEGORIES = ["pizza", "burgers", "shawarma", "fries", "drinks", "deals"]


def load_sales(path=DATA_PATH) -> pd.DataFrame:
    """Load sales.csv with dates parsed and rows sorted by date."""
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values(["date", "category"]).reset_index(drop=True)
    return df
