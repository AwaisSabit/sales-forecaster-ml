"""Tests for the naive and seasonal naive baselines."""

import pandas as pd
import pytest

from saleforecast.baselines import (
    baseline_predictions,
    naive_forecast,
    seasonal_naive_forecast,
)
from saleforecast.data import load_sales, time_split


@pytest.fixture(scope="module")
def pizza():
    df = load_sales()
    return df[df["category"] == "pizza"].reset_index(drop=True)


def test_naive_repeats_last_value():
    history = pd.Series([10, 12, 15, 14])
    assert naive_forecast(history, 3) == [14.0, 14.0, 14.0]


def test_naive_needs_history():
    with pytest.raises(ValueError, match="No history"):
        naive_forecast(pd.Series([], dtype=float), 3)


def test_seasonal_naive_uses_last_week():
    history = pd.Series([10, 11, 12, 13, 14, 15, 16, 17])
    # 8 values: the next day repeats the value from 7 days earlier (11),
    # then 12, and so on.
    assert seasonal_naive_forecast(history, 3) == [11.0, 12.0, 13.0]


def test_seasonal_naive_needs_a_week():
    with pytest.raises(ValueError, match="at least 7 days"):
        seasonal_naive_forecast(pd.Series([1, 2, 3]), 2)


def test_baseline_predictions_cover_the_test_set(pizza):
    train, test = time_split(pizza, test_days=56)
    preds = baseline_predictions(train, test, "seasonal_naive")
    assert len(preds) == 56
    assert list(preds.index) == list(sorted(test["date"].unique()))


def test_seasonal_naive_beats_naive_on_weekly_data(pizza):
    train, test = time_split(pizza, test_days=56)
    actual = test.set_index("date")["units_sold"].sort_index()
    naive = baseline_predictions(train, test, "naive")
    seasonal = baseline_predictions(train, test, "seasonal_naive")
    naive_mae = (actual - naive).abs().mean()
    seasonal_mae = (actual - seasonal).abs().mean()
    assert seasonal_mae < naive_mae


def test_unknown_baseline_rejected(pizza):
    train, test = time_split(pizza, test_days=14)
    with pytest.raises(ValueError, match="Unknown baseline"):
        baseline_predictions(train, test, "magic")
