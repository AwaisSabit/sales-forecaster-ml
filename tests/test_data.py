"""Tests for time-series loading, validation and the time-based split."""

import pandas as pd
import pytest

from saleforecast.data import load_sales, time_split, validate_sales


@pytest.fixture(scope="module")
def df():
    return load_sales()


def test_validation_passes_on_real_data(df):
    validate_sales(df)  # must not raise


def test_validation_rejects_missing_column(df):
    with pytest.raises(ValueError, match="Missing columns"):
        validate_sales(df.drop(columns=["units_sold"]))


def test_validation_rejects_negative_units(df):
    bad = df.copy()
    bad.loc[0, "units_sold"] = -5
    with pytest.raises(ValueError, match="negative"):
        validate_sales(bad)


def test_validation_rejects_unknown_category(df):
    bad = df.copy()
    bad.loc[0, "category"] = "sushi"
    with pytest.raises(ValueError, match="Unknown categories"):
        validate_sales(bad)


def test_validation_rejects_missing_date(df):
    middle = df["date"].iloc[len(df) // 2]
    bad = df[df["date"] != middle].copy()
    with pytest.raises(ValueError, match="missing dates"):
        validate_sales(bad)


def test_time_split_is_by_time(df):
    train, test = time_split(df, test_days=56)
    assert test["date"].min() > train["date"].max()
    assert len(test["date"].unique()) == 56
    assert len(train) + len(test) == len(df)


def test_time_split_test_is_the_latest_days(df):
    _, test = time_split(df, test_days=56)
    assert test["date"].max() == df["date"].max()


def test_time_split_needs_enough_history(df):
    with pytest.raises(ValueError, match="Not enough history"):
        time_split(df.head(10), test_days=56)
