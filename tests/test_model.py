"""Tests for the Linear Regression forecaster."""

import pandas as pd
import pytest

from saleforecast.data import load_sales
from saleforecast.model import (
    forecast_all_categories,
    forecast_recursive,
    load_bundle,
    save_bundle,
    train_all_categories,
    train_category_model,
)


@pytest.fixture(scope="module")
def df():
    return load_sales()


@pytest.fixture(scope="module")
def bundle(df):
    return train_all_categories(df, "linear")


@pytest.fixture(scope="module")
def pizza(df):
    return df[df["category"] == "pizza"].reset_index(drop=True)


def test_bundle_has_all_categories(bundle):
    assert set(bundle["models"]) == {
        "pizza", "burgers", "shawarma", "fries", "drinks", "deals"}
    assert set(bundle["residual_std"]) == set(bundle["models"])
    assert bundle["kind"] == "linear"


def test_forecast_length_and_positivity(bundle):
    forecasts = forecast_all_categories(bundle, days=7)
    for category, frame in forecasts.items():
        assert len(frame) == 7
        assert (frame["units"] >= 0).all()
        assert frame["units"].notna().all()


def test_forecast_dates_follow_history(bundle):
    forecasts = forecast_all_categories(bundle, days=7)
    first = forecasts["pizza"]["date"].iloc[0]
    assert first == bundle["last_date"] + pd.Timedelta(days=1)


def test_friday_is_the_peak_forecast_day(bundle):
    frame = forecast_all_categories(bundle, days=7)["pizza"]
    friday = frame[frame["date"].dt.weekday == 4]["units"].iloc[0]
    monday = frame[frame["date"].dt.weekday == 0]["units"].iloc[0]
    assert friday > monday


def test_save_and_load_round_trip(bundle, tmp_path):
    path = str(tmp_path / "model.joblib")
    save_bundle(bundle, path)
    loaded = load_bundle(path)
    before = forecast_all_categories(bundle, days=7)["pizza"]["units"]
    after = forecast_all_categories(loaded, days=7)["pizza"]["units"]
    pd.testing.assert_series_equal(before, after)


def test_promotion_week_forecasts_higher(bundle):
    plain = forecast_all_categories(bundle, days=7)["pizza"]["units"].mean()
    promo = forecast_all_categories(
        bundle, days=7, promotion=True)["pizza"]["units"].mean()
    assert promo > plain


def test_forecast_needs_enough_history(pizza):
    model, _ = train_category_model(pizza, "linear")
    with pytest.raises(ValueError, match="at least 29 days"):
        forecast_recursive(model, pizza.head(10), days=7)
