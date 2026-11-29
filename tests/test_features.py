"""Tests for lag, rolling and calendar features."""

import numpy as np
import pandas as pd
import pytest

from saleforecast.data import load_sales
from saleforecast.features import FEATURE_COLUMNS, make_features


@pytest.fixture(scope="module")
def pizza():
    df = load_sales()
    return df[df["category"] == "pizza"].reset_index(drop=True)


def test_feature_columns_present(pizza):
    X, y, dates = make_features(pizza)
    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == len(y) == len(dates)


def test_first_28_days_dropped(pizza):
    X, _, dates = make_features(pizza)
    assert dates.iloc[0] == pizza["date"].iloc[28]
    assert len(X) == len(pizza) - 28


def test_lag_1_is_yesterday(pizza):
    X, _, dates = make_features(pizza)
    row = X.iloc[0]
    assert row["lag_1"] == pizza["units_sold"].iloc[27]
    assert row["lag_7"] == pizza["units_sold"].iloc[21]
    assert row["lag_14"] == pizza["units_sold"].iloc[14]


def test_rolling_means_are_past_only(pizza):
    X, _, _ = make_features(pizza)
    expected_7 = pizza["units_sold"].iloc[21:28].mean()
    assert X["roll_mean_7"].iloc[0] == pytest.approx(expected_7)
    expected_28 = pizza["units_sold"].iloc[0:28].mean()
    assert X["roll_mean_28"].iloc[0] == pytest.approx(expected_28)


def test_day_of_week_encoding(pizza):
    X, _, dates = make_features(pizza)
    friday = dates[dates.dt.weekday == 4].iloc[0]
    i = dates[dates == friday].index[0]
    assert X["dow_sin"].iloc[i] == pytest.approx(np.sin(2 * np.pi * 4 / 7))
    assert X["dow_cos"].iloc[i] == pytest.approx(np.cos(2 * np.pi * 4 / 7))


def test_trend_counts_up_by_one(pizza):
    X, _, _ = make_features(pizza)
    assert (X["trend"].diff().dropna() == 1).all()


def test_promotion_flag_passes_through(pizza):
    X, _, dates = make_features(pizza)
    promo_dates = set(pizza.loc[pizza["is_promotion"] == 1, "date"])
    for i, d in enumerate(dates):
        if d in promo_dates:
            assert X["is_promotion"].iloc[i] == 1
            return
    pytest.fail("no promotion day in the feature rows")


def test_no_missing_values_in_features(pizza):
    X, _, _ = make_features(pizza)
    assert not X.isna().any().any()


def test_short_series_still_works():
    dates = pd.date_range("2026-01-01", periods=40, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "units_sold": range(40, 80),
        "is_weekend": [1 if d.weekday() >= 4 else 0 for d in dates],
        "is_promotion": [0] * 40,
        "temperature_c": [20.0] * 40,
        "season": ["winter"] * 40,
    })
    X, y, _ = make_features(df)
    assert len(X) == 12  # 40 days minus the first 28
