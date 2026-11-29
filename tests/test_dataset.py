"""Tests for the generated sales dataset."""

from datetime import date, timedelta

import pandas as pd
import pytest

from saleforecast.data import load_sales

CATEGORIES = {"pizza", "burgers", "shawarma", "fries", "drinks", "deals"}
PRICES = {"pizza": 850, "burgers": 450, "shawarma": 350,
          "fries": 250, "drinks": 150, "deals": 1200}


@pytest.fixture(scope="module")
def df():
    return load_sales()


def test_row_count_and_columns(df):
    assert len(df) == 730 * 6
    assert set(df.columns) == {
        "date", "category", "units_sold", "revenue_pkr",
        "is_weekend", "is_promotion", "season", "temperature_c",
    }


def test_dates_complete_no_gaps(df):
    dates = sorted(df["date"].unique())
    assert len(dates) == 730
    expected = pd.date_range(dates[0], dates[-1], freq="D")
    assert list(pd.to_datetime(dates)) == list(expected)


def test_every_category_every_day(df):
    counts = df.groupby("date")["category"].nunique()
    assert (counts == 6).all()


def test_units_and_revenue_sane(df):
    assert (df["units_sold"] > 0).all()
    assert (df["revenue_pkr"] > 0).all()
    for category, price in PRICES.items():
        sub = df[df["category"] == category]
        ratio = sub["revenue_pkr"] / (sub["units_sold"] * price)
        assert ratio.between(0.9, 1.1).all(), category


def test_weekend_flag_matches_friday_to_sunday(df):
    fridays = df[df["date"].dt.weekday == 4]
    assert (fridays["is_weekend"] == 1).all()
    mondays = df[df["date"].dt.weekday == 0]
    assert (mondays["is_weekend"] == 0).all()


def test_fridays_busier_than_mondays(df):
    daily = df.groupby("date")["units_sold"].sum()
    friday_mean = daily[daily.index.weekday == 4].mean()
    monday_mean = daily[daily.index.weekday == 0].mean()
    assert friday_mean > monday_mean * 1.2


def test_promotions_exist_and_lift_sales(df):
    assert df["is_promotion"].sum() > 0
    promo_days = set(df.loc[df["is_promotion"] == 1, "date"])
    assert 30 < len(promo_days) < 120
    daily = df.groupby("date")["units_sold"].sum()
    promo_mean = daily[daily.index.isin(promo_days)].mean()
    plain_mean = daily[~daily.index.isin(promo_days)].mean()
    assert promo_mean > plain_mean


def test_eid_spike_above_normal(df):
    daily = df.groupby("date")["units_sold"].sum()
    eid = daily.loc["2025-03-30"]
    neighbours = daily.loc["2025-03-10":"2025-03-20"].mean()
    assert eid > neighbours * 1.2


def test_upward_trend_over_two_years(df):
    daily = df.groupby("date")["units_sold"].sum()
    first_month = daily.iloc[:30].mean()
    last_month = daily.iloc[-30:].mean()
    assert last_month > first_month * 1.1
