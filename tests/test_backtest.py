"""Tests for the walk-forward backtest engine."""

import pandas as pd
import pytest

from saleforecast.backtest import render_backtest, walk_forward_backtest
from saleforecast.data import load_sales


@pytest.fixture(scope="module")
def df():
    return load_sales()


def test_backtest_returns_one_row_per_week(df):
    weekly, overall = walk_forward_backtest(df, "linear", weeks=3)
    assert len(weekly) == 3
    assert set(weekly.columns) == {"week_start", "mae", "rmse", "mape"}
    assert (weekly["mae"] > 0).all()
    assert weekly["week_start"].is_monotonic_increasing


def test_backtest_weeks_are_the_latest_weeks(df):
    weekly, _ = walk_forward_backtest(df, "linear", weeks=2)
    last = df["date"].max()
    assert weekly["week_start"].iloc[-1] == last - pd.Timedelta(days=6)


def test_overall_is_the_mean_of_weekly_scores(df):
    weekly, overall = walk_forward_backtest(df, "linear", weeks=3)
    assert overall["mae"] == pytest.approx(weekly["mae"].mean(), abs=0.01)
    assert overall["rmse"] == pytest.approx(weekly["rmse"].mean(), abs=0.01)
    assert overall["mape"] == pytest.approx(weekly["mape"].mean(), abs=0.01)


def test_backtest_works_for_baselines_too(df):
    weekly, overall = walk_forward_backtest(df, "seasonal_naive", weeks=2)
    assert len(weekly) == 2
    assert overall["mae"] > 0


def test_linear_backtest_beats_seasonal_naive(df):
    _, linear = walk_forward_backtest(df, "linear", weeks=3)
    _, seasonal = walk_forward_backtest(df, "seasonal_naive", weeks=3)
    assert linear["mae"] < seasonal["mae"]


def test_backtest_rejects_bad_inputs(df):
    with pytest.raises(ValueError):
        walk_forward_backtest(df, "linear", weeks=0)
    with pytest.raises(ValueError):
        walk_forward_backtest(df, "linear", weeks=2, horizon=0)
    with pytest.raises(ValueError):
        walk_forward_backtest(df, "magic", weeks=2)


def test_render_backtest_names_the_method_and_average(df):
    weekly, overall = walk_forward_backtest(df, "linear", weeks=2)
    text = render_backtest(weekly, overall, "linear", weeks=2)
    assert "# Backtest — linear" in text
    assert "Average error:" in text
    assert str(overall["mae"]) in text
