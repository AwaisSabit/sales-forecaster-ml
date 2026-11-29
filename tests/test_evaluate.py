"""Tests for evaluation metrics and the week-by-week protocol."""

import pandas as pd
import pytest

from saleforecast.data import CATEGORIES, load_sales, time_split
from saleforecast.evaluate import (
    evaluate_baseline,
    evaluate_bundle,
    mae,
    mape,
    rmse,
    score,
    summarise,
)
from saleforecast.model import train_all_categories


def test_mae_rmse_mape_on_known_values():
    actual = [10, 20, 30]
    predicted = [12, 18, 33]
    assert mae(actual, predicted) == pytest.approx(7 / 3)
    assert rmse(actual, predicted) == pytest.approx((17 / 3) ** 0.5)
    assert mape(actual, predicted) == pytest.approx((0.2 + 0.1 + 0.1) / 3 * 100)


def test_score_returns_all_three_metrics():
    result = score([10, 20], [11, 19])
    assert set(result) == {"mae", "rmse", "mape"}


@pytest.fixture(scope="module")
def train_test():
    df = load_sales()
    return time_split(df, test_days=56)


@pytest.fixture(scope="module")
def linear_results(train_test):
    train, test = train_test
    bundle = train_all_categories(train, "linear")
    return evaluate_bundle(bundle, train, test)


def test_evaluation_covers_every_test_day(linear_results):
    assert len(linear_results) == 56 * 6
    assert set(linear_results.columns) == {
        "date", "category", "actual", "predicted"}
    assert linear_results["predicted"].notna().all()


def test_summary_has_every_category(linear_results):
    summary = summarise(linear_results)
    assert set(summary["per_category"]) == set(CATEGORIES)
    assert set(summary["overall"]) == {"mae", "rmse", "mape"}


def test_linear_beats_seasonal_naive(train_test):
    train, test = train_test
    bundle = train_all_categories(train, "linear")
    linear = summarise(evaluate_bundle(bundle, train, test))
    seasonal = summarise(evaluate_baseline(train, test, "seasonal_naive"))
    assert linear["overall"]["mae"] < seasonal["overall"]["mae"]


def test_seasonal_naive_beats_naive(train_test):
    train, test = train_test
    naive = summarise(evaluate_baseline(train, test, "naive"))
    seasonal = summarise(evaluate_baseline(train, test, "seasonal_naive"))
    assert seasonal["overall"]["mae"] < naive["overall"]["mae"]


def test_weakest_category_is_reported(linear_results):
    summary = summarise(linear_results)
    worst = max(summary["per_category"].items(),
                key=lambda item: item[1]["mae"])
    assert worst[0] in CATEGORIES
    assert worst[1]["mae"] > summary["overall"]["mae"]
