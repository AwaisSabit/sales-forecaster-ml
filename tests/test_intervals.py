"""Tests for prediction intervals."""

import pandas as pd
import pytest

from saleforecast.data import load_sales, time_split
from saleforecast.evaluate import evaluate_bundle
from saleforecast.intervals import Z_80, add_intervals, interval_coverage
from saleforecast.model import train_all_categories


def test_interval_width_is_1_28_sigma():
    frame = pd.DataFrame({"units": [100.0, 50.0]})
    out = add_intervals(frame, residual_std=10.0)
    assert out["low"].tolist() == [87.2, 37.2]
    assert out["high"].tolist() == [112.8, 62.8]


def test_low_bound_never_negative():
    frame = pd.DataFrame({"units": [5.0]})
    out = add_intervals(frame, residual_std=10.0)
    assert out["low"].iloc[0] == 0.0


def test_z_value_is_the_80_percent_point():
    assert Z_80 == pytest.approx(1.28)


def test_coverage_counts_inside_values():
    assert interval_coverage([10, 20, 30], [9, 25, 29], [11, 26, 31]) == pytest.approx(2 / 3)


@pytest.fixture(scope="module")
def held_out():
    df = load_sales()
    train, test = time_split(df, test_days=56)
    bundle = train_all_categories(train, "linear")
    results = evaluate_bundle(bundle, train, test)
    return results, bundle


def test_80_percent_interval_covers_about_80_percent(held_out):
    results, bundle = held_out
    results = results.copy()
    results["low"] = results["predicted"] - Z_80 * results["category"].map(bundle["residual_std"])
    results["high"] = results["predicted"] + Z_80 * results["category"].map(bundle["residual_std"])
    coverage = interval_coverage(results["actual"], results["low"], results["high"])
    assert 0.65 < coverage < 0.90
