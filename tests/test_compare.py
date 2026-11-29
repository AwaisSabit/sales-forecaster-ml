"""Tests for the model comparison report."""

import pandas as pd
import pytest

from saleforecast.compare import (
    METHODS,
    compare_all,
    render_comparison,
    write_comparison_report,
)
from saleforecast.data import load_sales, time_split


@pytest.fixture(scope="module")
def train_test():
    # A shorter window keeps the comparison fast in tests; the CLI
    # compares on the full 8 held-out weeks.
    df = load_sales()
    train, test = time_split(df, test_days=14)
    cutoff = train["date"].max() - pd.Timedelta(days=180)
    return train[train["date"] > cutoff], test


def test_compare_covers_all_methods(train_test):
    train, test = train_test
    results = compare_all(train, test)
    assert set(results["method"]) == set(METHODS)
    assert len(results) == 5
    assert set(results.columns) == {"method", "mae", "rmse", "mape"}
    assert (results["mae"] > 0).all()
    assert results["mae"].is_monotonic_increasing


def test_linear_beats_seasonal_naive_in_comparison(train_test):
    train, test = train_test
    results = compare_all(train, test).set_index("method")
    assert results.loc["linear", "mae"] < results.loc["seasonal_naive", "mae"]


def test_render_names_the_best_method(train_test):
    train, test = train_test
    results = compare_all(train, test)
    text = render_comparison(results, test_days=14)
    assert "# Model comparison" in text
    for method in METHODS:
        assert method in text
    assert results.iloc[0]["method"] in text


def test_write_comparison_report(train_test, tmp_path):
    train, test = train_test
    results = compare_all(train, test)
    path = write_comparison_report(results, 14, path=tmp_path / "comparison.md")
    assert path.exists()
    assert "Model comparison" in path.read_text(encoding="utf-8")
