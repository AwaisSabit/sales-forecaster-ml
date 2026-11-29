"""Tests for the Gradient Boosting forecaster.

Gradient Boosting scores about 9.3 MAE on the held-out weeks — a touch
worse than the linear model (8.9) on this data, so the test asserts it
stays close rather than claiming it wins.
"""

import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor

from saleforecast.data import load_sales, time_split, CATEGORIES
from saleforecast.model import (
    forecast_all_categories,
    forecast_recursive,
    make_model,
    train_all_categories,
)


@pytest.fixture(scope="module")
def df():
    return load_sales()


@pytest.fixture(scope="module")
def train_test(df):
    return time_split(df, test_days=56)


@pytest.fixture(scope="module")
def gb_bundle(train_test):
    train, _ = train_test
    return train_all_categories(train, "gradient_boosting")


def test_make_model_returns_gradient_boosting():
    model = make_model("gradient_boosting")
    assert isinstance(model, HistGradientBoostingRegressor)


def test_gradient_boosting_forecasts_all_categories(gb_bundle):
    forecasts = forecast_all_categories(gb_bundle, days=7)
    assert set(forecasts) == set(CATEGORIES)
    for frame in forecasts.values():
        assert len(frame) == 7
        assert (frame["units"] >= 0).all()


def test_gradient_boosting_stays_close_to_linear(train_test):
    train, test = train_test
    linear = train_all_categories(train, "linear")
    boosting = train_all_categories(train, "gradient_boosting")

    def overall_mae(bundle):
        errs = []
        for cat in CATEGORIES:
            hist = train[train["category"] == cat].sort_values("date")
            tst = test[test["category"] == cat].sort_values("date")
            preds = {}
            dates = list(tst["date"])
            for s in range(0, len(dates), 7):
                chunk = dates[s:s + 7]
                frame = forecast_recursive(bundle["models"][cat], hist, len(chunk))
                for d, v in zip(chunk, frame["units"]):
                    preds[d] = v
                hist = pd.concat([hist, tst[tst["date"].isin(chunk)]]).sort_values("date")
            actual = tst.set_index("date")["units_sold"]
            errs.append((actual - pd.Series(preds).sort_index()).abs().mean())
        return sum(errs) / len(errs)

    assert overall_mae(boosting) < overall_mae(linear) * 1.10


def test_gradient_boosting_differs_from_linear(train_test):
    train, _ = train_test
    linear = train_all_categories(train, "linear")
    boosting = train_all_categories(train, "gradient_boosting")
    lin = forecast_all_categories(linear, days=7)["pizza"]["units"]
    gb = forecast_all_categories(boosting, days=7)["pizza"]["units"]
    assert not lin.equals(gb)
