"""Edge-case tests: tiny histories, gaps, bad inputs, promotion on/off."""

import pandas as pd
import pytest

from saleforecast.baselines import naive_forecast, seasonal_naive_forecast
from saleforecast.cli import main
from saleforecast.data import load_sales, time_split, validate_sales
from saleforecast.intervals import add_intervals
from saleforecast.model import (
    forecast_recursive,
    save_bundle,
    train_all_categories,
    train_category_model,
)
from saleforecast.predict import forecast_with_intervals


@pytest.fixture(scope="module")
def df():
    return load_sales()


@pytest.fixture(scope="module")
def pizza(df):
    return df[df["category"] == "pizza"].sort_values("date")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    df = load_sales()
    bundle = train_all_categories(df, "linear")
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    save_bundle(bundle, str(path))
    return bundle, str(path)


def test_forecast_needs_29_days_of_history(pizza):
    model, _ = train_category_model(pizza, "linear")
    short = pizza.tail(28)
    with pytest.raises(ValueError):
        forecast_recursive(model, short, days=7)


def test_forecast_rejects_empty_history(pizza):
    model, _ = train_category_model(pizza, "linear")
    with pytest.raises(ValueError):
        forecast_recursive(model, pizza.iloc[0:0], days=7)


def test_forecast_rejects_one_day_of_history(pizza):
    model, _ = train_category_model(pizza, "linear")
    with pytest.raises(ValueError):
        forecast_recursive(model, pizza.head(1), days=7)


def test_forecast_rejects_a_zero_day_horizon(pizza):
    model, _ = train_category_model(pizza, "linear")
    with pytest.raises(ValueError):
        forecast_recursive(model, pizza, days=0)


def test_training_needs_enough_history_to_build_features(pizza):
    with pytest.raises(ValueError):
        train_category_model(pizza.head(10), "linear")


def test_missing_dates_are_rejected(df):
    # Drop one whole day — every category loses that date.
    gapped = df[df["date"] != df["date"].iloc[100]]
    with pytest.raises(ValueError, match="missing dates"):
        validate_sales(gapped)


def test_negative_units_are_rejected(df):
    bad = df.copy()
    bad.loc[bad.index[0], "units_sold"] = -5
    with pytest.raises(ValueError, match="negative"):
        validate_sales(bad)


def test_unknown_category_is_rejected(df):
    bad = df.copy()
    bad.loc[bad.index[0], "category"] = "sushi"
    with pytest.raises(ValueError, match="Unknown categories"):
        validate_sales(bad)


def test_time_split_needs_enough_history(df):
    tiny = df[df["date"] > df["date"].max() - pd.Timedelta(days=10)]
    with pytest.raises(ValueError):
        time_split(tiny, test_days=56)


def test_baselines_reject_too_little_history():
    with pytest.raises(ValueError):
        naive_forecast(pd.Series([], dtype=float), days=7)
    with pytest.raises(ValueError):
        seasonal_naive_forecast(pd.Series([1.0, 2.0, 3.0]), days=7)


def test_zero_residual_std_gives_a_zero_width_interval():
    frame = pd.DataFrame([
        {"date": pd.Timestamp("2026-11-30"), "units": 42.0},
    ])
    out = add_intervals(frame, residual_std=0.0)
    assert out["low"].iloc[0] == 42.0
    assert out["high"].iloc[0] == 42.0


def test_promotion_changes_the_forecast_but_not_the_dates(bundle):
    bundle, _ = bundle
    plain = forecast_with_intervals(bundle, days=7)
    promo = forecast_with_intervals(bundle, days=7, promotion=True)
    assert list(plain["date"]) == list(promo["date"])
    assert not (plain["units"] == promo["units"]).all()
    assert promo["units"].sum() > plain["units"].sum()


def test_cli_predict_rejects_zero_days(bundle, capsys):
    _, path = bundle
    assert main(["predict", "--model", path, "--days", "0"]) == 2
    assert "Cannot forecast" in capsys.readouterr().out


def test_cli_batch_rejects_zero_days(bundle, tmp_path):
    _, path = bundle
    assert main(["batch", "--model", path, "--days", "0",
                 "--output-dir", str(tmp_path / "out")]) == 2


def test_loading_an_empty_csv_fails(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(Exception):
        load_sales(empty)
