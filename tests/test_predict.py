"""Tests for the saleforecast predict command."""

import joblib
import pytest

from saleforecast.cli import main
from saleforecast.data import CATEGORIES, load_sales
from saleforecast.model import save_bundle, train_all_categories
from saleforecast.predict import forecast_with_intervals, render_forecast_table


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    df = load_sales()
    bundle = train_all_categories(df, "linear")
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    save_bundle(bundle, str(path))
    return bundle, str(path)


def test_forecast_covers_every_day_and_category(bundle):
    bundle, _ = bundle
    forecast = forecast_with_intervals(bundle, days=7)
    assert len(forecast) == 7 * 6
    assert set(forecast.columns) == {"date", "category", "units", "low", "high"}
    assert set(forecast["category"]) == set(CATEGORIES)
    assert forecast["date"].nunique() == 7


def test_intervals_contain_the_point_forecast(bundle):
    bundle, _ = bundle
    forecast = forecast_with_intervals(bundle, days=7)
    assert (forecast["low"] <= forecast["units"]).all()
    assert (forecast["units"] <= forecast["high"]).all()
    assert (forecast["units"] >= 0).all()
    assert (forecast["low"] >= 0).all()


def test_promotion_week_forecasts_more(bundle):
    bundle, _ = bundle
    plain = forecast_with_intervals(bundle, days=7)
    promo = forecast_with_intervals(bundle, days=7, promotion=True)
    assert promo["units"].sum() > plain["units"].sum()


def test_forecast_rejects_zero_days(bundle):
    bundle, _ = bundle
    with pytest.raises(ValueError):
        forecast_with_intervals(bundle, days=0)


def test_render_table_lists_dates_and_categories(bundle):
    bundle, _ = bundle
    text = render_forecast_table(forecast_with_intervals(bundle, days=2))
    assert "pizza" in text
    assert "80% interval" in text
    assert "2026-11-30" in text


def test_cli_predict_prints_a_table(bundle, capsys):
    _, path = bundle
    assert main(["predict", "--model", path, "--days", "3"]) == 0
    text = capsys.readouterr().out
    assert "Next 3 days" in text
    assert "Expected total:" in text
    assert "pizza" in text


def test_cli_predict_without_a_model_returns_2(tmp_path, capsys):
    missing = tmp_path / "no-such-model.joblib"
    assert main(["predict", "--model", str(missing)]) == 2
    text = capsys.readouterr().out
    assert "saleforecast train" in text
