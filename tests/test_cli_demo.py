"""Tests for the saleforecast demo command."""

import pytest

from saleforecast.cli import main
from saleforecast.data import load_sales
from saleforecast.demo import build_demo_forecast, demo_highlights, render_demo
from saleforecast.model import train_all_categories


@pytest.fixture(scope="module")
def forecast():
    df = load_sales()
    bundle = train_all_categories(df, "linear")
    forecast, model_name = build_demo_forecast(df, bundle)
    return forecast, model_name


def test_demo_forecast_covers_a_week(forecast):
    forecast, model_name = forecast
    assert model_name == "linear"
    # 7 days x (6 categories + 1 total row).
    assert len(forecast) == 7 * 7
    assert forecast["date"].nunique() == 7
    assert "total" in set(forecast["category"])


def test_demo_highlights_are_consistent(forecast):
    forecast, _ = forecast
    highlights = demo_highlights(forecast)
    categories = forecast[forecast["category"] != "total"]
    assert highlights["total_units"] == pytest.approx(
        categories["units"].sum())
    assert highlights["top_category"] in forecast["category"].unique()
    assert highlights["busiest_day"] in forecast["date"].unique()


def test_render_demo_names_the_highlights(forecast):
    forecast, model_name = forecast
    text = render_demo(forecast, model_name)
    assert "Demo forecast" in text
    assert "Busiest day:" in text
    assert "Top category:" in text
    assert "Expected total:" in text


def test_cli_demo_uses_the_saved_model(capsys):
    # The default saved model (models/saleforecast.joblib) is present
    # in the repo, so demo should use it without training.
    assert main(["demo"]) == 0
    text = capsys.readouterr().out
    assert "Demo forecast" in text
    assert "Busiest day:" in text


def test_cli_demo_trains_when_no_model_exists(tmp_path, capsys):
    missing = tmp_path / "no-such-model.joblib"
    assert main(["demo", "--model", str(missing)]) == 0
    text = capsys.readouterr().out
    assert "training a quick linear model" in text
    assert "Demo forecast" in text
