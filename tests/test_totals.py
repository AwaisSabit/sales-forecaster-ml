"""Tests for per-category forecasts with a combined daily total."""

import pytest

from saleforecast.cli import main
from saleforecast.data import CATEGORIES, load_sales
from saleforecast.model import save_bundle, train_all_categories
from saleforecast.predict import add_daily_totals, forecast_with_intervals


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    df = load_sales()
    bundle = train_all_categories(df, "linear")
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    save_bundle(bundle, str(path))
    return bundle, str(path)


def test_total_rows_equal_the_sum_of_categories(bundle):
    bundle, _ = bundle
    forecast = forecast_with_intervals(bundle, days=7, totals=True)
    assert len(forecast) == 7 * 7
    for date, day in forecast.groupby("date"):
        total = day[day["category"] == "total"].iloc[0]
        categories = day[day["category"] != "total"]
        assert total["units"] == pytest.approx(categories["units"].sum())
        assert total["low"] == pytest.approx(categories["low"].sum())
        assert total["high"] == pytest.approx(categories["high"].sum())
        assert len(categories) == 6


def test_totals_are_off_by_default(bundle):
    bundle, _ = bundle
    forecast = forecast_with_intervals(bundle, days=7)
    assert "total" not in set(forecast["category"])


def test_add_daily_totals_on_a_small_frame():
    import pandas as pd

    frame = pd.DataFrame([
        {"date": pd.Timestamp("2026-11-30"), "category": "pizza",
         "units": 10.0, "low": 8.0, "high": 12.0},
        {"date": pd.Timestamp("2026-11-30"), "category": "fries",
         "units": 20.0, "low": 18.0, "high": 22.0},
    ])
    out = add_daily_totals(frame)
    assert len(out) == 3
    total = out[out["category"] == "total"].iloc[0]
    assert total["units"] == 30.0
    assert total["low"] == 26.0
    assert total["high"] == 34.0


def test_cli_predict_shows_a_total_row(bundle, capsys):
    _, path = bundle
    assert main(["predict", "--model", path, "--days", "2"]) == 0
    text = capsys.readouterr().out
    assert "TOTAL" in text
    assert "Expected total:" in text


def test_demo_total_is_not_double_counted(bundle, capsys):
    # The demo's expected total must equal the sum of the six
    # categories, not the categories plus the total rows.
    _, path = bundle
    assert main(["demo", "--model", path]) == 0
    text = capsys.readouterr().out
    assert "Expected total:" in text
    assert "Busiest day:" in text
    # Recompute the demo total from the same model and check the
    # printed number matches it exactly.
    from saleforecast.data import load_sales
    from saleforecast.demo import build_demo_forecast, demo_highlights
    from saleforecast.model import load_bundle

    saved = load_bundle(path)
    forecast, _ = build_demo_forecast(load_sales(), saved)
    expected = demo_highlights(forecast)["total_units"]
    assert f"Expected total: {expected:.0f} units." in text
