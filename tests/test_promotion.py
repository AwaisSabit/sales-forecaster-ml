"""Tests for the --promotion flag on predict, demo and batch."""

import pytest

from saleforecast.cli import main
from saleforecast.data import load_sales
from saleforecast.model import save_bundle, train_all_categories
from saleforecast.predict import forecast_with_intervals, promotion_uplift


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    df = load_sales()
    bundle = train_all_categories(df, "linear")
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    save_bundle(bundle, str(path))
    return bundle, str(path)


def test_promotion_uplift_is_positive(bundle):
    bundle, _ = bundle
    plain = forecast_with_intervals(bundle, days=7, totals=True)
    promo = forecast_with_intervals(bundle, days=7, totals=True, promotion=True)
    uplift = promotion_uplift(plain, promo)
    assert uplift["units"] > 0
    assert uplift["percent"] > 0


def test_promotion_uplift_matches_the_frame_difference(bundle):
    bundle, _ = bundle
    plain = forecast_with_intervals(bundle, days=7, totals=True)
    promo = forecast_with_intervals(bundle, days=7, totals=True, promotion=True)
    uplift = promotion_uplift(plain, promo)
    expected = promo[promo["category"] != "total"]["units"].sum() - \
        plain[plain["category"] != "total"]["units"].sum()
    assert uplift["units"] == pytest.approx(expected)
    assert uplift["percent"] == pytest.approx(
        expected / plain[plain["category"] != "total"]["units"].sum() * 100)


def test_promotion_uplift_ignores_total_rows():
    import pandas as pd

    plain = pd.DataFrame([
        {"date": pd.Timestamp("2026-11-30"), "category": "pizza",
         "units": 10.0, "low": 8.0, "high": 12.0},
        {"date": pd.Timestamp("2026-11-30"), "category": "total",
         "units": 10.0, "low": 8.0, "high": 12.0},
    ])
    promo = pd.DataFrame([
        {"date": pd.Timestamp("2026-11-30"), "category": "pizza",
         "units": 15.0, "low": 13.0, "high": 17.0},
        {"date": pd.Timestamp("2026-11-30"), "category": "total",
         "units": 15.0, "low": 13.0, "high": 17.0},
    ])
    uplift = promotion_uplift(plain, promo)
    assert uplift["units"] == pytest.approx(5.0)
    assert uplift["percent"] == pytest.approx(50.0)


def test_cli_predict_promotion_prints_the_uplift(bundle, capsys):
    _, path = bundle
    assert main(["predict", "--model", path, "--days", "7",
                 "--promotion"]) == 0
    text = capsys.readouterr().out
    assert "promotion week would add about" in text
    assert "modelled uplift" in text


def test_cli_demo_promotion_prints_the_uplift(bundle, capsys):
    _, path = bundle
    assert main(["demo", "--model", path, "--promotion"]) == 0
    text = capsys.readouterr().out
    assert "promotion week would add about" in text


def test_cli_batch_promotion_writes_files(bundle, tmp_path, capsys):
    _, path = bundle
    out_dir = tmp_path / "promo"
    assert main(["batch", "--model", path, "--days", "3", "--promotion",
                 "--output-dir", str(out_dir)]) == 0
    text = capsys.readouterr().out
    assert "promotion week would add about" in text
    assert (out_dir / "forecast.csv").exists()
    assert (out_dir / "forecast.json").exists()
