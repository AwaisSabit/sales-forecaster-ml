"""Tests for the saleforecast batch command."""

import json

import pandas as pd
import pytest

from saleforecast.batch import batch_forecast, write_batch_outputs
from saleforecast.cli import main
from saleforecast.data import CATEGORIES, load_sales
from saleforecast.model import save_bundle, train_all_categories


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    df = load_sales()
    bundle = train_all_categories(df, "linear")
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    save_bundle(bundle, str(path))
    return bundle, str(path)


def test_batch_all_categories(bundle):
    bundle, _ = bundle
    forecast = batch_forecast(bundle, days=7)
    # 6 categories + 1 total row per day.
    assert len(forecast) == 7 * 7
    assert set(forecast["category"]) == set(CATEGORIES) | {"total"}


def test_batch_one_category(bundle):
    bundle, _ = bundle
    forecast = batch_forecast(bundle, days=7, category="pizza")
    assert len(forecast) == 7
    assert set(forecast["category"]) == {"pizza"}


def test_batch_rejects_unknown_category(bundle):
    bundle, _ = bundle
    with pytest.raises(ValueError):
        batch_forecast(bundle, days=7, category="sushi")


def test_write_batch_outputs_round_trip(bundle, tmp_path):
    bundle, _ = bundle
    forecast = batch_forecast(bundle, days=3)
    csv_path, json_path = write_batch_outputs(forecast, tmp_path)
    assert csv_path.exists()
    assert json_path.exists()
    reloaded = pd.read_csv(csv_path)
    # 3 days x (6 categories + 1 total row).
    assert len(reloaded) == 3 * 7
    records = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(records) == 3 * 7
    assert records[0]["date"] == "2026-11-30"


def test_cli_batch_writes_files(bundle, tmp_path, capsys):
    _, path = bundle
    out_dir = tmp_path / "forecasts"
    assert main(["batch", "--model", path, "--days", "3",
                 "--output-dir", str(out_dir)]) == 0
    text = capsys.readouterr().out
    assert "all categories" in text
    assert "CSV written to" in text
    assert "JSON written to" in text
    assert (out_dir / "forecast.csv").exists()
    assert (out_dir / "forecast.json").exists()


def test_cli_batch_one_category(bundle, tmp_path):
    _, path = bundle
    out_dir = tmp_path / "pizza"
    assert main(["batch", "--model", path, "--category", "pizza",
                 "--output-dir", str(out_dir)]) == 0
    rows = pd.read_csv(out_dir / "forecast.csv")
    assert len(rows) == 7
    assert set(rows["category"]) == {"pizza"}


def test_cli_batch_without_a_model_returns_2(tmp_path):
    missing = tmp_path / "no-such-model.joblib"
    assert main(["batch", "--model", str(missing),
                 "--output-dir", str(tmp_path / "out")]) == 2
