"""Tests for the saleforecast train command."""

import joblib
import pytest

from saleforecast.cli import main
from saleforecast.data import CATEGORIES


def test_train_saves_a_bundle(tmp_path):
    out = tmp_path / "model.joblib"
    assert main(["train", "--model", "linear", "--output", str(out)]) == 0
    bundle = joblib.load(out)
    assert bundle["kind"] == "linear"
    assert set(bundle["models"]) == set(CATEGORIES)


def test_train_prints_a_summary(tmp_path, capsys):
    out = tmp_path / "model.joblib"
    main(["train", "--model", "linear", "--output", str(out)])
    text = capsys.readouterr().out
    assert "Trained a linear forecaster" in text
    assert "pizza" in text


def test_train_rejects_unknown_model(tmp_path):
    with pytest.raises(SystemExit):
        main(["train", "--model", "magic", "--output", str(tmp_path / "m.joblib")])


def test_no_command_shows_usage():
    with pytest.raises(SystemExit):
        main([])
