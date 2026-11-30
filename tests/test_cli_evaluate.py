"""Tests for the saleforecast evaluate command."""

import pytest

from saleforecast.cli import main
from saleforecast.data import CATEGORIES


def test_cli_evaluate_prints_scores(capsys):
    assert main(["evaluate", "--model", "linear", "--test-days", "14"]) == 0
    text = capsys.readouterr().out
    assert "# Evaluation — linear" in text
    assert "MAE (units/day)" in text
    for category in CATEGORIES:
        assert category in text


def test_cli_evaluate_rejects_unknown_model():
    with pytest.raises(SystemExit):
        main(["evaluate", "--model", "magic", "--test-days", "14"])
