"""Tests for the saleforecast backtest command."""

import pytest

from saleforecast.cli import main


def test_cli_backtest_prints_weekly_scores(capsys):
    assert main(["backtest", "--model", "linear", "--weeks", "2"]) == 0
    text = capsys.readouterr().out
    assert "# Backtest — linear" in text
    assert "Average error:" in text
    assert "MAE" in text


def test_cli_backtest_works_for_a_baseline(capsys):
    assert main(["backtest", "--model", "seasonal_naive", "--weeks", "2"]) == 0
    text = capsys.readouterr().out
    assert "# Backtest — seasonal_naive" in text


def test_cli_backtest_rejects_unknown_model():
    with pytest.raises(SystemExit):
        main(["backtest", "--model", "magic", "--weeks", "2"])
