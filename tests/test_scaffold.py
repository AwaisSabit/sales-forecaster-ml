"""Smoke tests for the Sales Forecaster scaffold."""

from saleforecast import __version__


def test_version_is_1_0_0():
    assert __version__ == "1.0.0"
