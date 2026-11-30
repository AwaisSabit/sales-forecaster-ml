"""Tests for the saleforecast compare command."""

import pandas as pd

from saleforecast.cli import main
from saleforecast.data import load_sales


def test_cli_compare_prints_a_table_and_writes_a_report(tmp_path, capsys):
    # A shorter history keeps the comparison fast in tests; the CLI
    # compares on the full 8 held-out weeks by default.
    df = load_sales()
    cutoff = df["date"].max() - pd.Timedelta(days=210)
    small = df[df["date"] > cutoff]
    data_path = tmp_path / "sales.csv"
    small.to_csv(data_path, index=False)
    report_path = tmp_path / "comparison.md"
    assert main(["compare", "--data", str(data_path), "--test-days", "14",
                 "--report", str(report_path)]) == 0
    text = capsys.readouterr().out
    assert "# Model comparison" in text
    for method in ("naive", "seasonal_naive", "linear",
                   "random_forest", "gradient_boosting"):
        assert method in text
    assert report_path.exists()
    assert "Model comparison" in report_path.read_text(encoding="utf-8")
    assert f"Report written to {report_path}" in text
