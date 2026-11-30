"""Tests that keep the README honest and complete."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_readme_has_no_day_numbers():
    assert not re.search(r"\b[Dd]ay [0-9]+\b", README)


def test_readme_names_every_command():
    for command in ("train", "predict", "evaluate", "backtest",
                    "demo", "compare", "batch"):
        assert f"saleforecast {command}" in README


def test_readme_states_version_1_0_0():
    assert "Version 1.0.0" in README
    assert "Release notes — version 1.0.0" in README


def test_readme_carries_the_real_results():
    assert "## Results" in README
    assert "8.89" in README  # linear MAE on the held-out 8 weeks
    assert "2,702" in README  # example week total
    assert "35.7%" in README  # held-out interval coverage


def test_readme_states_the_limitations():
    assert "synthetic" in README
    assert "modelled uplift, not a guarantee" in README
