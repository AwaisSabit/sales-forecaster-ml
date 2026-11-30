"""Tests for the packaging files: requirements, licence and version."""

import re
import tomllib
from pathlib import Path

import saleforecast

ROOT = Path(__file__).resolve().parents[1]


def test_package_version_is_1_0_0():
    assert saleforecast.__version__ == "1.0.0"


def test_requirements_match_pyproject():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    pinned = pyproject["project"]["dependencies"]
    requirements = (ROOT / "requirements.txt").read_text().splitlines()
    assert sorted(r.strip() for r in requirements if r.strip()) == sorted(pinned)


def test_requirements_cover_every_import():
    text = (ROOT / "requirements.txt").read_text()
    for package in ("pandas", "numpy", "scikit-learn", "joblib"):
        assert re.search(rf"^{package}==", text, re.MULTILINE)


def test_licence_is_mit_for_awais_sabit():
    text = (ROOT / "LICENSE").read_text()
    assert "MIT License" in text
    assert "Awais Sabit" in text
    assert "2026" in text


def test_pyproject_declares_the_mit_licence():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert pyproject["project"]["license"] == "MIT"
    assert pyproject["project"]["version"] == "1.0.0"
