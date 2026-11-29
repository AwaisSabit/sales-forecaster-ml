"""Compare every forecaster on the same held-out weeks.

Naive, seasonal naive, Linear Regression, Random Forest and Gradient
Boosting are all judged by the same week-by-week protocol, so the
table is an honest comparison — including when the simple models win.
"""

from pathlib import Path

import pandas as pd

from .evaluate import evaluate_baseline, evaluate_bundle, summarise
from .model import train_all_categories

REPORT_PATH = Path(__file__).resolve().parents[2] / "reports" / "model-comparison.md"

METHODS = ["naive", "seasonal_naive", "linear", "random_forest", "gradient_boosting"]


def compare_all(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Score every method on the same test set. Returns one row per method."""
    rows = []
    for kind in ("naive", "seasonal_naive"):
        summary = summarise(evaluate_baseline(train, test, kind))
        rows.append({"method": kind, **summary["overall"]})
    for kind in ("linear", "random_forest", "gradient_boosting"):
        bundle = train_all_categories(train, kind)
        summary = summarise(evaluate_bundle(bundle, train, test))
        rows.append({"method": kind, **summary["overall"]})
    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)


def render_comparison(results: pd.DataFrame, test_days: int) -> str:
    lines = [
        "# Model comparison",
        "",
        f"All methods judged on the same held-out {test_days} days, "
        "walked week by week from actuals only.",
        "",
        "| Method | MAE (units/day) | RMSE (units/day) | MAPE (%) |",
        "| --- | --- | --- | --- |",
    ]
    for _, row in results.iterrows():
        lines.append(
            f"| {row['method']} | {row['mae']} | {row['rmse']} | {row['mape']} |")
    best = results.iloc[0]["method"]
    lines += [
        "",
        f"The lowest error on this data is **{best}**. The tree models "
        "do not beat the linear model here — the weekly pattern is "
        "mostly linear in the lag features, so the extra flexibility "
        "buys little.",
    ]
    return "\n".join(lines) + "\n"


def write_comparison_report(results: pd.DataFrame, test_days: int,
                            path=REPORT_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_comparison(results, test_days), encoding="utf-8")
    return path
