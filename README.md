# Sales Forecaster

**Version 1.0.0** — Built as part of a 30-day portfolio challenge, Nov–Dec 2026.

Forecast next week's sales for a small fast-food shop — Mugazi Kitchen —
from its own daily sales history. Time-series forecasting, not
classification: lag features, weekly seasonality, promotion effects, and
honest time-based evaluation (the last 8 weeks are held out, never a random
split).

## Quick start

```bash
pip install -e .
saleforecast train
saleforecast predict
saleforecast demo
```

## Commands

| Command | What it does |
| --- | --- |
| `saleforecast train` | Train the model on the built-in sales history and save it to `models/saleforecast.joblib`. |
| `saleforecast predict` | Forecast the next 7 days, with 80% prediction intervals. |
| `saleforecast evaluate` | Print held-out MAE, RMSE and MAPE, overall and per category. |
| `saleforecast backtest` | Walk-forward backtest over the last 12 weeks and report the average error. |
| `saleforecast demo` | Show a small demo forecast as a readable table. |
| `saleforecast compare` | Compare naive, seasonal naive, linear, Random Forest and Gradient Boosting on the same held-out set. |
| `saleforecast batch` | Forecast for one category, or all of them, and write CSV + JSON results. |

## How it works

Daily sales for six categories (pizza, burgers, shawarma, fries, drinks,
deals) are turned into features — yesterday's sales, last week's sales,
7-day and 28-day rolling means, day of the week, month, weekend and
promotion flags, and a trend. A Gradient Boosting model does the
forecasting, with Linear Regression and Random Forest compared on the same
held-out weeks.

## Honest limitations

- The sales history is hand-written and synthetic (about two years of daily
  sales), generated for this project — it is not real shop data.
- The `--promotion` flag shows a modelled uplift: the model learned how
  much promotions lifted sales in the past and applies that pattern to
  next week. It is an estimate, not a guarantee — a real promotion also
  depends on the offer itself, the weather and the day.
- Only weekly seasonality and promotions are modelled. Real life has
  weather, competitor openings, price changes and holidays this model
  knows nothing about.
- A forecast is a best guess with an interval around it, not a promise.

## Project layout

```
src/saleforecast/  the package (data, features, baselines, models,
                   evaluate, backtest, batch, demo, cli)
data/sales.csv     the generated daily sales history
scripts/           the dataset generator (every number generated here)
tests/             the test suite
reports/           evaluation and comparison reports
models/            trained model files — local only, never committed
```
