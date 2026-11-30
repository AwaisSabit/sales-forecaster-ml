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
held-out weeks — and on this data the linear model actually scores
lowest (see Results).

## Results

Measured on the held-out last 8 weeks (56 days), walked week by week —
each week's forecast uses actuals only, never future values.

| Method | MAE (units/day) | RMSE (units/day) | MAPE (%) |
| --- | --- | --- | --- |
| Linear Regression | 8.89 | 12.17 | 11.77 |
| Random Forest | 8.91 | 12.17 | 11.65 |
| Gradient Boosting | 9.25 | 12.42 | 12.37 |
| Seasonal naive | 12.72 | 16.81 | 17.03 |
| Naive | 18.71 | 23.97 | 27.48 |

Every model beats both baselines, but the tree models do not beat the
linear model here — the weekly pattern is mostly linear in the lag
features. The full table lives in `reports/model-comparison.md`.

Per-category scores for the default Gradient Boosting model:

| Category | MAE | RMSE | MAPE (%) |
| --- | --- | --- | --- |
| burgers | 10.57 | 13.20 | 13.35 |
| deals | 3.44 | 4.31 | 10.25 |
| drinks | 13.03 | 16.66 | 12.79 |
| fries | 8.33 | 10.48 | 11.41 |
| pizza | 8.13 | 10.43 | 13.94 |
| shawarma | 11.99 | 15.40 | 12.47 |

Drinks is the hardest category to predict (MAE 13.03); deals is the
easiest (MAE 3.44).

Walk-forward backtest (Gradient Boosting, retrained every week over the
last 12 weeks, one week forecast ahead): average MAE 10.52 units/day,
RMSE 13.72, MAPE 13.5%.

## Example forecast

`saleforecast predict` for 30 Nov – 6 Dec 2026 (Gradient Boosting,
trained up to 29 Nov 2026), daily totals with 80% intervals:

| Date | Total units | 80% interval |
| --- | --- | --- |
| 2026-11-30 (Mon) | 327 | 295 – 359 |
| 2026-12-01 (Tue) | 328 | 296 – 360 |
| 2026-12-02 (Wed) | 335 | 303 – 368 |
| 2026-12-03 (Thu) | 344 | 312 – 376 |
| 2026-12-04 (Fri) | 494 | 461 – 526 |
| 2026-12-05 (Sat) | 437 | 405 – 469 |
| 2026-12-06 (Sun) | 438 | 405 – 470 |

Expected total: **2,702 units** for the week. Friday is the busiest
day (494 units) and drinks is the top category (616 units for the
week). A promotion week would add about **913 units (+33.8%)** — a
modelled uplift, not a guarantee.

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
- The 80% prediction intervals are calibrated on one-day-ahead training
  errors, so they under-cover on a 7-day recursive forecast: on the
  held-out 8 weeks they contained only 35.7% of actuals (86.1%
  in-sample, one day ahead). Treat the interval as a rough range, not
  a calibrated 80% promise.
- A forecast is a best guess with an interval around it, not a promise.

## Project layout

```
src/saleforecast/  the package (data, features, baselines, model,
                   evaluate, compare, intervals, predict, backtest,
                   batch, demo, cli)
data/sales.csv     the generated daily sales history
scripts/           the dataset generator (every number generated here)
tests/             the test suite
reports/           the model comparison report
models/            trained model files — local only, never committed
```

## Release notes — version 1.0.0

First public release. Forecasts next week's sales for Mugazi Kitchen
from two years of daily sales history (730 days × 6 categories,
generated for this project).

**What's in it**

- Seven commands: `train`, `predict`, `evaluate`, `backtest`, `demo`,
  `compare` and `batch`.
- Lag, rolling and calendar features; naive and seasonal naive
  baselines; Linear Regression, Random Forest and Gradient Boosting
  forecasters, one model per category.
- 7-day forecasts with 80% prediction intervals, per-category
  forecasts with a combined daily total, a promotion flag with a
  modelled uplift, and CSV + JSON batch output.
- Honest evaluation: a time-based split (last 8 weeks held out, never
  random), a week-by-week protocol, and a 12-week walk-forward
  backtest.

**Measured results**

- Best model on the held-out 8 weeks: Linear Regression, MAE 8.89
  units/day (Random Forest 8.91, Gradient Boosting 9.25, seasonal
  naive 12.72, naive 18.71).
- Backtest (Gradient Boosting, 12 weeks): average MAE 10.52
  units/day.
- Example week (30 Nov – 6 Dec 2026): 2,702 units expected, Friday
  the busiest day; a promotion week would add about 913 units
  (+33.8%).

**Known limits**

- The history is synthetic, not real shop data.
- The 80% intervals under-cover on 7-day recursive forecasts (35.7%
  of held-out actuals) — they are calibrated on one-day-ahead
  training errors. See Honest limitations.
