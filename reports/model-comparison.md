# Model comparison

All methods judged on the same held-out 56 days, walked week by week from actuals only.

| Method | MAE (units/day) | RMSE (units/day) | MAPE (%) |
| --- | --- | --- | --- |
| linear | 8.89 | 12.17 | 11.77 |
| random_forest | 8.91 | 12.17 | 11.65 |
| gradient_boosting | 9.25 | 12.42 | 12.37 |
| seasonal_naive | 12.72 | 16.81 | 17.03 |
| naive | 18.71 | 23.97 | 27.48 |

The lowest error on this data is **linear**. The tree models do not beat the linear model here — the weekly pattern is mostly linear in the lag features, so the extra flexibility buys little.
