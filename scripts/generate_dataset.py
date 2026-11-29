"""Generate the hand-written synthetic sales history for Mugazi Kitchen.

Every number below is generated here from a simple, documented model —
no external dataset is used. Run: python scripts/generate_dataset.py

Output: data/sales.csv with columns:
    date, category, units_sold, revenue_pkr, is_weekend, is_promotion,
    season, temperature_c

Model, per category and day:
    base units x trend x day-of-week x season x promotion x Ramadan/Eid
    x noise

- trend: slow growth, about +25% over the two years.
- day of week: Friday is the busiest day, then Saturday and Sunday;
  Monday is the quietest (weekend = Friday to Sunday in this shop).
- promotions: a few multi-day promotion runs each month, about +30%.
- Ramadan (dates approximate): daytime sales dip, then a big spike at
  Eid al-Fitr; Eid al-Adha gets a smaller spike.
- noise: multiplicative, so busy days vary more in absolute terms.
"""

import csv
import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np

random.seed(42)
rng = np.random.default_rng(42)

END = date(2026, 11, 29)
DAYS = 730

# Average daily units and menu price (PKR) per category.
CATEGORIES = {
    "pizza": {"base_units": 45, "price": 850},
    "burgers": {"base_units": 60, "price": 450},
    "shawarma": {"base_units": 70, "price": 350},
    "fries": {"base_units": 55, "price": 250},
    "drinks": {"base_units": 80, "price": 150},
    "deals": {"base_units": 25, "price": 1200},
}

# Monday=0 ... Sunday=6. Friday is the big family day.
DOW_FACTOR = {0: 0.85, 1: 0.90, 2: 0.95, 3: 1.00, 4: 1.35, 5: 1.25, 6: 1.20}
WEEKEND_DAYS = {4, 5, 6}  # Friday, Saturday, Sunday

# Approximate Ramadan windows and Eid days (festival spikes).
RAMADAN = [
    (date(2025, 3, 1), date(2025, 3, 29)),
    (date(2026, 2, 19), date(2026, 3, 19)),
]
EID_FITR = [date(2025, 3, 30), date(2026, 3, 20)]
EID_ADHA = [date(2025, 6, 7), date(2026, 5, 27)]


def season_for(month: int) -> str:
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4):
        return "spring"
    if month in (5, 6):
        return "summer"
    if month in (7, 8):
        return "monsoon"
    return "autumn"


# Typical Lahore daytime temperature by month, with noise added later.
MONTH_TEMP = {
    1: 13, 2: 16, 3: 22, 4: 29, 5: 34, 6: 37,
    7: 35, 8: 34, 9: 32, 10: 28, 11: 21, 12: 15,
}

# Mild seasonal pull per category: drinks sell more in summer, hot food
# a little less; pizza and deals are steadier.
SEASON_FACTOR = {
    "drinks": {"winter": 0.85, "spring": 1.0, "summer": 1.25,
               "monsoon": 1.1, "autumn": 0.95},
    "pizza": {"winter": 1.05, "spring": 1.0, "summer": 0.95,
              "monsoon": 1.0, "autumn": 1.0},
    "burgers": {"winter": 1.0, "spring": 1.0, "summer": 1.0,
                "monsoon": 0.95, "autumn": 1.0},
    "shawarma": {"winter": 1.05, "spring": 1.0, "summer": 0.95,
                 "monsoon": 1.0, "autumn": 1.0},
    "fries": {"winter": 1.0, "spring": 1.0, "summer": 1.05,
              "monsoon": 1.0, "autumn": 1.0},
    "deals": {"winter": 1.1, "spring": 1.0, "summer": 0.95,
              "monsoon": 1.0, "autumn": 1.05},
}


def in_ramadan(day: date) -> bool:
    return any(start <= day <= end for start, end in RAMADAN)


def eid_factor(day: date) -> float:
    for eid in EID_FITR:
        if eid <= day <= eid + timedelta(days=2):
            return 1.6
    for eid in EID_ADHA:
        if eid <= day <= eid + timedelta(days=1):
            return 1.4
    return 1.0


def pick_promotion_days(dates):
    """A few multi-day promotion runs, about 8% of all days."""
    promo = set()
    i = 0
    while i < len(dates):
        if random.random() < 0.03:
            length = random.choice([2, 2, 3, 3, 4])
            for j in range(length):
                if i + j < len(dates):
                    promo.add(dates[i + j])
            i += length
        else:
            i += 1
    return promo


def generate():
    dates = [END - timedelta(days=DAYS - 1 - i) for i in range(DAYS)]
    promo_days = pick_promotion_days(dates)
    rows = []
    for day in dates:
        dow = day.weekday()
        season = season_for(day.month)
        temp = MONTH_TEMP[day.month] + float(rng.normal(0, 2.5))
        is_weekend = 1 if dow in WEEKEND_DAYS else 0
        is_promo = 1 if day in promo_days else 0
        days_since_start = (day - dates[0]).days
        trend = 1.0 + 0.00035 * days_since_start  # about +25% over 2 years
        ramadan = in_ramadan(day)
        eid = eid_factor(day)
        for category, spec in CATEGORIES.items():
            factor = trend * DOW_FACTOR[dow] * SEASON_FACTOR[category][season]
            if is_promo:
                factor *= 1.30
            if ramadan:
                # Daytime dip during Ramadan; drinks hold up better.
                factor *= 0.90 if category == "drinks" else 0.75
            factor *= eid
            noise = float(rng.normal(1.0, 0.12))
            units = max(1, int(round(spec["base_units"] * factor * max(0.3, noise))))
            price_jitter = float(np.clip(rng.normal(1.0, 0.03), 0.9, 1.1))
            revenue = round(units * spec["price"] * price_jitter, 2)
            rows.append({
                "date": day.isoformat(),
                "category": category,
                "units_sold": units,
                "revenue_pkr": revenue,
                "is_weekend": is_weekend,
                "is_promotion": is_promo,
                "season": season,
                "temperature_c": round(temp, 1),
            })
    return rows


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "data" / "sales.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = generate()
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    total_revenue = sum(r["revenue_pkr"] for r in rows)
    total_units = sum(r["units_sold"] for r in rows)
    print(f"Wrote {len(rows)} rows to {out}")
    print(f"Dates: {rows[0]['date']} to {rows[-1]['date']}")
    print(f"Total units: {total_units:,}, total revenue: PKR {total_revenue:,.0f}")
    print(f"Promotion days: {len({r['date'] for r in rows if r['is_promotion']})}")


if __name__ == "__main__":
    main()
