"""Generate the synthetic sample dataset  ->  data/air_quality.csv

Synthetic data only (no real or personal data). Reproducible: seed 42.
Deliberate edge cases for testing:
  * Chennai is missing 4, 5 and 6 Nov 2026  (a week with missing days)
  * Delhi has AQI 512 on 10 Nov 2026         (an AQI value above 500)
Run:  python scripts/generate_sample_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
START, DAYS = "2026-10-05", 63            # Mon 5 Oct -> Sun 6 Dec 2026 (9 full weeks)
CITIES = {"Delhi": 125, "Mumbai": 62, "Chennai": 38, "Bengaluru": 27}   # typical PM2.5 level

# CPCB PM2.5 sub-index breakpoints -> AQI (0-30 Good ... 250-380 Severe)
PM25_BREAKS = [0, 30, 60, 90, 120, 250, 380]
AQI_BREAKS = [0, 50, 100, 200, 300, 400, 500]

rows = []
dates = pd.date_range(START, periods=DAYS)
for city, base in CITIES.items():
    drift = np.linspace(0.85, 1.25 if city == "Delhi" else 1.05, DAYS)
    for i, d in enumerate(dates):
        pm25 = base * drift[i] * np.exp(rng.normal(0, 0.28))
        pm10 = pm25 * 1.7 + rng.normal(0, 12)
        no2 = 18 + 0.22 * pm25 + rng.normal(0, 6)
        aqi = int(round(np.interp(pm25, PM25_BREAKS, AQI_BREAKS)))
        rows.append([d.strftime("%Y-%m-%d"), city, round(pm25, 1), round(max(pm10, 5), 1),
                     round(max(no2, 3), 1), aqi])

df = pd.DataFrame(rows, columns=["date", "city", "pm25", "pm10", "no2", "aqi"])

# Edge case 1: AQI above 500
m = (df.city == "Delhi") & (df.date == "2026-11-10")
df.loc[m, ["pm25", "pm10", "no2", "aqi"]] = [455.0, 780.0, 96.0, 512]
# Edge case 2: week with missing days
df = df[~((df.city == "Chennai") & df.date.isin(["2026-11-04", "2026-11-05", "2026-11-06"]))]

df = df.sort_values(["date", "city"]).reset_index(drop=True)
out = Path(__file__).resolve().parents[1] / "data" / "air_quality.csv"
df.to_csv(out, index=False)
print(f"Wrote {len(df)} rows to {out}")
