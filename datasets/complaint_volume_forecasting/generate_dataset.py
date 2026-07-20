"""
Synthetic time-series dataset generator for complaint volume
forecasting.

Simulates ~3 years of daily complaint counts with an upward trend,
weekly seasonality (higher complaint volume early in the work week),
occasional spike events (e.g. outages), and Poisson-like noise — giving
a genuinely learnable temporal pattern for the LSTM forecaster.

Usage:
    python generate_dataset.py --output raw_complaint_volume_data.csv --days 1095
"""

import argparse
import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path

random.seed(42)

# Monday=0 ... Sunday=6 relative weight (complaints skew higher early week)
DAY_OF_WEEK_WEIGHT = {0: 1.35, 1: 1.25, 2: 1.1, 3: 1.0, 4: 0.95, 5: 0.55, 6: 0.5}


def generate_series(num_days: int, start_date: date) -> list[dict]:
    rows = []
    base_level = 40.0
    trend_per_day = 0.02  # slow upward drift over the series
    spike_active_days_remaining = 0
    spike_magnitude = 0.0

    for day_idx in range(num_days):
        current_date = start_date + timedelta(days=day_idx)
        day_of_week = current_date.weekday()

        # Randomly trigger a multi-day "incident" spike (e.g. service outage)
        if spike_active_days_remaining == 0 and random.random() < 0.01:
            spike_active_days_remaining = random.randint(2, 5)
            spike_magnitude = random.uniform(25, 60)

        trend_component = base_level + trend_per_day * day_idx
        seasonal_component = trend_component * (DAY_OF_WEEK_WEIGHT[day_of_week] - 1.0)
        spike_component = spike_magnitude if spike_active_days_remaining > 0 else 0.0

        expected_count = trend_component + seasonal_component + spike_component
        noise = random.gauss(0, math.sqrt(max(expected_count, 1.0)) * 0.8)
        complaint_count = max(0, round(expected_count + noise))

        rows.append(
            {
                "date": current_date.isoformat(),
                "day_of_week": day_of_week,
                "complaint_count": complaint_count,
            }
        )

        if spike_active_days_remaining > 0:
            spike_active_days_remaining -= 1
            if spike_active_days_remaining == 0:
                spike_magnitude = 0.0

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic complaint volume time series")
    parser.add_argument("--output", type=str, default="raw_complaint_volume_data.csv")
    parser.add_argument("--days", type=int, default=1095)
    args = parser.parse_args()

    start_date = date(2023, 1, 1)
    rows = generate_series(args.days, start_date)

    output_path = Path(__file__).parent / args.output
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["date", "day_of_week", "complaint_count"])
        writer.writeheader()
        writer.writerows(rows)

    avg_count = sum(r["complaint_count"] for r in rows) / len(rows)
    print(f"Generated {len(rows)} days -> {output_path} (avg daily complaints: {avg_count:.1f})")


if __name__ == "__main__":
    main()
