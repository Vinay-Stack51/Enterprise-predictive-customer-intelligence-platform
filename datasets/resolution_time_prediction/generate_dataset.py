"""
Synthetic tabular dataset generator for resolution time prediction
(regression).

Generates call/customer features and labels them with a continuous
resolution time (in minutes) using a weighted linear combination of
features plus noise, so harder issues, higher severity, and junior
agents genuinely correlate with longer resolution times.

Usage:
    python generate_dataset.py --output raw_resolution_time_data.csv --rows 6000
"""

import argparse
import csv
import random
from pathlib import Path

random.seed(42)

INTENTS = [
    "billing_inquiry", "technical_support", "cancellation_request",
    "refund_request", "account_access", "complaint",
]
COMPLAINT_SEVERITIES = ["low", "medium", "high", "critical"]
ACCOUNT_TIERS = ["standard", "premium", "enterprise"]
CHANNELS = ["phone", "voip", "uploaded_audio"]

SEVERITY_WEIGHT = {"low": 0.0, "medium": 8.0, "high": 20.0, "critical": 40.0}
INTENT_BASE_MINUTES = {
    "billing_inquiry": 8.0,
    "technical_support": 22.0,
    "cancellation_request": 12.0,
    "refund_request": 10.0,
    "account_access": 6.0,
    "complaint": 18.0,
}
TIER_ADJUSTMENT = {"standard": 0.0, "premium": -2.0, "enterprise": -4.0}


def generate_row() -> dict:
    intent = random.choice(INTENTS)
    complaint_severity = random.choice(COMPLAINT_SEVERITIES)
    account_tier = random.choice(ACCOUNT_TIERS)
    channel = random.choice(CHANNELS)

    emotion_intensity = round(random.betavariate(2, 3), 3)
    agent_seniority_months = random.randint(1, 120)
    previous_interactions_count = random.randint(0, 15)
    issue_complexity_score = round(random.uniform(0, 10), 2)

    base = INTENT_BASE_MINUTES[intent]
    severity_add = SEVERITY_WEIGHT[complaint_severity]
    tier_adj = TIER_ADJUSTMENT[account_tier]
    experience_reduction = -0.08 * agent_seniority_months  # more experienced -> faster
    complexity_add = 2.2 * issue_complexity_score
    emotion_add = 6.0 * emotion_intensity
    repeat_contact_add = 1.2 * previous_interactions_count

    expected_minutes = (
        base + severity_add + tier_adj + experience_reduction
        + complexity_add + emotion_add + repeat_contact_add
    )
    noise = random.gauss(0, 4.0)
    resolution_time_minutes = max(1.0, round(expected_minutes + noise, 2))

    return {
        "intent": intent,
        "complaint_severity": complaint_severity,
        "account_tier": account_tier,
        "channel": channel,
        "emotion_intensity": emotion_intensity,
        "agent_seniority_months": agent_seniority_months,
        "previous_interactions_count": previous_interactions_count,
        "issue_complexity_score": issue_complexity_score,
        "resolution_time_minutes": resolution_time_minutes,
    }


def generate(num_rows: int) -> list[dict]:
    return [generate_row() for _ in range(num_rows)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic resolution time dataset")
    parser.add_argument("--output", type=str, default="raw_resolution_time_data.csv")
    parser.add_argument("--rows", type=int, default=6000)
    args = parser.parse_args()

    rows = generate(args.rows)
    output_path = Path(__file__).parent / args.output
    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    avg_minutes = sum(r["resolution_time_minutes"] for r in rows) / len(rows)
    print(f"Generated {len(rows)} rows -> {output_path} (avg resolution time: {avg_minutes:.1f} min)")


if __name__ == "__main__":
    main()
