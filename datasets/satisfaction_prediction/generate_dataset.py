"""
Synthetic tabular dataset generator for customer satisfaction
prediction (regression, CSAT scale 1.0-5.0).

Generates call outcome features and labels them with a continuous
satisfaction score using a weighted linear combination plus noise, so
long resolution times, high emotion intensity, escalations, and high
complaint severity genuinely correlate with lower satisfaction.

Usage:
    python generate_dataset.py --output raw_satisfaction_data.csv --rows 6000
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

SEVERITY_PENALTY = {"low": 0.0, "medium": 0.3, "high": 0.7, "critical": 1.3}
TIER_BONUS = {"standard": 0.0, "premium": 0.15, "enterprise": 0.3}


def generate_row() -> dict:
    intent = random.choice(INTENTS)
    complaint_severity = random.choice(COMPLAINT_SEVERITIES)
    account_tier = random.choice(ACCOUNT_TIERS)

    emotion_intensity = round(random.betavariate(2, 3), 3)
    sentiment_score = round(random.uniform(-1, 1), 3)
    resolution_time_minutes = max(1.0, round(random.gauss(40, 25), 1))
    escalated = random.choices([0, 1], weights=[80, 20])[0]
    agent_seniority_months = random.randint(1, 120)
    previous_interactions_count = random.randint(0, 15)

    base_score = 4.2
    resolution_penalty = -0.012 * resolution_time_minutes
    emotion_penalty = -1.4 * emotion_intensity
    sentiment_bonus = 0.6 * sentiment_score
    escalation_penalty = -0.9 * escalated
    severity_penalty = -SEVERITY_PENALTY[complaint_severity]
    tier_bonus = TIER_BONUS[account_tier]
    experience_bonus = 0.003 * agent_seniority_months
    repeat_contact_penalty = -0.05 * previous_interactions_count

    expected_score = (
        base_score + resolution_penalty + emotion_penalty + sentiment_bonus
        + escalation_penalty + severity_penalty + tier_bonus
        + experience_bonus + repeat_contact_penalty
    )
    noise = random.gauss(0, 0.35)
    satisfaction_score = min(5.0, max(1.0, round(expected_score + noise, 2)))

    return {
        "intent": intent,
        "complaint_severity": complaint_severity,
        "account_tier": account_tier,
        "emotion_intensity": emotion_intensity,
        "sentiment_score": sentiment_score,
        "resolution_time_minutes": resolution_time_minutes,
        "escalated": escalated,
        "agent_seniority_months": agent_seniority_months,
        "previous_interactions_count": previous_interactions_count,
        "satisfaction_score": satisfaction_score,
    }


def generate(num_rows: int) -> list[dict]:
    return [generate_row() for _ in range(num_rows)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic satisfaction prediction dataset")
    parser.add_argument("--output", type=str, default="raw_satisfaction_data.csv")
    parser.add_argument("--rows", type=int, default=6000)
    args = parser.parse_args()

    rows = generate(args.rows)
    output_path = Path(__file__).parent / args.output
    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    avg_score = sum(r["satisfaction_score"] for r in rows) / len(rows)
    print(f"Generated {len(rows)} rows -> {output_path} (avg CSAT: {avg_score:.2f})")


if __name__ == "__main__":
    main()
