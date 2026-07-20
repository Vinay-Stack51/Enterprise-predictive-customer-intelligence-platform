"""
Synthetic tabular dataset generator for escalation prediction.

Generates realistic customer-call feature vectors and labels them using
a logistic function of weighted, normalized features plus noise — so
the resulting `escalated` label genuinely correlates with emotion
intensity, complaint severity, prior escalation history, and call
duration, giving the downstream classifier real signal to learn (as
opposed to purely random labels).

Usage:
    python generate_dataset.py --output raw_escalation_data.csv --rows 6000
"""

import argparse
import csv
import random
from pathlib import Path

random.seed(42)

ACCOUNT_TIERS = ["standard", "premium", "enterprise"]
COMPLAINT_SEVERITIES = ["low", "medium", "high", "critical"]
INTENTS = [
    "billing_inquiry", "technical_support", "cancellation_request",
    "refund_request", "account_access", "complaint",
]
AGENT_SENIORITY = ["junior", "mid", "senior"]

SEVERITY_WEIGHT = {"low": 0.0, "medium": 0.3, "high": 0.6, "critical": 1.0}
SENIORITY_WEIGHT = {"junior": 0.0, "mid": 0.4, "senior": 0.8}
TIER_WEIGHT = {"standard": 0.0, "premium": 0.3, "enterprise": 0.5}


def _sigmoid(x: float) -> float:
    import math

    return 1.0 / (1.0 + math.exp(-x))


def generate_row() -> dict:
    tenure_months = random.randint(0, 120)
    account_tier = random.choice(ACCOUNT_TIERS)
    lifetime_value = round(random.uniform(100, 50000), 2)
    emotion_intensity = round(random.betavariate(2, 3), 3)  # skewed toward lower values
    sentiment_score = round(random.uniform(-1, 1), 3)
    complaint_severity = random.choice(COMPLAINT_SEVERITIES)
    call_duration_seconds = random.randint(30, 3600)
    previous_escalations_count = random.choices(
        [0, 1, 2, 3, 4, 5], weights=[50, 25, 12, 7, 4, 2]
    )[0]
    intent = random.choice(INTENTS)
    agent_seniority = random.choice(AGENT_SENIORITY)

    # Weighted logit combining normalized signals; higher emotion intensity,
    # severity, duration, and repeat-escalation history push toward escalation.
    # More senior agents slightly reduce escalation likelihood.
    logit = (
        -2.2
        + 2.8 * emotion_intensity
        + 2.2 * SEVERITY_WEIGHT[complaint_severity]
        + 0.5 * (call_duration_seconds / 3600)
        + 0.6 * (previous_escalations_count / 5)
        - 0.9 * SENIORITY_WEIGHT[agent_seniority]
        - 0.5 * (sentiment_score)
        + 0.3 * (1 if intent == "complaint" else 0)
        + random.gauss(0, 0.4)
    )
    escalation_probability = _sigmoid(logit)
    escalated = 1 if random.random() < escalation_probability else 0

    return {
        "tenure_months": tenure_months,
        "account_tier": account_tier,
        "lifetime_value": lifetime_value,
        "emotion_intensity": emotion_intensity,
        "sentiment_score": sentiment_score,
        "complaint_severity": complaint_severity,
        "call_duration_seconds": call_duration_seconds,
        "previous_escalations_count": previous_escalations_count,
        "intent": intent,
        "agent_seniority": agent_seniority,
        "escalated": escalated,
    }


def generate(num_rows: int) -> list[dict]:
    return [generate_row() for _ in range(num_rows)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic escalation prediction dataset")
    parser.add_argument("--output", type=str, default="raw_escalation_data.csv")
    parser.add_argument("--rows", type=int, default=6000)
    args = parser.parse_args()

    rows = generate(args.rows)
    output_path = Path(__file__).parent / args.output
    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    positive_rate = sum(r["escalated"] for r in rows) / len(rows)
    print(f"Generated {len(rows)} rows -> {output_path} (positive rate: {positive_rate:.2%})")


if __name__ == "__main__":
    main()
