"""
Synthetic tabular dataset generator for customer churn prediction.

Generates customer-level relationship features and labels them using a
logistic function of weighted, normalized features plus noise — churn
genuinely correlates with low tenure, low satisfaction, high complaint/
escalation history, long inactivity, and payment delays.

Usage:
    python generate_dataset.py --output raw_churn_data.csv --rows 6000
"""

import argparse
import csv
import math
import random
from pathlib import Path

random.seed(42)

ACCOUNT_TIERS = ["standard", "premium", "enterprise"]
CONTRACT_TYPES = ["monthly", "annual", "multi_year"]

TIER_WEIGHT = {"standard": 0.0, "premium": -0.2, "enterprise": -0.4}
CONTRACT_WEIGHT = {"monthly": 0.5, "annual": 0.0, "multi_year": -0.4}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def generate_row() -> dict:
    tenure_months = random.randint(1, 96)
    account_tier = random.choice(ACCOUNT_TIERS)
    lifetime_value = round(random.uniform(50, 45000), 2)
    complaint_count_last_90_days = random.choices([0, 1, 2, 3, 4, 5], weights=[45, 25, 15, 8, 4, 3])[0]
    avg_satisfaction_score = round(random.uniform(1.0, 5.0), 2)
    escalation_count_last_90_days = random.choices([0, 1, 2, 3], weights=[60, 25, 10, 5])[0]
    support_call_frequency = random.randint(0, 20)
    days_since_last_interaction = random.randint(0, 180)
    contract_type = random.choice(CONTRACT_TYPES)
    payment_delay_count = random.choices([0, 1, 2, 3, 4], weights=[55, 20, 12, 8, 5])[0]

    logit = (
        -1.5
        - 0.02 * tenure_months
        + TIER_WEIGHT[account_tier]
        + CONTRACT_WEIGHT[contract_type]
        + 0.35 * complaint_count_last_90_days
        - 0.55 * (avg_satisfaction_score - 3.0)
        + 0.45 * escalation_count_last_90_days
        + 0.015 * days_since_last_interaction
        + 0.4 * payment_delay_count
        - 0.03 * support_call_frequency
        + random.gauss(0, 0.5)
    )
    churn_probability = _sigmoid(logit)
    churned = 1 if random.random() < churn_probability else 0

    return {
        "tenure_months": tenure_months,
        "account_tier": account_tier,
        "lifetime_value": lifetime_value,
        "complaint_count_last_90_days": complaint_count_last_90_days,
        "avg_satisfaction_score": avg_satisfaction_score,
        "escalation_count_last_90_days": escalation_count_last_90_days,
        "support_call_frequency": support_call_frequency,
        "days_since_last_interaction": days_since_last_interaction,
        "contract_type": contract_type,
        "payment_delay_count": payment_delay_count,
        "churned": churned,
    }


def generate(num_rows: int) -> list[dict]:
    return [generate_row() for _ in range(num_rows)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic churn prediction dataset")
    parser.add_argument("--output", type=str, default="raw_churn_data.csv")
    parser.add_argument("--rows", type=int, default=6000)
    args = parser.parse_args()

    rows = generate(args.rows)
    output_path = Path(__file__).parent / args.output
    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    positive_rate = sum(r["churned"] for r in rows) / len(rows)
    print(f"Generated {len(rows)} rows -> {output_path} (churn rate: {positive_rate:.2%})")


if __name__ == "__main__":
    main()
