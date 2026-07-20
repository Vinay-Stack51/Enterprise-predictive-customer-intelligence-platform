"""
Synthetic tabular dataset generator for issue severity prediction
(4-class classification: low, medium, high, critical).

Generates call/complaint features and computes a continuous "severity
score" from a weighted combination of features plus noise, then buckets
it into 4 ordinal classes via fixed thresholds — so higher emotion
intensity, urgency language, and repeat complaint/escalation history
genuinely push toward higher severity classes.

Usage:
    python generate_dataset.py --output raw_severity_data.csv --rows 6000
"""

import argparse
import csv
import random
from pathlib import Path

random.seed(42)

COMPLAINT_CATEGORIES = [
    "billing_dispute", "service_quality", "product_defect", "delivery_issue",
    "staff_behavior", "communication_failure", "contract_terms",
]
INTENTS = [
    "billing_inquiry", "technical_support", "cancellation_request",
    "refund_request", "account_access", "complaint",
]
ACCOUNT_TIERS = ["standard", "premium", "enterprise"]

SEVERITY_THRESHOLDS = [0.30, 0.39, 0.48]  # calibrated to ~quartiles of the raw score distribution
SEVERITY_LABELS = ["low", "medium", "high", "critical"]


def _bucket(score: float) -> str:
    for idx, threshold in enumerate(SEVERITY_THRESHOLDS):
        if score < threshold:
            return SEVERITY_LABELS[idx]
    return SEVERITY_LABELS[-1]


def generate_row() -> dict:
    complaint_category = random.choice(COMPLAINT_CATEGORIES)
    intent = random.choice(INTENTS)
    account_tier = random.choice(ACCOUNT_TIERS)

    emotion_intensity = round(random.betavariate(2, 3), 3)
    sentiment_score = round(random.uniform(-1, 1), 3)
    previous_complaints_count = random.choices([0, 1, 2, 3, 4, 5], weights=[45, 25, 14, 8, 5, 3])[0]
    previous_escalations_count = random.choices([0, 1, 2, 3], weights=[60, 25, 10, 5])[0]
    keyword_urgency_score = round(random.betavariate(2, 4), 3)  # 0-1, simulated NLP urgency signal

    category_weight = {
        "billing_dispute": 0.15,
        "service_quality": 0.1,
        "product_defect": 0.3,
        "delivery_issue": 0.15,
        "staff_behavior": 0.25,
        "communication_failure": 0.1,
        "contract_terms": 0.2,
    }[complaint_category]

    raw_score = (
        0.30 * emotion_intensity
        + 0.15 * (1.0 - (sentiment_score + 1) / 2.0)  # more negative sentiment -> higher score
        + 0.15 * min(previous_complaints_count / 5.0, 1.0)
        + 0.15 * min(previous_escalations_count / 3.0, 1.0)
        + 0.25 * keyword_urgency_score
        + category_weight * 0.3
        + random.gauss(0, 0.08)
    )
    severity_score = min(1.0, max(0.0, raw_score))
    severity = _bucket(severity_score)

    return {
        "complaint_category": complaint_category,
        "intent": intent,
        "account_tier": account_tier,
        "emotion_intensity": emotion_intensity,
        "sentiment_score": sentiment_score,
        "previous_complaints_count": previous_complaints_count,
        "previous_escalations_count": previous_escalations_count,
        "keyword_urgency_score": keyword_urgency_score,
        "severity": severity,
    }


def generate(num_rows: int) -> list[dict]:
    return [generate_row() for _ in range(num_rows)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic issue severity dataset")
    parser.add_argument("--output", type=str, default="raw_severity_data.csv")
    parser.add_argument("--rows", type=int, default=6000)
    args = parser.parse_args()

    rows = generate(args.rows)
    output_path = Path(__file__).parent / args.output
    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    from collections import Counter

    counts = Counter(r["severity"] for r in rows)
    print(f"Generated {len(rows)} rows -> {output_path}")
    print(f"Class distribution: {dict(counts)}")


if __name__ == "__main__":
    main()
