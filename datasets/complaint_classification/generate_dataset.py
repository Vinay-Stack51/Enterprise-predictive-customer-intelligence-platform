"""
Synthetic customer-support complaint dataset generator for complaint
category classification.

Produces a labeled CSV (`text,label`) covering 7 complaint categories.
Swap this file's output for a real annotated complaint corpus (same
`text,label` schema) when available.

Usage:
    python generate_dataset.py --output raw_complaint_data.csv --rows-per-class 400
"""

import argparse
import csv
import random
from pathlib import Path

random.seed(42)

PRODUCTS = ["my order", "the subscription", "my last delivery", "the service", "my invoice", "the technician visit"]
DURATIONS = ["last week", "this month", "for days", "twice now", "again"]
STAFF = ["the agent", "your representative", "the technician", "customer service"]

TEMPLATES = {
    "billing_dispute": [
        "I was charged incorrectly on {product} {duration}.",
        "There's a billing error with {product}, I was overcharged.",
        "My invoice for {product} doesn't match what I agreed to.",
        "I keep seeing duplicate charges on {product}.",
        "The pricing for {product} changed without notice {duration}.",
    ],
    "service_quality": [
        "The overall quality of {product} has been poor {duration}.",
        "I'm unhappy with how {product} was handled {duration}.",
        "The service standard for {product} has really dropped.",
        "{product} did not meet the quality I was promised.",
        "I expected much better service regarding {product}.",
    ],
    "product_defect": [
        "{product} arrived damaged and doesn't work properly.",
        "There's a defect with {product} that needs replacing.",
        "{product} stopped working within days of receiving it.",
        "I received a faulty unit for {product}.",
        "{product} has a manufacturing defect I need fixed.",
    ],
    "delivery_issue": [
        "{product} never arrived even though it was marked as delivered.",
        "{product} was delayed by over a week with no updates.",
        "I received the wrong item for {product}.",
        "{product} arrived at the wrong address entirely.",
        "The delivery for {product} was significantly delayed {duration}.",
    ],
    "staff_behavior": [
        "{staff} was rude to me while discussing {product}.",
        "I felt disrespected by {staff} regarding {product}.",
        "{staff} refused to help me resolve {product}.",
        "{staff} was unprofessional when I called about {product}.",
        "I want to report poor conduct by {staff} about {product}.",
    ],
    "communication_failure": [
        "Nobody informed me about changes to {product}.",
        "I never received any updates about {product} {duration}.",
        "{staff} promised a callback about {product} that never came.",
        "Communication about {product} has been extremely poor.",
        "I was never notified about the status of {product}.",
    ],
    "contract_terms": [
        "The terms for {product} were not explained clearly upfront.",
        "I was not told about the cancellation fees for {product}.",
        "The contract for {product} changed without my consent.",
        "Hidden clauses in {product}'s agreement were never disclosed.",
        "I feel misled about the terms attached to {product}.",
    ],
}


def _fill(template: str) -> str:
    return template.format(
        product=random.choice(PRODUCTS),
        duration=random.choice(DURATIONS),
        staff=random.choice(STAFF),
    )


def generate(rows_per_class: int) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for label, templates in TEMPLATES.items():
        for _ in range(rows_per_class):
            text = _fill(random.choice(templates))
            rows.append((text, label))
    random.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic complaint classification dataset")
    parser.add_argument("--output", type=str, default="raw_complaint_data.csv")
    parser.add_argument("--rows-per-class", type=int, default=400)
    args = parser.parse_args()

    rows = generate(args.rows_per_class)
    output_path = Path(__file__).parent / args.output
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(rows)

    print(f"Generated {len(rows)} rows across {len(TEMPLATES)} classes -> {output_path}")


if __name__ == "__main__":
    main()
