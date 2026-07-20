"""
Synthetic customer-support utterance dataset generator for intent
classification.

Produces a labeled CSV (`text,label`) covering 8 intent classes using
templated, slot-filled sentence construction. Swap this file's output
for a real annotated call-transcript corpus (same `text,label` schema)
when available.

Usage:
    python generate_dataset.py --output raw_intent_data.csv --rows-per-class 400
"""

import argparse
import csv
import random
from pathlib import Path

random.seed(42)

PRODUCTS = [
    "my subscription", "the premium plan", "my account", "the mobile app",
    "my internet service", "the last invoice", "my order", "the router",
]
DURATIONS = ["this month", "last week", "for the past billing cycle", "recently", "today"]

TEMPLATES = {
    "billing_inquiry": [
        "Why was I charged extra on {product} {duration}?",
        "Can you explain the charges on {product}?",
        "I have a question about the invoice for {product}.",
        "My bill for {product} seems higher than usual {duration}.",
        "Can you break down the fees on {product}?",
    ],
    "technical_support": [
        "{product} isn't working, can you help me troubleshoot?",
        "I'm having a technical issue with {product}.",
        "{product} keeps freezing and I don't know why.",
        "Can you help me fix an error with {product}?",
        "I need technical assistance setting up {product}.",
    ],
    "cancellation_request": [
        "I want to cancel {product} {duration}.",
        "Please cancel my subscription to {product}.",
        "How do I close {product} permanently?",
        "I'd like to terminate {product} as soon as possible.",
        "Can you help me cancel {product}?",
    ],
    "refund_request": [
        "I'd like a refund for {product} {duration}.",
        "Can I get my money back for {product}?",
        "I was overcharged for {product} and want a refund.",
        "Please process a refund on {product}.",
        "I want reimbursement for {product}.",
    ],
    "account_access": [
        "I can't log into {product}, can you help?",
        "I forgot my password for {product}.",
        "My account for {product} got locked {duration}.",
        "I need to reset access to {product}.",
        "I'm locked out of {product} and need help getting back in.",
    ],
    "general_inquiry": [
        "Can you tell me more about {product}?",
        "What are the features included with {product}?",
        "I have a general question about {product}.",
        "How does {product} work exactly?",
        "Could you provide some information on {product}?",
    ],
    "feature_request": [
        "It would be great if {product} supported more customization.",
        "Can you add a new feature to {product}?",
        "I wish {product} had better integration options.",
        "Please consider adding dark mode to {product}.",
        "I'd love to see {product} support offline mode.",
    ],
    "complaint": [
        "I'm not happy with {product}, it hasn't worked well {duration}.",
        "I want to file a complaint about {product}.",
        "The service quality of {product} has been poor {duration}.",
        "I'm disappointed with how {product} has performed {duration}.",
        "I need to report an ongoing problem with {product}.",
    ],
}


def _fill(template: str) -> str:
    return template.format(product=random.choice(PRODUCTS), duration=random.choice(DURATIONS))


def generate(rows_per_class: int) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for label, templates in TEMPLATES.items():
        for _ in range(rows_per_class):
            text = _fill(random.choice(templates))
            rows.append((text, label))
    random.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic intent classification dataset")
    parser.add_argument("--output", type=str, default="raw_intent_data.csv")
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
