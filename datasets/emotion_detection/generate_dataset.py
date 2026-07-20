"""
Synthetic customer-support utterance dataset generator for emotion
detection.

Produces a labeled CSV (`text,label`) covering 7 emotion classes using
templated, slot-filled sentence construction with randomized entities
(product names, issue types, durations, agent names) to create
linguistic variety. This stands in for a real annotated call-transcript
corpus; swap this file's output for real data by producing a CSV with
the same two-column schema and re-running `preprocess.py`.

Usage:
    python generate_dataset.py --output raw_emotion_data.csv --rows-per-class 400
"""

import argparse
import csv
import random
from pathlib import Path

random.seed(42)

PRODUCTS = [
    "the mobile app", "my internet plan", "the billing portal", "your premium subscription",
    "the router you shipped", "my account dashboard", "the new update", "the payment gateway",
    "customer support line", "the delivery tracking system",
]
ISSUES = [
    "keeps crashing", "won't load", "charged me twice", "has been down for three days",
    "is missing my last payment", "logged me out repeatedly", "shows the wrong balance",
    "never arrived", "is stuck on the loading screen", "keeps disconnecting",
]
DURATIONS = ["for two hours", "since yesterday", "for a whole week", "since this morning", "for days now"]
AGENT_NAMES = ["Sarah", "the previous agent", "your team", "someone on chat", "your technician"]

TEMPLATES = {
    "anger": [
        "This is absolutely unacceptable, {product} {issue} {duration} and nobody has fixed it!",
        "I am furious, I've called three times about {product} and it still {issue}.",
        "Fix this right now, {product} {issue} and I'm done being patient.",
        "I can't believe {agent} told me it was resolved when {product} clearly {issue}.",
        "This is the worst service I've ever experienced, {product} {issue} {duration}.",
    ],
    "frustration": [
        "I'm getting really frustrated, {product} {issue} {duration} and I keep getting the runaround.",
        "Why does {product} always {issue}? I've tried everything and nothing works.",
        "I've explained this three times already, {product} still {issue}.",
        "It's frustrating that {agent} couldn't help, and {product} still {issue}.",
        "I don't understand why {product} {issue} {duration} despite multiple complaints.",
    ],
    "sadness": [
        "I'm really disappointed, I expected better and {product} {issue}.",
        "It's sad that after being a loyal customer, {product} still {issue}.",
        "I feel let down, {agent} promised a fix but {product} {issue}.",
        "Honestly this makes me want to give up, {product} {issue} {duration}.",
        "I was really hoping this would work out, but {product} {issue}.",
    ],
    "fear": [
        "I'm worried that {product} {issue} means my data isn't safe.",
        "This is scary, I think someone charged my card because {product} {issue}.",
        "I'm concerned {product} {issue} could mean my account was compromised.",
        "I'm anxious about this, what if {product} {issue} again next month?",
        "I'm nervous this will keep happening, {product} {issue} {duration}.",
    ],
    "neutral": [
        "I'm calling to ask a question about {product}.",
        "Can you confirm the status of {product} for my account?",
        "I noticed {product} {issue}, can you look into it?",
        "Could you walk me through how {product} works?",
        "I'd like some information regarding {product}.",
    ],
    "satisfaction": [
        "Thanks for sorting that out, {product} works fine now.",
        "I appreciate {agent} helping me resolve the issue with {product}.",
        "That was quick, {product} is working as expected again.",
        "Good, the problem with {product} seems to be fixed now.",
        "I'm satisfied with how {agent} handled my issue about {product}.",
    ],
    "joy": [
        "Wow, thank you so much, {agent} fixed {product} faster than I expected!",
        "I'm thrilled, {product} works perfectly now, great job!",
        "This made my day, {agent} was amazing resolving {product}.",
        "Fantastic support, {product} is finally working and I couldn't be happier.",
        "I'm so happy with this resolution, thanks for fixing {product} so quickly!",
    ],
}


def _fill(template: str) -> str:
    return template.format(
        product=random.choice(PRODUCTS),
        issue=random.choice(ISSUES),
        duration=random.choice(DURATIONS),
        agent=random.choice(AGENT_NAMES),
    )


def generate(rows_per_class: int) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for label, templates in TEMPLATES.items():
        for _ in range(rows_per_class):
            template = random.choice(templates)
            text = _fill(template)
            rows.append((text, label))
    random.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic emotion detection dataset")
    parser.add_argument("--output", type=str, default="raw_emotion_data.csv")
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
