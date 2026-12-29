"""
Deterministic NLP insights utilities:
- Sentiment derivation (Positive / Negative / Neutral) from emotion
  probabilities and text polarity cues.
- Extractive conversation summarization (strictly grounded in input text).
- Customer pain point and complaint theme extraction.

Zero external LLM hallucinations — every extracted phrase and summary
sentence comes directly from the actual conversation transcript.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

_POSITIVE_EMOTIONS = {"satisfaction", "joy"}
_NEGATIVE_EMOTIONS = {"anger", "frustration", "sadness", "fear"}

_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "can", "it", "its", "this",
    "that", "these", "those", "i", "me", "my", "we", "our", "you", "your",
    "he", "she", "they", "their", "them", "about", "into", "over", "after",
    "just", "very", "really", "also", "then", "than", "when", "what", "why",
    "how", "not", "no", "so", "if", "am", "im", "ive", "cant", "dont",
}

_PAIN_POINT_PATTERNS: dict[str, list[str]] = {
    "Billing & Charges": ["overcharg", "charged twice", "wrong balance", "billing", "invoice", "extra fee", "hidden fee", "payment"],
    "Service Outage / Reliability": ["down", "outage", "crash", "freezing", "disconnect", "stuck", "won't load", "not working", "stopped working", "slow"],
    "Delayed / Missing Delivery": ["never arrived", "delayed", "late delivery", "missing delivery", "damaged", "tracking", "shipping", "order"],
    "Support Quality": ["rude", "unprofessional", "three times", "multiple times", "no response", "nobody informed", "waiting", "previous agent", "couldn't help"],
    "Cancellation & Churn Signals": ["cancel", "cancelling", "switch to", "competitor", "leaving", "close my account", "unsubscribe", "termination"],
    "Refund & Reimbursement": ["refund", "money back", "reimbursement", "credit", "dispute"],
    "Account & Access Issues": ["locked out", "login", "log in", "password", "access", "authentication"],
    "Contract & Policy Clarity": ["contract", "terms", "without notice", "without my consent", "cancellation fee", "not explained"],
}

_NEGATIVE_LEXICON = {
    "angry", "furious", "frustrated", "disappointed", "terrible", "awful", "worst",
    "unacceptable", "broken", "failed", "rude", "unprofessional", "cancel", "refund",
    "complaint", "delay", "late", "damaged", "missing", "wrong", "charged", "overcharged",
    "stuck", "crashing", "crash", "outage", "down", "issue", "problem", "error", "worried",
}
_POSITIVE_LEXICON = {
    "thank", "thanks", "great", "awesome", "fantastic", "happy", "pleased", "satisfied",
    "resolved", "fixed", "quick", "helpful", "excellent", "appreciate", "wonderful",
    "perfect", "perfectly", "smooth", "love", "impressed", "good",
}


def derive_sentiment(emotion_result: dict[str, Any], text: str = "") -> dict[str, Any]:
    """
    Map emotion probability distribution + lightweight lexicon cues into
    a three-class sentiment (`Positive`, `Negative`, `Neutral`) with score
    in [-1.0, 1.0].
    """
    probs = emotion_result.get("probabilities", {}) or {}
    pos_mass = sum(float(p) for label, p in probs.items() if label in _POSITIVE_EMOTIONS)
    neg_mass = sum(float(p) for label, p in probs.items() if label in _NEGATIVE_EMOTIONS)
    neutral_mass = float(probs.get("neutral", 0.0))

    # Small lexical check helps resolve edge cases where emotion probabilities are flat
    tokens = re.findall(r"[a-z']+", (text or "").lower())
    pos_hits = sum(1 for t in tokens if t in _POSITIVE_LEXICON)
    neg_hits = sum(1 for t in tokens if t in _NEGATIVE_LEXICON)
    lex_delta = 0.0
    if pos_hits + neg_hits > 0:
        lex_delta = max(-0.2, min(0.2, 0.08 * (pos_hits - neg_hits)))

    score = max(-1.0, min(1.0, (pos_mass - neg_mass) + lex_delta))

    if score >= 0.15 or (pos_mass > neg_mass and pos_mass > neutral_mass and score > 0.05):
        label = "Positive"
        confidence = max(pos_mass, min(0.95, 0.5 + abs(score) / 2))
    elif score <= -0.15 or (neg_mass > pos_mass and neg_mass > neutral_mass and score < -0.05):
        label = "Negative"
        confidence = max(neg_mass, min(0.95, 0.5 + abs(score) / 2))
    else:
        label = "Neutral"
        confidence = max(neutral_mass, min(0.9, 1.0 - abs(score)))

    return {
        "label": label,
        "score": round(float(score), 4),
        "confidence": round(float(min(0.99, max(0.35, confidence))), 4),
        "positive_mass": round(float(pos_mass), 4),
        "negative_mass": round(float(neg_mass), 4),
        "neutral_mass": round(float(neutral_mass), 4),
    }


def _split_sentences(text: str) -> list[str]:
    raw_sentences = re.split(r"(?<=[.!?])\s+|\n+", (text or "").strip())
    return [s.strip() for s in raw_sentences if len(s.strip()) >= 8]


def _tokenize_content(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return [w for w in words if len(w) > 2 and w not in _STOPWORDS]


def summarize_conversation(text: str, max_sentences: int = 2) -> str:
    """
    Generate a concise extractive summary by selecting the highest-salience
    sentences based on normalized term frequency + issue keyword weight.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return "No conversation text available."

    sentences = _split_sentences(cleaned)
    if len(sentences) <= max_sentences:
        return cleaned if len(cleaned) <= 280 else cleaned[:277].rstrip() + "..."

    all_tokens = _tokenize_content(cleaned)
    if not all_tokens:
        return " ".join(sentences[:max_sentences])

    freq = Counter(all_tokens)
    max_freq = max(freq.values()) or 1

    scored: list[tuple[int, float, str]] = []
    for idx, sentence in enumerate(sentences):
        tokens = _tokenize_content(sentence)
        if not tokens:
            continue
        tf_score = sum(freq[t] / max_freq for t in tokens) / math.sqrt(len(tokens))
        issue_boost = sum(0.25 for t in tokens if t in _NEGATIVE_LEXICON)
        # Slightly prefer opening context sentence
        pos_boost = 0.15 if idx == 0 else 0.0
        scored.append((idx, tf_score + issue_boost + pos_boost, sentence))

    if not scored:
        return " ".join(sentences[:max_sentences])

    top = sorted(scored, key=lambda x: x[1], reverse=True)[:max_sentences]
    top_ordered = sorted(top, key=lambda x: x[0])
    return " ".join(s for _, _, s in top_ordered)


def extract_pain_points(
    text: str,
    complaint_category: str | None = None,
    intent: str | None = None,
) -> list[dict[str, str]]:
    """
    Identify specific customer pain points present in the conversation text.
    """
    lowered = (text or "").lower()
    pain_points: list[dict[str, str]] = []

    for theme, cues in _PAIN_POINT_PATTERNS.items():
        matched = [c for c in cues if c in lowered]
        if matched:
            pain_points.append(
                {
                    "theme": theme,
                    "evidence": ", ".join(matched[:3]),
                }
            )

    if not pain_points and complaint_category:
        pain_points.append(
            {
                "theme": complaint_category.replace("_", " ").title(),
                "evidence": f"classified as {complaint_category}",
            }
        )

    if not pain_points and intent in {"cancellation_request", "refund_request", "technical_support", "billing_inquiry"}:
        pain_points.append(
            {
                "theme": intent.replace("_", " ").title(),
                "evidence": f"detected customer intent: {intent}",
            }
        )

    return pain_points[:5]
