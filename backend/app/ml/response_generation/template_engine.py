"""
Template engine for AI-assisted customer response generation.

Given the intent, dominant emotion, complaint severity, escalation
status, and estimated resolution time (all sourced from upstream ML
predictions), selects an appropriate response template and fills its
placeholders. Template *selection* is deterministic given identical
inputs (hash-based variant selection), so responses are reproducible
and auditable rather than randomly varying between identical calls.
"""

from pathlib import Path
from typing import Any
import hashlib

import yaml

_CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_templates() -> dict[str, Any]:
    with open(_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _select_variant(variants: list[str], seed_key: str) -> str:
    """
    Deterministically pick one of several template variants for a given
    seed key. Uses `hashlib` (not the builtin `hash()`) because Python
    randomizes string hash values per-process by default (PYTHONHASHSEED),
    which would make template selection non-reproducible across runs.
    """
    digest = hashlib.sha256(seed_key.encode("utf-8")).hexdigest()
    index = int(digest, 16) % len(variants)
    return variants[index]


def resolve_tone(emotion_label: str, config: dict[str, Any]) -> str:
    """Map a raw emotion label to a coarse tone bucket (distressed/neutral/positive)."""
    return config["emotion_to_tone"].get(emotion_label, "neutral")


def generate_response_text(
    intent: str,
    emotion_label: str,
    estimated_minutes: float,
    severity: str | None = None,
    escalated: bool = False,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build a grounded, template-based customer response.

    Args:
        intent: predicted intent label (e.g. "billing_inquiry").
        emotion_label: predicted dominant emotion label (e.g. "frustration").
        estimated_minutes: predicted resolution time in minutes.
        severity: predicted complaint severity, if applicable.
        escalated: whether the call has been flagged for escalation.
        config: pre-loaded template config (loaded from `config.yaml` if omitted).

    Returns:
        dict with keys: `response_text`, `tone`, `template_intent_used`.
    """
    config = config or load_templates()

    tone = resolve_tone(emotion_label, config)
    intent_templates = config["templates"].get(intent, config["templates"]["general_inquiry"])
    template_intent_used = intent if intent in config["templates"] else "general_inquiry"

    variants = intent_templates.get(tone) or intent_templates.get("neutral")
    seed_key = f"{intent}:{tone}:{severity}:{round(estimated_minutes)}"
    template = _select_variant(variants, seed_key)

    response_text = template.format(estimated_minutes=max(1, round(estimated_minutes)))

    if severity in ("high", "critical"):
        response_text += config["severity_urgency_clause"].get(severity, "")

    if escalated:
        response_text += config["escalation_clause"]

    return {
        "response_text": response_text.strip(),
        "tone": tone,
        "template_intent_used": template_intent_used,
    }
