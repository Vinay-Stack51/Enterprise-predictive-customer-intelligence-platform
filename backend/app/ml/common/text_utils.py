"""
Shared text preprocessing utilities used by the intent, complaint,
escalation, churn (text features), satisfaction, and severity models.

Kept dependency-light (no spaCy/NLTK download requirements) so every
model's `preprocess.py` can import from here without extra corpora.
"""

import re


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/extra whitespace, and remove non-alphanumeric noise."""
    text = text.lower().strip()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s'?!.,]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def truncate_tokens(text: str, max_tokens: int = 256) -> str:
    """Truncate whitespace-tokenized text to a maximum token count."""
    tokens = text.split()
    if len(tokens) <= max_tokens:
        return text
    return " ".join(tokens[:max_tokens])
