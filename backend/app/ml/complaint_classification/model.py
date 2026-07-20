"""
Complaint classification model definition.

Wraps `AutoModelForSequenceClassification` for 7-class complaint
category classification.
"""

from transformers import AutoConfig, AutoModelForSequenceClassification


def build_model(base_transformer: str, num_labels: int) -> AutoModelForSequenceClassification:
    """Construct a sequence classification model from a pretrained transformer backbone."""
    config = AutoConfig.from_pretrained(base_transformer, num_labels=num_labels)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_transformer, config=config
    )
    return model
