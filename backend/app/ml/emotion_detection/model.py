"""
Emotion detection model definition.

Wraps `AutoModelForSequenceClassification` — a pretrained transformer
encoder (e.g. DistilBERT) with a linear classification head — as the
architecture for 7-class emotion classification.
"""

from transformers import AutoConfig, AutoModelForSequenceClassification


def build_model(base_transformer: str, num_labels: int) -> AutoModelForSequenceClassification:
    """
    Construct a sequence classification model from a pretrained transformer
    backbone, replacing its head with a fresh `num_labels`-way classifier.
    """
    config = AutoConfig.from_pretrained(base_transformer, num_labels=num_labels)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_transformer, config=config
    )
    return model
