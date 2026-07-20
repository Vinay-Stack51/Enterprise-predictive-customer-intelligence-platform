"""
Inference wrapper for the complaint classification model.

Implements `BaseInferenceModel`. Lazily loads fine-tuned weights,
tokenizer, and label encoder once per process, and exposes `predict`
returning the predicted complaint category, full probability
distribution, and confidence score. The `label` output maps directly
to `Complaint.category` in the database schema.
"""

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from transformers import AutoTokenizer

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore
from app.ml.common.base_model import BaseInferenceModel
from app.ml.common.text_utils import clean_text
from app.ml.complaint_classification.model import build_model

logger = get_logger(__name__)

_CONFIG_PATH = Path(__file__).parent / "config.yaml"


class ComplaintClassificationModel(BaseInferenceModel):
    """Lazy-loaded fine-tuned transformer classifier for complaint category classification."""

    def __init__(self) -> None:
        self.config: dict[str, Any] = {}
        self.model = None
        self.tokenizer = None
        self.label_encoder = None
        self.device = torch.device("cpu")

    def _load_config(self) -> dict:
        with open(_CONFIG_PATH) as f:
            return yaml.safe_load(f)

    def load(self) -> None:
        self.config = self._load_config()
        store = ArtifactStore(self.config["model_name"])
        metadata = store.load_metadata()
        base_transformer = metadata.get("base_transformer", self.config["base_transformer"])
        num_labels = metadata.get("num_labels", self.config["num_labels"])

        logger.info("Loading complaint classification model", extra={"base_transformer": base_transformer})

        self.tokenizer = AutoTokenizer.from_pretrained(base_transformer)
        self.model = build_model(base_transformer, num_labels)
        self.model.load_state_dict(store.load_torch_state(map_location="cpu"))
        self.model.to(self.device)
        self.model.eval()
        self.label_encoder = store.load_object(store.label_encoder_path)

        logger.info("Complaint classification model loaded successfully")

    def predict(self, text: str, **kwargs: Any) -> dict[str, Any]:
        """
        Predict the complaint category for a piece of customer text.

        Returns:
            dict with keys: `label`, `confidence`, `probabilities` (per-class dict).
        """
        self.ensure_loaded()

        cleaned = clean_text(text)
        max_length = self.config.get("max_sequence_length", 64)
        encoding = self.tokenizer(
            cleaned,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**encoding)
            probs = F.softmax(outputs.logits, dim=-1).squeeze(0).cpu().numpy()

        predicted_idx = int(probs.argmax())
        predicted_label = self.label_encoder.inverse_transform([predicted_idx])[0]
        probabilities = {
            label: float(probs[i]) for i, label in enumerate(self.label_encoder.classes_)
        }

        return {
            "label": predicted_label,
            "confidence": float(probs[predicted_idx]),
            "probabilities": probabilities,
        }


# Module-level singleton so weights are loaded once per process.
complaint_classification_model = ComplaintClassificationModel()
