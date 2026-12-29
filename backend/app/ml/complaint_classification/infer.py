"""
Inference wrapper for the complaint classification model.

Automatically prefers the fine-tuned DistilBERT transformer checkpoint
(`model.pt`) when present, and otherwise loads the locally trained
TF-IDF + LogisticRegression NLP pipeline (`nlp_pipeline.joblib`) built
on `datasets/complaint_classification/processed/`.
"""

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore
from app.ml.common.base_model import BaseInferenceModel
from app.ml.common.text_utils import clean_text
from app.ml.complaint_classification.model import build_model

logger = get_logger(__name__)

_CONFIG_PATH = Path(__file__).parent / "config.yaml"


class ComplaintClassificationModel(BaseInferenceModel):
    """Lazy-loaded complaint classifier (DistilBERT or TF-IDF + LogisticRegression)."""

    def __init__(self) -> None:
        self.config: dict[str, Any] = {}
        self.model = None
        self.tokenizer = None
        self.nlp_pipeline = None
        self.label_encoder = None
        self.model_source: str = "unloaded"
        self.device = torch.device("cpu")

    def _load_config(self) -> dict:
        with open(_CONFIG_PATH) as f:
            return yaml.safe_load(f)

    def load(self) -> None:
        self.config = self._load_config()
        store = ArtifactStore(self.config["model_name"])
        nlp_path = store.base_dir / "nlp_pipeline.joblib"

        if store.weights_path.exists():
            from transformers import AutoTokenizer

            metadata = store.load_metadata()
            base_transformer = metadata.get("base_transformer", self.config["base_transformer"])
            num_labels = metadata.get("num_labels", self.config["num_labels"])
            logger.info("Loading complaint classification transformer", extra={"base_transformer": base_transformer})
            self.tokenizer = AutoTokenizer.from_pretrained(base_transformer)
            self.model = build_model(base_transformer, num_labels)
            self.model.load_state_dict(store.load_torch_state(map_location="cpu"))
            self.model.to(self.device)
            self.model.eval()
            self.label_encoder = store.load_object(store.label_encoder_path)
            self.model_source = "distilbert_transformer"
            logger.info("Complaint classification transformer loaded successfully")
            return

        if nlp_path.exists():
            logger.info("Loading complaint classification TF-IDF + LogisticRegression pipeline")
            self.nlp_pipeline = store.load_object(nlp_path)
            self.label_encoder = store.load_object(store.label_encoder_path)
            self.model_source = "tfidf_logreg_nlp"
            logger.info("Complaint classification NLP pipeline loaded successfully")
            return

        raise FileNotFoundError(
            f"No trained artifacts found for '{self.config['model_name']}' in {store.base_dir}. "
            "Run `python -m app.ml.train_nlp_baselines` or `python -m app.ml.complaint_classification.train`."
        )

    def predict(self, text: str, **kwargs: Any) -> dict[str, Any]:
        self.ensure_loaded()
        cleaned = clean_text(text)

        if self.model_source == "tfidf_logreg_nlp":
            probs = self.nlp_pipeline.predict_proba([cleaned])[0]
        else:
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
        predicted_label = str(self.label_encoder.inverse_transform([predicted_idx])[0])
        probabilities = {
            str(label): round(float(probs[i]), 4)
            for i, label in enumerate(self.label_encoder.classes_)
        }

        return {
            "label": predicted_label,
            "confidence": round(float(probs[predicted_idx]), 4),
            "probabilities": probabilities,
            "model_source": self.model_source,
        }


complaint_classification_model = ComplaintClassificationModel()
