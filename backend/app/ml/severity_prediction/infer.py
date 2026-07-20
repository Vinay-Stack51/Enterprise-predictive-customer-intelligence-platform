"""
Inference wrapper for the severity prediction model.

Implements `BaseInferenceModel`. Accepts a dict of raw feature values,
applies the persisted `ColumnTransformer`, and returns the predicted
severity label (mapping directly to `Complaint.severity`), full class
probability distribution, and confidence score.
"""

from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore
from app.ml.common.base_model import BaseInferenceModel
from app.ml.severity_prediction.model import build_model

logger = get_logger(__name__)

_CONFIG_PATH = Path(__file__).parent / "config.yaml"


class SeverityPredictionModel(BaseInferenceModel):
    """Lazy-loaded tabular MLP classifier predicting 4-class issue severity."""

    def __init__(self) -> None:
        self.config: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        self.model = None
        self.preprocessor = None
        self.label_encoder = None
        self.device = torch.device("cpu")

    def _load_config(self) -> dict:
        with open(_CONFIG_PATH) as f:
            return yaml.safe_load(f)

    def load(self) -> None:
        self.config = self._load_config()
        store = ArtifactStore(self.config["model_name"])
        self.metadata = store.load_metadata()

        logger.info("Loading severity prediction model", extra={"input_dim": self.metadata.get("input_dim")})

        self.model = build_model(
            self.metadata["input_dim"],
            self.metadata["num_labels"],
            self.metadata.get("hidden_dims", self.config["hidden_dims"]),
            self.metadata.get("dropout", self.config["dropout"]),
        )
        self.model.load_state_dict(store.load_torch_state(map_location="cpu"))
        self.model.to(self.device)
        self.model.eval()
        self.preprocessor = store.load_object(store.preprocessor_path)
        self.label_encoder = store.load_object(store.label_encoder_path)

        logger.info("Severity prediction model loaded successfully")

    def predict(self, features: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """
        Predict issue severity from a dict of raw feature values.

        Returns:
            dict with keys: `label` (one of low/medium/high/critical),
            `confidence`, `probabilities` (per-class dict).
        """
        self.ensure_loaded()

        feature_columns = self.metadata["numeric_features"] + self.metadata["categorical_features"]
        row = {col: features.get(col) for col in feature_columns}
        df = pd.DataFrame([row])

        X = self.preprocessor.transform(df)
        X_tensor = torch.tensor(X, dtype=torch.float32)

        with torch.no_grad():
            logits = self.model(X_tensor)
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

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


# Module-level singleton so weights/preprocessor are loaded once per process.
severity_prediction_model = SeverityPredictionModel()
