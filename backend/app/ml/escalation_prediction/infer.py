"""
Inference wrapper for the escalation prediction model.

Implements `BaseInferenceModel`. Accepts a dict of raw feature values
(matching the schema used at training time), applies the persisted
`ColumnTransformer` (identical to training-time preprocessing), and
returns the escalation probability and predicted label.
"""

from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore
from app.ml.common.base_model import BaseInferenceModel
from app.ml.escalation_prediction.model import build_model

logger = get_logger(__name__)

_CONFIG_PATH = Path(__file__).parent / "config.yaml"


class EscalationPredictionModel(BaseInferenceModel):
    """Lazy-loaded tabular MLP classifier predicting call escalation risk."""

    def __init__(self) -> None:
        self.config: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        self.model = None
        self.preprocessor = None
        self.device = torch.device("cpu")

    def _load_config(self) -> dict:
        with open(_CONFIG_PATH) as f:
            return yaml.safe_load(f)

    def load(self) -> None:
        self.config = self._load_config()
        store = ArtifactStore(self.config["model_name"])
        self.metadata = store.load_metadata()

        logger.info("Loading escalation prediction model", extra={"input_dim": self.metadata.get("input_dim")})

        self.model = build_model(
            self.metadata["input_dim"],
            self.metadata.get("hidden_dims", self.config["hidden_dims"]),
            self.metadata.get("dropout", self.config["dropout"]),
        )
        self.model.load_state_dict(store.load_torch_state(map_location="cpu"))
        self.model.to(self.device)
        self.model.eval()
        self.preprocessor = store.load_object(store.preprocessor_path)

        logger.info("Escalation prediction model loaded successfully")

    def predict(self, features: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """
        Predict escalation risk from a dict of raw feature values.

        Args:
            features: dict containing keys matching
                `metadata['numeric_features'] + metadata['categorical_features']`,
                e.g. {"tenure_months": 12, "account_tier": "premium", ...}.

        Returns:
            dict with keys: `label` ("escalation_likely"/"no_escalation"),
            `probability`, `confidence`.
        """
        self.ensure_loaded()

        feature_columns = self.metadata["numeric_features"] + self.metadata["categorical_features"]
        row = {col: features.get(col) for col in feature_columns}
        df = pd.DataFrame([row])

        X = self.preprocessor.transform(df)
        X_tensor = torch.tensor(X, dtype=torch.float32)

        with torch.no_grad():
            logits = self.model(X_tensor)
            probability = float(torch.sigmoid(logits).item())

        predicted_label = "escalation_likely" if probability >= 0.5 else "no_escalation"
        confidence = probability if predicted_label == "escalation_likely" else 1.0 - probability

        return {
            "label": predicted_label,
            "probability": probability,
            "confidence": confidence,
        }


# Module-level singleton so weights/preprocessor are loaded once per process.
escalation_prediction_model = EscalationPredictionModel()
