"""
Inference wrapper for the satisfaction prediction model.

Implements `BaseInferenceModel`. Accepts a dict of raw feature values
(typically populated from upstream model outputs — emotion intensity,
resolution time, escalation flag — plus call/customer metadata),
applies the persisted feature `ColumnTransformer`, runs the regressor,
then inverse-transforms back into the interpretable 1.0-5.0 CSAT scale.
"""

from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore
from app.ml.common.base_model import BaseInferenceModel
from app.ml.satisfaction_prediction.model import build_model

logger = get_logger(__name__)

_CONFIG_PATH = Path(__file__).parent / "config.yaml"


class SatisfactionPredictionModel(BaseInferenceModel):
    """Lazy-loaded tabular MLP regressor predicting post-call CSAT score."""

    def __init__(self) -> None:
        self.config: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        self.model = None
        self.preprocessor = None
        self.target_scaler = None
        self.device = torch.device("cpu")

    def _load_config(self) -> dict:
        with open(_CONFIG_PATH) as f:
            return yaml.safe_load(f)

    def load(self) -> None:
        self.config = self._load_config()
        store = ArtifactStore(self.config["model_name"])
        self.metadata = store.load_metadata()

        logger.info("Loading satisfaction prediction model", extra={"input_dim": self.metadata.get("input_dim")})

        self.model = build_model(
            self.metadata["input_dim"],
            self.metadata.get("hidden_dims", self.config["hidden_dims"]),
            self.metadata.get("dropout", self.config["dropout"]),
        )
        self.model.load_state_dict(store.load_torch_state(map_location="cpu"))
        self.model.to(self.device)
        self.model.eval()
        self.preprocessor = store.load_object(store.preprocessor_path)
        self.target_scaler = store.load_object(store.target_scaler_path)

        logger.info("Satisfaction prediction model loaded successfully")

    def predict(self, features: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """
        Predict expected CSAT score (1.0-5.0) from a dict of raw feature values.

        Returns:
            dict with keys: `predicted_score`, `confidence` (fixed proxy).
        """
        self.ensure_loaded()

        feature_columns = self.metadata["numeric_features"] + self.metadata["categorical_features"]
        row = {col: features.get(col) for col in feature_columns}
        df = pd.DataFrame([row])

        X = self.preprocessor.transform(df)
        X_tensor = torch.tensor(X, dtype=torch.float32)

        with torch.no_grad():
            pred_scaled = self.model(X_tensor).cpu().numpy().reshape(-1, 1)

        pred_score = float(self.target_scaler.inverse_transform(pred_scaled).ravel()[0])
        pred_score = min(5.0, max(1.0, pred_score))

        return {
            "predicted_score": round(pred_score, 2),
            "confidence": 0.8,  # static proxy confidence
        }


# Module-level singleton so weights/preprocessor are loaded once per process.
satisfaction_prediction_model = SatisfactionPredictionModel()
