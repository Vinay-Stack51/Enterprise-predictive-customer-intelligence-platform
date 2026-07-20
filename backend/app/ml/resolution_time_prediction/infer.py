"""
Inference wrapper for the resolution time prediction model.

Implements `BaseInferenceModel`. Accepts a dict of raw feature values,
applies the persisted feature `ColumnTransformer`, runs the regressor,
then inverse-transforms the standardized output back into interpretable
minutes using the persisted target scaler.
"""

from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore
from app.ml.common.base_model import BaseInferenceModel
from app.ml.resolution_time_prediction.model import build_model

logger = get_logger(__name__)

_CONFIG_PATH = Path(__file__).parent / "config.yaml"


class ResolutionTimePredictionModel(BaseInferenceModel):
    """Lazy-loaded tabular MLP regressor predicting call resolution time in minutes."""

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

        logger.info("Loading resolution time prediction model", extra={"input_dim": self.metadata.get("input_dim")})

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

        logger.info("Resolution time prediction model loaded successfully")

    def predict(self, features: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """
        Predict expected resolution time (in minutes) from a dict of raw
        feature values.

        Returns:
            dict with keys: `predicted_minutes`, `confidence` (fixed proxy,
            since MLP regressors don't natively expose per-prediction
            uncertainty without additional techniques such as MC dropout).
        """
        self.ensure_loaded()

        feature_columns = self.metadata["numeric_features"] + self.metadata["categorical_features"]
        row = {col: features.get(col) for col in feature_columns}
        df = pd.DataFrame([row])

        X = self.preprocessor.transform(df)
        X_tensor = torch.tensor(X, dtype=torch.float32)

        with torch.no_grad():
            pred_scaled = self.model(X_tensor).cpu().numpy().reshape(-1, 1)

        pred_minutes = float(self.target_scaler.inverse_transform(pred_scaled).ravel()[0])
        pred_minutes = max(0.0, pred_minutes)

        return {
            "predicted_minutes": round(pred_minutes, 2),
            "confidence": 0.8,  # static proxy confidence; see docstring
        }


# Module-level singleton so weights/preprocessor are loaded once per process.
resolution_time_prediction_model = ResolutionTimePredictionModel()
