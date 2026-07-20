"""
Artifact storage helper.

Resolves consistent filesystem paths under `settings.ML_ARTIFACTS_DIR`
for every trainable model, and provides small helpers for saving/loading
PyTorch state dicts and scikit-learn-style preprocessing artifacts
(e.g. fitted `TfidfVectorizer`, `LabelEncoder`, or scaler objects) via
`joblib`. All model `train.py` / `infer.py` scripts use this instead of
hardcoding paths, so artifact locations stay consistent and inspectable.
"""

import json
from pathlib import Path
from typing import Any

import joblib
import torch

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class ArtifactStore:
    """Resolves and manages artifact paths for a single named model."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.base_dir = Path(settings.ML_ARTIFACTS_DIR) / model_name
        self.base_dir.mkdir(parents=True, exist_ok=True)

    @property
    def weights_path(self) -> Path:
        return self.base_dir / "model.pt"

    @property
    def preprocessor_path(self) -> Path:
        return self.base_dir / "preprocessor.joblib"

    @property
    def label_encoder_path(self) -> Path:
        return self.base_dir / "label_encoder.joblib"

    @property
    def target_scaler_path(self) -> Path:
        return self.base_dir / "target_scaler.joblib"

    @property
    def metrics_path(self) -> Path:
        return self.base_dir / "metrics.json"

    @property
    def metadata_path(self) -> Path:
        return self.base_dir / "metadata.json"

    def save_torch_state(self, state_dict: dict[str, Any]) -> None:
        torch.save(state_dict, self.weights_path)
        logger.info("Saved model weights", extra={"model": self.model_name, "path": str(self.weights_path)})

    def load_torch_state(self, map_location: str = "cpu") -> dict[str, Any]:
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"No trained weights found for '{self.model_name}' at {self.weights_path}. "
                f"Run the corresponding train.py first."
            )
        return torch.load(self.weights_path, map_location=map_location, weights_only=False)

    def save_object(self, obj: Any, path: Path) -> None:
        joblib.dump(obj, path)
        logger.info("Saved artifact", extra={"model": self.model_name, "path": str(path)})

    def load_object(self, path: Path) -> Any:
        if not path.exists():
            raise FileNotFoundError(f"Artifact not found at {path}")
        return joblib.load(path)

    def save_metrics(self, metrics: dict[str, Any]) -> None:
        with open(self.metrics_path, "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        logger.info("Saved evaluation metrics", extra={"model": self.model_name, "metrics": metrics})

    def save_metadata(self, metadata: dict[str, Any]) -> None:
        with open(self.metadata_path, "w") as f:
            json.dump(metadata, f, indent=2, default=str)

    def load_metadata(self) -> dict[str, Any]:
        if not self.metadata_path.exists():
            return {}
        with open(self.metadata_path) as f:
            return json.load(f)
