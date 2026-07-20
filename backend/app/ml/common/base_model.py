"""
Abstract interface implemented by every model's `infer.py` in this
platform. Standardizing on `load()` / `predict()` lets
`services/pipeline_service.py` (Milestone 14) invoke all model types
polymorphically, regardless of whether they're pretrained (e.g. STT)
or custom-trained PyTorch classifiers/regressors.
"""

from abc import ABC, abstractmethod
from typing import Any


class BaseInferenceModel(ABC):
    """Common contract for all inference-time model wrappers."""

    #: Set to True once `load()` has successfully populated model state.
    _is_loaded: bool = False

    @abstractmethod
    def load(self) -> None:
        """Load model weights/artifacts into memory. Must be idempotent."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Run inference and return a JSON-serializable result dict."""
        raise NotImplementedError

    def ensure_loaded(self) -> None:
        """Lazily load the model on first use."""
        if not self._is_loaded:
            self.load()
            self._is_loaded = True
