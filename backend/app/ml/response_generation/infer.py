"""
Inference wrapper for the response generation "model".

Implements `BaseInferenceModel` for interface consistency with the
other 9 ML models, even though this component has no trained weights —
`load()` simply loads the template configuration once, and `predict()`
delegates to `template_engine.generate_response_text`.
"""

from typing import Any

from app.core.logging import get_logger
from app.ml.common.base_model import BaseInferenceModel
from app.ml.response_generation.template_engine import generate_response_text, load_templates

logger = get_logger(__name__)


class ResponseGenerationModel(BaseInferenceModel):
    """Lazy-loaded template-based response generator grounded in upstream ML predictions."""

    def __init__(self) -> None:
        self.templates: dict[str, Any] = {}

    def load(self) -> None:
        self.templates = load_templates()
        logger.info("Response generation templates loaded successfully")

    def predict(
        self,
        intent: str,
        emotion_label: str,
        estimated_minutes: float,
        severity: str | None = None,
        escalated: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Generate a grounded customer response draft.

        Returns:
            dict with keys: `response_text`, `tone`, `template_intent_used`.
        """
        self.ensure_loaded()
        return generate_response_text(
            intent=intent,
            emotion_label=emotion_label,
            estimated_minutes=estimated_minutes,
            severity=severity,
            escalated=escalated,
            config=self.templates,
        )


# Module-level singleton so templates are loaded once per process.
response_generation_model = ResponseGenerationModel()
