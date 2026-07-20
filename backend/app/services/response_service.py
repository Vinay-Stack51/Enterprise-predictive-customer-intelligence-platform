"""
Response service.

Regenerates the AI response draft for a call from its most recently
persisted predictions (emotion, intent, severity, escalation,
resolution time). Because `template_engine.generate_response_text` is
deterministic given identical inputs, this recomputation is cheap and
always consistent with what `pipeline_service.py` produced originally —
no need to duplicate the response text in its own database column.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.orm import Session

from app.core.constants import PredictionType
from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.ml.response_generation.infer import response_generation_model
from app.repositories.prediction_repository import PredictionRepository

logger = get_logger(__name__)


class ResponseService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.prediction_repo = PredictionRepository(db)

    def get_response_for_call(self, call_id: UUID) -> dict:
        """Regenerate the AI response draft for a call from its latest persisted predictions."""
        emotion_pred = self.prediction_repo.get_by_call_and_type(call_id, PredictionType.EMOTION)
        intent_pred = self.prediction_repo.get_by_call_and_type(call_id, PredictionType.INTENT)
        resolution_pred = self.prediction_repo.get_by_call_and_type(call_id, PredictionType.RESOLUTION_TIME)
        severity_pred = self.prediction_repo.get_by_call_and_type(call_id, PredictionType.SEVERITY)
        escalation_pred = self.prediction_repo.get_by_call_and_type(call_id, PredictionType.ESCALATION)

        if emotion_pred is None or intent_pred is None or resolution_pred is None:
            raise NotFoundError(
                detail="Insufficient predictions for this call; run the ML pipeline first"
            )

        severity_label = severity_pred.payload["label"] if severity_pred else None
        escalated = bool(escalation_pred and escalation_pred.payload["label"] == "escalation_likely")

        response = response_generation_model.predict(
            intent=intent_pred.payload["label"],
            emotion_label=emotion_pred.payload["label"],
            estimated_minutes=resolution_pred.payload["predicted_minutes"],
            severity=severity_label,
            escalated=escalated,
        )
        return response
