"""
ML pipeline orchestration service.

This is the central "AI Software Development Team"-style orchestrator
for the platform's intelligence layer — except here it orchestrates
inference models, not agents. Given a call with a transcript, it runs
the relevant models in sequence, persists each prediction, creates a
`Complaint` row when appropriate, updates `Call.status` on predicted
escalation, and produces a grounded AI response draft.

No external orchestration framework (LangChain/CrewAI) is used — this
is plain, explicit Python control flow, which is easier to debug, test,
and reason about for a fixed, well-understood pipeline like this one.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from app.core.constants import CallStatus, ComplaintSeverity, PredictionType
from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.ml.churn_prediction.infer import churn_prediction_model
from app.ml.complaint_classification.infer import complaint_classification_model
from app.ml.emotion_detection.infer import emotion_detection_model
from app.ml.escalation_prediction.infer import escalation_prediction_model
from app.ml.intent_classification.infer import intent_classification_model
from app.ml.resolution_time_prediction.infer import resolution_time_prediction_model
from app.ml.response_generation.infer import response_generation_model
from app.ml.satisfaction_prediction.infer import satisfaction_prediction_model
from app.ml.severity_prediction.infer import severity_prediction_model
from app.repositories.agent_repository import AgentRepository
from app.repositories.call_repository import CallRepository
from app.repositories.complaint_repository import ComplaintRepository
from app.repositories.customer_repository import CustomerRepository
from app.repositories.prediction_repository import PredictionRepository
from app.repositories.transcript_repository import TranscriptRepository

logger = get_logger(__name__)

# Intents that should be routed through complaint category + severity classification.
_COMPLAINT_INTENT = "complaint"


class PipelineService:
    """Orchestrates the full ML inference pipeline for a transcribed call."""

    def __init__(self, db: Session) -> None:
        self.db = db
        self.call_repo = CallRepository(db)
        self.customer_repo = CustomerRepository(db)
        self.agent_repo = AgentRepository(db)
        self.transcript_repo = TranscriptRepository(db)
        self.prediction_repo = PredictionRepository(db)
        self.complaint_repo = ComplaintRepository(db)

    def _persist_prediction(
        self, call_id: UUID, prediction_type: PredictionType, payload: dict[str, Any], confidence: float | None
    ) -> None:
        self.prediction_repo.create(
            {
                "call_id": call_id,
                "prediction_type": prediction_type,
                "payload": payload,
                "confidence": confidence,
            }
        )

    def run_pipeline(self, call_id: UUID) -> dict[str, Any]:
        """
        Run the full ML pipeline for a call: emotion -> intent -> (complaint
        category -> severity) -> escalation -> resolution time -> satisfaction
        -> response generation. Persists every prediction and returns an
        aggregated summary dict for the API layer / agent assist dashboard.
        """
        call = self.call_repo.get(call_id)
        if call is None:
            raise NotFoundError(detail="Call not found")

        transcript = self.transcript_repo.get_latest_by_call(call_id)
        if transcript is None:
            raise NotFoundError(detail="No transcript found for this call; run transcription first")

        customer = self.customer_repo.get(call.customer_id)
        agent = self.agent_repo.get(call.agent_id) if call.agent_id else None

        text = transcript.raw_text
        results: dict[str, Any] = {}

        # 1. Emotion detection
        emotion_result = emotion_detection_model.predict(text)
        self._persist_prediction(call_id, PredictionType.EMOTION, emotion_result, emotion_result["confidence"])
        results["emotion"] = emotion_result

        # Emotion "intensity" used by downstream tabular models = combined
        # probability mass of negative/distressed emotion classes.
        negative_labels = {"anger", "frustration", "sadness", "fear"}
        emotion_intensity = sum(
            prob for label, prob in emotion_result["probabilities"].items() if label in negative_labels
        )
        # Approximate sentiment score in [-1, 1] from positive vs negative probability mass.
        positive_labels = {"satisfaction", "joy"}
        positive_mass = sum(
            prob for label, prob in emotion_result["probabilities"].items() if label in positive_labels
        )
        sentiment_score = positive_mass - emotion_intensity

        # 2. Intent classification
        intent_result = intent_classification_model.predict(text)
        self._persist_prediction(call_id, PredictionType.INTENT, intent_result, intent_result["confidence"])
        results["intent"] = intent_result
        intent_label = intent_result["label"]

        # 3. Complaint category + severity (only when intent indicates a complaint)
        complaint_category: str | None = None
        severity_label: str | None = None
        if intent_label == _COMPLAINT_INTENT:
            complaint_result = complaint_classification_model.predict(text)
            self._persist_prediction(
                call_id, PredictionType.COMPLAINT_CLASSIFICATION, complaint_result, complaint_result["confidence"]
            )
            results["complaint_classification"] = complaint_result
            complaint_category = complaint_result["label"]

            severity_result = severity_prediction_model.predict(
                {
                    "emotion_intensity": emotion_intensity,
                    "sentiment_score": sentiment_score,
                    "previous_complaints_count": self._count_previous_complaints(customer.id),
                    "previous_escalations_count": self._count_previous_escalations(customer.id),
                    "keyword_urgency_score": emotion_intensity,  # proxy signal
                    "complaint_category": complaint_category,
                    "intent": intent_label,
                    "account_tier": customer.account_tier,
                }
            )
            self._persist_prediction(
                call_id, PredictionType.SEVERITY, severity_result, severity_result["confidence"]
            )
            results["severity"] = severity_result
            severity_label = severity_result["label"]

        # 4. Escalation prediction
        escalation_result = escalation_prediction_model.predict(
            {
                "tenure_months": customer.tenure_months,
                "account_tier": customer.account_tier,
                "lifetime_value": customer.lifetime_value,
                "emotion_intensity": emotion_intensity,
                "sentiment_score": sentiment_score,
                "complaint_severity": severity_label or "low",
                "call_duration_seconds": call.duration_seconds or 0,
                "previous_escalations_count": self._count_previous_escalations(customer.id),
                "intent": intent_label,
                "agent_seniority": self._agent_seniority_bucket(agent),
            }
        )
        self._persist_prediction(
            call_id, PredictionType.ESCALATION, escalation_result, escalation_result["confidence"]
        )
        results["escalation"] = escalation_result
        escalated = escalation_result["label"] == "escalation_likely"

        if escalated:
            self.call_repo.update(call, {"status": CallStatus.ESCALATED})

        # 5. Resolution time prediction
        resolution_result = resolution_time_prediction_model.predict(
            {
                "emotion_intensity": emotion_intensity,
                "agent_seniority_months": self._agent_seniority_months(agent),
                "previous_interactions_count": self._count_previous_calls(customer.id),
                "issue_complexity_score": emotion_intensity * 10,  # proxy signal
                "intent": intent_label,
                "complaint_severity": severity_label or "low",
                "account_tier": customer.account_tier,
                "channel": call.channel.value if hasattr(call.channel, "value") else str(call.channel),
            }
        )
        self._persist_prediction(call_id, PredictionType.RESOLUTION_TIME, resolution_result, None)
        results["resolution_time"] = resolution_result
        estimated_minutes = resolution_result["predicted_minutes"]

        # 6. Satisfaction prediction
        satisfaction_result = satisfaction_prediction_model.predict(
            {
                "emotion_intensity": emotion_intensity,
                "sentiment_score": sentiment_score,
                "resolution_time_minutes": estimated_minutes,
                "escalated": 1 if escalated else 0,
                "agent_seniority_months": self._agent_seniority_months(agent),
                "previous_interactions_count": self._count_previous_calls(customer.id),
                "intent": intent_label,
                "complaint_severity": severity_label or "low",
                "account_tier": customer.account_tier,
            }
        )
        self._persist_prediction(call_id, PredictionType.SATISFACTION, satisfaction_result, None)
        results["satisfaction"] = satisfaction_result

        # 7. Complaint record creation
        if complaint_category is not None and severity_label is not None:
            self.complaint_repo.create(
                {
                    "call_id": call_id,
                    "category": complaint_category,
                    "severity": ComplaintSeverity(severity_label),
                    "summary": text[:500],
                }
            )

        # 8. AI response generation
        response_result = response_generation_model.predict(
            intent=intent_label,
            emotion_label=emotion_result["label"],
            estimated_minutes=estimated_minutes,
            severity=severity_label,
            escalated=escalated,
        )
        results["ai_response"] = response_result

        logger.info(
            "Pipeline run complete",
            extra={
                "call_id": str(call_id),
                "intent": intent_label,
                "emotion": emotion_result["label"],
                "escalated": escalated,
                "severity": severity_label,
            },
        )

        return results

    def _count_previous_complaints(self, customer_id: UUID) -> int:
        calls = self.call_repo.get_by_customer(customer_id, limit=1000)
        count = 0
        for c in calls:
            count += len(self.complaint_repo.get_by_call(c.id))
        return count

    def _count_previous_escalations(self, customer_id: UUID) -> int:
        calls = self.call_repo.get_by_customer(customer_id, limit=1000)
        return sum(1 for c in calls if c.status == CallStatus.ESCALATED)

    def _count_previous_calls(self, customer_id: UUID) -> int:
        return len(self.call_repo.get_by_customer(customer_id, limit=1000))

    @staticmethod
    def _agent_seniority_bucket(agent) -> str:
        if agent is None:
            return "junior"
        level = (agent.seniority_level or "").lower()
        if level in {"junior", "mid", "senior"}:
            return level
        return "mid"

    @staticmethod
    def _agent_seniority_months(agent) -> int:
        # `Agent` doesn't track tenure directly in months in the current
        # schema; approximate from seniority_level as a reasonable proxy.
        bucket_months = {"junior": 6, "mid": 30, "senior": 80}
        return bucket_months.get(PipelineService._agent_seniority_bucket(agent), 30)
