"""
Enterprise Customer Intelligence API endpoints.

Provides unified REST endpoints for:
- Dashboard KPIs and all 8 chart series (with date, customer, sentiment, risk filters)
- Conversation list & end-to-end text analysis
- Customer behavioral segmentation (K-Means + explainable criteria)
- Explainable churn-risk analysis (Low / Medium / High + contributing factors)
- Customer profile & interaction history
- Business insights & actionable recommendations
- Synthetic demonstration data loader / clearer
- System health & ML model status diagnostics
"""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.core.constants import CallChannel, UserRole
from app.db.seed_demo import clear_demo_dataset, load_demo_dataset
from app.db.session import get_db
from app.schemas.call import CallCreate
from app.services.analytics_service import AnalyticsService
from app.services.call_service import CallService
from app.services.pipeline_service import PipelineService
from app.services.transcript_service import TranscriptService

router = APIRouter(prefix="/intelligence", tags=["intelligence"])


class AnalyzeConversationRequest(BaseModel):
    customer_id: UUID
    text: str = Field(..., min_length=5, max_length=25000)
    channel: CallChannel = CallChannel.UPLOADED_AUDIO
    duration_seconds: int = Field(default=180, ge=0, le=86400)
    agent_id: UUID | None = None
    language: str = Field(default="english", max_length=50)


@router.get("/dashboard", dependencies=[Depends(get_current_user)])
def get_enterprise_dashboard(
    days: int = Query(default=60, ge=1, le=365),
    customer_id: UUID | None = Query(default=None),
    sentiment: str | None = Query(default=None),
    risk_level: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    """Compute all enterprise KPIs and visualization datasets from live DB records."""
    return AnalyticsService(db).get_dashboard_data(
        days=days,
        customer_id=customer_id,
        sentiment_filter=sentiment,
        risk_filter=risk_level,
    )


@router.get("/conversations", dependencies=[Depends(get_current_user)])
def list_analyzed_conversations(
    days: int | None = Query(default=None, ge=1, le=365),
    customer_id: UUID | None = Query(default=None),
    sentiment: str | None = Query(default=None),
    intent: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=500),
    db: Session = Depends(get_db),
) -> list[dict]:
    """List calls enriched with transcript, sentiment, emotion, intent, summary, and pain points."""
    return AnalyticsService(db).list_conversations(
        days=days,
        customer_id=customer_id,
        sentiment=sentiment,
        intent=intent,
        limit=limit,
    )


@router.post(
    "/conversations/analyze",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER, UserRole.AGENT))],
)
def analyze_conversation_text(
    payload: AnalyzeConversationRequest,
    db: Session = Depends(get_db),
) -> dict:
    """Create a call record, store its transcript, and run the complete AI analysis pipeline."""
    call_service = CallService(db)
    call = call_service.create(
        CallCreate(
            customer_id=payload.customer_id,
            agent_id=payload.agent_id,
            channel=payload.channel,
        )
    )
    if payload.duration_seconds:
        call.duration_seconds = payload.duration_seconds
        db.commit()
        db.refresh(call)

    transcript_service = TranscriptService(db)
    transcript = transcript_service.create_text_transcript(
        call_id=call.id,
        raw_text=payload.text,
        language=payload.language,
    )
    analysis = PipelineService(db).run_pipeline(call.id, is_sample_data=False)
    return {
        "call_id": str(call.id),
        "transcript_id": str(transcript.id),
        "analysis": analysis,
    }


@router.get("/segmentation", dependencies=[Depends(get_current_user)])
def get_customer_segmentation(db: Session = Depends(get_db)) -> dict:
    """Segment customers using K-Means behavioral clustering with full explanations."""
    return AnalyticsService(db).segment_customers()


@router.get("/churn", dependencies=[Depends(get_current_user)])
def get_churn_predictions(
    risk_level: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=500),
    db: Session = Depends(get_db),
) -> dict:
    """Return explainable Low/Medium/High churn-risk predictions for all customers."""
    return AnalyticsService(db).compute_churn_risk(limit=limit, risk_level=risk_level)


@router.get("/customers/{customer_id}/profile", dependencies=[Depends(get_current_user)])
def get_customer_profile(customer_id: UUID, db: Session = Depends(get_db)) -> dict:
    """Return a customer's full intelligence profile and interaction history."""
    return AnalyticsService(db).get_customer_profile(customer_id)


@router.get("/insights", dependencies=[Depends(get_current_user)])
def get_business_insights(
    days: int = Query(default=60, ge=1, le=365),
    db: Session = Depends(get_db),
) -> dict:
    """Generate actionable business insights grounded in actual stored data."""
    return AnalyticsService(db).get_business_insights(days=days)


@router.get("/system-status", dependencies=[Depends(get_current_user)])
def get_system_status(db: Session = Depends(get_db)) -> dict:
    """Return safe diagnostics about database, ML models, STT, and record counts."""
    return AnalyticsService(db).get_system_status()


@router.post(
    "/demo/load",
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER))],
)
def load_demo_data(db: Session = Depends(get_db)) -> dict:
    """Load synthetic demonstration customers and conversations through the real AI pipeline."""
    return load_demo_dataset(db)


@router.delete(
    "/demo/clear",
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER))],
)
def clear_demo_data(db: Session = Depends(get_db)) -> dict:
    """Delete synthetic `@demo-cx.example` sample records."""
    return clear_demo_dataset(db)
