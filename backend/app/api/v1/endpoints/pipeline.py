"""
Pipeline endpoints: trigger the full ML inference pipeline for a
transcribed call, and retrieve the AI-generated response draft.
"""

from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.core.constants import UserRole
from app.db.session import get_db
from app.services.pipeline_service import PipelineService
from app.services.response_service import ResponseService

router = APIRouter(prefix="/calls", tags=["pipeline"])


@router.post(
    "/{call_id}/process",
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER, UserRole.AGENT))],
)
def process_call(call_id: UUID, db: Session = Depends(get_db)) -> dict:
    """
    Run the full ML inference pipeline against a call's latest transcript:
    emotion detection, intent classification, complaint/severity
    classification (if applicable), escalation prediction, resolution
    time estimation, satisfaction prediction, and AI response generation.
    Persists every prediction and returns an aggregated summary.
    """
    service = PipelineService(db)
    return service.run_pipeline(call_id)


@router.get(
    "/{call_id}/response",
    dependencies=[Depends(get_current_user)],
)
def get_call_response(call_id: UUID, db: Session = Depends(get_db)) -> dict:
    """Retrieve the AI-generated response draft for a call, derived from its latest predictions."""
    service = ResponseService(db)
    return service.get_response_for_call(call_id)
