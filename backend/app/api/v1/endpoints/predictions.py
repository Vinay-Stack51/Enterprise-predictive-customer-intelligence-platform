"""
Prediction read endpoints.

Predictions are written by the ML pipeline service (see Milestone 14),
not created directly via the API. This router exposes read access for
agents/managers to inspect model outputs for a given call.
"""

from uuid import UUID

from fastapi import APIRouter, Depends

from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.constants import PredictionType
from app.db.session import get_db
from app.repositories.prediction_repository import PredictionRepository
from app.schemas.prediction import PredictionRead

router = APIRouter(
    prefix="/predictions", tags=["predictions"], dependencies=[Depends(get_current_user)]
)


@router.get("/by-call/{call_id}", response_model=list[PredictionRead])
def list_predictions_for_call(call_id: UUID, db: Session = Depends(get_db)) -> list[PredictionRead]:
    """Return every prediction recorded for a given call."""
    repo = PredictionRepository(db)
    return [PredictionRead.model_validate(p) for p in repo.get_by_call(call_id)]


@router.get("/by-call/{call_id}/{prediction_type}", response_model=PredictionRead | None)
def get_prediction_for_call(
    call_id: UUID, prediction_type: PredictionType, db: Session = Depends(get_db)
) -> PredictionRead | None:
    """Return the latest prediction of a specific type for a given call."""
    repo = PredictionRepository(db)
    prediction = repo.get_by_call_and_type(call_id, prediction_type)
    return PredictionRead.model_validate(prediction) if prediction else None


@router.get("/by-type/{prediction_type}", response_model=list[PredictionRead])
def list_predictions_by_type(
    prediction_type: PredictionType, skip: int = 0, limit: int = 100, db: Session = Depends(get_db)
) -> list[PredictionRead]:
    """Return recent predictions of a specific type across all calls."""
    repo = PredictionRepository(db)
    return [
        PredictionRead.model_validate(p)
        for p in repo.get_by_type(prediction_type, skip=skip, limit=limit)
    ]
