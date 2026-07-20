"""Repository for Prediction entity."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.constants import PredictionType
from app.models.prediction import Prediction
from app.repositories.base_repository import BaseRepository


class PredictionRepository(BaseRepository[Prediction]):
    def __init__(self, db: Session) -> None:
        super().__init__(Prediction, db)

    def get_by_call(self, call_id: UUID) -> list[Prediction]:
        stmt = select(Prediction).where(Prediction.call_id == call_id)
        return list(self.db.execute(stmt).scalars().all())

    def get_by_call_and_type(
        self, call_id: UUID, prediction_type: PredictionType
    ) -> Prediction | None:
        stmt = (
            select(Prediction)
            .where(
                Prediction.call_id == call_id,
                Prediction.prediction_type == prediction_type,
            )
            .order_by(Prediction.created_at.desc())
            .limit(1)
        )
        return self.db.execute(stmt).scalar_one_or_none()

    def get_by_type(
        self, prediction_type: PredictionType, skip: int = 0, limit: int = 100
    ) -> list[Prediction]:
        stmt = (
            select(Prediction)
            .where(Prediction.prediction_type == prediction_type)
            .order_by(Prediction.created_at.desc())
            .offset(skip)
            .limit(limit)
        )
        return list(self.db.execute(stmt).scalars().all())
