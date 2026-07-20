"""Repository for Transcript entity."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.transcript import Transcript
from app.repositories.base_repository import BaseRepository


class TranscriptRepository(BaseRepository[Transcript]):
    def __init__(self, db: Session) -> None:
        super().__init__(Transcript, db)

    def get_by_call(self, call_id: UUID) -> list[Transcript]:
        stmt = select(Transcript).where(Transcript.call_id == call_id)
        return list(self.db.execute(stmt).scalars().all())

    def get_latest_by_call(self, call_id: UUID) -> Transcript | None:
        stmt = (
            select(Transcript)
            .where(Transcript.call_id == call_id)
            .order_by(Transcript.created_at.desc())
            .limit(1)
        )
        return self.db.execute(stmt).scalar_one_or_none()
