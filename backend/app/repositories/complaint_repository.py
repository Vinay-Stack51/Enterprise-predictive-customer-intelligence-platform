"""Repository for Complaint entity."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.constants import ComplaintSeverity, ComplaintStatus
from app.models.complaint import Complaint
from app.repositories.base_repository import BaseRepository


class ComplaintRepository(BaseRepository[Complaint]):
    def __init__(self, db: Session) -> None:
        super().__init__(Complaint, db)

    def get_by_call(self, call_id: UUID) -> list[Complaint]:
        stmt = select(Complaint).where(Complaint.call_id == call_id)
        return list(self.db.execute(stmt).scalars().all())

    def get_by_severity(
        self, severity: ComplaintSeverity, skip: int = 0, limit: int = 100
    ) -> list[Complaint]:
        stmt = (
            select(Complaint)
            .where(Complaint.severity == severity)
            .offset(skip)
            .limit(limit)
        )
        return list(self.db.execute(stmt).scalars().all())

    def get_by_status(
        self, status: ComplaintStatus, skip: int = 0, limit: int = 100
    ) -> list[Complaint]:
        stmt = select(Complaint).where(Complaint.status == status).offset(skip).limit(limit)
        return list(self.db.execute(stmt).scalars().all())
