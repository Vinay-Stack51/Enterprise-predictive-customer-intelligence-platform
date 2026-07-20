"""Repository for Call entity."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.call import Call
from app.repositories.base_repository import BaseRepository


class CallRepository(BaseRepository[Call]):
    def __init__(self, db: Session) -> None:
        super().__init__(Call, db)

    def get_by_customer(self, customer_id: UUID, skip: int = 0, limit: int = 100) -> list[Call]:
        stmt = select(Call).where(Call.customer_id == customer_id).offset(skip).limit(limit)
        return list(self.db.execute(stmt).scalars().all())

    def get_by_agent(self, agent_id: UUID, skip: int = 0, limit: int = 100) -> list[Call]:
        stmt = select(Call).where(Call.agent_id == agent_id).offset(skip).limit(limit)
        return list(self.db.execute(stmt).scalars().all())
