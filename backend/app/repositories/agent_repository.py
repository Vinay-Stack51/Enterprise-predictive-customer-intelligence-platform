"""Repository for Agent entity."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.agent import Agent
from app.repositories.base_repository import BaseRepository


class AgentRepository(BaseRepository[Agent]):
    def __init__(self, db: Session) -> None:
        super().__init__(Agent, db)

    def get_by_user_id(self, user_id) -> Agent | None:
        stmt = select(Agent).where(Agent.user_id == user_id)
        return self.db.execute(stmt).scalar_one_or_none()

    def get_by_employee_code(self, employee_code: str) -> Agent | None:
        stmt = select(Agent).where(Agent.employee_code == employee_code)
        return self.db.execute(stmt).scalar_one_or_none()
