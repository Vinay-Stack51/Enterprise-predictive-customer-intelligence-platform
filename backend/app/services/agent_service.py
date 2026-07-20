"""Agent service: business logic for agent profile CRUD, linked to User accounts."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.orm import Session

from app.core.exceptions import AlreadyExistsError, NotFoundError
from app.core.logging import get_logger
from app.models.agent import Agent
from app.repositories.agent_repository import AgentRepository
from app.repositories.user_repository import UserRepository
from app.schemas.agent import AgentCreate, AgentUpdate

logger = get_logger(__name__)


class AgentService:
    def __init__(self, db: Session) -> None:
        self.repo = AgentRepository(db)
        self.user_repo = UserRepository(db)

    def create(self, agent_in: AgentCreate) -> Agent:
        user = self.user_repo.get(agent_in.user_id)
        if user is None:
            raise NotFoundError(detail="Linked user account not found")
        if self.repo.get_by_user_id(agent_in.user_id) is not None:
            raise AlreadyExistsError(detail="This user already has an agent profile")
        if self.repo.get_by_employee_code(agent_in.employee_code) is not None:
            raise AlreadyExistsError(detail="Employee code already in use")

        agent = self.repo.create(agent_in.model_dump())
        logger.info("Created agent profile", extra={"agent_id": str(agent.id)})
        return agent

    def get(self, agent_id: UUID) -> Agent:
        agent = self.repo.get(agent_id)
        if agent is None:
            raise NotFoundError(detail="Agent not found")
        return agent

    def list(self, skip: int = 0, limit: int = 100) -> list[Agent]:
        return self.repo.get_multi(skip=skip, limit=limit)

    def update(self, agent_id: UUID, agent_in: AgentUpdate) -> Agent:
        agent = self.get(agent_id)
        updated = self.repo.update(agent, agent_in.model_dump(exclude_unset=True))
        logger.info("Updated agent", extra={"agent_id": str(agent_id)})
        return updated

    def delete(self, agent_id: UUID) -> None:
        agent = self.get(agent_id)
        self.repo.delete(agent)
        logger.info("Deleted agent", extra={"agent_id": str(agent_id)})
