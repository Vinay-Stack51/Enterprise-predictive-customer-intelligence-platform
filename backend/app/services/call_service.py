"""Call service: business logic for call lifecycle management."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.orm import Session

from app.core.constants import CallStatus
from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.models.call import Call
from app.repositories.agent_repository import AgentRepository
from app.repositories.call_repository import CallRepository
from app.repositories.customer_repository import CustomerRepository
from app.schemas.call import CallCreate, CallUpdate

logger = get_logger(__name__)


class CallService:
    def __init__(self, db: Session) -> None:
        self.repo = CallRepository(db)
        self.customer_repo = CustomerRepository(db)
        self.agent_repo = AgentRepository(db)

    def create(self, call_in: CallCreate) -> Call:
        if self.customer_repo.get(call_in.customer_id) is None:
            raise NotFoundError(detail="Customer not found")
        if call_in.agent_id is not None and self.agent_repo.get(call_in.agent_id) is None:
            raise NotFoundError(detail="Agent not found")

        call = self.repo.create(
            {
                "customer_id": call_in.customer_id,
                "agent_id": call_in.agent_id,
                "channel": call_in.channel,
                "status": CallStatus.IN_PROGRESS,
            }
        )
        logger.info("Created call", extra={"call_id": str(call.id)})
        return call

    def get(self, call_id: UUID) -> Call:
        call = self.repo.get(call_id)
        if call is None:
            raise NotFoundError(detail="Call not found")
        return call

    def list(self, skip: int = 0, limit: int = 100) -> list[Call]:
        return self.repo.get_multi(skip=skip, limit=limit)

    def list_by_customer(self, customer_id: UUID, skip: int = 0, limit: int = 100) -> list[Call]:
        return self.repo.get_by_customer(customer_id, skip=skip, limit=limit)

    def list_by_agent(self, agent_id: UUID, skip: int = 0, limit: int = 100) -> list[Call]:
        return self.repo.get_by_agent(agent_id, skip=skip, limit=limit)

    def update(self, call_id: UUID, call_in: CallUpdate) -> Call:
        call = self.get(call_id)
        updated = self.repo.update(call, call_in.model_dump(exclude_unset=True))
        logger.info("Updated call", extra={"call_id": str(call_id)})
        return updated

    def delete(self, call_id: UUID) -> None:
        call = self.get(call_id)
        self.repo.delete(call)
        logger.info("Deleted call", extra={"call_id": str(call_id)})
