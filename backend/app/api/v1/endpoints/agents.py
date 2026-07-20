"""Agent profile CRUD endpoints."""

from uuid import UUID

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.core.constants import UserRole
from app.db.session import get_db
from app.schemas.agent import AgentCreate, AgentRead, AgentUpdate
from app.services.agent_service import AgentService

router = APIRouter(prefix="/agents", tags=["agents"])


@router.post(
    "",
    response_model=AgentRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER))],
)
def create_agent(agent_in: AgentCreate, db: Session = Depends(get_db)) -> AgentRead:
    """Create a new agent profile linked to an existing user account."""
    service = AgentService(db)
    return AgentRead.model_validate(service.create(agent_in))


@router.get("", response_model=list[AgentRead], dependencies=[Depends(get_current_user)])
def list_agents(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)) -> list[AgentRead]:
    """List agent profiles with pagination."""
    service = AgentService(db)
    return [AgentRead.model_validate(a) for a in service.list(skip=skip, limit=limit)]


@router.get("/{agent_id}", response_model=AgentRead, dependencies=[Depends(get_current_user)])
def get_agent(agent_id: UUID, db: Session = Depends(get_db)) -> AgentRead:
    """Retrieve a single agent profile."""
    service = AgentService(db)
    return AgentRead.model_validate(service.get(agent_id))


@router.patch(
    "/{agent_id}",
    response_model=AgentRead,
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER))],
)
def update_agent(agent_id: UUID, agent_in: AgentUpdate, db: Session = Depends(get_db)) -> AgentRead:
    """Update an agent profile. Admin/Manager only."""
    service = AgentService(db)
    return AgentRead.model_validate(service.update(agent_id, agent_in))


@router.delete(
    "/{agent_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER))],
)
def delete_agent(agent_id: UUID, db: Session = Depends(get_db)) -> None:
    """Delete an agent profile. Admin/Manager only."""
    service = AgentService(db)
    service.delete(agent_id)
