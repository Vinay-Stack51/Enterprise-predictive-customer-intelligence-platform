"""Call CRUD endpoints."""

from uuid import UUID

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.core.constants import UserRole
from app.db.session import get_db
from app.schemas.call import CallCreate, CallRead, CallUpdate
from app.services.call_service import CallService

router = APIRouter(prefix="/calls", tags=["calls"])


@router.post(
    "",
    response_model=CallRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER, UserRole.AGENT))],
)
def create_call(call_in: CallCreate, db: Session = Depends(get_db)) -> CallRead:
    """Create a new call record."""
    service = CallService(db)
    return CallRead.model_validate(service.create(call_in))


@router.get("", response_model=list[CallRead], dependencies=[Depends(get_current_user)])
def list_calls(
    skip: int = 0,
    limit: int = 100,
    customer_id: UUID | None = None,
    agent_id: UUID | None = None,
    db: Session = Depends(get_db),
) -> list[CallRead]:
    """List calls, optionally filtered by customer or agent."""
    service = CallService(db)
    if customer_id is not None:
        calls = service.list_by_customer(customer_id, skip=skip, limit=limit)
    elif agent_id is not None:
        calls = service.list_by_agent(agent_id, skip=skip, limit=limit)
    else:
        calls = service.list(skip=skip, limit=limit)
    return [CallRead.model_validate(c) for c in calls]


@router.get("/{call_id}", response_model=CallRead, dependencies=[Depends(get_current_user)])
def get_call(call_id: UUID, db: Session = Depends(get_db)) -> CallRead:
    """Retrieve a single call by id."""
    service = CallService(db)
    return CallRead.model_validate(service.get(call_id))


@router.patch(
    "/{call_id}",
    response_model=CallRead,
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER, UserRole.AGENT))],
)
def update_call(call_id: UUID, call_in: CallUpdate, db: Session = Depends(get_db)) -> CallRead:
    """Update a call's status, agent assignment, or metadata."""
    service = CallService(db)
    return CallRead.model_validate(service.update(call_id, call_in))


@router.delete(
    "/{call_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER))],
)
def delete_call(call_id: UUID, db: Session = Depends(get_db)) -> None:
    """Delete a call record. Admin/Manager only."""
    service = CallService(db)
    service.delete(call_id)
