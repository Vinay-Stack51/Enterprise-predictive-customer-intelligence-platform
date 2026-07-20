"""User administration endpoints — restricted to admin role."""

from uuid import UUID

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.deps import require_roles
from app.core.constants import UserRole
from app.db.session import get_db
from app.schemas.user import UserRead, UserUpdate
from app.services.user_service import UserService

router = APIRouter(prefix="/users", tags=["users"])


@router.get("", response_model=list[UserRead])
def list_users(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
    _=Depends(require_roles(UserRole.ADMIN)),
) -> list[UserRead]:
    """List all user accounts. Admin only."""
    service = UserService(db)
    return [UserRead.model_validate(u) for u in service.list(skip=skip, limit=limit)]


@router.get("/{user_id}", response_model=UserRead)
def get_user(
    user_id: UUID,
    db: Session = Depends(get_db),
    _=Depends(require_roles(UserRole.ADMIN)),
) -> UserRead:
    """Retrieve a single user account. Admin only."""
    service = UserService(db)
    return UserRead.model_validate(service.get(user_id))


@router.patch("/{user_id}", response_model=UserRead)
def update_user(
    user_id: UUID,
    user_in: UserUpdate,
    db: Session = Depends(get_db),
    _=Depends(require_roles(UserRole.ADMIN)),
) -> UserRead:
    """Update a user account. Admin only."""
    service = UserService(db)
    return UserRead.model_validate(service.update(user_id, user_in))


@router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_user(
    user_id: UUID,
    db: Session = Depends(get_db),
    _=Depends(require_roles(UserRole.ADMIN)),
) -> None:
    """Delete a user account. Admin only."""
    service = UserService(db)
    service.delete(user_id)
