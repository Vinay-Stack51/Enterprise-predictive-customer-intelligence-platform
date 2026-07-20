"""User service: business logic for user account administration."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.core.security import hash_password
from app.models.user import User
from app.repositories.user_repository import UserRepository
from app.schemas.user import UserUpdate

logger = get_logger(__name__)


class UserService:
    def __init__(self, db: Session) -> None:
        self.repo = UserRepository(db)

    def get(self, user_id: UUID) -> User:
        user = self.repo.get(user_id)
        if user is None:
            raise NotFoundError(detail="User not found")
        return user

    def list(self, skip: int = 0, limit: int = 100) -> list[User]:
        return self.repo.get_multi(skip=skip, limit=limit)

    def update(self, user_id: UUID, user_in: UserUpdate) -> User:
        user = self.get(user_id)
        update_data = user_in.model_dump(exclude_unset=True)
        if "password" in update_data and update_data["password"]:
            update_data["hashed_password"] = hash_password(update_data.pop("password"))
        elif "password" in update_data:
            update_data.pop("password")
        updated = self.repo.update(user, update_data)
        logger.info("Updated user", extra={"user_id": str(user_id)})
        return updated

    def delete(self, user_id: UUID) -> None:
        user = self.get(user_id)
        self.repo.delete(user)
        logger.info("Deleted user", extra={"user_id": str(user_id)})
