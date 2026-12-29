"""
Authentication service: login, token refresh, and user registration
business logic, sitting between the API layer and the User repository.
"""

import jwt
from sqlalchemy.orm import Session

from app.core.constants import UserRole
from app.core.exceptions import (
    AlreadyExistsError,
    InactiveUserError,
    InvalidCredentialsError,
)
from app.core.logging import get_logger
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.models.user import User
from app.repositories.user_repository import UserRepository
from app.schemas.auth import TokenResponse
from app.schemas.user import UserCreate

logger = get_logger(__name__)


class AuthService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.user_repo = UserRepository(db)

    def register(self, user_in: UserCreate) -> User:
        normalized_email = user_in.email.strip().lower()
        existing = self.user_repo.get_by_email(normalized_email)
        if existing is not None:
            raise AlreadyExistsError(detail="A user with this email already exists")

        user = self.user_repo.create(
            {
                "email": normalized_email,
                "hashed_password": hash_password(user_in.password),
                "full_name": user_in.full_name,
                "role": user_in.role,
            }
        )
        logger.info("Registered new user", extra={"user_id": str(user.id)})
        return user

    def authenticate(self, email: str, password: str) -> User:
        normalized_email = email.strip().lower()
        user = self.user_repo.get_by_email(normalized_email)
        if user is None or not verify_password(password, user.hashed_password):
            raise InvalidCredentialsError()
        if not user.is_active:
            raise InactiveUserError()
        return user

    def login(self, email: str, password: str) -> TokenResponse:
        user = self.authenticate(email, password)
        access_token = create_access_token(subject=str(user.id), role=user.role.value)
        refresh_token = create_refresh_token(subject=str(user.id), role=user.role.value)
        logger.info("User logged in", extra={"user_id": str(user.id)})
        return TokenResponse(access_token=access_token, refresh_token=refresh_token)

    def refresh(self, refresh_token: str) -> TokenResponse:
        try:
            payload = decode_token(refresh_token)
        except jwt.PyJWTError:
            raise InvalidCredentialsError(detail="Invalid or expired refresh token") from None

        if payload.get("type") != "refresh":
            raise InvalidCredentialsError(detail="Invalid token type for refresh")

        from uuid import UUID

        user_id = payload.get("sub")
        try:
            user_uuid = UUID(str(user_id))
        except (TypeError, ValueError):
            raise InvalidCredentialsError(detail="Invalid refresh token subject") from None
        user = self.user_repo.get(user_uuid)
        if user is None or not user.is_active:
            raise InvalidCredentialsError(detail="User no longer active")

        new_access = create_access_token(subject=str(user.id), role=user.role.value)
        new_refresh = create_refresh_token(subject=str(user.id), role=user.role.value)
        return TokenResponse(access_token=new_access, refresh_token=new_refresh)
