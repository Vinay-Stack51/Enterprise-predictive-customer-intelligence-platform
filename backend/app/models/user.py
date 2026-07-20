"""User ORM model — authentication identity for agents/managers/admins."""

from sqlalchemy import Boolean, Column, String
from sqlalchemy.orm import relationship

from app.core.constants import UserRole
from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin, pg_enum


class User(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "users"

    email = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(255), nullable=False)
    role = Column(pg_enum(UserRole, "user_role"), nullable=False, default=UserRole.AGENT)
    is_active = Column(Boolean, default=True, nullable=False)

    agent_profile = relationship(
        "Agent", back_populates="user", uselist=False, cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<User id={self.id} email={self.email} role={self.role}>"
