"""Agent ORM model — support agent profile linked 1:1 to a User account."""

from sqlalchemy import Column, ForeignKey, Integer, String
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class Agent(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "agents"

    user_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    employee_code = Column(String(50), unique=True, nullable=False)
    department = Column(String(100), nullable=True)
    seniority_level = Column(String(50), nullable=True)
    max_concurrent_calls = Column(Integer, default=1, nullable=False)

    user = relationship("User", back_populates="agent_profile")
    calls = relationship("Call", back_populates="agent")

    def __repr__(self) -> str:
        return f"<Agent id={self.id} employee_code={self.employee_code}>"
