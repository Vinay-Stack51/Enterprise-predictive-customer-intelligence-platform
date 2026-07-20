"""Call ORM model — a single support call/interaction event."""

from sqlalchemy import Column, ForeignKey, Integer, String
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from app.core.constants import CallChannel, CallStatus
from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin, pg_enum


class Call(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "calls"

    customer_id = Column(
        UUID(as_uuid=True),
        ForeignKey("customers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    agent_id = Column(
        UUID(as_uuid=True),
        ForeignKey("agents.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    channel = Column(pg_enum(CallChannel, "call_channel"), nullable=False)
    status = Column(
        pg_enum(CallStatus, "call_status"), nullable=False, default=CallStatus.IN_PROGRESS
    )
    audio_file_path = Column(String(512), nullable=True)
    duration_seconds = Column(Integer, nullable=True)

    customer = relationship("Customer", back_populates="calls")
    agent = relationship("Agent", back_populates="calls")
    transcripts = relationship(
        "Transcript", back_populates="call", cascade="all, delete-orphan"
    )
    predictions = relationship(
        "Prediction", back_populates="call", cascade="all, delete-orphan"
    )
    complaints = relationship(
        "Complaint", back_populates="call", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Call id={self.id} status={self.status}>"
