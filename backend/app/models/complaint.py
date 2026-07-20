"""Complaint ORM model — derived record when a call is classified as a complaint."""

from sqlalchemy import Column, ForeignKey, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from app.core.constants import ComplaintSeverity, ComplaintStatus
from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin, pg_enum


class Complaint(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "complaints"

    call_id = Column(
        UUID(as_uuid=True),
        ForeignKey("calls.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    category = Column(Text, nullable=False)
    severity = Column(
        pg_enum(ComplaintSeverity, "complaint_severity"),
        nullable=False,
        default=ComplaintSeverity.LOW,
    )
    status = Column(
        pg_enum(ComplaintStatus, "complaint_status"),
        nullable=False,
        default=ComplaintStatus.OPEN,
    )
    summary = Column(Text, nullable=True)

    call = relationship("Call", back_populates="complaints")

    def __repr__(self) -> str:
        return f"<Complaint id={self.id} severity={self.severity}>"
