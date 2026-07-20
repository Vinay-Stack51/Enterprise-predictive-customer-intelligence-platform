"""Transcript ORM model — speech-to-text output for a call."""

from sqlalchemy import Column, Float, ForeignKey, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class Transcript(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "transcripts"

    call_id = Column(
        UUID(as_uuid=True),
        ForeignKey("calls.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    raw_text = Column(Text, nullable=False)
    language = Column(Text, nullable=True)
    stt_confidence = Column(Float, nullable=True)
    stt_model_version = Column(Text, nullable=True)

    call = relationship("Call", back_populates="transcripts")

    def __repr__(self) -> str:
        return f"<Transcript id={self.id} call_id={self.call_id}>"
