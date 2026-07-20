"""
Prediction ORM model.

A single flexible table holding the output of every ML model in the
pipeline. `prediction_type` discriminates which model produced the row,
and `payload` (JSONB) holds model-specific structured output (e.g. emotion
class probabilities vs. a churn probability score vs. a forecast series).

This design avoids creating nine near-identical tables while still
allowing strict typing of the discriminator and efficient querying via
a composite index on (call_id, prediction_type).
"""

from sqlalchemy import Column, Float, ForeignKey, Index
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import relationship

from app.core.constants import PredictionType
from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin, pg_enum


class Prediction(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "predictions"
    __table_args__ = (
        Index("ix_predictions_call_type", "call_id", "prediction_type"),
    )

    call_id = Column(
        UUID(as_uuid=True),
        ForeignKey("calls.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    prediction_type = Column(
        pg_enum(PredictionType, "prediction_type"), nullable=False, index=True
    )
    payload = Column(JSONB, nullable=False)
    confidence = Column(Float, nullable=True)
    model_version = Column(Float, nullable=True)

    call = relationship("Call", back_populates="predictions")

    def __repr__(self) -> str:
        return f"<Prediction id={self.id} type={self.prediction_type}>"
