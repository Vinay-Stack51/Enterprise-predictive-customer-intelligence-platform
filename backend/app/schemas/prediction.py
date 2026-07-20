"""Pydantic schemas for the Prediction entity."""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.core.constants import PredictionType


class PredictionBase(BaseModel):
    call_id: UUID
    prediction_type: PredictionType
    payload: dict[str, Any]
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    model_version: float | None = None


class PredictionCreate(PredictionBase):
    pass


class PredictionRead(PredictionBase):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
