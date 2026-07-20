"""Pydantic schemas for the Transcript entity."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class TranscriptBase(BaseModel):
    call_id: UUID
    raw_text: str = Field(..., min_length=1)
    language: str | None = None
    stt_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    stt_model_version: str | None = None


class TranscriptCreate(TranscriptBase):
    pass


class TranscriptRead(TranscriptBase):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
