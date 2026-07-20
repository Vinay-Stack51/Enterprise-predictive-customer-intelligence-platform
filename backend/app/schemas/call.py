"""Pydantic schemas for the Call entity."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.core.constants import CallChannel, CallStatus


class CallBase(BaseModel):
    customer_id: UUID
    agent_id: UUID | None = None
    channel: CallChannel


class CallCreate(CallBase):
    pass


class CallUpdate(BaseModel):
    agent_id: UUID | None = None
    status: CallStatus | None = None
    audio_file_path: str | None = Field(default=None, max_length=512)
    duration_seconds: int | None = Field(default=None, ge=0)


class CallRead(CallBase):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    status: CallStatus
    audio_file_path: str | None
    duration_seconds: int | None
