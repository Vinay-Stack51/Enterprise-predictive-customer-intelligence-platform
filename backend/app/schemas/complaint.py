"""Pydantic schemas for the Complaint entity."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.core.constants import ComplaintSeverity, ComplaintStatus


class ComplaintBase(BaseModel):
    call_id: UUID
    category: str = Field(..., min_length=1)
    severity: ComplaintSeverity = ComplaintSeverity.LOW
    status: ComplaintStatus = ComplaintStatus.OPEN
    summary: str | None = None


class ComplaintCreate(ComplaintBase):
    pass


class ComplaintUpdate(BaseModel):
    severity: ComplaintSeverity | None = None
    status: ComplaintStatus | None = None
    summary: str | None = None


class ComplaintRead(ComplaintBase):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
