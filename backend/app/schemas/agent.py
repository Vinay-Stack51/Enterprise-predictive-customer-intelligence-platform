"""Pydantic schemas for the Agent entity."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class AgentBase(BaseModel):
    employee_code: str = Field(..., min_length=1, max_length=50)
    department: str | None = Field(default=None, max_length=100)
    seniority_level: str | None = Field(default=None, max_length=50)
    max_concurrent_calls: int = Field(default=1, ge=1)


class AgentCreate(AgentBase):
    user_id: UUID


class AgentUpdate(BaseModel):
    department: str | None = Field(default=None, max_length=100)
    seniority_level: str | None = Field(default=None, max_length=50)
    max_concurrent_calls: int | None = Field(default=None, ge=1)


class AgentRead(AgentBase):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID
