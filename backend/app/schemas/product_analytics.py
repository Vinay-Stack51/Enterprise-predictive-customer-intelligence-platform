"""Pydantic schemas for the Product Analytics module."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

ALLOWED_FEEDBACK_CATEGORIES = Literal[
    "ux",
    "performance",
    "bug",
    "feature_request",
    "reliability",
    "general",
]


class ProductEventCreate(BaseModel):
    event_name: str = Field(..., min_length=1, max_length=128)
    feature_name: str = Field(default="general", min_length=1, max_length=128)
    workflow_name: str | None = Field(default=None, max_length=128)
    session_key: str | None = Field(default=None, max_length=128)
    user_key: str | None = Field(default=None, max_length=255)
    display_name: str | None = Field(default=None, max_length=255)
    email: str | None = Field(default=None, max_length=255)
    role: str | None = Field(default=None, max_length=50)
    plan_tier: str | None = Field(default=None, max_length=50)
    occurred_at: datetime | None = None
    event_metadata: dict[str, Any] | None = None


class ProductEventBatchCreate(BaseModel):
    events: list[ProductEventCreate] = Field(..., min_length=1, max_length=200)


class ProductSessionStartRequest(BaseModel):
    session_key: str | None = Field(default=None, max_length=128)
    device_type: str | None = Field(default="desktop", max_length=64)
    browser: str | None = Field(default=None, max_length=64)
    entry_page: str | None = Field(default="Overview Dashboard", max_length=128)


class ProductSessionEndRequest(BaseModel):
    status: Literal["completed", "abandoned"] = "completed"


class ProductFeedbackCreate(BaseModel):
    feature_name: str | None = Field(default=None, max_length=128)
    category: ALLOWED_FEEDBACK_CATEGORIES = "general"
    rating: int = Field(..., ge=1, le=5)
    comment: str | None = Field(default=None, max_length=2000)
    session_key: str | None = Field(default=None, max_length=128)


class CustomFunnelRequest(BaseModel):
    name: str = Field(default="Custom Funnel", min_length=1, max_length=128)
    steps: list[str] = Field(..., min_length=2, max_length=10)
    days: int = Field(default=60, ge=1, le=365)
    include_sample: bool = True


class ProductEventRead(BaseModel):
    id: UUID
    product_user_id: UUID
    session_id: UUID | None = None
    event_name: str
    feature_name: str
    workflow_name: str | None = None
    occurred_at: datetime
    event_metadata: dict[str, Any] | None = None
    is_sample_data: bool
