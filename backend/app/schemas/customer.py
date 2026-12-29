"""Pydantic schemas for the Customer entity."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class CustomerBase(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=255)
    email: EmailStr
    phone_number: str | None = Field(default=None, max_length=50)
    account_tier: str = Field(default="standard", max_length=50)
    tenure_months: int = Field(default=0, ge=0)
    lifetime_value: float = Field(default=0.0, ge=0.0)
    region: str | None = Field(default=None, max_length=100)


class CustomerCreate(CustomerBase):
    pass


class CustomerUpdate(BaseModel):
    full_name: str | None = Field(default=None, min_length=1, max_length=255)
    phone_number: str | None = Field(default=None, max_length=50)
    account_tier: str | None = Field(default=None, max_length=50)
    tenure_months: int | None = Field(default=None, ge=0)
    lifetime_value: float | None = Field(default=None, ge=0.0)
    region: str | None = Field(default=None, max_length=100)


class CustomerRead(CustomerBase):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: str  # allow synthetic demo domains such as `.example` on read
