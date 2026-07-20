"""Customer ORM model — the end customer generating support calls."""

from sqlalchemy import Column, Float, Integer, String
from sqlalchemy.orm import relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class Customer(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "customers"

    full_name = Column(String(255), nullable=False)
    email = Column(String(255), unique=True, nullable=False, index=True)
    phone_number = Column(String(50), nullable=True)
    account_tier = Column(String(50), nullable=False, default="standard")
    tenure_months = Column(Integer, nullable=False, default=0)
    lifetime_value = Column(Float, nullable=False, default=0.0)
    region = Column(String(100), nullable=True)

    calls = relationship("Call", back_populates="customer", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<Customer id={self.id} email={self.email}>"
