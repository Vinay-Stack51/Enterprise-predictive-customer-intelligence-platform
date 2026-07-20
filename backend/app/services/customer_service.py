"""Customer service: business logic for customer CRUD operations."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.orm import Session

from app.core.exceptions import AlreadyExistsError, NotFoundError
from app.core.logging import get_logger
from app.models.customer import Customer
from app.repositories.customer_repository import CustomerRepository
from app.schemas.customer import CustomerCreate, CustomerUpdate

logger = get_logger(__name__)


class CustomerService:
    def __init__(self, db: Session) -> None:
        self.repo = CustomerRepository(db)

    def create(self, customer_in: CustomerCreate) -> Customer:
        existing = self.repo.get_by_email(customer_in.email)
        if existing is not None:
            raise AlreadyExistsError(detail="A customer with this email already exists")
        customer = self.repo.create(customer_in.model_dump())
        logger.info("Created customer", extra={"customer_id": str(customer.id)})
        return customer

    def get(self, customer_id: UUID) -> Customer:
        customer = self.repo.get(customer_id)
        if customer is None:
            raise NotFoundError(detail="Customer not found")
        return customer

    def list(self, skip: int = 0, limit: int = 100) -> list[Customer]:
        return self.repo.get_multi(skip=skip, limit=limit)

    def update(self, customer_id: UUID, customer_in: CustomerUpdate) -> Customer:
        customer = self.get(customer_id)
        updated = self.repo.update(
            customer, customer_in.model_dump(exclude_unset=True)
        )
        logger.info("Updated customer", extra={"customer_id": str(customer_id)})
        return updated

    def delete(self, customer_id: UUID) -> None:
        customer = self.get(customer_id)
        self.repo.delete(customer)
        logger.info("Deleted customer", extra={"customer_id": str(customer_id)})
