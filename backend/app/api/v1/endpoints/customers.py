"""Customer CRUD endpoints."""

from uuid import UUID

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.core.constants import UserRole
from app.db.session import get_db
from app.schemas.customer import CustomerCreate, CustomerRead, CustomerUpdate
from app.services.customer_service import CustomerService

router = APIRouter(prefix="/customers", tags=["customers"])


@router.post(
    "",
    response_model=CustomerRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER, UserRole.AGENT))],
)
def create_customer(customer_in: CustomerCreate, db: Session = Depends(get_db)) -> CustomerRead:
    """Create a new customer record."""
    service = CustomerService(db)
    return CustomerRead.model_validate(service.create(customer_in))


@router.get("", response_model=list[CustomerRead], dependencies=[Depends(get_current_user)])
def list_customers(
    skip: int = 0, limit: int = 100, db: Session = Depends(get_db)
) -> list[CustomerRead]:
    """List customers with pagination."""
    service = CustomerService(db)
    return [CustomerRead.model_validate(c) for c in service.list(skip=skip, limit=limit)]


@router.get("/{customer_id}", response_model=CustomerRead, dependencies=[Depends(get_current_user)])
def get_customer(customer_id: UUID, db: Session = Depends(get_db)) -> CustomerRead:
    """Retrieve a single customer by id."""
    service = CustomerService(db)
    return CustomerRead.model_validate(service.get(customer_id))


@router.patch(
    "/{customer_id}",
    response_model=CustomerRead,
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER, UserRole.AGENT))],
)
def update_customer(
    customer_id: UUID, customer_in: CustomerUpdate, db: Session = Depends(get_db)
) -> CustomerRead:
    """Update a customer record."""
    service = CustomerService(db)
    return CustomerRead.model_validate(service.update(customer_id, customer_in))


@router.delete(
    "/{customer_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER))],
)
def delete_customer(customer_id: UUID, db: Session = Depends(get_db)) -> None:
    """Delete a customer record. Admin/Manager only."""
    service = CustomerService(db)
    service.delete(customer_id)
