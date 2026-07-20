"""
Database initialization helpers.

Used at application startup (and by test fixtures) to ensure the schema
exists and a default admin user is present. Actual schema creation in
production is handled by Alembic migrations; this module only seeds
essential bootstrap data.
"""

from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.constants import UserRole
from app.core.logging import get_logger
from app.core.security import hash_password
from app.models.user import User

logger = get_logger(__name__)


def init_db(db: Session) -> None:
    """Ensure a default admin user exists so the platform is operable on first boot."""
    existing_admin = db.query(User).filter(User.role == UserRole.ADMIN).first()
    if existing_admin is not None:
        logger.info("Admin user already present, skipping seed.")
        return

    admin = User(
        email="admin@cx-platform.local",
        hashed_password=hash_password("ChangeMe123!"),
        full_name="Platform Administrator",
        role=UserRole.ADMIN,
        is_active=True,
    )
    db.add(admin)
    db.commit()
    logger.info(
        "Seeded default admin user",
        extra={"email": admin.email, "environment": settings.ENVIRONMENT},
    )
