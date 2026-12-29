"""
Database initialization helpers.

Used at application startup (and by test fixtures) to ensure the schema
exists (when running with SQLite fallback) and a default admin user is
present. In PostgreSQL production deployments, schema migrations are
managed by Alembic (`alembic upgrade head`).
"""

from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.constants import UserRole
from app.core.logging import get_logger
from app.core.security import hash_password
from app.db.base import Base
from app.models.user import User

logger = get_logger(__name__)


def ensure_schema_if_sqlite(bind) -> None:
    """Create tables automatically only when SQLite fallback is enabled."""
    if bind.dialect.name == "sqlite":
        import app.models  # noqa: F401 — ensure all models registered on metadata

        Base.metadata.create_all(bind=bind)
        logger.info("Ensured SQLite schema tables exist")


def init_db(db: Session) -> None:
    """Ensure a default admin user exists so the platform is operable on first boot."""
    bind = db.get_bind()
    ensure_schema_if_sqlite(bind)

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
