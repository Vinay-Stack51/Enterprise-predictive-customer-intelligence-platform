"""
SQLAlchemy declarative base and shared mixins.

All ORM models in `app/models/` inherit from `Base`. Provides portable
column types (`GUID`, `JSONType`) that compile to native PostgreSQL
`UUID`/`JSONB` in production and cleanly fall back to portable types
under SQLite for local development/testing without requiring a live
Postgres server.
"""

import enum
import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, CHAR, Column, DateTime
from sqlalchemy import Enum as SAEnum
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.orm import declarative_base
from sqlalchemy.types import TypeDecorator

Base = declarative_base()


class GUID(TypeDecorator):
    """Platform-independent UUID type (native Postgres UUID, CHAR(36) on SQLite)."""

    impl = CHAR(36)
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(PGUUID(as_uuid=True))
        return dialect.type_descriptor(CHAR(36))

    def process_bind_param(self, value, dialect):
        if value is None:
            return value
        if dialect.name == "postgresql":
            return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
        return str(value)

    def process_result_value(self, value, dialect):
        if value is None:
            return value
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


JSONType = JSON().with_variant(JSONB(), "postgresql")


def pg_enum(enum_cls: type[enum.Enum], name: str) -> SAEnum:
    """
    Build a SQLAlchemy `Enum` column bound to Python enum `.value` strings.
    Matches the native lowercase Postgres ENUM types defined in Alembic.
    """
    return SAEnum(
        enum_cls,
        name=name,
        values_callable=lambda x: [e.value for e in x],
        native_enum=True,
    )


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class UUIDPrimaryKeyMixin:
    """Mixin providing a UUID primary key column named `id`."""

    id = Column(
        GUID(),
        primary_key=True,
        default=uuid.uuid4,
        unique=True,
        nullable=False,
    )


class TimestampMixin:
    """Mixin providing timezone-aware `created_at` and `updated_at` columns."""

    created_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )
    updated_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )
