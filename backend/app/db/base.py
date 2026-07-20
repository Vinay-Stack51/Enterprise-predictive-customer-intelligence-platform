"""
SQLAlchemy declarative base and shared mixins.

All ORM models in `app/models/` inherit from `Base`. This module also
provides common mixins (UUID primary key, timestamps) to avoid repeating
boilerplate across every model definition.
"""

import enum
import uuid
from datetime import datetime

from sqlalchemy import Column, DateTime
from sqlalchemy import Enum as SAEnum
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import declarative_base

Base = declarative_base()


def pg_enum(enum_cls: type[enum.Enum], name: str) -> SAEnum:
    """
    Build a SQLAlchemy `Enum` column type correctly bound to a Python
    `str` `Enum`'s *values* rather than its *member names*.

    SQLAlchemy's `Enum(SomeEnum)` defaults to binding parameters using
    `SomeEnum.MEMBER.name` (e.g. "ADMIN"), not `.value` (e.g. "admin"),
    unless `values_callable` is supplied. Since every native Postgres
    ENUM type in this schema was created with lowercase values matching
    each Python enum's `.value` (see `alembic/versions/0001_initial_schema.py`),
    omitting `values_callable` causes every query or insert using a
    Python enum member to fail with `invalid input value for enum ...`
    — confirmed via the initial backend test run. All Enum-typed
    columns must be declared through this helper, not `Enum(...)` directly.
    """
    return SAEnum(enum_cls, name=name, values_callable=lambda x: [e.value for e in x])


class UUIDPrimaryKeyMixin:
    """Mixin providing a UUID primary key column named `id`."""

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        unique=True,
        nullable=False,
    )


class TimestampMixin:
    """Mixin providing `created_at` and `updated_at` audit columns."""

    created_at = Column(
        DateTime(timezone=True),
        default=datetime.utcnow,
        nullable=False,
    )
    updated_at = Column(
        DateTime(timezone=True),
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )

