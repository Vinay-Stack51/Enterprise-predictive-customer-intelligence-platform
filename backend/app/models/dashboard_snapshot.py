"""
DashboardSnapshot ORM model.

Stores precomputed periodic aggregates (e.g. daily churn summary, weekly
escalation summary) so the manager dashboard can render quickly without
recomputing heavy aggregations on every request. Since the stack excludes
Redis, this table acts as the materialized-view / cache substitute.
"""

from sqlalchemy import Column, Date
from sqlalchemy.dialects.postgresql import JSONB

from app.core.constants import DashboardSnapshotType
from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin, pg_enum


class DashboardSnapshot(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "dashboard_snapshots"

    snapshot_type = Column(
        pg_enum(DashboardSnapshotType, "dashboard_snapshot_type"),
        nullable=False,
        index=True,
    )
    period_start = Column(Date, nullable=False, index=True)
    period_end = Column(Date, nullable=False)
    data = Column(JSONB, nullable=False)

    def __repr__(self) -> str:
        return f"<DashboardSnapshot id={self.id} type={self.snapshot_type}>"
