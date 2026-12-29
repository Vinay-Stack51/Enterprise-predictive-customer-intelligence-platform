"""
Product Analytics ORM models.

Logically separate from Customer Intelligence (`customers`, `calls`,
`transcripts`, `predictions`, `complaints`): these tables track the
*software application users* interacting with the platform itself —
their sessions, events, feature usage, and product feedback.

All tables use portable `GUID` / `JSONType` columns so PostgreSQL gets
native UUID/JSONB types while SQLite fallback works identically.
"""

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from app.db.base import GUID, JSONType, Base, TimestampMixin, UUIDPrimaryKeyMixin, utc_now


class ProductUser(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Represents a user interacting with the software application."""

    __tablename__ = "product_users"

    external_user_key = Column(String(255), unique=True, nullable=False, index=True)
    auth_user_id = Column(
        GUID(),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    display_name = Column(String(255), nullable=False)
    email = Column(String(255), nullable=True, index=True)
    role = Column(String(50), nullable=False, default="member")
    plan_tier = Column(String(50), nullable=False, default="standard")
    registered_at = Column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)
    first_seen_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    last_seen_at = Column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)
    is_sample_data = Column(Boolean, default=False, nullable=False, index=True)

    sessions = relationship(
        "ProductSession", back_populates="product_user", cascade="all, delete-orphan"
    )
    events = relationship(
        "ProductEvent", back_populates="product_user", cascade="all, delete-orphan"
    )
    feature_usages = relationship(
        "ProductFeatureUsage", back_populates="product_user", cascade="all, delete-orphan"
    )
    feedback_entries = relationship(
        "ProductFeedback", back_populates="product_user", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<ProductUser id={self.id} key={self.external_user_key} sample={self.is_sample_data}>"


class ProductSession(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Represents a single user interaction session inside the application."""

    __tablename__ = "product_sessions"

    product_user_id = Column(
        GUID(),
        ForeignKey("product_users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    session_key = Column(String(128), unique=True, nullable=False, index=True)
    started_at = Column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)
    ended_at = Column(DateTime(timezone=True), nullable=True)
    duration_seconds = Column(Integer, nullable=True)
    status = Column(String(32), nullable=False, default="active", index=True)  # active|completed|abandoned
    device_type = Column(String(64), nullable=True)
    browser = Column(String(64), nullable=True)
    entry_page = Column(String(128), nullable=True)
    event_count = Column(Integer, nullable=False, default=0)
    is_sample_data = Column(Boolean, default=False, nullable=False, index=True)

    product_user = relationship("ProductUser", back_populates="sessions")
    events = relationship("ProductEvent", back_populates="session")
    feedback_entries = relationship("ProductFeedback", back_populates="session")

    def __repr__(self) -> str:
        return f"<ProductSession id={self.id} key={self.session_key} status={self.status}>"


class ProductEvent(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Granular product interaction event (login, dashboard_visit, feature_used, etc.)."""

    __tablename__ = "product_events"
    __table_args__ = (
        Index("ix_product_events_name_occurred", "event_name", "occurred_at"),
        Index("ix_product_events_feature_occurred", "feature_name", "occurred_at"),
    )

    product_user_id = Column(
        GUID(),
        ForeignKey("product_users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    session_id = Column(
        GUID(),
        ForeignKey("product_sessions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    event_name = Column(String(128), nullable=False, index=True)
    feature_name = Column(String(128), nullable=False, index=True)
    workflow_name = Column(String(128), nullable=True, index=True)
    occurred_at = Column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)
    event_metadata = Column(JSONType, nullable=True)
    is_sample_data = Column(Boolean, default=False, nullable=False, index=True)

    product_user = relationship("ProductUser", back_populates="events")
    session = relationship("ProductSession", back_populates="events")

    def __repr__(self) -> str:
        return f"<ProductEvent id={self.id} event={self.event_name} feature={self.feature_name}>"


class ProductFeatureUsage(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Normalized per-user, per-feature usage aggregate."""

    __tablename__ = "product_feature_usage"
    __table_args__ = (
        UniqueConstraint("product_user_id", "feature_name", name="uq_product_user_feature"),
    )

    product_user_id = Column(
        GUID(),
        ForeignKey("product_users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    feature_name = Column(String(128), nullable=False, index=True)
    usage_count = Column(Integer, nullable=False, default=1)
    first_used_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    last_used_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    is_sample_data = Column(Boolean, default=False, nullable=False, index=True)

    product_user = relationship("ProductUser", back_populates="feature_usages")

    def __repr__(self) -> str:
        return f"<ProductFeatureUsage user={self.product_user_id} feature={self.feature_name} count={self.usage_count}>"


class ProductFeedback(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """User-submitted in-app product feedback and ratings."""

    __tablename__ = "product_feedback"

    product_user_id = Column(
        GUID(),
        ForeignKey("product_users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    session_id = Column(
        GUID(),
        ForeignKey("product_sessions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    feature_name = Column(String(128), nullable=True, index=True)
    category = Column(String(64), nullable=False, default="general", index=True)
    rating = Column(Integer, nullable=False)  # 1..5
    sentiment = Column(String(32), nullable=False, index=True)  # Positive|Neutral|Negative
    comment = Column(Text, nullable=True)
    submitted_at = Column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)
    is_sample_data = Column(Boolean, default=False, nullable=False, index=True)

    product_user = relationship("ProductUser", back_populates="feedback_entries")
    session = relationship("ProductSession", back_populates="feedback_entries")

    def __repr__(self) -> str:
        return f"<ProductFeedback id={self.id} rating={self.rating} category={self.category}>"
