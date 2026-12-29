"""add product analytics tables

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-28

Creates the dedicated Product Analytics schema tables (logically separate
from Customer Intelligence): product_users, product_sessions,
product_events, product_feature_usage, and product_feedback.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "product_users",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("external_user_key", sa.String(255), nullable=False, unique=True),
        sa.Column(
            "auth_user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("display_name", sa.String(255), nullable=False),
        sa.Column("email", sa.String(255), nullable=True),
        sa.Column("role", sa.String(50), nullable=False, server_default="member"),
        sa.Column("plan_tier", sa.String(50), nullable=False, server_default="standard"),
        sa.Column("registered_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("first_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("is_sample_data", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_product_users_external_user_key", "product_users", ["external_user_key"])
    op.create_index("ix_product_users_auth_user_id", "product_users", ["auth_user_id"])
    op.create_index("ix_product_users_email", "product_users", ["email"])
    op.create_index("ix_product_users_registered_at", "product_users", ["registered_at"])
    op.create_index("ix_product_users_last_seen_at", "product_users", ["last_seen_at"])
    op.create_index("ix_product_users_is_sample_data", "product_users", ["is_sample_data"])

    op.create_table(
        "product_sessions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "product_user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("product_users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("session_key", sa.String(128), nullable=False, unique=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_seconds", sa.Integer, nullable=True),
        sa.Column("status", sa.String(32), nullable=False, server_default="active"),
        sa.Column("device_type", sa.String(64), nullable=True),
        sa.Column("browser", sa.String(64), nullable=True),
        sa.Column("entry_page", sa.String(128), nullable=True),
        sa.Column("event_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("is_sample_data", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_product_sessions_product_user_id", "product_sessions", ["product_user_id"])
    op.create_index("ix_product_sessions_session_key", "product_sessions", ["session_key"])
    op.create_index("ix_product_sessions_started_at", "product_sessions", ["started_at"])
    op.create_index("ix_product_sessions_status", "product_sessions", ["status"])
    op.create_index("ix_product_sessions_is_sample_data", "product_sessions", ["is_sample_data"])

    op.create_table(
        "product_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "product_user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("product_users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "session_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("product_sessions.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("event_name", sa.String(128), nullable=False),
        sa.Column("feature_name", sa.String(128), nullable=False),
        sa.Column("workflow_name", sa.String(128), nullable=True),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("event_metadata", postgresql.JSONB, nullable=True),
        sa.Column("is_sample_data", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_product_events_product_user_id", "product_events", ["product_user_id"])
    op.create_index("ix_product_events_session_id", "product_events", ["session_id"])
    op.create_index("ix_product_events_event_name", "product_events", ["event_name"])
    op.create_index("ix_product_events_feature_name", "product_events", ["feature_name"])
    op.create_index("ix_product_events_workflow_name", "product_events", ["workflow_name"])
    op.create_index("ix_product_events_occurred_at", "product_events", ["occurred_at"])
    op.create_index("ix_product_events_is_sample_data", "product_events", ["is_sample_data"])
    op.create_index("ix_product_events_name_occurred", "product_events", ["event_name", "occurred_at"])
    op.create_index("ix_product_events_feature_occurred", "product_events", ["feature_name", "occurred_at"])

    op.create_table(
        "product_feature_usage",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "product_user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("product_users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("feature_name", sa.String(128), nullable=False),
        sa.Column("usage_count", sa.Integer, nullable=False, server_default="1"),
        sa.Column("first_used_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("is_sample_data", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("product_user_id", "feature_name", name="uq_product_user_feature"),
    )
    op.create_index("ix_product_feature_usage_product_user_id", "product_feature_usage", ["product_user_id"])
    op.create_index("ix_product_feature_usage_feature_name", "product_feature_usage", ["feature_name"])
    op.create_index("ix_product_feature_usage_is_sample_data", "product_feature_usage", ["is_sample_data"])

    op.create_table(
        "product_feedback",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "product_user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("product_users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "session_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("product_sessions.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("feature_name", sa.String(128), nullable=True),
        sa.Column("category", sa.String(64), nullable=False, server_default="general"),
        sa.Column("rating", sa.Integer, nullable=False),
        sa.Column("sentiment", sa.String(32), nullable=False),
        sa.Column("comment", sa.Text, nullable=True),
        sa.Column("submitted_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("is_sample_data", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_product_feedback_product_user_id", "product_feedback", ["product_user_id"])
    op.create_index("ix_product_feedback_session_id", "product_feedback", ["session_id"])
    op.create_index("ix_product_feedback_feature_name", "product_feedback", ["feature_name"])
    op.create_index("ix_product_feedback_category", "product_feedback", ["category"])
    op.create_index("ix_product_feedback_sentiment", "product_feedback", ["sentiment"])
    op.create_index("ix_product_feedback_submitted_at", "product_feedback", ["submitted_at"])
    op.create_index("ix_product_feedback_is_sample_data", "product_feedback", ["is_sample_data"])


def downgrade() -> None:
    op.drop_table("product_feedback")
    op.drop_table("product_feature_usage")
    op.drop_table("product_events")
    op.drop_table("product_sessions")
    op.drop_table("product_users")
