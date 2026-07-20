"""initial schema

Revision ID: 0001
Revises:
Create Date: 2026-07-06

Creates all core tables for the Enterprise Predictive Customer Intelligence
Platform: users, agents, customers, calls, transcripts, predictions,
complaints, dashboard_snapshots — along with their native Postgres ENUM
types and foreign-key relationships.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # --- Enum types ---
    # `create_type=False` on each: we explicitly create these below via
    # `.create(bind, checkfirst=True)`, so passing the same ENUM object into
    # `op.create_table(...)` must not also auto-create it — SQLAlchemy's
    # default behavior is to create a Postgres ENUM type automatically the
    # first time it's used as a column type, which would otherwise attempt
    # a second, duplicate `CREATE TYPE` and fail with "type already exists".
    user_role = postgresql.ENUM(
        "admin", "manager", "agent", name="user_role", create_type=False
    )
    call_channel = postgresql.ENUM(
        "phone", "voip", "uploaded_audio", name="call_channel", create_type=False
    )
    call_status = postgresql.ENUM(
        "in_progress", "completed", "failed", "escalated", name="call_status", create_type=False
    )
    prediction_type = postgresql.ENUM(
        "emotion",
        "intent",
        "complaint_classification",
        "escalation",
        "churn",
        "resolution_time",
        "satisfaction",
        "complaint_volume_forecast",
        "severity",
        name="prediction_type",
        create_type=False,
    )
    complaint_severity = postgresql.ENUM(
        "low", "medium", "high", "critical", name="complaint_severity", create_type=False
    )
    complaint_status = postgresql.ENUM(
        "open", "in_review", "resolved", "dismissed", name="complaint_status", create_type=False
    )
    dashboard_snapshot_type = postgresql.ENUM(
        "daily_churn_summary",
        "daily_complaint_trend",
        "weekly_escalation_summary",
        "weekly_satisfaction_summary",
        name="dashboard_snapshot_type",
        create_type=False,
    )

    bind = op.get_bind()
    user_role.create(bind, checkfirst=True)
    call_channel.create(bind, checkfirst=True)
    call_status.create(bind, checkfirst=True)
    prediction_type.create(bind, checkfirst=True)
    complaint_severity.create(bind, checkfirst=True)
    complaint_status.create(bind, checkfirst=True)
    dashboard_snapshot_type.create(bind, checkfirst=True)

    # --- users ---
    op.create_table(
        "users",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("email", sa.String(255), nullable=False, unique=True),
        sa.Column("hashed_password", sa.String(255), nullable=False),
        sa.Column("full_name", sa.String(255), nullable=False),
        sa.Column("role", user_role, nullable=False, server_default="agent"),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_users_email", "users", ["email"])

    # --- customers ---
    op.create_table(
        "customers",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("full_name", sa.String(255), nullable=False),
        sa.Column("email", sa.String(255), nullable=False, unique=True),
        sa.Column("phone_number", sa.String(50), nullable=True),
        sa.Column("account_tier", sa.String(50), nullable=False, server_default="standard"),
        sa.Column("tenure_months", sa.Integer, nullable=False, server_default="0"),
        sa.Column("lifetime_value", sa.Float, nullable=False, server_default="0"),
        sa.Column("region", sa.String(100), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_customers_email", "customers", ["email"])

    # --- agents ---
    op.create_table(
        "agents",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column("employee_code", sa.String(50), nullable=False, unique=True),
        sa.Column("department", sa.String(100), nullable=True),
        sa.Column("seniority_level", sa.String(50), nullable=True),
        sa.Column("max_concurrent_calls", sa.Integer, nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_agents_user_id", "agents", ["user_id"])

    # --- calls ---
    op.create_table(
        "calls",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "customer_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("customers.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "agent_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("agents.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("channel", call_channel, nullable=False),
        sa.Column("status", call_status, nullable=False, server_default="in_progress"),
        sa.Column("audio_file_path", sa.String(512), nullable=True),
        sa.Column("duration_seconds", sa.Integer, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_calls_customer_id", "calls", ["customer_id"])
    op.create_index("ix_calls_agent_id", "calls", ["agent_id"])

    # --- transcripts ---
    op.create_table(
        "transcripts",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "call_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("calls.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("raw_text", sa.Text, nullable=False),
        sa.Column("language", sa.Text, nullable=True),
        sa.Column("stt_confidence", sa.Float, nullable=True),
        sa.Column("stt_model_version", sa.Text, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_transcripts_call_id", "transcripts", ["call_id"])

    # --- predictions ---
    op.create_table(
        "predictions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "call_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("calls.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("prediction_type", prediction_type, nullable=False),
        sa.Column("payload", postgresql.JSONB, nullable=False),
        sa.Column("confidence", sa.Float, nullable=True),
        sa.Column("model_version", sa.Float, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_predictions_call_id", "predictions", ["call_id"])
    op.create_index("ix_predictions_prediction_type", "predictions", ["prediction_type"])
    op.create_index(
        "ix_predictions_call_type", "predictions", ["call_id", "prediction_type"]
    )

    # --- complaints ---
    op.create_table(
        "complaints",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "call_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("calls.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("category", sa.Text, nullable=False),
        sa.Column("severity", complaint_severity, nullable=False, server_default="low"),
        sa.Column("status", complaint_status, nullable=False, server_default="open"),
        sa.Column("summary", sa.Text, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_complaints_call_id", "complaints", ["call_id"])

    # --- dashboard_snapshots ---
    op.create_table(
        "dashboard_snapshots",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("snapshot_type", dashboard_snapshot_type, nullable=False),
        sa.Column("period_start", sa.Date, nullable=False),
        sa.Column("period_end", sa.Date, nullable=False),
        sa.Column("data", postgresql.JSONB, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_dashboard_snapshots_snapshot_type", "dashboard_snapshots", ["snapshot_type"]
    )
    op.create_index(
        "ix_dashboard_snapshots_period_start", "dashboard_snapshots", ["period_start"]
    )


def downgrade() -> None:
    op.drop_table("dashboard_snapshots")
    op.drop_table("complaints")
    op.drop_table("predictions")
    op.drop_table("transcripts")
    op.drop_table("calls")
    op.drop_table("agents")
    op.drop_table("customers")
    op.drop_table("users")

    bind = op.get_bind()
    postgresql.ENUM(name="dashboard_snapshot_type").drop(bind, checkfirst=True)
    postgresql.ENUM(name="complaint_status").drop(bind, checkfirst=True)
    postgresql.ENUM(name="complaint_severity").drop(bind, checkfirst=True)
    postgresql.ENUM(name="prediction_type").drop(bind, checkfirst=True)
    postgresql.ENUM(name="call_status").drop(bind, checkfirst=True)
    postgresql.ENUM(name="call_channel").drop(bind, checkfirst=True)
    postgresql.ENUM(name="user_role").drop(bind, checkfirst=True)
