"""
Shared enumerations used across ORM models, Pydantic schemas, and services.

Centralizing these avoids drift between the database ENUM types and the
application-level validation logic.
"""

import enum


class UserRole(str, enum.Enum):
    ADMIN = "admin"
    MANAGER = "manager"
    AGENT = "agent"


class CallStatus(str, enum.Enum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    ESCALATED = "escalated"


class CallChannel(str, enum.Enum):
    PHONE = "phone"
    VOIP = "voip"
    UPLOADED_AUDIO = "uploaded_audio"


class PredictionType(str, enum.Enum):
    EMOTION = "emotion"
    INTENT = "intent"
    COMPLAINT_CLASSIFICATION = "complaint_classification"
    ESCALATION = "escalation"
    CHURN = "churn"
    RESOLUTION_TIME = "resolution_time"
    SATISFACTION = "satisfaction"
    COMPLAINT_VOLUME_FORECAST = "complaint_volume_forecast"
    SEVERITY = "severity"


class ComplaintSeverity(str, enum.Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ComplaintStatus(str, enum.Enum):
    OPEN = "open"
    IN_REVIEW = "in_review"
    RESOLVED = "resolved"
    DISMISSED = "dismissed"


class DashboardSnapshotType(str, enum.Enum):
    DAILY_CHURN_SUMMARY = "daily_churn_summary"
    DAILY_COMPLAINT_TREND = "daily_complaint_trend"
    WEEKLY_ESCALATION_SUMMARY = "weekly_escalation_summary"
    WEEKLY_SATISFACTION_SUMMARY = "weekly_satisfaction_summary"
