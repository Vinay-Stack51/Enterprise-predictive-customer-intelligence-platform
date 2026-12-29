"""
Aggregates all ORM models so that `Base.metadata` is fully populated
when Alembic's `env.py` imports this package for autogeneration, and so
application code can do `from app.models import Customer, Call, ...`.
"""

from app.models.agent import Agent
from app.models.call import Call
from app.models.complaint import Complaint
from app.models.customer import Customer
from app.models.dashboard_snapshot import DashboardSnapshot
from app.models.prediction import Prediction
from app.models.product_analytics import (
    ProductEvent,
    ProductFeatureUsage,
    ProductFeedback,
    ProductSession,
    ProductUser,
)
from app.models.transcript import Transcript
from app.models.user import User

__all__ = [
    "Agent",
    "Call",
    "Complaint",
    "Customer",
    "DashboardSnapshot",
    "Prediction",
    "ProductEvent",
    "ProductFeatureUsage",
    "ProductFeedback",
    "ProductSession",
    "ProductUser",
    "Transcript",
    "User",
]
