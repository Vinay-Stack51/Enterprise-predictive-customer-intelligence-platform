"""
Manager dashboard endpoints: complaint trends, escalation summaries,
satisfaction trends, churn risk rankings, and complaint volume
forecasts. Restricted to manager/admin roles.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import require_roles
from app.core.constants import UserRole
from app.db.session import get_db
from app.services.dashboard_service import DashboardService

router = APIRouter(
    prefix="/dashboard/manager",
    tags=["dashboard-manager"],
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER))],
)


@router.get("/complaint-trend")
def get_complaint_trend(days: int = 30, db: Session = Depends(get_db)) -> list[dict]:
    """Daily complaint counts for the last `days` days."""
    service = DashboardService(db)
    return service.complaint_trend(days=days)


@router.get("/escalation-summary")
def get_escalation_summary(days: int = 30, db: Session = Depends(get_db)) -> list[dict]:
    """Daily count of calls flagged for escalation."""
    service = DashboardService(db)
    return service.escalation_summary(days=days)


@router.get("/satisfaction-summary")
def get_satisfaction_summary(days: int = 30, db: Session = Depends(get_db)) -> list[dict]:
    """Daily average predicted customer satisfaction score."""
    service = DashboardService(db)
    return service.satisfaction_summary(days=days)


@router.get("/churn-summary")
def get_churn_summary(limit: int = 100, db: Session = Depends(get_db)) -> list[dict]:
    """Per-customer churn risk, ranked highest-risk first."""
    service = DashboardService(db)
    return service.churn_summary(limit=limit)


@router.get("/complaint-forecast")
def get_complaint_forecast(forecast_days: int = 7, db: Session = Depends(get_db)) -> list[dict]:
    """Forward-looking daily complaint volume forecast."""
    service = DashboardService(db)
    return service.complaint_forecast(forecast_days=forecast_days)
