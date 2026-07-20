"""
Agent dashboard endpoints: an agent's own performance summary
(call volume, escalation rate, average predicted satisfaction).
"""

from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.db.session import get_db
from app.services.dashboard_service import DashboardService

router = APIRouter(
    prefix="/dashboard/agent",
    tags=["dashboard-agent"],
    dependencies=[Depends(get_current_user)],
)


@router.get("/{agent_id}/performance")
def get_agent_performance(agent_id: UUID, db: Session = Depends(get_db)) -> dict:
    """Summarize an agent's call volume, escalation rate, and average predicted satisfaction."""
    service = DashboardService(db)
    return service.agent_performance_summary(agent_id)
