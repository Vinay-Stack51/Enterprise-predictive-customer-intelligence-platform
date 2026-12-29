"""
Aggregates all v1 endpoint routers into a single APIRouter mounted by
`main.py` under the `/api/v1` prefix.

Dashboard routers (`dashboard_agent`, `dashboard_manager`) are added in
Milestones 15–16 once their underlying services exist.
"""

from fastapi import APIRouter

from app.api.v1.endpoints import (
    agents,
    auth,
    calls,
    customers,
    dashboard_agent,
    dashboard_manager,
    intelligence,
    pipeline,
    predictions,
    product_analytics,
    transcripts,
    users,
)

api_router = APIRouter()

api_router.include_router(auth.router)
api_router.include_router(users.router)
api_router.include_router(customers.router)
api_router.include_router(agents.router)
api_router.include_router(calls.router)
api_router.include_router(transcripts.router)
api_router.include_router(pipeline.router)
api_router.include_router(predictions.router)
api_router.include_router(dashboard_agent.router)
api_router.include_router(dashboard_manager.router)
api_router.include_router(intelligence.router)
api_router.include_router(product_analytics.router)
