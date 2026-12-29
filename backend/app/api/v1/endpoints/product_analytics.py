"""
Product Analytics REST API endpoints.

Logically separate from Customer Intelligence (`/api/v1/intelligence/*`).
Mounted under `/api/v1/product-analytics`.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.core.constants import UserRole
from app.db.seed_product_analytics_demo import (
    clear_product_analytics_demo,
    load_product_analytics_demo,
)
from app.db.session import get_db
from app.models.user import User
from app.schemas.product_analytics import (
    CustomFunnelRequest,
    ProductEventBatchCreate,
    ProductEventCreate,
    ProductFeedbackCreate,
    ProductSessionEndRequest,
    ProductSessionStartRequest,
)
from app.services.product_analytics_service import ProductAnalyticsService

router = APIRouter(prefix="/product-analytics", tags=["product-analytics"])


# --- Event tracking ---
@router.post("/events", status_code=status.HTTP_201_CREATED)
def track_product_event(
    payload: ProductEventCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> dict:
    """Record a single product interaction event."""
    ev = ProductAnalyticsService(db).track_event(
        auth_user=current_user,
        event_name=payload.event_name,
        feature_name=payload.feature_name,
        workflow_name=payload.workflow_name,
        session_key=payload.session_key,
        user_key=payload.user_key,
        display_name=payload.display_name,
        email=payload.email,
        role=payload.role,
        plan_tier=payload.plan_tier,
        occurred_at=payload.occurred_at,
        event_metadata=payload.event_metadata,
        is_sample_data=False,
    )
    return {"id": str(ev.id), "event_name": ev.event_name, "feature_name": ev.feature_name}


@router.post("/events/batch", status_code=status.HTTP_201_CREATED)
def track_product_events_batch(
    payload: ProductEventBatchCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> dict:
    """Record a batch of product interaction events."""
    service = ProductAnalyticsService(db)
    count = 0
    for item in payload.events:
        service.track_event(
            auth_user=current_user,
            event_name=item.event_name,
            feature_name=item.feature_name,
            workflow_name=item.workflow_name,
            session_key=item.session_key,
            user_key=item.user_key,
            display_name=item.display_name,
            email=item.email,
            role=item.role,
            plan_tier=item.plan_tier,
            occurred_at=item.occurred_at,
            event_metadata=item.event_metadata,
            is_sample_data=False,
            _commit=False,
        )
        count += 1
    db.commit()
    return {"tracked": count}


@router.get("/events", dependencies=[Depends(get_current_user)])
def list_product_events(
    days: int = Query(default=30, ge=1, le=365),
    feature: str | None = Query(default=None),
    event_name: str | None = Query(default=None),
    include_sample: bool = Query(default=True),
    limit: int = Query(default=200, ge=1, le=500),
    db: Session = Depends(get_db),
) -> list[dict]:
    """Retrieve recent tracked product events."""
    return ProductAnalyticsService(db).list_events(
        days=days,
        feature=feature,
        event_name=event_name,
        include_sample=include_sample,
        limit=limit,
    )


# --- Session lifecycle ---
@router.post("/sessions/start", status_code=status.HTTP_201_CREATED)
def start_product_session(
    payload: ProductSessionStartRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> dict:
    """Start a tracked user session."""
    sess = ProductAnalyticsService(db).start_session(
        auth_user=current_user,
        session_key=payload.session_key,
        device_type=payload.device_type,
        browser=payload.browser,
        entry_page=payload.entry_page,
    )
    return {
        "session_id": str(sess.id),
        "session_key": sess.session_key,
        "status": sess.status,
    }


@router.post("/sessions/{session_key}/end")
def end_product_session(
    session_key: str,
    payload: ProductSessionEndRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> dict:
    """Complete or abandon an active product session and compute duration."""
    sess = ProductAnalyticsService(db).end_session(session_key=session_key, status=payload.status)
    return {
        "session_key": sess.session_key,
        "status": sess.status,
        "duration_seconds": sess.duration_seconds,
    }


# --- Product Feedback ---
@router.post("/feedback", status_code=status.HTTP_201_CREATED)
def submit_product_feedback(
    payload: ProductFeedbackCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> dict:
    """Submit user feedback and rating for the software product."""
    fb = ProductAnalyticsService(db).submit_feedback(
        auth_user=current_user,
        rating=payload.rating,
        category=payload.category,
        feature_name=payload.feature_name,
        comment=payload.comment,
        session_key=payload.session_key,
    )
    return {
        "id": str(fb.id),
        "rating": fb.rating,
        "sentiment": fb.sentiment,
        "category": fb.category,
    }


# --- Analytics Endpoints ---
@router.get("/overview", dependencies=[Depends(get_current_user)])
def get_product_overview(
    days: int = Query(default=30, ge=1, le=365),
    feature: str | None = Query(default=None),
    include_sample: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> dict:
    """Return DAU, WAU, MAU, new/returning users, session stats, retention summary, and trends."""
    return ProductAnalyticsService(db).get_overview(
        days=days,
        feature=feature,
        include_sample=include_sample,
    )


@router.get("/retention", dependencies=[Depends(get_current_user)])
def get_product_retention(
    days: int = Query(default=60, ge=7, le=365),
    include_sample: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> dict:
    """Return Day 1, Day 7, Day 30 retention, returning trend, and weekly cohort matrix."""
    return ProductAnalyticsService(db).get_retention_and_cohorts(
        days=days,
        include_sample=include_sample,
    )


@router.get("/features", dependencies=[Depends(get_current_user)])
def get_product_feature_adoption(
    days: int = Query(default=30, ge=1, le=365),
    include_sample: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> dict:
    """Return feature adoption rates, most/least-used features, trends, and recommendations."""
    return ProductAnalyticsService(db).get_feature_adoption(
        days=days,
        include_sample=include_sample,
    )


@router.get("/funnels", dependencies=[Depends(get_current_user)])
def get_product_funnel(
    funnel_type: str = Query(default="registration"),
    days: int = Query(default=60, ge=1, le=365),
    include_sample: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> dict:
    """Compute sequential conversion and drop-off for a standard funnel."""
    return ProductAnalyticsService(db).get_funnel_analysis(
        funnel_type=funnel_type,
        days=days,
        include_sample=include_sample,
    )


@router.post("/funnels/custom", dependencies=[Depends(get_current_user)])
def run_custom_product_funnel(
    payload: CustomFunnelRequest,
    db: Session = Depends(get_db),
) -> dict:
    """Compute conversion and drop-off for a custom sequence of event names."""
    return ProductAnalyticsService(db).get_funnel_analysis(
        funnel_type="custom",
        custom_steps=payload.steps,
        custom_name=payload.name,
        days=payload.days,
        include_sample=payload.include_sample,
    )


@router.get("/sessions", dependencies=[Depends(get_current_user)])
def get_product_session_analytics(
    days: int = Query(default=30, ge=1, le=365),
    include_sample: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> dict:
    """Return session metrics, completion/abandonment rates, top features, and Day×Hour heatmap."""
    return ProductAnalyticsService(db).get_session_analytics(
        days=days,
        include_sample=include_sample,
    )


@router.get("/feedback", dependencies=[Depends(get_current_user)])
def get_product_feedback_analytics(
    days: int = Query(default=60, ge=1, le=365),
    feature: str | None = Query(default=None),
    include_sample: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> dict:
    """Return aggregated feedback ratings, sentiment, category breakdown, complaints, and trend."""
    return ProductAnalyticsService(db).get_feedback_analytics(
        days=days,
        feature=feature,
        include_sample=include_sample,
    )


@router.get("/insights", dependencies=[Depends(get_current_user)])
def get_product_insights(
    days: int = Query(default=30, ge=7, le=365),
    include_sample: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> dict:
    """Return data-backed product insights, problems, positive signals, and UX recommendations."""
    return ProductAnalyticsService(db).get_product_insights(
        days=days,
        include_sample=include_sample,
    )


# --- Synthetic Demo Data Controls ---
@router.post(
    "/demo/load",
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER))],
)
def load_pa_demo_data(db: Session = Depends(get_db)) -> dict:
    """Load synthetic Product Analytics demo users, sessions, events, and feedback."""
    return load_product_analytics_demo(db)


@router.delete(
    "/demo/clear",
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER))],
)
def clear_pa_demo_data(db: Session = Depends(get_db)) -> dict:
    """Remove only synthetic Product Analytics sample records (`is_sample_data=True`)."""
    return clear_product_analytics_demo(db)
