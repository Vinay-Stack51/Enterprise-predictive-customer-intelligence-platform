"""
Synthetic Demonstration Dataset Loader for Product Analytics.

Populates realistic synthetic *software users*, sessions, tracked events,
feature usage aggregates, and product feedback across the past 60 days.

Every generated record explicitly carries `is_sample_data = True` and
uses `@pa-demo.example` email addresses so demo data is cleanly isolated
and can be cleared without affecting any genuine application users.
"""

from __future__ import annotations

import random
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.models.product_analytics import (
    ProductEvent,
    ProductFeatureUsage,
    ProductFeedback,
    ProductSession,
    ProductUser,
)

logger = get_logger(__name__)

_FEATURES = [
    ("Overview Dashboard", 0.92),
    ("Conversation Analysis", 0.78),
    ("Customers", 0.74),
    ("Churn Prediction", 0.62),
    ("Customer Segmentation", 0.50),
    ("Business Insights", 0.44),
    ("Analytics", 0.28),
    ("Settings", 0.20),
]

_FEEDBACK_SAMPLES = [
    (5, "ux", "Overview Dashboard", "Clean executive layout and fast filtering across sentiment and risk."),
    (5, "feature_request", "Conversation Analysis", "Love the instant summary and pain point breakdown."),
    (4, "ux", "Churn Prediction", "Risk factor explanations make it easy to brief account managers."),
    (4, "performance", "Customer Segmentation", "K-Means scatter map is insightful; would love downloadable PNGs."),
    (3, "ux", "Analytics", "Forecast chart is useful, though date range controls could be clearer."),
    (3, "general", "Business Insights", "Helpful recommendations; would like custom email digest alerts."),
    (2, "bug", "Conversation Analysis", "Uploading larger audio files timed out when ffmpeg was unavailable."),
    (2, "ux", "Settings", "Configuration JSON block feels technical for non-admin managers."),
    (1, "reliability", "Analytics", "CSV export took too long on a wide date filter."),
]

_DEVICES = ["desktop", "desktop", "desktop", "laptop", "tablet"]
_BROWSERS = ["Chrome", "Edge", "Firefox", "Safari"]
_ROLES = ["manager", "agent", "analyst", "admin"]
_PLANS = ["enterprise", "premium", "standard"]


def load_product_analytics_demo(db: Session) -> dict[str, Any]:
    """Idempotently load 45 realistic synthetic product analytics users & histories."""
    existing = db.query(ProductUser).filter(ProductUser.is_sample_data.is_(True)).count()
    if existing > 0:
        return {
            "status": "already_loaded",
            "message": f"Product Analytics sample dataset already loaded ({existing} sample users present). Clear it first to reload.",
            "users_created": 0,
            "sessions_created": 0,
            "events_created": 0,
            "feedback_created": 0,
            "is_sample_data": True,
        }

    rng = random.Random(2026)
    now = datetime.now(timezone.utc)
    users_created = 0
    sessions_created = 0
    events_created = 0
    feedback_created = 0

    # Archetype distribution across 45 users:
    # 12 power/regular, 10 returning, 8 new (0-6 days), 8 low-engagement/abandoned, 7 inactive
    archetypes = (
        ["power"] * 12
        + ["returning"] * 10
        + ["new"] * 8
        + ["low_abandon"] * 8
        + ["inactive"] * 7
    )

    for idx, archetype in enumerate(archetypes):
        if archetype == "new":
            reg_days_ago = rng.randint(0, 6)
        elif archetype == "power":
            reg_days_ago = rng.randint(18, 56)
        elif archetype == "returning":
            reg_days_ago = rng.randint(14, 52)
        elif archetype == "low_abandon":
            reg_days_ago = rng.randint(10, 48)
        else:
            reg_days_ago = rng.randint(32, 58)

        reg_ts = (now - timedelta(days=reg_days_ago)).replace(
            hour=rng.randint(8, 17), minute=rng.randint(0, 55), second=0, microsecond=0
        )

        puser = ProductUser(
            external_user_key=f"pa_demo_user_{idx + 1:03d}",
            display_name=f"App User {idx + 1:02d} ({archetype.replace('_', ' ').title()})",
            email=f"user{idx + 1:02d}@pa-demo.example",
            role=rng.choice(_ROLES),
            plan_tier=rng.choice(_PLANS),
            registered_at=reg_ts,
            first_seen_at=reg_ts,
            last_seen_at=reg_ts,
            is_sample_data=True,
        )
        db.add(puser)
        db.flush()
        users_created += 1

        def _add_ev(ename: str, fname: str, ts: datetime, sess_id=None, wf: str | None = None, meta: dict | None = None):
            nonlocal events_created
            ev = ProductEvent(
                product_user_id=puser.id,
                session_id=sess_id,
                event_name=ename,
                feature_name=fname,
                workflow_name=wf,
                occurred_at=ts,
                event_metadata=meta,
                is_sample_data=True,
            )
            db.add(ev)
            events_created += 1
            if ts > puser.last_seen_at:
                puser.last_seen_at = ts

        # Registration funnel events with realistic drop-off
        _add_ev("website_visit", "Onboarding", reg_ts - timedelta(minutes=6))
        if rng.random() < 0.96:
            _add_ev("registration_started", "Onboarding", reg_ts - timedelta(minutes=3))
            _add_ev("registration_completed", "Onboarding", reg_ts)
            if archetype != "inactive" or rng.random() < 0.7:
                _add_ev("first_login", "Auth", reg_ts + timedelta(minutes=2))
                _add_ev("first_feature_used", "Overview Dashboard", reg_ts + timedelta(minutes=4))

        # Determine active day offsets relative to registration day (guarantees realistic D1/D7/D30!)
        active_day_offsets: set[int] = {0}
        max_offset = max(0, (now.date() - reg_ts.date()).days)

        if archetype == "power":
            if max_offset >= 1:
                active_day_offsets.add(1)
            if max_offset >= 7:
                active_day_offsets.add(7)
            if max_offset >= 30:
                active_day_offsets.add(30)
            for off in range(0, max_offset + 1):
                if rng.random() < 0.45:
                    active_day_offsets.add(off)
            if max_offset >= 0:
                active_day_offsets.add(max_offset)  # ensure today DAU includes power users
        elif archetype == "returning":
            if max_offset >= 1 and rng.random() < 0.7:
                active_day_offsets.add(1)
            if max_offset >= 7 and rng.random() < 0.65:
                active_day_offsets.add(7)
            if max_offset >= 30 and rng.random() < 0.45:
                active_day_offsets.add(30)
            for _ in range(rng.randint(3, 8)):
                if max_offset > 0:
                    active_day_offsets.add(rng.randint(1, max_offset))
        elif archetype == "new":
            if max_offset >= 1 and rng.random() < 0.55:
                active_day_offsets.add(1)
            if max_offset > 0:
                active_day_offsets.add(max_offset)
        elif archetype == "low_abandon":
            if max_offset >= 2 and rng.random() < 0.4:
                active_day_offsets.add(rng.randint(1, min(max_offset, 10)))

        # Per-user feature usage accumulator
        feat_usage: dict[str, list[Any]] = {}  # name -> [count, first_ts, last_ts]

        for day_off in sorted(active_day_offsets):
            sess_start = (reg_ts + timedelta(days=day_off)).replace(
                hour=rng.randint(7, 20), minute=rng.randint(0, 50)
            )
            if sess_start > now:
                sess_start = now - timedelta(minutes=rng.randint(10, 90))

            abandoned = archetype == "low_abandon" and rng.random() < 0.65
            duration = rng.randint(60, 240) if abandoned else rng.randint(240, 1400)
            sess_end = min(now, sess_start + timedelta(seconds=duration))
            status = "abandoned" if abandoned else "completed"

            sess = ProductSession(
                product_user_id=puser.id,
                session_key=f"pa_demo_{idx + 1}_{uuid.uuid4().hex[:10]}",
                started_at=sess_start,
                ended_at=sess_end,
                duration_seconds=max(30, int((sess_end - sess_start).total_seconds())),
                status=status,
                device_type=rng.choice(_DEVICES),
                browser=rng.choice(_BROWSERS),
                entry_page="Overview Dashboard",
                event_count=0,
                is_sample_data=True,
            )
            db.add(sess)
            db.flush()
            sessions_created += 1

            ev_count = 0
            _add_ev("login", "Auth", sess_start, sess.id)
            _add_ev("session_started", "Overview Dashboard", sess_start + timedelta(seconds=5), sess.id)
            ev_count += 2

            for fname, prob in _FEATURES:
                adj_prob = prob if archetype in {"power", "returning"} else prob * 0.45
                if rng.random() < adj_prob:
                    ev_ts = sess_start + timedelta(seconds=rng.randint(15, max(20, duration - 15)))
                    _add_ev("dashboard_visit" if "Dashboard" in fname else "feature_used", fname, ev_ts, sess.id)
                    ev_count += 1
                    rec = feat_usage.get(fname)
                    if rec is None:
                        feat_usage[fname] = [1, ev_ts, ev_ts]
                    else:
                        rec[0] += 1
                        rec[1] = min(rec[1], ev_ts)
                        rec[2] = max(rec[2], ev_ts)

            # Conversation Analysis workflow funnel (some users abandon!)
            if rng.random() < (0.85 if archetype == "power" else 0.5):
                t0 = sess_start + timedelta(seconds=20)
                _add_ev("workflow_started", "Conversation Analysis", t0, sess.id, wf="conversation_analysis")
                ev_count += 1
                if rng.random() < 0.82:
                    _add_ev("audio_or_text_submitted", "Conversation Analysis", t0 + timedelta(seconds=25), sess.id, wf="conversation_analysis")
                    ev_count += 1
                    if not abandoned and rng.random() < 0.78:
                        _add_ev("ai_analysis_viewed", "Conversation Analysis", t0 + timedelta(seconds=45), sess.id, wf="conversation_analysis")
                        ev_count += 1
                        if rng.random() < 0.85:
                            _add_ev("workflow_completed", "Conversation Analysis", t0 + timedelta(seconds=70), sess.id, wf="conversation_analysis")
                            ev_count += 1
                    else:
                        _add_ev("workflow_abandoned", "Conversation Analysis", t0 + timedelta(seconds=55), sess.id, wf="conversation_analysis")
                        ev_count += 1

            _add_ev("session_abandoned" if abandoned else "session_completed", "Application", sess_end, sess.id)
            ev_count += 1
            sess.event_count = ev_count

        for fname, (cnt, fts, lts) in feat_usage.items():
            db.add(
                ProductFeatureUsage(
                    product_user_id=puser.id,
                    feature_name=fname,
                    usage_count=cnt,
                    first_used_at=fts,
                    last_used_at=lts,
                    is_sample_data=True,
                )
            )

        # Product feedback submissions for ~55% of users
        if rng.random() < 0.55:
            rating, cat, feat, comment = rng.choice(_FEEDBACK_SAMPLES)
            sentiment = "Positive" if rating >= 4 else ("Negative" if rating <= 2 else "Neutral")
            fb_ts = min(now, puser.last_seen_at)
            db.add(
                ProductFeedback(
                    product_user_id=puser.id,
                    feature_name=feat,
                    category=cat,
                    rating=rating,
                    sentiment=sentiment,
                    comment=comment,
                    submitted_at=fb_ts,
                    is_sample_data=True,
                )
            )
            _add_ev("feedback_submitted", feat, fb_ts, meta={"rating": rating, "category": cat})
            feedback_created += 1

    db.commit()
    logger.info(
        "Loaded Product Analytics demo dataset",
        extra={"users": users_created, "sessions": sessions_created, "events": events_created, "feedback": feedback_created},
    )
    return {
        "status": "loaded",
        "message": (
            f"Loaded {users_created} synthetic product users, {sessions_created} sessions, "
            f"{events_created} events, and {feedback_created} feedback entries."
        ),
        "users_created": users_created,
        "sessions_created": sessions_created,
        "events_created": events_created,
        "feedback_created": feedback_created,
        "is_sample_data": True,
    }


def clear_product_analytics_demo(db: Session) -> dict[str, Any]:
    """Delete ONLY synthetic (`is_sample_data=True`) Product Analytics records."""
    demo_users = db.query(ProductUser).filter(ProductUser.is_sample_data.is_(True)).all()
    count = len(demo_users)
    for u in demo_users:
        db.delete(u)
    db.commit()
    return {
        "status": "cleared",
        "users_deleted": count,
        "message": f"Cleared {count} synthetic Product Analytics user(s) and all associated demo records.",
    }
