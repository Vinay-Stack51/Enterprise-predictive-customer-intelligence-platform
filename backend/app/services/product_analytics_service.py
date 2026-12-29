"""
Product Analytics Service.

Computes all software-usage metrics strictly from actual persisted
records in `product_users`, `product_sessions`, `product_events`,
`product_feature_usage`, and `product_feedback`:

- Event tracking & session lifecycle
- DAU, WAU, MAU (deduplicated distinct users per window)
- New vs returning users, average session duration, sessions per user
- Day 1, Day 7, Day 30 retention (cohort-eligible denominators!) & weekly cohorts
- Feature adoption rate, most/least-used features, trends
- Configurable Registration & Workflow Funnels (conversion + drop-off)
- Session analytics (completion, abandonment, Day × Hour activity heatmap)
- Product feedback analytics & sentiment trends
- Data-backed Product Insights & UX recommendations (honest insufficient-data guards)
"""

from __future__ import annotations

import uuid
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.models.product_analytics import (
    ProductEvent,
    ProductFeatureUsage,
    ProductFeedback,
    ProductSession,
    ProductUser,
)
from app.models.user import User

logger = get_logger(__name__)

# Standard funnels exposed out of the box
DEFAULT_FUNNELS: dict[str, dict[str, Any]] = {
    "registration": {
        "name": "User Registration & Onboarding Funnel",
        "steps": [
            "website_visit",
            "registration_started",
            "registration_completed",
            "first_login",
            "first_feature_used",
        ],
    },
    "conversation_analysis": {
        "name": "Conversation Analysis Workflow Funnel",
        "steps": [
            "workflow_started",
            "audio_or_text_submitted",
            "ai_analysis_viewed",
            "workflow_completed",
        ],
    },
    "churn_review": {
        "name": "Churn Review & Action Workflow Funnel",
        "steps": [
            "churn_page_visited",
            "risk_filter_applied",
            "customer_risk_inspected",
            "churn_action_completed",
        ],
    },
}

_NON_FEATURE_EVENTS = {
    "website_visit",
    "registration_started",
    "registration_completed",
    "login",
    "first_login",
    "logout",
    "session_started",
    "session_completed",
    "session_abandoned",
    "feedback_submitted",
}


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _derive_feedback_sentiment(rating: int, comment: str | None = None) -> str:
    """Transparent rating-first sentiment classification (1-2 Neg, 3 Neu, 4-5 Pos)."""
    if rating >= 4:
        return "Positive"
    if rating <= 2:
        return "Negative"
    return "Neutral"


def _monday_of(d: date) -> date:
    return d - timedelta(days=d.weekday())


class ProductAnalyticsService:
    """Core analytics and tracking engine for Product Analytics."""

    def __init__(self, db: Session) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Event tracking, sessions, and feedback ingestion
    # ------------------------------------------------------------------
    def get_or_create_product_user(
        self,
        external_user_key: str,
        display_name: str | None = None,
        email: str | None = None,
        role: str | None = None,
        plan_tier: str | None = None,
        auth_user_id=None,
        seen_at: datetime | None = None,
        registered_at: datetime | None = None,
        is_sample_data: bool = False,
    ) -> ProductUser:
        now = _as_utc(seen_at) or datetime.now(timezone.utc)
        user = self.db.execute(
            select(ProductUser).where(ProductUser.external_user_key == external_user_key)
        ).scalar_one_or_none()

        if user is None:
            user = ProductUser(
                external_user_key=external_user_key,
                auth_user_id=auth_user_id,
                display_name=display_name or email or external_user_key,
                email=email,
                role=role or "member",
                plan_tier=plan_tier or "standard",
                registered_at=_as_utc(registered_at) or now,
                first_seen_at=now,
                last_seen_at=now,
                is_sample_data=is_sample_data,
            )
            self.db.add(user)
            self.db.flush()
        else:
            existing_first = _as_utc(user.first_seen_at) or now
            existing_last = _as_utc(user.last_seen_at) or now
            if now < existing_first:
                user.first_seen_at = now
            if now > existing_last:
                user.last_seen_at = now
            if auth_user_id and user.auth_user_id is None:
                user.auth_user_id = auth_user_id
        return user

    def _resolve_user_key(self, auth_user: User | None, explicit_key: str | None) -> tuple[str, str | None, str | None, str | None, Any]:
        if explicit_key:
            return explicit_key, None, None, None, auth_user.id if auth_user else None
        if auth_user is not None:
            return (
                f"auth:{auth_user.id}",
                auth_user.full_name,
                auth_user.email,
                auth_user.role.value if hasattr(auth_user.role, "value") else str(auth_user.role),
                auth_user.id,
            )
        return "anonymous:unknown", "Anonymous User", None, "member", None

    def start_session(
        self,
        auth_user: User | None,
        session_key: str | None = None,
        device_type: str | None = "desktop",
        browser: str | None = None,
        entry_page: str | None = "Overview Dashboard",
        is_sample_data: bool = False,
        started_at: datetime | None = None,
        user_key: str | None = None,
    ) -> ProductSession:
        ukey, dname, email, role, auid = self._resolve_user_key(auth_user, user_key)
        ts = _as_utc(started_at) or datetime.now(timezone.utc)
        puser = self.get_or_create_product_user(
            external_user_key=ukey,
            display_name=dname,
            email=email,
            role=role,
            auth_user_id=auid,
            seen_at=ts,
            is_sample_data=is_sample_data,
        )
        skey = session_key or f"sess_{uuid.uuid4().hex}"
        existing = self.db.execute(
            select(ProductSession).where(ProductSession.session_key == skey)
        ).scalar_one_or_none()
        if existing is not None:
            return existing

        sess = ProductSession(
            product_user_id=puser.id,
            session_key=skey,
            started_at=ts,
            status="active",
            device_type=device_type,
            browser=browser,
            entry_page=entry_page,
            event_count=0,
            is_sample_data=is_sample_data,
        )
        self.db.add(sess)
        self.db.flush()

        self.track_event(
            auth_user=auth_user,
            event_name="session_started",
            feature_name=entry_page or "Overview Dashboard",
            session_key=skey,
            user_key=ukey,
            occurred_at=ts,
            event_metadata={"device_type": device_type, "browser": browser},
            is_sample_data=is_sample_data,
            _commit=False,
        )
        self.db.commit()
        self.db.refresh(sess)
        return sess

    def end_session(
        self,
        session_key: str,
        status: str = "completed",
        ended_at: datetime | None = None,
    ) -> ProductSession:
        sess = self.db.execute(
            select(ProductSession).where(ProductSession.session_key == session_key)
        ).scalar_one_or_none()
        if sess is None:
            raise NotFoundError(detail="Product session not found")

        end_ts = _as_utc(ended_at) or datetime.now(timezone.utc)
        start_ts = _as_utc(sess.started_at) or end_ts
        sess.ended_at = end_ts
        sess.duration_seconds = max(0, int((end_ts - start_ts).total_seconds()))
        sess.status = status if status in {"completed", "abandoned"} else "completed"

        event_name = "session_completed" if sess.status == "completed" else "session_abandoned"
        ev = ProductEvent(
            product_user_id=sess.product_user_id,
            session_id=sess.id,
            event_name=event_name,
            feature_name=sess.entry_page or "Application",
            occurred_at=end_ts,
            event_metadata={"duration_seconds": sess.duration_seconds},
            is_sample_data=sess.is_sample_data,
        )
        self.db.add(ev)
        sess.event_count = (sess.event_count or 0) + 1
        self.db.commit()
        self.db.refresh(sess)
        return sess

    def track_event(
        self,
        auth_user: User | None,
        event_name: str,
        feature_name: str = "general",
        workflow_name: str | None = None,
        session_key: str | None = None,
        user_key: str | None = None,
        display_name: str | None = None,
        email: str | None = None,
        role: str | None = None,
        plan_tier: str | None = None,
        occurred_at: datetime | None = None,
        event_metadata: dict[str, Any] | None = None,
        is_sample_data: bool = False,
        _commit: bool = True,
    ) -> ProductEvent:
        ts = _as_utc(occurred_at) or datetime.now(timezone.utc)
        ukey, auth_name, auth_email, auth_role, auid = self._resolve_user_key(auth_user, user_key)
        puser = self.get_or_create_product_user(
            external_user_key=ukey,
            display_name=display_name or auth_name,
            email=email or auth_email,
            role=role or auth_role,
            plan_tier=plan_tier,
            auth_user_id=auid,
            seen_at=ts,
            is_sample_data=is_sample_data,
        )

        sess_obj: ProductSession | None = None
        if session_key:
            sess_obj = self.db.execute(
                select(ProductSession).where(ProductSession.session_key == session_key)
            ).scalar_one_or_none()
            if sess_obj is None:
                sess_obj = ProductSession(
                    product_user_id=puser.id,
                    session_key=session_key,
                    started_at=ts,
                    status="active",
                    entry_page=feature_name,
                    event_count=0,
                    is_sample_data=is_sample_data,
                )
                self.db.add(sess_obj)
                self.db.flush()
            sess_obj.event_count = (sess_obj.event_count or 0) + 1

        ev = ProductEvent(
            product_user_id=puser.id,
            session_id=sess_obj.id if sess_obj else None,
            event_name=event_name.strip(),
            feature_name=feature_name.strip(),
            workflow_name=workflow_name.strip() if workflow_name else None,
            occurred_at=ts,
            event_metadata=event_metadata,
            is_sample_data=is_sample_data,
        )
        self.db.add(ev)

        # Upsert normalized per-user feature usage aggregate
        if event_name not in _NON_FEATURE_EVENTS and feature_name and feature_name.lower() != "general":
            usage = self.db.execute(
                select(ProductFeatureUsage).where(
                    ProductFeatureUsage.product_user_id == puser.id,
                    ProductFeatureUsage.feature_name == feature_name.strip(),
                )
            ).scalar_one_or_none()
            if usage is None:
                usage = ProductFeatureUsage(
                    product_user_id=puser.id,
                    feature_name=feature_name.strip(),
                    usage_count=1,
                    first_used_at=ts,
                    last_used_at=ts,
                    is_sample_data=is_sample_data,
                )
                self.db.add(usage)
            else:
                usage.usage_count += 1
                if ts < (_as_utc(usage.first_used_at) or ts):
                    usage.first_used_at = ts
                if ts > (_as_utc(usage.last_used_at) or ts):
                    usage.last_used_at = ts

        if _commit:
            self.db.commit()
            self.db.refresh(ev)
        return ev

    def submit_feedback(
        self,
        auth_user: User | None,
        rating: int,
        category: str = "general",
        feature_name: str | None = None,
        comment: str | None = None,
        session_key: str | None = None,
        submitted_at: datetime | None = None,
        is_sample_data: bool = False,
        user_key: str | None = None,
    ) -> ProductFeedback:
        ts = _as_utc(submitted_at) or datetime.now(timezone.utc)
        ukey, auth_name, auth_email, auth_role, auid = self._resolve_user_key(auth_user, user_key)
        puser = self.get_or_create_product_user(
            external_user_key=ukey,
            display_name=auth_name,
            email=auth_email,
            role=auth_role,
            auth_user_id=auid,
            seen_at=ts,
            is_sample_data=is_sample_data,
        )

        sess_id = None
        if session_key:
            sess_obj = self.db.execute(
                select(ProductSession).where(ProductSession.session_key == session_key)
            ).scalar_one_or_none()
            sess_id = sess_obj.id if sess_obj else None

        sentiment = _derive_feedback_sentiment(rating, comment)
        fb = ProductFeedback(
            product_user_id=puser.id,
            session_id=sess_id,
            feature_name=feature_name,
            category=category,
            rating=int(rating),
            sentiment=sentiment,
            comment=(comment or "").strip() or None,
            submitted_at=ts,
            is_sample_data=is_sample_data,
        )
        self.db.add(fb)
        self.track_event(
            auth_user=auth_user,
            event_name="feedback_submitted",
            feature_name=feature_name or "Product Feedback",
            session_key=session_key,
            user_key=ukey,
            occurred_at=ts,
            event_metadata={"rating": rating, "category": category, "sentiment": sentiment},
            is_sample_data=is_sample_data,
            _commit=False,
        )
        self.db.commit()
        self.db.refresh(fb)
        return fb

    # ------------------------------------------------------------------
    # Internal data loader with sample-data awareness
    # ------------------------------------------------------------------
    def _load_data(self, include_sample: bool = True) -> dict[str, Any]:
        u_stmt = select(ProductUser)
        s_stmt = select(ProductSession)
        e_stmt = select(ProductEvent)
        f_stmt = select(ProductFeedback)

        if not include_sample:
            u_stmt = u_stmt.where(ProductUser.is_sample_data.is_(False))
            s_stmt = s_stmt.where(ProductSession.is_sample_data.is_(False))
            e_stmt = e_stmt.where(ProductEvent.is_sample_data.is_(False))
            f_stmt = f_stmt.where(ProductFeedback.is_sample_data.is_(False))

        users = list(self.db.execute(u_stmt).scalars().all())
        sessions = list(self.db.execute(s_stmt).scalars().all())
        events = list(self.db.execute(e_stmt.order_by(ProductEvent.occurred_at.asc())).scalars().all())
        feedback = list(self.db.execute(f_stmt.order_by(ProductFeedback.submitted_at.desc())).scalars().all())

        sample_users = sum(1 for u in users if u.is_sample_data)
        return {
            "users": users,
            "user_map": {u.id: u for u in users},
            "sessions": sessions,
            "events": events,
            "feedback": feedback,
            "contains_sample_data": sample_users > 0,
            "sample_user_count": sample_users,
        }

    # ------------------------------------------------------------------
    # B. User Engagement Overview (DAU / WAU / MAU)
    # ------------------------------------------------------------------
    def get_overview(
        self,
        days: int = 30,
        feature: str | None = None,
        include_sample: bool = True,
        reference_date: date | None = None,
    ) -> dict[str, Any]:
        data = self._load_data(include_sample=include_sample)
        users: list[ProductUser] = data["users"]
        sessions: list[ProductSession] = data["sessions"]
        events: list[ProductEvent] = data["events"]

        today = reference_date or datetime.now(timezone.utc).date()
        range_start = today - timedelta(days=days - 1)
        range_start_dt = datetime.combine(range_start, datetime.min.time(), tzinfo=timezone.utc)
        range_end_dt = datetime.combine(today, datetime.max.time(), tzinfo=timezone.utc)

        filtered_events = [
            e
            for e in events
            if (not feature or feature == "All" or e.feature_name == feature)
            and _as_utc(e.occurred_at) is not None
            and range_start_dt <= _as_utc(e.occurred_at) <= range_end_dt
        ]

        # All-event active sets for exact DAU / WAU / MAU ending on `today` (no double counting!)
        all_scoped_events = [
            e for e in events if not feature or feature == "All" or e.feature_name == feature
        ]
        user_active_dates: dict[Any, set[date]] = defaultdict(set)
        daily_users: dict[date, set[Any]] = defaultdict(set)
        daily_events_count: Counter[date] = Counter()
        for e in all_scoped_events:
            dt = _as_utc(e.occurred_at)
            if dt is None:
                continue
            d = dt.date()
            user_active_dates[e.product_user_id].add(d)
            daily_users[d].add(e.product_user_id)
            daily_events_count[d] += 1

        dau_set = {uid for uid, dset in user_active_dates.items() if today in dset}
        wau_start = today - timedelta(days=6)
        wau_set = {uid for uid, dset in user_active_dates.items() if any(wau_start <= d <= today for d in dset)}
        mau_start = today - timedelta(days=29)
        mau_set = {uid for uid, dset in user_active_dates.items() if any(mau_start <= d <= today for d in dset)}

        # If today has zero activity yet (e.g., fresh load of historical window), still report exact window sets
        total_registered = len(users)
        new_users = sum(
            1
            for u in users
            if _as_utc(u.registered_at) is not None and range_start <= _as_utc(u.registered_at).date() <= today
        )
        active_in_range = {e.product_user_id for e in filtered_events}
        returning_users = sum(
            1
            for uid in active_in_range
            if (u := data["user_map"].get(uid)) is not None
            and (
                (_as_utc(u.registered_at) and _as_utc(u.registered_at).date() < range_start)
                or len([d for d in user_active_dates[uid] if range_start <= d <= today]) >= 2
            )
        )

        range_sessions = [
            s
            for s in sessions
            if _as_utc(s.started_at) is not None
            and range_start_dt <= _as_utc(s.started_at) <= range_end_dt
        ]
        completed_durations = [
            s.duration_seconds for s in range_sessions if s.duration_seconds is not None and s.duration_seconds >= 0
        ]
        avg_session_duration = round(float(np.mean(completed_durations)), 1) if completed_durations else 0.0
        session_user_count = len({s.product_user_id for s in range_sessions}) or 1
        avg_sessions_per_user = round(len(range_sessions) / session_user_count, 2) if range_sessions else 0.0

        # Feature adoption overview
        feature_events = [e for e in filtered_events if e.event_name not in _NON_FEATURE_EVENTS]
        users_using_any_feature = len({e.product_user_id for e in feature_events})
        overall_adoption_pct = (
            round(users_using_any_feature / total_registered * 100, 1) if total_registered else 0.0
        )

        # Daily / Weekly / Monthly trends
        daily_trend = []
        for offset in range(days - 1, -1, -1):
            d = today - timedelta(days=offset)
            d_active = len(daily_users.get(d, set()))
            d_new = sum(
                1 for u in users if _as_utc(u.registered_at) and _as_utc(u.registered_at).date() == d
            )
            daily_trend.append(
                {
                    "date": d.isoformat(),
                    "dau": d_active,
                    "new_users": d_new,
                    "returning_users": max(0, d_active - d_new),
                    "events": daily_events_count.get(d, 0),
                }
            )

        weekly_buckets: dict[date, set[Any]] = defaultdict(set)
        for d, uids in daily_users.items():
            if range_start <= d <= today:
                weekly_buckets[_monday_of(d)].update(uids)
        weekly_trend = [
            {"week_start": wk.isoformat(), "wau": len(uids)}
            for wk, uids in sorted(weekly_buckets.items())
        ]

        monthly_buckets: dict[str, set[Any]] = defaultdict(set)
        for d, uids in daily_users.items():
            if d <= today:
                monthly_buckets[d.strftime("%Y-%m")].update(uids)
        monthly_trend = [
            {"month": m, "mau": len(uids)}
            for m, uids in sorted(monthly_buckets.items())[-12:]
        ]

        retention = self.get_retention_and_cohorts(days=max(days, 30), include_sample=include_sample, reference_date=today)
        stickiness = round(len(dau_set) / len(mau_set) * 100, 1) if mau_set else 0.0

        return {
            "kpis": {
                "total_registered_users": total_registered,
                "dau": len(dau_set),
                "wau": len(wau_set),
                "mau": len(mau_set),
                "stickiness_pct": stickiness,
                "new_users": new_users,
                "returning_users": returning_users,
                "active_users_in_range": len(active_in_range),
                "total_events_in_range": len(filtered_events),
                "total_sessions_in_range": len(range_sessions),
                "avg_session_duration_seconds": avg_session_duration,
                "avg_sessions_per_user": avg_sessions_per_user,
                "feature_adoption_pct": overall_adoption_pct,
                "day_1_retention_pct": retention["summary"]["day_1_retention_pct"],
                "day_7_retention_pct": retention["summary"]["day_7_retention_pct"],
                "day_30_retention_pct": retention["summary"]["day_30_retention_pct"],
            },
            "trends": {
                "daily": daily_trend,
                "weekly": weekly_trend,
                "monthly": monthly_trend,
            },
            "available_features": sorted({e.feature_name for e in events if e.feature_name}),
            "meta": {
                "days": days,
                "reference_date": today.isoformat(),
                "windows": {
                    "dau": f"{today.isoformat()} (1 calendar day, distinct users)",
                    "wau": f"{wau_start.isoformat()} to {today.isoformat()} (7 days, distinct users)",
                    "mau": f"{mau_start.isoformat()} to {today.isoformat()} (30 days, distinct users)",
                },
                "contains_sample_data": data["contains_sample_data"],
                "sample_user_count": data["sample_user_count"],
            },
        }

    # ------------------------------------------------------------------
    # C. Retention & Cohort Analysis
    # ------------------------------------------------------------------
    def get_retention_and_cohorts(
        self,
        days: int = 60,
        include_sample: bool = True,
        reference_date: date | None = None,
    ) -> dict[str, Any]:
        data = self._load_data(include_sample=include_sample)
        users: list[ProductUser] = data["users"]
        events: list[ProductEvent] = data["events"]
        today = reference_date or datetime.now(timezone.utc).date()

        user_days: dict[Any, set[date]] = defaultdict(set)
        for e in events:
            dt = _as_utc(e.occurred_at)
            if dt is not None:
                user_days[e.product_user_id].add(dt.date())

        def _calc_day_n_retention(n: int) -> dict[str, Any]:
            eligible = 0
            retained = 0
            for u in users:
                reg = _as_utc(u.registered_at)
                if reg is None:
                    continue
                reg_date = reg.date()
                if (today - reg_date).days >= n:
                    eligible += 1
                    target_day = reg_date + timedelta(days=n)
                    # Retained on exact Day N or active on Day N..N+0 (classic Day-N metric)
                    if target_day in user_days.get(u.id, set()):
                        retained += 1
            pct = round(retained / eligible * 100, 1) if eligible > 0 else None
            return {"eligible_users": eligible, "retained_users": retained, "retention_pct": pct}

        d1 = _calc_day_n_retention(1)
        d7 = _calc_day_n_retention(7)
        d30 = _calc_day_n_retention(30)

        # Weekly cohort matrix (Week 0 .. Week 6)
        cohorts_map: dict[date, list[ProductUser]] = defaultdict(list)
        for u in users:
            reg = _as_utc(u.registered_at)
            if reg is not None:
                cohorts_map[_monday_of(reg.date())].append(u)

        max_weeks = 6
        cohort_rows = []
        for wk_start in sorted(cohorts_map.keys())[-8:]:
            members = cohorts_map[wk_start]
            size = len(members)
            week_rates: dict[str, float | None] = {}
            for wk_offset in range(max_weeks + 1):
                period_start = wk_start + timedelta(days=wk_offset * 7)
                period_end = period_start + timedelta(days=6)
                if period_start > today:
                    week_rates[f"W{wk_offset}"] = None
                    continue
                active = sum(
                    1
                    for u in members
                    if any(period_start <= d <= min(period_end, today) for d in user_days.get(u.id, set()))
                )
                week_rates[f"W{wk_offset}"] = round(active / size * 100, 1) if size > 0 else 0.0

            cohort_rows.append(
                {
                    "cohort_week": wk_start.isoformat(),
                    "cohort_size": size,
                    "retention": week_rates,
                }
            )

        # Returning-user trend over last `days`
        range_start = today - timedelta(days=min(days, 90) - 1)
        reg_dates = {u.id: _as_utc(u.registered_at).date() for u in users if u.registered_at}
        returning_trend = []
        for offset in range(min(days, 90) - 1, -1, -1):
            d = today - timedelta(days=offset)
            active_today = [uid for uid, dset in user_days.items() if d in dset]
            ret_count = sum(1 for uid in active_today if reg_dates.get(uid) and reg_dates[uid] < d)
            new_count = len(active_today) - ret_count
            returning_trend.append(
                {
                    "date": d.isoformat(),
                    "returning_users": ret_count,
                    "new_active_users": new_count,
                    "returning_pct": round(ret_count / len(active_today) * 100, 1) if active_today else 0.0,
                }
            )

        return {
            "summary": {
                "day_1_retention_pct": d1["retention_pct"],
                "day_7_retention_pct": d7["retention_pct"],
                "day_30_retention_pct": d30["retention_pct"],
                "day_1_detail": d1,
                "day_7_detail": d7,
                "day_30_detail": d30,
            },
            "cohorts": cohort_rows,
            "returning_trend": returning_trend,
            "methodology": (
                "Classic Day-N Retention: among users who registered at least N days before the reference date "
                "(eligible cohort), the percentage who generated at least one tracked event on exact Day N after "
                "registration. Weekly Cohort Retention groups users by ISO Monday registration week and measures "
                "the percentage active at least once during each subsequent 7-day window (W0 = signup week)."
            ),
            "meta": {
                "contains_sample_data": data["contains_sample_data"],
                "sample_user_count": data["sample_user_count"],
                "reference_date": today.isoformat(),
            },
        }

    # ------------------------------------------------------------------
    # D. Feature Adoption Analytics
    # ------------------------------------------------------------------
    def get_feature_adoption(
        self,
        days: int = 30,
        include_sample: bool = True,
        reference_date: date | None = None,
    ) -> dict[str, Any]:
        data = self._load_data(include_sample=include_sample)
        total_users = len(data["users"])
        today = reference_date or datetime.now(timezone.utc).date()
        cutoff = datetime.combine(today - timedelta(days=days - 1), datetime.min.time(), tzinfo=timezone.utc)

        feature_events = [
            e
            for e in data["events"]
            if e.event_name not in _NON_FEATURE_EVENTS
            and _as_utc(e.occurred_at) is not None
            and _as_utc(e.occurred_at) >= cutoff
        ]

        usage_counts: Counter[str] = Counter()
        unique_users_map: dict[str, set[Any]] = defaultdict(set)
        daily_feature_counts: dict[str, Counter[str]] = defaultdict(Counter)

        for e in feature_events:
            fname = e.feature_name
            usage_counts[fname] += 1
            unique_users_map[fname].add(e.product_user_id)
            day_str = _as_utc(e.occurred_at).date().isoformat()
            daily_feature_counts[day_str][fname] += 1

        features = []
        for fname, count in usage_counts.most_common():
            uniq = len(unique_users_map[fname])
            adoption_rate = round(uniq / total_users * 100, 1) if total_users > 0 else 0.0
            avg_per_user = round(count / uniq, 2) if uniq > 0 else 0.0
            features.append(
                {
                    "feature_name": fname,
                    "usage_count": count,
                    "unique_users": uniq,
                    "adoption_rate_pct": adoption_rate,
                    "avg_uses_per_user": avg_per_user,
                    "status": "High" if adoption_rate >= 50 else ("Moderate" if adoption_rate >= 25 else "Low"),
                }
            )

        most_used = features[:5]
        least_used = sorted(features, key=lambda x: (x["adoption_rate_pct"], x["usage_count"]))[:5]

        low_recommendations = [
            {
                "feature_name": f["feature_name"],
                "adoption_rate_pct": f["adoption_rate_pct"],
                "recommendation": (
                    f"Feature '{f['feature_name']}' is adopted by only {f['adoption_rate_pct']}% of registered users. "
                    "Consider surfacing contextual onboarding hints, adding workflow shortcuts, or collecting targeted UX feedback."
                ),
            }
            for f in least_used
            if f["adoption_rate_pct"] < 30.0
        ]

        # Build feature trend series for top 5 features
        top_names = [f["feature_name"] for f in most_used]
        trends = []
        for offset in range(min(days, 60) - 1, -1, -1):
            d_str = (today - timedelta(days=offset)).isoformat()
            row = {"date": d_str}
            for name in top_names:
                row[name] = daily_feature_counts.get(d_str, {}).get(name, 0)
            trends.append(row)

        return {
            "total_registered_users": total_users,
            "features": features,
            "most_used": most_used,
            "least_used": least_used,
            "low_adoption_recommendations": low_recommendations,
            "trends": trends,
            "top_feature_names": top_names,
            "meta": {
                "days": days,
                "contains_sample_data": data["contains_sample_data"],
                "sample_user_count": data["sample_user_count"],
            },
        }

    # ------------------------------------------------------------------
    # E. Funnel Analysis (Standard + Configurable Custom Funnels)
    # ------------------------------------------------------------------
    def get_funnel_analysis(
        self,
        funnel_type: str = "registration",
        custom_steps: list[str] | None = None,
        custom_name: str | None = None,
        days: int = 60,
        include_sample: bool = True,
        reference_date: date | None = None,
    ) -> dict[str, Any]:
        data = self._load_data(include_sample=include_sample)
        today = reference_date or datetime.now(timezone.utc).date()
        cutoff = datetime.combine(today - timedelta(days=days - 1), datetime.min.time(), tzinfo=timezone.utc)

        if custom_steps and len(custom_steps) >= 2:
            name = custom_name or "Custom Funnel"
            steps = [s.strip() for s in custom_steps if s.strip()]
        else:
            preset = DEFAULT_FUNNELS.get(funnel_type, DEFAULT_FUNNELS["registration"])
            name = preset["name"]
            steps = preset["steps"]

        scoped = [
            e
            for e in data["events"]
            if _as_utc(e.occurred_at) is not None and _as_utc(e.occurred_at) >= cutoff
        ]

        # Enforce strict sequential funnel progression per user by earliest timestamp
        user_events: dict[Any, list[tuple[datetime, str]]] = defaultdict(list)
        for e in scoped:
            user_events[e.product_user_id].append((_as_utc(e.occurred_at), e.event_name))

        stage_counts = [0] * len(steps)
        stage_daily: list[Counter[date]] = [Counter() for _ in steps]

        for uid, ev_list in user_events.items():
            ev_list.sort(key=lambda x: x[0])
            last_ts: datetime | None = None
            for idx, step_name in enumerate(steps):
                matched_ts = None
                for ts, ename in ev_list:
                    if ename == step_name and (last_ts is None or ts >= last_ts):
                        matched_ts = ts
                        break
                if matched_ts is None:
                    break
                stage_counts[idx] += 1
                stage_daily[idx][matched_ts.date()] += 1
                last_ts = matched_ts

        stages_output = []
        top_count = stage_counts[0] if stage_counts else 0
        for idx, step_name in enumerate(steps):
            cnt = stage_counts[idx]
            prev = stage_counts[idx - 1] if idx > 0 else cnt
            step_conv = round(cnt / prev * 100, 1) if prev > 0 else 0.0
            overall_conv = round(cnt / top_count * 100, 1) if top_count > 0 else 0.0
            drop_off = max(0, prev - cnt) if idx > 0 else 0
            drop_off_rate = round(drop_off / prev * 100, 1) if idx > 0 and prev > 0 else 0.0
            stages_output.append(
                {
                    "stage_index": idx + 1,
                    "event_name": step_name,
                    "label": step_name.replace("_", " ").title(),
                    "users": cnt,
                    "step_conversion_pct": step_conv,
                    "overall_conversion_pct": overall_conv,
                    "drop_off_users": drop_off,
                    "drop_off_rate_pct": drop_off_rate,
                }
            )

        # Stage-wise conversion trend (weekly buckets)
        weekly_trend = []
        wk_start = _monday_of(today - timedelta(days=min(days, 56) - 1))
        while wk_start <= today:
            wk_end = wk_start + timedelta(days=6)
            row: dict[str, Any] = {"week_start": wk_start.isoformat()}
            for idx, step_name in enumerate(steps):
                row[step_name] = sum(
                    c for d, c in stage_daily[idx].items() if wk_start <= d <= wk_end
                )
            weekly_trend.append(row)
            wk_start += timedelta(days=7)

        return {
            "funnel_type": funnel_type,
            "name": name,
            "steps": steps,
            "stages": stages_output,
            "overall_conversion_pct": stages_output[-1]["overall_conversion_pct"] if stages_output else 0.0,
            "weekly_trend": weekly_trend,
            "available_funnels": {k: v["name"] for k, v in DEFAULT_FUNNELS.items()},
            "meta": {
                "days": days,
                "contains_sample_data": data["contains_sample_data"],
                "sample_user_count": data["sample_user_count"],
            },
        }

    # ------------------------------------------------------------------
    # F. Session Analytics
    # ------------------------------------------------------------------
    def get_session_analytics(
        self,
        days: int = 30,
        include_sample: bool = True,
        reference_date: date | None = None,
    ) -> dict[str, Any]:
        data = self._load_data(include_sample=include_sample)
        today = reference_date or datetime.now(timezone.utc).date()
        cutoff = datetime.combine(today - timedelta(days=days - 1), datetime.min.time(), tzinfo=timezone.utc)

        sessions = [
            s for s in data["sessions"] if _as_utc(s.started_at) is not None and _as_utc(s.started_at) >= cutoff
        ]
        total = len(sessions)
        completed = sum(1 for s in sessions if s.status == "completed")
        abandoned = sum(1 for s in sessions if s.status == "abandoned")
        active = sum(1 for s in sessions if s.status == "active")
        completion_rate = round(completed / (completed + abandoned) * 100, 1) if (completed + abandoned) > 0 else 0.0

        durations = [s.duration_seconds for s in sessions if s.duration_seconds is not None and s.duration_seconds >= 0]
        avg_duration = round(float(np.mean(durations)), 1) if durations else 0.0
        uniq_users = len({s.product_user_id for s in sessions}) or 1
        sessions_per_user = round(total / uniq_users, 2) if total > 0 else 0.0

        # Frequently used features during these sessions
        sess_ids = {s.id for s in sessions}
        sess_features = Counter(
            e.feature_name
            for e in data["events"]
            if e.session_id in sess_ids and e.event_name not in _NON_FEATURE_EVENTS
        )

        # Activity heatmap (day of week × hour UTC)
        heatmap = np.zeros((7, 24), dtype=int)
        for s in sessions:
            dt = _as_utc(s.started_at)
            if dt is not None:
                heatmap[dt.weekday(), dt.hour] += 1

        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        return {
            "summary": {
                "total_sessions": total,
                "completed_sessions": completed,
                "abandoned_sessions": abandoned,
                "active_sessions": active,
                "completion_rate_pct": completion_rate,
                "avg_duration_seconds": avg_duration,
                "sessions_per_user": sessions_per_user,
            },
            "top_session_features": [
                {"feature_name": k, "event_count": v} for k, v in sess_features.most_common(10)
            ],
            "activity_heatmap": {
                "days": day_names,
                "hours": list(range(24)),
                "matrix": heatmap.tolist(),
            },
            "meta": {
                "days": days,
                "contains_sample_data": data["contains_sample_data"],
                "sample_user_count": data["sample_user_count"],
            },
        }

    # ------------------------------------------------------------------
    # G. Product Feedback Analytics
    # ------------------------------------------------------------------
    def get_feedback_analytics(
        self,
        days: int = 60,
        feature: str | None = None,
        include_sample: bool = True,
        reference_date: date | None = None,
    ) -> dict[str, Any]:
        data = self._load_data(include_sample=include_sample)
        today = reference_date or datetime.now(timezone.utc).date()
        cutoff = datetime.combine(today - timedelta(days=days - 1), datetime.min.time(), tzinfo=timezone.utc)

        entries = [
            fb
            for fb in data["feedback"]
            if _as_utc(fb.submitted_at) is not None
            and _as_utc(fb.submitted_at) >= cutoff
            and (not feature or feature == "All" or fb.feature_name == feature)
        ]

        total = len(entries)
        avg_rating = round(float(np.mean([fb.rating for fb in entries])), 2) if entries else 0.0
        rating_dist = Counter(fb.rating for fb in entries)
        sent_dist = Counter(fb.sentiment for fb in entries)
        cat_dist = Counter(fb.category for fb in entries)

        neg_by_feature = Counter(
            fb.feature_name or "General" for fb in entries if fb.sentiment == "Negative"
        )

        # Satisfaction trend by week
        wk_ratings: dict[date, list[int]] = defaultdict(list)
        for fb in entries:
            wk_ratings[_monday_of(_as_utc(fb.submitted_at).date())].append(fb.rating)
        satisfaction_trend = [
            {
                "week_start": wk.isoformat(),
                "avg_rating": round(float(np.mean(vals)), 2),
                "count": len(vals),
            }
            for wk, vals in sorted(wk_ratings.items())
        ]

        recommendations = []
        if neg_by_feature:
            top_feat, top_cnt = neg_by_feature.most_common(1)[0]
            recommendations.append(
                {
                    "priority": "High",
                    "area": top_feat,
                    "action": f"Investigate negative user feedback targeting '{top_feat}' and prioritize usability or bug fixes.",
                    "evidence": f"{top_cnt} negative feedback submission(s) mention '{top_feat}'.",
                }
            )
        if cat_dist.get("bug", 0) >= 2:
            recommendations.append(
                {
                    "priority": "High",
                    "area": "Reliability & Bugs",
                    "action": "Triage recurring bug reports reported via in-app feedback and verify regression coverage.",
                    "evidence": f"{cat_dist['bug']} bug feedback entries recorded.",
                }
            )
        if cat_dist.get("ux", 0) >= 2:
            recommendations.append(
                {
                    "priority": "Medium",
                    "area": "User Experience",
                    "action": "Review UX friction themes in recent feedback comments to streamline common user journeys.",
                    "evidence": f"{cat_dist['ux']} UX feedback entries recorded.",
                }
            )

        return {
            "summary": {
                "total_feedback": total,
                "avg_rating": avg_rating,
                "positive_count": sent_dist.get("Positive", 0),
                "neutral_count": sent_dist.get("Neutral", 0),
                "negative_count": sent_dist.get("Negative", 0),
                "positive_pct": round(sent_dist.get("Positive", 0) / total * 100, 1) if total else 0.0,
                "negative_pct": round(sent_dist.get("Negative", 0) / total * 100, 1) if total else 0.0,
            },
            "rating_distribution": [{"rating": r, "count": rating_dist.get(r, 0)} for r in range(1, 6)],
            "sentiment_distribution": [
                {"sentiment": s, "count": sent_dist.get(s, 0)} for s in ["Positive", "Neutral", "Negative"]
            ],
            "category_breakdown": [{"category": k, "count": v} for k, v in cat_dist.most_common()],
            "feature_complaints": [
                {"feature_name": k, "negative_count": v} for k, v in neg_by_feature.most_common(10)
            ],
            "satisfaction_trend": satisfaction_trend,
            "recent_comments": [
                {
                    "date": _as_utc(fb.submitted_at).date().isoformat(),
                    "feature_name": fb.feature_name or "General",
                    "category": fb.category,
                    "rating": fb.rating,
                    "sentiment": fb.sentiment,
                    "comment": fb.comment,
                    "is_sample_data": fb.is_sample_data,
                }
                for fb in entries[:30]
            ],
            "recommendations": recommendations,
            "meta": {
                "days": days,
                "contains_sample_data": data["contains_sample_data"],
                "sample_user_count": data["sample_user_count"],
            },
        }

    # ------------------------------------------------------------------
    # H. Product Insights & Actionable Recommendations
    # ------------------------------------------------------------------
    def get_product_insights(
        self,
        days: int = 30,
        include_sample: bool = True,
        reference_date: date | None = None,
    ) -> dict[str, Any]:
        today = reference_date or datetime.now(timezone.utc).date()
        overview = self.get_overview(days=days, include_sample=include_sample, reference_date=today)
        retention = self.get_retention_and_cohorts(days=max(days, 30), include_sample=include_sample, reference_date=today)
        features = self.get_feature_adoption(days=days, include_sample=include_sample, reference_date=today)
        reg_funnel = self.get_funnel_analysis("registration", days=max(days, 60), include_sample=include_sample, reference_date=today)
        wf_funnel = self.get_funnel_analysis("conversation_analysis", days=max(days, 60), include_sample=include_sample, reference_date=today)
        sessions = self.get_session_analytics(days=days, include_sample=include_sample, reference_date=today)
        feedback = self.get_feedback_analytics(days=max(days, 60), include_sample=include_sample, reference_date=today)

        kpis = overview["kpis"]
        if kpis["total_registered_users"] < 3 or kpis["total_events_in_range"] < 10:
            return {
                "sufficient_data": False,
                "message": (
                    "Insufficient product event data to generate reliable product insights "
                    "(requires at least 3 registered users and 10 tracked events in the selected window). "
                    "Continue using the app or load the synthetic Product Analytics demo dataset."
                ),
                "problems": [],
                "positive_signals": [],
                "recommendations": [],
                "contains_sample_data": overview["meta"]["contains_sample_data"],
            }

        problems: list[dict[str, str]] = []
        positive_signals: list[dict[str, str]] = []
        recommendations: list[dict[str, str]] = []

        # 1. Engagement trend comparison (recent half vs earlier half)
        daily = overview["trends"]["daily"]
        if len(daily) >= 8:
            mid = len(daily) // 2
            old_avg = float(np.mean([d["dau"] for d in daily[:mid]]))
            new_avg = float(np.mean([d["dau"] for d in daily[mid:]]))
            if old_avg > 0 and (new_avg - old_avg) / old_avg <= -0.15:
                pct_drop = round((new_avg - old_avg) / old_avg * 100, 1)
                problems.append(
                    {
                        "type": "Declining Engagement",
                        "severity": "High",
                        "detail": f"Average daily active users moved from {old_avg:.1f} to {new_avg:.1f} ({pct_drop}%).",
                    }
                )
                recommendations.append(
                    {
                        "priority": "High",
                        "area": "User Engagement",
                        "action": "Investigate drop-off drivers and re-engage inactive cohorts with targeted workflow reminders.",
                        "evidence": f"{pct_drop}% shift in average DAU across the {days}-day window.",
                    }
                )
            elif old_avg > 0 and (new_avg - old_avg) / old_avg >= 0.15:
                pct_gain = round((new_avg - old_avg) / old_avg * 100, 1)
                positive_signals.append(
                    {
                        "type": "Growing Engagement",
                        "detail": f"Average daily active users rose from {old_avg:.1f} to {new_avg:.1f} (+{pct_gain}%).",
                    }
                )

        # 2. Retention checks
        d7 = retention["summary"]["day_7_retention_pct"]
        if d7 is not None and d7 < 30.0:
            problems.append(
                {
                    "type": "Poor Day-7 Retention",
                    "severity": "High",
                    "detail": f"Day-7 retention is {d7}% across {retention['summary']['day_7_detail']['eligible_users']} eligible user(s).",
                }
            )
            recommendations.append(
                {
                    "priority": "High",
                    "area": "Onboarding & Retention",
                    "action": "Strengthen first-week onboarding checklists and guide new users to high-value features faster.",
                    "evidence": f"Day-7 retention measured at {d7}%.",
                }
            )
        elif d7 is not None and d7 >= 45.0:
            positive_signals.append(
                {
                    "type": "Healthy Day-7 Retention",
                    "detail": f"Day-7 retention stands at {d7}%.",
                }
            )

        # 3. Low feature adoption
        low_feats = [f for f in features["features"] if f["adoption_rate_pct"] < 30.0]
        if low_feats:
            sample_names = ", ".join(f["feature_name"] for f in low_feats[:3])
            problems.append(
                {
                    "type": "Low Feature Adoption",
                    "severity": "Medium",
                    "detail": f"{len(low_feats)} feature(s) below 30% adoption: {sample_names}.",
                }
            )
            recommendations.append(
                {
                    "priority": "Medium",
                    "area": "Feature Discovery",
                    "action": f"Improve discoverability and in-app guidance for: {sample_names}.",
                    "evidence": f"Adoption rates under 30% in last {days} days.",
                }
            )

        # 4. Funnel drop-off
        for fn in (reg_funnel, wf_funnel):
            stages = fn["stages"]
            if len(stages) >= 2 and stages[0]["users"] >= 3:
                worst = max(stages[1:], key=lambda s: s["drop_off_rate_pct"])
                if worst["drop_off_rate_pct"] >= 30.0:
                    problems.append(
                        {
                            "type": "High Funnel Drop-Off",
                            "severity": "High",
                            "detail": f"{fn['name']} loses {worst['drop_off_rate_pct']}% ({worst['drop_off_users']} users) at '{worst['label']}'.",
                        }
                    )
                    recommendations.append(
                        {
                            "priority": "High",
                            "area": fn["name"],
                            "action": f"Reduce friction immediately before stage '{worst['label']}' and audit validation/latency bottlenecks.",
                            "evidence": f"{worst['drop_off_rate_pct']}% stage drop-off.",
                        }
                    )

        # 5. Abandoned sessions
        ab_total = sessions["summary"]["abandoned_sessions"]
        tot_sess = sessions["summary"]["completed_sessions"] + ab_total
        if tot_sess >= 5 and ab_total / tot_sess >= 0.25:
            ab_pct = round(ab_total / tot_sess * 100, 1)
            problems.append(
                {
                    "type": "Frequently Abandoned Sessions",
                    "severity": "Medium",
                    "detail": f"{ab_total} of {tot_sess} finished sessions ({ab_pct}%) were abandoned.",
                }
            )
            recommendations.append(
                {
                    "priority": "Medium",
                    "area": "Workflow Reliability & UX",
                    "action": "Save intermediate progress automatically and simplify multi-step screens to reduce mid-session exits.",
                    "evidence": f"{ab_pct}% session abandonment rate.",
                }
            )

        # 6. Feedback signals
        recommendations.extend(feedback["recommendations"])

        return {
            "sufficient_data": True,
            "message": f"Generated from {kpis['total_registered_users']} tracked product user(s) and {kpis['total_events_in_range']} event(s).",
            "problems": problems,
            "positive_signals": positive_signals,
            "recommendations": recommendations,
            "contains_sample_data": overview["meta"]["contains_sample_data"],
        }

    def list_events(
        self,
        days: int = 30,
        feature: str | None = None,
        event_name: str | None = None,
        include_sample: bool = True,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        data = self._load_data(include_sample=include_sample)
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        rows = []
        for e in reversed(data["events"]):
            dt = _as_utc(e.occurred_at)
            if dt and dt < cutoff:
                continue
            if feature and feature != "All" and e.feature_name != feature:
                continue
            if event_name and event_name != "All" and e.event_name != event_name:
                continue
            u = data["user_map"].get(e.product_user_id)
            rows.append(
                {
                    "id": str(e.id),
                    "user": u.display_name if u else "Unknown",
                    "event_name": e.event_name,
                    "feature_name": e.feature_name,
                    "workflow_name": e.workflow_name,
                    "occurred_at": dt.isoformat() if dt else None,
                    "metadata": e.event_metadata,
                    "is_sample_data": e.is_sample_data,
                }
            )
            if len(rows) >= limit:
                break
        return rows
