"""
Comprehensive Unit & Integration Tests for the Product Analytics Module.

Uses manually constructed ground-truth datasets with exact expected values
to verify DAU/WAU/MAU deduplication, Day 1/7/30 retention & cohort math,
feature adoption rates, sequential funnel conversion & drop-off, session
duration/completion, feedback analytics, Product Insights guards, API
validation, DB persistence, and sample data isolation.
"""

from __future__ import annotations

import os
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker


@pytest.fixture(scope="module")
def pa_env():
    tmp_dir = tempfile.TemporaryDirectory()
    db_path = Path(tmp_dir.name) / "pa_test.db"

    os.environ["SECRET_KEY"] = "pa-test-secret-key-for-testing-only-32chars"
    os.environ["USE_SQLITE_FALLBACK"] = "true"
    os.environ["SQLITE_DB_PATH"] = str(db_path)
    os.environ["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"

    from app.core.config import get_settings

    get_settings.cache_clear()

    import app.db.session as db_session_mod
    import app.main as main_mod
    import app.models  # noqa: F401
    from app.db.base import Base
    from app.db.init_db import init_db
    from app.db.session import get_db

    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _fk_pragma(dbapi_conn, _rec):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False, future=True)

    orig_engine = db_session_mod.engine
    orig_sl = db_session_mod.SessionLocal
    orig_main_sl = main_mod.SessionLocal
    db_session_mod.engine = engine
    db_session_mod.SessionLocal = TestingSession
    main_mod.SessionLocal = TestingSession

    with TestingSession() as s:
        init_db(s)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    main_mod.app.dependency_overrides[get_db] = override_get_db
    with TestClient(main_mod.app) as client:
        yield client, TestingSession

    main_mod.app.dependency_overrides.clear()
    db_session_mod.engine = orig_engine
    db_session_mod.SessionLocal = orig_sl
    main_mod.SessionLocal = orig_main_sl
    engine.dispose()
    tmp_dir.cleanup()


def _admin_headers(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/v1/auth/login",
        data={"username": "admin@cx-platform.local", "password": "ChangeMe123!"},
    )
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def test_exact_math_dau_wau_mau_retention_features_funnels_sessions_feedback(pa_env):
    """
    Manually constructed dataset anchored at ref_date = 2026-12-28:
      - U1: registered Day-30 (2026-11-28), active Day-30 (D0), Day-29 (D1),
            Day-23 (D7), Day-0 (D30 = ref_date). Uses FeatureA & FeatureB.
      - U2: registered Day-10 (2026-12-18), active Day-10 (D0), Day-9 (D1),
            Day-3 (D7). Uses FeatureA only.
      - U3: registered Day-0 (2026-12-28 = ref_date), active Day-0 (D0) twice
            (tests NO double-counting in DAU!). No feature events.
      Expected on ref_date = 2026-12-28:
        - Total registered = 3
        - DAU = 2 (U1, U3) — NOT 3!
        - WAU (last 7d: Dec 22..28) = 3 (U1 on Dec 28, U2 on Dec 25, U3 on Dec 28)
        - MAU (last 30d: Nov 29..Dec 28) = 3 (U1, U2, U3)
        - Day-1 retention: eligible = 2 (U1, U2), retained = 2 (U1 on D1, U2 on D1) -> 100.0%
        - Day-7 retention: eligible = 2 (U1, U2), retained = 2 (U1 on D7, U2 on D7) -> 100.0%
        - Day-30 retention: eligible = 1 (U1 only), retained = 1 (U1 on D30) -> 100.0%
        - Feature adoption (30d): FeatureA = 2/3 = 66.7%, FeatureB = 1/3 = 33.3%
        - Registration funnel: website_visit(3) -> registration_started(2) -> registration_completed(2) -> first_login(1)
    """
    _, SessionCls = pa_env
    from app.services.product_analytics_service import ProductAnalyticsService

    ref_date = date(2026, 12, 28)

    def _dt(days_ago: int, hour: int = 10, minute: int = 0) -> datetime:
        d = ref_date - timedelta(days=days_ago)
        return datetime(d.year, d.month, d.day, hour, minute, tzinfo=timezone.utc)

    with SessionCls() as db:
        svc = ProductAnalyticsService(db)

        # Register 3 exact users
        u1 = svc.get_or_create_product_user("u1", display_name="User One", registered_at=_dt(30), seen_at=_dt(30))
        u2 = svc.get_or_create_product_user("u2", display_name="User Two", registered_at=_dt(10), seen_at=_dt(10))
        u3 = svc.get_or_create_product_user("u3", display_name="User Three", registered_at=_dt(0), seen_at=_dt(0))
        db.commit()

        # U1 funnel + retention events (D0, D1, D7, D30)
        svc.track_event(None, "website_visit", "Onboarding", user_key="u1", occurred_at=_dt(30, 9, 0))
        svc.track_event(None, "registration_started", "Onboarding", user_key="u1", occurred_at=_dt(30, 9, 5))
        svc.track_event(None, "registration_completed", "Onboarding", user_key="u1", occurred_at=_dt(30, 9, 10))
        svc.track_event(None, "first_login", "Auth", user_key="u1", occurred_at=_dt(30, 9, 15))
        svc.track_event(None, "feature_used", "FeatureA", user_key="u1", occurred_at=_dt(29, 10, 0))  # D1
        svc.track_event(None, "feature_used", "FeatureB", user_key="u1", occurred_at=_dt(23, 11, 0))  # D7
        svc.track_event(None, "feature_used", "FeatureA", user_key="u1", occurred_at=_dt(0, 12, 0))   # D30

        # U2 funnel + retention events (D0, D1, D7)
        svc.track_event(None, "website_visit", "Onboarding", user_key="u2", occurred_at=_dt(10, 9, 0))
        svc.track_event(None, "registration_started", "Onboarding", user_key="u2", occurred_at=_dt(10, 9, 5))
        svc.track_event(None, "registration_completed", "Onboarding", user_key="u2", occurred_at=_dt(10, 9, 10))
        svc.track_event(None, "feature_used", "FeatureA", user_key="u2", occurred_at=_dt(9, 10, 0))   # D1
        svc.track_event(None, "feature_used", "FeatureA", user_key="u2", occurred_at=_dt(3, 10, 0))   # D7

        # U3 active TWICE on ref_date (must only count ONCE in DAU!)
        svc.track_event(None, "website_visit", "Onboarding", user_key="u3", occurred_at=_dt(0, 8, 0))
        svc.track_event(None, "website_visit", "Onboarding", user_key="u3", occurred_at=_dt(0, 14, 0))

        # Sessions: S1 completed (600s) for u1 on Day 0, S2 abandoned (120s) for u2 on Day -3
        svc.start_session(None, session_key="s_math_1", entry_page="FeatureA", started_at=_dt(0, 10, 0), user_key="u1")
        svc.end_session("s_math_1", status="completed", ended_at=_dt(0, 10, 10))  # 600s

        svc.start_session(None, session_key="s_math_2", entry_page="FeatureB", started_at=_dt(3, 11, 0), user_key="u2")
        svc.end_session("s_math_2", status="abandoned", ended_at=_dt(3, 11, 2))   # 120s

        # Feedback: ratings 5 (Positive) for u1 and 2 (Negative) for u2 -> avg 3.5
        svc.submit_feedback(None, rating=5, category="ux", feature_name="FeatureA", comment="Great!", submitted_at=_dt(0, 12, 0), user_key="u1")
        svc.submit_feedback(None, rating=2, category="bug", feature_name="FeatureB", comment="Slow.", submitted_at=_dt(3, 12, 5), user_key="u2")

        # --- Assertions (exact 3-user ground truth, zero double-counting) ---
        ov = svc.get_overview(days=30, include_sample=False, reference_date=ref_date)
        k = ov["kpis"]
        assert k["total_registered_users"] == 3
        assert k["dau"] == 2  # u1 and u3 ONLY (u3 logged 2 events on ref_date, counted once!)
        assert k["wau"] == 3  # u1 (D0), u2 (D3), u3 (D0)
        assert k["mau"] == 3

        ret = svc.get_retention_and_cohorts(days=60, include_sample=False, reference_date=ref_date)
        assert ret["summary"]["day_1_detail"]["eligible_users"] == 2
        assert ret["summary"]["day_1_detail"]["retained_users"] == 2
        assert ret["summary"]["day_1_retention_pct"] == 100.0
        assert ret["summary"]["day_7_detail"]["eligible_users"] == 2
        assert ret["summary"]["day_7_detail"]["retained_users"] == 2
        assert ret["summary"]["day_7_retention_pct"] == 100.0
        assert ret["summary"]["day_30_detail"]["eligible_users"] == 1
        assert ret["summary"]["day_30_detail"]["retained_users"] == 1
        assert ret["summary"]["day_30_retention_pct"] == 100.0
        assert len(ret["cohorts"]) >= 3

        fa = svc.get_feature_adoption(days=30, include_sample=False, reference_date=ref_date)
        by_name = {f["feature_name"]: f for f in fa["features"]}
        assert by_name["FeatureA"]["unique_users"] == 2
        assert by_name["FeatureA"]["adoption_rate_pct"] == pytest.approx(66.7, abs=0.1)
        assert by_name["FeatureB"]["unique_users"] == 1
        assert by_name["FeatureB"]["adoption_rate_pct"] == pytest.approx(33.3, abs=0.1)

        fn = svc.get_funnel_analysis("registration", days=60, include_sample=False, reference_date=ref_date)
        stages = {s["event_name"]: s for s in fn["stages"]}
        assert stages["website_visit"]["users"] == 3
        assert stages["registration_started"]["users"] == 2
        assert stages["registration_completed"]["users"] == 2
        assert stages["first_login"]["users"] == 1
        assert stages["registration_started"]["drop_off_users"] == 1
        assert stages["registration_started"]["drop_off_rate_pct"] == pytest.approx(33.3, abs=0.1)

        sess = svc.get_session_analytics(days=30, include_sample=False, reference_date=ref_date)
        assert sess["summary"]["total_sessions"] == 2
        assert sess["summary"]["completed_sessions"] == 1
        assert sess["summary"]["abandoned_sessions"] == 1
        assert sess["summary"]["completion_rate_pct"] == 50.0
        assert sess["summary"]["avg_duration_seconds"] == pytest.approx(360.0, abs=0.1)

        fb = svc.get_feedback_analytics(days=30, include_sample=False, reference_date=ref_date)
        assert fb["summary"]["total_feedback"] == 2
        assert fb["summary"]["avg_rating"] == pytest.approx(3.5, abs=0.01)
        assert fb["summary"]["positive_count"] == 1
        assert fb["summary"]["negative_count"] == 1


def test_api_endpoints_validation_and_demo_isolation(pa_env):
    client, _ = pa_env
    headers = _admin_headers(client)

    # Validation: invalid feedback rating (>5) rejected with 422
    bad_fb = client.post(
        "/api/v1/product-analytics/feedback",
        headers=headers,
        json={"rating": 6, "category": "ux"},
    )
    assert bad_fb.status_code == 422

    # Validation: custom funnel needs >= 2 steps
    bad_fn = client.post(
        "/api/v1/product-analytics/funnels/custom",
        headers=headers,
        json={"name": "Bad", "steps": ["only_one"]},
    )
    assert bad_fn.status_code == 422

    # Real user event tracking persists
    ev_resp = client.post(
        "/api/v1/product-analytics/events",
        headers=headers,
        json={"event_name": "dashboard_visit", "feature_name": "Overview Dashboard"},
    )
    assert ev_resp.status_code == 201

    # Load synthetic Product Analytics demo dataset
    load1 = client.post("/api/v1/product-analytics/demo/load", headers=headers)
    assert load1.status_code == 200, load1.text
    b1 = load1.json()
    assert b1["status"] == "loaded"
    assert b1["users_created"] == 45
    assert b1["events_created"] > 200
    assert b1["is_sample_data"] is True

    # Idempotency check
    load2 = client.post("/api/v1/product-analytics/demo/load", headers=headers)
    assert load2.status_code == 200
    assert load2.json()["status"] == "already_loaded"

    # All analytics endpoints return live data with sample flag
    ov = client.get("/api/v1/product-analytics/overview?days=60", headers=headers).json()
    assert ov["meta"]["contains_sample_data"] is True
    assert ov["meta"]["sample_user_count"] == 45

    ret = client.get("/api/v1/product-analytics/retention?days=60", headers=headers).json()
    assert len(ret["cohorts"]) >= 3

    feats = client.get("/api/v1/product-analytics/features?days=60", headers=headers).json()
    assert len(feats["features"]) >= 5

    fn = client.get("/api/v1/product-analytics/funnels?funnel_type=registration&days=60", headers=headers).json()
    assert fn["stages"][0]["users"] >= 40

    sess = client.get("/api/v1/product-analytics/sessions?days=60", headers=headers).json()
    assert sess["summary"]["total_sessions"] > 45

    ins = client.get("/api/v1/product-analytics/insights?days=60", headers=headers).json()
    assert ins["sufficient_data"] is True
    assert ins["contains_sample_data"] is True

    # Customer Intelligence module must remain completely separate (0 customers created!)
    custs = client.get("/api/v1/customers", headers=headers).json()
    assert len(custs) == 0

    # Clear demo data removes ONLY is_sample_data=True records
    clr = client.delete("/api/v1/product-analytics/demo/clear", headers=headers)
    assert clr.status_code == 200
    assert clr.json()["users_deleted"] == 45

    ov_after = client.get("/api/v1/product-analytics/overview?days=60&include_sample=true", headers=headers).json()
    assert ov_after["meta"]["sample_user_count"] == 0
    assert ov_after["kpis"]["total_registered_users"] >= 1  # real admin event preserved!
