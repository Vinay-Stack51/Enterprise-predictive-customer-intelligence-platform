"""
Comprehensive End-to-End Integration Tests for the Enterprise Predictive
Customer Intelligence Platform.

Runs against an isolated SQLite database (zero dependency on a live
PostgreSQL server) using FastAPI TestClient and the real trained NLP/ML
models. Tests auth, CRUD, audio upload validation, full AI analysis
pipeline, segmentation, churn prediction, dashboard KPI accuracy,
business insights, demo dataset idempotency, and system status safety.
"""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker


@pytest.fixture(scope="module")
def e2e_env():
    """Spin up an isolated temp SQLite DB and FastAPI TestClient."""
    tmp_dir = tempfile.TemporaryDirectory()
    db_path = Path(tmp_dir.name) / "e2e_test.db"

    os.environ["SECRET_KEY"] = "e2e-test-secret-key-for-testing-only-32chars"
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

    # Redirect global engine/SessionLocal so lifespan & health checks hit the test DB
    orig_engine = db_session_mod.engine
    orig_session_local = db_session_mod.SessionLocal
    orig_main_session_local = main_mod.SessionLocal
    db_session_mod.engine = engine
    db_session_mod.SessionLocal = TestingSession
    main_mod.SessionLocal = TestingSession

    # Seed default admin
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
    db_session_mod.SessionLocal = orig_session_local
    main_mod.SessionLocal = orig_main_session_local
    engine.dispose()
    tmp_dir.cleanup()


def _login_admin(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/v1/auth/login",
        data={"username": "admin@cx-platform.local", "password": "ChangeMe123!"},
    )
    assert resp.status_code == 200, resp.text
    tokens = resp.json()
    return {"Authorization": f"Bearer {tokens['access_token']}"}


def test_health_and_auth_guards(e2e_env):
    client, _ = e2e_env
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["database"]["connected"] is True

    # Bad password returns 401
    bad = client.post(
        "/api/v1/auth/login",
        data={"username": "admin@cx-platform.local", "password": "wrong"},
    )
    assert bad.status_code == 401

    # Valid admin login + /auth/me (catches EmailStr .local validation regression)
    headers = _login_admin(client)
    me = client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200, me.text
    assert me.json()["email"] == "admin@cx-platform.local"

    # Protected route without token returns 401
    unauth = client.get("/api/v1/customers")
    assert unauth.status_code == 401

    # Malformed JWT returns 401 (never 500)
    bad_tok = client.get("/api/v1/customers", headers={"Authorization": "Bearer not-a-jwt"})
    assert bad_tok.status_code == 401


def test_customer_crud_and_duplicate_prevention(e2e_env):
    client, _ = e2e_env
    headers = _login_admin(client)
    email = f"alice-{uuid.uuid4().hex[:6]}@corp.example"

    create_resp = client.post(
        "/api/v1/customers",
        headers=headers,
        json={
            "full_name": "Alice Mercer",
            "email": email,
            "account_tier": "enterprise",
            "tenure_months": 18,
            "lifetime_value": 24000.0,
            "region": "North America",
        },
    )
    assert create_resp.status_code == 201, create_resp.text
    cid = create_resp.json()["id"]

    # Duplicate email returns 409
    dup_resp = client.post(
        "/api/v1/customers",
        headers=headers,
        json={"full_name": "Alice Dup", "email": email},
    )
    assert dup_resp.status_code == 409

    # Update customer
    upd = client.patch(
        f"/api/v1/customers/{cid}",
        headers=headers,
        json={"lifetime_value": 28000.0},
    )
    assert upd.status_code == 200
    assert upd.json()["lifetime_value"] == 28000.0


def test_audio_upload_validation(e2e_env):
    client, _ = e2e_env
    headers = _login_admin(client)
    cust_id = client.get("/api/v1/customers", headers=headers).json()[0]["id"]
    call = client.post(
        "/api/v1/calls",
        headers=headers,
        json={"customer_id": cust_id, "channel": "uploaded_audio"},
    )
    assert call.status_code == 201
    call_id = call.json()["id"]

    # Empty file rejected (422)
    r_empty = client.post(
        f"/api/v1/calls/{call_id}/transcribe",
        headers=headers,
        files={"audio_file": ("empty.wav", b"", "audio/wav")},
    )
    assert r_empty.status_code == 422

    # Unsupported extension rejected (422)
    r_ext = client.post(
        f"/api/v1/calls/{call_id}/transcribe",
        headers=headers,
        files={"audio_file": ("malware.exe", b"MZ12345678901234", "application/octet-stream")},
    )
    assert r_ext.status_code == 422

    # Fake WAV header rejected (422)
    r_wav = client.post(
        f"/api/v1/calls/{call_id}/transcribe",
        headers=headers,
        files={"audio_file": ("../../evil.wav", b"not-a-real-wav-file-data", "audio/wav")},
    )
    assert r_wav.status_code == 422


def test_full_conversation_analysis_pipeline_and_insights_guard(e2e_env):
    client, _ = e2e_env
    headers = _login_admin(client)
    cust_id = client.get("/api/v1/customers", headers=headers).json()[0]["id"]

    # Negative complaint conversation
    r1 = client.post(
        "/api/v1/intelligence/conversations/analyze",
        headers=headers,
        json={
            "customer_id": cust_id,
            "text": "I am furious! I was charged twice on my invoice and nobody responded. The service quality is terrible and I want a billing dispute opened immediately.",
            "channel": "phone",
            "duration_seconds": 320,
        },
    )
    assert r1.status_code == 201, r1.text
    analysis = r1.json()["analysis"]
    assert analysis["sentiment"]["label"] in {"Negative", "Neutral", "Positive"}
    assert analysis["sentiment"]["label"] == "Negative"
    assert analysis["emotion"]["label"]
    assert analysis["intent"]["label"]
    assert analysis["summary"]
    assert len(analysis["pain_points"]) >= 1
    assert "satisfaction" in analysis
    assert "resolution_time" in analysis
    assert "escalation" in analysis
    assert analysis["ai_response"]["response_text"]

    # Insufficient data guard should be honest when < 3 analyzed conversations
    ins = client.get("/api/v1/intelligence/insights", headers=headers)
    assert ins.status_code == 200
    assert ins.json()["sufficient_data"] is False


def test_demo_load_idempotency_dashboard_segmentation_churn_insights(e2e_env):
    client, _ = e2e_env
    headers = _login_admin(client)

    load1 = client.post("/api/v1/intelligence/demo/load", headers=headers)
    assert load1.status_code == 200, load1.text
    body1 = load1.json()
    assert body1["status"] == "loaded"
    assert body1["customers_created"] == 20
    assert body1["conversations_created"] >= 50
    assert body1["is_sample_data"] is True

    # Reloading must be idempotent (no duplicate sample records)
    load2 = client.post("/api/v1/intelligence/demo/load", headers=headers)
    assert load2.status_code == 200
    assert load2.json()["status"] == "already_loaded"

    # Dashboard KPIs must match actual stored records
    customers = client.get("/api/v1/customers?limit=200", headers=headers).json()
    dash = client.get("/api/v1/intelligence/dashboard?days=90", headers=headers).json()
    kpis = dash["kpis"]
    assert kpis["total_customers"] == len(customers)
    assert kpis["total_conversations"] >= 50
    assert kpis["positive_sentiment_pct"] + kpis["negative_sentiment_pct"] + kpis["neutral_sentiment_pct"] == pytest.approx(100.0, abs=0.5)
    assert dash["meta"]["contains_sample_data"] is True

    # Segmentation must use K-Means now (>= 4 customers)
    seg = client.get("/api/v1/intelligence/segmentation", headers=headers).json()
    assert seg["method"] == "kmeans_behavioral_clustering"
    assert sum(s["customer_count"] for s in seg["segments"]) == len(customers)

    # Churn risk must classify Low/Medium/High with explanations
    churn = client.get("/api/v1/intelligence/churn", headers=headers).json()
    assert len(churn["customers"]) == len(customers)
    assert sum(churn["distribution"].values()) == len(customers)
    assert all(c["risk_level"] in {"High", "Medium", "Low"} for c in churn["customers"])
    assert all(c["explanation"] and len(c["risk_factors"]) >= 1 for c in churn["customers"])

    # Business insights must now be sufficient and populated
    insights = client.get("/api/v1/intelligence/insights?days=90", headers=headers).json()
    assert insights["sufficient_data"] is True
    assert len(insights["recommendations"]) >= 1

    # System status must not leak secrets
    status_resp = client.get("/api/v1/intelligence/system-status", headers=headers)
    assert status_resp.status_code == 200
    st_json = status_resp.json()
    assert "SECRET_KEY" not in str(st_json)
    assert "password" not in str(st_json).lower()
    assert all(m["ready"] for m in st_json["models"])

    # Clear demo dataset removes only @demo-cx.example records
    clr = client.delete("/api/v1/intelligence/demo/clear", headers=headers)
    assert clr.status_code == 200
    assert clr.json()["customers_deleted"] == 20
    remaining = client.get("/api/v1/customers?limit=200", headers=headers).json()
    assert len(remaining) == 1  # Alice Mercer remains untouched!
