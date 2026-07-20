"""
Shared pytest fixtures for the backend test suite.

Tests run against a **real PostgreSQL database** (not SQLite) because
the schema uses genuinely Postgres-specific column types (native ENUM,
JSONB) that don't compile against other dialects — confirmed directly:
attempting `Base.metadata.create_all()` against an in-memory SQLite
engine fails with `CompileError: ... can't render element of type
JSONB`. Compromising the schema to accommodate a lighter-weight test
database would defeat the purpose of testing the real schema, so this
suite expects a Postgres instance reachable via the same
`POSTGRES_*` environment variables used everywhere else, pointed at a
dedicated test database (`cx_platform_test` by convention) with
migrations already applied via `alembic upgrade head`.

Each test runs inside a SAVEPOINT-nested transaction that is rolled
back after the test completes, so tests never leave residue and never
see each other's data, without needing to recreate the schema per test.
"""

import os
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

os.environ.setdefault("SECRET_KEY", "test-secret-key")
os.environ.setdefault("POSTGRES_USER", os.environ.get("POSTGRES_USER", "postgres"))
os.environ.setdefault("POSTGRES_PASSWORD", os.environ.get("POSTGRES_PASSWORD", "postgres"))
os.environ.setdefault("POSTGRES_HOST", os.environ.get("POSTGRES_HOST", "localhost"))
os.environ.setdefault("POSTGRES_DB", os.environ.get("POSTGRES_DB", "cx_platform_test"))

from app.core.constants import UserRole  # noqa: E402
from app.core.security import create_access_token  # noqa: E402
from app.db.session import get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models.agent import Agent  # noqa: E402
from app.models.customer import Customer  # noqa: E402
from app.models.user import User  # noqa: E402
from app.repositories.user_repository import UserRepository  # noqa: E402
from app.core.security import hash_password  # noqa: E402


@pytest.fixture(scope="session")
def test_engine():
    """Engine bound to the dedicated test database (migrations already applied)."""
    from app.core.config import settings

    engine = create_engine(str(settings.DATABASE_URL), future=True)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(test_engine):
    """
    Yields a SQLAlchemy session wrapped in an outer transaction + a
    SAVEPOINT, both rolled back at teardown — so each test is fully
    isolated without needing to drop/recreate tables per test.
    """
    connection = test_engine.connect()
    outer_transaction = connection.begin()

    SessionLocal = sessionmaker(bind=connection, future=True)
    session = SessionLocal()

    session.begin_nested()

    @event.listens_for(session, "after_transaction_end")
    def restart_savepoint(sess, transaction):
        if transaction.nested and not transaction._parent.nested:
            sess.begin_nested()

    yield session

    session.close()
    outer_transaction.rollback()
    connection.close()


@pytest.fixture
def client(db_session):
    """TestClient with the `get_db` dependency overridden to the isolated test session."""

    def _override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _unique_email(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}@example.com"


@pytest.fixture
def admin_user(db_session):
    user = User(
        email=_unique_email("admin"),
        hashed_password=hash_password("AdminPass123!"),
        full_name="Test Admin",
        role=UserRole.ADMIN,
        is_active=True,
    )
    db_session.add(user)
    db_session.flush()
    return user


@pytest.fixture
def agent_user(db_session):
    user = User(
        email=_unique_email("agent"),
        hashed_password=hash_password("AgentPass123!"),
        full_name="Test Agent",
        role=UserRole.AGENT,
        is_active=True,
    )
    db_session.add(user)
    db_session.flush()

    agent = Agent(
        user_id=user.id,
        employee_code=f"EMP-{uuid.uuid4().hex[:6]}",
        department="Support",
        seniority_level="mid",
        max_concurrent_calls=3,
    )
    db_session.add(agent)
    db_session.flush()
    return user, agent


@pytest.fixture
def manager_user(db_session):
    user = User(
        email=_unique_email("manager"),
        hashed_password=hash_password("ManagerPass123!"),
        full_name="Test Manager",
        role=UserRole.MANAGER,
        is_active=True,
    )
    db_session.add(user)
    db_session.flush()
    return user


@pytest.fixture
def auth_headers():
    """Returns a function that builds an Authorization header for a given user."""

    def _make_headers(user: User) -> dict:
        token = create_access_token(subject=str(user.id), role=user.role.value)
        return {"Authorization": f"Bearer {token}"}

    return _make_headers


@pytest.fixture
def sample_customer(db_session):
    customer = Customer(
        full_name="Jane Doe",
        email=_unique_email("customer"),
        phone_number="555-0100",
        account_tier="premium",
        tenure_months=24,
        lifetime_value=5000.0,
        region="us-east",
    )
    db_session.add(customer)
    db_session.flush()
    return customer
