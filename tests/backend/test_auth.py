"""
Tests for authentication endpoints: registration, login, token refresh,
and current-user lookup. Runs against a real Postgres test database
(see `conftest.py`).
"""

import uuid


class TestRegister:
    def test_register_creates_new_user(self, client):
        email = f"newuser-{uuid.uuid4().hex[:8]}@example.com"
        response = client.post(
            "/api/v1/auth/register",
            json={
                "email": email,
                "full_name": "New User",
                "password": "SecurePass123",
                "role": "agent",
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["email"] == email
        assert data["role"] == "agent"
        assert "hashed_password" not in data

    def test_register_rejects_duplicate_email(self, client):
        email = f"dup-{uuid.uuid4().hex[:8]}@example.com"
        payload = {
            "email": email,
            "full_name": "First User",
            "password": "SecurePass123",
            "role": "agent",
        }
        first = client.post("/api/v1/auth/register", json=payload)
        assert first.status_code == 201

        second = client.post("/api/v1/auth/register", json=payload)
        assert second.status_code == 409

    def test_register_rejects_short_password(self, client):
        response = client.post(
            "/api/v1/auth/register",
            json={
                "email": f"shortpw-{uuid.uuid4().hex[:8]}@example.com",
                "full_name": "Short Password",
                "password": "short",
                "role": "agent",
            },
        )
        assert response.status_code == 422


class TestLogin:
    def test_login_with_valid_credentials_returns_tokens(self, client):
        email = f"login-{uuid.uuid4().hex[:8]}@example.com"
        client.post(
            "/api/v1/auth/register",
            json={
                "email": email,
                "full_name": "Login User",
                "password": "SecurePass123",
                "role": "agent",
            },
        )

        response = client.post(
            "/api/v1/auth/login",
            data={"username": email, "password": "SecurePass123"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert "refresh_token" in data
        assert data["token_type"] == "bearer"

    def test_login_with_wrong_password_returns_401(self, client):
        email = f"wrongpw-{uuid.uuid4().hex[:8]}@example.com"
        client.post(
            "/api/v1/auth/register",
            json={
                "email": email,
                "full_name": "Wrong Password User",
                "password": "SecurePass123",
                "role": "agent",
            },
        )

        response = client.post(
            "/api/v1/auth/login",
            data={"username": email, "password": "WrongPassword"},
        )
        assert response.status_code == 401

    def test_login_with_nonexistent_email_returns_401(self, client):
        response = client.post(
            "/api/v1/auth/login",
            data={"username": "nobody@example.com", "password": "whatever123"},
        )
        assert response.status_code == 401

    def test_login_is_case_insensitive_and_trims_email(self, client):
        email = f"mixedcase-{uuid.uuid4().hex[:8]}@example.com"
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "email": email,
                "full_name": "Mixed Case User",
                "password": "SecurePass123",
                "role": "agent",
            },
        )
        assert reg.status_code == 201

        response = client.post(
            "/api/v1/auth/login",
            data={"username": f"  {email.upper()}  ", "password": "SecurePass123"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["access_token"]
        assert data["token_type"] == "bearer"

    def test_login_then_me_returns_authenticated_user(self, client, admin_user):
        login_res = client.post(
            "/api/v1/auth/login",
            data={"username": admin_user.email, "password": "AdminPass123!"},
        )
        assert login_res.status_code == 200
        token = login_res.json()["access_token"]

        me_res = client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert me_res.status_code == 200
        profile = me_res.json()
        assert profile["email"] == admin_user.email
        assert profile["role"] == "admin"

    def test_login_inactive_user_returns_403(self, client, db_session, admin_user):
        admin_user.is_active = False
        db_session.flush()

        response = client.post(
            "/api/v1/auth/login",
            data={"username": admin_user.email, "password": "AdminPass123!"},
        )
        assert response.status_code == 403


class TestRefresh:
    def test_refresh_with_valid_token_returns_new_tokens(self, client):
        email = f"refresh-{uuid.uuid4().hex[:8]}@example.com"
        client.post(
            "/api/v1/auth/register",
            json={
                "email": email,
                "full_name": "Refresh User",
                "password": "SecurePass123",
                "role": "agent",
            },
        )
        login_response = client.post(
            "/api/v1/auth/login",
            data={"username": email, "password": "SecurePass123"},
        )
        refresh_token = login_response.json()["refresh_token"]

        response = client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_token})
        assert response.status_code == 200
        assert "access_token" in response.json()

    def test_refresh_with_invalid_token_returns_401(self, client):
        response = client.post("/api/v1/auth/refresh", json={"refresh_token": "not-a-real-token"})
        assert response.status_code == 401


class TestCurrentUser:
    def test_get_current_user_with_valid_token(self, client, agent_user, auth_headers):
        user, _agent = agent_user
        headers = auth_headers(user)
        response = client.get("/api/v1/auth/me", headers=headers)
        assert response.status_code == 200
        assert response.json()["email"] == user.email

    def test_get_current_user_without_token_returns_401(self, client):
        response = client.get("/api/v1/auth/me")
        assert response.status_code == 401
