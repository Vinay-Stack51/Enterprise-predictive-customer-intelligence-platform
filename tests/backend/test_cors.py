"""
Tests for CORS configuration, preflight responses, and error-response headers.
"""

from app.core.config import Settings

RENDER_FRONTEND_ORIGIN = "https://enterprise-predictive-customer-frontend.onrender.com"
LOCAL_FRONTEND_ORIGIN = "http://localhost:5173"
DISALLOWED_ORIGIN = "https://untrusted.example.com"


class TestCorsPreflight:
    def test_preflight_allows_render_frontend_origin(self, client):
        response = client.options(
            "/api/v1/auth/login",
            headers={
                "Origin": RENDER_FRONTEND_ORIGIN,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert response.status_code == 200
        assert response.headers.get("access-control-allow-origin") == RENDER_FRONTEND_ORIGIN
        assert response.headers.get("access-control-allow-credentials") == "true"

    def test_preflight_allows_localhost_frontend_origin(self, client):
        response = client.options(
            "/api/v1/auth/login",
            headers={
                "Origin": LOCAL_FRONTEND_ORIGIN,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert response.status_code == 200
        assert response.headers.get("access-control-allow-origin") == LOCAL_FRONTEND_ORIGIN

    def test_preflight_allows_authorization_header_for_me(self, client):
        response = client.options(
            "/api/v1/auth/me",
            headers={
                "Origin": RENDER_FRONTEND_ORIGIN,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "authorization",
            },
        )
        assert response.status_code == 200
        assert response.headers.get("access-control-allow-origin") == RENDER_FRONTEND_ORIGIN

    def test_preflight_rejects_disallowed_origin(self, client):
        response = client.options(
            "/api/v1/auth/login",
            headers={
                "Origin": DISALLOWED_ORIGIN,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert response.status_code == 400
        assert response.headers.get("access-control-allow-origin") is None

    def test_cors_header_present_on_401_login_response(self, client):
        response = client.post(
            "/api/v1/auth/login",
            headers={"Origin": RENDER_FRONTEND_ORIGIN},
            data={"username": "nobody@example.com", "password": "wrongpassword"},
        )
        assert response.status_code == 401
        assert response.headers.get("access-control-allow-origin") == RENDER_FRONTEND_ORIGIN
        assert response.headers.get("access-control-allow-credentials") == "true"


class TestCorsConfigParsing:
    def test_parse_cors_origins_from_json_string(self):
        parsed = Settings.parse_cors_origins(
            '["https://a.example.com/", " http://localhost:5173 "]'
        )
        assert parsed == ["https://a.example.com", "http://localhost:5173"]

    def test_parse_cors_origins_from_csv_string(self):
        parsed = Settings.parse_cors_origins(
            "https://a.example.com/, https://b.example.com"
        )
        assert parsed == ["https://a.example.com", "https://b.example.com"]

    def test_parse_cors_origins_from_list(self):
        parsed = Settings.parse_cors_origins(["https://a.example.com/", ""])
        assert parsed == ["https://a.example.com"]
