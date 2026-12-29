"""
REST API client for the Streamlit enterprise frontend.

All data reads and mutations flow strictly through the FastAPI backend
over HTTP — the frontend never touches the database directly.
"""

from __future__ import annotations

import os
from typing import Any

import httpx


class APIError(Exception):
    """Structured error raised when the backend returns a non-2xx response."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class CXApiClient:
    """Thin HTTP client wrapping the Enterprise CX Intelligence FastAPI API."""

    def __init__(self, base_url: str | None = None, access_token: str | None = None) -> None:
        self.base_url = (base_url or os.environ.get("API_BASE_URL") or "http://localhost:8000/api/v1").rstrip("/")
        self.access_token = access_token

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.access_token:
            headers["Authorization"] = f"Bearer {self.access_token}"
        return headers

    def _handle_response(self, resp: httpx.Response) -> Any:
        if 200 <= resp.status_code < 300:
            if resp.status_code == 204 or not resp.content:
                return None
            return resp.json()
        detail = f"Request failed with status {resp.status_code}"
        try:
            payload = resp.json()
            if isinstance(payload, dict) and payload.get("detail"):
                detail = str(payload["detail"])
        except Exception:  # noqa: BLE001
            if resp.text:
                detail = resp.text[:250]
        raise APIError(detail, status_code=resp.status_code)

    def _request(self, method: str, path: str, timeout: float = 30.0, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        headers = self._headers()
        if "headers" in kwargs:
            headers.update(kwargs.pop("headers"))
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.request(method, url, headers=headers, **kwargs)
            return self._handle_response(resp)
        except httpx.ConnectError as exc:
            raise APIError(
                f"Cannot reach backend API at {self.base_url}. Ensure FastAPI is running."
            ) from exc
        except httpx.TimeoutException as exc:
            raise APIError("Backend API request timed out. Please retry.") from exc

    # --- Health ---
    def health(self) -> dict[str, Any]:
        root = self.base_url.rsplit("/api/v1", 1)[0]
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{root}/health")
            return self._handle_response(resp)
        except Exception as exc:  # noqa: BLE001
            return {"status": "unreachable", "error": str(exc)}

    # --- Auth ---
    def login(self, email: str, password: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/auth/login",
            data={"username": email, "password": password},
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )

    def register(self, email: str, password: str, full_name: str, role: str = "manager") -> dict[str, Any]:
        return self._request(
            "POST",
            "/auth/register",
            json={"email": email, "password": password, "full_name": full_name, "role": role},
        )

    def me(self) -> dict[str, Any]:
        return self._request("GET", "/auth/me")

    # --- Customers ---
    def list_customers(self, skip: int = 0, limit: int = 200) -> list[dict[str, Any]]:
        return self._request("GET", "/customers", params={"skip": skip, "limit": limit})

    def create_customer(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/customers", json=payload)

    def update_customer(self, customer_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("PATCH", f"/customers/{customer_id}", json=payload)

    def delete_customer(self, customer_id: str) -> None:
        return self._request("DELETE", f"/customers/{customer_id}")

    def get_customer_profile(self, customer_id: str) -> dict[str, Any]:
        return self._request("GET", f"/intelligence/customers/{customer_id}/profile")

    # --- Calls & Audio ---
    def create_call(self, customer_id: str, channel: str = "uploaded_audio") -> dict[str, Any]:
        return self._request("POST", "/calls", json={"customer_id": customer_id, "channel": channel})

    def transcribe_audio(self, call_id: str, filename: str, file_bytes: bytes, content_type: str = "audio/wav") -> dict[str, Any]:
        return self._request(
            "POST",
            f"/calls/{call_id}/transcribe",
            files={"audio_file": (filename, file_bytes, content_type)},
            timeout=120.0,
        )

    def process_call(self, call_id: str) -> dict[str, Any]:
        return self._request("POST", f"/calls/{call_id}/process", timeout=60.0)

    def analyze_conversation_text(
        self,
        customer_id: str,
        text: str,
        channel: str = "uploaded_audio",
        duration_seconds: int = 180,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/intelligence/conversations/analyze",
            json={
                "customer_id": customer_id,
                "text": text,
                "channel": channel,
                "duration_seconds": duration_seconds,
            },
            timeout=60.0,
        )

    def list_conversations(
        self,
        days: int | None = None,
        customer_id: str | None = None,
        sentiment: str | None = None,
        intent: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if days:
            params["days"] = days
        if customer_id:
            params["customer_id"] = customer_id
        if sentiment and sentiment != "All":
            params["sentiment"] = sentiment
        if intent and intent != "All":
            params["intent"] = intent
        return self._request("GET", "/intelligence/conversations", params=params)

    # --- Intelligence & Analytics ---
    def get_dashboard(
        self,
        days: int = 60,
        customer_id: str | None = None,
        sentiment: str | None = None,
        risk_level: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"days": days}
        if customer_id:
            params["customer_id"] = customer_id
        if sentiment and sentiment != "All":
            params["sentiment"] = sentiment
        if risk_level and risk_level != "All":
            params["risk_level"] = risk_level
        return self._request("GET", "/intelligence/dashboard", params=params)

    def get_segmentation(self) -> dict[str, Any]:
        return self._request("GET", "/intelligence/segmentation")

    def get_churn(self, risk_level: str | None = None, limit: int = 200) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if risk_level and risk_level != "All":
            params["risk_level"] = risk_level
        return self._request("GET", "/intelligence/churn", params=params)

    def get_insights(self, days: int = 60) -> dict[str, Any]:
        return self._request("GET", "/intelligence/insights", params={"days": days})

    def get_complaint_forecast(self, forecast_days: int = 7) -> list[dict[str, Any]]:
        return self._request("GET", "/dashboard/manager/complaint-forecast", params={"forecast_days": forecast_days})

    def get_complaint_trend(self, days: int = 30) -> list[dict[str, Any]]:
        return self._request("GET", "/dashboard/manager/complaint-trend", params={"days": days})

    def get_system_status(self) -> dict[str, Any]:
        return self._request("GET", "/intelligence/system-status")

    # --- Demo Data ---
    def load_demo_data(self) -> dict[str, Any]:
        return self._request("POST", "/intelligence/demo/load", timeout=180.0)

    def clear_demo_data(self) -> dict[str, Any]:
        return self._request("DELETE", "/intelligence/demo/clear", timeout=60.0)

    # --- Product Analytics (separate module) ---
    def track_event(
        self,
        event_name: str,
        feature_name: str = "general",
        workflow_name: str | None = None,
        session_key: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Fire-and-forget safe product event tracking helper."""
        try:
            return self._request(
                "POST",
                "/product-analytics/events",
                json={
                    "event_name": event_name,
                    "feature_name": feature_name,
                    "workflow_name": workflow_name,
                    "session_key": session_key,
                    "event_metadata": metadata,
                },
                timeout=5.0,
            )
        except Exception:  # noqa: BLE001
            return None

    def start_pa_session(self, entry_page: str = "Overview Dashboard") -> dict[str, Any] | None:
        try:
            return self._request(
                "POST",
                "/product-analytics/sessions/start",
                json={"entry_page": entry_page, "device_type": "desktop"},
                timeout=5.0,
            )
        except Exception:  # noqa: BLE001
            return None

    def end_pa_session(self, session_key: str, status: str = "completed") -> None:
        try:
            self._request(
                "POST",
                f"/product-analytics/sessions/{session_key}/end",
                json={"status": status},
                timeout=5.0,
            )
        except Exception:  # noqa: BLE001
            return None

    def submit_pa_feedback(
        self,
        rating: int,
        category: str,
        feature_name: str | None = None,
        comment: str | None = None,
        session_key: str | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/product-analytics/feedback",
            json={
                "rating": rating,
                "category": category,
                "feature_name": feature_name,
                "comment": comment,
                "session_key": session_key,
            },
        )

    def get_pa_overview(self, days: int = 30, feature: str | None = None, include_sample: bool = True) -> dict[str, Any]:
        params: dict[str, Any] = {"days": days, "include_sample": include_sample}
        if feature and feature != "All":
            params["feature"] = feature
        return self._request("GET", "/product-analytics/overview", params=params)

    def get_pa_retention(self, days: int = 60, include_sample: bool = True) -> dict[str, Any]:
        return self._request("GET", "/product-analytics/retention", params={"days": days, "include_sample": include_sample})

    def get_pa_features(self, days: int = 30, include_sample: bool = True) -> dict[str, Any]:
        return self._request("GET", "/product-analytics/features", params={"days": days, "include_sample": include_sample})

    def get_pa_funnel(self, funnel_type: str = "registration", days: int = 60, include_sample: bool = True) -> dict[str, Any]:
        return self._request(
            "GET",
            "/product-analytics/funnels",
            params={"funnel_type": funnel_type, "days": days, "include_sample": include_sample},
        )

    def run_pa_custom_funnel(self, name: str, steps: list[str], days: int = 60, include_sample: bool = True) -> dict[str, Any]:
        return self._request(
            "POST",
            "/product-analytics/funnels/custom",
            json={"name": name, "steps": steps, "days": days, "include_sample": include_sample},
        )

    def get_pa_sessions(self, days: int = 30, include_sample: bool = True) -> dict[str, Any]:
        return self._request("GET", "/product-analytics/sessions", params={"days": days, "include_sample": include_sample})

    def get_pa_feedback(self, days: int = 60, feature: str | None = None, include_sample: bool = True) -> dict[str, Any]:
        params: dict[str, Any] = {"days": days, "include_sample": include_sample}
        if feature and feature != "All":
            params["feature"] = feature
        return self._request("GET", "/product-analytics/feedback", params=params)

    def get_pa_insights(self, days: int = 30, include_sample: bool = True) -> dict[str, Any]:
        return self._request("GET", "/product-analytics/insights", params={"days": days, "include_sample": include_sample})

    def get_pa_events(self, days: int = 30, include_sample: bool = True, limit: int = 200) -> list[dict[str, Any]]:
        return self._request("GET", "/product-analytics/events", params={"days": days, "include_sample": include_sample, "limit": limit})

    def load_pa_demo_data(self) -> dict[str, Any]:
        return self._request("POST", "/product-analytics/demo/load", timeout=120.0)

    def clear_pa_demo_data(self) -> dict[str, Any]:
        return self._request("DELETE", "/product-analytics/demo/clear", timeout=60.0)
