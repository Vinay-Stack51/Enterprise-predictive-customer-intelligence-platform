"""
Tests for prediction read endpoints. Predictions are inserted directly
via the DB session (not through the ML pipeline, which is covered
separately in `test_pipeline_service.py`) to keep these tests focused
purely on the read-endpoint contract.
"""

import uuid

from app.core.constants import CallChannel, CallStatus, PredictionType
from app.models.call import Call
from app.models.prediction import Prediction


def _create_call(db_session, customer_id):
    call = Call(
        customer_id=customer_id,
        channel=CallChannel.PHONE,
        status=CallStatus.IN_PROGRESS,
    )
    db_session.add(call)
    db_session.flush()
    return call


class TestListPredictionsForCall:
    def test_list_predictions_returns_all_types_for_call(
        self, client, agent_user, auth_headers, sample_customer, db_session
    ):
        user, _agent = agent_user
        call = _create_call(db_session, sample_customer.id)

        db_session.add(
            Prediction(
                call_id=call.id,
                prediction_type=PredictionType.EMOTION,
                payload={"label": "frustration", "confidence": 0.8, "probabilities": {}},
                confidence=0.8,
            )
        )
        db_session.add(
            Prediction(
                call_id=call.id,
                prediction_type=PredictionType.INTENT,
                payload={"label": "billing_inquiry", "confidence": 0.9, "probabilities": {}},
                confidence=0.9,
            )
        )
        db_session.flush()

        response = client.get(f"/api/v1/predictions/by-call/{call.id}", headers=auth_headers(user))
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        types = {p["prediction_type"] for p in data}
        assert types == {"emotion", "intent"}

    def test_list_predictions_returns_empty_for_call_with_none(
        self, client, agent_user, auth_headers, sample_customer, db_session
    ):
        user, _agent = agent_user
        call = _create_call(db_session, sample_customer.id)

        response = client.get(f"/api/v1/predictions/by-call/{call.id}", headers=auth_headers(user))
        assert response.status_code == 200
        assert response.json() == []

    def test_list_predictions_requires_auth(self, client):
        response = client.get(f"/api/v1/predictions/by-call/{uuid.uuid4()}")
        assert response.status_code == 401


class TestGetPredictionForCallAndType:
    def test_get_specific_prediction_type_returns_latest(
        self, client, agent_user, auth_headers, sample_customer, db_session
    ):
        user, _agent = agent_user
        call = _create_call(db_session, sample_customer.id)

        db_session.add(
            Prediction(
                call_id=call.id,
                prediction_type=PredictionType.EMOTION,
                payload={"label": "anger", "confidence": 0.6, "probabilities": {}},
                confidence=0.6,
            )
        )
        db_session.flush()
        db_session.add(
            Prediction(
                call_id=call.id,
                prediction_type=PredictionType.EMOTION,
                payload={"label": "frustration", "confidence": 0.95, "probabilities": {}},
                confidence=0.95,
            )
        )
        db_session.flush()

        response = client.get(
            f"/api/v1/predictions/by-call/{call.id}/emotion", headers=auth_headers(user)
        )
        assert response.status_code == 200
        assert response.json()["payload"]["label"] == "frustration"

    def test_get_prediction_type_with_no_data_returns_null(
        self, client, agent_user, auth_headers, sample_customer, db_session
    ):
        user, _agent = agent_user
        call = _create_call(db_session, sample_customer.id)

        response = client.get(
            f"/api/v1/predictions/by-call/{call.id}/churn", headers=auth_headers(user)
        )
        assert response.status_code == 200
        assert response.json() is None


class TestListPredictionsByType:
    def test_list_by_type_returns_predictions_across_calls(
        self, client, agent_user, auth_headers, sample_customer, db_session
    ):
        user, _agent = agent_user
        call1 = _create_call(db_session, sample_customer.id)
        call2 = _create_call(db_session, sample_customer.id)

        for call in (call1, call2):
            db_session.add(
                Prediction(
                    call_id=call.id,
                    prediction_type=PredictionType.SATISFACTION,
                    payload={"predicted_score": 4.2},
                    confidence=None,
                )
            )
        db_session.flush()

        response = client.get(
            "/api/v1/predictions/by-type/satisfaction", headers=auth_headers(user)
        )
        assert response.status_code == 200
        data = response.json()
        call_ids = {p["call_id"] for p in data}
        assert str(call1.id) in call_ids
        assert str(call2.id) in call_ids
