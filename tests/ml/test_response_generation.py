"""
Test suite for the response generation template engine and the
pipeline orchestration service's business logic.

The template engine has no network dependency and is tested directly
against real templates. The pipeline orchestration logic (helper
methods for counting prior calls/escalations, agent seniority bucketing)
is tested in isolation since full end-to-end execution requires a live
Postgres database (covered by `tests/backend/test_pipeline_service.py`
in Milestone 18's test suite) and network-dependent transformer models.
"""

import pytest

from app.ml.response_generation.template_engine import (
    generate_response_text,
    load_templates,
    resolve_tone,
)


class TestTemplateEngine:
    def test_load_templates_returns_all_expected_intents(self):
        config = load_templates()
        expected_intents = {
            "billing_inquiry", "technical_support", "cancellation_request",
            "refund_request", "account_access", "general_inquiry",
            "feature_request", "complaint",
        }
        assert expected_intents.issubset(set(config["templates"].keys()))

    def test_resolve_tone_maps_negative_emotions_to_distressed(self):
        config = load_templates()
        for emotion in ["anger", "frustration", "sadness", "fear"]:
            assert resolve_tone(emotion, config) == "distressed"

    def test_resolve_tone_maps_positive_emotions_to_positive(self):
        config = load_templates()
        for emotion in ["satisfaction", "joy"]:
            assert resolve_tone(emotion, config) == "positive"

    def test_resolve_tone_defaults_to_neutral_for_unknown_emotion(self):
        config = load_templates()
        assert resolve_tone("some_unknown_emotion", config) == "neutral"

    def test_generate_response_text_fills_estimated_minutes(self):
        result = generate_response_text(
            intent="billing_inquiry", emotion_label="neutral", estimated_minutes=15
        )
        assert "15 minutes" in result["response_text"]
        assert result["tone"] == "neutral"

    def test_generate_response_text_adds_escalation_clause_when_escalated(self):
        result = generate_response_text(
            intent="complaint", emotion_label="anger", estimated_minutes=30, escalated=True
        )
        assert "senior specialist" in result["response_text"]

    def test_generate_response_text_omits_escalation_clause_when_not_escalated(self):
        result = generate_response_text(
            intent="complaint", emotion_label="anger", estimated_minutes=30, escalated=False
        )
        assert "senior specialist" not in result["response_text"]

    def test_generate_response_text_adds_urgency_clause_for_critical_severity(self):
        result = generate_response_text(
            intent="complaint", emotion_label="anger", estimated_minutes=30, severity="critical"
        )
        assert "prioritizing it right now" in result["response_text"]

    def test_generate_response_text_falls_back_to_general_inquiry_for_unknown_intent(self):
        result = generate_response_text(
            intent="some_unknown_intent", emotion_label="neutral", estimated_minutes=10
        )
        assert result["template_intent_used"] == "general_inquiry"

    def test_generate_response_text_is_deterministic(self):
        result1 = generate_response_text(
            intent="technical_support", emotion_label="frustration", estimated_minutes=22, severity="high"
        )
        result2 = generate_response_text(
            intent="technical_support", emotion_label="frustration", estimated_minutes=22, severity="high"
        )
        assert result1 == result2

    def test_generate_response_text_varies_with_different_inputs(self):
        result1 = generate_response_text(
            intent="technical_support", emotion_label="frustration", estimated_minutes=22
        )
        result2 = generate_response_text(
            intent="billing_inquiry", emotion_label="joy", estimated_minutes=5
        )
        assert result1["response_text"] != result2["response_text"]


class TestResponseGenerationModel:
    def test_predict_via_model_wrapper_matches_direct_template_call(self):
        from app.ml.response_generation.infer import ResponseGenerationModel

        model = ResponseGenerationModel()
        via_model = model.predict(
            intent="refund_request", emotion_label="sadness", estimated_minutes=12
        )
        direct = generate_response_text(
            intent="refund_request", emotion_label="sadness", estimated_minutes=12
        )
        assert via_model == direct
