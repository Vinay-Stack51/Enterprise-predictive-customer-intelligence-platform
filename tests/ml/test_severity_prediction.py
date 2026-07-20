"""
Test suite for the severity prediction ML pipeline (4-class tabular
classification).

No external network dependency, so these tests exercise the real
trained artifacts directly.
"""

import numpy as np
import pytest
import torch

from app.ml.severity_prediction.dataset import SeverityDataset
from app.ml.severity_prediction.model import SeverityMLP, build_model


@pytest.fixture
def sample_features() -> np.ndarray:
    rng = np.random.default_rng(13)
    return rng.normal(size=(8, 10)).astype(np.float32)


@pytest.fixture
def sample_labels() -> np.ndarray:
    return np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)


class TestSeverityDataset:
    def test_dataset_length(self, sample_features, sample_labels):
        dataset = SeverityDataset(sample_features, sample_labels)
        assert len(dataset) == 8

    def test_dataset_item_shapes(self, sample_features, sample_labels):
        dataset = SeverityDataset(sample_features, sample_labels)
        item = dataset[0]
        assert item["features"].shape == (10,)
        assert item["label"].item() == 0

    def test_dataset_label_dtype_is_long(self, sample_features, sample_labels):
        dataset = SeverityDataset(sample_features, sample_labels)
        item = dataset[3]
        assert item["label"].dtype == torch.long
        assert item["label"].item() == 3


class TestSeverityMLP:
    def test_forward_pass_produces_correct_logit_shape(self, sample_features):
        model = build_model(input_dim=10, num_labels=4, hidden_dims=[16, 8], dropout=0.2)
        model.eval()
        x = torch.tensor(sample_features)
        logits = model(x)
        assert logits.shape == (8, 4)

    def test_model_produces_finite_logits(self, sample_features):
        model = build_model(input_dim=10, num_labels=4, hidden_dims=[16, 8], dropout=0.2)
        model.eval()
        x = torch.tensor(sample_features)
        logits = model(x)
        assert torch.isfinite(logits).all()

    def test_model_is_trainable_single_step_reduces_loss(self, sample_features, sample_labels):
        model = build_model(input_dim=10, num_labels=4, hidden_dims=[16, 8], dropout=0.0)
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

        x = torch.tensor(sample_features)
        y = torch.tensor(sample_labels)

        model.train()
        losses = []
        for _ in range(20):
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0]

    def test_architecture_output_dim_matches_num_labels(self):
        model = SeverityMLP(input_dim=5, num_labels=4, hidden_dims=[32, 16], dropout=0.1)
        final_linear = [m for m in model.network if isinstance(m, torch.nn.Linear)][-1]
        assert final_linear.out_features == 4


class TestSeverityInferenceOnRealArtifacts:
    """Runs against the real trained checkpoint produced by `train.py` in this milestone."""

    def test_predict_returns_valid_probability_distribution(self):
        from app.ml.severity_prediction.infer import SeverityPredictionModel

        model = SeverityPredictionModel()
        result = model.predict(
            {
                "emotion_intensity": 0.5,
                "sentiment_score": 0.0,
                "previous_complaints_count": 1,
                "previous_escalations_count": 0,
                "keyword_urgency_score": 0.4,
                "complaint_category": "billing_dispute",
                "intent": "complaint",
                "account_tier": "premium",
            }
        )
        assert result["label"] in {"low", "medium", "high", "critical"}
        assert 0.0 <= result["confidence"] <= 1.0
        assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-3
        assert set(result["probabilities"].keys()) == {"low", "medium", "high", "critical"}

    def test_severe_case_predicts_higher_severity_than_mild_case(self):
        from app.ml.severity_prediction.infer import SeverityPredictionModel

        model = SeverityPredictionModel()
        severity_rank = {"low": 0, "medium": 1, "high": 2, "critical": 3}

        mild = model.predict(
            {
                "emotion_intensity": 0.05,
                "sentiment_score": 0.7,
                "previous_complaints_count": 0,
                "previous_escalations_count": 0,
                "keyword_urgency_score": 0.05,
                "complaint_category": "communication_failure",
                "intent": "general_inquiry",
                "account_tier": "enterprise",
            }
        )
        severe = model.predict(
            {
                "emotion_intensity": 0.95,
                "sentiment_score": -0.9,
                "previous_complaints_count": 5,
                "previous_escalations_count": 3,
                "keyword_urgency_score": 0.95,
                "complaint_category": "product_defect",
                "intent": "complaint",
                "account_tier": "standard",
            }
        )
        assert severity_rank[severe["label"]] > severity_rank[mild["label"]]
