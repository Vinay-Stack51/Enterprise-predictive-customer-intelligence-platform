"""
Test suite for the intent classification ML pipeline.

Follows the same offline-testing strategy as
`tests/ml/test_emotion_detection.py`: network-dependent HF downloads are
substituted with a tiny locally constructed BERT config/tokenizer so
these tests run fully offline and fast, while exercising the real
project code paths for dataset batching, model forward passes,
artifact persistence, and end-to-end inference.
"""

from unittest.mock import patch

import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from app.ml.common.artifact_store import ArtifactStore
from app.ml.intent_classification.dataset import IntentDataset

TINY_VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [f"tok{i}" for i in range(200)]


@pytest.fixture(scope="module")
def tiny_tokenizer(tmp_path_factory) -> BertTokenizer:
    vocab_dir = tmp_path_factory.mktemp("vocab")
    vocab_path = vocab_dir / "vocab.txt"
    vocab_path.write_text("\n".join(TINY_VOCAB))
    return BertTokenizer(vocab_file=str(vocab_path))


def _build_tiny_model(num_labels: int = 8) -> BertForSequenceClassification:
    config = BertConfig(
        vocab_size=len(TINY_VOCAB),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        num_labels=num_labels,
    )
    return BertForSequenceClassification(config)


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": [
                "why was i charged extra this month",
                "i want to cancel my subscription",
                "the app keeps freezing on startup",
                "can you tell me more about the premium plan",
            ],
            "label_id": [1, 2, 7, 5],
        }
    )


class TestIntentDataset:
    def test_dataset_length_matches_dataframe(self, sample_dataframe, tiny_tokenizer):
        dataset = IntentDataset(sample_dataframe, tiny_tokenizer, max_length=16)
        assert len(dataset) == len(sample_dataframe)

    def test_dataset_item_shapes(self, sample_dataframe, tiny_tokenizer):
        dataset = IntentDataset(sample_dataframe, tiny_tokenizer, max_length=16)
        item = dataset[0]
        assert item["input_ids"].shape == (16,)
        assert item["attention_mask"].shape == (16,)
        assert item["label"].item() == 1

    def test_dataset_labels_are_long_tensors(self, sample_dataframe, tiny_tokenizer):
        dataset = IntentDataset(sample_dataframe, tiny_tokenizer, max_length=16)
        item = dataset[2]
        assert item["label"].dtype == torch.long


class TestIntentModelForwardPass:
    def test_forward_pass_produces_correct_logit_shape(self, sample_dataframe, tiny_tokenizer):
        model = _build_tiny_model(num_labels=8)
        dataset = IntentDataset(sample_dataframe, tiny_tokenizer, max_length=16)
        batch = dataset[0]
        outputs = model(
            input_ids=batch["input_ids"].unsqueeze(0),
            attention_mask=batch["attention_mask"].unsqueeze(0),
        )
        assert outputs.logits.shape == (1, 8)

    def test_forward_pass_with_labels_produces_loss(self, sample_dataframe, tiny_tokenizer):
        model = _build_tiny_model(num_labels=8)
        dataset = IntentDataset(sample_dataframe, tiny_tokenizer, max_length=16)
        batch = dataset[0]
        outputs = model(
            input_ids=batch["input_ids"].unsqueeze(0),
            attention_mask=batch["attention_mask"].unsqueeze(0),
            labels=batch["label"].unsqueeze(0),
        )
        assert outputs.loss is not None
        assert outputs.loss.item() > 0


class TestIntentInferenceEndToEnd:
    def test_predict_returns_valid_probability_distribution(
        self, tmp_path, monkeypatch, tiny_tokenizer
    ):
        """
        Offline smoke test: saves a tiny model checkpoint + label encoder,
        then verifies `IntentClassificationModel.predict` (real project
        code) returns a well-formed, normalized prediction.
        """
        from app.ml.intent_classification import infer as infer_mod
        from sklearn.preprocessing import LabelEncoder

        monkeypatch.setattr(
            "app.ml.common.artifact_store.settings.ML_ARTIFACTS_DIR", tmp_path
        )

        labels = [
            "billing_inquiry", "technical_support", "cancellation_request",
            "refund_request", "account_access", "general_inquiry",
            "feature_request", "complaint",
        ]
        store = ArtifactStore("intent_classification")
        model = _build_tiny_model(num_labels=8)
        store.save_torch_state(model.state_dict())
        store.save_metadata(
            {
                "base_transformer": "distilbert-base-uncased",
                "num_labels": 8,
                "max_sequence_length": 16,
                "labels": labels,
            }
        )
        label_encoder = LabelEncoder()
        label_encoder.fit(labels)
        store.save_object(label_encoder, store.label_encoder_path)

        infer_model = infer_mod.IntentClassificationModel()
        with patch.object(infer_mod, "build_model", side_effect=lambda *_a, **_k: _build_tiny_model(8)), \
             patch("transformers.AutoTokenizer.from_pretrained", return_value=tiny_tokenizer):
            result = infer_model.predict("I want to cancel my subscription please")

        assert result["label"] in labels
        assert 0.0 <= result["confidence"] <= 1.0
        assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-3
        assert set(result["probabilities"].keys()) == set(labels)
