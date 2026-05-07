"""
Tests for src/annotation/sota_labeler.py and label_generator.py
"""
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.annotation.sota_labeler import LabelResult, SOTALabeler, _MockClassifier
from src.annotation.label_generator import LabelGenerator
from src.utils.gcs_utils import GCSClient


# ── Fixtures ─────────────────────────────────────────────────────────────── #

CANDIDATE_LABELS = ["pedestrian", "vehicle", "cyclist", "unclear"]


def _make_record(sensor_id: str = "sensor_001", event_type: str = "proximity_alert") -> dict:
    return {
        "sensor_id": sensor_id,
        "timestamp": "2025-01-15T10:30:00Z",
        "event_type": event_type,
        "x": 5.0,
        "y": -3.0,
        "z": 1.2,
        "velocity": 8.5,
        "confidence_raw": 0.82,
        "run_id": "abc12345",
        "ingestion_ts": "2025-01-15T10:30:00Z",
    }


@pytest.fixture
def labeler():
    """Labeler backed by deterministic MockClassifier (no GPU/transformers needed)."""
    return SOTALabeler(
        model_name="mock",
        candidate_labels=CANDIDATE_LABELS,
        confidence_threshold=0.5,
    )


@pytest.fixture
def mock_gcs_client():
    client = MagicMock(spec=GCSClient)
    client.list_blobs.return_value = ["bronze/sensor_logs/2025-01-15/abc123/batch_0000.parquet"]
    client.download_dataframe_parquet.return_value = __import__("pandas").DataFrame(
        [_make_record(f"sensor_{i:03d}") for i in range(5)]
    )
    client.upload_dataframe_parquet.return_value = "gs://bucket/silver/labeled/batch.parquet"
    return client


# ── SOTALabeler unit tests ────────────────────────────────────────────────── #

class TestSOTALabeler:
    def test_label_record_returns_label_result(self, labeler):
        record = _make_record()
        result = labeler.label_record(record)

        assert isinstance(result, LabelResult)
        assert result.predicted_label in CANDIDATE_LABELS
        assert 0.0 <= result.confidence <= 1.0
        assert isinstance(result.requires_human_review, bool)
        assert result.latency_ms >= 0

    def test_label_batch_returns_correct_count(self, labeler):
        records = [_make_record(f"sensor_{i:03d}") for i in range(20)]
        results = labeler.label_batch(records)
        assert len(results) == 20

    def test_requires_human_review_below_threshold(self):
        """Records with top_score < threshold should be flagged for review."""
        # Use a high threshold so mock records trigger review
        labeler = SOTALabeler(
            model_name="mock",
            candidate_labels=CANDIDATE_LABELS,
            confidence_threshold=0.99,     # nearly impossible to pass
        )
        records = [_make_record() for _ in range(10)]
        results = labeler.label_batch(records)
        # With threshold=0.99 and 4 labels, most should require review
        assert any(r.requires_human_review for r in results)

    def test_summary_stats_correctness(self, labeler):
        records = [_make_record(f"sensor_{i:03d}") for i in range(50)]
        results = labeler.label_batch(records)
        stats = labeler.summary_stats(results)

        assert stats["total"] == 50
        assert stats["auto_labeled"] + stats["requires_human_review"] == 50
        assert 0.0 <= stats["human_review_rate"] <= 1.0
        assert 0.0 <= stats["mean_confidence"] <= 1.0
        assert stats["p10_confidence"] <= stats["mean_confidence"]
        assert stats["mean_confidence"] <= stats["p90_confidence"]

    def test_record_to_text_includes_key_fields(self, labeler):
        record = _make_record(sensor_id="sensor_042", event_type="lane_crossing")
        text = SOTALabeler._record_to_text(record)
        assert "sensor_042" in text
        assert "lane_crossing" in text
        assert "5.00" in text or "5.0" in text   # x coordinate

    def test_empty_batch_returns_empty_list(self, labeler):
        assert labeler.label_batch([]) == []

    def test_summary_stats_empty_returns_empty(self, labeler):
        assert labeler.summary_stats([]) == {}


# ── MockClassifier tests ──────────────────────────────────────────────────── #

class TestMockClassifier:
    def test_single_text_output_format(self):
        clf = _MockClassifier(CANDIDATE_LABELS)
        result = clf("Sensor 001 detected proximity_alert at (5.0, -3.0).", CANDIDATE_LABELS)
        assert "labels" in result
        assert "scores" in result
        assert len(result["labels"]) == len(CANDIDATE_LABELS)
        assert abs(sum(result["scores"]) - 1.0) < 1e-5   # scores sum to ~1

    def test_batch_text_output_format(self):
        clf = _MockClassifier(CANDIDATE_LABELS)
        texts = ["text a", "text b", "text c"]
        results = clf(texts, CANDIDATE_LABELS)
        assert len(results) == 3

    def test_deterministic_for_same_input(self):
        clf = _MockClassifier(CANDIDATE_LABELS)
        text = "Sensor 001 proximity_alert."
        r1 = clf(text, CANDIDATE_LABELS)
        r2 = clf(text, CANDIDATE_LABELS)
        assert r1["labels"] == r2["labels"]
        assert r1["scores"] == r2["scores"]


# ── LabelGenerator integration tests ─────────────────────────────────────── #

class TestLabelGenerator:
    def test_run_produces_summary(self, labeler, mock_gcs_client):
        generator = LabelGenerator(gcs_client=mock_gcs_client, labeler=labeler)
        summary = generator.run(ingestion_run_id="abc123", date_partition="2025-01-15")

        assert summary.total_records == 5
        assert summary.auto_labeled + summary.human_review == summary.total_records
        assert 0.0 <= summary.human_review_rate <= 1.0
        assert summary.ingestion_run_id == "abc123"

    def test_run_uploads_silver_parquet(self, labeler, mock_gcs_client):
        generator = LabelGenerator(gcs_client=mock_gcs_client, labeler=labeler)
        generator.run(ingestion_run_id="abc123", date_partition="2025-01-15")

        # At least one upload should happen (auto-labeled records → silver/)
        assert mock_gcs_client.upload_dataframe_parquet.called

    def test_split_results_correctness(self):
        records = [_make_record(f"sensor_{i:03d}") for i in range(4)]
        results = [
            LabelResult("sensor_000", "pedestrian", 0.90, {}, False, "mock", 5.0),
            LabelResult("sensor_001", "vehicle", 0.45, {}, True, "mock", 5.0),  # → review
            LabelResult("sensor_002", "cyclist", 0.80, {}, False, "mock", 5.0),
            LabelResult("sensor_003", "unclear", 0.30, {}, True, "mock", 5.0),  # → review
        ]
        auto_df, review_df = LabelGenerator._split_results(records, results)
        assert len(auto_df) == 2
        assert len(review_df) == 2
        assert "predicted_label" in auto_df.columns
        assert "label_confidence" in auto_df.columns
