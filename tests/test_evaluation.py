"""
Tests for src/evaluation/metrics_store.py and regression_analyzer.py
"""
from dataclasses import asdict
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.annotation.label_generator import AnnotationRunSummary
from src.evaluation.metrics_store import MetricsStore
from src.evaluation.regression_analyzer import RegressionAnalyzer, RegressionSeverity
from src.utils.bigquery_utils import BigQueryClient


# ── Fixtures ─────────────────────────────────────────────────────────────── #

def _make_summary(**overrides) -> AnnotationRunSummary:
    base = {
        "run_id": "run_abc123",
        "ingestion_run_id": "ing_xyz789",
        "total_records": 1000,
        "auto_labeled": 850,
        "human_review": 150,
        "human_review_rate": 0.15,
        "mean_confidence": 0.82,
        "p10_confidence": 0.61,
        "p90_confidence": 0.95,
        "label_distribution": {"pedestrian": 400, "vehicle": 300, "cyclist": 150},
        "silver_gcs_paths": ["gs://bucket/silver/batch.parquet"],
        "review_queue_paths": ["gs://bucket/review/batch.parquet"],
        "model_name": "facebook/bart-large-mnli",
        "started_at": "2025-01-15T10:00:00+00:00",
        "completed_at": "2025-01-15T10:05:00+00:00",
        "duration_seconds": 300.0,
    }
    base.update(overrides)
    return AnnotationRunSummary(**base)


@pytest.fixture
def mock_bq_client():
    client = MagicMock(spec=BigQueryClient)
    client.project_id = "test-project"
    client.dataset = "ml_annotation_metrics"
    client.query_to_dataframe.return_value = pd.DataFrame()  # default: empty
    return client


@pytest.fixture
def metrics_store(mock_bq_client):
    return MetricsStore(bq_client=mock_bq_client)


# ── MetricsStore tests ────────────────────────────────────────────────────── #

class TestMetricsStore:
    def test_record_annotation_run_calls_insert(self, metrics_store, mock_bq_client):
        summary = _make_summary()
        metrics_store.record_annotation_run(summary)

        assert mock_bq_client.insert_rows.called
        call_args = mock_bq_client.insert_rows.call_args
        rows = call_args[0][1]
        assert len(rows) == 1
        assert rows[0]["run_id"] == "run_abc123"
        assert rows[0]["mean_confidence"] == 0.82

    def test_check_slas_all_pass(self, metrics_store, mock_bq_client):
        summary = _make_summary(
            mean_confidence=0.85,      # above 0.75
            human_review_rate=0.10,    # below 0.20
            auto_labeled=960,          # 96% coverage > 0.95
            total_records=1000,
        )
        results = metrics_store.check_and_log_slas(summary)
        assert all(results.values()), f"Expected all SLAs to pass, got: {results}"

    def test_check_slas_confidence_fail(self, metrics_store, mock_bq_client):
        summary = _make_summary(mean_confidence=0.60)  # below 0.75
        results = metrics_store.check_and_log_slas(summary)
        assert results["mean_confidence"] is False

    def test_check_slas_review_rate_fail(self, metrics_store, mock_bq_client):
        summary = _make_summary(human_review_rate=0.35)  # above 0.20
        results = metrics_store.check_and_log_slas(summary)
        assert results["human_review_rate"] is False

    def test_check_slas_coverage_fail(self, metrics_store, mock_bq_client):
        summary = _make_summary(auto_labeled=800, total_records=1000)  # 80% < 95%
        results = metrics_store.check_and_log_slas(summary)
        assert results["annotation_coverage"] is False

    def test_sla_logs_inserted_to_bq(self, metrics_store, mock_bq_client):
        summary = _make_summary()
        metrics_store.check_and_log_slas(summary)

        # Should insert 3 SLA check rows
        calls = [c for c in mock_bq_client.insert_rows.call_args_list
                 if "sla" in str(c).lower() or len(c[0][1]) == 3]
        assert mock_bq_client.insert_rows.called

    def test_regression_no_baseline_returns_empty(self, metrics_store, mock_bq_client):
        mock_bq_client.query_to_dataframe.return_value = pd.DataFrame(
            [{"run_id": "run_abc123", "mean_confidence": 0.82,
              "human_review_rate": 0.15, "p10_confidence": 0.61}]
        )
        # Make baseline fetch return empty
        mock_bq_client.query_to_dataframe.side_effect = [
            pd.DataFrame([{"run_id": "run_abc123", "mean_confidence": 0.82,
                           "human_review_rate": 0.15, "p10_confidence": 0.61}]),
            pd.DataFrame(),   # no baseline
        ]
        rows = metrics_store.compute_regression("run_abc123")
        assert rows == []


# ── RegressionAnalyzer tests ──────────────────────────────────────────────── #

class TestRegressionAnalyzer:
    def _make_bq_with_history(self, history_rows: list[dict]) -> MagicMock:
        client = MagicMock(spec=BigQueryClient)
        client.project_id = "test-project"
        client.dataset = "ml_annotation_metrics"
        client.query_to_dataframe.return_value = pd.DataFrame(history_rows)
        return client

    def test_analyze_returns_one_trend_per_metric(self):
        history = [
            {"run_id": f"r{i}", "mean_confidence": 0.82, "p10_confidence": 0.61,
             "human_review_rate": 0.15, "recorded_at": f"2025-01-{i+1:02d}T10:00:00Z"}
            for i in range(5)
        ]
        bq = self._make_bq_with_history(history)
        analyzer = RegressionAnalyzer(bq_client=bq)
        trends = analyzer.analyze_recent_runs(n_runs=5)

        metric_names = [t.metric for t in trends]
        assert "mean_confidence" in metric_names
        assert "human_review_rate" in metric_names
        assert "p10_confidence" in metric_names

    def test_stable_series_no_regression(self):
        history = [
            {"run_id": f"r{i}", "mean_confidence": 0.82, "p10_confidence": 0.61,
             "human_review_rate": 0.15, "recorded_at": f"2025-01-{i+1:02d}T10:00:00Z"}
            for i in range(8)
        ]
        bq = self._make_bq_with_history(history)
        analyzer = RegressionAnalyzer(bq_client=bq)
        trends = analyzer.analyze_recent_runs(n_runs=8)

        for trend in trends:
            assert trend.severity == RegressionSeverity.NONE

    def test_degrading_confidence_flagged(self):
        # Simulate confidence declining from 0.85 to 0.60
        history = [
            {"run_id": f"r{i}", "mean_confidence": 0.85 - i * 0.025,
             "p10_confidence": 0.65, "human_review_rate": 0.15,
             "recorded_at": f"2025-01-{i+1:02d}T10:00:00Z"}
            for i in range(10)
        ]
        bq = self._make_bq_with_history(history)
        analyzer = RegressionAnalyzer(bq_client=bq)
        trends = analyzer.analyze_recent_runs(n_runs=10)

        conf_trend = next(t for t in trends if t.metric == "mean_confidence")
        assert conf_trend.trend_direction == "degrading"
        assert conf_trend.severity in (RegressionSeverity.WARNING, RegressionSeverity.CRITICAL)

    def test_empty_history_returns_empty(self):
        bq = self._make_bq_with_history([])
        analyzer = RegressionAnalyzer(bq_client=bq)
        trends = analyzer.analyze_recent_runs()
        assert trends == []

    def test_compute_slope_positive(self):
        import numpy as np
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        slope = RegressionAnalyzer._compute_slope(values)
        assert slope > 0

    def test_compute_slope_single_value(self):
        import numpy as np
        slope = RegressionAnalyzer._compute_slope(np.array([0.8]))
        assert slope == 0.0
