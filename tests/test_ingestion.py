"""
Tests for src/ingestion/gcs_ingester.py
"""
import json
import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.ingestion.gcs_ingester import SensorLogIngester, SensorLogRecord
from src.utils.gcs_utils import GCSClient


# ── Fixtures ─────────────────────────────────────────────────────────────── #

def _make_valid_record(**overrides) -> dict:
    base = {
        "sensor_id": "sensor_001",
        "timestamp": "2025-01-15T10:30:00Z",
        "event_type": "proximity_alert",
        "x": 1.5,
        "y": -2.3,
        "z": 0.5,
        "velocity": 12.4,
        "confidence_raw": 0.88,
    }
    base.update(overrides)
    return base


@pytest.fixture
def mock_gcs_client():
    client = MagicMock(spec=GCSClient)
    client.upload_dataframe_parquet.return_value = "gs://test-bucket/bronze/test.parquet"
    return client


@pytest.fixture
def ingester(mock_gcs_client):
    return SensorLogIngester(gcs_client=mock_gcs_client, batch_size=100)


# ── Schema validation tests ───────────────────────────────────────────────── #

class TestSensorLogRecord:
    def test_valid_record(self):
        rec = SensorLogRecord(**_make_valid_record())
        assert rec.sensor_id == "sensor_001"
        assert rec.confidence_raw == 0.88

    def test_missing_required_field_raises(self):
        from pydantic import ValidationError
        data = _make_valid_record()
        del data["sensor_id"]
        with pytest.raises(ValidationError):
            SensorLogRecord(**data)

    def test_confidence_out_of_range_raises(self):
        from pydantic import ValidationError
        data = _make_valid_record(confidence_raw=1.5)
        with pytest.raises(ValidationError):
            SensorLogRecord(**data)

    def test_optional_fields_nullable(self):
        data = _make_valid_record()
        del data["z"]
        del data["velocity"]
        del data["confidence_raw"]
        rec = SensorLogRecord(**data)
        assert rec.z is None
        assert rec.velocity is None


# ── Ingester tests ────────────────────────────────────────────────────────── #

class TestSensorLogIngester:
    def test_ingest_from_records_all_valid(self, ingester, mock_gcs_client):
        records = [_make_valid_record(sensor_id=f"sensor_{i:03d}") for i in range(10)]
        summary = ingester.ingest_from_records(records)

        assert summary["total_raw"] == 10
        assert summary["valid"] == 10
        assert summary["invalid_skipped"] == 0
        assert len(summary["gcs_paths"]) >= 1

    def test_ingest_from_records_with_invalid(self, ingester, mock_gcs_client):
        records = [_make_valid_record() for _ in range(8)]
        records.append({"broken": "record"})          # missing required fields
        records.append({"sensor_id": "s", "timestamp": "bad"})  # malformed

        summary = ingester.ingest_from_records(records)
        assert summary["total_raw"] == 10
        assert summary["valid"] == 8
        assert summary["invalid_skipped"] == 2

    def test_batch_splitting(self, mock_gcs_client):
        ingester = SensorLogIngester(gcs_client=mock_gcs_client, batch_size=3)
        records = [_make_valid_record() for _ in range(7)]
        summary = ingester.ingest_from_records(records)

        # 7 records at batch_size=3 → 3 batches (3, 3, 1)
        assert mock_gcs_client.upload_dataframe_parquet.call_count == 3

    def test_ingest_from_file(self, ingester, mock_gcs_client, tmp_path):
        records = [_make_valid_record() for _ in range(5)]
        jsonl_file = tmp_path / "sensor_logs.jsonl"
        jsonl_file.write_text("\n".join(json.dumps(r) for r in records))

        summary = ingester.ingest_from_file(str(jsonl_file))
        assert summary["valid"] == 5
        assert summary["source_file"] == str(jsonl_file)

    def test_run_id_is_unique(self, mock_gcs_client):
        i1 = SensorLogIngester(gcs_client=mock_gcs_client)
        i2 = SensorLogIngester(gcs_client=mock_gcs_client)
        assert i1.run_id != i2.run_id

    def test_gcs_path_contains_date_and_run_id(self, mock_gcs_client):
        ingester = SensorLogIngester(gcs_client=mock_gcs_client)
        records = [_make_valid_record()]
        ingester.ingest_from_records(records)

        call_args = mock_gcs_client.upload_dataframe_parquet.call_args
        gcs_path = call_args[0][1]     # second positional arg to upload_dataframe_parquet

        assert ingester.date_partition in gcs_path
        assert ingester.run_id in gcs_path
        assert gcs_path.endswith(".parquet")
