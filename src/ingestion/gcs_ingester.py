"""
GCS Ingestion Layer
───────────────────
Reads raw sensor log files (JSON Lines) from a local source or upstream system,
validates them against the schema, tags them with run metadata, and lands them
as Parquet files in the GCS bronze/ prefix.

Flow:
  raw sensor logs (.jsonl)
        │
  schema validation (pydantic)
        │
  metadata enrichment (run_id, ingestion_ts, sensor_id)
        │
  Parquet serialisation
        │
  GCS  bronze/sensor_logs/{date}/{run_id}/batch_{n}.parquet
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd
from loguru import logger
from pydantic import BaseModel, ValidationError, field_validator

from src.utils.gcs_utils import GCSClient


# ── Pydantic schema for a single sensor log record ───────────────────────── #

class SensorLogRecord(BaseModel):
    """Expected shape of one sensor log event."""
    sensor_id: str
    timestamp: str                      # ISO-8601
    event_type: str
    x: float
    y: float
    z: float | None = None
    velocity: float | None = None
    confidence_raw: float | None = None
    metadata: dict | None = None

    @field_validator("confidence_raw")
    @classmethod
    def clamp_confidence(cls, v: float | None) -> float | None:
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError(f"confidence_raw must be in [0, 1], got {v}")
        return v


# ── Ingester class ────────────────────────────────────────────────────────── #

class SensorLogIngester:
    """
    Reads raw sensor logs, validates, enriches, and lands them in GCS bronze/.
    """

    def __init__(
        self,
        gcs_client: GCSClient,
        raw_prefix: str = "bronze/sensor_logs/",
        batch_size: int = 1000,
    ):
        self.gcs = gcs_client
        self.raw_prefix = raw_prefix
        self.batch_size = batch_size
        self.run_id = str(uuid.uuid4())[:8]
        self.ingestion_ts = datetime.now(timezone.utc).isoformat()
        self.date_partition = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # ------------------------------------------------------------------ #

    def ingest_from_file(self, source_path: str | Path) -> dict:
        """
        Ingest a .jsonl file into GCS.
        Returns a summary dict with counts and GCS paths written.
        """
        source_path = Path(source_path)
        logger.info(f"Ingesting {source_path.name}  run_id={self.run_id}")

        raw_lines = source_path.read_text(encoding="utf-8").strip().splitlines()
        total = len(raw_lines)
        logger.info(f"Read {total:,} raw lines")

        valid_records, invalid_count = self._validate_records(raw_lines)
        gcs_paths = self._upload_in_batches(valid_records)

        summary = {
            "run_id": self.run_id,
            "source_file": str(source_path),
            "total_raw": total,
            "valid": len(valid_records),
            "invalid_skipped": invalid_count,
            "gcs_paths": gcs_paths,
            "ingestion_ts": self.ingestion_ts,
        }
        logger.info(f"Ingestion complete: {summary}")
        return summary

    def ingest_from_records(self, records: list[dict]) -> dict:
        """Ingest an in-memory list of sensor log dicts."""
        total = len(records)
        raw_lines = [json.dumps(r) for r in records]
        valid_records, invalid_count = self._validate_records(raw_lines)
        gcs_paths = self._upload_in_batches(valid_records)
        return {
            "run_id": self.run_id,
            "total_raw": total,
            "valid": len(valid_records),
            "invalid_skipped": invalid_count,
            "gcs_paths": gcs_paths,
            "ingestion_ts": self.ingestion_ts,
        }

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _validate_records(self, raw_lines: list[str]) -> tuple[list[dict], int]:
        """Parse and validate each line; return (valid_enriched, invalid_count)."""
        valid, invalid = [], 0
        for line in raw_lines:
            try:
                obj = json.loads(line)
                record = SensorLogRecord(**obj)
                enriched = record.model_dump()
                enriched["run_id"] = self.run_id
                enriched["ingestion_ts"] = self.ingestion_ts
                valid.append(enriched)
            except (json.JSONDecodeError, ValidationError) as exc:
                logger.warning(f"Skipping invalid record: {exc}")
                invalid += 1
        logger.info(f"Validation: {len(valid):,} valid / {invalid:,} invalid")
        return valid, invalid

    def _upload_in_batches(self, records: list[dict]) -> list[str]:
        """Split records into batches and upload each as Parquet to GCS."""
        gcs_paths = []
        for batch_num, i in enumerate(range(0, len(records), self.batch_size)):
            batch = records[i : i + self.batch_size]
            df = pd.DataFrame(batch)

            gcs_path = (
                f"{self.raw_prefix}"
                f"{self.date_partition}/"
                f"{self.run_id}/"
                f"batch_{batch_num:04d}.parquet"
            )
            uri = self.gcs.upload_dataframe_parquet(df, gcs_path)
            gcs_paths.append(uri)
            logger.info(f"Batch {batch_num}: uploaded {len(batch):,} records → {uri}")

        return gcs_paths


# ── CLI entry point ───────────────────────────────────────────────────────── #

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest sensor logs to GCS")
    parser.add_argument("--source", required=True, help="Path to .jsonl sensor log file")
    parser.add_argument("--bucket", default=os.environ.get("GCS_BUCKET_NAME"))
    parser.add_argument("--project", default=os.environ.get("GCP_PROJECT_ID"))
    args = parser.parse_args()

    gcs = GCSClient(bucket_name=args.bucket, project_id=args.project)
    ingester = SensorLogIngester(gcs_client=gcs)
    summary = ingester.ingest_from_file(args.source)
    print(json.dumps(summary, indent=2))
