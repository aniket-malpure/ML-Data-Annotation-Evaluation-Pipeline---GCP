"""
Annotation Orchestrator
───────────────────────
Coordinates the full annotation workflow:
  1. Read raw Parquet batches from GCS bronze/
  2. Run SOTA auto-labeler on each record
  3. Split output → silver/ (auto-labeled) and review_queue/ (human review)
  4. Return structured annotation run summary for metrics ingestion
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from loguru import logger

from src.annotation.sota_labeler import LabelResult, SOTALabeler
from src.utils.gcs_utils import GCSClient


@dataclass
class AnnotationRunSummary:
    run_id: str
    ingestion_run_id: str
    total_records: int
    auto_labeled: int
    human_review: int
    human_review_rate: float
    mean_confidence: float
    p10_confidence: float
    p90_confidence: float
    label_distribution: dict
    silver_gcs_paths: list[str]
    review_queue_paths: list[str]
    model_name: str
    started_at: str
    completed_at: str
    duration_seconds: float


class LabelGenerator:
    """
    Orchestrates ingestion-run → annotation → GCS silver write workflow.
    """

    def __init__(
        self,
        gcs_client: GCSClient,
        labeler: SOTALabeler,
        raw_prefix: str = "bronze/sensor_logs/",
        silver_prefix: str = "silver/labeled/",
        review_prefix: str = "review_queue/",
    ):
        self.gcs = gcs_client
        self.labeler = labeler
        self.raw_prefix = raw_prefix
        self.silver_prefix = silver_prefix
        self.review_prefix = review_prefix
        self.run_id = str(uuid.uuid4())[:8]
        logger.info(f"LabelGenerator initialised  annotation_run_id={self.run_id}")

    # ------------------------------------------------------------------ #

    def run(self, ingestion_run_id: str, date_partition: str | None = None) -> AnnotationRunSummary:
        """
        Full annotation pass over all Parquet batches from a specific ingestion run.

        Args:
            ingestion_run_id: The run_id from the ingestion step (used to locate blobs).
            date_partition:   YYYY-MM-DD partition (defaults to today).
        """
        started_at = datetime.now(timezone.utc).isoformat()
        date_partition = date_partition or datetime.now(timezone.utc).strftime("%Y-%m-%d")

        blob_prefix = f"{self.raw_prefix}{date_partition}/{ingestion_run_id}/"
        raw_blobs = self.gcs.list_blobs(prefix=blob_prefix, suffix=".parquet")

        if not raw_blobs:
            raise FileNotFoundError(f"No Parquet blobs found under gs://.../  {blob_prefix}")

        logger.info(f"Found {len(raw_blobs)} raw Parquet blobs for run {ingestion_run_id}")

        all_results: list[LabelResult] = []
        silver_paths: list[str] = []
        review_paths: list[str] = []

        for blob_path in raw_blobs:
            df = self.gcs.download_dataframe_parquet(blob_path)
            records = df.to_dict(orient="records")
            logger.info(f"Annotating {len(records):,} records from {blob_path}")

            batch_results = self.labeler.label_batch(records)
            all_results.extend(batch_results)

            # Split auto-labeled vs review
            auto_df, review_df = self._split_results(records, batch_results)

            batch_id = blob_path.rsplit("/", 1)[-1].replace(".parquet", "")

            if not auto_df.empty:
                silver_path = (
                    f"{self.silver_prefix}"
                    f"{date_partition}/{self.run_id}/{batch_id}_labeled.parquet"
                )
                uri = self.gcs.upload_dataframe_parquet(auto_df, silver_path)
                silver_paths.append(uri)

            if not review_df.empty:
                review_path = (
                    f"{self.review_prefix}"
                    f"{date_partition}/{self.run_id}/{batch_id}_review.parquet"
                )
                uri = self.gcs.upload_dataframe_parquet(review_df, review_path)
                review_paths.append(uri)

        stats = self.labeler.summary_stats(all_results)
        completed_at = datetime.now(timezone.utc).isoformat()

        import time
        duration = (
            datetime.fromisoformat(completed_at) - datetime.fromisoformat(started_at)
        ).total_seconds()

        summary = AnnotationRunSummary(
            run_id=self.run_id,
            ingestion_run_id=ingestion_run_id,
            total_records=stats.get("total", 0),
            auto_labeled=stats.get("auto_labeled", 0),
            human_review=stats.get("requires_human_review", 0),
            human_review_rate=stats.get("human_review_rate", 0.0),
            mean_confidence=stats.get("mean_confidence", 0.0),
            p10_confidence=stats.get("p10_confidence", 0.0),
            p90_confidence=stats.get("p90_confidence", 0.0),
            label_distribution=stats.get("label_distribution", {}),
            silver_gcs_paths=silver_paths,
            review_queue_paths=review_paths,
            model_name=self.labeler.model_name,
            started_at=started_at,
            completed_at=completed_at,
            duration_seconds=round(duration, 2),
        )

        logger.info(f"Annotation run complete: {asdict(summary)}")
        return summary

    # ------------------------------------------------------------------ #

    @staticmethod
    def _split_results(
        records: list[dict], results: list[LabelResult]
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Merge label results back onto original records and split into
        auto-labeled and human-review DataFrames.
        """
        enriched = []
        for record, result in zip(records, results):
            row = dict(record)
            row["predicted_label"] = result.predicted_label
            row["label_confidence"] = result.confidence
            row["requires_human_review"] = result.requires_human_review
            row["model_name"] = result.model_name
            row["annotation_latency_ms"] = result.latency_ms
            row["all_label_scores"] = json.dumps(result.all_scores)
            enriched.append(row)

        df = pd.DataFrame(enriched)
        auto_df = df[~df["requires_human_review"]].copy()
        review_df = df[df["requires_human_review"]].copy()
        return auto_df, review_df
