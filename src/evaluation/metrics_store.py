"""
BigQuery Evaluation Metrics Store
───────────────────────────────────
Persists annotation run metrics to BigQuery for:
  - Historical SLA tracking
  - Regression analysis across model iterations
  - Dashboard reporting via Looker / Data Studio

Tables created (if they don't exist):
  annotation_metrics          — per-run quality metrics
  annotation_sla_log          — SLA pass/fail history
  model_regression_analysis   — cross-iteration drift scoring
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from google.cloud.bigquery import SchemaField
from loguru import logger

from src.annotation.label_generator import AnnotationRunSummary
from src.utils.bigquery_utils import BigQueryClient


# ── BigQuery table schemas ────────────────────────────────────────────────── #

ANNOTATION_METRICS_SCHEMA = [
    SchemaField("run_id", "STRING", mode="REQUIRED"),
    SchemaField("ingestion_run_id", "STRING"),
    SchemaField("model_name", "STRING"),
    SchemaField("total_records", "INTEGER"),
    SchemaField("auto_labeled", "INTEGER"),
    SchemaField("human_review", "INTEGER"),
    SchemaField("human_review_rate", "FLOAT"),
    SchemaField("mean_confidence", "FLOAT"),
    SchemaField("p10_confidence", "FLOAT"),
    SchemaField("p90_confidence", "FLOAT"),
    SchemaField("label_distribution_json", "STRING"),
    SchemaField("started_at", "TIMESTAMP"),
    SchemaField("completed_at", "TIMESTAMP"),
    SchemaField("duration_seconds", "FLOAT"),
    SchemaField("recorded_at", "TIMESTAMP"),
]

SLA_LOG_SCHEMA = [
    SchemaField("run_id", "STRING", mode="REQUIRED"),
    SchemaField("sla_check", "STRING"),          # e.g. "mean_confidence"
    SchemaField("threshold", "FLOAT"),
    SchemaField("actual_value", "FLOAT"),
    SchemaField("passed", "BOOLEAN"),
    SchemaField("checked_at", "TIMESTAMP"),
]

REGRESSION_SCHEMA = [
    SchemaField("analysis_id", "STRING", mode="REQUIRED"),
    SchemaField("current_run_id", "STRING"),
    SchemaField("baseline_run_id", "STRING"),
    SchemaField("metric_name", "STRING"),
    SchemaField("baseline_value", "FLOAT"),
    SchemaField("current_value", "FLOAT"),
    SchemaField("delta", "FLOAT"),
    SchemaField("pct_change", "FLOAT"),
    SchemaField("is_regression", "BOOLEAN"),
    SchemaField("regression_threshold_pct", "FLOAT"),
    SchemaField("analyzed_at", "TIMESTAMP"),
]


# ── MetricsStore class ────────────────────────────────────────────────────── #

class MetricsStore:
    """
    Writes annotation metrics and SLA outcomes to BigQuery.
    Enables regression analysis across model iterations.
    """

    def __init__(
        self,
        bq_client: BigQueryClient,
        annotation_table: str = "annotation_metrics",
        sla_table: str = "annotation_sla_log",
        regression_table: str = "model_regression_analysis",
        sla_config: dict | None = None,
    ):
        self.bq = bq_client
        self.annotation_table = annotation_table
        self.sla_table = sla_table
        self.regression_table = regression_table

        self.sla_config = sla_config or {
            "min_mean_confidence": 0.75,
            "max_human_review_rate": 0.20,
            "min_annotation_coverage": 0.95,
        }

        self._ensure_tables()

    # ------------------------------------------------------------------ #

    def _ensure_tables(self) -> None:
        self.bq.create_table_if_not_exists(
            self.annotation_table,
            ANNOTATION_METRICS_SCHEMA,
            partition_field="recorded_at",
        )
        self.bq.create_table_if_not_exists(
            self.sla_table,
            SLA_LOG_SCHEMA,
            partition_field="checked_at",
        )
        self.bq.create_table_if_not_exists(
            self.regression_table,
            REGRESSION_SCHEMA,
            partition_field="analyzed_at",
        )

    # ------------------------------------------------------------------ #

    def record_annotation_run(self, summary: AnnotationRunSummary) -> None:
        """Persist a full AnnotationRunSummary to BigQuery annotation_metrics."""
        import json

        row = {
            "run_id": summary.run_id,
            "ingestion_run_id": summary.ingestion_run_id,
            "model_name": summary.model_name,
            "total_records": summary.total_records,
            "auto_labeled": summary.auto_labeled,
            "human_review": summary.human_review,
            "human_review_rate": summary.human_review_rate,
            "mean_confidence": summary.mean_confidence,
            "p10_confidence": summary.p10_confidence,
            "p90_confidence": summary.p90_confidence,
            "label_distribution_json": json.dumps(summary.label_distribution),
            "started_at": summary.started_at,
            "completed_at": summary.completed_at,
            "duration_seconds": summary.duration_seconds,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }
        self.bq.insert_rows(self.annotation_table, [row])
        logger.info(f"Recorded annotation metrics for run_id={summary.run_id}")

    # ------------------------------------------------------------------ #

    def check_and_log_slas(self, summary: AnnotationRunSummary) -> dict[str, bool]:
        """
        Evaluate SLA thresholds against a run summary and log each check to BQ.
        Returns a dict of {check_name: passed}.
        """
        now = datetime.now(timezone.utc).isoformat()

        checks = [
            {
                "sla_check": "mean_confidence",
                "threshold": self.sla_config["min_mean_confidence"],
                "actual_value": summary.mean_confidence,
                "passed": summary.mean_confidence >= self.sla_config["min_mean_confidence"],
            },
            {
                "sla_check": "human_review_rate",
                "threshold": self.sla_config["max_human_review_rate"],
                "actual_value": summary.human_review_rate,
                "passed": summary.human_review_rate <= self.sla_config["max_human_review_rate"],
            },
            {
                "sla_check": "annotation_coverage",
                "threshold": self.sla_config["min_annotation_coverage"],
                "actual_value": (
                    summary.auto_labeled / summary.total_records
                    if summary.total_records > 0 else 0.0
                ),
                "passed": (
                    (summary.auto_labeled / summary.total_records)
                    >= self.sla_config["min_annotation_coverage"]
                    if summary.total_records > 0 else False
                ),
            },
        ]

        rows = [
            {
                "run_id": summary.run_id,
                "checked_at": now,
                **check,
            }
            for check in checks
        ]
        self.bq.insert_rows(self.sla_table, rows)

        results = {c["sla_check"]: c["passed"] for c in checks}
        failed = [k for k, v in results.items() if not v]
        if failed:
            logger.warning(f"SLA FAILURES for run {summary.run_id}: {failed}")
        else:
            logger.info(f"All SLAs passed for run {summary.run_id}")

        return results

    # ------------------------------------------------------------------ #

    def compute_regression(
        self,
        current_run_id: str,
        baseline_run_id: str | None = None,
        regression_threshold_pct: float = 5.0,
    ) -> list[dict]:
        """
        Compare current run metrics against a baseline run (or latest prior run)
        and detect regressions. Writes results to BQ model_regression_analysis.

        A metric is flagged as a regression when the pct_change exceeds
        regression_threshold_pct in the adverse direction.
        """
        import uuid as _uuid

        current_row = self._fetch_run_metrics(current_run_id)
        if baseline_run_id:
            baseline_row = self._fetch_run_metrics(baseline_run_id)
        else:
            baseline_row = self._fetch_latest_run_before(current_run_id)

        if not baseline_row:
            logger.warning("No baseline found for regression analysis — skipping")
            return []

        metrics_to_compare = ["mean_confidence", "human_review_rate", "p10_confidence"]
        analysis_id = str(_uuid.uuid4())[:8]
        now = datetime.now(timezone.utc).isoformat()

        # Direction: for confidence → lower is worse; for review_rate → higher is worse
        adverse_direction = {
            "mean_confidence": "lower",
            "p10_confidence": "lower",
            "human_review_rate": "higher",
        }

        rows = []
        for metric in metrics_to_compare:
            baseline_val = float(baseline_row.get(metric, 0))
            current_val = float(current_row.get(metric, 0))
            delta = current_val - baseline_val
            pct_change = (delta / baseline_val * 100) if baseline_val != 0 else 0.0

            direction = adverse_direction.get(metric, "lower")
            if direction == "lower":
                is_regression = pct_change < -regression_threshold_pct
            else:
                is_regression = pct_change > regression_threshold_pct

            rows.append({
                "analysis_id": analysis_id,
                "current_run_id": current_run_id,
                "baseline_run_id": baseline_run_id or baseline_row.get("run_id", "unknown"),
                "metric_name": metric,
                "baseline_value": round(baseline_val, 6),
                "current_value": round(current_val, 6),
                "delta": round(delta, 6),
                "pct_change": round(pct_change, 4),
                "is_regression": is_regression,
                "regression_threshold_pct": regression_threshold_pct,
                "analyzed_at": now,
            })

        self.bq.insert_rows(self.regression_table, rows)
        regressions = [r for r in rows if r["is_regression"]]
        if regressions:
            logger.warning(
                f"REGRESSIONS DETECTED ({len(regressions)}/{len(rows)} metrics): "
                f"{[r['metric_name'] for r in regressions]}"
            )
        else:
            logger.info(f"No regressions detected (analysis_id={analysis_id})")

        return rows

    # ------------------------------------------------------------------ #

    def _fetch_run_metrics(self, run_id: str) -> dict:
        sql = f"""
            SELECT run_id, mean_confidence, human_review_rate, p10_confidence
            FROM `{self.bq.project_id}.{self.bq.dataset}.{self.annotation_table}`
            WHERE run_id = '{run_id}'
            LIMIT 1
        """
        df = self.bq.query_to_dataframe(sql)
        if df.empty:
            raise ValueError(f"No metrics found for run_id={run_id}")
        return df.iloc[0].to_dict()

    def _fetch_latest_run_before(self, current_run_id: str) -> dict | None:
        sql = f"""
            SELECT run_id, mean_confidence, human_review_rate, p10_confidence
            FROM `{self.bq.project_id}.{self.bq.dataset}.{self.annotation_table}`
            WHERE run_id != '{current_run_id}'
            ORDER BY recorded_at DESC
            LIMIT 1
        """
        df = self.bq.query_to_dataframe(sql)
        return df.iloc[0].to_dict() if not df.empty else None
