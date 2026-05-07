"""
SLA Monitor
───────────
Tracks pipeline freshness SLAs, annotation quality SLAs, and emits
alerts via Cloud Monitoring custom metrics and/or email when thresholds
are breached.

SLAs monitored:
  - Pipeline freshness   : time since last successful annotation run
  - Mean confidence      : annotation model quality floor
  - Human review rate    : proxy for model confidence degradation
  - Annotation coverage  : fraction of ingested records successfully labeled
"""
from __future__ import annotations

import os
import smtplib
from datetime import datetime, timedelta, timezone
from email.mime.text import MIMEText
from typing import Any

from loguru import logger

try:
    from google.cloud import monitoring_v3
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False

from src.annotation.label_generator import AnnotationRunSummary
from src.utils.bigquery_utils import BigQueryClient


class SLAMonitor:
    """
    Evaluates SLA compliance for annotation pipeline runs and fires alerts.
    """

    def __init__(
        self,
        bq_client: BigQueryClient,
        annotation_table: str = "annotation_metrics",
        sla_config: dict | None = None,
        alert_email: str | None = None,
        project_id: str | None = None,
    ):
        self.bq = bq_client
        self.annotation_table = annotation_table
        self.project_id = project_id or os.environ.get("GCP_PROJECT_ID", "")
        self.alert_email = alert_email or os.environ.get("ALERT_EMAIL", "")

        self.sla_config = sla_config or {
            "freshness_hours": 6,
            "min_mean_confidence": 0.75,
            "max_human_review_rate": 0.20,
            "min_annotation_coverage": 0.95,
        }

    # ------------------------------------------------------------------ #
    #  SLA evaluation                                                      #
    # ------------------------------------------------------------------ #

    def evaluate_run(self, summary: AnnotationRunSummary) -> dict[str, Any]:
        """
        Evaluate SLAs for a completed annotation run. Returns a structured
        report and fires alerts on any failures.
        """
        now = datetime.now(timezone.utc)

        coverage = (
            summary.auto_labeled / summary.total_records
            if summary.total_records > 0 else 0.0
        )

        checks = {
            "mean_confidence": {
                "value": summary.mean_confidence,
                "threshold": self.sla_config["min_mean_confidence"],
                "passed": summary.mean_confidence >= self.sla_config["min_mean_confidence"],
                "direction": ">=",
            },
            "human_review_rate": {
                "value": summary.human_review_rate,
                "threshold": self.sla_config["max_human_review_rate"],
                "passed": summary.human_review_rate <= self.sla_config["max_human_review_rate"],
                "direction": "<=",
            },
            "annotation_coverage": {
                "value": round(coverage, 4),
                "threshold": self.sla_config["min_annotation_coverage"],
                "passed": coverage >= self.sla_config["min_annotation_coverage"],
                "direction": ">=",
            },
        }

        failures = {k: v for k, v in checks.items() if not v["passed"]}

        report = {
            "run_id": summary.run_id,
            "evaluated_at": now.isoformat(),
            "all_passed": len(failures) == 0,
            "checks": checks,
            "failures": list(failures.keys()),
        }

        if failures:
            logger.warning(f"SLA failures for run {summary.run_id}: {list(failures.keys())}")
            self._emit_alert(summary.run_id, failures)
        else:
            logger.info(f"All SLAs passed for run {summary.run_id}")

        if MONITORING_AVAILABLE and self.project_id:
            self._write_cloud_metrics(summary, coverage)

        return report

    # ------------------------------------------------------------------ #
    #  Freshness check (called independently of a specific run)           #
    # ------------------------------------------------------------------ #

    def check_pipeline_freshness(self) -> dict[str, Any]:
        """
        Query BigQuery to find the last successful annotation run timestamp
        and check it against the freshness SLA.
        """
        sql = f"""
            SELECT MAX(completed_at) as last_run
            FROM `{self.bq.project_id}.{self.bq.dataset}.{self.annotation_table}`
        """
        df = self.bq.query_to_dataframe(sql)
        last_run_str = df.iloc[0]["last_run"] if not df.empty else None

        if not last_run_str:
            logger.error("No annotation runs found in BigQuery — freshness SLA BREACHED")
            return {"passed": False, "reason": "No runs found", "last_run": None}

        last_run_dt = pd.Timestamp(last_run_str).to_pydatetime()
        if last_run_dt.tzinfo is None:
            last_run_dt = last_run_dt.replace(tzinfo=timezone.utc)

        age_hours = (datetime.now(timezone.utc) - last_run_dt).total_seconds() / 3600
        passed = age_hours <= self.sla_config["freshness_hours"]

        result = {
            "passed": passed,
            "last_run": last_run_str,
            "age_hours": round(age_hours, 2),
            "threshold_hours": self.sla_config["freshness_hours"],
        }

        if not passed:
            logger.warning(f"FRESHNESS SLA BREACHED: last run {age_hours:.1f}h ago (threshold: {self.sla_config['freshness_hours']}h)")
        else:
            logger.info(f"Freshness SLA OK: last run {age_hours:.1f}h ago")

        return result

    # ------------------------------------------------------------------ #
    #  Alerting                                                            #
    # ------------------------------------------------------------------ #

    def _emit_alert(self, run_id: str, failures: dict) -> None:
        """Log a structured alert; optionally send email."""
        alert_msg = (
            f"ML ANNOTATION PIPELINE ALERT\n"
            f"Run ID: {run_id}\n"
            f"Time: {datetime.now(timezone.utc).isoformat()}\n\n"
            f"SLA FAILURES:\n"
        )
        for check, detail in failures.items():
            alert_msg += (
                f"  {check}: actual={detail['value']:.4f} "
                f"threshold ({detail['direction']} {detail['threshold']})\n"
            )

        logger.critical(alert_msg)

        if self.alert_email:
            self._send_email_alert(alert_msg, run_id)

    def _send_email_alert(self, body: str, run_id: str) -> None:
        try:
            msg = MIMEText(body)
            msg["Subject"] = f"[ALERT] ML Annotation Pipeline SLA Failure — run {run_id}"
            msg["From"] = self.alert_email
            msg["To"] = self.alert_email
            with smtplib.SMTP("localhost") as smtp:
                smtp.send_message(msg)
            logger.info(f"Alert email sent to {self.alert_email}")
        except Exception as exc:
            logger.error(f"Failed to send email alert: {exc}")

    # ------------------------------------------------------------------ #
    #  Cloud Monitoring custom metrics                                     #
    # ------------------------------------------------------------------ #

    def _write_cloud_metrics(self, summary: AnnotationRunSummary, coverage: float) -> None:
        """Write custom metrics to Google Cloud Monitoring."""
        if not MONITORING_AVAILABLE:
            return
        try:
            client = monitoring_v3.MetricServiceClient()
            project_name = f"projects/{self.project_id}"
            now = datetime.now(timezone.utc)

            metric_values = {
                "mean_confidence": summary.mean_confidence,
                "human_review_rate": summary.human_review_rate,
                "annotation_coverage": coverage,
                "total_records": float(summary.total_records),
            }

            series_list = []
            for metric_name, value in metric_values.items():
                series = monitoring_v3.TimeSeries()
                series.metric.type = f"custom.googleapis.com/ml_annotation/{metric_name}"
                series.metric.labels["run_id"] = summary.run_id
                series.resource.type = "global"

                point = monitoring_v3.Point()
                point.value.double_value = value
                point.interval.end_time.seconds = int(now.timestamp())
                series.points = [point]
                series_list.append(series)

            client.create_time_series(name=project_name, time_series=series_list)
            logger.info(f"Wrote {len(series_list)} metrics to Cloud Monitoring")
        except Exception as exc:
            logger.error(f"Cloud Monitoring write failed: {exc}")


import pandas as pd  # noqa: E402 — needed for Timestamp in check_pipeline_freshness
