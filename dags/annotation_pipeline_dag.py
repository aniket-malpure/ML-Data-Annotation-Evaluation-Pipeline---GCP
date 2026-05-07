"""
Airflow DAG: ml_annotation_pipeline
─────────────────────────────────────
Orchestrates the full ML Data Annotation & Evaluation Pipeline on GCP.

DAG schedule: every 6 hours
Tasks:
  1. check_freshness_sla       — verify pipeline isn't stale before starting
  2. generate_sensor_logs      — simulate / pull latest sensor logs
  3. ingest_to_gcs             — validate + land in GCS bronze/
  4. run_annotation            — SOTA ML auto-labeling → GCS silver/
  5. store_metrics             — write annotation metrics to BigQuery
  6. check_slas                — evaluate SLA compliance for this run
  7. run_regression_analysis   — detect metric drift vs prior runs
  8. notify_on_failure         — alert if any upstream task fails
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.utils.trigger_rule import TriggerRule
from loguru import logger

# ── Default args ──────────────────────────────────────────────────────────── #

DEFAULT_ARGS = {
    "owner": "aniket.malpure",
    "depends_on_past": False,
    "email_on_failure": True,
    "email": [os.environ.get("ALERT_EMAIL", "aniketmalpure23@gmail.com")],
    "retries": 3,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(hours=2),
}

GCS_BUCKET = os.environ.get("GCS_BUCKET_NAME", "ml-annotation-pipeline-bucket")
GCP_PROJECT = os.environ.get("GCP_PROJECT_ID", "my-gcp-project")
BQ_DATASET = os.environ.get("BQ_DATASET", "ml_annotation_metrics")


# ── Task functions ────────────────────────────────────────────────────────── #

def task_check_freshness_sla(**ctx):
    """Check that the pipeline hasn't gone stale since the last run."""
    from src.monitoring.sla_monitor import SLAMonitor
    from src.utils.bigquery_utils import BigQueryClient

    bq = BigQueryClient(project_id=GCP_PROJECT, dataset=BQ_DATASET)
    monitor = SLAMonitor(bq_client=bq)
    result = monitor.check_pipeline_freshness()

    # Push freshness status to XCom for downstream tasks
    ctx["ti"].xcom_push(key="freshness_result", value=result)

    if not result["passed"]:
        logger.warning(f"Freshness SLA already breached before this run: {result}")
    return result


def task_generate_sensor_logs(**ctx):
    """
    Generate or pull the latest sensor logs.
    In production: replace with a call to the upstream sensor data API or Pub/Sub pull.
    Here: generates synthetic sensor log data for the pipeline run.
    """
    import json
    import random
    import time
    import uuid
    from pathlib import Path

    run_date = ctx["ds"]  # YYYY-MM-DD from Airflow execution date
    n_records = int(os.environ.get("SENSOR_LOG_BATCH_SIZE", 500))

    event_types = ["proximity_alert", "velocity_change", "lane_crossing",
                   "object_approach", "stop_event", "acceleration"]
    records = []
    for _ in range(n_records):
        records.append({
            "sensor_id": f"sensor_{random.randint(1, 20):03d}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": random.choice(event_types),
            "x": round(random.uniform(-50.0, 50.0), 4),
            "y": round(random.uniform(-50.0, 50.0), 4),
            "z": round(random.uniform(0.0, 5.0), 4),
            "velocity": round(random.uniform(0.0, 30.0), 4),
            "confidence_raw": round(random.uniform(0.5, 1.0), 4),
        })

    # Write to a temp file for the next task to pick up
    output_path = f"/tmp/sensor_logs_{run_date}.jsonl"
    Path(output_path).write_text("\n".join(json.dumps(r) for r in records))

    ctx["ti"].xcom_push(key="sensor_log_path", value=output_path)
    ctx["ti"].xcom_push(key="n_records_generated", value=n_records)
    logger.info(f"Generated {n_records} sensor log records → {output_path}")
    return output_path


def task_ingest_to_gcs(**ctx):
    """Ingest sensor logs from local file to GCS bronze/ prefix."""
    from src.ingestion.gcs_ingester import SensorLogIngester
    from src.utils.gcs_utils import GCSClient

    source_path = ctx["ti"].xcom_pull(key="sensor_log_path", task_ids="generate_sensor_logs")

    gcs = GCSClient(bucket_name=GCS_BUCKET, project_id=GCP_PROJECT)
    ingester = SensorLogIngester(gcs_client=gcs)
    summary = ingester.ingest_from_file(source_path)

    ctx["ti"].xcom_push(key="ingestion_summary", value=summary)
    ctx["ti"].xcom_push(key="ingestion_run_id", value=summary["run_id"])
    logger.info(f"Ingestion complete: run_id={summary['run_id']}, valid={summary['valid']}")
    return summary["run_id"]


def task_run_annotation(**ctx):
    """Run SOTA ML auto-labeler over ingested Parquet batches."""
    from src.annotation.label_generator import LabelGenerator
    from src.annotation.sota_labeler import SOTALabeler
    from src.utils.gcs_utils import GCSClient

    ingestion_run_id = ctx["ti"].xcom_pull(key="ingestion_run_id", task_ids="ingest_to_gcs")
    run_date = ctx["ds"]

    gcs = GCSClient(bucket_name=GCS_BUCKET, project_id=GCP_PROJECT)
    labeler = SOTALabeler(
        model_name=os.environ.get("ANNOTATION_MODEL", "facebook/bart-large-mnli"),
        confidence_threshold=float(os.environ.get("CONFIDENCE_THRESHOLD", 0.75)),
    )
    generator = LabelGenerator(gcs_client=gcs, labeler=labeler)

    summary = generator.run(
        ingestion_run_id=ingestion_run_id,
        date_partition=run_date,
    )

    # Serialize dataclass to dict for XCom (Airflow requires serialisable types)
    from dataclasses import asdict
    summary_dict = asdict(summary)
    ctx["ti"].xcom_push(key="annotation_summary", value=summary_dict)
    ctx["ti"].xcom_push(key="annotation_run_id", value=summary.run_id)
    logger.info(f"Annotation complete: run_id={summary.run_id}, auto={summary.auto_labeled}, review={summary.human_review}")
    return summary.run_id


def task_store_metrics(**ctx):
    """Persist annotation metrics to BigQuery."""
    from dataclasses import fields as dc_fields
    from src.annotation.label_generator import AnnotationRunSummary
    from src.evaluation.metrics_store import MetricsStore
    from src.utils.bigquery_utils import BigQueryClient

    summary_dict = ctx["ti"].xcom_pull(key="annotation_summary", task_ids="run_annotation")
    summary = AnnotationRunSummary(**summary_dict)

    bq = BigQueryClient(project_id=GCP_PROJECT, dataset=BQ_DATASET)
    store = MetricsStore(bq_client=bq)
    store.record_annotation_run(summary)
    logger.info(f"Metrics stored for run_id={summary.run_id}")


def task_check_slas(**ctx):
    """Evaluate SLA compliance for the completed annotation run."""
    from src.annotation.label_generator import AnnotationRunSummary
    from src.evaluation.metrics_store import MetricsStore
    from src.monitoring.sla_monitor import SLAMonitor
    from src.utils.bigquery_utils import BigQueryClient

    summary_dict = ctx["ti"].xcom_pull(key="annotation_summary", task_ids="run_annotation")
    summary = AnnotationRunSummary(**summary_dict)

    bq = BigQueryClient(project_id=GCP_PROJECT, dataset=BQ_DATASET)
    store = MetricsStore(bq_client=bq)
    sla_results = store.check_and_log_slas(summary)

    monitor = SLAMonitor(bq_client=bq)
    freshness_report = monitor.evaluate_run(summary)

    all_passed = all(sla_results.values()) and freshness_report.get("all_passed", True)
    ctx["ti"].xcom_push(key="sla_passed", value=all_passed)

    if not all_passed:
        logger.warning(f"SLA failures: {[k for k, v in sla_results.items() if not v]}")
    return sla_results


def task_run_regression_analysis(**ctx):
    """Detect metric regressions vs prior runs."""
    from src.evaluation.metrics_store import MetricsStore
    from src.evaluation.regression_analyzer import RegressionAnalyzer
    from src.utils.bigquery_utils import BigQueryClient

    current_run_id = ctx["ti"].xcom_pull(key="annotation_run_id", task_ids="run_annotation")
    bq = BigQueryClient(project_id=GCP_PROJECT, dataset=BQ_DATASET)

    # Regression comparison vs prior run
    store = MetricsStore(bq_client=bq)
    regression_rows = store.compute_regression(current_run_id=current_run_id)

    # Trend analysis over last 10 runs
    analyzer = RegressionAnalyzer(bq_client=bq)
    trends = analyzer.analyze_recent_runs(n_runs=10)

    n_regressions = sum(1 for r in regression_rows if r.get("is_regression"))
    logger.info(f"Regression analysis: {n_regressions}/{len(regression_rows)} metrics flagged")

    ctx["ti"].xcom_push(key="n_regressions", value=n_regressions)
    return n_regressions


def task_notify_on_failure(**ctx):
    """Send alert notification when any upstream task fails."""
    logger.critical(
        f"PIPELINE FAILURE: DAG={ctx['dag'].dag_id}, "
        f"run={ctx['run_id']}, "
        f"task={ctx['task_instance'].task_id}"
    )
    # In production: integrate with PagerDuty, Slack, or Cloud Monitoring


# ── DAG definition ────────────────────────────────────────────────────────── #

with DAG(
    dag_id="ml_annotation_pipeline",
    description="End-to-end ML data annotation & evaluation pipeline on GCP",
    default_args=DEFAULT_ARGS,
    schedule_interval="0 */6 * * *",       # every 6 hours
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["ml", "annotation", "gcp", "data-infrastructure"],
) as dag:

    check_freshness = PythonOperator(
        task_id="check_freshness_sla",
        python_callable=task_check_freshness_sla,
    )

    generate_logs = PythonOperator(
        task_id="generate_sensor_logs",
        python_callable=task_generate_sensor_logs,
    )

    ingest = PythonOperator(
        task_id="ingest_to_gcs",
        python_callable=task_ingest_to_gcs,
    )

    annotate = PythonOperator(
        task_id="run_annotation",
        python_callable=task_run_annotation,
    )

    store_metrics = PythonOperator(
        task_id="store_metrics",
        python_callable=task_store_metrics,
    )

    check_slas = PythonOperator(
        task_id="check_slas",
        python_callable=task_check_slas,
    )

    regression = PythonOperator(
        task_id="run_regression_analysis",
        python_callable=task_run_regression_analysis,
    )

    notify_failure = PythonOperator(
        task_id="notify_on_failure",
        python_callable=task_notify_on_failure,
        trigger_rule=TriggerRule.ONE_FAILED,
    )

    done = EmptyOperator(
        task_id="pipeline_complete",
        trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS,
    )

    # ── Task dependencies ─────────────────────────────────────────────── #
    (
        check_freshness
        >> generate_logs
        >> ingest
        >> annotate
        >> store_metrics
        >> check_slas
        >> regression
        >> done
    )

    # Failure handler watches all main tasks
    [check_freshness, generate_logs, ingest, annotate, store_metrics, check_slas, regression] >> notify_failure
