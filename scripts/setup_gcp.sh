#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# setup_gcp.sh  —  Bootstrap GCP resources for the annotation pipeline
# Usage: bash scripts/setup_gcp.sh
# ─────────────────────────────────────────────────────────────
set -euo pipefail

source .env 2>/dev/null || true

PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID in .env}"
BUCKET="${GCS_BUCKET_NAME:?Set GCS_BUCKET_NAME in .env}"
REGION="${GCP_REGION:-us-central1}"
BQ_DATASET="${BQ_DATASET:-ml_annotation_metrics}"

echo "=== ML Annotation Pipeline — GCP Bootstrap ==="
echo "Project : $PROJECT_ID"
echo "Bucket  : $BUCKET"
echo "Region  : $REGION"
echo "Dataset : $BQ_DATASET"
echo ""

# 1. Set active project
gcloud config set project "$PROJECT_ID"

# 2. Enable required APIs
echo "[1/5] Enabling GCP APIs..."
gcloud services enable \
  storage.googleapis.com \
  bigquery.googleapis.com \
  monitoring.googleapis.com \
  logging.googleapis.com \
  --quiet

# 3. Create GCS bucket
echo "[2/5] Creating GCS bucket gs://$BUCKET ..."
if gsutil ls "gs://$BUCKET" > /dev/null 2>&1; then
  echo "  Bucket already exists — skipping"
else
  gsutil mb -p "$PROJECT_ID" -l "$REGION" "gs://$BUCKET"
  echo "  Created gs://$BUCKET"
fi

# Create folder prefixes
for prefix in bronze silver archive review_queue; do
  echo "  Creating prefix: $prefix/"
  gsutil -q cp /dev/null "gs://$BUCKET/$prefix/.keep" || true
done

# 4. Create BigQuery dataset
echo "[3/5] Creating BigQuery dataset $BQ_DATASET ..."
if bq ls --project_id "$PROJECT_ID" "$BQ_DATASET" > /dev/null 2>&1; then
  echo "  Dataset already exists — skipping"
else
  bq mk --dataset --location=US "$PROJECT_ID:$BQ_DATASET"
  echo "  Created dataset $BQ_DATASET"
fi

# 5. Create BigQuery tables from schema
echo "[4/5] Creating BigQuery tables ..."

bq mk --table \
  --time_partitioning_field recorded_at \
  --time_partitioning_type DAY \
  "$PROJECT_ID:$BQ_DATASET.annotation_metrics" \
  schema/bigquery_schema.json 2>/dev/null || echo "  annotation_metrics already exists"

bq mk --table \
  --time_partitioning_field checked_at \
  --time_partitioning_type DAY \
  "$PROJECT_ID:$BQ_DATASET.annotation_sla_log" 2>/dev/null || echo "  annotation_sla_log already exists"

bq mk --table \
  --time_partitioning_field analyzed_at \
  --time_partitioning_type DAY \
  "$PROJECT_ID:$BQ_DATASET.model_regression_analysis" 2>/dev/null || echo "  model_regression_analysis already exists"

# 6. Done
echo "[5/5] Bootstrap complete!"
echo ""
echo "Next steps:"
echo "  1. pip install -r requirements.txt"
echo "  2. python -m src.ingestion.gcs_ingester --source data/sample_logs.jsonl --bucket $BUCKET"
echo "  3. airflow dags trigger ml_annotation_pipeline"
