terraform {
  required_version = ">= 1.5"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

# ── GCS Buckets ───────────────────────────────────────────────────────────── #

resource "google_storage_bucket" "annotation_pipeline" {
  name          = var.gcs_bucket_name
  location      = var.region
  force_destroy = false

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      age = 90
      matches_prefix = ["archive/"]
    }
    action {
      type = "Delete"
    }
  }

  lifecycle_rule {
    condition {
      age = 30
      matches_prefix = ["bronze/"]
    }
    action {
      type          = "SetStorageClass"
      storage_class = "NEARLINE"
    }
  }

  uniform_bucket_level_access = true

  labels = {
    project     = "ml-annotation-pipeline"
    environment = var.environment
  }
}

# ── BigQuery Dataset ──────────────────────────────────────────────────────── #

resource "google_bigquery_dataset" "annotation_metrics" {
  dataset_id    = var.bq_dataset
  friendly_name = "ML Annotation Metrics"
  description   = "Evaluation metrics, SLA logs, and regression analysis for the ML annotation pipeline"
  location      = "US"

  labels = {
    project     = "ml-annotation-pipeline"
    environment = var.environment
  }
}

# ── BigQuery Tables ───────────────────────────────────────────────────────── #

resource "google_bigquery_table" "annotation_metrics" {
  dataset_id = google_bigquery_dataset.annotation_metrics.dataset_id
  table_id   = "annotation_metrics"
  deletion_protection = false

  time_partitioning {
    type  = "DAY"
    field = "recorded_at"
  }

  schema = file("${path.module}/../schema/bigquery_schema_tf_annotation_metrics.json")

  labels = {
    table_type = "metrics"
  }
}

resource "google_bigquery_table" "annotation_sla_log" {
  dataset_id = google_bigquery_dataset.annotation_metrics.dataset_id
  table_id   = "annotation_sla_log"
  deletion_protection = false

  time_partitioning {
    type  = "DAY"
    field = "checked_at"
  }

  labels = {
    table_type = "sla_log"
  }
}

resource "google_bigquery_table" "model_regression_analysis" {
  dataset_id = google_bigquery_dataset.annotation_metrics.dataset_id
  table_id   = "model_regression_analysis"
  deletion_protection = false

  time_partitioning {
    type  = "DAY"
    field = "analyzed_at"
  }

  labels = {
    table_type = "regression"
  }
}

# ── IAM: Service Account ──────────────────────────────────────────────────── #

resource "google_service_account" "pipeline_sa" {
  account_id   = "ml-annotation-pipeline-sa"
  display_name = "ML Annotation Pipeline Service Account"
  description  = "Used by the annotation pipeline to access GCS and BigQuery"
}

resource "google_project_iam_member" "pipeline_sa_gcs" {
  project = var.project_id
  role    = "roles/storage.objectAdmin"
  member  = "serviceAccount:${google_service_account.pipeline_sa.email}"
}

resource "google_project_iam_member" "pipeline_sa_bq_editor" {
  project = var.project_id
  role    = "roles/bigquery.dataEditor"
  member  = "serviceAccount:${google_service_account.pipeline_sa.email}"
}

resource "google_project_iam_member" "pipeline_sa_bq_job_user" {
  project = var.project_id
  role    = "roles/bigquery.jobUser"
  member  = "serviceAccount:${google_service_account.pipeline_sa.email}"
}

resource "google_project_iam_member" "pipeline_sa_monitoring" {
  project = var.project_id
  role    = "roles/monitoring.metricWriter"
  member  = "serviceAccount:${google_service_account.pipeline_sa.email}"
}
