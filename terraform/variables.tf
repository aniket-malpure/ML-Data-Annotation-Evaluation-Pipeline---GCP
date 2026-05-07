variable "project_id" {
  type        = string
  description = "GCP project ID"
}

variable "region" {
  type        = string
  default     = "us-central1"
  description = "GCP region for all resources"
}

variable "gcs_bucket_name" {
  type        = string
  description = "GCS bucket name for the annotation pipeline"
}

variable "bq_dataset" {
  type        = string
  default     = "ml_annotation_metrics"
  description = "BigQuery dataset ID for annotation metrics"
}

variable "environment" {
  type        = string
  default     = "dev"
  description = "Deployment environment (dev / staging / prod)"
  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "environment must be one of: dev, staging, prod"
  }
}
