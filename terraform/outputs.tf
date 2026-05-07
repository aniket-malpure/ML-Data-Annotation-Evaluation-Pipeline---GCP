output "gcs_bucket_name" {
  value       = google_storage_bucket.annotation_pipeline.name
  description = "GCS bucket used by the annotation pipeline"
}

output "gcs_bucket_url" {
  value       = google_storage_bucket.annotation_pipeline.url
  description = "gs:// URL of the annotation pipeline bucket"
}

output "bq_dataset_id" {
  value       = google_bigquery_dataset.annotation_metrics.dataset_id
  description = "BigQuery dataset ID for annotation metrics"
}

output "pipeline_service_account_email" {
  value       = google_service_account.pipeline_sa.email
  description = "Service account email for the pipeline"
}
