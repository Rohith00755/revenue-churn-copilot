output "cloud_run_url" {
  description = "Public URL of the deployed RevGuard AI service"
  value       = google_cloud_run_v2_service.revguard_api.uri
}

output "bigquery_dataset" {
  description = "BigQuery dataset ID"
  value       = google_bigquery_dataset.revguard.dataset_id
}

output "gcs_model_bucket" {
  description = "GCS bucket storing TensorFlow SavedModels"
  value       = google_storage_bucket.model_artifacts.name
}

output "runtime_service_account" {
  description = "Service account email attached to Cloud Run"
  value       = google_service_account.revguard_runtime.email
}
