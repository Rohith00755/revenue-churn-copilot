variable "project_id" {
  description = "Google Cloud Project ID"
  type        = string
}

variable "region" {
  description = "GCP Region for Cloud Run, Artifact Registry, BigQuery, and Vertex AI"
  type        = string
  default     = "us-central1"
}

variable "dataset_id" {
  description = "BigQuery dataset ID for RevGuard analytics mart"
  type        = string
  default     = "revguard_analytics"
}

variable "container_image" {
  description = "Artifact Registry image URI for Cloud Run deployment"
  type        = string
  default     = "us-central1-docker.pkg.dev/your-project/revguard-repo/revguard-copilot:latest"
}

variable "enable_cloud_sql" {
  description = "Optionally provision Cloud SQL PostgreSQL for transactional operational state"
  type        = bool
  default     = false
}
