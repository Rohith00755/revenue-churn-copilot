terraform {
  required_version = ">= 1.5.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.30"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  apis = [
    "run.googleapis.com",
    "bigquery.googleapis.com",
    "aiplatform.googleapis.com",
    "artifactregistry.googleapis.com",
    "secretmanager.googleapis.com",
    "storage.googleapis.com",
  ]
}

resource "google_project_service" "enabled_apis" {
  for_each           = toset(local.apis)
  service            = each.value
  disable_on_destroy = false
}

# Service account with least-privilege permissions for Cloud Run runtime
resource "google_service_account" "revguard_runtime" {
  account_id   = "revguard-copilot-sa"
  display_name = "RevGuard AI Cloud Run Runtime Service Account"
}

resource "google_project_iam_member" "runtime_roles" {
  for_each = toset([
    "roles/bigquery.dataEditor",
    "roles/bigquery.jobUser",
    "roles/aiplatform.user",
    "roles/storage.objectViewer",
    "roles/secretmanager.secretAccessor",
  ])
  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.revguard_runtime.email}"
}

# GCS Bucket for TensorFlow SavedModels & Retention Playbooks
resource "google_storage_bucket" "model_artifacts" {
  name                        = "${var.project_id}-revguard-models"
  location                    = var.region
  uniform_bucket_level_access = true
  force_destroy               = false
  depends_on                  = [google_project_service.enabled_apis]
}

# BigQuery Analytics Warehouse Dataset
resource "google_bigquery_dataset" "revguard" {
  dataset_id  = var.dataset_id
  location    = var.region
  description = "RevGuard AI SaaS telemetry, billing, support, and revenue risk mart"
  depends_on  = [google_project_service.enabled_apis]
}

# Artifact Registry for Container Images
resource "google_artifact_registry_repository" "revguard_repo" {
  location      = var.region
  repository_id = "revguard-repo"
  format        = "DOCKER"
  description   = "Container images for RevGuard AI Copilot"
  depends_on    = [google_project_service.enabled_apis]
}

# Secret Manager slot for GEMINI_API_KEY
resource "google_secret_manager_secret" "gemini_api_key" {
  secret_id = "revguard-gemini-api-key"
  replication {
    auto {}
  }
  depends_on = [google_project_service.enabled_apis]
}

# Cloud Run v2 Service hosting FastAPI + TensorFlow inference + Dashboard
resource "google_cloud_run_v2_service" "revguard_api" {
  name     = "revguard-copilot"
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    service_account = google_service_account.revguard_runtime.email
    scaling {
      min_instance_count = 0
      max_instance_count = 5
    }

    containers {
      image = var.container_image
      resources {
        limits = {
          cpu    = "2"
          memory = "2Gi"
        }
      }

      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "GOOGLE_CLOUD_REGION"
        value = var.region
      }
      env {
        name  = "BIGQUERY_DATASET"
        value = google_bigquery_dataset.revguard.dataset_id
      }
      env {
        name  = "GCS_MODEL_BUCKET"
        value = google_storage_bucket.model_artifacts.name
      }
      env {
        name  = "REVGUARD_WAREHOUSE_BACKEND"
        value = "bigquery"
      }
      env {
        name = "GEMINI_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.gemini_api_key.secret_id
            version = "latest"
          }
        }
      }
    }
  }

  depends_on = [google_project_service.enabled_apis]
}

# Optional Cloud SQL PostgreSQL instance for transactional playbook/case notes
resource "google_sql_database_instance" "revguard_pg" {
  count            = var.enable_cloud_sql ? 1 : 0
  name             = "revguard-ops-pg"
  database_version = "POSTGRES_15"
  region           = var.region

  settings {
    tier = "db-f1-micro"
    ip_configuration {
      ipv4_enabled = true
    }
  }
  deletion_protection = true
}
