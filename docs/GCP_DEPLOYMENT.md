# Google Cloud Platform (GCP) Production Deployment Guide

This guide describes how to deploy **RevGuard AI** onto Google Cloud using **BigQuery**, **Cloud Storage**, **Secret Manager**, **Artifact Registry**, **Cloud Run**, and **Gemini API / Vertex AI**.

## Prerequisites
1. Install the [Google Cloud SDK (`gcloud`)](https://cloud.google.com/sdk/docs/install) and [Terraform](https://developer.hashicorp.com/terraform/install).
2. Authenticate locally:
   ```bash
   gcloud auth login
   gcloud auth application-default login
   gcloud config set project YOUR_PROJECT_ID
   gcloud config set compute/region us-central1
   ```
3. *(Optional)* If using the Antigravity **Data Agent Kit** plugin for interactive BigQuery/GCP workflows, run `dak-setup` once `gcloud` and ADC credentials are configured and restart your session.

## 1. Provision GCP Infrastructure with Terraform
```bash
cd infra/gcp
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with your project_id and region
terraform init
terraform apply
```
Terraform provisions:
- BigQuery dataset (`revguard_analytics`)
- Cloud Storage bucket (`<project_id>-revguard-models`) for TensorFlow SavedModels & playbooks
- Artifact Registry Docker repository (`revguard-repo`)
- Secret Manager secret (`revguard-gemini-api-key`)
- Least-privilege Service Account (`revguard-copilot-sa`)
- Cloud Run v2 service (`revguard-copilot`)

## 2. Store Gemini API Key in Secret Manager
```bash
echo -n "YOUR_GEMINI_API_KEY" | gcloud secrets versions add revguard-gemini-api-key --data-file=-
```

## 3. Deploy BigQuery Schema, ELT Mart, & BQML Baseline
```bash
bq query --use_legacy_sql=false < sql/bigquery/schema_and_mart.sql
bq query --use_legacy_sql=false < sql/bigquery/bqml_churn_baseline.sql
```

## 4. Build & Deploy Container to Cloud Run
```bash
gcloud builds submit --config cloudbuild.yaml .
```

Once deployed, open the Cloud Run service URL emitted by Terraform (`cloud_run_url`) or `gcloud run services describe revguard-copilot --region us-central1 --format='value(status.url)'`.
