# RevGuard AI — Revenue & Churn Intelligence Copilot

An end-to-end production-styled ML, SQL, Cloud, and LLM platform combining:
- **TensorFlow 2.21 / Keras 3**: Multi-Task Wide & Deep Residual Neural Network predicting 60-day churn probability and 90-day Net Revenue Retention (NRR) delta, with gradient-based feature attribution and interactive What-If risk simulation.
- **SQL Analytics Warehouse (DuckDB local + GCP BigQuery)**: Multi-table relational B2B SaaS warehouse (`accounts`, `monthly_usage_metrics`, `billing_events`, `support_tickets`), 3-stage SQL ELT pipeline with window functions (`LAG`, rolling 3-month aggregations), and a BigQuery ML baseline script.
- **LLM Copilot (Google Gemini API / Vertex AI + local fallback)**: Read-only guardrailed Text-to-SQL engine with self-healing query retry, plus a RAG Retention Copilot synthesizing SQL metrics, TensorFlow risk drivers, and markdown playbooks into action plans and customer outreach emails.
- **GCP Deployment Blueprint**: Multi-stage `Dockerfile`, `cloudbuild.yaml`, and Terraform IaC (`infra/gcp/`) for BigQuery, Cloud Storage, Artifact Registry, Secret Manager, optional Cloud SQL PostgreSQL, and Cloud Run.
- **FastAPI + Web Dashboard**: Interactive 4-tab executive analytics studio (`Executive Overview`, `Account Inspector & Simulator`, `NL-to-SQL Explorer`, `TensorFlow Observatory`).

![RevGuard AI workflow. Synthetic accounts to TensorFlow model to FastAPI dashboard](docs/workflow.svg)

## Explore one account

Open **Account Inspector & Simulator** after local setup. Record the baseline churn probability, change one activity input and compare the new estimate. Restore the original input and check that the baseline returns.

**Verification** — Run `pytest -v` for the automated checks. The simulator shows model sensitivity on synthetic accounts. A score change alone cannot establish that an intervention prevents churn.

## Quickstart (Local End-to-End)

```powershell
# 1. Activate project virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Generate synthetic SaaS data and build DuckDB SQL ELT warehouse
python -m revguard.warehouse.bootstrap

# 3. Train & benchmark TensorFlow Multi-Task Wide & Deep vs Naive / Logistic / LightGBM / XGBoost
python -m revguard.ml.train --epochs 35

# 4. (Optional) Configure live Gemini API key
Copy-Item .env.example .env
# Set GEMINI_API_KEY=... in .env (without a key, local-fallback mode runs deterministically)

# 5. Launch FastAPI & Web Dashboard
.\.venv\Scripts\python.exe -m uvicorn revguard.api.app:app --reload --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

## Running Tests
```powershell
pytest -v
```

## Project Structure
```text
revenue-churn-copilot/
├── data/playbooks/           # Curated retention playbooks for RAG retrieval
├── docs/GCP_DEPLOYMENT.md    # Step-by-step GCP deployment instructions
├── infra/gcp/                # Terraform IaC (BigQuery, GCS, Cloud Run, IAM, Secret Manager)
├── sql/
│   ├── models/               # DuckDB 3-stage SQL ELT pipeline (staging -> features -> mart)
│   └── bigquery/             # BigQuery partitioned/clustered DDL + BQML baseline
├── src/revguard/
│   ├── warehouse/            # Synthetic generator, DuckDB & BigQuery adapters
│   ├── ml/                   # Leakage-free splitting, Wide & Deep TF model, evaluator, predictor
│   ├── llm/                  # Gemini client, SQL guardrails, Text-to-SQL, RAG copilot
│   ├── api/                  # FastAPI REST endpoints
│   └── web/                  # Single-page analytics & simulator UI
├── tests/                    # Automated tests for SQL, ML, guardrails, and API
├── Dockerfile
└── cloudbuild.yaml
```
