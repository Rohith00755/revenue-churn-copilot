"""Central configuration for RevGuard AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Application settings resolved from environment variables."""

    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    sql_dir: Path = PROJECT_ROOT / "sql"
    playbooks_dir: Path = PROJECT_ROOT / "data" / "playbooks"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    model_dir: Path = PROJECT_ROOT / "artifacts" / "models"

    warehouse_backend: str = os.getenv("REVGUARD_WAREHOUSE_BACKEND", "duckdb").lower()
    duckdb_path: Path = PROJECT_ROOT / os.getenv("REVGUARD_DB_PATH", "data/revguard.duckdb")

    llm_provider: str = os.getenv("REVGUARD_LLM_PROVIDER", "auto").lower()
    gemini_api_key: str = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    gcp_project: str = os.getenv("GOOGLE_CLOUD_PROJECT", "")
    gcp_region: str = os.getenv("GOOGLE_CLOUD_REGION", "us-central1")
    bigquery_dataset: str = os.getenv("BIGQUERY_DATASET", "revguard_analytics")
    gcs_model_bucket: str = os.getenv("GCS_MODEL_BUCKET", "")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings and ensure artifact directories exist."""
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.playbooks_dir.mkdir(parents=True, exist_ok=True)
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    return settings
