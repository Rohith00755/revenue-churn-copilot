"""Warehouse backend factory."""

from __future__ import annotations

from revguard.config import Settings, get_settings

from .base import WarehouseClient
from .bigquery_client import BigQueryWarehouse
from .duckdb_client import DuckDBWarehouse


def get_warehouse(settings: Settings | None = None, read_only: bool = False) -> WarehouseClient:
    """Instantiate the configured warehouse backend (DuckDB by default, BigQuery on GCP)."""
    cfg = settings or get_settings()
    if cfg.warehouse_backend == "bigquery":
        return BigQueryWarehouse(
            project_id=cfg.gcp_project,
            dataset=cfg.bigquery_dataset,
            location=cfg.gcp_region,
        )
    return DuckDBWarehouse(db_path=cfg.duckdb_path, read_only=read_only)
