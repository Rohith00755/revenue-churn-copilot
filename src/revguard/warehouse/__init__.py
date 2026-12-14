"""Warehouse abstraction and data pipeline package."""

from .base import WarehouseClient
from .bigquery_client import BigQueryWarehouse
from .duckdb_client import DuckDBWarehouse
from .factory import get_warehouse

__all__ = ["WarehouseClient", "DuckDBWarehouse", "BigQueryWarehouse", "get_warehouse"]
