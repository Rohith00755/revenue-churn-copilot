"""Abstract interface for SQL warehouse backends (DuckDB locally, BigQuery on GCP)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


class WarehouseClient(ABC):
    """Unified SQL warehouse interface."""

    backend_name: str = "base"

    @abstractmethod
    def execute_query(self, sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
        """Execute a read SQL query and return a pandas DataFrame."""

    @abstractmethod
    def list_tables(self) -> list[str]:
        """Return available tables and views in the warehouse."""

    @abstractmethod
    def get_schema_summary(self) -> str:
        """Return formatted schema metadata suitable for LLM Text-to-SQL prompts."""

    def close(self) -> None:
        """Release underlying connections if applicable."""
        return None
