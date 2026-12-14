"""DuckDB local analytical warehouse implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from .base import WarehouseClient


class DuckDBWarehouse(WarehouseClient):
    """Local DuckDB SQL warehouse supporting full ELT SQL pipelines."""

    backend_name = "duckdb"

    def __init__(self, db_path: Path | str, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.db_path), read_only=read_only)

    def execute_query(self, sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
        if params:
            return self.conn.execute(sql, params).fetchdf()
        return self.conn.execute(sql).fetchdf()

    def execute_script(self, sql_script: str) -> None:
        self.conn.execute(sql_script)

    def load_raw_tables(self, tables: dict[str, pd.DataFrame]) -> None:
        """Replace base warehouse tables from generated or ingested DataFrames."""
        for name, df in tables.items():
            temp_view = f"__tmp_{name}"
            self.conn.register(temp_view, df)
            self.conn.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM {temp_view}")
            self.conn.unregister(temp_view)

    def build_elt_models(self, sql_models_dir: Path) -> list[str]:
        """Run numbered SQL ELT scripts in deterministic order."""
        executed: list[str] = []
        for sql_file in sorted(sql_models_dir.glob("*.sql")):
            script = sql_file.read_text(encoding="utf-8")
            self.conn.execute(script)
            executed.append(sql_file.name)
        return executed

    def list_tables(self) -> list[str]:
        df = self.execute_query(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'main'
            ORDER BY table_type, table_name
            """
        )
        return df["table_name"].tolist()

    def get_schema_summary(self) -> str:
        df = self.execute_query(
            """
            SELECT table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'main'
              AND table_name IN (
                  'accounts',
                  'monthly_usage_metrics',
                  'billing_events',
                  'support_tickets',
                  'revenue_risk_mart',
                  'latest_account_snapshot',
                  'segment_health_summary',
                  'account_risk_predictions',
                  'account_intelligence_360'
              )
            ORDER BY table_name, ordinal_position
            """
        )
        lines: list[str] = []
        for table_name, group in df.groupby("table_name", sort=False):
            cols = ", ".join(f"{r.column_name} ({r.data_type})" for r in group.itertuples())
            lines.append(f"- {table_name}: {cols}")
        return "\n".join(lines)

    def close(self) -> None:
        self.conn.close()
